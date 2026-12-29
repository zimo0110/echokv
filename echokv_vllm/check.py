"""Check quality on live traffic: how far did the predictions of a served request drift from full precision?

A random share of the requests (``ECHOKV_CHECK_RATE``) is served with the top 20 log-probabilities of every token. Then
prompt + answer go through the model once more as a prompt. A prompt chunk reads its own keys and values exactly, so this gives
(nearly) full-precision predictions for the same tokens, for the price of one prefill. The check is the KL between
the two, averaged over the answer. No second model is needed, and clients see none of it.

* Requests are picked when they arrive. A check waits in line like any request: under pressure it comes late, never not at all.
* A check never reads the served request's (damaged) blocks through prefix caching, and nobody reads the check's.
* A prompt longer than one chunk reads its earlier chunks from the cache. Then the check's blocks are the last to give up
  precision; otherwise nobody reads them, so they are the first (engine.py tells the workers).

* A client can ask for a check of its own request (``extra_args={"echokv_check": True}``, ``vllm_xargs`` over HTTP) if the operator allows it
  (``ECHOKV_CHECK_ASKED``): it costs a whole prefill, however cheap the request was. It waits behind the other requests and is reported like the
  others, but does not move the bits: otherwise a few requests that always fail could take half of the cache away from everybody.
* Structured output (JSON schemas, choices, forced tool calls) is not checked: vLLM reports its log-probabilities after the grammar has ruled out
  tokens, so they differ from full precision whatever the cache does.
* An error in a check costs that check, never the server.

This module needs no EchoKV cache: on stock vLLM it shows how close to zero the measurement gets.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from echokv_vllm.config import CheckConfig
from echokv_vllm.host_slots import TAIL_CHUNK

logger = logging.getLogger("vllm.echokv")

TOP = 20
PREFIX = "echokv-check-"
TASKS, TASK_NAME = 50, 64  # names of tasks to keep apart, and their length: clients choose them


def drift(ref: tuple[np.ndarray, np.ndarray], new: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """KL(ref || new) per token, and whether the most likely token differs. Each side: token ids and log-probabilities
    ``[tokens, 1 + TOP]``, first the token itself, then the top ones. Tokens that only one side lists count as one
    more outcome, as in evaluation/serving/echokv_task_quality.py."""
    (a, p), (b, q) = ref, new
    first = np.arange(a.shape[1]) == 0
    once = lambda ids: ~(first & (ids[:, :1] == ids[:, 1:]).any(1, keepdims=True))  # the token itself may be in the top
    listed = lambda x: x != -np.inf  # NaN stays, and makes the result NaN  # noqa: E731
    same = (a[:, :, None] == b[:, None, :]) & (once(a) & listed(p))[:, :, None] & (once(b) & listed(q))[:, None, :]
    row, i, j = np.nonzero(same)
    lp, lq = p[row, i].astype(np.float64), q[row, j].astype(np.float64)
    add = lambda x: np.bincount(row, weights=x, minlength=len(a))
    rest_p, rest_q = (np.maximum(1 - add(np.exp(x)), 1e-9) for x in (lp, lq))
    return add(np.exp(lp) * (lp - lq)) + rest_p * np.log(rest_p / rest_q), a[:, 1] != b[:, 1]


@dataclass
class Served:
    """A request picked for a check, while it is being served."""

    request: object
    columns: int | None  # of log-probabilities its client asked for
    task: str
    asked: bool = False  # for, by its client, instead of picked at random
    ids: list = field(default_factory=list)
    lps: list = field(default_factory=list)
    void: bool = False  # no check: part of the answer comes from before a reset. It still has log-probabilities to hide
    served_at: np.ndarray = field(default_factory=lambda: np.zeros(4))  # see ``note``, summed over the steps it ran in


@dataclass
class Check:
    request: object
    task: str
    prompt: int  # tokens of the served prompt
    answer: list[int]
    served: tuple[np.ndarray, np.ndarray]
    source: str
    asked: bool = False
    served_at: np.ndarray | None = None  # averages of what ``note`` was told while its request ran
    blocks: list[int] = field(default_factory=list)


class Checker:
    """The scheduler's side. ``submit(request)`` queues a request without any of this looking at it."""

    def __init__(self, cfg: CheckConfig, submit, max_chunk: int | None = None) -> None:
        self.cfg, self.submit, self.max_chunk = cfg, submit, max_chunk
        self.ahead = None  # ``submit`` for checks of requests picked here, not asked for by a client (engine.py: before the requests that wait)
        self.tasks: set[str] = set()
        self.rng = random.Random(cfg.seed)
        self.hasher = None  # set by engine.py: gives requests their prefix-cache keys
        self.bits = lambda: None  # the memory setting, for the log
        self.rate = cfg.rate  # share of requests to pick from now on
        self.judge = None  # called with every result: did it drift too far, at which setting, was the cache full (tuner.py)
        self.serving: dict[str, Served] = {}
        self.running: dict[str, Check] = {}
        self.dropped = False  # checks were ended early: vLLM may still mention them once
        self.done_blocks: list[int] = []
        self.count = self.skipped = 0
        self.results: deque = deque(maxlen=10_000)
        self.broken = False  # an error was logged
        if cfg.log:
            open(cfg.log, "a").close()  # a path that cannot be written should stop the start, not the first check

    # -- the served request --------------------------------------------------

    def arrived(self, request) -> None:
        """Decide whether to check ``request``, which has not run yet."""
        sp = request.sampling_params
        extra = (sp.extra_args or {}) if sp is not None else {}
        pick = extra.get("echokv_check")
        if pick and not self.cfg.asked:
            pick = None
        if not (self.rng.random() < self.rate if pick is None else pick):
            return
        if (
            # An adapter may be gone by the time the check runs, and the workers would fail to load it.
            sp is None or request.mm_features or request.prompt_embeds is not None or request.resumable or request.lora_request is not None
            or request.use_structured_output or sp.logprob_token_ids or not request.prompt_token_ids
        ):
            self.skipped += 1
            return
        columns = sp.num_logprobs
        if columns is None or 0 <= columns < TOP:
            request.sampling_params = sp = copy.copy(sp)  # the caller's own object stays as it is
            sp.logprobs = TOP
        task = str(extra.get("echokv_task", ""))[:TASK_NAME]
        if task not in self.tasks and len(self.tasks) >= TASKS:
            task = "other"
        else:
            self.tasks.add(task)
        self.serving[request.request_id] = Served(request, columns, task, pick is not None)

    def absorb(self, outputs: dict) -> None:
        """Look through a step's ``{client: EngineCoreOutputs}``: keep what checks need, hide what they caused."""
        if not self.serving and not self.running and not self.dropped:
            return
        self.dropped = False
        finished = []
        for client in list(outputs):
            outs = outputs[client]
            kept = []
            for o in outs.outputs:
                check = self.running.pop(o.request_id, None)
                if check is not None:
                    self._try(self._finish_check, check, o)
                    continue
                kept.append(o)
                served = self.serving.get(o.request_id)
                if served is None:
                    continue
                self._record(served, o)
                if o.finish_reason is not None:
                    del self.serving[o.request_id]
                    if str(o.finish_reason) in ("stop", "length", "repetition"):
                        finished.append(served)
            if len(kept) < len(outs.outputs):
                outs.outputs = kept
            if outs.finished_requests:
                outs.finished_requests = {r for r in outs.finished_requests if not r.startswith(PREFIX)} or None
            if not kept and outs.finished_requests is None and outs.scheduler_stats is None:
                del outputs[client]
        for served in finished:
            self._try(self._start_check, served)

    def aborted(self, request_ids) -> None:
        """Stop strings end a request this way too: the client saw a complete answer. ``None``: everything was dropped."""
        if request_ids is None:
            self.serving.clear()
            for check in self.running.values():
                self.done_blocks += check.blocks
            self.running.clear()
            return
        for r in [request_ids] if isinstance(request_ids, str) else list(request_ids):
            served = self.serving.pop(r, None)
            if served is not None and served.ids:
                self._try(self._start_check, served)

    def drop(self) -> list[str]:
        """No checks of anything served so far, e.g. as the weights may change: old answers must not be held against new ones. Returns
        the checks that vLLM still has to end."""
        for served in self.serving.values():
            served.void = True
        for check in self.running.values():
            self.done_blocks += check.blocks
        ids = list(self.running)
        self.skipped += len(ids)
        self.dropped |= bool(ids)
        self.running.clear()
        return ids

    def _try(self, step, *args) -> None:
        """This runs inside vLLM's engine loop, where an exception ends the server."""
        try:
            step(*args)
        except Exception:
            self.skipped += 1
            if not self.broken:
                logger.exception("EchoKV: a quality check failed and is skipped. Later ones that fail are only counted (\"skipped\")")
            self.broken = True

    @staticmethod
    def _record(served: Served, o) -> None:
        lp = o.new_logprobs
        if lp is None or not o.new_token_ids:
            return
        served.ids.append(np.array(lp.logprob_token_ids[:, : 1 + TOP]))
        served.lps.append(np.array(lp.logprobs[:, : 1 + TOP]))
        k = served.columns
        if k is None:
            o.new_logprobs = None
        elif 0 <= k < TOP:
            o.new_logprobs = lp._replace(logprob_token_ids=lp.logprob_token_ids[:, : 1 + k], logprobs=lp.logprobs[:, : 1 + k])

    # -- the check -------------------------------------------------------------

    def _start_check(self, served: Served) -> None:
        if served.void:
            self.skipped += 1
            return
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        r = served.request
        ids, lps = np.concatenate(served.ids), np.concatenate(served.lps)
        answer = [int(t) for t in r.output_token_ids][: len(ids)]
        prompt = list(r.prompt_token_ids) + answer[:-1]
        if len(ids) != len(r.output_token_ids) or (self.max_chunk is not None and len(prompt) > self.max_chunk):
            self.skipped += 1  # the second: vLLM cannot split prompts here, and this one is longer than a step
            return
        rid = f"{PREFIX}{self.count}-{len(self.running)}-{r.request_id}"
        request = Request(
            request_id=rid, prompt_token_ids=prompt, pooling_params=None, client_index=r.client_index, priority=r.priority,
            sampling_params=SamplingParams(
                temperature=0, max_tokens=1, logprobs=TOP, prompt_logprobs=TOP, ignore_eos=True, detokenize=False,
                skip_reading_prefix_cache=True,
            ),
            cache_salt=rid, block_hasher=self.hasher,
        )
        n = served.served_at[0]
        (self.submit if served.asked or self.ahead is None else self.ahead)(request)
        self.running[rid] = Check(request, served.task, len(r.prompt_token_ids), answer, (ids, lps), r.request_id, served.asked, served.served_at[1:] / n if n else None)

    def note(self, tokens: dict[str, int], setting: float, full: bool, real: float) -> None:
        """How the step just put together is served: the memory setting in force, whether requests wait for memory, and the bits that
        running requests' blocks have on average."""
        for rid, s in self.serving.items():
            if rid in tokens:
                s.served_at += (1, setting, full, real)

    def scheduled(self, tokens: dict[str, int], block_ids) -> tuple[list[int], list[int], list[int]]:
        """After a step was put together: blocks of checks that must keep their precision, that need none, and that
        checks are done with. ``tokens``: how many of each request run; ``block_ids(request id)``."""
        keep, low = [], []
        done, self.done_blocks = self.done_blocks, []
        for rid, c in self.running.items():
            n = tokens.get(rid)
            if n is None:
                if c.blocks and c.request.num_computed_tokens == 0:  # preempted
                    done += c.blocks
                    c.blocks = []
                continue
            c.blocks = list(block_ids(rid))
            # In one piece, a prompt reads itself, not the cache. (Very short ones run like generated tokens, which do.)
            (low if TAIL_CHUNK < n == c.request.num_tokens else keep).extend(c.blocks)
        return keep, low, done

    def _finish_check(self, c: Check, o) -> None:
        self.done_blocks += c.blocks
        last = o.new_logprobs
        if last is None or str(o.finish_reason) not in ("stop", "length"):
            self.skipped += 1
            return
        ids, lps = last.logprob_token_ids[:1, : 1 + TOP], last.logprobs[:1, : 1 + TOP]
        if len(c.answer) > 1:  # row i of the prompt's predictions is for token i + 1
            t = o.new_prompt_logprobs_tensors
            at = slice(c.prompt - 1, c.prompt + len(c.answer) - 2)
            ids = np.concatenate([t.logprob_token_ids[at].cpu().numpy(), ids])
            lps = np.concatenate([t.logprobs[at].cpu().numpy(), lps])
            assert ids[:-1, 0].tolist() == c.answer[:-1], "the check's predictions do not line up with the answer"
        # The last token: the check chose its own, so take what it says about the one that was served.
        ids, lps = ids.copy(), lps.copy()
        hit = np.flatnonzero(ids[-1, 1:] == c.answer[-1])
        ids[-1, 0] = c.answer[-1] if hit.size else -1
        lps[-1, 0] = lps[-1, 1 + hit[0]] if hit.size else -np.inf
        kl, changed = drift((ids, lps), c.served)
        number = lambda x: float(x) if np.isfinite(x) else None  # JSON has no NaN  # noqa: E731
        r = {
            "request": c.source, "task": c.task, "prompt_tokens": c.prompt, "tokens": len(kl), "kl": number(kl.mean()),
            "kl_max": number(kl.max()), "changed": int(changed.sum()), "over": not kl.mean() <= self.cfg.limit,  # NaN is no pass
            "bits": self.bits(), "time": time.time(),
        }
        if c.served_at is not None:
            setting, full, real = map(float, c.served_at)
            r |= {"served_at": setting, "cache_full": full, "real_bits": real}
            if self.judge is not None and not c.asked:
                r["counted"] = self.judge(r["over"], setting, full >= 0.5)
        self.count += 1
        self.results.append(r)
        if self.cfg.log:
            with open(self.cfg.log, "a") as f:
                f.write(json.dumps(r) + "\n")
        if self.count % self.cfg.every == 0:
            s = self.summary(self.cfg.every)
            logger.info(
                "EchoKV check: last %d requests drifted %.4f nats per token on average, %.0f%% more than %g; "
                "the most likely token changed %d times in %d", s["checks"], math.nan if s["kl"] is None else s["kl"], 100 * s["over"], self.cfg.limit,
                s["changed"], s["tokens"],
            )

    # -- results -----------------------------------------------------------------

    def summary(self, last: int | None = None) -> dict:
        """Over the ``last`` results (default: all kept), in total and by task (``extra_args={"echokv_task": ...}``)."""
        results = list(self.results)[-last if last else 0 :]

        def of(rs):
            kl = np.array([r["kl"] for r in rs if r["kl"] is not None])
            return {
                "checks": len(rs), "kl": float(kl.mean()) if kl.size else None, "kl_90": float(np.quantile(kl, 0.9)) if kl.size else None,
                "over": float(np.mean([r["over"] for r in rs])) if rs else None,
                "tokens": sum(r["tokens"] for r in rs), "changed": sum(r["changed"] for r in rs),
            }

        tasks: dict[str, list] = {}
        for r in results:
            tasks.setdefault(r["task"], []).append(r)
        return {
            **of(results), "total": self.count, "recent": of(results[-50:]), "limit": self.cfg.limit, "by_task": {t: of(tasks[t]) for t in sorted(tasks)},
            "serving": len(self.serving), "waiting": len(self.running), "skipped": self.skipped,
        }
