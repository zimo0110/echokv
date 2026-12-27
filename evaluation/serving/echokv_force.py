"""Make vLLM generate a given text, so that the predictions along the way can be compared between caches.

A logits processor for both of vLLM's model runners. Pass it to ``LLM(logits_processors=["echokv_force:ForceTokens"])``
(this folder on PYTHONPATH) and give requests ``SamplingParams(extra_args={"force": ids, "start": len(prompt)},
max_tokens=len(ids), temperature=0, logprobs=20)``. The logprobs returned are the model's own, from before the forcing.
"""

from __future__ import annotations

import torch


def _forced(sampling_params):
    a = sampling_params.extra_args or {}
    return (a["start"], a["force"]) if "force" in a else None


def _force(row: torch.Tensor, token: int) -> None:
    row.fill_(float("-inf"))
    row[token] = 0.0


def _v2():
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

    class ForceTokens(LogitsProcessor):
        def __init__(self, vllm_config, req_states):
            self.jobs = {}

        def add_request(self, req_idx, sampling_params):
            self.jobs[req_idx] = _forced(sampling_params)
            return self.jobs[req_idx] is not None

        def apply(self, logits, ctx):
            for row, (slot, n) in enumerate(zip(ctx.idx_mapping_np.tolist(), ctx.seq_lens_upper_bound_np.tolist())):
                job = self.jobs.get(slot)
                if job is not None and 0 <= n - job[0] < len(job[1]):
                    _force(logits[row], job[1][n - job[0]])
            return logits

    return ForceTokens


def _v1():
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

    class ForceTokens(AdapterLogitsProcessor):
        def is_argmax_invariant(self):
            return False

        def new_req_logits_processor(self, params):
            job = _forced(params)
            if job is None:
                return None

            def force(output_ids, logits):
                if len(output_ids) < len(job[1]):
                    _force(logits, job[1][len(output_ids)])
                return logits

            return force

    return ForceTokens


def __getattr__(name):
    if name != "ForceTokens":
        raise AttributeError(name)
    import os

    return _v2() if torch.cuda.is_available() and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0" else _v1()
