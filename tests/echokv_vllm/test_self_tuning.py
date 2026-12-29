"""Changing the bits while running (capacity.py, engine.py) and live quality checks (check.py): docs/SELF_TUNING.md."""

import json
import math
import os
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from echokv_vllm.capacity import set_limit
from echokv_vllm.config import CheckConfig, load_check, load_config
from echokv_vllm.kernels import decode as dec
from echokv_vllm.kernels import prefill as pf
from echokv_vllm.kernels import score
from echokv_vllm.pool import NEXTRA
from echokv_vllm.tiered_cache import TieredLayout, new_stores, write_layers
from test_decode_kernel import DEVICE, TRITON_OK, build

# -- lending pages -----------------------------------------------------------------


def test_lent_pages_give_the_others_the_bits_promised():
    """Llama-3.1-8B's shape: started at 3 bits, then the blocks of a server started at ``bits``. Holding blocks back without
    lending their pages would leave 3.3 bits instead of 4, and 4.3 instead of 8."""
    size = lambda bits: TieredLayout.per_token_bytes(8, 128, bits)
    n, layers = 200, 4
    for bits in (3.5, 4, 6, 8):
        layout = TieredLayout(num_kv_heads=8, head_size=128, block_size=64, mem_bits=3)
        stores = new_stores(layout, n, layers, residual_slots=2, device="meta")
        pool = stores[0].pool
        blocks = int(n * size(3) / size(bits))
        pool.lend(blocks)
        assert 2 + 2 * pool.size / (layers * blocks) == pytest.approx(bits, abs=0.06)


@pytest.mark.skipif(not TRITON_OK, reason="needs CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("h,d,lens,plan", [(2, 64, [40, 200], [8, 4, 2]), (8, 128, [150], [8, 4])])
def test_kernels_read_chunks_in_lent_pages(h, d, lens, plan):
    """The last layer's chunks lie before the pool, some of them in the other layer's pages."""
    store, table, n = build(h, d, 64, 4, lens, plan, seed=5, lend=14)
    used = store.pool.table[1][np.arange(3) < NEXTRA[store.tiers][:, None]]
    assert (used < 0).any() and (used * store.layout.chunk_bytes < -store.pages.numel()).any()  # in both layers' pages
    q = torch.randn(len(lens), 2 * h, d, device=DEVICE)
    ref = dec.decode_attention_torch(store, q, table, n, d**-0.5)
    torch.testing.assert_close(dec._decode_triton(store, q, table, n, d**-0.5, 1), ref, rtol=5e-3, atol=5e-3)
    prefill = [(i, i + 1, c, 0) for i, c in enumerate(lens)]
    k, v = pf.dequant_dense(store, pf.DensePrefill(prefill, list(range(len(lens))), 64, DEVICE), table, torch.float32)
    want = [store.gather(table[r].long()[torch.arange(c, device=DEVICE) // 64], torch.arange(c, device=DEVICE) % 64) for r, c in enumerate(lens)]
    torch.testing.assert_close(k, torch.cat([w[0] for w in want]), rtol=0, atol=0)
    torch.testing.assert_close(v, torch.cat([w[1] for w in want]), rtol=0, atol=0)
    args = (table.long(), n, n[:, None], d**-0.5)
    got = score.block_energy(store.pool.stores, [q, q], [ref, ref], *args)
    want = torch.stack([score.block_energy_torch(st, q, ref, *args) for st in store.pool.stores])
    torch.testing.assert_close(got, want, rtol=2e-2, atol=1e-4 * float(want.max()))


def stored(limit=None, n=8, mem_bits=4, layers=2):
    layout = TieredLayout(num_kv_heads=2, head_size=64, block_size=64, mem_bits=mem_bits)
    stores = new_stores(layout, n, layers, residual_slots=4, device=DEVICE)
    if limit:
        set_limit(stores, limit)
    return stores


def write(stores, blocks, bits, tokens=64):
    at = torch.cat([b * 64 + torch.arange(tokens) for b in blocks]).to(DEVICE)
    x = torch.randn(at.numel(), 2, 64, device=DEVICE)
    write_layers(stores, [x] * len(stores), [x] * len(stores), at, bits)


def test_pages_cannot_return_without_room():
    """Half-written blocks cannot shrink. Nothing may change then; once they are full it works."""
    stores = stored(limit=4)
    pool = stores[0].pool
    write(stores, [0, 1, 2, 3], 8, tokens=40)
    write_more = lambda: write_layers(
        stores, *[[torch.randn(96, 2, 64, device=DEVICE)] * 2] * 2,
        torch.cat([b * 64 + torch.arange(40, 64) for b in range(4)]).to(DEVICE), 8)
    before = pool.table.copy(), pool.free, pool.size, pool.limit
    assert (pool.tag[:, :4] == 8).all() and not set_limit(stores, 8)
    assert np.array_equal(before[0], pool.table) and before[1:] == (pool.free, pool.size, pool.limit)
    write_more()
    assert set_limit(stores, 8) and pool.limit == 8 and pool.tag[:, :4].mean() < 8
    assert all(st.tiers_in_sync() for st in stores)


def test_an_open_block_that_is_lent_is_never_written_again():
    """Its keys wait in a residual slot. When another block needs the slot, nothing may be sealed into the lent page."""
    stores = stored()
    write(stores, [6], 8, tokens=5)
    set_limit(stores, 5)
    pool, planner = stores[0].pool, stores[0].planner
    assert not planner.block_slot and len(planner.free) == planner.num_slots and int(stores[0].block_res[6]) == -1
    for blocks in ([0, 1, 2, 3], [4, 0]):
        write(stores, blocks, 8, tokens=5)
    assert all(st.tiers_in_sync() for st in stores) and not pool.tag[:, 5:].any()


def test_fixed_blocks_overrule_the_scores_until_they_are_reused():
    pool = stored()[0].pool
    pool.fix(np.array([1]), 1)
    pool.fix(np.array([2]), -1)
    pool.set_scores(pool.scores)  # rescored for any reason
    assert (pool.level[:, 2] == 0).all() and (pool.level[:, 1] > pool.level[:, 0]).all()
    pool.place(np.array([1, 2]), np.array([3, 3]), np.array([9, 9]))
    assert not pool.fixed.any() and np.array_equal(pool.level[:, 1], pool.level[:, 2])


# -- the check ---------------------------------------------------------------------------


def top20(logits):
    lp = torch.log_softmax(logits, -1)
    v, i = lp.topk(20)
    token = torch.randint(0, logits.shape[-1], (len(lp), 1))
    return torch.cat([token, i], 1).numpy(), torch.cat([lp.gather(1, token), v], 1).numpy()


def test_drift_is_the_kl_of_the_quality_benchmark():
    from echokv_vllm.check import drift

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "serving"))
    from echokv_task_quality import kl

    torch.manual_seed(0)
    x = torch.randn(200, 500) * 3
    a, b = top20(x), top20(x + torch.randn_like(x) * 0.3)
    b[0][:, 0] = a[0][:, 0]  # both rate the same token
    b[1][:, 0] = torch.log_softmax(x, -1).gather(1, torch.tensor(a[0][:, :1]))[:, 0]
    dicts = lambda s: [dict(zip(i.tolist(), l.tolist())) for i, l in zip(*s)]
    got, changed = drift(a, b)
    np.testing.assert_allclose(got, [kl(p, q) for p, q in zip(dicts(a), dicts(b))], rtol=1e-5)
    assert 0 < changed.sum() < 200
    assert drift(a, a)[0].max() < 1e-9


def request(rid, prompt, new=3, **sp):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    return Request(rid, prompt, SamplingParams(max_tokens=new, **sp), None)


def output(rid, tokens, lp=None, reason=None, prompt=None):
    from vllm.v1.engine import EngineCoreOutput
    from vllm.v1.outputs import LogprobsLists

    return EngineCoreOutput(rid, tokens, new_logprobs=lp and LogprobsLists(*lp, np.zeros(len(lp[0]))), finish_reason=reason,
                            new_prompt_logprobs_tensors=prompt)


def test_checker_follows_a_request_and_hides_the_check(tmp_path):
    pytest.importorskip("vllm")
    from vllm.v1.engine import EngineCoreOutputs, FinishReason
    from vllm.v1.outputs import LogprobsTensors

    from echokv_vllm.check import PREFIX, Checker

    sent, log = [], tmp_path / "log.jsonl"
    c = Checker(CheckConfig(rate=0, limit=0.003, log=str(log)), sent.append)
    torch.manual_seed(1)
    ids, lps = top20(torch.randn(3, 100))
    answer = ids[:, 0].tolist()
    r = request("a", [5, 6, 7, 8], extra_args={"echokv_check": True, "echokv_task": "facts"}, logprobs=2)
    mine = r.sampling_params
    c.arrived(r)
    c.arrived(request("b", [1]))  # rate 0: only on request
    assert list(c.serving) == ["a"] and r.sampling_params.logprobs == 20 and mine.logprobs == 2
    for i, t in enumerate(answer):
        r.append_output_token_ids(t)
        outs = {0: EngineCoreOutputs(outputs=[output("a", [t], (ids[i : i + 1], lps[i : i + 1]), FinishReason.LENGTH if i == 2 else None)])}
        c.absorb(outs)
        assert outs[0].outputs[0].new_logprobs.logprobs.shape == (1, 3)  # what the client asked for
    (check,) = sent
    assert check.request_id.startswith(PREFIX) and list(check.prompt_token_ids) == [5, 6, 7, 8] + answer[:2]
    assert check.skip_reading_prefix_cache and check.cache_salt and not c.serving
    # Its predictions: the prompt's from token 1 on, then one for the last answer token. Exactly what was served.
    pad = np.zeros((3, 21), dtype=np.int64)
    pl = LogprobsTensors(torch.from_numpy(np.concatenate([pad, ids[:2]])), torch.from_numpy(np.concatenate([pad.astype(np.float32), lps[:2]])), None)
    outs = {0: EngineCoreOutputs(outputs=[output(check.request_id, [9], (ids[2:], lps[2:]), FinishReason.LENGTH, pl)],
                                 finished_requests={check.request_id})}
    c.absorb(outs)
    assert not outs  # the client never hears of it
    s = c.summary()
    assert s["checks"] == 1 and s["kl"] < 1e-9 and s["changed"] == 0 and s["tokens"] == 3 and list(s["by_task"]) == ["facts"]
    assert json.loads(log.read_text())["request"] == "a"


def test_checker_after_an_abort():
    """Stop strings end requests by an abort: checked if there was an answer. Requests dropped with everything else are not."""
    pytest.importorskip("vllm")
    from vllm.v1.engine import EngineCoreOutputs

    from echokv_vllm.check import Checker

    sent = []
    c = Checker(CheckConfig(rate=1), sent.append)
    ids, lps = top20(torch.randn(1, 100))
    for rid in "abc":
        c.arrived(r := request(rid, [1, 2]))
        if rid != "b":
            r.append_output_token_ids(int(ids[0, 0]))
            c.absorb({0: EngineCoreOutputs(outputs=[output(rid, [int(ids[0, 0])], (ids, lps))])})
    c.aborted(["a", "b"])
    assert len(sent) == 1 and not c.running[sent[0].request_id].blocks
    c.aborted(None)
    assert len(sent) == 1 and not c.serving and not c.running


def served_and_checked(c, rid="a", damage=0.0, **sp):
    """One request through the checker, one token long. Returns its check's request."""
    from vllm.v1.engine import EngineCoreOutputs, FinishReason

    torch.manual_seed(0)
    ids, lps = top20(torch.randn(1, 100))
    c.arrived(r := request(rid, [1, 2, 3], 1, **sp))
    r.append_output_token_ids(int(ids[0, 0]))
    c.note({rid: 1}, 4.0, True, 4.0)
    c.absorb({0: EngineCoreOutputs(outputs=[output(rid, [int(ids[0, 0])], (ids, lps - damage), FinishReason.LENGTH)])})
    check = next(iter(c.running), None)
    if check:
        c.absorb({0: EngineCoreOutputs(outputs=[output(check, [9], (ids, lps), FinishReason.LENGTH)])})
    return check


def test_only_requests_picked_at_random_move_the_bits():
    """Otherwise a client could ask for checks of requests that always fail, and take the cache away from the others."""
    from echokv_vllm.check import Checker

    c, told = Checker(CheckConfig(rate=0), lambda r: None), []
    c.judge = lambda failed, setting, full: told.append(failed) or True
    assert served_and_checked(c, extra_args={"echokv_check": True}) and c.count == 1 and not told
    c.rate = 1
    assert served_and_checked(c, "b") and c.count == 2 and told == [False]
    assert served_and_checked(c, "c", damage=np.nan) and told == [False, True]  # NaN is no pass


def test_clients_ask_for_checks_only_where_that_is_allowed():
    """A check costs a prefill of the whole prompt, so asking must not be free for everybody, nor get ahead of the other requests."""
    from echokv_vllm.check import Checker

    asked, picked = [], []
    c = Checker(CheckConfig(rate=0, asked=False), asked.append)
    c.ahead = picked.append
    assert not served_and_checked(c, extra_args={"echokv_check": True}) and not c.skipped
    c.rate, c.judge = 1, lambda *a: True
    assert served_and_checked(c, "b", extra_args={"echokv_check": True}) and "counted" in c.results[-1]  # picked at random: like any other
    assert not served_and_checked(c, "c", extra_args={"echokv_check": False})
    assert len(picked) == 1 and not asked
    c.cfg = CheckConfig(rate=0)
    assert served_and_checked(c, "d", extra_args={"echokv_check": True}) and len(asked) == 1 and "counted" not in c.results[-1]


def test_structured_output_is_not_checked():
    """vLLM reports its log-probabilities after the grammar has ruled out tokens: every check would fail, whatever the cache does."""
    from vllm.sampling_params import StructuredOutputsParams

    from echokv_vllm.check import Checker

    c = Checker(CheckConfig(rate=1), None)
    c.arrived(r := request("a", [1, 2], structured_outputs=StructuredOutputsParams(choice=["yes", "no"])))
    assert not c.serving and c.skipped == 1 and r.sampling_params.logprobs is None


def test_results_are_valid_json_whatever_the_numbers():
    from echokv_vllm.check import Checker, drift

    ids, lps = top20(torch.randn(2, 100))
    ruled_out = lps.copy()
    ruled_out[0, 5:] = -np.inf  # e.g. a processor that allows four tokens
    ruled_out[0, :5] -= np.log(np.exp(lps[0, 1:5]).sum())
    for a, b in ((lps, ruled_out), (ruled_out, lps)):
        kl = drift((ids, a), (ids, b))[0]
        assert np.isfinite(kl).all() and kl[0] > 0.1 and kl[1] < 1e-9
    c = Checker(CheckConfig(rate=1), lambda r: None)
    assert served_and_checked(c, damage=np.nan) and c.results[-1]["over"] and c.summary()["kl"] is None
    assert served_and_checked(c, "b") and c.summary()["kl"] < 1e-9 and c.summary()["over"] == 0.5
    json.dumps([*c.results, c.summary()], allow_nan=False)


def test_task_names_are_the_clients_choice_but_not_without_end():
    from echokv_vllm.check import TASK_NAME, TASKS, Checker

    c = Checker(CheckConfig(rate=1), lambda r: None)
    for i in range(TASKS + 20):
        served_and_checked(c, f"r{i}", extra_args={"echokv_task": f"{i}" + "x" * 1000})
    s = c.summary()["by_task"]
    assert len(s) == TASKS + 1 and s["other"]["checks"] == 20 and max(map(len, s)) == TASK_NAME


def test_an_error_in_a_check_does_not_reach_the_server(tmp_path):
    from echokv_vllm.check import Checker

    with pytest.raises(OSError):  # known at the start
        Checker(CheckConfig(rate=1, log=str(tmp_path / "missing" / "log")), None)
    (tmp_path / "logs").mkdir()
    c = Checker(CheckConfig(rate=1, log=str(tmp_path / "logs" / "log")), lambda r: None)
    (tmp_path / "logs" / "log").unlink()
    (tmp_path / "logs").rmdir()
    assert served_and_checked(c) and c.skipped == 1 and not c.running  # writing the log failed

    def full(request):
        raise RuntimeError

    c.submit = full
    assert not served_and_checked(c, "b") and c.skipped == 2 and not c.running


def test_requests_with_an_adapter_are_not_checked():
    from echokv_vllm.check import Checker

    c = Checker(CheckConfig(rate=1), None)
    r = request("a", [1, 2])
    r.lora_request = object()
    c.arrived(r)
    assert not c.serving and c.skipped == 1 and r.sampling_params.logprobs is None


def test_check_blocks_give_up_precision_first_only_if_nobody_reads_them():
    from echokv_vllm.check import Check, Checker

    c = Checker(CheckConfig(rate=1), None)
    for rid, n in (("whole", 100), ("part", 100), ("tiny", 9)):
        req = types.SimpleNamespace(num_tokens=n, num_computed_tokens=1)
        c.running[rid] = Check(req, "", 1, [], (None, None), "")
    blocks = {"whole": [1, 2], "part": [3], "tiny": [4]}
    assert c.scheduled({"whole": 100, "part": 60, "tiny": 9}, blocks.get) == ([3, 4], [1, 2], [])
    c.running["part"].request.num_computed_tokens = 0  # preempted
    assert c.scheduled({}, blocks.get) == ([], [], [3])


def test_settings(monkeypatch):
    assert load_check() is None
    monkeypatch.setenv("ECHOKV_CHECK_RATE", "0.01")
    assert load_check() == CheckConfig(rate=0.01, asked=False)
    monkeypatch.setenv("ECHOKV_CHECK_ASKED", "1")
    assert load_check().asked
    monkeypatch.delenv("ECHOKV_CHECK_ASKED")
    monkeypatch.setenv("ECHOKV_CHECK_RATE", "0")
    assert load_check().asked
    monkeypatch.setenv("ECHOKV_CHECK_RATE", "2")
    with pytest.raises(ValueError):
        load_check()
    monkeypatch.setenv("ECHOKV_START_BITS", "4")
    with pytest.raises(ValueError):  # tiers are not chosen by price
        load_config()
    monkeypatch.setenv("ECHOKV_MEM_BITS", "3")
    assert load_config().start_bits == 4
    monkeypatch.setenv("ECHOKV_START_BITS", "2.5")
    with pytest.raises(ValueError):
        load_config()


# -- real vLLM ------------------------------------------------------------------------------

DRIVER = Path(__file__).with_name("selftune_driver.py")
PRICED = {"ECHOKV_ENABLE": "1", "ECHOKV_SCORES": "generic", "ECHOKV_CHECK_HOST_SLOTS": "1"}


def drive(tmp_path, mode: str, runs: dict) -> dict:
    """Each run in its own process, side by side on the CPU."""

    def one(item):
        name, a = item
        files = [tmp_path / f"{name}.in.json", tmp_path / f"{name}.json"]
        files[0].write_text(json.dumps(a))
        env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"))
        subprocess.run([sys.executable, str(DRIVER), mode, *map(str, files)], check=True, cwd=tmp_path, env=env)
        return name, json.loads(files[1].read_text())

    with ThreadPoolExecutor(1 if torch.cuda.is_available() else 3) as pool:
        return dict(pool.map(one, runs.items()))


@pytest.mark.slow
@pytest.mark.parametrize("path", [[3, 4], [3, 8, 3]])
def test_capacity_changes_while_running(tmp_path, path):
    """Set to other bits under load, the server ends up holding what one started there holds, and the change itself
    preempts nobody."""
    pytest.importorskip("vllm")
    a = {"mib": 12, "change_at": 25}
    changing = [{"name": "first", "count": 10}] + [{"name": str(b), "count": 14, "bits": b} for b in path[1:]]
    last = {"name": "last", "count": 20}
    env = lambda bits: {**PRICED, "ECHOKV_MEM_BITS": str(bits)}
    runs = {"moved": {**a, "env": env(path[0]), "phases": changing + [last]}, "fixed": {**a, "env": env(path[-1]), "phases": [last]}}
    if path[-1] != path[0]:  # the setting as an option at startup
        runs["started"] = {**a, "env": {**env(path[0]), "ECHOKV_START_BITS": str(path[-1])}, "phases": [last]}
    res = drive(tmp_path, "capacity", runs)

    def full(name):  # steps with requests waiting for memory
        return np.array(res[name]["phases"][-1]["full"], dtype=float)[:, 1:4].mean(0)  # tokens, blocks used, bits

    tokens, _, bits = full("fixed")
    for name in set(res) - {"fixed"}:
        got = full(name)
        assert got[0] == pytest.approx(tokens, rel=0.03) and got[2] == pytest.approx(bits, abs=0.15), (name, got, tokens, bits)
        assert res[name]["phases"][-1]["capacity"]["blocks_in_use"] == pytest.approx(res["fixed"]["phases"][-1]["capacity"]["blocks"], abs=1)
    assert res["moved"]["phases"][-1]["capacity"]["preempted_by_change"] == 0


@pytest.mark.slow
def test_bits_change_with_prefix_caching(tmp_path):
    """An idle server changes at once. Blocks taken out of use leave the prefix cache: the answers stay right, and the cache
    can still be reset, all of them included. The memory has room for INT8 throughout, so every answer equals an INT8 server's."""
    pytest.importorskip("vllm")
    prompts = [p for p, _ in jobs(3)]
    res = drive(tmp_path, "cached", {"run": {"mib": 40, "prompts": prompts, "bits": [None, None, 4, 8, 3], "env": {**PRICED, "ECHOKV_MEM_BITS": "3"}}})["run"]
    first, again, at4, at8, at3, after = res["serves"]
    assert not any(first["cached"]) and all(again["cached"]) and res["reset"] and not any(after["cached"])
    for s in (again, at4, at8, at3, after):
        assert s["texts"] == first["texts"] and not s["changing"] and s["preempted"] == 0
    n = first["blocks"]
    assert at4["lent"] == n - at4["blocks_in_use"] > 0.15 * n and at8["lent"] == n - at8["blocks_in_use"] > 0.5 * n


def jobs(n, answer=32):
    """Text from this repository (files that no longer change), the last part forced as the answer."""
    from transformers import AutoTokenizer

    root = Path(__file__).resolve().parents[2]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    ids = tok("\n".join((root / f).read_text() for f in ("HANDOFF.md", "REPORT.md", "BENCHMARKS.md"))).input_ids
    return [[ids[i * 420 : i * 420 + 420 - answer], ids[i * 420 + 420 - answer : i * 420 + 420]] for i in range(n)]


def kl_to(stock: dict, run: dict) -> float:
    """Mean KL of ``run``'s predictions to stock's for the same forced texts, as task_quality computes it."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "serving"))
    from echokv_task_quality import kl

    top = lambda r: [[{int(t): x for t, x in d.items()} for d in o] for o in r["top"]]
    return float(np.mean([np.mean([kl(p, q) for p, q in zip(s, t)]) for s, t in zip(top(stock), top(run))]))


INT4 = {"ECHOKV_ENABLE": "1", "ECHOKV_FIXED_BITS": "4"}
ALL = {"ECHOKV_CHECK_RATE": "1"}


@pytest.mark.slow
def test_check_agrees_with_the_quality_benchmark(tmp_path):
    """The check's KL against task_quality's: the same forced texts on stock vLLM in an engine of its own."""
    pytest.importorskip("vllm")
    a = {"mib": 60, "max_model_len": 640, "jobs": jobs(20), "logprobs": 20}
    res = drive(tmp_path, "check", {
        "stock": {**a, "env": {"ECHOKV_ENABLE": "0", **ALL}}, "int4": {**a, "env": {**INT4, **ALL}},
        "3.5": {**a, "mib": 9, "env": {**PRICED, "ECHOKV_MEM_BITS": "3.5", **ALL}},
    })
    assert res["stock"]["check"]["checks"] == 20 and res["stock"]["check"]["kl_90"] < 3e-4
    for name in ("int4", "3.5"):
        want = kl_to(res["stock"], res[name])
        assert res[name]["check"]["kl"] == pytest.approx(want, rel=0.05) and want > 1e-3, (name, want, res[name]["check"])


@pytest.mark.slow
def test_checks_change_nothing_for_clients(tmp_path):
    """Same answers and log-probabilities with every request checked, in a separate engine process, with stop strings and
    prefix caching (the check must not read the damaged blocks: its KL would fall).

    "Same" up to rounding: other batches add up in another order, and at INT4 a value next to a rounding boundary then moves by a
    whole step. Relative noise of 2**-22 in the attention output alone moves the top log-probability by 0.012 on average (at most
    0.13) and one text in 12, noise of 2**-9 (bf16) by 0.03 (at most 0.34) and two texts."""
    pytest.importorskip("vllm")
    a = {"mib": 60, "max_model_len": 640, "jobs": [[p, None] for p, _ in jobs(12)], "logprobs": 3, "stop": ["."], "max_tokens": 12}
    mp = {"VLLM_ENABLE_V1_MULTIPROCESSING": "1"}
    res = drive(tmp_path, "check", {
        "off": {**a, "env": INT4}, "on": {**a, "env": {**INT4, **ALL, **mp}},
        "cached": {**a, "enable_prefix_caching": True, "env": {**INT4, **ALL}},
        "batches": {**a, "seqs": 5, "env": INT4},  # no checks, only other batches: how much that alone changes
    })
    assert set(res["off"]["finish"]) == {"stop", "length"}
    for name in ("on", "cached", "batches"):
        ties, moved = 0, []
        for one, two, tops, refs in zip(res[name]["texts"], res["off"]["texts"], res[name]["top"], res["off"]["top"]):
            for x, y, a, b in zip(one, two, tops, refs):
                assert len(a) == len(b) == 3  # greedy: the token is among the top 3 asked for, not the 20 the check needs
                a, b = ({int(t): v for t, v in d.items()} for d in (a, b))
                moved.append(abs(max(a.values()) - max(b.values())))
                if x != y:  # only a close call may fall the other way; what follows it is another text
                    assert abs(a[x] - a[y]) < 0.5 and abs(b[x] - b[y]) < 0.5, (name, a, b)
                    ties += 1
                    break
            else:
                assert len(one) == len(two)
        print(name, "close calls that fell the other way:", ties, f"of 12; log-probabilities moved by {np.mean(moved):.4f}, at most {max(moved):.3f}")
        assert ties <= 3 and np.mean(moved) < 0.06 and max(moved) < 0.7
    for name in ("on", "cached"):
        assert res[name]["check"]["checks"] == 12 and res[name]["check"]["skipped"] == 0
    # Over 12 short answers rounding alone moves this mean by up to 14% (18% between two engines on an H100). A check that
    # read the damaged blocks made it 46% smaller.
    assert res["cached"]["check"]["kl"] == pytest.approx(res["on"]["check"]["kl"], rel=0.3)
    assert res["on"]["check"]["kl"] > 1e-3


@pytest.mark.slow
def test_a_check_in_several_chunks(tmp_path):
    """Then it reads its earlier chunks from the cache, at INT8 although the budget is 3 bits and the cache is full."""
    pytest.importorskip("vllm")
    a = {"mib": 9, "max_model_len": 640, "jobs": jobs(16), "logprobs": 20}
    env = {**PRICED, "ECHOKV_MEM_BITS": "3", **ALL}
    res = drive(tmp_path, "check", {
        "stock": {**a, "mib": 60, "env": {"ECHOKV_ENABLE": "0"}}, "whole": {**a, "env": env}, "parts": {**a, "max_num_batched_tokens": 256, "env": env},
    })
    for name in ("whole", "parts"):
        want, got = kl_to(res["stock"], res[name]), res[name]["check"]
        assert got["checks"] == 16 and got["kl"] == pytest.approx(want, rel=0.1), (name, want, got)
        print(name, want, got["kl"])
