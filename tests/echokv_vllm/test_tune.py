"""Startup tuning of the decode kernel: everything but the timing itself runs in the interpreter."""

import pytest
import torch

from echokv_vllm.kernels import decode as dec
from echokv_vllm.kernels import tune
from echokv_vllm.tiered_cache import TieredLayout
from test_decode_kernel import DEVICE, TRITON_OK, build

pytestmark = pytest.mark.skipif(not TRITON_OK, reason="needs CUDA or TRITON_INTERPRET=1")
LAYOUT = TieredLayout(num_kv_heads=1, head_size=64, block_size=64, mem_bits=4)


def fake_timing(monkeypatch, us):
    """Run each candidate once and report ``us[i]`` for it (an exception is raised)."""
    results = iter(us)
    monkeypatch.setattr(dec, "LAUNCH", {})
    monkeypatch.setattr(tune, "can_time", lambda device: True)
    monkeypatch.delenv("ECHOKV_AUTOTUNE", raising=False)

    def timed(fn, iters=20):
        fn()
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(tune, "time_graph", timed)


def run(**kw):
    return tune.tune_decode(LAYOUT, 4, 4, True, 2, torch.float32, DEVICE, seqs=2, ctx=100, **kw)


def test_fastest_candidate_wins_and_is_kept(monkeypatch):
    fake_timing(monkeypatch, [3.0, 1.0, RuntimeError("shared memory"), 2.0])
    times = run()
    key = dec.launch_key(LAYOUT, 4, True)
    assert list(times.values()) == [3.0, 1.0, 2.0]
    assert dec.LAUNCH[key] == tune.CANDIDATES[1]
    assert run() is None  # once per process and shape


def test_failures_keep_the_default(monkeypatch):
    fake_timing(monkeypatch, [torch.OutOfMemoryError("full")])
    run()
    assert dec.LAUNCH[dec.launch_key(LAYOUT, 4, True)] == dec.DEFAULT_LAUNCH


@pytest.mark.skipif(DEVICE != "cuda", reason="needs CUDA")
def test_real_timing(monkeypatch):
    monkeypatch.setattr(dec, "LAUNCH", {})
    times = run()
    assert len(times) == len(tune.CANDIDATES) and all(t > 0 for t in times.values())


def test_warm_prefill_only_reads_the_cache():
    store, _, _ = build(2, 64, 64, 4, [70], [4])
    before = store.pages.clone()
    tune.warm_prefill(store, 8, 64**-0.5, torch.bfloat16)
    assert torch.equal(store.pages, before)
