"""Boots real vLLM with the EchoKV backend. Slow (~1 min on CPU); run with ``pytest -m slow``."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

DRIVER = Path(__file__).resolve().parents[2] / "evaluation" / "serving" / "echokv_plugin_smoke.py"
MAX_TOKENS = 120


def run_smoke(tmp_path, *extra) -> dict:
    out = tmp_path / "smoke.json"
    subprocess.run(
        [sys.executable, str(DRIVER), "--tau0", "0.6", "--interval", "8", "--max-tokens", str(MAX_TOKENS),
         "--mem-bits", "8", "--init-bits", "8",
         "--out", str(out), *extra],
        check=True,
        cwd=tmp_path,
        # Every step: plan from the host slot mapping and check it against vLLM's.
        env=dict(os.environ, ECHOKV_CHECK_HOST_SLOTS="1"),
    )
    e = json.loads(out.read_text())["echokv"]
    st = e["state"]
    assert e["ranks_agree"]
    assert all(layer["fires"] > 0 for layer in st["layers"])
    # The loose budget moves some layers to INT4 mid-generation, so those
    # layers must hold blocks at two tiers at once.
    assert any(sum(1 for v in layer["blocks_opened"].values() if v) > 1 for layer in st["layers"])
    assert all(len(t.strip()) > 0 for t in e["texts"])
    return st


@pytest.mark.slow
def test_live_mixed_tiers_in_vllm(tmp_path):
    pytest.importorskip("vllm")
    run_smoke(tmp_path)


@pytest.mark.slow
def test_decode_steps_replay_cuda_graphs(tmp_path):
    """With CUDA graphs on, decode-only steps replay a full graph: the canary
    and controller still work, and forward() runs only for the mixed steps."""
    pytest.importorskip("vllm")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    st = run_smoke(tmp_path, "--cudagraph", "--dtype", "bfloat16")  # as real models run
    assert all(layer["forward_calls"] < MAX_TOKENS // 2 for layer in st["layers"])


@pytest.mark.slow
def test_cuda_graph_decode_matches_eager(tmp_path):
    """Replayed graphs must read the step's metadata, not a stale buffer: greedy
    text with graphs on tracks the eager run. CUDA graphs also bring
    torch.compile, which can move bf16 rounding, so this compares long shared
    prefixes rather than exact text; corrupted KV derails within a few tokens."""
    pytest.importorskip("vllm")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    def texts(*extra):
        out = tmp_path / f"smoke{len(extra)}.json"
        subprocess.run(
            [sys.executable, str(DRIVER), "--fixed-bits", "8", "--dtype", "bfloat16",
             "--max-tokens", str(MAX_TOKENS), "--out", str(out), *extra],
            check=True,
            cwd=tmp_path,
        )
        return json.loads(out.read_text())["echokv"]["texts"]

    eager, graphs = texts(), texts("--cudagraph")

    def shared(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    prefixes = [shared(a, b) for a, b in zip(eager, graphs)]
    assert sum(n >= 100 for n in prefixes) >= len(prefixes) - 1, prefixes


@pytest.mark.slow
@pytest.mark.parametrize("graphs", [False, True])
def test_full_cache_shrinks_old_blocks_in_vllm(tmp_path, graphs):
    """INT8 blocks under a 6-bit budget in a cache with no room to spare: old blocks
    shrink to INT4, none drops to INT2, and greedy text stays close to a run at INT8."""
    pytest.importorskip("vllm")
    torch = pytest.importorskip("torch")
    if graphs and not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    def run(name, mem_bits, mib):
        out = tmp_path / f"{name}.json"
        subprocess.run(
            [sys.executable, str(DRIVER), "--mem-bits", str(mem_bits), "--init-bits", "8", "--kv-cache-mib", str(mib),
             "--max-model-len", "512", "--max-tokens", "280", "--out", str(out)]
            + (["--cudagraph", "--recycle", "--dtype", "bfloat16"] if graphs else []),
            check=True, cwd=tmp_path, env=dict(os.environ, ECHOKV_FROZEN="1", ECHOKV_CHECK_HOST_SLOTS="1"),
        )
        return json.loads(out.read_text())["echokv"]

    with ThreadPoolExecutor(1 if graphs else 2) as pool:  # two small engines side by side
        tight, roomy = pool.map(run, ("tight", "roomy"), (6, 8), (9, 256))
    if not graphs:  # with graphs, finished requests came before (--recycle): their blocks may drop to INT2
        assert all(x["demoted_blocks"] == 0 for x in tight["state"]["layers"])
    assert sum(x["squeezed_blocks"] for x in tight["state"]["layers"]) > 0
    assert all(x["squeezed_blocks"] == 0 for x in roomy["state"]["layers"])
    assert all(x["tiers_in_sync"] for r in (tight, roomy) for x in r["state"]["layers"])  # the shrinks really ran
    same = [len(os.path.commonprefix([a, b])) for a, b in zip(tight["texts"], roomy["texts"])]
    assert sorted(same)[1] >= 60, same


@pytest.mark.slow
def test_policy_picks_shrinks_in_vllm(tmp_path):
    """A policy set before the first request decides what shrinks: at INT4's memory the default
    would only make INT4 blocks, this one keeps INT8 blocks and pays with INT2."""
    pytest.importorskip("vllm")
    out = tmp_path / "layers.json"
    subprocess.run([sys.executable, str(Path(__file__).with_name("shrink_policy_driver.py")), str(out)],
                   check=True, cwd=tmp_path)
    st = json.loads(out.read_text())
    for x in st["layers"]:
        assert x["tiers_in_sync"] and x["demoted_blocks"] > 0, x
    assert sum(x["blocks_now"]["8"] for x in st["layers"]) > 0


@pytest.mark.slow
@pytest.mark.parametrize("graphs", [False, True])
def test_priced_tiers_at_a_fractional_budget_in_vllm(tmp_path, graphs):
    """3 bits on average, chosen per block: the cache fills up, tiers mix within every layer, the
    device follows the host, and most blocks open at the tier they keep."""
    pytest.importorskip("vllm")
    torch = pytest.importorskip("torch")
    if graphs and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    out = tmp_path / "smoke.json"
    subprocess.run(
        [sys.executable, str(DRIVER), "--mem-bits", "3", "--kv-cache-mib", "9", "--max-model-len", "640", "--block-size", "64",
         "--ignore-eos", "--max-tokens", "440", "--out", str(out)] + (["--cudagraph", "--recycle", "--dtype", "bfloat16"] if graphs else []),
        check=True, cwd=tmp_path, env=dict(os.environ, ECHOKV_SCORES="generic", ECHOKV_CHECK_HOST_SLOTS="1"),
    )
    e = json.loads(out.read_text())["echokv"]
    st = e["state"]
    assert st["priced"] and st["price"] > 0 and st["avg_bits_now"] > 2.5
    now = {b: sum(x["blocks_now"][str(b)] for x in st["layers"]) for b in (2, 4, 8)}
    assert now[4] + 3 * now[8] + st["pool_free"] == st["pool_size"] < 10_000  # every chunk accounted for
    assert now[2] and now[8] and sum(x["demoted_blocks"] for x in st["layers"]) > 0
    for x in st["layers"]:
        assert x["tiers_in_sync"] and sum(n > 0 for n in x["blocks_now"].values()) > 1, x
        assert x["fires"] == 0  # no canary
    assert all(len(t.strip()) > 0 for t in e["texts"])


@pytest.mark.slow
@pytest.mark.parametrize("graphs", [False, True])
def test_live_scores_in_vllm(tmp_path, graphs):
    """Requests' own queries are measured while they run (each measurement checks that rows, blocks and outputs
    belong together), reach the pool, and tiers still add up."""
    pytest.importorskip("vllm")
    torch = pytest.importorskip("torch")
    if graphs and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import numpy as np

    table = np.exp(np.random.default_rng(0).normal(-6, 1, (24, 2, 6)))  # Qwen2.5-0.5B has 24 layers
    np.savez(tmp_path / "table.npz", scores=table.sum(1), static=table, gain=np.full((24, 2), 1e-3), w=[-4.5, 0.2, 0.5], block_size=64)
    out = tmp_path / "smoke.json"
    subprocess.run(
        [sys.executable, str(DRIVER), "--mem-bits", "3", "--kv-cache-mib", "9", "--max-model-len", "640", "--block-size", "64",
         "--ignore-eos", "--max-tokens", "440", "--out", str(out)] + (["--cudagraph", "--recycle", "--dtype", "bfloat16"] if graphs else []),
        check=True, cwd=tmp_path,
        env=dict(os.environ, ECHOKV_SCORES=str(tmp_path / "table.npz"), ECHOKV_LIVE="1", ECHOKV_LIVE_INTERVAL="16", ECHOKV_CHECK_HOST_SLOTS="1"),
    )
    e = json.loads(out.read_text())["echokv"]
    st = e["state"]
    assert st["live_scores"] > 50 and st["blocks_measured"] >= 10
    now = {b: sum(x["blocks_now"][str(b)] for x in st["layers"]) for b in (2, 4, 8)}
    assert now[4] + 3 * now[8] + st["pool_free"] == st["pool_size"] and now[2]
    assert all(x["tiers_in_sync"] for x in st["layers"])
    assert all(len(t.strip()) > 0 for t in e["texts"])
