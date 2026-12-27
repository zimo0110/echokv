"""The mixed-precision benchmark builds the caches it claims to time."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "evaluation" / "serving"))
import echokv_mixed_bench as mb  # noqa: E402


@pytest.mark.parametrize("runs", [False, True])
@pytest.mark.parametrize("mix", list(mb.MIXES))
def test_mixed_cache_fits_int4_memory(mix, runs):
    tiers = mb.block_tiers(2, 24, mb.MIXES[mix], runs)
    assert tiers.float().mean() == 4.0  # the memory of plain INT4
    store, table = mb.build(2, 24 * mb.BS, tiers, False, "cpu", torch.float32)
    assert torch.equal(store.tag[table.long()].long(), tiers)


def test_shrink_bench_runs():
    r = mb.bench_shrink((1, 2), reps=2, device="cpu", layers=2)
    assert len(r) == 4 and all(x["host_ms"] > 0 for x in r.values())
