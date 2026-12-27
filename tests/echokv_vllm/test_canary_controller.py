import math

import torch

from echokv_vllm.canary import KRefRing, canary_kl
from echokv_vllm.controller import ControllerParams, LayerController


def test_kref_ring_keeps_last_window():
    ring = KRefRing(4)
    assert ring.view() is None
    ring.push(torch.arange(3).float().view(3, 1, 1))
    assert ring.view().shape[0] == 3
    ring.push(torch.arange(3, 9).float().view(6, 1, 1))
    assert ring.view().flatten().tolist() == [5.0, 6.0, 7.0, 8.0]
    ring.push(torch.tensor([9.0]).view(1, 1, 1))
    assert ring.view().flatten().tolist() == [6.0, 7.0, 8.0, 9.0]  # oldest first


def test_canary_kl_is_monotone_in_bits():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(4, 8, 64, generator=g) * 3
    kref = torch.randn(64, 2, 64, generator=g) * 3
    d2, d4, d8 = canary_kl(q, kref, (2, 4, 8), 32, 64**-0.5).tolist()
    assert d2 > d4 > d8 >= 0.0


def test_canary_matches_cache_k_format():
    """δ̂ at b bits is exactly the KL induced by the cache's stored K for those keys."""
    from echokv_vllm.quant import fake_quant_channels

    g = torch.Generator().manual_seed(1)
    q = torch.randn(2, 4, 64, generator=g)
    kref = torch.randn(40, 2, 64, generator=g)  # 40 keys: one whole group of 32 scored
    (d4,) = canary_kl(q, kref, (4,), 32, 0.125).tolist()
    k = kref[8:]
    kq = fake_quant_channels(k, 4, 32)
    qh = q.transpose(0, 1)
    lr = torch.log_softmax(qh @ k.transpose(0, 1).repeat_interleave(2, 0).transpose(1, 2) * 0.125, -1)
    lq = torch.log_softmax(qh @ kq.transpose(0, 1).repeat_interleave(2, 0).transpose(1, 2) * 0.125, -1)
    assert abs(d4 - (lq.exp() * (lq - lr)).sum(-1).mean().item()) < 1e-6


def make(**kw):
    return LayerController(ControllerParams(**kw))


def test_controller_picks_lowest_tier_under_budget():
    c = make(tau0=0.01, l0=4096, alpha=1.0, init_bits=8)
    c.observe({2: 0.5, 4: 0.005, 8: 0.0001}, ctx_len=4096)
    assert c.bits == 4
    c.observe({2: 0.001, 4: 0.0005, 8: 0.0001}, ctx_len=4096)
    assert c.bits == 2
    c.observe({2: 0.5, 4: 0.5, 8: 0.5}, ctx_len=4096)
    assert c.bits == 8  # nothing fits: highest tier
    assert c.transitions == 3


def test_tau_sqrt_scaling_only_loosens():
    c = make(tau0=0.022, l0=4096, tau_scaling="sqrt")
    assert math.isclose(c.tau(4096 * 32), 0.022 * math.sqrt(32))
    assert c.tau(100) == 0.022  # short context: never tighter than tau0
    assert make(tau0=0.022).tau(4096 * 32) == 0.022  # default: no scaling
    c = make(tau0=0.01, l0=4096, alpha=1.0, tau_scaling="sqrt")
    c.observe({2: 0.03, 4: 0.001, 8: 0.0}, ctx_len=4096)
    assert c.bits == 4
    c.observe({2: 0.03, 4: 0.001, 8: 0.0}, ctx_len=4096 * 16)  # τ = 0.04
    assert c.bits == 2


def test_frozen_and_fixed_hold_tier_but_track_ema():
    c = make(alpha=0.5, init_bits=8, frozen=True)
    c.observe({2: 0.0, 4: 0.0, 8: 0.0}, ctx_len=100)
    c.observe({2: 1.0, 4: 1.0, 8: 1.0}, ctx_len=100)
    assert c.bits == 8 and c.ema[2] == 0.5
    c = make(fixed_bits=2)
    c.observe({2: 9.0, 4: 9.0, 8: 9.0}, ctx_len=100)
    assert c.bits == 2


def test_config_defaults_int4_and_pinned_tier_gets_its_budget(monkeypatch):
    from echokv_vllm.config import load_config

    for var in ("ECHOKV_MEM_BITS", "ECHOKV_INIT_BITS", "ECHOKV_FIXED_BITS"):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config()
    assert (cfg.mem_bits, cfg.controller.init_bits) == (4, 4)
    monkeypatch.setenv("ECHOKV_FIXED_BITS", "8")
    assert load_config().mem_bits == 8
    monkeypatch.setenv("ECHOKV_MEM_BITS", "6")
    monkeypatch.delenv("ECHOKV_FIXED_BITS")
    assert load_config().controller.init_bits == 4
    monkeypatch.setenv("ECHOKV_MEM_BITS", "8")
    assert load_config().controller.init_bits == 8


def test_config_rejects_k_groups_the_kernels_cannot_tile(monkeypatch):
    import pytest

    from echokv_vllm.config import load_config

    monkeypatch.delenv("ECHOKV_KREF_WINDOW", raising=False)
    for bad in ("8", "48"):
        monkeypatch.setenv("ECHOKV_K_GROUP", bad)
        with pytest.raises(ValueError, match="ECHOKV_K_GROUP"):
            load_config()
    monkeypatch.setenv("ECHOKV_K_GROUP", "16")
    assert load_config().k_group == 16


def test_controller_stays_within_the_budgets_tier(monkeypatch):
    """INT8 blocks under a 4-bit budget would demote other live blocks to INT2."""
    from echokv_vllm.config import load_config

    c = make(alpha=1.0, init_bits=4, max_bits=4)
    c.observe({2: 9.0, 4: 9.0, 8: 9.0}, ctx_len=100)
    assert c.bits == 4
    for var in ("ECHOKV_INIT_BITS", "ECHOKV_FIXED_BITS", "ECHOKV_MAX_BITS"):
        monkeypatch.delenv(var, raising=False)
    for budget, top in ((2, 2), (4, 4), (6, 8), (8, 8)):
        monkeypatch.setenv("ECHOKV_MEM_BITS", str(budget))
        assert load_config().controller.max_bits == top


def test_budget_may_be_a_fraction_and_scores_turn_pricing_on(monkeypatch):
    import pytest

    from echokv_vllm.config import load_config

    for var in ("ECHOKV_INIT_BITS", "ECHOKV_FIXED_BITS", "ECHOKV_MAX_BITS", "ECHOKV_SCORES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ECHOKV_MEM_BITS", "3.5")  # no single tier fits it: per block
    cfg = load_config()
    assert (cfg.mem_bits, cfg.priced, cfg.scores) == (3.5, True, "generic")
    monkeypatch.setenv("ECHOKV_MEM_BITS", "4")
    assert not load_config().priced
    monkeypatch.setenv("ECHOKV_SCORES", "llama-3.1-8b-instruct")
    assert load_config().priced and load_config().scores == "llama-3.1-8b-instruct"
    monkeypatch.setenv("ECHOKV_FIXED_BITS", "4")
    with pytest.raises(ValueError, match="set one"):
        load_config()
    monkeypatch.delenv("ECHOKV_SCORES")
    for bad in ("1", "9"):
        monkeypatch.setenv("ECHOKV_MEM_BITS", bad)
        with pytest.raises(ValueError, match="from 2 to 8"):
            load_config()


def test_unsupported_vllm_features_are_refused():
    from types import SimpleNamespace

    import pytest

    backend = pytest.importorskip("echokv_vllm.backend")
    awake = SimpleNamespace(enable_sleep_mode=False)
    backend._check_supported(SimpleNamespace(speculative_config=None, kv_transfer_config=None, model_config=awake))
    with pytest.raises(NotImplementedError, match="speculative"):
        backend._check_supported(SimpleNamespace(speculative_config=object(), kv_transfer_config=None, model_config=awake))
    with pytest.raises(NotImplementedError, match="KV transfer"):
        backend._check_supported(SimpleNamespace(speculative_config=None, kv_transfer_config=object(), model_config=awake))
    with pytest.raises(NotImplementedError, match="sleep"):
        backend._check_supported(SimpleNamespace(speculative_config=None, kv_transfer_config=None,
                                                 model_config=SimpleNamespace(enable_sleep_mode=True)))


def test_store_is_dropped_with_vllms_profiling_cache():
    import pytest

    backend = pytest.importorskip("echokv_vllm.backend")
    impl = backend.EchoKVAttentionImpl.__new__(backend.EchoKVAttentionImpl)
    impl.store = object()
    assert hasattr(impl, "_k_scale_cache")  # vLLM's cleanup checks this, then assigns None
    impl._k_scale_cache = None
    assert impl.store is None
