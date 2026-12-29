"""EchoKV settings, read from ``ECHOKV_*`` environment variables.

Environment variables reach every vLLM worker process, including the
spawned ones, so the backend can read them wherever vLLM constructs it.

    ECHOKV_ENABLE           1 to install the backend (see plugin.py)
    ECHOKV_AUTO             1 to let the server find its own memory setting: it checks some requests against full precision
                            and moves the average bits so that at most a tenth of them drift more than ECHOKV_CHECK_LIMIT
                            (tuner.py). Everything below then has a default that suits this: ECHOKV_MEM_BITS, the lowest it may
                            go, is what the model's calibration vouches for (3.5 for the shipped tables, 4 without a table);
                            ECHOKV_START_BITS=4; ECHOKV_SCORES=auto with ECHOKV_LIVE=1 (or "generic" without, for a model that
                            has no table); ECHOKV_CHECK_RATE=0.02 (five times that while the bits still move)
    ECHOKV_AUTO_SHARE       share of requests that may drift more than the limit (default 0.1)
    ECHOKV_MEM_BITS         memory budget, average bits/element over all layers: anything from
                            2 to 8, e.g. 3.5 (default 4, or ECHOKV_FIXED_BITS when that is set)
    ECHOKV_SCORES           choose tiers per block, by price (pool.py), from this table of how much
                            blocks matter: a name from score_tables/, a file, "auto" (the table named
                            like the model) or "generic". The
                            canary and controller are then off. Default: unset for budgets 2, 4, 6
                            and 8 (the controller picks a tier per layer), "generic" for others
    ECHOKV_LIVE             1 to let the running requests' own queries correct that table, block by
                            block (live.py). Needs a calibrated table, i.e. not "generic"
    ECHOKV_LIVE_INTERVAL    steps between measurements of generating requests, which costs ~3% of the
                            speed (default 0: never); every prompt is measured once it has been read
    ECHOKV_INIT_BITS        starting tier for every layer (default: highest tier
                            the budget gives every block, i.e. 8, 4, 4, 2 for
                            budgets 8, 6, 4, 2)
    ECHOKV_MAX_BITS         highest tier the controller may pick (default: 8 for budgets 8
                            and 6, else the budget: more would only shrink other blocks)
    ECHOKV_FIXED_BITS       pin every layer to this tier, controller off (static baselines)
    ECHOKV_FROZEN           1 to keep tiers fixed while the canary keeps measuring
    ECHOKV_TAU0             per-layer canary KL budget (default 0.01)
    ECHOKV_L0               reference context length for τ scaling (default 4096)
    ECHOKV_TAU_SCALING      none (default) or sqrt: τ0·sqrt(max(L, L0)/L0)
    ECHOKV_ALPHA            EMA weight of the newest sample (default 0.1)
    ECHOKV_CANARY_INTERVAL  fire every N model steps, all layers together (default 64)
    ECHOKV_KREF_WINDOW      K_ref ring size in tokens (default 64)
    ECHOKV_CANARY_MAX_Q     decode queries sampled per fire (default 8)
    ECHOKV_K_GROUP          tokens per per-channel K group (default 32; a power of 2,
                            >= 16, dividing the block size)
    ECHOKV_V_GROUP          head_dim elements per per-token V group (default 32)
    ECHOKV_RESIDUAL_SLOTS   open-K-group slots per layer (default max_num_seqs + 16)
    ECHOKV_START_BITS       the average bits/element to start with, from ECHOKV_MEM_BITS to 8 (default: the same).
                            ``control.set_bits`` changes it while the server runs (capacity.py)
    ECHOKV_HOST_GIB         CPU memory (GiB, per GPU) for spare copies of blocks that give up precision, so that they get it back when a
                            request reads them again or memory frees up (spare.py). Needs ECHOKV_SCORES or
                            ECHOKV_FIXED_BITS. Copies are INT4 at most. Default 0: precision given up is gone. With prefix
                            caching the blocks vLLM drops go there too, and come back when a prompt needs them (host_tier.py);
                            ECHOKV_HOST_EVICTED=0 turns that part off

Quality checks on live traffic (check.py). They also work on stock vLLM, with ECHOKV_ENABLE=0:

    ECHOKV_CHECK_RATE       share of requests to check, e.g. 0.01 (default: unset, no checks at all). A request can refuse
                            its check with ``extra_args={"echokv_check": False}``. 0: only those that ask for one with True
    ECHOKV_CHECK_ASKED      1 to grant requests the checks they ask for. Each costs a prefill of the whole prompt, so not for
                            clients you do not trust (default: 1 if ECHOKV_CHECK_RATE=0, else 0)
    ECHOKV_CHECK_LIMIT      drift a request may have, KL in nats per token (default 0.002: 7-8B models at INT4 mostly
                            drift more, at 3.5 bits live mostly less). Only counted, unless ECHOKV_AUTO=1
    ECHOKV_CHECK_LOG        append every result to this file, one JSON object per line
    ECHOKV_CHECK_EVERY      a line in the server's log every so many checks (default 20)
    ECHOKV_CHECK_SEED       which requests are picked (default: at random)

Read elsewhere: ECHOKV_CUDAGRAPH=0 keeps attention out of full CUDA graphs
(backend.py), ECHOKV_CHECK_HOST_SLOTS=1 checks the host slot mapping every
step (backend.py), ECHOKV_AUTOTUNE=0 skips timing the decode kernel's launch
configs at startup (kernels/tune.py).
"""

from __future__ import annotations

import difflib
import logging
import os
from dataclasses import dataclass, field

from echokv_vllm.controller import ControllerParams
from echokv_vllm.quant import SUPPORTED_BITS

logger = logging.getLogger("vllm.echokv")

FLAGS = ("ENABLE", "AUTO", "LIVE", "FROZEN", "HOST_EVICTED", "CUDAGRAPH", "CHECK_HOST_SLOTS", "CHECK_ASKED", "AUTOTUNE", "DISABLE_TRITON", "ANY_VLLM")
NAMES = FLAGS + (
    "AUTO_SHARE", "AUTO_FLOOR", "MEM_BITS", "SCORES", "LIVE_INTERVAL", "INIT_BITS", "MAX_BITS", "FIXED_BITS", "TAU0", "L0", "TAU_SCALING", "ALPHA",
    "CANARY_INTERVAL", "KREF_WINDOW", "CANARY_MAX_Q", "K_GROUP", "V_GROUP", "RESIDUAL_SLOTS", "START_BITS", "HOST_GIB",
    "CHECK_RATE", "CHECK_LIMIT", "CHECK_LOG", "CHECK_EVERY", "CHECK_SEED",
    "GPU_UTIL", "OUT", "TAU_BUDGET", "VLLM_PLUGIN", "WARMUP_JSONL",  # the benchmarks' own
)


@dataclass(frozen=True)
class EchoKVConfig:
    mem_bits: float = 4
    k_group: int = 32
    v_group: int = 32
    residual_slots: int | None = None
    canary_interval: int = 64
    kref_window: int = 64
    canary_max_q: int = 8
    controller: ControllerParams = field(default_factory=ControllerParams)
    scores: str = "generic"  # what blocks are worth when memory runs out
    priced: bool = False  # ... and also when they open, instead of the controller's tier
    live: bool = False  # ... corrected by measuring
    live_interval: int = 0
    start_bits: float | None = None  # None: mem_bits
    host_gib: float = 0
    host_evicted: bool = True
    auto_share: float | None = None  # ECHOKV_AUTO: share of requests that may drift too far. None: the bits stay as set


@dataclass(frozen=True)
class CheckConfig:
    rate: float = 0.0
    limit: float = 0.002
    log: str | None = None
    every: int = 20
    seed: int | None = None
    asked: bool = True  # clients may ask for checks


def check_names() -> None:
    """A misspelled setting would otherwise do nothing, silently."""
    for name in os.environ:
        if name.startswith("ECHOKV_") and name[7:] not in NAMES:
            near = difflib.get_close_matches(name[7:], NAMES, 1)
            logger.warning("EchoKV: there is no setting %s%s", name, f". Did you mean ECHOKV_{near[0]}?" if near else "")
    for name in FLAGS:
        if os.environ.get(f"ECHOKV_{name}", "") not in ("", "0", "1"):
            raise ValueError(f"ECHOKV_{name} must be 0 or 1, got {os.environ[f'ECHOKV_{name}']}")
    if _get("ECHOKV_AUTO", "0", str) == "1" and _get("ECHOKV_ENABLE", "0", str) != "1":
        raise ValueError("ECHOKV_AUTO=1 needs ECHOKV_ENABLE=1")


def _get(name: str, default, cast):
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else cast(raw)


def default_init_bits(mem_bits: float) -> int:
    """Highest tier every block can hold under the budget (INT4 is +0.7% perplexity at 8B)."""
    return max((b for b in SUPPORTED_BITS if b <= mem_bits), default=2)


def auto() -> bool:
    return _get("ECHOKV_AUTO", "0", str) == "1" and _get("ECHOKV_ENABLE", "0", str) == "1"


def load_check() -> CheckConfig | None:
    """None: no checks, not even on request."""
    rate = _get("ECHOKV_CHECK_RATE", 0.02 if auto() else None, float)
    if rate is None:
        return None
    cfg = CheckConfig(
        rate=rate, limit=_get("ECHOKV_CHECK_LIMIT", CheckConfig.limit, float), log=_get("ECHOKV_CHECK_LOG", None, str),
        every=_get("ECHOKV_CHECK_EVERY", 20, int), seed=_get("ECHOKV_CHECK_SEED", None, int),
        asked=_get("ECHOKV_CHECK_ASKED", "0" if rate else "1", str) == "1",
    )
    if not 0 <= rate <= 1 or cfg.limit <= 0 or cfg.every < 1:
        raise ValueError("ECHOKV_CHECK_RATE must be from 0 to 1, ECHOKV_CHECK_LIMIT above 0 and ECHOKV_CHECK_EVERY at least 1")
    return cfg


def load_config() -> EchoKVConfig:
    fixed, tune = _get("ECHOKV_FIXED_BITS", None, int), auto()
    if tune and fixed is not None:
        raise ValueError("ECHOKV_AUTO moves the bits and ECHOKV_FIXED_BITS pins them: set one")
    # AUTO_FLOOR: not for users. Set by plugin.py, which knows the model, for all of vLLM's processes to read.
    # A pinned tier with no explicit budget gets a budget that holds it.
    mem_bits = _get("ECHOKV_MEM_BITS", _get("ECHOKV_AUTO_FLOOR", 4, float) if tune else 4 if fixed is None else max(fixed, 2), float)
    scores = _get("ECHOKV_SCORES", "auto" if tune else None if mem_bits in (2, 4, 6, 8) or fixed is not None else "generic", str)
    if scores is not None and fixed is not None:
        raise ValueError("ECHOKV_SCORES chooses tiers and ECHOKV_FIXED_BITS pins them: set one")
    params = ControllerParams(
        tau0=_get("ECHOKV_TAU0", 0.01, float),
        l0=_get("ECHOKV_L0", 4096, int),
        tau_scaling=_get("ECHOKV_TAU_SCALING", "none", str),
        alpha=_get("ECHOKV_ALPHA", 0.1, float),
        init_bits=_get("ECHOKV_INIT_BITS", default_init_bits(mem_bits), int),
        fixed_bits=fixed,
        frozen=_get("ECHOKV_FROZEN", "0", str) == "1",
        max_bits=_get("ECHOKV_MAX_BITS", 8 if mem_bits >= 6 else default_init_bits(mem_bits), int),
    )
    for name, b in (("ECHOKV_INIT_BITS", params.init_bits), ("ECHOKV_FIXED_BITS", fixed), ("ECHOKV_MAX_BITS", params.max_bits)):
        if b is not None and b not in SUPPORTED_BITS:
            raise ValueError(f"{name} must be one of {SUPPORTED_BITS}, got {b}")
    cfg = EchoKVConfig(
        mem_bits=mem_bits,
        k_group=_get("ECHOKV_K_GROUP", 32, int),
        v_group=_get("ECHOKV_V_GROUP", 32, int),
        residual_slots=_get("ECHOKV_RESIDUAL_SLOTS", None, int),
        canary_interval=_get("ECHOKV_CANARY_INTERVAL", 64, int),
        kref_window=_get("ECHOKV_KREF_WINDOW", 64, int),
        canary_max_q=_get("ECHOKV_CANARY_MAX_Q", 8, int),
        controller=params,
        scores=scores or "generic",
        priced=scores is not None,
        live=_get("ECHOKV_LIVE", "1" if tune and scores != "generic" else "0", str) == "1",
        live_interval=_get("ECHOKV_LIVE_INTERVAL", 0, int),
        start_bits=_get("ECHOKV_START_BITS", max(4.0, mem_bits) if tune else None, float),
        host_gib=_get("ECHOKV_HOST_GIB", 0, float),
        host_evicted=_get("ECHOKV_HOST_EVICTED", "1", str) == "1",
        auto_share=_get("ECHOKV_AUTO_SHARE", 0.1, float) if tune else None,
    )
    if cfg.live and not cfg.priced:
        raise ValueError("ECHOKV_LIVE=1 needs ECHOKV_SCORES, a calibrated score table")
    if cfg.host_gib < 0 or (cfg.host_gib and not cfg.priced and fixed is None):
        raise ValueError("ECHOKV_HOST_GIB must not be negative, and needs ECHOKV_SCORES or ECHOKV_FIXED_BITS")
    if tune and not 0 < cfg.auto_share < 1:
        raise ValueError("ECHOKV_AUTO_SHARE must be between 0 and 1")
    if params.tau_scaling not in ("none", "sqrt"):
        raise ValueError("ECHOKV_TAU_SCALING must be none or sqrt")
    if not 2 <= cfg.mem_bits <= 8:
        raise ValueError(f"ECHOKV_MEM_BITS must be from 2 to 8, got {cfg.mem_bits}")
    if cfg.start_bits is not None and not (cfg.priced and cfg.mem_bits <= cfg.start_bits <= 8):
        raise ValueError("ECHOKV_START_BITS must be from ECHOKV_MEM_BITS to 8, and needs ECHOKV_SCORES")
    if cfg.canary_interval < 1 or cfg.live_interval < 0:
        raise ValueError("ECHOKV_CANARY_INTERVAL must be >= 1 and ECHOKV_LIVE_INTERVAL >= 0")
    if cfg.k_group < 16 or cfg.k_group & (cfg.k_group - 1):
        # The kernels tile K groups for tl.dot (>= 16) with power-of-2 ranges.
        raise ValueError(f"ECHOKV_K_GROUP must be a power of 2 and >= 16, got {cfg.k_group}")
    if cfg.kref_window < cfg.k_group:
        raise ValueError("ECHOKV_KREF_WINDOW must be >= ECHOKV_K_GROUP")
    return cfg
