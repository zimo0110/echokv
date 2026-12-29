"""vLLM general plugin: installs the EchoKV backend when ``ECHOKV_ENABLE=1``, and the live quality
checks (check.py), which stock vLLM can run too, when ``ECHOKV_CHECK_RATE`` is set.

Registered under the ``vllm.general_plugins`` entry point, so vLLM calls
``register`` in every process (engine core and each worker) before any
model is built. vLLM is made to use the backend unless the user chose
another one (``attention_config={"backend": "CUSTOM"}`` does it by hand);
the CPU platform always picks ``CPU_ATTN``, so there we override that slot
instead.
"""

from __future__ import annotations

import os

VLLM = "0.32."
BACKEND_PATH = "echokv_vllm.backend.EchoKVAttentionBackend"


def register() -> None:
    from echokv_vllm.config import check_names

    check_names()
    enabled = os.environ.get("ECHOKV_ENABLE", "0") == "1"
    if enabled or os.environ.get("ECHOKV_CHECK_RATE"):
        _check_version()
        from echokv_vllm.engine import install as install_engine

        install_engine()
    if not enabled:
        return
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    from echokv_vllm.host_slots import install

    install()
    register_backend(AttentionBackendEnum.CUSTOM, BACKEND_PATH)
    if current_platform.is_cpu():
        register_backend(AttentionBackendEnum.CPU_ATTN, BACKEND_PATH)
    _prepare_engines()


def _check_version() -> None:
    import vllm

    if not vllm.__version__.startswith(VLLM) and os.environ.get("ECHOKV_ANY_VLLM") != "1":
        raise RuntimeError(f"EchoKV changes parts of vLLM {VLLM}x that differ between versions; this is {vllm.__version__}. ECHOKV_ANY_VLLM=1 tries anyway.")


def _prepare_engines() -> None:
    """What has to be known before vLLM starts its processes: the backend, and with ECHOKV_AUTO the fewest bits for this model."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    create = EngineArgs.create_engine_config
    if getattr(create, "_echokv", False):
        return

    def create_engine_config(self, *args, **kwargs):
        if self.attention_backend is None and self.attention_config.backend is None and not current_platform.is_cpu():
            self.attention_backend = AttentionBackendEnum.CUSTOM
        os.environ["ECHOKV_AUTO_FLOOR"] = f"{auto_floor(self.model):g}"
        return create(self, *args, **kwargs)

    create_engine_config._echokv = True
    EngineArgs.create_engine_config = create_engine_config


def auto_floor(model: str) -> float:
    """What the calibration of the model's score table vouches for; INT4's memory without one. At 3 bits, below all shipped tables' 3.5,
    Llama-3.1-8B and Qwen3-8B lost facts that INT4 keeps, about one in 96 (RESULTS.md), and a check of the average drift can miss that."""
    from echokv_vllm.scores import find_table, safe_bits

    try:
        return safe_bits(find_table(os.environ.get("ECHOKV_SCORES") or "auto", model)) or 4.0
    except ValueError:
        return 4.0
