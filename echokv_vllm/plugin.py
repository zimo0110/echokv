"""vLLM general plugin: installs the EchoKV backend when ``ECHOKV_ENABLE=1``, and the live quality
checks (check.py), which stock vLLM can run too, when ``ECHOKV_CHECK_RATE`` is set.

Registered under the ``vllm.general_plugins`` entry point, so vLLM calls
``register`` in every process (engine core and each worker) before any
model is built. On CUDA select it with ``attention_config={"backend":
"CUSTOM"}``; the CPU platform always picks ``CPU_ATTN``, so there we
override that slot instead.
"""

from __future__ import annotations

import os

BACKEND_PATH = "echokv_vllm.backend.EchoKVAttentionBackend"


def register() -> None:
    enabled = os.environ.get("ECHOKV_ENABLE", "0") == "1"
    if enabled or os.environ.get("ECHOKV_CHECK_RATE"):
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
