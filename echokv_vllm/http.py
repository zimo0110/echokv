"""See and steer a running ``vllm serve``, over HTTP.

vLLM only loads plugins that add routes when it is told to by name:

    VLLM_PLUGINS=echokv,echokv_http ECHOKV_ENABLE=1 ECHOKV_AUTO=1 vllm serve ...

    curl localhost:8000/echokv                                  # everything control.engine_state knows, as JSON
    curl localhost:8000/echokv/metrics                          # the numbers to watch, for Prometheus
    curl -X POST localhost:8000/echokv/bits -d '{"bits": 6}'     # hold 6 bits per value from now on
    curl -X POST localhost:8000/echokv/bits -d '{"bits": null}'  # let the checks decide again (ECHOKV_AUTO)

The routes have no protection of their own: like vLLM's /metrics, keep them off the public network.
"""

from echokv_vllm import control

METRICS = {  # name: (help, where in engine_state)
    "bits": ("Average bits per cached value asked for", ("capacity", "bits")),
    "bits_in_force": ("The same for the blocks in use now: a change completes as requests finish", ("capacity", "bits_in_force")),
    "real_bits": ("Average bits per value that running requests have", ("capacity", "real_bits")),
    "cache_tokens": ("Tokens the KV cache holds at this setting", ("capacity", "tokens")),
    "preempted_total": ("Requests preempted since the start", ("capacity", "preempted")),
    "checks_total": ("Requests compared with full precision since the start", ("check", "total")),
    "checks_skipped_total": ("Picked requests that could not be checked: structured output, images, adapters and the like", ("check", "skipped")),
    "drift": ("Mean drift of the last checked requests, KL in nats per token", ("check", "recent", "kl")),
    "over_limit_ratio": ("Share of the last checked requests over the limit", ("check", "recent", "over")),
    "limit": ("ECHOKV_CHECK_LIMIT", ("check", "limit")),
    "limit_unreachable": ("1: more bits do not help or are not to be had, and too many requests drift too far", ("tuner", "stuck")),
}


def metrics(state: dict) -> str:
    out = []
    for name, (text, path) in METRICS.items():
        x = state
        for key in path:
            x = x.get(key) if x else None
        if x is not None:
            out += [f"# HELP echokv_{name} {text}", f"# TYPE echokv_{name} {'counter' if name.endswith('_total') else 'gauge'}", f"echokv_{name} {float(x):g}"]
    return "\n".join(out) + "\n"


class Endpoint:
    """vLLM's ``vllm.endpoint_plugins`` interface."""

    name = "echokv_http"
    required_tasks = ("generate",)

    def attach_router(self, app) -> None:
        from fastapi import APIRouter, HTTPException, Request
        from fastapi.responses import PlainTextResponse

        router = APIRouter()

        @router.get("/echokv")
        async def state(raw: Request):
            return await control.engine_state(raw.app.state.echokv_engine)

        @router.get("/echokv/metrics")
        async def prometheus(raw: Request):
            return PlainTextResponse(metrics(await control.engine_state(raw.app.state.echokv_engine)))

        @router.post("/echokv/bits")
        async def bits(raw: Request):
            try:
                body = await raw.json()
                want = body["bits"]
                want = None if want is None else float(want)
            except (ValueError, TypeError, KeyError):
                raise HTTPException(400, 'send {"bits": a number} to hold a setting, or {"bits": null} to let the checks decide') from None
            try:
                return await control.set_bits(raw.app.state.echokv_engine, want)
            except Exception as e:  # raised in the engine: it says what is wrong
                raise HTTPException(400, str(e)) from None

        app.include_router(router)

    async def init_state(self, engine_client, state, args) -> None:
        state.echokv_engine = engine_client
