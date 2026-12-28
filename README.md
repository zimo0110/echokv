# EchoKV

EchoKV makes the memory an LLM uses for past tokens (the KV cache) smaller, so a GPU can serve more
requests at once. It is a plugin for stock vLLM 0.32.0 (`echokv_vllm/`, no fork) that stores each
layer's cache at INT8, INT4 or INT2, and can choose the precision live.

## Where it stands (2026-12-27)

Llama-3.1-8B on one H100, with the same 8 GiB of cache memory for every configuration:

| | stock vLLM | EchoKV INT4 | EchoKV live, 6-bit budget |
|---|---:|---:|---:|
| tokens the cache holds | 65,536 | 195,072 (**2.98x**) | 139,456 (2.13x) |
| 1K in / 1K out, tokens per second | 3,530 | 5,356 (**1.52x**) | 5,136 (1.45x) |
| 8K prompts, 16 users, tokens per second | 463 | 614 (**1.33x**) | 615 (1.33x) |
| the same: median wait for the first token | 4.8 s | **1.3 s** | 1.3 s |
| the same: median time per output token | **12 ms** | 21 ms | 21 ms |
| extra loss on WikiText, 2K context (nats) | 0 | +0.0050 | +0.0050 |

- **Works:** the storage and the GPU kernels. INT4 beat stock's throughput in every H100 test
  of the current kernels, for a very small loss in quality.
- **Does not work yet:** choosing precisions live. It has not beaten fixed INT4 on any test.
  **This is where help is wanted:** see
  [docs/IMPROVING_THE_CONTROLLER.md](docs/IMPROVING_THE_CONTROLLER.md).
- **Limits of these numbers:** one run per configuration, random-token prompts for speed, a small cache
  on purpose, and quality measured only as loss on WikiText. 70B was last measured before
  these kernels, when it was slightly slower than stock.

The paper drafts in this repo (`paper/`, `PAPER_DRAFT.md`) describe an older version, and their main
accuracy claim did not hold up when repeated. Use the documents below instead.

| Read | For |
|---|---|
| [docs/IMPROVING_THE_CONTROLLER.md](docs/IMPROVING_THE_CONTROLLER.md) | how precisions are chosen, what is wrong, ideas, how to test one |
| [RESULTS.md](RESULTS.md) | every measurement, with links to raw files |
| [docs/NEXT_RUNS.md](docs/NEXT_RUNS.md) | what to run next on Modal, with commands and prices |
| [docs/ECHOKV_VLLM_PLUGIN.md](docs/ECHOKV_VLLM_PLUGIN.md) | the design and its limitations |
| [CLAUDE.md](CLAUDE.md) | status, what was tried and failed, rules the code depends on |
| [LOGS/](LOGS/) | work log per session; the latest is `session_20261226_15.md` |

## Run the GPU validation

On a Linux machine with an NVIDIA GPU (H100/A100 80GB recommended):

```bash
git clone git@github.com:zimo0110/echokv.git && cd echokv
export HF_TOKEN=hf_...     # a token whose account accepted the Llama 3.1 license
bash scripts/echokv_gpu_validate.sh                                  # Llama-3.1-8B, 1 GPU
MODEL=meta-llama/Llama-3.1-70B-Instruct TP=4 bash scripts/echokv_gpu_validate.sh   # 4 GPUs
```

The script installs everything itself (uv, Python 3.12, vLLM 0.32.0, this
plugin) into `.venv-gpu/`, then runs the unit tests (Triton kernels on the
GPU), an end-to-end vLLM test, a WikiText quality sweep and a
throughput/KV-capacity benchmark against stock vLLM. All output goes to
`results/echokv_gpu/<model>/`; send that folder back. A failing step is
logged and the rest still run.

Needs: ~100 GB free disk for 8B (~300 GB for 70B), internet access for
pip and Hugging Face.

To compare with stock vLLM on one H100 (all steps, about 80 minutes):

```bash
bash scripts/echokv_lambda_h100.sh                                             # on the GPU machine
modal run --detach scripts/modal_bench_h100.py --script fast --hours 2         # or on Modal, from anywhere
```

## Use it

```bash
pip install vllm==0.32.0 && pip install -e .
ECHOKV_ENABLE=1 python -c '
from vllm import LLM
llm = LLM("meta-llama/Llama-3.1-8B-Instruct", attention_config={"backend": "CUSTOM"})
print(llm.generate("The capital of Japan is")[0].outputs[0].text)'
```

Settings are `ECHOKV_*` environment variables (see `echokv_vllm/config.py`),
e.g. `ECHOKV_MEM_BITS` for the memory budget (default 4 bits: INT4, about 3× the
KV capacity for +0.5-0.7% perplexity at 8B; 8 for INT8), `ECHOKV_TAU0` for the
quality/memory trade-off.

## Repo layout

| Folder | What is in it |
|---|---|
| `echokv_vllm/` | the plugin: cache store, canary, controller, vLLM backend |
| `echokv_vllm/kernels/` | the GPU kernels (Triton): decode, prefill, write, startup tuning |
| `tests/echokv_vllm/` | its tests (`pytest tests/echokv_vllm`; `-m slow` boots vLLM) |
| `evaluation/serving/echokv_*.py` | benchmarks: throughput, latency, quality, GPU profile |
| `scripts/echokv_*.sh`, `scripts/modal_bench_h100.py` | run those on a GPU machine or on Modal |
| `results/echokv_gpu/` | raw results, logs and GPU traces; [`MODAL_RUNS.md`](results/echokv_gpu/MODAL_RUNS.md) lists the Modal runs |
| `docker/` | run the kernels on a CPU (`triton-interp`) or compile them for an H100 (`triton-compile`) without a GPU |
| `docs/`, `LOGS/` | design documents and work logs |
| `vllm_patches/` | one fix needed only to run vLLM 0.32 on a Mac's CPU |
| everything else | the original research code, paper drafts and older results; the plugin does not use it |
