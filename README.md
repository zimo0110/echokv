# EchoKV

EchoKV makes the memory an LLM uses for past tokens (the KV cache) smaller, so a GPU can serve more
requests at once. It is a plugin for stock vLLM 0.32.0 (`echokv_vllm/`, no fork). INT4 treats the whole cache
alike; EchoKV gives every 64-token block of every layer INT8, INT4 or INT2, by how much the output depends on it.

## Where it stands (2026-12-29)

At 3.5 bits on average with live scores, one H100, the same cache memory for every column:

| | stock vLLM | INT4 | **EchoKV** |
|---|---:|---:|---:|
| **Llama-3.1-8B:** tokens the cache holds | 1x | 2.98x | **3.31x** |
| tokens per second, 1K in / 1K out | 1x | 1.54x | **1.76x** |
| tokens per second, 8K in / 1K out | 1x | **1.78x** | 1.77x |
| drift from the full-precision model (KL x 1000) | 0 | 2.43 | **1.20** |
| **Qwen3-8B:** tokens the cache holds | 1x | 2.95x | **3.28x** |
| tokens per second, 1K in / 1K out | 1x | 1.52x | **1.55x** |
| tokens per second, 8K in / 1K out | 1x | 1.69x | **1.90x** |
| drift from the full-precision model (KL x 1000) | 0 | 3.11 | **2.22** |
| facts found in 8K prompts, both models | 96/96 | 96/96 | 96/96 |

**Against what vLLM has built in** (2026-12-29, one H100, Llama-3.1-8B, the same 8 GiB of cache, 1K prompts; [details](RESULTS.md)):

| | stock | vLLM FP8 | vLLM INT4 | **EchoKV INT4** | **EchoKV auto** |
|---|---:|---:|---:|---:|---:|
| tokens the cache holds | 1x | 2x | 3.8x | 3x | 3x |
| speed | 1x | 1.39x | 1.10x | 1.37x | 1.31x |
| drift from the original model (KL x 1000) | 0 | 6.6 | 12.6 | 3.1 | **1.5** |
| right answers, 1,319 math questions | 78.8% | - | 75.6% | 78.2% | 77.9% |

The columns come from four sessions, each measured against stock; FP8 from a shorter run. In short: EchoKV stays closest to the original model and holds more than FP8, but FP8 is as fast with short prompts and
**19% faster with 8K prompts and a 40 GiB cache** (2026-12-30). On 921 math and code questions EchoKV INT4 matches stock (79.0% against 78.9%), FP8 gets 77.1% (p = 0.036). If your cache is not full, you need none of this.

**A server that sets its own bits:** `ECHOKV_ENABLE=1 ECHOKV_AUTO=1 ECHOKV_HOST_GIB=16 vllm serve MODEL --block-size 64`. It checks a few percent of its requests against full precision and uses more bits when they
drift too far, fewer when they do not ([guide](docs/ECHOKV_VLLM_PLUGIN.md#a-server-that-sets-its-own-bits)). **Experimental:** it is about as good as a fixed 4 bits live, not better, and kept its limit on average but not in every phase of the test.
It spares you from finding the setting, and says so when a limit cannot be held. JSON and other structured output is not checked. For a setting with more testing behind it:

**INT4 and a prefix cache in CPU memory:** `ECHOKV_ENABLE=1 ECHOKV_FIXED_BITS=4 ECHOKV_HOST_GIB=16` (GiB per GPU; more keeps more documents). It works for any supported model without
calibration: 3.2x the tokens of stock vLLM on the GPU, and second questions about documents the GPU had dropped were answered in 2.5 s instead of 9.1 s (40 documents of 8K tokens, Llama-3.1-8B, one H100, two sessions).

**The option, live 3.5 bits:** `ECHOKV_ENABLE=1 ECHOKV_MEM_BITS=3.5 ECHOKV_SCORES=auto ECHOKV_LIVE=1 ECHOKV_HOST_GIB=16`. Another 11% of room, about 10% more speed under load and less drift than INT4 (half on Llama, 0.7x on Qwen3), but with
the same CPU memory it keeps fewer dropped documents (80% against 95%). A new model needs one calibration command first ([how](docs/ECHOKV_VLLM_PLUGIN.md#a-new-model)).

The table above and the list below are about live 3.5 bits.

- **What it gives:** 11% more room than INT4, and an output closer to the original.
- **What is not shown:** better answers than INT4's, which are already good. At 3 bits, text is no closer to the original than with INT4.
- **Known weak spot:** at 3.5 bits Mistral-7B lost 1 of 96 facts that INT4 keeps. Fixed, and confirmed on a GPU for Mistral-7B and Qwen3-8B; 96 facts per model are too few to rule out more.
- **Limits of these numbers:** one run each, some from different sessions, random-token prompts for speed, a small cache on purpose,
  four 7-8B models (all in RESULTS.md). At 32K prompts the speed equals INT4's. With 32 users each token after the first takes 11-13% longer than with INT4, and 1.6-2.9x as long as with stock vLLM, which
  serves far fewer at a time.

The paper drafts in this repo (`paper/`, `PAPER_DRAFT.md`) describe an older version, and their main
accuracy claim did not hold up when repeated. Use the documents below instead.

| Read | For |
|---|---|
| [docs/IMPROVING_THE_CONTROLLER.md](docs/IMPROVING_THE_CONTROLLER.md) | how precisions are chosen, what is wrong, ideas, how to test one |
| [RESULTS.md](RESULTS.md) | every measurement, with links to raw files |
| [docs/SELF_TUNING.md](docs/SELF_TUNING.md) | how the server finds its memory setting from a quality limit: the plan and what came of it |
| [docs/NEXT_RUNS.md](docs/NEXT_RUNS.md) | what to run next on Modal, with commands and prices |
| [docs/ECHOKV_VLLM_PLUGIN.md](docs/ECHOKV_VLLM_PLUGIN.md) | the design and its limitations |
| [CLAUDE.md](CLAUDE.md) | status, what was tried and failed, rules the code depends on |
| [LOGS/](LOGS/) | work log per session; the latest is `session_20261229_30.md` |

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
