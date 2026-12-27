# EchoKV

Mixed-precision KV cache (INT8 / INT4 / INT2 per layer, chosen live by a canary-driven
controller) for vLLM. It ships as an attention-backend **plugin**, `echokv_vllm/`, on stock
vLLM 0.32.0 with no fork.

**Goal: something that really works in vLLM, not paper numbers.** Decide technical questions by
measuring, and compare against stock vLLM.

Status below is as of 2026-12-26; the last code and GPU results are from 2026-11-03.
Update this file when a new round lands. Full numbers live in [RESULTS.md](RESULTS.md).

## Where things stand

- `main` (0cb1619) = round 7: decode steps replay as full CUDA graphs. Validated on the DGX
  Spark and one H100.
- `decode-speed` (9a2a66b) = `main` + one commit that rewrites the decode kernel.
  **It has never run on a GPU**: no speed number, and not even a real GPU compile.
  The CPU
  tests, CPU end-to-end test and Triton-interpreter suite pass (rechecked 2026-12-26).
- The other branches (`async-h2d`, `fused-prefill`, `round5`, `round6`, `round7`) are merged history.

### What works

- **Quality:** INT4 costs +0.5-0.7% perplexity at 8B and +0.6% at 70B, for about 3.2x the KV
  tokens in the same memory. INT8 is lossless at 1.77x. INT2 costs +22%.
- **Slow GPU (Spark, 8B, 8 GiB KV):** faster than stock. 1.51x on 1K prompts (round 7), 3.86x on
  32K prompts (round 3). At 8K prompts and 16 users, median TTFT is about 12x lower.
- **CPU overhead on fast GPUs is fixed.** H100 profile wall time went from 8.1 s (round 6) to
  3.8 s (round 7); stock is 3.8 s.

### Latest run: round 7, one H100, Llama-3.1-8B, 8 GiB KV

Raw files: `results/echokv_gpu/20261103_143942/Llama-3.1-8B-Instruct/`

| | stock | EchoKV INT4 |
|---|---:|---:|
| throughput, 1K in / 256 out (tok/s) | 3,477 | 3,135 (**0.90x**) |
| throughput, 8K prompts, 16 / 32 users (tok/s) | 446 / 447 | 427 / 442 |
| median TTFT, 16 / 32 users (ms) | 4,747 / 12,867 | **954 / 2,689** |
| median time per output token, 16 / 32 users (ms) | 13 / 13 | **33 / 51** |
| attention kernel GPU time in the profile | 531 ms | 1,077 ms (decode kernel) |

So on an H100, EchoKV wins on TTFT, ties on throughput under load, and **loses on time per
output token and on short prompts**. The decode kernel is its largest cost.

### Next steps

1. **Measure `decode-speed` on one H100.** Baseline to beat: 1,077 ms in `profile`.
   ```bash
   modal run --detach scripts/modal_bench_h100.py --script graphs --steps "unit decode profile short latency cap7"
   ```
   - `decode` times the kernel alone against flash-attention. There is no "before" number for it:
     to get one, run `evaluation/serving/echokv_decode_bench.py` against `main`'s kernels too.
   - `cap7` caps EchoKV at stock's 7 running requests, which separates kernel speed from
     concurrency in time per output token.
2. **Rerun 70B TP=4** (`scripts/echokv_bench_h100.sh`). The 70B numbers (0.93-0.98x throughput)
   and the 8B 32K numbers on Modal predate CUDA graphs.
3. **Find a workload where per-layer adaptation matters** (e.g. RULER). See "the controller" below.

## What didn't work (don't retry without a new reason)

### Plugin, performance

- **Fused Triton prefill kernel as the default.** It dequantizes the whole context again for each
  query tile, so it is quadratic (~250 s per 32K prompt on the Spark). Prefill now dequantizes
  once and calls flash-attention; the fused kernel only handles steps with chunks <= 64 tokens.
- **Python work per layer.** The first version ran at 0.46-0.49x stock. Even after fixes, round 6
  left the H100 idle about two thirds of the time. All host work now happens once per step in the
  metadata builder.
- **Hidden GPU syncs.** Blocking host-to-device copies, `tensor[idx] = scalar`, and reading
  `slot_mapping` back from the GPU each stalled the CPU for seconds. Use `_util.to_device`,
  `index_fill_` and `host_slots.py`.
- **Loading K stats once per tile (round 5).** Cut decode time by only 2%.
- **Judging speed on the Spark alone.** Its GPU is slow enough to hide CPU overhead.

### Plugin, quality

- **Per-token K quantization (the paper's scheme)** and **center + Hadamard.** Per-channel K over
  32-token groups is far better: Qwen2.5-0.5B INT4 loses 0.011 nats, against 1.67 and 0.28.
- **INT2.** It costs more quality than the memory is worth, even for a single layer.
- **The controller has little to do so far.** INT4 is already safe in nearly every layer, so
  "live" ends up as static INT4 plus 0-2 layers. It behaves correctly, but no benchmark yet shows
  it beating static INT4. Differences under ~0.003 nats are noise.

### Old research (paper and vLLM fork, April-May 2026)

- **The paper's GSM8K-Hard headline does not reproduce.** Over 3 seeds x 500 prompts, mean
  accuracy is 0.475 for EchoKV, 0.479 for FP16 and 0.471 for static INT4, and average bits range
  from 5.1 to 6.95 (`results/serving/section63_repro/aggregate.json`). HotpotQA and RULER@128K
  were never rechecked over several seeds.
- **No INT4 deficit to recover:** 70B FP16 vs INT4 on the fork, n=1000, differs by 0.010 (p=0.32).
- **Closed loop on the fork:** scored below static INT4, or drifted to all-INT8. Upgrade-only
  warmup and grace periods did not fix it.
- **`evaluation/motivation/kivi.py` is buggy.** Its clamped integer zero-point misreconstructs
  groups that don't span zero. The paper's emulation used it, so distrust those numbers and never
  use it for new measurements; use `echokv_vllm/quant.py`.
- **The fork is abandoned** and lived on a lab machine that is no longer reachable.

## Code map

| Path | Role |
|---|---|
| `echokv_vllm/backend.py` | vLLM backend, metadata builder, `_Staging` (per-step upload), canary schedule |
| `echokv_vllm/tiered_cache.py` | page layout, chunk pool, LRU demotion to INT2, PyTorch oracle |
| `echokv_vllm/write_plan.py` | host-side plan of each step's writes, shared by all layers |
| `echokv_vllm/host_slots.py` | mirrors vLLM's block table on the host (V1 and V2 runners) |
| `echokv_vllm/kernels/` | Triton kernels: `decode`, `prefill`, `write`, shared loaders in `common` |
| `echokv_vllm/canary.py`, `controller.py` | KL measurement per tier; lowest tier under tau |
| `echokv_vllm/config.py` | every `ECHOKV_*` setting |
| `evaluation/serving/echokv_*.py` | benchmark drivers (`echokv_decode_bench.py` is on `decode-speed` only) |
| `scripts/echokv_*.sh`, `scripts/modal_bench_h100.py` | GPU benchmark scripts |
| `results/echokv_gpu/` | raw GPU results; `MODAL_RUNS.md` says which folder is what |

Design doc: [docs/ECHOKV_VLLM_PLUGIN.md](docs/ECHOKV_VLLM_PLUGIN.md). Parts are out of date: it
says prefill is PyTorch, that kernels have not run on a GPU, and shows throughput from before the
speed fixes. Trust RESULTS.md and the code.

**Legacy, not used by the plugin:** `core/`, `kernels/`, `experimental/`, `evaluation/motivation/`,
`evaluation/serving/run_*.py`, `scripts/NN_*.sh`, `paper/`, `LOGS/`, and the root docs other than
README and RESULTS. `HANDOFF.md` and `HADNOFF2.md` are the best summaries of that work; where they
disagree on GSM8K-Hard, `HANDOFF.md` is newer.

Sibling folders: `../vllm-src` is vLLM v0.32.0 with the macOS fix from `vllm_patches/` applied
(read it for vLLM internals). `../echokv_old` is the original research repo, already merged here.

## Rules the code depends on

- **`forward` and the KV update may only launch kernels on device metadata.** No host decisions,
  syncs or data-dependent Python: CUDA-graph replays skip that Python entirely. Host work belongs
  in the builder.
- **Metadata a graph reads must stay in `_Staging`'s persistent buffer** at fixed offsets.
- **A block's tier is set when it opens.** Changing a layer's tier never rewrites old blocks; only
  memory pressure does (demotion to INT2).
- **Decode is batch-invariant:** a sequence's split sizes depend only on its own length.
- **Give buffers an explicit dtype.** vLLM builds layers with bf16 as the default dtype, which
  once crashed the canary.
- **vLLM's dummy steps must write nothing** (`is_dummy_step`).
- **Keep kernels within ~100 KB of shared memory** (the Spark's limit).

## Testing

There is no local GPU. Triton has no macOS wheels, so its tests skip here.

```bash
.venv/bin/python -m pytest -q tests/echokv_vllm
```
About 10 s. On 2026-12-26 on `decode-speed`: 57 passed, 39 skipped.

```bash
TORCH_COMPILE_DISABLE=1 .venv/bin/python -m pytest -q -m slow tests/echokv_vllm/test_vllm_e2e.py
```
Boots real vLLM on the CPU, about 35 s (1 passed, 2 CUDA-only skipped). Without
`TORCH_COMPILE_DISABLE=1` it fails on this Mac with a `CppCompileError`: the installed linker can't
read the macOS 27.2 SDK. That is a toolchain problem, not an EchoKV bug (`main` fails the same way).

```bash
docker run --rm -v "$PWD":/work echokv-triton-interp python -m pytest -q -p no:cacheprovider tests/echokv_vllm
```
Runs the Triton kernels in the interpreter, about 3 min (92 passed, 4 skipped). Running the test
files in parallel containers takes about 100 s. **Run it after any kernel change.** Start
Docker Desktop first (`open -a Docker`). It checks logic, not GPU compilation or speed.

On a GPU machine, run `scripts/echokv_gpu_validate.sh` first (it sets up `.venv-gpu`), then
`scripts/echokv_bench_graphs.sh`. Set `ECHOKV_CHECK_HOST_SLOTS=1` to check the host slot mapping
against vLLM on every step.

## Benchmarking notes

- **Modal can swap H200s in for `gpu="H100"`.** Use `H100!` and check `gpus.txt`. The round 6 8B
  numbers are from an H200 even though the folder says h100, so don't compare them with round 7.
- The Modal CLI is not installed or logged in on this Mac (`pip install modal`, `modal token new`).
- Always run stock in the same session. The Spark's speed varied about 2x between sessions.
- Profiler scopes (`echokv.*`) miss CUDA-graph replays. Use per-kernel GPU times instead.
- After a run, add the numbers to RESULTS.md and the folder to `MODAL_RUNS.md`.

## Known limits

- A preempted and recomputed request can give a different, equally valid greedy output.
- The memory budget is per layer; layers can't lend each other chunks.
- Not supported: sliding window, ALiBi, soft cap, sinks, KV sharing, MLA, encoder-decoder.
