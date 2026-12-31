# EchoKV

Mixed-precision KV cache (INT8 / INT4 / INT2, chosen per block by how much it matters, or per
layer by an older canary-driven controller) for vLLM. It ships as an attention-backend **plugin**, `echokv_vllm/`, on stock
vLLM 0.32.0 with no fork.

**Goal: something that really works in vLLM, not paper numbers.** Decide technical questions by
measuring, and compare against stock vLLM.

Status below is as of 2026-12-30.
Update this file when a new round lands. Full numbers live in [RESULTS.md](RESULTS.md).

## Where things stand

- `main` = round 7 (0cb1619, decode steps replay as full CUDA graphs) + `decode-speed` + `fast-decode`.
  Below, "`main`'s kernel" means round 7's.
- `decode-speed` (9a2a66b) = `main` + one commit that rewrites the decode kernel.
  Never run on a GPU by itself; `fast-decode` replaced its kernel.
- `fast-decode` (merged into `main` on 2026-12-27) = new decode, dequantize and startup-tuning code, a new page
  layout, and fixes from a full audit. **Runs on one H100, passes every GPU test there, and beats
  stock on throughput in every test so far** (1.29-1.52x). See the next two sections.
- The other branches (`async-h2d`, `fused-prefill`, `round5`, `round6`, `round7`) are merged history.

### What works

- **Quality:** INT4 costs +0.5-0.7% perplexity at 8B and +0.6% at 70B, for about 3.2x the KV
  tokens in the same memory. INT8 is lossless at 1.77x. INT2 costs +22%.
- **Slow GPU (Spark, 8B, 8 GiB KV):** faster than stock. 1.51x on 1K prompts (round 7), 3.86x on
  32K prompts (round 3). At 8K prompts and 16 users, median TTFT is about 12x lower.
- **CPU overhead on fast GPUs is fixed.** H100 profile wall time went from 8.1 s (round 6) to
  3.8 s (round 7); stock is 3.8 s.

### Best setting now: live scores at 3.5 bits (2026-12-27, one H100)

`ECHOKV_MEM_BITS=3.5 ECHOKV_SCORES=auto ECHOKV_LIVE=1`. The table sets how much a request's blocks are worth; what its prompt's last 8
queries read decides which of them matter (`live.py`, `kernels/score.py`, `ChunkPool.relative`), down to half the table's score at
most (`pool.FLOOR`). Tables are shipped for Llama-3.1-8B, Qwen3-8B, Mistral-7B v0.3 and Qwen2.5-7B; another model needs one command
(`docs/ECHOKV_VLLM_PLUGIN.md`, "A new model").

| | Llama-3.1-8B: INT4 | table | live | Qwen3-8B: INT4 | table | live |
|---|---:|---:|---:|---:|---:|---:|
| KV tokens in the same memory, vs stock | 2.98x | 3.31x | 3.31x | 2.95x | 3.28x | 3.28x |
| throughput, 1K in / 1K out, vs stock | 1.54x | 1.74x | 1.76x | 1.52x | - | 1.55x |
| throughput, 8K in / 1K out, vs stock | 1.78x | 1.76x | 1.77x | 1.69x | - | 1.90x |
| damage to predictions, KL x 1000 (full cache) | 2.43 | 1.40 | 1.20 | 3.11 | 2.16 | 2.22 |
| retrieval, 8K prompts (full cache) | 96/96 | 96/96 | 96/96 | 96/96 | 96/96 | 96/96 |

One run per number, some from different sessions; details, 32K prompts (1.22x, INT4 1.24x) and intervals: RESULTS.md.

- **Be careful with claims:** less damage and 11% more room than INT4 hold on both models. Better answers than INT4 are not shown, and live
  scores beat the table on Llama at 8K only. 3 bits is no better than INT4.
- **Do not trust predictions from gradients alone** (`budget.py`, pool replays): they missed a flaw that made live scores worse than
  the table on Qwen. Real output KL on small models (`results/live_score_sim/real4.py`) did find it. Quality claims need
  `evaluation/serving/echokv_task_quality.py` on a GPU.
- **Facts were lost because the live score came too late** (2026-12-28): blocks were already written at INT2. They now wait at INT4 or better
  until measured (`ChunkPool.hold`). Confirmed on an H100 for Mistral-7B and Qwen3-8B (RESULTS.md); Llama and Qwen2.5 not rerun. To test a rule on
  a real 7-8B model without a GPU: `results/live_score_sim/facts/` (about 35 s per 8K prompt, one layer in memory at a time).
- Four models now (Mistral-7B, Qwen2.5-7B calibrated with the one command); full GSM8K within 1 point of stock. 3 bits is not safe.
- **The server finds its own memory setting from a quality limit: `ECHOKV_AUTO=1`** (`tuner.py`; guide in docs/ECHOKV_VLLM_PLUGIN.md, numbers in RESULTS.md, first results section, 2026-12-29). Works on an H100: 1.31x stock, KL x 1000 1.5. **Do not claim** that it
  beats a fixed setting (4 bits live: the same speed, 14% more drift; our INT4: 4% faster) or keeps its limit in every phase (22% over in one of three; too few checks). It holds on average.
- **vLLM's FP8 is faster than EchoKV INT4 at realistic sizes** (2026-12-30, H100): 8K prompts, 40 GiB cache: FP8 1.50x stock, INT4 1.26x; at 8 GiB 1.67x and 1.73x; at 1K prompts equal. Do not claim that more room means more speed than FP8.
  EchoKV INT4 has half its drift, and on 921 math and code questions no loss (FP8 -1.8 points, p = 0.036: a hint). vLLM's INT4 loses 3.3 points of GSM8K and 2 of 96 facts.
- **No work found that needs more than 4 bits** (2026-12-30, Qwen3-8B: math, code, long reasoning; RESULTS.md, first results section). So auto has no shown use. Do not build it further without such a workload.
- **Structured output cannot be checked:** vLLM records log-probabilities after the grammar mask, so every such check failed and drove the bits to 8 (`Checker.arrived` skips them).
- **Raising the bits means taking blocks away from a full server.** `Capacity.step` must keep new requests off both the blocks being collected and what running requests will need, or it never finishes (H100, 2026-12-28).
- **vLLM 0.32 has 4-bit caches built in** (`--kv-cache-dtype int4_per_token_head`, `turboquant_4bit_nc`). Compare with them, users will.
- **INT4 + CPU memory is the recommended setting, live 3.5 bits the option** (H100, 2026-12-28, RESULTS.md first results section). Of 40 dropped documents INT4 kept 88% / 95% with 12 / 16 GiB, 3.5 live 60% / 80%
  (36% before copies were capped at INT4, `spare.BEST`). 3.5 live wins on speed under load (8-13%) and drift (about 2x), not on right answers. Do not call it a clear win over INT4.
  The code's default is unchanged (4-bit budget with the old controller).
- **Precision can come back** (`ECHOKV_HOST_GIB`, `spare.py`, `ChunkPool.grow`; 2026-12-28, works on an H100, costs about 12 ms per second question): shrinks leave a copy in CPU memory. Without it a cached document is mostly INT2
  when a second question reads it, far worse than INT4 (Mistral-7B replay, KL x 1000 at 3.5 bits: 1.97, INT4 0.54, with copies 0.17). Use it whenever prefix caching is on.
- Next: [docs/NEXT_RUNS.md](docs/NEXT_RUNS.md), GPU runs with commands and prices, and what is left to build.

### The fixed table alone (2026-12-27)

`ECHOKV_MEM_BITS=3.5 ECHOKV_SCORES=llama-3.1-8b-instruct`. Combines the `quality-contract` branch's rule
(which blocks matter) with one chunk pool for all layers. Raw files: `results/echokv_gpu/20261227_142849/`
(tests, speed), `20261227_142922/` (quality), `20261227_144901/` (8K in / 1K out, 32 users).

| | stock | INT4 | 4 bits | **3.5 bits** | 3 bits |
|---|---:|---:|---:|---:|---:|
| throughput, 1K in / 1K out | 3,449 tok/s | 1.54x | 1.52x | **1.74x** | 1.73x |
| throughput, 8K in / 1K out, 64 prompts | 619 tok/s | **1.76x** | - | 1.71x | 1.74x |
| throughput, 8K in / 256 out, 16 users | 455 tok/s | 1.33x | 1.33x | 1.33x | 1.34x |
| throughput, 8K in / 256 out, 32 users | 465 tok/s | 1.42x | - | 1.39x | 1.46x |
| damage to predictions, KL x 1000 (full cache) | 0 | 2.50 | **0.90** | 1.39 | 2.67 |
| retrieval, 8K prompts (full cache) | 64/64 | 64/64 | 64/64 | 64/64 | 63/64 |
| GSM8K, 512 questions, 4K prompts (full cache) | 77.5% | 76.4% | 77.9% | 77.1% | 76.4% |

- **3.5 bits is 13% faster than INT4 on short prompts and does 1.8x less damage** (90% interval 1.6-2.0). At 4 bits:
  INT4's speed, 2.8x less damage. 3 bits is no faster than 3.5 and about as damaging as INT4.
- **No clear gain over INT4 on 8K prompts** (-3% to +3%). At 16 users memory is not the limit; elsewhere the room for 2-5
  more requests is probably eaten by slower reads of mixed blocks (4-27% slower than plain INT4 when scattered).
  At 32 users median TTFT improves (2.7 s INT4, 2.3 s at 3.5 bits, 1.6 s at 3), but time per token and p99 get worse.
- GSM8K differences are noise (p > 0.35 for all). One run per number.
- The score table is for this model only. Others get `generic`, a guess that has not been measured.

### Earlier runs: fast-decode, one H100, Llama-3.1-8B, 8 GiB KV (2026-12-26/27)

Raw files: `results/echokv_gpu/20261226_231633/` (kernel, 1K/256) and `20261226_234034/` (the rest).
One run per config.

| | stock | INT4 | live, 6-bit budget |
|---|---:|---:|---:|
| throughput, 1K in / 1K out (tok/s) | 3,530 | 5,356 (**1.52x**) | 5,136 (1.45x) |
| throughput, 8K in / 256 out, 16 users (tok/s) | 463 | 614 (**1.33x**) | 615 (1.33x) |
| the same: median TTFT / time per token / end to end (ms) | 4,794 / **12** / 7,877 | **1,316** / 21 / **6,638** | 1,306 / 21 / 6,616 |
| profile, 64 x (1K in, 128 out): wall | 3.6 s | 2.9 s (decode kernel 436 ms, 1,077 in round 7) | 2.9 s |

- **Live still does not beat INT4.** At the default tau (0.01) it is INT4 in all 32 layers. At tau 0.003
  it puts 29 layers at INT8 and recovers INT4's loss (+0.0002 against +0.0050 nats), which is
  all-INT8 in all but name.
- **That tau 0.003 quality was measured without checking for memory pressure.** 7.6 average bits do not
  fit a 6-bit budget: once the pool was full, that code dropped old blocks to INT2. Rerun it on the new code.
- INT4's loss is the same at 8K context (+0.0049) as at 2K (+0.0050).
- **Mixed tiers, kernel only (`20261227_015056/`):** at INT4's memory, scattered INT8/INT4/INT2 blocks
  read 4-30% slower than plain INT4; tiers in long runs, 0-10%.
- **Shrinking blocks is fast now (`20261227_025106/`):** 0.8 ms for 1 block in each of 32 layers, 1.3 ms
  for 8, 5.2 ms for 64; it was about 80 ms whatever the count. INT8 goes to INT4 first.
- **"Write at INT8, shrink when full" works:** 4,910 tok/s at 1K / 1K under a 6-bit budget, 1.43x the
  old shrinking code and 1.39x stock (stock from the earlier session), 8% behind plain INT4. No block
  fell to INT2. Its model quality has not been measured.

First look, 256 x (1K in, 256 out) and the decode kernel alone:

| | stock | round 7 (`main`) | `fast-decode` INT4 |
|---|---:|---:|---:|
| throughput, 1K in / 256 out | 3,540 tok/s | 0.90x (its own session) | 4,576 tok/s (**1.29x**) |
| decode kernel, 64 x 1K, us per layer (stock: flash-attention) | 107 | 238 | **98** |
| decode kernel, 32 x 8K, us per layer | 370 | 891 | **346** |

- The live controller (4-bit budget) got 1.30x but kept all 32 layers at INT4: same system as fixed INT4.
- INT2 is barely faster than INT4 (94 against 98 us) although it reads less, so the kernel is still
  limited by instructions, not memory bandwidth.

### Before that: round 7, one H100, same setup

Raw files: `results/echokv_gpu/20261103_143942/Llama-3.1-8B-Instruct/`

| | stock | EchoKV INT4 |
|---|---:|---:|
| throughput, 1K in / 256 out (tok/s) | 3,477 | 3,135 (**0.90x**) |
| throughput, 8K prompts, 16 / 32 users (tok/s) | 446 / 447 | 427 / 442 |
| median TTFT, 16 / 32 users (ms) | 4,747 / 12,867 | **954 / 2,689** |
| median time per output token, 16 / 32 users (ms) | 13 / 13 | **33 / 51** |
| attention kernel GPU time in the profile | 531 ms | 1,077 ms (decode kernel) |

So on an H100, EchoKV wins on TTFT, ties on throughput under load, and **loses on time per
output token and on short prompts**. Median end-to-end time at 16 users is also worse (9.5 s against
7.9 s) and about even at 32 (16.0 against 16.1 s). The decode kernel is its largest cost.

### The fast-decode rewrite: what was wrong, what changed (2026-12-26)

- **Diagnosis:** at 64 sequences x ~1.1K tokens, `main`'s decode kernel takes 257 us per layer, about
  10x what its memory reads need (INT4 reads 3.2x fewer bytes than bf16). It was limited by
  instructions, not bandwidth: every code was converted to a dequantized float, and 255 registers per
  thread left room for ~4 programs per SM. At 8K prompts and 16 users that one kernel is ~70% of the
  median inter-token time.
- **Fix:** the dot products run on the codes (`x = 1 + code / 2**bits`, built by bit operations), with
  scales folded into the queries and softmax weights and mins added as offsets. Codes are packed so
  one shift and mask yields two. Offline sm_90 compile, issue cycles per 64-token block (a lower
  bound, 4 schedulers per SM): **2,436 on `main`, 743-892 now for INT4.**
- **Other changes:** launch config timed at startup on a realistic synthetic cache (`kernels/tune.py`;
  Triton's autotuner was timing a warmup batch); chunks of <= 16 tokens use the decode kernel; the
  fused prefill kernel is gone; dense prefill memory is bounded; the live controller cannot pick a
  tier above the budget; speculative decoding, KV transfer and several KV cache groups are refused
  (they would corrupt the cache).
- **What the simulation predicted beforehand:** throughput against stock at 0.5x / 0.25x of
  `main`'s decode time: 1.17 / 1.39 at 1K in, 256 out; 1.25 / 1.45 at 8K in, 256 out, 16 users;
  1.90 at 1K in, 1K out (0.25x).
- **Time per output token at 8K / 256 out with 16 running requests stays above stock's 13 ms**
  whatever the kernel does: other requests' prefills add ~16 ms. Capping EchoKV with
  `--max-num-seqs` near 7-8 trades throughput for it.

### Not proven yet (say so when reporting results)

- **No plugin quality result past 8K context**, although its best speedups are at 32K-128K (the simulation
  covers 32K). Tasks so far: GSM8K and synthetic retrieval, one run each, 8B only.
- **Throughput prompts are random tokens**, not real text.
- **8 GiB of KV is a deliberately small budget** (stock fits ~7 requests of 8K). With more memory,
  the capacity advantage shrinks; at 4 users on the Spark EchoKV only ties stock.
- **70B speed after CUDA graphs is unknown.** Before them, 70B INT4 at 16 users did 147 tok/s
  against 252, with time per output token of 86 ms against 39.
- **Live vs static INT4:** no win anywhere, and live was slower on 8B at 32K (0.93x against 1.05x
  stock, round 6, H200) and at 1K in / 1K out (1.45x against 1.52x, 6-bit budget).
- **The per-block rule on any other model**, and with prefix caching or tensor parallelism on a GPU.

### Next steps

1. **Finish measuring `fast-decode` on one H100** with `scripts/echokv_lambda_h100.sh`, on Modal
   (`--script fast`) or plain Ubuntu. Left: `cap7`, `prefix`.
   - It stops before the benchmarks if the GPU tests fail, times `main`'s kernel next to the new
     one, and writes `SUMMARY.md`.
   - `cap7` caps EchoKV at stock's 7 running requests, which separates kernel speed from
     concurrency in time per output token.
2. **Rerun 70B TP=4** (`scripts/echokv_bench_h100.sh`). The 70B numbers (0.93-0.98x throughput)
   and the 8B 32K numbers on Modal predate CUDA graphs.
3. **Measure plugin quality at 32K**, and on harder tasks, over several seeds
   (`evaluation/serving/echokv_task_quality.py`).
4. **Live scores in the plugin.** In simulation, adding a score measured from the live queries to the table cuts
   the damage at 3 bits from 0.53 to 0.30 (KL x 1000, 87 requests; INT4 0.63).
5. **Find a workload where per-layer adaptation matters.** Single- and multi-needle RULER already
   failed to separate INT4 from FP16 in the old work, so it needs to be something harder.

## What didn't work (don't retry without a new reason)

### Plugin, performance

- **Fused Triton prefill kernel as the default.** It dequantizes the whole context again for each
  query tile, so it is quadratic (~250 s per 32K prompt on the Spark), and even for short chunks one
  program walks the whole context. Prefill dequantizes once and calls flash-attention; `fast-decode`
  removed the fused kernel.
- **Python work per layer.** The first version ran at 0.46-0.49x stock. Even after fixes, round 6
  left the H100 idle about two thirds of the time. All host work now happens once per step in the
  metadata builder.
- **Hidden GPU syncs.** Blocking host-to-device copies, `tensor[idx] = scalar`, and reading
  `slot_mapping` back from the GPU each stalled the CPU for seconds. Use `_util.to_device`,
  `index_fill_` and `host_slots.py`.
- **Loading K stats once per tile (round 5).** Cut decode time by only 2%.
- **Judging speed on the Spark alone.** Its GPU is slow enough to hide CPU overhead.

### Plugin, quality

- **Prefill that reads its own chunk back from the quantized cache.** The prompt's hidden states were built on
  neighbours at the tier meant for a reader at the end of the prompt. INT4 lost a little; at 3 bits it lost 7 of 64
  retrievals (1 since). A chunk now uses its exact K and V. **So prompt logprobs no longer show
  quantization** (`echokv_quality_sweep.py` reads near 0 for prompts processed in one chunk): use the forced
  decoding in `echokv_task_quality.py`.
- **A price for precision that is only updated when memory is sold** stayed high after vLLM's warmup and kept new blocks
  at INT2; and blocks of a request that had just ended outranked live ones. Both fixed in `pool.py`.
- **Per-token K quantization (the paper's scheme)** and **center + Hadamard.** Per-channel K over
  32-token groups is far better: Qwen2.5-0.5B INT4 loses 0.011 nats, against 1.67 and 0.28.
- **INT2.** It costs more quality than the memory is worth, even for a single layer.
- **The controller has little to do so far.** INT4 is already safe in nearly every layer, so
  "live" ends up as static INT4 plus 0-2 layers. It behaves correctly, but no benchmark yet shows
  it beating static INT4. Differences under ~0.003 nats are noise.

### Old research (paper and vLLM fork, April-May 2026)

- **The paper's GSM8K-Hard headline does not reproduce.** Over 3 seeds x 500 prompts, mean
  accuracy is 0.475 for EchoKV, 0.479 for FP16 and 0.471 for static INT4, and average bits range
  from 5.1 to 6.95 (`results/serving/section63_repro/aggregate.json`). Even seed 0 did not repeat
  itself (0.488, then 0.464). HotpotQA and RULER@128K were never rechecked over several seeds.
- **`PAPER_DRAFT.md` and `paper/main.tex` still make the old claim.** `main.tex` also calls the
  canary signal reproducible across seeds. Neither was corrected after the check failed.
- **No INT4 deficit to recover:** 70B FP16 vs INT4 on the fork, n=1000, differs by 0.010 (p=0.32).
- **Closed loop on the fork:** scored below static INT4, or drifted to all-INT8. Upgrade-only
  warmup and grace periods did not fix it.
- **`evaluation/motivation/kivi.py` is buggy.** Its clamped integer zero-point misreconstructs
  groups that don't span zero. The paper's emulation used it, so distrust those numbers and never
  use it for new measurements; use `echokv_vllm/quant.py`.
- **Old results by workload** (emulation: quantized in a hook, cache still FP16). Single seed.

  | model, workload | FP16 | INT4 | INT8 | EchoKV (avg bits) |
  |---|---:|---:|---:|---:|
  | Llama 70B HotpotQA, n=500 | 0.682 | 0.686 | 0.684 | 0.682 (4.55) |
  | Llama 70B RULER@128K, n=100 | 1.00 | 1.00 | - | 1.00 (3.98) |
  | Llama 70B tau-Bench airline, n=50 | 0.26 | 0.20 | 0.30 | 0.29 (7.85) |
  | Llama 70B tau-Bench retail, n=50 | 0.22 | 0.20 | 0.14 | 0.22 (7.95) |
  | Qwen 72B GSM8K-Hard, n=500 | 0.650 | 0.664 | 0.660 | 0.650 (8.0) |
  | Qwen 72B HotpotQA, n=500 | 0.680 | 0.670 | 0.682 | 0.680 (7.9) |
  | Qwen 72B RULER@128K, n=100 | 1.00 | 1.00 | - | 1.00 (4.05) |
  | Qwen 72B tau-Bench airline, n=50 | 0.20 | 0.36 | 0.36 | 0.44 (8.0) |
  | Qwen 72B tau-Bench retail, n=50 | 0.10 | 0.20 | 0.14 | 0.16 (8.0) |

  None of these shows EchoKV beating static INT4 in a way that would hold up. On tau-Bench, EchoKV
  is scored on 45 tasks and the rest on 50, the user is a scripted stub, and Qwen FP16 scoring
  *below* INT4 shows how noisy n=50 is. On Qwen the controller mostly just picked INT8.
- **Ignore the "p=0.0000, +0.16" in `results/serving/qwen72b/gsm8k_hard.log`.** It appears to
  compare Qwen with Llama's reference scores. Against Qwen's own FP16 there is no difference.
- **Terminal-Bench:** one FP16 baseline run, 0 of 9 tasks solved. EchoKV was never scored on it.
- **NVFP4 baseline:** 0.472 on GSM8K-Hard (FP16 0.488) and worst on airline (0.16). Emulated only.
- **INT2 on long prompts collapses:** static INT2 scores 0.13 on RULER@32K and 0.00 at 64K (8B).
- **Canary designs that failed.** A canary with one KL value stayed low while INT2 was failing at
  64K, so the controller moved *toward* INT2. A canary that reads the live cache feeds back on
  itself and collapses to all-INT2 or all-INT8. The plugin instead measures every tier against a
  separate FP32 ring of recent keys. That ring is only 64 tokens, so whether it notices damage at
  long context is untested.
- **The canary's signal is weak as a predictor.** Its KL tracks loss within a request on RULER
  (rho 0.16, or 0.37 over the first 8 tokens) but not on GSM8K (about 0).
- **Scaling tau by sqrt(context)** saved memory on RULER@128K (7.55 to 3.98 bits), but accuracy was
  1.00 either way, so the exponent was never really tested. It is off by default in the plugin.
- **Unexplained:** on the fork, the canary's INT4 reading swung 15x between prompt seeds, against
  1.2-1.5x on an INT8 or FP16 cache. The cause was never found.
- **Bugs that spoiled early runs:** motivation gates v3-v7 averaged loss over padding after EOS, and
  partial scores were cast to int before session 14. Don't cite numbers from before those fixes.
- **The fork is abandoned** and lived on a lab machine that is no longer reachable.

## Code map

| Path | Role |
|---|---|
| `echokv_vllm/backend.py` | vLLM backend, metadata builder, `_Staging` (per-step upload), canary schedule |
| `echokv_vllm/tiered_cache.py` | page layout, PyTorch oracle |
| `echokv_vllm/live.py`, `kernels/score.py` | live scores: which queries are measured and when; the kernel that measures |
| `echokv_vllm/pool.py`, `scores.py` | the chunk pool all layers share, which blocks give up precision, what each block is worth |
| `echokv_vllm/engine.py` | hooks in vLLM's scheduler and engine core: which blocks are in use, sending checks, messages to the workers |
| `echokv_vllm/capacity.py`, `check.py` | pages of unused blocks lent to the pool and back; quality of served requests against full precision |
| `echokv_vllm/tuner.py` | `ECHOKV_AUTO`: the rule by which the checks' results move the bits |
| `echokv_vllm/plugin.py`, `http.py` | what must be set before vLLM starts (backend, lowest bits, version check); state, metrics and pinning over HTTP |
| `echokv_vllm/spare.py` | copies on the host of what blocks give up and of blocks vLLM drops, and writing them back |
| `echokv_vllm/host_tier.py` | the scheduler's side of the latter: which dropped prefixes the host still has |
| `echokv_vllm/write_plan.py` | host-side plan of each step's writes, shared by all layers |
| `echokv_vllm/host_slots.py` | mirrors vLLM's block table on the host (V1 and V2 runners) |
| `echokv_vllm/kernels/` | Triton kernels: `decode`, `prefill`, `write`, `shrink` (all layers' blocks in one launch), shared loaders in `common`, startup tuning in `tune` |
| `echokv_vllm/canary.py`, `controller.py` | KL measurement per tier; lowest tier under tau |
| `echokv_vllm/config.py` | every `ECHOKV_*` setting |
| `evaluation/serving/echokv_*.py` | benchmark drivers ; shared settings in `echokv_common.py`, summary in `echokv_report.py` |
| `scripts/echokv_*.sh`, `scripts/modal_bench_h100.py` | GPU benchmark scripts |
| `results/echokv_gpu/` | raw GPU results; `MODAL_RUNS.md` says which folder is what |

How tiers are chosen, what is wrong with it and how to test a new rule:
[docs/IMPROVING_THE_CONTROLLER.md](docs/IMPROVING_THE_CONTROLLER.md).

Design doc: [docs/ECHOKV_VLLM_PLUGIN.md](docs/ECHOKV_VLLM_PLUGIN.md). Parts are out of date: it
says prefill is PyTorch, that kernels have not run on a GPU, and shows throughput from before the
speed fixes. Trust RESULTS.md and the code.

**Legacy, not used by the plugin:** `core/`, `kernels/`, `experimental/`, `evaluation/motivation/`,
`evaluation/serving/run_*.py`, `scripts/NN_*.sh`, `paper/`, `LOGS/`, and the root docs other than
README and RESULTS. `HANDOFF.md` and `HADNOFF2.md` are the best summaries of that work; where they
disagree on GSM8K-Hard, `HANDOFF.md` is newer.

Where to dig further: `CHANGELOG.md` and `LOGS/` (session by session), `REPORT.md` (status table,
decision log, open questions), `VLLM_CHANGELOG.md` (the fork), `BENCHMARKS.md` (old run recipes and
known gaps). They were written as the work went on, so earlier entries claim wins that later ones
withdraw. `ARCHITECTURE.md` describes the old design: for example, its rule that existing blocks are
never modified does not hold in the plugin, which shrinks old blocks under memory pressure.

Sibling folders: `../vllm-src` is vLLM v0.32.0 with the macOS fix from `vllm_patches/` applied
(read it for vLLM internals). `../echokv_old` is the original research repo, already merged here.

## Rules the code depends on

- **`forward` and the KV update may only launch kernels on device metadata.** No host decisions,
  syncs or data-dependent Python: CUDA-graph replays skip that Python entirely. Host work belongs
  in the builder.
- **Metadata a graph reads must stay in `_Staging`'s persistent buffer** at fixed offsets.
- **A block's tier is set when it opens.** Changing a layer's tier never rewrites old blocks; only
  memory pressure does (cheapest estimated damage first, in any layer), growing back from a copy, or a policy
  (`control.set_shrink_policy`, `pool.shrink`).
- **A block missing from the batch counts as finished** (vLLM schedules every running request each step) and gives up its
  chunks first.
- **Blocks from `pool.limit` on are not in use and their pages hold chunks** (negative ids). Never write to such a page, and move `limit` only through
  `capacity.set_limit`. vLLM's watermark alone does not free their memory: 3.26 bits instead of 4 on Llama-3.1-8B.
- **Order within a step:** copies out, shrinks, new headers, blocks that grow back, the step's writes. A block raised in a step must not shrink in the same one (its data is not there yet), and one step's
  copies may use only a quarter of the ring: `grow` and `host_tier.py` promise nothing older than the newest three quarters.
- **A block's hash is a promise, not a fact, until its step was sent.** With priority scheduling vLLM can name a block's content, preempt that request and hand the block on, all in one
  plan. `HostTier.fresh` keeps such content from being stored under the wrong name (it served one prompt's data to another before; `test_host_tier.py`).
- **Queued shrinks run before the step's writes.** Blocks opened in a step may own chunks that its
  shrinks free. `store.tiers_in_sync()` checks that the device caught up with the host.
- **Decode is batch-invariant:** a sequence's split sizes depend only on its own length.
- **Never divide by a Python number where rounding matters.** On CUDA, PyTorch multiplies by the
  reciprocal instead, which once made the reference quantizer disagree with the kernels
  (`quant._scale16`). CPU tests cannot see this; only a GPU run does.
- **Give buffers an explicit dtype.** vLLM builds layers with bf16 as the default dtype, which
  once crashed the canary.
- **vLLM's dummy steps must write nothing** (`is_dummy_step`).
- **Bound every per-step GPU buffer.** vLLM's memory profiling never sees them. Its default dummy batch
  is 1,024 requests of 16 tokens.
- **Keep kernels within ~100 KB of shared memory** (the Spark's limit).

## Testing

There is no local GPU. Triton has no macOS wheels, so its tests skip here.

```bash
.venv/bin/python -m pytest -q tests/echokv_vllm
```
About 15 s. On 2026-12-28: 205 passed, 73 skipped (Triton and CUDA only).

`-m slow tests/echokv_vllm/test_self_tuning.py` (with `TORCH_COMPILE_DISABLE=1`) boots real vLLM for live checks and bit changes: 1-2.5 min per test, two at a time. `test_spare.py` the same for precision that comes back.
Exact numbers there depend on the number of CPU threads.

```bash
TORCH_COMPILE_DISABLE=1 .venv/bin/python -m pytest -q -m slow tests/echokv_vllm/test_vllm_e2e.py
```
Boots real vLLM on the CPU, about 5 min, or 2 with `-k priced`, `-k full_cache` and the rest side by side
(4 passed, 4 CUDA-only skipped). Without
`TORCH_COMPILE_DISABLE=1` it fails on this Mac with a `CppCompileError`: the installed linker can't
read the macOS 27.2 SDK. That is a toolchain problem, not an EchoKV bug (`main` fails the same way).

```bash
docker run --rm -v "$PWD":/work echokv-triton-interp python -m pytest -q -p no:cacheprovider tests/echokv_vllm
```
Runs the Triton kernels in the interpreter. In one container this takes over 15 min, so run the test
files, and the cases of `test_mixed_bench.py` and `test_shrink.py -k random`, in parallel containers
(about 4 at a time): about 6 min. **Run it after any kernel change.** Start
Docker Desktop first (`open -a Docker`). It checks logic, not GPU compilation or speed. It truncates
to bf16 where a GPU rounds.

```bash
docker build -t echokv-triton-compile docker/triton-compile
docker run --rm -v "$PWD":/work echokv-triton-compile python scripts/echokv_compile_check.py   # --arch 121: Spark
```
Compiles every kernel to H100 machine code without a GPU (~40 s) and prints registers, spills and
issue cycles. It catches compile errors and shows instruction cost; it does not measure speed.

On a GPU machine, run `scripts/echokv_gpu_validate.sh` first (it sets up `.venv-gpu`), then
`scripts/echokv_bench_graphs.sh`. Set `ECHOKV_CHECK_HOST_SLOTS=1` to check the host slot mapping
against vLLM on every step.

## Benchmarking notes

- **Modal can swap H200s in for `gpu="H100"`.** Use `H100!` and check `gpus.txt`. The round 6 8B
  numbers are from an H200 even though the folder says h100, so don't compare them with round 7.
- The Modal CLI is in `~/modal-env/bin/modal`, logged in (free $30 a month; an H100 is about $4.30/h).
- **Commit work as it lands, and log it:** a `LOGS/session_<date>_<n>.md` per session, and each GPU
  run's console log and traces inside its results folder.
- **Give EchoKV the same total memory.** Its residual buffer (full-precision K of open groups) sits
  outside vLLM's KV pool: 2 GiB at vLLM's default of 1,024 sequences, which older results did not
  count. The drivers now use 256 sequences for every config and take the buffer off EchoKV's cache.
- Always run stock in the same session. The Spark's speed varied about 2x between sessions.
- Profiler scopes (`echokv.*`) miss CUDA-graph replays. Use per-kernel GPU times instead.
- After a run, add the numbers to RESULTS.md and the folder to `MODAL_RUNS.md`.

## Known limits

- A preempted and recomputed request can give a different, equally valid greedy output.
- Only full blocks shrink. In a tiny cache, half-filled blocks of finished requests can hold the pool.
- Not supported: speculative decoding, KV transfer / offloading, sleep mode, models with several KV cache groups,
  sliding window, ALiBi, soft cap, sinks, KV sharing, MLA, encoder-decoder.
