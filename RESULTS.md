# EchoKV results

Current results for the EchoKV vLLM plugin (`echokv_vllm/`, vLLM 0.32.0, no fork).
Design and methodology: [docs/ECHOKV_VLLM_PLUGIN.md](docs/ECHOKV_VLLM_PLUGIN.md).
Last updated: 2026-12-30.

## TL;DR

On a real GPU (NVIDIA DGX Spark, Llama-3.1-8B-Instruct):

- **It works end to end in stock vLLM.**
  - All 77 unit tests pass, including the Triton kernels and flash-attention
    compiled for the GPU.
  - The live controller changes tiers mid-request, and blocks at different
    precisions coexist.
- **INT4 is nearly lossless: +0.6–0.7% perplexity for 3.19× KV capacity**
  in the same memory. INT8 is lossless at 1.77×.
- **Faster than stock vLLM wherever memory is the limit**, all in the same
  8 GiB KV budget:
  - **32K-token contexts: 3.86× throughput (INT4), 3.05× (INT8).**
  - Serving with 8K prompts at 16 concurrent users: **12× lower median
    time-to-first-token** (3.7 s vs 44.8 s) and 1.5× throughput.
  - At 32 users: 6× lower TTFT and 1.64× throughput.
  - Short prompts (1K): INT4 1.51× (round 7, CUDA graphs), INT8 1.15×.
- **Very long contexts:** 64K-token prompts 1.51× and 128K-token prompts
  1.28× (16 and 24 GiB KV). Stock fits one such request at a time,
  INT4 fits 4–6.
- **No penalty when memory isn't the limit.** At 4 concurrent users,
  throughput, TTFT and time-per-token are identical to stock.
- **The trade-off:** under load, each request decodes alongside more others,
  so time per output token is higher (209 vs 136 ms at 16 users). That's
  set by how many requests run at once, not by kernel speed (see round 5).
  Total waiting is much lower: median end-to-end 57 s vs 80 s.

On Modal (round 6): Llama-3.3-70B with TP=4 on 4× H100, and Llama-3.1-8B
on one H200 (Modal substituted H200s for that run; see
[`MODAL_RUNS.md`](results/echokv_gpu/MODAL_RUNS.md)):

- **Quality holds at 70B:** INT4 costs +0.006 NLL (+0.6% perplexity) for
  3.16× KV capacity. INT8 is lossless.
- **Speed doesn't yet:** 0.6× stock on 8B with short prompts (H200),
  0.93–0.98× on 70B (H100). The profile shows the cause: EchoKV is
  CPU-bound. The GPU does the same work as stock but sits idle about
  two thirds of the time (8.1 s wall vs 3.5 s GPU busy on one H100) while
  Python launches per-layer work. A slow GPU (the Spark) hid this.
- **Round 7 removes it:** decode steps now replay as full CUDA graphs.
  On one H100, EchoKV's wall time fell from 8.1 s to 3.8 s, the same as
  stock, and short-prompt throughput is 0.90× stock (8B). At 8K prompts
  it matches stock's throughput with 5× lower time to first token.

## The two deciding runs: FP8 with long prompts, and work that might need more than 4 bits (2026-12-30, one H100)

**Both answers are no. With a cache of realistic size vLLM's FP8 is 19% faster than EchoKV INT4, and no work was found that 4 bits answer worse. EchoKV INT4 does stay closer to the original than FP8: less drift on every one of 72 texts, half on average.**
Marks were set before the runs (docs/NEXT_RUNS.md). One run per number, $4.33 together.

**Speed, Llama-3.1-8B, 8K in / 1K out** (`20261230_194409/`, commit `20a5695`; random tokens):

| | stock | vLLM FP8 | EchoKV INT4 | INT4 against FP8 | mark |
|---|---:|---:|---:|---:|---|
| 64 prompts, 8 GiB cache: output tok/s | 634 | 1,057 (1.67x) | 1,096 (1.73x) | +4% | |
| 192 prompts, 40 GiB cache: output tok/s | 1,222 | **1,837 (1.50x)** | 1,538 (1.26x) | **-16%** | +10%: **missed** |
| tokens in the cache, 8 / 40 GiB | 65,536 / 327,680 | 2.00x | 2.98x / 3.15x | | |

- **The extra room does not pay here.** The likely reason, not measured: with about 110 requests of 8K running, most of a step is reading the cache, and EchoKV's decode kernel is limited by instructions, not by bytes (per token it takes about as long as stock's).
  FP8 reads half the bytes with vLLM's own fast kernel. Room without reading speed only helps while the cache is small.

**Answers, Qwen3-8B, 40 GiB cache** (`20261230_200321/`, commit `20a5695`; `evaluation/serving/echokv_hard.py`):

| | stock | vLLM FP8 | EchoKV INT4 |
|---|---:|---:|---:|
| MATH-500, HumanEval, MBPP without thinking, 921 questions | 78.9% | 77.1% | **79.0%** |
| difference to stock, points (90% interval) | | -1.8 +- 1.4, p = 0.036 | +0.1 +- 1.3, p = 1.0 |
| hardest math and code with thinking, 260 questions | 59.6% | 61.2%, p = 0.42 | 62.7%, p = 0.12 |
| drift, KL x 1000: reasoning about math / about code / articles | 0 | 6.8 / 9.4 / 8.8 | **3.0 / 4.4 / 4.3** |

- **4 bits are enough here:** a loss of 3 points without thinking is ruled out, none is seen with thinking, and long reasoning drifts no more than articles (0.7x math, 1.0x code), nor more further into the text.
- **FP8 may lose a little:** 38 questions lost, 21 gained. That misses our mark (3 points, p < 0.025), so it is a hint, not a result. Against EchoKV INT4 it is 2.0 points behind (p = 0.027), a comparison we had not planned.
- **The thinking test is weak.** 79-90 of 260 answers hit the limit of 8,192 tokens and count as wrong; the differences between the caches come from those. Of the 159 questions that all three finished, each gets 95%.
- Grading compares strings, so some right math answers count as wrong (`\frac9{19}`, units), for all three alike.
- FP8 as vLLM offers it, without calibrated scales. Not covered: 30B+ models, agents, prompts longer than 8K, prompts shared between requests.

**What follows.** Self-tuning bits have no shown use: no work needs them so far. The cache itself is worth it only where closeness to the original counts more than speed. What no one else has is the live quality check, which needs no EchoKV cache.

## Does EchoKV make sense? Against fixed settings and vLLM's own caches (2026-12-29, one H100, Llama-3.1-8B)

**It works, and it stays closest to the original model. It is not the fastest way to save memory with short prompts, and automatic is about as good as a fixed setting chosen well, not better.**

8 GiB of cache for everybody, more clients than it holds, 1K in / 512 out on average, the kind of work changes twice. Drift is measured on every request against stock vLLM; `evaluation/serving/echokv_auto_bench.py`.

| | tokens it holds | speed vs stock | drift, KL x 1000 | GSM8K, 1,319 questions | facts found |
|---|---:|---:|---:|---:|---:|
| stock vLLM | 65,536 | 1x | 0 | 78.8% (a) | 96/96 (a) |
| vLLM FP8 (b) | 131,072 | **1.39x** | 6.6 | not measured | not measured |
| vLLM INT4 (c) | 246,720 | 1.10x | 12.6 | **75.6%** | **94/96** |
| EchoKV INT4 | 195,072 | **1.37x** | 3.1 | 78.2% (a) | 96/96 (a) |
| EchoKV 4 bits live, fixed | 195,072 | 1.31x | 1.7 | - | - |
| **EchoKV auto, as a user starts it** (limit 0.002) | 195,072 at 4 bits, 216,704 at 3.5 | 1.31x | **1.5** | 77.9% | 96/96 |
| EchoKV auto, limit 0.0015, 5% checks | 195,072 at 4 bits | 1.24x | **1.1** | - | - |

Main run `20261229_013111/`, commit `8b57f83`, 800 requests per phase, 256 clients. Speed is all tokens over the whole time, against stock in the same session. (a) From `20261227_230655/`, the same questions and prompts.
(b) `20261229_022144/`, a short run of its own: 260 requests per phase, 160 clients, where auto with limit 0.0015 had 1.19x (`20261228_231926/`). FP8 as vLLM offers it, without calibrated scales. (c) Speed and drift from `20261228_220907/`.
One run per number. The numbers were recomputed from the raw data by an independent reviewer.

- **vLLM's INT4 gives measurably worse answers:** 109 questions lost and 66 gained against stock (-3.3 points, p = 0.001), 43 wrong answers more, and two facts lost. For auto no significant loss was found (38 lost, 25 gained, -1.0 point, p = 0.13;
  a loss of up to 2 points is not excluded). Auto spent most of that test at its lowest setting, 3.5 bits, so it says little about the self-tuning.
- **vLLM's FP8 is the rival to beat, and had never been measured here.** At these short prompts it is as fast as the fastest EchoKV setting, holds a third less and drifts twice as much as EchoKV INT4, four times as much as auto.
  Whether that costs answers, and long prompts: the section above.
- **EchoKV INT4 is faster than auto** (4.4%) with twice the drift, and no loss of answers that these tests can see.

### Does auto keep its promise?

At most 10% of the requests over the limit; marks set before the run (docs/NEXT_RUNS.md): at most 15% in the second half of every phase.

| share over the limit, second half of each phase (90% interval) | articles | math and chat | articles again | mark |
|---|---:|---:|---:|---|
| auto, limit 0.002 | 15.3% (10-20) | 9.8% (8-12) | **22.0%** (16-28) | **missed** |
| auto, limit 0.0015, 5% checks | 11.8% (8-16) | 7.5% (6-9) | 8.2% (6-11) | kept |
| 4 bits live, against 0.002 / 0.0015 | 25% / 70% | 15% / 47% | 19% / 58% | |
| EchoKV INT4, against 0.002 / 0.0015 | 97% / 100% | 96% / 100% | 96% / 100% | |

- **Over the whole run** auto had 14.4% over 0.002 and the stricter one 13.4% over 0.0015. Without the fix below it was 28-36%.
- **The miss is mostly too few checks:** 17 in the last phase, one of which failed, where the truth was 21%. The reviewer's simulation of the rule gives 8-10% per phase on average, but all three phases within 15% in only about 62% of runs.
  So the promise holds on average over many checks, not for every few hundred requests.
- **It is right about what it measures:** 99% of the verdicts agree with stock.
- **It swings and lags:** between 3.8 and 4.9 bits; a verdict comes a median 31 s after the request; 41-53% of the time a change was still being carried out.
- **Against fixed 4 bits live:** the same speed and 12% less drift, because running requests had slightly more bits (4.17 against 4.04 on average). A fixed 4.2-4.5 bits would probably do as well (estimate, not run). What auto adds is not having to
  know that number, and a warning when the limit cannot be held.

### What the reviews found

- **Every check of a JSON-schema or choice request failed** (fixed, commit `98f9533`). vLLM records log-probabilities after the grammar has ruled out tokens, so the check compared two different things. With 12% of such traffic a simulated server climbed
  to 7.6 bits for nothing; a real one went from 4 to 8 on JSON alone. These requests are no longer checked, so quality there is not watched. The runs above contain none.
- Also fixed: an infinite result broke `GET /echokv`; clients could buy checks (a full prefill each) for nearly free requests; unlimited task names made the state slow. These fixes were tested in real vLLM on a laptop, not on the H100.
- **Known, not fixed:** while the bits go up, one very long answer can keep some blocks out of use until it ends.
- **Changing bits while serving is no longer unique:** Downshift ([arXiv 2612.18060](https://arxiv.org/abs/2612.18060), December 2026) does it on vLLM 0.26 when memory or time runs short. We found no system that checks live requests against full
  precision and adjusts to that. vLLM calls FP8 [the best default](https://vllm.ai/blog/2026-05-11-turboquant).

**Not shown:** other models or GPUs, normal cache sizes, prefix caching with auto, FP8 with long prompts, days of running.

## A server that sets its own bits: the first two runs (2026-12-28, one H100, Llama-3.1-8B)

Superseded by the section above, except for the comparison with vLLM's 4-bit caches.

`ECHOKV_ENABLE=1 ECHOKV_AUTO=1`: the server checks some requests against full precision and moves its own memory setting. `evaluation/serving/echokv_auto_bench.py`: more clients than the 8 GiB cache holds, 1K in / 512 out on average,
articles, then worked math and chats, then other articles. The answers are the texts' real continuations, and the drift of **every** request is measured against stock vLLM, which the server knows nothing about.

**It works on a GPU, is faster than vLLM's own 4-bit caches and drifts 6-8x less than they do. It has not beaten a fixed 4 bits chosen well, and it missed the quality mark we set before the run in one of three phases.**

First run, `20261228_220907/`, commit `b1dffbe`, 600 requests per phase. This run had the bug described below:

| same 8 GiB of cache | tokens per second (in and out) | vs stock | drift, KL x 1000 | worst request |
|---|---:|---:|---:|---:|
| stock vLLM | 9,384 | 1x | 0 | 0 |
| vLLM's `int4_per_token_head` | 10,309 | 1.10x | 12.6 | 96 |
| vLLM's `turboquant_4bit_nc` | 6,590 | 0.70x | 10.5 | 251 |
| **EchoKV auto, as a user starts it** (limit 0.002, never below 3.5 bits) | **12,389** | **1.32x** | **1.6** | 9 |
| EchoKV auto, limit 0.0015, down to 3 bits; two runs | 11,937 / 12,082 | 1.27x / 1.29x | 1.4 / 1.4 | 6 / 7 |
| EchoKV, 4 bits live, fixed | 11,928 | 1.27x | 1.7 | 7 |
| EchoKV, 3.5 bits live, fixed | 12,194 | 1.30x | 3.0 | 11 |
| EchoKV, INT4 everywhere | - | | | |

- **INT4 everywhere is missing:** the benchmark (not EchoKV) crashed on it, and the second run was cut off by its time limit before it got there. So nothing here says that auto beats plain INT4.
- **The server's own checks are right:** their mean KL is 1.37 / 1.57 / 1.46 where the comparison with stock says 1.39 / 1.59 / 1.46 for the same requests, and 96-97% of the verdicts agree.
- **At 1K prompts 3.5 bits is not enough** (mean 3.0, at 8K it was 1.2), and math and chat are no easier than articles. A setting tuned at one length does not fit another, which is what auto is for.
- All requests ask for 20 log-probabilities here, which costs every configuration the same. One run per number; two runs of the same setting differ by 1%.

**The bug the run found.** The server asked for 4.7 bits and went on serving at 3.9: under constant load new requests took every block that was being collected to raise the bits, so the change never completed, and 28-36% of the
requests drifted more than the limit instead of 10%. `Capacity.step` now keeps new requests away from what the running ones will need. A simulation of the real scheduler got stuck at the same point (3,161 blocks in use, the H100 3,133);
`test_a_change_completes_while_requests_keep_waiting` fails without the fix.

Second run with the fix, `20261228_231926/`, commit `a0a8df9`, short on purpose (260 requests per phase, 9 minutes). Limit 0.0015, target 10%, mark set before the run: at most 15% in the second half of every phase.

| share of requests over the limit | articles | math and chat | articles again | all requests |
|---|---:|---:|---:|---:|
| second half of each phase, before the fix (two runs) | 28% / 42% | 23% / 29% | 28% / 31% | 28% / 36% |
| **second half, with the fix** (90% interval) | **11%** (2-24) | **28%** (24-33) | **2%** (0-4) | **17%** |
| the first 100 requests of the phase, with the fix | 40% | 8% | 19% | |

- The bits now arrive: running requests reached 4.5-4.9 bits (4.2 before). Speed 1.19x stock (1.18-1.38x by phase); not comparable with the table above, as there were fewer clients.
- **The mark was missed in the middle phase.** The bits had come down to 3.9 when a series of failures sent them up to 5; most of the phase was over by then. With so few requests this shows how the loop swings, not where it settles.
- Against 0.002, a bit stricter than INT4 was at 8K, it stayed below 10% in all three phases (3%, 9%, 0%).

**What is not shown:** auto better than fixed 4 bits live at equal speed; where it settles over a long run with the fix; other models; auto with prefix caching.

## Against INT4 with the same CPU memory (2026-12-28, one H100, Llama-3.1-8B)

The simple rival: everything at INT4, plus a CPU-memory tier for what the GPU drops. 8 GiB of KV on the GPU, 12 GiB of CPU memory, one run per number. First run: `20261228_184018/`, commit `73c0c43`.
**INT4 won the test about documents the GPU has dropped.** EchoKV won on speed under load and on closeness to the original. No configuration gave a wrong answer.

**40 documents of 8K tokens, more than the GPU holds;** then a second question about each, in random order, 8 at a time:

| | second questions, all 40 | tokens not read again | KL x 1000 |
|---|---:|---:|---:|
| stock | 9.1 s | 0% | 0 |
| stock + vLLM's own CPU offload | 8.9 s | 5% | 0.00 |
| INT4 | 7.5 s | 23% | 0.10 |
| **INT4 + CPU memory** | **2.9 s** | **88%** | 0.20 |
| 3.5 bits live + CPU memory | 7.2 s | 36% | 0.11 |

- **Why 3.5 bits lost:** it stored INT8 copies of blocks on their way down, 29.1 GB in all against INT4's 17.8 GB, so older documents were pushed out: 31 lookups met a missing block, INT4's 4.
- **Copies are now INT4 at most** (`spare.BEST`). The rerun, `20261228_200024/`, commit `81b2ad3`:

  | | tokens not read again | second questions, all 40 | KL x 1000 |
  |---|---:|---:|---:|
  | INT4, 12 GiB | **88%** | **3.1 s** | 0.26 |
  | 3.5 live, 12 GiB | 60% (was 36%) | 5.6 s (was 7.2) | 0.10 |
  | INT4, 16 GiB | **95%** | **2.5 s** | 0.30 |
  | 3.5 live, 16 GiB | 80% | 3.8 s | 0.11 |

  Better, but **the target set before the run was missed** (80% with 12 GiB, within 10% of INT4's time). With the same CPU memory INT4 keeps more, because a block at INT2 on the GPU also has a copy on the
  host, and a document is lost as soon as its oldest copy is. (KL here favours 3.5 bits: documents that are read again are exact while they are read.)
- Laptop, the same in small (Qwen2.5-0.5B, 20 documents of 512 tokens): 70% INT4, 46% with INT8 copies, 54% with INT4 copies; with a third more memory 83% and 76%.
- **What the smaller copies cost in accuracy** depends on the model. Mistral-7B, the replay below: nothing (KL x 1000 of second answers 0.17 at 3.5 bits, 0.23 with INT8 copies). Qwen2.5-0.5B in real vLLM (3 bits,
  made-up score table): the lead over INT4 is gone (5.9, with INT8 copies 3.9, INT4 6.2). Llama-3.1-8B on the H100: half of the lead (next table).

**A second question about 12 documents that are still on the GPU,** after other requests took their precision:

| | first run: KL x 1000, mean / worst | time, 4-token answer | rerun, INT4 copies: KL | time |
|---|---:|---:|---:|---:|
| INT4 | 0.36 / 2.9 | 63 ms | 0.47 / 3.9 | 75 ms |
| 3.5 bits live + CPU memory | **0.08 / 0.7** | 96-110 ms (the first 145) | **0.23 / 2.4** | 87 ms |
| stock, which reads the document again | 0 | 235 ms | 0 | 236 ms |

Still closer to the original than INT4 with the smaller copies: about 2x (4x before), lower on 11 of 12 documents and equal on one. One document makes most of both means. Bringing precision back now costs about
12 ms once per question (40 before). Time per token is the same. (INT4 has 12 GiB of CPU memory in the rerun only; it was not needed.)

**Speed under load,** 256 requests, 1K in / 1K out, prefix caching on:

| | INT4 | INT4 + CPU memory | 3.5 live | 3.5 live + CPU memory |
|---|---:|---:|---:|---:|
| output tokens per second | 5,336 | 5,607 | 6,003 | **6,033** |

(First run, INT8 copies; not repeated with INT4 ones, which are fewer bytes.) Keeping copies costs nothing measurable. 3.5 bits is 8-13% faster than INT4. The two INT4 runs should be equal and differ by 5%, so that is the noise.

**What it means.** INT4 + CPU memory brings most of the gain (3.2x the tokens of stock, 3x faster second questions) and needs no calibration. 3.5 bits live adds 11% room, about 10% speed under
load and about 2x less drift, needs more CPU memory for the same documents, and in these tests gave no more right answers. So: **INT4 + CPU memory is the setting to recommend, 3.5 bits live the option**
for a calibrated model when the GPU's memory limits the load or closeness to the original matters.

## When the work changes: precision can come back (2026-12-28, laptop)

**The problem.** A block that gave up precision never got it back. While a document is cached and nobody reads it, the running requests take its memory; then a second
question comes and reads what is left. Plain INT4 does not have this problem, so with prefix caching EchoKV was **worse** than INT4.

Mistral-7B, real weights and the real pool code, 10 documents of 8K tokens (needle and lookup), 8 requests running, the second question 8 requests after the first. KL x 1000 to
the full-precision model on the answer:

| | INT4 | first question | second question, before | **second question, with spare copies** |
|---|---:|---:|---:|---:|
| 3.5 bits | 0.54 | 0.17 | 1.97 | **0.23** |
| 3 bits | 0.54 | 0.93 | 95.9 | **0.26** |
| share of the document at INT2 (3.5 / 3 bits) | 0 | 4% / 10% | 58% / 77% | 1% / 2% |
| wrong answers of 10 (3.5 / 3 bits) | 1 | 1 / 1 | 1 / 3 | 1 / 1 |

(All with INT8 copies. Since then copies are INT4 at most: 0.17 and 0.16 in the last column; the small model's numbers are in the section above.)

**The fix** (`ECHOKV_HOST_GIB=12`, `echokv_vllm/spare.py`): what a shrink would destroy is copied to the CPU's memory first, and a block goes back to it, bit for bit, when a request
reads it again or memory frees up. In real vLLM (CPU, Qwen2.5-0.5B, 3 bits; tests in `test_spare.py`), KL x 1000 to stock:

| | without | with | INT4 |
|---|---:|---:|---:|
| second question about a cached document | 73.5 | 3.9 | 6.2 |
| four running requests, last 80 tokens, after six others finished | 237 | 50 | - |

- **Cost at Llama-8B size:** 3 ms of host time to bring back an 8K document, and 179 MiB to transfer, about 7-15 ms at 12-25 GB/s (computed, not measured). Reading the prompt again would take
  several hundred.
- **Host memory:** copies of everything take about 1.5x the KV cache. It is a ring: with less, the oldest are lost first.
- **Not covered:** blocks that *open* at INT2 never had a better version. That was 0% in the 8B replay, but happens if prompts arrive that fill most of the cache in one step.
- One model, 10 documents, replayed; the serving side ran on a 0.5B model only. On a GPU: the section above.
- On an H100 (Qwen2.5-0.5B, `20261228_172223/`), KL x 1000: second question 72.8 without copies, 4.2 with, INT4 6.1; running requests 239 without, 45.8 with.

Raw: `results/spare_copies/20261228_laptop/`; replay: `results/live_score_sim/facts/followup.py`.

## Live checks and changing the bits while running (2026-12-28, laptop; first GPU run)

**On an H100** (`results/echokv_gpu/20261228_105602/`, commit `86d3ada`): 5 of the 6 real-vLLM tests passed, among them all three that change the bits. The sixth stopped at one answer whose third
token fell the other way, a close call (0.14 nats apart); the test now allows close calls and compares with a run that only changes the batches. No benchmark ran, so nothing is measured on Llama-8B yet.

On the laptop:

Steps 1 and 2 of [docs/SELF_TUNING.md](docs/SELF_TUNING.md). Real vLLM 0.32.0 on the CPU, Qwen2.5-0.5B, fp32 unless noted, `generic` scores. Raw files:
`results/self_tuning/20261228_laptop/`; the same checks are tests (`tests/echokv_vllm/test_self_tuning.py`).

**Bits changed under load, against a server started there** (cache full, requests waiting; averages over those steps):

| | tokens in the cache | average bits | preempted by the change |
|---|---:|---:|---:|
| started at 4 | 2,611 | 4.11 | |
| started at 3, set to 4 | 2,623 (+0.5%) | 4.17 | 0 |
| started at 6 | 1,822 | 6.15 | |
| started at 3, set to 6 | 1,833 (+0.6%) | 6.29 | 0 |

The cache is tiny (62 blocks at 3 bits). Host time at Llama-8B size (3,808 blocks, 32 layers): 1.6 ms to lend 760 blocks, 7 ms to return 119 of them to a full
cache. The copies that go with it (175 MB) are untimed: they need a GPU.

**The check against `task_quality`'s KL to stock, same forced texts** (KL x 1000):

| | check | against stock | |
|---|---:|---:|---|
| INT4, 60 texts | 5.09 | 5.09 | |
| 3.5 bits, full cache, 60 texts | 33.86 | 33.86 | small model, uncalibrated scores: says nothing about 3.5 bits in general |
| 3 bits, full cache, check read in 2 chunks | 129.8 | 131.3 | earlier chunks come from the cache at INT8 |
| stock, fp32 | 0.00 | 0 | bit-identical with 2 CPU threads, about 1e-11 with 3; the same in vLLM without any of our code |
| stock, bf16, 40 requests | 0.11 | 0 | **78% under 0.0003, not the 90% planned**; 90% mark 0.0004 |

If the check is made to read the served request's blocks on purpose, its KL falls from 3.6 to 1.0 (x 1000): the test for that would notice.

## The lost-fact fix on an H100: every target met (2026-12-28, commit `e56d5cb`)

A prompt's blocks wait for their measurement at INT4 or better (next section). GPU tests pass: 201 unit (10 skipped), 10 real vLLM.
8 GiB of KV, one run per number. Raw files: `20261228_011626/` (Mistral), `20261228_011708/` (Qwen3). "Before": `20261227_232207/`, `20261227_231754/`.

| check | before | **now** | INT4 | target |
|---|---:|---:|---:|---|
| Mistral lookup 41, KL x 1000 | 42.7, wrong | **0.01, right** | 0.00, right | right, below 1 |
| Mistral lookups, mean KL x 1000 | 1.33 | **0.10** | 0.10 | no worse than INT4 |
| Mistral text, mean / worst | 1.13 / 4.6 | **0.76 / 1.7** | 1.41 / 4.3 | no worse than 1.13 |
| Mistral 8K / 1K, tok/s | 1,089 | **1,102** (2% below INT4) | 1,124 | within 3% of INT4 |
| Qwen3 needle 12 at 3 bits, KL x 1000 | 213, wrong | **0.01, right** | 0.01, right | right |

All of it, 3.5 and 3 bits. "Less damage" is INT4 / ours on the same 32 texts, 90% interval:

| | INT4 | 3.5 live | 3 live |
|---|---:|---:|---:|
| Mistral: text | 1.41 | **0.76**, 1.9x less [1.6, 2.2] | 1.46, 1.0x [0.8, 1.2] |
| Mistral: facts (needle / lookup) | 0.02 / 0.10 | 0.01 / 0.10 | 0.08 / 0.10 |
| Mistral: right answers (stock 92 of 96) | 93 | 92 | 92 |
| Qwen3: text | 3.14 | **2.49**, 1.3x less [1.1, 1.5] | 4.55, 0.7x [0.6, 0.9] |
| Qwen3: facts (needle / lookup) | 0.01 / 0.12 | 0.01 / 0.11 | 0.01 / 0.12 |
| Qwen3: right answers (stock 96 of 96) | 96 | 96 | 96 |

- **No fact that stock gets right is lost any more,** at 3.5 or 3 bits. The four Mistral misses are stock's own; INT4 gets one of them (61) right.
- **Qwen3's text did not improve:** 2.33 before, 2.49 now. That is noise: INT4 itself moved from 3.30 to 3.14.
- **3 bits:** facts are safe here, text is not better than INT4's (equal on Mistral, worse on Qwen3).
- Not rerun with the fix: Llama-3.1-8B, Qwen2.5-7B (its lookup 13), GSM8K, speed per user, 1K / 1K throughput, 32K prompts. The numbers for those
  below are from before it. Lost facts were rare (1 of 96), so 96 lookups per model cannot rule them out.

## Why single facts were lost, and the fix (2026-12-28, laptop)

**Cause.** A prompt's blocks were written at the tier the table alone gives, often INT2, and the live score arrived three steps later.
Precision given up cannot come back, so live scores hardly mattered for a prompt's own blocks. Mistral lookup 41: the answer sits in block 89 of 128.
The live score ranks it 1st to 4th of 128 in layers 16-23, but it had already been written at INT2 in five of them. INT2 in those 8 layers alone loses the answer.

**Fix.** A prompt's blocks stay at INT4 or better until they are measured (`ChunkPool.hold`). Same average bits.

Real weights, real `ChunkPool`, 8K prompts, one layer at a time on a Mac (`results/live_score_sim/facts/`). KL to the exact cache x 1000, mean:

| | INT4 | 3.5: before | 3.5: **with hold** | 3: before | 3: with hold |
|---|---:|---:|---:|---:|---:|
| Mistral-7B, 10 facts (the worst of the H100 run among them) | 1.61 | 6.52 | **1.35** | 2.41 | 1.37 |
| - lookup 41 | 0.06 | 9.86 | **0.12** | 14.08 | 0.08 |
| Qwen2.5-7B, 7 facts (the same) | 0.39 | 2.58 | **0.16** | 4.19 | 0.48 |
| - lookup 13 | 1.5 | 17.2 (H100: 18.2) | **0.8** | 21.8, wrong | 3.2 |
| Mistral-7B, 16 texts | 1.13 | 1.51 | **0.98** | 2.96 | 1.61 |
| Qwen2.5-7B, 12 texts | 2.16 | 2.25 | **1.84** | 4.32 | 3.88 |

- Before / with hold on text at 3.5 bits: 1.53x [1.32, 1.78] (Mistral), 1.22x [1.13, 1.31] (Qwen2.5) less damage.
- **3 bits still does 1.4-1.8x more damage than INT4 on text.** It is not ready, even with the facts back.
- Not a copy of the H100 test: the order of requests differs, and generated tokens stay exact here, which flatters INT4 (on the H100 "before" beat it on text).
  Lookup 41 lost its answer there and here only comes close to it. Speed was not measured.

## Four models, speed per user, full GSM8K and 3 bits (2026-12-27, branch `runs-20261227`)

The runs of `docs/NEXT_RUNS.md`. One H100 per run, 8 GiB of KV, same memory for every column, one run per number. All GPU tests pass
(199 unit, 10 skipped; 10 real vLLM). Raw files: `20261227_230655/` (Llama), `20261227_231754/` (Qwen3), `20261227_232207/` (Mistral, Qwen2.5).

**Quality with a full cache.** KL to stock x 1000. "Less damage" is INT4 / 3.5 bits live on the same 32 texts, 90% interval.

| | text: INT4 | text: 3.5 live | less damage on text | facts (needle / lookup): INT4 | facts: 3.5 live | right answers: stock / INT4 / 3.5 live |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 2.43 | **1.19** | 2.0x [1.8, 2.3] | 0.05 / 0.03 | 0.06 / 0.05 | 96 / 96 / 96 of 96 |
| Qwen3-8B | 3.30 | **2.33** | 1.4x [1.3, 1.6] | 0.01 / 0.08 | 0.01 / 0.08 | 96 / 96 / 96 |
| Qwen2.5-7B (new) | 3.18 | **1.65** | 1.9x [1.5, 2.4] | 0.00 / 0.06 | 0.00 / **0.40** | 96 / 96 / 96 |
| Mistral-7B v0.3 (new) | 1.41 | **1.13** | 1.25x [1.1, 1.5] | 0.02 / 0.10 | 0.10 / **1.33** | 92 / 93 / **91** |

- **Text: better than INT4 on all four models,** two of them calibrated with the one command and never tried before.
- **Facts: not better, and sometimes one is hit hard.** The typical fact is as good as INT4's; the averages come from single lookups.
  Mistral request 41 went from 0.00 with INT4 to 42.7 and its answer was lost, request 83 from 0.00 to 13.6 (still right); Qwen2.5
  request 13 from 0.8 to 18.2 (still right). Mistral's other lost answer (61) is one stock gets wrong too.
  Cause and fix: the section above.

**GSM8K, all 1,319 questions, ~4K-token prompts.** No loss visible, to about 1 point either way.

| | stock | INT4 | 3.5 live | 3 live | 3.5 live - stock, 90% interval |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 78.8% | 78.2% | 78.2% | 77.9% | -0.6 +- 1.0 points |
| Qwen3-8B | 90.1% | 89.8% | 90.4% | 90.6% | +0.3 +- 0.7 points |

**3 bits is not safe yet.** Each model lost one fact that stock and INT4 get right (Llama request 19; Qwen3 request 12, KL 0.01 to 213).
On text it ties with INT4 on Llama (1.11x [0.94, 1.31]) and is worse on Qwen3 (0.65x [0.54, 0.79]).

**Speed per user,** 8K in / 256 out, medians:

| | users | stock | INT4 | 3.5 live |
|---|---:|---:|---:|---:|
| Llama: first token / per token (ms) | 16 | 4,876 / 12.4 | 1,131 / 22.0 | 1,375 / 21.2 |
| | 32 | 12,741 / 12.4 | 2,751 / 31.6 | 2,347 / **35.7** |
| Llama: tok/s | 16, 32 | 454, 464 | 604, 661 | 600, 641 |
| Qwen3: first token / per token (ms) | 16 | 5,565 / 13.8 | 1,388 / 22.5 | 1,400 / 22.7 |
| | 32 | 17,056 / 13.8 | 7,057 / 30.3 | 3,149 / **33.6** |
| Qwen3: tok/s | 16, 32 | 384, 389 | 572, 594 | 568, 603 |

- Against INT4: the same at 16 users apart from Llama's first token (22% later). At 32 users the first token comes sooner and each
  later token 11-13% slower; the slowest 1% are 34% slower (44.5 against 33.2 ms on Llama, 42.9 against 31.9 on Qwen3). End to end is
  within about 6% either way.
- Against stock: 1.3-1.55x throughput and the first token 3.5-5.4x sooner, but each later token takes 1.6-2.9x as long.

**Throughput of the new models** (x stock):

| | 1K / 1K: INT4 | 1K / 1K: 3.5 live | 8K / 1K: INT4 | 8K / 1K: 3.5 live |
|---|---:|---:|---:|---:|
| Mistral-7B | 1.53x | **1.72x** | 1.74x | 1.71x |
| Qwen2.5-7B | 1.23x | **1.31x** | 1.14x | 1.12x |

Qwen2.5 gains less because its KV per token is less than half as large: stock already holds 150K tokens in 8 GiB, against 66K.

## Current numbers: 3.5 bits with live scores, two models, up to 32K prompts (2026-12-27)

`ECHOKV_MEM_BITS=3.5 ECHOKV_SCORES=auto ECHOKV_LIVE=1`. One H100, 8 GiB of KV (16 GiB at 32K), same memory for every column, one run
per number. Damage is KL to stock x 1000 with a full cache: "text" on the 128 tokens after 32 WikiText passages of 8K (8 passages at
32K), "facts" on the answers of 96 lookups (32 at 32K). Raw files: `20261227_212712/` (Llama), `20261227_212705/` (Qwen), `20261227_214134/` (32K).

| | stock | INT4 | table | **live** |
|---|---:|---:|---:|---:|
| **Llama-3.1-8B:** KV tokens in the same memory | 1x | 2.98x | 3.31x | **3.31x** |
| 256 x (1K in, 1K out) | 3,450 tok/s | 1.54x * | 1.74x * | **1.76x** |
| 64 x (8K in, 1K out) | 617 tok/s | **1.78x** * | 1.76x * | 1.77x |
| text: mean / worst | 0 | 2.43 / 3.6 * | 1.40 / 2.8 * | **1.20 / 2.6** |
| facts; right answers | 0; 96/96 | **0.040**; 96/96 * | 0.119; 96/96 * | 0.044; 96/96 |
| **Llama-3.1-8B at 32K:** KV tokens in the same memory | 1x | 3.08x | 3.42x | **3.42x** |
| 32 x (32K in, 256 out) | 121 tok/s | **1.24x** | - | 1.22x |
| text: mean / worst | 0 | 2.86 / 3.5 | 1.79 / 4.6 | **1.75** / 4.9 |
| facts; right answers | 0; 32/32 | 0.32; 32/32 | 0.34; 32/32 | **0.27**; 32/32 |
| **Qwen3-8B:** KV tokens in the same memory | 1x | 2.95x | 3.28x | **3.28x** |
| 256 x (1K in, 1K out) | 3,187 tok/s | 1.52x * | - | **1.55x** |
| 64 x (8K in, 1K out) | 529 tok/s | 1.69x * | - | **1.90x** |
| text: mean / worst | 0 | 3.11 / 7.0 * | **2.16** / 5.7 | 2.22 / **5.3** |
| facts; right answers | 0; 96/96 | 0.043; 96/96 * | 0.006; 96/96 | **0.005**; 96/96 |

\* and stock's speed: from earlier runs of the same test (`20261227_172324/`, `20261227_172318/`, `20261227_195946/`, `20261227_180627/`).

- **Against INT4:** 11% more tokens in the same memory and less damage on text: 2.0x [1.8, 2.3] (Llama), 1.4x [1.2, 1.6] (Qwen), 1.6x
  [1.2, 2.4] (Llama at 32K, 8 passages, one of them worse than INT4). Speed: clearly faster in two of five tests, equal in three.
- **Against the table:** 1.16x [1.07, 1.27] less damage on Llama's text and 2.7x [1.8, 3.9] on its facts at 8K. No difference on Qwen or
  at 32K.
- **Answers:** no version, INT4 included, got a fact wrong. The gain is in how close the output stays to the full-precision model;
  no test here shows better answers than INT4's.
- **Qwen's facts are noise:** one lookup decides the mean, and it went either way in two runs of the same table (0.042, 0.006).
- Not measured: time per token under load with live scores, other models, 70B, repeated runs.

**How live scores got here** (3.5 bits, H100, text mean / worst; facts):

| | first version | compared within a request | cautious: leaning on the table | **with a floor (now)** |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 1.17 / 3.1; 0.021 | 1.37 / 5.4; 0.029 | 1.29 / 3.0; 0.116 | **1.20 / 2.6; 0.044** |
| Qwen3-8B | 3.89 / 19.3; 0.038 | 2.27 / 9.7; 0.005 | 2.19 / 5.6; 0.046 | **2.22 / 5.3; 0.005** |

The floor: live scores may raise a block freely, but lower it to half the table's score at most (`pool.FLOOR`). It was chosen on two small models:

Real output KL at 3.5 bits relative to INT4 (HF, simulated quantization, 4K prompts, 20 texts and 16 facts per model, never used
before; `results/live_score_sim/real4.txt`): mean / worst.

| | table | per request | cautious | **with floor** |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, text | 0.35 / 0.74 | 0.81 / 2.94 | 0.35 / 0.69 | **0.36 / 0.92** |
| Qwen2.5-0.5B, facts | 0.38 / 3.65 | 0.01 / 0.61 | 0.02 / 0.27 | **0.01 / 0.52** |
| Llama-3.2-1B, text | 0.58 / 1.02 | 0.78 / 2.40 | 0.56 / 1.32 | **0.58 / 1.50** |
| Llama-3.2-1B, facts | 1.43 / 3.14 | 0.07 / 0.43 | 0.57 / 0.99 | **0.06 / 0.50** |

Raw files: `20261227_195946/` (cautious, table on Llama; its Qwen run hit the time limit before the table), `20261227_185012/`,
`20261227_190411/` (per request), `20261227_180627/`, `20261227_172318/` (INT4, Qwen's table).

## A second model, Qwen3-8B: a flaw found and fixed (2026-12-27)

Calibrated with one command (`docs/ECHOKV_VLLM_PLUGIN.md`, "A new model"). One Modal H100, 8 GiB of KV, one run per number. Raw
files: `20261227_180627/` (speed, quality before the fix), `20261227_185012/` (quality after it, commit `4784ffc`).

| | stock | INT4 | 3.5 bits, table | 3.5 bits, live, before | **3.5 bits, live** | 3 bits, live |
|---|---:|---:|---:|---:|---:|---:|
| KV tokens in 8 GiB | 58,240 | 171,840 | 190,912 | 190,912 | 190,912 | 214,656 |
| 256 x (1K in, 1K out), tok/s | 3,187 | 4,837 (1.52x) | - | 4,932 (1.55x) | not run | - |
| 64 x (8K in, 1K out), tok/s | 529 | 891 (1.69x) | - | 992 (1.88x) | not run | - |
| KL to stock x 1000, full cache | 0 | 3.11 ± 0.19 | **2.20 ± 0.18** | 3.89 ± 0.72 | **2.27 ± 0.29** | 5.36 ± 0.88 |
| INT4's KL / this [90% interval] | | 1 | 1.4 [1.2, 1.6] | 0.8 [0.6, 1.1] | 1.4 [1.1, 1.7] | 0.6 [0.4, 0.8] |
| passages worse than INT4, of 32; worst KL (INT4's: 7.0) | | | 4; 6.4 | 13; 19.3 | 5; 9.7 | 21; 22.5 |
| retrieval at 8K, exact answers | 96/96 | 96/96 | 96/96 | 96/96 | 96/96 | 96/96 |

- **The flaw:** live scores did more damage than the table alone. Measured blocks lost about 10x of their value just by being measured
  (the calibration fits the typical block, the table holds the average, which a few blocks dominate), and requests whose queries
  measure high took memory from the others. The test's random-token fillers do.
- **The fix:** every request's live scores are scaled so that its typical block scores what the table says (`ChunkPool.relative`). On the
  same 32 passages the damage fell 1.7x [1.4, 2.0].
- **On this model live scores do not beat the table:** 1.0 [0.8, 1.2]. They are better on 23 of 32 passages, but have the worse tail.
- **3 bits is too low here.** 3.5 bits holds on both models.
- **Predictions from gradients are not enough.** They said live scores would be safe on Qwen before the fix, because they looked at
  requests one by one. The replay of the whole test (`results/live_score_sim/replay.py`) shows the flaw, but still favours live scores
  over the table, which the H100 does not confirm.

## Llama-3.1-8B again, with the fix: live scores tie with the table (2026-12-27)

The same quality test as below, commit `efda97e`, raw files `20261227_190411/`. Speed was not measured again.

| KL to stock x 1000, full cache | INT4 | table | live, before | **live, fixed** |
|---|---:|---:|---:|---:|
| 3.5 bits | 2.43 ± 0.09 | 1.44 ± 0.09 | 1.17 ± 0.12 | **1.37 ± 0.16** |
| 3 bits | 2.43 ± 0.09 | 2.69 ± 0.20 | 1.75 ± 0.20 | 2.30 ± 0.32 |

- **3.5 bits does 1.8x less damage than INT4** [1.5, 2.1], worse on 2 of 32 passages. Against the table: 1.05 [0.9, 1.2], a tie.
- **On this model the fix costs some quality on average:** 1.37 against 1.17, 1.2x [1.05, 1.3]. Why is not known.
- **The lookup that failed at 3 bits in every earlier live run is now right:** retrieval is 96/96 at 3.5 and at 3 bits.
- We keep the fix: on Qwen3-8B live scores were on average no better than INT4 without it.
- **So on both models, at 3.5 bits, live scores now equal the table in quality and both beat INT4.** Making live scores beat the table on
  every model is the open problem: they are better on most passages and worse on a few.

## Live scores in the plugin: precision follows what requests read (2026-12-27)

**Measured before the fix described above.** Current quality numbers are in the section above.

`ECHOKV_LIVE=1` on top of the score table. When a prompt has been read, its last 8 queries are used to measure how much
quantizing each block would change their output; that corrects the table block by block. Llama-3.1-8B, one Modal H100,
8 GiB of KV, one run per number, commit `e2d2b01`. Raw files: `20261227_172324/` (speed), `20261227_172318/` (tests, quality),
`20261227_162715/` (fixed table and 2.5 bits; quality of an earlier version of the live score, commit `77c2d39`).

| | stock | INT4 | 3.5 bits, table | **3.5 bits, live** | 3 bits, table | 3 bits, live |
|---|---:|---:|---:|---:|---:|---:|
| KV tokens in 8 GiB | 65,536 | 195,072 | 216,704 | 216,704 | 243,712 | 243,712 |
| 256 x (1K in, 1K out), tok/s | 3,450 | 5,319 (1.54x) | 5,997 (1.74x) | **5,901 (1.71x)** | - | 5,876 (1.70x) |
| 64 x (8K in, 1K out), tok/s | 617 | **1,101 (1.78x)** | 1,084 (1.76x) | 1,071 (1.74x) | - | 1,071 (1.74x) |
| KL to stock x 1000, full cache | 0 | 2.43 ± 0.09 | 1.44 ± 0.09 * | **1.17 ± 0.12** | 2.69 ± 0.20 * | 1.75 ± 0.20 |
| INT4's KL / this [90% interval] | | 1 | 1.7 [1.6, 1.9] * | **2.1 [1.8, 2.5]** | 0.9 [0.8, 1.1] * | 1.4 [1.2, 1.7] |
| retrieval at 8K, exact answers | 96/96 | 96/96 | 96/96 * | 96/96 | 96/96 * | **95/96** |
| the same, KL x 1000 on the answer: needle / lookup | 0 | 0.05 / 0.03 | 0.11 / 0.12 * | 0.01 / 0.03 | 0.28 / 0.52 * | 0.01 / 0.27 |
| GSM8K, 512 questions, 4K tokens of examples | 77.3% | 76.4% | - | 76.0% (p = 0.21) | - | 77.0% (p = 0.85) |

\* from `20261227_162715/`, against that run's own stock and INT4 (2.49).

- **3.5 bits with live scores is the setting to use on this model:** 11% faster than INT4 on short prompts, 11% more tokens, half
  the damage. On 8K prompts it is 3% slower than INT4: there it buys quality and room, not speed.
- **3 bits now does less damage than INT4** (it did not with the table alone), but it is not safe: the same lookup prompt fails
  in all three runs with live scores. It passes with the table at 3 bits and with live scores at 2.5 and 3.5. The cause is not known.
- 2.5 bits is too low: KL 3.84 ± 0.93, one passage at 31.
- **What it costs:** 1-2% of the table's throughput. Measuring generated tokens too (`ECHOKV_LIVE_INTERVAL=64`) costs about 3% more
  and gained nothing here (KL 1.15 against 1.19 in one run, `20261227_170557/`), so it is off by default.
- GSM8K shows no significant difference, but it could not detect a loss of a point or two either.
- Not measured: other models, 32K prompts in the plugin, 70B, serving latency, long answers (drift covers 128 tokens), several seeds.

**Choices behind it** (1B model on a laptop, estimated damage / INT4's, `results/live_score_sim/`): the last 8 queries beat 1,
16 or 128 spread ones; keys and values can be read back quantized; an unmeasured block counts 2x its table score, because
precision given up cannot come back; sharing a block's score with its neighbours does not help; the calibration's weights
between table and measurement are near the best.

## Tiers per block in the plugin: faster than INT4 and closer to stock (2026-12-27)

Llama-3.1-8B, one Modal H100, 8 GiB of KV for every config, one run per number. `ECHOKV_SCORES=llama-3.1-8b-instruct` with
`ECHOKV_MEM_BITS` 4, 3.5 or 3; all layers share one pool of memory. Commit `68e246e`; raw files `20261227_142849/` (speed),
`20261227_142922/` (quality), `20261227_144901/` (8K/1K and 32 users).

| | stock | INT4 | 4 bits | 3.5 bits | 3 bits |
|---|---:|---:|---:|---:|---:|
| KV tokens in 8 GiB | 65,536 | 195,072 | 195,072 | 216,704 | 243,712 |
| 256 x (1K in, 1K out), tok/s | 3,449 | 5,328 (1.54x) | 5,258 (1.52x) | **5,996 (1.74x)** | 5,957 (1.73x) |
| 64 x (8K in, 1K out), tok/s | 619 | **1,091 (1.76x)** | - | 1,059 (1.71x) | 1,075 (1.74x) |
| 8K in, 256 out, 16 users, tok/s | 455 | 603 (1.33x) | 603 (1.33x) | 604 (1.33x) | 607 (1.34x) |
| 8K in, 256 out, 32 users, tok/s | 465 | 662 (1.42x) | - | 648 (1.39x) | 676 (1.46x) |
| the same: median TTFT / time per token, ms | 12,706 / **12** | 2,724 / 32 | - | 2,298 / 35 | **1,608** / 38 |
| the same: end to end, median / p99, s | 16.1 / 19.2 | **10.8 / 18.7** | - | 11.3 / 20.2 | 11.4 / 21.1 |

Quality **with the cache full** (`evaluation/serving/echokv_task_quality.py`; other requests keep the pressure up):

| | stock | INT4 | 4 bits | 3.5 bits | 3 bits |
|---|---:|---:|---:|---:|---:|
| KL to stock x 1000, 32 WikiText passages, tokens 7,936-8,192 generated by force | 0 | 2.50 ± 0.10 | **0.90 ± 0.05** | 1.39 ± 0.09 | 2.67 ± 0.19 |
| INT4's KL / this [90% interval] | | 1 | 2.8 [2.5, 3.1] | 1.8 [1.6, 2.0] | 0.9 [0.8, 1.1] |
| extra loss, nats per token | 0 | +0.0037 ± 0.0012 | +0.0005 ± 0.0008 | +0.0015 ± 0.0010 | +0.0044 ± 0.0013 |
| retrieval at 8K, exact answers | 64/64 | 64/64 | 64/64 | 64/64 | 63/64 |
| GSM8K, 512 questions with 4K tokens of examples | 77.5% | 76.4% | 77.9% | 77.1% | 76.4% |

- **3.5 bits is the best fixed-table setting on this model:** 13% more throughput than INT4 where memory is the limit and requests are
  short, with 1.8x less damage.
- **On 8K prompts there is no clear gain in speed over INT4**, only in quality.
- GSM8K cannot tell these apart: every difference to stock has p > 0.35.
- A first version lost 7 of 64 retrievals at 3 bits, because a prompt read its own tokens back compressed while it was
  being processed. It now uses the exact values. INT4 gains from this too.
- Not measured: other models, 32K prompts in the plugin, 70B, several seeds, prefix caching.

**How low can the average go?** Simulation, 87 requests at 8K and 32K, mean KL x 1000 (INT4: 0.63, INT2: 44).
Full table: `evaluation/quality_contract/results/llama8_low_budget_long.txt`.

| choice of blocks | 3 bits | worse than INT4 on | 2.5 bits | worse than INT4 on |
|---|---:|---:|---:|---:|
| fixed table, memory shared by layers (the plugin's rule) | 0.53 | 46 of 87 | 1.53 | 78 of 87 |
| table + score from live queries, shared | **0.30** | 10 of 87 | 0.85 | 44 of 87 |
| fixed table, equal memory per layer | 12.6 | 80 of 87 | 13.3 | 83 of 87 |
| oldest blocks first | 16.7 | 87 of 87 | 23.4 | 87 of 87 |

So 3 bits is about the floor for the fixed table; a live score pushes it lower (it is in the plugin now, see above). Sharing memory between layers is essential here.

## Quality at a fixed memory budget: Llama-3.1-8B, 8K and 32K prompts (2026-12-27, branch `quality-contract`)

Simulated quantization in Hugging Face (fp32, no vLLM), one Modal H100, $3 including a trial. 87 requests, calibrated
once on 8 other requests at 8K. Damage is mean output KL; the table gives **INT4's damage divided by the method's**
(above 1 is better than INT4, [90% interval]). Full table: `evaluation/quality_contract/results/llama8_budget_long.txt`;
script: `scripts/modal_quality_contract.py`.

| average bits, method | 8K ordinary text (12) | 8K needle (16) | 8K lookup (16) | 32K ordinary text (11) | 32K needle (16) | 32K lookup (16) |
|---|---:|---:|---:|---:|---:|---:|
| *INT4's KL (nats/token)* | *.0016* | *.0003* | *.0001* | *.0017* | *.0004* | *.0002* |
| 4.0, our blocks, memory shared across layers | **12.5** [9.9, 16] | **28** [17, 43] | **21** [13, 35] | **11.4** [7.5, 22] | **137** [75, 237] | **22** [7, 46] |
| 4.0, our blocks, 4 bits per layer (today's layout) | 12.3 [9.1, 17] | 13 [8, 20] | 2.5 [1.6, 4.1] | 5.5 [3.4, 12] | 120 [65, 215] | 1.3 [0.3, 20] |
| 4.0, same mix, oldest blocks shrunk first | 0.05 | 0.10 | 0.03 | 0.06 | 0.10 | 0.11 |
| 4.0, the same but the first block kept | 2.4 [2.0, 3.2] | 0.6 | 0.6 | 1.0 [0.6, 2.1] | 1.1 | 0.3 |
| 3.5, our blocks, shared | 5.8 [4.6, 7.4] | 11 | 6.2 | 4.2 [2.7, 8.4] | 78 | 21 |
| 3.5, our blocks, 3.5 bits per layer | 2.6 [1.9, 3.6] | 10 | 1.1 | 1.5 [0.9, 2.9] | 47 | 0.4 |

- **Shared memory at 4 bits beat INT4 on 87 of 87 requests.** Its mix is 7% INT8, 80% INT4, 13% INT2.
- **At 4 bits per layer most of the gain on ordinary text is already there** (87 requests, worse than INT4 on 3), so the
  shared pool is not needed for a first version. It matters more at 32K and below 4 bits.
- **No task shows a benefit yet.** INT4 answered all 64 retrieval questions correctly, and so did every other setting,
  including oldest-first. INT4 loses only 0.0016 nats here, so what can be gained at INT4's memory is small.
- Payload bits only. Scales and minimums add about 1 bit, so 3.5 bits is about 10% less memory than INT4, not 12.5%.
- Not measured: speed, the plugin itself, shrinking blocks that were first written at INT8 on 8B.

## GPU: DGX Spark (GB10), Llama-3.1-8B-Instruct, bf16

Raw files: [`results/echokv_gpu/dgx_spark_Llama-3.1-8B-Instruct/`](results/echokv_gpu/dgx_spark_Llama-3.1-8B-Instruct/).

### Quality

WikiText-103 test set, 32 passages × 2,048 tokens. ΔNLL is the change in
prompt NLL against stock vLLM (NLL 1.886). Lower is better.

| config | ΔNLL | perplexity | stored bits | tiers chosen |
|---|---:|---:|---:|---|
| EchoKV INT8 | −0.0006 | ≈ 0% | 8.0 | all INT8 |
| **EchoKV INT4** | **+0.0066** | **+0.7%** | **4.0** | all INT4 |
| EchoKV INT2 | +0.196 | +22% | 2.0 | all INT2 |
| live, τ=0.005 | +0.0065 | +0.7% | 4.25 | INT4, layers 13–14 INT8 |
| live, τ=0.01 (default) | +0.0066 | +0.7% | 4.0 | all INT4 |
| live, τ=0.02 | +0.0066 | +0.7% | 4.0 | all INT4 |
| live, τ=0.05 | +0.0152 | +1.5% | 3.94 | layer 0 INT2, rest INT4 |

INT4 differences below ~0.003 nats are noise: they come from rounding flips
(measured, see the docs).

### Capacity and throughput

8 GiB KV-cache budget for every config. 256 requests × (1,024 tokens in,
256 out). CUDA graphs on (piecewise).

**Current code**, short prompts: 256 × (1,024 in, 256 out). From
`round2_throughput_short.json`.

| config | KV tokens | capacity | output tok/s | speed |
|---|---:|---:|---:|---:|
| stock vLLM (bf16) | 65,536 | 1.00× | 341.4 | 1.00× |
| EchoKV INT8 | 116,288 | 1.77× | 394.1 | **1.15×** |
| EchoKV INT4 | 209,024 | 3.19× | 461.0 | **1.35×** |
| live, 6-bit budget | 149,440 | 2.28× | 404.5 | **1.18×** |
| live, 4-bit budget | 209,024 | 3.19× | 456.9 | **1.34×** |

**Current code**, long prompts (memory-bound): 64 × (8,192 in, 256 out).
At this length 8 GiB holds about 7 requests in bf16 and about 23 in INT4.
From `round2_throughput_long.json`.

| config | KV tokens | output tok/s | total tok/s | wall time | speed |
|---|---:|---:|---:|---:|---:|
| stock vLLM (bf16) | 65,536 | 46.5 | 1,534 | 352 s | 1.00× |
| **EchoKV INT4** | 209,024 | **65.1** | **2,149** | **252 s** | **1.40×** |

Speed tracks capacity: the more KV tokens fit, the bigger the batches vLLM
can run.

**Before the speed fixes** (from `throughput.json`). The fixes in commit
`7372522` were:
- a per-step batch layout built once instead of per layer
- fused bf16 prefill attention
- fp16 tensor-core decode dots

| config | KV tokens | capacity | output tok/s | speed |
|---|---:|---:|---:|---:|
| stock vLLM (bf16) | 65,536 | 1.00× | 347.0 | 1.00× |
| EchoKV INT8 | 116,288 | 1.77× | 158.4 | 0.46× |
| EchoKV INT4 | 209,024 | 3.19× | 170.6 | 0.49× |
| live, 6-bit budget | 149,440 | 2.28× | 156.3 | 0.45× |
| live, 4-bit budget | 209,024 | 3.19× | 168.9 | 0.49× |

The quality table above was measured before the speed fixes. INT4
re-checked on the current code: ΔNLL +0.0055 (`round2_quality_int4.txt`).

The DGX Spark has ~273 GB/s memory bandwidth (an H100 has ~3.3 TB/s), so
treat absolute tok/s as Spark-specific. The ratios against stock are the
meaningful numbers.

### Long contexts and serving latency (current code, commit `416aa80`)

**32K-token contexts:** 16 × (32,768 in, 256 out), 8 GiB KV. At this
length, stock fits 2 requests in memory, INT8 about 3.5 and INT4 about 6.
From `round3_throughput_32k.json`.

| config | KV tokens | output tok/s | total tok/s | wall time | speed |
|---|---:|---:|---:|---:|---:|
| stock vLLM (bf16) | 65,536 | 4.2 | 543 | 974 s | 1.00× |
| EchoKV INT8 | 116,288 | 12.8 | 1,655 | 319 s | **3.05×** |
| EchoKV INT4 | 209,024 | 16.2 | 2,094 | 252 s | **3.86×** |

**Serving latency:** `vllm serve` driven by `vllm bench serve`. 8,192-token
prompts, 256 out, closed loop at fixed concurrency, 8 GiB KV. Times in ms.
From `round3_latency_8k.json`.

| config | users | out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | E2E p50 |
|---|---:|---:|---:|---:|---:|---:|
| stock | 4 | 35 | 3,040 | 7,483 | 101 | 28,759 |
| EchoKV INT4 | 4 | 35 | 3,010 | 7,776 | 101 | 28,817 |
| stock | 16 | 45 | 44,847 | 78,728 | 136 | 79,569 |
| EchoKV INT4 | 16 | **68** | **3,734** | 32,333 | 209 | **57,168** |
| stock | 32 | 45 | 124,797 | 158,269 | 136 | 159,507 |
| EchoKV INT4 | 32 | **74** | **21,162** | 93,518 | 294 | **97,297** |

**Profile:** 64 × (1,024 in, 128 out). From
`round3_profile_summary.txt`. The Spark ran ~2× slower overall in this
session for both configs, so only the comparison between them is
meaningful.
- **Wall time:** EchoKV 66.7 s vs stock 80.5 s.
- **Prefill attention:** 1.3 s GPU (was 5.3 s with the fused kernel). It
  now dequantizes once, then runs flash-attention.
- **Decode kernel:** 6.6 s.
- **Remaining cost:** ~10 s of GPU idle time, caused by a blocking
  host-to-device copy in the write path. This is fixed in round 4 below.

**Round 4 profile** (current code, commit `1546036`): pinned non-blocking
host-to-device copies, and the canary no longer waits on the GPU. Same
workload; from `round4_profile.json`. GEMM times match the first round-3
session to within 1%, so the machine ran at full speed.

| | fused prefill (round 3, first session) | **current** | stock (same-speed session) |
|---|---:|---:|---:|
| wall time | 31.5 s | **26.8 s** | 35.8 s |
| GPU idle | 1.0 s | **0.9 s** | 0.1 s |
| prefill attention (GPU) | 5.3 s | **0.73 s** | — |

EchoKV now finishes this short-prompt workload **1.34× faster than stock**.
At 16 users with 8K prompts, round-4 latency matches round 3 (68 tok/s,
TTFT p50 3.7 s, TPOT 208 ms; `round4_latency_c16.json`). That load is
decode-bound on the GPU, so removing CPU stalls doesn't change it.

### Round 5 (commit `e389602`)

Changes:
- A shared tile loader for the decode, fused-prefill and dequantize
  kernels. It reads K's scale/min once per tile instead of once per token.
- Decode-kernel autotuning per GPU.
- Per-step write bookkeeping done once per step on the host.

All unit tests pass on the GPU (`round5_unit.txt`, `round5b_unit.txt`).

**Profile:** same workload as round 4, 64 × (1,024 in, 128 out).
From `round5_profile.json`.

| | round 4 | round 5 | stock |
|---|---:|---:|---:|
| wall time | 26.8 s | **26.5 s** | 35.6 s |
| GPU idle | 0.9 s | 0.8 s | 0.1 s |
| decode kernel (GPU) | 3.43 s | 3.37 s | — |
| KV writes (GPU) | 0.86 s | **0.56 s** | — |
| prefill attention (GPU) | 0.73 s | 0.73 s | — |

- **Writes are 35% cheaper on the GPU.**
- **Decode barely moved (−2%).** The per-token stats loads weren't what
  limited it.
- **Decode is 13% of GPU time.** Most of the rest is the model's matrix
  multiplies, the same work stock does.

**CPU waiting on the GPU.** The trace shows the host blocked on the GPU
for ~23 s of the 26.5 s wall time:

| where | cause | calls | CPU blocked |
|---|---|---:|---:|
| block open | `sealed[idx] = 0`: the scalar becomes a CPU tensor, and copying it blocks | 608 | 12.7 s |
| metadata build | copying `slot_mapping` and `seq_lens` back from the GPU | 715 | 8.5 s |
| write | `block_res[idx] = -1` (same scalar issue) | 1,120 | 1.6 s |

On the Spark this barely costs anything: the GPU is the bottleneck, so
the CPU would be waiting somewhere anyway. On a faster GPU, the CPU would
sit in these waits instead of preparing the next step.

The fix, after `e389602`:
- `index_fill_` replaces the scalar assignments.
- The builder computes the slot mapping on the host instead of copying it
  back. It reads vLLM's CPU block table (V1 model runner) or a host mirror
  of the block-table writes (V2 runner, the default on CUDA). It falls back to the copy under
  speculative decoding or context parallelism.
- `ECHOKV_CHECK_HOST_SLOTS=1` checks every step against vLLM's own
  mapping. The end-to-end test runs with it on.

**Confirmed on the GPU** (commit `7957e9d`, `round5b_profile.json`):
- The end-to-end test passes with `ECHOKV_CHECK_HOST_SLOTS=1`, so the
  host mapping matched vLLM's on every step.
- CPU time in `echokv.build` fell from 8.5 s to 0.14 s.
- CPU time in `write.open` fell from 12.8 s to 0.3 s.
- Wall time is 26.3 s (vs 26.5 s); the Spark was GPU-bound either way.

Where the CPU waits now:
- **Kernel launches (10.8 s):** the CPU runs far enough ahead to fill the
  GPU's launch queue.
- **vLLM's own once-per-step sync:** stock vLLM has it too.

The remaining per-layer cost on a faster GPU is launches. Each decode call
merges its split results with ~13 small PyTorch kernels, which could be
folded into the Triton kernel.

**Serving latency:** 8,192-token prompts, 256 out, 8 GiB KV. Matches
rounds 3 and 4 to within ~1%. From `round5_latency.json`.

| config | users | out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | E2E p50 |
|---|---:|---:|---:|---:|---:|---:|
| stock | 16 | 46 | 44,257 | 77,586 | 135 | 78,583 |
| EchoKV INT4 | 16 | **68** | **3,766** | 32,595 | 210 | **57,416** |
| stock | 32 | 46 | 123,440 | 156,508 | 135 | 157,880 |
| EchoKV INT4 | 32 | **74** | **21,423** | 93,916 | 295 | **97,777** |

**Why time per token is higher.** TPOT ≈ (requests decoding at once) ÷
(output throughput):

| | requests in memory | ÷ out tok/s | predicted TPOT | measured TPOT |
|---|---:|---:|---:|---:|
| stock | 7 | 46 | 152 ms | 135 ms |
| EchoKV, 16 users | 16 | 68 | 235 ms | 210 ms |
| EchoKV, 32 users | 24 | 74 | 324 ms | 295 ms |

Stock holds 7 of these requests in 8 GiB; INT4 holds 24.
- **Throughput is mostly prefill.** Each request prefills 8,192 tokens
  for 256 output tokens, and prefill is the same work in both configs.
- **More requests share each step.** Running more requests at once raises
  each one's TPOT, while the queueing wait (TTFT) falls.
- **A faster decode kernel can't change this much.** A deployment that
  needs stock-level TPOT can cap concurrency with `--max-num-seqs`, at the
  cost of TTFT.

**Very long contexts:** stock vs INT4. From `round5_ctx64k.json` and
`round5_ctx128k.json`.

| workload | KV | stock fits | INT4 fits | stock wall | INT4 wall | speed |
|---|---:|---:|---:|---:|---:|---:|
| 8 × (65,536 in, 256 out) | 16 GiB | 1 | 6 | 429 s | 284 s | **1.51×** |
| 4 × (130,048 in, 256 out) | 24 GiB | 1 | 4 | 471 s | 367 s | **1.28×** |

- **Both configs are prefill-bound** at these lengths (~1,400–1,850
  prompt tok/s).
- **The gain is decoding together.** Stock decodes its requests one at a
  time; INT4 decodes them together.
- **Longer outputs would widen the gap.**
- **128K needs EchoKV in a smaller budget.** Stock can't hold one 128K
  request in 8 GiB; INT4 holds 1.6.

**Quality under a memory budget:** live controller at τ=0.005 with
`ECHOKV_MEM_BITS` 4, 6 and 8. Same quality setup as above. From
`round5_budget.json`.

| config | ΔNLL | stored bits | tiers chosen |
|---|---:|---:|---|
| static INT4 | +0.0065 | 4.0 | all INT4 |
| live, 4-bit budget | +0.0065 | 4.0 | all INT4 (forced) |
| live, 6-bit budget | +0.0053 | 4.12 | INT4, layer 14 INT8 |
| live, 8-bit budget | +0.0061 | 4.25 | INT4, layers 13–14 INT8 |

- **The budget caps correctly.** The controller wants INT8 for layers
  13–14 at τ=0.005. An 8-bit budget lets both have it, a 6-bit budget
  one, and a 4-bit budget none.
- **Quality stays within INT4's noise (±0.003) in all three.**

### What this means

- **The quantizer is the big win.** Per-channel K quantization with fp16
  min makes INT4 nearly free at 8B.
- **The controller behaves correctly, but there's little to adapt here.**
  INT4 is already safe in every layer, so the live controller picks INT4
  almost everywhere.
- **INT2 costs more than it saves.** Moving one layer to INT2 at τ=0.05 cost
  +0.009 nats for 0.06 bits saved, so INT2 should be a last resort.

### Round 7: decode steps as CUDA graphs (commit `8dc2792`)

The builder does all host work once per step, and vLLM replays
decode-only steps as one CUDA graph (see Next). The first Spark run
crashed in the canary: vLLM builds layers under bf16 as the default
dtype, so the K_ref buffer came out bf16. Commit `8dc2792` fixes it, and
the GPU e2e test now runs in bf16. All tests pass on the GPU, including
the e2e with graphs (`graphs_unit.txt`).

**Profile:** 64 × (1,024 in, 128 out), from `graphs_profile.json`.

| | round 5 | round 7 | stock |
|---|---:|---:|---:|
| wall time | 26.5 s | **24.6 s** | 35.2 s |
| GPU busy | 25.7 s | 24.5 s | 35.1 s |
| decode kernel (GPU) | 3.37 s | 3.14 s | — |
| KV writes (GPU) | 0.56 s | **0.16 s** | — |

- **No GPU idle time left.** It was already small on the Spark, whose GPU
  is slow enough to hide Python. The H100 will show what this is worth.
- **KV writes cost about a third of what they did,** now two kernels per
  layer: 0.56 s of GPU time in round 5, 0.16 s of write kernels in
  round 7. (The round-7 `echokv.write` scope reads 0.12 s, but it only
  sees the 288 eager calls: graph replays bypass the profiler scopes.)
- **The decode kernel is the largest EchoKV cost:** 13% of GPU time.

**Throughput,** 256 × (1,024 in, 256 out), 8 GiB KV. From
`graphs_short.json`.

| config | out tok/s | speed | round 5 |
|---|---:|---:|---:|
| stock vLLM (bf16) | 349.1 | 1.00× | 1.00× |
| EchoKV INT4 | 528.4 | **1.51×** | 1.35× |
| live, 4-bit budget | 525.9 | **1.51×** | 1.34× |

**Serving latency,** 8,192-token prompts, 256 out, 8 GiB KV. From
`graphs_latency.json`.

| config | users | out tok/s | TTFT p50 | TPOT p50 | E2E p50 |
|---|---:|---:|---:|---:|---:|
| stock | 16 | 46 | 44,263 | 134 | 78,379 |
| EchoKV INT4 | 16 | **70** | **3,740** | 204 | **55,833** |
| live, 4-bit | 16 | 68 | 3,920 | 209 | 57,448 |
| stock | 32 | 46 | 123,328 | 134 | 157,567 |
| EchoKV INT4 | 32 | **76** | **21,189** | 288 | **95,689** |
| live, 4-bit | 32 | 73 | 22,070 | 298 | 98,615 |

These are 2–3% better than round 5. Prefill dominates this workload, and
the TPOT gap is still set by concurrency, not kernel speed.

### Round 7 on one H100 (commit `ac13e59`)

Same script and workloads as the Spark run above, Llama-3.1-8B-Instruct,
on one Modal H100. Raw files:
`results/echokv_gpu/20261103_143942/Llama-3.1-8B-Instruct/`. All 93 unit
tests and the three GPU e2e tests pass, including the check that greedy
text with CUDA graphs matches eager.

**The CPU bottleneck is gone.** 64 × (1,024 in, 128 out), from
`graphs_profile.json`:

| config | round 6 wall | round 6 GPU busy | round 7 wall | round 7 GPU busy |
|---|---:|---:|---:|---:|
| stock | 3.7 s | 3.6 s | 3.8 s | 3.6 s |
| EchoKV INT4 | 8.1 s | 3.5 s | **3.8 s** | 3.5 s |

The largest EchoKV cost is now the decode kernel: 1.08 s of GPU time,
against 0.53 s for stock's flash-attention (prefill and decode together).
KV writes are 0.07 s.

**Throughput,** 256 × (1,024 in, 256 out), 8 GiB KV, from
`graphs_short.json`. (Corrected 2026-12-26: memory does limit stock here. Its cache holds about 51
of these requests, so EchoKV loses in spite of running more at once.)

| config | KV tokens | out tok/s | speed |
|---|---:|---:|---:|
| stock vLLM (bf16) | 65,536 | 3,477 | 1.00× |
| EchoKV INT4 | 209,024 (3.19×) | 3,135 | **0.90×** |
| live, 4-bit budget | 209,024 (3.19×) | 3,143 | **0.90×** |

Round 6 measured 0.61× on this workload, but on an H200, so it is not a
like-for-like comparison.

**Serving latency,** 8,192-token prompts, 256 out, 8 GiB KV, medians in ms,
from `graphs_latency.json`:

| config | users | out tok/s | TTFT p50 | TPOT p50 | E2E p50 |
|---|---:|---:|---:|---:|---:|
| stock | 16 | 446 | 4,747 | 13 | 7,946 |
| EchoKV INT4 | 16 | 427 | **954** | 33 | 9,454 |
| live, 4-bit | 16 | 439 | **951** | 33 | 9,198 |
| stock | 32 | 447 | 12,867 | 13 | 16,077 |
| EchoKV INT4 | 32 | 442 | **2,689** | 51 | 15,982 |
| live, 4-bit | 32 | 443 | **2,688** | 51 | 15,797 |

- **Throughput matches stock** (0.96–0.99×) **with 4.8–5× lower time to
  first token.**
- **Time per output token is 2.5–4× stock's.** EchoKV admits more
  requests at once, so each decodes alongside more others, and its decode
  kernel is slow. (Corrected 2026-12-26: per decode call it takes 2.2–2.5×
  flash-attention's time, measured on an H100. The 2× in the profile compares it with stock's
  prefill and decode together.)
- **EchoKV used more memory than stock in these runs:** its residual buffer,
  about 2 GiB at vLLM's default of 1,024 sequences, sits outside the 8 GiB.
  The benchmark drivers now count it.

## GPU: one Modal H100, fast shrinking (2026-12-27, commit `3d640d9`)

Raw files: `results/echokv_gpu/20261227_025106/`. When the cache fills, old blocks are now requantized
for all layers in one launch, INT8 to INT4 first.

Milliseconds for one step that shrinks blocks in each of 32 layers (Llama-3.1-8B shapes), until the GPU is done:

| blocks per layer | old (to INT2, 32 x one layer's time) | new, INT8 to INT4 | new, INT4 to INT2 |
|---:|---:|---:|---:|
| 1 | 78 | **0.8** | 0.8 |
| 8 | 78 | **1.3** | 1.3 |
| 64 | 81 | **5.2** | 5.1 |

Whole system, 256 x (1K in, 1K out), 8 GiB KV. Every block is written at INT8 under a 6-bit budget,
so blocks shrink all the time. Old and new code ran in the same session, one run each:

| | output tok/s | blocks shrunk to INT4 / INT2, all layers |
|---|---:|---:|
| old code | 3,422 | 0 / 155,648 |
| new code | **4,910** (1.43x the old) | 184,608 / 0 |

- Earlier session, same GPU type, workload and memory: stock 3,530, INT4 5,356, live 6-bit (all INT4) 5,136.
  Against those, writing at INT8 and shrinking later is 1.39x stock and 8% behind plain INT4. Half of
  that gap is the 6-bit budget, which holds fewer tokens than INT4's 4-bit budget.
- Blocks held 6.0 bits on average at the end and none dropped to INT2.
- Shrinking INT8 to INT4 adds no error over writing INT4 directly (1.000x the squared error on
  synthetic data). Model quality in this mode has not been measured.
- All GPU tests pass. A first run (`20261227_024030/`) stopped at 23 failing tests: the PyTorch
  reference, not the kernels, rounded some scales differently on CUDA. Fixed in `quant._scale16`.

## GPU: one Modal H100, mixed-precision caches (2026-12-27, commit `dbfd203`)

Decode kernel on caches that take plain INT4's memory, so each INT8 block is paid for by two INT2
blocks. Llama-3.1-8B shapes, random data, µs per layer and step (× plain INT4 with the same kernel).
Raw files: `results/echokv_gpu/20261227_015056/`; script: `evaluation/serving/echokv_mixed_bench.py`.

| blocks at INT8 / INT4 / INT2 | order in a sequence | 64 × 1K | 16 × 8K | 32 × 8K | 4 × 32K |
|---|---|---:|---:|---:|---:|
| *flash-attention, bf16* | | *104* | *183* | *354* | *185* |
| all INT4 | | 97 | 179 | 338 | 159 |
| 1/8, 5/8, 2/8 | scattered | 111 (1.14×) | 219 (1.22×) | 431 (1.28×) | 207 (1.30×) |
| 1/8, 5/8, 2/8 | one run per tier | 98 (1.01×) | 178 (0.99×) | 342 (1.01×) | 175 (1.10×) |
| 1/3, 0, 2/3 | scattered | 100 (1.04×) | 190 (1.06×) | 376 (1.11×) | 178 (1.12×) |
| 1/3, 0, 2/3 | one run per tier | 97 (1.00×) | 180 (1.01×) | 348 (1.03×) | 169 (1.06×) |

- **Scattered tiers cost 4–30%; tiers in long runs cost 0–10%.** The kernel that reads tiers at run
  time is as fast on plain INT4 as the one compiled for INT4 only.
- The launch config tuned on INT4 is also the best one for every mix.
- **Shrinking blocks is slow:** `_demote_lru` takes 2.4 ms per layer for 1 or 8 blocks and 2.5 ms for
  64. Over 32 layers that is about 80 ms in one step, against 12 ms per token for stock at 8K with 16
  users. Any method that shrinks blocks often needs it batched across layers first.
  (Done since: see the section above.)

## GPU: one Modal H100, `fast-decode` against stock, INT4 and live (2026-12-27, commit `5bacff1`)

Llama-3.1-8B, 8 GiB KV per config, EchoKV's residual buffer included. One run per config. "Live" is
the controller at its default tau (0.01) with a 6-bit budget. Raw files, GPU traces included:
`results/echokv_gpu/20261226_234034/`.

**Throughput,** 256 × (1,024 in, 1,024 out):

| config | KV tokens | out tok/s | speed |
|---|---:|---:|---:|
| stock vLLM (bf16) | 65,536 | 3,530 | 1.00× |
| EchoKV INT4 | 195,072 (2.98×) | 5,356 | **1.52×** |
| live, 6-bit budget | 139,456 (2.13×) | 5,136 | 1.45×, every layer at INT4 |

**Serving latency,** 8,192-token prompts, 256 out, 16 users, medians in ms:

| config | out tok/s | TTFT | TPOT | E2E | E2E p99 |
|---|---:|---:|---:|---:|---:|
| stock | 463 | 4,794 | **12** | 7,877 | 11,262 |
| EchoKV INT4 | 614 (**1.33×**) | **1,316** | 21 | **6,638** | 9,178 |
| live, 6-bit budget | 615 (**1.33×**) | **1,306** | 21 | **6,616** | 9,121 |

Round 7, in its own session: 0.96× throughput, TPOT 33 ms and E2E 9,454 ms for INT4.

**Profile,** 64 × (1K in, 128 out): wall 3.6 s stock, 2.9 s INT4, 2.9 s live. The decode kernel takes
436 ms, down from 1,077 ms in round 7; stock's flash-attention (prefill and decode) takes 526 ms.

**Quality,** WikiText-103, ΔNLL against stock (live at interval 8, 6-bit budget):

| config | 2K context | 8K context | bits | layers |
|---|---:|---:|---:|---|
| stock NLL | 1.8860 | 1.8352 | | |
| INT8 | −0.0006 | +0.0001 | 8.0 | |
| INT4 | +0.0050 | +0.0049 | 4.0 | |
| live τ=0.003 | +0.0002 | +0.0003 | 7.6 | 29 at INT8, 3 at INT4 |
| live τ=0.01 | +0.0050 | +0.0049 | 4.0 | all INT4 |

- The controller reacts, but only to nearly all INT8 or all INT4 here, so it does not yet beat either
  fixed setting. Taus between 0.003 and 0.005 are untested.
- Live τ=0.003 chose the same layers at both contexts.
- 7.6 bits do not fit a 6-bit budget once the cache is full: old blocks then drop to INT2. This test
  did not record whether that happened, so do not read it as quality under load.

## GPU: one Modal H100, `fast-decode` first look (2026-12-26)

Llama-3.1-8B, 8 GiB KV per config, EchoKV's residual buffer included. One run per config, so small
differences (such as live against INT4) mean nothing. Raw files: `results/echokv_gpu/20261226_231633/`.
All GPU unit tests (103 passed, 3 skipped) and end-to-end tests (3 passed) pass.

**Decode kernel,** µs per layer and step (× flash-attention on bf16):

| sequences × tokens | flash bf16 | INT4 main | INT4 new | INT8 main | INT8 new |
|---|---:|---:|---:|---:|---:|
| 64 × 1K | 107 | 238 (2.23×) | **98 (0.92×)** | 241 (2.25×) | 109 (1.01×) |
| 16 × 8K | 185 | 455 (2.45×) | **180 (0.97×)** | 468 (2.52×) | 198 (1.07×) |
| 32 × 8K | 370 | 891 (2.41×) | **346 (0.94×)** | 939 (2.54×) | 384 (1.04×) |
| 4 × 32K | 189 | 465 (2.47×) | **168 (0.89×)** | 472 (2.50×) | 181 (0.96×) |

**Throughput,** 256 × (1,024 in, 256 out):

| config | KV tokens | out tok/s | speed |
|---|---:|---:|---:|
| stock vLLM (bf16) | 65,536 | 3,540 | 1.00× |
| EchoKV INT4 | 195,072 (2.98×) | 4,576 | **1.29×** (round 7: 0.90×) |
| live, 4-bit budget | 195,072 (2.98×) | 4,605 | 1.30×, every layer at INT4 |

## GPU: Modal H100 / H200, round 6 (commit `b95f4b8`)

Run with `scripts/echokv_bench_h100.sh`. **The 8B numbers below are from
an H200** (141 GB, ~1.4× an H100's memory bandwidth): the run asked for
H100s and Modal filled it with H200s (`gpus.txt`). The 70B numbers and
the 8B smoke-run profile are from H100 80GB. Raw files:
- `results/echokv_gpu/20261101_183932/h100_Llama-3.1-8B-Instruct/` (8B, one H200, despite the folder name)
- `results/echokv_gpu/20261101_213936/h100_Llama-3.3-70B-Instruct/` (70B, 4× H100, TP=4)
- `results/echokv_gpu/20261101_180614/h100_Llama-3.1-8B-Instruct/` (8B smoke run, one H100)

All 85 unit tests and the end-to-end test pass on sm_90.

### Quality

WikiText-103, 32 passages × 2,048 tokens. ΔNLL is against stock vLLM.

| config | 8B ΔNLL | 70B ΔNLL |
|---|---:|---:|
| stock NLL | 1.8860 | 1.2312 |
| INT8 | −0.0006 | −0.0003 |
| INT4 | +0.0050 | +0.0057 |
| live τ=0.005 | +0.0051 (one layer INT8) | +0.0044 |
| live τ=0.01 | +0.0050 | +0.0068 (one layer INT2) |

### Throughput

8 GiB of KV per GPU. EchoKV holds 3.19× the tokens (8B) or 3.16× (70B).
Speed is relative to stock.

| workload | stock tok/s | INT8 | INT4 | live (4-bit budget) |
|---|---:|---:|---:|---:|
| 8B, 256 × (1K in, 256 out) | 4,025 | 0.57× | 0.61× | — |
| 8B, 16 × (32K in, 256 out) | 93.3 | 0.72× | 1.05× | 0.93× |
| 70B, 64 × (8K in, 256 out) | 253.9 | — | 0.93× | — |
| 70B, 16 × (32K in, 256 out) | 57.1 | 0.71× | 0.98× | 0.98× |

### Serving latency

8K-token prompts, 256 output tokens. TTFT is time to first token, TPOT is
time per output token, E2E is end-to-end request time; all are medians.

| model, config | users | out tok/s | TTFT | TPOT | E2E |
|---|---:|---:|---:|---:|---:|
| 8B stock | 16 / 32 / 64 | 522 / 522 / 532 | 4.2 / 11.2 / 27.2 s | 10 / 10 / 10 ms | 6.9 / 13.9 / 29.8 s |
| 8B INT4 | 16 / 32 / 64 | 359 / 447 / 441 | 2.0 / 2.7 / 18.3 s | 32 / 51 / 51 ms | 11.3 / 15.6 / 31.3 s |
| 8B live | 16 / 32 / 64 | 382 / 390 / 387 | 1.2 / 2.7 / 20.4 s | 37 / 58 / 59 ms | 10.6 / 17.6 / 35.3 s |
| 70B stock | 16 / 32 | 252 / 252 | 4.1 / 18.1 s | 39 / 39 ms | 14.0 / 27.8 s |
| 70B INT4 | 16 / 32 | 147 / 223 | 3.1 / 3.1 s | 86 / 129 ms | 27.3 / 35.9 s |
| 70B live | 16 / 32 | 168 / 229 | 3.0 / 2.4 s | 82 / 128 ms | 23.9 / 35.0 s |

### Why it's slower: the CPU, not the GPU

The 8B profile (64 × (1K in, 128 out)) settles it:

| config | H200 wall | H200 GPU busy | H100 wall | H100 GPU busy |
|---|---:|---:|---:|---:|
| stock | 3.3 s | 3.1 s | 3.7 s | 3.6 s |
| EchoKV INT4 | 9.5 s | 3.3 s | 8.1 s | 3.5 s |

- **EchoKV's GPU work is within 10% of stock, but its GPU idles about two
  thirds of the time.**
- **Where the CPU time goes:** each layer spends about 0.94 ms of Python
  per step on writes and 0.62 ms on decode (H200 profile: 3,988 ms over
  4,224 write calls, 2,589 ms over 4,192 decode calls). Each Triton
  launch alone costs about 0.1 ms of Python.
- **Per step that adds up:** about 50 ms of Python against about 10 ms for
  stock's whole step. Stock replays decode as one CUDA graph; EchoKV's
  attention ran eagerly, layer by layer.
- **70B looks better,** probably because each step has more GPU work
  per Python launch to hide behind (70B was not profiled).
- **The Spark hid all of this:** its GPU is slow enough that the Python
  overlapped.
- **The next limit, once the CPU is fixed:** the decode kernel's GPU time
  is 2.5× flash-attention's (1.06 s against 0.43 s in this profile).

## Choosing the K quantization scheme

Simulated in HF transformers on post-RoPE K/V, WikiText-103. ΔNLL against
full precision; K uses the listed scheme, V is per-token.

| scheme | Qwen2.5-0.5B INT4 | INT2 | Llama-3.2-1B INT4 | INT2 |
|---|---:|---:|---:|---:|
| per-token K (paper's scheme) | +1.67 | +5.50 | +0.041 | +3.78 |
| center + Hadamard | +0.28 | +3.49 | +0.044 | +2.30 |
| **per-channel K (chosen)** | **+0.011** | **+0.71** | **+0.018** | **+0.69** |

This study also turned up a bug in the repo's reference quantizer
(`evaluation/motivation/kivi.py`). Its clamped integer zero-point can't
represent groups that don't span zero: values in [10, 11] come back about
10 off at any bit width. The paper's emulation numbers used it, so treat
them with care.

## CPU: macOS, fp32, vLLM 0.32.0 (small models)

Quality vs memory, warm controller, WikiText prompt NLL:

| config | Llama-3.2-1B ΔNLL | bits | Qwen2.5-0.5B ΔNLL | bits |
|---|---:|---:|---:|---:|
| INT8 | +0.0001 | 8.0 | +0.0001 | 8.0 |
| INT4 | +0.0209 | 4.0 | +0.0116 | 4.0 |
| INT2 | +0.746 | 2.0 | +0.749 | 2.0 |
| live τ=0.01 | +0.0209 | 4.0 | +0.0030 | 6.67 |

Correctness checks:
- **Attention path:** matches stock vLLM to 1e-5.
- **Store vs oracle:** bit-identical.
- **TP=2:** both ranks reach identical tier decisions.
- **Repeated prompts:** identical greedy outputs, like stock vLLM.
- **Stress test:** no errors with a 19-block cache serving 48 requests.

## Known limitations

- **Preempted requests can produce different outputs.** A request vLLM
  preempts and recomputes can give a different (equally valid) greedy
  output.
- **The memory budget is per layer.** Layers can't borrow chunks from each
  other.
- **Unsupported attention variants:** sliding window, ALiBi, soft-cap,
  sinks and MLA.

## Reproduce

```bash
bash scripts/echokv_gpu_validate.sh                                   # tests + quality + throughput
MODEL=unsloth/Llama-3.1-8B-Instruct bash scripts/echokv_gpu_validate.sh  # ungated Llama mirror
bash scripts/echokv_bench_h100.sh                                      # 4x H100: 8B, then 70B TP=4
bash scripts/echokv_bench_graphs.sh                                    # round 7: CUDA graphs, ~35 min
bash scripts/echokv_lambda_h100.sh                                     # branch fast-decode vs stock and main, 1x H100, ~80 min
```

## Next

**Round 6 (branch `round6`) has run on 4× H100; results are above.** Its
changes:
- **Decode split-merge in Triton:** a merge kernel replaces ~13 small
  PyTorch kernels per layer per step.
- **INT4 is the default:** `ECHOKV_MEM_BITS=4`, with INT4 as the starting
  tier.

**Round 7 (branch `round7`): decode steps run as full CUDA graphs.**
Validated on the Spark and one H100 (results above). The canary's measurements and
tier decisions are unchanged: a CPU run is identical to round 6.
- **The builder does all host-side work, once per step, for all layers:**
  - write planning
  - block opens at each layer's tier, written as page headers
  - evictions
  - K_ref ring positions
  - one host-to-device upload of the step's metadata
  - the canary, batched over layers, with one all-reduce under TP
- **Each layer only launches kernels:**
  - KV update: K-finalize, plus one fused token kernel (V quantize,
    residual K, sealed K and K_ref).
  - Decode: split attention and merge.
  - A query-row copy for the canary.
- **The builder now reports `UNIFORM_SINGLE_TOKEN_DECODE`,** so vLLM
  replays decode-only steps as one graph. The metadata lives at fixed
  addresses, kernels mask padding with device-side counts, and decode uses
  a fixed split grid, with each sequence's split size taken from its own
  length (still batch-invariant).

**Decode kernel (branch `decode-speed`).** On the H100 it took 2× flash-attention's
GPU time while reading 3.5× fewer bytes, so it is limited by latency and
instruction count, not memory bandwidth. Changes, not yet measured on a GPU
(the CPU and Triton-interpreter suites pass, on Triton 3.5.1):
- **Code compiled per tier:** the kernel branches on each block's tier once
  and reads each token's packed codes as one vector, unpacked in registers,
  instead of one byte load per channel.
- **The next block's metadata is fetched early:** its tier, residual slot and
  chunk ids load while the current block is processed, not before it.
- **Finer splits:** at least 4 blocks per split, down from 16, so a 1K-token
  sequence spreads over 5 programs instead of 2.
- **Softmax scale folded into the query** once per program.

1. **Measure it on one H100:** `STEPS="unit decode profile short latency cap7"`
   with `scripts/echokv_bench_graphs.sh`. `decode` times the kernel alone
   against flash-attention, `profile` compares with round 7's 1.08 s, and
   `cap7` separates kernel speed from concurrency in time per output token.
2. **Rerun 70B (TP=4)** with `scripts/echokv_bench_h100.sh`.
3. **Try long-context workloads** (e.g. RULER), where per-layer adaptation
   has more room to help.
