# Next runs on Modal (written 2026-12-27)

Where we are: [RESULTS.md](../RESULTS.md), first section. In short, at 3.5 bits with live scores: 11% more tokens in the same memory
than INT4, 1.4-2.0x less drift from the full-precision model, speed equal to INT4 or better. Two 8B models, one run per number.

These runs answer what a user of the product would ask next. Prices are estimates at about $4.30 per H100 hour; `--hours` is a hard
limit on the time, and so on the bill. All of it is about $10, at most $15.

## Setup, once

```
git clone https://github.com/zimo0110/echokv && cd echokv      # or: git checkout main && git pull
python3 -m venv ~/modal-env && source ~/modal-env/bin/activate
pip install modal numpy torch
modal token new                                                 # your own account
```

The command returns once the run has started, and the run goes on if the laptop sleeps (keep it awake while the weights download). When
the run shows as finished on modal.com, fetch it with the `modal volume get` command printed at the start. Leave half a minute between two
starts: the folder is named after the time.

**Runs 1-3 are done** (2026-12-27, about $10): RESULTS.md, "Four models". The full GSM8K step takes about 27 minutes with four configs, more than
the 25-minute step limit, so they ran with `STEP_LIMIT=40m;` (Llama) or `45m` (Qwen3) in `--settings` and `--hours 1.0`.

## Next (nothing approved, nothing planned in detail)

By the marks set before the last runs, the next thing to try is **the live quality check on its own, for any vLLM cache**: it runs on stock vLLM, and has never been run on FP8 or vLLM's INT4. First step, on a laptop or for about $1: does it read FP8's drift right
(6.8-9.4 on Qwen3-8B, KL x 1000)? Before building more, ask a few people who run vLLM whether they would use it.

If the cache is to go on instead: the decode kernel has to get faster than flash-attention on FP8, first measured alone (`echokv_decode_bench.py` has no FP8 column).

Also open: a 30B+ model, a newer vLLM (0.36 is out, we support 0.32).

**For auto, only if some work turns up that needs more than 4 bits:** use how far a check is from the limit, not only pass or fail: drift falls about 3x per bit, so a check says how many bits that request needed. Simulated with the H100's drift per request, the same number of checks: all three phases within 15% in 65% of runs against 48%, with an invented phase that needs 1.2 bits more 90% against 42%; on the older 8K data slightly worse (88% against 98%), so it needs a margin. Also: check more right after a failure; one setting per kind of request.

## Done: is EchoKV worth using, and is there work that needs more than 4 bits? (2026-12-30, $4.33)

**1: no** (16% slower than FP8 with 40 GiB, 4% faster with 8). **2: no** (+0.1 +- 1.3 points without thinking, no loss with, drift on reasoning 0.7-1.0x articles). FP8 lost 1.8 points, p = 0.036: under the mark, so a hint. RESULTS.md, first results section;
raw files `20261230_194409/` and `20261230_200321/`. The plan as it was:

Two questions decide what the product is. Both compare stock vLLM, vLLM's FP8 (one flag) and EchoKV INT4. Auto is not in these runs: it only makes sense if question 2 is a yes.
Expected about **$4.40** for both. The time limits cap the bill at about **$6.20** (at $4.30 an hour).

**Run A, the extra room (Llama-3.1-8B, about 21 minutes, $1.50; at most $2.40).** 8K prompts, 1K answers: 64 of them with an 8 GiB cache, and 192 with 40 GiB, which is what a server on this GPU would really use.

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup out8k out8k_big" --hours 0.55 --settings "CONFIGS=stock vllm-fp8 echokv-int4"
```

**Run B, hard work (Qwen3-8B, about 40 minutes, $2.90; at most $3.90).** `evaluation/serving/echokv_hard.py`: 921 math and code questions without thinking, 260 of the hardest with thinking (up to 8K tokens each), and
drift on the same 72 texts: stock's own reasoning about math, about code, and articles. Qwen3-8B because it reasons at length and INT4 drifts most on it of our four models.

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup hard" --hours 0.9 --settings "MODEL=Qwen/Qwen3-8B; STEP_LIMIT=50m"
```

Marks, set before the runs:

| question | yes | no | otherwise |
|---|---|---|---|
| **1. Does 3x the room beat FP8's 2x?** | EchoKV INT4 at least 10% more tok/s than FP8 with the 40 GiB cache | less than 10% with both caches | only with 8 GiB: worth it on small caches only |
| **2. Does hard work need more than 4 bits?** | EchoKV INT4 loses at least 3 points against stock, p < 0.025, without or with thinking | without thinking, the 90% interval rules out a loss of 3 points; with thinking no significant loss; drift on reasoning at most 1.5x that on articles | undecided: more questions, or a harder set |

- **Also decided by run B:** if FP8 loses answers and EchoKV INT4 does not, that is a reason to use EchoKV even without more speed.
- **What it can see:** without thinking a loss of about 3 points, with thinking only about 8. That is why drift is measured too.
- **What follows.** 1 and 2 yes: build auto further (below), then auto against fixed 4 bits and FP8 on work that switches. Only 1: EchoKV INT4, with the live check as an alarm. 1 no: the live check for any vLLM cache as the product, unless
  FP8 loses answers.
- Not covered: 30B+ models, real users' traffic, prompts shared between requests, FP8 with calibrated scales.
- The benchmark ran in real vLLM on the laptop (0.5B model, a few questions), not on a GPU. Its grading accepts all 921 of the data sets' own solutions.

## Done: does auto beat fixed settings, and are its answers still right? (2026-12-29, $4.59 with the FP8 run)

`20261229_013111/` and `20261229_022144/`; results in RESULTS.md, first results section. Command: `--steps "setup auto tasks" --hours 0.98`, `AUTO=stock echokv-int4 echokv-auto echokv-auto-low echokv-4bit-live-auto; AUTO_ARGS=--requests 800; TASKS=echokv-auto vllm-int4; TASK_ARGS=--gsm8k 1319 --retrieval 48 --passages 0`.
The marks, set before the run:

- **Keeps its promise** (at most 15% over the limit in the second half of every phase): `auto-low` yes, `auto` **no** (15.3%, 9.8%, 22.0%).
- **Worth it for speed** (at least the speed of the fixed setting that keeps the same limit): **undecided**, neither INT4 nor 4 bits live keeps either limit. Auto is as fast as 4 bits live and 4% slower than INT4.
- **Right answers** (no significant GSM8K loss against stock, 96 of 96 facts): yes. vLLM's INT4 fails both.

## Decisions

Nothing has to run before the next decision: whether INT4 + CPU memory becomes the default in the code (RESULTS.md, "Against INT4 with the same CPU memory").

**If live 3.5 bits is to keep as many documents as INT4:** replace the ring in `spare.py` by slots that are freed one by one, with a document's copies thrown away together. That uses all of the CPU memory (a quarter of the ring is
always being rewritten) and leaves no half documents. Measure with the `drop` step.

Still unmeasured: `tasks` with `--check` (the live check against KL to stock on an 8B model) and speed after `control.set_bits`.

## Done: against INT4 with the same CPU memory (2026-12-28, four runs, about $3.90)

The rerun with INT4 copies, `20261228_200024/`, missed its target: 60% of the tokens kept with 12 GiB (wanted 80%, INT4 88%). Drift stayed below INT4's (0.23 against 0.47). The first three:
`20261228_172223/`, `20261228_183105/` (tests), `20261228_184018/` (benchmarks). Two runs stopped at a test that asked for more exactness than rounding allows.

## Done: check the lost-fact fix

**Every target met** (2026-12-28, $2.80): RESULTS.md, "The lost-fact fix on an H100".

Single facts were lost because a prompt's blocks were written at INT2 before the live score arrived. They now wait at INT4 or better
(`ChunkPool.hold`). It was tested on a laptop with the real weights and the real pool code (RESULTS.md) before this run.

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup check out8k tasks" --hours 0.6 \
  --settings "MODEL=unsloth/mistral-7b-instruct-v0.3; CONFIGS=echokv-int4 echokv-3.5bit-live-auto; TASKS=stock echokv-int4 echokv-3.5bit-live-auto echokv-3bit-live-auto; TASK_ARGS=--gsm8k 0 --retrieval 48 --passages 32"
```

About 30 seconds after the first has started:

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup tasks" --hours 0.4 \
  --settings "MODEL=Qwen/Qwen3-8B; TASKS=stock echokv-int4 echokv-3.5bit-live-auto echokv-3bit-live-auto; TASK_ARGS=--gsm8k 0 --retrieval 48 --passages 32"
```

- **Good:** Mistral right on lookup 41 again (KL x 1000 below 1; it was 42.7), lookup drift no worse than INT4's, text drift no worse than
  before (1.13), 8K / 1K speed within 3% of INT4's (it was 1.71x stock, INT4 1.74x). Qwen3 at 3 bits right on needle 12 (it was 213).
- **Bad:** GPU tests fail, or text drift goes above INT4's (1.41).
- 3 bits is there to see whether the lost facts come back. On text it is expected to stay worse than INT4, so not a setting to recommend.

## 1. Llama-3.1-8B: GPU tests, speed per user, math, 3 bits (~40 min, ~$2.70)

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup check latency tasks" --hours 0.9 \
  --settings "CONFIGS=stock echokv-int4 echokv-3.5bit-live; USERS=16 32; TASKS=stock echokv-int4 echokv-3.5bit-live echokv-3bit-live; TASK_ARGS=--gsm8k 1319 --retrieval 48 --passages 32"
```

- **GPU tests:** the full test suite has not run on a GPU since the last change to live scores (`pool.FLOOR`). The run stops here if one fails.
- **Speed per user** (`serve_8k`): time to first token and time per token with 16 and 32 users. Never measured with live scores.
- **Math:** all 1,319 GSM8K questions instead of 512. Is any loss against stock visible in answers?
- **3 bits:** not run on a GPU with the floor yet. It would mean about 25% more room than INT4 instead of 11%.

## 2. Qwen3-8B: the same (~35 min, ~$2.50)

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup latency tasks" --hours 0.8 \
  --settings "MODEL=Qwen/Qwen3-8B; CONFIGS=stock echokv-int4 echokv-3.5bit-live-auto; USERS=16 32; TASKS=stock echokv-int4 echokv-3.5bit-live-auto echokv-3bit-live-auto; TASK_ARGS=--gsm8k 1319 --retrieval 48 --passages 32"
```

## 3. Two new models: does it just work? (~$2.50 each)

Calibrate (a few minutes). `--detach` returns at once; wait until the run shows as finished on modal.com, then fetch.

```
modal run --detach scripts/modal_quality_contract.py --name mistral7b --model unsloth/mistral-7b-instruct-v0.3 --download --hours 0.15 --args=--table
modal run --detach scripts/modal_quality_contract.py --name qwen25_7b --model Qwen/Qwen2.5-7B-Instruct --download --hours 0.15 --args=--table

modal run scripts/modal_quality_contract.py --name mistral7b --fetch      # "not found" for ..._budget_long.json is normal
modal run scripts/modal_quality_contract.py --name qwen25_7b --fetch
R=evaluation/quality_contract/results; T=echokv_vllm/score_tables
python -m evaluation.quality_contract.budget --out $R/mistral7b --table $T/mistral-7b-instruct-v0.3.npz
python -m evaluation.quality_contract.budget --out $R/qwen25_7b --table $T/qwen2.5-7b-instruct.npz
```

The last two print the budget to use. If it is not 3.5, say so in the results: that is a finding too. Then, for each model (~28 min):

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup out1k out8k tasks" --hours 0.7 \
  --settings "MODEL=unsloth/mistral-7b-instruct-v0.3; CONFIGS=stock echokv-int4 echokv-3.5bit-live-auto; TASKS=stock echokv-int4 echokv-3.5bit-live-auto; TASK_ARGS=--gsm8k 0 --retrieval 48 --passages 32"

modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup out1k out8k tasks" --hours 0.7 \
  --settings "MODEL=Qwen/Qwen2.5-7B-Instruct; CONFIGS=stock echokv-int4 echokv-3.5bit-live-auto; TASKS=stock echokv-int4 echokv-3.5bit-live-auto; TASK_ARGS=--gsm8k 0 --retrieval 48 --passages 32"
```

Neither model has run in the plugin before. Their prompts and calibration texts were checked on a laptop, the models themselves not.

## 4. With what is left

- Run 1 and 2 again if a result is close: one run per number is our weakest point.
- Qwen3-8B with 32K prompts, as done for Llama (~20 min):

```
modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup out32k tasks" --hours 0.5 \
  --settings "MODEL=Qwen/Qwen3-8B; KV_GIB=16; CONFIGS=stock echokv-int4 echokv-3.5bit-live-auto; TASKS=stock echokv-int4 echokv-3.5bit-live-auto; TASK_ARGS=--gsm8k 0 --retrieval 16 --passages 8 --context 32768 --fillers 16 --lead-fillers 10"
```

**Not yet: 14B and larger.** Calibration loads the model in 32-bit floats on one GPU: 8B peaks at 45 GB of the H100's 80, so 14B would not
fit, and 70B even less. It needs a 16-bit and multi-GPU version first. (70B also takes 4 H100s, about $17 per hour.)

## What to look at

| question | where | good | bad |
|---|---|---|---|
| Is the code right on a GPU? | `unit*.txt`, `e2e_*.txt` | all pass | any failure: stop, send the file |
| Does a user wait longer? | `serve_8k` in `SUMMARY.md` | first token and time per token no worse than INT4's | clearly worse than INT4 |
| Same answers? | GSM8K and retrieval in `tasks.txt` | within 1-2 points of stock, no lost facts | below INT4 |
| Closer to the original than INT4? | "drift" in `tasks.txt` | below INT4's | above it |
| Is 3 bits safe? | the `3bit` rows | drift below INT4's, no lost facts | anything else: stay at 3.5 |

## Sending results back

```
git checkout -b runs-<date>
git add results/echokv_gpu evaluation/quality_contract/results echokv_vllm/score_tables
git commit -m "H100 runs: <what>" && git push -u origin runs-<date>
```

Add a line per run to `results/echokv_gpu/MODAL_RUNS.md`. Negative results count as much as good ones.

## To do without a GPU

- One switch that picks the table and budget, and falls back to INT4 for a model without a table (today `ECHOKV_SCORES=auto` stops with an error).
- Calibration in 16 bits and on several GPUs, for models above 8B.
