# Modal GPU runs

`scripts/echokv_bench_h100.sh` (round 6) and `scripts/echokv_bench_graphs.sh`
(round 7) run on Modal (driver 610.57) via `scripts/modal_bench_h100.py`. Each folder holds the per-step logs (`*.txt`)
and results (`*.json`); `gpus.txt` records the hardware actually used.

**The 8B full run was on H200s, not H100s.** These runs requested `gpu="H100"`,
which Modal may silently fill with H200 (141 GB HBM3e, ~1.4x the memory
bandwidth). The wrapper now requests `H100!`, which pins H100.

| Folder | GPUs (from gpus.txt) | Steps | Outcome |
|---|---|---|---|
| `20261101_180614/` | 1x H100 80GB HBM3 | setup unit e2e profile8b (smoke) | all passed |
| `20261101_183932/` | **4x H200** (8B on GPU 0) | all | 8B steps passed; 70B failed at startup (NCCL "unhandled cuda error" on rank 3 only, then the container was killed), see `h100_Llama-3.3-70B-Instruct/quality70b.json.*.log` |
| `20261101_213936/` | 4x H100 80GB HBM3, TP=4 | setup + all 70B steps | all passed |
| `20261103_143942/` | 1x H100 (requested as `H100!`; this script did not yet write gpus.txt) | round 7 graphs script: unit profile short latency | all passed |
| `20261226_231633/` | 1x H100 80GB HBM3 (driver 620.70) | `fast-decode`, `echokv_lambda_h100.sh`: setup check kernel short | all passed; code = commit `3ec2cb1` (not yet committed then, so `code.txt` is empty); cost $0.86; `console.log` is the whole session |
| `20261226_234034/` | 1x H100 80GB HBM3 (driver 620.70) | `fast-decode`, `echokv_lambda_h100.sh`: setup profile out1k latency quality; stock, INT4, live 6-bit | all passed; commit `5bacff1`; cost $1.83; traces in `profile_traces/` |
| `20261227_015056/` | 1x H100 80GB HBM3 (driver 620.70) | `echokv_lambda_h100.sh`: setup mixed (mixed-precision decode, shrinking) | passed; commit `dbfd203`; cost $0.16 |
| `20261227_024030/` | 1x H100 80GB HBM3 (driver 620.70) | `echokv_lambda_h100.sh`: setup check (shrink and pressure never started) | **23 unit tests failed**, 5 of 5 e2e passed: the PyTorch reference rounds scales differently on CUDA, the kernels were right; commit `d8c7cef`; cost $0.28 |
| `20261227_025106/` | 1x H100 80GB HBM3 (driver 620.70) | `echokv_lambda_h100.sh`: setup check shrink pressure (fast shrinking, new and old code) | all passed; commit `3d640d9`, old code = `829ab51`; cost $0.68 |
| `20261227_131158/`, `132402/`, `133353/`, `134125/` | 1x H100 80GB HBM3 (driver 620.70) | setup check (benchmarks never started) | per-block tiers, first GPU tests: unit tests passed, 2 / 2 / 3 / 1 of 8 real-vLLM tests failed; two real faults (stale price, finished requests' blocks kept), the rest test assumptions; about $0.30 each |
| `20261227_134647/` | 1x H100 80GB HBM3 (driver 620.70) | setup check mixed out1k latency; stock, INT4, 4, 3.5, 3 bits | tests passed; `mixed` crashed (bug in the benchmark script); commit `91cb4c5`, **before the prefill fix** |
| `20261227_134719/` | 1x H100 80GB HBM3 (driver 620.70) | setup tasks (quality with a full cache) | 3 bits lost 7 of 64 retrievals: led to the prefill fix. Its drift is from prompt logprobs, not comparable with later runs |
| `20261227_142849/` | 1x H100 80GB HBM3 (driver 620.70) | setup check mixed out1k latency, commit `68e246e` | speed with the fixed score table; all passed |
| `20261227_142922/` | 1x H100 80GB HBM3 (driver 620.70) | setup tasks, commit `68e246e` | quality with the fixed score table |
| `20261227_144901/` | 1x H100 80GB HBM3 (driver 620.70) | setup out8k latency (32 users); stock, INT4, 3.5, 3 bits | all passed; no clear gain over INT4 at 8K |
| `20261227_162715/` | 1x H100 80GB HBM3 | setup check tasks; live scores (first version, generated tokens measured too) against the table, commit `77c2d39` | all passed; live 3 bits 95/96 retrievals |
| `20261227_165257/` | 1x H100 80GB HBM3 | setup out1k out8k, same code | all passed; live scores cost 4% of the table's speed |
| `20261227_170545/` | 1x H100 80GB HBM3 | setup out1k; where that 4% goes. `echokv-3.5bit-diag` = everything measured, but tiers chosen by the table (a local edit, not committed) | measuring generated tokens: ~3%; scattered tiers: ~1% |
| `20261227_170557/` | 1x H100 80GB HBM3 | setup tasks; prompts only against all queries | same quality, so prompts only became the default |
| `20261227_172318/` | 1x H100 80GB HBM3 | setup check tasks, commit `e2d2b01` | quality before per-request scaling (GSM8K and INT4 still current); 197 unit and 10 real-vLLM tests passed |
| `20261227_172324/` | 1x H100 80GB HBM3 | setup out1k out8k, commit `e2d2b01` | speed before per-request scaling; stock, INT4 and table still current |
| `20261227_180627/` | 1x H100 80GB HBM3 | Qwen3-8B: setup tasks out1k out8k; table and live scores, commit `2d3f7a4` | all ran; live scores worse than the table: led to per-request scaling |
| `20261227_185012/` | 1x H100 80GB HBM3 | Qwen3-8B: setup tasks, commit `4784ffc` + an uncommitted change to the calibration script | per-request scaling; superseded |
| `20261227_190411/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup tasks, commit `efda97e` | per-request scaling; superseded |
| `20261227_195946/` | 2x 1x H100 80GB HBM3, a folder per model | setup out1k out8k tasks at 3.5 bits; tables calibrated with 8 queries, leaning on the table (`*_q8_budget_calibration.npz`, since reverted) | Llama: all ran. Qwen: time limit during the table; stock and live saved, KL computed afterwards |
| `20261227_212712/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup out1k out8k tasks, commit `5539ec4` (floor) | all passed; **current Llama numbers** |
| `20261227_212705/` | 1x H100 80GB HBM3 | Qwen3-8B: the same, and the table's quality | all passed; **current Qwen numbers** |
| `20261227_214134/` | 1x H100 80GB HBM3 | Llama-3.1-8B, 32K prompts, 16 GiB of KV: setup out32k tasks, commit `6f28a2f` | all passed; first 32K run of the plugin on an H100 |
| `20261227_230655/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup check latency tasks (GSM8K 1,319; 3.5 and 3 bits live), commit `d0f8e64` = `a6527b9` + launcher fix | all passed, 199 unit and 10 real-vLLM tests; 3 bits lost one fact; cost $3.06 |
| `20261227_231754/` | 1x H100 80GB HBM3 | Qwen3-8B: setup latency tasks, the same settings, commit `d0f8e64` | all ran; 3 bits lost one fact; cost $3.07 |
| `20261227_232207/` | 2x 1x H100 80GB HBM3, a folder per model | Mistral-7B v0.3 and Qwen2.5-7B: setup out1k out8k tasks at 3.5 bits, commit `889a6c6` (their score tables) | all ran; Mistral lost one fact stock and INT4 get right |
| `20261228_011626/` | 1x H100 80GB HBM3 | Mistral-7B v0.3: setup check out8k tasks; 3.5 and 3 bits live with the lost-fact fix, commit `e56d5cb` | all passed, 201 unit and 10 real-vLLM tests; lookup 41 right again; cost $1.73 |
| `20261228_011708/` | 1x H100 80GB HBM3 | Qwen3-8B: setup tasks, the same code | all ran; needle 12 right again at 3 bits; cost $1.08 |
| `20261228_105602/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup check out1k tasks (live checks, changing the bits), commit `86d3ada` | **stopped after the tests, no benchmarks**: 215 unit, 10 real-vLLM and 5 of 6 `tune_*` tests passed; `tune_check_hidden` failed (one answer of 12 differs by one token); cost about $0.40 |
| `20261228_172223/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup check ...; spare copies, commit `965f548` | **stopped after the tests, no benchmarks**: 260 unit, 10 real-vLLM and 7 of 8 `tune_*` tests passed; the client test again (a log-probability moved by 0.27); cost $0.78 |
| `20261228_183105/` | 1x H100 80GB HBM3 | the same with the CPU-memory tier, commit `64b9a3b` | **stopped after the tests, no benchmarks**: 279 unit, 10 real-vLLM and 9 of 10 `tune_*` tests passed; the client test's last line was too strict; cost about $0.63 |
| `20261228_184018/` | 1x H100 80GB HBM3 | setup drop out1k_kept again, commit `73c0c43`; copies still up to INT8 | all ran; INT4 + CPU memory beat 3.5 bits live on dropped documents; cost about $1.42 |
| `20261228_200024/` | 1x H100 80GB HBM3 | setup drop again with copies at INT4 at most, 12 and 16 GiB, commit `81b2ad3` | all ran; 3.5 bits live keeps 60% / 80% of dropped documents, INT4 88% / 95%; cost about $1.06 |
| `20261228_220907/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup auto (nine configurations), commit `b1dffbe` | ECHOKV_AUTO works, but changes of the bits never completed under load (fixed since); `echokv-int4` crashed in the benchmark; cost $3.99 |
| `20261228_231926/` | 1x H100 80GB HBM3 | the same with the fix, 260 requests per phase, commit `a0a8df9` | stock and `echokv-auto-low` ran, `echokv-int4` cut off by the time limit; cost $0.92 |
| `20261229_013111/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup auto (stock, INT4, auto, auto-low, 4 bits live; 800 requests per phase) tasks (GSM8K 1,319 and retrieval: auto, vLLM's INT4), commit `8b57f83` | all ran; **current numbers for ECHOKV_AUTO**; vLLM's INT4 loses 3.3 points; cost $4.10 |
| `20261229_022144/` | 1x H100 80GB HBM3 | setup auto: stock and vLLM's FP8, 260 requests per phase, 160 clients, commit `98f9533` | all ran; FP8 1.39x stock, KL x 1000 6.6; cost $0.49 |
| `20261230_194409/` | 1x H100 80GB HBM3 | Llama-3.1-8B: setup out8k out8k_big (stock, vLLM's FP8, INT4; 8 and 40 GiB), commit `20a5695` | all ran; with 40 GiB FP8 is 19% faster than EchoKV INT4; cost $1.56 |
| `20261230_200321/` | 1x H100 80GB HBM3 | Qwen3-8B: setup hard (math, code, long reasoning; the same three), commit `20a5695` | all ran; INT4 loses nothing, FP8 1.8 points (p = 0.036); every answer is in `hard.json.gz`; cost $2.77 |

8B: `20261101_183932/h100_Llama-3.1-8B-Instruct/` (H200, despite the folder
name); the only 8B H100 data is the smoke-run profile in `20261101_180614/`.
70B: `20261101_213936/h100_Llama-3.3-70B-Instruct/` (H100).
