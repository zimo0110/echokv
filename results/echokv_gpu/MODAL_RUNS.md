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

8B: `20261101_183932/h100_Llama-3.1-8B-Instruct/` (H200, despite the folder
name); the only 8B H100 data is the smoke-run profile in `20261101_180614/`.
70B: `20261101_213936/h100_Llama-3.3-70B-Instruct/` (H100).
