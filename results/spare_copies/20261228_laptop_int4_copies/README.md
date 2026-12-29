Copies on the host: INT8 at most (`live8`) against INT4 at most (`live4`), commit after `0f934e1`.

- `dd_*.json`: `python dry_drop2.py --drop --docs 20 --alone 1 --running 4 --context 512 --model Qwen/Qwen2.5-0.5B-Instruct --kv-cache-gib 0.028 --configs ...` from the repository's root, with `HG` the host's GiB:
  0.042 (`int4`, `live8`, `live4`), 0.056 (`int4b`, `live4b`), 0.070 (`live4c`); `TORCH_COMPILE_DISABLE=1`. Made-up score table, no stock run, so no KL. Times are a laptop's.
- `best4_m35.txt`, `best4_m3.txt`: `results/live_score_sim/facts/followup.py` for Mistral-7B at 3.5 and 3 bits with INT4 copies. The same with INT8 copies: RESULTS.md, "When the work changes".
