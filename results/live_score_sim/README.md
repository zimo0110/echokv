# Choosing how to measure live scores (Llama-3.2-1B, laptop, 2026-12-27)

Scripts as run, and what they printed. Damage is estimated, `sum C * noise(bits)` with C from gradients
(`evaluation/quality_contract/model.py`), relative to every block at INT4. Run from the repository root.

- `collect2.py`, `collect3.py OUT.npz`: C and measured energies per request (4K-token prompts; about 2-3 minutes each). The data is not kept.
- `analyze2.py` -> `queries.txt`: which queries to measure.
- `dyn.py`, `dyn2.py` -> `pool.txt`: the real `ChunkPool` with requests coming and going; what an unmeasured block should count.
- `spread.py` -> `neighbours.txt`: sharing a score with neighbouring blocks (no gain).
- `blend.py` -> `blend.txt`: weights of table and measurement.

Does it work in general? (`collect_q.py`: the same data for Qwen2.5-0.5B.)

- `general.py` -> `general.txt`: number and kind of calibration texts, evidence from other layers, calibration borrowed from the other
  model or none at all. At 3.5 bits all variants with live scores are close; sharing between layers is not a clear gain.
- `pick.py` -> `pick.txt`: letting the calibration choose the budget. It is too optimistic below 3.5 bits. Also the spread of the
  per-layer corrections, by model.
- `cliff.py` -> `cliff.txt`: damage against bits per request. The worst case is one block at INT2 (87% of the damage) that table and
  measurement both rank in the middle.
- `fair.py` -> `fair.txt`, `tail.py` -> `tail.txt`: normalising scores per request, and protecting unmeasured blocks. Neither removes the
  worst case at 3 bits; at 3.5 bits there is none.
- `general_8b.py` -> `general_8b.txt`: the same for Llama-3.1-8B and Qwen3-8B on the 8 held-out calibration texts, one cache for all.
  Reads `evaluation/quality_contract/results/{llama8,qwen3_8b}_table_budget_calibration.npz`. Needs `general.py`'s data next to it.

Why live scores failed on Qwen3-8B on the H100 (`20261227_180627/`):

- `levels.py`: live scores sit 8x (Llama) and 13x (Qwen) below the table's. `rand.py`: random-token prompts measure 5-25x higher than text.
- `replay.py` -> `replay.txt`: the H100 quality test replayed in the real `ChunkPool` (22 requests at a time, fillers that measure 1x, 6x or 50x
  higher), before and after the fix. `replay_first.txt`, `replay_levels.txt`: the variants tried on the way (their scripts are not kept).
- `compare_qwen_runs.py`: passage by passage, before and after, on the H100.

Real damage instead of predicted, on Qwen2.5-0.5B and Llama-3.2-1B (`real_report.py` prints it):

- `real.py`, `real2.py`, `real3.py`, `real4.py` -> `.txt`: ways to combine table and live score, each on new prompts from `real2.py`'s choice on.
  They reproduce the H100's bad tail on text. `real4.py` compares floors; `replay_floor.txt` is the busy server with the floor.
  `real2.py` and `real3.py` import settings (`TRUST`) that `budget.py` had at commit `8858834`.
- `compare_final.py`: H100 runs, passage by passage.
