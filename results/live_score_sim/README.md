# Choosing how to measure live scores (Llama-3.2-1B, laptop, 2026-12-27)

Scripts as run, and what they printed. Damage is estimated, `sum C * noise(bits)` with C from gradients
(`evaluation/quality_contract/model.py`), relative to every block at INT4. Run from the repository root.

- `collect2.py`, `collect3.py OUT.npz`: C and measured energies per request (4K-token prompts; about 2-3 minutes each). The data is not kept.
- `analyze2.py` -> `queries.txt`: which queries to measure.
- `dyn.py`, `dyn2.py` -> `pool.txt`: the real `ChunkPool` with requests coming and going; what an unmeasured block should count.
- `spread.py` -> `neighbours.txt`: sharing a score with neighbouring blocks (no gain).
- `blend.py` -> `blend.txt`: weights of table and measurement.
