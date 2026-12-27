"""How much each cache block matters: the scores that decide which blocks give up precision.

A score estimates the damage (output KL per token) of quantizing one block, up to the tier's
noise factor ``g(bits)``. It depends on the layer and on where the block sits in its request:
the first block (the attention sink) has its own score, every other one goes by its distance
from the end. Derivation and evidence: docs/QUALITY_CONTRACT.md ("static map").

A table is calibrated once per model (evaluation/quality_contract) and costs nothing at run
time. ``generic`` needs no calibration: it has the average shape of the Llama-3.1-8B table and
treats all layers alike.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TABLES = Path(__file__).with_name("score_tables")
CLASSES = 65  # 0: the first block; k >= 1: about 2**((k - 1) / 4) blocks from the end
_LUT = np.minimum(1 + np.rint(4 * np.log2(np.maximum(np.arange(1 << 16), 1))), CLASSES - 1).astype(np.int64)


def noise(bits) -> np.ndarray:
    """Relative noise power of a min/max quantizer (1 at 1 bit)."""
    return 1.0 / (2.0 ** np.asarray(bits, dtype=np.float64) - 1.0) ** 2


def block_class(first: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Column of the score table for blocks ``dist`` >= 1 blocks from the end of their request."""
    return np.where(first, 0, _LUT[np.minimum(dist, _LUT.size - 1)])


def table_names() -> list[str]:
    return sorted(p.stem for p in TABLES.glob("*.npz"))


def load_scores(name: str, layers: int, block_size: int) -> np.ndarray:
    """Scores ``[layers, CLASSES]``. ``name``: "generic", a table shipped in score_tables/, or a path."""
    dist = 2.0 ** (np.arange(CLASSES - 1) / 4)  # in blocks
    if name == "generic":
        return np.tile(np.r_[100.0, dist**-0.6], (layers, 1))
    path = TABLES / f"{name}.npz"
    if not path.exists():
        path = Path(name)
    if not path.exists():
        raise ValueError(f"ECHOKV_SCORES={name}: not a file, 'generic' or one of {table_names()}")
    with np.load(path) as z:
        table = np.asarray(z["scores"], dtype=np.float64)  # [layers, 1 + distance bins of doubling width]
        unit = int(z["block_size"])
    if table.shape[0] != layers:
        raise ValueError(f"score table {path.name} is for {table.shape[0]} layers, the model has {layers}")
    centre = np.log2(1.5 * 2.0 ** np.arange(table.shape[1] - 1) - 0.5)
    x = np.log2(dist * block_size / unit)  # calibrated in blocks of ``unit`` tokens
    lg = np.log(np.maximum(table, 1e-14))
    return np.exp(np.stack([np.r_[row[0], np.interp(x, centre, row[1:])] for row in lg]))
