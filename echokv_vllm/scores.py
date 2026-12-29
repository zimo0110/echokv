"""How much each cache block matters: the scores that decide which blocks give up precision.

A score estimates the damage (output KL per token) of quantizing one block, up to the tier's
noise factor ``g(bits)``. It depends on the layer and on where the block sits in its request:
the first block (the attention sink) has its own score, every other one goes by its distance
from the end. Derivation and evidence: docs/QUALITY_CONTRACT.md ("static map").

A table is calibrated once per model (evaluation/quality_contract) and costs nothing at run
time. ``generic`` needs no calibration: it has the average shape of the Llama-3.1-8B table and
treats all layers alike.

*Live* scores (``load_live``, ECHOKV_LIVE) add what the running requests' own queries say about each
block: the output error its quantization would cause in them, measured by kernels/score.py. The same
calibration says how to weigh that against the table, for K and V separately:
``score = sum over K, V of e**w0 * table**w1 * (gain * measured)**w2``. The pool then scales it per
request to the level of the table (``ChunkPool.relative``).
"""

from __future__ import annotations

import re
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


def find_table(name: str, model: str) -> str:
    """``auto`` is the shipped table named like the model (without its organisation), if there is one."""
    if name != "auto":
        return name
    offline = re.search(r"models--[^/]*--([^/]+)/snapshots/", model + "/")  # vLLM's name for a model when HF_HUB_OFFLINE is set
    own = (offline[1] if offline else model.rstrip("/").split("/")[-1]).lower()
    if own not in table_names():
        raise ValueError(
            f"ECHOKV_SCORES=auto: no score table for {own}, only {table_names()}. Calibrate once (minutes on a GPU): "
            f"python -m evaluation.quality_contract.budget --model {model} --out /tmp/{own} --table"
        )
    return own


def safe_bits(name: str, layers: int | None = None) -> float | None:
    """Lowest budget the calibration vouches for: 0 if none beat INT4, None if the table does not say. ``layers``: of the model, to check."""
    z = {} if name == "generic" else _open(name, layers)
    return float(z["safe_bits"]) if "safe_bits" in z else None


def _open(name: str, layers: int | None) -> dict[str, np.ndarray]:
    path = TABLES / f"{name}.npz"
    if not path.exists():
        path = Path(name)
    if not path.exists():
        raise ValueError(f"ECHOKV_SCORES={name}: not a file, 'generic' or one of {table_names()}")
    with np.load(path) as z:
        out = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    if layers is not None and len(out["scores"]) != layers:
        raise ValueError(f"score table {path.name} is for {len(out['scores'])} layers, the model has {layers}")
    return out


def _by_class(table: np.ndarray, unit: float, block_size: int) -> np.ndarray:
    """``[layers, 1 + distance bins of doubling width]``, in blocks of ``unit`` tokens, to ``[layers, CLASSES]``."""
    centre = np.log2(1.5 * 2.0 ** np.arange(table.shape[1] - 1) - 0.5)
    x = np.arange(CLASSES - 1) / 4 + np.log2(block_size / unit)
    lg = np.log(np.maximum(table, 1e-14))
    return np.exp(np.stack([np.r_[row[0], np.interp(x, centre, row[1:])] for row in lg]))


def load_scores(name: str, layers: int, block_size: int) -> np.ndarray:
    """Scores ``[layers, CLASSES]``. ``name``: "generic", a table shipped in score_tables/, or a path."""
    if name == "generic":
        return np.tile(np.r_[100.0, 2.0 ** (-0.15 * np.arange(CLASSES - 1))], (layers, 1))
    z = _open(name, layers)
    return _by_class(z["scores"], float(z["block_size"]), block_size)


def load_live(name: str, layers: int, block_size: int) -> tuple[np.ndarray, float]:
    """``(factor [layers, 2 (K, V), CLASSES], power)``: a measured block scores ``sum(factor * measured**power)``."""
    z = {} if name == "generic" else _open(name, layers)
    if not {"static", "gain", "w"} <= z.keys():
        raise ValueError(f"ECHOKV_LIVE needs a calibrated score table (see score_tables/), and '{name}' is not one")
    unit = float(z["block_size"])
    w0, w1, w2 = z["w"]
    table = np.stack([_by_class(z["static"][:, side], unit, block_size) for side in (0, 1)], 1)
    gain = z["gain"] * unit / block_size  # a smaller block holds less of the error
    return np.exp(w0) * table**w1 * gain[:, :, None] ** w2, float(w2)
