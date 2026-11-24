"""What every dump.py shares: one folder per input, holding each stage as a .npy file and meta.json.

meta.json names the checkpoint by the sha256 of its model.safetensors, which convert.py writes as chibi.checkpoint.sha256,
so that a check refuses a model file converted from another checkpoint.
"""
import json
from pathlib import Path

import numpy as np


def write(folder, checkpoint_sha256, arrays, meta):
    """Writes `arrays`, {stage: array}, as <stage>.npy and `meta` with the checkpoint as meta.json, after removing the .npy
    files a dump wrote there before, so that a stage this input lacks is not read from an earlier dump."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.npy"):
        old.unlink()
    for name, array in arrays.items():
        np.save(folder / f"{name}.npy", np.ascontiguousarray(array))
    text = json.dumps({"checkpoint": {"sha256": checkpoint_sha256}, **meta}, ensure_ascii=False, indent=1)
    (folder / "meta.json").write_text(text + "\n", encoding="utf-8")
