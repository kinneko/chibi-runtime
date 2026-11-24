"""A checkpoint folder of a model repository (model.safetensors and config.json), read only when its files have the
hashes that the converter's pins.py names."""
import hashlib
import json
from pathlib import Path

from safetensors.numpy import load_file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(folder, pins):
    """-> (config, tensors as float32 numpy arrays). `pins` is {file name: sha256} for every file the converter reads."""
    folder = Path(folder)
    for name, want in pins.items():
        got = sha256(folder / name)
        if got != want:
            raise ValueError(f"{folder / name} has sha256 {got}, not the pinned {want}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    tensors = {k: v.astype("float32") for k, v in load_file(str(folder / "model.safetensors")).items()}
    return config, tensors


def pinned(folder, checkpoints):
    """-> (name, sha256 of model.safetensors) of the checkpoint in `folder` among `checkpoints`, {name: pins}, once
    every file its pins name has its hash."""
    folder = Path(folder)
    sha = sha256(folder / "model.safetensors")
    name = next((n for n, pins in checkpoints.items() if pins["model.safetensors"] == sha), None)
    if name is None:
        raise ValueError(f"{folder} is not a pinned checkpoint (model.safetensors {sha})")
    for file, want in checkpoints[name].items():
        if file != "model.safetensors" and sha256(folder / file) != want:
            raise ValueError(f"{folder / file} is not the file {name} pins")
    return name, sha
