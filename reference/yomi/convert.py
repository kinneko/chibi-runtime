"""A chibi-yomi checkpoint -> one GGUF file of layout 2.

    uv run python convert.py <checkpoint folder> <out.gguf> [--weights f32|f16|q8|q4] [--pinned]

A checkpoint that pins.py names has its files checked against it; any other, such as a fine-tuned one, is converted
as its config.json describes it, which the pinned reference package must read. --pinned refuses those, as
tools/catalog.mjs stage does for the files of a release.

Every constant of config.json that the computation uses becomes a typed key under `chibi-yomi.`, named as in config.json
(dropout, used only in training, is left out). Every tensor keeps its checkpoint name and shape: matrices are [outputs,
inputs], the attention's q, k and v stay together in in_proj_weight [3d, d], and the embeddings are [rows, width]. The
output layers (out and the accent head's fall, boundary and long) stay float32, as in layout 1; every other matrix and
embedding is stored as --weights says, and vectors stay float32.
"""
import argparse

from chibi_reference import checkpoint, identity
from chibi_reference.gguf import Writer
from pins import CHECKPOINTS

ARCH = "chibi-yomi"
# Each config.json constant with its GGUF type.
KEYS = {"d": "u32", "emb": "u32", "layers": "u32", "slot_layers": "u32", "heads": "u32", "ff": "u32", "k": "u32",
        "max_chars": "u32", "accent_layers": "u32", "accent_ff": "u32", "accent_max_moras": "u32", "activation": "str",
        "layer_norm_eps": "f32", "layout": "str", "chars": "[str]", "tokens": "[str]", "moras": "[str]",
        "boundaries": "[str]"}
FLOAT32 = ("out.weight", "accent.fall.weight", "accent.boundary.weight", "accent.long.weight")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--weights", choices=["f32", "f16", "q8", "q4"], default="q4")
    p.add_argument("--pinned", action="store_true", help="refuse a checkpoint pins.py does not name")
    a = p.parse_args(argv)
    name, sha, pins = checkpoint.identify(a.checkpoint, CHECKPOINTS, pinned_only=a.pinned)
    config, tensors = checkpoint.load(a.checkpoint, pins)
    w = Writer()
    identity.write(w, ARCH, config, sha, a.weights)
    for key, kind in KEYS.items():
        w.key(f"{ARCH}.{key}", kind, config[key])
    for tensor, array in tensors.items():
        matrix = array.ndim == 2 and tensor not in FLOAT32
        w.tensor(tensor, array, a.weights if matrix else "f32")
    w.write(a.out)
    print(f"{a.out}: {name or config['name'] + ', not pinned'}, {len(tensors)} tensors, {a.weights}")


if __name__ == "__main__":
    main()
