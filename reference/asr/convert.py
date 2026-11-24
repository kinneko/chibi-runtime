"""A chibi-asr checkpoint -> one GGUF file of layout 2.

    uv run python convert.py <checkpoint folder> <out.gguf> [--weights f32|f16|q8|q4] [--pinned]

A checkpoint that pins.py names has its files checked against it; any other, such as a fine-tuned one, is converted
as its config.json describes it, which the pinned reference package must read. --pinned refuses those, as
tools/catalog.mjs stage does for the files of a release.

Every constant of config.json becomes a typed key under `chibi-asr.`, named by its path in config.json. Every tensor
keeps its checkpoint name. Matrices keep [outputs, inputs]; the inputs of the two subsampling matrices are put in the
order the runtime builds its patches, (row, column, channel) for subsample.conv2 and (frequency, channel) for
subsample.out, so that each output still adds its inputs in the order it did in layout 1. The convolution kernels
subsample.conv1 and blocks.*.conv.depthwise drop their singleton dimension and stay float32, as in layout 1; every other
matrix is stored as --weights says.
"""
import argparse

import numpy as np

from chibi_reference import checkpoint, identity
from chibi_reference.gguf import Writer
from pins import CHECKPOINTS

ARCH = "chibi-asr"
# Each config.json constant with its GGUF type: f64 where the runtime computes in double precision.
KEYS = {
    "audio": {"sample_rate": "u32", "n_fft": "u32", "hop": "u32", "window": "u32", "n_mels": "u32", "f_min": "f32",
              "f_max": "f32", "log_floor": "f32"},
    "network": {"d": "u32", "heads": "u32", "ff": "u32", "kernel": "u32", "subsample_channels": "u32",
                "encoder_layers": "u32", "decoder_layers": "u32", "rope_base": "f32", "norm_eps": "f32"},
    "stream": {"chunk": "u32", "left": "u32"},
    "decoding": {"pad": "f64", "beam": "u32", "length_ratio": "f64", "min_length": "u32", "ctc_beam": "u32",
                 "ctc_top": "u32", "blank_skip": "f64", "w_ctc": "f64", "b_len": "f64", "unaligned_ctc": "f64"},
}
FLOAT32 = ("subsample.conv1.weight",)


def stored(name, array, frequencies):
    """The tensor as layout 2 stores it."""
    if name == "subsample.conv1.weight":                      # [channels, 1, 3, 3] -> [channels, 9]
        return array.reshape(array.shape[0], -1)
    if name == "subsample.conv2.weight":                      # [out, in, 3, 3] -> [out, (row, column, in)]
        return array.transpose(0, 2, 3, 1).reshape(array.shape[0], -1)
    if name == "subsample.out.weight":                        # [d, (channel, frequency)] -> [d, (frequency, channel)]
        d = array.shape[0]
        return array.reshape(d, -1, frequencies).transpose(0, 2, 1).reshape(d, -1)
    if name.endswith("conv.depthwise.weight"):                # [channels, 1, taps] -> [channels, taps]
        return array[:, 0, :]
    return array


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--weights", choices=["f32", "f16", "q8", "q4"], default="q8")
    p.add_argument("--pinned", action="store_true", help="refuse a checkpoint pins.py does not name")
    a = p.parse_args(argv)
    name, sha, pins = checkpoint.identify(a.checkpoint, CHECKPOINTS, pinned_only=a.pinned)
    config, tensors = checkpoint.load(a.checkpoint, pins)
    w = Writer()
    identity.write(w, ARCH, config, sha, a.weights)
    for section, keys in KEYS.items():
        for key, kind in keys.items():
            w.key(f"{ARCH}.{section}.{key}", kind, config[section][key])
    w.key(f"{ARCH}.kana_tokens", "[str]", config["kana_tokens"])
    w.key(f"{ARCH}.text_tokens", "[str]", config["text_tokens"])
    w.key(f"{ARCH}.unknown", "str", config["unknown"])
    # Two 3x3 convolutions with stride 2 leave this many of the n_mels frequencies.
    frequencies = ((config["audio"]["n_mels"] - 3) // 2 + 1 - 3) // 2 + 1
    for tensor, array in tensors.items():
        array = stored(tensor, array, frequencies)
        matrix = array.ndim == 2 and tensor not in FLOAT32 and not tensor.endswith("conv.depthwise.weight")
        w.tensor(tensor, array, a.weights if matrix else "f32")
    w.write(a.out)
    print(f"{a.out}: {name or config['name'] + ', not pinned'}, {len(tensors)} tensors, {a.weights}")


if __name__ == "__main__":
    main()
