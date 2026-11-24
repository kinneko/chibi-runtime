"""A chibi-tts checkpoint -> one GGUF file of layout 2.

    uv run python convert.py <checkpoint folder> <out.gguf> [--weights f32|f16|q8|q4] [--pinned]

A checkpoint that pins.py names has its files checked against it; any other, such as a fine-tuned one, is converted
as its config.json describes it, which the pinned reference package must read. --pinned refuses those, as
tools/catalog.mjs stage does for the files of a release.

Every constant of config.json that synthesis uses becomes a typed key under `chibi-tts.`, named by its path in
config.json: the input block (layout, devoicing rule, the symbols in id order, the pitch values), the voices, the network's
sizes and the source-filter head's settings. The constants only training and feature making use (TRAINING) are left out.
Every tensor keeps its checkpoint name. Matrices keep [outputs, inputs]; the duration predictor's convolutions
[outputs, inputs, 3] become matrices [outputs, (tap, input)], the order in which the runtime adds each output's terms.
The depthwise kernels [channels, 1, taps] drop their singleton dimension and stay float32. --weights stores the tensors
layout 1 stored so, less the depthwise kernels (`quantized`); every other tensor stays float32.
"""
import argparse
import sys

from chibi_reference import checkpoint, identity
from chibi_reference.gguf import Writer
from chibi_tts import config as reference
from pins import CHECKPOINTS

ARCH = "chibi-tts"
# Each constant synthesis uses, with its GGUF type. The runtime computes with all of them in float32.
KEYS = {
    "sample_rate": "u32", "hop": "u32", "f0_min": "f32", "f0_max": "f32", "pitch_reference_hz": "f32",
    "channels": "u32", "heads": "u32", "feedforward": "u32", "kernel": "u32", "encoder_layers": "u32",
    "prosody_layers": "u32", "acoustic_layers": "u32", "predictor_channels": "u32",
    "synth_fft": "u32", "synth_hop": "u32", "noise_fft": "u32", "noise_hop": "u32", "cep_causal": "u32",
    "cep_anti": "u32", "noise_cep": "u32", "harmonic_limit": "f32",
    "voices": "[str]", "phase_noise": "[f32]", "phase_noise_start": "f32", "phase_noise_full": "f32",
    "phase_noise_smooth": "u32", "max_tokens": "u32", "max_frames": "u32",
}
INPUT = {"layout": "str", "devoice": "str", "symbols": "[str]", "pitch_values": "u32"}
# The mel features, the edge trimming of the training clips, their normalization and dropout.
TRAINING = {"n_fft", "n_mels", "edge_lead", "edge_trail", "edge_threshold_db", "dropout", "mel_mean", "mel_scale",
            "energy_mean", "energy_scale"}
MATRICES = (".attention.qkv.weight", ".attention.out.weight", ".expand.weight", ".project.weight")
CONVOLUTIONS = ("duration.conv1.weight", "duration.conv2.weight")


def quantized(name):
    """What layout 1 stored as --weights, less the depthwise kernels, whose 7 taps hold no block of 32."""
    return name == "tokens.weight" or name in CONVOLUTIONS or name.endswith(MATRICES)


def stored(name, array):
    """The tensor as layout 2 stores it."""
    if name in CONVOLUTIONS:                                   # [out, in, taps] -> [out, (tap, in)]
        return array.transpose(0, 2, 1).reshape(array.shape[0], -1)
    if name.endswith("depthwise.weight"):                      # [channels, 1, taps] -> [channels, taps]
        return array[:, 0, :]
    return array


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--weights", choices=["f32", "f16", "q8", "q4"], default="q4")
    p.add_argument("--pinned", action="store_true", help="refuse a checkpoint pins.py does not name")
    a = p.parse_args(argv)
    name, sha, pins = checkpoint.identify(a.checkpoint, CHECKPOINTS, pinned_only=a.pinned)
    config, tensors = checkpoint.load(a.checkpoint, pins)
    # The reference package refuses a checkpoint whose input or fields it does not know.
    fields, _ = reference.read(a.checkpoint)
    unsorted = set(fields.to_dict()) - set(KEYS) - TRAINING
    if unsorted:
        sys.exit(f"config.json has constants this converter neither writes nor leaves out: {sorted(unsorted)}")
    w = Writer()
    identity.write(w, ARCH, config, sha, a.weights)
    for key, kind in INPUT.items():
        w.key(f"{ARCH}.input.{key}", kind, config["input"][key])
    for key, kind in KEYS.items():
        w.key(f"{ARCH}.{key}", kind, config[key])
    for tensor, array in tensors.items():
        w.tensor(tensor, stored(tensor, array), a.weights if quantized(tensor) else "f32")
    w.write(a.out)
    print(f"{a.out}: {name or config['name'] + ', not pinned'}, {len(tensors)} tensors, {a.weights}")


if __name__ == "__main__":
    main()
