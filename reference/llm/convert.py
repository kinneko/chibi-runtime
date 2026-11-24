"""A chibi-llm checkpoint -> one GGUF file of layout 2.

    uv run python convert.py <checkpoint folder> <out.gguf> [--weights f32|f16|q8|q4] [--pinned]

A checkpoint that pins.py names has its files checked against it; any other, such as a fine-tuned one, is converted
as its config.json describes it, which the pinned reference package must read. --pinned refuses those, as
tools/catalog.mjs stage does for the files of a release.

Every constant of config.json's network, chat and sampling becomes a typed key under `chibi-llm.`, named by its path in
config.json. The tokenizer becomes `chibi-llm.tokenizer.pieces` and `.scores` (the Unigram vocabulary in id order),
`.unk_id` and `.special_ids` (the added tokens, whose text is their piece); the rest of tokenizer.json is what the
runtime's tokenizer is written for, and the converter refuses a file that differs. Every tensor keeps its checkpoint
name; the matrices keep [outputs, inputs] and are stored as --weights says, the RMSNorm weights stay float32.
"""
import argparse
import json
import sys
from pathlib import Path

from chibi_reference import checkpoint, identity
from chibi_reference.gguf import Writer
from pins import CHECKPOINTS

ARCH = "chibi-llm"
# Each config.json constant with its GGUF type: f64 where the runtime computes in double precision.
KEYS = {
    "network": {"vocab_size": "u32", "hidden_size": "u32", "intermediate_size": "u32", "num_hidden_layers": "u32",
                "num_attention_heads": "u32", "num_key_value_heads": "u32", "head_dim": "u32", "hidden_act": "str",
                "max_position_embeddings": "u32", "rms_norm_eps": "f32", "rope_theta": "f64", "attention_bias": "bool",
                "mlp_bias": "bool", "tie_word_embeddings": "bool", "bos_token_id": "u32", "eos_token_id": "u32"},
    "chat": {"head": "str", "user": "str", "assistant": "str", "end": "str", "first_user": "str", "turns": "u32"},
    "sampling": {"temperature": "f32", "top_k": "u32", "top_p": "f32", "repetition_penalty": "f32",
                 "max_new_tokens": "u32"},
}
# What crates/llm/src/tokenizer.rs does without reading it from the file: a leading ▁ and ▁ for each space, no
# pre-tokenizer, and back to text through the byte pieces, spaces for ▁ and one leading space dropped.
NORMALIZER = {"type": "Sequence", "normalizers": [
    {"type": "Replace", "pattern": {"Regex": "(?<!\\n)^"}, "content": "▁"},
    {"type": "Replace", "pattern": {"Regex": " "}, "content": "▁"}]}
DECODER = {"type": "Sequence", "decoders": [
    {"type": "ByteFallback"}, {"type": "Replace", "pattern": {"Regex": "▁"}, "content": " "}, {"type": "Fuse"},
    {"type": "Replace", "pattern": {"Regex": "(?<!\\n)^ "}, "content": ""}]}
BYTES = 8   # the id of <0x00>; <0xFF> is BYTES + 255


def tokenizer(path):
    """-> (pieces, scores, unk_id, special_ids) of a tokenizer.json the runtime's tokenizer computes as it does."""
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    model = t["model"]
    if model["type"] != "Unigram" or model.get("byte_fallback") is not True:
        raise ValueError(f"{path}: the runtime reads a Unigram model with byte fallback")
    if t["normalizer"] != NORMALIZER or t["pre_tokenizer"] is not None or t["decoder"] != DECODER:
        raise ValueError(f"{path}: the normalizer, pre-tokenizer or decoder is not the one the runtime computes")
    pieces = [p for p, _ in model["vocab"]]
    scores = [float(s) for _, s in model["vocab"]]
    if pieces[BYTES:BYTES + 256] != [f"<0x{b:02X}>" for b in range(256)]:
        raise ValueError(f"{path}: the byte pieces are not <0x00>..<0xFF> at ids {BYTES}..{BYTES + 255}")
    special = []
    for a in t["added_tokens"]:
        plain = not (a["single_word"] or a["lstrip"] or a["rstrip"] or a["normalized"])
        if not (a["special"] and plain and pieces[a["id"]] == a["content"]):
            raise ValueError(f"{path}: the added token {a} is not a plain special token with a piece of its own")
        special.append(a["id"])
    return pieces, scores, model["unk_id"], special


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--weights", choices=["f32", "f16", "q8", "q4"], default="q8")
    p.add_argument("--pinned", action="store_true", help="refuse a checkpoint pins.py does not name")
    a = p.parse_args(argv)
    name, sha, pins = checkpoint.identify(a.checkpoint, CHECKPOINTS, pinned_only=a.pinned)
    config, tensors = checkpoint.load(a.checkpoint, pins)
    if name and config["tokenizer"] not in pins:
        sys.exit(f"config.json names the tokenizer {config['tokenizer']}, which pins.py does not pin")
    w = Writer()
    identity.write(w, ARCH, config, sha, a.weights)
    for section, keys in KEYS.items():
        if set(config[section]) != set(keys):
            sys.exit(f"config.json {section} has {sorted(config[section])}; this converter writes {sorted(keys)}")
        for key, kind in keys.items():
            w.key(f"{ARCH}.{section}.{key}", kind, config[section][key])
    pieces, scores, unk, special = tokenizer(Path(a.checkpoint) / config["tokenizer"])
    if len(pieces) != config["network"]["vocab_size"]:
        sys.exit(f"the tokenizer has {len(pieces)} pieces and the network {config['network']['vocab_size']}")
    w.key(f"{ARCH}.tokenizer.pieces", "[str]", pieces)
    w.key(f"{ARCH}.tokenizer.scores", "[f64]", scores)
    w.key(f"{ARCH}.tokenizer.unk_id", "u32", unk)
    w.key(f"{ARCH}.tokenizer.special_ids", "[u32]", special)
    for tensor, array in tensors.items():
        w.tensor(tensor, array, a.weights if array.ndim == 2 else "f32")
    w.write(a.out)
    print(f"{a.out}: {name or config['name'] + ', not pinned'}, {len(tensors)} tensors, {a.weights}")


if __name__ == "__main__":
    main()
