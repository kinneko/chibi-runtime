"""Runs a pinned chibi-tts checkpoint on the CPU in float32 and saves the stages the runtime is checked against.

usage: uv run python dump.py <checkpoint folder> <out dir> [--weights-of <model.gguf>]

Each utterance of UTTERANCES, layer 1 as chibi-yomi writes it (symbols with pitch values), goes through
chibi_tts.text.model_input and chibi_tts.infer.synthesize with its voice, speed, pitch shift, pitch range and seed 0,
and its stages go to <out dir>/<n>-<name>/:

  ids          the ids the model reads, devoiced by rule, the edge tokens included, [N]
  stress       their pitch values, [N]
  hidden       the encoder's output, [N, channels]
  predicted    the duration predictor's output: log(1 + frames) before the clamp and the logit of a pause's presence,
               [N, 2]
  durations    the frames of each token, [N]
  prosody      each frame's log(F0 / pitch_reference_hz), voicing logit and normalized log energy, after the vowels'
               voicing and the pitch range, [F, 3]
  f0           the F0 of each frame in Hz, the pitch shift added and clamped to f0_min and f0_max, [F]
  acoustic     the acoustic stack's output, which the source-filter head reads, [F, channels]
  noise        the white noise of the noise branch, [F * hop]
  phase_white  the white noise of the phase noise, [2 * F + 3 + 2 * phase_noise_smooth, synth_fft / 2 + 1], for a voice
               that has phase noise only
  audio        the samples, the edge tokens faded out, [F * hop]

meta.json holds the checkpoint's sha256, the weights, layer 1 as UTTERANCES writes it, the symbols the model reads, and
the voice (its name and index), speed, pitch shift, pitch range and seed.

With --weights-of, PyTorch runs with the weights as a GGUF file of the checkpoint holds them, its quantized matrices
expanded to float32, and meta.json's weights is the file's chibi.weights (else f32): the dumps of a quantized file then
tell the runtime's errors from the quantization's.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from chibi_reference import checkpoint, dump, gguf, quant
from chibi_tts import infer
from chibi_tts.model import length_mask
from chibi_tts.text import PHONES, model_input
from convert import CONVOLUTIONS
from pins import CHECKPOINTS

# Layer 1 written a mora at a time with its pitch value (1 low, 2 high, 3 high before a fall) after it; the symbols
# that are not phonemes have none. The six give both voices, yamato's phase noise on three, speeds, pitch shifts and
# ranges (0 is a monotone), devoiced vowels, pauses inside and at the end, a question and an exclamation.
# (name, layer 1, voice, speed, pitch shift, pitch range)
UTTERANCES = [
    ("konnichiwa", "<bos> ko1 N2 ni2 chi2 wa2 _ <eos>", "yamato", 1.0, 0.0, 1.0),
    ("arigatou", "<bos> a1 ri3 ga1 to1 o1 <sp> go1 za2 i2 ma3 su1 _ <eos>", "mio", 1.0, 0.0, 1.0),
    ("ashita", "<bos> a1 shi2 ta3 wa1 <sp> ha1 re3 ru1 ka1 na1 ? <eos>", "yamato", 1.25, 0.1, 1.3),
    ("sugoi", "<bos> su1 go3 i1 ! <eos>", "mio", 0.8, -0.15, 0.7),
    ("kyou", "<bos> kyo3 o1 wa1 _ e1 ki2 ma2 e2 no2 <sp> ho3 N1 ya1 de1 <sp> a1 ta2 ra2 shi3 i1 <sp> ho3 N1 o1 <sp> "
             "ka1 i2 ma3 shi1 ta1 _ <eos>", "yamato", 0.9, 0.0, 0.0),
    ("chotto", "<bos> cho3 cl1 to1 <sp> ma3 cl1 te1 <sp> ku1 da2 sa3 i1 _ <eos>", "mio", 1.1, 0.05, 1.0),
]
SEED = 0


def layer1(written):
    """'<bos> ko1 N2 ... <eos>' -> (symbols, pitch values): each mora split into the longest phoneme symbols."""
    symbols, pitch = [], []
    for word in written.split():
        if not word[-1].isdigit():
            symbols.append(word)
            pitch.append(0)
            continue
        mora, value = word[:-1], int(word[-1])
        while mora:
            phone = next(p for p in sorted(PHONES, key=len, reverse=True) if mora.startswith(p))
            symbols.append(phone)
            pitch.append(value)
            mora = mora[len(phone):]
    return symbols, pitch


def file_weights(model, path, sha):
    """Gives `model` the weights of the GGUF file at `path`, expanded to float32 in the checkpoint's shapes, and returns
    the file's chibi.weights."""
    keys, tensors = gguf.read(path)
    if keys["chibi.checkpoint.sha256"] != sha:
        raise ValueError(f"{path} was converted from another checkpoint ({keys['chibi.checkpoint.sha256']})")
    state = {}
    for name, want in model.state_dict().items():
        shape, kind, raw = tensors[name]
        array = quant.dequantized(kind, raw, shape)
        if name in CONVOLUTIONS:                               # [out, (tap, in)] -> [out, in, taps]
            array = array.reshape(want.shape[0], want.shape[2], want.shape[1]).transpose(0, 2, 1)
        state[name] = torch.from_numpy(np.array(array, np.float32).reshape(want.shape))
    model.load_state_dict(state)
    return keys["chibi.weights"]


def stages(model, ids, stress, voice, speed, pitch_shift, pitch_range):
    c = model.config
    ids_t, stress_t = torch.tensor([ids]), torch.tensor([stress])
    voices, lengths = torch.tensor([voice]), torch.tensor([len(ids)])
    out = infer.synthesize(model, ids_t, stress_t, voices, lengths, speed, pitch_shift, SEED, pitch_range)
    frames, samples = int(out["frame_lengths"][0]), int(out["samples"][0])
    # The duration predictor's output that synthesize rounds, recomputed from its own hidden state.
    mask = length_mask(lengths, len(ids))
    predicted = model.duration(out["hidden"], mask).float()
    assert torch.equal(model.predict_durations(out["hidden"], mask, ids_t, speed), out["durations"])
    arrays = {
        "ids": np.array(ids, np.int32), "stress": np.array(stress, np.int32),
        "hidden": out["hidden"][0].numpy(), "predicted": predicted[0].numpy(),
        "durations": out["durations"][0].numpy().astype(np.int32),
        "prosody": out["prosody"][0, :frames].numpy(),
        "f0": model.frequency(out["prosody"][0, :frames, 0] + pitch_shift).numpy(),
        "acoustic": out["acoustic"][0, :frames].numpy(),
        "noise": out["noise"][0, :samples].numpy(),
        "audio": out["wave"][0, :samples].numpy(),
    }
    if out["phase"] is not None:
        # The white noise harmonic_phase drew; its field is asserted to be the one the audio was made with.
        white = infer.phase_noise_white(out["frame_lengths"], frames, c, SEED)
        assert torch.equal(infer.phase_field(white, torch.tensor([c.phase_noise[voice]]), c), out["phase"])
        arrays["phase_white"] = white[0].numpy()
    return {name: np.ascontiguousarray(a, np.float32) if a.dtype.kind == "f" else a for name, a in arrays.items()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--weights-of", metavar="model.gguf")
    a = p.parse_args(argv)
    _, sha = checkpoint.pinned(a.checkpoint, CHECKPOINTS)
    model = infer.load(a.checkpoint).float()
    weights = "f32" if a.weights_of is None else file_weights(model, a.weights_of, sha)
    with torch.no_grad():
        for n, (name, written, voice, speed, shift, spread) in enumerate(UTTERANCES):
            symbols, pitch = layer1(written)
            spoken, ids, stress = model_input(symbols, pitch)
            arrays = stages(model, list(ids), list(stress), model.config.voices.index(voice), speed, shift, spread)
            meta = {"weights": weights, "layer1": written, "symbols": " ".join(spoken), "voice": voice,
                    "voice_index": model.config.voices.index(voice), "speed": speed, "pitch_shift": shift,
                    "pitch_range": spread, "seed": SEED}
            folder = Path(a.out) / f"{n}-{name}"
            dump.write(folder, sha, arrays, meta)
            print(f"{folder}: {len(ids)} tokens, {int(arrays['durations'].sum())} frames, {voice}, {weights} weights")


if __name__ == "__main__":
    main()
