"""Runs the pinned chibi-asr package on the CPU in float32 and saves what check-asr compares the runtime with.

    uv run python dump.py <checkpoint folder> <out dir> <audio.wav>...

Each WAVE file, 16-bit mono at 16 kHz, goes to <out dir>/<file name without .wav>/. The results are those of the
package's Recognizer.recognize and Recognizer.stream; the stages are computed with its stage functions on the same input,
the audio with decoding.pad seconds of silence on each side, as recognize reads it:

  audio            the samples as read, in -1..1, [N]
  features         the normalized log-mel of the audio with its silence, [frames, n_mels]
  subsampled       the convolutions' output, [T, d]
  encoded          the encoder's output, after its last norm, [T, d]
  kana_log_probs   the reading head's log-probabilities, [T, kana tokens]
  decoder_first    the decoder's log-probabilities for the first token, [text tokens]
  stream_encoded   the streaming encoder's output (stream.chunk and stream.left of the config) on the audio as read,
                   without the silence, [T', d]

meta.json holds the results as text: kana and ctc (the two CTC heads' greedy texts), beams and prefix ([text, score] of
the decoder's beam search and the display CTC's prefix beam search, best first), candidates (text, tokens, decoder and
CTC log-likelihoods, sources), text (the one chosen), frames (T), and stream (its kana, ctc and frames).
"""
import argparse
import wave
from pathlib import Path

import numpy as np
import torch

from chibi_asr import infer
from chibi_reference import checkpoint, dump
from pins import CHECKPOINTS


def read_wave(path, sample_rate):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, sample_rate):
            raise ValueError(f"{path} is not 16-bit mono at {sample_rate} Hz")
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768


def stages(rec, samples):
    """The tensors recognize computes before its searches, on the audio with its silence."""
    c = rec.config
    silence = np.zeros(round(c.decoding.pad * c.audio.sample_rate), np.float32)
    padded = np.concatenate([silence, samples, silence])
    feats = rec.log_mel(padded)
    x = rec.encode(feats)
    tokens = torch.zeros(1, 1, dtype=torch.long)
    first = rec.model.decoder(tokens, x[None], torch.tensor([x.shape[0]]))[0, -1].float().log_softmax(-1)
    return {"features": feats, "subsampled": rec.subsample(feats), "encoded": x, "kana_log_probs": rec.kana_log_probs(x),
            "decoder_first": first}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out", type=Path)
    p.add_argument("audio", nargs="+", type=Path)
    a = p.parse_args(argv)
    _, sha = checkpoint.pinned(a.checkpoint, CHECKPOINTS)
    torch.set_grad_enabled(False)
    rec = infer.load(a.checkpoint)
    for path in a.audio:
        samples = read_wave(path, rec.config.audio.sample_rate)
        r, s = rec.recognize(samples), rec.stream(samples)
        arrays = {"audio": samples, **{k: v.float().numpy() for k, v in stages(rec, samples).items()}}
        if s.frames:
            st = rec.config.stream
            arrays["stream_encoded"] = rec.encode(rec.log_mel(samples), st.chunk, st.left).float().numpy()
        meta = {"kana": r.kana, "ctc": r.ctc, "beams": [[t, float(v)] for t, v in r.beams],
                "prefix": [[t, float(v)] for t, v in r.prefix],
                "candidates": [{"text": c.text, "tokens": c.tokens, "decoder": c.decoder, "ctc": c.ctc,
                                "sources": c.sources} for c in r.candidates],
                "text": r.text, "frames": r.frames, "stream": {"kana": s.kana, "ctc": s.ctc, "frames": s.frames}}
        dump.write(a.out / path.stem, sha, arrays, meta)
        print(path.stem, r.text, flush=True)


if __name__ == "__main__":
    main()
