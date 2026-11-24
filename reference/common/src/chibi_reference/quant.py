"""Quantization of a matrix along its last dimension, in blocks of 32 as ggml stores them.

A layout-2 matrix keeps the checkpoint's [outputs, inputs], so a block runs along the inputs. The algorithms are the old
exporters', kept so that a block of the same 32 values is quantized to the same bytes:

* Q8_0: a float16 scale per block that brings the largest magnitude to 127, and values -127..127.
* Q4_1: a float16 step and minimum per block and values 0..15. The range is the block's minimum to maximum narrowed by
  0 to 50 % around its middle, whichever of 11 choices gives the least squared error.
"""
import numpy as np

BLOCK = 32
Q8_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", BLOCK)])
Q4_1_BLOCK = np.dtype([("d", "<f2"), ("m", "<f2"), ("qs", "u1", BLOCK // 2)])


def q8_0(array):
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    out = np.zeros(len(blocks), Q8_0_BLOCK)
    out["d"] = np.abs(blocks).max(1) / 127
    step = out["d"].astype(np.float32)[:, None]
    out["qs"] = np.where(step > 0, np.round(blocks / np.where(step > 0, step, 1)), 0).clip(-127, 127)
    return out


def q4_1(array):
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    low, high = blocks.min(1), blocks.max(1)
    middle, half = (high + low) / 2, (high - low) / 2
    best_error, best = None, None
    for keep in np.linspace(1.0, 0.5, 11):
        minimum = (middle - half * keep).astype(np.float16)
        step = (2 * half * keep / 15).astype(np.float16)
        wide_min, wide_step = minimum.astype(np.float32)[:, None], step.astype(np.float32)[:, None]
        values = np.clip(np.round((blocks - wide_min) / np.where(wide_step > 0, wide_step, 1)), 0, 15).astype(np.uint8)
        error = ((wide_min + values * wide_step - blocks) ** 2).sum(1)
        if best is None:
            best_error, best = error, (minimum, step, values)
            continue
        better = error < best_error
        best_error = np.where(better, error, best_error)
        best = (np.where(better, minimum, best[0]), np.where(better, step, best[1]),
                np.where(better[:, None], values, best[2]))
    minimum, step, values = best
    out = np.zeros(len(blocks), Q4_1_BLOCK)
    out["d"], out["m"] = step, minimum
    out["qs"] = values[:, :16] | (values[:, 16:] << 4)   # the first 16 values in the low nibbles, as ggml packs them
    return out


def dequantized(kind, raw, shape):
    """The float32 values a reader gets back from `raw` bytes of `kind` ("f32", "f16", "q8", "q4")."""
    count = int(np.prod(shape))
    if kind == "f32":
        return np.frombuffer(raw, "<f4", count).reshape(shape)
    if kind == "f16":
        return np.frombuffer(raw, "<f2", count).astype(np.float32).reshape(shape)
    if kind == "q8":
        b = np.frombuffer(raw, Q8_0_BLOCK, count // BLOCK)
        return (b["qs"].astype(np.float32) * b["d"].astype(np.float32)[:, None]).reshape(shape)
    b = np.frombuffer(raw, Q4_1_BLOCK, count // BLOCK)
    values = np.concatenate((b["qs"] & 15, b["qs"] >> 4), axis=1).astype(np.float32)
    return (values * b["d"].astype(np.float32)[:, None] + b["m"].astype(np.float32)[:, None]).reshape(shape)
