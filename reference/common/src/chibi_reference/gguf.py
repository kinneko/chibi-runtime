"""Writing and reading GGUF files (version 3) of layout 2.

Keys are typed: the converter says which GGUF type each value takes. Tensors are given in the checkpoint's (PyTorch's)
order; GGUF lists the innermost dimension first, so the writer reverses the shape. A matrix is quantized along its last
dimension, which for a layout-2 matrix [outputs, inputs] is the inputs.
"""
import struct
from pathlib import Path

import numpy as np

from . import quant

ALIGNMENT = 32
LAYOUT = 2
KINDS = {"f32": 0, "f16": 1, "q4": 3, "q8": 8}
NAMES = {v: k for k, v in KINDS.items()}
SCALARS = {"u8": (0, "<B"), "i8": (1, "<b"), "u16": (2, "<H"), "i16": (3, "<h"), "u32": (4, "<I"), "i32": (5, "<i"),
           "f32": (6, "<f"), "bool": (7, "<?"), "u64": (10, "<Q"), "i64": (11, "<q"), "f64": (12, "<d")}
STRING, ARRAY = 8, 9
# general.file_type as llama.cpp numbers it: all float32, mostly float16, mostly Q4_1, mostly Q8_0.
FILE_TYPES = {"f32": 0, "f16": 1, "q4": 3, "q8": 7}


def _string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(kind, value):
    if kind == "str":
        return struct.pack("<I", STRING) + _string(value)
    if kind.startswith("["):
        inner = kind[1:-1]
        if inner == "str":
            body = b"".join(_string(v) for v in value)
            code = STRING
        else:
            code, fmt = SCALARS[inner]
            body = b"".join(struct.pack(fmt, v) for v in value)
        return struct.pack("<I", ARRAY) + struct.pack("<IQ", code, len(value)) + body
    code, fmt = SCALARS[kind]
    return struct.pack("<I", code) + struct.pack(fmt, value)


class Writer:
    """Collects keys and tensors and writes them in the order given."""

    def __init__(self):
        self.keys, self.tensors = {}, {}

    def key(self, name, kind, value):
        """`kind` is a scalar type ("u32", "i32", "f32", "bool", ...), "str", or an array such as "[str]" or "[f32]"."""
        if name in self.keys:
            raise ValueError(f"key {name} given twice")
        if kind.startswith("[") and not len(value):
            raise ValueError(f"key {name} is an empty array")
        self.keys[name] = (kind, value)

    def tensor(self, name, array, kind="f32"):
        """`array` in PyTorch's order, stored as `kind` ("f32", "f16", "q8", "q4") along its last dimension."""
        if name in self.tensors:
            raise ValueError(f"tensor {name} given twice")
        array = np.ascontiguousarray(np.asarray(array, np.float32))
        if kind == "f32":
            raw = array.astype("<f4").tobytes()
        elif kind == "f16":
            raw = array.astype("<f2").tobytes()
        else:
            if array.shape[-1] % quant.BLOCK:
                raise ValueError(f"{name}: the last dimension {array.shape[-1]} is not a multiple of {quant.BLOCK}")
            raw = (quant.q8_0 if kind == "q8" else quant.q4_1)(array).tobytes()
        self.tensors[name] = (list(array.shape), kind, raw)

    def write(self, path):
        head = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.keys) + 1)
        head += _string("general.alignment") + _value("u32", ALIGNMENT)
        for name, (kind, value) in self.keys.items():
            head += _string(name) + _value(kind, value)
        offset, infos, blobs = 0, b"", []
        for name, (shape, kind, raw) in self.tensors.items():
            infos += _string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
            infos += struct.pack("<IQ", KINDS[kind], offset)
            pad = (-len(raw)) % ALIGNMENT
            blobs.append(raw + b"\0" * pad)
            offset += len(raw) + pad
        head += infos
        head += b"\0" * ((-len(head)) % ALIGNMENT)
        Path(path).write_bytes(head + b"".join(blobs))


def read(path):
    """-> (keys {name: value}, tensors {name: (shape in PyTorch's order, kind, raw bytes)})."""
    data = Path(path).read_bytes()
    at = 0

    def take(fmt):
        nonlocal at
        (v,) = struct.unpack_from(fmt, data, at)
        at += struct.calcsize(fmt)
        return v

    def string():
        nonlocal at
        n = take("<Q")
        s = data[at:at + n].decode("utf-8")
        at += n
        return s

    formats = {code: fmt for code, fmt in SCALARS.values()}

    def value(code):
        if code == STRING:
            return string()
        if code == ARRAY:
            inner, n = take("<I"), take("<Q")
            return [value(inner) for _ in range(n)]
        return take(formats[code])

    if data[:4] != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    at = 4
    _version, count, nkeys = take("<I"), take("<Q"), take("<Q")
    keys = {}
    for _ in range(nkeys):
        name = string()
        keys[name] = value(take("<I"))
    infos = []
    for _ in range(count):
        name = string()
        shape = [take("<Q") for _ in range(take("<I"))][::-1]
        infos.append((name, shape, NAMES[take("<I")], take("<Q")))
    start = at + (-at) % keys.get("general.alignment", ALIGNMENT)
    tensors = {}
    for name, shape, kind, offset in infos:
        n = int(np.prod(shape))
        size = {"f32": 4 * n, "f16": 2 * n, "q8": 34 * n // 32, "q4": 20 * n // 32}[kind]
        tensors[name] = (shape, kind, data[start + offset:start + offset + size])
    return keys, tensors
