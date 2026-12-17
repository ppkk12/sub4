"""torch-free safetensors reader/writer (numpy). Supports sharded checkpoints and BF16.

This runs on the packing machine (Modal / workstation), never on the 8GB client,
so numpy.memmap is fine here.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass

import numpy as np

from quants import bf16_to_f32, f32_to_bf16

_DT = {
    "F32": (np.float32, 4), "F16": (np.float16, 2), "BF16": (np.uint16, 2),
    "I64": (np.int64, 8), "I32": (np.int32, 4), "I16": (np.int16, 2), "I8": (np.int8, 1),
    "U8": (np.uint8, 1), "BOOL": (np.bool_, 1), "F64": (np.float64, 8),
}


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: tuple
    path: str
    begin: int  # absolute file offset
    end: int


class SafeTensors:
    def __init__(self, model_dir_or_file: str):
        self.tensors: dict[str, TensorInfo] = {}
        self._mm: dict[str, np.memmap] = {}
        p = model_dir_or_file
        if os.path.isdir(p):
            idx = os.path.join(p, "model.safetensors.index.json")
            if os.path.exists(idx):
                with open(idx, "r", encoding="utf-8") as f:
                    files = sorted(set(json.load(f)["weight_map"].values()))
            else:
                files = sorted(x for x in os.listdir(p) if x.endswith(".safetensors"))
            paths = [os.path.join(p, x) for x in files]
        else:
            paths = [p]
        if not paths:
            raise FileNotFoundError(f"no .safetensors under {p}")
        for path in paths:
            self._index(path)

    def _index(self, path: str) -> None:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        base = 8 + n
        for name, v in hdr.items():
            if name == "__metadata__":
                continue
            b, e = v["data_offsets"]
            self.tensors[name] = TensorInfo(name, v["dtype"], tuple(v["shape"]), path, base + b, base + e)

    def names(self):
        return list(self.tensors.keys())

    def _map(self, path: str) -> np.memmap:
        if path not in self._mm:
            self._mm[path] = np.memmap(path, dtype=np.uint8, mode="r")
        return self._mm[path]

    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        dt, _ = _DT[t.dtype]
        return self._map(t.path)[t.begin:t.end].view(dt).reshape(t.shape)

    def get_f32(self, name: str, rows: slice | None = None) -> np.ndarray:
        """Load as float32; `rows` slices the first dimension (lazy, for huge tables)."""
        a = self.raw(name)
        if rows is not None:
            a = a[rows]
        if self.tensors[name].dtype == "BF16":
            return bf16_to_f32(np.asarray(a))
        return np.asarray(a, dtype=np.float32)


def save_file(tensors: dict[str, np.ndarray], path: str, bf16: bool = True) -> None:
    """Write a safetensors file. float32 arrays are stored as BF16 when bf16=True."""
    hdr, blobs, off = {}, [], 0
    for name, a in tensors.items():
        a = np.ascontiguousarray(a)
        if a.dtype == np.float32 and bf16:
            data, dt = f32_to_bf16(a).tobytes(), "BF16"
        elif a.dtype == np.float32:
            data, dt = a.tobytes(), "F32"
        elif a.dtype == np.float16:
            data, dt = a.tobytes(), "F16"
        elif a.dtype == np.int64:
            data, dt = a.tobytes(), "I64"
        else:
            raise TypeError(a.dtype)
        hdr[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)
