#!/usr/bin/env python3
"""Fixtures for the C++ tests (run by ctest):

  OUT/tiny.sub4        packed tiny synthetic MoE (tiers incl. IQ2_P, pruned experts, PLE hot/cold)
  OUT/iq2p_gemv.bin    an IQ2_P matrix quantized by quants.py + x + y = dequant(W) @ x (float64 -> f32)
                       layout: b"IQ2F", u32 rows, u32 cols, u32 nbytes, payload, f32 x[cols], f32 y[rows]
  OUT/kernels.bin      payload + dequantized values for every weight type (tests/test_kernels.cpp)
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pack_sub4  # noqa: E402
import quants  # noqa: E402
from make_tiny_model import make_model, make_stats  # noqa: E402
from sub4_format import QType  # noqa: E402


def main(out: str) -> int:
    os.makedirs(out, exist_ok=True)
    model = os.path.join(out, "tiny_model")
    make_model(model)
    stats = os.path.join(out, "calib.npz")
    make_stats(stats)
    pack_sub4.main([model, "--out", os.path.join(out, "tiny.sub4"), "--stats", stats, "--prune-dead-experts",
                    "--mid-qtype", "iq2_p", "--ple-hot-mib", "1", "--vram-pin-mib", "1"])

    rng = np.random.default_rng(7)
    rows, cols = 300, 1024
    w = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    w[rng.integers(0, rows, 20), rng.integers(0, cols, 20)] *= 25  # a few outliers
    buf = quants.quantize_iq2_p(w, rng.random(cols).astype(np.float32))
    x = rng.standard_normal(cols).astype(np.float32)
    y = (quants.dequantize_iq2_p(buf, rows, cols).astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
    with open(os.path.join(out, "iq2p_gemv.bin"), "wb") as f:
        f.write(b"IQ2F" + struct.pack("<III", rows, cols, len(buf)))
        f.write(buf)
        f.write(x.tobytes())
        f.write(y.tobytes())

    with open(os.path.join(out, "kernels.bin"), "wb") as f:  # every weight type in the real expert / router shapes
        cases = [(q, r, c) for q in (QType.F32, QType.BF16, QType.Q8_0, QType.Q4_0, QType.Q3_0, QType.IQ2_P, QType.TQ1_8)
                 for r, c in ((512, 2048), (2048, 512), (37, 256))] + [(QType.Q4_0, 256, 8192), (QType.Q4_0, 8192, 256), (QType.Q8_0, 256, 8192), (QType.Q8_0, 8192, 256), (QType.F32, 1, 64)]
        f.write(b"S4KN" + struct.pack("<I", len(cases)))
        for q, r, c in cases:
            m = (rng.standard_normal((r, c)) * 0.02).astype(np.float32)
            b = quants.quantize(q, m)
            f.write(struct.pack("<4I", q, r, c, len(b)) + b + quants.dequantize(q, b, r, c).astype(np.float32).tobytes())
    with open(os.path.join(out, "kvq4.bin"), "wb") as f:  # KV rows: random, wide dynamic range, ties in |max|, zeros
        kv = rng.standard_normal((4096, 256)).astype(np.float32)
        kv[1024:2048] *= np.exp(rng.uniform(-18, 8, (1024, 1))).astype(np.float32)
        kv[2048:3072] = np.round(kv[2048:3072] * 4) / 4
        kv[3072:3080] = 0
        f.write(b"S4KV" + struct.pack("<2I", *kv.shape) + kv.tobytes() + quants.quantize_q4_0(kv))
    print(f"fixtures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
