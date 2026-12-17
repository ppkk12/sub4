"""Quantizers for the .sub4 format (numpy only).

All quantizers take a 2-D float32 array W[rows, cols] (HF layout: [out, in]) and
return bytes. Dequantizers return float32 W'. Formats:

Q4_0  (ggml compatible) block 32: f16 d, 16 B nibbles; x = (q - 8) * d       4.5 bpw
Q8_0  block 32: f16 d, 32 signed bytes; x = q * d                           8.5 bpw
Q3_0  block 32: f16 d, 12 B of 3-bit codes (little-endian bit stream);
      x = (q - 4) * d                                                       3.5 bpw
IQ2_P block 256 (8 sub-blocks of 32), SoA over the whole tensor:
      [palette f32 x4][codes u32 x n/16][subscales u32 x nb][d f16 x nb, padded to 4 B]
      x = d * (s + 1) / 16 * palette[code]                                  ~2.19 bpw
      The palette is a multiple of small integers (i * max / 127), so engines can multiply in integers exactly.
TQ1_8 block 256: f16 d, u32 subscales (8 x 4 bit), 52 B of trits (5 per byte, base 3);
      x = d * (s + 1) / 16 * t, t in {-1, 0, 1}                             ~1.81 bpw
"""
from __future__ import annotations

import numpy as np

from sub4_format import Flag, QType

QK4_0 = 32
QK3_0 = 32
QK_IQ2 = 256
QK_TQ1 = 256
SUB = 32  # sub-block size for IQ2_P / TQ1_8

TQ1_TRIT_BYTES = 52  # ceil(256 / 5)
TQ1_BLOCK_BYTES = 2 + 4 + TQ1_TRIT_BYTES  # 58


def _as2d(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    if w.ndim == 1:
        w = w[None, :]
    if w.ndim != 2:
        raise ValueError(f"expected 2-D, got {w.shape}")
    return np.ascontiguousarray(w)


def bytes_per_row(qtype: int, cols: int) -> int:
    """Bytes for one row (only meaningful for AoS formats)."""
    if qtype in (QType.F32, QType.U32):
        return cols * 4
    if qtype == QType.I64:
        return cols * 8
    if qtype in (QType.F16, QType.BF16):
        return cols * 2
    if qtype == QType.Q4_0:
        return cols // QK4_0 * 18
    if qtype == QType.Q3_0:
        return cols // QK3_0 * 14
    if qtype == QType.Q8_0:
        return cols // 32 * 34
    if qtype == QType.TQ1_8:
        return cols // QK_TQ1 * TQ1_BLOCK_BYTES
    raise ValueError(f"no per-row size for qtype {qtype}")


def quantized_bytes(qtype: int, rows: int, cols: int) -> int:
    n = rows * cols
    if qtype == QType.IQ2_P:
        nb = n // QK_IQ2
        return 16 + (n // 16) * 4 + nb * 4 + ((nb * 2 + 3) // 4) * 4
    return rows * bytes_per_row(qtype, cols)


def supports(qtype: int, cols: int) -> bool:
    if qtype in (QType.F32, QType.F16, QType.BF16):
        return True
    if qtype in (QType.Q8_0, QType.Q4_0, QType.Q3_0):
        return cols % 32 == 0
    if qtype in (QType.IQ2_P, QType.TQ1_8):
        return cols % 256 == 0
    return False


# ------------------------------------------------------------------ helpers
def _signed_absmax(blocks: np.ndarray) -> np.ndarray:
    """Value with the largest magnitude (sign kept) per row of `blocks`."""
    idx = np.argmax(np.abs(blocks), axis=-1)
    return np.take_along_axis(blocks, idx[..., None], axis=-1)[..., 0]


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding) >> 16).astype(np.uint16)


def hadamard(w: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform of the last axis (its own inverse); the length must be a power of two.
    Rotating the input side spreads outliers over all columns, which low-bit blocks store much better."""
    w = np.array(w, dtype=np.float32)
    n, h, shape = w.shape[-1], 1, w.shape
    assert n & (n - 1) == 0, n
    while h < n:
        v = w.reshape(-1, n // (2 * h), 2, h)
        a, b = v[:, :, 0] + v[:, :, 1], v[:, :, 0] - v[:, :, 1]
        v[:, :, 0], v[:, :, 1] = a, b
        h *= 2
    return w.reshape(shape) * np.float32(1 / np.sqrt(n))


# ------------------------------------------------------------------ Q8_0, and the scale search for Q4_0 / Q3_0
def quantize_q8_0(w: np.ndarray) -> bytes:
    w = _as2d(w)
    b = w.reshape(-1, 32)
    d = (_signed_absmax(b) / -128.0).astype(np.float32)
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    q = np.clip(np.trunc(b * inv[:, None] + 128.5), 0, 255).astype(np.int16) - 128
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.astype(np.int8).view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(buf: bytes, rows: int, cols: int) -> np.ndarray:
    a = np.frombuffer(buf, dtype=np.uint8, count=rows * cols // 32 * 34).reshape(-1, 34)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)
    return (a[:, 2:].view(np.int8).astype(np.float32) * d).reshape(rows, cols)


def _search_scale(w: np.ndarray, levels: int, col_importance: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Best (d f16, codes 0 .. 2 levels - 1) per block of 32 over 24 starting scales, each refined by least squares."""
    b = w.reshape(-1, 32)
    n = b.shape[0]
    d_out, q_out = np.zeros(n, np.float16), np.full((n, 32), levels, np.uint8)
    imp = None if col_importance is None else np.ascontiguousarray(
        np.broadcast_to(np.asarray(col_importance, np.float32)[None, :], w.shape)).reshape(-1, 32)
    step = 4096  # stays in the L2 cache
    for i in range(0, n, step):
        x = b[i:i + step]
        iw = np.ones_like(x) if imp is None else imp[i:i + step]
        d0 = (_signed_absmax(x) / -levels).astype(np.float32)
        wx = iw * x
        xx = (wx * x).sum(1)
        best = np.full(x.shape[0], np.inf, np.float32)
        for sign in (1.0, -1.0):
            for f in np.linspace(0.5, 1.05, 12):
                d = d0 * np.float32(f * sign)
                inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
                c = np.clip(np.trunc(x * inv[:, None] + (levels + 0.5)), 0, 2 * levels - 1) - levels
                num, den = (wx * c).sum(1), (iw * c * c).sum(1)
                s = np.divide(num, den, out=np.zeros_like(num), where=den > 0).astype(np.float16)
                sf = s.astype(np.float32)
                err = xx - 2 * sf * num + sf * sf * den
                k = np.flatnonzero(err < best)
                best[k] = err[k]
                d_out[i + k] = s[k]
                q_out[i + k] = (c[k] + levels).astype(np.uint8)
    return d_out, q_out


# ------------------------------------------------------------------ Q4_0
def quantize_q4_0(w: np.ndarray, search: bool = False, col_importance: np.ndarray | None = None) -> bytes:
    w = _as2d(w)
    rows, cols = w.shape
    assert cols % QK4_0 == 0
    b = w.reshape(-1, QK4_0)
    mx = _signed_absmax(b)
    d = (mx / -8.0).astype(np.float32)
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    q = np.clip(np.trunc(b * inv[:, None] + 8.5), 0, 15).astype(np.uint8)
    if search:
        d, q = _search_scale(w, 8, col_importance)
    qs = q[:, :16] | (q[:, 16:] << 4)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs
    return out.tobytes()


def dequantize_q4_0(buf: bytes, rows: int, cols: int) -> np.ndarray:
    a = np.frombuffer(buf, dtype=np.uint8, count=rows * cols // 32 * 18).reshape(-1, 18)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    qs = a[:, 2:]
    q = np.concatenate([qs & 15, qs >> 4], axis=1).astype(np.float32) - 8.0
    return (q * d[:, None]).reshape(rows, cols)


# ------------------------------------------------------------------ Q3_0
def quantize_q3_0(w: np.ndarray, search: bool = False, col_importance: np.ndarray | None = None) -> bytes:
    w = _as2d(w)
    assert w.shape[1] % QK3_0 == 0
    b = w.reshape(-1, QK3_0)
    mx = _signed_absmax(b)
    d = (mx / -4.0).astype(np.float32)
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    q = np.clip(np.trunc(b * inv[:, None] + 4.5), 0, 7).astype(np.uint8)
    if search:
        d, q = _search_scale(w, 4, col_importance)
    bits = ((q[:, :, None] >> np.arange(3, dtype=np.uint8)) & 1).reshape(-1, 96)
    packed = np.packbits(bits, axis=1, bitorder="little")  # (nb, 12)
    out = np.empty((b.shape[0], 14), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequantize_q3_0(buf: bytes, rows: int, cols: int) -> np.ndarray:
    a = np.frombuffer(buf, dtype=np.uint8, count=rows * cols // 32 * 14).reshape(-1, 14)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    bits = np.unpackbits(a[:, 2:], axis=1, bitorder="little").reshape(-1, 32, 3)
    q = (bits * np.array([1, 2, 4], dtype=np.uint8)).sum(axis=2).astype(np.float32) - 4.0
    return (q * d[:, None]).reshape(rows, cols)


# ------------------------------------------------------------------ shared block-scale logic
def _block_scales(absvals_sub: np.ndarray):
    """absvals_sub: (nb, 8) per-sub-block magnitudes -> (d f16-rounded, s 0..15, eff scale)."""
    d = absvals_sub.max(axis=1).astype(np.float32)
    d = d.astype(np.float16).astype(np.float32)
    ratio = np.divide(absvals_sub, d[:, None], out=np.zeros_like(absvals_sub), where=d[:, None] > 0)
    return d, ratio


# ------------------------------------------------------------------ IQ2_P
def _lloyd_1d(x: np.ndarray, wts: np.ndarray, k: int = 4, iters: int = 12) -> np.ndarray:
    c = np.array([-0.75, -0.25, 0.25, 0.75], dtype=np.float64)[:k]
    if x.size > 2_000_000:  # subsample for speed, deterministic
        sel = np.random.default_rng(0).choice(x.size, 2_000_000, replace=False)
        x, wts = x[sel], wts[sel]
    x = x.astype(np.float64)
    wts = wts.astype(np.float64)
    for _ in range(iters):
        edges = (c[1:] + c[:-1]) / 2
        idx = np.searchsorted(edges, x)
        sw = np.bincount(idx, weights=wts, minlength=k)
        sx = np.bincount(idx, weights=wts * x, minlength=k)
        newc = np.where(sw > 0, sx / np.maximum(sw, 1e-30), c)
        if np.allclose(newc, c, atol=1e-7):
            c = newc
            break
        c = np.sort(newc)
    return c.astype(np.float32)


def snap_palette(p: np.ndarray) -> np.ndarray:
    """Multiples of max / 127 (at most 0.4 % of the largest value away)."""
    k = np.abs(p).max() / 127
    return np.sort((np.rint(p / k) * k).astype(np.float32)) if k > 0 else p


def quantize_iq2_p(w: np.ndarray, col_importance: np.ndarray | None = None) -> bytes:
    """col_importance: optional (cols,) weights (e.g. imatrix: mean x^2 of the input)."""
    w = _as2d(w)
    rows, cols = w.shape
    assert cols % QK_IQ2 == 0
    n = rows * cols
    nb = n // QK_IQ2
    sub = np.abs(w.reshape(nb, 8, SUB)).max(axis=2)              # (nb, 8)
    d, ratio = _block_scales(sub)
    s = np.clip(np.ceil(ratio * 16.0) - 1, 0, 15).astype(np.uint32)  # eff >= sub max
    eff = d[:, None] * (s.astype(np.float32) + 1.0) / 16.0           # (nb, 8)
    xb = w.reshape(nb, 8, SUB)
    u = np.divide(xb, eff[:, :, None], out=np.zeros_like(xb), where=eff[:, :, None] > 0)
    u = np.clip(u, -1.0, 1.0)
    if col_importance is not None:
        imp = np.broadcast_to(np.asarray(col_importance, np.float32)[None, :], (rows, cols))
        wts = (imp.reshape(nb, 8, SUB) * eff[:, :, None] ** 2).ravel()
    else:
        wts = np.broadcast_to(eff[:, :, None] ** 2, xb.shape).ravel()
    pal = snap_palette(_lloyd_1d(u.ravel(), wts))
    edges = (pal[1:] + pal[:-1]) / 2
    code = np.searchsorted(edges, u.ravel()).astype(np.uint32)       # (n,)
    words = (code.reshape(-1, 16) << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1, dtype=np.uint64)
    words = words.astype(np.uint32)
    subs = (s << (4 * np.arange(8, dtype=np.uint32))).sum(axis=1, dtype=np.uint64).astype(np.uint32)
    dh = d.astype(np.float16).view(np.uint8)
    dpad = np.zeros(((nb * 2 + 3) // 4) * 4, dtype=np.uint8)
    dpad[: nb * 2] = dh
    return pal.astype(np.float32).tobytes() + words.tobytes() + subs.tobytes() + dpad.tobytes()


def split_iq2_p(buf: bytes, rows: int, cols: int):
    n = rows * cols
    nb = n // QK_IQ2
    o = 0
    pal = np.frombuffer(buf, np.float32, 4, o); o += 16
    words = np.frombuffer(buf, np.uint32, n // 16, o); o += n // 16 * 4
    subs = np.frombuffer(buf, np.uint32, nb, o); o += nb * 4
    d = np.frombuffer(buf, np.float16, nb, o).astype(np.float32)
    return pal, words, subs, d


def dequantize_iq2_p(buf: bytes, rows: int, cols: int) -> np.ndarray:
    pal, words, subs, d = split_iq2_p(buf, rows, cols)
    nb = d.size
    code = (words[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    s = (subs[:, None] >> (4 * np.arange(8, dtype=np.uint32))) & 15
    eff = d[:, None] * (s.astype(np.float32) + 1.0) / 16.0
    v = pal[code.reshape(nb, 8, SUB)] * eff[:, :, None]
    return v.reshape(rows, cols).astype(np.float32)


# ------------------------------------------------------------------ TQ1_8
_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)


def quantize_tq1_8(w: np.ndarray) -> bytes:
    w = _as2d(w)
    rows, cols = w.shape
    assert cols % QK_TQ1 == 0
    nb = rows * cols // QK_TQ1
    xb = w.reshape(nb, 8, SUB)
    a = np.abs(xb)
    thr = 0.7 * a.mean(axis=2, keepdims=True)                    # TWN threshold
    t = np.where(a > thr, np.sign(xb), 0).astype(np.int8)
    nz = (t != 0).sum(axis=2)
    alpha = np.divide((a * (t != 0)).sum(axis=2), nz, out=np.zeros(nz.shape, np.float32), where=nz > 0)
    d, ratio = _block_scales(alpha.astype(np.float32))
    s = np.clip(np.rint(ratio * 16.0) - 1, 0, 15).astype(np.uint32)
    trits = (t.reshape(nb, 256) + 1).astype(np.uint16)
    trits = np.concatenate([trits, np.ones((nb, 4), np.uint16)], axis=1).reshape(nb, 52, 5)
    packed = (trits * _POW3).sum(axis=2).astype(np.uint8)       # < 243
    subs = (s << (4 * np.arange(8, dtype=np.uint32))).sum(axis=1, dtype=np.uint64).astype(np.uint32)
    out = np.empty((nb, TQ1_BLOCK_BYTES), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:6] = subs.view(np.uint8).reshape(-1, 4)
    out[:, 6:] = packed
    return out.tobytes()


def dequantize_tq1_8(buf: bytes, rows: int, cols: int) -> np.ndarray:
    nb = rows * cols // QK_TQ1
    a = np.frombuffer(buf, np.uint8, nb * TQ1_BLOCK_BYTES).reshape(nb, TQ1_BLOCK_BYTES)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    subs = a[:, 2:6].copy().view(np.uint32)[:, 0]
    p = a[:, 6:].astype(np.uint16)
    trits = (p[:, :, None] // _POW3) % 3                        # (nb, 52, 5)
    t = trits.reshape(nb, 260)[:, :256].astype(np.float32) - 1.0
    s = (subs[:, None] >> (4 * np.arange(8, dtype=np.uint32))) & 15
    eff = d[:, None] * (s.astype(np.float32) + 1.0) / 16.0
    return (t.reshape(nb, 8, SUB) * eff[:, :, None]).reshape(rows, cols)


# ------------------------------------------------------------------ dispatch
def quantize(qtype: int, w: np.ndarray, col_importance: np.ndarray | None = None, search: bool = False) -> bytes:
    w = _as2d(w)
    if qtype == QType.F32:
        return w.astype(np.float32).tobytes()
    if qtype == QType.F16:
        return w.astype(np.float16).tobytes()
    if qtype == QType.BF16:
        return f32_to_bf16(w).tobytes()
    if qtype == QType.Q4_0:
        return quantize_q4_0(w, search, col_importance)
    if qtype == QType.Q8_0:
        return quantize_q8_0(w)
    if qtype == QType.Q3_0:
        return quantize_q3_0(w, search, col_importance)
    if qtype == QType.IQ2_P:
        return quantize_iq2_p(w, col_importance)
    if qtype == QType.TQ1_8:
        return quantize_tq1_8(w)
    raise ValueError(f"unsupported qtype {qtype}")


def restore(qtype: int, flags: int, buf: bytes, rows: int, cols: int) -> np.ndarray:
    """The weights a chunk stands for: dequantized, and rotated back if it was stored rotated."""
    w = dequantize(qtype, buf, rows, cols)
    return hadamard(w) if flags & Flag.HADAMARD else w


def dequantize(qtype: int, buf: bytes, rows: int, cols: int) -> np.ndarray:
    if qtype == QType.F32:
        return np.frombuffer(buf, np.float32, rows * cols).reshape(rows, cols).copy()
    if qtype == QType.F16:
        return np.frombuffer(buf, np.float16, rows * cols).reshape(rows, cols).astype(np.float32)
    if qtype == QType.BF16:
        return bf16_to_f32(np.frombuffer(buf, np.uint16, rows * cols)).reshape(rows, cols)
    if qtype == QType.Q8_0:
        return dequantize_q8_0(buf, rows, cols)
    if qtype == QType.Q4_0:
        return dequantize_q4_0(buf, rows, cols)
    if qtype == QType.Q3_0:
        return dequantize_q3_0(buf, rows, cols)
    if qtype == QType.IQ2_P:
        return dequantize_iq2_p(buf, rows, cols)
    if qtype == QType.TQ1_8:
        return dequantize_tq1_8(buf, rows, cols)
    raise ValueError(f"unsupported qtype {qtype}")
