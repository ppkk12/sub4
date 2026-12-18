"""GPTQ (LDLQ) error feedback for the Sub4 block formats, batched over experts (torch).

The weights are quantized one input column at a time, in order. The rounding error of each column is spread over the
columns not yet quantized, weighted by the inverse input covariance (the "Hessian" H = sum x x^T of the inputs this
matrix sees), so that the output error ||X (W - Q)^T|| is what gets minimized instead of ||W - Q||. Formats and file
sizes stay the same: only the codes and scales change.

Scales follow the plain quantizers of compare_quality.py, but are decided from the weights as they are when their
block is reached (after the feedback from earlier columns):
  q4 / q3     a signed fp16 scale per 32 values, codes -8..7 / -4..3                      (Q4_0 / Q3_0)
  q8 / q6     the same scheme with codes -128..127 / -32..31                                (Q8_0 / what-if)
  iq2         per 256 values an fp16 d, per 32 a 4-bit subscale, a 4-value palette per tensor (IQ2_P)
"search" (+s) picks each scale by least squares with the diagonal of H as weights.
"""
from __future__ import annotations

import torch

LEVELS = {"q8": 128, "q6": 32, "q4": 8, "q3": 4}
# Damping (relative to the mean of diag H). The coarse 4-value grid of IQ2_P amplifies the feedback: with 0.01 it was
# worse than plain rounding on correlated test inputs, with 0.1 it is 22% better (tests/test_gptq.py).
DAMP = {"q8": 0.01, "q6": 0.01, "q4": 0.01, "q3": 0.01, "iq2": 0.1}


def f16(x):
    return x.to(torch.float16).to(torch.float32)


def int_scale(x, levels, imp=None, search=False):
    """x [E, R, 32] -> signed scale [E, R, 1] such that the value is clamp(round(x / s), -levels, levels - 1) * s."""
    mx = x.gather(-1, x.abs().argmax(-1, keepdim=True))
    s = f16(mx / -levels)
    if not search:
        return s
    w = torch.ones_like(x) if imp is None else imp.expand_as(x)
    best, out = int_err(x, s, levels, w), s
    for sign in (1.0, -1.0):
        for f in torch.linspace(0.5, 1.05, 12).tolist():
            c = int_codes(x, s * f * sign, levels)
            num, den = (w * x * c).sum(-1, keepdim=True), (w * c * c).sum(-1, keepdim=True)
            t = f16(torch.where(den > 0, num / den.clamp(min=1e-30), torch.zeros_like(den)))
            e = int_err(x, t, levels, w)
            take = e < best
            best, out = torch.where(take, e, best), torch.where(take, t, out)
    return out


def int_codes(x, s, levels):
    inv = torch.where(s != 0, 1 / s, torch.zeros_like(s))
    return torch.floor(x * inv + 0.5).clamp(-levels, levels - 1)


def int_err(x, s, levels, w):
    return (w * (x - int_codes(x, s, levels) * s) ** 2).sum(-1, keepdim=True)


def pal_codes(u, pal):
    """Nearest of the 4 sorted palette values. u [E, ...], pal [E, 4]."""
    shape = (pal.shape[0],) + (1,) * (u.dim() - 1)
    e = (pal[:, 1:] + pal[:, :-1]) / 2
    return (u > e[:, 0].view(shape)).long() + (u > e[:, 1].view(shape)) + (u > e[:, 2].view(shape))


def pal_look(pal, c):
    E = pal.shape[0]
    return pal.gather(1, c.reshape(E, -1)).reshape(c.shape)


def iq2_d(x):
    """x [E, R, 256] -> block scale d [E, R, 1] = fp16 of the largest |value| (the largest sub-block maximum)."""
    return f16(x.abs().amax(-1, keepdim=True))


def iq2_eff(x, d, pal, imp=None, search=False):
    """x [E, R, 32] -> d * (s + 1) / 16 [E, R, 1] for the 4-bit subscale s of this sub-block."""
    ratio = torch.where(d > 0, x.abs().amax(-1, keepdim=True) / d, torch.zeros_like(d))
    eff = d * ((torch.ceil(ratio * 16) - 1).clamp(0, 15) + 1) / 16
    if not search:
        return eff
    w = torch.ones_like(x) if imp is None else imp.expand_as(x)
    best = torch.full_like(d, float("inf"))
    for s in range(16):
        t = d * (s + 1) / 16
        y = pal_look(pal, pal_codes(torch.where(t > 0, x / t, torch.zeros_like(x)), pal)) * t
        e = (w * (x - y) ** 2).sum(-1, keepdim=True)
        eff = torch.where(e < best, t, eff)
        best = torch.minimum(best, e)
    return eff


def prepare(H, n=None, damp=0.01, few=64.0):
    """Upper Cholesky factor of H^-1 after damping, and diag H (used as weights by the scale search).

    H [E, C, C] summed over the tokens, n [E] token counts. Few tokens give a poor H, so the damping grows as few / n:
    with no token at all this is plain rounding (H = I)."""
    E, C, _ = H.shape
    H = H.clone()
    diag = H.diagonal(dim1=1, dim2=2)
    dead = diag <= 0
    seen = (~dead).sum(-1).clamp(min=1)
    mean = torch.where(dead, 0, diag).sum(-1) / seen
    none = mean <= 0 if n is None else (n <= 0) | (mean <= 0)
    H[none] = torch.eye(C, device=H.device)  # nothing seen: plain rounding
    mean = torch.where(none, 1.0, mean)
    # an input that was always zero here may still be nonzero elsewhere: keep its weight, quantize it plainly
    H.diagonal(dim1=1, dim2=2).add_(dead.float() * mean[:, None])
    lam = torch.full_like(mean, damp) if n is None else damp + few / n.to(mean).clamp(min=1)
    H = H / mean[:, None, None] + torch.eye(C, device=H.device) * lam[:, None, None]
    for _ in range(4):  # rare near-singular cases: more damping
        L, info = torch.linalg.cholesky_ex(H)
        if not info.any():
            break
        H.diagonal(dim1=1, dim2=2).add_(0.1 * (info > 0).float()[:, None])
    U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    return U, H.diagonal(dim1=1, dim2=2)


def gptq(W, H, kind, n=None, pal=None, want_codes=False):
    """W [E, R, C] (in the basis H belongs to), H [E, C, C] -> quantized values [E, R, C] in the same basis.

    kind: q8 | q6 | q4 | q3 | iq2, optionally "+s". pal [E, 4] is required for iq2 (the palette stays fixed).
    want_codes: return (values, parts), where parts is what encode() needs to write the chunks."""
    name, *opt = kind.split("+")
    search = "s" in opt
    E, R, C = W.shape
    assert C % 32 == 0 and (name != "iq2" or (C % 256 == 0 and pal is not None))
    U, hd = prepare(H.float(), n, DAMP[name])
    W = W.float().clone()
    Q = torch.zeros_like(W)
    codes = torch.zeros(E, R, C, dtype=torch.int8, device=W.device) if want_codes else None
    scales, blocks = [], []  # per 32 values: scale (int formats) or effective scale (iq2); per 256: d (iq2)
    B = 256 if name == "iq2" else 128
    for b0 in range(0, C, B):
        b1 = min(b0 + B, C)
        Wb = W[..., b0:b1].clone()
        Err = torch.zeros_like(Wb)
        Ub = U[:, b0:b1, b0:b1]
        for g0 in range(0, b1 - b0, 32):
            imp = hd[:, None, b0 + g0:b0 + g0 + 32]
            x = Wb[..., g0:g0 + 32]
            if name == "iq2":
                if g0 % 256 == 0:
                    d = iq2_d(Wb[..., g0:g0 + 256])
                    blocks.append(d)
                s = iq2_eff(x, d, pal, imp, search)
            else:
                s = int_scale(x, LEVELS[name], imp, search)
            scales.append(s)
            for j in range(g0, g0 + 32):
                w = Wb[..., j:j + 1]
                if name == "iq2":
                    c = pal_codes(torch.where(s > 0, w / s, torch.zeros_like(w)), pal)
                    q = pal_look(pal, c) * s
                else:
                    c = int_codes(w, s, LEVELS[name])
                    q = c * s
                if want_codes:
                    codes[..., b0 + j:b0 + j + 1] = c.to(torch.int8)
                Q[..., b0 + j:b0 + j + 1] = q
                e = (w - q) / Ub[:, j, j][:, None, None]
                Wb[..., j + 1:] -= e * Ub[:, j:j + 1, j + 1:]
                Err[..., j:j + 1] = e
        if b1 < C:
            W[..., b1:] -= Err @ U[:, b0:b1, b1:]
    if want_codes:
        return Q, dict(name=name, codes=codes, scale=torch.cat(scales, -1), d=torch.cat(blocks, -1) if blocks else None, pal=pal)
    return Q


def encode(parts):
    """The chunk bytes of every expert, in the layouts of quants.py. Returns a list of E byte strings."""
    name, c = parts["name"], parts["codes"]
    E, R, C = c.shape
    u8 = lambda x: x.contiguous().view(torch.uint8)
    if name == "iq2":
        nb = R * C // 256
        c = c.reshape(E, -1, 16).long()
        words = (c << (2 * torch.arange(16, device=c.device))).sum(-1)
        d = parts["d"].reshape(E, nb, 1)
        s = torch.where(d > 0, torch.round(parts["scale"].reshape(E, nb, 8) / d * 16) - 1, torch.zeros_like(d)).long().clamp(0, 15)
        subs = (s << (4 * torch.arange(8, device=c.device))).sum(-1)
        u32 = lambda x: torch.where(x >= 2**31, x - 2**32, x).to(torch.int32)
        dh = torch.zeros(E, (nb + 1) // 2 * 2, dtype=torch.float16, device=c.device)
        dh[:, :nb] = d[..., 0].to(torch.float16)
        out = torch.cat([u8(parts["pal"].float()), u8(u32(words)), u8(u32(subs)), u8(dh)], 1)
    else:
        levels = LEVELS[name]
        b = c.reshape(E, -1, 32)
        head = u8(parts["scale"].reshape(E, -1, 1).to(torch.float16))
        if name == "q8":
            body = u8(b)
        else:
            q = (b.to(torch.int16) + levels).to(torch.uint8)
            if name == "q4":
                body = q[..., :16] | (q[..., 16:] << 4)
            elif name == "q3":
                bits = ((q[..., None] >> torch.arange(3, device=q.device)) & 1).reshape(E, -1, 12, 8)
                body = (bits << torch.arange(8, device=q.device)).sum(-1).to(torch.uint8)
            else:
                raise ValueError(f"{name} has no chunk format")
        out = torch.cat([head, body], -1).reshape(E, -1)
    return [x.tobytes() for x in out.cpu().numpy()]
