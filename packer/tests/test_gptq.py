"""GPTQ error feedback (packer/gptq.py): stays on the format's grid, equals rounding without correlation, and lowers the
output error when the inputs are correlated. Skipped without torch."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

try:
    import torch
    import gptq
except ImportError:  # torch is optional for the packer
    torch = None


def had(x):
    n, h, shape = x.shape[-1], 1, x.shape
    while h < n:
        x = x.reshape(-1, n // (2 * h), 2, h)
        x = torch.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), 2)
        h *= 2
    return x.reshape(shape) / n ** 0.5


def rtn(W, kind, pal=None):
    """Plain rounding with the same scale rules (GPTQ with no feedback)."""
    E, R, C = W.shape
    Q = torch.zeros_like(W)
    for g in range(0, C, 32):
        x = W[..., g:g + 32]
        if kind == "iq2":
            if g % 256 == 0:
                d = gptq.iq2_d(W[..., g:g + 256])
            s = gptq.iq2_eff(x, d, pal)
            Q[..., g:g + 32] = gptq.pal_look(pal, gptq.pal_codes(torch.where(s > 0, x / s, torch.zeros_like(x)), pal)) * s
        else:
            s = gptq.int_scale(x, gptq.LEVELS[kind])
            Q[..., g:g + 32] = gptq.int_codes(x, s, gptq.LEVELS[kind]) * s
    return Q


@unittest.skipIf(torch is None, "torch is not installed")
class TestGptq(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.E, self.R, self.C, n = 2, 48, 512, 4096
        self.W = torch.randn(self.E, self.R, self.C, generator=g) * 0.02
        # inputs with a few strong directions and per-channel scales, as activations have
        mix = torch.randn(self.E, self.C, self.C, generator=g) * (torch.rand(self.E, 1, self.C, generator=g) ** 4)
        self.X = torch.randn(self.E, n, self.C, generator=g) @ mix + torch.randn(self.E, n, self.C, generator=g) * 0.1
        self.H = self.X.mT @ self.X
        self.pal = torch.tensor([[-0.75, -0.25, 0.25, 0.75]] * self.E)

    def out_err(self, Q):
        return float(((self.X @ (self.W - Q).mT) ** 2).sum() / (self.X @ self.W.mT).pow(2).sum())

    def test_on_grid_and_better(self):
        for kind in ("q4", "q3", "iq2", "q4+s", "iq2+s"):
            name = kind.split("+")[0]
            Q = gptq.gptq(self.W, self.H, kind, pal=self.pal)
            R = rtn(self.W, name, self.pal)
            self.assertLess(self.out_err(Q), 0.8 * self.out_err(R), kind)
            for g in range(0, self.C, 32):  # every 32 values of a row share one scale on the format's grid
                q = Q[..., g:g + 32]
                s = q.abs().amax(-1, keepdim=True)
                if name == "iq2":
                    u = torch.where(s > 0, q / (s / 0.75), torch.zeros_like(q))
                    near = (u[..., None] - self.pal[:, None, None, None, :]).abs().amin(-1)
                else:
                    lv = gptq.LEVELS[name]
                    u = torch.where(s > 0, q / s * lv, torch.zeros_like(q))  # the largest is level +-lv or lv - 1
                    near = torch.minimum((u - u.round()).abs(), (q / s * (lv - 1) - (q / s * (lv - 1)).round()).abs())
                self.assertLess(float(near.max()), 1e-3, f"{kind} block {g} not on a grid")

    def test_encode_matches_quants(self):
        """The chunk bytes decode (quants.py) to exactly the values GPTQ chose."""
        import quants
        from sub4_format import QType
        W = self.W.clone()
        W[0, 3, :256] = 0  # an all-zero block has scale 0
        for kind, qt in (("q8", QType.Q8_0), ("q4+s", QType.Q4_0), ("q3+s", QType.Q3_0), ("iq2+s", QType.IQ2_P), ("iq2", QType.IQ2_P)):
            Q, parts = gptq.gptq(W, self.H, kind, pal=self.pal, want_codes=True)
            self.assertTrue(torch.equal(Q, gptq.gptq(W, self.H, kind, pal=self.pal)), kind)
            for e, b in enumerate(gptq.encode(parts)):
                self.assertEqual(len(b), quants.quantized_bytes(qt, self.R, self.C), kind)
                back = torch.from_numpy(quants.dequantize(qt, b, self.R, self.C))
                self.assertLess(float((back - Q[e]).abs().max()), 1e-6 * float(Q[e].abs().max()), kind)

    def test_identity_hessian_is_rounding(self):
        eye = torch.eye(self.C).repeat(self.E, 1, 1)
        for kind in ("q4", "q3", "iq2"):
            Q = gptq.gptq(self.W, eye, kind, pal=self.pal)
            self.assertTrue(torch.allclose(Q, rtn(self.W, kind, self.pal), atol=1e-7), kind)

    def test_rotated_basis_and_few_tokens(self):
        Hr = had(had(self.H).mT).mT  # inputs H x for weights W H
        Q = had(gptq.gptq(had(self.W), Hr, "iq2", pal=self.pal))
        R = had(rtn(had(self.W), "iq2", self.pal))
        self.assertLess(self.out_err(Q), 0.8 * self.out_err(R))
        # an expert that saw no token: no feedback, plain rounding
        n = torch.tensor([0, 4096])
        Q0 = gptq.gptq(self.W, torch.zeros_like(self.H), "q4", n=n)
        self.assertTrue(torch.allclose(Q0, rtn(self.W, "q4"), atol=1e-7))


if __name__ == "__main__":
    unittest.main()
