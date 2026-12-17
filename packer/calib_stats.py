"""Calibration statistics shared by modal_calibrate.py (producer) and pack_sub4.py (consumer).

Stored as a single .npz:
  counts        int64   [L, E]     how many tokens routed to (layer, expert) in the top-k
  gate_sum      float64 [L, E]     sum of the (renormalized) routing weight
  imatrix_in    float32 [L, E, H]  sum over routed tokens of x^2 (input of the expert, = MoE input)
  layer_delta   float64 [L]        sum over tokens of ||h_out - h_in|| / ||h_in|| (layer importance)
  ple_counts    int64   [K]        how often each PLE key was looked up (K = PLE rows)
  tokens        int64   []         number of tokens seen
"""
from __future__ import annotations

import numpy as np


class CalibStats:
    def __init__(self, n_layers: int, n_experts: int, hidden: int, ple_rows: int = 0):
        self.counts = np.zeros((n_layers, n_experts), np.int64)
        self.gate_sum = np.zeros((n_layers, n_experts), np.float64)
        self.imatrix_in = np.zeros((n_layers, n_experts, hidden), np.float32)
        self.layer_delta = np.zeros((n_layers,), np.float64)
        self.ple_counts = np.zeros((ple_rows,), np.int64)
        self.tokens = 0

    # -- producer side (numpy inputs; the torch side converts per batch) --
    def add_routing(self, layer: int, topk_idx: np.ndarray, topk_w: np.ndarray, x: np.ndarray | None = None):
        """topk_idx/topk_w: [T, k]; x: [T, H] expert input (for imatrix)."""
        idx = topk_idx.reshape(-1)
        np.add.at(self.counts[layer], idx, 1)
        np.add.at(self.gate_sum[layer], idx, topk_w.reshape(-1).astype(np.float64))
        if x is not None:
            x2 = (x.astype(np.float32) ** 2)
            k = topk_idx.shape[1]
            np.add.at(self.imatrix_in[layer], idx, np.repeat(x2, k, axis=0))

    def add_ple(self, keys: np.ndarray):
        keys = keys.reshape(-1)
        keys = keys[(keys >= 0) & (keys < self.ple_counts.size)]
        self.ple_counts += np.bincount(keys, minlength=self.ple_counts.size)

    # -- io --
    def save(self, path: str) -> None:
        np.savez_compressed(path, counts=self.counts, gate_sum=self.gate_sum, imatrix_in=self.imatrix_in,
                            layer_delta=self.layer_delta, ple_counts=self.ple_counts,
                            tokens=np.int64(self.tokens))

    @classmethod
    def load(cls, path: str) -> "CalibStats":
        z = np.load(path)
        L, E = z["counts"].shape
        H = z["imatrix_in"].shape[2]
        s = cls(L, E, H, z["ple_counts"].size)
        s.counts, s.gate_sum, s.imatrix_in = z["counts"], z["gate_sum"], z["imatrix_in"]
        s.layer_delta, s.ple_counts, s.tokens = z["layer_delta"], z["ple_counts"], int(z["tokens"])
        return s

    # -- consumer side --
    def expert_importance(self, layer_weighting: bool = True) -> np.ndarray:
        """[L, E] score used for tiering: share of routing mass, scaled by layer importance."""
        tok = max(self.tokens, 1)
        score = self.gate_sum / tok
        if layer_weighting and self.layer_delta.sum() > 0:
            ld = self.layer_delta / self.layer_delta.mean()
            score = score * np.sqrt(ld)[:, None]
        return score

    def mean_imatrix(self, layer: int, expert: int) -> np.ndarray | None:
        c = self.counts[layer, expert]
        if c == 0:
            return None
        return self.imatrix_in[layer, expert] / c

    def hot_ple_keys(self, frac: float = 0.05) -> np.ndarray:
        """Top `frac` of the keys by frequency (only keys that were seen)."""
        seen = np.flatnonzero(self.ple_counts)
        n = min(seen.size, int(np.ceil(self.ple_counts.size * frac)))
        order = seen[np.argsort(-self.ple_counts[seen], kind="stable")]
        return order[:n]
