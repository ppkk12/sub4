"""Runs modal_calibrate.Collector on a tiny random Qwen3-MoE (CPU). Skipped without torch/transformers/modal."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

try:
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    import modal_calibrate
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "torch / transformers / modal not installed")
class TestCollector(unittest.TestCase):
    def test_counts_on_tiny_qwen3_moe(self):
        torch.manual_seed(0)
        cfg = Qwen3MoeConfig(vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                             num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                             num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=True,
                             max_position_embeddings=128)
        model = Qwen3MoeForCausalLM(cfg).eval()
        from tensor_map import DEFAULT_RULES
        col = modal_calibrate.Collector(model, next(p for p, k in DEFAULT_RULES if k == "PLE"))
        ids = torch.randint(0, 128, (2, 10))
        mask = torch.ones(2, 10, dtype=torch.long)
        mask[1, 7:] = 0  # padding must be ignored
        col.mask = mask.reshape(-1).bool()
        col.tokens += int(col.mask.sum())
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        s = col.to_stats()
        self.assertEqual(s.tokens, 17)
        self.assertEqual(s.counts.shape, (3, 8))
        for l in range(3):
            self.assertEqual(int(s.counts[l].sum()), 17 * 2)          # every real token picks k experts
            self.assertAlmostEqual(float(s.gate_sum[l].sum()), 17.0, places=4)  # normalized top-k weights
            self.assertGreater(s.layer_delta[l], 0)
        self.assertTrue((s.imatrix_in >= 0).all())
        self.assertGreater(float(s.imatrix_in.sum()), 0)


if __name__ == "__main__":
    unittest.main()
