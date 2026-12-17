#!/usr/bin/env python3
"""Models, packs and PyTorch reference logits for the engine's ctest logit tests (exit code 77 = skipped).

  tiny_f32.sub4   lossless F32 pack of the tiny Qwen4;  tiny_f32.bin: the original checkpoint in FP32 PyTorch
  tiny_mix.sub4   the default recipe: Q4_0 / Q3_0 / IQ2_P experts, rotated, and Q8_0 for some dense tensors
  tiny_v2.sub4    the earlier recipe: Q4_0 / Q3_0 / TQ1_8, not rotated, no Q8_0
  tiny_iq2.sub4   IQ2_P mid and cold tiers
  wide_mix.sub4   real Qwen4-35B-A3B tensor widths (hidden 2048, 16 heads, ...), 3 layers, default tiers
tiny_top_p.bin is tiny_mix.sub4 with adaptive top-K routing (top_p 0.7, at least 2 experts).
tiny_long.bin is a 2,222-token conversation on tiny_mix.sub4 (sparse attention picks 32 of ~2,200 tokens).
For the quantized packs the reference runs the same dequantized weights in FP32 PyTorch, so that only engine
errors show: NAME.bin with an FP32 KV cache (strict), NAME_kvq4.bin with keys / values rounded to Q4_0.
"""
from __future__ import annotations

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(out: str) -> int:
    try:
        import torch  # noqa: F401
        import transformers
        from transformers.models.qwen4_moe import modeling_qwen4_moe  # noqa: F401
    except ImportError as e:
        print(f"SKIP: the reference needs torch and transformers >= 5.27.1 ({e}); see packer/setup_ref_env.ps1")
        return 77
    import make_tiny_model as mk
    import pack_sub4
    import ref_logits
    print("transformers", transformers.__version__)
    os.makedirs(out, exist_ok=True)

    def p(*a):
        return os.path.join(out, *a)

    def pack(model, stats, name, *extra):
        assert pack_sub4.main([p(model), "--out", p(name + ".sub4"), "--stats", p(stats), "--ple-hot-mib", "1",
                               "--ple-hot-frac", "0.01", "--vram-pin-mib", "8", *extra]) in (0, None)

    def ref(model, name, *extra):
        for suffix, kv in (("", []), ("_kvq4", ["--kv-q4"])):
            if ref_logits.main([p(model), p(name + suffix + ".bin"), "--weights", "sub4", "--sub4", p(name + ".sub4"), *kv, *extra]):
                raise SystemExit(1)

    mk.make_qwen4_like(p("tiny"))
    mk.make_stats(p("tiny.npz"))
    pack("tiny", "tiny.npz", "tiny_f32", *[x for t in ("hot", "mid", "cold", "dense", "ple") for x in (f"--{t}-qtype", "f32")])
    if ref_logits.main([p("tiny"), p("tiny_f32.bin"), "--weights", "hf"]):
        raise SystemExit(1)
    pack("tiny", "tiny.npz", "tiny_mix")
    ref("tiny", "tiny_mix")
    if ref_logits.main([p("tiny"), p("tiny_top_p.bin"), "--weights", "sub4", "--sub4", p("tiny_mix.sub4"), "--top-p", "0.7", "--min-experts", "2"]):
        raise SystemExit(1)
    pack("tiny", "tiny.npz", "tiny_v2", "--cold-qtype", "tq1_8", "--no-rotate", "--no-search", "--dense8", "")
    ref("tiny", "tiny_v2")
    pack("tiny", "tiny.npz", "tiny_iq2", "--mid-qtype", "iq2_p", "--cold-qtype", "iq2_p")
    ref("tiny", "tiny_iq2")

    if ref_logits.main([p("tiny"), p("tiny_long.bin"), "--weights", "sub4", "--sub4", p("tiny_mix.sub4"), "--turns", "2100:16,90:16"]):
        raise SystemExit(1)

    mk.make_qwen4_like(p("wide"), cfg=mk.WIDE_CFG, arch=mk.QWEN4_WIDE)
    mk.make_stats(p("wide.npz"), cfg=mk.WIDE_CFG, dead=0)
    pack("wide", "wide.npz", "wide_mix")
    ref("wide", "wide_mix", "--turns", "50:12,21:10")
    shutil.rmtree(p("wide"))  # ~1 GB of FP32 weights that nothing needs any more
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
