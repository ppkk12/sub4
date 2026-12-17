#!/usr/bin/env python3
"""Make a tiny synthetic MoE checkpoint (+ fake calibration stats) for tests.

Same naming as the real model is expected to use: per-expert tensors for most layers,
fused [E, ...] expert tensors for the last layer, a per-layer PLE table, MTP and lm_head.

  python packer/make_tiny_model.py OUT_DIR [--stats OUT.npz]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib_stats import CalibStats  # noqa: E402
from safetensors_np import save_file  # noqa: E402

CFG = dict(num_hidden_layers=4, num_experts=16, num_experts_per_tok=4, hidden_size=256,
           moe_intermediate_size=256, vocab_size=1000, ple_rows=4096, ple_dim=64)


def make_model(out_dir: str, seed: int = 0, cfg: dict = CFG) -> dict:
    rng = np.random.default_rng(seed)
    L, E, H, I, V = (cfg["num_hidden_layers"], cfg["num_experts"], cfg["hidden_size"],
                     cfg["moe_intermediate_size"], cfg["vocab_size"])
    K, P = cfg["ple_rows"], cfg["ple_dim"]

    def w(*shape, scale=0.02):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    t: dict[str, np.ndarray] = {"model.embed_tokens.weight": w(V, H), "lm_head.weight": w(V, H),
                                "model.norm.weight": np.ones(H, np.float32)}
    for l in range(L):
        p = f"model.layers.{l}"
        t[f"{p}.input_layernorm.weight"] = np.ones(H, np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, np.float32)
        for n in ("q", "k", "v", "o"):
            t[f"{p}.self_attn.{n}_proj.weight"] = w(H, H)
        t[f"{p}.mlp.gate.weight"] = w(E, H)
        t[f"{p}.mlp.shared_expert.gate_proj.weight"] = w(I, H)
        t[f"{p}.mlp.shared_expert.up_proj.weight"] = w(I, H)
        t[f"{p}.mlp.shared_expert.down_proj.weight"] = w(H, I)
        t[f"{p}.mlp.shared_expert_gate.weight"] = w(1, H)
        if l == L - 1:  # fused layout [E, out, in]
            t[f"{p}.mlp.experts.gate_up_proj"] = w(E, 2 * I, H)
            t[f"{p}.mlp.experts.down_proj"] = w(E, H, I)
        else:
            for e in range(E):
                t[f"{p}.mlp.experts.{e}.gate_proj.weight"] = w(I, H)
                t[f"{p}.mlp.experts.{e}.up_proj.weight"] = w(I, H)
                t[f"{p}.mlp.experts.{e}.down_proj.weight"] = w(H, I)
        t[f"model.per_layer_embed.{l}.weight"] = w(K, P, scale=0.1)
    t["mtp.layers.0.mlp.down_proj.weight"] = w(H, I)
    t["mtp.layers.0.mlp.up_proj.weight"] = w(I, H)

    os.makedirs(out_dir, exist_ok=True)
    save_file(t, os.path.join(out_dir, "model.safetensors"))
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(cfg, model_type="sub4_tiny_moe"), f, indent=1)
    return t


# Architecture settings of the runnable Qwen4-like test model (same structure as the real config.json).
QWEN4_TINY = dict(
    num_attention_heads=4, num_key_value_heads=2, head_dim=64, hc_count=4, hc_lowrank=64,
    linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=32, linear_value_head_dim=32,
    linear_conv_kernel_dim=4, shared_expert_intermediate_size=256, output_gate_type="sigmoid",
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=32, indexer_compress_ratio=4,
    ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=128,
    ple_conv_kernel_size=4, ple_layer_ids=[2], eos_token_id=999, bos_token_id=999, hidden_act="silu",
    rms_norm_eps=1e-6, attention_bias=False, norm_topk_prob=True, seed=1234, max_position_embeddings=4096,
    rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25,
                         mrope_interleaved=True, mrope_section=[3, 3, 2]),
    layer_types=["linear_attention", "linear_attention", "full_attention", "full_attention"])

# Real Qwen4-35B-A3B widths with few layers / experts / vocab: exercises the production tensor shapes.
WIDE_CFG = dict(num_hidden_layers=3, num_experts=10, num_experts_per_tok=8, hidden_size=2048,
                moe_intermediate_size=512, vocab_size=4096, ple_rows=161280, ple_dim=128)
QWEN4_WIDE = dict(
    QWEN4_TINY, num_attention_heads=16, num_key_value_heads=2, head_dim=256, hc_lowrank=256,
    linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
    shared_expert_intermediate_size=512, indexer_n_heads=4, indexer_head_dim=128, indexer_budget=64,
    heads_per_ngram=8, ngram_vocab_size_base=10000, make_ngram_vocab_size_divisible_by=512,
    eos_token_id=4095, bos_token_id=4095,
    rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25,
                         mrope_interleaved=True, mrope_section=[11, 11, 10]),
    layer_types=["linear_attention", "linear_attention", "full_attention"])


def _is_prime(v: int) -> bool:
    return v > 1 and all(v % d for d in range(2, int(v ** 0.5) + 1))


def ngram_hash_buffers(vocab: int, arch: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(layer_multipliers, head vocab sizes, head offsets, padded rows) exactly as transformers derives them."""
    mask, gamma = (1 << 64) - 1, 0x9E3779B97F4A7C15

    def splitmix(v):
        v = (v + gamma) & mask
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        return v ^ (v >> 31)

    half = max(1, (((1 << 63) - 1) // vocab) // 2)
    mult = [2 * (splitmix((arch["seed"] + gamma * (i + 1)) & mask) % half) + 1 for i in range(arch["ngram_size"])]
    sizes, v = [], arch["ngram_vocab_size_base"] - 1
    for _ in range((arch["ngram_size"] - 1) * arch["heads_per_ngram"]):
        v += 1
        while not _is_prime(v):
            v += 1
        sizes.append(v)
    off = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    div = arch["make_ngram_vocab_size_divisible_by"]
    return (np.array(mult, np.int64), np.array(sizes, np.int64), off.astype(np.int64),
            -(-sum(sizes) // div) * div)


def make_qwen4_like(out_dir: str, seed: int = 0, cfg: dict = CFG, ple_shards: int = 4,
                    arch: dict = QWEN4_TINY) -> dict:
    """Small *runnable* checkpoint with the real Qwen4-35B-A3B layout: every text tensor has the name and shape
    rule of the real one, so transformers' Qwen4MoeForCausalLM loads it strictly (see ref_logits.py).
    Multimodal config with `text_config`, fused 3-D experts, hyper-connections, GDN, sparse attention with
    indexer, an N-gram PLE split into `ple_shards` row shards plus int64 hash buffers, a vision tower to
    skip, MTP tensors, and two safetensors shards with an index."""
    rng = np.random.default_rng(seed)
    L, E, H, I, V = (cfg["num_hidden_layers"], cfg["num_experts"], cfg["hidden_size"],
                     cfg["moe_intermediate_size"], cfg["vocab_size"])
    K, P = cfg["ple_rows"], cfg["ple_dim"]
    A = arch
    C, R, S = A["hc_count"], A["hc_lowrank"], A["shared_expert_intermediate_size"]
    mult, sizes, offs, rows = ngram_hash_buffers(V, A)
    assert rows == K and K % ple_shards == 0, (rows, K)
    ple_dim = P * len(sizes)

    def w(*shape, gain=1.0):  # unit-gain init, so activations stay O(1) and every nonlinearity matters
        return (rng.standard_normal(shape) * gain / np.sqrt(shape[-1])).astype(np.float32)

    def nrm(n, base=0.0):
        return (base + 0.1 * rng.standard_normal(n)).astype(np.float32)

    lm = "model.language_model"
    t: dict[str, np.ndarray] = {f"{lm}.embed_tokens.weight": rng.standard_normal((V, H)).astype(np.float32),
                                "lm_head.weight": w(V, H, gain=4.0)}

    def gated_residual(p, inject=True):
        t[f"{p}.hc_norm.weight"] = nrm(C * H)
        t[f"{p}.input_mix_weight_down.weight"] = w(R, C * H, gain=2.0)
        t[f"{p}.input_mix_weight_up.weight"] = w(C * H, R, gain=2.0)
        if inject:
            t[f"{p}.block_inject_weight.weight"] = w(C, C * H, gain=2.0)

    def attention(p):
        nh, nkv, hd = A["num_attention_heads"], A["num_key_value_heads"], A["head_dim"]
        t[f"{p}.q_proj.weight"] = w(nh * hd * 2, H)
        t[f"{p}.k_proj.weight"] = w(nkv * hd, H)
        t[f"{p}.v_proj.weight"] = w(nkv * hd, H)
        t[f"{p}.o_proj.weight"] = w(H, nh * hd, gain=2.0)
        t[f"{p}.q_norm.weight"], t[f"{p}.k_norm.weight"] = nrm(hd), nrm(hd)
        ih = A["indexer_head_dim"]
        t[f"{p}.indexer.index_qk_proj.weight"] = w((A["indexer_n_heads"] + A["indexer_kv_heads"]) * ih, H)
        t[f"{p}.indexer.q_layernorm.weight"], t[f"{p}.indexer.k_layernorm.weight"] = nrm(ih), nrm(ih)

    def moe(p):
        t[f"{p}.gate.weight"] = w(E, H, gain=1.5)
        t[f"{p}.shared_expert.gate_proj.weight"] = w(S, H)
        t[f"{p}.shared_expert.up_proj.weight"] = w(S, H)
        t[f"{p}.shared_expert.down_proj.weight"] = w(H, S, gain=1.5)
        t[f"{p}.shared_expert_gate.weight"] = w(1, H)
        t[f"{p}.experts.gate_up_proj"] = w(E, 2 * I, H)
        t[f"{p}.experts.down_proj"] = w(E, H, I, gain=1.5)

    gated_residual(f"{lm}.hyper_connection_mixer", inject=False)
    kd = A["linear_num_key_heads"] * A["linear_key_head_dim"]
    nv = A["linear_num_value_heads"]
    vd = nv * A["linear_value_head_dim"]
    for l in range(L):
        p = f"{lm}.layers.{l}"
        gated_residual(f"{p}.attn_hyper_connection")
        gated_residual(f"{p}.mlp_hyper_connection")
        if A["layer_types"][l] == "linear_attention":
            q = f"{p}.linear_attn"
            t[f"{q}.in_proj_qkv.weight"] = w(2 * kd + vd, H)
            t[f"{q}.in_proj_z.weight"] = w(vd, H)
            t[f"{q}.in_proj_a.weight"], t[f"{q}.in_proj_b.weight"] = w(nv, H), w(nv, H)
            t[f"{q}.out_proj.weight"] = w(H, vd, gain=2.0)
            t[f"{q}.conv1d.weight"] = w(2 * kd + vd, 1, A["linear_conv_kernel_dim"], gain=2.0)
            t[f"{q}.A_log"] = np.log(rng.uniform(0.01, 2.0, nv)).astype(np.float32)
            t[f"{q}.dt_bias"] = rng.uniform(-4.0, 0.0, nv).astype(np.float32)
            t[f"{q}.norm.weight"] = nrm(A["linear_value_head_dim"], base=1.0)
        else:
            attention(f"{p}.self_attn")
        moe(f"{p}.mlp")
    pe = f"{lm}.layers.{A['ple_layer_ids'][0] - 1}.ple"
    t[f"{pe}.key_proj.weight"] = w(C * H, ple_dim)
    t[f"{pe}.value_proj.weight"] = w(H, ple_dim)
    for n in ("norm_key", "norm_query", "norm_conv"):
        t[f"{pe}.{n}.weight"] = nrm(C * H)
    t[f"{pe}.conv1d.weight"] = w(C * H, 1, A["ple_conv_kernel_size"])
    t[f"{pe}.ple_embedding.layer_multipliers"] = mult
    t[f"{pe}.ple_embedding.ngram_heads_vocab_sizes"] = sizes
    t[f"{pe}.ple_embedding.ngram_heads_offsets"] = offs
    table = rng.standard_normal((K, P)).astype(np.float32)
    rs = K // ple_shards
    for s in range(ple_shards):
        t[f"{pe}.ple_embedding.ngram_embedding.shard_{s}.weight"] = table[s * rs:(s + 1) * rs]
    t["model.visual.patch_embed.proj.weight"] = w(64, 3 * 16 * 16)
    t["model.visual.blocks.0.attn.qkv.weight"] = w(3 * 64, 64)
    t["mtp.fc_hidden.weight"] = w(H, H)
    attention("mtp.layers.0.self_attn")
    moe("mtp.layers.0.mlp")

    os.makedirs(out_dir, exist_ok=True)
    names = list(t)
    half = len(names) // 2
    files = {"model-00001-of-00002.safetensors": names[:half], "model-00002-of-00002.safetensors": names[half:]}
    weight_map = {}
    for fn, ns in files.items():
        save_file({n: t[n] for n in ns}, os.path.join(out_dir, fn))
        weight_map.update({n: fn for n in ns})
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    text = {k: v for k, v in cfg.items() if k not in ("ple_rows", "ple_dim")}
    text.update(A, model_type="qwen4_moe_text", ple_embed_dim=ple_dim, split_ngram_parts=ple_shards)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
                   "text_config": text}, f, indent=1)
    t["__ple_table__"] = table
    return t


def make_stats(path: str, seed: int = 1, cfg: dict = CFG, dead: int = 3) -> CalibStats:
    """Zipf-like routing; the last `dead` experts of layer 0 are never routed to."""
    rng = np.random.default_rng(seed)
    L, E, H, k = cfg["num_hidden_layers"], cfg["num_experts"], cfg["hidden_size"], cfg["num_experts_per_tok"]
    s = CalibStats(L, E, H, cfg["ple_rows"])
    T = 4096
    s.tokens = T
    for l in range(L):
        n_live = E - dead if l == 0 else E
        p = 1.0 / np.arange(1, n_live + 1) ** 1.1
        p /= p.sum()
        perm = rng.permutation(n_live)
        idx = np.stack([rng.choice(n_live, size=k, replace=False, p=p) for _ in range(T)])
        idx = perm[idx]
        wts = rng.dirichlet(np.ones(k), size=T).astype(np.float32)
        x = rng.standard_normal((T, H)).astype(np.float32)
        s.add_routing(l, idx, wts, x)
        s.layer_delta[l] = T * (1.0 + 0.5 * (l == 0))
    keys = rng.zipf(1.3, size=200_000) - 1
    s.add_ple(keys)
    s.save(path)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--stats")
    ap.add_argument("--layout", choices=["classic", "qwen4"], default="classic")
    a = ap.parse_args()
    (make_qwen4_like if a.layout == "qwen4" else make_model)(a.out_dir)
    if a.stats:
        make_stats(a.stats)
    print("ok")
