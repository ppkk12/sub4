#include "model/model_config.h"

namespace sub4 {

bool ModelConfig::from_meta(const Json& meta, ModelConfig& c, std::string* err) {
  const Json& root = meta["config"];
  const Json& t = root["text_config"].is_null() ? root : root["text_config"];
  auto u = [&](const char* k, double d = 0) { return static_cast<uint32_t>(t.number(k, d)); };
  // Defaults are those of transformers' Qwen4MoeTextConfig.
  c.hidden = u("hidden_size");
  c.layers = u("num_hidden_layers");
  c.vocab = u("vocab_size");
  c.heads = u("num_attention_heads");
  c.kv_heads = u("num_key_value_heads");
  c.head_dim = u("head_dim", c.heads ? c.hidden / c.heads : 0);
  c.experts = u("num_experts");
  c.active = u("num_experts_per_tok");
  c.moe_inter = u("moe_intermediate_size");
  c.shared_inter = u("shared_expert_intermediate_size", c.moe_inter);
  c.hc = u("hc_count", 4);
  c.hc_rank = u("hc_lowrank", 320);
  c.gdn_kheads = u("linear_num_key_heads", 16);
  c.gdn_vheads = u("linear_num_value_heads", 32);
  c.gdn_kdim = u("linear_key_head_dim", 128);
  c.gdn_vdim = u("linear_value_head_dim", 128);
  c.gdn_conv = u("linear_conv_kernel_dim", 4);
  c.ix_heads = u("indexer_n_heads", 4);
  c.ix_dim = u("indexer_head_dim", 256);
  c.ix_budget = u("indexer_budget", 2048);
  c.ix_ratio = u("indexer_compress_ratio", 4);
  c.ngram = u("ngram_size", 3);
  c.heads_per_ngram = u("heads_per_ngram", 8);
  c.ple_dim = u("ple_embed_dim", c.hidden);
  c.ple_conv = u("ple_conv_kernel_size", 4);
  c.eps = static_cast<float>(t.number("rms_norm_eps", 1e-6));
  c.norm_topk = t.number("norm_topk_prob", 1) != 0;
  const Json& rope = t["rope_parameters"].is_null() ? t["rope_scaling"] : t["rope_parameters"];
  c.rope_theta = rope.number("rope_theta", t.number("rope_theta", 1e7));
  c.rot_dim = static_cast<uint32_t>(c.head_dim * rope.number("partial_rotary_factor", t.number("partial_rotary_factor", 1.0)));
  const Json& eos = t["eos_token_id"];
  c.eos = static_cast<int32_t>(eos.type == Json::Arr && !eos.arr.empty() ? eos.arr[0].num : eos.num);
  for (const Json& l : t["ple_layer_ids"].arr) c.ple_layers.push_back(static_cast<uint32_t>(l.num) - 1);  // 1-based in HF
  for (const Json& l : t["layer_types"].arr) c.is_full.push_back(l.str != "linear_attention");
  const std::string act = t.string("output_gate_type", t.string("hidden_act", "silu"));
  c.gate_silu = act == "silu";

  auto bad = [&](const std::string& m) { if (err) *err = "unsupported model config: " + m; return false; };
  if (!c.hidden || !c.layers || !c.experts || !c.active || !c.heads || !c.kv_heads) return bad("missing MoE / attention sizes");
  if (c.is_full.empty())
    for (uint32_t l = 0; l < c.layers; ++l) c.is_full.push_back((l + 1) % 4 == 0);
  if (c.is_full.size() != c.layers) return bad("layer_types length");
  if (act != "silu" && act != "sigmoid") return bad("output_gate_type " + act);
  if (t.string("hidden_act", "silu") != "silu") return bad("hidden_act");
  if (t.number("attention_bias", 0) != 0) return bad("attention_bias");
  if (rope.string("rope_type", "default") != "default") return bad("rope_type");
  if (t.number("indexer_kv_heads", 1) != 1) return bad("indexer_kv_heads");
  if (c.head_dim % 64) return bad("head_dim must be a multiple of 64 (Q4_0 KV rows)");
  if (c.ix_budget % c.ix_ratio || c.ix_dim % 4 || c.gdn_kdim % 4 || c.rot_dim % 2 || c.rot_dim > c.ix_dim) return bad("indexer / GDN dims");
  if (c.ple_layers.size() > 1) return bad("more than one PLE layer");
  return true;
}

}  // namespace sub4
