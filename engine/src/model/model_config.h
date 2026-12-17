// Model hyper-parameters, read from meta.config of the .sub4 file (never hard-coded).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "util/json.h"

namespace sub4 {

struct ModelConfig {
  uint32_t hidden = 0, layers = 0, vocab = 0, heads = 0, kv_heads = 0, head_dim = 0;
  uint32_t experts = 0, active = 0, moe_inter = 0, shared_inter = 0;
  uint32_t hc = 4, hc_rank = 0;
  uint32_t gdn_kheads = 0, gdn_vheads = 0, gdn_kdim = 0, gdn_vdim = 0, gdn_conv = 4;
  uint32_t ix_heads = 4, ix_dim = 0, ix_budget = 0, ix_ratio = 4;
  uint32_t ngram = 3, heads_per_ngram = 8, ple_dim = 0, ple_conv = 4;
  std::vector<uint32_t> ple_layers;  // 0-based
  std::vector<uint8_t>  is_full;     // per layer: sparse full attention (1) or GDN (0)
  float    eps = 1e-6f;
  double   rope_theta = 1e7;
  uint32_t rot_dim = 0;
  int32_t  eos = -1;
  bool     norm_topk = true, gate_silu = false;

  static bool from_meta(const Json& meta, ModelConfig& out, std::string* err);
};

}  // namespace sub4
