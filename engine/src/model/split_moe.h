// Hybrid GPU/CPU Split-MoE with a one-layer-lookahead router.
//
//   run()            exact routing for layer N on the CPU (router weights are ~80 MiB of RAM), then
//     GPU part       experts resident in VRAM (pinned hot set + LFU slots) run on the compute queue
//     CPU part       every other expert runs on AVX2 threads from the RAM cache / Direct I/O; its weights never
//                    cross PCIe, only the summed output vector does
//   predict(N+1)     routes layer N's hidden state with layer N+1's router and starts disk reads and VRAM DMA
//                    early. Predictions only move data: results never depend on them.
#pragma once
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cpu/cpu_kernels.h"
#include "io/expert_cache.h"
#include "model/model_config.h"
#include "util/thread_pool.h"
#include "vk/vram_pool.h"

namespace sub4 {

struct MoeOptions {
  uint64_t ram_expert_bytes = UINT64_MAX;  // upper limit; the engine lowers it to what the RAM allows
  uint64_t ram_expert_max = 0;             // what the cache may grow to while running (set by the engine)
  bool     lookahead = true;
  bool     verify_crc = true;
  bool     cpu_int16 = true;          // false: float CPU kernels, for strict comparison with the reference
  uint32_t max_dma_per_layer = 2;     // LFU admissions started per layer step
  float    ram_half_life = 8;         // RAM cache: an expert's use count halves every so many tokens
  float    lookahead_margin = 0.5f;   // read ahead only experts whose logit beats the first rejected one by this much
  uint32_t decay_tokens = 512;        // VRAM cache (copies cost more): halve its counters this often
  float    lfu_factor = 1.25f, lfu_margin = 1.0f;  // evict only if freq(new) >= freq(old) * factor + margin
  // Both of these change the model's output. top_p < 1: keep a token's best experts until their share of the top-K
  // weight reaches top_p (at least min_active), skip the rest. The kept weights are not
  // rescaled: that costs far more accuracy (perplexity +5.7% instead of +0.8% at 0.88). cache_bias: added to the router logits of experts whose
  // weights are already in memory, for the choice only; results then depend on the cache and so on disk timing.
  float    top_p = 1.0f, cache_bias = 0.0f;
  uint32_t min_active = 4;
  std::string trace;                  // append the routing of every (layer, token) to this file, see SplitMoe::trace
  bool     lock_ram = false;          // keep the RAM cache in physical memory
  int64_t  max_pinned = -1;           // tests: cap the pinned set to exercise the LFU path
};

struct MoeStats {
  uint64_t routed = 0;            // (token, expert) pairs
  uint64_t skipped = 0;           // pairs dropped by top_p (not counted in routed)
  uint64_t biased = 0;            // pairs chosen only because of cache_bias
  uint64_t gpu_pinned = 0, gpu_lfu = 0, cpu_ram = 0, cpu_disk = 0;
  uint64_t dma_experts = 0, dma_bytes = 0, lfu_evictions = 0;
  uint64_t predicted = 0, predicted_hit = 0;  // predicted (token, expert) pairs, and how many were then used
  double   cpu_ms = 0, disk_wait_ms = 0;
  double   route_ms = 0, predict_ms = 0, submit_ms = 0;        // exact routing, lookahead, recording GPU experts
  double   gate_up_ms = 0, act_ms = 0, down_ms = 0, sum_ms = 0;  // parts of the CPU experts
};

struct MoeLayout {                // word offsets shared with the engine
  uint32_t a_x = 0;               // scratch: expert input [t][hidden]
  uint32_t a_h = 0;               // scratch: the same after the Hadamard transform, for experts stored rotated
  uint32_t a_g = 0, a_u = 0, a_m = 0, a_d = 0;  // scratch: per pair gate / up / product / output
  uint32_t h_pairs = 0;           // host: token index per pair
  uint32_t h_tab = 0, h_wgt = 0;  // host: [t][k] pair index and weight
  uint32_t h_cpu = 0;             // host: CPU experts' weighted sum [t][hidden]
};

class SplitMoe {
 public:
  SplitMoe(const Sub4File& f, const ModelConfig& c, const MoeOptions& o, ThreadPool& tp);
  ~SplitMoe();
  bool init(vk::Context& ctx, vk::VramPool& pool, vk::Kernels& k, vk::Stream& compute, vk::Stream& transfer,
            const MoeLayout& lay, uint32_t max_tokens, std::string* err);

  struct Result { bool has_gpu = false, has_cpu = false; };
  // x: T x hidden on the host (same values as scratch a_x). Submits the GPU experts, starts the prefetch for
  // layer + 1, computes the CPU experts and fills the host tables the merge kernel reads.
  Result run(uint32_t layer, const float* x, uint32_t T);

  const MoeStats& stats() const { return st_; }
  void            reset_stats() { st_ = {}; }
  uint64_t        ram_bytes() const;
  uint32_t        pinned() const { return n_pinned_; }
  uint32_t        lfu_slots() const { return static_cast<uint32_t>(lfu_.size()); }
  const io::ExpertCache& cache() const { return *cache_; }
  io::ExpertCache&       cache() { return *cache_; }

 private:
  using Uses = std::vector<std::pair<uint32_t, float>>;    // (token, routing weight)
  struct VramSlot { vk::ExpertRegion at; int64_t expert = -1; uint64_t ready = 0, busy = 0; };
  struct Gpu { int32_t slot = -1; bool pinned = false; };  // index into pins_ or lfu_
  uint32_t id(uint32_t l, uint32_t e) const { return l * c_.experts + e; }
  void     router_logits(uint32_t layer, const float* x, uint32_t T);
  void     top_k(uint32_t layer, float* logits, uint32_t T, std::vector<uint32_t>& idx, std::vector<float>& w, bool count);
  void     predict(uint32_t layer, uint32_t T);
  void     write_gpu_layout(uint32_t e, const uint8_t* payload, uint32_t* dst) const;
  uint64_t gpu_bytes(uint32_t e) const;
  bool     admit(uint32_t e);
  void     trace(uint32_t layer, uint32_t T);
  void     cpu_experts(const std::vector<uint32_t>& ids, const std::vector<const Uses*>& use, const std::vector<size_t>& first, const float* x,
                       const std::function<void()>& side);

  const Sub4File&                  f_;
  const ModelConfig&               c_;
  MoeOptions                       o_;
  ThreadPool&                      tp_;
  vk::Context*                     ctx_ = nullptr;
  vk::VramPool*                    pool_ = nullptr;
  vk::Kernels*                     k_ = nullptr;
  vk::Stream*                      comp_ = nullptr;
  vk::Stream*                      xfer_ = nullptr;
  MoeLayout                        lay_;
  std::vector<io::ExpertEntry>     ex_;
  std::vector<float>               freq_, recent_;  // use counts: slow decay for VRAM, fast for the RAM cache
  std::vector<io::AlignedBuffer>   router_;
  std::vector<QType>               router_q_;
  std::unique_ptr<io::ExpertCache> cache_;
  std::vector<VramSlot>            pins_, lfu_;
  std::vector<Gpu>                 gpu_;
  struct Staging { vk::Buffer buf; uint64_t value = 0; };
  std::vector<Staging>             staging_;
  size_t                           next_staging_ = 0;
  uint32_t                         n_pinned_ = 0, since_decay_ = 0;
  std::vector<uint32_t>            pred_idx_;
  uint32_t                         pred_layer_ = UINT32_MAX, pred_T_ = 0;
  std::vector<float>               tmp_g_, tmp_u_, tmp_d_, cpu_out_, logits_;  // logits_: [this layer, next layer][t][expert]
  std::vector<cpu::X16>            x16_, h16_, m16_;  // expert inputs per token (as is / Hadamard-rotated), per pair
  std::FILE*                       trace_ = nullptr;
  MoeStats                         st_;
};

}  // namespace sub4
