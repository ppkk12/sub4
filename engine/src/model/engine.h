// Qwen4 MoE forward pass: 2-layer Ping-Pong streaming + GDN + sparse attention + PLE + Split-MoE.
//
// One step (T <= batch new tokens), per layer N:
//   transfer queue : common weights of layer N+1 -> the idle slot
//   compute queue  : merge experts of N-1 -> [PLE] -> hyper-connection -> attention / GDN -> hyper-connection
//                    -> shared expert -> copy the MoE input to the host
//   SplitMoe::run  : GPU experts (compute queue) and CPU experts (AVX2) side by side
// The embedding rows come from disk / RAM and lm_head runs on the CPU.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "format/sub4_reader.h"
#include "io/direct_io.h"
#include "io/job_limits.h"
#include "model/model_config.h"
#include "model/split_moe.h"
#include "util/thread_pool.h"
#include "vk/vram_pool.h"

namespace sub4 {

struct EngineOptions {
  uint32_t   ctx = 32768;
  uint32_t   batch = 32;                        // most tokens per forward step (prefill)
  uint64_t   vram_limit = vk::kVramBudgetBytes;
  bool       scale_vram = false;                // discrete GPU with more memory: raise vram_limit to what Windows grants
  uint64_t   ram_budget = io::kRamBudgetBytes;  // most the process may commit, see io::ram_budget_for
  bool       adapt = false;                     // resize the expert cache while running as the free RAM changes
  static constexpr uint64_t kAuto = UINT64_MAX;
  uint64_t   vram_experts = kAuto;              // auto: 2,300 MiB on a discrete GPU, none on an integrated one, where
                                                // the same RAM serves more experts in the adaptive RAM cache
  int        ple_hot = -1;                      // keep the hot PLE rows in RAM: 1 / 0, -1 = only if no expert is displaced
  uint32_t   max_draft = 3;                     // longest speculative tail rewind() can drop (costs a little VRAM)
  bool       kv_q4 = true;                      // false: FP32 KV cache, for reference tests only
  unsigned   threads = 0;
  uint32_t   io_depth = 64;
  int        direct_weights = -1;               // read layer weights in place: 1 / 0, -1 = on integrated GPUs only
  bool       profile = false;                   // GPU time per kernel (serializes the GPU work a little)
  // Physical RAM to leave free. The expert caches shrink to keep it: once Windows starts paging, its 4 KiB reads
  // saturate the SSD and expert reads take 10-20 times longer, which costs far more than a smaller cache.
  uint64_t   free_ram = 512ull << 20;
  bool       verify_crc = true;                 // CRC32 of everything loaded at start-up
  MoeOptions moe;
};

struct EngineStats {
  uint64_t tokens = 0, steps = 0;
  double   total_ms = 0, io_ms = 0, gpu_wait_ms = 0, moe_ms = 0, head_ms = 0;
};

class Engine {
 public:
  Engine() = default;
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  bool open(const std::wstring& path, const EngineOptions& opt, std::string* err);
  // Appends n tokens to the conversation. Writes the logits of every token (all = true: n x vocab) or only of
  // the last one (vocab floats). Throws std::runtime_error on I/O or device errors.
  void eval(const int32_t* tokens, size_t n, float* logits, bool all = false);
  void reset();
  // Takes back the last n tokens of the latest eval(), which must have had at most max_draft + 1 tokens and n fewer
  // than it had. Cheap: recurrent states are rebuilt from saved updates, the KV cache is simply overwritten later.
  void rewind(uint32_t n);
  uint32_t max_draft() const { return opt_.max_draft; }
  uint32_t ctx() const { return opt_.ctx; }

  uint32_t            position() const { return pos_; }
  const ModelConfig&  config() const { return cfg_; }
  const EngineStats&  stats() const { return st_; }
  const MoeStats&     moe_stats() const { return moe_->stats(); }
  void                reset_stats() { st_ = {}; moe_->reset_stats(); prof_.clear(); }
  const vk::Profiler& profiler() const { return prof_; }
  bool                resize_expert_cache(uint64_t bytes) { return moe_->cache().resize(bytes); }  // between evals
  const EngineOptions& options() const { return opt_; }
  std::string         memory_report() const;
  const vk::Context&  context() const { return ctx_; }
  const vk::PingPong& ping_pong() const { return *pp_; }
  const SplitMoe&     moe() const { return *moe_; }
  const io::IoStats*  ple_io() const { return ple_ ? &ple_->stats() : nullptr; }

 private:
  struct Mat { uint32_t wo = 0, rows = 0, cols = 0; vk::Op op = vk::Op::GemmF32; };
  struct Hc { uint32_t norm = 0; Mat down, up, inj; };
  struct LayerW {
    Hc       attn, mlp;
    Mat      qkv, z, ga, gb, gout;            // GDN
    uint32_t conv = 0, alog = 0, dt = 0, gnorm = 0;
    Mat      q, k, v, o, ix;                  // sparse attention + indexer
    uint32_t qn = 0, kn = 0, ixq = 0, ixk = 0;
    Mat      sg, su, sd, sgate;               // shared expert
    Mat      pk, pv;                          // PLE
    uint32_t pnk = 0, pnq = 0, pnc = 0, pconv = 0;
    uint32_t st0 = 0, st1 = 0, st2 = 0, st3 = 0;  // state: GDN S, conv | K, V, index keys, index tail
    uint32_t ple_state = 0;
    // Saved by steps of at most max_draft + 1 tokens. rb_h: [history | this step] of the conv / index / PLE inputs
    uint32_t rb_s = 0, rb_k = 0, rb_dec = 0, rb_del = 0, rb_h = 0, rb_ple = 0;
  };

  bool load_common(std::string* err);
  bool load_tables(std::string* err);
  void plan_memory();
  void adapt_memory();
  void step(const int32_t* ids, uint32_t T, float* logits, bool all);
  void ple_vectors(const int32_t* ids, uint32_t T, float* out);
  void rope_table(uint32_t T, float* out) const;

  // recording helpers; `set` selects the weight slot
  void gemm(VkCommandBuffer cb, VkDescriptorSet set, const Mat& m, uint32_t x, uint32_t y, uint32_t T) const;
  void rms(VkCommandBuffer cb, VkDescriptorSet set, uint32_t w, uint32_t wmod, uint32_t x, uint32_t y, uint32_t n, uint32_t gpt,
           uint32_t T, uint32_t xs = 0, uint32_t ts = 0) const;
  void elem(VkCommandBuffer cb, VkDescriptorSet set, vk::Op op, uint32_t x, uint32_t y, uint32_t z, uint32_t u, uint32_t n,
            uint32_t d0 = 0, uint32_t d1 = 0, uint32_t d2 = 0, uint32_t d3 = 0, uint32_t d4 = 0, float f = 1.0f) const;
  void copy(VkCommandBuffer cb, const vk::Buffer& src, uint32_t so, const vk::Buffer& dst, uint32_t d, uint32_t words) const;
  void hyper(VkCommandBuffer cb, VkDescriptorSet set, const Hc& h, uint32_t inj_out, uint32_t T) const;
  void merge(VkCommandBuffer cb, VkDescriptorSet set, const SplitMoe::Result& r, uint32_t T) const;
  void rec_ple(VkCommandBuffer cb, VkDescriptorSet set, const LayerW& w, uint32_t T);
  void rec_gdn(VkCommandBuffer cb, VkDescriptorSet set, const LayerW& w, uint32_t T);
  void rec_attn(VkCommandBuffer cb, VkDescriptorSet set, const LayerW& w, uint32_t T);

  // Destruction order matters: members below ctx_ release Vulkan objects first.
  EngineOptions                  opt_;
  Sub4File                       file_;
  ModelConfig                    cfg_;
  Json                           ple_meta_;
  vk::Context                    ctx_;
  vk::Kernels                    kern_;
  mutable vk::Profiler           prof_;  // outlives the streams that write its queries
  vk::Stream                     compute_, transfer_;
  vk::VramPool                   pool_;
  std::unique_ptr<vk::PingPong>  pp_;
  std::unique_ptr<ThreadPool>    tp_;
  std::unique_ptr<SplitMoe>      moe_;
  vk::Buffer                     readback_;
  std::vector<LayerW>            lw_;   // layers + 1: the last entry is the final hyper-connection mixer (attn.*)
  std::unique_ptr<io::PleLookup> embed_, ple_;
  const ChunkEntry*              embed_c_ = nullptr;
  const ChunkEntry*              head_c_ = nullptr;
  const ChunkEntry*              ple_c_ = nullptr;
  io::AlignedBuffer              head_;
  std::vector<int64_t>           ng_mult_, ng_size_, ng_off_;
  std::vector<int32_t>           hist_;       // the last ngram-1 token ids
  std::vector<int32_t>           undo_;       // hist_ and the tokens of the latest step, if it can be rewound
  uint32_t                       pos_ = 0, adapt_in_ = 0;
  uint64_t                       slot_bytes_ = 0, ram_tables_ = 0;

  struct { // scratch arena (word offsets)
    uint32_t hs, n, lr, lr2, up, inj_a, inj_m, mix, out;
    uint32_t qkvh, conv, gq, gk, z, ga, gb, go, gn;
    uint32_t q, k, v, qn, kn, qr, kr, ao, ag, ixqk, ixh, ixn, ixr, score, list;
    uint32_t sg, su, sm, so, sgate, eg, eu, em, ed, eh;
    uint32_t pe, pk, pkn, pq, pv, gv, gvh, pc;
    uint32_t words;
  } a_{};
  struct { uint32_t rope, emb, ple, words; } h_{};
  MoeLayout   ml_;
  uint32_t    state_words_ = 0;
  EngineStats st_;
};

}  // namespace sub4
