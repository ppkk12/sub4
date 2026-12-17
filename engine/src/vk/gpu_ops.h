// Command streams ordered by timeline semaphores, and the forward-pass compute kernels.
#pragma once
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "vk/vk_context.h"

namespace sub4::vk {

// One queue + a ring of command buffers + one timeline semaphore. submit() returns the value that is
// signalled when the batch has finished; other streams (or the CPU) wait for (stream, value).
class Stream {
 public:
  struct Wait { const Stream* s; uint64_t value; };
  ~Stream();
  bool init(Context& ctx, VkQueue q, uint32_t family, std::string* err, uint32_t ring = 64);
  VkCommandBuffer begin();
  uint64_t submit(VkCommandBuffer cb, std::initializer_list<Wait> waits = {});
  void     wait(uint64_t value) const;  // CPU wait; throws on device loss / 60 s timeout
  bool     done(uint64_t value) const;
  uint64_t last() const { return next_; }

 private:
  Context*                     ctx_ = nullptr;
  VkQueue                      q_ = VK_NULL_HANDLE;
  VkCommandPool                pool_ = VK_NULL_HANDLE;
  VkSemaphore                  sem_ = VK_NULL_HANDLE;
  std::vector<VkCommandBuffer> cb_;
  std::vector<uint64_t>        cb_value_;
  size_t                       cur_ = 0;
  uint64_t                     next_ = 0;
};

enum class Op : uint32_t {
  GemmF32, GemmQ4, GemmQ3, GemmIQ2, GemmQ8, Norm,
  Silu, Mix, Inject, SwiGlu, HeadGate, Merge, Repeat, Add3, Copy2D, Rope,
  Conv, Gdn, KvStore, IdxKey, QsaSelect, Attn, PleGate, GdnReplay, Hadamard, Count
};

// y[t] = W x[list[t]]: weights wo (rows x cols), x at xo with stride xs, y at yo with stride ys, all in words.
struct GemmPC { uint32_t wo, xo, yo, rows, cols, xs, ys, list; };

struct KernelParams {
  uint32_t gdn_key_dim = 128;
  uint32_t attn_max_tokens = 2051;  // budget + unfinished group
  bool     kv_q4 = true;
  uint32_t hadamard_max = 2048;     // longest vector of Op::Hadamard
};

// GPU timestamps around every dispatch / copy, summed per label. While enabled each operation is fenced by
// barriers, so operations that normally overlap are serialized and the total is slightly higher than in a normal run.
class Profiler {
 public:
  struct Row { double ms = 0; uint64_t n = 0; };
  ~Profiler();
  bool init(Context& ctx, Stream& stream, std::string* err, uint32_t queries = 65536);
  bool on() const { return pool_ != VK_NULL_HANDLE; }
  void begin(VkCommandBuffer cb, std::string label);
  void end(VkCommandBuffer cb);
  void collect();  // call when every recorded command buffer has finished
  const std::map<std::string, Row>& rows() const { return rows_; }
  void clear() { rows_.clear(); }

 private:
  Context*                   ctx_ = nullptr;
  Stream*                    st_ = nullptr;
  VkQueryPool                pool_ = VK_NULL_HANDLE;
  uint32_t                   cap_ = 0;
  std::vector<std::string>   labels_;
  std::map<std::string, Row> rows_;
  void reset();
};

// All kernels share one descriptor set layout: 0 weights, 1 scratch, 2 state, 3 host-written inputs.
class Kernels {
 public:
  ~Kernels();
  bool init(Context& ctx, const KernelParams& p, std::string* err);
  VkDescriptorSet make_set(const Buffer& w, const Buffer& scratch, const Buffer& state, const Buffer& host);
  void dispatch(VkCommandBuffer cb, Op op, VkDescriptorSet set, const void* push, uint32_t push_bytes, uint32_t gx,
                uint32_t gy = 1, bool team = false) const;
  // dispatch over n invocations / with typed push constants
  template <class PC> void run(VkCommandBuffer cb, Op op, VkDescriptorSet set, const PC& pc, uint32_t gx, uint32_t gy = 1) const {
    static_assert(sizeof(PC) <= 128);
    dispatch(cb, op, set, &pc, sizeof(PC), gx, gy);
  }
  static void barrier(VkCommandBuffer cb);  // compute+transfer -> compute+transfer+host
  void set_profiler(Profiler* p) { prof_ = p; }
  static constexpr uint32_t kLocal = 64;
  void gemm(VkCommandBuffer cb, Op op, VkDescriptorSet set, const GemmPC& pc, uint32_t tokens) const;
  static uint32_t groups(uint32_t n) { return (n + kLocal - 1) / kLocal; }

 private:
  Context*              ctx_ = nullptr;
  uint32_t              gemm_rows_ = 16;       // rows per workgroup (one pass of all its subgroups)
  uint32_t              team_rows_ = 4;        // the same in team mode
  uint32_t              team_max_rows_ = 1024;  // matrices up to this many rows use team mode
  Profiler*             prof_ = nullptr;
  VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
  VkPipelineLayout      layout_ = VK_NULL_HANDLE;
  VkDescriptorPool      pool_ = VK_NULL_HANDLE;
  VkPipeline            pipe_[static_cast<size_t>(Op::Count)] = {}, team_[5] = {};
};

}  // namespace sub4::vk
