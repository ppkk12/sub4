// All VRAM of the engine, allocated once at start-up inside the 3,584 MiB budget:
//   2 Ping-Pong layer slots | state (KV + GDN + conv) | scratch | hot-expert pool (pinned + LFU slots)
// Nothing is allocated from DEVICE_LOCAL memory afterwards, and assert_budget() re-checks
// VK_EXT_memory_budget while the engine runs.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vk/gpu_ops.h"

namespace sub4::vk {

struct VramPlan {
  uint64_t slot_bytes = 0;     // largest layer's common weights (x2)
  uint64_t state_bytes = 0;
  uint64_t scratch_bytes = 0;
  uint64_t host_bytes = 0;     // host-written input buffer (not VRAM on a discrete GPU)
  uint64_t expert_budget = 2300ull << 20;
  uint64_t reserve = 64ull << 20;  // kept free below the limit / heap budget
  uint64_t block_bytes = 256ull << 20;
};

struct ExpertRegion { uint32_t block = 0; uint32_t word = 0; };

class VramPool {
 public:
  ~VramPool();
  bool init(Context& ctx, Kernels& k, const VramPlan& plan, std::string* err);

  // Bump-allocates from the expert pool; false when it is full.
  bool alloc_expert(uint64_t bytes, ExpertRegion& out);
  uint64_t expert_capacity() const { return expert_cap_; }
  uint64_t expert_left() const;

  Buffer&         slot(uint32_t i) { return slot_[i & 1]; }
  VkDescriptorSet slot_set(uint32_t i) const { return slot_set_[i & 1]; }
  Buffer&         block(uint32_t i) { return blocks_[i].buf; }
  VkDescriptorSet block_set(uint32_t i) const { return blocks_[i].set; }
  Buffer&         state() { return state_; }
  Buffer&         scratch() { return scratch_; }
  Buffer&         host() { return host_; }
  uint32_t*       host_u32() { return static_cast<uint32_t*>(host_.mapped); }
  float*          host_f32() { return static_cast<float*>(host_.mapped); }
  void            assert_budget(const char* where) const { ctx_->assert_vram_budget(where); }
  std::string     report() const;

 private:
  struct Block { Buffer buf; VkDescriptorSet set = VK_NULL_HANDLE; uint64_t used = 0; };
  Context*           ctx_ = nullptr;
  Buffer             slot_[2], state_, scratch_, host_;
  VkDescriptorSet    slot_set_[2] = {};
  std::vector<Block> blocks_;
  uint64_t           expert_cap_ = 0;
};

// Two-slot rotation over the common weights of all layers. The weights live in host memory in their GPU
// layout; while the compute queue works on layer N in slot N%2, layer N+1 is DMA-copied into the other slot.
//   transfer(N+1) waits for compute(N-1)  -- the previous user of that slot
//   compute(N+1)  waits for transfer(N+1)
class PingPong {
 public:
  ~PingPong();
  bool init(Context& ctx, VramPool& pool, Stream& transfer, Stream& compute, uint32_t n_layers, std::string* err);
  // Host staging for one layer; fill it, then it is immutable.
  uint32_t* alloc_layer(uint32_t layer, uint64_t bytes, std::string* err);

  // Direct mode for integrated GPUs, where a slot copy would only move weights from system RAM to system RAM: the
  // kernels read the staging buffers in place and the rotation is off. Call after VramPool::init and all alloc_layer.
  void use_direct(Kernels& k);
  bool direct() const { return !direct_.empty(); }
  void set_profiler(Profiler* p) { prof_ = p; }  // only when transfers run on the compute family
  void prefetch(uint32_t layer);               // no-op if it is already resident or on its way
  Stream::Wait ready(uint32_t layer);          // prefetches if needed; pass the result to compute submit
  void used(uint32_t layer, uint64_t compute_value) { busy_[layer & 1] = compute_value; }
  VkDescriptorSet set(uint32_t layer) const { return direct() ? direct_[layer] : pool_->slot_set(layer); }

  uint64_t host_bytes() const { return host_bytes_; }
  uint64_t dma_bytes() const { return dma_bytes_; }
  uint64_t dma_copies() const { return dma_copies_; }

 private:
  Profiler* prof_ = nullptr;
  Context*            ctx_ = nullptr;
  VramPool*           pool_ = nullptr;
  Stream*             xfer_ = nullptr;
  Stream*             comp_ = nullptr;
  std::vector<Buffer> host_;
  std::vector<VkDescriptorSet> direct_;
  uint32_t            resident_[2] = {UINT32_MAX, UINT32_MAX};
  uint64_t            ready_[2] = {}, busy_[2] = {};
  uint64_t            host_bytes_ = 0, dma_bytes_ = 0, dma_copies_ = 0;
};

}  // namespace sub4::vk
