#include "vk/vram_pool.h"

#include <algorithm>
#include <cstdio>

namespace sub4::vk {
namespace { constexpr uint64_t MiB = 1ull << 20; }

VramPool::~VramPool() {
  if (!ctx_) return;
  for (Buffer* b : {&slot_[0], &slot_[1], &state_, &scratch_, &host_}) ctx_->free(*b);
  for (Block& b : blocks_) ctx_->free(b.buf);
}

bool VramPool::init(Context& ctx, Kernels& k, const VramPlan& plan, std::string* err) {
  ctx_ = &ctx;
  constexpr VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  for (Buffer& s : slot_)
    if (!ctx.alloc(plan.slot_bytes, U, Placement::DeviceLocal, s, err)) return false;
  if (!ctx.alloc(plan.state_bytes, U, Placement::DeviceLocal, state_, err) ||
      !ctx.alloc(plan.scratch_bytes, U, Placement::DeviceLocal, scratch_, err) ||
      !ctx.alloc(plan.host_bytes, U, Placement::HostStaging, host_, err))
    return false;

  // The expert pool takes what is left below both the Sub4 limit and the OS heap budget, up to its own budget.
  uint64_t room = ctx.vram_limit() > ctx.vram_used() + plan.reserve ? ctx.vram_limit() - ctx.vram_used() - plan.reserve : 0;
  for (const HeapBudget& h : ctx.heap_budgets())
    if (h.device_local) room = std::min(room, h.budget > h.usage + plan.reserve ? h.budget - h.usage - plan.reserve : 0);
  room = std::min(room, plan.expert_budget);
  const uint64_t block = std::min(plan.block_bytes, ctx.max_storage_range() / 4096 * 4096);
  while (room >= 4096) {
    Block b;
    const uint64_t sz = std::min(room, block) / 4096 * 4096;
    std::string e;
    if (!ctx.alloc(sz, U, Placement::DeviceLocal, b.buf, &e)) break;  // the rest simply stays on the CPU side
    b.set = k.make_set(b.buf, scratch_, state_, host_);
    blocks_.push_back(b);
    expert_cap_ += sz;
    room -= sz;
  }
  for (int i = 0; i < 2; ++i) slot_set_[i] = k.make_set(slot_[i], scratch_, state_, host_);
  ctx.assert_vram_budget("VramPool::init");
  return true;
}

bool VramPool::alloc_expert(uint64_t bytes, ExpertRegion& out) {
  bytes = (bytes + 63) / 64 * 64;
  for (uint32_t i = 0; i < blocks_.size(); ++i)
    if (blocks_[i].used + bytes <= blocks_[i].buf.size) {
      out = {i, static_cast<uint32_t>(blocks_[i].used / 4)};
      blocks_[i].used += bytes;
      return true;
    }
  return false;
}

uint64_t VramPool::expert_left() const {
  uint64_t n = 0;
  for (const Block& b : blocks_) n += b.buf.size - b.used;
  return n;
}

std::string VramPool::report() const {
  char s[256];
  std::snprintf(s, sizeof s, "VRAM: slots 2x%.1f, state %.1f, scratch %.1f, experts %.1f MiB; total %.1f / %.0f MiB",
                slot_[0].size / double(MiB), state_.size / double(MiB), scratch_.size / double(MiB),
                expert_cap_ / double(MiB), ctx_->vram_used() / double(MiB), ctx_->vram_limit() / double(MiB));
  return s;
}

// ------------------------------------------------------------------ PingPong
PingPong::~PingPong() {
  if (ctx_) for (Buffer& b : host_) ctx_->free(b);
}

bool PingPong::init(Context& ctx, VramPool& pool, Stream& transfer, Stream& compute, uint32_t n_layers, std::string*) {
  ctx_ = &ctx;
  pool_ = &pool;
  xfer_ = &transfer;
  comp_ = &compute;
  host_.resize(n_layers);
  return true;
}

uint32_t* PingPong::alloc_layer(uint32_t layer, uint64_t bytes, std::string* err) {
  if (!ctx_->alloc(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Placement::HostStaging, host_[layer], err)) return nullptr;
  host_bytes_ += bytes;
  return static_cast<uint32_t*>(host_[layer].mapped);
}

void PingPong::use_direct(Kernels& k) {
  for (const Buffer& b : host_) direct_.push_back(k.make_set(b, pool_->scratch(), pool_->state(), pool_->host()));
}

void PingPong::prefetch(uint32_t layer) {
  if (direct()) return;
  const uint32_t s = layer & 1;
  if (resident_[s] == layer) return;
  VkCommandBuffer cb = xfer_->begin();
  const VkBufferCopy c{0, 0, host_[layer].size};
  if (prof_) prof_->begin(cb, "layer DMA");
  vkCmdCopyBuffer(cb, host_[layer].buf, pool_->slot(s).buf, 1, &c);
  if (prof_) prof_->end(cb);
  ready_[s] = xfer_->submit(cb, {{comp_, busy_[s]}});
  resident_[s] = layer;
  dma_bytes_ += c.size;
  ++dma_copies_;
}

Stream::Wait PingPong::ready(uint32_t layer) {
  if (direct()) return {nullptr, 0};
  prefetch(layer);
  return {xfer_, ready_[layer & 1]};
}

}  // namespace sub4::vk
