#include "vk/gpu_ops.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <iterator>
#include <stdexcept>

#include "spv_attn.h"
#include "spv_conv.h"
#include "spv_elem.h"
#include "spv_gdn.h"
#include "spv_gdn_replay.h"
#include "spv_gemm.h"
#include "spv_hadamard.h"
#include "spv_idxkey.h"
#include "spv_kvstore.h"
#include "spv_norm.h"
#include "spv_ple_gate.h"
#include "spv_qsa_select.h"

namespace sub4::vk {
namespace {
void check(VkResult r, const char* what) {
  if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed: VkResult " + std::to_string(r));
}
constexpr uint32_t kMaxSets = 256;  // slots + expert pool blocks, or one per layer in direct mode
}  // namespace

// ------------------------------------------------------------------ Stream
Stream::~Stream() {
  if (!ctx_) return;
  VkDevice d = ctx_->device();
  vkQueueWaitIdle(q_);
  if (sem_) vkDestroySemaphore(d, sem_, nullptr);
  if (pool_) vkDestroyCommandPool(d, pool_, nullptr);
}

bool Stream::init(Context& ctx, VkQueue q, uint32_t family, std::string* err, uint32_t ring) {
  ctx_ = &ctx;
  q_ = q;
  VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  si.pNext = &ti;
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pi.queueFamilyIndex = family;
  cb_.resize(ring);
  cb_value_.assign(ring, 0);
  if (vkCreateSemaphore(ctx.device(), &si, nullptr, &sem_) != VK_SUCCESS ||
      vkCreateCommandPool(ctx.device(), &pi, nullptr, &pool_) != VK_SUCCESS) {
    if (err) *err = "cannot create the command stream";
    return false;
  }
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = ring;
  if (vkAllocateCommandBuffers(ctx.device(), &ai, cb_.data()) != VK_SUCCESS) {
    if (err) *err = "cannot allocate command buffers";
    return false;
  }
  return true;
}

VkCommandBuffer Stream::begin() {
  cur_ = (cur_ + 1) % cb_.size();
  wait(cb_value_[cur_]);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cb_[cur_], &bi), "vkBeginCommandBuffer");
  return cb_[cur_];
}

uint64_t Stream::submit(VkCommandBuffer cb, std::initializer_list<Wait> waits) {
  check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
  VkSemaphore          ws[8];
  uint64_t             wv[8];
  VkPipelineStageFlags wst[8];
  uint32_t             n = 0;
  for (const Wait& w : waits)
    if (w.s && w.value && n < 8) {
      ws[n] = w.s->sem_;
      wv[n] = w.value;
      wst[n++] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
  const uint64_t sig = ++next_;
  VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  ti.waitSemaphoreValueCount = n;
  ti.pWaitSemaphoreValues = wv;
  ti.signalSemaphoreValueCount = 1;
  ti.pSignalSemaphoreValues = &sig;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &ti;
  si.waitSemaphoreCount = n;
  si.pWaitSemaphores = ws;
  si.pWaitDstStageMask = wst;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &sem_;
  check(vkQueueSubmit(q_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
  cb_value_[cur_] = sig;
  return sig;
}

void Stream::wait(uint64_t value) const {
  if (!value) return;
  // Stay awake for the few milliseconds a layer takes: sleeping costs the wake-up, and the core and the workers behind it
  // slow down meanwhile (1.09x tokens/s measured). Only this one thread spins; longer waits still sleep.
  const auto t0 = std::chrono::steady_clock::now();
  do {
    if (done(value)) return;
    for (int i = 0; i < 64; ++i) _mm_pause();
  } while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(5));
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &sem_;
  wi.pValues = &value;
  check(vkWaitSemaphores(ctx_->device(), &wi, 60ull * 1000 * 1000 * 1000), "vkWaitSemaphores");
}

bool Stream::done(uint64_t value) const {
  uint64_t v = 0;
  check(vkGetSemaphoreCounterValue(ctx_->device(), sem_, &v), "vkGetSemaphoreCounterValue");
  return v >= value;
}

// ------------------------------------------------------------------ Profiler
Profiler::~Profiler() {
  if (pool_) vkDestroyQueryPool(ctx_->device(), pool_, nullptr);
}

bool Profiler::init(Context& ctx, Stream& stream, std::string* err, uint32_t queries) {
  ctx_ = &ctx;
  st_ = &stream;
  cap_ = queries;
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = queries;
  if (!ctx.timestamps() || vkCreateQueryPool(ctx.device(), &qi, nullptr, &pool_) != VK_SUCCESS) {
    if (err) *err = "this queue has no timestamps";
    return false;
  }
  reset();
  return true;
}

void Profiler::reset() {
  VkCommandBuffer cb = st_->begin();
  vkCmdResetQueryPool(cb, pool_, 0, cap_);
  st_->wait(st_->submit(cb));
  labels_.clear();
}

void Profiler::begin(VkCommandBuffer cb, std::string label) {
  if ((labels_.size() + 1) * 2 > cap_) throw std::runtime_error("profiler: too many operations in one step");
  Kernels::barrier(cb);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, static_cast<uint32_t>(labels_.size() * 2));
  labels_.push_back(std::move(label));
}

void Profiler::end(VkCommandBuffer cb) {
  Kernels::barrier(cb);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, static_cast<uint32_t>(labels_.size() * 2 - 1));
}

void Profiler::collect() {
  if (labels_.empty()) return;
  std::vector<uint64_t> t(labels_.size() * 2);
  check(vkGetQueryPoolResults(ctx_->device(), pool_, 0, static_cast<uint32_t>(t.size()), t.size() * 8, t.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
  for (size_t i = 0; i < labels_.size(); ++i) {
    Row& r = rows_[labels_[i]];
    r.ms += double(t[i * 2 + 1] - t[i * 2]) * ctx_->timestamp_period_ns() * 1e-6;
    ++r.n;
  }
  reset();
}

// ------------------------------------------------------------------ Kernels
Kernels::~Kernels() {
  if (!ctx_) return;
  VkDevice d = ctx_->device();
  for (VkPipeline p : pipe_)
    if (p) vkDestroyPipeline(d, p, nullptr);
  for (VkPipeline p : team_)
    if (p) vkDestroyPipeline(d, p, nullptr);
  if (pool_) vkDestroyDescriptorPool(d, pool_, nullptr);
  if (layout_) vkDestroyPipelineLayout(d, layout_, nullptr);
  if (dsl_) vkDestroyDescriptorSetLayout(d, dsl_, nullptr);
}

bool Kernels::init(Context& ctx, const KernelParams& kp, std::string* err) {
  ctx_ = &ctx;
  VkDevice d = ctx.device();
  VkDescriptorSetLayoutBinding b[4];
  for (uint32_t i = 0; i < 4; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dl.bindingCount = 4;
  dl.pBindings = b;
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &dsl_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &pr;
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * kMaxSets};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = kMaxSets;
  dp.poolSizeCount = 1;
  dp.pPoolSizes = &ps;
  check(vkCreateDescriptorSetLayout(d, &dl, nullptr, &dsl_), "vkCreateDescriptorSetLayout");
  check(vkCreatePipelineLayout(d, &pl, nullptr, &layout_), "vkCreatePipelineLayout");
  check(vkCreateDescriptorPool(d, &dp, nullptr, &pool_), "vkCreateDescriptorPool");

  const uint32_t sg = ctx.subgroup_size();
  // 16 is the fastest size for the GEMM on Iris Xe (8: 15 % slower, 32: 10 % slower); clamp it to what the device has.
  const uint32_t gsg = ctx.subgroup_size_control() ? std::clamp(16u, ctx.min_subgroup(), std::max(sg, ctx.min_subgroup())) : sg;
  const uint32_t rows = 4;
  gemm_rows_ = kLocal / gsg * rows;
  if (kLocal % sg) {
    if (err) *err = "subgroup size " + std::to_string(sg) + " does not divide the workgroup size";
    return false;
  }
  struct Def { Op op; const uint32_t* code; size_t bytes; uint32_t c1, c2; };
#define SPV(n) n, sizeof(n)
  const uint32_t kv = kp.kv_q4 ? 1u : 0u;
  std::vector<Def> defs = {
      {Op::GemmF32, SPV(spv_gemm), 0, 0}, {Op::GemmQ4, SPV(spv_gemm), 0, 1},
      {Op::GemmQ3, SPV(spv_gemm), 0, 2},  {Op::GemmIQ2, SPV(spv_gemm), 0, 3},
      {Op::GemmQ8, SPV(spv_gemm), 0, 4},   {Op::Hadamard, SPV(spv_hadamard), kp.hadamard_max, 0},
      {Op::Norm, SPV(spv_norm), 1, 0},     {Op::Conv, SPV(spv_conv), 1, 0},
      {Op::Gdn, SPV(spv_gdn), kp.gdn_key_dim / 4, 0},
      {Op::GdnReplay, SPV(spv_gdn_replay), kp.gdn_key_dim / 4, 0},
      {Op::KvStore, SPV(spv_kvstore), 1, kv}, {Op::IdxKey, SPV(spv_idxkey), 1, 0},
      {Op::QsaSelect, SPV(spv_qsa_select), 1, 0},
      {Op::Attn, SPV(spv_attn), kp.attn_max_tokens, kv}, {Op::PleGate, SPV(spv_ple_gate), 1, 0}};
  for (uint32_t i = 0; i < 10; ++i) defs.push_back({static_cast<Op>(static_cast<uint32_t>(Op::Silu) + i), SPV(spv_elem), i, 0});
  for (uint32_t i = 0; i < 5; ++i) defs.push_back({static_cast<Op>(i), SPV(spv_gemm), 1, i});  // team mode
#undef SPV
  for (const Def& f : defs) {
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = f.bytes;
    mi.pCode = f.code;
    VkShaderModule m;
    check(vkCreateShaderModule(d, &mi, nullptr, &m), "vkCreateShaderModule");
    const bool gm = f.op <= Op::GemmQ8;
    const uint32_t sd[4] = {kLocal, f.c1, f.c2, !f.c1 ? rows : f.c2 ? team_rows_ : 1u};
    const VkSpecializationMapEntry me[4] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
    VkSpecializationInfo sp{gm ? 4u : 3u, me, sizeof(sd), sd};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rs.requiredSubgroupSize = gm ? gsg : sg;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = layout_;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = &sp;
    if (ctx.subgroup_size_control()) ci.stage.pNext = &rs;
    if (ctx.full_subgroups()) ci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    const VkResult r = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, gm && f.c1 ? &team_[static_cast<size_t>(f.op)] : &pipe_[static_cast<size_t>(f.op)]);
    vkDestroyShaderModule(d, m, nullptr);
    if (r != VK_SUCCESS) {
      if (err) *err = "vkCreateComputePipelines (op " + std::to_string(static_cast<uint32_t>(f.op)) + ") failed: " + std::to_string(r);
      return false;
    }
  }
  return true;
}

VkDescriptorSet Kernels::make_set(const Buffer& w, const Buffer& scratch, const Buffer& state, const Buffer& host) {
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = pool_;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &dsl_;
  VkDescriptorSet set;
  check(vkAllocateDescriptorSets(ctx_->device(), &ai, &set), "vkAllocateDescriptorSets");
  const Buffer* bufs[4] = {&w, &scratch, &state, &host};
  VkDescriptorBufferInfo bi[4];
  VkWriteDescriptorSet   wr[4];
  for (uint32_t i = 0; i < 4; ++i) {
    if (bufs[i]->size > ctx_->max_storage_range()) throw std::runtime_error("buffer exceeds maxStorageBufferRange");
    bi[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
    wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wr[i].dstSet = set;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1;
    wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[i].pBufferInfo = &bi[i];
  }
  vkUpdateDescriptorSets(ctx_->device(), 4, wr, 0, nullptr);
  return set;
}

void Kernels::gemm(VkCommandBuffer cb, Op op, VkDescriptorSet set, const GemmPC& pc, uint32_t tokens) const {
  const bool team = pc.rows <= team_max_rows_;
  const uint32_t per = !team ? gemm_rows_ : op == Op::GemmF32 ? 1u : team_rows_;  // F32: hyper-connection gates with 4 rows
  dispatch(cb, op, set, &pc, sizeof pc, (pc.rows + per - 1) / per, tokens, team);
}

void Kernels::dispatch(VkCommandBuffer cb, Op op, VkDescriptorSet set, const void* push, uint32_t push_bytes, uint32_t gx,
                       uint32_t gy, bool team) const {
  if (!gx || !gy) return;
  const bool prof = prof_ && prof_->on();
  if (prof) {
    static const char* names[] = {"gemm F32", "gemm Q4_0", "gemm Q3_0", "gemm IQ2", "gemm Q8_0", "norm", "silu", "mix", "inject", "swiglu", "headgate",
                                  "merge", "repeat", "add3", "copy2d", "rope", "conv", "gdn", "kvstore", "idxkey", "qsa_select", "attn", "ple_gate", "gdn_replay", "hadamard"};
    static_assert(std::size(names) == static_cast<size_t>(Op::Count));
    std::string label = names[static_cast<size_t>(op)];
    if (op <= Op::GemmQ8) {  // push constants: wo, xo, yo, rows, cols, ...
      const uint32_t* pc = static_cast<const uint32_t*>(push);
      label += " " + std::to_string(pc[3]) + "x" + std::to_string(pc[4]);
    }
    prof_->begin(cb, std::move(label));
  }
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (team ? team_ : pipe_)[static_cast<size_t>(op)]);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
  vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
  vkCmdDispatch(cb, gx, gy, 1);
  if (prof) prof_->end(cb);
}

void Kernels::barrier(VkCommandBuffer cb) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                       &mb, 0, nullptr, 0, nullptr);
}

}  // namespace sub4::vk
