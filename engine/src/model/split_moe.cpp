#include "model/split_moe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sub4 {
namespace {
double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct ElemPC { uint32_t x, y, z, u, n, d0, d1, d2, d3, d4; float f; };
struct HadamardPC { uint32_t x, y, n; };
constexpr uint32_t kNo = 0xFFFFFFFFu;
constexpr uint32_t kWaitForever = 0xFFFFFFFFu;

vk::Op gemm_op(const ChunkEntry* c) {
  return static_cast<vk::Op>(static_cast<uint32_t>(vk::Op::GemmF32) + static_cast<uint32_t>(cpu::gpu_type(static_cast<QType>(c->qtype))));
}
bool rotated(const ChunkEntry* c) { return (c->flags & kHadamard) != 0; }
uint32_t padded_words(const ChunkEntry* c) {
  return static_cast<uint32_t>((cpu::gpu_words(static_cast<QType>(c->qtype), c->rows, c->cols) + 3) / 4 * 4);
}
// Checkpoints are trained in BF16 and .sub4 stores routers as F32. If every value really is a BF16 number, keep
// two bytes instead of four: routing is limited by memory bandwidth. Lossless by construction, otherwise untouched.
void pack_bf16(io::AlignedBuffer& b, uint64_t n, QType& q) {
  const auto* v = reinterpret_cast<const uint32_t*>(b.data());
  uint32_t low = 0;
  for (uint64_t i = 0; i < n; ++i) low |= v[i] & 0xFFFFu;
  if (low) return;
  io::AlignedBuffer o((n * 2 + 4095) / 4096 * 4096);
  auto* d = reinterpret_cast<uint16_t*>(o.data());
  for (uint64_t i = 0; i < n; ++i) d[i] = static_cast<uint16_t>(v[i] >> 16);
  b = std::move(o);
  q = QType::BF16;
}
}  // namespace

SplitMoe::SplitMoe(const Sub4File& f, const ModelConfig& c, const MoeOptions& o, ThreadPool& tp) : f_(f), c_(c), o_(o), tp_(tp) {}

SplitMoe::~SplitMoe() {
  if (trace_) std::fclose(trace_);
  if (!ctx_) return;
  for (Staging& s : staging_) {
    try { xfer_->wait(s.value); } catch (...) {}
    ctx_->free(s.buf);
  }
}

uint64_t SplitMoe::gpu_bytes(uint32_t e) const {
  uint64_t n = 0;
  for (const ChunkEntry* c : ex_[e].c) n += uint64_t(padded_words(c)) * 4;
  return n;
}

void SplitMoe::write_gpu_layout(uint32_t e, const uint8_t* p, uint32_t* dst) const {
  for (int i = 0; i < 3; ++i) {
    const ChunkEntry* c = ex_[e].c[i];
    cpu::to_gpu(static_cast<QType>(c->qtype), p + ex_[e].part[i], c->rows, c->cols, dst);
    dst += padded_words(c);
  }
}

bool SplitMoe::init(vk::Context& ctx, vk::VramPool& pool, vk::Kernels& k, vk::Stream& compute, vk::Stream& transfer,
                    const MoeLayout& lay, uint32_t T, std::string* err) {
  ctx_ = &ctx; pool_ = &pool; k_ = &k; comp_ = &compute; xfer_ = &transfer; lay_ = lay;
  const uint32_t n = c_.layers * c_.experts;
  ex_.resize(n);
  freq_.assign(n, 0.0f);
  recent_.assign(n, 0.0f);
  gpu_.assign(n, {});
  router_.resize(c_.layers);
  router_q_.resize(c_.layers);
  for (const ChunkEntry& c : f_.chunks()) {
    if (c.kind == static_cast<uint32_t>(Kind::Router) && c.layer < c_.layers && c.rows == c_.experts && c.cols == c_.hidden) {
      if (!f_.read_chunk(c, router_[c.layer], err, o_.verify_crc)) return false;
      router_q_[c.layer] = static_cast<QType>(c.qtype);
      if (static_cast<QType>(c.qtype) == QType::F32) pack_bf16(router_[c.layer], c.rows * uint64_t(c.cols), router_q_[c.layer]);
    }
    if (c.kind != static_cast<uint32_t>(Kind::Expert) || c.layer >= c_.layers || c.expert >= c_.experts || c.proj > 2) continue;
    io::ExpertEntry& x = ex_[id(c.layer, c.expert)];
    x.c[c.proj] = &c;
    x.pin_vram = x.pin_vram || (c.flags & kPinVram);
  }
  uint64_t max_lfu = 0, max_gpu = 0;
  for (uint32_t i = 0; i < n; ++i) {
    io::ExpertEntry& x = ex_[i];
    if (!x.c[0] || !x.c[1] || !x.c[2]) {
      if (err) *err = "expert " + std::to_string(i) + " is incomplete";
      return false;
    }
    for (const ChunkEntry* c : x.c)
      if (rotated(c) && (c->cols < 16 || (c->cols & (c->cols - 1)))) {
        if (err) *err = "a rotated expert needs a power-of-two width";
        return false;
      }
    x.present = !((x.c[0]->flags | x.c[1]->flags | x.c[2]->flags) & kPruned);
    if (!x.present) continue;
    x.file_off = std::min({x.c[0]->offset, x.c[1]->offset, x.c[2]->offset});
    uint64_t end = 0, sum = 0;
    for (int p = 0; p < 3; ++p) {
      x.part[p] = static_cast<uint32_t>(x.c[p]->offset - x.file_off);
      end = std::max(end, x.c[p]->offset + x.c[p]->bytes);
      sum += x.c[p]->bytes;
    }
    x.bytes = static_cast<uint32_t>(end - x.file_off);
    if (x.bytes != sum) {
      if (err) *err = "expert chunks are not contiguous in the file";
      return false;
    }
    max_gpu = std::max(max_gpu, gpu_bytes(i));
  }
  for (uint32_t l = 0; l < c_.layers; ++l)
    if (!router_[l].data()) {
      if (err) *err = "router of layer " + std::to_string(l) + " is missing";
      return false;
    }

  cache_ = std::make_unique<io::ExpertCache>(f_, ex_, recent_);
  if (o_.lock_ram) cache_->lock_pages();
  if (!cache_->init(o_.ram_expert_bytes, o_.ram_expert_max, err)) return false;

  staging_.resize(8);
  for (Staging& s : staging_)
    if (!ctx.alloc(max_gpu, 0, vk::Placement::HostStaging, s.buf, err)) return false;

  // Pinned hot set first, then the rest of the pool becomes equal LFU slots.
  std::vector<uint32_t> pin;
  for (uint32_t i = 0; i < n; ++i)
    if (ex_[i].present && ex_[i].pin_vram && (o_.max_pinned < 0 || int64_t(pin.size()) < o_.max_pinned)) pin.push_back(i);
  const size_t ahead = std::min<size_t>(8, cache_->min_experts() - 1);
  for (size_t i = 0; i < pin.size(); ++i) {
    const uint32_t e = pin[i];
    vk::ExpertRegion at;
    if (!pool.alloc_expert(gpu_bytes(e), at)) break;  // does not fit: stays an ordinary LFU / CPU expert
    while (!cache_->request(e, true)) cache_->poll(kWaitForever);
    for (size_t j = i + 1; j < std::min(pin.size(), i + ahead); ++j) cache_->request(pin[j], false);
    Staging& s = staging_[next_staging_++ % staging_.size()];
    xfer_->wait(s.value);
    write_gpu_layout(e, cache_->wait(e), static_cast<uint32_t*>(s.buf.mapped));
    cache_->unpin(e);
    VkCommandBuffer cb = xfer_->begin();
    const VkBufferCopy r{0, uint64_t(at.word) * 4, gpu_bytes(e)};
    vk::vkCmdCopyBuffer(cb, s.buf.buf, pool_->block(at.block).buf, 1, &r);
    s.value = xfer_->submit(cb);
    gpu_[e] = {static_cast<int32_t>(pins_.size()), true};
    pins_.push_back({at, e, s.value, 0});
    ++n_pinned_;
  }
  for (uint32_t i = 0; i < n; ++i)
    if (ex_[i].present && gpu_[i].slot < 0) max_lfu = std::max(max_lfu, gpu_bytes(i));
  if (max_lfu) {
    vk::ExpertRegion at;
    while (lfu_.size() < n - n_pinned_ && pool.alloc_expert(max_lfu, at)) lfu_.push_back({at, -1, 0, 0});
  }
  if (!o_.trace.empty() && !(trace_ = std::fopen(o_.trace.c_str(), "wb"))) {
    if (err) *err = "cannot write " + o_.trace;
    return false;
  }
  const size_t pairs = size_t(T) * c_.active;
  tmp_g_.resize(pairs * c_.moe_inter);
  tmp_u_.resize(pairs * c_.moe_inter);
  tmp_d_.resize(pairs * c_.hidden);
  cpu_out_.resize(size_t(T) * c_.hidden);
  x16_.resize(T);
  h16_.resize(T);
  m16_.resize(pairs);
  for (cpu::X16& v : x16_) v.exact = !o_.cpu_int16;
  for (cpu::X16& v : h16_) v.exact = !o_.cpu_int16;
  for (cpu::X16& v : m16_) v.exact = !o_.cpu_int16;
  return true;
}

uint64_t SplitMoe::ram_bytes() const {
  uint64_t n = cache_->arena_bytes();
  for (const auto& r : router_) n += r.size();
  for (const auto& s : staging_) n += s.buf.size;
  return n;
}

// Router logits of layer N (exact) and N+1 (lookahead) need the same x, so one parallel pass computes both.
void SplitMoe::router_logits(uint32_t layer, const float* x, uint32_t T) {
  const uint32_t E = c_.experts, kRows = 32, parts = (E + kRows - 1) / kRows;
  const uint32_t L = o_.lookahead && layer + 1 < c_.layers ? 2 : 1;
  logits_.resize(size_t(2) * T * E);
  tp_.parallel_for(L * T * parts, [&](uint32_t j) {
    const uint32_t l = j / (T * parts), t = j / parts % T, r0 = j % parts * kRows, r1 = std::min(E, r0 + kRows);
    cpu::gemv(router_q_[layer + l], router_[layer + l].data(), E, c_.hidden, r0, r1, x + size_t(t) * c_.hidden,
              logits_.data() + (size_t(l) * T + t) * E + r0);
  });
}

void SplitMoe::top_k(uint32_t layer, float* logits, uint32_t T, std::vector<uint32_t>& idx, std::vector<float>& w, bool count) {
  const uint32_t E = c_.experts, K = c_.active;
  idx.resize(size_t(T) * K);
  w.resize(size_t(T) * K);
  std::vector<uint32_t> o(E);
  std::vector<float>    biased;
  for (uint32_t t = 0; t < T; ++t) {
    float* lg = logits + size_t(t) * E;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    float mx = -kInf;
    for (uint32_t e = 0; e < E; ++e) {
      if (!ex_[id(layer, e)].present) lg[e] = -kInf;
      mx = std::max(mx, lg[e]);
      o[e] = e;
    }
    auto best = [&](const float* v) {
      std::partial_sort(o.begin(), o.begin() + K, o.end(), [v](uint32_t a, uint32_t b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
    };
    if (o_.cache_bias > 0 && K < E) {
      biased.assign(lg, lg + E);
      for (uint32_t e = 0; e < E; ++e)
        if (gpu_[id(layer, e)].slot >= 0 || cache_->known(id(layer, e))) biased[e] += o_.cache_bias;
      best(lg);
      const float cut = lg[o[K - 1]];
      best(biased.data());
      if (count) for (uint32_t k = 0; k < K; ++k) st_.biased += lg[o[k]] < cut;
      std::sort(o.begin(), o.begin() + K, [lg](uint32_t a, uint32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
    } else {
      best(lg);
    }
    double sum = 0, top = 0;
    for (uint32_t k = 0; k < K; ++k) top += w[size_t(t) * K + k] = std::exp(lg[o[k]] - mx);
    if (!c_.norm_topk) for (uint32_t e = 0; e < E; ++e) sum += std::exp(lg[e] - mx);
    for (uint32_t k = 0; k < K; ++k) {
      idx[size_t(t) * K + k] = o[k];
      w[size_t(t) * K + k] = static_cast<float>(w[size_t(t) * K + k] / (c_.norm_topk ? top : sum));
    }
    if (o_.top_p < 1.0f) {
      float*   tw = w.data() + size_t(t) * K;
      double   all = 0, kept = 0;
      uint32_t n = 0;
      for (uint32_t k = 0; k < K; ++k) all += tw[k];
      while (n < K && (n < o_.min_active || kept < o_.top_p * all)) kept += tw[n++];
      if (count) st_.skipped += K - n;
      for (uint32_t k = n; k < K; ++k) { idx[size_t(t) * K + k] = kNo; tw[k] = 0.0f; }
    }
  }
}

// Copies an expert that is already in RAM into an LFU slot through the transfer queue.
bool SplitMoe::admit(uint32_t e) {
  if (lfu_.empty() || gpu_[e].slot >= 0 || !cache_->resident(e)) return false;
  int best = 0;
  for (int i = 0; i < static_cast<int>(lfu_.size()); ++i) {
    if (lfu_[i].expert < 0) { best = i; break; }
    if (freq_[lfu_[i].expert] < freq_[lfu_[best].expert]) best = i;
  }
  VramSlot& s = lfu_[best];
  if (s.expert >= 0 && freq_[e] < freq_[s.expert] * o_.lfu_factor + o_.lfu_margin) return false;  // hysteresis against thrashing
  Staging& g = staging_[next_staging_ % staging_.size()];
  if (!xfer_->done(g.value)) return false;  // DMA is behind: do not stall for a speculative copy
  ++next_staging_;
  if (s.expert >= 0) { gpu_[s.expert] = {}; ++st_.lfu_evictions; }
  write_gpu_layout(e, cache_->wait(e), static_cast<uint32_t*>(g.buf.mapped));
  VkCommandBuffer cb = xfer_->begin();
  const VkBufferCopy r{0, uint64_t(s.at.word) * 4, gpu_bytes(e)};
  vk::vkCmdCopyBuffer(cb, g.buf.buf, pool_->block(s.at.block).buf, 1, &r);
  g.value = xfer_->submit(cb, {{comp_, s.busy}});  // the slot's previous expert may still be executing
  s.expert = e;
  s.ready = g.value;
  gpu_[e] = {best, false};
  ++st_.dma_experts;
  st_.dma_bytes += r.size;
  return true;
}

void SplitMoe::predict(uint32_t layer, uint32_t T) {
  if (!o_.lookahead || layer >= c_.layers) return;
  std::vector<float> w;
  top_k(layer, logits_.data() + size_t(T) * c_.experts, T, pred_idx_, w, false);
  pred_layer_ = layer;
  pred_T_ = T;
  cache_->poll();
  std::vector<uint32_t> want;
  // A wrong guess costs a read the SSD has no time for, so only clear winners are read ahead.
  const uint32_t E = c_.experts, K = c_.active;
  std::vector<float> lg(E);
  std::vector<char>  sure(E, 0);
  for (uint32_t t = 0; t < T; ++t) {
    const float* p = logits_.data() + size_t(T + t) * E;
    float cut = -std::numeric_limits<float>::infinity();
    if (K < E) {
      lg.assign(p, p + E);
      std::nth_element(lg.begin(), lg.begin() + K, lg.end(), std::greater<float>());
      cut = lg[K];
    }
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t e = pred_idx_[size_t(t) * K + k];
      if (e == kNo) continue;
      want.push_back(id(layer, e));
      if (p[e] > cut + o_.lookahead_margin) sure[e] = 1;
    }
  }
  std::sort(want.begin(), want.end());
  want.erase(std::unique(want.begin(), want.end()), want.end());
  std::stable_sort(want.begin(), want.end(), [&](uint32_t a, uint32_t b) { return freq_[a] > freq_[b]; });
  uint32_t dma = 0;
  for (uint32_t e : want) {
    if (gpu_[e].slot >= 0) continue;
    if (!cache_->known(e)) { if (sure[e % E]) cache_->request(e, false); }
    else if (dma < o_.max_dma_per_layer && admit(e)) ++dma;
  }
}

// Leaves each (expert, token) output in tmp_d_ at row first[i] + t; run() adds them up.
void SplitMoe::cpu_experts(const std::vector<uint32_t>& ids, const std::vector<const Uses*>& use, const std::vector<size_t>& first, const float* x,
                           const std::function<void()>& side) {
  const uint32_t H = c_.hidden, I = c_.moe_inter, kChunk = 64;
  struct Work { const uint8_t* p; const io::ExpertEntry* x; size_t first; };
  std::vector<Work> wk;
  struct Row { uint32_t p; bool rot; };
  std::vector<Row>  rows;
  for (size_t i = 0; i < ids.size(); ++i) {
    wk.push_back({cache_->wait(ids[i]), &ex_[ids[i]], first[i]});
    for (size_t t = 0; t < use[i]->size(); ++t) rows.push_back({static_cast<uint32_t>(first[i] + t), rotated(ex_[ids[i]].c[2])});
  }
  const uint32_t n = static_cast<uint32_t>(wk.size()), gi = (I + kChunk - 1) / kChunk, gh = (H + kChunk - 1) / kChunk;
  double t0 = now_ms();
  auto lap = [&](double& acc) { const double t = now_ms(); acc += t - t0; t0 = t; };
  std::vector<char>  seen(x16_.size() * 2, 0);
  std::vector<float> hx;
  for (size_t i = 0; i < ids.size(); ++i)
    for (int p = 0; p < 2; ++p)
      for (const auto& [t, weight] : *use[i]) {
        const bool rot = rotated(wk[i].x->c[p]);
        if (std::exchange(seen[size_t(t) * 2 + rot], char(1))) continue;
        const float* v = x + size_t(t) * H;
        if (rot) { hx.resize(H); cpu::hadamard(v, hx.data(), H); h16_[t].set(hx.data(), H); }
        else x16_[t].set(v, H);
      }
  tp_.parallel_phases({{n * 2 * gi, [&](uint32_t j) {
    const uint32_t i = j / (2 * gi), proj = j / gi % 2, r0 = j % gi * kChunk, r1 = std::min(I, r0 + kChunk);
    const ChunkEntry* c = wk[i].x->c[proj];
    float* dst = proj ? tmp_u_.data() : tmp_g_.data();
    const std::vector<cpu::X16>& in = rotated(c) ? h16_ : x16_;
    for (size_t t = 0; t < use[i]->size(); ++t)
      cpu::gemv16(static_cast<QType>(c->qtype), wk[i].p + wk[i].x->part[proj], I, H, r0, r1, in[(*use[i])[t].first],
                dst + (wk[i].first + t) * I + r0);
  }}, {static_cast<uint32_t>(rows.size()), [&](uint32_t j) {
    const uint32_t p = rows[j].p;
    float* g = tmp_g_.data() + size_t(p) * I;
    cpu::silu_mul(g, tmp_u_.data() + size_t(p) * I, g, I);
    if (rows[j].rot) cpu::hadamard(g, g, I);
    m16_[p].set(g, I);
  }}, {n * gh, [&](uint32_t j) {
    const uint32_t i = j / gh, r0 = j % gh * kChunk, r1 = std::min(H, r0 + kChunk);
    const ChunkEntry* c = wk[i].x->c[2];
    for (size_t t = 0; t < use[i]->size(); ++t)
      cpu::gemv16(static_cast<QType>(c->qtype), wk[i].p + wk[i].x->part[2], H, I, r0, r1, m16_[wk[i].first + t],
                tmp_d_.data() + (wk[i].first + t) * H + r0);
  }}}, [&](uint32_t k) { lap(k == 0 ? st_.gate_up_ms : k == 1 ? st_.act_ms : st_.down_ms); }, side);
}

// For offline cache studies. One record per (layer, token): u32 layer, u32 token, then the 16 best experts of this
// layer and the 16 best of layer + 1 as the lookahead sees them, each as 16 x (u32 expert, f32 logit).
void SplitMoe::trace(uint32_t layer, uint32_t T) {
  const uint32_t E = c_.experts, N = std::min(16u, E);
  std::vector<uint32_t> o(E);
  for (uint32_t t = 0; t < T; ++t) {
    uint32_t rec[2 + 64] = {layer, t};
    for (uint32_t l = 0; l < 2; ++l) {
      const float* lg = logits_.data() + (size_t(l) * T + t) * E;
      for (uint32_t e = 0; e < E; ++e) o[e] = e;
      std::partial_sort(o.begin(), o.begin() + N, o.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
      for (uint32_t i = 0; i < N; ++i) {
        rec[2 + l * 32 + i * 2] = o[i];
        std::memcpy(&rec[3 + l * 32 + i * 2], &lg[o[i]], 4);
      }
    }
    std::fwrite(rec, sizeof rec, 1, trace_);
  }
}

SplitMoe::Result SplitMoe::run(uint32_t layer, const float* x, uint32_t T) {
  const uint32_t K = c_.active, H = c_.hidden, I = c_.moe_inter;
  std::vector<uint32_t> idx;
  std::vector<float>    w;
  double tp0 = now_ms();
  router_logits(layer, x, T);
  top_k(layer, logits_.data(), T, idx, w, true);
  if (trace_) trace(layer, T);
  st_.route_ms += now_ms() - tp0;
  const uint64_t npairs = idx.size() - static_cast<size_t>(std::count(idx.begin(), idx.end(), kNo));
  st_.routed += npairs;
  if (pred_layer_ == layer && pred_T_ == T) {
    for (uint32_t t = 0; t < T; ++t) {
      const auto b = idx.begin() + size_t(t) * K, e = b + K;
      for (uint32_t k = 0; k < K; ++k) {
        const uint32_t p = pred_idx_[size_t(t) * K + k];
        if (p == kNo) continue;
        ++st_.predicted;
        st_.predicted_hit += std::find(b, e, p) != e;
      }
    }
  }

  struct Grp { Uses use; std::vector<uint32_t> tk; size_t first = 0; };  // tk: the [t][k] cell each use came from
  std::vector<Grp>      grp(c_.experts);
  std::vector<uint32_t> order;
  for (uint32_t i = 0; i < idx.size(); ++i) {
    if (idx[i] == kNo) continue;
    Grp& g = grp[idx[i]];
    if (g.use.empty()) order.push_back(idx[i]);
    g.use.push_back({i / K, w[i]});
    g.tk.push_back(i);
    freq_[id(layer, idx[i])] += 1.0f;
    recent_[id(layer, idx[i])] += 1.0f;
  }

  Result r;
  uint32_t* hu = pool_->host_u32();
  float*    hf = pool_->host_f32();
  for (uint32_t i = 0; i < T * K; ++i) { hu[lay_.h_tab + i] = kNo; hf[lay_.h_wgt + i] = 0.0f; }

  // ---------------- GPU experts
  tp0 = now_ms();
  struct G { VramSlot* s; const io::ExpertEntry* x; uint32_t first, count; };
  std::vector<G>        gs;
  std::vector<uint32_t> cpu_ids;
  uint32_t pairs = 0;
  uint64_t dma_wait = 0;
  for (uint32_t e : order) {
    const uint32_t g = id(layer, e);
    const uint32_t cnt = static_cast<uint32_t>(grp[e].use.size());
    VramSlot* s = gpu_[g].slot < 0 ? nullptr : gpu_[g].pinned ? &pins_[gpu_[g].slot] : &lfu_[gpu_[g].slot];
    if (s && !gpu_[g].pinned && cache_->resident(g) && !xfer_->done(s->ready)) s = nullptr;  // copy in flight: do not wait for it
    if (!s) { cpu_ids.push_back(g); continue; }
    (gpu_[g].pinned ? st_.gpu_pinned : st_.gpu_lfu) += cnt;
    dma_wait = std::max(dma_wait, s->ready);
    gs.push_back({s, &ex_[g], pairs, cnt});
    for (uint32_t i = 0; i < cnt; ++i, ++pairs) {
      hu[lay_.h_pairs + pairs] = grp[e].use[i].first;
      hu[lay_.h_tab + grp[e].tk[i]] = pairs;
      hf[lay_.h_wgt + grp[e].tk[i]] = grp[e].use[i].second;
    }
  }
  if (!gs.empty()) {
    r.has_gpu = true;
    VkCommandBuffer cb = comp_->begin();
    vk::Kernels::barrier(cb);
    const VkDescriptorSet any = pool_->block_set(gs[0].s->at.block);
    if (std::any_of(gs.begin(), gs.end(), [](const G& g) { return rotated(g.x->c[0]) || rotated(g.x->c[1]); })) {
      k_->run(cb, vk::Op::Hadamard, any, HadamardPC{lay_.a_x, lay_.a_h, H}, T);
      vk::Kernels::barrier(cb);
    }
    for (const G& g : gs) {
      const VkDescriptorSet set = pool_->block_set(g.s->at.block);
      const uint32_t wo = g.s->at.word;
      k_->gemm(cb, gemm_op(g.x->c[0]), set, vk::GemmPC{wo, rotated(g.x->c[0]) ? lay_.a_h : lay_.a_x, lay_.a_g + g.first * I, I, H, H, I, lay_.h_pairs + g.first}, g.count);
      k_->gemm(cb, gemm_op(g.x->c[1]), set,
              vk::GemmPC{wo + padded_words(g.x->c[0]), rotated(g.x->c[1]) ? lay_.a_h : lay_.a_x, lay_.a_u + g.first * I, I, H, H, I, lay_.h_pairs + g.first}, g.count);
    }
    vk::Kernels::barrier(cb);
    k_->run(cb, vk::Op::SwiGlu, any,
            ElemPC{lay_.a_g, lay_.a_m, lay_.a_u, 0, pairs * I, 0, 0, 0, 0, 0, 0}, vk::Kernels::groups(pairs * I));
    vk::Kernels::barrier(cb);
    bool rot = false;
    for (const G& g : gs)
      if (rotated(g.x->c[2])) {
        rot = true;
        k_->run(cb, vk::Op::Hadamard, any, HadamardPC{lay_.a_m + g.first * I, lay_.a_m + g.first * I, I}, g.count);
      }
    if (rot) vk::Kernels::barrier(cb);
    for (const G& g : gs)
      k_->gemm(cb, gemm_op(g.x->c[2]), pool_->block_set(g.s->at.block),
              vk::GemmPC{g.s->at.word + padded_words(g.x->c[0]) + padded_words(g.x->c[1]), lay_.a_m + g.first * I, lay_.a_d + g.first * H,
                     H, I, I, H, kNo}, g.count);
    vk::Kernels::barrier(cb);
    const uint64_t v = comp_->submit(cb, {{xfer_, dma_wait}});
    for (const G& g : gs) g.s->busy = v;
  }

  st_.submit_ms += now_ms() - tp0;
  tp0 = now_ms();
  if (cpu_ids.empty()) {
    predict(layer + 1, T);
    st_.predict_ms += now_ms() - tp0;
  }

  // ---------------- CPU experts, while the GPU works: first those in RAM, then the others as they arrive
  if (!cpu_ids.empty()) {
    r.has_cpu = true;
    const double t0 = now_ms();
    size_t rows = 0;
    for (uint32_t g : cpu_ids) {
      Grp& q = grp[g % c_.experts];
      q.first = rows;
      rows += q.use.size();
    }
    cache_->poll();
    std::vector<uint32_t> ready, reading, missing;
    for (uint32_t g : cpu_ids) {
      const bool res = cache_->resident(g);
      (res ? st_.cpu_ram : st_.cpu_disk) += grp[g % c_.experts].use.size();
      if (cache_->known(g)) cache_->request(g, true);  // pin, so that no read below can evict it
      (res ? ready : cache_->known(g) ? reading : missing).push_back(g);
    }
    // Starting a 1 MiB read takes the kernel a while, so one thread does that while the others compute. Reads for this
    // layer go first; those for the next layer queue behind them.
    size_t             asked = 0;
    bool               predicted = false;
    std::exception_ptr failed;
    auto submit = [&] {
      try {
        while (asked < missing.size() && cache_->request(missing[asked], true)) reading.push_back(missing[asked++]);
        if (!predicted && asked == missing.size()) {
          predicted = true;
          const double tp = now_ms();
          predict(layer + 1, T);
          st_.predict_ms += now_ms() - tp;
        }
      } catch (...) { failed = std::current_exception(); }
    };
    std::fill(cpu_out_.begin(), cpu_out_.begin() + size_t(T) * H, 0.0f);
    for (;;) {
      if (ready.empty()) submit();
      else {
        std::vector<const Uses*> use;
        std::vector<size_t>      first;
        for (uint32_t g : ready) { use.push_back(&grp[g % c_.experts].use); first.push_back(grp[g % c_.experts].first); }
        cpu_experts(ready, use, first, x, submit);
      }
      if (failed) std::rethrow_exception(failed);
      for (uint32_t g : ready) cache_->unpin(g);
      ready.clear();
      if (reading.empty() && asked == missing.size()) break;
      const double tw = now_ms();
      cache_->poll();
      for (;;) {
        const auto mid = std::stable_partition(reading.begin(), reading.end(), [&](uint32_t g) { return !cache_->resident(g); });
        ready.assign(mid, reading.end());
        reading.erase(mid, reading.end());
        if (!ready.empty() || reading.empty()) break;  // none left: only speculative reads hold the memory the rest needs
        cache_->poll(kWaitForever);
      }
      if (ready.empty()) cache_->poll(kWaitForever);
      st_.disk_wait_ms += now_ms() - tw;
    }
    // Add each token's experts by rank, not in the order the weights arrived or by what the other tokens of the step
    // use: the last bits must depend neither on disk timing nor on how the text is split into steps.
    const double ts = now_ms();
    std::vector<uint32_t> row(idx.size(), kNo);
    for (uint32_t g : cpu_ids) {
      const Grp& q = grp[g % c_.experts];
      for (size_t t = 0; t < q.tk.size(); ++t) row[q.tk[t]] = static_cast<uint32_t>(q.first + t);
    }
    for (uint32_t i = 0; i < idx.size(); ++i)
      if (row[i] != kNo) cpu::axpy(w[i], tmp_d_.data() + size_t(row[i]) * H, cpu_out_.data() + size_t(i / K) * H, H);
    st_.sum_ms += now_ms() - ts;
    std::memcpy(hf + lay_.h_cpu, cpu_out_.data(), size_t(T) * H * 4);
    st_.cpu_ms += now_ms() - t0;
  }
  if (layer == 0) {
    const float d = std::exp2(-float(T) / o_.ram_half_life);
    for (float& v : recent_) v *= d;
  }
  if (layer == 0 && (since_decay_ += T) >= o_.decay_tokens) {
    since_decay_ = 0;
    for (float& v : freq_) v *= 0.5f;
  }
  return r;
}

}  // namespace sub4
