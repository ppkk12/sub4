#include "model/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <map>
#include <stdexcept>

#include "io/job_limits.h"

namespace sub4 {
namespace {
double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr uint32_t kNo = 0xFFFFFFFFu;
constexpr double   kMiB = 1048576.0;
constexpr uint64_t kMinExpertRam = 128ull << 20;

struct NormPC { uint32_t xo, yo, wo, zo, n, wmod, xs, total, gpt, ts; float m, eps, scale, bias; uint32_t silu_gate; };
struct ElemPC { uint32_t x, y, z, u, n, d0, d1, d2, d3, d4; float f; };
struct ConvPC { uint32_t x, y, wo, ch, k, dil, n; };
struct GdnPC { uint32_t q, k, v, b, a, alog, dt, st, o, T, heads, kheads, vd, vs, dec, del; };
struct ReplayPC { uint32_t snap, k, dec, del, st, T, heads, kheads, vd; };
struct KvPC { uint32_t x, st, p0, T, kvh, hd, ctx; };
struct IdxPC { uint32_t x, wo, st, g0, p0, dim, ratio, tab, rh; float eps; };
struct QsaPC { uint32_t q, st, sc, list, p0, budget, heads, dim, ratio, gmax; };
struct AttnPC { uint32_t q, k, v, list, o, p0, heads, kvh, hd, ctx, budget, ratio; float scale; };
struct PlePC { uint32_t k, q, v, y, hid, streams, total; float f; };

// Bump allocator over word offsets, 64-byte aligned (kernels read x as vec4).
struct Bump {
  uint64_t at = 0;
  uint32_t operator()(uint64_t words) {
    const uint64_t o = at;
    at += (words + 15) / 16 * 16;
    if (at > 0xFFFFFFFFull) throw std::runtime_error("arena exceeds 32-bit word offsets");
    return static_cast<uint32_t>(o);
  }
};
QType qt(const ChunkEntry* c) { return static_cast<QType>(c->qtype); }
}  // namespace

Engine::~Engine() {
  try {
    if (compute_.last()) compute_.wait(compute_.last());
    if (transfer_.last()) transfer_.wait(transfer_.last());
  } catch (...) {}
  moe_.reset();
  pp_.reset();
  if (readback_.buf) ctx_.free(readback_);
}

// ------------------------------------------------------------------ loading
bool Engine::open(const std::wstring& path, const EngineOptions& opt, std::string* err) {
  try {
    opt_ = opt;
    const io::MemSnapshot mem0 = io::mem_snapshot();  // before anything large is committed
    opt_.moe.verify_crc = opt.verify_crc;
    if (!file_.open(path, err)) return false;
    Json meta;
    if (!Json::parse(file_.meta_json(), meta, err) || !ModelConfig::from_meta(meta, cfg_, err)) return false;
    ple_meta_ = meta["ple"];
    opt_.ctx = opt_.ctx / cfg_.ix_ratio * cfg_.ix_ratio;
    if (!opt_.batch || !opt_.ctx) { if (err) *err = "ctx and batch must be positive"; return false; }
    opt_.max_draft = std::min(opt_.max_draft, opt_.batch - 1);
    tp_ = std::make_unique<ThreadPool>(opt_.threads);

    vk::ContextOptions co;
    co.vram_limit = opt_.vram_limit;
    co.scale_to_device = opt_.scale_vram;
    if (!ctx_.init(co, err)) return false;
    vk::KernelParams kp;
    kp.gdn_key_dim = cfg_.gdn_kdim;
    kp.attn_max_tokens = cfg_.ix_budget + cfg_.ix_ratio - 1;
    kp.kv_q4 = opt_.kv_q4;
    kp.hadamard_max = std::max(cfg_.hidden, cfg_.moe_inter);
    if (!kern_.init(ctx_, kp, err) || !compute_.init(ctx_, ctx_.compute_queue(), ctx_.compute_family(), err) ||
        !transfer_.init(ctx_, ctx_.transfer_queue(), ctx_.transfer_family(), err))
      return false;
    pp_ = std::make_unique<vk::PingPong>();
    if (!pp_->init(ctx_, pool_, transfer_, compute_, cfg_.layers + 1, err)) return false;
    if (opt_.profile) {
      if (!prof_.init(ctx_, compute_, err)) return false;
      kern_.set_profiler(&prof_);
      if (!ctx_.has_dedicated_transfer()) pp_->set_profiler(&prof_);
    }
    if (!load_common(err)) return false;
    plan_memory();

    vk::VramPlan plan;
    const bool direct = opt_.direct_weights < 0 ? ctx_.integrated() : opt_.direct_weights > 0;
    plan.slot_bytes = direct ? 4096 : slot_bytes_;
    plan.state_bytes = uint64_t(std::max(state_words_, 16u)) * 4;
    plan.scratch_bytes = uint64_t(a_.words) * 4;
    plan.host_bytes = uint64_t(h_.words) * 4;
    plan.expert_budget = opt_.vram_experts != EngineOptions::kAuto ? opt_.vram_experts : ctx_.integrated() ? 0 : opt_.scale_vram ? UINT64_MAX : 2300ull << 20;
    // Integrated GPU: "VRAM" is system RAM and counts into the process commit, so the two expert pools share what
    // the RAM budget leaves after everything that must be resident. A discrete GPU keeps its full pool.
    constexpr uint64_t kRamReserve = 256ull << 20;  // staging, readback, command buffers, thread stacks, driver
    const uint64_t phys = mem0.avail_phys + mem0.private_commit;
    const uint64_t ram_cap = phys > opt_.free_ram ? phys - opt_.free_ram : 0;
    auto budget_left = [&](uint64_t pending) {
      const uint64_t used = io::mem_snapshot().private_commit + pending + kRamReserve;
      return opt_.ram_budget > used ? opt_.ram_budget - used : 0;
    };
    auto ram_left = [&](uint64_t pending) {
      const uint64_t used = io::mem_snapshot().private_commit + pending + kRamReserve;
      return std::min(budget_left(pending), ram_cap > used + kMinExpertRam ? ram_cap - used : kMinExpertRam);
    };
    if (ctx_.integrated()) {
      uint64_t pending = plan.slot_bytes * 2 + plan.state_bytes + plan.scratch_bytes + plan.host_bytes;
      for (const ChunkEntry& c : file_.chunks()) {
        const Kind k = static_cast<Kind>(c.kind);
        if (k == Kind::Router || k == Kind::LmHead) pending += c.bytes;
      }
      plan.expert_budget = std::min(plan.expert_budget, ram_left(pending) / 3);  // the LFU cache in RAM adapts, so it gets the larger part
    }
    if (!ctx_.alloc(uint64_t(opt_.batch) * cfg_.hidden * 4, 0, vk::Placement::HostReadback, readback_, err)) return false;
    if (!pool_.init(ctx_, kern_, plan, err)) return false;
    if (direct) pp_->use_direct(kern_);
    uint64_t routers = 0, hot = 0, head = 0, experts = 0;
    for (const ChunkEntry& c : file_.chunks()) {
      const Kind k = static_cast<Kind>(c.kind);
      if (k == Kind::Router) routers += c.bytes;
      if (k == Kind::LmHead) head += c.bytes;
      if (k == Kind::PleHot || k == Kind::PleHotIndex) hot += c.bytes;
      if (k == Kind::Expert && c.layer < cfg_.layers) experts += c.bytes;
    }
    // A token needs 16 PLE rows (4 KiB reads, a few ms) but ~300 experts (~1 MiB reads): RAM goes to experts first.
    if (opt_.ple_hot < 0) opt_.ple_hot = ram_left(routers + head + hot) >= std::min(opt_.moe.ram_expert_bytes, experts);
    if (!load_tables(err)) return false;
    // ram_expert_max set by the caller (tests): resizable without the automatic policy
    opt_.moe.ram_expert_max = opt_.adapt ? std::min(opt_.moe.ram_expert_bytes, budget_left(routers)) : std::min(opt_.moe.ram_expert_max, budget_left(routers));
    opt_.moe.ram_expert_bytes = std::min(opt_.moe.ram_expert_bytes, ram_left(routers));
    moe_ = std::make_unique<SplitMoe>(file_, cfg_, opt_.moe, *tp_);
    if (!moe_->init(ctx_, pool_, kern_, compute_, transfer_, ml_, opt_.batch, err)) return false;
    pool_.assert_budget("Engine::open");
    reset();
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

bool Engine::load_common(std::string* err) {
  Json meta;
  if (!Json::parse(file_.meta_json(), meta, err)) return false;
  const auto& names = meta["chunk_names"].arr;
  // "<prefix>layers.N.<rest>" -> [N][rest];  "<prefix>hyper_connection_mixer.<rest>" -> [layers][attn_hyper_connection.<rest>]
  std::vector<std::map<std::string, const ChunkEntry*>> by(cfg_.layers + 1);
  std::map<std::string, const ChunkEntry*> ints;
  for (const ChunkEntry& c : file_.chunks()) {
    const Kind k = static_cast<Kind>(c.kind);
    if (c.tensor_id >= names.size()) continue;
    const std::string& n = names[c.tensor_id].str;
    if ((c.flags & kHadamard) && k != Kind::Expert) { if (err) *err = n + ": only experts may be stored rotated"; return false; }
    if (k == Kind::Embed) embed_c_ = &c;
    if (k == Kind::LmHead) head_c_ = &c;
    if (k == Kind::PleCold) ple_c_ = &c;
    if (k == Kind::Expert || k == Kind::Router || k == Kind::Mtp || k == Kind::Embed || k == Kind::LmHead || k == Kind::PleCold ||
        k == Kind::PleHot || k == Kind::PleHotIndex)
      continue;
    size_t p;
    if ((p = n.find("hyper_connection_mixer.")) != std::string::npos) {
      by[cfg_.layers]["attn_hyper_connection." + n.substr(p + 23)] = &c;
    } else if ((p = n.find("layers.")) != std::string::npos) {
      const size_t dot = n.find('.', p + 7);
      const uint32_t l = static_cast<uint32_t>(std::stoul(n.substr(p + 7, dot - p - 7)));
      if (c.qtype == static_cast<uint16_t>(QType::I64)) ints[n.substr(dot + 1)] = &c;
      else if (l < cfg_.layers) by[l][n.substr(dot + 1)] = &c;
    }
  }
  if (!embed_c_) { if (err) *err = "no embedding in the file"; return false; }
  if (!head_c_) head_c_ = embed_c_;  // tied

  lw_.assign(cfg_.layers + 1, {});
  for (uint32_t l = 0; l <= cfg_.layers; ++l) {
    Bump at;
    std::vector<std::pair<const ChunkEntry*, uint32_t>> load;
    auto find = [&](const std::string& n) {
      auto it = by[l].find(n);
      if (it == by[l].end()) throw std::runtime_error("layer " + std::to_string(l) + ": tensor " + n + " is missing");
      return it->second;
    };
    auto place = [&](const ChunkEntry* c) {
      load.push_back({c, at(cpu::gpu_words(qt(c), c->rows, c->cols))});
      return load.back().second;
    };
    auto mat = [&](const std::string& n, uint32_t rows, uint32_t cols) {
      const ChunkEntry* c = find(n);
      if (c->rows != rows || c->cols != cols || cols % 32)
        throw std::runtime_error(n + ": shape " + std::to_string(c->rows) + "x" + std::to_string(c->cols) + ", expected " +
                                 std::to_string(rows) + "x" + std::to_string(cols));
      return Mat{place(c), rows, cols, static_cast<vk::Op>(static_cast<uint32_t>(vk::Op::GemmF32) + static_cast<uint32_t>(cpu::gpu_type(qt(c))))};
    };
    auto vec = [&](const std::string& n, uint64_t len) {
      const ChunkEntry* c = find(n);
      if (uint64_t(c->rows) * c->cols != len || cpu::gpu_type(qt(c)) != cpu::GpuType::F32)
        throw std::runtime_error(n + ": unexpected size or type");
      return place(c);
    };
    const uint32_t H = cfg_.hidden, CH = cfg_.hc * H, R = cfg_.hc_rank;
    auto hc = [&](const std::string& p, bool inj) {
      Hc h;
      h.norm = vec(p + ".hc_norm.weight", CH);
      h.down = mat(p + ".input_mix_weight_down.weight", R, CH);
      h.up = mat(p + ".input_mix_weight_up.weight", CH, R);
      if (inj) h.inj = mat(p + ".block_inject_weight.weight", cfg_.hc, CH);
      return h;
    };
    LayerW& w = lw_[l];
    w.attn = hc("attn_hyper_connection", l < cfg_.layers);
    if (l < cfg_.layers) {
      w.mlp = hc("mlp_hyper_connection", true);
      if (cfg_.is_full[l]) {
        const uint32_t hd = cfg_.head_dim;
        w.q = mat("self_attn.q_proj.weight", cfg_.heads * hd * 2, H);
        w.k = mat("self_attn.k_proj.weight", cfg_.kv_heads * hd, H);
        w.v = mat("self_attn.v_proj.weight", cfg_.kv_heads * hd, H);
        w.o = mat("self_attn.o_proj.weight", H, cfg_.heads * hd);
        w.ix = mat("self_attn.indexer.index_qk_proj.weight", (cfg_.ix_heads + 1) * cfg_.ix_dim, H);
        w.qn = vec("self_attn.q_norm.weight", hd);
        w.kn = vec("self_attn.k_norm.weight", hd);
        w.ixq = vec("self_attn.indexer.q_layernorm.weight", cfg_.ix_dim);
        w.ixk = vec("self_attn.indexer.k_layernorm.weight", cfg_.ix_dim);
      } else {
        const uint32_t vd = cfg_.gdn_vheads * cfg_.gdn_vdim, ch = 2 * cfg_.gdn_kheads * cfg_.gdn_kdim + vd;
        w.qkv = mat("linear_attn.in_proj_qkv.weight", ch, H);
        w.z = mat("linear_attn.in_proj_z.weight", vd, H);
        w.ga = mat("linear_attn.in_proj_a.weight", cfg_.gdn_vheads, H);
        w.gb = mat("linear_attn.in_proj_b.weight", cfg_.gdn_vheads, H);
        w.gout = mat("linear_attn.out_proj.weight", H, vd);
        w.conv = vec("linear_attn.conv1d.weight", uint64_t(ch) * cfg_.gdn_conv);
        w.alog = vec("linear_attn.A_log", cfg_.gdn_vheads);
        w.dt = vec("linear_attn.dt_bias", cfg_.gdn_vheads);
        w.gnorm = vec("linear_attn.norm.weight", cfg_.gdn_vdim);
      }
      w.sg = mat("mlp.shared_expert.gate_proj.weight", cfg_.shared_inter, H);
      w.su = mat("mlp.shared_expert.up_proj.weight", cfg_.shared_inter, H);
      w.sd = mat("mlp.shared_expert.down_proj.weight", H, cfg_.shared_inter);
      w.sgate = mat("mlp.shared_expert_gate.weight", 1, H);
      if (std::count(cfg_.ple_layers.begin(), cfg_.ple_layers.end(), l)) {
        w.pk = mat("ple.key_proj.weight", CH, cfg_.ple_dim);
        w.pv = mat("ple.value_proj.weight", H, cfg_.ple_dim);
        w.pnk = vec("ple.norm_key.weight", CH);
        w.pnq = vec("ple.norm_query.weight", CH);
        w.pnc = vec("ple.norm_conv.weight", CH);
        w.pconv = vec("ple.conv1d.weight", uint64_t(CH) * cfg_.ple_conv);
      }
    }
    uint32_t* dst = pp_->alloc_layer(l, at.at * 4, err);
    if (!dst) return false;
    slot_bytes_ = std::max(slot_bytes_, at.at * 4);
    for (const auto& [c, off] : load) {
      io::AlignedBuffer buf;
      if (!file_.read_chunk(*c, buf, err, opt_.verify_crc)) return false;
      cpu::to_gpu(qt(c), buf.data(), c->rows, c->cols, dst + off);
    }
  }

  if (!cfg_.ple_layers.empty()) {
    auto ints_of = [&](const char* n, std::vector<int64_t>& out, size_t len) {
      auto it = ints.find(std::string("ple.ple_embedding.") + n);
      io::AlignedBuffer buf;
      std::string e;
      if (it == ints.end() || it->second->raw_bytes != len * 8 || !file_.read_chunk(*it->second, buf, &e, opt_.verify_crc))
        throw std::runtime_error(std::string("PLE table ") + n + " is missing or has the wrong size " + e);
      out.resize(len);
      std::memcpy(out.data(), buf.data(), len * 8);
    };
    const size_t heads = size_t(cfg_.ngram - 1) * cfg_.heads_per_ngram;
    ints_of("layer_multipliers", ng_mult_, cfg_.ngram);
    ints_of("ngram_heads_vocab_sizes", ng_size_, heads);
    ints_of("ngram_heads_offsets", ng_off_, heads);
    for (size_t i = 0; i < heads; ++i)
      if (ng_size_[i] <= 0 || ng_off_[i] < 0 || uint64_t(ng_off_[i]) + uint64_t(ng_size_[i]) > file_.header().ple_rows)
        throw std::runtime_error("PLE hash tables do not fit the PLE table (corrupt file?)");
  }
  return true;
}

bool Engine::load_tables(std::string* err) {
  // Embedding rows are read on demand (one ~1 KiB row per token); lm_head is needed in full for every token.
  const uint64_t erow = cpu::payload_bytes(qt(embed_c_), 1, embed_c_->cols);
  if (qt(embed_c_) == QType::IQ2_P || embed_c_->cols != cfg_.hidden || embed_c_->rows != cfg_.vocab || head_c_->cols != cfg_.hidden) {
    if (err) *err = "unsupported embedding / lm_head layout";
    return false;
  }
  embed_ = std::make_unique<io::PleLookup>(file_.file(), embed_c_->offset, static_cast<uint32_t>(erow), embed_c_->rows, opt_.io_depth);
  if (!file_.read_chunk(*head_c_, head_, err, opt_.verify_crc)) return false;
  ram_tables_ = head_.size() + embed_->resident_bytes();
  if (cfg_.ple_layers.empty()) return true;
  const uint32_t row_len = static_cast<uint32_t>(ple_meta_.number("row_len", 0));
  const size_t heads = ng_size_.size();
  if (!ple_c_ || row_len * heads != cfg_.ple_dim || qt(ple_c_) == QType::IQ2_P) {
    if (err) *err = "PLE table does not match ple_embed_dim";
    return false;
  }
  const FileHeader& h = file_.header();
  ple_ = std::make_unique<io::PleLookup>(file_.file(), ple_c_->offset, h.ple_row_bytes, h.ple_rows, opt_.io_depth);
  auto idx = file_.find(Kind::PleHotIndex), hot = file_.find(Kind::PleHot);
  if (opt_.ple_hot && h.ple_hot_rows && !idx.empty() && !hot.empty()) {
    io::AlignedBuffer ib, hb;
    if (!file_.read_chunk(*idx[0], ib, err, opt_.verify_crc) || !file_.read_chunk(*hot[0], hb, err, opt_.verify_crc)) return false;
    const auto* k = reinterpret_cast<const uint32_t*>(ib.data());
    ram_tables_ += uint64_t(h.ple_hot_rows) * 4;
    ple_->set_hot(std::vector<uint32_t>(k, k + h.ple_hot_rows), std::move(hb));
  }
  ram_tables_ += ple_->resident_bytes();
  return true;
}

void Engine::plan_memory() {
  const uint64_t T = opt_.batch, H = cfg_.hidden, C = cfg_.hc, CH = C * H, I = cfg_.moe_inter, S = cfg_.shared_inter;
  const uint64_t pairs = T * cfg_.active;
  Bump a;
  a_.hs = a(T * CH); a_.n = a(T * CH); a_.lr = a(T * cfg_.hc_rank); a_.lr2 = a(T * cfg_.hc_rank); a_.up = a(T * CH);
  a_.inj_a = a(T * C); a_.inj_m = a(T * C); a_.mix = a(T * H); a_.out = a(T * H);
  const uint64_t kd = uint64_t(cfg_.gdn_kheads) * cfg_.gdn_kdim, vd = uint64_t(cfg_.gdn_vheads) * cfg_.gdn_vdim, ch = 2 * kd + vd;
  a_.qkvh = a((cfg_.gdn_conv - 1 + T) * ch); a_.conv = a(T * ch); a_.gq = a(T * kd); a_.gk = a(T * kd); a_.z = a(T * vd);
  a_.ga = a(T * cfg_.gdn_vheads); a_.gb = a(T * cfg_.gdn_vheads); a_.go = a(T * vd); a_.gn = a(T * vd);
  const uint64_t hd = cfg_.head_dim, qd = cfg_.heads * hd, kvd = cfg_.kv_heads * hd, id = cfg_.ix_dim, nh = cfg_.ix_heads;
  const uint64_t gmax = opt_.ctx / cfg_.ix_ratio, B = cfg_.ix_budget / cfg_.ix_ratio, hist = cfg_.ix_ratio - 1;
  a_.q = a(T * qd * 2); a_.k = a(T * kvd); a_.v = a(T * kvd); a_.qn = a(T * qd); a_.kn = a(T * kvd); a_.qr = a(T * qd);
  a_.kr = a(T * kvd); a_.ao = a(T * qd); a_.ag = a(T * qd);
  a_.ixqk = a(T * (nh + 1) * id); a_.ixh = a((hist + T) * id); a_.ixn = a(T * nh * id); a_.ixr = a(T * nh * id);
  a_.score = a(T * gmax); a_.list = a(T * (B + 1));
  a_.sg = a(T * S); a_.su = a(T * S); a_.sm = a(T * S); a_.so = a(T * H); a_.sgate = a(T);
  a_.eg = a(pairs * I); a_.eu = a(pairs * I); a_.em = a(pairs * I); a_.ed = a(pairs * H); a_.eh = a(T * H);
  if (!cfg_.ple_layers.empty()) {
    const uint64_t ph = uint64_t(cfg_.ple_conv - 1) * cfg_.ngram;
    a_.pe = a(T * cfg_.ple_dim); a_.pk = a(T * CH); a_.pkn = a(T * CH); a_.pq = a(T * CH); a_.pv = a(T * H);
    a_.gv = a(T * CH); a_.gvh = a((ph + T) * CH); a_.pc = a(T * CH);
  }
  a_.words = static_cast<uint32_t>(a.at);

  Bump h;
  h_.rope = h((hist + T) * cfg_.rot_dim); h_.emb = h(T * H); h_.ple = h(T * cfg_.ple_dim);
  ml_.h_pairs = h(pairs); ml_.h_tab = h(pairs); ml_.h_wgt = h(pairs); ml_.h_cpu = h(T * H);
  h_.words = static_cast<uint32_t>(h.at);
  ml_.a_x = a_.mix; ml_.a_h = a_.eh; ml_.a_g = a_.eg; ml_.a_u = a_.eu; ml_.a_m = a_.em; ml_.a_d = a_.ed;

  Bump s;
  const uint64_t W = opt_.max_draft ? opt_.max_draft + 1 : 0;
  const uint64_t kvrow = opt_.kv_q4 ? hd / 64 * 9 : hd;
  for (uint32_t l = 0; l < cfg_.layers; ++l) {
    LayerW& w = lw_[l];
    if (cfg_.is_full[l]) {
      w.st0 = s(cfg_.kv_heads * opt_.ctx * kvrow);
      w.st1 = s(cfg_.kv_heads * opt_.ctx * kvrow);
      w.st2 = s(gmax * id);
      w.st3 = s(hist * id);
      if (W) w.rb_h = s((hist + W) * id);
    } else {
      w.st0 = s(vd * cfg_.gdn_kdim);
      w.st1 = s((cfg_.gdn_conv - 1) * ch);
      if (W) {
        w.rb_s = s(vd * cfg_.gdn_kdim); w.rb_k = s(W * kd); w.rb_dec = s(W * cfg_.gdn_vheads); w.rb_del = s(W * vd);
        w.rb_h = s((cfg_.gdn_conv - 1 + W) * ch);
      }
    }
    if (w.pk.rows) {
      w.ple_state = s(uint64_t(cfg_.ple_conv - 1) * cfg_.ngram * CH);
      if (W) w.rb_ple = s((uint64_t(cfg_.ple_conv - 1) * cfg_.ngram + W) * CH);
    }
  }
  state_words_ = static_cast<uint32_t>(s.at);
}

void Engine::reset() {
  VkCommandBuffer cb = compute_.begin();
  vk::vkCmdFillBuffer(cb, pool_.state().buf, 0, VK_WHOLE_SIZE, 0);
  vk::Kernels::barrier(cb);
  compute_.wait(compute_.submit(cb));
  pos_ = 0;
  hist_.assign(cfg_.ngram - 1, cfg_.eos);
  undo_.clear();
}

void Engine::rewind(uint32_t n) {
  if (!n) return;
  const size_t hn = cfg_.ngram - 1;
  if (undo_.size() < hn + n + 1) throw std::runtime_error("rewind: the latest step cannot be taken back that far");
  const uint32_t keep = static_cast<uint32_t>(undo_.size() - hn) - n, C = cfg_.hc, H = cfg_.hidden;
  const uint32_t kd = cfg_.gdn_kheads * cfg_.gdn_kdim, vd = cfg_.gdn_vheads * cfg_.gdn_vdim, ch = 2 * kd + vd;
  VkCommandBuffer cb = compute_.begin();
  vk::Kernels::barrier(cb);
  // The history after `keep` tokens is a window of the saved inputs. KV rows and index keys past pos_ are never read
  // before they are written again.
  auto window = [&](uint32_t saved, uint32_t state, uint32_t back, uint32_t width) {
    copy(cb, pool_.state(), saved + keep * width, pool_.state(), state, back * width);
  };
  for (uint32_t l = 0; l < cfg_.layers; ++l) {
    const LayerW& w = lw_[l];
    if (cfg_.is_full[l]) {
      window(w.rb_h, w.st3, cfg_.ix_ratio - 1, cfg_.ix_dim);
    } else {
      kern_.run(cb, vk::Op::GdnReplay, pp_->set(0),
                ReplayPC{w.rb_s, w.rb_k, w.rb_dec, w.rb_del, w.st0, keep, cfg_.gdn_vheads, cfg_.gdn_kheads, cfg_.gdn_vdim}, vk::Kernels::groups(vd));
      window(w.rb_h, w.st1, cfg_.gdn_conv - 1, ch);
    }
    if (w.pk.rows) window(w.rb_ple, w.ple_state, (cfg_.ple_conv - 1) * cfg_.ngram, C * H);
  }
  vk::Kernels::barrier(cb);
  compute_.submit(cb);
  hist_.assign(undo_.begin() + keep, undo_.begin() + keep + hn);
  undo_.clear();
  pos_ -= n;
}

// ------------------------------------------------------------------ host-side inputs
void Engine::rope_table(uint32_t T, float* out) const {  // rows for positions pos - (ratio-1) ... pos + T - 1
  const uint32_t rh = cfg_.rot_dim / 2, back = cfg_.ix_ratio - 1;
  for (uint32_t r = 0; r < back + T; ++r) {
    const float p = static_cast<float>(static_cast<int64_t>(pos_) - back + r);
    for (uint32_t i = 0; i < rh; ++i) {
      const float inv = 1.0f / std::pow(static_cast<float>(cfg_.rope_theta), static_cast<float>(2 * i) / cfg_.rot_dim);
      out[r * 2 * rh + i] = std::cos(p * inv);
      out[r * 2 * rh + rh + i] = std::sin(p * inv);
    }
  }
}

void Engine::ple_vectors(const int32_t* ids, uint32_t T, float* out) {
  const uint32_t n = cfg_.ngram, hpn = cfg_.heads_per_ngram, heads = (n - 1) * hpn, len = cfg_.ple_dim / heads;
  std::vector<int32_t> h(hist_);
  h.insert(h.end(), ids, ids + T);
  std::vector<uint32_t> keys(size_t(T) * heads);
  std::vector<int64_t>  tok(n);
  for (uint32_t t = 0; t < T; ++t) {
    const size_t i = t + n - 1;
    bool cut = false;  // an EOS ends the context: everything before it reads as EOS
    tok[0] = h[i];
    for (uint32_t s = 1; s < n; ++s) {
      cut = cut || h[i - s] == cfg_.eos;
      tok[s] = cut ? cfg_.eos : h[i - s];
    }
    uint64_t mix = static_cast<uint64_t>(tok[0]) * static_cast<uint64_t>(ng_mult_[0]);
    for (uint32_t g = 1; g < n; ++g) {
      mix ^= static_cast<uint64_t>(tok[g]) * static_cast<uint64_t>(ng_mult_[g]);
      for (uint32_t k = 0; k < hpn; ++k) {
        const size_t j = size_t(g - 1) * hpn + k;
        int64_t r = static_cast<int64_t>(mix) % ng_size_[j];
        if (r < 0) r += ng_size_[j];
        keys[t * size_t(heads) + j] = static_cast<uint32_t>(r + ng_off_[j]);
      }
    }
  }
  hist_.assign(h.end() - (n - 1), h.end());
  std::vector<uint8_t> raw(keys.size() * ple_->row_bytes());
  std::string e;
  if (!ple_->fetch(keys.data(), keys.size(), raw.data(), &e)) throw std::runtime_error("PLE: " + e);
  for (size_t k = 0; k < keys.size(); ++k)
    cpu::dequant_row(qt(ple_c_), raw.data() + k * ple_->row_bytes(), 1, len, 0, out + k * len);
}

// ------------------------------------------------------------------ recording helpers
void Engine::gemm(VkCommandBuffer cb, VkDescriptorSet set, const Mat& m, uint32_t x, uint32_t y, uint32_t T) const {
  kern_.gemm(cb, m.op, set, {m.wo, x, y, m.rows, m.cols, m.cols, m.rows, kNo}, T);
}
void Engine::rms(VkCommandBuffer cb, VkDescriptorSet set, uint32_t w, uint32_t wmod, uint32_t x, uint32_t y, uint32_t n, uint32_t gpt,
                 uint32_t T, uint32_t xs, uint32_t ts) const {
  if (!xs) xs = n;
  if (!ts) ts = gpt * xs;
  kern_.run(cb, vk::Op::Norm, set, NormPC{x, y, w, kNo, n, wmod, xs, gpt * T, gpt, ts, 1.0f / n, cfg_.eps, 1.0f, 1.0f, 0}, gpt * T);
}
void Engine::elem(VkCommandBuffer cb, VkDescriptorSet set, vk::Op op, uint32_t x, uint32_t y, uint32_t z, uint32_t u, uint32_t n,
                  uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t d4, float f) const {
  kern_.run(cb, op, set, ElemPC{x, y, z, u, n, d0, d1, d2, d3, d4, f}, vk::Kernels::groups(n));
}
void Engine::copy(VkCommandBuffer cb, const vk::Buffer& src, uint32_t so, const vk::Buffer& dst, uint32_t d, uint32_t words) const {
  const VkBufferCopy c{uint64_t(so) * 4, uint64_t(d) * 4, uint64_t(words) * 4};
  if (prof_.on()) prof_.begin(cb, "copy");
  vk::vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, &c);
  if (prof_.on()) prof_.end(cb);
}

// Hyper-connection input side: mix = mean_c(sigmoid(up(silu(down(n)/C))) * n), inj = block_inject(n)
void Engine::hyper(VkCommandBuffer cb, VkDescriptorSet set, const Hc& h, uint32_t inj_out, uint32_t T) const {
  const uint32_t C = cfg_.hc, H = cfg_.hidden;
  const float f = 1.0f / C;
  rms(cb, set, h.norm, C, a_.hs, a_.n, H, C, T);
  vk::Kernels::barrier(cb);
  gemm(cb, set, h.down, a_.n, a_.lr, T);
  if (h.inj.rows) gemm(cb, set, h.inj, a_.n, inj_out, T);
  vk::Kernels::barrier(cb);
  elem(cb, set, vk::Op::Silu, a_.lr, a_.lr2, 0, 0, T * cfg_.hc_rank, 0, 0, 0, 0, 0, f);
  vk::Kernels::barrier(cb);
  gemm(cb, set, h.up, a_.lr2, a_.up, T);
  vk::Kernels::barrier(cb);
  elem(cb, set, vk::Op::Mix, a_.n, a_.mix, 0, a_.up, T * H, H, C, 0, 0, 0, f);
  vk::Kernels::barrier(cb);
}

// Joins shared expert, CPU experts and GPU experts of the previous layer and injects them into the streams.
void Engine::merge(VkCommandBuffer cb, VkDescriptorSet set, const SplitMoe::Result& r, uint32_t T) const {
  const uint32_t C = cfg_.hc, H = cfg_.hidden;
  vk::Kernels::barrier(cb);
  elem(cb, set, vk::Op::Merge, a_.so, a_.out, a_.sgate, a_.ed, T * H, H, r.has_cpu ? ml_.h_cpu : kNo, r.has_gpu ? ml_.h_tab : kNo,
       ml_.h_wgt, cfg_.active);
  vk::Kernels::barrier(cb);
  elem(cb, set, vk::Op::Inject, a_.out, a_.hs, 0, a_.inj_m, T * C * H, H, C, 0, 0, 0, 1.0f / C);
  vk::Kernels::barrier(cb);
}

void Engine::rec_ple(VkCommandBuffer cb, VkDescriptorSet set, const LayerW& w, uint32_t T) {
  const uint32_t C = cfg_.hc, H = cfg_.hidden, CH = C * H, back = (cfg_.ple_conv - 1) * cfg_.ngram;
  copy(cb, pool_.host(), h_.ple, pool_.scratch(), a_.pe, T * cfg_.ple_dim);
  copy(cb, pool_.state(), w.ple_state, pool_.scratch(), a_.gvh, back * CH);
  vk::Kernels::barrier(cb);
  gemm(cb, set, w.pk, a_.pe, a_.pk, T);
  gemm(cb, set, w.pv, a_.pe, a_.pv, T);
  rms(cb, set, w.pnq, C, a_.hs, a_.pq, H, C, T);
  vk::Kernels::barrier(cb);
  rms(cb, set, w.pnk, C, a_.pk, a_.pkn, H, C, T);
  vk::Kernels::barrier(cb);
  kern_.run(cb, vk::Op::PleGate, set, PlePC{a_.pkn, a_.pq, a_.pv, a_.gv, H, C, T * C, 1.0f / std::sqrt(float(H))}, T * C);
  vk::Kernels::barrier(cb);
  rms(cb, set, w.pnc, C, a_.gv, a_.gvh + back * CH, H, C, T);
  vk::Kernels::barrier(cb);
  kern_.run(cb, vk::Op::Conv, set, ConvPC{a_.gvh + back * CH, a_.pc, w.pconv, CH, cfg_.ple_conv, cfg_.ngram, T * CH},
            vk::Kernels::groups(T * CH));
  copy(cb, pool_.scratch(), a_.gvh + T * CH, pool_.state(), w.ple_state, back * CH);
  if (!undo_.empty()) copy(cb, pool_.scratch(), a_.gvh, pool_.state(), w.rb_ple, (back + T) * CH);
  vk::Kernels::barrier(cb);
  elem(cb, set, vk::Op::Add3, a_.gv, a_.hs, a_.pc, 0, T * CH);
  vk::Kernels::barrier(cb);
}

void Engine::rec_gdn(VkCommandBuffer cb, VkDescriptorSet set, const LayerW& w, uint32_t T) {
  const uint32_t kh = cfg_.gdn_kheads, kdim = cfg_.gdn_kdim, vh = cfg_.gdn_vheads, vdim = cfg_.gdn_vdim;
  const uint32_t kd = kh * kdim, vd = vh * vdim, ch = 2 * kd + vd, back = cfg_.gdn_conv - 1;
  const bool save = !undo_.empty();
  copy(cb, pool_.state(), w.st1, pool_.scratch(), a_.qkvh, back * ch);
  if (save) copy(cb, pool_.state(), w.st0, pool_.state(), w.rb_s, vd * kdim);
  gemm(cb, set, w.qkv, a_.mix, a_.qkvh + back * ch, T);
  gemm(cb, set, w.z, a_.mix, a_.z, T);
  gemm(cb, set, w.ga, a_.mix, a_.ga, T);
  gemm(cb, set, w.gb, a_.mix, a_.gb, T);
  vk::Kernels::barrier(cb);
  kern_.run(cb, vk::Op::Conv, set, ConvPC{a_.qkvh + back * ch, a_.conv, w.conv, ch, cfg_.gdn_conv, 1, T * ch}, vk::Kernels::groups(T * ch));
  copy(cb, pool_.scratch(), a_.qkvh + T * ch, pool_.state(), w.st1, back * ch);
  if (save) copy(cb, pool_.scratch(), a_.qkvh, pool_.state(), w.rb_h, (back + T) * ch);
  vk::Kernels::barrier(cb);
  // L2 norm of q and k per key head; q also carries the 1/sqrt(key_dim) scale
  kern_.run(cb, vk::Op::Norm, set,
            NormPC{a_.conv, a_.gq, kNo, kNo, kdim, 1, kdim, T * kh, kh, ch, 1.0f, 1e-6f, 1.0f / std::sqrt(float(kdim)), 1.0f, 0}, T * kh);
  kern_.run(cb, vk::Op::Norm, set,
            NormPC{a_.conv + kd, a_.gk, kNo, kNo, kdim, 1, kdim, T * kh, kh, ch, 1.0f, 1e-6f, 1.0f, 1.0f, 0}, T * kh);
  vk::Kernels::barrier(cb);
  kern_.run(cb, vk::Op::Gdn, set, GdnPC{a_.gq, a_.gk, a_.conv + 2 * kd, a_.gb, a_.ga, w.alog, w.dt, w.st0, a_.go, T, vh, kh, vdim, ch, save ? w.rb_dec : kNo, w.rb_del},
            vk::Kernels::groups(vd));
  if (save) copy(cb, pool_.scratch(), a_.gk, pool_.state(), w.rb_k, T * kd);
  vk::Kernels::barrier(cb);
  kern_.run(cb, vk::Op::Norm, set,
            NormPC{a_.go, a_.gn, w.gnorm, a_.z, vdim, 1, vdim, T * vh, vh, vd, 1.0f / vdim, cfg_.eps, 1.0f, 0.0f, cfg_.gate_silu ? 1u : 0u},
            T * vh);
  vk::Kernels::barrier(cb);
  gemm(cb, set, w.gout, a_.gn, a_.out, T);
  vk::Kernels::barrier(cb);
}

void Engine::rec_attn(VkCommandBuffer cb, VkDescriptorSet set, const LayerW& w, uint32_t T) {
  const uint32_t nh = cfg_.heads, kv = cfg_.kv_heads, hd = cfg_.head_dim, ih = cfg_.ix_heads, id = cfg_.ix_dim, r = cfg_.ix_ratio;
  const uint32_t back = r - 1, rh = cfg_.rot_dim / 2, B = cfg_.ix_budget / r, gmax = opt_.ctx / r;
  const uint32_t tab = h_.rope + back * 2 * rh;  // table row of token 0 of this batch
  gemm(cb, set, w.q, a_.mix, a_.q, T);
  gemm(cb, set, w.k, a_.mix, a_.k, T);
  gemm(cb, set, w.v, a_.mix, a_.v, T);
  gemm(cb, set, w.ix, a_.mix, a_.ixqk, T);
  copy(cb, pool_.state(), w.st3, pool_.scratch(), a_.ixh, back * id);
  vk::Kernels::barrier(cb);
  rms(cb, set, w.qn, 1, a_.q, a_.qn, hd, nh, T, 2 * hd);  // q_proj = [query, output gate] per head
  rms(cb, set, w.kn, 1, a_.k, a_.kn, hd, kv, T);
  rms(cb, set, w.ixq, 1, a_.ixqk, a_.ixn, id, ih, T, id, (ih + 1) * id);
  elem(cb, set, vk::Op::Copy2D, a_.ixqk + ih * id, a_.ixh + back * id, 0, 0, T * id, id, id, (ih + 1) * id);
  kern_.run(cb, vk::Op::KvStore, set, KvPC{a_.v, w.st1, pos_, T, kv, hd, opt_.ctx}, vk::Kernels::groups(T * kv * (hd / 64)));
  vk::Kernels::barrier(cb);
  elem(cb, set, vk::Op::Rope, a_.qn, a_.qr, 0, 0, T * nh * hd, hd, nh, tab, rh);
  elem(cb, set, vk::Op::Rope, a_.kn, a_.kr, 0, 0, T * kv * hd, hd, kv, tab, rh);
  elem(cb, set, vk::Op::Rope, a_.ixn, a_.ixr, 0, 0, T * ih * id, id, ih, tab, rh);
  const uint32_t g0 = pos_ / r, g1 = (pos_ + T) / r;
  kern_.run(cb, vk::Op::IdxKey, set, IdxPC{a_.ixh + back * id, w.ixk, w.st2, g0, pos_, id, r, h_.rope, rh, cfg_.eps}, g1 - g0);
  copy(cb, pool_.scratch(), a_.ixh + T * id, pool_.state(), w.st3, back * id);
  if (!undo_.empty()) copy(cb, pool_.scratch(), a_.ixh, pool_.state(), w.rb_h, (back + T) * id);
  vk::Kernels::barrier(cb);
  kern_.run(cb, vk::Op::KvStore, set, KvPC{a_.kr, w.st0, pos_, T, kv, hd, opt_.ctx}, vk::Kernels::groups(T * kv * (hd / 64)));
  kern_.run(cb, vk::Op::QsaSelect, set, QsaPC{a_.ixr, w.st2, a_.score, a_.list, pos_, B, ih, id, r, gmax}, T);
  vk::Kernels::barrier(cb);
  kern_.run(cb, vk::Op::Attn, set, AttnPC{a_.qr, w.st0, w.st1, a_.list, a_.ao, pos_, nh, kv, hd, opt_.ctx, B, r, 1.0f / std::sqrt(float(hd))},
            nh, T);
  vk::Kernels::barrier(cb);
  elem(cb, set, vk::Op::HeadGate, a_.ao, a_.ag, a_.q, 0, T * nh * hd, hd);
  vk::Kernels::barrier(cb);
  gemm(cb, set, w.o, a_.ag, a_.out, T);
  vk::Kernels::barrier(cb);
}

// ------------------------------------------------------------------ forward
void Engine::step(const int32_t* ids, uint32_t T, float* logits, bool all) {
  const uint32_t H = cfg_.hidden, C = cfg_.hc, L = cfg_.layers;
  const double t0 = now_ms();
  compute_.wait(compute_.last());  // the host-written inputs of the previous step are free again
  undo_.clear();
  if (T > 1 && T <= opt_.max_draft + 1) {  // nothing to take back from a single token
    undo_ = hist_;
    undo_.insert(undo_.end(), ids, ids + T);
  }
  float* hf = pool_.host_f32();
  rope_table(T, hf + h_.rope);
  // The PLE rows (16 small reads per token) are first needed by the PLE layer: read them while the layers before it run.
  std::vector<float> ple_v(ple_ ? size_t(T) * cfg_.ple_dim : 0);
  std::future<void>  ple_done;
  if (ple_) ple_done = std::async(std::launch::async, [&] { ple_vectors(ids, T, ple_v.data()); });
  {
    std::vector<uint32_t> keys(ids, ids + T);
    std::vector<uint8_t>  raw(size_t(T) * embed_->row_bytes());
    std::vector<float>    row(H);
    std::string e;
    if (!embed_->fetch(keys.data(), T, raw.data(), &e)) throw std::runtime_error("embedding: " + e);
    for (uint32_t t = 0; t < T; ++t) {
      cpu::dequant_row(qt(embed_c_), raw.data() + size_t(t) * embed_->row_bytes(), 1, H, 0, row.data());
      std::memcpy(hf + h_.emb + size_t(t) * H, row.data(), H * 4ull);
    }
  }
  st_.io_ms += now_ms() - t0;

  std::vector<float> x(size_t(T) * H);
  auto fetch_mix = [&](VkCommandBuffer cb, uint32_t layer, const vk::Stream::Wait& w) {
    copy(cb, pool_.scratch(), a_.mix, readback_, 0, T * H);
    vk::Kernels::barrier(cb);
    const uint64_t v = compute_.submit(cb, {w});
    pp_->used(layer, v);
    if (layer < L) pp_->prefetch(layer + 1);
    const double tw = now_ms();
    compute_.wait(v);
    st_.gpu_wait_ms += now_ms() - tw;
    std::memcpy(x.data(), readback_.mapped, x.size() * 4);
  };
  SplitMoe::Result prev;
  for (uint32_t l = 0; l < L; ++l) {
    const LayerW& w = lw_[l];
    const vk::Stream::Wait ready = pp_->ready(l);
    const VkDescriptorSet set = pp_->set(l);
    VkCommandBuffer cb = compute_.begin();
    if (l == 0) {
      vk::Kernels::barrier(cb);
      elem(cb, set, vk::Op::Repeat, h_.emb, a_.hs, 0, 0, T * C * H, H, C);
      vk::Kernels::barrier(cb);
    } else {
      merge(cb, set, prev, T);
    }
    if (w.pk.rows) {
      const double tp = now_ms();
      ple_done.get();
      std::memcpy(hf + h_.ple, ple_v.data(), ple_v.size() * 4);
      st_.io_ms += now_ms() - tp;
      rec_ple(cb, set, w, T);
    }
    hyper(cb, set, w.attn, a_.inj_a, T);
    if (cfg_.is_full[l]) rec_attn(cb, set, w, T);
    else rec_gdn(cb, set, w, T);
    elem(cb, set, vk::Op::Inject, a_.out, a_.hs, 0, a_.inj_a, T * C * H, H, C, 0, 0, 0, 1.0f / C);
    vk::Kernels::barrier(cb);
    hyper(cb, set, w.mlp, a_.inj_m, T);
    gemm(cb, set, w.sg, a_.mix, a_.sg, T);
    gemm(cb, set, w.su, a_.mix, a_.su, T);
    gemm(cb, set, w.sgate, a_.mix, a_.sgate, T);
    vk::Kernels::barrier(cb);
    elem(cb, set, vk::Op::SwiGlu, a_.sg, a_.sm, a_.su, 0, T * cfg_.shared_inter);
    vk::Kernels::barrier(cb);
    gemm(cb, set, w.sd, a_.sm, a_.so, T);
    fetch_mix(cb, l, ready);
    const double tm = now_ms();
    prev = moe_->run(l, x.data(), T);
    st_.moe_ms += now_ms() - tm;
  }
  {
    const vk::Stream::Wait ready = pp_->ready(L);
    VkCommandBuffer cb = compute_.begin();
    merge(cb, pp_->set(L), prev, T);
    hyper(cb, pp_->set(L), lw_[L].attn, a_.inj_a, T);
    fetch_mix(cb, L, ready);
    pp_->prefetch(0);
  }
  pos_ += T;

  if (logits) {
    const double th = now_ms();
    const uint32_t kRows = 1024, V = cfg_.vocab, parts = (V + kRows - 1) / kRows, first = all ? 0 : T - 1;
    std::vector<cpu::X16> x16(T - first);
    for (uint32_t t = first; t < T; ++t) x16[t - first].exact = !opt_.moe.cpu_int16, x16[t - first].set(x.data() + size_t(t) * H, H);
    tp_->parallel_for((T - first) * parts, [&](uint32_t j) {
      const uint32_t t = first + j / parts, r0 = j % parts * kRows, r1 = std::min(V, r0 + kRows);
      cpu::gemv16(qt(head_c_), head_.data(), V, H, r0, r1, x16[t - first], logits + size_t(t - first) * V + r0);
    });
    st_.head_ms += now_ms() - th;
  }
  pool_.assert_budget("Engine::step");
  if (prof_.on()) {
    transfer_.wait(transfer_.last());
    compute_.wait(compute_.last());
    prof_.collect();
  }
  st_.tokens += T;
  ++st_.steps;
  st_.total_ms += now_ms() - t0;
}

// The free memory at start-up says little about the next hour: other programs come and go.
void Engine::adapt_memory() {
  if (!opt_.adapt || ++adapt_in_ < 4) return;
  adapt_in_ = 0;
  io::ExpertCache& c = moe_->cache();
  const uint64_t now = c.arena_bytes();
  const uint64_t to = io::adapt_cache(now, io::mem_snapshot().avail_phys, opt_.free_ram, kMinExpertRam, opt_.moe.ram_expert_max, c.full());
  if (to != now) c.resize(to);
}

void Engine::eval(const int32_t* tokens, size_t n, float* logits, bool all) {
  if (pos_ + n > opt_.ctx) throw std::runtime_error("context is full (" + std::to_string(opt_.ctx) + " tokens)");
  for (size_t i = 0; i < n; ++i)
    if (tokens[i] < 0 || static_cast<uint32_t>(tokens[i]) >= cfg_.vocab) throw std::runtime_error("token id out of range");
  for (size_t i = 0; i < n;) {
    const uint32_t T = static_cast<uint32_t>(std::min<size_t>(opt_.batch, n - i));
    const bool last = i + T == n;
    adapt_memory();
    step(tokens + i, T, all ? logits + i * cfg_.vocab : last ? logits : nullptr, all);
    i += T;
  }
}

std::string Engine::memory_report() const {
  char s[640];
  std::snprintf(s, sizeof s,
                "%s\n  experts in VRAM: %u pinned + %u LFU slots\n"
                "RAM: common weights (staging) %.1f, lm_head + PLE + I/O rings %.1f, expert cache + routers %.1f MiB (arena %.1f MiB in units of %u KiB, %.1f locked)",
                pool_.report().c_str(), moe_->pinned(), moe_->lfu_slots(), pp_->host_bytes() / kMiB, ram_tables_ / kMiB,
                moe_->ram_bytes() / kMiB, moe_->cache().arena_bytes() / kMiB, moe_->cache().unit_bytes() >> 10, moe_->cache().locked_bytes() / kMiB);
  return s;
}

}  // namespace sub4
