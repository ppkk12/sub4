// fused_iq2_gemv.comp test runner.
//
//   test_fused_iq2_gemv [--rows 16384 --cols 8192] [--iters 50] [--fixture iq2p_gemv.bin] [--no-baseline]
//
// 1. Correctness: random IQ2_P matrices of awkward shapes, for every subgroup size the device allows,
//    checked against an FP32/FP64 CPU reference (dequantize, then dot). Reports max_abs_err.
// 2. Python fixture (optional): a matrix quantized by packer/quants.py, checked against numpy's y.
// 3. Bandwidth: GB/s of the fused 2-bit kernel vs a plain FP32 GEMV, timed with GPU timestamps.
// 4. VRAM budget: Sub4's DEVICE_LOCAL usage stays <= 3,584 MiB and an over-budget request is refused.
// Exit 77 = skipped (no usable Vulkan 1.3 GPU).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "sub4/sub4_format.h"
#include "vk/vk_context.h"
#include "spv_fused_iq2_gemv.h"
#include "spv_gemv_f32.h"

using namespace sub4;
using namespace sub4::vk;

namespace {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint32_t kLocal = 64;
constexpr uint32_t kRowsPerSubgroup = 4;  // ROWS in fused_iq2_gemv.comp
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++fails;
}

struct Iq2pHost {
  uint32_t rows = 0, cols = 0;
  std::vector<uint8_t> payload;  // exact .sub4 IQ2_P chunk payload
  Iq2pView view() const { return iq2p_view(payload.data(), rows, cols); }
};

Iq2pHost random_iq2p(uint32_t rows, uint32_t cols, std::mt19937& rng) {
  Iq2pHost m;
  m.rows = rows;
  m.cols = cols;
  m.payload.assign(iq2p_bytes(rows, cols), 0);
  auto v = iq2p_view(m.payload.data(), rows, cols);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  float pal[4] = {-0.95f + 0.1f * u(rng), -0.35f + 0.1f * u(rng), 0.25f + 0.1f * u(rng), 0.85f + 0.1f * u(rng)};
  std::memcpy(const_cast<float*>(v.palette), pal, 16);
  auto* codes = const_cast<uint32_t*>(v.codes);
  for (uint64_t i = 0; i < uint64_t(rows) * cols / 16; ++i) codes[i] = rng();
  auto* subs = const_cast<uint32_t*>(v.subscales);
  auto* d = const_cast<uint16_t*>(v.d);
  for (uint64_t b = 0; b < v.n_blocks; ++b) {
    subs[b] = rng();
    d[b] = float_to_half(0.002f + 0.05f * u(rng));
  }
  return m;
}

// CPU reference: dequantize to FP32 exactly like the format defines, accumulate in FP64.
void reference(const Iq2pHost& m, const std::vector<float>& x, std::vector<double>& y, std::vector<double>& l1) {
  auto v = m.view();
  y.assign(m.rows, 0.0);
  l1.assign(m.rows, 0.0);
  for (uint32_t r = 0; r < m.rows; ++r) {
    double acc = 0, a1 = 0;
    for (uint32_t j = 0; j < m.cols; ++j) {
      const uint64_t g = uint64_t(r) * m.cols + j, b = g / 256;
      const uint32_t code = (v.codes[g / 16] >> (2 * (g % 16))) & 3u;
      const uint32_t s = (v.subscales[b] >> (4 * ((g % 256) / 32))) & 15u;
      const float w = half_to_float(v.d[b]) * float(s + 1) * (1.0f / 16.0f) * v.palette[code];
      acc += double(w) * x[j];
      a1 += std::fabs(double(w) * x[j]);
    }
    y[r] = acc;
    l1[r] = a1;
  }
}

struct GpuIq2p {
  Buffer codes, subs, dpk, x, y;
};

bool upload_iq2p(Context& ctx, const Iq2pHost& m, const std::vector<float>& x, GpuIq2p& g, std::string* err) {
  const uint64_t n = uint64_t(m.rows) * m.cols, nb = n / 256;
  const uint8_t* p = m.payload.data() + 16;
  const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  const uint64_t d_bytes = (nb * 2 + 3) / 4 * 4;
  return ctx.alloc(n / 16 * 4, ssbo, Placement::DeviceLocal, g.codes, err) && ctx.upload(g.codes, p, n / 16 * 4, err) &&
         ctx.alloc(nb * 4, ssbo, Placement::DeviceLocal, g.subs, err) && ctx.upload(g.subs, p + n / 16 * 4, nb * 4, err) &&
         ctx.alloc(d_bytes, ssbo, Placement::DeviceLocal, g.dpk, err) &&
         ctx.upload(g.dpk, p + n / 16 * 4 + nb * 4, d_bytes, err) &&
         ctx.alloc(x.size() * 4, ssbo, Placement::DeviceLocal, g.x, err) && ctx.upload(g.x, x.data(), x.size() * 4, err) &&
         ctx.alloc(uint64_t(m.rows) * 4, ssbo, Placement::DeviceLocal, g.y, err);
}

void free_iq2p(Context& ctx, GpuIq2p& g) {
  for (Buffer* b : {&g.codes, &g.subs, &g.dpk, &g.x, &g.y}) ctx.free(*b);
}

struct Push {
  float    pal[4];
  uint32_t rows, cols, pad0, pad1;
};

uint32_t groups_for(const Context& ctx, const Pipeline& p, uint32_t rows, uint32_t rows_per_subgroup = kRowsPerSubgroup) {
  const uint32_t sg = p.subgroup_size ? p.subgroup_size : ctx.subgroup_size();
  const uint32_t rows_per_group = std::max(1u, kLocal / sg) * rows_per_subgroup;
  return std::min<uint32_t>(65535, (rows + rows_per_group - 1) / rows_per_group);
}

// Records `iters` dispatches (with a barrier between them) between two timestamps; returns ms per dispatch.
double time_dispatches(Context& ctx, const std::function<void(VkCommandBuffer)>& one, int iters, std::string* err) {
  VkQueryPool qp = VK_NULL_HANDLE;
  if (ctx.timestamps()) {
    VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    q.queryType = VK_QUERY_TYPE_TIMESTAMP;
    q.queryCount = 2;
    vkCreateQueryPool(ctx.device(), &q, nullptr, &qp);
  }
  auto t0 = std::chrono::steady_clock::now();
  bool ok = ctx.run([&](VkCommandBuffer cb) {
    if (qp) {
      vkCmdResetQueryPool(cb, qp, 0, 2);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    for (int i = 0; i < iters; ++i) {
      one(cb);
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                           0, nullptr, 0, nullptr);
    }
    if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
  }, err);
  double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  double ms = wall_ms / iters;
  if (ok && qp) {
    uint64_t ts[2] = {};
    if (vkGetQueryPoolResults(ctx.device(), qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) ==
        VK_SUCCESS)
      ms = double(ts[1] - ts[0]) * ctx.timestamp_period_ns() * 1e-6 / iters;
  }
  if (qp) vkDestroyQueryPool(ctx.device(), qp, nullptr);
  return ok ? ms : -1.0;
}

void record_iq2(Context&, const Pipeline& p, const Iq2pHost& m, uint32_t groups, VkCommandBuffer cb) {
  Push pc{};
  std::memcpy(pc.pal, m.view().palette, 16);
  pc.rows = m.rows;
  pc.cols = m.cols;
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set, 0, nullptr);
  vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  vkCmdDispatch(cb, groups, 1, 1);
}

struct CaseResult {
  double max_abs_err = 0, max_rel_l1 = 0;
  bool ok = false;
};

CaseResult run_case(Context& ctx, Pipeline& p, const Iq2pHost& m, const std::vector<float>& x,
                    const std::vector<double>& yref, const std::vector<double>& l1, uint32_t groups) {
  CaseResult res;
  std::string err;
  GpuIq2p g;
  if (!upload_iq2p(ctx, m, x, g, &err)) {
    std::printf("  upload: %s\n", err.c_str());
    free_iq2p(ctx, g);
    return res;
  }
  ctx.bind_buffers(p, {&g.codes, &g.subs, &g.dpk, &g.x, &g.y});
  std::vector<float> y(m.rows, NAN);
  bool ok = ctx.run([&](VkCommandBuffer cb) { record_iq2(ctx, p, m, groups, cb); }, &err) &&
            ctx.download(g.y, y.data(), y.size() * 4, &err);
  free_iq2p(ctx, g);
  if (!ok) {
    std::printf("  run: %s\n", err.c_str());
    return res;
  }
  for (uint32_t r = 0; r < m.rows; ++r) {
    const double e = std::fabs(double(y[r]) - yref[r]);
    if (!(e == e)) {  // NaN
      res.max_abs_err = INFINITY;
      break;
    }
    res.max_abs_err = std::max(res.max_abs_err, e);
    res.max_rel_l1 = std::max(res.max_rel_l1, e / std::max(l1[r], 1e-30));
  }
  res.ok = res.max_rel_l1 <= 2e-5;  // fp32 accumulation over <= 8K terms, different summation order
  return res;
}

std::vector<uint32_t> subgroup_sizes(const Context& ctx) {
  std::vector<uint32_t> s;
  if (!ctx.subgroup_size_control()) return {0};
  for (uint32_t v = ctx.min_subgroup(); v <= ctx.max_subgroup() && v <= kLocal; v *= 2) s.push_back(v);
  return s.empty() ? std::vector<uint32_t>{0} : s;
}

bool load_fixture(const std::string& path, Iq2pHost& m, std::vector<float>& x, std::vector<float>& y) {
  std::ifstream f(path, std::ios::binary);
  char magic[4];
  uint32_t hdr[3];
  if (!f.read(magic, 4) || std::memcmp(magic, "IQ2F", 4) || !f.read(reinterpret_cast<char*>(hdr), 12)) return false;
  m.rows = hdr[0];
  m.cols = hdr[1];
  m.payload.resize(hdr[2]);
  x.resize(m.cols);
  y.resize(m.rows);
  return bool(f.read(reinterpret_cast<char*>(m.payload.data()), hdr[2])) &&
         bool(f.read(reinterpret_cast<char*>(x.data()), x.size() * 4)) &&
         bool(f.read(reinterpret_cast<char*>(y.data()), y.size() * 4)) && hdr[2] == iq2p_bytes(m.rows, m.cols);
}
}  // namespace

int main(int argc, char** argv) {
  uint32_t rows = 16384, cols = 8192;
  int iters = 50;
  std::string fixture;
  bool baseline = true;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--rows") rows = static_cast<uint32_t>(std::stoul(next()));
    else if (k == "--cols") cols = static_cast<uint32_t>(std::stoul(next()));
    else if (k == "--iters") iters = std::stoi(next());
    else if (k == "--fixture") fixture = next();
    else if (k == "--no-baseline") baseline = false;
  }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  Context ctx;
  std::string err;
  if (!ctx.init({}, &err)) {
    std::printf("SKIP: %s\n", err.c_str());
    return 77;
  }
  ctx.print_summary();
  std::mt19937 rng(1234);

  auto make_pipe = [&](uint32_t sg, Pipeline& p) {
    const uint32_t xs = std::min<uint32_t>(4096, ctx.max_shared_bytes() / 16);  // shared x capacity, vec4
    return ctx.create_pipeline(spv_fused_iq2_gemv, sizeof(spv_fused_iq2_gemv), 5, sizeof(Push), kLocal, sg, p, &err, xs);
  };

  if (!fixture.empty()) {
    std::printf("== Python fixture: %s\n", fixture.c_str());
    Iq2pHost m;
    std::vector<float> x, ypy;
    check(load_fixture(fixture, m, x, ypy), "fixture readable, payload size matches iq2p_bytes()");
    std::vector<double> yref, l1;
    reference(m, x, yref, l1);
    double cpu_vs_py = 0, scale = 0;
    for (uint32_t r = 0; r < m.rows; ++r) {
      cpu_vs_py = std::max(cpu_vs_py, std::fabs(yref[r] - ypy[r]));
      scale = std::max(scale, std::fabs(double(ypy[r])));
    }
    std::printf("  C++ reference vs numpy: max_abs_err %.3g (|y|max %.3g)\n", cpu_vs_py, scale);
    check(cpu_vs_py <= 1e-5 * std::max(1.0, scale), "C++ IQ2_P decoder == packer/quants.py decoder");
    Pipeline p;
    if (make_pipe(0, p)) {
      CaseResult r = run_case(ctx, p, m, x, yref, l1, groups_for(ctx, p, m.rows));
      std::printf("  GPU vs reference: max_abs_err %.3g, max_err/L1 %.3g\n", r.max_abs_err, r.max_rel_l1);
      check(r.ok, "fused kernel on a Python-packed matrix");
      ctx.destroy(p);
    }
    std::printf("%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
  }

  std::printf("== 1. Correctness vs FP32 reference (every supported subgroup size)\n");
  const uint32_t shapes[][2] = {{1, 256}, {7, 512}, {64, 2048}, {300, 1024}, {513, 2560}, {1000, 4096}, {2048, 768}};
  for (uint32_t sg : subgroup_sizes(ctx)) {
    Pipeline p;
    if (!make_pipe(sg, p)) {
      check(false, "pipeline creation: " + err);
      continue;
    }
    double worst = 0, worst_rel = 0;
    bool all = true;
    for (auto& s : shapes) {
      Iq2pHost m = random_iq2p(s[0], s[1], rng);
      std::vector<float> x(s[1]);
      std::normal_distribution<float> nd;
      for (auto& v : x) v = nd(rng);
      std::vector<double> yref, l1;
      reference(m, x, yref, l1);
      // Also try an undersized dispatch to exercise the grid-stride loop.
      for (uint32_t groups : {groups_for(ctx, p, m.rows), 3u}) {
        CaseResult r = run_case(ctx, p, m, x, yref, l1, groups);
        worst = std::max(worst, r.max_abs_err);
        worst_rel = std::max(worst_rel, r.max_rel_l1);
        if (!r.ok) {
          all = false;
          std::printf("    %ux%u groups=%u: max_abs_err %.3g rel %.3g\n", s[0], s[1], groups, r.max_abs_err, r.max_rel_l1);
        }
      }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "subgroup %s: %zu shapes, max_abs_err %.3g, max_err/L1 %.3g",
                  sg ? std::to_string(sg).c_str() : "default", std::size(shapes), worst, worst_rel);
    check(all, buf);
    ctx.destroy(p);
  }

  std::printf("== 2. Bandwidth: %u x %u (%.1f M weights), %d iterations\n", rows, cols, rows * double(cols) / 1e6, iters);
  {
    Iq2pHost m = random_iq2p(rows, cols, rng);
    std::vector<float> x(cols, 0.5f);
    GpuIq2p g;
    if (!upload_iq2p(ctx, m, x, g, &err)) {
      check(false, "upload bandwidth matrix: " + err);
    } else {
      const double wbytes = double(m.payload.size()), bytes = wbytes + cols * 4.0 + rows * 4.0;
      double best_ms = 1e30;
      uint32_t best_sg = 0;
      for (uint32_t sg : subgroup_sizes(ctx)) {
        Pipeline p;
        if (!make_pipe(sg, p)) continue;
        ctx.bind_buffers(p, {&g.codes, &g.subs, &g.dpk, &g.x, &g.y});
        const uint32_t groups = groups_for(ctx, p, rows);
        time_dispatches(ctx, [&](VkCommandBuffer cb) { record_iq2(ctx, p, m, groups, cb); }, 3, &err);  // warm-up
        double ms = time_dispatches(ctx, [&](VkCommandBuffer cb) { record_iq2(ctx, p, m, groups, cb); }, iters, &err);
        std::printf("  fused IQ2_P  subgroup %-7s %8.3f ms  %7.2f GB/s  (%.2f bits/weight, %.1f MB)\n",
                    sg ? std::to_string(sg).c_str() : "default", ms, bytes / (ms * 1e6), wbytes * 8 / (double(rows) * cols),
                    wbytes / 1e6);
        if (ms > 0 && ms < best_ms) { best_ms = ms; best_sg = sg; }
        ctx.destroy(p);
      }
      free_iq2p(ctx, g);
      check(best_ms < 1e30, "fused kernel timed");
      if (baseline) {
        Buffer w, xb, yb;
        const uint64_t wb = uint64_t(rows) * cols * 4;
        const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        std::vector<float> wf(size_t(rows) * cols, 0.01f);
        if (ctx.alloc(wb, ssbo, Placement::DeviceLocal, w, &err) && ctx.upload(w, wf.data(), wb, &err) &&
            ctx.alloc(cols * 4ull, ssbo, Placement::DeviceLocal, xb, &err) && ctx.upload(xb, x.data(), cols * 4ull, &err) &&
            ctx.alloc(rows * 4ull, ssbo, Placement::DeviceLocal, yb, &err)) {
          wf.clear();
          wf.shrink_to_fit();
          Pipeline p;
          if (ctx.create_pipeline(spv_gemv_f32, sizeof(spv_gemv_f32), 3, 8, kLocal, best_sg, p, &err)) {
            ctx.bind_buffers(p, {&w, &xb, &yb});
            const uint32_t groups = groups_for(ctx, p, rows, 1);
            auto rec = [&](VkCommandBuffer cb) {
              uint32_t pc[2] = {rows, cols};
              vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
              vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set, 0, nullptr);
              vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
              vkCmdDispatch(cb, groups, 1, 1);
            };
            time_dispatches(ctx, rec, 2, &err);
            double ms = time_dispatches(ctx, rec, std::max(5, iters / 5), &err);
            std::printf("  plain FP32   subgroup %-7s %8.3f ms  %7.2f GB/s  (32 bits/weight, %.1f MB)\n",
                        best_sg ? std::to_string(best_sg).c_str() : "default", ms, (wb + cols * 4.0 + rows * 4.0) / (ms * 1e6),
                        wb / 1e6);
            std::printf("  -> fused IQ2_P is %.2fx faster per GEMV than FP32 at the same shape\n", ms / best_ms);
            ctx.destroy(p);
          }
        } else {
          std::printf("  (FP32 baseline skipped: %s)\n", err.c_str());
        }
        ctx.free(w);
        ctx.free(xb);
        ctx.free(yb);
      }
    }
  }

  std::printf("== 3. VRAM budget (%.0f MiB)\n", ctx.vram_limit() / double(MiB));
  std::printf("  Sub4 DEVICE_LOCAL peak %.1f MiB, now %.1f MiB\n", ctx.vram_peak() / double(MiB), ctx.vram_used() / double(MiB));
  check(ctx.vram_peak() <= ctx.vram_limit(), "peak DEVICE_LOCAL usage <= 3,584 MiB");
  {
    Buffer big;
    std::string why;
    const uint64_t over = ctx.vram_limit() - ctx.vram_used() + 64 * MiB;
    const bool refused = !ctx.alloc(over, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Placement::DeviceLocal, big, &why);
    if (!refused) ctx.free(big);
    std::printf("  over-budget request of %.0f MiB -> %s\n", over / double(MiB), refused ? why.c_str() : "ALLOCATED");
    check(refused, "allocation beyond the budget is refused (no silent spill to shared memory)");
  }
  {  // other programs shrink the OS budget below what Sub4 holds: a warning on integrated GPUs, refused on discrete ones
    ContextOptions o;
    o.os_budget_for_test = 1 * MiB;
    o.vram_limit = 64 * MiB;
    Context c2;
    Buffer b, b2;
    std::string why;
    check(c2.init(o, &why), "second context");
    const bool ok = c2.alloc(16 * MiB, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Placement::DeviceLocal, b, &why);
    check(ok == c2.integrated(), "over the OS budget: allowed on an integrated GPU only");
    if (ok) c2.assert_vram_budget("test");  // would end the process
    check(!c2.alloc(64 * MiB, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Placement::DeviceLocal, b2, &why), "the Sub4 limit still holds then");
    if (ok) c2.free(b);
  }
  std::printf("%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails, fails == 1 ? "" : "s");
  return fails ? 1 : 0;
}
