// CPU (AVX2) and GPU (fused GEMM) kernels for every weight type against an FP64 reference built from
// dequant_row, on payloads quantized by packer/quants.py:  test_kernels KERNELS.bin [--bench]
// With a second argument KVQ4.bin the GPU's KV-cache quantizer must also match quants.py bit for bit.
//   KERNELS.bin: b"S4KN", u32 count, then per case: u32 qtype, rows, cols, nbytes; payload; f32 dequantized[rows*cols]
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "cpu/cpu_kernels.h"
#include "util/thread_pool.h"
#include "vk/gpu_ops.h"

using namespace sub4;

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
const char* name(uint32_t q) { return q == 0 ? "F32" : q == 2 ? "BF16" : q == 10 ? "Q4_0" : q == 11 ? "Q3_0" : q == 12 ? "IQ2_P" : q == 13 ? "TQ1_8" : q == 14 ? "Q8_0" : "?"; }

// GPU KV quantizer vs packer/quants.py. A code may differ only where x/d + 8.5 sits on an integer boundary to
// within float rounding (GLSL division is not correctly rounded); anything else is a bug.
bool check_kv(const char* path, vk::Context& ctx, vk::Kernels& k, vk::Stream& st) {
  struct KvPC { uint32_t x, st, p0, T, kvh, hd, ctx; };
  std::ifstream f(path, std::ios::binary);
  char m[4];
  uint32_t sh[2];
  if (!f.read(m, 4) || std::memcmp(m, "S4KV", 4)) return false;
  f.read(reinterpret_cast<char*>(sh), 8);
  const uint32_t rows = sh[0], hd = sh[1], nb = hd / 32, rw = hd / 64 * 9, kvh = 2, T = rows / kvh;
  std::vector<float>   x(size_t(rows) * hd);
  std::vector<uint8_t> q(size_t(rows) * nb * 18);
  f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * 4));
  f.read(reinterpret_cast<char*>(q.data()), static_cast<std::streamsize>(q.size()));
  std::string err;
  vk::Buffer a, s, h, rb;
  constexpr VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (!f || !ctx.alloc(x.size() * 4, U, vk::Placement::DeviceLocal, a, &err) || !ctx.alloc(size_t(rows) * rw * 4, U, vk::Placement::DeviceLocal, s, &err) ||
      !ctx.alloc(64, U, vk::Placement::HostStaging, h, &err) || !ctx.alloc(s.size, 0, vk::Placement::HostReadback, rb, &err) ||
      !ctx.upload(a, x.data(), x.size() * 4, &err)) {
    std::printf("kv fixture: %s\n", err.c_str());
    return false;
  }
  const VkDescriptorSet set = k.make_set(h, a, s, h);
  VkCommandBuffer cb = st.begin();
  k.run(cb, vk::Op::KvStore, set, KvPC{0, 0, 0, T, kvh, hd, T}, vk::Kernels::groups(rows * (hd / 64)));
  vk::Kernels::barrier(cb);
  const VkBufferCopy c{0, 0, s.size};
  vk::vkCmdCopyBuffer(cb, s.buf, rb.buf, 1, &c);
  vk::Kernels::barrier(cb);
  st.wait(st.submit(cb));
  std::vector<uint32_t> got(s.size / 4);
  std::memcpy(got.data(), rb.mapped, s.size);
  uint64_t bad_d = 0, edge = 0, bad = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t* g = got.data() + size_t((r % kvh) * T + r / kvh) * rw;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t* e = q.data() + (size_t(r) * nb + b) * 18;
      uint16_t d;
      std::memcpy(&d, e, 2);
      bad_d += d != static_cast<uint16_t>(g[b / 2] >> (16 * (b & 1)));
      const float* v = x.data() + size_t(r) * hd + b * 32;
      float mx = 0;
      for (int i = 0; i < 32; ++i) if (std::fabs(v[i]) > std::fabs(mx)) mx = v[i];
      for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t want = i < 16 ? e[2 + i] & 15 : e[2 + i - 16] >> 4, have = g[nb / 2 + b * 4 + i / 8] >> (4 * (i % 8)) & 15;
        if (want == have) continue;
        const double u = double(v[i]) / (double(mx) / -8.0) + 8.5;
        (std::fabs(u - std::round(u)) < 4e-6 && std::abs(int(want) - int(have)) == 1 ? edge : bad)++;
      }
    }
  }
  for (vk::Buffer* b : {&a, &s, &h, &rb}) ctx.free(*b);
  std::printf("KV Q4_0 quantizer vs quants.py: %u values, scale mismatches %llu, boundary codes %llu, wrong codes %llu\n", rows * hd,
              (unsigned long long)bad_d, (unsigned long long)edge, (unsigned long long)bad);
  return !bad_d && !bad;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::ifstream f(argv[1], std::ios::binary);
  char m[4];
  uint32_t count = 0;
  if (!f.read(m, 4) || std::memcmp(m, "S4KN", 4)) { std::printf("FAIL: bad fixture\n"); return 1; }
  f.read(reinterpret_cast<char*>(&count), 4);

  std::string err;
  vk::Context ctx;
  vk::Kernels k;
  vk::Stream  st;
  const bool gpu = ctx.init({}, &err);
  if (!gpu) std::printf("no GPU (%s): CPU kernels only\n", err.c_str());
  if (gpu && (!k.init(ctx, {}, &err) || !st.init(ctx, ctx.compute_queue(), ctx.compute_family(), &err))) {
    std::printf("FAIL: %s\n", err.c_str());
    return 1;
  }
  ThreadPool tp;
  bool ok = true;
  std::mt19937 rng(3);
  std::normal_distribution<float> nd;
  for (uint32_t c = 0; c < count; ++c) {
    uint32_t h[4];
    f.read(reinterpret_cast<char*>(h), 16);
    const QType q = static_cast<QType>(h[0]);
    const uint32_t rows = h[1], cols = h[2], T = 3;
    std::vector<uint8_t> w(h[3]);
    std::vector<float>   d(size_t(rows) * cols), row(cols), x(size_t(T) * cols), y(size_t(T) * rows);
    f.read(reinterpret_cast<char*>(w.data()), h[3]);
    f.read(reinterpret_cast<char*>(d.data()), static_cast<std::streamsize>(d.size() * 4));
    if (!f || w.size() != cpu::payload_bytes(q, rows, cols)) { std::printf("FAIL: truncated fixture\n"); return 1; }
    for (float& v : x) v = nd(rng);

    double deq = 0;
    for (uint32_t r = 0; r < rows; ++r) {
      cpu::dequant_row(q, w.data(), rows, cols, r, row.data());
      for (uint32_t i = 0; i < cols; ++i) deq = std::max(deq, std::fabs(double(row[i]) - d[size_t(r) * cols + i]));
    }
    std::vector<double> ref(size_t(T) * rows), mag(size_t(T) * rows);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t i = 0; i < cols; ++i) {
          const double p = double(d[size_t(r) * cols + i]) * x[size_t(t) * cols + i];
          ref[size_t(t) * rows + r] += p;
          mag[size_t(t) * rows + r] += std::fabs(p);
        }
    auto rel = [&](const float* v) {  // error relative to sum |w x|, the natural scale of rounding in a dot product
      double e = 0;
      for (size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::fabs(v[i] - ref[i]) / std::max(mag[i], 1e-30));
      return e;
    };
    for (uint32_t t = 0; t < T; ++t) cpu::gemv(q, w.data(), rows, cols, 0, rows, x.data() + size_t(t) * cols, y.data() + size_t(t) * rows);
    const double ce = rel(y.data());
    double ge = 0, gms = 0, cms = 1e9;
    const uint32_t parts = (rows + 31) / 32;
    for (int it = 0; it < 20; ++it) {
      const double t0 = now_ms();
      tp.parallel_for(parts, [&](uint32_t p) { cpu::gemv(q, w.data(), rows, cols, p * 32, std::min(rows, p * 32 + 32), x.data(), y.data() + p * 32); });
      cms = std::min(cms, now_ms() - t0);
    }
    cpu::X16 x16;
    std::vector<float> y16(y);
    for (uint32_t t = 0; t < T; ++t) {
      x16.set(x.data() + size_t(t) * cols, cols);
      cpu::gemv16(q, w.data(), rows, cols, 0, rows, x16, y16.data() + size_t(t) * rows);
    }
    double ie = 0;  // error / its strict bound: half a rounding step of x per weight, plus float rounding
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t r = 0; r < rows; ++r) {
        double bound = 1e-6 * mag[size_t(t) * rows + r] + 1e-30;
        for (uint32_t s = 0; s < cols; s += 256) {
          double mx = 0, sw = 0;
          for (uint32_t i = s; i < std::min(cols, s + 256); ++i) {
            mx = std::max(mx, std::fabs(double(x[size_t(t) * cols + i])));
            sw += std::fabs(double(d[size_t(r) * cols + i]));
          }
          bound += 0.5 * mx / 32767 * sw;
        }
        ie = std::max(ie, std::fabs(y16[size_t(t) * rows + r] - ref[size_t(t) * rows + r]) / bound);
      }
    x16.set(x.data(), cols);
    double one = 1e9, one16 = 1e9;  // one thread
    for (int it = 0; it < 20; ++it) {
      const double t0 = now_ms();
      cpu::gemv(q, w.data(), rows, cols, 0, rows, x.data(), y.data());
      one = std::min(one, now_ms() - t0);
      const double t1 = now_ms();
      cpu::gemv16(q, w.data(), rows, cols, 0, rows, x16, y.data());
      one16 = std::min(one16, now_ms() - t1);
    }
    if (gpu) {
      vk::Buffer wb, ab, sb, hb, rb;
      constexpr VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      const uint64_t words = cpu::gpu_words(q, rows, cols);
      const uint32_t yo = (T * cols + 15) / 16 * 16;
      std::vector<uint32_t> gw(words);
      cpu::to_gpu(q, w.data(), rows, cols, gw.data());
      if (!ctx.alloc(words * 4, U, vk::Placement::DeviceLocal, wb, &err) || !ctx.alloc((yo + T * rows) * 4ull, U, vk::Placement::DeviceLocal, ab, &err) ||
          !ctx.alloc(64, U, vk::Placement::DeviceLocal, sb, &err) || !ctx.alloc(yo * 4ull, U, vk::Placement::HostStaging, hb, &err) ||
          !ctx.alloc(T * rows * 4ull, 0, vk::Placement::HostReadback, rb, &err) || !ctx.upload(wb, gw.data(), words * 4, &err)) {
        std::printf("FAIL: %s\n", err.c_str());
        return 1;
      }
      std::memcpy(hb.mapped, x.data(), x.size() * 4);
      const VkDescriptorSet set = k.make_set(wb, ab, sb, hb);
      const vk::Op op = static_cast<vk::Op>(static_cast<uint32_t>(vk::Op::GemmF32) + static_cast<uint32_t>(cpu::gpu_type(q)));
      VkCommandBuffer cb = st.begin();
      const VkBufferCopy c0{0, 0, x.size() * 4}, c1{yo * 4ull, 0, T * rows * 4ull};
      vk::vkCmdCopyBuffer(cb, hb.buf, ab.buf, 1, &c0);
      vk::Kernels::barrier(cb);
      const vk::GemmPC pc{0, 0, yo, rows, cols, cols, rows, 0xFFFFFFFFu};
      k.gemm(cb, op, set, pc, T);
      vk::Kernels::barrier(cb);
      vk::vkCmdCopyBuffer(cb, ab.buf, rb.buf, 1, &c1);
      vk::Kernels::barrier(cb);
      st.wait(st.submit(cb));
      ge = rel(static_cast<const float*>(rb.mapped));
      const int reps = 50;
      cb = st.begin();
      for (int i = 0; i < reps; ++i) { k.gemm(cb, op, set, pc, 1); vk::Kernels::barrier(cb); }
      const double t0 = now_ms();
      st.wait(st.submit(cb));
      gms = (now_ms() - t0) / reps;
      for (vk::Buffer* b : {&wb, &ab, &sb, &hb, &rb}) ctx.free(*b);
    }
    const bool good = deq <= 1e-7 && ce <= 1e-6 && ie <= 1 && ge <= 1e-6;
    ok = ok && good;
    std::printf("%-6s %5ux%-5u dequant_err %.1e  cpu_err %.1e  int16_err/bound %.2f  gpu_err %.1e | cpu %.3f ms (%.1f GB/s, %.1f GMAC/s; 1 thread %.1f, int16 %.1f GMAC/s), gpu %.3f ms (%.1f GB/s) %s\n", name(h[0]),
                rows, cols, deq, ce, ie, ge, cms, w.size() / cms * 1e-6, double(rows) * cols / cms * 1e-6, double(rows) * cols / one * 1e-6, double(rows) * cols / one16 * 1e-6, gms, gms > 0 ? w.size() / gms * 1e-6 : 0.0, good ? "ok" : "FAIL");
  }
  for (const uint32_t n : {16u, 256u, 512u, 2048u}) {  // Walsh-Hadamard transform, CPU and GPU, against the definition
    const uint32_t T = 3;
    std::vector<float> x(size_t(T) * n), y(x.size());
    for (float& v : x) v = nd(rng);
    std::vector<double> ref(x.size());
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t i = 0; i < n; ++i) {
        double s = 0;
        for (uint32_t j = 0; j < n; ++j) s += (std::popcount(i & j) & 1 ? -1.0 : 1.0) * x[size_t(t) * n + j];
        ref[size_t(t) * n + i] = s / std::sqrt(double(n));
      }
      cpu::hadamard(x.data() + size_t(t) * n, y.data() + size_t(t) * n, n);
    }
    auto worst = [&](const float* v) {
      double e = 0;
      for (size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::fabs(v[i] - ref[i]));
      return e;
    };
    const double ce = worst(y.data());
    double ge = 0;
    if (gpu) {
      vk::Buffer ab, hb, rb;
      constexpr VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      const uint64_t bytes = x.size() * 4;
      if (!ctx.alloc(bytes * 2, U, vk::Placement::DeviceLocal, ab, &err) || !ctx.alloc(bytes, U, vk::Placement::HostStaging, hb, &err) ||
          !ctx.alloc(bytes, 0, vk::Placement::HostReadback, rb, &err)) {
        std::printf("FAIL: %s\n", err.c_str());
        return 1;
      }
      std::memcpy(hb.mapped, x.data(), bytes);
      struct { uint32_t x, y, n; } pc{0, T * n, n};
      const VkDescriptorSet set = k.make_set(hb, ab, ab, hb);
      VkCommandBuffer cb = st.begin();
      const VkBufferCopy c0{0, 0, bytes}, c1{bytes, 0, bytes};
      vk::vkCmdCopyBuffer(cb, hb.buf, ab.buf, 1, &c0);
      vk::Kernels::barrier(cb);
      k.run(cb, vk::Op::Hadamard, set, pc, T);
      vk::Kernels::barrier(cb);
      vk::vkCmdCopyBuffer(cb, ab.buf, rb.buf, 1, &c1);
      vk::Kernels::barrier(cb);
      st.wait(st.submit(cb));
      ge = worst(static_cast<const float*>(rb.mapped));
      for (vk::Buffer* b : {&ab, &hb, &rb}) ctx.free(*b);
    }
    const bool good = ce < 1e-5 && ge < 1e-5;
    ok = ok && good;
    std::printf("hadamard %4u: cpu_err %.1e, gpu_err %.1e %s\n", n, ce, ge, good ? "ok" : "FAIL");
  }
  if (argc > 2 && std::string(argv[2]) == "--cold") {  // RAM-resident experts: 384 MiB walked once, never in cache
    for (const QType q : {QType::Q4_0, QType::Q3_0, QType::IQ2_P, QType::TQ1_8}) {
      const uint32_t R = 512, C = 2048, kRows = 64;
      const uint64_t pb = cpu::payload_bytes(q, R, C), n = (384ull << 20) / pb;
      std::vector<uint8_t> buf(pb * n);
      for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i * 2654435761u >> 24) % 243 & 0x3F;
      if (q == QType::IQ2_P) {
        const float pal[4] = {-127.0f, -38.0f, 38.0f, 127.0f};
        for (uint64_t e = 0; e < n; ++e) std::memcpy(buf.data() + e * pb, pal, 16);
      }
      std::vector<float> xx(C);
      for (float& v : xx) v = nd(rng);
      cpu::X16 xi;
      xi.set(xx.data(), C);
      for (unsigned th : {1u, 2u, 4u, 6u, 9u, 10u}) {
        ThreadPool p(th);
        for (int big = 0; big < 2; ++big) {  // all at once / 8 matrices per parallel_for, like one MoE layer
          const uint32_t per = R / kRows, grp = big ? 8u : static_cast<uint32_t>(n);
          std::vector<float> out(size_t(n) * R);
          const double t0 = now_ms();
          for (uint64_t g = 0; g + grp <= n; g += grp)
            p.parallel_for(grp * per, [&](uint32_t j) {
              const uint64_t e = g + j / per;
              const uint32_t r0 = j % per * kRows;
              cpu::gemv16(q, buf.data() + e * pb, R, C, r0, r0 + kRows, xi, out.data() + e * R + r0);
            });
          const double ms = now_ms() - t0;
          std::printf("cold %-6s %2u threads %s: %5.1f GMAC/s, %5.1f GB/s\n", name(static_cast<uint32_t>(q)), th, big ? "by layer" : "bulk    ", double(n) * R * C / ms * 1e-6, double(pb) * n / ms * 1e-6);
        }
      }
    }
    return 0;
  }
  if (gpu && argc > 2) ok = check_kv(argv[2], ctx, k, st) && ok;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
