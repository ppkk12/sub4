// End-to-end check of the C++ engine against PyTorch logits written by packer/ref_logits.py.
//
//   test_engine_logits MODEL.sub4 REF.bin [--kv f32|q4] [--tol X] [--batch N] [--ctx N] [--pinned N] [--ram-mib N]
//                      [--vram-experts-mib N] [--vram-limit-mib N] [--churn] [--direct] [--cpu-float] [--need-all-paths] [--dump F32.raw]
//
// Pass 1 is a real multi-turn conversation: each turn's prompt is evaluated on top of the kept state, then the
// reply is generated greedily one token at a time. Logits of every position are compared, and every generated
// token must equal PyTorch's (a mismatch is tolerated only where PyTorch's own top-2 gap is below 2 * tol).
// Pass 2 resets the state and replays all tokens with another batch split: state handling must not depend on it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "io/job_limits.h"
#include "model/engine.h"
#include "model/generate.h"

using namespace sub4;

namespace {
struct Ref {
  uint32_t turns = 0, n = 0, vocab = 0;
  std::vector<uint32_t> plen, glen;
  std::vector<int32_t>  tok;
  std::vector<float>    lg;
  bool load(const char* p) {
    std::ifstream f(p, std::ios::binary);
    char m[4];
    uint32_t ver = 0;
    auto u32 = [&](uint32_t& v) { f.read(reinterpret_cast<char*>(&v), 4); };
    if (!f.read(m, 4) || std::memcmp(m, "S4LG", 4)) return false;
    u32(ver); u32(turns); u32(n); u32(vocab);
    if (ver != 1) return false;
    plen.resize(turns); glen.resize(turns);
    for (uint32_t i = 0; i < turns; ++i) { u32(plen[i]); u32(glen[i]); }
    tok.resize(n);
    lg.resize(size_t(n) * vocab);
    f.read(reinterpret_cast<char*>(tok.data()), n * 4ll);
    f.read(reinterpret_cast<char*>(lg.data()), static_cast<std::streamsize>(lg.size() * 4));
    return f.good();
  }
};

struct Err {
  double   max = 0, sum2 = 0;
  uint64_t cnt = 0;
  uint32_t worst = 0, argmax_bad = 0;
  void row(const float* a, const float* b, uint32_t V, uint32_t pos, double tol) {
    uint32_t ia = 0, ib = 0;
    for (uint32_t i = 0; i < V; ++i) {
      const double e = std::isfinite(a[i]) ? std::fabs(double(a[i]) - b[i]) : 1e30;
      if (e > max) { max = e; worst = pos; }
      sum2 += e * e;
      if (a[i] > a[ia]) ia = i;
      if (b[i] > b[ib]) ib = i;
    }
    cnt += V;
    if (ia != ib && b[ib] - b[ia] > 2 * tol) ++argmax_bad;
  }
  double rms() const { return cnt ? std::sqrt(sum2 / double(cnt)) : 0; }
};
uint32_t argmax(const float* v, uint32_t n) { return static_cast<uint32_t>(std::max_element(v, v + n) - v); }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) { std::printf("usage: test_engine_logits MODEL.sub4 REF.bin [options]\n"); return 2; }
  EngineOptions o;
  o.vram_experts = 2300ull << 20;  // the integrated-GPU default is 0; the GPU expert path must be tested everywhere
  o.ctx = 512;
  o.direct_weights = 0;  // the two-slot rotation, also on integrated GPUs
  o.batch = 16;
  double tol = 1e-3;
  bool need_all = false;
  uint64_t resize_kib = 0;  // shrink the expert cache to this and grow it back, in turn, before every eval
  std::string dump;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    const char* v = i + 1 < argc ? argv[i + 1] : "";
    if (a == "--kv") { o.kv_q4 = std::string(v) == "q4"; ++i; }
    else if (a == "--tol") { tol = std::atof(v); ++i; }
    else if (a == "--batch") { o.batch = std::atoi(v); ++i; }
    else if (a == "--ctx") { o.ctx = std::atoi(v); ++i; }
    else if (a == "--pinned") { o.moe.max_pinned = std::atoi(v); ++i; }
    else if (a == "--cpu-float") o.moe.cpu_int16 = false;
    else if (a == "--direct") o.direct_weights = 1;
    else if (a == "--churn") { o.moe.lfu_factor = 0; o.moe.lfu_margin = 0; o.moe.max_dma_per_layer = 8; }  // replace LFU slots constantly
    else if (a == "--resize-kib") { resize_kib = std::atoll(v); o.moe.ram_expert_max = UINT64_MAX; ++i; }
    else if (a == "--ram-kib") { o.moe.ram_expert_bytes = uint64_t(std::atoll(v)) << 10; ++i; }
    else if (a == "--vram-experts-kib") { o.vram_experts = uint64_t(std::atoll(v)) << 10; ++i; }
    else if (a == "--vram-limit-mib") { o.vram_limit = uint64_t(std::atoll(v)) << 20; ++i; }
    else if (a == "--top-p") { o.moe.top_p = static_cast<float>(std::atof(v)); ++i; }
    else if (a == "--min-experts") { o.moe.min_active = std::atoi(v); ++i; }
    else if (a == "--dump") { dump = v; ++i; }  // pass-2 logits as raw f32, for analysis in Python
    else if (a == "--need-all-paths") need_all = true;
    else { std::printf("unknown option %s\n", a.c_str()); return 2; }
  }
  std::string err;
  if (!io::limit_current_process_memory(io::kRamBudgetBytes, &err)) { std::printf("FAIL job limit: %s\n", err.c_str()); return 1; }
  {
    vk::Context probe;
    if (!probe.init({}, &err)) { std::printf("SKIP: %s\n", err.c_str()); return 77; }
  }
  Ref ref;
  if (!ref.load(argv[2])) { std::printf("FAIL: cannot read %s\n", argv[2]); return 1; }
  try {
    Engine e;
    if (!e.open(io::widen(argv[1]), o, &err)) { std::printf("FAIL open: %s\n", err.c_str()); return 1; }
    const uint32_t V = e.config().vocab;
    if (V != ref.vocab) { std::printf("FAIL: vocab mismatch\n"); return 1; }
    std::printf("%s\n", e.memory_report().c_str());

    std::vector<float> lg(size_t(ref.n) * V);
    Err e1, e2;
    uint32_t pos = 0, gen = 0, same = 0, ties = 0, wrong = 0;
    for (uint32_t t = 0; t < ref.turns; ++t) {
      e.eval(ref.tok.data() + pos, ref.plen[t], lg.data(), true);
      for (uint32_t i = 0; i < ref.plen[t]; ++i) e1.row(lg.data() + size_t(i) * V, ref.lg.data() + size_t(pos + i) * V, V, pos + i, tol);
      pos += ref.plen[t];
      std::vector<float> cur(lg.begin() + size_t(ref.plen[t] - 1) * V, lg.begin() + size_t(ref.plen[t]) * V);
      for (uint32_t g = 0; g < ref.glen[t]; ++g) {
        const int32_t mine = static_cast<int32_t>(argmax(cur.data(), V)), want = ref.tok[pos];
        const float* rl = ref.lg.data() + size_t(pos - 1) * V;
        ++gen;
        if (mine == want) ++same;
        else if (std::abs(rl[want] - rl[mine]) <= 2 * tol) ++ties;
        else ++wrong;
        e.eval(&want, 1, cur.data());
        e1.row(cur.data(), ref.lg.data() + size_t(pos) * V, V, pos, tol);
        ++pos;
      }
    }
    const MoeStats m = e.moe_stats();
    const uint64_t dma = e.ping_pong().dma_copies();
    std::printf("multi-turn : %u turns, %u tokens; logit max_abs_err %.3g (pos %u), rms %.3g; argmax mismatches %u\n", ref.turns, ref.n,
                e1.max, e1.worst, e1.rms(), e1.argmax_bad);
    std::printf("greedy     : %u/%u generated tokens equal PyTorch (%u near-ties, %u wrong)\n", same, gen, ties, wrong);
    std::printf("split-moe  : %llu pairs = pinned %llu + lfu %llu + cpu(RAM) %llu + cpu(disk) %llu; %llu DMA, %llu evictions; lookahead recall %.1f%%\n",
                (unsigned long long)m.routed, (unsigned long long)m.gpu_pinned, (unsigned long long)m.gpu_lfu, (unsigned long long)m.cpu_ram,
                (unsigned long long)m.cpu_disk, (unsigned long long)m.dma_experts, (unsigned long long)m.lfu_evictions,
                m.predicted ? 100.0 * m.predicted_hit / m.predicted : 0.0);
    if (e.ple_io())
      std::printf("ple        : %llu RAM hits, %llu Direct I/O reads\n", (unsigned long long)e.ple_io()->ram_hits,
                  (unsigned long long)e.ple_io()->requests);
    const EngineStats& s = e.stats();
    std::printf("ping-pong  : %llu layer DMAs; %.2f ms/token (gpu wait %.2f, moe %.2f, head %.2f)\n", (unsigned long long)dma,
                s.total_ms / s.tokens, s.gpu_wait_ms / s.tokens, s.moe_ms / s.tokens, s.head_ms / s.tokens);

    e.reset();
    uint32_t resized = 0;
    for (uint32_t at = 0, k = 0; at < ref.n; ++k) {  // splits 1, 7, 13, 1, 7 ... cross every group / conv boundary
      const uint32_t sz[3] = {1, 7, 13}, n = std::min(ref.n - at, sz[k % 3]);
      if (resize_kib) resized += e.resize_expert_cache(k % 2 ? UINT64_MAX : resize_kib << 10);
      e.eval(ref.tok.data() + at, n, lg.data(), true);
      if (!dump.empty())
        std::ofstream(dump, at ? std::ios::binary | std::ios::app : std::ios::binary)
            .write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(size_t(n) * V * 4));
      for (uint32_t i = 0; i < n; ++i) e2.row(lg.data() + size_t(i) * V, ref.lg.data() + size_t(at + i) * V, V, at + i, tol);
      at += n;
    }
    std::printf("resplit    : logit max_abs_err %.3g (pos %u), rms %.3g; argmax mismatches %u\n", e2.max, e2.worst, e2.rms(), e2.argmax_bad);
    // Speculation: one token per step is the baseline; then steps of 1 + draft tokens whose tail is wrong and is taken back.
    std::vector<float> base(size_t(ref.n) * V);
    e.reset();
    for (uint32_t i = 0; i < ref.n; ++i) e.eval(&ref.tok[i], 1, base.data() + size_t(i) * V);
    e.reset();
    double   sp = 0;
    uint64_t bits = 0, rewinds = 0;
    const uint32_t W = e.max_draft() + 1;
    for (uint32_t at = 0, k = 0; W > 1 && at < ref.n; ++k) {
      const uint32_t n = std::min(ref.n - at, 1 + k % W), good = 1 + k / W % n;  // every width with every accepted length
      std::vector<int32_t> t(ref.tok.begin() + at, ref.tok.begin() + at + n);
      for (uint32_t i = good; i < n; ++i) t[i] = static_cast<int32_t>((t[i] + 1 + k) % V);
      e.eval(t.data(), n, lg.data(), true);
      e.rewind(n - good);
      rewinds += n > good;
      for (size_t i = 0; i < size_t(good) * V; ++i) {
        const float a = lg[i], b = base[size_t(at) * V + i];
        sp = std::max(sp, double(std::abs(a - b)));
        bits += a != b;
      }
      at += good;
    }
    std::printf("rewind     : %llu rewinds; logit max_abs_err %.3g against one token per step, %llu values differ\n",
                (unsigned long long)rewinds, sp, (unsigned long long)bits);
    // Greedy generation with drafts must emit the same tokens as without. The lookup text is seeded with the true answer,
    // every 11th token altered, so that accepted, partly accepted and rejected drafts all occur.
    bool gen_ok = true;
    {
      const uint32_t P = std::min(ref.plen[0], 40u), N = 48;
      std::vector<int32_t> plain, spec;
      std::vector<float> l0(V), l1(V);
      const std::vector<int32_t> prompt(ref.tok.begin(), ref.tok.begin() + P);
      PromptLookup none, seeded;
      e.reset();
      e.eval(prompt.data(), P, l0.data());
      generate(e, l0, none, N, 0, Sampler({}), [&](int32_t x) { plain.push_back(x); return false; });
      for (int32_t x : prompt) seeded.push(x);
      for (uint32_t i = 0; i < N; ++i) seeded.push(i % 11 == 10 ? static_cast<int32_t>((plain[i] + 1) % V) : plain[i]);
      for (int32_t x : prompt) seeded.push(x);
      e.reset();
      e.eval(prompt.data(), P, l1.data());
      const GenerateStats g = generate(e, l1, seeded, N, 3, Sampler({}), [&](int32_t x) { spec.push_back(x); return false; });
      double d = 0;
      for (uint32_t i = 0; i < V; ++i) d = std::max(d, double(std::abs(l0[i] - l1[i])));
      gen_ok = plain == spec && d <= tol && g.accepted && g.accepted < g.drafted;
      std::printf("speculative: %s; %llu tokens in %llu steps, %llu/%llu drafts accepted; final logits differ by %.3g\n",
                  plain == spec ? "same tokens as greedy" : "TOKENS DIFFER", (unsigned long long)g.tokens, (unsigned long long)g.steps,
                  (unsigned long long)g.accepted, (unsigned long long)g.drafted, d);
      // The same with sampling: equal seeds must give equal texts with and without drafts.
      std::vector<int32_t> out[2];
      for (int k = 0; k < 2; ++k) {
        PromptLookup look;
        if (k) for (int32_t x : out[0]) look.push(x);
        for (int32_t x : prompt) look.push(x);
        e.reset();
        e.eval(prompt.data(), P, l0.data());
        const GenerateStats gs = generate(e, l0, look, N, k ? 3 : 0, Sampler({0.8f, 0.95f, 20, 7}), [&](int32_t x) { out[k].push_back(x); return false; });
        if (k && !gs.accepted) gen_ok = false;
      }
      std::printf("sampling   : %s with and without drafts\n", out[0] == out[1] ? "same tokens" : "TOKENS DIFFER");
      gen_ok = gen_ok && out[0] == out[1];
    }
    std::printf("memory     : VRAM peak %.1f MiB (limit %llu), process commit peak %.1f MiB (job limit %llu)\n",
                e.context().vram_peak() / 1048576.0, (unsigned long long)(o.vram_limit >> 20), io::job_peak_process_memory() / 1048576.0,
                (unsigned long long)(io::kRamBudgetBytes >> 20));

    bool ok = gen_ok && sp <= tol && e1.max <= tol && e2.max <= tol && !wrong && !e1.argmax_bad && !e2.argmax_bad;
    if (m.routed != m.gpu_pinned + m.gpu_lfu + m.cpu_ram + m.cpu_disk) { std::printf("expert accounting is inconsistent\n"); ok = false; }
    if (resize_kib) std::printf("cache      : resized %u times\n", resized);
    if (resize_kib && resized < 4) { std::printf("the cache was not resized\n"); ok = false; }
    if ((dma == 0) != (o.direct_weights == 1)) { std::printf("wrong layer weight path\n"); ok = false; }
    if ((o.moe.top_p < 1) != (m.skipped > 0)) { std::printf("adaptive top-K skipped %llu pairs\n", (unsigned long long)m.skipped); ok = false; }
    if (need_all && !(m.gpu_pinned && m.gpu_lfu && m.cpu_ram && m.cpu_disk && m.lfu_evictions)) {
      std::printf("not every Split-MoE path was exercised\n");
      ok = false;
    }
    std::printf("%s (tol %.3g)\n", ok ? "PASS" : "FAIL", tol);
    return ok ? 0 : 1;
  } catch (const std::exception& ex) {
    std::printf("FAIL: %s\n", ex.what());
    return 1;
  }
}
