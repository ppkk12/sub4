// Reads a .sub4 written by packer/pack_sub4.py through Direct I/O and checks it end to end:
// header, chunk geometry + CRC32 of every chunk, tiers/pruning, and PLE hot (RAM) / cold (Direct I/O) lookups.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "format/sub4_reader.h"
#include "io/job_limits.h"

using namespace sub4;

static int fails = 0;
static void check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++fails;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: test_sub4_reader FILE.sub4\n");
    return 2;
  }
  {  // memory profiles and the cache size policy
    constexpr uint64_t G = 1ull << 30, M = 1ull << 20;
    check(io::ram_budget_for(8 * G) == 4608 * M && io::ram_budget_for(0) == 4608 * M, "8 GB keeps the 4,608 MiB budget");
    check(io::ram_budget_for(16 * G) == 12 * G && io::ram_budget_for(32 * G) == 24 * G, "larger PCs leave a quarter, at least 4 GiB");
    const uint64_t keep = G, lo = 128 * M, hi = 2 * G;
    check(io::adapt_cache(G, G, keep, lo, hi, true) == G, "enough free RAM: no change");
    check(io::adapt_cache(G, 400 * M, keep, lo, hi, true) == G - 624 * M, "short of RAM: shrink by what is missing");
    check(io::adapt_cache(300 * M, 0, keep, lo, hi, true) == lo && io::adapt_cache(64 * M, 0, keep, lo, hi, true) == 64 * M, "never below the minimum");
    check(io::adapt_cache(G, 4 * G, keep, lo, hi, true) == G + 256 * M && io::adapt_cache(G, 4 * G, keep, lo, hi, false) == G, "grow in steps, only when full");
    check(io::adapt_cache(hi - M, 4 * G, keep, lo, hi, true) == hi && io::adapt_cache(hi, 4 * G, keep, lo, hi, true) == hi, "never above the maximum");
  }
  Sub4File f;
  std::string err;
  if (!f.open(io::widen(argv[1]), &err)) {
    std::printf("open failed: %s\n", err.c_str());
    return 1;
  }
  const auto& h = f.header();
  check(h.n_layers == 4 && h.n_experts == 16 && h.hidden == 256 && h.n_active == 4, "header model fields");
  check(f.meta_json().find("\"format\": \"sub4\"") != std::string::npos, "meta JSON readable");

  size_t crc_ok = 0, with_data = 0;
  io::AlignedBuffer buf;
  for (const auto& c : f.chunks()) {
    if (!c.bytes) continue;
    ++with_data;
    if (f.read_chunk(c, buf, &err)) ++crc_ok; else std::printf("  %s\n", err.c_str());
  }
  check(with_data > 0 && crc_ok == with_data, "CRC32 of all " + std::to_string(with_data) + " chunks matches zlib");

  auto experts = f.find(Kind::Expert);
  size_t pruned = 0, iq2 = 0;
  for (auto* c : experts) {
    pruned += (c->flags & kPruned) ? 1 : 0;
    iq2 += c->qtype == uint16_t(QType::IQ2_P);
  }
  check(experts.size() == 4 * 16 * 3, "192 expert chunks");
  check(pruned == 9, "dead experts pruned (3 experts x 3 projections)");
  check(iq2 > 0, "IQ2_P experts present");
  for (auto* c : experts)
    if (c->qtype == uint16_t(QType::IQ2_P)) {
      check(c->raw_bytes == iq2p_bytes(c->rows, c->cols), "IQ2_P payload size formula agrees with Python");
      break;
    }

  // ---- PLE
  auto cold = f.find(Kind::PleCold), hot = f.find(Kind::PleHot), hidx = f.find(Kind::PleHotIndex);
  check(cold.size() == 1 && hot.size() == 1 && hidx.size() == 1, "PLE chunks present");
  if (cold.size() == 1 && hot.size() == 1 && hidx.size() == 1) {
    io::AlignedBuffer cold_b, hot_b, idx_b;
    f.read_chunk(*cold[0], cold_b, &err);
    f.read_chunk(*hot[0], hot_b, &err);
    f.read_chunk(*hidx[0], idx_b, &err);
    const uint32_t rb = h.ple_row_bytes;
    std::vector<uint32_t> keys(h.ple_hot_rows);
    std::memcpy(keys.data(), idx_b.data(), keys.size() * 4);
    check(std::is_sorted(keys.begin(), keys.end()) && !keys.empty(), "hot index sorted and non-empty");

    io::AlignedBuffer hot_copy(hot_b.size());
    std::memcpy(hot_copy.data(), hot_b.data(), hot_b.size());
    io::PleLookup ple(f.file(), cold[0]->offset, rb, h.ple_rows, 16);
    ple.set_hot(keys, std::move(hot_copy));

    std::vector<uint32_t> q(keys.begin(), keys.end());
    std::mt19937 rng(3);
    for (int i = 0; i < 3000; ++i) q.push_back(rng() % static_cast<uint32_t>(h.ple_rows));
    q.push_back(static_cast<uint32_t>(h.ple_rows - 1));  // last row: read touches the end of the chunk
    std::vector<uint8_t> out(q.size() * rb);
    const bool ok = ple.fetch(q.data(), q.size(), out.data(), &err);
    if (!ok) std::printf("  fetch: %s\n", err.c_str());
    size_t same = 0;
    for (size_t i = 0; i < q.size(); ++i)
      same += std::memcmp(out.data() + i * rb, cold_b.data() + size_t(q[i]) * rb, rb) == 0;
    check(ok && same == q.size(), "PLE lookups (RAM hits + Direct I/O) equal the cold table rows");
    check(ple.stats().ram_hits >= keys.size(), "hot keys served from RAM");
    uint32_t bad = static_cast<uint32_t>(h.ple_rows);
    check(!ple.fetch(&bad, 1, out.data(), &err), "out-of-range key rejected");
  }
  std::printf("%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails, fails == 1 ? "" : "s");
  return fails ? 1 : 0;
}
