// PLE lookup benchmark over Win32 Direct I/O, run under a Job Object RAM limit (8GB-PC mode: 4,608 MiB).
//
//   test_direct_io [--size-mib 1024] [--row-bytes 5760] [--lookups 100000] [--batch 32] [--qd 64]
//                  [--ram-limit-mib 4608] [--file PATH] [--keep] [--no-buffered-compare]
//
// 1. Proves the Job Object limit is really enforced (child process under a 128 MiB limit: 64 MiB commit
//    succeeds, 512 MiB commit fails).
// 2. Puts itself under JOB_OBJECT_LIMIT_PROCESS_MEMORY and runs random PLE-row lookups (uniform = all cold,
//    then Zipf with a RAM-pinned hot set) through FILE_FLAG_NO_BUFFERING + IOCP. Every row is verified.
// 3. Reports rows/s, MB/s, latency percentiles, process peak commit, and the machine's file-cache growth
//    (compared with plain buffered ReadFile, which is what mmap-like access does to an 8GB PC).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "io/direct_io.h"
#include "io/job_limits.h"

#include <windows.h>

using namespace sub4::io;

namespace {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t kTableOffset = 4096;  // pretend the table sits after a header

uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Content of the bench file: 8-byte word at absolute offset o is splitmix(o / 8).
void expected(uint64_t off, uint8_t* out, size_t n) {
  const uint64_t w0 = off / 8, w1 = (off + n + 7) / 8;
  size_t pos = 0;
  for (uint64_t w = w0; w < w1; ++w) {
    uint64_t v = splitmix(w);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
    for (int k = 0; k < 8; ++k) {
      const uint64_t o = w * 8 + k;
      if (o >= off && o < off + n) out[pos++] = b[k];
    }
  }
}

struct Args {
  uint64_t size_mib = 1024, ram_limit_mib = 4608;
  uint32_t row_bytes = 5760, batch = 32, qd = 64;
  uint64_t lookups = 100000;
  std::string file;
  bool keep = false, buffered_compare = true;
  long long child_alloc_mib = -1;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--size-mib") a.size_mib = std::stoull(next());
    else if (k == "--row-bytes") a.row_bytes = static_cast<uint32_t>(std::stoul(next()));
    else if (k == "--lookups") a.lookups = std::stoull(next());
    else if (k == "--batch") a.batch = static_cast<uint32_t>(std::stoul(next()));
    else if (k == "--qd") a.qd = static_cast<uint32_t>(std::stoul(next()));
    else if (k == "--ram-limit-mib") a.ram_limit_mib = std::stoull(next());
    else if (k == "--file") a.file = next();
    else if (k == "--keep") a.keep = true;
    else if (k == "--no-buffered-compare") a.buffered_compare = false;
    else if (k == "--child-alloc-mib") a.child_alloc_mib = std::stoll(next());
    else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); std::exit(2); }
  }
  return a;
}

int fails = 0;
void check(bool ok, const char* what) {
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++fails;
}

bool make_file(const std::wstring& path, uint64_t bytes) {
  WIN32_FILE_ATTRIBUTE_DATA fa;
  if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fa) &&
      ((uint64_t(fa.nFileSizeHigh) << 32) | fa.nFileSizeLow) == bytes) {
    std::printf("  reusing bench file (%llu MiB)\n", (unsigned long long)(bytes / MiB));
    return true;
  }
  HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    std::printf("  cannot create bench file: %s\n", last_error_string(GetLastError()).c_str());
    return false;
  }
  constexpr uint64_t kStep = 8 * MiB;
  AlignedBuffer buf(kStep);
  auto t0 = std::chrono::steady_clock::now();
  for (uint64_t off = 0; off < bytes; off += kStep) {
    auto* w = reinterpret_cast<uint64_t*>(buf.data());
    for (uint64_t i = 0; i < kStep / 8; ++i) w[i] = splitmix(off / 8 + i);
    DWORD put = 0;
    if (!WriteFile(h, buf.data(), static_cast<DWORD>(kStep), &put, nullptr) || put != kStep) {
      std::printf("  write failed: %s\n", last_error_string(GetLastError()).c_str());
      CloseHandle(h);
      return false;
    }
  }
  CloseHandle(h);
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  wrote bench file %llu MiB in %.2fs (%.0f MB/s, unbuffered)\n", (unsigned long long)(bytes / MiB), s,
              bytes / 1e6 / s);
  return true;
}

float pct(std::vector<float> v, double p) {
  if (v.empty()) return 0;
  size_t k = static_cast<size_t>(p * double(v.size() - 1));
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

struct RunResult {
  double seconds = 0;
  uint64_t verified = 0, bad = 0;
};

RunResult run_lookups(PleLookup& ple, const std::vector<uint32_t>& keys, uint32_t batch) {
  const uint32_t rb = ple.row_bytes();
  std::vector<uint8_t> dst(size_t(batch) * rb), exp(rb);
  RunResult r;
  auto t0 = std::chrono::steady_clock::now();
  double io_s = 0;
  for (size_t i = 0; i < keys.size(); i += batch) {
    const size_t n = std::min<size_t>(batch, keys.size() - i);
    std::string err;
    auto a = std::chrono::steady_clock::now();
    if (!ple.fetch(keys.data() + i, n, dst.data(), &err)) {
      std::printf("  fetch failed: %s\n", err.c_str());
      r.bad += n;
      break;
    }
    io_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    for (size_t j = 0; j < n; ++j) {  // verification is outside the timed region
      expected(kTableOffset + uint64_t(keys[i + j]) * rb, exp.data(), rb);
      if (std::memcmp(exp.data(), dst.data() + j * rb, rb) == 0) ++r.verified; else ++r.bad;
    }
  }
  (void)t0;
  r.seconds = io_s;
  return r;
}

void report(const char* name, PleLookup& ple, const RunResult& r, size_t n) {
  auto& st = ple.stats();
  const double rows_s = n / r.seconds;
  std::printf("  %-22s %8.0f rows/s  payload %7.1f MB/s  disk %7.1f MB/s  hits(RAM) %5.1f%%\n", name, rows_s,
              st.payload_bytes / 1e6 / r.seconds, st.disk_bytes / 1e6 / r.seconds, 100.0 * st.ram_hits / n);
  std::printf("  %-22s latency us: p50 %.0f  p90 %.0f  p99 %.0f  max %.0f  (%llu disk reads)\n", "", pct(st.latency_us, .5),
              pct(st.latency_us, .9), pct(st.latency_us, .99), pct(st.latency_us, 1.0),
              (unsigned long long)st.requests);
}

int child_main(long long mib) {
  void* p = VirtualAlloc(nullptr, size_t(mib) * MiB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!p) return 3;
  std::memset(p, 1, size_t(mib) * MiB);
  VirtualFree(p, 0, MEM_RELEASE);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  if (a.child_alloc_mib >= 0) return child_main(a.child_alloc_mib);
  std::setvbuf(stdout, nullptr, _IONBF, 0);

  std::printf("== 1. Job Object enforcement self-test (JOB_OBJECT_LIMIT_PROCESS_MEMORY = 128 MiB)\n");
  wchar_t exe[MAX_PATH];
  GetModuleFileNameW(nullptr, exe, MAX_PATH);
  std::string err;
  int c_small = run_in_memory_limited_job(L"\"" + std::wstring(exe) + L"\" --child-alloc-mib 64", 128 * MiB, &err);
  int c_big = run_in_memory_limited_job(L"\"" + std::wstring(exe) + L"\" --child-alloc-mib 512", 128 * MiB, &err);
  if (!err.empty()) std::printf("  %s\n", err.c_str());
  check(c_small == 0, "child committing 64 MiB under a 128 MiB job limit succeeds");
  check(c_big == 3, "child committing 512 MiB under a 128 MiB job limit is refused");

  std::printf("== 2. Put this process under the 8GB-PC RAM budget: %llu MiB\n", (unsigned long long)a.ram_limit_mib);
  check(limit_current_process_memory(a.ram_limit_mib * MiB, &err), "AssignProcessToJobObject(self)");
  if (!err.empty()) std::printf("  %s\n", err.c_str());

  std::printf("== 3. Bench file\n");
  std::wstring path = a.file.empty() ? L"sub4_ple_bench.bin" : widen(a.file);
  const uint64_t file_bytes = a.size_mib * MiB;
  if (!make_file(path, file_bytes)) return 1;
  DirectFile f;
  if (!f.open(path, &err)) {
    std::printf("  open failed: %s\n", err.c_str());
    return 1;
  }
  const uint64_t rows = (file_bytes - kTableOffset) / a.row_bytes;
  std::printf("  sector=%u  rows=%llu  row_bytes=%u  table=%.1f MiB\n", f.sector(), (unsigned long long)rows,
              a.row_bytes, rows * double(a.row_bytes) / MiB);

  std::mt19937_64 rng(42);
  std::printf("== 4. Uniform random lookups (worst case: every row is cold), qd=%u batch=%u\n", a.qd, a.batch);
  MemSnapshot m0 = mem_snapshot();
  RunResult ru;
  size_t ring_bytes = 0;
  {
    PleLookup ple(f, kTableOffset, a.row_bytes, rows, a.qd);
    ring_bytes = ple.resident_bytes();
    std::uniform_int_distribution<uint64_t> u(0, rows - 1);
    std::vector<uint32_t> keys(a.lookups);
    for (auto& k : keys) k = static_cast<uint32_t>(u(rng));
    ru = run_lookups(ple, keys, a.batch);
    report("uniform/cold", ple, ru, keys.size());
    check(ru.bad == 0 && ru.verified == keys.size(), "every row matches the file content");
  }
  MemSnapshot m1 = mem_snapshot();
  const double direct_cache_growth = (double(m1.system_cache) - double(m0.system_cache)) / MiB;

  std::printf("== 5. Zipf(1.1) lookups with a RAM-pinned hot set (top 5%% of rows)\n");
  {
    PleLookup ple(f, kTableOffset, a.row_bytes, rows, a.qd);
    const uint64_t n_hot = std::max<uint64_t>(1, rows / 20);
    // Popularity rank r -> row id via a fixed permutation, so hot rows are scattered over the file.
    std::vector<uint32_t> perm(rows);
    for (uint32_t i = 0; i < rows; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<uint32_t> hot(perm.begin(), perm.begin() + n_hot);
    std::sort(hot.begin(), hot.end());
    AlignedBuffer hot_rows(size_t(n_hot) * a.row_bytes);
    for (uint64_t i = 0; i < n_hot; ++i) expected(kTableOffset + uint64_t(hot[i]) * a.row_bytes,
                                                  hot_rows.data() + i * a.row_bytes, a.row_bytes);
    ple.set_hot(std::move(hot), std::move(hot_rows));
    std::vector<double> w(rows);
    for (uint64_t i = 0; i < rows; ++i) w[i] = 1.0 / std::pow(double(i + 1), 1.1);
    std::discrete_distribution<uint32_t> zipf(w.begin(), w.end());
    std::vector<uint32_t> keys(a.lookups);
    for (auto& k : keys) k = perm[zipf(rng)];
    RunResult rz = run_lookups(ple, keys, a.batch);
    report("zipf + hot set", ple, rz, keys.size());
    check(rz.bad == 0 && rz.verified == keys.size(), "every row matches (RAM hits and disk reads)");
    std::printf("  resident: ring %.2f MiB + hot set %.2f MiB\n", ring_bytes / double(MiB),
                (ple.resident_bytes() - ring_bytes) / double(MiB));
  }

  double buffered_cache_growth = 0;
  if (a.buffered_compare) {
    std::printf("== 6. Comparison: plain buffered ReadFile (what mmap-style access does to the page cache)\n");
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_RANDOM_ACCESS, nullptr);
    MemSnapshot b0 = mem_snapshot();
    std::uniform_int_distribution<uint64_t> u(0, rows - 1);
    std::vector<uint8_t> row(a.row_bytes);
    const uint64_t n = a.lookups;
    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < n; ++i) {
      LARGE_INTEGER off;
      off.QuadPart = static_cast<LONGLONG>(kTableOffset + u(rng) * a.row_bytes);
      SetFilePointerEx(h, off, nullptr, FILE_BEGIN);
      DWORD got;
      ReadFile(h, row.data(), a.row_bytes, &got, nullptr);
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CloseHandle(h);
    MemSnapshot b1 = mem_snapshot();
    buffered_cache_growth = (double(b1.system_cache) - double(b0.system_cache)) / MiB;
    std::printf("  buffered: %.0f rows/s (single thread, sync)\n", n / s);
  }

  std::printf("== 7. Memory budget\n");
  MemSnapshot m2 = mem_snapshot();
  const uint64_t job_peak = job_peak_process_memory();
  std::printf("  process peak commit   %8.1f MiB   (limit %llu MiB)\n", m2.peak_private_commit / double(MiB),
              (unsigned long long)a.ram_limit_mib);
  std::printf("  job peak memory used  %8.1f MiB\n", job_peak / double(MiB));
  std::printf("  process peak WS       %8.1f MiB\n", m2.peak_working_set / double(MiB));
  std::printf("  I/O ring resident     %8.2f MiB\n", ring_bytes / double(MiB));
  std::printf("  system file cache growth: direct I/O %+.1f MiB vs buffered %+.1f MiB (machine-wide, informational)\n",
              direct_cache_growth, buffered_cache_growth);
  const uint64_t disk_read = uint64_t(a.lookups) * a.row_bytes;
  check(m2.peak_private_commit <= a.ram_limit_mib * MiB, "peak private commit <= RAM budget");
  check(job_peak > 0 && job_peak <= a.ram_limit_mib * MiB, "job-recorded peak <= RAM budget");
  check(ring_bytes <= 64 * MiB, "Direct I/O ring is a small fixed buffer (<= 64 MiB)");
  if (direct_cache_growth > disk_read / double(MiB) / 2)
    std::printf("  [WARN] file cache grew during the Direct I/O run (other processes may be the cause)\n");

  f.close();
  if (!a.keep && a.file.empty()) DeleteFileW(path.c_str());
  std::printf("\n%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails, fails == 1 ? "" : "s");
  return fails ? 1 : 0;
}
