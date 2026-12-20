#include "io/expert_cache.h"

#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace sub4::io {
namespace {
constexpr uint32_t kMaxSpeculative = 16;  // reads in flight above which predictions are dropped
static_assert(sizeof(OVERLAPPED) % sizeof(uint64_t) == 0);
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
OVERLAPPED* ov_at(std::vector<uint64_t>& v, int i) { return reinterpret_cast<OVERLAPPED*>(v.data()) + i; }
}  // namespace

ExpertCache::ExpertCache(const Sub4File& f, const std::vector<ExpertEntry>& ex, const std::vector<float>& score)
    : f_(f), ex_(ex), score_(score), st_(ex.size()) {}

ExpertCache::~ExpertCache() {
  // The kernel still owns the buffers of reads in flight: drain them before the arena goes away.
  while (in_flight_) {
    OVERLAPPED_ENTRY en[16];
    ULONG n = 0;
    if (!GetQueuedCompletionStatusEx(iocp_, en, 16, &n, INFINITE, FALSE)) break;
    in_flight_ -= n;
  }
  if (iocp_) CloseHandle(iocp_);
  if (h_) CloseHandle(h_);
  if (arena_) VirtualFree(arena_, 0, MEM_RELEASE);
}

bool ExpertCache::init(uint64_t budget, uint64_t most, std::string* err) {
  // Unit: the largest one that wastes at most 3% to rounding (large units fragment less).
  uint64_t sum = 0, largest = 4096;
  for (const ExpertEntry& x : ex_)
    if (x.present) { sum += x.bytes; largest = std::max<uint64_t>(largest, x.bytes); }
  for (uint64_t u = (largest + 4095) / 4096 * 4096; u > 4096; u -= 4096) {
    uint64_t used = 0;
    for (const ExpertEntry& x : ex_)
      if (x.present) used += (x.bytes + u - 1) / u * u;
    if (used <= sum + sum * 3 / 100) { unit_ = static_cast<uint32_t>(u); break; }
  }
  max_units_ = static_cast<uint32_t>((largest + unit_ - 1) / unit_);
  uint64_t all = 0;
  for (uint32_t e = 0; e < ex_.size(); ++e) if (ex_[e].present) all += units(e);
  const uint64_t cap = std::max<uint64_t>(all, 2 * max_units_), n = std::min(budget / unit_, cap);
  max_n_ = std::min(std::max(budget, most) / unit_, cap);
  if (n < 2 * max_units_) {
    if (err) *err = "expert RAM budget is smaller than two experts";
    return false;
  }
  arena_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, max_n_ * unit_, MEM_RESERVE, PAGE_READWRITE));
  if (!arena_ || !VirtualAlloc(arena_, n * unit_, MEM_COMMIT, PAGE_READWRITE)) {
    if (err) *err = "cannot commit the expert RAM arena (" + std::to_string(n * unit_ >> 20) + " MiB)";
    return false;
  }
  owner_.assign(n, -1);
  lock_range(0, n);
  ov_.assign(ex_.size() * sizeof(OVERLAPPED) / sizeof(uint64_t), 0);
  HANDLE h = ReOpenFile(f_.file().handle(), GENERIC_READ, FILE_SHARE_READ,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
  if (h == INVALID_HANDLE_VALUE) {
    if (err) *err = "ReOpenFile: " + last_error_string(GetLastError());
    return false;
  }
  h_ = h;
  iocp_ = CreateIoCompletionPort(h_, nullptr, 0, 1);
  if (!iocp_) {
    if (err) *err = "CreateIoCompletionPort: " + last_error_string(GetLastError());
    return false;
  }
  return true;
}

// Memory cleaners and Windows itself trim the working set: the arena's pages are then compressed or written to the page
// file, and every later read into them has to bring them back first.
void ExpertCache::lock_range(size_t from, size_t to) {
  if (!lock_ || to <= from) return;
  SIZE_T lo = 0, hi = 0;
  const HANDLE self = GetCurrentProcess();
  const SIZE_T more = (to - from) * unit_;
  if (!GetProcessWorkingSetSize(self, &lo, &hi) || !SetProcessWorkingSetSize(self, lo + more, std::max(hi, lo + more) + more)) return;
  constexpr size_t kStep = 64ull << 20;
  for (size_t a = from * unit_, end = to * unit_; a < end; a += kStep) {
    const size_t n = std::min(kStep, end - a);
    if (!VirtualLock(arena_ + a, n)) return;
    locked_ += n;
  }
}

bool ExpertCache::full() const {
  // Experts come in several sizes, so gaps always remain: "no free unit" would practically never be true.
  return size_t(std::count(owner_.begin(), owner_.end(), -1)) <= std::max<size_t>(max_units_, owner_.size() / 8);
}

bool ExpertCache::resize(uint64_t bytes) {
  const size_t old = owner_.size(), n = std::clamp<size_t>(bytes / unit_, std::min<size_t>(2 * max_units_, old), max_n_);
  if (n > old) {
    if (!VirtualAlloc(arena_ + old * unit_, (n - old) * unit_, MEM_COMMIT, PAGE_READWRITE)) return false;
    owner_.resize(n, -1);
    lock_range(old, n);
    return true;
  }
  reap(0);
  for (size_t u = n; u < old; ++u)
    if (const int32_t o = owner_[u]; o >= 0 && (st_[o].pins || st_[o].loading)) return false;
  for (size_t u = n; u < old; ++u) {
    const int32_t o = owner_[u];
    if (o < 0) continue;
    const int32_t a = st_[o].unit, k = static_cast<int32_t>(units(o));  // may begin below n
    for (int32_t i = a; i < a + k; ++i) owner_[i] = -1;
    st_[o] = {};
  }
  owner_.resize(n);
  if (n < old) locked_ = std::min<uint64_t>(locked_, n * uint64_t(unit_));
  if (n < old) VirtualFree(arena_ + n * unit_, (old - n) * unit_, MEM_DECOMMIT);
  return true;
}

void ExpertCache::start_read(uint32_t e) {
  const ExpertEntry& x = ex_[e];
  OVERLAPPED* ov = ov_at(ov_, e);
  std::memset(ov, 0, sizeof *ov);
  st_[e].t0 = now_ms();
  ov->Offset = static_cast<DWORD>(x.file_off);
  ov->OffsetHigh = static_cast<DWORD>(x.file_off >> 32);
  if (!ReadFile(h_, at(e), x.bytes, nullptr, ov) && GetLastError() != ERROR_IO_PENDING)
    throw std::runtime_error("expert read: " + last_error_string(GetLastError()));
  ++in_flight_;
  ++reads_;
  bytes_ += x.bytes;
}

bool ExpertCache::request(uint32_t e, bool pin) {
  if (known(e)) {
    if (pin) ++st_[e].pins;
    return true;
  }
  if (!ex_[e].present) throw std::runtime_error("request for a pruned expert");
  if (!pin && in_flight_ >= kMaxSpeculative) return false;
  // Cheapest run of `need` units. Runs start at an expert or a free unit; anything overlapping is evicted whole.
  const int32_t need = static_cast<int32_t>(units(e)), n = static_cast<int32_t>(owner_.size());
  int32_t best = -1;
  float   cost = 0;
  for (int32_t s = 0; s + need <= n;) {
    float   c = 0;
    int32_t u = s, stuck = -1;
    while (u < s + need) {
      const int32_t o = owner_[u];
      if (o < 0) { ++u; continue; }
      u = st_[o].unit + static_cast<int32_t>(units(o));
      if (st_[o].pins || st_[o].loading) { stuck = u; break; }
      c += score_[o];
    }
    if (stuck < 0 && (best < 0 || c < cost)) {
      best = s;
      cost = c;
      if (c == 0) break;
    }
    s = stuck >= 0 ? stuck : owner_[s] < 0 ? s + 1 : st_[owner_[s]].unit + static_cast<int32_t>(units(owner_[s]));
  }
  if (best < 0 || (!pin && cost > score_[e] + 1)) return false;
  for (int32_t u = best; u < best + need; ++u) {
    const int32_t o = owner_[u];
    if (o < 0) continue;
    const int32_t a = st_[o].unit, k = static_cast<int32_t>(units(o));
    for (int32_t i = a; i < a + k; ++i) owner_[i] = -1;
    st_[o] = {};
  }
  for (int32_t u = best; u < best + need; ++u) owner_[u] = static_cast<int32_t>(e);
  st_[e] = {best, pin ? 1u : 0u, false, true, 0};
  start_read(e);
  return true;
}

void ExpertCache::unpin(uint32_t e) { --st_[e].pins; }

void ExpertCache::reap(uint32_t timeout) {
  if (!in_flight_) return;
  OVERLAPPED_ENTRY en[16];
  ULONG n = 0;
  // Like Stream::wait: this thread stays awake for the length of a few reads. Asleep, it and the workers it has to wake
  // next lose more time than the read took (1.17x tokens/s measured).
  constexpr double kSpinMs = 10;
  bool got = false;
  for (const double t0 = timeout ? now_ms() : 0; timeout && !got && now_ms() - t0 < kSpinMs;) {
    got = GetQueuedCompletionStatusEx(iocp_, en, 16, &n, 0, FALSE);
    if (!got) for (int i = 0; i < 64; ++i) _mm_pause();
  }
  if (!got && !GetQueuedCompletionStatusEx(iocp_, en, 16, &n, timeout, FALSE)) {
    if (GetLastError() != WAIT_TIMEOUT) throw std::runtime_error("expert read: " + last_error_string(GetLastError()));
    return;
  }
  for (ULONG i = 0; i < n; ++i) {
    const auto e = static_cast<uint32_t>(en[i].lpOverlapped - ov_at(ov_, 0));
    --in_flight_;
    if (en[i].lpOverlapped->Internal != 0 || en[i].dwNumberOfBytesTransferred != ex_[e].bytes)
      throw std::runtime_error("expert read failed or was short");
    read_ms_ += now_ms() - st_[e].t0;
    st_[e].loading = false;
    st_[e].ready = true;
  }
}

const uint8_t* ExpertCache::wait(uint32_t e) {
  if (!known(e)) throw std::runtime_error("wait for an expert that was not requested");
  while (!st_[e].ready) reap(INFINITE);
  return at(e);
}

}  // namespace sub4::io
