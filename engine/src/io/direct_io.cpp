#include "io/direct_io.h"

#include <windows.h>

#include <algorithm>
#include <cstring>

namespace sub4::io {

namespace {
inline uint64_t align_down(uint64_t x, uint64_t a) { return x / a * a; }
inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

double qpc_us() {
  static const double inv = [] {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return 1e6 / static_cast<double>(f.QuadPart);
  }();
  LARGE_INTEGER t;
  QueryPerformanceCounter(&t);
  return static_cast<double>(t.QuadPart) * inv;
}

void set_err(std::string* err, const std::string& what, DWORD code) {
  if (err) *err = what + ": " + last_error_string(code);
}
}  // namespace

std::wstring widen(const std::string& s) {
  if (s.empty()) return {};
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring w(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
  return w;
}

std::string last_error_string(unsigned long code) {
  char buf[512] = {};
  DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code,
                           MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US), buf, sizeof(buf), nullptr);
  while (n > 0 && (buf[n - 1] == '\r' || buf[n - 1] == '\n')) buf[--n] = 0;
  return "win32 error " + std::to_string(code) + (n ? std::string(" (") + buf + ")" : std::string());
}

// ------------------------------------------------------------------ AlignedBuffer
AlignedBuffer::~AlignedBuffer() { reset(0); }

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& o) noexcept {
  if (this != &o) {
    reset(0);
    p_ = o.p_;
    n_ = o.n_;
    o.p_ = nullptr;
    o.n_ = 0;
  }
  return *this;
}

void AlignedBuffer::reset(size_t bytes) {
  if (p_) VirtualFree(p_, 0, MEM_RELEASE);
  p_ = nullptr;
  n_ = 0;
  if (bytes) {
    p_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (p_) n_ = bytes;
  }
}

// ------------------------------------------------------------------ DirectFile
DirectFile::~DirectFile() { close(); }

void DirectFile::close() {
  if (h_) CloseHandle(h_);
  h_ = nullptr;
  size_ = 0;
}

bool DirectFile::open(const std::wstring& path, std::string* err) {
  close();
  HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    set_err(err, "CreateFileW", GetLastError());
    return false;
  }
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(h, &sz)) {
    set_err(err, "GetFileSizeEx", GetLastError());
    CloseHandle(h);
    return false;
  }
  FILE_STORAGE_INFO si{};
  uint32_t sector = 4096;
  if (GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof(si))) {
    sector = std::max<uint32_t>(sector, si.PhysicalBytesPerSectorForPerformance);
    sector = std::max<uint32_t>(sector, si.LogicalBytesPerSector);
  }
  h_ = h;
  size_ = static_cast<uint64_t>(sz.QuadPart);
  sector_ = sector;
  return true;
}

bool DirectFile::read_aligned(uint64_t offset, void* dst, uint32_t bytes, std::string* err) const {
  if (offset % sector_ || bytes % sector_ || reinterpret_cast<uintptr_t>(dst) % sector_) {
    if (err) *err = "read_aligned: misaligned request";
    return false;
  }
  OVERLAPPED ov{};
  ov.Offset = static_cast<DWORD>(offset);
  ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
  ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  DWORD got = 0;
  BOOL ok = ReadFile(h_, dst, bytes, nullptr, &ov);
  DWORD e = ok ? ERROR_SUCCESS : GetLastError();
  if (ok || e == ERROR_IO_PENDING) {
    ok = GetOverlappedResult(h_, &ov, &got, TRUE);
    e = ok ? ERROR_SUCCESS : GetLastError();
  }
  CloseHandle(ov.hEvent);
  if (!ok && e != ERROR_HANDLE_EOF) {
    set_err(err, "ReadFile", e);
    return false;
  }
  if (got < bytes) std::memset(static_cast<uint8_t*>(dst) + got, 0, bytes - got);  // past EOF
  return true;
}

bool DirectFile::read(uint64_t offset, void* dst, size_t bytes, std::string* err) const {
  constexpr uint64_t kStep = 8ull << 20;
  AlignedBuffer bounce(static_cast<size_t>(kStep + 2ull * sector_));
  if (!bounce.data()) {
    if (err) *err = "out of memory (bounce buffer)";
    return false;
  }
  auto* out = static_cast<uint8_t*>(dst);
  while (bytes) {
    const uint64_t a0 = align_down(offset, sector_);
    const size_t take = static_cast<size_t>(std::min<uint64_t>(bytes, kStep));
    const uint64_t a1 = align_up(offset + take, sector_);
    if (!read_aligned(a0, bounce.data(), static_cast<uint32_t>(a1 - a0), err)) return false;
    std::memcpy(out, bounce.data() + (offset - a0), take);
    out += take;
    offset += take;
    bytes -= take;
  }
  return true;
}

// ------------------------------------------------------------------ IoRing
struct IoRing::Slot {
  OVERLAPPED ov;  // must be first
  uint32_t   index;
  uint64_t   tag;
  uint32_t   bytes;
  double     t_submit;
};

IoRing::IoRing(const DirectFile& f, uint32_t slots, uint32_t slot_bytes)
    : f_(f), slots_(slots), slot_bytes_(static_cast<uint32_t>(align_up(slot_bytes, f.sector()))) {
  buf_.reset(static_cast<size_t>(slots_) * slot_bytes_);
  if (!buf_.data()) return;
  // A handle can be bound to only one completion port, so every ring reads through its own handle.
  HANDLE h = ReOpenFile(f_.handle(), GENERIC_READ, FILE_SHARE_READ,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
  if (h == INVALID_HANDLE_VALUE) return;
  h_ = h;
  iocp_ = CreateIoCompletionPort(h_, nullptr, 0, 1);
  if (!iocp_) return;
  slot_.resize(slots_);
  for (uint32_t i = 0; i < slots_; ++i) {
    slot_[i] = new Slot{};
    slot_[i]->index = i;
    free_.push_back(slots_ - 1 - i);
  }
}

IoRing::~IoRing() {
  // Drain anything still in flight before freeing the buffers it targets.
  while (in_flight_ > 0 && wait(1000, [](uint32_t, uint64_t, const uint8_t*, uint32_t) {}) >= 0) {}
  for (Slot* s : slot_) delete s;
  if (iocp_) CloseHandle(iocp_);
  if (h_) CloseHandle(h_);
}

bool IoRing::submit(uint64_t offset, uint32_t bytes, uint64_t tag, std::string* err) {
  if (free_.empty()) return false;
  if (bytes > slot_bytes_ || offset % f_.sector() || bytes % f_.sector()) {
    if (err) *err = "IoRing::submit: bad request";
    return false;
  }
  const uint32_t i = free_.back();
  Slot* s = slot_[i];
  std::memset(&s->ov, 0, sizeof(s->ov));
  s->ov.Offset = static_cast<DWORD>(offset);
  s->ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
  s->tag = tag;
  s->bytes = bytes;
  s->t_submit = qpc_us();
  if (!ReadFile(h_, buf_.data() + static_cast<size_t>(i) * slot_bytes_, bytes, nullptr, &s->ov)) {
    DWORD e = GetLastError();
    if (e != ERROR_IO_PENDING) {
      set_err(err, "ReadFile(overlapped)", e);
      return false;
    }
  }
  free_.pop_back();
  ++in_flight_;
  ++stats_.requests;
  stats_.disk_bytes += bytes;
  return true;
}

int IoRing::wait(uint32_t timeout_ms, const Done& done, std::string* err) {
  if (in_flight_ == 0) return 0;
  OVERLAPPED_ENTRY ents[64];
  ULONG n = 0;
  if (!GetQueuedCompletionStatusEx(iocp_, ents, 64, &n, timeout_ms, FALSE)) {
    DWORD e = GetLastError();
    if (e == WAIT_TIMEOUT) return 0;
    set_err(err, "GetQueuedCompletionStatusEx", e);
    return -1;
  }
  const double now = qpc_us();
  int completed = 0;
  bool failed = false;
  for (ULONG k = 0; k < n; ++k) {
    Slot* s = reinterpret_cast<Slot*>(ents[k].lpOverlapped);
    --in_flight_;
    const LONG st = static_cast<LONG>(s->ov.Internal);  // NTSTATUS
    if (st != 0 && st != static_cast<LONG>(0x80000011L) /*STATUS_END_OF_FILE*/) {
      if (err) *err = "overlapped read failed, NTSTATUS=" + std::to_string(static_cast<long>(st));
      failed = true;
    } else {
      stats_.latency_us.push_back(static_cast<float>(now - s->t_submit));
      done(s->index, s->tag, buf_.data() + static_cast<size_t>(s->index) * slot_bytes_,
           ents[k].dwNumberOfBytesTransferred);
    }
    free_.push_back(s->index);
    ++completed;
  }
  return failed ? -1 : completed;
}

// ------------------------------------------------------------------ PleLookup
PleLookup::PleLookup(const DirectFile& f, uint64_t table_offset, uint32_t row_bytes, uint64_t rows,
                     uint32_t queue_depth)
    : f_(f), table_offset_(table_offset), row_bytes_(row_bytes), rows_(rows),
      ring_(f, queue_depth, static_cast<uint32_t>(align_up(row_bytes + f.sector() - 1, f.sector()))) {}

void PleLookup::set_hot(std::vector<uint32_t> sorted_keys, AlignedBuffer rows) {
  hot_keys_ = std::move(sorted_keys);
  hot_rows_ = std::move(rows);
}

bool PleLookup::fetch(const uint32_t* keys, size_t n, uint8_t* dst, std::string* err) {
  if (!ring_.ok()) {
    if (err) *err = "PleLookup: ring allocation failed";
    return false;
  }
  const uint32_t sec = f_.sector();
  auto& st = ring_.stats();
  size_t next = 0;
  bool ok = true;
  auto on_done = [&](uint32_t, uint64_t tag, const uint8_t* data, uint32_t got) {
    const uint64_t off = table_offset_ + static_cast<uint64_t>(keys[tag]) * row_bytes_;
    const uint64_t skew = off - align_down(off, sec);
    if (skew + row_bytes_ > got) {
      ok = false;
      if (err) *err = "short read";
      return;
    }
    std::memcpy(dst + tag * row_bytes_, data + skew, row_bytes_);
    st.payload_bytes += row_bytes_;
  };
  while (next < n || ring_.in_flight() > 0) {
    while (next < n) {
      const uint32_t key = keys[next];
      if (key >= rows_) {
        if (err) *err = "PLE key out of range: " + std::to_string(key);
        ok = false;
        next = n;
        break;
      }
      if (!hot_keys_.empty()) {
        auto it = std::lower_bound(hot_keys_.begin(), hot_keys_.end(), key);
        if (it != hot_keys_.end() && *it == key) {
          const size_t slot = static_cast<size_t>(it - hot_keys_.begin());
          std::memcpy(dst + next * row_bytes_, hot_rows_.data() + slot * row_bytes_, row_bytes_);
          ++st.ram_hits;
          st.payload_bytes += row_bytes_;
          ++next;
          continue;
        }
      }
      const uint64_t off = table_offset_ + static_cast<uint64_t>(key) * row_bytes_;
      const uint64_t a0 = align_down(off, sec), a1 = align_up(off + row_bytes_, sec);
      if (!ring_.submit(a0, static_cast<uint32_t>(a1 - a0), next, err)) {
        if (ring_.in_flight() == 0) {  // not a "ring full" condition: a real error
          ok = false;
          next = n;
        }
        break;
      }
      ++next;
    }
    if (ring_.in_flight() > 0 && ring_.wait(INFINITE, on_done, err) < 0) {
      ok = false;
      next = n;
    }
  }
  return ok;
}

}  // namespace sub4::io
