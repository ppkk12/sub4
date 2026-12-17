// Win32 Direct I/O: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + IOCP, fixed 4 KiB-aligned ring.
// No mmap, no OS page cache: resident memory is exactly the ring (+ whatever the caller pins).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sub4::io {

// VirtualAlloc'd, page-aligned (so sector-aligned for any sector size <= 4096... and 64 KiB granular).
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  explicit AlignedBuffer(size_t bytes) { reset(bytes); }
  ~AlignedBuffer();
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;
  AlignedBuffer(AlignedBuffer&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
  AlignedBuffer& operator=(AlignedBuffer&& o) noexcept;
  void     reset(size_t bytes);
  uint8_t* data() const { return p_; }
  size_t   size() const { return n_; }

 private:
  uint8_t* p_ = nullptr;
  size_t   n_ = 0;
};

class DirectFile {
 public:
  DirectFile() = default;
  ~DirectFile();
  DirectFile(const DirectFile&) = delete;
  DirectFile& operator=(const DirectFile&) = delete;

  // Opens read-only with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS.
  bool open(const std::wstring& path, std::string* err = nullptr);
  void close();
  bool     is_open() const { return h_ != nullptr; }
  void*    handle() const { return h_; }
  uint64_t size() const { return size_; }
  uint32_t sector() const { return sector_; }  // >= 4096, power of two

  // Synchronous aligned read (offset, bytes and dst must be sector aligned). For headers / tests.
  bool read_aligned(uint64_t offset, void* dst, uint32_t bytes, std::string* err = nullptr) const;
  // Unaligned convenience read through a temporary aligned bounce buffer.
  bool read(uint64_t offset, void* dst, size_t bytes, std::string* err = nullptr) const;

 private:
  void*    h_ = nullptr;
  uint64_t size_ = 0;
  uint32_t sector_ = 4096;
};

struct IoStats {
  uint64_t requests = 0;
  uint64_t disk_bytes = 0;     // sector-aligned bytes actually read
  uint64_t payload_bytes = 0;  // bytes the caller asked for
  uint64_t ram_hits = 0;       // served from the pinned hot set
  std::vector<float> latency_us;  // per disk request, submit -> completion
};

// A fixed ring of `slots` aligned buffers of `slot_bytes`, with up to `slots` reads in flight on one IOCP.
class IoRing {
 public:
  using Done = std::function<void(uint32_t slot, uint64_t tag, const uint8_t* data, uint32_t bytes)>;

  IoRing(const DirectFile& f, uint32_t slots, uint32_t slot_bytes);
  ~IoRing();
  IoRing(const IoRing&) = delete;
  IoRing& operator=(const IoRing&) = delete;

  bool     ok() const { return iocp_ != nullptr; }
  uint32_t slots() const { return slots_; }
  uint32_t slot_bytes() const { return slot_bytes_; }
  uint32_t in_flight() const { return in_flight_; }
  size_t   resident_bytes() const { return buf_.size(); }

  // Submits a read of `bytes` at `offset` (both sector aligned, bytes <= slot_bytes). Returns false if
  // no slot is free. Slots are recycled automatically once `Done` returns.
  bool submit(uint64_t offset, uint32_t bytes, uint64_t tag, std::string* err = nullptr);
  // Waits up to timeout_ms for at least one completion; calls `done` for each. Returns #completed, -1 on error.
  int  wait(uint32_t timeout_ms, const Done& done, std::string* err = nullptr);

  IoStats& stats() { return stats_; }

 private:
  struct Slot;
  const DirectFile&  f_;
  void*              h_ = nullptr;     // own handle (ReOpenFile) bound to iocp_
  void*              iocp_ = nullptr;
  uint32_t           slots_, slot_bytes_;
  uint32_t           in_flight_ = 0;
  AlignedBuffer      buf_;
  std::vector<Slot*> slot_;
  std::vector<uint32_t> free_;
  IoStats            stats_;
};

// PLE row lookup: rows of `row_bytes` packed back to back at `table_offset` (rows are NOT sector aligned).
// Hot rows (sorted keys + their bytes) are served from RAM; the rest via Direct I/O with `queue_depth`
// reads in flight.
class PleLookup {
 public:
  PleLookup(const DirectFile& f, uint64_t table_offset, uint32_t row_bytes, uint64_t rows, uint32_t queue_depth);

  void set_hot(std::vector<uint32_t> sorted_keys, AlignedBuffer rows);
  // Copies rows of `keys[i]` into dst + i*row_bytes. Returns false on I/O error or key out of range.
  bool fetch(const uint32_t* keys, size_t n, uint8_t* dst, std::string* err = nullptr);

  size_t   resident_bytes() const { return ring_.resident_bytes() + hot_rows_.size(); }
  uint32_t row_bytes() const { return row_bytes_; }
  IoStats& stats() { return ring_.stats(); }

 private:
  const DirectFile&     f_;
  uint64_t              table_offset_;
  uint32_t              row_bytes_;
  uint64_t              rows_;
  IoRing                ring_;
  std::vector<uint32_t> hot_keys_;
  AlignedBuffer         hot_rows_;
};

std::wstring widen(const std::string& s);
std::string  last_error_string(unsigned long code);

}  // namespace sub4::io
