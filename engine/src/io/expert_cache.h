// Fixed-size RAM cache for cold experts. One VirtualAlloc'ed arena is filled directly by overlapped, unbuffered
// reads (no bounce copy, no page cache, no mmap). Experts differ 2.5x in size, so the arena is divided into small
// units and an expert takes as many adjacent ones as it needs; to make room, the run of units whose experts have the
// lowest total score is evicted.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "format/sub4_reader.h"

namespace sub4::io {

struct ExpertEntry {
  const ChunkEntry* c[3] = {};          // gate, up, down
  uint64_t          file_off = 0;       // the three chunks are contiguous in the file
  uint32_t          bytes = 0;          // aligned read length
  uint32_t          part[3] = {};       // byte offset of each projection inside the slot
  bool              present = false;    // false: pruned
  bool              pin_vram = false;
};

class ExpertCache {
 public:
  // score: how much each expert is worth keeping (owned by the caller, may change between calls)
  ExpertCache(const Sub4File& f, const std::vector<ExpertEntry>& experts, const std::vector<float>& score);
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;
  // Starts with budget_bytes; resize() can go up to max_bytes.
  bool init(uint64_t budget_bytes, uint64_t max_bytes, std::string* err);
  // Gives memory back to Windows or takes more. Experts in the part that goes away are dropped. Between steps only;
  // false if an expert there is in use or the memory cannot be committed (the size then stays as it was).
  bool resize(uint64_t bytes);
  void lock_pages() { lock_ = true; }  // before init(): keep the arena in physical RAM (VirtualLock, best effort)
  uint64_t locked_bytes() const { return locked_; }
  bool full() const;  // only gaps are left

  bool resident(uint32_t e) const { return st_[e].ready; }
  bool known(uint32_t e) const { return st_[e].unit >= 0; }  // resident or being read
  // Starts a read if needed. Returns false if pinned experts or reads in flight leave no room. `pin` protects the
  // expert until unpin(); speculative reads pass pin = false and never evict more score than `e` would have if used.
  bool request(uint32_t e, bool pin);
  void unpin(uint32_t e);
  const uint8_t* wait(uint32_t e);  // blocks until the expert is readable
  void poll(uint32_t timeout_ms = 0) { reap(timeout_ms); }

  uint32_t min_experts() const { return static_cast<uint32_t>(owner_.size() / max_units_); }  // that fit at any time
  uint32_t unit_bytes() const { return unit_; }
  uint64_t arena_bytes() const { return owner_.size() * uint64_t(unit_); }
  uint64_t disk_reads() const { return reads_; }
  uint64_t disk_bytes() const { return bytes_; }
  double   read_ms() const { return read_ms_; }  // sum over reads of submit -> seen complete

 private:
  struct State { int32_t unit = -1; uint32_t pins = 0; bool ready = false, loading = false; double t0 = 0; };
  uint32_t units(uint32_t e) const { return (ex_[e].bytes + unit_ - 1) / unit_; }
  uint8_t* at(uint32_t e) { return arena_ + size_t(st_[e].unit) * unit_; }
  void start_read(uint32_t e);
  void reap(uint32_t timeout_ms);

  const Sub4File&                 f_;
  const std::vector<ExpertEntry>& ex_;
  const std::vector<float>&       score_;
  uint8_t*                        arena_ = nullptr;  // address space for max_n_ units, committed up to owner_.size()
  size_t                          max_n_ = 0;
  bool                            lock_ = false;
  uint64_t                        locked_ = 0;
  void lock_range(size_t from, size_t to);  // units
  uint32_t                        unit_ = 4096, max_units_ = 1;
  std::vector<int32_t>            owner_;  // per unit: expert, or -1
  std::vector<State>              st_;     // per expert
  std::vector<uint64_t>           ov_;     // storage for one OVERLAPPED per expert
  void*                           h_ = nullptr;
  void*                           iocp_ = nullptr;
  uint32_t                        in_flight_ = 0;
  uint64_t                        reads_ = 0, bytes_ = 0;
  double                          read_ms_ = 0;
};

}  // namespace sub4::io
