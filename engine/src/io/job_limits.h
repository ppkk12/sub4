// Windows Job Object helpers used to *enforce* and *verify* the 8GB-PC RAM budget (4,608 MiB).
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>

namespace sub4::io {

inline constexpr uint64_t kRamBudgetBytes = 4608ull << 20;

// The RAM Sub4 may commit on a PC with this much of it. Up to 10 GiB: the 8GB-PC budget. Above: all but a quarter,
// and at least 4 GiB, stays with Windows and the other programs.
constexpr uint64_t ram_budget_for(uint64_t total) {
  constexpr uint64_t kGiB = 1ull << 30;
  return total <= 10 * kGiB ? kRamBudgetBytes : total - std::max(4 * kGiB, total / 4);
}

// The size the expert cache should have now. Shrinks by what is missing once less than half of `keep_free` is left
// (the next step is paging, which costs far more than cache misses), grows in small steps while there is plenty and
// the cache is full: memory that was just added only leaves the free list when it is first written.
constexpr uint64_t adapt_cache(uint64_t now, uint64_t avail, uint64_t keep_free, uint64_t least, uint64_t most, bool full) {
  constexpr uint64_t kStep = 256ull << 20;
  if (avail < keep_free / 2) {
    const uint64_t cut = keep_free - avail;
    return now > least + cut ? now - cut : std::min(now, least);
  }
  if (full && now < most && avail > keep_free + kStep) return std::min(most, now + std::min(kStep, (avail - keep_free) / 2));
  return now;
}

struct MemSnapshot {
  uint64_t private_commit = 0;       // PagefileUsage (what JOB_OBJECT_LIMIT_PROCESS_MEMORY counts)
  uint64_t peak_private_commit = 0;  // PeakPagefileUsage
  uint64_t working_set = 0;
  uint64_t peak_working_set = 0;
  uint64_t system_cache = 0;         // GetPerformanceInfo().SystemCache, bytes (whole machine)
  uint64_t avail_phys = 0;
  uint64_t page_faults = 0;          // soft + hard, since process start
};

MemSnapshot mem_snapshot();
uint64_t    total_ram();  // physical RAM Windows can use

// Puts the current process in a new job with JOB_OBJECT_LIMIT_PROCESS_MEMORY = limit_bytes.
// The job handle is kept open for the life of the process.
bool limit_current_process_memory(uint64_t limit_bytes, std::string* err = nullptr);
// Peak committed memory the job has recorded for this process (0 if not in a job we created).
uint64_t job_peak_process_memory();

// Runs `cmdline` (a full command line) inside a fresh job limited to limit_bytes, waits for it and
// returns its exit code (or -1 on launch failure).
int run_in_memory_limited_job(const std::wstring& cmdline, uint64_t limit_bytes, std::string* err = nullptr);

}  // namespace sub4::io
