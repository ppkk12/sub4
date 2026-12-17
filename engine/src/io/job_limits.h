// Windows Job Object helpers used to *enforce* and *verify* the 8GB-PC RAM budget (4,608 MiB).
#pragma once
#include <cstdint>
#include <string>

namespace sub4::io {

inline constexpr uint64_t kRamBudgetBytes = 4608ull << 20;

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

// Puts the current process in a new job with JOB_OBJECT_LIMIT_PROCESS_MEMORY = limit_bytes.
// The job handle is kept open for the life of the process.
bool limit_current_process_memory(uint64_t limit_bytes, std::string* err = nullptr);
// Peak committed memory the job has recorded for this process (0 if not in a job we created).
uint64_t job_peak_process_memory();

// Runs `cmdline` (a full command line) inside a fresh job limited to limit_bytes, waits for it and
// returns its exit code (or -1 on launch failure).
int run_in_memory_limited_job(const std::wstring& cmdline, uint64_t limit_bytes, std::string* err = nullptr);

}  // namespace sub4::io
