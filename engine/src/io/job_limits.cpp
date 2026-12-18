#include "io/job_limits.h"

#include "io/direct_io.h"

#include <windows.h>
#include <psapi.h>

#include <vector>

namespace sub4::io {

namespace {
HANDLE g_self_job = nullptr;

bool set_limit(HANDLE job, uint64_t limit, std::string* err) {
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
  li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  li.ProcessMemoryLimit = static_cast<SIZE_T>(limit);
  if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li))) {
    if (err) *err = "SetInformationJobObject: " + last_error_string(GetLastError());
    return false;
  }
  return true;
}
}  // namespace

MemSnapshot mem_snapshot() {
  MemSnapshot m;
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  pmc.cb = sizeof(pmc);
  if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
    m.private_commit = pmc.PagefileUsage;
    m.peak_private_commit = pmc.PeakPagefileUsage;
    m.page_faults = pmc.PageFaultCount;
    m.working_set = pmc.WorkingSetSize;
    m.peak_working_set = pmc.PeakWorkingSetSize;
  }
  PERFORMANCE_INFORMATION pi{};
  pi.cb = sizeof(pi);
  if (GetPerformanceInfo(&pi, sizeof(pi))) {
    m.system_cache = static_cast<uint64_t>(pi.SystemCache) * pi.PageSize;
    m.avail_phys = static_cast<uint64_t>(pi.PhysicalAvailable) * pi.PageSize;
  }
  return m;
}

uint64_t total_ram() {
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof s;
  return GlobalMemoryStatusEx(&s) ? s.ullTotalPhys : 0;
}

bool limit_current_process_memory(uint64_t limit_bytes, std::string* err) {
  HANDLE job = CreateJobObjectW(nullptr, nullptr);
  if (!job) {
    if (err) *err = "CreateJobObjectW: " + last_error_string(GetLastError());
    return false;
  }
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
  li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;  // no kill-on-close for ourselves
  li.ProcessMemoryLimit = static_cast<SIZE_T>(limit_bytes);
  if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li))) {
    if (err) *err = "SetInformationJobObject: " + last_error_string(GetLastError());
    CloseHandle(job);
    return false;
  }
  if (!AssignProcessToJobObject(job, GetCurrentProcess())) {
    if (err) *err = "AssignProcessToJobObject: " + last_error_string(GetLastError());
    CloseHandle(job);
    return false;
  }
  g_self_job = job;
  return true;
}

uint64_t job_peak_process_memory() {
  if (!g_self_job) return 0;
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
  if (!QueryInformationJobObject(g_self_job, JobObjectExtendedLimitInformation, &li, sizeof(li), nullptr)) return 0;
  return li.PeakProcessMemoryUsed;
}

int run_in_memory_limited_job(const std::wstring& cmdline, uint64_t limit_bytes, std::string* err) {
  HANDLE job = CreateJobObjectW(nullptr, nullptr);
  if (!job || !set_limit(job, limit_bytes, err)) {
    if (job) CloseHandle(job);
    return -1;
  }
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  std::vector<wchar_t> cl(cmdline.begin(), cmdline.end());
  cl.push_back(0);
  if (!CreateProcessW(nullptr, cl.data(), nullptr, nullptr, FALSE, CREATE_SUSPENDED, nullptr, nullptr, &si, &pi)) {
    if (err) *err = "CreateProcessW: " + last_error_string(GetLastError());
    CloseHandle(job);
    return -1;
  }
  if (!AssignProcessToJobObject(job, pi.hProcess)) {
    if (err) *err = "AssignProcessToJobObject(child): " + last_error_string(GetLastError());
    TerminateProcess(pi.hProcess, 1);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(job);
    return -1;
  }
  ResumeThread(pi.hThread);
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 0;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  CloseHandle(job);
  return static_cast<int>(code);
}

}  // namespace sub4::io
