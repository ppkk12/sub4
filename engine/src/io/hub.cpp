#include "io/hub.h"

#include <windows.h>
#include <bcrypt.h>
#include <winhttp.h>
#include <winioctl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "io/direct_io.h"
#include "util/json.h"

namespace sub4::io {
namespace {
constexpr uint32_t kBlock = 4u << 20;         // one write
constexpr uint64_t kMark = 256ull << 20;      // progress is recorded this often
constexpr uint64_t kSpare = 2ull << 30;       // disk space left for Windows

std::string win_error(const char* what, DWORD e = GetLastError()) { return std::string(what) + " failed (Windows error " + std::to_string(e) + ")"; }

struct File {
  HANDLE h = INVALID_HANDLE_VALUE;
  ~File() { close(); }
  void close() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); h = INVALID_HANDLE_VALUE; }
};
struct Net {
  HINTERNET h = nullptr;
  explicit Net(HINTERNET x = nullptr) : h(x) {}
  Net(const Net&) = delete;
  Net& operator=(const Net&) = delete;
  ~Net() { if (h) WinHttpCloseHandle(h); }
};

class Sha256 {
 public:
  Sha256() {
    ok_ = BCryptOpenAlgorithmProvider(&a_, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0 && BCryptCreateHash(a_, &h_, nullptr, 0, nullptr, 0, 0) == 0;
  }
  ~Sha256() { if (h_) BCryptDestroyHash(h_); if (a_) BCryptCloseAlgorithmProvider(a_, 0); }
  Sha256(const Sha256&) = delete;
  Sha256& operator=(const Sha256&) = delete;
  void add(const uint8_t* p, size_t n) { ok_ = ok_ && BCryptHashData(h_, const_cast<PUCHAR>(p), static_cast<ULONG>(n), 0) == 0; }
  std::string hex() {  // empty if the hash could not be computed
    uint8_t d[32];
    if (!ok_ || BCryptFinishHash(h_, d, sizeof d, 0) != 0) return "";
    std::string s;
    char b[3];
    for (uint8_t x : d) { std::snprintf(b, sizeof b, "%02x", x); s += b; }
    return s;
  }

 private:
  BCRYPT_ALG_HANDLE  a_ = nullptr;
  BCRYPT_HASH_HANDLE h_ = nullptr;
  bool               ok_ = false;
};

// One GET or HEAD request. The response is open until the object goes away.
class Request {
 public:
  bool open(HINTERNET session, const std::string& url, const wchar_t* verb, uint64_t from, bool redirect, std::string* err) {
    URL_COMPONENTS u{};
    wchar_t host[256], path[4096];
    u.dwStructSize = sizeof u;
    u.lpszHostName = host; u.dwHostNameLength = 256;
    u.lpszUrlPath = path; u.dwUrlPathLength = 4096;
    if (!WinHttpCrackUrl(widen(url.c_str()).c_str(), 0, 0, &u)) { *err = "bad address " + url; return false; }
    c_.h = WinHttpConnect(session, host, u.nPort, 0);
    if (c_.h) r_.h = WinHttpOpenRequest(c_.h, verb, path, nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, u.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0);
    if (!r_.h) { *err = win_error("connecting"); return false; }
    DWORD off = WINHTTP_DISABLE_REDIRECTS;
    if (!redirect) WinHttpSetOption(r_.h, WINHTTP_OPTION_DISABLE_FEATURE, &off, sizeof off);
    const std::wstring range = L"Range: bytes=" + std::to_wstring(from) + L"-";
    if (!WinHttpSendRequest(r_.h, from ? range.c_str() : WINHTTP_NO_ADDITIONAL_HEADERS, from ? DWORD(-1) : 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(r_.h, nullptr)) {
      *err = win_error("the request");
      return false;
    }
    DWORD n = sizeof status;
    WinHttpQueryHeaders(r_.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &n, WINHTTP_NO_HEADER_INDEX);
    return true;
  }
  std::string header(const wchar_t* name) const {
    wchar_t b[1024];
    DWORD n = sizeof b;
    if (!WinHttpQueryHeaders(r_.h, WINHTTP_QUERY_CUSTOM, name, b, &n, WINHTTP_NO_HEADER_INDEX)) return "";
    std::string s;
    for (const wchar_t* p = b; *p; ++p) if (*p != L'"') s += *p < 128 ? static_cast<char>(*p) : '?';
    return s;
  }
  // Up to n bytes; 0 at the end. False if the connection broke.
  bool read(void* p, uint32_t n, DWORD& got) { return WinHttpReadData(r_.h, p, n, &got) != 0; }
  DWORD status = 0;

 private:
  Net c_, r_;
};

bool write_small(const std::wstring& path, const std::string& s) {
  File f;
  const std::wstring tmp = path + L".tmp";
  f.h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
  DWORD n = 0;
  if (f.h == INVALID_HANDLE_VALUE || !WriteFile(f.h, s.data(), DWORD(s.size()), &n, nullptr) || n != s.size() || !FlushFileBuffers(f.h)) return false;
  f.close();
  return MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
}
std::string read_small(const std::wstring& path) {
  File f;
  f.h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
  char b[1024];
  DWORD n = 0;
  return f.h != INVALID_HANDLE_VALUE && ReadFile(f.h, b, sizeof b, &n, nullptr) ? std::string(b, n) : "";
}
bool exists(const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

class Meter {
 public:
  Meter(const std::string& name, uint64_t total, uint64_t at) : name_(name), total_(total), from_(at), t0_(Clock::now()), last_(t0_) {}
  void show(uint64_t at, const char* what, bool force = false) {
    const auto now = Clock::now();
    if (!force && now - last_ < std::chrono::milliseconds(500)) return;
    last_ = now;
    const double s = std::chrono::duration<double>(now - t0_).count(), mibs = s > 0 ? (at - from_) / 1048576.0 / s : 0;
    const double left = mibs > 0 ? (total_ - at) / 1048576.0 / mibs : 0;
    std::printf("\r%s %s: %5.1f%% of %.2f GiB, %.0f MiB/s, %d:%02d left   ", what, name_.c_str(), 100.0 * at / total_, total_ / 1073741824.0, mibs, int(left) / 60, int(left) % 60);
    std::fflush(stdout);
  }

 private:
  using Clock = std::chrono::steady_clock;
  std::string       name_;
  uint64_t          total_, from_;
  Clock::time_point t0_, last_;
};
}  // namespace

uint64_t file_extents(const std::wstring& path) {
  File f;
  f.h = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
  if (f.h == INVALID_HANDLE_VALUE) return 0;
  STARTING_VCN_INPUT_BUFFER in{};
  std::vector<uint64_t> b(8192);
  uint64_t n = 0, lcn_end = ~0ull;
  for (;;) {
    DWORD got = 0;
    const BOOL ok = DeviceIoControl(f.h, FSCTL_GET_RETRIEVAL_POINTERS, &in, sizeof in, b.data(), DWORD(b.size() * 8), &got, nullptr);
    if (!ok && GetLastError() != ERROR_MORE_DATA) return n;
    const auto* r = reinterpret_cast<const RETRIEVAL_POINTERS_BUFFER*>(b.data());
    if (!r->ExtentCount) return n;
    LONGLONG v = r->StartingVcn.QuadPart;
    for (DWORD i = 0; i < r->ExtentCount; ++i) {
      const uint64_t lcn = uint64_t(r->Extents[i].Lcn.QuadPart);
      n += lcn != lcn_end;  // the list also splits where the file does not jump
      lcn_end = lcn + uint64_t(r->Extents[i].NextVcn.QuadPart - v);
      v = r->Extents[i].NextVcn.QuadPart;
    }
    if (ok) return n;
    in.StartingVcn.QuadPart = v;
  }
}
bool badly_fragmented(uint64_t extents, uint64_t bytes) { return extents > 64 && extents > (bytes >> 21); }

bool hub_fetch(const std::string& repo, const std::string& file, const std::wstring& dir, std::string* err) {
  const std::wstring out = dir + L"\\" + widen(file.c_str()), part = out + L".part", note = out + L".part.json", seal = out + L".sha256";
  const bool have = exists(out);
  char base[512] = "https://huggingface.co";
  if (const DWORD n = GetEnvironmentVariableA("HF_ENDPOINT", base, sizeof base); n >= sizeof base) { *err = "HF_ENDPOINT is too long"; return false; }
  Net s(WinHttpOpen(L"sub4", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
  if (!s.h) { *err = win_error("WinHttpOpen"); return false; }
  WinHttpSetTimeouts(s.h, 15000, 15000, 30000, 30000);

  // The hub answers with the size and SHA-256 of a large file, and with the commit, which a resumed download must not change.
  std::string want, commit;
  uint64_t total = 0;
  {
    Request q;
    if (!q.open(s.h, std::string(base) + "/" + repo + "/resolve/main/" + file, L"HEAD", 0, false, err)) return have;
    if (q.status >= 400) { *err = repo + "/" + file + " is not available (HTTP " + std::to_string(q.status) + ")"; return have; }
    want = q.header(L"X-Linked-ETag");
    commit = q.header(L"X-Repo-Commit");
    total = std::strtoull(q.header(L"X-Linked-Size").c_str(), nullptr, 10);
  }
  if (want.size() != 64 || !total || commit.empty() || commit.find_first_not_of("0123456789abcdef") != std::string::npos) {
    *err = "the hub did not tell the size and SHA-256 of " + file;
    return have;
  }
  if (have) {
    const std::string mine = read_small(seal);
    if (!mine.empty() && mine != want) std::printf("note: %s has a newer %s. To get it, delete the old file and run this again.\n", repo.c_str(), file.c_str());
    return true;
  }

  // What an earlier run left: only useful if it is the same version.
  uint64_t at = 0;
  Json j;
  if (Json::parse(read_small(note), j, nullptr) && j.string("sha256", "") == want && exists(part)) at = std::min<uint64_t>(static_cast<uint64_t>(j.number("done", 0)), total) / kBlock * kBlock;

  // Unbuffered: 24 GB through the file cache would push everything else out of a small PC's memory.
  File f;
  f.h = CreateFileW(part.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, at ? OPEN_EXISTING : CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, nullptr);
  if (f.h == INVALID_HANDLE_VALUE) {
    *err = GetLastError() == ERROR_SHARING_VIOLATION ? "another sub4 is downloading this file" : win_error("creating the file in the model folder");
    return false;
  }
  const uint64_t room = (total + kBlock - 1) / kBlock * kBlock;
  if (!at) {
    // In a compressed folder the file would take twice its size while it is written.
    USHORT none = COMPRESSION_FORMAT_NONE;
    DWORD got = 0;
    BY_HANDLE_FILE_INFORMATION fi{};
    if (GetFileInformationByHandle(f.h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_COMPRESSED)) {
      if (!DeviceIoControl(f.h, FSCTL_SET_COMPRESSION, &none, sizeof none, nullptr, 0, &got, nullptr)) {
        *err = "the model folder is NTFS-compressed; choose another one with --dir";
        return false;
      }
      std::printf("note: the folder is NTFS-compressed; compression is turned off for %s.\n", file.c_str());
    }
    ULARGE_INTEGER avail{};
    if (GetDiskFreeSpaceExW(dir.c_str(), &avail, nullptr, nullptr) && avail.QuadPart < room + (total > kSpare ? kSpare : 0)) {
      char b[200];
      std::snprintf(b, sizeof b, "not enough disk space: %.1f GiB free, %s needs %.1f GiB and 2 GiB should stay free. Free some space or choose another drive with --dir",
                    avail.QuadPart / 1073741824.0, file.c_str(), total / 1073741824.0);
      *err = b;
      f.close();
      DeleteFileW(part.c_str());
      return false;
    }
    // All of it at once: Windows can then pick large free areas.
    FILE_ALLOCATION_INFO al{};
    al.AllocationSize.QuadPart = LONGLONG(room);
    FILE_END_OF_FILE_INFO eof{};
    eof.EndOfFile.QuadPart = LONGLONG(room);
    if (!SetFileInformationByHandle(f.h, FileAllocationInfo, &al, sizeof al) || !SetFileInformationByHandle(f.h, FileEndOfFileInfo, &eof, sizeof eof)) {
      *err = win_error("reserving the disk space");
      return false;
    }
  }

  AlignedBuffer buf(kBlock);
  Sha256 sha;
  auto seek = [&](uint64_t p) { LARGE_INTEGER x; x.QuadPart = LONGLONG(p); return SetFilePointerEx(f.h, x, nullptr, FILE_BEGIN) != 0; };
  if (at) {  // the hash has to cover the first part too, and this shows whether it reached the disk intact
    Meter m(file, at, 0);
    seek(0);
    for (uint64_t p = 0; p < at; p += kBlock) {
      DWORD n = 0;
      if (!ReadFile(f.h, buf.data(), kBlock, &n, nullptr) || n != kBlock) { *err = win_error("reading the partial download"); return false; }
      sha.add(buf.data(), n);
      m.show(p + kBlock, "checking what is there of");
    }
    std::printf("\n");
  }

  // The file system gives no promise about unrecorded blocks, so progress is recorded behind a flush.
  uint64_t marked = at;
  auto mark = [&] {
    if (FlushFileBuffers(f.h) && write_small(note, "{\"sha256\": \"" + want + "\", \"done\": " + std::to_string(at) + "}")) marked = at;
  };
  if (!at) mark();
  Meter m(file, total, at);
  for (int failed = 0; at < total;) {
    Request q;
    std::string why;
    const uint64_t before = at;
    if (q.open(s.h, std::string(base) + "/" + repo + "/resolve/" + commit + "/" + file, L"GET", at, true, &why)) {
      const std::string span = "bytes " + std::to_string(at) + "-";
      if (q.status != (at ? 206u : 200u) || (at && q.header(L"Content-Range").rfind(span, 0) != 0)) {
        why = "HTTP " + std::to_string(q.status);
        if (q.status >= 400 && q.status < 500 && q.status != 408 && q.status != 429) { mark(); *err = file + ": " + why; return false; }
      } else {
        while (at < total) {
          const uint32_t need = static_cast<uint32_t>(std::min<uint64_t>(kBlock, total - at));
          uint32_t have_n = 0;
          DWORD n = 0;
          while (have_n < need && q.read(buf.data() + have_n, need - have_n, n) && n) have_n += n;
          if (have_n < need) { why = "the connection broke"; break; }
          std::memset(buf.data() + need, 0, kBlock - need);
          if (!seek(at) || !WriteFile(f.h, buf.data(), kBlock, &n, nullptr) || n != kBlock) { *err = win_error("writing to the disk"); return false; }
          sha.add(buf.data(), need);
          at += need;
          m.show(at, "downloading", at == total);
          if (at - marked >= kMark) mark();
        }
      }
    }
    if (at == total) break;
    failed = at > before ? 1 : failed + 1;
    if (failed > 6) { mark(); *err = why + ". What was downloaded is kept: run the same command to continue"; return false; }
    std::printf("\n%s, trying again\n", why.c_str());
    std::fflush(stdout);
    Sleep(500u << failed);
  }
  std::printf("\n");
  if (sha.hex() != want) {
    f.close();
    DeleteFileW(part.c_str());
    DeleteFileW(note.c_str());
    *err = file + " arrived damaged (wrong SHA-256) and was removed; run the same command to download it again";
    return false;
  }
  FILE_END_OF_FILE_INFO eof{};
  eof.EndOfFile.QuadPart = LONGLONG(total);
  if (!FlushFileBuffers(f.h) || !SetFileInformationByHandle(f.h, FileEndOfFileInfo, &eof, sizeof eof)) { *err = win_error("finishing the file"); return false; }
  f.close();
  write_small(seal, want);
  if (!MoveFileExW(part.c_str(), out.c_str(), 0)) { *err = win_error("renaming the finished file"); return false; }
  DeleteFileW(note.c_str());
  std::printf("%s is complete (SHA-256 matches).\n", file.c_str());
  return true;
}

}  // namespace sub4::io
