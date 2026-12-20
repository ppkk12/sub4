// sub4 CLI.
//   sub4 run   OWNER/REPO                                download a model from Hugging Face, then open the chat page
//   sub4 chat  MODEL.sub4                                interactive chat
//   sub4 serve MODEL.sub4 [--port 8080]                  OpenAI-compatible API on 127.0.0.1
//   sub4 gen   MODEL.sub4 --ids 1,2,3 | --prompt TEXT    greedy continuation, with timings
//   sub4 score MODEL.sub4 --ids 1,2,3                    perplexity of a text, compared with an earlier run
//   sub4 stepcost MODEL.sub4 1,2,3,...                   time of a step by its number of tokens
//   sub4 info  MODEL.sub4   header, chunk counts and bytes by kind / qtype
//   sub4 devices            Vulkan devices, DEVICE_LOCAL heaps and the current budget
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include "format/sub4_reader.h"
#ifdef SUB4_WITH_VULKAN
#include "io/hub.h"
#include "io/job_limits.h"
#include "model/engine.h"
#include "model/generate.h"
#include "server/server.h"
#include "text/chat_format.h"
#include <windows.h>
#include <shlobj.h>
#include "vk/vk_context.h"
#endif

namespace {
const char* kind_name(uint32_t k) {
  static const char* n[] = {"INVALID", "EMBED", "NORM", "ATTN", "SHARED_EXPERT", "ROUTER", "EXPERT",
                            "MTP", "PLE_HOT", "PLE_HOT_INDEX", "PLE_COLD", "LM_HEAD", "OTHER"};
  return k < 13 ? n[k] : "?";
}
const char* qtype_name(uint16_t q) {
  switch (q) {
    case 0: return "F32"; case 1: return "F16"; case 2: return "BF16"; case 3: return "U32"; case 4: return "I64";
    case 10: return "Q4_0"; case 11: return "Q3_0"; case 12: return "IQ2_P"; case 13: return "TQ1_8"; case 14: return "Q8_0";
    default: return "?";
  }
}

int cmd_info(const char* path) {
  sub4::Sub4File f;
  std::string err;
  if (!f.open(sub4::io::widen(path), &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  const auto& h = f.header();
  std::printf("%s: %.1f MiB, %u chunks\n", path, h.file_bytes / 1048576.0, h.chunk_count);
  std::printf("  layers=%u experts=%u active=%u hidden=%u moe_inter=%u vocab=%u\n", h.n_layers, h.n_experts,
              h.n_active, h.hidden, h.moe_inter, h.vocab);
  std::printf("  ple: rows=%llu row_bytes=%u hot_rows=%u qtype=%s\n", (unsigned long long)h.ple_rows,
              h.ple_row_bytes, h.ple_hot_rows, qtype_name(static_cast<uint16_t>(h.ple_qtype)));
  std::map<std::string, std::pair<uint64_t, uint64_t>> by;
  for (const auto& c : f.chunks()) {
    auto& e = by[std::string(kind_name(c.kind)) + "/" + qtype_name(c.qtype)];
    e.first++;
    e.second += c.raw_bytes;
  }
  for (const auto& [k, v] : by)
    std::printf("  %-26s %7llu chunks %10.2f MiB\n", k.c_str(), (unsigned long long)v.first, v.second / 1048576.0);
  return 0;
}

#ifdef SUB4_WITH_VULKAN
// Time of one forward step by the number of tokens in it, logits of every token included: what a speculative
// decoder would pay. Widths 1..4 take turns on one text, so cache state and machine load are the same for all.
int cmd_stepcost(const char* path, const char* csv) {
  std::vector<int32_t> ids;
  for (const char* p = csv; *p;) { char* e; ids.push_back(std::strtol(p, &e, 10)); if (e == p) return 2; p = *e ? e + 1 : e; }
  std::string err;
  sub4::EngineOptions o;
  o.verify_crc = false;
  if (!sub4::io::limit_current_process_memory(sub4::io::kRamBudgetBytes, &err)) std::fprintf(stderr, "warning: no RAM limit: %s\n", err.c_str());
  sub4::Engine e;
  if (!e.open(sub4::io::widen(path), o, &err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
  constexpr int kW = 4;
  struct Sum { double total, gpu, cpu, disk, route, io, head, mib; int n; } a[kW + 1] = {};
  std::vector<float> lg(size_t(kW) * e.config().vocab);
  const size_t warm = std::min<size_t>(64, ids.size() / 3);
  for (size_t i = 0; i < warm; ++i) e.eval(&ids[i], 1, lg.data());
  size_t at = warm;
  for (int w = 1; at + w <= ids.size(); at += w, w = w % kW + 1) {
    e.reset_stats();
    const uint64_t b0 = e.moe().cache().disk_bytes();
    e.eval(&ids[at], w, lg.data(), true);
    const auto& s = e.stats();
    const auto& m = e.moe_stats();
    Sum& x = a[w];
    x.total += s.total_ms; x.gpu += s.gpu_wait_ms; x.disk += m.disk_wait_ms; x.cpu += m.cpu_ms - m.disk_wait_ms;
    x.route += m.route_ms + m.predict_ms; x.io += s.io_ms; x.head += s.head_ms; x.mib += (e.moe().cache().disk_bytes() - b0) / 1048576.0; ++x.n;
  }
  std::printf("width steps  total | GPU wait  CPU experts  SSD wait  routing  PLE+emb  lm_head (ms per step) | SSD MiB\n");
  for (int w = 1; w <= kW; ++w) if (const Sum& x = a[w]; x.n)
    std::printf("%5d %5d %6.0f | %8.1f %12.1f %9.1f %8.1f %8.1f %8.1f | %.0f\n", w, x.n, x.total / x.n, x.gpu / x.n, x.cpu / x.n, x.disk / x.n,
                x.route / x.n, x.io / x.n, x.head / x.n, x.mib / x.n);
  return 0;
}

// Per position: log-probability of the true next token, and the 64 most likely tokens for comparing two runs.
struct Scored { float nll = 0; int32_t id[64]; float lp[64]; };
Scored score_row(const float* lg, size_t V, int32_t next, std::vector<int32_t>& o) {
  Scored s;
  const float mx = *std::max_element(lg, lg + V);
  double z = 0;
  for (size_t i = 0; i < V; ++i) z += std::exp(double(lg[i] - mx));
  const double lz = std::log(z) + mx;
  s.nll = static_cast<float>(lz - lg[next]);
  o.resize(V);
  for (size_t i = 0; i < V; ++i) o[i] = static_cast<int32_t>(i);
  std::partial_sort(o.begin(), o.begin() + 64, o.end(), [lg](int32_t a, int32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
  for (int i = 0; i < 64; ++i) { s.id[i] = o[i]; s.lp[i] = static_cast<float>(lg[o[i]] - lz); }
  return s;
}

// Perplexity of a given text, and the distance from an earlier run of the same text. The tokens are fixed, so two
// settings do the same work and their speeds compare directly (use --batch 1 for the generation case).
int score(sub4::Engine& e, const std::vector<int32_t>& ids, uint32_t batch, const std::string& save, const std::string& base) {
  const size_t V = e.config().vocab, warm = std::min<size_t>(32, ids.size() / 4);
  std::vector<float>   lg(size_t(batch) * V);
  std::vector<Scored>  rows;
  std::vector<int32_t> o;
  uint64_t b0 = 0;
  double   ms = 0;
  for (size_t at = 0; at + 1 < ids.size();) {
    if (at >= warm && !b0) { e.reset_stats(); b0 = e.moe().cache().disk_bytes() + 1; }
    const size_t n = std::min<size_t>(batch, ids.size() - 1 - at);
    e.eval(&ids[at], n, lg.data(), true);
    for (size_t i = 0; i < n; ++i) rows.push_back(score_row(&lg[i * V], V, ids[at + i + 1], o));
    at += n;
  }
  const auto& s = e.stats();
  const auto& m = e.moe_stats();
  ms = s.total_ms / std::max<uint64_t>(s.tokens, 1);
  double nll = 0;
  for (const Scored& r : rows) nll += r.nll;
  nll /= rows.size();
  const double k = 1.0 / std::max<uint64_t>(s.tokens, 1);
  std::printf("score: %zu tokens, nll %.4f, ppl %.3f\n", rows.size(), nll, std::exp(nll));
  std::printf("speed: %.2f tok/s (%.1f ms; GPU wait %.1f, CPU experts %.1f, SSD wait %.1f), %.0f MiB/token read; experts per token and layer %.2f, biased %.2f%%\n",
              1000 / ms, ms, s.gpu_wait_ms * k, (m.cpu_ms - m.disk_wait_ms) * k, m.disk_wait_ms * k, (e.moe().cache().disk_bytes() + 1 - b0) / 1048576.0 * k,
              double(m.routed) * k / e.config().layers, m.routed ? 100.0 * m.biased / m.routed : 0.0);
  if (!save.empty())
    if (std::FILE* f = std::fopen(save.c_str(), "wb")) { std::fwrite(rows.data(), sizeof(Scored), rows.size(), f); std::fclose(f); }
  if (!base.empty()) {
    std::vector<Scored> ref(rows.size());
    std::FILE* f = std::fopen(base.c_str(), "rb");
    const size_t got = f ? std::fread(ref.data(), sizeof(Scored), ref.size(), f) : 0;
    if (f) std::fclose(f);
    if (got != rows.size()) { std::fprintf(stderr, "error: %s does not belong to this text\n", base.c_str()); return 1; }
    double dn = 0, kl = 0, d2 = 0;
    size_t same = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const double d = double(rows[i].nll) - ref[i].nll;
      dn += d; d2 += d * d;
      same += rows[i].id[0] == ref[i].id[0];
      // KL(ref || this) over tokens both lists contain, everything else as one lump: a lower bound, tight in practice.
      double p = 0, q = 0;
      for (int a = 0; a < 64; ++a)
        for (int b = 0; b < 64; ++b)
          if (ref[i].id[a] == rows[i].id[b]) {
            const double pa = std::exp(ref[i].lp[a]), qb = std::exp(rows[i].lp[b]);
            p += pa; q += qb; kl += pa * (ref[i].lp[a] - rows[i].lp[b]);
          }
      if (p < 1 && q < 1) kl += (1 - p) * std::log((1 - p) / (1 - q));
    }
    const double n = double(rows.size()), mean = dn / n;
    std::printf("versus base: nll %+.4f (standard error %.4f), ppl %+.2f%%, KL %.4f, same top token %.1f%%\n", mean,
                std::sqrt(std::max(0.0, d2 / n - mean * mean) / n), 100 * (std::exp(mean) - 1), kl / n, 100.0 * same / n);
  }
  return 0;
}

struct Args {
  std::string save, base, tokenizer, prompt, system;
  sub4::EngineOptions o;
  sub4::Sampling sampling{1.0f, 0.95f, 20, 0};  // the model's generation_config.json; used by chat and serve
  bool seeded = false, thinking = true;
  int  port = 8080;
  std::vector<int32_t> ids;
  int n = 16;
  bool ignore_eos = false, n_given = false;
  uint32_t draft = o.max_draft;
  bool     fixed_cache = false, fixed_vram = false;
  int parse(int argc, char** argv);  // 0, or an exit code
};

int Args::parse(int argc, char** argv) {
  std::string profile = "auto";
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--no-crc") { o.verify_crc = false; continue; }
    if (a == "--no-lookahead") { o.moe.lookahead = false; continue; }
    if (a == "--cpu-float") { o.moe.cpu_int16 = false; continue; }
    if (a == "--ping-pong") { o.direct_weights = 0; continue; }
    if (a == "--no-think") { thinking = false; continue; }
    if (a == "--profile") { o.profile = true; continue; }
    if (a == "--ignore-eos") { ignore_eos = true; continue; }
    if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
    const char* v = argv[++i];
    if (a == "--save") save = v;
    else if (a == "--tokenizer") tokenizer = v;
    else if (a == "--prompt") prompt = v;
    else if (a == "--system") system = v;
    else if (a == "--temp") sampling.temperature = static_cast<float>(std::atof(v));
    else if (a == "--top-p") sampling.top_p = static_cast<float>(std::atof(v));
    else if (a == "--top-k") sampling.top_k = std::atoi(v);
    else if (a == "--seed") { sampling.seed = std::strtoull(v, nullptr, 10); seeded = true; }
    else if (a == "--port") port = std::atoi(v);
    else if (a == "--base") base = v;
    else if (a == "--top-p-expert") o.moe.top_p = static_cast<float>(std::atof(v));
    else if (a == "--min-experts") o.moe.min_active = std::atoi(v);
    else if (a == "--cache-bias") o.moe.cache_bias = static_cast<float>(std::atof(v));
    else if (a == "--lookahead-margin") o.moe.lookahead_margin = static_cast<float>(std::atof(v));
    else if (a == "--ids") for (const char* p = v; *p;) { char* e; ids.push_back(std::strtol(p, &e, 10)); if (e == p) return 2; p = *e ? e + 1 : e; }
    else if (a == "-n") { n = std::atoi(v); n_given = true; }
    else if (a == "--ctx") o.ctx = std::atoi(v);
    else if (a == "--batch") o.batch = std::atoi(v);
    else if (a == "--threads") o.threads = std::atoi(v);
    else if (a == "--lock-ram") o.moe.lock_ram = std::atoi(v) != 0;
    else if (a == "--mem-profile") profile = v;
    else if (a == "--vram-limit-mib") { o.vram_limit = std::min<uint64_t>(o.vram_limit, uint64_t(std::atoll(v)) << 20); fixed_vram = true; }
    else if (a == "--vram-experts-mib") o.vram_experts = uint64_t(std::atoll(v)) << 20;
    else if (a == "--ple-hot") o.ple_hot = std::atoi(v);
    else if (a == "--draft") draft = o.max_draft = std::min(std::max(std::atoi(v), 0), 16);
    else if (a == "--trace") o.moe.trace = v;
    else if (a == "--free-ram-mib") o.free_ram = uint64_t(std::atoll(v)) << 20;
    else if (a == "--ram-experts-mib") { o.moe.ram_expert_bytes = uint64_t(std::atoll(v)) << 20; fixed_cache = true; }
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  // auto: by the RAM of this PC. 8 (or 8gb), 16, 32 ...: as if it had that much, never more than it really has.
  uint64_t ram = sub4::io::total_ram();
  if (profile != "auto") {
    const double g = std::atof(profile.c_str());
    if (g < 8) { std::fprintf(stderr, "--mem-profile takes auto or the RAM to plan for in GB (8, 16, 32, ...)\n"); return 2; }
    ram = std::min(ram, static_cast<uint64_t>(g * (1ull << 30)));
  }
  o.ram_budget = sub4::io::ram_budget_for(ram);
  o.scale_vram = !fixed_vram && (profile == "auto" || o.ram_budget > sub4::io::kRamBudgetBytes);
  o.adapt = !fixed_cache;  // a cache size given by hand stays as it is, for measurements
  return 0;
}

// tokenizer.json next to the model unless --tokenizer names another one.
bool load_tokenizer(const Args& a, const char* model, sub4::Tokenizer& t, sub4::ChatFormat& f) {
  std::string path = a.tokenizer, err;
  if (path.empty()) {
    path = model;
    const size_t cut = path.find_last_of("/\\");
    path = (cut == std::string::npos ? "" : path.substr(0, cut + 1)) + "tokenizer.json";
  }
  if (t.load(sub4::io::widen(path), &err) && f.init(t, &err)) return true;
  std::fprintf(stderr, "error: %s (%s)\n", err.c_str(), path.c_str());
  return false;
}

// One line of UTF-8 from the console or a pipe. False at the end of the input.
bool read_line(std::string& s) {
  s.clear();
  const HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
  DWORD mode = 0;
  if (GetConsoleMode(h, &mode)) {
    std::wstring w;
    wchar_t b[512];
    DWORD n = 0;
    while (ReadConsoleW(h, b, 512, &n, nullptr) && n) {
      w.append(b, n);
      if (w.back() == L'\n') break;
    }
    if (w.empty() || w[0] == 26) return false;  // Ctrl+Z
    s.resize(w.size() * 3);
    s.resize(size_t(WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), int(s.size()), nullptr, nullptr)));
  } else if (!std::getline(std::cin, s)) {
    return false;
  }
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
  return true;
}

int cmd_chat(int argc, char** argv, bool server, bool browser = false) {
  Args a;
  if (const int x = a.parse(argc, argv)) return x;
  if (a.port < 1 || a.port > 65535) { std::fprintf(stderr, "bad --port\n"); return 2; }
  sub4::Tokenizer tok;
  sub4::ChatFormat fmt;
  if (!load_tokenizer(a, argv[2], tok, fmt)) return 1;
  std::string err;
  if (!sub4::io::limit_current_process_memory(a.o.ram_budget, &err)) std::fprintf(stderr, "warning: no RAM limit: %s\n", err.c_str());
  if (!a.seeded) a.sampling.seed = std::random_device{}();
  try {
    sub4::Engine e;
    std::printf("loading %s ...\n", argv[2]);
    std::fflush(stdout);
    if (!e.open(sub4::io::widen(argv[2]), a.o, &err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    if (tok.size() > e.config().vocab) { std::fprintf(stderr, "error: the tokenizer does not belong to this model\n"); return 1; }
    if (server) {
      sub4::ServeOptions so;
      so.port = static_cast<uint16_t>(a.port);
      so.sampling = a.sampling;
      so.thinking = a.thinking;
      so.max_draft = a.draft;
      so.open_browser = browser;
      return sub4::serve(e, fmt, so);
    }
    std::printf("%s\nType a message. /reset starts over, /exit ends.\n", e.memory_report().c_str());
    sub4::ChatSession chat(e, fmt);
    sub4::ChatRequest q;
    q.sampling = a.sampling;
    q.thinking = a.thinking;
    q.max_draft = a.draft;
    q.max_tokens = a.n_given ? static_cast<uint32_t>(std::max(a.n, 1)) : 0;
    auto start = [&] { q.messages.clear(); if (!a.system.empty()) q.messages.push_back({"system", a.system, ""}); };
    start();
    for (std::string line;;) {
      std::printf("\n> ");
      std::fflush(stdout);
      if (!read_line(line) || line == "/exit") break;
      if (line == "/reset") { start(); chat.reset(); continue; }
      if (line.empty()) continue;
      q.messages.push_back({"user", line, ""});
      int part = -1;
      sub4::ChatResult r;
      try {
        r = chat.reply(q, [&](bool reasoning, const std::string& t) {
          if (part != int(reasoning)) std::printf(reasoning ? "[thinking]\n" : part == 1 ? "\n[answer]\n" : "");
          part = reasoning;
          std::fwrite(t.data(), 1, t.size(), stdout);
          std::fflush(stdout);
        }, [](const sub4::ChatProgress&) { return true; });
      } catch (const std::invalid_argument& x) {
        std::fprintf(stderr, "%s\n", x.what());
        q.messages.pop_back();
        continue;
      }
      q.messages.push_back(r.reply);
      ++q.sampling.seed;
      std::printf("\n[%u tokens, %.2f tok/s; prompt %u new tokens in %.1f s; VRAM %.0f MiB, RAM %.0f MiB%s]\n", r.p.generated,
                  r.p.tok_s(), r.p.prompt_total, r.p.prompt_s, e.context().vram_peak() / 1048576.0,
                  sub4::io::mem_snapshot().private_commit / 1048576.0, std::string(r.finish) == "length" ? "; cut off at the token limit" : "");
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}

std::string utf8(const std::wstring& w) {
  std::string s(w.size() * 3, '\0');
  s.resize(size_t(WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), int(s.size()), nullptr, nullptr)));
  return s;
}

// Everything from an empty folder to a conversation. The model goes to "models" next to sub4.exe.
int cmd_run(int argc, char** argv) {
  const std::string repo = argv[2];
  const size_t cut = repo.find('/');
  if (cut == std::string::npos || !cut || cut + 1 == repo.size() || repo[0] == '.' || repo[cut + 1] == '.' ||
      repo.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-", 0) != cut || repo.find('/', cut + 1) != std::string::npos ||
      repo.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/") != std::string::npos) {
    std::fprintf(stderr, "%s is not a Hugging Face repository (owner/name)\n", repo.c_str());
    return 2;
  }
  bool only = false, chat = false, browser = true;
  std::wstring dir;
  std::vector<char*> rest;  // options of chat and serve
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--download-only") only = true;
    else if (a == "--chat") chat = true;
    else if (a == "--no-browser") browser = false;
    else if (a == "--dir" && i + 1 < argc) dir = sub4::io::widen(argv[++i]);
    else rest.push_back(argv[i]);
  }
  std::string model;
  std::vector<char*> args = {argv[0], argv[1], nullptr};
  args.insert(args.end(), rest.begin(), rest.end());
  if (Args t; const int x = t.parse(int(args.size()), args.data())) return x;  // before a long download
  wchar_t full[32768];
  if (dir.empty()) {
    const DWORD n = GetModuleFileNameW(nullptr, full, 32768);
    dir = std::wstring(full, n);
    dir = dir.substr(0, dir.find_last_of(L'\\')) + L"\\models";
  }
  if (!GetFullPathNameW(dir.c_str(), 32768, full, nullptr)) return 2;
  dir = full;
  if (const int e = SHCreateDirectoryExW(nullptr, dir.c_str(), nullptr); e && e != ERROR_ALREADY_EXISTS && e != ERROR_FILE_EXISTS) {
    std::fprintf(stderr, "error: cannot create %s; choose another folder with --dir\n", utf8(dir).c_str());
    return 1;
  }
  std::printf("model folder: %s\n", utf8(dir).c_str());
  SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);  // no sleep during the download
  for (const char* f : {"tokenizer.json", "model.sub4"}) {
    std::string err;
    if (!sub4::io::hub_fetch(repo, f, dir, &err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    if (!err.empty()) std::printf("note: could not look for a newer %s (%s)\n", f, err.c_str());
  }
  SetThreadExecutionState(ES_CONTINUOUS);
  const std::wstring path = dir + L"\\model.sub4";
  WIN32_FILE_ATTRIBUTE_DATA fa{};
  GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fa);
  const uint64_t bytes = uint64_t(fa.nFileSizeHigh) << 32 | fa.nFileSizeLow, pieces = sub4::io::file_extents(path);
  if (sub4::io::badly_fragmented(pieces, bytes))
    std::printf("warning: model.sub4 is scattered over %llu places on the disk, which can make answers several times slower.\n"
                "         In a terminal opened as administrator, \"defrag %c: /X\" gathers free space; then delete model.sub4 and run this again.\n",
                static_cast<unsigned long long>(pieces), static_cast<char>(dir[0] < 128 ? dir[0] : '?'));
  if (only) return 0;
  model = utf8(path);
  args[2] = model.data();
  return cmd_chat(int(args.size()), args.data(), !chat, browser);
}

int cmd_gen(int argc, char** argv) {
  Args a;
  if (const int x = a.parse(argc, argv)) return x;
  sub4::EngineOptions& o = a.o;
  std::vector<int32_t>& ids = a.ids;
  const int n = a.n;
  sub4::Tokenizer tok;
  sub4::ChatFormat fmt;
  if (!a.prompt.empty()) {
    if (!load_tokenizer(a, argv[2], tok, fmt)) return 1;
    tok.encode(a.prompt, ids);
  }
  if (ids.empty()) { std::fprintf(stderr, "--ids or --prompt is required\n"); return 2; }
  std::string err;
  if (!sub4::io::limit_current_process_memory(a.o.ram_budget, &err)) std::fprintf(stderr, "warning: no RAM limit: %s\n", err.c_str());
  auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  try {
    sub4::Engine e;
    double t = now();
    if (!e.open(sub4::io::widen(argv[2]), o, &err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    std::printf("loaded in %.1f s\n%s\n", now() - t, e.memory_report().c_str());
    if (std::string(argv[1]) == "score") return score(e, ids, o.batch, a.save, a.base);
    const uint32_t V = e.config().vocab;
    std::vector<float> lg(V);
    t = now();
    e.eval(ids.data(), ids.size(), lg.data());
    std::printf("prompt: %zu tokens, %.2f tok/s\ntokens:", ids.size(), ids.size() / (now() - t));
    e.reset_stats();
    const auto& dc = e.moe().cache();
    const uint64_t reads0 = dc.disk_reads(), bytes0 = dc.disk_bytes();
    const double rms0 = dc.read_ms();
    const uint64_t faults0 = sub4::io::mem_snapshot().page_faults;
    t = now();
    std::string answer;
    sub4::PromptLookup seen;
    for (int32_t x : ids) seen.push(x);
    const sub4::GenerateStats gs = sub4::generate(e, lg, seen, std::max(n, 0), a.draft, sub4::Sampler({}), [&](int32_t x) {
      std::printf(" %d", x);
      std::fflush(stdout);
      answer += tok.bytes(x);
      return x == e.config().eos && !a.ignore_eos;
    });
    const int g = static_cast<int>(gs.tokens);
    const double dt = now() - t;
    const sub4::io::MemSnapshot mem = sub4::io::mem_snapshot();
    const auto& s = e.stats();
    const auto& m = e.moe_stats();
    const double r = m.routed ? 100.0 / m.routed : 0, k = 1.0 / std::max(g, 1);
    if (!answer.empty()) std::printf("\ntext: %s", answer.c_str());
    std::printf("\ngeneration: %.2f tok/s (per token: GPU wait %.1f ms, MoE %.1f ms of which disk %.1f ms, PLE + embedding I/O %.1f ms, lm_head %.1f ms)\n",
                g / dt, s.gpu_wait_ms * k, s.moe_ms * k, m.disk_wait_ms * k, s.io_ms * k, s.head_ms * k);
    std::printf("speculation: %llu steps, %llu tokens drafted, %llu accepted\n", (unsigned long long)gs.steps,
                (unsigned long long)gs.drafted, (unsigned long long)gs.accepted);
    std::printf("experts: pinned VRAM %.1f%%, LFU VRAM %.1f%%, CPU from RAM %.1f%%, CPU from disk %.1f%%; lookahead recall %.1f%%\n",
                m.gpu_pinned * r, m.gpu_lfu * r, m.cpu_ram * r, m.cpu_disk * r, m.predicted ? 100.0 * m.predicted_hit / m.predicted : 0.0);
    const double nr = double(dc.disk_reads() - reads0);
    std::printf("expert reads per token: %.0f reads, %.0f MiB; %.1f ms per read (submit to seen complete)\n", nr / std::max(g, 1),
                (dc.disk_bytes() - bytes0) / 1048576.0 / std::max(g, 1), nr ? (dc.read_ms() - rms0) / nr : 0.0);
    std::printf("page faults: %.0f per token; %.0f MiB physical RAM free; expert cache now %.0f MiB\n", double(mem.page_faults - faults0) / std::max(g, 1),
                mem.avail_phys / 1048576.0, dc.arena_bytes() / 1048576.0);
    if (o.profile) {
      std::printf("MoE time per token: route %.2f, lookahead %.2f, GPU submit %.2f, CPU experts %.2f ms (gate+up %.2f, activation %.2f, down %.2f, sum %.2f)\n",
                  m.route_ms * k, m.predict_ms * k, m.submit_ms * k, m.cpu_ms * k, m.gate_up_ms * k, m.act_ms * k, m.down_ms * k, m.sum_ms * k);
      std::vector<std::pair<std::string, sub4::vk::Profiler::Row>> rows(e.profiler().rows().begin(), e.profiler().rows().end());
      std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
      double sum = 0;
      for (const auto& x : rows) sum += x.second.ms;
      std::printf("GPU time per token: %.1f ms\n", sum * k);
      for (const auto& x : rows)
        std::printf("  %-24s %8.2f ms  %5.1f%%  %6.1f calls  %7.3f ms each\n", x.first.c_str(), x.second.ms * k, 100 * x.second.ms / sum,
                    x.second.n * k, x.second.ms / x.second.n);
    }
    std::printf("peak: VRAM %.0f MiB (limit %.0f), process commit %.0f MiB (job limit %.0f)\n", e.context().vram_peak() / 1048576.0,
                e.context().vram_limit() / 1048576.0, sub4::io::job_peak_process_memory() / 1048576.0, o.ram_budget / 1048576.0);
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
#endif
}  // namespace

int main(int argc, char** argv) {
  SetConsoleOutputCP(CP_UTF8);
  if (argc == 2 && std::string(argv[1]) == "--version") { std::printf("sub4 %s\n", SUB4_RELEASE); return 0; }
  if (argc >= 3 && std::string(argv[1]) == "info") return cmd_info(argv[2]);
#ifdef SUB4_WITH_VULKAN
  if (argc >= 3 && (std::string(argv[1]) == "gen" || std::string(argv[1]) == "score")) return cmd_gen(argc, argv);
  if (argc >= 3 && std::string(argv[1]) == "run") return cmd_run(argc, argv);
  if (argc >= 3 && std::string(argv[1]) == "chat") return cmd_chat(argc, argv, false);
  if (argc >= 3 && std::string(argv[1]) == "serve") return cmd_chat(argc, argv, true);
  if (argc >= 4 && std::string(argv[1]) == "stepcost") return cmd_stepcost(argv[2], argv[3]);
  if (argc >= 2 && std::string(argv[1]) == "devices") {
    std::string err;
    sub4::vk::Context ctx;
    if (!ctx.init({}, &err)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    ctx.print_summary();
    return 0;
  }
#endif
  std::printf("usage: sub4 run OWNER/REPO [--dir FOLDER] [--chat] [--no-browser] [--download-only] [options]   download from Hugging Face and start\n"
              "       sub4 chat MODEL.sub4 [--system TEXT] [--no-think] [--temp T] [--top-p P] [--top-k K] [--seed N] [-n MAX] [options]\n"
              "       sub4 serve MODEL.sub4 [--port 8080] [--no-think] [--temp T] [options]   chat page and OpenAI-compatible API on 127.0.0.1\n"
              "       (both read tokenizer.json next to the model, or --tokenizer FILE)\n"
              "       sub4 info MODEL.sub4 | sub4 devices\n"
              "       sub4 score MODEL.sub4 --ids 1,2,3 [--save FILE] [--base FILE] [gen options]   perplexity of a text\n"
              "       sub4 gen MODEL.sub4 --ids 1,2,3 | --prompt TEXT [-n N] [--ctx N] [--batch N] [--threads N] [--vram-limit-mib N]\n"
              "                [--mem-profile auto|8|16|32] [--vram-experts-mib N] [--ram-experts-mib N] [--no-lookahead] [--lookahead-margin L] [--no-crc] [--ignore-eos] [--ping-pong] [--cpu-float] [--free-ram-mib N] [--ple-hot 0|1] [--draft N] [--top-p-expert P] [--min-experts N] [--cache-bias B] [--trace FILE] [--profile]\n");
  return 2;
}
