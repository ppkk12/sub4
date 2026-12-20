#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <windows.h>
#include <shellapi.h>
#include <ws2tcpip.h>
#include <io.h>

#include "server/server.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "io/job_limits.h"
#include "util/json.h"
#include "web_index.h"

namespace sub4 {
namespace {
constexpr size_t kMaxHeader = 64 << 10, kMaxBody = 8 << 20;
constexpr double kMiB = 1048576.0;

struct HttpError { int code; std::string msg; };

std::string quote(const std::string& s) { return Json::quote(s); }
std::string call_json(const ToolCall& c) {
  return "{\"id\":" + quote(c.id) + ",\"type\":\"function\",\"function\":{\"name\":" + quote(c.name) + ",\"arguments\":" + quote(c.arguments) + "}}";
}

struct Request { std::string method, path, body; std::map<std::string, std::string> head; };

class Conn {
 public:
  explicit Conn(SOCKET s) : s_(s) {}
  ~Conn() { shutdown(s_, SD_SEND); closesocket(s_); }
  Conn(const Conn&) = delete;
  Conn& operator=(const Conn&) = delete;

  bool send(const std::string& d) {
    for (size_t i = 0; ok_ && i < d.size();) {
      const int n = ::send(s_, d.data() + i, static_cast<int>(std::min<size_t>(d.size() - i, 1 << 20)), 0);
      if (n <= 0) ok_ = false; else i += size_t(n);
    }
    return ok_;
  }
  // False once the client has gone away.
  bool alive() {
    fd_set r;
    FD_ZERO(&r);
    FD_SET(s_, &r);
    timeval now{0, 0};
    char c;
    if (ok_ && select(0, &r, nullptr, nullptr, &now) > 0 && recv(s_, &c, 1, MSG_PEEK) <= 0) ok_ = false;
    return ok_;
  }
  bool reply(int code, const std::string& body, const char* type = "application/json", const char* head = "") {
    const char* text = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" :
                       code == 405 ? "Method Not Allowed" : code == 413 ? "Content Too Large" : code == 415 ? "Unsupported Media Type" : "Internal Server Error";
    return send("HTTP/1.1 " + std::to_string(code) + " " + text + "\r\nContent-Type: " + type + "\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n" + head + "\r\n" + body);
  }
  Request read() {
    std::string d;
    size_t end;
    while ((end = d.find("\r\n\r\n")) == std::string::npos) {
      if (d.size() > kMaxHeader) throw HttpError{413, "header too large"};
      more(d);
    }
    Request q;
    const std::string h = d.substr(0, end);
    size_t at = std::min(h.find("\r\n"), h.size());
    const std::string line = h.substr(0, at);
    const size_t a = line.find(' '), b = line.find(' ', a == std::string::npos ? a : a + 1);
    if (a == std::string::npos || b == std::string::npos) throw HttpError{400, "bad request line"};
    q.method = line.substr(0, a);
    q.path = line.substr(a + 1, b - a - 1);
    q.path = q.path.substr(0, q.path.find('?'));
    while (at < h.size()) {
      at += 2;
      const size_t e = std::min(h.find("\r\n", at), h.size()), c = h.find(':', at);
      if (c < e) {
        std::string k = h.substr(at, c - at);
        std::transform(k.begin(), k.end(), k.begin(), [](char x) { return x >= 'A' && x <= 'Z' ? char(x + 32) : x; });
        q.head[k] = ChatFormat::trim(h.substr(c + 1, e - c - 1));
      }
      at = e;
    }
    q.body = d.substr(end + 4);
    if (q.head.count("transfer-encoding")) throw HttpError{400, "send a Content-Length instead of a chunked body"};
    const std::string len = q.head.count("content-length") ? q.head["content-length"] : "0";
    if (len.empty() || len.size() > 9 || len.find_first_not_of("0123456789") != std::string::npos) throw HttpError{400, "bad Content-Length"};
    const size_t n = std::stoul(len);
    if (n > kMaxBody) throw HttpError{413, "body too large"};
    if (q.body.size() < n && q.head.count("expect")) send("HTTP/1.1 100 Continue\r\n\r\n");
    while (q.body.size() < n) more(q.body);
    q.body.resize(n);
    return q;
  }

 private:
  void more(std::string& d) {
    char b[16384];
    const int n = recv(s_, b, sizeof b, 0);
    if (n <= 0) throw HttpError{0, ""};
    d.append(b, size_t(n));
  }
  SOCKET s_;
  bool   ok_ = true;
};

// Web pages the user visits can reach 127.0.0.1 too. The Host check stops DNS rebinding; requiring a JSON content
// type makes browsers ask for permission first (CORS), which this server never grants.
void check_origin(const Request& q) {
  const auto h = q.head.find("host");
  std::string host = h == q.head.end() ? "" : h->second;
  host = host.substr(0, host.rfind(':'));
  if (host != "127.0.0.1" && host != "localhost") throw HttpError{403, "this server only answers to 127.0.0.1 and localhost"};
  if (q.method == "POST") {
    const auto t = q.head.find("content-type");
    if (t == q.head.end() || t->second.rfind("application/json", 0) != 0) throw HttpError{415, "Content-Type must be application/json"};
  }
}

class Server {
 public:
  Server(Engine& e, const ChatFormat& f, const ServeOptions& o) : e_(e), o_(o), chat_(e, f) {}

  void handle(SOCKET s) {
    Conn c(s);
    try {
      const Request q = c.read();
      check_origin(q);
      if (q.path == "/v1/chat/completions") {
        if (q.method != "POST") throw HttpError{405, "use POST"};
        complete(c, q.body);
      } else if (q.path == "/v1/models") {
        c.reply(200, "{\"object\":\"list\",\"data\":[{\"id\":" + quote(o_.model) + ",\"object\":\"model\",\"created\":0,\"owned_by\":\"local\"}]}");
      } else if (q.path == "/") {
        // Self-contained page: it may talk to this server only, and no other site may frame it.
        c.reply(200, std::string(reinterpret_cast<const char*>(web_index), sizeof web_index), "text/html; charset=utf-8",
                "Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'self'; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n");
      } else if (q.path == "/status") {
        c.reply(200, status());
      } else {
        throw HttpError{404, "unknown path " + q.path};
      }
    } catch (const HttpError& x) {
      if (x.code) c.reply(x.code, error(x.msg, x.code < 500 ? "invalid_request_error" : "server_error"));
    } catch (const std::exception& x) {
      c.reply(500, error(x.what(), "server_error"));
    }
  }

 private:
  static std::string error(const std::string& m, const char* type) {
    return "{\"error\":{\"message\":" + quote(m) + ",\"type\":\"" + type + "\",\"param\":null,\"code\":null}}";
  }
  // now_tok_s, hit, ssd: over the last few seconds, -1 = nothing measured yet
  struct Live { const char* state = "idle"; ChatProgress p; uint64_t requests = 0; double now_tok_s = 0, hit = -1, ssd = 0; };
  struct Mark { double s = 0; uint32_t tokens = 0; uint64_t disk = 0, from_disk = 0, routed = 0; };

  void show(const ChatProgress& p, const char* state) {
    // Called by the thread that runs the engine, so its counters can be read here.
    const MoeStats& m = e_.moe_stats();
    const Mark now{std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(), p.generated, e_.moe().cache().disk_bytes(), m.cpu_disk, m.routed};
    if (p.generated < 2) marks_.clear();
    marks_.push_back(now);
    while (marks_.size() > 2 && now.s - marks_[1].s > 3) marks_.pop_front();
    const Mark& a = marks_.front();
    std::lock_guard<std::mutex> g(live_mu_);
    live_.p = p;
    live_.state = state;
    if (const double dt = now.s - a.s; dt > 0 && now.routed > a.routed) {
      live_.now_tok_s = (now.tokens - a.tokens) / dt;
      live_.hit = 100.0 * (1 - double(now.from_disk - a.from_disk) / double(now.routed - a.routed));
      live_.ssd = double(now.disk - a.disk) / kMiB / dt;
    }
  }
  std::string status() {
    Live l;
    { std::lock_guard<std::mutex> g(live_mu_); l = live_; }
    const io::MemSnapshot m = io::mem_snapshot();
    char b[512];
    std::snprintf(b, sizeof b,
                  "{\"state\":\"%s\",\"requests\":%llu,\"prompt_tokens\":%u,\"prompt_total\":%u,\"generated_tokens\":%u,\"tok_s\":%.2f,\"prompt_tok_s\":%.2f,"
                  "\"now_tok_s\":%.2f,\"cache_hit_pct\":%.1f,\"ssd_mib_s\":%.0f,\"vram_mib\":%.0f,\"vram_limit_mib\":%.0f,\"ram_mib\":%.0f,\"ram_limit_mib\":%.0f,\"free_ram_mib\":%.0f}",
                  l.state, (unsigned long long)l.requests, l.p.prompt_done, l.p.prompt_total, l.p.generated, l.p.tok_s(),
                  rate(l.p.prompt_done, l.p.prompt_s), l.now_tok_s, l.hit, l.ssd, e_.context().vram_peak() / kMiB, e_.context().vram_limit() / kMiB, m.private_commit / kMiB,
                  e_.options().ram_budget / kMiB, m.avail_phys / kMiB);
    return b;
  }
  static double rate(uint32_t n, double s) { return s > 0 ? n / s : 0; }
  void log(const ChatProgress& p, bool last) {
    const io::MemSnapshot m = io::mem_snapshot();
    std::printf("%s[%s] prompt %u/%u (%.1f tok/s) | answer %u tokens, %.2f tok/s | VRAM %.0f MiB | RAM %.0f MiB%s", console_ ? "\r" : "", last ? "done" : "busy",
                p.prompt_done, p.prompt_total, rate(p.prompt_done, p.prompt_s), p.generated, p.tok_s(),
                e_.context().vram_peak() / kMiB, m.private_commit / kMiB, last ? "   \n" : "   ");
    std::fflush(stdout);
  }

  static void parse_tools(const Json& j, ChatRequest& q) {
    for (const Json& t : j["tools"].arr) {
      if (t.string("type", "function") != "function" || t["function"].string("name", "").empty())
        throw HttpError{400, "only tools of type function, with a name, are supported"};
      Json x = t;
      if (t["type"].is_null()) {  // the model expects the complete form
        x = Json{};
        x.type = Json::Obj;
        x.keys = {"type", "function"};
        x.obj["type"].type = Json::Str;
        x.obj["type"].str = "function";
        x.obj["function"] = t["function"];
      }
      q.tools.push_back(std::move(x));
    }
    const Json& c = j["tool_choice"];
    if (c.type == Json::Str) {
      if (c.str != "auto" && c.str != "none" && c.str != "required") throw HttpError{400, "tool_choice must be auto, none, required or a function"};
      if (c.str == "none") q.tools.clear();
      q.must_call = c.str == "required";
    } else if (c.type == Json::Obj) {
      q.must_call = true;
      q.must_name = c["function"].string("name", c.string("name", ""));
      if (std::none_of(q.tools.begin(), q.tools.end(), [&](const Json& t) { return t["function"].string("name", "") == q.must_name; }))
        throw HttpError{400, "tool_choice names a function that is not in tools"};
    }
    if (q.must_call && q.tools.empty()) throw HttpError{400, "tool_choice needs tools"};
    const Json& p = j["parallel_tool_calls"];
    q.one_call = (p.type == Json::Bool && !p.b) || !q.must_name.empty();
  }

  ChatRequest parse(const Json& j) const {
    ChatRequest q;
    q.thinking = o_.thinking;
    q.sampling = o_.sampling;
    q.max_draft = o_.max_draft;
    parse_tools(j, q);
    if (j.number("n", 1) != 1) throw HttpError{400, "only n = 1 is supported"};
    for (const Json& m : j["messages"].arr) {
      ChatMessage x{m.string("role", ""), m.string("content", ""), m.string("reasoning_content", m.string("reasoning", "")), {}, m.string("tool_call_id", "")};
      for (const Json& p : m["content"].arr) {
        if (p.string("type", "") != "text") throw HttpError{400, "only text content is supported"};
        x.content += p.string("text", "");
      }
      for (const Json& t : m["tool_calls"].arr) {
        const Json& f = t["function"];
        // The API has the arguments as text; some clients send the object itself.
        x.tool_calls.push_back({t.string("id", ""), f.string("name", ""), f["arguments"].type == Json::Obj ? f["arguments"].dump() : f.string("arguments", "")});
        if (x.tool_calls.back().name.empty()) throw HttpError{400, "a tool call needs function.name"};
      }
      q.messages.push_back(std::move(x));
    }
    auto num = [&](const char* k, double def, double lo, double hi) {
      const double v = j.number(k, def);
      if (!(v >= lo && v <= hi)) throw HttpError{400, std::string(k) + " is out of range"};
      return v;
    };
    q.sampling.temperature = static_cast<float>(num("temperature", q.sampling.temperature, 0, 5));
    q.sampling.top_p = static_cast<float>(num("top_p", q.sampling.top_p, 0, 1));
    q.sampling.top_k = static_cast<uint32_t>(num("top_k", q.sampling.top_k, 0, 1e6));
    q.sampling.seed = static_cast<uint64_t>(num("seed", double(std::time(nullptr)), 0, 9e15));
    q.max_tokens = static_cast<uint32_t>(num("max_completion_tokens", num("max_tokens", 0, 0, 1e6), 0, 1e6));
    if (j["stop"].type == Json::Str) q.stop.push_back(j["stop"].str);
    for (const Json& s : j["stop"].arr) if (s.type == Json::Str) q.stop.push_back(s.str);
    const std::string effort = j.string("reasoning_effort", "");
    if (!effort.empty()) q.thinking = effort != "off" && effort != "none" && effort != "minimal";
    const Json& k = j["chat_template_kwargs"]["enable_thinking"];
    if (k.type == Json::Bool) q.thinking = k.b;
    return q;
  }

  void complete(Conn& c, const std::string& body) {
    Json j;
    std::string err;
    if (!Json::parse(body, j, &err)) throw HttpError{400, err};
    const ChatRequest q = parse(j);
    const bool stream = j["stream"].b, usage = j["stream_options"]["include_usage"].b;
    std::lock_guard<std::mutex> turn(engine_mu_);
    uint64_t id;
    { std::lock_guard<std::mutex> g(live_mu_); id = ++live_.requests; }
    const std::string head = "{\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + "-" + std::to_string(id) + "\",\"object\":\"chat.completion" +
                             (stream ? ".chunk" : "") + "\",\"created\":" + std::to_string(std::time(nullptr)) + ",\"model\":" + quote(o_.model);
    using Clock = std::chrono::steady_clock;
    bool started = false;
    Clock::time_point sent = Clock::now();
    auto event = [&](const std::string& s) { c.send(s + "\n\n"); sent = Clock::now(); };
    auto chunk = [&](const std::string& delta, const std::string& finish) {
      event("data: " + head + ",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":" + finish + "}]}");
    };
    auto start = [&] {
      if (started) return;
      started = true;
      c.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
      chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null");
    };
    double shown = 0;
    ChatResult r;
    struct Idle { Server* s; ~Idle() { std::lock_guard<std::mutex> g(s->live_mu_); s->live_.state = "idle"; } } idle{this};
    try {
      r = chat_.reply(q, [&](bool reasoning, const std::string& t) {
        if (!stream) return;
        chunk(std::string(reasoning ? "{\"reasoning_content\":" : "{\"content\":") + quote(t) + "}", "null");
      }, [&](const ChatProgress& p) {
        show(p, p.prompt_done < p.prompt_total ? "prompt" : "generating");
        if (stream) {
          start();
          // A long prompt or tool call sends nothing for minutes, and clients give up on a silent connection.
          if (Clock::now() - sent > std::chrono::seconds(5)) event(": prompt " + std::to_string(p.prompt_done) + "/" + std::to_string(p.prompt_total) + ", answer " + std::to_string(p.generated));
        }
        const double t = p.prompt_s + p.generate_s;
        if (console_ && t - shown > 0.5) { shown = t; log(p, false); }
        return c.alive();
      }, [&](size_t i, const ToolCall& t) {
        if (stream) chunk("{\"tool_calls\":[{\"index\":" + std::to_string(i) + "," + call_json(t).substr(1) + "]}", "null");
      });
    } catch (const std::invalid_argument& x) {
      throw HttpError{400, x.what()};
    } catch (const std::exception& x) {
      chat_.reset();
      std::fprintf(stderr, "\nerror: %s\n", x.what());
      if (!started) throw;
      c.send("data: " + error(x.what(), "server_error") + "\n\n");
      return;
    }
    show(r.p, "idle");
    log(r.p, true);
    char u[256];
    std::snprintf(u, sizeof u, "{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u}}",
                  r.prompt_tokens, r.p.generated, r.prompt_tokens + r.p.generated, r.prompt_tokens - r.p.prompt_total);
    const std::string finish = std::string("\"") + r.finish + "\"";
    if (stream) {
      start();
      chunk("{}", finish);
      if (usage) c.send("data: " + head + ",\"choices\":[],\"usage\":" + u + "}\n\n");
      c.send("data: [DONE]\n\n");
      return;
    }
    std::string msg = "{\"role\":\"assistant\",\"content\":" + (r.reply.content.empty() && !r.reply.tool_calls.empty() ? "null" : quote(r.reply.content));
    for (size_t i = 0; i < r.reply.tool_calls.size(); ++i) msg += (i ? "," : ",\"tool_calls\":[") + call_json(r.reply.tool_calls[i]);
    if (!r.reply.tool_calls.empty()) msg += "]";
    if (!r.reply.reasoning.empty()) msg += ",\"reasoning_content\":" + quote(r.reply.reasoning);
    c.reply(200, head + ",\"choices\":[{\"index\":0,\"message\":" + msg + "},\"finish_reason\":" + finish + "}],\"usage\":" + u + "}");
  }

  Engine&            e_;
  const ServeOptions o_;
  ChatSession        chat_;
  std::mutex         engine_mu_, live_mu_;
  const bool         console_ = _isatty(_fileno(stdout)) != 0;  // progress lines only where a person sees them
  Live               live_;
  std::deque<Mark>   marks_;  // engine thread only
};
}  // namespace

int serve(Engine& e, const ChatFormat& f, const ServeOptions& o) {
  WSADATA w;
  if (WSAStartup(MAKEWORD(2, 2), &w)) { std::fprintf(stderr, "error: Winsock is not available\n"); return 1; }
  const SOCKET l = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(o.port);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  BOOL only = TRUE;
  setsockopt(l, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&only), sizeof only);
  if (l == INVALID_SOCKET || bind(l, reinterpret_cast<sockaddr*>(&a), sizeof a) || listen(l, 16)) {
    std::fprintf(stderr, "error: cannot listen on 127.0.0.1:%u (Winsock error %d); try --port\n", o.port, WSAGetLastError());
    if (l != INVALID_SOCKET) closesocket(l);
    WSACleanup();
    return 1;
  }
  std::printf("chat page: http://127.0.0.1:%u/\nAPI:       http://127.0.0.1:%u/v1 (status: /status, Ctrl+C ends)\n", o.port, o.port);
  std::fflush(stdout);
  Server s(e, f, o);
  if (o.open_browser) ShellExecuteW(nullptr, L"open", (L"http://127.0.0.1:" + std::to_wstring(o.port) + L"/").c_str(), nullptr, nullptr, SW_SHOWNORMAL);
  std::atomic<int> open{0};
  for (;;) {
    const SOCKET c = accept(l, nullptr, nullptr);
    if (c == INVALID_SOCKET) continue;
    if (open >= 32) { closesocket(c); continue; }
    const DWORD ms = 30000;
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
    setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
    BOOL nodelay = TRUE;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof nodelay);
    ++open;
    std::thread([&s, &open, c] { s.handle(c); --open; }).detach();
  }
}

}  // namespace sub4
