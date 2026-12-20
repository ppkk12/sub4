#include "model/chat_session.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace sub4 {
namespace {
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

void ChatSession::reset() {
  e_.reset();
  done_.clear();
  history_.clear();
  tail_.clear();
}

ChatResult ChatSession::reply(const ChatRequest& q, const OnText& text, const OnProgress& progress, const OnTool& tool) {
  if (q.messages.empty()) throw std::invalid_argument("messages must not be empty");
  // Clients send our reply back without its reasoning, so only role and text are compared.
  auto same = [](const ChatMessage& a, const ChatMessage& b) {
    return a.role == b.role && (a.role == "assistant" ? ChatFormat::trim(a.content) == ChatFormat::trim(b.content) && a.tool_calls == b.tool_calls : a.content == b.content);
  };
  const std::vector<ChatMessage> msgs = ChatFormat::in_call_order(q.messages);
  std::vector<std::string> tools;
  for (const Json& t : q.tools) tools.push_back(t.dump());
  std::vector<int32_t> ids;
  const size_t h = history_.size();
  bool more = h && q.thinking == thinking_ && tools == tools_ && msgs.size() > h && std::equal(history_.begin(), history_.end(), msgs.begin(), same);
  if (more) {
    ids = tail_;
    f_.close_reply(ids);
  } else {
    f_.begin(ids, q.thinking, tools);
  }
  for (size_t i = more ? h : 0; i < msgs.size(); ++i) f_.add(ids, msgs[i], q.thinking);
  f_.open_reply(ids, q.thinking);
  std::vector<int32_t> force;  // must_call: the beginning of the call, put in the model's mouth once it has finished thinking
  std::string          forced = q.must_call ? f_.open_call(force, q.must_name) : "";
  if (!q.thinking) ids.insert(ids.end(), force.begin(), force.end());
  const size_t total = ids.size() + (more ? done_.size() : 0);
  if (total >= e_.ctx()) throw std::invalid_argument("the conversation has " + std::to_string(total) + " tokens, the context holds " + std::to_string(e_.ctx()));
  if (!more) reset();
  history_.clear();  // until this reply is complete
  tail_.clear();
  tools_ = std::move(tools);
  thinking_ = q.thinking;

  ChatResult r;
  r.reply.role = "assistant";
  r.prompt_tokens = static_cast<uint32_t>(total);
  r.p.prompt_total = static_cast<uint32_t>(ids.size());
  double t0 = now_s();
  bool   go = true;
  for (size_t i = 0; i < ids.size() && go;) {
    const size_t n = std::min<size_t>(32, ids.size() - i);
    e_.eval(&ids[i], n, lg_.data());
    done_.insert(done_.end(), ids.begin() + i, ids.begin() + i + n);
    i += n;
    r.p.prompt_done = static_cast<uint32_t>(i);
    r.p.prompt_s = now_s() - t0;
    go = progress(r.p);
  }
  if (!go) { r.finish = "cancelled"; return r; }

  PromptLookup seen;
  for (int32_t t : done_) seen.push(t);
  Utf8Stream  u8;
  bool        reasoning = q.thinking, cancelled = false, stopped = false;
  std::string held;  // answer text that may be the beginning of a stop string
  auto put = [&](const std::string& s) {
    if (s.empty()) return;
    (reasoning ? r.reply.reasoning : r.reply.content) += s;
    text(reasoning, s);
  };
  // Returns true once a stop string is complete.
  auto show = [&](const std::string& s) {
    if (reasoning || q.stop.empty()) { put(s); return false; }
    held += s;
    size_t cut = std::string::npos, keep = 0;
    for (const std::string& w : q.stop) {
      if (w.empty()) continue;
      cut = std::min(cut, held.find(w));
      for (size_t n = std::min(w.size() - 1, held.size()); n > keep; --n)
        if (held.compare(held.size() - n, n, w, 0, n) == 0) keep = n;
    }
    const bool hit = cut != std::string::npos;
    const size_t n = hit ? cut : held.size() - keep;
    put(held.substr(0, n));
    held.erase(0, n);
    if (hit) held.clear();
    return hit;
  };
  ToolParser calls(q.tools);
  auto add = [&](const std::string& s) {
    if (reasoning || q.tools.empty()) return show(s);
    const size_t had = calls.calls.size();
    const bool hit = show(calls.push(s));
    for (size_t i = had; i < calls.calls.size(); ++i) if (tool) tool(i, calls.calls[i]);
    return hit;
  };
  if (!q.thinking) add(forced);
  Sampler pick(q.sampling);
  t0 = now_s();
  const uint32_t most = q.max_tokens ? q.max_tokens : UINT32_MAX;
  bool thought = false;  // stopped after the reasoning to force a call
  auto emit = [&](int32_t t) {
    ++r.p.generated;
    r.p.generate_s = now_s() - t0;
    if (t == f_.im_end() || t == f_.end_of_text()) return stopped = true;
    if (reasoning && t == f_.think_end()) {
      put(u8.finish());
      reasoning = false;
      if (q.must_call) return thought = true;
    } else if (add(u8.push(f_.tokenizer().bytes(t)))) {
      return stopped = true;
    }
    if (q.one_call && !calls.calls.empty()) {
      tail_.assign(1, t);
      return stopped = true;
    }
    if (!progress(r.p)) return cancelled = true;
    done_.push_back(t);
    return false;
  };
  r.gen = generate(e_, lg_, seen, most, q.max_draft, pick, emit);
  if (thought && e_.position() + force.size() + 1 < e_.ctx() && r.p.generated < most) {
    force.insert(force.begin(), f_.think_end());
    e_.eval(force.data(), force.size(), lg_.data());
    done_.insert(done_.end(), force.begin(), force.end());
    for (int32_t t : force) seen.push(t);
    add(forced);
    const GenerateStats g = generate(e_, lg_, seen, most - r.p.generated, q.max_draft, pick, emit);
    r.gen.tokens += g.tokens; r.gen.steps += g.steps; r.gen.drafted += g.drafted; r.gen.accepted += g.accepted;
  }
  r.p.generate_s = now_s() - t0;
  if (!add(u8.finish()) && !show(reasoning ? "" : calls.finish())) put(held);
  r.reply.tool_calls = calls.calls;
  r.finish = cancelled ? "cancelled" : !stopped ? "length" : calls.calls.empty() ? "stop" : "tool_calls";
  if (!cancelled && !reasoning) {  // a reply cut off while reasoning has no place in the chat format
    history_ = msgs;
    history_.push_back(r.reply);
  }
  return r;
}

}  // namespace sub4
