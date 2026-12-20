#include "text/chat_format.h"

#include <algorithm>
#include <stdexcept>

namespace sub4 {

bool ChatFormat::init(const Tokenizer& t, std::string* err) {
  t_ = &t;
  im_start_ = t.special("<|im_start|>");
  im_end_ = t.special("<|im_end|>");
  eot_ = t.special("<|endoftext|>");
  think_ = t.special("<think>");
  think_end_ = t.special("</think>");
  call_ = t.special("<tool_call>");
  call_end_ = t.special("</tool_call>");
  if (call_ >= 0 && call_end_ >= 0 && im_start_ >= 0 && im_end_ >= 0 && eot_ >= 0 && think_ >= 0 && think_end_ >= 0) return true;
  if (err) *err = "the tokenizer lacks the chat control tokens";
  return false;
}

std::string ChatFormat::trim(const std::string& s) {
  static const char* const ws[] = {" ", "\t", "\n", "\r", "\v", "\f", "\xC2\xA0", "\xE3\x80\x80"};
  size_t a = 0, b = s.size();
  for (bool more = true; more;) {
    more = false;
    for (const std::string w : ws) {
      if (b - a >= w.size() && s.compare(a, w.size(), w) == 0) { a += w.size(); more = true; }
      if (b - a >= w.size() && s.compare(b - w.size(), w.size(), w) == 0) { b -= w.size(); more = true; }
    }
  }
  return s.substr(a, b - a);
}

void ChatFormat::begin(std::vector<int32_t>& ids, bool thinking, const std::vector<std::string>& tools) const {
  ids.push_back(im_start_);
  t_->encode(std::string("system\nReasoning effort is set to ") + (thinking ? "high." : "off."), ids);
  if (!tools.empty()) {
    t_->encode("\n\n", ids);
    t_->encode("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", ids);
    for (const std::string& s : tools) {
      t_->encode(s, ids);
      t_->encode("\n", ids);
    }
    t_->encode("</tools>\n\nIf you choose to call a function, use exactly this format:\n", ids);
    ids.push_back(call_);
    t_->encode("\n", ids);
    t_->encode("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", ids);
    ids.push_back(call_end_);
  }
  close_reply(ids);
}

void ChatFormat::add(std::vector<int32_t>& ids, const ChatMessage& m, bool thinking) const {
  if (m.role == "assistant") {
    const std::string why = trim(m.reasoning);
    ids.push_back(im_start_);
    t_->encode("assistant\n", ids);
    ids.push_back(think_);
    if (thinking || !why.empty()) t_->encode(why, ids);
    ids.push_back(think_end_);
    t_->encode(trim(m.content), ids);
    for (const ToolCall& c : m.tool_calls) {
      ids.push_back(call_);
      t_->encode("\n", ids);
      t_->encode(tool_call_body(c), ids);
      ids.push_back(call_end_);
    }
  } else if (m.role == "system" || m.role == "developer" || m.role == "user") {
    ids.push_back(im_start_);
    t_->encode(m.role == "user" ? "user\n" : "system\n", ids);
    t_->encode(m.content, ids);
  } else if (m.role == "tool") {
    ids.push_back(im_start_);
    t_->encode("tool\n", ids);
    t_->encode(m.content, ids);
    t_->encode("\n", ids);
  } else {
    throw std::invalid_argument("unsupported message role: " + m.role);
  }
  close_reply(ids);
}

void ChatFormat::open_reply(std::vector<int32_t>& ids, bool thinking) const {
  ids.push_back(im_start_);
  t_->encode("assistant\n", ids);
  ids.push_back(think_);
  if (!thinking) ids.push_back(think_end_);
}

std::string ChatFormat::open_call(std::vector<int32_t>& ids, const std::string& name) const {
  // Without a name stop before "=": the model writes it in one token with the beginning of the name.
  const std::string body = name.empty() ? "<function" : "<function=" + name + ">\n";
  ids.push_back(call_);
  t_->encode("\n", ids);
  t_->encode(body, ids);
  return "<tool_call>\n" + body;
}

std::vector<ChatMessage> ChatFormat::in_call_order(std::vector<ChatMessage> m) {
  const ChatMessage* asked = nullptr;
  for (size_t i = 0; i < m.size(); ++i) {
    if (m[i].role == "assistant") asked = &m[i];
    if (m[i].role != "tool") continue;
    size_t e = i;
    while (e < m.size() && m[e].role == "tool") ++e;
    auto place = [&](const ChatMessage& t) {
      size_t k = 0;
      while (asked && k < asked->tool_calls.size() && (t.tool_call_id.empty() || asked->tool_calls[k].id != t.tool_call_id)) ++k;
      return asked && k < asked->tool_calls.size() ? k : SIZE_MAX;
    };
    if (std::none_of(m.begin() + i, m.begin() + e, [&](const ChatMessage& t) { return place(t) == SIZE_MAX; }))
      std::stable_sort(m.begin() + i, m.begin() + e, [&](const ChatMessage& a, const ChatMessage& b) { return place(a) < place(b); });
    i = e - 1;
  }
  return m;
}

void ChatFormat::close_reply(std::vector<int32_t>& ids) const {
  ids.push_back(im_end_);
  t_->encode("\n", ids);
}

}  // namespace sub4
