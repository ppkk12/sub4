#include "text/chat_format.h"

#include <stdexcept>

namespace sub4 {

bool ChatFormat::init(const Tokenizer& t, std::string* err) {
  t_ = &t;
  im_start_ = t.special("<|im_start|>");
  im_end_ = t.special("<|im_end|>");
  eot_ = t.special("<|endoftext|>");
  think_ = t.special("<think>");
  think_end_ = t.special("</think>");
  if (im_start_ >= 0 && im_end_ >= 0 && eot_ >= 0 && think_ >= 0 && think_end_ >= 0) return true;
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

void ChatFormat::begin(std::vector<int32_t>& ids, bool thinking) const {
  ids.push_back(im_start_);
  t_->encode(std::string("system\nReasoning effort is set to ") + (thinking ? "high." : "off."), ids);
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
  } else if (m.role == "system" || m.role == "developer" || m.role == "user") {
    ids.push_back(im_start_);
    t_->encode((m.role == "user" ? "user\n" : "system\n") + m.content, ids);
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

void ChatFormat::close_reply(std::vector<int32_t>& ids) const {
  ids.push_back(im_end_);
  t_->encode("\n", ids);
}

}  // namespace sub4
