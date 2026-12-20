// Turns chat messages into token ids the way the model's chat_template.jinja does (text only), split into the
// same pieces as its encoding_qwen4.py: where one piece ends decides which tokens the characters around it become.
// Message text is encoded without special tokens, so it cannot imitate a control token such as <|im_end|>.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "text/tokenizer.h"
#include "text/tool_calls.h"

namespace sub4 {

struct ChatMessage {
  std::string role;       // system, developer, user, assistant, tool
  std::string content;
  std::string reasoning;  // assistant only
  std::vector<ToolCall> tool_calls;  // assistant only
  std::string tool_call_id;          // tool only
};

class ChatFormat {
 public:
  bool init(const Tokenizer& t, std::string* err);
  // thinking: let the model reason before it answers. Throws std::invalid_argument on an unknown role.
  // The fixed system header. tools: {"type": "function", "function": {...}} each, as Json::dump() writes them.
  void begin(std::vector<int32_t>& ids, bool thinking, const std::vector<std::string>& tools = {}) const;
  void add(std::vector<int32_t>& ids, const ChatMessage& m, bool thinking) const;
  void open_reply(std::vector<int32_t>& ids, bool thinking) const;
  // Starts a tool call for the model: of `name`, or of a function it picks itself if name is empty. Returns the text.
  std::string open_call(std::vector<int32_t>& ids, const std::string& name) const;
  // Tool results in the order of the calls they answer, if every one of a run names its call.
  static std::vector<ChatMessage> in_call_order(std::vector<ChatMessage> m);
  void close_reply(std::vector<int32_t>& ids) const;           // after a generated reply, whose end token was not evaluated

  int32_t im_end() const { return im_end_; }
  int32_t end_of_text() const { return eot_; }
  int32_t think_end() const { return think_end_; }
  const Tokenizer& tokenizer() const { return *t_; }
  static std::string trim(const std::string& s);

 private:
  const Tokenizer* t_ = nullptr;
  int32_t im_start_ = -1, im_end_ = -1, eot_ = -1, think_ = -1, think_end_ = -1, call_ = -1, call_end_ = -1;
};

}  // namespace sub4
