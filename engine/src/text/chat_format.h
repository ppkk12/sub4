// Turns chat messages into token ids the way the model's chat_template.jinja does (text only, no tools).
// Message text is encoded without special tokens, so it cannot imitate a control token such as <|im_end|>.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "text/tokenizer.h"

namespace sub4 {

struct ChatMessage {
  std::string role;       // system, developer, user, assistant
  std::string content;
  std::string reasoning;  // assistant only
  bool operator==(const ChatMessage&) const = default;
};

class ChatFormat {
 public:
  bool init(const Tokenizer& t, std::string* err);
  // thinking: let the model reason before it answers. Throws std::invalid_argument on an unknown role.
  void begin(std::vector<int32_t>& ids, bool thinking) const;  // the fixed system header
  void add(std::vector<int32_t>& ids, const ChatMessage& m, bool thinking) const;
  void open_reply(std::vector<int32_t>& ids, bool thinking) const;
  void close_reply(std::vector<int32_t>& ids) const;           // after a generated reply, whose end token was not evaluated

  int32_t im_end() const { return im_end_; }
  int32_t end_of_text() const { return eot_; }
  int32_t think_end() const { return think_end_; }
  const Tokenizer& tokenizer() const { return *t_; }
  static std::string trim(const std::string& s);

 private:
  const Tokenizer* t_ = nullptr;
  int32_t im_start_ = -1, im_end_ = -1, eot_ = -1, think_ = -1, think_end_ = -1;
};

}  // namespace sub4
