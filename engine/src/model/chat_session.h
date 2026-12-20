// One conversation on one engine. A request that continues the previous one (same messages, our reply, something new)
// evaluates only the new part: the prompt runs at little more than generation speed, so this decides how a chat feels.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "model/engine.h"
#include "model/generate.h"
#include "text/chat_format.h"

namespace sub4 {

struct ChatRequest {
  std::vector<ChatMessage> messages;
  std::vector<std::string> stop;       // end the answer before any of these
  uint32_t                 max_tokens = 0;  // 0: until the context is full
  uint32_t                 max_draft = 3;
  bool                     thinking = true;
  std::vector<Json>        tools;           // {"type": "function", "function": {...}} each
  bool                     must_call = false;       // the reply has to be a tool call ...
  std::string              must_name;               // ... of this function, if not empty
  bool                     one_call = false;        // end the reply after its first tool call
  Sampling                 sampling;
};

struct ChatProgress {
  uint32_t prompt_done = 0, prompt_total = 0, generated = 0;
  double   prompt_s = 0, generate_s = 0;
  // The first token comes from the prompt's own logits, so it takes no time of its own.
  double   tok_s() const { return generated > 1 && generate_s > 0 ? (generated - 1) / generate_s : 0; }
};

struct ChatResult {
  ChatMessage   reply;
  ChatProgress  p;
  GenerateStats gen;
  uint32_t      prompt_tokens = 0;  // whole conversation; p.prompt_total of them were new
  const char*   finish = "stop";    // "stop", "tool_calls", "length" or "cancelled"
};

class ChatSession {
 public:
  ChatSession(Engine& e, const ChatFormat& f) : e_(e), f_(f), lg_(e.config().vocab) {}
  using OnText = std::function<void(bool reasoning, const std::string& utf8)>;
  using OnProgress = std::function<bool(const ChatProgress&)>;  // false cancels
  // Throws std::invalid_argument if the request cannot be served, std::runtime_error on engine errors.
  // tool(i, call) reports the reply's i-th tool call once it is complete; its markup is not passed to text().
  using OnTool = std::function<void(size_t i, const ToolCall&)>;
  ChatResult reply(const ChatRequest& q, const OnText& text, const OnProgress& progress, const OnTool& tool = {});
  void reset();

 private:
  Engine&                  e_;
  const ChatFormat&        f_;
  std::vector<float>       lg_;
  std::vector<int32_t>     done_;      // evaluated tokens
  std::vector<ChatMessage> history_;   // messages they stand for, our last reply included; empty if not continuable
  bool                     thinking_ = true;
  std::vector<std::string> tools_;     // offered in the evaluated prompt
  std::vector<int32_t>     tail_;      // end of our last reply that was not evaluated
};

}  // namespace sub4
