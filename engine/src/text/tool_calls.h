// The model's tool-call markup, following its published encoder and detector (encoding_qwen4.py, qwen4_detector.py):
//   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
#pragma once
#include <string>
#include <vector>

#include "util/json.h"

namespace sub4 {

struct ToolCall {
  std::string id, name;
  std::string arguments;  // a JSON object, as in the OpenAI API
  bool operator==(const ToolCall& o) const;  // same function and same arguments; ids are not part of the prompt
};

// Splits a reply into visible text and tool calls while it is being generated.
class ToolParser {
 public:
  explicit ToolParser(std::vector<Json> tools) : tools_(std::move(tools)) {}  // each {"type": "function", "function": {...}}
  // Returns the text that can be shown now. Complete calls are appended to `calls`.
  std::string push(const std::string& s);
  // What is left at the end: held-back text, or the raw markup of a call that was never completed.
  std::string finish();
  std::vector<ToolCall> calls;

 private:
  bool parse(const std::string& body, ToolCall& out) const;  // body: between <tool_call> and </tool_call>
  std::vector<Json> tools_;
  std::string       buf_;
  bool              in_call_ = false;
};

// Between the two control tokens, starting after "<tool_call>\n". Throws std::invalid_argument if the arguments are no JSON object.
std::string tool_call_body(const ToolCall& c);

}  // namespace sub4
