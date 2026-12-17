// Byte-level BPE tokenizer that reads a Hugging Face tokenizer.json (the Qwen layout). Produces the same ids as the HF
// `tokenizers` library; load() refuses files whose normalizer or pre-tokenizer it does not implement.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sub4 {

class Tokenizer {
 public:
  bool load(const std::wstring& path, std::string* err);
  // Appends the ids of UTF-8 `text`. special: recognize added tokens such as <|im_end|>. Leave it false for text that
  // comes from a user, so that it can never turn into a control token.
  void encode(std::string_view text, std::vector<int32_t>& ids, bool special = false) const;
  int32_t special(const std::string& name) const;  // id of an added token, or -1
  const std::string& bytes(int32_t id) const;      // may be an incomplete UTF-8 sequence; empty for unknown ids
  size_t size() const { return bytes_.size(); }

 private:
  void words(std::string_view text, std::vector<int32_t>& ids) const;
  void bpe(std::string_view word, std::vector<int32_t>& ids) const;

  struct Merge { uint32_t rank; int32_t id; };
  std::vector<std::string>                         bytes_;   // id -> raw bytes
  std::unordered_map<std::string_view, int32_t>    vocab_;   // views into bytes_
  std::unordered_map<uint64_t, Merge>              merges_;  // (left id, right id)
  std::vector<std::pair<std::string, int32_t>>     added_;
  bool                                             whole_word_ = false;  // ignore_merges: a word in the vocabulary is one token
};

// Joins streamed token bytes into whole UTF-8 characters.
class Utf8Stream {
 public:
  std::string push(std::string_view bytes);  // the characters that are complete now
  std::string finish();                      // U+FFFD if an incomplete character is left

 private:
  std::string rest_;
};

}  // namespace sub4
