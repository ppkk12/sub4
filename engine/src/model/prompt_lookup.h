// Draft tokens by prompt lookup: if the last kMatch tokens occurred before in the conversation, guess that the text
// goes on the same way. A wrong draft is expensive (every token in a step costs about half a step more, because
// experts, SSD reads and lm_head scale with the tokens), so the match is long and the draft short: it triggers while
// the model copies text and stays silent otherwise.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sub4 {

class PromptLookup {
 public:
  static constexpr size_t kMatch = 6;

  void push(int32_t token) {
    tok_.push_back(token);
    const size_t n = tok_.size();
    if (n > kMatch) at_[hash(n - 1 - kMatch)] = n - 1;  // what followed the kMatch tokens before this one
  }
  // At most `max` tokens that may follow the ones pushed so far.
  std::vector<int32_t> draft(size_t max) const {
    const size_t n = tok_.size();
    if (n < kMatch) return {};
    const auto it = at_.find(hash(n - kMatch));
    if (it == at_.end() || !std::equal(tok_.end() - kMatch, tok_.end(), tok_.begin() + (it->second - kMatch))) return {};
    const size_t p = it->second;
    return {tok_.begin() + p, tok_.begin() + std::min(n, p + max)};
  }

 private:
  uint64_t hash(size_t first) const {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = first; i < first + kMatch; ++i) h = (h ^ static_cast<uint32_t>(tok_[i])) * 1099511628211ull;
    return h;
  }
  std::vector<int32_t>                 tok_;
  std::unordered_map<uint64_t, size_t> at_;  // hash of kMatch tokens -> index of the token after their last occurrence
};

}  // namespace sub4
