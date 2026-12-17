// Token generation with speculative verification. Emits exactly the tokens that one-token-per-step generation emits:
// each position's token is picked from the logits computed from the tokens before it, and a draft is kept only as long
// as it equals the pick. That holds for sampling too, because the picks consume the random numbers in the same order.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "model/engine.h"
#include "model/prompt_lookup.h"

namespace sub4 {

struct GenerateStats {
  uint64_t tokens = 0, steps = 0, drafted = 0, accepted = 0;
};

struct Sampling {
  float    temperature = 0;  // 0: always the most likely token
  float    top_p = 1;
  uint32_t top_k = 0;        // 0: no limit
  uint64_t seed = 0;
};

class Sampler {
 public:
  explicit Sampler(const Sampling& s) : s_(s), rng_(s.seed) {}
  int32_t operator()(const float* lg, size_t V) {
    if (!(s_.temperature > 0)) return static_cast<int32_t>(std::max_element(lg, lg + V) - lg);
    const float mx = *std::max_element(lg, lg + V);
    c_.clear();
    // Tokens more than 30 temperatures below the best have no measurable probability.
    for (size_t i = 0; i < V; ++i) if (lg[i] > mx - 30 * s_.temperature || lg[i] == mx) c_.push_back({lg[i], static_cast<int32_t>(i)});
    const auto better = [](const C& a, const C& b) { return a.p != b.p ? a.p > b.p : a.id < b.id; };
    if (s_.top_k && c_.size() > s_.top_k) {
      std::nth_element(c_.begin(), c_.begin() + s_.top_k, c_.end(), better);
      c_.resize(s_.top_k);
    }
    std::sort(c_.begin(), c_.end(), better);
    double sum = 0;
    for (C& c : c_) sum += c.p = std::exp((c.p - mx) / s_.temperature);
    double kept = 0;
    size_t n = 0;
    while (n < c_.size() && (n == 0 || kept < s_.top_p * sum)) kept += c_[n++].p;
    double r = std::uniform_real_distribution<double>(0, kept)(rng_);
    for (size_t i = 0; i < n; ++i) if ((r -= c_[i].p) < 0) return c_[i].id;
    return c_[n - 1].id;
  }

 private:
  struct C { float p; int32_t id; };
  Sampling        s_;
  std::mt19937_64 rng_;
  std::vector<C>  c_;
};

// `lg` holds the logits after the last evaluated token, on entry and on return. `seen` must already contain the
// evaluated tokens. `pick(logits, vocab)` chooses a token. `emit(token)` is called in order; when it returns true, generation
// ends and that token is not evaluated.
template <class Pick, class Emit>
GenerateStats generate(Engine& e, std::vector<float>& lg, PromptLookup& seen, uint32_t n, uint32_t max_draft, Pick&& pick, Emit&& emit) {
  const size_t V = e.config().vocab;
  max_draft = std::min(max_draft, e.max_draft());
  std::vector<float> rows((size_t(max_draft) + 1) * V);
  GenerateStats st;
  int32_t pending = -1;  // already picked when a draft turned out wrong: picking twice would draw two random numbers
  while (st.tokens < n && e.position() < e.ctx()) {
    std::vector<int32_t> step{pending >= 0 ? pending : static_cast<int32_t>(pick(lg.data(), V))};
    pending = -1;
    ++st.tokens;
    if (emit(step[0])) break;
    seen.push(step[0]);
    const std::vector<int32_t> d = seen.draft(std::min<size_t>({max_draft, n - st.tokens, size_t(e.ctx() - e.position() - 1)}));
    step.insert(step.end(), d.begin(), d.end());
    e.eval(step.data(), step.size(), rows.data(), true);
    ++st.steps;
    st.drafted += d.size();
    size_t ok = 0;
    bool   done = false;
    while (ok < d.size()) {
      const int32_t t = static_cast<int32_t>(pick(&rows[ok * V], V));
      if (t != d[ok]) { pending = t; break; }
      ++st.tokens;
      ++st.accepted;
      if ((done = emit(t))) break;
      seen.push(t);
      ++ok;
    }
    e.rewind(static_cast<uint32_t>(d.size() - ok));
    lg.assign(rows.begin() + ok * V, rows.begin() + (ok + 1) * V);
    if (done) break;
  }
  return st;
}

}  // namespace sub4
