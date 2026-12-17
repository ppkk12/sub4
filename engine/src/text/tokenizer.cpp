#include "text/tokenizer.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <queue>

#include "text/unicode_tables.h"
#include "util/json.h"

namespace sub4 {
namespace {
// The one pre-tokenizer pattern that words() implements by hand.
const char* const kPattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const std::string kNone;

template <size_t N>
bool in(const unicode::Range (&r)[N], uint32_t c) {
  const auto* it = std::upper_bound(std::begin(r), std::end(r), c, [](uint32_t v, const unicode::Range& x) { return v < x.first; });
  return it != std::begin(r) && c <= it[-1].last;
}
enum Class : uint8_t { Letter, Mark, Number, Space, Other };
Class classify(uint32_t c) {
  return in(unicode::kLetter, c) ? Letter : in(unicode::kMark, c) ? Mark : in(unicode::kNumber, c) ? Number : in(unicode::kSpace, c) ? Space : Other;
}

// Length of the valid UTF-8 character at p, 0 if it is invalid, -1 if the text ends inside it.
int utf8_len(const char* s, size_t n, uint32_t* cp = nullptr) {
  const auto* p = reinterpret_cast<const uint8_t*>(s);
  const int  len = p[0] < 0x80 ? 1 : p[0] >= 0xC2 && p[0] < 0xE0 ? 2 : (p[0] & 0xF0) == 0xE0 ? 3 : p[0] >= 0xF0 && p[0] < 0xF5 ? 4 : 0;
  uint32_t   c = len == 1 ? p[0] : len == 2 ? p[0] & 31 : len == 3 ? p[0] & 15 : p[0] & 7;
  for (int i = 1; i < len; ++i) {
    if (size_t(i) >= n) return -1;
    if ((p[i] & 0xC0) != 0x80) return 0;
    if (i == 1 && ((p[0] == 0xE0 && p[1] < 0xA0) || (p[0] == 0xED && p[1] > 0x9F) || (p[0] == 0xF0 && p[1] < 0x90) || (p[0] == 0xF4 && p[1] > 0x8F))) return 0;
    c = c << 6 | (p[i] & 63);
  }
  if (cp) *cp = c;
  return len;
}

// GPT-2's printable stand-ins for bytes, reversed: code point -> byte.
std::unordered_map<uint32_t, char> byte_map() {
  std::unordered_map<uint32_t, char> m;
  uint32_t next = 256;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    m[printable ? uint32_t(b) : next++] = static_cast<char>(b);
  }
  return m;
}
uint64_t key(int32_t a, int32_t b) { return uint64_t(uint32_t(a)) << 32 | uint32_t(b); }
}  // namespace

bool Tokenizer::load(const std::wstring& path, std::string* err) {
  auto fail = [&](const std::string& m) { if (err) *err = "tokenizer.json: " + m; return false; };
  std::ifstream f(std::filesystem::path(path), std::ios::binary);
  if (!f) return fail("cannot open the file");
  Json j;
  std::string why;
  if (!Json::parse(std::string(std::istreambuf_iterator<char>(f), {}), j, &why)) return fail(why);
  const Json& m = j["model"];
  const Json& pre = j["pre_tokenizer"]["pretokenizers"];
  if (m.string("type", "") != "BPE" || !j["normalizer"].is_null() || pre.arr.size() != 2 || pre.arr[0]["pattern"].string("Regex", "") != kPattern ||
      pre.arr[1].string("type", "") != "ByteLevel" || pre.arr[1].number("add_prefix_space", 1) != 0)
    return fail("unsupported tokenizer type");
  whole_word_ = m.number("ignore_merges", 0) != 0;

  size_t n = 0;
  for (const auto& [s, id] : m["vocab"].obj) n = std::max(n, size_t(id.num) + 1);
  for (const Json& a : j["added_tokens"].arr) n = std::max(n, size_t(a.number("id", 0)) + 1);
  if (n > 10'000'000) return fail("bad token id");
  bytes_.assign(n, {});
  const auto map = byte_map();
  auto raw = [&](std::string_view s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
      uint32_t  c = 0;
      const int k = utf8_len(s.data() + i, s.size() - i, &c);
      const auto it = k > 0 ? map.find(c) : map.end();
      if (it == map.end()) return std::string();
      o += it->second;
      i += size_t(k);
    }
    return o;
  };
  for (const auto& [s, id] : m["vocab"].obj) bytes_[size_t(id.num)] = raw(s);
  vocab_.clear();
  vocab_.reserve(n);
  for (size_t i = 0; i < n; ++i) if (!bytes_[i].empty()) vocab_.emplace(bytes_[i], int32_t(i));
  for (int b = 0; b < 256; ++b) if (!vocab_.count(std::string(1, char(b)))) return fail("a byte has no token");
  merges_.clear();
  merges_.reserve(m["merges"].arr.size());
  uint32_t rank = 0;
  for (const Json& x : m["merges"].arr) {
    const size_t sp = x.str.find(' ');
    const std::string a = raw(x.type == Json::Arr && x.arr.size() == 2 ? x.arr[0].str : x.str.substr(0, sp));
    const std::string b = raw(x.type == Json::Arr && x.arr.size() == 2 ? x.arr[1].str : sp == std::string::npos ? "" : x.str.substr(sp + 1));
    const auto ia = vocab_.find(a), ib = vocab_.find(b), ic = vocab_.find(a + b);
    if (ia == vocab_.end() || ib == vocab_.end() || ic == vocab_.end()) return fail("a merge uses an unknown token");
    merges_.emplace(key(ia->second, ib->second), Merge{rank++, ic->second});
  }
  added_.clear();
  for (const Json& a : j["added_tokens"].arr) {
    const std::string s = a.string("content", "");
    if (s.empty()) continue;
    added_.push_back({s, int32_t(a.number("id", 0))});
    bytes_[size_t(added_.back().second)] = s;
  }
  return true;
}

int32_t Tokenizer::special(const std::string& name) const {
  for (const auto& [s, id] : added_) if (s == name) return id;
  return -1;
}
const std::string& Tokenizer::bytes(int32_t id) const { return id >= 0 && size_t(id) < bytes_.size() ? bytes_[size_t(id)] : kNone; }

void Tokenizer::encode(std::string_view text, std::vector<int32_t>& ids, bool special) const {
  // Text from a network client may be broken; every invalid byte becomes U+FFFD.
  std::string fixed;
  for (size_t i = 0; i < text.size();) {
    const int k = utf8_len(text.data() + i, text.size() - i);
    if (k > 0) { fixed.append(text.substr(i, size_t(k))); i += size_t(k); }
    else { fixed += "\xEF\xBF\xBD"; ++i; }
  }
  const std::string_view t = fixed;
  size_t from = 0;
  for (size_t i = 0; special && i < t.size();) {
    const std::pair<std::string, int32_t>* hit = nullptr;
    if (t[i] == '<')  // every added token starts with it; checked by the test against HF
      for (const auto& a : added_)
        if (t.compare(i, a.first.size(), a.first) == 0 && (!hit || a.first.size() > hit->first.size())) hit = &a;
    if (!hit) { ++i; continue; }
    words(t.substr(from, i - from), ids);
    ids.push_back(hit->second);
    from = i += hit->first.size();
  }
  words(t.substr(from), ids);
}

// Splits valid UTF-8 exactly as kPattern does, alternatives in order.
void Tokenizer::words(std::string_view s, std::vector<int32_t>& ids) const {
  struct Ch { uint32_t c; uint32_t at; Class k; };
  std::vector<Ch> v;
  for (size_t i = 0; i < s.size();) {
    uint32_t c = 0;
    const int k = utf8_len(s.data() + i, s.size() - i, &c);
    v.push_back({c, uint32_t(i), classify(c)});
    i += size_t(std::max(k, 1));
  }
  const size_t n = v.size();
  v.push_back({0, uint32_t(s.size()), Other});
  auto lm = [&](size_t i) { return i < n && (v[i].k == Letter || v[i].k == Mark); };
  auto nl = [&](size_t i) { return i < n && (v[i].c == '\r' || v[i].c == '\n'); };
  auto low = [&](size_t i) -> uint32_t {  // case folding within the letters of the contractions; U+017F folds to s
    if (i >= n) return 0;
    return v[i].c == 0x17F ? 's' : v[i].c >= 'A' && v[i].c <= 'Z' ? v[i].c + 32 : v[i].c;
  };
  for (size_t i = 0, e; i < n; i = e) {
    e = i;
    if (v[i].c == '\'') {
      const uint32_t a = low(i + 1), b = low(i + 2);
      if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
      if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
    }
    if (e == i) {
      const size_t from = v[i].k != Letter && v[i].k != Number && !nl(i) && lm(i + 1) ? i + 1 : i;
      for (e = from; lm(e);) ++e;
      if (e == from) e = i;
    }
    if (e == i && v[i].k == Number) e = i + 1;
    if (e == i) {
      const size_t from = v[i].c == ' ' && i + 1 < n && v[i + 1].k == Other ? i + 1 : i;
      for (e = from; e < n && v[e].k == Other;) ++e;
      if (e == from) e = i;
      else while (nl(e)) ++e;
    }
    if (e == i) {  // white space: through the last line break, else all but the space that belongs to the next word
      size_t end = i, last = i;
      for (; end < n && v[end].k == Space; ++end) if (nl(end)) last = end + 1;
      e = last > i ? last : end < n && end - i > 1 ? end - 1 : end;
    }
    bpe(s.substr(v[i].at, v[e].at - v[i].at), ids);
  }
}

void Tokenizer::bpe(std::string_view w, std::vector<int32_t>& ids) const {
  if (whole_word_)
    if (const auto it = vocab_.find(w); it != vocab_.end()) { ids.push_back(it->second); return; }
  struct Sym { int32_t id; int prev, next; };
  std::vector<Sym> s(w.size());
  for (size_t i = 0; i < w.size(); ++i) s[i] = {vocab_.find(w.substr(i, 1))->second, int(i) - 1, i + 1 < w.size() ? int(i) + 1 : -1};
  struct Cand { uint32_t rank; int at; int32_t a, b, id; };
  auto later = [](const Cand& x, const Cand& y) { return x.rank != y.rank ? x.rank > y.rank : x.at > y.at; };
  std::priority_queue<Cand, std::vector<Cand>, decltype(later)> q(later);
  auto offer = [&](int i) {
    if (i < 0 || s[i].next < 0) return;
    const int32_t a = s[i].id, b = s[s[i].next].id;
    if (const auto it = merges_.find(key(a, b)); it != merges_.end()) q.push({it->second.rank, i, a, b, it->second.id});
  };
  for (size_t i = 0; i < s.size(); ++i) offer(int(i));
  while (!q.empty()) {
    const Cand c = q.top();
    q.pop();
    Sym& l = s[c.at];
    if (l.id != c.a || l.next < 0 || s[l.next].id != c.b) continue;  // one side was merged meanwhile
    Sym& r = s[l.next];
    r.id = -1;
    l.id = c.id;
    l.next = r.next;
    if (l.next >= 0) s[l.next].prev = c.at;
    offer(l.prev);
    offer(c.at);
  }
  for (const Sym& x : s) if (x.id >= 0) ids.push_back(x.id);
}

std::string Utf8Stream::push(std::string_view b) {
  rest_.append(b);
  std::string o;
  size_t i = 0;
  while (i < rest_.size()) {
    const int k = utf8_len(rest_.data() + i, rest_.size() - i);
    if (k < 0) break;
    if (k == 0) { o += "\xEF\xBF\xBD"; ++i; }
    else { o.append(rest_, i, size_t(k)); i += size_t(k); }
  }
  rest_.erase(0, i);
  return o;
}
std::string Utf8Stream::finish() {
  const bool left = !rest_.empty();
  rest_.clear();
  return left ? "\xEF\xBF\xBD" : "";
}

}  // namespace sub4
