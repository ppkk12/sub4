#include "util/json.h"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace sub4 {
namespace {
struct P {
  const char* p;
  const char* e;
  std::string err;
  bool        whole = false;
  int         depth = 0;

  static bool valid_number(const std::string& s) {  // -?(0|[1-9]d*)(.d+)?([eE][+-]?d+)?
    size_t i = s[0] == '-';
    auto digits = [&] { const size_t a = i; while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i; return i > a; };
    const size_t a = i;
    if (!digits() || (s[a] == '0' && i > a + 1)) return false;
    if (i < s.size() && s[i] == '.') { ++i; if (!digits()) return false; }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) { if (++i < s.size() && (s[i] == '+' || s[i] == '-')) ++i; if (!digits()) return false; }
    return i == s.size();
  }

  bool fail(const char* m) { if (err.empty()) err = std::string("json: ") + m; return false; }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
  bool lit(const char* s) {
    const char* q = p;
    for (; *s; ++s, ++q)
      if (q >= e || *q != *s) return false;
    p = q;
    return true;
  }
  bool hex4(uint32_t& v) {
    if (e - p < 4) return fail("bad \\u");
    v = static_cast<uint32_t>(std::strtoul(std::string(p, p + 4).c_str(), nullptr, 16));
    p += 4;
    return true;
  }
  static void utf8(std::string& s, uint32_t c) {
    if (c < 0x80) s += char(c);
    else if (c < 0x800) { s += char(0xC0 | c >> 6); s += char(0x80 | (c & 63)); }
    else if (c < 0x10000) { s += char(0xE0 | c >> 12); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); }
    else { s += char(0xF0 | c >> 18); s += char(0x80 | (c >> 12 & 63)); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); }
  }
  bool string(std::string& s) {
    ++p;  // opening quote
    while (p < e && *p != '"') {
      if (*p != '\\') { s += *p++; continue; }
      if (++p >= e) break;
      const char c = *p++;
      switch (c) {
        case 'n': s += '\n'; break;
        case 't': s += '\t'; break;
        case 'r': s += '\r'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'u': {
          uint32_t v, lo;
          if (!hex4(v)) return false;
          if (v >= 0xD800 && v < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
            p += 2;
            if (!hex4(lo)) return false;
            v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(s, v);
          break;
        }
        default: s += c;
      }
    }
    if (p >= e) return fail("unterminated string");
    ++p;
    return true;
  }
  bool value(Json& o) {
    if (++depth > 64) return fail("too deep");
    ws();
    if (p >= e) return fail("unexpected end");
    bool ok = true;
    if (*p == '{') {
      o.type = Json::Obj;
      ++p; ws();
      if (p < e && *p == '}') ++p;
      else for (;;) {
        ws();
        if (p >= e || *p != '"') { ok = fail("expected key"); break; }
        std::string k;
        if (!string(k)) { ok = false; break; }
        ws();
        if (p >= e || *p++ != ':') { ok = fail("expected ':'"); break; }
        if (!o.obj.count(k)) o.keys.push_back(k);
        Json& slot = o.obj[k] = Json{};  // a repeated key: the last one wins
        if (!value(slot)) { ok = false; break; }
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == '}') { ++p; break; }
        ok = fail("expected ',' or '}'");
        break;
      }
    } else if (*p == '[') {
      o.type = Json::Arr;
      ++p; ws();
      if (p < e && *p == ']') ++p;
      else for (;;) {
        o.arr.emplace_back();
        if (!value(o.arr.back())) { ok = false; break; }
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == ']') { ++p; break; }
        ok = fail("expected ',' or ']'");
        break;
      }
    } else if (*p == '"') {
      o.type = Json::Str;
      ok = string(o.str);
    } else if (lit("true")) { o.type = Json::Bool; o.b = true;
    } else if (lit("false")) { o.type = Json::Bool;
    } else if (lit("null")) {
    } else {
      const char* q = p;
      while (q < e && (std::isdigit(static_cast<unsigned char>(*q)) || *q == '-' || *q == '+' || *q == '.' || *q == 'e' || *q == 'E')) ++q;
      if (q == p) return fail("unexpected character");
      o.type = Json::Num;
      o.str.assign(p, q);
      o.num = std::strtod(o.str.c_str(), nullptr);
      if (whole && !valid_number(o.str)) return fail("bad number");
      p = q;
    }
    --depth;
    return ok;
  }
};
const Json kNull;
}  // namespace

const Json& Json::operator[](const std::string& k) const {
  auto it = obj.find(k);
  return it == obj.end() ? kNull : it->second;
}
double Json::number(const std::string& k, double def) const {
  const Json& j = (*this)[k];
  return j.type == Num ? j.num : j.type == Bool ? double(j.b) : def;
}
std::string Json::string(const std::string& k, const std::string& def) const {
  const Json& j = (*this)[k];
  return j.type == Str ? j.str : def;
}
bool Json::parse(const std::string& text, Json& out, std::string* err, bool whole) {
  P s{text.data(), text.data() + text.size(), {}, whole};
  out = Json{};
  if (s.value(out)) {
    s.ws();
    if (!whole || s.p == s.e) return true;
    s.fail("text after the value");
  }
  if (err) *err = s.err;
  return false;
}
std::string Json::quote(const std::string& s) {
  std::string o = "\"";
  char b[8];
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') { o += '\\'; o += ch; }
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c == '\b') o += "\\b";
    else if (c == '\f') o += "\\f";
    else if (c < 0x20) { std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += ch;
  }
  return o + '"';
}
std::string Json::dump() const {
  std::string s;
  switch (type) {
    case Null: return "null";
    case Bool: return b ? "true" : "false";
    case Str: return quote(str);
    case Num: {
      if (str.find_first_of(".eE") == std::string::npos && !str.empty()) return str;
      char t[400];  // like Python's repr(float): shortest digits that read back the same, scientific outside 1e-4 ... 1e16
      const double a = std::fabs(num);
      const bool sci = a != 0 && (a < 1e-4 || a >= 1e16);
      const auto r = std::to_chars(t, t + sizeof t, num, sci ? std::chars_format::scientific : std::chars_format::fixed);
      s.assign(t, r.ptr);
      return sci || s.find('.') != std::string::npos ? s : s + ".0";
    }
    case Arr:
      for (const Json& x : arr) s += (s.empty() ? "" : ", ") + x.dump();
      return "[" + s + "]";
    default:
      for (const std::string& k : keys) s += (s.empty() ? "" : ", ") + quote(k) + ": " + obj.at(k).dump();
      return "{" + s + "}";
  }
}
}  // namespace sub4
