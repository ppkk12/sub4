#include "util/json.h"

#include <cctype>
#include <cstdint>
#include <cstdlib>

namespace sub4 {
namespace {
struct P {
  const char* p;
  const char* e;
  std::string err;
  int         depth = 0;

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
        if (!value(o.obj[k])) { ok = false; break; }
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
      o.num = std::strtod(std::string(p, q).c_str(), nullptr);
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
bool Json::parse(const std::string& text, Json& out, std::string* err) {
  P s{text.data(), text.data() + text.size(), {}};
  out = Json{};
  if (s.value(out)) return true;
  if (err) *err = s.err;
  return false;
}
}  // namespace sub4
