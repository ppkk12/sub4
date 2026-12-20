#include "text/tool_calls.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace sub4 {
namespace {
const std::string kOpen = "<tool_call>", kClose = "</tool_call>";

std::string new_id() {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char* const abc = "0123456789abcdefghijklmnopqrstuvwxyz";
  std::string s = "call_";
  for (int i = 0; i < 24; ++i) s += abc[rng() % 36];
  return s;
}

// The JSON type a schema asks for, "" if it does not say.
std::string schema_type(const Json& s) {
  const Json& t = s["type"];
  if (t.type == Json::Str) return t.str;
  for (const Json& x : t.arr) if (x.str != "null") return x.str;
  if (!t.arr.empty()) return "null";
  for (const char* k : {"anyOf", "oneOf"})
    for (const Json& x : s[k].arr)
      if (const std::string r = schema_type(x); !r.empty() && r != "null") return r;
  if (!s["properties"].is_null()) return "object";
  if (!s["items"].is_null()) return "array";
  bool text = !s["enum"].arr.empty();
  for (const Json& x : s["enum"].arr) text = text && (x.type == Json::Str || x.is_null());
  return text ? "string" : "";
}

// A parameter arrives as bare text: JSON unless the schema wants a string. Text that does not fit stays a string.
std::string decode(const std::string& raw, const Json& schema) {
  const std::string kind = schema_type(schema), text = Json::quote(raw);
  Json v;
  if (kind == "string" || !Json::parse(raw, v, nullptr, true)) return text;
  const bool num = v.type == Json::Num, whole = num && v.num == std::floor(v.num) && std::fabs(v.num) < 9e15;
  if (kind == "integer") return !whole ? text : v.str.find_first_of(".eE") == std::string::npos ? v.dump() : std::to_string(static_cast<long long>(v.num));
  if ((kind == "number" && !num) || (kind == "boolean" && v.type != Json::Bool) || (kind == "object" && v.type != Json::Obj) ||
      (kind == "array" && v.type != Json::Arr) || (kind == "null" && !v.is_null()))
    return text;
  return v.dump();
}
std::string canonical(const std::string& args) {
  Json j;
  return Json::parse(args, j, nullptr, true) ? j.dump() : args;
}
}  // namespace

bool ToolCall::operator==(const ToolCall& o) const { return name == o.name && canonical(arguments) == canonical(o.arguments); }

bool ToolParser::parse(const std::string& text, ToolCall& out) const {
  std::string s;
  for (size_t i = 0; i < text.size(); ++i) if (text[i] != '\r' || i + 1 == text.size() || text[i + 1] != '\n') s += text[i];
  const std::string fn = "\n<function=", par = "<parameter=", end = "\n</parameter>";
  if (s.rfind(fn, 0) != 0) return false;
  const size_t nl = s.find(">\n", fn.size()), stop = s.rfind("</function>\n");
  if (nl == std::string::npos || stop == std::string::npos || stop < nl) return false;
  out.name = s.substr(fn.size(), nl - fn.size());
  if (out.name.empty()) return false;
  const Json* props = nullptr;
  for (const Json& t : tools_)
    if (t["function"].string("name", "") == out.name) props = &t["function"]["parameters"]["properties"];
  std::vector<std::pair<std::string, std::string>> args;
  for (size_t at = nl + 2; (at = s.find(par, at)) != std::string::npos && at < stop;) {
    if (s[at - 1] != '\n') { at += par.size(); continue; }
    const size_t k = at + par.size(), v = s.find(">\n", k);
    if (v == std::string::npos) return false;
    const size_t e = s.find(end, v + 1);  // an empty value shares its newline with the tag: ">\n\n</parameter>"
    if (e == std::string::npos || e > stop) return false;
    const std::string key = s.substr(k, v - k), val = decode(e > v + 1 ? s.substr(v + 2, e - v - 2) : "", props ? (*props)[key] : Json{});
    bool seen = false;
    for (auto& a : args) if (a.first == key) { a.second = val; seen = true; }
    if (!seen) args.push_back({key, val});
    at = e + end.size();
  }
  out.arguments = "{";
  for (const auto& [k, v] : args) out.arguments += (out.arguments.size() > 1 ? ", " : "") + Json::quote(k) + ": " + v;
  out.arguments += "}";
  return true;
}

std::string ToolParser::push(const std::string& s) {
  buf_ += s;
  std::string show;
  for (;;) {
    if (in_call_) {
      const size_t e = buf_.find(kClose);
      if (e == std::string::npos) return show;
      ToolCall c;
      if (parse(buf_.substr(kOpen.size(), e - kOpen.size()), c)) { c.id = new_id(); calls.push_back(std::move(c)); }
      else show += buf_.substr(0, e + kClose.size());  // not a call after all: let the reader see it
      buf_.erase(0, e + kClose.size());
      in_call_ = false;
    }
    const size_t o = buf_.find(kOpen);
    if (o != std::string::npos) {
      show += buf_.substr(0, o);
      buf_.erase(0, o);
      in_call_ = true;
      continue;
    }
    size_t keep = std::min(buf_.size(), kOpen.size() - 1);
    while (keep && buf_.compare(buf_.size() - keep, keep, kOpen, 0, keep) != 0) --keep;
    show += buf_.substr(0, buf_.size() - keep);
    buf_.erase(0, buf_.size() - keep);
    return show;
  }
}

std::string ToolParser::finish() {
  in_call_ = false;
  return std::exchange(buf_, {});
}

std::string tool_call_body(const ToolCall& c) {
  Json a;
  if (c.arguments.find_first_not_of(" \t\r\n") != std::string::npos && (!Json::parse(c.arguments, a, nullptr, true) || a.type != Json::Obj))
    throw std::invalid_argument("tool call arguments must be a JSON object");
  std::string s = "<function=" + c.name + ">\n";
  for (const std::string& k : a.keys) {
    const Json& v = a[k];
    s += "<parameter=" + k + ">\n" + (v.type == Json::Str ? v.str : v.dump()) + "\n</parameter>\n";
  }
  return s + "</function>\n";
}

}  // namespace sub4
