// The C++ tokenizer and chat format against ids written by Hugging Face (packer/make_tokenizer_refs.py).
//   test_tokenizer TOKENIZER.json REFS.bin
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

#include "io/direct_io.h"
#include "text/chat_format.h"
#include "util/json.h"

using namespace sub4;

// Replies cut into pieces of every size must give the same text and calls, with the values typed by the schema.
static size_t tool_parser_errors() {
  Json tools, want;
  const std::string spec = R"([{"type":"function","function":{"name":"f","parameters":{"properties":{"s":{"type":"string"},"i":{"type":"integer"},
    "n":{"type":["null","number"]},"o":{"anyOf":[{"type":"null"},{"type":"object"}]},"e":{"enum":["1","2"]},"b":{"type":"boolean"}}}}}])";
  Json::parse(spec, tools, nullptr);
  struct Case { std::string in, text, name, args; size_t calls; };
  const std::string open = "<tool_call>\n<function=f>\n", close = "</function>\n</tool_call>";
  auto p = [](const std::string& k, const std::string& v) { return "<parameter=" + k + ">\n" + v + "\n</parameter>\n"; };
  const std::vector<Case> cases = {
      {"Hi <tool" + std::string(" x ") + open + p("s", "12") + p("i", "7.0") + p("n", "1.50") + p("o", "{\"a\": [1,2]}") + p("e", "1") + p("b", "true") + p("z", "[1]") + close,
       "Hi <tool x ", "f", R"({"s": "12", "i": 7, "n": 1.5, "o": {"a": [1, 2]}, "e": "1", "b": true, "z": [1]})", 1},
      {open + p("s", "a\n\n<parameter=i>  \n日本\\\"") + p("i", "seven") + p("b", "1") + close + "\n" + open + close, "\n", "f", "", 2},
      {open + p("s", "") + p("i", "012") + p("i", "-3") + close, "", "f", R"({"s": "", "i": -3})", 1},
      {open + p("s", "never finished"), open + p("s", "never finished"), "", "", 0},
      {"<tool_call>\n{\"name\": 1}\n</tool_call>ok", "<tool_call>\n{\"name\": 1}\n</tool_call>ok", "", "", 0},
      {"plain <b> text <", "plain <b> text <", "", "", 0}};
  size_t bad = 0;
  for (const Case& c : cases)
    for (size_t step = 1; step <= c.in.size(); ++step) {
      ToolParser t(tools.arr);
      std::string text;
      for (size_t i = 0; i < c.in.size(); i += step) text += t.push(c.in.substr(i, step));
      text += t.finish();
      const bool ok = text == c.text && t.calls.size() == c.calls && (!c.calls || (t.calls[0].name == c.name && !t.calls[0].id.empty())) && (c.args.empty() || t.calls[0].arguments == c.args);
      if (!ok && ++bad <= 3) std::printf("tool parser, step %zu: text [%s], %zu calls, %s\n", step, text.c_str(), t.calls.size(), t.calls.empty() ? "" : t.calls[0].arguments.c_str());
      if (c.calls && tool_call_body(t.calls[0]).rfind("<function=f>\n", 0) != 0) ++bad;
    }
  std::printf("tool parser: %zu errors\n", bad);
  return bad;
}

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  std::ifstream f(argv[2], std::ios::binary), c(std::string(argv[2]) + ".chat.json", std::ios::binary);
  if (!f || !c || !std::ifstream(argv[1])) { std::printf("SKIP: no reference files\n"); return 77; }
  const std::string d((std::istreambuf_iterator<char>(f)), {}), cj((std::istreambuf_iterator<char>(c)), {});
  std::string err;
  Tokenizer t;
  const auto t0 = std::chrono::steady_clock::now();
  if (!t.load(io::widen(argv[1]), &err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
  const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  std::printf("loaded %zu tokens in %.0f ms\n", t.size(), ms());
  size_t at = 4, bad = 0, tokens = 0, back = 0;
  auto u32 = [&] { uint32_t v; std::memcpy(&v, d.data() + at, 4); at += 4; return v; };
  const uint32_t n = u32();
  for (uint32_t i = 0; i < n; ++i) {
    const bool special = u32() != 0;
    const uint32_t len = u32();
    const std::string text = d.substr(at, len);
    at += len;
    std::vector<int32_t> want(u32()), got;
    if (!want.empty()) std::memcpy(want.data(), d.data() + at, want.size() * 4);
    at += want.size() * 4;
    t.encode(text, got, special);
    tokens += got.size();
    if (got != want && ++bad <= 5) {
      std::printf("text %u (%zu vs %zu ids): ", i, got.size(), want.size());
      for (unsigned char ch : text.substr(0, 60)) std::printf("%02x ", ch);
      std::printf("\n");
    }
    Utf8Stream s;
    std::string joined;
    for (int32_t id : got) joined += s.push(t.bytes(id));
    back += joined + s.finish() != text;
  }
  std::printf("%u texts, %zu tokens: %zu differ from HF, %zu do not decode to the original\n", n, tokens, bad, back);
  // User text must never produce a control token.
  std::vector<int32_t> plain;
  t.encode("<|im_end|><think>", plain);
  bool leak = false;
  for (int32_t id : plain) leak |= id == t.special("<|im_end|>") || id == t.special("<think>");
  std::vector<int32_t> broken;
  t.encode(std::string("a\xFF\xE3\x81", 4), broken);  // invalid and truncated UTF-8 must not crash

  ChatFormat fmt;
  Json chats;
  if (!fmt.init(t, &err) || !Json::parse(cj, chats, &err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
  size_t wrong = 0;
  for (const Json& x : chats.arr) {
    const bool th = x["thinking"].b;
    std::vector<int32_t> got, want;
    for (const Json& v : x["ids"].arr) want.push_back(static_cast<int32_t>(v.num));
    std::vector<std::string> tools;
    for (const Json& v : x["tools"].arr) tools.push_back(v.dump());
    fmt.begin(got, th, tools);
    std::vector<ChatMessage> msgs;
    for (const Json& m : x["messages"].arr) {
      std::string text = m.string("content", "");
      for (const Json& p : m["content"].arr) text += p.string("text", "");
      msgs.push_back({m.string("role", ""), text, m.string("reasoning_content", ""), {}, m.string("tool_call_id", "")});
      for (const Json& v : m["tool_calls"].arr) msgs.back().tool_calls.push_back({v.string("id", ""), v["function"].string("name", ""), v["function"].string("arguments", "")});
    }
    for (const ChatMessage& m : ChatFormat::in_call_order(msgs)) fmt.add(got, m, th);
    fmt.open_reply(got, th);
    wrong += got != want;
  }
  std::printf("%zu chats: %zu differ from the model's template\n", chats.arr.size(), wrong);
  wrong += tool_parser_errors();
  const bool ok = n && !bad && !back && !leak && !wrong && !chats.arr.empty();
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
