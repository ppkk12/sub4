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
    fmt.begin(got, th);
    for (const Json& m : x["messages"].arr) {
      std::string text = m.string("content", "");
      for (const Json& p : m["content"].arr) text += p.string("text", "");
      fmt.add(got, {m.string("role", ""), text, m.string("reasoning_content", "")}, th);
    }
    fmt.open_reply(got, th);
    wrong += got != want;
  }
  std::printf("%zu chats: %zu differ from the model's template\n", chats.arr.size(), wrong);
  const bool ok = n && !bad && !back && !leak && !wrong && !chats.arr.empty();
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
