#!/usr/bin/env python3
"""Reference ids for the C++ tokenizer test: texts encoded by HF `tokenizers`, and chats by the model's own template.

  make_tokenizer_refs.py MODEL_DIR OUT     (MODEL_DIR holds tokenizer.json and chat_template.jinja; exit code 77 = skipped)

OUT, little endian: "S4TK", u32 count, then per case: u32 special, u32 text_bytes, text, u32 n_ids, i32 ids[n_ids].
Chats are written to OUT.chat.json as [{"messages", "thinking", "ids"}].
"""
import json
import os
import random
import struct
import sys


def texts() -> list[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    out = ["", " ", "  ", "\n", " \n", "a", "Hello, world!", "I'm you'RE it'S we'Ll x'D 'tis 'ſ", "1234567 ３．１４ ½ Ⅷ", "a  b   c\n\n\n  d \r\n e\t\tf ",
           "日本で一番高い山は富士山です。標高は3,776メートル。", "がぎぐげご が", "👩‍👩‍👧‍👦 🇯🇵 ❤️", "naïve café Ωμέγα привет שלום مرحبا नमस्ते ภาษาไทย 한국어",
           "def f(x):\n    return {'a': x**2, \"b\": [1,2,3]}  # ok\n", "<|im_start|>user\nhi<|im_end|>\n<think></think>", "<|im_sta", "<<think>>", "x" * 3000, "ああ" * 800, "　全角　空白 x"]
    for name in ("pack_sub4.py", "../CLAUDE.md", "../engine/src/model/engine.cpp"):
        out += open(os.path.join(here, name), encoding="utf-8").read()[:40000].split("\n\n")
    rng = random.Random(5)
    pools = ["abcXYZ 'sStTrRlLvVeEmMdD", " \t\r\n　  \u0085", "0123456789٣४", ".,!?-_()[]{}<>|/\\\"'#", "あいう漢字カナ゛゜", "゙́ัु‍️", "😀🇯👍🏽", "ſKİı"]
    for _ in range(4000):
        out.append("".join(rng.choice(rng.choice(pools)) for _ in range(rng.randint(1, 40))))
    for _ in range(1500):  # any code point at all
        out.append("".join(chr(c) for c in (rng.randrange(0x30000) for _ in range(24)) if not 0xD800 <= c <= 0xDFFF))
    return out


def main(model_dir: str, dst: str) -> int:
    try:
        import transformers
        from tokenizers import Tokenizer
    except ImportError as e:
        print(f"SKIP: {e}")
        return 77
    if not os.path.exists(os.path.join(model_dir, "tokenizer.json")):
        print(f"SKIP: no tokenizer.json in {model_dir}")
        return 77
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    cases = []
    for t in texts():
        cases.append((1, t, tok.encode(t, add_special_tokens=False).ids))
        if not any(a.content in t for a in tok.get_added_tokens_decoder().values()):
            cases.append((0, t, cases[-1][2]))
    with open(dst, "wb") as f:
        f.write(b"S4TK" + struct.pack("<I", len(cases)))
        for sp, t, ids in cases:
            b = t.encode("utf-8")
            f.write(struct.pack("<2I", sp, len(b)) + b + struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
    hf = transformers.PreTrainedTokenizerFast(tokenizer_file=os.path.join(model_dir, "tokenizer.json"))
    hf.chat_template = open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read()
    u, a, s = (lambda c: {"role": "user", "content": c}), (lambda c, **k: {"role": "assistant", "content": c, **k}), (lambda c: {"role": "system", "content": c})
    chats = [[u("こんにちは")], [s("You are terse."), u("Hi\n"), a("  Hello! \n"), u("1+1?")],
             [u("2+2?"), a("4", reasoning_content="\nEasy.\n"), u("Sure?"), a("Yes."), u("ok")], [{"role": "developer", "content": "x"}, u("")],
             [u([{"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}])]]
    out = [{"messages": c, "thinking": th, "ids": hf.apply_chat_template(c, add_generation_prompt=True, enable_thinking=th, tokenize=True, return_dict=True)["input_ids"]}
           for c in chats for th in (True, False)]
    json.dump(out, open(dst + ".chat.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(cases)} texts, {len(out)} chats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
