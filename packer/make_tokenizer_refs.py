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


def tool_chats(hf) -> list[dict]:
    """Chats with tools. The template defines the text; the ids follow the model's encoding_qwen4.py, which tokenizes
    the pieces below one by one (a flat string would merge characters across their borders)."""
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "天気を返す \"now\"", "parameters": {
                  "type": "object", "properties": {"city": {"type": "string", "description": "a\nb\t\u0001é/"}, "days": {"type": "integer", "default": 3},
                                                   "scale": {"type": "number", "minimum": 0.5, "maximum": 1e20, "default": 1.0, "step": 1e-7}}, "required": ["city"]}}},
             {"function": {"name": "bash", "strict": False, "parameters": {"type": "object", "properties": {}, "x": [], "y": None}}, "type": "function"}]
    args = {"city": "東京 <b>", "days": 2, "list": [1, "二", {"k": 1.50}], "text": "line 1\n\nline 3\n", "on": True, "none": None}
    chat = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Let me look. ", "reasoning_content": "use the tool",
             "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": args}},
                            {"id": "b", "type": "function", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "b", "content": "second."}, {"role": "tool", "tool_call_id": "a", "content": "{\"t\": 21}"},
            {"role": "user", "content": "Thanks"}]
    dump = lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)  # noqa: E731
    call = lambda c: ["<tool_call>", "\n", "<function=" + c["name"] + ">\n" + "".join(  # noqa: E731
        f"<parameter={k}>\n{dump(v)}\n</parameter>\n" for k, v in c["arguments"].items()) + "</function>\n", "</tool_call>"]
    out = []
    for think, effort in ((True, "high"), (False, "off")):
        p = ["<|im_start|>", f"system\nReasoning effort is set to {effort}.", "\n\n",
             "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
             "<tools></tools> XML tags:\n<tools>\n"]
        for t in tools:
            p += [json.dumps(t, ensure_ascii=False), "\n"]
        p += ["</tools>\n\nIf you choose to call a function, use exactly this format:\n", "<tool_call>", "\n",
              "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", "</tool_call>", "<|im_end|>", "\n",
              "<|im_start|>", "system\n", "Be brief.", "<|im_end|>", "\n", "<|im_start|>", "user\n", "Weather?", "<|im_end|>", "\n",
              "<|im_start|>", "assistant\n", "<think>", "use the tool", "</think>", "Let me look."]
        for c in chat[2]["tool_calls"]:
            p += call(c["function"])
        p += ["<|im_end|>", "\n"]
        for text in ("{\"t\": 21}", "second."):  # in the order of the calls
            p += ["<|im_start|>", "tool\n", text, "\n", "<|im_end|>", "\n"]
        p += ["<|im_start|>", "user\n", "Thanks", "<|im_end|>", "\n", "<|im_start|>", "assistant\n", "<think>"] + ([] if think else ["</think>"])
        flat = hf.apply_chat_template(chat, tools=tools, add_generation_prompt=True, enable_thinking=think, tokenize=False)
        assert "".join(p) == flat, "the pieces do not add up to the template's text"
        sent = json.loads(json.dumps(chat))
        for c in sent[2]["tool_calls"]:
            c["function"]["arguments"] = json.dumps(c["function"]["arguments"])
        out.append({"messages": sent, "tools": tools, "thinking": think, "ids": [i for s in p for i in hf.encode(s, add_special_tokens=False)]})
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
    out += tool_chats(hf)
    json.dump(out, open(dst + ".chat.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(cases)} texts, {len(out)} chats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
