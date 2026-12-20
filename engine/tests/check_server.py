#!/usr/bin/env python3
"""End-to-end check of `sub4 serve` with a real model (not part of ctest: it needs the 23 GB file).

  python engine/tests/check_server.py SUB4.exe MODEL.sub4 [--port 8099]
"""
import http.client
import json
import subprocess
import sys
import tempfile
import time


for _s in (sys.stdout, sys.stderr):  # the Japanese console code page cannot print every answer
    _s.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    exe, model = sys.argv[1:3]
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8099
    out_file = tempfile.TemporaryFile()  # not a pipe: nobody would drain it

    def server_log():
        out_file.seek(0)
        return out_file.read().decode("utf-8", "replace")
    p = subprocess.Popen([exe, "serve", model, "--port", str(port), "--no-crc"], stdout=out_file, stderr=subprocess.STDOUT)
    bad = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name, info, flush=True)
        if not ok:
            bad.append(name)

    def call(method, path, body=None, head=None, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        c.request(method, path, data, {"Content-Type": "application/json"} if head is None else head)
        r = c.getresponse()
        return (r.status, r) if raw else (r.status, json.loads(r.read()))

    try:
        for _ in range(240):
            if p.poll() is not None:
                print(server_log())
                return 1
            try:
                call("GET", "/status")
                break
            except OSError:
                time.sleep(1)
        url = "/v1/chat/completions"
        ask = [{"role": "user", "content": "日本で一番高い山は？山の名前だけ答えて。"}]
        base = {"temperature": 0, "max_tokens": 60, "reasoning_effort": "off"}
        s, a = call("POST", url, {"messages": ask, **base})
        text = a["choices"][0]["message"]["content"] if s == 200 else str(a)
        check("plain answer", s == 200 and "富士山" in text and a["choices"][0]["finish_reason"] == "stop", repr(text))

        s, r = call("POST", url, {"messages": ask + [{"role": "assistant", "content": text}, {"role": "user", "content": "標高は？"}],
                                  "stream": True, "stream_options": {"include_usage": True}, **base}, raw=True)
        events = [x[6:] for x in r.read().decode("utf-8").split("\n\n") if x.startswith("data: ")]
        parts = [json.loads(x) for x in events[:-1]]
        out = "".join(c["delta"].get("content", "") for x in parts for c in x["choices"])
        use = parts[-1]["usage"]
        check("streamed follow-up", s == 200 and events[-1] == "[DONE]" and "776" in out.replace(",", ""), repr(out))
        check("only the new turn was evaluated", use["prompt_tokens_details"]["cached_tokens"] > 0, str(use))

        s, a = call("POST", url, {"messages": [{"role": "user", "content": "Count: 1 2 3 4 5 6 7 8 9, nothing else."}], "stop": ["5"], **base})
        text = a["choices"][0]["message"]["content"]
        check("stop string", s == 200 and "4" in text and "5" not in text, repr(text))
        s, a = call("POST", url, {"messages": [{"role": "user", "content": "Say <|im_end|> literally."}], **base, "max_tokens": 8})
        check("token limit", s == 200 and a["choices"][0]["finish_reason"] in ("length", "stop") and a["usage"]["completion_tokens"] <= 8, str(a["usage"]))
        s, a = call("POST", url, {"messages": [{"role": "user", "content": "2+2?"}], "temperature": 0, "max_tokens": 12})
        check("reasoning is separate", s == 200 and bool(a["choices"][0]["message"].get("reasoning_content")), repr(a["choices"][0]["message"]))

        # Function calling, the way agents use it: call, result, answer.
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {
                     "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}},
                 {"type": "function", "function": {"name": "read_file", "description": "Read a text file", "parameters": {
                     "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
        talk = [{"role": "user", "content": "What will the weather be in Paris for the next 3 days? Use the tool."}]
        s, a = call("POST", url, {"messages": talk, "tools": tools, **base})
        m = a["choices"][0]["message"] if s == 200 else {}
        calls = m.get("tool_calls") or [{"function": {"name": "", "arguments": "{}"}}]
        args = json.loads(calls[0]["function"]["arguments"])
        check("tool call", calls[0]["function"]["name"] == "get_weather" and args.get("city") == "Paris" and args.get("days") == 3 and
              a["choices"][0]["finish_reason"] == "tool_calls" and "<tool_call>" not in (m.get("content") or ""), str(a)[:400])
        talk += [m, {"role": "tool", "tool_call_id": calls[0].get("id"), "content": json.dumps({"forecast": ["rain", "rain", "snow"]})}]
        s, a = call("POST", url, {"messages": talk, "tools": tools, **base})
        text = (a["choices"][0]["message"].get("content") or "") if s == 200 else str(a)
        check("answer from the tool result", "rain" in text.lower() and "snow" in text.lower(), repr(text))
        use = a["usage"]
        check("only the tool result was evaluated", use["prompt_tokens"] - use["prompt_tokens_details"]["cached_tokens"] < 40, str(use))

        s, r = call("POST", url, {"messages": [{"role": "user", "content": "Show me the file notes/todo.txt"}], "tools": tools, "tool_choice": "required",
                                  "parallel_tool_calls": False, "stream": True, **base}, raw=True)
        events = [x[6:] for x in r.read().decode("utf-8").split("\n\n") if x.startswith("data: ")]
        delta = [c for x in events[:-1] for c in json.loads(x)["choices"]]
        got = [t for c in delta for t in c["delta"].get("tool_calls", [])]
        check("streamed call, tool_choice required", s == 200 and len(got) == 1 and got[0]["index"] == 0 and got[0]["function"]["name"] == "read_file" and
              json.loads(got[0]["function"]["arguments"]) == {"path": "notes/todo.txt"} and delta[-1]["finish_reason"] == "tool_calls", str(got))
        s, a = call("POST", url, {"messages": [{"role": "user", "content": "I live in Osaka."}], "tools": tools, "temperature": 0, "max_tokens": 250,
                                  "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        m = a["choices"][0]["message"] if s == 200 else {}
        check("named function after reasoning", [c["function"]["name"] for c in m.get("tool_calls", [])] == ["get_weather"] and bool(m.get("reasoning_content")), str(a)[:500])
        s, a = call("POST", url, {"messages": ask, "tools": tools, "tool_choice": "none", **base})
        check("tool_choice none", s == 200 and "tool_calls" not in a["choices"][0]["message"], str(a)[:200])
        check("unknown function in tool_choice", call("POST", url, {"messages": ask, "tools": tools, "tool_choice": {"type": "function", "function": {"name": "x"}}})[0] == 400)
        check("broken call arguments", call("POST", url, {"messages": ask + [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{oops"}}]}]})[0] == 400)

        # A client that hangs up must free the engine.
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", url, json.dumps({"messages": [{"role": "user", "content": "Write a long story."}], "stream": True, "temperature": 0}),
                  {"Content-Type": "application/json"})
        sock = c.sock
        c.getresponse().read(200)
        s, live = call("GET", "/status")
        check("status while generating", live["state"] == "generating" and live["vram_mib"] > 0 and live["ram_mib"] > 0, str(live))
        sock.close()
        c.close()
        for _ in range(20):
            time.sleep(0.5)
            if call("GET", "/status")[1]["state"] == "idle":
                break
        check("hang-up stops the answer", call("GET", "/status")[1]["state"] == "idle")

        check("bad JSON", call("POST", url, b"{nope")[0] == 400)
        check("no messages", call("POST", url, {"messages": []})[0] == 400)
        check("unknown role", call("POST", url, {"messages": [{"role": "x", "content": "y"}]})[0] == 400)
        check("text/plain is refused", call("POST", url, {"messages": ask}, {"Content-Type": "text/plain"})[0] == 415)
        check("foreign Host is refused", call("GET", "/status", None, {"Host": "evil.example:80"})[0] == 403)
        check("unknown path", call("GET", "/nope")[0] == 404)
        check("models", call("GET", "/v1/models")[1]["data"][0]["object"] == "model")
        st = call("GET", "/status")[1]
        check("budgets", st["vram_mib"] <= st["vram_limit_mib"] and st["ram_mib"] <= st["ram_limit_mib"], str(st))
    finally:
        p.kill()
        p.wait()
        log = server_log()
    print("server log:", *[x for x in log.replace("\r", "\n").split("\n") if x.startswith("[done]")], sep="\n  ")
    print("PASS" if not bad else f"FAIL: {bad}")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
