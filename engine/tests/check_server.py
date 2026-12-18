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
