#!/usr/bin/env python3
"""Sub4 against llama.cpp on the same PC: speed, peak memory and perplexity with the same prompts and texts.

  # speed and memory: each engine runs as an OpenAI-compatible server and answers the same chat prompts, greedy
  python bench/compare_llamacpp.py speed --engine sub4  --exe engine/build/sub4.exe --model models/model.sub4 --out r/sub4.json
  python bench/compare_llamacpp.py speed --engine llama --exe llama/llama-server.exe --model gguf/X-00001-of-00002.gguf --out r/llama.json
  # perplexity on the 12 held-out texts, scored on the second half of each like llama-perplexity does
  python bench/compare_llamacpp.py ppl --exe llama/llama-perplexity.exe --model gguf/X-00001-of-00002.gguf --ids held.json \
      --tokenizer models/tokenizer.json --sub4-bins DIR --ref-bins DIR --out r/ppl.json
  python bench/compare_llamacpp.py report r/*.json

Memory is sampled every 0.25 s for the server process (working set, private commit) and for the whole system
(available physical memory), and the GPU memory of the process from the "GPU Process Memory" counters (dedicated and
shared: on an integrated GPU everything is shared). Extra engine flags go after "--". Run nothing else meanwhile, and
alternate the engines: the free memory at the start decides a lot (it is recorded).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

PROMPTS = [  # answers that run long, in the three kinds of text the model was measured on
    "Explain how a hash map works, including collisions and resizing.",
    "Write a Python class for an LRU cache with get and put, and explain the complexity.",
    "光合成の仕組みを、葉緑体の働きも含めて詳しく説明してください。",
    "日本の四季の特徴と、それぞれの季節の行事を説明してください。",
    "Describe the causes of the French Revolution.",
    "Write a C function that reverses a singly linked list, with comments.",
]
# llama.cpp flags for a small GPU: all expert tensors and the n-gram table stay in RAM / on disk.
LLAMA_DEFAULT = ["-ngl", "99", "--n-cpu-moe", "99", "-c", "4096", "--load-mode", "mmap", "--lazy-mode", "on",
                 "-ot", "per_layer_token_embd=CPU"]


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class Sampler(threading.Thread):
    """Peaks of one process and the minimum of the system's available memory, plus GPU memory via typeperf."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        import psutil
        self.pid, self.p, self.psutil, self.stop = pid, psutil.Process(pid), psutil, threading.Event()
        self.peak = dict(working_set_mib=0.0, private_mib=0.0, min_available_mib=1e18)
        self.csv, self.tp = os.path.join(tempfile.mkdtemp(), "gpu.csv"), None

    def start_gpu(self):
        """typeperf resolves counter instances when it starts: call this once the process holds its GPU memory
        (allocations stay, so the peak is still seen)."""
        counters = [r"\GPU Process Memory(*)\Dedicated Usage", r"\GPU Process Memory(*)\Shared Usage"]
        self.tp = subprocess.Popen(["typeperf", *counters, "-si", "1", "-f", "CSV", "-o", self.csv, "-y"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def run(self):
        while not self.stop.wait(0.25):
            try:
                m = self.p.memory_info()
                self.peak["working_set_mib"] = max(self.peak["working_set_mib"], m.rss / 2**20)
                self.peak["private_mib"] = max(self.peak["private_mib"], getattr(m, "private", m.vms) / 2**20)
            except self.psutil.Error:
                return
            self.peak["min_available_mib"] = min(self.peak["min_available_mib"], self.psutil.virtual_memory().available / 2**20)

    def finish(self):
        self.stop.set()
        if self.tp:
            self.tp.terminate()
            self.tp.wait()
        ded = sh = 0.0
        try:
            with open(self.csv, newline="") as f:
                rows = list(csv.reader(f))
            head = rows[0]
            for r in rows[1:]:
                vals = [(h, float(v)) for h, v in zip(head[1:], r[1:]) if f"pid_{self.pid}_" in h and v.strip()]
                ded = max([ded] + [v / 2**20 for h, v in vals if "Dedicated" in h])
                sh = max([sh] + [v / 2**20 for h, v in vals if "Shared" in h])
        except (OSError, IndexError, ValueError):
            pass
        return dict(self.peak, gpu_dedicated_mib=round(ded), gpu_shared_mib=round(sh))


def speed(a, extra):
    import psutil
    port = a.port
    if a.engine == "sub4":
        cmd = [a.exe, "serve", a.model, "--port", str(port), "--no-think", *extra]
    else:
        cmd = [a.exe, "-m", a.model, "--port", str(port), "--host", "127.0.0.1", *(extra or LLAMA_DEFAULT)]
    avail0 = psutil.virtual_memory().available / 2**20
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    log = []
    threading.Thread(target=lambda: [log.append(line) for line in proc.stdout], daemon=True).start()
    sampler = Sampler(proc.pid)
    sampler.start()
    base = f"http://127.0.0.1:{port}"
    while True:
        if proc.poll() is not None:
            sys.exit("server exited:\n" + "".join(log[-30:]))
        try:
            get(base + ("/status" if a.engine == "sub4" else "/health"))
            break
        except OSError:
            time.sleep(0.5)
    load_s = time.time() - t0
    sampler.start_gpu()
    runs = []
    for i, p in enumerate(PROMPTS[:a.prompts]):
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": a.n, "temperature": 0, "seed": 1}
        if a.engine == "llama":
            body |= {"top_k": 1, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        t1 = time.time()
        r = post(base + "/v1/chat/completions", body)
        wall = time.time() - t1
        n = r["usage"]["completion_tokens"]
        if a.engine == "sub4":
            s = get(base + "/status")
            tps, ptps = s["tok_s"], s["prompt_tok_s"]
        else:
            tm = r.get("timings", {})
            tps, ptps = tm.get("predicted_per_second"), tm.get("prompt_per_second")
        text = r["choices"][0]["message"].get("content") or ""
        runs.append(dict(prompt=i, tokens=n, tok_s=round(tps, 2), prompt_tok_s=round(ptps or 0, 1), wall_s=round(wall, 1), head=text[:120]))
        print(f"{a.engine} prompt {i}: {n} tokens, {tps:.2f} tok/s, prompt {ptps or 0:.1f} tok/s", flush=True)
    mem = sampler.finish()
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    toks = sorted(r["tok_s"] for r in runs)
    res = dict(kind="speed", engine=a.engine, model=os.path.basename(a.model), model_bytes=sum(
        os.path.getsize(f) for f in split_files(a.model)), cmd=cmd[1:], available_at_start_mib=round(avail0), load_s=round(load_s, 1),
        median_tok_s=toks[len(toks) // 2], runs=runs, memory={k: round(v) for k, v in mem.items()})
    save(a.out, res)


def split_files(path):
    """A GGUF split as X-00001-of-0000N.gguf counts with its other parts."""
    m = re.match(r"(.*-)(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    return [f"{m.group(1)}{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def bins_nll(folder, name):
    import numpy as np
    t = np.dtype([("n", "<f4"), ("i", "<i4", 64), ("l", "<f4", 64)])
    return np.fromfile(os.path.join(folder, name), t)["n"]


def ppl(a, extra):
    import numpy as np
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    ids = json.load(open(a.ids, encoding="utf-8"))
    docs = [(f"{g}{i}", d) for g, ds in ids.items() for i, d in enumerate(ds)]
    n = len(docs[0][1])
    if any(len(d) != n for _, d in docs):
        sys.exit("all documents must have the same number of tokens")
    # llama-perplexity cuts its input into chunks of n tokens and scores each on its own. Joining the documents makes every
    # chunk one document (and loads the model once), as long as the joined text still splits at the same places.
    text = "".join(tok.decode(d) for _, d in docs)
    if tok.encode(text, add_special_tokens=False).ids != [x for _, d in docs for x in d]:
        sys.exit("the joined documents do not tokenize back to the same ids")
    # -ub 1: with b13435 and this model, tokens of one micro-batch influence the predictions before them (changing only
    # tokens 300.. changed the output from 256 on at -ub 64), which makes the perplexity look better than the original's.
    f = os.path.join(tempfile.mkdtemp(), "docs.txt")
    open(f, "w", encoding="utf-8", newline="\n").write(text)  # no CRLF: it would change the tokens
    o = subprocess.run([a.exe, "-m", a.model, "-f", f, "-c", str(n), "-b", str(n), *(extra or ["--device", "none", "--lazy-mode", "on"]), "-ub", "1"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = o.stdout + o.stderr
    run = [float(x) for _, x in sorted((int(k), v) for k, v in re.findall(r"\[(\d+)\]([\d.]+),", log))]  # running PPL
    if len(run) != len(docs):
        sys.exit(f"expected {len(docs)} chunks, got {len(run)}:\n" + log[-2000:])
    rows, per, total = [], {}, 0.0
    # llama-perplexity scores the predictions of tokens n/2 + 1 .. n - 1; in a .bin row k predicts token k + 1
    lo, hi = n // 2, n - 1
    for k, (name, _) in enumerate(docs):
        cum = (k + 1) * float(np.log(run[k]))
        r = dict(doc=name, llama_nll=cum - total)
        total = cum
        for key, folder, pref in (("sub4_nll", a.sub4_bins, a.sub4_prefix), ("bf16_nll", a.ref_bins, "ref")):
            if folder:
                r[key] = float(bins_nll(folder, f"{pref}_{name}.bin")[lo:hi].mean())
        rows.append(r)
        print(json.dumps(r), flush=True)
    for k in ("llama_nll", "sub4_nll", "bf16_nll"):
        if all(k in r for r in rows):
            per[k] = float(np.mean([r[k] for r in rows]))
    if "bf16_nll" in per:
        for k in ("llama", "sub4"):
            if f"{k}_nll" in per:
                per[f"{k}_ppl_vs_bf16_pct"] = round(100 * (np.exp(per[f"{k}_nll"] - per["bf16_nll"]) - 1), 2)
    save(a.out, dict(kind="ppl", model=os.path.basename(a.model), docs=rows, summary=per))


def save(path, res):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", path)


def report(files):
    import glob
    rows = [json.load(open(f, encoding="utf-8")) for p in files for f in sorted(glob.glob(p)) or [p]]
    print("| engine | model | GiB on disk | free at start | median tok/s | runs | peak working set | peak private | GPU shared / dedicated | min available |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["kind"] != "speed":
            continue
        m = r["memory"]
        print(f"| {r['engine']} | {r['model']} | {r['model_bytes'] / 2**30:.1f} | {r['available_at_start_mib']} MiB | {statistics.median(x['tok_s'] for x in r['runs']):.2f} | "
              f"{', '.join(str(x['tok_s']) for x in r['runs'])} | {m['working_set_mib']} MiB | {m['private_mib']} MiB | "
              f"{m['gpu_shared_mib']} / {m['gpu_dedicated_mib']} MiB | {m['min_available_mib']} MiB |")
    for r in rows:
        if r["kind"] == "ppl":
            print(r["model"], json.dumps(r["summary"]))


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("speed")
    s.add_argument("--engine", choices=("sub4", "llama"), required=True)
    s.add_argument("--exe", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--port", type=int, default=8097)
    s.add_argument("-n", type=int, default=128)
    s.add_argument("--prompts", type=int, default=len(PROMPTS))
    p = sp.add_parser("ppl")
    p.add_argument("--exe", required=True, help="llama-perplexity.exe")
    p.add_argument("--model", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--sub4-bins", default="", help="folder with <prefix>_<doc>.bin from sub4 score --save")
    p.add_argument("--sub4-prefix", default="sub4")
    p.add_argument("--ref-bins", default="", help="folder with ref_<doc>.bin of BF16 (compare_quality.py --engine-ids)")
    p.add_argument("--out", required=True)
    r = sp.add_parser("report")
    r.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    {"speed": lambda: speed(a, extra), "ppl": lambda: ppl(a, extra), "report": lambda: report(a.files)}[a.cmd]()


if __name__ == "__main__":
    main()
