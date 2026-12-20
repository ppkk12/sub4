#!/usr/bin/env python3
"""`sub4 run --download-only` against a local stand-in for the Hugging Face hub: broken connections, a killed
process, a damaged file, no network, and a repository that does not exist.

  python engine/tests/check_hub.py SUB4.exe WORKDIR
"""
import hashlib
import http.server
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time

exe, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
MODEL = random.Random(1).randbytes(41 * 2**20 + 8192)
FILES = {"model.sub4": MODEL, "tokenizer.json": b'{"a": 1}\n'}
COMMIT = "0123456789abcdef" * 2 + "01234567"
mode = {"cut": 0, "slow": 0.0, "damage": False}
ranges: list[int] = []


class Hub(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def name(self):
        m = re.fullmatch(r"/me/model/resolve/(main|%s)/(.+)" % COMMIT, self.path)
        return m[2] if m and m[2] in FILES else None

    def do_HEAD(self):
        n = self.name()
        self.send_response(302 if n else 404)
        if n:
            self.send_header("Location", "/cdn/" + n)
            self.send_header("X-Repo-Commit", COMMIT)
            self.send_header("X-Linked-Size", str(len(FILES[n])))
            self.send_header("X-Linked-ETag", '"' + hashlib.sha256(FILES[n]).hexdigest() + '"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if n := self.name():  # like the hub: redirect to the storage, which gets the same Range header
            self.send_response(302)
            self.send_header("Location", "/cdn/" + n)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        n = self.path.removeprefix("/cdn/")
        d = FILES[n]
        at = int(re.match(r"bytes=(\d+)-", self.headers.get("Range", "bytes=0-"))[1])
        ranges.append(at)
        self.send_response(206 if at else 200)
        if at:
            self.send_header("Content-Range", f"bytes {at}-{len(d) - 1}/{len(d)}")
        self.send_header("Content-Length", str(len(d) - at))
        self.end_headers()
        end = len(d)
        if mode["cut"] and n == "model.sub4":
            mode["cut"] -= 1
            end = min(end, at + 9 * 2**20 + 123)
        try:
            for p in range(at, end, 2**20):
                b = bytearray(d[p:min(end, p + 2**20)])
                if mode["damage"] and p == at:
                    b[5] ^= 1
                self.wfile.write(b)
                time.sleep(mode["slow"])
        except OSError:
            pass
        self.close_connection = True


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
threading.Thread(target=srv.serve_forever, daemon=True).start()
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
failed = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        failed.append(name)


def cmd(d, repo="me/model"):
    return [exe, "run", repo, "--dir", os.path.join(work, d), "--download-only"]


def run(d, repo="me/model", hub=f"http://127.0.0.1:{srv.server_port}"):
    ranges.clear()
    r = subprocess.run(cmd(d, repo), env=os.environ | {"HF_ENDPOINT": hub}, capture_output=True, text=True, encoding="utf-8", timeout=120)
    return r.returncode, r.stdout + r.stderr


def intact(d):
    return all(open(os.path.join(work, d, n), "rb").read() == b for n, b in FILES.items())


c, t = run("plain")
check("plain download", c == 0 and intact("plain"), t)
check("nothing left over", sorted(os.listdir(os.path.join(work, "plain"))) == ["model.sub4", "model.sub4.sha256", "tokenizer.json", "tokenizer.json.sha256"], os.listdir(os.path.join(work, "plain")))
c, t = run("plain")
check("second run downloads nothing", c == 0 and not ranges, t)
c, t = run("plain", hub="http://127.0.0.1:9")
check("works without a network once downloaded", c == 0, t)
c, t = run("none", hub="http://127.0.0.1:9")
check("no network is reported", c == 1 and "error" in t, t)

mode["cut"] = 3
c, t = run("cut")
check("broken connections are resumed", c == 0 and intact("cut") and [r for r in ranges if r] == [8 * 2**20, 16 * 2**20, 24 * 2**20], (ranges, t))

mode["slow"] = 0.05
p = subprocess.Popen(cmd("kill"), env=os.environ | {"HF_ENDPOINT": f"http://127.0.0.1:{srv.server_port}"}, stdout=subprocess.DEVNULL)
time.sleep(1.5)
p.kill()
p.wait()
mode["slow"] = 0.0
part = os.path.join(work, "kill", "model.sub4.part")
check("a killed download leaves a partial file only", os.path.exists(part) and not os.path.exists(os.path.join(work, "kill", "model.sub4")))
note = part + ".json"
j = json.load(open(note))
j["done"] = 8 * 2**20  # the kill came before the first mark (every 256 MiB): record what is certainly there
json.dump(j, open(note, "w"))
c, t = run("kill")
check("a later run continues it", c == 0 and intact("kill") and 8 * 2**20 in ranges, (ranges, t))

mode["damage"] = True
c, t = run("damage")
check("a damaged file is refused", c == 1 and "SHA-256" in t and not [x for x in os.listdir(os.path.join(work, "damage")) if x.endswith(("sub4", "part"))], t)
mode["damage"] = False
c, t = run("missing", repo="me/other")
check("unknown repository", c == 1 and "404" in t, t)
check("bad repository name", run("bad", repo="../x/y")[0] == 2)

squeezed = os.path.join(work, "compressed")
os.makedirs(squeezed)
if subprocess.run(["compact", "/c", squeezed], capture_output=True).returncode == 0:
    c, t = run("compressed")
    check("no NTFS compression on the model", c == 0 and intact("compressed") and not os.stat(os.path.join(squeezed, "model.sub4")).st_file_attributes & 0x800, t)
shutil.rmtree(work, ignore_errors=True)
print("FAIL: " + str(failed) if failed else "PASS")
sys.exit(bool(failed))
