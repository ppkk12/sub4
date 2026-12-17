#!/usr/bin/env python3
"""Download a packed .sub4 from the Modal volume safely on a nearly full disk, verifying every chunk's CRC32.

  python packer/fetch_sub4.py OUT.sub4 [--name model-v3.sub4]

Files in a folder with the NTFS compression attribute take twice their size while incompressible data is written
(measured), and Direct I/O should not go through compression either, so such a folder is refused. This reserves exactly the final size first, writes front to back, stops (and removes the partial file) when less
than --min-free-gib is left, and checks size and CRCs against the pack's index while the data passes through.
"""
import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import zlib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--name", default="model-v3.sub4")
    ap.add_argument("--min-free-gib", type=float, default=2.0)
    a = ap.parse_args()
    import modal
    vol = modal.Volume.from_name("sub4-store")
    ix = json.loads(b"".join(vol.read_file(f"out/{a.name}.index.json")))
    total, out = ix["file_bytes"], os.path.abspath(a.out)
    folder = os.path.dirname(out)
    if os.path.exists(out):
        print(f"{out} exists already")
        return 1
    if os.name == "nt" and os.stat(folder).st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED:
        print(f"{folder} is NTFS-compressed; use another folder or clear the attribute with: compact /u <folder>")
        return 1
    free = shutil.disk_usage(folder).free
    if free - total < a.min_free_gib * 2**30:
        print(f"not enough space: {free / 2**30:.2f} GiB free, the file needs {total / 2**30:.2f}")
        return 1
    chunks = sorted((c for c in ix["chunks"] if c["raw_bytes"] and c["bytes"]), key=lambda c: c["offset"])
    ok, pos, k, crc, bad = False, 0, 0, 0, 0
    t0 = time.time()
    try:
        subprocess.run(["fsutil", "file", "createnew", out, str(total)], check=True, stdout=subprocess.DEVNULL)
        print(f"reserved {total / 2**30:.2f} GiB, {shutil.disk_usage(folder).free / 2**30:.2f} GiB left", flush=True)
        shown = 0
        with open(out, "r+b", buffering=0) as f:
            for block in vol.read_file(f"out/{a.name}"):
                f.write(block)
                view, end = memoryview(block), pos + len(block)
                while k < len(chunks):  # CRC of the part of each chunk inside this block
                    c = chunks[k]
                    lo, hi = max(pos, c["offset"]), min(end, c["offset"] + c["raw_bytes"])
                    if lo < hi:
                        crc = zlib.crc32(view[lo - pos:hi - pos], crc)
                    if c["offset"] + c["raw_bytes"] > end:
                        break
                    bad += (crc & 0xFFFFFFFF) != c["crc32"]
                    k, crc = k + 1, 0
                pos = end
                left = shutil.disk_usage(folder).free
                if left < a.min_free_gib * 2**30:
                    raise RuntimeError(f"only {left / 2**30:.2f} GiB of disk space left")
                if pos >> 31 != shown:
                    shown = pos >> 31
                    print(f"{pos / 2**30:6.2f} GiB, {pos / 2**20 / (time.time() - t0):.0f} MiB/s, {left / 2**30:.2f} GiB free, bad CRCs {bad}", flush=True)
        ok = pos == total and k == len(chunks) and not bad
        print(f"{'OK' if ok else 'FAILED'}: {pos} of {total} bytes, {k}/{len(chunks)} chunks checked, {bad} bad, {time.time() - t0:.0f} s")
    finally:
        if not ok and os.path.exists(out):
            os.remove(out)
            print("removed the incomplete file")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
