#!/usr/bin/env python3
"""A sparse .sub4 with the exact header, chunk table and config of a real pack but all-zero tensors
(except the PLE hash tables, which are recomputed and checked against the real pack's CRC).

Takes only OUT.index.json (a few MiB, written next to every pack) and the HF config.json, and occupies a few MiB
on disk (NTFS sparse file). It lets the engine validate tensor names, shapes and both memory budgets for the full
model before the 23 GB file is downloaded: run it with `sub4 gen SKELETON --no-crc --ignore-eos ...`. The output
tokens are meaningless.  Usage: make_skeleton.py INDEX.json CONFIG.json OUT.sub4
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_tiny_model import ngram_hash_buffers  # noqa: E402
from sub4_format import (SUB4_CHUNK_ENTRY_BYTES, SUB4_HEADER_BYTES, SUB4_NONE, SUB4_VERSION, ChunkEntry, FileHeader,  # noqa: E402
                         Kind, QType, align_up, crc32)


def main(index: str, config: str, out: str) -> int:
    ix = json.load(open(index, encoding="utf-8"))
    cfg = json.load(open(config, encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    kinds = {v: k for k, v in Kind.NAMES.items()}
    qts = {v: k for k, v in QType.NAMES.items()}
    none = lambda v: SUB4_NONE if v is None else v  # noqa: E731
    ch = ix["chunks"]
    ent = [ChunkEntry(kind=kinds[c["kind"]], qtype=qts[c["qtype"]], flags=c["flags"], layer=none(c["layer"]), expert=none(c["expert"]),
                      proj=none(c["proj"]), tensor_id=i, crc32=c["crc32"], offset=c["offset"], bytes=c["bytes"],
                      raw_bytes=c["raw_bytes"], rows=c["rows"], cols=c["cols"]) for i, c in enumerate(ch)]
    cold = next(c for c in ch if c["kind"] == "PLE_COLD")
    hot = next(c for c in ch if c["kind"] == "PLE_HOT")
    row_bytes = cold["raw_bytes"] // cold["rows"]
    meta = json.dumps(dict(format="sub4", version=SUB4_VERSION, config=cfg, chunk_names=[c["name"] for c in ch],
                           ple=dict(rows=cold["rows"], row_len=cold["cols"], row_bytes=row_bytes, qtype=cold["qtype"],
                                    hot_rows=hot["rows"])), ensure_ascii=False).encode()
    meta_off = align_up(SUB4_HEADER_BYTES + len(ent) * SUB4_CHUNK_ENTRY_BYTES)
    first = min(c["offset"] for c in ch if c["bytes"])
    assert meta_off + len(meta) <= first, "the metadata does not fit in front of the first chunk"
    gate = next(c for c in ch if c["kind"] == "EXPERT" and c["proj"] == 0)
    hdr = FileHeader(file_bytes=ix["file_bytes"], chunk_table_offset=SUB4_HEADER_BYTES, chunk_count=len(ent), meta_offset=meta_off,
                     meta_bytes=len(meta), n_layers=ix["n_layers"], n_experts=ix["n_experts"], n_active=tc["num_experts_per_tok"],
                     hidden=gate["cols"], moe_inter=gate["rows"], vocab=tc["vocab_size"], ple_rows=cold["rows"],
                     ple_row_bytes=row_bytes, ple_hot_rows=hot["rows"], ple_qtype=qts[cold["qtype"]])
    open(out, "wb").close()
    # Not f.truncate(): on Windows Python extends files by writing real zeros (23 GB of them).
    subprocess.run(["fsutil", "sparse", "setflag", out], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["fsutil", "file", "seteof", out, str(ix["file_bytes"])], check=True, stdout=subprocess.DEVNULL)
    with open(out, "r+b") as f:
        f.write(hdr.pack())
        f.seek(SUB4_HEADER_BYTES)
        f.write(b"".join(e.pack() for e in ent))
        f.seek(meta_off)
        f.write(meta)
        # the PLE hash tables must be real: the engine derives row numbers from them
        arch = dict(dict(seed=1234, ngram_size=3, heads_per_ngram=8), **{k: v for k, v in tc.items() if v is not None})
        mult, sizes, offs, rows = ngram_hash_buffers(tc["vocab_size"], arch)
        assert rows == cold["rows"], (rows, cold["rows"])
        for c in ch:
            for suffix, v in (("layer_multipliers", mult), ("ngram_heads_vocab_sizes", sizes), ("ngram_heads_offsets", offs)):
                if c["name"].endswith(suffix):
                    f.seek(c["offset"])
                    f.write(v.astype("<i8").tobytes())
                    assert crc32(v.astype("<i8").tobytes()) == c["crc32"], f"{suffix} differs from the real pack"
    print(f"{out}: {ix['file_bytes'] / 2**30:.2f} GiB logical, {len(ent)} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:4]))
