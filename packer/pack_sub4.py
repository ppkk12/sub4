#!/usr/bin/env python3
"""Pack an HF MoE checkpoint into a single .sub4 file (+ <out>.index.json).

  python packer/pack_sub4.py MODEL_DIR --stats calib.npz --out model.sub4 [--prune-dead-experts]

Experts are tiered by calibration importance (calib_stats.CalibStats.expert_importance):
  top  --hot-frac  (10%) -> --hot-qtype  (Q4_0)
  next --mid-frac  (30%) -> --mid-qtype  (Q3_0, or IQ2_P)
  rest             (60%) -> --cold-qtype (IQ2_P, or TQ1_8)
Expert weights are stored Hadamard-rotated on their input side (--no-rotate to turn it off), Q4_0 / Q3_0 scales are
searched (--no-search), and dense tensors matching --dense8 get 8 bits: compare_quality.py measured what each buys.
Hot experts are flagged PIN_VRAM in score order until --vram-pin-mib is used up.
The PLE table is written twice: PLE_COLD (every key, Direct I/O) and PLE_HOT
(the most frequent keys, up to --ple-hot-mib, pinned in RAM) + PLE_HOT_INDEX.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import quants  # noqa: E402
from calib_stats import CalibStats  # noqa: E402
from safetensors_np import SafeTensors  # noqa: E402
from sub4_format import (SUB4_ALIGN, SUB4_CHUNK_ENTRY_BYTES, SUB4_HEADER_BYTES, SUB4_NONE,  # noqa: E402
                         SUB4_VERSION, ChunkEntry, FileHeader, Flag, Kind, Proj, QType, align_up,
                         crc32, write_padding)
from tensor_map import TensorMap  # noqa: E402

MIB = 1 << 20
# The dense tensors where 4 bits hurt most for their size (compare_quality.py, variants only_*).
DENSE8 = r"hyper_connection|self_attn|shared_expert|\.ple\.(key|value)_proj"


@dataclass
class Item:
    """One chunk to write."""
    entry: ChunkEntry
    name: str
    src: str | None = None              # safetensors tensor name
    expert_slice: int | None = None     # index into a fused [E, ...] tensor
    row_slice: tuple[int, int] | None = None
    transpose: bool = False
    importance: np.ndarray | None = None
    search: bool = False
    payload: bytes | None = None        # precomputed (index chunks)
    tier: str = ""
    extra: dict = field(default_factory=dict)


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _qt(name: str) -> int:
    try:
        return QType.BY_NAME[name.lower()]
    except KeyError:
        raise SystemExit(f"unknown qtype {name!r}; choose from {sorted(QType.BY_NAME)}")


_INT_DTYPES = ("I64", "I32", "I16", "I8", "U8", "BOOL")


def dense_rows_cols(shape: tuple) -> tuple[int, int]:
    """N-D tensors are stored as stacked row-major matrices: rows = prod(shape[:-1]), cols = shape[-1]."""
    if len(shape) == 0:
        return 1, 1
    if len(shape) == 1:
        return 1, int(shape[0])
    return int(np.prod(shape[:-1])), int(shape[-1])


def choose_dense_qtype(kind: str, shape: tuple, dense_qt: int, dtype: str = "F32") -> int:
    if dtype in _INT_DTYPES:
        return QType.I64
    if len(shape) < 2 or kind in ("NORM", "ROUTER"):
        return QType.F32
    rows, cols = dense_rows_cols(shape)
    if dense_qt == QType.F32:  # lossless packs (engine-vs-original logit tests)
        return QType.F32
    if rows * cols < 65536:
        return QType.F16
    return dense_qt if quants.supports(dense_qt, cols) else QType.F16


def fallback_qtype(qt: int, cols: int) -> int:
    for q in (qt, QType.Q4_0, QType.F16):
        if quants.supports(q, cols):
            return q
    return QType.F16


def build_plan(st: SafeTensors, tmap: TensorMap, stats: CalibStats | None, args) -> dict:
    hot_qt, mid_qt, cold_qt = _qt(args.hot_qtype), _qt(args.mid_qtype), _qt(args.cold_qtype)
    dense_qt, ple_qt_req = _qt(args.dense_qtype), _qt(args.ple_qtype)

    experts: dict[tuple[int, int, int], dict] = {}
    ple_names: list[str] = []
    skipped: list[str] = []
    dense: list[tuple[str, str, int]] = []  # (name, kind, layer)
    n_layers = 0

    for name in sorted(st.names(), key=_natural_key):
        info = st.tensors[name]
        role = tmap.classify(name)
        if role.layer != SUB4_NONE:
            n_layers = max(n_layers, role.layer + 1)
        if role.kind == "EXPERT":
            rows, cols = info.shape
            experts[(role.layer, role.expert, role.proj)] = dict(src=name, rows=rows, cols=cols)
        elif role.kind == "EXPERT_FUSED":
            E = info.shape[0]
            a, b = info.shape[1], info.shape[2]
            rows, cols = (b, a) if args.fused_layout == "in_out" else (a, b)
            tr = args.fused_layout == "in_out"
            for e in range(E):
                if role.proj == -1:  # gate_up: first half gate, second half up
                    half = rows // 2
                    experts[(role.layer, e, Proj.GATE)] = dict(src=name, rows=half, cols=cols, es=e,
                                                               rs=(0, half), tr=tr)
                    experts[(role.layer, e, Proj.UP)] = dict(src=name, rows=half, cols=cols, es=e,
                                                             rs=(half, rows), tr=tr)
                else:
                    experts[(role.layer, e, role.proj)] = dict(src=name, rows=rows, cols=cols, es=e, tr=tr)
        elif role.kind == "PLE":
            ple_names.append(name)
        elif role.kind == "SKIP":
            skipped.append(name)
        else:
            dense.append((name, role.kind, role.layer))

    n_experts = 1 + max((k[1] for k in experts), default=-1)
    hidden = max((v["cols"] for k, v in experts.items() if k[2] == Proj.GATE), default=0)
    moe_inter = max((v["rows"] for k, v in experts.items() if k[2] == Proj.GATE), default=0)

    # ---------------- expert tiers
    tiers = np.full((n_layers, n_experts), "", dtype=object)
    present = sorted({(k[0], k[1]) for k in experts})
    if stats is not None:
        if stats.counts.shape != (n_layers, n_experts):
            raise SystemExit(f"stats shape {stats.counts.shape} != model ({n_layers}, {n_experts})")
        score = stats.expert_importance()
    else:
        score = np.zeros((n_layers, n_experts))
    order = sorted(present, key=lambda le: (-score[le], le))
    n = len(order)
    n_hot = int(round(n * args.hot_frac))
    n_mid = int(round(n * args.mid_frac))
    protect = {int(x) for x in args.protect_layers.split(",") if x.strip()} if args.protect_layers else set()
    for i, le in enumerate(order):
        if stats is None:
            t = "mid"
        else:
            t = "hot" if i < n_hot else ("mid" if i < n_hot + n_mid else "cold")
        if le[0] in protect:
            t = "hot"
        if args.prune_dead_experts and stats is not None and stats.counts[le] == 0:
            t = "pruned"
        tiers[le] = t
    tier_qt = {"hot": hot_qt, "mid": mid_qt, "cold": cold_qt, "pruned": cold_qt}

    items: list[Item] = []

    def add(kind_name: str, qt: int, name: str, rows: int, cols: int, layer=SUB4_NONE, expert=SUB4_NONE,
            proj=SUB4_NONE, flags=0, **kw) -> Item:
        e = ChunkEntry(kind=getattr(Kind, kind_name), qtype=qt, flags=flags, layer=layer, expert=expert,
                       proj=proj, rows=rows, cols=cols,
                       raw_bytes=0 if flags & Flag.PRUNED else quants.quantized_bytes(qt, rows, cols))
        it = Item(entry=e, name=name, **kw)
        items.append(it)
        return it

    def add_dense(name, kind, layer):
        info = st.tensors[name]
        rows, cols = dense_rows_cols(info.shape)
        qt = choose_dense_qtype(kind, info.shape, dense_qt, info.dtype)
        if qt == QType.Q4_0 and kind != "MTP" and args.dense8 and re.search(args.dense8, name):
            qt = QType.Q8_0
        flags = Flag.PIN_VRAM if kind in ("NORM", "ROUTER") else Flag.DIRECT_IO
        add(kind, qt, name, rows, cols, layer=layer, flags=flags, src=name, search=args.search)

    # global head first
    for name, kind, layer in dense:
        if kind == "EMBED":
            add_dense(name, kind, layer)
    # per layer: common part, then experts (gate/up/down contiguous per expert)
    vram_left = args.vram_pin_mib * MIB
    pin_set = set()
    for le in order:
        if tiers[le] != "hot":
            continue
        sz = sum(quants.quantized_bytes(fallback_qtype(hot_qt, experts[(le[0], le[1], p)]["cols"]),
                                        experts[(le[0], le[1], p)]["rows"], experts[(le[0], le[1], p)]["cols"])
                 for p in (Proj.GATE, Proj.UP, Proj.DOWN) if (le[0], le[1], p) in experts)
        if sz <= vram_left:
            vram_left -= sz
            pin_set.add(le)
    for L in range(n_layers):
        for name, kind, layer in dense:
            if layer == L and kind in ("ATTN", "NORM", "ROUTER", "SHARED_EXPERT"):
                add_dense(name, kind, layer)
        for E in range(n_experts):
            tier = tiers[L, E]
            for p in (Proj.GATE, Proj.UP, Proj.DOWN):
                ex = experts.get((L, E, p))
                if ex is None:
                    continue
                qt = fallback_qtype(tier_qt[tier], ex["cols"])
                flags = Flag.PRUNED if tier == "pruned" else (Flag.PIN_VRAM if (L, E) in pin_set else Flag.DIRECT_IO)
                imp = None
                rot = args.rotate and qt not in (QType.F32, QType.F16) and (ex["cols"] & (ex["cols"] - 1)) == 0
                if rot:
                    flags |= Flag.HADAMARD  # every column carries every input: per-column importance has no meaning
                elif stats is not None and (qt == QType.IQ2_P or args.search) and p in (Proj.GATE, Proj.UP):
                    imp = stats.mean_imatrix(L, E)
                pn = {Proj.GATE: "gate", Proj.UP: "up", Proj.DOWN: "down"}[p]
                add("EXPERT", qt, f"L{L}.E{E}.{pn}", ex["rows"], ex["cols"], layer=L, expert=E, proj=p,
                    flags=flags, src=ex["src"], expert_slice=ex.get("es"), row_slice=ex.get("rs"),
                    transpose=ex.get("tr", False), importance=imp, tier=tier, search=args.search)
    for name, kind, layer in dense:
        if kind in ("MTP", "LM_HEAD", "OTHER") or (kind in ("ATTN", "NORM", "ROUTER", "SHARED_EXPERT")
                                                    and layer == SUB4_NONE):
            add_dense(name, kind, layer)

    # ---------------- PLE
    ple = None
    if ple_names:
        parts, mode = ple_layout(st, ple_names)
        K = parts[-1][2]
        shapes = [st.tensors[nm].shape for nm in ple_names]
        row_len = int(np.prod(shapes[0][1:])) if mode == "rows" else sum(int(np.prod(s[1:])) for s in shapes)
        ple_qt = ple_qt_req if quants.supports(ple_qt_req, row_len) else QType.F16
        row_bytes = quants.bytes_per_row(ple_qt, row_len)
        hot = np.zeros(0, np.int64)
        if stats is not None and stats.ple_counts.size == K:
            hot = stats.hot_ple_keys(args.ple_hot_frac)
            hot = hot[: max(0, args.ple_hot_mib * MIB // row_bytes)]
            hot = np.sort(hot)
        idx_payload = hot.astype(np.uint32).tobytes()
        add("PLE_HOT_INDEX", QType.U32, "ple.hot_index", 1, int(hot.size), flags=Flag.PIN_RAM,
            payload=idx_payload).entry.raw_bytes = len(idx_payload)
        add("PLE_HOT", ple_qt, "ple.hot", int(hot.size), row_len, flags=Flag.PIN_RAM)
        add("PLE_COLD", ple_qt, "ple.cold", K, row_len, flags=Flag.DIRECT_IO)
        ple = dict(tensors=[p[0] for p in parts], parts=parts, mode=mode, rows=K, row_len=row_len,
                   row_bytes=row_bytes, qtype=ple_qt, hot_keys=hot,
                   layer=tmap.classify(ple_names[0]).layer)

    return dict(items=items, n_layers=n_layers, n_experts=n_experts, hidden=hidden, moe_inter=moe_inter,
                ple=ple, tiers=tiers, pin_set=pin_set, skipped=skipped)


_SHARD_RX = re.compile(r"(?:^|[._])shard_?(\d+)(?:\.weight)?$")


def ple_layout(st: SafeTensors, names: list[str]) -> tuple[list[tuple[str, int, int]], str]:
    """How the PLE tensors form one [K, row_len] table.

    "rows": names end in shard_<n> -> concatenated along dim 0 in shard order (Qwen4: 128 shards).
    "cols": otherwise every tensor has K rows -> concatenated along dim 1 (e.g. one table per layer).
    Returns [(name, row_begin, row_end)] and the mode.
    """
    shards = [_SHARD_RX.search(n) for n in names]
    if all(shards):
        order = sorted(zip((int(m.group(1)) for m in shards), names))
        ids = [i for i, _ in order]
        if ids != list(range(len(ids))):
            raise SystemExit(f"PLE shards are not numbered 0..{len(ids) - 1}: {ids[:8]}...")
        widths = {int(np.prod(st.tensors[n].shape[1:])) for _, n in order}
        if len(widths) != 1:
            raise SystemExit(f"PLE shards disagree on row length: {sorted(widths)}")
        parts, r = [], 0
        for _, n in order:
            k = st.tensors[n].shape[0]
            parts.append((n, r, r + k))
            r += k
        return parts, "rows"
    K = st.tensors[names[0]].shape[0]
    if any(st.tensors[n].shape[0] != K for n in names):
        raise SystemExit(f"PLE tensors disagree on row count: {[st.tensors[n].shape for n in names]}")
    return [(n, 0, K) for n in names], "cols"


def ple_block(st: SafeTensors, ple: dict, k0: int, k1: int) -> np.ndarray:
    """Rows [k0, k1) of the logical PLE table as float32 [k1 - k0, row_len]."""
    if ple["mode"] == "cols":
        return np.concatenate([st.get_f32(n, slice(k0, k1)).reshape(k1 - k0, -1) for n, _, _ in ple["parts"]],
                              axis=1)
    out = []
    for n, b, e in ple["parts"]:
        lo, hi = max(k0, b), min(k1, e)
        if lo < hi:
            out.append(st.get_f32(n, slice(lo - b, hi - b)).reshape(hi - lo, -1))
    return np.concatenate(out, axis=0) if len(out) > 1 else out[0]


def load_2d(st: SafeTensors, it: Item) -> np.ndarray:
    a = st.raw(it.src)
    if it.expert_slice is not None:
        a = a[it.expert_slice]
    dt = st.tensors[it.src].dtype
    a = quants.bf16_to_f32(np.asarray(a)) if dt == "BF16" else np.asarray(a, dtype=np.float32)
    if it.transpose:
        a = a.T
    if a.ndim == 0:
        a = a.reshape(1, 1)
    a = a.reshape(-1, a.shape[-1])
    if it.row_slice is not None:
        a = a[it.row_slice[0]:it.row_slice[1]]
    return np.ascontiguousarray(a, dtype=np.float32)


def encode(st: SafeTensors, it: Item) -> bytes:
    e = it.entry
    if it.payload is not None:
        return it.payload
    if e.qtype == QType.I64:
        return np.ascontiguousarray(st.raw(it.src), dtype="<i8").tobytes()
    w = load_2d(st, it)
    if e.flags & Flag.HADAMARD:
        w = quants.hadamard(w)
    return quants.quantize(e.qtype, w, it.importance, it.search)


_worker_st: SafeTensors | None = None


def _worker_init(model_dir: str) -> None:
    global _worker_st
    _worker_st = SafeTensors(model_dir)


def _worker_encode(it: Item) -> bytes:
    return encode(_worker_st, it)


def encode_all(st: SafeTensors, todo: list[Item], args):
    """The payloads of `todo` in order, computed by --jobs processes with a bounded number in flight."""
    if args.jobs <= 1:
        yield from (encode(st, it) for it in todo)
        return
    with ProcessPoolExecutor(args.jobs, initializer=_worker_init, initargs=(args.model_dir,)) as ex:
        queue, nxt = [], 0
        while nxt < len(todo) or queue:
            while nxt < len(todo) and len(queue) < args.jobs * 4:
                queue.append(ex.submit(_worker_encode, todo[nxt]))
                nxt += 1
            yield queue.pop(0).result()


def text_cfg(config: dict, key: str, default=None):
    """Read a model setting, looking inside `text_config` for multimodal checkpoints."""
    for c in (config.get("text_config") or {}, config):
        if key in c and c[key] is not None:
            return c[key]
    return default


def write_sub4(st: SafeTensors, plan: dict, out: str, config: dict, args) -> FileHeader:
    items: list[Item] = plan["items"]
    ple = plan["ple"]
    names = [it.name for it in items]
    tiers = plan["tiers"]
    tier_counts = {t: int((tiers == t).sum()) for t in ("hot", "mid", "cold", "pruned")}
    meta = dict(
        format="sub4", version=SUB4_VERSION, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        source=os.path.abspath(args.model_dir), config=config,
        chunk_names=names,
        tiers=tier_counts,
        pinned_vram_experts=len(plan["pin_set"]),
        skipped=plan["skipped"],
        ple=None if ple is None else dict(tensors=ple["tensors"], mode=ple["mode"], layer=ple["layer"],
                                          rows=ple["rows"], row_len=ple["row_len"],
                                          row_bytes=ple["row_bytes"], qtype=QType.NAMES[ple["qtype"]],
                                          hot_rows=int(ple["hot_keys"].size)),
        args={k: v for k, v in vars(args).items() if k != "func"},
    )
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")

    table_off = SUB4_HEADER_BYTES
    meta_off = align_up(table_off + len(items) * SUB4_CHUNK_ENTRY_BYTES)
    off = align_up(meta_off + len(meta_bytes))
    for i, it in enumerate(items):
        e = it.entry
        e.tensor_id = i  # index into meta["chunk_names"]
        if e.flags & Flag.PRUNED or e.raw_bytes == 0:
            e.offset, e.bytes = 0, 0
            continue
        e.offset = off
        e.bytes = align_up(e.raw_bytes)
        off += e.bytes
    file_bytes = off

    hdr = FileHeader(file_bytes=file_bytes, chunk_table_offset=table_off, chunk_count=len(items),
                     meta_offset=meta_off, meta_bytes=len(meta_bytes), n_layers=plan["n_layers"],
                     n_experts=plan["n_experts"], n_active=int(text_cfg(config, "num_experts_per_tok", 0)),
                     hidden=plan["hidden"] or int(text_cfg(config, "hidden_size", 0)),
                     moe_inter=plan["moe_inter"], vocab=int(text_cfg(config, "vocab_size", 0)))
    if ple is not None:
        hdr.ple_rows, hdr.ple_row_bytes = ple["rows"], ple["row_bytes"]
        hdr.ple_hot_rows, hdr.ple_qtype = int(ple["hot_keys"].size), ple["qtype"]

    t0 = time.time()
    with open(out, "wb") as f:
        f.truncate(file_bytes)
        f.seek(meta_off)
        f.write(meta_bytes)
        by_kind = {}
        todo = [it for it in items if it.entry.bytes and it.entry.kind not in (Kind.PLE_HOT, Kind.PLE_COLD)]
        for i, (it, data) in enumerate(zip(todo, encode_all(st, todo, args))):
            e = it.entry
            assert len(data) == e.raw_bytes, (it.name, len(data), e.raw_bytes)
            f.seek(e.offset)
            f.write(data)
            e.crc32 = crc32(data)
            by_kind[e.kind] = by_kind.get(e.kind, 0) + len(data)
            if args.verbose and i % 500 == 0:
                print(f"  [{i}/{len(todo)}] {it.name} {QType.NAMES[e.qtype]}", flush=True)
        if ple is not None:
            write_ple(st, items, ple, f, args)
        f.seek(table_off)
        f.write(b"".join(it.entry.pack() for it in items))
        f.seek(0)
        f.write(hdr.pack())
    print(f"wrote {out}: {file_bytes / MIB:.1f} MiB, {len(items)} chunks in {time.time() - t0:.1f}s")
    return hdr


def write_ple(st: SafeTensors, items: list[Item], ple: dict, f, args) -> None:
    cold = next(it for it in items if it.entry.kind == Kind.PLE_COLD).entry
    hot = next(it for it in items if it.entry.kind == Kind.PLE_HOT).entry
    hot_keys = ple["hot_keys"]
    rb = ple["row_bytes"]
    K = ple["rows"]
    hot_buf = bytearray(hot.raw_bytes)
    crc_cold = 0
    step = max(1, args.ple_batch_rows)
    f.seek(cold.offset)
    for k0 in range(0, K, step):
        k1 = min(K, k0 + step)
        data = quants.quantize(ple["qtype"], ple_block(st, ple, k0, k1))
        f.write(data)
        crc_cold = crc32(data, crc_cold)
        lo, hi = np.searchsorted(hot_keys, [k0, k1])
        for j in range(lo, hi):
            r = int(hot_keys[j]) - k0
            hot_buf[j * rb:(j + 1) * rb] = data[r * rb:(r + 1) * rb]
    cold.crc32 = crc_cold
    if hot.raw_bytes:
        f.seek(hot.offset)
        f.write(hot_buf)
    hot.crc32 = crc32(bytes(hot_buf))


def write_index(out: str, plan: dict, hdr: FileHeader) -> None:
    rows = []
    for it in plan["items"]:
        e = it.entry
        rows.append(dict(name=it.name, kind=Kind.NAMES[e.kind], qtype=QType.NAMES[e.qtype], flags=e.flags,
                         layer=None if e.layer == SUB4_NONE else e.layer,
                         expert=None if e.expert == SUB4_NONE else e.expert,
                         proj=None if e.proj == SUB4_NONE else e.proj, tier=it.tier or None,
                         offset=e.offset, bytes=e.bytes, raw_bytes=e.raw_bytes, rows=e.rows, cols=e.cols,
                         crc32=e.crc32))
    summary: dict = {}
    for r in rows:
        key = f"{r['kind']}/{r['qtype']}"
        s = summary.setdefault(key, dict(chunks=0, bytes=0))
        s["chunks"] += 1
        s["bytes"] += r["raw_bytes"]
    with open(out + ".index.json", "w", encoding="utf-8") as f:
        json.dump(dict(file_bytes=hdr.file_bytes, n_layers=hdr.n_layers, n_experts=hdr.n_experts,
                       summary=summary, chunks=rows), f, ensure_ascii=False, indent=0)
    print("summary (kind/qtype: chunks, MiB):")
    for k, s in sorted(summary.items()):
        print(f"  {k:28s} {s['chunks']:7d} {s['bytes'] / MIB:10.2f}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--stats", help="calibration .npz from modal_calibrate.py")
    p.add_argument("--tensor-map", help="JSON list of [regex, kind] rules tried before the defaults")
    p.add_argument("--fused-layout", choices=["out_in", "in_out"], default="out_in",
                   help="layout of fused [E, a, b] expert tensors")
    p.add_argument("--hot-frac", type=float, default=0.10)
    p.add_argument("--mid-frac", type=float, default=0.30)
    p.add_argument("--hot-qtype", default="q4_0")
    p.add_argument("--mid-qtype", default="q3_0")
    p.add_argument("--cold-qtype", default="iq2_p")
    p.add_argument("--dense-qtype", default="q4_0")
    p.add_argument("--dense8", default=DENSE8, help="dense tensors (regex) stored as Q8_0 instead of Q4_0; empty: none")
    p.add_argument("--no-rotate", dest="rotate", action="store_false", help="store expert weights without the Hadamard rotation")
    p.add_argument("--no-search", dest="search", action="store_false", help="plain absmax scales for Q4_0 / Q3_0")
    p.add_argument("--jobs", type=int, default=1, help="quantizer processes")
    p.add_argument("--ple-qtype", default="q4_0")
    p.add_argument("--ple-hot-mib", type=int, default=500)
    p.add_argument("--ple-hot-frac", type=float, default=0.05)
    p.add_argument("--ple-batch-rows", type=int, default=65536)
    p.add_argument("--vram-pin-mib", type=int, default=2300)
    p.add_argument("--protect-layers", default="", help="comma separated layers forced to the hot tier")
    p.add_argument("--prune-dead-experts", action="store_true",
                   help="do not store experts that were never routed to during calibration")
    p.add_argument("--plan-only", action="store_true",
                   help="print the chunk plan and the expected size without reading weights or writing")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def print_plan(plan: dict) -> dict:
    """Summary of a plan by kind/qtype (chunks, MiB) plus totals; returned for tests."""
    summary: dict = {}
    for it in plan["items"]:
        e = it.entry
        s = summary.setdefault(f"{Kind.NAMES[e.kind]}/{QType.NAMES[e.qtype]}", dict(chunks=0, bytes=0))
        s["chunks"] += 1
        s["bytes"] += e.raw_bytes
    tiers = plan["tiers"]
    print(f"layers={plan['n_layers']} experts={plan['n_experts']} hidden={plan['hidden']} "
          f"moe_inter={plan['moe_inter']} skipped={len(plan['skipped'])} tensors")
    print("tiers: " + ", ".join(f"{t}={int((tiers == t).sum())}" for t in ("hot", "mid", "cold", "pruned"))
          + f", pinned in VRAM={len(plan['pin_set'])}")
    if plan["ple"]:
        p = plan["ple"]
        print(f"ple: layer={p['layer']} mode={p['mode']} parts={len(p['parts'])} rows={p['rows']} "
              f"row_len={p['row_len']} {QType.NAMES[p['qtype']]} row_bytes={p['row_bytes']} "
              f"hot_rows={p['hot_keys'].size}")
    for k, s in sorted(summary.items()):
        print(f"  {k:28s} {s['chunks']:7d} {s['bytes'] / MIB:12.1f} MiB")
    total = sum(align_up(it.entry.raw_bytes) for it in plan["items"])
    print(f"total payload {total / 2**30:.2f} GiB in {len(plan['items'])} chunks")
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    st = SafeTensors(args.model_dir)
    cfg_path = os.path.join(args.model_dir, "config.json") if os.path.isdir(args.model_dir) else ""
    config = json.load(open(cfg_path, encoding="utf-8")) if cfg_path and os.path.exists(cfg_path) else {}
    stats = CalibStats.load(args.stats) if args.stats else None
    if stats is None and args.prune_dead_experts:
        print("warning: --prune-dead-experts needs --stats; ignored", file=sys.stderr)
    plan = build_plan(st, TensorMap.from_file(args.tensor_map), stats, args)
    if args.plan_only:
        print_plan(plan)
        return 0
    hdr = write_sub4(st, plan, args.out, config, args)
    write_index(args.out, plan, hdr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
