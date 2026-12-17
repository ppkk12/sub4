"""Measure what quantization costs in quality, against the original BF16 model, on a Modal H200.

The original scores a set of texts that were not used for calibration. Its weights are then replaced in place by
what each recipe would give back after quantize + dequantize, and the same texts are scored again. This separates
the contribution of every part (dense, PLE, expert tiers) and tries other recipes without packing a file.

  modal run packer/compare_quality.py --engine-ids ids.json --out DIR

  modal run packer/compare_quality.py --only dense --out DIR        # which dense tensors matter, and 8-bit what-ifs

ids.json: {"name": [[token ids], ...]}. For these texts DIR/<variant>_<name><i>.bin is written in the format of
`sub4 score --save`, so the engine can be compared with the original: sub4 score ... --base DIR/ref_en0.bin
The quantizers here are GPU versions of quants.py (checked against it) plus better searches for the same formats.
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
import time
from pathlib import Path

PACKER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKER_DIR))
sys.path.insert(0, "/root/packer")

import modal  # noqa: E402

VOL = "/vol"
MODEL = "Qwen/Qwen4-35B-A3B"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.8", "transformers>=5.27.1", "accelerate", "datasets>=3", "numpy",
                 "safetensors", "huggingface_hub[hf_transfer]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": f"{VOL}/hf"})
    .add_local_dir(PACKER_DIR, "/root/packer", ignore=["tests", "__pycache__", "*.npz", "*.sub4"])
)
volume = modal.Volume.from_name("sub4-store", create_if_missing=True)
app = modal.App("sub4-quality", image=image)

QUESTIONS = ["光合成の仕組みを、中学生にもわかるように3文で説明してください。",
             "Write a Python function that returns the n-th Fibonacci number iteratively. Code only.",
             "12人でりんごを84個を同じ数ずつ分け、1人が2個食べました。その人の残りは何個？理由も短く。",
             "In two sentences, why is the sky blue?"]


# ---------------------------------------------------------------- quantize + dequantize, batched over [E, rows, cols]
def _f16(x):
    import torch
    return x.to(torch.float16).to(torch.float32)


def _weights(x, imp):
    """Per-value error weights from a per-column importance [E, cols], or ones."""
    import torch
    return torch.ones_like(x) if imp is None else imp[:, None, :].expand_as(x)


def fq_int(w, levels, imp=None, search=False):
    """Q4_0 (levels 8), Q3_0 (levels 4) and, as a what-if, the same scheme with 8 bits (levels 128)."""
    import torch
    x = w.reshape(-1, 32)
    mx = x.gather(1, x.abs().argmax(1, keepdim=True))

    def code(d):
        inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
        return (torch.trunc(x * inv + levels + 0.5)).clamp(0, 2 * levels - 1) - levels
    d = mx / -levels
    if not search:
        return (code(d) * _f16(d)).reshape(w.shape)
    iw = _weights(w, imp).reshape(-1, 32)
    best, out = torch.full_like(d, float("inf")), torch.zeros_like(x)
    for sign in (1.0, -1.0):
        for f in torch.linspace(0.5, 1.05, 12).tolist():
            c = code(d * f * sign)
            num, den = (iw * x * c).sum(1, keepdim=True), (iw * c * c).sum(1, keepdim=True)
            y = c * _f16(torch.where(den > 0, num / den, torch.zeros_like(den)))  # least-squares scale for these codes
            err = (iw * (x - y) ** 2).sum(1, keepdim=True)
            take = err < best
            best = torch.where(take, err, best)
            out = torch.where(take, y, out)
    return out.reshape(w.shape)


def _eff(mag):
    """Block scale d and 4-bit subscale: returns (d, ratio) like quants._block_scales."""
    import torch
    d = _f16(mag.max(1, keepdim=True).values)
    return d, torch.where(d > 0, mag / d, torch.zeros_like(mag))


def fq_tq1(w, imp=None, search=False):
    import torch
    x = w.reshape(-1, 8, 32)
    a = x.abs()
    if not search:
        on = a > 0.7 * a.mean(2, keepdim=True)
        n = on.sum(2)
        alpha = torch.where(n > 0, (a * on).sum(2) / n.clamp(min=1), torch.zeros_like(a[..., 0]))
    else:  # the best ternary scale keeps the k largest values, for the k that maximizes (sum w a)^2 / sum w
        iw = _weights(w, imp).reshape(-1, 8, 32)
        s, o = a.sort(2, descending=True)
        iw = iw.gather(2, o)
        cw, ca = iw.cumsum(2).clamp(min=1e-30), (iw * s).cumsum(2)
        k = (ca * ca / cw).argmax(2, keepdim=True)
        alpha = (ca / cw).gather(2, k)[..., 0]
    d, ratio = _eff(alpha)
    s4 = (torch.round(ratio * 16) - 1).clamp(0, 15)
    eff = (d * (s4 + 1) / 16)[..., None]
    if search:
        on = a > eff / 2
    return (torch.sign(x) * on * eff).reshape(w.shape)


def fq_iq2(w, imp=None, search=False):
    import torch
    E = w.shape[0]
    x = w.reshape(E, -1, 8, 32)
    iw = _weights(w, imp).reshape(x.shape)
    sub = x.abs().amax(3)
    d, ratio = _eff(sub.reshape(-1, 8))
    d, ratio = d.reshape(E, -1, 1), ratio.reshape(sub.shape)
    eff = d * ((torch.ceil(ratio * 16) - 1).clamp(0, 15) + 1) / 16
    pal = torch.tensor([-0.75, -0.25, 0.25, 0.75], device=w.device).repeat(E, 1)

    def assign(u, p):
        e = ((p[:, 1:] + p[:, :-1]) / 2)[:, :, None, None, None]
        return (u > e[:, 0]).long() + (u > e[:, 1]) + (u > e[:, 2])

    def look(p, c):
        return p.gather(1, c.reshape(E, -1)).reshape(c.shape)

    def lloyd(p, eff, iters):
        e = eff[..., None]
        u = torch.where(e > 0, x / e, torch.zeros_like(x)).clamp(-1, 1)
        ww = (iw * e * e).reshape(E, -1).double()
        for _ in range(iters):
            c = assign(u, p).reshape(E, -1)
            z = torch.zeros(E, 4, dtype=torch.float64, device=w.device)
            sw, sx = z.scatter_add(1, c, ww), z.scatter_add(1, c, ww * u.reshape(E, -1))
            p = torch.where(sw > 0, sx / sw.clamp(min=1e-30), p.double()).float().sort(1).values
        k = p.abs().amax(1, keepdim=True) / 127  # quants.snap_palette
        return torch.where(k > 0, torch.round(p / k) * k, p)
    pal = lloyd(pal, eff, 12)
    if search:
        for _ in range(4):
            best = torch.full_like(sub, float("inf"))
            for s in range(16):
                t = d * (s + 1) / 16
                tt = t.expand_as(sub)[..., None]
                y = look(pal, assign(torch.where(tt > 0, x / tt, torch.zeros_like(x)), pal)) * tt
                err = (iw * (x - y) ** 2).sum(3)
                eff = torch.where(err < best, t.expand_as(sub), eff)
                best = torch.minimum(best, err)
            pal = lloyd(pal, eff, 2)
    e = eff[..., None]
    u = torch.where(e > 0, x / e, torch.zeros_like(x))
    return (look(pal, assign(u, pal)) * e).reshape(w.shape)


def hadamard(x):
    """Orthonormal Walsh-Hadamard transform of the last axis (its own inverse)."""
    import torch
    n, h, shape = x.shape[-1], 1, x.shape
    while h < n:
        x = x.reshape(-1, n // (2 * h), 2, h)
        x = torch.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), 2)
        h *= 2
    return x.reshape(shape) / n ** 0.5


def fake_quant(w, kind, imp=None):
    """kind: q4 | q3 | iq2 | tq1, then optional "+s" (search) and "+h" (Hadamard rotation of the input side)."""
    name, *opt = kind.split("+")
    s = "s" in opt
    if "h" in opt and (w.shape[-1] & (w.shape[-1] - 1)) == 0:
        return hadamard(fake_quant(hadamard(w), "+".join([name] + ["s"] * s)))
    if name in ("q8", "q4", "q3"):
        return fq_int(w, {"q8": 128, "q4": 8, "q3": 4}[name], imp if s else None, s)
    if name == "tq1":
        return fq_tq1(w, imp if s else None, s)
    return fq_iq2(w, imp, s)


BPW = {"q4": 4.5, "q3": 3.5, "iq2": 2.1875, "tq1": 1.8125, "bf16": 16}

# name -> (dense + PLE, hot 10%, mid 30%, cold 60%); None = original weights
NOW = ("q4", "q4", "q3", "tq1")
VARIANTS = {
    "now": NOW,
    "dense_only": ("q4", None, None, None),
    "experts_only": (None, "q4", "q3", "tq1"),
    "cold_only": (None, None, None, "tq1"),
    "mid_only": (None, None, "q3", None),
    "hot_only": (None, "q4", None, None),
    "cold_original": ("q4", "q4", "q3", None),
    "search": ("q4+s", "q4+s", "q3+s", "tq1+s"),
    "search_h": ("q4+s", "q4+s", "q3+s", "tq1+s+h"),
    "iq2": ("q4", "q4", "q3", "iq2"),
    "iq2_search": ("q4+s", "q4+s", "q3+s", "iq2+s"),
    "iq2_search_h": ("q4+s", "q4+s", "q3+s", "iq2+s+h"),
    "iq2_search_all_h": ("q4+s", "q4+s+h", "q3+s+h", "iq2+s+h"),
    "cold_q3_search": ("q4+s", "q4+s", "q3+s", "q3+s"),
    "all_q4": ("q4", "q4", "q4", "q4"),
}
GROUPS = {"embed": r"embed_tokens", "lm_head": r"lm_head", "hyper": r"hyper_connection", "gdn": r"linear_attn",
          "attn": r"self_attn", "shared": r"shared_expert", "ple_proj": r"\.ple\.(key|value)_proj", "ple": r"ngram_embedding"}
D8 = {g: "q8" for g in GROUPS} | {"ple": "q4"}
# Second set: the first entry gives a recipe per group of dense tensors (groups left out stay original).
DENSE_VARIANTS = {f"only_{g}": ({g: "q4"}, None, None, None) for g in GROUPS} | {
    "dense_q8": (D8, None, None, None),
    "dense_q4_search_h": ({g: "q4+s+h" for g in GROUPS}, None, None, None),
    "q8_now": (D8, "q4", "q3", "tq1"),
    "q8_cold_q3": (D8, "q4+s", "q3+s", "q3+s"),
    "q8_iq2_h": (D8, "q4+s", "q3+s", "iq2+h"),
}
MIX = {"embed": "q4+s", "lm_head": "q4+s", "gdn": "q4+s", "hyper": "q8", "attn": "q8", "shared": "q8", "ple_proj": "q8", "ple": "q4"}
# Third set: candidates for the next pack. The slow cold tier is the same in all but the last two.
PACK_VARIANTS = {
    "mix": (MIX, "q4+s", "q3+s", "iq2+h"),
    "mix_all_h": (MIX, "q4+s+h", "q3+s+h", "iq2+h"),
    "mix_gdn_h": (MIX | {"gdn": "q4+s+h"}, "q4+s+h", "q3+s+h", "iq2+h"),
    "mix_gdn_q8": (MIX | {"gdn": "q8"}, "q4+s+h", "q3+s+h", "iq2+h"),
    "mix_gdn_head_q8": (MIX | {"gdn": "q8", "lm_head": "q8"}, "q4+s+h", "q3+s+h", "iq2+h"),
    "mix_tq1_h": (MIX, "q4+s+h", "q3+s+h", "tq1+s+h"),
    "mix_q3_h": (MIX, "q4+s+h", "q3+s+h", "q3+s+h"),
}
TALK = ("mix", "mix_all_h", "q8_now", "q8_cold_q3", "q8_iq2_h", "ref", "now", "dense_only", "search", "iq2_search", "iq2_search_h", "cold_q3_search", "all_q4")


@app.function(volumes={VOL: volume}, timeout=1800, cpu=4, memory=16384)
def texts(per_lang: int, n_tok: int) -> dict:
    """Texts that the calibration did not see, as token ids."""
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download
    from modal_calibrate import load_prompts
    seen = {t[:200] for t in load_prompts(1000)}
    tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer-compat/tokenizer.json"))
    fs = HfFileSystem()
    src = {"en": ("datasets/wikimedia/wikipedia/20231101.en/*.parquet", "text"),
           "ja": ("datasets/wikimedia/wikipedia/20231101.ja/*.parquet", "text"),
           "code": ("datasets/codeparrot/github-code-clean/data/train-00500-of-00880.parquet", "code")}
    out, dup = {}, 0
    for k, (pat, field) in src.items():
        files = sorted(fs.glob(pat))
        got = []
        for row in load_dataset("parquet", data_files=["hf://" + files[len(files) // 2]], split="train", streaming=True):
            t = (row[field] or "").strip()
            if t[:200] in seen:
                dup += 1
                continue
            if len(t) < n_tok:
                continue
            ids = tok.encode(t[:n_tok * 12], add_special_tokens=False).ids
            if len(ids) >= n_tok:
                got.append(ids[:n_tok])
            if len(got) == per_lang:
                break
        out[k] = got
    print({k: len(v) for k, v in out.items()}, "calibration texts skipped:", dup, flush=True)
    return out


@app.function(gpu="H200", volumes={VOL: volume}, timeout=3600, memory=180224, cpu=8)
def compare(docs: dict, engine_docs: dict, only: list[str]) -> dict:
    import numpy as np
    import torch
    import transformers
    from transformers import AutoTokenizer

    import quants
    from calib_stats import CalibStats
    from pack_sub4 import choose_dense_qtype, dense_rows_cols
    from sub4_format import QType
    from tensor_map import TensorMap
    t0 = time.time()

    def log(*a):
        print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
    torch.set_grad_enabled(False)
    stats = CalibStats.load(f"{VOL}/calib/calib.npz")
    model = transformers.AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    M = sys.modules[type(model).__module__]
    if hasattr(M, "select_topk_indices"):  # ties go to the lowest index, as in the engine
        topk = M.select_topk_indices
        M.select_topk_indices = lambda scores, budget, deterministic=False: topk(scores, budget, deterministic=True)
    tok = AutoTokenizer.from_pretrained(MODEL, subfolder="tokenizer-compat")
    log("loaded,", round(torch.cuda.memory_allocated() / 2**30, 1), "GiB")

    # ---- tiers exactly as pack_sub4.build_plan
    score = stats.expert_importance()
    L, E = score.shape
    order = sorted(((l, e) for l in range(L) for e in range(E)), key=lambda le: (-score[le], le))
    n_hot, n_mid = round(L * E * 0.1), round(L * E * 0.3)
    tier = np.full((L, E), 2)
    for i, le in enumerate(order[:n_hot + n_mid]):
        tier[le] = 0 if i < n_hot else 1
    share = [float(stats.counts[tier == t].sum() / stats.counts.sum()) for t in range(3)]
    log("share of routings hot/mid/cold:", [round(x, 3) for x in share])

    tmap, dense, ple, experts, group = TensorMap(), [], [], {}, {}
    plan = DENSE_VARIANTS if only == ["dense"] else PACK_VARIANTS if only == ["pack"] else {k: x for k, x in VARIANTS.items() if not only or k in only}
    for n, p in model.named_parameters():
        r = tmap.classify(n)
        group[id(p)] = next((g for g, rx in GROUPS.items() if re.search(rx, n)), None)
        if r.kind == "EXPERT_FUSED":
            experts.setdefault(r.layer, {})["down" if r.proj != -1 else "gate_up"] = p
        elif r.kind == "PLE":
            ple.append(p)
        elif r.kind not in ("SKIP", "MTP") and choose_dense_qtype(r.kind, tuple(p.shape), QType.Q4_0, "BF16") == QType.Q4_0:
            dense.append(p)
    log(f"{len(dense)} dense tensors ({sum(p.numel() for p in dense) / 1e9:.2f} G values), {len(ple)} PLE "
        f"({sum(p.numel() for p in ple) / 1e9:.2f} G), {len(experts)} expert layers")
    assert all(group[id(p)] for p in dense + ple), "a dense tensor belongs to no group"
    log("G values per group:", {g: round(sum(p.numel() for p in dense + ple if group[id(p)] == g) / 1e9, 3) for g in GROUPS})
    assert len(experts) == L and len(ple) == 1 and all(len(v) == 2 for v in experts.values())
    keep = {id(p): p.detach().to("cpu", copy=True) for p in [*dense, *ple, *(q for v in experts.values() for q in v.values())]}
    log("originals copied to RAM")

    # ---- the GPU quantizers must equal quants.py
    w = experts[3]["gate_up"][7, :512].float()
    imp7 = torch.from_numpy(stats.mean_imatrix(3, 7)).cuda()
    for kind, qt in (("q4", QType.Q4_0), ("q3", QType.Q3_0), ("tq1", QType.TQ1_8), ("iq2", QType.IQ2_P)):
        i = imp7 if kind == "iq2" else None
        a = fake_quant(w[None], kind, None if i is None else i[None])[0].cpu().numpy()
        b = quants.dequantize(qt, quants.quantize(qt, w.cpu().numpy(), None if i is None else i.cpu().numpy()), *w.shape)
        log(f"check {kind}: differs from quants.py by {np.abs(a - b).max() / np.abs(b).max():.1e} (relative, max)")
        assert np.abs(a - b).mean() < 1e-3 * np.abs(b).mean()

    imatrix = torch.from_numpy(np.where(stats.counts[..., None] > 0, stats.imatrix_in / np.maximum(stats.counts, 1)[..., None], 1.0)
                               .astype(np.float32))
    state = {"dense": None, "tiers": [None] * 3}

    def apply(v):
        """Bring the model to variant v; returns the relative RMSE per part that was rewritten."""
        err = {}

        def put(dst, src, q, key):
            e = err.setdefault(key, [0.0, 0.0])
            e[0] += float(((q - src) ** 2).sum())
            e[1] += float((src ** 2).sum())
            dst.copy_(q)
        if v[0] != state["dense"]:
            for p in dense + ple:
                o, kind = keep[id(p)], v[0].get(group[id(p)]) if isinstance(v[0], dict) else v[0]
                if kind is None:
                    p.copy_(o)
                    continue
                _, cols = dense_rows_cols(tuple(p.shape))
                P, O = p.view(-1, cols), o.view(-1, cols)
                step = (1 << 28) // cols
                for a in range(0, P.shape[0], step):
                    x = O[a:a + step].cuda().float()[None]
                    put(P[a:a + step], x[0], fake_quant(x, kind)[0], group[id(p)])
            state["dense"] = v[0]
        for t in range(3):
            if v[1 + t] == state["tiers"][t]:
                continue
            for l in range(L):
                ids = np.flatnonzero(tier[l] == t)
                for a in range(0, ids.size, 16):
                    ix = torch.from_numpy(ids[a:a + 16])
                    for part, p in experts[l].items():
                        o = keep[id(p)][ix].cuda().float()
                        if v[1 + t] is None:
                            p[ix.cuda()] = o.to(p.dtype)
                            continue
                        if part == "down":
                            q = fake_quant(o, v[1 + t])
                        else:  # gate and up are separate tensors in the file
                            h = o.shape[1] // 2
                            im = imatrix[l][ix].cuda()
                            q = torch.cat([fake_quant(o[:, :h], v[1 + t], im), fake_quant(o[:, h:], v[1 + t], im)], 1)
                        e = err.setdefault(("hot", "mid", "cold")[t] + " " + part, [0.0, 0.0])
                        e[0] += float(((q - o) ** 2).sum())
                        e[1] += float((o ** 2).sum())
                        p[ix.cuda()] = q.to(p.dtype)
            state["tiers"][t] = v[1 + t]
        return {k: round((a / b) ** 0.5, 4) for k, (a, b) in err.items()}

    K = 256

    def run(docs, batch):
        """Per group: nll [docs, T-1], top-K ids and log-probabilities."""
        out = {}
        for g, d in docs.items():
            res = []
            for a in range(0, len(d), batch):
                ids = torch.tensor(d[a:a + batch]).cuda()
                lg = model(input_ids=ids, use_cache=False).logits[:, :-1]
                for j in range(ids.shape[0]):
                    lp = torch.log_softmax(lg[j].float(), -1)
                    assert torch.isfinite(lp).all()
                    top = lp.topk(K, -1)
                    res.append((-lp.gather(1, ids[j, 1:, None])[:, 0], top.indices, top.values, lp))
                    if ref is not None:
                        r = ref[id(docs)][g][a + j]
                        q = lp.gather(1, r[1])
                        pr, qr = (1 - r[2].exp().sum(1)).clamp(min=1e-9), (1 - q.exp().sum(1)).clamp(min=1e-9)
                        kl = (r[2].exp() * (r[2] - q)).sum(1) + pr * (pr / qr).log()
                        res[-1] = res[-1][:3] + (kl, (top.indices[:, 0] == r[1][:, 0]).float())
                    else:
                        res[-1] = res[-1][:3]
            out[g] = res
        return out

    def summary(out):
        s = {}
        for g in [*out, "all"]:
            rows = [(r, b) for gg in out if g in (gg, "all") for r, b in zip(out[gg], ref[id(docs)][gg])]
            d = torch.cat([r[0] - b[0] for r, b in rows])
            per_doc = torch.stack([(r[0] - b[0]).mean() for r, b in rows])
            s[g] = dict(nll=round(float(torch.cat([r[0] for r, _ in rows]).mean()), 4), dnll=round(float(d.mean()), 4),
                        se=round(float(per_doc.std() / len(rows) ** 0.5), 4), kl=round(float(torch.cat([r[3] for r, _ in rows]).mean()), 4),
                        top1=round(100 * float(torch.cat([r[4] for r, _ in rows]).mean()), 1))
        return s

    def talk():
        res = []
        for q in QUESTIONS:
            p = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + q +
                 "<|im_end|>\n<|im_start|>assistant\n<think></think>")
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=110, do_sample=False)
            res.append(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True))
        return res

    def pack_rows(out):
        b = {}
        for g, d in out.items():
            for i, r in enumerate(d):
                n, ix, v = r[0].cpu().numpy(), r[1][:, :64].cpu().numpy().astype("<i4"), r[2][:, :64].cpu().numpy().astype("<f4")
                b[f"{g}{i}"] = b"".join(struct.pack("<f", n[k]) + ix[k].tobytes() + v[k].tobytes() for k in range(len(n)))
        return b

    # The sign "÷" takes two tokens in some contexts; the packed model was seen to drop the second one.
    probe = {"probe": [tok("84 ÷ 12 = 7, 96 ÷ 8 = 12, 45 ÷ 9 = 5", add_special_tokens=False).input_ids]}
    second = [i - 1 for i, t in enumerate(probe["probe"][0]) if i and tok.convert_ids_to_tokens(t) == "·"]

    ref, result, bins = None, {}, {}
    base = {id(docs): run(docs, 4), id(engine_docs): run(engine_docs, 4)}
    pr = run(probe, 1)
    ref = base
    ref[id(probe)] = pr
    bins["ref"] = pack_rows(base[id(engine_docs)])
    result["ref"] = dict(scores=summary(run(docs, 4)), talk=talk(), divide=[round(float(pr["probe"][0][0][i]), 3) for i in second])
    log("ref", json.dumps(result["ref"], ensure_ascii=False))
    result["noise"] = dict(scores=summary(run(docs, 1)))  # same weights, other batch size: the BF16 rounding floor
    log("noise", json.dumps(result["noise"]["scores"]["all"]))
    for name, v in plan.items():
        t1 = time.time()
        rmse = apply(v)
        t2 = time.time()
        r = dict(recipe=v, rmse=rmse, scores=summary(run(docs, 4)),
                 divide=[round(float(run(probe, 1)["probe"][0][0][i]), 3) for i in second],
                 mib_per_routing=round(sum(s * BPW[(k or "bf16").split("+")[0]] for s, k in zip(share, v[1:])) * 3 * 2**20 / 8 / 2**20, 3))
        if name in ("now", "iq2_search", "mix_all_h", "mix"):
            bins[name] = pack_rows(run(engine_docs, 4))
        if name in TALK:
            r["talk"] = talk()
        result[name] = r
        log(name, f"(quantize {t2 - t1:.0f}s)", json.dumps(r, ensure_ascii=False))
        with open(f"{VOL}/calib/quality{"_" + only[0] if only in (["dense"], ["pack"]) else ""}.json", "w") as f:
            json.dump(result, f, ensure_ascii=False)
        volume.commit()
    return dict(result=result, bins=bins)


@app.local_entrypoint()
def main(engine_ids: str = "", out: str = ".", per_lang: int = 16, n_tok: int = 1024, only: str = ""):
    eng = json.load(open(engine_ids, encoding="utf-8")) if engine_ids else {}
    docs = texts.remote(per_lang, n_tok)
    r = compare.remote(docs, eng, [x for x in only.split(",") if x])
    os.makedirs(out, exist_ok=True)
    json.dump(r["result"], open(os.path.join(out, "quality.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for v, d in r["bins"].items():
        for n, b in d.items():
            with open(os.path.join(out, f"{v}_{n}.bin"), "wb") as f:
                f.write(b)
    print("saved", out)
