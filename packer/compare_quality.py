"""Measure what quantization costs in quality, against the original BF16 model, on a Modal H200.

The original scores a set of texts that were not used for calibration. Its weights are then replaced in place by
what each recipe would give back after quantize + dequantize, and the same texts are scored again. This separates
the contribution of every part (dense, PLE, expert tiers) and tries other recipes without packing a file.

  modal run packer/compare_quality.py --engine-ids ids.json --out DIR

  modal run packer/compare_quality.py --only dense --out DIR        # which dense tensors matter, and 8-bit what-ifs
  modal run packer/compare_quality.py --only gptq --engine-ids ids.json --out DIR   # GPTQ error feedback (gptq.py)

Kinds with "+g" are quantized with GPTQ: the input covariance of every expert (weighted by its routing weight) and of
every dense nn.Linear is measured here on --n-cal chunks of 2,048 calibration tokens, 4 expert layers at a time.

  modal run packer/compare_quality.py --emit g_dense,g_gdn8_head8 --engine-ids ids.json --out DIR   # also save the chunks GPTQ wrote
  modal run packer/compare_quality.py::patch --emit g_dense --base model-v3.sub4 --out model-v2.sub4   # and pack them

  modal run packer/compare_quality.py --edge --engine-ids ids.json --out DIR   # which cold experts deserve 3 bits (see upgrade())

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
             "In two sentences, why is the sky blue?",
             "日本で一番高い山の名前と標高を、一文で答えてください。"]


# Short questions with the strings one of which a right answer contains (commas are dropped from the answer).
FACTS = [
    ("日本で一番高い山の名前と標高を、一文で答えてください。", "3776"), ("日本で一番大きい湖は？", "琵琶湖"),
    ("日本で一番長い川は？", "信濃川"), ("日本の首都はどこ？", "東京"), ("水の化学式は？", "H2O", "H₂O"),
    ("光の速さは秒速およそ何万km？数字で。", "30万", "299792"), ("『吾輩は猫である』の作者は？", "夏目漱石"),
    ("『源氏物語』の作者は？", "紫式部"), ("鎌倉幕府を開いた人は？", "源頼朝"), ("江戸幕府の初代将軍は？", "徳川家康"),
    ("関ヶ原の戦いは西暦何年？", "1600"), ("第二次世界大戦が終わったのは西暦何年？", "1945"),
    ("明治維新で明治に改元されたのは西暦何年？", "1868"), ("世界で一番高い山は？", "エベレスト"),
    ("フランスの首都は？", "パリ"), ("オーストラリアの首都は？", "キャンベラ"), ("カナダの首都は？", "オタワ"),
    ("金の元素記号は？", "Au"), ("鉄の元素記号は？", "Fe"), ("太陽系で一番大きい惑星は？", "木星"),
    ("人間の染色体は全部で何本？", "46"), ("日本の都道府県の数は？", "47"), ("北海道の道庁所在地は？", "札幌"),
    ("愛知県の県庁所在地は？", "名古屋"), ("円周率を小数第4位まで。", "3.1415", "3.1416"),
    ("What is the capital of Australia?", "Canberra"), ("Who wrote Romeo and Juliet?", "Shakespeare"),
    ("What is the chemical symbol for sodium?", "Na"), ("In which year did the Titanic sink?", "1912"),
    ("Who painted the Mona Lisa?", "Vinci"), ("What is the largest ocean on Earth?", "Pacific"),
    ("How tall is Mount Everest in meters?", "8848", "8849"), ("What is the square root of 144?", "12"),
    ("In which year did humans first land on the Moon?", "1969"), ("What is the smallest prime number?", "2", "two"),
    ("Which planet is known as the Red Planet?", "Mars"), ("Who developed the theory of general relativity?", "Einstein"),
    ("What is the capital of Brazil?", "Bras"), ("How many bones are in the adult human body?", "206"),
    ("What is the boiling point of water at sea level in Celsius?", "100"),
    ("In which year did the Berlin Wall fall?", "1989"), ("What gas do plants absorb for photosynthesis?", "carbon dioxide", "CO2", "CO₂"),
    ("What is 17 times 23?", "391"), ("Who was the first President of the United States?", "Washington"),
    ("What is the longest river in South America?", "Amazon"), ("What is the atomic number of carbon?", "6", "six"),
    ("Which language has the keyword 'elif'?", "Python"), ("What does CPU stand for?", "central processing unit"),
]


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


def fq_iq2(w, imp=None, search=False, want_pal=False):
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
    if want_pal:
        return pal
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
    """kind: q8 | q6 | q4 | q3 | iq2 | tq1, then optional "+s" (search) and "+h" (Hadamard rotation of the input side).
    "+g" (GPTQ) is applied by compare() where the input covariance is known; here it falls back to plain rounding."""
    name, *opt = kind.split("+")
    s = "s" in opt
    if "h" in opt and (w.shape[-1] & (w.shape[-1] - 1)) == 0:
        return hadamard(fake_quant(hadamard(w), "+".join([name] + ["s"] * s)))
    if name in ("q8", "q6", "q4", "q3"):
        return fq_int(w, {"q8": 128, "q6": 32, "q4": 8, "q3": 4}[name], imp if s else None, s)
    if name == "tq1":
        return fq_tq1(w, imp if s else None, s)
    return fq_iq2(w, imp, s)


BPW = {"q8": 8.5, "q6": 6.5, "q4": 4.5, "q3": 3.5, "iq2": 2.1875, "tq1": 1.8125, "bf16": 16}


def gptq_kind(w, H, n, kind, sink=None):
    """GPTQ for w [E, rows, cols] with input covariance H [E, cols, cols] (token counts n [E] or None).
    sink: a list that gets the .sub4 chunk bytes of each of the E matrices."""
    import gptq
    name, *opt = kind.split("+")
    s, rot = "s" in opt, "h" in opt and (w.shape[-1] & (w.shape[-1] - 1)) == 0
    if rot:  # weights W H see inputs H x: covariance H S H
        w, H = hadamard(w), hadamard(hadamard(H).mT).mT
    pal = fq_iq2(w, None, s, want_pal=True) if name == "iq2" else None
    q = gptq.gptq(w, H, name + "+s" * s, n, pal, want_codes=sink is not None)
    if sink is not None:
        q, parts = q
        sink.extend(gptq.encode(parts))
    return hadamard(q) if rot else q


def has_g(kind):
    return kind is not None and "g" in kind.split("+")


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
G = ("q4+s+h+g", "q3+s+h+g", "iq2+s+h+g")
# Fourth set (--only gptq): GPTQ on the experts, then what the dense tensors and the head add. The experts are quantized
# once (the first "g" entry) and kept for the entries after it, which only change dense tensors.
GPTQ_VARIANTS = {
    "mix_all_h": (MIX, "q4+s+h", "q3+s+h", "iq2+h"),                          # the v3 pack, for reference
    "g": (MIX, *G),                                                            # same sizes as v3
    "g_dense": (MIX | {"gdn": "q4+s+g", "lm_head": "q4+s+g"}, *G),             # same sizes as v3
    "g_head6": (MIX | {"gdn": "q4+s+g", "lm_head": "q6+s+g"}, *G),             # lm_head +121 MiB
    "g_head8": (MIX | {"gdn": "q4+s+g", "lm_head": "q8+g"}, *G),               # lm_head +242 MiB
    "g_gdn8_head8": (MIX | {"gdn": "q8+g", "lm_head": "q8+g"}, *G),            # + GDN +0.5 GiB
    "g_all8": ({g: "q8+g" for g in GROUPS} | {"ple": "q4", "embed": "q8"}, *G),  # dense upper bound
}
TALK = ("g", "g_dense", "g_head8", "g_gdn8_head8", "mix", "mix_all_h", "q8_now", "q8_cold_q3", "q8_iq2_h", "ref", "now", "dense_only", "search", "iq2_search", "iq2_search_h", "cold_q3_search", "all_q4")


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


@app.function(gpu="H200", volumes={VOL: volume}, timeout=4 * 3600, memory=250000, cpu=8)
def compare(docs: dict, engine_docs: dict, only: list[str], n_cal: int = 128, emit: str = "", pick_docs: dict | None = None) -> dict:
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
    sets = {"dense": DENSE_VARIANTS, "pack": PACK_VARIANTS, "gptq": GPTQ_VARIANTS}
    plan = sets[only[0]] if len(only) == 1 and only[0] in sets else {k: x for k, x in VARIANTS.items() if not only or k in only}
    edge = pick_docs is not None
    if edge:
        plan = {"g_dense": GPTQ_VARIANTS["g_dense"]}
    elif emit:
        plan = {k: GPTQ_VARIANTS[k] for k in ("mix_all_h", *emit.split(","))}
    alt, ablob = {}, {}  # edge: the cold experts of each layer in Q3_0 (expert ids, {part: values}) and their chunks
    pname, blob, dblob = {}, {}, {}  # parameter names; chunk name -> bytes GPTQ wrote (experts, dense tensors)
    for n, p in model.named_parameters():
        pname[id(p)] = n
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

    # ---- inputs for GPTQ: calibration text cut into chunks of 2,048 tokens
    need_dense = any(isinstance(v[0], dict) and any(has_g(k) for k in v[0].values()) for v in plan.values())
    need_experts = any(has_g(k) for v in plan.values() for k in v[1:])
    cal = []
    if need_dense or need_experts:
        from modal_calibrate import load_prompts
        stream = [i for p in load_prompts(max(3 * n_cal, 64)) for i in tok(p, add_special_tokens=False).input_ids + [tok.eos_token_id]]
        cal = [stream[a:a + 2048] for a in range(0, len(stream) - 2047, 2048)][:n_cal]
        log(f"GPTQ calibration: {len(cal)} chunks of 2048 tokens")

    def feed():
        for a in range(0, len(cal), 4):
            model(input_ids=torch.tensor(cal[a:a + 4]).cuda(), use_cache=False)

    linear = {id(m.weight): m for m in model.modules() if isinstance(m, torch.nn.Linear)}
    dH = {}
    if need_dense:  # on the original weights, all dense nn.Linear at once
        hooks = []
        for p in dense:
            m = linear.get(id(p))
            if m is None:
                continue
            dH[id(p)] = torch.zeros(m.in_features, m.in_features, device="cuda")

            def hk(mod, args, H=dH[id(p)]):
                x = args[0].reshape(-1, args[0].shape[-1]).float()
                H.addmm_(x.mT, x)
            hooks.append(m.register_forward_pre_hook(hk))
        log(f"dense covariances: {len(dH)} nn.Linear, {sum(h.numel() for h in dH.values()) * 4 / 2**30:.1f} GiB")
        feed()
        for h in hooks:
            h.remove()
        dH = {k: h.cpu() for k, h in dH.items()}  # 27 GiB: kept in RAM, brought to the GPU one tensor at a time
        torch.cuda.empty_cache()
        log("dense covariances measured")

    expert_mod = {}
    for m in model.modules():
        for l, v in experts.items():
            if getattr(m, "gate_up_proj", None) is v["gate_up"]:
                expert_mod[l] = m

    def collect(layers):
        """Per expert of these layers: sum of w^2 x x^T for its gate/up input and its down input, and token counts."""
        acc, hooks = {}, []
        for l in layers:
            m = expert_mod[l]
            Eh, I2, C = m.gate_up_proj.shape
            acc[l] = (torch.zeros(Eh, C, C, device="cuda"), torch.zeros(Eh, I2 // 2, I2 // 2, device="cuda"),
                      torch.zeros(Eh, device="cuda"))

            def hk(mod, args, kwargs, l=l):
                a = list(args) + [kwargs[k] for k in ("hidden_states", "top_k_index", "top_k_weights") if k in kwargs]
                hs, idx, wt = a[0].reshape(-1, a[0].shape[-1]).float(), a[1], a[2]
                Hg, Hd, n = acc[l]
                K = idx.shape[-1]
                flat, ww = idx.reshape(-1), wt.reshape(-1).float()
                tok_of = torch.arange(hs.shape[0], device=hs.device).repeat_interleave(K)
                order = flat.argsort()
                cnt = torch.bincount(flat, minlength=Hg.shape[0] + 1).tolist()
                at = 0
                for e, c in enumerate(cnt):
                    sel, at = order[at:at + c], at + c
                    if c == 0 or e >= Hg.shape[0]:
                        continue
                    x, w_ = hs[tok_of[sel]], ww[sel, None]
                    xw = x * w_
                    Hg[e].addmm_(xw.mT, xw)
                    g, u = (x @ mod.gate_up_proj[e].float().mT).chunk(2, -1)
                    h = mod.act_fn(g) * u * w_
                    Hd[e].addmm_(h.mT, h)
                    n[e] += c
            hooks.append(expert_mod[l].register_forward_pre_hook(hk, with_kwargs=True))
        feed()
        for h in hooks:
            h.remove()
        return acc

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
            dblob.clear()
            for p in dense + ple:
                o, kind = keep[id(p)], v[0].get(group[id(p)]) if isinstance(v[0], dict) else v[0]
                if kind is None:
                    p.copy_(o)
                    continue
                _, cols = dense_rows_cols(tuple(p.shape))
                P, O = p.view(-1, cols), o.view(-1, cols)
                step = (1 << 28) // cols
                sink = [] if emit or edge else None
                for a in range(0, P.shape[0], step):
                    x = O[a:a + step].cuda().float()[None]
                    if has_g(kind) and id(p) in dH:
                        q = gptq_kind(x, dH[id(p)].cuda()[None], None, kind.replace("+g", ""), sink)
                    else:
                        q = fake_quant(x, kind)
                    put(P[a:a + step], x[0], q[0], group[id(p)])
                if sink:
                    dblob[pname[id(p)]] = b"".join(sink)
            state["dense"] = v[0]
        gt = [t for t in range(3) if v[1 + t] != state["tiers"][t] and has_g(v[1 + t])]
        for g0 in range(0, L, 4) if gt else ():  # GPTQ, 4 layers at a time (17 GiB): later ones see earlier ones quantized
            layers = range(g0, min(g0 + 4, L))
            acc = collect(layers)
            for l in layers:
                Hg, Hd, n = acc[l]
                for t in gt:
                    ids = np.flatnonzero(tier[l] == t)
                    for a in range(0, ids.size, 16):
                        ix = torch.from_numpy(ids[a:a + 16])
                        ic = ix.cuda()
                        for part, p in experts[l].items():
                            o = keep[id(p)][ix].cuda().float()
                            kind = v[1 + t].replace("+g", "")
                            jobs = [("down", o, Hd)] if part == "down" else [(nm, x, Hg) for nm, x in zip(("gate", "up"), o.chunk(2, 1))]
                            out = []
                            for nm, x, Hx in jobs:
                                sink = [] if emit or edge else None
                                out.append(gptq_kind(x, Hx[ic], n[ic], kind, sink))
                                if emit or edge:
                                    blob.update({f"L{l}.E{int(e)}.{nm}": b for e, b in zip(ix, sink)})
                            q = torch.cat(out, 1)
                            e = err.setdefault(("hot", "mid", "cold")[t] + " " + part, [0.0, 0.0])
                            e[0] += float(((q - o) ** 2).sum())
                            e[1] += float((o ** 2).sum())
                            p[ic] = q.to(p.dtype)
                            if edge and t == 2:
                                out = []
                                for nm, x, Hx in jobs:
                                    sink = []
                                    out.append(gptq_kind(x, Hx[ic], n[ic], "q3+s+h", sink))
                                    ablob.update({f"L{l}.E{int(e)}.{nm}": b for e, b in zip(ix, sink)})
                                alt.setdefault(l, (ids, {}))[1].setdefault(part, []).append(torch.cat(out, 1).to(p.dtype).cpu())
            log(f"GPTQ layers {g0}-{layers[-1]} done, tokens per expert median {float(acc[g0][2].median()):.0f}")
            del acc
            torch.cuda.empty_cache()
        for t in gt:
            state["tiers"][t] = v[1 + t]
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

    def summary(out, docs=docs):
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

    def facts():
        """Share of short factual questions whose greedy answer contains an accepted string, and the failures."""
        bad = []
        for q, *ok in FACTS:
            p = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + q +
                 "<|im_end|>\n<|im_start|>assistant\n<think></think>")
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=40, do_sample=False)
            a = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
            if not any(x.lower() in a.replace(",", "").lower() for x in ok):
                bad.append([q, a])
        return dict(right=len(FACTS) - len(bad), of=len(FACTS), wrong=bad)

    def upgrade(chosen, score_docs, extra=False):
        """Scores the model with the chosen cold experts ([L, E] mask) in Q3_0 instead of IQ2_P, then puts them back."""
        saved = []
        for l in np.flatnonzero(chosen.any(1)):
            ids, parts = alt[int(l)]
            sel = np.flatnonzero(chosen[l][ids])
            ix = torch.from_numpy(ids[sel]).cuda()
            for part, p in experts[int(l)].items():
                saved.append((p, ix, p[ix].cpu()))
                p[ix] = torch.cat(parts[part])[torch.from_numpy(sel)].cuda()
        r = dict(scores=summary(run(score_docs, 4), score_docs))
        if extra:
            r |= dict(facts=facts(), talk=talk())
        for p, ix, o in saved:
            p[ix] = o.cuda()
        hit = float(stats.counts[chosen].sum() / stats.counts.sum())
        per = 3 * 512 * 2048 * (BPW["q3"] - BPW["iq2"]) / 8 / 2**20
        return r | dict(experts=int(chosen.sum()), gib=round(int(chosen.sum()) * per / 1024, 3), share_of_routings=round(hit, 4),
                        mib_per_routing=round(sum(s * BPW[k] for s, k in zip(share, ("q4", "q3", "iq2"))) * 3 / 8 + hit * per, 3))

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
    if edge:
        base[id(pick_docs)] = run(pick_docs, 4)
    pr = run(probe, 1)
    ref = base
    ref[id(probe)] = pr
    bins["ref"] = pack_rows(base[id(engine_docs)])
    result["ref"] = dict(scores=summary(run(docs, 4)), talk=talk(), divide=[round(float(pr["probe"][0][0][i]), 3) for i in second])
    if emit or edge:
        result["ref"]["facts"] = facts()
    log("ref", json.dumps(result["ref"], ensure_ascii=False))
    result["noise"] = dict(scores=summary(run(docs, 1)))  # same weights, other batch size: the BF16 rounding floor
    log("noise", json.dumps(result["noise"]["scores"]["all"]))
    for name, v in plan.items():
        t1 = time.time()
        rmse = apply(v)
        t2 = time.time()
        r = dict(recipe=v, rmse=rmse, scores=summary(run(docs, 4)),
                 divide=[round(float(run(probe, 1)["probe"][0][0][i]), 3) for i in second],
                 dense_gib=round(sum(p.numel() * BPW[((v[0].get(group[id(p)]) if isinstance(v[0], dict) else v[0]) or "bf16").split("+")[0]]
                                     for p in dense + ple) / 8 / 2**30, 3),
                 mib_per_routing=round(sum(s * BPW[(k or "bf16").split("+")[0]] for s, k in zip(share, v[1:])) * 3 * 2**20 / 8 / 2**20, 3))
        if name in ("now", "iq2_search", "mix_all_h", "mix") or name.startswith("g"):
            bins[name] = pack_rows(run(engine_docs, 4))
        if name in TALK:
            r["talk"] = talk()
        if emit:
            r["facts"] = facts()
            if name != "mix_all_h":
                at, index = 0, {}
                with open(f"{VOL}/out/gptq-{name}.bin", "wb") as f:
                    for k, b in {**blob, **dblob}.items():
                        index[k] = [at, len(b)]
                        at += f.write(b)
                json.dump(index, open(f"{VOL}/out/gptq-{name}.json", "w"))
                log(f"{name}: wrote {len(index)} chunks, {at / 2**30:.2f} GiB of GPTQ payload")
        result[name] = r
        log(name, f"(quantize {t2 - t1:.0f}s)", json.dumps(r, ensure_ascii=False))
        with open(f"{VOL}/calib/quality{"_edge" if edge else "_emit" if emit else "_" + only[0] if len(only) == 1 and only[0] in sets else ""}.json", "w") as f:
            json.dump(result, f, ensure_ascii=False)
        volume.commit()
    if edge:
        def save():
            json.dump(result, open(f"{VOL}/calib/quality_edge.json", "w"), ensure_ascii=False)
            volume.commit()
        for nm, parts in (("edge_base", {**blob, **dblob}), ("edge_q3", ablob)):
            at, index = 0, {}
            with open(f"{VOL}/out/gptq-{nm}.bin", "wb") as f:
                for k, b in parts.items():
                    index[k] = [at, len(b)]
                    at += f.write(b)
            json.dump(index, open(f"{VOL}/out/gptq-{nm}.json", "w"))
            log(f"{nm}: {len(index)} chunks, {at / 2**30:.2f} GiB")
        volume.commit()
        cold = tier == 2

        def layers_mask(ls):
            m = np.zeros((L, E), bool)
            m[list(ls)] = True
            return m & cold
        # One layer at a time, on texts that are used for nothing else, so that the choice below is not fitted to the test.
        none = summary(run(pick_docs, 4), pick_docs)["all"]
        scan = {l: upgrade(layers_mask([l]), pick_docs) for l in range(L)}
        gain = {l: none["kl"] - x["scores"]["all"]["kl"] for l, x in scan.items()}
        rank = sorted(gain, key=lambda l: -gain[l])
        result["scan"] = dict(none=none, kl_gain=gain, dnll={l: x["scores"]["all"]["dnll"] for l, x in scan.items()}, rank=rank)
        log("scan", json.dumps(result["scan"]))
        save()
        by_score = np.full((L, E), False)
        for le in order[n_hot + n_mid:][:int(layers_mask([0, 1, 2, 37, 38, 39]).sum())]:
            by_score[le] = True
        sets_ = {"none": layers_mask([]), "edge6": layers_mask([0, 1, 2, 37, 38, 39]), "first6": layers_mask(range(6)), "last6": layers_mask(range(34, 40)),
                 "best6": layers_mask(rank[:6]), "best7": layers_mask(rank[:7]), "important6": by_score, "best13": layers_mask(rank[:13]), "all": cold}
        for k, m in sets_.items():
            result[k] = upgrade(m, docs, extra=True)
            log(k, json.dumps(result[k], ensure_ascii=False))
            save()
    return dict(result=result, bins=bins)


def write_index(base: str, out: str, chunks) -> None:
    """<out>.index.json (fetch_sub4.py checks the download against it): the index of `base` with the CRCs of `chunks`."""
    ix = json.load(open(f"{VOL}/out/{base}.index.json", encoding="utf-8"))
    by = {c.offset: c for c in chunks if c.bytes}
    for e in ix["chunks"]:
        if e["bytes"]:
            c = by[e["offset"]]
            assert (c.bytes, c.raw_bytes) == (e["bytes"], e["raw_bytes"]), e
            e["crc32"] = c.crc32
    with open(f"{VOL}/out/{out}.index.json", "w", encoding="utf-8") as f:
        json.dump(ix, f, ensure_ascii=False)


@app.function(volumes={VOL: volume}, timeout=1800, memory=8192)
def reindex(base: str, out: str) -> None:
    """Write the index of a pack that patch() made before it wrote one itself."""
    from sub4_format import Sub4Reader
    r = Sub4Reader(f"{VOL}/out/{out}")
    assert r.header.file_bytes == json.load(open(f"{VOL}/out/{base}.index.json", encoding="utf-8"))["file_bytes"]
    write_index(base, out, r.chunks)
    volume.commit()
    print("indexed", out, flush=True)


@app.function(volumes={VOL: volume}, timeout=3 * 3600, cpu=8, memory=32768, ephemeral_disk=600 * 1024)
def patch(emit: str, base: str, out: str) -> str:
    """Write the chunks of a compare(emit=...) run into a copy of the pack `base`, whose recipe must be the same
    (formats and sizes are checked): GPTQ changes codes and scales only."""
    import shutil

    from sub4_format import Kind, QType, Sub4Reader, crc32
    src, tmp = f"{VOL}/out/{base}", f"/tmp/{out}"
    index = json.load(open(f"{VOL}/out/gptq-{emit}.json"))
    shutil.copyfile(src, tmp)
    r = Sub4Reader(tmp)
    by = {c.name: c for c in r.chunks}
    missing = [k for k in index if k not in by]
    assert not missing, f"not in the pack: {missing[:5]}"
    v = GPTQ_VARIANTS[emit]
    qn = {QType.Q8_0: "q8", QType.Q4_0: "q4", QType.Q3_0: "q3", QType.IQ2_P: "iq2"}
    # a size alone would not catch a wrong tensor: every expert, and every dense group with +g, must be covered
    need = {c.name for c in r.chunks if c.kind == Kind.EXPERT}
    need |= {c.name for c in r.chunks if c.kind != Kind.MTP and c.qtype in qn and c.kind != Kind.EXPERT
             and any(has_g(k) and re.search(GROUPS[g], c.name) for g, k in v[0].items())}
    assert need == set(index), f"coverage differs: {sorted(need ^ set(index))[:8]}"
    with open(tmp, "r+b") as f, open(f"{VOL}/out/gptq-{emit}.bin", "rb") as b:
        for k, (at, size) in index.items():
            c = by[k]
            assert size == c.raw_bytes, (k, size, c.raw_bytes)
            b.seek(at)
            data = b.read(size)
            c.crc32 = crc32(data)
            f.seek(c.offset)
            f.write(data)
        meta = json.dumps({**r.meta, "gptq": dict(variant=emit, recipe=v, base=base)}, ensure_ascii=False).encode("utf-8")
        assert r.header.meta_offset + len(meta) <= min(c.offset for c in r.chunks if c.bytes), "no room for the metadata"
        r.header.meta_bytes = len(meta)
        f.seek(r.header.meta_offset)
        f.write(meta)
        f.seek(r.header.chunk_table_offset)
        f.write(b"".join(c.pack() for c in r.chunks))
        f.seek(0)
        f.write(r.header.pack())
    shutil.copyfile(tmp, f"{VOL}/out/{out}")
    write_index(base, out, r.chunks)
    volume.commit()
    print(f"patched {len(index)} of {len(r.chunks)} chunks -> {out}", flush=True)
    return out


@app.local_entrypoint()
def main(engine_ids: str = "", out: str = ".", per_lang: int = 16, n_tok: int = 1024, only: str = "", n_cal: int = 128,
         emit: str = "", edge: bool = False):
    eng = json.load(open(engine_ids, encoding="utf-8")) if engine_ids else {}
    docs = texts.remote(per_lang * (1 + edge), n_tok)
    pick = {k: v[per_lang:] for k, v in docs.items()} if edge else None
    docs = {k: v[:per_lang] for k, v in docs.items()}
    r = compare.remote(docs, eng, [x for x in only.split(",") if x], n_cal, emit, pick)
    os.makedirs(out, exist_ok=True)
    json.dump(r["result"], open(os.path.join(out, "quality.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for v, d in r["bins"].items():
        for n, b in d.items():
            with open(os.path.join(out, f"{v}_{n}.bin"), "wb") as f:
                f.write(b)
    print("saved", out)
