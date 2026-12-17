"""Offline importance measurement on a Modal H200 (and optional packing on Modal).

Runs the BF16 model over ~1,000 calibration prompts (Code + EN + JA) and records, per
(layer, expert): routing count, routing-weight sum and imatrix (sum of x^2 of the expert
input); per layer: relative residual update ||h_out - h_in|| / ||h_in||; and the lookup
frequency of every PLE key (by hooking the PLE embedding modules' input ids).
Output is a calib_stats.CalibStats .npz.

  modal run packer/modal_calibrate.py --model-id Qwen/Qwen4-35B-A3B --n-prompts 1000 --out calib.npz
  modal run packer/modal_calibrate.py --do-pack --pack-args "--prune-dead-experts"   # also pack on Modal
  modal run packer/modal_calibrate.py --skip-calibrate --out calib.npz              # pack only, reuse the stats
  modal volume get sub4-store out/model.sub4 .

Optional: a Modal secret named by $SUB4_HF_SECRET (e.g. "huggingface" holding HF_TOKEN)
for gated repos; --prompts-jsonl FILE ({"text": ...} per line) to use your own prompts.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import modal

DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
PACKER_DIR = Path(__file__).resolve().parent
VOL_PATH = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.8", "transformers>=5.27.1", "accelerate", "datasets>=3", "numpy",
                 "safetensors", "huggingface_hub[hf_transfer]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": f"{VOL_PATH}/hf"})
    .add_local_dir(PACKER_DIR, "/root/packer", ignore=["tests", "__pycache__", "*.npz", "*.sub4"])
)
volume = modal.Volume.from_name("sub4-store", create_if_missing=True)
_secret_name = os.environ.get("SUB4_HF_SECRET")
secrets = [modal.Secret.from_name(_secret_name)] if _secret_name else []
app = modal.App("sub4-calibrate", image=image)

# Built-in fallback prompts, used only when a dataset cannot be streamed.
FALLBACK = {
    "code": ["def quicksort(a):\n    if len(a) <= 1:\n        return a\n",
             "#include <vector>\nint main() {\n    std::vector<int> v{3, 1, 2};\n",
             "SELECT user_id, COUNT(*) FROM orders GROUP BY user_id HAVING COUNT(*) > 3;"],
    "en": ["The history of the printing press begins in the fifteenth century,",
           "Explain the difference between TCP and UDP for a beginner."],
    "ja": ["日本の四季について、それぞれの特徴を説明してください。",
           "東京から大阪まで新幹線で移動するときのおすすめの過ごし方は"],
}

DATASETS = {  # (path, config, split, text field); streamed, first N usable rows
    "code": ("parquet", None, "train", "code",  # codeparrot/github-code-clean: ungated, many languages
             {"data_files": [f"hf://datasets/codeparrot/github-code-clean/data/train-{i:05d}-of-00880.parquet"
                             for i in range(4)]}),
    "en": ("wikimedia/wikipedia", "20231101.en", "train", "text", {}),
    "ja": ("wikimedia/wikipedia", "20231101.ja", "train", "text", {}),
}
MIX = {"code": 0.4, "en": 0.3, "ja": 0.3}


def load_prompts(n: int, max_chars: int = 6000, seed: int = 0) -> list[str]:
    import random

    from datasets import load_dataset
    rnd = random.Random(seed)
    out: list[str] = []
    for src, frac in MIX.items():
        want = int(round(n * frac))
        path, cfg, split, field, kw = DATASETS[src]
        got: list[str] = []
        try:
            ds = load_dataset(path, cfg, split=split, streaming=True, **kw).shuffle(seed=seed, buffer_size=10_000)
            for row in ds:
                t = (row.get(field) or "").strip()
                if len(t) >= 200:
                    got.append(t[:max_chars])
                if len(got) >= want:
                    break
        except Exception as e:  # dataset moved / gated / offline
            print(f"[warn] {src}: {path} unavailable ({e!r}); using fallback prompts", flush=True)
        while len(got) < want:
            got.append(rnd.choice(FALLBACK[src]))
        out += got
    rnd.shuffle(out)
    return out[:n]


def _cfg(config, *names, default=None):
    for c in (config, getattr(config, "text_config", None)):
        if c is None:
            continue
        for n in names:
            v = getattr(c, n, None)
            if v is not None:
                return v
    return default


class Collector:
    """Torch forward hooks that accumulate CalibStats on the GPU."""

    ROUTER_RX = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.gate$")
    LAYER_RX = re.compile(r"(?:^|\.)layers\.(\d+)$")

    def __init__(self, model, ple_rx: str):
        import torch
        self.torch = torch
        cfg = model.config
        self.L = int(_cfg(cfg, "num_hidden_layers"))
        self.E = int(_cfg(cfg, "num_experts", "n_routed_experts", "num_local_experts"))
        self.k = int(_cfg(cfg, "num_experts_per_tok", "moe_top_k"))
        self.H = int(_cfg(cfg, "hidden_size"))
        self.norm_topk = bool(_cfg(cfg, "norm_topk_prob", default=True))
        dev = next(model.parameters()).device
        f32 = torch.float32
        self.counts = torch.zeros(self.L, self.E, dtype=torch.int64, device=dev)
        self.gate_sum = torch.zeros(self.L, self.E, dtype=torch.float64, device=dev)
        self.imatrix = torch.zeros(self.L, self.E, self.H, dtype=f32, device=dev)
        self.layer_delta = torch.zeros(self.L, dtype=torch.float64, device=dev)
        self.mask = None  # [T] bool for the current batch
        self.tokens = 0
        self.handles = []
        self.ple_counts = None
        ple_re = re.compile(ple_rx)
        n_router = 0
        for name, m in model.named_modules():
            if "mtp" in name:  # the MTP block is not part of the main stack
                continue
            mr = self.ROUTER_RX.search(name)
            if mr:
                self.handles.append(m.register_forward_hook(self._router_hook(int(mr.group(1)))))
                n_router += 1
                continue
            ml = self.LAYER_RX.search(name)
            if ml and int(ml.group(1)) < self.L:
                self.handles.append(m.register_forward_hook(self._layer_hook(int(ml.group(1))), with_kwargs=True))
                continue
            if isinstance(m, torch.nn.Embedding) and ple_re.match(name + ".weight"):
                if self.ple_counts is None:
                    self.ple_counts = torch.zeros(m.num_embeddings, dtype=torch.int64, device=dev)
                    print(f"[ple] hooking {name} ({m.num_embeddings} rows)", flush=True)
                if m.num_embeddings == self.ple_counts.numel():
                    self.handles.append(m.register_forward_pre_hook(self._ple_hook))
        if n_router == 0:
            raise RuntimeError("no router modules matched layers.N.mlp.gate; adjust Collector.ROUTER_RX")
        print(f"[hooks] routers={n_router} L={self.L} E={self.E} k={self.k} H={self.H}", flush=True)

    def _flat_mask(self, n):
        """Token mask for a flattened tensor of n rows; also handles n = tokens * r
        (hyper-connection streams, PLE n-gram heads) by repeating each token's flag."""
        if self.mask is None or n == 0 or n % self.mask.numel() != 0:
            return None
        r = n // self.mask.numel()
        return self.mask if r == 1 else self.mask.repeat_interleave(r)

    def _router_hook(self, layer):
        def fn(mod, inputs, out):
            torch = self.torch
            x = inputs[0].reshape(-1, self.H)
            logits = out
            if isinstance(out, (tuple, list)):
                logits = next(t for t in out if torch.is_tensor(t) and t.shape[-1] == self.E)
            logits = logits.reshape(-1, self.E).float()
            m = self._flat_mask(x.shape[0])
            if m is not None:
                x, logits = x[m], logits[m]
            probs = torch.softmax(logits, dim=-1)
            w, idx = probs.topk(self.k, dim=-1)
            if self.norm_topk:
                w = w / w.sum(-1, keepdim=True)
            flat = idx.reshape(-1)
            self.counts[layer].index_add_(0, flat, torch.ones_like(flat))
            self.gate_sum[layer].index_add_(0, flat, w.reshape(-1).double())
            x2 = x.float().pow(2)
            for j in range(self.k):
                self.imatrix[layer].index_add_(0, idx[:, j], x2)
        return fn

    def _layer_hook(self, layer):
        def fn(mod, args, kwargs, out):
            torch = self.torch
            h_in = args[0] if args else kwargs.get("hidden_states")
            h_out = out[0] if isinstance(out, (tuple, list)) else out
            if not (torch.is_tensor(h_in) and torch.is_tensor(h_out)) or h_in.shape != h_out.shape:
                return
            a = h_in.reshape(-1, h_in.shape[-1]).float()
            b = h_out.reshape(-1, h_out.shape[-1]).float()
            r = (b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)
            m = self._flat_mask(r.shape[0])
            self.layer_delta[layer] += (r[m] if m is not None else r).double().sum()
        return fn

    def _ple_hook(self, mod, inputs):
        ids = inputs[0].reshape(-1)
        m = self._flat_mask(ids.numel())
        if m is not None:
            ids = ids[m.to(ids.device)]
        ids = ids.to(self.ple_counts.device)  # the n-gram table may live off-GPU
        self.ple_counts += self.torch.bincount(ids.clamp(0, self.ple_counts.numel() - 1),
                                               minlength=self.ple_counts.numel())

    def to_stats(self):
        sys.path.insert(0, "/root/packer")
        from calib_stats import CalibStats
        K = 0 if self.ple_counts is None else self.ple_counts.numel()
        s = CalibStats(self.L, self.E, self.H, K)
        s.counts = self.counts.cpu().numpy()
        s.gate_sum = self.gate_sum.cpu().numpy()
        s.imatrix_in = self.imatrix.cpu().numpy()
        s.layer_delta = self.layer_delta.cpu().numpy()
        if self.ple_counts is not None:
            s.ple_counts = self.ple_counts.cpu().numpy()
        s.tokens = self.tokens
        return s


@app.function(gpu="H200", volumes={VOL_PATH: volume}, timeout=8 * 3600, secrets=secrets, memory=196608)
def calibrate(model_id: str, prompts: list[str] | None, n_prompts: int, max_len: int, batch_size: int,
              out_name: str) -> bytes:
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    sys.path.insert(0, "/root/packer")
    from tensor_map import DEFAULT_RULES
    ple_rx = next(p for p, k in DEFAULT_RULES if k == "PLE")

    t0 = time.time()
    # Prefer a plain tokenizer.json (Qwen4 ships one in tokenizer-compat/) over the repo's tiktoken remote code.
    try:
        tok = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat")
    except Exception as e:
        print(f"[tok] tokenizer-compat unavailable ({e!r}); using the repo root tokenizer", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    archs = getattr(AutoConfig.from_pretrained(model_id), "architectures", None) or []
    loader = (transformers.AutoModelForImageTextToText if any("ConditionalGeneration" in a for a in archs)
              else transformers.AutoModelForCausalLM)
    model = loader.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"[load] {model_id} via {loader.__name__} in {time.time() - t0:.0f}s, "
          f"transformers {transformers.__version__}, cuda alloc {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
          flush=True)
    # Run the decoder stack only: the 248k-vocab LM head is not needed for routing statistics.
    body = getattr(model, "model", model)
    volume.commit()  # persist the HF cache

    prompts = prompts or load_prompts(n_prompts)
    col = Collector(model, ple_rx)
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len).to("cuda")
            col.mask = enc["attention_mask"].reshape(-1).bool()
            col.tokens += int(col.mask.sum())
            body(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            if (i // batch_size) % 20 == 0:
                print(f"[calib] {i + batch_size}/{len(prompts)} prompts, {col.tokens} tokens, "
                      f"{time.time() - t0:.0f}s", flush=True)
    stats = col.to_stats()
    os.makedirs(f"{VOL_PATH}/calib", exist_ok=True)
    path = f"{VOL_PATH}/calib/{out_name}"
    stats.save(path)
    volume.commit()
    dead = int((stats.counts == 0).sum())
    print(f"[done] tokens={stats.tokens} dead_experts={dead}/{stats.counts.size} -> {path}", flush=True)
    with open(path, "rb") as f:
        return f.read()


@app.function(volumes={VOL_PATH: volume}, timeout=12 * 3600, secrets=secrets, cpu=16, memory=131072,
              ephemeral_disk=600 * 1024)
def pack(model_id: str, stats_name: str, out_name: str, extra_args: list[str]) -> str:
    import shutil

    from huggingface_hub import snapshot_download
    sys.path.insert(0, "/root/packer")
    import pack_sub4
    t0 = time.time()
    model_dir = snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"])
    print(f"[pack] snapshot ready in {time.time() - t0:.0f}s: {model_dir}", flush=True)
    # The writer seeks around a pre-sized file: write it on local disk, then copy to the volume.
    local = f"/tmp/sub4out/{out_name}"
    os.makedirs(os.path.dirname(local), exist_ok=True)
    rc = pack_sub4.main([model_dir, "--out", local, "--stats", f"{VOL_PATH}/calib/{stats_name}", *extra_args])
    if rc:
        raise RuntimeError(f"pack_sub4 exited with {rc}")
    os.makedirs(f"{VOL_PATH}/out", exist_ok=True)
    out = f"{VOL_PATH}/out/{out_name}"
    t1 = time.time()
    for src, dst in ((local, out), (local + ".index.json", out + ".index.json")):
        shutil.copyfile(src, dst)
    volume.commit()
    print(f"[pack] copied to the volume in {time.time() - t1:.0f}s; total {time.time() - t0:.0f}s -> {out} "
          f"({os.path.getsize(out) / 2**30:.2f} GiB)", flush=True)
    return out


@app.function(volumes={VOL_PATH: volume}, timeout=3 * 3600, secrets=secrets, cpu=8, memory=65536)
def verify(out_name: str = "model.sub4", model_id: str = DEFAULT_MODEL) -> dict:
    """Check a packed file on the volume: every chunk's CRC32, plus spot checks against the BF16 source
    (experts of each tier, both halves of a fused gate_up, dense tensors, int64 buffers, PLE rows across
    shard boundaries and the hot copy of PLE rows).

      modal run packer/modal_calibrate.py::verify --out-name model.sub4
    """
    import numpy as np
    from huggingface_hub import snapshot_download
    sys.path.insert(0, "/root/packer")
    import quants
    from pack_sub4 import ple_block
    from safetensors_np import SafeTensors
    from sub4_format import Flag, Kind, Proj, QType, Sub4Reader

    def rel(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-12))

    t0 = time.time()
    r = Sub4Reader(f"{VOL_PATH}/out/{out_name}")
    st = SafeTensors(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))
    names = r.meta["chunk_names"]
    res: dict = {"chunks": len(r.chunks), "file_gib": r.header.file_bytes / 2**30}
    n_crc = 0
    for c in r.chunks:
        if c.bytes:  # includes the 11 GB PLE_COLD chunk (the container has 64 GB)
            r.read_chunk(c, verify=True)
            n_crc += 1
    res["crc_ok_chunks"] = n_crc
    print(f"[verify] CRC of {n_crc} chunks ok ({time.time() - t0:.0f}s)", flush=True)

    errs = {}
    lm = "model.language_model.layers"
    for c in r.find(Kind.EXPERT):
        if c.flags & Flag.PRUNED or not (c.layer in (0, 20, 39) and c.expert in (0, 77, 255)):
            continue
        src = st.get_f32(f"{lm}.{c.layer}.mlp.experts.{'down' if c.proj == Proj.DOWN else 'gate_up'}_proj")[c.expert]
        ref = src[512:] if c.proj == Proj.UP else (src[:512] if c.proj == Proj.GATE else src)
        got = quants.restore(c.qtype, c.flags, r.read_chunk(c), c.rows, c.cols)
        errs.setdefault(QType.NAMES[c.qtype], []).append(rel(got, ref))
    res["expert_rel_rmse"] = {k: [round(min(v), 4), round(max(v), 4), len(v)] for k, v in errs.items()}

    by_name = {names[c.tensor_id]: c for c in r.chunks}
    dense = {}
    for n in ("model.language_model.embed_tokens.weight", "lm_head.weight", f"{lm}.3.self_attn.q_proj.weight",
              f"{lm}.0.linear_attn.in_proj_qkv.weight", f"{lm}.5.mlp.gate.weight", "mtp.layers.0.mlp.experts.down_proj"):
        c = by_name[n]
        got = quants.restore(c.qtype, c.flags, r.read_chunk(c), c.rows, c.cols)
        dense[n] = [QType.NAMES[c.qtype], round(rel(got, st.get_f32(n).reshape(c.rows, c.cols)), 4)]
    res["dense_rel_rmse"] = dense
    i64 = {}
    for n, c in by_name.items():
        if c.qtype == QType.I64:
            i64[n.rsplit(".", 1)[-1]] = bool(np.array_equal(np.frombuffer(r.read_chunk(c), "<i8"),
                                                            np.asarray(st.raw(n)).reshape(-1)))
    res["i64_exact"] = i64

    p = r.meta["ple"]
    ple = dict(mode=p["mode"], parts=[], rows=p["rows"])
    b = 0
    for n in p["tensors"]:
        k = st.tensors[n].shape[0]
        ple["parts"].append((n, b, b + k))
        b += k
    (cold,) = r.find(Kind.PLE_COLD)
    (hot,) = r.find(Kind.PLE_HOT)
    (idx,) = r.find(Kind.PLE_HOT_INDEX)
    rb = r.header.ple_row_bytes
    edge = ple["parts"][1][1]
    ple_err = []
    with open(r.path, "rb") as f:
        def cold_row(k):
            f.seek(cold.offset + k * rb)
            return f.read(rb)
        for k in (0, edge - 1, edge, p["rows"] // 2, p["rows"] - 1):
            got = quants.dequantize(cold.qtype, cold_row(k), 1, cold.cols)[0]
            ple_err.append(round(rel(got, ple_block(st, ple, k, k + 1)[0]), 4))
        keys = np.frombuffer(r.read_chunk(idx), np.uint32)
        hot_b = r.read_chunk(hot)
        same = all(hot_b[j * rb:(j + 1) * rb] == cold_row(int(keys[j])) for j in (0, keys.size // 2, keys.size - 1))
    res["ple"] = dict(rows=p["rows"], hot_rows=int(keys.size), cold_rel_rmse=ple_err, hot_equals_cold=same,
                      hot_keys_sorted=bool(np.all(np.diff(keys.astype(np.int64)) > 0)))
    res["seconds"] = round(time.time() - t0)
    print("[verify] " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def main(model_id: str = DEFAULT_MODEL, n_prompts: int = 1000, max_len: int = 2048, batch_size: int = 4,
         prompts_jsonl: str = "", out: str = "calib.npz", do_pack: bool = False, pack_args: str = "",
         sub4_name: str = "model.sub4", skip_calibrate: bool = False):
    if skip_calibrate:  # reuse /vol/calib/<out> from an earlier run
        do_pack = True
    else:
        prompts = None
        if prompts_jsonl:
            with open(prompts_jsonl, encoding="utf-8") as f:
                prompts = [json.loads(line)["text"] for line in f if line.strip()][:n_prompts]
        data = calibrate.remote(model_id, prompts, n_prompts, max_len, batch_size, os.path.basename(out))
        with open(out, "wb") as f:
            f.write(data)
        print(f"saved {out} ({len(data) / 2**20:.1f} MiB)")
    if do_pack:
        path = pack.remote(model_id, os.path.basename(out), sub4_name, pack_args.split())
        print(f"packed on Modal: {path}  (download: modal volume get sub4-store out/{sub4_name} .)")
