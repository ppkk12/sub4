"""Map HF tensor names to Sub4 roles.

The defaults cover Qwen-MoE style names (`model.layers.N...`) and the multimodal
Qwen4-35B-A3B checkpoint (`model.language_model.layers.N...`, fused 3-D experts without a
`.weight` suffix, a row-sharded N-gram PLE table `...ngram_embedding.shard_K.weight`, `mtp.*`,
and a vision tower `model.visual.*` that the text engine does not use: kind SKIP).
Override with `--tensor-map my_map.json` (a list of [regex, kind] pairs tried before the defaults).
Regex groups: (?P<layer>), (?P<expert>), (?P<proj>) are read when present; otherwise the layer
is taken from a `layers.N.` component (except for MTP, whose layers are its own).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from sub4_format import SUB4_NONE, Kind, Proj

_P = r"^(?:model\.)?(?:language_model\.)?"  # optional prefix of the decoder stack

# kind name "EXPERT_FUSED": a 3-D tensor [n_experts, out, in] holding every expert of a layer.
# kind name "SKIP": not written (recorded in the meta JSON).
DEFAULT_RULES: list[tuple[str, str]] = [
    (r"^(?:model\.)?(?:visual|vision_tower|vision_model|multi_modal_projector)\..*", "SKIP"),
    (r"^(model\.)?mtp\..*|^model\.layers\.mtp.*|.*\.mtp_.*", "MTP"),
    (r".*(per_layer|ngram|n_gram|ple).*(embed|table).*\.weight$", "PLE"),
    (_P + r"embed_tokens\.weight$", "EMBED"),
    (r"^(?:model\.)?lm_head\.weight$", "LM_HEAD"),
    (_P + r"layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\.(?P<proj>gate|up|down)_proj\.weight$", "EXPERT"),
    (_P + r"layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<proj>gate_up|gate|up|down)_proj(\.weight)?$", "EXPERT_FUSED"),
    (_P + r"layers\.(?P<layer>\d+)\.mlp\.gate\.weight$", "ROUTER"),
    (_P + r"layers\.(?P<layer>\d+)\.mlp\.shared_expert.*", "SHARED_EXPERT"),
    (r".*norm.*", "NORM"),
    (_P + r"layers\.(?P<layer>\d+)\..*", "ATTN"),
]
_LAYER_RX = re.compile(r"(?:^|\.)layers\.(\d+)\.")

_PROJ = {"gate": Proj.GATE, "up": Proj.UP, "down": Proj.DOWN, "gate_up": -1}


@dataclass
class Role:
    kind: str
    layer: int = SUB4_NONE
    expert: int = SUB4_NONE
    proj: int = SUB4_NONE  # -1 for fused gate_up

    @property
    def kind_id(self) -> int:
        k = "EXPERT" if self.kind == "EXPERT_FUSED" else self.kind
        return getattr(Kind, k)


class TensorMap:
    def __init__(self, extra_rules: list[tuple[str, str]] | None = None):
        self.rules = [(re.compile(p), k) for p, k in (extra_rules or []) + DEFAULT_RULES]

    @classmethod
    def from_file(cls, path: str | None) -> "TensorMap":
        if not path:
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            return cls([tuple(x) for x in json.load(f)])

    def classify(self, name: str) -> Role:
        for rx, kind in self.rules:
            m = rx.match(name)
            if not m:
                continue
            g = m.groupdict()
            layer = int(g["layer"]) if g.get("layer") else SUB4_NONE
            if layer == SUB4_NONE and kind not in ("MTP", "SKIP"):
                ml = _LAYER_RX.search(name)
                if ml:
                    layer = int(ml.group(1))
            expert = int(g["expert"]) if g.get("expert") else SUB4_NONE
            proj = _PROJ[g["proj"]] if g.get("proj") else SUB4_NONE
            return Role(kind, layer, expert, proj)
        return Role("OTHER")
