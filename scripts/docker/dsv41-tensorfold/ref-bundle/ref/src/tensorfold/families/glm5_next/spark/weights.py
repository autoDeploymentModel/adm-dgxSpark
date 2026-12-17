"""GLM-5.3-Flash weights on the GPU, one rank's share of the MLX 4-bit checkpoint (affine, groups of 64) or of an
EXL3 checkpoint (routed experts in ExLlamaV3's trellis format, ``exl3.py``; every other weight in BF16).

``split.RankReader`` gives this rank's part of each tensor: sliced from the full checkpoint, or read from a folder
``split`` wrote. Column-parallel outputs (heads, expert and MLP width) are halves by rows, row-parallel inputs
(o_proj, down_proj) halves by input groups, everything else replicated.

Per rank (HL = local attention heads, 32 of 64):
  KDA  proj [q | k | v | f_a | g_a | b] (3 HL 128 + 128 + 128 + HL rows), f_b and g_b (HL 128 x 128), conv
       [q | k | v] taps, A_log, dt_bias, the gated norm, o_proj (row parallel)
  DSA  proj [q_a | kv_a] (replicated), q_b (HL 256 rows), kv_b split into its key and value rows (HL 256 each),
       o_proj (row parallel); the indexer is kept raw (unused until a context passes 2048 tokens)
  MoE  router rows (bf16) and correction bias, 288 routed experts + the shared expert as expert 288, each with
       this rank's half of the intermediate width; dense MLP layers stack [gate | up]
  head this rank's half of the vocabulary rows; embedding and norms replicated
With an EXL3 checkpoint the routed experts are ``exl3_mm.Exl3Experts`` and the shared expert a BF16 MLP of its own;
every projection above is a ``qmm.B16`` instead of a ``qmm.Q4``, the embedding a BF16 table.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .exl3_mm import Exl3Experts, words as exl3_words
from .qmm import (B16, Experts, Q4, Q8, as_i32, make_b16, make_experts, make_q4, quantize4, quantize8, stack_b16,
                  stack_q4)

import os

# EXL3 checkpoints keep every non-expert weight in BF16, which is most of what a token reads on each rank
# (10.7 GB against 5.0 for the all-4-bit MLX checkpoint). GLM53_TF_NONEXPERT=q4 quantizes those weights once at
# load to the engine's affine 4-bit groups of 64 (the MLX checkpoint's format), keeping the EXL3 routed experts
# as stored. "q4mse" searches each group's clip range for the smallest squared error (same format, same speed).
# "bf16" (default) is upstream's behaviour. Drafted replies stay byte-identical to serial ones either way:
# drafting and verification read the same weights.
# patches/0470: "q8" stores them in 8 bits (``qmm.Q8``: int8, symmetric, a bf16 scale per 128 inputs; 8.125 bits a
# weight), and GLM53_TF_NONEXPERT_MAP picks the format per module class, e.g.
#     GLM53_TF_NONEXPERT=q4mse GLM53_TF_NONEXPERT_MAP=o_proj=q8,down=q8,lm_head=bf16
# (the output side of every block at 8 bits, the head in BF16, the rest q4mse). Keys: a class (CLASSES), a group of
# classes (GROUPS), ``default``, each optionally prefixed ``mtp.`` to apply to the MTP layer only (its DSA, indexer,
# shared expert and eh_proj). The most specific key wins: mtp.<class>, <class>, mtp.<group>, <group>, mtp.default,
# default, then GLM53_TF_NONEXPERT; two groups at one level that disagree on a class are an error. The prepared
# folders (patches/0140) are keyed by the resolved table (``precision_key``).
MODES = ("bf16", "q4", "q4mse", "q8")
CLASSES = ("kda_proj", "kda_fb", "kda_gb", "kda_out", "dsa_proj", "dsa_qb", "dsa_kvb", "dsa_out", "idx_proj",
           "idx_qb", "dense_gu", "dense_down", "shared_gu", "shared_down", "mtp_eh", "lm_head")
# the classes the MTP layer (DSA + MoE, plain residual) has
MTP_CLASSES = ("dsa_proj", "dsa_qb", "dsa_kvb", "dsa_out", "idx_proj", "idx_qb", "shared_gu", "shared_down", "mtp_eh")
GROUPS: dict[str, tuple[str, ...]] = {
    "o_proj": ("kda_out", "dsa_out"),
    "down": ("dense_down", "shared_down"),
    "out": ("kda_out", "dsa_out", "dense_down", "shared_down", "lm_head"),      # every block's output side + head
    "kda": ("kda_proj", "kda_fb", "kda_gb", "kda_out"),
    "dsa": ("dsa_proj", "dsa_qb", "dsa_kvb", "dsa_out"),
    "indexer": ("idx_proj", "idx_qb"),
    "attn": ("kda_proj", "kda_fb", "kda_gb", "kda_out", "dsa_proj", "dsa_qb", "dsa_kvb", "dsa_out", "idx_proj",
             "idx_qb"),
    "dense": ("dense_gu", "dense_down"),
    "shared": ("shared_gu", "shared_down"),
    "mlp": ("dense_gu", "dense_down", "shared_gu", "shared_down"),
    "kv_b": ("dsa_kvb",),
    "head": ("lm_head",),
}


def _mode(v: str, what: str) -> str:
    v = v.strip().lower()
    if v not in MODES:
        raise ValueError(f"{what} must be one of {', '.join(MODES)}, not {v!r}")
    return v


def parse_map(text: str) -> dict[str, str]:
    """GLM53_TF_NONEXPERT_MAP -> {key: mode} (keys as written, validated; ``,`` or ``;`` between entries)."""

    out: dict[str, str] = {}
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        key, eq, val = part.partition("=")
        key = key.strip().lower()
        if not eq:
            raise ValueError(f"GLM53_TF_NONEXPERT_MAP: {part!r} is not key=mode")
        base = key[4:] if key.startswith("mtp.") else key
        if base != "default" and base not in CLASSES and base not in GROUPS:
            raise ValueError(f"GLM53_TF_NONEXPERT_MAP: unknown key {key!r} (classes: {', '.join(CLASSES)}; groups: "
                             f"{', '.join(GROUPS)}; default; each optionally mtp.-prefixed)")
        if key.startswith("mtp.") and base in CLASSES and base not in MTP_CLASSES:
            raise ValueError(f"GLM53_TF_NONEXPERT_MAP: the MTP layer has no {base!r}")
        if key in out:
            raise ValueError(f"GLM53_TF_NONEXPERT_MAP: {key!r} given twice")
        out[key] = _mode(val, f"GLM53_TF_NONEXPERT_MAP {key}")
    # two groups at one level must agree on every class they share that is not named alone at that level
    for pre in ("", "mtp."):
        for c in CLASSES:
            if pre + c in out:
                continue
            got = {out[pre + g] for g, members in GROUPS.items() if c in members and pre + g in out}
            if len(got) > 1:
                raise ValueError(f"GLM53_TF_NONEXPERT_MAP: groups disagree on {pre}{c} ({sorted(got)}); name it alone")
    return out


NONEXPERT = _mode(os.environ.get("GLM53_TF_NONEXPERT", "bf16"), "GLM53_TF_NONEXPERT")
NONEXPERT_MAP: dict[str, str] = parse_map(os.environ.get("GLM53_TF_NONEXPERT_MAP", ""))


def precision(cls: str = "", mtp: bool = False) -> str:
    """The stored format of a module class (``CLASSES``; "" = GLM53_TF_NONEXPERT), in the MTP layer with ``mtp``."""

    if cls and cls not in CLASSES:
        raise KeyError(f"unknown non-expert class {cls!r}")
    m = NONEXPERT_MAP
    if not m or not cls:
        return NONEXPERT
    order = []
    if mtp:
        order.append("mtp." + cls)
    order.append(cls)
    groups = [g for g, members in GROUPS.items() if cls in members]
    if mtp:
        order += ["mtp." + g for g in groups]
    order += groups
    if mtp:
        order.append("mtp.default")
    order.append("default")
    for key in order:
        if key in m:
            return m[key]
    return NONEXPERT


def precision_table() -> dict[str, str]:
    """Every (scope, class) the model has -> its format: ``<class>`` for the 45 layers and the head, ``mtp.<class>``
    for the MTP layer."""

    t = {c: precision(c) for c in CLASSES if c != "mtp_eh"}
    t.update({"mtp." + c: precision(c, mtp=True) for c in MTP_CLASSES})
    return t


def precision_key() -> str:
    """What decides the stored non-expert bits: GLM53_TF_NONEXPERT when every class resolves to it (so a MAP that
    changes nothing keys the same prepared folders), else the whole resolved table."""

    t = precision_table()
    modes = set(t.values())
    if len(modes) == 1:
        return modes.pop()
    return "map:" + ",".join(f"{k}={v}" for k, v in sorted(t.items()))


def nonexpert(w: torch.Tensor, cls: str = "", mtp: bool = False) -> Q4 | Q8 | B16:
    """A non-expert BF16 weight of an EXL3 checkpoint, stored as GLM53_TF_NONEXPERT (and, patches/0470,
    GLM53_TF_NONEXPERT_MAP for its class ``cls``) asks."""

    mode = precision(cls, mtp)
    if mode == "bf16":
        return make_b16(w)
    if mode == "q8":
        return quantize8(w.to(torch.bfloat16))
    return quantize4(w.to(torch.bfloat16), mse=mode == "q4mse")

PREFIX = "model.language_model."


@dataclass
class Config:
    hidden: int
    layers: int
    vocab: int
    eps: float
    heads: int
    q_lora: int
    kv_lora: int
    qk_dim: int
    v_dim: int
    lin_heads: int
    lin_dim: int
    conv: int
    lower: float
    experts: int
    top_k: int
    moe_width: int
    shared_width: int
    dense_width: int
    routed_scale: float
    norm_topk: bool
    streams: int
    hc_iters: int
    hc_eps: float
    index_heads: int
    index_dim: int
    index_topk: int
    kpool: int
    limit: float
    kinds: list[str]           # per layer: "kda" or "dsa"
    mlp_kinds: list[str]       # per layer: "dense" or "moe"
    eos: tuple[int, ...]
    mtp_layers: int
    group_size: int
    bits: int
    quant: str = "mlx"         # "mlx" (affine 4-bit everywhere) or "exl3" (EXL3 routed experts, BF16 elsewhere)

    @classmethod
    def read(cls, model_dir: str | Path) -> "Config":
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        t = dict(raw.get("text_config") or raw)
        lin = dict(t.get("linear_attn_config") or {})
        quant = raw.get("quantization") or raw.get("quantization_config") or {}
        eos = t.get("eos_token_id", raw.get("eos_token_id"))
        eos = tuple(int(e) for e in eos) if isinstance(eos, list) else (int(eos),)
        n = int(t["num_hidden_layers"])
        kinds = ["kda" if k == "linear_attention" else "dsa" for k in t["layer_types"]]
        dense = int(t.get("first_k_dense_replace", 3))
        mlp_kinds = list(t.get("mlp_layer_types") or ["dense"] * dense + ["sparse"] * (n - dense))
        mlp_kinds = ["moe" if k == "sparse" else "dense" for k in mlp_kinds]
        return cls(
            hidden=int(t["hidden_size"]), layers=n, vocab=int(t["vocab_size"]), eps=float(t["rms_norm_eps"]),
            heads=int(t["num_attention_heads"]), q_lora=int(t["q_lora_rank"]), kv_lora=int(t["kv_lora_rank"]),
            qk_dim=int(t["qk_nope_head_dim"]) + int(t.get("qk_rope_head_dim", 0)), v_dim=int(t["v_head_dim"]),
            lin_heads=int(lin.get("num_heads", t.get("linear_num_heads", 64))),
            lin_dim=int(lin.get("head_dim", t.get("linear_head_dim", 128))),
            conv=int(lin.get("short_conv_kernel_size", t.get("linear_conv_kernel_dim", 4))),
            lower=float(lin.get("gate_lower_bound", t.get("linear_lower_bound", -5.0))),
            experts=int(t["n_routed_experts"]), top_k=int(t["num_experts_per_tok"]),
            moe_width=int(t["moe_intermediate_size"]),
            shared_width=int(t["moe_intermediate_size"]) * int(t.get("n_shared_experts", 1)),
            dense_width=int(t["intermediate_size"]), routed_scale=float(t["routed_scaling_factor"]),
            norm_topk=bool(t.get("norm_topk_prob", True)), streams=int(t.get("hc_mult", 4)),
            hc_iters=int(t.get("hc_sinkhorn_iters", 20)), hc_eps=float(t.get("hc_eps", 1e-6)),
            index_heads=int(t.get("index_n_heads", 32)), index_dim=int(t.get("index_head_dim", 128)),
            index_topk=int(t.get("index_topk", 2048)), kpool=int(t.get("index_kpool", 4)),
            limit=float(t.get("swiglu_limit", 10.0)), kinds=kinds, mlp_kinds=mlp_kinds, eos=eos,
            mtp_layers=int(t.get("num_nextn_predict_layers", 0)), group_size=int(quant.get("group_size", 64)),
            bits=int(quant.get("bits", 4)), quant=str(quant.get("quant_method") or "mlx").lower(),
        )

    @property
    def dense_limit(self) -> int:
        """Largest context (tokens) where DSA's top-k selection keeps every visible key (dense attention)."""

        return self.index_topk + self.kpool - 1


@dataclass
class HCW:
    fn: torch.Tensor          # [24, S*D] bf16
    base: torch.Tensor        # [24] fp32
    scale: torch.Tensor       # [3] fp32


@dataclass
class KDAW:
    proj: Q4                  # [q | k | v | f_a | g_a | b]
    fb: Q4
    gb: Q4
    conv: torch.Tensor        # [3 HL 128, taps] bf16
    a_log: torch.Tensor       # [HL] fp32
    dt_bias: torch.Tensor     # [HL 128] fp32
    norm: torch.Tensor        # [128] bf16
    o: Q4
    heads: int

    @property
    def fa_off(self) -> int:
        return 3 * self.heads * 128

    @property
    def ga_off(self) -> int:
        return self.fa_off + 128

    @property
    def b_off(self) -> int:
        return self.ga_off + 128


@dataclass
class IndexW:
    """DSA's indexer (replicated on every rank): [wk | weights_proj] on x, wq_b on the query residual, the key
    LayerNorm, the pool gate (bf16, 128 x D) and the pool position bias."""

    kw: Q4
    qb: Q4
    ln_w: torch.Tensor
    ln_b: torch.Tensor
    gate: torch.Tensor
    ape: torch.Tensor


@dataclass
class DSAW:
    proj: Q4                  # [q_a | kv_a]
    q_norm: torch.Tensor
    kv_norm: torch.Tensor
    q_b: Q4
    kv_k: Q4                  # key rows of kv_b for the local heads
    kv_v: Q4                  # value rows
    o: Q4
    heads: int
    index: IndexW | None = None


@dataclass
class MLPW:
    gu: Q4                    # [gate | up]
    down: Q4
    width: int


@dataclass
class MoEW:
    router: torch.Tensor      # [E, D] bf16
    bias: torch.Tensor        # [E] fp32
    experts: Experts | Exl3Experts        # 4-bit: E + 1 (shared expert last); EXL3: the E routed experts
    shared: MLPW | None = None            # EXL3 checkpoints: the shared expert (BF16)


@dataclass
class LayerW:
    index: int
    kind: str
    attn_hc: HCW | None
    ffn_hc: HCW | None
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    kda: KDAW | None = None
    dsa: DSAW | None = None
    mlp: MLPW | None = None
    moe: MoEW | None = None


@dataclass
class MTPW:
    enorm: torch.Tensor
    hnorm: torch.Tensor
    eh: Q4                    # [D, 2D]: input [embedding | hidden]
    norm: torch.Tensor        # shared_head.norm
    layer: LayerW             # DSA + MoE, plain residual (no hyper-connections)


@dataclass
class Weights:
    cfg: Config
    embed: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    layers: list[LayerW]
    norm: torch.Tensor
    head: Q4 | B16
    mtp: MTPW | None
    rank: int
    world: int
    device: torch.device
    comm: Any = None
    meta: dict = field(default_factory=dict)
    draft_head: Q4 | None = None      # BF16 heads: a 4-bit copy the draft steps read (drafts only propose)

    @property
    def vocab_offset(self) -> int:
        return self.rank * (self.cfg.vocab // self.world)

    def nbytes(self) -> int:
        total = 0
        seen = set()

        def add(t):
            nonlocal total
            if isinstance(t, torch.Tensor) and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
            elif isinstance(t, (Q4, Q8, B16, Experts, Exl3Experts, HCW, KDAW, DSAW, MLPW, MoEW, LayerW, MTPW, IndexW)):
                for v in vars(t).values():
                    add(v)
            elif isinstance(t, (list, tuple)):
                for v in t:
                    add(v)
            elif isinstance(t, dict):
                for v in t.values():
                    add(v)

        add(self.embed)
        add(self.layers)
        add(self.norm)
        add(self.head)
        add(self.draft_head)
        add(self.mtp)
        return total


def load(model_dir: str | Path, *, rank: int, device: str = "cuda") -> Weights:
    """Rank ``rank`` of two: its share of every layer, the MTP layer and its half of the head's vocabulary.
    ``model_dir``: the checkpoint, or a folder ``split`` wrote for this rank.

    patches/0140: with GLM53_TF_PREPARED set, the weights exactly as ``load_checkpoint`` builds them come from this
    rank's prepared folder when a valid one exists (``fastboot.cached_tree``: same bits, no slicing or
    re-quantizing), else they are built and, with GLM53_TF_PREPARED_WRITE=1, stored there for the next start."""

    from . import fastboot

    if fastboot.prepared_root() is None:
        return load_checkpoint(model_dir, rank=rank, device=device)
    return fastboot.cached_tree("weights", fastboot.weights_key(model_dir, rank, device=device),
                                lambda: load_checkpoint(model_dir, rank=rank, device=device), device)


def load_checkpoint(model_dir: str | Path, *, rank: int, device: str = "cuda") -> Weights:
    """``load`` from the checkpoint itself (patches/0140: the path every start took before prepared folders)."""

    from .split import RankReader

    world = 2
    cfg = Config.read(model_dir)
    if cfg.quant not in ("mlx", "exl3"):
        raise ValueError(f"GLM-5.3-Flash's CUDA engine reads MLX 4-bit or EXL3 checkpoints, not {cfg.quant}")
    exl3 = cfg.quant == "exl3"
    dev = torch.device(device)
    rd = RankReader(model_dir, rank)
    HL = cfg.heads // world
    LL = cfg.lin_heads // world

    def t(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        x = rd.get(PREFIX + name)
        if dtype is not None:
            x = x.to(dtype)
        return x.to(dev)

    def trip(name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (as_i32(t(name + ".weight")), t(name + ".scales"), t(name + ".biases"))

    scope = {"mtp": False}               # patches/0470: building the MTP layer (GLM53_TF_NONEXPERT_MAP's mtp. keys)

    def q4(name: str, cls: str) -> Q4 | Q8 | B16:
        return nonexpert(t(name + ".weight"), cls, scope["mtp"]) if exl3 else make_q4(*trip(name))

    def stack(names: list[str], cls: str) -> Q4 | Q8 | B16:
        if exl3:
            return nonexpert(torch.cat([t(n + ".weight").to(torch.bfloat16) for n in names]), cls, scope["mtp"])
        return stack_q4([trip(n) for n in names])

    def hc(i: int, site: str) -> HCW:
        return HCW(t(f"layers.{i}.hc_{site}_fn").contiguous(), t(f"layers.{i}.hc_{site}_base", torch.float32),
                   t(f"layers.{i}.hc_{site}_scale", torch.float32))

    def kda(i: int) -> KDAW:
        p = f"layers.{i}.self_attn."
        proj = stack([p + "q_proj", p + "k_proj", p + "v_proj", p + "f_a_proj", p + "g_a_proj", p + "b_proj"],
                     "kda_proj")
        conv = torch.cat([t(p + f"{x}_conv1d.weight") for x in "qkv"]).reshape(3 * LL * 128, cfg.conv).contiguous()
        return KDAW(proj, q4(p + "f_b_proj", "kda_fb"), q4(p + "g_b_proj", "kda_gb"), conv,
                    t(p + "A_log", torch.float32).contiguous(), t(p + "dt_bias", torch.float32).contiguous(),
                    t(p + "o_norm.weight"), q4(p + "o_proj", "kda_out"), LL)

    def dsa(i: int) -> DSAW:
        p = f"layers.{i}.self_attn."
        proj = stack([p + "q_a_proj", p + "kv_a_proj_with_mqa"], "dsa_proj")
        rows = torch.arange(HL * 512, device=dev).view(HL, 512)
        krows, vrows = rows[:, :cfg.qk_dim].reshape(-1), rows[:, cfg.qk_dim:].reshape(-1)
        if exl3:
            w = t(p + "kv_b_proj.weight")
            kv_k, kv_v = nonexpert(w[krows], "dsa_kvb", scope["mtp"]), nonexpert(w[vrows], "dsa_kvb", scope["mtp"])
        else:
            w, s, b = trip(p + "kv_b_proj")
            kv_k = make_q4(w[krows], s[krows], b[krows])
            kv_v = make_q4(w[vrows], s[vrows], b[vrows])
        ix = IndexW(stack([p + "indexer.wk", p + "indexer.weights_proj"], "idx_proj"),
                    q4(p + "indexer.wq_b", "idx_qb"),
                    t(p + "indexer.k_norm.weight"), t(p + "indexer.k_norm.bias"),
                    t(p + "indexer.index_kpool_compress_gate", torch.bfloat16).contiguous(),
                    t(p + "indexer.index_kpool_compress_ape", torch.bfloat16).contiguous())
        return DSAW(proj, t(p + "q_a_layernorm.weight"), t(p + "kv_a_layernorm.weight"), q4(p + "q_b_proj", "dsa_qb"),
                    kv_k, kv_v, q4(p + "o_proj", "dsa_out"), HL, ix)

    def mlp(p: str, kind: str) -> MLPW:
        gu = stack([p + "gate_proj", p + "up_proj"], kind + "_gu")
        return MLPW(gu, q4(p + "down_proj", kind + "_down"), gu.n // 2)

    def moe_exl3(p: str) -> Exl3Experts:
        parts = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            ts, us, vs = [], [], []
            for e in range(cfg.experts):
                name = PREFIX + p + f"experts.{e}.{proj}."
                ts.append(exl3_words(rd.get(name + "trellis")))
                us.append(rd.get(name + "suh"))
                vs.append(rd.get(name + "svh"))
            parts[proj] = (torch.stack(ts).to(dev), torch.stack(us).to(dev), torch.stack(vs).to(dev))
            del ts, us, vs
        (gt, sg, vg), (ut, su, vu), (dt, sd, vd) = parts["gate_proj"], parts["up_proj"], parts["down_proj"]
        return Exl3Experts(gt, ut, dt, sg, su, vg, vu, sd, vd, cfg.experts, int(vg.shape[1]), int(vd.shape[1]))

    def moe(i: int) -> MoEW:
        p = f"layers.{i}.mlp."
        router = t(p + "gate.weight", torch.bfloat16).contiguous()
        bias = t(p + "gate.e_score_correction_bias", torch.float32).contiguous()
        if exl3:
            return MoEW(router, bias, moe_exl3(p), mlp(p + "shared_experts.", "shared"))
        parts = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            ws, ss, bs = [], [], []
            for e in range(cfg.experts):
                ws.append(as_i32(rd.get(PREFIX + p + f"experts.{e}.{proj}.weight")))
                ss.append(rd.get(PREFIX + p + f"experts.{e}.{proj}.scales"))
                bs.append(rd.get(PREFIX + p + f"experts.{e}.{proj}.biases"))
            ws.append(as_i32(rd.get(PREFIX + p + f"shared_experts.{proj}.weight")))
            ss.append(rd.get(PREFIX + p + f"shared_experts.{proj}.scales"))
            bs.append(rd.get(PREFIX + p + f"shared_experts.{proj}.biases"))
            parts[proj] = (torch.stack(ws).to(dev), torch.stack(ss).to(dev), torch.stack(bs).to(dev))
        ex = make_experts(parts["gate_proj"], parts["up_proj"], parts["down_proj"])
        del parts
        return MoEW(router, bias, ex)

    def layer(i: int, plain: bool = False) -> LayerW:
        kind = "dsa" if plain else cfg.kinds[i]
        mk = "moe" if plain else cfg.mlp_kinds[i]
        lw = LayerW(i, kind, None if plain else hc(i, "attn"), None if plain else hc(i, "ffn"),
                    t(f"layers.{i}.input_layernorm.weight"), t(f"layers.{i}.post_attention_layernorm.weight"))
        if kind == "kda":
            lw.kda = kda(i)
        else:
            lw.dsa = dsa(i)
        if mk == "dense":
            lw.mlp = mlp(f"layers.{i}.mlp.", "dense")
        else:
            lw.moe = moe(i)
        torch.cuda.empty_cache()
        return lw

    if exl3:
        embed = rd.get(PREFIX + "embed_tokens.weight").to(torch.bfloat16).contiguous().to(dev)
    else:
        embed = (as_i32(rd.get(PREFIX + "embed_tokens.weight")).to(dev), rd.get(PREFIX + "embed_tokens.scales").to(dev),
                 rd.get(PREFIX + "embed_tokens.biases").to(dev))
    which = list(range(cfg.layers))
    built = [layer(i) for i in which]
    vl = cfg.vocab // world
    draft_head = None
    if exl3:
        hw = rd.get("lm_head.weight")[rank * vl:(rank + 1) * vl].to(dev)
        head = nonexpert(hw, "lm_head")
        # MTP and DFlash2 steps read 0.18 GB a rank instead of 0.63; a 4-bit head already is that copy (patches/0470:
        # an 8-bit head, 0.32 GB, gets the same 4-bit draft copy as a BF16 one)
        draft_head = quantize4(hw.to(torch.bfloat16)) if not isinstance(head, Q4) else None
        del hw
    else:
        hw, hs, hb = (rd.get("lm_head." + x) for x in ("weight", "scales", "biases"))
        head = make_q4(as_i32(hw[rank * vl:(rank + 1) * vl]).to(dev), hs[rank * vl:(rank + 1) * vl].to(dev),
                       hb[rank * vl:(rank + 1) * vl].to(dev))
    mtpw = None
    if cfg.mtp_layers:
        i = cfg.layers
        scope["mtp"] = True
        mtpw = MTPW(t(f"layers.{i}.enorm.weight"), t(f"layers.{i}.hnorm.weight"), q4(f"layers.{i}.eh_proj", "mtp_eh"),
                    t(f"layers.{i}.shared_head.norm.weight"), layer(i, plain=True))
        scope["mtp"] = False
    w = Weights(cfg, embed, built, t("norm.weight"), head, mtpw, rank, world, dev, draft_head=draft_head)
    w.meta.update(layers=which)
    torch.cuda.empty_cache()
    return w
