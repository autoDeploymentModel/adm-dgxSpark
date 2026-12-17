# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""A rank's weights of a DeepSeek-V4.1-Flash EXL3 pack (the MiaAI / dealignai 2.9 bpw layout), as stored.

Every EXL3 group (``P.trellis`` int16 [K/16, N/16, 16 bits], ``P.suh`` fp16 [K], ``P.svh`` fp16 [N], marker
``P.mul1``) is read as its raw tensors; a group's width comes from its trellis shape (never from a K map), so the
6-bit layer-0 ``wq_a`` / ``wkv``, the 8-bit indexer ``wk`` and the 2-bit layers 18-22 need no special case. The
forward turns the tree into kernels' objects (``forward.build``), the prepared folder stores it as is (``fastboot``).

TP (docs/ENGINE-PLAN.md section 4; every split boundary is a multiple of 128, so EXL3's Hadamard blocks stay whole
and a rank's matrix is exactly the slice of the full one):

| tensor | rank r of W holds |
| --- | --- |
| ``embed.weight`` | vocabulary rows [r V / W, (r + 1) V / W) |
| ``attn.wq_b`` | output columns of heads [r H / W, ...) (trellis N tiles, ``svh``) |
| ``attn.attn_sink`` | the same heads |
| ``attn.wo_a.slice.g`` | groups [r G / W, ...) |
| ``attn.wo_b`` | input rows [r K / W, ...) (trellis K tiles, ``suh``): a partial sum, exchanged |
| ``ffn.experts.E.w1/w3``, ``shared_experts.w1/w3`` | intermediate columns [r I / W, ...) |
| ``ffn.experts.E.w2``, ``shared_experts.w2`` | intermediate rows [r I / W, ...): a partial sum, exchanged |
| ``head`` | vocabulary columns [r V / W, ...) |
| the rest (``wq_a``, ``wkv``, compressor, indexer, norms, ``hc_*``, router, Engram ``wkv``) | all of it |

Dtypes as vLLM holds them: the router ``gate.weight`` and the indexer ``weights_proj`` (fp16 in the pack) are
rounded to bf16 once; ``gate.bias`` stays fp32; norms, ``hc_*`` and sinks are fp32 values. ``gate.bias_vl`` (image
routing; the packs dropped it) comes from the source shards when ``TF_DSV41_BIAS_VL`` names them, else it is None
(text only, M1).
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .config import Config

DTYPES = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
          "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
          "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.uint8}
MARKERS = {0x83DCD12D: "mul1", 0xCBAC1FED: "mcg"}
ENV_BIAS_VL = "TF_DSV41_BIAS_VL"


# -- the checkpoint folder ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Info:
    file: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    nbytes: int


class Shards:
    """A safetensors folder read with ``pread`` (whole tensors, or a range of the first dim), no mmap."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        idx = self.root / "model.safetensors.index.json"
        self._headers: dict[str, dict[str, Info]] = {}
        if idx.is_file():
            self.weight_map: dict[str, str] = json.loads(idx.read_text())["weight_map"]
        else:
            self.weight_map = {n: p.name for p in sorted(self.root.glob("*.safetensors")) for n in self._header(p.name)}

    def _header(self, file: str) -> dict[str, Info]:
        if file not in self._headers:
            with open(self.root / file, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                raw = json.loads(f.read(n))
            base = 8 + n
            self._headers[file] = {k: Info(file, e["dtype"], tuple(e["shape"]), base + e["data_offsets"][0],
                                           e["data_offsets"][1] - e["data_offsets"][0])
                                   for k, e in raw.items() if k != "__metadata__"}
        return self._headers[file]

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map and (self.root / self.weight_map[name]).is_file()

    def info(self, name: str) -> Info:
        return self._header(self.weight_map[name])[name]

    def _read(self, file: str, start: int, nbytes: int) -> bytearray:
        buf = bytearray(nbytes)
        fd = os.open(self.root / file, os.O_RDONLY)
        try:
            view, got = memoryview(buf), 0
            while got < nbytes:
                n = os.preadv(fd, [view[got:]], start + got)
                if n <= 0:
                    raise OSError(f"{self.root / file}: short read at {start + got}")
                got += n
            if hasattr(os, "posix_fadvise"):        # GB10: the page cache is the GPU's memory
                os.posix_fadvise(fd, start, nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return buf

    def tensor(self, name: str) -> torch.Tensor:
        i = self.info(name)
        if not i.nbytes:
            return torch.empty(i.shape, dtype=DTYPES[i.dtype])
        raw = torch.frombuffer(self._read(i.file, i.start, i.nbytes), dtype=torch.uint8)
        return raw.view(DTYPES[i.dtype]).reshape(i.shape)

    def rows(self, name: str, lo: int, hi: int) -> torch.Tensor:
        """Rows [lo, hi) of the first dim, reading only those bytes."""

        i = self.info(name)
        row = i.nbytes // i.shape[0]
        raw = torch.frombuffer(self._read(i.file, i.start + lo * row, (hi - lo) * row), dtype=torch.uint8)
        return raw.view(DTYPES[i.dtype]).reshape((hi - lo, *i.shape[1:]))


# -- the stored tree ---------------------------------------------------------------------------------------------
@dataclass
class X3:
    """One EXL3 matrix (this rank's slice): y = x @ W, W [K, N]."""

    trellis: torch.Tensor       # int16 [K/16, N/16, 16 bits]
    suh: torch.Tensor           # fp16 [K]
    svh: torch.Tensor           # fp16 [N]
    codebook: str

    @property
    def k(self) -> int:
        return 16 * self.trellis.shape[0]

    @property
    def n(self) -> int:
        return 16 * self.trellis.shape[1]


@dataclass
class X3Stack:
    """The routed experts of one projection, one width: trellis [E, K/16, N/16, W], suh [E, K], svh [E, N]."""

    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    codebook: str

    def item(self, e: int) -> X3:
        return X3(self.trellis[e], self.suh[e], self.svh[e], self.codebook)


@dataclass
class Hc:
    fn: torch.Tensor            # fp32 [24, 4 D]
    base: torch.Tensor          # fp32 [24]
    scale: torch.Tensor         # fp32 [3]


@dataclass
class AttnW:
    wq_a: X3
    wkv: X3
    wq_b: X3                    # this rank's heads
    wo_a: list                  # X3 of this rank's groups
    wo_b: X3                    # this rank's input rows
    q_norm: torch.Tensor
    kv_norm: torch.Tensor
    sink: torch.Tensor          # fp32 [local heads]
    comp_wkv: X3 | None = None
    comp_wgate: X3 | None = None
    comp_norm: torch.Tensor | None = None
    ix_wq_b: X3 | None = None
    ix_wp: torch.Tensor | None = None       # bf16 values [index heads, D]
    ix_wk: X3 | None = None
    ix_knorm: torch.Tensor | None = None


@dataclass
class MoEW:
    gate: torch.Tensor          # bf16 [E, D]
    bias: torch.Tensor          # fp32 [E]
    w1: X3Stack                 # routed, this rank's half
    w2: X3Stack
    w3: X3Stack
    shared: list                # [(w1, w2, w3)] X3 triples, this rank's half
    bias_vl: torch.Tensor | None = None


@dataclass
class EngramW:
    wkv: X3                     # [heads x 256] -> [(4 + 1) D], replicated
    qk: torch.Tensor            # fp32 [4, D] = bf16(q_weight) * bf16(k_weight)


@dataclass
class LayerW:
    index: int
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    hc_attn: Hc
    hc_ffn: Hc
    attn: AttnW
    moe: MoEW
    engram: EngramW | None = None


@dataclass
class RankW:
    rank: int
    world: int
    vocab_lo: int
    embed: torch.Tensor         # bf16 [V / W, D]
    layers: list
    norm: torch.Tensor
    head: X3                    # vocabulary columns of this rank
    token_map: torch.Tensor | None = None   # int32 [V]: Engram's compressed ids (tokenizer.json)
    meta: dict = field(default_factory=dict)

    def nbytes(self) -> int:
        seen, total = set(), 0

        def walk(x) -> None:
            nonlocal total
            if isinstance(x, torch.Tensor):
                k = (x.untyped_storage().data_ptr(), x.device.type)
                if k not in seen:
                    seen.add(k)
                    total += x.untyped_storage().nbytes()
            elif isinstance(x, (list, tuple)):
                for v in x:
                    walk(v)
            elif hasattr(x, "__dataclass_fields__"):
                for v in vars(x).values():
                    walk(v)

        walk(self)
        return total


# -- the loader --------------------------------------------------------------------------------------------------
class Loader:
    """Builds a rank's ``RankW`` from a checkpoint folder: ``Loader(cfg, Shards(dir), rank, world).load()``."""

    def __init__(self, cfg: Config, src: Shards, rank: int, world: int, device="cpu",
                 bias_vl: Shards | None = None) -> None:
        if cfg.num_attention_heads % world or cfg.o_groups % world or cfg.vocab_size % (128 * world):
            raise ValueError(f"heads {cfg.num_attention_heads}, o_groups {cfg.o_groups} and the vocabulary "
                             f"{cfg.vocab_size} must split over {world} ranks (vocabulary in blocks of 128)")
        self.cfg, self.src, self.rank, self.world, self.device = cfg, src, rank, world, torch.device(device)
        self.bias_vl_src = bias_vl

    # primitives
    def _dev(self, t: torch.Tensor) -> torch.Tensor:
        return t.contiguous().to(self.device)

    def native(self, name: str, dtype: torch.dtype = torch.float32, bf16_param: bool = False) -> torch.Tensor:
        t = self.src.tensor(name)
        if bf16_param:
            t = t.to(torch.bfloat16)
        return self._dev(t.to(dtype))

    def codebook(self, prefix: str) -> str:
        for marker in ("mul1", "mcg"):
            if f"{prefix}.{marker}" in self.src:
                v = int(self.src.tensor(f"{prefix}.{marker}").reshape(-1)[0]) & 0xFFFFFFFF
                if v not in MARKERS:
                    raise ValueError(f"{prefix}.{marker}: unknown codebook marker {v:#x}")
                return MARKERS[v]
        return "3inst"

    def x3(self, prefix: str, split: str = "", on_device: bool = True) -> X3:
        """``split`` "" (whole), "col" (this rank's output columns) or "row" (this rank's input rows)."""

        parts, part = self.world, self.rank
        tn = f"{prefix}.trellis"
        if tn not in self.src:
            raise KeyError(f"{prefix}: no EXL3 group in the checkpoint")
        kt, nt, _ = self.src.info(tn).shape
        suh, svh = self.src.tensor(f"{prefix}.suh"), self.src.tensor(f"{prefix}.svh")
        if split == "row":
            if (kt * 16) % (parts * 128):
                raise ValueError(f"{prefix}: K={kt * 16} does not split into {parts} blocks of 128")
            per = kt // parts
            t = self.src.rows(tn, part * per, (part + 1) * per)
            suh = suh[part * per * 16:(part + 1) * per * 16]
        elif split == "col":
            if (nt * 16) % (parts * 128):
                raise ValueError(f"{prefix}: N={nt * 16} does not split into {parts} blocks of 128")
            per = nt // parts
            t = self.src.tensor(tn)[:, part * per:(part + 1) * per]
            svh = svh[part * per * 16:(part + 1) * per * 16]
        else:
            t = self.src.tensor(tn)
        dev = self._dev if on_device else (lambda x: x.contiguous())
        return X3(dev(t), dev(suh.to(torch.float16)), dev(svh.to(torch.float16)), self.codebook(prefix))

    def hc(self, p: str, which: str) -> Hc:
        return Hc(self.native(f"{p}.hc_{which}_fn"), self.native(f"{p}.hc_{which}_base"),
                  self.native(f"{p}.hc_{which}_scale"))

    # blocks
    def attn(self, layer: int, p: str) -> AttnW:
        cfg, r, w = self.cfg, self.rank, self.world
        a = f"{p}.attn"
        hl, gl = cfg.num_attention_heads // w, cfg.o_groups // w
        out = AttnW(
            wq_a=self.x3(f"{a}.wq_a"), wkv=self.x3(f"{a}.wkv"), wq_b=self.x3(f"{a}.wq_b", "col"),
            wo_a=[self.x3(f"{a}.wo_a.slice.{g}") for g in range(r * gl, (r + 1) * gl)],
            wo_b=self.x3(f"{a}.wo_b", "row"), q_norm=self.native(f"{a}.q_norm.weight"),
            kv_norm=self.native(f"{a}.kv_norm.weight"),
            sink=self._dev(self.src.tensor(f"{a}.attn_sink").to(torch.float32)[r * hl:(r + 1) * hl]))
        if cfg.is_backbone(layer) and cfg.is_kv_source(layer):
            out.comp_wkv = self.x3(f"{a}.compressor.wkv")
            if cfg.compress_ratio(layer) > 1:
                out.comp_wgate = self.x3(f"{a}.compressor.wgate")
            out.comp_norm = self.native(f"{a}.compressor.norm.weight")
            out.ix_wk = self.x3(f"{a}.indexer.wk")
            out.ix_knorm = self.native(f"{a}.indexer.k_norm.weight")
        if cfg.is_backbone(layer) and cfg.is_index_source(layer):
            out.ix_wq_b = self.x3(f"{a}.indexer.wq_b")
            out.ix_wp = self.native(f"{a}.indexer.weights_proj.weight", bf16_param=True)
        return out

    def stack(self, f: str, n_exp: int, which: str, split: str) -> X3Stack:
        items = [self.x3(f"{f}.experts.{e}.{which}", split, on_device=False) for e in range(n_exp)]
        shapes = {tuple(x.trellis.shape) for x in items}
        if len(shapes) != 1 or len({x.codebook for x in items}) != 1:
            raise ValueError(f"{f}.experts.*.{which}: widths differ within the layer ({sorted(shapes)})")
        st = X3Stack(self._dev(torch.stack([x.trellis for x in items])), self._dev(torch.stack([x.suh for x in items])),
                     self._dev(torch.stack([x.svh for x in items])), items[0].codebook)
        del items
        return st

    def moe(self, layer: int, p: str) -> MoEW:
        f = f"{p}.ffn"
        n_exp, _ = self.cfg.experts_of(layer)
        shared = [(self.x3(f"{f}.shared_experts.w1", "col"), self.x3(f"{f}.shared_experts.w2", "row"),
                   self.x3(f"{f}.shared_experts.w3", "col"))] if f"{f}.shared_experts.w1.trellis" in self.src else []
        bias_vl = None
        if self.bias_vl_src is not None and f"{f}.gate.bias_vl" in self.bias_vl_src:
            bias_vl = self._dev(self.bias_vl_src.tensor(f"{f}.gate.bias_vl").to(torch.float32))
        return MoEW(gate=self.native(f"{f}.gate.weight", torch.bfloat16, bf16_param=True),
                    bias=self.native(f"{f}.gate.bias"), w1=self.stack(f, n_exp, "w1", "col"),
                    w2=self.stack(f, n_exp, "w2", "row"), w3=self.stack(f, n_exp, "w3", "col"), shared=shared,
                    bias_vl=bias_vl)

    def engram(self, layer: int, p: str) -> EngramW | None:
        if layer not in self.cfg.engram_layer_ids:
            return None
        e = f"{p}.engram"
        q = self.src.tensor(f"{e}.q_weight").to(torch.bfloat16).float()
        k = self.src.tensor(f"{e}.k_weight").to(torch.bfloat16).float()
        return EngramW(self.x3(f"{e}.wkv"), self._dev(q * k))

    def layer(self, layer: int) -> LayerW:
        p = f"layers.{layer}" if self.cfg.is_backbone(layer) else f"mtp.{layer - self.cfg.num_hidden_layers}"
        return LayerW(layer, self.native(f"{p}.attn_norm.weight"), self.native(f"{p}.ffn_norm.weight"),
                      self.hc(p, "attn"), self.hc(p, "ffn"), self.attn(layer, p), self.moe(layer, p),
                      self.engram(layer, p))

    def load(self, layers: int | None = None, token_map: list[int] | None = None, progress=None) -> RankW:
        cfg, r, w = self.cfg, self.rank, self.world
        vh = cfg.vocab_size // w
        embed = self._dev(self.src.rows("embed.weight", r * vh, (r + 1) * vh).to(torch.bfloat16))
        out = []
        for L in range(cfg.num_hidden_layers if layers is None else layers):
            out.append(self.layer(L))
            if progress is not None:
                progress(L)
        tm = None if token_map is None else self._dev(torch.tensor(token_map, dtype=torch.int32))
        return RankW(r, w, r * vh, embed, out, self.native("norm.weight"), self.x3("head", "col"), tm,
                     {"layers": len(out), "bias_vl": self.bias_vl_src is not None})


def bias_vl_source(env: dict | None = None) -> Shards | None:
    """``TF_DSV41_BIAS_VL``: a folder of the release's source shards holding ``*.ffn.gate.bias_vl`` (or unset)."""

    v = (os.environ if env is None else env).get(ENV_BIAS_VL, "").strip()
    return Shards(v) if v else None
