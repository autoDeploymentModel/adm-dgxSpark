"""DFlash2 drafts for GLM-5.3-Flash on CUDA (checkpoint incoai/GLM-5.3-Flash-DFlash2).

The drafter is five Qwen3 layers with grouped dynamic convolutions and a candidate selector. Its context is
the committed positions' target taps: the mean of the four residual streams after target layers 5, 14, 24,
33 and 42 (vLLM's Eagle3 aux hidden states for glm5_next: ``hc_contract(hc_post(...))`` after those layers),
concatenated, projected by ``fc`` and normed, then each layer's keys and values. A round embeds
[pending token, mask x 7] at positions p .. p + 7 (attention inside the block is bidirectional; the context
comes in as keys and values), and rows 1.. give candidates for positions p + 1, p + 2, ... through the target's
head. A chain takes one candidate a position with the selector's edge scores and, when sampling, the
target's own keyed Gumbel noise for that position (the 27B Metal policy: edge 0.6, noise 0.7).

Drafts only change acceptance: the verifier keeps a draft only when it equals the serial sample. With two
ranks each holds half the attention heads, half the MLP and half the vocabulary; o_proj and down_proj
partials are gathered and added in rank order, and both ranks merge the same top candidates, so both chain
the same drafts. The weights are quantized to 4 bits (groups of 64) at load, like the 27B's drafter.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from tensorfold.engine.exact_sampling import Sampling, uniform_rows

from . import comm as comm_mod, draftvocab, glue, qmm
from .gpusample import _exp, _log, _uniform                  # patches/0450: the device chain's noise and probabilities
from .weights import Weights

EDGE = 0.6        # the selector's edge score weight in a chain pick
NOISE = 0.7       # the target's keyed noise weight when sampling
NO_LIMIT = 1e30
RING_ON = os.environ.get("GLM53_TF_DRAFTER_RING", "1").strip() != "0"     # patches/0065


def ring_slots(window: int, block: int, bk: int = 64) -> int:
    """patches/0065: ring slots for a sliding window: a power of two holding the window, a block and the 64-key
    block the attention loop starts in, so every slot a pass loads still holds its own position."""

    return triton.next_power_of_2(window + 1 + block + bk)


@triton.jit
def _dconv_kernel(X, DYN, BASE, RES, OUT, D: tl.constexpr, G: tl.constexpr, GS: tl.constexpr,
                  BRANCH: tl.constexpr, HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    """Two-tap grouped dynamic convolution over the block (row r mixes rows r and r - 1), plus the residual."""

    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = c < D
    x = tl.load(X + row * D + c, mask=ok, other=0.0).to(tl.float32)
    prev = tl.load(X + (row - 1) * D + c, mask=ok & (row > 0), other=0.0).to(tl.float32)
    grp = c // GS
    d0 = tl.load(DYN + ((row * 2 + BRANCH) * 2) * G + grp, mask=ok, other=0.0).to(tl.float32)
    d1 = tl.load(DYN + ((row * 2 + BRANCH) * 2 + 1) * G + grp, mask=ok, other=0.0).to(tl.float32)
    b0 = tl.load(BASE + (BRANCH * 2) * D + c, mask=ok, other=0.0).to(tl.float32)
    b1 = tl.load(BASE + (BRANCH * 2 + 1) * D + c, mask=ok, other=0.0).to(tl.float32)
    k0 = (b0 + d0).to(tl.bfloat16).to(tl.float32)
    k1 = (b1 + d1).to(tl.bfloat16).to(tl.float32)
    y = (x * k0 + prev * k1).to(tl.bfloat16)
    if HAS_RES:
        r = tl.load(RES + row * D + c, mask=ok, other=0.0).to(tl.float32)
        y = (r + y.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + row * D + c, y, mask=ok)


@triton.jit
def _prep_kernel(QKV, QN, KN, COS, SIN, QO, KO, VO, L, stride, eps,
                 H: tl.constexpr, HKV: tl.constexpr, HALF: tl.constexpr):
    """Program (row, head) over [q heads | k heads | v heads]: q and k get their RMS norm and rotary embedding,
    v is copied; outputs are (heads, rows, head_dim)."""

    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, HALF)
    D: tl.constexpr = 2 * HALF
    src = QKV + row * stride + head * D
    if head < H + HKV:
        a = tl.load(src + d).to(tl.float32)
        b = tl.load(src + HALF + d).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)) / D + eps)
        if head < H:
            wa = tl.load(QN + d).to(tl.float32)
            wb = tl.load(QN + HALF + d).to(tl.float32)
        else:
            wa = tl.load(KN + d).to(tl.float32)
            wb = tl.load(KN + HALF + d).to(tl.float32)
        a = (a * rstd * wa).to(tl.bfloat16).to(tl.float32)
        b = (b * rstd * wb).to(tl.bfloat16).to(tl.float32)
        cos = tl.load(COS + row * HALF + d)
        sin = tl.load(SIN + row * HALF + d)
        ra = (a * cos - b * sin).to(tl.bfloat16)
        rb = (b * cos + a * sin).to(tl.bfloat16)
        if head < H:
            dst = QO + (head * L + row) * D
        else:
            dst = KO + ((head - H) * L + row) * D
        tl.store(dst + d, ra)
        tl.store(dst + HALF + d, rb)
    else:
        dst = VO + ((head - H - HKV) * L + row) * D
        tl.store(dst + d, tl.load(src + d))
        tl.store(dst + HALF + d, tl.load(src + HALF + d))


@triton.jit
def _dattn_kernel(Q, K, V, OUT, POS, LO, window, scale, N: tl.constexpr, G: tl.constexpr, NH: tl.constexpr,
                  HD: tl.constexpr, CAP: tl.constexpr, BK: tl.constexpr, CAUSAL: tl.constexpr):
    """Program = one key/value head: its G query heads x N block rows against keys [0, s + N), where s is the
    committed length on the device: context keys within the sliding window, and the block's own keys (all of
    them, or up to the row when causal). Online softmax in fp32; out [N, NH * HD] bf16.

    patches/0065: position t sits in cache slot t mod CAP (a ring when CAP is smaller than the context), and the
    loop starts at the first 64-key block any row can see, min(max(s - window, LO, 0), s) rounded down to BK (LO:
    the first context position the ring still holds after a rewind, 0 otherwise, on the device). The blocks skipped are masked for
    every row: with m = -1e30, l = 0 and acc = +0 such a block leaves all three unchanged (alpha = exp(0) = 1,
    p = 0, a +0 dot of finite values), so the result has the bits of the loop from key 0."""

    kvh = tl.program_id(0)
    M: tl.constexpr = G * N
    m = tl.arange(0, M)
    qh = kvh * G + m // N
    qr = m % N
    d = tl.arange(0, HD)
    q = tl.load(Q + (qh[:, None] * N + qr[:, None]) * HD + d[None, :])
    s = tl.load(POS).to(tl.int32)
    lo = tl.load(LO).to(tl.int32)
    klen = s + N
    qpos = s + qr
    m_i = tl.full([M], -1e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, HD], tl.float32)
    first = tl.minimum(tl.maximum(tl.maximum(s - window, lo), 0), s) // BK * BK     # the block's keys always
    for start in range(first, klen, BK):
        kk = start + tl.arange(0, BK)
        kin = kk < klen
        slot = (kvh * CAP + kk[:, None] % CAP).to(tl.int64)
        k = tl.load(K + slot * HD + d[None, :], mask=kin[:, None], other=0.0)
        v = tl.load(V + slot * HD + d[None, :], mask=kin[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k)) * scale
        ok = kin[None, :] & (((kk[None, :] < s) & (qpos[:, None] - kk[None, :] <= window) & (kk[None, :] >= lo))
                             | (kk[None, :] >= s))
        if CAUSAL:
            ok = ok & (kk[None, :] <= qpos[:, None])
        sc = tl.where(ok, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(OUT + qr[:, None] * (NH * HD) + qh[:, None] * HD + d[None, :], out.to(tl.bfloat16))


def _dconv(x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, branch: int, group_size: int,
           residual: torch.Tensor | None = None) -> torch.Tensor:
    rows, d = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    block = 1024
    _dconv_kernel[(rows, triton.cdiv(d, block))](x, dyn.contiguous(), base, residual if residual is not None else x,
                                                 out, D=d, G=d // group_size, GS=group_size, BRANCH=branch,
                                                 HAS_RES=residual is not None, BLOCK=block, num_warps=4)
    return out


def _quantize4(w: torch.Tensor) -> qmm.Q4:
    """bf16 (N, K) -> MLX-style affine 4-bit in groups of 64 along K, tiled (``qmm.quantize4``)."""

    return qmm.quantize4(w)


def _mm(x: torch.Tensor, w: qmm.Q4, xs: torch.Tensor | None = None, *, f32: bool = False) -> torch.Tensor:
    return qmm.matmul(x, w, xs, f32=f32)


@dataclass
class DraftLayer:
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    a_base: torch.Tensor      # [2, 2, D] bf16
    a_kp: qmm.Q4              # [2 * 2 * D/gs, D]
    m_base: torch.Tensor
    m_kp: qmm.Q4
    qkv: qmm.Q4               # this rank's [q heads | k heads | v heads]
    kv: qmm.Q4                # this rank's [k heads | v heads] (context rows)
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o: qmm.Q4                 # [D, this rank's heads * head_dim]: a row-parallel partial
    gu: qmm.Q4                # this rank's [gate | up]
    down: qmm.Q4              # [D, this rank's MLP width]: a row-parallel partial


class Drafter:
    """The DFlash2 drafter for one sequence: static per-layer context keys and values (position-indexed, the
    committed length on the device), a block pass, and ``propose``. ``capture()`` records the block pass and the
    context update for 1..8 rows as CUDA graphs (same kernels and buffers, so the same drafts)."""

    def __init__(self, draft_dir: str | Path, w: Weights, *, block: int | None = None, capacity: int = 2560) -> None:
        path = Path(draft_dir)
        cfg = json.loads((path / "config.json").read_text())
        dc = cfg["dflash_config"]
        self.w = w
        self.dev = w.device
        self.rank, self.world = w.rank, w.world
        self.D = int(cfg["hidden_size"])
        self.hd = int(cfg["head_dim"])
        heads, kv_heads = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
        if heads % self.world or kv_heads % self.world:
            raise ValueError("drafter heads must split evenly over the ranks")
        self.heads, self.kvh = heads // self.world, kv_heads // self.world
        self.eps = float(cfg["rms_norm_eps"])
        theta = float(cfg["rope_parameters"]["rope_theta"])
        self.mask_id = int(dc["mask_token_id"])
        self.gs = int(dc["conv_group_size"])
        if int(dc["conv_kernel_size"]) != 2:
            raise ValueError("only two-tap convolutions are ported")
        self.block = int(block or dc["block_size"])
        self.top_k = int(dc["selector_top_k"])
        self.tap_layers = tuple(int(i) for i in dc["target_layer_ids"])
        self.window = int(cfg["sliding_window"]) - 1
        self.causal = bool(cfg.get("is_causal", True))
        inter = int(cfg["intermediate_size"])
        if inter % self.world:
            raise ValueError("drafter MLP must split evenly over the ranks")
        self.inter = inter // self.world
        r, H, KV, hd = self.rank, self.heads, self.kvh, self.hd
        dev = self.dev

        # patches/0140: the weights (sliced to this rank, 4-bit-quantized) from the prepared folder when there is a
        # valid one (``fastboot.cached_tree``: the bits ``read_weights`` builds), else built by ``read_weights``
        from . import fastboot

        if fastboot.prepared_root() is None:
            got = self.read_weights(path, cfg)
        else:
            got = fastboot.cached_tree("drafter", fastboot.drafter_key(path, self.rank, self.world, device=str(dev)),
                                       lambda: self.read_weights(path, cfg), str(dev))
        self.fc, self.hidden_norm, self.norm, self.hproj = got["fc"], got["hidden_norm"], got["norm"], got["hproj"]
        self.pred, self.succ, self.layers = got["pred"], got["succ"], got["layers"]
        torch.cuda.empty_cache()
        self.inv_freq = 1.0 / theta ** (torch.arange(hd // 2, device=dev, dtype=torch.float32) * 2 / hd)
        # context keys and values by position (the block's own rows are written past the committed length
        # during a pass and overwritten by the next context update). patches/0065 (GLM53_TF_DRAFTER_RING, default
        # 1): every layer attends to the last ``window`` context keys only (sliding_window - 1 = 2,047 for the
        # published drafter), so position t lives in slot t mod ``cap``, a ring of ``ring_slots`` (4,096: 42 MB a
        # rank) instead of capacity + block slots (10 KB a token a rank: 10 GB at 1M)
        self.cap = capacity + self.block
        ring = ring_slots(self.window, self.block)
        self.ring = RING_ON and ring < self.cap
        if self.ring:
            self.cap = ring
        self.kc = [torch.zeros((KV, self.cap, hd), dtype=torch.bfloat16, device=dev) for _ in self.layers]
        self.vc = [torch.zeros((KV, self.cap, hd), dtype=torch.bfloat16, device=dev) for _ in self.layers]
        self.pos_dev = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.lo_dev = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._end = self._hi = self._lo = 0
        self.context_end = 0
        n = self.block
        self.ids = torch.full((n,), self.mask_id, dtype=torch.int32, device=dev)
        self.ids_host = torch.zeros((1,), dtype=torch.int32, pin_memory=torch.cuda.is_available())
        self.ar = torch.arange(max(64, n), device=dev)
        self.tap_in = torch.zeros((64, len(self.tap_layers) * self.D), dtype=torch.bfloat16, device=dev)
        self.packed: torch.Tensor | None = None       # [world, block - 1, 2 * top_k] after a pass
        self.proj: torch.Tensor | None = None         # [block - 1, selector rank] fp32
        self.pool = None
        self.block_graph = None
        self.block_graph_full = None           # patches/0420
        self.dv_full = False                   # patches/0420: this pass reads the whole vocabulary
        self.dv_st = None                      # patches/0420: the State whose fallback rule applies
        self.tap_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def read_weights(self, path: Path, cfg: dict) -> dict:
        """patches/0140: this rank's drafter weights from the checkpoint (sliced, 4-bit-quantized on the device), as
        ``__init__`` built them before (the prepared folder stores exactly this)."""

        r, H, KV, hd = self.rank, self.heads, self.kvh, self.hd
        dev = self.dev

        def gpu(t: torch.Tensor) -> torch.Tensor:
            return t.to(dev, torch.bfloat16).contiguous()

        quantize4 = _quantize4

        with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as f:
            def get(name: str) -> torch.Tensor:
                return f.get_tensor(name)

            fc = quantize4(gpu(get("fc.weight")))
            hidden_norm = gpu(get("hidden_norm.weight"))
            norm = gpu(get("norm.weight"))
            hproj = gpu(get("candidate_selector.hidden_projection.weight"))
            pred = get("candidate_selector.predecessor_codebook").float().numpy().copy()
            succ = get("candidate_selector.successor_codebook").float().numpy().copy()
            layers: list[DraftLayer] = []
            for i in range(int(cfg["num_hidden_layers"])):
                p = f"layers.{i}."
                q = get(p + "self_attn.q_proj.weight")[r * H * hd:(r + 1) * H * hd]
                k = get(p + "self_attn.k_proj.weight")[r * KV * hd:(r + 1) * KV * hd]
                v = get(p + "self_attn.v_proj.weight")[r * KV * hd:(r + 1) * KV * hd]
                o = get(p + "self_attn.o_proj.weight")[:, r * H * hd:(r + 1) * H * hd]
                g = get(p + "mlp.gate_proj.weight")[r * self.inter:(r + 1) * self.inter]
                u = get(p + "mlp.up_proj.weight")[r * self.inter:(r + 1) * self.inter]
                dn = get(p + "mlp.down_proj.weight")[:, r * self.inter:(r + 1) * self.inter]
                for conv in ("attention_conv", "mlp_conv"):
                    if tuple(get(p + conv + ".base_kernel").shape) != (2, 2, self.D):
                        raise ValueError(f"unexpected {conv} base kernel shape")
                layers.append(DraftLayer(
                    in_norm=gpu(get(p + "input_layernorm.weight")),
                    post_norm=gpu(get(p + "post_attention_layernorm.weight")),
                    a_base=gpu(get(p + "attention_conv.base_kernel")),
                    a_kp=quantize4(gpu(get(p + "attention_conv.kernel_projection.weight"))),
                    m_base=gpu(get(p + "mlp_conv.base_kernel")),
                    m_kp=quantize4(gpu(get(p + "mlp_conv.kernel_projection.weight"))),
                    qkv=quantize4(gpu(torch.cat((q, k, v)))),
                    kv=quantize4(gpu(torch.cat((k, v)))),
                    q_norm=gpu(get(p + "self_attn.q_norm.weight")),
                    k_norm=gpu(get(p + "self_attn.k_norm.weight")),
                    o=quantize4(gpu(o)),
                    gu=quantize4(gpu(torch.cat((g, u)))),
                    down=quantize4(gpu(dn))))
        return {"fc": fc, "hidden_norm": hidden_norm, "norm": norm, "hproj": hproj, "pred": pred, "succ": succ,
                "layers": layers}

    def nbytes(self) -> int:
        total = sum(q.nbytes() for L in self.layers for q in (L.a_kp, L.m_kp, L.qkv, L.kv, L.o, L.gu, L.down))
        return total + self.fc.nbytes() + 2 * sum(t.numel() * 2 for t in self.kc)

    @property
    def context_end(self) -> int:
        return self._end

    @context_end.setter
    def context_end(self, end: int) -> None:
        """patches/0065: moving the committed length back (a snapshot restore, a calibration rewind) on a ring
        keeps only the positions no later write reached: from ``_hi - cap`` on (``_hi`` bounds every position
        written: context rows and a block's rows past them). Older ones are masked (``lo_dev``) until the window
        moves past them, so after a rewind far behind the drafter only sees a shorter context: its drafts, never
        the verified reply, can differ from a fresh prefill's."""

        end = int(end)
        if self.ring and end < self._end:
            # positions from _hi - cap on are intact; everything from ``end`` on is written again before it is read
            lo = min(max(self._lo, self._hi - self.cap), end)
            if lo != self._lo:
                self._lo = lo
                self.lo_dev.fill_(lo)
            self._hi = end + self.block
        self._end = end
        self._hi = max(self._hi, end + self.block)

    def reset(self) -> None:
        self._end = self._hi = self._lo = 0
        self.lo_dev.zero_()
        self.pos_dev.zero_()

    # -- pieces -------------------------------------------------------------------------------------------------
    def _rotary(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = (self.pos_dev + self.ar[:rows]).to(torch.float32)
        phase = pos[:, None] * self.inv_freq[None, :]
        return phase.cos().contiguous(), phase.sin().contiguous()

    def _prep(self, qkv: torch.Tensor, L: DraftLayer, cos: torch.Tensor, sin: torch.Tensor, heads: int):
        rows = qkv.shape[0]
        hd = self.hd
        q = torch.empty((heads, rows, hd), dtype=torch.bfloat16, device=self.dev) if heads else qkv
        k = torch.empty((self.kvh, rows, hd), dtype=torch.bfloat16, device=self.dev)
        v = torch.empty_like(k)
        _prep_kernel[(rows, heads + 2 * self.kvh)](qkv, L.q_norm, L.k_norm, cos, sin, q, k, v, rows, qkv.stride(0),
                                                   self.eps, H=heads, HKV=self.kvh, HALF=hd // 2, num_warps=1)
        return q, k, v

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = x.shape[0]
        out = torch.empty((rows, self.D), dtype=torch.bfloat16, device=self.dev)
        xs = torch.empty((rows, self.D // 64), dtype=torch.float32, device=self.dev)
        glue.rmsnorm(x, weight, self.eps, out, xs)
        return out, xs

    def _row(self, x: torch.Tensor, q: qmm.Q4, xs: torch.Tensor | None = None) -> torch.Tensor:
        """A projection whose input is split over the ranks: fp32 partials added in rank order, then bf16."""

        part = _mm(x.contiguous(), q, xs, f32=True)
        if self.world == 1 or self.w.comm is None:
            return part.to(torch.bfloat16)
        got = torch.empty((self.world * part.numel(),), dtype=torch.float32, device=self.dev)
        comm_mod.fast_gather(self.w.comm, part.reshape(-1), got)        # patches/0230
        g = got.view(self.world, *part.shape)
        acc = g[0].clone()
        for i in range(1, self.world):
            acc += g[i]
        return acc.to(torch.bfloat16)

    def _layer(self, i: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        L = self.layers[i]
        rows = x.shape[0]
        normed, xs = self._norm(x, L.in_norm)
        dyn = _mm(normed, L.a_kp, xs)
        q, k, v = self._prep(_mm(_dconv(normed, dyn, L.a_base, 0, self.gs), L.qkv), L, cos, sin, self.heads)
        self.kc[i].index_copy_(1, idx, k)
        self.vc[i].index_copy_(1, idx, v)
        out = torch.empty((rows, self.heads * self.hd), dtype=torch.bfloat16, device=self.dev)
        _dattn_kernel[(self.kvh,)](q, self.kc[i], self.vc[i], out, self.pos_dev, self.lo_dev, self.window,
                                   self.hd ** -0.5,
                                   N=rows, G=self.heads // self.kvh, NH=self.heads, HD=self.hd, CAP=self.cap, BK=64,
                                   CAUSAL=self.causal, num_warps=4)
        x = _dconv(self._row(out, L.o), dyn, L.a_base, 1, self.gs, x)
        normed, xs = self._norm(x, L.post_norm)
        dyn = _mm(normed, L.m_kp, xs)
        gu = _mm(_dconv(normed, dyn, L.m_base, 0, self.gs), L.gu)
        act = torch.empty((rows, self.inter), dtype=torch.bfloat16, device=self.dev)
        axs = torch.empty((rows, self.inter // 64), dtype=torch.float32, device=self.dev)
        glue.swiglu(gu, act, axs, NO_LIMIT)
        return _dconv(self._row(act, L.down, axs), dyn, L.m_base, 1, self.gs, x)

    # -- the context --------------------------------------------------------------------------------------------
    def _taps_compute(self, n: int, count: torch.Tensor | None = None) -> None:
        """``count`` (patches/0450): the rows that count, a device int32 [1] (n is then a bound: the rows past it
        write keys past the context, which the next pass overwrites)."""

        ctx, _ = self._norm(_mm(self.tap_in[:n], self.fc), self.hidden_norm)
        cos, sin = self._rotary(n)
        idx = (self.pos_dev + self.ar[:n]) % self.cap          # patches/0065: slots (a ring or the positions)
        for i, L in enumerate(self.layers):
            _, k, v = self._prep(_mm(ctx, L.kv), L, cos, sin, 0)
            self.kc[i].index_copy_(1, idx, k)
            self.vc[i].index_copy_(1, idx, v)
        if count is None:
            self.pos_dev += n
        else:
            self.pos_dev += count.to(torch.int64)

    @torch.no_grad()
    def add_taps(self, taps: torch.Tensor) -> None:
        """Committed rows' taps [n, 5 * D] (bf16) at positions context_end, context_end + 1, ..."""

        for start in range(0, taps.shape[0], self.tap_in.shape[0]):
            part = taps[start:start + self.tap_in.shape[0]]
            n = part.shape[0]
            if not self.ring and self.context_end + n > self.cap - self.block:
                raise ValueError("drafter context past its capacity")
            self.tap_in[:n].copy_(part)
            g = self.tap_graphs.get(n)
            if g is not None:
                g.replay()
            else:
                self._taps_compute(n)
            self.context_end += n

    @torch.no_grad()
    def add_taps_dev(self, taps: torch.Tensor, count: torch.Tensor, n: int, end_hi: int) -> None:
        """patches/0450 (resident rounds): ``add_taps`` of the first ``count`` rows (a device int32 [1]) of ``taps``
        [n, taps * D] (n: a bound of the count, at most the tap buffer's rows); ``end_hi``: a bound of the context's end
        before them. The host's ``context_end`` catches up at ``resident_end``."""

        if n <= 0:
            return
        if n > self.tap_in.shape[0]:
            raise ValueError(f"resident taps: {n} rows, the tap buffer holds {self.tap_in.shape[0]}")
        if not self.ring and end_hi + n > self.cap - self.block:
            raise ValueError("drafter context past its capacity")
        self.tap_in[:n].copy_(taps[:n])
        self._taps_compute(n, count)
        self._hi = max(self._hi, end_hi + n + self.block)

    def resident_end(self, end: int) -> None:
        """patches/0450: the context's end after resident rounds (the device's ``pos_dev`` already is)."""

        self._end = int(end)
        self._hi = max(self._hi, self._end + self.block)

    # -- drafts -------------------------------------------------------------------------------------------------
    def _block_compute(self) -> None:
        """One pass over [pending, mask x (block - 1)] at the committed length: every row's top candidates
        (merged over the ranks' vocabulary halves) and the selector's projected rows."""

        n = self.block
        x = torch.empty((n, self.D), dtype=torch.bfloat16, device=self.dev)
        glue.embed(self.ids, self.w.embed, self.D, 1, x)
        cos, sin = self._rotary(n)
        idx = (self.pos_dev + self.ar[:n]) % self.cap          # patches/0065
        for i in range(len(self.layers)):
            x = self._layer(i, x, cos, sin, idx)
        h, hs = self._norm(x[1:], self.norm)
        # patches/0420: the listed rows only (unless the request's fallback rule asks for the whole vocabulary)
        logits = _mm(h, draftvocab.head_for(self.w, "dflash", self.dv_full), hs)
        vals, local = torch.topk(logits.float(), self.top_k, dim=-1)
        gids = draftvocab.ids_of(self.w, local, logits.shape[1])
        packed = torch.cat([vals, gids.view(torch.float32)], dim=1).contiguous()
        if self.world > 1 and self.w.comm is not None:
            got = torch.empty((self.world * packed.numel(),), dtype=torch.float32, device=self.dev)
            comm_mod.fast_gather(self.w.comm, packed.view(-1), got)     # patches/0230
            self.packed = got.view(self.world, n - 1, 2 * self.top_k)
        else:
            self.packed = packed.view(1, n - 1, 2 * self.top_k)
        self.proj = F.linear(h, self.hproj).float()

    @torch.no_grad()
    def capture(self) -> None:
        """CUDA graphs for the block pass and for context updates of 1..block rows (both ranks together)."""

        self.pool = torch.cuda.graph_pool_handle()
        self.reset()
        self.tap_in.zero_()
        self.ids[0] = 0
        for n in range(1, self.block + 1):
            for _ in range(2):
                self._taps_compute(n)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._taps_compute(n)
            self.tap_graphs[n] = g
            self.reset()
        dv = draftvocab.of(self.w)
        self.block_graph_full = None
        for full in (False, True) if dv is not None and dv.dflash and dv.fallback else (False,):
            self.dv_full = full                     # patches/0420: the whole-vocabulary block too
            for _ in range(2):
                self._block_compute()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._block_compute()
            if full:
                self.block_graph_full = g
            else:
                self.block_graph = g
        self.dv_full = False
        torch.cuda.synchronize()
        self.reset()

    @torch.no_grad()
    def candidates(self, pending: int, depth: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Candidate ids [depth, top_k] for the positions after ``pending``, their logits, the projected rows."""

        self.ids_host[0] = pending
        self.ids[:1].copy_(self.ids_host, non_blocking=True)
        # patches/0420: the request's fallback rule (its MTP head's window of committed tokens)
        self.dv_full = draftvocab.full(self.w, self.dv_st, "dflash")
        graph = self.block_graph_full if self.dv_full else self.block_graph
        if graph is not None:
            graph.replay()
        else:
            self._block_compute()
        g = self.packed[:, :depth].cpu()
        comm_mod.check(self.w.comm)              # patches/0230: a failed RoCE exchange raises before any draft
        k = self.top_k
        values = torch.cat([g[r, :, :k] for r in range(g.shape[0])], dim=1).numpy().astype(np.float64)
        tokens = torch.cat([g[r, :, k:].contiguous().view(torch.int32) for r in range(g.shape[0])],
                           dim=1).numpy().astype(np.int64)
        if g.shape[0] > 1:
            order = np.lexsort((tokens, -values), axis=-1)[:, :k]
            values = np.take_along_axis(values, order, axis=1)
            tokens = np.take_along_axis(tokens, order, axis=1)
        return tokens, values, self.proj[:depth].cpu().numpy().astype(np.float64)

    def chain(self, tokens: np.ndarray, values: np.ndarray, proj: np.ndarray, anchor: int, first: int,
              sampling: Sampling | None, confidence: float = 0.0, probs: list[float] | None = None) -> list[int]:
        """One candidate a position: logits plus the selector's edge from the previous pick, plus the target's
        keyed noise at that position when sampling. ``confidence`` > 0: stop once the product of the picks'
        probabilities (softmax over the candidates) falls below it; the first draft is always kept."""

        depth = tokens.shape[0]
        sampled = sampling is not None and sampling.temperature > 0
        temp = float(sampling.temperature) if sampled else 1.0
        noise = None
        if sampled:
            noise = -np.log(-np.log(uniform_rows(sampling.seed, first + np.arange(depth), tokens)))
        out: list[int] = []
        prev, chain = anchor, 1.0
        for d in range(depth):
            edge = self.succ[tokens[d]].astype(np.float64) @ (self.pred[prev].astype(np.float64) * proj[d])
            score = (values[d] + EDGE * edge) / temp
            pick = score + NOISE * noise[d] if noise is not None else score
            j = int(np.argmax(pick))
            if probs is not None:           # patches/0071: each pick's probability, for depth.DepthOptimizer
                p = np.exp(score - score.max())
                probs.append(float(p[j] / p.sum()))
            if confidence > 0:
                p = np.exp(score - score.max())
                chain *= float(p[j] / p.sum())
                if d > 0 and chain < confidence:
                    break
            prev = int(tokens[d, j])
            out.append(prev)
        return out

    def propose(self, pending: int, depth: int, sampling: Sampling | None, confidence: float = 0.0,
                probs: list[float] | None = None) -> list[int]:
        """Up to ``depth`` drafts for the positions after the pending token (which sits at context_end)."""

        depth = min(depth, self.block - 1)
        if depth < 1 or self.context_end == 0:
            return []
        tokens, values, proj = self.candidates(pending, depth)
        return self.chain(tokens, values, proj, pending, self.context_end + 1, sampling, confidence, probs)


# -- patches/0450 (GLM53_TF_GPU_ROUND ``resident``): the chain on the device -------------------------------------------
@triton.jit
def _chain_kernel(PACKED, PACKED_I, pw, PROJ, pr, PRED, SUCC, cb, I, NEXT, NPROB, slot, seed, sampled, depth, DC,
                  CONST, LOGT, EXPT, K: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr, RSEL: tl.constexpr,
                  RB: tl.constexpr, NI_: tl.constexpr, MAXD_: tl.constexpr):
    """``Drafter.chain`` for one slot after its block pass: per position the candidates' best K by (value desc, id
    asc), the selector's edge from the previous pick, the target's keyed noise when sampling (the same uniform at
    the same position), the pick and its probability; up to min(depth, CAP) picks into NEXT / NPROB, their count into
    NNEXT. Drafts only: the edge sums run in the kernel's order, not BLAS's, so a near-tie can pick otherwise than the
    host's chain; replies are unchanged either way."""

    b = I + slot * NI_
    cap = tl.minimum(depth, tl.load(b + 17))
    prev = tl.load(b + 0)
    first = tl.load(b + 9) + 1
    temp = tl.load(DC + 2)
    edge_w = tl.load(DC + 0)
    noise_w = tl.load(DC + 1)
    j = tl.arange(0, BLOCK)
    ok = j < WORLD * K
    rk = j // K
    cc = j - rk * K
    r = tl.arange(0, RB)
    okr = r < RSEL
    for d in range(0, cap):
        a = rk * pw + d * 2 * K + cc
        v = tl.load(PACKED + a, mask=ok, other=float("-inf"))
        ids = tl.load(PACKED_I + a + K, mask=ok, other=0)
        rank = tl.zeros([BLOCK], dtype=tl.int32)
        for c0 in tl.static_range(0, BLOCK, 32):
            i = c0 + tl.arange(0, 32)
            oki = i < WORLD * K
            rki = i // K
            ai = rki * pw + d * 2 * K + (i - rki * K)
            vi = tl.load(PACKED + ai, mask=oki, other=float("-inf"))
            di = tl.load(PACKED_I + ai + K, mask=oki, other=0)
            bef = (vi[None, :] > v[:, None]) | ((vi[None, :] == v[:, None]) & (di[None, :] < ids[:, None]))
            rank += tl.sum((bef & oki[None, :]).to(tl.int32), axis=1)
        keep = ok & (rank < K)
        pv = tl.load(PRED + prev.to(tl.int64) * cb + r, mask=okr, other=0.0).to(tl.float64) * \
            tl.load(PROJ + d * pr + r, mask=okr, other=0.0).to(tl.float64)
        sv = tl.load(SUCC + ids.to(tl.int64)[:, None] * cb + r[None, :], mask=keep[:, None] & okr[None, :],
                     other=0.0)
        edge = tl.sum(sv.to(tl.float64) * pv[None, :], axis=1)
        score = (v.to(tl.float64) + edge_w * edge) / temp
        pick = score
        if sampled != 0:
            u = _uniform(seed, (first + d).to(tl.int64), ids, CONST)
            pick = score + noise_w * (-_log(-_log(u, CONST, LOGT), CONST, LOGT))
        pick = tl.where(keep, pick, float("-inf"))
        best = tl.max(pick)
        rmin = tl.min(tl.where(pick == best, rank, BLOCK + 1))
        tok = tl.sum(tl.where(rank == rmin, ids, 0))
        sm = tl.max(tl.where(keep, score, float("-inf")))
        e = tl.where(keep, _exp(score - sm, CONST, EXPT), 0.0)
        p = tl.sum(tl.where(rank == rmin, e, 0.0)) / tl.sum(e)
        tl.store(NEXT + slot * MAXD_ + d, tok)
        tl.store(NPROB + slot * MAXD_ + d, p)
        prev = tok
    tl.store(b + 14, tl.maximum(cap, 0))


def chain_dev(d, pred: torch.Tensor, succ: torch.Tensor, I: torch.Tensor, NEXT: torch.Tensor, NPROB: torch.Tensor,
              slot: int, sampling, depth: int, ni: int, maxd: int) -> None:
    """patches/0450: ``_chain_kernel`` for ``d``'s last block pass (``packed`` / ``proj`` on the device)."""

    from . import gpusample

    sampled = sampling is not None and sampling.temperature > 0
    temp = float(sampling.temperature) if sampled else 1.0
    const, logt, expt = gpusample.tables(str(d.dev))
    dc = getattr(d, "_dc", None)
    if dc is None or getattr(d, "_dc_temp", None) != temp:     # EDGE, NOISE, the temperature (float64 on the device)
        dc = torch.tensor([EDGE, NOISE, temp], dtype=torch.float64, device=d.dev)
        d._dc, d._dc_temp = dc, temp
    world = d.packed.shape[0]
    K = d.top_k
    seed = gpusample._i64(int(sampling.seed) & 0xFFFFFFFFFFFFFFFF) if sampled else 0
    rsel = int(pred.shape[1])
    _chain_kernel[(1,)](d.packed, d.packed.view(torch.int32), d.packed.stride(0), d.proj, d.proj.stride(0), pred, succ,
                        pred.stride(0), I, NEXT, NPROB, int(slot), seed, int(sampled), int(depth), dc, const, logt,
                        expt, K=K, WORLD=world, BLOCK=max(32, triton.next_power_of_2(world * K)), RSEL=rsel,
                        RB=triton.next_power_of_2(rsel), NI_=ni, MAXD_=maxd, num_warps=4, enable_fp_fusion=False)
