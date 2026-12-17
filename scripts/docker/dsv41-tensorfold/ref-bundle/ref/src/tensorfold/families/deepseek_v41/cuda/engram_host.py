# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Engram's host side for DeepSeek-V4.1-Flash: the table layout, the n-gram hashes, and the rows (in memory, or
from the kit's packed per-rank shards on local NVMe with O_DIRECT sector reads).

Math reference: vLLM ``models/deepseek_v4_1/common/engram.py`` (Apache-2.0, a port of DeepSeek's
``inference/engram.py``); no code copied. engine/reference/engram.py in the development tree (unpublished) is the oracle this follows.

- Token ids map to a compressed vocabulary (99,092 ids) through the tokenizer normalizer (``token_map``).
- At position p and order n = 2..4: ``rolling = XOR_{s < n} id'[p - s] * mult[layer, s]`` (int64; a slot before the
  sequence start or an image token blocks itself and every older slot: they contribute the pad id), and head h of
  that order reads row ``rolling % prime + offset``. Primes are the next unused primes above ``engram_vocab_size - 1``
  in (layer, order, head) order; offsets are their running sums (the 24 heads' row ranges are disjoint).
- A row is 256 e4m3 values + 8 UE8M0 scales (one a 32): 264 bytes, never quantized further.
- TP: rank r owns the complete hash heads [12 r, 12 r + 12) of every layer, one contiguous row range: the kit's
  packed shard ``engram-l{layer}-r{rank}of2.bin`` (a 4,096-byte header of 6 little-endian u64: magic ``DSV41EN1``,
  layer, lo, hi, total rows, row bytes; then rows lo .. hi - 1). Only file-format facts are used, no kit code.

Exactness: a row's bytes are the file's whatever the read path, so replies never depend on I/O.
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DEAD_ID = -1
MAGIC = 0x31344E4531565344          # b"DSV41EN1" little-endian
HEADER = 4096
SECTOR = 512
ROW_BYTES = 264
VALUES = 256
NATIVE_ROWS = int(os.environ.get("TF_DSV41_ENGRAM_NATIVE_ROWS", "") or 1024)   # reads this large: the C reader


# -- layout and hashes ---------------------------------------------------------------------------------------------
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 7, 61):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


class EngramLayout:
    """Prime bucket sizes and row offsets of every (layer, order, head): ``primes`` / ``offsets`` [layers, cols]."""

    def __init__(self, cfg) -> None:
        self.layer_ids = tuple(cfg.engram_layer_ids)
        self.max_ngram = cfg.engram_max_ngram_size
        self.n_heads = cfg.engram_n_heads
        seen: set[int] = set()
        primes = []
        for _ in self.layer_ids:
            per = []
            for _ in range(self.max_ngram - 1):
                cur = cfg.engram_vocab_size - 1
                for _ in range(self.n_heads):
                    cur += 1
                    while not _is_prime(cur) or cur in seen:
                        cur += 1
                    seen.add(cur)
                    per.append(cur)
            primes.append(per)
        self.primes = torch.tensor(primes, dtype=torch.int64)
        self.offsets = torch.tensor(np.array([np.cumsum([0, *p[:-1]]) for p in primes]), dtype=torch.int64)

    @classmethod
    def from_config(cls, cfg) -> "EngramLayout":
        return cls(cfg)

    @property
    def cols(self) -> int:
        return (self.max_ngram - 1) * self.n_heads

    def total_rows(self, layer_index: int) -> int:
        return int(self.primes[layer_index].sum())

    def head_shard(self, layer_index: int, rank: int, world: int) -> tuple[int, int, int, int]:
        """(first row, end row, first head, heads) rank ``rank`` owns: complete heads, TP-major."""

        sizes = self.primes[layer_index].tolist()
        part = (len(sizes) + world - 1) // world
        h0 = rank * part
        h1 = min(h0 + part, len(sizes))
        return int(sum(sizes[:h0])), int(sum(sizes[:h1])), h0, h1 - h0


def hash_multipliers(layer_ids, max_ngram: int, compressed_vocab: int) -> torch.Tensor:
    """[layers, max_ngram] odd int64 multipliers from ``numpy.random.default_rng(10007 * layer)``."""

    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    rows = []
    for layer_id in layer_ids:
        v = np.random.default_rng(10007 * layer_id).integers(low=0, high=bound, size=(max_ngram,), dtype=np.int64)
        rows.append(torch.tensor(v * 2 + 1))
    return torch.stack(rows)


def token_map(tokenizer_json: str | Path) -> tuple[list[int], int]:
    """Token id -> compressed id with the ``tokenizers`` package (the normalizer vLLM's Engram uses)."""

    from tokenizers import Regex, Tokenizer, normalizers

    tok = Tokenizer.from_file(str(tokenizer_json))
    sentinel = ""
    norm = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, " "),
    ])
    n = tok.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * n
    for i in range(n):
        text = tok.decode([i], skip_special_tokens=False)
        if "�" in text:
            key = tok.id_to_token(i)
        else:
            normalized = norm.normalize_str(text)
            key = normalized if normalized else text
        lookup[i] = key_to_new.setdefault(key, len(key_to_new))
    return lookup, len(key_to_new)


class NgramHasher:
    """Token ids -> [T, layers, cols] int64 table rows, with an optional lookback (the ids before the window)."""

    def __init__(self, cfg, tmap) -> None:
        self.cfg = cfg
        self.layout = EngramLayout(cfg)
        self.token_map = torch.as_tensor(tmap, dtype=torch.int64)
        self.multipliers = hash_multipliers(self.layout.layer_ids, cfg.engram_max_ngram_size,
                                            cfg.engram_compressed_vocab_size)
        self.pad_id = int(self.token_map[cfg.engram_pad_token_id])

    @property
    def lookback(self) -> int:
        return self.cfg.engram_max_ngram_size - 1

    def __call__(self, ids, dead=None, lookback=None) -> torch.Tensor:
        """``ids`` [T]; ``dead`` [T] image tokens (every id past the vocabulary is one too: a virtual id); ``lookback``:
        the ids just before (oldest first; fewer than ``self.lookback`` = the sequence starts there)."""

        ids = torch.as_tensor(ids, dtype=torch.int64).reshape(-1)
        dead = torch.zeros_like(ids, dtype=torch.bool) if dead is None else torch.as_tensor(dead, dtype=torch.bool)
        lb = torch.as_tensor([] if lookback is None else lookback, dtype=torch.int64).reshape(-1)
        nb = lb.numel()
        all_ids = torch.cat([lb, ids])
        V = self.token_map.numel()
        # an id past the vocabulary is an image position (``vision_prep``'s virtual ids): DEAD, as an image token
        all_dead = torch.cat([torch.zeros(nb, dtype=torch.bool), dead]) | (all_ids >= V)
        src = torch.where(all_dead, torch.full_like(all_ids, DEAD_ID), self.token_map[all_ids.clamp(max=V - 1)])
        t = ids.numel()
        mx, nh = self.cfg.engram_max_ngram_size, self.cfg.engram_n_heads
        out = torch.empty((t, len(self.layout.layer_ids), (mx - 1) * nh), dtype=torch.int64)
        idx = torch.arange(t) + nb
        for li in range(len(self.layout.layer_ids)):
            blocked = torch.zeros(t, dtype=torch.bool)
            rolling = torch.zeros(t, dtype=torch.int64)
            for s in range(mx):
                j = idx - s
                before = j < 0
                v = torch.where(before, torch.full_like(j, self.pad_id), src[j.clamp(min=0)])
                blocked = blocked | before | (v == DEAD_ID)
                value = torch.where(blocked, torch.full_like(v, self.pad_id), v)
                rolling = rolling ^ (value * self.multipliers[li, s])
                if s > 0:
                    cols = slice((s - 1) * nh, s * nh)
                    out[:, li, cols] = rolling[:, None] % self.layout.primes[li, cols][None, :] + \
                        self.layout.offsets[li, cols][None, :]
        return out


# -- rows ----------------------------------------------------------------------------------------------------------
def dequant(raw: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    """FP8 e4m3 rows [N, 256] (uint8 or float8) + UE8M0 scales [N, 8] -> fp32: the scale byte is the exponent."""

    v = raw.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    e = scale.contiguous().view(torch.uint8).to(torch.int32)
    s = (e << 23).view(torch.float32)
    return (v.reshape(v.shape[0], -1, block) * s[..., None]).reshape(v.shape)


class HostBuffers:
    """A few reusable NumPy-owned fp32 buffers for ``dequant_host`` (G12 bug 1). A buffer goes back to the pool when
    the last user of the array handed out is gone (``weakref.finalize`` on that array, which the tensor's storage
    holds: views of the tensor keep it alive too), so a buffer is never reused while in use. Fresh buffers cost a
    ~25 MB mmap / munmap a layer a segment (page faults and SMMU TLB invalidations on GB10: G12 measured the 299K
    prefill 13-29% slower with them); kept buffers cost nothing but their RSS (``keep`` a size, 6: ~150 MB)."""

    def __init__(self, keep: int = 6) -> None:
        import threading

        self.keep = int(keep)
        self.free: dict[int, list] = {}
        self.lock = threading.Lock()
        self.stats = {"new": 0, "reused": 0, "dropped": 0}

    def take(self, n: int, width: int):
        import weakref

        cap = -(-max(1, n) // 4096) * 4096 * width             # elements: rows rounded up to 4,096
        with self.lock:
            pool = self.free.get(cap)
            buf = pool.pop() if pool else None
            self.stats["reused" if buf is not None else "new"] += 1
        if buf is None:
            buf = np.empty(cap, dtype=np.float32)
        arr = buf[:n * width].reshape(n, width)
        weakref.finalize(arr, self._give, cap, buf)
        return arr

    def _give(self, cap: int, buf) -> None:
        with self.lock:
            pool = self.free.setdefault(cap, [])
            if len(pool) < self.keep:
                pool.append(buf)
            else:
                self.stats["dropped"] += 1


BUFFERS = HostBuffers(int(os.environ.get("TF_DSV41_HOST_BUFFERS", "") or 6))


def dequant_host(raw: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    """``dequant``'s values (the same conversion and products, bit for bit) in a NumPy-owned fp32 buffer
    (``HostBuffers``): glibc memory, reused or given back wherever it is freed (``prefetch.bulk_rows``: made on a
    prefetch thread, freed on the round thread; c10's mimalloc keeps such blocks). No fp32 temporaries besides the
    result."""

    n, width = raw.shape[0], raw.shape[1]
    out = torch.from_numpy(BUFFERS.take(n, width) if BUFFERS.keep else np.empty((n, width), dtype=np.float32))
    return dequant_into(out, raw, scale, block)


def dequant_into(out: torch.Tensor, raw: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    """``dequant_host``'s arithmetic into ``out`` [n, width] fp32 (rows independent: a row block of a bigger buffer
    gets the bits the whole would, ``prefetch.bulk_rows``' G16 4K sub-reads)."""

    n = raw.shape[0]
    out.copy_(raw.contiguous().view(torch.float8_e4m3fn))
    e = scale.contiguous().view(torch.uint8).to(torch.int32)
    s = (e << 23).view(torch.float32)
    out.view(n, -1, block).mul_(s[..., None])
    return out


class MemoryRows:
    """A table held in memory: fp32 rows (tests), or FP8 bytes + UE8M0 scales."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor | None = None) -> None:
        self.weight, self.scale = weight, scale

    def rows(self, index: torch.Tensor) -> torch.Tensor:
        w = self.weight[index]
        return w.to(torch.float32) if self.scale is None else dequant(w, self.scale[index])


@dataclass(frozen=True)
class ShardHeader:
    layer: int
    lo: int
    hi: int
    total: int
    row_bytes: int


def read_header(path: str | Path) -> ShardHeader:
    with open(path, "rb") as f:
        raw = f.read(48)
    magic, layer, lo, hi, total, rb = struct.unpack("<6Q", raw)
    if magic != MAGIC:
        raise ValueError(f"{path}: not a packed Engram shard (magic {magic:#x})")
    size = os.path.getsize(path)
    if size != HEADER + (hi - lo) * rb or rb != ROW_BYTES:
        raise ValueError(f"{path}: {size} bytes / {rb}-byte rows, the header says {HEADER + (hi - lo) * rb}")
    return ShardHeader(layer, lo, hi, total, rb)


def write_shard(path: str | Path, layer: int, lo: int, rows: np.ndarray, total: int) -> ShardHeader:
    """A packed shard from rows [n, 264] uint8 (tests and tools)."""

    n, rb = rows.shape
    head = bytearray(HEADER)
    struct.pack_into("<6Q", head, 0, MAGIC, layer, lo, lo + n, total, rb)
    with open(path, "wb") as f:
        f.write(head)
        f.write(np.ascontiguousarray(rows, dtype=np.uint8).tobytes())
    return ShardHeader(layer, lo, lo + n, total, rb)


def extents(rows: np.ndarray, lo: int, row_bytes: int, gap: int = 4096) -> list[tuple[int, int, np.ndarray]]:
    """Sorted unique rows -> sector-aligned reads [(offset, length, rows in it)], merged across holes <= ``gap``."""

    if rows.size == 0:
        return []
    start = HEADER + (rows - lo) * row_bytes
    s0 = start // SECTOR * SECTOR
    s1 = -(-(start + row_bytes) // SECTOR) * SECTOR
    out, a, b, i0 = [], int(s0[0]), int(s1[0]), 0
    for i in range(1, rows.size):
        if int(s0[i]) <= b + gap:
            b = max(b, int(s1[i]))
            continue
        out.append((a, b - a, rows[i0:i]))
        a, b, i0 = int(s0[i]), int(s1[i]), i
    out.append((a, b - a, rows[i0:]))
    return out


class ShardRows:
    """One rank's packed shard of one layer, read synchronously with O_DIRECT (buffered + a page drop when the
    filesystem refuses it). ``rows`` takes global row ids this rank owns."""

    def __init__(self, path: str | Path, *, dim: int = VALUES, direct: bool = True, gap: int = 4096) -> None:
        self.path, self.dim = str(path), dim
        self.header = read_header(path)
        self.size = os.path.getsize(path)
        self.gap = gap
        self.direct = False
        flags = os.O_RDONLY
        if direct and hasattr(os, "O_DIRECT"):
            try:
                self.fd = os.open(self.path, flags | os.O_DIRECT)
                self.direct = True
            except OSError:
                self.fd = os.open(self.path, flags)
        else:
            self.fd = os.open(self.path, flags)
        self.stats = {"rows": 0, "reads": 0, "bytes": 0}

    def close(self) -> None:
        os.close(self.fd)

    def _extent(self, off: int, length: int) -> np.ndarray:
        m = mmap.mmap(-1, max(length, SECTOR))           # page aligned: what O_DIRECT needs
        view = memoryview(m)
        try:
            got = os.preadv(self.fd, [view[:length]], off)
            if got < min(length, self.size - off):
                raise OSError(f"{self.path}: short read at {off} ({got} of {length})")
            out = np.frombuffer(view[:length], dtype=np.uint8).copy()
        finally:
            view.release()
            m.close()
        if not self.direct and hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self.fd, off, length, os.POSIX_FADV_DONTNEED)
        return out

    def raw(self, index: torch.Tensor) -> np.ndarray:
        """[N, 264] uint8 records of the global rows ``index`` (any order, duplicates allowed). Prompt-sized reads
        (``NATIVE_ROWS`` or more) go through ``engram_native`` when it is built: the same bytes."""

        if index.numel() >= NATIVE_ROWS:
            from . import engram_native

            if engram_native.available():
                return engram_native.records(self, index)
        h = self.header
        want = np.asarray(index.reshape(-1).cpu().numpy(), dtype=np.int64)
        if want.size and (want.min() < h.lo or want.max() >= h.hi):
            raise ValueError(f"{self.path}: rows outside this shard [{h.lo}, {h.hi})")
        uniq, inv = np.unique(want, return_inverse=True)
        out = np.empty((uniq.size, h.row_bytes), dtype=np.uint8)
        k = 0
        for off, length, rs in extents(uniq, h.lo, h.row_bytes, self.gap):
            buf = self._extent(off, length)
            a = HEADER + (rs - h.lo) * h.row_bytes - off
            for j, aa in enumerate(a.tolist()):
                out[k + j] = buf[aa:aa + h.row_bytes]
            k += rs.size
            self.stats["reads"] += 1
            self.stats["bytes"] += length
        self.stats["rows"] += int(want.size)
        return out[inv]

    def rows(self, index: torch.Tensor) -> torch.Tensor:
        rec = torch.from_numpy(self.raw(index))
        return dequant(rec[:, :self.dim], rec[:, VALUES:VALUES + self.dim // 32])


def open_shards(root: str | Path, rank: int, world: int, layers, dim: int = VALUES) -> dict[int, ShardRows]:
    """{layer: ShardRows} of the kit's packed layout ``<root>/engram-l{layer}-r{rank}of{world}.bin``."""

    out = {}
    for ly in layers:
        f = ShardRows(Path(root) / f"engram-l{ly}-r{rank}of{world}.bin", dim=dim)
        if f.header.layer != ly:
            raise ValueError(f"{f.path}: the header says layer {f.header.layer}")
        out[ly] = f
    return out
