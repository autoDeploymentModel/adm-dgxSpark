# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Fast restarts for DeepSeek-V4.1-Flash (our GLM patch 0140's design): a boot timeline, prepared per-rank folders
read with parallel O_DIRECT readers, keyed by everything that decides their bytes.

Boot timeline. ``mark(phase)`` prints one line a phase::

    [boot] r0 +18.4s weights: prepared folder, 98.9 GB at 8.6 GB/s (11.5s) | MemFree 9.8 GiB, MemAvailable 10.4 GiB

Prepared folders. A start without one reads the node-local checkpoint, slices this rank's half (``weights.Loader``)
and builds the tree; ``cached_tree`` stores that tree (every tensor's storage bytes, dtype, shape, stride, offset;
the dataclasses around them) in one folder a rank::

    $TF_DSV41_PREPARED/<model>-<rev>/<key hash>/rank<R>/{manifest.json,data.bin}

and the next start reads it back: the same bits by construction, no slicing, no conversion. The key covers the
checkpoint (folder name / revision, file names and sizes, config.json's hash), the rank and world, torch's version,
the device type, the token map's source and the source of the code that builds the tree (``weights.py`` and this
format), so a change of any of them misses the old folder instead of reading stale weights. A folder whose manifest
does not match, or that fails to read, is ignored (the checkpoint path runs). ``python -m
tensorfold.families.deepseek_v41.cuda.fastboot prepare`` writes the folders ahead of a window;
``TF_DSV41_PREPARED_WRITE=1`` writes a missing one after a start that had to build it.

Reader. ``data.bin`` is read in 64 MiB chunks by several threads with O_DIRECT (no page cache: on GB10 the page
cache is the GPU's memory) into pinned buffers, each copied to the device on its thread's stream. Each chunk has a
SHA-256 in the manifest: ``TF_DSV41_PREPARED_VERIFY=full`` checks all, ``sample`` (default) every 16th and the last,
``off`` none; a mismatch fails the read.

No torch at import: the key, manifest and folder logic run in host-only tests.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

FORMAT = 1
CHUNK = 64 << 20                 # reader / checksum chunk; every chunk offset is a multiple of it
ALIGN = 4096                     # storage offsets and the file size (O_DIRECT)
SAMPLE_EVERY = 16
# tensorfold.families.deepseek_v41.cuda (also under ``python -m``, where __name__ is "__main__": the key must name the
# package's modules, the same key the engine computes)
PKG = __spec__.parent if __spec__ is not None and __spec__.parent else __name__.rsplit(".", 1)[0]
WEIGHT_CODE = [f"{PKG}.weights", f"{PKG}.fastboot:FORMAT"]
ENV = "TF_DSV41_PREPARED"

_IMPORT_T = time.time()
_last: list = [None]
_rank: list = [None]


# -- boot timeline -----------------------------------------------------------------------------------------------
def boot_t0() -> float:
    for var in ("TF_DSV41_LAUNCH_T0", "TF_DSV41_T0"):
        try:
            v = float(os.environ.get(var, "") or 0)
        except ValueError:
            v = 0.0
        if v > 0:
            return v
    return _IMPORT_T


def meminfo() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemFree", "MemAvailable"):
                out[k] = int(v.split()[0]) / 2 ** 20
    except OSError:
        pass
    return out


def set_rank(rank: int) -> None:
    _rank[0] = rank


def mark(phase: str, detail: str = "") -> float:
    now = time.time()
    prev = _last[0] if _last[0] is not None else boot_t0()
    _last[0] = now
    m = meminfo()
    mem = f" | MemFree {m.get('MemFree', 0):.1f} GiB, MemAvailable {m.get('MemAvailable', 0):.1f} GiB" if m else ""
    who = f"r{_rank[0]} " if _rank[0] is not None else ""
    print(f"[boot] {who}+{now - boot_t0():.1f}s {phase}{': ' + detail if detail else ''} ({now - prev:.1f}s){mem}",
          flush=True)
    return now - prev


# -- keys --------------------------------------------------------------------------------------------------------
def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def source_digest(names: list[str]) -> str:
    """SHA-256 over the source of ``module`` or ``module:qualname`` objects: the code that builds the tree."""

    h = hashlib.sha256()
    for name in names:
        mod_name, _, qual = name.partition(":")
        mod = importlib.import_module(mod_name)
        obj: Any = mod
        for part in filter(None, qual.split(".")):
            obj = getattr(obj, part)
        if not qual:
            src = Path(mod.__file__).read_text()
        elif inspect.isclass(obj) or inspect.isfunction(obj):
            src = inspect.getsource(obj)
        else:
            src = repr(obj)
        h.update(name.encode() + b"\0" + src.encode() + b"\0")
    return h.hexdigest()


def model_rev(model_dir: str | Path) -> str:
    """``<repo>-<revision>`` for a Hugging Face snapshot, else the folder's name."""

    parts = Path(str(model_dir)).parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return f"{parts[-3][len('models--'):]}-{parts[-1][:12]}"
    return Path(model_dir).name or "model"


def files_ident(model_dir: str | Path) -> list:
    d = Path(model_dir)
    files = [[f.name, f.stat().st_size] for f in sorted(d.glob("*.safetensors"))]
    cfg = d / "config.json"
    return [files, hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.exists() else ""]


def weights_key(model_dir: str | Path, rank: int, world: int, *, device: str = "cuda", extra: dict | None = None
                ) -> dict:
    import torch

    key = {"format": FORMAT, "what": "weights", "model": model_rev(model_dir), "files": files_ident(model_dir),
           "rank": int(rank), "world": int(world), "torch": torch.__version__,
           "device": str(torch.device(device).type), "code": source_digest(WEIGHT_CODE)}
    key.update(extra or {})
    return key


def prepared_root(env: dict | None = None) -> Path | None:
    v = (os.environ if env is None else env).get(ENV, "").strip()
    return None if v.lower() in ("", "0", "off", "no", "false") else Path(v)


def write_enabled() -> bool:
    return os.environ.get(f"{ENV}_WRITE", "0").strip().lower() in ("1", "on", "yes", "true")


def folder(root: Path, key: dict) -> Path:
    return Path(root) / key["model"] / digest(key)[:16] / f"rank{key['rank']}"


def valid(d: Path, key: dict) -> tuple[bool, str]:
    man = d / "manifest.json"
    if not man.is_file():
        return False, "no folder"
    try:
        m = json.loads(man.read_text())
    except (OSError, ValueError) as exc:
        return False, f"unreadable manifest ({exc})"
    if m.get("format") != FORMAT:
        return False, f"format {m.get('format')} != {FORMAT}"
    if m.get("key_hash") != digest(key):
        diff = sorted(k for k in set(key) | set(m.get("key", {})) if key.get(k) != m.get("key", {}).get(k))
        return False, f"key differs ({', '.join(diff) or 'hash'})"
    data = d / "data.bin"
    if not data.is_file() or data.stat().st_size != m.get("file_size"):
        return False, "data file missing or truncated"
    return True, "ok"


# -- flatten / rebuild -------------------------------------------------------------------------------------------
class _Flat:
    def __init__(self) -> None:
        self.storages: list = []
        self.index: dict = {}

    def storage(self, t) -> int:
        st = t.untyped_storage()
        k = (t.device.type, t.device.index, st.data_ptr(), st.nbytes())
        if k not in self.index:
            self.index[k] = len(self.storages)
            self.storages.append((st, st.nbytes(), t.device.type))
        return self.index[k]

    def enc(self, x: Any) -> Any:
        import dataclasses

        import torch

        if x is None or isinstance(x, (bool, int, float, str)):
            return {"P": x}
        if isinstance(x, torch.Tensor):
            return {"T": self.storage(x), "dtype": str(x.dtype).removeprefix("torch."), "shape": list(x.shape),
                    "stride": list(x.stride()), "off": int(x.storage_offset()), "dev": x.device.type}
        if isinstance(x, list):
            return {"L": [self.enc(v) for v in x]}
        if isinstance(x, tuple):
            return {"U": [self.enc(v) for v in x]}
        if isinstance(x, dict):
            if not all(isinstance(k, (str, int)) for k in x):
                raise TypeError("dict keys must be str or int")
            return {"D": [[k, self.enc(v)] for k, v in x.items()]}
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            cls = type(x)
            if not cls.__module__.startswith("tensorfold."):
                raise TypeError(f"{cls.__module__}.{cls.__qualname__} is not a TensorFold dataclass")
            return {"O": f"{cls.__module__}:{cls.__qualname__}", "f": {k: self.enc(v) for k, v in vars(x).items()}}
        raise TypeError(f"cannot store a {type(x).__module__}.{type(x).__qualname__} in a prepared folder")


def _find_class(path: str):
    mod, _, qual = path.partition(":")
    if not mod.startswith("tensorfold."):
        raise ValueError(f"refusing to build {path}")
    obj: Any = importlib.import_module(mod)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def _dec(x: dict, bufs: list) -> Any:
    import torch

    if "P" in x:
        return x["P"]
    if "T" in x:
        buf = bufs[x["T"]]
        t = torch.empty(0, dtype=getattr(torch, x["dtype"]), device=buf.device)
        t.set_(buf.untyped_storage(), x["off"], x["shape"], x["stride"])
        return t
    if "L" in x:
        return [_dec(v, bufs) for v in x["L"]]
    if "U" in x:
        return tuple(_dec(v, bufs) for v in x["U"])
    if "D" in x:
        return {k: _dec(v, bufs) for k, v in x["D"]}
    if "O" in x:
        cls = _find_class(x["O"])
        obj = cls.__new__(cls)
        for k, v in x["f"].items():
            object.__setattr__(obj, k, _dec(v, bufs))
        return obj
    raise ValueError(f"bad node {list(x)[:3]}")


# -- write -------------------------------------------------------------------------------------------------------
def _drop_cache(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)


def save(obj: Any, d: Path, key: dict) -> dict:
    """``obj``'s tensors (storage bytes) and structure into ``d`` (a sibling first, then renamed)."""

    import torch

    flat = _Flat()
    tree = flat.enc(obj)
    d = Path(d)
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.parent / f".{d.name}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    storages, offset = [], 0
    for _, nbytes, dev in flat.storages:
        storages.append({"offset": offset, "nbytes": nbytes, "dev": dev})
        offset += -(-nbytes // ALIGN) * ALIGN
    stage = torch.empty(CHUNK, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    stage_np = stage.numpy()
    sums: list[str] = []
    h, filled = hashlib.sha256(), 0
    t0 = time.perf_counter()

    def hashed(mv) -> None:
        nonlocal h, filled
        pos = 0
        while pos < len(mv):
            n = min(len(mv) - pos, CHUNK - filled)
            h.update(mv[pos:pos + n])
            filled, pos = filled + n, pos + n
            if filled == CHUNK:
                sums.append(h.hexdigest())
                h, filled = hashlib.sha256(), 0

    zeros = bytes(ALIGN)
    with open(tmp / "data.bin", "wb", buffering=0) as f:
        fd, since_sync = f.fileno(), 0
        for st, nbytes, _ in flat.storages:
            src = torch.empty(0, dtype=torch.uint8, device=st.device)
            src.set_(st, 0, (nbytes,), (1,))
            pos = 0
            while pos < nbytes:
                n = min(CHUNK, nbytes - pos)
                stage[:n].copy_(src[pos:pos + n])
                mv = memoryview(stage_np)[:n]
                f.write(mv)
                hashed(mv)
                pos, since_sync = pos + n, since_sync + n
                if since_sync >= 1 << 30:                 # keep the page cache (GPU memory on GB10) small
                    os.fdatasync(fd)
                    _drop_cache(fd)
                    since_sync = 0
            pad = -nbytes % ALIGN
            if pad:
                f.write(zeros[:pad])
                hashed(memoryview(zeros)[:pad])
        os.fdatasync(fd)
        _drop_cache(fd)
    if filled:
        sums.append(h.hexdigest())
    del stage, stage_np
    _release_pinned()
    manifest = {"format": FORMAT, "key": key, "key_hash": digest(key), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "file_size": offset, "chunk": CHUNK, "chunk_sha256": sums, "storages": storages, "tree": tree}
    (tmp / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    dt = time.perf_counter() - t0
    print(f"[tensorfold] prepared folder written: {d} ({offset / 1e9:.1f} GB in {dt:.1f}s)", flush=True)
    return manifest


# -- read --------------------------------------------------------------------------------------------------------
def _release_pinned() -> None:
    """Hand the staging buffers' pinned memory back (on GB10 it is GPU memory)."""

    import torch

    try:
        torch._C._host_emptyCache()
    except (AttributeError, RuntimeError):
        pass


def _plan(storages: list[dict], size: int) -> list[list[tuple[int, int, int, int]]]:
    """Per chunk k: (storage, byte offset in it, offset in the chunk, bytes)."""

    plan: list[list[tuple[int, int, int, int]]] = [[] for _ in range(-(-size // CHUNK))]
    for i, s in enumerate(storages):
        a, n, pos = s["offset"], s["nbytes"], 0
        while pos < n:
            k, within = divmod(a + pos, CHUNK)
            m = min(n - pos, CHUNK - within)
            plan[k].append((i, pos, within, m))
            pos += m
    return plan


def verify_mode() -> str:
    v = os.environ.get(f"{ENV}_VERIFY", "sample").strip().lower() or "sample"
    if v not in ("full", "sample", "off"):
        raise ValueError(f"{ENV}_VERIFY={v!r}: expected full, sample or off")
    return v


def _open(path: Path) -> tuple[int, bool]:
    if hasattr(os, "O_DIRECT") and os.environ.get(f"{ENV}_DIRECT", "1").strip() != "0":
        try:
            return os.open(path, os.O_RDONLY | os.O_DIRECT), True
        except OSError:
            pass
    return os.open(path, os.O_RDONLY), False


def read(d: Path, device: str = "cuda", threads: int | None = None) -> tuple[Any, dict]:
    """The object ``save`` stored in ``d`` with its tensors on ``device``, and read stats."""

    import mmap

    import torch

    d = Path(d)
    m = json.loads((d / "manifest.json").read_text())
    storages, size, sums = m["storages"], int(m["file_size"]), m["chunk_sha256"]
    if int(m.get("chunk", CHUNK)) != CHUNK:
        raise ValueError(f"{d}: chunk {m.get('chunk')} != {CHUNK}")
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    t0 = time.perf_counter()
    bufs = [torch.empty(s["nbytes"], dtype=torch.uint8, device=dev if s["dev"] != "cpu" else "cpu") for s in storages]
    plan = _plan(storages, size)
    mode = verify_mode()
    n_threads = max(1, min(int(threads or os.environ.get(f"{ENV}_THREADS", "") or 8), max(1, len(plan))))
    nxt, lock, errors, verified, direct_all = [0], threading.Lock(), [], [0], [True]

    def worker() -> None:
        try:
            stream = torch.cuda.Stream(device=dev) if cuda else None
            if cuda:
                stage = [torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            else:
                stage = [torch.frombuffer(mmap.mmap(-1, CHUNK), dtype=torch.uint8) for _ in range(2)]
            fd, direct = _open(d / "data.bin")
            if direct and any(b.data_ptr() % ALIGN for b in stage):
                os.close(fd)
                fd, direct = os.open(d / "data.bin", os.O_RDONLY), False
            direct_all[0] &= direct
            events: list = [None, None]
            which = 0
            try:
                while True:
                    with lock:
                        k = nxt[0]
                        nxt[0] += 1
                    if k >= len(plan) or errors:
                        break
                    if events[which] is not None:
                        events[which].synchronize()
                    buf = stage[which]
                    mv = memoryview(buf.numpy())
                    off, want = k * CHUNK, min(CHUNK, size - k * CHUNK)
                    got = 0
                    while got < want:
                        r = os.preadv(fd, [mv[got:want]], off + got)
                        if r <= 0:
                            raise OSError(f"{d / 'data.bin'}: short read at {off + got}")
                        got += r
                    if not direct:
                        _drop_cache(fd, off, want)
                    if mode == "full" or (mode == "sample" and (k % SAMPLE_EVERY == 0 or k == len(plan) - 1)):
                        if hashlib.sha256(mv[:want]).hexdigest() != sums[k]:
                            raise ValueError(f"{d / 'data.bin'}: chunk {k} checksum mismatch")
                        with lock:
                            verified[0] += 1
                    if cuda:
                        with torch.cuda.stream(stream):
                            for i, a, s, n in plan[k]:
                                bufs[i][a:a + n].copy_(buf[s:s + n], non_blocking=bufs[i].is_cuda)
                            ev = torch.cuda.Event()
                            ev.record(stream)
                        events[which] = ev
                        which ^= 1
                    else:
                        for i, a, s, n in plan[k]:
                            bufs[i][a:a + n].copy_(buf[s:s + n])
                for ev in events:
                    if ev is not None:
                        ev.synchronize()
            finally:
                os.close(fd)
        except BaseException as exc:  # noqa: BLE001 - reported by the caller
            errors.append(exc)

    pool = [threading.Thread(target=worker, name=f"tf-dsv41-prepared-{i}", daemon=True) for i in range(n_threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    if cuda:
        torch.cuda.synchronize(dev)
        _release_pinned()
    if errors:
        raise errors[0]
    obj = _dec(m["tree"], bufs)
    dt = time.perf_counter() - t0
    return obj, {"bytes": size, "seconds": dt, "gbps": size / 1e9 / max(dt, 1e-9), "direct": direct_all[0],
                 "verified": verified[0], "chunks": len(plan), "threads": n_threads}


def _kind(d: Path) -> tuple:
    """(what, part) of a folder's key: the weights tree and the DSpark drafter's share the model's root."""

    try:
        k = json.loads((d / "manifest.json").read_text()).get("key", {})
    except (OSError, ValueError):
        return (None, None)
    return (k.get("what"), k.get("part"))


def prune(d: Path, keep: int = 1) -> None:
    """Remove this rank's older key folders of the same model and kind beyond the ``keep`` newest (~100 GB each).
    Only the same kind: G3 found the drafter's folder pruning the weights' (and back), so every boot rebuilt
    101.8 GB from the checkpoint (~300 s)."""

    kind = _kind(d)
    olds = sorted((p for p in d.parent.parent.glob(f"*/{d.name}") if p != d and (p / "manifest.json").exists()
                   and _kind(p) == kind),
                  key=lambda p: (p / "manifest.json").stat().st_mtime, reverse=True)
    for p in olds[max(keep - 1, 0):]:
        shutil.rmtree(p, ignore_errors=True)
        try:
            p.parent.rmdir()
        except OSError:
            pass
        print(f"[tensorfold] removed an older prepared folder: {p}", flush=True)


def cached_tree(what: str, key: dict, build: Callable[[], Any], device: str = "cuda") -> Any:
    """``build()``'s result, from the prepared folder for ``key`` when a valid one exists; else built (and written
    when ``TF_DSV41_PREPARED_WRITE=1``)."""

    root = prepared_root()
    if root is None:
        return build()
    d = folder(root, key)
    ok, why = valid(d, key)
    if ok:
        try:
            obj, st = read(d, device)
            print(f"[tensorfold] {what}: prepared folder {d}, {st['bytes'] / 1e9:.1f} GB in {st['seconds']:.1f}s "
                  f"({st['gbps']:.1f} GB/s, {st['threads']} threads, {'O_DIRECT' if st['direct'] else 'buffered'}, "
                  f"{st['verified']}/{st['chunks']} chunks verified)", flush=True)
            return obj
        except Exception as exc:  # noqa: BLE001 - any failure: build as without a folder
            print(f"[tensorfold] {what}: prepared folder {d} unusable ({type(exc).__name__}: {exc}); building from "
                  "the checkpoint", file=sys.stderr, flush=True)
    else:
        print(f"[tensorfold] {what}: no usable prepared folder ({why}): building from the checkpoint"
              + ("; will write it" if write_enabled() else ""), flush=True)
    obj = build()
    if write_enabled():
        try:
            save(obj, d, key)
            prune(d)
        except Exception as exc:  # noqa: BLE001 - serving does not depend on the folder
            print(f"[tensorfold] {what}: could not write {d} ({type(exc).__name__}: {exc})", file=sys.stderr,
                  flush=True)
    return obj


# -- prepare ahead of a window -----------------------------------------------------------------------------------
def prepare(model_dir: Path, rank: int, world: int, root: Path, *, force: bool = False, device: str = "cuda") -> int:
    """Build this rank's tree from the checkpoint and write its folder (on the node that serves the rank)."""

    from . import weights as W
    from .config import Config
    from .engine import token_map_for

    cfg = Config.from_file(Path(model_dir) / "config.json")
    tmap, tm_ident = token_map_for(Path(model_dir), cfg)
    key = weights_key(model_dir, rank, world, device=device, extra={"token_map": tm_ident})
    d = folder(root, key)
    ok, why = valid(d, key)
    if ok and not force:
        print(f"[tensorfold] prepared folder current: {d}", flush=True)
        return 0
    t0 = time.perf_counter()
    tree = W.Loader(cfg, W.Shards(model_dir), rank, world, device, W.bias_vl_source()).load(token_map=tmap)
    print(f"[tensorfold] rank {rank}: {tree.nbytes() / 1e9:.1f} GB built in {time.perf_counter() - t0:.0f}s "
          f"({why})", flush=True)
    save(tree, d, key)
    prune(d)
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash prepared folders")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="write this rank's prepared folder")
    p.add_argument("model_dir")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--root", default=os.environ.get(ENV, ""))
    p.add_argument("--force", action="store_true")
    c = sub.add_parser("check", help="whether this rank's folder is current (exit 0) or why not (exit 1)")
    c.add_argument("model_dir")
    c.add_argument("--rank", type=int, required=True)
    c.add_argument("--world", type=int, default=2)
    c.add_argument("--root", default=os.environ.get(ENV, ""))
    a = ap.parse_args(argv)
    if not a.root:
        raise SystemExit(f"--root or {ENV} names the prepared folders' root")
    if a.cmd == "prepare":
        return prepare(Path(a.model_dir), a.rank, a.world, Path(a.root), force=a.force)
    from .config import Config
    from .engine import token_map_for

    _, ident = token_map_for(Path(a.model_dir), Config.from_file(Path(a.model_dir) / "config.json"))
    key = weights_key(a.model_dir, a.rank, a.world, extra={"token_map": ident})
    ok, why = valid(folder(Path(a.root), key), key)
    print(f"{folder(Path(a.root), key)}: {why}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
