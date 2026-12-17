"""Fast restarts (patches/0140): a boot timeline, prepared rank folders, a parallel O_DIRECT reader and a
calibration cache.

Boot timeline. ``mark(phase)`` prints one line a phase on each rank::

    [boot] r0 +41.2s weights: prepared folder, 81.9 GB at 9.1 GB/s (9.0s) | MemFree 30.1 GiB, MemAvailable 31.0 GiB

``+`` counts from the launcher's ``docker run`` (GLM53_TF_LAUNCH_T0, scripts/serve.sh), else from the container's
entrypoint (GLM53_TF_T0), else from this module's import; the bracket is the phase's own time.

Prepared rank folders. Every start used to rebuild the same GPU weights: slice this rank's half out of the full
EXL3 checkpoint (reading ~1/3 more than the half), re-quantize the BF16 non-experts (GLM53_TF_NONEXPERT=q4mse, a
clip search), stack and tile them, and 4-bit-quantize the DFlash2 drafter. ``cached_tree`` stores what
``weights.load`` (and the drafter's weight reader) returned, the objects exactly as built (every tensor's storage
bytes, dtype, shape, stride and offset; the dataclasses around them), in one folder a rank::

    $GLM53_TF_PREPARED/<model>-<rev>/<key hash>/rank<R>/{manifest.json,data.bin}

and the next start reads that folder back instead: the same bits by construction (a stored tensor is the built
tensor's bytes), with no conversion at all. The key covers everything that decides the bits: the checkpoint (its
revision, file names and sizes, config.json), the rank, GLM53_TF_NONEXPERT (patches/0470: with GLM53_TF_NONEXPERT_MAP
resolved per module class, ``weights.precision_key``), torch's version, the device type and
the source of every function and class that builds the weights (``weights.py``, the quantizers, the EXL3 word
layout, the split rules, the drafter's reader), so a patch that changes any of them misses the old folder instead of
reading stale weights. A folder whose manifest does not match, or that fails to read, is ignored (the checkpoint
path runs). ``prepare`` (``scripts/prepare.sh``) writes the folders once, on each node's GPU (the quantizers run
there, so the prepared bits are the serving bits); GLM53_TF_PREPARED_WRITE=1 also writes a missing folder after
a start that had to build it.

Reader. ``data.bin`` is read in 64 MiB chunks by several threads with O_DIRECT (no page cache: on GB10 the page
cache is the GPU's memory, and CUDA's free memory is MemFree) into pinned buffers, then copied to the device on a
stream per thread; each chunk's piece of each storage is one async copy. No file-backed mmap is ever handed to
CUDA. Each chunk has a SHA-256 in the manifest: GLM53_TF_PREPARED_VERIFY=full checks all of them, ``sample``
(default) every 16th, ``off`` none; a mismatch fails the read (and the start falls back to the checkpoint).

Calibration cache. ``GlmEngine._calibrate`` times verify windows and drafters (~10-30 s of every start). With
GLM53_TF_CALIB=cached rank 0 looks the table up under a key built from both ranks' identities (image, torch, GPU,
clock cap, every GLM53_TF_* knob, context and drafter) and shares it; a miss measures as ``real`` and stores it.
GLM53_TF_CALIB=real always measures (and refreshes the stored table).

No torch at import: the key, manifest and cache logic run in host-only tests.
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
CHUNK = 64 << 20                 # reader / checksum chunk (bytes); every chunk offset is a multiple of it
ALIGN = 4096                     # storage offsets and the file size (O_DIRECT)
SAMPLE_EVERY = 16                # GLM53_TF_PREPARED_VERIFY=sample: every 16th chunk (and the last)

_IMPORT_T = time.time()
_last = [None]
_rank = [None]


# -- boot timeline -------------------------------------------------------------------------------------------------
def boot_t0() -> float:
    for var in ("GLM53_TF_LAUNCH_T0", "GLM53_TF_T0"):
        try:
            v = float(os.environ.get(var, "") or 0)
        except ValueError:
            v = 0.0
        if v > 0:
            return v
    return _IMPORT_T


def meminfo() -> dict[str, float]:
    """/proc/meminfo in GiB (MemFree: what CUDA can still allocate on GB10; MemAvailable adds reclaimable cache)."""

    out: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemFree", "MemAvailable", "Cached"):
                out[k] = int(v.split()[0]) / 2 ** 20
    except OSError:
        pass
    return out


def set_rank(rank: int) -> None:
    _rank[0] = rank


def mark(phase: str, detail: str = "") -> float:
    """One timeline line: seconds since the launch, the phase, its own seconds (since the previous mark), memory.
    Returns the phase's seconds."""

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
    """SHA-256 over the source of ``module`` or ``module:qualname`` objects (the module's file bytes when inspect
    cannot read them): the code that builds the weights."""

    h = hashlib.sha256()
    for name in names:
        mod_name, _, qual = name.partition(":")
        mod = importlib.import_module(mod_name)
        obj: Any = mod
        for part in filter(None, qual.split(".")):
            obj = getattr(obj, part)
        if not qual:
            src = Path(mod.__file__).read_text() if getattr(mod, "__file__", None) else repr(mod)
        elif inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismethod(obj):
            try:
                src = inspect.getsource(obj)
            except (OSError, TypeError):
                src = Path(mod.__file__).read_text()
        else:
            src = repr(obj)
        h.update(stored_name(name).encode() + b"\0" + src.replace(PKG, KEY_PKG).encode() + b"\0")
    return h.hexdigest()


PKG = __name__.rsplit(".", 1)[0]          # tensorfold.families.glm5_next.spark
# Prepared folders are keyed and written under the package name this engine had on the 0.3.4 layout, so images of
# either layout share their folders (same code, same key) and read each other's: the classes a folder names resolve
# to this package's.
KEY_PKG = "tensorfold.families.glm5_next.cuda"


def stored_name(name: str) -> str:
    """``name`` (a module, or ``module:qualname``) as prepared folders key and record it."""

    return KEY_PKG + name[len(PKG):] if name == PKG or name.startswith((PKG + ".", PKG + ":")) else name


def loaded_name(name: str) -> str:
    """A module recorded in a prepared folder, as imported here."""

    return PKG + name[len(KEY_PKG):] if name == KEY_PKG or name.startswith(KEY_PKG + ".") else name


WEIGHT_CODE = [f"{PKG}.weights", f"{PKG}.split", f"{PKG}.fastboot:FORMAT",
               f"{PKG}.qmm:Q4", f"{PKG}.qmm:B16", f"{PKG}.qmm:Experts", f"{PKG}.qmm:tile_words", f"{PKG}.qmm:as_i32",
               f"{PKG}.qmm:make_q4", f"{PKG}.qmm:stack_q4", f"{PKG}.qmm:make_b16", f"{PKG}.qmm:stack_b16",
               f"{PKG}.qmm:quantize4", f"{PKG}.qmm:_clip_search", f"{PKG}.qmm:make_experts",
               f"{PKG}.exl3_mm:words", f"{PKG}.exl3_mm:Exl3Experts",
               # patches/0470: the 8-bit format and its quantizer
               f"{PKG}.qmm:Q8", f"{PKG}.qmm:Q8_GS", f"{PKG}.qmm:q8_group", f"{PKG}.qmm:q8_scales",
               f"{PKG}.qmm:quantize8"]
DRAFTER_CODE = [f"{PKG}.fastboot:FORMAT", f"{PKG}.dflash2:DraftLayer", f"{PKG}.dflash2:Drafter.read_weights",
                f"{PKG}.dflash2:_quantize4", f"{PKG}.qmm:Q4", f"{PKG}.qmm:tile_words", f"{PKG}.qmm:make_q4",
                f"{PKG}.qmm:quantize4", f"{PKG}.qmm:_clip_search"]


def model_rev(model_dir: str | Path) -> str:
    """``<repo>-<revision>`` for a Hugging Face snapshot (models--org--name/snapshots/<rev>), else the folder name."""

    p = Path(model_dir).resolve() if Path(model_dir).exists() else Path(model_dir)
    parts = Path(str(model_dir)).parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return f"{parts[-3][len('models--'):]}-{parts[-1][:12]}"
    return p.name or "model"


def files_ident(model_dir: str | Path, pattern: str = "*.safetensors") -> list:
    """The checkpoint's weight files (name, size) and config.json's hash: a changed checkpoint is a new key."""

    d = Path(model_dir)
    files = [[f.name, f.stat().st_size] for f in sorted(d.glob(pattern))]
    cfg = d / "config.json"
    return [files, hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.exists() else ""]


def weights_key(model_dir: str | Path, rank: int, *, device: str = "cuda", extra: dict | None = None) -> dict:
    import torch

    from . import weights

    key = {"format": FORMAT, "what": "weights", "model": model_rev(model_dir), "files": files_ident(model_dir),
           "rank": int(rank), "world": 2, "nonexpert": weights.precision_key(), "torch": torch.__version__,
           "device": str(torch.device(device).type), "code": source_digest(WEIGHT_CODE)}
    key.update(extra or {})
    return key


def drafter_key(draft_dir: str | Path, rank: int, world: int, *, device: str = "cuda") -> dict:
    import torch

    return {"format": FORMAT, "what": "drafter", "model": model_rev(draft_dir), "files": files_ident(draft_dir),
            "rank": int(rank), "world": int(world), "torch": torch.__version__,
            "device": str(torch.device(device).type), "code": source_digest(DRAFTER_CODE)}


# -- where ---------------------------------------------------------------------------------------------------------
def prepared_root() -> Path | None:
    """GLM53_TF_PREPARED: the prepared folders' root (empty / 0 / off: never read or write them)."""

    v = os.environ.get("GLM53_TF_PREPARED", "").strip()
    if v.lower() in ("", "0", "off", "no", "false"):
        return None
    return Path(v)


def write_enabled() -> bool:
    return os.environ.get("GLM53_TF_PREPARED_WRITE", "0").strip().lower() in ("1", "on", "yes", "true")


def folder(root: Path, key: dict) -> Path:
    what = "" if key.get("what") == "weights" else f"{key.get('what')}-"
    return Path(root) / f"{what}{key['model']}" / digest(key)[:16] / f"rank{key['rank']}"


def valid(d: Path, key: dict) -> tuple[bool, str]:
    """A folder's manifest matches ``key`` and its data file has the recorded size (checksums: ``read``)."""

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


# -- flatten / rebuild ---------------------------------------------------------------------------------------------
class _Flat:
    def __init__(self) -> None:
        self.storages: list = []            # (tensor-like with the storage, nbytes, device type) in first-use order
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

        import numpy as np
        import torch

        if x is None or isinstance(x, (bool, int, float, str)):
            return {"P": x}
        if isinstance(x, torch.Tensor):
            return {"T": self.storage(x), "dtype": str(x.dtype).removeprefix("torch."), "shape": list(x.shape),
                    "stride": list(x.stride()), "off": int(x.storage_offset()), "dev": x.device.type}
        if isinstance(x, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(x))
            return {"N": self.storage(t), "dtype": str(x.dtype), "shape": list(x.shape)}
        if isinstance(x, torch.device):
            return {"dev": x.type}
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
            return {"O": f"{stored_name(cls.__module__)}:{cls.__qualname__}",
                    "f": {k: self.enc(v) for k, v in vars(x).items()}}
        raise TypeError(f"cannot store a {type(x).__module__}.{type(x).__qualname__} in a prepared folder")


def _find_class(path: str):
    mod, _, qual = path.partition(":")
    if not mod.startswith("tensorfold."):
        raise ValueError(f"refusing to build {path}")
    obj: Any = importlib.import_module(loaded_name(mod))
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def _dec(x: dict, bufs: list, device) -> Any:
    import numpy as np
    import torch

    if "P" in x:
        return x["P"]
    if "T" in x:
        buf = bufs[x["T"]]
        dt = getattr(torch, x["dtype"])
        t = torch.empty(0, dtype=dt, device=buf.device)
        t.set_(buf.untyped_storage(), x["off"], x["shape"], x["stride"])
        return t
    if "N" in x:
        return bufs[x["N"]].numpy().view(np.dtype(x["dtype"])).reshape(x["shape"])
    if "dev" in x:
        return torch.device(device) if x["dev"] != "cpu" else torch.device("cpu")
    if "L" in x:
        return [_dec(v, bufs, device) for v in x["L"]]
    if "U" in x:
        return tuple(_dec(v, bufs, device) for v in x["U"])
    if "D" in x:
        return {k: _dec(v, bufs, device) for k, v in x["D"]}
    if "O" in x:
        cls = _find_class(x["O"])
        obj = cls.__new__(cls)
        for k, v in x["f"].items():
            object.__setattr__(obj, k, _dec(v, bufs, device))
        return obj
    raise ValueError(f"bad node {list(x)[:3]}")


# -- write ---------------------------------------------------------------------------------------------------------
def save(obj: Any, d: Path, key: dict) -> dict:
    """``obj``'s tensors (storage bytes) and structure into ``d`` (written to a sibling first, then renamed)."""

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
    size = offset
    sums: list[str] = []
    pinned = torch.cuda.is_available()
    stage = torch.empty(CHUNK, dtype=torch.uint8, pin_memory=pinned)
    stage_np = stage.numpy()
    t0 = time.perf_counter()
    h = hashlib.sha256()
    filled = 0                   # bytes of the current checksum chunk hashed so far

    def hashed(mv) -> None:
        nonlocal h, filled
        pos = 0
        while pos < len(mv):
            n = min(len(mv) - pos, CHUNK - filled)
            h.update(mv[pos:pos + n])
            filled += n
            pos += n
            if filled == CHUNK:
                sums.append(h.hexdigest())
                h, filled = hashlib.sha256(), 0

    zeros = bytes(ALIGN)
    with open(tmp / "data.bin", "wb", buffering=0) as f:
        fd = f.fileno()
        written_since_sync = 0
        for (st, nbytes, _), info in zip(flat.storages, storages):
            src = torch.empty(0, dtype=torch.uint8, device=st.device)
            src.set_(st, 0, (nbytes,), (1,))
            pos = 0
            while pos < nbytes:
                n = min(CHUNK, nbytes - pos)
                stage[:n].copy_(src[pos:pos + n])
                mv = memoryview(stage_np)[:n]
                f.write(mv)
                hashed(mv)
                pos += n
                written_since_sync += n
                if written_since_sync >= 1 << 30:        # keep the page cache (GPU memory on GB10) small
                    os.fdatasync(fd)
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    written_since_sync = 0
            pad = -nbytes % ALIGN
            if pad:
                f.write(zeros[:pad])
                hashed(memoryview(zeros)[:pad])
        os.fdatasync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    if filled:
        sums.append(h.hexdigest())
    del stage, stage_np
    if pinned:
        _release_pinned()
    manifest = {"format": FORMAT, "key": key, "key_hash": digest(key), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "file_size": size, "chunk": CHUNK, "chunk_sha256": sums, "storages": storages, "tree": tree}
    (tmp / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    dt = time.perf_counter() - t0
    print(f"[tensorfold] prepared folder written: {d} ({size / 1e9:.1f} GB in {dt:.1f}s, "
          f"{size / 1e9 / max(dt, 1e-9):.1f} GB/s)", flush=True)
    return manifest


# -- read ----------------------------------------------------------------------------------------------------------
def _release_pinned() -> None:
    """Hand the staging buffers' pinned memory back (torch's host allocator keeps freed pinned blocks cached; on
    GB10 that is GPU memory for the life of the server)."""

    import torch

    try:
        torch._C._host_emptyCache()
    except (AttributeError, RuntimeError):
        pass


def _plan(storages: list[dict], size: int) -> list[list[tuple[int, int, int, int]]]:
    """Per chunk k (file bytes [k CHUNK, (k + 1) CHUNK)): (storage, byte offset in it, offset in the chunk, bytes)."""

    plan: list[list[tuple[int, int, int, int]]] = [[] for _ in range(-(-size // CHUNK))]
    for i, s in enumerate(storages):
        a, n = s["offset"], s["nbytes"]
        pos = 0
        while pos < n:
            k, within = divmod(a + pos, CHUNK)
            m = min(n - pos, CHUNK - within)
            plan[k].append((i, pos, within, m))
            pos += m
    return plan


def verify_mode() -> str:
    v = os.environ.get("GLM53_TF_PREPARED_VERIFY", "sample").strip().lower() or "sample"
    if v not in ("full", "sample", "off"):
        raise ValueError(f"GLM53_TF_PREPARED_VERIFY={v!r}: expected full, sample or off")
    return v


def _checked(k: int, n_chunks: int, mode: str) -> bool:
    return mode == "full" or (mode == "sample" and (k % SAMPLE_EVERY == 0 or k == n_chunks - 1))


def _open(path: Path) -> tuple[int, bool]:
    """(fd, direct): O_DIRECT when the filesystem takes it, else buffered (pages dropped after each chunk)."""

    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECT") and os.environ.get("GLM53_TF_PREPARED_DIRECT", "1").strip() != "0":
        try:
            return os.open(path, flags | os.O_DIRECT), True
        except OSError:
            pass
    return os.open(path, flags), False


def read(d: Path, device: str = "cuda", threads: int | None = None) -> tuple[Any, dict]:
    """The object ``save`` stored in ``d``, its tensors on ``device`` (CPU-stored ones stay on the CPU), and
    stats: bytes, seconds, GB/s, whether O_DIRECT was used, chunks verified."""

    import torch

    d = Path(d)
    m = json.loads((d / "manifest.json").read_text())
    storages, size = m["storages"], int(m["file_size"])
    if int(m.get("chunk", CHUNK)) != CHUNK:
        raise ValueError(f"{d}: chunk {m.get('chunk')} != {CHUNK}")
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    t0 = time.perf_counter()
    bufs = [torch.empty(s["nbytes"], dtype=torch.uint8, device=dev if s["dev"] != "cpu" else "cpu")
            for s in storages]
    plan = _plan(storages, size)
    sums = m["chunk_sha256"]
    mode = verify_mode()
    n_threads = max(1, int(threads or os.environ.get("GLM53_TF_PREPARED_THREADS", "") or 8))
    n_threads = min(n_threads, max(1, len(plan)))
    nxt = [0]
    lock = threading.Lock()
    errors: list[BaseException] = []
    verified = [0]
    direct_used = [True]

    def worker() -> None:
        try:
            stream = torch.cuda.Stream(device=dev) if cuda else None
            if cuda:        # pinned (cudaHostAlloc: page aligned), so the device copies are async DMA
                stage = [torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            else:           # anonymous maps: page aligned for O_DIRECT
                import mmap as _mm

                maps = [_mm.mmap(-1, CHUNK) for _ in range(2)]
                stage = [torch.frombuffer(mp, dtype=torch.uint8) for mp in maps]
            fd, direct = _open(d / "data.bin")
            if direct and any(b.data_ptr() % ALIGN for b in stage):
                os.close(fd)
                fd, direct = os.open(d / "data.bin", os.O_RDONLY), False
            if not direct:
                direct_used[0] = False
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
                        events[which].synchronize()          # the buffer's last copies are done
                    buf = stage[which]
                    mv = memoryview(buf.numpy())
                    off = k * CHUNK
                    want = min(CHUNK, size - off)
                    got = 0
                    while got < want:
                        r = os.preadv(fd, [mv[got:want]], off + got)
                        if r <= 0:
                            raise OSError(f"{d / 'data.bin'}: short read at {off + got}")
                        got += r
                    if not direct and hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fd, off, want, os.POSIX_FADV_DONTNEED)
                    if _checked(k, len(plan), mode):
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

    pool = [threading.Thread(target=worker, name=f"tf-prepared-{i}", daemon=True) for i in range(n_threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    if cuda:
        torch.cuda.synchronize(dev)
        _release_pinned()
    if errors:
        raise errors[0]
    obj = _dec(m["tree"], bufs, dev)
    dt = time.perf_counter() - t0
    return obj, {"bytes": size, "seconds": dt, "gbps": size / 1e9 / max(dt, 1e-9), "direct": direct_used[0],
                 "verified": verified[0], "chunks": len(plan), "threads": n_threads}


def prune(d: Path, keep: int = 2) -> None:
    """Remove this rank's older key folders of the same model beyond the ``keep`` newest (disk: ~82 GB each)."""

    model = d.parent.parent
    rank = d.name
    olds = sorted((p for p in model.glob(f"*/{rank}") if p != d and (p / "manifest.json").exists()),
                  key=lambda p: (p / "manifest.json").stat().st_mtime, reverse=True)
    for p in olds[max(keep - 1, 0):]:
        shutil.rmtree(p, ignore_errors=True)
        try:
            p.parent.rmdir()
        except OSError:
            pass
        print(f"[tensorfold] removed an older prepared folder: {p}", flush=True)


def cached_tree(what: str, key: dict, build: Callable[[], Any], device: str = "cuda") -> Any:
    """``build()``'s result, read from the prepared folder for ``key`` when there is a valid one; otherwise built,
    and written there when GLM53_TF_PREPARED_WRITE=1."""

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
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        print(f"[tensorfold] {what}: no usable prepared folder ({why}): building from the checkpoint"
              + ("; will write it" if write_enabled() else ""), flush=True)
    obj = build()
    if write_enabled():
        try:
            save(obj, d, key)
            prune(d)
        except Exception as exc:  # noqa: BLE001 - serving does not depend on the folder
            print(f"[tensorfold] {what}: could not write the prepared folder {d} ({type(exc).__name__}: {exc})",
                  file=sys.stderr, flush=True)
    return obj


# -- calibration cache ---------------------------------------------------------------------------------------------
CALIB_SKIP = {"GLM53_TF_CALIB", "GLM53_TF_CALIB_DIR", "GLM53_TF_PREPARED", "GLM53_TF_PREPARED_WRITE",
              "GLM53_TF_PREPARED_VERIFY", "GLM53_TF_PREPARED_THREADS", "GLM53_TF_PREPARED_DIRECT", "GLM53_TF_T0",
              "GLM53_TF_LAUNCH_T0", "GLM53_TF_IMAGE_ID", "GLM53_TF_CLOCK_CAP", "GLM53_TF_BOOT_WARMUP"}


def clock_cap() -> str:
    """The GPU clock / power cap the timings depend on: GLM53_TF_CLOCK_CAP when set (e.g. the MHz passed to
    ``nvidia-smi -lgc``, which nvidia-smi's queries do not show), plus what nvidia-smi reports."""

    import subprocess

    parts = [os.environ.get("GLM53_TF_CLOCK_CAP", "").strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.max.sm,clocks.applications.graphics,"
                              "power.limit", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        parts.append(out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        parts.append("")
    return " | ".join(parts)


def calib_ident(**engine: Any) -> dict:
    """This rank's side of the calibration key: the image, the knobs (every GLM53_TF_* but the ones that cannot
    change a timing), the engine's shape (``engine``: capacity, drafter, policy, ...), torch and the GPU."""

    knobs = {k: v for k, v in sorted(os.environ.items()) if k.startswith("GLM53_TF_") and k not in CALIB_SKIP}
    ident = {"format": FORMAT, "image": os.environ.get("GLM53_TF_IMAGE_ID", ""), "knobs": knobs, "engine": engine,
             "clock": clock_cap()}
    try:
        import torch

        ident["torch"] = torch.__version__
        if torch.cuda.is_available():
            ident["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    if not ident["image"]:              # outside the image: the engine's own code instead
        ident["code"] = code_digest()
    return ident


def code_digest() -> str:
    here = Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted(here.glob("*")):
        if p.suffix in (".py", ".cu", ".cpp") and p.is_file():
            h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def ident_ints(ident: dict) -> list[int]:
    """The ident's SHA-256 as 8 int32 (to all-gather)."""

    raw = hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).digest()
    return [int.from_bytes(raw[i:i + 4], "little", signed=True) for i in range(0, 32, 4)]


def calib_name(r0: list[int], r1: list[int], mode: str = "real") -> str:
    """The table's file name for the pair of ranks (both idents: rank 1's GPU clock matters as much)."""

    h = hashlib.sha256(json.dumps([mode, list(r0), list(r1)]).encode()).hexdigest()
    return f"calib-{h[:24]}.json"


def calib_dir() -> Path:
    v = os.environ.get("GLM53_TF_CALIB_DIR", "").strip()
    if v:
        return Path(v)
    return Path("/cache/calib") if Path("/cache").is_dir() else Path.home() / ".cache" / "tensorfold" / "calib"


def calib_read(name: str) -> dict | None:
    p = calib_dir() / name
    try:
        got = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if got.get("format") != FORMAT or not isinstance(got.get("costs"), dict) or "verify" not in got["costs"]:
        return None
    return got["costs"]


def calib_write(name: str, costs: dict, idents: list | None = None) -> Path | None:
    d = calib_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
        p = d / name
        tmp = p.with_suffix(f".tmp-{os.getpid()}")
        tmp.write_text(json.dumps({"format": FORMAT, "written": time.strftime("%Y-%m-%dT%H:%M:%S"), "costs": costs,
                                   "idents": idents}, indent=1))
        os.replace(tmp, p)
        return p
    except OSError as exc:
        print(f"[tensorfold] could not store the calibration table in {d} ({exc})", file=sys.stderr, flush=True)
        return None


def to_ints(payload: bytes) -> list[int]:
    return list(payload)


def from_ints(values: list[int]) -> bytes:
    return bytes(int(v) & 0xFF for v in values)


# -- prepare -------------------------------------------------------------------------------------------------------
def prepare(model_dir: Path, rank: int, drafter: Path | None, root: Path, force: bool = False) -> int:
    """Write this rank's prepared folders (weights, and the drafter's when given) on this machine's GPU."""

    import torch

    os.environ["GLM53_TF_PREPARED"] = str(root)
    os.environ["GLM53_TF_PREPARED_WRITE"] = "1"
    set_rank(rank)
    from . import weights

    key = weights_key(model_dir, rank)
    d = folder(root, key)
    if force:
        shutil.rmtree(d, ignore_errors=True)
    print(f"[tensorfold] prepare rank {rank}: {model_dir} (non-expert weights {weights.precision_key()}) -> {d}",
          flush=True)
    mark("prepare start")
    w = weights.load(model_dir, rank=rank)
    mark("weights")
    if drafter is not None:
        from .dflash2 import Drafter

        dk = drafter_key(drafter, rank, w.world)
        if force:
            shutil.rmtree(folder(root, dk), ignore_errors=True)
        Drafter(drafter, w, capacity=4096)
        mark("drafter")
    torch.cuda.synchronize()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m " + __name__, description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="write this rank's prepared folders (runs the load on this GPU)")
    pp.add_argument("model_dir", type=Path)
    pp.add_argument("--rank", type=int, choices=(0, 1), required=True)
    pp.add_argument("--drafter", type=Path, default=None)
    pp.add_argument("--root", type=Path, default=None, help="default: GLM53_TF_PREPARED")
    pp.add_argument("--force", action="store_true", help="rewrite even when a valid folder exists")
    pv = sub.add_parser("verify", help="check every chunk's checksum of a prepared folder (no GPU)")
    pv.add_argument("folder", type=Path)
    ps = sub.add_parser("status", help="list prepared folders under a root")
    ps.add_argument("root", type=Path, nargs="?")
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        root = args.root or prepared_root()
        if root is None:
            raise SystemExit("give --root or set GLM53_TF_PREPARED")
        return prepare(args.model_dir, args.rank, args.drafter, root, args.force)
    if args.cmd == "verify":
        m = json.loads((args.folder / "manifest.json").read_text())
        bad = 0
        fd, _ = _open(args.folder / "data.bin")
        try:
            import mmap as _mm

            buf = _mm.mmap(-1, CHUNK)
            for k, want_sum in enumerate(m["chunk_sha256"]):
                n = min(CHUNK, m["file_size"] - k * CHUNK)
                got = os.preadv(fd, [memoryview(buf)[:n]], k * CHUNK)
                if got != n or hashlib.sha256(memoryview(buf)[:n]).hexdigest() != want_sum:
                    bad += 1
                    print(f"chunk {k}: mismatch", flush=True)
        finally:
            os.close(fd)
        print(f"{args.folder}: {len(m['chunk_sha256'])} chunks, {bad} bad", flush=True)
        return 1 if bad else 0
    root = args.root or prepared_root()
    if root is None or not Path(root).is_dir():
        print("no prepared root")
        return 1
    for man in sorted(Path(root).glob("*/*/rank*/manifest.json")):
        m = json.loads(man.read_text())
        k = m["key"]
        print(f"{man.parent}  {m['file_size'] / 1e9:.1f} GB  {m['created']}  {k.get('what')} rank {k.get('rank')} "
              f"nonexpert={k.get('nonexpert', '-')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
