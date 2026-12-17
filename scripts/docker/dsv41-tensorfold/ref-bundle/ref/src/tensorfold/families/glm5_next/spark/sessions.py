"""Multi-session state cache for GLM-5.3-Flash (patches/0110, GLM53_TF_SESSION_GIB > 0).

Without it the engine keeps the committed state of the LAST request only (``engine.GlmEngine.cache``: the snapshots
after its prompt and after its reply, in place over the live caches), so an agent that switches between sessions
(subagents, parallel tool loops) re-prefills the whole context on every switch. This module keeps many sessions
resident per rank, within a byte budget, and restores any of them into the live ``State`` by copying.

What a session entry holds
--------------------------
An entry is one ``decode.Snapshot`` (token ids; KDA recurrent states and conv windows, which also carry patches/0065's
index-ring tail; the pending MTP rows; ``mtp_len``, ``drafter_end``, the grid tag) plus every per-position row of the
attention caches below ``len(ids)``: the DSA layers' KV rows (latent with patches/0060, or expanded), the indexer's
full-size keys and gates (none for the model layers when patches/0065's index ring is on: a ring row is read only by
the window that completes its pool, so the tail in ``conv`` is all a resumed prefill needs), the pool keys (one row
per 4 positions), and the MTP head's rows (KV, index keys / gates / pool keys) below ``mtp_len``. With a DFlash2
drafter, the snapshot also carries the drafter's context rows in its sliding window (``Snapshot.window``,
positions [end - window, end)): the drafter attends only there, so after a restore it drafts exactly as it would
have (patches/0065's ring alone would mask whatever another session overwrote: drafts, never replies, would differ).

Pages and sharing
-----------------
Rows are stored in pages of ``PAGE`` = 256 positions (``PAGE / 4`` pool rows), in slabs of ``EXTENT`` pages per cache
tensor. A page is immutable and shared between entries by a key that determines its bits:

- exact snapshots (grid 0): every row is a row-invariant function of its prefix, and an MTP row t also reads token
  t + 1, so page p's key covers tokens [0, 256 (p + 1) + 1);
- fast snapshots (grid C, patches/0080; C + 1 for FP8, patches/0083): a row's bits depend on its whole chunk
  [kC, (k + 1) C), so the key covers every token up to the end of the chunk holding the page's last row (and the
  one after the page, for its MTP rows);
- the key also carries the tag and whether the MTP rows are valid.

An entry's pages are the full ones whose key tokens it holds and whose MTP rows are below its ``mtp_len``; the rest
(at most the last partial page, plus the MTP backlog of a reply snapshot) is its private tail. A shared system
prompt is stored once however many subagents fork from it.

Restore = copy-in
-----------------
``restore`` copies an entry's pages and tail into the live caches at their positions (``live`` remembers which
page each live range already holds, so pages the live caches share with the entry are not copied), and its drafter
window into the drafter's ring; ``decode.prefill`` then restores the KDA state from the snapshot as for any resume.
A restored state holds the same bits as the state the snapshot was taken from, which (by the engine's rules: exact
snapshots anywhere, fast ones on their grid) is the fresh prefill's state at that position: resumed == fresh holds.

Checkpoints ("marks")
---------------------
The KDA state cannot be rebuilt from the attention rows, so a prompt that FORKS from a stored one (a subagent with
the same system prompt and a different task) can only resume at a snapshot. Rank 0 asks the request's prefill for
snapshots at extra positions (``decode._prefill`` splits an exact chunk there, which changes no bit; fast marks
sit on the grid): at the page (exact) or grid point (fast) at or before the longest common prefix with any stored
entry, when that is at least GLM53_TF_SESSION_FORK_MIN (512) tokens past the resume point, and every
GLM53_TF_SESSION_EVERY (16,384) tokens of a long prompt (0: none). A mark is an entry like any other.

Two ranks
---------
Rank 0 decides which entry a request restores and which marks its prefill takes (sent after the prompt, with a
digest of its store that rank 1 checks), and, for every save, whether it is stored and which entries are evicted
first (``GlmEngine._store_save``); rank 1 applies exactly those decisions (``forced``) and fails loudly if its store
disagrees. Both ranks hold the same entries: the latent rows are replicated and the KDA heads split evenly, so sizes
match; GLM53_TF_SESSION_* must be equal (checked at load).

Eviction: least recently used entry first (restored, resumed or saved again = used), until the new entry fits the
budget; a page goes when no entry references it; empty slabs are released. An entry larger than the whole budget is
not stored. The snapshots the engine keeps for the live sequence (``GlmEngine.cache``, at most two) are the same
objects, so an evicted one lives until the engine drops it.

Batch mode (patches/0180, GLM53_TF_BATCH > 1 with GLM53_TF_BATCH_SESSIONS=1): one store behind every batch slot.
The index, the budget and the page slabs are shared; each slot has its own live caches, so the store keeps one
``live`` map per slot (``bind_slots``) and every save / restore / ``begin`` runs on one slot (``on(slot)``). A
restore COPIES an entry into the slot's caches, so a slot never reads the slabs afterwards: evicting an entry (or a
page) while a slot runs the session it restored cannot touch that slot. The snapshot objects are plain copies
(KDA states, conv windows, pending rows, drafter window) and restore into any slot of the same shapes. Requests
admitted together cannot see each other's entries (none is stored yet), so rank 0 also counts a prefix shared with
a prompt in flight (running or admitted in the same round) as a fork point (``plan(others=...)``): N sessions over
one system prompt submitted at once still leave a fork mark for the next one.

NVMe tier (patches/0250, GLM53_TF_SESSION_DISK=<dir>, ``sessdisk.py``): entries are also written to a local
directory (every save, or on eviction), looked up after the RAM store, and read back straight into the live slot;
the plan carries the disk entry and the disk index's digest; sessions survive restarts.

Shared prefixes across sessions (patches/0310, GLM53_TF_PREFIX_SHARE=1; off by default)
--------------------------------------------------------------------------------
Without it a NEW session over a system prompt another session already prefilled resumes only at a snapshot some
earlier prefill took at or before their common prefix: a GLM53_TF_SESSION_EVERY mark (16,384, 32,768, ...) or the
fork mark a previous sharer took. The first session never marks its fork point (it has no partner yet), so the
second session over a system prompt shorter than 16,384 tokens prefills it all (and takes the fork mark the third
one resumes at). ``PrefixShare`` adds, to the marks rank 0 plans, the position of the prompt's first
user / assistant / observation role token (everything before it is the system prompt and the tools), on the
snapshot grid (the page for exact prefills, 64 for fast ones), when it lies in [GLM53_TF_PREFIX_SHARE_MIN (2,048),
GLM53_TF_PREFIX_SHARE_MAX (131,072)] and is not stored already: the first session leaves the snapshot the second
resumes at. The entries of these marks have ``kind == "prefix"`` (rank 0's bookkeeping); at most
GLM53_TF_PREFIX_SHARE_KEEP (4) stay in the RAM store (rank 0 evicts the least recently used one first, a decision
rank 1 replays; they also go to the NVMe tier like any entry), and every other entry is under the store's LRU as
before. In batch mode
(``batch.Batcher._plan``) a session admitted while another one is still prefilling toward such a mark of a prompt it
shares waits for it (GLM53_TF_PREFIX_SHARE_WAIT, on), then resumes at it instead of prefilling the same prefix side
by side. A mark is a snapshot the prefill takes where the engine may take one (the exact chunk cut there, fast marks
on the 64-grid): no new arithmetic, resumed == fresh as for every mark.

This module imports no torch at load: ``SessionIndex`` (keys, lookup, LRU, reference counts, budget) is plain
Python and tested on the host; ``SessionStore`` moves the tensors.
"""

from __future__ import annotations

import bisect
import contextlib
import hashlib
import os
import zlib
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

PAGE = 256                 # positions a page
POOL = 4                   # positions a pool key (``sparse.POOL``)
EXTENT = 16                # pages a slab
SAVED, SKIPPED, DUPLICATE = 1, 0, 2


# -- settings -------------------------------------------------------------------------------------------------------
def budget_bytes() -> int:
    """GLM53_TF_SESSION_GIB: bytes a rank may hold in session entries (pages, snapshots, tails); 0 (default): off."""

    gib = float(os.environ.get("GLM53_TF_SESSION_GIB", "0") or 0)
    if gib < 0:
        raise ValueError(f"GLM53_TF_SESSION_GIB={gib}: expected >= 0")
    return int(gib * 2 ** 30)


def every() -> int:
    """GLM53_TF_SESSION_EVERY: a mark every this many tokens of a long prompt (0: none)."""

    n = int(os.environ.get("GLM53_TF_SESSION_EVERY", "16384") or 0)
    if n < 0:
        raise ValueError(f"GLM53_TF_SESSION_EVERY={n}: expected >= 0")
    return n


def fork_min() -> int:
    """GLM53_TF_SESSION_FORK_MIN: the fewest tokens a mark must save over the resume point."""

    n = int(os.environ.get("GLM53_TF_SESSION_FORK_MIN", "512") or 0)
    if n < 1:
        raise ValueError(f"GLM53_TF_SESSION_FORK_MIN={n}: expected >= 1")
    return n


def reserve_bytes() -> int:
    """GLM53_TF_SESSION_RESERVE_GIB (default 2): rank 0 stores nothing that would leave less device memory free."""

    return int(float(os.environ.get("GLM53_TF_SESSION_RESERVE_GIB", "2") or 0) * 2 ** 30)


def batch_enabled() -> bool:
    """GLM53_TF_BATCH_SESSIONS=1 (patches/0180): the store also serves GLM53_TF_BATCH > 1 (one store behind every
    slot). Default 0: batch mode keeps only each slot's own snapshots, as patches/0120 does."""

    v = os.environ.get("GLM53_TF_BATCH_SESSIONS", "0").strip()
    if v not in ("0", "1", ""):
        raise ValueError(f"GLM53_TF_BATCH_SESSIONS={v}: expected 0 or 1")
    return v == "1"


# -- patches/0310: shared-prefix marks -----------------------------------------------------------------------------
ROLE_TOKENS = ("<|user|>", "<|assistant|>", "<|observation|>")


def _env_int(name: str, default: int, lo: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    n = int(raw) if raw else default
    if n < lo:
        raise ValueError(f"{name}={n}: expected >= {lo}")
    return n


def prefix_share() -> bool:
    """GLM53_TF_PREFIX_SHARE=1 (patches/0310): marks at the end of the system prompt; default 0 (off)."""

    v = os.environ.get("GLM53_TF_PREFIX_SHARE", "0").strip()
    if v not in ("0", "1", ""):
        raise ValueError(f"GLM53_TF_PREFIX_SHARE={v}: expected 0 or 1")
    return v == "1"


def role_token_ids(model_dir) -> list[int]:
    """The chat template's role tokens (``ROLE_TOKENS``) in the checkpoint's tokenizer: GLM53_TF_PREFIX_SHARE_TOKENS
    (comma-separated ids) when set, else tokenizer_config.json's ``added_tokens_decoder``, else tokenizer.json's
    ``added_tokens``."""

    import json
    from pathlib import Path

    raw = os.environ.get("GLM53_TF_PREFIX_SHARE_TOKENS", "").strip()
    if raw:
        return sorted({int(x) for x in raw.replace(" ", "").split(",") if x})
    found: dict[str, int] = {}
    d = Path(model_dir) if model_dir is not None else None
    if d is not None and (d / "tokenizer_config.json").exists():
        dec = json.loads((d / "tokenizer_config.json").read_text()).get("added_tokens_decoder") or {}
        for i, t in dec.items():
            if isinstance(t, dict) and t.get("content") in ROLE_TOKENS:
                found[t["content"]] = int(i)
    if len(found) < len(ROLE_TOKENS) and d is not None and (d / "tokenizer.json").exists():
        for t in json.loads((d / "tokenizer.json").read_text()).get("added_tokens") or []:
            if t.get("content") in ROLE_TOKENS:
                found.setdefault(t["content"], int(t["id"]))
    return sorted(found.values())


class PrefixShare:
    """Where a prompt's system part ends: extra marks in rank 0's plan (``SessionStore.plan``)."""

    def __init__(self, roles, *, lo: int = 2048, hi: int = 131072, points: int = 1, keep: int = 4,
                 wait: bool = True) -> None:
        self.roles = sorted({int(r) for r in roles})
        self.lo, self.hi, self.points, self.keep, self.wait = int(lo), int(hi), int(points), int(keep), bool(wait)

    @classmethod
    def from_env(cls, model_dir=None) -> "PrefixShare | None":
        if not prefix_share():
            return None
        roles = role_token_ids(model_dir)
        if not roles:
            raise ValueError("GLM53_TF_PREFIX_SHARE=1: no role tokens (<|user|>, <|assistant|>, <|observation|>) in "
                             "the tokenizer; set GLM53_TF_PREFIX_SHARE_TOKENS")
        return cls(roles, lo=_env_int("GLM53_TF_PREFIX_SHARE_MIN", 2048, 1),
                   hi=_env_int("GLM53_TF_PREFIX_SHARE_MAX", 131072, 1),
                   points=_env_int("GLM53_TF_PREFIX_SHARE_POINTS", 1, 1),
                   keep=_env_int("GLM53_TF_PREFIX_SHARE_KEEP", 4, 0),
                   wait=_env_int("GLM53_TF_PREFIX_SHARE_WAIT", 1, 0) == 1)

    def _first(self, ids: Sequence[int], lo: int, hi: int) -> int:
        best = -1
        for r in self.roles:
            try:
                i = ids.index(r, lo, best if best >= 0 else hi)     # C-speed scan
            except ValueError:
                continue
            best = i
        return best

    def points_of(self, prompt: Sequence[int]) -> list[int]:
        """Positions p of the first ``points`` role tokens (the prefix before each), lo <= p <= hi."""

        out: list[int] = []
        hi = min(len(prompt), self.hi + 1)
        at = 0
        while len(out) < self.points and at < hi:
            p = self._first(prompt, at, hi)
            if p < 0:
                break
            if p >= self.lo:
                out.append(p)
            at = p + 1
        return out

    def is_prefix(self, ids: Sequence[int]) -> bool:
        """A system-only prefix: no role token after the first position (reports and tests)."""

        return len(ids) > 1 and self._first(ids, 1, len(ids)) < 0


def settings() -> list[int]:
    """What both ranks must agree on (MiB, tokens, tokens)."""

    return [budget_bytes() >> 20, every(), fork_min()]


def snapshot_grid(tag: int) -> int:
    """THE rule every decision here takes a snapshot tag through: 0 for an exact snapshot (row-invariant rows, a
    snapshot may sit anywhere), else the absolute grid G a fast snapshot sits on, which is also the block a fast
    row's bits depend on (rows of [kG, (k + 1) G) depend on every token before (k + 1) G). patches/0080 / 0083:
    G = the tag's chunk grid C (as ``fp8pf.grid_of``: the tag is C, or C + 1 for FP8), without importing torch. A
    prefill rule with another grid (e.g. an absolute 64-token grid for every chunk size) changes only this function
    (``decode._prefill`` places the marks by it too)."""

    return tag - tag % 64 if tag else 0


def grid_points(tag: int, n: int, extra: Sequence[int]) -> list[int]:
    """patches/0310: positions ``extra`` of an n-token prompt as marks: rounded down to the snapshot grid (a page for
    exact snapshots, as fork marks), inside (0, the prompt's own snapshot point)."""

    g = snapshot_grid(tag)
    step = g or PAGE
    limit = (n // g) * g if g else n
    out = []
    for x in extra:
        q = min(int(x), limit) // step * step
        if 0 < q < limit:
            out.append(q)
    return out


# -- hashing --------------------------------------------------------------------------------------------------------
# patches/0220: the latent cache's row format (GLM53_TF_KV_DTYPE) in every entry and page key: b"" for bf16 (the keys
# of earlier patches), b"kv:fp8" for FP8 rows (``SessionStore`` sets it from the engine at load)
KV_TAG = b""


def _kv_fp8(e) -> bool:
    meta = getattr(getattr(e, "w", None), "meta", None)
    return bool(meta.get("kv_fp8")) if isinstance(meta, dict) else False


def _bytes(ids: Sequence[int]) -> bytes:
    return array("i", [int(t) for t in ids]).tobytes()


def _h(*parts: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(p)
    return h.digest()


def chain(ids: Sequence[int], blocks: int | None = None) -> list[bytes]:
    """Chained digests of the full PAGE-token blocks of ``ids``: chain[j] determines ids[:PAGE (j + 1)]."""

    n = len(ids) // PAGE if blocks is None else min(blocks, len(ids) // PAGE)
    out: list[bytes] = []
    prev = b""
    for j in range(n):
        prev = _h(prev, _bytes(ids[j * PAGE:(j + 1) * PAGE]))
        out.append(prev)
    return out


def ids_key(tag: int, ids: Sequence[int], has_mtp: bool, drafter: bool) -> bytes:
    """An entry's identity: two snapshots with the same key hold the same state."""

    return _h(b"entry", KV_TAG, tag.to_bytes(4, "little"), bytes([int(has_mtp), int(drafter)]),
              len(ids).to_bytes(8, "little"), _bytes(ids))


def key_end(tag: int, p: int) -> int:
    """The tokens page p's rows depend on: [0, key_end). Exact rows: their prefix, and an MTP row the next token too;
    fast rows (grid C): their whole chunk."""

    end = PAGE * (p + 1) + 1
    g = snapshot_grid(tag)
    if g:
        end = max(end, -(-PAGE * (p + 1) // g) * g)
    return end


def page_count(tag: int, length: int, mtp_len: int) -> int:
    """How many leading full pages an entry of ``length`` tokens (MTP rows valid below ``mtp_len``; < 0: none) shares:
    every page whose key tokens it holds and whose MTP rows are all valid."""

    p = length // PAGE
    while p > 0 and (key_end(tag, p - 1) > length or (mtp_len >= 0 and PAGE * p > mtp_len)):
        p -= 1
    return p


def page_keys(tag: int, ids: Sequence[int], blocks: list[bytes], count: int, has_mtp: bool) -> list[bytes]:
    head = KV_TAG + tag.to_bytes(4, "little") + bytes([int(has_mtp)])
    return [_h(b"page", head, blocks[p], _bytes(ids[PAGE * (p + 1):key_end(tag, p)])) for p in range(count)]


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """The length of the longest common prefix of two token lists (patches/0180: a prompt in flight, not stored)."""

    n = min(len(a), len(b))
    lo = 0
    while lo < n:                           # C-speed slice compares a block at a time, then the block's tokens
        hi = min(n, lo + 4096)
        if list(a[lo:hi]) == list(b[lo:hi]):
            lo = hi
            continue
        while a[lo] == b[lo]:
            lo += 1
        return lo
    return n


# -- the index (host only) -------------------------------------------------------------------------------------------
@dataclass
class Entry:
    id: int
    tag: int
    ids: list[int]
    mtp_len: int
    drafter: bool
    key: bytes
    chain: list[bytes]
    pages: list[bytes]
    private: int
    kind: str
    used: int
    payload: Any = None          # SessionStore: (Snapshot, tail tensors)

    @property
    def has_mtp(self) -> bool:
        return self.mtp_len >= 0


@dataclass
class Page:
    key: bytes
    phys: int
    refs: int = 1


@dataclass
class Saved:
    status: int
    entry: Entry | None = None
    evicted: list[int] = field(default_factory=list)
    new: list[tuple[int, int]] = field(default_factory=list)       # (page index in the entry, physical page)

    def encode(self) -> list[int]:
        return [self.status, len(self.evicted), *self.evicted]


class SessionIndex:
    """Entries, pages and the budget, without tensors. Deterministic: the same calls give the same state."""

    def __init__(self, budget: int, row_bytes: Sequence[int], extent: int = EXTENT) -> None:
        """``row_bytes``: bytes a position of (main rows, main pool rows, MTP rows, MTP pool rows) takes."""

        self.budget = int(budget)
        self.row_bytes = tuple(int(b) for b in row_bytes)
        mr, mp, tr, tp = self.row_bytes
        self.page_bytes = PAGE * (mr + tr) + PAGE // POOL * (mp + tp)
        self.extent = extent
        self.extent_bytes = self.page_bytes * extent
        self.entries: dict[int, Entry] = {}
        self.by_key: dict[bytes, int] = {}
        self.pages: dict[bytes, Page] = {}
        self.extents: dict[int, int] = {}        # extent -> pages in use
        self.free: list[int] = []                # free physical pages in open extents, ascending
        self.private = 0
        self.clock = 0
        self.next_id = 1
        self.counters = {"saved": 0, "skipped": 0, "duplicate": 0, "evicted": 0}
        self.on_evict = None                     # patches/0250: called with an entry before its pages go
        self.prefix_keep: int | None = None      # patches/0310: most ``prefix`` entries rank 0 keeps (None: no limit)

    # -- accounting ------------------------------------------------------------------------------------------------
    @property
    def used(self) -> int:
        return len(self.extents) * self.extent_bytes + self.private

    def tail_bytes(self, tag: int, length: int, mtp_len: int, count: int) -> int:
        mr, mp, tr, tp = self.row_bytes
        lo = PAGE * count
        n = (length - lo) * mr + max(0, length // POOL - lo // POOL) * mp
        if mtp_len >= 0:
            n += max(0, mtp_len - lo) * tr + max(0, mtp_len // POOL - lo // POOL) * tp
        return n

    def _need(self, new_pages: int, private: int) -> int:
        short = max(0, new_pages - len(self.free))
        return private + -(-short // self.extent) * self.extent_bytes

    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def touch(self, entry: Entry) -> None:
        entry.used = self._tick()

    def digest(self) -> int:
        items = sorted((e.id, e.tag, len(e.ids), e.mtp_len, int(e.drafter), len(e.pages))
                       for e in self.entries.values())
        text = repr((items, len(self.pages), sorted(self.extents), self.private, self.next_id))
        return zlib.crc32(text.encode()) & 0x7FFFFFFF

    # -- lookups ---------------------------------------------------------------------------------------------------
    def _prefix(self, e: Entry, prompt: Sequence[int], blocks: list[bytes]) -> bool:
        n = len(e.ids)
        full = n // PAGE
        if full and (len(blocks) < full or blocks[full - 1] != e.chain[full - 1]):
            return False
        return list(prompt[full * PAGE:n]) == e.ids[full * PAGE:]

    def find(self, prompt: Sequence[int], tag: int, need_mtp: bool, need_drafter: bool,
             blocks: list[bytes] | None = None) -> Entry | None:
        """The longest entry of a strict prefix of ``prompt`` made by the request's prefill mode (``tag``) whose draft
        caches fit the request (ties: the most recently used)."""

        blocks = chain(prompt) if blocks is None else blocks
        best = None
        for e in self.entries.values():
            if e.tag != tag or len(e.ids) >= len(prompt) or (need_mtp and not e.has_mtp) \
                    or (need_drafter and not e.drafter):
                continue
            if best is not None and (len(e.ids), e.used) <= (len(best.ids), best.used):
                continue
            if self._prefix(e, prompt, blocks):
                best = e
        return best

    def lcp(self, prompt: Sequence[int], blocks: list[bytes] | None = None) -> int:
        """The longest common prefix of ``prompt`` with any entry's tokens."""

        blocks = chain(prompt) if blocks is None else blocks
        best = 0
        for e in self.entries.values():
            lo, hi = 0, min(len(blocks), len(e.chain))
            while lo < hi:                  # chained digests: equal at j means equal before j too
                mid = (lo + hi + 1) // 2
                if blocks[mid - 1] == e.chain[mid - 1]:
                    lo = mid
                else:
                    hi = mid - 1
            k = lo * PAGE
            if k + PAGE <= best:
                continue
            end = min(len(prompt), len(e.ids), k + PAGE)
            while k < end and prompt[k] == e.ids[k]:
                k += 1
            best = max(best, k)
        return best

    def has(self, tag: int, ids: Sequence[int], has_mtp: bool, drafter: bool) -> Entry | None:
        i = self.by_key.get(ids_key(tag, ids, has_mtp, drafter))
        return self.entries.get(i) if i is not None else None

    def marks(self, prompt: Sequence[int], tag: int, resume: int, *, has_mtp: bool, drafter: bool, every: int,
              fork_min: int, blocks: list[bytes] | None = None, others: Sequence[Sequence[int]] = (),
              extra: Sequence[int] = ()) -> list[int]:
        """Positions where the request's prefill should also snapshot: the fork point (the page or grid point at or
        before the longest common prefix with a stored entry, or with one of ``others``: patches/0180, the prompts
        of the requests in flight beside it) and every ``every`` tokens, each at least ``fork_min`` past the resume
        point, before the prompt's own snapshot (exact: ``len(prompt)``; fast: its last grid point), and not stored
        already. ``extra`` (patches/0310): more positions (rounded down to the grid alike)."""

        n = len(prompt)
        g = snapshot_grid(tag)
        step = g or PAGE
        limit = (n // g) * g if g else n
        blocks = chain(prompt) if blocks is None else blocks
        want = set()
        d = max([self.lcp(prompt, blocks)] + [common_prefix(prompt, o) for o in others])
        q = min(d, limit) // step * step
        if q >= resume + fork_min and 0 < q < limit:
            want.add(q)
        for q in grid_points(tag, n, extra):    # patches/0310: the end of the system prompt (``PrefixShare``)
            if q >= resume + fork_min:
                want.add(q)
        if every:
            gap = max(step, every // step * step)
            m = (resume // gap + 1) * gap
            while m < limit:
                if m >= resume + fork_min:
                    want.add(m)
                m += gap
        return sorted(m for m in want if self.has(tag, prompt[:m], has_mtp, drafter) is None)

    # -- saving and evicting ---------------------------------------------------------------------------------------
    def _victim(self) -> Entry | None:
        return min(self.entries.values(), key=lambda e: (e.used, e.id), default=None)

    def evict(self, entry_id: int) -> Entry:
        if self.on_evict is not None and entry_id in self.entries:     # patches/0250 (its rows are still there)
            self.on_evict(self.entries[entry_id])
        e = self.entries.pop(entry_id)
        self.by_key.pop(e.key, None)
        self.private -= e.private
        for k in e.pages:
            self._unref(k)
        self.counters["evicted"] += 1
        return e

    def _unref(self, key: bytes) -> None:
        pg = self.pages[key]
        pg.refs -= 1
        if pg.refs:
            return
        del self.pages[key]
        ext = pg.phys // self.extent
        self.extents[ext] -= 1
        bisect.insort(self.free, pg.phys)
        if self.extents[ext] == 0:            # an empty slab goes back
            del self.extents[ext]
            self.free = [f for f in self.free if f // self.extent != ext]

    def _alloc(self) -> int:
        if not self.free:
            ext = next(i for i in range(len(self.extents) + 1) if i not in self.extents)
            self.extents[ext] = 0
            self.free = sorted(self.free + list(range(ext * self.extent, (ext + 1) * self.extent)))
        phys = self.free.pop(0)
        self.extents[phys // self.extent] += 1
        return phys

    def save(self, *, tag: int, ids: Sequence[int], mtp_len: int, drafter: bool, snap_bytes: int, kind: str = "turn",
             forced: tuple[int, list[int]] | None = None, can_grow=None) -> Saved:
        """Store an entry for a snapshot of ``ids`` (its rows are the live caches' rows, copied by the caller for
        ``Saved.new``). ``forced`` (rank 1): rank 0's (status, evicted ids), applied as they are. ``can_grow(bytes)``
        (rank 0): whether the device has the memory for that many more bytes."""

        ids = [int(t) for t in ids]
        has_mtp = mtp_len >= 0
        key = ids_key(tag, ids, has_mtp, drafter)
        dup = self.by_key.get(key)
        if forced is not None:
            status, evict = forced
            if (status == DUPLICATE) != (dup is not None):
                raise RuntimeError("session stores diverged: rank 0 and rank 1 disagree on a duplicate entry")
        if dup is not None:
            self.touch(self.entries[dup])
            self.counters["duplicate"] += 1
            return Saved(DUPLICATE, self.entries[dup])
        blocks = chain(ids)
        count = page_count(tag, len(ids), mtp_len)
        keys = page_keys(tag, ids, blocks, count, has_mtp)
        private = snap_bytes + self.tail_bytes(tag, len(ids), mtp_len, count)
        shared = [k for k in keys if k in self.pages]
        for k in shared:                          # pinned: evictions below must not free them
            self.pages[k].refs += 1
        new = len(keys) - len(shared)
        evicted: list[int] = []
        if forced is not None:
            for i in evict:
                if i not in self.entries:
                    raise RuntimeError(f"session stores diverged: rank 0 evicted entry {i}, which rank 1 lacks")
                self.evict(i)
                evicted.append(i)
            ok = status == SAVED
            if ok and self.used + self._need(new, private) > self.budget:
                raise RuntimeError("session stores diverged: rank 1 has no room for an entry rank 0 stored")
        else:
            if kind == "prefix" and self.prefix_keep is not None:     # patches/0310: at most ``prefix_keep`` of them
                olds = sorted((x for x in self.entries.values() if x.kind == "prefix"), key=lambda x: (x.used, x.id))
                while olds and len(olds) >= max(self.prefix_keep, 1):
                    v = olds.pop(0)
                    self.evict(v.id)
                    evicted.append(v.id)
            floor = private + -(-new // self.extent) * self.extent_bytes    # with every other page gone
            ok = floor <= self.budget
            while ok and self.used + self._need(new, private) > self.budget:
                v = self._victim()
                if v is None:
                    ok = False
                    break
                self.evict(v.id)
                evicted.append(v.id)
            if ok and can_grow is not None and not can_grow(self._need(new, private)):
                ok = False
        if not ok:
            for k in shared:
                self._unref(k)
            self.counters["skipped"] += 1
            return Saved(SKIPPED, None, evicted)
        placed: list[tuple[int, int]] = []
        for p, k in enumerate(keys):
            if k not in self.pages:
                phys = self._alloc()
                self.pages[k] = Page(k, phys)
                placed.append((p, phys))
        e = Entry(self.next_id, tag, ids, mtp_len, drafter, key, blocks, keys, private, kind, self._tick())
        self.next_id += 1
        self.entries[e.id] = e
        self.by_key[key] = e.id
        self.private += private
        self.counters["saved"] += 1
        return Saved(SAVED, e, evicted, placed)


# -- the plan rank 0 sends ------------------------------------------------------------------------------------------
@dataclass
class Plan:
    entry: Entry | None
    marks: list[int]
    disk: Any = None             # patches/0250: a ``sessdisk.DiskEntry`` to read into the slot instead
    disk_digest: int = 0         # patches/0250: rank 0's disk index digest (rank 1 checks it)
    load: Any = None             # patches/0250: the read in flight (this rank's; never sent)

    def encode(self, digest: int) -> list[int]:
        e, d = self.entry, self.disk
        return [int(e is not None), e.id if e else 0, len(e.ids) if e else 0, len(self.marks), *self.marks, digest,
                int(d is not None), d.id if d else 0, len(d.ids) if d else 0, self.disk_digest]


def decode_saves(flat: list[int], count: int) -> list[tuple[int, list[int]]]:
    out, i = [], 0
    for _ in range(count):
        status, n = flat[i], flat[i + 1]
        out.append((status, list(flat[i + 2:i + 2 + n])))
        i += 2 + n
    if i != len(flat):
        raise RuntimeError("session save decisions: malformed message from rank 0")
    return out


# -- the tensors -----------------------------------------------------------------------------------------------------
@dataclass
class Comp:
    live: Any            # the live cache tensor, rows by position (or by pool)
    per: int             # rows a page (PAGE, or PAGE / POOL for pool keys)
    mtp: bool            # indexed by the MTP head's positions

    def rows(self, length: int) -> int:
        return length if self.per == PAGE else length // POOL


def layout(st) -> list[Comp]:
    """Every per-position cache tensor of a ``forward.State``, once (latent keys = values)."""

    cap = st.capacity
    seen: set[int] = set()
    comps: list[Comp] = []

    def add(t, per: int, mtp: bool) -> None:
        if t is None or t.data_ptr() in seen:
            return
        seen.add(t.data_ptr())
        comps.append(Comp(t, per, mtp))

    for t in list(st.kc) + list(st.vc):
        if t.shape[0] >= cap:
            add(t, PAGE, False)
    if st.index is not None:
        n_dsa = len(st.dsa_index)
        for i, (ik, ig, pk) in enumerate(st.index):
            mtp = i >= n_dsa
            if ik.shape[0] >= cap:              # patches/0065's rings: only the tail in ``conv`` matters
                add(ik, PAGE, mtp)
                add(ig, PAGE, mtp)
            add(pk, PAGE // POOL, mtp)
    if hasattr(st, "mtp_kc"):
        add(st.mtp_kc, PAGE, True)
        add(st.mtp_vc, PAGE, True)
    return comps


def _nbytes(t) -> int:
    if getattr(t, "is_paged", False):             # patches/0290: never asked of a whole paged cache
        raise TypeError("_nbytes of a paged cache: take a row of it")
    return int(t.numel() * t.element_size()) if t is not None else 0


def _ensure_live(comps, n: int) -> None:
    """patches/0290: map the slot's pool pages for positions < n before rows are copied into them (a no-op for
    contiguous caches)."""

    for c in comps:
        if getattr(c.live, "is_paged", False):
            c.live.slot.ensure(n)
            return


def row_bytes(comps: list[Comp]) -> tuple[int, int, int, int]:
    out = [0, 0, 0, 0]
    for c in comps:
        out[(2 if c.mtp else 0) + (0 if c.per == PAGE else 1)] += _nbytes(c.live[0])
    return tuple(out)


def capture_window(drafter) -> dict:
    """The DFlash2 drafter's context rows it can still see at its committed end: positions [lo, end) with
    lo = max(end - window, the ring's first intact position), K and V of every layer."""

    import torch

    end = int(drafter.context_end)
    lo = min(max(int(getattr(drafter, "_lo", 0)), end - int(drafter.window), 0), end)
    if lo >= end:
        return {"end": end, "lo": end, "k": None, "v": None}
    idx = torch.arange(lo, end, device=drafter.kc[0].device) % drafter.cap
    k = torch.stack([t.index_select(1, idx) for t in drafter.kc])
    v = torch.stack([t.index_select(1, idx) for t in drafter.vc])
    return {"end": end, "lo": lo, "k": k, "v": v}


def restore_window(drafter, win: dict) -> None:
    """Put a captured window back: the drafter's context ends at ``end`` and sees [lo, end), as when captured."""

    import torch

    end, lo = int(win["end"]), int(win["lo"])
    if win["k"] is not None:
        idx = torch.arange(lo, end, device=drafter.kc[0].device) % drafter.cap
        for i in range(len(drafter.kc)):
            drafter.kc[i].index_copy_(1, idx, win["k"][i])
            drafter.vc[i].index_copy_(1, idx, win["v"][i])
    # patches/0065's ring bookkeeping (``Drafter.context_end``): written up to end + block, intact from lo on
    drafter._end = end
    drafter._hi = end + drafter.block
    drafter._lo = lo
    drafter.lo_dev.fill_(lo)
    drafter.pos_dev.fill_(end)


def snap_bytes(snap) -> int:
    n = _nbytes(snap.rec) + _nbytes(snap.conv) + _nbytes(snap.pending)
    win = getattr(snap, "window", None)
    if win is not None:
        n += _nbytes(win["k"]) + _nbytes(win["v"])
    return n


class SessionStore:
    """The resident sessions of one rank: an index, the page slabs, and what the live caches hold."""

    def __init__(self, e, drafter, budget: int, *, every_tokens: int | None = None,
                 fork_tokens: int | None = None) -> None:
        global KV_TAG
        self.e = e
        self.drafter = drafter
        KV_TAG = b"kv:fp8" if _kv_fp8(e) else b""        # patches/0220
        self.comps = layout(e.st)
        self.index = SessionIndex(budget, row_bytes(self.comps))
        self.every = every() if every_tokens is None else every_tokens
        self.fork_min = fork_min() if fork_tokens is None else fork_tokens
        self.reserve = reserve_bytes()
        self.slabs: dict[int, list] = {}
        self.live: dict[int, bytes] = {}         # page index -> key of the page the live caches hold there
        self.stats = {"copied": 0, "skipped": 0, "restores": 0}
        # patches/0180: one live map (and layout) per batch slot; ``comps`` / ``live`` are the current slot's
        self.cur = 0
        self.slot_comps: list[list[Comp]] = [self.comps]
        self.slot_live: list[dict[int, bytes]] = [self.live]
        self.disk = None                         # patches/0250: ``sessdisk.DiskTier`` (``attach_disk``)
        self.share = None                        # patches/0310: ``PrefixShare`` (``attach_share``)
        self.planned: dict[tuple, bool] = {}     # patches/0310: system-prompt marks planned, not saved yet
        if drafter is not None:
            e.snap_window = capture_window       # ``decode.take_snapshot`` keeps the drafter's window

    # -- patches/0180: batch slots -----------------------------------------------------------------------------------
    @staticmethod
    def _shape(comps: list[Comp]) -> list[tuple]:
        return [(c.per, c.mtp, tuple(c.live.shape), str(c.live.dtype), str(c.live.device)) for c in comps]

    def bind_slots(self, states: Sequence[Any]) -> None:
        """Serve every batch slot's ``State`` (slot 0 is the engine's own, the one the store was built on): each slot
        gets its own live map; the slabs are shared, so every slot's caches must have slot 0's layout."""

        if self.cur != 0:
            raise RuntimeError("bind_slots inside on()")
        comps = [layout(st) for st in states]
        want = self._shape(self.comps)
        for i, c in enumerate(comps):
            if self._shape(c) != want:
                raise RuntimeError(f"batch slot {i}'s caches do not have slot 0's layout: the session store cannot "
                                   "serve it (GLM53_TF_BATCH_SESSIONS=1)")
        if comps and [x.live.data_ptr() for x in comps[0]] != [x.live.data_ptr() for x in self.comps]:
            raise RuntimeError("batch slot 0 is not the state the session store was built on")
        self.slot_comps = comps or [self.comps]
        self.comps = self.slot_comps[0]
        self.slot_live = [self.live] + [{} for _ in comps[1:]]

    @contextlib.contextmanager
    def on(self, slot: int):
        """Context: saves, restores and ``begin`` act on batch slot ``slot``'s live caches and live map."""

        prev = self.cur
        if slot == prev:
            yield self
            return
        self.slot_live[prev] = self.live
        self.cur, self.comps, self.live = slot, self.slot_comps[slot], self.slot_live[slot]
        try:
            yield self
        finally:
            self.slot_live[slot] = self.live
            self.cur, self.comps, self.live = prev, self.slot_comps[prev], self.slot_live[prev]

    def attach_disk(self, tier) -> None:
        """patches/0250: an NVMe tier behind the store (``sessdisk.attach``); with GLM53_TF_SESSION_DISK_WRITE=evict
        the entries the index evicts are written first."""

        self.disk = tier
        if tier is not None and tier.policy == "evict":
            self.index.on_evict = tier.on_evict

    def attach_share(self, share: "PrefixShare | None") -> None:
        """patches/0310: marks at the end of the system prompt, ``prefix`` entries (at most ``share.keep``)."""

        self.share = share
        self.index.prefix_keep = share.keep if share is not None and share.keep > 0 else None

    def _plan_prefix(self, tag: int, ids: Sequence[int]) -> None:
        """patches/0310 (rank 0): a mark planned at the end of a system prompt; its entry's ``kind`` will be
        ``prefix`` (the last 256 planned are remembered: a request that never saves them leaves no trace)."""

        planned = self.planned
        planned[(tag, len(ids), _h(_bytes(ids)))] = True
        while len(planned) > 256:
            planned.pop(next(iter(planned)))

    def _planned_prefix(self, tag: int, ids: Sequence[int]) -> bool:
        planned = getattr(self, "planned", None)
        if not planned or not any(k[0] == tag and k[1] == len(ids) for k in planned):
            return False
        return planned.pop((tag, len(ids), _h(_bytes(ids))), None) is not None

    def live_of(self, slot: int) -> dict[int, bytes]:
        return self.live if slot == self.cur else self.slot_live[slot]

    def forget(self, slot: int) -> None:
        """The slot's caches hold nothing the store knows of (a failed prefill wrote them)."""

        if slot == self.cur:
            self.live = {}
        else:
            self.slot_live[slot] = {}

    def overlap(self, entry: Entry, slot: int) -> int:
        """Pages of ``entry`` the slot's live caches already hold (a restore there skips copying them)."""

        live = self.live_of(slot)
        return sum(1 for p, k in enumerate(entry.pages) if live.get(p) == k)

    def headroom(self) -> int:
        """Bytes the store may still grow by within its budget (batch admission leaves them free)."""

        return max(0, self.index.budget - self.index.used)

    # -- rank 0's decisions ----------------------------------------------------------------------------------------
    def plan(self, prompt: list[int], tag: int, need_mtp: bool, need_drafter: bool, cached: int,
             draft: bool, others: Sequence[Sequence[int]] = ()) -> Plan:
        """The entry to restore (when it resumes more than the live snapshot of ``cached`` tokens) and the marks.
        ``others`` (patches/0180, batch slots): the prompts of the requests running or admitted beside this one;
        a prefix shared with one of them is a fork point too (its entry may not be stored yet)."""

        if not draft:
            disk = getattr(self, "disk", None)
            return Plan(None, [], None, disk.digest() if disk is not None else 0)
        blocks = chain(prompt)
        best = self.index.find(prompt, tag, need_mtp, need_drafter, blocks)
        entry = best if best is not None and len(best.ids) > cached else None
        resume = max(cached, len(entry.ids) if entry is not None else 0)
        disk = getattr(self, "disk", None)
        found = None
        if disk is not None:                    # patches/0250: after RAM, the disk (when it resumes enough more)
            found = disk.lookup(prompt, tag, need_mtp, need_drafter, blocks, resume)
            if found is not None:
                entry, resume = None, len(found.ids)
            others = list(others) + [prompt[:disk.index.lcp(prompt, blocks)]]     # fork points on disk too
        has_mtp = need_mtp and self.e.w.mtp is not None
        share = getattr(self, "share", None)    # patches/0310: the end of the system prompt
        extra = share.points_of(prompt) if share is not None else ()
        marks = self.index.marks(prompt, tag, resume, has_mtp=has_mtp, drafter=need_drafter, every=self.every,
                                 fork_min=self.fork_min, blocks=blocks, others=others, extra=extra)
        if extra:
            points = set(grid_points(tag, len(prompt), extra))
            for m in marks:
                if m in points:
                    self._plan_prefix(tag, prompt[:m])
        if disk is not None:
            marks = [m for m in marks if disk.index.has(tag, prompt[:m], has_mtp, need_drafter) is None]
            return Plan(entry, marks, found, disk.digest())
        return Plan(entry, marks)

    def follow(self, msg: list[int]) -> Plan:
        """Rank 1: rank 0's plan, after checking both stores agree."""

        src, entry_id, length, n, *rest = msg
        marks, digest = rest[:n], rest[n]
        mine = self.index.digest()
        if mine != digest:
            raise RuntimeError(f"session stores diverged: rank 0 digest {digest}, rank 1 {mine}")
        entry = None
        if src:
            entry = self.index.entries.get(entry_id)
            if entry is None or len(entry.ids) != length:
                raise RuntimeError(f"rank 1 has no session entry {entry_id} of {length} tokens")
        plan = Plan(entry, list(marks))
        dsrc, did, dlen, ddigest = (rest[n + 1:n + 5] + [0, 0, 0, 0])[:4]      # patches/0250
        disk = getattr(self, "disk", None)
        if disk is not None:
            if disk.digest() != ddigest:
                raise RuntimeError(f"session disk indexes diverged: rank 0 digest {ddigest}, rank 1 {disk.digest()}")
            plan.disk_digest = ddigest
        if dsrc:
            d = disk.index.entries.get(did) if disk is not None else None
            if d is None or len(d.ids) != dlen:
                raise RuntimeError(f"rank 1 has no session disk entry {did} of {dlen} tokens")
            plan.disk = d
        return plan

    def _can_grow(self, n: int) -> bool:
        import torch

        if not self.comps or not self.comps[0].live.is_cuda:
            return True
        from . import memsafe

        free, _ = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        # patches/0550 (GLM53_TF_ADMIT_MEM=available): reclaimable page cache counts too, with admission's margins
        return memsafe.view(free, cached).usable - n >= self.reserve

    # -- both ranks -------------------------------------------------------------------------------------------------
    def begin(self, hit, cut: int) -> None:
        """A request resumes from ``hit`` (None: a fresh prefill) and writes the caches from ``cut`` on (the MTP rows
        from ``cut`` minus its pending rows): the live pages past that are gone."""

        if hit is not None:
            e = self.entry_of(hit)
            if e is not None:
                self.index.touch(e)
            if hit.pending is not None:
                cut -= hit.pending.shape[0]
        keep = max(cut, 0) // PAGE
        self.live = {p: k for p, k in self.live.items() if p < keep}

    def _runs(self, pairs: list[tuple[int, int]]):
        """(page index, physical page) pairs -> runs (first page, extent, first slot, pages) of consecutive both."""

        runs: list[list[int]] = []
        for p, phys in sorted(pairs):
            ext, slot = divmod(phys, self.index.extent)
            if runs and runs[-1][0] + runs[-1][3] == p and runs[-1][1] == ext and runs[-1][2] + runs[-1][3] == slot:
                runs[-1][3] += 1
            else:
                runs.append([p, ext, slot, 1])
        return runs

    def _copy(self, pairs: list[tuple[int, int]], has_mtp: bool, to_live: bool) -> None:
        for p, ext, slot, k in self._runs(pairs):
            slabs = self.slabs[ext]
            idx = None
            for c, slab in zip(self.comps, slabs):
                if c.mtp and not has_mtp:
                    continue
                if getattr(c.live, "is_paged", False):
                    idx = self._copy_paged(c, slab, p, slot, k, to_live, idx)
                    continue
                live = c.live[p * c.per:(p + k) * c.per]
                kept = slab[slot * c.per:(slot + k) * c.per]
                (live if to_live else kept).copy_(kept if to_live else live)

    @staticmethod
    def _copy_paged(c: Comp, slab, p: int, slot: int, k: int, to_live: bool, idx):
        """patches/0290: store pages p .. p + k - 1 <-> a paged live cache, whose logical pages are not consecutive
        rows. Pool pages as large as store pages: one gather / scatter over the run's physical pages (``idx``, built
        once a run and shared by every cache of the slot); larger pool pages: a copy a store page (each lies inside
        one pool page). Byte copies either way."""

        import torch

        live, kept = c.live, slab[slot * c.per:(slot + k) * c.per]
        if live.per != c.per:
            for j in range(k):
                a = live[(p + j) * c.per:(p + j + 1) * c.per]
                b = kept[j * c.per:(j + 1) * c.per]
                (a if to_live else b).copy_(b if to_live else a)
            return idx
        if p + k > len(live.slot.pages):             # restore maps them first (``_ensure_live``); a save reads them
            raise IndexError(f"session copy: store pages {p}..{p + k - 1} are not all mapped in this slot (KV pool)")
        if idx is None:
            idx = torch.tensor(live.slot.pages[p:p + k], dtype=torch.long).to(live.device, non_blocking=True)
        pv = live.phys.view(-1, c.per, *live.phys.shape[1:])
        kv = kept.view(k, c.per, *kept.shape[1:])
        if to_live:
            pv.index_copy_(0, idx, kv)
        else:
            torch.index_select(pv, 0, idx, out=kv)
        return idx

    def _sync_slabs(self) -> None:
        import torch

        for ext in [x for x in self.slabs if x not in self.index.extents]:
            del self.slabs[ext]
        for ext in self.index.extents:
            if ext not in self.slabs:
                self.slabs[ext] = [torch.empty((self.index.extent * c.per, *c.live.shape[1:]), dtype=c.live.dtype,
                                               device=c.live.device) for c in self.comps]

    def save_all(self, snaps: list, forced: list[int] | None = None) -> list[int]:
        """Store snapshots of the live state (rank 0 decides, rank 1 passes rank 0's decisions)."""

        decisions = decode_saves(forced, len(snaps)) if forced is not None else [None] * len(snaps)
        out: list[int] = []
        for snap, dec in zip(snaps, decisions):
            out += self.save(snap, dec).encode()
        return out

    def save(self, snap, forced=None, kind: str = "turn") -> Saved:
        tag = int(snap.grid)
        drafter = snap.drafter_end == len(snap.ids) and getattr(snap, "window", None) is not None
        if kind == "turn" and self._planned_prefix(tag, snap.ids):
            kind = "prefix"                     # patches/0310: a system-prompt mark (rank 0 keeps a few)
        res = self.index.save(tag=tag, ids=snap.ids, mtp_len=snap.mtp_len, drafter=drafter,
                              snap_bytes=snap_bytes(snap), kind=kind, forced=forced,
                              can_grow=self._can_grow if forced is None else None)
        self._sync_slabs()
        if getattr(self, "disk", None) is not None:     # patches/0250: write-through (the live caches hold the rows)
            self.disk.on_save(snap, drafter)
        if res.status != SAVED:
            if res.status == DUPLICATE:
                snap.session_entry = res.entry.id     # entry ids are never reused
            return res
        e = res.entry
        self._copy(res.new, e.has_mtp, to_live=False)
        lo = PAGE * len(e.pages)
        tail = []
        for c in self.comps:
            end = len(e.ids) if not c.mtp else (e.mtp_len if e.has_mtp else -1)
            a, b = c.rows(lo), c.rows(end) if end >= 0 else 0
            if b > a and getattr(c.live, "is_paged", False):     # patches/0290: a tail may run over several pages
                tail.append(c.live.gather(a, b))
                continue
            tail.append(c.live[a:b].clone() if b > a else None)
        e.payload = (snap, tail)
        snap.session_entry = e.id
        for p, k in enumerate(e.pages):
            self.live[p] = k
        return res

    def restore(self, entry: Entry, drafter=None):
        """Copy an entry into the live caches (pages the live caches do not hold already, the tail, the drafter's
        window when the request drafts with it); returns its snapshot for ``decode.prefill(resume=...)``."""

        snap, tail = entry.payload
        _ensure_live(self.comps, len(entry.ids))         # patches/0290: the slot's pages for the entry's rows
        todo = []
        for p, k in enumerate(entry.pages):
            if self.live.get(p) != k:
                todo.append((p, self.index.pages[k].phys))
        self._copy(todo, entry.has_mtp, to_live=True)
        lo = PAGE * len(entry.pages)
        for c, t in zip(self.comps, tail):
            if t is not None:
                a = c.rows(lo)
                if getattr(c.live, "is_paged", False):             # patches/0290: page by page
                    c.live.write(a, t)
                    continue
                c.live[a:a + t.shape[0]].copy_(t)
        self.stats["copied"] += len(todo)
        self.stats["skipped"] += len(entry.pages) - len(todo)
        self.stats["restores"] += 1
        self.live = {p: k for p, k in enumerate(entry.pages)}
        if drafter is not None and snap.window is not None:
            restore_window(drafter, snap.window)
        self.index.touch(entry)
        return snap

    # -- patches/0250: the disk tier ---------------------------------------------------------------------------------
    def prefetch(self, plan: Plan) -> None:
        """Start reading ``plan.disk`` into the current slot's caches (both ranks, as soon as they know the plan);
        the live caches hold nothing the store knows of from here on."""

        if plan is None or plan.disk is None or plan.load is not None:
            return
        _ensure_live(self.comps, len(plan.disk.ids))     # patches/0290: pages to read into
        plan.load = self.disk.start_load(plan.disk, self.comps, self.live)
        self.live = {}

    def restore_disk(self, plan: Plan, drafter=None):
        """Finish ``plan.disk``'s read (both ranks, where a RAM restore would copy); both ranks agree on the outcome.
        Returns its snapshot for ``decode.prefill(resume=...)``, or None: either rank failed, the entry is dropped
        on both and the request prefills from scratch."""

        self.prefetch(plan)
        snap = self.disk.finish_load(plan.load)
        plan.load = None
        if not self.disk.agree(snap is not None):
            self.disk.drop(plan.disk)
            self.live = {}
            self.stats["disk_fallbacks"] = self.stats.get("disk_fallbacks", 0) + 1
            return None
        self.live = {p: k for p, k in enumerate(plan.disk.pages)}
        if drafter is not None and snap.window is not None:
            restore_window(drafter, snap.window)
        self.disk.touch(plan.disk)
        self.stats["disk_restores"] = self.stats.get("disk_restores", 0) + 1
        return snap

    def entry_of(self, snap) -> Entry | None:
        """The stored entry of a snapshot (saved, or found a duplicate of one), if it is still stored."""

        i = getattr(snap, "session_entry", None)
        return self.index.entries.get(i) if i is not None else None

    def describe(self) -> str:
        ix = self.index
        disk = getattr(self, "disk", None)
        return (f"{len(ix.entries)} entries, {len(ix.pages)} pages, {ix.used / 2 ** 30:.2f} of "
                f"{ix.budget / 2 ** 30:.2f} GiB" + (f"; {disk.describe()}" if disk is not None else ""))
