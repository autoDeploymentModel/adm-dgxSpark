"""Prompt-lookup drafts for GLM-5.3-Flash (patches/0020): continue the longest earlier occurrence of the text's
suffix, with no model forward.

Agent traffic (file edits, tool calls, JSON, code quoting the context) repeats long spans of what is already in
the prompt or the reply. ``SuffixIndex`` keeps every ``n``-gram of the request's history (prompt, then every
committed token) and, each round, finds the earlier occurrence whose backward match with the history's end is
longest (ties to the most recent); the tokens that followed it are the drafts (``copy``: a match that overlaps the
end continues periodically, as an LZ77 copy does). The Nemotron lanes' ``SuffixLookupProposer`` and Qwen's
``CopyIndex`` draw from the context the same way.

``Lookup`` decides each round whether to spend a verify window on those tokens and how many: the drafts are
verified by the same window, keyed sampler and commit as every other draft, so a draft is kept exactly when it
equals the token serial decoding produces there (greedy or sampled), and the reply is byte-identical to serial
decoding whatever is proposed. The decision only changes the speed:

- forced (policy ``lN[:M]``): every round with a match of at least M tokens verifies up to N of its tokens; the
  other rounds draft with the MTP head as ``auto`` does.
- gated (``auto`` with GLM53_TF_LOOKUP=1, the default): a round with a match of at least GLM53_TF_LOOKUP_MIN
  tokens verifies the k tokens (0 to 7) with the most expected committed tokens per millisecond,
  (1 + p + ... + p^k) / (verify window of k + 1 rows + the catch-up of the rows the drafters missed), and only
  when that beats the tokens a millisecond this request's MTP / DFlash2 rounds have committed (their recent
  rounds, priced as ``decode.DrafterChoice`` prices them). ``p``, the chance a lookup draft is kept given the
  one before it was, is a running estimate per match-length band, starting from a cautious prior: a short match
  in prose is often a coincidence, a match of dozens of tokens is usually a copy. A band of matches of 16 tokens
  or more that the gate skipped 8 times is tried once, so its estimate can recover.

Everything here is a function of the committed tokens, the load-time costs (the slower rank's, the same on
both) and the policy code rank 0 sends in the request header, so both ranks make the same decision every round
without exchanging anything. Pure Python (no torch): the unit tests run anywhere.
"""

from __future__ import annotations

import os
from typing import Sequence

LOOKUP_KIND = 20                  # policy code kind of ``lN[:M]``: [20, N, M, 0]
DEFAULT_MIN = 3                   # ``lN``'s match threshold when M is not given
from . import deep as _deep                     # patches/0380
from .vision_prep import VBASE                   # patches/0500: virtual ids of image rows

MAX_DRAFTS = _deep.DRAFTS         # a verify window holds the pending token and up to 7 drafts (0380: up to 15)
CANDIDATES = 64                   # earlier occurrences of the suffix's n-gram examined a round (most recent first)
EXTEND = 64                       # a backward match is not measured past this many tokens
# (shortest match of the band, prior p): the chance a lookup draft is kept after a kept one, before this request
# has evidence. Cautious for short matches, which prose makes by chance.
BANDS = ((0, 0.45), (8, 0.7), (16, 0.8), (32, 0.9))
PRIOR_WEIGHT = 2.0                # trials the prior counts for
DECAY = 0.85                      # a band's evidence fades by this a round that updates it
ALT_WINDOW = 8                    # the other drafters' rate: their last 8 rounds
PROBE_EVERY = 8                   # a band of matches of 16+ tokens the gate skipped this many times is tried once
PROBE_MATCH = 16


def env_settings() -> tuple[int, int]:
    """(on, min match) for ``auto`` from GLM53_TF_LOOKUP (default 1) and GLM53_TF_LOOKUP_MIN (default 4). Read on
    rank 0 only: the values travel in the request header."""

    on = os.environ.get("GLM53_TF_LOOKUP", "1").strip().lower() not in ("0", "false", "off", "no", "")
    least = int(os.environ.get("GLM53_TF_LOOKUP_MIN", "4"))
    if not 1 <= least <= 64:
        raise ValueError(f"GLM53_TF_LOOKUP_MIN={least}: expected 1 to 64")
    return int(on), least


def parse_policy(spec: str) -> list[int] | None:
    """``lN`` or ``lN:M`` -> [LOOKUP_KIND, N, M, 0]; None when ``spec`` is not a lookup spec. N from 1 to 7 (the
    most drafts a round), M from 1 to 64 (the shortest match that drafts)."""

    spec = str(spec).strip()
    if not spec.startswith("l"):
        return None
    parts = spec[1:].split(":")
    bad = ValueError(f"draft policy {spec!r}: expected lN or lN:M (N from 1 to {MAX_DRAFTS}, M from 1 to 64)")
    if len(parts) not in (1, 2):
        raise bad
    try:
        most = int(parts[0])
        least = int(parts[1]) if len(parts) == 2 else DEFAULT_MIN
    except ValueError:
        raise bad from None
    if not 1 <= most <= MAX_DRAFTS or not 1 <= least <= 64:
        raise bad
    return [LOOKUP_KIND, most, least, 0]


def with_lookup(code: list[int], has_mtp: bool, dflash_code: list[int]) -> list[int]:
    """Rank 0: the policy code a request runs, lookup settings included. ``auto`` codes (kind 4, 5) gain
    [on, min match] from the environment; ``lN`` needs the MTP head for the rounds without a match, so on a
    checkpoint without it the request runs ``dflash_code`` (DFlash2 drafts, no lookup)."""

    if code[0] == LOOKUP_KIND and not has_mtp:
        return list(dflash_code)
    if code[0] in (4, 5) and len(code) == 4:
        return list(code) + list(env_settings())
    return list(code)


def lookup_for(code: Sequence[int], prompt: Sequence[int], costs: dict, *, eos: Sequence[int] = (),
               stop_eos: bool = True) -> "Lookup | None":
    """The request's ``Lookup`` for its policy code, or None when it drafts none."""

    if code[0] == LOOKUP_KIND:
        return Lookup(prompt, costs, most=code[1], min_match=code[2], gated=False, eos=eos, stop_eos=stop_eos)
    if code[0] in (4, 5) and len(code) >= 6 and code[4]:
        return Lookup(prompt, costs, most=MAX_DRAFTS, min_match=code[5], gated=True, eos=eos, stop_eos=stop_eos)
    return None


# -- the matcher ----------------------------------------------------------------------------------------------------
class SuffixIndex:
    """Where every ``n``-gram of a growing token history ends, for the longest earlier match of its suffix.

    ``extend`` appends tokens (O(1) each); ``match`` returns (length, end): ``history[end - length:end]`` equals
    the last ``length`` tokens, ``end < len(history)``, the longest such match among the ``candidates`` most
    recent occurrences of the last ``n`` tokens (ties to the most recent), measured up to ``extend_to`` tokens;
    (0, -1) when the last n-gram never occurred before."""

    def __init__(self, n: int = 3, *, candidates: int = CANDIDATES, extend_to: int = EXTEND) -> None:
        if n < 1:
            raise ValueError("n must be positive")
        self.n = n
        self.candidates = candidates
        self.extend_to = max(extend_to, n)
        self.tokens: list[int] = []
        self.ends: dict[tuple[int, ...], list[int]] = {}
        self.indexed = 0            # n-grams ending at or before this many tokens are in ``ends``
        self.owner: object = None   # the ``Lookup`` extending it (``reuse_index`` hands it to the next request)

    def __len__(self) -> int:
        return len(self.tokens)

    def extend(self, tokens: Sequence[int]) -> None:
        self.tokens.extend(int(t) for t in tokens)

    def _index(self) -> None:
        # the n-gram ending at the history's end is the query itself: it joins once a token follows it, so a match
        # always has a continuation
        n, t = self.n, self.tokens
        first, last = max(self.indexed, n), len(t)          # new n-grams end at first .. last - 1
        if first < last:
            ends = self.ends
            grams = zip(*(t[first - n + i:last - n + i] for i in range(n)))
            for end, key in zip(range(first, last), grams):
                got = ends.get(key)
                if got is None:
                    ends[key] = [end]
                else:
                    got.append(end)
        self.indexed = max(self.indexed, last)

    def match(self) -> tuple[int, int]:
        t = self.tokens
        L = len(t)
        if L <= self.n:
            return 0, -1
        self._index()
        ends = self.ends.get(tuple(t[L - self.n:]))
        if not ends:
            return 0, -1
        best_len, best_end = 0, -1
        for end in reversed(ends[-self.candidates:]):
            length = self.n                     # the n-gram matches by construction
            limit = min(self.extend_to, end)
            while length < limit and t[end - 1 - length] == t[L - 1 - length]:
                length += 1
            if length > best_len:
                best_len, best_end = length, end
                if length >= self.extend_to:
                    break
        return best_len, best_end

    def copy(self, end: int, count: int) -> list[int]:
        """The ``count`` tokens that follow position ``end`` if the history repeats from there: past the history's
        end the copy reads its own output (an overlapping match continues with its period)."""

        t = self.tokens
        L = len(t)
        out: list[int] = []
        for i in range(count):
            j = end + i
            out.append(t[j] if j < L else out[j - L])
        return out

    def propose(self, count: int, min_match: int = 1) -> tuple[list[int], int]:
        """(up to ``count`` drafts, match length) from the longest match of at least ``min_match`` tokens."""

        length, end = self.match()
        if end < 0 or length < min_match or count <= 0:
            return [], length
        out = self.copy(end, count)
        for i, d in enumerate(out):        # patches/0500: an image row's virtual id is never a token to draft
            if d >= VBASE:
                return out[:i], length
        return out, length


_last: list[SuffixIndex] = []         # the previous request's index (prompt and reply), for the next turn


def reuse_index(n: int, prompt: Sequence[int]) -> SuffixIndex:
    """An index of ``prompt``: the previous request's, extended, when ``prompt`` begins with its whole history
    (the next turn of a conversation: indexing a 100k-token prompt from scratch takes ~0.1 s), else a new one.
    Matches are a function of the tokens alone, so reuse never changes a proposal."""

    prompt = [int(t) for t in prompt]
    idx = _last[0] if _last else None
    if idx is None or idx.n != n or len(idx.tokens) > len(prompt) or prompt[:len(idx.tokens)] != idx.tokens:
        idx = SuffixIndex(n)
    idx.extend(prompt[len(idx.tokens):])
    _last[:] = [idx]
    return idx


# -- per-round decision -------------------------------------------------------------------------------------------
def round_ms(costs: dict, arm: str, rows: int, steps: int, backlog: int) -> float:
    """Model ms of a round, as ``decode.DrafterChoice.cost`` prices it (``arm`` "m" MTP, "f" DFlash2, "l" lookup:
    the window only)."""

    verify = costs["verify"][min(rows, len(costs["verify"])) - 1]
    if arm == "l":
        return verify
    if arm == "m":
        return (verify + costs.get("mtp", 0.0) + costs.get("mtp_step", 0.0) * max(steps - 1, 0)
                + costs.get("mtp_row", 0.0) * max(backlog - 1, 0))
    return verify + costs.get("block", 0.0) + costs.get("taps_row", 0.0) * backlog


def best_depth(p: float, costs: dict, most: int, row_ms: float = 0.0) -> tuple[int, float]:
    """(k, rate): the number of drafts (1 to ``most``) whose expected committed tokens, 1 + p + ... + p^k, per
    ms of a (k + 1)-row window (plus ``row_ms`` a committed row for the drafters' catch-up) is highest."""

    best, best_rate = 0, 0.0
    expected = run = 1.0
    verify = costs["verify"]
    for k in range(1, min(most, len(verify) - 1) + 1):
        run *= p
        expected += run
        rate = expected / (verify[k] + row_ms * expected)
        if rate > best_rate:
            best, best_rate = k, rate
    return best, best_rate


class Lookup:
    """A request's lookup drafter: ``plan`` before each round (the drafts, or [] to let the other drafters draft),
    ``record`` after it."""

    def __init__(self, prompt: Sequence[int], costs: dict, *, most: int = MAX_DRAFTS, min_match: int = 4,
                 gated: bool = True, eos: Sequence[int] = (), stop_eos: bool = True) -> None:
        self.costs = costs
        self.most = max(1, min(int(most), MAX_DRAFTS, len(costs["verify"]) - 1))
        self.min_match = max(1, int(min_match))
        self.gated = gated
        self.eos = frozenset(int(t) for t in eos) if stop_eos else frozenset()
        self.prompt = [int(t) for t in prompt]
        self.index = reuse_index(min(self.min_match, 8), self.prompt)
        self.index.owner = self
        self.prompt_len = len(prompt)
        self.synced = 0                           # tokens of the decode loop's ``out`` in the index
        self.acc = [0.0] * len(BANDS)             # decayed kept drafts, trials per band
        self.tri = [0.0] * len(BANDS)
        self.alt: list[tuple[int, float]] = []    # (tokens committed, model ms) of recent non-lookup rounds
        # a committed row is later taken by the drafter that drafts next (an MTP row or DFlash2's taps)
        self.row_ms = max(costs.get("mtp_row", 0.0), costs.get("taps_row", 0.0))
        self.skipped = [0] * len(BANDS)          # gated-out rounds per band since its last lookup round
        self.band = 0
        self.rounds = self.drafted = self.accepted = 0

    def _band(self, length: int) -> int:
        b = 0
        for i, (least, _) in enumerate(BANDS):
            if length >= least:
                b = i
        return b

    def p(self, band: int) -> float:
        prior = BANDS[band][1]
        return (self.acc[band] + prior * PRIOR_WEIGHT) / (self.tri[band] + PRIOR_WEIGHT)

    def alt_rate(self) -> float:
        """Tokens a model ms of this request's recent MTP / DFlash2 rounds; before any, an MTP round keeping one
        draft."""

        if self.alt:
            return sum(k for k, _ in self.alt) / sum(ms for _, ms in self.alt)
        c = self.costs
        return 2.0 / (c["verify"][min(2, len(c["verify"])) - 1] + c.get("mtp", 0.0))

    def sync(self, out: Sequence[int]) -> None:
        """The history is the prompt then ``out`` (the decode loop's tokens: every committed one and the pending
        token, which is already the exact sample for its position)."""

        if self.index.owner is not self:          # a later request took the shared index: a private one
            self.index = SuffixIndex(self.index.n)
            self.index.extend(self.prompt + [int(t) for t in out[:self.synced]])
            self.index.owner = self
        if self.synced < len(out):
            self.index.extend(out[self.synced:])
            self.synced = len(out)

    def plan(self, out: Sequence[int], room: int) -> list[int]:
        """The drafts for the positions after ``out[-1]`` (at most ``room``), or [] for a round of the other
        drafters."""

        self.sync(out)
        most = min(self.most, room)
        if most <= 0:
            return []
        drafts, length = self.index.propose(most, self.min_match)
        if self.eos:                       # a draft past the end of the reply is never kept
            for i, d in enumerate(drafts):
                if d in self.eos:
                    drafts = drafts[:i]
                    break
        if not drafts:
            return []
        self.band = self._band(length)
        opt = getattr(self, "opt", None)          # patches/0071: surplus at the request's running rate
        if self.gated and opt is not None:
            b = self.band
            k, surplus = opt.lookup_depth(self.p(b), len(drafts), self.row_ms)
            if k == 0 or surplus <= 0.0:
                self.skipped[b] += 1
                if k == 0 or BANDS[b][0] < PROBE_MATCH or self.skipped[b] < PROBE_EVERY:
                    return []
            self.skipped[b] = 0
            drafts = drafts[:k]
        elif self.gated:
            b = self.band
            k, rate = best_depth(self.p(b), self.costs, len(drafts), self.row_ms)
            if k == 0 or rate <= self.alt_rate():
                # a long match's acceptance is learned only by trying it: once in a while, it is
                self.skipped[b] += 1
                if k == 0 or BANDS[b][0] < PROBE_MATCH or self.skipped[b] < PROBE_EVERY:
                    return []
            self.skipped[b] = 0
            drafts = drafts[:k]
        return drafts

    def record(self, arm: str, rows: int, steps: int, backlog: int, keep: int) -> None:
        """After a round: ``arm`` "l" updates the band's acceptance; another arm's committed tokens and model ms
        join the rate lookup rounds must beat."""

        if arm == "l":
            drafts = rows - 1
            kept = keep - 1
            b = self.band
            self.acc[b] = self.acc[b] * DECAY + kept
            self.tri[b] = self.tri[b] * DECAY + kept + (1 if kept < drafts else 0)
            self.rounds += 1
            self.drafted += drafts
            self.accepted += kept
            return
        self.alt.append((keep, round_ms(self.costs, arm, rows, steps, backlog)))
        del self.alt[:-ALT_WINDOW]
