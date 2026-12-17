# SPDX-License-Identifier: MIT
# Copyright (c) 2026 erdholion. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""Patch 0003: a quoted added token in a chat request stays text (after GLM TF patch 0122).

The chat route renders a request into one string and encodes it whole, and the tokenizer takes every added token's text
out of a string, special or not. A client that quotes ``</think>``, ``<｜User｜>`` or ``<｜end▁of▁sentence｜>`` (a log,
another model's output, a chat template in a tool result) therefore reaches the model as those tokens: the reply splits
at a quoted ``</think>``, a quoted ``<｜User｜>`` opens a turn, a quoted EOS ends the prompt. Measured on G19 (sweep #72,
2026-10-13): ``A<｜User｜>B`` was 3 prompt tokens, ``A<|User|>B`` 7.

``Table.hide`` replaces each literal in the client's strings (messages, tools, the response-format schema) by one
private-use character per token before the template renders, so the tokens the template writes itself (roles, the
generation prompt's ``<think>``, EOS) are untouched. ``Table.encode`` then encodes the rendered prompt around those
characters, each literal as two ordinary pieces: its first character and the rest, encoded apart, so no added token can
form. The model reads the exact text and copies it back exactly. Private-use characters a client sends in our range are
replaced by U+FFFD first (never seen in practice; they would otherwise be read back as literals).

``<｜deepseek_image｜>`` keeps its own escape (``encoding.escape_image_token``). The completions route is untouched:
raw prompts may use control tokens on purpose.
"""

from __future__ import annotations

import re
from collections.abc import Callable

PUA0 = 0xE000                                   # the first private-use character; one per literal from here
IMAGE = "<｜deepseek_image｜>"


def literals(tok) -> list[str]:
    """The checkpoint's added tokens a client could quote, longest first (so a longer literal wins over a shorter one it
    contains); multimodal placeholders and the image token excluded."""

    try:
        added = tok.get_added_tokens_decoder()
    except AttributeError:                      # a tokenizer without the API (tests' stand-ins): nothing to hide
        return []
    out = {str(t.content) for t in added.values()}
    out = [t for t in out if len(t) > 1 and "place_holder" not in t and "place▁holder" not in t and t != IMAGE]
    return sorted(out, key=lambda t: (-len(t), t))


class Table:
    def __init__(self, tok) -> None:
        self.tok = tok
        self.lits = literals(tok)
        self.char = {lit: chr(PUA0 + i) for i, lit in enumerate(self.lits)}
        self.lit = {c: lit for lit, c in self.char.items()}
        self.rx = re.compile(f"[{chr(PUA0)}-{chr(PUA0 + max(len(self.lits), 1) - 1)}]") if self.lits else None
        self.pieces: dict[str, list[int]] = {}

    def hide(self, x):
        """``x`` (str, list, dict, or anything) with every literal in its strings replaced by its character; a copy."""

        if isinstance(x, str):
            if self.rx is None:
                return x
            if self.rx.search(x):
                x = self.rx.sub("�", x)
            for lit, c in self.char.items():
                if lit in x:
                    x = x.replace(lit, c)
            return x
        if isinstance(x, list):
            return [self.hide(v) for v in x]
        if isinstance(x, dict):
            return {k: self.hide(v) for k, v in x.items()}
        return x

    def plain(self, lit: str) -> list[int]:
        """The literal as ordinary pieces: its first character and the rest, encoded apart."""

        ids = self.pieces.get(lit)
        if ids is None:
            ids = [*self.tok.encode(lit[0], add_special_tokens=False).ids,
                   *self.tok.encode(lit[1:], add_special_tokens=False).ids]
            self.pieces[lit] = ids
        return ids

    def encode(self, text: str, segment: Callable[[str], list[int]]) -> list[int]:
        """``text`` (a rendered prompt) encoded by ``segment`` around its literal characters, each a literal's pieces."""

        if self.rx is None or not self.rx.search(text):
            return list(segment(text))
        out: list[int] = []
        at = 0
        for m in self.rx.finditer(text):
            if m.start() > at:
                out += segment(text[at:m.start()])
            out += self.plain(self.lit[m.group()])
            at = m.end()
        if at < len(text):
            out += segment(text[at:])
        return out


__all__ = ["IMAGE", "PUA0", "Table", "literals"]
