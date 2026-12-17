"""The Spark engine's OpenAI server: 0.3.4's CUDA server with its request rules (stop strings, reasoning fields,
context errors, /metrics, /tokenize, images, structured output, tool fixes), served through ``CUDA_SERVE``.

One request decodes at a time, as one exact stream: drafted output is byte-identical to serial decoding on the
same engine. The chat template is the model's own ``chat_template.jinja``; Qwen tool calls are parsed from the
reply; with thinking on, text before ``</think>`` streams as ``reasoning_content``.

A family's CUDA engine (``cuda_engine`` in its package) provides:

    eos                                              # token ids that end a reply
    generate(prompt, max_tokens, sampling, on_tokens) -> dict
                                                     # decode; on_tokens(new_ids) returns True to stop early
    follow()                                         # two GPUs: rank 1 mirrors every request rank 0 serves

``tensorfold serve MODEL`` builds the engine and serves it here (see ``tensorfold.cli``).
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import traceback
import uuid
from datetime import datetime
from tensorfold.server.stacks import Rearming
from pathlib import Path
from typing import Any, Callable

from tensorfold.server.cancellation import RequestCancelled, socket_cancellation     # patches/0600 (upstream 24afe5e)

_THINK_END = "</think>"
_CALL_OPEN, _CALL_CLOSE = "<tool_call>", "</tool_call>"
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)
_TOOL_FUNCTION_BLOCK_RE = re.compile(r"^\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*$", re.IGNORECASE | re.DOTALL)
_TOOL_PARAMETER_BLOCK_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.IGNORECASE | re.DOTALL)
# GLM-4.5 to 5.3: <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>
_GLM_ARG_RE = re.compile(r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


# -- text helpers (same rules as the Mac lane server) ---------------------------------------

def _partial_tag(text: str, tag: str) -> int:
    for k in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class StreamDecoder:
    """The text of a growing token list, decoding only a short window each time tokens arrive.

    Decoding the whole reply every round grows with its length. Each step decodes the tokens from
    ``prefix`` on twice, with and without the newest ones, and appends the difference, the way vLLM
    detokenizes: the shared window keeps a decoder's leading-space and byte-level rules the same on
    both sides. A trailing partial multi-byte character waits for the next tokens.
    """

    def __init__(self, tok, skip: tuple[int, ...] = ()):
        self.tok, self.skip = tok, frozenset(skip)
        self.ids: list[int] = []
        self.text = ""
        self.prefix = 0             # window start
        self.read = 0               # tokens already reflected in ``text``

    def _decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def add(self, new: list[int]) -> str:
        self.ids.extend(t for t in new if t not in self.skip)
        before = self._decode(self.ids[self.prefix:self.read])
        after = self._decode(self.ids[self.prefix:])
        if len(after) > len(before) and not after.endswith("\ufffd"):
            self.text += after[len(before):]
            self.prefix, self.read = self.read, len(self.ids)
        return self.text

    def final(self) -> str:
        """Everything, including a trailing partial character (as decoding it all at once gives)."""

        before = self._decode(self.ids[self.prefix:self.read])
        return self.text + self._decode(self.ids[self.prefix:])[len(before):]


def split_thinking(text: str, *, finished: bool) -> tuple[str, str]:
    end = text.find(_THINK_END)
    if end < 0:
        return text[: len(text) - (0 if finished else _partial_tag(text, _THINK_END))], ""
    return text[:end], text[end + len(_THINK_END):].lstrip("\n")


def hide_tool_calls(text: str, *, finished: bool) -> str:
    out: list[str] = []
    pos = 0
    while True:
        start = text.find(_CALL_OPEN, pos)
        if start < 0:
            tail = text[pos:]
            out.append(tail[: len(tail) - (0 if finished else _partial_tag(tail, _CALL_OPEN))])
            return "".join(out)
        out.append(text[pos:start])
        end = text.find(_CALL_CLOSE, start)
        if end < 0:
            return "".join(out)
        pos = end + len(_CALL_CLOSE)


def _visible_spans(text: str, *, finished: bool) -> tuple[str, list[tuple[int, int]]]:
    """patches/0160: ``hide_tool_calls``'s text plus, for each kept piece, (its start in the result, its start in
    ``text``), so a position in the visible text maps back to the raw text."""

    out: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = n = 0
    while True:
        start = text.find(_CALL_OPEN, pos)
        if start < 0:
            tail = text[pos:]
            tail = tail[: len(tail) - (0 if finished else _partial_tag(tail, _CALL_OPEN))]
            spans.append((n, pos))
            out.append(tail)
            return "".join(out), spans
        spans.append((n, pos))
        out.append(text[pos:start])
        n += start - pos
        end = text.find(_CALL_CLOSE, start)
        if end < 0:
            return "".join(out), spans
        pos = end + len(_CALL_CLOSE)


def _raw_index(spans: list[tuple[int, int]], index: int) -> int:
    """patches/0160: the raw position of visible position ``index`` (``_visible_spans``)."""

    vis, raw = 0, 0
    for v, r in spans:
        if v > index:
            break
        vis, raw = v, r
    return raw + index - vis


def parse_stop(value: Any) -> list[str] | None:
    """patches/0160: OpenAI's ``stop`` (a string or a list of strings) as a list without empty strings; raises
    ValueError for anything else."""

    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("stop must be a string or a list of strings")
    return [v for v in value if v]


def find_stop(text: str, stops: list[str], start: int = 0) -> int:
    """patches/0160: the earliest position (from ``start``) where any stop string begins, or -1."""

    best = -1
    for s in stops:
        i = text.find(s, start)
        if i >= 0 and (best < 0 or i < best):
            best = i
    return best


def stop_holdback(text: str, stops: list[str]) -> int:
    """patches/0160: how many trailing characters could still begin a stop string (held back while streaming)."""

    return max((_partial_tag(text, s) for s in stops), default=0)


def reasoning_fields(text: str) -> dict[str, str]:
    """patches/0160: the reply's reasoning under the field names GLM53_TF_REASONING_FIELDS asks for:
    ``both`` (default: ``reasoning_content`` and ``reasoning``), ``reasoning_content`` or ``reasoning``."""

    mode = (os.environ.get("GLM53_TF_REASONING_FIELDS") or "both").strip().lower()
    if mode == "reasoning_content":
        return {"reasoning_content": text}
    if mode == "reasoning":
        return {"reasoning": text}
    return {"reasoning_content": text, "reasoning": text}


def _tool_name(tool: dict[str, Any]) -> str:
    fn = tool.get("function") if isinstance(tool, dict) else None
    return str((fn or tool).get("name") or "").strip() if isinstance(tool, dict) else ""


TOOL_FIXES_ENV = "GLM53_TF_TOOL_FIXES"
TOOL_FIXES = ("history", "reasoning", "choice", "args", "thinkcalls", "grammar")
TOOL_FIXES_ALL = ("history", "reasoning", "choice", "args", "thinkcalls")


def tool_fixes(raw: str | None = None) -> frozenset[str]:
    """patches/0620: GLM53_TF_TOOL_FIXES, a comma list of the tool-calling fixes to apply (docs/TOOL-CALLING.md):
    ``history``, ``reasoning``, ``choice``, ``args``, ``thinkcalls``, ``grammar``; ``all`` = every one but ``grammar``;
    empty / ``0`` / ``off`` (default): none, every request as before. Raises ValueError for an unknown name."""

    raw = os.environ.get(TOOL_FIXES_ENV, "") if raw is None else raw
    names: set[str] = set()
    for part in raw.replace(" ", "").lower().split(","):
        if part in ("", "0", "off", "none"):
            continue
        if part == "all":
            names.update(TOOL_FIXES_ALL)
        elif part in TOOL_FIXES:
            names.add(part)
        else:
            raise ValueError(f"{TOOL_FIXES_ENV}={raw!r}: unknown fix {part!r} (expected all or a comma list of "
                             f"{', '.join(TOOL_FIXES)})")
    return frozenset(names)


_JSON_TYPES = {bool: "boolean", int: "integer", float: "number", str: "string", list: "array", dict: "object",
               type(None): "null"}


def schema_types(prop: Any) -> frozenset[str] | None:
    """patches/0620: the JSON types a parameter schema allows (``type`` as a string or a list, ``anyOf`` / ``oneOf``
    of typed members, ``enum`` / ``const`` values), or None when the schema does not say (untyped, ``$ref``, ...)."""

    if not isinstance(prop, dict):
        return None
    kind = prop.get("type")
    if isinstance(kind, str):
        return frozenset({kind})
    if isinstance(kind, list) and kind and all(isinstance(k, str) for k in kind):
        return frozenset(kind)
    for key in ("anyOf", "oneOf"):
        members = prop.get(key)
        if isinstance(members, list) and members:
            found: set[str] = set()
            for member in members:
                sub = schema_types(member)
                if sub is None:
                    return None
                found |= sub
            return frozenset(found)
    values = prop["enum"] if isinstance(prop.get("enum"), list) and prop["enum"] else (
        [prop["const"]] if "const" in prop else None)
    if values is not None:
        return frozenset(_JSON_TYPES.get(type(v), "string") for v in values)
    return None


def _fits(value: Any, types: frozenset[str]) -> bool:
    kind = _JSON_TYPES.get(type(value))
    return kind in types or (kind == "integer" and "number" in types)


def typed_value(raw: str, prop: Any) -> Any:
    """patches/0620 (``GLM53_TF_TOOL_FIXES=args``): a GLM ``<arg_value>`` read by its parameter schema. A schema that
    allows a string keeps the text as written (``null`` becomes None only when null is allowed too); one that does
    not reads JSON of an allowed type, then the value closed (#87), a quoted number / boolean unquoted, Python's
    ``True`` / ``False`` / ``None``, an integral float as an integer; anything else stays the text (as before). An
    untyped schema reads as before 0620 (JSON, else the text)."""

    types = schema_types(prop)
    if types is None:
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return _closed_value(raw, None)
    if "string" in types:
        return None if "null" in types and raw.strip() == "null" else raw
    text = raw.strip()
    candidates: list[Any] = []
    for attempt in (text, closed_json(text) if types & {"array", "object"} else None):
        if attempt is None:
            continue
        try:
            candidates.append(json.loads(attempt))
        except (json.JSONDecodeError, ValueError):
            pass
    if candidates and isinstance(candidates[0], str):           # "5" / "true" quoted
        try:
            candidates.append(json.loads(candidates[0].strip()))
        except (json.JSONDecodeError, ValueError):
            pass
    python = {"True": True, "False": False, "None": None}
    if text in python:
        candidates.append(python[text])
    for value in candidates:
        if isinstance(value, float) and "integer" in types and "number" not in types and value.is_integer():
            value = int(value)
        if _fits(value, types):
            return value
    return raw


def _glm_call(block: str, tools: list[dict[str, Any]]) -> tuple[str | None, dict[str, Any]]:
    """GLM's ``name<arg_key>k</arg_key><arg_value>v</arg_value>...`` body, the way vLLM's glm47 parser reads it:
    the name is the text before the first ``<arg_key>``; a value is kept as text when the tool's schema types the
    parameter as a string, and read as JSON otherwise (falling back to the text). patches/0620: with
    ``GLM53_TF_TOOL_FIXES=args`` each value is read by its whole schema (``typed_value``)."""

    cut = block.find("<arg_key>")
    name = (block if cut < 0 else block[:cut]).strip()
    if not name or "<" in name or "\n" in name:
        return None, {}
    schema: dict[str, Any] = {}
    for t in tools:
        if _tool_name(t).lower() == name.lower():
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            schema = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, dict) else {}
    args: dict[str, Any] = {}
    by_schema = "args" in tool_fixes()                      # patches/0620
    for m in _GLM_ARG_RE.finditer(block):
        key, raw = m.group(1).strip(), m.group(2)
        if by_schema:
            args[key] = typed_value(raw, schema.get(key))
            continue
        kind = (schema.get(key) or {}).get("type") if isinstance(schema.get(key), dict) else None
        if kind == "string":
            args[key] = raw
            continue
        try:
            args[key] = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            args[key] = _closed_value(raw, kind)
    return name, args


from tensorfold.tool_parameters import closed_json  # noqa: E402  (issue #87's repair, shared with the CUDA server)


def _closed_value(raw: str, kind: Any) -> Any:
    """patches/0600: a value that is not JSON as written. When the tool's schema types it as an array / object and it
    only stops short of its closing brackets (#87: GLM ends a nested argument one ``]`` / ``}`` short), the closed
    value if it then parses to that type; otherwise the text, as before."""

    if kind in ("array", "object"):
        fixed = closed_json(raw)
        if fixed is not None:
            try:
                value = json.loads(fixed)
            except (json.JSONDecodeError, ValueError):
                return raw
            if isinstance(value, list if kind == "array" else dict):
                return value
    return raw


def parse_tool_calls(text: str, tools: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]] | None]:
    """Qwen ``<tool_call><function=name><parameter=k>v</parameter></function></tool_call>``, GLM
    ``<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>``, or JSON bodies."""

    if not tools:
        return text, None
    known = {_tool_name(t).lower(): _tool_name(t) for t in tools}
    calls: list[dict[str, Any]] = []
    residue: list[str] = []
    cursor = 0
    for match in _TOOL_CALL_BLOCK_RE.finditer(text):
        residue.append(text[cursor:match.start()])
        cursor = match.end()
        block = match.group(1).strip()
        name, args = None, {}
        try:
            payload = json.loads(block)
            if isinstance(payload, dict):
                fn = payload.get("function") if isinstance(payload.get("function"), dict) else payload
                name = fn.get("name")
                args = fn.get("arguments", fn.get("parameters", {}))
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
        except (json.JSONDecodeError, AttributeError):
            m = _TOOL_FUNCTION_BLOCK_RE.match(block)
            if m:
                name = m.group(1).strip()
                args = {p.group(1).strip(): p.group(2) for p in _TOOL_PARAMETER_BLOCK_RE.finditer(m.group(2))}
            else:
                name, args = _glm_call(block, tools)
        if not name or str(name).lower() not in known:
            residue.append(match.group(0))
            continue
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": known[str(name).lower()],
                                   "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}})
    residue.append(text[cursor:])
    return "".join(residue).strip(), calls or None


# -- patches/0490: OpenAI-shaped request errors, the context limit, token-ID prompts ----------------------------------

class Problem(str):
    """patches/0490: a request error message that carries an OpenAI error ``code`` and ``param`` (``check`` may
    return one instead of a plain string; the handler puts both in the error body)."""

    code: str | None = None
    param: str | None = None
    status: int = 400                       # patches/0600: 503 for a transient capacity refusal (retry shortly)

    def __new__(cls, message: str, code: str | None = None, param: str | None = None,
                status: int = 400) -> "Problem":
        self = super().__new__(cls, message)
        self.code, self.param, self.status = code, param, int(status)
        return self


def error_body(message: str, kind: str = "invalid_request_error") -> dict[str, Any]:
    """patches/0490: ``{"error": {...}}`` as OpenAI sends it: message, type, and a ``Problem``'s code / param."""

    err: dict[str, Any] = {"message": str(message), "type": kind}
    code, param = getattr(message, "code", None), getattr(message, "param", None)
    if code is not None:
        err["code"] = code
    if param is not None:
        err["param"] = param
    return {"error": err}


def context_problem(prompt: int, asked: int | None, limit: int, *, chat: bool = True) -> Problem | None:
    """patches/0490: None when ``prompt`` tokens plus ``asked`` reply tokens (1 without max_tokens) fit ``limit``;
    otherwise a ``context_length_exceeded`` error in the wording OpenAI and vLLM use (clients such as opencode and
    Hermes Agent read the limit and the split from it and compact the conversation), plus how to raise the limit."""

    need = prompt + (int(asked) if asked else 1)
    if need <= limit:
        return None
    where = "messages" if chat else "prompt"
    if asked:
        what = (f"However, you requested {need} tokens ({prompt} in the {where}, {int(asked)} in the completion). "
                f"Please reduce the length of the {where} or completion.")
    else:
        what = f"However, your {where} resulted in {prompt} tokens. Please reduce the length of the {where}."
    return Problem(f"This model's maximum context length is {limit} tokens. {what} (This TensorFold server was "
                   f"started with --context {limit} (CONTEXT); restart both ranks with CONTEXT={need} or more to "
                   "serve it.)", code="context_length_exceeded", param=where)


def token_ids_problem(prompt: Any, vocab: int | None) -> str | None:
    """patches/0490: why a ``/v1/completions`` token-ID ``prompt`` (one flat list of ints, as vLLM takes it) is not
    usable, or None."""

    if not prompt:
        return "prompt must not be empty"
    if all(isinstance(p, list) for p in prompt) or all(isinstance(p, str) for p in prompt):
        return "one prompt a request: send a string or one list of token ids"
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
        return "a token-ID prompt must be a list of integers"
    bad = next((t for t in prompt if t < 0 or (vocab is not None and t >= vocab)), None)
    if bad is not None:
        return f"token id {bad} is outside the vocabulary (0 to {vocab - 1 if vocab else '?'})"
    return None


# -- patches/0600: request hardening (from upstream TensorFold 2bc35c4, MIT) -------------------------------------

_NUMBER_FIELDS = ("temperature", "top_p", "top_k", "seed", "max_tokens", "max_completion_tokens")
_INTEGER_FIELDS = frozenset({"top_k", "seed", "max_tokens", "max_completion_tokens"})


def parse_numbers(body: dict[str, Any]) -> dict[str, Any]:
    """patches/0600: a request's sampling and length fields, read strictly (upstream's ``parse_numbers`` rules): no
    booleans, a finite number (temperature, top_p) or an integral one (top_k, seed, max_tokens; ``20.0`` and ``"20"``
    are fine, ``20.5`` is not). Null or absent: not in the result. Raises ValueError (HTTP 400, before a stream's
    headers). Values are not clamped: the engine sees what it saw before for every valid request."""

    parsed: dict[str, Any] = {}
    for name in _NUMBER_FIELDS:
        value = body.get(name)
        if value is None:
            continue
        integer = name in _INTEGER_FIELDS
        try:
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError
            number = int(value) if integer else float(value)
            if integer and isinstance(value, float) and value != number:
                raise ValueError
            if not integer and not math.isfinite(number):
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            kind = "an integer" if integer else "a finite number"
            raise ValueError(f"{name} must be {kind} or null") from None
        parsed[name] = number
    return parsed


def template_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    """patches/0600: ``chat_template_kwargs`` as a new dict: absent or null is ``{}``; anything but a JSON object
    ([], "", false and 0 included, as upstream) raises ValueError."""

    kwargs = body.get("chat_template_kwargs")
    if kwargs is None:
        return {}
    if not isinstance(kwargs, dict):
        raise ValueError("chat_template_kwargs must be a JSON object or null")
    return dict(kwargs)


def template_refusal(exc: BaseException) -> str | None:
    """patches/0600: the 400 message for a chat template's own refusal (jinja2 ``TemplateError``, e.g. the template's
    ``raise_exception``), or None for any other exception."""

    try:
        from jinja2.exceptions import TemplateError
    except ImportError:                     # pragma: no cover - the server needs jinja2
        return None
    return f"the chat template rejected the request: {exc}" if isinstance(exc, TemplateError) else None


_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^\s/@\"'<>]*@")
_URL_QUERY = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://[^\s?#\"'<>]*)[?#][^\s\"'<>]*")
_DATA_URL = re.compile(r"(?i)\bdata:[^,\s\"'<>]*,[^\s\"'<>]*")


def redact(text: str) -> str:
    """patches/0600: ``text`` for a server log: URL credentials, query strings / fragments (tokens, signatures) and
    ``data:`` payloads replaced by ``<redacted>``."""

    text = _DATA_URL.sub("data:<redacted>", str(text))
    text = _URL_QUERY.sub(r"\1?<redacted>", text)
    return _URL_USERINFO.sub(r"\1<redacted>@", text)


def log_error(exc: BaseException, what: str) -> None:
    """patches/0600: one line and the traceback for a refused (400) or failed (500) request, redacted."""

    lines = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    print(redact(f"[tensorfold] {what}: {type(exc).__name__}: {exc}\n{lines}"), end="", flush=True)


def _takes_cancelled(run: Callable) -> bool:
    """patches/0600: whether an app's ``run`` takes ``cancelled=``."""

    import inspect

    try:
        params = inspect.signature(run).parameters
    except (TypeError, ValueError):
        return False
    return "cancelled" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def disconnect_on() -> bool:
    """patches/0600: GLM53_TF_DISCONNECT (default 1): stop a request whose client has gone (a socket check while it
    waits, prefills and decodes, streamed or not). 0: only a failed streamed write stops one (before 0600)."""

    raw = os.environ.get("GLM53_TF_DISCONNECT", "1").strip() or "1"
    if raw not in ("0", "1"):
        raise ValueError(f"GLM53_TF_DISCONNECT={raw!r}: expected 0 or 1")
    return raw == "1"


# -- chat template -------------------------------------------------------------------------

class ChatTemplate:
    """The model's own Jinja chat template, rendered the way Hugging Face's apply_chat_template does."""

    def __init__(self, model_dir: Path):
        import jinja2
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        cfg = json.loads((model_dir / "tokenizer_config.json").read_text())
        source_path = model_dir / "chat_template.jinja"
        source = source_path.read_text() if source_path.exists() else cfg["chat_template"]

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[jinja2.ext.loopcontrols])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self.template = env.from_string(source)
        self.specials = {k: (v.get("content") if isinstance(v, dict) else v)
                         for k, v in cfg.items() if k in ("bos_token", "eos_token", "pad_token", "unk_token")}

    def render(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None,
               enable_thinking: bool, extra: dict[str, Any] | None = None) -> str:
        for m in messages:                       # tool_call arguments arrive as JSON strings
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        pass
        kwargs = dict(self.specials, messages=messages, tools=tools or None, add_generation_prompt=True,
                      enable_thinking=enable_thinking)
        kwargs.update(extra or {})
        return self.template.render(**kwargs)


# -- HTTP ------------------------------------------------------------------------------------

class App:
    """One engine behind the OpenAI routes. ``sampling``: temperature, top_k and top_p for requests that do not
    set them (the model's generation config and the CLI's flags); ``max_tokens``: the reply length likewise."""

    def __init__(self, engine, model_dir: Path, served: str, *, default_thinking: bool = False,
                 sampling: dict[str, Any] | None = None, max_tokens: int = 4096,
                 context_window: int | None = None, reasoning_effort: str | None = None, thinking_budget: int = 0,
                 aliases: tuple[str, ...] | list[str] = ()):
        from tokenizers import Tokenizer

        if any(str(alias).strip() for alias in aliases):     # 0.6.0's CLI passes --alias to every CUDA app
            raise ValueError("--alias: the Spark engine's server lists and names --name only; leave the flag unset")
        # the CLI's --context is the engine's ``limit``; the default effort is GLM53_TF_DEFAULT_EFFORT (0150)
        if reasoning_effort is not None:
            raise ValueError("--reasoning-effort: the Spark engine's server takes its default effort from "
                             "GLM53_TF_DEFAULT_EFFORT; leave the flag unset")
        if int(thinking_budget or 0) > 0:
            raise ValueError("--thinking-budget: the Spark engine's server has no thinking budget; leave it at 0")
        self.context_window = context_window

        from .health import Health       # patches/0150: /health that can say no, /metrics

        self.health = Health()
        self.engine = self.health.track(engine)     # patches/0150: generate() through the request bookkeeping
        self.served = served
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.template = ChatTemplate(model_dir)
        self.default_thinking = default_thinking
        self.sampling = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, **(sampling or {})}
        self.max_tokens = int(max_tokens)
        self.lock = threading.Lock()
        self.created = int(time.time())             # patches/0490: /v1/models' ``created``
        self.disconnect = disconnect_on()           # patches/0600: GLM53_TF_DISCONNECT, checked at load

    def check(self, body: dict[str, Any]) -> str | None:
        """Why the request cannot run, or None. Checked before a stream's headers are sent."""

        import inspect

        if body.get("draft", True) is False and "draft" not in inspect.signature(self.engine.generate).parameters:
            return "this model's CUDA engine has no serial switch (\"draft\": false)"
        if not isinstance(body.get("messages", []), list):
            return "messages must be a list"
        try:                                        # patches/0160
            parse_stop(body.get("stop"))
        except ValueError as exc:
            return str(exc)
        try:                                        # patches/0600: refused before a stream's headers
            template_kwargs(body)
            parse_numbers(body)
        except ValueError as exc:
            return str(exc)
        if isinstance(body.get("prompt"), list):    # patches/0490: a token-ID prompt (/v1/completions)
            problem = token_ids_problem(body["prompt"], self.vocab_size())
            if problem:
                return Problem(problem, param="prompt")
        n = body.get("n")
        if n is not None and n != 1:
            return f"n must be 1 on this server (got {n!r}): it returns one choice a request"
        if body.get("tf_knobs") is not None:        # patches/0090: per-request engine knobs, validated up front
            parse = getattr(self.engine, "parse_knobs", None)
            if parse is None:
                return "this model's CUDA engine has no per-request knobs (tf_knobs)"
            try:
                parse(body["tf_knobs"])
            except ValueError as exc:
                return str(exc)
        return None

    def prompt_ids(self, text: str) -> list[int]:
        """The rendered prompt's token ids (patches/0210: a family's app may reuse ones it already has)."""

        return self.tok.encode(text, add_special_tokens=False).ids

    def given_ids(self, ids: list[int]) -> list[int]:
        """patches/0490: a request's own token ids (``/v1/completions`` with a token-ID ``prompt``)."""

        return [int(t) for t in ids]

    def vocab_size(self) -> int | None:
        """patches/0490: the tokenizer's vocabulary with added tokens (None when the tokenizer cannot say)."""

        size = getattr(self.tok, "get_vocab_size", None)
        return int(size(with_added_tokens=True)) if size is not None else None

    def context_limit(self) -> int | None:
        """patches/0490: the most prompt + reply tokens a request may use (the engine's ``limit``: ``--context``),
        or None when the engine does not say."""

        limit = getattr(self.engine, "limit", None)
        return int(limit) if isinstance(limit, int) and limit > 0 else None

    @property
    def effective_context_window(self) -> int | None:
        """The prompt-plus-reply limit the CLI reports at start: the engine's ``limit``."""

        return self.context_limit()

    def tokenize(self, body: dict[str, Any]) -> list[int]:
        """patches/0490: ``POST /tokenize`` (vLLM's shape): a string ``prompt`` encoded as the tokenizer does it
        (``add_special_tokens``, default true as in vLLM), or ``messages`` rendered with the chat template as a chat
        request renders them. Raises ValueError for anything else."""

        if isinstance(body.get("messages"), list):
            kwargs = dict(body.get("chat_template_kwargs") or {})
            thinking = bool(kwargs.pop("enable_thinking", self.default_thinking))
            text = self.template.render(body["messages"], tools=body.get("tools") or [], enable_thinking=thinking,
                                        extra=kwargs)
            return list(self.tok.encode(text, add_special_tokens=False).ids)
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("tokenize needs a string prompt or a list of messages")
        return list(self.tok.encode(prompt, add_special_tokens=bool(body.get("add_special_tokens", True))).ids)

    def sampling_for(self, body: dict[str, Any], prompt: list[int]):
        """Keyed sampling (the seed, else one drawn from the prompt), or None for greedy decoding."""

        from tensorfold.engine.exact_sampling import Sampling, seed_for

        fields = parse_numbers(body)                # patches/0600: the values ``check`` accepted (same numbers)
        temp = float(fields.get("temperature", self.sampling["temperature"]))
        if temp <= 0:
            return None
        seed = fields.get("seed")
        top_k = fields.get("top_k", self.sampling["top_k"])
        top_p = fields.get("top_p", self.sampling["top_p"])
        return Sampling(int(seed) if seed is not None else seed_for(prompt), temp, int(top_k), float(top_p))

    def reply_hook(self, body: dict[str, Any], *, content: str, calls: list[dict[str, Any]] | None, reasoning: str,
                   last: int | None, thinking: bool, stopped: bool):
        """patches/0620: (content, calls, reasoning) of a finished chat reply with tools; a family's app may fix them
        (``glm5_next/cuda/toolfix.py``). Here: unchanged."""

        return content, calls, reasoning

    def run(self, body: dict[str, Any], chat: bool, emit: Callable[[dict[str, Any]], bool], *,
            cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
        """One reply. patches/0600 (upstream 24afe5e): ``cancelled()`` is true once the client has gone. A request that
        has not started raises ``RequestCancelled`` without an engine call; a running one stops at its next round (the
        batch engine also polls it while the request waits and prefills) and raises ``RequestCancelled`` once
        ``generate`` returns, so no truncated reply is written. The per-token callback never raises into the engine:
        a failure stops the request and is raised after ``generate`` returns."""

        tools = body.get("tools") or []
        kwargs = dict(body.get("chat_template_kwargs") or {})
        thinking = bool(kwargs.pop("enable_thinking", self.default_thinking))
        if chat:
            try:
                text = self.template.render(body["messages"], tools=tools, enable_thinking=thinking, extra=kwargs)
            except Exception as exc:            # patches/0600: a template refusal is the client's error (a 400)
                message = template_refusal(exc)
                if message is None:
                    raise
                raise ValueError(message) from exc
        else:
            text = body["prompt"]
        if not chat and isinstance(text, list):    # patches/0490: token ids, used as they are
            prompt = self.given_ids(text)
        else:
            prompt = self.prompt_ids(text)         # patches/0210
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or self.max_tokens)
        sampling = self.sampling_for(body, prompt)
        out: list[int] = []
        sent = {"reasoning": 0, "content": 0}
        stopped = {"client": False}
        failed: list[BaseException] = []            # patches/0600: the callback's failure, raised after generate
        # patches/0160: OpenAI ``stop`` strings end the visible answer (not the reasoning, not a tool call's text):
        # the reply is cut before the first one and nothing after it is sent. ``at``: the tokens received when it
        # was seen (the reply's reported length)
        stops = parse_stop(body.get("stop"))
        hit = {"stop": False, "at": 0}
        stream = StreamDecoder(self.tok, tuple(self.engine.eos))

        def visible(finished: bool, raw: str | None = None) -> tuple[str, str]:
            if raw is None:
                raw = stream.final() if finished else stream.text
            if chat and thinking:
                reasoning, answer = split_thinking(raw, finished=finished)
            else:
                reasoning, answer = "", raw
            if tools:
                answer = hide_tool_calls(answer, finished=finished)
            return reasoning, answer

        eos = frozenset(self.engine.eos)

        def stop_at(k: int) -> int:
            """patches/0600 (upstream 88407d1's per-token rule, on our 0160 scope: the visible answer): the reply's
            length at the token that completes the first stop string, among the ``k`` tokens this call brought (a
            drafted round brings several), so ``completion_tokens`` is the same however the tokens arrived."""

            base = len(out) - k
            for j in range(1, k):
                ids = [t for t in out[:base + j] if t not in eos]
                _, answer = visible(False, self.tok.decode(ids, skip_special_tokens=False))
                if find_stop(answer, stops) >= 0:
                    return base + j
            return len(out)

        def on_tokens(new: list[int]) -> bool:
            # patches/0600: True stops the request after this round; once stopped (client gone, a stop string, a
            # failure) every later call returns True at once and nothing more is decoded into text or sent
            if stopped["client"] or failed:
                out.extend(new)
                return True
            try:
                out.extend(new)
                if hit["stop"]:                     # patches/0160: past a stop string: nothing more is sent
                    return True
                stream.add(new)
                reasoning, answer = visible(False)
                if stops:                           # patches/0160
                    cut = find_stop(answer, stops, max(0, sent["content"] - max(map(len, stops)) + 1))
                    if cut >= 0:
                        answer = answer[:cut]
                        hit.update(stop=True, at=stop_at(len(new)))
                    else:
                        answer = answer[: len(answer) - stop_holdback(answer, stops)]
                delta: dict[str, Any] = {}
                if len(reasoning) > sent["reasoning"]:
                    delta.update(reasoning_fields(reasoning[sent["reasoning"]:]))
                    sent["reasoning"] = len(reasoning)
                if len(answer) > sent["content"]:
                    delta["content"] = answer[sent["content"]:]
                    sent["content"] = len(answer)
                if delta and not emit(delta):
                    stopped["client"] = True
                elif cancelled is not None and cancelled():     # patches/0600: every round, text or not
                    stopped["client"] = True
            except Exception as exc:        # noqa: BLE001  patches/0600: raised after generate, never into the engine
                failed.append(exc)
                return True
            # patches/0160: True after a stop string too; the batch engine (GLM53_TF_BATCH) then ends the request
            # in its next round (a cancel both ranks share), a single-request engine decodes on unheard
            return stopped["client"] or hit["stop"]

        if cancelled is not None:
            on_tokens.cancelled = cancelled         # patches/0600: the batch engine polls it while nothing arrives

        draft = body.get("draft", True) is not False
        with self.lock:
            if cancelled is not None and cancelled():       # patches/0600: the client left while this one waited
                raise RequestCancelled("the client left before the request started")
            stats = self.engine.generate(prompt, max_tokens, sampling, on_tokens,
                                         **({} if draft else {"draft": False}))
        if failed:                                  # patches/0600: the callback's failure (a 500 / stream error)
            raise failed[0]
        if stopped["client"]:                       # patches/0600: as upstream, nothing more is written
            raise RequestCancelled("the client left during the reply", result={
                "prompt_tokens": len(prompt), "completion_tokens": len(out), "finish": "cancelled",
                "stats": dict(stats or {}, cancelled=True)})
        reasoning, answer = visible(True)
        final: dict[str, Any] = {}
        if len(reasoning) > sent["reasoning"]:
            final.update(reasoning_fields(reasoning[sent["reasoning"]:]))
        raw_answer = split_thinking(self.tok.decode([t for t in out if t not in self.engine.eos],
                                                    skip_special_tokens=False), finished=True)[1] \
            if chat and thinking else self.tok.decode([t for t in out if t not in self.engine.eos],
                                                      skip_special_tokens=False)
        stopped_at = -1
        if stops:                                   # patches/0160: cut the answer (and the raw text) at a stop
            shown, spans = _visible_spans(raw_answer, finished=True) if tools else (raw_answer, [(0, 0)])
            stopped_at = find_stop(shown, stops)
            if stopped_at >= 0:
                raw_answer = raw_answer[:_raw_index(spans, stopped_at)]
                cut = find_stop(answer, stops)
                answer = answer[:cut] if cut >= 0 else answer
        content, calls = parse_tool_calls(raw_answer, tools) if tools else (answer, None)
        if chat and tools:                          # patches/0620: a family's fixes to the finished reply
            content, calls, reasoning = self.reply_hook(body, content=content, calls=calls, reasoning=reasoning,
                                                        last=out[-1] if out else None, thinking=thinking,
                                                        stopped=stopped_at >= 0)
        tail = content[sent["content"]:] if content.startswith(answer[:sent["content"]]) else ""
        if tail:
            final["content"] = tail
        if calls:
            finish = "tool_calls"
        elif stopped_at >= 0 or (out and out[-1] in self.engine.eos):
            finish = "stop"
        else:
            finish = "length"
        used = hit["at"] if stopped_at >= 0 and hit["stop"] else len(out)
        if body.get("return_token_ids"):            # patches/0600 (upstream e6be5ff): the reply's ids (the counted ones)
            stats = dict(stats or {}, token_ids=[int(t) for t in out[:used]])
        return {"final": final, "calls": calls, "finish": finish, "content": content, "reasoning": reasoning,
                "prompt_tokens": len(prompt), "completion_tokens": used, "stats": stats}


def make_handler(app: App):
    class Handler(Rearming):              # USR1's stack dump armed again after each request
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _json(self, code: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):          # patches/0600: the client has gone
                self.close_connection = True

        def _refuse(self, exc: BaseException) -> None:
            """patches/0600 (upstream 2bc35c4): a request ``check`` / ``tokenize`` could not read is a 400, never a
            dropped connection: a template refusal says so, a ValueError is the client's, anything else is logged
            with its traceback (redacted) and answered with its message."""

            message = template_refusal(exc)
            if message is None:
                if not isinstance(exc, ValueError):
                    log_error(exc, "request refused (400)")
                message = str(exc) or type(exc).__name__
            self._json(400, error_body(message[:2000]))

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                entry: dict[str, Any] = {"id": app.served, "object": "model", "owned_by": "tensorfold"}
                limit = app.context_limit()                 # patches/0490: as vLLM (max_model_len) and others say it
                if limit is not None:
                    entry.update(created=getattr(app, "created", 0), root=app.served, max_model_len=limit, context_length=limit)
                # more ids answered by the same model (an app's ``listed_aliases``; the DeepSeek-V4.1 app: --alias)
                extra = [dict(entry, id=a) for a in getattr(app, "listed_aliases", ()) if a != app.served]
                self._json(200, {"object": "list", "data": [entry] + extra})
            elif self.path.rstrip("/") in ("/health", "/v1/health"):
                self._json(*app.health.status(app))         # patches/0150; 0600: upstream's live totals too
            elif self.path.rstrip("/") == "/metrics":       # patches/0150: Prometheus text
                data = app.health.metrics(app.served).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.rstrip("/")
            chat = path.endswith("/chat/completions")
            tokenize = path in ("/tokenize", "/v1/tokenize")        # patches/0490
            if not chat and not tokenize and not path.endswith("/completions"):
                return self._json(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError):   # patches/0600: non-UTF-8, bad length
                return self._json(400, error_body("the request body is not JSON"))
            if not isinstance(body, dict):
                return self._json(400, error_body("the request body must be a JSON object"))
            if tokenize:                        # patches/0490: host only (no engine, no lock, nothing to rank 1)
                try:
                    ids = app.tokenize(body)
                except Exception as exc:                # patches/0600: template refusals and the rest too
                    return self._refuse(exc)
                return self._json(200, {"count": len(ids), "max_model_len": app.context_limit(), "tokens": ids,
                                        "token_strs": None})
            try:
                problem = app.check(body)
            except Exception as exc:                    # patches/0600: a 400, not a dropped connection
                return self._refuse(exc)
            if problem:                                 # patches/0490: with a Problem's code / param
                status = getattr(problem, "status", 400)        # patches/0600: 503 = retry shortly
                return self._json(status, error_body(problem, "invalid_request_error" if status == 400
                                                      else "server_error"))
            refused = app.health.reject()           # patches/0150: GLM53_TF_HEALTH=strict after a fatal error
            if refused:
                return self._json(503, {"error": {"message": refused, "type": "server_error"}})
            rid = f"chatcmpl-{uuid.uuid4().hex[:24]}" if chat else f"cmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            stream = bool(body.get("stream"))
            kind = "chat.completion.chunk" if chat else "text_completion"
            # patches/0600 (upstream 24afe5e): the client's socket, checked while the request waits, prefills and
            # decodes (GLM53_TF_DISCONNECT=0: off)
            gone = socket_cancellation(self.connection) if getattr(app, "disconnect", True) else None
            cancelled = (lambda: gone.cancelled) if gone is not None else None     # noqa: E731
            if not _takes_cancelled(app.run):                   # an app whose ``run`` predates 0600
                cancelled = None
            extra = {} if cancelled is None else {"cancelled": cancelled}

            def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
                if chat:
                    return {"id": rid, "object": kind, "created": created, "model": app.served,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return {"id": rid, "object": kind, "created": created, "model": app.served,
                        "choices": [{"index": 0, "text": delta.get("content", ""), "finish_reason": finish}]}

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(delta: dict[str, Any]) -> bool:
                    try:
                        self.wfile.write(f"data: {json.dumps(chunk(delta))}\n\n".encode())
                        self.wfile.flush()
                        return True
                    except OSError:             # patches/0600: reset, pipe, timed out, unreachable: the client has gone
                        return False

                if chat:
                    emit({"role": "assistant"})
                try:
                    result = app.run(body, chat, emit, **extra)
                except RequestCancelled:        # patches/0600: the client has gone; nothing more is written
                    self.close_connection = True
                    return
                except Exception as exc:        # patches/0150: an error event, not a dropped connection
                    if not isinstance(exc, ValueError):
                        log_error(exc, "request failed (stream error event)")      # patches/0600
                    try:
                        # patches/0490: a request the engine refused (ValueError) is the client's error, as in the
                        # non-streamed response
                        err = error_body(str(exc)[:500]) if isinstance(exc, ValueError) else \
                            {"error": {"message": f"{type(exc).__name__}: {exc}"[:500], "type": "server_error"}}
                        self.wfile.write(f"data: {json.dumps(err)}\n\ndata: [DONE]\n\n".encode())
                        self.wfile.flush()
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                if result["final"]:
                    emit(result["final"])
                if result["calls"]:
                    for i, call in enumerate(result["calls"]):
                        emit({"tool_calls": [{"index": i, "id": call["id"], "type": "function",
                                              "function": {"name": call["function"]["name"],
                                                           "arguments": call["function"]["arguments"]}}]})
                end = chunk({}, result["finish"])
                usage = {"prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                         "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                         "prompt_tokens_details": _cached(result)}          # patches/0110
                if (body.get("stream_options") or {}).get("include_usage"):
                    end["usage"] = usage
                end["tensorfold"] = result["stats"]      # patches/0090: the engine's stats (effective tf_knobs)
                try:
                    self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
                    self.wfile.flush()
                except OSError:
                    pass
                self.close_connection = True
                return
            try:
                result = app.run(body, chat, lambda delta: True, **extra)
            except RequestCancelled:            # patches/0600: the client has gone; no reply
                self.close_connection = True
                return
            except ValueError as exc:           # patches/0150: a request the engine refused
                return self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:            # patches/0150: a JSON 500, not a dropped connection
                log_error(exc, "request failed (500)")                  # patches/0600
                return self._json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"[:500],
                                                  "type": "server_error"}})
            usage = {"prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                     "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                     "prompt_tokens_details": _cached(result)}              # patches/0110
            if chat:
                message: dict[str, Any] = {"role": "assistant", "content": result["content"] or None}
                if result["reasoning"]:
                    message.update(reasoning_fields(result["reasoning"]))      # patches/0160
                if result["calls"]:
                    message["tool_calls"] = result["calls"]
                payload = {"id": rid, "object": "chat.completion", "created": created, "model": app.served,
                           "choices": [{"index": 0, "message": message, "finish_reason": result["finish"]}],
                           "usage": usage, "tensorfold": result["stats"]}
            else:
                payload = {"id": rid, "object": "text_completion", "created": created, "model": app.served,
                           "choices": [{"index": 0, "text": result["content"], "finish_reason": result["finish"]}],
                           "usage": usage, "tensorfold": result["stats"]}
            self._json(200, payload)

    return Handler


def _cached(result: dict[str, Any]) -> dict[str, int]:
    """patches/0110: OpenAI's ``usage.prompt_tokens_details``: the prompt tokens the engine resumed from a kept
    state instead of prefilling (its stats' ``cached``)."""

    return {"cached_tokens": int((result.get("stats") or {}).get("cached", 0) or 0)}


def serve(app: App, host: str, port: int) -> None:
    """Serve until interrupted (SIGTERM included)."""

    import signal
    from http.server import ThreadingHTTPServer

    def _terminate(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
