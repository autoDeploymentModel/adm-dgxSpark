"""The OpenAI routes for GLM-5.3-Flash (``CUDA_APP``): ``server.App`` (the Spark server) plus two request fields.

- A request picks its draft policy with ``"model": "<served name>@<spec>"`` or ``"tf_policy": "<spec>"`` (specs in
  ``engine.py``); without one the engine's default applies.
- ``"ignore_eos": true`` decodes ``max_tokens`` tokens past an end-of-sequence token (the benchmarks use it).
- ``"tf_knobs": {...}`` (patches/0090, ``knobs.py``) overrides engine knobs (prefill chunk rows, lookup, expert
  kernel, ...) for this request only; the response's ``tensorfold.tf_knobs`` echoes the values it ran with.
- ``"priority": "background"`` (patches/0120, with GLM53_TF_BATCH): the request yields to every other one.

A request whose prompt plus ``max_tokens`` needs more context than the engine was started for gets an HTTP 400
before anything streams, naming the ``--context`` to restart both ranks with. Without ``max_tokens`` the reply
stops where the context ends.

patches/0150: GLM53_TF_EFFORT_FIELD=1 honours OpenAI's top-level ``reasoning_effort`` (``none`` / ``minimal``: thinking
off; ``low``: the template's Low effort; ``medium`` / ``high``: High; ``max`` / ``xhigh``: the template default, Max) by
filling ``chat_template_kwargs`` where the request left them unset, and GLM53_TF_DEFAULT_EFFORT (``low`` | ``high`` |
``max``) is the effort of a thinking request that names none. For structured output (long tables, JSON with many
numbers), thinking on at ``low`` effort is the reliable setting: the MiaAI-Lab kit measured 0/6 garbled and 791/792
numbers right against 5-6/6 garbled with thinking off (their PR #279).

With thinking off, a chat renders the way GLM-5.3's thinking-off template does: the checkpoint's template always
opens a think block, so it gets an empty ``<think></think>`` and no reasoning-effort line.

patches/0210: a request's prompt is encoded once (``check`` hands its ids to ``run``), and with GLM53_TF_TOKCACHE (on
unless ``0``; ``verify`` checks every reuse against a full encode) only the text after the longest special-token
prefix a recent prompt shares is encoded (``prompt_tokens.py``). Only rank 0 tokenizes; rank 1 receives the ids.

patches/0300: GLM53_TF_REQUEST_LOG=<file> appends one JSON line per request (sizes, cache source, timings, finish,
hashes of token ids; never text) on this, the serving rank (``reqlog.py``).

patches/0500: GLM53_TF_VISION=1 takes images in chat messages (``image_url`` parts: ``data:`` URLs and, unless
GLM53_TF_VISION_FETCH=0, http(s) URLs; ``vision_prep.py``): each renders as ``<|begin_of_image|><|image|>
<|end_of_image|>`` (``VisionTemplate``), the image's rows replace its ``<|image|>`` as virtual ids (so every
token-keyed cache tells images apart), and the engine gets the preprocessed images through ``request.vision``. An
image problem (fetch, size, decode, count) is an HTTP 400 before anything streams. ``usage.prompt_tokens`` counts the
image rows, as vLLM does; ``/tokenize`` returns them as ``<|image|>`` ids.

patches/0610: GLM53_TF_GRAMMAR=1 enforces ``response_format`` (json_object / json_schema), vLLM's ``guided_*`` /
``structured_outputs`` and strict / required tool calls (``grammar.py``); off, those fields are ignored as before.

patches/0620: GLM53_TF_TOOL_FIXES (a comma list, ``all``; off by default) fixes tool-calling chains: history rendering
(``content: null``, ``reasoning`` as ``reasoning_content``, empty arguments), the reasoning of earlier tool-call steps
kept for clients that drop it, ``tool_choice`` none / named and ``parallel_tool_calls: false``, schema-typed
arguments, calls left inside an unclosed think block, and (``grammar``) schema-held calls for every tools request
(``toolfix.py``, docs/TOOL-CALLING.md).

patches/0490: a request past the context gets HTTP 400 with OpenAI's ``context_length_exceeded`` code and wording
("This model's maximum context length is N tokens. However, you requested ..."), which agent clients recognise and
answer by compacting; ``/v1/models`` reports the limit as ``max_model_len`` / ``context_length``; the load prints one
``[tensorfold] context:`` line (the limit, the KV cache, the slots, the pool). ``/v1/completions`` also takes one list
of token ids as ``prompt`` (``/tokenize`` makes them), as vLLM does.

patches/0600 (upstream TensorFold ports, docs/UPSTREAM-050-AUDIT.md): a request whose client has gone is stopped
while it waits, prefills or decodes, streamed or not (GLM53_TF_DISCONNECT, ``batch.Batcher._collect``), and logged
``cancelled``; malformed requests are 400s before a stream's headers (sampling fields, ``chat_template_kwargs``, a
template refusal, any other ``check`` failure) and too many image preparations at once a 503; image URLs are HTTPS
on 443 to public addresses only (``image_fetch.py``).
"""

from __future__ import annotations

import os
from typing import Any, Callable

from .server import App, context_problem
from tensorfold.server.cancellation import RequestCancelled                 # patches/0600

from .prompt_tokens import Memo, PromptTokens
from . import reqlog as reqlog_mod
from . import vision_prep

# patches/0150: OpenAI ``reasoning_effort`` -> (enable_thinking, the template's reasoning_effort or None: its default)
EFFORTS: dict[str, tuple[bool, str | None]] = {
    "none": (False, None), "minimal": (False, None), "low": (True, "low"), "medium": (True, "high"),
    "high": (True, "high"), "xhigh": (True, None), "max": (True, None)}


def effort_env() -> tuple[bool, str | None]:
    """(GLM53_TF_EFFORT_FIELD on, GLM53_TF_DEFAULT_EFFORT or None), validated."""

    field = os.environ.get("GLM53_TF_EFFORT_FIELD", "0").strip() or "0"
    if field not in ("0", "1"):
        raise ValueError(f"GLM53_TF_EFFORT_FIELD={field!r}: expected 0 or 1")
    default = os.environ.get("GLM53_TF_DEFAULT_EFFORT", "").strip().lower() or None
    if default not in (None, "low", "high", "max"):
        raise ValueError(f"GLM53_TF_DEFAULT_EFFORT={default!r}: expected low, high or max")
    return field == "1", (None if default == "max" else default)


def apply_effort(body: dict[str, Any], *, field: bool, default: str | None, default_thinking: bool) -> str | None:
    """Fill ``body["chat_template_kwargs"]`` from ``reasoning_effort`` (with ``field``) and ``default``; keys the
    request set itself win. Idempotent (``check`` and ``run`` both call it). Returns an error message, or None."""

    kwargs = body.get("chat_template_kwargs")
    if kwargs is not None and not isinstance(kwargs, dict):
        return None                                     # left for the template to reject as before
    kwargs = dict(kwargs or {})
    asked = body.get("reasoning_effort") if field else None
    if asked is not None:
        key = str(asked).strip().lower()
        if key not in EFFORTS:
            return f"reasoning_effort must be one of {', '.join(EFFORTS)} (got {asked!r})"
        thinking, effort = EFFORTS[key]
        kwargs.setdefault("enable_thinking", thinking)
        if thinking and effort is not None:
            kwargs.setdefault("reasoning_effort", effort)
    elif default is not None and bool(kwargs.get("enable_thinking", default_thinking)):
        kwargs.setdefault("reasoning_effort", default)
    if kwargs or "chat_template_kwargs" in body:
        body["chat_template_kwargs"] = kwargs
    return None


class ThinkingOffTemplate:
    """The checkpoint's chat template, rendered as GLM-5.3's thinking-off template renders it when thinking is off."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def render(self, messages, *, tools, enable_thinking, extra=None) -> str:
        text = self.inner.render(messages, tools=tools, enable_thinking=enable_thinking, extra=extra)
        if not enable_thinking:
            text = text.replace("<|system|>Reasoning Effort: Max", "", 1)
            if text.endswith("<|assistant|><think>"):
                text += "</think>"
        return text


class VisionTemplate:
    """patches/0500: the chat template with image parts rendered as the vision template renders them
    (``<|begin_of_image|><|image|><|end_of_image|>``); the images it kept, in prompt order, are left for the calling
    thread (``local.rendered``: (text, refs))."""

    def __init__(self, inner, host: "vision_prep.Host", local) -> None:
        self.inner = inner
        self.host = host
        self.local = local

    def render(self, messages, *, tools, enable_thinking, extra=None) -> str:
        if not vision_prep.count_images(messages):
            self.local.rendered = None
            return self.inner.render(messages, tools=tools, enable_thinking=enable_thinking, extra=extra)
        text, refs = self.host.render(self.inner, messages, tools=tools, enable_thinking=enable_thinking,
                                      extra=extra)
        self.local.rendered = (text, refs)
        return text


def context_summary(engine) -> str:
    """patches/0490: one line with what decides how long a request can be: the context limit (CONTEXT, the limit
    ``/v1/models`` reports as ``max_model_len``), the KV cache format, the batch slots and the shared KV pool."""

    limit = getattr(engine, "limit", None)
    latent = os.environ.get("GLM53_TF_LATENT_KV", "0").strip() == "1"
    kv = (f"latent {os.environ.get('GLM53_TF_KV_DTYPE', 'bf16').strip() or 'bf16'}" if latent
          else "per-head K/V (GLM53_TF_LATENT_KV=0, ~390 KB a token a rank)")
    batch = getattr(engine, "batch", None)
    slots = int(getattr(batch, "n", 1) or 1) if batch is not None else 1
    pool = getattr(batch, "kvp", None) if batch is not None else None
    line = (f"context: {limit} tokens a request (max_model_len; set by CONTEXT / --context); KV cache: {kv}; "
            f"{slots} request slot(s)")
    if pool is not None:
        line += f"; KV pool: {pool.npages * pool.page} tokens shared by the slots"
    if isinstance(limit, int) and limit <= 65536:
        line += (f". Requests past {limit} tokens (prompt + max_tokens) get HTTP 400 context_length_exceeded; for "
                 "long context start with a long-context config (config/prod.env.example: CONTEXT=1048576)")
    return line


class GlmApp(App):
    vision = None                                   # patches/0500: ``vision_prep.Host`` with GLM53_TF_VISION=1

    @property
    def _vis(self):
        """patches/0500: this request thread's image state (``ready``: check's work for run; ``rendered``)."""

        local = self.__dict__.get("_vis_local")
        if local is None:
            import threading as _threading

            local = self.__dict__.setdefault("_vis_local", _threading.local())
        return local

    def __init__(self, engine, model_dir, served: str, **kwargs: Any) -> None:
        super().__init__(engine, model_dir, served, **kwargs)
        self.template = ThinkingOffTemplate(self.template)
        self.vision = vision_prep.Host(model_dir) if vision_prep.enabled() else None      # patches/0500
        if self.vision is not None:
            self.template = VisionTemplate(self.template, self.vision, self._vis)
            s = self.vision.s
            print(f"[tensorfold] vision (patches/0500): image_url parts on; {s.min_tokens}-{s.budget(None)} tokens an "
                  f"image, at most {s.max_images} a request; URL fetch {'on' if s.fetch else 'off'}", flush=True)
        self.effort_field, self.default_effort = effort_env()       # patches/0150
        from .toolfix import ToolFixes      # patches/0620: GLM53_TF_TOOL_FIXES (off: every request as before)

        self.toolfix = ToolFixes(self.tok.token_to_id("<|observation|>"))
        if self.toolfix:
            print(f"[tensorfold] tool calling (patches/0620): {self.toolfix.describe()}", flush=True)
        self.prompt_tokens = PromptTokens(self.tok, model_dir / "tokenizer.json")   # patches/0210
        self.prompt_memo = Memo()
        # patches/0300: the request log (GLM53_TF_REQUEST_LOG; None: off); the App serves on rank 0 only
        import threading

        self.reqlog = reqlog_mod.RequestLog.from_env(self.tok)
        self._rl = threading.local()
        if self.reqlog is not None:
            print(f"[tensorfold] request log (patches/0300): one JSON line a request to {self.reqlog.path}",
                  flush=True)
        print(f"[tensorfold] {context_summary(engine)}", flush=True)          # patches/0490
        if getattr(engine, "batch", None) is not None:
            # GLM53_TF_BATCH (patches/0030): the engine queues concurrent requests itself, so ``App.run`` must not
            # serialize them
            import contextlib

            self.lock = contextlib.nullcontext()

    def check(self, body: dict[str, Any]) -> str | None:
        """``App.check``, then the context: the prompt as ``run`` renders it plus ``max_tokens`` must fit the
        engine's limit (2,051 tokens unless the server was started with a larger ``--context``)."""

        problem = apply_effort(body, field=self.effort_field, default=self.default_effort,
                               default_thinking=self.default_thinking) or self._toolfix(body) \
            or super().check(body)   # patches/0150, 0620
        if not problem and getattr(self.engine, "grammar_on", False):
            from . import grammar as grammar_mod    # patches/0610: a malformed / non-compiling grammar is a 400

            problem = grammar_mod.check(self.engine, body)
        limit = getattr(self.engine, "limit", None)
        self._vis.ready = None
        if problem:
            return problem
        chat = "messages" in body
        if self.vision is not None and chat and vision_prep.count_images(body.get("messages")):
            try:                                    # patches/0500: fetch, decode and preprocess now: errors are 400s
                text, req = self._vision_request(body)
            except (vision_prep.VisionError, ValueError) as exc:
                from .server import Problem

                # patches/0600: too many image preparations at once is a 503 (retry shortly), as upstream
                status = 503 if isinstance(exc, vision_prep.VisionBusy) else 400
                return Problem(str(exc), param="messages", status=status)
            ids = self._vis.ready[3]
            self.prompt_memo.put(text, ids)             # patches/0210: ``run`` reuses them
            if limit is None:
                return None
            asked = body.get("max_tokens") or body.get("max_completion_tokens")
            return context_problem(len(ids) + req.extra, int(asked) if asked else None, limit, chat=True)
        if limit is None:
            return problem
        kwargs = dict(body.get("chat_template_kwargs") or {})
        thinking = bool(kwargs.pop("enable_thinking", self.default_thinking))
        if chat:
            text = self.template.render(body["messages"], tools=body.get("tools") or [], enable_thinking=thinking,
                                        extra=kwargs)
        elif isinstance(body.get("prompt"), list):              # patches/0490: token ids (checked by App.check)
            text = None
        else:
            text = body.get("prompt") or ""
        if text is None:
            prompt = len(body["prompt"])
        else:
            ids = self.prompt_tokens.encode(text)                   # patches/0210: ``run`` reuses these
            self.prompt_memo.put(text, ids)
            prompt = len(ids)
        asked = body.get("max_tokens") or body.get("max_completion_tokens")
        # patches/0490: OpenAI's context_length_exceeded (code, wording) instead of a message only people could read
        return context_problem(prompt, int(asked) if asked else None, limit, chat=chat)

    def _toolfix(self, body: dict[str, Any]) -> str | None:
        """patches/0620: the request's messages / tools fixed in place (idempotent), or why it cannot run."""

        fixes = getattr(self, "toolfix", None)
        return fixes.prepare(body) if fixes else None

    def reply_hook(self, body: dict[str, Any], *, content: str, calls, reasoning: str, last, thinking: bool,
                   stopped: bool):
        """patches/0620: a finished reply with tools, fixed (``toolfix.ToolFixes.reply``)."""

        fixes = getattr(self, "toolfix", None)
        if not fixes:
            return content, calls, reasoning
        return fixes.reply(body, content=content, calls=calls, reasoning=reasoning, last=last, thinking=thinking,
                           stopped=stopped)

    def _vision_request(self, body: dict[str, Any]) -> tuple[str, "vision_prep.Request"]:
        """patches/0500: (the rendered text, its images preprocessed) for a chat request with images, made once a
        request thread (``check`` makes it, ``run`` reuses it)."""

        ready = getattr(self._vis, "ready", None)
        if ready is not None and ready[0] is body:
            return ready[1], ready[2]
        kwargs = dict(body.get("chat_template_kwargs") or {})
        thinking = bool(kwargs.pop("enable_thinking", self.default_thinking))
        text = self.template.render(body["messages"], tools=body.get("tools") or [], enable_thinking=thinking,
                                    extra=kwargs)
        rendered = getattr(self._vis, "rendered", None)
        refs = rendered[1] if rendered is not None and rendered[0] == text else []
        req = self.vision.request(refs)
        ids = self.prompt_tokens.encode(text)
        vision_prep.expand(ids, req.images, self.vision.s)          # the placeholders check out (raises otherwise)
        self._vis.ready = (body, text, req, ids)
        return text, req

    def _with_images(self, text: str, ids: list[int]) -> list[int]:
        """patches/0500: a rendered prompt's ids with its images' rows (virtual ids); the engine gets the images."""

        req = None
        rendered = getattr(self._vis, "rendered", None) if self.vision is not None else None
        if rendered is not None and rendered[0] == text:
            ready = getattr(self._vis, "ready", None)
            req = ready[2] if ready is not None and ready[1] == text else self.vision.request(rendered[1])
            ids = vision_prep.expand(ids, req.images, self.vision.s)
        self._set_vision(req)
        return ids

    def _set_vision(self, req) -> None:
        """patches/0500: the images the engine encodes for this thread's request (None: none)."""

        local = getattr(self.engine, "request", None)
        if local is not None:
            local.vision = req

    def prompt_ids(self, text: str) -> list[int]:
        """patches/0210: the ids ``check`` encoded for this text on this request thread, else from the cache."""

        ids = self.prompt_memo.take(text)
        ids = ids if ids is not None else self.prompt_tokens.encode(text)
        ids = self._with_images(text, list(ids))                    # patches/0500
        if self.reqlog is not None:                     # patches/0300: the request's prompt, before it runs
            self._rl.ticket = self.reqlog.begin(ids)
        return ids

    def given_ids(self, ids: list[int]) -> list[int]:
        """patches/0490: a token-ID prompt, logged as ``prompt_ids`` logs a rendered one (0300)."""

        ids = super().given_ids(ids)
        self._set_vision(None)                                      # patches/0500: token prompts carry no images
        if self.reqlog is not None:
            self._rl.ticket = self.reqlog.begin(ids)
        return ids

    def tokenize(self, body: dict[str, Any]) -> list[int]:
        """patches/0490: ``App.tokenize`` with the request's reasoning effort applied first (0150), so ``messages``
        render as a chat request with the same body renders them."""

        apply_effort(body, field=self.effort_field, default=self.default_effort, default_thinking=self.default_thinking)
        problem = self._toolfix(body)                               # patches/0620
        if problem:
            raise ValueError(problem)
        self._vis.rendered = None
        ids = super().tokenize(body)
        rendered = getattr(self._vis, "rendered", None)
        if self.vision is not None and rendered is not None and isinstance(body.get("messages"), list):
            req = self.vision.request(rendered[1])                  # patches/0500: each image as its rows
            ids = vision_prep.expand(ids, req.images, self.vision.s, virtual=False)
        return ids

    def run(self, body: dict[str, Any], chat: bool, emit: Callable[[dict[str, Any]], bool], *,
            cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
        from . import cpupin

        cpupin.http_thread()                    # patches/0370 (GLM53_TF_CPU_PIN): a name for ps, ``nice`` when set
        apply_effort(body, field=self.effort_field, default=self.default_effort,
                     default_thinking=self.default_thinking)           # patches/0150 (validated by ``check``)
        self._toolfix(body)                                         # patches/0620 (validated by ``check``)
        self._set_vision(None)                                      # patches/0500: set by ``prompt_ids``
        self._vis.rendered = None
        if self.vision is not None and chat and vision_prep.count_images(body.get("messages")):
            self._vision_request(body)                              # made by ``check`` on this thread already
        model = str(body.get("model") or "")
        self.engine.request.policy = body.get("tf_policy") or (model.split("@", 1)[1] if "@" in model else None)
        self.engine.request.stop_eos = not bool(body.get("ignore_eos", False))
        self.engine.request.knobs = body.get("tf_knobs")     # patches/0090: validated by ``check``
        if getattr(self.engine, "grammar_on", False):
            from . import grammar as grammar_mod    # patches/0610: the request's compiled grammar (None: plain)

            self.engine.request.grammar = grammar_mod.for_request(self.engine, body)
        # patches/0120: with GLM53_TF_BATCH, a background request (``"priority": "background"``, or a client's
        # session-title request) is admitted after every waiting request and steps aside for one when every slot is
        # busy; it then runs again from the start and its caller receives the same tokens
        from .batchplan import is_title_request

        self.engine.request.background = body.get("priority") == "background" or (
            chat and is_title_request(body.get("messages"), body.get("tools")))
        extra = {} if cancelled is None else {"cancelled": cancelled}      # patches/0600
        log = self.reqlog
        if log is None:
            return super().run(body, chat, emit, **extra)
        # patches/0300: one line for this request once it ends (host only, on this HTTP thread)
        self._rl.ticket = None

        def logged_emit(delta: dict[str, Any]) -> bool:
            log.first(getattr(self._rl, "ticket", None))
            return emit(delta)

        result, error = None, None
        try:
            result = super().run(body, chat, logged_emit, **extra)
            return result
        except RequestCancelled as exc:     # patches/0600: logged as ``cancelled`` with what it did, not an error
            result = exc.result
            raise
        except BaseException as exc:
            error = exc
            raise
        finally:
            kwargs = body.get("chat_template_kwargs") or {}
            thinking = bool(kwargs.get("enable_thinking", self.default_thinking)) if chat else None
            eff = body.get("max_tokens") or body.get("max_completion_tokens") or self.max_tokens
            log.end(getattr(self._rl, "ticket", None), body=body, chat=chat, result=result, error=error,
                    thinking=thinking, max_tokens_eff=int(eff) if eff else None)
            self._rl.ticket = None
