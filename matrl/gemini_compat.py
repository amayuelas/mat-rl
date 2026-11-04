"""Gemini 3 thought-signature compatibility for OpenAI-style clients.

Gemini 3 models require every assistant function-call sent back in the
conversation history to carry a ``thought_signature``; Google's
OpenAI-compatible endpoint returns it in
``tool_calls[].extra_content.google.thought_signature`` but the verifiers
tool loop rebuilds messages from parsed tool calls and drops it, so every
multi-turn tool episode 400s on turn 2 ("Function call is missing a
thought_signature in functionCall parts").

Google's escape hatch for frameworks that cannot round-trip signatures is the
dummy value below (empirically validated 2026-07-10: the same 2-turn request
returns 200 with it and 400 without). A real signature is preserved when
present — the dummy is only a fallback, at the cost of the model's carried
reasoning context.

``install()`` runs automatically on ``import matrl``; it is a no-op for
pre-Gemini-3 models and for repeat calls.
"""

from __future__ import annotations

import functools
import re
from typing import Any

DUMMY_SIGNATURE = "context_engineering_is_the_way_to_go"

_installed = False

# Gemini 3 and later (gemini-3*, gemini-4-argon, ...) require signatures.
_NEEDS_SIGNATURE = re.compile(r"gemini-([3-9]|[1-9]\d)")


def _with_signature(message: Any) -> Any:
    """Return an assistant message whose tool calls all carry a signature."""
    if not isinstance(message, dict):
        # Typed SDK message object — convert so we can annotate.
        dump = getattr(message, "model_dump", None)
        if dump is None:
            return message
        message = dump(exclude_none=True)
    if message.get("role") != "assistant":
        return message
    tool_calls = message.get("tool_calls")
    if not tool_calls:
        return message
    new_calls = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            # Typed SDK tool-call object nested inside a dict message.
            dump = getattr(tc, "model_dump", None)
            if dump is None:
                new_calls.append(tc)
                continue
            tc = dump(exclude_none=True)
        extra = tc.setdefault("extra_content", {})
        if isinstance(extra, dict):
            google = extra.setdefault("google", {})
            if isinstance(google, dict):
                google.setdefault("thought_signature", DUMMY_SIGNATURE)
        new_calls.append(tc)
    message = {**message, "tool_calls": new_calls}
    return message


def _patch_body(path: Any, body: Any) -> Any:
    if not (isinstance(path, str) and path.endswith("/chat/completions")):
        return body
    if not isinstance(body, dict):
        return body
    model = body.get("model")
    messages = body.get("messages")
    if (
        isinstance(model, str)
        and _NEEDS_SIGNATURE.match(model)
        and isinstance(messages, (list, tuple))
    ):
        body = {**body, "messages": [_with_signature(m) for m in messages]}
    return body


def _wrap_post(orig):
    @functools.wraps(orig)
    def post(self, path, *args, **kwargs):
        kwargs["body"] = _patch_body(path, kwargs.get("body"))
        return orig(self, path, *args, **kwargs)

    post._matrl_gemini_compat = True  # type: ignore[attr-defined]
    return post


def install() -> None:
    """Patch the openai base-client ``post`` (sync + async) once.

    This is the layer everything funnels through: ``chat.completions.create``
    AND verifiers' raw ``client.post("/chat/completions", body=...)`` path
    (verifiers does not use ``.create``).
    """
    global _installed
    if _installed:
        return
    try:
        from openai import _base_client
    except ImportError:  # openai not installed; nothing to patch
        return
    for cls_name in ("SyncAPIClient", "AsyncAPIClient"):
        cls = getattr(_base_client, cls_name, None)
        if cls is None or getattr(cls.post, "_matrl_gemini_compat", False):
            continue
        cls.post = _wrap_post(cls.post)
    _installed = True
