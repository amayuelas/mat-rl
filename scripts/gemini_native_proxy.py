#!/usr/bin/env python3
"""OpenAI-compat -> Gemini NATIVE generateContent proxy, for thought summaries.

Why this exists (2026-08-30): Gemini's OpenAI-compat endpoint cannot return
its reasoning — every r8 rollout has reasoning_content null, which is how the
r8 corpus ended up training empty <think> blocks on 62% of assistant turns.
The NATIVE endpoint returns thought SUMMARIES via
generationConfig.thinkingConfig.includeThoughts (parts flagged "thought"),
and we are billed for the thinking tokens either way.

This proxy lets the existing vf-eval collection stack speak to the native
endpoint unchanged:

    .venv/bin/python scripts/gemini_native_proxy.py --port 8399 &
    MODEL=gemini-3.1-pro-preview BASE_URL=http://127.0.0.1:8399/v1 \
      KEY_VAR=GEMINI_API_KEY OUT=... bash scripts/collect_mt_sft.sh

It translates:
  messages(system/user/assistant/tool) -> systemInstruction + contents
  tools (OpenAI)                       -> functionDeclarations
  max_completion_tokens/temperature    -> generationConfig (+ includeThoughts)
  parts: thought -> reasoning_content; text -> content;
         functionCall -> tool_calls;  finishReason/usage mapped.

THOUGHT SIGNATURES: native multi-turn function calling wants each turn's
thoughtSignature replayed with the functionCall part it arrived on. The
verifiers message schema drops unknown fields, so signatures cannot ride the
message history — the proxy caches signature per generated tool_call id and
re-attaches it when that id comes back in history. Cache is in-memory: run
ONE proxy per collection and keep it up for the whole run.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NATIVE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

# tool_call id -> {"name": ..., "signature": ...}; also maps id->name for
# tool-role messages (OpenAI tool messages carry only the id, native wants
# the function NAME on the functionResponse part).
_CALL_CACHE: dict[str, dict] = {}
_CACHE_LOCK = threading.Lock()

# --thinking-level (None = leave the model default; keeps 3.1 Pro collections
# byte-identical). Gemini 4 Argon does NOT think by default, and
# includeThoughts alone returns no thoughts for it (verified 2026-11-03).
_THINKING_LEVEL: str | None = None
# --empty-resamples: re-request a turn that returns neither text nor tool calls.
_EMPTY_RESAMPLES = 0

_SCHEMA_DROP = {"$schema", "additionalProperties", "strict", "title"}


def _clean_schema(node):
    if isinstance(node, dict):
        return {k: _clean_schema(v) for k, v in node.items() if k not in _SCHEMA_DROP}
    if isinstance(node, list):
        return [_clean_schema(v) for v in node]
    return node


def _to_native(body: dict) -> tuple[dict, str]:
    contents = []
    system_parts = []
    for m in body.get("messages", []):
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):  # multimodal parts -> text only
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict)
            )
        if role == "system":
            if content:
                system_parts.append({"text": str(content)})
        elif role == "user":
            contents.append({"role": "user", "parts": [{"text": str(content or "")}]})
        elif role == "assistant":
            parts = []
            if content:
                parts.append({"text": str(content)})
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                args = f.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"_raw": args}
                part = {"functionCall": {"name": f.get("name"), "args": args or {}}}
                with _CACHE_LOCK:
                    cached = _CALL_CACHE.get(tc.get("id") or "")
                if cached and cached.get("signature"):
                    part["thoughtSignature"] = cached["signature"]
                parts.append(part)
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            with _CACHE_LOCK:
                cached = _CALL_CACHE.get(m.get("tool_call_id") or "")
            name = (cached or {}).get("name") or "tool"
            raw = str(content or "")
            try:
                resp = json.loads(raw)
                if not isinstance(resp, dict):
                    resp = {"result": resp}
            except Exception:
                resp = {"result": raw}
            contents.append(
                {
                    "role": "user",
                    "parts": [{"functionResponse": {"name": name, "response": resp}}],
                }
            )

    gen_cfg: dict = {"thinkingConfig": {"includeThoughts": True}}
    if _THINKING_LEVEL:
        gen_cfg["thinkingConfig"]["thinkingLevel"] = _THINKING_LEVEL
    if body.get("max_completion_tokens") or body.get("max_tokens"):
        gen_cfg["maxOutputTokens"] = int(
            body.get("max_completion_tokens") or body["max_tokens"]
        )
    if body.get("temperature") is not None:
        gen_cfg["temperature"] = body["temperature"]

    native: dict = {"contents": contents, "generationConfig": gen_cfg}
    if system_parts:
        native["systemInstruction"] = {"parts": system_parts}
    tools = body.get("tools") or []
    decls = []
    for t in tools:
        f = t.get("function") or t
        decls.append(
            {
                "name": f.get("name"),
                "description": f.get("description", ""),
                "parameters": _clean_schema(f.get("parameters") or {"type": "object"}),
            }
        )
    if decls:
        native["tools"] = [{"functionDeclarations": decls}]
    return native, body.get("model", "gemini-3.1-pro-preview")


def _from_native(resp: dict, model: str) -> dict:
    cand = (resp.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    reasoning_chunks, text_chunks, tool_calls = [], [], []
    for p in parts:
        if p.get("thought"):
            if p.get("text"):
                reasoning_chunks.append(p["text"])
            continue
        if "functionCall" in p:
            fc = p["functionCall"]
            cid = f"call_{uuid.uuid4().hex[:16]}"
            with _CACHE_LOCK:
                _CALL_CACHE[cid] = {
                    "name": fc.get("name"),
                    "signature": p.get("thoughtSignature"),
                }
            tool_calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": fc.get("name"),
                        "arguments": json.dumps(fc.get("args") or {}),
                    },
                }
            )
        elif p.get("text"):
            text_chunks.append(p["text"])

    finish = cand.get("finishReason", "STOP")
    if finish != "STOP" or not (tool_calls or text_chunks):
        # Diagnostic (2026-11-04): a non-STOP finish (e.g. MALFORMED_FUNCTION_CALL)
        # or a thought-only reply reaches verifiers as an empty "stop" turn and
        # silently ends the episode; log it so the rate is measurable.
        u0 = resp.get("usageMetadata") or {}
        print(
            f"[gemini-native-proxy] finish={finish} tool_calls={len(tool_calls)} "
            f"text={sum(map(len, text_chunks))} thoughts={len(reasoning_chunks)} "
            f"thought_tok={u0.get('thoughtsTokenCount', 0)} out_tok={u0.get('candidatesTokenCount', 0)} "
            f"msg={str(cand.get('finishMessage', ''))[:200]!r}",
            flush=True,
        )
    finish_reason = {
        "STOP": "tool_calls" if tool_calls else "stop",
        "MAX_TOKENS": "length",
    }.get(finish, "stop")

    msg: dict = {"role": "assistant", "content": "\n".join(text_chunks) or None}
    if reasoning_chunks:
        msg["reasoning_content"] = "\n\n".join(reasoning_chunks)
    if tool_calls:
        msg["tool_calls"] = tool_calls

    u = resp.get("usageMetadata") or {}
    prompt_tok = u.get("promptTokenCount", 0)
    thought_tok = u.get("thoughtsTokenCount", 0)
    out_tok = u.get("candidatesTokenCount", 0) + thought_tok
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": msg, "finish_reason": finish_reason}
        ],
        "usage": {
            "prompt_tokens": prompt_tok,
            "completion_tokens": out_tok,
            "total_tokens": prompt_tok + out_tok,
            "completion_tokens_details": {"reasoning_tokens": thought_tok},
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "GeminiNativeProxy/1.0"

    def log_message(self, fmt, *args):  # quiet; errors still surface below
        pass

    def _send(self, code: int, payload: dict):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("health"):
            self._send(200, {"status": "ok", "backend": "gemini-native-proxy"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if "chat/completions" not in self.path:
            self._send(404, {"error": {"message": "not found"}})
            return
        try:
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
            )
        except Exception as e:
            self._send(400, {"error": {"message": f"bad request: {e}"}})
            return
        if body.get("stream"):
            self._send(400, {"error": {"message": "streaming not supported"}})
            return
        auth = self.headers.get("Authorization", "")
        key = auth.removeprefix("Bearer ").strip()
        if not key:
            self._send(401, {"error": {"message": "missing Authorization bearer key"}})
            return
        native, model = _to_native(body)
        url = NATIVE_URL.format(model=model, key=key)
        req = urllib.request.Request(
            url,
            data=json.dumps(native).encode(),
            headers={"Content-Type": "application/json"},
        )
        last_err = None
        resamples = 0
        for attempt in range(4 + _EMPTY_RESAMPLES):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    out = _from_native(json.load(r), model)
                msg = out["choices"][0]["message"]
                if not (msg.get("content") or msg.get("tool_calls")) and resamples < _EMPTY_RESAMPLES:
                    # Thought-only / empty turn (Argon: thinking runs to the
                    # output cap, finish=MAX_TOKENS, 3/276 turns in the
                    # 2026-11-04 pilot). verifiers would end the episode on it;
                    # resample the turn instead.
                    resamples += 1
                    print(f"[gemini-native-proxy] empty turn -> resample {resamples}/{_EMPTY_RESAMPLES}", flush=True)
                    continue
                self._send(200, out)
                return
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:2000]
                last_err = f"upstream {e.code}: {detail}"
                if e.code in (429, 500, 502, 503) and attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                self._send(e.code if e.code >= 400 else 502,
                           {"error": {"message": last_err, "code": e.code}})
                return
            except Exception as e:  # network/timeout
                last_err = f"proxy error: {e}"
                if attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                self._send(502, {"error": {"message": last_err}})
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8399)
    ap.add_argument("--thinking-level", default=None, choices=["low", "medium", "high"],
                    help="generationConfig.thinkingConfig.thinkingLevel (default: model default)")
    ap.add_argument("--empty-resamples", type=int, default=0,
                    help="re-request a turn that returns no text and no tool calls, up to N times (default 0)")
    args = ap.parse_args()
    global _THINKING_LEVEL, _EMPTY_RESAMPLES
    _THINKING_LEVEL = args.thinking_level
    _EMPTY_RESAMPLES = args.empty_resamples
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[gemini-native-proxy] listening on 127.0.0.1:{args.port} thinking_level={_THINKING_LEVEL} empty_resamples={_EMPTY_RESAMPLES}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
