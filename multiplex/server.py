"""L5 — HTTP / OpenAI-compatible layer. PROTOCOL TRANSLATION ONLY.

Translates HTTP requests <-> internal (prompt_ids, tools, params) and back to
JSON / SSE. It does NOT schedule, batch, or manage cache: requests go to the L4
Hub, which runs the L3 scheduler on one engine thread and serves many HTTP
handler threads concurrently. Tool-call text <-> structured tool_calls is
handled by the bridge layer.

Endpoints (each a different wire format, all funneled to the same Hub):
  * POST /v1/chat/completions   — classic Chat Completions (+ SSE)
  * POST /v1/responses          — OpenAI Responses API (what Codex uses; +SSE)
  * GET  /v1/models

Sync stdlib http.server pairs with the Hub's blocking text queues directly.
"""

from __future__ import annotations

import os
import json
import queue
import time
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .bridge import ToolCallStreamFilter, parse_tool_calls
from .kernel.hub import Hub
from .kernel.mtp import find_mtp


# The backend is the L4 Hub: it runs the scheduler on one engine thread and lets
# many HTTP handler threads submit requests + drain their text streams. So the
# HTTP server can be multi-threaded (handlers only touch queues, never MLX).


def _hex(prefix):
    return prefix + uuid.uuid4().hex


def _messages_from_chat(body):
    # Roles are normalized to the model's template downstream (Engine), so L5
    # only translates wire shape here — it passes roles through verbatim.
    return list(body.get("messages", []))


def _enable_thinking_from_body(body):
    explicit = body.get("enable_thinking")
    if isinstance(explicit, bool):
        return explicit

    reasoning = body.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    if not isinstance(effort, str):
        effort = body.get("reasoning_effort")
    if not isinstance(effort, str):
        return None

    effort = effort.lower()
    if effort in {"minimal", "low"}:
        return False
    if effort in {"medium", "high", "xhigh"}:
        return True
    return None


def _sampling_from_body(body):
    """The request's temperature/top_p/top_k, passed only when present.

    Absent or null keeps the model's defaults; anything else that is not a
    number is the client's error, not something to guess around.
    """
    out = {}
    for key, kind in (("temperature", float), ("top_p", float), ("top_k", int)):
        value = body.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number, got {value!r}")
        if kind is int and value != int(value):
            raise ValueError(f"top_k must be an integer, got {value!r}")
        out[key] = kind(value)
    return out


def _content_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if text is None:
                    text = part.get("output")
                if text is not None:
                    parts.append(str(text))
        return "".join(parts)
    return str(content)


def _arguments_text(arguments):
    if isinstance(arguments, str):
        return arguments
    if arguments is None:
        return "{}"
    return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))


def _function_call_message(item):
    call_id = str(item.get("call_id") or item.get("id") or "")
    function = item.get("function") if isinstance(item.get("function"), dict) else {}
    name = str(item.get("name") or function.get("name") or "")
    if not name:
        return None
    arguments = item.get("arguments", function.get("arguments", "{}"))
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": _arguments_text(arguments)},
        }],
    }


def _messages_from_responses(body):
    """Responses: optional `instructions` (system) + `input` (str or items).
    Roles are passed through verbatim (developer frames included); role mapping
    and system consolidation happen downstream in Hub.prompt_ids (bridge).
    """
    msgs = []
    if body.get("instructions"):
        msgs.append({"role": "system", "content": body["instructions"]})
    inp = body.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if not isinstance(item, dict):
                continue
            typ = item.get("type")
            if typ in ("message", None):
                msgs.append({
                    "role": item.get("role", "user"),
                    "content": _content_text(item.get("content")),
                })
            elif typ == "function_call":
                msg = _function_call_message(item)
                if msg is not None:
                    msgs.append(msg)
            elif typ == "function_call_output":
                msgs.append({
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or item.get("id") or ""),
                    "content": _content_text(item.get("output", item.get("content"))),
                })
    return msgs


def _assistant_messages(text, tool_calls=None):
    if tool_calls:
        return [{"role": "assistant", "content": text or "", "tool_calls": tool_calls}]
    if text:
        return [{"role": "assistant", "content": text}]
    return []


def _function_call_item(call, **status):
    """A Responses function_call output item for one parsed tool call."""
    fn = call.get("function") or {}
    return {"id": _hex("fc_"), "type": "function_call", **status,
            "call_id": str(call.get("id") or _hex("call_")),
            "name": fn.get("name") or "", "arguments": fn.get("arguments") or ""}


# --- SSE encoders -------------------------------------------------------------
def _sse(data, event=None):
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data)}\n\n"


def _stream_visible(backend, messages, max_tokens, tools, *, enable_thinking=None,
                    sampling=None, usage=None):
    """Yield (visible_text, reasoning_text, tool_calls, finish_reason); the
    finish reason arrives once, on the last item."""
    filt = ToolCallStreamFilter() if tools else None
    full = ""
    finish = "stop"
    for field, text in backend.stream_message_parts(
        messages, max_tokens, tools, enable_thinking=enable_thinking,
        **(sampling or {}), usage=usage,
    ):
        if field == "finish_reason":
            finish = text
            continue
        if field == "reasoning_content":
            if text:
                yield "", text, None, None
            continue
        full += text
        visible = filt.feed(text) if filt else text
        if visible:
            yield visible, "", None, None
    calls = None
    if filt:
        tail = filt.finish()
        if tail:
            yield tail, "", None, None
        calls = parse_tool_calls(full, tools) or []
    yield "", "", calls, finish


def _collect_parts(backend, messages, max_tokens, tools, *, enable_thinking=None,
                   sampling=None, usage=None):
    content_parts = []
    reasoning_parts = []
    for visible, reasoning, tool_calls, reason in _stream_visible(
        backend, messages, max_tokens, tools, enable_thinking=enable_thinking,
        sampling=sampling, usage=usage,
    ):
        if visible:
            content_parts.append(visible)
        if reasoning:
            reasoning_parts.append(reasoning)
    # The last item always carries the tool calls and finish reason.
    return ("".join(content_parts), "".join(reasoning_parts), tool_calls or [],
            reason)


def _chat_stream(backend, messages, max_tokens, tools=None, *, enable_thinking=None,
                 sampling=None, include_usage=False):
    rid, created = _hex("chatcmpl-"), int(time.time())

    def chunk(delta, finish=None):
        return _sse({
            "id": rid, "object": "chat.completion.chunk", "created": created,
            "model": backend.model_id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })

    yield chunk({"role": "assistant"})
    usage = {} if include_usage else None
    for visible, reasoning, tool_calls, reason in _stream_visible(
        backend, messages, max_tokens, tools, enable_thinking=enable_thinking,
        sampling=sampling, usage=usage,
    ):
        if reasoning:
            yield chunk({"reasoning_content": reasoning})
        if visible:
            yield chunk({"content": visible})
    calls = tool_calls
    if calls:
        yield chunk({"tool_calls": [
            {"index": i, "id": c.get("id"), "type": "function",
             "function": c.get("function")} for i, c in enumerate(calls)]})
        yield chunk({}, finish="tool_calls")
    else:
        yield chunk({}, finish=reason)
    if usage:
        # stream_options.include_usage: a final chunk with empty choices.
        yield _sse({
            "id": rid, "object": "chat.completion.chunk", "created": created,
            "model": backend.model_id, "choices": [],
            "usage": _usage_body(usage),
        })
    yield "data: [DONE]\n\n"


def _responses_stream(backend, messages, max_tokens, tools=None, on_complete=None,
                      *, enable_thinking=None, sampling=None):
    rid, mid = _hex("resp_"), _hex("msg_")
    base = {"id": rid, "object": "response", "model": backend.model_id}
    message_item = {"id": mid, "type": "message", "role": "assistant",
                    "content": [], "status": "in_progress"}

    yield _sse({"type": "response.created", "response": {**base, "status": "in_progress"}},
               "response.created")
    yield _sse({"type": "response.output_item.added", "item": message_item},
               "response.output_item.added")

    full = ""
    for visible, _reasoning, tool_calls, reason in _stream_visible(
        backend, messages, max_tokens, tools, enable_thinking=enable_thinking,
        sampling=sampling,
    ):
        if visible:
            full += visible
            yield _sse({"type": "response.output_text.delta", "item_id": mid, "delta": visible},
                       "response.output_text.delta")
    calls = tool_calls or []
    yield _sse({"type": "response.output_text.done", "item_id": mid, "text": full},
               "response.output_text.done")
    message_item = {**message_item, "status": "completed",
                    "content": [{"type": "output_text", "text": full, "annotations": []}]}
    yield _sse({"type": "response.output_item.done", "item": message_item},
               "response.output_item.done")

    output = [message_item]
    # A function_call output item per parsed tool call (added -> args delta -> done).
    for c in calls:
        item = _function_call_item(c)
        yield _sse({"type": "response.output_item.added",
                    "item": {**item, "status": "in_progress", "arguments": ""}},
                   "response.output_item.added")
        yield _sse({"type": "response.function_call_arguments.delta",
                    "item_id": item["id"], "delta": item["arguments"]},
                   "response.function_call_arguments.delta")
        yield _sse({"type": "response.output_item.done", "item": {**item, "status": "completed"}},
                   "response.output_item.done")
        output.append({**item, "status": "completed"})

    if reason == "length":
        yield _sse({"type": "response.incomplete", "response": {
            **base, **_RESPONSE_TRUNCATED, "created_at": int(time.time()),
            "output": output,
        }}, "response.incomplete")
    else:
        yield _sse({"type": "response.completed", "response": {
            **base, "status": "completed", "created_at": int(time.time()),
            "output": output,
        }}, "response.completed")
    if on_complete is not None:
        on_complete(rid, _assistant_messages(full, calls))


# --- SSE keepalive ----------------------------------------------------------
# A long prefill sends nothing for minutes (41k tokens at ~120 tok/s is ~6
# min), and clients drop a body that stays silent past their timeout (pi's
# undici: 300 s), then retry the whole request. A comment line every
# SSE_KEEPALIVE_SECONDS keeps the connection alive; SSE parsers ignore it.
SSE_KEEPALIVE_SECONDS = 15.0
SSE_KEEPALIVE = ": keepalive\n\n"
_PUMP_END = object()


def _write_sse(gen, write, keepalive=SSE_KEEPALIVE_SECONDS):
    """Write ``gen``'s events through ``write``, plus a keepalive comment
    whenever ``gen`` is silent for ``keepalive`` seconds.

    ``gen`` runs on a pump thread so a blocked ``next()`` cannot hold up the
    keepalive. If ``write`` fails (client gone), the pump closes ``gen`` when
    its next event arrives, which cancels the request as before.
    """
    events: queue.Queue = queue.Queue()
    stop = threading.Event()

    def pump():
        error = None
        try:
            for ev in gen:
                if stop.is_set():
                    break
                events.put(ev)
            close = getattr(gen, "close", None)
            if close is not None:
                close()
        except BaseException as e:  # re-raised on the writer thread
            error = e
        events.put((_PUMP_END, error))

    threading.Thread(target=pump, daemon=True, name="sse-pump").start()
    try:
        while True:
            try:
                ev = events.get(timeout=keepalive)
            except queue.Empty:
                ev = SSE_KEEPALIVE
            if isinstance(ev, tuple) and ev[0] is _PUMP_END:
                if ev[1] is not None:
                    raise ev[1]
                return
            write(ev)
    finally:
        stop.set()


# --- non-stream bodies --------------------------------------------------------
# A Responses generation cut off by max_output_tokens.
_RESPONSE_TRUNCATED = {"status": "incomplete",
                       "incomplete_details": {"reason": "max_output_tokens"}}


def _usage_body(usage):
    p, c = usage["prompt_tokens"], usage["completion_tokens"]
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


def _chat_body(backend, text, tool_calls=None, reasoning_content=None,
               finish="stop", usage=None):
    message = {"role": "assistant", "content": text or None}
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    if tool_calls:
        message["tool_calls"] = tool_calls
    body = {
        "id": _hex("chatcmpl-"), "object": "chat.completion",
        "created": int(time.time()), "model": backend.model_id,
        "choices": [{"index": 0,
                     "finish_reason": "tool_calls" if tool_calls else finish,
                     "message": message}],
    }
    if usage:
        body["usage"] = _usage_body(usage)
    return body


def _responses_body(backend, text, tool_calls=None, finish="stop"):
    # Responses uses separate output items: a message for text, a function_call
    # item per tool call (call_id/name/arguments), mirroring llama.cpp's mapping.
    output = []
    if text:
        output.append({"id": _hex("msg_"), "type": "message", "role": "assistant",
                       "status": "completed",
                       "content": [{"type": "output_text", "text": text, "annotations": []}]})
    output += [_function_call_item(c, status="completed") for c in tool_calls or []]
    return {
        "id": _hex("resp_"), "object": "response", "created_at": int(time.time()),
        "status": "completed", "model": backend.model_id, "output": output,
        **(_RESPONSE_TRUNCATED if finish == "length" else {}),
    }


# --- HTTP handler -------------------------------------------------------------
def make_handler(backend: Hub, context_length: int | None = None):
    response_history: dict[str, list[dict]] = {}  # insertion-ordered
    response_history_lock = threading.Lock()

    def response_messages(body):
        prev_id = body.get("previous_response_id")
        if prev_id:
            with response_history_lock:
                previous = list(response_history.get(str(prev_id), []))
        else:
            previous = []
        return previous + _messages_from_responses(body)

    def remember_response(rid, messages):
        with response_history_lock:
            response_history[str(rid)] = messages
            while len(response_history) > 32:
                del response_history[next(iter(response_history))]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _sse_stream(self, gen):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def write(ev):
                self.wfile.write(ev.encode())
                self.wfile.flush()

            _write_sse(gen, write)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                model = {"id": backend.model_id, "object": "model", "owned_by": "local"}
                if context_length:
                    model["context_length"] = context_length
                self._json(200, {"object": "list", "data": [model]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            path = self.path.rstrip("/")
            stream = bool(body.get("stream", False))
            max_tokens = int(body.get("max_output_tokens")
                             or body.get("max_tokens") or 2048)

            tools = body.get("tools")
            enable_thinking = _enable_thinking_from_body(body)
            try:
                sampling = _sampling_from_body(body)
            except ValueError as e:
                self._json(400, {"error": {"message": str(e),
                                           "type": "invalid_request_error"}})
                return
            gen = dict(max_tokens=max_tokens, tools=tools,
                       enable_thinking=enable_thinking, sampling=sampling)
            if path == "/v1/chat/completions":
                msgs = _messages_from_chat(body)
                if stream:
                    opts = body.get("stream_options") or {}
                    self._sse_stream(_chat_stream(
                        backend, msgs, **gen,
                        include_usage=bool(opts.get("include_usage")),
                    ))
                else:
                    usage = {}
                    clean, reasoning, calls, finish = _collect_parts(
                        backend, msgs, **gen, usage=usage)
                    self._json(200, _chat_body(
                        backend, clean, calls, reasoning_content=reasoning,
                        finish=finish, usage=usage,
                    ))
            elif path == "/v1/responses":
                msgs = response_messages(body)
                if stream:
                    self._sse_stream(_responses_stream(
                        backend, msgs, **gen,
                        on_complete=lambda rid, out: remember_response(rid, msgs + out),
                    ))
                else:
                    clean, _reasoning, calls, finish = _collect_parts(backend, msgs, **gen)
                    resp = _responses_body(backend, clean, calls, finish)
                    remember_response(resp["id"], msgs + _assistant_messages(clean, calls))
                    self._json(200, resp)
            else:
                self._json(404, {"error": "not found"})

    return Handler


def _memory_bytes(value: str, auto: int) -> int:
    """``auto`` -> the given default, ``0``/``off`` -> 0, else a byte size."""
    from .kernel.prefixcache.policy import parse_bytes

    text = str(value).strip().lower()
    if text == "auto":
        return auto
    if text in ("0", "off", "none"):
        return 0
    return parse_bytes(value)


def configure_memory(wired_limit="auto", cache_limit="4GiB") -> None:
    """Keep the model resident and bound MLX's free-buffer cache.

    Unwired GPU buffers are fair game for macOS's compressor and swap: an idle
    server came back with gigabytes of weights/KV compressed out, and decoding
    then stalls on page-ins. Wiring (as mlx_lm does while generating) pins
    MLX's allocations up to the limit. The cap is not a reservation, but the
    free-buffer cache counts toward it, so the cache gets a bound too; MLX
    otherwise keeps freed buffers up to its whole memory limit.
    """
    import mlx.core as mx

    if mx.metal.is_available():
        recommended = int(mx.device_info()["max_recommended_working_set_size"])
        wired = _memory_bytes(wired_limit, recommended)
        if wired > recommended:
            raise ValueError(
                f"--wired-limit {wired_limit} exceeds this machine's recommended "
                f"working set ({recommended / 2**30:.1f} GiB)")
        mx.set_wired_limit(wired)
        wired_text = f"{wired / 2**30:.1f} GiB"
    else:
        # Wiring is a Metal concept (CUDA device memory is never paged out).
        # 'auto' means "whatever this backend does"; an explicit size can't be
        # honored here, so say so instead of ignoring it.
        if _memory_bytes(wired_limit, 0):
            raise ValueError(f"--wired-limit {wired_limit} needs Metal; this "
                             "backend has no wired memory (use auto or 0)")
        wired_text = "n/a"
    cache_text = "MLX default"
    if str(cache_limit).strip().lower() != "auto":
        cache = _memory_bytes(cache_limit, 0)
        mx.set_cache_limit(cache)
        cache_text = f"{cache / 2**30:.1f} GiB"
    print(f"[memory: wired limit {wired_text}, "
          f"buffer cache {cache_text}]")


DEFAULT_CONTEXT_LENGTH = 131072


def _checked_context_length(model_path, requested):
    """The context window advertised on /v1/models: the requested size, or by
    default 128K (less if the model was trained shorter). The model's trained
    maximum (max_position_embeddings) is a hard ceiling for an explicit size."""
    with open(os.path.join(os.path.expanduser(model_path), "config.json")) as f:
        cfg = json.load(f)
    trained = cfg.get("text_config", cfg).get("max_position_embeddings")
    if trained is None:
        raise ValueError(f"{model_path}/config.json has no max_position_embeddings")
    if requested is None:
        return min(DEFAULT_CONTEXT_LENGTH, int(trained))
    if requested > trained:
        raise ValueError(f"--context-length {requested} exceeds the model's "
                         f"max_position_embeddings {trained}")
    return int(requested)


def serve(model_path: str, mtp_path: str | None, host="127.0.0.1", port=8000,
          debug=False, prefix_cache_dir="auto", prefix_cache="8GiB", depth=3,
          dynamic_depth=True, dflash=None, wired_limit="auto", cache_limit="4GiB",
          context_length=None, ngram_offload=True):
    context_length = _checked_context_length(model_path, context_length)
    configure_memory(wired_limit, cache_limit)
    # mtp_path None -> auto-detect <model>/mtp.safetensors; a given path that is
    # absent (or "" to force it) -> headless (pure AR).
    if dflash is None:
        from .kernel.dflash import find_dflash
        dflash = find_dflash(model_path)   # auto-detect <model>/dflash sidecar
    if dflash is not None:
        if not os.path.isdir(os.path.expanduser(dflash)):
            raise FileNotFoundError(f"--dflash draft dir not found: {dflash}")
        print(f"[DFlash drafter: {dflash}]")
        mtp_path = None
    else:
        if mtp_path is None:
            mtp_path = find_mtp(model_path)
        elif not os.path.exists(mtp_path):
            mtp_path = None
        print(f"[MTP head: {mtp_path}]" if mtp_path else
              "[no MTP sidecar; embedded heads / pair bundles still auto-detected]")
    backend = Hub(model_path, mtp_path, k=depth, debug=debug,
                  dynamic_depth=dynamic_depth,
                  prefix_cache_dir=prefix_cache_dir,
                  prefix_cache=prefix_cache, dflash_path=dflash,
                  ngram_offload=ngram_offload)
    httpd = ThreadingHTTPServer((host, port), make_handler(backend, context_length))
    print(f"[serving {backend.model_id} on http://{host}:{port}  "
          f"(/v1/chat/completions, /v1/responses, /v1/models)]")
    httpd.serve_forever()


def parse_args(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="model path or name; default: scan ~/.mtplx/models")
    # Default: derive <model>/mtp.safetensors (present -> speculate, absent -> AR).
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--dflash", default=None,
                    help="DFlash draft-model dir (block-diffusion speculative "
                         "decoding), e.g. a DFlash2 draft for Qwen3.6-27B or "
                         "Qwen4-35B-A3B. "
                         "Overrides --mtp.")
    ap.add_argument("-d", "--depth", type=int, default=3,
                    help="initial dynamic MTP depth (default: 3); fixed with "
                         "--no-dynamic-depth; 0 disables speculation")
    ap.add_argument(
        "--dynamic-depth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="adapt MTP depth from live full-depth acceptance (default: enabled)",
    )
    ap.add_argument("--context-length", type=int, default=None,
                    help="context window advertised on /v1/models (clients such "
                         "as pi size compaction by it); must not exceed the "
                         "model's max_position_embeddings (default: 131072, or "
                         "the model's maximum if smaller)")
    ap.add_argument("--ngram-offload", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="serve qwen4 n-gram (Engram) tables from SSD via mmap "
                         "instead of loading them into memory (default: on)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True,
                    help="log scheduler activity (prefill/join/advance/exit); "
                         "on by default, --no-debug to silence")
    ap.add_argument("--prefix-cache-dir", default="auto",
                    help="prefix cache load dir; default 'auto' reads "
                         "~/.cache/multiplex/prefixcache/<model>.")
    ap.add_argument("--prefix-cache", default="8GiB",
                    help="resident prefix-cache budget per pool, in bytes or "
                         "with a unit (e.g. 512MiB, 4GiB); 0 disables reuse.")
    ap.add_argument("--wired-limit", default="auto",
                    help="pin MLX buffers in RAM up to this size so macOS cannot "
                         "compress or swap the model out; 'auto' = the GPU's "
                         "recommended working set, 0 disables.")
    ap.add_argument("--cache-limit", default="4GiB",
                    help="cap on MLX's cache of freed buffers (counts toward the "
                         "wired limit); 'auto' keeps MLX's default, 0 disables "
                         "the cache.")
    return ap.parse_args(argv)


def main():
    import sys

    from . import registry

    args = parse_args()

    # registry.select behaves per-environment: a server run without a tty gets
    # the "list + pick with --model" error instead of an interactive prompt.
    try:
        entry = registry.select(args.model)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        sys.exit(str(e))
    serve(entry.path, args.mtp, host=args.host, port=args.port, debug=args.debug,
          prefix_cache_dir=args.prefix_cache_dir,
          prefix_cache=args.prefix_cache, depth=max(args.depth, 0),
          dynamic_depth=args.dynamic_depth, dflash=args.dflash,
          wired_limit=args.wired_limit, cache_limit=args.cache_limit,
          context_length=args.context_length, ngram_offload=args.ngram_offload)


if __name__ == "__main__":
    main()
