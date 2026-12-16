"""Unified OpenAI-compatible KV-shared gateway and self-speculation sidecar.

Proxies ``/v1/*`` to any OpenAI-compatible inference engine (vLLM GPU/NPU,
SGLang, llama.cpp, etc.) while hosting ``/self-speculation/*`` control routes:

- Injects ``return_token_ids: true`` on proxied streaming Actor chat requests so
  supporting engines supply exact ``prompt_token_ids``, ``prompt_text``, and
  streamed ``token_ids`` to ``SelfSpeculationControlPlane`` for zero-drift KV
  prefix reuse on D1 forks, stripping gateway-injected prompt echoes from chunk 0.
- Releases queued pre-stream forks only after Actor prompt prefill completes.
- Rewrites eligible no-thinking streaming Drafter ``/v1/chat/completions`` calls
  to ``/v1/completions`` via ``plan_kv_shared_chat_request`` to reuse the Actor's
  KV prefix cache, translating completion SSE chunks back to OpenAI ``tool_calls``.
- Transparently decompresses RFC 9110 ``Content-Encoding: gzip`` request bodies
  across both ``/v1/*`` and ``/self-speculation/*`` via pure ASGI middleware.
"""

from __future__ import annotations

import argparse
import asyncio
from array import array
import gzip
import hashlib
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .control_plane import (
    MAX_CACHED_TOKEN_TEXTS,
    CandidateBundleBuilder,
    SelfSpeculationControlPlane,
    SnapshotForkRunner,
    StreamingLogprobBranchSelector,
    _coerce_tool_call_arguments,
    _trailing_exited_tool_calls,
    install_self_speculation_routes,
    parse_logprob_token_id,
)
from .drafts import DraftFeedback
from .engines import ForkCachePolicy, InferenceEngine, VLLMEngine
from .integrations.vllm import VLLMHTTPDraftFeedback
from .models import StreamChunk, json_dumps_bytes, json_loads

DEFAULT_UPSTREAM_URL = "http://127.0.0.1:8000"
DEFAULT_GATEWAY_HOST = "127.0.0.1"
DEFAULT_GATEWAY_PORT = 8010
DEFAULT_MAX_CONTEXT_TOKENS = 65536
DEFAULT_MAX_DRAFT_TOKENS = 256
DEFAULT_MAX_CANDIDATES = 64
DEFAULT_PREWARM_WAIT_S = 1.5
DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_READ_TIMEOUT_S = 600.0
DEFAULT_WRITE_TIMEOUT_S = 60.0
DEFAULT_POOL_TIMEOUT_S = 10.0
DEFAULT_MAX_CONNECTIONS = 64
DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 32
DEFAULT_FORK_TIMEOUT_S = 60.0
DEFAULT_FEEDBACK_TIMEOUT_S = 10.0
DEFAULT_MAX_PROMPT_LENGTH_CACHE = 256
DRAFTER_BRANCH_TOP_LOGPROBS = 5
DRAFTER_MAX_BRANCHES = 8
DRAFTER_BRANCH_CACHE_TTL_S = 15.0
DRAFTER_MAX_BRANCH_GROUPS = 32
HEALTH_PATH = "/health"
SELF_SPECULATION_PREFIX = "/self-speculation"
OPENAI_API_PREFIX = "/v1"
CHAT_COMPLETION_ID_HEX_LENGTH = 16
TOOL_CALL_ID_HEX_LENGTH = 12
FALLBACK_SPECIAL_TAGS = ("<tool_call>", "</tool_call>", "<think>", "</think>")
ACTOR_REQUEST_ID_HEADER = "x-speculation-actor-id"
BRANCH_COUNT_HEADER = "x-speculation-branches"
BRANCH_GROUP_HEADER = "x-speculation-branch-group"
BRANCH_INDEX_HEADER = "x-speculation-branch-index"
HOP_BY_HOP_REQUEST_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "content-encoding",
        ACTOR_REQUEST_ID_HEADER,
        BRANCH_COUNT_HEADER,
        BRANCH_GROUP_HEADER,
        BRANCH_INDEX_HEADER,
    }
)
HOP_BY_HOP_RESPONSE_HEADERS = frozenset({"content-length", "transfer-encoding", "content-encoding"})

EventSink = Callable[[dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    """Configuration for the unified OpenAI-compatible self-speculation gateway."""

    model: str
    upstream_url: str = DEFAULT_UPSTREAM_URL
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    cache_policy: ForkCachePolicy = "prefer"
    prewarm_wait_s: float = DEFAULT_PREWARM_WAIT_S
    trust_remote_code: bool = True
    local_files_only: bool = True
    auth_token: str | None = None
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S
    read_timeout_s: float = DEFAULT_READ_TIMEOUT_S
    write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S
    pool_timeout_s: float = DEFAULT_POOL_TIMEOUT_S
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    max_keepalive_connections: int = DEFAULT_MAX_KEEPALIVE_CONNECTIONS
    fork_timeout_s: float = DEFAULT_FORK_TIMEOUT_S
    feedback_timeout_s: float = DEFAULT_FEEDBACK_TIMEOUT_S
    control_prefix: str = SELF_SPECULATION_PREFIX
    max_prompt_length_cache: int = DEFAULT_MAX_PROMPT_LENGTH_CACHE
    enable_kv_shared_drafter: bool = True
    enable_logprob_branching: bool = True
    enable_return_token_ids: bool = True
    enable_gzip_requests: bool = True


@dataclass(slots=True)
class _DrafterBranchGroup:
    """Coalesced exact-logprob tree branching state addressed by logical (batch, slot)."""

    created_at: float
    prompt_ids: list[int]
    changed: asyncio.Condition
    primary_token_ids: list[int]
    branches: list[tuple[tuple[int, ...], str]]
    primary_batch_id: str = ""
    max_branches: int = DRAFTER_MAX_BRANCHES
    primary_started: bool = False
    unlabelled_claimed: int = 0
    primary_done: bool = False
    succeeded: bool = False
    failed: bool = False

    async def notify(self) -> None:
        async with self.changed:
            self.changed.notify_all()

    async def fail(self) -> None:
        self.failed = True
        self.primary_done = True
        await self.notify()


def make_jsonl_event_sink(path: Path) -> EventSink:
    """Create a line-buffered JSONL event logger for gateway telemetry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8", buffering=1)

    def sink(event: dict[str, Any]) -> None:
        handle.write(json.dumps({"ts": time.time(), **event}, ensure_ascii=False, default=str) + "\n")

    return sink


def build_special_tag_encoder(tokenizer: Any) -> Callable[[str], list[int]]:
    """Build a model-agnostic encoder preserving special XML/envelope tags."""
    special_tags: tuple[str, ...] = tuple(
        sorted(
            {
                tok
                for tok in (getattr(tokenizer, "all_special_tokens", None) or ())
                if isinstance(tok, str) and tok.startswith("<") and tok.endswith(">")
            }
            | set(FALLBACK_SPECIAL_TAGS),
            key=len,
            reverse=True,
        )
    )

    def encode_draft(text: str) -> list[int]:
        if hasattr(tokenizer, "tokenize_segment"):
            out: list[int] = []
            idx = 0
            while idx < len(text):
                matched = next((tag for tag in special_tags if text.startswith(tag, idx)), None)
                if matched:
                    out.extend(tokenizer.tokenize_segment(matched, allow_special=True))
                    idx += len(matched)
                else:
                    next_pos = min(
                        (pos for tag in special_tags if (pos := text.find(tag, idx)) >= 0),
                        default=len(text),
                    )
                    out.extend(tokenizer.tokenize_segment(text[idx:next_pos], allow_special=False))
                    idx = next_pos
            return out
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]

    return encode_draft


def decompress_gzip_body(body: bytes, content_encoding: str | None) -> bytes:
    """Decompress a gzip-encoded HTTP request body when requested."""
    if body and content_encoding and content_encoding.strip().lower() == "gzip":
        return gzip.decompress(body)
    return body


async def _send_json_error(send: Any, status: int, detail: str) -> None:
    payload = json_dumps_bytes({"detail": detail})
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload, "more_body": False})


class _BearerAuthMiddleware:
    """Pure ASGI bearer-token auth middleware (zero streaming overhead)."""

    def __init__(self, app: Any, *, token: str) -> None:
        self.app = app
        self._expected = f"Bearer {token}".encode("latin-1")

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") != HEALTH_PATH:
            auth = next((v for k, v in (scope.get("headers") or ()) if k.lower() == b"authorization"), None)
            if auth != self._expected:
                await _send_json_error(send, 401, "unauthorized")
                return
        await self.app(scope, receive, send)


class _GzipRequestDecompressionMiddleware:
    """Pure ASGI middleware inflating ``Content-Encoding: gzip`` request bodies."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or ())
        encoding = next(
            (v.decode("latin-1").strip().lower() for k, v in raw_headers if k.lower() == b"content-encoding"),
            "",
        )
        if encoding != "gzip":
            await self.app(scope, receive, send)
            return
        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message.get("type") == "http.request":
                if body_part := message.get("body"):
                    chunks.append(body_part)
                if not message.get("more_body", False):
                    break
            elif message.get("type") == "http.disconnect":
                return
        compressed = b"".join(chunks)
        try:
            plain = gzip.decompress(compressed) if compressed else b""
        except (OSError, EOFError) as error:
            await _send_json_error(send, 400, f"invalid gzip request body: {error}")
            return
        filtered = [(k, v) for k, v in raw_headers if k.lower() not in (b"content-encoding", b"content-length")]
        filtered.append((b"content-length", str(len(plain)).encode("ascii")))
        delivered = False

        async def inflated_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": plain, "more_body": False}
            return await receive()

        await self.app({**scope, "headers": filtered}, inflated_receive, send)


def _normalize_template_messages(messages: Sequence[Any]) -> list[Any]:
    out: list[Any] | None = None
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        updates: dict[str, Any] | None = None
        raw_content = msg.get("content")
        if isinstance(raw_content, Sequence) and not isinstance(raw_content, (str, bytes)):
            if all(
                isinstance(part, Mapping)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
                for part in raw_content
            ):
                updates = {"content": "".join(part["text"] for part in raw_content)}
        raw_calls = msg.get("tool_calls")
        if isinstance(raw_calls, Sequence) and not isinstance(raw_calls, (str, bytes)):
            new_calls: list[Any] | None = None
            for c_idx, tc in enumerate(raw_calls):
                if (
                    isinstance(tc, Mapping)
                    and isinstance(fn := tc.get("function"), Mapping)
                    and isinstance(raw_args := fn.get("arguments"), str)
                ):
                    try:
                        parsed_args = json_loads(raw_args)
                    except Exception:
                        parsed_args = None
                    if isinstance(parsed_args, Mapping):
                        if new_calls is None:
                            new_calls = list(raw_calls)
                        new_calls[c_idx] = {**tc, "function": {**fn, "arguments": parsed_args}}
            if new_calls is not None:
                if updates is None:
                    updates = {}
                updates["tool_calls"] = new_calls
        if updates is not None:
            if out is None:
                out = list(messages)
            out[idx] = {**msg, **updates}
    return out if out is not None else list(messages)


def _apply_chat_template(
    tokenizer: Any,
    messages: Sequence[Any],
    tools: Sequence[Any],
    *,
    tokenize: bool,
    kwargs: Mapping[str, Any],
) -> Any:
    norm_messages = _normalize_template_messages(messages)
    tool_list = list(tools) or None
    if kwargs:
        try:
            return tokenizer.apply_chat_template(
                norm_messages, tools=tool_list, tokenize=tokenize, add_generation_prompt=True, **dict(kwargs)
            )
        except TypeError:
            pass
    return tokenizer.apply_chat_template(
        norm_messages, tools=tool_list, tokenize=tokenize, add_generation_prompt=True
    )


def _sse_frame(chat_id: str, created: int, model_name: str, choices: list[dict[str, Any]], **extra: Any) -> bytes:
    frame = {"id": chat_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": choices, **extra}
    return b"data: " + json_dumps_bytes(frame) + b"\n\n"


def _emit_tool_call_sse_frames(
    calls: Sequence[Any],
    *,
    tools: Sequence[Any],
    format_name: str,
    chat_id: str,
    created: int,
    model_name: str,
    start_index: int,
    sent_role: bool,
) -> tuple[list[bytes], int, bool]:
    coerced = _coerce_tool_call_arguments(list(calls), tools, format_name=format_name)
    frames: list[bytes] = []
    emitted, role_sent = start_index, sent_role
    for call in coerced:
        args_str = json_dumps_bytes(call.arguments).decode("utf-8") if not isinstance(call.arguments, str) else call.arguments
        delta: dict[str, Any] = {
            "tool_calls": [{
                "index": emitted,
                "id": f"call_kv_{uuid.uuid4().hex[:TOOL_CALL_ID_HEX_LENGTH]}",
                "type": "function",
                "function": {"name": call.name, "arguments": args_str},
            }]
        }
        emitted += 1
        if not role_sent:
            delta["role"] = "assistant"
            role_sent = True
        frames.append(_sse_frame(chat_id, created, model_name, [{"index": 0, "delta": delta, "finish_reason": None}]))
    return frames, emitted, role_sent


def create_gateway_app(
    config: GatewayConfig,
    *,
    tokenizer: Any | None = None,
    control_plane: SelfSpeculationControlPlane | None = None,
    proxy_client: Any | None = None,
    feedback: DraftFeedback | None = None,
    fork_engine: InferenceEngine | None = None,
    on_event: EventSink | None = None,
) -> Any:
    """Build a FastAPI application serving ``/v1/*`` and ``/self-speculation/*``."""
    try:
        import httpx
        from fastapi import FastAPI, Request
        from fastapi.responses import StreamingResponse
    except ImportError as error:  # pragma: no cover - optional server/http deps
        raise ImportError("gateway requires: pip install 'self-speculation[http,server]'") from error

    class _GuardedStreamingResponse(StreamingResponse):
        def __init__(self, *args: Any, on_cleanup: Callable[[], Any], **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._on_cleanup = on_cleanup

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                await self._on_cleanup()

    upstream_base = config.upstream_url.rstrip("/")
    emit = on_event or (lambda _event: None)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config.model, trust_remote_code=config.trust_remote_code, local_files_only=config.local_files_only, token=False
        )

    encode_draft = build_special_tag_encoder(tokenizer)
    single_token_cache: dict[int, str] = {}

    def decode_single_token(tid: int) -> str:
        key = int(tid)
        if (cached := single_token_cache.get(key)) is not None:
            return cached
        text = str(tokenizer.decode([key], skip_special_tokens=False) or "")
        if len(single_token_cache) >= MAX_CACHED_TOKEN_TEXTS:
            single_token_cache.clear()
        single_token_cache[key] = text
        return text

    actor_template_kwargs: dict[str, dict[str, Any]] = {}
    base_str_len_cache: dict[str, tuple[str, int]] = {}
    def parse_logprob_id(key: str) -> int | None:
        if key.startswith("token_id:"):
            try:
                return int(key[9:])
            except ValueError:
                return None
        if (cached := logprob_id_cache.get(key)) is not None:
            return None if cached < 0 else cached
        parsed = parse_logprob_token_id(key, encode_draft)
        if len(logprob_id_cache) >= 8192:
            logprob_id_cache.clear()
        logprob_id_cache[key] = -1 if parsed is None else int(parsed)
        return parsed

    logprob_id_cache: dict[str, int] = {}
    drafter_branch_groups: dict[tuple[tuple[str, bytes], str], _DrafterBranchGroup] = {}

    def render_prompt_str(req: Any) -> str:
        kw = dict(actor_template_kwargs.get(req.request_id, {}))
        try:
            text = _apply_chat_template(tokenizer, req.messages, req.tools, tokenize=False, kwargs=kw)
        except Exception:
            out = _apply_chat_template(tokenizer, req.messages, req.tools, tokenize=True, kwargs=kw)
            out = out.input_ids if hasattr(out, "input_ids") else (out["input_ids"] if isinstance(out, Mapping) else out)
            if out and isinstance(out[0], Sequence):
                out = out[0]
            ids = [int(t) for t in out]
            text = tokenizer.decode(ids, skip_special_tokens=False)
            base_str_len_cache[req.request_id] = (text, len(ids))
            return text
        cached = base_str_len_cache.get(req.request_id)
        if cached is None or cached[0] != text:
            base_str_len_cache[req.request_id] = (text, -1)
            if len(base_str_len_cache) > config.max_prompt_length_cache:
                del base_str_len_cache[next(iter(base_str_len_cache))]
        return text

    def count_prompt(req: Any) -> int:
        if (ids := req.extra.get("prompt_token_ids")) is not None:
            return len(ids)
        base_id = req.parent_request_id or req.request_id
        cached = base_str_len_cache.get(base_id)
        if cached is not None and req.prompt and req.prompt.startswith(cached[0]):
            base_len = cached[1]
            if base_len < 0:
                base_len = len(encode_draft(cached[0]))
                base_str_len_cache[base_id] = (cached[0], base_len)
            tail = req.prompt[len(cached[0]) :]
            return base_len + (len(encode_draft(tail)) if tail else 0)
        return len(encode_draft(req.prompt or ""))

    owns_proxy_client = proxy_client is None
    client = proxy_client or httpx.AsyncClient(
        base_url=upstream_base,
        timeout=httpx.Timeout(
            connect=config.connect_timeout_s, read=config.read_timeout_s,
            write=config.write_timeout_s, pool=config.pool_timeout_s,
        ),
        limits=httpx.Limits(max_connections=config.max_connections, max_keepalive_connections=config.max_keepalive_connections),
    )

    owns_feedback = owns_fork_engine = False
    if control_plane is None:
        if feedback is None:
            feedback = VLLMHTTPDraftFeedback(upstream_base, timeout=config.feedback_timeout_s)
            owns_feedback = True
        if fork_engine is None:
            fork_engine = VLLMEngine(
                upstream_base + OPENAI_API_PREFIX,
                prefix_cache=True,
                max_context_tokens=config.max_context_tokens,
                prompt_token_counter=count_prompt,
                timeout=config.fork_timeout_s,
            )
            owns_fork_engine = True
        chat_tpl = getattr(tokenizer, "chat_template", "") or ""
        prompt_renderers = {"qwen_json_tools": render_prompt_str} if "<function=" not in chat_tpl else {}
        fork_runner = SnapshotForkRunner(
            fork_engine,
            encode_draft,
            prompt_renderer=render_prompt_str,
            prompt_renderers=prompt_renderers,
            token_decoder=lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False),
            max_draft_tokens=config.max_draft_tokens,
            cache_policy=config.cache_policy,
            prewarm_wait_s=config.prewarm_wait_s,
            default_chat_template=chat_tpl or None,
        )

        class _InstrumentedControlPlane(SelfSpeculationControlPlane):
            async def fork(
                self,
                payload: Mapping[str, Any],
                *,
                on_tool_call: Any = None,
                on_tool_call_event: Any = None,
                on_secondary_ready: Any = None,
            ):
                t0 = time.perf_counter()
                first_call_ms: float | None = None
                req_id = str(payload.get("request_id") or "")
                snapshot = payload.get("snapshot")
                attempt = snapshot.get("attempt") if isinstance(snapshot, Mapping) else None

                def _record_first_call() -> None:
                    nonlocal first_call_ms
                    if first_call_ms is None:
                        first_call_ms = round((time.perf_counter() - t0) * 1000, 2)

                def _wrapped_on_call(call: Any) -> None:
                    _record_first_call()
                    if on_tool_call is not None:
                        on_tool_call(call)

                def _wrapped_on_call_event(call: Any, branch: str, position: int) -> None:
                    _record_first_call()
                    if on_tool_call_event is not None:
                        on_tool_call_event(call, branch, position)

                try:
                    receipt = await super().fork(
                        payload,
                        on_tool_call=(
                            _wrapped_on_call
                            if (on_tool_call is not None or on_tool_call_event is None)
                            else None
                        ),
                        on_tool_call_event=(
                            _wrapped_on_call_event if on_tool_call_event is not None else None
                        ),
                        on_secondary_ready=on_secondary_ready,
                    )
                    cands = (receipt.details.get("bundle") or {}).get("candidates") or ()
                    self_cand = next(
                        (c for c in cands if isinstance(c.get("fork"), dict)),
                        next((c for c in cands if "self-speculation" in (c.get("sources") or ())), None),
                    )
                    emit({
                        "event": "fork_ok", "request_id": req_id, "attempt": attempt,
                        "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
                        "first_call_ms": first_call_ms,
                        "d3_async": bool(receipt.details.get("d3_async")),
                        "calls": len(self_cand.get("tool_calls") or ()) if self_cand else 0,
                        "tool_calls": self_cand.get("tool_calls") if self_cand else None,
                        "fork": self_cand.get("fork") if self_cand else None,
                        "draft_token_count": receipt.draft_token_count,
                    })
                    return receipt
                except Exception as exc:
                    emit({
                        "event": "fork_err", "request_id": req_id, "attempt": attempt,
                        "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    raise

            async def clear(self, request_id: str):
                actor_template_kwargs.pop(request_id, None)
                base_str_len_cache.pop(request_id, None)
                outcome = await super().clear(request_id)
                emit({"event": "clear", "request_id": request_id, "verification": outcome.to_mapping() if outcome else None})
                return outcome

        control_plane = _InstrumentedControlPlane(
            feedback,
            CandidateBundleBuilder(
                encode_draft,
                max_candidates=config.max_candidates,
                max_draft_tokens=config.max_draft_tokens,
                default_chat_template=chat_tpl or None,
            ),
            fork_runner=fork_runner,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        emit({"event": "gateway_start", "model": config.model, "upstream_url": upstream_base})
        try:
            yield
        finally:
            if owns_proxy_client:
                await client.aclose()
            if owns_fork_engine and fork_engine is not None and hasattr(fork_engine, "aclose"):
                await fork_engine.aclose()
            if owns_feedback and feedback is not None and hasattr(feedback, "aclose"):
                await feedback.aclose()

    app = FastAPI(lifespan=lifespan)
    if config.enable_gzip_requests:
        app.add_middleware(_GzipRequestDecompressionMiddleware)
    if config.auth_token:
        app.add_middleware(_BearerAuthMiddleware, token=config.auth_token)

    install_self_speculation_routes(app, control_plane, prefix=config.control_prefix, provider=True, prewarmed_context=True)

    @app.get(HEALTH_PATH)
    async def health() -> dict[str, Any]:
        return {"status": "ok", "model": config.model, "upstream_url": upstream_base, "vllm_url": upstream_base}

    async def proxy_openai(path: str, request: Any):
        raw_body = await request.body()
        body = decompress_gzip_body(raw_body, request.headers.get("content-encoding")) if config.enable_gzip_requests else raw_body
        req_id: str | None = None
        is_chat = path == "chat/completions" and request.method == "POST"
        parsed_actor_body: dict[str, Any] | None = None
        parsed_body: dict[str, Any] | None = None
        is_streaming_chat = injected_return_token_ids = False
        forward_body = body

        if is_chat and body:
            try:
                parsed = json_loads(body)
                if isinstance(parsed, dict):
                    parsed_body = parsed
                    raw_id = parsed.get("request_id")
                    req_id = raw_id if isinstance(raw_id, str) and raw_id else None
                    is_streaming_chat = bool(parsed.get("stream"))
                    if req_id is not None:
                        if isinstance(kw := parsed.get("chat_template_kwargs"), Mapping):
                            actor_template_kwargs[req_id] = dict(kw)
                        elif parsed.get("reasoning_effort") is not None:
                            actor_template_kwargs[req_id] = {"reasoning_effort": parsed["reasoning_effort"]}
                        parsed_actor_body = parsed
                        if config.enable_return_token_ids and is_streaming_chat and not parsed.get("return_token_ids"):
                            forward_body = json_dumps_bytes({**parsed, "return_token_ids": True})
                            injected_return_token_ids = True
            except Exception:
                pass

        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP_REQUEST_HEADERS}
        if req_id is not None and not any(k.lower() == "x-request-id" for k in headers):
            headers["x-request-id"] = req_id
        t_start = time.perf_counter()

        actor_req_id = (request.headers.get(ACTOR_REQUEST_ID_HEADER) or "").strip() or None
        raw_branch_count = (request.headers.get(BRANCH_COUNT_HEADER) or "").strip()
        try:
            requested_branches = int(raw_branch_count) if raw_branch_count else 0
        except ValueError:
            requested_branches = 0
        batch_group_id = (request.headers.get(BRANCH_GROUP_HEADER) or "").strip()
        raw_branch_index = (request.headers.get(BRANCH_INDEX_HEADER) or "").strip()
        try:
            batch_branch_index: int | None = int(raw_branch_index) if raw_branch_index else None
        except ValueError:
            batch_branch_index = None
        kv_plan: dict[str, Any] | None = None
        raw_release_prefill = lambda _warmed=False: None
        prefill_released = False

        def _release_prefill(warmed: bool = False) -> None:
            nonlocal prefill_released
            if prefill_released:
                return
            prefill_released = True
            raw_release_prefill(warmed)

        def _remove_group_if_same(keys: Any, group: _DrafterBranchGroup | None) -> None:
            if group is None:
                return
            for key in keys if isinstance(keys, list) else (keys,):
                if key is not None and drafter_branch_groups.get(key) is group:
                    drafter_branch_groups.pop(key, None)

        async def _fail_unstarted_batch_placeholders(group_id: str, *, exclude_key: Any = None) -> None:
            if not group_id:
                return
            stale = [
                (k, g)
                for k, g in list(drafter_branch_groups.items())
                if not g.primary_started and g.primary_batch_id == group_id and k != exclude_key
            ]
            for k, g in stale:
                _remove_group_if_same(k, g)
                await g.fail()

        if (
            config.enable_kv_shared_drafter and is_chat and parsed_body is not None
            and req_id is None and is_streaming_chat and control_plane.fork_runner is not None
        ):
            try:
                prefix_sig = control_plane.prefix_signature(parsed_body)
                prefix_ctx = control_plane.resolve_prefix_context(
                    parsed_body, prefix_sig=prefix_sig, actor_request_id=actor_req_id
                )
                raw_release_prefill = await control_plane.acquire_prefix_prefill(
                    parsed_body,
                    timeout_s=config.prewarm_wait_s,
                    prefix_sig=prefix_sig,
                    actor_request_id=actor_req_id,
                    prefix_key=prefix_ctx[0] if prefix_ctx is not None else None,
                )
                prefix_ctx = control_plane.resolve_prefix_context(
                    parsed_body, prefix_sig=prefix_sig, actor_request_id=actor_req_id
                )
                if actor_req_id is not None and prefix_ctx is None:
                    # Explicit actor_req_id was not bound with thinking template; keep independent path rather than borrowing another actor's template.
                    kv_plan = None
                else:
                    render = lambda m, t, kw: _apply_chat_template(tokenizer, m, t, tokenize=False, kwargs=dict(kw))
                    pinned_key = prefix_ctx[0] if prefix_ctx is not None else None
                    if control_plane.has_cached_prefix(prefix_sig, prefix_key=pinned_key):
                        kv_plan = control_plane.plan_kv_shared_chat_request(
                            parsed_body,
                            render_prompt=render,
                            encode_tokens=encode_draft,
                            prefix_sig=prefix_sig,
                            prefix_context=prefix_ctx,
                        )
                    else:
                        kv_plan = await asyncio.to_thread(
                            control_plane.plan_kv_shared_chat_request,
                            parsed_body,
                            render_prompt=render,
                            encode_tokens=encode_draft,
                            prefix_sig=prefix_sig,
                            prefix_context=prefix_ctx,
                        )
            except Exception as exc:
                emit({"event": "drafter_kv_shared_err", "error": f"{type(exc).__name__}: {exc}"})
                kv_plan = None
            except BaseException:
                _release_prefill(False)
                if batch_group_id and batch_branch_index == 0:
                    try:
                        await asyncio.shield(_fail_unstarted_batch_placeholders(batch_group_id))
                    except BaseException:
                        pass
                raise
            if kv_plan is None:
                _release_prefill(False)
                if batch_group_id and batch_branch_index == 0:
                    await _fail_unstarted_batch_placeholders(batch_group_id)

        if kv_plan is not None and control_plane.fork_runner is not None:
            comp_body = dict(kv_plan["completion_body"])
            branch_mode = "independent"
            primary_group: _DrafterBranchGroup | None = None
            group_key: Any = None
            comp_resp: Any = None
            owned_by_stream = False
            branch_seed_text = ""
            raw_prompt = comp_body.get("prompt")

            def _apply_close_stop() -> None:
                if (close_text := kv_plan.get("close_text") or "") and "stop" not in comp_body:
                    comp_body["stop"] = [close_text]
                    comp_body["include_stop_str_in_output"] = True
                    close_ids = kv_plan.get("close_token_ids") or ()
                    if len(close_ids) == 1 and "stop_token_ids" not in comp_body:
                        comp_body["stop_token_ids"] = [close_ids[0]]

            try:
                if config.enable_logprob_branching and requested_branches == 1:
                    branch_mode = "single"
                    if parsed_body.get("parallel_tool_calls") is False:
                        _apply_close_stop()
                elif config.enable_logprob_branching and isinstance(raw_prompt, list) and raw_prompt:
                    now_mono = time.perf_counter()
                    for k in [k for k, g in drafter_branch_groups.items() if (now_mono - g.created_at) > DRAFTER_BRANCH_CACHE_TTL_S and g.primary_done]:
                        drafter_branch_groups.pop(k, None)
                    prompt_digest = hashlib.sha256(array("q", raw_prompt).tobytes()).digest()
                    # Include generation compatibility parameters in the tree key so incompatible requests never share a tree.
                    batch_compat = (
                        kv_plan["model"],
                        kv_plan.get("decoder_prefix") or "",
                        bool(parsed_body.get("parallel_tool_calls", True)),
                        comp_body.get("max_tokens"),
                    )
                    base_group_key = (batch_compat, prompt_digest)
                    needed_branches = (
                        min(DRAFTER_MAX_BRANCHES, requested_branches - 1)
                        if requested_branches > 1
                        else DRAFTER_MAX_BRANCHES
                    )
                    labelled_slot = bool(batch_group_id and batch_branch_index is not None)
                    batch_scoped_key = (base_group_key, "batch", batch_group_id) if labelled_slot else base_group_key

                    def _drop_if_failed(key: Any) -> _DrafterBranchGroup | None:
                        grp = drafter_branch_groups.get(key)
                        if grp is not None and grp.failed:
                            _remove_group_if_same(key, grp)
                            return None
                        return grp

                    def _evict_group_overflow() -> None:
                        while len(drafter_branch_groups) > DRAFTER_MAX_BRANCH_GROUPS:
                            drafter_branch_groups.pop(next(iter(drafter_branch_groups)))

                    def _start_primary(target_group: _DrafterBranchGroup, target_keys: list[Any]) -> None:
                        nonlocal primary_group, group_key, branch_mode
                        target_group.prompt_ids = list(raw_prompt)
                        target_group.primary_started = True
                        target_group.max_branches = max(target_group.max_branches, needed_branches)
                        primary_group = target_group
                        group_key = target_keys
                        comp_body["temperature"] = 0.0
                        comp_body["logprobs"] = DRAFTER_BRANCH_TOP_LOGPROBS
                        comp_body["return_token_ids"] = True
                        comp_body["return_tokens_as_token_ids"] = True
                        branch_mode = "primary"

                    if labelled_slot:
                        assert batch_branch_index is not None
                        own_group = _drop_if_failed(batch_scoped_key)
                        shared_group = _drop_if_failed(base_group_key)
                        if batch_branch_index == 0:
                            await _fail_unstarted_batch_placeholders(batch_group_id, exclude_key=batch_scoped_key)
                            if own_group is not None and not own_group.primary_started:
                                registered_keys = [batch_scoped_key]
                                if shared_group is None:
                                    drafter_branch_groups[base_group_key] = own_group
                                    registered_keys.append(base_group_key)
                                    _evict_group_overflow()
                                _start_primary(own_group, registered_keys)
                                await own_group.notify()
                            elif own_group is None:
                                new_group = _DrafterBranchGroup(
                                    created_at=now_mono,
                                    prompt_ids=list(raw_prompt),
                                    changed=asyncio.Condition(),
                                    primary_token_ids=[],
                                    branches=[],
                                    primary_batch_id=batch_group_id,
                                    max_branches=needed_branches,
                                    primary_started=True,
                                )
                                registered_keys = [batch_scoped_key]
                                drafter_branch_groups[batch_scoped_key] = new_group
                                if shared_group is None:
                                    drafter_branch_groups[base_group_key] = new_group
                                    registered_keys.append(base_group_key)
                                _evict_group_overflow()
                                _start_primary(new_group, registered_keys)
                            else:
                                # Duplicate slot 0 for a batch whose primary already started runs independently.
                                _release_prefill(False)
                                branch_mode = "independent"
                        else:
                            # Logical position k >= 1 always addresses alternative index k - 1 for matching content only.
                            target_idx = batch_branch_index - 1
                            _release_prefill(False)
                            wait_group = own_group
                            batch_mismatched = False
                            if wait_group is None:
                                if (
                                    shared_group is not None
                                    and shared_group.primary_started
                                    and (
                                        shared_group.primary_batch_id == batch_group_id
                                        or (shared_group.max_branches >= needed_branches and target_idx < shared_group.max_branches)
                                    )
                                ):
                                    wait_group = shared_group
                                elif any(
                                    g.primary_started and not g.failed and g.primary_batch_id == batch_group_id
                                    for g in drafter_branch_groups.values()
                                ):
                                    batch_mismatched = True
                                else:
                                    # Wait on this content-bound batch placeholder so arrival order cannot make slot > 0 become primary.
                                    wait_group = _DrafterBranchGroup(
                                        created_at=now_mono,
                                        prompt_ids=list(raw_prompt),
                                        changed=asyncio.Condition(),
                                        primary_token_ids=[],
                                        branches=[],
                                        primary_batch_id=batch_group_id,
                                        max_branches=needed_branches,
                                        primary_started=False,
                                    )
                                    drafter_branch_groups[batch_scoped_key] = wait_group
                                    _evict_group_overflow()
                            branch_entry: tuple[tuple[int, ...], str] | None = None
                            if wait_group is not None and not batch_mismatched:
                                now_wait = time.perf_counter()
                                arrival_deadline = now_wait + max(config.prewarm_wait_s, 0.0)
                                deadline = now_wait + config.fork_timeout_s
                                async with wait_group.changed:
                                    while target_idx >= len(wait_group.branches) and not wait_group.primary_done:
                                        now_loop = time.perf_counter()
                                        limit = deadline if wait_group.primary_started else min(deadline, arrival_deadline)
                                        remaining = limit - now_loop
                                        if remaining <= 0:
                                            if not wait_group.primary_started and not wait_group.primary_done:
                                                _remove_group_if_same(batch_scoped_key, wait_group)
                                                wait_group.failed = True
                                                wait_group.primary_done = True
                                                wait_group.changed.notify_all()
                                            break
                                        try:
                                            await asyncio.wait_for(wait_group.changed.wait(), timeout=remaining)
                                        except asyncio.TimeoutError:
                                            if not wait_group.primary_started and not wait_group.primary_done:
                                                _remove_group_if_same(batch_scoped_key, wait_group)
                                                wait_group.failed = True
                                                wait_group.primary_done = True
                                                wait_group.changed.notify_all()
                                            break
                                    if target_idx < len(wait_group.branches):
                                        branch_entry = wait_group.branches[target_idx]
                            if branch_entry is not None and wait_group is not None:
                                prefix_toks, _alt_text = branch_entry
                                comp_body["prompt"] = [*wait_group.prompt_ids, *prefix_toks]
                                comp_body["temperature"] = 0.0
                                _apply_close_stop()
                                branch_seed_text = tokenizer.decode(list(prefix_toks), skip_special_tokens=False)
                                branch_mode = f"branch_{target_idx}"
                            elif (
                                wait_group is not None
                                and not batch_mismatched
                                and wait_group.primary_done
                                and not wait_group.failed
                                and target_idx < wait_group.max_branches
                            ):
                                # Confirmed exhaustion within the covered branch limit (distinct from uncovered slots).
                                skip_mode = "skipped_empty" if not wait_group.branches else "skipped_exhausted"
                                async def empty_branch_stream():
                                    chat_id = f"chatcmpl-kv-{uuid.uuid4().hex[:CHAT_COMPLETION_ID_HEX_LENGTH]}"
                                    yield _sse_frame(chat_id, int(time.time()), kv_plan["model"], [{"index": 0, "delta": {}, "finish_reason": "stop"}])
                                    yield b"data: [DONE]\n\n"
                                    emit({
                                        "event": "drafter_kv_shared", "cache_mode": kv_plan["cache_mode"],
                                        "branch_mode": skip_mode,
                                        "branch_group": batch_group_id,
                                        "ttft_ms": None,
                                        "total_ms": round((time.perf_counter() - t_start) * 1000, 2), "calls": 0,
                                        "early_stop": True, "single_call": True,
                                    })
                                owned_by_stream = True
                                return StreamingResponse(empty_branch_stream(), status_code=200, media_type="text/event-stream")
                            # Uncovered slot (target_idx >= max_branches) or timed-out/failed primary falls through to independent.
                    else:
                        existing_group = _drop_if_failed(base_group_key)
                        if existing_group is None:
                            new_group = _DrafterBranchGroup(
                                created_at=now_mono,
                                prompt_ids=list(raw_prompt),
                                changed=asyncio.Condition(),
                                primary_token_ids=[],
                                branches=[],
                                primary_batch_id="",
                                max_branches=needed_branches,
                                primary_started=True,
                            )
                            drafter_branch_groups[base_group_key] = new_group
                            _evict_group_overflow()
                            _start_primary(new_group, [base_group_key])
                        else:
                            _release_prefill(False)
                            b_idx: int | None = None
                            branch_entry = None
                            deadline = time.perf_counter() + config.fork_timeout_s
                            async with existing_group.changed:
                                while existing_group.unlabelled_claimed >= len(existing_group.branches) and not existing_group.primary_done:
                                    remaining = deadline - time.perf_counter()
                                    if remaining <= 0:
                                        break
                                    try:
                                        await asyncio.wait_for(existing_group.changed.wait(), timeout=remaining)
                                    except asyncio.TimeoutError:
                                        break
                                if existing_group.unlabelled_claimed < len(existing_group.branches):
                                    b_idx = existing_group.unlabelled_claimed
                                    existing_group.unlabelled_claimed += 1
                                    branch_entry = existing_group.branches[b_idx]
                            if b_idx is not None and branch_entry is not None:
                                prefix_toks, _alt_text = branch_entry
                                comp_body["prompt"] = [*existing_group.prompt_ids, *prefix_toks]
                                comp_body["temperature"] = 0.0
                                _apply_close_stop()
                                branch_seed_text = tokenizer.decode(list(prefix_toks), skip_special_tokens=False)
                                branch_mode = f"branch_{b_idx}"
                            elif existing_group.primary_done and not existing_group.failed:
                                skip_mode = "skipped_empty" if not existing_group.branches else "skipped_exhausted"
                                async def empty_branch_stream():
                                    chat_id = f"chatcmpl-kv-{uuid.uuid4().hex[:CHAT_COMPLETION_ID_HEX_LENGTH]}"
                                    yield _sse_frame(chat_id, int(time.time()), kv_plan["model"], [{"index": 0, "delta": {}, "finish_reason": "stop"}])
                                    yield b"data: [DONE]\n\n"
                                    emit({
                                        "event": "drafter_kv_shared", "cache_mode": kv_plan["cache_mode"],
                                        "branch_mode": skip_mode,
                                        "ttft_ms": None,
                                        "total_ms": round((time.perf_counter() - t_start) * 1000, 2), "calls": 0,
                                        "early_stop": True, "single_call": True,
                                    })
                                owned_by_stream = True
                                return StreamingResponse(empty_branch_stream(), status_code=200, media_type="text/event-stream")

                comp_req = client.build_request(
                    "POST", OPENAI_API_PREFIX + "/completions",
                    headers={**headers, "content-type": "application/json"},
                    content=json_dumps_bytes(comp_body),
                )
                comp_resp = await client.send(comp_req, stream=True)
                if comp_resp.status_code != 200 and primary_group is not None:
                    resp_to_close = comp_resp
                    comp_resp = None
                    await resp_to_close.aclose()
                    for opt in ("logprobs", "return_token_ids", "return_tokens_as_token_ids"):
                        comp_body.pop(opt, None)
                    failed_group = primary_group
                    primary_group = None
                    _remove_group_if_same(group_key, failed_group)
                    await failed_group.fail()
                    branch_mode = "independent"
                    comp_req = client.build_request(
                        "POST", OPENAI_API_PREFIX + "/completions",
                        headers={**headers, "content-type": "application/json"},
                        content=json_dumps_bytes(comp_body),
                    )
                    comp_resp = await client.send(comp_req, stream=True)
                if comp_resp.status_code == 200:
                    comp_headers = {k: v for k, v in comp_resp.headers.items() if k.lower() not in HOP_BY_HOP_RESPONSE_HEADERS}
                    parser_registry = control_plane.fork_runner.parser_registry
                    stream_resp = comp_resp
                    stream_group = primary_group
                    stream_group_key = group_key
                    comp_resp = None
                    primary_group = None
                    kv_cleaned = False

                    async def _cleanup_kv_resources(warmed: bool = False, fail_primary: bool = True) -> None:
                        nonlocal kv_cleaned
                        if kv_cleaned:
                            return
                        kv_cleaned = True
                        if stream_group is not None and fail_primary:
                            _remove_group_if_same(stream_group_key, stream_group)
                            stream_group.failed = True
                            stream_group.primary_done = True
                            try:
                                await asyncio.shield(stream_group.fail())
                            except BaseException:
                                pass
                        _release_prefill(warmed)
                        try:
                            await asyncio.shield(stream_resp.aclose())
                        except BaseException:
                            pass

                    async def kv_chat_stream():
                        chat_id = f"chatcmpl-kv-{uuid.uuid4().hex[:CHAT_COMPLETION_ID_HEX_LENGTH]}"
                        created, plan_model = int(time.time()), kv_plan["model"]
                        first_at: float | None = None
                        emitted_calls, sent_role, last_usage, raw_text_parts, buf = 0, False, None, [], b""
                        trailing_after_call = ""
                        forced_unmatched_tail = ""
                        forced_prefix = bool(kv_plan.get("decoder_prefix"))
                        single_call = parsed_body.get("parallel_tool_calls") is False or branch_mode.startswith("branch_")
                        boundary, close_text, inner_prefix = (
                            kv_plan.get("boundary") or "",
                            kv_plan.get("close_text") or "",
                            kv_plan.get("inner_prefix") or "",
                        )
                        early_stop = False
                        early_branches = 0
                        primary_delivered = False
                        stream_completed = False
                        branch_limit = stream_group.max_branches if stream_group is not None else DRAFTER_MAX_BRANCHES
                        branch_selector = (
                            StreamingLogprobBranchSelector(decode_single_token, limit=branch_limit, close_text=close_text)
                            if stream_group is not None
                            else None
                        )
                        decoder = parser_registry.decoder(kv_plan["decoder_name"], initial_text=kv_plan["decoder_prefix"])

                        async def _emit_certified(certified: Sequence[tuple[int, int, str]]) -> None:
                            nonlocal early_branches
                            if stream_group is None or stream_group.primary_done or not certified:
                                return
                            for pos, alt_id, alt_text in certified:
                                prefix_toks = tuple([*stream_group.primary_token_ids[:pos], alt_id])
                                stream_group.branches.append((prefix_toks, alt_text))
                                early_branches += 1
                            stream_group.succeeded = bool(stream_group.branches)
                            await stream_group.notify()

                        async def _publish_branches() -> None:
                            if stream_group is None or stream_group.primary_done:
                                return
                            if branch_selector is not None and stream_group.primary_token_ids and not stream_group.failed:
                                for pos, alt_id, alt_text in branch_selector.finish():
                                    prefix_toks = tuple([*stream_group.primary_token_ids[:pos], alt_id])
                                    stream_group.branches.append((prefix_toks, alt_text))
                                stream_group.succeeded = bool(stream_group.branches)
                            else:
                                stream_group.failed = True
                            stream_group.primary_done = True
                            await stream_group.notify()

                        try:
                            if branch_seed_text:
                                raw_text_parts.append(branch_seed_text)
                                if seeded := decoder.feed(StreamChunk(text=branch_seed_text)):
                                    frames, emitted_calls, sent_role = _emit_tool_call_sse_frames(
                                        seeded, tools=kv_plan["tools"], format_name=kv_plan["format_name"],
                                        chat_id=chat_id, created=created, model_name=plan_model,
                                        start_index=emitted_calls, sent_role=sent_role,
                                    )
                                    for frame in frames:
                                        yield frame
                                    if single_call and emitted_calls >= 1:
                                        early_stop = True
                            if not early_stop:
                                async for chunk in stream_resp.aiter_raw():
                                    if first_at is None:
                                        first_at = time.perf_counter()
                                        _release_prefill(True)
                                    buf += chunk
                                    while (nl := buf.find(b"\n")) >= 0:
                                        line, buf = buf[:nl].strip(), buf[nl + 1 :]
                                        if not line.startswith(b"data:"):
                                            continue
                                        payload_bytes = line[5:].strip()
                                        if not payload_bytes or payload_bytes == b"[DONE]":
                                            continue
                                        try:
                                            obj = json_loads(payload_bytes)
                                        except Exception:
                                            continue
                                        if not isinstance(obj, dict):
                                            continue
                                        if obj.get("usage"):
                                            last_usage = obj["usage"]
                                        choices = obj.get("choices") or ()
                                        choice0 = choices[0] if choices and isinstance(choices[0], dict) else None
                                        if (
                                            choice0 is not None
                                            and stream_group is not None
                                            and not stream_group.primary_done
                                            and branch_selector is not None
                                            and not branch_selector.saturated
                                        ):
                                            tids = choice0.get("token_ids") or ()
                                            lp_obj = choice0.get("logprobs")
                                            if tids and isinstance(lp_obj, Mapping):
                                                tok_lps = lp_obj.get("token_logprobs") or ()
                                                top_lps = lp_obj.get("top_logprobs") or ()
                                                newly_certified: list[tuple[int, int, str]] = []
                                                for j, raw_tid in enumerate(tids):
                                                    tid = int(raw_tid)
                                                    stream_group.primary_token_ids.append(tid)
                                                    chosen_lp = float(tok_lps[j]) if j < len(tok_lps) and tok_lps[j] is not None else 0.0
                                                    alts_raw = top_lps[j] if j < len(top_lps) and isinstance(top_lps[j], Mapping) else {}
                                                    alt_map: dict[int, float] = {}
                                                    for k_str, v_lp in alts_raw.items():
                                                        if (
                                                            v_lp is not None
                                                            and (aid := parse_logprob_id(str(k_str))) is not None
                                                            and aid != tid
                                                        ):
                                                            alt_map[aid] = float(v_lp)
                                                    if cert := branch_selector.feed(tid, decode_single_token(tid), chosen_lp, alt_map):
                                                        newly_certified.extend(cert)
                                                        if branch_selector.saturated:
                                                            break
                                                if newly_certified:
                                                    await _emit_certified(newly_certified)
                                        if choice0 is not None and (txt := choice0.get("text") or ""):
                                            raw_text_parts.append(txt)
                                            if newly := decoder.feed(StreamChunk(text=txt)):
                                                frames, emitted_calls, sent_role = _emit_tool_call_sse_frames(
                                                    newly, tools=kv_plan["tools"], format_name=kv_plan["format_name"],
                                                    chat_id=chat_id, created=created, model_name=plan_model,
                                                    start_index=emitted_calls, sent_role=sent_role,
                                                )
                                                for frame in frames:
                                                    yield frame
                                                primary_delivered = True
                                                await _publish_branches()
                                                if single_call and emitted_calls >= 1:
                                                    early_stop = True
                                                    break
                                                last_raw = newly[-1].raw or ""
                                                dec_buf = getattr(decoder, "buffer", "")
                                                end_pos = dec_buf.rfind(last_raw) if (last_raw and dec_buf) else -1
                                                trailing_after_call = dec_buf[end_pos + len(last_raw) :] if end_pos >= 0 else ""
                                                forced_unmatched_tail = ""
                                            elif emitted_calls > 0:
                                                trailing_after_call += txt
                                                if _trailing_exited_tool_calls(trailing_after_call, boundary, close_text, inner_prefix):
                                                    early_stop = True
                                                    break
                                            elif forced_prefix and close_text:
                                                if forced_unmatched_tail:
                                                    forced_unmatched_tail += txt
                                                else:
                                                    dec_buf = getattr(decoder, "buffer", "")
                                                    close_pos = dec_buf.rfind(close_text) if dec_buf else -1
                                                    if close_pos >= 0:
                                                        forced_unmatched_tail = dec_buf[close_pos:]
                                                if forced_unmatched_tail and _trailing_exited_tool_calls(
                                                    forced_unmatched_tail, boundary, close_text, inner_prefix
                                                ):
                                                    early_stop = True
                                                    break
                                    if early_stop:
                                        break
                            if not early_stop and (tail := decoder.finish()):
                                frames, emitted_calls, sent_role = _emit_tool_call_sse_frames(
                                    tail, tools=kv_plan["tools"], format_name=kv_plan["format_name"],
                                    chat_id=chat_id, created=created, model_name=plan_model,
                                    start_index=emitted_calls, sent_role=sent_role,
                                )
                                for frame in frames:
                                    yield frame
                            if emitted_calls == 0 and (full_txt := "".join(raw_text_parts).strip()):
                                yield _sse_frame(chat_id, created, plan_model, [{"index": 0, "delta": {"role": "assistant", "content": full_txt}, "finish_reason": None}])
                            yield _sse_frame(chat_id, created, plan_model, [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if emitted_calls > 0 else "stop"}])
                            if last_usage is not None:
                                yield _sse_frame(chat_id, created, plan_model, [], usage=last_usage)
                            yield b"data: [DONE]\n\n"
                            stream_completed = True
                        finally:
                            fail_primary = stream_group is not None and not primary_delivered and not stream_completed
                            if fail_primary and stream_group is not None:
                                _remove_group_if_same(stream_group_key, stream_group)
                                stream_group.failed = True
                            try:
                                await asyncio.shield(_publish_branches())
                            except BaseException:
                                pass
                            await _cleanup_kv_resources(warmed=first_at is not None, fail_primary=fail_primary)
                            now = time.perf_counter()
                            emit({
                                "event": "drafter_kv_shared", "cache_mode": kv_plan["cache_mode"],
                                "branch_mode": branch_mode,
                                "ttft_ms": round((first_at - t_start) * 1000, 2) if first_at else None,
                                "total_ms": round((now - t_start) * 1000, 2), "calls": emitted_calls,
                                "early_stop": early_stop,
                                "single_call": single_call,
                                **({"early_branches": early_branches} if branch_mode == "primary" else {}),
                            })

                    owned_by_stream = True
                    try:
                        return _GuardedStreamingResponse(
                            kv_chat_stream(),
                            status_code=200,
                            headers=comp_headers,
                            media_type="text/event-stream",
                            on_cleanup=lambda: _cleanup_kv_resources(warmed=False, fail_primary=True),
                        )
                    except BaseException:
                        await _cleanup_kv_resources(warmed=False, fail_primary=True)
                        raise
                if primary_group is not None:
                    failed_group = primary_group
                    primary_group = None
                    _remove_group_if_same(group_key, failed_group)
                    await failed_group.fail()
                _release_prefill(False)
                if comp_resp is not None:
                    resp_to_close = comp_resp
                    comp_resp = None
                    await resp_to_close.aclose()
            except BaseException:
                if not owned_by_stream:
                    if primary_group is not None:
                        failed_group = primary_group
                        primary_group = None
                        _remove_group_if_same(group_key, failed_group)
                        failed_group.failed = True
                        failed_group.primary_done = True
                        try:
                            await asyncio.shield(failed_group.fail())
                        except BaseException:
                            pass
                    _release_prefill(False)
                    if comp_resp is not None:
                        resp_to_close = comp_resp
                        comp_resp = None
                        try:
                            await asyncio.shield(resp_to_close.aclose())
                        except BaseException:
                            pass
                raise

        if is_chat and req_id is not None and parsed_actor_body is not None:
            control_plane.register_actor_context(req_id, parsed_actor_body, wait_for_prefill=is_streaming_chat)
        upstream_req = client.build_request(
            request.method, f"{OPENAI_API_PREFIX}/{path}",
            params=request.query_params, headers=headers, content=forward_body,
        )
        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except BaseException:
            if is_chat and req_id is not None and is_streaming_chat:
                control_plane.mark_actor_stream_ended(req_id)
            raise
        resp_headers = {k: v for k, v in upstream_resp.headers.items() if k.lower() not in HOP_BY_HOP_RESPONSE_HEADERS}
        upstream_cleaned = False

        async def _cleanup_upstream() -> None:
            nonlocal upstream_cleaned
            if upstream_cleaned:
                return
            upstream_cleaned = True
            if is_streaming_chat and req_id is not None:
                control_plane.mark_actor_stream_ended(req_id)
            try:
                await asyncio.shield(upstream_resp.aclose())
            except BaseException:
                pass

        async def body_stream():
            first_chunk_at: float | None = None
            chunks, capture_tokens, prefill_signaled, got_prompt_ids, buf = 0, is_streaming_chat and req_id is not None, False, False, b""
            try:
                if not capture_tokens:
                    async for chunk in upstream_resp.aiter_raw():
                        if first_chunk_at is None:
                            first_chunk_at = time.perf_counter()
                        chunks += 1
                        yield chunk
                else:
                    assert req_id is not None
                    async for chunk in upstream_resp.aiter_raw():
                        if first_chunk_at is None:
                            first_chunk_at = time.perf_counter()
                        chunks += 1
                        buf += chunk
                        while (nl := buf.find(b"\n")) >= 0:
                            line, buf = buf[: nl + 1], buf[nl + 1 :]
                            if line.startswith(b"data:"):
                                payload_bytes = line[5:].strip()
                                if payload_bytes and payload_bytes != b"[DONE]":
                                    try:
                                        obj = json_loads(payload_bytes)
                                        if isinstance(obj, dict):
                                            if not got_prompt_ids and (p_ids := obj.get("prompt_token_ids")):
                                                p_text = obj.get("prompt_text")
                                                control_plane.register_actor_token_ids(
                                                    req_id, p_ids, prompt_text=p_text if isinstance(p_text, str) else None
                                                )
                                                got_prompt_ids = True
                                                prefill_signaled = True
                                                if injected_return_token_ids:
                                                    obj.pop("prompt_token_ids", None)
                                                    obj.pop("prompt_text", None)
                                                    line = b"data: " + json_dumps_bytes(obj) + b"\n"
                                            choices = obj.get("choices")
                                            choice0 = choices[0] if choices and isinstance(choices[0], dict) else None
                                            has_payload_output = False
                                            if choice0 is not None:
                                                if tids := choice0.get("token_ids"):
                                                    control_plane.append_actor_generated_token_ids(req_id, tids)
                                                    has_payload_output = True
                                                else:
                                                    delta = choice0.get("delta")
                                                    if isinstance(delta, dict) and any(
                                                        delta.get(k) for k in ("content", "reasoning_content", "reasoning", "reasoning_text", "tool_calls")
                                                    ):
                                                        has_payload_output = True
                                                if choice0.get("finish_reason") is not None:
                                                    has_payload_output = True
                                            if not prefill_signaled and (
                                                has_payload_output
                                                or (not injected_return_token_ids and not (parsed_body or {}).get("return_token_ids"))
                                            ):
                                                control_plane.mark_actor_prefill_ready(req_id)
                                                prefill_signaled = True
                                    except Exception:
                                        pass
                            yield line
                    if buf:
                        yield buf
            finally:
                await _cleanup_upstream()
                if is_chat:
                    now = time.perf_counter()
                    emit({
                        "event": "actor_chat_done", "request_id": req_id, "status": upstream_resp.status_code,
                        "ttft_ms": round((first_chunk_at - t_start) * 1000, 2) if first_chunk_at else None,
                        "total_ms": round((now - t_start) * 1000, 2), "chunks": chunks,
                    })

        try:
            return _GuardedStreamingResponse(
                body_stream(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=upstream_resp.headers.get("content-type"),
                on_cleanup=_cleanup_upstream,
            )
        except BaseException:
            await _cleanup_upstream()
            raise

    proxy_openai.__annotations__["request"] = Request
    app.add_api_route(OPENAI_API_PREFIX + "/{path:path}", proxy_openai, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    return app


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for running the unified self-speculation gateway."""
    import uvicorn

    parser = argparse.ArgumentParser(description="Unified OpenAI-compatible KV-shared gateway and self-speculation sidecar.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--upstream-url", "--vllm-url", dest="upstream_url", default=DEFAULT_UPSTREAM_URL)
    parser.add_argument("--host", default=DEFAULT_GATEWAY_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    parser.add_argument("--max-draft-tokens", type=int, default=DEFAULT_MAX_DRAFT_TOKENS)
    parser.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    parser.add_argument("--cache-policy", default="prefer")
    parser.add_argument("--prewarm-wait-s", type=float, default=DEFAULT_PREWARM_WAIT_S)
    parser.add_argument("--auth-token", default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--no-local-files-only", action="store_true")
    parser.add_argument("--no-kv-shared-drafter", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = GatewayConfig(
        model=args.model, upstream_url=args.upstream_url, max_context_tokens=args.max_context,
        max_draft_tokens=args.max_draft_tokens, max_candidates=args.max_candidates,
        cache_policy=args.cache_policy,
        prewarm_wait_s=args.prewarm_wait_s, auth_token=args.auth_token,
        local_files_only=not args.no_local_files_only, enable_kv_shared_drafter=not args.no_kv_shared_drafter,
    )
    app = create_gateway_app(config, on_event=make_jsonl_event_sink(args.log) if args.log is not None else None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


__all__ = [
    "DEFAULT_CONNECT_TIMEOUT_S", "DEFAULT_FEEDBACK_TIMEOUT_S", "DEFAULT_FORK_TIMEOUT_S",
    "DEFAULT_GATEWAY_HOST", "DEFAULT_GATEWAY_PORT", "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MAX_CONNECTIONS", "DEFAULT_MAX_CONTEXT_TOKENS", "DEFAULT_MAX_DRAFT_TOKENS",
    "DEFAULT_MAX_KEEPALIVE_CONNECTIONS", "DEFAULT_MAX_PROMPT_LENGTH_CACHE", "DEFAULT_POOL_TIMEOUT_S",
    "DEFAULT_PREWARM_WAIT_S", "DEFAULT_READ_TIMEOUT_S", "DEFAULT_UPSTREAM_URL",
    "DEFAULT_WRITE_TIMEOUT_S", "EventSink", "GatewayConfig",
    "build_special_tag_encoder", "create_gateway_app", "decompress_gzip_body", "main", "make_jsonl_event_sink",
]

if __name__ == "__main__":
    main()
