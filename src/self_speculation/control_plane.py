"""Structured control-plane primitives shared by agent and engine adapters."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .continuations import ContinuationPlanner, _active_envelope, _profile_envelope
from .decoding import ParserRegistry, default_parser_registry
from .drafts import (
    DraftBoundary,
    DraftBundle,
    DraftFeedback,
    DraftReceipt,
    DraftRequest,
    DraftTokenizer,
    DraftVerificationOutcome,
    ToolCallDraftBuilder,
    ToolCallFormatterRegistry,
    default_draft_boundary,
    default_tool_call_formatter_registry,
    format_tool_call_draft,
)
from .drafts.base import DraftBuildCache
from .drafts.formatters import tool_call_syntax
from .engines import (
    ForkCachePolicy,
    InferenceEngine,
    fit_request_to_context,
    validate_fork_cache,
    validate_request,
    verify_fork_cache,
)
from .forks import PrefixForkBuilder, PromptRenderer, render_fork_base
from .models import InferenceRequest, StreamChunk, StreamSnapshot, ToolCall, json_dumps_bytes, json_loads
from .protocols import (
    ProfileRegistry,
    ProfileResolution,
    ProfileResolutionError,
    default_profile_registry,
)


DEFAULT_FORK_MAX_TOKENS = 512
ACTOR_PROMPT_TAIL_TOKENS = 24
ACTOR_PROMPT_TAIL_CHARS = 192
CANDIDATE_ID_HASH_LENGTH = 16
MAX_CACHED_BOUNDARIES = 64
MAX_CACHED_TOKEN_SEQUENCES = 256
MAX_CACHED_TOKEN_TEXTS = 65536
DEFAULT_MAX_GENERATED_TOKENS = 131072
MAX_CACHED_ACTOR_PROMPTS = 32
MAX_INFLIGHT_ACTOR_REQUESTS = MAX_CACHED_ACTOR_PROMPTS * 4
INCREMENTAL_TOKENIZE_BACKOFF_TOKENS = 32
INCREMENTAL_TOKENIZE_CHARS_PER_TOKEN_ESTIMATE = 3
MAX_PREFIX_RING_PER_KEY = 4
FORK_BRANCH_TOP_LOGPROBS = 5
FORK_MAX_SECONDARY_BRANCHES = 2
GREEDY_ALT_MAX_LOGPROB = -math.log(2.0)
NON_ACTIONABLE_BRANCH_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>", "</tool_call>", "</function>")


def _lru_put(cache: dict[Any, Any], key: Any, value: Any, limit: int) -> None:
    cache.pop(key, None)
    cache[key] = value
    while len(cache) > limit:
        del cache[next(iter(cache))]


def _cancel_tasks(tasks: Iterable[asyncio.Task[Any]]) -> None:
    for task in tuple(tasks):
        if not task.done():
            task.cancel()


class ControlRequestClosedError(RuntimeError):
    """A late control update targeted a request that was already cleared."""


def _positive_integer(value: Any, *, field: str, fallback: int) -> int:
    if value is None:
        return fallback
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{field} must be an integer") from error
    if result <= 0:
        raise ValueError(f"{field} must be positive")
    return result


def _array(value: Any, *, field: str) -> tuple[Any, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return tuple(value)


def _action_identity(value: Any, *, candidate_id: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("candidate.action_identity must be an object")
    try:
        version = int(value.get("version", 1))
    except (TypeError, ValueError) as error:
        raise ValueError("candidate.action_identity.version must be an integer") from error
    predicted = str(value.get("predicted_action_id") or "").strip()
    execution = str(value.get("execution_action_id") or "").strip()
    projected = value.get("projected")
    if version != 1:
        raise ValueError("candidate.action_identity.version must be 1")
    if not predicted or not execution:
        raise ValueError("candidate.action_identity action IDs must not be empty")
    if predicted != candidate_id:
        raise ValueError("candidate.id must equal its predicted_action_id")
    if not isinstance(projected, bool) or projected != (predicted != execution):
        raise ValueError("candidate.action_identity projection flag is invalid or inconsistent")
    return {"version": version, "predicted_action_id": predicted, "execution_action_id": execution, "projected": projected}


@dataclass(slots=True)
class CandidateBundleBuilder:
    """Turn ranked concrete tool calls into target-tokenizer draft choices."""

    tokenizer: DraftTokenizer
    max_candidates: int = 64
    max_draft_tokens: int = 28
    default_format: str = "tagged_json"
    profile_registry: ProfileRegistry = field(default_factory=default_profile_registry)
    formatter_registry: ToolCallFormatterRegistry = field(
        default_factory=default_tool_call_formatter_registry
    )
    max_cached_drafts: int = 512
    draft_cache: DraftBuildCache = field(default_factory=lambda: DraftBuildCache(max_entries=512, max_boundaries=MAX_CACHED_BOUNDARIES))

    def __post_init__(self) -> None:
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        if self.max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")
        if not self.default_format.strip():
            raise ValueError("default_format must not be empty")
        if self.max_cached_drafts < 0:
            raise ValueError("max_cached_drafts must be non-negative")
        self.draft_cache.max_entries = self.max_cached_drafts

    async def build(self, payload: Mapping[str, Any]) -> DraftBundle:
        request_id = _payload_request_id(payload)
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("candidates must be a non-empty array")
        if len(raw_candidates) > self.max_candidates:
            raise ValueError(f"candidates exceeds the server limit of {self.max_candidates}")

        max_draft_tokens = min(
            _positive_integer(payload.get("max_draft_tokens"), field="max_draft_tokens", fallback=self.max_draft_tokens),
            self.max_draft_tokens,
        )
        model_payload = payload.get("model") or {}
        if not isinstance(model_payload, Mapping):
            raise ValueError("model must be an object")
        requested_profile, profile_was_supplied = _requested_profile(payload)
        resolution, format_name = _resolve_protocol(
            self.profile_registry, profile=requested_profile,
            model_name=str(model_payload.get("id") or "").strip() or None,
            format_name=payload.get("format"), chat_template=_chat_template(payload),
            default_format=self.default_format,
        )
        if not format_name:
            raise ValueError("format must not be empty")
        if resolution is not None and not resolution.profile.capabilities.d3:
            raise ValueError(f"tool-call profile {resolution.profile.profile_id!r} does not declare D3 support")

        boundary_val = payload.get("boundary")
        boundary_text = str(boundary_val) if boundary_val is not None else None
        if boundary_text == "":
            raise ValueError("boundary must not be empty")
        if boundary_text is not None and resolution is not None and profile_was_supplied and boundary_text != resolution.profile.boundary_text:
            raise ValueError(f"boundary must match the selected tool-call profile: expected {resolution.profile.boundary_text!r}")
        prompt_token_count = int(payload["prompt_token_count"]) if payload.get("prompt_token_count") is not None else None
        resolved_boundary = boundary_text if boundary_text is not None else (resolution.profile.boundary_text if resolution else None)
        builder = ToolCallDraftBuilder(
            formatter=self.formatter_registry.formatter(format_name) if resolution is not None else format_tool_call_draft,
            tokenizer=self.tokenizer,
            boundary_resolver=(
                (lambda _: DraftBoundary(text=resolved_boundary))
                if resolved_boundary is not None else default_draft_boundary
            ),
            max_draft_tokens=max_draft_tokens,
            build_cache=self.draft_cache,
            cache_scope=(format_name, resolved_boundary, resolution is not None),
        )
        profile_map = resolution.to_mapping() if resolution is not None else None
        drafts: list[DraftRequest] = []
        for index, raw in enumerate(raw_candidates):
            if not isinstance(raw, Mapping):
                raise ValueError("every candidate must be an object")
            raw_call = raw.get("tool_call")
            if not isinstance(raw_call, Mapping):
                raise ValueError("candidate.tool_call must be an object")
            name = str(raw_call.get("name") or "").strip()
            if not name:
                raise ValueError("candidate.tool_call.name must not be empty")
            candidate_id = str(raw.get("id") or index)
            action_identity = _action_identity(raw.get("action_identity"), candidate_id=candidate_id)
            score = raw.get("score") or {}
            if not isinstance(score, Mapping):
                raise ValueError("candidate.score must be an object")
            call = ToolCall(name=name, arguments=raw_call.get("arguments", {}), index=0, format=format_name)
            metadata: dict[str, Any] = {
                "candidate_id": candidate_id,
                "candidate_index": index,
                "sources": _array(raw.get("sources"), field="candidate.sources"),
                "provenance": _array(raw.get("provenance"), field="candidate.provenance"),
                "score": dict(score),
            }
            if profile_map is not None:
                metadata["profile"] = profile_map
            if action_identity is not None:
                metadata["action_identity"] = action_identity

            draft = await builder.build_for_request(
                (call,), request_id=request_id, prompt_token_count=prompt_token_count, metadata=metadata
            )
            drafts.append(draft)
        return DraftBundle(
            request_id=request_id, drafts=tuple(drafts),
            metadata={"version": payload.get("version", 1), "model": dict(model_payload), **({"profile": profile_map} if profile_map else {})},
        )


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, Mapping):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            return next((t for c in choices if (t := _schema_type(c)) and t != "null"), None)
    if "properties" in schema:
        return "object"
    return "array" if "items" in schema else None


def _coerce_xml_value(raw: Any, schema: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    kind = _schema_type(schema)
    if kind is None or kind == "string":
        return raw
    try:
        value = json_loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return int(value) if isinstance(value, float) and value.is_integer() else raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    expected = {"boolean": bool, "object": dict, "array": list}.get(kind)
    if expected is not None:
        return value if isinstance(value, expected) else raw
    return None if kind == "null" and value is None else raw


def _coerce_tool_call_arguments(
    calls: list[ToolCall],
    tools: tuple[Mapping[str, Any], ...],
    *,
    format_name: str,
) -> tuple[ToolCall, ...]:
    schemas: dict[str, Mapping[str, Any]] = {}
    if format_name in ("qwen_xml", "qwen4_xml") and tools:
        for tool in tools:
            if not isinstance(tool, Mapping):
                continue
            fn = tool.get("function") if tool.get("type") == "function" else tool
            if not isinstance(fn, Mapping):
                continue
            name = str(fn.get("name") or "").strip()
            props = fn.get("parameters", {}).get("properties") if isinstance(fn.get("parameters"), Mapping) else None
            if name and isinstance(props, Mapping):
                schemas[name] = props
    return tuple(
        ToolCall(
            name=call.name,
            arguments=(
                {k: _coerce_xml_value(v, props.get(k)) for k, v in call.arguments.items()}
                if (props := schemas.get(call.name)) and isinstance(call.arguments, Mapping)
                else call.arguments
            ),
            call_id=call.call_id,
            index=call.index,
            format=format_name,
            raw=call.raw,
        )
        for call in calls
    )


@dataclass(slots=True)
class _ActorBoundaryState:
    """Single incremental reasoning/tool-boundary state shared across all fork consumers for one Actor stream."""

    rules_key: tuple[
        tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
        tuple[tuple[int, ...], ...],
        bool,
    ]
    envelope_seqs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    boundary_seqs: tuple[tuple[int, ...], ...]
    max_marker_len: int
    cursor: int = 0
    scanned: int = 0
    active_close: tuple[int, ...] | None = None
    active_open_end: int = -1
    last_close_end: int = -1
    last_close_seq: tuple[int, ...] | None = None
    tool_boundary_pos: int = -1
    tool_boundary_seq: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class _ForkPrefixVersion:
    """Immutable snapshot of the exact Actor token prefix copied by one fork attempt."""

    token_count: int
    active_close: tuple[int, ...] | None
    active_open_end: int
    last_close_end: int
    tool_boundary_pos: int

    @property
    def envelope_key(self) -> tuple[tuple[int, ...] | None, int, int]:
        return (self.active_close, self.active_open_end, self.last_close_end)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "token_count": self.token_count,
            "in_reasoning": self.active_close is not None,
            "active_close": list(self.active_close) if self.active_close is not None else None,
            "active_open_end": self.active_open_end,
            "last_close_end": self.last_close_end,
            "tool_boundary_pos": self.tool_boundary_pos,
        }

    @classmethod
    def from_mapping(cls, raw: Any) -> "_ForkPrefixVersion | None":
        if not isinstance(raw, Mapping):
            return None
        tc = raw.get("token_count")
        ao = raw.get("active_open_end")
        lc = raw.get("last_close_end")
        tb = raw.get("tool_boundary_pos")
        ac = raw.get("active_close")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (tc, ao, lc, tb)):
            return None
        active_close = tuple(int(t) for t in ac) if isinstance(ac, (list, tuple)) else None
        return cls(
            token_count=tc,
            active_close=active_close,
            active_open_end=ao,
            last_close_end=lc,
            tool_boundary_pos=tb,
        )


class _ForkYieldedError(Exception):
    """Internal signal: a pre-close fork yielded immediately upon Actor reasoning close."""

    def __init__(self, prefix: _ForkPrefixVersion | None) -> None:
        super().__init__("self-speculation pre-close fork yielded to reasoning close")
        self.prefix = prefix


class _ForkEmptyError(ValueError):
    """ValueError carrying the exact immutable prefix consumed before an empty fork."""

    def __init__(self, message: str, prefix: _ForkPrefixVersion | None) -> None:
        super().__init__(message)
        self.prefix = prefix


@dataclass(slots=True)
class _ActorCacheEntry:
    request: InferenceRequest | None = None
    prompt_ids: list[int] | None = None
    prompt_text: str | None = None
    generated_ids: list[int] = field(default_factory=list)
    prefill_ready: bool = False
    stream_ended: bool = False
    prewarm_event: asyncio.Event | None = None
    token_event: asyncio.Event | None = None
    rendered_bases: dict[str, tuple[InferenceRequest, Any, str]] = field(default_factory=dict)
    boundary_state: _ActorBoundaryState | None = None
    boundary_waiters: set[asyncio.Event] = field(default_factory=set)


@dataclass(slots=True)
class SnapshotForkRunner:
    """Run one D1 fork from an externally captured Actor stream snapshot."""

    engine: InferenceEngine
    tokenizer: DraftTokenizer
    prompt_renderer: PromptRenderer | None = None
    default_format: str = "tagged_json"
    max_draft_tokens: int = 28
    cache_policy: ForkCachePolicy = "required"
    continuation_planner: ContinuationPlanner = field(default_factory=ContinuationPlanner)
    profile_registry: ProfileRegistry = field(default_factory=default_profile_registry)
    parser_registry: ParserRegistry = field(default_factory=default_parser_registry)
    formatter_registry: ToolCallFormatterRegistry = field(
        default_factory=default_tool_call_formatter_registry
    )
    prompt_renderers: Mapping[str, PromptRenderer] = field(default_factory=dict)
    prompt_token_id_renderer: Any = None
    token_decoder: Any = None
    max_cached_bases: int = 256
    prewarm_wait_s: float = 0.0
    draft_cache: DraftBuildCache | None = None
    _actors: dict[str, _ActorCacheEntry] = field(default_factory=dict, init=False, repr=False)
    _token_seq_cache: dict[str, tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)
    _token_text_cache: dict[int, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")
        if self.max_cached_bases < 0:
            raise ValueError("max_cached_bases must be non-negative")
        if self.prewarm_wait_s < 0:
            raise ValueError("prewarm_wait_s must be non-negative")
        validate_fork_cache(self.engine, self.cache_policy)

    def _touch_actor(self, request_id: str) -> _ActorCacheEntry:
        entry = self._actors.pop(request_id, None) or _ActorCacheEntry()
        self._actors[request_id] = entry
        while len(self._actors) > self.max_cached_bases:
            oldest = self._actors.pop(next(iter(self._actors)))
            oldest.stream_ended = True
            if oldest.prewarm_event is not None:
                oldest.prewarm_event.set()
            if oldest.token_event is not None:
                oldest.token_event.set()
            self._wake_boundaries(oldest)
        return entry

    def _wake_prewarm(self, entry: _ActorCacheEntry) -> None:
        entry.prefill_ready = True
        if entry.prewarm_event is not None:
            entry.prewarm_event.set()
            entry.prewarm_event = None

    def _wake_tokens(self, entry: _ActorCacheEntry) -> None:
        if entry.token_event is not None:
            entry.token_event.set()
            entry.token_event = None

    @staticmethod
    def _wake_boundaries(entry: _ActorCacheEntry) -> None:
        for waiter in tuple(entry.boundary_waiters):
            waiter.set()

    def register_actor_context(
        self, request_id: str, provider_payload: Mapping[str, Any], *, wait_for_prefill: bool = False
    ) -> bool:
        normalized = str(request_id or "").strip()
        if self.max_cached_bases <= 0 or not normalized or not isinstance(provider_payload, Mapping):
            return False
        entry = self._touch_actor(normalized)
        entry.request = _actor_request(normalized, {}, {"provider_payload": provider_payload})
        if not wait_for_prefill or entry.prompt_ids is not None:
            self._wake_prewarm(entry)
        return True

    def register_actor_token_ids(
        self, request_id: str, prompt_token_ids: Sequence[int], *, prompt_text: str | None = None
    ) -> bool:
        normalized = str(request_id or "").strip()
        if self.max_cached_bases <= 0 or not normalized or not prompt_token_ids:
            return False
        entry = self._touch_actor(normalized)
        entry.prompt_ids = [int(token) for token in prompt_token_ids]
        if prompt_text is not None:
            entry.prompt_text = str(prompt_text)
        if entry.boundary_state is not None:
            entry.boundary_state = None
        self._wake_prewarm(entry)
        return True

    def append_actor_generated_token_ids(self, request_id: str, token_ids: Sequence[int]) -> bool:
        normalized = str(request_id or "").strip()
        if self.max_cached_bases <= 0 or not normalized or not token_ids:
            return False
        entry = self._actors.get(normalized)
        if entry is None or (entry.prompt_ids is None and entry.request is None):
            return False
        cap = self.engine.capabilities.max_context_tokens or DEFAULT_MAX_GENERATED_TOKENS
        if len(entry.generated_ids) < cap:
            entry.generated_ids.extend(int(t) for t in token_ids[: cap - len(entry.generated_ids)])
        if entry.boundary_state is not None:
            self._advance_boundary_state(entry, entry.boundary_state)
        self._wake_prewarm(entry)
        self._wake_tokens(entry)
        return True

    def mark_actor_prefill_ready(self, request_id: str) -> None:
        if self.max_cached_bases > 0 and (normalized := str(request_id or "").strip()):
            if (entry := self._actors.get(normalized)) is not None:
                self._wake_prewarm(entry)

    def mark_actor_stream_ended(self, request_id: str) -> None:
        if self.max_cached_bases > 0 and (normalized := str(request_id or "").strip()):
            if (entry := self._actors.get(normalized)) is not None:
                entry.stream_ended = True
                self._wake_prewarm(entry)
                self._wake_tokens(entry)
                self._wake_boundaries(entry)

    def evict_cached_base(self, request_id: str) -> None:
        entry = self._actors.pop(request_id, None)
        if entry is not None:
            entry.stream_ended = True
            if entry.prewarm_event is not None:
                entry.prewarm_event.set()
                entry.prewarm_event = None
            self._wake_tokens(entry)
            self._wake_boundaries(entry)

    def actor_token_count(self, request_id: str) -> int:
        entry = self._actors.get(request_id)
        return len(entry.generated_ids) if entry is not None else 0

    async def reasoning_envelope_sequences(
        self,
    ) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
        pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for env in self.continuation_planner.envelopes:
            if env.open and env.close:
                open_ids = await self._cached_tokenize(env.open)
                close_ids = await self._cached_tokenize(env.close)
                pair = (open_ids, close_ids)
                if open_ids and close_ids and pair not in pairs:
                    pairs.append(pair)
        return tuple(pairs)

    async def reasoning_close_sequences(self) -> tuple[tuple[int, ...], ...]:
        seqs: list[tuple[int, ...]] = []
        for env in self.continuation_planner.envelopes:
            if env.close:
                ids = await self._cached_tokenize(env.close)
                if ids and ids not in seqs:
                    seqs.append(ids)
        return tuple(seqs)

    def _initial_active_close(
        self,
        entry: _ActorCacheEntry,
        envelope_seqs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    ) -> tuple[int, ...] | None:
        if entry.prompt_text is not None:
            env = _active_envelope(entry.prompt_text, "", self.continuation_planner.envelopes)
            if env is not None:
                return self._token_seq_cache.get(env.close) or None
            return None
        if entry.prompt_ids:
            tail = entry.prompt_ids[-ACTOR_PROMPT_TAIL_TOKENS:]
            best_pos = -1
            active_close: tuple[int, ...] | None = None
            for open_ids, close_ids in envelope_seqs:
                o_pos = _find_subsequence(tail, open_ids, 0)
                if o_pos >= 0 and _find_subsequence(tail, close_ids, o_pos + len(open_ids)) < 0 and o_pos > best_pos:
                    best_pos = o_pos
                    active_close = close_ids
            return active_close
        return None

    @staticmethod
    def _advance_boundary_state(entry: _ActorCacheEntry, state: _ActorBoundaryState) -> None:
        if state.tool_boundary_pos >= 0:
            state.scanned = len(entry.generated_ids)
            return
        gen = entry.generated_ids
        total = len(gen)
        if total <= state.scanned:
            return
        prev_close = state.last_close_end
        prev_bpos = state.tool_boundary_pos
        pos = state.cursor
        while pos < total:
            if state.active_close is not None:
                c_pos = _find_subsequence(gen, state.active_close, pos)
                if c_pos < 0:
                    state.cursor = max(pos, total - len(state.active_close) + 1)
                    break
                state.last_close_end = c_pos + len(state.active_close)
                state.last_close_seq = state.active_close
                state.active_close = None
                state.active_open_end = -1
                pos = state.last_close_end
                state.cursor = pos
                continue
            b_pos = -1
            b_seq: tuple[int, ...] | None = None
            for seq in state.boundary_seqs:
                found = _find_subsequence(gen, seq, pos)
                if found >= 0 and (b_pos < 0 or found < b_pos):
                    b_pos = found
                    b_seq = seq
            o_pos = -1
            o_len = 0
            o_close: tuple[int, ...] | None = None
            for open_ids, close_ids in state.envelope_seqs:
                found = _find_subsequence(gen, open_ids, pos)
                if found >= 0 and (o_pos < 0 or found < o_pos):
                    o_pos = found
                    o_len = len(open_ids)
                    o_close = close_ids
            if b_pos >= 0 and (o_pos < 0 or b_pos < o_pos):
                state.tool_boundary_pos = b_pos
                state.tool_boundary_seq = b_seq
                state.cursor = b_pos
                break
            if o_pos >= 0:
                state.active_close = o_close
                state.active_open_end = o_pos + o_len
                pos = o_pos + o_len
                state.cursor = pos
                continue
            state.cursor = max(pos, total - state.max_marker_len + 1)
            break
        state.scanned = total
        if state.last_close_end > prev_close or (prev_bpos < 0 <= state.tool_boundary_pos):
            SnapshotForkRunner._wake_boundaries(entry)

    def ensure_actor_boundary_state(
        self,
        request_id: str,
        envelope_seqs: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
        boundary_seqs: Sequence[Sequence[int]],
    ) -> _ActorBoundaryState | None:
        """Return the single incremental boundary state for an Actor stream, re-initializing if rules change."""
        entry = self._actors.get(request_id)
        if entry is None:
            return None
        norm_env = tuple((tuple(o), tuple(c)) for o, c in envelope_seqs if o and c)
        norm_bnd = tuple(tuple(s) for s in boundary_seqs if s)
        rules_key = (norm_env, norm_bnd, entry.prompt_text is not None)
        state = entry.boundary_state
        if state is None or state.rules_key != rules_key:
            max_len = max(
                (
                    len(seq)
                    for seq in (
                        *norm_bnd,
                        *(o for o, _ in norm_env),
                        *(c for _, c in norm_env),
                    )
                ),
                default=1,
            )
            initial_active = self._initial_active_close(entry, norm_env)
            state = _ActorBoundaryState(
                rules_key=rules_key,
                envelope_seqs=norm_env,
                boundary_seqs=norm_bnd,
                max_marker_len=max_len,
                active_close=initial_active,
                active_open_end=0 if initial_active is not None else -1,
            )
            entry.boundary_state = state
        self._advance_boundary_state(entry, state)
        return state

    def current_prefix_version(
        self,
        request_id: str,
        envelope_seqs: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
        boundary_seqs: Sequence[Sequence[int]],
    ) -> _ForkPrefixVersion | None:
        entry = self._actors.get(request_id)
        if entry is None:
            return None
        bstate = self.ensure_actor_boundary_state(request_id, envelope_seqs, boundary_seqs)
        return _ForkPrefixVersion(
            token_count=len(entry.generated_ids),
            active_close=bstate.active_close if bstate is not None else None,
            active_open_end=bstate.active_open_end if bstate is not None else -1,
            last_close_end=bstate.last_close_end if bstate is not None else -1,
            tool_boundary_pos=bstate.tool_boundary_pos if bstate is not None else -1,
        )

    def has_exact_prompt_ids(self, request_id: str) -> bool:
        entry = self._actors.get(request_id)
        return entry is not None and bool(entry.prompt_ids)

    def is_actor_ready(self, request_id: str) -> bool:
        entry = self._actors.get(request_id)
        return entry is not None and not entry.stream_ended and entry.request is not None and entry.prefill_ready

    async def tool_boundary_sequences(self, payload: Mapping[str, Any]) -> tuple[tuple[int, ...], ...]:
        options = payload.get("options") if isinstance(payload.get("options"), Mapping) else {}
        model_payload = payload.get("model") if isinstance(payload.get("model"), Mapping) else {}
        requested_profile, _ = _requested_profile(options)
        resolution, format_name = _resolve_protocol(
            self.profile_registry,
            profile=requested_profile,
            model_name=str(model_payload.get("id") or "").strip() or None,
            format_name=options.get("draft_format"),
            chat_template=_chat_template(payload),
            default_format=self.default_format,
        )
        boundary = (
            resolution.profile.boundary_text
            if resolution is not None
            else (tool_call_syntax(format_name).open if format_name else "")
        )
        if not boundary:
            return ()
        ids = await self._cached_tokenize(boundary)
        return (ids,) if ids else ()

    async def wait_for_actor_tokens(
        self,
        request_id: str,
        min_len: int | None,
        timeout_s: float | None = None,
        *,
        wake_on_sequences: Sequence[Sequence[int]] = (),
        wake_from: int = 0,
    ) -> int | None:
        """Wait until the Actor has prefill_ready and either > min_len tokens or a wake sequence, or ends."""
        if self.max_cached_bases <= 0:
            return None
        deadline = None if timeout_s is None else (time.perf_counter() + max(0.0, timeout_s))
        entry = self._actors.get(request_id) or self._touch_actor(request_id)
        scan_from = max(0, wake_from)
        while True:
            if self._actors.get(request_id) is not entry or entry.stream_ended:
                return None
            if entry.request is not None and entry.prefill_ready:
                cur_len = len(entry.generated_ids)
                if min_len is not None and cur_len > min_len:
                    return cur_len
                if wake_on_sequences and cur_len > scan_from:
                    if any(
                        _find_subsequence(entry.generated_ids, seq, max(0, scan_from - len(seq) + 1)) >= 0
                        for seq in wake_on_sequences
                    ):
                        return cur_len
                    scan_from = cur_len
            # prewarm_wait_s bounds waiting for Actor prefill registration; once streaming, wait for tokens/sequences or stream end.
            remaining = None if (deadline is None or (entry.request is not None and entry.prefill_ready)) else (deadline - time.perf_counter())
            if remaining is not None and remaining <= 0:
                return None
            event = entry.token_event or asyncio.Event()
            entry.token_event = event
            try:
                if remaining is None:
                    await event.wait()
                else:
                    await asyncio.wait_for(event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return None
            finally:
                if entry.token_event is event and not event.is_set():
                    entry.token_event = None

    async def _wait_for_prewarmed_context(self, request_id: str, timeout_s: float) -> None:
        if timeout_s <= 0 or self.max_cached_bases <= 0:
            return
        entry = self._actors.get(request_id)
        if entry is not None and entry.request is not None and entry.prefill_ready:
            return
        entry = entry or self._touch_actor(request_id)
        event = entry.prewarm_event or asyncio.Event()
        entry.prewarm_event = event
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            pass
        finally:
            if entry.prewarm_event is event and not event.is_set():
                entry.prewarm_event = None

    async def _cached_tokenize(self, text: str) -> tuple[int, ...]:
        if not text:
            return ()
        if (cached := self._token_seq_cache.get(text)) is not None:
            return cached
        encoded = self.tokenizer(text)
        if inspect.isawaitable(encoded):
            encoded = await encoded
        result = tuple(int(item) for item in encoded)
        if len(self._token_seq_cache) < MAX_CACHED_TOKEN_SEQUENCES:
            self._token_seq_cache[text] = result
        return result

    def _resolve_actor_request(self, request_id: str, payload: Mapping[str, Any], context: Mapping[str, Any]) -> InferenceRequest:
        entry = self._actors.get(request_id)
        if not context and entry is not None and entry.request is not None:
            return entry.request
        actor_request = _actor_request(request_id, payload, context)
        if self.max_cached_bases > 0:
            entry = self._touch_actor(request_id)
            entry.request = actor_request
            entry.prefill_ready = True
        return actor_request

    async def _render_base_cached(
        self, actor_request: InferenceRequest, *, renderer: PromptRenderer | None, renderer_key: str
    ) -> str:
        if actor_request.prompt is not None or self.max_cached_bases == 0:
            return await render_fork_base(actor_request, prompt_renderer=renderer)
        entry = self._actors.get(actor_request.request_id)
        if entry is not None and entry.prompt_text is not None:
            return entry.prompt_text
        cached = entry.rendered_bases.get(renderer_key) if entry is not None else None
        signature = (actor_request.model, actor_request.messages, actor_request.tools)
        if cached is not None and (cached[0] is actor_request or cached[1] == signature):
            return cached[2]
        base_prompt = await render_fork_base(actor_request, prompt_renderer=renderer)
        self._touch_actor(actor_request.request_id).rendered_bases[renderer_key] = (actor_request, signature, base_prompt)
        return base_prompt

    async def run(
        self,
        payload: Mapping[str, Any],
        *,
        on_tool_call: Callable[[ToolCall], None] | None = None,
        on_tool_call_event: Callable[[ToolCall, str, int], None] | None = None,
        on_first_draft: Callable[[DraftRequest], None] | None = None,
        on_secondary_draft: Callable[[DraftRequest], None] | None = None,
        on_secondary_task: Callable[[asyncio.Task[tuple[DraftRequest, ...]]], None] | None = None,
    ) -> DraftRequest:
        fork_started_at = time.perf_counter()
        request_id = _payload_request_id(payload)
        context = payload.get("context") or {}
        snapshot_payload = payload.get("snapshot")
        options = payload.get("options") or {}
        if not isinstance(context, Mapping):
            raise ValueError("context must be an object")
        if not isinstance(snapshot_payload, Mapping):
            raise ValueError("snapshot must be an object")
        if not isinstance(options, Mapping):
            raise ValueError("options must be an object")

        prefill_wait_ms = 0.0
        entry = self._actors.get(request_id)
        if not context and (entry is None or entry.request is None or not entry.prefill_ready):
            wait_s = self.prewarm_wait_s
            raw_wait_ms = options.get("prewarm_wait_ms")
            if isinstance(raw_wait_ms, (int, float)) and not isinstance(raw_wait_ms, bool) and raw_wait_ms > 0:
                wait_s = max(wait_s, float(raw_wait_ms) / 1000.0)
            if wait_s > 0:
                wait_t0 = time.perf_counter()
                await self._wait_for_prewarmed_context(request_id, wait_s)
                prefill_wait_ms = (time.perf_counter() - wait_t0) * 1000

        build_started_at = time.perf_counter()
        actor_request = self._resolve_actor_request(request_id, payload, context)
        snapshot = StreamSnapshot(
            generated_text=str(snapshot_payload.get("generated_text") or ""),
            content=str(snapshot_payload.get("content") or ""),
            reasoning=str(snapshot_payload.get("reasoning") or ""),
            chunk_count=int(snapshot_payload.get("chunk_count") or 0),
            output_chunk_count=int(snapshot_payload.get("output_chunk_count") or 0),
            token_count=int(snapshot_payload.get("token_count") or 0),
        )
        probe_attempt = _positive_integer(snapshot_payload.get("attempt"), field="snapshot.attempt", fallback=1)
        requested_profile, _ = _requested_profile(options)
        resolution, format_name = _resolve_protocol(
            self.profile_registry, profile=requested_profile, model_name=actor_request.model,
            format_name=options.get("draft_format"), chat_template=_chat_template(payload),
            default_format=self.default_format,
        )
        if not format_name:
            raise ValueError("draft_format must not be empty")
        if resolution is not None and not (resolution.profile.capabilities.d1 and resolution.profile.capabilities.d3):
            raise ValueError(f"tool-call profile {resolution.profile.profile_id!r} does not support the D1-to-D3 fork path")
        forced_prefix_val = options.get("forced_prefix")
        forced_prefix = str(forced_prefix_val) if forced_prefix_val is not None else None
        max_tokens = _positive_integer(options.get("max_tokens"), field="max_tokens", fallback=DEFAULT_FORK_MAX_TOKENS)
        temperature = float(options.get("temperature", 0.0))
        if temperature < 0:
            raise ValueError("temperature must be non-negative")

        profile_renderer = self.prompt_renderers.get(resolution.profile.prompt_renderer) if resolution is not None else None
        if (
            actor_request.prompt is None
            and resolution is not None
            and resolution.profile.prompt_renderer not in {"configured_tools", "native_tools"}
            and profile_renderer is None
        ):
            raise ValueError(f"tool-call profile {resolution.profile.profile_id!r} requires prompt renderer {resolution.profile.prompt_renderer!r}")

        entry = self._actors.get(request_id)
        actor_prompt_ids = entry.prompt_ids if (entry is not None and actor_request.prompt is None) else None
        if actor_prompt_ids is not None and entry is not None and self.token_decoder is not None:
            if entry.prompt_text is not None:
                base_prompt = entry.prompt_text
            else:
                decoded_tail = self.token_decoder(actor_prompt_ids[-ACTOR_PROMPT_TAIL_TOKENS:])
                if inspect.isawaitable(decoded_tail):
                    decoded_tail = await decoded_tail
                base_prompt = entry.prompt_text = str(decoded_tail or "")
        else:
            renderer_key = resolution.profile.prompt_renderer if (resolution is not None and profile_renderer is not None) else "__default__"
            base_prompt = await self._render_base_cached(
                actor_request, renderer=profile_renderer or self.prompt_renderer, renderer_key=renderer_key
            )

        continuation = self.continuation_planner.plan(
            base_prompt, snapshot, tool_format=format_name, forced_prefix=forced_prefix,
            profile=resolution.profile if resolution is not None else None,
        )
        raw_stop = options.get("stop")
        stop_sequences = tuple(str(item) for item in raw_stop if str(item)) if isinstance(raw_stop, (list, tuple)) else ()
        raw_max_calls = options.get("max_calls")
        max_calls = _positive_integer(raw_max_calls, field="max_calls", fallback=0) if raw_max_calls is not None else None
        extra: dict[str, Any] = {}
        close_text = resolution.profile.close_text if resolution is not None else tool_call_syntax(continuation.tool_format).close
        if (close_text or continuation.boundary) and self.engine.capabilities.stop_str_in_output:
            extra.setdefault("skip_special_tokens", False)
        if max_calls == 1 and not stop_sequences and close_text and self.engine.capabilities.stop_str_in_output:
            stop_sequences = (close_text,)
            extra.setdefault("include_stop_str_in_output", True)

        effective_max_draft_tokens = min(
            _positive_integer(options.get("max_draft_tokens"), field="max_draft_tokens", fallback=self.max_draft_tokens),
            self.max_draft_tokens,
        )
        used_exact_token_ids = False
        boundary_ids: tuple[int, ...] = ()
        call_close_ids: tuple[int, ...] = ()
        fork_tc_ids: list[int] = []
        track_tc_prefix = False
        envelope_seqs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()
        boundary_seqs: tuple[tuple[int, ...], ...] = ()
        copied_prefix: _ForkPrefixVersion | None = None
        if actor_prompt_ids is not None and entry is not None:
            envelope_seqs = await self.reasoning_envelope_sequences()
            boundary_ids = await self._cached_tokenize(continuation.boundary)
            boundary_seqs = (boundary_ids,) if boundary_ids else ()
            call_close_ids = await self._cached_tokenize(close_text) if close_text else ()
            if max_calls == 1 and len(call_close_ids) == 1 and "stop_token_ids" not in extra:
                extra["stop_token_ids"] = [call_close_ids[0]]
            gen_ids = list(entry.generated_ids)
            bstate = self.ensure_actor_boundary_state(request_id, envelope_seqs, boundary_seqs)
            copied_prefix = _ForkPrefixVersion(
                token_count=len(gen_ids),
                active_close=bstate.active_close if bstate is not None else None,
                active_open_end=bstate.active_open_end if bstate is not None else -1,
                last_close_end=bstate.last_close_end if bstate is not None else -1,
                tool_boundary_pos=bstate.tool_boundary_pos if bstate is not None else -1,
            )
            if copied_prefix.tool_boundary_pos >= 0:
                raise ControlRequestClosedError("self-speculation fork superseded by actor tool call")
            if bstate is not None and bstate.active_close is not None:
                if continuation.reasoning_format is not None:
                    suffix_text = continuation.forced_suffix
                else:
                    matched_env = next(
                        (e for e in self.continuation_planner.envelopes if self._token_seq_cache.get(e.close) == bstate.active_close),
                        None,
                    )
                    if matched_env is not None:
                        profiled_env = _profile_envelope(matched_env, resolution.profile if resolution is not None else None)
                        suffix_text = f"{profiled_env.exit('')}{continuation.decoder_prefix}"
                    else:
                        suffix_text = continuation.forced_suffix
            elif bstate is not None and bstate.last_close_end >= 0:
                missing_trailing = ""
                close_trailing = continuation.close_trailing
                if not close_trailing and bstate.last_close_seq is not None:
                    matched_env = next(
                        (e for e in self.continuation_planner.envelopes if self._token_seq_cache.get(e.close) == bstate.last_close_seq),
                        None,
                    )
                    if matched_env is not None:
                        profiled_env = _profile_envelope(matched_env, resolution.profile if resolution is not None else None)
                        close_trailing = profiled_env.trailing
                if close_trailing:
                    post_close_ids = gen_ids[bstate.last_close_end :]
                    if not post_close_ids:
                        missing_trailing = close_trailing
                    elif len(post_close_ids) <= len(close_trailing) and self.token_decoder is not None:
                        decoded_post = self.token_decoder(post_close_ids)
                        if inspect.isawaitable(decoded_post):
                            decoded_post = await decoded_post
                        post_text = str(decoded_post or "")
                        if close_trailing.startswith(post_text):
                            missing_trailing = close_trailing[len(post_text) :]
                suffix_text = missing_trailing + continuation.decoder_prefix
            else:
                suffix_text = continuation.forced_suffix
            suffix_ids = await self._cached_tokenize(suffix_text)
            if boundary_ids:
                b_idx = _find_subsequence(suffix_ids, boundary_ids)
                if b_idx >= 0:
                    fork_tc_ids = list(suffix_ids[b_idx + len(boundary_ids) :])
                    track_tc_prefix = True
            base_prompt_token_ids = [*actor_prompt_ids, *gen_ids, *suffix_ids]
            extra["prompt_token_ids"] = base_prompt_token_ids
            used_exact_token_ids = True
        elif self.prompt_token_id_renderer is not None:
            base_prompt_token_ids = []
            rendered_ids = self.prompt_token_id_renderer(
                actor_request, continuation.observed_text, continuation.forced_suffix
            )
            if asyncio.iscoroutine(rendered_ids):
                rendered_ids = await rendered_ids
            if rendered_ids is not None:
                extra["prompt_token_ids"] = (
                    rendered_ids if isinstance(rendered_ids, list) else [int(t) for t in rendered_ids]
                )
        else:
            base_prompt_token_ids = []

        collect_logprobs = (
            used_exact_token_ids
            and self.engine.capabilities.logprobs
            and self.token_decoder is not None
            and temperature == 0.0
            and (on_tool_call is not None or on_tool_call_event is not None)
        )
        if collect_logprobs:
            extra.setdefault("logprobs", FORK_BRANCH_TOP_LOGPROBS)
            extra.setdefault("return_token_ids", True)
            extra.setdefault("return_tokens_as_token_ids", True)

        fork_request = await PrefixForkBuilder(
            forced_prefix=continuation.forced_suffix,
            base_prompt=base_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop_sequences,
            extra=extra,
        ).build(actor_request, replace(snapshot, generated_text=continuation.observed_text))
        fork_request, context_budget = await fit_request_to_context(self.engine, fork_request)
        validate_request(self.engine, fork_request)
        fork_built_at = time.perf_counter()

        decoder_name = str(options.get("decoder") or "auto").strip()
        if decoder_name == "auto" and resolution is not None:
            decoder_name = resolution.profile.parser
        decoder = self.parser_registry.decoder(decoder_name, initial_text=continuation.decoder_prefix)
        boundary_text = str(options.get("draft_boundary") or continuation.boundary)
        if boundary_text != continuation.boundary:
            raise ValueError(f"draft_boundary must match the selected tool-call format: expected {continuation.boundary!r}")
        profile_map = resolution.to_mapping() if resolution is not None else None
        draft_builder: ToolCallDraftBuilder | None = None

        async def _get_draft_builder() -> ToolCallDraftBuilder:
            nonlocal draft_builder
            if draft_builder is None:
                draft_boundary_ids = boundary_ids if boundary_ids else await self._cached_tokenize(boundary_text)
                draft_builder = ToolCallDraftBuilder(
                    formatter=self.formatter_registry.formatter(format_name) if resolution is not None else format_tool_call_draft,
                    tokenizer=self._cached_tokenize,
                    boundary_resolver=lambda _: DraftBoundary(text=boundary_text, token_ids=draft_boundary_ids),
                    max_draft_tokens=effective_max_draft_tokens,
                    build_cache=self.draft_cache,
                    cache_scope=(format_name, boundary_text, resolution is not None),
                )
            return draft_builder

        early_draft_emitted = False
        inner_prefix = (
            continuation.decoder_prefix[len(continuation.boundary) :].lstrip()
            if continuation.boundary and continuation.decoder_prefix.startswith(continuation.boundary)
            else ""
        )

        iterator = self.engine.stream(fork_request).__aiter__()
        decoded: list[ToolCall] = []
        first_chunk_ms: float | None = None
        output_chunks = 0
        decoded_tokens = 0
        trailing_after_call = ""
        unmatched_close_tail = ""
        stopped_early = False
        stream_finished = False
        cache_read_tokens = 0
        reported_prompt_tokens: int | None = None
        primary_token_ids: list[int] = []
        token_text_cache = self._token_text_cache
        emitted_call_sigs: set[bytes] = set()
        secondary_tasks: list[asyncio.Task[tuple[tuple[ToolCall, ...], str] | None]] = []
        secondary_finalized = False

        def _calls_sig(items: Sequence[ToolCall]) -> bytes:
            try:
                return json_dumps_bytes([(c.name, c.arguments) for c in items], sort_keys=True)
            except (TypeError, ValueError):
                return json.dumps(
                    [(c.name, c.arguments) for c in items],
                    ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=repr,
                ).encode("utf-8")

        async def _decode_ids(ids: Sequence[int]) -> str:
            if not ids or self.token_decoder is None:
                return ""
            out = self.token_decoder(list(ids))
            if inspect.isawaitable(out):
                out = await out
            return str(out or "")

        def _cache_token_text(tid: int, text: str) -> str:
            if len(token_text_cache) >= MAX_CACHED_TOKEN_TEXTS and tid not in token_text_cache:
                token_text_cache.clear()
            token_text_cache[tid] = text
            return text

        def _decode_single_sync(tid: int) -> str:
            if (cached := token_text_cache.get(tid)) is not None:
                return cached
            if self.token_decoder is None:
                return ""
            out = self.token_decoder([tid])
            if inspect.isawaitable(out):
                return ""
            return _cache_token_text(tid, str(out or ""))

        branch_selector = (
            StreamingLogprobBranchSelector(
                _decode_single_sync,
                limit=FORK_MAX_SECONDARY_BRANCHES,
                close_text=close_text,
            )
            if collect_logprobs
            else None
        )
        decoder_is_async = inspect.iscoroutinefunction(self.token_decoder) or inspect.iscoroutinefunction(
            getattr(self.token_decoder, "__call__", None)
        )

        def _actor_tool_boundary() -> tuple[int, tuple[int, ...] | None]:
            if not boundary_seqs:
                return (-1, None)
            state = self.ensure_actor_boundary_state(request_id, envelope_seqs, boundary_seqs)
            if state is None:
                return (-1, None)
            return (state.tool_boundary_pos, state.tool_boundary_seq)

        def _actor_closed_since_snapshot() -> bool:
            if copied_prefix is None or (copied_prefix.active_close is None and copied_prefix.last_close_end >= 0):
                return False
            state = self.ensure_actor_boundary_state(request_id, envelope_seqs, boundary_seqs)
            return state is not None and state.active_close is None and state.last_close_end > copied_prefix.last_close_end

        async def _run_one_secondary_branch(
            branch_idx: int,
            prefix_toks: list[int],
        ) -> tuple[tuple[ToolCall, ...], str] | None:
            if _actor_tool_boundary()[0] >= 0 or _actor_closed_since_snapshot() or self._actors.get(request_id) is None:
                return None
            try:
                branch_seed_text = await _decode_ids(prefix_toks)
                branch_extra: dict[str, Any] = {"prompt_token_ids": [*base_prompt_token_ids, *prefix_toks]}
                if self.engine.capabilities.stop_str_in_output and (close_text or continuation.boundary):
                    branch_extra["skip_special_tokens"] = False
                if len(call_close_ids) == 1:
                    branch_extra["stop_token_ids"] = [call_close_ids[0]]
                elif close_text and self.engine.capabilities.stop_str_in_output:
                    branch_extra["include_stop_str_in_output"] = True
                branch_stop = (
                    (close_text,)
                    if (close_text and self.engine.capabilities.stop_str_in_output and len(call_close_ids) != 1)
                    else stop_sequences
                )
                branch_req = InferenceRequest(
                    prompt=base_prompt + continuation.observed_text + continuation.forced_suffix + branch_seed_text,
                    model=actor_request.model,
                    request_id=f"{fork_request.request_id}:b{branch_idx}",
                    parent_request_id=request_id,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    stop=branch_stop,
                    extra=branch_extra,
                )
                branch_decoder = self.parser_registry.decoder(decoder_name, initial_text=continuation.decoder_prefix)
                branch_decoded: list[ToolCall] = list(branch_decoder.feed(StreamChunk(text=branch_seed_text)))
                if not branch_decoded:
                    branch_iter = self.engine.stream(branch_req).__aiter__()
                    try:
                        async for bchunk in branch_iter:
                            if self._actors.get(request_id) is None or _actor_tool_boundary()[0] >= 0 or _actor_closed_since_snapshot():
                                break
                            if b_newly := branch_decoder.feed(bchunk):
                                branch_decoded.extend(b_newly)
                                break
                        if (
                            not branch_decoded
                            and _actor_tool_boundary()[0] < 0
                            and not _actor_closed_since_snapshot()
                            and self._actors.get(request_id) is not None
                        ):
                            branch_decoded.extend(branch_decoder.finish())
                    finally:
                        bclose = getattr(branch_iter, "aclose", None)
                        if bclose is not None:
                            await bclose()
                if not branch_decoded:
                    return None
                branch_calls = _coerce_tool_call_arguments(branch_decoded[:1], actor_request.tools, format_name=format_name)
                if on_tool_call_event is not None:
                    on_tool_call_event(branch_calls[0], f"b{branch_idx}", 0)
                elif on_tool_call is not None:
                    branch_sig = _calls_sig(branch_calls)
                    if branch_sig in emitted_call_sigs:
                        return None
                    emitted_call_sigs.add(branch_sig)
                    on_tool_call(branch_calls[0])
                return branch_calls, branch_req.request_id
            except (ControlRequestClosedError, asyncio.CancelledError, Exception):
                return None

        def _launch_secondary_branches(branches: Sequence[tuple[int, int, str]]) -> None:
            if (
                not branches
                or not base_prompt_token_ids
                or _actor_tool_boundary()[0] >= 0
                or self._actors.get(request_id) is None
            ):
                return
            for pos, alt_id, _alt_text in branches:
                if len(secondary_tasks) >= FORK_MAX_SECONDARY_BRANCHES:
                    break
                branch_idx = len(secondary_tasks)
                prefix_toks = [*primary_token_ids[:pos], alt_id]
                secondary_tasks.append(
                    asyncio.create_task(
                        _run_one_secondary_branch(branch_idx, prefix_toks)
                    )
                )

        def _finalize_secondary_branches(first_coerced: Sequence[ToolCall]) -> None:
            nonlocal secondary_finalized
            if first_coerced:
                emitted_call_sigs.add(_calls_sig(first_coerced[:1]))
            if secondary_finalized or branch_selector is None:
                return
            secondary_finalized = True
            _launch_secondary_branches(branch_selector.finish(competitive_only=True))

        async def _cancel_secondary_tasks() -> None:
            pending = [t for t in secondary_tasks if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        boundary_entry = self._actors.get(request_id) if used_exact_token_ids else None
        close_yield_event: asyncio.Event | None = None
        if (
            boundary_entry is not None
            and copied_prefix is not None
            and (copied_prefix.active_close is not None or copied_prefix.last_close_end < 0)
        ):
            close_yield_event = asyncio.Event()
            boundary_entry.boundary_waiters.add(close_yield_event)

        try:
            while True:
                if close_yield_event is not None and _actor_closed_since_snapshot():
                    if decoded:
                        stopped_early = True
                        break
                    raise _ForkYieldedError(copied_prefix)
                next_chunk_task = asyncio.create_task(iterator.__anext__())
                if close_yield_event is not None:
                    wait_yield_task = asyncio.create_task(close_yield_event.wait())
                    try:
                        done, _ = await asyncio.wait(
                            (next_chunk_task, wait_yield_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        if not wait_yield_task.done():
                            wait_yield_task.cancel()
                            await asyncio.gather(wait_yield_task, return_exceptions=True)
                    if next_chunk_task not in done:
                        if _actor_closed_since_snapshot():
                            next_chunk_task.cancel()
                            await asyncio.gather(next_chunk_task, return_exceptions=True)
                            if decoded:
                                stopped_early = True
                                break
                            raise _ForkYieldedError(copied_prefix)
                        close_yield_event.clear()
                try:
                    chunk = await next_chunk_task
                except StopAsyncIteration:
                    break
                if track_tc_prefix and chunk.token_ids:
                    fork_tc_ids.extend(chunk.token_ids)
                closed_now = used_exact_token_ids and _actor_closed_since_snapshot()
                if (
                    not closed_now
                    and branch_selector is not None
                    and not branch_selector.saturated
                    and not decoded
                    and chunk.token_ids
                    and chunk.logprobs
                ):
                    for j, raw_tid in enumerate(chunk.token_ids):
                        tid = int(raw_tid)
                        primary_token_ids.append(tid)
                        tok_lp = chunk.logprobs[j] if j < len(chunk.logprobs) else None
                        chosen_lp = float(tok_lp.logprob) if (tok_lp is not None and tok_lp.logprob is not None) else 0.0
                        alt_map: dict[int, float] = {}
                        if tok_lp is not None and tok_lp.top_logprobs:
                            for k_str, v_lp in tok_lp.top_logprobs.items():
                                if v_lp is None:
                                    continue
                                aid = parse_logprob_token_id(str(k_str))
                                if aid is None:
                                    enc = await self._cached_tokenize(str(k_str))
                                    if len(enc) == 1:
                                        aid = int(enc[0])
                                if aid is not None and aid != tid:
                                    alt_map[aid] = float(v_lp)
                                    if decoder_is_async and aid not in token_text_cache:
                                        _cache_token_text(aid, await _decode_ids((aid,)))
                        if decoder_is_async:
                            tok_txt = token_text_cache.get(tid)
                            if tok_txt is None:
                                tok_txt = _cache_token_text(tid, await _decode_ids((tid,)))
                        else:
                            tok_txt = _decode_single_sync(tid)
                        if certified := branch_selector.feed(tid, tok_txt, chosen_lp, alt_map):
                            _launch_secondary_branches(certified)
                            if branch_selector.saturated:
                                break
                if used_exact_token_ids:
                    live_entry = self._actors.get(request_id)
                    if live_entry is None:
                        if decoded:
                            stopped_early = True
                            break
                        raise ControlRequestClosedError(f"self-speculation request {request_id!r} closed")
                    live_bpos, live_bseq = _actor_tool_boundary()
                    if live_bpos >= 0:
                        if not track_tc_prefix or not live_bseq:
                            superseded = True
                        else:
                            actor_tc_tail = live_entry.generated_ids[live_bpos + len(live_bseq) :]
                            common = min(len(actor_tc_tail), len(fork_tc_ids))
                            superseded = (
                                (bool(call_close_ids) and _find_subsequence(actor_tc_tail, call_close_ids) >= 0)
                                or (common > 0 and fork_tc_ids[:common] != actor_tc_tail[:common])
                                or (len(actor_tc_tail) > len(fork_tc_ids))
                            )
                        if superseded:
                            if decoded:
                                stopped_early = True
                                break
                            raise ControlRequestClosedError("self-speculation fork superseded by actor tool call")
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - fork_built_at) * 1000
                output_chunks += int(chunk.has_output)
                chunk_tokens = max(len(chunk.token_ids), int(chunk.has_output))
                decoded_tokens += chunk_tokens
                if chunk.finish_reason is not None:
                    stream_finished = True
                cache_read_tokens = max(cache_read_tokens, int(chunk.usage.get("cache_read_tokens", 0)))
                if chunk.usage.get("prompt_tokens") is not None:
                    reported_prompt_tokens = int(chunk.usage["prompt_tokens"])
                newly_decoded = decoder.feed(chunk)
                if newly_decoded:
                    start_pos = len(decoded)
                    decoded.extend(newly_decoded)
                    coerced_batch = _coerce_tool_call_arguments(
                        newly_decoded, actor_request.tools, format_name=format_name
                    )
                    if on_tool_call_event is not None:
                        for offset, coerced in enumerate(coerced_batch):
                            on_tool_call_event(coerced, "primary", start_pos + offset)
                    elif on_tool_call is not None:
                        for coerced in coerced_batch:
                            sig = _calls_sig((coerced,))
                            if sig not in emitted_call_sigs:
                                emitted_call_sigs.add(sig)
                                on_tool_call(coerced)
                    if (
                        on_first_draft is not None
                        and not early_draft_emitted
                        and (self.cache_policy != "required" or cache_read_tokens > 0)
                    ):
                        early_draft_emitted = True
                        early_sig = _calls_sig(coerced_batch)
                        early_cid = "self:" + hashlib.sha256(early_sig).hexdigest()[:CANDIDATE_ID_HASH_LENGTH]
                        early_draft = await (await _get_draft_builder()).build_for_request(
                            coerced_batch,
                            request_id=request_id,
                            metadata={
                                "candidate_id": early_cid,
                                "candidate_index": "self",
                                "sources": ("self-speculation",),
                                "fork_request_id": fork_request.request_id,
                                "origin_attempt": probe_attempt,
                                "branch": "primary",
                                **({"profile": profile_map} if profile_map is not None else {}),
                            },
                        )
                        on_first_draft(early_draft)
                    if not closed_now:
                        _finalize_secondary_branches(coerced_batch)
                    last_raw = newly_decoded[-1].raw or ""
                    buf = getattr(decoder, "buffer", "")
                    end_pos = buf.rfind(last_raw) if (last_raw and buf) else -1
                    trailing_after_call = buf[end_pos + len(last_raw) :] if end_pos >= 0 else ""
                    unmatched_close_tail = ""
                elif decoded:
                    trailing_after_call += chunk.text
                elif close_text and not stream_finished:
                    if unmatched_close_tail:
                        unmatched_close_tail += chunk.text
                    else:
                        buf = getattr(decoder, "buffer", "")
                        close_pos = buf.rfind(close_text) if buf else -1
                        if close_pos >= 0:
                            unmatched_close_tail = buf[close_pos:]
                    if unmatched_close_tail and _trailing_exited_tool_calls(
                        unmatched_close_tail, continuation.boundary, close_text, inner_prefix
                    ):
                        stopped_early = True
                        break
                if closed_now:
                    if decoded:
                        stopped_early = True
                        break
                    raise _ForkYieldedError(copied_prefix)
                if decoded and (self.cache_policy != "required" or cache_read_tokens > 0):
                    if (
                        stream_finished
                        or (max_calls is not None and len(decoded) >= max_calls)
                        or decoded_tokens >= max_tokens
                        or _trailing_exited_tool_calls(
                            trailing_after_call, continuation.boundary, close_text, inner_prefix
                        )
                    ):
                        stopped_early = not stream_finished
                        break
            if not stopped_early:
                tail_decoded = decoder.finish()
                if tail_decoded:
                    decoded.extend(tail_decoded)
                    coerced_tail = _coerce_tool_call_arguments(
                        tail_decoded, actor_request.tools, format_name=format_name
                    )
                    if on_tool_call_event is not None:
                        start_pos = len(decoded) - len(tail_decoded)
                        for offset, coerced in enumerate(coerced_tail):
                            on_tool_call_event(coerced, "primary", start_pos + offset)
                    elif on_tool_call is not None:
                        for coerced in coerced_tail:
                            sig = _calls_sig((coerced,))
                            if sig not in emitted_call_sigs:
                                emitted_call_sigs.add(sig)
                                on_tool_call(coerced)
                    if not (used_exact_token_ids and _actor_closed_since_snapshot()):
                        _finalize_secondary_branches(coerced_tail)
        except BaseException:
            await _cancel_secondary_tasks()
            raise
        finally:
            if boundary_entry is not None and close_yield_event is not None:
                boundary_entry.boundary_waiters.discard(close_yield_event)
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()

        if not decoded:
            await _cancel_secondary_tasks()
            raise _ForkEmptyError("self-speculation fork produced no complete tool call", copied_prefix)
        cache_evidence = verify_fork_cache(
            self.engine, self.cache_policy, reused_tokens=cache_read_tokens,
            prompt_tokens=context_budget.prompt_tokens if context_budget is not None else reported_prompt_tokens,
        )
        calls = _coerce_tool_call_arguments(decoded, actor_request.tools, format_name=format_name)
        active_draft_builder = await _get_draft_builder()
        raw_sig = _calls_sig(calls)
        candidate_id = "self:" + hashlib.sha256(raw_sig).hexdigest()[:CANDIDATE_ID_HASH_LENGTH]
        fork_completed_at = time.perf_counter()
        fork_meta: dict[str, Any] = {
            "prefill_wait_ms": prefill_wait_ms,
            "build_ms": (fork_built_at - build_started_at) * 1000,
            "decode_ms": (fork_completed_at - fork_built_at) * 1000,
            "total_ms": (fork_completed_at - fork_started_at) * 1000,
            "first_chunk_ms": first_chunk_ms,
            "output_chunks": output_chunks,
            "decoded_tokens": decoded_tokens,
            "exact_token_ids": used_exact_token_ids,
            "cache": cache_evidence.to_mapping(),
            "probe": {
                "attempt": probe_attempt,
                "snapshot_tokens": snapshot.token_count,
                "snapshot_output_chunks": snapshot.output_chunk_count,
                "after_tokens": self.actor_token_count(request_id),
                **({"prefix": copied_prefix.to_mapping()} if copied_prefix is not None else {}),
            },
            "continuation": {
                "tool_format": continuation.tool_format,
                "tool_prefix": continuation.decoder_prefix,
                "reasoning_format": continuation.reasoning_format,
                "reconstructed_transition": continuation.reconstructed_transition,
            },
        }
        if profile_map is not None:
            fork_meta["profile"] = profile_map
        if context_budget is not None:
            fork_meta["context_budget"] = {
                "prompt_tokens": context_budget.prompt_tokens,
                "max_context_tokens": context_budget.max_context_tokens,
                "max_output_tokens": context_budget.max_output_tokens,
            }
        primary_draft = await active_draft_builder.build_for_request(
            calls,
            request_id=request_id,
            metadata={
                "candidate_id": candidate_id,
                "candidate_index": "self",
                "sources": ("self-speculation",),
                "fork_request_id": fork_request.request_id,
                "origin_attempt": probe_attempt,
                "branch": "primary",
                **({"profile": profile_map} if profile_map is not None else {}),
                "fork": fork_meta,
            },
        )
        if secondary_tasks:
            active_tasks = list(secondary_tasks)

            async def _collect_secondary_drafts() -> tuple[DraftRequest, ...]:
                try:
                    raw_results = await asyncio.gather(*active_tasks, return_exceptions=True)
                except BaseException:
                    for t in active_tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*active_tasks, return_exceptions=True)
                    raise
                seen_sigs = {raw_sig}
                drafts: list[DraftRequest] = []
                for branch_idx, item in enumerate(raw_results):
                    if not isinstance(item, tuple):
                        continue
                    branch_calls, branch_req_id = item
                    branch_sig = _calls_sig(branch_calls)
                    if branch_sig in seen_sigs:
                        continue
                    seen_sigs.add(branch_sig)
                    b_cid = f"self:b{branch_idx}:" + hashlib.sha256(branch_sig).hexdigest()[:CANDIDATE_ID_HASH_LENGTH]
                    drafts.append(
                        await active_draft_builder.build_for_request(
                            branch_calls,
                            request_id=request_id,
                            metadata={
                                "candidate_id": b_cid,
                                "candidate_index": f"self_b{branch_idx}",
                                "sources": ("self-speculation",),
                                "fork_request_id": branch_req_id,
                                "origin_attempt": probe_attempt,
                                "branch": f"b{branch_idx}",
                                **({"profile": profile_map} if profile_map is not None else {}),
                            },
                        )
                    )
                return tuple(drafts)

            if on_secondary_task is not None:
                on_secondary_task(asyncio.create_task(_collect_secondary_drafts()))
            else:
                sec_drafts = await _collect_secondary_drafts()
                if on_secondary_draft is not None:
                    for sec_draft in sec_drafts:
                        on_secondary_draft(sec_draft)
                if sec_drafts:
                    fork_meta["branch_calls"] = len(sec_drafts)
        return primary_draft


def _find_subsequence(haystack: Sequence[int], needle: Sequence[int], start: int = 0) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    first, width, limit = needle[0], len(needle), len(haystack) - len(needle) + 1
    needle_list = list(needle)
    hay_list = haystack if isinstance(haystack, list) else list(haystack)
    idx = max(0, start)
    while idx < limit:
        try:
            pos = hay_list.index(first, idx, limit)
        except ValueError:
            return -1
        if hay_list[pos : pos + width] == needle_list:
            return pos
        idx = pos + 1
    return -1


def _trailing_exited_tool_calls(
    trailing: str,
    boundary: str,
    close_text: str | None = None,
    inner_prefix: str | None = None,
) -> bool:
    """True when text after a completed call leaves a tagged tool-call envelope."""
    if not trailing or not (boundary.startswith("<") and ">" in boundary):
        return False
    rest = trailing.lstrip()
    if not rest:
        return False
    closing = close_text or ("</tool_call>" if boundary == "<tool_call>" else "")
    closed = False
    if closing:
        if rest.startswith(closing):
            closed = True
            rest = rest[len(closing) :].lstrip()
            if not rest:
                return False
        elif closing.startswith(rest):
            return False
    if not closed and inner_prefix and (rest.startswith(inner_prefix) or inner_prefix.startswith(rest)):
        return False
    return not (rest.startswith(boundary) or boundary.startswith(rest))


def _resolve_protocol(
    registry: ProfileRegistry,
    *,
    profile: Any,
    model_name: str | None,
    format_name: Any,
    chat_template: str | None,
    default_format: str,
) -> tuple[ProfileResolution | None, str]:
    profile_was_supplied = profile is not None
    requested_profile = str(profile or "auto").strip().lower()
    raw_format = str(format_name).strip().lower() if format_name is not None else None
    if format_name is not None and not raw_format:
        raise ValueError("tool-call format must not be empty")
    requested_format = None if raw_format == "auto" else raw_format
    try:
        resolution = registry.resolve(
            requested_profile,
            model_name=model_name,
            format_name=requested_format,
            chat_template=chat_template,
        )
        return resolution, resolution.profile.formatter
    except ProfileResolutionError:
        if requested_profile != "auto":
            raise
        if profile_was_supplied:
            raise ProfileResolutionError(
                "tool-call profile 'auto' could not be inferred from model or "
                "chat-template metadata; set actor_profile explicitly"
            )
        if requested_format:
            return None, requested_format
    fallback = default_format.strip().lower()
    try:
        resolution = registry.resolve(format_name=fallback)
        return resolution, resolution.profile.formatter
    except ProfileResolutionError:
        return None, fallback


def _requested_profile(payload: Mapping[str, Any]) -> tuple[str | None, bool]:
    for field_name in ("actor_profile", "profile"):
        if field_name in payload:
            value = payload[field_name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            return value, True
    return None, False


def _chat_template(payload: Mapping[str, Any]) -> str | None:
    for container in (
        payload.get("model"),
        (payload.get("context") or {}).get("provider_payload")
        if isinstance(payload.get("context"), Mapping)
        else None,
    ):
        if isinstance(container, Mapping):
            value = container.get("chat_template")
            if value is not None and str(value).strip():
                return str(value)
    return None


@dataclass(slots=True)
class _ControlState:
    external: DraftBundle | None = None
    self_draft: DraftRequest | None = None
    self_secondary_drafts: tuple[DraftRequest, ...] = ()
    closed: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active_forks: set[asyncio.Task[DraftRequest]] = field(default_factory=set)
    superseded_forks: set[asyncio.Task[DraftRequest]] = field(default_factory=set)
    secondary_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    state_version: int = 0
    submitted_version: int = 0
    last_submitted_key: tuple[Any, ...] | None = None
    last_submitted_receipt: DraftReceipt | None = None
    pending_write: (
        tuple[
            int,
            DraftBundle,
            tuple[Any, ...],
            bool,
            int,
            list[tuple[asyncio.Future[DraftReceipt], frozenset[Any]]],
        ]
        | None
    ) = None
    inflight_write: asyncio.Task[None] | None = None
    inflight_key: tuple[Any, ...] | None = None
    inflight_waiters: list[tuple[asyncio.Future[DraftReceipt], frozenset[Any]]] = field(default_factory=list)
    latest_fork_attempt: int = 0
    latest_secondary_attempt: int = 0


def _bundle_registration_key(bundle: DraftBundle) -> tuple[Any, ...]:
    return tuple(
        (
            draft.boundary.token_ids,
            draft.boundary.text,
            draft.token_ids,
            draft.prompt_token_count,
            draft.metadata.get("candidate_id"),
            tuple(draft.metadata.get("candidate_ids") or ()),
            tuple(draft.metadata.get("sources") or ()),
        )
        for draft in bundle.drafts
    )


class SelfSpeculationControlPlane:
    """Merge external actions and a D1 self-fork into one D3 draft bundle."""

    def __init__(
        self,
        feedback: DraftFeedback,
        candidate_builder: CandidateBundleBuilder,
        *,
        fork_runner: SnapshotForkRunner | None = None,
        max_closed_requests: int = 4096,
    ) -> None:
        if max_closed_requests <= 0:
            raise ValueError("max_closed_requests must be positive")
        self.feedback = feedback
        self.candidate_builder = candidate_builder
        self.fork_runner = fork_runner
        if (
            fork_runner is not None
            and fork_runner.draft_cache is None
            and hasattr(candidate_builder, "draft_cache")
        ):
            fork_runner.draft_cache = candidate_builder.draft_cache
        self._states: dict[str, _ControlState] = {}
        self._states_lock = asyncio.Lock()
        self._closed_requests: dict[str, None] = {}
        self._max_closed_requests = max_closed_requests
        self._actor_thinking_kwargs: dict[str, dict[str, Any]] = {}
        self._actor_thinking_kw_bytes: dict[str, bytes] = {}
        self._actor_req_prefix_key: dict[str, tuple[str, bytes, bytes]] = {}
        self._actor_req_kwargs: dict[str, tuple[dict[str, Any], bytes]] = {}
        self._actor_req_root: dict[str, tuple[str, bytes]] = {}
        self._actor_sig_prefill: dict[tuple[str, bytes, bytes], asyncio.Event] = {}
        self._actor_id_context: dict[str, asyncio.Event] = {}
        self._actor_id_prefill: dict[str, asyncio.Event] = {}
        self._warmed_prefix_keys: dict[tuple[str, bytes, bytes], None] = {}
        self._warmed_conversation_roots: dict[tuple[str, bytes], None] = {}
        self._prefix_id_cache: dict[tuple[str, bytes, bytes], tuple[list[int], str]] = {}
        self._drafter_text_prefix_ring: dict[tuple[str, bytes], list[tuple[str, list[int]]]] = {}
        self._drafter_render_lock = threading.Lock()

    def resolve_prefix_context(
        self,
        payload: Mapping[str, Any],
        *,
        prefix_sig: tuple[str, bytes] | None = None,
        actor_request_id: str | None = None,
    ) -> tuple[tuple[str, bytes, bytes], dict[str, Any], bytes] | None:
        """Freeze the Actor's template kwargs and prefix key for one KV-shared drafter request."""
        sig = prefix_sig if prefix_sig is not None else _chat_prefix_signature(payload)
        if sig is None:
            return None
        model = sig[0]
        actor_id = str(actor_request_id or "").strip() or None
        if actor_id:
            pinned_kw = self._actor_req_kwargs.get(actor_id)
            pinned_key = self._actor_req_prefix_key.get(actor_id)
            if pinned_kw is not None and (pinned_key is None or pinned_key[0] == model):
                actor_kw, kw_bytes = pinned_kw
                return ((model, sig[1], kw_bytes), dict(actor_kw), kw_bytes)
            return None
        actor_kw = self._actor_thinking_kwargs.get(model)
        if actor_kw is None:
            return None
        kw_bytes = self._actor_thinking_kw_bytes.get(model)
        if kw_bytes is None:
            kw_bytes = json_dumps_bytes(actor_kw, sort_keys=True)
            self._actor_thinking_kw_bytes[model] = kw_bytes
        return ((model, sig[1], kw_bytes), dict(actor_kw), kw_bytes)

    def _prefix_cache_key(
        self,
        sig: tuple[str, bytes] | None,
        *,
        kw_bytes: bytes | None = None,
        actor_request_id: str | None = None,
    ) -> tuple[str, bytes, bytes] | None:
        if sig is None:
            return None
        if kw_bytes is None and actor_request_id:
            pinned = self._actor_req_prefix_key.get(actor_request_id)
            if pinned is not None and pinned[0] == sig[0]:
                kw_bytes = pinned[2]
            else:
                return None
        if kw_bytes is None:
            kw_bytes = self._actor_thinking_kw_bytes.get(sig[0], b"")
        return (sig[0], sig[1], kw_bytes)

    def _open_id(self, request_id: str) -> str | None:
        normalized = str(request_id or "").strip()
        if self.fork_runner is None or not normalized or normalized in self._closed_requests:
            return None
        return normalized

    def register_actor_context(
        self, request_id: str, provider_payload: Mapping[str, Any], *, wait_for_prefill: bool = False
    ) -> bool:
        n = self._open_id(request_id)
        if not n:
            return False
        ok = bool(self.fork_runner.register_actor_context(n, provider_payload, wait_for_prefill=wait_for_prefill))
        if ok and isinstance(provider_payload, Mapping):
            if _is_thinking_enabled(provider_payload):
                model = str(provider_payload.get("model") or "").strip()
                if model:
                    kw = _extract_template_kwargs(provider_payload)
                    kw_bytes = json_dumps_bytes(kw, sort_keys=True)
                    self._actor_thinking_kwargs[model] = kw
                    self._actor_thinking_kw_bytes[model] = kw_bytes
                    self._actor_req_kwargs[n] = (kw, kw_bytes)
                    if (sig := _chat_prefix_signature(provider_payload)) is not None:
                        prefix_key = (sig[0], sig[1], kw_bytes)
                        self._actor_req_prefix_key[n] = prefix_key
                        if (root := _conversation_root_key(provider_payload)) is not None:
                            self._actor_req_root[n] = root
                        if wait_for_prefill and prefix_key not in self._warmed_prefix_keys and not self.has_warm_conversation_root(provider_payload):
                            self._actor_sig_prefill.setdefault(prefix_key, asyncio.Event())
                        while len(self._actor_req_prefix_key) > MAX_INFLIGHT_ACTOR_REQUESTS:
                            evicted_req = next(iter(self._actor_req_prefix_key))
                            evicted_key = self._actor_req_prefix_key.pop(evicted_req)
                            self._actor_req_kwargs.pop(evicted_req, None)
                            self._actor_req_root.pop(evicted_req, None)
                            if (ev := self._actor_sig_prefill.pop(evicted_key, None)) is not None:
                                ev.set()
            elif (root := _conversation_root_key(provider_payload)) is not None:
                self._warmed_conversation_roots.pop(root, None)
        self._signal_actor_id_context(n)
        if not ok or not wait_for_prefill:
            self._signal_actor_id_prefill(n)
        return ok

    def _signal_actor_id_context(self, request_id: str) -> None:
        if (ev := self._actor_id_context.pop(request_id, None)) is not None:
            ev.set()

    def _signal_actor_id_prefill(self, request_id: str) -> None:
        if (ev := self._actor_id_prefill.pop(request_id, None)) is not None:
            ev.set()

    def register_actor_token_ids(
        self, request_id: str, prompt_token_ids: Sequence[int], *, prompt_text: str | None = None
    ) -> bool:
        n = self._open_id(request_id)
        if not n:
            return False
        ok = bool(self.fork_runner.register_actor_token_ids(n, prompt_token_ids, prompt_text=prompt_text))
        if ok and (prefix_key := self._actor_req_prefix_key.get(n)) is not None:
            ids = [int(t) for t in prompt_token_ids]
            text = str(prompt_text or "")
            _lru_put(self._prefix_id_cache, prefix_key, (ids, text), MAX_CACHED_ACTOR_PROMPTS)
            self._mark_prefix_warm(prefix_key)
            if ids:
                if text:
                    with self._drafter_render_lock:
                        self._remember_rendered_prefix((prefix_key[0], prefix_key[2]), text, ids)
                if len(ids) > INCREMENTAL_TOKENIZE_BACKOFF_TOKENS and (root := self._actor_req_root.get(n)) is not None:
                    _lru_put(self._warmed_conversation_roots, root, None, MAX_CACHED_ACTOR_PROMPTS)
            if (ev := self._actor_sig_prefill.pop(prefix_key, None)) is not None:
                ev.set()
        if ok:
            self._signal_actor_id_prefill(n)
        return ok

    def _mark_prefix_warm(self, prefix_key: tuple[str, bytes, bytes]) -> None:
        _lru_put(self._warmed_prefix_keys, prefix_key, None, MAX_CACHED_ACTOR_PROMPTS)

    def prefix_signature(self, payload: Mapping[str, Any]) -> tuple[str, bytes] | None:
        return _chat_prefix_signature(payload)

    def has_cached_prefix(
        self,
        sig: tuple[str, bytes] | None,
        *,
        prefix_key: tuple[str, bytes, bytes] | None = None,
    ) -> bool:
        key = prefix_key if prefix_key is not None else self._prefix_cache_key(sig)
        return key is not None and key in self._prefix_id_cache

    def has_warm_conversation_root(self, payload: Mapping[str, Any]) -> bool:
        if self.fork_runner is None or self.fork_runner.token_decoder is None:
            return False
        root = _conversation_root_key(payload)
        return root is not None and root in self._warmed_conversation_roots

    async def acquire_prefix_prefill(
        self,
        payload: Mapping[str, Any],
        *,
        timeout_s: float,
        prefix_sig: tuple[str, bytes] | None = None,
        actor_request_id: str | None = None,
        prefix_key: tuple[str, bytes, bytes] | None = None,
    ) -> Any:
        """Coalesce concurrent no-thinking drafters onto a single in-flight Actor or leader-Drafter prefill."""
        noop = lambda _warmed=False: None
        if timeout_s <= 0 or self.fork_runner is None or payload.get("request_id") or not _is_thinking_disabled(payload):
            return noop
        sig = prefix_sig if prefix_sig is not None else _chat_prefix_signature(payload)
        if sig is None:
            return noop
        actor_id = str(actor_request_id or "").strip() or None
        deadline = time.perf_counter() + timeout_s
        initial_key = prefix_key
        waited_actor = False
        while True:
            resolved_key = (
                initial_key
                if initial_key is not None
                else self._prefix_cache_key(sig, actor_request_id=actor_id)
            )
            initial_key = None
            if resolved_key is not None:
                if resolved_key in self._warmed_prefix_keys:
                    return noop
                ev = self._actor_sig_prefill.get(resolved_key)
                if ev is not None and not ev.is_set():
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        return noop
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        return noop
                    continue
            if not waited_actor and actor_id is not None and actor_id not in self._closed_requests:
                actor_entry = self.fork_runner._actors.get(actor_id)
                warm_root = self.has_warm_conversation_root(payload)
                needs_context = actor_entry is None or actor_entry.request is None
                needs_prefill = (not warm_root) and (actor_entry is None or not actor_entry.prefill_ready)
                if needs_context or needs_prefill:
                    wait_table = self._actor_id_context if warm_root else self._actor_id_prefill
                    signal_fn = self._signal_actor_id_context if warm_root else self._signal_actor_id_prefill
                    wait_ev = wait_table.setdefault(actor_id, asyncio.Event())
                    if not wait_ev.is_set():
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            return noop
                        while len(wait_table) > MAX_INFLIGHT_ACTOR_REQUESTS:
                            evicted_id = next(iter(wait_table))
                            if evicted_id == actor_id:
                                break
                            signal_fn(evicted_id)
                        try:
                            await asyncio.wait_for(wait_ev.wait(), timeout=remaining)
                        except asyncio.TimeoutError:
                            if wait_table.get(actor_id) is wait_ev and not wait_ev.is_set():
                                signal_fn(actor_id)
                            return noop
                        waited_actor = True
                        continue
                    waited_actor = True
            # Synchronous unique producer registration with zero awaits after the final state check.
            if resolved_key is None:
                return noop
            if resolved_key in self._warmed_prefix_keys or resolved_key in self._actor_sig_prefill:
                return noop
            leader = asyncio.Event()
            self._actor_sig_prefill[resolved_key] = leader
            released = False

            def release(warmed: bool = False) -> None:
                nonlocal released
                if released:
                    return
                released = True
                if warmed:
                    self._mark_prefix_warm(resolved_key)
                if self._actor_sig_prefill.get(resolved_key) is leader:
                    del self._actor_sig_prefill[resolved_key]
                leader.set()

            return release

    def _encode_rendered_incremental(
        self,
        ring_key: tuple[str, bytes],
        rendered: str,
        encode_tokens: Any,
    ) -> list[int]:
        """Reuse verified prefix token IDs across turns/continuations with exact BPE-boundary proof."""
        ring = self._drafter_text_prefix_ring.get(ring_key)
        token_decoder = self.fork_runner.token_decoder if self.fork_runner is not None else None
        if ring and token_decoder is not None:
            best_len = 0
            best_match: tuple[list[int], int] | None = None
            for prev_text, prev_ids in reversed(ring):
                n_prev = len(prev_ids)
                if n_prev <= INCREMENTAL_TOKENIZE_BACKOFF_TOKENS:
                    continue
                lcp = len(os.path.commonprefix((rendered, prev_text)))
                if lcp <= best_len:
                    continue
                diverged_chars = len(prev_text) - lcp
                drop = min(
                    n_prev,
                    max(
                        INCREMENTAL_TOKENIZE_BACKOFF_TOKENS,
                        diverged_chars // INCREMENTAL_TOKENIZE_CHARS_PER_TOKEN_ESTIMATE
                        + INCREMENTAL_TOKENIZE_BACKOFF_TOKENS,
                    ),
                )
                cut = 0
                prefix_len = 0
                tail_raw = ""
                anchor_ids: list[int] = []
                anchor_raw = ""
                while drop < n_prev:
                    cut = n_prev - drop
                    decoded = token_decoder(prev_ids[cut:])
                    if inspect.isawaitable(decoded) or not isinstance(decoded, str) or not decoded:
                        tail_raw = ""
                        break
                    tail_raw = decoded
                    prefix_len = len(prev_text) - len(tail_raw)
                    if prefix_len <= lcp:
                        anchor_ids = prev_ids[cut : cut + INCREMENTAL_TOKENIZE_BACKOFF_TOKENS]
                        anchor_dec = (
                            tail_raw
                            if drop == INCREMENTAL_TOKENIZE_BACKOFF_TOKENS
                            else token_decoder(anchor_ids)
                        )
                        if inspect.isawaitable(anchor_dec) or not isinstance(anchor_dec, str) or not anchor_dec:
                            tail_raw = ""
                            break
                        anchor_raw = anchor_dec
                        if prefix_len + len(anchor_raw) <= lcp:
                            break
                        drop = min(n_prev, drop + INCREMENTAL_TOKENIZE_BACKOFF_TOKENS)
                    else:
                        drop = min(n_prev, max(drop + INCREMENTAL_TOKENIZE_BACKOFF_TOKENS, drop * 2))
                if (
                    not tail_raw
                    or drop >= n_prev
                    or prefix_len <= best_len
                    or prefix_len + len(anchor_raw) > lcp
                    or len(rendered) <= prefix_len
                    or not prev_text.endswith(tail_raw)
                    or not tail_raw.startswith(anchor_raw)
                ):
                    continue
                # Runtime proof: re-encoding anchor_raw from string start must reproduce the exact cached anchor IDs
                # (guards against SentencePiece add_prefix_space or tokenizer-specific BOS boundary shifts).
                if [int(t) for t in encode_tokens(anchor_raw)] == anchor_ids:
                    best_len = prefix_len
                    best_match = (prev_ids[:cut], prefix_len)
            if best_match is not None:
                prefix_ids, prefix_len = best_match
                rendered_ids = [*prefix_ids, *[int(t) for t in encode_tokens(rendered[prefix_len:])]]
                self._remember_rendered_prefix(ring_key, rendered, rendered_ids)
                return rendered_ids
        rendered_ids = [int(t) for t in encode_tokens(rendered)]
        if rendered_ids:
            self._remember_rendered_prefix(ring_key, rendered, rendered_ids)
        return rendered_ids

    def _remember_rendered_prefix(
        self,
        ring_key: tuple[str, bytes],
        rendered: str,
        rendered_ids: list[int],
    ) -> None:
        ring = self._drafter_text_prefix_ring.setdefault(ring_key, [])
        ring[:] = [(t, ids) for (t, ids) in ring if t != rendered]
        ring.append((rendered, rendered_ids))
        if len(ring) > MAX_PREFIX_RING_PER_KEY:
            del ring[: len(ring) - MAX_PREFIX_RING_PER_KEY]
        while len(self._drafter_text_prefix_ring) > MAX_CACHED_ACTOR_PROMPTS:
            del self._drafter_text_prefix_ring[next(iter(self._drafter_text_prefix_ring))]

    def plan_kv_shared_chat_request(
        self,
        payload: Mapping[str, Any],
        *,
        render_prompt: Any,
        encode_tokens: Any,
        prefix_sig: tuple[str, bytes] | None = None,
        prefix_context: tuple[tuple[str, bytes, bytes], dict[str, Any], bytes] | None = None,
    ) -> dict[str, Any] | None:
        """Rewrite a no-thinking drafter chat request to share the active Actor's KV prefix cache."""
        if self.fork_runner is None or payload.get("request_id") or not payload.get("stream"):
            return None
        if not _is_thinking_disabled(payload):
            return None
        model = str(payload.get("model") or "").strip()
        messages = payload.get("messages")
        tools = payload.get("tools")
        if prefix_context is not None:
            prefix_key, actor_kw, kw_key = prefix_context
        else:
            actor_kw = self._actor_thinking_kwargs.get(model)
            sig = prefix_sig if prefix_sig is not None else _chat_prefix_signature(payload)
            kw_key = self._actor_thinking_kw_bytes.get(model)
            if actor_kw is not None and kw_key is None:
                kw_key = json_dumps_bytes(actor_kw, sort_keys=True)
                self._actor_thinking_kw_bytes[model] = kw_key
            prefix_key = (sig[0], sig[1], kw_key) if (sig is not None and kw_key is not None) else None
        if not model or actor_kw is None or kw_key is None or not isinstance(messages, list) or not isinstance(tools, list) or not tools:
            return None
        tool_choice = payload.get("tool_choice")
        if tool_choice not in (None, "auto", "required"):
            return None
        resolution, format_name = _resolve_protocol(
            self.fork_runner.profile_registry,
            profile="auto",
            model_name=model,
            format_name=None,
            chat_template=None,
            default_format=self.fork_runner.default_format,
        )
        if resolution is None:
            return None
        force_call = tool_choice == "required"
        cached = self._prefix_id_cache.get(prefix_key) if prefix_key is not None else None
        token_cache = self.fork_runner._token_seq_cache

        def _cached_suffix_ids(text: str) -> list[int]:
            if not text:
                return []
            hit = token_cache.get(text)
            if hit is None:
                hit = tuple(int(t) for t in encode_tokens(text))
                if len(token_cache) < MAX_CACHED_TOKEN_SEQUENCES:
                    token_cache[text] = hit
            return list(hit)

        if cached is None:
            with self._drafter_render_lock:
                if prefix_key is not None:
                    cached = self._prefix_id_cache.get(prefix_key)
                if cached is None:
                    rendered = str(render_prompt(messages, tools, actor_kw))
                    cont = self.fork_runner.continuation_planner.plan(
                        rendered, StreamSnapshot(), tool_format=format_name, profile=resolution.profile
                    )
                    suffix_text = cont.forced_suffix if force_call else cont.forced_suffix[: len(cont.forced_suffix) - len(cont.decoder_prefix)]
                    rendered_ids = self._encode_rendered_incremental((model, kw_key), rendered, encode_tokens)
                    suffix_ids = _cached_suffix_ids(suffix_text)
                    if prefix_key is not None and rendered_ids:
                        tail = rendered[-min(len(rendered), ACTOR_PROMPT_TAIL_CHARS) :]
                        _lru_put(self._prefix_id_cache, prefix_key, (rendered_ids, tail), MAX_CACHED_ACTOR_PROMPTS)
                    prompt_field: Any = [*rendered_ids, *suffix_ids] if rendered_ids else rendered + suffix_text
                    cache_mode = "actor_template"
        if cached is not None:
            prompt_ids, prompt_tail = cached
            if not prompt_tail and self.fork_runner.token_decoder is not None:
                decoded_tail = self.fork_runner.token_decoder(prompt_ids[-ACTOR_PROMPT_TAIL_TOKENS:])
                prompt_tail = str(decoded_tail or "") if not inspect.isawaitable(decoded_tail) else ""
            cont = self.fork_runner.continuation_planner.plan(
                prompt_tail, StreamSnapshot(), tool_format=format_name, profile=resolution.profile
            )
            suffix_text = cont.forced_suffix if force_call else cont.forced_suffix[: len(cont.forced_suffix) - len(cont.decoder_prefix)]
            suffix_ids = _cached_suffix_ids(suffix_text)
            prompt_field = [*prompt_ids, *suffix_ids]
            cache_mode = "exact_ids"
        completion_body: dict[str, Any] = {
            "model": model,
            "prompt": prompt_field,
            "stream": True,
            "stream_options": {"include_usage": True},
            "skip_special_tokens": False,
        }
        if isinstance(prompt_field, str):
            completion_body["add_special_tokens"] = False
        max_toks = payload.get("max_tokens")
        if max_toks is None:
            max_toks = payload.get("max_completion_tokens")
        if max_toks is not None:
            completion_body["max_tokens"] = max_toks
        for key in ("temperature", "top_p", "seed", "stop"):
            if payload.get(key) is not None:
                completion_body[key] = payload[key]
        close_text = resolution.profile.close_text or tool_call_syntax(format_name).close
        close_ids = _cached_suffix_ids(close_text) if close_text else []
        if force_call and payload.get("parallel_tool_calls") is False and "stop" not in completion_body and close_text:
            completion_body["stop"] = [close_text]
            completion_body["include_stop_str_in_output"] = True
            if len(close_ids) == 1 and "stop_token_ids" not in completion_body:
                completion_body["stop_token_ids"] = [close_ids[0]]
        inner_prefix = (
            cont.decoder_prefix[len(cont.boundary) :].lstrip()
            if cont.boundary and cont.decoder_prefix.startswith(cont.boundary)
            else ""
        )
        return {
            "completion_body": completion_body,
            "decoder_name": resolution.profile.parser,
            "decoder_prefix": cont.decoder_prefix if force_call else "",
            "boundary": cont.boundary,
            "close_text": close_text or "",
            "close_token_ids": close_ids,
            "inner_prefix": inner_prefix,
            "format_name": format_name,
            "tools": tuple(tools),
            "model": model,
            "cache_mode": cache_mode,
        }

    def append_actor_generated_token_ids(self, request_id: str, token_ids: Sequence[int]) -> bool:
        return bool((n := self._open_id(request_id)) and self.fork_runner.append_actor_generated_token_ids(n, token_ids))

    def mark_actor_prefill_ready(self, request_id: str) -> None:
        if self.fork_runner is not None and (normalized := str(request_id or "").strip()):
            self.fork_runner.mark_actor_prefill_ready(normalized)

    def mark_actor_stream_ended(self, request_id: str) -> None:
        if self.fork_runner is not None and (normalized := str(request_id or "").strip()):
            self.fork_runner.mark_actor_stream_ended(normalized)
            self._signal_actor_id_prefill(normalized)
            if (prefix_key := self._actor_req_prefix_key.get(normalized)) is not None:
                if (ev := self._actor_sig_prefill.pop(prefix_key, None)) is not None:
                    ev.set()

    def _enqueue_feedback_locked(
        self,
        request_id: str,
        state: _ControlState,
        *,
        wait_for_active: bool,
        wait: bool,
        fallback_tokens: int = 0,
        required_keys: frozenset[Any] = frozenset(),
    ) -> tuple[DraftReceipt | None, asyncio.Future[DraftReceipt] | None]:
        prev_pending = state.pending_write
        merged_wait_for_active = (prev_pending[3] if prev_pending is not None else False) or wait_for_active
        combined = self._combined(request_id, state, wait_for_active=merged_wait_for_active)
        reg_key = _bundle_registration_key(combined)
        actual_ids = frozenset(_draft_identity(d) for d in combined.drafts)
        if (
            state.last_submitted_key == reg_key
            and state.last_submitted_receipt is not None
            and state.last_submitted_receipt.registered
            and state.pending_write is None
            and state.inflight_write is None
        ):
            cached_receipt = _receipt_with_bundle_observation(state.last_submitted_receipt, combined)
            if not wait:
                cached_receipt = replace(cached_receipt, details={**dict(cached_receipt.details), "d3_async": True})
            return cached_receipt, None
        async_receipt = (
            _receipt_with_bundle_observation(
                DraftReceipt(
                    request_id=request_id,
                    registered=False,
                    draft_token_count=fallback_tokens,
                    details={"d3_async": True},
                ),
                combined,
            )
            if not wait
            else None
        )
        if state.inflight_write is not None and state.pending_write is None and state.inflight_key == reg_key:
            if wait:
                fut: asyncio.Future[DraftReceipt] = asyncio.get_running_loop().create_future()
                state.inflight_waiters.append((fut, required_keys))
                return None, fut
            return async_receipt, None
        waiters: list[tuple[asyncio.Future[DraftReceipt], frozenset[Any]]] = []
        if prev_pending is not None:
            for prev_fut, prev_req in prev_pending[5]:
                if prev_fut.done():
                    continue
                if prev_req.issubset(actual_ids):
                    waiters.append((prev_fut, prev_req))
                else:
                    prev_fut.set_result(
                        DraftReceipt(
                            request_id=request_id,
                            registered=False,
                            draft_token_count=0,
                            details={"superseded": True},
                        )
                    )
        fut_out: asyncio.Future[DraftReceipt] | None = None
        if wait:
            fut_out = asyncio.get_running_loop().create_future()
            waiters.append((fut_out, required_keys))
        state.pending_write = (
            state.state_version,
            combined,
            reg_key,
            merged_wait_for_active,
            fallback_tokens,
            waiters,
        )
        if state.inflight_write is None:
            state.inflight_write = asyncio.create_task(self._drain_feedback(request_id, state))
        return async_receipt, fut_out

    async def _drain_feedback(self, request_id: str, state: _ControlState) -> None:
        def _resolve_waiters(
            waiters: list[tuple[asyncio.Future[DraftReceipt], frozenset[Any]]],
            observed: DraftReceipt,
            actual_keys: frozenset[Any],
        ) -> None:
            for w, req_keys in waiters:
                if w.done():
                    continue
                if req_keys.issubset(actual_keys):
                    w.set_result(observed)
                else:
                    w.set_result(
                        DraftReceipt(
                            request_id=request_id,
                            registered=False,
                            draft_token_count=0,
                            details={"superseded": True},
                        )
                    )

        try:
            while True:
                async with state.lock:
                    if state.closed or self._states.get(request_id) is not state:
                        if state.pending_write is not None:
                            closed_err = ControlRequestClosedError(
                                f"self-speculation request {request_id!r} is already cleared"
                            )
                            for w, _ in state.pending_write[5]:
                                if not w.done():
                                    w.set_exception(closed_err)
                            state.pending_write = None
                        state.inflight_key = None
                        state.inflight_write = None
                        return
                    if state.pending_write is None:
                        state.inflight_key = None
                        state.inflight_write = None
                        return
                    version, combined, reg_key, _wait_for_active, fallback_tokens, waiters = state.pending_write
                    state.pending_write = None
                    actual_ids = frozenset(_draft_identity(d) for d in combined.drafts)
                    if (
                        state.last_submitted_key == reg_key
                        and state.last_submitted_receipt is not None
                        and state.last_submitted_receipt.registered
                    ):
                        cached = _receipt_with_bundle_observation(state.last_submitted_receipt, combined)
                        _resolve_waiters(waiters, cached, actual_ids)
                        continue
                    state.inflight_key = reg_key
                    state.inflight_waiters = waiters
                err: BaseException | None = None
                receipt: DraftReceipt | None = None
                try:
                    receipt = await self.feedback.submit(combined)
                except Exception as error:
                    if _is_request_not_active_error(error):
                        draft_tokens = fallback_tokens or max((len(d.token_ids) for d in combined.drafts), default=0)
                        receipt = DraftReceipt(
                            request_id=request_id,
                            registered=False,
                            draft_token_count=draft_tokens,
                            details={"d3_skipped": "request_not_active"},
                        )
                    else:
                        err = error
                except BaseException as error:
                    err = error
                async with state.lock:
                    done_waiters = state.inflight_waiters
                    state.inflight_waiters = []
                    state.inflight_key = None
                    if err is not None:
                        for w, _ in done_waiters:
                            if not w.done():
                                w.set_exception(err)
                        if isinstance(err, asyncio.CancelledError):
                            state.inflight_write = None
                            raise err
                    else:
                        assert receipt is not None
                        if (
                            receipt.registered
                            and not state.closed
                            and self._states.get(request_id) is state
                            and version >= state.submitted_version
                        ):
                            state.submitted_version = version
                            state.last_submitted_key = reg_key
                            state.last_submitted_receipt = receipt
                        observed = _receipt_with_bundle_observation(receipt, combined)
                        _resolve_waiters(done_waiters, observed, actual_ids)
        finally:
            if state.inflight_write is asyncio.current_task():
                state.inflight_write = None
            state.inflight_key = None
            if state.inflight_waiters:
                closed_err = ControlRequestClosedError(
                    f"self-speculation request {request_id!r} is already cleared"
                )
                for w, _ in state.inflight_waiters:
                    if not w.done():
                        w.set_exception(closed_err)
                state.inflight_waiters = []

    async def submit_candidates(self, payload: Mapping[str, Any]) -> DraftReceipt:
        request_id = _payload_request_id(payload)
        state = await self._state_for(request_id)
        bundle = await self.candidate_builder.build(payload)
        async with state.lock:
            self._ensure_open(request_id, state)
            state.external = bundle
            state.state_version += 1
            receipt, waiter = self._enqueue_feedback_locked(
                bundle.request_id,
                state,
                wait_for_active=True,
                wait=True,
                required_keys=frozenset(_draft_identity(d) for d in bundle.drafts),
            )
        if waiter is not None:
            return await waiter
        assert receipt is not None
        return receipt

    async def fork(
        self,
        payload: Mapping[str, Any],
        *,
        on_tool_call: Callable[[ToolCall], None] | None = None,
        on_tool_call_event: Callable[[ToolCall, str, int], None] | None = None,
        on_secondary_ready: Callable[[int, tuple[DraftRequest, ...]], None] | None = None,
    ) -> DraftReceipt:
        if self.fork_runner is None:
            raise RuntimeError("sidecar fork runner is not configured")
        request_id = _payload_request_id(payload)
        snapshot_payload = payload.get("snapshot")
        attempt = (
            _positive_integer(snapshot_payload.get("attempt"), field="snapshot.attempt", fallback=1)
            if isinstance(snapshot_payload, Mapping)
            else 1
        )
        state = await self._state_for(request_id)
        if attempt < state.latest_fork_attempt:
            raise ControlRequestClosedError(
                f"self-speculation fork attempt {attempt} for {request_id!r} was superseded by attempt {state.latest_fork_attempt}"
            )
        state.latest_fork_attempt = attempt
        options = payload.get("options")
        defer_secondary = isinstance(options, Mapping) and bool(options.get("continuous", False))
        async_feedback = isinstance(options, Mapping) and bool(options.get("async_feedback", False))
        for previous in tuple(state.active_forks):
            if not previous.done():
                state.superseded_forks.add(previous)
                previous.cancel()
        if not defer_secondary:
            _cancel_tasks(state.secondary_tasks)
        secondary_drafts: list[DraftRequest] = []
        deferred_secondary: list[asyncio.Task[tuple[DraftRequest, ...]]] = []
        fork_task: asyncio.Task[DraftRequest] = asyncio.create_task(
            self.fork_runner.run(
                payload,
                on_tool_call=on_tool_call,
                on_tool_call_event=on_tool_call_event,
                on_first_draft=(
                    (lambda early: self._schedule_early_draft(request_id, state, early, attempt))
                    if async_feedback
                    else None
                ),
                on_secondary_draft=None if defer_secondary else secondary_drafts.append,
                on_secondary_task=deferred_secondary.append if defer_secondary else None,
            )
        )
        state.active_forks.add(fork_task)
        try:
            draft = await fork_task
        except asyncio.CancelledError as error:
            _cancel_tasks(deferred_secondary)
            if not fork_task.done():
                fork_task.cancel()
                await asyncio.gather(fork_task, return_exceptions=True)
                raise
            if state.closed:
                raise ControlRequestClosedError(
                    f"self-speculation request {request_id!r} is already cleared"
                ) from error
            if fork_task in state.superseded_forks:
                raise ControlRequestClosedError(
                    f"self-speculation fork for {request_id!r} was superseded"
                ) from error
            raise
        except BaseException:
            _cancel_tasks(deferred_secondary)
            raise
        finally:
            state.active_forks.discard(fork_task)
            state.superseded_forks.discard(fork_task)

        async with state.lock:
            if state.closed or self._states.get(request_id) is not state or attempt < state.latest_fork_attempt:
                _cancel_tasks(deferred_secondary)
                self._ensure_open(request_id, state)
                raise ControlRequestClosedError(
                    f"self-speculation fork attempt {attempt} for {request_id!r} was superseded by attempt {state.latest_fork_attempt}"
                )
            state.self_draft = draft
            if not defer_secondary:
                state.self_secondary_drafts = tuple(secondary_drafts)
                state.latest_secondary_attempt = attempt
            elif deferred_secondary:
                active_sec = [task for task in state.secondary_tasks if not task.done()]
                _cancel_tasks(active_sec[: max(0, len(active_sec) - (FORK_MAX_SECONDARY_BRANCHES - 1))])
                for sec_task in deferred_secondary:
                    self._schedule_secondary_drafts(request_id, state, sec_task, attempt, on_secondary_ready)
            state.state_version += 1
            receipt, waiter = self._enqueue_feedback_locked(
                draft.request_id,
                state,
                wait_for_active=False,
                wait=not async_feedback,
                fallback_tokens=len(draft.token_ids),
                required_keys=frozenset((_draft_identity(draft),)),
            )
        raw_branches = _serialize_fork_branches((draft, *(() if defer_secondary else secondary_drafts)), attempt)
        extra_details: dict[str, Any] = {"fork_branches": raw_branches}
        probe_meta = (draft.metadata.get("fork") or {}).get("probe") if isinstance(draft.metadata, Mapping) else None
        if isinstance(probe_meta, Mapping):
            if isinstance(probe_meta.get("prefix"), Mapping):
                extra_details["fork_prefix"] = dict(probe_meta["prefix"])
            if isinstance(probe_meta.get("after_tokens"), int):
                extra_details["fork_after_tokens"] = probe_meta["after_tokens"]
        if waiter is not None:
            resolved = await waiter
            return replace(resolved, details={**dict(resolved.details), **extra_details})
        assert receipt is not None
        return replace(receipt, details={**dict(receipt.details), **extra_details})

    def _track_task(self, bucket: set[asyncio.Task[None]], coro: Any) -> None:
        task = asyncio.create_task(coro)
        bucket.add(task)
        task.add_done_callback(bucket.discard)

    def _schedule_early_draft(
        self, request_id: str, state: _ControlState, early_draft: DraftRequest, attempt: int
    ) -> None:
        async def _apply() -> None:
            async with state.lock:
                if state.closed or self._states.get(request_id) is not state or attempt < state.latest_fork_attempt:
                    return
                state.self_draft = early_draft
                state.state_version += 1
                self._enqueue_feedback_locked(request_id, state, wait_for_active=False, wait=False)

        self._track_task(state.secondary_tasks, _apply())

    def _schedule_secondary_drafts(
        self,
        request_id: str,
        state: _ControlState,
        sec_task: asyncio.Task[tuple[DraftRequest, ...]],
        attempt: int,
        on_secondary_ready: Callable[[int, tuple[DraftRequest, ...]], None] | None = None,
    ) -> None:
        async def _apply() -> None:
            try:
                sec_drafts = await sec_task
            except BaseException:
                if not sec_task.done():
                    sec_task.cancel()
                    await asyncio.gather(sec_task, return_exceptions=True)
                return
            if not sec_drafts:
                return
            notify = False
            async with state.lock:
                if state.closed or self._states.get(request_id) is not state or attempt < state.latest_secondary_attempt:
                    return
                state.latest_secondary_attempt = attempt
                state.self_secondary_drafts = sec_drafts
                state.state_version += 1
                self._enqueue_feedback_locked(request_id, state, wait_for_active=False, wait=False)
                notify = on_secondary_ready is not None and attempt >= state.latest_fork_attempt
            if notify and on_secondary_ready is not None:
                on_secondary_ready(attempt, sec_drafts)

        self._track_task(state.secondary_tasks, _apply())

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        request_id = request_id.strip()
        if not request_id:
            raise ValueError("request_id must not be empty")
        pending_secondary: tuple[asyncio.Task[None], ...] = ()
        inflight_write: asyncio.Task[None] | None = None
        async with self._states_lock:
            state = self._states.pop(request_id, None)
            if state is not None:
                state.closed = True
                _cancel_tasks(state.active_forks)
                pending_secondary = tuple(state.secondary_tasks)
                _cancel_tasks(pending_secondary)
            _lru_put(self._closed_requests, request_id, None, self._max_closed_requests)
        if state is not None:
            async with state.lock:
                if state.pending_write is not None:
                    closed_err = ControlRequestClosedError(
                        f"self-speculation request {request_id!r} is already cleared"
                    )
                    for w, _ in state.pending_write[5]:
                        if not w.done():
                            w.set_exception(closed_err)
                    state.pending_write = None
                inflight_write = state.inflight_write
        if pending_secondary:
            await asyncio.gather(*pending_secondary, return_exceptions=True)
        if inflight_write is not None:
            await asyncio.gather(inflight_write, return_exceptions=True)
        if self.fork_runner is not None:
            self.fork_runner.evict_cached_base(request_id)
        self._signal_actor_id_context(request_id)
        self._signal_actor_id_prefill(request_id)
        self._actor_req_root.pop(request_id, None)
        self._actor_req_kwargs.pop(request_id, None)
        if (prefix_key := self._actor_req_prefix_key.pop(request_id, None)) is not None:
            if (ev := self._actor_sig_prefill.pop(prefix_key, None)) is not None:
                ev.set()
        return await self.feedback.clear(request_id)

    async def _state_for(self, request_id: str) -> _ControlState:
        async with self._states_lock:
            if request_id in self._closed_requests:
                raise ControlRequestClosedError(f"self-speculation request {request_id!r} is already cleared")
            return self._states.setdefault(request_id, _ControlState())

    def _ensure_open(self, request_id: str, state: _ControlState) -> None:
        if state.closed or self._states.get(request_id) is not state:
            raise ControlRequestClosedError(f"self-speculation request {request_id!r} is already cleared")

    @staticmethod
    def _combined(
        request_id: str,
        state: _ControlState,
        *,
        wait_for_active: bool = True,
    ) -> DraftBundle:
        drafts = list(state.external.drafts if state.external is not None else ())
        self_ids: set[tuple[object, ...]] = set()
        if state.self_draft is not None:
            self_ids.add(_draft_identity(state.self_draft))
            drafts.append(state.self_draft)
        for sec in state.self_secondary_drafts:
            self_ids.add(_draft_identity(sec))
            drafts.append(sec)
        distinct: list[DraftRequest] = []
        identities: list[tuple[object, ...]] = []
        positions: dict[tuple[object, ...], int] = {}
        for draft in drafts:
            identity = _draft_identity(draft)
            pos = positions.get(identity)
            if pos is None:
                positions[identity] = len(distinct)
                distinct.append(draft)
                identities.append(identity)
            else:
                distinct[pos] = _merge_draft_metadata(distinct[pos], draft)
        # Prioritize: (0) multi-source consensus, (1) latest thinking-conditioned self-fork, (2) external drafts.
        order = sorted(
            range(len(distinct)),
            key=lambda i: (
                0 if len(distinct[i].metadata.get("sources") or ()) > 1
                else 1 if identities[i] in self_ids
                else 2,
                i,
            ),
        )
        metadata: dict[str, Any] = {"sources": "unified"}
        if not wait_for_active:
            metadata["wait_for_active"] = False
        return DraftBundle(request_id=request_id, drafts=tuple(distinct[i] for i in order), metadata=metadata)


def install_self_speculation_routes(
    app: Any,
    control_plane: SelfSpeculationControlPlane,
    *,
    prefix: str = "/self-speculation",
    provider: bool = False,
    prewarmed_context: bool = False,
) -> bool:
    """Install the portable agent-facing candidate/fork/clear protocol."""
    if not prefix.startswith("/") or prefix.endswith("/"):
        raise ValueError("route prefix must start with '/' and not end with '/'")
    state = getattr(app, "state", None)
    add_api_route = getattr(app, "add_api_route", None)
    if state is None or not callable(add_api_route):
        raise TypeError("app must be a FastAPI-compatible application")
    marker = "_self_speculation_control_plane_routes"
    if getattr(state, marker, False):
        return False
    try:
        from fastapi import HTTPException, Request, Response
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("control-plane routes require: pip install 'self-speculation[server]'") from error

    async def _guard(coro: Any) -> Any:
        try:
            return await coro
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ControlRequestClosedError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    async def _json_body(request: Request) -> Mapping[str, Any]:
        try:
            payload = json_loads(await request.body())
        except Exception as error:
            raise HTTPException(status_code=422, detail=f"invalid JSON body: {error}") from error
        if not isinstance(payload, Mapping):
            raise HTTPException(status_code=422, detail="request body must be a JSON object")
        return payload

    def _json_response(payload: Any) -> Response:
        return Response(content=json_dumps_bytes(payload), media_type="application/json")

    def receipt_payload(receipt: DraftReceipt) -> Response:
        return _json_response({
            "request_id": receipt.request_id, "registered": receipt.registered,
            "draft_token_count": receipt.draft_token_count, "accepted_token_count": receipt.accepted_token_count,
            "details": dict(receipt.details),
        })

    async def candidates(request: Request) -> Response:
        return receipt_payload(await _guard(control_plane.submit_candidates(await _json_body(request))))

    async def fork(request: Request) -> Response:
        payload = await _json_body(request)
        options = payload.get("options")
        if not (isinstance(options, Mapping) and options.get("stream") is True):
            return receipt_payload(await _guard(control_plane.fork(payload)))
        from fastapi.responses import StreamingResponse

        continuous = bool(options.get("continuous") is True and control_plane.fork_runner is not None)
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        stream_closed = False
        emitted = 0
        seen_by_attempt: dict[int, set[bytes]] = {}
        primary_calls_by_attempt: dict[int, list[bytes]] = {}

        def _serialize_receipt(receipt: DraftReceipt) -> dict[str, Any]:
            return {
                "request_id": receipt.request_id,
                "registered": receipt.registered,
                "draft_token_count": receipt.draft_token_count,
                "accepted_token_count": receipt.accepted_token_count,
                "details": dict(receipt.details),
            }

        def _emit_call(call: ToolCall, attempt: int | None = None, branch: str = "primary", position: int | None = None) -> None:
            nonlocal emitted
            if stream_closed:
                return
            pos = call.index if position is None else position
            if continuous:
                bucket = seen_by_attempt.setdefault(attempt or 0, set())
                sig = json_dumps_bytes({"b": branch, "p": pos, "n": call.name, "a": call.arguments}, sort_keys=True)
                if sig in bucket:
                    return
                bucket.add(sig)
                if branch == "primary":
                    primary_calls_by_attempt.setdefault(attempt or 0, []).append(
                        json_dumps_bytes({"p": pos, "n": call.name, "a": call.arguments}, sort_keys=True)
                    )
            queue.put_nowait(
                json_dumps_bytes({
                    "event": "tool_call",
                    "index": emitted,
                    **({"attempt": attempt} if attempt is not None else {}),
                    "branch": branch,
                    "position": pos,
                    "call": {
                        "name": call.name,
                        "arguments": call.arguments,
                        "index": pos,
                        **({"call_id": call.call_id} if call.call_id is not None else {}),
                        **({"format": call.format} if call.format is not None else {}),
                    },
                }) + b"\n"
            )
            emitted += 1

        async def _run_fork() -> None:
            try:
                if not continuous:
                    receipt = await control_plane.fork(
                        payload,
                        on_tool_call_event=lambda call, br, pos: _emit_call(call, None, br, pos),
                    )
                    queue.put_nowait(json_dumps_bytes({"event": "done", "receipt": _serialize_receipt(receipt)}) + b"\n")
                    return
                runner = control_plane.fork_runner
                assert runner is not None
                req_id = _payload_request_id(payload)
                raw_wait_ms = options.get("prewarm_wait_ms")
                wait_s = (
                    float(raw_wait_ms) / 1000.0
                    if isinstance(raw_wait_ms, (int, float)) and not isinstance(raw_wait_ms, bool) and raw_wait_ms > 0
                    else runner.prewarm_wait_s
                )
                base_snap = dict(payload.get("snapshot") or {}) if isinstance(payload.get("snapshot"), Mapping) else {}
                attempt = _positive_integer(base_snap.get("attempt"), field="snapshot.attempt", fallback=1)
                envelope_seqs = await runner.reasoning_envelope_sequences()
                close_seqs = tuple(dict.fromkeys(close_ids for _, close_ids in envelope_seqs))
                open_seqs = tuple(dict.fromkeys(open_ids for open_ids, _ in envelope_seqs))
                boundary_seqs = await runner.tool_boundary_sequences(payload)
                covered_close_end = -1
                wait_after_len = 0
                last_receipt: DraftReceipt | None = None
                seen_primary_by_env: dict[tuple[tuple[int, ...] | None, int, int], set[tuple[bytes, ...]]] = {}
                paused_reasoning_env: tuple[tuple[int, ...] | None, int, int] | None = None
                attempted_failed_prefix: _ForkPrefixVersion | None = None

                def _emit_secondary_ready(sec_attempt: int, sec_drafts: tuple[DraftRequest, ...]) -> None:
                    if stream_closed or not sec_drafts:
                        return
                    branch_receipt = _receipt_with_bundle_observation(
                        DraftReceipt(
                            request_id=req_id,
                            registered=False,
                            draft_token_count=max((len(d.token_ids) for d in sec_drafts), default=0),
                            details={"d3_async": True},
                        ),
                        DraftBundle(request_id=req_id, drafts=sec_drafts),
                    )
                    queue.put_nowait(
                        json_dumps_bytes({
                            "event": "branch_done",
                            "attempt": sec_attempt,
                            "branches": list(_serialize_fork_branches(sec_drafts, sec_attempt)),
                            "receipt": _serialize_receipt(branch_receipt),
                        }) + b"\n"
                    )

                while True:
                    cur_prefix = runner.current_prefix_version(req_id, envelope_seqs, boundary_seqs)
                    if cur_prefix is not None and cur_prefix.tool_boundary_pos >= 0:
                        break
                    cur_active = cur_prefix.active_close if cur_prefix is not None else None
                    cur_close_end = cur_prefix.last_close_end if cur_prefix is not None else -1
                    cur_env = cur_prefix.envelope_key if cur_prefix is not None else (None, -1, -1)
                    wake_from = cur_prefix.token_count if cur_prefix is not None else 0

                    # Process any reasoning close not yet covered by a successful post-close fork
                    # (and not already attempted unsuccessfully on this exact prefix).
                    unhandled_close = (
                        cur_prefix is not None
                        and cur_active is None
                        and cur_close_end >= 0
                        and cur_close_end > covered_close_end
                        and cur_prefix != attempted_failed_prefix
                        and runner.is_actor_ready(req_id)
                    )
                    if not unhandled_close:
                        if cur_active is not None:
                            wake_seqs: tuple[tuple[int, ...], ...] = (cur_active,)
                            wait_min_len: int | None = None if paused_reasoning_env == cur_env else wait_after_len
                        elif cur_close_end >= 0 and cur_close_end <= covered_close_end:
                            wake_seqs = (*boundary_seqs, *open_seqs)
                            wait_min_len = None
                        elif attempt == 1:
                            wake_seqs = (*boundary_seqs, *close_seqs)
                            wait_min_len = wait_after_len
                        else:
                            wake_seqs = (*boundary_seqs, *open_seqs)
                            wait_min_len = None if paused_reasoning_env == cur_env else wait_after_len
                        cur_len = await runner.wait_for_actor_tokens(
                            req_id,
                            wait_min_len,
                            wait_s if attempt == 1 else None,
                            wake_on_sequences=wake_seqs,
                            wake_from=wake_from,
                        )
                        if cur_len is None:
                            break
                        cur_prefix = runner.current_prefix_version(req_id, envelope_seqs, boundary_seqs)
                        if cur_prefix is not None and cur_prefix.tool_boundary_pos >= 0:
                            break
                    else:
                        cur_len = cur_prefix.token_count

                    step_payload = {**payload, "snapshot": {**base_snap, "attempt": attempt}}
                    after_tokens: int | None = None
                    try:
                        receipt = await control_plane.fork(
                            step_payload,
                            on_tool_call_event=lambda call, br, pos, a=attempt: _emit_call(call, a, br, pos),
                            on_secondary_ready=_emit_secondary_ready,
                        )
                        last_receipt = receipt
                        raw_after = receipt.details.get("fork_after_tokens")
                        if isinstance(raw_after, int):
                            after_tokens = raw_after
                        copied = _ForkPrefixVersion.from_mapping(receipt.details.get("fork_prefix"))
                        if copied is not None:
                            if copied.active_close is None and copied.last_close_end >= 0:
                                covered_close_end = max(covered_close_end, copied.last_close_end)
                            cur_primary = tuple(primary_calls_by_attempt.get(attempt) or ())
                            if cur_primary and (copied.active_close is not None or copied.last_close_end < 0):
                                env_seen = seen_primary_by_env.setdefault(copied.envelope_key, set())
                                if cur_primary in env_seen:
                                    paused_reasoning_env = copied.envelope_key
                                else:
                                    env_seen.add(cur_primary)
                        attempted_failed_prefix = None
                        queue.put_nowait(
                            json_dumps_bytes({
                                "event": "attempt_done",
                                "attempt": attempt,
                                "branches": list(receipt.details.get("fork_branches") or ()),
                                "receipt": _serialize_receipt(receipt),
                            }) + b"\n"
                        )
                        if copied is None and not runner.has_exact_prompt_ids(req_id):
                            break
                    except ControlRequestClosedError:
                        break
                    except _ForkYieldedError:
                        # Yielded cleanly on reasoning close; loop immediately to pick up the post-close prefix.
                        attempted_failed_prefix = None
                    except _ForkEmptyError as err:
                        attempted_failed_prefix = err.prefix
                        if err.prefix is None and not runner.has_exact_prompt_ids(req_id):
                            break
                    except ValueError:
                        attempted_failed_prefix = None
                    wait_after_len = max(
                        cur_len,
                        runner.actor_token_count(req_id) if after_tokens is None else after_tokens,
                    )
                    attempt += 1
                queue.put_nowait(
                    json_dumps_bytes({
                        "event": "done",
                        **({"receipt": _serialize_receipt(last_receipt)} if last_receipt is not None else {}),
                    }) + b"\n"
                )
            except (TypeError, ValueError) as error:
                queue.put_nowait(json_dumps_bytes({"event": "error", "status": 422, "detail": str(error)}) + b"\n")
            except ControlRequestClosedError as error:
                queue.put_nowait(json_dumps_bytes({"event": "error", "status": 409, "detail": str(error)}) + b"\n")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                queue.put_nowait(json_dumps_bytes({"event": "error", "status": 503, "detail": str(error)}) + b"\n")
            finally:
                nonlocal stream_closed
                stream_closed = True
                queue.put_nowait(None)

        async def _stream():
            task = asyncio.create_task(_run_fork())
            try:
                while (line := await queue.get()) is not None:
                    yield line
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        return StreamingResponse(_stream(), media_type="application/x-ndjson")

    async def clear(request: Request) -> Response:
        request_id = str((await _json_body(request)).get("request_id") or "")
        verification = await _guard(control_plane.clear(request_id))
        return _json_response({
            "status": "cleared", "request_id": request_id,
            **({"verification": verification.to_mapping()} if verification is not None else {}),
        })

    async def capabilities() -> Response:
        runner = control_plane.fork_runner
        cached = bool(runner is not None and runner.max_cached_bases > 0)
        return _json_response({
            "capabilities": {
                "fork": runner is not None, "fork_stream": runner is not None, "fork_continuous": runner is not None,
                "candidates": True,
                "logprobs": bool(runner is not None and runner.engine.capabilities.logprobs), "provider": bool(provider),
            },
            "cached_context": cached, "prewarmed_context": bool(prewarmed_context and cached),
        })

    for fn in (candidates, fork, clear):
        fn.__annotations__["request"] = Request
    add_api_route(prefix + "/candidates", candidates, methods=["POST"])
    add_api_route(prefix + "/fork", fork, methods=["POST"])
    add_api_route(prefix + "/clear", clear, methods=["POST"])
    add_api_route(prefix + "/capabilities", capabilities, methods=["GET"])
    setattr(state, marker, True)
    return True


def _actor_request(request_id: str, payload: Mapping[str, Any], context: Mapping[str, Any]) -> InferenceRequest:
    model_payload, provider_payload = payload.get("model") or {}, context.get("provider_payload") or {}
    if not isinstance(model_payload, Mapping):
        raise ValueError("model must be an object")
    if not isinstance(provider_payload, Mapping):
        raise ValueError("context.provider_payload must be an object")
    model = str(provider_payload.get("model") or "").strip() or str(model_payload.get("id") or "").strip() or None
    raw_tools = provider_payload.get("tools", context.get("tools")) or []
    if not isinstance(raw_tools, list):
        raise ValueError("context.tools must be an array")
    prompt = context.get("prompt") if context.get("prompt") is not None else provider_payload.get("prompt")
    if prompt is not None:
        return InferenceRequest(prompt=str(prompt), model=model, tools=tuple(raw_tools), request_id=request_id)
    raw_messages = provider_payload.get("messages", context.get("messages")) or []
    if not isinstance(raw_messages, list):
        raise ValueError("context.messages must be an array")
    messages = list(raw_messages)
    if (system_prompt := str(context.get("system_prompt") or "")) and not provider_payload.get("messages"):
        messages.insert(0, {"role": "system", "content": system_prompt})
    return InferenceRequest(messages=tuple(messages), model=model, tools=tuple(raw_tools), request_id=request_id)


def _extract_template_kwargs(payload: Mapping[str, Any]) -> dict[str, Any]:
    kw = payload.get("chat_template_kwargs")
    out = dict(kw) if isinstance(kw, Mapping) else {}
    if payload.get("reasoning_effort") is not None and "reasoning_effort" not in out:
        out["reasoning_effort"] = payload["reasoning_effort"]
    return out


def _is_thinking_disabled(payload: Mapping[str, Any]) -> bool:
    kw = payload.get("chat_template_kwargs")
    if isinstance(kw, Mapping) and kw.get("enable_thinking") is False:
        return True
    effort = str(payload.get("reasoning_effort") or "").strip().lower()
    return effort in ("off", "none")


def _is_thinking_enabled(payload: Mapping[str, Any]) -> bool:
    kw = payload.get("chat_template_kwargs")
    if isinstance(kw, Mapping) and kw.get("enable_thinking") is True:
        return True
    effort = str(payload.get("reasoning_effort") or "").strip().lower()
    return effort in ("minimal", "low", "medium", "high", "xhigh")


def _conversation_root_key(payload: Mapping[str, Any]) -> tuple[str, bytes] | None:
    model = str(payload.get("model") or "").strip()
    messages = payload.get("messages")
    if not model or not isinstance(messages, list) or not messages:
        return None
    root_msgs: list[Any] = []
    for msg in messages:
        role = msg.get("role") if isinstance(msg, Mapping) else None
        if role in ("assistant", "tool"):
            break
        root_msgs.append(msg)
    if not root_msgs:
        return None
    try:
        digest = hashlib.sha256(json_dumps_bytes({"m": root_msgs, "t": payload.get("tools") or []}, sort_keys=True)).digest()
    except (TypeError, ValueError):
        return None
    return (model, digest)


def _chat_prefix_signature(payload: Mapping[str, Any]) -> tuple[str, bytes] | None:
    model = str(payload.get("model") or "").strip()
    messages = payload.get("messages")
    if not model or not isinstance(messages, list):
        return None
    tools = payload.get("tools") or []
    try:
        digest = hashlib.sha256(json_dumps_bytes({"m": messages, "t": tools}, sort_keys=True)).digest()
    except (TypeError, ValueError):
        return None
    return (model, digest)


def _is_request_not_active_error(error: Exception) -> bool:
    return getattr(getattr(error, "response", None), "status_code", None) == 409 or type(error).__name__ == "VLLMRequestNotActiveError"


def _payload_request_id(payload: Mapping[str, Any]) -> str:
    if not (request_id := str(payload.get("request_id") or "").strip()):
        raise ValueError("request_id must not be empty")
    return request_id


def _draft_identity(draft: DraftRequest) -> tuple[object, ...]:
    b = draft.boundary
    return (
        ("tokens", draft.token_ids) if draft.token_ids else ("text", draft.text),
        ("tokens", b.token_ids) if (b is not None and b.token_ids) else ("text", b.text if b is not None else ""),
        draft.prompt_token_count,
    )


def _metadata_array(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def _unique_metadata(values: tuple[Any, ...]) -> tuple[Any, ...]:
    if len(values) <= 1:
        return values
    unique, seen = [], set()
    for value in values:
        try:
            key: bytes | str = json_dumps_bytes(value, sort_keys=True)
        except (TypeError, ValueError):
            key = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=repr)
        if key not in seen:
            seen.add(key)
            unique.append(value)
    return tuple(unique)


def _merge_draft_metadata(primary: DraftRequest, duplicate: DraftRequest) -> DraftRequest:
    sources = tuple(sorted({
        str(s)
        for s in (*_metadata_array(primary.metadata.get("sources")), *_metadata_array(duplicate.metadata.get("sources")))
        if str(s)
    }))
    metadata: dict[str, Any] = {
        **dict(primary.metadata),
        "sources": sources,
        "source_count": len(sources),
        "candidate_ids": _unique_metadata(
            tuple(v for v in (primary.metadata.get("candidate_id"), duplicate.metadata.get("candidate_id")) if v is not None)
            + _metadata_array(primary.metadata.get("candidate_ids")) + _metadata_array(duplicate.metadata.get("candidate_ids"))
        ),
    }
    if provenance := _unique_metadata(_metadata_array(primary.metadata.get("provenance")) + _metadata_array(duplicate.metadata.get("provenance"))):
        metadata["provenance"] = provenance
    if action_ids := _unique_metadata(
        tuple(v for v in (primary.metadata.get("action_identity"), duplicate.metadata.get("action_identity")) if v is not None)
        + _metadata_array(primary.metadata.get("action_identities")) + _metadata_array(duplicate.metadata.get("action_identities"))
    ):
        metadata["action_identities"] = action_ids
    if isinstance(fork := duplicate.metadata.get("fork") or primary.metadata.get("fork"), Mapping):
        metadata["fork"] = dict(fork)
    p_attempt = primary.metadata.get("origin_attempt")
    d_attempt = duplicate.metadata.get("origin_attempt")
    p_int = p_attempt if isinstance(p_attempt, int) and not isinstance(p_attempt, bool) else None
    d_int = d_attempt if isinstance(d_attempt, int) and not isinstance(d_attempt, bool) else None
    if d_int is not None and (p_int is None or d_int >= p_int):
        metadata["origin_attempt"] = d_int
        if isinstance(d_branch := duplicate.metadata.get("branch"), str) and d_branch:
            metadata["branch"] = d_branch
    elif p_int is not None:
        metadata["origin_attempt"] = p_int
        if isinstance(p_branch := primary.metadata.get("branch"), str) and p_branch:
            metadata["branch"] = p_branch
    return replace(primary, metadata=metadata)


def _serialize_fork_branches(
    drafts: Sequence[DraftRequest], default_attempt: int | None = None
) -> tuple[dict[str, Any], ...]:
    """Serialize unmerged fork branches independently from D3 token deduplication."""
    out: list[dict[str, Any]] = []
    for draft in drafts:
        if not draft.tool_calls:
            continue
        meta = draft.metadata
        raw_attempt = meta.get("origin_attempt")
        attempt = (
            raw_attempt
            if isinstance(raw_attempt, int) and not isinstance(raw_attempt, bool)
            else default_attempt
        )
        branch = meta.get("branch") if isinstance(meta.get("branch"), str) and meta.get("branch") else "primary"
        calls = tuple(
            {
                "name": c.name,
                "arguments": c.arguments,
                "index": pos,
                "position": pos,
                "format": c.format,
                **({"call_id": c.call_id} if c.call_id is not None else {}),
            }
            for pos, c in enumerate(draft.tool_calls)
        )
        entry: dict[str, Any] = {"branch": branch, "calls": calls}
        if attempt is not None:
            entry["attempt"] = attempt
        if isinstance(fork := meta.get("fork"), Mapping):
            entry["fork"] = dict(fork)
        out.append(entry)
    return tuple(out)


def _receipt_with_bundle_observation(receipt: DraftReceipt, bundle: DraftBundle) -> DraftReceipt:
    candidates = tuple(_draft_observation(draft) for draft in bundle.drafts)
    return replace(
        receipt,
        details={**dict(receipt.details), "bundle": {"candidate_count": len(candidates), "candidates": candidates}},
    )


def _draft_observation(draft: DraftRequest) -> dict[str, Any]:
    meta = draft.metadata
    cid = meta.get("candidate_id")
    obs: dict[str, Any] = {
        "candidate_ids": _unique_metadata((() if cid is None else (cid,)) + _metadata_array(meta.get("candidate_ids"))),
        "sources": _metadata_array(meta.get("sources")),
        "draft_token_count": len(draft.token_ids),
        "tool_calls": tuple(
            {
                "name": c.name,
                "arguments": c.arguments,
                "index": c.index,
                "format": c.format,
                **({"call_id": c.call_id} if c.call_id is not None else {}),
            }
            for c in draft.tool_calls
        ),
    }
    if provenance := _metadata_array(meta.get("provenance")):
        obs["provenance"] = provenance
    for key in ("score", "profile", "fork"):
        if isinstance(val := meta.get(key), Mapping):
            obs[key] = dict(val)
    if isinstance(origin_attempt := meta.get("origin_attempt"), int) and not isinstance(origin_attempt, bool):
        obs["origin_attempt"] = origin_attempt
    if isinstance(branch := meta.get("branch"), str) and branch:
        obs["branch"] = branch
    aid = meta.get("action_identity")
    if action_ids := _unique_metadata((() if aid is None else (aid,)) + _metadata_array(meta.get("action_identities"))):
        obs["action_identities"] = action_ids
    return obs


def parse_logprob_token_id(key: str, encode_tokens: Any = None) -> int | None:
    """Resolve an OpenAI/vLLM logprob map key (``token_id:<int>`` or token string) to a single token ID."""
    if key.startswith("token_id:"):
        try:
            return int(key[9:])
        except ValueError:
            return None
    if encode_tokens is not None:
        ids = encode_tokens(key)
        if len(ids) == 1:
            return int(ids[0])
    return None


class StreamingLogprobBranchSelector:
    """Exact branch-and-bound online selector for greedy logprob tree branching.

    Under greedy decoding (p_chosen >= p_alt and p_chosen + p_alt <= 1), every
    future alternative at any step s > t has log-probability <= -ln(2), so its
    joint prefix score is bounded above by cum_lp(t + 1) - ln(2). Any distinct
    seen position outside a pending close-tag suffix whose best actionable
    alternative meets this exact upper bound (and exceeds any held-back suffix
    position) is provably optimal and emitted immediately while streaming.
    """

    __slots__ = (
        "_decode_token",
        "_limit",
        "_close_text",
        "_trim_close",
        "_cum_lp",
        "_step_texts",
        "_pos_best",
        "_remainder",
        "_emitted_pos",
        "_emitted_count",
        "_finished",
    )

    def __init__(
        self, decode_token: Any, *, limit: int, close_text: str = "", trim_close: bool = True
    ) -> None:
        self._decode_token = decode_token
        self._limit = max(0, int(limit))
        self._close_text = close_text
        self._trim_close = trim_close
        self._cum_lp = 0.0
        self._step_texts: list[str] = []
        self._pos_best: dict[int, tuple[float, int, int, str]] = {}
        self._remainder: list[tuple[float, int, int, str]] = []
        self._emitted_pos: set[int] = set()
        self._emitted_count = 0
        self._finished = False

    def _hold_from(self) -> int:
        n = len(self._step_texts)
        if not self._close_text or not self._trim_close:
            return n
        tail = ""
        hold = n
        close_len = len(self._close_text)
        for idx in range(n - 1, -1, -1):
            tail = self._step_texts[idx] + tail
            if self._close_text in tail:
                return idx
            if tail and self._close_text.startswith(tail):
                hold = idx
            if len(tail) >= close_len:
                break
        return hold

    @property
    def saturated(self) -> bool:
        return self._finished or self._emitted_count >= self._limit

    def feed(
        self,
        chosen_id: int,
        chosen_text: str,
        chosen_lp: float,
        top_alts: Mapping[int, float],
        *,
        certify: bool = True,
    ) -> list[tuple[int, int, str]]:
        if self.saturated:
            return []
        pos = len(self._step_texts)
        self._step_texts.append(chosen_text)
        chosen_norm = chosen_text.strip()
        step_alts: list[tuple[float, int, int, str]] = []
        for alt_id, alt_lp in top_alts.items():
            if alt_id == chosen_id:
                continue
            alt_text = str(self._decode_token(alt_id) or "")
            if (
                not alt_text
                or alt_text.strip() == chosen_norm
                or (self._close_text and self._close_text in alt_text)
                or any(marker in alt_text for marker in NON_ACTIONABLE_BRANCH_MARKERS)
            ):
                continue
            step_alts.append((self._cum_lp + float(alt_lp), pos, alt_id, alt_text))
        if step_alts:
            step_alts.sort(key=lambda item: item[0], reverse=True)
            self._pos_best[pos] = step_alts[0]
            if len(step_alts) > 1:
                self._remainder.extend(step_alts[1:])
        self._cum_lp += min(0.0, float(chosen_lp))
        if not certify or self._emitted_count >= self._limit or not self._pos_best:
            return []
        hold = self._hold_from()
        blocked_ub = self._cum_lp + GREEDY_ALT_MAX_LOGPROB
        for p, item in self._pos_best.items():
            if p >= hold and p not in self._emitted_pos and item[0] > blocked_ub:
                blocked_ub = item[0]
        ready = [
            item
            for p, item in self._pos_best.items()
            if p < hold and p not in self._emitted_pos and item[0] >= blocked_ub
        ]
        if not ready:
            return []
        ready.sort(key=lambda item: (-item[0], item[1]))
        out: list[tuple[int, int, str]] = []
        for _, p, alt_id, alt_text in ready:
            if self._emitted_count >= self._limit:
                break
            self._emitted_pos.add(p)
            self._emitted_count += 1
            out.append((p, alt_id, alt_text))
        return out

    def finish(self, *, competitive_only: bool = False) -> list[tuple[int, int, str]]:
        if self._finished:
            return []
        self._finished = True
        if self._emitted_count >= self._limit or not self._step_texts:
            return []
        trimmed_len = len(self._step_texts)
        if self._close_text and self._trim_close:
            tail = ""
            for idx in range(trimmed_len - 1, -1, -1):
                tail = self._step_texts[idx] + tail
                if self._close_text in tail:
                    trimmed_len = idx if idx > 0 else trimmed_len
                    break
        floor = (self._cum_lp + GREEDY_ALT_MAX_LOGPROB) if competitive_only else None
        remaining_best = [
            item
            for p, item in self._pos_best.items()
            if p < trimmed_len and p not in self._emitted_pos and (floor is None or item[0] >= floor)
        ]
        remaining_best.sort(key=lambda item: (-item[0], item[1]))
        out: list[tuple[int, int, str]] = []
        for _, p, alt_id, alt_text in remaining_best:
            if self._emitted_count >= self._limit:
                return out
            self._emitted_pos.add(p)
            self._emitted_count += 1
            out.append((p, alt_id, alt_text))
        if self._emitted_count < self._limit and self._remainder:
            extras = [
                item
                for item in self._remainder
                if item[1] < trimmed_len and (floor is None or item[0] >= floor)
            ]
            extras.sort(key=lambda item: (-item[0], item[1]))
            for _, p, alt_id, alt_text in extras:
                if self._emitted_count >= self._limit:
                    break
                self._emitted_count += 1
                out.append((p, alt_id, alt_text))
        return out


__all__ = [
    "CandidateBundleBuilder",
    "ControlRequestClosedError",
    "SelfSpeculationControlPlane",
    "SnapshotForkRunner",
    "StreamingLogprobBranchSelector",
    "install_self_speculation_routes",
    "parse_logprob_token_id",
]
