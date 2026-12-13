"""Portable protocol for feeding a speculative action back to an engine."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Protocol, runtime_checkable

from ..models import InferenceRequest, ToolCall


DraftFormatter = Callable[[tuple[ToolCall, ...]], str | Awaitable[str]]
DraftTokenizer = Callable[[str], list[int] | tuple[int, ...] | Awaitable[list[int] | tuple[int, ...]]]
PromptLengthResolver = Callable[[InferenceRequest], int | Awaitable[int]]
BoundaryResolver = Callable[[tuple[ToolCall, ...]], "DraftBoundary | None"]


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


@dataclass(frozen=True, slots=True)
class DraftBoundary:
    """Tool-call boundary at which an engine should offer the draft."""

    text: str | None = None
    token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "token_ids", tuple(self.token_ids))
        if not self.text and not self.token_ids:
            raise ValueError("draft boundary needs text or token_ids")


@dataclass(frozen=True, slots=True)
class DraftRequest:
    """A speculative continuation registered against one active main request."""

    request_id: str
    text: str = ""
    token_ids: tuple[int, ...] = ()
    boundary: DraftBoundary | None = None
    prompt_token_count: int | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "token_ids", tuple(self.token_ids))
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))
        if not self.request_id.strip():
            raise ValueError("draft request_id must not be empty")
        if not self.text and not self.token_ids:
            raise ValueError("draft needs text or token_ids")
        if self.prompt_token_count is not None and self.prompt_token_count < 0:
            raise ValueError("prompt_token_count must be non-negative")


@dataclass(frozen=True, slots=True)
class DraftBundle:
    """Ordered alternative continuations for one active main request."""

    request_id: str
    drafts: tuple[DraftRequest, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "drafts", tuple(self.drafts))
        if not self.request_id.strip():
            raise ValueError("draft bundle request_id must not be empty")
        if not self.drafts:
            raise ValueError("draft bundle must contain at least one draft")
        if any(draft.request_id != self.request_id for draft in self.drafts):
            raise ValueError("every bundled draft must use the bundle request_id")


@dataclass(frozen=True, slots=True)
class DraftReceipt:
    request_id: str
    registered: bool
    draft_token_count: int | None = None
    accepted_token_count: int | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DraftVerificationStep:
    """Observed target verification for one offered candidate suffix."""

    drafted_tokens: int
    accepted_tokens: int
    candidate_index: int = 0
    candidate_id: str | None = None
    candidate_ids: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        cids = tuple(
            dict.fromkeys(
                v.strip()
                for v in (*(() if self.candidate_id is None else (self.candidate_id,)), *self.candidate_ids)
                if v.strip()
            )
        )
        object.__setattr__(self, "candidate_ids", cids)
        object.__setattr__(self, "sources", tuple(dict.fromkeys(v.strip() for v in self.sources if v.strip())))
        if self.drafted_tokens <= 0:
            raise ValueError("drafted_tokens must be positive")
        if self.accepted_tokens < 0:
            raise ValueError("accepted_tokens must be non-negative")
        if self.accepted_tokens > self.drafted_tokens:
            raise ValueError("accepted_tokens cannot exceed drafted_tokens")
        if self.candidate_index < 0:
            raise ValueError("candidate_index must be non-negative")

    @property
    def rejected_tokens(self) -> int:
        return self.drafted_tokens - self.accepted_tokens

    def to_mapping(self) -> dict[str, Any]:
        return {
            "candidate_index": self.candidate_index,
            "candidate_id": self.candidate_id,
            "drafted_tokens": self.drafted_tokens,
            "accepted_tokens": self.accepted_tokens,
            "rejected_tokens": self.rejected_tokens,
            **({"candidate_ids": list(self.candidate_ids)} if self.candidate_ids else {}),
            **({"sources": list(self.sources)} if self.sources else {}),
        }


@dataclass(frozen=True, slots=True)
class DraftVerificationOutcome:
    """Per-request D3 acceptance telemetry collected by the target adapter."""

    request_id: str
    steps: tuple[DraftVerificationStep, ...] = ()
    unresolved_proposals: int = 0
    unresolved_draft_tokens: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.request_id.strip():
            raise ValueError("verification request_id must not be empty")
        if self.unresolved_proposals < 0 or self.unresolved_draft_tokens < 0:
            raise ValueError("unresolved verification metrics must be non-negative")

    @property
    def proposed_tokens(self) -> int:
        return sum(step.drafted_tokens for step in self.steps)

    @property
    def accepted_tokens(self) -> int:
        return sum(step.accepted_tokens for step in self.steps)

    @property
    def rejected_tokens(self) -> int:
        return self.proposed_tokens - self.accepted_tokens

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_tokens / self.proposed_tokens if self.proposed_tokens else 0.0

    @property
    def mean_acceptance_length(self) -> float:
        return 1.0 + self.accepted_tokens / len(self.steps) if self.steps else 1.0

    def to_mapping(self) -> dict[str, Any]:
        return {
            "num_spec_steps": len(self.steps),
            "num_draft_tokens": self.proposed_tokens,
            "num_accepted_draft_tokens": self.accepted_tokens,
            "num_rejected_draft_tokens": self.rejected_tokens,
            "draft_acceptance_rate": self.acceptance_rate,
            "mean_acceptance_length": self.mean_acceptance_length,
            "per_step_drafted": [step.drafted_tokens for step in self.steps],
            "per_step_accepted": [step.accepted_tokens for step in self.steps],
            "steps": [step.to_mapping() for step in self.steps],
            "unresolved_proposals": self.unresolved_proposals,
            "unresolved_draft_tokens": self.unresolved_draft_tokens,
        }

    @classmethod
    def from_mapping(cls, request_id: str, value: Mapping[str, Any]) -> "DraftVerificationOutcome":
        raw_steps = value.get("steps")
        if raw_steps is None:
            drafted = value.get("per_step_drafted") or ()
            accepted = value.get("per_step_accepted") or ()
            if not isinstance(drafted, (list, tuple)) or not isinstance(accepted, (list, tuple)):
                raise ValueError("verification per-step metrics must be arrays")
            if len(drafted) != len(accepted):
                raise ValueError("verification per-step metrics must align")
            raw_steps = tuple({"drafted_tokens": d, "accepted_tokens": a} for d, a in zip(drafted, accepted))
        if not isinstance(raw_steps, (list, tuple)):
            raise ValueError("verification.steps must be an array")
        steps = []
        for raw_step in raw_steps:
            if not isinstance(raw_step, Mapping):
                raise ValueError("every verification step must be an object")
            cids = raw_step.get("candidate_ids") or ()
            srcs = raw_step.get("sources") or ()
            if not isinstance(cids, (list, tuple)):
                raise ValueError("verification candidate_ids must be an array")
            if not isinstance(srcs, (list, tuple)):
                raise ValueError("verification sources must be an array")
            cid_val = raw_step.get("candidate_id")
            steps.append(DraftVerificationStep(
                drafted_tokens=int(raw_step.get("drafted_tokens") or 0),
                accepted_tokens=int(raw_step.get("accepted_tokens") or 0),
                candidate_index=int(raw_step.get("candidate_index") or 0),
                candidate_id=str(cid_val) if cid_val is not None else None,
                candidate_ids=tuple(str(v) for v in cids),
                sources=tuple(str(v) for v in srcs),
            ))
        outcome = cls(
            request_id=request_id, steps=tuple(steps),
            unresolved_proposals=int(value.get("unresolved_proposals") or 0),
            unresolved_draft_tokens=int(value.get("unresolved_draft_tokens") or 0),
        )
        for field_name, observed in (
            ("num_spec_steps", len(outcome.steps)),
            ("num_draft_tokens", outcome.proposed_tokens),
            ("num_accepted_draft_tokens", outcome.accepted_tokens),
            ("num_rejected_draft_tokens", outcome.rejected_tokens),
        ):
            if field_name in value and int(value[field_name]) != observed:
                raise ValueError(f"verification.{field_name} does not match per-step metrics")
        return outcome


@runtime_checkable
class DraftFeedback(Protocol):
    """Replace the ordered D3 candidates for one active target request."""

    name: str

    async def submit(self, bundle: DraftBundle) -> DraftReceipt: ...

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None: ...


@runtime_checkable
class DraftBuilder(Protocol):
    async def build(
        self, tool_calls: tuple[ToolCall, ...], main_request: InferenceRequest, fork_request: InferenceRequest
    ) -> DraftRequest: ...


@dataclass(slots=True)
class DraftBuildCache:
    """Shared deterministic cache for tokenized draft text and boundaries across producers."""

    max_entries: int = 512
    max_boundaries: int = 64
    _drafts: dict[tuple[object, ...], tuple[str, tuple[int, ...], DraftBoundary | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    _tokens: dict[tuple[object, ...], tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)
    _boundaries: dict[tuple[object, ...], tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)

    def get_draft(self, key: tuple[object, ...]) -> tuple[str, tuple[int, ...], DraftBoundary | None] | None:
        hit = self._drafts.pop(key, None)
        if hit is not None:
            self._drafts[key] = hit
        return hit

    def put_draft(
        self, key: tuple[object, ...], value: tuple[str, tuple[int, ...], DraftBoundary | None]
    ) -> None:
        if self.max_entries <= 0:
            return
        self._drafts.pop(key, None)
        self._drafts[key] = value
        while len(self._drafts) > self.max_entries:
            self._drafts.pop(next(iter(self._drafts)))

    def get_tokens(self, key: tuple[object, ...]) -> tuple[int, ...] | None:
        hit = self._tokens.pop(key, None)
        if hit is not None:
            self._tokens[key] = hit
        return hit

    def put_tokens(self, key: tuple[object, ...], token_ids: tuple[int, ...]) -> None:
        if self.max_entries <= 0:
            return
        self._tokens.pop(key, None)
        self._tokens[key] = token_ids
        while len(self._tokens) > self.max_entries:
            self._tokens.pop(next(iter(self._tokens)))

    def get_boundary(self, key: str | tuple[object, ...]) -> tuple[int, ...] | None:
        k = (key,) if isinstance(key, str) else key
        return self._boundaries.get(k)

    def put_boundary(self, key: str | tuple[object, ...], token_ids: tuple[int, ...]) -> None:
        k = (key,) if isinstance(key, str) else key
        if token_ids and len(self._boundaries) < self.max_boundaries:
            self._boundaries[k] = token_ids


@dataclass(slots=True)
class ToolCallDraftBuilder:
    formatter: DraftFormatter
    tokenizer: DraftTokenizer | None = None
    boundary_resolver: BoundaryResolver | None = None
    prompt_length_resolver: PromptLengthResolver | None = None
    max_draft_tokens: int | None = None
    build_cache: DraftBuildCache | None = None
    cache_scope: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        if self.max_draft_tokens is not None and self.max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")

    async def build(
        self, tool_calls: tuple[ToolCall, ...], main_request: InferenceRequest, fork_request: InferenceRequest
    ) -> DraftRequest:
        prompt_token_count: int | None = None
        if self.prompt_length_resolver is not None:
            prompt_token_count = int(await _resolve(self.prompt_length_resolver(main_request)))
        elif "prompt_token_count" in main_request.extra:
            prompt_token_count = int(main_request.extra["prompt_token_count"])
        return await self.build_for_request(
            tool_calls,
            request_id=main_request.request_id,
            prompt_token_count=prompt_token_count,
            metadata={"fork_request_id": fork_request.request_id, "formats": tuple(c.format for c in tool_calls)},
        )

    def _formatter_cache_key(self, tool_calls: tuple[ToolCall, ...]) -> tuple[object, ...] | None:
        if self.build_cache is None or self.build_cache.max_entries <= 0:
            return None
        key_fn = getattr(self.formatter, "cache_key", None)
        if not callable(key_fn):
            return None
        fmt_key = key_fn(tool_calls)
        if fmt_key is None:
            return None
        return (*self.cache_scope, self.max_draft_tokens, self.tokenizer is not None, fmt_key)

    async def build_for_request(
        self,
        tool_calls: tuple[ToolCall, ...],
        *,
        request_id: str,
        prompt_token_count: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> DraftRequest:
        """Build a concrete-action draft without requiring a fork request."""
        if not tool_calls:
            raise ValueError("cannot build a draft without tool calls")
        cache_key = self._formatter_cache_key(tool_calls)
        cached = self.build_cache.get_draft(cache_key) if (cache_key is not None and self.build_cache is not None) else None
        if cached is not None:
            text, token_ids, boundary = cached
            return DraftRequest(
                request_id=request_id, text=text, token_ids=token_ids, boundary=boundary,
                prompt_token_count=prompt_token_count, tool_calls=tool_calls,
                metadata={"formats": tuple(c.format for c in tool_calls), **dict(metadata or {})},
            )
        text = await _resolve(self.formatter(tool_calls))
        if not isinstance(text, str) or not text:
            raise TypeError("draft formatter must return a non-empty string")
        token_ids: tuple[int, ...] = ()
        if self.tokenizer is not None:
            tok_key = (*self.cache_scope, self.max_draft_tokens, text)
            cached_toks = self.build_cache.get_tokens(tok_key) if self.build_cache is not None else None
            if cached_toks is not None:
                token_ids = cached_toks
            else:
                token_ids = tuple(int(item) for item in await _resolve(self.tokenizer(text)))
                if self.max_draft_tokens is not None:
                    token_ids = token_ids[: self.max_draft_tokens]
                if self.build_cache is not None:
                    self.build_cache.put_tokens(tok_key, token_ids)
        boundary = self.boundary_resolver(tool_calls) if self.boundary_resolver is not None else None
        if boundary is not None and boundary.text and not boundary.token_ids and self.tokenizer is not None:
            b_key = (*self.cache_scope, boundary.text)
            encoded_boundary = self.build_cache.get_boundary(b_key) if self.build_cache is not None else None
            if not encoded_boundary:
                encoded_boundary = tuple(int(item) for item in await _resolve(self.tokenizer(boundary.text)))
                if not encoded_boundary:
                    raise ValueError("draft boundary tokenized to an empty sequence")
                if self.build_cache is not None:
                    self.build_cache.put_boundary(b_key, encoded_boundary)
            boundary = DraftBoundary(text=boundary.text, token_ids=encoded_boundary)
        if cache_key is not None and self.build_cache is not None:
            self.build_cache.put_draft(cache_key, (text, token_ids, boundary))
        return DraftRequest(
            request_id=request_id, text=text, token_ids=token_ids, boundary=boundary,
            prompt_token_count=prompt_token_count, tool_calls=tool_calls,
            metadata={"formats": tuple(c.format for c in tool_calls), **dict(metadata or {})},
        )
