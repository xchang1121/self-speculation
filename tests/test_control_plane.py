from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator, Sequence

import httpx
from fastapi import FastAPI

from self_speculation import (
    CandidateBundleBuilder,
    ControlRequestClosedError,
    DraftBundle,
    DraftReceipt,
    DraftVerificationOutcome,
    DraftVerificationStep,
    EngineCacheReuseError,
    EngineCapabilities,
    InferenceRequest,
    SelfSpeculationControlPlane,
    SnapshotForkRunner,
    StreamChunk,
    install_self_speculation_routes,
)


def tokenize(text: str) -> list[int]:
    return [ord(ch) for ch in text]


class FakeFeedback:
    def __init__(self, *, fail_status: int | None = None, gate: asyncio.Event | None = None, verification: DraftVerificationOutcome | None = None) -> None:
        self.submitted: list[DraftBundle] = []
        self.cleared: list[str] = []
        self.fail_status, self.gate, self.verification = fail_status, gate, verification
        self.started = asyncio.Event()

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.fail_status is not None:
            err = RuntimeError("inactive")
            err.response = type("R", (), {"status_code": self.fail_status})()  # type: ignore[attr-defined]
            raise err
        self.submitted.append(bundle)
        return DraftReceipt(
            request_id=bundle.request_id, registered=True,
            draft_token_count=max((len(d.token_ids) for d in bundle.drafts), default=0),
            details={"candidate_count": len(bundle.drafts)},
        )

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        self.cleared.append(request_id)
        return self.verification


class FakeEngine:
    name = "fake-engine"

    def __init__(self, chunks: Sequence[StreamChunk] | None = None, *, capabilities: EngineCapabilities | None = None, gate: asyncio.Event | None = None, on_chunk: object | None = None) -> None:
        self.capabilities = capabilities or EngineCapabilities(
            prompt=True, chat=True, logprobs=True, prefix_cache=True, cache_read_reporting=True, stop_str_in_output=True,
        )
        self.chunks = list(chunks) if chunks is not None else [
            StreamChunk(
                text='read","arguments":{"path":"a.txt"}}\n</tool_call>', token_ids=(1, 2, 3, 4),
                finish_reason="stop", usage={"cache_read_tokens": 12, "prompt_tokens": 20},
            )
        ]
        self.gate, self.on_chunk, self.requests, self.started, self.closed = gate, on_chunk, [], asyncio.Event(), False

    async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            for idx, chunk in enumerate(self.chunks):
                if callable(self.on_chunk):
                    self.on_chunk(idx, request)
                yield chunk
        finally:
            self.closed = True


class CandidateBundleBuilderTest(unittest.IsolatedAsyncioTestCase):
    async def test_builds_caches_and_resolves_profiles(self) -> None:
        calls = 0
        def counting_tok(text: str) -> list[int]:
            nonlocal calls
            calls += 1
            return tokenize(text)

        builder = CandidateBundleBuilder(counting_tok, max_candidates=2, max_draft_tokens=64)
        payload = {
            "request_id": "req-1", "actor_profile": "qwen4_xml",
            "candidates": [{
                "id": "cand-a", "sources": ["pattern-aware"],
                "action_identity": {"version": 1, "predicted_action_id": "cand-a", "execution_action_id": "cand-a", "projected": False},
                "tool_call": {"name": "read", "arguments": {"path": "a.txt"}},
            }],
        }
        b1 = await builder.build(payload)
        first_calls = calls
        b2 = await builder.build(payload)
        self.assertEqual(calls, first_calls)
        self.assertEqual(b1.drafts[0].boundary.text, "<tool_call>")
        self.assertEqual(b1.drafts[0].token_ids, b2.drafts[0].token_ids)
        self.assertIn("<function=read>", b1.drafts[0].text)

        dsml = await builder.build({
            "request_id": "req-2", "actor_profile": "auto", "model": {"id": "deepseek-ai/DeepSeek-V4"},
            "candidates": [{"id": "c", "tool_call": {"name": "read", "arguments": {"path": "x"}}}],
        })
        self.assertEqual(dsml.drafts[0].metadata["profile"]["profile"]["id"], "deepseek_v4_dsml")
        with self.assertRaisesRegex(ValueError, "boundary must match"):
            await builder.build({**payload, "boundary": "<wrong>"})
        with self.assertRaisesRegex(ValueError, "exceeds"):
            await builder.build({"request_id": "req-3", "candidates": [{"tool_call": {"name": n, "arguments": {}}} for n in "abc"]})


class SelfSpeculationControlPlaneTest(unittest.IsolatedAsyncioTestCase):
    def _plane(self, engine: FakeEngine, feedback: FakeFeedback | None = None, *, max_draft_tokens: int = 128, prewarm_wait_s: float = 0.0, token_decoder=None) -> tuple[SelfSpeculationControlPlane, FakeFeedback]:
        fb = feedback or FakeFeedback()
        runner = SnapshotForkRunner(engine=engine, tokenizer=tokenize, max_draft_tokens=max_draft_tokens, prewarm_wait_s=prewarm_wait_s, token_decoder=token_decoder)
        return SelfSpeculationControlPlane(fb, CandidateBundleBuilder(tokenize, max_draft_tokens=max_draft_tokens), fork_runner=runner), fb

    async def test_merges_dedups_and_installs_http_routes(self) -> None:
        engine = FakeEngine()
        verification = DraftVerificationOutcome(
            request_id="actor-1",
            steps=(DraftVerificationStep(candidate_index=0, drafted_tokens=4, accepted_tokens=3),),
        )
        plane, fb = self._plane(engine, FakeFeedback(verification=verification))
        await plane.submit_candidates({
            "request_id": "actor-1",
            "candidates": [
                {"id": "ext-1", "sources": ["drafter"], "tool_call": {"name": "read", "arguments": {"path": "a.txt"}}},
                {"id": "ext-2", "sources": ["pattern-aware"], "tool_call": {"name": "grep", "arguments": {"q": "x"}}},
            ],
        })
        receipt = await plane.fork({
            "request_id": "actor-1",
            "context": {"prompt": "<|im_start|>assistant\n<think>\n"},
            "snapshot": {"generated_text": "check a.txt", "token_count": 3},
            "options": {"max_calls": 1},
        })
        self.assertTrue(receipt.registered)
        # Agreeing self-fork merges metadata with ext-1 rather than duplicating.
        self.assertEqual(len(fb.submitted[-1].drafts), 2)
        self.assertIn("self-speculation", fb.submitted[-1].drafts[0].metadata["sources"])
        self.assertIn("drafter", fb.submitted[-1].drafts[0].metadata["sources"])
        self.assertEqual(engine.requests[0].stop, ("</tool_call>",))
        self.assertIn("</think>", engine.requests[0].prompt or "")

        # Repeated unchanged fork skips redundant D3 submit.
        before = len(fb.submitted)
        await plane.fork({
            "request_id": "actor-1",
            "context": {"prompt": "<|im_start|>assistant\n<think>\n"},
            "snapshot": {"generated_text": "check a.txt", "attempt": 2},
        })
        self.assertEqual(len(fb.submitted), before)

        app = FastAPI()
        self.assertTrue(install_self_speculation_routes(app, plane, provider=True, prewarmed_context=True))
        self.assertFalse(install_self_speculation_routes(app, plane))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://cp") as client:
            caps = (await client.get("/self-speculation/capabilities")).json()
            self.assertTrue(caps["capabilities"]["fork"] and caps["prewarmed_context"])
            cleared = (await client.post("/self-speculation/clear", json={"request_id": "actor-1"})).json()
            self.assertEqual(cleared["verification"]["num_accepted_draft_tokens"], 3)
            late = await client.post("/self-speculation/fork", json={
                "request_id": "actor-1", "context": {"prompt": "p"}, "snapshot": {"generated_text": ""},
            })
            self.assertEqual(late.status_code, 409)

    async def test_qwen4_xml_coercion_and_multi_call(self) -> None:
        xml = (
            "<function=read><parameter=path>a.txt</parameter><parameter=limit>10</parameter></function></tool_call>\n"
            "<tool_call>\n<function=grep><parameter=pattern>foo</parameter></function></tool_call>"
        )
        engine = FakeEngine([
            StreamChunk(
                text=xml,
                token_ids=tuple(range(1, 12)),
                finish_reason="stop",
                usage={"cache_read_tokens": 50, "prompt_tokens": 60},
            )
        ])
        plane, _ = self._plane(engine)
        receipt = await plane.fork({
            "request_id": "q4",
            "model": {"id": "Qwen/Qwen4-35B-A3B"},
            "context": {
                "prompt": "<|im_start|>assistant\n<think>\n",
                "tools": [{
                    "type": "function",
                    "function": {"name": "read", "parameters": {"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}},
                }],
            },
            "snapshot": {"generated_text": ""},
            "options": {"actor_profile": "qwen4_xml", "max_calls": 2},
        })
        obs = receipt.details["bundle"]["candidates"][0]
        self.assertEqual(len(obs["tool_calls"]), 2)
        self.assertEqual(obs["tool_calls"][0]["arguments"]["limit"], 10)

    async def test_exact_token_ids_prewarm_and_superseded_cancellation(self) -> None:
        gate = asyncio.Event()
        engine = FakeEngine(
            [
                StreamChunk(
                    text='<function=read><parameter=path>a</parameter></function></tool_call>',
                    token_ids=(1, 2, 3),
                    usage={"cache_read_tokens": 20},
                ),
                StreamChunk(text=" trailing prose", token_ids=(4, 5)),
            ],
            gate=gate,
        )
        plane, fb = self._plane(engine, prewarm_wait_s=0.5, token_decoder=lambda ids: "<think>\n")
        # Zero-chunk fork waits for prewarmed exact prompt token IDs.
        fork_task = asyncio.create_task(plane.fork({
            "request_id": "prewarm",
            "snapshot": {"generated_text": "", "attempt": 2},
            "options": {"actor_profile": "qwen4_xml", "async_feedback": True},
        }))
        await asyncio.sleep(0.01)
        plane.register_actor_context("prewarm", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]}, wait_for_prefill=True)
        plane.register_actor_token_ids("prewarm", [101, 102, 103])
        plane.append_actor_generated_token_ids("prewarm", [201])
        gate.set()
        receipt = await fork_task
        self.assertTrue(receipt.details.get("d3_async"))
        self.assertEqual(engine.requests[0].extra["prompt_token_ids"][:4], [101, 102, 103, 201])
        self.assertTrue(engine.closed)  # early stop on non-tool trailing text

        # Stale attempt rejected; clear drains background feedback.
        with self.assertRaises(ControlRequestClosedError):
            await plane.fork({"request_id": "prewarm", "snapshot": {"generated_text": "", "attempt": 1}})
        await plane.clear("prewarm")
        self.assertIn("prewarm", fb.cleared)

        # In-flight fork aborts immediately when Actor crosses </think><tool_call> and diverges.
        def on_chunk(idx: int, _req: InferenceRequest) -> None:
            if idx == 1:
                plane_late.append_actor_generated_token_ids("late", tokenize("</think>\n<tool_call>\n<function=bash"))

        late_engine = FakeEngine(
            [
                StreamChunk(text="<function=read", token_ids=tokenize("<function=read")),
                StreamChunk(text="><parameter=", token_ids=tokenize("><parameter=")),
            ],
            on_chunk=on_chunk,
        )
        plane_late, _ = self._plane(late_engine, token_decoder=lambda _ids: "<think>\n")
        plane_late.register_actor_context("late", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]})
        plane_late.register_actor_token_ids("late", [1, 2, 3])
        plane_late.append_actor_generated_token_ids("late", tokenize("thinking"))
        with self.assertRaisesRegex(ControlRequestClosedError, "superseded by actor tool call"):
            await plane_late.fork({"request_id": "late", "snapshot": {"generated_text": "thinking"}, "options": {"actor_profile": "qwen4_xml"}})
        self.assertTrue(late_engine.closed)

        # In-flight fork that leads Actor with an exact matching prefix completes after Actor enters <tool_call>.
        def on_lead_chunk(idx: int, _req: InferenceRequest) -> None:
            if idx == 1:
                plane_lead.append_actor_generated_token_ids("lead", tokenize("</think>\n<tool_call>\n<function="))

        lead_engine = FakeEngine(
            [
                StreamChunk(text="<function=read><parameter=path>", token_ids=tokenize("<function=read><parameter=path>"), usage={"cache_read_tokens": 20}),
                StreamChunk(text="a</parameter></function></tool_call>", token_ids=tokenize("a</parameter></function></tool_call>"), finish_reason="stop"),
            ],
            on_chunk=on_lead_chunk,
        )
        plane_lead, _ = self._plane(lead_engine, token_decoder=lambda _ids: "<think>\n")
        plane_lead.register_actor_context("lead", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]})
        plane_lead.register_actor_token_ids("lead", [1, 2, 3])
        plane_lead.append_actor_generated_token_ids("lead", tokenize("thinking"))
        lead_receipt = await plane_lead.fork({"request_id": "lead", "snapshot": {"generated_text": "thinking"}, "options": {"actor_profile": "qwen4_xml"}})
        self.assertTrue(lead_receipt.registered)

        # In-flight fork whose prefix matches Actor at equal length (within lag budget) is NOT falsely aborted.
        def on_equal_chunk(idx: int, _req: InferenceRequest) -> None:
            if idx == 1:
                plane_eq.append_actor_generated_token_ids("eq", tokenize("</think>\n<tool_call>\n<function=read"))

        eq_engine = FakeEngine(
            [
                StreamChunk(text="<function=read", token_ids=tokenize("<function=read"), usage={"cache_read_tokens": 20}),
                StreamChunk(text="><parameter=path>a</parameter></function></tool_call>", token_ids=tokenize("><parameter=path>a</parameter></function></tool_call>"), finish_reason="stop"),
            ],
            on_chunk=on_equal_chunk,
        )
        plane_eq, _ = self._plane(eq_engine, token_decoder=lambda _ids: "<think>\n")
        plane_eq.register_actor_context("eq", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]})
        plane_eq.register_actor_token_ids("eq", [1, 2, 3])
        plane_eq.append_actor_generated_token_ids("eq", tokenize("thinking"))
        eq_receipt = await plane_eq.fork({"request_id": "eq", "snapshot": {"generated_text": "thinking"}, "options": {"actor_profile": "qwen4_xml"}})
        self.assertTrue(eq_receipt.registered)

    async def test_plan_kv_shared_chat_request_reuses_actor_prefix(self) -> None:
        engine = FakeEngine()
        plane, _ = self._plane(engine, token_decoder=lambda _ids: "<|im_start|>assistant\n<think>\n")
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        msgs = [{"role": "user", "content": "list files"}]
        plane.register_actor_context("a1", {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "messages": msgs,
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": True},
        })
        plane.register_actor_token_ids("a1", [10, 20, 30])

        # Exact d=0 match reuses cached prompt_token_ids + forced close/tool_call suffix.
        plan_d0 = plane.plan_kv_shared_chat_request(
            {
                "model": "Qwen/Qwen4-35B-A3B-FP8",
                "messages": msgs,
                "tools": tools,
                "stream": True,
                "tool_choice": "required",
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0.0,
                "max_completion_tokens": 128,
            },
            render_prompt=lambda m, t, kw: "RENDERED<think>\n",
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_d0)
        self.assertEqual(plan_d0["cache_mode"], "exact_ids")
        self.assertEqual(plan_d0["completion_body"]["max_tokens"], 128)
        self.assertEqual(plan_d0["completion_body"]["prompt"][:3], [10, 20, 30])
        self.assertNotIn("stop", plan_d0["completion_body"])
        self.assertEqual(plan_d0["close_text"], "</tool_call>")
        self.assertTrue(plan_d0["decoder_prefix"].startswith("<tool_call>"))
        plan_single = plane.plan_kv_shared_chat_request(
            {
                "model": "Qwen/Qwen4-35B-A3B-FP8",
                "messages": msgs,
                "tools": tools,
                "stream": True,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0.0,
                "max_completion_tokens": 128,
            },
            render_prompt=lambda m, t, kw: "RENDERED<think>\n",
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_single)
        self.assertEqual(plan_single["completion_body"]["stop"], ["</tool_call>"])
        self.assertTrue(plan_single["completion_body"]["include_stop_str_in_output"])

        # d=1 continuation renders once with Actor's thinking kwargs, caches token IDs, and reuses them on repeat calls.
        captured_kw: dict[str, object] = {}
        render_calls = 0
        def render_d1(m, t, kw):
            nonlocal render_calls
            render_calls += 1
            captured_kw.update(kw)
            return "PREFIX_D1<think>\n"
        d1_payload = {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "messages": [*msgs, {"role": "assistant", "content": "ok"}],
            "tools": tools,
            "stream": True,
            "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        plan_d1 = plane.plan_kv_shared_chat_request(
            d1_payload,
            render_prompt=render_d1,
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_d1)
        self.assertEqual(plan_d1["cache_mode"], "actor_template")
        self.assertEqual(render_calls, 1)
        self.assertEqual(captured_kw.get("enable_thinking"), True)
        self.assertEqual(plan_d1["decoder_prefix"], "")
        self.assertIsInstance(plan_d1["completion_body"]["prompt"], list)
        # Repeat request with identical prefix (e.g. sibling temperature candidate) hits exact_ids without re-rendering.
        plan_d1_repeat = plane.plan_kv_shared_chat_request(
            {**d1_payload, "temperature": 0.4},
            render_prompt=render_d1,
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_d1_repeat)
        self.assertEqual(plan_d1_repeat["cache_mode"], "exact_ids")
        self.assertEqual(render_calls, 1)
        self.assertEqual(plan_d1_repeat["completion_body"]["prompt"], plan_d1["completion_body"]["prompt"])

        # Incremental prefix tokenization across turns reuses cached prefix IDs without re-encoding the full prompt.
        plane.fork_runner.token_decoder = lambda ids: "".join(chr(t) for t in ids)
        encoded_lens: list[int] = []
        def char_encode(s: str) -> list[int]:
            encoded_lens.append(len(s))
            return [ord(c) for c in s]
        base_prefix = "system-header-and-long-history-" * 4
        p_t1 = plane.plan_kv_shared_chat_request(
            {**d1_payload, "messages": [{"role": "user", "content": "t1"}]},
            render_prompt=lambda m, _t, _kw: base_prefix + "turn1\n<think>\n",
            encode_tokens=char_encode,
        )
        encoded_lens.clear()
        p_t2 = plane.plan_kv_shared_chat_request(
            {**d1_payload, "messages": [{"role": "user", "content": "t2"}]},
            render_prompt=lambda m, _t, _kw: base_prefix + "turn1\n<|im_end|>\nturn2\n<think>\n",
            encode_tokens=char_encode,
        )
        self.assertIsNotNone(p_t1)
        self.assertIsNotNone(p_t2)
        self.assertEqual(
            p_t2["completion_body"]["prompt"][: len(base_prefix) + len("turn1\n<|im_end|>\nturn2\n<think>\n")],
            [ord(c) for c in (base_prefix + "turn1\n<|im_end|>\nturn2\n<think>\n")],
        )
        self.assertLess(max(encoded_lens), len(base_prefix))
        # Diverging sibling continuations also reuse the shared base prefix via LCP suffix-backoff.
        encoded_lens.clear()
        p_t2_sib = plane.plan_kv_shared_chat_request(
            {**d1_payload, "messages": [{"role": "user", "content": "t2_sib"}]},
            render_prompt=lambda m, _t, _kw: base_prefix + "sibling_branch_payload_different_tool_output_0123456789\n<think>\n",
            encode_tokens=char_encode,
        )
        self.assertIsNotNone(p_t2_sib)
        expected_sib = base_prefix + "sibling_branch_payload_different_tool_output_0123456789\n<think>\n"
        self.assertEqual(
            p_t2_sib["completion_body"]["prompt"][: len(expected_sib)],
            [ord(c) for c in expected_sib],
        )
        self.assertLess(max(encoded_lens), len(base_prefix))

        # Actor requests (with request_id) are never rewritten.
        self.assertIsNone(plane.plan_kv_shared_chat_request(
            {
                "request_id": "actor-2",
                "model": "Qwen/Qwen4-35B-A3B-FP8",
                "messages": msgs,
                "tools": tools,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            render_prompt=render_d1,
            encode_tokens=lambda s: [1],
        ))

    async def test_cache_miss_409_fallback_and_latest_self_draft(self) -> None:
        miss_engine = FakeEngine([
            StreamChunk(text='read","arguments":{}}\n</tool_call>', token_ids=(1,), finish_reason="stop", usage={"cache_read_tokens": 0})
        ])
        plane, _ = self._plane(miss_engine)
        with self.assertRaises(EngineCacheReuseError):
            await plane.fork({"request_id": "miss", "context": {"prompt": "p"}, "snapshot": {"generated_text": ""}})

        # 409 request_not_active preserves D1 calls cleanly without failing.
        ok_engine = FakeEngine()
        plane_409, _ = self._plane(ok_engine, FakeFeedback(fail_status=409))
        r409 = await plane_409.fork({"request_id": "done", "context": {"prompt": "p"}, "snapshot": {"generated_text": ""}})
        self.assertFalse(r409.registered)
        self.assertEqual(r409.details["d3_skipped"], "request_not_active")
        self.assertEqual(len(r409.details["bundle"]["candidates"]), 1)

        # Latest self-fork replaces earlier self-fork in the D3 bundle ahead of external drafts.
        seq = [
            'read","arguments":{"path":"1.txt"}}\n</tool_call>',
            'read","arguments":{"path":"2.txt"}}\n</tool_call>',
        ]

        class MultiCallEngine(FakeEngine):
            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                text = seq.pop(0)
                yield StreamChunk(text=text, token_ids=(1, 2), finish_reason="stop", usage={"cache_read_tokens": 10})

        plane_latest, fb_latest = self._plane(MultiCallEngine())
        await plane_latest.submit_candidates({
            "request_id": "p",
            "candidates": [{"id": "ext", "sources": ["drafter"], "tool_call": {"name": "read", "arguments": {"path": "ext.txt"}}}],
        })
        await plane_latest.fork({"request_id": "p", "context": {"prompt": "x"}, "snapshot": {"generated_text": "", "attempt": 1}})
        await plane_latest.fork({"request_id": "p", "context": {"prompt": "x"}, "snapshot": {"generated_text": "y", "attempt": 2}})
        self.assertEqual(len(fb_latest.submitted[-1].drafts), 2)
        self.assertIn("2.txt", fb_latest.submitted[-1].drafts[0].text)
        self.assertIn("ext.txt", fb_latest.submitted[-1].drafts[1].text)

    async def test_streaming_fork_ndjson_emits_calls_before_completion(self) -> None:
        import json
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        multi_engine = FakeEngine([
            StreamChunk(text='read","arguments":{"path":"a.py"}}\n</tool_call>\n', token_ids=(1, 2), usage={"cache_read_tokens": 10}),
            StreamChunk(text='<tool_call>\n{"name":"read","arguments":{"path":"b.py"}}\n</tool_call>', token_ids=(3, 4), finish_reason="stop", usage={"cache_read_tokens": 10}),
        ])
        plane, _ = self._plane(multi_engine)
        app = FastAPI()
        install_self_speculation_routes(app, plane)
        with TestClient(app) as client:
            caps = client.get("/self-speculation/capabilities").json()
            self.assertTrue(caps["capabilities"]["fork_stream"])
            resp = client.post(
                "/self-speculation/fork",
                json={
                    "request_id": "stream-1",
                    "context": {"prompt": "p"},
                    "snapshot": {"generated_text": ""},
                    "options": {"stream": True, "max_calls": 4},
                },
            )
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        self.assertEqual([e["event"] for e in events], ["tool_call", "tool_call", "done"])
        self.assertEqual([e["call"]["arguments"]["path"] for e in events[:2]], ["a.py", "b.py"])
        self.assertTrue(events[2]["receipt"]["registered"])

    async def test_continuous_fork_streams_deduped_calls_until_actor_ends(self) -> None:
        import json
        from fastapi import FastAPI
        from httpx import ASGITransport, AsyncClient

        outputs = [
            'read","arguments":{"path":"a.py"}}\n</tool_call>',
            'read","arguments":{"path":"a.py"}}\n</tool_call>\n<tool_call>\n{"name":"read","arguments":{"path":"b.py"}}\n</tool_call>',
            'read","arguments":{"path":"c.py"}}\n</tool_call>',
        ]

        class SteppingEngine(FakeEngine):
            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                text = outputs.pop(0)
                yield StreamChunk(text=text, token_ids=(1, 2), finish_reason="stop", usage={"cache_read_tokens": 10})

        plane, _ = self._plane(SteppingEngine())
        plane.register_actor_context("cont-1", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]}, wait_for_prefill=True)
        plane.register_actor_token_ids("cont-1", [1, 2, 3], prompt_text="<think>\n")
        plane.append_actor_generated_token_ids("cont-1", [10] * 20)
        app = FastAPI()
        install_self_speculation_routes(app, plane, prewarmed_context=True)

        async def _advance_actor() -> None:
            await asyncio.sleep(0.05)
            # After attempt 1 at len=20, last_len = 20 * 2 = 40. Adding 21 tokens reaches 41 > 40 -> attempt 2.
            # Note: prewarm_wait_ms=20ms is shorter than 50ms sleep, proving attempt > 1 never spuriously times out.
            plane.append_actor_generated_token_ids("cont-1", [12] * 21)
            await asyncio.sleep(0.05)
            # After attempt 2 at len=41, last_len = 41 * 2 = 82. Emitting </think> (8 tokens -> len=49 <= 82) still wakes immediately!
            plane.append_actor_generated_token_ids("cont-1", tokenize("</think>"))
            await asyncio.sleep(0.05)
            # Emitting tool-call boundary cleanly stops the continuous loop without launching a doomed fork.
            plane.append_actor_generated_token_ids("cont-1", tokenize("<tool_call>"))

        feeder = asyncio.create_task(_advance_actor())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            caps = (await client.get("/self-speculation/capabilities")).json()
            self.assertTrue(caps["capabilities"]["fork_continuous"])
            resp = await client.post(
                "/self-speculation/fork",
                json={
                    "request_id": "cont-1",
                    "context": {},
                    "snapshot": {"attempt": 1},
                    "options": {"stream": True, "continuous": True, "prewarm_wait_ms": 20},
                },
            )
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        await feeder
        calls = [e["call"]["arguments"]["path"] for e in events if e["event"] == "tool_call"]
        self.assertEqual(calls, ["a.py", "b.py", "c.py"])
        self.assertEqual([e["attempt"] for e in events if e["event"] == "attempt_done"], [1, 2, 3])
        self.assertEqual(events[-1]["event"], "done")

    async def test_fork_emits_exact_logprob_secondary_branch_and_registers_both_for_d3(self) -> None:
        from self_speculation.models import TokenLogprob

        class LogprobForkEngine(FakeEngine):
            def __init__(self) -> None:
                super().__init__()
                self.capabilities = EngineCapabilities(
                    prompt=True, token_ids=True, logprobs=True, prefix_cache=True,
                    cache_read_reporting=True, stop_str_in_output=True,
                )

            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                self.requests.append(request)
                if request.extra.get("logprobs"):
                    text = 'read","arguments":{"path":"a.py"}}\n</tool_call>'
                    tids = tuple(ord(ch) for ch in text)
                    a_idx = text.index("a.py")
                    lps = []
                    for i, tid in enumerate(tids):
                        top = {f"token_id:{tid}": -0.05}
                        if i == a_idx:
                            top[f"token_id:{ord('b')}"] = -0.35
                        lps.append(TokenLogprob(token=f"token_id:{tid}", logprob=-0.05, top_logprobs=top))
                    yield StreamChunk(text=text, token_ids=tids, logprobs=tuple(lps), finish_reason="stop", usage={"cache_read_tokens": 12})
                    return
                tail = '.py"}}\n</tool_call>'
                yield StreamChunk(text=tail, token_ids=tuple(ord(ch) for ch in tail), finish_reason="stop", usage={"cache_read_tokens": 24})

        engine = LogprobForkEngine()
        plane, fb = self._plane(engine)
        plane.fork_runner.token_decoder = lambda ids: "".join(chr(int(t)) for t in ids)
        plane.register_actor_context("lp-fork-1", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]}, wait_for_prefill=True)
        plane.register_actor_token_ids("lp-fork-1", [ord(c) for c in "prompt<think>\n"], prompt_text="prompt<think>\n")
        plane.append_actor_generated_token_ids("lp-fork-1", [ord(c) for c in "plan"])

        streamed: list[str] = []
        receipt = await plane.fork(
            {"request_id": "lp-fork-1", "context": {}, "snapshot": {"attempt": 1}, "options": {"max_calls": 1}},
            on_tool_call=lambda call: streamed.append(str(call.arguments["path"])),
        )
        self.assertTrue(receipt.registered)
        self.assertEqual(streamed, ["a.py", "b.py"])
        self.assertEqual(len(engine.requests), 2)
        base_ids = engine.requests[0].extra["prompt_token_ids"]
        branch_ids = engine.requests[1].extra["prompt_token_ids"]
        self.assertEqual(branch_ids[: len(base_ids)], base_ids)
        self.assertEqual(len(fb.submitted[-1].drafts), 2)
        self.assertEqual(
            [d.tool_calls[0].arguments["path"] for d in fb.submitted[-1].drafts],
            ["a.py", "b.py"],
        )

    async def test_continuous_fork_decouples_slow_secondary_branch_and_updates_d3(self) -> None:
        import json
        from fastapi import FastAPI
        from httpx import ASGITransport, AsyncClient
        from self_speculation.models import TokenLogprob

        secondary_gate = asyncio.Event()
        secondary_started = asyncio.Event()

        class SlowSecondaryEngine(FakeEngine):
            def __init__(self) -> None:
                super().__init__()
                self.capabilities = EngineCapabilities(
                    prompt=True, token_ids=True, logprobs=True, prefix_cache=True,
                    cache_read_reporting=True, stop_str_in_output=True,
                )

            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                self.requests.append(request)
                if request.extra.get("logprobs"):
                    text = 'read","arguments":{"path":"a.py"}}\n</tool_call>'
                    tids = tuple(ord(ch) for ch in text)
                    a_idx = text.index("a.py")
                    lps = [
                        TokenLogprob(
                            token=f"token_id:{tid}",
                            logprob=-0.05,
                            top_logprobs={f"token_id:{tid}": -0.05, **({f"token_id:{ord('b')}": -0.35} if i == a_idx else {})},
                        )
                        for i, tid in enumerate(tids)
                    ]
                    yield StreamChunk(text=text, token_ids=tids, logprobs=tuple(lps), finish_reason="stop", usage={"cache_read_tokens": 12})
                    return
                secondary_started.set()
                await secondary_gate.wait()
                tail = '.py"}}\n</tool_call>'
                yield StreamChunk(text=tail, token_ids=tuple(ord(ch) for ch in tail), finish_reason="stop", usage={"cache_read_tokens": 24})

        engine = SlowSecondaryEngine()
        plane, fb = self._plane(engine)
        plane.fork_runner.token_decoder = lambda ids: "".join(chr(int(t)) for t in ids)
        app = FastAPI()
        install_self_speculation_routes(app, plane, prewarmed_context=True)
        plane.register_actor_context("lp-cont-1", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]}, wait_for_prefill=True)
        plane.register_actor_token_ids("lp-cont-1", [ord(c) for c in "prompt<think>\n"], prompt_text="prompt<think>\n")
        plane.append_actor_generated_token_ids("lp-cont-1", [ord(c) for c in "plan"])

        async def _driver() -> None:
            await asyncio.wait_for(secondary_started.wait(), timeout=1.0)
            while not fb.submitted:
                await asyncio.sleep(0.005)
            self.assertEqual([d.tool_calls[0].arguments["path"] for d in fb.submitted[-1].drafts], ["a.py"])
            secondary_gate.set()
            deadline = asyncio.get_running_loop().time() + 1.0
            while len(fb.submitted[-1].drafts) < 2 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.005)
            plane.mark_actor_stream_ended("lp-cont-1")

        driver = asyncio.create_task(_driver())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/self-speculation/fork",
                json={
                    "request_id": "lp-cont-1",
                    "context": {},
                    "snapshot": {"attempt": 1},
                    "options": {"stream": True, "continuous": True, "max_calls": 1, "prewarm_wait_ms": 20},
                },
            )
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        await driver

        self.assertEqual([e["event"] for e in events[:3]], ["tool_call", "attempt_done", "tool_call"])
        self.assertEqual([e["call"]["arguments"]["path"] for e in events if e["event"] == "tool_call"], ["a.py", "b.py"])
        self.assertEqual([d.tool_calls[0].arguments["path"] for d in fb.submitted[-1].drafts], ["a.py", "b.py"])

    async def test_fork_after_think_close_preserves_envelope_trailing_without_duplication(self) -> None:
        engine = FakeEngine()
        plane, _fb = self._plane(engine)
        plane.fork_runner.token_decoder = lambda ids: "".join(chr(int(t)) for t in ids)
        base = "prompt<think>\n"
        for req_id, gen, expected_tail in (
            ("close-bare", "plan\n</think>", '</think>\n\n<tool_call>\n{"name":"'),
            ("close-one-nl", "plan\n</think>\n", '</think>\n\n<tool_call>\n{"name":"'),
            ("close-full-nl", "plan\n</think>\n\n", '</think>\n\n<tool_call>\n{"name":"'),
        ):
            engine.requests.clear()
            plane.register_actor_context(req_id, {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]}, wait_for_prefill=True)
            plane.register_actor_token_ids(req_id, [ord(c) for c in base], prompt_text=base)
            plane.append_actor_generated_token_ids(req_id, [ord(c) for c in gen])
            receipt = await plane.fork({"request_id": req_id, "context": {}, "snapshot": {"attempt": 1}, "options": {"max_calls": 1}})
            self.assertTrue(receipt.registered)
            prompt_str = "".join(chr(t) for t in engine.requests[0].extra["prompt_token_ids"])
            self.assertTrue(prompt_str.endswith(expected_tail), (req_id, prompt_str))

    async def test_continuous_fork_advances_past_actor_progress_and_wakes_on_close(self) -> None:
        import json
        from httpx import ASGITransport, AsyncClient
        attempt1_done = asyncio.Event()
        attempts_seen: list[int] = []

        class CadenceEngine(FakeEngine):
            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                self.requests.append(request)
                n = len(self.requests)
                attempts_seen.append(n)
                if n == 1:
                    plane.append_actor_generated_token_ids("cad-1", [ord(c) for c in "more_reasoning_text"])
                    attempt1_done.set()
                text = f'read","arguments":{{"path":"f{n}.py"}}}}\n</tool_call>'
                yield StreamChunk(text=text, token_ids=tuple(ord(c) for c in text), finish_reason="stop", usage={"cache_read_tokens": 12})

        plane, _ = self._plane(CadenceEngine())
        plane.fork_runner.token_decoder = lambda ids: "".join(chr(int(t)) for t in ids)
        app = FastAPI()
        install_self_speculation_routes(app, plane, prewarmed_context=True)
        plane.register_actor_context("cad-1", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]}, wait_for_prefill=True)
        plane.register_actor_token_ids("cad-1", [ord(c) for c in "prompt<think>\n"], prompt_text="prompt<think>\n")
        plane.append_actor_generated_token_ids("cad-1", [ord(c) for c in "init"])

        async def _driver() -> None:
            await asyncio.wait_for(attempt1_done.wait(), timeout=1.0)
            await asyncio.sleep(0.03)
            self.assertEqual(len(attempts_seen), 1)
            plane.append_actor_generated_token_ids("cad-1", [ord(c) for c in "</think>"])
            deadline = asyncio.get_running_loop().time() + 1.0
            while len(attempts_seen) < 2 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.005)
            plane.mark_actor_stream_ended("cad-1")

        driver = asyncio.create_task(_driver())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/self-speculation/fork",
                json={"request_id": "cad-1", "context": {}, "snapshot": {"attempt": 1}, "options": {"stream": True, "continuous": True, "max_calls": 1, "prewarm_wait_ms": 20}},
            )
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        await driver
        self.assertEqual(attempts_seen, [1, 2])
        self.assertEqual({e["call"]["arguments"]["path"] for e in events if e["event"] == "tool_call"}, {"f1.py", "f2.py"})

    async def test_fork_stops_early_on_unmatched_close_tag_and_caches_token_texts(self) -> None:
        from self_speculation.models import TokenLogprob
        chunks_yielded = 0

        class UnmatchedCloseEngine(FakeEngine):
            def stream(self, request: InferenceRequest):
                self.requests.append(request)
                return self._gen()

            async def _gen(self):
                nonlocal chunks_yielded
                for part in ("not_valid_json</tool_call>", "\nHere is prose", " more prose" * 20):
                    chunks_yielded += 1
                    tids = tuple(ord(ch) for ch in part)
                    lps = tuple(TokenLogprob(token=f"token_id:{t}", logprob=-0.1, top_logprobs={}) for t in tids)
                    yield StreamChunk(text=part, token_ids=tids, logprobs=lps, usage={"cache_read_tokens": 8})

        engine = UnmatchedCloseEngine()
        plane, _fb = self._plane(engine)
        decode_calls = 0

        def counting_decoder(ids: Sequence[int]) -> str:
            nonlocal decode_calls
            decode_calls += 1
            return "".join(chr(int(t)) for t in ids)

        plane.fork_runner.token_decoder = counting_decoder
        plane.register_actor_context(
            "early-stop-1",
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]},
            wait_for_prefill=True,
        )
        plane.register_actor_token_ids("early-stop-1", [ord(c) for c in "prompt<think>\n"], prompt_text="prompt<think>\n")
        plane.append_actor_generated_token_ids("early-stop-1", [ord(c) for c in "plan"])
        with self.assertRaisesRegex(ValueError, "no complete tool call"):
            await plane.fork({"request_id": "early-stop-1", "context": {}, "snapshot": {"attempt": 1}, "options": {}}, on_tool_call=lambda _c: None)
        # Stopped as soon as non-tool prose followed </tool_call>, before consuming trailing chunks.
        self.assertEqual(chunks_yielded, 2)
        self.assertGreater(len(plane.fork_runner._token_text_cache), 0)
        cached_count = decode_calls
        # Second fork on same tokens reuses ForkRunner._token_text_cache instead of re-decoding individual tokens.
        chunks_yielded = 0
        with self.assertRaisesRegex(ValueError, "no complete tool call"):
            await plane.fork({"request_id": "early-stop-1", "context": {}, "snapshot": {"attempt": 2}, "options": {}}, on_tool_call=lambda _c: None)
        self.assertEqual(chunks_yielded, 2)
        self.assertEqual(decode_calls, cached_count)

    async def test_fork_generation_max_tokens_independent_of_d3_draft_cap(self) -> None:
        long_path = "x" * 64 + ".py"
        engine = FakeEngine([
            StreamChunk(
                text=f'read","arguments":{{"path":"{long_path}"}}}}\n</tool_call>',
                token_ids=tuple(range(1, 90)),
                finish_reason="stop",
                usage={"cache_read_tokens": 20, "prompt_tokens": 30},
            )
        ])
        plane, fb = self._plane(engine, max_draft_tokens=16)
        receipt = await plane.fork({
            "request_id": "decouple-1",
            "context": {"prompt": "<|im_start|>assistant\n<think>\n"},
            "snapshot": {"generated_text": "check file"},
            "options": {"max_tokens": 512, "max_draft_tokens": 16},
        })
        self.assertTrue(receipt.registered)
        # D1 fork requests full max_tokens while D3 draft stays capped at max_draft_tokens.
        self.assertEqual(engine.requests[0].max_tokens, 512)
        self.assertEqual(fb.submitted[-1].drafts[0].tool_calls[0].arguments["path"], long_path)
        self.assertLessEqual(len(fb.submitted[-1].drafts[0].token_ids), 16)

    async def test_continuous_fork_overlaps_secondary_branch_with_next_attempt(self) -> None:
        import json
        from httpx import ASGITransport, AsyncClient
        from self_speculation.models import TokenLogprob

        sec1_started = asyncio.Event()
        sec1_release = asyncio.Event()
        attempt2_started = asyncio.Event()

        class OverlapEngine(FakeEngine):
            def __init__(self) -> None:
                super().__init__()
                self.capabilities = EngineCapabilities(
                    prompt=True, token_ids=True, logprobs=True, prefix_cache=True,
                    cache_read_reporting=True, stop_str_in_output=True,
                )
                self.primary_count = 0

            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                self.requests.append(request)
                if request.extra.get("logprobs"):
                    self.primary_count += 1
                    if self.primary_count == 1:
                        text = 'read","arguments":{"path":"a.py"}}\n</tool_call>'
                        tids = tuple(ord(ch) for ch in text)
                        a_idx = text.index("a.py")
                        lps = [
                            TokenLogprob(
                                token=f"token_id:{tid}",
                                logprob=-0.05,
                                top_logprobs={f"token_id:{tid}": -0.05, **({f"token_id:{ord('b')}": -0.35} if i == a_idx else {})},
                            )
                            for i, tid in enumerate(tids)
                        ]
                        yield StreamChunk(text=text, token_ids=tids, logprobs=tuple(lps), finish_reason="stop", usage={"cache_read_tokens": 12})
                        return
                    attempt2_started.set()
                    text = 'read","arguments":{"path":"c.py"}}\n</tool_call>'
                    tids = tuple(ord(ch) for ch in text)
                    lps = [TokenLogprob(token=f"token_id:{tid}", logprob=-0.05, top_logprobs={f"token_id:{tid}": -0.05}) for tid in tids]
                    yield StreamChunk(text=text, token_ids=tids, logprobs=tuple(lps), finish_reason="stop", usage={"cache_read_tokens": 18})
                    return
                sec1_started.set()
                await sec1_release.wait()
                tail = '.py"}}\n</tool_call>'
                yield StreamChunk(text=tail, token_ids=tuple(ord(ch) for ch in tail), finish_reason="stop", usage={"cache_read_tokens": 24})

        engine = OverlapEngine()
        plane, fb = self._plane(engine)
        plane.fork_runner.token_decoder = lambda ids: "".join(chr(int(t)) for t in ids)
        app = FastAPI()
        install_self_speculation_routes(app, plane, prewarmed_context=True)
        plane.register_actor_context("ov-1", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]}, wait_for_prefill=True)
        plane.register_actor_token_ids("ov-1", [ord(c) for c in "prompt<think>\n"], prompt_text="prompt<think>\n")
        plane.append_actor_generated_token_ids("ov-1", [ord(c) for c in "plan1"])

        async def _driver() -> None:
            await asyncio.wait_for(sec1_started.wait(), timeout=1.0)
            plane.append_actor_generated_token_ids("ov-1", [ord(c) for c in " plan2"])
            # Attempt 2 must start immediately while attempt 1's secondary branch is still running.
            await asyncio.wait_for(attempt2_started.wait(), timeout=1.0)
            sec1_release.set()
            deadline = asyncio.get_running_loop().time() + 1.0
            while (
                not fb.submitted
                or {d.tool_calls[0].arguments["path"] for d in fb.submitted[-1].drafts} != {"b.py", "c.py"}
            ) and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.005)
            plane.mark_actor_stream_ended("ov-1")

        driver = asyncio.create_task(_driver())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/self-speculation/fork",
                json={"request_id": "ov-1", "context": {}, "snapshot": {"attempt": 1}, "options": {"stream": True, "continuous": True, "max_calls": 1, "prewarm_wait_ms": 20}},
            )
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        await driver
        self.assertEqual({e["call"]["arguments"]["path"] for e in events if e["event"] == "tool_call"}, {"a.py", "b.py", "c.py"})
        self.assertEqual({d.tool_calls[0].arguments["path"] for d in fb.submitted[-1].drafts}, {"b.py", "c.py"})

    def test_select_logprob_branch_points_prioritizes_distinct_positions(self) -> None:
        from self_speculation.control_plane import select_logprob_branch_points

        vocab = {1: "sed", 2: "pytest", 3: "560", 4: "545", 5: "555"}
        steps = [
            (1, "sed", -0.1, {1: -0.1, 2: -1.8}),
            (3, "560", -0.6, {3: -0.6, 4: -0.8, 5: -0.9}),
        ]
        # Distinct positions win first even when a second alternative at pos=1 has higher joint logprob than pos=0.
        self.assertEqual(
            select_logprob_branch_points(steps, vocab.get, limit=2),
            [(1, 4, "545"), (0, 2, "pytest")],
        )
        # Remaining slots still fall back to runner-up alternatives at seen positions when limit > distinct positions.
        self.assertEqual(
            select_logprob_branch_points(steps, vocab.get, limit=3),
            [(1, 4, "545"), (0, 2, "pytest"), (1, 5, "555")],
        )

    def test_streaming_logprob_branch_selector_matches_offline_and_certifies_early(self) -> None:
        import math
        import random
        from self_speculation.control_plane import (
            StreamingLogprobBranchSelector,
            select_logprob_branch_points,
            trim_close_boundary_steps,
        )

        vocab = {i: f"t{i}" for i in range(1, 30)}
        vocab[30] = "</"
        vocab[31] = "tool_call"
        vocab[32] = ">"
        rng = random.Random(42)
        for _ in range(100):
            length = rng.randint(2, 14)
            steps = []
            for _ in range(length):
                chosen = rng.randint(1, 20)
                p_chosen = rng.uniform(0.35, 0.99)
                rem = 1.0 - p_chosen
                alts: dict[int, float] = {chosen: math.log(p_chosen)}
                for _ in range(rng.randint(0, 3)):
                    aid = rng.randint(1, 29)
                    if aid in alts or rem <= 1e-4:
                        continue
                    p_alt = rng.uniform(1e-4, min(p_chosen, rem))
                    alts[aid] = math.log(p_alt)
                    rem -= p_alt
                steps.append((chosen, vocab[chosen], math.log(p_chosen), alts))
            steps.extend([
                (30, "</", math.log(0.9), {30: math.log(0.9), 21: math.log(0.05)}),
                (31, "tool_call", math.log(0.99), {31: math.log(0.99)}),
                (32, ">", math.log(0.99), {32: math.log(0.99), 22: math.log(0.01)}),
            ])
            limit = rng.randint(1, 5)
            expected = select_logprob_branch_points(
                trim_close_boundary_steps(steps, "</tool_call>"), vocab.get, limit=limit, close_text="</tool_call>"
            )
            selector = StreamingLogprobBranchSelector(vocab.get, limit=limit, close_text="</tool_call>")
            actual: list[tuple[int, int, str]] = []
            for step in steps:
                actual.extend(selector.feed(*step))
            actual.extend(selector.finish())
            self.assertEqual(actual, expected)

        # High-entropy split certifies immediately and stops decoding once saturated.
        decode_calls = 0

        def counting_decode(tid: int) -> str:
            nonlocal decode_calls
            decode_calls += 1
            return vocab.get(tid, "")

        early_sel = StreamingLogprobBranchSelector(counting_decode, limit=1, close_text="</tool_call>")
        self.assertEqual(early_sel.feed(1, "t1", math.log(0.99), {1: math.log(0.99), 2: math.log(0.01)}), [])
        certified = early_sel.feed(3, "t3", math.log(0.55), {3: math.log(0.55), 4: math.log(0.40)})
        self.assertEqual(certified, [(1, 4, "t4")])
        self.assertTrue(early_sel.saturated)
        before_saturated_feed = decode_calls
        self.assertEqual(early_sel.feed(5, "t5", math.log(0.51), {5: math.log(0.51), 6: math.log(0.49)}), [])
        self.assertEqual(decode_calls, before_saturated_feed)


if __name__ == "__main__":
    unittest.main()
