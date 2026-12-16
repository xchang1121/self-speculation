from __future__ import annotations

import asyncio
import gzip
import json
import unittest
from typing import Any

import httpx
from fastapi.testclient import TestClient

from self_speculation import (
    CallableDraftFeedback,
    CallableEngine,
    CandidateBundleBuilder,
    GatewayConfig,
    SelfSpeculationControlPlane,
    SnapshotForkRunner,
    StreamChunk,
    build_special_tag_encoder,
    create_gateway_app,
)


class _FakeTokenizer:
    all_special_tokens = ("<think>", "</think>", "<tool_call>", "</tool_call>")

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(int(i)) for i in ids)

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        del add_generation_prompt
        thinking = kwargs.get("enable_thinking", True)
        rendered = f"[thinking={thinking}|tools={len(tools or ())}]" + "|".join(
            f"{m.get('role')}:{m.get('content')}" for m in messages
        ) + "<think>\n"
        return self.encode(rendered) if tokenize else rendered


class _SegmentTokenizer(_FakeTokenizer):
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special and text in self.all_special_tokens:
            return [1000 + self.all_special_tokens.index(text)]
        return [ord(ch) for ch in text]


class _AsyncSSEStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self):
        yield self._data


class GatewayTest(unittest.TestCase):
    def _make_gateway(self, upstream_handler, *, auth_token: str | None = None):
        tokenizer = _FakeTokenizer()
        encode = build_special_tag_encoder(tokenizer)
        feedback = CallableDraftFeedback(lambda bundle: {"registered": True, "count": len(bundle.drafts)})
        fork_engine = CallableEngine(lambda _req: iter([StreamChunk(text="")]))
        runner = SnapshotForkRunner(
            fork_engine,
            encode,
            prompt_renderer=lambda req: tokenizer.apply_chat_template(req.messages, tools=req.tools, tokenize=False),
            token_decoder=lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False),
            max_draft_tokens=32,
            cache_policy="prefer",
        )
        cp = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(encode, max_candidates=16, max_draft_tokens=32),
            fork_runner=runner,
        )
        events: list[dict] = []
        proxy_client = httpx.AsyncClient(
            base_url="http://upstream.test",
            transport=httpx.MockTransport(upstream_handler),
        )
        app = create_gateway_app(
            GatewayConfig(model="Qwen/Qwen3.5-35B-A3B", upstream_url="http://upstream.test", auth_token=auth_token),
            tokenizer=tokenizer,
            control_plane=cp,
            proxy_client=proxy_client,
            on_event=events.append,
        )
        return app, cp, events

    def test_special_tag_encoder_uses_tokenize_segment(self) -> None:
        enc = build_special_tag_encoder(_SegmentTokenizer())
        ids = enc("ab<tool_call>x</tool_call>")
        self.assertEqual(ids, [ord("a"), ord("b"), 1002, ord("x"), 1003])

    def test_actor_stream_captures_tokens_strips_prompt_echo_and_shares_drafter_kv(self) -> None:
        seen_upstream: list[tuple[str, dict]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            seen_upstream.append((request.url.path, payload))
            if request.url.path == "/v1/chat/completions":
                prompt_text = "[thinking=True|tools=1]user:inspect<think>\n"
                prompt_ids = [ord(c) for c in prompt_text]
                sse = (
                    f'data: {json.dumps({"id": "c1", "prompt_token_ids": prompt_ids, "prompt_text": prompt_text, "choices": [{"index": 0, "delta": {"content": "hi"}, "token_ids": [104, 105]}]})}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
            if request.url.path == "/v1/completions":
                sse = (
                    f'data: {json.dumps({"choices": [{"text": "read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"}]})}\n\n'
                    f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 9}})}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
            return httpx.Response(404)

        app, cp, events = self._make_gateway(handler, auth_token="secret")
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        messages = [{"role": "user", "content": "inspect"}]
        auth_headers = {"authorization": "Bearer secret"}
        with TestClient(app) as client:
            actor_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "request_id": "req-actor-1",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "chat_template_kwargs": {"enable_thinking": True},
            }
            resp = client.post(
                "/v1/chat/completions",
                content=gzip.compress(json.dumps(actor_body).encode("utf-8")),
                headers={**auth_headers, "content-type": "application/json", "content-encoding": "gzip"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertNotIn("prompt_token_ids", resp.text)
            self.assertNotIn("prompt_text", resp.text)
            self.assertTrue(seen_upstream[0][1].get("return_token_ids"))
            self.assertIsNotNone(cp.fork_runner._actors.get("req-actor-1"))

            drafter_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            dresp = client.post("/v1/chat/completions", json=drafter_body, headers=auth_headers)
            self.assertEqual(dresp.status_code, 200)
            self.assertEqual(seen_upstream[1][0], "/v1/completions")
            self.assertIsInstance(seen_upstream[1][1]["prompt"], list)
            data_lines = [
                json.loads(line[5:].strip())
                for line in dresp.text.splitlines()
                if line.startswith("data:") and line[5:].strip() != "[DONE]"
            ]
            tc_chunks = [c for c in data_lines if c.get("choices") and c["choices"][0].get("delta", {}).get("tool_calls")]
            self.assertEqual(len(tc_chunks), 1)
            fn = tc_chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]
            self.assertEqual(fn["name"], "read")
            self.assertEqual(json.loads(fn["arguments"]), {"path": "a.py"})
            self.assertTrue(
                any(
                    e.get("event") == "drafter_kv_shared"
                    and e.get("cache_mode") == "exact_ids"
                    and e.get("early_stop") is True
                    and e.get("single_call") is True
                    for e in events
                )
            )

    def test_gzip_middleware_on_control_routes_and_auth_check(self) -> None:
        app, _cp, _events = self._make_gateway(lambda _req: httpx.Response(200, json={"ok": True}), auth_token="secret")
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/self-speculation/capabilities").status_code, 401)
            headers = {"authorization": "Bearer secret", "content-type": "application/json", "content-encoding": "gzip"}
            body = gzip.compress(json.dumps({"request_id": "req-gz"}).encode("utf-8"))
            resp = client.post("/self-speculation/clear", content=body, headers=headers)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "cleared")
            bad = client.post("/self-speculation/clear", content=b"not-gzip", headers=headers)
            self.assertEqual(bad.status_code, 400)

    def test_concurrent_drafter_coalesces_on_actor_prefill(self) -> None:
        async def _run() -> None:
            app, cp, _events = self._make_gateway(lambda _req: httpx.Response(200, json={"ok": True}))
            del app
            tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
            messages = [{"role": "user", "content": "coalesce"}]
            actor_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "request_id": "req-coalesce",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "chat_template_kwargs": {"enable_thinking": True},
            }
            drafter_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "tool_choice": "required",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            cp.register_actor_context("req-coalesce", actor_body, wait_for_prefill=True)
            wait_task = asyncio.create_task(cp.acquire_prefix_prefill(drafter_body, timeout_s=1.0))
            await asyncio.sleep(0.01)
            self.assertFalse(wait_task.done())
            cp.register_actor_token_ids("req-coalesce", [10, 20, 30], prompt_text="<|im_start|>assistant\n<think>\n")
            release = await wait_task
            release(False)
            render_calls = 0

            def fail_render(*_args: Any) -> str:
                nonlocal render_calls
                render_calls += 1
                return "unexpected"

            plan = cp.plan_kv_shared_chat_request(
                drafter_body,
                render_prompt=fail_render,
                encode_tokens=lambda text: [ord(ch) for ch in text[:4]],
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan["cache_mode"], "exact_ids")
            self.assertEqual(render_calls, 0)
            self.assertEqual(plan["completion_body"]["prompt"][:3], [10, 20, 30])

            # Drafter arriving before Actor via x-speculation-actor-id waits for Actor's exact prompt IDs.
            early_messages = [{"role": "user", "content": "drafter-before-actor"}]
            early_actor = {**actor_body, "request_id": "req-late-actor", "messages": early_messages}
            early_drafter = {**drafter_body, "messages": early_messages}
            early_wait = asyncio.create_task(
                cp.acquire_prefix_prefill(early_drafter, timeout_s=1.0, actor_request_id="req-late-actor")
            )
            await asyncio.sleep(0.01)
            self.assertFalse(early_wait.done())
            cp.register_actor_context("req-late-actor", early_actor, wait_for_prefill=True)
            cp.register_actor_token_ids("req-late-actor", [40, 50, 60], prompt_text="<|im_start|>assistant\n<think>\n")
            (await early_wait)(False)
            early_plan = cp.plan_kv_shared_chat_request(
                early_drafter, render_prompt=fail_render, encode_tokens=lambda text: [ord(ch) for ch in text[:4]]
            )
            self.assertIsNotNone(early_plan)
            self.assertEqual(early_plan["cache_mode"], "exact_ids")
            self.assertEqual(early_plan["completion_body"]["prompt"][:3], [40, 50, 60])
            self.assertEqual(render_calls, 0)

            # Drafter arriving AFTER Actor registered (still prefilling) waits cleanly via bool prefill_ready.
            late_messages = [{"role": "user", "content": "drafter-after-actor"}]
            late_actor = {**actor_body, "request_id": "req-early-actor", "messages": late_messages}
            late_drafter = {**drafter_body, "messages": late_messages}
            cp.register_actor_context("req-early-actor", late_actor, wait_for_prefill=True)
            late_wait = asyncio.create_task(
                cp.acquire_prefix_prefill(late_drafter, timeout_s=1.0, actor_request_id="req-early-actor")
            )
            await asyncio.sleep(0.01)
            self.assertFalse(late_wait.done())
            cp.register_actor_token_ids("req-early-actor", [70, 80, 90], prompt_text="<|im_start|>assistant\n<think>\n")
            (await late_wait)(False)
            late_plan = cp.plan_kv_shared_chat_request(
                late_drafter, render_prompt=fail_render, encode_tokens=lambda text: [ord(ch) for ch in text[:4]]
            )
            self.assertEqual(late_plan["cache_mode"], "exact_ids")
            self.assertEqual(late_plan["completion_body"]["prompt"][:3], [70, 80, 90])

            # Concurrent Drafters without an Actor ID coalesce behind the first Drafter's prefill.
            drafter_pre = {**drafter_body, "messages": [{"role": "user", "content": "drafter-first"}]}
            leader_release = await cp.acquire_prefix_prefill(drafter_pre, timeout_s=1.0)
            follower_task = asyncio.create_task(cp.acquire_prefix_prefill(drafter_pre, timeout_s=1.0))
            await asyncio.sleep(0.01)
            self.assertFalse(follower_task.done())
            leader_release(True)
            (await follower_task)(False)
            # Subsequent Drafter on the warmed prefix returns immediately without waiting.
            (await cp.acquire_prefix_prefill(drafter_pre, timeout_s=1.0))(False)

        asyncio.run(_run())

    def test_concurrent_drafters_coalesce_into_exact_logprob_branches(self) -> None:
        upstream_prompts: list[list[int]] = []
        upstream_stops: list[Any] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            if request.url.path == "/v1/chat/completions":
                prompt_text = "[thinking=True|tools=1]user:branch-test<think>\n"
                prompt_ids = [ord(c) for c in prompt_text]
                sse = (
                    f'data: {json.dumps({"id": "c-br", "prompt_token_ids": prompt_ids, "prompt_text": prompt_text, "choices": [{"index": 0, "delta": {"content": "ok"}, "token_ids": [111, 107]}]})}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
            if request.url.path == "/v1/completions":
                prompt_ids = list(payload["prompt"])
                upstream_prompts.append(prompt_ids)
                upstream_stops.append(payload.get("stop"))
                if payload.get("logprobs"):
                    # Primary emits "read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
                    # with top alternatives at 'a' -> 'b' (-0.4) and 'c' (-0.9).
                    text = "read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
                    tids = [ord(ch) for ch in text]
                    a_idx = text.index("a.py")
                    tok_lps = [-0.01] * len(tids)
                    top_lps: list[dict[str, float]] = [{f"token_id:{t}": -0.01} for t in tids]
                    top_lps[a_idx] = {
                        f"token_id:{ord('a')}": -0.2,
                        f"token_id:{ord('b')}": -0.4,
                        f"token_id:{ord('c')}": -0.9,
                    }
                    # Also put a high-prob alternative at closing tag to confirm closing boundary is excluded.
                    top_lps[-1] = {f"token_id:{tids[-1]}": -0.05, f"token_id:{ord('x')}": -0.1}
                    chunk = {
                        "choices": [{
                            "text": text,
                            "token_ids": tids,
                            "logprobs": {"token_logprobs": tok_lps, "top_logprobs": top_lps},
                        }]
                    }
                    sse = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
                    return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
                # Branched continuation completes ".py\n</parameter>\n</function>\n</tool_call>"
                tail = ".py\n</parameter>\n</function>\n</tool_call>"
                sse = f'data: {json.dumps({"choices": [{"text": tail}]})}\n\ndata: [DONE]\n\n'
                return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
            return httpx.Response(404)

        async def _run() -> None:
            app, _cp, events = self._make_gateway(handler)
            tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
            messages = [{"role": "user", "content": "branch-test"}]
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                actor_resp = await client.post("/v1/chat/completions", json={
                    "model": "Qwen/Qwen3.5-35B-A3B", "request_id": "req-br", "stream": True,
                    "messages": messages, "tools": tools, "chat_template_kwargs": {"enable_thinking": True},
                })
                self.assertEqual(actor_resp.status_code, 200)
                drafter_reqs = [
                    {
                        "model": "Qwen/Qwen3.5-35B-A3B", "stream": True, "messages": messages, "tools": tools,
                        "tool_choice": "required", "parallel_tool_calls": True, "temperature": 0.0 if i == 0 else 0.4,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    for i in range(3)
                ]
                resps = await asyncio.gather(*(client.post("/v1/chat/completions", json=b) for b in drafter_reqs))
                paths: list[str] = []
                for resp in resps:
                    self.assertEqual(resp.status_code, 200)
                    for line in resp.text.splitlines():
                        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                            continue
                        obj = json.loads(line[5:].strip())
                        tcs = (obj.get("choices") or [{}])[0].get("delta", {}).get("tool_calls") or []
                        for tc in tcs:
                            paths.append(json.loads(tc["function"]["arguments"])["path"])
                self.assertEqual(sorted(paths), ["a.py", "b.py", "c.py"])
                branch_modes = sorted(e["branch_mode"] for e in events if e.get("event") == "drafter_kv_shared")
                self.assertEqual(branch_modes, ["branch_0", "branch_1", "primary"])
                base_len = len(upstream_prompts[0])
                self.assertTrue(all(p[:base_len] == upstream_prompts[0] for p in upstream_prompts[1:]))
                self.assertEqual(upstream_stops[1:], [["</tool_call>"], ["</tool_call>"]])

            # Single-branch header skips logprobs; warm-conversation turn 2 skips actor prefill barrier.
            seen_logprobs: list[bool] = []
            def single_handler(request: httpx.Request) -> httpx.Response:
                payload = json.loads(request.content.decode("utf-8"))
                if request.url.path == "/v1/completions":
                    seen_logprobs.append(bool(payload.get("logprobs")))
                    sse = f'data: {json.dumps({"choices": [{"text": "read>\\n<parameter=path>\\nz.py\\n</parameter>\\n</function>\\n</tool_call>"}]})}\n\ndata: [DONE]\n\n'
                    return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
                return httpx.Response(404)

            app2, cp2, events2 = self._make_gateway(single_handler)
            long_prompt = "[thinking=True|tools=1]user:" + ("x" * 40) + "<think>\n"
            t1_msgs = [{"role": "user", "content": "x" * 40}]
            t2_msgs = [*t1_msgs, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
            cp2.register_actor_context("req-t1", {"model": "Qwen/Qwen3.5-35B-A3B", "messages": t1_msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}, wait_for_prefill=True)
            cp2.register_actor_token_ids("req-t1", [ord(c) for c in long_prompt], prompt_text=long_prompt)
            cp2.register_actor_context("req-t2", {"model": "Qwen/Qwen3.5-35B-A3B", "messages": t2_msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}, wait_for_prefill=True)
            # req-t2 has NOT finished prefill yet, yet warm conversation root allows turn 2 drafter to start immediately!
            rel = await asyncio.wait_for(
                cp2.acquire_prefix_prefill(
                    {"model": "Qwen/Qwen3.5-35B-A3B", "messages": t2_msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": False}},
                    timeout_s=1.0,
                    actor_request_id="req-t2",
                ),
                timeout=0.1,
            )
            rel(False)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://test") as c2:
                r_single = await c2.post(
                    "/v1/chat/completions",
                    json={
                        "model": "Qwen/Qwen3.5-35B-A3B", "stream": True, "messages": t2_msgs, "tools": tools,
                        "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False},
                    },
                    headers={"x-speculation-branches": "1"},
                )
                self.assertEqual(r_single.status_code, 200)
            self.assertEqual(seen_logprobs, [False])
            self.assertTrue(any(e.get("event") == "drafter_kv_shared" and e.get("branch_mode") == "single" for e in events2))

            # When primary completes cleanly with no branch points, siblings short-circuit without duplicating upstream calls.
            empty_calls = 0
            def empty_primary_handler(request: httpx.Request) -> httpx.Response:
                nonlocal empty_calls
                if request.url.path == "/v1/completions":
                    empty_calls += 1
                    sse = f'data: {json.dumps({"choices": [{"text": "done", "token_ids": [ord("d")], "logprobs": {"token_logprobs": [-0.01], "top_logprobs": [{"token_id:100": -0.01}]}}]})}\n\ndata: [DONE]\n\n'
                    return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
                return httpx.Response(404)

            app3, cp3, events3 = self._make_gateway(empty_primary_handler)
            cp3.register_actor_context("req-e", {"model": "Qwen/Qwen3.5-35B-A3B", "messages": t1_msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}, wait_for_prefill=True)
            cp3.register_actor_token_ids("req-e", [ord(c) for c in long_prompt], prompt_text=long_prompt)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app3), base_url="http://test") as c3:
                req_json = {"model": "Qwen/Qwen3.5-35B-A3B", "stream": True, "messages": t1_msgs, "tools": tools, "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False}}
                r1 = await c3.post("/v1/chat/completions", json=req_json, headers={"x-speculation-branches": "3"})
                r2 = await c3.post("/v1/chat/completions", json=req_json, headers={"x-speculation-branches": "3"})
                self.assertEqual((r1.status_code, r2.status_code), (200, 200))
            self.assertEqual(empty_calls, 1)
            self.assertTrue(any(e.get("event") == "drafter_kv_shared" and e.get("branch_mode") == "skipped_empty" for e in events3))

            # Certified split token wakes branch_0 BEFORE primary finishes streaming.
            branch_started = asyncio.Event()
            release_primary_tail = asyncio.Event()
            primary_text_head = "read>\n<parameter=path>\na"
            primary_text_tail = ".py\n</parameter>\n</function>\n</tool_call>"

            class _TwoStagePrimaryStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    import math
                    head_tids = [ord(ch) for ch in primary_text_head]
                    a_idx = len(head_tids) - 1
                    tok_lps = [math.log(0.99)] * len(head_tids)
                    top_lps: list[dict[str, float]] = [{f"token_id:{t}": math.log(0.99)} for t in head_tids]
                    tok_lps[a_idx] = math.log(0.55)
                    top_lps[a_idx] = {f"token_id:{ord('a')}": math.log(0.55), f"token_id:{ord('b')}": math.log(0.40)}
                    chunk1 = {"choices": [{"text": primary_text_head, "token_ids": head_tids, "logprobs": {"token_logprobs": tok_lps, "top_logprobs": top_lps}}]}
                    yield f"data: {json.dumps(chunk1)}\n\n".encode("utf-8")
                    await asyncio.wait_for(release_primary_tail.wait(), timeout=2.0)
                    tail_tids = [ord(ch) for ch in primary_text_tail]
                    chunk2 = {"choices": [{"text": primary_text_tail, "token_ids": tail_tids, "logprobs": {"token_logprobs": [math.log(0.99)] * len(tail_tids), "top_logprobs": [{f"token_id:{t}": math.log(0.99)} for t in tail_tids]}}]}
                    yield f"data: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n".encode("utf-8")

            def early_branch_handler(request: httpx.Request) -> httpx.Response:
                payload = json.loads(request.content.decode("utf-8"))
                if request.url.path == "/v1/completions":
                    if payload.get("logprobs"):
                        return httpx.Response(200, stream=_TwoStagePrimaryStream(), headers={"content-type": "text/event-stream"})
                    branch_started.set()
                    release_primary_tail.set()
                    sse = f'data: {json.dumps({"choices": [{"text": primary_text_tail}]})}\n\ndata: [DONE]\n\n'
                    return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
                return httpx.Response(404)

            app4, cp4, events4 = self._make_gateway(early_branch_handler)
            cp4.register_actor_context("req-early", {"model": "Qwen/Qwen3.5-35B-A3B", "messages": t1_msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}, wait_for_prefill=True)
            cp4.register_actor_token_ids("req-early", [ord(c) for c in long_prompt], prompt_text=long_prompt)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app4), base_url="http://test") as c4:
                early_reqs = [
                    {
                        "model": "Qwen/Qwen3.5-35B-A3B", "stream": True, "messages": t1_msgs, "tools": tools,
                        "tool_choice": "required", "temperature": 0.0 if i == 0 else 0.4,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    for i in range(2)
                ]
                early_resps = await asyncio.gather(*(c4.post("/v1/chat/completions", json=b) for b in early_reqs))
                self.assertEqual([r.status_code for r in early_resps], [200, 200])
            self.assertTrue(branch_started.is_set())
            self.assertTrue(any(e.get("event") == "drafter_kv_shared" and e.get("early_branches", 0) >= 1 for e in events4))

            # Requests whose JSON messages differ (e.g. stripped reasoning_content / tool_call_id)
            # but render to the same token prompt reuse the cached branch group and advance to next branches.
            # When all logprob branches are exhausted, greedy follow-ups skip without re-decoding primary.
            r_follow = await httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test").__aenter__()
            try:
                before_comp_calls = len(upstream_prompts)
                resp_next = await r_follow.post(
                    "/v1/chat/completions",
                    json={
                        "model": "Qwen/Qwen3.5-35B-A3B", "stream": True,
                        "messages": [{"role": "user", "content": "branch-test", "name": "ignored-by-template"}],
                        "tools": tools, "tool_choice": "required", "parallel_tool_calls": True,
                        "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                self.assertEqual(resp_next.status_code, 200)
                self.assertEqual(len(upstream_prompts), before_comp_calls)
            finally:
                await r_follow.aclose()
            self.assertEqual(sum(1 for e in events if e.get("event") == "drafter_kv_shared" and e.get("branch_mode") == "primary"), 1)
            self.assertTrue(any(e.get("event") == "drafter_kv_shared" and e.get("branch_mode") == "skipped_exhausted" for e in events))
            # Cached drafter continuation prefixes are detected synchronously without a threadpool hop.
            peer_payload = {
                "model": "Qwen/Qwen3.5-35B-A3B", "stream": True,
                "messages": [{"role": "user", "content": "branch-test"}, {"role": "assistant", "content": "ok"}],
                "tools": tools, "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False},
            }
            peer_sig = _cp.prefix_signature(peer_payload)
            self.assertFalse(_cp.has_cached_prefix(peer_sig))
            _cp.plan_kv_shared_chat_request(peer_payload, render_prompt=lambda m, t, kw: "peer-prompt", encode_tokens=lambda s: [ord(c) for c in s], prefix_sig=peer_sig)
            self.assertTrue(_cp.has_cached_prefix(peer_sig))

            # An initial empty role SSE delta does not wake prefill_ready prematurely before prompt_token_ids arrives.
            def split_header_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/chat/completions":
                    p_ids = [ord(c) for c in "[thinking=True|tools=1]user:role-first<think>\n"]
                    sse = (
                        f'data: {json.dumps({"id": "c-role", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})}\n\n'
                        f'data: {json.dumps({"id": "c-role", "prompt_token_ids": p_ids, "choices": [{"index": 0, "delta": {"content": "ok"}, "token_ids": [111, 107]}]})}\n\n'
                        "data: [DONE]\n\n"
                    )
                    return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
                return httpx.Response(404)

            app5, cp5, _ = self._make_gateway(split_header_handler)
            saw_ids_on_wake = False

            async def _wait_role_prefill() -> None:
                nonlocal saw_ids_on_wake
                await cp5.fork_runner._wait_for_prewarmed_context("req-role", 2.0)
                saw_ids_on_wake = cp5.fork_runner._actors["req-role"].prompt_ids is not None

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app5), base_url="http://test") as c5:
                cp5.register_actor_context("req-role", {
                    "model": "Qwen/Qwen3.5-35B-A3B", "stream": True,
                    "messages": [{"role": "user", "content": "role-first"}], "tools": tools,
                    "chat_template_kwargs": {"enable_thinking": True},
                }, wait_for_prefill=True)
                wait_r = asyncio.create_task(_wait_role_prefill())
                resp_role = await c5.post("/v1/chat/completions", json={
                    "model": "Qwen/Qwen3.5-35B-A3B", "request_id": "req-role", "stream": True,
                    "messages": [{"role": "user", "content": "role-first"}], "tools": tools,
                    "chat_template_kwargs": {"enable_thinking": True},
                })
                self.assertEqual(resp_role.status_code, 200)
                await asyncio.wait_for(wait_r, timeout=1.0)
            self.assertTrue(saw_ids_on_wake)

            # _apply_chat_template normalizes OpenAI text-only content part lists and stringified tool_call arguments.
            from self_speculation.gateway import _apply_chat_template

            seen_arg_types: list[type] = []
            seen_contents: list[Any] = []

            class _MappingArgsTokenizer:
                def apply_chat_template(self, messages, *, tools=None, tokenize=False, add_generation_prompt=True, **_kw):
                    for msg in messages:
                        content = msg.get("content")
                        seen_contents.append(content)
                        if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
                            raise TypeError('can only concatenate str (not "list") to str')
                        for tc in msg.get("tool_calls") or ():
                            args = tc["function"]["arguments"]
                            seen_arg_types.append(type(args))
                            if not isinstance(args, dict):
                                raise TypeError("Can only get item pairs from a mapping.")
                    return "ok"

            rendered = _apply_chat_template(
                _MappingArgsTokenizer(),
                [
                    {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": " there"}]},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "ok"}]},
                ],
                tools,
                tokenize=False,
                kwargs={"enable_thinking": True},
            )
            self.assertEqual(rendered, "ok")
            self.assertEqual(seen_arg_types, [dict])
            self.assertEqual(seen_contents, ["hi there", "", "ok"])

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
