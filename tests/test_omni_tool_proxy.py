#!/usr/bin/env python3
"""Pure-CPU unit tests for `omni_tool_proxy.py` and `openai_tool_loop.py`.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))

Covers:
  1. `v3.0.0` dynamic `reserve_floor` per-turn admission cap & `finish_reason == "length"`
     rescue turn while preserving `tools` + `tool_choice="auto"` byte-identically across
     rounds (NO KV-cache-busting `tools=[]` stripping!).
  2. Real-world harness coexistence (NO `client_tools_exclusive` benchmaxxing!):
     - When caller tools (`read_file`, `get_weather`, etc.) ARE present, `omni_*` tools &
       offline KBs remain injected and active alongside caller tools in both non-streaming
       and streaming requests, executing internal `omni_*` calls while yielding caller tool
       calls cleanly.
     - Capability-overlapping harness tools (e.g. `bash`) yield only the overlapping
       `omni_lua` tool while keeping `omni_kb_search`, `omni_kb_get`, `omni_math`, and
       `omni_sym` active.
     - `--client-tools-exclusive`, `--no-client-tools-exclusive`, and
       `--final-answer-reserve-tokens` flags are absent/rejected.
  3. Verbatim `v3.0.0` `CORE5_SCOPED_V3_SYSTEM_CONTRACT` & tool descriptions (no chilling
     `"Skip tools when unnecessary"` lead bullet or `"word-count/letter-count"` math ban)
     plus strict MCP & OpenAI schema token budget ceilings.
  4. Pure plumbing/reliability hardening:
     - Streaming SSE (`stream: true`) with `chat.completion.chunk` and dense 0-based
       `tool_calls[].index` on multi-round `omni_*`, plus live SSE relay in `passthrough`.
     - Real upstream 4xx + `Retry-After` preservation via `UpstreamHttpError` (and 5xx -> 502).
     - Lone UTF-16 surrogate-safe JSON encoding across SSE, proxy responses, and upstream POSTs.
     - Strict HTTP/1.1 `Transfer-Encoding: chunked` body parsing, trailer limits, and RFC 9112
       conflicting `Transfer-Encoding` + `Content-Length` rejection.
"""

from __future__ import annotations

import copy
import http.client
import http.server
import json
import os
import resource
import socketserver
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from radiance_coproc_mcp.coproc_backend import (
    TOOL_SPECS,
    estimate_schema_tokens,
    get_mcp_tools,
)
from radiance_coproc_mcp.omni_tool_proxy import (
    ThreadingHTTPServer,
    _encode_sse_event,
    _parse_disable_tools,
    build_arg_parser,
    make_handler,
)
from radiance_coproc_mcp.openai_tool_loop import (
    CORE5_SCOPED_V3_DESCRIPTIONS,
    CORE5_SCOPED_V3_SYSTEM_CONTRACT,
    UpstreamHttpError,
    _compute_reserve_floor,
    _has_unclosed_code_fence,
    _strip_disarmed_tool_protocol_blocks,
    _strip_unclosed_tool_protocol_tail,
    chat_completions_request,
    get_openai_tools,
    resolve_tool_routing,
    run_with_omni_tools,
)


EXPECTED_V310_SYSTEM_CONTRACT: str = (
    "Tool & response guidelines:\n"
    "- Code completeness: Keep code answers thorough and self-contained with all required "
    "headers, imports, declarations, and requested tags—never abbreviate or split off "
    "incomplete usage stubs simply because tools are available.\n"
    "- Strict formats: When the user explicitly requests raw output (e.g., raw JSON, "
    "code-only) or strict word/character/format constraints, output ONLY the requested content "
    "verbatim with zero conversational preamble or verification commentary; otherwise respond "
    "naturally and clearly. Follow exact requested delimiters/sections verbatim and never quote "
    "or mention excluded/forbidden words in preambles or metadata.\n"
    "- Verification & fidelity: Sanity-check Lua scripts on tiny hand-verified base cases, "
    "independently verify final target-language code syntax and edge cases, and preserve exact "
    "retrieved canonical numbers, paths, units, and names verbatim."
)


def _disable_coredumps() -> None:
    if os.name == "posix":
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except Exception:
            pass


class _StubCoprocBackend:
    """Zero-subprocess deterministic stub backend for pure-CPU proxy & loop tests."""

    kb_enabled = True

    def __init__(self) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []

    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        allowed_tools: Any = None,
        timeout_s: float = 10.0,
    ) -> Dict[str, Any]:
        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "omni_math":
            return {"ok": True, "is_error": False, "text": f"math_result({args.get('expr', '')})"}
        if name == "omni_lua":
            return {"ok": True, "is_error": False, "text": f"lua_result({args.get('code', '')})"}
        if name == "omni_sym":
            return {"ok": True, "is_error": False, "text": f"sym_result({args.get('expr', '')})"}
        if name == "omni_kb_search":
            return {"ok": True, "is_error": False, "text": 'doc_id="stub:doc" [pack: code] Stub Doc'}
        return {"ok": True, "is_error": False, "text": f"ok:{name}"}

    def close(self) -> None:
        return


class _StubBackendPool:
    """Stub BackendPool tracking acquisitions across proxy requests."""

    def __init__(self, backend: Optional[_StubCoprocBackend] = None) -> None:
        self.backend = backend or _StubCoprocBackend()
        self.acquire_count = 0
        self.release_count = 0

    def acquire(self) -> _StubCoprocBackend:
        self.acquire_count += 1
        return self.backend

    def release(self, b: _StubCoprocBackend) -> None:
        self.release_count += 1

    def close(self) -> None:
        self.backend.close()


class _MockUpstreamServer:
    """Threaded mock OpenAI upstream supporting JSON responses, SSE streams, and error status codes."""

    def __init__(
        self,
        responder: Callable[[Dict[str, Any], Dict[str, str]], Any],
    ) -> None:
        self.received_payloads: List[Dict[str, Any]] = []
        self.received_headers: List[Dict[str, str]] = []
        self._responder = responder

        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                body = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                outer.received_payloads.append(payload)
                outer.received_headers.append(hdrs)
                res = outer._responder(payload, hdrs)
                extra_resp_hdrs: Dict[str, str] = {}
                if len(res) == 4:
                    status, ctype, data, extra_resp_hdrs = res
                else:
                    status, ctype, data = res
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                for hk, hv in extra_resp_hdrs.items():
                    self.send_header(hk, hv)
                if "text/event-stream" not in ctype:
                    self.send_header("Content-Length", str(len(data)))
                else:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()

        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self._srv = _Srv(("127.0.0.1", 0), _Handler)
        self.port = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def _json_resp(obj: Dict[str, Any], status: int = 200) -> Tuple[int, str, bytes]:
    return status, "application/json", json.dumps(obj).encode("utf-8")


def _http_post_raw(
    url: str,
    body: bytes,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    req = urllib.request.Request(
        url,
        data=body,
        headers=headers or {"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            hdrs = {k.lower(): v for k, v in exc.headers.items()}
            return exc.code, hdrs, exc.read()
        finally:
            exc.close()


def _parse_sse_events(raw: bytes) -> Tuple[List[Dict[str, Any]], bool]:
    events: List[Dict[str, Any]] = []
    saw_done = False
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        events.append(json.loads(payload))
    return events, saw_done


def _start_proxy(
    upstream: str,
    *,
    mode: str = "omni_5_scoped_v3",
    pool: Optional[_StubBackendPool] = None,
    telemetry_path: Optional[Path] = None,
    max_tool_rounds: int = 8,
    drop_prior_think: str = "auto",
    max_model_len: Optional[int] = None,
    disable_tools: Optional[List[str]] = None,
    terminal_tool_logit_bias: Optional[Dict[str, float]] = None,
) -> Tuple[ThreadingHTTPServer, str, _StubBackendPool]:
    eff_pool = pool if pool is not None else _StubBackendPool()
    handler_cls = make_handler(
        upstream=upstream,
        mode=mode,
        pool=eff_pool,  # type: ignore[arg-type]
        telemetry_path=telemetry_path,
        max_tool_rounds=max_tool_rounds,
        timeout_s=30.0,
        arm_label="unit_test",
        suite_label="synthetic",
        drop_prior_think=drop_prior_think,
        max_model_len=max_model_len,
        disable_tools=disable_tools,
        terminal_tool_logit_bias=terminal_tool_logit_bias,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}", eff_pool


class TestV300ReserveFloorAndLengthRescue(unittest.TestCase):
    """Verify v3.0.0 per-turn admission cap, length rescue, and KV-cache-safe tool preservation."""

    def test_01_admission_cap_and_tools_preserved_across_rounds(self) -> None:
        backend = _StubCoprocBackend()
        seen_tools: List[List[Dict[str, Any]]] = []
        seen_tool_choices: List[Any] = []
        seen_max_tokens: List[Optional[int]] = []
        seen_messages: List[List[Dict[str, Any]]] = []

        def model(
            messages: List[Dict[str, Any]],
            tools: List[Dict[str, Any]],
            tool_choice: Any = None,
            max_tokens: Optional[int] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen_tools.append(list(tools))
            seen_tool_choices.append(tool_choice)
            seen_max_tokens.append(max_tokens)
            seen_messages.append([dict(m) for m in messages])
            if len(seen_tools) == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "tc_1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "6*7"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12780, "total_tokens": 12880},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Final answer: 42"},
                }],
                "usage": {"prompt_tokens": 150, "completion_tokens": 120, "total_tokens": 270},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Compute 6*7"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=model,
        )
        # reserve_floor = clamp(int(0.22 * 16384), 2560, 4096) = 3604
        # Round 1 admission cap = 16384 - 3604 = 12780; Round 2 gets full remaining 3604!
        self.assertEqual(_compute_reserve_floor(16384), 3604)
        self.assertEqual(seen_max_tokens, [16384 - 3604, 16384 - 12780])
        # Byte-identical tools & tool_choice="auto" across ALL rounds (NO tools=[] stripping!)
        self.assertEqual(len(seen_tools[0]), 5)
        self.assertEqual(seen_tools[1], seen_tools[0])
        self.assertEqual(seen_tool_choices, ["auto", "auto"])
        self.assertEqual(seen_messages[1][-1]["role"], "tool")
        self.assertIn("tool phase complete", seen_messages[1][-1]["content"])
        self.assertEqual(res["content"], "Final answer: 42")
        self.assertEqual(res["finish_reason"], "stop")

    def test_02_length_rescue_turn_on_admission_cap_hit(self) -> None:
        backend = _StubCoprocBackend()
        seen_max_tokens: List[Optional[int]] = []
        seen_tools: List[List[Dict[str, Any]]] = []
        seen_messages: List[List[Dict[str, Any]]] = []

        def length_cap_model(
            messages: List[Dict[str, Any]],
            tools: List[Dict[str, Any]],
            max_tokens: Optional[int] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen_max_tokens.append(max_tokens)
            seen_tools.append(list(tools))
            seen_messages.append([dict(m) for m in messages])
            if len(seen_max_tokens) == 1:
                # Hit admission cap (12780) with empty visible content -> length rescue MUST fire!
                return {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Long derivation hitting admission cap...",
                        },
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 12780, "total_tokens": 12980},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Rescued final answer"},
                }],
                "usage": {"prompt_tokens": 400, "completion_tokens": 150, "total_tokens": 550},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Hard coding problem"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=length_cap_model,
        )
        self.assertEqual(res["rounds"], 2)
        self.assertEqual(res["finish_reason"], "stop")
        self.assertEqual(res["content"], "Rescued final answer")
        self.assertEqual(seen_max_tokens, [16384 - 3604, 3604])
        # Tools remain byte-identical on the rescue turn too (KV prefix cache stays hot!)
        self.assertEqual(len(seen_tools[0]), 5)
        self.assertEqual(seen_tools[1], seen_tools[0])
        self.assertEqual(seen_messages[1][-1]["role"], "user")
        self.assertIn("reasoning cap reached", seen_messages[1][-1]["content"])

    def test_03_wire_level_proxy_preserves_tools_and_enforces_admission_cap(self) -> None:
        turn = {"n": 0}

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            turn["n"] += 1
            if turn["n"] == 1:
                return _json_resp({
                    "id": "up-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "wire_1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "7*8"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12780, "total_tokens": 12880},
                })
            return _json_resp({
                "id": "up-2",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "56"},
                }],
                "usage": {"prompt_tokens": 150, "completion_tokens": 10, "total_tokens": 160},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, _ = _start_proxy(up.url)
        try:
            code, _, body = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Compute 7*8"}],
                    "max_tokens": 16384,
                }).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            resp = json.loads(body.decode("utf-8"))
            self.assertEqual(resp["choices"][0]["message"]["content"], "56")
            self.assertEqual(len(up.received_payloads), 2)
            # Round 1 enforces admission cap (12780); Round 2 gets remaining 3604 and KEEPS tools byte-identical!
            self.assertEqual(up.received_payloads[0]["max_tokens"], 16384 - 3604)
            self.assertEqual(up.received_payloads[1]["max_tokens"], 3604)
            self.assertEqual(len(up.received_payloads[0]["tools"]), 5)
            self.assertEqual(up.received_payloads[1]["tools"], up.received_payloads[0]["tools"])
            self.assertEqual(up.received_payloads[1]["tool_choice"], "auto")
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()

    def test_04_multi_tool_notice_once_and_zero_infinite_loop(self) -> None:
        backend = _StubCoprocBackend()
        seen_msgs_r2: List[Dict[str, Any]] = []
        seen_tools_lens: List[int] = []

        def multi_call_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_tools_lens.append(len(tools))
            if len(seen_tools_lens) == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "m1", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"1+1"}'}},
                                {"id": "m2", "type": "function", "function": {"name": "omni_lua", "arguments": '{"code":"return 2"}'}},
                                {"id": "m3", "type": "function", "function": {"name": "omni_sym", "arguments": '{"expr":"diff(x,x)"}'}},
                            ],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 13000, "total_tokens": 13100},
                }
            seen_msgs_r2.extend(messages)
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "All 3 done"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Run 3 tools"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=multi_call_model,
        )
        self.assertEqual(seen_tools_lens, [5, 5])
        tool_msgs = [m for m in seen_msgs_r2 if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["m1", "m2", "m3"])
        self.assertNotIn("tool phase complete", tool_msgs[0]["content"])
        self.assertNotIn("tool phase complete", tool_msgs[1]["content"])
        self.assertIn("tool phase complete", tool_msgs[2]["content"])
        self.assertEqual(res["content"], "All 3 done")

        # Zero infinite loop even if rogue upstream keeps emitting tool_calls in synthesis mode!
        rogue_backend = _StubCoprocBackend()
        rogue_calls = 0

        def rogue_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            nonlocal rogue_calls
            rogue_calls += 1
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": f"rogue_{rogue_calls}",
                            "type": "function",
                            "function": {"name": "omni_math", "arguments": json.dumps({"expr": f"{rogue_calls}+1"})},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 13000 if rogue_calls == 1 else 500},
            }

        res_rogue = run_with_omni_tools(
            messages=[{"role": "user", "content": "Loop test"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=rogue_backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=rogue_model,
        )
        self.assertLessEqual(rogue_calls, 3)
        self.assertEqual(len(rogue_backend.calls), 1)
        self.assertEqual(res_rogue["finish_reason"], "max_tool_rounds")


class TestCallerToolsKeepOmniActive(unittest.TestCase):
    """Regression tests proving caller/harness tools NEVER disable or strip omni_* tools."""

    def test_01_caller_tools_keep_all_omni5_active_and_cooperate(self) -> None:
        turn = {"n": 0}

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            turn["n"] += 1
            if turn["n"] == 1:
                # Round 1: model uses omni_math internally while caller tools are declared
                return _json_resp({
                    "id": "coop-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call_omni_1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr":"19*23"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75},
                })
            # Round 2: model calls caller's read_file tool -> proxy yields directly to caller
            return _json_resp({
                "id": "coop-2",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_read_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"README.md"}'},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 80, "completion_tokens": 12, "total_tokens": 92},
            })

        with tempfile.TemporaryDirectory() as td:
            telem_path = Path(td) / "telem.jsonl"
            up = _MockUpstreamServer(responder)
            srv, proxy_url, pool = _start_proxy(up.url, telemetry_path=telem_path)
            try:
                harness_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a file from the workspace",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    },
                ]
                req_payload = {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Check 19*23 and read README.md"}],
                    "tools": harness_tools,
                    "tool_choice": "auto",
                }
                code, _, body = _http_post_raw(
                    f"{proxy_url}/v1/chat/completions",
                    json.dumps(req_payload).encode("utf-8"),
                )
                self.assertEqual(code, 200)
                resp = json.loads(body.decode("utf-8"))
                self.assertEqual(resp["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file")

                # Upstream MUST receive BOTH caller tools AND all 5 omni_* tools!
                sent_names = [t["function"]["name"] for t in up.received_payloads[0]["tools"]]
                for expected in (
                    "read_file",
                    "get_weather",
                    "omni_kb_search",
                    "omni_kb_get",
                    "omni_math",
                    "omni_sym",
                    "omni_lua",
                ):
                    self.assertIn(expected, sent_names)
                # Backend pool WAS acquired and executed omni_math internally!
                self.assertEqual(pool.acquire_count, 1)
                self.assertEqual(pool.backend.calls, [("omni_math", {"expr": "19*23"})])

                telem = json.loads(telem_path.read_text(encoding="utf-8").strip())
                self.assertTrue(telem["has_client_tools"])
                self.assertEqual(telem["tool_rounds"], 1)
                self.assertEqual(telem["client_tool_calls"], 1)
                self.assertNotIn("client_tools_passthrough", telem)
            finally:
                srv.shutdown()
                srv.server_close()
                up.close()

    def test_02_caller_bash_yields_only_omni_lua_and_empty_tools_gets_v3_contract(self) -> None:
        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            return _json_resp({
                "id": "up-ok",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, pool = _start_proxy(up.url)
        try:
            # 1. Caller declares `bash` -> yields only overlapping omni_lua; KB/math/sym remain active!
            bash_req = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Inspect workspace"}],
                "tools": [{"type": "function", "function": {"name": "bash", "description": "Execute shell commands"}}],
            }
            code1, _, _ = _http_post_raw(f"{proxy_url}/v1/chat/completions", json.dumps(bash_req).encode("utf-8"))
            self.assertEqual(code1, 200)
            sent_bash_names = [t["function"]["name"] for t in up.received_payloads[-1]["tools"]]
            self.assertIn("bash", sent_bash_names)
            self.assertNotIn("omni_lua", sent_bash_names)
            for kept in ("omni_kb_search", "omni_kb_get", "omni_math", "omni_sym"):
                self.assertIn(kept, sent_bash_names)
            self.assertEqual(pool.acquire_count, 1)

            # 2. Empty `tools: []` -> gets all 5 omni_* tools + verbatim v3.0.0 system contract!
            code2, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}], "tools": []}).encode("utf-8"),
            )
            self.assertEqual(code2, 200)
            sent_empty = up.received_payloads[-1]
            self.assertEqual(len(sent_empty["tools"]), 5)
            self.assertEqual(sent_empty["messages"][0]["role"], "system")
            self.assertEqual(sent_empty["messages"][0]["content"], EXPECTED_V310_SYSTEM_CONTRACT)

            # 3. Omitted `tools` -> gets all 5 omni_* tools + verbatim v3.1.0 system contract!
            code3, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi again"}]}).encode("utf-8"),
            )
            self.assertEqual(code3, 200)
            sent_omitted = up.received_payloads[-1]
            self.assertEqual(len(sent_omitted["tools"]), 5)
            self.assertEqual(sent_omitted["messages"][0]["content"], EXPECTED_V310_SYSTEM_CONTRACT)
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()

    def test_03_client_tools_exclusive_removed_everywhere(self) -> None:
        ap = build_arg_parser()
        with self.assertRaises(SystemExit):
            ap.parse_args(["--client-tools-exclusive"])
        with self.assertRaises(SystemExit):
            ap.parse_args(["--no-client-tools-exclusive"])
        with self.assertRaises(SystemExit):
            ap.parse_args(["--final-answer-reserve-tokens", "4096"])
        with self.assertRaises(TypeError):
            make_handler(
                upstream="http://127.0.0.1:8000",
                mode="omni_5_scoped_v3",
                pool=None,
                telemetry_path=None,
                max_tool_rounds=8,
                timeout_s=30.0,
                arm_label="t",
                suite_label="s",
                client_tools_exclusive=True,  # type: ignore[call-arg]
            )
        with self.assertRaises(TypeError):
            resolve_tool_routing([], client_tools_exclusive=True)  # type: ignore[call-arg]


class TestV300ContractAndToolDescriptions(unittest.TestCase):
    """Verify CORE5_SCOPED_V3_SYSTEM_CONTRACT & tool descriptions preserve v3.1.0 guidelines."""

    def test_01_system_contract_and_descriptions_match_v300_verbatim(self) -> None:
        self.assertEqual(CORE5_SCOPED_V3_SYSTEM_CONTRACT, EXPECTED_V310_SYSTEM_CONTRACT)
        self.assertNotIn("Skip tools when unnecessary", CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        self.assertNotIn("word-count/letter-count", CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        self.assertIn("excluded/forbidden words", CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        self.assertIn("requested delimiters/sections verbatim", CORE5_SCOPED_V3_SYSTEM_CONTRACT)

        # Ensure chilling 74eaf9da prohibitions were removed
        for name, desc in CORE5_SCOPED_V3_DESCRIPTIONS.items():
            self.assertNotIn("Use ONLY", desc, f"Chilling 'Use ONLY' found in {name}")
        self.assertNotIn("word/character counting", CORE5_SCOPED_V3_DESCRIPTIONS["omni_math"])
        self.assertNotIn("never to draft, edit, or check prose", CORE5_SCOPED_V3_DESCRIPTIONS["omni_lua"])
        self.assertNotIn("word counts", TOOL_SPECS["omni_math"]["description"])
        self.assertNotIn("ONLY for exact external specs", TOOL_SPECS["omni_kb_search"]["description"])
        self.assertNotIn("ONLY for non-trivial enumeration", TOOL_SPECS["omni_lua"]["description"])

        # Verify TOOL_SPECS remain within strict MCP & OpenAI schema token budgets
        self.assertLess(estimate_schema_tokens(get_mcp_tools("core"))["est_tokens"], 680)
        self.assertLess(estimate_schema_tokens(get_mcp_tools("all"))["est_tokens"], 920)
        self.assertLess(estimate_schema_tokens(get_openai_tools("core"))["est_tokens"], 740)
        self.assertLess(estimate_schema_tokens(get_openai_tools("all"))["est_tokens"], 1000)


class TestStreamingErrorHandlingAndHttpHardening(unittest.TestCase):
    """Streaming SSE, passthrough SSE relay, error handling, HTTP/1.1 & surrogate hardening."""

    def test_01_streaming_omni_multi_round_preserves_tools_and_admission_cap(self) -> None:
        turn = {"n": 0}

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            turn["n"] += 1
            # Upstream tool-loop calls must NEVER leak `stream: true`
            self.assertNotIn("stream", payload)
            if turn["n"] == 1:
                return _json_resp({
                    "id": "s-up-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "Checking with omni_math.",
                            "tool_calls": [{
                                "id": "st1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "12*12"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 12780, "total_tokens": 12860},
                })
            return _json_resp({
                "id": "s-up-2",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "144",
                        "reasoning_content": "Result confirmed.",
                    },
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, _ = _start_proxy(up.url)
        try:
            code, hdrs, raw = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Compute 12*12"}],
                    "max_tokens": 16384,
                    "stream": True,
                }).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertIn("text/event-stream", hdrs.get("content-type", ""))
            events, saw_done = _parse_sse_events(raw)
            self.assertTrue(saw_done)
            self.assertGreaterEqual(len(events), 3)
            self.assertEqual(events[0]["object"], "chat.completion.chunk")
            self.assertEqual(events[0]["choices"][0]["delta"].get("role"), "assistant")
            full_content = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
            full_rc = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in events)
            self.assertEqual(full_content, "144")
            self.assertIn("Checking with omni_math.", full_rc)
            self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")
            # Round 1 used admission cap 12780; Round 2 preserved tools byte-identically!
            self.assertEqual(up.received_payloads[0]["max_tokens"], 16384 - 3604)
            self.assertEqual(up.received_payloads[1]["max_tokens"], 3604)
            self.assertEqual(up.received_payloads[1]["tools"], up.received_payloads[0]["tools"])
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()

    def test_02_streaming_passthrough_mode_sse_relay(self) -> None:
        sse_body = (
            'data: {"id":"sse-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
            'data: {"id":"sse-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":\\"Boston\\"}"}}]},"finish_reason":null}]}\n\n'
            'data: {"id":"sse-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":30,"completion_tokens":9}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            return 200, "text/event-stream; charset=utf-8", sse_body

        up = _MockUpstreamServer(responder)
        srv, proxy_url, pool = _start_proxy(up.url, mode="passthrough")
        try:
            req_payload = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Weather in Boston?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                "stream": True,
            }
            code, hdrs, raw = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps(req_payload).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertIn("text/event-stream", hdrs.get("content-type", ""))
            self.assertEqual(raw, sse_body)
            self.assertEqual(up.received_payloads[0], req_payload)
            self.assertEqual(pool.acquire_count, 0)
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()

    def test_03_non_streaming_stream_false_and_error_handling(self) -> None:
        fail_upstream = {"flag": False}

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            if fail_upstream["flag"]:
                return 500, "application/json", b'{"error":"upstream boom"}'
            return _json_resp({
                "id": "ns-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Non-stream OK"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, _ = _start_proxy(up.url)
        srv_pt, pt_url, _ = _start_proxy(up.url, mode="passthrough")
        try:
            # Explicit stream=False returns standard JSON chat.completion
            code, hdrs, body = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": False,
                }).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertIn("application/json", hdrs.get("content-type", ""))
            self.assertEqual(json.loads(body.decode("utf-8"))["choices"][0]["message"]["content"], "Non-stream OK")

            # Bad JSON -> 400
            c_bad, _, _ = _http_post_raw(f"{proxy_url}/v1/chat/completions", b"{not json")
            self.assertEqual(c_bad, 400)

            # Non-object JSON -> 400
            c_arr, _, _ = _http_post_raw(f"{proxy_url}/v1/chat/completions", b"[1, 2, 3]")
            self.assertEqual(c_arr, 400)

            # Invalid boolean max_tokens -> 400
            c_bool, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [], "max_tokens": True}).encode("utf-8"),
            )
            self.assertEqual(c_bool, 400)

            # Invalid temperature -> 400
            c_temp, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [], "temperature": "hot"}).encode("utf-8"),
            )
            self.assertEqual(c_temp, 400)

            # Non-finite NaN temperature -> 400
            c_nan, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                b'{"model":"qwen4","messages":[],"temperature":NaN}',
            )
            self.assertEqual(c_nan, 400)

            # max_tokens <= 0 -> 400
            c_zero_mt, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [], "max_tokens": 0}).encode("utf-8"),
            )
            self.assertEqual(c_zero_mt, 400)

            # Non-list tools -> 400
            c_bad_tools, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [], "tools": {}}).encode("utf-8"),
            )
            self.assertEqual(c_bad_tools, 400)

            # Non-boolean stream -> 400
            c_bad_stream, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [], "stream": "false"}).encode("utf-8"),
            )
            self.assertEqual(c_bad_stream, 400)

            # Unknown POST path -> 404
            c_404, _, _ = _http_post_raw(f"{proxy_url}/v1/unknown", b"{}")
            self.assertEqual(c_404, 404)

            # Upstream HTTP 500 -> 502 (both omni_5 & passthrough streaming)
            fail_upstream["flag"] = True
            c_502_ns, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}]}).encode("utf-8"),
            )
            self.assertEqual(c_502_ns, 502)

            c_502_st, _, _ = _http_post_raw(
                f"{pt_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                }).encode("utf-8"),
            )
            self.assertEqual(c_502_st, 502)
        finally:
            srv.shutdown()
            srv.server_close()
            srv_pt.shutdown()
            srv_pt.server_close()
            up.close()

    def test_04_cli_flags_and_backward_compatibility(self) -> None:
        ap = build_arg_parser()
        defaults = ap.parse_args([])
        self.assertEqual(defaults.host, "127.0.0.1")
        self.assertEqual(defaults.port, 8003)
        self.assertEqual(defaults.mode, "omni_5")
        self.assertEqual(defaults.drop_prior_think, "auto")
        self.assertFalse(defaults.no_kb)
        self.assertFalse(hasattr(defaults, "client_tools_exclusive"))
        self.assertFalse(hasattr(defaults, "final_answer_reserve_tokens"))

        custom = ap.parse_args([
            "--host", "0.0.0.0",
            "--port", "8010",
            "--upstream", "http://127.0.0.1:8002",
            "--mode", "omni_5_scoped_v3",
            "--workers", "4",
            "--max-tool-rounds", "6",
            "--drop-prior-think", "always",
            "--max-model-len", "32768",
            "--no-kb",
            "--enable-packs", "code",
            "--disable-packs", "world_ref",
            "--legacy-loop-compat",
        ])
        self.assertEqual(custom.mode, "omni_5_scoped_v3")
        self.assertEqual(custom.max_model_len, 32768)
        self.assertTrue(custom.no_kb)
        self.assertTrue(custom.legacy_loop_compat)

    def test_05_lone_surrogates_4xx_passthrough_chunked_post_and_dense_sse_indices(self) -> None:
        # 1. _encode_sse_event survives lone UTF-16 surrogates cleanly
        encoded_surr = _encode_sse_event({"text": "hi \ud800 end"})
        self.assertTrue(encoded_surr.startswith(b"data: "))
        self.assertIn(b"\\ud800", encoded_surr)

        mode_flag = {"case": "429"}

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Any:
            if mode_flag["case"] == "429":
                return (
                    429,
                    "application/json",
                    b'{"error":{"type":"rate_limit_error","message":"slow down"}}',
                    {"Retry-After": "17"},
                )
            if mode_flag["case"] == "sparse_tc":
                return _json_resp({
                    "id": "sp-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"index": 0, "id": "om_1", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"1+1"}'}},
                                {"index": 1, "id": "cl_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"LA"}'}},
                            ],
                        },
                    }],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                })
            return _json_resp({
                "id": "ch-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Chunked OK \ud800"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, _ = _start_proxy(up.url)
        srv_pt, pt_url, _ = _start_proxy(up.url, mode="passthrough")
        try:
            # 2. Direct chat_completions_request raises structured UpstreamHttpError on 429
            with self.assertRaises(UpstreamHttpError) as ctx:
                chat_completions_request(
                    base_url=up.url,
                    model="qwen4",
                    messages=[{"role": "user", "content": "hi \ud800"}],
                )
            self.assertEqual(ctx.exception.status, 429)
            self.assertEqual(ctx.exception.retry_after, "17")

            # 3. 429 + Retry-After preserved verbatim in BOTH passthrough AND omni_5 paths!
            c_429_pt, h_429_pt, b_429_pt = _http_post_raw(
                f"{pt_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi pt"}]}).encode("utf-8"),
            )
            self.assertEqual(c_429_pt, 429)
            self.assertEqual(h_429_pt.get("retry-after"), "17")
            self.assertEqual(json.loads(b_429_pt.decode("utf-8"))["error"]["type"], "rate_limit_error")

            c_429_omni, h_429_omni, b_429_omni = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi omni"}]}).encode("utf-8"),
            )
            self.assertEqual(c_429_omni, 429)
            self.assertEqual(h_429_omni.get("retry-after"), "17")
            self.assertEqual(json.loads(b_429_omni.decode("utf-8"))["error"]["type"], "rate_limit_error")

            # 4. Conflicting Transfer-Encoding + Content-Length rejected with 400 (RFC 9112 smuggling defense)
            conn_smug = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
            try:
                conn_smug.putrequest("POST", "/v1/chat/completions")
                conn_smug.putheader("Content-Type", "application/json")
                conn_smug.putheader("Transfer-Encoding", "chunked")
                conn_smug.putheader("Content-Length", "2")
                conn_smug.endheaders()
                conn_smug.send(b"0\r\n\r\n")
                r_smug = conn_smug.getresponse()
                r_smug.read()
                self.assertEqual(r_smug.status, 400)
            finally:
                conn_smug.close()

            # 5. Excessive chunk trailers rejected with 400
            conn_trl = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
            try:
                bad_trailers = b"0\r\n" + (b"X-T: 1\r\n" * 70) + b"\r\n"
                conn_trl.request(
                    "POST",
                    "/v1/chat/completions",
                    body=bad_trailers,
                    headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
                )
                r_trl = conn_trl.getresponse()
                r_trl.read()
                self.assertEqual(r_trl.status, 400)
            finally:
                conn_trl.close()

            # 6. HTTP/1.1 Transfer-Encoding: chunked POST + lone surrogate in streaming response!
            mode_flag["case"] = "chunked"
            chunk_payload = json.dumps({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Chunked hello"}],
                "stream": True,
            }).encode("utf-8")
            mid = len(chunk_payload) // 2
            chunked_wire = (
                f"{mid:x}\r\n".encode("ascii") + chunk_payload[:mid] + b"\r\n"
                + f"{len(chunk_payload) - mid:x}\r\n".encode("ascii") + chunk_payload[mid:] + b"\r\n"
                + b"0\r\n\r\n"
            )
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=chunked_wire,
                    headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
                )
                r = conn.getresponse()
                raw_sse = r.read()
                self.assertEqual(r.status, 200)
                events, saw_done = _parse_sse_events(raw_sse)
                self.assertTrue(saw_done)
                full_text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
                self.assertIn("Chunked OK", full_text)
            finally:
                conn.close()

            # Dense 0-based tool_calls[].index when omni_* and caller tools both fire in SSE mode
            mode_flag["case"] = "sparse_tc"
            c_sp, _, raw_sp = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Both"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                    "stream": True,
                }).encode("utf-8"),
            )
            self.assertEqual(c_sp, 200)
            sp_events, sp_done = _parse_sse_events(raw_sp)
            self.assertTrue(sp_done)
            tc_chunks = [e["choices"][0]["delta"]["tool_calls"] for e in sp_events if "tool_calls" in e["choices"][0]["delta"]]
            self.assertEqual(len(tc_chunks), 1)
            self.assertEqual(tc_chunks[0][0]["index"], 0)
            self.assertEqual(tc_chunks[0][0]["function"]["name"], "get_weather")
        finally:
            srv.shutdown()
            srv.server_close()
            srv_pt.shutdown()
            srv_pt.server_close()
            up.close()

    def test_06_strict_http11_framing_input_validation_and_header_sanitization(self) -> None:
        from radiance_coproc_mcp.omni_tool_proxy import _sanitize_header_value

        # 1. Header sanitizer strips CR/LF/control chars and non-latin-1 cleanly
        self.assertEqual(_sanitize_header_value("17\r\nX-Injected: evil"), "17 X-Injected: evil")
        self.assertEqual(_sanitize_header_value("application/json; \u2603"), "application/json;")
        self.assertEqual(_sanitize_header_value("", "application/json"), "application/json")

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            return _json_resp({
                "id": "strict-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, _ = _start_proxy(up.url)
        srv_pt, pt_url, _ = _start_proxy(up.url, mode="passthrough")
        port = srv.server_address[1]
        try:
            # 2. Malformed element types & huge overflowing integer temperature -> 400 (never 502/crash!)
            for bad_body in [
                json.dumps({"model": "qwen4", "messages": ["not-a-dict"]}).encode("utf-8"),
                json.dumps({"model": "qwen4", "messages": [], "tools": [123]}).encode("utf-8"),
                json.dumps({"model": "qwen4", "messages": [], "functions": ["bad"]}).encode("utf-8"),
                json.dumps({"model": 12345, "messages": []}).encode("utf-8"),
                f'{{"model":"qwen4","messages":[],"temperature":{"9" * 400}}}'.encode("utf-8"),
            ]:
                code, _, _ = _http_post_raw(f"{proxy_url}/v1/chat/completions", bad_body)
                self.assertEqual(code, 400)

            # 3. Blank Transfer-Encoding + Content-Length -> 400; non-RFC Content-Length (+2 / 2_0) -> 400
            for raw_hdrs, raw_body, expected_status in [
                ([("Transfer-Encoding", ""), ("Content-Length", "2")], b"{}", 400),
                ([("Content-Length", "")], b"", 400),
                ([("Content-Length", "+2")], b"{}", 400),
                ([("Content-Length", "2_0")], b"{}", 400),
                ([("Transfer-Encoding", "chunked, gzip")], b"0\r\n\r\n", 400),
                ([("Transfer-Encoding", "gzip, chunked")], b"0\r\n\r\n", 501),
                ([("Transfer-Encoding", "chunked")], b"0x2\r\n{}\r\n0\r\n\r\n", 400),
                ([("Transfer-Encoding", "chunked")], b"2\n{}\n0\n\n", 400),
                ([("Transfer-Encoding", "chunked")], b"0\r\nBadTrailerNoColon\r\n\r\n", 400),
            ]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    conn.putrequest("POST", "/v1/chat/completions")
                    conn.putheader("Content-Type", "application/json")
                    for hk, hv in raw_hdrs:
                        conn.putheader(hk, hv)
                    conn.endheaders()
                    if raw_body:
                        conn.send(raw_body)
                    r = conn.getresponse()
                    r.read()
                    self.assertEqual(r.status, expected_status, f"Failed for {raw_hdrs} / {raw_body!r}")
                finally:
                    conn.close()

            # 4. Passthrough normalizes omitted model/messages to v3.0.0 defaults ("default" / [])
            c_pt, _, _ = _http_post_raw(f"{pt_url}/v1/chat/completions", b"{}")
            self.assertEqual(c_pt, 200)
            self.assertEqual(up.received_payloads[-1]["model"], "default")
            self.assertEqual(up.received_payloads[-1]["messages"], [])
        finally:
            srv.shutdown()
            srv.server_close()
            srv_pt.shutdown()
            srv_pt.server_close()
            up.close()

    def test_07_reasoning_effort_and_reasoning_forwarded_single_and_multi_round(self) -> None:
        turn = {"n": 0}
        mode = {"multi": False}

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            turn["n"] += 1
            if mode["multi"] and turn["n"] == 1:
                return _json_resp({
                    "id": "re-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "re_tc_1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "13*17"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                })
            return _json_resp({
                "id": f"re-{turn['n']}",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "221"},
                }],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, _ = _start_proxy(up.url)
        try:
            # 1. Single-turn omni_5_scoped_v3 preserves top-level reasoning_effort & reasoning
            code1, _, body1 = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "museglimmer",
                    "messages": [{"role": "user", "content": "Solve cleanly"}],
                    "reasoning_effort": "high",
                    "reasoning": {"effort": "high", "max_tokens": 4096},
                    "enable_thinking": False,
                }).encode("utf-8"),
            )
            self.assertEqual(code1, 200)
            self.assertEqual(json.loads(body1.decode("utf-8"))["choices"][0]["message"]["content"], "221")
            self.assertEqual(len(up.received_payloads), 1)
            self.assertEqual(up.received_payloads[0]["reasoning_effort"], "high")
            self.assertEqual(up.received_payloads[0]["reasoning"], {"effort": "high", "max_tokens": 4096})
            self.assertIs(up.received_payloads[0]["enable_thinking"], False)

            # 2. Multi-round omni_* tool call preserves reasoning_effort & reasoning on EVERY round
            up.received_payloads.clear()
            turn["n"] = 0
            mode["multi"] = True
            code2, _, body2 = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "nemochonk",
                    "messages": [{"role": "user", "content": "Compute 13*17"}],
                    "reasoning_effort": "high",
                    "reasoning": {"effort": "high"},
                    "stream": True,
                }).encode("utf-8"),
            )
            self.assertEqual(code2, 200)
            events, saw_done = _parse_sse_events(body2)
            self.assertTrue(saw_done)
            self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events), "221")
            self.assertEqual(len(up.received_payloads), 2)
            for idx, sent in enumerate(up.received_payloads):
                self.assertEqual(sent.get("reasoning_effort"), "high", f"round {idx} dropped reasoning_effort")
                self.assertEqual(sent.get("reasoning"), {"effort": "high"}, f"round {idx} dropped reasoning")

            # 3. Explicit null reasoning_effort is omitted cleanly
            up.received_payloads.clear()
            turn["n"] = 0
            mode["multi"] = False
            code3, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Plain"}],
                    "reasoning_effort": None,
                }).encode("utf-8"),
            )
            self.assertEqual(code3, 200)
            self.assertNotIn("reasoning_effort", up.received_payloads[0])
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()


class _RichMockUpstreamServer:
    """Path-aware mock upstream supporting `/server_info`, `/v1/models`, `/tokenize`, and `/v1/chat/completions`."""

    def __init__(
        self,
        *,
        chat_responder: Callable[[Dict[str, Any], Dict[str, str]], Any],
        server_info: Optional[Dict[str, Any]] = None,
        models_resp: Optional[Dict[str, Any]] = None,
        tokenize_map: Optional[Dict[str, List[Any]]] = None,
        tokenize_status: int = 200,
    ) -> None:
        self.chat_payloads: List[Dict[str, Any]] = []
        self.tokenize_requests: List[Dict[str, Any]] = []
        self.get_paths: List[str] = []
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.close_connection = True
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                outer.get_paths.append(self.path)
                base_path = self.path.split("?", 1)[0]
                if base_path == "/server_info" and server_info is not None:
                    val = server_info(self.path, {k.lower(): v for k, v in self.headers.items()}) if callable(server_info) else server_info
                    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], int):
                        self._send(val[0], val[1])
                    else:
                        self._send(200, val)
                    return
                if base_path == "/v1/models" and models_resp is not None:
                    self._send(200, models_resp)
                    return
                self._send(404, {"error": f"not found: {self.path}"})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                if self.path == "/tokenize":
                    outer.tokenize_requests.append(payload)
                    if tokenize_status != 200 or tokenize_map is None:
                        self._send(tokenize_status if tokenize_status != 200 else 404, {"error": "no tokenize"})
                        return
                    if callable(tokenize_map):
                        toks = tokenize_map(payload, hdrs)
                    else:
                        tok_str = str(payload.get("content") or payload.get("prompt") or "")
                        toks = tokenize_map.get(tok_str, [1, 2, 3])
                    self._send(200, {"tokens": toks, "count": len(toks)})
                    return
                outer.chat_payloads.append(payload)
                res = chat_responder(payload, hdrs)
                status, ctype, data = res[:3]
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self._srv = _Srv(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class TestV310ProxyRescueThinkAutoBiasAndNoLua(unittest.TestCase):
    """Tests for the 4 v3.1.0 general proxy bugfixes & per-model tool selection."""

    def test_01_unclosed_tool_call_helpers_and_code_fence_protection(self) -> None:
        # 1. Truncated Qwen4 `<tool_call><function=omni_lua>...` stripped cleanly
        cleaned, stripped = _strip_unclosed_tool_protocol_tail(
            "<tool_call>\n<function=omni_lua>\n<parameter=code>\nlocal adj = {[1]={2,5"
        )
        self.assertTrue(stripped)
        self.assertEqual(cleaned, "")

        # 2. Prefix prose before truncated `<tool_call>` is preserved while protocol tail is removed
        cleaned2, stripped2 = _strip_unclosed_tool_protocol_tail(
            "Let me verify quickly.\n<tool_call>\n<function=omni_lua>\n<parameter=code>\nreturn 1"
        )
        self.assertTrue(stripped2)
        self.assertEqual(cleaned2, "Let me verify quickly.")

        # 3. Bare `<function=omni_`, Mistral `[TOOL_CALLS]`, Gemma 4 `<|tool_call>`, Harmony `to=functions.*`, mid-marker EOF
        for sample in (
            "<function=omni_lua>\n<parameter=code>local x = 1",
            "[TOOL_CALLS][{\"name\":\"omni_math\",\"arguments\":{\"expr\":\"2+2\"",
            "<|tool_call>call:omni_lua{code:1",
            "<|start|>assistant<|channel|>commentary to=functions.omni_lua<|message|>{\"code\":",
            "Done?\n<tool_call",
            "Checking\n<tool_cal",
            "Checking\n[TOOL_CALL",
            "Checking\n<function",
        ):
            c, st = _strip_unclosed_tool_protocol_tail(sample)
            self.assertTrue(st, f"Expected strip for {sample!r}")
            self.assertNotIn("omni_", c)
            self.assertNotIn("<tool_", c)
            self.assertNotIn("[TOOL_CALL", c)
            self.assertNotIn("<function", c)

        # 3b. Malformed nesting & literal closer inside truncated payload must NOT leave `<tool_call>` behind!
        for nested_bad in (
            "<tool_call><function=omni_lua></tool_call>",
            "Let me check.\n<tool_call>\n<function=omni_lua>\n<parameter=code>\ns = '</tool_call>'\nlocal x = ",
        ):
            c_nest, st_nest = _strip_unclosed_tool_protocol_tail(nested_bad)
            self.assertTrue(st_nest)
            self.assertNotIn("<tool_call", c_nest)
            self.assertNotIn("<function=", c_nest)

        # 4. Balanced/closed `<tool_call>...</tool_call>`, closed code fences, inline backticks, and prose are NOT stripped
        for safe_text in (
            "Example:\n```xml\n<tool_call>\n<function=omni_lua>\n```\nDone.",
            "Docs mention <tool_call><function=foo></function></tool_call> syntax.",
            "The `<tool_call>` marker and `[TOOL_CALLS]` token start calls in chat templates.",
            "The token [TOOL_CALLS] is used by Mistral chat templates for function calling.",
        ):
            c_safe, st_safe = _strip_unclosed_tool_protocol_tail(safe_text)
            self.assertFalse(st_safe, f"False positive strip on {safe_text!r}")
            self.assertEqual(c_safe, safe_text)

        # 4b. Disarmed `tool_choice="none"` sanitizer strips closed `<tool_call>...</tool_call>` outside code spans
        c_dis, st_dis = _strip_disarmed_tool_protocol_blocks(
            "Answer is 42.\n<tool_call>\n<function=omni_lua><parameter=code>return 1</parameter></function>\n</tool_call>"
        )
        self.assertTrue(st_dis)
        self.assertEqual(c_dis, "Answer is 42.")
        c_dis_safe, st_dis_safe = _strip_disarmed_tool_protocol_blocks(
            "Keep inline `<tool_call><function=omni_lua></function></tool_call>` intact."
        )
        self.assertFalse(st_dis_safe)
        self.assertIn("`<tool_call>", c_dis_safe)

        # 5. Code fence scanner distinguishes unclosed vs closed fences cleanly
        self.assertTrue(_has_unclosed_code_fence("Here is code:\n```python\ndef solve():\n    return 1"))
        self.assertFalse(_has_unclosed_code_fence("```python\ndef solve():\n    return 1\n```\nDone."))
        self.assertFalse(_has_unclosed_code_fence("Inline ``` backticks in a sentence."))

    def test_02_unclosed_tool_call_truncation_triggers_rescue_nonstream_and_stream(self) -> None:
        """Unclosed `<tool_call><function=omni_lua>...` at cur_max_tokens rescues cleanly with 0 leaked XML."""
        for is_stream in (False, True):
            turn = {"n": 0}

            def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
                turn["n"] += 1
                if turn["n"] == 1:
                    return _json_resp({
                        "id": "trunc-1",
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "length",
                            "message": {
                                "role": "assistant",
                                "content": "<tool_call>\n<function=omni_lua>\n<parameter=code>\nlocal adj = {[1]={2,5",
                                "reasoning_content": "Solving arc191_d...",
                            },
                        }],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 12780, "total_tokens": 13080},
                    })
                return _json_resp({
                    "id": "trunc-2",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "```python\ndef solve():\n    return 42\n```",
                            "reasoning_content": "Writing final Python directly.",
                        },
                    }],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 80, "total_tokens": 580},
                })

            up = _MockUpstreamServer(responder)
            srv, proxy_url, _ = _start_proxy(up.url)
            try:
                code, _, raw = _http_post_raw(
                    f"{proxy_url}/v1/chat/completions",
                    json.dumps({
                        "model": "qwen4",
                        "messages": [{"role": "user", "content": "Solve graph BFS"}],
                        "max_tokens": 16384,
                        "stream": is_stream,
                    }).encode("utf-8"),
                )
                self.assertEqual(code, 200)
                if is_stream:
                    events, saw_done = _parse_sse_events(raw)
                    self.assertTrue(saw_done)
                    final_text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
                    finish_r = events[-1]["choices"][0]["finish_reason"]
                    telem = events[-1]["x_omni_telemetry"]
                else:
                    body = json.loads(raw.decode("utf-8"))
                    final_text = body["choices"][0]["message"]["content"]
                    finish_r = body["choices"][0]["finish_reason"]
                    telem = body["x_omni_telemetry"]

                self.assertEqual(finish_r, "stop")
                self.assertIn("def solve():", final_text)
                self.assertNotIn("<tool_call>", final_text)
                self.assertNotIn("<function=omni_lua>", final_text)
                self.assertEqual(telem["length_rescue_turns"], 1)
                self.assertTrue(telem["protocol_tail_stripped"])

                # Round 1 hit cur_max_tokens=12780; Round 2 used reserved 3604 tokens and stripped leaked XML from transcript!
                self.assertEqual(len(up.received_payloads), 2)
                self.assertEqual(up.received_payloads[0]["max_tokens"], 16384 - 3604)
                self.assertEqual(up.received_payloads[1]["max_tokens"], 3604)
                self.assertEqual(up.received_payloads[1]["tool_choice"], "none")
                r2_msgs_json = json.dumps(up.received_payloads[1]["messages"])
                self.assertNotIn("<tool_call>", r2_msgs_json)
                self.assertNotIn("<function=omni_lua>", r2_msgs_json)
            finally:
                srv.shutdown()
                srv.server_close()
                up.close()

    def test_03_unclosed_code_fence_rescue_vs_complete_answer_and_single_rescue_cap(self) -> None:
        backend = _StubCoprocBackend()

        # Case A: Unclosed code fence at cur_max_tokens -> triggers 1 synthesis rescue keeping partial code in history
        fence_calls: List[Dict[str, Any]] = []

        def fence_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], tool_choice: Any = None, max_tokens: Optional[int] = None, **kwargs: Any) -> Dict[str, Any]:
            fence_calls.append({"messages": [dict(m) for m in messages], "tool_choice": tool_choice, "max_tokens": max_tokens})
            if len(fence_calls) == 1:
                return {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "```python\ndef solve(n):\n    dp = [0] * (n + 1)"},
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 12780, "total_tokens": 12980},
                }
            # Even if synthesis turn ALSO hits length with unclosed fence, NEVER loop a 3rd time!
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "```python\ndef solve(n):\n    return n\n```"},
                }],
                "usage": {"prompt_tokens": 400, "completion_tokens": 3604, "total_tokens": 4004},
            }

        res_fence = run_with_omni_tools(
            messages=[{"role": "user", "content": "Write DP"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=fence_model,
        )
        self.assertEqual(len(fence_calls), 2)
        self.assertEqual(res_fence["length_rescue_turns"], 1)
        self.assertEqual(fence_calls[1]["max_tokens"], 3604)
        # Code-fence rescue keeps KV-hot `tool_choice="auto"` (no unnecessary KV cache bust!)
        self.assertEqual(fence_calls[1]["tool_choice"], "auto")
        self.assertIn("def solve(n):", fence_calls[1]["messages"][-2]["content"])
        self.assertIn("mid-code-block", fence_calls[1]["messages"][-1]["content"])

        # Case B: Double-truncation with unclosed `<tool_call>` STILL strips XML on final turn and caps at 1 rescue!
        dbl_calls = 0

        def double_trunc_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            nonlocal dbl_calls
            dbl_calls += 1
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": f"Draft {dbl_calls}.\n<tool_call><function=omni_lua>cut"},
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 12780 if dbl_calls == 1 else 100},
            }

        res_dbl = run_with_omni_tools(
            messages=[{"role": "user", "content": "Double trunc"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=double_trunc_model,
        )
        self.assertEqual(dbl_calls, 2)
        self.assertEqual(res_dbl["length_rescue_turns"], 1)
        self.assertEqual(res_dbl["content"], "Draft 2.")
        self.assertNotIn("<tool_call>", res_dbl["content"])

        # Case C: Genuine complete answer (closed code block, no unclosed protocol tag) -> NO rescue, NO stripping!
        complete_calls = 0
        complete_text = "```python\ndef solve():\n    return 7\n```\nFinal complete explanation."

        def complete_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            nonlocal complete_calls
            complete_calls += 1
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": complete_text},
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 12780},
            }

        res_complete = run_with_omni_tools(
            messages=[{"role": "user", "content": "Complete answer"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=complete_model,
        )
        self.assertEqual(complete_calls, 1)
        self.assertEqual(res_complete["length_rescue_turns"], 0)
        self.assertFalse(res_complete["protocol_tail_stripped"])
        self.assertEqual(res_complete["content"], complete_text)

    def test_04_drop_prior_think_auto_keeps_k_minus_1_and_gracefully_drops_older_first(self) -> None:
        backend = _StubCoprocBackend()

        # Helper building a 3-round conversation: Round 1 (huge think) -> Round 2 (k-1 small think) -> Round 3 final
        def run_three_round(*, drop_mode: str, max_model_len: int, r1_think: str, r2_think: str, r1_ptok: int, r2_ptok: int) -> Tuple[List[List[Dict[str, Any]]], Dict[str, Any]]:
            seen: List[List[Dict[str, Any]]] = []

            def model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
                seen.append([copy.deepcopy(m) for m in messages])
                step = len(seen)
                if step == 1:
                    return {
                        "choices": [{
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": r1_think,
                                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"1+1"}'}}],
                            },
                        }],
                        "usage": {"prompt_tokens": r1_ptok, "completion_tokens": 200, "total_tokens": r1_ptok + 200},
                    }
                if step == 2:
                    return {
                        "choices": [{
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": r2_think,
                                "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"2+2"}'}}],
                            },
                        }],
                        "usage": {"prompt_tokens": r2_ptok, "completion_tokens": 150, "total_tokens": r2_ptok + 150},
                    }
                return {
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 20, "total_tokens": 1020},
                }

            res = run_with_omni_tools(
                messages=[{"role": "user", "content": "Multi-round reasoning"}],
                model="qwen4",
                profile="core5_scoped_v3",
                backend=backend,  # type: ignore[arg-type]
                max_tokens=2048,
                max_model_len=max_model_len,
                drop_prior_think=drop_mode,
                completion_fn=model,
            )
            return seen, res

        # 1. auto under 85% ctx -> keeps BOTH r1 and r2 (k-1) `<think>` untouched for 100% KV cache!
        seen_under, res_under = run_three_round(
            drop_mode="auto", max_model_len=32768,
            r1_think="R1 derivation " + ("a" * 300),
            r2_think="R2 bugfix x != y",
            r1_ptok=1500, r2_ptok=2000,
        )
        assts_under = [m for m in seen_under[2] if m.get("role") == "assistant"]
        self.assertEqual(len(assts_under), 2)
        self.assertIn("R1 derivation", assts_under[0].get("reasoning_content", ""))
        self.assertIn("R2 bugfix x != y", assts_under[1].get("reasoning_content", ""))
        self.assertFalse(res_under["prior_think_dropped"])

        # 2. auto hitting >= 85% ctx -> Stage 1 drops r1 (0..k-2) FIRST and KEEPS r2 (k-1)!
        # max_model_len=8192 -> 85% = 6963. r2_ptok=6200, cur_max_tokens ~ 1300 -> 6200+1300=7500 >= 6963.
        # Stripping r1 (9000 chars = ~3000 tok) brings est_ptok to ~3200 -> 3200+1300=4500 < 6963!
        seen_stage1, res_stage1 = run_three_round(
            drop_mode="auto", max_model_len=8192,
            r1_think="R1 old huge think " + ("z" * 9000),
            r2_think="R2 critical bugfix x != y",
            r1_ptok=1500, r2_ptok=6200,
        )
        assts_s1 = [m for m in seen_stage1[2] if m.get("role") == "assistant"]
        self.assertNotIn("reasoning_content", assts_s1[0])
        self.assertEqual(assts_s1[1].get("reasoning_content"), "R2 critical bugfix x != y")
        self.assertTrue(res_stage1["prior_think_dropped"])

        # 3. auto STILL >= 85% even after dropping r1 -> Stage 2 drops r2 (k-1) as well!
        seen_stage2, res_stage2 = run_three_round(
            drop_mode="auto", max_model_len=8192,
            r1_think="R1 small think",
            r2_think="R2 huge think " + ("w" * 9000),
            r1_ptok=5000, r2_ptok=5200,
        )
        assts_s2 = [m for m in seen_stage2[2] if m.get("role") == "assistant"]
        self.assertNotIn("reasoning_content", assts_s2[0])
        self.assertNotIn("reasoning_content", assts_s2[1])
        self.assertTrue(res_stage2["prior_think_dropped"])

        # 4. always drops BOTH r1 and r2 even under 85%; never keeps BOTH even over 85%!
        seen_always, res_always = run_three_round(
            drop_mode="always", max_model_len=32768,
            r1_think="R1 think", r2_think="R2 think",
            r1_ptok=1000, r2_ptok=1200,
        )
        assts_always = [m for m in seen_always[2] if m.get("role") == "assistant"]
        self.assertNotIn("reasoning_content", assts_always[0])
        self.assertNotIn("reasoning_content", assts_always[1])
        self.assertTrue(res_always["prior_think_dropped"])

        seen_never, res_never = run_three_round(
            drop_mode="never", max_model_len=8192,
            r1_think="R1 think", r2_think="R2 think",
            r1_ptok=7000, r2_ptok=7500,
        )
        assts_never = [m for m in seen_never[2] if m.get("role") == "assistant"]
        self.assertEqual(assts_never[0].get("reasoning_content"), "R1 think")
        self.assertEqual(assts_never[1].get("reasoning_content"), "R2 think")
        self.assertFalse(res_never["prior_think_dropped"])

    def test_05_terminal_tool_logit_bias_discovery_fallback_and_no_empty_max_tool_rounds(self) -> None:
        # Case A: Upstream advertises /tokenize & supports logit_bias -> -100 bias sent on synthesis turn!
        turn_a = {"n": 0}

        def chat_a(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            turn_a["n"] += 1
            if turn_a["n"] == 1:
                return _json_resp({
                    "id": "lb-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"5*5"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
                })
            return _json_resp({
                "id": "lb-2",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "25"}}],
                "usage": {"prompt_tokens": 150, "completion_tokens": 10, "total_tokens": 160},
            })

        up_a = _RichMockUpstreamServer(
            chat_responder=chat_a,
            server_info={
                "server": {"max_model_len": 32768},
                "capabilities": {"tools": True},
                "endpoints": ["GET /server_info", "POST /tokenize", "POST /v1/chat/completions"],
            },
            tokenize_map={
                "<tool_call>": [{"id": 151657, "piece": "<tool_call>"}],
                "<|tool_call>": [{"id": 10, "piece": "<"}, {"id": 11, "piece": "|tool_call>"}],  # multi-token -> ignored!
                "[TOOL_CALLS]": [{"id": 999, "piece": "<unk>"}],  # piece mismatch -> ignored!
                "<|call|>": [{"id": 151658, "piece": "<|call|>"}],  # EOG closer -> must NEVER be queried or biased!
            },
        )
        srv_a, proxy_url_a, _ = _start_proxy(up_a.url, max_tool_rounds=1)
        try:
            code, _, body = _http_post_raw(
                f"{proxy_url_a}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "5*5"}], "max_tokens": 4096}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body.decode("utf-8"))["choices"][0]["message"]["content"], "25")
            self.assertEqual(len(up_a.chat_payloads), 2)
            # Round 1 has NO logit_bias; Round 2 applies ONLY exact single-token opener IDs (NEVER Harmony `<|call|>`!)
            self.assertNotIn("logit_bias", up_a.chat_payloads[0])
            self.assertEqual(up_a.chat_payloads[1].get("logit_bias"), {"151657": -100.0})
            self.assertEqual(up_a.chat_payloads[1].get("tool_choice"), "auto")
            self.assertFalse(any(r.get("content") == "<|call|>" for r in up_a.tokenize_requests))
        finally:
            srv_a.shutdown()
            srv_a.server_close()
            up_a.close()

        # Case B: Radiance-like upstream rejects non-empty `logit_bias` with 400 AND model attempts a rogue
        # tool call on first synthesis turn -> gracefully disables logit_bias, retries cleanly, and sets
        # `tool_choice="none"` on post-rejection turn so it NEVER aborts empty on `max_tool_rounds`!
        turn_b = {"n": 0}

        def chat_b(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            if payload.get("logit_bias"):
                return _json_resp(
                    {"error": {"message": "logit_bias: the device sampler has no per-token bias stage; it is accepted only at an empty object"}},
                    status=400,
                )
            turn_b["n"] += 1
            if turn_b["n"] == 1:
                return _json_resp({
                    "id": "rb-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "b1", "type": "function", "function": {"name": "omni_lua", "arguments": '{"code":"return 1"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
                })
            if turn_b["n"] == 2:
                # First synthesis turn (without logit_bias): model stubbornly tries another omni_lua call!
                return _json_resp({
                    "id": "rb-2",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "b2", "type": "function", "function": {"name": "omni_lua", "arguments": '{"code":"return 2"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 40, "total_tokens": 190},
                })
            # Third turn: tool_choice="none" disarms tool calling -> model emits clean final answer!
            self.assertEqual(payload.get("tool_choice"), "none")
            return _json_resp({
                "id": "rb-3",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Clean final answer"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
            })

        up_b = _RichMockUpstreamServer(
            chat_responder=chat_b,
            server_info={
                "server": {"max_model_len": 32768},
                "capabilities": {"tools": True},
                "endpoints": ["GET /server_info", "POST /tokenize", "POST /v1/chat/completions"],
            },
            tokenize_map={"<tool_call>": [{"id": 151657, "piece": "<tool_call>"}]},
        )
        srv_b, proxy_url_b, _ = _start_proxy(up_b.url, max_tool_rounds=1)
        try:
            code, _, body = _http_post_raw(
                f"{proxy_url_b}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Solve"}], "max_tokens": 4096}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            resp = json.loads(body.decode("utf-8"))
            self.assertEqual(resp["choices"][0]["finish_reason"], "stop")
            self.assertEqual(resp["choices"][0]["message"]["content"], "Clean final answer")
            # Second request after cached logit_bias refusal must NOT send logit_bias again!
            turn_b["n"] = 0
            up_b.chat_payloads.clear()
            code2, _, body2 = _http_post_raw(
                f"{proxy_url_b}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Solve 2"}], "max_tokens": 4096}).encode("utf-8"),
            )
            self.assertEqual(code2, 200)
            self.assertFalse(any("logit_bias" in p for p in up_b.chat_payloads))
        finally:
            srv_b.shutdown()
            srv_b.server_close()
            up_b.close()

    def test_06_mode_omni_4_nolua_and_disable_tools_coexist_with_caller_tools(self) -> None:
        # 1. CLI parsing & validation
        ap = build_arg_parser()
        args_nolua = ap.parse_args(["--mode", "omni_4_nolua"])
        self.assertEqual(args_nolua.mode, "omni_4_nolua")
        args_dis = ap.parse_args(["--mode", "omni_5_scoped_v3", "--disable-tools", "omni_lua,sym"])
        self.assertEqual(_parse_disable_tools(args_dis.disable_tools), ["omni_lua", "sym"])
        with self.assertRaises(ValueError):
            _parse_disable_tools("omni_nonexistent_tool")

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            return _json_resp({
                "id": "nl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 5, "total_tokens": 45},
            })

        caller_tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]

        # 2. `--mode omni_4_nolua` exposes exactly the 4 non-Lua omni tools WITH and WITHOUT caller tools!
        up1 = _MockUpstreamServer(responder)
        srv1, url1, _ = _start_proxy(up1.url, mode="omni_4_nolua")
        try:
            c1, _, _ = _http_post_raw(
                f"{url1}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "No caller tools"}]}).encode("utf-8"),
            )
            self.assertEqual(c1, 200)
            names_no_client = [t["function"]["name"] for t in up1.received_payloads[0]["tools"]]
            self.assertEqual(names_no_client, ["omni_kb_search", "omni_kb_get", "omni_math", "omni_sym"])
            self.assertEqual(up1.received_payloads[0]["messages"][0]["content"], EXPECTED_V310_SYSTEM_CONTRACT)

            c2, _, _ = _http_post_raw(
                f"{url1}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "With caller tools"}], "tools": caller_tools}).encode("utf-8"),
            )
            self.assertEqual(c2, 200)
            names_with_client = [t["function"]["name"] for t in up1.received_payloads[1]["tools"]]
            self.assertEqual(names_with_client, ["read_file", "omni_kb_search", "omni_kb_get", "omni_math", "omni_sym"])
        finally:
            srv1.shutdown()
            srv1.server_close()
            up1.close()

        # 3. `--mode omni_5_scoped_v3 --disable-tools omni_lua` matches omni_4_nolua and coexists with caller tools!
        up2 = _MockUpstreamServer(responder)
        srv2, url2, _ = _start_proxy(up2.url, mode="omni_5_scoped_v3", disable_tools=["omni_lua"])
        try:
            c3, _, _ = _http_post_raw(
                f"{url2}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Disable lua"}], "tools": caller_tools}).encode("utf-8"),
            )
            self.assertEqual(c3, 200)
            names_dis = [t["function"]["name"] for t in up2.received_payloads[0]["tools"]]
            self.assertEqual(names_dis, ["read_file", "omni_kb_search", "omni_kb_get", "omni_math", "omni_sym"])
        finally:
            srv2.shutdown()
            srv2.server_close()
            up2.close()

    def test_07_r1_hardening_parallel_trunc_monotonic_auto_harness_disarm_hallucinated_tool_and_per_model_cache(self) -> None:
        backend = _StubCoprocBackend()

        # 1. Parallel tool call + truncated 2nd `<tool_call>` in content at finish_reason="length" strips leaked XML
        #    even when `tool_calls` is non-empty (both client_tools and omni_* turns)!
        def parallel_client_trunc(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": "Checking file.\n<tool_call>\n<function=omni_lua>\n<parameter=code>local x=",
                        "tool_calls": [{"id": "cl_p1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}],
                    },
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 500},
            }

        res_par = run_with_omni_tools(
            messages=[{"role": "user", "content": "Check a.py"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            client_tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
            max_tokens=4096,
            completion_fn=parallel_client_trunc,
        )
        self.assertEqual(res_par["finish_reason"], "client_tool_calls")
        self.assertEqual(res_par["content"], "Checking file.")
        self.assertTrue(res_par["protocol_tail_stripped"])
        self.assertNotIn("<tool_call>", res_par["content"])

        # 2. Hallucinated disabled `omni_lua` call under `omni_4_nolua` stays internal (NEVER leaks as client_tool_calls!)
        halluc_turns: List[List[Dict[str, Any]]] = []

        def halluc_nolua_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            halluc_turns.append([copy.deepcopy(m) for m in messages])
            if len(halluc_turns) == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "bad_lua", "type": "function", "function": {"name": "omni_lua", "arguments": '{"code":"return 1"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Recovered without Lua"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            }

        res_hal = run_with_omni_tools(
            messages=[{"role": "user", "content": "Solve"}],
            model="qwen4",
            profile="core5_scoped_v3",
            domain_overrides=["omni_lua"],
            backend=backend,  # type: ignore[arg-type]
            completion_fn=halluc_nolua_model,
        )
        self.assertEqual(res_hal["finish_reason"], "stop")
        self.assertEqual(res_hal["pending_client_tool_calls"], [])
        self.assertEqual(res_hal["content"], "Recovered without Lua")
        self.assertEqual(res_hal["error_count"], 1)
        self.assertIn("disabled or unavailable", halluc_turns[1][-1]["content"])

        # 3. 4-round `--drop-prior-think auto` monotonicity (Round 0 dropped on Round 3 MUST stay dropped on Round 4
        #    even when `cur_max_tokens` shrinks below 85%!) + Radiance `"reasoning"` alias & Gemma 4 `<|thought|>` stripping
        seen_4r: List[List[Dict[str, Any]]] = []

        def four_round_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_4r.append([copy.deepcopy(m) for m in messages])
            step = len(seen_4r)
            if step == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "<|thought|>Gemma inline thought<thought|>",
                            "reasoning": "R1 huge alias reasoning " + ("a" * 9000),
                            "tool_calls": [{"id": "m1", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"1+1"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 300},
                }
            if step == 2:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "R2 kept k-1 thought",
                            "tool_calls": [{"id": "m2", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"2+2"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 6200, "completion_tokens": 300},
                }
            if step == 3:
                # Round 3 stripped R1 (`prompt_tokens` dropped to 3200) and calls one more tool
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "R3 newest k-1 thought",
                            "tool_calls": [{"id": "m3", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"3+3"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 3200, "completion_tokens": 200},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Monotonic OK"}}],
                "usage": {"prompt_tokens": 3500, "completion_tokens": 20},
            }

        res_4r = run_with_omni_tools(
            messages=[{"role": "user", "content": "4-round monotonic test"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=2048,
            max_model_len=8192,
            drop_prior_think="auto",
            completion_fn=four_round_model,
        )
        self.assertEqual(res_4r["content"], "Monotonic OK")
        # Round 3 stripped R1 (index 0) and kept R2 (index 1)
        asst_r3 = [m for m in seen_4r[2] if m.get("role") == "assistant"]
        self.assertNotIn("reasoning_content", asst_r3[0])
        self.assertNotIn("reasoning", asst_r3[0])
        self.assertNotIn("<|thought|>", asst_r3[0].get("content") or "")
        self.assertEqual(asst_r3[1].get("reasoning_content"), "R2 kept k-1 thought")
        # Round 4 (under 85% now!) MUST keep R1 stripped monotonically (NEVER re-inserting R1's `<think>`!)
        asst_r4 = [m for m in seen_4r[3] if m.get("role") == "assistant"]
        self.assertNotIn("reasoning_content", asst_r4[0])
        self.assertEqual(asst_r4[1].get("reasoning_content"), "R2 kept k-1 thought")
        self.assertEqual(asst_r4[2].get("reasoning_content"), "R3 newest k-1 thought")

        # 4. Accepted-but-ineffective `logit_bias` + explicit `tool_choice="auto"` + malformed caller `logit_bias`
        #    AND caller-tools-present hard-disarm (`client_only_tools`)!
        seen_ineff: List[Dict[str, Any]] = []

        def ineff_bias_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], tool_choice: Any = None, extra_body: Any = None, **kwargs: Any) -> Dict[str, Any]:
            seen_ineff.append({"tool_choice": tool_choice, "tools": [t["function"]["name"] for t in tools], "extra_body": extra_body})
            step = len(seen_ineff)
            if step in (1, 2):
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": f"ib_{step}", "type": "function", "function": {"name": "omni_math", "arguments": f'{{"expr":"{step}+1"}}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
            # On step 3 (`tool_choice="none"`), even if model leaks a closed `<tool_call>` on stop, it's stripped!
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Final 42\n<tool_call><function=omni_lua>x</function></tool_call>"}}],
                "usage": {"prompt_tokens": 150, "completion_tokens": 20},
            }

        res_ineff = run_with_omni_tools(
            messages=[{"role": "user", "content": "Ineffective bias test"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tool_rounds=1,
            tool_choice="auto",
            terminal_tool_logit_bias={"151657": -100.0},
            completion_fn=ineff_bias_model,
        )
        self.assertEqual(res_ineff["finish_reason"], "stop")
        self.assertEqual(res_ineff["content"], "Final 42")
        self.assertNotIn("<tool_call>", res_ineff["content"])
        self.assertEqual(seen_ineff[1]["tool_choice"], "auto")
        self.assertEqual(seen_ineff[1]["extra_body"]["logit_bias"], {"151657": -100.0})
        # Step 3 escalated to `tool_choice="none"` even though `tool_choice="auto"` was explicitly passed AND bias was present!
        self.assertEqual(seen_ineff[2]["tool_choice"], "none")

        # 4b. Harness request WITH caller tools: after `omni_*` hits max_tool_rounds + synthetic_rejects,
        #     post-rejection emergency turn exposes `client_only_tools` (closing exhausted omni_*, keeping caller tools callable!)
        seen_harness: List[List[str]] = []

        def harness_synth_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_harness.append([t["function"]["name"] for t in tools])
            step = len(seen_harness)
            if step in (1, 2):
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": f"hs_{step}", "type": "function", "function": {"name": "omni_math", "arguments": f'{{"expr":"{step}*2"}}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Harness final answer"}}],
                "usage": {"prompt_tokens": 140, "completion_tokens": 15},
            }

        res_h = run_with_omni_tools(
            messages=[{"role": "user", "content": "Harness max_tool_rounds test"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            client_tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
            tool_choice="auto",
            max_tool_rounds=1,
            extra_body={"logit_bias": "malformed_string"},  # Must not crash dict() merge!
            completion_fn=harness_synth_model,
        )
        self.assertEqual(res_h["finish_reason"], "stop")
        self.assertEqual(res_h["content"], "Harness final answer")
        self.assertIn("omni_math", seen_harness[0])
        self.assertIn("read_file", seen_harness[0])
        # Step 3 closed exhausted omni_* tools while keeping caller's `read_file` active!
        self.assertEqual(seen_harness[2], ["read_file"])

        # 5. Per-model metadata caching + recovery after initial 401 probe failure + JSONL telemetry parity!
        def per_model_server_info(path: str, hdrs: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
            if hdrs.get("authorization") != "Bearer secret":
                return 401, {"error": "unauthorized"}
            if "model=gemma4" in path:
                return 200, {
                    "server": {"model": "gemma4", "max_model_len": 16384},
                    "capabilities": {"tools": True},
                    "endpoints": ["GET /server_info", "POST /tokenize"],
                }
            return 200, {
                "server": {"model": "qwen4", "max_model_len": 32768},
                "capabilities": {"tools": True},
                "endpoints": ["GET /server_info", "POST /tokenize"],
            }

        def per_model_tokenize(payload: Dict[str, Any], hdrs: Dict[str, str]) -> List[Any]:
            tok = payload.get("content")
            if payload.get("model") == "gemma4" and tok == "<|tool_call>":
                return [{"id": 200001, "piece": "<|tool_call>"}]
            if payload.get("model") == "qwen4" and tok == "<tool_call>":
                return [{"id": 151657, "piece": "<tool_call>"}]
            return [{"id": 1, "piece": "x"}, {"id": 2, "piece": "y"}]

        pm_turn = {"n": 0}

        def pm_chat(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            if hdrs.get("authorization") != "Bearer secret":
                return _json_resp({"error": "unauthorized"}, status=401)
            pm_turn["n"] += 1
            if pm_turn["n"] % 2 == 1:
                return _json_resp({
                    "id": f"pm-{pm_turn['n']}",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": f"pt_{pm_turn['n']}", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"2+3"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                })
            return _json_resp({
                "id": f"pm-{pm_turn['n']}",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "5"}}],
                "usage": {"prompt_tokens": 140, "completion_tokens": 10},
            })

        with tempfile.TemporaryDirectory() as td:
            telem_path = Path(td) / "v310_telem.jsonl"
            up_pm = _RichMockUpstreamServer(
                chat_responder=pm_chat,
                server_info=per_model_server_info,
                tokenize_map=per_model_tokenize,
            )
            srv_pm, url_pm, _ = _start_proxy(up_pm.url, max_tool_rounds=1, telemetry_path=telem_path)
            try:
                # Unauthenticated first request fails with 401 -> MUST NOT poison authenticated discovery!
                c_401, _, _ = _http_post_raw(
                    f"{url_pm}/v1/chat/completions",
                    json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "unauth"}]}).encode("utf-8"),
                )
                self.assertEqual(c_401, 401)

                # Authenticated qwen4 request immediately retries discovery and gets qwen4's token ID 151657!
                c_q, _, _ = _http_post_raw(
                    f"{url_pm}/v1/chat/completions",
                    json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "2+3"}], "max_tokens": 4096}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer secret"},
                )
                self.assertEqual(c_q, 200)
                self.assertEqual(up_pm.chat_payloads[-1].get("logit_bias"), {"151657": -100.0})

                # Authenticated gemma4 request gets gemma4's OWN token ID 200001 (no cross-model cache poisoning!)
                c_g, _, _ = _http_post_raw(
                    f"{url_pm}/v1/chat/completions",
                    json.dumps({"model": "gemma4", "messages": [{"role": "user", "content": "2+3"}], "max_tokens": 4096}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer secret"},
                )
                self.assertEqual(c_g, 200)
                self.assertEqual(up_pm.chat_payloads[-1].get("logit_bias"), {"200001": -100.0})

                # JSONL telemetry log contains all new v3.1.0 fields
                lines = [json.loads(ln) for ln in telem_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 2)
                for rec in lines:
                    for key in (
                        "eos_think_recoveries",
                        "length_rescue_turns",
                        "protocol_tail_stripped",
                        "prior_think_dropped",
                        "prior_think_chars_stripped",
                    ):
                        self.assertIn(key, rec)
            finally:
                srv_pm.shutdown()
                srv_pm.server_close()
                up_pm.close()

    def test_08_r2_hardening_depth_nesting_fresh_radiance_split_auth_and_required_disarm(self) -> None:
        backend = _StubCoprocBackend()

        # 1. Depth-balanced nesting & Harmony variants (including partial `to=func` commentary truncation)
        for tricky in (
            "<tool_call><tool_call></tool_call>",
            "<tool_call><function=omni_lua>local s = '<tool_call><function=a></function></tool_call>'\nlocal x = 1",
            "Prefix\nto=functions.omni_lua<|channel|>commentary<|message|>{\"code\":",
            "Prefix\n<|start|>assistant<|chan",
            "Prefix\n<|start|>assistant<|channel|>commentary to=func",
        ):
            cleaned, st = _strip_unclosed_tool_protocol_tail(tricky)
            self.assertTrue(st, f"Expected strip for {tricky!r}")
            self.assertNotIn("<tool_call>", cleaned)
            self.assertNotIn("omni_lua", cleaned)
            self.assertNotIn("<|chan", cleaned)
            self.assertNotIn("to=func", cleaned)

        # 2. Fresh Radiance (/tokenize advertised, chat rejects logit_bias with 400) + Round 1 protocol truncation:
        #    Round 2 rescue MUST already disarm to `tool_choice="none"` on Request #1!
        rad_turns = {"n": 0}

        def fresh_radiance_chat(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            if payload.get("logit_bias"):
                return _json_resp(
                    {"error": {"message": "logit_bias: the device sampler has no per-token bias stage"}},
                    status=400,
                )
            rad_turns["n"] += 1
            if rad_turns["n"] == 1:
                return _json_resp({
                    "id": "fr-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": "<tool_call>\n<function=omni_lua>\n<parameter=code>local x =",
                        },
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 12780},
                })
            self.assertEqual(payload.get("tool_choice"), "none")
            return _json_resp({
                "id": "fr-2",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Clean answer"}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 20},
            })

        up_fr = _RichMockUpstreamServer(
            chat_responder=fresh_radiance_chat,
            server_info={
                "server": {"max_model_len": 32768},
                "capabilities": {"tools": True},
                "endpoints": ["GET /server_info", "POST /tokenize"],
            },
            tokenize_map={"<tool_call>": [{"id": 151657, "piece": "<tool_call>"}]},
        )
        srv_fr, url_fr, _ = _start_proxy(up_fr.url)
        try:
            code, _, body = _http_post_raw(
                f"{url_fr}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Solve"}], "max_tokens": 16384}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body.decode("utf-8"))["choices"][0]["message"]["content"], "Clean answer")
            self.assertEqual(up_fr.chat_payloads[-1].get("tool_choice"), "none")
            self.assertNotIn("logit_bias", up_fr.chat_payloads[-1])
        finally:
            srv_fr.shutdown()
            srv_fr.server_close()
            up_fr.close()

        # 3. Split-auth upstream: public GET /server_info (200) + authenticated POST /tokenize (401 then 200)
        split_turn = {"n": 0}

        def split_tokenize(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Any:
            if hdrs.get("authorization") != "Bearer tok-secret":
                return None
            if payload.get("content") == "<tool_call>":
                return [{"id": 151657, "piece": "<tool_call>"}]
            return [{"id": 1, "piece": "a"}, {"id": 2, "piece": "b"}]

        def split_chat(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            split_turn["n"] += 1
            if split_turn["n"] % 2 == 1:
                return _json_resp({
                    "id": f"sp-{split_turn['n']}",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": f"st_{split_turn['n']}", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"4+4"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 15},
                })
            return _json_resp({
                "id": f"sp-{split_turn['n']}",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "8"}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 5},
            })

        # Custom handler returning 401 on unauthenticated POST /tokenize while GET /server_info is public 200
        split_chat_payloads: List[Dict[str, Any]] = []

        class _SplitAuthHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.close_connection = True
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                self._send(200, {
                    "server": {"max_model_len": 32768},
                    "capabilities": {"tools": True},
                    "endpoints": ["GET /server_info", "POST /tokenize"],
                })

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or "0")
                payload = json.loads((self.rfile.read(clen) if clen > 0 else b"{}").decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                if self.path == "/tokenize":
                    if hdrs.get("authorization") != "Bearer tok-secret":
                        self._send(401, {"error": "auth required for tokenize"})
                        return
                    toks = split_tokenize(payload, hdrs)
                    self._send(200, {"tokens": toks})
                    return
                split_chat_payloads.append(payload)
                status, _, data = split_chat(payload, hdrs)
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        class _SplitSrv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        up_split = _SplitSrv(("127.0.0.1", 0), _SplitAuthHandler)
        threading.Thread(target=up_split.serve_forever, daemon=True).start()
        srv_sp, url_sp, _ = _start_proxy(f"http://127.0.0.1:{up_split.server_address[1]}", max_tool_rounds=1)
        try:
            # First request has no auth -> /server_info 200, /tokenize 401 -> must NOT poison probed_bias!
            c1, _, _ = _http_post_raw(
                f"{url_sp}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "4+4"}], "max_tokens": 4096}).encode("utf-8"),
            )
            self.assertEqual(c1, 200)
            self.assertNotIn("logit_bias", split_chat_payloads[-1])

            # Second request brings auth -> immediately retries /tokenize and discovers 151657!
            c2, _, _ = _http_post_raw(
                f"{url_sp}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "4+4"}], "max_tokens": 4096}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer tok-secret"},
            )
            self.assertEqual(c2, 200)
            self.assertEqual(split_chat_payloads[-1].get("logit_bias"), {"151657": -100.0})
        finally:
            srv_sp.shutdown()
            srv_sp.server_close()
            up_split.shutdown()
            up_split.server_close()

        # 4. Emergency disarm overrides `tool_choice="required"`, `max_tokens=None` rescues protocol truncation,
        #    harness disarm strips closed `omni_*` XML on stop, and non-string `reasoning_content` survives EOS check!
        req_tcs: List[Any] = []

        def required_model(messages: List[Dict[str, Any]], tool_choice: Any = None, **kwargs: Any) -> Dict[str, Any]:
            req_tcs.append(tool_choice)
            if len(req_tcs) == 1:
                return {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "<tool_call><function=omni_lua>cut", "reasoning_content": [{"text": "step"}]},
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 100},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Rescued without max_tokens"}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 10},
            }

        res_req = run_with_omni_tools(
            messages=[{"role": "user", "content": "Required override"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            tool_choice="required",
            max_tokens=None,
            completion_fn=required_model,
        )
        self.assertEqual(res_req["content"], "Rescued without max_tokens")
        self.assertEqual(req_tcs, ["required", "none"])

        # Harness disarm strips closed omni_* XML on stop
        h_step = {"n": 0}

        def harness_closed_xml(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            h_step["n"] += 1
            if h_step["n"] in (1, 2):
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": f"hc_{h_step['n']}", "type": "function", "function": {"name": "omni_math", "arguments": f'{{"expr":"{h_step["n"]}+1"}}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 15},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Clean text.\n<tool_call><function=omni_lua>leak</function></tool_call>"},
                }],
                "usage": {"prompt_tokens": 90, "completion_tokens": 15},
            }

        res_hc = run_with_omni_tools(
            messages=[{"role": "user", "content": "Harness closed XML"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            client_tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
            max_tool_rounds=1,
            completion_fn=harness_closed_xml,
        )
        self.assertEqual(res_hc["content"], "Clean text.")
        self.assertNotIn("<tool_call>", res_hc["content"])

        # 4b. Mixed `[caller_tool_call, omni_lua_call]` AFTER `synthesis_force_no_tools`:
        #     caller tool is returned untouched, while `omni_lua` is NEVER executed!
        mixed_backend = _StubCoprocBackend()
        mix_step = {"n": 0}

        def mixed_post_force_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            mix_step["n"] += 1
            if mix_step["n"] == 1:
                return {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "<tool_call><function=omni_lua>cut"},
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12780},
                }
            # Post-force turn returns BOTH caller `read_file` AND disallowed `omni_lua`
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "cl_mix_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"x.py"}'}},
                            {"id": "om_mix_1", "type": "function", "function": {"name": "omni_lua", "arguments": '{"code":"return 99"}'}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 90, "completion_tokens": 30},
            }

        res_mix = run_with_omni_tools(
            messages=[{"role": "user", "content": "Mixed post-force"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=mixed_backend,  # type: ignore[arg-type]
            client_tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
            max_tokens=16384,
            completion_fn=mixed_post_force_model,
        )
        self.assertEqual(res_mix["finish_reason"], "client_tool_calls")
        self.assertEqual([tc["function"]["name"] for tc in res_mix["pending_client_tool_calls"]], ["read_file"])
        self.assertEqual(mixed_backend.calls, [])
        self.assertTrue(any(m.get("role") == "tool" and "TOOL_EXECUTION_CLOSED" in str(m.get("content")) for m in res_mix["transcript"]))

        # 5. `--drop-prior-think always` preserves immediately-preceding reasoning on non-tool
        #    rescue & EOS-recovery turns (never erasing derivation before "Provide your final answer")
        always_seen: List[List[Dict[str, Any]]] = []

        def always_rescue_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            always_seen.append([copy.deepcopy(m) for m in messages])
            if len(always_seen) == 1:
                return {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": "<tool_call><function=omni_lua>cut",
                            "reasoning_content": "DERIVATION: 6 * 7 = 42",
                        },
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12780},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "42"}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 10},
            }

        res_ar = run_with_omni_tools(
            messages=[{"role": "user", "content": "6*7"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            drop_prior_think="always",
            completion_fn=always_rescue_model,
        )
        self.assertEqual(res_ar["content"], "42")
        asst_r2 = [m for m in always_seen[1] if m.get("role") == "assistant"][0]
        self.assertEqual(asst_r2.get("reasoning_content"), "DERIVATION: 6 * 7 = 42")

        # 6. Round-cap synthesis turn that hits `finish_reason="length"` with remaining budget STILL gets 1-shot rescue!
        rc_step = {"n": 0}

        def synth_length_model(messages: List[Dict[str, Any]], tool_choice: Any = None, **kwargs: Any) -> Dict[str, Any]:
            rc_step["n"] += 1
            if rc_step["n"] == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "sl_1", "type": "function", "function": {"name": "omni_math", "arguments": '{"expr":"9*9"}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                }
            if rc_step["n"] == 2:
                # Already in synthesis_mode (at max_tool_rounds=1), hits length mid-<tool_call> with plenty of budget left!
                return {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "<tool_call><function=omni_lua>cut"},
                    }],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 200},
                }
            self.assertEqual(tool_choice, "none")
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "81"}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 10},
            }

        res_sl = run_with_omni_tools(
            messages=[{"role": "user", "content": "9*9"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tool_rounds=1,
            max_tokens=4096,
            completion_fn=synth_length_model,
        )
        self.assertEqual(res_sl["content"], "81")
        self.assertEqual(res_sl["length_rescue_turns"], 1)

        # 7. Linear-time O(N) guard across ALL closer-first, repeated-opener, malformed-closer,
        #    peel-loop, distinct-backtick-run, and unclosed-think adversarial inputs!
        import time as _t
        from radiance_coproc_mcp.openai_tool_loop import _strip_inline_think
        redos_inputs = [
            "<|channel|>commentary" + (" " * 5000) + "<x",
            "<|channel|>to=functions.omni_" + ("a" * 5000) + "<x",
            "<function=omni_" + ("a" * 5000) + ">body",
            "to=functions.a " * 2000,
            "<tool_call " * 5000,
            "</tool_call>" + "<tool_call>" * 5000,
            "</tool_call>" + "<tool_call><function=omni_" * 5000,
            "</function>" + "<function=omni_a>" * 5000,
            "</function" + "<function=omni_" * 5000,
            "<tool_call|>" + "<|tool_call>call:omni_" * 5000,
            "<|call|>" + "<|channel|>to=functions.omni_a" * 5000,
            "`" + "<tool_call>" * 3000 + "<function=a></tool_call>" * 3000,
            "".join(("`" * k) + "x" for k in range(1, 500)),
        ]
        t_redos0 = _t.perf_counter()
        for sample in redos_inputs:
            _strip_unclosed_tool_protocol_tail(sample)
            _strip_disarmed_tool_protocol_blocks(sample, omni_only=False)
            _strip_disarmed_tool_protocol_blocks(sample, omni_only=True)
        self.assertEqual(_strip_inline_think("<|channel>thought" * 5000), "")
        self.assertLess(_t.perf_counter() - t_redos0, 0.25)

        # 7b. Protected backticked `<tool_call>` / closed fence containing `<tool_call` must NOT hide
        #     a real subsequent tag AND must NEVER be corrupted by peel or closed-block matching!
        c_bt, st_bt = _strip_disarmed_tool_protocol_blocks(
            'Use `<tool_call>` syntax.\n<tool_call>{"name":"omni_lua","arguments":{"code":"return 1"}}</tool_call>',
            omni_only=False,
        )
        self.assertTrue(st_bt)
        self.assertEqual(c_bt, "Use `<tool_call>` syntax.")

        c_fence, st_fence = _strip_disarmed_tool_protocol_blocks(
            "Wait <tool_call><function=omni_lua>cut\n\nExample:\n```xml\n</tool_call>\n```\nFinal answer.",
            omni_only=False,
        )
        self.assertTrue(st_fence)
        self.assertEqual(c_fence, "Wait")

        c_fprot, st_fprot = _strip_unclosed_tool_protocol_tail(
            'Here is code:\n```python\ntag = "<tool_call"\n```\n<tool_call><function=omni_lua>cut'
        )
        self.assertTrue(st_fprot)
        self.assertEqual(c_fprot, 'Here is code:\n```python\ntag = "<tool_call"\n```')

        c_fsp, st_fsp = _strip_unclosed_tool_protocol_tail(
            '```python\ntag = "<tool_call"\n```   \n<tool_call>cut'
        )
        self.assertTrue(st_fsp)
        self.assertEqual(c_fsp, '```python\ntag = "<tool_call"\n```')

        c_fdis, st_fdis = _strip_disarmed_tool_protocol_blocks(
            'Here is code:\n```python\ntag = "<tool_call"\n```\n<tool_call><function=omni_lua>x</function></tool_call>',
            omni_only=False,
        )
        self.assertTrue(st_fdis)
        self.assertEqual(c_fdis, 'Here is code:\n```python\ntag = "<tool_call"\n```')

        c_shad, st_shad = _strip_unclosed_tool_protocol_tail(
            "See `to=functions.foo` and to=functions.omni_lua"
        )
        self.assertTrue(st_shad)
        self.assertEqual(c_shad, "See `to=functions.foo` and")

        c_cut_fn, st_cut_fn = _strip_unclosed_tool_protocol_tail(
            "<function=foo>abc<tool_call>def</function>"
        )
        self.assertTrue(st_cut_fn)
        self.assertEqual(c_cut_fn, "")

        # 8. Split-auth max_model_len recovery in BOTH directions:
        #    (a) public /server_info (200 without max_model_len) + /v1/models (401 -> 200)
        #    (b) protected /server_info (401 -> 200 with max_model_len) + public /v1/models (200 without max_model_len)
        from radiance_coproc_mcp.omni_tool_proxy import _probe_upstream_metadata

        split_mode = {"kind": "models_auth"}

        class _ModelsAuthHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.close_connection = True
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if split_mode["kind"] == "models_auth":
                    if self.path.startswith("/server_info"):
                        self._send(200, {"capabilities": {"tools": True}})
                        return
                    if self.path == "/v1/models":
                        if self.headers.get("Authorization") != "Bearer models-key":
                            self._send(401, {"error": "models auth required"})
                            return
                        self._send(200, {"data": [{"id": "qwen4", "max_model_len": 32768}]})
                        return
                else:
                    if self.path.startswith("/server_info"):
                        if self.headers.get("Authorization") != "Bearer info-key":
                            self._send(401, {"error": "server_info auth required"})
                            return
                        self._send(200, {"server": {"model": "qwen4", "max_model_len": 32768}})
                        return
                    if self.path == "/v1/models":
                        self._send(200, {"data": [{"id": "qwen4"}]})
                        return
                self._send(404, {"error": "not found"})

        class _ModelsAuthSrv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        up_ma = _ModelsAuthSrv(("127.0.0.1", 0), _ModelsAuthHandler)
        threading.Thread(target=up_ma.serve_forever, daemon=True).start()
        try:
            u_ma = f"http://127.0.0.1:{up_ma.server_address[1]}"
            # Direction (a): public /server_info (no max_model_len) + 401 /v1/models
            p_unauth = _probe_upstream_metadata(u_ma, model="qwen4", need_max_model_len=True, need_tool_bias=False)
            self.assertFalse(p_unauth["max_len_probe_ok"])
            self.assertTrue(p_unauth["max_len_auth_rejected"])
            self.assertIsNone(p_unauth["max_model_len"])

            p_auth = _probe_upstream_metadata(
                u_ma,
                model="qwen4",
                need_max_model_len=True,
                need_tool_bias=False,
                extra_headers={"Authorization": "Bearer models-key"},
            )
            self.assertTrue(p_auth["max_len_probe_ok"])
            self.assertFalse(p_auth["max_len_auth_rejected"])
            self.assertEqual(p_auth["max_model_len"], 32768)

            # Direction (b): protected /server_info (401 -> 200) + public /v1/models (no max_model_len)
            split_mode["kind"] = "info_auth"
            p_unauth_b = _probe_upstream_metadata(u_ma, model="qwen4", need_max_model_len=True, need_tool_bias=False)
            self.assertFalse(p_unauth_b["max_len_probe_ok"])
            self.assertTrue(p_unauth_b["max_len_auth_rejected"])
            self.assertIsNone(p_unauth_b["max_model_len"])

            p_auth_b = _probe_upstream_metadata(
                u_ma,
                model="qwen4",
                need_max_model_len=True,
                need_tool_bias=False,
                extra_headers={"Authorization": "Bearer info-key"},
            )
            self.assertTrue(p_auth_b["max_len_probe_ok"])
            self.assertFalse(p_auth_b["max_len_auth_rejected"])
            self.assertEqual(p_auth_b["max_model_len"], 32768)
        finally:
            up_ma.shutdown()
            up_ma.server_close()


if __name__ == "__main__":
    _disable_coredumps()
    unittest.main(verbosity=2)
