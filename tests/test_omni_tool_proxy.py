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
    build_arg_parser,
    make_handler,
)
from radiance_coproc_mcp.openai_tool_loop import (
    CORE5_SCOPED_V3_DESCRIPTIONS,
    CORE5_SCOPED_V3_SYSTEM_CONTRACT,
    UpstreamHttpError,
    _compute_reserve_floor,
    chat_completions_request,
    get_openai_tools,
    resolve_tool_routing,
    run_with_omni_tools,
)


EXPECTED_V300_SYSTEM_CONTRACT: str = (
    "Tool & response guidelines:\n"
    "- Code completeness: Keep code answers thorough and self-contained with all required "
    "headers, imports, declarations, and requested tags—never abbreviate or split off "
    "incomplete usage stubs simply because tools are available.\n"
    "- Strict formats: When the user explicitly requests raw output (e.g., raw JSON, "
    "code-only) or strict word/character/format constraints, output ONLY the requested content "
    "verbatim with zero conversational preamble or verification commentary; otherwise respond "
    "naturally and clearly.\n"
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
            self.assertEqual(sent_empty["messages"][0]["content"], EXPECTED_V300_SYSTEM_CONTRACT)

            # 3. Omitted `tools` -> gets all 5 omni_* tools + verbatim v3.0.0 system contract!
            code3, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi again"}]}).encode("utf-8"),
            )
            self.assertEqual(code3, 200)
            sent_omitted = up.received_payloads[-1]
            self.assertEqual(len(sent_omitted["tools"]), 5)
            self.assertEqual(sent_omitted["messages"][0]["content"], EXPECTED_V300_SYSTEM_CONTRACT)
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
    """Verify CORE5_SCOPED_V3_SYSTEM_CONTRACT & tool descriptions match v3.0.0 verbatim."""

    def test_01_system_contract_and_descriptions_match_v300_verbatim(self) -> None:
        self.assertEqual(CORE5_SCOPED_V3_SYSTEM_CONTRACT, EXPECTED_V300_SYSTEM_CONTRACT)
        self.assertNotIn("Skip tools when unnecessary", CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        self.assertNotIn("word-count/letter-count", CORE5_SCOPED_V3_SYSTEM_CONTRACT)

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


if __name__ == "__main__":
    _disable_coredumps()
    unittest.main(verbosity=2)
