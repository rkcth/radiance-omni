#!/usr/bin/env python3
"""Pure-CPU unit tests for `omni_tool_proxy.py` and `openai_tool_loop.py` v3.0.1 fixes.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))

Covers:
  1. Multi-round remaining-budget guard (`final_answer_reserve_tokens`, default 4096):
     - `rem < 4096` triggers final synthesis round & strips `omni_*` tools.
     - Exact `rem == 4096` vs `rem == 4095` boundary.
     - Small caller `max_tokens` (`1`, `1024`, `2048`, `4096`, `None`) clamping & safety.
     - Missing/null `usage.completion_tokens` fallback estimation.
     - Multi-tool-call responses, nudge-only-after-tool-result invariant, zero infinite loop.
  2. Strict `client_tools_exclusive` mode (default ON, opt-out via `--no-client-tools-exclusive`):
     - Non-`omni_*` `tools` or legacy `functions` perform pure transparent pass-through
       (0 `omni_*` tools, 0 system-prompt mutations, 0 tool interception, backend untouched).
     - Empty `tools=[]` or omitted `tools` receive full `omni_5` tools & contract.
  3. Tightened `omni_kb_search` / `omni_lua` / system-contract skip clauses (first-principles,
     verified strictly with synthetic checks & schema token budget ceilings).
  4. Streaming (`stream: true`) and non-streaming (`stream: false`) paths, error handling,
     and backward compatibility with existing proxy CLI flags.
"""

from __future__ import annotations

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
    _has_non_omni_client_tools,
    build_arg_parser,
    make_handler,
)
from radiance_coproc_mcp.openai_tool_loop import (
    CORE5_SCOPED_V3_DESCRIPTIONS,
    CORE5_SCOPED_V3_SYSTEM_CONTRACT,
    DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
    _compute_effective_reserve,
    get_openai_tools,
    run_with_omni_tools,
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
    """Stub BackendPool tracking acquisitions to prove transparent pass-through never touches pool."""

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
        responder: Callable[[Dict[str, Any], Dict[str, str]], Tuple[int, str, bytes]],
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
                    status, ctype, data, extra_resp_hdrs = res  # type: ignore[misc]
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
    final_answer_reserve_tokens: int = DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
    client_tools_exclusive: bool = True,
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
        final_answer_reserve_tokens=final_answer_reserve_tokens,
        client_tools_exclusive=client_tools_exclusive,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}", eff_pool


class TestRemainingBudgetGuard(unittest.TestCase):
    """Fix 1: Multi-round remaining-budget guard (`rem < final_answer_reserve_tokens`)."""

    def test_01_rem_below_4096_triggers_final_synthesis_and_strips_omni_tools(self) -> None:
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
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12500, "total_tokens": 12600},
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
        self.assertEqual(res["content"], "Final answer: 42")
        self.assertEqual(res["finish_reason"], "stop")
        self.assertEqual(res["rounds"], 2)
        self.assertEqual(res["tool_rounds"], 1)
        self.assertTrue(res["budget_synthesis_triggered"])
        self.assertEqual(res["final_answer_reserve_tokens"], 4096)
        self.assertEqual(len(seen_tools[0]), 5)
        self.assertEqual(seen_tools[1], [])
        self.assertEqual(seen_tool_choices[0], "auto")
        self.assertIsNone(seen_tool_choices[1])
        self.assertEqual(seen_max_tokens, [16384, 16384 - 12500])
        self.assertEqual(seen_messages[1][-1]["role"], "tool")
        self.assertIn("tool phase complete", seen_messages[1][-1]["content"])

    def test_02_exact_boundary_4096_vs_4095(self) -> None:
        backend = _StubCoprocBackend()
        seen_tools_len: List[int] = []
        seen_max_tokens: List[Optional[int]] = []

        def boundary_model(
            messages: List[Dict[str, Any]],
            tools: List[Dict[str, Any]],
            max_tokens: Optional[int] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen_tools_len.append(len(tools))
            seen_max_tokens.append(max_tokens)
            turn = len(seen_tools_len)
            if turn == 1:
                # 16384 - 12288 = 4096 -> exact boundary, NOT < 4096 -> tools MUST stay enabled!
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "b1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "1+1"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12288, "total_tokens": 12388},
                }
            if turn == 2:
                # 16384 - (12288 + 1) = 4095 < 4096 -> MUST trigger synthesis and strip tools on turn 3!
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "b2",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "2+2"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 1, "total_tokens": 121},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Boundary synthesis OK"},
                }],
                "usage": {"prompt_tokens": 140, "completion_tokens": 20, "total_tokens": 160},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Boundary check"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=boundary_model,
        )
        self.assertEqual(seen_tools_len, [5, 5, 0])
        self.assertEqual(seen_max_tokens, [16384, 4096, 4095])
        self.assertTrue(res["budget_synthesis_triggered"])
        self.assertEqual(res["tool_rounds"], 2)
        self.assertEqual(res["content"], "Boundary synthesis OK")

        # Direct 4095 on round 1 triggers synthesis immediately on round 2.
        seen_4095: List[int] = []

        def direct_4095(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_4095.append(len(tools))
            if len(seen_4095) == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "b4095",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "3+3"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12289, "total_tokens": 12389},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "6"}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 5, "total_tokens": 115},
            }

        res2 = run_with_omni_tools(
            messages=[{"role": "user", "content": "4095 test"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=direct_4095,
        )
        self.assertEqual(seen_4095, [5, 0])
        self.assertTrue(res2["budget_synthesis_triggered"])

    def test_03_small_and_null_max_tokens_clamping(self) -> None:
        self.assertEqual(_compute_effective_reserve(None, 4096), 0)
        self.assertEqual(_compute_effective_reserve(0, 4096), 0)
        self.assertEqual(_compute_effective_reserve(1, 4096), 0)
        self.assertEqual(_compute_effective_reserve(1024, 4096), 512)
        self.assertEqual(_compute_effective_reserve(2048, 4096), 1024)
        self.assertEqual(_compute_effective_reserve(4096, 4096), 2048)
        self.assertEqual(_compute_effective_reserve(8192, 4096), 4096)
        self.assertEqual(_compute_effective_reserve(16384, 4096), 4096)
        self.assertEqual(_compute_effective_reserve(16384, 0), 0)

        backend = _StubCoprocBackend()
        for caller_max, used_r1, expected_reserve in [
            (1024, 600, 512),   # rem=424 < 512 -> strips on round 2
            (2048, 1100, 1024), # rem=948 < 1024 -> strips on round 2
            (4096, 2100, 2048), # rem=1996 < 2048 -> strips on round 2
        ]:
            seen_lens: List[int] = []

            def short_model(
                messages: List[Dict[str, Any]],
                tools: List[Dict[str, Any]],
                _used: int = used_r1,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                seen_lens.append(len(tools))
                if len(seen_lens) == 1:
                    return {
                        "choices": [{
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "s1",
                                    "type": "function",
                                    "function": {"name": "omni_math", "arguments": '{"expr": "9*9"}'},
                                }],
                            },
                        }],
                        "usage": {"prompt_tokens": 50, "completion_tokens": _used, "total_tokens": 50 + _used},
                    }
                return {
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "81"}}],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
                }

            res = run_with_omni_tools(
                messages=[{"role": "user", "content": "Short budget"}],
                model="qwen4",
                profile="core5_scoped_v3",
                backend=backend,  # type: ignore[arg-type]
                max_tokens=caller_max,
                completion_fn=short_model,
            )
            self.assertEqual(seen_lens, [5, 0], f"Failed for max_tokens={caller_max}")
            self.assertEqual(res["final_answer_reserve_tokens"], expected_reserve)
            self.assertTrue(res["budget_synthesis_triggered"])
            self.assertEqual(res["content"], "81")

        # max_tokens=None never blocks or triggers budget synthesis across multiple rounds
        none_lens: List[int] = []

        def null_budget_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            none_lens.append(len(tools))
            if len(none_lens) <= 2:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": f"n{len(none_lens)}",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": json.dumps({"expr": f"{len(none_lens)}+1"})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 5000, "total_tokens": 5050},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90},
            }

        res_none = run_with_omni_tools(
            messages=[{"role": "user", "content": "No max_tokens"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=None,
            completion_fn=null_budget_model,
        )
        self.assertEqual(none_lens, [5, 5, 5])
        self.assertFalse(res_none["budget_synthesis_triggered"])
        self.assertEqual(res_none["final_answer_reserve_tokens"], 0)

    def test_04_missing_usage_completion_tokens_fallback_guard(self) -> None:
        backend = _StubCoprocBackend()
        seen_lens: List[int] = []

        def no_usage_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_lens.append(len(tools))
            if len(seen_lens) == 1:
                # 52,000 bytes / 4 = 13,000 estimated tokens -> rem ~= 3,384 < 4096!
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "R" * 52000,
                            "tool_calls": [{
                                "id": "nu1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "5*5"}'},
                            }],
                        },
                    }],
                    # Intentionally omit usage.completion_tokens
                    "usage": {"prompt_tokens": 100},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "25"}}],
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Missing usage test"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=no_usage_model,
        )
        self.assertEqual(seen_lens, [5, 0])
        self.assertTrue(res["budget_synthesis_triggered"])
        self.assertEqual(res["completion_tokens"], 0)
        self.assertGreater(res["budget_used_tokens"], 12288)
        self.assertEqual(res["content"], "25")

    def test_05_multi_tool_call_response_and_zero_infinite_loop(self) -> None:
        backend = _StubCoprocBackend()
        seen_msgs_r2: List[Dict[str, Any]] = []
        seen_lens: List[int] = []

        def multi_call_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_lens.append(len(tools))
            if len(seen_lens) == 1:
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
        self.assertEqual(seen_lens, [5, 0])
        tool_msgs = [m for m in seen_msgs_r2 if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["m1", "m2", "m3"])
        # Nudge MUST appear only once, on the last tool message
        self.assertNotIn("tool phase complete", tool_msgs[0]["content"])
        self.assertNotIn("tool phase complete", tool_msgs[1]["content"])
        self.assertIn("tool phase complete", tool_msgs[2]["content"])
        self.assertEqual(res["content"], "All 3 done")

        # Zero infinite loop even if rogue upstream keeps emitting tool_calls after tools stripped!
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
        self.assertEqual(len(rogue_backend.calls), 1)  # Never executed rogue calls after budget guard!
        self.assertEqual(res_rogue["finish_reason"], "length")

    def test_06_wire_level_proxy_strips_tools_key_completely_on_synthesis(self) -> None:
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
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12289, "total_tokens": 12389},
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
        srv, proxy_url, pool = _start_proxy(up.url, final_answer_reserve_tokens=4096)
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
            self.assertTrue(resp["x_omni_telemetry"]["budget_synthesis_triggered"])
            self.assertEqual(len(up.received_payloads), 2)
            # Round 1 had 5 omni_* tools; Round 2 completely omitted `tools` & `tool_choice`!
            self.assertEqual(len(up.received_payloads[0]["tools"]), 5)
            self.assertNotIn("tools", up.received_payloads[1])
            self.assertNotIn("tool_choice", up.received_payloads[1])
            self.assertEqual(up.received_payloads[1]["max_tokens"], 4095)
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()


    def test_07_rem_exhausted_skips_tool_exec_and_max_tool_rounds_zero_bounded(self) -> None:
        # Case A: Round 1 consumes 100% of max_tokens (rem_after <= 0) -> MUST NOT execute tools
        # or falsely set budget_synthesis_triggered=True!
        backend = _StubCoprocBackend()

        def exhaust_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "ex1",
                            "type": "function",
                            "function": {"name": "omni_math", "arguments": '{"expr": "1+1"}'},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 16384, "total_tokens": 16434},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Exhaust budget"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            max_tokens=16384,
            completion_fn=exhaust_model,
        )
        self.assertEqual(res["finish_reason"], "length")
        self.assertEqual(res["rounds"], 1)
        self.assertEqual(backend.calls, [])
        self.assertFalse(res["budget_synthesis_triggered"])

        # Case B: max_tool_rounds=0 disables omni_* tools up front (0 schemas sent, 0 tool execs, 1 round)!
        backend_zero = _StubCoprocBackend()
        seen_zero_tools: List[int] = []

        def direct_answer(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_zero_tools.append(len(tools))
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Direct answer"},
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            }

        res_zero = run_with_omni_tools(
            messages=[{"role": "user", "content": "Zero rounds"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend_zero,  # type: ignore[arg-type]
            max_tool_rounds=0,
            max_tokens=None,
            completion_fn=direct_answer,
        )
        self.assertEqual(seen_zero_tools, [0])
        self.assertEqual(backend_zero.calls, [])
        self.assertEqual(res_zero["rounds"], 1)
        self.assertEqual(res_zero["finish_reason"], "stop")

    def test_08_mixed_mode_budget_synthesis_sanitizes_tool_choice(self) -> None:
        backend = _StubCoprocBackend()
        seen_tc: List[Any] = []
        seen_tools: List[List[str]] = []
        weather = [{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }]

        def model(
            messages: List[Dict[str, Any]],
            tools: List[Dict[str, Any]],
            tool_choice: Any = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen_tc.append(tool_choice)
            seen_tools.append([t["function"]["name"] for t in tools])
            if len(seen_tc) == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "m_tc",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "3*3"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 13000, "total_tokens": 13050},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "9"}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 5, "total_tokens": 65},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Mixed tool choice"}],
            model="qwen4",
            profile="core5_scoped_v3",
            backend=backend,  # type: ignore[arg-type]
            client_tools=weather,
            client_tools_exclusive=False,
            tool_choice={"type": "function", "function": {"name": "omni_math"}},
            max_tokens=16384,
            completion_fn=model,
        )
        self.assertEqual(res["content"], "9")
        # Round 2 stripped omni_* tools (leaving only get_weather) and reset invalid omni_math tool_choice -> "auto"!
        self.assertEqual(seen_tools[1], ["get_weather"])
        self.assertEqual(seen_tc[1], "auto")

        # max_tokens <= 0 rejected cleanly
        with self.assertRaises(ValueError):
            run_with_omni_tools(
                messages=[{"role": "user", "content": "Bad max_tokens"}],
                model="qwen4",
                backend=backend,  # type: ignore[arg-type]
                max_tokens=0,
                completion_fn=model,
            )


class TestClientToolsExclusiveMode(unittest.TestCase):
    """Fix 2: Strict default-on `client_tools_exclusive` transparent pass-through."""

    def test_01_detection_helper(self) -> None:
        self.assertFalse(_has_non_omni_client_tools({}))
        self.assertFalse(_has_non_omni_client_tools({"tools": []}))
        self.assertFalse(_has_non_omni_client_tools({"tools": None, "functions": []}))
        self.assertFalse(_has_non_omni_client_tools({
            "tools": [{"type": "function", "function": {"name": "omni_math"}}],
        }))
        self.assertTrue(_has_non_omni_client_tools({
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        }))
        self.assertTrue(_has_non_omni_client_tools({
            "functions": [{"name": "get_weather", "parameters": {"type": "object"}}],
        }))
        self.assertTrue(_has_non_omni_client_tools({
            "tools": [
                {"type": "function", "function": {"name": "omni_math"}},
                {"type": "function", "function": {"name": "get_weather"}},
            ],
        }))
        # Third-party client tool starting with `omni_` (not a built-in Radiance tool) MUST pass through!
        self.assertTrue(_has_non_omni_client_tools({
            "tools": [{"type": "function", "function": {"name": "omni_crm_lookup"}}],
        }))

    def test_02_client_tools_transparent_passthrough_zero_mutations(self) -> None:
        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            return _json_resp({
                "id": "bfcl-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_w1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
            })

        with tempfile.TemporaryDirectory() as td:
            telem_path = Path(td) / "telem.jsonl"
            up = _MockUpstreamServer(responder)
            srv, proxy_url, pool = _start_proxy(up.url, telemetry_path=telem_path)
            try:
                weather_tool = [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }]
                req_payload = {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "What is the weather in NYC?"}],
                    "tools": weather_tool,
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                }
                code, _, body = _http_post_raw(
                    f"{proxy_url}/v1/chat/completions",
                    json.dumps(req_payload).encode("utf-8"),
                )
                self.assertEqual(code, 200)
                resp = json.loads(body.decode("utf-8"))
                self.assertEqual(resp["id"], "bfcl-1")
                self.assertEqual(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")

                # Upstream received EXACT untouched payload: 0 omni_* tools, 0 system prompt mutations!
                sent = up.received_payloads[0]
                self.assertEqual(sent, req_payload)
                self.assertEqual([t["function"]["name"] for t in sent["tools"]], ["get_weather"])
                self.assertEqual(len(sent["messages"]), 1)
                self.assertNotIn(CORE5_SCOPED_V3_SYSTEM_CONTRACT, json.dumps(sent))
                # Pool was NEVER acquired and backend was NEVER called!
                self.assertEqual(pool.acquire_count, 0)
                self.assertEqual(pool.backend.calls, [])

                telem = json.loads(telem_path.read_text(encoding="utf-8").strip())
                self.assertTrue(telem["has_client_tools"])
                self.assertTrue(telem["client_tools_passthrough"])
                self.assertEqual(telem["tool_rounds"], 0)
            finally:
                srv.shutdown()
                srv.server_close()
                up.close()

    def test_03_legacy_functions_passthrough_and_empty_tools_gets_omni5(self) -> None:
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
            # 1. Legacy `functions` -> pure transparent pass-through
            legacy_req = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Lookup order 42"}],
                "functions": [{"name": "lookup_order", "parameters": {"type": "object"}}],
                "function_call": "auto",
            }
            code1, _, _ = _http_post_raw(f"{proxy_url}/v1/chat/completions", json.dumps(legacy_req).encode("utf-8"))
            self.assertEqual(code1, 200)
            self.assertEqual(up.received_payloads[-1], legacy_req)
            self.assertNotIn("tools", up.received_payloads[-1])
            self.assertEqual(pool.acquire_count, 0)

            # 2. Empty `tools: []` -> gets full omni_5 tools + v3 system contract!
            code2, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}], "tools": []}).encode("utf-8"),
            )
            self.assertEqual(code2, 200)
            sent_empty = up.received_payloads[-1]
            self.assertEqual(len(sent_empty["tools"]), 5)
            self.assertEqual(sent_empty["messages"][0]["role"], "system")
            self.assertEqual(sent_empty["messages"][0]["content"], CORE5_SCOPED_V3_SYSTEM_CONTRACT)

            # 3. Omitted `tools` -> gets full omni_5 tools + v3 system contract!
            code3, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi again"}]}).encode("utf-8"),
            )
            self.assertEqual(code3, 200)
            sent_omitted = up.received_payloads[-1]
            self.assertEqual(len(sent_omitted["tools"]), 5)
            self.assertEqual(sent_omitted["messages"][0]["content"], CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()

    def test_04_opt_out_flag_allows_mixed_mode(self) -> None:
        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            return _json_resp({
                "id": "mix-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Mixed OK"}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
            })

        up = _MockUpstreamServer(responder)
        srv, proxy_url, pool = _start_proxy(up.url, client_tools_exclusive=False)
        try:
            weather_tool = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
            code, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Weather?"}], "tools": weather_tool}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            sent_names = [t["function"]["name"] for t in up.received_payloads[0]["tools"]]
            self.assertIn("get_weather", sent_names)
            self.assertIn("omni_math", sent_names)
            self.assertEqual(pool.acquire_count, 1)
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()


class TestSkipClausesAndSchemaBudget(unittest.TestCase):
    """Fix 3: Tightened first-principles skip clauses & strict schema token ceilings."""

    def test_01_skip_clauses_present_and_within_token_budgets(self) -> None:
        self.assertIn("Skip tools when unnecessary", CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        self.assertIn("word-count/letter-count", CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        self.assertIn("translation", CORE5_SCOPED_V3_SYSTEM_CONTRACT)

        kb_v3 = CORE5_SCOPED_V3_DESCRIPTIONS["omni_kb_search"]
        lua_v3 = CORE5_SCOPED_V3_DESCRIPTIONS["omni_lua"]
        math_v3 = CORE5_SCOPED_V3_DESCRIPTIONS["omni_math"]
        self.assertIn("writing", kb_v3)
        self.assertIn("translation", kb_v3)
        self.assertIn("general history, politics, everyday knowledge, or self-contained formatting/text-transformation tasks", kb_v3)
        self.assertIn("Do NOT call for creative writing or pure formatting/word/letter-count style constraints", lua_v3)
        self.assertIn("never to draft, edit, or check prose or formatting", lua_v3)
        self.assertIn("word/character counting", math_v3)
        self.assertIn("arbitrary-precision", TOOL_SPECS["omni_math"]["description"])
        self.assertIn("word counts", TOOL_SPECS["omni_math"]["description"])
        self.assertIn("Skip for writing, translation, personal advice", TOOL_SPECS["omni_kb_search"]["description"])
        self.assertIn("Do NOT call for creative writing", TOOL_SPECS["omni_lua"]["description"])

        # Verify TOOL_SPECS remain within strict MCP & OpenAI schema token budgets
        self.assertLess(estimate_schema_tokens(get_mcp_tools("core"))["est_tokens"], 680)
        self.assertLess(estimate_schema_tokens(get_mcp_tools("all"))["est_tokens"], 920)
        self.assertLess(estimate_schema_tokens(get_openai_tools("core"))["est_tokens"], 740)
        self.assertLess(estimate_schema_tokens(get_openai_tools("all"))["est_tokens"], 1000)


class TestStreamingErrorHandlingAndCliCompat(unittest.TestCase):
    """Streaming vs non-streaming paths, error handling, and CLI flag compatibility."""

    def test_01_streaming_omni_multi_round_with_budget_guard(self) -> None:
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
                    "usage": {"prompt_tokens": 80, "completion_tokens": 13000, "total_tokens": 13080},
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
            self.assertTrue(events[-1]["x_omni_telemetry"]["budget_synthesis_triggered"])
            # Upstream round 2 had omni_* stripped
            self.assertNotIn("tools", up.received_payloads[1])
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()

    def test_02_streaming_client_tools_exclusive_sse_relay(self) -> None:
        sse_body = (
            'data: {"id":"sse-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
            'data: {"id":"sse-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":\\"Boston\\"}"}}]},"finish_reason":null}]}\n\n'
            'data: {"id":"sse-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":30,"completion_tokens":9}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")

        def responder(payload: Dict[str, Any], hdrs: Dict[str, str]) -> Tuple[int, str, bytes]:
            return 200, "text/event-stream; charset=utf-8", sse_body

        up = _MockUpstreamServer(responder)
        srv, proxy_url, pool = _start_proxy(up.url)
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

            # Upstream HTTP 500 -> 502 (both non-streaming & streaming passthrough)
            fail_upstream["flag"] = True
            c_502_ns, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}]}).encode("utf-8"),
            )
            self.assertEqual(c_502_ns, 502)

            c_502_st, _, _ = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                    "stream": True,
                }).encode("utf-8"),
            )
            self.assertEqual(c_502_st, 502)
        finally:
            srv.shutdown()
            srv.server_close()
            up.close()

    def test_04_cli_flags_and_backward_compatibility(self) -> None:
        ap = build_arg_parser()
        defaults = ap.parse_args([])
        self.assertEqual(defaults.host, "127.0.0.1")
        self.assertEqual(defaults.port, 8003)
        self.assertEqual(defaults.mode, "omni_5")
        self.assertEqual(defaults.final_answer_reserve_tokens, 4096)
        self.assertTrue(defaults.client_tools_exclusive)
        self.assertEqual(defaults.drop_prior_think, "auto")
        self.assertFalse(defaults.no_kb)

        custom = ap.parse_args([
            "--host", "0.0.0.0",
            "--port", "8010",
            "--upstream", "http://127.0.0.1:8002",
            "--mode", "omni_5_scoped_v3",
            "--workers", "4",
            "--max-tool-rounds", "6",
            "--final-answer-reserve-tokens", "2048",
            "--no-client-tools-exclusive",
            "--drop-prior-think", "always",
            "--max-model-len", "32768",
            "--no-kb",
            "--enable-packs", "code",
            "--disable-packs", "world_ref",
            "--legacy-loop-compat",
        ])
        self.assertEqual(custom.mode, "omni_5_scoped_v3")
        self.assertEqual(custom.final_answer_reserve_tokens, 2048)
        self.assertFalse(custom.client_tools_exclusive)
        self.assertEqual(custom.max_model_len, 32768)
        self.assertTrue(custom.no_kb)
        self.assertTrue(custom.legacy_loop_compat)

        re_enabled = ap.parse_args(["--client-tools-exclusive", "--final-answer-reserve-tokens", "0"])
        self.assertTrue(re_enabled.client_tools_exclusive)
        self.assertEqual(re_enabled.final_answer_reserve_tokens, 0)

    def test_05_lone_surrogates_4xx_passthrough_chunked_post_and_dense_sse_indices(self) -> None:
        import http.client

        # 1. _encode_sse_event survives lone UTF-16 surrogates cleanly
        encoded_surr = _encode_sse_event({"text": "hi \ud800 end"})
        self.assertTrue(encoded_surr.startswith(b"data: "))
        self.assertIn(b"\\ud800", encoded_surr)

        # 2. Upstream 4xx (429 + Retry-After) preserved verbatim in passthrough (NOT rewritten to 502)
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
        srv, proxy_url, _ = _start_proxy(up.url, client_tools_exclusive=True)
        srv_mix, mix_url, _ = _start_proxy(up.url, client_tools_exclusive=False)
        try:
            # 429 + Retry-After preserved verbatim in BOTH passthrough AND normal omni path!
            c_429, h_429, b_429 = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                }).encode("utf-8"),
            )
            self.assertEqual(c_429, 429)
            self.assertEqual(h_429.get("retry-after"), "17")
            self.assertEqual(json.loads(b_429.decode("utf-8"))["error"]["type"], "rate_limit_error")

            c_429_omni, h_429_omni, b_429_omni = _http_post_raw(
                f"{proxy_url}/v1/chat/completions",
                json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Hi omni"}],
                }).encode("utf-8"),
            )
            self.assertEqual(c_429_omni, 429)
            self.assertEqual(h_429_omni.get("retry-after"), "17")
            self.assertEqual(json.loads(b_429_omni.decode("utf-8"))["error"]["type"], "rate_limit_error")

            # Conflicting Transfer-Encoding + Content-Length rejected with 400 (RFC 9112 smuggling defense)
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

            # Excessive chunk trailers rejected with 400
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

            # HTTP/1.1 Transfer-Encoding: chunked POST + lone surrogate in streaming response!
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

            # Dense 0-based tool_calls[].index in mixed-mode SSE response
            mode_flag["case"] = "sparse_tc"
            c_sp, _, raw_sp = _http_post_raw(
                f"{mix_url}/v1/chat/completions",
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
            srv_mix.shutdown()
            srv_mix.server_close()
            up.close()


if __name__ == "__main__":
    _disable_coredumps()
    unittest.main(verbosity=2)
