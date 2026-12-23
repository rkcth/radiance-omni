#!/usr/bin/env python3
"""Comprehensive pure-CPU automated test suite for `radiance-coproc-mcp`.

Runs strictly on CPU (`ulimit -c 0` / RLIMIT_CORE=0), zero GPU usage,
zero modifications to `coproc_kb/`, `skillpacks/`, or `radiance-omni-github`.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import resource
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

PKG_DIR = Path(__file__).resolve().parent
if str(PKG_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PKG_DIR.parent))

from radiance_coproc_mcp.coproc_backend import (
    ALL_TOOL_NAMES,
    CORE_TOOL_NAMES,
    DEFAULT_CLI_BIN,
    DEFAULT_KB_PATH,
    DEFAULT_SKILLPACKS_DIR,
    TOOL_NAME_RE,
    CoprocBackend,
    CoprocValidationError,
    estimate_schema_tokens,
    get_mcp_tools,
)
from radiance_coproc_mcp.openai_tool_loop import (
    get_openai_tools,
    merge_with_client_tools,
    resolve_tool_routing,
    run_with_omni_tools,
)

MCP_SERVER_SCRIPT = PKG_DIR / "mcp_server.py"

VALID_MXML = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<score-partwise version="4.0">'
    '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
    '<part id="P1"><measure number="1">'
    "<attributes><divisions>1</divisions>"
    "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
    "<note><pitch><step>C</step><octave>4</octave></pitch>"
    "<duration>4</duration><type>whole</type></note>"
    "</measure></part></score-partwise>"
)

INVALID_MXML = (
    '<score-partwise version="4.0">'
    '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
    '<part id="P1"><measure number="1">'
    "<attributes><divisions>1</divisions>"
    "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
    "<note><pitch><step>C</step><octave>4</octave></pitch>"
    "<duration>3</duration><type>half</type></note>"
    "</measure></part></score-partwise>"
)


def _disable_coredumps() -> None:
    if os.name == "posix":
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except Exception:
            pass


class _McpStdioClient:
    """Minimal pure-stdlib MCP stdio test harness (supports ndjson & lsp framing)."""

    def __init__(self, profile: str = "core", framing: str = "ndjson") -> None:
        self.framing = framing
        self.proc = subprocess.Popen(
            [
                sys.executable,
                str(MCP_SERVER_SCRIPT),
                "--profile",
                profile,
                "--kb-path",
                str(DEFAULT_KB_PATH),
                "--skillpacks-dir",
                str(DEFAULT_SKILLPACKS_DIR),
                "--cli-bin",
                str(DEFAULT_CLI_BIN),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            preexec_fn=_disable_coredumps if os.name == "posix" else None,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._next_id = 1

    def send_raw(self, obj: Dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        encoded = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        if self.framing == "lsp":
            wire = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded
        else:
            wire = encoded + b"\n"
        self.proc.stdin.write(wire)
        self.proc.stdin.flush()

    def recv_raw(self) -> Dict[str, Any]:
        assert self.proc.stdout is not None
        if self.framing == "lsp":
            header = self.proc.stdout.readline()
            assert header.lower().startswith(b"content-length:"), f"Unexpected LSP header: {header!r}"
            length = int(header.split(b":", 1)[1].strip())
            while True:
                line = self.proc.stdout.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
            body = self.proc.stdout.read(length)
            return json.loads(body.decode("utf-8"))
        line = self.proc.stdout.readline()
        assert line, "EOF from mcp_server.py"
        return json.loads(line.decode("utf-8"))

    def request(self, method: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw(msg)
        resp = self.recv_raw()
        assert resp.get("id") == req_id, f"Mismatched JSON-RPC id: expected {req_id}, got {resp}"
        return resp

    def notify(self, method: str, params: Dict[str, Any] | None = None) -> None:
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw(msg)

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        if self.proc.stdout:
            self.proc.stdout.close()
        if self.proc.stderr:
            self.proc.stderr.close()


class TestMcpStdioEndToEnd(unittest.TestCase):
    """End-to-end live MCP stdio JSON-RPC tests across core & all profiles."""

    def test_01_core_profile_handshake_schema_and_budget(self) -> None:
        client = _McpStdioClient(profile="core", framing="ndjson")
        try:
            init = client.request(
                "initialize",
                {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
            )
            self.assertIn("result", init)
            self.assertEqual(init["result"]["serverInfo"]["name"], "radiance-coproc-mcp")
            self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")

            # Notification must emit ZERO response; verify next ping aligns cleanly.
            client.notify("notifications/initialized")
            ping = client.request("ping")
            self.assertEqual(ping["result"], {})

            listed = client.request("tools/list")
            tools = listed["result"]["tools"]
            names = [t["name"] for t in tools]
            self.assertEqual(len(tools), 6)
            self.assertEqual(tuple(names), CORE_TOOL_NAMES)
            for name in names:
                self.assertRegex(name, TOOL_NAME_RE)
                self.assertNotIn(".", name)

            budget = estimate_schema_tokens(tools)
            self.assertLess(budget["est_tokens"], 680, f"Core schema too large: {budget}")

            # Extended tool must be rejected cleanly in core profile.
            denied = client.request("tools/call", {"name": "omni_text", "arguments": {"cmd": "count_words hi"}})
            self.assertIn("error", denied)
            self.assertEqual(denied["error"]["code"], -32602)
        finally:
            client.close()

    def test_02_lsp_content_length_framing(self) -> None:
        client = _McpStdioClient(profile="core", framing="lsp")
        try:
            init = client.request("initialize", {"protocolVersion": "2024-11-05"})
            self.assertEqual(init["result"]["serverInfo"]["name"], "radiance-coproc-mcp")
            res = client.request("tools/call", {"name": "omni_math", "arguments": {"expr": "6 * 7"}})
            self.assertFalse(res["result"]["isError"])
            self.assertEqual(res["result"]["content"][0]["text"], "42")
        finally:
            client.close()

    def test_03_all_profile_all_9_tools_live_end_to_end(self) -> None:
        client = _McpStdioClient(profile="all", framing="ndjson")
        try:
            init = client.request("initialize", {"protocolVersion": "2024-11-05"})
            self.assertIn("result", init)
            client.notify("notifications/initialized")

            listed = client.request("tools/list")
            tools = listed["result"]["tools"]
            names = [t["name"] for t in tools]
            self.assertEqual(len(tools), 9)
            self.assertEqual(tuple(names), ALL_TOOL_NAMES)
            for name in names:
                self.assertRegex(name, TOOL_NAME_RE)
                self.assertNotIn(".", name)

            budget = estimate_schema_tokens(tools)
            self.assertLess(budget["est_tokens"], 920, f"All schema too large: {budget}")

            def call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                resp = client.request("tools/call", {"name": name, "arguments": arguments})
                self.assertIn("result", resp, f"Unexpected JSON-RPC error for {name}: {resp}")
                return resp["result"]

            # 1. omni_kb_list_packs (>=86 live packs + substring filter)
            r_packs = call("omni_kb_list_packs", {})
            self.assertFalse(r_packs["isError"])
            pack_text = r_packs["content"][0]["text"]
            pack_lines = [ln for ln in pack_text.splitlines() if ln.startswith("- ")]
            self.assertGreaterEqual(len(pack_lines), 86, f"Expected >=86 packs, got {len(pack_lines)}")
            r_packs_filt = call("omni_kb_list_packs", {"filter": "rust"})
            self.assertIn("- rust:", r_packs_filt["content"][0]["text"])

            # 2. omni_kb_search + omni_kb_get + live 2-hop LINKS: follow
            r_search = call("omni_kb_search", {"query": "rust memory lifetime", "limit": 3})
            self.assertFalse(r_search["isError"])
            search_text = r_search["content"][0]["text"]
            self.assertNotEqual(search_text.strip(), "NO_MATCH")

            # Fetch hop-1 doc known to have real outgoing links in live coproc_kb
            hop1_id = "rustref:memory_lifetime:overview"
            r_hop1 = call("omni_kb_get", {"doc_id": hop1_id})
            self.assertFalse(r_hop1["isError"])
            hop1_text = r_hop1["content"][0]["text"]
            self.assertIn(hop1_id, hop1_text)
            self.assertIn("LINKS:", hop1_text)

            # Parse a real neighbor ID from LINKS: and perform hop-2 lookup!
            links_line = next(ln for ln in hop1_text.splitlines() if ln.startswith("LINKS:"))
            import re

            m_neighbor = re.search(r"\[(?:[^:\[\]]+:\s*)?([^\s\"\[\]]+)\s+\"", links_line)
            self.assertIsNotNone(m_neighbor, f"Could not parse neighbor ID from: {links_line}")
            hop2_id = m_neighbor.group(1)
            self.assertNotEqual(hop2_id, hop1_id)

            r_hop2 = call("omni_kb_get", {"doc_id": hop2_id})
            self.assertFalse(r_hop2["isError"])
            hop2_text = r_hop2["content"][0]["text"]
            self.assertIn(hop2_id, hop2_text)
            self.assertNotIn("NOT_FOUND", hop2_text)

            # Pack-scoped search
            r_pack_search = call("omni_kb_search", {"query": "tokio select", "pack": "rust", "limit": 2})
            self.assertFalse(r_pack_search["isError"])
            self.assertIn("tokio", r_pack_search["content"][0]["text"].lower())

            # 3. omni_math
            r_math = call("omni_math", {"expr": "2^50 + 1"})
            self.assertFalse(r_math["isError"])
            self.assertEqual(r_math["content"][0]["text"], "1125899906842625")
            r_fact = call("omni_math", {"expr": "fact(20)"})
            self.assertEqual(r_fact["content"][0]["text"], "2432902008176640000")

            # 4. omni_sym (differentiate, solve, integrate, factor)
            r_diff = call("omni_sym", {"expr": "diff(x^3 + 2*x, x)"})
            self.assertFalse(r_diff["isError"])
            self.assertEqual(r_diff["content"][0]["text"], "3*x^(2)+2")
            r_solve = call("omni_sym", {"expr": "solve(x^2 - 5*x + 6 = 0, x)"})
            self.assertFalse(r_solve["isError"])
            self.assertEqual(r_solve["content"][0]["text"], "{2, 3}")

            # 5. omni_lua (DP Fibonacci)
            lua_dp = (
                "local a, b = 0, 1\n"
                "for i = 1, 30 do a, b = b, a + b end\n"
                "return a"
            )
            r_lua = call("omni_lua", {"code": lua_dp})
            self.assertFalse(r_lua["isError"])
            self.assertEqual(r_lua["content"][0]["text"], "832040")

            # 6. omni_verify (valid + intentionally broken Python, Rust, C++)
            r_py_ok = call("omni_verify", {"lang": "python", "code": "def add(a, b):\n    return a + b\n"})
            self.assertFalse(r_py_ok["isError"])
            self.assertIn('"status": "syntax_ok"', r_py_ok["content"][0]["text"])
            self.assertIn('"semantic_tests_run": false', r_py_ok["content"][0]["text"])

            r_py_err = call("omni_verify", {"lang": "python", "code": "def add(a, b)\n    return a + b\n"})
            self.assertFalse(r_py_err["isError"])
            self.assertTrue(r_py_err["content"][0]["text"].startswith("ERR py"))

            r_rs_ok = call("omni_verify", {"lang": "rust", "code": "fn main() { let x = 42; }"})
            self.assertIn('"status": "syntax_ok"', r_rs_ok["content"][0]["text"])
            r_rs_err = call("omni_verify", {"lang": "rust", "code": "fn main( { let x = ; }"})
            self.assertTrue(r_rs_err["content"][0]["text"].startswith("ERR rust"))

            r_cpp_ok = call("omni_verify", {"lang": "cpp", "code": "int main() { return 0; }"})
            self.assertIn('"status": "syntax_ok"', r_cpp_ok["content"][0]["text"])
            r_cpp_err = call("omni_verify", {"lang": "cpp", "code": "int main() { return 0 }"})
            self.assertTrue(r_cpp_err["content"][0]["text"].startswith("ERR cpp"))

            # 7. omni_text (exact word & char count)
            r_words = call("omni_text", {"cmd": "count_words alpha beta gamma delta epsilon"})
            self.assertFalse(r_words["isError"])
            self.assertEqual(r_words["content"][0]["text"], "5")
            r_char = call("omni_text", {"cmd": "count_char r | strawberry"})
            self.assertEqual(r_char["content"][0]["text"], "3")
            r_stats = call("omni_text", {"cmd": "stats\n---\nhello world"})
            self.assertIn("chars=11", r_stats["content"][0]["text"])
            self.assertIn("words=2", r_stats["content"][0]["text"])

            # 8. omni_music (valid MusicXML, invalid MusicXML, and chord theory)
            r_mxml_ok = call("omni_music", {"xml": VALID_MXML})
            self.assertFalse(r_mxml_ok["isError"])
            self.assertIn("OK: MusicXML valid", r_mxml_ok["content"][0]["text"])

            r_mxml_err = call("omni_music", {"xml": INVALID_MXML})
            self.assertFalse(r_mxml_err["isError"])
            self.assertIn("ERROR: MusicXML validation failed", r_mxml_err["content"][0]["text"])

            r_chord = call("omni_music", {"xml": "chord Cmaj7"})
            self.assertIn("C E G B", r_chord["content"][0]["text"])

            # Error handling via MCP JSON-RPC
            bad_tool = client.request("tools/call", {"name": "omni_does_not_exist", "arguments": {}})
            self.assertEqual(bad_tool["error"]["code"], -32602)

            missing_arg = client.request("tools/call", {"name": "omni_math", "arguments": {}})
            self.assertEqual(missing_arg["error"]["code"], -32602)

            not_found = call("omni_kb_get", {"doc_id": "totally_nonexistent_doc_id_999999"})
            self.assertFalse(not_found["isError"])
            self.assertIn("NOT_FOUND", not_found["content"][0]["text"])
        finally:
            client.close()


class TestBackendResilienceAndSafety(unittest.TestCase):
    """Backend validation, respawn recovery, budget reset, and concurrency tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = CoprocBackend(eager_start=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.backend.close()

    def test_01_validation_errors(self) -> None:
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("bad.name", {})
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("omni_math", {})
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("omni_math", {"expr": "   "})
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("omni_math", {"expr": "1+1", "extra": 123})
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("omni_kb_search", {"query": "rust", "limit": 0})
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("omni_kb_search", {"query": "rust", "limit": 99})
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("omni_kb_search", {"query": "rust", "limit": True})
        with self.assertRaises(CoprocValidationError):
            self.backend.call_tool("omni_kb_get", {"doc_id": "bad id with spaces"})

    def test_02_no_per_turn_budget_or_duplicate_exhaustion(self) -> None:
        # Exceeds default CosTurnLedger max_calls (8) AND repeats identical calls.
        pid_before = self.backend.pid
        self.assertIsNotNone(pid_before)
        for _ in range(18):
            res = self.backend.call_tool("omni_math", {"expr": "2^10"})
            self.assertTrue(res["ok"])
            self.assertEqual(res["text"], "1024")
        self.assertEqual(self.backend.pid, pid_before)

    def test_03_auto_respawn_after_killed_child(self) -> None:
        res1 = self.backend.call_tool("omni_math", {"expr": "19 * 23"})
        self.assertEqual(res1["text"], "437")
        old_pid = self.backend.pid
        old_respawns = self.backend.respawn_count
        self.assertIsNotNone(old_pid)

        # Simulate sudden child process crash (SIGKILL).
        assert self.backend._proc is not None
        self.backend._proc.kill()
        self.backend._proc.wait(timeout=5)

        res2 = self.backend.call_tool("omni_math", {"expr": "17 * 29"})
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["text"], "493")
        self.assertNotEqual(self.backend.pid, old_pid)
        self.assertGreater(self.backend.respawn_count, old_respawns)

    def test_04_concurrent_thread_safety(self) -> None:
        jobs = [
            ("omni_math", {"expr": f"{i} * {i}"}, str(i * i))
            for i in range(1, 13)
        ] + [
            ("omni_sym", {"expr": f"diff(x^{k}, x)"}, f"{k}*x^({k-1})" if k > 2 else "2*x")
            for k in range(2, 10)
        ] + [
            ("omni_lua", {"code": f"local s=0; for i=1,{n} do s=s+i end; return s"}, str(n * (n + 1) // 2))
            for n in range(10, 22)
        ]

        def run_job(item: tuple[str, Dict[str, Any], str]) -> None:
            tool, args, expected = item
            res = self.backend.call_tool(tool, args)
            self.assertTrue(res["ok"], f"Failed on {tool} {args}: {res}")
            self.assertEqual(res["text"], expected)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(run_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()


class TestOpenAiToolLoopAndClientOverrides(unittest.TestCase):
    """Tests for `openai_tool_loop.py` including mandatory client/local tool override."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = CoprocBackend(eager_start=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.backend.close()

    def test_01_openai_schema_export_and_budget(self) -> None:
        core_tools = get_openai_tools("core")
        all_tools = get_openai_tools("all")
        self.assertEqual(len(core_tools), 6)
        self.assertEqual(len(all_tools), 9)
        for t in all_tools:
            self.assertEqual(t["type"], "function")
            name = t["function"]["name"]
            self.assertRegex(name, TOOL_NAME_RE)
            self.assertNotIn(".", name)
        core_tok = estimate_schema_tokens(core_tools)
        all_tok = estimate_schema_tokens(all_tools)
        self.assertLess(core_tok["est_tokens"], 740)
        self.assertLess(all_tok["est_tokens"], 1000)

    def test_02_multi_turn_tool_loop_live_backend(self) -> None:
        call_idx = {"n": 0}

        def fake_completion(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                self.assertEqual(len(tools), 6)
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "omni_math",
                                            "arguments": json.dumps({"expr": "2^50 + 1"}),
                                        },
                                    },
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {
                                            "name": "omni_sym",
                                            "arguments": json.dumps({"expr": "diff(x^3, x)"}),
                                        },
                                    },
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                }

            # Verify exact live coprocessor outputs reached round 2
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            self.assertEqual(len(tool_msgs), 2)
            self.assertEqual(tool_msgs[0]["content"], "1125899906842625")
            self.assertEqual(tool_msgs[1]["content"], "3*x^(2)")
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "2^50+1 = 1125899906842625 and d/dx(x^3) = 3*x^(2).",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 25, "total_tokens": 225},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Compute 2^50+1 and d/dx(x^3)."}],
            model="test-model",
            profile="core",
            backend=self.backend,
            completion_fn=fake_completion,
        )
        self.assertEqual(res["finish_reason"], "stop")
        self.assertIn("1125899906842625", res["content"])
        self.assertEqual(res["rounds"], 2)
        self.assertEqual(res["tool_rounds"], 1)
        self.assertEqual(res["prompt_tokens"], 320)
        self.assertEqual(res["completion_tokens"], 55)
        self.assertEqual(res["total_tokens"], 375)
        self.assertEqual(res["tool_calls_total"], 2)
        self.assertEqual(res["tool_call_counts"], {"omni_math": 1, "omni_sym": 1})
        self.assertEqual(res["error_count"], 0)
        self.assertEqual(res["pending_client_tool_calls"], [])

    def test_03_client_tool_exact_name_override_wins_and_is_never_intercepted(self) -> None:
        client_omni_math = {
            "type": "function",
            "function": {
                "name": "omni_math",
                "description": "Caller-owned custom math engine",
                "parameters": {
                    "type": "object",
                    "properties": {"expr": {"type": "string"}},
                    "required": ["expr"],
                },
            },
        }
        merged = merge_with_client_tools([client_omni_math], profile="core")
        names = [t["function"]["name"] for t in merged]
        self.assertEqual(names.count("omni_math"), 1)
        self.assertEqual(len(merged), 6)
        # Client schema MUST win over built-in schema!
        math_def = next(t for t in merged if t["function"]["name"] == "omni_math")
        self.assertEqual(math_def["function"]["description"], "Caller-owned custom math engine")

        # Case-insensitive clash check too (`OMNI_MATH` overrides `omni_math`).
        client_upper = {
            "type": "function",
            "function": {"name": "OMNI_MATH", "description": "Uppercase client override", "parameters": {"type": "object"}},
        }
        routing_ci = resolve_tool_routing([client_upper], profile="core")
        self.assertIn("omni_math", routing_ci["overridden_omni_names"])
        self.assertNotIn("omni_math", routing_ci["active_omni_names"])

        # Verify backend is NEVER invoked when model calls overridden `omni_math`.
        class _SpyBackend(CoprocBackend):
            def __init__(self) -> None:
                self.invocations: List[str] = []

            def call_tool(self, name: str, arguments: Any = None, **kwargs: Any) -> Dict[str, Any]:
                self.invocations.append(name)
                raise AssertionError(f"Built-in backend must NEVER intercept client tool {name!r}!")

        spy = _SpyBackend()

        def model_calls_client_omni_math(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_client_1",
                                    "type": "function",
                                    "function": {
                                        "name": "omni_math",
                                        "arguments": json.dumps({"expr": "10!"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Compute 10!"}],
            model="test-model",
            profile="core",
            backend=spy,
            client_tools=[client_omni_math],
            completion_fn=model_calls_client_omni_math,
        )
        self.assertEqual(spy.invocations, [])
        self.assertEqual(res["tool_calls_total"], 0)
        self.assertEqual(res["finish_reason"], "client_tool_calls")
        self.assertIn("omni_math", res["overridden_omni_tools"])
        self.assertNotIn("omni_math", res["active_omni_tools"])
        self.assertEqual(len(res["pending_client_tool_calls"]), 1)
        self.assertEqual(res["pending_client_tool_calls"][0]["function"]["name"], "omni_math")

    def test_04_client_domain_override_math_factorial_and_mixed_turn(self) -> None:
        client_math_factorial = {
            "type": "function",
            "function": {
                "name": "math_factorial",
                "description": "Compute exact factorial n!",
                "parameters": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                },
            },
        }
        # yield_on_client_tools=True detects math domain overlap and yields omni_math!
        routing_yield = resolve_tool_routing(
            [client_math_factorial],
            profile="core",
            yield_on_client_tools=True,
        )
        self.assertIn("omni_math", routing_yield["overridden_omni_names"])
        self.assertNotIn("omni_math", routing_yield["active_omni_names"])
        merged_names = [t["function"]["name"] for t in routing_yield["tools"]]
        self.assertIn("math_factorial", merged_names)
        self.assertNotIn("omni_math", merged_names)
        self.assertIn("omni_lua", merged_names)

        # Explicit domain_overrides=["math"] also suppresses omni_math deterministically.
        merged_explicit = merge_with_client_tools(
            [client_math_factorial],
            profile="core",
            domain_overrides=["math"],
        )
        explicit_names = [t["function"]["name"] for t in merged_explicit]
        self.assertIn("math_factorial", explicit_names)
        self.assertNotIn("omni_math", explicit_names)

        # Mixed turn: model calls BOTH caller's `math_factorial` AND non-clashing `omni_lua`.
        # `omni_lua` executes cleanly; `math_factorial` is NEVER intercepted and returned to caller!
        def model_mixed_turn(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_lua_1",
                                    "type": "function",
                                    "function": {
                                        "name": "omni_lua",
                                        "arguments": json.dumps({"code": "return 6 * 7"}),
                                    },
                                },
                                {
                                    "id": "call_client_fact",
                                    "type": "function",
                                    "function": {
                                        "name": "math_factorial",
                                        "arguments": json.dumps({"n": 10}),
                                    },
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Run lua and math_factorial."}],
            model="test-model",
            profile="core",
            backend=self.backend,
            client_tools=[client_math_factorial],
            yield_on_client_tools=True,
            completion_fn=model_mixed_turn,
        )
        self.assertEqual(res["finish_reason"], "client_tool_calls")
        self.assertEqual(res["tool_calls_total"], 1)
        self.assertEqual(res["tool_call_counts"], {"omni_lua": 1})
        self.assertEqual(len(res["pending_client_tool_calls"]), 1)
        self.assertEqual(res["pending_client_tool_calls"][0]["function"]["name"], "math_factorial")
        # Verify omni_lua's tool result is recorded cleanly in transcript
        tool_msgs = [m for m in res["transcript"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_lua_1")
        self.assertEqual(tool_msgs[0]["content"], "42")

    def test_05_core5_scoped_profile_preserves_core_and_excludes_verify(self) -> None:
        core_tools = get_openai_tools("core")
        scoped_tools = get_openai_tools("core5_scoped")
        core_names = [t["function"]["name"] for t in core_tools]
        scoped_names = [t["function"]["name"] for t in scoped_tools]
        self.assertEqual(len(core_names), 6)
        self.assertIn("omni_verify", core_names)
        self.assertEqual(
            scoped_names,
            ["omni_kb_search", "omni_kb_get", "omni_math", "omni_sym", "omni_lua"],
        )
        self.assertNotIn("omni_verify", scoped_names)
        for t in scoped_tools:
            desc = t["function"]["description"]
            self.assertIn("Do NOT call", desc)
            self.assertIn("ONLY", desc)
        # Verify core descriptions remain untouched (compact)
        core_kb = next(t for t in core_tools if t["function"]["name"] == "omni_kb_search")
        self.assertNotIn("Do NOT call", core_kb["function"]["description"])


class TestStepARuntimeAndErgonomics(unittest.TestCase):
    """Step A unit & fuzz tests: binary-safe IPC, Lua prelude, forgiving/batch KB, yielding, loop safety."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = CoprocBackend(eager_start=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.backend.close()

    def test_01_lua_binary_safe_ipc_and_consumer_fallback(self) -> None:
        from radiance_coproc_mcp.coproc_backend import _decode_json_line_lossless

        # Producer + Lua prelude lossless binary handling (0x00, 0x8d, 0xff)
        res = self.backend.call_tool("omni_lua", {"code": "return string.char(0x00, 0x8d, 0xff)"})
        self.assertTrue(res["ok"], f"Unexpected error: {res}")
        self.assertIn(r"\x00\x8d\xff", res["text"])
        self.assertTrue(res.get("binary_sanitized"))
        self.assertEqual(res.get("hex_preview"), "008dff")

        # Valid UTF-8 remains untouched
        res_u8 = self.backend.call_tool("omni_lua", {"code": 'return "π→42"'})
        self.assertTrue(res_u8["ok"])
        self.assertEqual(res_u8["text"], "π→42")
        self.assertFalse(res_u8.get("binary_sanitized"))

        # Consumer-side belt-and-suspenders fallback on raw non-UTF-8 bytes in JSON
        raw_line = b'{"status":"OK","envelope":"<lua_out>abc\x8d\xff</lua_out>"}\n'
        parsed = _decode_json_line_lossless(raw_line)
        self.assertTrue(parsed["binary_sanitized"])
        self.assertIn(r"\x8d\xff", parsed["envelope"])
        self.assertEqual(parsed["hex_preview"], "8dff")

    def test_02_lua_prelude_io_repl_pretty_bit32_hex_and_hints(self) -> None:
        # io.write + io.flush interleaved with print and return
        r_io = self.backend.call_tool(
            "omni_lua",
            {"code": 'io.write("hello "); io.write("world"); io.flush(); return 42'},
        )
        self.assertTrue(r_io["ok"], r_io)
        self.assertIn("hello world", r_io["text"])
        self.assertIn("42", r_io["text"])

        # REPL bare expression auto-eval
        r_repl = self.backend.call_tool("omni_lua", {"code": "2 + 2"})
        self.assertTrue(r_repl["ok"], r_repl)
        self.assertEqual(r_repl["text"], "4")

        # Recursive table pretty-printer (no `table: 0x...`) + cycle safety
        r_tbl = self.backend.call_tool(
            "omni_lua",
            {"code": "local t = {a = 1, b = {10, 20}}; print(t); return t"},
        )
        self.assertTrue(r_tbl["ok"], r_tbl)
        self.assertNotIn("table: 0x", r_tbl["text"])
        self.assertIn("a=1", r_tbl["text"])
        self.assertIn("{10, 20}", r_tbl["text"])

        r_cyc = self.backend.call_tool(
            "omni_lua",
            {"code": "local a = {}; a.self = a; return a"},
        )
        self.assertTrue(r_cyc["ok"], r_cyc)
        self.assertIn("<cycle>", r_cyc["text"])

        # unpack + bit32 compatibility shim
        r_bit = self.backend.call_tool(
            "omni_lua",
            {"code": "local x, y = unpack({0xF0, 0x0F}); return bit32.bxor(x, y), bit32.lshift(1, 8), bit32.band(0xFF, 0x3C)"},
        )
        self.assertTrue(r_bit["ok"], r_bit)
        self.assertEqual(r_bit["text"], "255\t256\t60")

        # tohex / fromhex round-trip
        r_hex = self.backend.call_tool(
            "omni_lua",
            {"code": 'return tohex("ABC"), tohex(fromhex("00 8d ff"))'},
        )
        self.assertTrue(r_hex["ok"], r_hex)
        self.assertEqual(r_hex["text"], "414243\t008dff")

        # Actionable sandbox error hint
        r_hint = self.backend.call_tool("omni_lua", {"code": 'return os.execute("id")'})
        self.assertIn("ERR lua:", r_hint["text"])
        self.assertIn("sandbox hint", r_hint["text"])

    def test_03_kb_search_handles_forgiving_and_batch_kb_get_and_4kb_cap(self) -> None:
        # omni_kb_search emits copy-pasteable doc_id="..." + [pack: ...]
        r_s = self.backend.call_tool("omni_kb_search", {"query": "PNG chunk layout", "limit": 3})
        self.assertTrue(r_s["ok"])
        self.assertIn('doc_id="', r_s["text"])
        self.assertIn("[pack: ", r_s["text"])
        self.assertLessEqual(len(r_s["text"].encode("utf-8")), 4096)

        # Forgiving pack#doc_id and `pack | doc_id` resolution
        r_hash = self.backend.call_tool("omni_kb_get", {"doc_id": "p0a_formats_rfcs_primary#fmt:png:chunk_layout"})
        self.assertTrue(r_hash["ok"])
        self.assertNotIn("NOT_FOUND", r_hash["text"])
        self.assertIn("Chunk", r_hash["text"])

        r_pipe = self.backend.call_tool("omni_kb_get", {"doc_id": "p0a_formats_rfcs_primary | fmt:png:chunk_layout"})
        self.assertTrue(r_pipe["ok"])
        self.assertNotIn("NOT_FOUND", r_pipe["text"])

        # Bare pack name returns primer + entry points instead of NOT_FOUND
        r_pack = self.backend.call_tool("omni_kb_get", {"doc_id": "p0a_formats_rfcs_primary"})
        self.assertTrue(r_pack["ok"])
        self.assertNotIn("NOT_FOUND", r_pack["text"])
        self.assertIn('doc_id="', r_pack["text"])

        # Batch doc_ids support (backward-compatible with single doc_id)
        r_batch = self.backend.call_tool(
            "omni_kb_get",
            {"doc_ids": ["fmt:png:png_signature", "fmt:png:chunk_layout"]},
        )
        self.assertTrue(r_batch["ok"])
        self.assertIn('=== doc_id="fmt:png:png_signature" ===', r_batch["text"])
        self.assertIn('=== doc_id="fmt:png:chunk_layout" ===', r_batch["text"])
        self.assertLessEqual(len(r_batch["text"].encode("utf-8")), 4096)

        # Near-miss suggestions on NOT_FOUND
        r_nf = self.backend.call_tool("omni_kb_get", {"doc_id": "fmt:png:nonexistent_chunk_xyz"})
        self.assertIn("NOT_FOUND", r_nf["text"])
        self.assertIn("DID_YOU_MEAN:", r_nf["text"])

        # 4KB head+tail output cap + truncated_bytes metadata
        from radiance_coproc_mcp.coproc_backend import _cap_output_head_tail

        capped, tbytes = _cap_output_head_tail("A" * 3000 + "MID" + "Z" * 3000, max_bytes=4096)
        self.assertLessEqual(len(capped.encode("utf-8")), 4096)
        self.assertGreater(tbytes, 1800)
        self.assertIn("...[truncated ", capped)
        self.assertTrue(capped.startswith("AAAA"))
        self.assertTrue(capped.endswith("ZZZZ"))

        # Live backend output cap test (within cos_exec_cli raw budget, exceeding custom cap)
        old_cap = self.backend.max_output_bytes
        try:
            self.backend.max_output_bytes = 1024
            r_big = self.backend.call_tool("omni_lua", {"code": 'return string.rep("A", 1200) .. "MID" .. string.rep("Z", 1200)'})
            self.assertTrue(r_big["ok"])
            self.assertLessEqual(len(r_big["text"].encode("utf-8")), 1024)
            self.assertGreater(r_big["truncated_bytes"], 0)
            self.assertIn("...[truncated ", r_big["text"])
            self.assertTrue(r_big["text"].startswith("AAAA"))
            self.assertTrue(r_big["text"].endswith("ZZZZ"))
        finally:
            self.backend.max_output_bytes = old_cap

    def test_04_capability_class_yielding_keeps_omni_active(self) -> None:
        for tool_name, desc in [
            ("run_script", "Run a script in the caller-managed sandbox."),
            ("bash", "Execute shell commands in the workspace."),
            ("terminal", "Run a command in a terminal session."),
            ("run_command", "Execute a shell command."),
            ("python_repl", "Evaluate Python snippets."),
        ]:
            ct = [{"type": "function", "function": {"name": tool_name, "description": desc, "parameters": {"type": "object"}}}]
            routing = resolve_tool_routing(ct, profile="core5_scoped_v2", yield_on_client_tools=True)
            self.assertIn("omni_lua", routing["overridden_omni_names"], f"{tool_name} failed to yield omni_lua")
            self.assertNotIn("omni_lua", routing["active_omni_names"])
            self.assertIn("omni_kb_search", routing["active_omni_names"], f"{tool_name} falsely yielded omni_kb_search")
            self.assertIn("omni_math", routing["active_omni_names"], f"{tool_name} falsely yielded omni_math")

        # Unrelated harness tools (read_file, get_weather, post_slack_message) MUST keep ALL 5 omni_* tools active
        harness_tools = [
            {"type": "function", "function": {"name": "read_file", "description": "Read a file from disk."}},
            {"type": "function", "function": {"name": "get_weather", "description": "Fetch weather for a city."}},
            {"type": "function", "function": {"name": "post_slack_message", "description": "Send a message to Slack."}},
        ]
        r_harness = resolve_tool_routing(harness_tools, profile="core5_scoped_v3", yield_on_client_tools=True)
        self.assertEqual(
            r_harness["active_omni_names"],
            {"omni_kb_search", "omni_kb_get", "omni_math", "omni_sym", "omni_lua"},
        )
        merged_names = [t["function"]["name"] for t in r_harness["tools"]]
        for expected in ("read_file", "get_weather", "post_slack_message", "omni_kb_search", "omni_lua", "omni_math"):
            self.assertIn(expected, merged_names)

        # client_tools_exclusive toggle must NOT exist (strictly forbidden BFCL benchmaxxing)
        with self.assertRaises(TypeError):
            resolve_tool_routing(harness_tools, profile="core5_scoped_v3", client_tools_exclusive=True)  # type: ignore[call-arg]

    def test_05_duplicate_call_memoization_and_error_circuit_breaker(self) -> None:
        exec_calls: List[str] = []

        class _CountingBackend(CoprocBackend):
            def __init__(self, inner: CoprocBackend) -> None:
                self._inner = inner

            def call_tool(self, name: str, arguments: Any = None, **kwargs: Any) -> Dict[str, Any]:
                exec_calls.append(name)
                return self._inner.call_tool(name, arguments, **kwargs)

        cb = _CountingBackend(self.backend)
        step = {"n": 0}

        def fake_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            step["n"] += 1
            if step["n"] in (1, 2):
                # Identical call twice -> second must hit memo cache (0 backend execs)
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": f"c_{step['n']}",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "7 * 6"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }
            if step["n"] in (3, 4):
                # Two consecutive Lua errors -> circuit breaker notice on 2nd
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": f"e_{step['n']}",
                                "type": "function",
                                "function": {"name": "omni_lua", "arguments": json.dumps({"code": f"error('boom_{step['n']}')"})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 20, "total_tokens": 170},
                }
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done: 42"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 10, "total_tokens": 210},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "test memo and circuit breaker"}],
            model="test-model",
            profile="core5_scoped_v2",
            backend=cb,
            max_tool_rounds=6,
            max_tokens=16384,
            completion_fn=fake_model,
        )
        self.assertEqual(res["content"], "Done: 42")
        self.assertEqual(res["memo_hits"], 1)
        self.assertEqual(exec_calls.count("omni_math"), 1)
        tool_msgs = [m for m in res["transcript"] if m.get("role") == "tool"]
        # Healthy turn 1 has ZERO [budget: ...] spam!
        self.assertEqual(tool_msgs[0]["content"], "42")
        self.assertIn("cached duplicate call", tool_msgs[1]["content"])
        self.assertIn("2 consecutive errors on omni_lua", tool_msgs[3]["content"])

    def test_06_forced_round_cap_zero_leak_and_frozen_tools(self) -> None:
        seen_tool_choices: List[Any] = []
        seen_tools_len: List[int] = []
        step = {"n": 0}

        def stub_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], tool_choice: Any = None, **kwargs: Any) -> Dict[str, Any]:
            step["n"] += 1
            seen_tool_choices.append(tool_choice)
            seen_tools_len.append(len(tools))
            if step["n"] <= 3:
                # Rounds 1, 2 execute; Round 3 is PAST max_tool_rounds=2 -> synthetic rejection!
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": f"rc_{step['n']}",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": json.dumps({"expr": f"{step['n']} + 1"})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
                }
            # Final synthesis after synthetic rejection
            self.assertIn("TOOL_EXECUTION_CLOSED", messages[-1]["content"])
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Final answer: 3"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 15, "total_tokens": 215},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "force round cap"}],
            model="test-model",
            profile="core5_scoped_v2",
            backend=self.backend,
            max_tool_rounds=2,
            max_tokens=16384,
            completion_fn=stub_model,
        )
        self.assertEqual(res["content"], "Final answer: 3")
        self.assertEqual(res["synthetic_rejects"], 1)
        self.assertEqual(res["tool_calls_total"], 2)  # 3rd call was NOT executed!
        # Healthy turns stay `tool_choice="auto"` for KV prefix cache; post-rejection emergency
        # synthesis turn escalates to `tool_choice="none"` while keeping `tools` schema intact!
        self.assertEqual(seen_tool_choices, ["auto", "auto", "auto", "none"])
        self.assertTrue(all(n == 5 for n in seen_tools_len), seen_tools_len)

    def test_07_reserve_floor_admission_cap_and_low_watermark(self) -> None:
        seen_max_tokens: List[int] = []
        seen_tools_counts: List[int] = []
        step = {"n": 0}

        def stub_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int = 0, **kwargs: Any) -> Dict[str, Any]:
            step["n"] += 1
            seen_max_tokens.append(max_tokens)
            seen_tools_counts.append(len(tools))
            if step["n"] == 1:
                # Consume 13000 tokens out of 16384 -> remaining 3384 <= reserve_floor (3604)!
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "rf_1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": '{"expr": "2 + 2"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 13000, "total_tokens": 13200},
                }
            # Round 2 MUST receive full remaining 3384 tokens, preserved tools (no KV cache busting),
            # AND tool phase complete notice!
            self.assertIn("tool phase complete", messages[-1]["content"])
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Synthesized cleanly: 4"}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 200, "total_tokens": 600},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "reserve floor test"}],
            model="test-model",
            profile="core5_scoped_v2",
            backend=self.backend,
            max_tool_rounds=6,
            max_tokens=16384,
            completion_fn=stub_model,
        )
        # reserve_floor = clamp(int(0.22 * 16384), 2560, 4096) = 3604
        # Round 1 admission cap = 16384 - 3604 = 12780; Round 2 gets full remaining 3384 and keeps tools intact!
        self.assertEqual(seen_max_tokens[0], 16384 - 3604)
        self.assertEqual(seen_max_tokens[1], 16384 - 13000)
        self.assertEqual(seen_tools_counts, [5, 5])
        self.assertEqual(res["content"], "Synthesized cleanly: 4")
        self.assertEqual(res["finish_reason"], "stop")

    def test_08_mcp_server_unbounded_and_host_tool_yielding(self) -> None:
        from radiance_coproc_mcp.mcp_server import McpStdioServer

        srv = McpStdioServer(
            self.backend,
            profile="core",
            host_tools=[{"type": "function", "function": {"name": "bash", "description": "Run shell commands"}}],
        )
        listed = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed is not None
        names = [t["name"] for t in listed["result"]["tools"]]
        self.assertNotIn("omni_lua", names)
        self.assertIn("omni_kb_search", names)
        self.assertIn("omni_math", names)
        # Verify unbounded calls with ZERO [budget: ...] footers in MCP mode
        for i in range(10):
            resp = srv.handle_message({
                "jsonrpc": "2.0",
                "id": 10 + i,
                "method": "tools/call",
                "params": {"name": "omni_math", "arguments": {"expr": f"{i} + 1"}},
            })
            assert resp is not None
            txt = resp["result"]["content"][0]["text"]
            self.assertEqual(txt, str(i + 1))
            self.assertNotIn("[budget:", txt)

    def test_09_core5_scoped_v3_contract_and_legacy_compat_isolation(self) -> None:
        from radiance_coproc_mcp.openai_tool_loop import CORE5_SCOPED_V3_SYSTEM_CONTRACT

        v3_tools = get_openai_tools("core5_scoped_v3")
        self.assertEqual(
            [t["function"]["name"] for t in v3_tools],
            ["omni_kb_search", "omni_kb_get", "omni_math", "omni_sym", "omni_lua"],
        )
        lua_desc = next(t["function"]["description"] for t in v3_tools if t["function"]["name"] == "omni_lua")
        self.assertIn("bit32", lua_desc)
        self.assertIn("io.write", lua_desc)
        self.assertIn("tohex/fromhex", lua_desc)

        captured_msgs: List[Dict[str, Any]] = []
        captured_tc: List[Any] = []

        def fake_model(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], tool_choice: Any = None, **kwargs: Any) -> Dict[str, Any]:
            captured_msgs.extend(messages)
            captured_tc.append(tool_choice)
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 5, "total_tokens": 125},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Hello"}],
            model="test-model",
            profile="core5_scoped_v3",
            backend=self.backend,
            legacy_loop_compat=True,
            completion_fn=fake_model,
        )
        self.assertEqual(res["content"], "OK")
        self.assertEqual(captured_msgs[0]["role"], "system")
        self.assertEqual(captured_msgs[0]["content"], CORE5_SCOPED_V3_SYSTEM_CONTRACT)
        self.assertIsNone(captured_tc[0])

    def test_10_eos_in_think_empty_content_recovery(self) -> None:
        """Empty visible content + reasoning_content on finish_reason=='stop' triggers ONE recovery turn."""
        calls: List[List[Dict[str, Any]]] = []

        def fake_eos_think(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            calls.append([dict(m) for m in messages])
            if len(calls) == 1:
                return {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Let me compute 6 * 7 = 42. Done thinking.",
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "The answer is 42.",
                    },
                }],
                "usage": {"prompt_tokens": 140, "completion_tokens": 10, "total_tokens": 150},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "What is 6 * 7?"}],
            model="qwen38-27b",
            profile="core5_scoped_v3",
            backend=self.backend,
            max_tokens=1024,
            completion_fn=fake_eos_think,
        )
        self.assertEqual(res["content"], "The answer is 42.")
        self.assertEqual(res["eos_think_recoveries"], 1)
        self.assertEqual(res["rounds"], 2)
        self.assertEqual(calls[1][-1]["role"], "user")
        self.assertIn("Provide your final answer directly now.", calls[1][-1]["content"])
        # Immediately-preceding reasoning MUST be preserved for the recovery turn
        self.assertIn("6 * 7 = 42", calls[1][-2].get("reasoning_content", ""))

        # Verify bounded to AT MOST 1 recovery turn even if the model stays empty
        empty_calls = 0

        def always_empty(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            nonlocal empty_calls
            empty_calls += 1
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>Still thinking only...</think>",
                    },
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }

        res2 = run_with_omni_tools(
            messages=[{"role": "user", "content": "Test cap"}],
            model="qwen38-27b",
            profile="core5_scoped_v3",
            backend=self.backend,
            max_tokens=1024,
            completion_fn=always_empty,
        )
        self.assertEqual(empty_calls, 2)
        self.assertEqual(res2["eos_think_recoveries"], 1)

    def test_11_drop_prior_think_always_auto_and_http400_retry(self) -> None:
        """Multi-turn context hygiene strips prior tool-round <think> while keeping tool_calls & results."""
        # Case A: drop_prior_think="always"
        seen_msgs: List[List[Dict[str, Any]]] = []

        def two_round_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            seen_msgs.append([dict(m) for m in messages])
            if len(seen_msgs) == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "<think>Verbose inline thought " + ("x" * 200) + "</think>",
                            "reasoning_content": "Verbose reasoning " + ("y" * 200),
                            "tool_calls": [{
                                "id": "call_m1",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": json.dumps({"expr": "12 * 13"})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 120, "total_tokens": 320},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "156"},
                }],
                "usage": {"prompt_tokens": 250, "completion_tokens": 10, "total_tokens": 260},
            }

        res = run_with_omni_tools(
            messages=[{"role": "user", "content": "Compute 12 * 13"}],
            model="qwen38-27b",
            profile="core5_scoped_v3",
            backend=self.backend,
            drop_prior_think="always",
            completion_fn=two_round_model,
        )
        self.assertEqual(res["content"], "156")
        self.assertTrue(res["prior_think_dropped"])
        self.assertGreater(res["prior_think_chars_stripped"], 400)
        # Second round messages must keep tool_calls and tool observation, but strip prior reasoning & <think>
        r2 = seen_msgs[1]
        asst_r1 = [m for m in r2 if m.get("role") == "assistant"][0]
        tool_r1 = [m for m in r2 if m.get("role") == "tool"][0]
        self.assertNotIn("reasoning_content", asst_r1)
        self.assertNotIn("<think>", asst_r1.get("content") or "")
        self.assertEqual(asst_r1["tool_calls"][0]["id"], "call_m1")
        self.assertEqual(tool_r1["content"], "156")
        # Full audit transcript still retains original reasoning_content!
        orig_asst = [m for m in res["transcript"] if m.get("role") == "assistant"][0]
        self.assertIn("Verbose reasoning", orig_asst.get("reasoning_content", ""))

        # Case B: drop_prior_think="auto" with HTTP 400 context_length_exceeded retry
        attempts = 0
        retry_payloads: List[List[Dict[str, Any]]] = []

        def overflow_then_ok(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            nonlocal attempts
            attempts += 1
            retry_payloads.append([dict(m) for m in messages])
            if attempts == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "HUGE THINK " * 200,
                            "tool_calls": [{
                                "id": "call_m2",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": json.dumps({"expr": "2 + 2"})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 400, "total_tokens": 900},
                }
            # On attempt 2, simulate HTTP 400 if reasoning_content is still present
            if any(m.get("reasoning_content") for m in messages):
                raise RuntimeError("HTTP 400 from http://127.0.0.1:8000/v1/chat/completions: context_length_exceeded")
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "4"},
                }],
                "usage": {"prompt_tokens": 550, "completion_tokens": 5, "total_tokens": 555},
            }

        res_retry = run_with_omni_tools(
            messages=[{"role": "user", "content": "Compute 2 + 2"}],
            model="qwen38-27b",
            profile="core5_scoped_v3",
            backend=self.backend,
            drop_prior_think="auto",
            completion_fn=overflow_then_ok,
        )
        self.assertEqual(res_retry["content"], "4")
        self.assertTrue(res_retry["prior_think_dropped"])
        self.assertEqual(attempts, 3)  # round 1 + failed round 2 + retried stripped round 2

        # Case C: drop_prior_think="auto" with proactive max_model_len threshold
        auto_seen: List[List[Dict[str, Any]]] = []

        def proactive_model(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            auto_seen.append([dict(m) for m in messages])
            if len(auto_seen) == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Long reasoning " * 100,
                            "tool_calls": [{
                                "id": "call_m3",
                                "type": "function",
                                "function": {"name": "omni_math", "arguments": json.dumps({"expr": "3 * 3"})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 7000, "completion_tokens": 500, "total_tokens": 7500},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "9"},
                }],
                "usage": {"prompt_tokens": 6500, "completion_tokens": 5, "total_tokens": 6505},
            }

        res_pro = run_with_omni_tools(
            messages=[{"role": "user", "content": "Compute 3 * 3"}],
            model="qwen38-27b",
            profile="core5_scoped_v3",
            backend=self.backend,
            drop_prior_think="auto",
            max_model_len=8192,
            max_tokens=1024,
            completion_fn=proactive_model,
        )
        self.assertEqual(res_pro["content"], "9")
        self.assertTrue(res_pro["prior_think_dropped"])
        self.assertFalse(any(m.get("reasoning_content") for m in auto_seen[1]))

    def test_12_zero_flag_auto_discovery(self) -> None:
        """Zero-flag auto-discovery resolves installed prefix layout and env overrides cleanly."""
        import tempfile
        from radiance_coproc_mcp.coproc_backend import (
            discover_cli_bin,
            discover_kb_path,
            discover_skillpacks_dir,
        )

        with tempfile.TemporaryDirectory() as td:
            prefix = Path(td) / "opt" / "radiance"
            pkg_dir = prefix / "share" / "radiance" / "radiance_coproc_mcp"
            bin_dir = prefix / "bin"
            kb_dir = prefix / "share" / "radiance" / "coproc_kb" / "en"
            sp_dir = prefix / "share" / "radiance" / "skillpacks" / "rust"
            pkg_dir.mkdir(parents=True)
            bin_dir.mkdir(parents=True)
            kb_dir.mkdir(parents=True)
            sp_dir.mkdir(parents=True)

            cli = bin_dir / "cos_exec_cli"
            cli.write_text("#!/bin/sh\n", encoding="utf-8")
            cli.chmod(0o755)
            (kb_dir / "sample.jsonl").write_text('{"id":"x","title":"x","body":"x"}\n', encoding="utf-8")
            (sp_dir / "manifest.json").write_text('{"id":"rust"}\n', encoding="utf-8")

            empty_env: Dict[str, str] = {}
            found_cli = discover_cli_bin(pkg_dir=pkg_dir, env=empty_env)
            found_kb = discover_kb_path(pkg_dir=pkg_dir, cli_bin=found_cli, env=empty_env)
            found_sp = discover_skillpacks_dir(pkg_dir=pkg_dir, cli_bin=found_cli, env=empty_env)

            self.assertEqual(found_cli, cli)
            self.assertEqual(found_kb, prefix / "share" / "radiance" / "coproc_kb")
            self.assertEqual(found_sp, prefix / "share" / "radiance" / "skillpacks")

            # Explicit env override wins
            env_ovr = {"RADIANCE_KB_PATH": str(Path(td) / "custom_kb")}
            self.assertEqual(discover_kb_path(pkg_dir=pkg_dir, cli_bin=found_cli, env=env_ovr), Path(td) / "custom_kb")

    def test_13_mcp_write_message_survives_lone_surrogates(self) -> None:
        """Lone UTF-16 surrogates in JSON-RPC id/params must never crash _write_message."""
        import io
        from radiance_coproc_mcp.mcp_server import McpStdioServer, _write_message

        srv = McpStdioServer(self.backend, profile="core")
        msg = json.loads('{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}')
        resp = srv.handle_message(msg)
        self.assertIsNotNone(resp)
        buf = io.BytesIO()
        _write_message(buf, resp, "ndjson")
        decoded = json.loads(buf.getvalue().decode("utf-8"))
        self.assertEqual(decoded["id"], "\ud800")
        self.assertEqual(decoded["result"], {})


class TestKb5BundleUxUpgrades(unittest.TestCase):
    """Tests for v3.0.0 5-bundle KB layout, --no-kb, --disable-packs, --enable-packs, custom drop-in packs, & multilingual hint."""

    def test_01_multilingual_hint_present_in_mcp_and_v3_schemas(self) -> None:
        from radiance_coproc_mcp.coproc_backend import TOOL_SPECS
        from radiance_coproc_mcp.openai_tool_loop import CORE5_SCOPED_V3_DESCRIPTIONS

        hint_phrase = "Built-in packs are indexed in English"
        jurisdiction_phrase = "note country/jurisdiction on law or finance topics"

        mcp_kb = next(t for t in get_mcp_tools("core") if t["name"] == "omni_kb_search")
        self.assertIn(hint_phrase, mcp_kb["description"])
        self.assertIn(jurisdiction_phrase, mcp_kb["description"])
        self.assertIn(hint_phrase, TOOL_SPECS["omni_kb_search"]["description"])

        v3_tools = get_openai_tools("core5_scoped_v3")
        v3_kb = next(t for t in v3_tools if t["function"]["name"] == "omni_kb_search")
        self.assertIn(hint_phrase, v3_kb["function"]["description"])
        self.assertIn(jurisdiction_phrase, v3_kb["function"]["description"])
        self.assertIn(hint_phrase, CORE5_SCOPED_V3_DESCRIPTIONS["omni_kb_search"])

    def test_02_no_kb_cli_and_env_hides_kb_tools_and_keeps_math_lua_active(self) -> None:
        import tempfile
        import time
        from radiance_coproc_mcp.coproc_backend import parse_kb_enabled
        from radiance_coproc_mcp.mcp_server import McpStdioServer

        self.assertFalse(parse_kb_enabled(cli_no_kb=True, env={}))
        self.assertFalse(parse_kb_enabled(cli_no_kb=False, env={"RADIANCE_KB_ENABLED": "0"}))
        self.assertFalse(parse_kb_enabled(cli_no_kb=False, env={"RADIANCE_KB_ENABLED": "false"}))
        self.assertTrue(parse_kb_enabled(cli_no_kb=False, env={"RADIANCE_KB_ENABLED": "1"}))

        # OpenAI tool routing omits KB tools while preserving math/sym/lua
        oai_no_kb = get_openai_tools("core5_scoped_v3", kb_enabled=False)
        oai_names = [t["function"]["name"] for t in oai_no_kb]
        self.assertEqual(oai_names, ["omni_math", "omni_sym", "omni_lua"])
        routing = resolve_tool_routing(None, profile="core", kb_enabled=False)
        self.assertNotIn("omni_kb_search", routing["active_omni_names"])
        self.assertNotIn("omni_kb_get", routing["active_omni_names"])
        self.assertIn("omni_math", routing["active_omni_names"])
        self.assertIn("omni_lua", routing["active_omni_names"])

        # Live backend with kb_enabled=False succeeds with non-existent KB path (0 ms KB load!)
        with tempfile.TemporaryDirectory() as td:
            missing_kb = Path(td) / "does_not_exist_kb"
            missing_sp = Path(td) / "does_not_exist_sp"
            t0 = time.perf_counter()
            with CoprocBackend(
                cli_bin=DEFAULT_CLI_BIN,
                kb_path=missing_kb,
                skillpacks_dir=missing_sp,
                kb_enabled=False,
                eager_start=True,
            ) as b:
                startup_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(startup_ms, 2000.0)
                srv = McpStdioServer(b, profile="all")
                listed = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                assert listed is not None
                names = [t["name"] for t in listed["result"]["tools"]]
                self.assertNotIn("omni_kb_search", names)
                self.assertNotIn("omni_kb_get", names)
                self.assertNotIn("omni_kb_list_packs", names)
                self.assertIn("omni_math", names)
                self.assertIn("omni_sym", names)
                self.assertIn("omni_lua", names)

                # Direct KB call is cleanly rejected
                with self.assertRaises(CoprocValidationError):
                    b.call_tool("omni_kb_search", {"query": "rust"})
                self.assertEqual(b.list_skillpacks(), [])

                # Math, sym, lua remain 100% functional
                r_m = b.call_tool("omni_math", {"expr": "2^20 + 7"})
                self.assertTrue(r_m["ok"])
                self.assertIn("1048583", r_m["text"])
                r_l = b.call_tool("omni_lua", {"code": "return 6 * 7"})
                self.assertTrue(r_l["ok"])
                self.assertIn("42", r_l["text"])

        # End-to-end MCP subprocess with RADIANCE_KB_ENABLED=0 env
        env = dict(os.environ)
        env["RADIANCE_KB_ENABLED"] = "0"
        proc = subprocess.Popen(
            [sys.executable, str(MCP_SERVER_SCRIPT), "--profile", "core"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            preexec_fn=_disable_coredumps if os.name == "posix" else None,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n')
            proc.stdin.flush()
            line = proc.stdout.readline()
            resp = json.loads(line.decode("utf-8"))
            names = [t["name"] for t in resp["result"]["tools"]]
            self.assertNotIn("omni_kb_search", names)
            self.assertNotIn("omni_kb_get", names)
            self.assertIn("omni_math", names)
            self.assertIn("omni_lua", names)
        finally:
            proc.stdin.close() if proc.stdin else None
            proc.wait(timeout=5)
            proc.stdout.close() if proc.stdout else None
            proc.stderr.close() if proc.stderr else None

    def test_03_disable_world_ref_disable_medicine_region_us_and_enable_custom_pack(self) -> None:
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kb_dir = root / "coproc_kb"
            kb_en = kb_dir / "en"
            sp_dir = root / "skillpacks"
            kb_en.mkdir(parents=True)
            sp_dir.mkdir(parents=True)

            # Build a realistic miniature 5-bundle layout + bundle_manifest.json + custom drop-in pack
            for sp_id, bname, pfxs in [
                ("rust", "code", ["rustref:"]),
                ("culinary", "world_ref", ["culinary:"]),
                ("history-world", "world_ref", ["hist:"]),
                ("medicine-pathology-pharmacology-imaging-primary", "science_med", ["pharmtox:"]),
                ("physics-advanced-condensed-nuclear-plasma-primary", "science_med", ["pdgpart:"]),
                ("chemistry-inorganic-analytical-cheme-primary", "science_med", ["inorgchem:"]),
            ]:
                d = sp_dir / sp_id
                d.mkdir(parents=True)
                (d / "manifest.json").write_text(
                    json.dumps({"id": sp_id, "semver": "1.0.0", "bundle": bname, "title": sp_id, "kb_doc_prefixes": pfxs}),
                    encoding="utf-8",
                )
                (d / "primer.md").write_text(f"Primer for {sp_id}.\n", encoding="utf-8")

            (sp_dir / "bundle_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "layout": "5-bundle",
                        "bundles": [
                            {"id": "code", "title": "Code", "doc_count": 1, "source_packs": ["p1a_languages_stdlibs_primary"], "skillpacks": ["rust"]},
                            {"id": "science_med", "title": "Science & Med", "doc_count": 3, "source_packs": ["s2b_medicine_pathology_pharmacology_imaging", "s1a_physics_advanced_condensed_nuclear_plasma", "s2a_chemistry_inorganic_analytical_cheme"], "skillpacks": ["medicine-pathology-pharmacology-imaging-primary", "physics-advanced-condensed-nuclear-plasma-primary", "chemistry-inorganic-analytical-cheme-primary"]},
                            {"id": "world_ref", "title": "World Ref", "doc_count": 4, "source_packs": ["culinary", "history_world", "p7b_gov_law_blockchain_education_primary", "p3b_business_finance_legal_primary"], "skillpacks": ["culinary", "history-world"]},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            (kb_en / "code.jsonl").write_text(
                json.dumps({"id": "rustref:lifetime", "title": "Rust Lifetime", "pack": "p1a_languages_stdlibs_primary", "domain": "rust", "bundle": "code", "lang": "en", "region": "global", "body": "Rust borrow checker lifetime rules."}) + "\n",
                encoding="utf-8",
            )
            (kb_en / "science_med.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"id": "pharmtox:half_life", "title": "Drug Half Life", "pack": "s2b_medicine_pathology_pharmacology_imaging", "domain": "s2b_medicine_pathology_pharmacology_imaging", "bundle": "science_med", "lang": "en", "region": "global", "body": "Pharmacokinetic elimination half-life formula."}),
                        json.dumps({"id": "pdgpart:higgs", "title": "Higgs Boson", "pack": "s1a_physics_advanced_condensed_nuclear_plasma", "domain": "s1a_physics_advanced_condensed_nuclear_plasma", "bundle": "science_med", "lang": "en", "region": "global", "body": "Higgs scalar boson mass 125 GeV."}),
                        json.dumps({"id": "inorgchem:vsepr", "title": "VSEPR Geometry", "pack": "s2a_chemistry_inorganic_analytical_cheme", "domain": "s2a_chemistry_inorganic_analytical_cheme", "bundle": "science_med", "lang": "en", "region": "global", "body": "Valence shell electron pair repulsion geometry."}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (kb_en / "world_ref.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"id": "culinary:pie", "title": "Pie Crust Ratio", "pack": "culinary", "domain": "culinary", "bundle": "world_ref", "lang": "en", "region": "global", "body": "Flaky butter pie crust 3:2:1 ratio."}),
                        json.dumps({"id": "hist:code_of_hammurabi", "title": "Code of Hammurabi", "pack": "history_world", "domain": "history", "bundle": "world_ref", "lang": "en", "region": "global", "body": "Ancient Babylonian legal code."}),
                        json.dumps({"id": "publaw:hipaa:160", "title": "HIPAA Privacy Rule", "pack": "p7b_gov_law_blockchain_education_primary", "domain": "p7b_gov_law_blockchain_education_primary", "bundle": "world_ref", "lang": "en", "region": "US", "body": "US HIPAA healthcare privacy definitions."}),
                        json.dumps({"id": "finstd:gdpr:art6", "title": "GDPR Article 6", "pack": "p3b_business_finance_legal_primary", "domain": "p3b_business_finance_legal_primary", "bundle": "world_ref", "lang": "en", "region": "EU", "body": "EU GDPR lawful basis for data processing."}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # Cross-bundle link from code -> world_ref AND code -> science_med
            (kb_en / "global_crosspack.links.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"src": "rustref:lifetime", "dst": "culinary:pie", "rel": "related"}),
                        json.dumps({"src": "rustref:lifetime", "dst": "pdgpart:higgs", "rel": "related"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # Drop-in custom pack placed directly alongside the bundles (zero compile step!)
            (kb_dir / "my_custom_pack.jsonl").write_text(
                json.dumps({"id": "custom:widget42", "title": "Acme Widget Protocol", "body": "Custom internal widget handshake v42."}) + "\n",
                encoding="utf-8",
            )

            # A. --disable-packs world_ref hides all world_ref packs, blocks omni_kb_get, strips LINKS:
            with CoprocBackend(
                cli_bin=DEFAULT_CLI_BIN,
                kb_path=kb_dir,
                skillpacks_dir=sp_dir,
                disable_packs="world_ref",
            ) as b:
                lp = b.call_tool("omni_kb_list_packs", {})
                self.assertNotIn("culinary", lp["text"])
                self.assertNotIn("world_ref", lp["text"])
                self.assertIn("rust", lp["text"])

                g_dis = b.call_tool("omni_kb_get", {"doc_id": "culinary:pie"})
                self.assertIn("NOT_FOUND", g_dis["text"])
                # Bare pack primer fallback for disabled pack MUST also fail cleanly
                g_bare = b.call_tool("omni_kb_get", {"doc_id": "culinary"})
                self.assertIn("NOT_FOUND", g_bare["text"])

                # Cross-bundle LINKS: to culinary:pie MUST be stripped while pdgpart:higgs survives!
                g_rust = b.call_tool("omni_kb_get", {"doc_id": "rustref:lifetime"})
                self.assertNotIn("culinary:pie", g_rust["text"])
                self.assertIn("pdgpart:higgs", g_rust["text"])

            # B. --disable-packs medicine hides ONLY medicine while keeping physics & chemistry
            with CoprocBackend(
                cli_bin=DEFAULT_CLI_BIN,
                kb_path=kb_dir,
                skillpacks_dir=sp_dir,
                disable_packs="medicine",
            ) as b:
                self.assertIn("NOT_FOUND", b.call_tool("omni_kb_get", {"doc_id": "pharmtox:half_life"})["text"])
                self.assertIn("Higgs Boson", b.call_tool("omni_kb_get", {"doc_id": "pdgpart:higgs"})["text"])
                self.assertIn("VSEPR Geometry", b.call_tool("omni_kb_get", {"doc_id": "inorgchem:vsepr"})["text"])
                lp = b.call_tool("omni_kb_list_packs", {})
                self.assertNotIn("medicine-pathology-pharmacology-imaging-primary", lp["text"])
                self.assertIn("physics-advanced-condensed-nuclear-plasma-primary", lp["text"])

            # C. --disable-packs region:US hides US docs while keeping EU and global docs
            with CoprocBackend(
                cli_bin=DEFAULT_CLI_BIN,
                kb_path=kb_dir,
                skillpacks_dir=sp_dir,
                disable_packs="region:US",
            ) as b:
                self.assertIn("NOT_FOUND", b.call_tool("omni_kb_get", {"doc_id": "publaw:hipaa:160"})["text"])
                self.assertIn("GDPR Article 6", b.call_tool("omni_kb_get", {"doc_id": "finstd:gdpr:art6"})["text"])

            # D. --enable-packs code,my_custom_pack serves ONLY code + drop-in custom pack (NO world_ref/science_med leak!)
            with CoprocBackend(
                cli_bin=DEFAULT_CLI_BIN,
                kb_path=kb_dir,
                skillpacks_dir=sp_dir,
                enable_packs="code,my_custom_pack",
            ) as b:
                self.assertIn("Rust Lifetime", b.call_tool("omni_kb_get", {"doc_id": "rustref:lifetime"})["text"])
                r_custom = b.call_tool("omni_kb_search", {"query": "Acme Widget handshake v42"})
                self.assertIn("custom:widget42", r_custom["text"])
                self.assertIn("NOT_FOUND", b.call_tool("omni_kb_get", {"doc_id": "hist:code_of_hammurabi"})["text"])
                self.assertIn("NOT_FOUND", b.call_tool("omni_kb_get", {"doc_id": "pdgpart:higgs"})["text"])
                lp = b.call_tool("omni_kb_list_packs", {})
                self.assertIn("my_custom_pack", lp["text"])
                self.assertIn("rust", lp["text"])
                self.assertNotIn("culinary", lp["text"])

    def test_04_five_bundle_consolidation_parity(self) -> None:
        """Verify compiled 5-bundle KB layout (if active) or bundle_manifest.json parity."""
        bm_path = DEFAULT_SKILLPACKS_DIR / "bundle_manifest.json"
        if not bm_path.is_file():
            self.skipTest("Running against modular authoring source layout (no bundle_manifest.json)")
        bm = json.loads(bm_path.read_text(encoding="utf-8"))
        self.assertEqual(bm["layout"], "5-bundle")
        self.assertEqual(bm["total_docs"], 38406)
        self.assertEqual(bm["total_edges"], 84814)
        self.assertEqual(bm["kb_file_count"], 11)
        bundle_ids = [b["id"] for b in bm["bundles"]]
        self.assertEqual(bundle_ids, ["code", "cloud_infra", "db_security", "science_med", "world_ref"])
        # Verify zero collisions & every doc has bundle/pack/lang/region across the 5 bundles
        seen_ids: set[str] = set()
        for bid in bundle_ids:
            p = DEFAULT_KB_PATH / "en" / f"{bid}.jsonl"
            self.assertTrue(p.is_file(), f"Missing compiled bundle file {p}")
            with p.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    obj = json.loads(ln)
                    did = obj["id"]
                    self.assertNotIn(did, seen_ids)
                    seen_ids.add(did)
                    self.assertEqual(obj.get("bundle"), bid)
                    self.assertTrue(obj.get("pack"))
                    self.assertTrue(obj.get("lang"))
                    self.assertIn(obj.get("region"), ("US", "EU", "global"))
        self.assertEqual(len(seen_ids), 38406)
        # Verify 0 dangling edges and 0 self-links across all 6 link files
        edge_count = 0
        for lf in sorted((DEFAULT_KB_PATH / "en").glob("*.links.jsonl")):
            with lf.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    obj = json.loads(ln)
                    self.assertNotEqual(obj["src"], obj["dst"])
                    self.assertIn(obj["src"], seen_ids)
                    self.assertIn(obj["dst"], seen_ids)
                    edge_count += 1
        self.assertEqual(edge_count, 84814)


class TestV300ReleasePolish(unittest.TestCase):
    """Verify v3.0.0 release polish: omitted temperature preservation, client_tools contract skip, & skip clauses."""

    def test_01_chat_completions_omits_temperature_by_default_and_forwards_explicit_zero(self) -> None:
        import http.server
        import socketserver
        import threading
        from radiance_coproc_mcp.openai_tool_loop import chat_completions_request

        received_payloads: List[Dict[str, Any]] = []

        class MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                received_payloads.append(body)
                resp = json.dumps({
                    "id": "mock-1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        srv = _Srv(("127.0.0.1", 0), MockUpstream)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/v1"
            # 1. Default omitted temperature -> NOT present in JSON payload
            chat_completions_request(url, "m", [{"role": "user", "content": "hi"}])
            self.assertNotIn("temperature", received_payloads[-1])
            # 2. Explicit temperature=0.0 -> forwarded verbatim as 0.0
            chat_completions_request(url, "m", [{"role": "user", "content": "hi"}], temperature=0.0)
            self.assertIn("temperature", received_payloads[-1])
            self.assertEqual(received_payloads[-1]["temperature"], 0.0)
            # 3. Explicit temperature=0.6 -> forwarded verbatim as 0.6
            chat_completions_request(url, "m", [{"role": "user", "content": "hi"}], temperature=0.6)
            self.assertEqual(received_payloads[-1]["temperature"], 0.6)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_02_proxy_preserves_omitted_temperature_and_forwards_explicit_zero(self) -> None:
        import http.server
        import socketserver
        import threading
        import urllib.request
        from radiance_coproc_mcp.omni_tool_proxy import BackendPool, ThreadingHTTPServer, make_handler

        upstream_payloads: List[Dict[str, Any]] = []

        class MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                upstream_payloads.append(body)
                resp = json.dumps({
                    "id": "mock-up",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "DONE"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        up_srv = _Srv(("127.0.0.1", 0), MockUpstream)
        up_port = up_srv.server_address[1]
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()

        pool = BackendPool(1, cli_bin=DEFAULT_CLI_BIN, kb_path=DEFAULT_KB_PATH, skillpacks_dir=DEFAULT_SKILLPACKS_DIR, kb_enabled=False)
        handler_cls = make_handler(
            upstream=f"http://127.0.0.1:{up_port}",
            mode="omni_5_scoped_v3",
            pool=pool,
            telemetry_path=None,
            max_tool_rounds=4,
            timeout_s=30.0,
            arm_label="test_temp",
            suite_label="",
            kb_enabled=False,
        )
        proxy_srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        proxy_port = proxy_srv.server_address[1]
        threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()

        def _post(body: Dict[str, Any]) -> Dict[str, Any]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15.0) as r:
                return json.loads(r.read().decode("utf-8"))

        try:
            # 1. Omitted temperature -> omitted upstream!
            _post({"model": "test", "messages": [{"role": "user", "content": "hi"}], "seed": 42})
            self.assertNotIn("temperature", upstream_payloads[-1])
            self.assertEqual(upstream_payloads[-1].get("seed"), 42)
            # 2. Explicit temperature=0.0 -> forwarded verbatim as 0.0!
            _post({"model": "test", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "top_k": 20})
            self.assertIn("temperature", upstream_payloads[-1])
            self.assertEqual(upstream_payloads[-1]["temperature"], 0.0)
            self.assertEqual(upstream_payloads[-1].get("top_k"), 20)
        finally:
            proxy_srv.shutdown()
            proxy_srv.server_close()
            pool.close()
            up_srv.shutdown()
            up_srv.server_close()

    def test_03_client_tools_skips_v3_system_contract_and_skip_clauses_present(self) -> None:
        from radiance_coproc_mcp.coproc_backend import TOOL_SPECS
        from radiance_coproc_mcp.openai_tool_loop import (
            CORE5_SCOPED_V3_DESCRIPTIONS,
            CORE5_SCOPED_V3_SYSTEM_CONTRACT,
        )

        kb_skip = "general history, politics, everyday knowledge, or self-contained formatting/text-transformation tasks"
        lua_skip = "Do NOT call for creative writing or pure formatting/word/letter-count style constraints"
        self.assertIn(kb_skip, CORE5_SCOPED_V3_DESCRIPTIONS["omni_kb_search"])
        self.assertIn(kb_skip, TOOL_SPECS["omni_kb_search"]["description"])
        self.assertIn(lua_skip, CORE5_SCOPED_V3_DESCRIPTIONS["omni_lua"])
        self.assertIn(lua_skip, TOOL_SPECS["omni_lua"]["description"])

        captured_with_client: List[Dict[str, Any]] = []
        captured_without_client: List[Dict[str, Any]] = []

        def fake_with(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            captured_with_client.extend(messages)
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

        def fake_without(messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            captured_without_client.extend(messages)
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}

        client_tool = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }]
        with CoprocBackend(cli_bin=DEFAULT_CLI_BIN, kb_enabled=False) as backend:
            run_with_omni_tools(
                messages=[{"role": "user", "content": "Weather in NYC?"}],
                model="test-model",
                profile="core5_scoped_v3",
                backend=backend,
                client_tools=client_tool,
                completion_fn=fake_with,
                kb_enabled=False,
            )
            self.assertEqual(len(captured_with_client), 1)
            self.assertEqual(captured_with_client[0]["role"], "user")
            self.assertNotIn(CORE5_SCOPED_V3_SYSTEM_CONTRACT, json.dumps(captured_with_client))

            run_with_omni_tools(
                messages=[{"role": "user", "content": "Hello"}],
                model="test-model",
                profile="core5_scoped_v3",
                backend=backend,
                client_tools=None,
                completion_fn=fake_without,
                kb_enabled=False,
            )
            self.assertEqual(captured_without_client[0]["role"], "system")
            self.assertEqual(captured_without_client[0]["content"], CORE5_SCOPED_V3_SYSTEM_CONTRACT)


def main() -> int:
    _disable_coredumps()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    core_mcp = estimate_schema_tokens(get_mcp_tools("core"))
    all_mcp = estimate_schema_tokens(get_mcp_tools("all"))
    core_oai = estimate_schema_tokens(get_openai_tools("core"))
    all_oai = estimate_schema_tokens(get_openai_tools("all"))
    print("\n=== Schema Token Budget Summary ===")
    print(f"MCP    core (6 tools): {core_mcp['json_bytes']} bytes (~{core_mcp['est_tokens']} tok)")
    print(f"MCP    all  (9 tools): {all_mcp['json_bytes']} bytes (~{all_mcp['est_tokens']} tok)")
    print(f"OpenAI core (6 tools): {core_oai['json_bytes']} bytes (~{core_oai['est_tokens']} tok)")
    print(f"OpenAI all  (9 tools): {all_oai['json_bytes']} bytes (~{all_oai['est_tokens']} tok)")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
