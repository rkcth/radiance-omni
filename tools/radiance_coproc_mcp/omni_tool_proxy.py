#!/usr/bin/env python3
"""omni_tool_proxy.py — Local OpenAI-compatible `/v1/chat/completions` proxy wrapping
`openai_tool_loop.run_with_omni_tools()` for zero-config serving and A/B evaluation.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))

Supports:
  - `mode=passthrough`: forwards directly to upstream Radiance server while logging
    exact per-request wall-clock, token, cache, coproc-tag, and S0/phantom-XML telemetry.
  - `mode=omni_5`: exposes the 5 core `omni_*` tools (`omni_kb_search`, `omni_kb_get`,
    `omni_math`, `omni_sym`, `omni_lua` — omitting `omni_verify`).
  - `mode=omni_6`: exposes all 6 core `omni_*` tools (including `omni_verify`).

Strictly enforces:
  - Cumulative completion-token budget across all tool rounds (`sum(ctok) <= max_tokens`).
  - Client/local tool override (`yield_on_client_tools=True`; client tools ALWAYS win
    on clash and are returned directly in `choices[0].message.tool_calls`).
  - Pass-through of `X-Radiance-Skillpacks` header and optional `seed`/`top_p` fields.
  - Thread-safe warm `CoprocBackend` worker pool for concurrent suites (`c=8`).
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import queue
import re
import resource
import socketserver
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coproc_backend import (  # type: ignore[import-not-found]
    DEFAULT_CLI_BIN,
    DEFAULT_KB_PATH,
    DEFAULT_SKILLPACKS_DIR,
    CoprocBackend,
    parse_kb_enabled,
)
from openai_tool_loop import (  # type: ignore[import-not-found]
    chat_completions_request,
    run_with_omni_tools,
)

S0_COPROC_LEAK_RE = re.compile(
    r"</?(?:kb|math|verify|lua|sym|text|music|cas|store|recall)(?:_out)?\b[^>]*>",
    re.IGNORECASE,
)
PHANTOM_XML_LEAK_RE = re.compile(
    r"</?(?:tool_call|tool\.|tool-|tool:|toolCall|toolcall|function[._\-\s:=CcbN]|function>|/function|invoke|antml:)",
    re.IGNORECASE,
)


def _split_think(msg: Dict[str, Any]) -> tuple[str, str]:
    rc = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    if not rc and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>\s*(.*)", content, re.DOTALL)
        if m:
            rc = m.group(1)
            content = m.group(2)
    return rc, content


class BackendPool:
    """Bounded pool of warm persistent `CoprocBackend` instances for concurrent evals."""

    def __init__(
        self,
        size: int,
        cli_bin: str | Path,
        kb_path: str | Path,
        skillpacks_dir: str | Path,
        *,
        legacy_ergonomics: bool = False,
        kb_enabled: Optional[bool] = None,
        enable_packs: Optional[str] = None,
        disable_packs: Optional[str] = None,
    ) -> None:
        self._q: "queue.Queue[CoprocBackend]" = queue.Queue()
        self._all: List[CoprocBackend] = []
        for _ in range(max(1, size)):
            b = CoprocBackend(
                cli_bin=cli_bin,
                kb_path=kb_path,
                skillpacks_dir=skillpacks_dir,
                legacy_ergonomics=legacy_ergonomics,
                kb_enabled=kb_enabled,
                enable_packs=enable_packs,
                disable_packs=disable_packs,
            )
            self._all.append(b)
            self._q.put(b)

    def acquire(self) -> CoprocBackend:
        return self._q.get()

    def release(self, b: CoprocBackend) -> None:
        self._q.put(b)

    def close(self) -> None:
        for b in self._all:
            try:
                b.close()
            except Exception:
                pass


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(
    *,
    upstream: str,
    mode: str,
    pool: Optional[BackendPool],
    telemetry_path: Optional[Path],
    max_tool_rounds: int,
    timeout_s: float,
    arm_label: str,
    suite_label: str,
    legacy_loop_compat: bool = False,
    drop_prior_think: str = "auto",
    max_model_len: Optional[int] = None,
    kb_enabled: bool = True,
) -> type[http.server.BaseHTTPRequestHandler]:
    log_lock = threading.Lock()
    state = {"suite": suite_label}

    def _append_telemetry(rec: Dict[str, Any]) -> None:
        if telemetry_path is None:
            return
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with log_lock:
            with telemetry_path.open("a", encoding="utf-8") as f:
                f.write(line)

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            try:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            except UnicodeEncodeError:
                raw = json.dumps(obj, ensure_ascii=True).encode("ascii")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/v1/models") or self.path == "/health":
                try:
                    with urllib.request.urlopen(upstream.rstrip("/") + self.path, timeout=30.0) as r:
                        data = r.read()
                        self.send_response(r.status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                except Exception as exc:
                    self._send_json(502, {"error": str(exc)})
                return
            self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:
            if self.path == "/_admin/set_suite":
                try:
                    clen = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
                    with log_lock:
                        state["suite"] = str(body.get("suite") or "")
                    self._send_json(200, {"ok": True, "suite": state["suite"]})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send_json(404, {"error": f"Unsupported POST path {self.path}"})
                return

            try:
                clen = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
                req_json = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Bad JSON request: {exc}"})
                return

            extra_headers: Dict[str, str] = {}
            sp_hdr = self.headers.get("X-Radiance-Skillpacks")
            if sp_hdr:
                extra_headers["X-Radiance-Skillpacks"] = sp_hdr
            suite_hdr = self.headers.get("X-Omni-Suite") or state["suite"]

            messages = req_json.get("messages") or []
            model = req_json.get("model") or "default"
            raw_temp = req_json.get("temperature")
            temperature = None if raw_temp is None else float(raw_temp)
            max_tokens = req_json.get("max_tokens")
            client_tools = req_json.get("tools") or None
            tool_choice = req_json.get("tool_choice")

            extra_body: Dict[str, Any] = {}
            for k in (
                "seed",
                "top_p",
                "top_k",
                "min_p",
                "skillpacks",
                "coproc",
                "presence_penalty",
                "frequency_penalty",
                "repetition_penalty",
                "preserve_thinking",
                "stop",
                "chat_template_kwargs",
            ):
                if k in req_json and req_json[k] is not None:
                    extra_body[k] = req_json[k]

            t0 = time.perf_counter()

            if mode == "passthrough":
                try:
                    resp = chat_completions_request(
                        base_url=upstream,
                        model=model,
                        messages=messages,
                        tools=client_tools,
                        tool_choice=tool_choice,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=timeout_s,
                        extra_body=extra_body or None,
                        extra_headers=extra_headers or None,
                    )
                except Exception as exc:
                    self._send_json(502, {"error": str(exc)})
                    return

                lat_s = round(time.perf_counter() - t0, 4)
                ch = (resp.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                rc, content = _split_think(msg)
                usage = resp.get("usage") or {}
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                pdet = usage.get("prompt_tokens_details") or {}
                cached_ptok = int(pdet.get("cached_tokens") or usage.get("cached_tokens") or 0)
                rc_clean = re.sub(r"<[a-z]+_out\b[^>]*>.*?</[a-z]+_out>", "", rc, flags=re.DOTALL)
                coproc_tags = re.findall(
                    r"<(kb|math|verify|lua|sym|text|music|cas|store|recall)>.*?</\1>",
                    rc_clean,
                    flags=re.DOTALL,
                )
                s0_leak = bool(S0_COPROC_LEAK_RE.search(content))
                phantom_leak = bool(PHANTOM_XML_LEAK_RE.search(content)) and not bool(client_tools)
                _append_telemetry(
                    {
                        "ts": round(time.time(), 3),
                        "arm": arm_label,
                        "mode": mode,
                        "suite": suite_hdr,
                        "mounted_skillpacks": sp_hdr or "",
                        "has_client_tools": bool(client_tools),
                        "lat_s": lat_s,
                        "tool_exec_s": 0.0,
                        "rounds": 1,
                        "tool_rounds": 0,
                        "prompt_tokens": ptok,
                        "cached_prompt_tokens": cached_ptok,
                        "fresh_prompt_tokens": max(0, ptok - cached_ptok),
                        "completion_tokens": ctok,
                        "finish_reason": ch.get("finish_reason"),
                        "tool_calls_total": len(coproc_tags),
                        "tool_call_counts": {t: coproc_tags.count(t) for t in set(coproc_tags)},
                        "client_tool_calls": len(msg.get("tool_calls") or []),
                        "s0_leak": s0_leak,
                        "phantom_xml_leak": phantom_leak,
                        "error_count": 0,
                    }
                )
                self._send_json(200, resp)
                return

            # omni_5, omni_5_scoped, omni_5_scoped_v2, omni_5_scoped_v3, or omni_6 mode
            assert pool is not None
            if mode == "omni_5_scoped":
                tool_profile = "core5_scoped"
                domain_overrides = None
            elif mode == "omni_5_scoped_v2":
                tool_profile = "core5_scoped_v2"
                domain_overrides = None
            elif mode == "omni_5_scoped_v3":
                tool_profile = "core5_scoped_v3"
                domain_overrides = None
            elif mode == "omni_5":
                tool_profile = "core"
                domain_overrides = ["verify"]
            else:
                tool_profile = "core"
                domain_overrides = None
            backend = pool.acquire()
            try:
                res = run_with_omni_tools(
                    messages=messages,
                    model=model,
                    base_url=upstream,
                    profile=tool_profile,
                    backend=backend,
                    client_tools=client_tools,
                    yield_on_client_tools=True,
                    domain_overrides=domain_overrides,
                    max_tool_rounds=max_tool_rounds,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout_s,
                    tool_choice=tool_choice,
                    extra_body=extra_body or None,
                    extra_headers=extra_headers or None,
                    legacy_loop_compat=legacy_loop_compat,
                    drop_prior_think=drop_prior_think,
                    max_model_len=max_model_len,
                    kb_enabled=kb_enabled,
                )
            except Exception as exc:
                self._send_json(502, {"error": str(exc)})
                return
            finally:
                pool.release(backend)

            content = res.get("content") or ""
            pending_client = res.get("pending_client_tool_calls") or []
            out_finish = "tool_calls" if pending_client else (res.get("finish_reason") or "stop")

            # Preserve concatenated reasoning across rounds cleanly for diagnostics
            rc_parts: List[str] = []
            for m in res.get("transcript") or []:
                if m.get("role") == "assistant" and m.get("reasoning_content"):
                    rc_parts.append(str(m["reasoning_content"]))
            rc_joined = "\n---\n".join(rc_parts) if rc_parts else (res.get("reasoning_content") or "")

            s0_leak = bool(S0_COPROC_LEAK_RE.search(content))
            phantom_leak = bool(PHANTOM_XML_LEAK_RE.search(content)) and not bool(client_tools)

            _append_telemetry(
                {
                    "ts": round(time.time(), 3),
                    "arm": arm_label,
                    "mode": mode,
                    "suite": suite_hdr,
                    "mounted_skillpacks": sp_hdr or "",
                    "has_client_tools": bool(client_tools),
                    "lat_s": res["lat_s"],
                    "tool_exec_s": res["tool_exec_s"],
                    "rounds": res["rounds"],
                    "tool_rounds": res["tool_rounds"],
                    "prompt_tokens": res["prompt_tokens"],
                    "cached_prompt_tokens": res["cached_prompt_tokens"],
                    "fresh_prompt_tokens": res["fresh_prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "finish_reason": out_finish,
                    "tool_calls_total": res["tool_calls_total"],
                    "tool_call_counts": res["tool_call_counts"],
                    "client_tool_calls": len(pending_client),
                    "overridden_omni_tools": res["overridden_omni_tools"],
                    "schema_est_tokens": (res.get("schema_tokens") or {}).get("est_tokens", 0),
                    "s0_leak": s0_leak,
                    "phantom_xml_leak": phantom_leak,
                    "error_count": res["error_count"],
                }
            )

            out_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content,
            }
            if rc_joined:
                out_msg["reasoning_content"] = rc_joined
            if pending_client:
                out_msg["tool_calls"] = pending_client

            oai_resp = {
                "id": f"omni-proxy-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": out_msg,
                        "finish_reason": out_finish,
                    }
                ],
                "usage": {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["total_tokens"],
                    "prompt_tokens_details": {
                        "cached_tokens": res["cached_prompt_tokens"],
                    },
                },
                "x_omni_telemetry": {
                    "mode": mode,
                    "rounds": res["rounds"],
                    "tool_rounds": res["tool_rounds"],
                    "tool_calls_total": res["tool_calls_total"],
                    "tool_call_counts": res["tool_call_counts"],
                    "tool_exec_s": res["tool_exec_s"],
                    "overridden_omni_tools": res["overridden_omni_tools"],
                    "eos_think_recoveries": res.get("eos_think_recoveries", 0),
                    "prior_think_dropped": res.get("prior_think_dropped", False),
                    "error_count": res["error_count"],
                },
            }
            self._send_json(200, oai_resp)

    return ProxyHandler


def main() -> int:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        prog="radiance-omni-proxy",
        description="Local OpenAI-compatible proxy attaching offline omni_* coprocessor tools.",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument(
        "--mode",
        choices=("passthrough", "omni_5", "omni_5_scoped", "omni_5_scoped_v2", "omni_5_scoped_v3", "omni_6"),
        default="omni_5",
    )
    ap.add_argument("--legacy-loop-compat", action="store_true", default=False)
    ap.add_argument(
        "--drop-prior-think",
        choices=("auto", "always", "never"),
        default="auto",
        help="Strip stale <think>/reasoning_content from completed prior tool rounds (default: auto).",
    )
    ap.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional upstream context window (tokens) to proactively engage --drop-prior-think.",
    )
    ap.add_argument("--arm", default="unknown")
    ap.add_argument("--suite", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tool-rounds", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--cli-bin", default=str(DEFAULT_CLI_BIN))
    ap.add_argument("--kb-path", default=str(DEFAULT_KB_PATH))
    ap.add_argument("--skillpacks-dir", default=str(DEFAULT_SKILLPACKS_DIR))
    ap.add_argument(
        "--no-kb",
        action="store_true",
        default=False,
        help="Disable all KB tools and skip KB index loading (env: RADIANCE_KB_ENABLED=0).",
    )
    ap.add_argument(
        "--enable-packs",
        default=None,
        help="Comma-separated KB allowlist of bundles, pack IDs, custom packs, or region:<CODE> (env: RADIANCE_KB_ENABLE_PACKS).",
    )
    ap.add_argument(
        "--disable-packs",
        default=None,
        help="Comma-separated KB denylist of bundles, pack IDs, or region:<CODE> (env: RADIANCE_KB_DISABLE_PACKS).",
    )
    ap.add_argument("--telemetry-log", type=Path, default=None)
    args = ap.parse_args()

    eff_kb_enabled = parse_kb_enabled(args.no_kb)
    pool: Optional[BackendPool] = None
    if args.mode in ("omni_5", "omni_5_scoped", "omni_5_scoped_v2", "omni_5_scoped_v3", "omni_6"):
        pool = BackendPool(
            args.workers,
            args.cli_bin,
            args.kb_path,
            args.skillpacks_dir,
            legacy_ergonomics=args.legacy_loop_compat,
            kb_enabled=eff_kb_enabled,
            enable_packs=args.enable_packs,
            disable_packs=args.disable_packs,
        )

    handler = make_handler(
        upstream=args.upstream,
        mode=args.mode,
        pool=pool,
        telemetry_path=args.telemetry_log,
        max_tool_rounds=args.max_tool_rounds,
        timeout_s=args.timeout,
        arm_label=args.arm,
        suite_label=args.suite,
        legacy_loop_compat=args.legacy_loop_compat,
        drop_prior_think=args.drop_prior_think,
        max_model_len=args.max_model_len,
        kb_enabled=eff_kb_enabled,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[omni_tool_proxy] listening on http://{args.host}:{args.port} -> {args.upstream} "
        f"(mode={args.mode}, arm={args.arm}, workers={args.workers})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if pool is not None:
            pool.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
