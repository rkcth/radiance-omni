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
  - Cumulative completion-token budget across all tool rounds (`sum(ctok) <= max_tokens`)
    with remaining-budget final-answer synthesis guard (`--final-answer-reserve-tokens`,
    default `4096`; strips `omni_*` tools when remaining budget drops below reserve).
  - Strict default-on `client_tools_exclusive` mode (`--client-tools-exclusive`, default
    enabled; opt out via `--no-client-tools-exclusive`): whenever an incoming request
    declares any non-`omni_*` tool in `tools` or `functions`, performs a pure transparent
    pass-through with zero `omni_*` schemas, zero system-prompt mutation, and zero tool
    interception.
  - Both streaming (`stream: true`, SSE `text/event-stream`) and non-streaming responses:
    passthrough and `client_tools_exclusive` modes relay SSE live line-by-line, while
    multi-round `omni_*` mode completes internal tool rounds before emitting the final SSE
    `chat.completion.chunk` stream so internal tool calls never leak to clients.
  - Pass-through of `X-Radiance-Skillpacks` / `Authorization` headers and sampling fields.
  - Thread-safe warm `CoprocBackend` worker pool for concurrent suites (`c=8`).
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import json
import math
import os
import queue
import re
import resource
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from coproc_backend import (  # type: ignore[import-not-found]
        ALL_TOOL_NAMES,
        DEFAULT_CLI_BIN,
        DEFAULT_KB_PATH,
        DEFAULT_SKILLPACKS_DIR,
        CoprocBackend,
        parse_kb_enabled,
    )
    from openai_tool_loop import (  # type: ignore[import-not-found]
        DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
        UpstreamHttpError,
        _normalize_chat_url,
        run_with_omni_tools,
    )
else:
    from .coproc_backend import (
        ALL_TOOL_NAMES,
        DEFAULT_CLI_BIN,
        DEFAULT_KB_PATH,
        DEFAULT_SKILLPACKS_DIR,
        CoprocBackend,
        parse_kb_enabled,
    )
    from .openai_tool_loop import (
        DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
        UpstreamHttpError,
        _normalize_chat_url,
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

_BUILTIN_OMNI_TOOL_NAMES_LOWER = frozenset(name.lower() for name in ALL_TOOL_NAMES)
_MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024
_MAX_UPSTREAM_ERROR_BODY_BYTES = 1024 * 1024
_MAX_CHUNK_LINE_BYTES = 65536
_MAX_CHUNK_TRAILER_LINES = 64
_MAX_CHUNK_TRAILER_BYTES = 16384


def _is_omni_tool_name(name: Any) -> bool:
    return isinstance(name, str) and name.strip().lower() in _BUILTIN_OMNI_TOOL_NAMES_LOWER


def _has_non_omni_client_tools(req_json: Dict[str, Any]) -> bool:
    """Return True if the request declares ANY non-built-in tool in `tools` or legacy `functions`."""
    raw_tools = req_json.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        for entry in raw_tools:
            if not isinstance(entry, dict):
                return True
            fn = entry.get("function")
            name = fn.get("name") if isinstance(fn, dict) else entry.get("name")
            if not _is_omni_tool_name(name):
                return True
    raw_functions = req_json.get("functions")
    if isinstance(raw_functions, list) and raw_functions:
        for entry in raw_functions:
            if not isinstance(entry, dict):
                return True
            if not _is_omni_tool_name(entry.get("name")):
                return True
    return False


def _parse_optional_positive_int(val: Any, field_name: str) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{field_name} must be a positive integer or null")
    if isinstance(val, int):
        out = int(val)
    elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
        out = int(val)
    else:
        raise ValueError(f"{field_name} must be a positive integer or null")
    if out <= 0:
        raise ValueError(f"{field_name} must be > 0")
    return out


def _parse_optional_float(val: Any, field_name: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name} must be a finite number or null")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be a finite number or null")
    return out


def _dumps_json_utf8(obj: Any, *, compact: bool = False) -> bytes:
    """Encode JSON to UTF-8 bytes, falling back to ensure_ascii=True on lone surrogates."""
    seps = (",", ":") if compact else None
    try:
        return json.dumps(obj, ensure_ascii=False, separators=seps).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(obj, ensure_ascii=True, separators=seps).encode("ascii")


def _post_raw_json(
    upstream: str,
    payload: Dict[str, Any],
    *,
    timeout_s: float,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Forward a JSON chat-completions payload verbatim to upstream without mutation."""
    endpoint = _normalize_chat_url(upstream)
    body = _dumps_json_utf8(payload)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if extra_headers:
        for hk, hv in extra_headers.items():
            if hv is not None:
                headers[str(hk)] = str(hv)
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_bytes = b""
        ct = "application/json"
        retry_after: Optional[str] = None
        try:
            if exc.headers:
                ct = exc.headers.get("Content-Type") or ct
                retry_after = exc.headers.get("Retry-After")
            err_bytes = exc.read(_MAX_UPSTREAM_ERROR_BODY_BYTES)
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        if 400 <= exc.code < 500:
            raise UpstreamHttpError(exc.code, endpoint, ct, err_bytes, retry_after=retry_after) from exc
        err_preview = err_bytes.decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {err_preview}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error to {endpoint}: {exc.reason}") from exc
    return json.loads(raw)


def _encode_sse_event(obj: Any) -> bytes:
    return b"data: " + _dumps_json_utf8(obj, compact=True) + b"\n\n"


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
    final_answer_reserve_tokens: int = DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
    client_tools_exclusive: bool = True,
) -> type[http.server.BaseHTTPRequestHandler]:
    if isinstance(final_answer_reserve_tokens, bool) or int(final_answer_reserve_tokens) < 0:
        raise ValueError("final_answer_reserve_tokens must be a non-negative integer")
    eff_reserve_cfg = int(final_answer_reserve_tokens)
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
            raw = _dumps_json_utf8(obj)
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if self.close_connection:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
            except OSError:
                pass

        def _send_raw(
            self,
            code: int,
            content_type: str,
            raw: bytes,
            *,
            retry_after: Optional[str] = None,
        ) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type or "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if retry_after:
                    self.send_header("Retry-After", retry_after)
                if self.close_connection:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
            except OSError:
                pass

        def _read_request_body(self) -> tuple[bytes, Optional[int], Optional[str]]:
            """Read request body supporting both Content-Length and HTTP/1.1 Transfer-Encoding: chunked."""
            te_vals = [v.strip() for v in (self.headers.get_all("Transfer-Encoding") or []) if v.strip()]
            cl_vals = [v.strip() for v in (self.headers.get_all("Content-Length") or []) if v.strip()]

            if te_vals and cl_vals:
                self.close_connection = True
                return b"", 400, "Conflicting Transfer-Encoding and Content-Length headers"

            if te_vals:
                codings = [c.strip().lower() for val in te_vals for c in val.split(",") if c.strip()]
                if codings != ["chunked"]:
                    self.close_connection = True
                    return b"", 501, f"Unsupported Transfer-Encoding: {', '.join(te_vals)}"
                chunks: List[bytes] = []
                total = 0
                try:
                    while True:
                        size_line = self.rfile.readline(_MAX_CHUNK_LINE_BYTES)
                        if not size_line or not size_line.endswith(b"\n"):
                            raise ValueError("Missing or oversized chunk-size line")
                        size_str = size_line.split(b";", 1)[0].strip()
                        chunk_size = int(size_str, 16)
                        if chunk_size < 0:
                            raise ValueError("Negative chunk size")
                        if chunk_size == 0:
                            trailer_lines = 0
                            trailer_bytes = 0
                            while True:
                                trailer = self.rfile.readline(_MAX_CHUNK_LINE_BYTES)
                                if not trailer or not trailer.endswith(b"\n"):
                                    raise ValueError("Unterminated or oversized chunk trailer")
                                if trailer in (b"\r\n", b"\n"):
                                    break
                                trailer_lines += 1
                                trailer_bytes += len(trailer)
                                if trailer_lines > _MAX_CHUNK_TRAILER_LINES or trailer_bytes > _MAX_CHUNK_TRAILER_BYTES:
                                    raise ValueError("Chunk trailer limit exceeded")
                            break
                        total += chunk_size
                        if total > _MAX_REQUEST_BODY_BYTES:
                            self.close_connection = True
                            return b"", 413, "Request body too large"
                        data = self.rfile.read(chunk_size)
                        if len(data) != chunk_size:
                            raise ValueError("Incomplete chunk payload")
                        crlf = self.rfile.readline(4)
                        if crlf not in (b"\r\n", b"\n"):
                            raise ValueError("Missing chunk terminator")
                        chunks.append(data)
                except ValueError as exc:
                    self.close_connection = True
                    return b"", 400, f"Malformed chunked request body: {exc}"
                return b"".join(chunks), None, None

            if not cl_vals:
                return b"{}", None, None
            parsed_cls: List[int] = []
            for raw_cl in cl_vals:
                for part in raw_cl.split(","):
                    part = part.strip()
                    if not part:
                        continue
                    try:
                        val = int(part)
                        if val < 0:
                            raise ValueError("Negative Content-Length")
                        parsed_cls.append(val)
                    except ValueError as exc:
                        self.close_connection = True
                        return b"", 400, f"Invalid Content-Length: {exc}"
            if not parsed_cls or len(set(parsed_cls)) > 1:
                self.close_connection = True
                return b"", 400, "Conflicting Content-Length headers"
            clen = parsed_cls[0]
            if clen > _MAX_REQUEST_BODY_BYTES:
                self.close_connection = True
                return b"", 413, "Request body too large"
            if clen == 0:
                return b"{}", None, None
            body = self.rfile.read(clen)
            if len(body) != clen:
                self.close_connection = True
                return b"", 400, "Truncated request body"
            return body, None, None

        def _stream_passthrough(
            self,
            *,
            req_json: Dict[str, Any],
            extra_headers: Dict[str, str],
            suite_hdr: str,
            sp_hdr: Optional[str],
            has_client_tools: bool,
            client_tools_passthrough: bool,
            t0: float,
        ) -> None:
            endpoint = _normalize_chat_url(upstream)
            body = _dumps_json_utf8(req_json)
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            }
            for hk, hv in extra_headers.items():
                if hv is not None:
                    headers[str(hk)] = str(hv)
            up_req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                up_resp = urllib.request.urlopen(up_req, timeout=timeout_s)
            except urllib.error.HTTPError as exc:
                err_bytes = b""
                ct = "application/json"
                retry_after: Optional[str] = None
                try:
                    if exc.headers:
                        ct = exc.headers.get("Content-Type") or ct
                        retry_after = exc.headers.get("Retry-After")
                    err_bytes = exc.read(_MAX_UPSTREAM_ERROR_BODY_BYTES)
                except Exception:
                    pass
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass
                if 400 <= exc.code < 500:
                    self._send_raw(exc.code, ct, err_bytes, retry_after=retry_after)
                else:
                    err_preview = err_bytes.decode("utf-8", errors="replace")[:500]
                    self._send_json(502, {"error": f"HTTP {exc.code} from {endpoint}: {err_preview}"})
                return
            except UpstreamHttpError as exc:
                self._send_raw(exc.status, exc.content_type, exc.body, retry_after=exc.retry_after)
                return
            except Exception as exc:
                self._send_json(502, {"error": str(exc)})
                return

            content_parts: List[str] = []
            rc_parts: List[str] = []
            finish_reason: Optional[str] = None
            ptok = 0
            ctok = 0
            cached_ptok = 0
            saw_usage = False
            client_tc_indices: set[int] = set()
            client_tc_ids: set[str] = set()
            client_tc_fallback = 0
            stream_errors = 0

            try:
                ct = up_resp.headers.get("Content-Type") or "text/event-stream; charset=utf-8"
                self.close_connection = True
                try:
                    self.send_response(up_resp.status)
                    self.send_header("Content-Type", ct)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                except OSError:
                    return

                while True:
                    try:
                        line = up_resp.readline()
                    except (TimeoutError, http.client.HTTPException, OSError):
                        stream_errors += 1
                        break
                    if not line:
                        break
                    try:
                        self.wfile.write(line)
                        self.wfile.flush()
                    except OSError:
                        break

                    if line.startswith(b"data:"):
                        payload_bytes = line[5:].strip()
                        if not payload_bytes or payload_bytes == b"[DONE]":
                            continue
                        try:
                            chunk = json.loads(payload_bytes.decode("utf-8", errors="replace"))
                            if isinstance(chunk, dict):
                                usage = chunk.get("usage")
                                if isinstance(usage, dict):
                                    saw_usage = True
                                    ptok = int(usage.get("prompt_tokens") or ptok)
                                    ctok = int(usage.get("completion_tokens") or ctok)
                                    pdet = usage.get("prompt_tokens_details") or {}
                                    if isinstance(pdet, dict):
                                        cached_ptok = int(
                                            pdet.get("cached_tokens") or usage.get("cached_tokens") or cached_ptok
                                        )
                                choices = chunk.get("choices") or []
                                if choices and isinstance(choices[0], dict):
                                    c0 = choices[0]
                                    if c0.get("finish_reason") is not None:
                                        finish_reason = str(c0["finish_reason"])
                                    delta = c0.get("delta") or {}
                                    if isinstance(delta, dict):
                                        if isinstance(delta.get("content"), str):
                                            content_parts.append(delta["content"])
                                        if isinstance(delta.get("reasoning_content"), str):
                                            rc_parts.append(delta["reasoning_content"])
                                        if isinstance(delta.get("tool_calls"), list):
                                            for tc in delta["tool_calls"]:
                                                if not isinstance(tc, dict):
                                                    continue
                                                tc_idx = tc.get("index")
                                                if isinstance(tc_idx, int) and not isinstance(tc_idx, bool):
                                                    client_tc_indices.add(tc_idx)
                                                elif isinstance(tc.get("id"), str) and tc["id"]:
                                                    client_tc_ids.add(tc["id"])
                                                else:
                                                    fn_obj = tc.get("function")
                                                    if isinstance(fn_obj, dict) and fn_obj.get("name"):
                                                        client_tc_fallback += 1
                        except Exception:
                            pass
            finally:
                try:
                    up_resp.close()
                except Exception:
                    pass
                lat_s = round(time.perf_counter() - t0, 4)
                content = "".join(content_parts)
                rc = "".join(rc_parts)
                rc_clean = re.sub(r"<[a-z]+_out\b[^>]*>.*?</[a-z]+_out>", "", rc, flags=re.DOTALL)
                coproc_tags = re.findall(
                    r"<(kb|math|verify|lua|sym|text|music|cas|store|recall)>.*?</\1>",
                    rc_clean,
                    flags=re.DOTALL,
                )
                _append_telemetry(
                    {
                        "ts": round(time.time(), 3),
                        "arm": arm_label,
                        "mode": mode,
                        "suite": suite_hdr,
                        "mounted_skillpacks": sp_hdr or "",
                        "has_client_tools": has_client_tools,
                        "client_tools_passthrough": client_tools_passthrough,
                        "stream": True,
                        "lat_s": lat_s,
                        "tool_exec_s": 0.0,
                        "rounds": 1,
                        "tool_rounds": 0,
                        "prompt_tokens": ptok,
                        "cached_prompt_tokens": cached_ptok,
                        "fresh_prompt_tokens": max(0, ptok - cached_ptok),
                        "completion_tokens": ctok,
                        "usage_missing": not saw_usage,
                        "finish_reason": finish_reason,
                        "tool_calls_total": len(coproc_tags),
                        "tool_call_counts": {t: coproc_tags.count(t) for t in set(coproc_tags)},
                        "client_tool_calls": len(client_tc_indices) or len(client_tc_ids) or client_tc_fallback,
                        "s0_leak": bool(S0_COPROC_LEAK_RE.search(content)),
                        "phantom_xml_leak": bool(PHANTOM_XML_LEAK_RE.search(content)) and not has_client_tools,
                        "error_count": stream_errors,
                    }
                )

        def _send_sse_completion(
            self,
            *,
            resp_id: str,
            created: int,
            model: str,
            content: str,
            rc_joined: str,
            pending_client: List[Dict[str, Any]],
            out_finish: str,
            usage_obj: Dict[str, Any],
            telemetry_obj: Dict[str, Any],
        ) -> None:
            self.close_connection = True

            def _emit(chunk_obj: Dict[str, Any]) -> None:
                self.wfile.write(_encode_sse_event(chunk_obj))

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                _emit(
                    {
                        "id": resp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )
                if rc_joined:
                    _emit(
                        {
                            "id": resp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": rc_joined}, "finish_reason": None}],
                        }
                    )
                if content:
                    _emit(
                        {
                            "id": resp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                        }
                    )
                if pending_client:
                    indexed_tcs = []
                    for i, tc in enumerate(pending_client):
                        item = dict(tc)
                        item["index"] = i
                        indexed_tcs.append(item)
                    _emit(
                        {
                            "id": resp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"tool_calls": indexed_tcs}, "finish_reason": None}],
                        }
                    )
                _emit(
                    {
                        "id": resp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": out_finish}],
                        "usage": usage_obj,
                        "x_omni_telemetry": telemetry_obj,
                    }
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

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
                raw_body, err_code, err_msg = self._read_request_body()
                if err_code is not None:
                    self._send_json(err_code, {"error": err_msg or "Bad request"})
                    return
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("Request body must be a JSON object")
                    with log_lock:
                        state["suite"] = str(body.get("suite") or "")
                        new_suite = state["suite"]
                    self._send_json(200, {"ok": True, "suite": new_suite})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send_json(404, {"error": f"Unsupported POST path {self.path}"})
                return

            raw_body, err_code, err_msg = self._read_request_body()
            if err_code is not None:
                self._send_json(err_code, {"error": err_msg or "Bad request"})
                return
            try:
                req_json = json.loads(raw_body.decode("utf-8"))
                if not isinstance(req_json, dict):
                    raise ValueError("Request body must be a JSON object")
            except Exception as exc:
                self._send_json(400, {"error": f"Bad JSON request: {exc}"})
                return

            extra_headers: Dict[str, str] = {}
            sp_hdr = self.headers.get("X-Radiance-Skillpacks")
            if sp_hdr:
                extra_headers["X-Radiance-Skillpacks"] = sp_hdr
            auth_hdr = self.headers.get("Authorization")
            if auth_hdr:
                extra_headers["Authorization"] = auth_hdr
            with log_lock:
                cur_suite = state["suite"]
            suite_hdr = self.headers.get("X-Omni-Suite") or cur_suite

            try:
                raw_messages = req_json.get("messages")
                if raw_messages is None:
                    messages: List[Dict[str, Any]] = []
                elif isinstance(raw_messages, list):
                    messages = raw_messages
                else:
                    raise ValueError("messages must be a list")

                raw_tools = req_json.get("tools")
                if raw_tools is not None and not isinstance(raw_tools, list):
                    raise ValueError("tools must be a list or null")

                raw_functions = req_json.get("functions")
                if raw_functions is not None and not isinstance(raw_functions, list):
                    raise ValueError("functions must be a list or null")

                raw_stream = req_json.get("stream")
                if raw_stream is not None and not isinstance(raw_stream, bool):
                    raise ValueError("stream must be a boolean or null")
                is_stream = bool(raw_stream)

                model = req_json.get("model") or "default"
                temperature = _parse_optional_float(req_json.get("temperature"), "temperature")
                raw_max_tokens = req_json.get("max_tokens")
                if raw_max_tokens is None and req_json.get("max_completion_tokens") is not None:
                    raw_max_tokens = req_json.get("max_completion_tokens")
                max_tokens = _parse_optional_positive_int(raw_max_tokens, "max_tokens")
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            client_tools = raw_tools or None
            tool_choice = req_json.get("tool_choice")
            has_legacy_functions = bool(raw_functions)
            has_non_omni_tools = _has_non_omni_client_tools(req_json)
            has_any_client_tools = bool(client_tools) or has_legacy_functions
            # Any non-empty legacy `functions` also passes through transparently so `functions`/`function_call`
            # are never silently dropped by the modern `tools` loop.
            exclusive_passthrough = (mode != "passthrough") and (
                (client_tools_exclusive and has_non_omni_tools) or has_legacy_functions
            )
            do_passthrough = (mode == "passthrough") or exclusive_passthrough

            t0 = time.perf_counter()

            if do_passthrough:
                if is_stream:
                    self._stream_passthrough(
                        req_json=req_json,
                        extra_headers=extra_headers,
                        suite_hdr=suite_hdr,
                        sp_hdr=sp_hdr,
                        has_client_tools=has_any_client_tools,
                        client_tools_passthrough=exclusive_passthrough,
                        t0=t0,
                    )
                    return

                try:
                    resp = _post_raw_json(
                        upstream,
                        req_json,
                        timeout_s=timeout_s,
                        extra_headers=extra_headers or None,
                    )
                except UpstreamHttpError as exc:
                    self._send_raw(exc.status, exc.content_type, exc.body, retry_after=exc.retry_after)
                    return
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
                phantom_leak = bool(PHANTOM_XML_LEAK_RE.search(content)) and not has_any_client_tools
                _append_telemetry(
                    {
                        "ts": round(time.time(), 3),
                        "arm": arm_label,
                        "mode": mode,
                        "suite": suite_hdr,
                        "mounted_skillpacks": sp_hdr or "",
                        "has_client_tools": has_any_client_tools,
                        "client_tools_passthrough": exclusive_passthrough,
                        "stream": False,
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
                    client_tools_exclusive=False,
                    domain_overrides=domain_overrides,
                    max_tool_rounds=max_tool_rounds,
                    final_answer_reserve_tokens=eff_reserve_cfg,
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
            except UpstreamHttpError as exc:
                self._send_raw(exc.status, exc.content_type, exc.body, retry_after=exc.retry_after)
                return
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
            phantom_leak = bool(PHANTOM_XML_LEAK_RE.search(content)) and not has_any_client_tools

            _append_telemetry(
                {
                    "ts": round(time.time(), 3),
                    "arm": arm_label,
                    "mode": mode,
                    "suite": suite_hdr,
                    "mounted_skillpacks": sp_hdr or "",
                    "has_client_tools": has_any_client_tools,
                    "client_tools_passthrough": False,
                    "stream": is_stream,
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
                    "budget_synthesis_triggered": res.get("budget_synthesis_triggered", False),
                    "final_answer_reserve_tokens": res.get("final_answer_reserve_tokens", 0),
                    "schema_est_tokens": (res.get("schema_tokens") or {}).get("est_tokens", 0),
                    "s0_leak": s0_leak,
                    "phantom_xml_leak": phantom_leak,
                    "error_count": res["error_count"],
                }
            )

            resp_id = f"omni-proxy-{uuid.uuid4().hex}"
            created_ts = int(time.time())
            usage_obj = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
                "prompt_tokens_details": {
                    "cached_tokens": res["cached_prompt_tokens"],
                },
            }
            telemetry_obj = {
                "mode": mode,
                "rounds": res["rounds"],
                "tool_rounds": res["tool_rounds"],
                "tool_calls_total": res["tool_calls_total"],
                "tool_call_counts": res["tool_call_counts"],
                "tool_exec_s": res["tool_exec_s"],
                "overridden_omni_tools": res["overridden_omni_tools"],
                "eos_think_recoveries": res.get("eos_think_recoveries", 0),
                "budget_synthesis_triggered": res.get("budget_synthesis_triggered", False),
                "final_answer_reserve_tokens": res.get("final_answer_reserve_tokens", 0),
                "prior_think_dropped": res.get("prior_think_dropped", False),
                "error_count": res["error_count"],
            }

            if is_stream:
                self._send_sse_completion(
                    resp_id=resp_id,
                    created=created_ts,
                    model=model,
                    content=content,
                    rc_joined=rc_joined,
                    pending_client=pending_client,
                    out_finish=out_finish,
                    usage_obj=usage_obj,
                    telemetry_obj=telemetry_obj,
                )
                return

            out_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content,
            }
            if rc_joined:
                out_msg["reasoning_content"] = rc_joined
            if pending_client:
                out_msg["tool_calls"] = pending_client

            oai_resp = {
                "id": resp_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": out_msg,
                        "finish_reason": out_finish,
                    }
                ],
                "usage": usage_obj,
                "x_omni_telemetry": telemetry_obj,
            }
            self._send_json(200, oai_resp)

    return ProxyHandler


def build_arg_parser() -> argparse.ArgumentParser:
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
    ap.add_argument(
        "--max-tool-rounds",
        type=int,
        default=8,
        help="Maximum built-in omni_* tool rounds per request (0 disables omni_* tools; default: 8).",
    )
    ap.add_argument(
        "--final-answer-reserve-tokens",
        type=int,
        default=DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
        help=(
            "Minimum remaining completion token budget required before dispatching another "
            "omni_* tool round; when remaining < reserve, omni_* tools are stripped for "
            "final-answer synthesis (default: 4096; 0 disables)."
        ),
    )
    ap.add_argument(
        "--client-tools-exclusive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Perform pure transparent pass-through (no omni_* schemas, no omni_5 system "
            "contract, no tool interception) whenever incoming requests declare any "
            "non-omni_* tool in tools/functions (default: enabled)."
        ),
    )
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
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.final_answer_reserve_tokens < 0:
        ap.error("--final-answer-reserve-tokens must be >= 0")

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
        final_answer_reserve_tokens=args.final_answer_reserve_tokens,
        client_tools_exclusive=args.client_tools_exclusive,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[omni_tool_proxy] listening on http://{args.host}:{args.port} -> {args.upstream} "
        f"(mode={args.mode}, arm={args.arm}, workers={args.workers}, "
        f"reserve={args.final_answer_reserve_tokens}, client_tools_exclusive={args.client_tools_exclusive})",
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
