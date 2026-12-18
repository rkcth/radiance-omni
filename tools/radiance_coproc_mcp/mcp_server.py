#!/usr/bin/env python3
"""Standard MCP JSON-RPC 2.0 stdio server for `radiance-coproc-mcp`.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))

100% pure Python stdlib (zero pip dependencies), 100% CPU-only.
Supports:
  - `initialize`
  - `notifications/initialized` (and any JSON-RPC notification)
  - `tools/list`
  - `tools/call`
  - `ping`

Both standard MCP newline-delimited JSON stdio and LSP-style `Content-Length`
framing are auto-detected on stdin and mirrored on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Tuple

# Support direct script execution (`python3 .../mcp_server.py`) and package import.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from coproc_backend import (  # type: ignore[import-not-found]
        ALL_TOOL_NAMES,
        CORE_TOOL_NAMES,
        DEFAULT_CLI_BIN,
        DEFAULT_KB_PATH,
        DEFAULT_SKILLPACKS_DIR,
        KB_TOOL_NAMES,
        CoprocBackend,
        CoprocBackendError,
        CoprocTimeoutError,
        CoprocValidationError,
        get_mcp_tools,
        parse_kb_enabled,
    )
    from openai_tool_loop import _infer_yielded_omni_tools  # type: ignore[import-not-found]
else:
    from .coproc_backend import (
        ALL_TOOL_NAMES,
        CORE_TOOL_NAMES,
        DEFAULT_CLI_BIN,
        DEFAULT_KB_PATH,
        DEFAULT_SKILLPACKS_DIR,
        KB_TOOL_NAMES,
        CoprocBackend,
        CoprocBackendError,
        CoprocTimeoutError,
        CoprocValidationError,
        get_mcp_tools,
        parse_kb_enabled,
    )
    from .openai_tool_loop import _infer_yielded_omni_tools

SERVER_NAME = "radiance-coproc-mcp"
SERVER_VERSION = "1.0.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

# JSON-RPC 2.0 standard error codes
ERR_PARSE_ERROR = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL_ERROR = -32603


class McpStdioServer:
    """Pure-stdlib MCP JSON-RPC 2.0 stdio server backed by `CoprocBackend`."""

    def __init__(
        self,
        backend: CoprocBackend,
        *,
        profile: str = "core",
        host_tools: Optional[list[Dict[str, Any]]] = None,
    ) -> None:
        if profile not in ("core", "all"):
            raise ValueError(f"Unknown profile {profile!r}; expected 'core' or 'all'")
        self.backend = backend
        self.profile = profile
        base_allowed = CORE_TOOL_NAMES if profile == "core" else ALL_TOOL_NAMES
        if not getattr(backend, "kb_enabled", True):
            base_allowed = tuple(t for t in base_allowed if t not in KB_TOOL_NAMES)
        yielded = _infer_yielded_omni_tools(host_tools) if host_tools else set()
        self.allowed_tools = tuple(t for t in base_allowed if t not in yielded)
        self._mcp_tools = [
            t
            for t in get_mcp_tools(profile, kb_enabled=getattr(backend, "kb_enabled", True))
            if t["name"] in self.allowed_tools
        ]
        self._initialized = False

    def handle_message(self, msg: Any) -> Optional[Dict[str, Any]]:
        """Process a decoded JSON-RPC message. Returns response dict or None for notifications."""
        if not isinstance(msg, dict):
            return self._error(None, ERR_INVALID_REQUEST, "JSON-RPC message must be an object")

        jsonrpc = msg.get("jsonrpc")
        method = msg.get("method")
        has_id = "id" in msg
        req_id = msg.get("id")

        if jsonrpc != "2.0" or not isinstance(method, str) or not method:
            if not has_id:
                return None
            return self._error(req_id, ERR_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        # Notifications carry no `id` and MUST NOT receive a response.
        if not has_id:
            if method == "notifications/initialized":
                self._initialized = True
            return None

        params = msg.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            return self._error(req_id, ERR_INVALID_PARAMS, "Request 'params' must be an object")

        if method == "initialize":
            client_proto = params.get("protocolVersion")
            proto = client_proto if isinstance(client_proto, str) and client_proto.strip() else DEFAULT_PROTOCOL_VERSION
            return self._result(
                req_id,
                {
                    "protocolVersion": proto,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return self._result(req_id, {})

        if method == "tools/list":
            return self._result(req_id, {"tools": self._mcp_tools})

        if method == "tools/call":
            return self._handle_tools_call(req_id, params)

        return self._error(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method}")

    def _handle_tools_call(self, req_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return self._error(req_id, ERR_INVALID_PARAMS, "tools/call requires non-empty string 'name'")
        if tool_name not in self.allowed_tools:
            return self._error(
                req_id,
                ERR_INVALID_PARAMS,
                f"Unknown tool {tool_name!r} for profile {self.profile!r}",
            )

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            return self._error(req_id, ERR_INVALID_PARAMS, "tools/call 'arguments' must be an object")

        try:
            res = self.backend.call_tool(
                tool_name,
                arguments,
                allowed_tools=self.allowed_tools,
            )
        except CoprocValidationError as exc:
            return self._error(req_id, ERR_INVALID_PARAMS, str(exc))
        except (CoprocTimeoutError, CoprocBackendError) as exc:
            return self._result(
                req_id,
                {
                    "content": [{"type": "text", "text": f"ERROR: {exc}"}],
                    "isError": True,
                },
            )
        except Exception as exc:
            return self._error(req_id, ERR_INTERNAL_ERROR, f"Internal tool error: {exc}")

        return self._result(
            req_id,
            {
                "content": [{"type": "text", "text": res["text"]}],
                "isError": bool(res["is_error"]),
            },
        )

    @staticmethod
    def _result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }

    def serve_stdio(
        self,
        in_stream: Optional[BinaryIO] = None,
        out_stream: Optional[BinaryIO] = None,
    ) -> None:
        """Serve JSON-RPC messages from `in_stream` to `out_stream` until EOF."""
        stdin = in_stream if in_stream is not None else sys.stdin.buffer
        stdout = out_stream if out_stream is not None else sys.stdout.buffer

        while True:
            frame = _read_message(stdin)
            if frame is None:
                break
            raw_payload, framing = frame
            if not raw_payload.strip():
                continue
            try:
                msg = json.loads(raw_payload.decode("utf-8"))
            except Exception as exc:
                _write_message(
                    stdout,
                    self._error(None, ERR_PARSE_ERROR, f"Parse error: {exc}"),
                    framing,
                )
                continue

            if isinstance(msg, list):
                if not msg:
                    _write_message(
                        stdout,
                        self._error(None, ERR_INVALID_REQUEST, "Empty JSON-RPC batch"),
                        framing,
                    )
                    continue
                responses = [r for item in msg if (r := self.handle_message(item)) is not None]
                if responses:
                    _write_message(stdout, responses, framing)
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                _write_message(stdout, resp, framing)


def _read_message(stream: BinaryIO) -> Optional[Tuple[bytes, str]]:
    """Read either a newline-delimited JSON line or a Content-Length framed payload."""
    while True:
        first_line = stream.readline()
        if not first_line:
            return None
        stripped = first_line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if lower.startswith(b"content-length:") or lower.startswith(b"content-type:"):
            headers = [stripped]
            # Consume remaining headers until blank line (bounded to prevent memory DoS).
            for _ in range(32):
                hdr = stream.readline(4096)
                if not hdr:
                    return None
                if hdr in (b"\r\n", b"\n"):
                    break
                headers.append(hdr.strip())
            content_length: Optional[int] = None
            for h in headers:
                if h.lower().startswith(b"content-length:"):
                    try:
                        content_length = int(h.split(b":", 1)[1].strip())
                    except ValueError:
                        return None
            if content_length is None or content_length <= 0 or content_length > 16 * 1024 * 1024:
                return None
            chunks: list[bytes] = []
            remaining = content_length
            while remaining > 0:
                part = stream.read(remaining)
                if not part:
                    return None
                chunks.append(part)
                remaining -= len(part)
            return (b"".join(chunks), "lsp")

        return (stripped, "ndjson")


def _write_message(stream: BinaryIO, payload: Any, framing: str) -> None:
    try:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        # Fallback for lone UTF-16 surrogates (e.g. \ud800 accepted by json.loads) so malformed
        # client IDs/params can never crash the persistent stdio server.
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if framing == "lsp":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="radiance-coproc-mcp",
        description="Offline CPU-only MCP JSON-RPC 2.0 stdio server for Radiance coprocessors & KB packs.",
    )
    p.add_argument(
        "--profile",
        choices=("core", "all"),
        default="core",
        help="Tool profile: 'core' (6 compact tools) or 'all' (9 tools). Default: core.",
    )
    p.add_argument(
        "--kb-path",
        default=str(DEFAULT_KB_PATH),
        help=f"Path to coproc_kb directory (default: {DEFAULT_KB_PATH}).",
    )
    p.add_argument(
        "--skillpacks-dir",
        default=str(DEFAULT_SKILLPACKS_DIR),
        help=f"Path to skillpacks directory (default: {DEFAULT_SKILLPACKS_DIR}).",
    )
    p.add_argument(
        "--cli-bin",
        default=str(DEFAULT_CLI_BIN),
        help=f"Path to cos_exec_cli binary (default: {DEFAULT_CLI_BIN}).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Per-call timeout in seconds (default: 10.0).",
    )
    p.add_argument(
        "--eager-start",
        action="store_true",
        help="Warm-start cos_exec_cli immediately before accepting MCP requests.",
    )
    p.add_argument(
        "--yield-host-tools",
        default="",
        help="Optional comma-separated host tool names (e.g. 'bash,run_command') to auto-yield overlapping omni_* tools.",
    )
    p.add_argument(
        "--no-kb",
        action="store_true",
        default=False,
        help="Disable all KB tools and skip KB index loading (env: RADIANCE_KB_ENABLED=0).",
    )
    p.add_argument(
        "--enable-packs",
        default=None,
        help="Comma-separated KB allowlist of bundles, pack IDs, custom packs, or region:<CODE> (env: RADIANCE_KB_ENABLE_PACKS).",
    )
    p.add_argument(
        "--disable-packs",
        default=None,
        help="Comma-separated KB denylist of bundles, pack IDs, or region:<CODE> (env: RADIANCE_KB_DISABLE_PACKS).",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    if os.name == "posix":
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except Exception:
            pass
    args = build_arg_parser().parse_args(argv)
    backend = CoprocBackend(
        cli_bin=args.cli_bin,
        kb_path=args.kb_path,
        skillpacks_dir=args.skillpacks_dir,
        call_timeout_s=args.timeout,
        eager_start=args.eager_start,
        kb_enabled=parse_kb_enabled(args.no_kb),
        enable_packs=args.enable_packs,
        disable_packs=args.disable_packs,
    )
    host_tools = [
        {"type": "function", "function": {"name": n.strip(), "description": ""}}
        for n in (args.yield_host_tools or "").split(",")
        if n.strip()
    ]
    server = McpStdioServer(backend, profile=args.profile, host_tools=host_tools or None)
    try:
        server.serve_stdio()
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
