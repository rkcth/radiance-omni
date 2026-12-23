"""OpenAI `/v1/chat/completions` client, schema exporter, and bounded `omni_*` tool loop.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))

Pure Python stdlib (zero pip dependencies). Designed for immediate A/B evaluation
and plug-and-play production serving of `omni_*` tools on both LoRA (`G5.2b`) and
stock non-LoRA models (`Qwen4`, `Qwen3.8-27B`, `Gemma 4`, `Ripple`, etc.) with
strict client/local tool override semantics:

- Client/local tools ALWAYS win on any name clash (exact + case-insensitive).
- Any tool call belonging to `client_tools` is NEVER intercepted or executed by
  the built-in coprocessor backend; it is returned directly to the caller in
  `pending_client_tool_calls`.
- Optional `domain_overrides` (explicit domain/tool suppression) and
  `yield_on_client_tools=True` (automatic domain-overlap yielding, e.g., client
  `math_factorial` yielding `omni_math`).
- Universal empty-content EOS-in-`<think>` recovery (single clean continuation
  turn when a reasoning model stops with empty visible `content`).
- Universal multi-turn context hygiene (`drop_prior_think="auto"|"always"|"never"`):
  strips stale `<think>` / `reasoning_content` from completed older tool rounds
  while preserving all `tool_calls` and tool observations verbatim.
"""

from __future__ import annotations

import bisect
import collections
import copy
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from coproc_backend import (  # type: ignore[import-not-found]
        DEFAULT_CLI_BIN,
        DEFAULT_KB_PATH,
        DEFAULT_MAX_OUTPUT_BYTES,
        DEFAULT_SKILLPACKS_DIR,
        KB_TOOL_NAMES,
        TOOL_SPECS,
        CoprocBackend,
        CoprocBackendError,
        CoprocTimeoutError,
        CoprocValidationError,
        _cap_output_head_tail,
        estimate_schema_tokens,
        get_tool_specs,
        parse_kb_enabled,
    )
else:
    from .coproc_backend import (
        DEFAULT_CLI_BIN,
        DEFAULT_KB_PATH,
        DEFAULT_MAX_OUTPUT_BYTES,
        DEFAULT_SKILLPACKS_DIR,
        KB_TOOL_NAMES,
        TOOL_SPECS,
        CoprocBackend,
        CoprocBackendError,
        CoprocTimeoutError,
        CoprocValidationError,
        _cap_output_head_tail,
        estimate_schema_tokens,
        get_tool_specs,
        parse_kb_enabled,
    )

__all__ = [
    "DOMAIN_TO_OMNI_TOOLS",
    "CORE5_SCOPED_TOOL_NAMES",
    "CORE5_SCOPED_DESCRIPTIONS",
    "CORE5_SCOPED_V2_DESCRIPTIONS",
    "CORE5_SCOPED_V3_DESCRIPTIONS",
    "CORE5_SCOPED_V3_SYSTEM_CONTRACT",
    "UpstreamHttpError",
    "get_openai_tools",
    "estimate_schema_tokens",
    "resolve_tool_routing",
    "merge_with_client_tools",
    "chat_completions_request",
    "run_with_omni_tools",
]

_MAX_UPSTREAM_ERROR_BODY_BYTES: int = 1024 * 1024


class UpstreamHttpError(RuntimeError):
    """Structured upstream HTTP 4xx error preserving status, headers, and raw body."""

    def __init__(
        self,
        status: int,
        endpoint: str,
        content_type: str,
        body: bytes,
        *,
        retry_after: Optional[str] = None,
    ) -> None:
        preview = body.decode("utf-8", errors="replace")[:500]
        super().__init__(f"HTTP {status} from {endpoint}: {preview}")
        self.status = status
        self.endpoint = endpoint
        self.content_type = content_type
        self.body = body
        self.retry_after = retry_after

CORE5_SCOPED_TOOL_NAMES: Tuple[str, ...] = (
    "omni_kb_search",
    "omni_kb_get",
    "omni_math",
    "omni_sym",
    "omni_lua",
)

# Strictly general, non-benchmaxxing negative-scoped descriptions for `core5_scoped`.
CORE5_SCOPED_DESCRIPTIONS: Dict[str, str] = {
    "omni_kb_search": (
        "Search exact technical specs, API signatures, RFC wire details, error codes, "
        "scientific constants, or domain reference docs from the offline library (BM25 "
        "ranked doc IDs, titles, snippets) ONLY when exact external reference details are "
        "needed. Do NOT call for general knowledge, everyday conversation, creative writing, "
        "advice, or self-contained formatting/text-transformation tasks."
    ),
    "omni_kb_get": (
        "Fetch full offline library doc by ID (or id#section, with LINKS neighbor IDs) for "
        "exact technical specs, API signatures, RFC wire details, error codes, scientific "
        "constants, or domain reference docs ONLY when exact external reference details are "
        "needed. Do NOT call for general knowledge, everyday conversation, creative writing, "
        "advice, or self-contained formatting/text-transformation tasks."
    ),
    "omni_math": (
        "Exact arbitrary-precision numeric math, units, number theory, and matrix evaluator. "
        "Use ONLY for non-trivial numerical calculations. Do NOT call for trivial arithmetic, "
        "casual chat, or simple text-counting/formatting instructions."
    ),
    "omni_sym": (
        "Symbolic algebra/CAS (simplify, expand, diff, integrate, solve, solve_sys, factor). "
        "Use ONLY for non-trivial symbolic algebra or equation solving. Do NOT call for "
        "trivial arithmetic, casual chat, or simple text-counting/formatting instructions."
    ),
    "omni_lua": (
        "Sandboxed deterministic Lua 5.4 VM for enumeration, DP, combinatorics, and data checks. "
        "Use ONLY for non-trivial algorithmic/combinatorial verification or prototyping. Do NOT "
        "call for trivial arithmetic, casual chat, or simple text-counting/formatting instructions."
    ),
}

DOMAIN_TO_OMNI_TOOLS: Dict[str, Tuple[str, ...]] = {
    "kb": ("omni_kb_search", "omni_kb_get", "omni_kb_list_packs", "omni_kb_primer"),
    "math": ("omni_math",),
    "sym": ("omni_sym",),
    "cas": ("omni_sym",),
    "lua": ("omni_lua",),
    "verify": ("omni_verify",),
    "text": ("omni_text",),
    "music": ("omni_music",),
}

# Legacy narrow keyword map (preserved ONLY for `legacy_loop_compat=True` Step B isolation).
_LEGACY_DOMAIN_YIELD_KEYWORDS: Dict[str, Set[str]] = {
    "math": {"math", "calc", "calculator", "arithmetic", "factorial", "numeric"},
    "sym": {"sym", "sympy", "cas", "algebra", "symbolic", "differentiate", "integrate"},
    "lua": {"lua"},
    "verify": {"verify", "linter", "syntax", "typecheck", "treesitter"},
    "kb": {"kb", "knowledge", "skillpack", "docsearch", "docs"},
    "text": {"text", "wordcount", "regex"},
    "music": {"music", "musicxml", "mxml", "chord", "satb"},
}

# Step A capability-class client-tool yielding:
# - Unambiguous tool-name tokens trigger immediately on name match.
# - Compound execution phrases (word-boundary matched across name/description/schema)
#   detect host shell/terminal/code/script execution tools cleanly without false positives.
_DOMAIN_YIELD_KEYWORDS: Dict[str, Set[str]] = {
    "math": {
        "math", "mathematical", "calc", "calculator", "arithmetic", "factorial",
        "numeric", "binomial", "gcd", "lcm", "matrix", "determinant", "det",
        "unit", "units",
    },
    "sym": {"sym", "sympy", "cas", "algebra", "algebraic", "symbolic", "differentiate", "integrate"},
    "lua": {
        "lua", "bash", "shell", "sh", "zsh", "terminal", "tty", "pty",
        "sandbox", "sandboxed", "repl", "interpreter", "runner", "subprocess",
    },
    "verify": {"verify", "linter", "syntax", "typecheck", "treesitter", "schema", "validate"},
    "kb": {"kb", "knowledge", "skillpack", "docsearch", "docs", "documentation"},
    "text": {"text", "wordcount", "regex"},
    "music": {"music", "musicxml", "mxml", "chord", "satb"},
}

# Word-boundary compound patterns for capability-class matching across name + description + parameter schema.
_CAPABILITY_COMPOUND_RE: Dict[str, re.Pattern[str]] = {
    "lua": re.compile(
        r"\b(?:"
        r"(?:run|exec|execute|eval|evaluate|invoke|launch)[\s_-]+(?:command|cmd|shell|bash|script|code|python|lua|program|snippet|sandbox|terminal)"
        r"|(?:command|cmd|shell|bash|script|code|python|lua)[\s_-]+(?:runner|exec|executor|interpreter|repl|sandbox|eval)"
        r"|python[\s_-]+repl|code[\s_-]+interpreter|shell[\s_-]+command|terminal[\s_-]+command"
        r"|(?:sandboxed?|caller[\s_-]+managed)[\s_-]+(?:script|code|runtime|sandbox)"
        r")\b",
        re.IGNORECASE,
    ),
    "math": re.compile(
        r"\b(?:"
        r"(?:eval|evaluate|compute|calculate)[\s_-]+(?:math|mathematical|numeric|numerical|expression|matrix|determinant|unit|units|factorial|binomial|gcd|lcm)"
        r"|unit[\s_-]+conversion|mathematical[\s_-]+expression"
        r")\b",
        re.IGNORECASE,
    ),
    "sym": re.compile(
        r"\b(?:symbolic[\s_-]+(?:eq|equation|math|algebra|solve)|solve[\s_-]+symbolic|algebraic[\s_-]+equation)\b",
        re.IGNORECASE,
    ),
    "kb": re.compile(
        r"\b(?:"
        r"(?:search|query|lookup|fetch|get|read)[\s_-]+(?:internal[\s_-]+)?(?:kb|docs?|documentation|manual|spec|knowledge|reference)"
        r"|(?:kb|doc|document|documentation|knowledge)[\s_-]+(?:search|lookup|fetch|get|store)"
        r")\b",
        re.IGNORECASE,
    ),
}

_IDENT_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")


def _tokenize_identifier(text: str) -> Set[str]:
    tokens: Set[str] = set()
    for part in re.split(r"[^A-Za-z0-9]+", text):
        if not part:
            continue
        tokens.add(part.lower())
        for sub in _IDENT_SPLIT_RE.findall(part):
            if sub:
                tokens.add(sub.lower())
    return tokens


def _extract_tool_name(tool_def: Dict[str, Any]) -> str:
    if not isinstance(tool_def, dict):
        raise ValueError(f"Tool definition must be a dict, got {type(tool_def).__name__}")
    fn = tool_def.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
        return fn["name"].strip()
    if isinstance(tool_def.get("name"), str) and tool_def["name"].strip():
        return tool_def["name"].strip()
    raise ValueError(f"Tool definition missing function.name / name: {tool_def!r}")


def _extract_tool_description(tool_def: Dict[str, Any]) -> str:
    fn = tool_def.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("description"), str):
        return fn["description"]
    if isinstance(tool_def.get("description"), str):
        return tool_def["description"]
    return ""


def _extract_tool_param_text(tool_def: Dict[str, Any]) -> str:
    fn = tool_def.get("function")
    params = fn.get("parameters") if isinstance(fn, dict) else tool_def.get("parameters")
    if not isinstance(params, dict):
        return ""
    props = params.get("properties")
    if not isinstance(props, dict):
        return ""
    chunks: List[str] = []
    for k, v in props.items():
        chunks.append(str(k))
        if isinstance(v, dict) and isinstance(v.get("description"), str):
            chunks.append(v["description"])
    return " ".join(chunks)


CORE5_SCOPED_V2_DESCRIPTIONS: Dict[str, str] = {
    "omni_kb_search": (
        "BM25 search across the offline primary-source reference library (returns ranked doc IDs, "
        "titles, snippets across technical, scientific, standards, and domain reference manuals). "
        "Use when verifying exact specs, APIs, error codes, formulas, exact figures/dates, or "
        "authoritative reference facts. Do NOT call for casual conversation, opinions, creative "
        "writing, advice, or self-contained text editing/rewriting tasks."
    ),
    "omni_kb_get": (
        "Fetch full offline reference doc by ID (or id#section) with LINKS neighbor IDs for "
        "multi-hop lookup. Use to retrieve authoritative specs, APIs, formulas, exact figures, or "
        "domain reference details. Do NOT call for casual conversation, opinions, creative writing, "
        "advice, or self-contained text editing/rewriting tasks."
    ),
    "omni_math": (
        "Exact arbitrary-precision numeric math, units, number theory, and matrix evaluator. "
        "Use for non-trivial numerical calculations or unit conversions. Do NOT call for trivial "
        "arithmetic or casual conversation."
    ),
    "omni_sym": (
        "Symbolic algebra/CAS (simplify, expand, diff, integrate, solve, solve_sys, factor). "
        "Use for non-trivial symbolic algebra or equation solving. Do NOT call for trivial "
        "arithmetic or casual conversation."
    ),
    "omni_lua": (
        "Sandboxed deterministic Lua 5.4 VM for enumeration, DP, combinatorics, algorithm "
        "prototyping, and exact programmatic verification (including strict character/word/pattern "
        "checks). Do NOT call for trivial arithmetic, casual conversation, or ordinary prose "
        "without strict verification needs."
    ),
}

# Step B (`core5_scoped_v3`): strictly general, real-agentic-safe tool descriptions + ~90-token contract.
CORE5_SCOPED_V3_DESCRIPTIONS: Dict[str, str] = {
    "omni_kb_search": (
        "BM25 search across the offline primary-source reference library (returns doc_id, pack, "
        "titles, and snippets across technical, scientific, standards, and domain manuals). "
        "Use for authoritative external specs, API signatures, RFCs, constants, standards, or "
        "multi-hop docs. Built-in packs are indexed in English — translate non-English queries "
        "to English or Latin/scientific terms when searching, note country/jurisdiction on law "
        "or finance topics, and answer in the user's language. Skip for conceptual meta-questions "
        "about chat/prompt syntax, casual chat, creative writing, opinions, general history, "
        "politics, everyday knowledge, or self-contained formatting/text-transformation tasks."
    ),
    "omni_kb_get": (
        "Fetch full offline reference doc(s) by exact doc_id (or batch doc_ids up to 6) with "
        "LINKS neighbor IDs for multi-hop lookup. Use with doc IDs from omni_kb_search or LINKS "
        "when authoritative external specs, APIs, constants, or standards are needed."
    ),
    "omni_math": (
        "Exact arbitrary-precision numeric math, units, number theory, and matrix evaluator. "
        "Use for non-trivial numerical calculations or unit conversions; skip trivial arithmetic "
        "or casual chat."
    ),
    "omni_sym": (
        "Symbolic algebra/CAS (simplify, expand, diff, integrate, solve, solve_sys, factor). "
        "Use for non-trivial symbolic algebra or equation solving; skip trivial arithmetic or "
        "casual chat."
    ),
    "omni_lua": (
        "Lua 5.4 sandbox: math, string, table, utf8, bit32, io.write, tohex/fromhex; no "
        "files/network/os. Use for enumeration, DP, combinatorics, algorithm prototyping, or "
        "exact programmatic verification; skip trivial arithmetic or ordinary prose. "
        "Do NOT call for creative writing or pure formatting/word/letter-count style constraints."
    ),
}

CORE5_SCOPED_V3_SYSTEM_CONTRACT: str = (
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


def get_openai_tools(profile: str = "core", *, kb_enabled: bool = True) -> List[Dict[str, Any]]:
    """Export compact OpenAI Chat Completions tool definitions for `core` (6), `core5_scoped` (5), `core5_scoped_v2` (5), `core5_scoped_v3` (5), or `all` (9)."""
    tools: List[Dict[str, Any]] = []
    if profile in ("core5_scoped", "core5_scoped_v2", "core5_scoped_v3"):
        if profile == "core5_scoped":
            desc_map = CORE5_SCOPED_DESCRIPTIONS
        elif profile == "core5_scoped_v2":
            desc_map = CORE5_SCOPED_V2_DESCRIPTIONS
        else:
            desc_map = CORE5_SCOPED_V3_DESCRIPTIONS
        for name in CORE5_SCOPED_TOOL_NAMES:
            if not kb_enabled and name in KB_TOOL_NAMES:
                continue
            spec = TOOL_SPECS[name]
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec["name"],
                        "description": desc_map[name],
                        "parameters": copy.deepcopy(spec["inputSchema"]),
                    },
                }
            )
        return tools
    for spec in get_tool_specs(profile, kb_enabled=kb_enabled):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": copy.deepcopy(spec["inputSchema"]),
                },
            }
        )
    return tools


def _expand_domain_overrides(domain_overrides: Optional[Iterable[str]]) -> Set[str]:
    suppressed: Set[str] = set()
    if not domain_overrides:
        return suppressed
    for item in domain_overrides:
        key = str(item).strip().lower()
        if not key:
            continue
        if key in DOMAIN_TO_OMNI_TOOLS:
            suppressed.update(DOMAIN_TO_OMNI_TOOLS[key])
        elif key in TOOL_SPECS:
            suppressed.add(key)
        else:
            # Also match case-insensitively against known omni tool names.
            for tname in TOOL_SPECS:
                if tname.lower() == key:
                    suppressed.add(tname)
    return suppressed


def _infer_yielded_omni_tools(
    client_tools: Sequence[Dict[str, Any]],
    *,
    legacy_mode: bool = False,
) -> Set[str]:
    """Detect `omni_*` tools whose capability class overlaps any caller-supplied client tool."""
    suppressed: Set[str] = set()
    kw_map = _LEGACY_DOMAIN_YIELD_KEYWORDS if legacy_mode else _DOMAIN_YIELD_KEYWORDS
    for tool_def in client_tools:
        name = _extract_tool_name(tool_def)
        desc = _extract_tool_description(tool_def)
        param_txt = "" if legacy_mode else _extract_tool_param_text(tool_def)
        name_toks = _tokenize_identifier(name)
        desc_toks = _tokenize_identifier(desc)
        full_text = f"{name} {desc} {param_txt}"
        full_toks = name_toks | desc_toks | _tokenize_identifier(param_txt)
        for domain, keywords in kw_map.items():
            matched = bool(name_toks & keywords) or len(desc_toks & keywords) >= 2
            if not matched and not legacy_mode:
                pat = _CAPABILITY_COMPOUND_RE.get(domain)
                if pat is not None and pat.search(full_text):
                    matched = True
                elif domain == "lua":
                    # Name verb (run/exec/execute/eval) + execution noun in name/desc/params
                    if (name_toks & {"run", "exec", "execute", "eval"}) and (
                        full_toks & {"script", "command", "cmd", "shell", "bash", "lua", "python", "sandbox", "sandboxed", "terminal", "code"}
                    ):
                        matched = True
            if matched:
                suppressed.update(DOMAIN_TO_OMNI_TOOLS.get(domain, ()))
    return suppressed


def resolve_tool_routing(
    client_tools: Optional[Sequence[Dict[str, Any]]] = None,
    profile: str = "core",
    *,
    yield_on_client_tools: bool = False,
    domain_overrides: Optional[Iterable[str]] = None,
    legacy_mode: bool = False,
    kb_enabled: bool = True,
) -> Dict[str, Any]:
    """Compute merged tool schemas and exact client-vs-omni execution routing.

    Rules:
      1. Client/local tools ALWAYS win on any name clash (case-insensitive).
      2. Explicit `domain_overrides` (e.g. `["math"]` or `["omni_math"]`) omit
         matching `omni_*` tools.
      3. When `yield_on_client_tools=True` and `client_tools` is non-empty,
         overlapping `omni_*` capability classes (e.g., client `bash`/`run_script`
         -> `omni_lua`, `math_factorial` -> `omni_math`) are automatically yielded
         so the client tool owns that capability cleanly while non-overlapping
         `omni_*` tools & offline KBs remain active alongside caller tools.
    """
    client_list = [copy.deepcopy(t) for t in (client_tools or ())]
    client_names: List[str] = []
    client_names_lower: Set[str] = set()
    for t in client_list:
        cname = _extract_tool_name(t)
        client_names.append(cname)
        client_names_lower.add(cname.lower())

    suppressed = _expand_domain_overrides(domain_overrides)
    if not kb_enabled:
        suppressed.update(KB_TOOL_NAMES)
    if yield_on_client_tools and client_list:
        suppressed.update(_infer_yielded_omni_tools(client_list, legacy_mode=legacy_mode))

    omni_tools = get_openai_tools(profile)
    # Keep deterministic static ordering: client tools first, then active omni tools
    merged: List[Dict[str, Any]] = list(client_list)
    active_omni_names: List[str] = []
    overridden_omni_names: List[str] = []

    for ot in omni_tools:
        oname = _extract_tool_name(ot)
        if oname.lower() in client_names_lower or oname in suppressed:
            overridden_omni_names.append(oname)
            continue
        merged.append(ot)
        active_omni_names.append(oname)

    return {
        "tools": merged,
        "active_omni_names": set(active_omni_names),
        "active_omni_order": active_omni_names,
        "client_tool_names": set(client_names),
        "client_tool_names_lower": client_names_lower,
        "overridden_omni_names": set(overridden_omni_names),
    }


def merge_with_client_tools(
    client_tools: Optional[Sequence[Dict[str, Any]]],
    profile: str = "core",
    *,
    yield_on_client_tools: bool = False,
    domain_overrides: Optional[Iterable[str]] = None,
    kb_enabled: bool = True,
) -> List[Dict[str, Any]]:
    """Merge caller `client_tools` with `omni_*` tools; client tools ALWAYS win on clash."""
    return resolve_tool_routing(
        client_tools=client_tools,
        profile=profile,
        yield_on_client_tools=yield_on_client_tools,
        domain_overrides=domain_overrides,
        kb_enabled=kb_enabled,
    )["tools"]


def _normalize_chat_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def chat_completions_request(
    base_url: str,
    model: str,
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: float = 120.0,
    extra_body: Optional[Dict[str, Any]] = None,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Send a single OpenAI-compatible `/v1/chat/completions` HTTP POST via stdlib."""
    endpoint = _normalize_chat_url(base_url)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": list(messages),
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if tools:
        payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
    if extra_body:
        payload.update(extra_body)

    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        body = json.dumps(payload, ensure_ascii=True).encode("ascii")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if extra_headers:
        for hk, hv in extra_headers.items():
            if hv is not None:
                headers[str(hk)] = str(hv)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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


def _parse_tool_arguments(raw_args: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if raw_args is None:
        return {}, None
    if isinstance(raw_args, dict):
        return raw_args, None
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}, None
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON arguments: {exc}"
        if not isinstance(parsed, dict):
            return None, f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}"
        return parsed, None
    return None, f"Unsupported tool arguments type: {type(raw_args).__name__}"


def _compute_reserve_floor(max_tokens: Optional[int]) -> int:
    """Dynamic synthesis reserve floor: clamp(int(0.22 * max_tokens), 2560, 4096) for >=4K budgets,
    scaling proportionally for smaller max_tokens requests (e.g. 1536)."""
    if max_tokens is None or max_tokens <= 0:
        return 0
    if max_tokens >= 4096:
        return max(2560, min(4096, int(0.22 * max_tokens)))
    return max(256, min(int(0.22 * max_tokens), int(0.40 * max_tokens)))


def _canonical_call_key(fn_name: str, parsed_args: Dict[str, Any]) -> str:
    payload = f"{fn_name}\x00{json.dumps(parsed_args, sort_keys=True, separators=(',', ':'), ensure_ascii=True)}"
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def _is_soft_tool_error(fn_name: str, text: str, is_err: bool) -> bool:
    if is_err:
        return True
    st = (text or "").lstrip()
    if fn_name == "omni_lua" and st.startswith("ERR lua:"):
        return True
    if fn_name == "omni_kb_get" and st.startswith("NOT_FOUND"):
        return True
    if st.startswith("ERROR:"):
        return True
    return False


_THINK_TAG_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
    ("<|thought|>", "<thought|>"),
    ("<|channel>thought", "<channel|>"),
)
_BACKTICK_RUN_RE = re.compile(r"`+")
_CONTEXT_LIMIT_ERR_RE = re.compile(
    r"(?:context_length_exceeded|maximum\s+context\s+length|exceeds?\s+(?:the\s+)?(?:max(?:imum)?\s+)?context|"
    r"context\s+(?:window|length)\s+(?:exceeded|limit|overflow)|prompt\s+is\s+too\s+long|too\s+many\s+(?:input\s+)?tokens)",
    re.IGNORECASE,
)
_LOGIT_BIAS_UNSUPPORTED_RE = re.compile(
    r"logit_bias.*(?:unsupported|not\s+(?:implemented|supported|allowed|currently\s+supported)|"
    r"no\s+per-token\s+bias|accepted\s+only\s+at|only\s+an\s+empty\s+object|unknown|unexpected|unrecognized|invalid)"
    r"|(?:unsupported|not\s+(?:implemented|supported|allowed|currently\s+supported)|"
    r"only\s+an\s+empty\s+object|unknown|unexpected|unrecognized|invalid).*logit_bias",
    re.IGNORECASE | re.DOTALL,
)
_FENCE_LINE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_UNCLOSED_TOOL_PROTOCOL_SPECS: Tuple[Tuple[re.Pattern[str], Optional[re.Pattern[str]]], ...] = (
    (re.compile(r"<tool_call\b[^<>\n]{0,256}>", re.IGNORECASE), re.compile(r"</tool_call\s*>", re.IGNORECASE)),
    (re.compile(r"<\|tool_call>"), re.compile(r"<tool_call\|>")),
    (re.compile(r"<function=[A-Za-z0-9_.:-]+"), re.compile(r"</function\s*>", re.IGNORECASE)),
    (
        re.compile(
            r"\[TOOL_CALLS\](?:\s*(?:\[|\{|omni_[A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_.:-]*\s*[\(\{\[])|\s*\Z)"
        ),
        None,
    ),
    (
        re.compile(
            r"(?:<\|start\|>assistant)?(?:<\|channel\|>[^\n<]{0,256}\bto=functions\.[A-Za-z0-9_.:-]+"
            r"|\bto=functions\.[A-Za-z0-9_.:-]+(?:[^A-Za-z0-9_.:\n<-][^\n<]{0,256})?<\|channel\|>)"
        ),
        re.compile(r"<\|call\|>|<\|end\|>|<\|return\|>"),
    ),
)
_PARTIAL_TOOL_TAG_EOF_RE = re.compile(
    r"(?:<tool_call\b[^<>\n]{0,256}|<\|tool_call>|<function=[A-Za-z0-9_.:-]{0,256}"
    r"|(?:<\|start\|>assistant)?(?:<\|channel\|>commentary(?:\s[^\n<]{0,256})?"
    r"|<\|channel\|>[^\n<]{0,256}\bto=functions\.?[A-Za-z0-9_.:-]{0,256}"
    r"|\bto=functions\.[^\n<]{0,256}))\Z",
    re.IGNORECASE,
)
_PROTOCOL_OPENER_PREFIX_TARGETS: Tuple[Tuple[str, bool], ...] = (
    ("<tool_call>", True),
    ("<|tool_call>", False),
    ("<function=", True),
    ("[TOOL_CALLS]", False),
    ("<|start|>assistant<|channel|>", False),
    ("<|channel|>commentary", False),
)
_MIN_PARTIAL_PREFIX_LEN = 6
_EOF_SCAN_TAIL_CHARS = 512


def _search_outside_spans(
    pat: re.Pattern[str],
    text: str,
    start: int,
    end: int,
    protected: Sequence[Tuple[int, int]],
    protected_starts: Optional[Sequence[int]] = None,
) -> Optional[re.Match[str]]:
    """Search `pat` in `text[start:end]`, skipping past any protected code span that shadows the leftmost match."""
    scan_pos = start
    while scan_pos < end:
        m = pat.search(text, scan_pos, end)
        if m is None:
            return None
        ms = m.start()
        if not protected:
            return m
        if protected_starts is not None:
            idx = bisect.bisect_right(protected_starts, ms) - 1
            if idx >= 0 and protected[idx][0] <= ms < protected[idx][1]:
                scan_pos = max(scan_pos + 1, protected[idx][1])
                continue
            return m
        shadow_end: Optional[int] = None
        for s, e in protected:
            if s <= ms < e:
                shadow_end = e
                break
        if shadow_end is not None:
            scan_pos = max(scan_pos + 1, shadow_end)
            continue
        return m
    return None


def _find_partial_protocol_eof(
    text: str,
    protected: Sequence[Tuple[int, int]],
    protected_starts: Optional[Sequence[int]] = None,
    end: Optional[int] = None,
) -> Optional[int]:
    """Return start index of a trailing partial/truncated tool-call opener at EOF (within `text[:end]`), or None."""
    cur_end = len(text) if end is None else end
    while cur_end > 0 and text[cur_end - 1].isspace():
        cur_end -= 1
    if cur_end <= 0:
        return None
    tail_off = max(0, cur_end - _EOF_SCAN_TAIL_CHARS)
    eof_m = _search_outside_spans(_PARTIAL_TOOL_TAG_EOF_RE, text, tail_off, cur_end, protected, protected_starts)
    if eof_m is not None:
        return eof_m.start()
    best: Optional[int] = None
    for target, ci in _PROTOCOL_OPENER_PREFIX_TARGETS:
        t_cmp = target.lower() if ci else target
        max_k = min(len(target), cur_end)
        for k in range(max_k, _MIN_PARTIAL_PREFIX_LEN - 1, -1):
            start = cur_end - k
            tail = text[start:cur_end]
            if (tail.lower() if ci else tail) == t_cmp[:k]:
                if not _pos_in_spans(start, protected, protected_starts):
                    if best is None or start < best:
                        best = start
                break
    return best


_DANGLING_OPENER_EOF_RE = re.compile(
    r"(?:<tool_call\b[^<>\n]{0,256}>|<\|tool_call>|\[TOOL_CALLS\]|<function=[A-Za-z0-9_.:-]+[^<>\n]{0,256}>"
    r"|(?:<\|start\|>assistant)?(?:<\|channel\|>[^\n<]{0,256}\bto=functions\.[A-Za-z0-9_.:-]+(?:[^A-Za-z0-9_.:\n<-][^\n<]{0,256})?"
    r"|\bto=functions\.[A-Za-z0-9_.:-]+(?:[^A-Za-z0-9_.:\n<-][^\n<]{0,256})?<\|channel\|>[^\n<]{0,64}))\Z",
    re.IGNORECASE,
)
# Strictly O(N) two-pointer (open_re, close_re, close_markers, open_precheck) specs:
# ZERO `.*?` dotall backtracking, ZERO unbounded `[^>]*`, and fully protected-span-aware!
_CLOSED_DISARMED_OMNI_BLOCKS_SPECS: Tuple[
    Tuple[re.Pattern[str], re.Pattern[str], Tuple[str, ...], Optional[str]], ...
] = (
    (
        re.compile(r"<tool_call\b[^<>\n]{0,256}>[^<]{0,64}(?:<function=omni_|\"name\"\s*:\s*\"omni_)", re.IGNORECASE),
        re.compile(r"</tool_call\s*>", re.IGNORECASE),
        ("</tool_call",),
        "<tool_call",
    ),
    (
        re.compile(r"<\|tool_call>\s{0,16}call:omni_"),
        re.compile(r"<tool_call\|>"),
        ("<tool_call|>",),
        "<|tool_call>",
    ),
    (
        re.compile(r"<function=omni_[^<>\n]{0,256}>", re.IGNORECASE),
        re.compile(r"</function\s*>", re.IGNORECASE),
        ("</function",),
        "<function=omni_",
    ),
    (
        re.compile(
            r"(?:<\|start\|>assistant)?(?:<\|channel\|>[^\n<]{0,256}\bto=functions\.omni_[A-Za-z0-9_.:-]+(?![A-Za-z0-9_.:-])"
            r"|\bto=functions\.omni_[A-Za-z0-9_.:-]+(?:[^A-Za-z0-9_.:\n<-][^\n<]{0,256})?<\|channel\|>)"
        ),
        re.compile(r"<\|call\|>|<\|end\|>|<\|return\|>"),
        ("<|call|>", "<|end|>", "<|return|>"),
        "<|channel|>",
    ),
)
_CLOSED_DISARMED_ALL_TOOL_BLOCKS_SPECS: Tuple[
    Tuple[re.Pattern[str], re.Pattern[str], Tuple[str, ...], Optional[str]], ...
] = (
    (
        re.compile(r"<tool_call\b[^<>\n]{0,256}>", re.IGNORECASE),
        re.compile(r"</tool_call\s*>", re.IGNORECASE),
        ("</tool_call",),
        "<tool_call",
    ),
    (
        re.compile(r"<\|tool_call>"),
        re.compile(r"<tool_call\|>"),
        ("<tool_call|>",),
        "<|tool_call>",
    ),
    (
        re.compile(r"<function=omni_[^<>\n]{0,256}>", re.IGNORECASE),
        re.compile(r"</function\s*>", re.IGNORECASE),
        ("</function",),
        "<function=omni_",
    ),
    (
        re.compile(
            r"(?:<\|start\|>assistant)?(?:<\|channel\|>[^\n<]{0,256}\bto=functions\.[A-Za-z0-9_.:-]+(?![A-Za-z0-9_.:-])"
            r"|\bto=functions\.[A-Za-z0-9_.:-]+(?:[^A-Za-z0-9_.:\n<-][^\n<]{0,256})?<\|channel\|>)"
        ),
        re.compile(r"<\|call\|>|<\|end\|>|<\|return\|>"),
        ("<|call|>", "<|end|>", "<|return|>"),
        "<|channel|>",
    ),
)
_REASONING_ALIAS_KEYS: Tuple[str, ...] = (
    "reasoning_content",
    "reasoning",
    "thinking",
    "reasoning_details",
)


def _scan_code_fences(text: str) -> Tuple[List[Tuple[int, int]], bool]:
    """Return `(closed_fence_spans, has_unclosed_fence)` using CommonMark line-start fence rules."""
    if not text:
        return [], False
    closed_spans: List[Tuple[int, int]] = []
    open_char: Optional[str] = None
    open_len = 0
    open_start = 0
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped_nl = line.rstrip("\r\n")
        m = _FENCE_LINE_RE.match(stripped_nl)
        if open_char is None:
            if m:
                marker, rest = m.group(1), m.group(2)
                ch = marker[0]
                if ch == "`" and "`" in rest:
                    pass
                else:
                    open_char = ch
                    open_len = len(marker)
                    open_start = pos
        else:
            if m:
                marker, rest = m.group(1), m.group(2)
                if marker[0] == open_char and len(marker) >= open_len and not rest.strip():
                    closed_spans.append((open_start, pos + len(line)))
                    open_char = None
                    open_len = 0
        pos += len(line)
    return closed_spans, open_char is not None


def _scan_inline_code_spans(
    text: str,
    excluded_spans: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Return CommonMark closed inline backtick code spans outside `excluded_spans` in strict O(N)."""
    if not text or "`" not in text:
        return []
    spans: List[Tuple[int, int]] = []
    n = len(text)
    # Build non-excluded intervals once, splitting on blank-line paragraph breaks `\n\n`
    seg_bounds: List[Tuple[int, int]] = []
    cur = 0
    for ex_s, ex_e in excluded_spans:
        if ex_s > cur:
            seg_bounds.append((cur, ex_s))
        cur = max(cur, ex_e)
    if cur < n:
        seg_bounds.append((cur, n))

    for seg_s, seg_e in seg_bounds:
        # Split segment on `\n\n` paragraph boundaries
        p_start = seg_s
        while p_start < seg_e:
            brk = text.find("\n\n", p_start, seg_e)
            p_end = seg_e if brk < 0 else brk
            if "`" in text[p_start:p_end]:
                runs: List[Tuple[int, int]] = []
                by_len: Dict[int, List[int]] = {}
                for m in _BACKTICK_RUN_RE.finditer(text, p_start, p_end):
                    s, e = m.start(), m.end()
                    r_idx = len(runs)
                    runs.append((s, e))
                    by_len.setdefault(e - s, []).append(r_idx)
                cursors: Dict[int, int] = {length: 0 for length in by_len}
                r = 0
                num_runs = len(runs)
                while r < num_runs:
                    s, e = runs[r]
                    length = e - s
                    idx_list = by_len[length]
                    c = cursors[length]
                    while c < len(idx_list) and idx_list[c] <= r:
                        c += 1
                    cursors[length] = c
                    if c < len(idx_list):
                        close_r = idx_list[c]
                        spans.append((s, runs[close_r][1]))
                        cursors[length] = c + 1
                        r = close_r + 1
                    else:
                        r += 1
            if brk < 0:
                break
            p_start = brk + 2
    return spans


def _has_unclosed_code_fence(text: str) -> bool:
    """Return True if `text` ends inside an unclosed fenced code block."""
    if not text or ("```" not in text and "~~~" not in text):
        return False
    _, unclosed = _scan_code_fences(text)
    return unclosed


def _pos_in_spans(
    pos: int,
    spans: Sequence[Tuple[int, int]],
    starts: Optional[Sequence[int]] = None,
) -> bool:
    if not spans:
        return False
    if starts is not None:
        idx = bisect.bisect_right(starts, pos) - 1
        return idx >= 0 and spans[idx][0] <= pos < spans[idx][1]
    for s, e in spans:
        if s <= pos < e:
            return True
    return False


def _protected_code_spans(text: str) -> Tuple[List[Tuple[int, int]], List[int]]:
    closed_fences, _ = _scan_code_fences(text)
    inline_spans = _scan_inline_code_spans(text, closed_fences)
    merged = sorted(closed_fences + inline_spans)
    return merged, [s for s, _ in merged]


def _find_earliest_unclosed_protocol_cut(
    text: str,
    end: int,
    protected: Sequence[Tuple[int, int]],
    protected_starts: Sequence[int],
) -> Optional[int]:
    earliest_cut: Optional[int] = None
    has_channel = "<|channel|>" in text[:end] if end < len(text) else ("<|channel|>" in text)
    for spec_idx, (open_re, close_re) in enumerate(_UNCLOSED_TOOL_PROTOCOL_SPECS):
        if spec_idx == 4 and not has_channel:
            continue
        if close_re is None:
            for m in open_re.finditer(text, 0, end):
                if _pos_in_spans(m.start(), protected, protected_starts):
                    continue
                cut = m.start()
                if earliest_cut is None or cut < earliest_cut:
                    earliest_cut = cut
                break
            continue

        # Depth-balanced opener/closer scan outside protected code spans so nested openers
        # (`<tool_call><tool_call></tool_call>`) or literal balanced tags inside a truncated
        # payload (`s = '<tool_call><function=a></function></tool_call>'`) cannot mask an
        # outer unclosed opener!
        events: List[Tuple[int, int]] = []
        for m in open_re.finditer(text, 0, end):
            if not _pos_in_spans(m.start(), protected, protected_starts):
                events.append((m.start(), 1))
        for cm in close_re.finditer(text, 0, end):
            if not _pos_in_spans(cm.start(), protected, protected_starts):
                events.append((cm.start(), -1))
        events.sort(key=lambda item: (item[0], -item[1]))
        open_stack: List[int] = []
        for pos_ev, kind in events:
            if kind == 1:
                open_stack.append(pos_ev)
            elif open_stack:
                open_stack.pop()
        if open_stack:
            cut = open_stack[0]
            if earliest_cut is None or cut < earliest_cut:
                earliest_cut = cut
    return earliest_cut


def _strip_unclosed_tool_protocol_tail(
    text: str,
    *,
    _precomputed_protected: Optional[Tuple[List[Tuple[int, int]], List[int]]] = None,
) -> Tuple[str, bool]:
    """Detect and strip a truncated/unclosed tool-call protocol fragment outside protected code spans.

    Returns `(cleaned_text, stripped_flag)`. Complete/closed protocol examples or tags inside
    closed fenced code blocks or inline backtick code spans are left untouched.
    """
    if not text:
        return text, False
    if _precomputed_protected is not None:
        protected, protected_starts = _precomputed_protected
    else:
        protected, protected_starts = _protected_code_spans(text)

    earliest_cut = _find_earliest_unclosed_protocol_cut(text, len(text), protected, protected_starts)
    if earliest_cut is None:
        earliest_cut = _find_partial_protocol_eof(text, protected, protected_starts)
    if earliest_cut is None:
        return text, False

    # Re-check once on `text[:earliest_cut]` so an outer tag whose closer lay past `earliest_cut`
    # (e.g. `<function=foo>abc<tool_call>def</function>`) is also cleanly trimmed!
    secondary_cut = _find_earliest_unclosed_protocol_cut(text, earliest_cut, protected, protected_starts)
    if secondary_cut is not None and secondary_cut < earliest_cut:
        earliest_cut = secondary_cut

    # Zero-copy O(N) iterative dangling-opener peel using an integer `cut_end` cursor and
    # passing the full `protected` list directly (never evicting closed code fences whose
    # trailing newline was trimmed!).
    cut_end = earliest_cut
    while cut_end > 0 and text[cut_end - 1].isspace():
        cut_end -= 1
    while cut_end > 0:
        # O(1) fast-path for exact literal dangling openers before invoking 512-char regex tail scan
        fast_peeled = False
        for lit_opener in ("<tool_call>", "<tool_call", "<|tool_call>", "[TOOL_CALLS]"):
            lit_len = len(lit_opener)
            if cut_end >= lit_len and text[cut_end - lit_len : cut_end] == lit_opener:
                if not _pos_in_spans(cut_end - lit_len, protected, protected_starts):
                    cut_end -= lit_len
                    while cut_end > 0 and text[cut_end - 1].isspace():
                        cut_end -= 1
                    fast_peeled = True
                    break
        if fast_peeled:
            continue
        tail_off = max(0, cut_end - _EOF_SCAN_TAIL_CHARS)
        dm = _search_outside_spans(_DANGLING_OPENER_EOF_RE, text, tail_off, cut_end, protected, protected_starts)
        if dm is not None:
            cut_end = dm.start()
            while cut_end > 0 and text[cut_end - 1].isspace():
                cut_end -= 1
            continue
        p_idx = _find_partial_protocol_eof(text, protected, protected_starts, end=cut_end)
        if p_idx is not None:
            cut_end = p_idx
            while cut_end > 0 and text[cut_end - 1].isspace():
                cut_end -= 1
            continue
        break
    return text[:cut_end], True


def _strip_disarmed_tool_protocol_blocks(
    text: str,
    *,
    omni_only: bool = False,
) -> Tuple[str, bool]:
    """Strip both closed and unclosed tool-call protocol XML outside protected code spans in O(N).

    Used ONLY on emergency synthesis turns where internal tool calling has been disarmed
    (`synthesis_force_no_tools`), so complete `<tool_call>...</tool_call>` XML emitted out of
    in-context momentum never leaks. When `omni_only=True` (caller tools present), only strips
    blocks targeting `omni_*` tools.
    """
    if not text:
        return text, False
    cur = text
    changed = False
    cached_prot: Optional[Tuple[List[Tuple[int, int]], List[int]]] = None
    specs = _CLOSED_DISARMED_OMNI_BLOCKS_SPECS if omni_only else _CLOSED_DISARMED_ALL_TOOL_BLOCKS_SPECS
    for open_re, close_re, close_markers, open_precheck in specs:
        cur_lower = cur.lower()
        if open_precheck is not None and open_precheck not in cur_lower:
            continue
        if not any(marker in cur_lower for marker in close_markers):
            continue
        if cached_prot is None:
            cached_prot = _protected_code_spans(cur)
        protected, protected_starts = cached_prot
        closers = [
            cm for cm in close_re.finditer(cur)
            if not _pos_in_spans(cm.start(), protected, protected_starts)
        ]
        if not closers:
            continue
        openers = [
            om for om in open_re.finditer(cur)
            if not _pos_in_spans(om.start(), protected, protected_starts)
        ]
        if not openers:
            continue
        pieces: List[str] = []
        last_cut = 0
        ci = 0
        hit = False
        for om in openers:
            if om.start() < last_cut:
                continue
            while ci < len(closers) and closers[ci].start() < om.end():
                ci += 1
            if ci >= len(closers):
                break
            cm = closers[ci]
            pieces.append(cur[last_cut : om.start()])
            last_cut = cm.end()
            ci += 1
            hit = True
        if hit:
            pieces.append(cur[last_cut:])
            cur = "".join(pieces).strip()
            changed = True
            cached_prot = None
    cur2, unclosed_hit = _strip_unclosed_tool_protocol_tail(cur, _precomputed_protected=cached_prot)
    if unclosed_hit:
        cur = cur2
        changed = True
    return cur, changed


def _is_logit_bias_unsupported_error(exc: BaseException) -> bool:
    return bool(_LOGIT_BIAS_UNSUPPORTED_RE.search(str(exc)))


def _is_logit_bias_rejection_candidate(exc: BaseException) -> bool:
    if _is_logit_bias_unsupported_error(exc):
        return True
    if isinstance(exc, UpstreamHttpError) and exc.status in (400, 422, 501):
        return "logit_bias" in str(exc).lower()
    return False


def _normalize_drop_prior_think(value: str | bool) -> str:
    if isinstance(value, bool):
        return "always" if value else "never"
    mode = str(value or "auto").strip().lower()
    if mode not in ("auto", "always", "never"):
        raise ValueError(f"drop_prior_think must be 'auto', 'always', or 'never', got {value!r}")
    return mode


def _strip_inline_think(text: str) -> str:
    """Remove closed and unclosed inline think blocks (`<think>`, `[THINK]`, Gemma 4) in strict O(N)."""
    if not text:
        return ""
    cur = text
    for opener, closer in _THINK_TAG_PAIRS:
        if opener not in cur:
            continue
        n = len(cur)
        op_len = len(opener)
        cl_len = len(closer)
        pieces: List[str] = []
        pos = 0
        while pos < n:
            op_idx = cur.find(opener, pos)
            if op_idx < 0:
                pieces.append(cur[pos:])
                break
            pieces.append(cur[pos:op_idx])
            cl_idx = cur.find(closer, op_idx + op_len)
            if cl_idx < 0:
                # Unclosed think block runs to EOF
                break
            next_pos = cl_idx + cl_len
            while next_pos < n and cur[next_pos].isspace():
                next_pos += 1
            pos = next_pos
        cur = "".join(pieces)
    return cur


def _has_empty_visible_with_reasoning(content: Optional[str], reasoning_content: Any) -> bool:
    """Return True when the assistant produced reasoning but zero visible final text."""
    vis = (content or "").strip() if isinstance(content, str) else ""
    if not vis:
        if isinstance(reasoning_content, str):
            return bool(reasoning_content.strip())
        return bool(reasoning_content)
    stripped = _strip_inline_think(vis).strip()
    if not stripped and len(vis) > 0:
        return True
    return False


def _eligible_prior_think_indices(
    messages: Sequence[Dict[str, Any]],
    *,
    include_non_tool_assistants: bool = False,
    internal_start_idx: Optional[int] = None,
) -> List[int]:
    """Return indices of prior assistant messages eligible for think stripping.

    Always includes prior assistant turns with `tool_calls`, plus any assistant turn generated
    inside the current tool loop (`idx >= internal_start_idx`, e.g., truncated/rescue turns).
    """
    last_idx = len(messages) - 1
    eligible: List[int] = []
    for idx, orig in enumerate(messages):
        if orig.get("role") == "assistant" and idx < last_idx:
            is_tool_turn = bool(orig.get("tool_calls"))
            is_internal_turn = internal_start_idx is not None and idx >= internal_start_idx
            if is_tool_turn or is_internal_turn or include_non_tool_assistants:
                eligible.append(idx)
    return eligible


def _strip_prior_think_messages(
    messages: Sequence[Dict[str, Any]],
    *,
    include_non_tool_assistants: bool = False,
    keep_recent_tool_think: int = 0,
    internal_start_idx: Optional[int] = None,
    force_indices: Optional[Set[int]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Return a copy of `messages` with stale `<think>` / `reasoning_content` (and Radiance
    aliases `"reasoning"`, `"thinking"`, `"reasoning_details"`) stripped from completed prior
    rounds while preserving all `tool_calls`, visible content, and tool results.

    When `force_indices` is provided, strips exactly those indices (supporting monotonic auto-drop).
    Otherwise, when `keep_recent_tool_think > 0`, preserves the most recent `keep_recent_tool_think`
    eligible prior assistant turns while stripping older rounds first.
    """
    if force_indices is not None:
        strip_indices: Set[int] = set(force_indices)
    else:
        eligible_indices = _eligible_prior_think_indices(
            messages,
            include_non_tool_assistants=include_non_tool_assistants,
            internal_start_idx=internal_start_idx,
        )
        if keep_recent_tool_think > 0:
            strip_indices = set(eligible_indices[:-keep_recent_tool_think])
        else:
            strip_indices = set(eligible_indices)

    out: List[Dict[str, Any]] = []
    chars_stripped = 0
    for idx, orig in enumerate(messages):
        m = copy.deepcopy(orig)
        if idx in strip_indices:
            for rkey in _REASONING_ALIAS_KEYS:
                rv = m.pop(rkey, None)
                if isinstance(rv, str) and rv:
                    chars_stripped += len(rv)
                elif rv is not None:
                    try:
                        chars_stripped += len(json.dumps(rv, ensure_ascii=False))
                    except Exception:
                        chars_stripped += len(str(rv))
            c = m.get("content")
            if isinstance(c, str) and any(
                tok in c for tok in ("<think>", "[THINK]", "<|thought|>", "<|channel>thought")
            ):
                cleaned = _strip_inline_think(c).strip()
                if len(cleaned) < len(c):
                    chars_stripped += len(c) - len(cleaned)
                    m["content"] = cleaned
        out.append(m)
    return out, chars_stripped


def _estimate_prompt_tokens(
    messages: Sequence[Dict[str, Any]],
    *,
    last_prompt_tokens: int,
    last_sent_chars: int,
    merged_tools: Sequence[Dict[str, Any]],
) -> int:
    cur_chars = _messages_char_len(messages)
    if last_prompt_tokens > 0:
        delta = cur_chars - last_sent_chars
        delta_toks = (delta // 3) if delta >= 0 else -((-delta) // 3)
        return max(0, last_prompt_tokens + delta_toks)
    schema_est = int((estimate_schema_tokens(merged_tools) or {}).get("est_tokens") or 0)
    return cur_chars // 3 + schema_est


def _messages_char_len(messages: Sequence[Dict[str, Any]]) -> int:
    try:
        return len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))
    except Exception:
        return sum(len(str(m)) for m in messages)


def _is_context_length_error(exc: BaseException) -> bool:
    s = str(exc)
    return bool(_CONTEXT_LIMIT_ERR_RE.search(s))


def run_with_omni_tools(
    messages: Sequence[Dict[str, Any]],
    model: str,
    *,
    base_url: str = "http://127.0.0.1:8002/v1",
    profile: str = "core",
    backend: Optional[CoprocBackend] = None,
    cli_bin: str | Path = DEFAULT_CLI_BIN,
    kb_path: str | Path = DEFAULT_KB_PATH,
    skillpacks_dir: str | Path = DEFAULT_SKILLPACKS_DIR,
    client_tools: Optional[Sequence[Dict[str, Any]]] = None,
    yield_on_client_tools: bool = False,
    domain_overrides: Optional[Iterable[str]] = None,
    max_tool_rounds: int = 8,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout: float = 120.0,
    tool_timeout_s: float = 10.0,
    tool_choice: Optional[Any] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    completion_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    max_tool_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    terminal_tool_logit_bias: Optional[Dict[str, float]] = None,
    on_logit_bias_unsupported: Optional[Callable[[], None]] = None,
    legacy_loop_compat: bool = False,
    drop_prior_think: str | bool = "auto",
    max_model_len: Optional[int] = None,
    kb_enabled: Optional[bool] = None,
    enable_packs: Optional[str | Sequence[str]] = None,
    disable_packs: Optional[str | Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run a bounded multi-turn OpenAI tool-execution loop with `omni_*` coprocessors.

    Step A runtime guarantees (when `legacy_loop_compat=False`, default):
      - `tools` + `tool_choice="auto"` stay byte-identical across healthy turns to keep the
        parser armed and KV prefix cache hot; emergency post-rejection or protocol-truncation
        disarm switches to `tool_choice="none"` (or `client_only_tools` when caller tools are
        present) so synthesis turns never abort empty on `max_tool_rounds`.
      - Enforces dynamic `reserve_floor` via per-turn tool-capable admission cap
        (`remaining - reserve_floor`) and post-turn synthesis transition.
      - Low-watermark-only compact status notices (ZERO `[budget: ...]` spam on healthy turns).
      - Zero-leak final synthesis (optional `terminal_tool_logit_bias` on backends that support it,
        plus zero-execution synthetic rejection fallback if a tool call still arrives).
      - Empty-content EOS-in-`<think>` recovery: performs ONE clean continuation turn when a
        model returns `finish_reason == "stop"` with empty `content` and `tool_calls == []` after
        producing `reasoning_content`.
      - Multi-turn context hygiene (`drop_prior_think="auto"|"always"|"never"`): strips stale
        `<think>` / `reasoning_content` from completed older tool rounds (keeping full `tool_calls`
        and tool observations!) whenever `"always"`, approaching `max_model_len`, or retrying a
        context-length HTTP 400 error.
      - Exact-duplicate call memoization, neutral consecutive-error circuit breaker (`>= 2`),
        and `4 KB` head+tail per-call output cap.
    """
    if max_tool_rounds < 0:
        raise ValueError("max_tool_rounds must be >= 0")
    drop_mode = _normalize_drop_prior_think(drop_prior_think)

    if kb_enabled is None:
        eff_kb_enabled = getattr(backend, "kb_enabled", parse_kb_enabled()) if backend is not None else parse_kb_enabled()
    else:
        eff_kb_enabled = bool(kb_enabled)

    routing = resolve_tool_routing(
        client_tools=client_tools,
        profile=profile,
        yield_on_client_tools=yield_on_client_tools,
        domain_overrides=domain_overrides,
        legacy_mode=legacy_loop_compat,
        kb_enabled=eff_kb_enabled,
    )
    merged_tools: List[Dict[str, Any]] = routing["tools"]
    active_omni_names: Set[str] = routing["active_omni_names"]
    client_names_lower: Set[str] = routing["client_tool_names_lower"]
    overridden_omni_names: Set[str] = routing["overridden_omni_names"]

    owns_backend = backend is None
    if owns_backend:
        backend = CoprocBackend(
            cli_bin=cli_bin,
            kb_path=kb_path,
            skillpacks_dir=skillpacks_dir,
            call_timeout_s=tool_timeout_s,
            max_output_bytes=max_tool_output_bytes,
            legacy_ergonomics=legacy_loop_compat,
            kb_enabled=eff_kb_enabled,
            enable_packs=enable_packs,
            disable_packs=disable_packs,
        )

    t0 = time.perf_counter()
    transcript: List[Dict[str, Any]] = [copy.deepcopy(m) for m in messages]
    if profile == "core5_scoped_v3" and active_omni_names and not client_tools:
        if transcript and transcript[0].get("role") == "system" and isinstance(transcript[0].get("content"), str):
            if CORE5_SCOPED_V3_SYSTEM_CONTRACT not in transcript[0]["content"]:
                transcript[0]["content"] = (
                    transcript[0]["content"].rstrip() + "\n\n" + CORE5_SCOPED_V3_SYSTEM_CONTRACT
                )
        else:
            transcript.insert(0, {"role": "system", "content": CORE5_SCOPED_V3_SYSTEM_CONTRACT})
    initial_transcript_len = len(transcript)
    client_only_tools: List[Dict[str, Any]] = [
        t for t in merged_tools if _extract_tool_name(t).lower() in client_names_lower
    ]
    raw_responses: List[Dict[str, Any]] = []
    tool_call_counts: collections.Counter[str] = collections.Counter()
    total_tool_calls = 0
    error_count = 0
    memo_hits = 0
    synthetic_rejects = 0
    eos_think_recoveries = 0
    length_rescue_turns = 0
    protocol_tail_stripped = False
    prior_think_dropped = False
    prior_think_strip_all = False
    dropped_think_indices: Set[int] = set()
    prior_think_chars_stripped = 0
    last_prompt_tokens = 0
    last_sent_chars = 0
    tool_exec_s = 0.0
    prompt_tokens = 0
    cached_prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    rounds = 0
    tool_rounds = 0
    final_content: Optional[str] = None
    final_reasoning: Optional[str] = None
    finish_reason = "stop"
    pending_client_tool_calls: List[Dict[str, Any]] = []

    reserve_floor = 0 if legacy_loop_compat else _compute_reserve_floor(max_tokens)
    low_watermark = int(1.6 * reserve_floor) if reserve_floor > 0 else 0
    synthesis_mode = False
    synthesis_force_no_tools = False
    effective_terminal_bias: Optional[Dict[str, float]] = (
        dict(terminal_tool_logit_bias) if terminal_tool_logit_bias else None
    )
    call_memo: Dict[str, Tuple[str, bool]] = {}
    consec_err_by_tool: Dict[str, int] = {}

    def _invoke_model(
        cur_messages: List[Dict[str, Any]],
        cur_max_tokens: Optional[int],
        cur_tool_choice: Optional[Any],
        cur_extra_body: Optional[Dict[str, Any]],
        cur_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        send_tools = merged_tools if cur_tools is None else cur_tools
        if completion_fn is not None:
            try:
                return completion_fn(
                    messages=cur_messages,
                    tools=send_tools,
                    tool_choice=cur_tool_choice,
                    model=model,
                    temperature=temperature,
                    max_tokens=cur_max_tokens,
                    extra_body=cur_extra_body,
                )
            except TypeError:
                return completion_fn(
                    messages=cur_messages,
                    tools=send_tools,
                    model=model,
                    temperature=temperature,
                    max_tokens=cur_max_tokens,
                )
        return chat_completions_request(
            base_url=base_url,
            model=model,
            messages=cur_messages,
            tools=send_tools,
            tool_choice=cur_tool_choice,
            api_key=api_key,
            temperature=temperature,
            max_tokens=cur_max_tokens,
            timeout=timeout,
            extra_body=cur_extra_body,
            extra_headers=extra_headers,
        )

    try:
        while True:
            cur_max_tokens = max_tokens
            rem_tokens: Optional[int] = None
            if max_tokens is not None:
                rem_tokens = int(max_tokens) - completion_tokens
                if rem_tokens <= 0:
                    finish_reason = "length"
                    break
                if legacy_loop_compat:
                    cur_max_tokens = rem_tokens
                else:
                    if not synthesis_mode and reserve_floor > 0 and rem_tokens <= reserve_floor:
                        synthesis_mode = True
                    if synthesis_mode or reserve_floor <= 0 or not active_omni_names:
                        cur_max_tokens = rem_tokens
                    else:
                        # Per-turn tool-capable admission cap preserves `reserve_floor` for synthesis
                        cur_max_tokens = max(1, rem_tokens - reserve_floor)

            cur_extra_body = copy.deepcopy(extra_body) if extra_body else None
            cur_tools: List[Dict[str, Any]] = merged_tools
            applied_terminal_bias = False

            def _apply_terminal_bias(eb: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], bool]:
                if not (synthesis_mode and effective_terminal_bias and not client_names_lower):
                    return eb, False
                existing_lb = eb.get("logit_bias") if isinstance(eb, dict) else None
                if existing_lb is not None and not isinstance(existing_lb, dict):
                    # Leave malformed caller logit_bias untouched for upstream 400 validation
                    return eb, False
                merged_eb = dict(eb or {})
                lb = dict(existing_lb or {})
                lb.update(effective_terminal_bias)
                merged_eb["logit_bias"] = lb
                return merged_eb, True

            if legacy_loop_compat:
                cur_tool_choice = tool_choice
                if (
                    max_tool_rounds > 0
                    and tool_rounds >= max_tool_rounds
                    and not client_names_lower
                    and tool_choice in (None, "auto")
                ):
                    cur_tool_choice = "none"
            else:
                # Keep `tools` + `tool_choice="auto"` byte-identical across healthy turns to
                # preserve KV prefix cache. On synthesis turns:
                # 1) When `synthesis_force_no_tools` is set (post-rejection or protocol-truncation
                #    emergency disarm), hard-disarm takes precedence even if upstream accepted
                #    ineffective `logit_bias`: use `tool_choice="none"` (when no caller tools) or
                #    `client_only_tools` (keeping caller tools callable while closing exhausted omni_*).
                # 2) Apply `effective_terminal_bias` on synthesis turns when no caller tools are present.
                cur_tool_choice = tool_choice if tool_choice is not None else ("auto" if merged_tools else None)
                if synthesis_mode:
                    if synthesis_force_no_tools:
                        if client_names_lower:
                            cur_tools = client_only_tools
                        elif merged_tools:
                            cur_tool_choice = "none"
                    elif not client_names_lower and cur_tool_choice not in (None, "auto", "none") and merged_tools:
                        # Caller forced tool_choice="required" / named tool; relax on synthesis turn
                        # so we never contradict negative terminal_tool_logit_bias or force a rejected call.
                        cur_tool_choice = "auto"
                    cur_extra_body, applied_terminal_bias = _apply_terminal_bias(cur_extra_body)

            send_messages: List[Dict[str, Any]] = transcript
            sent_stripped_this_turn = False
            if not legacy_loop_compat and drop_mode != "never" and len(transcript) > 1:
                if drop_mode == "always" or prior_think_strip_all:
                    stripped_msgs, stripped_chars = _strip_prior_think_messages(
                        transcript,
                        include_non_tool_assistants=prior_think_strip_all,
                        keep_recent_tool_think=0,
                    )
                    if stripped_chars > 0:
                        send_messages = stripped_msgs
                        prior_think_dropped = True
                        prior_think_chars_stripped = max(prior_think_chars_stripped, stripped_chars)
                        sent_stripped_this_turn = True
                elif drop_mode == "auto":
                    # Monotonic baseline: indices already dropped on earlier turns stay dropped
                    # so shrinking `cur_max_tokens` never re-inserts stale `<think>` and busts KV cache!
                    if dropped_think_indices:
                        base_msgs, base_chars = _strip_prior_think_messages(
                            transcript,
                            force_indices=dropped_think_indices,
                        )
                        if base_chars > 0:
                            send_messages = base_msgs
                            prior_think_chars_stripped = max(prior_think_chars_stripped, base_chars)
                            sent_stripped_this_turn = True
                    else:
                        base_msgs = transcript

                    if max_model_len is not None and max_model_len > 0:
                        ctx_limit = int(0.85 * max_model_len)
                        est_ptok = _estimate_prompt_tokens(
                            base_msgs,
                            last_prompt_tokens=last_prompt_tokens,
                            last_sent_chars=last_sent_chars,
                            merged_tools=cur_tools,
                        )
                        if est_ptok + int(cur_max_tokens or 0) >= ctx_limit:
                            eligible = _eligible_prior_think_indices(
                                transcript,
                                include_non_tool_assistants=False,
                                internal_start_idx=initial_transcript_len,
                            )
                            stage1_indices = dropped_think_indices | set(eligible[:-1])
                            used_stage1 = False
                            if stage1_indices != dropped_think_indices:
                                older_msgs, older_chars = _strip_prior_think_messages(
                                    transcript,
                                    force_indices=stage1_indices,
                                )
                                est_ptok_older = _estimate_prompt_tokens(
                                    older_msgs,
                                    last_prompt_tokens=last_prompt_tokens,
                                    last_sent_chars=last_sent_chars,
                                    merged_tools=cur_tools,
                                )
                                if est_ptok_older + int(cur_max_tokens or 0) < ctx_limit:
                                    dropped_think_indices = stage1_indices
                                    send_messages = older_msgs
                                    if older_chars > 0:
                                        prior_think_dropped = True
                                        prior_think_chars_stripped = max(prior_think_chars_stripped, older_chars)
                                        sent_stripped_this_turn = True
                                    used_stage1 = True
                            if not used_stage1 and eligible:
                                stage2_indices = dropped_think_indices | set(eligible)
                                all_msgs, all_chars = _strip_prior_think_messages(
                                    transcript,
                                    force_indices=stage2_indices,
                                )
                                dropped_think_indices = stage2_indices
                                if all_chars > 0:
                                    send_messages = all_msgs
                                    prior_think_dropped = True
                                    prior_think_chars_stripped = max(prior_think_chars_stripped, all_chars)
                                    sent_stripped_this_turn = True

            def _invoke_with_bias_fallback(
                msgs_arg: List[Dict[str, Any]],
                eb_arg: Optional[Dict[str, Any]],
                bias_applied: bool,
            ) -> Dict[str, Any]:
                nonlocal effective_terminal_bias, cur_tool_choice, cur_tools
                try:
                    return _invoke_model(msgs_arg, cur_max_tokens, cur_tool_choice, eb_arg, cur_tools)
                except RuntimeError as bias_exc:
                    if bias_applied and _is_logit_bias_rejection_candidate(bias_exc):
                        clean_eb = copy.deepcopy(extra_body) if extra_body else None
                        fallback_tc = cur_tool_choice
                        fallback_tools = cur_tools
                        if synthesis_force_no_tools or synthetic_rejects >= 1:
                            if client_names_lower:
                                fallback_tools = client_only_tools
                            elif merged_tools:
                                fallback_tc = "none"
                        retry_resp = _invoke_model(msgs_arg, cur_max_tokens, fallback_tc, clean_eb, fallback_tools)
                        # Only disable terminal bias after the stripped retry actually succeeds
                        effective_terminal_bias = None
                        cur_tool_choice = fallback_tc
                        cur_tools = fallback_tools
                        if on_logit_bias_unsupported is not None:
                            try:
                                on_logit_bias_unsupported()
                            except Exception:
                                pass
                        return retry_resp
                    raise

            try:
                resp = _invoke_with_bias_fallback(send_messages, cur_extra_body, applied_terminal_bias)
            except RuntimeError as exc:
                if (
                    not legacy_loop_compat
                    and drop_mode != "never"
                    and _is_context_length_error(exc)
                ):
                    retry_msgs, retry_chars = _strip_prior_think_messages(
                        transcript,
                        include_non_tool_assistants=True,
                        keep_recent_tool_think=0,
                        internal_start_idx=initial_transcript_len,
                    )
                    if retry_chars > 0 and (not sent_stripped_this_turn or retry_msgs != send_messages):
                        prior_think_dropped = True
                        prior_think_strip_all = True
                        prior_think_chars_stripped = max(prior_think_chars_stripped, retry_chars)
                        send_messages = retry_msgs
                        retry_eb = copy.deepcopy(extra_body) if extra_body else None
                        retry_eb, retry_bias = _apply_terminal_bias(retry_eb)
                        resp = _invoke_with_bias_fallback(send_messages, retry_eb, retry_bias)
                    else:
                        raise
                else:
                    raise
            rounds += 1
            raw_responses.append(resp)

            usage = resp.get("usage") or {}
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            pdet = usage.get("prompt_tokens_details") or {}
            cached_ptok = int(pdet.get("cached_tokens") or usage.get("cached_tokens") or 0)
            if ptok > 0:
                last_prompt_tokens = ptok
                last_sent_chars = _messages_char_len(send_messages)
            prompt_tokens += ptok
            cached_prompt_tokens += cached_ptok
            completion_tokens += ctok
            total_tokens += int(usage.get("total_tokens") or (ptok + ctok))

            choices = resp.get("choices") or []
            if not choices:
                finish_reason = "empty_choices"
                error_count += 1
                break

            choice = choices[0]
            msg = choice.get("message") or {}
            finish_reason = str(choice.get("finish_reason") or "stop")
            final_content = msg.get("content")
            rc = msg.get("reasoning_content")
            if rc is None and isinstance(msg.get("reasoning"), str):
                rc = msg.get("reasoning")
            if rc is not None:
                final_reasoning = rc

            assistant_msg: Dict[str, Any] = {
                "role": msg.get("role") or "assistant",
                "content": final_content,
            }
            if rc is not None:
                assistant_msg["reasoning_content"] = rc
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                assistant_msg["tool_calls"] = copy.deepcopy(tool_calls)
            transcript.append(assistant_msg)

            # When internal tool calling was emergency-disarmed on a synthesis turn
            # (`synthesis_mode` + `synthesis_force_no_tools`), strip any complete or partial
            # `<tool_call>` protocol XML emitted out of in-context momentum regardless of
            # `finish_reason` (scoping to `omni_*` blocks when caller tools are present).
            disarmed_stripped = False
            if not legacy_loop_compat and synthesis_mode and synthesis_force_no_tools:
                cleaned_disarmed, disarmed_stripped = _strip_disarmed_tool_protocol_blocks(
                    final_content or "",
                    omni_only=bool(client_names_lower),
                )
                if disarmed_stripped:
                    protocol_tail_stripped = True
                    final_content = cleaned_disarmed
                    assistant_msg["content"] = cleaned_disarmed

            # Handle `finish_reason == "length"` truncations cleanly:
            # 1) ALWAYS strip any unclosed tool-call protocol tail (`<tool_call>`, `<function=`,
            #    `[TOOL_CALLS]`, `<|tool_call>`, Harmony `to=functions.*`), even on parallel
            #    tool-call turns where `tool_calls` is non-empty!
            # 2) If `not tool_calls` and remaining tokens exist (`max_tokens is None` or
            #    `rem_tokens > 0`) and we have not yet run the 1-shot synthesis rescue turn,
            #    enter `synthesis_mode` on:
            #    (a) unclosed tool protocol tail (with immediate `synthesis_force_no_tools = True`
            #        so even fresh Radiance 400 / ineffective `logit_bias` cannot bypass disarm!),
            #    (b) empty visible content (including inline-think), or
            #    (c) unclosed code fence (preserving KV-hot `tool_choice="auto"` for code fences).
            if not legacy_loop_compat and finish_reason == "length":
                cleaned_content, stripped_proto = _strip_unclosed_tool_protocol_tail(final_content or "")
                if stripped_proto:
                    protocol_tail_stripped = True
                    final_content = cleaned_content
                    assistant_msg["content"] = cleaned_content
                stripped_proto = stripped_proto or disarmed_stripped

                if (
                    not tool_calls
                    and length_rescue_turns < 1
                    and (max_tokens is None or (int(max_tokens) - completion_tokens) > 0)
                ):
                    if stripped_proto:
                        synthesis_mode = True
                        synthesis_force_no_tools = True
                        length_rescue_turns += 1
                        transcript.append(
                            {
                                "role": "user",
                                "content": "[status: tool-call token budget reached; provide your complete final answer directly now without calling tools]",
                            }
                        )
                        continue
                    if not _strip_inline_think(final_content or "").strip():
                        synthesis_mode = True
                        length_rescue_turns += 1
                        transcript.append(
                            {
                                "role": "user",
                                "content": "[status: reasoning cap reached; provide your complete final answer directly now without calling tools]",
                            }
                        )
                        continue
                    if _has_unclosed_code_fence(final_content or ""):
                        synthesis_mode = True
                        length_rescue_turns += 1
                        transcript.append(
                            {
                                "role": "user",
                                "content": "[status: output token cap reached mid-code-block; provide your complete, self-contained final answer directly now without calling tools]",
                            }
                        )
                        continue

            # Universal empty-content EOS-in-<think> recovery: when a reasoning model returns
            # finish_reason == "stop" with empty visible content and no tool calls after emitting
            # reasoning, perform ONE clean continuation turn so vis=0 answers are rescued cleanly.
            if (
                not legacy_loop_compat
                and not tool_calls
                and finish_reason == "stop"
                and eos_think_recoveries < 1
                and _has_empty_visible_with_reasoning(final_content, rc)
                and (max_tokens is None or (int(max_tokens) - completion_tokens) > 0)
            ):
                eos_think_recoveries += 1
                synthesis_mode = True
                transcript.append(
                    {
                        "role": "user",
                        "content": "Provide your final answer directly now.",
                    }
                )
                continue

            if not tool_calls:
                break

            # Partition calls strictly:
            # - Client/caller tools ALWAYS win and are NEVER intercepted.
            # - Active `omni_*` tools are executed internally.
            # - Disabled/unknown hallucinated tools (e.g. `omni_lua` under `omni_4_nolua`) stay
            #   internal and receive an in-loop tool error rather than leaking to callers!
            omni_calls: List[Dict[str, Any]] = []
            caller_calls: List[Dict[str, Any]] = []
            invalid_internal_calls: List[Dict[str, Any]] = []
            for tc in tool_calls:
                fn_obj = tc.get("function") or {}
                fn_name = str(fn_obj.get("name") or "")
                if fn_name.lower() in client_names_lower:
                    caller_calls.append(tc)
                elif fn_name in active_omni_names:
                    omni_calls.append(tc)
                else:
                    invalid_internal_calls.append(tc)

            if caller_calls:
                # Execute any co-occurring non-clashing omni_* calls so their tool_call_ids
                # have matching tool messages, while returning all caller_calls untouched.
                # After emergency disarm (`synthesis_force_no_tools`), never execute `omni_*`
                # calls — emit closed-phase responses for their IDs instead.
                for tc in omni_calls:
                    if not legacy_loop_compat and synthesis_force_no_tools:
                        tc_id = str(tc.get("id") or "")
                        fn_name = str((tc.get("function") or {}).get("name") or "")
                        transcript.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": fn_name,
                                "content": (
                                    "TOOL_EXECUTION_CLOSED: internal omni tool phase closed; "
                                    "caller tool calls are being returned directly."
                                ),
                            }
                        )
                        continue
                    t_res, is_err, dt, hit_memo = _execute_single_omni_call(
                        backend,
                        tc,
                        active_omni_names,
                        tool_timeout_s,
                        call_memo=None if legacy_loop_compat else call_memo,
                        max_output_bytes=0 if legacy_loop_compat else max_tool_output_bytes,
                    )
                    tool_exec_s += dt
                    fn_name = str((tc.get("function") or {}).get("name") or "")
                    tool_call_counts[fn_name] += 1
                    total_tool_calls += 1
                    if hit_memo:
                        memo_hits += 1
                    if is_err:
                        error_count += 1
                    transcript.append(t_res)
                for tc in invalid_internal_calls:
                    tc_id = str(tc.get("id") or "")
                    fn_name = str((tc.get("function") or {}).get("name") or "")
                    error_count += 1
                    transcript.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": (
                                f"ERROR: tool '{fn_name}' is disabled or unavailable; "
                                "use available tools or answer directly."
                            ),
                        }
                    )

                pending_client_tool_calls = copy.deepcopy(caller_calls)
                finish_reason = "client_tool_calls"
                break

            internal_calls = omni_calls + invalid_internal_calls

            if legacy_loop_compat:
                if tool_rounds >= max_tool_rounds:
                    finish_reason = "max_tool_rounds"
                    break
            else:
                # Zero-execution synthetic rejection fallback on terminal synthesis turn
                if synthesis_mode or (max_tool_rounds > 0 and tool_rounds >= max_tool_rounds):
                    if synthetic_rejects >= 1:
                        finish_reason = "max_tool_rounds"
                        break
                    synthetic_rejects += 1
                    synthesis_mode = True
                    synthesis_force_no_tools = True
                    for tc in internal_calls:
                        tc_id = str(tc.get("id") or "")
                        fn_name = str((tc.get("function") or {}).get("name") or "")
                        transcript.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": fn_name,
                                "content": (
                                    "TOOL_EXECUTION_CLOSED: tool phase complete; output your complete "
                                    "final answer directly now using results already gathered."
                                ),
                            }
                        )
                    continue

            rem_after = (int(max_tokens) - completion_tokens) if max_tokens is not None else None
            next_tool_rounds = tool_rounds + 1
            at_round_cap = max_tool_rounds > 0 and next_tool_rounds >= max_tool_rounds
            at_reserve_floor = (
                not legacy_loop_compat
                and rem_after is not None
                and reserve_floor > 0
                and rem_after <= reserve_floor
            )
            at_low_watermark = (
                not legacy_loop_compat
                and rem_after is not None
                and low_watermark > 0
                and rem_after < low_watermark
            )

            for idx_tc, tc in enumerate(internal_calls):
                fn_name = str((tc.get("function") or {}).get("name") or "")
                if fn_name in active_omni_names:
                    t_res, is_err, dt, hit_memo = _execute_single_omni_call(
                        backend,
                        tc,
                        active_omni_names,
                        tool_timeout_s,
                        call_memo=None if legacy_loop_compat else call_memo,
                        max_output_bytes=0 if legacy_loop_compat else max_tool_output_bytes,
                    )
                    tool_exec_s += dt
                    tool_call_counts[fn_name] += 1
                    total_tool_calls += 1
                    if hit_memo:
                        memo_hits += 1
                    if is_err:
                        error_count += 1
                else:
                    tc_id = str(tc.get("id") or "")
                    is_err = True
                    error_count += 1
                    t_res = {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": (
                            f"ERROR: tool '{fn_name}' is disabled or unavailable; "
                            "use available tools or answer directly."
                        ),
                    }

                if not legacy_loop_compat:
                    # Neutral consecutive-error circuit breaker (>= 2 consecutive errors on same tool)
                    soft_err = _is_soft_tool_error(fn_name, str(t_res.get("content") or ""), is_err)
                    if soft_err:
                        consec_err_by_tool[fn_name] = consec_err_by_tool.get(fn_name, 0) + 1
                        if consec_err_by_tool[fn_name] >= 2:
                            t_res["content"] = (
                                str(t_res["content"]).rstrip()
                                + f"\n[status: {consec_err_by_tool[fn_name]} consecutive errors on {fn_name}; "
                                "use a different approach or synthesize your answer]"
                            )
                    else:
                        consec_err_by_tool[fn_name] = 0

                    # Low-watermark-only compact status notice on the last tool output of the turn
                    if idx_tc == len(internal_calls) - 1:
                        if at_round_cap or at_reserve_floor:
                            synthesis_mode = True
                            t_res["content"] = (
                                str(t_res["content"]).rstrip()
                                + "\n[status: tool phase complete; provide your complete final answer directly now]"
                            )
                        elif at_low_watermark:
                            t_res["content"] = (
                                str(t_res["content"]).rstrip()
                                + "\n[status: low token budget remaining; synthesize your final answer soon]"
                            )

                transcript.append(t_res)

            tool_rounds = next_tool_rounds
    finally:
        if owns_backend and backend is not None:
            backend.close()

    return {
        "content": final_content,
        "reasoning_content": final_reasoning,
        "finish_reason": finish_reason,
        "lat_s": round(time.perf_counter() - t0, 4),
        "tool_exec_s": round(tool_exec_s, 4),
        "rounds": rounds,
        "tool_rounds": tool_rounds,
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_prompt_tokens,
        "fresh_prompt_tokens": max(0, prompt_tokens - cached_prompt_tokens),
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tool_calls_total": total_tool_calls,
        "tool_call_counts": dict(tool_call_counts),
        "error_count": error_count,
        "memo_hits": memo_hits,
        "synthetic_rejects": synthetic_rejects,
        "eos_think_recoveries": eos_think_recoveries,
        "length_rescue_turns": length_rescue_turns,
        "protocol_tail_stripped": protocol_tail_stripped,
        "prior_think_dropped": prior_think_dropped,
        "prior_think_chars_stripped": prior_think_chars_stripped,
        "pending_client_tool_calls": pending_client_tool_calls,
        "overridden_omni_tools": sorted(overridden_omni_names),
        "active_omni_tools": sorted(active_omni_names),
        "schema_tokens": estimate_schema_tokens(merged_tools),
        "transcript": transcript,
        "raw_responses": raw_responses,
    }


def _execute_single_omni_call(
    backend: CoprocBackend,
    tool_call: Dict[str, Any],
    active_omni_names: Set[str],
    tool_timeout_s: float,
    *,
    call_memo: Optional[Dict[str, Tuple[str, bool]]] = None,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> Tuple[Dict[str, Any], bool, float, bool]:
    tc_id = str(tool_call.get("id") or "")
    fn_obj = tool_call.get("function") or {}
    fn_name = str(fn_obj.get("name") or "")
    raw_args = fn_obj.get("arguments")

    t0 = time.perf_counter()
    parsed_args, parse_err = _parse_tool_arguments(raw_args)
    if parse_err is not None or parsed_args is None:
        return (
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": f"ERROR: {parse_err}",
            },
            True,
            time.perf_counter() - t0,
            False,
        )

    memo_key: Optional[str] = None
    if call_memo is not None:
        memo_key = _canonical_call_key(fn_name, parsed_args)
        if memo_key in call_memo:
            cached_text, cached_err = call_memo[memo_key]
            return (
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": cached_text + "\n[cached duplicate call; reuse existing result above]",
                },
                cached_err,
                0.0,
                True,
            )

    try:
        res = backend.call_tool(
            fn_name,
            parsed_args,
            allowed_tools=tuple(active_omni_names),
            timeout_s=tool_timeout_s,
        )
        text = str(res["text"])
        if max_output_bytes > 0:
            text, _ = _cap_output_head_tail(text, max_output_bytes)
        is_err = bool(res["is_error"])
        if call_memo is not None and memo_key is not None:
            call_memo[memo_key] = (text, is_err)
        return (
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": text,
            },
            is_err,
            time.perf_counter() - t0,
            False,
        )
    except (CoprocValidationError, CoprocTimeoutError, CoprocBackendError) as exc:
        return (
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": f"ERROR: {exc}",
            },
            True,
            time.perf_counter() - t0,
            False,
        )
