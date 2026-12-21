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
    "DEFAULT_FINAL_ANSWER_RESERVE_TOKENS",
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

DEFAULT_FINAL_ANSWER_RESERVE_TOKENS: int = 4096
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

# Step B (`core5_scoped_v3`): strictly general, real-agentic-safe tool descriptions + ~125-token contract.
CORE5_SCOPED_V3_DESCRIPTIONS: Dict[str, str] = {
    "omni_kb_search": (
        "BM25 search across the offline primary-source reference library (returns doc_id, pack, "
        "titles, and snippets across technical, scientific, and domain standards/reference manuals). "
        "Use ONLY when exact external technical specs, API signatures, RFCs, constants, "
        "standards, or authoritative reference docs are needed. Built-in packs are indexed in "
        "English — translate non-English queries to English or Latin/scientific terms when "
        "searching, note country/jurisdiction on law or finance topics, and answer in the "
        "user's language. Skip for creative writing, editing, emails, resumes, itineraries, "
        "translation, personal advice, brainstorming, conceptual meta-questions about chat/prompt "
        "syntax, casual chat, opinions, general history, politics, everyday knowledge, or "
        "self-contained formatting/text-transformation tasks."
    ),
    "omni_kb_get": (
        "Fetch full offline reference doc(s) by exact doc_id (or batch doc_ids up to 6) with "
        "LINKS neighbor IDs for multi-hop lookup. Use ONLY with doc IDs from omni_kb_search or "
        "LINKS when exact external specs, APIs, constants, or standards are needed."
    ),
    "omni_math": (
        "Exact arbitrary-precision numeric math, units, number theory, and matrix evaluator. "
        "Use ONLY for non-trivial numerical calculations or unit conversions; skip trivial "
        "arithmetic, word/character counting, casual chat, or pure writing/formatting prompts."
    ),
    "omni_sym": (
        "Symbolic algebra/CAS (simplify, expand, diff, integrate, solve, solve_sys, factor). "
        "Use ONLY for non-trivial symbolic algebra or equation solving; skip trivial arithmetic "
        "or casual chat."
    ),
    "omni_lua": (
        "Lua 5.4 sandbox: math, string, table, utf8, bit32, io.write, tohex/fromhex; no "
        "files/network/os. Use ONLY for non-trivial enumeration, DP, combinatorics, algorithm "
        "prototyping, or algorithmic verification; never to draft, edit, or check prose or "
        "formatting. Do NOT call for creative writing or pure formatting/word/letter-count "
        "style constraints, translation, or ordinary prose."
    ),
}

CORE5_SCOPED_V3_SYSTEM_CONTRACT: str = (
    "Tool & response guidelines:\n"
    "- Skip tools when unnecessary: Answer directly with zero tool calls for pure writing, "
    "editing, translation, brainstorming, advice, general-knowledge, or formatting/length/"
    "word-count/letter-count/casing/punctuation requests where no external API docs, code "
    "verification, or non-trivial computation is needed.\n"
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
    client_tools_exclusive: bool = False,
    domain_overrides: Optional[Iterable[str]] = None,
    legacy_mode: bool = False,
    kb_enabled: bool = True,
) -> Dict[str, Any]:
    """Compute merged tool schemas and exact client-vs-omni execution routing.

    Rules:
      1. Client/local tools ALWAYS win on any name clash (case-insensitive).
      2. When `client_tools_exclusive=True` and `client_tools` is non-empty,
         ALL `omni_*` tools are omitted so only caller-supplied tools are active.
      3. Explicit `domain_overrides` (e.g. `["math"]` or `["omni_math"]`) omit
         matching `omni_*` tools.
      4. When `yield_on_client_tools=True` and `client_tools` is non-empty,
         overlapping `omni_*` capability classes (e.g., client `bash`/`run_script`
         -> `omni_lua`, `math_factorial` -> `omni_math`) are automatically yielded
         so the client tool owns that capability cleanly.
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
    if client_tools_exclusive and client_list:
        suppressed.update(TOOL_SPECS.keys())
    elif yield_on_client_tools and client_list:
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
    client_tools_exclusive: bool = False,
    domain_overrides: Optional[Iterable[str]] = None,
    kb_enabled: bool = True,
) -> List[Dict[str, Any]]:
    """Merge caller `client_tools` with `omni_*` tools; client tools ALWAYS win on clash."""
    return resolve_tool_routing(
        client_tools=client_tools,
        profile=profile,
        yield_on_client_tools=yield_on_client_tools,
        client_tools_exclusive=client_tools_exclusive,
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
    """Legacy dynamic synthesis reserve floor (retained unchanged for backward compatibility)."""
    if max_tokens is None or max_tokens <= 0:
        return 0
    if max_tokens >= 4096:
        return max(2560, min(4096, int(0.22 * max_tokens)))
    return max(256, min(int(0.22 * max_tokens), int(0.40 * max_tokens)))


def _compute_effective_reserve(
    max_tokens: Optional[int],
    final_answer_reserve_tokens: int = DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
) -> int:
    """Compute effective remaining-token reserve below which new `omni_*` rounds stop.

    - Returns 0 (disabled) when `max_tokens` is None/<=0 or `final_answer_reserve_tokens <= 0`.
    - For large budgets (`max_tokens >= 2 * reserve`, e.g. 8192/16384 with reserve=4096),
      enforces exact `final_answer_reserve_tokens`.
    - For smaller budgets (`max_tokens < 2 * reserve`, including `max_tokens <= reserve` such
      as 1024/2048/4096), smoothly clamps to `min(reserve, max_tokens // 2)` so round 1 is
      never falsely blocked and short-budget requests still get tool rounds + synthesis headroom.
    """
    if max_tokens is None or max_tokens <= 0 or final_answer_reserve_tokens <= 0:
        return 0
    return min(int(final_answer_reserve_tokens), int(max_tokens) // 2)


def _safe_nonneg_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return max(0, int(val))
    except (TypeError, ValueError, OverflowError):
        return None


def _estimate_message_completion_tokens(msg: Dict[str, Any]) -> int:
    """Conservative ceil(utf8_bytes / 4) fallback used when upstream omits
    `usage.completion_tokens` (or emits placeholder 0 on non-empty output)."""
    total_bytes = 0

    def _add_field_val(val: Any) -> None:
        nonlocal total_bytes
        if isinstance(val, str) and val:
            total_bytes += len(val.encode("utf-8", errors="replace"))
        elif isinstance(val, list) and val:
            try:
                total_bytes += len(
                    json.dumps(val, ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="replace")
                )
            except Exception:
                total_bytes += len(str(val).encode("utf-8", errors="replace"))

    _add_field_val(msg.get("content"))
    # Avoid double-counting aliased reasoning fields (`reasoning_content` vs `reasoning`)
    rc_val = msg.get("reasoning_content")
    if rc_val:
        _add_field_val(rc_val)
    else:
        _add_field_val(msg.get("reasoning"))
    tcs = msg.get("tool_calls")
    if tcs:
        try:
            total_bytes += len(
                json.dumps(tcs, ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="replace")
            )
        except Exception:
            total_bytes += len(str(tcs).encode("utf-8", errors="replace"))
    if total_bytes <= 0:
        return 0
    return max(1, (total_bytes + 3) // 4)


def _sanitize_synthesis_tool_choice(
    tool_choice: Optional[Any],
    remaining_tools: Sequence[Dict[str, Any]],
    *,
    disallowed_names_lower: Optional[Set[str]] = None,
) -> Optional[Any]:
    """Ensure `tool_choice` stays valid and non-forcing on synthesis turns."""
    if not remaining_tools:
        return None
    if tool_choice is None or tool_choice == "required":
        return "auto"
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        target = fn.get("name") if isinstance(fn, dict) else tool_choice.get("name")
        if isinstance(target, str):
            t_low = target.strip().lower()
            remaining_names = {_extract_tool_name(t).lower() for t in remaining_tools}
            if t_low not in remaining_names or (disallowed_names_lower and t_low in disallowed_names_lower):
                return "auto"
    return tool_choice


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


_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL)
_CONTEXT_LIMIT_ERR_RE = re.compile(
    r"(?:context_length_exceeded|maximum\s+context\s+length|exceeds?\s+(?:the\s+)?(?:max(?:imum)?\s+)?context|"
    r"context\s+(?:window|length)\s+(?:exceeded|limit|overflow)|prompt\s+is\s+too\s+long|too\s+many\s+(?:input\s+)?tokens)",
    re.IGNORECASE,
)


def _normalize_drop_prior_think(value: str | bool) -> str:
    if isinstance(value, bool):
        return "always" if value else "never"
    mode = str(value or "auto").strip().lower()
    if mode not in ("auto", "always", "never"):
        raise ValueError(f"drop_prior_think must be 'auto', 'always', or 'never', got {value!r}")
    return mode


def _has_empty_visible_with_reasoning(content: Optional[str], reasoning_content: Optional[str]) -> bool:
    """Return True when the assistant produced reasoning but zero visible final text."""
    vis = (content or "").strip()
    if not vis:
        return bool((reasoning_content or "").strip())
    if "<think>" in vis:
        stripped = _CLOSED_THINK_RE.sub("", vis)
        stripped = _UNCLOSED_THINK_RE.sub("", stripped).strip()
        if not stripped and len(vis) > len("<think>"):
            return True
    return False


def _strip_prior_think_messages(
    messages: Sequence[Dict[str, Any]],
    *,
    include_non_tool_assistants: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Return a copy of `messages` with stale `<think>` / `reasoning_content` stripped from
    completed prior tool rounds (preserving all `tool_calls`, visible content, and tool results)."""
    out: List[Dict[str, Any]] = []
    chars_stripped = 0
    last_idx = len(messages) - 1
    for idx, orig in enumerate(messages):
        m = copy.deepcopy(orig)
        if m.get("role") == "assistant" and idx < last_idx:
            is_tool_turn = bool(m.get("tool_calls"))
            if is_tool_turn or include_non_tool_assistants:
                rc = m.pop("reasoning_content", None)
                if isinstance(rc, str) and rc:
                    chars_stripped += len(rc)
                c = m.get("content")
                if isinstance(c, str) and "<think>" in c:
                    cleaned = _CLOSED_THINK_RE.sub("", c)
                    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
                    if len(cleaned) < len(c):
                        chars_stripped += len(c) - len(cleaned)
                        m["content"] = cleaned
        out.append(m)
    return out, chars_stripped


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
    client_tools_exclusive: bool = False,
    domain_overrides: Optional[Iterable[str]] = None,
    max_tool_rounds: int = 8,
    final_answer_reserve_tokens: int = DEFAULT_FINAL_ANSWER_RESERVE_TOKENS,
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
    legacy_loop_compat: bool = False,
    drop_prior_think: str | bool = "auto",
    max_model_len: Optional[int] = None,
    kb_enabled: Optional[bool] = None,
    enable_packs: Optional[str | Sequence[str]] = None,
    disable_packs: Optional[str | Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run a bounded multi-turn OpenAI tool-execution loop with `omni_*` coprocessors.

    Step A runtime guarantees (when `legacy_loop_compat=False`, default):
      - `tools` + `tool_choice="auto"` stay byte-identical across ALL turns (NEVER strips
        `tools` or switches to `tool_choice="none"`), keeping the parser armed and KV cache hot.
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
    if isinstance(final_answer_reserve_tokens, bool) or int(final_answer_reserve_tokens) < 0:
        raise ValueError("final_answer_reserve_tokens must be a non-negative integer")
    final_answer_reserve_tokens = int(final_answer_reserve_tokens)
    if max_tokens is not None:
        if isinstance(max_tokens, bool):
            raise ValueError("max_tokens must be a positive integer or None")
        max_tokens = int(max_tokens)
        if max_tokens <= 0:
            raise ValueError("max_tokens must be > 0 or None")
    drop_mode = _normalize_drop_prior_think(drop_prior_think)

    if kb_enabled is None:
        eff_kb_enabled = getattr(backend, "kb_enabled", parse_kb_enabled()) if backend is not None else parse_kb_enabled()
    else:
        eff_kb_enabled = bool(kb_enabled)

    routing = resolve_tool_routing(
        client_tools=client_tools,
        profile=profile,
        yield_on_client_tools=yield_on_client_tools,
        client_tools_exclusive=client_tools_exclusive,
        domain_overrides=domain_overrides,
        legacy_mode=legacy_loop_compat,
        kb_enabled=eff_kb_enabled,
    )
    merged_tools: List[Dict[str, Any]] = routing["tools"]
    active_omni_names: Set[str] = routing["active_omni_names"]
    client_names_lower: Set[str] = routing["client_tool_names_lower"]
    overridden_omni_names: Set[str] = routing["overridden_omni_names"]

    # When max_tool_rounds == 0, disable built-in omni_* tool dispatch up front so callers
    # do not pay schema prefill or a wasted synthetic-rejection turn.
    if max_tool_rounds == 0 and active_omni_names:
        merged_tools = [t for t in merged_tools if _extract_tool_name(t) not in active_omni_names]
        overridden_omni_names = overridden_omni_names | set(active_omni_names)
        active_omni_names = set()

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
    raw_responses: List[Dict[str, Any]] = []
    tool_call_counts: collections.Counter[str] = collections.Counter()
    total_tool_calls = 0
    error_count = 0
    memo_hits = 0
    synthetic_rejects = 0
    eos_think_recoveries = 0
    prior_think_dropped = False
    prior_think_strip_all = False
    prior_think_chars_stripped = 0
    last_prompt_tokens = 0
    last_sent_chars = 0
    tool_exec_s = 0.0
    prompt_tokens = 0
    cached_prompt_tokens = 0
    completion_tokens = 0
    budget_used_tokens = 0
    total_tokens = 0
    rounds = 0
    tool_rounds = 0
    final_content: Optional[str] = None
    final_reasoning: Optional[str] = None
    finish_reason = "stop"
    pending_client_tool_calls: List[Dict[str, Any]] = []

    effective_reserve = (
        0 if legacy_loop_compat else _compute_effective_reserve(max_tokens, final_answer_reserve_tokens)
    )
    low_watermark = int(1.6 * effective_reserve) if effective_reserve > 0 else 0
    synthesis_tools: List[Dict[str, Any]] = [
        t for t in merged_tools if _extract_tool_name(t) not in active_omni_names
    ]
    synthesis_mode = False
    budget_synthesis = False
    budget_synthesis_triggered = False
    call_memo: Dict[str, Tuple[str, bool]] = {}
    consec_err_by_tool: Dict[str, int] = {}

    def _invoke_model(
        cur_messages: List[Dict[str, Any]],
        cur_tools: List[Dict[str, Any]],
        cur_max_tokens: Optional[int],
        cur_tool_choice: Optional[Any],
        cur_extra_body: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if completion_fn is not None:
            try:
                return completion_fn(
                    messages=cur_messages,
                    tools=cur_tools,
                    tool_choice=cur_tool_choice,
                    model=model,
                    temperature=temperature,
                    max_tokens=cur_max_tokens,
                    extra_body=cur_extra_body,
                )
            except TypeError:
                return completion_fn(
                    messages=cur_messages,
                    tools=cur_tools,
                    model=model,
                    temperature=temperature,
                    max_tokens=cur_max_tokens,
                )
        return chat_completions_request(
            base_url=base_url,
            model=model,
            messages=cur_messages,
            tools=cur_tools,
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
                rem_tokens = int(max_tokens) - budget_used_tokens
                if rem_tokens <= 0:
                    finish_reason = "length"
                    break
                if (
                    not legacy_loop_compat
                    and not budget_synthesis
                    and effective_reserve > 0
                    and active_omni_names
                    and rem_tokens < effective_reserve
                ):
                    budget_synthesis = True
                    synthesis_mode = True
                    budget_synthesis_triggered = True
                cur_max_tokens = rem_tokens

            cur_extra_body = dict(extra_body) if extra_body else None

            if budget_synthesis:
                # Strip all built-in omni_* tool schemas so upstream performs a clean final synthesis turn.
                cur_tools = synthesis_tools
                cur_tool_choice = _sanitize_synthesis_tool_choice(tool_choice, cur_tools)
            else:
                cur_tools = merged_tools
                if legacy_loop_compat:
                    cur_tool_choice = tool_choice
                    if (
                        tool_rounds >= max_tool_rounds
                        and not client_names_lower
                        and tool_choice is None
                    ):
                        cur_tool_choice = "none"
                elif synthesis_mode:
                    cur_tool_choice = _sanitize_synthesis_tool_choice(
                        tool_choice,
                        cur_tools,
                        disallowed_names_lower={n.lower() for n in active_omni_names},
                    )
                else:
                    cur_tool_choice = tool_choice if tool_choice is not None else ("auto" if cur_tools else None)

            if not legacy_loop_compat and synthesis_mode and terminal_tool_logit_bias and not client_names_lower:
                cur_extra_body = dict(cur_extra_body or {})
                lb = dict(cur_extra_body.get("logit_bias") or {})
                lb.update(terminal_tool_logit_bias)
                cur_extra_body["logit_bias"] = lb

            send_messages: List[Dict[str, Any]] = transcript
            sent_stripped_this_turn = False
            if not legacy_loop_compat and drop_mode != "never" and len(transcript) > 1:
                should_strip = drop_mode == "always" or prior_think_dropped
                if not should_strip and drop_mode == "auto" and max_model_len is not None and max_model_len > 0:
                    cur_chars = _messages_char_len(transcript)
                    if last_prompt_tokens > 0:
                        est_ptok = last_prompt_tokens + max(0, cur_chars - last_sent_chars) // 3
                    else:
                        schema_est = int((estimate_schema_tokens(cur_tools) or {}).get("est_tokens") or 0)
                        est_ptok = cur_chars // 3 + schema_est
                    if est_ptok + int(cur_max_tokens or 0) >= int(0.85 * max_model_len):
                        should_strip = True
                        prior_think_dropped = True
                if should_strip:
                    stripped_msgs, stripped_chars = _strip_prior_think_messages(
                        transcript, include_non_tool_assistants=prior_think_strip_all
                    )
                    if stripped_chars > 0:
                        send_messages = stripped_msgs
                        prior_think_dropped = True
                        prior_think_chars_stripped = max(prior_think_chars_stripped, stripped_chars)
                        sent_stripped_this_turn = True

            try:
                resp = _invoke_model(send_messages, cur_tools, cur_max_tokens, cur_tool_choice, cur_extra_body)
            except RuntimeError as exc:
                if (
                    not legacy_loop_compat
                    and drop_mode != "never"
                    and _is_context_length_error(exc)
                ):
                    retry_msgs, retry_chars = _strip_prior_think_messages(
                        transcript, include_non_tool_assistants=True
                    )
                    if retry_chars > 0 and (not sent_stripped_this_turn or retry_msgs != send_messages):
                        prior_think_dropped = True
                        prior_think_strip_all = True
                        prior_think_chars_stripped = max(prior_think_chars_stripped, retry_chars)
                        send_messages = retry_msgs
                        resp = _invoke_model(
                            send_messages, cur_tools, cur_max_tokens, cur_tool_choice, cur_extra_body
                        )
                    else:
                        raise
                else:
                    raise
            rounds += 1
            raw_responses.append(resp)

            choices = resp.get("choices") or []
            choice = choices[0] if choices else {}
            msg = choice.get("message") or {}

            usage = resp.get("usage")
            usage_dict = usage if isinstance(usage, dict) else {}
            ptok = _safe_nonneg_int(usage_dict.get("prompt_tokens")) or 0
            parsed_ctok = _safe_nonneg_int(usage_dict.get("completion_tokens"))
            est_ctok = _estimate_message_completion_tokens(msg)
            if parsed_ctok is not None:
                ctok = parsed_ctok
                # Guard against placeholder completion_tokens=0 on non-empty outputs
                turn_budget_tokens = ctok if (ctok > 0 or est_ctok == 0) else est_ctok
            else:
                ctok = 0
                turn_budget_tokens = est_ctok
            pdet = usage_dict.get("prompt_tokens_details")
            pdet_dict = pdet if isinstance(pdet, dict) else {}
            cached_ptok = _safe_nonneg_int(pdet_dict.get("cached_tokens"))
            if cached_ptok is None:
                cached_ptok = _safe_nonneg_int(usage_dict.get("cached_tokens")) or 0
            if ptok > 0:
                last_prompt_tokens = ptok
                last_sent_chars = _messages_char_len(send_messages)
            prompt_tokens += ptok
            cached_prompt_tokens += cached_ptok
            completion_tokens += ctok
            budget_used_tokens += turn_budget_tokens
            parsed_total = _safe_nonneg_int(usage_dict.get("total_tokens"))
            total_tokens += parsed_total if parsed_total is not None else (ptok + ctok)

            if not choices:
                finish_reason = "empty_choices"
                error_count += 1
                break

            finish_reason = str(choice.get("finish_reason") or "stop")
            final_content = msg.get("content")
            rc = msg.get("reasoning_content")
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

            # Universal empty-content EOS-in-<think> recovery: when a reasoning model returns
            # finish_reason == "stop" with empty visible content and no tool calls after emitting
            # reasoning, perform ONE clean continuation turn so vis=0 answers are rescued cleanly.
            if (
                not legacy_loop_compat
                and not tool_calls
                and finish_reason == "stop"
                and eos_think_recoveries < 1
                and _has_empty_visible_with_reasoning(final_content, rc)
                and (max_tokens is None or (int(max_tokens) - budget_used_tokens) > 0)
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

            # Partition calls strictly: client tools are NEVER intercepted!
            omni_calls: List[Dict[str, Any]] = []
            caller_calls: List[Dict[str, Any]] = []
            for tc in tool_calls:
                fn_obj = tc.get("function") or {}
                fn_name = str(fn_obj.get("name") or "")
                if fn_name in active_omni_names and fn_name.lower() not in client_names_lower:
                    omni_calls.append(tc)
                else:
                    caller_calls.append(tc)

            rem_after = (int(max_tokens) - budget_used_tokens) if max_tokens is not None else None

            if caller_calls:
                # Execute any co-occurring non-clashing omni_* calls ONLY when tool execution
                # is still permitted; otherwise attach synthetic closed tool results so
                # transcript tool_call_ids remain matched.
                suppress_mixed_omni = (
                    budget_synthesis
                    or synthesis_mode
                    or (tool_rounds >= max_tool_rounds)
                    or (rem_after is not None and rem_after <= 0)
                )
                if not suppress_mixed_omni:
                    for tc in omni_calls:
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
                else:
                    for tc in omni_calls:
                        tc_id = str(tc.get("id") or "")
                        fn_name = str((tc.get("function") or {}).get("name") or "")
                        transcript.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": fn_name,
                                "content": "TOOL_EXECUTION_CLOSED: omni_* tool execution closed for this turn.",
                            }
                        )

                pending_client_tool_calls = copy.deepcopy(caller_calls)
                finish_reason = "client_tool_calls"
                break

            if rem_after is not None and rem_after <= 0:
                finish_reason = "length"
                break

            if legacy_loop_compat:
                if tool_rounds >= max_tool_rounds:
                    finish_reason = "max_tool_rounds"
                    break
            else:
                # Zero-execution synthetic rejection fallback on terminal synthesis / budget-exhausted turn
                if budget_synthesis or synthesis_mode or (tool_rounds >= max_tool_rounds):
                    if synthetic_rejects >= 1:
                        finish_reason = "length" if budget_synthesis else "max_tool_rounds"
                        break
                    synthetic_rejects += 1
                    synthesis_mode = True
                    for tc in omni_calls:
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

            next_tool_rounds = tool_rounds + 1
            at_round_cap = next_tool_rounds >= max_tool_rounds
            at_budget_reserve = (
                not legacy_loop_compat
                and rem_after is not None
                and effective_reserve > 0
                and rem_after < effective_reserve
            )
            at_low_watermark = (
                not legacy_loop_compat
                and rem_after is not None
                and low_watermark > 0
                and rem_after < low_watermark
            )

            for idx_tc, tc in enumerate(omni_calls):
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

                    # Inject brief synthesis nudge ONLY after tool results were just appended
                    if idx_tc == len(omni_calls) - 1:
                        if at_budget_reserve:
                            budget_synthesis = True
                            synthesis_mode = True
                            budget_synthesis_triggered = True
                            t_res["content"] = (
                                str(t_res["content"]).rstrip()
                                + "\n[status: tool phase complete; provide your complete final answer directly now]"
                            )
                        elif at_round_cap:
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
        "budget_used_tokens": budget_used_tokens,
        "total_tokens": total_tokens,
        "tool_calls_total": total_tool_calls,
        "tool_call_counts": dict(tool_call_counts),
        "error_count": error_count,
        "memo_hits": memo_hits,
        "synthetic_rejects": synthetic_rejects,
        "eos_think_recoveries": eos_think_recoveries,
        "budget_synthesis_triggered": budget_synthesis_triggered,
        "final_answer_reserve_tokens": effective_reserve,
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
