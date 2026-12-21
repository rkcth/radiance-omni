"""Pure-stdlib persistent warm wrapper around `cos_exec_cli` for `radiance-coproc-mcp`.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))

Exposes all 7 offline coprocessors and all mounted primary-source `.skillpack`s
under compact, typed `omni_*` tools (`^[a-zA-Z0-9_-]{1,64}$`, zero dots).

Key protocol findings from `cos_exec_cli.cpp` & `core/coproc/`:
- `CosTurnLedger` enforces a per-turn call cap (default 8) and duplicate-call
  breaker; sending `RESET` before each `EXEC` recreates the lightweight
  `CoprocSession` over the warm in-memory `CoprocBus`/`KbSnapshot` in ~50 us
  with zero KB reindexing.
- `MathCoprocessor` (`<math>`) implements BOTH exact arbitrary-precision numeric
  math AND symbolic CAS (`simplify`, `expand`, `diff`, `integrate`, `solve`,
  `solve_sys`, `factor`, matrix ops), while `<sym>` is the codebase symbol index;
  therefore `omni_sym` routes to `EXEC math\t<expr>`.
- `MusicCoprocessor` (`<music>`) expects a command prefix (`verify_mxml`,
  `chord`, `scale`, `satb`, `verify_abc`, `abc2mxml`, ...); raw MusicXML inputs
  starting with `<` are automatically prefixed with `verify_mxml `.
"""

from __future__ import annotations

import collections
import json
import os
import re
import resource
import select
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "CORE_TOOL_NAMES",
    "ALL_TOOL_NAMES",
    "KB_TOOL_NAMES",
    "TOOL_SPECS",
    "TOOL_NAME_RE",
    "DEFAULT_CLI_BIN",
    "DEFAULT_KB_PATH",
    "DEFAULT_SKILLPACKS_DIR",
    "discover_cli_bin",
    "discover_kb_path",
    "discover_skillpacks_dir",
    "parse_kb_enabled",
    "parse_pack_csv",
    "CoprocBackendError",
    "CoprocValidationError",
    "CoprocTimeoutError",
    "CoprocBackend",
    "get_tool_specs",
    "get_mcp_tools",
    "estimate_schema_tokens",
]

_PKG_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _PKG_DIR.parent


def _is_valid_kb_dir(p: Path) -> bool:
    """Return True if `p` is an unpacked coproc_kb directory (not just a tarball stub)."""
    try:
        if not p.is_dir():
            return False
        if (p / "en").is_dir() and any((p / "en").glob("*.jsonl")):
            return True
        return any(p.glob("*.jsonl"))
    except OSError:
        return False


def _is_valid_skillpacks_dir(p: Path) -> bool:
    """Return True if `p` contains at least one `.skillpack` directory with `manifest.json`."""
    if not p.is_dir():
        return False
    try:
        for child in p.iterdir():
            if child.is_dir() and (child / "manifest.json").is_file():
                return True
    except OSError:
        return False
    return False


def discover_cli_bin(*, pkg_dir: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> Path:
    """Zero-flag auto-discovery for `cos_exec_cli` across env, installed prefix, PATH, and repo."""
    e = os.environ if env is None else env
    pdir = _PKG_DIR if pkg_dir is None else Path(pkg_dir).resolve()

    explicit = (e.get("RADIANCE_COS_EXEC_CLI") or "").strip()
    if explicit:
        return Path(explicit)

    candidates: List[Path] = []
    rad_home = (e.get("RADIANCE_HOME") or "").strip()
    if rad_home:
        rh = Path(rad_home)
        candidates.extend([
            rh / "bin" / "cos_exec_cli",
            rh.parent / "bin" / "cos_exec_cli",
            rh.parent.parent / "bin" / "cos_exec_cli",
        ])

    # Installed layout: <prefix>/share/radiance/radiance_coproc_mcp -> <prefix>/bin/cos_exec_cli
    # Dev layout: <root>/radiance_coproc_mcp -> <root>/bin/cos_exec_cli
    # Source repo layout: <repo>/tools/radiance_coproc_mcp -> <repo>/build/bin/cos_exec_cli
    candidates.extend([
        pdir.parent / "bin" / "cos_exec_cli",
        pdir.parent.parent / "bin" / "cos_exec_cli",
        pdir.parent.parent.parent / "bin" / "cos_exec_cli",
        pdir.parent.parent / "build" / "bin" / "cos_exec_cli",
    ])

    which_cli = shutil.which("cos_exec_cli")
    if which_cli:
        candidates.append(Path(which_cli))

    candidates.extend([
        Path("/opt/radiance/bin/cos_exec_cli"),
        Path("/usr/local/bin/cos_exec_cli"),
        Path("/usr/bin/cos_exec_cli"),
    ])

    for cand in candidates:
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
        except OSError:
            continue
    return pdir.parent / "bin" / "cos_exec_cli"


def discover_kb_path(
    *,
    pkg_dir: Optional[Path] = None,
    cli_bin: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> Path:
    """Zero-flag auto-discovery for unpacked `coproc_kb/` across env, prefix, and repo."""
    e = os.environ if env is None else env
    pdir = _PKG_DIR if pkg_dir is None else Path(pkg_dir).resolve()

    explicit = (e.get("RADIANCE_KB_PATH") or "").strip()
    if explicit:
        return Path(explicit)

    candidates: List[Path] = []
    rad_home = (e.get("RADIANCE_HOME") or "").strip()
    if rad_home:
        candidates.append(Path(rad_home) / "coproc_kb")

    resolved_cli = cli_bin if cli_bin is not None else discover_cli_bin(pkg_dir=pdir, env=e)
    if resolved_cli is not None:
        try:
            bdir = Path(resolved_cli).resolve().parent
            candidates.extend([
                bdir.parent / "share" / "radiance" / "coproc_kb",
                bdir.parent / "radiance_home" / "coproc_kb",
                bdir.parent / "coproc_kb",
            ])
        except OSError:
            pass

    candidates.extend([
        pdir.parent / "coproc_kb",
        pdir.parent.parent / "share" / "radiance" / "coproc_kb",
        pdir.parent.parent / "build" / "radiance_home" / "coproc_kb",
        pdir.parent.parent / "data" / "coproc_kb",
        Path("/opt/radiance/share/radiance/coproc_kb"),
        Path("/usr/local/share/radiance/coproc_kb"),
        Path("/usr/share/radiance/coproc_kb"),
    ])

    for cand in candidates:
        if _is_valid_kb_dir(cand):
            return cand
    return pdir.parent / "coproc_kb"


def discover_skillpacks_dir(
    *,
    pkg_dir: Optional[Path] = None,
    cli_bin: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> Path:
    """Zero-flag auto-discovery for unpacked `skillpacks/` across env, prefix, and repo."""
    e = os.environ if env is None else env
    pdir = _PKG_DIR if pkg_dir is None else Path(pkg_dir).resolve()

    explicit = (e.get("RADIANCE_SKILLPACKS_DIR") or "").strip()
    if explicit:
        return Path(explicit)

    candidates: List[Path] = []
    rad_home = (e.get("RADIANCE_HOME") or "").strip()
    if rad_home:
        candidates.append(Path(rad_home) / "skillpacks")

    resolved_cli = cli_bin if cli_bin is not None else discover_cli_bin(pkg_dir=pdir, env=e)
    if resolved_cli is not None:
        try:
            bdir = Path(resolved_cli).resolve().parent
            candidates.extend([
                bdir.parent / "share" / "radiance" / "skillpacks",
                bdir.parent / "radiance_home" / "skillpacks",
                bdir.parent / "skillpacks",
            ])
        except OSError:
            pass

    candidates.extend([
        pdir.parent / "skillpacks",
        pdir.parent.parent / "share" / "radiance" / "skillpacks",
        pdir.parent.parent / "build" / "radiance_home" / "skillpacks",
        pdir.parent.parent / "data" / "skillpacks",
        Path("/opt/radiance/share/radiance/skillpacks"),
        Path("/usr/local/share/radiance/skillpacks"),
        Path("/usr/share/radiance/skillpacks"),
    ])

    for cand in candidates:
        if _is_valid_skillpacks_dir(cand):
            return cand
    return pdir.parent / "skillpacks"


DEFAULT_CLI_BIN = discover_cli_bin()
DEFAULT_KB_PATH = discover_kb_path(cli_bin=DEFAULT_CLI_BIN)
DEFAULT_SKILLPACKS_DIR = discover_skillpacks_dir(cli_bin=DEFAULT_CLI_BIN)

TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_PACK_ID_RE = re.compile(r"^[A-Za-z0-9_.:/@-]+$")
_LANG_RE = re.compile(r"^[A-Za-z0-9_+#.-]+$")
_ENVELOPE_RE = re.compile(r"^<([a-z0-9_]+_out)\b[^>]*>(.*)</\1>$", re.DOTALL)
_LINKS_EXTRACT_RE = re.compile(r"\[(?:[^:\[\]]+:\s*)?([^\s\"\[\]]+)\s+\"[^\"]*\"\]")
_KB_SEARCH_HDR_RE = re.compile(r"^\[([^\]]+)\]\s+\(([^|\s)]+)\s*(?:\|[^|)]*)?\|\s*([^\s)]+)\)\s*$", re.MULTILINE)
_LUA_ERR_LINE_RE = re.compile(r'\[string "=lua"\]:(\d+):')
_LUA_SYNTAX_ERR_RE = re.compile(r"ERR lua:.*?(?:syntax error|unexpected symbol|expected\s+near|'<eof>'|near\s+')", re.IGNORECASE)
_LUA_SANDBOX_HINT_RE = re.compile(
    r"(?:attempt to (?:index|call) a nil value \(global '(?:os|require|package|debug|load|loadfile|dofile|collectgarbage|io)'\)|"
    r"attempt to call a nil value \(field '(?:open|popen|lines|input|output|read|tmpfile)'\))",
    re.IGNORECASE,
)

DEFAULT_MAX_OUTPUT_BYTES = 4096

# ~45-line hermetic Lua 5.4 prelude for omni_lua:
#   - io.write / io.flush in-memory capture (interleaved cleanly with print)
#   - recursive table pretty-printer (no `table: 0x...`) + binary-safe \xNN & hex_preview
#   - unpack = table.unpack
#   - pure-Lua bit32 compatibility shim
#   - tohex / fromhex helpers
_OMNI_LUA_PRELUDE = """\
local __orig_print = print
local __io_buf, __bin_hex = {}, nil
local function __u8ok(s, i, n)
  local b = s:byte(i)
  if b < 0x80 then return (b >= 0x20 and b ~= 0x7F) or b == 9 or b == 10 or b == 13, 1 end
  if b >= 0xC2 and b <= 0xDF and i + 1 <= n then
    local c1 = s:byte(i + 1); if (c1 & 0xC0) == 0x80 then return true, 2 end
  elseif b >= 0xE0 and b <= 0xEF and i + 2 <= n then
    local c1, c2 = s:byte(i + 1), s:byte(i + 2)
    if (c2 & 0xC0) == 0x80 and ((b == 0xE0 and c1 >= 0xA0 and c1 <= 0xBF) or (b == 0xED and c1 >= 0x80 and c1 <= 0x9F) or (b ~= 0xE0 and b ~= 0xED and (c1 & 0xC0) == 0x80)) then return true, 3 end
  elseif b >= 0xF0 and b <= 0xF4 and i + 3 <= n then
    local c1, c2, c3 = s:byte(i + 1), s:byte(i + 2), s:byte(i + 3)
    if (c2 & 0xC0) == 0x80 and (c3 & 0xC0) == 0x80 and ((b == 0xF0 and c1 >= 0x90 and c1 <= 0xBF) or (b == 0xF4 and c1 >= 0x80 and c1 <= 0x8F) or (b > 0xF0 and b < 0xF4 and (c1 & 0xC0) == 0x80)) then return true, 4 end
  end
  return false, 1
end
local function __safe_s(s)
  local n, i, bad, out = #s, 1, false, {}
  while i <= n do
    local ok, step = __u8ok(s, i, n)
    if ok then out[#out + 1] = s:sub(i, i + step - 1); i = i + step
    else bad = true; out[#out + 1] = string.format("\\\\x%02x", s:byte(i)); i = i + 1 end
  end
  if bad and not __bin_hex then
    local h, lim = {}, n < 64 and n or 64
    for j = 1, lim do h[j] = string.format("%02x", s:byte(j)) end
    __bin_hex = table.concat(h)
  end
  return bad and table.concat(out) or s
end
local function __pp(v, d, seen)
  d = d or 0; local ty = type(v)
  if ty == "string" then return __safe_s(v) end
  if ty ~= "table" then return tostring(v) end
  local mt = getmetatable(v); if mt and mt.__tostring then return __safe_s(tostring(v)) end
  if d >= 4 then return "{...}" end
  seen = seen or {}; if seen[v] then return "{<cycle>}" end; seen[v] = true
  local n, cnt, seq = #v, 0, true
  for k in pairs(v) do cnt = cnt + 1; if type(k) ~= "number" or k % 1 ~= 0 or k < 1 or k > n then seq = false end; if cnt > 64 then break end end
  local p = {}
  if seq and n > 0 and cnt == n then
    for i = 1, (n < 64 and n or 64) do p[i] = __pp(v[i], d + 1, seen) end
    if n > 64 then p[#p + 1] = "..." end
  else
    local ks = {}; for k in pairs(v) do ks[#ks + 1] = k end
    table.sort(ks, function(a, b) return tostring(a) < tostring(b) end)
    for i = 1, (#ks < 32 and #ks or 32) do p[i] = tostring(ks[i]) .. "=" .. __pp(v[ks[i]], d + 1, seen) end
    if #ks > 32 then p[#p + 1] = "..." end
  end
  seen[v] = nil; return "{" .. table.concat(p, ", ") .. "}"
end
local function __flush_io()
  if #__io_buf > 0 then local s = table.concat(__io_buf); __io_buf = {}; if s:sub(-1) == "\\n" then s = s:sub(1, -2) end; __orig_print(s) end
end
print = function(...)
  __flush_io(); local a = {}
  for i = 1, select("#", ...) do a[i] = __pp(select(i, ...)) end
  __orig_print(table.unpack(a, 1, select("#", ...)))
end
io = { write = function(...) for i = 1, select("#", ...) do __io_buf[#__io_buf + 1] = __pp(select(i, ...)) end; return io end, flush = function() __flush_io(); return true end }
unpack = table.unpack
local function __u32(x) return (math.tointeger(x) or math.floor(x)) & 0xFFFFFFFF end
bit32 = {
  band = function(...) local r = 0xFFFFFFFF; for i = 1, select("#", ...) do r = r & __u32(select(i, ...)) end; return r end,
  bor = function(...) local r = 0; for i = 1, select("#", ...) do r = r | __u32(select(i, ...)) end; return r end,
  bxor = function(...) local r = 0; for i = 1, select("#", ...) do r = r ~ __u32(select(i, ...)) end; return r end,
  bnot = function(x) return (~__u32(x)) & 0xFFFFFFFF end,
  btest = function(...) return bit32.band(...) ~= 0 end,
  lshift = function(x, d) return d >= 32 and 0 or (d <= -32 and 0 or (d >= 0 and ((__u32(x) << d) & 0xFFFFFFFF) or (__u32(x) >> (-d)))) end,
  rshift = function(x, d) return d >= 32 and 0 or (d <= -32 and 0 or (d >= 0 and (__u32(x) >> d) or ((__u32(x) << (-d)) & 0xFFFFFFFF))) end,
  arshift = function(x, d) local u = __u32(x); if d < 0 then return bit32.lshift(u, -d) end; if d >= 32 then return (u & 0x80000000) ~= 0 and 0xFFFFFFFF or 0 end; local r = u >> d; if (u & 0x80000000) ~= 0 then r = r | ((0xFFFFFFFF << (32 - d)) & 0xFFFFFFFF) end; return r end,
  lrotate = function(x, d) d = d % 32; local u = __u32(x); return d == 0 and u or (((u << d) | (u >> (32 - d))) & 0xFFFFFFFF) end,
  rrotate = function(x, d) return bit32.lrotate(x, -d) end,
  extract = function(n, f, w) w = w or 1; return (__u32(n) >> f) & ((1 << w) - 1) end,
  replace = function(n, v, f, w) w = w or 1; local m = ((1 << w) - 1) << f; return ((__u32(n) & (~m)) | ((__u32(v) << f) & m)) & 0xFFFFFFFF end,
}
function tohex(v)
  if type(v) == "number" then return string.format("%x", v) end
  local s = tostring(v); local o = {}; for i = 1, #s do o[i] = string.format("%02x", s:byte(i)) end; return table.concat(o)
end
function fromhex(s)
  local c = tostring(s):gsub("^0[xX]", ""):gsub("%s+", "")
  assert(#c % 2 == 0, "fromhex: odd hex length")
  return (c:gsub("..", function(cc) local b = tonumber(cc, 16); assert(b, "fromhex: invalid hex"); return string.char(b) end))
end
local __res = table.pack(pcall(function()
"""
_OMNI_LUA_PRELUDE_LINES = _OMNI_LUA_PRELUDE.count("\n")
_OMNI_LUA_POSTLUDE = """
end))
__flush_io()
if not __res[1] then error(__res[2], 0) end
local __out = {}
for __i = 2, __res.n do __out[#__out + 1] = __pp(__res[__i]) end
if __bin_hex then __orig_print("[hex_preview=" .. __bin_hex .. "]") end
if #__out > 0 then return table.unpack(__out, 1, #__out) end
"""

_MUSIC_COMMANDS = frozenset(
    {
        "chord",
        "analyze",
        "analyse",
        "scale",
        "key",
        "interval",
        "transpose",
        "satb",
        "voicelead",
        "verify_mxml",
        "mxml_verify",
        "musicxml",
        "mxml_summary",
        "read_mxml",
        "verify_abc",
        "abc_verify",
        "abc2mxml",
    }
)

# Compact tool definitions: minimized schema tokens for optimal tool-calling accuracy & TTFT.
TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    "omni_kb_search": {
        "name": "omni_kb_search",
        "profile": "core",
        "domain": "kb",
        "description": (
            "BM25 search offline KB (doc IDs, titles, snippets) ONLY for exact external specs/APIs/RFCs/domain docs. "
            "Built-in packs are indexed in English — translate non-English queries to English or Latin/scientific "
            "terms when searching, note country/jurisdiction on law or finance topics, and answer in the user's language. "
            "Skip for writing, translation, personal advice, general history, politics, everyday knowledge, or self-contained formatting/text-transformation tasks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "pack": {"type": "string", "description": "Optional bundle or skillpack ID filter"},
                "limit": {
                    "type": "integer",
                    "description": "Max results (1-8, default 3)",
                    "minimum": 1,
                    "maximum": 8,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    "omni_kb_get": {
        "name": "omni_kb_get",
        "profile": "core",
        "domain": "kb",
        "description": "Fetch offline KB doc(s) by doc_id or doc_ids (up to 6) with LINKS neighbor IDs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Doc ID (or id#section)"},
                "doc_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 6,
                    "description": "Batch of up to 6 doc IDs",
                },
            },
            "additionalProperties": False,
        },
    },
    "omni_math": {
        "name": "omni_math",
        "profile": "core",
        "domain": "math",
        "description": (
            "Exact arbitrary-precision numeric math, units, number theory, and matrix evaluator "
            "(skip trivial arithmetic/word counts)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "expr": {"type": "string", "description": "Math expression (e.g. 2^50+1, fact(20), 5 kg to g)"},
            },
            "required": ["expr"],
            "additionalProperties": False,
        },
    },
    "omni_sym": {
        "name": "omni_sym",
        "profile": "core",
        "domain": "sym",
        "description": "Symbolic algebra/CAS: simplify, expand, diff, integrate, solve, solve_sys, factor.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expr": {
                    "type": "string",
                    "description": "CAS expression (e.g. diff(x^3+2*x, x), solve(x^2-5*x+6=0, x))",
                },
            },
            "required": ["expr"],
            "additionalProperties": False,
        },
    },
    "omni_lua": {
        "name": "omni_lua",
        "profile": "core",
        "domain": "lua",
        "description": (
            "Sandboxed deterministic Lua 5.4 VM ONLY for non-trivial enumeration, DP, combinatorics, or algorithm checks. "
            "Do NOT call for creative writing or pure formatting/word/letter-count style constraints."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Lua 5.4 expression or script"},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
    "omni_verify": {
        "name": "omni_verify",
        "profile": "core",
        "domain": "verify",
        "description": "Offline static/tree-sitter verifier for code, json, schema, sql, diff, logic, xml.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lang": {
                    "type": "string",
                    "description": "Language/format (py, rust, cpp, js, ts, go, java, csharp, lua, json, sql, diff, xml)",
                },
                "code": {"type": "string", "description": "Source code or payload to verify"},
            },
            "required": ["lang", "code"],
            "additionalProperties": False,
        },
    },
    "omni_kb_list_packs": {
        "name": "omni_kb_list_packs",
        "profile": "all",
        "domain": "kb",
        "description": "List available offline KB skillpack IDs and descriptions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filter": {"type": "string", "description": "Optional case-insensitive substring filter"},
            },
            "additionalProperties": False,
        },
    },
    "omni_text": {
        "name": "omni_text",
        "profile": "all",
        "domain": "text",
        "description": "Exact text/char/word/regex/JSON analyzer (stats, count_words, count_char, check, regex_find).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "string",
                    "description": "Text command (e.g. 'count_words hello world' or 'stats\\n---\\ntext')",
                },
            },
            "required": ["cmd"],
            "additionalProperties": False,
        },
    },
    "omni_music": {
        "name": "omni_music",
        "profile": "all",
        "domain": "music",
        "description": "MusicXML validator and music-theory engine (raw MusicXML or chord/scale/key/interval/satb/abc).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "xml": {"type": "string", "description": "MusicXML document or music command (e.g. 'chord Cmaj7')"},
            },
            "required": ["xml"],
            "additionalProperties": False,
        },
    },
}

CORE_TOOL_NAMES: Tuple[str, ...] = (
    "omni_kb_search",
    "omni_kb_get",
    "omni_math",
    "omni_sym",
    "omni_lua",
    "omni_verify",
)

ALL_TOOL_NAMES: Tuple[str, ...] = CORE_TOOL_NAMES + (
    "omni_kb_list_packs",
    "omni_text",
    "omni_music",
)

for _tname in ALL_TOOL_NAMES:
    assert TOOL_NAME_RE.match(_tname), f"Invalid tool name: {_tname!r}"


KB_TOOL_NAMES: Tuple[str, ...] = (
    "omni_kb_search",
    "omni_kb_get",
    "omni_kb_list_packs",
    "omni_kb_primer",
)

_KNOWN_BUILTIN_BUNDLES = frozenset({"code", "cloud_infra", "db_security", "science_med", "world_ref"})
_STACK_SEP_RE = re.compile(r"[:#/\-_.\s]+")


def parse_kb_enabled(
    cli_no_kb: bool = False,
    *,
    env: Optional[Dict[str, str]] = None,
) -> bool:
    """Resolve whether KB tools & KB index loading are enabled (`--no-kb` / `RADIANCE_KB_ENABLED=0`)."""
    if cli_no_kb:
        return False
    e = os.environ if env is None else env
    for key in ("RADIANCE_KB_ENABLED", "COS_KB_ENABLED"):
        raw = e.get(key)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() not in ("0", "false", "off", "no")
    return True


def parse_pack_csv(
    cli_val: Optional[str | Sequence[str]] = None,
    env_keys: Tuple[str, ...] = (),
    *,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[str, ...]:
    """Parse a comma-separated pack/bundle/region selector list from CLI arg or env vars."""
    items: List[str] = []
    if cli_val is not None:
        if isinstance(cli_val, str):
            raw_parts = cli_val.split(",")
        else:
            raw_parts = []
            for entry in cli_val:
                raw_parts.extend(str(entry).split(","))
    else:
        e = os.environ if env is None else env
        raw_env = ""
        for k in env_keys:
            v = (e.get(k) or "").strip()
            if v:
                raw_env = v
                break
        raw_parts = raw_env.split(",") if raw_env else []

    seen: set[str] = set()
    for part in raw_parts:
        tok = part.strip()
        if not tok:
            continue
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            items.append(tok)
    return tuple(items)


def _field_has_token(field: str, tok: str) -> bool:
    fl = field.strip().lower()
    tl = tok.strip().lower()
    if not fl or not tl:
        return False
    if fl == tl:
        return True
    return tl in [p for p in _STACK_SEP_RE.split(fl) if p]


def _selector_matches_pack_entry(
    pack_id: str,
    bundle: str,
    raw_sel: str,
    known_bundles: set[str],
) -> bool:
    sel = raw_sel.strip().lower()
    if not sel or sel.startswith(("region:", "lang:")):
        return False
    pid = pack_id.strip().lower()
    bl = bundle.strip().lower()
    if sel.startswith("bundle:"):
        target_b = sel[7:]
        return bool(target_b) and bl == target_b
    if sel in known_bundles:
        return bl == sel or pid == sel
    return pid == sel or _field_has_token(pid, sel)


def _pack_entry_allowed(
    pack_id: str,
    bundle: str,
    enable_packs: Sequence[str],
    disable_packs: Sequence[str],
    known_bundles: set[str],
) -> bool:
    if enable_packs:
        pack_allows = [s for s in enable_packs if s.strip() and not s.strip().lower().startswith(("region:", "lang:"))]
        if pack_allows and not any(_selector_matches_pack_entry(pack_id, bundle, s, known_bundles) for s in pack_allows):
            return False
    for s in disable_packs:
        if _selector_matches_pack_entry(pack_id, bundle, s, known_bundles):
            return False
    return True


def get_tool_specs(profile: str = "core", *, kb_enabled: bool = True) -> List[Dict[str, Any]]:
    """Return ordered tool specs for `core` (6 tools) or `all` (9 tools), optionally omitting KB tools."""
    if profile == "core":
        names = CORE_TOOL_NAMES
    elif profile == "all":
        names = ALL_TOOL_NAMES
    else:
        raise ValueError(f"Unknown profile {profile!r}; expected 'core' or 'all'")
    if not kb_enabled:
        names = tuple(n for n in names if n not in KB_TOOL_NAMES)
    return [TOOL_SPECS[n] for n in names]


def get_mcp_tools(profile: str = "core", *, kb_enabled: bool = True) -> List[Dict[str, Any]]:
    """Return MCP `tools/list` schema entries for the requested profile."""
    return [
        {
            "name": spec["name"],
            "description": spec["description"],
            "inputSchema": spec["inputSchema"],
        }
        for spec in get_tool_specs(profile, kb_enabled=kb_enabled)
    ]


def estimate_schema_tokens(tools: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Return deterministic byte/char and conservative B/4 token estimates for a tool list."""
    raw = json.dumps(list(tools), separators=(",", ":"), ensure_ascii=False)
    n_bytes = len(raw.encode("utf-8"))
    return {
        "tool_count": len(tools),
        "json_bytes": n_bytes,
        "json_chars": len(raw),
        "est_tokens": (n_bytes + 3) // 4,
    }


class CoprocBackendError(RuntimeError):
    """Base error for coprocessor backend failures."""


class CoprocValidationError(ValueError):
    """Raised when a tool name or argument fails strict schema validation."""


class CoprocTimeoutError(CoprocBackendError):
    """Raised when `cos_exec_cli` fails to respond within the per-call deadline."""


def _disable_coredumps() -> None:
    """POSIX preexec_fn to guarantee child `cos_exec_cli` never dumps core files."""
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def _escape_cli_payload(payload: str) -> str:
    """Escape payload to match `cos_exec_cli.cpp::unescape_tab_nl`."""
    normalized = payload.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def _extract_envelope_body(envelope: str) -> str:
    """Strip canonical `<tag_out ...>...</tag_out>` wrapper, preserving body."""
    m = _ENVELOPE_RE.match(envelope)
    return m.group(2) if m else envelope


def _extract_link_ids(text: str) -> List[str]:
    """Extract neighbor doc IDs from `LINKS:` / `Out:` / `In:` lines."""
    seen: set[str] = set()
    ids: List[str] = []
    for line in text.splitlines():
        if line.startswith(("LINKS:", "Out:", "In:")):
            for m in _LINKS_EXTRACT_RE.finditer(line):
                doc_id = m.group(1).strip()
                if doc_id and doc_id not in seen:
                    seen.add(doc_id)
                    ids.append(doc_id)
    return ids


def _valid_utf8_step(data: bytes, i: int) -> int:
    n = len(data)
    b0 = data[i]
    if b0 < 0x80:
        return 1
    if 0xC2 <= b0 <= 0xDF and i + 1 < n and (data[i + 1] & 0xC0) == 0x80:
        return 2
    if 0xE0 <= b0 <= 0xEF and i + 2 < n:
        b1, b2 = data[i + 1], data[i + 2]
        if (b2 & 0xC0) == 0x80:
            if (b0 == 0xE0 and 0xA0 <= b1 <= 0xBF) or (b0 == 0xED and 0x80 <= b1 <= 0x9F) or (
                b0 not in (0xE0, 0xED) and (b1 & 0xC0) == 0x80
            ):
                return 3
    if 0xF0 <= b0 <= 0xF4 and i + 3 < n:
        b1, b2, b3 = data[i + 1], data[i + 2], data[i + 3]
        if (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80:
            if (b0 == 0xF0 and 0x90 <= b1 <= 0xBF) or (b0 == 0xF4 and 0x80 <= b1 <= 0x8F) or (
                0xF1 <= b0 <= 0xF3 and (b1 & 0xC0) == 0x80
            ):
                return 4
    return 0


def _decode_json_line_lossless(raw_out: bytes) -> Dict[str, Any]:
    """Losslessly decode a JSON line from `cos_exec_cli`, escaping any invalid UTF-8 bytes as \\xNN."""
    try:
        return json.loads(raw_out.decode("utf-8"))
    except UnicodeDecodeError:
        parts: List[str] = []
        bad_bytes = bytearray()
        i = 0
        n = len(raw_out)
        while i < n:
            step = _valid_utf8_step(raw_out, i)
            if step > 0:
                parts.append(raw_out[i : i + step].decode("utf-8"))
                i += step
            else:
                b = raw_out[i]
                bad_bytes.append(b)
                # Double backslash so JSON decodes to literal \xNN
                parts.append(f"\\\\x{b:02x}")
                i += 1
        sanitized = "".join(parts)
        obj = json.loads(sanitized)
        if isinstance(obj, dict):
            obj["binary_sanitized"] = True
            if "hex_preview" not in obj:
                obj["hex_preview"] = bytes(bad_bytes[:64]).hex()
        return obj


def _cap_output_head_tail(text: str, max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES) -> Tuple[str, int]:
    """Bound tool output to `max_bytes` UTF-8 bytes using head+tail preservation."""
    if max_bytes <= 0:
        return text, 0
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, 0
    marker_reserve = 48
    keep = max(64, max_bytes - marker_reserve)
    head_lim = keep // 2
    tail_lim = keep - head_lim
    head_str = raw[:head_lim].decode("utf-8", errors="ignore")
    tail_str = raw[-tail_lim:].decode("utf-8", errors="ignore")
    trunc_bytes = max(1, len(raw) - len(head_str.encode("utf-8")) - len(tail_str.encode("utf-8")))
    return f"{head_str}\n...[truncated {trunc_bytes} bytes]...\n{tail_str}", trunc_bytes


def _reformat_kb_search(body: str) -> str:
    """Reformat `omni_kb_search` output so every hit has an unmistakable copy-pasteable `doc_id=\"...\"`."""
    if not body or body.strip() == "NO_MATCH":
        return body
    blocks = body.split("\n---\n")
    out_blocks: List[str] = []
    for blk in blocks:
        reformatted = _KB_SEARCH_HDR_RE.sub(
            lambda m: f'doc_id="{m.group(3).strip()}" [pack: {m.group(2).strip()}] — {m.group(1).strip()}',
            blk,
        )
        links = _extract_link_ids(reformatted)
        if links and "linked_doc_ids:" not in reformatted:
            quoted = ", ".join(f'"{lid}"' for lid in links[:6])
            reformatted = reformatted.rstrip() + f"\nlinked_doc_ids: {quoted}"
        out_blocks.append(reformatted)
    return "\n---\n".join(out_blocks)


def _adjust_lua_error(body: str, prelude_lines: int) -> str:
    """Shift Lua error line numbers back to user-code lines and add actionable sandbox hints."""
    def _shift(m: re.Match[str]) -> str:
        ln = int(m.group(1))
        adj = max(1, ln - prelude_lines)
        return f'[string "=lua"]:{adj}:'

    out = _LUA_ERR_LINE_RE.sub(_shift, body)
    if _LUA_SANDBOX_HINT_RE.search(out):
        out = (
            out.rstrip()
            + "\n[sandbox hint: air-gapped Lua 5.4 VM — available: math, string, table, utf8, "
            "bit32, io.write/io.flush, unpack, tohex/fromhex, gcd/lcm/modpow/choose/isprime/i128; "
            "no filesystem/os/network/require]"
        )
    return out


def _require_nonempty_str(args: Dict[str, Any], key: str, max_bytes: int = 65536) -> str:
    if key not in args or args[key] is None:
        raise CoprocValidationError(f"Missing required parameter: {key!r}")
    val = args[key]
    if not isinstance(val, str):
        raise CoprocValidationError(f"Parameter {key!r} must be a string, got {type(val).__name__}")
    if "\x00" in val:
        raise CoprocValidationError(f"Parameter {key!r} must not contain NUL bytes")
    if not val.strip():
        raise CoprocValidationError(f"Parameter {key!r} must be a non-empty string")
    if len(val.encode("utf-8")) > max_bytes:
        raise CoprocValidationError(f"Parameter {key!r} exceeds maximum size ({max_bytes} bytes)")
    return val


class CoprocBackend:
    """Thread-safe persistent warm wrapper around `cos_exec_cli`.

    Keeps a single warm `cos_exec_cli` subprocess alive (loading the 34,476-doc
    KB snapshot once), serializes calls with `threading.Lock`, resets the
    per-turn session ledger before every `EXEC`, guards every read with a hard
    timeout, and automatically respawns on EOF/crash.
    """

    def __init__(
        self,
        cli_bin: str | Path = DEFAULT_CLI_BIN,
        kb_path: str | Path = DEFAULT_KB_PATH,
        skillpacks_dir: str | Path = DEFAULT_SKILLPACKS_DIR,
        *,
        call_timeout_s: float = 10.0,
        startup_timeout_s: float = 30.0,
        eager_start: bool = False,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        legacy_ergonomics: bool = False,
        kb_enabled: Optional[bool] = None,
        enable_packs: Optional[str | Sequence[str]] = None,
        disable_packs: Optional[str | Sequence[str]] = None,
    ) -> None:
        self.cli_bin = Path(cli_bin)
        self.kb_path = Path(kb_path)
        self.skillpacks_dir = Path(skillpacks_dir)
        self.call_timeout_s = float(call_timeout_s)
        self.startup_timeout_s = float(startup_timeout_s)
        self.max_output_bytes = int(max_output_bytes)
        self.legacy_ergonomics = bool(legacy_ergonomics)
        self.kb_enabled = parse_kb_enabled() if kb_enabled is None else bool(kb_enabled)
        self.enable_packs: Tuple[str, ...] = parse_pack_csv(
            enable_packs, ("RADIANCE_KB_ENABLE_PACKS", "COS_KB_ENABLE_PACKS")
        )
        self.disable_packs: Tuple[str, ...] = parse_pack_csv(
            disable_packs, ("RADIANCE_KB_DISABLE_PACKS", "COS_KB_DISABLE_PACKS")
        )

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._read_buf = bytearray()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=32)
        self._stderr_thread: Optional[threading.Thread] = None
        self._respawn_count = 0
        self._closed = False
        self._packs_cache: Optional[List[Dict[str, str]]] = None
        self._bundles_cache: Optional[List[Dict[str, Any]]] = None

        if eager_start:
            with self._lock:
                self._ensure_running_locked()

    @property
    def respawn_count(self) -> int:
        with self._lock:
            return self._respawn_count

    @property
    def pid(self) -> Optional[int]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc.pid
            return None

    def start(self) -> None:
        """Eagerly start the warm `cos_exec_cli` process and verify readiness."""
        with self._lock:
            self._closed = False
            self._ensure_running_locked()

    def close(self) -> None:
        """Cleanly shut down the warm `cos_exec_cli` process."""
        with self._lock:
            self._closed = True
            self._stop_proc_locked()

    def __enter__(self) -> "CoprocBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for raw_line in iter(stream.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    self._stderr_tail.append(text)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _stop_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._read_buf.clear()
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass

    def _spawn_locked(self) -> None:
        if not self.cli_bin.is_file():
            raise CoprocBackendError(f"cos_exec_cli binary not found: {self.cli_bin}")
        if self.kb_enabled:
            if not self.kb_path.exists():
                raise CoprocBackendError(f"KB path not found: {self.kb_path}")
            if not self.skillpacks_dir.is_dir():
                raise CoprocBackendError(f"Skillpacks directory not found: {self.skillpacks_dir}")

        self._stop_proc_locked()
        self._stderr_tail.clear()
        cmd = [str(self.cli_bin)]
        if not self.kb_enabled:
            cmd.append("--no-kb")
        else:
            cmd.extend([
                "--kb-path",
                str(self.kb_path),
                "--skillpacks-dir",
                str(self.skillpacks_dir),
            ])
            if self.enable_packs:
                cmd.extend(["--enable-packs", ",".join(self.enable_packs)])
            if self.disable_packs:
                cmd.extend(["--disable-packs", ",".join(self.disable_packs)])
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            preexec_fn=_disable_coredumps if os.name == "posix" else None,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        self._proc = proc
        self._read_buf.clear()

        t = threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True)
        t.start()
        self._stderr_thread = t

        # Verify warm startup (loads KB index on first read loop).
        resp = self._roundtrip_raw_locked("RESET", timeout_s=self.startup_timeout_s)
        if not resp.get("reset"):
            self._stop_proc_locked()
            raise CoprocBackendError(f"Unexpected RESET response during startup: {resp!r}")

    def _ensure_running_locked(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            had_prev = self._proc is not None
            self._spawn_locked()
            if had_prev:
                self._respawn_count += 1

    def _readline_timeout_locked(self, timeout_s: float) -> bytes:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise CoprocBackendError("cos_exec_cli process is not running")
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + max(0.05, timeout_s)
        while True:
            nl_idx = self._read_buf.find(b"\n")
            if nl_idx != -1:
                line = bytes(self._read_buf[: nl_idx + 1])
                del self._read_buf[: nl_idx + 1]
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CoprocTimeoutError(f"cos_exec_cli timed out after {timeout_s:.2f}s")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise CoprocTimeoutError(f"cos_exec_cli timed out after {timeout_s:.2f}s")
            chunk = os.read(fd, 65536)
            if not chunk:
                err_ctx = " | ".join(self._stderr_tail)
                raise EOFError(f"cos_exec_cli EOF (rc={proc.poll()}){': ' + err_ctx if err_ctx else ''}")
            self._read_buf.extend(chunk)

    def _roundtrip_raw_locked(self, line: str, timeout_s: float) -> Dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise CoprocBackendError("cos_exec_cli process is not running")
        wire = (line + "\n").encode("utf-8")
        proc.stdin.write(wire)
        proc.stdin.flush()
        raw_out = self._readline_timeout_locked(timeout_s)
        try:
            return _decode_json_line_lossless(raw_out)
        except json.JSONDecodeError as exc:
            raise CoprocBackendError(f"Malformed JSON from cos_exec_cli: {raw_out[:200]!r}") from exc

    def _exec_tag(
        self,
        tag: str,
        payload: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute `RESET` + `EXEC <tag>\\t<escaped>` with automatic 1-shot crash respawn."""
        eff_timeout = self.call_timeout_s if timeout_s is None else float(timeout_s)
        esc = _escape_cli_payload(payload)
        exec_line = f"EXEC {tag}\t{esc}"

        with self._lock:
            if self._closed:
                raise CoprocBackendError("CoprocBackend has been closed")
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    self._ensure_running_locked()
                    reset_resp = self._roundtrip_raw_locked("RESET", timeout_s=eff_timeout)
                    if not reset_resp.get("reset"):
                        raise CoprocBackendError(f"Unexpected RESET response: {reset_resp!r}")
                    return self._roundtrip_raw_locked(exec_line, timeout_s=eff_timeout)
                except CoprocTimeoutError:
                    # Kill wedged child cleanly so next call respawns fresh.
                    self._stop_proc_locked()
                    self._respawn_count += 1
                    raise
                except (EOFError, BrokenPipeError, OSError, CoprocBackendError) as exc:
                    last_exc = exc
                    self._stop_proc_locked()
                    if attempt == 0:
                        # Respawn once on transient crash / externally killed child.
                        self._spawn_locked()
                        self._respawn_count += 1
                        continue
                    raise CoprocBackendError(f"cos_exec_cli failed after respawn: {exc}") from exc
            raise CoprocBackendError(f"cos_exec_cli execution failed: {last_exc}")

    def _load_catalog_locked(self) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
        if self._packs_cache is not None and self._bundles_cache is not None:
            return self._packs_cache, self._bundles_cache

        if not self.kb_enabled:
            self._packs_cache = []
            self._bundles_cache = []
            return self._packs_cache, self._bundles_cache

        raw_bundles: List[Dict[str, Any]] = []
        sp_to_bundle: Dict[str, str] = {}
        known_bundles: set[str] = set(_KNOWN_BUILTIN_BUNDLES)
        known_source_packs: set[str] = set()

        bm_path = self.skillpacks_dir / "bundle_manifest.json"
        if bm_path.is_file() and not bm_path.is_symlink():
            try:
                bm = json.loads(bm_path.read_text(encoding="utf-8"))
                for b in bm.get("bundles") or []:
                    bid = str(b.get("id") or "").strip()
                    if not bid:
                        continue
                    known_bundles.add(bid.lower())
                    for sp in b.get("skillpacks") or []:
                        sp_to_bundle[str(sp).strip().lower()] = bid.lower()
                    for spk in b.get("source_packs") or []:
                        known_source_packs.add(str(spk).strip().lower())
                    raw_bundles.append(b)
            except Exception:
                pass

        packs: List[Dict[str, str]] = []
        seen_pack_ids: set[str] = set()
        if self.skillpacks_dir.is_dir():
            for manifest_path in sorted(self.skillpacks_dir.glob("*/manifest.json")):
                if manifest_path.is_symlink() or manifest_path.parent.is_symlink():
                    continue
                try:
                    data = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                pack_id = str(data.get("id") or manifest_path.parent.name).strip()
                if not pack_id:
                    continue
                bundle = str(data.get("bundle") or sp_to_bundle.get(pack_id.lower()) or "").strip().lower()
                if bundle:
                    known_bundles.add(bundle)
                if not _pack_entry_allowed(pack_id, bundle, self.enable_packs, self.disable_packs, known_bundles):
                    continue
                seen_pack_ids.add(pack_id.lower())
                packs.append(
                    {
                        "id": pack_id,
                        "semver": str(data.get("semver") or ""),
                        "bundle": bundle,
                        "title": str(data.get("title") or ""),
                        "description": str(data.get("description") or ""),
                    }
                )

        # Also surface any drop-in custom `.jsonl` packs placed directly in `kb_path`!
        has_bundle_manifest = bool(raw_bundles)
        if self.kb_path.is_dir():
            try:
                for jf in sorted(self.kb_path.rglob("*.jsonl")):
                    if jf.is_symlink() or jf.name.endswith(".links.jsonl"):
                        continue
                    if not has_bundle_manifest and jf.parent != self.kb_path:
                        continue
                    stem = jf.stem.strip()
                    stem_low = stem.lower()
                    if (
                        not stem
                        or stem_low in known_bundles
                        or stem_low in known_source_packs
                        or stem_low in seen_pack_ids
                    ):
                        continue
                    if not _pack_entry_allowed(stem, "", self.enable_packs, self.disable_packs, known_bundles):
                        continue
                    seen_pack_ids.add(stem_low)
                    packs.append(
                        {
                            "id": stem,
                            "semver": "custom",
                            "bundle": "custom",
                            "title": f"Custom drop-in pack ({jf.name})",
                            "description": f"User custom pack loaded from {jf.name}",
                        }
                    )
            except OSError:
                pass

        active_pack_bundles = {p["bundle"] for p in packs if p.get("bundle")}
        bundles: List[Dict[str, Any]] = []
        for b in raw_bundles:
            bid = str(b.get("id") or "").strip()
            bid_low = bid.lower()
            # Show bundle if it is allowed itself OR has any allowed constituent packs
            if not _pack_entry_allowed(bid, bid_low, self.enable_packs, self.disable_packs, known_bundles):
                if bid_low not in active_pack_bundles:
                    continue
            active_sp_count = sum(1 for p in packs if p.get("bundle") == bid_low)
            if active_sp_count == 0 and (self.enable_packs or self.disable_packs):
                continue
            bundles.append(
                {
                    "id": bid,
                    "title": str(b.get("title") or bid),
                    "description": str(b.get("description") or ""),
                    "doc_count": int(b.get("doc_count") or 0),
                    "skillpack_count": active_sp_count or len(b.get("skillpacks") or []),
                }
            )

        self._packs_cache = packs
        self._bundles_cache = bundles
        return self._packs_cache, self._bundles_cache

    def list_bundles(self, filter_substr: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return active domain bundles from `skillpacks/bundle_manifest.json`."""
        with self._lock:
            _, bundles = self._load_catalog_locked()
            items = list(bundles)
        if filter_substr is not None:
            needle = filter_substr.strip().lower()
            if needle:
                items = [
                    b
                    for b in items
                    if needle in b["id"].lower()
                    or needle in b["title"].lower()
                    or needle in b["description"].lower()
                ]
        return items

    def list_skillpacks(self, filter_substr: Optional[str] = None) -> List[Dict[str, str]]:
        """Read-only scan of all active mounted `skillpacks/*/manifest.json` and drop-in custom packs."""
        with self._lock:
            packs, _ = self._load_catalog_locked()
            items = list(packs)

        if filter_substr is not None:
            needle = filter_substr.strip().lower()
            if needle:
                items = [
                    p
                    for p in items
                    if needle in p["id"].lower()
                    or needle in p.get("bundle", "").lower()
                    or needle in p["title"].lower()
                    or needle in p["description"].lower()
                ]
        return items

    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        allowed_tools: Optional[Sequence[str]] = None,
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Validate arguments, dispatch an `omni_*` tool call, and return structured output."""
        if not isinstance(name, str) or name not in TOOL_SPECS:
            raise CoprocValidationError(f"Unknown tool: {name!r}")
        if not self.kb_enabled and name in KB_TOOL_NAMES:
            raise CoprocValidationError(f"KB tool {name!r} is disabled (--no-kb / RADIANCE_KB_ENABLED=0)")
        if allowed_tools is not None and name not in allowed_tools:
            raise CoprocValidationError(f"Tool {name!r} is not enabled in the active profile")
        if arguments is None:
            args: Dict[str, Any] = {}
        elif isinstance(arguments, dict):
            args = arguments
        else:
            raise CoprocValidationError(f"Tool arguments must be a JSON object, got {type(arguments).__name__}")

        # Reject unexpected extra properties strictly per inputSchema.additionalProperties=false.
        allowed_props = set(TOOL_SPECS[name]["inputSchema"]["properties"].keys())
        extra = set(args.keys()) - allowed_props
        if extra:
            raise CoprocValidationError(
                f"Unexpected parameter(s) for {name}: {', '.join(sorted(extra))}"
            )

        t0 = time.perf_counter()

        if name == "omni_kb_list_packs":
            filt = args.get("filter")
            if filt is not None and not isinstance(filt, str):
                raise CoprocValidationError(f"Parameter 'filter' must be a string, got {type(filt).__name__}")
            bundles = self.list_bundles(filt)
            packs = self.list_skillpacks(filt)
            lines: List[str] = []
            if bundles:
                lines.append(f"BUNDLES ({len(bundles)}):")
                for b in bundles:
                    lines.append(f"  * {b['id']}: {b['title']} ({b['doc_count']} docs, {b['skillpack_count']} packs)")
            lines.append(f"PACKS ({len(packs)}):")
            for p in packs:
                title = p["title"] or p["description"][:100]
                btag = f" [{p['bundle']}]" if p.get("bundle") else ""
                lines.append(f"- {p['id']}:{btag} {title}" if btag else f"- {p['id']}: {title}")
            text = "\n".join(lines)
            return {
                "tool": name,
                "ok": True,
                "is_error": False,
                "status": "OK",
                "code": "EXACT",
                "text": text,
                "hits": len(packs),
                "truncated": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "bundles": bundles,
                "packs": packs,
            }

        if name == "omni_kb_search":
            query = _require_nonempty_str(args, "query", max_bytes=1800)
            parts = ["search"]
            pack = args.get("pack")
            if pack is not None:
                if not isinstance(pack, str):
                    raise CoprocValidationError(f"Parameter 'pack' must be a string, got {type(pack).__name__}")
                pack_s = pack.strip()
                if pack_s:
                    if not _PACK_ID_RE.match(pack_s):
                        raise CoprocValidationError(f"Invalid pack identifier: {pack!r}")
                    parts.append(f"pack:{pack_s}")
            limit = args.get("limit")
            if limit is not None:
                if isinstance(limit, bool) or not isinstance(limit, int):
                    raise CoprocValidationError(f"Parameter 'limit' must be an integer, got {type(limit).__name__}")
                if limit < 1 or limit > 8:
                    raise CoprocValidationError("Parameter 'limit' must be between 1 and 8")
                parts.append(f"top:{limit}")
            parts.append(query.strip())
            raw = self._exec_tag("kb", " ".join(parts), timeout_s=timeout_s)
            res = self._format_result(name, raw, t0)
            if not self.legacy_ergonomics and res["ok"]:
                res["text"] = _reformat_kb_search(res["text"])
                capped, tbytes = _cap_output_head_tail(res["text"], self.max_output_bytes)
                res["text"] = capped
                res["truncated_bytes"] = tbytes
                if tbytes > 0:
                    res["truncated"] = True
            return res

        if name == "omni_kb_get":
            raw_single = args.get("doc_id")
            raw_batch = args.get("doc_ids")
            if raw_single is None and raw_batch is None:
                raise CoprocValidationError("Missing required parameter: 'doc_id' (or 'doc_ids')")
            req_ids: List[str] = []
            if raw_single is not None:
                req_ids.append(_require_nonempty_str(args, "doc_id", max_bytes=512).strip())
            if raw_batch is not None:
                if not isinstance(raw_batch, list) or not raw_batch:
                    raise CoprocValidationError("Parameter 'doc_ids' must be a non-empty list of strings")
                if len(raw_batch) > 6:
                    raise CoprocValidationError("Parameter 'doc_ids' accepts at most 6 document IDs")
                for idx, item in enumerate(raw_batch):
                    if not isinstance(item, str) or not item.strip():
                        raise CoprocValidationError(f"doc_ids[{idx}] must be a non-empty string")
                    if "\x00" in item or len(item.encode("utf-8")) > 512:
                        raise CoprocValidationError(f"doc_ids[{idx}] is invalid or exceeds 512 bytes")
                    req_ids.append(item.strip())

            # Validate whitespace: allow accidental `<pack> | <doc_id>` when ergonomic mode is on,
            # reject arbitrary multi-word spaces in strict/legacy mode or when no pipe separator exists.
            for did in req_ids:
                if any(ch.isspace() for ch in did):
                    if self.legacy_ergonomics or "|" not in did:
                        raise CoprocValidationError("Parameter 'doc_id' must not contain whitespace")

            # Deduplicate preserving order
            dedup_ids: List[str] = []
            for did in req_ids:
                if did not in dedup_ids:
                    dedup_ids.append(did)

            if len(dedup_ids) == 1 and raw_batch is None:
                return self._kb_get_single(dedup_ids[0], t0, timeout_s=timeout_s)

            # Batch mode: fetch each doc cleanly and combine within max_output_bytes
            blocks: List[str] = []
            all_links: List[str] = []
            any_ok = False
            per_doc_cap = max(512, self.max_output_bytes // max(1, len(dedup_ids)))
            for did in dedup_ids:
                sub = self._kb_get_single(did, t0, timeout_s=timeout_s, cap_bytes=per_doc_cap)
                if sub["ok"] and not sub["text"].startswith("NOT_FOUND"):
                    any_ok = True
                for lid in sub.get("links") or []:
                    if lid not in all_links:
                        all_links.append(lid)
                blocks.append(f'=== doc_id="{did}" ===\n{sub["text"]}')
            joined = "\n\n".join(blocks)
            capped, tbytes = _cap_output_head_tail(joined, self.max_output_bytes)
            return {
                "tool": name,
                "ok": True,
                "is_error": False,
                "status": "OK" if any_ok else "EMPTY",
                "code": "EXACT" if any_ok else "NOT_FOUND",
                "text": capped,
                "hits": len(dedup_ids),
                "truncated": tbytes > 0,
                "truncated_bytes": tbytes,
                "links": all_links,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        if name == "omni_math":
            expr = _require_nonempty_str(args, "expr", max_bytes=4096)
            raw = self._exec_tag("math", expr, timeout_s=timeout_s)
            return self._format_result(name, raw, t0)

        if name == "omni_sym":
            expr = _require_nonempty_str(args, "expr", max_bytes=4096)
            # MathCoprocessor (`math` tag) owns the full symbolic CAS engine in `cos_exec_cli`.
            raw = self._exec_tag("math", expr, timeout_s=timeout_s)
            return self._format_result(name, raw, t0)

        if name == "omni_lua":
            code = _require_nonempty_str(args, "code", max_bytes=32768)
            if self.legacy_ergonomics:
                raw = self._exec_tag("lua", code, timeout_s=timeout_s)
                return self._format_result(name, raw, t0)
            wrapped = _OMNI_LUA_PRELUDE + code + _OMNI_LUA_POSTLUDE
            raw = self._exec_tag("lua", wrapped, timeout_s=timeout_s)
            res = self._format_result(name, raw, t0)
            # REPL expression auto-eval: if statement wrapper hit syntax error, retry `return (<code>)`
            if _LUA_SYNTAX_ERR_RE.search(res["text"]):
                expr_wrapped = _OMNI_LUA_PRELUDE + "return (\n" + code + "\n)" + _OMNI_LUA_POSTLUDE
                raw_expr = self._exec_tag("lua", expr_wrapped, timeout_s=timeout_s)
                res_expr = self._format_result(name, raw_expr, t0)
                if not res_expr["text"].startswith("ERR lua:"):
                    res = res_expr
            if res["text"].startswith("ERR lua:"):
                res["text"] = _adjust_lua_error(res["text"], _OMNI_LUA_PRELUDE_LINES)
            # Extract inline `[hex_preview=...]` emitted by prelude binary sanitizer if present
            m_hp = re.search(r"(?:^|\n)\[hex_preview=([0-9a-f]+)\](?:\n|$)", res["text"])
            if m_hp:
                res["binary_sanitized"] = True
                res["hex_preview"] = m_hp.group(1)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return res

        if name == "omni_verify":
            lang = _require_nonempty_str(args, "lang", max_bytes=64).strip()
            if not _LANG_RE.match(lang):
                raise CoprocValidationError(f"Invalid language identifier: {lang!r}")
            code = _require_nonempty_str(args, "code", max_bytes=65000)
            raw = self._exec_tag("verify", f"{lang}\n{code}", timeout_s=timeout_s)
            return self._format_result(name, raw, t0, allow_syntax_diag=True)

        if name == "omni_text":
            cmd = _require_nonempty_str(args, "cmd", max_bytes=65536)
            raw = self._exec_tag("text", cmd, timeout_s=timeout_s)
            return self._format_result(name, raw, t0)

        if name == "omni_music":
            xml = _require_nonempty_str(args, "xml", max_bytes=65000)
            stripped = xml.lstrip()
            first_tok = stripped.split(None, 1)[0].lower() if stripped else ""
            if stripped.startswith("<"):
                payload = f"verify_mxml {stripped}"
            elif first_tok in _MUSIC_COMMANDS:
                payload = stripped
            else:
                payload = stripped
            raw = self._exec_tag("music", payload, timeout_s=timeout_s)
            return self._format_result(name, raw, t0)

        raise CoprocValidationError(f"Unhandled tool: {name!r}")

    def _get_primer_raw(self, pack_id: str, timeout_s: Optional[float] = None) -> str:
        if not self.kb_enabled:
            return ""
        eff_timeout = self.call_timeout_s if timeout_s is None else float(timeout_s)
        with self._lock:
            if self._closed:
                raise CoprocBackendError("CoprocBackend has been closed")
            self._ensure_running_locked()
            resp = self._roundtrip_raw_locked(f"PRIMER {pack_id}", timeout_s=eff_timeout)
            return str(resp.get("primer") or "")

    def _kb_get_single(
        self,
        raw_doc_id: str,
        t0: float,
        *,
        timeout_s: Optional[float] = None,
        cap_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        doc_id = raw_doc_id.strip()
        pack_ids = {p["id"] for p in self.list_skillpacks()} if not self.legacy_ergonomics else set()

        # Forgiving resolution of `<pack> | <doc_id>`, `<pack>#<doc_id>`, `<pack>/<doc_id>`
        candidates: List[str] = []
        if not self.legacy_ergonomics and "|" in doc_id:
            rhs = doc_id.rsplit("|", 1)[1].strip()
            if rhs and not any(ch.isspace() for ch in rhs):
                candidates.append(rhs)
        if not any(ch.isspace() for ch in doc_id) and doc_id not in candidates:
            candidates.append(doc_id)
        if not self.legacy_ergonomics:
            for sep in ("#", "/"):
                if sep in doc_id:
                    head, tail = doc_id.split(sep, 1)
                    if tail and not any(ch.isspace() for ch in tail) and tail not in candidates:
                        # Strip `<pack>#<doc_id>` when head is a known pack OR tail looks like a doc_id (`:`)
                        if head in pack_ids or ":" in tail:
                            candidates.append(tail)
            if ":" in doc_id:
                head, tail = doc_id.split(":", 1)
                if head in pack_ids and tail and not any(ch.isspace() for ch in tail) and tail not in candidates:
                    candidates.append(tail)

        resolved_id = candidates[0] if candidates else doc_id
        res: Optional[Dict[str, Any]] = None
        for cand in candidates:
            raw = self._exec_tag("kb", f"get {cand}", timeout_s=timeout_s)
            cand_res = self._format_result("omni_kb_get", raw, t0, cap_bytes=cap_bytes)
            if cand_res["status"] in ("OK", "PARTIAL") and not cand_res["text"].startswith("NOT_FOUND"):
                resolved_id = cand
                res = cand_res
                break
            if res is None:
                res = cand_res

        assert res is not None

        # If a bare pack name (skillpack OR base coproc_kb pack) was passed, return its primer + entry points!
        if (
            not self.legacy_ergonomics
            and (res["text"].startswith("NOT_FOUND") or res["status"] == "EMPTY")
            and _PACK_ID_RE.match(doc_id)
            and ":" not in doc_id
            and "#" not in doc_id
        ):
            s_raw = self._exec_tag("kb", f"search pack:{doc_id} top:5 a", timeout_s=timeout_s)
            s_body_raw = _extract_envelope_body(str(s_raw.get("envelope", "")))
            if s_body_raw.strip() == "NO_MATCH":
                s_raw = self._exec_tag("kb", f"search pack:{doc_id} top:5 overview", timeout_s=timeout_s)
                s_body_raw = _extract_envelope_body(str(s_raw.get("envelope", "")))
            if doc_id in pack_ids or (s_body_raw.strip() and s_body_raw.strip() != "NO_MATCH"):
                primer = self._get_primer_raw(doc_id, timeout_s=timeout_s).strip()
                s_body = _reformat_kb_search(s_body_raw)
                parts = [f'[pack "{doc_id}" — pass a specific doc_id="..." to fetch a document]']
                if primer:
                    parts.append(primer)
                if s_body and s_body.strip() != "NO_MATCH":
                    parts.append("ENTRY POINTS:\n" + s_body)
                joined = "\n\n".join(parts)
                eff_cap = self.max_output_bytes if cap_bytes is None else cap_bytes
                capped, tbytes = _cap_output_head_tail(joined, eff_cap)
                return {
                    "tool": "omni_kb_get",
                    "ok": True,
                    "is_error": False,
                    "status": "OK",
                    "code": "EXACT",
                    "text": capped,
                    "hits": 1,
                    "truncated": tbytes > 0,
                    "truncated_bytes": tbytes,
                    "links": [],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

        # Explicitly guarantee LINKS: neighbor info on found documents for 2-hop lookups.
        if res["status"] in ("OK", "PARTIAL") and not res["text"].startswith("NOT_FOUND"):
            if "\nLINKS:" not in res["text"] and not res["text"].startswith("LINKS:"):
                base_id = resolved_id.split("#", 1)[0]
                link_raw = self._exec_tag("kb", f"links {base_id}", timeout_s=timeout_s)
                link_body = _extract_envelope_body(str(link_raw.get("envelope", "")))
                neighbor_lines = [
                    ln.strip()
                    for ln in link_body.splitlines()
                    if ln.startswith(("Out:", "In:"))
                ]
                if neighbor_lines:
                    res["text"] = res["text"] + "\nLINKS: " + " | ".join(neighbor_lines)
                else:
                    res["text"] = res["text"] + "\nLINKS: (none)"
            res["links"] = _extract_link_ids(res["text"])
            eff_cap = self.max_output_bytes if cap_bytes is None else cap_bytes
            if not self.legacy_ergonomics:
                capped, tbytes = _cap_output_head_tail(res["text"], eff_cap)
                res["text"] = capped
                res["truncated_bytes"] = tbytes
                if tbytes > 0:
                    res["truncated"] = True
        else:
            res["links"] = []
            # Near-miss suggestions on genuine NOT_FOUND
            if not self.legacy_ergonomics and res["text"].startswith("NOT_FOUND"):
                toks = [t for t in re.split(r"[:#/_|.\-\s]+", doc_id) if len(t) >= 2]
                queries: List[str] = []
                if toks:
                    queries.append(" ".join(toks[:6]))
                    if len(toks) > 2:
                        queries.append(" ".join(toks[:2]))
                    if len(toks) > 1:
                        queries.append(toks[1])
                matches: List[Tuple[str, str, str]] = []
                for q_str in queries:
                    s_raw = self._exec_tag("kb", f"search top:3 {q_str[:200]}", timeout_s=timeout_s)
                    s_body = _extract_envelope_body(str(s_raw.get("envelope", "")))
                    matches = _KB_SEARCH_HDR_RE.findall(s_body)
                    if matches:
                        break
                if matches:
                    sugg = " | ".join(f'doc_id="{m[2].strip()}" ({m[0].strip()})' for m in matches[:3])
                    res["text"] = res["text"].rstrip() + f"\nDID_YOU_MEAN: {sugg}"

        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return res

    def _format_result(
        self,
        tool_name: str,
        raw: Dict[str, Any],
        t0: float,
        *,
        allow_syntax_diag: bool = False,
        cap_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        status = str(raw.get("status", "ERR"))
        code = str(raw.get("code", "UNKNOWN"))
        envelope = str(raw.get("envelope", ""))
        body = _extract_envelope_body(envelope)
        hits = int(raw.get("hits", -1))
        truncated = bool(raw.get("truncated", False))
        binary_sanitized = bool(raw.get("binary_sanitized", False))
        hex_preview = str(raw.get("hex_preview") or "")
        if binary_sanitized and hex_preview and "[hex_preview=" not in body:
            body = f"{body}\n[hex_preview={hex_preview}]"

        # Distinguish normal semantic results (OK, PARTIAL, EMPTY/NOT_FOUND, verify SYNTAX_DIAG)
        # from execution/protocol errors (INVALID_QUERY, TIMEOUT, UNSUPPORTED, internal ERR).
        if status in ("OK", "PARTIAL", "EMPTY"):
            is_error = False
        elif allow_syntax_diag and status == "ERR" and code == "SYNTAX_DIAG":
            is_error = False
        else:
            is_error = True

        truncated_bytes = 0
        if not self.legacy_ergonomics:
            eff_cap = self.max_output_bytes if cap_bytes is None else cap_bytes
            body, truncated_bytes = _cap_output_head_tail(body, eff_cap)
            if truncated_bytes > 0:
                truncated = True

        result: Dict[str, Any] = {
            "tool": tool_name,
            "ok": not is_error,
            "is_error": is_error,
            "status": status,
            "code": code,
            "text": body,
            "hits": hits,
            "truncated": truncated,
            "truncated_bytes": truncated_bytes,
            "binary_sanitized": binary_sanitized,
            "hex_preview": hex_preview,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        if allow_syntax_diag:
            result["verified"] = (status == "OK")
        return result
