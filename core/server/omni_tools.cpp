/* core/server/omni_tools.cpp -- Native C++ in-runtime `omni_5` tool loop & runtime.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 */
#ifdef RAD_OMNI_ONLY

#include "server/omni_tools.h"

#include "rad_internal.h"
#include "util/json.h"

#include <coproc/cos_bus_abi_v1.h>
#include <coproc/math_coproc.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <regex>
#include <sstream>
#include <thread>

#if defined(__linux__)
#include <sys/eventfd.h>
#include <unistd.h>
#endif

namespace rad {
namespace server {

namespace {

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back((c >= 'A' && c <= 'Z') ? (char)(c + 32) : c);
    }
    return out;
}

std::string trim_copy(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return std::string(s.substr(a, b - a));
}

bool dir_exists(const std::string& p) {
    if (p.empty()) return false;
    std::error_code ec;
    return std::filesystem::is_directory(p, ec);
}

bool file_or_dir_exists(const std::string& p) {
    if (p.empty()) return false;
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

std::string self_exe_dir() {
#if defined(__linux__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::error_code ec;
        return std::filesystem::path(buf).parent_path().string();
    }
#endif
    return {};
}

bool env_is_falsy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    const std::string lo = ascii_lower(trim_copy(v));
    return lo == "0" || lo == "false" || lo == "off" || lo == "no";
}

std::vector<std::string> split_csv_local(std::string_view s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t c = s.find(',', pos);
        const std::string tok = trim_copy(c == std::string_view::npos ? s.substr(pos) : s.substr(pos, c - pos));
        if (!tok.empty()) out.push_back(tok);
        if (c == std::string_view::npos) break;
        pos = c + 1;
    }
    return out;
}

bool is_valid_pack_id(std::string_view s) {
    if (s.empty() || s.size() > 128) return false;
    for (unsigned char c : s) {
        const bool ok = std::isalnum(c) || c == '_' || c == '.' || c == ':' ||
                        c == '/' || c == '@' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool has_whitespace(std::string_view s) {
    for (unsigned char c : s) if (std::isspace(c)) return true;
    return false;
}

/* Reformat `<kb>search` output headers `[Title] (pack | id)` -> `[Title] (pack | doc_id="id")`. */
std::string reformat_kb_search(std::string_view body) {
    static const std::regex kHdrRe(R"(^\[([^\]]+)\]\s+\(([^|\s)]+)\s*(?:\|[^|)]*)?\|\s*([^\s)]+)\)\s*$)");
    std::string out;
    out.reserve(body.size() + 64);
    size_t pos = 0;
    while (pos <= body.size()) {
        const size_t nl = body.find('\n', pos);
        const std::string line = (nl == std::string_view::npos)
                                     ? std::string(body.substr(pos))
                                     : std::string(body.substr(pos, nl - pos));
        std::smatch m;
        if (std::regex_match(line, m, kHdrRe)) {
            out += "[" + m[1].str() + "] (" + m[2].str() + " | doc_id=\"" + m[3].str() + "\")";
        } else {
            out += line;
        }
        if (nl == std::string_view::npos) break;
        out.push_back('\n');
        pos = nl + 1;
    }
    return out;
}

std::vector<std::pair<std::string, std::string>> extract_kb_search_matches(std::string_view body) {
    static const std::regex kHdrRe(R"(^\[([^\]]+)\]\s+\(([^|\s)]+)\s*(?:\|[^|)]*)?\|\s*([^\s)]+)\)\s*$)");
    std::vector<std::pair<std::string, std::string>> matches;
    size_t pos = 0;
    while (pos <= body.size() && matches.size() < 3) {
        const size_t nl = body.find('\n', pos);
        const std::string line = (nl == std::string_view::npos)
                                     ? std::string(body.substr(pos))
                                     : std::string(body.substr(pos, nl - pos));
        std::smatch m;
        if (std::regex_match(line, m, kHdrRe)) {
            matches.emplace_back(trim_copy(m[3].str()), trim_copy(m[1].str()));
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    return matches;
}

/* Tool specs matching CORE5_SCOPED_V3_DESCRIPTIONS verbatim. */
constexpr std::string_view kCore5SystemContract =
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
    "retrieved canonical numbers, paths, units, and names verbatim.";

constexpr std::string_view kDescKbSearch =
    "BM25 search across the offline primary-source reference library (returns doc_id, pack, "
    "titles, and snippets across technical, scientific, standards, and domain manuals). "
    "Use for authoritative external specs, API signatures, RFCs, constants, standards, or "
    "multi-hop docs. Built-in packs are indexed in English — translate non-English queries "
    "to English or Latin/scientific terms when searching, note country/jurisdiction on law "
    "or finance topics, and answer in the user's language. Skip for conceptual meta-questions "
    "about chat/prompt syntax, casual chat, creative writing, opinions, general history, "
    "politics, everyday knowledge, or self-contained formatting/text-transformation tasks.";

constexpr std::string_view kDescKbGet =
    "Fetch full offline reference doc(s) by exact doc_id (or batch doc_ids up to 6) with "
    "LINKS neighbor IDs for multi-hop lookup. Use with doc IDs from omni_kb_search or LINKS "
    "when authoritative external specs, APIs, constants, or standards are needed.";

constexpr std::string_view kDescMath =
    "Exact arbitrary-precision numeric math, units, number theory, and matrix evaluator. "
    "Use for non-trivial numerical calculations or unit conversions; skip trivial arithmetic "
    "or casual chat.";

constexpr std::string_view kDescSym =
    "Symbolic algebra/CAS (simplify, expand, diff, integrate, solve, solve_sys, factor). "
    "Use for non-trivial symbolic algebra or equation solving; skip trivial arithmetic or "
    "casual chat.";

constexpr std::string_view kDescLua =
    "Lua 5.4 sandbox: math, string, table, utf8, bit32, io.write, tohex/fromhex; no "
    "files/network/os. Use for enumeration, DP, combinatorics, algorithm prototyping, or "
    "exact programmatic verification; skip trivial arithmetic or ordinary prose. "
    "Do NOT call for creative writing or pure formatting/word/letter-count style constraints.";

/* Identifier splitter supporting snake_case, kebab-case, and camelCase/PascalCase. */
std::unordered_set<std::string> tokenize_identifier(std::string_view text) {
    std::unordered_set<std::string> out;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        while (i < n && !std::isalnum((unsigned char)text[i])) ++i;
        if (i >= n) break;
        const size_t start = i;
        while (i < n && std::isalnum((unsigned char)text[i])) ++i;
        const std::string_view part = text.substr(start, i - start);
        out.insert(ascii_lower(part));
        /* Sub-split camelCase/PascalCase & digits */
        size_t j = 0;
        while (j < part.size()) {
            const size_t sub_start = j;
            if (std::isdigit((unsigned char)part[j])) {
                while (j < part.size() && std::isdigit((unsigned char)part[j])) ++j;
            } else if (std::isupper((unsigned char)part[j])) {
                ++j;
                if (j < part.size() && std::islower((unsigned char)part[j])) {
                    while (j < part.size() && std::islower((unsigned char)part[j])) ++j;
                } else {
                    while (j < part.size() && std::isupper((unsigned char)part[j]) &&
                           (j + 1 == part.size() || !std::islower((unsigned char)part[j + 1]))) {
                        ++j;
                    }
                }
            } else {
                while (j < part.size() && std::islower((unsigned char)part[j])) ++j;
            }
            if (j > sub_start) out.insert(ascii_lower(part.substr(sub_start, j - sub_start)));
        }
    }
    return out;
}

bool set_intersects(const std::unordered_set<std::string>& a,
                    std::initializer_list<const char*> kws) {
    for (const char* k : kws) {
        if (a.count(k) > 0) return true;
    }
    return false;
}

std::string extract_tool_name(const json& tool_def) {
    if (!tool_def.is_object()) return {};
    auto fn = tool_def.find("function");
    if (fn != tool_def.end() && fn->is_object()) {
        auto nm = fn->find("name");
        if (nm != fn->end() && nm->is_string()) return trim_copy(nm->get_ref<const std::string&>());
    }
    auto nm = tool_def.find("name");
    if (nm != tool_def.end() && nm->is_string()) return trim_copy(nm->get_ref<const std::string&>());
    return {};
}

std::string extract_tool_description(const json& tool_def) {
    if (!tool_def.is_object()) return {};
    auto fn = tool_def.find("function");
    if (fn != tool_def.end() && fn->is_object()) {
        auto d = fn->find("description");
        if (d != fn->end() && d->is_string()) return d->get<std::string>();
    }
    auto d = tool_def.find("description");
    if (d != tool_def.end() && d->is_string()) return d->get<std::string>();
    return {};
}

std::string extract_tool_param_text(const json& tool_def) {
    if (!tool_def.is_object()) return {};
    const json* params = nullptr;
    auto fn = tool_def.find("function");
    if (fn != tool_def.end() && fn->is_object() && fn->contains("parameters")) {
        params = &fn->at("parameters");
    } else if (tool_def.contains("parameters")) {
        params = &tool_def.at("parameters");
    }
    if (!params || !params->is_object()) return {};
    auto props = params->find("properties");
    if (props == params->end() || !props->is_object()) return {};
    std::string out;
    for (auto it = props->begin(); it != props->end(); ++it) {
        if (!out.empty()) out.push_back(' ');
        out += it.key();
        if (it.value().is_object()) {
            auto d = it.value().find("description");
            if (d != it.value().end() && d->is_string()) {
                out.push_back(' ');
                out += d->get_ref<const std::string&>();
            }
        }
    }
    return out;
}

/* Fail-open capability-class yielding (Blueprint §4.3 / Ergo P1-6):
 * Requires unambiguous tool-name token match OR explicit compound execution phrase —
 * NEVER yields omni_kb or omni_math just because a generic `bash` description mentions
 * "search" or "math"! */
std::unordered_set<std::string> infer_yielded_omni_tools(const json& client_tools) {
    std::unordered_set<std::string> suppressed;
    if (!client_tools.is_array() || client_tools.empty()) return suppressed;

    static const std::regex kCompoundLua(
        R"(\b(?:(?:run|exec|execute|eval|evaluate|invoke|launch)[\s_-]+(?:command|cmd|shell|bash|script|code|python|lua|program|snippet|sandbox|terminal)|(?:command|cmd|shell|bash|script|code|python|lua)[\s_-]+(?:runner|exec|executor|interpreter|repl|sandbox|eval)|python[\s_-]+repl|code[\s_-]+interpreter|shell[\s_-]+command|terminal[\s_-]+command|(?:sandboxed?|caller[\s_-]+managed)[\s_-]+(?:script|code|runtime|sandbox))\b)",
        std::regex::icase);
    static const std::regex kCompoundMath(
        R"(\b(?:(?:eval|evaluate|compute|calculate)[\s_-]+(?:math|mathematical|numeric|numerical|expression|matrix|determinant|unit|units|factorial|binomial|gcd|lcm)|unit[\s_-]+conversion|mathematical[\s_-]+expression)\b)",
        std::regex::icase);
    static const std::regex kCompoundSym(
        R"(\b(?:symbolic[\s_-]+(?:eq|equation|math|algebra|solve)|solve[\s_-]+symbolic|algebraic[\s_-]+equation)\b)",
        std::regex::icase);
    static const std::regex kCompoundKb(
        R"(\b(?:(?:search|query|lookup)[\s_-]+(?:internal[\s_-]+)?(?:kb|docs?|documentation|manual|spec|knowledge|reference)|(?:kb|doc|document|documentation|knowledge)[\s_-]+(?:search|lookup|store))\b)",
        std::regex::icase);

    for (const json& t : client_tools) {
        const std::string name = extract_tool_name(t);
        if (name.empty()) continue;
        const std::string desc = extract_tool_description(t);
        const std::string param_txt = extract_tool_param_text(t);
        const std::string full_text = name + " " + desc + " " + param_txt;
        const auto name_toks = tokenize_identifier(name);
        const auto full_toks = tokenize_identifier(full_text);

        /* lua domain */
        const bool lua_name = set_intersects(name_toks, {
            "lua", "bash", "shell", "sh", "zsh", "terminal", "tty", "pty",
            "sandbox", "sandboxed", "repl", "interpreter", "runner", "subprocess"
        });
        const bool lua_verb_noun =
            set_intersects(name_toks, { "run", "exec", "execute", "eval" }) &&
            set_intersects(full_toks, {
                "script", "command", "cmd", "shell", "bash", "lua", "python",
                "sandbox", "sandboxed", "terminal", "code"
            });
        if (lua_name || lua_verb_noun || std::regex_search(full_text, kCompoundLua)) {
            suppressed.insert("omni_lua");
        }

        /* math domain (exclude generic "unit"/"units" so tools like `unit_test` never suppress omni_math) */
        const bool math_name = set_intersects(name_toks, {
            "math", "mathematical", "calc", "calculator", "arithmetic", "factorial",
            "numeric", "binomial", "gcd", "lcm", "matrix", "determinant", "det"
        });
        if (math_name || std::regex_search(full_text, kCompoundMath)) {
            suppressed.insert("omni_math");
        }

        /* sym domain */
        const bool sym_name = set_intersects(name_toks, {
            "sym", "sympy", "cas", "algebra", "algebraic", "symbolic", "differentiate", "integrate"
        });
        if (sym_name || std::regex_search(full_text, kCompoundSym)) {
            suppressed.insert("omni_sym");
        }

        /* kb domain */
        const bool kb_name = set_intersects(name_toks, {
            "kb", "knowledge", "skillpack", "docsearch", "docs", "documentation"
        });
        if (kb_name || std::regex_search(full_text, kCompoundKb)) {
            suppressed.insert("omni_kb_search");
            suppressed.insert("omni_kb_get");
        }
    }
    return suppressed;
}

std::unordered_set<std::string> expand_disable_tools(const std::vector<std::string>& items) {
    std::unordered_set<std::string> out;
    for (const std::string& raw : items) {
        const std::string k = ascii_lower(trim_copy(raw));
        if (k.empty()) continue;
        if (k == "kb") {
            out.insert("omni_kb_search");
            out.insert("omni_kb_get");
        } else if (k == "math") {
            out.insert("omni_math");
        } else if (k == "sym") {
            out.insert("omni_sym");
        } else if (k == "lua") {
            out.insert("omni_lua");
        } else {
            out.insert(k);
        }
    }
    return out;
}

/* ================================================================== O(N) 3-state protocol scanner */

struct ToolBlockSpec {
    std::string_view open_tag;
    std::string_view close_a;
    std::string_view close_b; /* optional alternative closer */
};

/* Ordered longest/most-specific first. Covers ALL 5 templates:
 *   Qwen (<tool_call>, <function=), NemoChonk ([TOOL_CALLS]), Gemma 4 (<|tool_call>),
 *   Harmony (<|channel|>commentary to=functions., to=functions.),
 *   Muse 1.5 (<atem:function_calls>, <atem:invoke, to=commentary<|message|>). */
constexpr ToolBlockSpec kToolBlockSpecs[] = {
    { "<|channel|>commentary to=functions.", "<|call|>", "</tool_call>" },
    { "to=commentary<|message|>",            "<|call|>", "</atem:function_calls>" },
    { "<atem:function_calls>",               "</atem:function_calls>", "" },
    { "<atem:invoke",                        "</atem:invoke>", "</atem:function_calls>" },
    { "<tool_call>",                         "</tool_call>", "" },
    { "<|tool_call>",                        "<|tool_call|>", "<call|>" },
    { "[TOOL_CALLS]",                        "[/TOOL_CALLS]", "" },
    { "<function=",                          "</function>", "</tool_call>" },
    { "to=functions.",                       "<|call|>", "" },
};

bool is_ident_boundary_before(std::string_view s, size_t pos) {
    if (pos == 0) return true;
    const unsigned char prev = (unsigned char)s[pos - 1];
    return !std::isalnum(prev) && prev != '_';
}

/* Match a CommonMark fenced code block opener at line start `pos`.
 * Returns true and fills `fence_ch`, `fence_len`, `bq_depth`, `next_line`. */
bool match_md_fence_open(std::string_view s, size_t line_start,
                         char* fence_ch, int* fence_len, int* bq_depth, size_t* next_line) {
    size_t i = line_start;
    int spaces = 0;
    int bq = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '>')) {
        if (s[i] == '>') {
            ++bq;
            spaces = 0;
            ++i;
            if (i < s.size() && s[i] == ' ') ++i;
        } else {
            if (++spaces >= 4) return false;
            ++i;
        }
    }
    if (i >= s.size() || (s[i] != '`' && s[i] != '~')) return false;
    const char ch = s[i];
    int run = 0;
    while (i < s.size() && s[i] == ch) { ++run; ++i; }
    if (run < 3) return false;
    /* CommonMark §4.5: backtick info string cannot contain backticks. */
    size_t j = i;
    while (j < s.size() && s[j] != '\n' && s[j] != '\r') {
        if (ch == '`' && s[j] == '`') return false;
        ++j;
    }
    if (j < s.size() && s[j] == '\r') ++j;
    if (j < s.size() && s[j] == '\n') ++j;
    *fence_ch = ch;
    *fence_len = run;
    *bq_depth = bq;
    *next_line = j;
    return true;
}

bool match_md_fence_close(std::string_view s, size_t line_start,
                          char fence_ch, int open_len, int open_bq_depth, size_t* next_line) {
    size_t i = line_start;
    int spaces = 0;
    int bq = 0;
    while (i < s.size() && (s[i] == ' ' || (open_bq_depth > 0 && s[i] == '>'))) {
        if (s[i] == '>') {
            ++bq;
            spaces = 0;
            ++i;
            if (i < s.size() && s[i] == ' ') ++i;
        } else {
            if (++spaces >= 4) return false;
            ++i;
        }
    }
    if (open_bq_depth > 0 && bq < open_bq_depth) {
        /* CommonMark §5.1: blockquote exited implicitly on a less-quoted line. */
        size_t j = i;
        while (j < s.size() && s[j] != '\n') ++j;
        if (j < s.size()) ++j;
        *next_line = line_start; /* re-process this non-quoted line in Normal state */
        return true;
    }
    int run = 0;
    while (i < s.size() && s[i] == fence_ch) { ++run; ++i; }
    if (run < open_len) return false;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    if (i < s.size() && s[i] != '\n' && s[i] != '\r') return false;
    if (i < s.size() && s[i] == '\r') ++i;
    if (i < s.size() && s[i] == '\n') ++i;
    *next_line = i;
    return true;
}

struct ProtocolScanResult {
    std::vector<std::pair<size_t, size_t>> closed_blocks;
    size_t                                 unclosed_start = std::string_view::npos;
};

/* Single-pass strict O(N) 3-state scanner: NORMAL / IN_MD_FENCE / IN_TOOL_BLOCK. */
ProtocolScanResult scan_tool_protocol_blocks(std::string_view s) {
    ProtocolScanResult res;
    enum class State { Normal, InMdFence, InToolBlock };
    State st = State::Normal;
    char md_ch = 0;
    int md_len = 0;
    int md_bq = 0;
    const ToolBlockSpec* active_spec = nullptr;
    size_t tool_open_pos = std::string_view::npos;
    bool at_line_start = true;

    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        if (st == State::InMdFence) {
            if (at_line_start) {
                size_t next_ln = i;
                if (match_md_fence_close(s, i, md_ch, md_len, md_bq, &next_ln)) {
                    st = State::Normal;
                    i = next_ln;
                    at_line_start = true;
                    continue;
                }
            }
            /* Skip to next newline in O(1) via memchr/find. */
            const size_t nl = s.find('\n', i);
            if (nl == std::string_view::npos) break;
            i = nl + 1;
            at_line_start = true;
            continue;
        }

        if (st == State::InToolBlock) {
            /* Strictly ignore line-leading markdown fences while inside IN_TOOL_BLOCK! */
            const size_t ca = active_spec->close_a.empty()
                                  ? std::string_view::npos
                                  : s.find(active_spec->close_a, i);
            const size_t cb = active_spec->close_b.empty()
                                  ? std::string_view::npos
                                  : s.find(active_spec->close_b, i);
            size_t best_pos = std::string_view::npos;
            size_t best_len = 0;
            if (ca != std::string_view::npos) {
                best_pos = ca;
                best_len = active_spec->close_a.size();
            }
            if (cb != std::string_view::npos && (best_pos == std::string_view::npos || cb < best_pos)) {
                best_pos = cb;
                best_len = active_spec->close_b.size();
            }
            if (best_pos == std::string_view::npos) {
                res.unclosed_start = tool_open_pos;
                return res;
            }
            res.closed_blocks.emplace_back(tool_open_pos, best_pos + best_len);
            i = best_pos + best_len;
            st = State::Normal;
            active_spec = nullptr;
            tool_open_pos = std::string_view::npos;
            at_line_start = (i > 0 && s[i - 1] == '\n');
            continue;
        }

        /* State::Normal */
        if (at_line_start) {
            char fch = 0;
            int flen = 0;
            int fbq = 0;
            size_t next_ln = i;
            if (match_md_fence_open(s, i, &fch, &flen, &fbq, &next_ln)) {
                st = State::InMdFence;
                md_ch = fch;
                md_len = flen;
                md_bq = fbq;
                i = next_ln;
                at_line_start = true;
                continue;
            }
        }

        const char ch = s[i];
        if (ch == '\n') {
            at_line_start = true;
            ++i;
            continue;
        }
        if (ch == '`') {
            size_t j = i;
            while (j < n && s[j] == '`') ++j;
            const int run = (int)(j - i);
            /* CommonMark §6.1: only treat a backtick run as an inline code span if a matching
             * closing run of exact length `run` exists before the next blank line / EOF.
             * An unmatched backtick is literal text and MUST NOT suppress tool-protocol scanning! */
            size_t k = j;
            bool prev_nl = false;
            size_t close_end = std::string_view::npos;
            while (k < n) {
                if (s[k] == '\n') {
                    if (prev_nl) break; /* blank line terminates paragraph */
                    prev_nl = true;
                    ++k;
                    continue;
                }
                if (s[k] != ' ' && s[k] != '\t' && s[k] != '\r') prev_nl = false;
                if (s[k] == '`') {
                    size_t m = k;
                    while (m < n && s[m] == '`') ++m;
                    if ((int)(m - k) == run) {
                        close_end = m;
                        break;
                    }
                    k = m;
                    continue;
                }
                ++k;
            }
            if (close_end != std::string_view::npos) {
                i = close_end;
                at_line_start = false;
            } else {
                i = j;
                at_line_start = false;
            }
            continue;
        }

        /* Fast character filter: tool openers only start with '<', '[', or 't'. */
        if (ch == '<' || ch == '[' || ch == 't') {
            bool matched = false;
            for (const ToolBlockSpec& spec : kToolBlockSpecs) {
                if (spec.open_tag[0] != ch) continue;
                if (i + spec.open_tag.size() > n) continue;
                if (s.compare(i, spec.open_tag.size(), spec.open_tag) != 0) continue;
                if (ch == 't' && !is_ident_boundary_before(s, i)) continue;
                if (spec.open_tag == "<atem:invoke") {
                    const size_t after = i + spec.open_tag.size();
                    if (after < n) {
                        const char nc = s[after];
                        if (nc != '>' && nc != ' ' && nc != '\t' && nc != '\n' && nc != '\r') {
                            continue;
                        }
                    }
                }
                st = State::InToolBlock;
                active_spec = &spec;
                tool_open_pos = i;
                i += spec.open_tag.size();
                matched = true;
                break;
            }
            if (matched) continue;
        }

        if (ch != ' ' && ch != '\t' && ch != '\r') at_line_start = false;
        ++i;
    }

    return res;
}

/* Recursive canonical sorted-key JSON serialization for collision-free memoization. */
std::string canonical_json_str(const json& v) {
    if (v.is_object()) {
        std::vector<std::string> keys;
        keys.reserve(v.size());
        for (auto it = v.begin(); it != v.end(); ++it) keys.push_back(it.key());
        std::sort(keys.begin(), keys.end());
        std::string out = "{";
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += json(keys[i]).dump();
            out.push_back(':');
            out += canonical_json_str(v.at(keys[i]));
        }
        out.push_back('}');
        return out;
    }
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += canonical_json_str(v[i]);
        }
        out.push_back(']');
        return out;
    }
    return v.dump();
}

}  /* namespace */

/* ================================================================== mode parsers */

bool parse_omni_tools_mode(std::string_view s, OmniToolsMode* out) {
    const std::string lo = ascii_lower(trim_copy(s));
    if (lo == "off" || lo == "false" || lo == "0" || lo == "none") {
        *out = OmniToolsMode::Off;
        return true;
    }
    if (lo == "auto") {
        *out = OmniToolsMode::Auto;
        return true;
    }
    if (lo == "omni_5" || lo == "omni5" || lo == "on" || lo == "true" || lo == "1" ||
        lo == "omni_5_scoped_v3" || lo == "core5_scoped_v3") {
        *out = OmniToolsMode::Omni5;
        return true;
    }
    if (lo == "omni_4_nolua" || lo == "omni4_nolua" || lo == "omni4") {
        *out = OmniToolsMode::Omni4NoLua;
        return true;
    }
    return false;
}

const char* omni_tools_mode_name(OmniToolsMode m) {
    switch (m) {
        case OmniToolsMode::Off:        return "off";
        case OmniToolsMode::Auto:       return "auto";
        case OmniToolsMode::Omni4NoLua: return "omni_4_nolua";
        case OmniToolsMode::Omni5:      return "omni_5";
    }
    return "off";
}

bool parse_drop_prior_think_mode(std::string_view s, DropPriorThinkMode* out) {
    const std::string lo = ascii_lower(trim_copy(s));
    if (lo == "auto") { *out = DropPriorThinkMode::Auto; return true; }
    if (lo == "always" || lo == "on" || lo == "true" || lo == "1") {
        *out = DropPriorThinkMode::Always; return true;
    }
    if (lo == "never" || lo == "off" || lo == "false" || lo == "0") {
        *out = DropPriorThinkMode::Never; return true;
    }
    return false;
}

const char* drop_prior_think_mode_name(DropPriorThinkMode m) {
    switch (m) {
        case DropPriorThinkMode::Auto:   return "auto";
        case DropPriorThinkMode::Always: return "always";
        case DropPriorThinkMode::Never:  return "never";
    }
    return "auto";
}

/* ================================================================== exe-anchored discovery */

std::string discover_omni_kb_path(const std::string& explicit_path) {
    if (!explicit_path.empty()) {
        return file_or_dir_exists(explicit_path) ? explicit_path : std::string{};
    }
    if (const char* env_kb = std::getenv("RADIANCE_KB_PATH"); env_kb && *env_kb) {
        if (file_or_dir_exists(env_kb)) return std::string(env_kb);
    }
    if (const char* env_home = std::getenv("RADIANCE_HOME"); env_home && *env_home) {
        const std::string cand = (std::filesystem::path(env_home) / "coproc_kb").string();
        if (dir_exists(cand)) return cand;
    }
    const std::string exe_dir = self_exe_dir();
    if (!exe_dir.empty()) {
        const std::filesystem::path ed(exe_dir);
        const std::string cands[] = {
            (ed / ".." / "share" / "radiance" / "coproc_kb").lexically_normal().string(),
            (ed / ".." / "radiance_home" / "coproc_kb").lexically_normal().string(),
            (ed / "coproc_kb").string(),
        };
        for (const std::string& c : cands) {
            if (dir_exists(c)) return c;
        }
    }
    static constexpr const char* kSysPaths[] = {
        "/opt/radiance/share/radiance/coproc_kb",
        "/opt/radiance/coproc_kb",
        "/usr/local/share/radiance/coproc_kb",
    };
    for (const char* p : kSysPaths) {
        if (dir_exists(p)) return std::string(p);
    }
    return {};
}

std::string discover_omni_skillpacks_dir(const std::string& explicit_path) {
    if (!explicit_path.empty()) {
        return dir_exists(explicit_path) ? explicit_path : std::string{};
    }
    if (const char* env_sp = std::getenv("RADIANCE_SKILLPACKS_DIR"); env_sp && *env_sp) {
        if (dir_exists(env_sp)) return std::string(env_sp);
    }
    if (const char* env_home = std::getenv("RADIANCE_HOME"); env_home && *env_home) {
        const std::string cand = (std::filesystem::path(env_home) / "skillpacks").string();
        if (dir_exists(cand)) return cand;
    }
    const std::string exe_dir = self_exe_dir();
    if (!exe_dir.empty()) {
        const std::filesystem::path ed(exe_dir);
        const std::string cands[] = {
            (ed / ".." / "share" / "radiance" / "skillpacks").lexically_normal().string(),
            (ed / ".." / "radiance_home" / "skillpacks").lexically_normal().string(),
            (ed / "skillpacks").string(),
        };
        for (const std::string& c : cands) {
            if (dir_exists(c)) return c;
        }
    }
    static constexpr const char* kSysPaths[] = {
        "/opt/radiance/share/radiance/skillpacks",
        "/opt/radiance/skillpacks",
        "/usr/local/share/radiance/skillpacks",
    };
    for (const char* p : kSysPaths) {
        if (dir_exists(p)) return std::string(p);
    }
    return {};
}

std::future<std::shared_ptr<coproc::KbCoprocessor>> start_async_kb_load(const OmniToolsConfig& cfg) {
    return std::async(std::launch::async, [cfg]() -> std::shared_ptr<coproc::KbCoprocessor> {
        const bool no_kb = cfg.no_kb || env_is_falsy("RADIANCE_KB_ENABLED") ||
                           env_is_falsy("COS_KB_ENABLED");
        if (no_kb) return nullptr;
        const std::string kb_dir = discover_omni_kb_path(cfg.kb_path);
        if (kb_dir.empty()) return nullptr;
        const std::string sp_dir = discover_omni_skillpacks_dir(cfg.skillpacks_dir);

        coproc::KbConfig kbc;
        kbc.root_path = kb_dir;
        kbc.skillpacks_dir = sp_dir;
        kbc.tag = "kb";
        kbc.enable_packs = cfg.enable_packs;
        kbc.disable_packs = cfg.disable_packs;
        if (kbc.enable_packs.empty()) {
            if (const char* e = std::getenv("RADIANCE_KB_ENABLE_PACKS"); e && *e)
                kbc.enable_packs = split_csv_local(e);
            else if (const char* e2 = std::getenv("COS_KB_ENABLE_PACKS"); e2 && *e2)
                kbc.enable_packs = split_csv_local(e2);
        }
        if (kbc.disable_packs.empty()) {
            if (const char* e = std::getenv("RADIANCE_KB_DISABLE_PACKS"); e && *e)
                kbc.disable_packs = split_csv_local(e);
            else if (const char* e2 = std::getenv("COS_KB_DISABLE_PACKS"); e2 && *e2)
                kbc.disable_packs = split_csv_local(e2);
        }
        auto kb = std::make_shared<coproc::KbCoprocessor>(std::move(kbc));
        std::string err;
        if (!kb->reindex(&err)) {
            RAD_WARN("omni-tools: KB reindex failed (%s); continuing without offline KB",
                     err.c_str());
            return nullptr;
        }
        RAD_INFO("omni-tools: loaded offline KB snapshot (%zu docs)", kb->doc_count());
        return kb;
    });
}

/* ================================================================== OmniToolRuntime */

OmniToolRuntime::~OmniToolRuntime() {
    shutdown();
}

void OmniToolRuntime::shutdown() {
    if (lua_pool_) {
        lua_pool_->shutdown();
        lua_pool_.reset();
    }
    kb_.reset();
    effective_mode_ = OmniToolsMode::Off;
}

bool OmniToolRuntime::init(const OmniToolsConfig& cfg,
                           int64_t max_seqs,
                           OmniToolsMode profile_default_mode,
                           std::shared_ptr<coproc::KbCoprocessor> preloaded_kb) {
    shutdown();
    cfg_ = cfg;
    cfg_.max_tool_rounds = std::clamp(cfg_.max_tool_rounds, 1, 32);
    cfg_.lua_timeout_ms  = std::clamp(cfg_.lua_timeout_ms, 100, 30000);

    OmniToolsMode target = cfg_.mode;
    if (target == OmniToolsMode::Auto) {
        target = profile_default_mode;
    }
    if (target == OmniToolsMode::Off || target == OmniToolsMode::Auto) {
        effective_mode_ = OmniToolsMode::Off;
        return false;
    }

    const bool no_kb = cfg_.no_kb || env_is_falsy("RADIANCE_KB_ENABLED") ||
                       env_is_falsy("COS_KB_ENABLED");
    if (!no_kb) {
        if (preloaded_kb) {
            kb_ = std::move(preloaded_kb);
        } else {
            auto fut = start_async_kb_load(cfg_);
            kb_ = fut.get();
        }
    }

    const auto disabled = expand_disable_tools(cfg_.disable_tools);
    if (target == OmniToolsMode::Omni5 && disabled.count("omni_lua") == 0) {
        const std::string cli_path = discover_cos_exec_cli(cfg_.cos_exec_cli_path);
        if (!cli_path.empty()) {
            OmniLuaConfig lcfg;
            lcfg.cos_exec_cli_path = cli_path;
            lcfg.max_workers = cfg_.lua_workers > 0
                                   ? std::clamp(cfg_.lua_workers, 1, 16)
                                   : (int)std::clamp<int64_t>(max_seqs / 2, 2, 4);
            lcfg.timeout_ms = cfg_.lua_timeout_ms;
            lua_pool_ = std::make_unique<OmniLuaPool>(std::move(lcfg));
            effective_mode_ = OmniToolsMode::Omni5;
        } else {
            RAD_WARN("omni-tools: cos_exec_cli not found; degrading omni_5 -> omni_4_nolua");
            effective_mode_ = OmniToolsMode::Omni4NoLua;
        }
    } else {
        effective_mode_ = (target == OmniToolsMode::Omni5)
                              ? OmniToolsMode::Omni4NoLua
                              : target;
    }

    if (active_tool_names().empty()) {
        RAD_WARN("omni-tools: no active omni_* tools available; disabling native omni tool loop");
        shutdown();
        return false;
    }
    return true;
}

void OmniToolRuntime::set_kb_for_test(std::shared_ptr<coproc::KbCoprocessor> kb) {
    kb_ = std::move(kb);
}

void OmniToolRuntime::set_lua_pool_for_test(std::unique_ptr<OmniLuaPool> pool) {
    lua_pool_ = std::move(pool);
}

void OmniToolRuntime::set_mode_for_test(OmniToolsMode m) {
    effective_mode_ = m;
}

std::vector<std::string> OmniToolRuntime::active_tool_names() const {
    if (effective_mode_ == OmniToolsMode::Off) return {};
    const OmniRouting rt = resolve_omni_tool_routing(
        json::array(), effective_mode_, kb_available(), lua_available(), cfg_.disable_tools);
    return rt.active_omni_order;
}

json OmniToolRuntime::server_info_json() const {
    json o;
    o["mode"] = omni_tools_mode_name(effective_mode_);
    o["active_tools"] = active_tool_names();
    o["kb_docs"] = kb_doc_count();
    o["lua_workers"] = lua_worker_count();
    o["drop_prior_think"] = drop_prior_think_mode_name(cfg_.drop_prior_think);
    return o;
}

OmniToolCallResult OmniToolRuntime::exec_kb_search(const json& args,
                                                   std::atomic<bool>* cancel,
                                                   int timeout_ms) const {
    OmniToolCallResult out;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&]() {
        out.latency_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
    };
    if (!kb_ || kb_->doc_count() == 0) {
        out.code = "UNAVAILABLE";
        out.text = "ERROR: offline KB is not loaded";
        finish();
        return out;
    }
    if (!args.is_object() || !args.contains("query") || !args["query"].is_string()) {
        out.code = "INVALID_QUERY";
        out.text = "ERROR: parameter 'query' must be a non-empty string";
        finish();
        return out;
    }
    std::string query = trim_copy(args["query"].get_ref<const std::string&>());
    if (query.empty() || query.size() > 1800) {
        out.code = "INVALID_QUERY";
        out.text = query.empty()
                       ? "ERROR: parameter 'query' must be a non-empty string"
                       : "ERROR: parameter 'query' exceeds 1800 bytes";
        finish();
        return out;
    }
    std::string pack;
    if (args.contains("pack") && !args["pack"].is_null()) {
        if (!args["pack"].is_string()) {
            out.code = "INVALID_QUERY";
            out.text = "ERROR: parameter 'pack' must be a string";
            finish();
            return out;
        }
        pack = trim_copy(args["pack"].get_ref<const std::string&>());
        if (!pack.empty() && !is_valid_pack_id(pack)) {
            out.code = "INVALID_QUERY";
            out.text = "ERROR: invalid 'pack' identifier";
            finish();
            return out;
        }
    }
    int limit = 3;
    if (args.contains("limit") && !args["limit"].is_null()) {
        if (!args["limit"].is_number_integer()) {
            out.code = "INVALID_QUERY";
            out.text = "ERROR: parameter 'limit' must be an integer in [1, 8]";
            finish();
            return out;
        }
        limit = std::clamp((int)args["limit"].get<int64_t>(), 1, 8);
    }

    std::string kb_query = "search ";
    if (!pack.empty()) kb_query += "pack:" + pack + " ";
    kb_query += "top:" + std::to_string(limit) + " " + query;

    coproc::CoRequest req;
    req.tag = "kb";
    req.query = std::move(kb_query);
    req.deterministic_budget = 2'000'000;
    coproc::CancelFlag local_cancel{false};
    coproc::CancelFlag& cflag = cancel ? *cancel : local_cancel;
    (void)timeout_ms;

    try {
        const coproc::CoResult cr = kb_->execute(req, cflag);
        if (cr.error == coproc::ErrorCode::Cancelled) {
            out.code = "CANCELLED";
            out.transient_error = true;
            out.text = "ERROR: omni_kb_search cancelled";
            finish();
            return out;
        }
        if (cr.error == coproc::ErrorCode::Timeout) {
            out.code = "TIMEOUT";
            out.transient_error = true;
            out.text = "ERROR: omni_kb_search timed out";
            finish();
            return out;
        }
        if (cr.error != coproc::ErrorCode::Ok) {
            out.code = std::string(coproc::to_string(cr.error));
            out.text = cr.payload.empty() ? ("ERROR: " + out.code) : cr.payload;
            finish();
            return out;
        }
        std::string body = reformat_kb_search(cr.payload);
        size_t tbytes = 0;
        body = utf8_safe_head_tail_cap(body, 4096, &tbytes);
        out.ok = true;
        out.is_error = false;
        out.status = (body == "NO_MATCH") ? "EMPTY" : "OK";
        out.code = (body == "NO_MATCH") ? "NOT_FOUND" : "OK";
        out.truncated = tbytes > 0;
        out.truncated_bytes = tbytes;
        out.text = std::move(body);
    } catch (const std::bad_alloc&) {
        out.code = "OOM";
        out.transient_error = true;
        out.text = "ERROR: omni_kb_search out of memory";
    } catch (const std::exception& e) {
        out.code = "INTERNAL";
        out.text = std::string("ERROR: omni_kb_search exception: ") + e.what();
    } catch (...) {
        out.code = "INTERNAL";
        out.text = "ERROR: omni_kb_search unknown exception";
    }
    finish();
    return out;
}

OmniToolCallResult OmniToolRuntime::exec_kb_get_single(std::string_view raw_doc_id,
                                                       std::atomic<bool>* cancel,
                                                       int timeout_ms,
                                                       size_t cap_bytes) const {
    OmniToolCallResult out;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&]() {
        out.latency_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
    };
    (void)timeout_ms;

    const std::string doc_id = trim_copy(raw_doc_id);
    if (doc_id.empty()) {
        out.code = "INVALID_QUERY";
        out.text = "ERROR: parameter 'doc_id' must be non-empty";
        finish();
        return out;
    }

    coproc::CancelFlag local_cancel{false};
    coproc::CancelFlag& cflag = cancel ? *cancel : local_cancel;

    /* Try exact doc_id FIRST so forgiving fallbacks never cross pack boundaries when an exact
     * match exists; then fall back to `<pack> | <id>`, `<pack>#<id>`, `<pack>/<id>`. */
    std::vector<std::string> candidates;
    auto push_cand = [&](const std::string& c) {
        if (!c.empty() && !has_whitespace(c) &&
            std::find(candidates.begin(), candidates.end(), c) == candidates.end()) {
            candidates.push_back(c);
        }
    };
    push_cand(doc_id);
    if (const size_t pipe = doc_id.rfind('|'); pipe != std::string::npos) {
        push_cand(trim_copy(std::string_view(doc_id).substr(pipe + 1)));
    }
    for (char sep : { '#', '/' }) {
        if (const size_t sp = doc_id.find(sep); sp != std::string::npos) {
            const std::string tail = doc_id.substr(sp + 1);
            if (!tail.empty() && tail.find(':') != std::string::npos) push_cand(tail);
        }
    }
    if (candidates.empty()) {
        out.code = "INVALID_QUERY";
        out.text = "ERROR: parameter 'doc_id' must not contain whitespace";
        finish();
        return out;
    }

    std::string resolved_id = candidates[0];
    std::string body;
    bool found = false;

    for (const std::string& cand : candidates) {
        coproc::CoRequest req;
        req.tag = "kb";
        req.query = "get " + cand;
        req.deterministic_budget = 2'000'000;
        const coproc::CoResult cr = kb_->execute(req, cflag);
        if (cr.error == coproc::ErrorCode::Cancelled) {
            out.code = "CANCELLED";
            out.transient_error = true;
            out.text = "ERROR: omni_kb_get cancelled";
            finish();
            return out;
        }
        if (cr.error == coproc::ErrorCode::Timeout) {
            out.code = "TIMEOUT";
            out.transient_error = true;
            out.text = "ERROR: omni_kb_get timed out";
            finish();
            return out;
        }
        if (cr.error != coproc::ErrorCode::Ok) {
            out.code = std::string(coproc::to_string(cr.error));
            out.text = cr.payload.empty() ? ("ERROR: " + out.code) : cr.payload;
            finish();
            return out;
        }
        if (cr.payload.rfind("NOT_FOUND", 0) != 0 && !cr.payload.empty()) {
            resolved_id = cand;
            body = cr.payload;
            found = true;
            break;
        }
        if (body.empty()) body = cr.payload.empty() ? ("NOT_FOUND " + cand) : cr.payload;
    }

    /* Bare pack name fallback: return primer + entry points when a pack ID is passed. */
    if (!found && is_valid_pack_id(doc_id) &&
        doc_id.find(':') == std::string::npos && doc_id.find('#') == std::string::npos) {
        coproc::CoRequest sreq;
        sreq.tag = "kb";
        sreq.query = "search pack:" + doc_id + " top:5 overview";
        sreq.deterministic_budget = 2'000'000;
        coproc::CoResult sr = kb_->execute(sreq, cflag);
        if (sr.error == coproc::ErrorCode::Ok && sr.payload == "NO_MATCH") {
            sreq.query = "search pack:" + doc_id + " top:5 a";
            sr = kb_->execute(sreq, cflag);
        }
        const std::string primer = trim_copy(kb_->format_mounted_primer({ doc_id }));
        const bool has_hits = (sr.error == coproc::ErrorCode::Ok && !sr.payload.empty() &&
                               sr.payload != "NO_MATCH");
        if (!primer.empty() || has_hits) {
            std::string joined = "[pack \"" + doc_id + "\" — pass a specific doc_id=\"...\" to fetch a document]";
            if (!primer.empty()) joined += "\n\n" + primer;
            if (has_hits) joined += "\n\nENTRY POINTS:\n" + reformat_kb_search(sr.payload);
            size_t tbytes = 0;
            out.text = utf8_safe_head_tail_cap(joined, cap_bytes, &tbytes);
            out.ok = true;
            out.is_error = false;
            out.status = "OK";
            out.code = "EXACT";
            out.truncated = tbytes > 0;
            out.truncated_bytes = tbytes;
            finish();
            return out;
        }
    }

    if (found) {
        /* Guarantee LINKS: line on every found document for 2-hop traversal. */
        if (body.find("\nLINKS:") == std::string::npos && body.rfind("LINKS:", 0) != 0) {
            const size_t hash_pos = resolved_id.find('#');
            const std::string base_id = (hash_pos == std::string::npos)
                                            ? resolved_id
                                            : resolved_id.substr(0, hash_pos);
            coproc::CoRequest lreq;
            lreq.tag = "kb";
            lreq.query = "links " + base_id;
            lreq.deterministic_budget = 2'000'000;
            const coproc::CoResult lr = kb_->execute(lreq, cflag);
            std::vector<std::string> nlines;
            if (lr.error == coproc::ErrorCode::Ok) {
                size_t p = 0;
                while (p <= lr.payload.size()) {
                    const size_t nl = lr.payload.find('\n', p);
                    const std::string ln = trim_copy(nl == std::string::npos
                                                         ? std::string_view(lr.payload).substr(p)
                                                         : std::string_view(lr.payload).substr(p, nl - p));
                    if (ln.rfind("Out:", 0) == 0 || ln.rfind("In:", 0) == 0) nlines.push_back(ln);
                    if (nl == std::string::npos) break;
                    p = nl + 1;
                }
            }
            if (!nlines.empty()) {
                body += "\nLINKS: ";
                for (size_t i = 0; i < nlines.size(); ++i) {
                    if (i > 0) body += " | ";
                    body += nlines[i];
                }
            } else {
                body += "\nLINKS: (none)";
            }
        }
        size_t tbytes = 0;
        out.text = utf8_safe_head_tail_cap(body, cap_bytes, &tbytes);
        out.ok = true;
        out.is_error = false;
        out.status = "OK";
        out.code = "EXACT";
        out.truncated = tbytes > 0;
        out.truncated_bytes = tbytes;
    } else {
        /* Near-miss DID_YOU_MEAN suggestions on NOT_FOUND. */
        std::vector<std::string> toks;
        std::string cur;
        for (char c : doc_id) {
            if (c == ':' || c == '#' || c == '/' || c == '_' || c == '|' || c == '.' || c == '-' || std::isspace((unsigned char)c)) {
                if (cur.size() >= 2) toks.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
        if (cur.size() >= 2) toks.push_back(cur);

        std::vector<std::string> queries;
        if (!toks.empty()) {
            std::string q6;
            for (size_t i = 0; i < std::min<size_t>(toks.size(), 6); ++i) {
                if (i > 0) q6.push_back(' ');
                q6 += toks[i];
            }
            queries.push_back(q6);
            if (toks.size() > 2) queries.push_back(toks[0] + " " + toks[1]);
            if (toks.size() > 1) queries.push_back(toks[1]);
        }
        std::vector<std::pair<std::string, std::string>> matches;
        for (const std::string& q : queries) {
            coproc::CoRequest sreq;
            sreq.tag = "kb";
            sreq.query = "search top:3 " + q.substr(0, 200);
            sreq.deterministic_budget = 2'000'000;
            const coproc::CoResult sr = kb_->execute(sreq, cflag);
            if (sr.error == coproc::ErrorCode::Ok) {
                matches = extract_kb_search_matches(sr.payload);
                if (!matches.empty()) break;
            }
        }
        if (!matches.empty()) {
            std::string sugg;
            for (size_t i = 0; i < matches.size(); ++i) {
                if (i > 0) sugg += " | ";
                sugg += "doc_id=\"" + matches[i].first + "\" (" + matches[i].second + ")";
            }
            while (!body.empty() && (body.back() == '\n' || body.back() == ' ')) body.pop_back();
            body += "\nDID_YOU_MEAN: " + sugg;
        }
        size_t tbytes = 0;
        out.text = utf8_safe_head_tail_cap(body, cap_bytes, &tbytes);
        out.ok = true;
        out.is_error = false;
        out.status = "EMPTY";
        out.code = "NOT_FOUND";
        out.truncated = tbytes > 0;
        out.truncated_bytes = tbytes;
    }
    finish();
    return out;
}

OmniToolCallResult OmniToolRuntime::exec_kb_get(const json& args,
                                                std::atomic<bool>* cancel,
                                                int timeout_ms) const {
    OmniToolCallResult out;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&]() {
        out.latency_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
    };
    if (!kb_ || kb_->doc_count() == 0) {
        out.code = "UNAVAILABLE";
        out.text = "ERROR: offline KB is not loaded";
        finish();
        return out;
    }
    if (!args.is_object()) {
        out.code = "INVALID_QUERY";
        out.text = "ERROR: arguments must be a JSON object";
        finish();
        return out;
    }

    std::vector<std::string> req_ids;
    bool is_batch = false;
    if (args.contains("doc_ids") && !args["doc_ids"].is_null()) {
        if (!args["doc_ids"].is_array() || args["doc_ids"].empty() || args["doc_ids"].size() > 6) {
            out.code = "INVALID_QUERY";
            out.text = "ERROR: parameter 'doc_ids' must be a non-empty array of up to 6 doc IDs";
            finish();
            return out;
        }
        is_batch = true;
        for (const json& item : args["doc_ids"]) {
            if (!item.is_string() || trim_copy(item.get_ref<const std::string&>()).empty()) {
                out.code = "INVALID_QUERY";
                out.text = "ERROR: each entry in 'doc_ids' must be a non-empty string";
                finish();
                return out;
            }
            const std::string s = trim_copy(item.get_ref<const std::string&>());
            if (std::find(req_ids.begin(), req_ids.end(), s) == req_ids.end()) req_ids.push_back(s);
        }
    }
    if (args.contains("doc_id") && !args["doc_id"].is_null()) {
        if (!args["doc_id"].is_string() || trim_copy(args["doc_id"].get_ref<const std::string&>()).empty()) {
            out.code = "INVALID_QUERY";
            out.text = "ERROR: parameter 'doc_id' must be a non-empty string";
            finish();
            return out;
        }
        const std::string s = trim_copy(args["doc_id"].get_ref<const std::string&>());
        if (std::find(req_ids.begin(), req_ids.end(), s) == req_ids.end()) req_ids.push_back(s);
    }
    if (req_ids.empty()) {
        out.code = "INVALID_QUERY";
        out.text = "ERROR: provide 'doc_id' or 'doc_ids'";
        finish();
        return out;
    }
    if (req_ids.size() > 6) {
        out.code = "INVALID_QUERY";
        out.text = "ERROR: at most 6 unique doc IDs may be requested per omni_kb_get call";
        finish();
        return out;
    }

    try {
        if (req_ids.size() == 1 && !is_batch) {
            return exec_kb_get_single(req_ids[0], cancel, timeout_ms, 4096);
        }
        const size_t per_cap = std::max<size_t>(512, 4096 / req_ids.size());
        std::string joined;
        bool any_ok = false;
        bool any_err = false;
        bool any_transient = false;
        std::string first_err_code;
        size_t sub_trunc_bytes = 0;
        for (size_t i = 0; i < req_ids.size(); ++i) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                out.code = "CANCELLED";
                out.transient_error = true;
                out.text = "ERROR: omni_kb_get cancelled";
                finish();
                return out;
            }
            OmniToolCallResult sub = exec_kb_get_single(req_ids[i], cancel, timeout_ms, per_cap);
            if (sub.is_error) {
                any_err = true;
                if (sub.transient_error) any_transient = true;
                if (first_err_code.empty()) first_err_code = sub.code;
            } else if (sub.ok && sub.status != "EMPTY") {
                any_ok = true;
            }
            sub_trunc_bytes += sub.truncated_bytes;
            if (i > 0) joined += "\n\n";
            joined += "=== doc_id=\"" + req_ids[i] + "\" ===\n" + sub.text;
        }
        size_t tbytes = 0;
        out.text = utf8_safe_head_tail_cap(joined, 4096, &tbytes);
        out.ok = !any_err;
        out.is_error = any_err;
        out.transient_error = any_transient;
        out.status = any_err ? "ERR" : (any_ok ? "OK" : "EMPTY");
        out.code = any_err ? first_err_code : (any_ok ? "EXACT" : "NOT_FOUND");
        out.truncated = (tbytes > 0) || (sub_trunc_bytes > 0);
        out.truncated_bytes = tbytes + sub_trunc_bytes;
    } catch (const std::bad_alloc&) {
        out.code = "OOM";
        out.transient_error = true;
        out.text = "ERROR: omni_kb_get out of memory";
    } catch (const std::exception& e) {
        out.code = "INTERNAL";
        out.text = std::string("ERROR: omni_kb_get exception: ") + e.what();
    } catch (...) {
        out.code = "INTERNAL";
        out.text = "ERROR: omni_kb_get unknown exception";
    }
    finish();
    return out;
}

OmniToolCallResult OmniToolRuntime::exec_math_or_sym(std::string_view tool_name,
                                                     const json& args,
                                                     std::atomic<bool>* cancel,
                                                     int timeout_ms) const {
    OmniToolCallResult out;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&]() {
        out.latency_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
    };
    if (!args.is_object() || !args.contains("expr") || !args["expr"].is_string()) {
        out.code = "INVALID_QUERY";
        out.text = "ERROR: parameter 'expr' must be a non-empty string";
        finish();
        return out;
    }
    const std::string expr = trim_copy(args["expr"].get_ref<const std::string&>());
    if (expr.empty() || expr.size() > 4096) {
        out.code = "INVALID_QUERY";
        out.text = expr.empty()
                       ? "ERROR: parameter 'expr' must be a non-empty string"
                       : "ERROR: parameter 'expr' exceeds 4096 bytes";
        finish();
        return out;
    }

    /* Strictly thread_local MathCoprocessor with empty session_id (runs on a stack TurnEnv with
     * zero MathEnvStore map churn and zero cross-request state leakage). */
    thread_local coproc::MathCoprocessor tls_math = [] {
        coproc::MathConfig mc;
        mc.tag = "math";
        mc.allow_cas_alias = true;
        mc.deterministic_budget = 2'000'000;
        mc.timeout = std::chrono::milliseconds(500);
        return coproc::MathCoprocessor(mc);
    }();

    coproc::CoRequest req;
    req.tag = "math"; /* MathCoprocessor owns both numeric math and symbolic CAS */
    req.query = expr;
    req.deterministic_budget = (timeout_ms > 0 && timeout_ms < 500)
                                   ? std::max<uint64_t>(200'000, (uint64_t)timeout_ms * 4'000)
                                   : 2'000'000;

    coproc::CancelFlag local_cancel{false};
    coproc::CancelFlag& cflag = cancel ? *cancel : local_cancel;

    try {
        const coproc::CoResult cr = tls_math.execute(req, cflag);
        if (cr.error == coproc::ErrorCode::Cancelled) {
            out.code = "CANCELLED";
            out.transient_error = true;
            out.text = std::string("ERROR: ") + std::string(tool_name) + " cancelled";
            finish();
            return out;
        }
        if (cr.error == coproc::ErrorCode::Timeout) {
            out.code = "TIMEOUT";
            out.transient_error = true;
            out.text = std::string("ERROR: ") + std::string(tool_name) + " timed out";
            finish();
            return out;
        }
        if (cr.error != coproc::ErrorCode::Ok) {
            out.code = std::string(coproc::to_string(cr.error));
            out.text = cr.payload.empty() ? ("ERROR: " + out.code) : cr.payload;
            finish();
            return out;
        }
        size_t tbytes = 0;
        out.text = utf8_safe_head_tail_cap(cr.payload, 4096, &tbytes);
        out.ok = true;
        out.is_error = false;
        out.status = "OK";
        out.code = "OK";
        out.truncated = tbytes > 0;
        out.truncated_bytes = tbytes;
    } catch (const std::bad_alloc&) {
        out.code = "OOM";
        out.transient_error = true;
        out.text = std::string("ERROR: ") + std::string(tool_name) + " out of memory";
    } catch (const std::exception& e) {
        out.code = "INTERNAL";
        out.text = std::string("ERROR: ") + std::string(tool_name) + " exception: " + e.what();
    } catch (...) {
        out.code = "INTERNAL";
        out.text = std::string("ERROR: ") + std::string(tool_name) + " unknown exception";
    }
    finish();
    return out;
}

OmniToolCallResult OmniToolRuntime::execute(std::string_view tool_name,
                                            std::string_view arguments_json,
                                            std::atomic<bool>* cancel,
                                            int wake_eventfd,
                                            int timeout_ms,
                                            const std::unordered_set<std::string>* active_filter) const {
    OmniToolCallResult res;
    if (effective_mode_ == OmniToolsMode::Off) {
        res.code = "DISABLED";
        res.text = "ERROR: omni tools are disabled";
        return res;
    }
    {
        const std::vector<std::string> enabled = active_tool_names();
        const std::string tname(tool_name);
        if (std::find(enabled.begin(), enabled.end(), tname) == enabled.end() ||
            (active_filter && active_filter->count(tname) == 0)) {
            res.code = "DISABLED";
            res.text = "ERROR: tool '" + tname + "' is not active for this request";
            return res;
        }
    }

    json args = json::parse(std::string(arguments_json), nullptr, false);
    if (args.is_discarded() || !args.is_object()) {
        res.code = "INVALID_ARGS";
        res.text = "ERROR: invalid JSON arguments for " + std::string(tool_name);
        return res;
    }

    if (tool_name == "omni_kb_search") {
        res = exec_kb_search(args, cancel, timeout_ms);
    } else if (tool_name == "omni_kb_get") {
        res = exec_kb_get(args, cancel, timeout_ms);
    } else if (tool_name == "omni_math" || tool_name == "omni_sym") {
        res = exec_math_or_sym(tool_name, args, cancel, timeout_ms);
    } else if (tool_name == "omni_lua") {
        if (!lua_pool_ || !lua_pool_->available()) {
            res.code = "UNAVAILABLE";
            res.transient_error = true;
            res.text = "ERROR: omni_lua is unavailable";
            return res;
        }
        if (!args.contains("code") || !args["code"].is_string() ||
            trim_copy(args["code"].get_ref<const std::string&>()).empty()) {
            res.code = "INVALID_QUERY";
            res.text = "ERROR: parameter 'code' must be a non-empty string";
            return res;
        }
        const OmniLuaResult lr = lua_pool_->execute(args["code"].get_ref<const std::string&>(),
                                                    cancel, wake_eventfd, timeout_ms);
        res.ok = lr.ok;
        res.is_error = lr.is_error;
        res.transient_error = lr.transient_error;
        res.truncated = lr.truncated;
        res.truncated_bytes = lr.truncated_bytes;
        res.status = lr.status;
        res.code = lr.code;
        res.text = lr.text;
        res.latency_ms = lr.latency_ms;
    } else {
        res.code = "UNKNOWN_TOOL";
        res.text = "ERROR: unknown omni tool '" + std::string(tool_name) + "'";
        return res;
    }
    res.text = scrub_media_marker(std::move(res.text));
    return res;
}

/* ================================================================== routing & contract */

std::string_view omni_core5_system_contract() {
    return kCore5SystemContract;
}

json omni_core5_tool_definitions(bool kb_enabled, bool lua_enabled) {
    json arr = json::array();
    if (kb_enabled) {
        arr.push_back(json{
            { "type", "function" },
            { "function", {
                { "name", "omni_kb_search" },
                { "description", std::string(kDescKbSearch) },
                { "parameters", {
                    { "type", "object" },
                    { "properties", {
                        { "query", { { "type", "string" }, { "description", "Search query" } } },
                        { "pack",  { { "type", "string" }, { "description", "Optional bundle or skillpack ID filter" } } },
                        { "limit", { { "type", "integer" }, { "description", "Max results (1-8, default 3)" }, { "minimum", 1 }, { "maximum", 8 } } }
                    } },
                    { "required", json::array({ "query" }) },
                    { "additionalProperties", false }
                } }
            } }
        });
        arr.push_back(json{
            { "type", "function" },
            { "function", {
                { "name", "omni_kb_get" },
                { "description", std::string(kDescKbGet) },
                { "parameters", {
                    { "type", "object" },
                    { "properties", {
                        { "doc_id",  { { "type", "string" }, { "description", "Doc ID (or id#section)" } } },
                        { "doc_ids", { { "type", "array" }, { "items", { { "type", "string" } } }, { "maxItems", 6 }, { "description", "Batch of up to 6 doc IDs" } } }
                    } },
                    { "additionalProperties", false }
                } }
            } }
        });
    }
    arr.push_back(json{
        { "type", "function" },
        { "function", {
            { "name", "omni_math" },
            { "description", std::string(kDescMath) },
            { "parameters", {
                { "type", "object" },
                { "properties", {
                    { "expr", { { "type", "string" }, { "description", "Math expression (e.g. 2^50+1, fact(20), 5 kg to g)" } } }
                } },
                { "required", json::array({ "expr" }) },
                { "additionalProperties", false }
            } }
        } }
    });
    arr.push_back(json{
        { "type", "function" },
        { "function", {
            { "name", "omni_sym" },
            { "description", std::string(kDescSym) },
            { "parameters", {
                { "type", "object" },
                { "properties", {
                    { "expr", { { "type", "string" }, { "description", "CAS expression (e.g. diff(x^3+2*x, x), solve(x^2-5*x+6=0, x))" } } }
                } },
                { "required", json::array({ "expr" }) },
                { "additionalProperties", false }
            } }
        } }
    });
    if (lua_enabled) {
        arr.push_back(json{
            { "type", "function" },
            { "function", {
                { "name", "omni_lua" },
                { "description", std::string(kDescLua) },
                { "parameters", {
                    { "type", "object" },
                    { "properties", {
                        { "code", { { "type", "string" }, { "description", "Lua 5.4 expression or script" } } }
                    } },
                    { "required", json::array({ "code" }) },
                    { "additionalProperties", false }
                } }
            } }
        });
    }
    return arr;
}

static int mode_rank(OmniToolsMode m) {
    switch (m) {
        case OmniToolsMode::Off:        return 0;
        case OmniToolsMode::Omni4NoLua: return 1;
        case OmniToolsMode::Omni5:      return 2;
        case OmniToolsMode::Auto:       return 0;
    }
    return 0;
}

int resolve_omni_header_mode(OmniToolsMode server_mode, std::string_view header_val,
                             OmniToolsMode* out_mode, ApiError* err) {
    *out_mode = server_mode;
    const std::string trimmed = trim_copy(header_val);
    if (trimmed.empty()) return RAD_OK;

    OmniToolsMode req_mode = OmniToolsMode::Off;
    if (!parse_omni_tools_mode(trimmed, &req_mode) || req_mode == OmniToolsMode::Auto) {
        *err = err_bad("X-Omni-Tools",
                       "invalid X-Omni-Tools header value '" + trimmed +
                       "'; expected off, omni_4_nolua, or omni_5");
        return RAD_E_INVAL;
    }
    if (mode_rank(req_mode) > mode_rank(server_mode)) {
        *err = err_bad("X-Omni-Tools",
                       std::string("X-Omni-Tools cannot escalate from server mode '") +
                       omni_tools_mode_name(server_mode) + "' to '" +
                       omni_tools_mode_name(req_mode) + "' (narrowing only)");
        return RAD_E_INVAL;
    }
    *out_mode = req_mode;
    return RAD_OK;
}

OmniRouting resolve_omni_tool_routing(const json& client_tools,
                                      OmniToolsMode effective_mode,
                                      bool kb_available,
                                      bool lua_available,
                                      const std::vector<std::string>& disable_tools) {
    OmniRouting rt;
    if (client_tools.is_array()) {
        rt.client_tools = client_tools;
        for (const json& t : client_tools) {
            const std::string cname = extract_tool_name(t);
            if (!cname.empty()) {
                rt.client_tool_names.insert(cname);
                rt.client_tool_names_lower.insert(ascii_lower(cname));
            }
            rt.merged_tools.push_back(t);
        }
    }

    if (effective_mode == OmniToolsMode::Off) return rt;

    std::unordered_set<std::string> suppressed = expand_disable_tools(disable_tools);
    if (!rt.client_tools.empty()) {
        const auto yielded = infer_yielded_omni_tools(rt.client_tools);
        suppressed.insert(yielded.begin(), yielded.end());
    }

    const bool allow_lua = (effective_mode == OmniToolsMode::Omni5) && lua_available;
    const json omni_defs = omni_core5_tool_definitions(kb_available, allow_lua);
    for (const json& ot : omni_defs) {
        const std::string oname = extract_tool_name(ot);
        if (oname.empty()) continue;
        const std::string lo = ascii_lower(oname);
        if (rt.client_tool_names_lower.count(lo) > 0 || suppressed.count(lo) > 0) {
            rt.overridden_omni_names.insert(oname);
            continue;
        }
        rt.merged_tools.push_back(ot);
        rt.active_omni_order.push_back(oname);
        rt.active_omni_names.insert(oname);
    }
    return rt;
}

void inject_omni_system_contract(json& messages, const OmniRouting& routing) {
    if (!messages.is_array() || routing.active_omni_names.empty() || routing.has_client_tools()) {
        return;
    }
    const std::string contract(kCore5SystemContract);
    if (!messages.empty() && messages[0].is_object()) {
        const std::string role = str_or(messages[0], "role");
        if (role == "system" || role == "developer") {
            auto cit = messages[0].find("content");
            if (cit == messages[0].end() || cit->is_null()) {
                messages[0]["content"] = contract;
                return;
            }
            if (cit->is_string()) {
                const std::string& cur = cit->get_ref<const std::string&>();
                if (cur.find(contract) != std::string::npos) return;
                std::string merged = cur;
                while (!merged.empty() && std::isspace((unsigned char)merged.back())) merged.pop_back();
                if (!merged.empty()) merged += "\n\n";
                merged += contract;
                *cit = std::move(merged);
                return;
            }
            if (cit->is_array()) {
                for (const json& part : *cit) {
                    if (part.is_object() && str_or(part, "type") == "text" &&
                        str_or(part, "text").find(contract) != std::string::npos) {
                        return;
                    }
                }
                cit->push_back(json{ { "type", "text" }, { "text", "\n\n" + contract } });
                return;
            }
        }
    }
    json sys_msg = json{ { "role", "system" }, { "content", contract } };
    messages.insert(messages.begin(), std::move(sys_msg));
}

int evaluate_omni_bypass(const json& chat_body,
                         bool has_non_function_tools,
                         bool ttc_multi_sample_active,
                         const OmniRouting& routing,
                         const IChatTemplate* chat,
                         OmniBypassDecision* out,
                         ApiError* err) {
    *out = OmniBypassDecision{};

    /* 1. ALWAYS validate tool_choice / function_call BEFORE any early bypass return so an
     * unknown/disabled forced tool name or malformed tool_choice never slips past HTTP 400! */
    std::string tc_str;
    std::string forced_name;
    auto inspect_choice = [&](const json& tc, const char* field) -> int {
        if (tc.is_string()) {
            tc_str = tc.get<std::string>();
            if (tc_str != "auto" && tc_str != "none" && tc_str != "required" && tc_str != "any") {
                *err = err_bad(field, "invalid " + std::string(field) + " value '" + tc_str + "'");
                return RAD_E_INVAL;
            }
            return RAD_OK;
        }
        if (tc.is_object()) {
            const std::string ty = str_or(tc, "type");
            if (ty == "none") {
                tc_str = "none";
                return RAD_OK;
            }
            if (ty == "auto" || ty == "any" || ty == "required") {
                tc_str = ty;
                return RAD_OK;
            }
            if (tc.contains("function") && tc["function"].is_object() &&
                tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                forced_name = tc["function"]["name"].get<std::string>();
                return RAD_OK;
            }
            if (tc.contains("name") && tc["name"].is_string()) {
                forced_name = tc["name"].get<std::string>();
                return RAD_OK;
            }
            *err = err_bad(field, std::string(field) + " object must specify a valid type or function name");
            return RAD_E_INVAL;
        }
        *err = err_bad(field, std::string(field) + " must be a string or object");
        return RAD_E_INVAL;
    };
    if (chat_body.contains("tool_choice") && !chat_body["tool_choice"].is_null()) {
        RAD_TRY(inspect_choice(chat_body["tool_choice"], "tool_choice"));
    } else if (chat_body.contains("function_call") && !chat_body["function_call"].is_null()) {
        RAD_TRY(inspect_choice(chat_body["function_call"], "function_call"));
    }

    if (!forced_name.empty()) {
        const std::string lo = ascii_lower(forced_name);
        if (routing.client_tool_names_lower.count(lo) == 0 &&
            routing.active_omni_names.count(forced_name) == 0) {
            /* Forced tool is neither a declared client tool nor an active omni_* tool -> HTTP 400! */
            *err = err_bad("tool_choice",
                           "forced tool '" + forced_name +
                           "' is not declared in tools or is disabled");
            return RAD_E_INVAL;
        }
    }

    /* 2. Now evaluate bypass gates cleanly. */
    if (!chat || !chat->supports_tools() || !chat->tool_refusal().empty()) {
        out->bypass = true;
        out->reason = "template_no_tools";
        return RAD_OK;
    }
    if (has_non_function_tools) {
        out->bypass = true;
        out->reason = "non_function_tools";
        return RAD_OK;
    }
    if (ttc_multi_sample_active) {
        out->bypass = true;
        out->reason = "ttc_active";
        return RAD_OK;
    }
    if (chat_body.contains("n") && chat_body["n"].is_number_integer() &&
        chat_body["n"].get<int64_t>() > 1) {
        out->bypass = true;
        out->reason = "n_gt_1";
        return RAD_OK;
    }
    /* Bypass explicit `continue_final_message` (boolean true OR string "content"/"reasoning_content")
     * AND implicit trailing-assistant prefill (matching oai.cpp / Anthropic prefill semantics). */
    const bool has_cfm = chat_body.contains("continue_final_message") &&
                         !chat_body["continue_final_message"].is_null();
    const bool cfm_explicit_false = has_cfm && chat_body["continue_final_message"].is_boolean() &&
                                    !chat_body["continue_final_message"].get<bool>();
    if (has_cfm && !cfm_explicit_false) {
        out->bypass = true;
        out->reason = "continue_final_message";
        return RAD_OK;
    }
    const bool has_agp = chat_body.contains("add_generation_prompt") &&
                         chat_body["add_generation_prompt"].is_boolean();
    if (has_agp && !chat_body["add_generation_prompt"].get<bool>()) {
        out->bypass = true;
        out->reason = "add_generation_prompt_false";
        return RAD_OK;
    }
    if (!has_agp && !cfm_explicit_false && chat_body.contains("messages") &&
        chat_body["messages"].is_array() && !chat_body["messages"].empty() &&
        chat_body["messages"].back().is_object() &&
        str_or(chat_body["messages"].back(), "role") == "assistant") {
        out->bypass = true;
        out->reason = "implicit_assistant_prefill";
        return RAD_OK;
    }
    if (chat_body.contains("parallel_tool_calls") &&
        chat_body["parallel_tool_calls"].is_boolean() &&
        !chat_body["parallel_tool_calls"].get<bool>() &&
        routing.has_client_tools()) {
        out->bypass = true;
        out->reason = "parallel_tool_calls_false_with_client_tools";
        return RAD_OK;
    }
    /* Explicit structured output / grammar constraints bypass the omni tool loop.
     * Neutral empty values (false, "", [], {}) are NOT active constraints. */
    if (chat_body.contains("response_format") && chat_body["response_format"].is_object()) {
        const std::string rft = str_or(chat_body["response_format"], "type");
        if (!rft.empty() && rft != "text") {
            out->bypass = true;
            out->reason = "response_format";
            return RAD_OK;
        }
    }
    for (const char* k : { "grammar", "guided_json", "guided_regex", "guided_choice",
                           "guided_grammar", "structural_tag", "structured_outputs" }) {
        auto it = chat_body.find(k);
        if (it != chat_body.end() && !it->is_null()) {
            const bool neutral =
                (it->is_boolean() && !it->get<bool>()) ||
                (it->is_string() && it->get_ref<const std::string&>().empty()) ||
                (it->is_array() && it->empty()) ||
                (it->is_object() && it->empty());
            if (!neutral) {
                out->bypass = true;
                out->reason = k;
                return RAD_OK;
            }
        }
    }

    if (tc_str == "none") {
        out->bypass = true;
        out->reason = "tool_choice_none";
        return RAD_OK;
    }
    if (!forced_name.empty()) {
        const std::string lo = ascii_lower(forced_name);
        if (routing.client_tool_names_lower.count(lo) > 0) {
            out->bypass = true;
            out->reason = "forced_client_tool";
            return RAD_OK;
        }
        out->bypass = false;
        out->forced_omni_tool = forced_name;
        return RAD_OK;
    }

    if (routing.active_omni_names.empty()) {
        out->bypass = true;
        out->reason = "no_active_omni_tools";
        return RAD_OK;
    }

    out->bypass = false;
    return RAD_OK;
}

/* ================================================================== protocol hygiene */

std::string strip_unclosed_tool_protocol_tail(std::string_view text,
                                              bool* out_changed,
                                              std::string* out_stripped_tail) {
    if (out_changed) *out_changed = false;
    if (out_stripped_tail) out_stripped_tail->clear();
    if (text.empty()) return std::string();

    const ProtocolScanResult scan = scan_tool_protocol_blocks(text);
    if (scan.unclosed_start == std::string_view::npos) {
        return std::string(text);
    }
    if (out_changed) *out_changed = true;
    if (out_stripped_tail) *out_stripped_tail = std::string(text.substr(scan.unclosed_start));
    std::string kept(text.substr(0, scan.unclosed_start));
    while (!kept.empty() && std::isspace((unsigned char)kept.back())) kept.pop_back();
    return kept;
}

std::string strip_disarmed_tool_protocol_blocks(std::string_view text, bool* out_changed) {
    if (out_changed) *out_changed = false;
    if (text.empty()) return std::string();

    const ProtocolScanResult scan = scan_tool_protocol_blocks(text);
    if (scan.closed_blocks.empty() && scan.unclosed_start == std::string_view::npos) {
        return std::string(text);
    }
    if (out_changed) *out_changed = true;
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    for (const auto& [a, b] : scan.closed_blocks) {
        if (a > pos) out.append(text.data() + pos, a - pos);
        pos = b;
    }
    const size_t end = (scan.unclosed_start != std::string_view::npos) ? scan.unclosed_start : text.size();
    if (end > pos) out.append(text.data() + pos, end - pos);
    return trim_copy(out);
}

bool stripped_tail_is_omni_tool(std::string_view tail) {
    static constexpr std::string_view kOmniNames[] = {
        "omni_kb_search", "omni_kb_get", "omni_math", "omni_sym", "omni_lua"
    };
    for (std::string_view nm : kOmniNames) {
        if (tail.find(nm) != std::string_view::npos) return true;
    }
    return false;
}

std::string strip_inline_think(std::string_view text) {
    if (text.empty()) return std::string();
    static constexpr std::pair<std::string_view, std::string_view> kPairs[] = {
        { "<think>",          "</think>" },
        { "[THINK]",          "[/THINK]" },
        { "<|thought|>",      "</|thought|>" },
        { "<|channel>thought", "<channel|>" },
    };
    std::string cur(text);
    for (const auto& [op, cl] : kPairs) {
        if (cur.find(op) == std::string::npos) continue;
        std::string next;
        next.reserve(cur.size());
        size_t pos = 0;
        const size_t n = cur.size();
        while (pos < n) {
            const size_t oi = cur.find(op, pos);
            if (oi == std::string::npos) {
                next.append(cur.data() + pos, n - pos);
                break;
            }
            next.append(cur.data() + pos, oi - pos);
            const size_t ci = cur.find(cl, oi + op.size());
            if (ci == std::string::npos) break; /* unclosed think runs to EOF */
            size_t np = ci + cl.size();
            /* Only consume trailing newlines/spaces when the think block began at start-of-string
             * or after whitespace, preserving spaces in `A<think>x</think> B`. */
            if (next.empty() || std::isspace((unsigned char)next.back())) {
                while (np < n && std::isspace((unsigned char)cur[np])) ++np;
            }
            pos = np;
        }
        cur = std::move(next);
    }
    return cur;
}

bool has_empty_visible_with_reasoning(std::string_view content, std::string_view reasoning) {
    const std::string vis = trim_copy(content);
    if (vis.empty()) return !trim_copy(reasoning).empty();
    return trim_copy(strip_inline_think(vis)).empty();
}

std::vector<size_t> eligible_prior_think_indices(const json& messages,
                                                 bool include_non_tool_assistants,
                                                 size_t internal_start_idx) {
    std::vector<size_t> out;
    if (!messages.is_array() || messages.size() < 2) return out;
    const size_t last = messages.size() - 1;
    for (size_t i = 0; i < last; ++i) {
        const json& m = messages[i];
        if (!m.is_object() || str_or(m, "role") != "assistant") continue;
        const bool is_tool = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
        const bool is_internal = i >= internal_start_idx;
        if (is_tool || is_internal || include_non_tool_assistants) {
            out.push_back(i);
        }
    }
    return out;
}

json strip_prior_think_messages(const json& messages,
                                const std::set<size_t>& strip_indices,
                                size_t* out_chars_stripped) {
    if (out_chars_stripped) *out_chars_stripped = 0;
    if (!messages.is_array()) return messages;

    json out = json::array();
    size_t stripped = 0;
    for (size_t i = 0; i < messages.size(); ++i) {
        json m = messages[i];
        if (strip_indices.count(i) > 0 && m.is_object()) {
            for (const char* rk : { "reasoning_content", "reasoning", "thinking", "reasoning_details" }) {
                auto it = m.find(rk);
                if (it != m.end()) {
                    if (it->is_string()) stripped += it->get_ref<const std::string&>().size();
                    else if (!it->is_null()) stripped += it->dump().size();
                    m.erase(it);
                }
            }
            auto cit = m.find("content");
            if (cit != m.end() && cit->is_string()) {
                const std::string& orig = cit->get_ref<const std::string&>();
                const std::string raw_cleaned = strip_inline_think(orig);
                if (raw_cleaned.size() < orig.size()) {
                    const std::string cleaned = trim_copy(raw_cleaned);
                    stripped += orig.size() - cleaned.size();
                    *cit = cleaned;
                }
            } else if (cit != m.end() && cit->is_array()) {
                /* Safely handle array content parts (e.g. [{"type":"thinking",...},{"type":"text",...}]). */
                json kept = json::array();
                for (const json& part : *cit) {
                    if (!part.is_object()) {
                        kept.push_back(part);
                        continue;
                    }
                    const std::string pt = str_or(part, "type");
                    if (pt == "thinking" || pt == "reasoning" || pt == "reasoning_text" ||
                        pt == "redacted_thinking") {
                        stripped += part.dump().size();
                        continue;
                    }
                    json pcopy = part;
                    if (pt == "text" && pcopy.contains("text") && pcopy["text"].is_string()) {
                        const std::string& orig = pcopy["text"].get_ref<const std::string&>();
                        const std::string raw_cleaned = strip_inline_think(orig);
                        if (raw_cleaned.size() < orig.size()) {
                            const std::string cleaned = trim_copy(raw_cleaned);
                            stripped += orig.size() - cleaned.size();
                            pcopy["text"] = cleaned;
                        }
                    }
                    kept.push_back(std::move(pcopy));
                }
                *cit = std::move(kept);
            }
        }
        out.push_back(std::move(m));
    }
    if (out_chars_stripped) *out_chars_stripped = stripped;
    return out;
}

std::string scrub_media_marker(std::string s) {
    const std::string marker = RAD_MEDIA_MARKER;
    if (marker.empty() || s.find(marker) == std::string::npos) return s;
    return replace_all(std::move(s), marker, "[media_marker]");
}

size_t count_media_markers_in_messages(const json& messages) {
    if (!messages.is_array()) return 0;
    size_t count = 0;
    for (const json& msg : messages) {
        if (!msg.is_object()) continue;
        auto cit = msg.find("content");
        if (cit == msg.end() || !cit->is_array()) continue;
        for (const json& part : *cit) {
            if (part.is_object() && part.size() == 2 &&
                str_or(part, "type") == "media_marker" &&
                str_or(part, "text") == RAD_MEDIA_MARKER) {
                ++count;
            }
        }
    }
    return count;
}

std::vector<int32_t> resolve_terminal_tool_suppress_tokens(const ITokenizer* tok) {
    std::vector<int32_t> out;
    if (!tok) return out;
    /* Dedicated tool-opener markers ONLY — NEVER EOG or shared markers like <|call|>, <|eom|>,
     * <|channel|>, <|message|>, or </think>! Covers both special and `"special": false` added tokens. */
    static constexpr const char* kCandidates[] = {
        "<tool_call>",
        "\n<tool_call>",
        "<|tool_call>",
        "[TOOL_CALLS]",
        "<atem:function_calls>",
    };
    static constexpr const char* kForbidden[] = {
        "<|call|>", "<|eom|>", "<|channel|>", "<|message|>", "</think>",
    };
    std::unordered_set<int32_t> forbidden_ids;
    for (const char* f : kForbidden) {
        const auto ids = tok->encode(f, false, /*parse_special=*/true);
        if (ids.size() == 1) forbidden_ids.insert(ids[0]);
    }
    const ITokenizer::VocabInfo vi = tok->vocab_info();
    for (const char* m : kCandidates) {
        const auto ids = tok->encode(m, false, /*parse_special=*/true);
        if (ids.size() != 1) continue;
        const int32_t id = ids[0];
        if (id < 0 || id == tok->eos() || id == tok->bos() ||
            id == vi.eos || id == vi.eot || id == vi.bos || id == vi.pad ||
            forbidden_ids.count(id) > 0) continue;
        if (tok->token_bytes(id) != m) continue;
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    }
    return out;
}

int64_t compute_omni_reserve_floor(int64_t total_max_tokens) {
    if (total_max_tokens <= 0) return 0;
    /* Continuous, monotonically non-decreasing reserve floor strictly bounded <= total_max_tokens / 2
     * (never exceeds caller budget even for tiny M like M=100, and avoids any cliff at M=4096). */
    const int64_t r22 = (total_max_tokens / 100) * 22 + ((total_max_tokens % 100) * 22) / 100;
    const int64_t cap = std::min<int64_t>(4096, total_max_tokens / 2);
    const int64_t floor_v = std::min<int64_t>(256, cap);
    return std::clamp<int64_t>(r22, floor_v, cap);
}

std::optional<int64_t> clamp_omni_thinking_budget(int64_t orig_budget, int64_t cur_max_tokens) {
    if (orig_budget < 0) return std::nullopt;
    if (cur_max_tokens <= 512) return std::nullopt;
    /* Division-first arithmetic prevents signed 64-bit overflow for very large cur_max_tokens. */
    const int64_t three_quarters = (cur_max_tokens / 4) * 3 + ((cur_max_tokens % 4) * 3) / 4;
    const int64_t cap = std::max<int64_t>(256, three_quarters);
    return std::min(orig_budget, cap);
}

std::string canonical_tool_memo_key(std::string_view tool_name, std::string_view raw_args) {
    json parsed = json::parse(std::string(raw_args), nullptr, false);
    std::string canon = parsed.is_discarded() ? trim_copy(raw_args) : canonical_json_str(parsed);
    std::string key;
    key.reserve(tool_name.size() + 1 + canon.size());
    key.append(tool_name);
    key.push_back('\0');
    key.append(canon);
    return key;
}

/* ================================================================== OmniStreamControl */

OmniStreamControl::OmniStreamControl() {
#if defined(__linux__)
    wake_eventfd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
#endif
}

OmniStreamControl::~OmniStreamControl() {
#if defined(__linux__)
    if (wake_eventfd >= 0) {
        ::close(wake_eventfd);
        wake_eventfd = -1;
    }
#endif
}

void OmniStreamControl::register_active_ids(IScheduler* s, const std::vector<uint64_t>& ids) {
    std::vector<uint64_t> cancel_ids;
    {
        std::lock_guard<std::mutex> lk(sched_mu);
        sched = s;
        active_seq_ids = ids;
        if (peer_closed.load(std::memory_order_acquire) && sched) {
            cancel_ids = active_seq_ids;
        }
    }
    if (s && !cancel_ids.empty()) {
        for (uint64_t id : cancel_ids) s->cancel(id);
    }
}

void OmniStreamControl::clear_active_ids() {
    std::lock_guard<std::mutex> lk(sched_mu);
    active_seq_ids.clear();
    sched = nullptr;
}

void OmniStreamControl::signal_cancel() noexcept {
    peer_closed.store(true, std::memory_order_release);
    coproc_cancel.store(true, std::memory_order_release);
#if defined(__linux__)
    if (wake_eventfd >= 0) {
        const uint64_t one = 1;
        const ssize_t r = ::write(wake_eventfd, &one, sizeof(one));
        (void)r;
    }
#endif
    try {
        IScheduler* s = nullptr;
        std::vector<uint64_t> ids;
        {
            std::lock_guard<std::mutex> lk(sched_mu);
            s = sched;
            ids = active_seq_ids;
        }
        /* Always call sched->cancel() OUTSIDE sched_mu to prevent lock-order deadlocks. */
        if (s) {
            for (uint64_t id : ids) s->cancel(id);
        }
    } catch (...) {
    }
}

/* ================================================================== sanitization & recovery */

void sanitize_final_choice(OmniLoopState& st, ChoiceOut* choice, bool yielding_caller_tools) {
    if (!choice) return;
    /* 1. Filter tool_calls strictly to declared caller tools (or clear completely) and scrub
     * any accidental RAD_MEDIA_MARKER from kept tool arguments. */
    if (yielding_caller_tools && st.routing.has_client_tools()) {
        std::vector<ToolCall> kept;
        kept.reserve(choice->msg.tool_calls.size());
        for (ToolCall& tc : choice->msg.tool_calls) {
            if (st.routing.client_tool_names_lower.count(ascii_lower(tc.name)) > 0) {
                tc.arguments = scrub_media_marker(std::move(tc.arguments));
                kept.push_back(std::move(tc));
            }
        }
        choice->msg.tool_calls = std::move(kept);
    } else {
        choice->msg.tool_calls.clear();
    }

    /* 2. Scrub RAD_MEDIA_MARKER from visible content & reasoning, and scrub dangling/disarmed
     * tool protocol blocks across ALL finish reasons (incl. Stop). */
    {
        const std::string scrubbed = scrub_media_marker(choice->msg.content);
        if (scrubbed != choice->msg.content) {
            choice->msg.content = scrubbed;
            st.content_mutated = true;
        }
        choice->msg.reasoning = scrub_media_marker(std::move(choice->msg.reasoning));
    }
    if (!yielding_caller_tools) {
        bool disarmed_changed = false;
        std::string cleaned = strip_disarmed_tool_protocol_blocks(choice->msg.content, &disarmed_changed);
        if (disarmed_changed) {
            choice->msg.content = std::move(cleaned);
            st.protocol_tail_stripped = true;
            st.content_mutated = true;
        }
    } else {
        bool changed = false;
        std::string cleaned = strip_unclosed_tool_protocol_tail(choice->msg.content, &changed);
        if (changed) {
            choice->msg.content = std::move(cleaned);
            st.protocol_tail_stripped = true;
            st.content_mutated = true;
        }
    }

    /* 3. Normalize finish reason. */
    if (!choice->msg.tool_calls.empty()) {
        choice->finish = Finish::ToolCalls;
    } else if (choice->finish == Finish::ToolCalls) {
        choice->finish = Finish::Stop;
    }
}

void append_jinja_safe_recovery(json& transcript, const std::string& directive,
                                const std::string& partial_visible) {
    if (!transcript.is_array()) return;
    const std::string clean_partial = scrub_media_marker(trim_copy(partial_visible));
    const std::string clean_dir = scrub_media_marker(directive);

    if (!clean_partial.empty()) {
        /* Safe non-empty assistant turn followed by concise user continuation directive. */
        transcript.push_back(json{ { "role", "assistant" }, { "content", clean_partial } });
        transcript.push_back(json{ { "role", "user" }, { "content", clean_dir } });
        return;
    }

    /* Empty visible assistant turn: avoid bare `{"role":"assistant","content":""}` + user which
     * breaks strict alternation templates (Mistral/NemoChonk, Gemma 4)! */
    if (!transcript.empty() && transcript.back().is_object() &&
        str_or(transcript.back(), "role") == "user") {
        json& u = transcript.back();
        auto cit = u.find("content");
        if (cit != u.end() && cit->is_string()) {
            *cit = cit->get<std::string>() + "\n\n" + clean_dir;
            return;
        }
        if (cit != u.end() && cit->is_array()) {
            cit->push_back(json{ { "type", "text" }, { "text", "\n\n" + clean_dir } });
            return;
        }
    }

    /* Following a `tool` turn (or non-user turn): emit a non-empty placeholder assistant turn
     * so alternation stays strictly valid across all 5 Jinja templates. */
    transcript.push_back(json{ { "role", "assistant" }, { "content", "..." } });
    transcript.push_back(json{ { "role", "user" }, { "content", clean_dir } });
}

/* ================================================================== SSE emitters */

static const char* openai_finish_str(Finish f, bool legacy_fn) {
    switch (f) {
        case Finish::Stop:
        case Finish::StopString: return "stop";
        case Finish::Length:     return "length";
        case Finish::ToolCalls:  return legacy_fn ? "function_call" : "tool_calls";
        case Finish::Cancelled:
        case Finish::Error:
        case Finish::None:       return "stop";
    }
    return "stop";
}

static std::string emit_openai_choice_sse(const OaiRequest& r, const ChoiceOut& c,
                                          const UsageOut& u, const TimingsOut& t,
                                          bool content_mutated) {
    std::string out;
    auto write_chunk = [&](const json& delta, const char* finish_reason,
                           const std::string* lp_str, const TimingsOut* tm,
                           const std::vector<int32_t>* token_ids = nullptr) {
        json ch;
        ch["index"] = c.index;
        ch["delta"] = delta;
        if (lp_str && !lp_str->empty()) {
            ch["logprobs"] = json{ { "content", json::parse("[" + *lp_str + "]") } };
        }
        if (token_ids && !token_ids->empty()) {
            ch["token_ids"] = *token_ids;
        }
        if (finish_reason) ch["finish_reason"] = finish_reason;
        else ch["finish_reason"] = nullptr;

        json o;
        o["id"] = r.id;
        o["object"] = "chat.completion.chunk";
        o["created"] = r.created;
        o["model"] = r.model;
        if (!r.system_fingerprint.empty()) o["system_fingerprint"] = r.system_fingerprint;
        o["choices"] = json::array({ std::move(ch) });
        if (tm && tm->valid) o["timings"] = timings_json(*tm);
        out += sse_event(o.dump(-1, ' ', false, json::error_handler_t::replace));
    };

    /* 1. Opening role chunk */
    write_chunk(json{ { "role", "assistant" }, { "content", "" } }, nullptr, nullptr, nullptr);

    /* 2. Reasoning delta (emit both `reasoning` and `reasoning_content` for stock ChatDeltaStream parity) */
    if (!c.msg.reasoning.empty()) {
        write_chunk(json{ { "reasoning", c.msg.reasoning }, { "reasoning_content", c.msg.reasoning } },
                    nullptr, nullptr, nullptr);
    }

    /* 3. Content delta (preserving logprobs when requested & unmutated) */
    if (!c.msg.content.empty()) {
        std::string lp;
        if (r.want_logprobs && !content_mutated && !c.logprobs.empty()) {
            lp = logprobs_content(c.logprobs.data(), c.logprobs.size());
        }
        write_chunk(json{ { "content", c.msg.content } }, nullptr,
                    lp.empty() ? nullptr : &lp, nullptr);
    }

    /* 4. Tool calls with dense index 0..k-1 */
    if (r.legacy_functions && !c.msg.tool_calls.empty()) {
        const ToolCall& tc = c.msg.tool_calls[0];
        write_chunk(json{ { "function_call", { { "name", tc.name }, { "arguments", tc.arguments } } } },
                    nullptr, nullptr, nullptr);
    } else {
        for (size_t i = 0; i < c.msg.tool_calls.size(); ++i) {
            const ToolCall& tc = c.msg.tool_calls[i];
            json tcj = {
                { "index", (int)i },
                { "id", tc.id.empty() ? random_id("call_") : tc.id },
                { "type", "function" },
                { "function", { { "name", tc.name }, { "arguments", tc.arguments } } }
            };
            write_chunk(json{ { "tool_calls", json::array({ std::move(tcj) }) } },
                        nullptr, nullptr, nullptr);
        }
    }

    /* 5. Final finish_reason chunk (preserving return_tokens token_ids when requested) */
    write_chunk(json::object(), openai_finish_str(c.finish, r.legacy_functions), nullptr, &t,
                (r.return_tokens && !c.tokens.empty()) ? &c.tokens : nullptr);

    /* 6. Usage chunk ONLY when stream_options.include_usage == true */
    if (r.include_usage) {
        out += chat_usage_chunk(r, u, t);
    }
    out += SSE_DONE;
    return out;
}

static json anthropic_usage_json(const UsageOut& u, int64_t output_tokens) {
    /* Exact parity with stock anthropic_usage() in oai_anthropic.cpp: input_tokens is strictly
     * uncached tokens (`u.prompt - u.cached`) so Anthropic SDKs never double-count cache reads. */
    const int64_t uncached = std::max<int64_t>(0, u.prompt - u.cached);
    return json{
        { "input_tokens", uncached },
        { "output_tokens", output_tokens },
        { "cache_creation_input_tokens", 0 },
        { "cache_read_input_tokens", u.cached }
    };
}

static std::string emit_anthropic_choice_sse(const OaiRequest& r, const ChoiceOut& c,
                                             const UsageOut& u) {
    std::string out;
    auto ev = [&](const char* type, const json& data) {
        out += "event: ";
        out += type;
        out += "\ndata: ";
        out += data.dump(-1, ' ', false, json::error_handler_t::replace);
        out += "\n\n";
    };

    /* 1. message_start with final-round uncached input_tokens + cache_read_input_tokens */
    json m;
    m["id"] = r.id;
    m["type"] = "message";
    m["role"] = "assistant";
    m["model"] = r.model;
    m["content"] = json::array();
    m["stop_reason"] = nullptr;
    m["stop_sequence"] = nullptr;
    m["usage"] = anthropic_usage_json(u, 0);
    ev("message_start", json{ { "type", "message_start" }, { "message", m } });

    /* 2. Monotonic content blocks: 0, 1, 2, ... across thinking -> text -> tool_use */
    int blk = 0;
    if (!c.msg.reasoning.empty()) {
        ev("content_block_start", json{
            { "type", "content_block_start" },
            { "index", blk },
            { "content_block", { { "type", "thinking" }, { "thinking", "" }, { "signature", "" } } }
        });
        ev("content_block_delta", json{
            { "type", "content_block_delta" },
            { "index", blk },
            { "delta", { { "type", "thinking_delta" }, { "thinking", c.msg.reasoning } } }
        });
        ev("content_block_delta", json{
            { "type", "content_block_delta" },
            { "index", blk },
            { "delta", { { "type", "signature_delta" }, { "signature", "" } } }
        });
        ev("content_block_stop", json{ { "type", "content_block_stop" }, { "index", blk } });
        ++blk;
    }

    if (!c.msg.content.empty()) {
        ev("content_block_start", json{
            { "type", "content_block_start" },
            { "index", blk },
            { "content_block", { { "type", "text" }, { "text", "" } } }
        });
        ev("content_block_delta", json{
            { "type", "content_block_delta" },
            { "index", blk },
            { "delta", { { "type", "text_delta" }, { "text", c.msg.content } } }
        });
        ev("content_block_stop", json{ { "type", "content_block_stop" }, { "index", blk } });
        ++blk;
    }

    for (const ToolCall& tc : c.msg.tool_calls) {
        const std::string cid = tc.id.empty() ? random_id("call_") : tc.id;
        ev("content_block_start", json{
            { "type", "content_block_start" },
            { "index", blk },
            { "content_block", { { "type", "tool_use" }, { "id", cid }, { "name", tc.name }, { "input", json::object() } } }
        });
        if (!tc.arguments.empty()) {
            ev("content_block_delta", json{
                { "type", "content_block_delta" },
                { "index", blk },
                { "delta", { { "type", "input_json_delta" }, { "partial_json", tc.arguments } } }
            });
        }
        ev("content_block_stop", json{ { "type", "content_block_stop" }, { "index", blk } });
        ++blk;
    }

    /* 3. message_delta + message_stop */
    const char* sr = anthropic_stop_reason(r, c.finish, c.stop_word);
    json md = {
        { "type", "message_delta" },
        { "delta", {
            { "stop_reason", sr },
            { "stop_sequence", std::strcmp(sr, "stop_sequence") == 0 ? json(c.stop_word) : json(nullptr) }
        } },
        { "usage", anthropic_usage_json(u, u.completion) }
    };
    if (r.context_management) {
        md["context_management"] = json{ { "applied_edits", json::array() } };
    }
    ev("message_delta", md);
    ev("message_stop", json{ { "type", "message_stop" } });
    return out;
}

static json build_responses_obj(const OaiRequest& r, const char* status, const json& output,
                                const UsageOut* u, const char* incomplete) {
    json o = r.echo_json.empty() ? json::object() : json::parse(r.echo_json, nullptr, false);
    if (!o.is_object()) o = json::object();
    o["id"] = r.id;
    o["object"] = "response";
    o["created_at"] = r.created;
    o["status"] = status;
    o["model"] = r.model;
    o["output"] = output;
    o["error"] = nullptr;
    o["incomplete_details"] = incomplete ? json{ { "reason", incomplete } } : json(nullptr);
    if (u) {
        o["usage"] = json{
            { "input_tokens", u->prompt },
            { "input_tokens_details", { { "cached_tokens", u->cached } } },
            { "output_tokens", u->completion },
            { "output_tokens_details", { { "reasoning_tokens", std::max<int64_t>(u->reasoning, 0) } } },
            { "total_tokens", u->prompt + u->completion }
        };
    } else {
        o["usage"] = nullptr;
    }
    return o;
}

static std::string emit_responses_choice_sse(const OaiRequest& r, const ChoiceOut& c,
                                             const UsageOut& u, bool opened_early) {
    std::string out;
    int64_t seq = opened_early ? 2 : 0;
    auto ev = [&](const char* type, json data) {
        data["type"] = type;
        data["sequence_number"] = seq++;
        out += "event: ";
        out += type;
        out += "\ndata: ";
        out += data.dump(-1, ' ', false, json::error_handler_t::replace);
        out += "\n\n";
    };

    if (!opened_early) {
        const json empty_resp = build_responses_obj(r, "in_progress", json::array(), nullptr, nullptr);
        ev("response.created", json{ { "response", empty_resp } });
        ev("response.in_progress", json{ { "response", empty_resp } });
    }

    std::vector<json> items;
    if (!c.msg.reasoning.empty()) {
        const int64_t at = (int64_t)items.size();
        const std::string rid = random_id("rs_");
        json r_inprog = { { "id", rid }, { "type", "reasoning" }, { "summary", json::array() },
                          { "content", json::array() }, { "status", "in_progress" } };
        ev("response.output_item.added", json{ { "output_index", at }, { "item", r_inprog } });
        ev("response.content_part.added", json{
            { "item_id", rid }, { "output_index", at }, { "content_index", 0 },
            { "part", { { "type", "reasoning_text" }, { "text", "" } } }
        });
        ev("response.reasoning_text.delta", json{
            { "item_id", rid }, { "output_index", at }, { "content_index", 0 },
            { "delta", c.msg.reasoning }
        });
        ev("response.reasoning_text.done", json{
            { "item_id", rid }, { "output_index", at }, { "content_index", 0 },
            { "text", c.msg.reasoning }
        });
        ev("response.content_part.done", json{
            { "item_id", rid }, { "output_index", at }, { "content_index", 0 },
            { "part", { { "type", "reasoning_text" }, { "text", c.msg.reasoning } } }
        });
        json r_done = {
            { "id", rid }, { "type", "reasoning" }, { "summary", json::array() },
            { "content", json::array({ json{ { "type", "reasoning_text" }, { "text", c.msg.reasoning } } }) },
            { "status", "completed" }
        };
        ev("response.output_item.done", json{ { "output_index", at }, { "item", r_done } });
        items.push_back(std::move(r_done));
    }

    if (!c.msg.content.empty()) {
        const int64_t at = (int64_t)items.size();
        const std::string mid = random_id("msg_");
        json m_inprog = { { "id", mid }, { "type", "message" }, { "role", "assistant" },
                          { "status", "in_progress" }, { "content", json::array() } };
        ev("response.output_item.added", json{ { "output_index", at }, { "item", m_inprog } });
        ev("response.content_part.added", json{
            { "item_id", mid }, { "output_index", at }, { "content_index", 0 },
            { "part", { { "type", "output_text" }, { "text", "" }, { "annotations", json::array() }, { "logprobs", json::array() } } }
        });
        ev("response.output_text.delta", json{
            { "item_id", mid }, { "output_index", at }, { "content_index", 0 },
            { "delta", c.msg.content }, { "logprobs", json::array() }
        });
        ev("response.output_text.done", json{
            { "item_id", mid }, { "output_index", at }, { "content_index", 0 },
            { "text", c.msg.content }, { "logprobs", json::array() }
        });
        json part_done = { { "type", "output_text" }, { "text", c.msg.content },
                           { "annotations", json::array() }, { "logprobs", json::array() } };
        ev("response.content_part.done", json{
            { "item_id", mid }, { "output_index", at }, { "content_index", 0 }, { "part", part_done }
        });
        json m_done = { { "id", mid }, { "type", "message" }, { "role", "assistant" },
                        { "status", "completed" }, { "content", json::array({ std::move(part_done) }) } };
        ev("response.output_item.done", json{ { "output_index", at }, { "item", m_done } });
        items.push_back(std::move(m_done));
    }

    for (const ToolCall& tc : c.msg.tool_calls) {
        const int64_t at = (int64_t)items.size();
        const std::string cid = tc.id.empty() ? random_id("call_") : tc.id;
        const std::string fcid = "fc_" + (cid.rfind("call_", 0) == 0 ? cid.substr(5) : cid);
        auto make_fc = [&](const char* st_str) {
            const bool is_inprog = (std::strcmp(st_str, "in_progress") == 0);
            json it = { { "id", fcid }, { "type", "function_call" }, { "call_id", cid },
                        { "name", tc.name }, { "arguments", is_inprog ? std::string() : tc.arguments },
                        { "status", st_str } };
            auto ns = r.tool_namespace.find(tc.name);
            if (ns != r.tool_namespace.end()) {
                it["namespace"] = ns->second.first;
                it["name"] = ns->second.second;
            }
            return it;
        };
        ev("response.output_item.added", json{ { "output_index", at }, { "item", make_fc("in_progress") } });
        if (!tc.arguments.empty()) {
            ev("response.function_call_arguments.delta", json{
                { "item_id", fcid }, { "output_index", at }, { "delta", tc.arguments }
            });
        }
        ev("response.function_call_arguments.done", json{
            { "item_id", fcid }, { "output_index", at }, { "arguments", tc.arguments }
        });
        json fc_done = make_fc("completed");
        ev("response.output_item.done", json{ { "output_index", at }, { "item", fc_done } });
        items.push_back(std::move(fc_done));
    }

    const bool cut = (c.finish == Finish::Length);
    const char* status = cut ? "incomplete" : "completed";
    const char* reason = cut ? "max_output_tokens" : nullptr;
    ev(cut ? "response.incomplete" : "response.completed",
       json{ { "response", build_responses_obj(r, status, json(items), &u, reason) } });
    return out;
}

std::string emit_parsed_choice_sse(ApiShape shape,
                                   const OaiRequest& r,
                                   const ChoiceOut& c,
                                   const UsageOut& u,
                                   const TimingsOut& t,
                                   bool responses_opened_early,
                                   bool content_mutated) {
    if (shape == ApiShape::Anthropic) {
        return emit_anthropic_choice_sse(r, c, u);
    }
    if (shape == ApiShape::Responses) {
        return emit_responses_choice_sse(r, c, u, responses_opened_early);
    }
    return emit_openai_choice_sse(r, c, u, t, content_mutated);
}

std::string emit_stream_error_sse(ApiShape shape,
                                  const OaiRequest& r,
                                  const ApiError& err,
                                  const UsageOut& u,
                                  const TimingsOut& t,
                                  bool responses_opened_early) {
    if (shape == ApiShape::Anthropic) {
        std::string out;
        json m;
        m["id"] = r.id;
        m["type"] = "message";
        m["role"] = "assistant";
        m["model"] = r.model;
        m["content"] = json::array();
        m["stop_reason"] = nullptr;
        m["stop_sequence"] = nullptr;
        m["usage"] = anthropic_usage_json(u, 0);
        out += "event: message_start\ndata: " +
               json{ { "type", "message_start" }, { "message", m } }.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
        out += "event: error\ndata: " + anthropic_error_body(err) + "\n\n";
        return out;
    }
    if (shape == ApiShape::Responses) {
        std::string out;
        int64_t seq = responses_opened_early ? 2 : 0;
        if (!responses_opened_early) {
            const json empty_resp = build_responses_obj(r, "in_progress", json::array(), nullptr, nullptr);
            out += "event: response.created\ndata: " +
                   json{ { "type", "response.created" }, { "sequence_number", seq++ }, { "response", empty_resp } }
                       .dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
            out += "event: response.in_progress\ndata: " +
                   json{ { "type", "response.in_progress" }, { "sequence_number", seq++ }, { "response", empty_resp } }
                       .dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
        }
        json resp = build_responses_obj(r, "failed", json::array(), &u, nullptr);
        resp["error"] = json{ { "code", "server_error" }, { "message", err.message } };
        out += "event: response.failed\ndata: " +
               json{ { "type", "response.failed" }, { "sequence_number", seq++ }, { "response", std::move(resp) } }
                   .dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
        return out;
    }
    (void)t;
    std::string out = sse_error(err);
    out += SSE_DONE;
    return out;
}

}  /* namespace server */
}  /* namespace rad */

#endif /* RAD_OMNI_ONLY */
