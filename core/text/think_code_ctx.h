/* think_code_ctx.h -- lightweight O(1)-per-byte lexical context for reasoning-close guarding.
 *
 * Shared by core/text/chatparse.cpp (streaming & one-shot ReplyStream), core/server/ttc.cpp
 * (ttc_has_closed_think / ttc_strip_think), and tests/legacy/chatdiff.cpp so all apply the exact
 * same code-span, quoted-literal, and fenced-code-block rules without duplicating state machines.
 *
 * Anti-trap invariants:
 *   - Inline backtick spans (`...`, ``...``) and string quotes ("...", '...') are strictly
 *     same-line and reset on every `\n`/`\r`, so an unclosed backtick or quote on an earlier line
 *     never traps a genuine `</think>`.
 *   - English contractions/possessives (`it's`, `don't`, `José's`, `` `count`'s ``, `(x)'s`),
 *     math primes (`f'(x)`), and inch marks (`5" wide`) never falsely trap a genuine `</think>`.
 *   - Fenced code blocks follow CommonMark (<= 3 leading spaces, >= 3 backticks or tildes, no
 *     backticks in a backtick fence info string, closing fence has only optional spaces/tabs) and
 *     fenced lookahead spans at most one newline (`nl == 1`) so an unclosed fence never traps.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace rad {

/* Bounded lookahead after a `reasoning_close` match inside an active code span, string literal,
 * or fenced code block before treating it as a genuine close. */
static constexpr size_t kThinkCloseLookMax = 48;

struct ThinkCodeCtx {
    bool          at_line_start = true;
    uint8_t       line_indent = 0;
    bool          in_fence = false;
    char          fence_ch = 0;            /* '`' or '~' */
    uint8_t       fence_len = 0;           /* >= 3 while in_fence */
    bool          fence_open_cand = false; /* saw >= 3 '`'/'~' at line start; commits on '\n' */
    char          fence_cand_ch = 0;
    uint8_t       fence_cand_len = 0;
    bool          fence_cand_in_run = false;
    bool          fence_close_cand = false;/* inside fence: saw >= fence_len of fence_ch at line start */
    uint8_t       fence_close_run = 0;
    bool          fence_close_in_run = false;
    uint8_t       inline_ticks = 0;        /* open same-line backtick span count (1..8) */
    uint8_t       tick_run = 0;            /* consecutive '`' currently accumulating */
    char          quote_ch = 0;            /* '"' or '\'' on current line, 0 for none */
    bool          quote_esc = false;
    unsigned char prev1 = '\n', prev2 = '\n', prev3 = '\n';
    size_t        open_match = 0;
    bool          saw_open_on_line = false;

    void reset() { *this = ThinkCodeCtx{}; }

    /* Treat ASCII letters/digits/underscore AND non-ASCII UTF-8 bytes (>= 0x80, e.g. `José's`,
     * `café's`, `α'`) as identifier-like so apostrophes after accented/Unicode words never open
     * single-quoted strings. */
    static bool is_ident(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               (c >= '0' && c <= '9') || c == '_' || c >= 0x80;
    }
    static bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool is_py_prefix1(unsigned char c) {
        return c == 'r' || c == 'R' || c == 'f' || c == 'F' ||
               c == 'b' || c == 'B' || c == 'u' || c == 'U';
    }
    static bool is_py_prefix2(unsigned char a, unsigned char b) {
        const unsigned char la = (a >= 'A' && a <= 'Z') ? (unsigned char)(a + 32) : a;
        const unsigned char lb = (b >= 'A' && b <= 'Z') ? (unsigned char)(b + 32) : b;
        return (la == 'r' && (lb == 'f' || lb == 'b')) ||
               (lb == 'r' && (la == 'f' || la == 'b'));
    }
    static bool is_cpp_dq_prefix1(unsigned char c) {
        return is_py_prefix1(c) || c == 'L';
    }
    static bool is_cpp_dq_prefix2(unsigned char a, unsigned char b) {
        return is_py_prefix2(a, b) || (a == 'u' && b == '8');
    }
    static bool is_fence_inline_punct(unsigned char c) {
        return c == '"' || c == '\'' || c == '`' || c == ')' || c == ']' || c == '}' ||
               c == '|' || c == '\\' || c == ';' || c == ',';
    }

    void flush_ticks() {
        if (tick_run == 0) return;
        const uint8_t r = tick_run;
        tick_run = 0;
        if (inline_ticks == 0) {
            if (r <= 8) inline_ticks = r;
        } else if (r == inline_ticks) {
            inline_ticks = 0;
        }
    }

    bool fence_just_closed() const {
        return in_fence && fence_close_cand && fence_close_run >= fence_len;
    }

    uint8_t effective_inline_ticks() const {
        if (fence_just_closed()) return 0;
        if (tick_run == 0) return inline_ticks;
        if (inline_ticks == 0) return tick_run <= 8 ? tick_run : 0;
        return (tick_run == inline_ticks) ? 0 : inline_ticks;
    }

    bool effective_in_fence() const {
        if (!in_fence) return false;
        if (fence_just_closed()) return false;
        return true;
    }

    /* Exact longest-prefix-suffix fallback for matching `open_core` on the current line. */
    void push_open_match(unsigned char c, std::string_view open_core) {
        if (open_core.empty() || saw_open_on_line) return;
        if (open_match < open_core.size() && c == (unsigned char)open_core[open_match]) {
            ++open_match;
            if (open_match == open_core.size()) { saw_open_on_line = true; open_match = 0; }
            return;
        }
        /* Find longest suffix of (open_core[0..open_match-1] + c) that is a prefix of open_core. */
        size_t best = 0;
        const size_t max_cand = std::min(open_match, open_core.size() - 1);
        for (size_t cand = max_cand + 1; cand > 0; --cand) {
            if ((unsigned char)open_core[cand - 1] != c) continue;
            if (cand == 1 || open_core.compare(0, cand - 1, open_core, open_match - (cand - 1), cand - 1) == 0) {
                best = cand;
                break;
            }
        }
        open_match = best;
    }

    void feed(const char* p, size_t n, std::string_view open_core) {
        for (size_t i = 0; i < n; ++i) {
            const unsigned char c = (unsigned char)p[i];
            if (c == '\n' || c == '\r') {
                if (!in_fence && fence_open_cand) {
                    in_fence = true;
                    fence_ch = fence_cand_ch;
                    fence_len = fence_cand_len;
                } else if (fence_just_closed()) {
                    in_fence = false;
                    fence_ch = 0;
                    fence_len = 0;
                }
                at_line_start = true;
                line_indent = 0;
                fence_open_cand = false;
                fence_cand_ch = 0;
                fence_cand_len = 0;
                fence_cand_in_run = false;
                fence_close_cand = false;
                fence_close_run = 0;
                fence_close_in_run = false;
                inline_ticks = 0;
                tick_run = 0;
                quote_ch = 0;
                quote_esc = false;
                open_match = 0;
                saw_open_on_line = false;
                prev3 = prev2; prev2 = prev1; prev1 = c;
                continue;
            }

            if (at_line_start) {
                if (c == ' ' || c == '\t') {
                    if (line_indent < 4) ++line_indent;
                } else {
                    at_line_start = false;
                    if (line_indent <= 3) {
                        if (!in_fence && (c == '`' || c == '~')) {
                            fence_cand_ch = (char)c;
                            fence_cand_len = 1;
                            fence_cand_in_run = true;
                            fence_open_cand = false;
                        } else if (in_fence && (char)c == fence_ch) {
                            fence_close_run = 1;
                            fence_close_in_run = true;
                            fence_close_cand = (fence_close_run >= fence_len);
                        }
                    }
                }
            } else if (!in_fence && fence_cand_in_run) {
                if ((char)c == fence_cand_ch) {
                    if (fence_cand_len < 16) ++fence_cand_len;
                    if (fence_cand_len >= 3) fence_open_cand = true;
                } else {
                    fence_cand_in_run = false;
                    if (fence_cand_len < 3) {
                        fence_cand_ch = 0;
                        fence_cand_len = 0;
                    }
                }
            } else if (!in_fence && fence_open_cand) {
                /* CommonMark: backtick fence info string cannot contain backticks, so
                 * ```code``` on one line stays an inline code span, not a fence. */
                if (fence_cand_ch == '`' && c == '`') fence_open_cand = false;
            } else if (in_fence && fence_close_in_run) {
                if ((char)c == fence_ch) {
                    if (fence_close_run < 16) ++fence_close_run;
                    if (fence_close_run >= fence_len) fence_close_cand = true;
                } else {
                    fence_close_in_run = false;
                    if (c != ' ' && c != '\t') fence_close_cand = false;
                }
            } else if (in_fence && fence_close_cand) {
                if (c != ' ' && c != '\t') fence_close_cand = false;
            }

            if (quote_ch != 0) {
                if (quote_esc) {
                    quote_esc = false;
                } else if (c == '\\') {
                    quote_esc = true;
                } else if ((char)c == quote_ch) {
                    quote_ch = 0;
                }
            } else if (c == '`') {
                if (tick_run < 255) ++tick_run;
            } else {
                flush_ticks();
                if (inline_ticks == 0) {
                    if (c == '"') {
                        /* Guard against inch marks (`5" wide`) while allowing normal double
                         * quotes and Python/C++ string prefixes (`r"`, `f"`, `rf"`, `L"`, `u8"`). */
                        const bool open_dq =
                            (!is_ident(prev1) && prev1 != ')' && prev1 != ']') ||
                            (is_cpp_dq_prefix1(prev1) && !is_ident(prev2)) ||
                            (is_cpp_dq_prefix2(prev2, prev1) && !is_ident(prev3));
                        if (open_dq) {
                            quote_ch = '"';
                            quote_esc = false;
                        }
                    } else if (c == '\'') {
                        /* Distinguish apostrophes/possessives (`it's`, `don't`, `José's`,
                         * `` `count`'s ``, `(x+1)'s`) from single-quoted string literals. */
                        const bool open_sq =
                            (!is_ident(prev1) && prev1 != ')' && prev1 != ']' && prev1 != '`') ||
                            (is_py_prefix1(prev1) && !is_ident(prev2)) ||
                            (is_py_prefix2(prev2, prev1) && !is_ident(prev3));
                        if (open_sq) {
                            quote_ch = '\'';
                            quote_esc = false;
                        }
                    }
                }
            }

            if (in_fence) push_open_match(c, open_core);
            prev3 = prev2; prev2 = prev1; prev1 = c;
        }
    }
};

/* Incremental bounded lookahead state for deciding whether a `reasoning_close` match seen under
 * `ThinkCodeCtx` is a literal code/quote mention (`Literal`) or a genuine close (`Close`).
 * Note: fenced-block lookahead intentionally inspects at most one following line (`nl == 1`) so
 * an unclosed fence earlier in `<think>` can never trap a genuine close. */
struct ThinkCloseLook {
    enum class Decision : uint8_t { Pending, Literal, Close };

    uint8_t       ticks = 0, tick_run = 0;
    char          quote = 0;
    bool          esc = false;
    bool          pending_sq = false;   /* saw `'` after ident byte; confirm next byte is !is_ident */
    unsigned char prev_ch = '>';        /* last byte seen; starts at '>' (end of `</think>`) */
    bool          fence = false;
    bool          fence_fallback = false;
    char          fence_ch = 0;
    uint8_t       fence_len = 0;
    uint8_t       nl = 0;
    bool          cr = false;
    uint8_t       f_indent = 0, f_run = 0, f_phase = 0;
    size_t        seen = 0;

    /* Initialize from `ctx` right at `reasoning_close`. Checks `in_fence && saw_open_on_line`
     * BEFORE inline ticks/quotes so an unclosed quote/backtick inside a fenced block (e.g.
     * Python triple-quoted `"""<think>foo</think>\nbar"""`) cannot shadow `in_fence`. */
    Decision init(const ThinkCodeCtx& ctx) {
        *this = ThinkCloseLook{};
        const bool in_f = ctx.effective_in_fence();
        if (in_f && ctx.saw_open_on_line) return Decision::Literal;
        ticks = ctx.effective_inline_ticks();
        quote = (ticks == 0) ? ctx.quote_ch : 0;
        esc   = false; /* never carry pre-`</think>` backslash across the close marker */
        fence = (ticks == 0 && quote == 0) ? in_f : false;
        fence_fallback = in_f;
        fence_ch  = ctx.fence_ch;
        fence_len = ctx.fence_len;
        if (ticks == 0 && quote == 0 && !fence) return Decision::Close;
        return Decision::Pending;
    }

    Decision enter_fence_line1(unsigned char c) {
        ticks = 0;
        tick_run = 0;
        quote = 0;
        esc = false;
        pending_sq = false;
        fence = true;
        nl = 1;
        cr = (c == '\r');
        f_indent = f_run = f_phase = 0;
        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
    }

    Decision step(unsigned char c) {
        ++seen;
        if (ticks > 0) {
            if (c == '`') {
                if (tick_run < 255) ++tick_run;
                prev_ch = c;
                if (seen >= kThinkCloseLookMax)
                    return tick_run == ticks ? Decision::Literal : Decision::Close;
                return Decision::Pending;
            }
            if (tick_run == ticks) return Decision::Literal;
            tick_run = 0;
            prev_ch = c;
            if (c == '\n' || c == '\r')
                return fence_fallback ? enter_fence_line1(c) : Decision::Close;
            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
        }
        if (quote != 0) {
            /* Check pending single-quote candidate: if followed by an identifier byte (e.g.
             * `Here's`, `It's`, `don't`), it was an English contraction, NOT a closing quote! */
            if (pending_sq) {
                pending_sq = false;
                if (!ThinkCodeCtx::is_ident(c)) return Decision::Literal;
                /* Contraction apostrophe: fall through to process `c` normally. */
            }
            /* Newline ALWAYS ends the same-line quote guard (even after a trailing `\`). */
            if (c == '\n' || c == '\r') {
                prev_ch = c;
                return fence_fallback ? enter_fence_line1(c) : Decision::Close;
            }
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if ((char)c == quote) {
                if (quote == '\'' && ThinkCodeCtx::is_ident(prev_ch)) {
                    pending_sq = true;
                    prev_ch = c;
                    return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                }
                return Decision::Literal;
            }
            prev_ch = c;
            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
        }
        /* Fenced code block lookahead (ticks == 0 && quote == 0). */
        if (nl == 0) {
            if (seen == 1 && ThinkCodeCtx::is_fence_inline_punct(c)) return Decision::Literal;
            if (c == '\r' || c == '\n') return enter_fence_line1(c);
            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
        }
        if (cr && c == '\n') {
            cr = false;
            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
        }
        cr = false;
        if (c == '\r' || c == '\n')
            return (f_phase >= 1 && f_run >= fence_len) ? Decision::Literal : Decision::Close;
        if (f_phase == 0) {
            if (c == ' ' || c == '\t') {
                if (++f_indent > 3) return Decision::Close;
            } else if ((char)c == fence_ch) {
                f_phase = 1;
                f_run = 1;
            } else {
                return Decision::Close;
            }
        } else if (f_phase == 1) {
            if ((char)c == fence_ch) {
                if (f_run < 16) ++f_run;
            } else if ((c == ' ' || c == '\t') && f_run >= fence_len) {
                f_phase = 2;
            } else {
                return Decision::Close;
            }
        } else {
            if (c != ' ' && c != '\t') return Decision::Close;
        }
        if (seen >= kThinkCloseLookMax)
            return (f_phase >= 1 && f_run >= fence_len) ? Decision::Literal : Decision::Close;
        return Decision::Pending;
    }

    Decision finish_eof() const {
        if (ticks > 0 && tick_run == ticks) return Decision::Literal;
        if (quote == '\'' && pending_sq) return Decision::Literal;
        if (fence && ticks == 0 && quote == 0 && nl == 1 && f_phase >= 1 && f_run >= fence_len)
            return Decision::Literal;
        return Decision::Close;
    }
};

}  /* namespace rad */
