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
    uint8_t       quote_len = 0;           /* 1 for single/double quote, 3 for """ / ''' */
    uint8_t       quote_close_run = 0;     /* consecutive quote_ch seen while quote_len == 3 */
    bool          quote_esc = false;
    bool          quote_has_body = false;  /* true once any byte entered current 1-char quote */
    char          empty_quote = 0;         /* '"' or '\'' if previous byte closed an empty 1-char quote */
    uint8_t       sq_kind = 0;             /* disambiguate math primes, possessives, Rust lifetimes */
    uint8_t       sq_paren_depth = 0;      /* nested paren depth inside `f'(g(x))` */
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
        return c == ')' || c == ']' || c == '}' ||
               c == '|' || c == '\\' || c == ';' || c == ',';
    }
    static bool is_sq_poss_end(unsigned char c) {
        return c == ' ' || c == '\t' || c == ',' || c == '.' || c == ';' || c == ':' ||
               c == ')' || c == ']' || c == '?' || c == '!' || c == '-';
    }
    static bool is_sq_prime_end(unsigned char c) {
        return is_sq_poss_end(c) || c == '=' || c == '+' || c == '*' || c == '/' || c == '^' ||
               c == '$' || c == '}' || c == '\\' || c == '|' || c == '<' || c == '>';
    }
    static bool is_sq_math_op(unsigned char c) {
        return c == '=' || c == '+' || c == '-' || c == '*' || c == '/' || c == '^' ||
               c == '>' || c == '$' || c == '}' || c == '|';
    }
    static bool is_sq_rust_end(unsigned char c) {
        return c == ' ' || c == '\t' || c == '>' || c == ',' || c == ')' ||
               c == ':' || c == '+' || c == ';' || c == ']';
    }
    /* Expression RHS context (`= f'`, `(r'`, `, r'`, `: f'`, `{f'`) where a Python prefix starts
     * a real string literal rather than a prose math prime (`Since f'(x)` or LaTeX `\frac{f'(x)}`,
     * `\frac{1}{f'(x)}`, `e^{f'(x)}`, `a_{f'(x)}`). */
    static bool is_code_rhs_prefix(unsigned char p3, unsigned char p2) {
        if (p2 == '=' || p2 == '(' || p2 == '[' || p2 == ',' || p2 == ':')
            return true;
        if (p2 == '{' && !is_ident(p3) && p3 != '}' && p3 != '^' && p3 != '_')
            return true;
        if (p2 == ' ' || p2 == '\t') {
            return p3 == '=' || p3 == '(' || p3 == '[' || p3 == '{' || p3 == ',' || p3 == ':' ||
                   p3 == '+';
        }
        return false;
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
        if (open_match >= open_core.size()) open_match = 0;
        if (c == (unsigned char)open_core[open_match]) {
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
                quote_len = 0;
                quote_close_run = 0;
                quote_esc = false;
                quote_has_body = false;
                empty_quote = 0;
                sq_kind = 0;
                sq_paren_depth = 0;
                open_match = 0;
                saw_open_on_line = false;
                prev3 = prev2; prev2 = prev1; prev1 = c;
                continue;
            }

            if (at_line_start) {
                if (c == ' ') {
                    if (line_indent < 4) ++line_indent;
                } else if (c == '\t') {
                    line_indent = 4; /* CommonMark: tab stop is 4 spaces (indented code block) */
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

            /* Cancel false single-quote openings on math primes (`f'(x)`, `f'(g(x))`, `f'(x)^2`,
             * `$f'(x)$`, `$f'$`, `f' = 2x`), prefix/symbol/plural possessives (`f's`, `Vec<T>'s`,
             * `C++'s`, `**foo**'s`, `**users**' `, `$x$'s`, `"x"'s`), decade abbreviations (`'90s`),
             * and Rust lifetimes (`&'a T`, `<'static>`). */
            if (quote_ch == '\'' && quote_len == 1 && sq_kind != 0) {
                if (sq_kind == 1) {
                    if (c == '(') { sq_kind = 2; sq_paren_depth = 1; }
                    else if (c == 's' || c == 'S') sq_kind = 4;
                    else if (c == ' ' || c == '\t') sq_kind = 8;
                    else if (c == '<') sq_kind = 12;
                    else if (c == '=' || c == '>' || c == ',' || c == ';' || c == ':' ||
                             c == ')' || c == ']' || c == '?' || c == '!' ||
                             c == '$' || c == '}' || c == '|') {
                        /* Bare math prime followed by comparison/delimiter (`f'=0`, `f'>0`,
                         * `$f'$`, `{f'}`) — never cancels `r'\s*</think>'`, `r'.*?</think>'`,
                         * `r'^</think>'`, `r'/</think>'`, or `r'<think>...'`. */
                        quote_ch = 0; quote_len = 0; quote_has_body = false; sq_kind = 0;
                    } else sq_kind = 0;
                } else if (sq_kind == 8) {
                    /* Saw `f' ` (possible bare math prime `f' = 2x`, `u' + v'`, `f' < 0`). */
                    if (c == '<') {
                        sq_kind = 12;
                    } else if (is_sq_math_op(c)) {
                        quote_ch = 0; quote_len = 0; quote_has_body = false; sq_kind = 0;
                    } else {
                        sq_kind = 0;
                    }
                } else if (sq_kind == 12) {
                    /* One-byte follow after `f'<` or `f' <`: digit/space/`=` is math (`f'<0`,
                     * `f' < 0`, `f'<=0`); letter/`/` is tag (`r'<think>'`, `r'</think>'`). */
                    if (is_digit(c) || c == ' ' || c == '\t' || c == '=') {
                        quote_ch = 0; quote_len = 0; quote_has_body = false; sq_kind = 0;
                    } else {
                        sq_kind = 0;
                    }
                } else if (sq_kind == 9) {
                    /* Saw `'9` (possible decade/year abbreviation like `'90s`). */
                    if (is_digit(c)) {
                        /* stay in sq_kind == 9 */
                    } else if (c == 's' || c == 'S') {
                        sq_kind = 4;
                    } else {
                        sq_kind = 0;
                    }
                } else if (sq_kind == 10) {
                    /* Opened after whitespace/`(`: digit starts `'90s` candidate. */
                    if (is_digit(c)) sq_kind = 9;
                    else sq_kind = 0;
                } else if (sq_kind == 11) {
                    /* Rust lifetime after `, ` / `: ` / `+ ` (`Foo<'a, 'b>`, `T: 'static`):
                     * only cancel on `>` after ident (generic close) or exact `'static` + rust end,
                     * preserving Python `{'k': 'foo </think>'}` and `re.sub(r'x', 'foo </think>')`. */
                    static constexpr char kStatic[7] = "static";
                    if (is_ident(c)) {
                        if (sq_paren_depth < 6 && (char)c == kStatic[sq_paren_depth])
                            ++sq_paren_depth;
                        else
                            sq_paren_depth = 7; /* valid ident for `<..., 'b>`, not `'static` */
                    } else if (c == '>' && sq_paren_depth > 0) {
                        quote_ch = 0; quote_len = 0; quote_has_body = false;
                        sq_kind = 0; sq_paren_depth = 0;
                    } else if (sq_paren_depth == 6 && is_sq_rust_end(c)) {
                        quote_ch = 0; quote_len = 0; quote_has_body = false;
                        sq_kind = 0; sq_paren_depth = 0;
                    } else {
                        sq_kind = 0;
                        sq_paren_depth = 0;
                    }
                } else if (sq_kind == 2) {
                    if (c == '(') {
                        if (sq_paren_depth < 4) ++sq_paren_depth;
                        else { sq_kind = 0; sq_paren_depth = 0; }
                    } else if (c == ')') {
                        if (sq_paren_depth > 1) --sq_paren_depth;
                        else { sq_kind = 3; sq_paren_depth = 0; }
                    } else if (!(is_ident(c) || c == ' ' || c == ',' || c == '+' ||
                                 c == '-' || c == '*' || c == '/' || c == '.' || c == '^')) {
                        sq_kind = 0;
                        sq_paren_depth = 0;
                    }
                } else if (sq_kind == 3) {
                    if (is_sq_prime_end(c)) {
                        quote_ch = 0; quote_len = 0; quote_has_body = false; sq_kind = 0;
                    } else {
                        sq_kind = 0;
                    }
                } else if (sq_kind == 7) {
                    if (c == 's' || c == 'S') {
                        sq_kind = 4;
                    } else if (is_sq_poss_end(c)) {
                        /* Plural possessive after markdown/symbol (`**users**' files`). */
                        quote_ch = 0; quote_len = 0; quote_has_body = false; sq_kind = 0;
                    } else {
                        sq_kind = 0;
                    }
                } else if (sq_kind == 4) {
                    if (is_sq_poss_end(c)) {
                        quote_ch = 0; quote_len = 0; quote_has_body = false; sq_kind = 0;
                    } else {
                        sq_kind = 0;
                    }
                } else if (sq_kind == 5) {
                    if (is_ident(c)) sq_kind = 6;
                    else sq_kind = 0;
                } else if (sq_kind == 6) {
                    if (is_ident(c)) {
                        /* stay in Rust lifetime identifier */
                    } else if (is_sq_rust_end(c)) {
                        quote_ch = 0; quote_len = 0; quote_has_body = false; sq_kind = 0;
                    } else {
                        sq_kind = 0;
                    }
                }
            }

            if (quote_ch != 0) {
                empty_quote = 0;
                if (quote_len == 3) {
                    if (quote_esc) {
                        quote_esc = false;
                        quote_close_run = 0;
                    } else if (c == '\\') {
                        quote_esc = true;
                        quote_close_run = 0;
                    } else if ((char)c == quote_ch) {
                        if (++quote_close_run == 3) {
                            quote_ch = 0;
                            quote_len = 0;
                            quote_close_run = 0;
                        }
                    } else {
                        quote_close_run = 0;
                    }
                } else {
                    if (quote_esc) {
                        quote_esc = false;
                        quote_has_body = true;
                    } else if (c == '\\') {
                        quote_esc = true;
                        quote_has_body = true;
                    } else if ((char)c == quote_ch) {
                        const char closed_ch = quote_ch;
                        const bool was_empty = !quote_has_body;
                        quote_ch = 0;
                        quote_len = 0;
                        quote_has_body = false;
                        sq_kind = 0;
                        if (was_empty) empty_quote = closed_ch;
                    } else {
                        quote_has_body = true;
                    }
                }
            } else if (c == '`') {
                empty_quote = 0;
                if (tick_run < 255) ++tick_run;
            } else {
                const char prev_empty_q = empty_quote;
                empty_quote = 0;
                flush_ticks();
                if (inline_ticks == 0) {
                    if (c == '"' && prev_empty_q == '"') {
                        /* Python triple-quoted `"""` opens a 3-quote literal (only closed by `"""`). */
                        quote_ch = '"';
                        quote_len = 3;
                        quote_close_run = 0;
                        quote_esc = false;
                    } else if (c == '\'' && prev_empty_q == '\'') {
                        /* Python triple-quoted `'''` opens a 3-quote literal (only closed by `'''`). */
                        quote_ch = '\'';
                        quote_len = 3;
                        quote_close_run = 0;
                        quote_esc = false;
                    } else if (c == '"') {
                        /* Guard against inch marks (`5" wide`) and repeated quotes (`""`) while
                         * allowing normal double quotes and Python/C++ prefixes (`r"`, `L"`, `u8"`). */
                        const bool open_dq =
                            prev1 != '"' &&
                            ((!is_ident(prev1) && prev1 != ')' && prev1 != ']') ||
                             (is_cpp_dq_prefix1(prev1) && !is_ident(prev2)) ||
                             (is_cpp_dq_prefix2(prev2, prev1) && !is_ident(prev3)));
                        if (open_dq) {
                            quote_ch = '"';
                            quote_len = 1;
                            quote_esc = false;
                            quote_has_body = false;
                        }
                    } else if (c == '\'') {
                        /* Distinguish apostrophes/possessives (`it's`, `don't`, `José's`,
                         * `` `count`'s ``, `(x+1)'s`) and double primes (`y''(t)`) from
                         * single-quoted string literals. */
                        const bool py1 = is_py_prefix1(prev1) && !is_ident(prev2);
                        const bool py2 = is_py_prefix2(prev2, prev1) && !is_ident(prev3);
                        const bool non_ident = !is_ident(prev1) && prev1 != ')' &&
                                               prev1 != ']' && prev1 != '`' && prev1 != '\'';
                        if (non_ident || py1 || py2) {
                            quote_ch = '\'';
                            quote_len = 1;
                            quote_esc = false;
                            quote_has_body = false;
                            sq_paren_depth = 0;
                            if (py1 && !is_code_rhs_prefix(prev3, prev2)) sq_kind = 1;
                            else if (prev1 == '&' || prev1 == '<') sq_kind = 5;
                            else if (prev1 == '+' || prev1 == '*' || prev1 == '$' ||
                                     prev1 == '"' || prev1 == '}' || prev1 == '>' ||
                                     prev1 == '.') sq_kind = 7;
                            else if (prev1 == ' ' &&
                                     (prev2 == ',' || prev2 == ':' || prev2 == '+')) sq_kind = 11;
                            else if (prev1 == ' ' || prev1 == '\t' || prev1 == '\n' ||
                                     prev1 == '\r' || prev1 == '(') sq_kind = 10;
                            else sq_kind = 0;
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
    uint8_t       quote_len = 0, quote_run = 0;
    bool          esc = false;
    bool          pending_sq = false;      /* saw `'` candidate; confirm next byte is !is_ident */
    bool          pending_sq_open = false; /* pending `'` started at opening-quote position */
    bool          nested_sq = false;       /* consuming balanced `'word'` inside answer prose */
    unsigned char prev_ch = '>';           /* last byte seen; starts at '>' (end of `</think>`) */
    unsigned char prev2_ch = '>';          /* byte before `prev_ch` (for `https://` vs `//`) */
    bool          tight_guard = false;     /* Tekken `[THINK]`/`[/THINK]` byte-0 tight-close guard */
    bool          fence_open_cand = false; /* Tekken: ` ```lang\n` opener at byte 0 under `ticks>=3` */
    bool          fence_lang_ws = false;   /* trailing spaces/tabs after ` ```lang` before `\n` */
    uint8_t       fence_lang_len = 0;      /* length of language tag after ` ``` ` */
    uint8_t       dq_start = 0;            /* Tekken byte-0 `"`: 0=off, 1=expect start, 2=`*` prefix,
                                            * 3=first word, 4=line-1 prose, 5=after closing `"`,
                                            * 6=2nd byte of `0xE3`, 7=post-`\n` ws/fence,
                                            * 8=`[TOOL_CALLS]`, 9=`</s>`, 10=`[/THINK]`,
                                            * 11/12=UTF-8 `’` in state 3, 13=line-2+ prose,
                                            * 14=tentative closing fence */
    bool          dq_word_lower = false;   /* first word in `dq_start` began with `[a-z]` */
    bool          dq_need_post_nl = false; /* lowercase single word + `\n`: needs non-ws prose */
    uint8_t       dq_after_sep = 0;        /* 1=lowercase `.` (reject ident), 2=1-char `)` (need ws) */
    bool          dq_closed_dq = false;    /* outer `"` already closed via `dq_start == 5` */
    uint8_t       dq_inner_len = 0;        /* run len of active inner ` ```lang ` block (`14`) */
    bool          dq_l1_bracket = false;   /* `[` scan (`8`/`10`) originated in line-1 `dq_start==4` */
    bool          dq_require_close = false;/* no-space CJK/Hangul requires closing `"` on same line */
    bool          dq_inner_dq = false;     /* inside balanced inner `"..."` within prose body */
    bool          dq_closed_punct = false; /* closing `"` in `dq_start = 5` followed `,`/`.`/`!`/`?` */
    uint8_t       dq_star_pend = 0;        /* 0=none, 1=saw single `*` awaiting boundary, 2=in `**+` */
    uint8_t       dq_stars = 0;            /* 1 if single leading `*` still needs closing `*` */
    uint8_t       dq_word_len = 0;         /* length of first word / `*` count in `dq_start` */
    uint8_t       tc_pos = 0;              /* match offset into `[TOOL_CALLS]`(8)/`</s>`(9)/`[/THINK]`(10) */
    uint32_t      dq_word = 0;             /* packed first 4 bytes of first word in `dq_start` */
    bool          fence = false;
    bool          fence_fallback = false;
    char          fence_ch = 0;
    uint8_t       fence_len = 0;
    uint8_t       nl = 0;
    bool          cr = false;
    uint8_t       f_indent = 0, f_run = 0, f_phase = 0;
    size_t        seen = 0;

    static bool is_fence_lang_start(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }
    static bool is_fence_lang_char(unsigned char c) {
        return is_fence_lang_start(c) || (c >= '0' && c <= '9') ||
               c == '_' || c == '+' || c == '#' || c == '.' || c == '-';
    }
    static bool is_py_kw_word(uint32_t w, uint8_t len) {
        if (len == 2)
            return w == (('i' << 8) | 'n') || w == (('o' << 8) | 'r') ||
                   w == (('i' << 8) | 's') || w == (('i' << 8) | 'f') ||
                   w == (('a' << 8) | 's');
        if (len == 3)
            return w == (('a' << 16) | ('n' << 8) | 'd') ||
                   w == (('n' << 16) | ('o' << 8) | 't') ||
                   w == (('f' << 16) | ('o' << 8) | 'r');
        if (len == 4)
            return w == (((uint32_t)'e' << 24) | ('l' << 16) | ('s' << 8) | 'e') ||
                   w == (((uint32_t)'e' << 24) | ('l' << 16) | ('i' << 8) | 'f');
        return false;
    }
    static bool is_std_str_udl(uint32_t w, uint8_t len) {
        return (len == 1 && w == 's') || (len == 2 && w == (('s' << 8) | 'v'));
    }

    /* Initialize from `ctx` right at `reasoning_close`. Checks `in_fence && saw_open_on_line`
     * BEFORE inline ticks/quotes so an unclosed quote/backtick inside a fenced block (e.g.
     * Python triple-quoted `"""<think>foo</think>\nbar"""`) cannot shadow `in_fence`.
     * When `skip_single_quote` is true (Layer 1 already confirmed the dedicated special close
     * token), single-quote lookahead is skipped while backtick, double-quote, and fence guards
     * remain active. When `tight_close_guard` is true (Tekken `[THINK]`/`[/THINK]` only), byte-0
     * tight closes immediately opening a fenced code block (` ```python\n`) or double-quoted
     * prose answer (`"RUBRIC...`) are disambiguated from closing backticks/quotes. */
    Decision init(const ThinkCodeCtx& ctx, bool skip_single_quote = false,
                  bool tight_close_guard = false) {
        *this = ThinkCloseLook{};
        tight_guard = tight_close_guard;
        const bool in_f = ctx.effective_in_fence();
        if (in_f && ctx.saw_open_on_line) return Decision::Literal;
        ticks = ctx.effective_inline_ticks();
        /* Treat completed math prime (`f'(x)`), possessive (`f's`), or Rust lifetime (`&'a`) right
         * at `</think>` as already-closed non-quote tokens so they never trap tight closes. */
        const bool completed_non_quote =
            (ctx.quote_ch == '\'' && ctx.quote_len == 1 &&
             (ctx.sq_kind == 3 || ctx.sq_kind == 4 || ctx.sq_kind == 6 ||
              (ctx.sq_kind == 11 && ctx.sq_paren_depth == 6)));
        const bool ignore_sq = skip_single_quote && ctx.quote_ch == '\'' && ctx.quote_len == 1;
        quote = (ticks == 0 && !completed_non_quote && !ignore_sq) ? ctx.quote_ch : 0;
        quote_len = (quote != 0) ? ctx.quote_len : 0;
        quote_run = 0;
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
        fence_open_cand = false;
        fence_lang_ws = false;
        fence_lang_len = 0;
        quote = 0;
        quote_len = 0;
        quote_run = 0;
        dq_start = 0;
        dq_word_lower = false;
        dq_need_post_nl = false;
        dq_after_sep = 0;
        dq_closed_dq = false;
        dq_inner_len = 0;
        dq_l1_bracket = false;
        dq_require_close = false;
        dq_inner_dq = false;
        dq_closed_punct = false;
        dq_star_pend = 0;
        dq_stars = 0;
        dq_word_len = 0;
        tc_pos = 0;
        dq_word = 0;
        esc = false;
        pending_sq = false;
        pending_sq_open = false;
        nested_sq = false;
        fence = true;
        nl = 1;
        cr = (c == '\r');
        f_indent = f_run = f_phase = 0;
        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
    }

    Decision step(unsigned char c) {
        ++seen;
        if (ticks > 0) {
            if (fence_open_cand) {
                /* Tekken byte-0 ` ```lang\n`: confirm fenced code block opener vs inline close. */
                if (c == '\n' || c == '\r') {
                    if ((fence_lang_len == 1 && (prev_ch == 's' || prev_ch == 'S')) ||
                        prev_ch == '.')
                        return Decision::Literal;
                    return fence_fallback ? enter_fence_line1(c) : Decision::Close;
                }
                if (c == ' ' || c == '\t') {
                    if ((fence_lang_len == 1 && (prev_ch == 's' || prev_ch == 'S')) ||
                        prev_ch == '.')
                        return Decision::Literal;
                    fence_lang_ws = true;
                } else if (!fence_lang_ws && is_fence_lang_char(c)) {
                    if (fence_lang_len < 64) ++fence_lang_len;
                    prev2_ch = prev_ch;
                    prev_ch = c;
                } else {
                    return Decision::Literal;
                }
                return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
            }
            if (c == '`') {
                if (tick_run < 255) ++tick_run;
                prev2_ch = prev_ch;
                prev_ch = c;
                if (seen >= kThinkCloseLookMax)
                    return tick_run == ticks ? Decision::Literal : Decision::Close;
                return Decision::Pending;
            }
            if (tick_run == ticks) {
                if (tight_guard && ticks >= 3 && seen == (size_t)ticks + 1 &&
                    is_fence_lang_start(c)) {
                    fence_open_cand = true;
                    fence_lang_ws = false;
                    fence_lang_len = 1;
                    tick_run = 0;
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                }
                return Decision::Literal;
            }
            tick_run = 0;
            prev2_ch = prev_ch;
            prev_ch = c;
            if (c == '\n' || c == '\r')
                return fence_fallback ? enter_fence_line1(c) : Decision::Close;
            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
        }
        if (quote != 0) {
            if (dq_start != 0) {
                /* Tekken byte-0 `"`: disambiguate a new double-quoted prose answer
                 * (`[/THINK]"RUBRIC...`, `[/THINK]"Why...`, `[/THINK]"polite\n...`) from a closing
                 * quote (`"[/THINK]"`, `"foo [/THINK]"sv`, `"foo [/THINK]"in x`, bash concat). */
                if (dq_start == 1) {
                    if (c >= 'A' && c <= 'Z') {
                        dq_start = 3;
                        dq_word_lower = false;
                        dq_word = c;
                        dq_word_len = 1;
                    } else if (c >= 'a' && c <= 'z') {
                        dq_start = 3;
                        dq_word_lower = true;
                        dq_word = c;
                        dq_word_len = 1;
                    } else if (c == '*') {
                        dq_start = 2;
                        dq_word_len = 1;
                    } else if (c == 0xE3) {
                        dq_start = 6;
                    } else if ((c >= 0xC3 && c <= 0xDF) || c == 0xE0 || c == 0xE1) {
                        /* Space-separated UTF-8 scripts (Latin accented, Greek, Cyrillic, Hebrew,
                         * Arabic, Indic/Devanagari, Vietnamese, etc.). Excludes 0xC2 (NBSP/punct)
                         * and 0xE2 (em-dash/curly quotes). */
                        dq_start = 4;
                    } else if (c >= 0xE4 && c <= 0xEE) {
                        /* No-space CJK/Hangul scripts: require a matching closing `"` on line 1
                         * so `"foo [/THINK]"는...` / `"foo [/THINK]"是...` never phantom-close.
                         * Excludes 0xEF (CJK fullwidth punctuation `，`/`：`/`！`). */
                        dq_start = 4;
                        dq_require_close = true;
                    } else {
                        return Decision::Literal;
                    }
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                }
                if (dq_start == 6) {
                    /* Byte 2 of `0xE3`: Hiragana/Katakana (`0x81..0xBF`) requires closing `"`;
                     * `0x80` (`。`/`、`/`」`) is closing punctuation. */
                    if (c >= 0x81 && c <= 0xBF) {
                        dq_start = 4;
                        dq_require_close = true;
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                    }
                    return Decision::Literal;
                }
                if (dq_start == 2) {
                    /* Leading `*` run for markdown bold/italic (`"**RUBRIC**"` vs `"foo"*n`):
                     * only single `*` can be Python string repetition, so require a closing
                     * right-flanking `*` when `dq_word_len == 1`; `**`/`***` bold headings are
                     * already confirmed by the following letter (not space/EOF). */
                    if (c == '*' && dq_word_len < 3) {
                        ++dq_word_len;
                    } else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                               (c >= 0xC3 && c <= 0xDF) || c == 0xE0 || c == 0xE1) {
                        dq_stars = (dq_word_len == 1) ? 1 : 0;
                        dq_star_pend = 0;
                        dq_start = 4;
                    } else if (c >= 0xE4 && c <= 0xEE) {
                        dq_stars = (dq_word_len == 1) ? 1 : 0;
                        dq_star_pend = 0;
                        dq_require_close = true;
                        dq_start = 4;
                    } else if (c == 0xE3) {
                        dq_stars = (dq_word_len == 1) ? 1 : 0;
                        dq_star_pend = 0;
                        dq_start = 6;
                    } else {
                        return Decision::Literal;
                    }
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                }
                if (dq_start == 3) {
                    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_') {
                        if (c == '_' && dq_word_lower) return Decision::Literal;
                        if (dq_word_len < 4) dq_word = (dq_word << 8) | c;
                        if (dq_word_len < 8) ++dq_word_len;
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                    }
                    if ((c >= 0xC3 && c <= 0xDF) || c == 0xE0 || c == 0xE1) {
                        /* Non-ASCII Latin/Indic/Vietnamese letter inside first word (`"Réponse"`,
                         * `"Sí"`, `"Für"`, `"Olá"`, `"Chào"`): cannot be ASCII Python kw / UDL. */
                        dq_start = 4;
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    if (c == 0xE2) {
                        /* Allow UTF-8 curly apostrophe `’` (`0xE2 0x80 0x99`, e.g. `"I’m..."`)
                         * while rejecting em-dash `—` (`0xE2 0x80 0x94`) and other `0xE2` punct. */
                        dq_start = 11;
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                    }
                    if (dq_word_lower &&
                        (is_py_kw_word(dq_word, dq_word_len) ||
                         is_std_str_udl(dq_word, dq_word_len)))
                        return Decision::Literal;
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (c == '\n' || c == '\r') {
                        dq_need_post_nl = dq_word_lower;
                        dq_start = 7;
                        f_indent = 0;
                        return seen >= kThinkCloseLookMax
                                   ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                                   : Decision::Pending;
                    }
                    if (c == '"') {
                        if (dq_word_lower) return Decision::Literal;
                        dq_need_post_nl = false;
                        dq_closed_punct = false;
                        dq_start = 5;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    if (c == ' ' || c == '\t' || c == ',' || c == '.' || c == ':' ||
                        c == '?' || c == '!' || c == '-' || c == ')' || c == '\'') {
                        if (c == ')' && dq_word_len > 1)
                            return Decision::Literal;
                        dq_after_sep = (c == ')') ? 2 : ((dq_word_lower && c == '.') ? 1 : 0);
                        dq_start = 4;
                        return seen >= kThinkCloseLookMax
                                   ? (dq_after_sep == 2 ? Decision::Literal : Decision::Close)
                                   : Decision::Pending;
                    }
                    return Decision::Literal;
                }
                if (dq_start == 11) {
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (c == 0x80) {
                        dq_start = 12;
                        return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                    }
                    return Decision::Literal;
                }
                if (dq_start == 12) {
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (c == 0x99 &&
                        !(dq_word_lower &&
                          (is_py_kw_word(dq_word, dq_word_len) ||
                           is_std_str_udl(dq_word, dq_word_len)))) {
                        dq_start = 4;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    return Decision::Literal;
                }
                if (dq_start == 8) {
                    static constexpr char kToolCalls[13] = "[TOOL_CALLS]";
                    if (tc_pos == 1 && c == '/') {
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        dq_start = 10;
                        tc_pos = 2;
                        return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                    }
                    if (c == (unsigned char)kToolCalls[tc_pos]) {
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        if (++tc_pos == 12) return Decision::Literal;
                        return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                    }
                    if (dq_l1_bracket) {
                        dq_l1_bracket = false;
                        dq_start = 4;
                        /* Fall through to `dq_start == 4` to process `c` under line-1 rules. */
                    } else {
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        if (c == '[') {
                            dq_start = 8;
                            tc_pos = 1;
                            return seen >= kThinkCloseLookMax
                                       ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                                       : Decision::Pending;
                        }
                        dq_need_post_nl = false;
                        if (c == '\n' || c == '\r') {
                            dq_start = 7;
                            f_indent = 0;
                        } else {
                            dq_start = 13;
                        }
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                }
                if (dq_start == 10) {
                    static constexpr char kCloseThink[9] = "[/THINK]";
                    if (c == (unsigned char)kCloseThink[tc_pos]) {
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        if (++tc_pos == 8) return Decision::Literal;
                        return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                    }
                    if (dq_l1_bracket) {
                        dq_l1_bracket = false;
                        dq_start = 4;
                        /* Fall through to `dq_start == 4` to process `c` under line-1 rules. */
                    } else {
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        if (c == '[') {
                            dq_start = 8;
                            tc_pos = 1;
                            return seen >= kThinkCloseLookMax
                                       ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                                       : Decision::Pending;
                        }
                        dq_need_post_nl = false;
                        if (c == '\n' || c == '\r') {
                            dq_start = 7;
                            f_indent = 0;
                        } else {
                            dq_start = 13;
                        }
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                }
                if (dq_start == 4) {
                    if (dq_after_sep == 2) {
                        dq_after_sep = 0;
                        if (c != ' ' && c != '\t') return Decision::Literal;
                    }
                    if (dq_star_pend == 1) {
                        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '"' ||
                            c == ',' || c == '.' || c == ':' || c == '?' || c == '!' ||
                            c == ')' || c == '\'') {
                            /* Confirmed right-flanking closing markdown `*`. */
                            dq_stars = 0;
                            dq_star_pend = 0;
                        } else if (c == '*') {
                            /* Multi-star run (`**` / `***` like `*n**2`): not a single-`*` closer. */
                            dq_star_pend = 2;
                        } else {
                            /* Operator or alnum (`*n*(m+1)`, `*n*+m`, `*n*m`): keep unclosed. */
                            dq_star_pend = 0;
                        }
                    } else if (dq_star_pend == 2) {
                        if (c != '*') dq_star_pend = 0;
                    }
                    /* Newline ALWAYS ends the same-line quote guard (even after a trailing `\`). */
                    if (c == '\n' || c == '\r') {
                        esc = false;
                        dq_after_sep = 0;
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        if (dq_stars > 0 || dq_require_close) return Decision::Literal;
                        dq_need_post_nl = false;
                        dq_start = 7;
                        f_indent = 0;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    if (dq_after_sep == 1) {
                        dq_after_sep = 0;
                        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_')
                            return Decision::Literal;
                    }
                    if (c == '[') {
                        /* Guard `[TOOL_CALLS]` / `[/THINK]` (even after `\`, e.g. `\[TOOL_CALLS]`)
                         * without trapping ordinary line-1 prose brackets (`"Dear [Name],"`,
                         * `"See [1]"`). */
                        esc = false;
                        dq_l1_bracket = true;
                        dq_start = 8;
                        tc_pos = 1;
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        if (seen >= kThinkCloseLookMax) {
                            return ((dq_stars > 0 && dq_star_pend != 1) || dq_require_close)
                                       ? Decision::Literal
                                       : Decision::Close;
                        }
                        return Decision::Pending;
                    }
                    if (esc) {
                        esc = false;
                    } else if (c == '\\') {
                        esc = true;
                    } else if (c == '"') {
                        if (!dq_inner_dq &&
                            (prev_ch == ' ' || prev_ch == '\t' || prev_ch == '(')) {
                            /* Inner double-quoted phrase (`"The word "hello" ..."`). */
                            dq_inner_dq = true;
                        } else if (dq_inner_dq) {
                            dq_inner_dq = false;
                        } else {
                            if (dq_stars > 0 || dq_closed_dq) return Decision::Literal;
                            dq_require_close = false;
                            dq_word_lower = false;
                            dq_need_post_nl = false;
                            dq_closed_punct =
                                (prev_ch == ',' || prev_ch == '.' ||
                                 prev_ch == '!' || prev_ch == '?');
                            dq_start = 5;
                        }
                    } else if (c == ';' || c == '{' || c == '|') {
                        return Decision::Literal;
                    } else if ((c == '&' && prev_ch == '&') ||
                               (c == '=' && (prev_ch == '=' || prev_ch == '!')) ||
                               (c == '>' && prev_ch == '-') ||
                               (c == '/' && prev_ch == '/' &&
                                prev2_ch != ':' && prev2_ch != '/')) {
                        return Decision::Literal;
                    } else if (dq_stars > 0 && c == '*' && dq_star_pend == 0 &&
                               prev_ch != ' ' && prev_ch != '\t') {
                        dq_star_pend = 1;
                    }
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (seen >= kThinkCloseLookMax) {
                        if (dq_start == 5) return Decision::Close;
                        return ((dq_stars > 0 && dq_star_pend != 1) || dq_require_close)
                                   ? Decision::Literal
                                   : Decision::Close;
                    }
                    return Decision::Pending;
                }
                if (dq_start == 5) {
                    const unsigned char p1 = prev_ch;
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (c == '\n' || c == '\r') {
                        dq_closed_dq = true;
                        dq_need_post_nl = false;
                        dq_start = 7;
                        f_indent = 0;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    if (c == ' ' || c == '\t')
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    if (c == '<') {
                        /* Tekken end-of-turn terminator `</s>` right after closed quoted answer. */
                        dq_start = 9;
                        tc_pos = 1;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    if (dq_closed_punct && (p1 == ' ' || p1 == '\t') &&
                        ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) {
                        /* Dialogue continuation (`"Yes," she said, "that is correct."`). */
                        dq_closed_punct = false;
                        dq_closed_dq = true;
                        dq_start = 4;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    return Decision::Literal;
                }
                if (dq_start == 9) {
                    static constexpr char kEos[5] = "</s>";
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (c == (unsigned char)kEos[tc_pos]) {
                        if (++tc_pos == 4)
                            return dq_need_post_nl ? Decision::Literal : Decision::Close;
                        return seen >= kThinkCloseLookMax
                                   ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                                   : Decision::Pending;
                    }
                    if (dq_need_post_nl) {
                        dq_need_post_nl = false;
                        if (c == '\n' || c == '\r') {
                            dq_start = 7;
                            f_indent = 0;
                        } else if (c == '[') {
                            dq_start = 8;
                            tc_pos = 1;
                        } else {
                            dq_start = 13;
                        }
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    return Decision::Literal;
                }
                if (dq_start == 13) {
                    /* Post-newline prose body: allow ordinary prose (`;`, `[Name]`, `"SECTION 1"`,
                     * `|`, `->`, `{}`, trailing `</s>` at end of answer) while scanning lines 2+
                     * for `[TOOL_CALLS]`, `[/THINK]`, and closing fences within 48 bytes. */
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (c == '\n' || c == '\r') {
                        dq_start = 7;
                        f_indent = 0;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    if (c == '[') {
                        dq_start = 8;
                        tc_pos = 1;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                }
                if (dq_start == 14) {
                    /* Tentative closing-fence validation: validate inner ` ```lang\n ` openers
                     * (`f_phase` 3=lang tag, 4=trailing ws) and commit `dq_inner_len = f_run` only
                     * at `\n`/`\r`, so nested 4-tick/3-tick blocks stay balanced while inline spans
                     * (` ```code``` `) or invalid info lines never disarm the outer closing fence. */
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    if (c == '\n' || c == '\r') {
                        if (f_phase == 3 || f_phase == 4) {
                            dq_inner_len = f_run;
                        } else if (f_run >= fence_len) {
                            if (dq_inner_len == 0) return Decision::Literal;
                            if (f_run >= dq_inner_len) dq_inner_len = 0;
                        }
                        dq_need_post_nl = false;
                        dq_start = 7;
                        f_indent = 0;
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    if (f_phase == 1) {
                        if ((char)c == fence_ch) {
                            if (f_run < 16) ++f_run;
                        } else if ((c == ' ' || c == '\t') && f_run >= fence_len) {
                            f_phase = 2;
                        } else if (dq_inner_len == 0 && f_run >= fence_len &&
                                   is_fence_lang_start(c)) {
                            f_phase = 3;
                            dq_need_post_nl = false;
                        } else {
                            if (c == '"' && dq_inner_len > 0 && f_run >= dq_inner_len)
                                dq_inner_len = 0;
                            dq_need_post_nl = false;
                            if (c == '[') {
                                dq_start = 8;
                                tc_pos = 1;
                            } else {
                                dq_start = 13;
                            }
                            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                        }
                    } else if (f_phase == 2) {
                        if (c == ' ' || c == '\t') {
                            /* stay in f_phase == 2 */
                        } else if (dq_inner_len == 0 && is_fence_lang_start(c)) {
                            f_phase = 3;
                            dq_need_post_nl = false;
                        } else {
                            if (c == '"' && dq_inner_len > 0 && f_run >= dq_inner_len)
                                dq_inner_len = 0;
                            dq_need_post_nl = false;
                            if (c == '[') {
                                dq_start = 8;
                                tc_pos = 1;
                            } else {
                                dq_start = 13;
                            }
                            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                        }
                    } else if (f_phase == 3) {
                        if (is_fence_lang_char(c)) {
                            /* stay in f_phase == 3 */
                        } else if (c == ' ' || c == '\t') {
                            f_phase = 4;
                        } else {
                            if (c == '[') {
                                dq_start = 8;
                                tc_pos = 1;
                            } else {
                                dq_start = 13;
                            }
                            return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                        }
                    } else if (c != ' ' && c != '\t') {
                        if (c == '[') {
                            dq_start = 8;
                            tc_pos = 1;
                        } else {
                            dq_start = 13;
                        }
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                    return seen >= kThinkCloseLookMax
                               ? (((f_phase <= 2 && f_run >= fence_len && dq_inner_len == 0) ||
                                   dq_need_post_nl)
                                      ? Decision::Literal
                                      : Decision::Close)
                               : Decision::Pending;
                }
                /* dq_start == 7: post-`\n` ws/blank-line/fence guard for `[TOOL_CALLS]` / `[/THINK]` / `</s>`. */
                prev2_ch = prev_ch;
                prev_ch = c;
                if (c == '\n' || c == '\r') {
                    f_indent = 0;
                    return seen >= kThinkCloseLookMax
                               ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                               : Decision::Pending;
                }
                if (c == ' ') {
                    if (f_indent < 4) ++f_indent;
                    return seen >= kThinkCloseLookMax
                               ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                               : Decision::Pending;
                }
                if (c == '\t') {
                    f_indent = 4;
                    return seen >= kThinkCloseLookMax
                               ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                               : Decision::Pending;
                }
                if (fence_fallback && f_indent <= 3 && (char)c == fence_ch) {
                    dq_start = 14;
                    f_phase = 1;
                    f_run = 1;
                    return seen >= kThinkCloseLookMax
                               ? ((f_run >= fence_len || dq_need_post_nl) ? Decision::Literal
                                                                          : Decision::Close)
                               : Decision::Pending;
                }
                if (c == '[') {
                    dq_start = 8;
                    tc_pos = 1;
                    return seen >= kThinkCloseLookMax
                               ? (dq_need_post_nl ? Decision::Literal : Decision::Close)
                               : Decision::Pending;
                }
                if (c == '<' && dq_need_post_nl) {
                    dq_start = 9;
                    tc_pos = 1;
                    return seen >= kThinkCloseLookMax ? Decision::Literal : Decision::Pending;
                }
                dq_need_post_nl = false;
                dq_start = 13;
                return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
            }
            if (quote_len == 3) {
                /* Triple-quoted string (`"""` / `'''`): only 3 consecutive quotes confirm Literal. */
                if (c == '\n' || c == '\r') {
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    return fence_fallback ? enter_fence_line1(c) : Decision::Close;
                }
                if (esc) {
                    esc = false;
                    quote_run = 0;
                } else if (c == '\\') {
                    esc = true;
                    quote_run = 0;
                } else if ((char)c == quote) {
                    if (++quote_run == 3) return Decision::Literal;
                } else {
                    quote_run = 0;
                }
                prev2_ch = prev_ch;
                prev_ch = c;
                return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
            }
            /* Check pending single-quote candidate: if followed by an identifier byte (e.g.
             * `Here's`, `don't`, `'static`, `'2x'`), it was a contraction or opening quote, NOT a
             * close! When it started at an opening-quote position, consume the balanced `'...'`
             * pair (`nested_sq`) so its closing `'` doesn't falsely trigger Literal either. */
            if (pending_sq) {
                const bool was_open = pending_sq_open;
                pending_sq = false;
                pending_sq_open = false;
                if (!ThinkCodeCtx::is_ident(c)) return Decision::Literal;
                if (was_open) nested_sq = true;
                /* Contraction apostrophe or opening quote: fall through to process `c` normally. */
            }
            /* Newline ALWAYS ends the same-line quote guard (even after a trailing `\`). */
            if (c == '\n' || c == '\r') {
                nested_sq = false;
                prev2_ch = prev_ch;
                prev_ch = c;
                return fence_fallback ? enter_fence_line1(c) : Decision::Close;
            }
            if (nested_sq) {
                if (esc) {
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '\'') {
                    nested_sq = false;
                }
                prev2_ch = prev_ch;
                prev_ch = c;
                return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
            }
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if ((char)c == quote) {
                if (tight_guard && quote == '"' && seen == 1) {
                    dq_start = 1;
                    dq_word_lower = false;
                    dq_need_post_nl = false;
                    dq_after_sep = 0;
                    dq_closed_dq = false;
                    dq_inner_len = 0;
                    dq_l1_bracket = false;
                    dq_require_close = false;
                    dq_inner_dq = false;
                    dq_closed_punct = false;
                    dq_star_pend = 0;
                    dq_stars = 0;
                    dq_word_len = 0;
                    tc_pos = 0;
                    dq_word = 0;
                    prev2_ch = prev_ch;
                    prev_ch = c;
                    return Decision::Pending;
                }
                if (quote == '\'') {
                    const bool is_open_pos =
                        prev_ch == ' ' || prev_ch == '\t' ||
                        prev_ch == '(' || prev_ch == '[' || prev_ch == '{';
                    if (ThinkCodeCtx::is_ident(prev_ch) || prev_ch == '&' || prev_ch == '<' ||
                        is_open_pos) {
                        pending_sq = true;
                        pending_sq_open = is_open_pos;
                        prev2_ch = prev_ch;
                        prev_ch = c;
                        /* Fail open if budget expires before confirming next byte is !is_ident. */
                        return seen >= kThinkCloseLookMax ? Decision::Close : Decision::Pending;
                    }
                }
                return Decision::Literal;
            }
            prev2_ch = prev_ch;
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
            if (c == ' ') {
                if (++f_indent > 3) return Decision::Close;
            } else if (c == '\t') {
                return Decision::Close; /* CommonMark: leading tab is 4-space indent, not a fence */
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
        if (ticks > 0 && (fence_open_cand || tick_run == ticks)) return Decision::Literal;
        if (quote == '"' && dq_start != 0) {
            if (dq_start == 5 || dq_start == 13) return Decision::Close;
            if (dq_start == 7 || dq_start == 9)
                return dq_need_post_nl ? Decision::Literal : Decision::Close;
            if (dq_start == 8 || dq_start == 10) {
                if (tc_pos >= 2) return Decision::Literal;
                if (dq_l1_bracket)
                    return ((dq_stars > 0 && dq_star_pend != 1) || dq_require_close)
                               ? Decision::Literal
                               : Decision::Close;
                return dq_need_post_nl ? Decision::Literal : Decision::Close;
            }
            if (dq_start == 14)
                return ((f_phase <= 2 && f_run >= fence_len && dq_inner_len == 0) ||
                        dq_need_post_nl)
                           ? Decision::Literal
                           : Decision::Close;
            if (dq_start == 4)
                return (dq_after_sep == 2 || (dq_stars > 0 && dq_star_pend != 1) ||
                        dq_require_close)
                           ? Decision::Literal
                           : Decision::Close;
            return Decision::Literal;
        }
        if (quote == '\'' && pending_sq) return Decision::Literal;
        if (fence && ticks == 0 && quote == 0 && nl == 1 && f_phase >= 1 && f_run >= fence_len)
            return Decision::Literal;
        return Decision::Close;
    }
};

}  /* namespace rad */
