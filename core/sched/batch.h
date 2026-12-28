/* batch.h -- the step batch, built once per step by the core and shared by every layer and every
 * KV group (spec §8). Unlike vLLM, which rebuilds the metadata per KV-cache group, there is one
 * build and every consumer reads the same buffers.
 *
 * Everything comes from pools sized at max_tok / max_seqs at init; nothing on this path
 * allocates. Staging is pinned host memory, uploaded in one async copy per rank, carved from a
 * ring so that a build never overwrites staging an earlier upload is still reading (that would
 * tear a block table) and the host can stage several passes ahead of the card.
 */
#pragma once
#include "advance.h"
#include "device/device.h"
#include "geometry.h"
#include "mem_iface.h"
#include "metrics.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rad {

class CastOutRouteCache;
struct CastOutRouteSeed;
class NpackRuntime;

/* Pre-scanned vocabulary table for Guard 2 (token-level markdown code-fence & <tool_call>
 * OUTPUT steering suspension). Built once at model load from the decoded vocabulary; shared
 * read-only via std::shared_ptr across BatchBuilder/Engine steps with zero per-step allocation. */
struct CastFenceVocab {
    static constexpr uint8_t kHasNewline   = 0x01; /* piece contains '\n' or '\r' */
    static constexpr uint8_t kHasFenceChar = 0x02; /* piece contains '`' or '~' */
    static constexpr uint8_t kLinePrefix   = 0x04; /* pure ws / blockquote '>' / short list marker */
    static constexpr uint8_t kToolOpen     = 0x08; /* single-token <tool_call> marker */
    static constexpr uint8_t kToolClose    = 0x10; /* single-token </tool_call> marker */
    static constexpr uint8_t kEmpty        = 0x20; /* empty piece (e.g., control / unknown token) */
    static constexpr uint8_t kHasToolText  = 0x40; /* piece may overlap text <tool_call> / </tool_call> */
    static constexpr uint8_t kAlwaysScan   = kHasNewline | kHasFenceChar | kHasToolText;
    static constexpr uint8_t kStorePiece   = kAlwaysScan | kLinePrefix;

    std::vector<uint8_t>  flags;      /* [n_vocab] */
    std::vector<uint32_t> piece_off;  /* [n_vocab + 1] offsets into piece_blob */
    std::string           piece_blob; /* decoded bytes ONLY for tokens with (flags & kStorePiece) */

    /* When true, match `<tool_call>` / `</tool_call>` in the decoded byte stream (handles all
     * multi-token BPE splits and boundary merges such as `>\n` or `\n</`). Disabled when a
     * single-token special ID exists for the respective tag. */
    bool match_tool_open_text  = false;
    bool match_tool_close_text = false;

    static bool is_line_prefix(std::string_view s) {
        if (s.empty()) return false;
        bool all_ws_or_bq = true;
        for (unsigned char c : s) {
            if (c != ' ' && c != '\t' && c != '>') { all_ws_or_bq = false; break; }
        }
        if (all_ws_or_bq) return true;
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '>')) ++i;
        if (i >= s.size()) return true;
        const unsigned char c = (unsigned char) s[i];
        if (c == '-' || c == '*' || c == '+' || c == '.' || c == ')') {
            ++i;
        } else if (c >= '0' && c <= '9') {
            int nd = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9' && nd < 3) { ++i; ++nd; }
            if (i < s.size() && (s[i] == '.' || s[i] == ')')) ++i;
        } else {
            return false;
        }
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        return i == s.size();
    }

    static bool may_overlap_tool_tag(std::string_view s) {
        if (s.empty()) return false;
        if (s.find('<') != std::string_view::npos) return true;
        const unsigned char c0 = (unsigned char) s[0];
        if (c0 != '/' && c0 != 't' && c0 != 'o' && c0 != 'l' &&
            c0 != '_' && c0 != 'c' && c0 != 'a' && c0 != '>')
            return false;
        static constexpr std::string_view kTails[2] = { "tool_call>", "/tool_call>" };
        for (std::string_view tail : kTails) {
            for (size_t off = 0; off < tail.size(); ++off) {
                const std::string_view suf = tail.substr(off);
                if (s.size() <= suf.size()) {
                    if (suf.starts_with(s)) return true;
                } else {
                    if (s.starts_with(suf)) return true;
                }
            }
        }
        return false;
    }

    template <typename PieceFn>
    static std::shared_ptr<CastFenceVocab> build(int32_t n_vocab, PieceFn&& piece_fn,
                                                 std::vector<int32_t> open_seq = {},
                                                 std::vector<int32_t> close_seq = {}) {
        auto v = std::make_shared<CastFenceVocab>();
        if (n_vocab <= 0) return v;
        v->flags.assign((size_t) n_vocab, 0);
        v->piece_off.assign((size_t) n_vocab + 1, 0);
        const int32_t single_open  = (open_seq.size()  == 1) ? open_seq[0]  : -1;
        const int32_t single_close = (close_seq.size() == 1) ? close_seq[0] : -1;
        v->match_tool_open_text  = (single_open < 0);
        v->match_tool_close_text = (single_close < 0);
        const bool need_tool_text = v->match_tool_open_text || v->match_tool_close_text;

        for (int32_t id = 0; id < n_vocab; ++id) {
            v->piece_off[(size_t) id] = (uint32_t) v->piece_blob.size();
            uint8_t fl = 0;
            if (id == single_open)  fl |= kToolOpen;
            if (id == single_close) fl |= kToolClose;
            const std::string s = piece_fn(id);
            if (s.empty()) {
                fl |= kEmpty;
            } else {
                bool has_nl = false, has_fc = false;
                for (unsigned char c : s) {
                    if (c == '\n' || c == '\r') has_nl = true;
                    else if (c == '`' || c == '~') has_fc = true;
                }
                if (has_nl) fl |= kHasNewline;
                if (has_fc) fl |= kHasFenceChar;
                if (need_tool_text && may_overlap_tool_tag(s)) fl |= kHasToolText;
                if (!has_nl && !has_fc && is_line_prefix(s)) fl |= kLinePrefix;
                if (fl & kStorePiece) v->piece_blob.append(s);
            }
            v->flags[(size_t) id] = fl;
        }
        v->piece_off[(size_t) n_vocab] = (uint32_t) v->piece_blob.size();
        return v;
    }

    std::string_view piece(int32_t id) const {
        if (id < 0 || (size_t) id >= flags.size()) return {};
        const uint32_t a = piece_off[(size_t) id];
        const uint32_t b = piece_off[(size_t) id + 1];
        return std::string_view(piece_blob.data() + a, (size_t)(b - a));
    }
};

/* Lightweight, stateless-across-steps CommonMark backtick/tilde code-fence + <tool_call> automaton.
 * Recomputed from committed `Request::output` on each step (no speculative rollback state desync;
 * non-tree steps are exact and device-ahead / tree steps fall back safely to committed state). */
struct CastFenceState {
    bool    in_code_fence        = false;
    bool    opening_line         = false;
    bool    opening_info_started = false;
    char    fence_char           = 0;     /* '`' or '~' when in_code_fence */
    int     open_fence_len       = 0;
    int     open_bq_depth        = 0;     /* '>' blockquote depth of opening fence */
    int     open_indent_col      = 0;     /* column of opening fence's first fence char */
    bool    at_line_start        = true;
    int     cur_bq_depth         = 0;     /* '>' count on current line while at_line_start */
    int     cur_indent_col       = 0;     /* column on current line while at_line_start */
    uint8_t line_pfx_st          = 0;     /* 0=ws/'>', 1=digits, 2=list delim needs ws, 3=list pfx ready */
    uint8_t line_digits          = 0;     /* 0..3 digits in ordered list prefix */
    char    line_fence_ch        = 0;     /* '`' or '~' being accumulated at line start */
    int     line_fence_run       = 0;
    bool    closing_cand         = false;
    bool    closing_ws           = false;
    int     inline_bt_len        = 0;     /* >0 inside single-line inline `code` span */
    int     inline_bt_run        = 0;     /* contiguous mid-line '`' run */
    bool    prev_was_cr          = false; /* coalesces '\r\n' into one line ending */
    bool    in_tool_xml          = false;
    uint8_t tool_open_pos        = 0;     /* byte progress in "<tool_call>" */
    uint8_t tool_close_pos       = 0;     /* byte progress in "</tool_call>" */

    bool suspended() const { return in_code_fence || in_tool_xml; }

    static int advance_col(int col, unsigned char ch) {
        return (ch == '\t') ? (col + (4 - (col & 3))) : (col + 1);
    }

    void on_newline() {
        if (in_code_fence && !opening_line && closing_cand) {
            in_code_fence = false;
            fence_char = 0;
            open_fence_len = 0;
            open_bq_depth = 0;
            open_indent_col = 0;
        }
        opening_line = false;
        opening_info_started = false;
        at_line_start = true;
        cur_bq_depth = 0;
        cur_indent_col = 0;
        line_pfx_st = 0;
        line_digits = 0;
        line_fence_ch = 0;
        line_fence_run = 0;
        closing_cand = false;
        closing_ws = false;
        inline_bt_len = 0;
        inline_bt_run = 0;
        tool_open_pos = 0;
    }

    void reset_after_tool_close() {
        in_tool_xml = false;
        tool_open_pos = 0;
        tool_close_pos = 0;
        at_line_start = false;
        cur_bq_depth = 0;
        cur_indent_col = 0;
        line_pfx_st = 0;
        line_digits = 0;
        line_fence_ch = 0;
        line_fence_run = 0;
        closing_cand = false;
        closing_ws = false;
        inline_bt_len = 0;
        inline_bt_run = 0;
        prev_was_cr = false;
    }

    void feed_char(unsigned char ch, bool match_open_text = false, bool match_close_text = false) {
        if (in_tool_xml) {
            /* Strictly isolated from markdown fence state while inside <tool_call>...</tool_call>. */
            if (match_close_text) {
                static constexpr std::string_view kCloseTag = "</tool_call>";
                if (ch == (unsigned char) kCloseTag[tool_close_pos]) {
                    ++tool_close_pos;
                    if (tool_close_pos == kCloseTag.size()) reset_after_tool_close();
                } else {
                    tool_close_pos = (ch == '<') ? 1 : 0;
                }
            }
            return;
        }
        if (ch == '\n') {
            if (prev_was_cr) { prev_was_cr = false; return; }
            on_newline();
            return;
        }
        if (ch == '\r') {
            prev_was_cr = true;
            on_newline();
            return;
        }
        prev_was_cr = false;

        if (!in_code_fence) {
            if (at_line_start) {
                if (line_fence_run == 0) {
                    if (line_pfx_st == 0) {
                        if (ch == ' ' || ch == '\t') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            return;
                        }
                        if (ch == '>') {
                            ++cur_bq_depth;
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            return;
                        }
                        if (ch == '`' || ch == '~') {
                            line_fence_ch = (char) ch;
                            line_fence_run = 1;
                            return;
                        }
                        if (ch == '-' || ch == '*' || ch == '+') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 2;
                            return;
                        }
                        if (ch >= '0' && ch <= '9') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 1;
                            line_digits = 1;
                            return;
                        }
                        at_line_start = false;
                    } else if (line_pfx_st == 1) {
                        if (ch >= '0' && ch <= '9' && line_digits < 3) {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            ++line_digits;
                            return;
                        }
                        if (ch == '.' || ch == ')') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 2;
                            return;
                        }
                        at_line_start = false;
                    } else if (line_pfx_st == 2) {
                        if (ch == ' ' || ch == '\t') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 3;
                            return;
                        }
                        at_line_start = false;
                    } else { /* line_pfx_st == 3: after list marker + space */
                        if (ch == ' ' || ch == '\t') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            return;
                        }
                        if (ch == '`' || ch == '~') {
                            line_fence_ch = (char) ch;
                            line_fence_run = 1;
                            return;
                        }
                        at_line_start = false;
                    }
                    line_pfx_st = 0;
                    line_digits = 0;
                } else {
                    if ((char) ch == line_fence_ch) {
                        ++line_fence_run;
                        if (line_fence_run >= 3) {
                            in_code_fence = true;
                            fence_char = line_fence_ch;
                            open_fence_len = line_fence_run;
                            open_bq_depth = cur_bq_depth;
                            open_indent_col = cur_indent_col;
                            opening_line = true;
                            opening_info_started = false;
                            at_line_start = false;
                            line_pfx_st = 0;
                            line_digits = 0;
                            inline_bt_len = 0;
                            inline_bt_run = 0;
                            tool_open_pos = 0;
                        }
                        return;
                    }
                    /* 1..2 backticks at line start followed by non-backtick -> inline code span. */
                    if (line_fence_ch == '`') inline_bt_len = line_fence_run;
                    at_line_start = false;
                    line_pfx_st = 0;
                    line_digits = 0;
                    line_fence_ch = 0;
                    line_fence_run = 0;
                }
            }
            /* Mid-line prose: track single-line inline backtick spans & optional text <tool_call>. */
            if (ch == '`') {
                ++inline_bt_run;
                tool_open_pos = 0;
                return;
            }
            if (inline_bt_run > 0) {
                if (inline_bt_len == 0) inline_bt_len = inline_bt_run;
                else if (inline_bt_run == inline_bt_len) inline_bt_len = 0;
                inline_bt_run = 0;
            }
            if (match_open_text && inline_bt_len == 0) {
                static constexpr std::string_view kOpenTag = "<tool_call>";
                if (ch == (unsigned char) kOpenTag[tool_open_pos]) {
                    ++tool_open_pos;
                    if (tool_open_pos == kOpenTag.size()) {
                        in_tool_xml = true;
                        tool_open_pos = 0;
                        tool_close_pos = 0;
                    }
                } else {
                    tool_open_pos = (ch == '<') ? 1 : 0;
                }
            }
            return;
        }

        /* Inside an open code fence */
        if (opening_line) {
            if ((char) ch == fence_char && !opening_info_started) {
                ++open_fence_len;
            } else if (fence_char == '`' && ch == '`' && opening_info_started) {
                /* CommonMark §4.5: backticks are forbidden in the info string of a backtick code
                 * fence (e.g. "```foo``` is inline code"), so cancel the fence cleanly. */
                const int prev_bt = open_fence_len;
                in_code_fence = false;
                fence_char = 0;
                opening_line = false;
                opening_info_started = false;
                open_fence_len = 0;
                open_bq_depth = 0;
                open_indent_col = 0;
                at_line_start = false;
                line_pfx_st = 0;
                line_digits = 0;
                line_fence_ch = 0;
                line_fence_run = 0;
                closing_cand = false;
                closing_ws = false;
                inline_bt_len = prev_bt;
                inline_bt_run = 1;
            } else {
                opening_info_started = true;
            }
            return;
        }
        if (at_line_start) {
            if (line_fence_run == 0 && (ch == ' ' || ch == '\t')) {
                cur_indent_col = advance_col(cur_indent_col, ch);
            } else if (line_fence_run == 0 && ch == '>') {
                ++cur_bq_depth;
                cur_indent_col = advance_col(cur_indent_col, ch);
            } else if ((char) ch == fence_char && !closing_cand) {
                /* CommonMark §4.5 container-depth & indent rule: a closing fence must match the
                 * opener's '>' blockquote depth and be indented at most open_indent_col + 3 so
                 * indented docstring fences or quoted fences inside code blocks never invert state. */
                if (line_fence_run == 0 &&
                    (cur_bq_depth != open_bq_depth || cur_indent_col > open_indent_col + 3)) {
                    at_line_start = false;
                    closing_cand = false;
                    closing_ws = false;
                    line_fence_run = 0;
                } else {
                    ++line_fence_run;
                    if (line_fence_run >= open_fence_len) closing_cand = true;
                }
            } else if ((char) ch == fence_char && closing_cand && !closing_ws) {
                /* Extra contiguous fence chars on a closing line are allowed (e.g. ```` closes ```). */
                ++line_fence_run;
            } else if (closing_cand && (ch == ' ' || ch == '\t')) {
                /* Arbitrary trailing spaces/tabs on closing fence line are allowed by CommonMark. */
                closing_ws = true;
            } else {
                at_line_start = false;
                closing_cand = false;
                closing_ws = false;
                line_fence_run = 0;
            }
        }
    }

    void feed_text(std::string_view sv, bool match_open_text = true, bool match_close_text = true) {
        for (unsigned char c : sv) feed_char(c, match_open_text, match_close_text);
    }

    void feed_token(int32_t tok, const CastFenceVocab& v) {
        if (tok < 0 || (size_t) tok >= v.flags.size()) return;
        const uint8_t fl = v.flags[(size_t) tok];
        if (fl & CastFenceVocab::kToolOpen) {
            if (!in_code_fence && !in_tool_xml) {
                /* Settle any pending backtick run first so inline mentions like `` `<tool_call>` ``
                 * on single-token-tool models (Qwen) never falsely latch in_tool_xml! */
                prev_was_cr = false;
                if (at_line_start && line_fence_run > 0 && line_fence_ch == '`') {
                    inline_bt_len = line_fence_run;
                } else if (inline_bt_run > 0) {
                    if (inline_bt_len == 0) inline_bt_len = inline_bt_run;
                    else if (inline_bt_run == inline_bt_len) inline_bt_len = 0;
                    inline_bt_run = 0;
                }
                at_line_start = false;
                line_pfx_st = 0;
                line_digits = 0;
                line_fence_ch = 0;
                line_fence_run = 0;
                if (inline_bt_len == 0) {
                    in_tool_xml = true;
                    tool_open_pos = 0;
                    tool_close_pos = 0;
                }
            }
            return;
        }
        if (fl & CastFenceVocab::kToolClose) {
            if (in_tool_xml) reset_after_tool_close();
            return;
        }
        if (fl & CastFenceVocab::kEmpty) return;

        const bool need_scan =
            (fl & CastFenceVocab::kAlwaysScan) != 0 ||
            ((fl & CastFenceVocab::kLinePrefix) != 0 && !in_tool_xml && (at_line_start || closing_cand));
        if (need_scan) {
            const std::string_view sv = v.piece(tok);
            for (unsigned char c : sv)
                feed_char(c, v.match_tool_open_text, v.match_tool_close_text);
        } else if (in_tool_xml) {
            tool_close_pos = 0;
        } else {
            /* Fast path (>95% of vocab): non-empty token with no newline, no backtick/tilde, no
             * tool-tag overlap, and (if kLinePrefix) neither at_line_start nor closing_cand. */
            prev_was_cr = false;
            tool_open_pos = 0;
            if (in_code_fence && opening_line) {
                opening_info_started = true;
            } else {
                if (!in_code_fence) {
                    if (at_line_start && line_fence_run > 0 && line_fence_ch == '`') {
                        inline_bt_len = line_fence_run;
                    } else if (inline_bt_run > 0) {
                        if (inline_bt_len == 0) inline_bt_len = inline_bt_run;
                        else if (inline_bt_run == inline_bt_len) inline_bt_len = 0;
                        inline_bt_run = 0;
                    }
                }
                at_line_start = false;
                line_pfx_st = 0;
                line_digits = 0;
                line_fence_ch = 0;
                line_fence_run = 0;
                closing_cand = false;
                closing_ws = false;
            }
        }
    }
};

/* Per-engine CAST auto-routing runtime config (owned by Engine/BatchBuilder so multiple loaded
 * models never clobber each other's routing parameters or trace slots). */
struct CastRuntimeConfig {
    int64_t think_after            = 24;
    int64_t think_ramp_start       = 24;
    int64_t think_ramp_end         = 24;
    float   prefill_out_boost      = 1.0f;
    int32_t prefill_suffix_k       = 0;
    bool    reroute_on_think_close = false;
    bool    per_token_route        = false;
    int32_t post_tool_token        = -1;
    bool    report_route_to_sink   = false;  /* publish prefill route to Request::sink for route-coupled TTC */
    bool    route_sampling         = false;  /* OMNI-ONLY: readback prefill route to apply HATS per-route sampling */
#ifdef RAD_OMNI_ONLY
    bool    track_state_edit_route = false;  /* OMNI-ONLY: readback prefill route for --state-edit-route-gate on */
#endif
    bool    track_loop_base_route  = false;  /* OMNI-ONLY: readback prefill route so Stage-1 loop steer can restore */
    bool    suppress_steer_on_tools = false; /* opt-in Guard 1: bypass CAST steer when Request::cast_suppress_steer */
    bool    suspend_in_code_fences  = false; /* opt-in Guard 2: suspend OUTPUT steering inside code fences / <tool_call> */
    std::shared_ptr<const CastFenceVocab> fence_vocab;
    /* Opt-in --cognitive-softshield committed per-card shield factors [0, 1] & owning seq ids
     * (non-owning pointers into Engine's fixed arrays; null when OFF => 0% overhead). */
    const float*    softshield_by_card  = nullptr;
    const uint64_t* softshield_card_seq = nullptr;
    /* OMNI-ONLY: Thinking-Only Soft Loop Breaker Stage-1 brevity-expert steering phase override
     * per card (`0 = inactive`, `2 = THINK_EARLY`, `3 = THINK_LATE`; null when OFF => 0 overhead). */
    const int32_t*  think_loop_steer_phase_by_card = nullptr;
    const uint64_t* think_loop_steer_seq_by_card   = nullptr;
    /* HATS Phase 2: opt-in 4-bit turn-context route masks & factorized dual-slot OUTPUT_ROUTE
     * persistence (all false/null by default -> 100% bit-exact legacy d_cast_on_rows!). */
    bool                             has_route_ctx_masks     = false;
    bool                             factorized_output_route = false;
    CastOutRouteCache*               out_route_cache         = nullptr; /* step-thread owned LRU */
    uint64_t*                        out_route_valid_seq     = nullptr; /* [256] owning seq per card */
    std::vector<CastOutRouteSeed>*   out_route_seeds         = nullptr; /* per-step pending seeds */
    ReasoningSpan explicit_reasoning{};     /* explicit bundle-level <think>/<\/think> override (beats req span) */
    ReasoningSpan default_reasoning{};      /* auto-resolved <think>/<\/think> fallback for multi-token BPE models */

    void sanitize() {
        think_after = std::max<int64_t>(0, think_after);
        think_ramp_start = std::max<int64_t>(0, think_ramp_start);
        think_ramp_end = std::max<int64_t>(think_ramp_start, think_ramp_end);
        if (!std::isfinite(prefill_out_boost) || prefill_out_boost <= 0.0f)
            prefill_out_boost = 1.0f;
        prefill_suffix_k = std::clamp<int32_t>(prefill_suffix_k, 0, 4096);
    }
};

/* One sequence's participation in one step. The scheduler fills these; the builder turns them
 * into device arrays. */
struct StepEntry {
    const Request* req = nullptr;
    uint64_t seq = 0;             /* the KV manager's key (the request id) */
    int32_t slot = -1;            /* the scheduler's slot for the request */
    int32_t card = -1;            /* the card's StepSlot index, [0, max_seqs): the sequence
                                   * identity in this batch (SchedReq::card) */
    int32_t n_tokens = 0;         /* query length this step */
    int32_t ctx_len = 0;          /* tokens computed before this step: the first token's position */
    int32_t n_spec = 0;           /* draft tokens included in n_tokens (decode only) */
    /* Tokens the previous step committed, one-based: its input token plus its accepted drafts.
     * gdn_conv_update reads its rolling window at `num_accepted - 1` and gdn_recurrent_update
     * takes the state the (num_accepted)th token left, so 1 is a plain decode step (also their
     * default when the operand is absent) and 0 is invalid. SchedReq::n_accepted counts drafts
     * only, one less. */
    int32_t n_accepted = 1;
    int32_t conv_cursor = 0;      /* read offset inside the rolling conv window (§10) */
    int32_t ckpt_tok = -1;        /* token index WITHIN this entry to snapshot at, or -1 */
    int32_t ckpt_slot = -1;
    /* Snapshot this entry resumes from, or -1. Set only on the first step after a prefix hit; the
     * adopted blocks cover attention only, so this is the sole carrier of the recurrent state. */
    int32_t ckpt_restore = -1;
    /* Preserved full-attention prefix KV boundary (tokens) and bitmask of adopted KV groups whose
     * slots in [ctx_len, attn_cached) skip KV-cache writes (slot_mapping = -1) during linear-only
     * replay between hybrid checkpoints, leaving shared CoW prefix blocks untouched. */
    int32_t  attn_cached = 0;
    uint64_t attn_cached_mask = 0;
    const int32_t* draft = nullptr;   /* the drafter's proposal, appended after the committed tail */
    int32_t n_draft = 0;
    /* A tree drafter's proposal (rad_drafter_tree): draft_parent[j] is the parent of draft[j] as a
     * node index (0 the anchor, j + 1 draft[j]). Null for a chain. Read only on a tree step
     * (StepPlan::spec_is_tree), where a null one is staged as the chain. */
    const int32_t* draft_parent = nullptr;
    /* First logits row, written into `out_ids`, that this entry reads, or -1 for the default
     * rule. The MTP history pass uses it to gather the 1 + n_spec trunk rows of a verifying
     * sequence; the DFlash2 query pass uses it to name the mask rows of its own block. Which
     * buffer out_ids indexes is up to the architecture block. */
    int32_t hidden_row = -1;
    /* Rows from `hidden_row`, or 0 for one per token. The MTP history pass uses 0; the DFlash2
     * query pass runs `block` tokens and uses block-1, starting one row in. */
    int32_t hidden_n = 0;
    /* This entry's last row is where draft round 1 continues from (RadBatch::draft_out_ids).
     * Set on a history-pass entry whose sequence drafts. */
    bool    draft_out = false;
    bool    is_prefill = false;
    bool    produces_token = false;   /* this entry's last token is the sequence's last */
    /* The drafts came from prompt lookup, not the declared drafter. They count toward reported
     * acceptance but not the adaptive window's estimate of the draft head (DraftController,
     * draft.h). */
    bool    ngram = false;
    /* The drafts are a SuffixDecoding proposal (--draft-suffix, suffix.h): a chain of the
     * sequence's own history, verified with no coupled row (Request::draft_suffix). Implies
     * `ngram`. */
    bool    suffix = false;
    /* The drafts are lossless GBNF forced-token jump-forward tokens (--grammar-jump-forward):
     * every token is the unique admissible token under the active grammar mask, verified as a
     * chain with no coupled state (Request::draft_grammar_jump). */
    bool    grammar_jump = false;
    /* Device row: the card overwrites its tokens, positions, rollback count and slots from the
     * StepSlot before the pass runs (advance.h); `ctx_len` is then only an upper bound for the
     * host-side ceilings. dev_tok/dev_out/dev_aux are advance.h's row descriptor: the verify
     * step's token row of the first verified position, the first sampled row (-1 for none), and
     * the mode's own number. A verify step's entries always carry them. */
    bool    dev = false;
    int32_t dev_tok = 0;
    int32_t dev_out = -1;
    int32_t dev_aux = 0;
};

/* Deferred CAST route publication event: stores sequence id rather than raw Request::sink*
 * so publication under Scheduler::mu_ cannot race request cancellation/retirement. */
struct CastRouteEvent {
    int32_t  card                 = -1;
    uint64_t req_id               = 0;
    bool     notify_sink          = false;
    bool     cache_output_route   = false;
    bool     log_route            = true;
    uint64_t last_user_hash       = 0;
    uint8_t  turn_ctx             = 0;
    bool     apply_route_sampling = false;
};

struct StepPlan {
    std::vector<StepEntry> e;
    int64_t n_tok = 0;
    int     phase = RAD_PHASE_DECODE;
    /* Passed to RadBatch::draft_pass. 0 is a trunk step, r > 0 runs only the draft head, r < 0
     * is a history pass. */
    int     draft_pass = 0;
    /* How far past its position a row reads its token. The MTP head pairs hidden state i with
     * the token at i + 1 (rad_block_mtp_q.h), so its passes use 1. Do not derive this from
     * `draft_pass`: DFlash2's query block embeds the token at its own position and uses 0. */
    int     tok_shift = 0;
    int     n_spec = 0;               /* the batch-wide speculative window */
    bool    spec_is_tree = false;     /* a tree drafter fills spec_parent; a chain leaves it null */
    /* Decode/prefill split, for a block that issues each half separately. Entries are sorted so
     * decode rows are sequences [0, n_seq_decode) and prefill chunks follow. */
    int64_t n_seq_decode = 0;
    int64_t n_tok_decode = 0;
    int32_t max_q_len = 0;
    int32_t max_ctx_len = 0;

    void reset() {
        e.clear();
        n_tok = 0; phase = RAD_PHASE_DECODE; draft_pass = 0; tok_shift = 0; n_spec = 0;
        spec_is_tree = false; max_q_len = 0; max_ctx_len = 0; n_seq_decode = 0; n_tok_decode = 0;
    }
};

/* ------------------------------------------------------------------ the builder */
class BatchBuilder {
public:
    /* One rank: the card its slab lives on, the stream its upload runs on, and the Program whose
     * arena derived buffers are copied into. */
    struct RankIO {
        int       device = 0;
        RadStream stream = nullptr;
        Program*  prog   = nullptr;
        /* This rank's KV pool base, for rebasing rank 0's map pointers when no per-rank views are
         * given (kvstream_step_view). */
        void*     kv_base = nullptr;
        /* Per group, this rank's stream view or null, owned by the engine. Each rank's view names its
         * own maps and its own mirror. Pointers rather than the manager, so a test that drives the
         * builder without a device does not link the manager. */
        const RadKVStream* const* kv_streams = nullptr;
    };

    /* `prog` is non-const because derived buffers are written into its arena, whose pointer lands
     * in BufferInfo::ptr after the buffer plan runs. */
    int  init(Program& prog, const Config& cfg, const ChunkGeometry& geo,
              const KVGeom& kvg, const std::vector<RankIO>& ranks);
    void fini();

    /* Bytes init() allocates on each rank's card (the step slab and, with an encoder, the media
     * regions), computed without allocating, for the VRAM budget. -1 if init() would refuse.
     * When `enc_rank0_only_peer` is true, encoder pixel/coord/cu staging is omitted (rank > 0
     * under rank-0-only TP encoder execution). */
    static int64_t device_bytes(Program& prog, const Config& cfg, const KVGeom& kvg,
                                bool enc_rank0_only_peer = false);

    /* Cause of a null return from build(): status == RAD_OK means the plan was empty (nothing to
     * do); status < 0 means staging failed. When seq != 0 the failure belongs to that single
     * request and the scheduler can close it and keep stepping the rest. */
    struct BuildFault {
        int         status = RAD_OK;
        uint64_t    seq    = 0;
        const char* why    = nullptr;
    };

    /* Build the batch for this step. The returned pointer stays valid for the next kOut - 1
     * calls and is shared by pointer across rank threads (spec §1). Null on an empty plan or
     * staging failure (distinguished by `fault`). */
    const RadBatch* build(const StepPlan& plan, const IKVManager& kv, int step,
                          BuildFault* fault = nullptr);

    /* The last build's batch for one rank: build()'s result with that rank's slab pointers. */
    const RadBatch* batch_for(int rank) const;
    /* Program::plugin_words as declared: the most words one request may carry. Admission checks
     * it -- the build stage refuses an over-cap sequence, and a refused build restages forever,
     * so a request admitted past the cap stalls every queue behind it. */
    int64_t plugin_words_cap() const { return pw_cap_; }
    /* Whether a checkpoint inside a lone prefill's chunk is handed to the plugin as
     * RadBatch::ckpt_cut (Scheduler::set_ckpt_inside). Off: ckpt_cut is always 0. */
    void set_ckpt_cut(bool on) { ckpt_cut_on_ = on; }
    /* Per-engine CAST auto-routing runtime parameters and optional trace slot queue. */
    void set_cast_config(const CastRuntimeConfig& cfg) {
        cast_cfg_ = cfg;
        cast_cfg_.sanitize();
        cast_route_events_.clear();
    }
    /* OMNI-ONLY: per-engine mounted npack v1 Universal Ring Bus runtime (nullable). */
    void set_npack_runtime(const NpackRuntime* rt) { npack_rt_ = rt; }
    std::vector<int32_t> take_cast_route_slots() {
        std::vector<int32_t> out;
        out.reserve(cast_route_events_.size());
        for (const CastRouteEvent& ev : cast_route_events_) out.push_back(ev.card);
        cast_route_events_.clear();
        return out;
    }
    std::vector<CastRouteEvent> take_cast_route_events() {
        std::vector<CastRouteEvent> out;
        out.swap(cast_route_events_);
        return out;
    }
    std::vector<int32_t> take_cond_proj_trace() {
        std::vector<int32_t> out;
        out.swap(cond_proj_trace_);
        return out;
    }

    /* The last build's slab and offsets on one rank, for the advance. The caller supplies mode,
     * round, slot state and inputs (advance.h). */
    AdvanceArgs advance_args(int rank) const;

    /* The sequences of `b`, a batch build() returned that is still valid (any rank's), in row
     * order; null for another batch (an encoder pass). What a streamed group's prefill stage
     * copies is read from their tables (kvstream/stage.h, "Volume"). */
    const std::vector<uint64_t>* step_seqs(const RadBatch* b) const;
    const std::vector<int32_t>*  step_seq_ctx(const RadBatch* b) const;
    /* Exact host-side identity flag for `b`'s out_ids (rad_batch_out_ids_identity). */
    bool out_ids_identity(const RadBatch* b) const;

    /* Longest sequence a batch can describe, in tokens, as sized into the block-table rows at
     * init. A position at or past it cannot be addressed. */
    int64_t max_ctx() const { return max_ctx_; }

    /* Rank-0-only encoder execution (TP > 1 replicated encoder towers): skip allocating and
     * uploading encoder pixel/coord/cu staging on ranks 1..TP-1. Call before init(). */
    void set_enc_rank0_only(bool on) { enc_rank0_only_ = on; }

    /* An encoder pass (RadBatch::enc): patches of whole segments of one or more media items,
     * staged into rank 0 (when `rank0_only` is true) or every rank's encoder input. Returns rank
     * 0's batch like build(); batch_for() serves the rest. The caller must synchronise every
     * participating rank's stream before the next encoder build. */
    struct EncoderPart {
        const mm::Item* item = nullptr;
        int32_t         seg0 = 0, n_seg = 0;
    };
    /* Maps a media item's kind to its single RAD_MM_* modality bit. */
    static uint32_t encoder_part_modality(mm::Kind kind);
    /* `enc` is the encoder the pass runs: its patch width, pass size, merge, and declared
     * modalities bound the parts. RadBatch::enc is set to the actual modality bitmask of `parts`
     * in this pass (validated against enc.modalities), never blindly to enc.modalities, so
     * multi-modality encoders (e.g. compressed-video towers declaring IMAGE|VIDEO) know whether
     * the pass carries images or video. */
    const RadBatch* build_encoder(const std::vector<EncoderPart>& parts, int step,
                                  const RadEncoderDecl& enc, bool rank0_only = false);

private:
    struct Group {
        rad_kvgroup g = 0;
        int64_t     block_size = 0;
        int64_t     max_blocks = 0;
        int32_t*    h_slot = nullptr;  int32_t* d_slot = nullptr;
        /* The group's block tables on the card: max_seqs rows of this build's pitch, `bt_fix`
         * int32 into the table region. No host twin; a build stages only what changed. */
        int64_t     bt_fix = 0;
        int32_t*    d_bt   = nullptr;
        int32_t*    h_used = nullptr;  int32_t* d_used = nullptr;
        int32_t*    h_sidx = nullptr;  int32_t* d_sidx = nullptr;
        int64_t     sidx_pitch = 1;    /* columns per sequence in h_sidx/d_sidx */
    };

    /* Layout of a build: every array at the same offset on the card and in host staging, so one
     * copy moves a whole build.
     *
     * The device slab is one per rank and never double buffered: uploads and the kernels reading
     * them share the rank's compute stream, so stream order protects it. The host side is read
     * when the stream reaches the upload, possibly several passes later, so it comes from a ring
     * (see Ring). `h_*` are re-carved for every build at its ring position; `d_*` are rank 0's
     * slab and never move. */
    struct Set {
        int64_t host_bytes = 0, dev_bytes = 0;
        /* Everything below `bt_base` is uploaded whole every build. Past it, the card holds every
         * group's block tables at fixed places, while the host span holds the payload (changed
         * table entries, packed) followed by the ranges saying where each run lands (see
         * BtMirror). `dev_bytes` is the allocation, sized for every group's largest table. */
        int32_t* bt_h0 = nullptr;  int32_t* bt_d0 = nullptr;
        int64_t  bt_base = 0;
        /* One device slab per rank, required for correctness: a single slab on rank 0 would leave
         * other ranks' reads unordered against rank 0's copies. Per rank, each upload is a
         * same-stream dependency and the metadata sits on the card that reads it. The carve is
         * identical on every rank, so d_* below are rank 0's pointers and the offset basis for
         * the rest. */
        std::vector<void*> dev;

        int32_t *h_tok = nullptr, *h_pos = nullptr, *h_cu = nullptr, *h_sid = nullptr;
        int32_t *h_q = nullptr, *h_ctx = nullptr, *h_acc = nullptr, *h_parent = nullptr;
        int32_t *h_cktok = nullptr, *h_ckslot = nullptr;
        int32_t *h_ckcu = nullptr, *d_ckcu = nullptr;   /* [3] RadBatch::ckpt_cu */
        int32_t *h_out = nullptr;      /* [n_out] which of this step's tokens want logits */
        int32_t *h_dout = nullptr;     /* [n_draft_out] a history pass's round-1 rows */
        int32_t *d_tok = nullptr, *d_pos = nullptr, *d_cu = nullptr, *d_sid = nullptr;
        int32_t *d_q = nullptr, *d_ctx = nullptr, *d_acc = nullptr, *d_parent = nullptr;
        int32_t *d_cktok = nullptr, *d_ckslot = nullptr;
        int32_t *d_out = nullptr;
        int32_t *d_dout = nullptr;
        /* The advance's inputs (advance.h): [4][max_seqs] row descriptors, [groups][max_seqs]
         * first positions, and one AdvGroup a group. */
        int32_t  *h_rows = nullptr, *d_rows = nullptr;
        int32_t  *h_first = nullptr, *d_first = nullptr;
        AdvGroup *h_grp = nullptr, *d_grp = nullptr;
        /* [max_seqs] per-sequence runtime-window data for the advance: the block-aligned first
         * ring position and the block table's length in blocks, 0 when the sequence has no
         * runtime window (advance.h). Per sequence because each prompt has its own floor. */
        int32_t  *h_rpos = nullptr, *d_rpos = nullptr;
        int32_t  *h_tlen = nullptr, *d_tlen = nullptr;
        /* [max_seqs] a block drafter's query pass: each row's last committed row in the context
         * pass just run (RadBatch::anchor_rows), written on the card by ADV_BLOCK. */
        int32_t  *h_arow = nullptr, *d_arow = nullptr;

        char*      h_derived = nullptr;   /* derivation staging, byte-addressed */
        /* [3][n_tok] rotary positions and [n_tok] encoder-row targets (RadBatch::rope_pos,
         * mm_rows): carved only when the program declared an encoder, empty otherwise. */
        int32_t   *h_rope = nullptr, *d_rope = nullptr;
        int32_t   *h_mmrow = nullptr, *d_mmrow = nullptr;
        /* [max_tok] i32: 1 inside a typed media span (RadBatch::vl_mask), mm_off only. */
        int32_t   *h_vl = nullptr, *d_vl = nullptr;
        /* [4][max_tok] the runs read both ways (RadBatch::n_bidi): their key counts (the one plane
         * the device reads), first rows, rows and sequences; carved only when the program's
         * encoder asks for them (RadEncoderDecl::bidirectional). */
        int32_t   *h_bidi = nullptr, *d_bidi = nullptr;
        /* [n_tok] each row's runtime LoRA adapter slot (RadBatch::lora_slot): carved only when the
         * engine serves adapters, empty otherwise. */
        int32_t   *h_lora = nullptr, *d_lora = nullptr;
        /* [max_seqs * plugin_words] and [max_seqs + 1]: each sequence's words for the plugin
         * (RadBatch::plugin_words), carved only when the program declared a bound. */
        int32_t   *h_pw = nullptr, *d_pw = nullptr;
        int32_t   *h_pwcu = nullptr, *d_pwcu = nullptr;
        /* [n_kv_groups][max_seqs]: every conv group's state slot per sequence (see init()). */
        int32_t*   h_convslot = nullptr;

        std::vector<Group>           groups;
    };

    /* Host staging ring. A build takes one contiguous span for what it uploads (the fixed prefix
     * and its block-table payload), fills it, and records an event per rank behind the upload. A
     * span is reusable once every rank's upload has run; `reserve` waits for that only when the
     * ring is full. */
    struct Flight {
        int64_t begin = 0, end = 0;
        int     ev = -1;               /* row of ev_ holding one event per rank */
    };
    static constexpr int kFlights = 64;
    /* Worst-case builds the staging ring holds (see alloc_set). Must stay below kFlights. */
    static constexpr int kRingBuilds = 16;
    struct Ring {
        char*   host = nullptr;
        int64_t bytes = 0;
        int64_t head = 0;              /* where the next span starts */
        Flight  fifo[kFlights];        /* live flights, oldest at `first`, `live` of them */
        int     first = 0, live = 0;
    };

    /* A build's ABI views and batch, one per rank (they differ only in device pointers). kOut of
     * them, because a step's batch is still read after its draft passes and the next step have
     * been built. */
    static constexpr int kOut = RAD_SCHED_MAX_SPEC + 4;
    struct Out {
        std::vector<std::vector<RadKVGroupBatch>> kv;
        /* Per rank and group, the RadKVStream a batch names: each rank's own copy, outside the slab. */
        std::vector<std::vector<RadKVStream>>     stream;
        std::vector<RadBatch>                     batch;
        std::vector<int32_t>                      kv_used_max_h;
        /* The build's sequences in row order (step_seqs); none for an encoder pass. */
        std::vector<uint64_t>                     seqs;
        std::vector<int32_t>                      seq_ctx;
        bool                                      has_seqs = false;
        bool                                      out_ids_identity = false;
    };

    struct Derived {
        rad_buf     handle = 0;
        /* Conv group this derivation is about, or -1. From RadBufDecl::kv, or the only conv
         * group when the plugin left it 0 and there is exactly one. */
        int32_t     conv_grp = -1;
        const char* name = nullptr;
        int         fn_index = -1;
        int64_t     off = 0;            /* byte offset into a set's derived region */
        int64_t     capacity = 0;       /* elements */
        int64_t     produced = 0;
        BufferInfo* buf = nullptr;
    };

    Program*      prog_ = nullptr;
    Config        cfg_{};
    ChunkGeometry geo_{};
    KVGeom        kvgeom_{};
    std::vector<RankIO> ranks_;

    int64_t max_tok_ = 0, max_seqs_ = 0, max_ctx_ = 0;
    /* Per KV group, 0 for a non-conv group. This and `h_convslot` only feed DeriveInput for the
     * `conv_state_index` derivation, which no plugin calls at present; conv kernels read
     * RadKVGroupBatch::state_index instead. Kept per group so the derivation is correct with more
     * than one conv group. */
    std::vector<int32_t> conv_window_;
    int32_t conv_group_ = -1;    /* the conv group when there is exactly one, else -1 */
    int32_t n_conv_ = 0;

    Set  set_;
    Ring ring_;
    /* [flight][rank]: the events a flight records behind its uploads, reused as flights retire. */
    std::vector<std::vector<RadEvent>> ev_;
    std::vector<int>                   ev_free_;
    Out  out_[kOut];
    int  out_next_ = 0;
    int  out_last_ = -1;    /* the Out build() just filled */
    /* Per group, this build's block-table pitch: sized before the span is reserved. */
    std::vector<int64_t> pitch_;

    /* What every rank's slab holds in its block-table region, so a build stages only what changed.
     * At long context a table is thousands of entries per group, too many to restage every build.
     * The slab outlives the build and uploads land in build order, so it holds the last build's
     * rows. A row still holding the same sequence at the same pitch is restaged from the first
     * entry the manager changed (take_table_changes) to the end of what it or the card holds; any
     * other row is restaged whole.
     *
     * `len[i]` is how many entries of row i are the table of `seq[i]`; the rest of the row is -1.
     * -1 in `len` means unknown. A sequence is current in at most one row, because its change marks
     * are consumed where it is written; a copy left in another row becomes unknown. A pitch change,
     * or a build that fails after taking marks, makes every row unknown. */
    struct BtMirror {
        int64_t pitch = -1;
        std::vector<uint64_t> seq;
        std::vector<int64_t>  len;
    };
    std::vector<BtMirror> bt_mirror_;
    /* This build's upload ranges, host-side, until build() writes them behind the payload. */
    std::vector<RadCopyRange> ranges_;
    /* Deferred covered-ring KV gate transitions: applied only after all rank uploads + derivations
     * succeed in build(), preventing premature mutation on build failure. */
    struct PendingCov {
        int32_t group = 0;
        bool    reset_ident = false;
        bool    set_gate = false;
        bool    gate_val = false;
        bool    note_past = false;
        int     past_slot = 0;
        bool    past_val = false;
    };
    std::vector<PendingCov> pending_cov_;
    std::vector<uint8_t>    cov_seen_;
    int64_t pay_words_ = 0;   /* payload build_groups wrote, in int32 words */
    void forget_tables();
    int64_t last_n_seq_ = 0;
    bool    last_tree_  = false;   /* the last build staged spec_parent (advance_args' parent_off) */

    int64_t               derived_bytes_ = 0;
    std::vector<Derived>  derived_;
    CastRuntimeConfig           cast_cfg_{};
    std::vector<CastRouteEvent> cast_route_events_;
    std::vector<int32_t>        cond_proj_trace_;
    const NpackRuntime*         npack_rt_ = nullptr;

    /* Media staging, allocated only when the program declares an encoder (mm_on_).
     *
     * Encoder rows are kept out of the slab, whose prefix is uploaded every build; max_tok
     * embedding rows would be megabytes per decode step. Each rank has its own device region,
     * filled only by a build that carries rows: rank 0 from pinned staging, the others with zeros
     * (see RadBatch::mm_embd). The staging is refilled only after its last upload has run
     * (`mm_ev_`). */
    bool                   mm_on_ = false;
    bool                   enc_rank0_only_ = false;
    bool                   bidi_on_ = false;   /* RadEncoderDecl::bidirectional */
    bool                   ckpt_cut_on_ = false;   /* set_ckpt_cut */
    /* The engine serves runtime LoRA adapters (Config::lora): the batch carries each row's slot. */
    bool                   lora_on_ = false;
    /* The trunk's window group (RAD_KV_WINDOW, not a drafter's), -1 for none: a run read both ways
     * is attended on sliding layers, over this group's block table, so RadBatch::bidi_used counts
     * from that table's first position (build()). */
    int32_t                bidi_grp_ = -1;
    /* Program::plugin_words: the words a sequence may carry, 0 for none. */
    int64_t                pw_cap_ = 0;
    int64_t                n_embd_ = 0;
    std::vector<void*>     mm_dev_;
    uint16_t*              mm_host_ = nullptr;
    int32_t                mm_aux_count_ = 0;
    std::vector<RadEvent>  mm_ev_; /* every rank reading auxiliary host staging */
    bool                   mm_ev_live_ = false;
    /* Encoder inputs: patches, their coordinates and segment boundaries, sized for the largest
     * declared pass (encoder passes run one at a time and share it). One copy per rank. */
    int64_t                enc_patches_ = 0, enc_pix_elems_ = 0, enc_segs_ = 0;
    std::vector<void*>     enc_pix_dev_, enc_coord_dev_, enc_cu_dev_;
    uint16_t*              enc_pix_host_ = nullptr;
    int32_t*               enc_coord_host_ = nullptr;
    int32_t*               enc_cu_host_ = nullptr;
    std::vector<int32_t>   enc_coord_tmp_;   /* one item's coordinates; kept for its capacity */
    /* The pass's per-segment grid, host side (RadBatch::enc_seg_h/w). Filled by build_encoder and
     * valid until the next build, like the staged coordinates. */
    std::vector<int32_t>   enc_seg_h_host_, enc_seg_w_host_;
    int64_t                last_n_tok_ = 0;
    struct MediaBytes { int64_t mm = 0, pix = 0, crd = 0, cu = 0; };
    MediaBytes media_bytes();   /* the four per-rank device regions alloc_media reserves */
    int  alloc_media();
    void free_media();
    /* Stage the encoder rows of one entry's media tokens, starting at row `n_rows`. Returns how
     * many it added, or negative on error. */
    int64_t stage_mm_rows(const StepEntry& e, int64_t k, int64_t shift, int64_t n_rows,
                          int32_t* rows, int32_t* vl, int64_t* vl_rows);

    /* Derive the members init() needs from the program and config, without allocating. */
    int  layout(Program& prog, const Config& cfg);
    /* Fill the set's groups and sizes (dev_bytes, host_bytes) without reserving anything. */
    void size_set(Set& s, const std::vector<KVGroupInfo>& groups);
    int  alloc_set(Set& s, const std::vector<KVGroupInfo>& groups);
    void free_set(Set& s);
    /* Point every h_* at host staging based at `base`, and every d_* at rank 0's slab. */
    void carve(Set& s, char* base);
    /* Reserve `need` bytes of the ring, waiting for old uploads when it is full. */
    int  reserve(int64_t need, int64_t* off);
    int  run_derivations(const StepPlan& plan, Set& s, int64_t n_out, int32_t ckpt_cut);
    int  build_groups(const StepPlan& plan, const IKVManager& kv, Set& s, Out& o, int step,
                      uint64_t* bad_seq = nullptr);
};

}  /* namespace rad */
