/* core/think_loop_breaker.h -- OMNI-ONLY (DO NOT UPSTREAM):
 * Zero-Score-Loss Thinking-Only Soft Loop Breaker.
 *
 * Unlike legacy hard-abort `--loop-breaker` (which could fire on visible code/JSON/table output
 * and abort generation), this module:
 *   1. Runs STRICTLY inside the thinking phase (`<think>` for Qwen/Gemma, `[THINK]` for NemoChonk
 *      Tekken v15, and `to=self<|message|>` for Muse Glimmer 1.5 ATEM) — NEVER inspects or touches
 *      visible answer, code, JSON, or tool-call tokens.
 *   2. Uses a small fixed-size per-sequence ring buffer + O(1) Rabin-Karp span index + stack-only
 *      open-addressed 64-bit 4-gram set (ZERO heap allocations on the decode hot path, 0 B VRAM).
 *   3. Only activates after `loop_min_think_tokens` (default 1024) thinking tokens in the current
 *      turn's thinking block, using two high-precision detectors:
 *        - Detector 1 (Verbatim Long-Span Cycle): trailing block of length L in [min_span, 256]
 *          repeating >= min_repeats (default 3) non-overlapping times inside the 1024-token ring.
 *        - Detector 2 (Sustained Low-Novelty Window): distinct 4-grams over the most recent
 *          `loop_window` (default 512) thinking tokens < `loop_novelty_threshold * loop_window`
 *          (default 0.28 * 512 -> >72% recycled 4-grams).
 *   4. Applies Soft Two-Stage Escalation (NEVER hard-aborts generation):
 *        - Stage 1 (when `loop_steer_expert >= 0` && `loop_grace_tokens > 0`): activates the
 *          configured brevity steering expert for `loop_grace_tokens` while clearing the loop
 *          window; recovers cleanly if novelty returns without forcing exit.
 *        - Stage 2 (or immediate when `loop_steer_expert < 0`): lowers the sequence's dynamic
 *          `think_exit` trigger to `current_think_tokens` so existing smooth `think_exit` ramp &
 *          deterministic close (`</think>` / `[/THINK]` / `<|eom|>`) gracefully exits thinking.
 */
#pragma once

#include "cvec.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace rad {

enum class ThinkLoopStage : uint8_t {
    Idle        = 0, /* Monitoring inside thinking phase (no intervention active) */
    Stage1Steer = 1, /* Brevity steering expert active for loop_grace_tokens */
    Stage2Exit  = 2, /* Smooth think_exit armed at exit_trigger_think */
};

enum class ThinkLoopReason : uint8_t {
    None          = 0,
    VerbatimCycle = 1, /* Detector 1: verbatim block L in [min_span, 256] repeated >= min_repeats */
    LowNovelty    = 2, /* Detector 2: sustained low unique 4-gram ratio over loop_window */
};

inline const char* think_loop_reason_name(ThinkLoopReason r) {
    switch (r) {
        case ThinkLoopReason::None:          return "none";
        case ThinkLoopReason::VerbatimCycle: return "verbatim_cycle";
        case ThinkLoopReason::LowNovelty:    return "low_novelty";
    }
    return "none";
}

/* Edge-triggered telemetry/control event emitted from one committed thinking token (or on an
 * immediate transition out of thinking so inline ordering within multi-token commits is exact). */
struct ThinkLoopStepEvent {
    bool            triggered           = false; /* true when a loop is detected (Stage 1 or direct Stage 2) */
    bool            stage1_entered      = false;
    bool            stage1_recovered    = false;
    bool            stage2_entered      = false; /* true when Stage-2 smooth think_exit arms */
    bool            left_think          = false; /* true at exact token leaving thinking phase */
    ThinkLoopReason reason              = ThinkLoopReason::None;
    uint32_t        matched_span        = 0;
    uint32_t        matched_repeats     = 0;
    uint32_t        unique_4grams       = 0;
    uint32_t        novelty_window      = 0;
    int64_t         think_tokens        = 0;
    int32_t         active_steer_expert = -1;
};

/* Case-insensitive check for `reasoning_effort == "none" || "off"`. */
inline bool think_loop_effort_is_off(std::string_view effort) {
    if (effort.size() != 3u && effort.size() != 4u) return false;
    char buf[4];
    for (size_t i = 0; i < effort.size(); ++i) {
        buf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(effort[i])));
    }
    const std::string_view lo(buf, effort.size());
    return lo == "off" || lo == "none";
}

/* Resolve a CAST route index and thinking phase (`3 = THINK_LATE` preferred, else `2 = THINK_EARLY`)
 * that maps `expert_idx` in `cvec.cast_rmap`. Returns false if no CAST route maps `expert_idx`. */
inline bool think_loop_resolve_steer_route(const ControlVector& cvec, int32_t expert_idx,
                                           int32_t* out_route, int32_t* out_phase) {
    if (!cvec.has_cast() || expert_idx < 0 || !out_route || !out_phase) return false;
    const int n_routes = cvec.cast_n_routes;
    if ((int)cvec.cast_rmap.size() < n_routes * 3) return false;
    for (int r = 0; r < n_routes; ++r) {
        if (cvec.cast_rmap[(size_t)(r * 3 + 1)] == expert_idx) {
            *out_route = r;
            *out_phase = 3; /* THINK_LATE */
            return true;
        }
    }
    for (int r = 0; r < n_routes; ++r) {
        if (cvec.cast_rmap[(size_t)(r * 3 + 0)] == expert_idx) {
            *out_route = r;
            *out_phase = 2; /* THINK_EARLY */
            return true;
        }
    }
    return false;
}

/* Pure-CPU step-config resolver shared by Engine and unit tests.
 * Enforces:
 *   - `cvec_explicit_off` (`"control_vector": false`) -> 100% bypassed (disabled, zero drift).
 *   - `!think_loop_enabled` (including `-DRAD_OMNI_ONLY=OFF` or explicit `--hats-think-loop-exit off`)
 *     -> forces `cfg.loop_detect = false`.
 *   - Preserves `.hats` custom `think_open_*`/`think_close_*`/ramp/bias when `eff_cap > 0`
 *     combines with a `.hats` block that has `enabled == false, loop_detect == true`.
 *   - Bypasses Stage 1 (`loop_steer_expert = -1`, going directly to Stage 2 smooth `think_exit`)
 *     whenever CAST steering is unavailable/suppressed, Muse channel framing is active,
 *     `cast_per_token_route` is true, or no CAST route maps `loop_steer_expert`. */
struct ThinkLoopResolvedConfig {
    CastThinkExitConfig        cfg{};
    bool                       has_base = false;
    const CastThinkExitConfig* base_ptr = nullptr;
    const char*                bucket   = "default";
    bool                       bypassed = false;
};

inline ThinkLoopResolvedConfig think_loop_resolve_step_config(
    const ControlVector& cvec,
    bool use_cast,
    bool cvec_explicit_off,
    bool guard1_suppressed,
    bool is_muse,
    std::string_view reasoning_effort,
    uint8_t cast_turn_ctx,
    int32_t eff_cap,
    bool think_loop_enabled,
    bool cli_loop_flag_given,
    bool cli_loop_flag_val) {
    ThinkLoopResolvedConfig out{};
    if (cvec_explicit_off) {
        out.bypassed = true;
        return out;
    }

    if (use_cast && (cvec.has_think_exit() ||
                     (think_loop_enabled && (cvec.has_think_loop_detect() || cvec.has_cast())))) {
        const CastThinkExitConfig& base_cfg =
            cvec.think_exit_for_effort(std::string(reasoning_effort));
        if (base_cfg.enabled || (think_loop_enabled && (base_cfg.loop_detect || cli_loop_flag_given))) {
            out.base_ptr = &base_cfg;
            out.cfg      = base_cfg.resolved_for_turn_ctx(cast_turn_ctx, &out.bucket);
            out.has_base = base_cfg.enabled;
        }
    }

    if (eff_cap > 0) {
        if (out.has_base) {
            out.cfg = cast_think_exit_apply_effort_cap(out.cfg, eff_cap);
        } else if (out.base_ptr != nullptr) {
            out.cfg = cast_think_exit_enable_effort_on_base(out.cfg, eff_cap);
        } else {
            out.cfg = cast_think_exit_make_effort_only_config(eff_cap);
        }
    }

    if (!think_loop_enabled) {
        out.cfg.loop_detect = false;
    } else if (cli_loop_flag_given) {
        out.cfg.loop_detect = cli_loop_flag_val;
    }
    out.cfg.sanitize();

    if (out.cfg.loop_detect && think_loop_effort_is_off(reasoning_effort)) {
        out.cfg.loop_detect = false;
    }

    if (out.cfg.loop_detect && out.cfg.loop_steer_expert >= 0) {
        int32_t r_chk = -1, ph_chk = 0;
        if (!use_cast || guard1_suppressed || is_muse || cvec.cast_per_token_route ||
            !think_loop_resolve_steer_route(cvec, out.cfg.loop_steer_expert, &r_chk, &ph_chk)) {
            out.cfg.loop_steer_expert = -1;
        }
    }
    return out;
}

/* Apply a loop-triggered dynamic `think_exit` ceiling (`trigger_think_tok`) onto `cfg` so the
 * existing smooth `think_exit` ramp & deterministic close (`</think>` / `[/THINK]` / `<|eom|>`)
 * immediately starts ramping at `t_think == trigger_think_tok` without ever hard-aborting. */
inline CastThinkExitConfig cast_think_exit_apply_loop_trigger(CastThinkExitConfig cfg,
                                                              int64_t trigger_think_tok) {
    if (trigger_think_tok < 0) return cfg;
    const int32_t trig = static_cast<int32_t>(std::clamp<int64_t>(trigger_think_tok, 1, 1048576));
    if (!cfg.enabled) {
        /* Promoting a disabled think_exit block (e.g. a disabled think_exit_by_effort tier that
         * inherited a stale base max_think_tokens): explicitly start the smooth ramp at `trig`
         * instead of keeping a stale lower ceiling that would hard-force on token 0! */
        cfg.enabled               = true;
        cfg.min_think_tokens      = 0;
        cfg.pid_gate_index        = -1;
        cfg.max_think_tokens      = trig;
        cfg.reserve_output_tokens = 0;
        if (cfg.ramp_tokens < 1) cfg.ramp_tokens = 256;
        if (cfg.bias_start <= 0.0f) cfg.bias_start = 2.0f;
        if (cfg.bias_max < cfg.bias_start) cfg.bias_max = 15.0f;
    } else {
        if (cfg.max_think_tokens <= 0 || trig < cfg.max_think_tokens) {
            cfg.max_think_tokens = trig;
        }
        if (cfg.min_think_tokens > cfg.max_think_tokens) {
            cfg.min_think_tokens = cfg.max_think_tokens;
        }
    }
    cfg.sanitize();
    return cfg;
}

/* Fixed-size, zero-heap-allocation thinking-token ring & dual loop detector (~22.6 KiB/seq).
 * Only instantiated for active sequences when thinking-only soft loop detection is enabled. */
struct ThinkLoopDetector {
    static constexpr uint32_t kRingCap        = 1024;
    static constexpr uint32_t kRingMask       = kRingCap - 1u;
    static constexpr uint32_t kMaxSpan        = 256;
    static constexpr uint32_t kBucketCap      = 2048;
    static constexpr uint32_t kBucketMask     = kBucketCap - 1u;
    static constexpr uint32_t kNoveltyHashCap = 2048; /* <=0.50 load even at loop_window == 1024 */
    static constexpr uint32_t kNoveltyMask    = kNoveltyHashCap - 1u;
    static constexpr uint32_t kNoveltyStride  = 16;   /* amortized O(1) evaluation cadence */
    static constexpr uint16_t kEmpty          = 0xFFFFu;
    static constexpr uint64_t kHashBase       = 0x9E3779B97F4A7C15ull;

    std::array<int32_t,  kRingCap>   ring_{};
    std::array<uint64_t, kRingCap>   span_hash_{};
    std::array<uint16_t, kBucketCap> head_{};
    std::array<uint16_t, kRingCap>   prev_{};
    std::array<uint16_t, kRingCap>   next_{};
    std::array<uint16_t, kRingCap>   bucket_{};

    uint32_t total_think_ = 0;  /* committed thinking tokens in current thinking block */
    uint32_t win_count_   = 0;  /* tokens pushed since last reset() or clear_window() */
    uint32_t ring_pos_    = 0;  /* monotonic write index into ring_ */
    uint32_t span_len_    = 32; /* active rolling-hash span length S in [16, 256] */
    uint64_t h_span_      = 0;  /* rolling 64-bit Rabin-Karp hash of last span_len_ tokens */
    uint64_t pow_span_    = 1;  /* kHashBase^(span_len_ - 1) mod 2^64 */

    ThinkLoopDetector() { reset(); }

    static inline uint64_t mix_tok(int32_t tok) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    static inline uint64_t hash4(int32_t t0, int32_t t1, int32_t t2, int32_t t3) {
        uint64_t h = mix_tok(t0);
        h = h * 0x9E3779B97F4A7C15ull + mix_tok(t1);
        h = h * 0xBF58476D1CE4E5B9ull + mix_tok(t2);
        h = h * 0x94D049BB133111EBull + mix_tok(t3);
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
        return h ? h : 1ull;
    }

    static inline uint64_t pow_u64(uint64_t base, uint32_t exp) {
        uint64_t r = 1ull;
        while (exp > 0u) {
            if (exp & 1u) r *= base;
            base *= base;
            exp >>= 1u;
        }
        return r;
    }

    void reset(uint32_t span_len = 32u) {
        total_think_ = 0u;
        clear_window(span_len);
    }

    /* Clear ring window & hash index while preserving `total_think_` (used on Stage-1 entry). */
    void clear_window(uint32_t span_len = 32u) {
        span_len_ = std::clamp<uint32_t>(span_len, 16u, kMaxSpan);
        pow_span_ = pow_u64(kHashBase, span_len_ - 1u);
        win_count_ = 0u;
        ring_pos_  = 0u;
        h_span_    = 0ull;
        head_.fill(kEmpty);
        prev_.fill(kEmpty);
        next_.fill(kEmpty);
        bucket_.fill(kEmpty);
    }

    uint32_t total_think() const { return total_think_; }
    uint32_t win_count()   const { return win_count_; }

    /* O(1) push of one committed thinking token into the ring buffer and rolling span index. */
    void push(int32_t tok, uint32_t min_span) {
        const uint32_t want_s = std::clamp<uint32_t>(min_span, 16u, kMaxSpan);
        if (want_s != span_len_) {
            reindex_span(want_s);
        }

        const uint16_t slot = static_cast<uint16_t>(ring_pos_ & kRingMask);
        unlink_slot(slot);

        const uint64_t m_new = mix_tok(tok);
        if (win_count_ >= span_len_) {
            const int32_t  old_tok = ring_[(ring_pos_ - span_len_) & kRingMask];
            const uint64_t m_old   = mix_tok(old_tok);
            h_span_ = (h_span_ - m_old * pow_span_) * kHashBase + m_new;
        } else {
            h_span_ = h_span_ * kHashBase + m_new;
        }

        ring_[slot] = tok;
        ++ring_pos_;
        ++win_count_;
        ++total_think_;

        if (win_count_ >= span_len_) {
            span_hash_[slot] = h_span_;
            const uint16_t b = static_cast<uint16_t>((h_span_ ^ (h_span_ >> 32)) & kBucketMask);
            const uint16_t old_head = head_[b];
            prev_[slot]   = kEmpty;
            next_[slot]   = old_head;
            bucket_[slot] = b;
            if (old_head != kEmpty) prev_[old_head] = slot;
            head_[b] = slot;
        }
    }

    /* Detector 1 — Verbatim Long-Span Cycle:
     * Returns true iff a trailing block of length L in [min_span, 256] has occurred >= min_repeats
     * non-overlapping times inside the recent thinking ring buffer (up to 1024 tokens).
     * Exact token-by-token verification on every 64-bit hash match guarantees 0 collision FPs. */
    bool check_verbatim(const CastThinkExitConfig& cfg,
                        uint32_t* out_span = nullptr,
                        uint32_t* out_repeats = nullptr) const {
        if (out_span) *out_span = 0u;
        if (out_repeats) *out_repeats = 0u;
        const uint32_t S = std::clamp<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(16, cfg.loop_min_span)),
                                                16u, kMaxSpan);
        const uint32_t R = std::clamp<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(2, cfg.loop_min_repeats)),
                                                2u, 8u);
        if (S != span_len_ || win_count_ < S * R) return false;

        const uint32_t avail   = std::min<uint32_t>(win_count_, kRingCap);
        const uint32_t max_age = avail - S;
        const uint16_t s       = static_cast<uint16_t>((ring_pos_ - 1u) & kRingMask);
        const uint64_t h       = span_hash_[s];

        uint32_t match_ages[8];
        match_ages[0] = 0u;
        uint32_t matches        = 1u;
        uint32_t last_match_age = 0u;

        uint16_t u = next_[s];
        for (uint32_t guard = 0u; u != kEmpty && guard < kRingCap; ++guard, u = next_[u]) {
            const uint32_t age = (static_cast<uint32_t>(s) - static_cast<uint32_t>(u)) & kRingMask;
            if (age == 0u || age > max_age) break;
            if (age - last_match_age < S) continue;
            if (span_hash_[u] != h) continue;

            bool eq = true;
            for (uint32_t k = 0u; k < S; ++k) {
                if (ring_[(s - k) & kRingMask] != ring_[(u - k) & kRingMask]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                match_ages[matches++] = age;
                last_match_age = age;
                if (matches >= R) {
                    /* Compute longest common verbatim suffix L in [S, 256] across all R matches. */
                    uint32_t max_l = kMaxSpan;
                    for (uint32_t m = 1u; m < R; ++m) {
                        const uint32_t gap = match_ages[m] - match_ages[m - 1u];
                        if (gap < max_l) max_l = gap;
                    }
                    const uint32_t oldest_avail = avail - match_ages[R - 1u];
                    if (oldest_avail < max_l) max_l = oldest_avail;

                    uint32_t matched_l = S;
                    while (matched_l < max_l) {
                        const int32_t ref_tok = ring_[(s - matched_l) & kRingMask];
                        bool all_eq = true;
                        for (uint32_t m = 1u; m < R; ++m) {
                            const uint32_t um = (static_cast<uint32_t>(s) - match_ages[m]) & kRingMask;
                            if (ring_[(um - matched_l) & kRingMask] != ref_tok) {
                                all_eq = false;
                                break;
                            }
                        }
                        if (!all_eq) break;
                        ++matched_l;
                    }
                    if (out_span) *out_span = matched_l;
                    if (out_repeats) *out_repeats = matches;
                    return true;
                }
            }
        }
        return false;
    }

    /* Detector 2 — Sustained Low-Novelty Window:
     * Over the most recent `eff_win` thinking tokens (default 512, minimum 64 so `eff_win - 3`
     * 4-grams remain statistically valid), counts distinct 4-grams using a fixed stack-allocated
     * open-addressed 64-bit hash set (ZERO heap allocations) and returns true iff
     * `unique_4grams < cfg.loop_novelty_threshold * eff_win`. */
    bool check_novelty(const CastThinkExitConfig& cfg, uint32_t eff_win,
                       uint32_t* out_unique = nullptr) const {
        if (out_unique) *out_unique = 0u;
        if (!std::isfinite(cfg.loop_novelty_threshold) || cfg.loop_novelty_threshold <= 0.0f)
            return false;
        const uint32_t avail = std::min<uint32_t>(win_count_, kRingCap);
        if (eff_win < 64u || eff_win > kRingCap || avail < eff_win) return false;

        uint64_t set[kNoveltyHashCap];
        std::memset(set, 0, sizeof(set));

        const uint32_t start    = (ring_pos_ - eff_win) & kRingMask;
        const uint32_t n_4grams = eff_win - 3u;
        uint32_t       unique   = 0u;

        for (uint32_t i = 0u; i < n_4grams; ++i) {
            const int32_t t0 = ring_[(start + i)      & kRingMask];
            const int32_t t1 = ring_[(start + i + 1u) & kRingMask];
            const int32_t t2 = ring_[(start + i + 2u) & kRingMask];
            const int32_t t3 = ring_[(start + i + 3u) & kRingMask];
            const uint64_t key = hash4(t0, t1, t2, t3);
            const uint32_t h0  = static_cast<uint32_t>(key) & kNoveltyMask;
            for (uint32_t probe = 0u; probe < kNoveltyHashCap; ++probe) {
                const uint32_t idx = (h0 + probe) & kNoveltyMask;
                if (set[idx] == 0ull) {
                    set[idx] = key;
                    ++unique;
                    break;
                }
                if (set[idx] == key) break;
            }
        }
        if (out_unique) *out_unique = unique;
        return static_cast<float>(unique) < cfg.loop_novelty_threshold * static_cast<float>(eff_win);
    }

private:
    void unlink_slot(uint16_t slot) {
        const uint16_t b = bucket_[slot];
        if (b == kEmpty) return;
        const uint16_t p = prev_[slot];
        const uint16_t n = next_[slot];
        if (p != kEmpty) next_[p] = n;
        else             head_[b] = n;
        if (n != kEmpty) prev_[n] = p;
        prev_[slot]   = kEmpty;
        next_[slot]   = kEmpty;
        bucket_[slot] = kEmpty;
    }

    void reindex_span(uint32_t new_s) {
        const uint32_t avail = std::min<uint32_t>(win_count_, kRingCap);
        span_len_ = new_s;
        pow_span_ = pow_u64(kHashBase, span_len_ - 1u);
        h_span_   = 0ull;
        head_.fill(kEmpty);
        prev_.fill(kEmpty);
        next_.fill(kEmpty);
        bucket_.fill(kEmpty);
        if (avail == 0u) return;

        const uint32_t start = (ring_pos_ - avail) & kRingMask;
        for (uint32_t i = 0u; i < avail; ++i) {
            const uint16_t slot  = static_cast<uint16_t>((start + i) & kRingMask);
            const uint64_t m_new = mix_tok(ring_[slot]);
            if (i >= span_len_) {
                const int32_t old_tok = ring_[(start + i - span_len_) & kRingMask];
                h_span_ = (h_span_ - mix_tok(old_tok) * pow_span_) * kHashBase + m_new;
            } else {
                h_span_ = h_span_ * kHashBase + m_new;
            }
            if (i + 1u >= span_len_) {
                span_hash_[slot] = h_span_;
                const uint16_t b = static_cast<uint16_t>((h_span_ ^ (h_span_ >> 32)) & kBucketMask);
                const uint16_t old_head = head_[b];
                prev_[slot]   = kEmpty;
                next_[slot]   = old_head;
                bucket_[slot] = b;
                if (old_head != kEmpty) prev_[old_head] = slot;
                head_[b] = slot;
            }
        }
    }
};

/* Per-sequence Soft Two-Stage Loop-Breaker FSM (zero heap allocations). */
struct ThinkLoopSeqState {
    ThinkLoopDetector det{};
    ThinkLoopStage    stage               = ThinkLoopStage::Idle;
    ThinkLoopReason   last_reason         = ThinkLoopReason::None;
    int32_t           active_steer_expert = -1;
    uint32_t          stage1_elapsed      = 0u;
    uint8_t           stage1_episodes     = 0u;
    int64_t           exit_trigger_think  = -1;

    void reset(uint32_t span_len = 32u) {
        det.reset(span_len);
        stage               = ThinkLoopStage::Idle;
        last_reason         = ThinkLoopReason::None;
        active_steer_expert = -1;
        stage1_elapsed      = 0u;
        stage1_episodes     = 0u;
        exit_trigger_think  = -1;
    }

    /* Immediately clear all intervention state upon leaving the thinking phase (`</think>`,
     * `[/THINK]`, or Muse `<|eom|>`) so visible answers, code, JSON, and tool calls are NEVER
     * affected and a subsequent thinking block starts cleanly. */
    void on_leave_think(uint32_t span_len = 32u) {
        reset(span_len);
    }

    bool is_armed() const { return stage != ThinkLoopStage::Idle; }

    /* Advance on one strictly COMMITTED thinking token while `in_think == true`.
     * `current_think_tokens` is the authoritative turn thinking token counter (`rc.body` for
     * `<think>`/`[THINK]`, `muse.self_body` for Muse `to=self`) used to arm Stage-2 `think_exit`. */
    ThinkLoopStepEvent on_think_token(int32_t tok, int64_t current_think_tokens,
                                      const CastThinkExitConfig& cfg) {
        ThinkLoopStepEvent ev{};
        ev.think_tokens = current_think_tokens;
        if (!cfg.loop_detect) return ev;

        const uint32_t min_span = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(16, cfg.loop_min_span)),
            16u, ThinkLoopDetector::kMaxSpan);
        const uint32_t min_think = static_cast<uint32_t>(std::max<int32_t>(0, cfg.loop_min_think_tokens));
        const uint32_t loop_win  = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(64, cfg.loop_window)),
            64u, ThinkLoopDetector::kRingCap);
        const uint32_t grace = static_cast<uint32_t>(std::max<int32_t>(0, cfg.loop_grace_tokens));

        det.push(tok, min_span);

        if (stage == ThinkLoopStage::Stage2Exit) {
            return ev;
        }

        if (stage == ThinkLoopStage::Stage1Steer) {
            ++stage1_elapsed;
            ev.active_steer_expert = active_steer_expert;
            if (stage1_elapsed >= grace) {
                /* Grace period complete: re-check both detectors on the fresh post-Stage-1 window.
                 * Require at least min(loop_win, 64) tokens for Detector 2 so tiny grace values
                 * never falsely fail `unique <= eff_win - 3 < threshold * eff_win`. */
                uint32_t span = 0u, reps = 0u, uniq4 = 0u;
                const uint32_t eff_win = std::min<uint32_t>(det.win_count(), loop_win);
                const uint32_t min_nov_win = std::min<uint32_t>(loop_win, 64u);
                ThinkLoopReason r = ThinkLoopReason::None;
                if (det.check_verbatim(cfg, &span, &reps)) {
                    r = ThinkLoopReason::VerbatimCycle;
                } else if (eff_win >= min_nov_win && det.check_novelty(cfg, eff_win, &uniq4)) {
                    r = ThinkLoopReason::LowNovelty;
                }
                if (r != ThinkLoopReason::None) {
                    /* Loop persisted through Stage 1 -> escalate to Stage 2 smooth think_exit. */
                    stage               = ThinkLoopStage::Stage2Exit;
                    last_reason         = r;
                    active_steer_expert = -1;
                    exit_trigger_think  = current_think_tokens;
                    ev.stage2_entered      = true;
                    ev.reason              = r;
                    ev.matched_span        = span;
                    ev.matched_repeats     = reps;
                    ev.unique_4grams       = uniq4;
                    ev.novelty_window      = (r == ThinkLoopReason::LowNovelty) ? eff_win : 0u;
                    ev.active_steer_expert = -1;
                } else {
                    /* Novelty returned -> recover cleanly without forcing think_exit! */
                    stage               = ThinkLoopStage::Idle;
                    active_steer_expert = -1;
                    stage1_elapsed      = 0u;
                    if (stage1_episodes < 255u) ++stage1_episodes;
                    ev.stage1_recovered    = true;
                    ev.active_steer_expert = -1;
                }
            }
            return ev;
        }

        /* stage == Idle: enforce min_think_tokens floor before running either detector. */
        if (det.total_think() < min_think) return ev;

        uint32_t span = 0u, reps = 0u, uniq4 = 0u;
        ThinkLoopReason r = ThinkLoopReason::None;
        if (det.check_verbatim(cfg, &span, &reps)) {
            r = ThinkLoopReason::VerbatimCycle;
        } else if (det.win_count() >= loop_win) {
            const bool eval_due =
                (det.total_think() == min_think) ||
                (det.win_count() == loop_win) ||
                ((det.win_count() & (ThinkLoopDetector::kNoveltyStride - 1u)) == 0u);
            if (eval_due && det.check_novelty(cfg, loop_win, &uniq4)) {
                r = ThinkLoopReason::LowNovelty;
            }
        }

        if (r == ThinkLoopReason::None) return ev;

        ev.triggered       = true;
        ev.reason          = r;
        ev.matched_span    = span;
        ev.matched_repeats = reps;
        ev.unique_4grams   = uniq4;
        ev.novelty_window  = (r == ThinkLoopReason::LowNovelty) ? loop_win : 0u;
        last_reason        = r;

        if (cfg.loop_steer_expert >= 0 && grace > 0u && stage1_episodes == 0u) {
            /* Two-stage mode: Stage 1 forces/enables brevity steering expert for grace tokens
             * while clearing the loop window so Stage 2 only fires if the loop persists. */
            stage               = ThinkLoopStage::Stage1Steer;
            active_steer_expert = cfg.loop_steer_expert;
            stage1_elapsed      = 0u;
            det.clear_window(min_span);
            ev.stage1_entered      = true;
            ev.active_steer_expert = active_steer_expert;
        } else {
            /* Immediate Stage 2 (or post-recovery relapse): arm smooth think_exit at current token. */
            stage               = ThinkLoopStage::Stage2Exit;
            active_steer_expert = -1;
            exit_trigger_think  = current_think_tokens;
            ev.stage2_entered      = true;
            ev.active_steer_expert = -1;
        }
        return ev;
    }
};

/* Unified phase-scoped incremental stream tracker shared by Engine and unit tests.
 * Supports:
 *   - `<think>` / `</think>` (Qwen, Gemma, multi-token BPE)
 *   - `[THINK]` / `[/THINK]` (NemoChonk Tekken v15)
 *   - `to=self<|message|>` -> `<|eom|>` (Muse Glimmer 1.5 ATEM)
 * Strictly commit-only: ingests `output[output_seen .. end)` without ever reading prompt tokens
 * or rejected speculative drafts, and never feeds tokens outside the thinking phase. */
struct ThinkLoopStreamTracker {
    ThinkLoopSeqState    state{};
    bool                 initialized  = false;
    bool                 is_muse      = false;
    bool                 has_think    = false;
    bool                 was_in_think = false;
    size_t               output_seen  = 0;
    ReasoningSpan        span{};
    ReasoningCount       rc{};
    CastMuseChannelState muse{};

    void reset() {
        state.reset();
        initialized  = false;
        is_muse      = false;
        has_think    = false;
        was_in_think = false;
        output_seen  = 0;
        span         = ReasoningSpan{};
        rc           = ReasoningCount{};
        muse.reset();
    }

    void init_span(const ReasoningSpan& span_in, const std::vector<int32_t>& prompt,
                   uint32_t min_span = 32u, bool probe_prompt_open = true) {
        reset();
        is_muse     = false;
        initialized = true;
        if (!span_in.has_close_seq()) {
            has_think = false;
            return;
        }
        span = span_in;
        if (!span.starts_open) {
            /* Match `cast_think_exit_plan_rows()` and `d_cast_on_rows()`: when the prompt already
             * closed thinking (e.g. thinking-OFF `<think>\n\n</think>\n\n`), disable thinking
             * tracking completely so literal `<think>` in visible answers can NEVER trigger! */
            if (reasoning_prompt_closed_think(prompt, span)) {
                has_think = false;
                return;
            }
            /* Only probe prompt tail for an unclosed opener when the request did NOT already supply
             * an authoritative chat-template ReasoningSpan (`probe_prompt_open == true`), so
             * `enable_thinking: false` prompts mentioning literal `<think>`/`[THINK]` never flip
             * `starts_open = true` and monitor visible output! */
            if (probe_prompt_open && reasoning_prompt_starts_open(prompt, span)) {
                span.starts_open = true;
            }
        }
        rc.start(span);
        has_think    = true;
        was_in_think = rc.inside();
        state.reset(min_span);
    }

    void init_muse(const CastMuseChannelInfo& info, const std::vector<int32_t>& prompt,
                   uint32_t min_span = 32u) {
        reset();
        is_muse     = true;
        initialized = true;
        if (!info.valid()) {
            has_think = false;
            return;
        }
        muse.start_from_prompt(info, prompt);
        has_think    = true;
        was_in_think = muse.in_self();
        state.reset(min_span);
    }

    /* Advance on a contiguous slice of strictly newly committed tokens `toks[0..n_toks-1]`.
     * Emits all edge events — including `ev.left_think` — inline at the exact token transition so
     * multi-token commits can never clobber a subsequent transition in the same batch. */
    template <class EventFn>
    void push_committed_tokens(const int32_t* toks, size_t n_toks,
                               const CastThinkExitConfig& cfg,
                               const CastMuseChannelInfo* muse_info,
                               EventFn&& on_event) {
        if (!initialized || !has_think || !cfg.loop_detect || !toks || n_toks == 0) return;

        const uint32_t min_span = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(16, cfg.loop_min_span)),
            16u, ThinkLoopDetector::kMaxSpan);

        for (size_t k = 0; k < n_toks; ++k) {
            const int32_t tok = toks[k];
            const bool prev_in = was_in_think;
            bool now_in = false;
            int64_t cur_think_tok = 0;

            if (is_muse) {
                if (!muse_info || !muse_info->valid()) return;
                muse.push(*muse_info, tok);
                now_in = muse.in_self();
                cur_think_tok = muse.self_body;
            } else {
                rc.push(span, tok);
                now_in = rc.inside();
                cur_think_tok = rc.body;
            }
            was_in_think = now_in;
            ++output_seen;

            if (prev_in && !now_in) {
                const bool was_armed = state.is_armed();
                state.on_leave_think(min_span);
                ThinkLoopStepEvent ev{};
                ev.left_think   = true;
                ev.think_tokens = cur_think_tok;
                (void)was_armed;
                on_event(ev);
                continue;
            }
            if (!prev_in || !now_in || tok < 0) continue;

            const ThinkLoopStepEvent ev = state.on_think_token(tok, cur_think_tok, cfg);
            if (ev.triggered || ev.stage1_entered || ev.stage1_recovered || ev.stage2_entered) {
                on_event(ev);
            }
        }
    }

    /* Incrementally ingest strictly committed tokens `output[output_seen .. end)`.
     * `on_event` receives every non-empty edge event (including `ev.left_think`) inline at the
     * exact token transition. */
    template <class EventFn>
    void sync_committed(const std::vector<int32_t>& prompt,
                        const std::vector<int32_t>& output,
                        const CastThinkExitConfig& cfg,
                        const CastMuseChannelInfo* muse_info,
                        EventFn&& on_event) {
        if (!initialized || !has_think || !cfg.loop_detect) return;

        const uint32_t min_span = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(16, cfg.loop_min_span)),
            16u, ThinkLoopDetector::kMaxSpan);

        /* Defensive reset if committed output shrank (turn reuse / rollback). */
        if (output_seen > output.size()) {
            if (is_muse) {
                if (!muse_info || !muse_info->valid()) return;
                muse.start_from_prompt(*muse_info, prompt);
                was_in_think = muse.in_self();
            } else {
                rc.start(span);
                was_in_think = rc.inside();
            }
            state.reset(min_span);
            output_seen = 0;
        }

        if (output_seen < output.size()) {
            push_committed_tokens(output.data() + output_seen,
                                  output.size() - output_seen,
                                  cfg, muse_info, on_event);
        }
    }

    CastThinkExitConfig effective_think_exit(const CastThinkExitConfig& base_cfg) const {
        if (state.stage == ThinkLoopStage::Stage2Exit && state.exit_trigger_think >= 0) {
            return cast_think_exit_apply_loop_trigger(base_cfg, state.exit_trigger_think);
        }
        return base_cfg;
    }

    ThinkLoopStage stage() const { return state.stage; }
    int32_t active_steer_expert() const { return state.active_steer_expert; }
    int64_t exit_trigger_think() const { return state.exit_trigger_think; }
    bool is_armed() const { return state.is_armed(); }
};

} /* namespace rad */
