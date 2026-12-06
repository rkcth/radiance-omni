/* multilingual_guard.h -- Zero-KL Gated Rank-2 Margin Multilingual Vocab Guard (HATS v3).
 *
 * Compact lossless binary format (`360.88 KiB` for Qwen4-35B-A3B vs `13.85 MiB` dense LoRA)
 * derived from and crediting `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (Apache 2.0).
 *
 * Binary payload layout (little-endian, exact file size verified on load):
 *   - Header (64 bytes):
 *       char     magic[8]      = "Q4MG0001"
 *       uint32_t version       = 1
 *       uint32_t n_groups      = K  (1..kMultilingualGuardMaxGroups; 29 for Qwen4)
 *       uint32_t d_model       = D  (1..65536; 2048 for Qwen4)
 *       uint32_t n_vocab       = V  (1..4194304; 248320 for Qwen4)
 *       uint32_t n_classes     = U  (1..256; 41 for Qwen4)
 *       uint32_t flags         = 0  (reserved; non-zero rejected)
 *       float    tau_on, tau_off, scale_width, margin_lo, margin_hi, ema_alpha
 *       uint8_t  pad[8]
 *   - A_proj      : [K, D] bfloat16 (row-major)
 *   - token_class : [V]    uint8    (each entry strictly < U)
 *   - class_lut   : [U, K] bfloat16 (row-major, strictly <= 0.0f)
 *
 * Runtime algorithm (opt-in via `--multilingual-guard <path>`, default OFF = 0% overhead,
 * zero heap allocations on the decode hot path):
 *   1. Project final pre-lm_head hidden state `h` against `A_proj[K, D]` -> `scores[K]`.
 *   2. Update per-sequence EMA + winner-take-all hysteresis (`tau_on`, `tau_off`, `scale_width`)
 *      with strictly non-negative gate `g = clamp((ema[k*] - tau_off) / scale_width, 0, 1)`
 *      (zero negative sign inversion) and Guard 1 (JSON/GBNF/tool schema) + Guard 2 (fenced
 *      code block / `<tool_call>`) auto-zero suspension.
 *   3. Rank-2 True-Native-Script Competitive Margin Tie-Breaker over top-K candidates:
 *      when top-1 is a foreign-script token, only apply `g * w_margin * class_lut[cls, k*]`
 *      if a true-native-script token (excluding neutral punctuation/whitespace classes) is
 *      competitive (`gap <= margin_lo`, `P_native >= native_prob_min`, or smooth ramp up to
 *      `margin_hi`), preserving intentional translations and UTF-8 examples.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rad {

static constexpr int32_t kMultilingualGuardMaxGroups   = 64;
static constexpr int32_t kMultilingualGuardMaxClasses  = 256;
static constexpr int32_t kMultilingualGuardMaxTopK     = 256;
static constexpr size_t  kMultilingualGuardHeaderBytes = 64;

/* Runtime hyperparameters for the Zero-KL Gated Rank-2 Margin Guard.
 * Default struct values match the report's recommended HATS v3 operating point
 * (`tau_on = 0.42f, tau_off = 0.22f, scale_width = 0.25f, ema_alpha = 0.35f,
 *   margin_lo = 2.5f, margin_hi = 3.5f, native_prob_min = 0.0f, top_k = 64`).
 * In `Engine::declare()`, the artifact binary header (`MultilingualGuard::header_config()`)
 * is the single source of truth for the 6 calibrated thresholds (`tau_on`, `tau_off`,
 * `scale_width`, `margin_lo`, `margin_hi`, `ema_alpha`).
 * `native_prob_min` defaults to `0.0f` (pure `[margin_lo, margin_hi]` ramp matching `guard_core.py`
 * and `MULTILINGUAL_GUARD_AB_REPORT.md`); set > 0.0f only when explicitly opting into top-K
 * native probability cluster activation. */
struct MultilingualGuardConfig {
    float   tau_on                 = 0.42f;
    float   tau_off                = 0.22f;
    float   scale_width            = 0.25f;
    float   ema_alpha              = 0.35f;
    float   margin_lo              = 2.5f;
    float   margin_hi              = 3.5f;
    float   native_prob_min        = 0.0f;
    float   switch_hysteresis      = 0.10f;
    int32_t top_k                  = 64;
    bool    enable_code_tool_guard = true;
    bool    enable_prompt_relax    = false;

    bool valid(std::string* why = nullptr) const;
};

class MultilingualGuard;

/* Fixed-size, zero-heap-allocation per-sequence runtime state for autoregressive decoding. */
struct MultilingualGuardState {
    float    ema_scores[kMultilingualGuardMaxGroups]{};
    bool     ema_initialized     = false;
    int32_t  active_group        = -1;

    /* Guard 1: active JSON/GBNF/tool schema suspension. */
    bool     schema_suspended    = false;
    /* Guard 2: fenced code block / <tool_call> suspension (streaming lexical tracker + external
     * hook for Engine's CommonMark CastFenceState). */
    bool     in_code_fence       = false;
    bool     in_tool_call        = false;
    bool     external_suspended  = false;
    uint8_t  bt_run              = 0;
    uint8_t  tilde_run           = 0;
    uint8_t  fence_char          = 0; /* 0, '`', or '~' */
    uint8_t  tool_open_pos       = 0;
    uint8_t  tool_close_pos      = 0;

    /* Optional 256-bit prompt-script relaxation bitmask (class c in [0, 255]). */
    uint64_t prompt_relaxed_mask[4]{};

    /* Diagnostics (pure counters; zero allocations). */
    uint64_t steps_total            = 0;
    uint64_t steps_active           = 0;
    uint64_t steps_suspended        = 0;
    uint64_t steps_margin_abstained = 0;
    uint64_t steps_margin_applied   = 0;
    uint64_t top1_flips             = 0;

    void reset();

    void set_schema_suspended(bool on) { schema_suspended = on; }
    void set_external_suspended(bool on) { external_suspended = on; }

    bool is_suspended(const MultilingualGuardConfig& cfg) const {
        if (schema_suspended) return true;
        if (cfg.enable_code_tool_guard && (in_code_fence || in_tool_call || external_suspended))
            return true;
        return false;
    }

    bool is_prompt_relaxed(uint8_t cls) const {
        return ((prompt_relaxed_mask[cls >> 6] >> (cls & 63u)) & 1ULL) != 0;
    }
    void set_prompt_relaxed(uint8_t cls) {
        prompt_relaxed_mask[cls >> 6] |= (1ULL << (cls & 63u));
    }

    /* Streaming zero-allocation Guard 2 lexical tracker for standalone/direct callers.
     * Tracks ``` / ~~~ fence parity and <tool_call>...</tool_call> across arbitrary chunk splits. */
    void observe_generated_text(std::string_view chunk);

    /* Populate `prompt_relaxed_mask` with minority non-ASCII script classes explicitly present
     * in the prompt (zero heap allocations). */
    void init_prompt_relax(const MultilingualGuard& guard,
                           const int32_t* prompt_tokens, size_t n_prompt);
};

/* Immutable loaded multilingual guard artifact (shared read-only across all ranks/sequences). */
class MultilingualGuard {
public:
    MultilingualGuard() = default;

    /* Load & strictly validate a compact binary guard file from disk. */
    int load(const std::string& path, std::string* why = nullptr);

    /* Load & strictly validate from an in-memory buffer (used by unit tests and embedded assets). */
    int load_memory(const void* data, size_t size, const std::string& label,
                    std::string* why = nullptr);

    void clear();

    bool loaded() const { return loaded_; }
    const std::string& path() const { return path_; }

    uint32_t version()   const { return version_; }
    int32_t  n_groups()  const { return n_groups_; }
    int32_t  d_model()   const { return d_model_; }
    int32_t  n_vocab()   const { return n_vocab_; }
    int32_t  n_classes() const { return n_classes_; }
    size_t   file_bytes() const { return file_bytes_; }

    /* Hyperparameters stored in the artifact's 64-byte header (for inspection or optional use). */
    MultilingualGuardConfig header_config() const { return header_cfg_; }

    const float*   a_proj()      const { return a_proj_.data(); }
    const uint8_t* token_class() const { return token_class_.data(); }
    const float*   class_lut()   const { return class_lut_.data(); }

    /* True if class `c` is a script class (not an always-zero neutral punctuation/space class). */
    bool is_true_native_class(uint8_t c) const {
        return c < (uint32_t)n_classes_ && class_is_script_[c] != 0;
    }
    /* True if class `c` is a non-ASCII script class (min penalty <= -3.5f). */
    bool is_non_ascii_script_class(uint8_t c) const {
        return c < (uint32_t)n_classes_ && class_is_non_ascii_[c] != 0;
    }
    float lut_penalty(uint8_t cls, int32_t group) const {
        if (cls >= (uint32_t)n_classes_ || group < 0 || group >= n_groups_) return 0.0f;
        return class_lut_[(size_t)cls * (size_t)n_groups_ + (size_t)group];
    }

    /* Step 1: Project hidden state `h` [d_model] against `A_proj[n_groups, d_model]` into
     * `out_scores[n_groups]`. Returns true iff every output score is finite (fail-closed on NaN/Inf).
     * Zero heap allocations. */
    bool project_scores(const float* h, float* out_scores) const;
    bool project_scores_bf16(const uint16_t* h_bf16, float* out_scores) const;
    bool project_scores_f16(const uint16_t* h_f16, float* out_scores) const;

    /* Step 2: Advance EMA + winner-take-all hysteresis on precomputed `scores[n_groups]`.
     * Sets `*out_group` (`-1` when inactive/suspended) and `*out_gate` in `[0.0f, 1.0f]`
     * (strictly non-negative, zero sign inversion). Zero heap allocations. */
    void step_gate_scores(const MultilingualGuardConfig& cfg, MultilingualGuardState& state,
                          const float* scores, int32_t* out_group, float* out_gate) const;

    /* Convenience Step 1+2 over f32 or bf16 hidden state. Zero heap allocations. */
    void step_gate(const MultilingualGuardConfig& cfg, MultilingualGuardState& state,
                   const float* h, int32_t* out_group, float* out_gate,
                   float* out_scores = nullptr) const;
    void step_gate_bf16(const MultilingualGuardConfig& cfg, MultilingualGuardState& state,
                        const uint16_t* h_bf16, int32_t* out_group, float* out_gate,
                        float* out_scores = nullptr) const;

    /* Step 3 (Candidate-Plane / Engine Path): Run the Rank-2 True-Native-Script Competitive Margin
     * Tie-Breaker on up to `top_k` candidates `(cand_ids[n_cand], cand_logits[n_cand])` for an
     * active gate `(k_act, g)`.
     *
     * Appends sparse `(row, tok - vocab_lo)` pairs to `out_pairs` and strictly negative finite
     * additive biases to `out_vals` for tokens falling in `[vocab_lo, vocab_hi)`.
     * Returns the number of foreign candidates penalized (across the whole vocabulary, even if
     * some belong to another TP shard); returns 0 on abstention or no-op.
     * Caller owns capacity of `out_pairs`/`out_vals` (pre-reserved => zero heap allocations). */
    int32_t compute_sparse_biases(const MultilingualGuardConfig& cfg,
                                  MultilingualGuardState& state,
                                  int32_t k_act, float g,
                                  const int32_t* cand_ids, const float* cand_logits,
                                  int32_t n_cand, int32_t row,
                                  int64_t vocab_lo, int64_t vocab_hi,
                                  std::vector<int32_t>* out_pairs,
                                  std::vector<float>* out_vals,
                                  float logit_scale = 1.0f) const;

    /* Step 3 (In-Place Candidate Path): Apply penalties directly to `cand_logits[0..n_cand)`.
     * Returns the number of modified candidates (0 on abstention or inactive). Zero heap allocs. */
    int32_t apply_to_candidates(const MultilingualGuardConfig& cfg,
                                MultilingualGuardState& state,
                                int32_t k_act, float g,
                                const int32_t* cand_ids, float* cand_logits,
                                int32_t n_cand, float logit_scale = 1.0f) const;

    /* End-to-End Full-Vocab Host Path: runs Steps 1+2+3 directly on `logits[0..n_vocab)` using
     * `h[0..d_model)`. Exact no-op (zero writes to `logits`) when inactive, suspended, or
     * abstained. Zero heap allocations. Returns the number of modified logits. */
    int32_t apply_to_logits(const MultilingualGuardConfig& cfg,
                            MultilingualGuardState& state,
                            float* logits, int64_t n_vocab,
                            const float* h) const;
    int32_t apply_to_logits_bf16(const MultilingualGuardConfig& cfg,
                                 MultilingualGuardState& state,
                                 float* logits, int64_t n_vocab,
                                 const uint16_t* h_bf16) const;

private:
    bool                    loaded_     = false;
    std::string             path_;
    uint32_t                version_    = 0;
    int32_t                 n_groups_   = 0;
    int32_t                 d_model_    = 0;
    int32_t                 n_vocab_    = 0;
    int32_t                 n_classes_  = 0;
    size_t                  file_bytes_ = 0;
    MultilingualGuardConfig header_cfg_{};

    std::vector<float>      a_proj_;             /* [n_groups, d_model] f32 */
    std::vector<uint8_t>    token_class_;        /* [n_vocab] u8 (< n_classes) */
    std::vector<float>      class_lut_;          /* [n_classes, n_groups] f32 (<= 0.0f) */
    uint8_t                 class_is_script_[kMultilingualGuardMaxClasses]{};
    uint8_t                 class_is_non_ascii_[kMultilingualGuardMaxClasses]{};
};

} /* namespace rad */
