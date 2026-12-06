/* cvec_softshield.h -- Opt-in Cognitive-State On-Policy Soft-Shield + EMA + Hysteresis.
 *
 * Implements Phase 5 Step 2 of Radiance Omni HATS v2:
 *   - Compact, strictly validated binary artifact (`Q4CS0001`, ~80 KiB: 64 KiB FP16 4-head
 *     weights + 16 KiB FP16 centering vector + 64 B header).
 *   - Fast, zero-allocation per-token single-pass evaluation on target layer hidden states
 *     (default L26; configurable to L15 or any layer 1..n_layers-1), supporting F32/BF16/F16
 *     and both full-stream (`hc * n_embd`) and stream-mean (`n_embd`) residual layouts.
 *   - Per-sequence EMA + Schmitt-trigger hysteresis with configurable `eval_stride` (e.g. 16
 *     tokens matching the live-validated chunk cadence, or 1 for per-token), returning a shield
 *     factor `s in [0, 1]` that suppresses/attenuates CAST prose steering
 *     (`alpha_eff = alpha * (1 - s)`) strictly on non-think OUTPUT tokens whenever
 *     `code_synthesis` / `tool_execution` (or any masked shield head) is active, composing
 *     strictly conservatively with lexical Guard 1 & Guard 2.
 *   - Speculative rollback-safe: Engine advances persistent per-sequence state strictly on
 *     committed tokens; rejected drafts never mutate EMA or hysteresis state.
 *   - Default OFF (`--cognitive-softshield` unset) => 0% overhead, 100% bit-identical stock
 *     and v1.hats execution, and ZERO ABI changes (`abi/` untouched).
 */
#pragma once

#include "rad_abi.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace rad {

inline constexpr char     kSoftShieldMagic[8]      = { 'Q','4','C','S','0','0','0','1' };
inline constexpr uint32_t kSoftShieldVersion       = 1u;
inline constexpr size_t   kSoftShieldHeaderBytes   = 64u;
inline constexpr uint32_t kSoftShieldMaxDim        = 65536u;
inline constexpr uint32_t kSoftShieldMaxHeads      = 16u;
inline constexpr uint32_t kSoftShieldMaxLayer      = 1023u;
inline constexpr uint32_t kSoftShieldMaxStride     = 64u;
inline constexpr uint64_t kSoftShieldMaxFileBytes  = 16ull << 20; /* 16 MiB safety cap */

/* Binary header flag bits (bits 4..31 MUST be 0). */
inline constexpr uint32_t kSoftShieldFlagHasMu      = 1u << 0;
inline constexpr uint32_t kSoftShieldFlagWeightF32  = 1u << 1;
inline constexpr uint32_t kSoftShieldFlagSoftmax    = 1u << 2;
inline constexpr uint32_t kSoftShieldFlagSmoothRamp = 1u << 3;
inline constexpr uint32_t kSoftShieldKnownFlags     =
    kSoftShieldFlagHasMu | kSoftShieldFlagWeightF32 |
    kSoftShieldFlagSoftmax | kSoftShieldFlagSmoothRamp;

/* Zero-ABI-change host handshake trailer placed past `RadControlVector::scales[n_layers]` ONLY
 * when bit 63 of `RadControlVector::cast_max_slots` is set (mirrors arch/common/rad_block_hc.h).
 * Runtime handshake uses a plain `int64_t[kSoftShieldTapRtElems]` array accessed uniformly as
 * `int64_t` on both core and arch plugin sides (zero strict-aliasing UB even under LTO). */
inline constexpr uint32_t kSoftShieldTapMagic = 0x53534854u; /* "THSS" */

enum SoftShieldTapRtSlot : size_t {
    kSoftShieldTapRtBound    = 0,
    kSoftShieldTapRtDtype    = 1,
    kSoftShieldTapRtHc       = 2,
    kSoftShieldTapRtNEmbd    = 3,
    kSoftShieldTapRtRowBytes = 4,
    kSoftShieldTapRtCopyErr  = 5,
    kSoftShieldTapRtElems    = 6,
};

/* Trivial standard-layout descriptor serialized via memcpy into `scales[n_layers ..]`
 * (exact field-for-field layout shared with `HcSoftShieldTapDesc` in `arch/common/rad_block_hc.h`). */
struct SoftShieldTapDesc {
    uint32_t magic;
    int32_t  layer_idx;
    int32_t  max_rows;
    int32_t  d_model;
    int64_t  n_embd;
    int64_t  max_row_bytes;
    void*    tap_dev;
    int64_t* rt;
};
static_assert(std::is_trivial<SoftShieldTapDesc>::value &&
              std::is_standard_layout<SoftShieldTapDesc>::value,
              "SoftShieldTapDesc must be trivial standard-layout POD");
static_assert(sizeof(void*) != 8 || sizeof(SoftShieldTapDesc) == 48,
              "SoftShieldTapDesc layout must stay 48 bytes on 64-bit");
static_assert(offsetof(SoftShieldTapDesc, magic)         == 0);
static_assert(offsetof(SoftShieldTapDesc, layer_idx)     == 4);
static_assert(offsetof(SoftShieldTapDesc, max_rows)      == 8);
static_assert(offsetof(SoftShieldTapDesc, d_model)       == 12);
static_assert(offsetof(SoftShieldTapDesc, n_embd)        == 16);
static_assert(offsetof(SoftShieldTapDesc, max_row_bytes) == 24);
static_assert(offsetof(SoftShieldTapDesc, tap_dev)       == 32);
static_assert(sizeof(void*) != 8 || offsetof(SoftShieldTapDesc, rt) == 40);

inline constexpr size_t kSoftShieldTapTrailerFloats =
    (sizeof(SoftShieldTapDesc) + sizeof(float) - 1) / sizeof(float);

/* Per-sequence persistent EMA + Schmitt-trigger hysteresis state (zero heap allocations). */
struct CognitiveSoftShieldState {
    bool     initialized = false;
    bool     shield_active = false;
    int32_t  active_head = -1;
    float    ema_shield = 0.0f;
    float    shield_factor = 0.0f;
    float    last_raw_shield = 0.0f;
    float    ema_heads[kSoftShieldMaxHeads]{};
    float    last_probs[kSoftShieldMaxHeads]{};
    uint64_t steps = 0;         /* number of probe evaluations applied */
    uint64_t output_tokens = 0; /* committed non-think OUTPUT tokens seen in current segment */

    void reset() {
        initialized = false;
        shield_active = false;
        active_head = -1;
        ema_shield = 0.0f;
        shield_factor = 0.0f;
        last_raw_shield = 0.0f;
        std::memset(ema_heads, 0, sizeof(ema_heads));
        std::memset(last_probs, 0, sizeof(last_probs));
        steps = 0;
        output_tokens = 0;
    }
};

/* Single-step evaluation output (POD, stack-allocated, zero heap allocations). */
struct CognitiveSoftShieldResult {
    float   probs[kSoftShieldMaxHeads]{};
    float   raw_shield = 0.0f;
    float   ema_shield = 0.0f;
    float   shield_factor = 0.0f;
    bool    shield_active = false;
    int32_t active_head = -1;
    bool    valid = false;
};

/* Loaded Cognitive-State Soft-Shield model (immutable after load; thread-safe for concurrent
 * read-only evaluation across sequences). */
class CognitiveSoftShield {
public:
    CognitiveSoftShield() = default;

    /* Load and strictly validate a `Q4CS0001` binary file from disk (O_NONBLOCK + S_ISREG). */
    int load(const std::string& path, std::string* why = nullptr);

    /* Parse and strictly validate a `Q4CS0001` binary buffer in memory. */
    int load_memory(const void* data, size_t size, const std::string& label = "<memory>",
                    std::string* why = nullptr);

    void clear();

    bool        loaded()           const { return loaded_; }
    uint32_t    flags()            const { return flags_; }
    bool        has_mu()           const { return (flags_ & kSoftShieldFlagHasMu) != 0; }
    bool        is_softmax()       const { return (flags_ & kSoftShieldFlagSoftmax) != 0; }
    bool        is_smooth_ramp()   const { return (flags_ & kSoftShieldFlagSmoothRamp) != 0; }
    int32_t     d_model()          const { return d_model_; }
    int32_t     n_heads()          const { return n_heads_; }
    int32_t     layer_idx()        const { return layer_idx_; }
    uint32_t    shield_head_mask() const { return shield_head_mask_; }
    int32_t     comm_head_idx()    const { return comm_head_idx_; }
    uint32_t    eval_stride()      const { return eval_stride_; }
    float       ema_alpha()        const { return ema_alpha_; }
    float       hyst_margin()      const { return hyst_margin_; }
    float       tau_shield()       const { return tau_shield_; }
    float       tau_low()          const { return tau_low_; }
    float       combo_weight()     const { return combo_weight_; }
    const std::string& path()      const { return path_; }

    const float* bias_data()       const { return bias_.data(); }
    const float* head_taus_data()  const { return head_taus_.data(); }
    const float* mu_data()         const { return mu_.data(); }
    const float* weights_data()    const { return weights_.data(); }

    /* True iff this probe's `d_model` matches either stream-mean (`n_embd`) or full-stream
     * (`hc * n_embd`) layout for the given model geometry (overflow-safe). */
    bool matches_geometry(int64_t n_embd, int64_t hc) const {
        if (!loaded_ || n_embd <= 0 || hc < 1) return false;
        const int64_t dm = (int64_t)d_model_;
        if (dm == n_embd) return true;
        if (hc > 1 && (dm % hc) == 0 && (dm / hc) == n_embd) return true;
        return false;
    }

    /* True iff committed OUTPUT token index `tok_idx` (0-based within the current OUTPUT segment)
     * should run a probe evaluation under `eval_stride_`. Always evaluates token 0 for low-latency
     * onset on short spans, then every `eval_stride_` tokens thereafter. */
    bool should_eval_token(uint64_t output_tok_idx) const {
        return eval_stride_ <= 1u || (output_tok_idx % (uint64_t)eval_stride_) == 0u;
    }

    /* Single-pass zero-allocation probe evaluation on a contiguous activation row.
     * Supports RAD_F32, RAD_BF16, RAD_F16 and both full-stream (`d_model == hc * n_embd`) and
     * stream-mean (`d_model == n_embd`, averaging across `hc` streams).
     * Returns false without modifying outputs if inputs are invalid or contain NaN/Inf. */
    bool evaluate_raw(const void* row, int32_t dtype, int64_t n_embd, int64_t hc,
                      float* out_probs, float* out_raw_shield) const;

    bool evaluate_f32(const float* row, int64_t n_embd, int64_t hc,
                      float* out_probs, float* out_raw_shield) const {
        return evaluate_raw(row, RAD_F32, n_embd, hc, out_probs, out_raw_shield);
    }

    /* Advance per-sequence EMA + Schmitt-trigger hysteresis from already-computed head
     * probabilities and raw shield score. Returns shield factor `s in [0, 1]`. */
    float update_state(const float* probs, float raw_shield,
                       CognitiveSoftShieldState* st) const;

    /* Combined zero-allocation evaluate + EMA/hysteresis update for one evaluated token.
     * If evaluation fails (e.g. non-finite input), leaves `st` unchanged and returns its
     * existing `st->shield_factor`. */
    float step_raw(const void* row, int32_t dtype, int64_t n_embd, int64_t hc,
                   CognitiveSoftShieldState* st,
                   CognitiveSoftShieldResult* out = nullptr) const;

    float step_f32(const float* row, int64_t n_embd, int64_t hc,
                   CognitiveSoftShieldState* st,
                   CognitiveSoftShieldResult* out = nullptr) const {
        return step_raw(row, RAD_F32, n_embd, hc, st, out);
    }

    /* Strict conservative composition with lexical Guard 1 (tool/schema suppression) and
     * Guard 2 (markdown code-fence / <tool_call> suspension):
     *   - If Guard 1 or Guard 2 fired => 0.0f (never weakens lexical guards).
     *   - Otherwise => base_alpha * (1.0f - clamp(softshield_factor, 0.0f, 1.0f)). */
    static float compose_alpha_scale(float base_alpha, bool guard1_suppressed,
                                     bool guard2_suspended, float softshield_factor);

private:
    bool               loaded_           = false;
    uint32_t           flags_            = 0;
    int32_t            d_model_          = 0;
    int32_t            n_heads_          = 0;
    int32_t            layer_idx_        = 0;
    uint32_t           shield_head_mask_ = 0;
    int32_t            comm_head_idx_    = -1;
    uint32_t           eval_stride_      = 1;
    float              ema_alpha_        = 0.65f;
    float              hyst_margin_      = 0.12f;
    float              tau_shield_       = 0.60f;
    float              tau_low_          = 0.48f;
    float              combo_weight_     = 0.0f;
    std::string        path_;
    std::vector<float> bias_;      /* [n_heads] */
    std::vector<float> head_taus_; /* [n_heads] */
    std::vector<float> mu_;        /* [d_model] if has_mu, else empty */
    std::vector<float> weights_;   /* [n_heads * d_model], row-major [head, dim] */
};

}  /* namespace rad */
