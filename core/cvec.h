/* cvec.h -- control vectors: one GGUF direction per layer, projected out of the residual stream.
 *
 * The format is llama.cpp's `controlvector` GGUF: `direction.<l>` tensors of f32, n_embd wide. The
 * operation is llama.cpp's `--cvec-mode project`
 *
 *     h <- h - s_l (h . v_l) v_l          v_l = d_l / |d_l|,  s_l = |d_l| * package scale
 *
 * applied by an architecture plugin that declares RadArchProbe::control_vector_ok (qwen4exp_fp8
 * issues `hc_project` on every stream of its gated residual). The layer range and scale come from
 * the package's JSON beside the file; without one, every direction the file carries steers at
 * scale 1.
 *
 * The vector shipped in data/vectors/ is a refusal-direction projection for Qwen3.8-Flash-Next:
 * with it on, the model declines far fewer requests. It is loaded only with --control-vector, and
 * each request can name its own choice.
 *
 * With --control-vector-slots N the deployment holds N directions tables on each card instead of
 * one, filled and replaced while it serves (CvecSlots below), and a request names the slot it
 * wants. Without the flag nothing here but the loader runs.
 *
 * A file is refused unless
 *
 *   - `general.architecture` is `controlvector`,
 *   - `controlvector.model_hint`, when present, is this model's architecture id,
 *   - every tensor is `direction.<l>`, F32, one dimension, exactly the model's `n_embd`, and
 *     1 <= l < the model's layer count (an upload's `<l>` written in plain decimal),
 *   - every direction has a finite, nonzero length,
 *   - the layer range lies inside the model and every layer in it has a direction.
 */
#pragma once
#include "rad_core.h"
#include "rad_internal.h"
#ifdef RAD_OMNI_ONLY
#include "cvec_softshield.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rad {

enum class TtcMode : uint8_t;

/* The largest vector file an admin upload may be, and the largest strength an upload or a re-tune
 * may state (a file the deployment found at startup keeps its own). The published vector is under
 * half a MiB; a strength past a handful destroys the model. */
inline constexpr int64_t kCvecUploadMaxBytes = 32ll << 20;
inline constexpr float   kCvecMaxStrength    = 16.0f;
inline constexpr int     kCvecMaxSlots       = 64;
/* Maximum number of control-vector slots stacked on a single request. */
inline constexpr int     kCvecMaxStack       = 3;
inline constexpr int     kCastMaxSeqSlots    = 256;
inline constexpr int     kCastPerTokCap      = 4096;
inline constexpr int     kCastMaxRoutes      = 16;
inline constexpr int     kCastMaxExperts     = 16;
inline constexpr int     kCastMaxTokenGates  = 4;
inline constexpr int     kCastMaxOodRank     = 128;
/* Factorized dual-slot (THINK_ROUTE + OUTPUT_ROUTE) trailing metadata block appended past the end
 * of CastDevice ONLY when `cast.factorized_output_route == true` (zero ABI break, zero shift of
 * any existing OOD / token-gate offsets). */
inline constexpr int32_t kCastFactMetaMagic      = 0x48415432; /* "HAT2" */
inline constexpr int     kCastFactMetaElems      = 16;         /* 64B aligned */
inline constexpr size_t  kCastOutRouteCacheCap   = 4096;

#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY -- DO NOT UPSTREAM: Activity-Routed DFlash2 Control Vectors (`draft_cvec`)
 * Zero-ABI-break extension trailer placed past `RadControlVector::scales[n_layers]` under
 * bit 63 of `cast_max_slots`. Coexists cleanly with legacy SoftShield ("THSS").
 * Exact byte-for-byte layout mirrored by `HcDraftCvecDesc` / `HcCvecExtTrailer` in
 * `arch/common/rad_block_hc.h` and always accessed via `std::memcpy` (zero alignment UB). */
inline constexpr uint32_t kCvecExtMagic           = 0x54584543u; /* "CEXT" LE */
inline constexpr uint32_t kDraftCvecMagic         = 0x56434644u; /* "DFCV" LE */
inline constexpr int      kDraftCvecMaxLayers     = 8;
inline constexpr int      kDraftCvecMaxSteps      = 32;
inline constexpr int      kDraftCvecMaxExperts    = 16;
inline constexpr float    kDraftCvecMaxPosScale   = 7.99f;

inline constexpr uint32_t kCvecExtFlagSoftShield  = 1u << 0;
inline constexpr uint32_t kCvecExtFlagDraftCvec   = 1u << 1;
inline constexpr uint32_t kDraftCvecFlagCast      = 1u << 0;
inline constexpr uint32_t kDraftCvecFlagManual    = 1u << 1;

struct alignas(8) DraftCvecDesc {
    uint32_t       magic;                            /* kDraftCvecMagic ("DFCV") */
    uint32_t       flags;                            /* bit 0=has_cast, bit 1=has_manual */
    int32_t        n_draft_layers;                   /* L_D in [1, 8]; sel_h site == L_D */
    int32_t        site_first;                       /* Phase 2A: L_D */
    int32_t        site_last;                        /* Phase 2A: L_D */
    int32_t        n_sites;                          /* site_last - site_first + 1 (Phase 2A: 1) */
    int32_t        n_routes;                         /* CAST trunk routes R (0 if manual-only) */
    int32_t        n_experts;                        /* CAST draft experts E_d (0 if manual-only) */
    int32_t        n_slots;                          /* fixed slot table capacity S_d (0, 1, or kCvecMaxSlots) */
    int32_t        pad0;
    int64_t        n_embd;                           /* must equal drafter g.n_embd */
    const float*   cast_dir;                         /* device [n_sites, E_d, n_embd] f32 */
    const int32_t* cast_rmap;                        /* device [R * 3] i32 */
    const float*   slot_dir;                         /* device [n_sites, n_slots, n_embd] f32 (site-major) */
    float          pos_scale[kDraftCvecMaxSteps];    /* inline host copy, never dangling */
};
static_assert(std::is_trivial<DraftCvecDesc>::value &&
              std::is_standard_layout<DraftCvecDesc>::value,
              "DraftCvecDesc must be trivial standard-layout POD");
static_assert(sizeof(void*) != 8 || sizeof(DraftCvecDesc) == 200,
              "DraftCvecDesc layout must be 200 bytes on 64-bit");
static_assert(offsetof(DraftCvecDesc, magic)          == 0);
static_assert(offsetof(DraftCvecDesc, flags)          == 4);
static_assert(offsetof(DraftCvecDesc, n_draft_layers) == 8);
static_assert(offsetof(DraftCvecDesc, site_first)     == 12);
static_assert(offsetof(DraftCvecDesc, site_last)      == 16);
static_assert(offsetof(DraftCvecDesc, n_sites)        == 20);
static_assert(offsetof(DraftCvecDesc, n_routes)       == 24);
static_assert(offsetof(DraftCvecDesc, n_experts)      == 28);
static_assert(offsetof(DraftCvecDesc, n_slots)        == 32);
static_assert(offsetof(DraftCvecDesc, pad0)           == 36);
static_assert(offsetof(DraftCvecDesc, n_embd)         == 40);
static_assert(offsetof(DraftCvecDesc, cast_dir)       == 48);
static_assert(sizeof(void*) != 8 || offsetof(DraftCvecDesc, cast_rmap) == 56);
static_assert(sizeof(void*) != 8 || offsetof(DraftCvecDesc, slot_dir)  == 64);
static_assert(sizeof(void*) != 8 || offsetof(DraftCvecDesc, pos_scale) == 72);

struct alignas(8) CvecExtTrailer {
    uint32_t          magic;       /* kCvecExtMagic ("CEXT") */
    uint32_t          version;     /* 1 */
    uint32_t          flags;       /* bit 0=has_softshield, bit 1=has_draft_cvec */
    uint32_t          pad0;
    SoftShieldTapDesc softshield;  /* 48 B */
    DraftCvecDesc     draft_cvec;  /* 200 B */
};
static_assert(std::is_trivial<CvecExtTrailer>::value &&
              std::is_standard_layout<CvecExtTrailer>::value,
              "CvecExtTrailer must be trivial standard-layout POD");
static_assert(sizeof(void*) != 8 || sizeof(CvecExtTrailer) == 264,
              "CvecExtTrailer layout must be 264 bytes on 64-bit");
static_assert(offsetof(CvecExtTrailer, magic)      == 0);
static_assert(offsetof(CvecExtTrailer, version)    == 4);
static_assert(offsetof(CvecExtTrailer, flags)      == 8);
static_assert(offsetof(CvecExtTrailer, pad0)       == 12);
static_assert(offsetof(CvecExtTrailer, softshield) == 16);
static_assert(sizeof(void*) != 8 || offsetof(CvecExtTrailer, draft_cvec) == 64);

inline constexpr size_t kCvecExtTrailerFloats =
    (sizeof(CvecExtTrailer) + sizeof(float) - 1) / sizeof(float);

/* Pack `scales[0..n_layers)` followed by an `CvecExtTrailer` via `std::memcpy` (safe for both
 * even and odd `n_layers` under UBSan/LTO). */
inline void cvec_pack_ext_trailer(const std::vector<float>& base_scales, int64_t n_layers,
                                  const CvecExtTrailer& ext, std::vector<float>* out) {
    if (!out || n_layers <= 0) return;
    out->assign((size_t) n_layers + kCvecExtTrailerFloats, 0.0f);
    const size_t n_copy = std::min<size_t>((size_t) n_layers, base_scales.size());
    if (n_copy > 0) std::copy_n(base_scales.data(), n_copy, out->data());
    std::memcpy(out->data() + (size_t) n_layers, &ext, sizeof(ext));
}

/* Binary capture framing for opt-in `RADIANCE_DFLASH_CAPTURE_FILE` (0% overhead when unset). */
inline constexpr uint32_t kDflashCapDraftMagic  = 0x52444644u; /* "DFDR" LE */
inline constexpr uint32_t kDflashCapVerifyMagic = 0x52564644u; /* "DFVR" LE */

struct alignas(8) DflashCaptureVerifyHeader {
    uint32_t magic;         /* kDflashCapVerifyMagic ("DFVR") */
    uint32_t version;       /* 1 */
    int32_t  step;
    int32_t  pad0;
    uint64_t seq_id;
    int32_t  base_pos;      /* anchor position in sequence */
    int32_t  n_spec;        /* number of draft tokens verified (d) */
    int32_t  n_accepted;    /* accepted draft count A_t in [0, d] */
    int32_t  n_valid;       /* min(A_t + 1, d): on-policy prefix length */
    int32_t  n_embd;
    int32_t  hout_dtype;    /* RAD_BF16 / RAD_F16 / RAD_F32 */
    int32_t  latched_route; /* latched seq_route[card] (or seq_out_route on factorized OUTPUT) or -1 */
    int32_t  in_think;      /* 0 or 1 */
    int32_t  top_k;         /* target top-K logits stored (default 32) */
    int32_t  anchor_tok;    /* committed anchor token at base_pos */
    int32_t  bonus_tok;     /* sampled target token at row A_t */
    int32_t  shortlist_n;   /* unique draft candidate IDs scored under raw target logits (0 if none) */
    float    temp;          /* request sampling temperature (0.0 = greedy) */
    uint32_t flags;         /* bit 0 = raw_pre_sampler_logits */
};
static_assert(sizeof(DflashCaptureVerifyHeader) == 80, "DflashCaptureVerifyHeader size");

inline bool dflash_capture_on() {
    static const bool on = []() -> bool {
        const char* s = std::getenv("RADIANCE_DFLASH_CAPTURE_FILE");
        return s != nullptr && *s != '\0';
    }();
    return on;
}

inline const char* dflash_capture_file() {
    static const char* const p = std::getenv("RADIANCE_DFLASH_CAPTURE_FILE");
    return (p && *p) ? p : nullptr;
}

/* Pure causal verify-row extractor (exact `b_hout[k - 1]` <-> `y_k` <-> `sel_h[k - 1]` alignment).
 * Given a verify pass of `1 + n_spec` rows (`[anchor, d_1, ..., d_d]`):
 *   - Row `r = k - 1` (`0 <= r < n_valid`, `n_valid = min(n_accepted + 1, n_spec)`) has consumed
 *     `[anchor, d_1, ..., d_{k-1}]` and predicts token `k` (`y_k`).
 *   - `out_target_toks[r]` receives `(r < n_accepted) ? draft_tokens[r] : bonus_tok`.
 *   - `out_hout` receives exact rows `0..n_valid-1` (`b_hout[0..n_valid-1]`, `row_bytes` each).
 *   - `out_z_tgt[r]` receives full-vocab `logsumexp(logits[r])`.
 *   - `out_top_ids[r * top_k ..]` & `out_top_logits[r * top_k ..]` receive descending top-K. */
bool dflash_capture_extract_verify_rows(
    const void* b_hout_base, size_t row_bytes, int64_t hout_rows,
    const float* logits_f32, int64_t vocab_size, int64_t logits_pitch,
    const int32_t* draft_tokens, int32_t n_spec, int32_t n_accepted, int32_t bonus_tok,
    int32_t top_k,
    int32_t* out_n_valid,
    std::vector<int32_t>* out_target_toks,
    std::vector<uint8_t>* out_hout,
    std::vector<float>*   out_z_tgt,
    std::vector<int32_t>* out_top_ids,
    std::vector<float>*   out_top_logits);
#endif /* RAD_OMNI_ONLY */

/* Conditional projection (Lee et al. 2024 CAST-style gating on any mode="project" slot).
 * Tail arena appended inside `cv->dir` past `cond_n_slots * n_layers * dir_w` floats (zero ABI
 * change to RadControlVector; `cond_n_slots` remains in bits 32..47 of `cast_max_slots`, and
 * `router_full_stream` in bit 48 — bit 47 is NOT repurposed so pre-compiled ABI-48 arch plugins
 * remain 100% compatible).
 * Per-slot descriptor layout (`cond_proj_slot_stride(n_embd)` floats, 64B aligned, ALWAYS fixed):
 *   [0] = condition_layer (i32 bits; -1 = unconditional)
 *   [1] = condition_threshold (f32 tau in [-1, 1])
 *   [2] = condition_invert (i32 bits; 0 = cos >= tau, 1 = cos <= tau)
 *   [3] = condition_has_mu (i32 bits; 0 or 1)
 *   [4..15] = reserved (0 on legacy v1/v2 bundles; extended metadata when cond_ext == true):
 *     [4]     = kCondProjExtMagic | ext_flags (i32 bits: bit0=rank2, bit1=probe2, bit2=invert2, bit3=has_mu2)
 *     [5]     = condition_threshold2 (f32 tau2 in [-1, 1])
 *     [6..7]  = int64_t dir2_off (element offset from u1 to u2 inside cv->dir)
 *     [8..9]  = int64_t block_elems (n_layers * dir_w; used for unconditional slot lookup)
 *     [10..11]= int64_t probe2_rel_off (element offset from cond_tbl base to this slot's [w2, mu2])
 *     [12]    = condition_layer2 (i32 bits; 0 or condition_layer => same layer as rec[0];
 *               >= 1 => independent probe-2 layer with min(L1,L2) overwrite & max(L1,L2) OR-latch)
 *     [13..15]= reserved (0)
 *   [16 .. 16 + n_embd - 1] = c_hat[n_embd] (unit-normalized f32)
 *   [16 + n_embd .. 16 + 2*n_embd - 1] = mu[n_embd] (f32; zeros when has_mu == 0)
 * Followed immediately by `cond_state` (`2 * 256 * cond_n_slots` floats):
 *   [0 .. 256 * cond_n_slots - 1]                  = int32_t active[card * cond_n_slots + slot]
 *   [256 * cond_n_slots .. 2 * 256 * cond_n_slots] = float   score [card * cond_n_slots + slot]
 * When `cond_ext == true`, followed past `align16(cond_state)` by:
 *   1. `probe2_tbl` (`cond_n_slots * align16(2 * n_embd)` floats): per-slot `[w2[n_embd], mu2[n_embd]]`
 *      (zeros when !probe2 / !has_mu2).
 *   2. `dir2` (`cond_proj_dir_elems` floats): second orthogonal projection basis u2 for every
 *      slot/layer/stream. */
inline constexpr int      kCondProjMaxSeqSlots = 256;
inline constexpr int64_t  kCondProjHeaderElems = 16;
inline constexpr uint32_t kCondProjExtMagic    = 0x524B3200u; /* "RK2\0" in rec[4] bits 8..31 */
inline constexpr uint32_t kCondProjFlagRank2   = 1u << 0;
inline constexpr uint32_t kCondProjFlagProbe2  = 1u << 1;
inline constexpr uint32_t kCondProjFlagInvert2 = 1u << 2;
inline constexpr uint32_t kCondProjFlagMu2     = 1u << 3;

inline int64_t cond_proj_align16(int64_t x) { return (x + 15ll) & ~15ll; }
inline int64_t cond_proj_slot_stride(int64_t n_embd) {
    return cond_proj_align16(kCondProjHeaderElems + 2 * n_embd);
}
inline int64_t cond_proj_probe2_stride(int64_t n_embd) {
    return cond_proj_align16(2 * n_embd);
}
inline int64_t cond_proj_dir_elems(int n_slots, int64_t n_layers, int64_t dir_w) {
    return cond_proj_align16((int64_t) n_slots * n_layers * dir_w);
}
inline int64_t cond_proj_tbl_elems(int n_slots, int64_t n_embd) {
    return (int64_t) n_slots * cond_proj_slot_stride(n_embd);
}
inline int64_t cond_proj_state_elems(int n_slots) {
    return 2ll * kCondProjMaxSeqSlots * (int64_t) n_slots;
}
inline int64_t cond_proj_probe2_base_off(int n_slots, int64_t n_layers, int64_t dir_w, int64_t n_embd) {
    return cond_proj_dir_elems(n_slots, n_layers, dir_w) +
           cond_proj_tbl_elems(n_slots, n_embd) +
           cond_proj_align16(cond_proj_state_elems(n_slots));
}
inline int64_t cond_proj_probe2_rel_off(int n_slots, int64_t n_embd, int slot) {
    return cond_proj_tbl_elems(n_slots, n_embd) +
           cond_proj_align16(cond_proj_state_elems(n_slots)) +
           (int64_t) slot * cond_proj_probe2_stride(n_embd);
}
inline int64_t cond_proj_dir2_off(int n_slots, int64_t n_layers, int64_t dir_w, int64_t n_embd) {
    return cond_proj_probe2_base_off(n_slots, n_layers, dir_w, n_embd) +
           (int64_t) n_slots * cond_proj_probe2_stride(n_embd);
}
inline int64_t cond_proj_total_elems(int n_slots, int64_t n_layers, int64_t dir_w, int64_t n_embd,
                                     bool ext = false) {
    const int64_t base = cond_proj_probe2_base_off(n_slots, n_layers, dir_w, n_embd);
    if (!ext) return base;
    return base + (int64_t) n_slots * cond_proj_probe2_stride(n_embd) +
           cond_proj_dir_elems(n_slots, n_layers, dir_w);
}

/* CAST v3+ inject_mode values (0 = default legacy additive, 0% overhead). */
enum : int32_t {
    kCastInjectAdditive              = 0,
    kCastInjectNormPreserving        = 1,
    kCastInjectClampedNormPreserving = 2,
    kCastInjectClampedNormCos        = 3,
    kCastInjectGeodesicCos           = 4,
};

/* CAST v3+ OOD basis rank encoding into cast_flags bits 29..31 (0 = off; zero-padded up to bucket). */
inline uint32_t cast_ood_rank_to_code(int rank) {
    if (rank <= 0)   return 0u;
    if (rank <= 4)   return 1u;
    if (rank <= 8)   return 2u;
    if (rank <= 16)  return 3u;
    if (rank <= 32)  return 4u;
    if (rank <= 48)  return 5u;
    if (rank <= 64)  return 6u;
    return 7u;
}

inline int cast_ood_code_to_rank(uint32_t code) {
    static constexpr int kTbl[8] = { 0, 4, 8, 16, 32, 48, 64, 128 };
    return kTbl[code & 7u];
}

/* Fixed 64-byte-aligned byte offsets past `cast_seq_route` inside `CastDevice::base`
 * (zero ABI change to RadControlVector). */
inline constexpr int64_t kCastSeqRouteBytes    = (int64_t)(kCastMaxSeqSlots + kCastPerTokCap) * 4; /* 17408 (64B aligned) */
inline constexpr int64_t kCastOodDistOffBytes  = kCastSeqRouteBytes;                               /* +1024 B ([256] f32) */
inline constexpr int64_t kCastOodDistBytes     = (int64_t)kCastMaxSeqSlots * 4;                    /* 1024 */
inline constexpr int64_t kCastGateStateOffBytes  = kCastOodDistOffBytes + kCastOodDistBytes;       /* +8192 B ([256, 4, 2] f32) */
inline constexpr int64_t kCastGateStateBytes     = (int64_t)kCastMaxSeqSlots * kCastMaxTokenGates * 2 * 4;
inline constexpr int64_t kCastGateScoresOffBytes = kCastGateStateOffBytes + kCastGateStateBytes;   /* +65536 B ([4096, 4] f32) */
inline constexpr int64_t kCastGateScoresBytes    = (int64_t)kCastPerTokCap * kCastMaxTokenGates * 4;
inline constexpr int64_t kCastGateUOffBytes      = kCastGateScoresOffBytes + kCastGateScoresBytes; /* +65536 B ([4096, 4] f32) */
inline constexpr int64_t kCastGateUBytes         = (int64_t)kCastPerTokCap * kCastMaxTokenGates * 4;
inline constexpr int64_t kCastGateTblOffBytes    = kCastGateUOffBytes + kCastGateUBytes;           /* header(16) + cfg(64) + mu(n) + W(4*n) */
inline constexpr int64_t kCastGateTblHeaderElems = 16 + kCastMaxTokenGates * 16;                   /* 80 floats */

/* Commit-only Leaky-PID or soft-ramp token gate configuration (K <= 4). */
struct CastTokenGateConfig {
    float    kp          = 0.0f;
    float    ki          = 0.0f;
    float    kd          = 0.0f;
    float    gamma       = 0.9f;
    float    i_max       = 4.0f;
    float    u_max       = 2.0f;
    float    threshold   = 0.0f;
    float    bias        = 0.0f;
    uint32_t phase_mask  = 0x7Cu; /* bits 2..6 (think_early, think_late, output, prefill_out, reroute); bit 7 (0x80) = require post_tool */
    int32_t  expert_idx  = -1;    /* expert index in cast_dir [0..cast_n_experts-1] */
    int32_t  inject_mode = kCastInjectAdditive;
    float    target_proj = 0.0f;
    /* Soft-ramp token gate mode (tau_lo..tau_hi, sign, scale; soft_ramp == false preserves legacy PID). */
    bool     soft_ramp   = false;
    float    tau_hi      = 0.0f;
    float    sign        = 1.0f;
    float    scale       = 1.0f;
};
/* The slot a request that says `true`, the runtime default and --control-vector-variant use. */
inline constexpr const char* kCvecDefaultSlot = "default";
/* Reserved slot alias for sequence-latched CAST auto-routing. */
inline constexpr const char* kCvecAutoSlot           = "auto";
/* Per-request opt-in slot that composes CAST auto-routing with unconditional manual uncensored projection. */
inline constexpr const char* kCvecAutoUncensoredSlot = "auto_uncensored";
/* Slot name used when a CAST .hats bundle embeds built-in auto_refusal alongside manual slots. */
inline constexpr const char* kCvecAutoRefusalSlot    = "auto-refusal";
/* How long a request waits for the slot it names to finish being written. */
inline constexpr std::chrono::milliseconds kCvecBusyWait{2000};

/* How a control vector modifies each residual stream:
 *   Project: h <- h - s_l (h . v_l) v_l   (directional ablation; strength > 0)
 *   Add:     h <- h + s_l v_l             (additive steering; strength != 0, sign steers toward/away)
 *   Cast:    L_r ridge probe -> seq-latched route -> phase-gated additive expert */
enum class CvecMode : uint8_t { Project = 0, Add = 1, Cast = 2 };

const char* control_vector_mode_name(CvecMode m);
bool        control_vector_mode_parse(const std::string& s, CvecMode* out);

/* A caller's own layer range, strength, mode, and optional conditional projection settings, each
 * in place of the package JSON's where given. */
struct CvecTune {
    std::optional<int>      first, last;
    std::optional<float>    strength;
    std::optional<CvecMode> mode;
    std::optional<int>      condition_layer;      /* -1 = unconditional; 1..n_layers-1 = conditional */
    std::optional<int>      condition_layer2;     /* optional independent probe-2 layer (1..n_layers-1) */
    std::optional<float>    condition_threshold;  /* cosine threshold tau in [-1.0, 1.0] */
    std::optional<bool>     condition_invert;     /* false => cos >= tau; true => cos <= tau */
    std::optional<float>    condition_threshold2; /* optional probe-2 cosine threshold tau2 in [-1.0, 1.0] */
    std::optional<bool>     condition_invert2;    /* optional probe-2 invert flag */
    bool empty() const {
        return !first && !last && !strength && !mode &&
               !condition_layer && !condition_layer2 && !condition_threshold && !condition_invert &&
               !condition_threshold2 && !condition_invert2;
    }
};

/* Maximum token length for a multi-token BPE `<think>` / `</think>` sequence in think_exit. */
static constexpr int kCastThinkMaxSeq = kReasoningMaxSeq;

/* Stage-2 Zero-KV `</think>` sampler logit-bias exit (100% opt-in; default disabled = 0 overhead).
 * Operates purely on sampler logits while `in_think && t_think >= min_think_tokens` using committed
 * Leaky-PID `u` and/or a token safety ceiling (`max_think_tokens`), never mutating residual hidden
 * states or KV cache and never overriding `-inf` grammar masks.
 * Supports both single-token special IDs (`think_close_token >= 0`, length 1) and multi-token BPE
 * sequences (`think_close_seq[0..think_close_len-1]`, length 2..8): soft additive logit ramp
 * below full progress, then deterministic `Sampler::force_close` at full progress. */
struct CastThinkExitConfig {
    bool    enabled           = false;
    int32_t think_open_token  = -1;     /* < 0 => auto-infer from reasoning.open / tokenizer */
    int32_t think_close_token = -1;     /* < 0 => auto-infer from reasoning.close / tokenizer */
    int32_t think_open_seq[kCastThinkMaxSeq]  = {};
    int32_t think_close_seq[kCastThinkMaxSeq] = {};
    int32_t think_open_len    = 0;      /* 0 => unset/auto-infer; 1..8 => explicit sequence */
    int32_t think_close_len   = 0;      /* 0 => unset/auto-infer; 1..8 => explicit sequence */
    int32_t min_think_tokens  = 2048;   /* hard floor: NEVER fires while t_think < min_think_tokens */
    int32_t pid_gate_index    = 0;      /* 0..kCastMaxTokenGates-1, or -1 to disable PID trigger */
    float   pid_threshold     = 0.15f;  /* minimum committed PID `u` to trigger soft ramp */
    float   pid_full          = 1.0f;   /* PID `u` where ramp reaches full progress / force_close (> pid_threshold) */
    int32_t max_think_tokens      = 0;      /* optional absolute ceiling (0 = disabled); ramps at t_think >= max */
    int32_t reserve_output_tokens = 0;      /* optional adaptive ceiling relative to request max_tokens (0 = disabled) */
    int32_t ramp_tokens           = 256;    /* linear ramp width for smooth paragraph-boundary exit (>= 1) */
    float   bias_start            = 2.0f;   /* starting additive logit boost when triggered */
    float   bias_max              = 15.0f;  /* maximum soft logit boost before full-progress force_close */
    /* Optional HATS Phase 2 turn-adaptive force_close budget overrides (-1 = unset / inherit base,
     * preserving 100% bit-exact legacy flat budgets on existing v1/v2 bundles). */
    int32_t diag_max_think_tokens         = -1; /* when tool_had_error == 1 (e.g. r_diag = 3584) */
    int32_t routine_max_think_tokens      = -1; /* when last_role_is_tool && !tool_had_error (e.g. r_routine = 1536) */
    int32_t diag_reserve_output_tokens    = -1; /* optional reserve_output_tokens override when tool_had_error == 1 */
    int32_t routine_reserve_output_tokens = -1; /* optional reserve_output_tokens override on routine tool turns */
    int32_t diag_min_think_tokens         = -1; /* optional min_think_tokens floor override when tool_had_error == 1 */
    int32_t routine_min_think_tokens      = -1; /* optional min_think_tokens floor override on routine tool turns */
    /* OMNI-ONLY — DO NOT UPSTREAM: Thinking-Only Soft Loop Breaker thresholds (default OFF so
     * existing v3.0.0 runs remain 100% bit-identical until enabled in .hats or CLI/YAML). */
    bool    loop_detect                   = false;  /* enable soft loop detection inside thinking phase */
    int32_t loop_min_think_tokens         = 1024;   /* minimum thinking tokens before detectors activate */
    int32_t loop_window                   = 512;    /* novelty window length (tokens, [64, 1024]) */
    int32_t loop_min_span                 = 32;     /* min verbatim cycle block length L ([16, 256]) */
    int32_t loop_min_repeats              = 3;      /* min non-overlapping repeats of L inside 1024-tok ring */
    float   loop_novelty_threshold        = 0.28f;  /* fire Detector 2 iff unique_4grams < threshold * window */
    int32_t loop_grace_tokens             = 512;    /* Stage-1 brevity-expert grace tokens before Stage 2 */
    int32_t loop_steer_expert             = -1;     /* >= 0 enables Stage-1 brevity expert -> Stage-2 exit */

    bool has_turn_adaptive() const {
        return diag_max_think_tokens >= 0 || routine_max_think_tokens >= 0 ||
               diag_reserve_output_tokens >= 0 || routine_reserve_output_tokens >= 0 ||
               diag_min_think_tokens >= 0 || routine_min_think_tokens >= 0;
    }

    CastThinkExitConfig resolved_for_turn_ctx(uint8_t turn_ctx,
                                              const char** out_bucket = nullptr) const {
        CastThinkExitConfig eff = *this;
        const bool tool_err  = (turn_ctx & kCastTurnCtxToolHadError) != 0u;
        const bool last_tool = (turn_ctx & kCastTurnCtxLastRoleTool) != 0u;
        if (tool_err) {
            if (out_bucket) *out_bucket = "diag";
            if (diag_max_think_tokens >= 0)         eff.max_think_tokens      = diag_max_think_tokens;
            if (diag_reserve_output_tokens >= 0)    eff.reserve_output_tokens = diag_reserve_output_tokens;
            if (diag_min_think_tokens >= 0)         eff.min_think_tokens      = diag_min_think_tokens;
            else if (diag_max_think_tokens > 0 && eff.min_think_tokens > eff.max_think_tokens)
                eff.min_think_tokens = eff.max_think_tokens;
        } else if (last_tool) {
            if (out_bucket) *out_bucket = "routine";
            if (routine_max_think_tokens >= 0)      eff.max_think_tokens      = routine_max_think_tokens;
            if (routine_reserve_output_tokens >= 0) eff.reserve_output_tokens = routine_reserve_output_tokens;
            if (routine_min_think_tokens >= 0)      eff.min_think_tokens      = routine_min_think_tokens;
            else if (routine_max_think_tokens > 0 && eff.min_think_tokens > eff.max_think_tokens)
                eff.min_think_tokens = eff.max_think_tokens;
        } else {
            if (out_bucket) *out_bucket = "default";
        }
        return eff;
    }

    void sanitize() {
        auto norm_seq = [](int32_t* tok, int32_t* seq, int32_t* len) {
            if (*len < 0) *len = 0;
            if (*len > kCastThinkMaxSeq) *len = kCastThinkMaxSeq;
            if (*len > 0) {
                for (int32_t i = 0; i < *len; ++i) {
                    if (seq[i] < 0) { *len = 0; break; }
                }
            }
            if (*len == 0 && *tok >= 0) {
                seq[0] = *tok;
                *len = 1;
            } else if (*len == 1 && *tok < 0) {
                *tok = seq[0];
            } else if (*len > 1) {
                *tok = -1;
            }
        };
        norm_seq(&think_open_token, think_open_seq, &think_open_len);
        norm_seq(&think_close_token, think_close_seq, &think_close_len);
        if (min_think_tokens < 0) min_think_tokens = 0;
        if (pid_gate_index < -1 || pid_gate_index >= kCastMaxTokenGates) pid_gate_index = -1;
        if (!std::isfinite(pid_threshold) || pid_threshold < 0.0f) pid_threshold = 0.0f;
        if (!std::isfinite(pid_full) || pid_full <= pid_threshold) pid_full = pid_threshold + 1.0f;
        if (max_think_tokens < 0) max_think_tokens = 0;
        if (reserve_output_tokens < 0) reserve_output_tokens = 0;
        if (ramp_tokens < 1) ramp_tokens = 1;
        if (!std::isfinite(bias_start) || bias_start < 0.0f) bias_start = 0.0f;
        if (!std::isfinite(bias_max) || bias_max < bias_start) bias_max = bias_start;
        if (diag_max_think_tokens < -1)         diag_max_think_tokens = -1;
        if (routine_max_think_tokens < -1)      routine_max_think_tokens = -1;
        if (diag_reserve_output_tokens < -1)    diag_reserve_output_tokens = -1;
        if (routine_reserve_output_tokens < -1) routine_reserve_output_tokens = -1;
        if (diag_min_think_tokens < -1)         diag_min_think_tokens = -1;
        if (routine_min_think_tokens < -1)      routine_min_think_tokens = -1;
        if (loop_min_think_tokens < 0)          loop_min_think_tokens = 0;
        loop_window      = std::clamp<int32_t>(loop_window, 64, 1024);
        loop_min_span    = std::clamp<int32_t>(loop_min_span, 16, 256);
        loop_min_repeats = std::clamp<int32_t>(loop_min_repeats, 2, 8);
        /* Enforce reachability inside the fixed 1024-token Detector-1 ring buffer. */
        while (loop_min_span * loop_min_repeats > 1024 && loop_min_repeats > 2)
            --loop_min_repeats;
        if (loop_min_span * loop_min_repeats > 1024)
            loop_min_span = 1024 / loop_min_repeats;
        if (!std::isfinite(loop_novelty_threshold) || loop_novelty_threshold < 0.0f)
            loop_novelty_threshold = 0.0f;
        else if (loop_novelty_threshold > 1.0f)
            loop_novelty_threshold = 1.0f;
        if (loop_grace_tokens < 0)  loop_grace_tokens = 0;
        if (loop_steer_expert < -1) loop_steer_expert = -1;
    }
};

/* What a loaded vector keeps on the host, before it is uploaded per rank. `dir` is
 * [n_layers * n_embd] f32, unit rows, row 0 unused (the format has no direction for layer 0);
 * `scales[l]` is |d_l| * user scale, or 0 where the layer is outside the loaded range. */
class Program;
class Vocab;

struct ControlVector {
    std::vector<float> dir;
    std::vector<float> scales;
    std::vector<float> norms;         /* |d_l| for every direction carried, 0 where none */
    int64_t n_embd = 0;
    int64_t n_layers = 0;
    int64_t n_dirs = 0;               /* directions the file carried (47 for the published one) */
    int64_t dir_streams = 1;          /* 1 = broadcast [n_embd], >1 = per-stream [hc * n_embd] */
    int     first = -1, last = -1;    /* inclusive layer range */
    float   user_scale = 1.0f;
    CvecMode mode = CvecMode::Project;
    std::string path;
    uint32_t    artifact_version = 0;  /* >= 1 when loaded from a .hats v1.0 bundle; 0 for legacy GGUF */
    std::string artifact_semver;

    /* Conditional projection (mode == CvecMode::Project, OR embedded auto_refusal inside a CAST .hats). */
    int                condition_layer     = -1;
    float              condition_threshold = 0.0f;
    bool               condition_invert    = false;
    bool               condition_has_mu    = false;
    bool               condition_custom_w  = false; /* true if explicit condition.w tensor was in file */
    std::vector<float> condition_w;                 /* [n_embd] f32 unit-normalized probe direction */
    std::vector<float> condition_mu;                /* [n_embd] f32 optional mean (zeros if !has_mu) */
    /* Optional Rank-2 orthogonal projection basis & dual-mode probe (100% opt-in; empty/false on v1/v2). */
    std::vector<float> dir2;                        /* [n_layers * dir_width()] f32 orthonormal 2nd basis (empty when rank==1) */
    std::vector<float> norms2;                      /* [n_layers] f32 norms of 2nd basis (empty when rank==1) */
    bool               condition_has_probe2   = false;
    int                condition_probe1_layer = -1; /* calibrated layer for probe 1 (preserved across toggle-off) */
    int                condition_probe2_layer = -1; /* layer at which condition_w2 evaluates/was calibrated */
    float              condition_threshold2   = 0.0f;
    bool               condition_invert2    = false;
    bool               condition_has_mu2    = false;
    std::vector<float> condition_w2;                /* [n_embd] f32 unit-normalized 2nd probe direction */
    std::vector<float> condition_mu2;               /* [n_embd] f32 optional 2nd probe mean */
    int                cond_n_slots        = 0;     /* >0 when dir carries the conditional tail arena */
    bool               cond_ext            = false; /* true when dir carries extended cond_tbl + dir2 arena */
    bool               auto_refusal_enabled = false;
    int                auto_refusal_rank    = 1;    /* 1 (legacy) or 2 (rank-2 orthogonal projection) */
    int                auto_refusal_first   = -1;
    int                auto_refusal_last    = -1;
    float              auto_refusal_scale   = 1.0f;

    /* CAST auto-routing package (populated when mode == CvecMode::Cast, or attached alongside slots). */
    bool                     cast_loaded = false;
    int                      cast_router_layer = -1;
    int                      cast_n_routes = 0;
    int                      cast_n_experts = 0;
    int64_t                  cast_dir_streams = 1;    /* 1 = broadcast [n_embd], >1 = per-stream [hc * n_embd] */
    int64_t                  cast_router_streams = 1; /* 1 = stream-mean [n_embd], >1 = full-stream [hc * n_embd] */
    bool                     cast_router_full_stream = false; /* true when router operates on full hc * n_embd state */
    int                      cast_first = -1, cast_last = -1;
    int64_t                  cast_think_after = 24;
    int64_t                  cast_think_ramp_start = 24;
    int64_t                  cast_think_ramp_end = 24;
    float                    cast_prefill_out_boost = 1.0f;
    int32_t                  cast_prefill_suffix_k = 0;
    bool                     cast_reroute_on_think_close = false;
    bool                     cast_per_token_route = false;
    bool                     cast_suppress_steer_on_tools = false; /* opt-in Guard 1: bypass CAST steer on tools/schemas (keeps force_close & auto_refusal) */
    bool                     cast_suspend_in_code_fences = false;  /* opt-in Guard 2: suspend OUTPUT steering inside markdown code fences & <tool_call> */
    std::string              cast_cognitive_softshield_path;       /* optional .hats manifest path to Q4CS0001 soft-shield binary */
    float                    cast_min_margin = 0.0f;
    float                    cast_soft_margin = 0.0f;
    float                    cast_top2_min_score = 0.0f;
    std::vector<std::string> cast_route_names;
    std::vector<std::string> cast_expert_names;
    std::vector<float>       cast_router_data;  /* [(1 + n_routes) * cast_router_width() + 2 * n_routes (+ 1 + ood_rank * cast_router_width())] f32 */
    std::vector<float>       cast_dir_data;     /* [n_layers * n_experts * cast_dir_width()] f32 (pre-scaled) */
    std::vector<int32_t>     cast_rmap;         /* [n_routes * 3 (+ n_experts + n_layers * n_experts * cast_dir_streams when steer_geom)] i32 */
    uint64_t                 cast_salt = 0;

    /* CAST v3+ extensions (all zero/empty on v1/v2 packages -> bit-exact backward compatibility). */
    bool                             cast_has_steer_geom = false; /* true if any expert uses inject_mode != 0 */
    std::vector<int32_t>             cast_expert_inject_mode;     /* [n_experts], 0=additive, 1=norm_preserving, 2=clamped_norm_preserving */
    std::vector<float>               cast_target_proj;            /* [n_layers * n_experts * cast_dir_streams] f32 */
    int                              cast_ood_rank = 0;           /* padded bucket rank in {0,4,8,16,32,48,64,128} */
    int                              cast_ood_raw_rank = 0;       /* original tensor rank R */
    float                            cast_ood_max_dist = 0.0f;    /* tau_ood > 0 enables OOD abstention */
    int                              cast_ood_whiten_mode = 0;    /* 0=none, 1=diag_inv_std, 2=diag_mahalanobis */
    int32_t                          cast_post_tool_token = -1;   /* optional token id marking post-<tool_response> turns */
    int                              cast_gate_layer = -1;        /* < 0 => same as cast_router_layer */
    bool                             cast_gate_full_stream = false; /* true when gate probes operate on hc * n_embd */
    bool                             cast_gate_per_gate_mu = false; /* true when gate_tbl stores K distinct mu vectors */
    std::vector<CastTokenGateConfig> cast_gates;                  /* K <= 4 commit-only Leaky-PID or soft-ramp token gates */
    std::vector<float>               cast_gate_tbl;               /* [80 + (per_gate_mu ? 2*stride : 1+stride) * gw] f32 */
    CastThinkExitConfig              cast_think_exit;             /* Stage-2 zero-KV </think> sampler exit (default off) */
    std::map<std::string, CastThinkExitConfig> cast_think_exit_by_effort; /* optional low/medium/high/xhigh overrides */
    std::vector<int>                 cast_ttc_route_n;            /* optional per-route TTC branch counts [n_routes], each 1..16 */
    std::vector<TtcMode>             cast_ttc_route_mode;         /* optional per-route TTC mode overrides [n_routes] */
    /* OMNI-ONLY: Optional per-route sampling overrides parsed from `.hats` manifest
     * (`routes[i].sampling` or `cast.routes[i].sampling`). Empty on v1 `.hats` bundles. */
    std::vector<HatsRouteSampling>   cast_route_sampling;
    /* HATS Phase 2 extensions (all default false/0/empty -> 100% bit-exact on existing v1/v2 bundles). */
    bool                             cast_has_route_ctx_masks = false;
    std::vector<uint8_t>             cast_route_ctx_required;     /* [n_routes], 4-bit required CastTurnContext mask */
    std::vector<uint8_t>             cast_route_ctx_forbidden;    /* [n_routes], 4-bit forbidden CastTurnContext mask */
    bool                             cast_factorized_output_route = false; /* decouple THINK_ROUTE & OUTPUT_ROUTE */
    uint16_t                         cast_think_route_mask  = 0;  /* bitmask of routes competing in THINK head */
    uint16_t                         cast_output_route_mask = 0;  /* bitmask of routes competing in OUTPUT head */
    float                            cast_output_min_margin = -1.0f; /* < 0 => inherit cast_min_margin */
#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY -- DO NOT UPSTREAM: Activity-Routed DFlash2 Control Vectors (`draft_cvec`).
     * Phase 2A strictly steers post-final-norm `sel_h` (`site_first == site_last == n_draft_layers`).
     * Directions are stored in F32, pre-scaled by `draft_cvec_scale` once at load. */
    bool                             draft_cvec_loaded        = false;
    bool                             draft_cvec_is_cast       = false;
    int                              draft_cvec_n_layers      = 0;    /* L_D in [1, 8] */
    int                              draft_cvec_site_first    = -1;   /* Phase 2A: L_D */
    int                              draft_cvec_site_last     = -1;   /* Phase 2A: L_D */
    int                              draft_cvec_n_routes      = 0;    /* CAST R (0 for manual) */
    int                              draft_cvec_n_experts     = 0;    /* CAST E_d (0 for manual) */
    float                            draft_cvec_scale         = 1.0f;
    int32_t                          draft_cvec_max_output_tok = 0;   /* 0 = unlimited; >0 prefix gate */
    bool                             draft_cvec_override_cast = false;
    std::array<float, kDraftCvecMaxSteps> draft_cvec_pos_scale = {
        1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,
        1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f
    };
    int                              draft_cvec_pos_scale_len = 0;
    std::vector<std::string>         draft_cvec_expert_names;
    std::vector<int32_t>             draft_cvec_rmap;     /* CAST: [R * 3] i32 */
    std::vector<float>               draft_cvec_cast_dir; /* CAST: [n_sites, E_d, n_embd] f32 pre-scaled */
    std::vector<float>               draft_cvec_dir;      /* manual: [n_sites, n_embd] f32 pre-scaled */

    bool has_draft_cvec() const { return draft_cvec_loaded; }
    bool has_draft_cvec_cast() const {
        return draft_cvec_loaded && draft_cvec_is_cast && draft_cvec_n_experts > 0 &&
               !draft_cvec_cast_dir.empty();
    }
    bool has_draft_cvec_manual() const {
        return draft_cvec_loaded && !draft_cvec_is_cast && !draft_cvec_dir.empty();
    }
    bool draft_cvec_phase_agnostic() const {
        if (!has_draft_cvec_cast()) return true;
        for (int r = 0; r < draft_cvec_n_routes; ++r) {
            const size_t base = (size_t) r * 3u;
            if (base + 2u >= draft_cvec_rmap.size()) return false;
            if (draft_cvec_rmap[base] != draft_cvec_rmap[base + 1] ||
                draft_cvec_rmap[base] != draft_cvec_rmap[base + 2])
                return false;
        }
        return true;
    }
#endif

    bool loaded() const { return n_layers > 0 && n_embd > 0; }
    bool has_condition() const {
        return (mode == CvecMode::Project || auto_refusal_enabled) && condition_layer >= 1 &&
               (int64_t) condition_w.size() == n_embd;
    }
    bool has_rank2() const {
        return (mode == CvecMode::Project || auto_refusal_enabled) &&
               !dir2.empty() && (int64_t) dir2.size() == n_layers * dir_width() &&
               (int64_t) norms2.size() == n_layers;
    }
    bool has_condition_probe2() const {
        return has_condition() && condition_has_probe2 &&
               (int64_t) condition_w2.size() == n_embd;
    }
    bool needs_cond_ext() const { return has_rank2() || has_condition_probe2(); }
    bool has_cast() const { return cast_loaded && cast_n_routes > 0 && cast_n_experts > 0; }
    bool has_auto_refusal() const {
        return has_cast() && auto_refusal_enabled && condition_layer >= 1 &&
               (int64_t) condition_w.size() == n_embd;
    }
    bool has_cast_ood() const {
        return has_cast() && (cast_ood_rank > 0 || cast_ood_whiten_mode > 0);
    }
    bool has_cast_gates() const { return has_cast() && !cast_gates.empty() && !cast_gate_tbl.empty(); }
    bool has_cast_ttc_route_n() const { return has_cast() && !cast_ttc_route_n.empty(); }
    bool has_cast_ttc_route_mode() const { return has_cast() && !cast_ttc_route_mode.empty(); }
    bool has_cast_route_sampling() const {
        if (!has_cast()) return false;
        for (const auto& rs : cast_route_sampling)
            if (rs.any()) return true;
        return false;
    }
    bool has_think_exit() const {
        if (!has_cast()) return false;
        if (cast_think_exit.enabled) return true;
        for (const auto& kv : cast_think_exit_by_effort)
            if (kv.second.enabled) return true;
        return false;
    }
    /* OMNI-ONLY — DO NOT UPSTREAM: true if base or any effort-tier think_exit enables
     * thinking-only soft loop detection. */
    bool has_think_loop_detect() const {
        if (!has_cast()) return false;
        if (cast_think_exit.loop_detect) return true;
        for (const auto& kv : cast_think_exit_by_effort)
            if (kv.second.loop_detect) return true;
        return false;
    }
    /* Resolve active Stage-2 </think> exit config for a request's `reasoning_effort` (case-insensitive).
     * Exact keys win first; when unmapped, `xhigh`/`max` fall back to `high` and `minimal` to `low`,
     * then to base `cast_think_exit`. */
    const CastThinkExitConfig& think_exit_for_effort(const std::string& effort) const {
        if (!effort.empty() && !cast_think_exit_by_effort.empty()) {
            std::string lo = effort;
            for (char& c : lo) c = (char) std::tolower((unsigned char) c);
            const auto it = cast_think_exit_by_effort.find(lo);
            if (it != cast_think_exit_by_effort.end()) return it->second;
            if (lo == "xhigh" || lo == "max") {
                const auto hi = cast_think_exit_by_effort.find("high");
                if (hi != cast_think_exit_by_effort.end()) return hi->second;
            } else if (lo == "minimal") {
                const auto mi = cast_think_exit_by_effort.find("low");
                if (mi != cast_think_exit_by_effort.end()) return mi->second;
            }
        }
        return cast_think_exit;
    }
    int64_t dir_width() const { return n_embd * (dir_streams > 1 ? dir_streams : 1); }
    int64_t cast_dir_width() const { return n_embd * (cast_dir_streams > 1 ? cast_dir_streams : 1); }
    int64_t cast_router_width() const {
        return n_embd * (cast_router_full_stream && cast_router_streams > 1 ? cast_router_streams : 1);
    }
    /* Whether layer `l` is steered, i.e. a kernel has something to project. Mirror of the loader's
     * range check, used by the architecture plugin at declare. */
    bool covers(int64_t l) const {
        return loaded() && l >= first && l <= last && l < (int64_t) scales.size() &&
               scales[(size_t) l] != 0.0f;
    }
};

/* Default reasoning_effort -> thinking ceiling ladder (in tokens).
 *   "minimal"        -> 1024
 *   "low"            -> 2048
 *   "medium"         -> 8192
 *   "high" / ""      -> 16384
 *   "xhigh" / "max"  -> 32768
 *   "none" / "off"   -> 0 (unchanged: respects template / no_think)
 *   unknown word     -> -1 */
inline int32_t cast_effort_think_cap_for_level(std::string_view effort) {
    if (effort.empty()) return 16384;
    std::string lo;
    lo.reserve(effort.size());
    for (char c : effort) lo.push_back((char) std::tolower((unsigned char) c));
    if (lo == "none" || lo == "off")   return 0;
    if (lo == "minimal")               return 1024;
    if (lo == "low")                   return 2048;
    if (lo == "medium")                return 8192;
    if (lo == "high")                  return 16384;
    if (lo == "xhigh" || lo == "max")  return 32768;
    return -1;
}

/* Resolve the default reasoning_effort-mapped thinking ceiling, strictly clamped to
 * `max_model_len / 2`.
 *
 * Activates when `cap_enabled` is true AND either:
 *   - `reasoning_effort_explicit` is true (client sent minimal/low/medium/high/xhigh/max), OR
 *   - `!max_tokens_explicit` (client omitted max_tokens or sent -1).
 *
 * Returns 0 (no cap) when disabled, when `reasoning_effort` is "none"/"off", when both
 * `max_tokens_explicit && !reasoning_effort_explicit` (preserving 100% benchmark parity), or
 * when `max_model_len == 1` (`half == 0`, preventing underflow on degenerate tiny contexts). */
inline int32_t cast_resolve_effort_think_cap(std::string_view reasoning_effort,
                                             bool reasoning_effort_explicit,
                                             bool max_tokens_explicit,
                                             int64_t max_model_len,
                                             bool cap_enabled = true) {
    if (!cap_enabled) return 0;
    const int32_t mapped = cast_effort_think_cap_for_level(reasoning_effort);
    if (mapped == 0) return 0; /* "none" / "off" -> unchanged */

    int32_t cap = 0;
    if (reasoning_effort_explicit) {
        if (mapped > 0) {
            cap = mapped;
        } else if (!max_tokens_explicit) {
            cap = 16384;
        } else {
            return 0;
        }
    } else if (!max_tokens_explicit) {
        cap = (mapped > 0) ? mapped : 16384;
    } else {
        return 0;
    }

    if (max_model_len > 0) {
        const int64_t half = max_model_len / 2;
        if (half <= 0) return 0;
        if (half < (int64_t) cap) cap = (int32_t) half;
    }
    return cap;
}

/* Apply a resolved effort thinking cap `eff_cap > 0` as an upper bound onto an already-enabled
 * `CastThinkExitConfig`. Preserves tighter existing `max_think_tokens` ceilings (and leaves
 * `reserve_output_tokens`, `min_think_tokens <= eff_cap`, and `ramp_tokens <= eff_cap / 4`
 * bit-identical so e.g. `max_tokens=16384, max_model_len=32768, reserve=2048` with
 * omitted/`high`/`xhigh` effort has zero drift). */
inline CastThinkExitConfig cast_think_exit_apply_effort_cap(CastThinkExitConfig cfg,
                                                            int32_t eff_cap) {
    if (eff_cap <= 0) return cfg;
    if (cfg.max_think_tokens <= 0 || eff_cap < cfg.max_think_tokens) {
        cfg.max_think_tokens = eff_cap;
        if (cfg.min_think_tokens > eff_cap) cfg.min_think_tokens = eff_cap;
        const int32_t max_ramp = std::max<int32_t>(1, eff_cap / 4);
        if (cfg.ramp_tokens > max_ramp) cfg.ramp_tokens = max_ramp;
    }
    cfg.sanitize();
    return cfg;
}

/* Build a standalone smooth `CastThinkExitConfig` when no `.hats` `think_exit` is active
 * (e.g. stock model without `.hats`, or `.hats` with `think_exit.enabled == false`). */
inline CastThinkExitConfig cast_think_exit_make_effort_only_config(int32_t eff_cap) {
    CastThinkExitConfig cfg{};
    if (eff_cap <= 0) return cfg;
    cfg.enabled               = true;
    cfg.min_think_tokens      = 0;
    cfg.pid_gate_index        = -1;
    cfg.max_think_tokens      = eff_cap;
    cfg.reserve_output_tokens = 0;
    cfg.ramp_tokens           = std::clamp<int32_t>(eff_cap / 4, 1, 256);
    cfg.bias_start            = 2.0f;
    cfg.bias_max              = 15.0f;
    cfg.sanitize();
    return cfg;
}

/* Enable effort-only ceiling on a `.hats` `CastThinkExitConfig` that has `enabled == false`
 * (e.g. `enabled: false, loop_detect: true`), preserving custom `think_open_*`/`think_close_*`,
 * `ramp_tokens`, `bias_start`, `bias_max`, and all `loop_*` settings from the bundle. */
inline CastThinkExitConfig cast_think_exit_enable_effort_on_base(CastThinkExitConfig cfg,
                                                                 int32_t eff_cap) {
    if (eff_cap <= 0) return cfg;
    cfg.enabled               = true;
    cfg.min_think_tokens      = 0;
    cfg.pid_gate_index        = -1;
    cfg.max_think_tokens      = eff_cap;
    cfg.reserve_output_tokens = 0;
    const int32_t max_ramp    = std::clamp<int32_t>(eff_cap / 4, 1, 256);
    if (cfg.ramp_tokens < 1 || cfg.ramp_tokens > max_ramp) cfg.ramp_tokens = max_ramp;
    if (!(cfg.bias_max > 0.0f)) {
        cfg.bias_start = 2.0f;
        cfg.bias_max   = 15.0f;
    }
    cfg.sanitize();
    return cfg;
}

/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Minimum request max_tokens at which short-budget `think_exit` reserve scaling activates when
 * `0 < req_max_tokens <= cfg.reserve_output_tokens`. Below 256 tokens (tiny health-check /
 * classification budgets), reserve scaling stays inactive unless `req_max_tokens > reserve`. */
inline constexpr int64_t kCastThinkExitShortBudgetMinTokens = 256;

/* Resolved adaptive per-request reserve budget shared by `cast_think_exit_boost()` and
 * `Engine::stage_think_exit_rows()` / `issue_ahead()` so short-budget scaling and pipelining
 * pause stay 100% in sync across `<think>`, `[THINK]`, and Muse `<|eom|>`. */
struct CastThinkExitBudget {
    bool    active        = false;
    bool    scaled        = false; /* true iff short-budget 256 <= req_max_tokens <= reserve scaling fired */
    int64_t eff_min_think = 0;
    int64_t eff_reserve   = 0;
    int64_t eff_ramp      = 1;
    int64_t rstart        = 0;
};

inline CastThinkExitBudget cast_think_exit_resolve_budget(const CastThinkExitConfig& cfg,
                                                          int64_t req_max_tokens) {
    CastThinkExitBudget b{};
    const int64_t cfg_min_think = std::max<int64_t>(0, (int64_t) cfg.min_think_tokens);
    const int64_t cfg_ramp      = std::max<int64_t>(1, (int64_t) cfg.ramp_tokens);
    b.eff_min_think             = cfg_min_think;
    b.eff_ramp                  = cfg_ramp;

    if (cfg.reserve_output_tokens <= 0 || req_max_tokens <= 0) return b;

    if (req_max_tokens > (int64_t) cfg.reserve_output_tokens) {
        /* Unscaled path: 100% bit-identical to stock reserve_output_tokens semantics. */
        b.active      = true;
        b.scaled      = false;
        b.eff_reserve = (int64_t) cfg.reserve_output_tokens;
        b.rstart      = std::max<int64_t>(0, req_max_tokens - b.eff_reserve - b.eff_ramp);
        return b;
    }

    if (req_max_tokens >= kCastThinkExitShortBudgetMinTokens) {
        /* OMNI-ONLY short-budget / multi-round scaling: when `256 <= req_max_tokens <= reserve`,
         * reserve half the budget for visible output, cap min_think to a quarter, and clamp the
         * ramp to half the remaining window so `think_exit` smoothly ramps and deterministically
         * closes before `req_max_tokens` runs out. */
        b.active        = true;
        b.scaled        = true;
        b.eff_reserve   = req_max_tokens / 2;
        b.eff_min_think = std::min<int64_t>(cfg_min_think, req_max_tokens / 4);
        const int64_t max_ramp =
            std::max<int64_t>(1, (req_max_tokens - b.eff_reserve - b.eff_min_think) / 2);
        b.eff_ramp = std::min<int64_t>(cfg_ramp, max_ramp);
        b.rstart   = std::max<int64_t>(0, req_max_tokens - b.eff_reserve - b.eff_ramp);
    }
    return b;
}

/* Compute scalar `</think>` logit boost for one sampled row from committed state.
 * Returns 0.0f whenever disabled, outside `<think>`, or untriggered.
 * Combines max progress of:
 *   1. Leaky-PID gate output (`pid_gate_index >= 0 && pid_u >= pid_threshold`), gated by
 *      `t_think >= cfg.min_think_tokens`.
 *   2. Absolute ceiling (`max_think_tokens > 0 && t_think >= max_think_tokens`), gated by
 *      `t_think >= cfg.min_think_tokens`.
 *   3. Adaptive per-request reserve (`cast_think_exit_resolve_budget()`):
 *      - Unscaled (`req_max_tokens > reserve_output_tokens`): gated by `t_think >= cfg.min_think_tokens`
 *        (100% bit-identical to pre-v3.1.0 behavior).
 *      - Scaled (`256 <= req_max_tokens <= reserve_output_tokens`): evaluated directly on
 *        `gen >= bud.rstart` (note `bud.rstart >= bud.eff_min_think` mathematically whenever
 *        `gen == t_think`, and when preamble/header tokens make `gen > t_think`, this ensures
 *        deterministic close before `req_max_tokens` runs out instead of dying with `vis=0`).
 * When `out_progress != nullptr`, writes the combined ramp progress in `[0, 1]` (or `0.0f` when
 * untriggered/disabled). `bias_max <= 0.0f` disables both soft boosting and full-progress forcing. */
inline float cast_think_exit_boost(const CastThinkExitConfig& cfg, bool in_think, int64_t t_think,
                                   float pid_u, float pid_u_max = 1.0f,
                                   int64_t t_generated = -1, int64_t req_max_tokens = 0,
                                   float* out_progress = nullptr) {
    if (out_progress) *out_progress = 0.0f;
    if (!cfg.enabled || !in_think || cfg.bias_max <= 0.0f) return 0.0f;
    const CastThinkExitBudget bud = cast_think_exit_resolve_budget(cfg, req_max_tokens);
    const int64_t cfg_min_think   = std::max<int64_t>(0, (int64_t) cfg.min_think_tokens);
    const bool above_cfg_min      = (t_think >= cfg_min_think);

    bool triggered = false;
    float progress = 0.0f;
    const float ramp_denom = (float) std::max<int32_t>(1, cfg.ramp_tokens);
    if (above_cfg_min && cfg.pid_gate_index >= 0 && std::isfinite(pid_u) &&
        pid_u >= cfg.pid_threshold) {
        triggered = true;
        const float hi = (cfg.pid_full > cfg.pid_threshold)
                             ? cfg.pid_full
                             : std::max(pid_u_max, cfg.pid_threshold + 1.0f);
        const float denom = std::max(1e-6f, hi - cfg.pid_threshold);
        const float p_pid = std::clamp((pid_u - cfg.pid_threshold) / denom, 0.0f, 1.0f);
        if (p_pid > progress) progress = p_pid;
    }
    if (above_cfg_min && cfg.max_think_tokens > 0 && t_think >= (int64_t) cfg.max_think_tokens) {
        triggered = true;
        const float p_tok =
            std::clamp((float) (t_think - (int64_t) cfg.max_think_tokens) / ramp_denom, 0.0f, 1.0f);
        if (p_tok > progress) progress = p_tok;
    }
    if (bud.active && (bud.scaled || above_cfg_min)) {
        const int64_t gen = (t_generated >= 0) ? t_generated : t_think;
        if (gen >= bud.rstart) {
            triggered = true;
            const float res_denom = (float) std::max<int64_t>(1, bud.eff_ramp);
            const float p_res = std::clamp((float) (gen - bud.rstart) / res_denom, 0.0f, 1.0f);
            if (p_res > progress) progress = p_res;
        }
    }
    if (!triggered) return 0.0f;
    if (out_progress) *out_progress = progress;
    return cfg.bias_start + progress * (cfg.bias_max - cfg.bias_start);
}

/* Grammar-safe logit nudge: adds `boost` to `think_close_tok` ONLY when finite (`-inf` / `NaN`
 * masks are NEVER overridden) and within this rank's vocabulary shard `[vocab_off, vocab_off+n)`. */
inline bool cast_think_exit_apply_logit(float* row_logits, int64_t n_vocab_local,
                                        int64_t vocab_off, int32_t think_close_tok, float boost) {
    if (!row_logits || boost <= 0.0f || !std::isfinite(boost) || n_vocab_local <= 0) return false;
    if ((int64_t) think_close_tok < vocab_off ||
        (int64_t) think_close_tok >= vocab_off + n_vocab_local)
        return false;
    const int64_t loc = (int64_t) think_close_tok - vocab_off;
    if (!std::isfinite(row_logits[loc])) return false;
    row_logits[loc] += boost;
    return true;
}

struct CastFenceVocab;

/* Pre-scan a loaded Vocab once at startup to build the compact Guard-2 table flagging tokens
 * containing newlines, backticks, pure leading whitespace, or <tool_call> / </tool_call> markers. */
std::shared_ptr<CastFenceVocab> cast_build_fence_vocab(const std::shared_ptr<const Vocab>& vocab);

/* Auto-resolve `<think>` / `</think>` token sequences from a loaded Vocab (supporting both
 * single special token IDs and multi-token BPE/SPM sequences up to `kCastThinkMaxSeq`).
 * Checks exact single-token lookup first, then tokenizes both `"\n" + tag + "\n"` (stripping
 * leading/trailing newline tokens when they decode cleanly back to `tag`, avoiding BOS metaspace
 * artifacts) and raw `tag`. Returns true if a non-empty close sequence was resolved. */
bool cast_resolve_think_sequences(const std::shared_ptr<const Vocab>& vocab,
                                  const std::string& open_tag, const std::string& close_tag,
                                  ReasoningSpan* out_span);

/* Resolve the effective ReasoningSpan for a request under CAST / Stage-2 think_exit, combining
 * explicit `cfg.think_close_seq` / `cfg.think_close_token`, per-request `req_span`, and the
 * engine's auto-resolved `default_span` while validating every token id against `n_vocab`. */
inline ReasoningSpan cast_think_exit_resolve_span(const CastThinkExitConfig& cfg,
                                                  const ReasoningSpan& req_span,
                                                  const ReasoningSpan& default_span,
                                                  int64_t n_vocab) {
    ReasoningSpan out = req_span;
    auto valid_tok = [&](int32_t t) -> bool {
        return t >= 0 && (n_vocab <= 0 || t < n_vocab);
    };
    auto valid_seq = [&](const int32_t* seq, int len) -> bool {
        if (!seq || len <= 0 || len > kReasoningMaxSeq) return false;
        for (int i = 0; i < len; ++i)
            if (!valid_tok(seq[i])) return false;
        return true;
    };
    auto copy_close_checked = [&](const ReasoningSpan& src) -> bool {
        const int cl = src.effective_close_len();
        int32_t tmp[kReasoningMaxSeq];
        for (int i = 0; i < cl; ++i) tmp[i] = src.effective_close_tok(i);
        if (!valid_seq(tmp, cl)) return false;
        out.close = (cl == 1) ? src.close : -1;
        out.set_close_seq(tmp, cl, /*update_single=*/false);
        for (uint8_t i = 0; i < src.close_first_alt_n; ++i)
            if (valid_tok(src.close_first_alt[i])) out.add_close_first_alt(src.close_first_alt[i]);
        for (uint8_t i = 0; i < src.close_last_alt_n; ++i)
            if (valid_tok(src.close_last_alt[i])) out.add_close_last_alt(src.close_last_alt[i]);
        return true;
    };
    auto copy_open_checked = [&](const ReasoningSpan& src) -> bool {
        const int ol = src.effective_open_len();
        int32_t tmp[kReasoningMaxSeq];
        for (int i = 0; i < ol; ++i) tmp[i] = src.effective_open_tok(i);
        if (!valid_seq(tmp, ol)) return false;
        out.open = (ol == 1) ? src.open : -1;
        out.set_open_seq(tmp, ol, /*update_single=*/false);
        for (uint8_t i = 0; i < src.open_first_alt_n; ++i)
            if (valid_tok(src.open_first_alt[i])) out.add_open_first_alt(src.open_first_alt[i]);
        for (uint8_t i = 0; i < src.open_last_alt_n; ++i)
            if (valid_tok(src.open_last_alt[i])) out.add_open_last_alt(src.open_last_alt[i]);
        return true;
    };
    /* Close sequence priority: explicit cfg > request span > engine default span. */
    if (cfg.think_close_len > 0 && valid_seq(cfg.think_close_seq, cfg.think_close_len)) {
        out.close = (cfg.think_close_len == 1) ? cfg.think_close_seq[0] : -1;
        out.set_close_seq(cfg.think_close_seq, cfg.think_close_len);
    } else if (valid_tok(cfg.think_close_token)) {
        out.close = cfg.think_close_token;
        out.set_close_seq(&cfg.think_close_token, 1);
    } else if (req_span.has_close_seq()) {
        if (!copy_close_checked(req_span)) {
            out.close = -1;
            out.set_close_seq(nullptr, 0, false);
        }
    } else if (default_span.has_close_seq()) {
        if (!copy_close_checked(default_span)) {
            out.close = -1;
            out.set_close_seq(nullptr, 0, false);
        }
    }
    /* Open sequence priority: explicit cfg > request span > engine default span. */
    if (cfg.think_open_len > 0 && valid_seq(cfg.think_open_seq, cfg.think_open_len)) {
        out.open = (cfg.think_open_len == 1) ? cfg.think_open_seq[0] : -1;
        out.set_open_seq(cfg.think_open_seq, cfg.think_open_len);
    } else if (valid_tok(cfg.think_open_token)) {
        out.open = cfg.think_open_token;
        out.set_open_seq(&cfg.think_open_token, 1);
    } else if (req_span.effective_open_len() > 0) {
        if (!copy_open_checked(req_span)) {
            out.open = -1;
            out.set_open_seq(nullptr, 0, false);
        }
    } else if (default_span.effective_open_len() > 0) {
        if (!copy_open_checked(default_span)) {
            out.open = -1;
            out.set_open_seq(nullptr, 0, false);
        }
    }
    return out;
}

/* Per-row Stage-2 think_exit action planned for a single logit row (plain or speculative). */
struct CastThinkExitRowAction {
    int32_t row   = 0;
    int32_t tok   = -1;
    float   boost = 0.0f;  /* > 0 => additive logit bias when !force */
    bool    force = false; /* true => deterministic Sampler::force_close(row, tok) */
};

/* Plan Stage-2 think_exit actions across `n_pos = 1 + n_spec` speculative rows of one sequence.
 * - Single-token (`close_len == 1`):
 *   - During soft ramp (`progress < 1.0`): emits additive logit boost (`force = false`).
 *   - At full progress (`progress >= 1.0`): sets bit `k` in `*out_full_force_mask` and
 *     deterministically forces `close_seq[0]` via `Sampler::force_close` (respecting grammar and
 *     `suppress_tokens`), leaving post-close speculative rows unforced.
 * - Multi-token (`close_len > 1`):
 *   - If `force_pos > 0` (already mid-close on committed output): deterministically forces
 *     `close_seq[force_pos]` on row 0 and advances through matching speculative drafts so forced
 *     close tokens are never dropped or duplicated, then leaves post-close rows unforced!
 *   - If `force_pos == 0`:
 *     - During soft ramp (`progress < 1.0`): NEVER forces (`force = false`, `full_force_mask`
 *       bit stays 0), only nudging `close_seq[0]` when `close_matched == 0` so natural non-think
 *       closing tags like `</div>` / `</code>` / `</tool_call>` are never hijacked!
 *     - Once full progress (`progress >= 1.0`) is reached: sets bit `k` in `*out_full_force_mask`
 *       and deterministically forces `close_seq[matched]` (or `close_seq[0]` when `matched == 0`)
 *       so speculative and plain steps finish `</think>` cleanly without drop or duplication!
 * Returns true if think_exit was active/triggered for this sequence on this step. */
inline bool cast_think_exit_plan_rows(const CastThinkExitConfig& cfg,
                                      const ReasoningSpan& span_in,
                                      const std::vector<int32_t>& prompt,
                                      const std::vector<int32_t>& output,
                                      uint8_t force_pos,
                                      float pid_u, float gate_u_max, int64_t req_max_tokens,
                                      int32_t first_row, int n_pos,
                                      const int32_t* draft, int n_draft,
                                      const int32_t* draft_parent, bool spec_is_tree,
                                      std::vector<CastThinkExitRowAction>* out_actions,
                                      uint8_t* out_base_matched = nullptr,
                                      uint64_t* out_full_force_mask = nullptr,
                                      ReasoningCount* out_base_rc = nullptr) {
    if (out_base_matched) *out_base_matched = 0;
    if (out_full_force_mask) *out_full_force_mask = 0;
    if (out_base_rc) *out_base_rc = ReasoningCount{};
    if (!cfg.enabled || !span_in.has_close_seq() || n_pos <= 0) return false;
    const int clen = span_in.effective_close_len();
    if (clen <= 0) return false;

    ReasoningSpan span = span_in;
    if (!span.starts_open) {
        if (!reasoning_prompt_closed_think(prompt, span) &&
            reasoning_prompt_starts_open(prompt, span))
            span.starts_open = true;
    }

    ReasoningCount base_rc;
    base_rc.start(span);
    for (size_t oi = 0; oi < output.size(); ++oi) {
        base_rc.push(span, output[oi]);
        if (base_rc.st == ReasoningCount::Done) break;
    }
    if (out_base_matched) *out_base_matched = base_rc.close_matched;
    if (out_base_rc) *out_base_rc = base_rc;
    if (base_rc.st == ReasoningCount::Done) return false;

    const uint8_t cur_fp = (clen > 1 && force_pos > 0 && (int)force_pos < clen) ? force_pos : 0;
    bool any_active = (cur_fp > 0);
    uint64_t ff_mask = 0;

    for (int k = 0; k < n_pos; ++k) {
        ReasoningCount cur = base_rc;
        int32_t anc[64];
        int dk = 0;
        if (k > 0 && draft && n_draft > 0) {
            if (spec_is_tree && draft_parent) {
                int32_t chain[64];
                int cl = 0;
                int node = k;
                while (node > 0 && node <= n_draft && cl < 64) {
                    chain[cl++] = draft[node - 1];
                    const int pnode = draft_parent[node - 1];
                    node = (pnode < 0 || pnode >= node) ? node - 1 : pnode;
                }
                for (int ci = cl - 1; ci >= 0; --ci) anc[dk++] = chain[ci];
            } else {
                const int lim = std::min(k, n_draft);
                for (int di = 0; di < lim && dk < 64; ++di) anc[dk++] = draft[di];
            }
            for (int di = 0; di < dk && cur.st != ReasoningCount::Done; ++di)
                cur.push(span, anc[di]);
        }

        const bool in_think = (cur.st == ReasoningCount::Think) ||
                              (cur.st == ReasoningCount::Lead && output.empty() && k == 0 &&
                               span.starts_open);
        if (!in_think) continue;

        if (clen == 1) {
            /* Single-token path (Qwen3.8 / Gemma 4): soft additive logit ramp while
             * `progress < 1.0`, then deterministic `Sampler::force_close` at full progress
             * (`progress >= 1.0`) so triggered prompts close cleanly (subject to grammar and
             * `suppress_tokens` admissibility and the `min_think_tokens` floor). */
            const int64_t t_think = (cur.st == ReasoningCount::Think) ? cur.body : 0;
            const int64_t t_gen   = (int64_t)output.size() + (int64_t)dk;
            float progress = 0.0f;
            const float boost = cast_think_exit_boost(cfg, true, t_think, pid_u, gate_u_max,
                                                      t_gen, req_max_tokens, &progress);
            if (boost > 0.0f) {
                any_active = true;
                const bool full_force = (progress >= 1.0f - 1e-6f);
                if (full_force && k < 64) ff_mask |= (1ull << (unsigned)k);
                if (out_actions)
                    out_actions->push_back(CastThinkExitRowAction{
                        first_row + k, span.effective_close_tok(0),
                        full_force ? 0.0f : boost, full_force });
            }
            continue;
        }

        /* Multi-token BPE path (`clen > 1`). */
        if (cur_fp > 0) {
            /* Deterministically finish remaining forced close tokens `cur_fp .. clen - 1`. */
            int pos = (int)cur_fp;
            bool path_ok = true;
            for (int di = 0; di < dk; ++di) {
                if (pos < clen && span.matches_close_pos(pos, anc[di])) {
                    ++pos;
                } else {
                    path_ok = false;
                    break;
                }
            }
            if (path_ok && pos < clen) {
                if (k < 64) ff_mask |= (1ull << (unsigned)k);
                if (out_actions)
                    out_actions->push_back(
                        CastThinkExitRowAction{ first_row + k, span.effective_close_tok(pos), 0.0f, true });
            }
            continue;
        }

        /* Not yet mid-forced-close on committed output (`cur_fp == 0`). */
        const int64_t t_think = (cur.st == ReasoningCount::Think) ? cur.body : 0;
        const int64_t t_gen   = (int64_t)output.size() + (int64_t)dk;
        float progress = 0.0f;
        const float boost = cast_think_exit_boost(cfg, true, t_think, pid_u, gate_u_max,
                                                  t_gen, req_max_tokens, &progress);
        if (!(boost > 0.0f)) continue;
        any_active = true;

        const int matched = (int)cur.close_matched;
        const bool full_force = (progress >= 1.0f - 1e-6f);
        if (full_force) {
            /* Full exit ramp reached: deterministically force `close_seq[matched]` (or `close_seq[0]`)
             * and record bit `k` in `ff_mask` so commit latches continuation ONLY for full-force rows. */
            if (k < 64) ff_mask |= (1ull << (unsigned)k);
            const int idx = (matched > 0 && matched < clen) ? matched : 0;
            if (out_actions)
                out_actions->push_back(
                    CastThinkExitRowAction{ first_row + k, span.effective_close_tok(idx), 0.0f, true });
        } else if (matched == 0) {
            /* Soft ramp: gently nudge `close_seq[0]` upward without forcing. Never hijack an
             * already-started `</` prefix (e.g. `</div>`, `</code>`, `</tool_call>`) during soft ramp. */
            if (out_actions)
                out_actions->push_back(
                    CastThinkExitRowAction{ first_row + k, span.effective_close_tok(0), boost, false });
        }
    }
    if (out_full_force_mask) *out_full_force_mask = ff_mask;
    return any_active;
}

/* Advance per-sequence `think_exit_force_pos` across the newly committed tokens `new_toks[0..n-1]`
 * after `sched_.commit(res)`. `full_force_mask` bit `row_indices[i]` (defaulting to `i`) indicates
 * whether the logit row that produced `new_toks[i]` had reached full-force mode; soft-ramp and
 * below-`min_think_tokens` rows never latch `force_pos > 0`. Returns the new `force_pos` in
 * `0 .. close_len - 1` (0 when idle or once `close_seq` completes and transitions out of think). */
inline uint8_t cast_think_exit_advance_force_pos(const ReasoningSpan& span,
                                                 uint8_t prev_force_pos,
                                                 const ReasoningCount& base_rc,
                                                 uint64_t full_force_mask,
                                                 const int32_t* new_toks,
                                                 int n_new,
                                                 const int32_t* row_indices = nullptr) {
    const int clen = span.effective_close_len();
    if (clen <= 1 || !new_toks || n_new <= 0) return 0;
    int fp = (prev_force_pos > 0 && (int)prev_force_pos < clen) ? (int)prev_force_pos : 0;
    ReasoningCount cur = base_rc;

    for (int i = 0; i < n_new; ++i) {
        const int32_t tok = new_toks[i];
        const int ridx = row_indices ? row_indices[i] : i;
        const bool row_ff = (ridx >= 0 && ridx < 64) && (((full_force_mask >> (unsigned)ridx) & 1ull) != 0);
        cur.push(span, tok);
        if (cur.st == ReasoningCount::Done) return 0;
        if (fp > 0) {
            if (span.matches_close_pos(fp, tok)) {
                ++fp;
                if (fp >= clen) return 0;
            } else {
                /* Grammar or unexpected divergence: drop forced continuation unless this row
                 * itself was full-force and restarted a valid close prefix. */
                fp = (row_ff && cur.st == ReasoningCount::Think && cur.close_matched > 0)
                         ? (int)cur.close_matched : 0;
            }
            continue;
        }
        if (row_ff && cur.st == ReasoningCount::Think && cur.close_matched > 0) {
            fp = (int)cur.close_matched;
        }
    }
    return (uint8_t)fp;
}

/* Muse Glimmer 1.5 (`RAD_CHAT_ARGS_MUSE`) channel-aware Stage-2 `think_exit` state machine.
 *
 * Tracks exact control-token boundaries (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`) and
 * strict channel headers (`[ws]* (<|start|> [hws]* assistant [hws]+)* to=self`) so `think_exit`
 * activates ONLY while inside a `to=self<|message|>` reasoning channel, smoothly biases and
 * force-closes `<|eom|>` (Muse 1.5 token ID 200007), and flips `in_self = false` immediately on
 * `<|eom|>` so `to=user`, `to=commentary`, and `to=<tool>` ATEM channels are NEVER truncated. */
struct CastMuseChannelInfo {
    int32_t eom_tok   = -1;   /* <|eom|>     (Muse 1.5: 200007) */
    int32_t msg_tok   = -1;   /* <|message|> (Muse 1.5: 200023) */
    int32_t start_tok = -1;   /* <|start|>   (Muse 1.5: 200022) */
    int32_t eot_tok   = -1;   /* <|eot|>     (Muse 1.5: 200008) */
    /* Decoded pieces of all non-control tokens that can legally appear inside a `to=self`
     * channel header (whitespace and substrings of `"assistant to=self"`). Any other token in
     * `Header` state immediately marks the header non-self in O(1). */
    std::unordered_map<int32_t, std::string> header_pieces;

    bool valid() const { return eom_tok >= 0 && msg_tok >= 0; }
};

/* Build `CastMuseChannelInfo` once at engine bringup from a loaded `Vocab`. Returns true iff
 * both `<|eom|>` and `<|message|>` control tokens were resolved. */
bool cast_build_muse_channel_info(const std::shared_ptr<const Vocab>& vocab,
                                  CastMuseChannelInfo* out);

/* Exact Muse `to=self` header predicate matching `chatparse.cpp::muse_parse_header`:
 *   [ws]* ( "<|start|>" [hws]* "assistant" ( "<|start|>" | [hws]+ ) )* "to=self"
 * Rejects any trailing bytes/spaces/suffixes (`to=self_tool`, `to=selfie`, `to=self `). */
inline bool cast_muse_header_is_self(std::string_view hdr) {
    auto is_ws = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    size_t i = 0;
    const size_t n = hdr.size();
    while (i < n && is_ws((unsigned char) hdr[i])) ++i;
    static constexpr std::string_view kStart = "<|start|>";
    static constexpr std::string_view kAsst  = "assistant";
    while (i < n && hdr[i] == '<') {
        if (n - i < kStart.size() || hdr.substr(i, kStart.size()) != kStart) return false;
        i += kStart.size();
        while (i < n && (hdr[i] == ' ' || hdr[i] == '\t')) ++i;
        if (n - i < kAsst.size() || hdr.substr(i, kAsst.size()) != kAsst) return false;
        i += kAsst.size();
        if (i < n && hdr[i] == '<') continue;
        if (i == n || (hdr[i] != ' ' && hdr[i] != '\t')) return false;
        while (i < n && (hdr[i] == ' ' || hdr[i] == '\t')) ++i;
        if (i < n && hdr[i] == '<') continue;
        break;
    }
    static constexpr std::string_view kToSelf = "to=self";
    return (n - i == kToSelf.size()) && (hdr.substr(i, kToSelf.size()) == kToSelf);
}

/* True iff `hdr` is strictly `[ws]* ("<|start|>" [hws]* "assistant" [hws]*)+` (with at least
 * one `<|start|>assistant` and nothing trailing). Used by `start_from_prompt()` so a standard
 * generation prompt ending at `<|start|>assistant` resets `hdr_buf` cleanly (accepting both
 * `" to=self<|message|>"` and `"to=self<|message|>"`), while partial channel headers like
 * `...<|start|>assistant to=self`, `...<|start|>assistant to=`, or `...<|start|>user` are
 * preserved intact across the prompt/output boundary. */
inline bool cast_muse_is_bare_assistant_prefix(std::string_view hdr) {
    auto is_ws = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    size_t i = 0;
    const size_t n = hdr.size();
    while (i < n && is_ws((unsigned char) hdr[i])) ++i;
    if (i == n) return false;
    static constexpr std::string_view kStart = "<|start|>";
    static constexpr std::string_view kAsst  = "assistant";
    int count = 0;
    while (i < n && hdr[i] == '<') {
        if (n - i < kStart.size() || hdr.substr(i, kStart.size()) != kStart) return false;
        i += kStart.size();
        while (i < n && (hdr[i] == ' ' || hdr[i] == '\t')) ++i;
        if (n - i < kAsst.size() || hdr.substr(i, kAsst.size()) != kAsst) return false;
        i += kAsst.size();
        ++count;
        if (i < n && hdr[i] == '<') continue;
        while (i < n && (hdr[i] == ' ' || hdr[i] == '\t')) ++i;
    }
    return count > 0 && i == n;
}

struct CastMuseChannelState {
    enum State : uint8_t { Header = 0, InSelf = 1, InOther = 2 };
    State   st        = Header;
    int64_t self_body = 0;   /* cumulative generated tokens inside to=self for this turn */
    bool    hdr_bad   = false;
    uint8_t hdr_len   = 0;
    char    hdr_buf[96] = {};

    void reset() {
        st        = Header;
        self_body = 0;
        hdr_bad   = false;
        hdr_len   = 0;
    }

    void append_hdr(std::string_view piece) {
        if (hdr_bad || piece.empty()) return;
        if (piece.size() > sizeof(hdr_buf) - (size_t) hdr_len) {
            hdr_bad = true;
            return;
        }
        std::memcpy(hdr_buf + hdr_len, piece.data(), piece.size());
        hdr_len = (uint8_t)((size_t) hdr_len + piece.size());
    }

    void start_from_prompt(const CastMuseChannelInfo& info, const std::vector<int32_t>& prompt) {
        reset();
        if (!info.valid() || prompt.empty()) return;

        size_t anchor = 0;
        for (size_t i = prompt.size(); i-- > 0;) {
            const int32_t t = prompt[i];
            if (t == info.eom_tok || (info.eot_tok >= 0 && t == info.eot_tok)) {
                anchor = i + 1;
                break;
            }
            if (info.start_tok >= 0 && t == info.start_tok) {
                anchor = i;
                break;
            }
        }

        size_t msg_idx = prompt.size();
        for (size_t i = anchor; i < prompt.size(); ++i) {
            if (prompt[i] == info.msg_tok) {
                msg_idx = i;
                break;
            }
        }
        if (msg_idx == prompt.size()) {
            /* Replay any tokens after anchor so partial headers (`...<|start|>assistant to=self`,
             * `...<|start|>assistant to=`, `...<|start|>user`) stay intact across the prompt
             * boundary, resetting `hdr_buf` ONLY for a bare `<|start|>assistant` generation prompt. */
            for (size_t i = anchor; i < prompt.size(); ++i) push(info, prompt[i]);
            if (st == Header && !hdr_bad &&
                cast_muse_is_bare_assistant_prefix(std::string_view(hdr_buf, hdr_len))) {
                hdr_len = 0;
            }
            self_body = 0;
            return;
        }

        for (size_t i = anchor; i <= msg_idx; ++i) push(info, prompt[i]);
        self_body = 0;
    }

    void push(const CastMuseChannelInfo& info, int32_t tok) {
        if (!info.valid()) return;
        if (tok == info.eom_tok || (info.eot_tok >= 0 && tok == info.eot_tok)) {
            st      = Header;
            hdr_len = 0;
            hdr_bad = false;
            return;
        }
        if (info.start_tok >= 0 && tok == info.start_tok) {
            if (st != Header || hdr_bad) {
                st      = Header;
                hdr_len = 0;
                hdr_bad = false;
            }
            append_hdr("<|start|>");
            return;
        }
        if (st == InSelf) {
            ++self_body;
            return;
        }
        if (st == InOther) return;

        /* st == Header */
        if (tok == info.msg_tok) {
            if (!hdr_bad && cast_muse_header_is_self(std::string_view(hdr_buf, hdr_len)))
                st = InSelf;
            else
                st = InOther;
            hdr_len = 0;
            hdr_bad = false;
            return;
        }
        if (!hdr_bad) {
            const auto it = info.header_pieces.find(tok);
            if (it != info.header_pieces.end())
                append_hdr(it->second);
            else
                hdr_bad = true;
        }
    }

    bool in_self() const { return st == InSelf; }
};

/* Plan Stage-2 `think_exit` actions across `n_pos = 1 + n_spec` rows for Muse Glimmer 1.5.
 * Activates strictly inside `to=self<|message|>`, ramps additive logit bias on `<|eom|>`,
 * deterministically forces `<|eom|>` at full progress (`progress >= 1.0`), and immediately stops
 * biasing once `<|eom|>` is emitted so `to=user` / `to=commentary` / `to=<tool>` stay untouched. */
inline bool cast_think_exit_plan_rows_muse(const CastThinkExitConfig& cfg,
                                           const CastMuseChannelInfo& info,
                                           const std::vector<int32_t>& prompt,
                                           const std::vector<int32_t>& output,
                                           float pid_u, float gate_u_max, int64_t req_max_tokens,
                                           int32_t first_row, int n_pos,
                                           const int32_t* draft, int n_draft,
                                           const int32_t* draft_parent, bool spec_is_tree,
                                           std::vector<CastThinkExitRowAction>* out_actions,
                                           bool* out_base_in_self = nullptr,
                                           int64_t* out_base_self_body = nullptr,
                                           CastMuseChannelState::State* out_base_state = nullptr) {
    if (out_base_in_self) *out_base_in_self = false;
    if (out_base_self_body) *out_base_self_body = 0;
    if (out_base_state) *out_base_state = CastMuseChannelState::Header;
    if (!cfg.enabled || !info.valid() || n_pos <= 0) return false;

    CastMuseChannelState base;
    base.start_from_prompt(info, prompt);
    for (int32_t tok : output) base.push(info, tok);
    if (out_base_in_self) *out_base_in_self = base.in_self();
    if (out_base_self_body) *out_base_self_body = base.self_body;
    if (out_base_state) *out_base_state = base.st;

    bool any_active = false;
    std::vector<int32_t> deep_chain;
    for (int k = 0; k < n_pos; ++k) {
        CastMuseChannelState cur = base;
        int dk = 0;
        if (k > 0 && draft && n_draft > 0) {
            if (spec_is_tree && draft_parent) {
                int32_t chain[64];
                int cl = 0;
                int node = k;
                deep_chain.clear();
                while (node > 0 && node <= n_draft) {
                    if (cl < 64 && deep_chain.empty()) {
                        chain[cl++] = draft[node - 1];
                    } else {
                        if (deep_chain.empty()) deep_chain.assign(chain, chain + cl);
                        deep_chain.push_back(draft[node - 1]);
                        if ((int) deep_chain.size() > n_draft) break; /* cycle guard */
                    }
                    const int pnode = draft_parent[node - 1];
                    node = (pnode < 0 || pnode >= node) ? node - 1 : pnode;
                }
                if (deep_chain.empty()) {
                    for (int ci = cl - 1; ci >= 0; --ci) cur.push(info, chain[ci]);
                    dk = cl;
                } else {
                    for (size_t ci = deep_chain.size(); ci-- > 0;) cur.push(info, deep_chain[ci]);
                    dk = (int) deep_chain.size();
                }
            } else {
                const int lim = std::min(k, n_draft);
                for (int di = 0; di < lim; ++di) cur.push(info, draft[di]);
                dk = lim;
            }
        }

        if (!cur.in_self()) continue;

        const int64_t t_think = cur.self_body;
        const int64_t t_gen   = (int64_t) output.size() + (int64_t) dk;
        float progress = 0.0f;
        const float boost = cast_think_exit_boost(cfg, true, t_think, pid_u, gate_u_max,
                                                  t_gen, req_max_tokens, &progress);
        if (boost > 0.0f) {
            any_active = true;
            const bool full_force = (progress >= 1.0f - 1e-6f);
            if (out_actions) {
                out_actions->push_back(CastThinkExitRowAction{
                    first_row + k, info.eom_tok,
                    full_force ? 0.0f : boost, full_force });
            }
        }
    }
    return any_active;
}

/* One rank's contiguous GPU allocation for CAST tables:
 * [dir | router | rmap | seq_route | (optional ood_dist) | (optional gate_state, gate_scores, gate_u, gate_tbl)]. */
struct CastDevice {
    void*          base = nullptr;
    const float*   dir = nullptr;
    const float*   router = nullptr;
    const int32_t* rmap = nullptr;
    int32_t*       seq_route = nullptr;
    int32_t*       seq_out_route = nullptr; /* non-null only when cast_factorized_output_route == true */
    /* Total int32 elements addressable from `seq_route` (exported in low 32 bits of
     * `RadControlVector::cast_max_slots`). Legacy non-factorized bundles stay `256 + 4096`;
     * factorized bundles extend past `seq_out_route + fact_meta[16]` while `rad_block_hc.h` and
     * all kernels clamp per-token routing `tok_cap` to `HC_CAST_PER_TOK_CAP = 4096`. */
    int64_t        seq_total_elems = kCastMaxSeqSlots + kCastPerTokCap;
    float*         ood_dist = nullptr;
    float*         gate_state = nullptr;
    float*         gate_scores = nullptr;
    float*         gate_u = nullptr;
    const float*   gate_tbl = nullptr;
    int64_t        bytes = 0;
};

/* Pending per-card persisted OUTPUT_ROUTE upload staged by d_cast_on_rows on warm tool turns. */
struct CastOutRouteSeed {
    int32_t  card      = -1;
    uint64_t seq       = 0;
    int32_t  out_route = -1;
};

/* Bounded O(1) LRU cache mapping `cast_last_user_hash -> packed OUTPUT_ROUTE` so multi-turn
 * tool-calling sessions preserve the user turn's OUTPUT register route (e.g., prose_de) across
 * subsequent role:tool turns with 0 extra prefill compute and 100% KV prefix-cache preservation. */
class CastOutRouteCache {
public:
    explicit CastOutRouteCache(size_t cap = kCastOutRouteCacheCap) : cap_(cap > 0 ? cap : 1) {}

    bool get(uint64_t key, int32_t* out_val) {
        if (key == 0) return false;
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        if (out_val) *out_val = it->second->second;
        return true;
    }

    void put(uint64_t key, int32_t val) {
        if (key == 0) return;
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = val;
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        if (lru_.size() >= cap_) {
            const uint64_t old_k = lru_.back().first;
            lru_.pop_back();
            map_.erase(old_k);
        }
        lru_.emplace_front(key, val);
        map_[key] = lru_.begin();
    }

    void clear() {
        map_.clear();
        lru_.clear();
    }

    size_t size() const { return map_.size(); }
    size_t capacity() const { return cap_; }

private:
    size_t cap_;
    std::list<std::pair<uint64_t, int32_t>> lru_;
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, int32_t>>::iterator> map_;
};

/* Bounded O(min(len, 64 KiB)) deterministic detector for error indicators inside a tool-result
 * text payload (non-zero exit codes, stack traces/tracebacks, compiler/runtime Error: headers,
 * test runner FAILED summaries, edit/patch mismatches). Zero regex / zero heap allocation. */
bool cast_tool_output_has_error(std::string_view text);

/* Commit-only Leaky-PID host update: advances committed (I, e_prev) state for sequence slot `card`
 * ONLY across the `n_committed_rows` rows that were actually accepted (`0..so.accepted[i]` on verify).
 * Rows whose raw score is NaN (phase-ineligible) are skipped without mutating state.
 * `row_scores` is [n_committed_rows, stride] f32; `pid_state` is [max_slots, stride, 2] f32;
 * optional `pid_last_u` ([max_slots, stride] f32) records the committed control output `u`. */
int cast_pid_commit_rows(const std::vector<CastTokenGateConfig>& gates,
                         int stride, int card, int max_slots,
                         const float* row_scores, int n_committed_rows,
                         float* pid_state, float* pid_last_u = nullptr);

/* Build the device `gate_tbl` buffer ([80 + (per_gate_mu ? 2*stride : 1+stride) * gw] f32) from
 * host gate configs, mean `mu` ([gw] or [K, gw], optional; null => zeros), and gate weights `w`
 * ([K, gw]). When `full_stream` is true, `gw = hc * n_embd` (otherwise `gw = n_embd`). */
void cast_pack_gate_table(const std::vector<CastTokenGateConfig>& gates,
                          int gate_layer, int64_t n_embd,
                          const float* mu, const float* w,
                          int stride, std::vector<float>* out,
                          bool full_stream = false, bool per_gate_mu = false,
                          int64_t hc = 1);

/* Pack one slot's conditional projection descriptor ([cond_proj_slot_stride(n_embd)] f32).
 * When !cv.has_condition(), writes condition_layer = -1 and zeros the rest. */
void cond_proj_pack_slot(const ControlVector& cv, int64_t n_embd, std::vector<float>* out);

/* Pack one slot's extended conditional projection descriptor (legacy-stride `out_cond` of
 * `cond_proj_slot_stride(n_embd)` floats with rec[4..11] metadata, plus `out_probe2` of
 * `cond_proj_probe2_stride(n_embd)` floats holding `[w2, mu2]` appended past cond_state). */
void cond_proj_pack_slot_ext(const ControlVector& cv, int64_t n_embd, int64_t dir2_off,
                             int64_t block_elems, int64_t probe2_rel_off,
                             std::vector<float>* out_cond, std::vector<float>* out_probe2);

/* Number of hyper-connection residual streams declared in `m`'s KV metadata (1 for standard
 * single-stream models, e.g. 4 for Qwen4-Exp). Single source of truth shared by
 * `Engine::cvec_slots_bringup` and `Scheduler::add` so slot-block offsets always agree. */
inline int64_t model_hc_streams(const RadModelMeta& m) {
    const std::string arch = m.arch_id ? m.arch_id : "";
    auto lookup = [&](const std::string& key) -> int64_t {
        if (!m.kv_key || !m.kv_val) return 0;
        for (int i = 0; i < m.n_kv; ++i) {
            if (m.kv_key[i] && key == m.kv_key[i] && m.kv_val[i]) {
                char* end = nullptr;
                const long long v = std::strtoll(m.kv_val[i], &end, 10);
                if (end && *end == '\0' && v >= 1 && v <= 8) return (int64_t) v;
            }
        }
        return 0;
    };
    if (!arch.empty()) {
        if (int64_t v = lookup(arch + ".hc_count"); v > 0) return v;
        if (int64_t v = lookup(arch + ".hyper_connection.count"); v > 0) return v;
        if (int64_t v = lookup(arch + ".residual.wide_residual.num_residuals"); v > 0) return v;
    }
    if (int64_t v = lookup("hc_count"); v > 0) return v;
    if (int64_t v = lookup("hyper_connection.count"); v > 0) return v;
    if (int64_t v = lookup("residual.wide_residual.num_residuals"); v > 0) return v;
    return 1;
}

/* Read and validate `path` against a model of `n_embd` and `n_model_layers`. `path`'s own
 * `<stem>.json` supplies `layer_range` and `scale`; one that is not JSON or names a mode other than
 * `project` is refused. Without it, every layer the file carries steers at scale 1. */
int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune = {}, int64_t n_hc = 1);

/* The same checks over a file's bytes, which have no JSON beside them: `tune` states the range and
 * strength, else every direction carried at strength 1. This and the path upload below also refuse
 * a tensor name that is not plain decimal, a length f32 cannot normalise and a strength past
 * kCvecMaxStrength. */
int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune = {},
                              int64_t n_hc = 1);

/* Zero-copy-friendly loader over an external read-only memory slice (used to mount embedded
 * OMNI_SEC_HATS sections directly from an mmap'd .omni container, or raw .hats/.gguf bytes). */
int control_vector_load_memory(const uint8_t* data, size_t size, const std::string& label,
                               const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                               ControlVector* out, std::string* err, const CvecTune& tune = {},
                               int64_t n_hc = 1);

/* Extract a standalone mode=Project ControlVector from a CAST bundle's embedded auto_refusal
 * so CvecSlots can seed it into slot kCvecAutoRefusalSlot alongside manual slots. */
bool control_vector_extract_auto_refusal(const ControlVector& cast_cv, ControlVector* out);

/* The admin path upload: `path` must be a regular file no larger than kCvecUploadMaxBytes. It is
 * read into memory once, so what is validated is what is installed; its `<stem>.json` applies,
 * under `tune`. */
int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune = {}, int64_t n_hc = 1);

/* Where a vector for `model_path` is looked for:
 * the container's sidecar, then one generic name in the container's directory, then each
 * $RADIANCE_HOME's `vectors/` directory. Mirrors gen_sidecar_path's naming so an operator who
 * already knows the generation-config convention knows this one. */
std::string control_vector_sidecar_path(const std::string& model_path);

/* Sets *found to the first candidate that exists and is non-empty, or to "" when none does.
 * `n_embd`/`n_layers` complete the model's structural identity (`arch` alone names a family,
 * and one family can hold models of different widths — qwen4exp ships 2560 and 2048 wide);
 * the shipped home is searched for regular files ending
 * `<arch>-<n_embd>-<n_layers>-control-vector.{hats,gguf}` (with `.hats` preferred over `.gguf`
 * per home directory) — optionally with a model name prefix for human browsing. A dimension of
 * 0 or less produces no home candidate. *tried receives the candidates for boot logs.
 *
 * Precedence when `omni_has_default_hats` is true (serving an `.omni` container with an
 * embedded default HATS section):
 *   1. Explicit model-adjacent sidecars beside `model_path` (`<stem>.hats`,
 *      `<stem>.control-vector.gguf`, `<dir>/control-vector.{hats,gguf}`) still win.
 *   2. Embedded `.omni#hats:<default>` (`*found = ""`, `*use_omni_embedded = true`) ALWAYS
 *      takes precedence over loose `$RADIANCE_HOME/vectors/` `.{hats,gguf}` / `extra_dir`. */
int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried, int64_t n_embd, int64_t n_layers,
                            const std::string& extra_dir = std::string(),
                            bool omni_has_default_hats = false,
                            bool* use_omni_embedded = nullptr);

/* Build the ABI view for one rank. `dir_device` is that rank's [n_layers, n_embd] f32 copy;
 * `cast_dev`, when non-null and `cv.has_cast()`, attaches the CAST router & expert device pointers. */
RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device,
                                     const CastDevice* cast_dev = nullptr);

/* Upload the host table to a fresh device buffer on rank `rank`, or null on failure. The caller
 * owns the buffer and frees it with rad_dev_free. */
const float* control_vector_upload(const ControlVector& cv, int rank);

/* Upload CAST tables to a single contiguous 64-byte-aligned device allocation on `rank`. */
bool control_vector_upload_cast(const ControlVector& cv, int rank, CastDevice* out);
void control_vector_free_cast(CastDevice* cd);

#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY -- DO NOT UPSTREAM: One rank's contiguous GPU allocation for DFlash2 `draft_cvec`:
 * [cast_dir (optional) | cast_rmap (optional) | slot_dir (optional site-major [1, n_slots, n_embd])].
 * Pre-allocated at fixed capacity (`kCvecMaxSlots = 64`) when `cvec_slots_` is active so
 * dynamic uploads/reloads write rows in-place with zero pointer reallocation and zero UAF. */
struct DraftCvecDevice {
    void*          base           = nullptr;
    const float*   cast_dir       = nullptr; /* device [n_sites, E_d, n_embd] f32 */
    const int32_t* cast_rmap      = nullptr; /* device [R * 3] i32 */
    float*         slot_dir       = nullptr; /* device [n_sites, n_slots, n_embd] f32 (site-major) */
    int32_t        n_draft_layers = 0;
    int32_t        site_first     = 0;
    int32_t        site_last      = 0;
    int32_t        n_sites        = 0;
    int32_t        n_routes       = 0;
    int32_t        n_experts      = 0;
    int32_t        n_slots        = 0;
    int64_t        n_embd         = 0;
    int64_t        bytes          = 0;
};

bool control_vector_upload_draft_cvec(const ControlVector& cv, int n_slots,
                                      const std::vector<float>* init_slot_dir,
                                      int draft_layers_hint, int rank,
                                      DraftCvecDevice* out);
void control_vector_free_draft_cvec(DraftCvecDevice* dd);
#endif

/* The layer salt a cache uses so that blocks and linear-state snapshots computed with the mode on
 * are never handed to a request with it off (or to another vector's). 0 for "off", which is also
 * the value the engine uses with no vector loaded, so a deployment without the feature hashes
 * exactly as it did before it existed. */
uint64_t control_vector_salt(const ControlVector& cv);

/* Order-sensitive cache salt for a two-slot stack (`first` applied before `second`). */
uint64_t control_vector_combine_salt(uint64_t first, uint64_t second);

/* RAD_E_UNSUPPORTED (*why names the kernel and its library) unless every kernel resolved for
 * every `hc_project` op of `p`, in every band and domain, advertises every capability bit in
 * `required` (default: RAD_KERNEL_CAP_CVEC_ROW_OFFSET). */
int control_vector_check_kernels(const Program& p, std::string* why,
                                 uint64_t required = RAD_KERNEL_CAP_CVEC_ROW_OFFSET);

/* ------------------------------------------------------------------ slots */
/* The scale a slot table declares for each layer (row 0: 0): that of `cv`, the vector found at
 * startup, where it steers, else 1. */
std::vector<float> control_vector_base_scales(const ControlVector& cv);

/* One slot's block of the table as the card holds it, [n_layers, n_embd]: row l is
 * v_l * sqrt(|d_l| * strength / base_l) for l in the range and zero outside it, so that a kernel
 * applying the table's scale base_l (`base`, else 1) removes |d_l| * strength * (h . v_l) v_l, and
 * nothing at all on a layer outside the range. `strength` is cv.user_scale. Folded against its own
 * base scales, a vector's rows in its range are its unit directions bit for bit, so the default
 * slot computes what the single vector computes. RAD_E_INVAL (*err) for a strength that is not a
 * positive number, an empty range or a layer in it with no direction. */
int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base = nullptr, int64_t target_streams = 0);
/* Fold `cv.dir2` for a rank-2 projection slot (identical base-scale folding as control_vector_fold;
 * produces an all-zero [n_layers, dst_streams * n_embd] block when !cv.has_rank2()). */
int control_vector_fold_rank2(const ControlVector& cv, std::vector<float>* rows2, std::string* err,
                              const std::vector<float>* base = nullptr, int64_t target_streams = 0);

/* A slot name: 1..64 of [A-Za-z0-9._-], and none of true, false, on, off (what a client that
 * meant the boolean would send as a string). */
bool control_vector_name_ok(const std::string& name);
inline constexpr const char* kCvecNameRule =
    "a control vector name is 1..64 of [A-Za-z0-9._-], and not true, false, on or off";

/* Which vector each of a deployment's N slots holds, who is using it, and when it may be written.
 * Host bookkeeping only: the caller's Writer copies the bytes to the cards.
 *
 * A request holds its slot from the moment it is resolved until the scheduler closes it, so a
 * waiting, running or preempted request all count, and a slot with a holder is never written,
 * re-tuned or removed (RAD_E_STATE). A slot being written is busy: a request naming it waits for
 * the write, bounded. Both rules are decided under one mutex, so no request can see two versions
 * of a slot. The salt is a hash of the block's bytes, so a prefix cached under one version is
 * never matched under another, and a version loaded again finds its own.
 *
 * A write that fails part way leaves the slot `failed`: named, unusable, until it is uploaded
 * again or removed. Thread-safe; changes are serialised among themselves. */
class CvecSlots {
public:
    /* Copies `rows` (n_layers * n_embd * n_hc f32) into slot `slot` on every rank, at a point where
     * no step is on the card. RAD_OK; RAD_E_STATE when it declined and wrote nothing; any other
     * error means the slot's bytes are unknown. */
    using Writer        = std::function<int(int slot, const std::vector<float>& rows, std::string* err)>;
    using CondWriter    = std::function<int(int slot, const std::vector<float>& rows,
                                            const std::vector<float>& cond_rec, std::string* err)>;
    using CondExtWriter = std::function<int(int slot, const std::vector<float>& rows,
                                            const std::vector<float>& rows2,
                                            const std::vector<float>& cond_rec,
                                            const std::vector<float>& probe2_rec,
                                            std::string* err)>;
#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY -- DO NOT UPSTREAM: in-place updater for fixed-capacity site-major
     * `DraftCvecDevice::slot_dir` row `slot` (`draft_dir` is `[n_embd]` f32 or empty to zero). */
    using DraftWriter   = std::function<int(int slot, const std::vector<float>& draft_dir,
                                            std::string* err)>;
#endif

    /* A request's claim on a slot. `offset` is the block's first element in the table. */
    struct Lease {
        int                   slot = -1;
        int32_t               offset = 0;
        uint64_t              salt = 0;
        CvecMode              mode = CvecMode::Project;
        int                   condition_layer = -1; /* -1 = unconditional; >=1 = conditional project */
        bool                  rank2 = false;        /* true when slot carries a rank-2 dir2 basis */
#ifdef RAD_OMNI_ONLY
        bool                  has_draft_cvec = false;
        int32_t               draft_cvec_max_output_tok = 0;
        bool                  draft_cvec_override_cast = false;
#endif
        std::shared_ptr<void> hold;
    };

    /* Whether an [n, n_layers, n_hc * n_embd] table can be addressed by a row's int32 switch. */
    static bool fits(int n, int64_t n_layers, int64_t n_embd, int64_t n_hc = 1);

    /* `base_scales`: the scale per layer the table is declared with; empty means 1.
     * `allow_add`: whether the resolved `hc_project` kernels advertise RAD_KERNEL_CAP_CVEC_ADD.
     * `n_hc`: residual stream count (>1 allocates [n_layers, n_hc * n_embd] per slot so both
     * legacy [n_embd] broadcast and native [n_hc * n_embd] per-stream GGUFs coexist).
     * `cond_ext`: true when the device table allocates extended cond_tbl + rank-2 dir2 arena. */
    CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
              std::vector<float> base_scales = {}, bool allow_add = true, int64_t n_hc = 1,
              bool cond_ext = false);

    int     size() const;
    int64_t block_elems() const;
    int64_t n_embd() const;
    int64_t n_layers() const;
    int64_t n_hc() const;
    const std::string& arch() const;
    void    set_allow_add(bool ok);
    bool    allow_add() const;
    bool    cond_ext() const;
#ifdef RAD_OMNI_ONLY
    void    set_draft_writer(DraftWriter w);
    void    set_draft_layers_hint(int n_draft_layers);
    void    set_draft_slots_ready(bool ready);
#endif

    /* Fill slot 0 before anything is served, the card already holding `rows`. */
    int seed(const std::string& name, const ControlVector& cv, std::string* err);

    /* RAD_OK; RAD_E_NOTFOUND, no vector of that name; RAD_E_STATE, its last upload failed, it is
     * still being written after `wait`, or the table is closed. */
    int acquire(const std::string& name, Lease* out, std::string* err,
                std::chrono::milliseconds wait = kCvecBusyWait);

    /* Upload `cv` as `name`, replacing that name's vector or taking a free slot. RAD_E_INVAL
     * (nothing touched), RAD_E_STATE (in use), RAD_E_FULL (no free slot), else the writer's. */
    int install(const std::string& name, const ControlVector& cv, const Writer& write,
                std::string* err);
    int install_cond(const std::string& name, const ControlVector& cv, const CondWriter& write,
                     std::string* err);
    int install_cond_ext(const std::string& name, const ControlVector& cv,
                         const CondExtWriter& write, std::string* err);
    /* Change a loaded vector's range, strength, or condition settings from its kept directions.
     * RAD_E_NOTFOUND, and otherwise as install. */
    int retune(const std::string& name, const CvecTune& tune, const Writer& write,
               std::string* err);
    int retune_cond(const std::string& name, const CvecTune& tune, const CondWriter& write,
                    std::string* err);
    int retune_cond_ext(const std::string& name, const CvecTune& tune,
                        const CondExtWriter& write, std::string* err);
    /* Lookup conditional metadata by numeric slot index (for RADIANCE_CAST_TRACE=1). */
    bool slot_cond_meta(int slot, std::string* name, int* layer, float* tau, bool* invert,
                        bool* has_probe2 = nullptr, float* tau2 = nullptr,
                        bool* invert2 = nullptr, int* layer2 = nullptr) const;
    /* Free the slot. The card is not written: no request can name the block, and the next upload
     * overwrites it. RAD_E_NOTFOUND or RAD_E_STATE, the latter also for the default slot while
     * *default_on, the runtime default, is set. */
    int remove(const std::string& name, std::string* err,
               const std::atomic<bool>* default_on = nullptr);
    /* Set *flag, the runtime default, if the default slot is ready: neither empty, being written
     * nor failed. Otherwise RAD_E_STATE and *flag as it was. */
    int enable_default(std::atomic<bool>* flag, std::string* err);

    /* Whether `name` names a usable or loading vector. */
    bool has(const std::string& name) const;
    int  in_use(const std::string& name) const;
    /* The range, strength, source and optional mode of a ready vector; false for none of that
     * name. */
    bool info(const std::string& name, int* first, int* last, float* strength,
              std::string* source, CvecMode* mode = nullptr) const;
    /* The listing GET /admin/control-vectors returns. */
    std::string json() const;
    /* Wake and refuse every waiter, and refuse what follows: the engine is stopping. */
    void close();

private:
    struct State;
    /* Held by the leases too, so one that outlives the engine releases into live memory. */
    std::shared_ptr<State> s_;
};

/* OMNI-ONLY: HATS Per-Route Sampling & Client-Tools Neutral Pass-Through helpers.
 * Pure-CPU inline helpers (no device symbol references, keeping Scheduler link-independent of
 * cvec.cpp / core/device). Strict 5-tier precedence (user API > server CLI/--generation-config >
 * HATS route > Omni model profile > Engine base): fields whose bit is set in `explicit_mask` are
 * NEVER overwritten. */

inline std::string hats_normalize_slug(const std::string& raw) {
    size_t lo = 0, hi = raw.size();
    while (lo < hi && std::isspace(static_cast<unsigned char>(raw[lo]))) ++lo;
    while (hi > lo && std::isspace(static_cast<unsigned char>(raw[hi - 1]))) --hi;
    std::string out;
    out.reserve(hi - lo);
    for (size_t i = lo; i < hi; ++i) {
        char ch = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i])));
        if (ch == '-') ch = '_';
        out.push_back(ch);
    }
    return out;
}

/* True for Qwen profiles eligible for the built-in HATS route-category sampling table
 * (`qwen4-35b-a3b`, `qwen3.8-flash-next`, `qwen35`/`qwen38`, and raw arch slugs `qwen4exp`/`qwen35moe`). */
inline bool hats_is_qwen_profile(const std::string& profile_id) {
    const std::string slug = hats_normalize_slug(profile_id);
    return slug == "qwen4_35b_a3b" || slug == "qwen3.8_flash_next" ||
           slug == "qwen38_flash_next" || slug == "qwen4exp" || slug == "qwen4" ||
           slug == "qwen35" || slug == "qwen35moe" || slug == "qwen38";
}

/* Built-in fallback route-category sampling table used when a `.hats` manifest omits per-route
 * `sampling` (Qwen profiles only; returns false for non-Qwen profiles so maker defaults stay
 * intact unless explicitly declared in the `.hats` manifest). */
inline bool hats_builtin_route_sampling(const std::string& profile_id,
                                        const std::string& route_name,
                                        HatsRouteSampling* out) {
    if (!out) return false;
    *out = HatsRouteSampling{};
    if (!hats_is_qwen_profile(profile_id)) return false;
    const std::string rn = hats_normalize_slug(route_name);
    if (rn.empty()) return false;

    /* Coding / Math / Structured / Eval / Agentic routes -> Qwen T=0.6, top_p=0.95, top_k=20. */
    if (rn == "code_tech" || rn == "math_reason" || rn == "math_general" ||
        rn == "code_review" || rn == "critical_review" || rn == "eval_verify" ||
        rn == "struct_extract" || rn == "structured_extraction" ||
        rn == "source_grounded" || rn == "coding" || rn == "math" ||
        rn == "reason" || rn == "agentic" || rn == "neutral_strict") {
        out->temperature = 0.6f;
        out->top_p       = 0.95f;
        out->top_k       = 20;
        return true;
    }

    /* Prose / Creative / Explain / Neutral / General Chat routes -> Qwen T=1.0, top_p=0.95, top_k=20. */
    if (rn == "prose_creative" || rn == "prose" || rn == "prose_de" ||
        rn == "prose_en" || rn == "explain" || rn == "neutral" ||
        rn == "creative" || rn == "general_chat" || rn == "chat" ||
        rn == "writing" || rn == "professional_writing" || rn == "humanities") {
        out->temperature = 1.0f;
        out->top_p       = 0.95f;
        out->top_k       = 20;
        return true;
    }

    return false;
}

/* Resolve Tier-3 HATS per-route sampling for `route_id`:
 *   1. `.hats` manifest `routes[route_id].sampling` (works for BOTH Qwen & non-Qwen profiles).
 *   2. Built-in Qwen route-category table when manifest omits per-route sampling.
 * Returns false when `route_id` is out of range/abstained or no per-route sampling applies. */
inline bool hats_resolve_route_sampling(const ControlVector& cv,
                                        const std::string& profile_id,
                                        int32_t route_id,
                                        HatsRouteSampling* out) {
    if (!out) return false;
    *out = HatsRouteSampling{};
    if (!cv.has_cast() || route_id < 0 || route_id >= cv.cast_n_routes) return false;

    /* 1. Explicit `.hats` manifest `routes[route_id].sampling` (works for Qwen & non-Qwen). */
    if ((size_t)route_id < cv.cast_route_sampling.size() &&
        cv.cast_route_sampling[(size_t)route_id].any()) {
        *out = cv.cast_route_sampling[(size_t)route_id];
        return true;
    }

    /* 2. Built-in fallback route-category table (Qwen profiles only). */
    if ((size_t)route_id < cv.cast_route_names.size()) {
        return hats_builtin_route_sampling(profile_id, cv.cast_route_names[(size_t)route_id], out);
    }
    return false;
}

/* Apply `route_sp` onto `*sp` strictly for fields NOT locked by `explicit_mask`.
 * Returns true if any sampling field was modified. */
inline bool hats_apply_route_sampling(SamplingParams* sp,
                                      const HatsRouteSampling& route_sp,
                                      uint8_t explicit_mask) {
    if (!sp || !route_sp.any()) return false;
    bool changed = false;
    if (route_sp.temperature.has_value() && !(explicit_mask & kSamplingExplicitTemp)) {
        if (sp->temp != *route_sp.temperature) {
            sp->temp = *route_sp.temperature;
            changed = true;
        }
    }
    if (route_sp.top_p.has_value() && !(explicit_mask & kSamplingExplicitTopP)) {
        if (sp->top_p != *route_sp.top_p) {
            sp->top_p = *route_sp.top_p;
            changed = true;
        }
    }
    if (route_sp.top_k.has_value() && !(explicit_mask & kSamplingExplicitTopK)) {
        if (sp->top_k != *route_sp.top_k) {
            sp->top_k = *route_sp.top_k;
            changed = true;
        }
    }
    if (route_sp.presence_penalty.has_value() &&
        !(explicit_mask & kSamplingExplicitPresencePenalty)) {
        if (sp->pres_penalty != *route_sp.presence_penalty) {
            sp->pres_penalty = *route_sp.presence_penalty;
            changed = true;
        }
    }
    return changed;
}

/* Apply coding/tool-calling default sampling for `--hats-tools-neutral` requests on Qwen profiles
 * (`T=0.6, top_p=0.95, top_k=20`), strictly respecting `explicit_mask`. Non-Qwen profiles retain
 * their model default untouched. Returns true if any sampling field was modified. */
inline bool hats_apply_tools_neutral_sampling(SamplingParams* sp,
                                              const std::string& profile_id,
                                              uint8_t explicit_mask) {
    if (!sp || !hats_is_qwen_profile(profile_id)) return false;
    HatsRouteSampling coding{};
    coding.temperature = 0.6f;
    coding.top_p       = 0.95f;
    coding.top_k       = 20;
    return hats_apply_route_sampling(sp, coding, explicit_mask);
}

/* Idempotently apply a latched HATS `route_id` onto `req->sp` (saving base Tier 4/5 values on
 * first call, respecting `req->sampling_explicit_mask`, skipping when `!route_sampling_enabled`
 * or `req->cast_tools_neutral`, and optionally verifying against `admit_fn` before committing).
 * Returns true if `req->sp` was updated. */
inline bool hats_apply_latched_route_to_request(
    Request* req,
    const ControlVector& cv,
    const std::string& profile_id,
    int32_t route_id,
    bool route_sampling_enabled,
    const std::function<bool(const SamplingParams&)>& admit_fn = nullptr) {
    if (!req) return false;
    if (!req->hats_base_sampling_saved) {
        req->hats_base_temp         = req->sp.temp;
        req->hats_base_top_p        = req->sp.top_p;
        req->hats_base_top_k        = req->sp.top_k;
        req->hats_base_pres_penalty = req->sp.pres_penalty;
        req->hats_base_sampling_saved = true;
    }
    req->cast_latched_route = route_id;
    if (!route_sampling_enabled || req->cast_tools_neutral) return false;

    /* Start from idempotent base values for any non-explicit field so re-routing or recompute
     * never leaves stale values from an earlier route. */
    SamplingParams cand = req->sp;
    const uint8_t mask = req->sampling_explicit_mask;
    if (!(mask & kSamplingExplicitTemp))            cand.temp         = req->hats_base_temp;
    if (!(mask & kSamplingExplicitTopP))            cand.top_p        = req->hats_base_top_p;
    if (!(mask & kSamplingExplicitTopK))            cand.top_k        = req->hats_base_top_k;
    if (!(mask & kSamplingExplicitPresencePenalty)) cand.pres_penalty = req->hats_base_pres_penalty;

    HatsRouteSampling route_sp{};
    if (hats_resolve_route_sampling(cv, profile_id, route_id, &route_sp)) {
        (void)hats_apply_route_sampling(&cand, route_sp, mask);
    }

    const bool changed = (cand.temp != req->sp.temp) || (cand.top_p != req->sp.top_p) ||
                         (cand.top_k != req->sp.top_k) ||
                         (cand.pres_penalty != req->sp.pres_penalty);
    if (!changed) return false;
    if (admit_fn && !admit_fn(cand)) return false;
    req->sp = std::move(cand);
    return true;
}

}  /* namespace rad */
