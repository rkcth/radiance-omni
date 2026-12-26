/* omni_model_profiles.h -- Radiance Omni Wave-2 Per-Model Verified Default Profiles.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Clean, deterministic, data-driven registry of empirically verified per-model defaults
 * matched strictly by canonical model metadata (meta.arch_id and non-path normalized
 * meta.name tokens -- NEVER by host filesystem paths!).
 *
 * Strictly enforces:
 *   1. Verified-Only KV Promotion:
 *      - kv_cache_dtype="i8" is ONLY active when kv_test_status == KvTestStatus::VerifiedI8
 *        (or as fallback from VerifiedI6r/VerifiedI4rTight) and the backend supports i8 KV.
 *      - kv_cache_dtype="fp8" is ONLY active when kv_test_status == KvTestStatus::VerifiedFp8
 *        and the loaded plugin advertises kv_fp8_ok.
 *      - kv_cache_dtype="i6r" / tight-VRAM "i4r" are ONLY active when
 *        kv_test_status == KvTestStatus::VerifiedI6r (with optional allow_tight_vram_i4r) AND
 *        the model geometry & backend support rotated i6r/i4r KV (automatically falling back
 *        to i8 -> bf16 when unsupported, e.g. on Blackwell libbw or other geometries).
 *      Each verified tier is backed by empirical KLD + long-context RULER/NIAH + disjoint dev
 *      verification. KV-sensitive models (e.g. Inkling-2) are explicitly pinned to lossless
 *      "bf16" (PinnedBf16Sensitive); all untested/unknown models safely default to lossless
 *      "bf16" (UntestedSafeBf16).
 *   2. Exact 4-tier sampling precedence:
 *        API Request Parameter (e.g. JSON "temperature": 0.0)
 *          > Explicit Server Config (--temp/--top-p/--top-k/--presence-penalty,
 *            --generation-config, or <model>.generation.json sidecar)
 *          > Omni Per-Model Recommended Default (this registry, when omni_defaults=true;
 *            supersedes passive container/checkpoint generation.* metadata)
 *          > Passive Container/Checkpoint generation.* metadata -> Engine Base Default
 *   3. Zero host filesystem paths or secrets anywhere in profile metadata.
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include "gen_config.h"
#include "rad_core.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace rad::omni {

enum class KvTestStatus : uint8_t {
    UntestedSafeBf16    = 0,  /* "untested-safe-bf16"    -- untested on True-BF16 KLD; safe bf16 */
    PinnedBf16Sensitive = 1,  /* "pinned-bf16-sensitive" -- empirically KV-quant sensitive; bf16 */
    VerifiedI8          = 2,  /* "verified-i8"           -- empirically KLD + NIAH/RULER verified for i8 */
    VerifiedFp8         = 3,  /* "verified-fp8"          -- empirically RULER + dev verified for native E4M3 fp8 */
    VerifiedI6r         = 4,  /* "verified-i6r"          -- empirically KLD + RULER + dev verified for rotated i6r (fallback i8 -> bf16) */
    VerifiedI4rTight    = 5,  /* "verified-i4r-tight"    -- empirically verified tight-VRAM rotated i4r upgrade (fallback i6r -> i8 -> bf16) */
    VerifiedI6_4r       = 6,  /* "verified-i6-4r"        -- empirically verified asymmetric 6-bit K / 4-bit V rotated i6-4r (fallback i6r -> i8 -> bf16) */
};

/* Per-backend empirical certification bitmask for rotated KV auto-promotion (v3.2.0).
 * Never infer NVIDIA Blackwell (libbw) end-to-end quality from an AMD RDNA4 (libr4d) certificate:
 * kBackendBw is set ONLY after live sm_120 rad-kld + disjoint synthetic NIAH certification passes. */
constexpr uint32_t kBackendNone  = 0u;
constexpr uint32_t kBackendR4d   = 1u << 0;  /* AMD RDNA4 (gfx12xx / libr4d) */
constexpr uint32_t kBackendBw    = 1u << 1;  /* NVIDIA Blackwell (sm_120 / libbw) */
constexpr uint32_t kBackendBwAda = 1u << 2;  /* NVIDIA Ada Lovelace (sm_89 / libbw) */
/* Convenience bitmask of all defined backends (tests/diagnostics only; never bypass per-backend cert). */
constexpr uint32_t kBackendAll   = kBackendR4d | kBackendBw | kBackendBwAda;

const char* kv_test_status_name(KvTestStatus s);
uint32_t    detect_policy_backend(const std::string& gpu_arch, const std::string& device_backend);
std::string verified_backends_name(uint32_t mask);

struct ModelSamplingDefaults {
    std::optional<float> temperature;
    std::optional<float> top_p;
    std::optional<int>   top_k;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;

    bool any() const {
        return temperature.has_value() || top_p.has_value() || top_k.has_value() ||
               min_p.has_value() || presence_penalty.has_value();
    }
};

enum class ModelDraftPolicy : uint8_t {
    None            = 0,  /* no model-specific draft auto-policy */
    Qwen4Auto       = 1,  /* DFlash2 -> d=7 adaptive (draft-depth-load=off); serial MTP -> d=2 + suffix:6 */
    MuseBlockVerify = 2,  /* DFlash2 -> lossless draft-coupling=on + draft-verify=block */
};

struct ModelDefaultProfile {
    std::string              profile_id;        /* canonical slug, e.g. "qwen4-35b-a3b" */
    std::string              display_name;      /* human-readable label, e.g. "Qwen4-35B-A3B" */
    std::vector<std::string> match_arches;      /* canonical lowercase arch_id matches */
    std::vector<std::string> match_tokens;      /* non-path lowercase name-token fallbacks */

    /* Empirically verified KV cache policy */
    std::optional<std::string> kv_cache_dtype;  /* "i8" for VerifiedI8; "fp8" for VerifiedFp8; "i6r" for VerifiedI6r; "bf16" for PinnedBf16Sensitive; nullopt -> safe bf16 */
    KvTestStatus               kv_test_status = KvTestStatus::UntestedSafeBf16;
    std::string                kv_evidence;

    /* Official model-recommended sampling defaults */
    ModelSamplingDefaults      sampling;
    std::string                sampling_evidence;

    /* Per-model drafting policy */
    ModelDraftPolicy           draft_policy = ModelDraftPolicy::None;
    std::string                draft_evidence;

    /* Optional geometry specialization & VRAM-tiered rotated KV guards (OMNI-ONLY v3.1.0 / v3.2.0). */
    std::vector<int64_t>       match_gqa;                      /* non-empty => match only when effective per-rank GQA is listed (e.g. {6, 12} for Flash-Next, {6} for Qwen3.8-27B) */
    bool                       allow_tight_vram_i4r = false;   /* true => promote VerifiedI6r -> i4r on <=18 GiB or 32 GB tp=1 cards with <6 GiB post-weight KV headroom */
    bool                       kv_i6r_requires_h256_gqa6_12 = false; /* true => i6r/i4r gated on exact head_dim==256 && (gqa==6 || gqa==12), falling back to i8 -> bf16 */
    std::vector<int64_t>       verified_head_dims;             /* non-empty => rotated KV verified only for listed head_dims (e.g. {256}) */
    uint32_t                   verified_i6r_backends = kBackendNone; /* per-backend KLD+NIAH cert bitmask for auto i6r */
    uint32_t                   verified_i4r_backends = kBackendNone; /* per-backend KLD+NIAH cert bitmask for tight-VRAM auto i4r */
    uint32_t                   verified_i64r_backends = kBackendNone; /* per-backend KLD+NIAH cert bitmask for auto i6-4r (OMNI-ONLY) */

    /* OMNI-ONLY v3.2.0: Default native `--omni-tools` policy when `--omni-tools auto` is active
     * (bare `radiance <model>` always defaults to `off`). `"omni_5"` for Qwen4-35B-A3B, `"off"` elsewhere. */
    std::string                omni_tools_default = "off";
    int                        dflash2_causal_default_depth = 0;     /* >0 => default num-speculative-tokens on causal DFlash2 when probe.draft_depth > this (e.g. NemoChonk d=3) */
};

/* Static read-only registry of all known Wave-2 per-model profiles. */
const std::vector<ModelDefaultProfile>& model_default_profiles();

/* Compute effective per-rank GQA ratio matching `arch/common/rad_arch.h::geom_from()` across
 * TP replication (e.g. Flash-Next 24/2 -> 12 at TP=1/2, 6 at TP=4, 3 at TP=8; Qwen3.8-27B
 * 24/4 -> 6 at TP=1/2/4; Qwen4-35B-A3B 16/2 -> 8 at TP=1/2, 4 at TP=4). Returns 0 if unknown. */
inline int64_t effective_model_gqa(int64_t n_head_all, int64_t n_head_kv_all, int tp) {
    if (n_head_all <= 0) return 0;
    const int64_t kv_all = (n_head_kv_all > 0) ? n_head_kv_all : n_head_all;
    int64_t aw = (tp > 0) ? (int64_t) tp : 1;
    if (aw > kv_all && (aw % kv_all) != 0) aw = kv_all * (aw / kv_all);
    if (aw < 1) aw = 1;
    if (aw <= kv_all) {
        return (n_head_all % kv_all == 0) ? (n_head_all / kv_all) : 0;
    }
    return (n_head_all % aw == 0) ? (n_head_all / aw) : 0;
}

/* Deterministic lookup by canonical metadata (`meta.arch_id`, optional non-path `meta.name`,
 * and optional effective per-rank `gqa` for architectures shared by distinct models such as
 * Qwen3.8-Flash-Next vs Qwen4-35B-A3B under `qwen4exp`).
 * Exact `arch_id` match takes priority over normalized name-token fallback.
 * Filesystem-looking `model_name` inputs are rejected for token matching so host paths
 * can never influence profile selection. Returns nullptr when no profile matches. */
const ModelDefaultProfile* match_model_profile(const std::string& model_arch,
                                               const std::string& model_name = "",
                                               int64_t gqa = 0);

/* Pure-CPU sampling precedence resolver shared by Engine::resolve_sampling_defaults() and
 * resolve_auto_defaults():
 *   Explicit CLI/YAML (--temp, --top-p, --top-k, --min-p, --presence-penalty, ...)
 *     > Explicit user file (--generation-config / sidecar: `file_is_explicit && file_stated.any()`)
 *     > Omni Per-Model Recommended Default (`profile->sampling`, when `omni_policy_active`)
 *     > Passive Container/Checkpoint metadata (`!file_is_explicit && file_stated.any()`)
 *     > Engine Base Default (`SamplingParams{}`)
 *
 * Sets `*used_gen_fields_out = true` iff at least one of the four `GenSampling` fields
 * (`temperature`, `top_p`, `top_k`, `min_p`) was supplied by `profile`. */
SamplingParams resolve_profile_sampling(const ModelDefaultProfile* profile,
                                        bool omni_policy_active,
                                        const GenSampling& file_stated,
                                        const Config& cfg,
                                        bool* used_gen_fields_out = nullptr,
                                        bool file_is_explicit = true);

}  /* namespace rad::omni */

#endif  /* RAD_OMNI_ONLY */
