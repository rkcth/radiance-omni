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
 *   1. Verified-Only KV Promotion: kv_cache_dtype="i8" is ONLY active when
 *      kv_test_status == KvTestStatus::VerifiedI8, and kv_cache_dtype="fp8" is ONLY active
 *      when kv_test_status == KvTestStatus::VerifiedFp8 and the loaded plugin advertises
 *      kv_fp8_ok (each backed by empirical KLD + long-context RULER/NIAH + disjoint dev
 *      verification). KV-sensitive models (e.g. Inkling-2) are explicitly pinned to
 *      lossless "bf16" (PinnedBf16Sensitive); all untested/unknown models safely default
 *      to lossless "bf16" (UntestedSafeBf16).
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
};

const char* kv_test_status_name(KvTestStatus s);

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
    std::optional<std::string> kv_cache_dtype;  /* "i8" for VerifiedI8; "fp8" for VerifiedFp8; "bf16" for PinnedBf16Sensitive; nullopt -> safe bf16 */
    KvTestStatus               kv_test_status = KvTestStatus::UntestedSafeBf16;
    std::string                kv_evidence;

    /* Official model-recommended sampling defaults */
    ModelSamplingDefaults      sampling;
    std::string                sampling_evidence;

    /* Per-model drafting policy */
    ModelDraftPolicy           draft_policy = ModelDraftPolicy::None;
    std::string                draft_evidence;
};

/* Static read-only registry of all known Wave-2 per-model profiles. */
const std::vector<ModelDefaultProfile>& model_default_profiles();

/* Deterministic lookup by canonical metadata (`meta.arch_id`, optional non-path `meta.name`).
 * Exact `arch_id` match takes priority over normalized name-token fallback.
 * Filesystem-looking `model_name` inputs are rejected for token matching so host paths
 * can never influence profile selection. Returns nullptr when no profile matches. */
const ModelDefaultProfile* match_model_profile(const std::string& model_arch,
                                               const std::string& model_name = "");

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
