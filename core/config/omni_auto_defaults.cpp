/* omni_auto_defaults.cpp -- Radiance Omni Smart Auto-Defaults & Opt-Out Policy Resolver.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Wave-1 + Wave-2 policy table:
 *   - Wave-1: strictly proven lossless kernel/runtime wins & hardware/model-aware gates.
 *   - Wave-2: empirically verified per-model profile registry (True-BF16 KLD verified i8 KV
 *     for qwen4exp, explicit bf16 pin for KV-sensitive Inkling-2, safe bf16 for untested
 *     models; official per-model sampling defaults with 4-tier per-request precedence;
 *     qwen4exp DFlash2 d=7 adaptive depth with draft-depth-load=off; Blackwell bw-pdl /
 *     bw-kv-raw8 & mlguard-gpu read-only introspection).
 *   - All unverified lossy tweaks (hc-quant-e4m3, tp-wire=wht6, state-cache-dtype=f16sr)
 *     remain strictly opt-in OFF (AGENTS.md §1a & §2).
 */
#include "config/omni_auto_defaults.h"

#ifdef RAD_OMNI_ONLY

#include "rad_spechub.h"
#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad::omni {

const char* default_source_name(DefaultSource s) {
    switch (s) {
        case DefaultSource::BaseDefault:        return "base-default";
        case DefaultSource::DefaultOn:          return "default-on";
        case DefaultSource::AutoModel:          return "auto-model";
        case DefaultSource::AutoHw:             return "auto-hw";
        case DefaultSource::UserOverride:       return "user-override";
        case DefaultSource::OptOut:             return "opt-out";
        case DefaultSource::LegacyOptinIgnored: return "legacy-optin-ignored";
    }
    return "base-default";
}

const std::vector<const char*>& hc_probe_weight_names() {
    /* Canonical .rad/.omni names written by HyperConn::declare() first, followed by
     * direct HuggingFace safetensors and GGUF checkpoint names. */
    static const std::vector<const char*> kNames = {
        "blk.0.attn_hc_down.weight",
        "blk.0.ffn_hc_down.weight",
        "output_hc_down.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "blk.0.hc_attn_down.weight",
    };
    return kNames;
}

namespace {

/* Raw environment lookup preserving nullptr (unset) vs "" (empty string), matching std::getenv. */
const char* get_env_raw(const EnvLookup& env_fn, const char* name) {
    if (!name || !*name) return nullptr;
    return env_fn ? env_fn(name) : std::getenv(name);
}

/* Exact consumer predicates matching kernel/runtime C++ code line-for-line:
 *   - Default-ON =0 toggles (dispatch.cpp, aql.cpp, ctx.cpp, spechub/exports.cpp,
 *     r4d_moe_iqr.hip, rad_block_dflash2.h, rad_block_hc.h): disabled ONLY on exact "0".
 *   - Default-OFF =1 toggles (qwen4exp_fp8.cpp RADIANCE_DF2_REPL, rad_block_hc.h
 *     RADIANCE_HC_QUANT_E4M3): enabled ONLY on exact "1". */
bool env_is_exact_zero(const char* e) { return e && e[0] == '0' && !e[1]; }
bool env_is_exact_one(const char* e)  { return e && e[0] == '1' && !e[1]; }

/* Distinguish an explicit operator-supplied option from provenance tags written by Omni itself. */
bool has_user_flag(const Config& cfg, const char* flag) {
    const auto it = cfg.given.find(flag);
    if (it == cfg.given.end()) return false;
    return it->second.rfind("omni-auto", 0) != 0;
}

/* True if the operator supplied ANY drafting/speculation flag other than the three Qwen4 MTP
 * knobs handled directly (--num-speculative-tokens, --draft-suffix, --draft-suffix-max) and
 * --draft-expert-placement (placement-only). Also checks cfg.draft_coupling directly because
 * --spec-online-estimator / RADIANCE_SPEC_ONLINE_EST enables it implicitly. */
bool has_any_other_user_drafting_flag(const Config& cfg) {
    if (cfg.draft_coupling) return true;
    for (const auto& [flag, src] : cfg.given) {
        if (src.rfind("omni-auto", 0) == 0) continue;
        if (flag == "--num-speculative-tokens" ||
            flag == "--draft-suffix" ||
            flag == "--draft-suffix-max" ||
            flag == "--draft-expert-placement")
            continue;
        if (flag.rfind("--draft-", 0) == 0 ||
            flag.rfind("--spec-", 0) == 0 ||
            flag == "--dspark-walk")
            return true;
    }
    return false;
}

/* True if the operator supplied ANY drafting/speculation flag other than the DFlash2 Wave-2
 * knobs handled directly (--num-speculative-tokens, --draft-depth, --draft-depth-load,
 * --draft-coupling) and placement-only --draft-expert-placement. Also checks
 * cfg.spec_online_estimator directly because RADIANCE_SPEC_ONLINE_EST enables it implicitly. */
bool has_any_other_user_df2_drafting_flag(const Config& cfg) {
    if (cfg.spec_online_estimator) return true;
    for (const auto& [flag, src] : cfg.given) {
        if (src.rfind("omni-auto", 0) == 0) continue;
        if (flag == "--num-speculative-tokens" ||
            flag == "--draft-depth" ||
            flag == "--draft-depth-load" ||
            flag == "--draft-coupling" ||
            flag == "--draft-expert-placement")
            continue;
        if (flag.rfind("--draft-", 0) == 0 ||
            flag.rfind("--spec-", 0) == 0 ||
            flag == "--dspark-walk")
            return true;
    }
    return false;
}

/* Sanitize short identifier strings in context so no path separator or control byte ever enters
 * /server_info or logs. */
std::string safe_label(const std::string& raw, const char* fallback) {
    if (raw.empty()) return fallback;
    for (unsigned char ch : raw) {
        if (ch == '/' || ch == '\\' || ch < 0x20 || ch >= 0x7f) return fallback;
    }
    return raw;
}

std::string safe_container_kind(const AutoPolicyContext& ctx) {
    if (ctx.is_omni_container || ctx.container_kind == "omni") return "omni";
    if (ctx.container_kind == "rad" || ctx.container_kind == "checkpoint")
        return ctx.container_kind;
    return "unknown";
}

std::string safe_sampling_origin(const std::string& raw) {
    if (raw == "generation-config" || raw == "sidecar" ||
        raw == "container" || raw == "checkpoint")
        return raw;
    return "";
}

bool is_rdna4_arch(const std::string& gpu_arch) {
    return gpu_arch.rfind("gfx12", 0) == 0;
}

/* Parse CUDA compute capability from canonical "sm_90", "sm_90a", "sm_120", etc. (0 if invalid). */
int parse_sm_version(const std::string& gpu_arch) {
    if (gpu_arch.rfind("sm_", 0) != 0 || gpu_arch.size() <= 3) return 0;
    const char* p = gpu_arch.c_str() + 3;
    if (!std::isdigit(static_cast<unsigned char>(*p))) return 0;
    int ver = 0;
    while (std::isdigit(static_cast<unsigned char>(*p))) {
        ver = ver * 10 + (*p - '0');
        if (ver > 9999) return 0;
        ++p;
    }
    /* Optional single architecture suffix letter ('a'/'f' for sm_90a/sm_100a/sm_120a). */
    if (*p != '\0' && !(std::isalpha(static_cast<unsigned char>(*p)) && p[1] == '\0'))
        return 0;
    return ver;
}

bool is_sm90_plus(const std::string& gpu_arch) {
    return parse_sm_version(gpu_arch) >= 90;
}

/* Case-insensitive boolean parser matching libbw/bw_pdl_logic.h::parse_env_bool() 1:1. */
bool eq_ci(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (std::tolower(static_cast<unsigned char>(*a)) !=
            std::tolower(static_cast<unsigned char>(*b)))
            return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

bool bw_env_is_explicit_false(const char* val) {
    return val && (eq_ci(val, "0") || eq_ci(val, "false") ||
                   eq_ci(val, "off") || eq_ci(val, "no"));
}

bool bw_env_is_explicit_true(const char* val) {
    return val && (eq_ci(val, "1") || eq_ci(val, "true") ||
                   eq_ci(val, "on") || eq_ci(val, "yes"));
}

bool parse_bw_env_bool(const char* val, bool default_val) {
    if (!val || val[0] == '\0') return default_val;
    if (bw_env_is_explicit_false(val)) return false;
    if (bw_env_is_explicit_true(val))  return true;
    return default_val;
}

std::string format_float_short(float v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", static_cast<double>(v));
    return std::string(buf);
}

bool near_f(float a, float b) {
    return std::fabs(a - b) <= 1e-6f;
}

std::string drafter_label(const AutoPolicyContext& ctx, int effective_n_spec) {
    if (ctx.has_dflash2) {
        return effective_n_spec > 0 ? ("DFlash2 d=" + std::to_string(effective_n_spec)) : "DFlash2 (off)";
    }
    if (ctx.probe.draft_depth > 0) {
        if (effective_n_spec <= 0) return "off";
        if (ctx.probe.draft_depth_fixed)
            return "block d=" + std::to_string(effective_n_spec);
        return "serial-MTP d=" + std::to_string(effective_n_spec);
    }
    return "none";
}

std::string drafter_kind_only(const AutoPolicyContext& ctx) {
    if (ctx.has_dflash2) return "DFlash2";
    if (ctx.probe.draft_depth > 0)
        return ctx.probe.draft_depth_fixed ? "block" : "serial-MTP";
    return "none";
}

/* Record a gated default-ON kernel/runtime env toggle whose real consumer checks exact "0" to
 * disable. NEVER reports "on" when `!eligible` (even if a process-level env var is exported for
 * another model in a multi-model fleet or copied across backends). */
void record_gated_exact_zero_default_on(const char* key,
                                        const char* env_var,
                                        const char* opt_out_hint,
                                        const char* active_reason,
                                        const char* inactive_reason,
                                        bool eligible,
                                        const EnvLookup& env_fn,
                                        ResolvedDefaults* out) {
    const char* raw = get_env_raw(env_fn, env_var);
    if (!eligible && raw == nullptr) return;

    ResolvedDefault e;
    e.key          = key;
    e.base_value   = eligible ? "on" : "off";
    e.opt_out_hint = opt_out_hint;
    if (!eligible) {
        e.value             = "off";
        e.source            = env_is_exact_zero(raw) ? DefaultSource::LegacyOptinIgnored
                                                     : DefaultSource::BaseDefault;
        e.changed_from_base = false;
        e.reason            = inactive_reason;
    } else if (env_is_exact_zero(raw)) {
        e.value             = "off";
        e.source            = DefaultSource::OptOut;
        e.changed_from_base = true;
        e.reason            = std::string("disabled via ") + opt_out_hint;
    } else if (env_is_exact_one(raw)) {
        e.value             = "on";
        e.source            = DefaultSource::LegacyOptinIgnored;
        e.changed_from_base = false;
        e.reason            = active_reason;
    } else {
        e.value             = "on";
        e.source            = DefaultSource::DefaultOn;
        e.changed_from_base = false;
        e.reason            = active_reason;
    }
    out->entries.push_back(std::move(e));
}

/* ---- Wave-1 Rule: <think>-deferred reasoner grammar (Bucket A1) ----
 * Pre-policy base behavior (and -DRAD_OMNI_ONLY=OFF) already has <think>-deferred grammar
 * enabled by default; formalizing it here adds explicit opt-out (--no-defer-think-grammar /
 * YAML defer-think-grammar: false) and keeps --no-omni-defaults 100% consistent with
 * -DRAD_OMNI_ONLY=OFF. */
void resolve_defer_think_grammar(bool master_disabled, Config* cfg, ResolvedDefaults* out) {
    const bool user_no  = has_user_flag(*cfg, "--no-defer-think-grammar");
    const bool user_pos = has_user_flag(*cfg, "--defer-think-grammar");
    const bool user_any = user_no || user_pos;

    ResolvedDefault e;
    e.key          = "defer-think-grammar";
    e.base_value   = "on";
    e.opt_out_hint = "--no-defer-think-grammar";

    if (user_any && !cfg->defer_think_grammar) {
        e.value             = "off";
        e.source            = DefaultSource::OptOut;
        e.reason            = "explicitly disabled by user (--no-defer-think-grammar / defer-think-grammar: false)";
        e.changed_from_base = true;
    } else if (user_any && cfg->defer_think_grammar) {
        e.value             = "on";
        e.source            = DefaultSource::LegacyOptinIgnored;
        e.reason            = "already default ON (-87% GBNF mask walks during <think>, 0 KL drift)";
        e.changed_from_base = false;
    } else if (master_disabled) {
        cfg->defer_think_grammar = true;
        e.value                  = "on";
        e.source                 = DefaultSource::BaseDefault;
        e.reason                 = "base default ON (matches -DRAD_OMNI_ONLY=OFF; use --no-defer-think-grammar to disable)";
        e.changed_from_base      = false;
    } else {
        cfg->defer_think_grammar = true;
        e.value                  = "on";
        e.source                 = DefaultSource::DefaultOn;
        e.reason                 = "-87% GBNF mask walks during <think>, 0 KL drift, 6/6 bit-exact";
        e.changed_from_base      = false;
    }
    out->entries.push_back(std::move(e));
}

/* Forward declarations for VRAM/RAM helpers shared by KV-tier & arena-guard resolvers. */
int64_t effective_card_vram_bytes(const AutoPolicyContext& ctx);
int64_t effective_host_ram_bytes(const AutoPolicyContext& ctx);
bool    is_co_resident_vram(const AutoPolicyContext& ctx);

/* ---- Wave-2/v3.1.0 Rule: Empirically Verified VRAM-Tiered Per-Model KV Cache Policy ----
 * Promotes kv-cache-dtype strictly from verified model profiles when master policy is active
 * and execution mode is not deterministic/KLD/calib/capture:
 *   - VerifiedI6r (+ optional allow_tight_vram_i4r):
 *       1. On <= 18 GiB/card (16 GB tier) OR 32 GB tp=1 cards with < 6 GiB post-weight KV
 *          headroom, promotes to "i4r" (VerifiedI4rTight) when geometry & backend support i4r.
 *       2. Otherwise promotes to "i6r" (VerifiedI6r) when geometry & backend support i6r.
 *       3. Automatically falls back to "i8" (VerifiedI8) when backend lacks i6r/i4r (e.g.
 *          Blackwell libbw today) or geometry is outside h256/gqa{6,12}.
 *       4. Falls back to lossless "bf16" if backend lacks i8 as well.
 *   - VerifiedI8: promotes to "i8" when backend supports i8, else lossless "bf16".
 *   - VerifiedFp8: promotes to "fp8" ONLY when loaded arch plugin advertises kv_fp8_ok != 0.
 *   - PinnedBf16Sensitive (e.g. Inkling-2) & UntestedSafeBf16: stay lossless "bf16". */
void resolve_kv_cache_policy(const ModelDefaultProfile* profile,
                             const AutoPolicyContext& ctx,
                             bool master_disabled,
                             bool cvec_capture,
                             Config* cfg,
                             ResolvedDefaults* out) {
    /* Roll back any prior omni-auto KV assignment so re-resolving on a changed mode/context
     * is cleanly idempotent and never leaks a stale auto-promoted dtype or PRO-KV flag. */
    if (auto it = cfg->given.find("--kv-cache-dtype");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->given.erase(it);
        cfg->kv_cache_dtype = "bf16";
    }
    if (auto it = cfg->given.find("--kv-prokv");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->given.erase(it);
        cfg->kv_prokv = false;
    }
    if (auto it = cfg->given.find("--kv-sliding-bf16");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->given.erase(it);
        cfg->kv_sliding_bf16 = false;
    }
    if (auto it = cfg->given.find("--kv-sink-tokens");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->given.erase(it);
        cfg->kv_sink_tokens = 0;
    }

    const uint32_t cur_backend = detect_policy_backend(ctx.gpu_arch, ctx.device_backend);
    const bool user_prokv = has_user_flag(*cfg, "--kv-prokv");
    const bool user_swa   = has_user_flag(*cfg, "--kv-sliding-bf16");
    const bool user_sink  = has_user_flag(*cfg, "--kv-sink-tokens");
    /* OMNI-ONLY v3.4.0: Gemma-4 dense global h512 v_from_k=1 PRO-KV i6-4r bundle is
     * empirically verified ONLY on AMD RDNA4 (libr4d, kBackendR4d: 120/140 vs 118/140 dev,
     * 20/20 32K/64K multi-hop recall, 2.84x context, 4.14x DFlash2 verify). NEVER auto-enabled
     * on NVIDIA libbw (until ported & certified), CPU host, Gemma-4 MoE, or without PRO-KV. */
    const bool gemma4_prokv_cert =
        (ctx.model_arch == "gemma4") && (cur_backend == kBackendR4d) && ctx.has_gemma4_prokv_ops;
    const bool user_opted_out_prokv_bundle =
        (user_prokv && !cfg->kv_prokv) ||
        (user_swa && !cfg->kv_sliding_bf16) ||
        (user_sink && cfg->kv_sink_tokens == 0);

    const bool profile_wants_i8 =
        profile &&
        profile->kv_test_status == KvTestStatus::VerifiedI8 &&
        profile->kv_cache_dtype.has_value() &&
        (*profile->kv_cache_dtype == "i8");
    const bool profile_wants_fp8 =
        profile &&
        profile->kv_test_status == KvTestStatus::VerifiedFp8 &&
        profile->kv_cache_dtype.has_value() &&
        (*profile->kv_cache_dtype == "fp8");
    const bool profile_wants_i64r =
        profile &&
        profile->kv_test_status == KvTestStatus::VerifiedI6_4r &&
        profile->kv_cache_dtype.has_value() &&
        (*profile->kv_cache_dtype == "i6-4r" || *profile->kv_cache_dtype == "i64r");
    const bool profile_wants_i6r =
        profile &&
        (profile->kv_test_status == KvTestStatus::VerifiedI6r ||
         profile->kv_test_status == KvTestStatus::VerifiedI4rTight) &&
        profile->kv_cache_dtype.has_value() &&
        (*profile->kv_cache_dtype == "i6r" || *profile->kv_cache_dtype == "i4r");
    const bool profile_wants_rot = profile_wants_i64r || profile_wants_i6r;
    const bool profile_wants_gemma4_prokv = gemma4_prokv_cert && !user_opted_out_prokv_bundle;
    const bool profile_wants_verified =
        profile_wants_i8 || profile_wants_fp8 || profile_wants_rot || profile_wants_gemma4_prokv;

    std::string   target_kv;
    bool          target_supported = false;
    DefaultSource target_source    = DefaultSource::AutoModel;
    KvTestStatus  resolved_status  = profile ? profile->kv_test_status : KvTestStatus::UntestedSafeBf16;
    std::string   promote_reason;
    std::string   unsupported_reason;

    out->model_profile.active_backend = verified_backends_name(cur_backend);
    out->model_profile.verified_i64r_backends =
        gemma4_prokv_cert
            ? verified_backends_name(kBackendR4d)
            : (profile ? verified_backends_name(profile->verified_i64r_backends) : "none");
    out->model_profile.verified_i6r_backends =
        profile ? verified_backends_name(profile->verified_i6r_backends) : "none";
    out->model_profile.verified_i4r_backends =
        profile ? verified_backends_name(profile->verified_i4r_backends) : "none";
    out->model_profile.kv_fallback_reason.clear();

    auto append_probe_detail = [](const std::string& base, const std::string& detail) -> std::string {
        if (detail.empty()) return base;
        return base + " (" + detail + ")";
    };

    if (profile_wants_gemma4_prokv) {
        target_kv        = "i6-4r";
        target_supported = true;
        target_source    = DefaultSource::AutoModel;
        resolved_status  = KvTestStatus::VerifiedI6_4r;
        promote_reason   =
            "Gemma-4 RDNA4 verified PRO-KV i6-4r (120/140 vs 118/140 dev, 20/20 32K/64K recall, "
            "2.84x context, 4.14x DFlash2 verify; kv-prokv=on, kv-sliding-bf16=on, kv-sink-tokens=4)";
    } else if (profile_wants_fp8) {
        if (ctx.probe.kv_fp8_ok != 0) {
            target_kv        = "fp8";
            target_supported = true;
            resolved_status  = KvTestStatus::VerifiedFp8;
            promote_reason   = "verified model profile '" + profile->profile_id + "' (" + profile->kv_evidence + ")";
        } else {
            unsupported_reason = "kept lossless bf16 (loaded arch plugin did not advertise kv_fp8_ok)";
            out->model_profile.kv_fallback_reason = unsupported_reason;
        }
    } else if (profile_wants_rot) {
        const bool rot_hd_ok =
            profile->verified_head_dims.empty() ||
            std::find(profile->verified_head_dims.begin(), profile->verified_head_dims.end(),
                      ctx.model_head_dim) != profile->verified_head_dims.end();
        const bool rot_geom_ok =
            rot_hd_ok &&
            (!profile->kv_i6r_requires_h256_gqa6_12 ||
             (ctx.model_head_dim == 256 && (ctx.model_gqa == 6 || ctx.model_gqa == 12)));
        const bool i64r_backend_cert =
            (cur_backend != kBackendNone) &&
            ((profile->verified_i64r_backends & cur_backend) != 0);
        const bool i6r_backend_cert =
            (cur_backend != kBackendNone) &&
            ((profile->verified_i6r_backends & cur_backend) != 0);
        const bool i4r_backend_cert =
            (cur_backend != kBackendNone) &&
            ((profile->verified_i4r_backends & cur_backend) != 0);

        const int64_t eff_vram = effective_card_vram_bytes(ctx);
        const bool is_16g_tier = (eff_vram > 0 && eff_vram <= kVram16GbTierBytes);
        const int64_t exp_w = std::max<int64_t>(0, ctx.expert_weight_bytes_per_card);
        const int64_t total_gpu_w =
            (ctx.static_weight_bytes_per_card >= 0)
                ? ((INT64_MAX - ctx.static_weight_bytes_per_card < exp_w)
                       ? INT64_MAX
                       : (ctx.static_weight_bytes_per_card + exp_w))
                : -1;
        /* Enforce < 6 GiB post-weight KV headroom on BOTH 16 GB and 32 GB tp=1 tiers so a small
         * model with ample free VRAM on a 16 GB card never downgrades to 4-bit i4r. When weight
         * estimation is unavailable (total_gpu_w < 0), treat the 16 GB tier conservatively as
         * tight so a verified dense model cannot accidentally OOM on i6r/i6-4r. */
        const bool has_tight_headroom =
            (total_gpu_w >= 0) && ((eff_vram - total_gpu_w) < kTightKvHeadroomBytes);
        const bool is_16g_tight = is_16g_tier && (total_gpu_w < 0 || has_tight_headroom);
        const bool is_32g_tp1_tight =
            (ctx.tp == 1 && eff_vram > kVram16GbTierBytes && eff_vram <= kVram32GbTierMaxBytes &&
             has_tight_headroom);
        const bool want_tight_i4r = profile->allow_tight_vram_i4r && (is_16g_tight || is_32g_tp1_tight);
        const std::string primary_rot = profile_wants_i64r ? "i6-4r" : "i6r";

        if (want_tight_i4r && rot_geom_ok && i4r_backend_cert && ctx.has_kv_i4r_ops) {
            target_kv        = "i4r";
            target_supported = true;
            target_source    = DefaultSource::AutoHw;
            resolved_status  = KvTestStatus::VerifiedI4rTight;
            promote_reason   = is_16g_tight
                                   ? (total_gpu_w < 0
                                          ? "tight-VRAM 16 GB tier (<= 18 GiB/card, weight size unknown — conservative i4r) promoted verified profile '" +
                                                profile->profile_id + "' to i4r (" + profile->kv_evidence + ")"
                                          : "tight-VRAM 16 GB tier (<= 18 GiB/card, < 6 GiB post-weight KV headroom) promoted verified profile '" +
                                                profile->profile_id + "' to i4r (" + profile->kv_evidence + ")")
                                   : "tight-VRAM 32 GB tp=1 (< 6 GiB post-weight KV headroom) promoted verified profile '" +
                                         profile->profile_id + "' to i4r (" + profile->kv_evidence + ")";
        } else if (profile_wants_i64r && rot_geom_ok && i64r_backend_cert && ctx.has_kv_i64r_ops) {
            target_kv        = "i6-4r";
            target_supported = true;
            target_source    = DefaultSource::AutoModel;
            resolved_status  = KvTestStatus::VerifiedI6_4r;
            if (want_tight_i4r) {
                const std::string tight_fb = !i4r_backend_cert
                    ? ("tight-VRAM i4r -> i6-4r fallback: backend '" +
                       out->model_profile.active_backend + "' not certified for i4r (verified='" +
                       out->model_profile.verified_i4r_backends + "')")
                    : append_probe_detail("tight-VRAM i4r -> i6-4r fallback: backend lacks i4r kernels",
                                          ctx.kv_i4r_probe_fail_reason);
                out->model_profile.kv_fallback_reason = tight_fb;
                promote_reason = "verified model profile '" + profile->profile_id + "' i6-4r (" +
                                 tight_fb + "; " + profile->kv_evidence + ")";
            } else {
                promote_reason = "verified model profile '" + profile->profile_id + "' (" +
                                 profile->kv_evidence + ")";
            }
        } else if (rot_geom_ok && i6r_backend_cert && ctx.has_kv_i6r_ops) {
            target_kv        = "i6r";
            target_supported = true;
            target_source    = DefaultSource::AutoModel;
            resolved_status  = KvTestStatus::VerifiedI6r;
            if (profile_wants_i64r) {
                const std::string i64r_fb = !i64r_backend_cert
                    ? ("i6-4r -> i6r fallback: backend '" +
                       out->model_profile.active_backend + "' not certified for i6-4r (verified='" +
                       out->model_profile.verified_i64r_backends + "')")
                    : append_probe_detail("i6-4r -> i6r fallback: backend lacks i6-4r kernels",
                                          ctx.kv_i64r_probe_fail_reason);
                out->model_profile.kv_fallback_reason = i64r_fb;
                promote_reason = "verified model profile '" + profile->profile_id + "' i6r (" +
                                 i64r_fb + "; " + profile->kv_evidence + ")";
            } else if (want_tight_i4r) {
                const std::string tight_fb = !i4r_backend_cert
                    ? ("tight-VRAM i4r -> i6r fallback: backend '" +
                       out->model_profile.active_backend + "' not certified for i4r (verified='" +
                       out->model_profile.verified_i4r_backends + "')")
                    : append_probe_detail("tight-VRAM i4r -> i6r fallback: backend lacks i4r kernels",
                                          ctx.kv_i4r_probe_fail_reason);
                out->model_profile.kv_fallback_reason = tight_fb;
                promote_reason = "verified model profile '" + profile->profile_id + "' i6r (" +
                                 tight_fb + "; " + profile->kv_evidence + ")";
            } else {
                promote_reason = "verified model profile '" + profile->profile_id + "' (" +
                                 profile->kv_evidence + ")";
            }
        } else if (ctx.has_kv_i8_ops) {
            target_kv        = "i8";
            target_supported = true;
            target_source    = DefaultSource::AutoModel;
            resolved_status  = KvTestStatus::VerifiedI8;
            std::string fb;
            if (!rot_geom_ok) {
                fb = primary_rot + " -> i8 fallback: geometry head_dim=" +
                     std::to_string(ctx.model_head_dim) + ", gqa=" +
                     std::to_string(ctx.model_gqa) + " outside verified profile bounds";
            } else if (profile_wants_i64r && !i64r_backend_cert) {
                fb = "i6-4r -> i8 fallback: backend '" + out->model_profile.active_backend +
                     "' not yet certified for i6-4r (verified_i64r_backends='" +
                     out->model_profile.verified_i64r_backends + "')";
            } else if (!profile_wants_i64r && !i6r_backend_cert) {
                fb = "i6r -> i8 fallback: backend '" + out->model_profile.active_backend +
                     "' not yet certified for i6r (verified_i6r_backends='" +
                     out->model_profile.verified_i6r_backends + "')";
            } else {
                const std::string& rot_detail =
                    profile_wants_i64r
                        ? (!ctx.kv_i64r_probe_fail_reason.empty()
                               ? ctx.kv_i64r_probe_fail_reason
                               : (i6r_backend_cert ? ctx.kv_i6r_probe_fail_reason
                                                   : ctx.kv_i64r_probe_fail_reason))
                        : ctx.kv_i6r_probe_fail_reason;
                fb = append_probe_detail(primary_rot + " -> i8 fallback: backend capability probe failed",
                                         rot_detail);
            }
            out->model_profile.kv_fallback_reason = fb;
            promote_reason = "verified model profile '" + profile->profile_id + "' (" + fb + ")";
        } else {
            std::string fb;
            if (!rot_geom_ok) {
                fb = primary_rot + " -> bf16 fallback: geometry outside verified bounds and backend lacks i8 KV kernels";
            } else if ((profile_wants_i64r && !i64r_backend_cert) || (!profile_wants_i64r && !i6r_backend_cert)) {
                fb = primary_rot + " -> bf16 fallback: backend '" + out->model_profile.active_backend +
                     "' not certified for " + primary_rot + " and lacks i8 KV kernels";
            } else {
                const std::string& rot_detail =
                    (profile_wants_i64r && !ctx.kv_i64r_probe_fail_reason.empty())
                        ? ctx.kv_i64r_probe_fail_reason
                        : ((!profile_wants_i64r || i6r_backend_cert) && !ctx.kv_i6r_probe_fail_reason.empty()
                               ? ctx.kv_i6r_probe_fail_reason
                               : ctx.kv_i8_probe_fail_reason);
                fb = append_probe_detail(
                    primary_rot + " -> bf16 fallback: backend lacks rotated " + primary_rot + " and i8 KV kernels",
                    rot_detail);
            }
            out->model_profile.kv_fallback_reason = fb;
            unsupported_reason = "kept lossless bf16 (" + fb + ")";
        }
    } else if (profile_wants_i8) {
        if (ctx.has_kv_i8_ops) {
            target_kv        = "i8";
            target_supported = true;
            resolved_status  = KvTestStatus::VerifiedI8;
            promote_reason   = "verified model profile '" + profile->profile_id + "' (" + profile->kv_evidence + ")";
        } else {
            const std::string fb = append_probe_detail(
                "i8 -> bf16 fallback: backend lacks i8 KV kernels",
                ctx.kv_i8_probe_fail_reason);
            out->model_profile.kv_fallback_reason = fb;
            unsupported_reason = "kept lossless bf16 (" + fb + ")";
        }
    }

    const bool profile_pins_bf16 =
        profile && (profile->kv_test_status == KvTestStatus::PinnedBf16Sensitive);
    const bool mode_blocks_verified =
        cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const bool policy_promotes =
        profile_wants_verified && target_supported && !master_disabled && !mode_blocks_verified;
    const bool given = has_user_flag(*cfg, "--kv-cache-dtype");
    const std::string cur_val = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
    if (given || master_disabled || mode_blocks_verified) {
        /* No automatic fallback occurred when the user explicitly chose a dtype or when
         * --no-omni-defaults / deterministic / KLD / calib / cvec_capture suppressed promotion. */
        out->model_profile.kv_fallback_reason.clear();
    }
    if (gemma4_prokv_cert && user_opted_out_prokv_bundle &&
        !master_disabled && !mode_blocks_verified) {
        out->model_profile.kv_test_status = KvTestStatus::VerifiedI6_4r;
    }
    if (profile && profile_wants_verified) {
        if (policy_promotes && (!given || cur_val == target_kv)) {
            out->model_profile.kv_test_status = resolved_status;
        } else if (!target_supported && !given && !master_disabled && !mode_blocks_verified) {
            out->model_profile.kv_test_status = KvTestStatus::UntestedSafeBf16;
        }
    }
    const std::string opt_in_hint =
        (profile_wants_verified && target_supported)
            ? ("--kv-cache-dtype " + target_kv)
            : (profile_wants_verified ? "--kv-cache-dtype bf16" : "--kv-cache-dtype i8");

    ResolvedDefault e;
    e.key        = "kv-cache-dtype";
    e.base_value = "bf16";

    if (given) {
        e.value = cur_val;
        if (cur_val == "bf16") {
            e.opt_out_hint   = opt_in_hint;
            e.is_lossy_guard = true;
            if (policy_promotes) {
                e.source = DefaultSource::OptOut;
                e.reason = "explicitly opted out of verified model-profile " + target_kv +
                           " KV cache (--kv-cache-dtype bf16)";
            } else {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = profile_pins_bf16
                               ? profile->kv_evidence
                               : "matches lossless bf16 default";
            }
            e.changed_from_base = false;
        } else if (policy_promotes && cur_val == target_kv) {
            e.opt_out_hint      = "--kv-cache-dtype bf16";
            e.is_lossy_guard    = false;
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches resolved model-profile " + target_kv +
                                  " KV target (" + promote_reason + ")";
            e.changed_from_base = true;
        } else {
            e.opt_out_hint      = "--kv-cache-dtype bf16";
            e.is_lossy_guard    = true;
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit user KV cache dtype override";
            e.changed_from_base = (cur_val != "bf16");
        }
    } else if (policy_promotes) {
        cfg->kv_cache_dtype = target_kv;
        cfg->given["--kv-cache-dtype"] = "omni-auto (model-profile: " + profile->profile_id + ")";
        e.value             = target_kv;
        e.opt_out_hint      = "--kv-cache-dtype bf16";
        e.is_lossy_guard    = false;
        e.source            = target_source;
        e.reason            = promote_reason;
        e.changed_from_base = true;
    } else if (profile_wants_verified && !target_supported) {
        e.value             = "bf16";
        e.opt_out_hint      = "--kv-cache-dtype bf16";
        e.is_lossy_guard    = false;
        e.source            = DefaultSource::BaseDefault;
        e.reason            = unsupported_reason;
        e.changed_from_base = false;
    } else if (profile_wants_verified && master_disabled) {
        e.value             = "bf16";
        e.opt_out_hint      = opt_in_hint;
        e.is_lossy_guard    = true;
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to lossless bf16 via --no-omni-defaults";
        e.changed_from_base = false;
    } else if (profile_wants_verified && mode_blocks_verified) {
        e.value             = "bf16";
        e.opt_out_hint      = opt_in_hint;
        e.is_lossy_guard    = true;
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "pinned lossless bf16 for deterministic/KLD/calib/capture mode";
        e.changed_from_base = false;
    } else if (profile_pins_bf16) {
        e.value             = "bf16";
        e.opt_out_hint      = "--kv-cache-dtype i8";
        e.is_lossy_guard    = true;
        e.source            = master_disabled ? DefaultSource::BaseDefault : DefaultSource::AutoModel;
        e.reason            = profile->kv_evidence;
        e.changed_from_base = false;
    } else if (gemma4_prokv_cert && user_opted_out_prokv_bundle &&
               !master_disabled && !mode_blocks_verified) {
        e.value             = "bf16";
        e.opt_out_hint      = "--kv-cache-dtype i6-4r --kv-prokv on --kv-sliding-bf16 on --kv-sink-tokens 4";
        e.is_lossy_guard    = true;
        e.source            = DefaultSource::OptOut;
        e.reason            = "kept lossless bf16 because user opted out of Gemma-4 PRO-KV bundle";
        e.changed_from_base = false;
    } else {
        e.value             = cur_val;
        e.opt_out_hint      = "--kv-cache-dtype i8";
        e.is_lossy_guard    = true;
        e.source            = DefaultSource::BaseDefault;
        if (ctx.model_arch == "gemma4" && cur_backend == kBackendR4d &&
            !ctx.has_gemma4_prokv_ops && !ctx.gemma4_prokv_probe_fail_reason.empty()) {
            e.reason = "kept lossless bf16 (Gemma-4 PRO-KV unavailable: " +
                       ctx.gemma4_prokv_probe_fail_reason + ")";
        } else {
            e.reason = profile && !profile->kv_evidence.empty()
                           ? profile->kv_evidence
                           : "untested model -- stays safe lossless bf16";
        }
        e.changed_from_base = (cur_val != "bf16");
    }
    out->entries.push_back(std::move(e));

    /* Companion PRO-KV flags for Gemma-4 RDNA4 when rotated KV (i6-4r / i6r / i4r) is active
     * (either auto-promoted above or explicitly requested by the user without opting out of
     * the PRO-KV bundle). Respects explicit opt-outs (--kv-prokv off, --kv-sliding-bf16 off,
     * --kv-sink-tokens 0) and deterministic/KLD/calib/capture/--no-omni-defaults. */
    const std::string final_kv = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
    const bool final_kv_is_rot =
        (final_kv == "i6-4r" || final_kv == "i64r" || final_kv == "i6r" || final_kv == "i4r");
    const bool auto_prokv_companions =
        gemma4_prokv_cert && !master_disabled && !mode_blocks_verified &&
        final_kv_is_rot && !user_opted_out_prokv_bundle;

    if (auto_prokv_companions || (gemma4_prokv_cert && (user_prokv || user_swa || user_sink))) {
        /* 1. kv-prokv */
        {
            ResolvedDefault pe;
            pe.key          = "kv-prokv";
            pe.base_value   = "off";
            pe.opt_out_hint = "--kv-prokv off";
            if (user_prokv) {
                pe.value             = cfg->kv_prokv ? "on" : "off";
                pe.changed_from_base = cfg->kv_prokv;
                if (!cfg->kv_prokv) {
                    pe.source = (!master_disabled && !mode_blocks_verified)
                                    ? DefaultSource::OptOut
                                    : DefaultSource::LegacyOptinIgnored;
                    pe.reason = "explicitly disabled by user (--kv-prokv off)";
                } else if (auto_prokv_companions) {
                    pe.source = DefaultSource::LegacyOptinIgnored;
                    pe.reason = "matches Gemma-4 RDNA4 PRO-KV auto-default";
                } else {
                    pe.source = DefaultSource::UserOverride;
                    pe.reason = "explicit user --kv-prokv on";
                }
            } else if (auto_prokv_companions) {
                cfg->kv_prokv = true;
                cfg->given["--kv-prokv"] = "omni-auto (gemma4-prokv)";
                pe.value             = "on";
                pe.source            = DefaultSource::AutoModel;
                pe.reason            = "Gemma-4 RDNA4 PRO-KV pre-RoPE K/V centering for lossless-parity " + final_kv + " global KV";
                pe.changed_from_base = true;
            }
            if (!pe.value.empty()) out->entries.push_back(std::move(pe));
        }

        /* 2. kv-sliding-bf16 */
        {
            ResolvedDefault se;
            se.key          = "kv-sliding-bf16";
            se.base_value   = "off";
            se.opt_out_hint = "--kv-sliding-bf16 off";
            if (user_swa) {
                se.value             = cfg->kv_sliding_bf16 ? "on" : "off";
                se.changed_from_base = cfg->kv_sliding_bf16;
                if (!cfg->kv_sliding_bf16) {
                    se.source = (!master_disabled && !mode_blocks_verified)
                                    ? DefaultSource::OptOut
                                    : DefaultSource::LegacyOptinIgnored;
                    se.reason = "explicitly disabled by user (--kv-sliding-bf16 off)";
                } else if (auto_prokv_companions) {
                    se.source = DefaultSource::LegacyOptinIgnored;
                    se.reason = "matches Gemma-4 RDNA4 PRO-KV lossless sliding-window BF16 default";
                } else {
                    se.source = DefaultSource::UserOverride;
                    se.reason = "explicit user --kv-sliding-bf16 on";
                }
            } else if (auto_prokv_companions) {
                cfg->kv_sliding_bf16 = true;
                cfg->given["--kv-sliding-bf16"] = "omni-auto (gemma4-prokv)";
                se.value             = "on";
                se.source            = DefaultSource::AutoModel;
                se.reason            = "keeps Gemma-4 50 sliding-window layers in lossless bf16 alongside PRO-KV " + final_kv + " global KV";
                se.changed_from_base = true;
            }
            if (!se.value.empty()) out->entries.push_back(std::move(se));
        }

        /* 3. kv-sink-tokens */
        {
            ResolvedDefault ke;
            ke.key          = "kv-sink-tokens";
            ke.base_value   = "0";
            ke.opt_out_hint = "--kv-sink-tokens 0";
            if (user_sink) {
                ke.value             = std::to_string(cfg->kv_sink_tokens);
                ke.changed_from_base = (cfg->kv_sink_tokens != 0);
                if (cfg->kv_sink_tokens == 0) {
                    ke.source = (!master_disabled && !mode_blocks_verified)
                                    ? DefaultSource::OptOut
                                    : DefaultSource::LegacyOptinIgnored;
                    ke.reason = "explicitly disabled by user (--kv-sink-tokens 0)";
                } else if (auto_prokv_companions && cfg->kv_sink_tokens == 4) {
                    ke.source = DefaultSource::LegacyOptinIgnored;
                    ke.reason = "matches Gemma-4 RDNA4 PRO-KV 4-token lossless <bos> sink default";
                } else {
                    ke.source = DefaultSource::UserOverride;
                    ke.reason = "explicit user --kv-sink-tokens";
                }
            } else if (auto_prokv_companions) {
                cfg->kv_sink_tokens = 4;
                cfg->given["--kv-sink-tokens"] = "omni-auto (gemma4-prokv)";
                ke.value             = "4";
                ke.source            = DefaultSource::AutoModel;
                ke.reason            = "preserves 4 lossless bf16 <bos> attention-sink tokens per sequence for Gemma-4 PRO-KV";
                ke.changed_from_base = true;
            }
            if (!ke.value.empty()) out->entries.push_back(std::move(ke));
        }
    }
}

/* Helper: true when live free-VRAM headroom after actual on-card static weights is < 4.5 GiB
 * (covers 13.37 GiB Qwen3.8-27B on 16 GB RTX 4080/5070 Ti AND 21.9 GiB Gemma-4-31B on 24 GB
 * RTX 4090, as well as 8/12 GB sm_89 cards). `vision_static_delta` adjusts
 * `ctx.static_weight_bytes_per_card` to exact post-vision-placement on-card static bytes
 * (including the tower when forced in VRAM or when host RAM cannot pin it, excluding it when
 * placed in RAM). */
bool is_tight_live_headroom_profile(const AutoPolicyContext& ctx,
                                    int64_t eff_vram,
                                    int64_t vision_static_delta) {
    if (eff_vram <= 0 || ctx.static_weight_bytes_per_card < 0) return false;
    const __int128 on_card_static =
        (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta;
    return ((__int128)eff_vram - on_card_static) < (__int128)kLiveTightHeadroomBytes;
}

/* Helper: true when actual on-card static weights (post final vision-tower placement) exceed
 * live free VRAM minus 1.5 GiB (e.g. 8/12 GB RTX 4060/4070 sm_89 cards or desktop 24 GB RTX
 * 4090 with display VRAM overhead). */
bool needs_live_layer_tiering(const AutoPolicyContext& ctx,
                              int64_t eff_vram,
                              int64_t vision_static_delta) {
    if (eff_vram <= 0 || ctx.static_weight_bytes_per_card < 0) return false;
    const __int128 on_card_static =
        (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta;
    if (on_card_static <= 0) return false;
    return on_card_static > ((__int128)eff_vram - (__int128)kLiveLayerOffloadBytes);
}

/* ---- v3.1.0 / v3.2.0 Rule: Live Free-VRAM Headroom Activation-Arena Guard (OMNI-ONLY — DO NOT UPSTREAM) ----
 * On <= 18 GiB/card GPUs (e.g. 16 GB desktop cards or --gpu-memory-mib 15360), the stock
 * max_num_batched_tokens = 2048 allocates a ~4.35 GiB activation arena that OOMs dense 27B
 * models, whereas 512 shrinks the arena ~7.5x to ~536 MiB. Whenever live post-static headroom
 * (free_vram - static_weights) < 4.5 GiB on ANY VRAM tier (e.g. 12.12 GiB Qwen3.8-27B on 16 GB
 * RTX 4080/5070 Ti OR 21.9 GiB Gemma-4-31B on 24 GB RTX 4090), tightening unset max_tok to 256
 * halves the logits + GDN chunk arena (~0.85 -> ~0.42 GiB). Strictly skipped for media generators
 * (probe.gen_rows > 0), embedding / reranker / classifier models (is_embedding_model == true),
 * deterministic/KLD/calib/capture modes, --no-omni-defaults, and explicit user overrides. */
void resolve_max_num_batched_tokens_guard(const AutoPolicyContext& ctx,
                                          bool master_disabled,
                                          bool cvec_capture,
                                          int64_t vision_static_delta,
                                          Config* cfg,
                                          ResolvedDefaults* out) {
    const int64_t base_max_tok   = (ctx.probe.gen_rows > 0) ? (int64_t)ctx.probe.gen_rows : 2048;
    const int64_t eff_vram       = effective_card_vram_bytes(ctx);
    const bool is_16g_tier       = (eff_vram > 0 && eff_vram <= kVram16GbTierBytes);
    const bool is_tight_headroom = is_tight_live_headroom_profile(ctx, eff_vram, vision_static_delta);
    const int64_t target_cap     = is_tight_headroom ? kMaxTok16GbTightStaticCap : kMaxTok16GbCap;
    const bool eligible          = (is_16g_tier || is_tight_headroom) &&
                                   (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model;
    const bool user_set          = has_user_flag(*cfg, "--max-num-batched-tokens");
    const auto git               = cfg->given.find("--max-num-batched-tokens");
    const bool was_omni_auto     = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
    if (!eligible && !user_set) {
        if (was_omni_auto) {
            cfg->max_tok = base_max_tok;
            cfg->given.erase("--max-num-batched-tokens");
        }
        return;
    }

    const bool mode_blocks =
        cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const bool policy_active = eligible && !master_disabled && !mode_blocks;

    ResolvedDefault e;
    e.key          = "max-num-batched-tokens";
    e.base_value   = std::to_string(base_max_tok);
    e.opt_out_hint = "--max-num-batched-tokens " + std::to_string(base_max_tok);

    if (user_set) {
        e.value = std::to_string(cfg->max_tok);
        if (policy_active && cfg->max_tok == target_cap) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = is_tight_headroom
                ? "matches tight live-headroom (< 4.5 GiB free - static) activation-arena cap (256)"
                : "matches 16 GB VRAM-tier activation-arena cap (512)";
        } else if (policy_active && cfg->max_tok == base_max_tok) {
            e.source = DefaultSource::OptOut;
            e.reason = "explicitly kept " + std::to_string(base_max_tok) +
                       " under VRAM headroom guard (--max-num-batched-tokens " +
                       std::to_string(base_max_tok) + ")";
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --max-num-batched-tokens";
        }
        e.changed_from_base = (cfg->max_tok != base_max_tok);
    } else if (policy_active && (cfg->max_tok > target_cap || was_omni_auto)) {
        cfg->max_tok = target_cap;
        cfg->given["--max-num-batched-tokens"] = is_tight_headroom
            ? "omni-auto (hw-live-headroom-arena)"
            : "omni-auto (hw-16gb-arena)";
        e.value             = std::to_string(target_cap);
        e.source            = DefaultSource::AutoHw;
        e.reason            = is_tight_headroom
            ? "tight live VRAM headroom (free - static < 4.5 GiB): caps activation/logits/GDN arena at 256 (~0.85 -> ~0.42 GiB) to prevent OOM and preserve KV headroom"
            : "16 GB VRAM tier (<= 18 GiB/card): caps activation arena ~7.5x (~4.35 GiB -> ~536 MiB) to prevent OOM and unlock long context";
        e.changed_from_base = (target_cap != base_max_tok);
    } else if (policy_active) {
        /* Caller pre-lowered max_tok <= target_cap without omni-auto tag. */
        cfg->given["--max-num-batched-tokens"] = is_tight_headroom
            ? "omni-auto (hw-live-headroom-arena)"
            : "omni-auto (hw-16gb-arena)";
        e.value             = std::to_string(cfg->max_tok);
        e.source            = DefaultSource::AutoHw;
        e.reason            = "VRAM headroom guard: already at or below activation-arena cap (" +
                              std::to_string(target_cap) + ")";
        e.changed_from_base = (cfg->max_tok != base_max_tok);
    } else if (eligible && master_disabled && !mode_blocks) {
        if (was_omni_auto) {
            cfg->max_tok = base_max_tok;
            cfg->given.erase("--max-num-batched-tokens");
        }
        e.value             = std::to_string(cfg->max_tok);
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to stock " + std::to_string(base_max_tok) + " via --no-omni-defaults";
        e.changed_from_base = (cfg->max_tok != base_max_tok);
    } else {
        if (was_omni_auto) {
            cfg->max_tok = base_max_tok;
            cfg->given.erase("--max-num-batched-tokens");
        }
        e.value             = std::to_string(cfg->max_tok);
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "kept stock " + std::to_string(base_max_tok) +
                              " for deterministic/KLD/calib/capture mode";
        e.changed_from_base = (cfg->max_tok != base_max_tok);
    }
    out->entries.push_back(std::move(e));
}

/* ---- v3.2.0 / v3.3.0 Rule: Vision Activation-Pass & Multi-Agent Patch Guard (OMNI-ONLY — DO NOT UPSTREAM) ----
 * Two headroom/concurrency tiers when --mm-max-patches is unset (or "auto") on a vision model:
 *   1. Tight live headroom (free_vram - static_weights < 4.5 GiB on ANY VRAM tier): caps unset
 *      --mm-max-patches to 2048 (aligned to probe.enc_merge), cutting ViT activation + staging
 *      from ~1.40 GiB -> ~0.18 GiB to prevent OOM while keeping 100% IDE OCR fidelity.
 *   2. Multi-agent serving (max_num_seqs >= 4 on non-tight cards, e.g. 24 GB / 32 GB / TP=2):
 *      caps unset --mm-max-patches to 4096 (aligned to probe.enc_merge, ~1,010 visual tokens),
 *      preventing 4K-token single-image bursts (2x-4.6x lower max decode ITL freeze) while
 *      preserving 100% IDE OCR fidelity and 100% explicit user override (--mm-max-patches 16384).
 * Strictly skipped when --mm-max-patches is explicitly set to a number by the user, on text-only
 * models, media generators, embedding models, deterministic/KLD/calib/capture modes, or
 * --no-omni-defaults. */
/* Effective max-num-seqs under Omni policy: uses the explicit user flag when set, otherwise the
 * VRAM-tier concurrency cap (even under --no-omni-defaults / --deterministic so downstream rules
 * evaluate `eligible` against what Omni defaults *would* apply rather than stock 256). */
int64_t effective_policy_max_seqs(const AutoPolicyContext& ctx, const Config& cfg) {
    if (has_user_flag(cfg, "--max-num-seqs")) return std::max<int64_t>(1, cfg.max_seqs);
    const int64_t eff_vram = effective_card_vram_bytes(ctx);
    if (eff_vram > 0 && ctx.probe.gen_rows <= 0 && !ctx.is_embedding_model) {
        int64_t tier_cap = kMaxSeqs32Gb;
        if (eff_vram <= kVram16GbTierBytes)         tier_cap = kMaxSeqs16Gb;
        else if (eff_vram < kVram32GbTierMinBytes)  tier_cap = kMaxSeqs24Gb;
        return std::min<int64_t>(std::max<int64_t>(1, cfg.max_seqs), tier_cap);
    }
    return std::max<int64_t>(1, cfg.max_seqs);
}

/* Total host-RAM pin requirement for --vision-tower-placement ram across all TP ranks: replicated
 * towers share one pinned copy from rank 0 (Planner::pin_towers), while any TP-sharded tower
 * subset pins one shard per rank (matching resolve_table_placement). */
__int128 vision_tower_host_pin_bytes(const AutoPolicyContext& ctx) {
    if (ctx.vision_tower_bytes_per_card <= 0) return 0;
    const int64_t tp_eff = std::max<int64_t>(1, ctx.tp);
    const int64_t sharded = std::clamp<int64_t>(
        ctx.vision_tower_sharded_bytes_per_card, 0, ctx.vision_tower_bytes_per_card);
    return (__int128)ctx.vision_tower_bytes_per_card +
           (__int128)(tp_eff - 1) * (__int128)sharded;
}

void resolve_mm_max_patches_guard(const AutoPolicyContext& ctx,
                                  bool master_disabled,
                                  bool cvec_capture,
                                  int64_t vision_static_delta,
                                  Config* cfg,
                                  ResolvedDefaults* out) {
    const int64_t eff_vram       = effective_card_vram_bytes(ctx);
    const int64_t policy_seqs    = effective_policy_max_seqs(ctx, *cfg);
    const bool is_tight_headroom = is_tight_live_headroom_profile(ctx, eff_vram, vision_static_delta);
    const bool is_multi_agent    = (!is_tight_headroom && policy_seqs >= kMmMaxPatchesMultiAgentMinSeqs);
    const bool has_vision        = (ctx.vision_tower_present >= 0)
                                       ? (ctx.vision_tower_present > 0)
                                       : (ctx.vision_tower_bytes_per_card > 0);
    const auto git               = cfg->given.find("--mm-max-patches");
    const bool was_omni_auto     = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
    const bool was_vision_policy_off =
        was_omni_auto && (git->second == "omni-auto (hw-vision-policy)") && (cfg->mm_max_patches == 0);
    /* Preserve vision hardware policy / Zero-OOM auto-disable (mm_max_patches = 0) already
     * resolved by resolve_vision_tower_placement(). */
    if (was_vision_policy_off) return;
    /* Only treat explicit CLI/YAML/env numeric --mm-max-patches (including 0) as user-set;
     * "--mm-max-patches auto" leaves cfg->mm_max_patches == -1 so auto policy may apply.
     * Internal Engine::declare() pre-sets (KLD, calib, media generators) set mm_max_patches >= 0
     * without inserting "--mm-max-patches" into cfg->given -- leave them untouched and silent. */
    const bool user_set          = has_user_flag(*cfg, "--mm-max-patches") && cfg->mm_max_patches >= 0;
    if (!user_set && !was_omni_auto && cfg->mm_max_patches >= 0) return;

    const int64_t merge        = (ctx.probe.enc_merge > 1) ? (int64_t)ctx.probe.enc_merge : 1;
    int64_t aligned_base       = kBaseMmMaxPatches;
    if (merge > 1) aligned_base -= aligned_base % merge;
    int64_t target_cap         = is_tight_headroom ? kMmMaxPatches16GbTightCap
                                                   : kMmMaxPatchesMultiAgentCap;
    if (merge > 1) {
        target_cap -= target_cap % merge;
        if (target_cap < merge) target_cap = merge;
    }

    const bool eligible =
        (is_tight_headroom || is_multi_agent) && has_vision &&
        (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model;
    if (!eligible && !user_set) {
        if (was_omni_auto) {
            cfg->mm_max_patches = -1;
            cfg->given.erase("--mm-max-patches");
        }
        return;
    }

    const bool mode_blocks   = cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const bool policy_active = eligible && !master_disabled && !mode_blocks;

    ResolvedDefault e;
    e.key          = "mm-max-patches";
    e.base_value   = std::to_string(kBaseMmMaxPatches);
    e.opt_out_hint = "--mm-max-patches " + std::to_string(kBaseMmMaxPatches);

    if (user_set) {
        e.value = std::to_string(cfg->mm_max_patches);
        if (policy_active && cfg->mm_max_patches == target_cap) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = is_tight_headroom
                ? ("matches tight live-headroom (< 4.5 GiB free - static) ViT activation-pass cap (" +
                   std::to_string(target_cap) + ")")
                : ("matches multi-agent (max-num-seqs >= " +
                   std::to_string(kMmMaxPatchesMultiAgentMinSeqs) +
                   ") ViT patch cap (" + std::to_string(target_cap) + ")");
        } else if (policy_active &&
                   (cfg->mm_max_patches == kBaseMmMaxPatches || cfg->mm_max_patches == aligned_base)) {
            e.source = DefaultSource::OptOut;
            e.reason = is_tight_headroom
                ? ("explicitly kept " + std::to_string(cfg->mm_max_patches) +
                   " patches under live VRAM headroom guard (--mm-max-patches " +
                   std::to_string(cfg->mm_max_patches) + ")")
                : ("explicitly kept " + std::to_string(cfg->mm_max_patches) +
                   " patches under multi-agent vision guard (--mm-max-patches " +
                   std::to_string(cfg->mm_max_patches) + ")");
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --mm-max-patches";
        }
        e.changed_from_base = (cfg->mm_max_patches != kBaseMmMaxPatches);
    } else if (policy_active) {
        cfg->mm_max_patches = target_cap;
        cfg->given["--mm-max-patches"] = is_tight_headroom
            ? "omni-auto (hw-live-headroom-vit-patches)"
            : "omni-auto (multi-agent-vit-patches)";
        e.value             = std::to_string(target_cap);
        e.source            = DefaultSource::AutoHw;
        e.reason            = is_tight_headroom
            ? ("tight live VRAM headroom (free - static < 4.5 GiB): caps ViT encoder pass at " +
               std::to_string(target_cap) +
               " patches (~1.40 GiB -> ~0.18 GiB activation/staging) to prevent OOM")
            : ("multi-agent serving (max-num-seqs=" + std::to_string(cfg->max_seqs) +
               " >= " + std::to_string(kMmMaxPatchesMultiAgentMinSeqs) +
               "): caps ViT encoder pass at " + std::to_string(target_cap) +
               " patches (~1,010 visual tokens) to prevent multi-second decode stalls while keeping 100% IDE OCR");
        e.changed_from_base = (target_cap != kBaseMmMaxPatches);
    } else if (eligible && master_disabled && !mode_blocks) {
        if (was_omni_auto) {
            cfg->mm_max_patches = -1;
            cfg->given.erase("--mm-max-patches");
        }
        e.value             = std::to_string(kBaseMmMaxPatches);
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to stock " + std::to_string(kBaseMmMaxPatches) + " via --no-omni-defaults";
        e.changed_from_base = false;
    } else {
        if (was_omni_auto) {
            cfg->mm_max_patches = -1;
            cfg->given.erase("--mm-max-patches");
        }
        e.value             = std::to_string(kBaseMmMaxPatches);
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "kept stock " + std::to_string(kBaseMmMaxPatches) +
                              " for deterministic/KLD/calib/capture mode";
        e.changed_from_base = false;
    }
    out->entries.push_back(std::move(e));
}

/* Mirrors KVManager::window_blocks_for_tokens(p, tokens_budget, true) for pre-declare VRAM
 * estimates:
 *   - Non-hybrid (kv_bpt <= 0) or bounded concurrency (eff_seqs <= 8): full window_pool_cap
 *     = kv_win_seq * eff_seqs (exact 1:1 with 16 GB / 24 GB / bounded-seq configs).
 *   - Hybrid SWA+Global (kv_bpt > 0 && kv_win_seq > 0) with eff_seqs > 8:
 *     scales kv_sliding with k = clamp((ctx_ref / 4) / win_tok, 1, 32) above 1 sequence's
 *     floor (win_tok + step_tok), matching KVManager::window_blocks_for_tokens() across
 *     short (8K/32K/64K) and long (131K/262K) contexts and arbitrary window lengths.
 * Callers pass the aggregate global token count being tested against KVManager::paged_split():
 *   - resolve_vision_tower_placement: kv_floor_tok (multi-seq KV floor)
 *   - resolve_max_model_len (fits_one): cand (exact 1-seq feasibility T >= cand, since
 *     KVManager::paged_split() is monotone in T and backs T >= cand iff global(cand) +
 *     window_blocks_for_tokens(cand) <= budget)
 *   - resolve_host_pool_mib: min_ctx (exact 1-seq minimum KV reservation T = min_ctx). */
__int128 effective_window_kv_bytes(int64_t kv_bpt, int64_t kv_win_seq, int64_t kv_win_tok,
                                   int64_t eff_seqs, int64_t ctx_ref, __int128 tokens_budget,
                                   int64_t max_tok) {
    if (kv_win_seq <= 0 || eff_seqs <= 0) return 0;
    if (kv_bpt <= 0 || eff_seqs <= 8) return (__int128)kv_win_seq * (__int128)eff_seqs;
    const int64_t win_tok =
        (kv_win_tok > 0) ? (std::min<int64_t>(kv_win_tok, INT64_MAX - 16) + 16) : 1040;
    const int64_t ref     = (ctx_ref > 0) ? ctx_ref : 131072;
    const int64_t k       = std::clamp<int64_t>((ref / 4) / win_tok, 1, 32);
    const __int128 floor_tok = (__int128)win_tok + (__int128)std::max<int64_t>(0, max_tok);
    const __int128 scaled_tok =
        (tokens_budget <= floor_tok)
            ? tokens_budget
            : (floor_tok + (tokens_budget - floor_tok) / (__int128)k);
    __int128 win_seqs = (scaled_tok + (__int128)win_tok - 1) / (__int128)win_tok;
    if (win_seqs < 1) win_seqs = 1;
    if (win_seqs > (__int128)eff_seqs) win_seqs = (__int128)eff_seqs;
    return (__int128)kv_win_seq * win_seqs;
}

/* Forward declaration: scaled KV bytes/tok helper used by headroom-gated vision placement. */
int64_t scaled_kv_bytes_per_tok(int64_t bf16_bpt, const std::string& kv_dtype);

/* ---- v3.4.0 Rule: Desktop Tight-RAM Auto host-headroom-mib Clamp (OMNI-ONLY — DO NOT UPSTREAM) ----
 * On <= 36 GiB total RAM desktop hosts (e.g. 32 GB Windows/Linux PCs with browsers/IDEs open),
 * stock --host-headroom-mib 4096 can starve pinned token embeddings and force VRAM OOM.
 * When available RAM is tight, smoothly clamp auto host-headroom-mib down toward a safe
 * 512 MiB floor (rounded to 128 MiB) and reflect the reclaimed usable RAM in `ctx` so
 * downstream placement / host-pool / prefix-cache checks stay consistent.
 * Strictly respects explicit --host-headroom-mib, --no-omni-defaults, deterministic/KLD/calib/
 * capture modes, fleet mode, and > 36 GiB workstations. */
void resolve_host_headroom_mib(AutoPolicyContext* ctx,
                               bool master_disabled,
                               bool cvec_capture,
                               Config* cfg,
                               ResolvedDefaults* out) {
    if (!ctx) return;
    constexpr int64_t kMiB = 1ll << 20;
    const int64_t total_ram = ctx->host_mem_total_bytes;
    const int64_t avail_ram = ctx->host_mem_avail_bytes;
    const bool user_set     = has_user_flag(*cfg, "--host-headroom-mib");
    const auto git          = cfg->given.find("--host-headroom-mib");
    const bool was_omni_auto =
        (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
    const bool caller_preset =
        (!user_set && !was_omni_auto && cfg->host_headroom_mib != kBaseHostHeadroomMiB);

    const bool desktop_ram =
        (total_ram > 0 && total_ram <= kDesktopTightRamMaxBytes && avail_ram > 0 &&
         !ctx->fleet_managed && ctx->probe.gen_rows <= 0 && !ctx->is_embedding_model);
    const int64_t tp_eff = std::max<int64_t>(1, ctx->tp);
    const __int128 emb_pin_b =
        (cfg->embedding_placement == TablePlacement::Ram && ctx->embed_bytes_per_card > 0)
            ? (__int128)ctx->embed_bytes_per_card * (__int128)tp_eff
            : (__int128)0;
    const int64_t emb_pin_mib =
        (emb_pin_b > 0)
            ? (int64_t)std::min<__int128>((emb_pin_b + kMiB - 1) / kMiB, (__int128)(INT64_MAX >> 20))
            : 0;
    const int64_t avail_mib    = avail_ram / kMiB;
    const int64_t min_work_mib = emb_pin_mib + 2048;
    const int64_t tight_thresh = kBaseHostHeadroomMiB + std::max<int64_t>(min_work_mib, 8192);
    int64_t target_mib         = kBaseHostHeadroomMiB;
    if (desktop_ram && avail_mib < tight_thresh) {
        const int64_t spare_after_work = avail_mib - min_work_mib;
        const int64_t raw_target =
            std::min<int64_t>(avail_mib / 4, std::max<int64_t>(kHostHeadroomFloorMiB, spare_after_work));
        int64_t aligned = (raw_target / 128) * 128;
        if (aligned < kHostHeadroomFloorMiB) aligned = kHostHeadroomFloorMiB;
        if (aligned > kBaseHostHeadroomMiB)  aligned = kBaseHostHeadroomMiB;
        target_mib = aligned;
    }

    const bool eligible = desktop_ram && (target_mib < kBaseHostHeadroomMiB) && !caller_preset;
    const bool mode_blocks = cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const bool policy_active = eligible && !master_disabled && !mode_blocks;

    if (!eligible && !user_set) {
        if (was_omni_auto) {
            const int64_t old_mib = cfg->host_headroom_mib;
            cfg->host_headroom_mib = kBaseHostHeadroomMiB;
            cfg->given.erase("--host-headroom-mib");
            if (ctx->host_mem_usable_bytes >= 0 && old_mib < kBaseHostHeadroomMiB) {
                const int64_t delta = (kBaseHostHeadroomMiB - old_mib) * kMiB;
                ctx->host_mem_usable_bytes = std::max<int64_t>(0, ctx->host_mem_usable_bytes - delta);
            }
        }
        return;
    }
    if (caller_preset) return;

    ResolvedDefault e;
    e.key          = "host-headroom-mib";
    e.base_value   = std::to_string(kBaseHostHeadroomMiB);
    e.opt_out_hint = "--host-headroom-mib " + std::to_string(kBaseHostHeadroomMiB);

    if (user_set) {
        e.value = std::to_string(cfg->host_headroom_mib);
        if (policy_active && cfg->host_headroom_mib == target_mib) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = "matches desktop tight-RAM host-headroom-mib clamp (" +
                       std::to_string(target_mib) + " MiB)";
        } else if (policy_active && cfg->host_headroom_mib == kBaseHostHeadroomMiB) {
            e.source = DefaultSource::OptOut;
            e.reason = "explicitly kept stock --host-headroom-mib " + std::to_string(kBaseHostHeadroomMiB);
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --host-headroom-mib";
        }
        e.changed_from_base = (cfg->host_headroom_mib != kBaseHostHeadroomMiB);
    } else if (policy_active) {
        const int64_t old_mib = cfg->host_headroom_mib;
        cfg->host_headroom_mib = target_mib;
        cfg->given["--host-headroom-mib"] = "omni-auto (hw-desktop-ram)";
        if (ctx->host_mem_usable_bytes >= 0 && old_mib != target_mib) {
            const int64_t delta = (old_mib - target_mib) * kMiB;
            const int64_t updated = ctx->host_mem_usable_bytes + delta;
            ctx->host_mem_usable_bytes =
                std::clamp<int64_t>(updated, 0, ctx->host_mem_avail_bytes);
        }
        e.value             = std::to_string(target_mib);
        e.source            = DefaultSource::AutoHw;
        e.reason            = "desktop host (<= 36 GiB total RAM, tight available RAM): clamps host-headroom-mib (" +
                              std::to_string(kBaseHostHeadroomMiB) + " -> " + std::to_string(target_mib) +
                              " MiB, floor " + std::to_string(kHostHeadroomFloorMiB) +
                              " MiB) so pinned embeddings are not starved";
        e.changed_from_base = true;
    } else if (eligible && master_disabled && !mode_blocks) {
        if (was_omni_auto) {
            const int64_t old_mib = cfg->host_headroom_mib;
            cfg->host_headroom_mib = kBaseHostHeadroomMiB;
            cfg->given.erase("--host-headroom-mib");
            if (ctx->host_mem_usable_bytes >= 0 && old_mib < kBaseHostHeadroomMiB) {
                const int64_t delta = (kBaseHostHeadroomMiB - old_mib) * kMiB;
                ctx->host_mem_usable_bytes = std::max<int64_t>(0, ctx->host_mem_usable_bytes - delta);
            }
        }
        e.value             = std::to_string(cfg->host_headroom_mib);
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to stock " + std::to_string(kBaseHostHeadroomMiB) +
                              " MiB via --no-omni-defaults";
        e.changed_from_base = (cfg->host_headroom_mib != kBaseHostHeadroomMiB);
    } else {
        if (was_omni_auto) {
            const int64_t old_mib = cfg->host_headroom_mib;
            cfg->host_headroom_mib = kBaseHostHeadroomMiB;
            cfg->given.erase("--host-headroom-mib");
            if (ctx->host_mem_usable_bytes >= 0 && old_mib < kBaseHostHeadroomMiB) {
                const int64_t delta = (kBaseHostHeadroomMiB - old_mib) * kMiB;
                ctx->host_mem_usable_bytes = std::max<int64_t>(0, ctx->host_mem_usable_bytes - delta);
            }
        }
        e.value             = std::to_string(cfg->host_headroom_mib);
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "kept stock " + std::to_string(kBaseHostHeadroomMiB) +
                              " MiB for deterministic/KLD/calib/capture mode";
        e.changed_from_base = (cfg->host_headroom_mib != kBaseHostHeadroomMiB);
    }
    out->entries.push_back(std::move(e));
}

/* ---- v3.1.0 / v3.3.0 / v3.4.0 Rule: Vision Tower Hardware Policy & Headroom-Gated Placement (OMNI-ONLY — DO NOT UPSTREAM) ----
 * Hardware policy for multimodal .omni models:
 *   1. <= 18 GiB VRAM & < 56 GiB total system RAM (16 GB VRAM + 32 GB RAM desktop PCs):
 *      Auto-disables vision tower (mm-max-patches = 0) and suppresses any implicit RAM placement
 *      unless the user explicitly passed --mm-max-patches > 0 or --vision-tower-placement.
 *   2. <= 18 GiB VRAM & >= 56 GiB total system RAM (16 GB VRAM + 64 GB+ RAM):
 *      Pins vision tower in host RAM (--vision-tower-placement ram) when host RAM can lock it.
 *   3. >= 22 GiB VRAM (24 GB+ GPUs):
 *      Keeps vision tower in VRAM (--vision-tower-placement vram), offloading to RAM only when
 *      headroom pressure requires it and host RAM >= 56 GiB (or unprobed) can lock it.
 *   4. Zero-OOM Fit Ladder Step 1: When host RAM is too tight to pin emb + vision AND VRAM
 *      cannot hold static + vision + min KV, auto-disables vision (mm-max-patches = 0) unless
 *      user locked --mm-max-patches > 0 or --vision-tower-placement.
 * Strictly respects explicit --mm-max-patches / --vision-tower-placement overrides,
 * --no-omni-defaults, deterministic / KLD / calib / capture modes, and text-only models. */
void resolve_vision_tower_placement(const AutoPolicyContext& ctx,
                                    bool master_disabled,
                                    bool cvec_capture,
                                    Config* cfg,
                                    ResolvedDefaults* out,
                                    int64_t* vision_static_delta_out) {
    if (vision_static_delta_out) *vision_static_delta_out = 0;
    const int64_t eff_vram   = effective_card_vram_bytes(ctx);
    const int64_t total_ram  = ctx.host_mem_total_bytes;
    const int64_t usable_ram = effective_host_ram_bytes(ctx);
    const bool is_16g_tier   = (eff_vram > 0 && eff_vram <= kVram16GbTierBytes);
    const bool is_24g_plus   = (eff_vram >= kVisionVramDirectMinBytes);
    const auto git           = cfg->given.find("--vision-tower-placement");
    const bool was_omni_auto = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
    const bool was_user_auto = (git != cfg->given.end() && git->second.rfind("omni-auto-user", 0) == 0);
    const bool user_auto     = (has_user_flag(*cfg, "--vision-tower-placement") &&
                                cfg->tower_placement == TablePlacement::Auto) ||
                               was_user_auto;
    const bool user_set      = has_user_flag(*cfg, "--vision-tower-placement") &&
                               cfg->tower_placement != TablePlacement::Auto;
    const auto mm_git        = cfg->given.find("--mm-max-patches");
    const bool mm_was_omni_auto =
        (mm_git != cfg->given.end() && mm_git->second.rfind("omni-auto", 0) == 0);
    const bool mm_was_policy_off =
        mm_was_omni_auto && (mm_git->second == "omni-auto (hw-vision-policy)") &&
        (cfg->mm_max_patches == 0);
    const bool mm_user_set   = has_user_flag(*cfg, "--mm-max-patches") && cfg->mm_max_patches >= 0;
    const bool mm_user_pos   = mm_user_set && cfg->mm_max_patches > 0;
    const bool mm_caller_preset = (!mm_user_set && !mm_was_omni_auto && cfg->mm_max_patches >= 0);
    const bool user_locked_vision = mm_user_pos || user_set;
    const bool mode_blocks   = cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;

    /* Explicit bit from AutoPolicyContext tells us unambiguously whether static_weight_bytes_per_card
     * already excluded vision_tower_bytes_per_card (works identically for both same-ctx double-resolve
     * and fresh Engine::declare() rebuilds). */
    const bool tower_excluded_in_ctx = !ctx.static_weights_include_vision;
    auto emit_delta = [&]() {
        if (!vision_static_delta_out || ctx.vision_tower_bytes_per_card <= 0) return;
        const bool final_off_card =
            (cfg->tower_placement == TablePlacement::Ram) || (cfg->mm_max_patches == 0);
        if (!tower_excluded_in_ctx && final_off_card)
            *vision_static_delta_out = -ctx.vision_tower_bytes_per_card;
        else if (tower_excluded_in_ctx && !final_off_card)
            *vision_static_delta_out = ctx.vision_tower_bytes_per_card;
        else
            *vision_static_delta_out = 0;
    };

    bool under_pressure = false;
    bool tight_static_headroom = false;
    bool kv_or_expert_pressure = false;
    bool vram_cannot_hold_vision_min_kv = false;
    if (ctx.static_weight_bytes_per_card >= 0 && eff_vram > 0) {
        const __int128 vis_b = (__int128)std::max<int64_t>(0, ctx.vision_tower_bytes_per_card);
        const __int128 static_with_vis =
            (__int128)ctx.static_weight_bytes_per_card +
            (tower_excluded_in_ctx ? vis_b : (__int128)0);
        const __int128 exp_w = (__int128)std::max<int64_t>(0, ctx.expert_weight_bytes_per_card);
        const __int128 total_w = static_with_vis + exp_w;
        under_pressure = (total_w > ((__int128)eff_vram - (__int128)kTightKvHeadroomBytes));
        tight_static_headroom =
            (((__int128)eff_vram - static_with_vis) < (__int128)kLiveTightHeadroomBytes);

        /* Safe KV floor + >= 1.5 GiB safety margin + zero expert eviction check. */
        const int64_t eff_seqs = effective_policy_max_seqs(ctx, *cfg);
        const __int128 per_seq_floor =
            (__int128)eff_seqs * (__int128)kVisionKvFloorPerSeqTokens;
        __int128 kv_floor_tok =
            per_seq_floor > (__int128)kVisionKvFloorMinTokens
                ? per_seq_floor
                : (__int128)kVisionKvFloorMinTokens;
        if (ctx.model_n_ctx_train > 0) {
            const __int128 max_train_tok =
                (__int128)eff_seqs * (__int128)ctx.model_n_ctx_train;
            if (kv_floor_tok > max_train_tok) kv_floor_tok = max_train_tok;
        }
        const std::string eff_kv_dt = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
        const int64_t kv_bpt        = scaled_kv_bytes_per_tok(ctx.kv_bytes_per_tok_bf16, eff_kv_dt);
#ifdef RAD_OMNI_ONLY
        const bool swa_bf16         = cfg->kv_sliding_bf16 && ctx.model_arch == "gemma4";
        const int64_t kv_win_seq    = swa_bf16
                                          ? ctx.kv_window_bytes_per_seq_bf16
                                          : scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#else
        const int64_t kv_win_seq    = scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#endif
        int64_t vis_tier_cap = kMaxCtx32GbCap;
        if      (eff_vram <= kVram16GbTierBytes)    vis_tier_cap = kMaxCtx16GbCap;
        else if (eff_vram <  kVram32GbTierMinBytes) vis_tier_cap = kMaxCtx24GbCap;
        else if (eff_vram >= kVram80GbTierMinBytes) vis_tier_cap = kMaxCtx80GbCap;
        const int64_t vis_ctx_ref =
            (cfg->max_ctx > 0)
                ? cfg->max_ctx
                : (ctx.model_n_ctx_train > 0 ? std::min(ctx.model_n_ctx_train, vis_tier_cap)
                                             : vis_tier_cap);
        const __int128 kv_win_bytes = effective_window_kv_bytes(
            kv_bpt, kv_win_seq, ctx.kv_window_tokens, eff_seqs, vis_ctx_ref, kv_floor_tok,
            cfg->max_tok > 0 ? cfg->max_tok : 2048);
        const __int128 kv_floor_bytes =
            (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) * (__int128)eff_seqs +
            kv_win_bytes +
            kv_floor_tok * (__int128)kv_bpt;
        const __int128 runtime_overhead =
            ctx.est_overhead_bytes_per_card > 0
                ? (__int128)ctx.est_overhead_bytes_per_card
                : (__int128)(is_16g_tier ? (1280ll << 20) : (1792ll << 20));
        const __int128 total_need_for_vram =
            total_w + kv_floor_bytes + runtime_overhead + (__int128)kVisionVramSafetyMarginBytes;
        kv_or_expert_pressure = (total_need_for_vram > (__int128)eff_vram);

        /* Strict minimum 1-seq VRAM check (used by Zero-OOM Fit Ladder Step 1 & tight 32 GB RAM
         * 24 GB+ GPU guard): true only when keeping vision in VRAM would OOM even at 1-seq min KV. */
        const int64_t min_ctx = (ctx.model_n_ctx_train > 0)
                                    ? std::min<int64_t>(ctx.model_n_ctx_train, kMaxCtxStepFloor)
                                    : kMaxCtxStepFloor;
        const __int128 min_kv_1seq_raw =
            (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) +
            (__int128)kv_win_seq +
            (__int128)min_ctx * ((__int128)kv_bpt + (__int128)std::max<int64_t>(0, ctx.kv_draft_bytes_per_tok));
        const __int128 min_kv_1seq =
            (min_kv_1seq_raw > (__int128)(256ll << 20)) ? min_kv_1seq_raw : (__int128)(256ll << 20);
        const __int128 min_overhead =
            ctx.est_overhead_bytes_per_card > 0
                ? (__int128)ctx.est_overhead_bytes_per_card
                : (__int128)(is_16g_tier ? (768ll << 20) : (1280ll << 20));
        vram_cannot_hold_vision_min_kv =
            (static_with_vis + min_overhead + min_kv_1seq > (__int128)eff_vram);
    }
    const int64_t tp_eff = std::max<int64_t>(1, ctx.tp);
    const __int128 emb_pin_total =
        (cfg->embedding_placement == TablePlacement::Ram && ctx.embed_bytes_per_card > 0)
            ? (__int128)ctx.embed_bytes_per_card * (__int128)tp_eff
            : (__int128)0;
    /* Replicated encoder towers share one pinned copy from rank 0 on TP > 1 (Planner::pin_towers);
     * any sharded subset pins one shard per rank (vision_tower_host_pin_bytes). */
    const __int128 tower_pin_total = vision_tower_host_pin_bytes(ctx);
    /* Reserve 4 GiB above embedding + vision tower pins for host arenas, checkpoints, and prefix
     * cache so lockable_room() in resolve_table_placement() succeeds without fallback. */
    const bool host_can_pin =
        usable_ram > 0 &&
        (__int128)usable_ram >= emb_pin_total + tower_pin_total + (__int128)(4ll << 30);
    const bool host_can_pin_tight =
        usable_ram > 0 &&
        (__int128)usable_ram >= emb_pin_total + tower_pin_total + (__int128)(1ll << 30);

    const bool has_vision_model =
        (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model &&
        ((ctx.vision_tower_present >= 0)
             ? (ctx.vision_tower_present > 0)
             : (ctx.vision_tower_bytes_per_card > 0));

    /* Hardware Policy + Zero-OOM Fit Ladder Step 1:
     * Auto-disable vision tower (mm-max-patches = 0) when:
     *   (a) <= 18 GiB VRAM & < 56 GiB total system RAM (16 GB VRAM + 32 GB RAM desktop PCs), OR
     *   (b) host RAM is too tight to pin emb + vision AND VRAM cannot hold static + vision + min KV.
     * Strictly skipped if user explicitly passed --mm-max-patches > 0 or --vision-tower-placement,
     * or already passed --mm-max-patches 0. */
    const bool policy_disable_16g_low_ram =
        is_16g_tier && (total_ram > 0) && (total_ram < kVisionRamPolicyMinTotalBytes);
    const bool oom_disable_tight_ram_vram =
        (ctx.vision_tower_bytes_per_card > 0) && (usable_ram > 0) &&
        !host_can_pin_tight && vram_cannot_hold_vision_min_kv;
    const bool want_disable_vision =
        has_vision_model && !user_locked_vision && !(mm_user_set && cfg->mm_max_patches == 0) &&
        !mm_caller_preset && (policy_disable_16g_low_ram || oom_disable_tight_ram_vram);

    if (want_disable_vision) {
        if (!master_disabled && !mode_blocks) {
            cfg->mm_max_patches = 0;
            cfg->given["--mm-max-patches"] = "omni-auto (hw-vision-policy)";
            /* Suppress any implicit/auto RAM vision placement so engine_bringup never hits
             * RAD_E_INVAL (--vision-tower-placement ram with --mm-max-patches 0). */
            if (user_auto) {
                cfg->tower_placement = TablePlacement::Auto;
            } else {
                cfg->tower_placement = TablePlacement::Vram;
                if (was_omni_auto) cfg->given.erase("--vision-tower-placement");
            }
            ResolvedDefault e;
            e.key               = "mm-max-patches";
            e.base_value        = std::to_string(kBaseMmMaxPatches);
            e.value             = "0";
            e.source            = DefaultSource::AutoHw;
            e.opt_out_hint      = "--mm-max-patches 2048";
            e.changed_from_base = true;
            e.reason            = policy_disable_16g_low_ram
                ? "16 GB VRAM tier (<= 18 GiB) with < 56 GiB total system RAM: auto-disables vision tower (mm-max-patches=0) to prevent desktop OOM (pass --mm-max-patches 2048 to opt in; auto-places tower in RAM)"
                : "host RAM too tight for embeddings + vision tower and VRAM cannot hold tower + min KV: auto-disables vision tower (mm-max-patches=0) to prevent OOM";
            out->entries.push_back(std::move(e));
            emit_delta();
            return;
        } else if (mm_was_policy_off) {
            cfg->mm_max_patches = -1;
            cfg->given.erase("--mm-max-patches");
        }
    } else if (mm_was_policy_off) {
        /* Clean rollback when re-resolving on roomier hardware or after user override. */
        cfg->mm_max_patches = -1;
        cfg->given.erase("--mm-max-patches");
    }

    const bool has_vision =
        (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model &&
        (ctx.vision_tower_bytes_per_card > 0) && (cfg->mm_max_patches != 0);
    /* Hardware vision placement policy:
     *   - <= 18 GiB VRAM & >= 56 GiB total system RAM: place vision tower in RAM (when host can pin).
     *   - <= 18 GiB VRAM & explicit user --mm-max-patches > 0 (e.g. 16 GB VRAM + 32 GB RAM opt-in):
     *     always auto-place vision tower in RAM (when host RAM can pin it, using tight 1 GiB margin)
     *     so explicit opt-in never OOMs a 16 GB card by defaulting to VRAM.
     *   - >= 22 GiB VRAM & < 56 GiB total system RAM (e.g. 24 GB GPU + 32 GB RAM): keep in VRAM
     *     unless VRAM cannot fit static + vision + min KV.
     *   - Legacy unprobed total_ram == 0 or >= 56 GiB RAM on 24/32 GB: preserve headroom-gated
     *     RAM offload when tight_static_headroom or kv_or_expert_pressure triggers. */
    const bool policy_16g_64g_ram =
        is_16g_tier && (total_ram >= kVisionRamPolicyMinTotalBytes);
    const bool explicit_16g_optin = is_16g_tier && mm_user_pos;
    const bool desktop_24g_low_ram =
        is_24g_plus && (total_ram > 0) && (total_ram < kVisionRamPolicyMinTotalBytes);
    const bool can_pin_for_policy =
        host_can_pin || (explicit_16g_optin && host_can_pin_tight);
    const bool want_ram =
        has_vision && can_pin_for_policy &&
        (policy_16g_64g_ram || explicit_16g_optin ||
         (desktop_24g_low_ram
              ? vram_cannot_hold_vision_min_kv
              : ((is_16g_tier && under_pressure) || tight_static_headroom || kv_or_expert_pressure)));
    const bool eligible = want_ram;

    if (!eligible && !user_set && !user_auto) {
        if (was_omni_auto || cfg->tower_placement == TablePlacement::Auto) {
            cfg->tower_placement = TablePlacement::Vram;
            if (was_omni_auto) cfg->given.erase("--vision-tower-placement");
        }
        emit_delta();
        return;
    }

    const bool policy_active = eligible && !master_disabled && !mode_blocks;

    auto name_of = [](TablePlacement p) -> std::string {
        if (p == TablePlacement::Ram)  return "ram";
        if (p == TablePlacement::Auto) return "auto";
        return "vram";
    };

    ResolvedDefault e;
    e.key          = "vision-tower-placement";
    e.base_value   = "vram";
    e.opt_out_hint = "--vision-tower-placement vram";

    if (user_set) {
        e.value = name_of(cfg->tower_placement);
        if (policy_active && cfg->tower_placement == TablePlacement::Ram) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = is_16g_tier
                ? "matches 16 GB VRAM-tier vision-tower RAM offload default"
                : (tight_static_headroom
                       ? "matches tight live-headroom (< 4.5 GiB free - static) vision-tower RAM offload default"
                       : "matches headroom-gated vision-tower RAM offload default (preserves KV floor + >= 1.5 GiB margin & zero expert eviction)");
        } else if (policy_active && cfg->tower_placement == TablePlacement::Vram) {
            e.source = DefaultSource::OptOut;
            e.reason = is_16g_tier
                ? "explicitly kept encoder tower in VRAM on 16 GB tier (--vision-tower-placement vram)"
                : "explicitly kept encoder tower in VRAM under headroom-gated guard (--vision-tower-placement vram)";
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --vision-tower-placement";
        }
        e.changed_from_base = (cfg->tower_placement != TablePlacement::Vram);
    } else if (policy_active) {
        cfg->tower_placement = TablePlacement::Ram;
        cfg->given["--vision-tower-placement"] = user_auto
            ? (is_16g_tier ? "omni-auto-user (hw-16gb-vision)"
                           : "omni-auto-user (hw-live-headroom-vision)")
            : (is_16g_tier ? "omni-auto (hw-16gb-vision)"
                           : "omni-auto (hw-live-headroom-vision)");
        e.value             = "ram";
        e.source            = DefaultSource::AutoHw;
        e.reason            = explicit_16g_optin
            ? "16 GB VRAM tier (<= 18 GiB/card) with explicit --mm-max-patches: auto-places encoder tower in host RAM to avoid 16 GB VRAM OOM"
            : (is_16g_tier
                   ? "16 GB VRAM tier (<= 18 GiB/card): pins encoder tower in host RAM to preserve KV & expert VRAM headroom"
                   : (tight_static_headroom
                          ? "tight live VRAM headroom (free - static < 4.5 GiB): pins encoder tower in host RAM to preserve KV & activation VRAM headroom"
                          : "headroom-gated auto placement: pins encoder tower in host RAM to preserve safe KV floor (>= 1.5 GiB margin) and zero expert eviction"));
        e.changed_from_base = true;
    } else if (user_auto && !master_disabled && !mode_blocks) {
        /* Explicit --vision-tower-placement auto resolved cleanly to VRAM (ample headroom or
         * no vision tower / insufficient host RAM). Keep TablePlacement::Auto (Engine resolves
         * Auto -> Vram cleanly) so double-resolve stays 100% idempotent and /server_info
         * accurately records asked: "auto", resolved: "vram". */
        cfg->tower_placement = TablePlacement::Auto;
        e.value             = "vram";
        e.opt_out_hint      = "--vision-tower-placement ram";
        e.source            = has_vision ? DefaultSource::AutoHw : DefaultSource::BaseDefault;
        e.reason            = has_vision
            ? (host_can_pin
                   ? "headroom-gated auto placement: ample VRAM above safe KV floor + 1.5 GiB margin (zero expert eviction) -> keeps encoder tower in VRAM"
                   : "headroom-gated auto placement: insufficient usable host RAM to pin tower -> keeps encoder tower in VRAM")
            : "no active vision tower -> vram";
        e.changed_from_base = false;
    } else if ((eligible || user_auto) && master_disabled && !mode_blocks) {
        if (user_auto) {
            cfg->tower_placement = TablePlacement::Auto;
        } else {
            cfg->tower_placement = TablePlacement::Vram;
            if (was_omni_auto) cfg->given.erase("--vision-tower-placement");
        }
        e.value             = "vram";
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to stock vram via --no-omni-defaults";
        e.changed_from_base = false;
    } else {
        if (user_auto) {
            cfg->tower_placement = TablePlacement::Auto;
        } else {
            cfg->tower_placement = TablePlacement::Vram;
            if (was_omni_auto) cfg->given.erase("--vision-tower-placement");
        }
        e.value             = "vram";
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "kept stock vram for deterministic/KLD/calib/capture mode";
        e.changed_from_base = false;
    }
    emit_delta();
    out->entries.push_back(std::move(e));
}

/* ---- v3.1.0 Rule: VRAM-Aware Unset max-num-seqs Guard (OMNI-ONLY — DO NOT UPSTREAM) ----
 * Stock max_num_seqs = 256 allocates multi-GiB step-staging tables (~1.58 GiB) and up to
 * 30+ GiB of fixed linear/GDN recurrent state slots on hybrid models, OOMing Zero-YAML .omni
 * launches and minimal YAMLs on 16-32 GB cards. Auto-caps unset max-num-seqs by effective
 * per-card VRAM: <= 18 GiB -> 2, (18, 28) GiB -> 4, >= 28 GiB -> 8. */
void resolve_max_num_seqs(const AutoPolicyContext& ctx,
                          bool master_disabled,
                          bool cvec_capture,
                          int64_t vision_static_delta,
                          Config* cfg,
                          ResolvedDefaults* out) {
    const int64_t eff_vram   = effective_card_vram_bytes(ctx);
    const int64_t total_ram  = ctx.host_mem_total_bytes;
    const int64_t usable_ram = effective_host_ram_bytes(ctx);
    const bool eligible      = (eff_vram > 0) && (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model;
    const bool user_set      = has_user_flag(*cfg, "--max-num-seqs");
    const auto git           = cfg->given.find("--max-num-seqs");
    const bool was_omni_auto = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
    if (!eligible && !user_set) {
        if (was_omni_auto) {
            cfg->max_seqs = kBaseMaxNumSeqs;
            cfg->given.erase("--max-num-seqs");
        }
        return;
    }

    int64_t target_seqs = kMaxSeqs32Gb;
    const char* tier_label = "32 GB+ VRAM tier (>= 28 GiB/card)";
    if (eff_vram <= kVram16GbTierBytes) {
        target_seqs = kMaxSeqs16Gb;
        tier_label  = "16 GB VRAM tier (<= 18 GiB/card)";
    } else if (eff_vram < kVram32GbTierMinBytes) {
        target_seqs = kMaxSeqs24Gb;
        tier_label  = "24 GB VRAM tier (19-27 GiB/card)";
    }

    /* OMNI-ONLY v3.4.0: Hybrid SWA+Global KV-sliding headroom guard & Zero-OOM 2 -> 1 step-down.
     * On dense hybrid SWA+Global models with large BF16 sliding pools (e.g. Gemma-4-31B-it on
     * 1x 32 GB where 50 sliding layers in BF16 cost ~0.80 GiB/seq + ~1.56 GiB step slack),
     * blind max-num-seqs=8 reserves ~7.70 GiB for sliding windows and starves kv_global down
     * to ~8K tokens! Step unset max-num-seqs down across { 8, 4, 2 } when needed so kv_global
     * comfortably fits the tier context (e.g. 131072 on 1x 32 GB) while roomy deployments
     * (TP=2, 96 GB, or small quantized sliding pools) stay untouched at 8.
     * Additionally, on tight desktop VRAM or tight pinned checkpoint RAM, step 2 -> 1 cleanly
     * before OOM. */
    bool stepped_for_swa = false;
    bool stepped_for_tight_fit = false;
    const int64_t pre_swa_target = target_seqs;
    if (eligible && target_seqs > 2 &&
        ctx.kv_bytes_per_tok_bf16 > 0 && ctx.kv_window_bytes_per_seq_bf16 > 0 &&
        ctx.static_weight_bytes_per_card >= 0) {
        const std::string eff_kv_dt = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
        const int64_t kv_bpt        = scaled_kv_bytes_per_tok(ctx.kv_bytes_per_tok_bf16, eff_kv_dt);
        const bool swa_bf16         = cfg->kv_sliding_bf16 && ctx.model_arch == "gemma4";
        const int64_t kv_win_seq    = swa_bf16
                                          ? ctx.kv_window_bytes_per_seq_bf16
                                          : scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
        if (kv_bpt > 0 && kv_win_seq > 0) {
            /* Use explicit user max_tok (else stock 2048) so double-resolve stays 100%
             * idempotent even if resolve_max_num_batched_tokens_guard() later lowers max_tok. */
            const int64_t eff_max_tok =
                (has_user_flag(*cfg, "--max-num-batched-tokens") && cfg->max_tok > 0)
                    ? cfg->max_tok : 2048;
            const __int128 kv_win_step =
                (ctx.kv_window_tokens > 0)
                    ? (((__int128)kv_win_seq * (__int128)eff_max_tok) /
                       ((__int128)ctx.kv_window_tokens + 32))
                    : (__int128)0;
            const int64_t overhead =
                ctx.est_overhead_bytes_per_card > 0
                    ? ctx.est_overhead_bytes_per_card
                    : (eff_vram <= kVram16GbTierBytes ? (1280ll << 20) : (2560ll << 20));
            const __int128 static_w =
                std::max<__int128>(0, (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta);
            const __int128 expert_w = (__int128)std::max<int64_t>(0, ctx.expert_weight_bytes_per_card);
            /* When unbounded kv_draft_bytes_per_tok is known, charge it exactly per token below
             * rather than adding a redundant 384 MiB flat cushion. */
            const __int128 draft_kv_est =
                (ctx.has_dflash2 && ctx.kv_draft_bytes_per_tok <= 0)
                    ? (__int128)(384ll << 20) : (__int128)(64ll << 20);
            const __int128 elastic_est =
                ((__int128)eff_vram > static_w + (__int128)overhead + draft_kv_est)
                    ? ((__int128)eff_vram - static_w - (__int128)overhead - draft_kv_est)
                    : (__int128)0;
            /* Mirror resolve_max_model_len(): on tiered MoE where experts exceed elastic VRAM
             * (or --placement expert_tiered), experts spill to host RAM rather than driving
             * avail_kv to 0; keep 25% of elastic VRAM as KV headroom. */
            __int128 avail_kv = elastic_est;
            if (expert_w > 0) {
                const bool tiered = (cfg->placement == "expert_tiered") || (expert_w >= elastic_est);
                avail_kv = tiered ? (elastic_est / 4) : (elastic_est - expert_w);
            }

            int64_t tier_ctx = kMaxCtx32GbCap;
            if      (eff_vram <= kVram16GbTierBytes)    tier_ctx = kMaxCtx16GbCap;
            else if (eff_vram <  kVram32GbTierMinBytes) tier_ctx = kMaxCtx24GbCap;
            else if (eff_vram >= kVram80GbTierMinBytes) tier_ctx = kMaxCtx80GbCap;
            int64_t ctx_goal = (ctx.model_n_ctx_train > 0)
                                   ? std::min<int64_t>(ctx.model_n_ctx_train, tier_ctx)
                                   : tier_ctx;
            if (has_user_flag(*cfg, "--max-model-len") && cfg->max_ctx > 0) {
                ctx_goal = cfg->max_ctx;
            }
            const __int128 total_bpt =
                (__int128)kv_bpt + (__int128)std::max<int64_t>(0, ctx.kv_draft_bytes_per_tok);
            const __int128 global_need = (__int128)ctx_goal * total_bpt;
            auto fits_seqs = [&](int64_t s) -> bool {
                const __int128 fixed_b =
                    (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) * (__int128)s;
                const __int128 win_b = (__int128)kv_win_seq * (__int128)s + kv_win_step;
                return fixed_b + win_b + global_need <= avail_kv;
            };
            if (!fits_seqs(target_seqs)) {
                int64_t chosen = 2;
                for (int64_t cand : { (int64_t)8, (int64_t)4, (int64_t)2 }) {
                    if (cand >= target_seqs) continue;
                    if (fits_seqs(cand)) { chosen = cand; break; }
                }
                if (chosen < target_seqs) {
                    target_seqs     = chosen;
                    stepped_for_swa = true;
                }
            }
        }
    }

    /* Zero-OOM Fit Ladder Step 3: step auto max-num-seqs 2 -> 1 when VRAM cannot fit 2 sequences
     * at the minimum context floor (8K) OR when pinned checkpoint RAM is tight on <= 36 GiB desktop hosts. */
    if (eligible && target_seqs == 2) {
        const bool has_per_seq_state =
            (ctx.kv_fixed_bytes_per_seq > 0) || (ctx.kv_window_bytes_per_seq_bf16 > 0);
        if (has_per_seq_state && ctx.static_weight_bytes_per_card >= 0) {
            const std::string eff_kv_dt = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
            const int64_t kv_bpt        = scaled_kv_bytes_per_tok(ctx.kv_bytes_per_tok_bf16, eff_kv_dt);
#ifdef RAD_OMNI_ONLY
            const bool swa_bf16         = cfg->kv_sliding_bf16 && ctx.model_arch == "gemma4";
            const int64_t kv_win_seq    = swa_bf16
                                              ? ctx.kv_window_bytes_per_seq_bf16
                                              : scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#else
            const int64_t kv_win_seq    = scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#endif
            const int64_t overhead =
                ctx.est_overhead_bytes_per_card > 0
                    ? ctx.est_overhead_bytes_per_card
                    : (eff_vram <= kVram16GbTierBytes ? (1280ll << 20) : (1792ll << 20));
            const __int128 static_w =
                std::max<__int128>(0, (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta);
            const __int128 expert_w = (__int128)std::max<int64_t>(0, ctx.expert_weight_bytes_per_card);
            const __int128 elastic_est =
                ((__int128)eff_vram > static_w + (__int128)overhead)
                    ? ((__int128)eff_vram - static_w - (__int128)overhead)
                    : (__int128)0;
            __int128 avail_kv = elastic_est;
            if (expert_w > 0) {
                const bool tiered = (cfg->placement == "expert_tiered") || (expert_w >= elastic_est);
                avail_kv = tiered ? (elastic_est / 4) : (elastic_est - expert_w);
            } else {
                avail_kv = (avail_kv > (__int128)(64ll << 20)) ? (avail_kv - (__int128)(64ll << 20)) : (__int128)0;
            }
            const int64_t min_ctx = (ctx.model_n_ctx_train > 0)
                                        ? std::min<int64_t>(ctx.model_n_ctx_train, kMaxCtxStepFloor)
                                        : kMaxCtxStepFloor;
            const __int128 total_bpt =
                (__int128)kv_bpt + (__int128)std::max<int64_t>(0, ctx.kv_draft_bytes_per_tok);
            const __int128 need_2 =
                (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) * 2 +
                (__int128)kv_win_seq * 2 +
                (__int128)min_ctx * total_bpt;
            if (need_2 > avail_kv) {
                target_seqs = 1;
                stepped_for_tight_fit = true;
            }
        }
        if (target_seqs == 2 && ctx.kv_fixed_bytes_per_seq > 0 && usable_ram > 0 &&
            total_ram > 0 && total_ram <= kDesktopTightRamMaxBytes) {
            const int64_t tp_eff = std::max<int64_t>(1, ctx.tp);
            const __int128 pinned_tables =
                ((cfg->embedding_placement == TablePlacement::Ram && ctx.embed_bytes_per_card > 0)
                     ? (__int128)ctx.embed_bytes_per_card * (__int128)tp_eff : (__int128)0) +
                ((cfg->tower_placement == TablePlacement::Ram && ctx.vision_tower_bytes_per_card > 0)
                     ? vision_tower_host_pin_bytes(ctx) : (__int128)0);
            const __int128 ram_after_pins =
                ((__int128)usable_ram > pinned_tables) ? ((__int128)usable_ram - pinned_tables) : (__int128)0;
            /* Tight desktop RAM (< 4 GiB remaining after pinned tables): halve recurrent/checkpoint
             * state slots by stepping max-num-seqs 2 -> 1. */
            if (ram_after_pins < (__int128)(4ll << 30)) {
                target_seqs = 1;
                stepped_for_tight_fit = true;
            }
        }
    }

    const bool mode_blocks   = cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const bool policy_active = eligible && !master_disabled && !mode_blocks;

    ResolvedDefault e;
    e.key          = "max-num-seqs";
    e.base_value   = std::to_string(kBaseMaxNumSeqs);
    e.opt_out_hint = "--max-num-seqs 256";

    if (user_set) {
        e.value = std::to_string(cfg->max_seqs);
        if (policy_active && cfg->max_seqs == target_seqs) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = std::string("matches ") + tier_label +
                       (stepped_for_swa ? " + hybrid SWA+Global KV headroom cap (" : " concurrency cap (") +
                       std::to_string(target_seqs) + ")";
        } else if (policy_active && cfg->max_seqs == kBaseMaxNumSeqs) {
            e.source = DefaultSource::OptOut;
            e.reason = "explicitly kept stock --max-num-seqs 256";
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --max-num-seqs";
        }
        e.changed_from_base = (cfg->max_seqs != kBaseMaxNumSeqs);
    } else if (policy_active && (cfg->max_seqs > target_seqs || was_omni_auto)) {
        cfg->max_seqs = target_seqs;
        cfg->given["--max-num-seqs"] = stepped_for_tight_fit
            ? "omni-auto (hw-tight-fit)"
            : (stepped_for_swa ? "omni-auto (hw-vram-swa)" : "omni-auto (hw-vram)");
        e.value             = std::to_string(target_seqs);
        e.source            = DefaultSource::AutoHw;
        e.reason            = stepped_for_tight_fit
            ? (std::string(tier_label) +
               ": steps unset max-num-seqs (256 -> " + std::to_string(target_seqs) +
               ") under tight VRAM/checkpoint RAM headroom to prevent OOM (pass --max-num-seqs " +
               std::to_string(pre_swa_target) + " to override)")
            : (stepped_for_swa
                   ? (std::string(tier_label) +
                      ": steps unset max-num-seqs (256 -> " + std::to_string(target_seqs) +
                      ") so sliding-window KV pool does not starve global context (pass --max-num-seqs " +
                      std::to_string(pre_swa_target) + " to override)")
                   : (std::string(tier_label) + ": caps unset max-num-seqs (256 -> " +
                      std::to_string(target_seqs) +
                      ") to avoid multi-GiB staging & recurrent-state bloat"));
        e.changed_from_base = (target_seqs != kBaseMaxNumSeqs);
    } else if (policy_active) {
        /* Already <= target_seqs without omni-auto tag (e.g. caller pre-lowered max_seqs). */
        e.value             = std::to_string(cfg->max_seqs);
        e.source            = DefaultSource::BaseDefault;
        e.reason            = std::string(tier_label) + ": already at or below concurrency cap";
        e.changed_from_base = (cfg->max_seqs != kBaseMaxNumSeqs);
    } else if (eligible && master_disabled && !mode_blocks) {
        if (was_omni_auto) {
            cfg->max_seqs = kBaseMaxNumSeqs;
            cfg->given.erase("--max-num-seqs");
        }
        e.value             = std::to_string(cfg->max_seqs);
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to stock 256 via --no-omni-defaults";
        e.changed_from_base = (cfg->max_seqs != kBaseMaxNumSeqs);
    } else {
        if (was_omni_auto) {
            cfg->max_seqs = kBaseMaxNumSeqs;
            cfg->given.erase("--max-num-seqs");
        }
        e.value             = std::to_string(cfg->max_seqs);
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "kept stock 256 for deterministic/KLD/calib/capture mode";
        e.changed_from_base = (cfg->max_seqs != kBaseMaxNumSeqs);
    }
    out->entries.push_back(std::move(e));
}

int64_t scaled_kv_bytes_per_tok(int64_t bf16_bpt, const std::string& kv_dtype) {
    if (bf16_bpt <= 0) return 0;
    /* Conservative scale factors matching real-silicon KVManager::plan_groups() bytes/tok:
     *   bf16: 1.00x, i8/fp8: ~0.53x (incl. per-token scales), i6r: ~0.39x, i6-4r: ~0.33x, i4r: ~0.27x. */
    int64_t num = 100;
    if      (kv_dtype == "i4r")                      num = 27;
    else if (kv_dtype == "i6-4r" || kv_dtype == "i64r") num = 33;
    else if (kv_dtype == "i6r")                      num = 39;
    else if (kv_dtype == "i8" || kv_dtype == "fp8")  num = 53;
    const __int128 scaled = ((__int128)bf16_bpt * num + 99) / 100;
    return scaled > (__int128)INT64_MAX ? INT64_MAX : (int64_t)scaled;
}

/* Shared conservative estimate of non-headroom dense VRAM overhead (activation arena,
 * staging, hardware queues, and ViT staging when mm_max_patches > 4096). Used by both
 * resolve_live_tiering_guard() and resolve_host_pool_mib() so headroom & host-pool checks
 * agree 1:1 with vram_budget_resolve(). */
int64_t estimate_dense_vram_overhead(const AutoPolicyContext& ctx,
                                     const Config& cfg,
                                     int64_t eff_vram) {
    const bool is_16g_tier = (eff_vram > 0 && eff_vram <= kVram16GbTierBytes);
    int64_t dense_overhead =
        ctx.est_overhead_bytes_per_card > 0
            ? ctx.est_overhead_bytes_per_card
            : (is_16g_tier ? (1280ll << 20) : (1792ll << 20));
    if (ctx.est_overhead_bytes_per_card <= 0) {
        if (cfg.max_tok > 1024)      dense_overhead += (3072ll << 20);
        else if (cfg.max_tok > 512)  dense_overhead += (1536ll << 20);
        const bool has_vis = (ctx.vision_tower_present >= 0)
                                 ? (ctx.vision_tower_present > 0)
                                 : (ctx.vision_tower_bytes_per_card > 0);
        if (has_vis && cfg.mm_max_patches != 0 &&
            (cfg.mm_max_patches < 0 || cfg.mm_max_patches > 4096)) {
            dense_overhead += (1280ll << 20);
        }
    }
    return dense_overhead;
}

/* ---- v3.2.0 Rule: Live Free-VRAM Dense Layer-Offload & Headroom Reserve Guard (OMNI-ONLY — DO NOT UPSTREAM) ----
 * Whenever a dense model's actual on-card static weights exceed (free_vram - 1.5 GiB) — e.g.
 * 8/12 GB RTX 4060/4070 sm_89 cards running 13.37 GiB Qwen3.8-27B, or a desktop 24 GB RTX 4090
 * with display VRAM overhead running 21.9 GiB Gemma-4-31B — automatically engage
 * `--placement layer_offload` and reserve 1.5 GiB of live free VRAM via `--gpu-headroom-mib 1536`
 * (effective budget = floor(free_vram_mib - 1536) inside vram_budget_resolve() with zero
 * already_held double-subtraction!) so excess layers spill cleanly to host RAM instead of OOMing.
 * Strictly gated on:
 *   1. Dense models (`expert_weight_bytes_per_card <= 0`) — MoE keeps static weights resident.
 *   2. A viable spill destination (user `--host-pool-mib > 0`, `--weights-disk-tier`, or usable
 *      host RAM >= 512 MiB above RAM-placed tables + 4 GiB OS cushion) so we never force a spill
 *      with nowhere to land on models that would otherwise fit in VRAM.
 *   3. Sufficient remaining free VRAM above 1536 MiB + arena/staging/queues + minimal KV so
 *      raising `--gpu-headroom-mib 1536` never triggers `RAD_E_NOMEM` in `vram_budget_resolve()`. */
void resolve_live_tiering_guard(const AutoPolicyContext& ctx,
                                bool master_disabled,
                                bool cvec_capture,
                                int64_t vision_static_delta,
                                Config* cfg,
                                ResolvedDefaults* out) {
    constexpr int64_t kMiB = 1ll << 20;
    const int64_t eff_vram   = effective_card_vram_bytes(ctx);
    const int64_t usable_ram = effective_host_ram_bytes(ctx);
    const bool needs_tier    = needs_live_layer_tiering(ctx, eff_vram, vision_static_delta);
    const bool is_dense      = (ctx.expert_weight_bytes_per_card <= 0);
    const bool base_eligible =
        needs_tier && is_dense && !ctx.is_unified_memory && (ctx.device_backend != "host") &&
        (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model;
    const bool mode_blocks   = cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;

    /* Verify a viable spill destination exists before forcing layer_offload / 1536 MiB reserve. */
    const int64_t tp_eff = std::max<int64_t>(1, ctx.tp);
    const __int128 other_pins =
        ((cfg->embedding_placement == TablePlacement::Ram && ctx.embed_bytes_per_card > 0)
             ? (__int128)ctx.embed_bytes_per_card * tp_eff : (__int128)0) +
        ((cfg->tower_placement == TablePlacement::Ram && ctx.vision_tower_bytes_per_card > 0)
             ? vision_tower_host_pin_bytes(ctx) : (__int128)0) +
        (__int128)(4ll << 30);
    const bool ram_can_spill =
        (usable_ram > 0) && ((__int128)usable_ram > other_pins) &&
        (((((__int128)usable_ram - other_pins) / tp_eff) / kMiB) >= 512);
    const bool user_hpool = has_user_flag(*cfg, "--host-pool-mib");
    const auto hpit = cfg->given.find("--host-pool-mib");
    const bool hpool_is_omni_auto =
        (hpit != cfg->given.end() && hpit->second.rfind("omni-auto", 0) == 0);
    const bool has_spill_dest =
        (!hpool_is_omni_auto && cfg->host_pool_mib > 0) ||
        cfg->weights_disk_tier ||
        (!user_hpool && ram_can_spill);

    const bool eligible      = base_eligible && has_spill_dest;
    const bool policy_active = eligible && !master_disabled && !mode_blocks;

    if (base_eligible && !has_spill_dest && !master_disabled && !mode_blocks &&
        cfg->placement != "all_vram") {
        const __int128 on_card_sw =
            (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta;
        if (on_card_sw > (__int128)eff_vram) {
            char msg[320];
            std::snprintf(msg, sizeof msg,
                          "Dense static weights (%.2f GiB) exceed live free VRAM (%.2f GiB) "
                          "and usable host RAM (%.2f GiB) cannot pin a layer_offload spill pool; "
                          "free RAM/VRAM, pass --weights-disk-tier, or use a smaller variant.",
                          (double)on_card_sw / (1024.0 * 1024.0 * 1024.0),
                          (double)eff_vram / (1024.0 * 1024.0 * 1024.0),
                          (double)usable_ram / (1024.0 * 1024.0 * 1024.0));
            out->advisories.push_back(PolicyAdvisory{ "placement", msg });
        }
    }

    const bool user_place = has_user_flag(*cfg, "--placement");

    /* 1. Dense static overflow -> --placement layer_offload */
    {
        const bool place_eligible = eligible;
        const auto git = cfg->given.find("--placement");
        const bool was_omni_auto = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
        const bool caller_preset = (!user_place && !was_omni_auto && cfg->placement != "auto");

        if (!place_eligible && !user_place) {
            if (was_omni_auto) {
                cfg->placement = "auto";
                cfg->given.erase("--placement");
            }
        } else if (!caller_preset) {
            const bool active = place_eligible && policy_active;
            ResolvedDefault e;
            e.key          = "placement";
            e.base_value   = "auto";
            e.opt_out_hint = "--placement all_vram";
            if (user_place) {
                e.value = cfg->placement;
                if (active && cfg->placement == "layer_offload") {
                    e.source = DefaultSource::LegacyOptinIgnored;
                    e.reason = "matches live VRAM headroom (< 1.5 GiB) layer_offload tiering default";
                } else if (active && cfg->placement == "all_vram") {
                    e.source = DefaultSource::OptOut;
                    e.reason = "explicitly opted out of live-headroom layer_offload (--placement all_vram)";
                } else {
                    e.source = DefaultSource::UserOverride;
                    e.reason = "explicit user --placement";
                }
                e.changed_from_base = (cfg->placement != "auto");
            } else if (active) {
                cfg->placement = "layer_offload";
                cfg->given["--placement"] = "omni-auto (hw-live-headroom)";
                e.value             = "layer_offload";
                e.source            = DefaultSource::AutoHw;
                e.reason            = "static weights exceed live free VRAM minus 1.5 GiB: enables layer_offload tiering to prevent OOM";
                e.changed_from_base = true;
            } else if (place_eligible && master_disabled && !mode_blocks) {
                if (was_omni_auto) {
                    cfg->placement = "auto";
                    cfg->given.erase("--placement");
                }
                e.value             = cfg->placement;
                e.source            = DefaultSource::OptOut;
                e.reason            = "reverted to auto via --no-omni-defaults";
                e.changed_from_base = (cfg->placement != "auto");
            } else {
                if (was_omni_auto) {
                    cfg->placement = "auto";
                    cfg->given.erase("--placement");
                }
                e.value             = cfg->placement;
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "kept auto for deterministic/KLD/calib/capture mode";
                e.changed_from_base = (cfg->placement != "auto");
            }
            out->entries.push_back(std::move(e));
        }
    }

    /* 2. Auto --gpu-headroom-mib 1536 (1.5 GiB live free-VRAM reserve) when dense tiering engaged.
     * In core/mem/vram_budget.cpp, b.claimable = free - (drift + headroom + arena + ...), so
     * setting --gpu-headroom-mib 1536 reserves exactly 1.5 GiB below live free VRAM on both
     * headless and desktop cards (zero already_held double-subtraction and zero RAD_E_INVAL!). */
    {
        const bool user_head = has_user_flag(*cfg, "--gpu-headroom-mib");
        const bool user_gmem = has_user_flag(*cfg, "--gpu-memory-mib");
        const auto git = cfg->given.find("--gpu-headroom-mib");
        const bool was_omni_auto = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
        const bool prog_gmem = (!user_gmem && cfg->gpu_memory_mib > 0);
        const bool caller_preset =
            (!user_head && !was_omni_auto && cfg->gpu_headroom_mib != kBaseGpuHeadroomMiB) ||
            prog_gmem;

        /* Account for arena/staging/queues + minimal 1-seq KV before raising headroom to 1536 MiB,
         * so low-free-VRAM cards or user --max-num-batched-tokens 2048 never hit RAD_E_NOMEM! */
        const int64_t dense_overhead = estimate_dense_vram_overhead(ctx, *cfg, eff_vram);
        const std::string eff_kv_dt  = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
        const int64_t kv_bpt         = scaled_kv_bytes_per_tok(ctx.kv_bytes_per_tok_bf16, eff_kv_dt);
#ifdef RAD_OMNI_ONLY
        const bool swa_bf16          = cfg->kv_sliding_bf16 && ctx.model_arch == "gemma4";
        const int64_t kv_win_seq     = swa_bf16
                                           ? ctx.kv_window_bytes_per_seq_bf16
                                           : scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#else
        const int64_t kv_win_seq     = scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#endif
        const int64_t min_ctx        = (ctx.model_n_ctx_train > 0)
                                           ? std::min<int64_t>(ctx.model_n_ctx_train, kMaxCtxStepFloor)
                                           : kMaxCtxStepFloor;
        const bool user_ctx          = has_user_flag(*cfg, "--max-model-len");
        const int64_t eff_ctx_one    = (user_ctx && cfg->max_ctx > 0) ? cfg->max_ctx : min_ctx;
        const __int128 kv_one_raw    =
            (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) +
            (__int128)kv_win_seq + (__int128)eff_ctx_one * (__int128)kv_bpt;
        const __int128 kv_floor_b    =
            (kv_one_raw > (__int128)(256ll << 20)) ? kv_one_raw : (__int128)(256ll << 20);
        const int64_t free_mib       = (eff_vram > 0) ? (eff_vram / kMiB) : 0;
        const int64_t remaining_mib  = free_mib - kLiveLayerOffloadReserveMiB;
        const __int128 post_overhead_mib =
            ((__int128)eff_vram - (__int128)kLiveLayerOffloadReserveMiB * kMiB -
             (__int128)dense_overhead - kv_floor_b) / kMiB;
        const bool placement_allows_headroom =
            (!user_place || cfg->placement == "layer_offload") &&
            (cfg->placement != "all_vram");
        const bool head_eligible =
            eligible && !user_gmem && !ctx.fleet_managed && (cfg->vram_claim <= 0) &&
            placement_allows_headroom && (post_overhead_mib >= (__int128)512);

        if (policy_active && !user_head && !user_gmem && !caller_preset &&
            !ctx.fleet_managed && (cfg->vram_claim <= 0) &&
            placement_allows_headroom && (post_overhead_mib < (__int128)512)) {
            const double sw_gib =
                (double)((__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta) /
                (1024.0 * 1024.0 * 1024.0);
            const double free_gib = (double)eff_vram / (1024.0 * 1024.0 * 1024.0);
            char msg[320];
            std::snprintf(msg, sizeof msg,
                          "Live free VRAM (%.2f GiB) is too tight to reserve 1.5 GiB tiering headroom "
                          "above activation/KV overhead for %.2f GiB static weights; keeping stock headroom.",
                          free_gib, sw_gib);
            out->advisories.push_back(PolicyAdvisory{ "gpu-headroom-mib", msg });
        }

        if ((!head_eligible && !user_head) || (prog_gmem && was_omni_auto)) {
            if (was_omni_auto) {
                cfg->gpu_headroom_mib = kBaseGpuHeadroomMiB;
                cfg->given.erase("--gpu-headroom-mib");
            }
            if (!head_eligible && !user_head) return;
        }
        if (caller_preset) return;

        const bool active = head_eligible && policy_active;
        ResolvedDefault e;
        e.key          = "gpu-headroom-mib";
        e.base_value   = std::to_string(kBaseGpuHeadroomMiB);
        e.opt_out_hint = "--gpu-headroom-mib " + std::to_string(kBaseGpuHeadroomMiB);
        if (user_head) {
            e.value = std::to_string(cfg->gpu_headroom_mib);
            if (active && cfg->gpu_headroom_mib == kLiveLayerOffloadReserveMiB) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches live-headroom tiering reserve (1536 MiB below free VRAM)";
            } else if (active && cfg->gpu_headroom_mib == kBaseGpuHeadroomMiB) {
                e.source = DefaultSource::OptOut;
                e.reason = "explicitly kept stock --gpu-headroom-mib " + std::to_string(kBaseGpuHeadroomMiB);
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user --gpu-headroom-mib";
            }
            e.changed_from_base = (cfg->gpu_headroom_mib != kBaseGpuHeadroomMiB);
        } else if (active) {
            cfg->gpu_headroom_mib = kLiveLayerOffloadReserveMiB;
            cfg->given["--gpu-headroom-mib"] = "omni-auto (hw-live-headroom)";
            e.value             = std::to_string(kLiveLayerOffloadReserveMiB);
            e.source            = DefaultSource::AutoHw;
            e.reason            = "static weights exceed live free VRAM minus 1.5 GiB: reserves 1536 MiB headroom (budgeting floor(free_vram_mib - 1536) = " +
                                  std::to_string(remaining_mib) + " MiB) for clean layer_offload tiering";
            e.changed_from_base = true;
        } else if (head_eligible && master_disabled && !mode_blocks) {
            if (was_omni_auto) {
                cfg->gpu_headroom_mib = kBaseGpuHeadroomMiB;
                cfg->given.erase("--gpu-headroom-mib");
            }
            e.value             = std::to_string(cfg->gpu_headroom_mib);
            e.source            = DefaultSource::OptOut;
            e.reason            = "reverted to " + std::to_string(kBaseGpuHeadroomMiB) + " via --no-omni-defaults";
            e.changed_from_base = (cfg->gpu_headroom_mib != kBaseGpuHeadroomMiB);
        } else {
            if (was_omni_auto) {
                cfg->gpu_headroom_mib = kBaseGpuHeadroomMiB;
                cfg->given.erase("--gpu-headroom-mib");
            }
            e.value             = std::to_string(cfg->gpu_headroom_mib);
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "kept " + std::to_string(kBaseGpuHeadroomMiB) + " for deterministic/KLD/calib/capture mode";
            e.changed_from_base = (cfg->gpu_headroom_mib != kBaseGpuHeadroomMiB);
        }
        out->entries.push_back(std::move(e));
    }
}

/* ---- v3.1.0 / v3.2.0 Rule: Auto Host Pool for Spilling MoE Experts or Dense Layer-Offload (OMNI-ONLY — DO NOT UPSTREAM) ----
 * When a MoE model's routed experts exceed a card's elastic VRAM (e.g. qwen4.omni on 16 GB or
 * NemoChonk 95B-A7B on 1x 32 GB / 1x 16 GB) OR when dense static weights exceed (free_vram - 1.5 GiB)
 * under layer_offload (e.g. 8/12 GB RTX 4060/4070 or desktop RTX 4090), leaving host_pool_mib == 0
 * causes Planner::plan() to abort with RAD_E_NOMEM ("the host pool is full and no
 * --weights-disk-tier was given"). Auto-sizes host_pool_mib from usable host RAM (after
 * subtracting RAM-placed embeddings, vision tower, and a 4 GiB OS/prefix-cache cushion) ONLY when
 * weights actually overflow the card and the operator did not pass --host-pool-mib or
 * --weights-disk-tier. */
void resolve_host_pool_mib(const AutoPolicyContext& ctx,
                           bool master_disabled,
                           bool cvec_capture,
                           int64_t vision_static_delta,
                           Config* cfg,
                           ResolvedDefaults* out) {
    constexpr int64_t kMiB = 1ll << 20;
    constexpr int64_t kExpertSlabMargin = 320ll << 20;
    const int64_t eff_vram   = effective_card_vram_bytes(ctx);
    const int64_t usable_ram = effective_host_ram_bytes(ctx);
    const bool user_set      = has_user_flag(*cfg, "--host-pool-mib");
    const auto git           = cfg->given.find("--host-pool-mib");
    const bool was_omni_auto = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);

    const bool has_experts      = (ctx.expert_weight_bytes_per_card > 0);
    const bool dense_layer_spill =
        !has_experts && (cfg->placement == "layer_offload") &&
        needs_live_layer_tiering(ctx, eff_vram, vision_static_delta);

    int64_t auto_mib = 0;
    const bool can_assess =
        (eff_vram > 0) && (has_experts || dense_layer_spill) &&
        (ctx.static_weight_bytes_per_card >= 0) && !cfg->weights_disk_tier &&
        !ctx.is_unified_memory && (ctx.device_backend != "host") &&
        (cfg->placement != "all_vram") &&
        (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model;
    if (can_assess) {
        const bool is_16g_tier = (eff_vram <= kVram16GbTierBytes);
        const int64_t overhead =
            ctx.est_overhead_bytes_per_card > 0
                ? ctx.est_overhead_bytes_per_card
                : (is_16g_tier ? (1280ll << 20) : (1792ll << 20));
        const int64_t claimable_est = std::max<int64_t>(0, eff_vram - overhead);
        const __int128 sw =
            (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta;
        const int64_t static_w =
            sw <= 0 ? 0 : (sw > (__int128)INT64_MAX ? INT64_MAX : (int64_t)sw);
        const int64_t elastic_est = std::max<int64_t>(0, claimable_est - static_w);

        const std::string eff_kv_dt = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
        const int64_t kv_bpt = scaled_kv_bytes_per_tok(ctx.kv_bytes_per_tok_bf16, eff_kv_dt);
#ifdef RAD_OMNI_ONLY
        const bool swa_bf16 = cfg->kv_sliding_bf16 && ctx.model_arch == "gemma4";
        const int64_t kv_win_seq = swa_bf16
                                       ? ctx.kv_window_bytes_per_seq_bf16
                                       : scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#else
        const int64_t kv_win_seq = scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#endif
        const int64_t eff_seqs = std::max<int64_t>(1, cfg->max_seqs);
        const int64_t min_ctx = (ctx.model_n_ctx_train > 0)
                                    ? std::min<int64_t>(ctx.model_n_ctx_train, kMaxCtxStepFloor)
                                    : kMaxCtxStepFloor;
        const int64_t hp_ctx_ref = (cfg->max_ctx > 0) ? cfg->max_ctx : min_ctx;
        const __int128 kv_min_raw =
            (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) * (__int128)eff_seqs +
            effective_window_kv_bytes(kv_bpt, kv_win_seq, ctx.kv_window_tokens, eff_seqs,
                                      hp_ctx_ref, (__int128)min_ctx,
                                      cfg->max_tok > 0 ? cfg->max_tok : 2048) +
            (__int128)min_ctx * (__int128)kv_bpt;
        const __int128 kv_min_reserve =
            kv_min_raw > (__int128)(512ll << 20) ? kv_min_raw : (__int128)(512ll << 20);

        __int128 need_mib = 0;
        if (has_experts) {
            const __int128 expert_need =
                (__int128)ctx.expert_weight_bytes_per_card + (__int128)kExpertSlabMargin;
            /* Trigger ONLY when routed experts cannot fit on card beside a minimal KV reservation. */
            if (expert_need + kv_min_reserve > (__int128)elastic_est) {
                const __int128 vram_for_experts = ((__int128)elastic_est * 3) / 4;
                __int128 spill = (expert_need > vram_for_experts)
                                     ? (expert_need - vram_for_experts)
                                     : (__int128)(512ll << 20);
                /* Add 512 MiB slab/prefill-ring headroom and round up to 256 MiB. */
                spill += (__int128)(512ll << 20);
                const __int128 cap_spill =
                    (__int128)ctx.expert_weight_bytes_per_card + (__int128)(512ll << 20);
                if (spill > cap_spill) spill = cap_spill;
                constexpr int64_t kAlign = 256ll << 20;
                need_mib = (((spill + kAlign - 1) / kAlign) * kAlign) / kMiB;
            }
        } else if (dense_layer_spill) {
            /* Mirror vram_budget_resolve() so the dense layer_offload host pool always covers
             * 100% of spilled static layers WITHOUT double-subtracting explicit user headroom or
             * --gpu-memory-mib (which Engine::declare() / resolve_auto_defaults() already applied
             * to ctx.min_card_free_vram_bytes). Only deduct headroom when omni-auto just raised
             * --gpu-headroom-mib in resolve_live_tiering_guard(). */
            const auto hgit = cfg->given.find("--gpu-headroom-mib");
            const bool headroom_is_omni_auto =
                (hgit != cfg->given.end() && hgit->second.rfind("omni-auto", 0) == 0);
            const int64_t auto_headroom_b =
                headroom_is_omni_auto ? (std::max<int64_t>(0, cfg->gpu_headroom_mib) * kMiB) : 0;
            const int64_t dense_overhead  = estimate_dense_vram_overhead(ctx, *cfg, eff_vram);
            const int64_t eff_vram_dense  = std::max<int64_t>(0, eff_vram - auto_headroom_b);
            const int64_t claimable_dense = std::max<int64_t>(0, eff_vram_dense - dense_overhead);
            const bool user_ctx           = has_user_flag(*cfg, "--max-model-len");
            const int64_t eff_ctx_one     = (user_ctx && cfg->max_ctx > 0) ? cfg->max_ctx : min_ctx;
            const __int128 kv_one_dense   =
                ((__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) + (__int128)kv_win_seq) +
                (__int128)eff_ctx_one * (__int128)kv_bpt;
            const __int128 kv_reserve_dense =
                std::max(kv_min_reserve, kv_one_dense);
            const __int128 vram_for_static =
                ((__int128)claimable_dense > kv_reserve_dense)
                    ? ((__int128)claimable_dense - kv_reserve_dense)
                    : (__int128)0;
            __int128 spill = ((__int128)static_w > vram_for_static)
                                 ? ((__int128)static_w - vram_for_static)
                                 : (__int128)(512ll << 20);
            spill += (__int128)(512ll << 20);
            const __int128 cap_spill = (__int128)static_w + (__int128)(512ll << 20);
            if (spill > cap_spill) spill = cap_spill;
            constexpr int64_t kAlign = 256ll << 20;
            need_mib = (((spill + kAlign - 1) / kAlign) * kAlign) / kMiB;
        }

        if (need_mib > 0) {
            const int64_t tp_eff = std::max<int64_t>(1, ctx.tp);
            const __int128 other_pins =
                ((cfg->embedding_placement == TablePlacement::Ram && ctx.embed_bytes_per_card > 0)
                     ? (__int128)ctx.embed_bytes_per_card * tp_eff : (__int128)0) +
                ((cfg->tower_placement == TablePlacement::Ram && ctx.vision_tower_bytes_per_card > 0)
                     ? vision_tower_host_pin_bytes(ctx) : (__int128)0) +
                (__int128)(4ll << 30); /* 4 GiB OS + checkpoints + prefix-cache safety margin */
            if (usable_ram > 0 && (__int128)usable_ram > other_pins) {
                const __int128 avail_per_rank_mib =
                    (((__int128)usable_ram - other_pins) / tp_eff) / kMiB;
                const __int128 chosen = std::min(need_mib, avail_per_rank_mib);
                if (chosen >= 512) {
                    const int64_t kMaxMib = INT64_MAX >> 20;
                    auto_mib = chosen > (__int128)kMaxMib ? kMaxMib : (int64_t)chosen;
                }
            } else if (dense_layer_spill) {
                char msg[320];
                std::snprintf(msg, sizeof msg,
                              "Dense static weights (%.2f GiB) exceed live free VRAM (%.2f GiB) "
                              "and usable host RAM (%.2f GiB) cannot pin a layer-offload spill pool.",
                              (double)static_w / (1024.0 * 1024.0 * 1024.0),
                              (double)eff_vram / (1024.0 * 1024.0 * 1024.0),
                              (double)usable_ram / (1024.0 * 1024.0 * 1024.0));
                out->advisories.push_back(PolicyAdvisory{ "host-pool-mib", msg });
            }
        }
    }

    if (auto_mib <= 0 && !user_set) {
        if (was_omni_auto) {
            cfg->host_pool_mib = 0;
            cfg->given.erase("--host-pool-mib");
        }
        return;
    }

    const bool mode_blocks   = cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const bool policy_active = (auto_mib > 0) && !master_disabled && !mode_blocks;
    const int64_t tp_eff     = std::max<int64_t>(1, ctx.tp);
    auto total_mib_of = [&](int64_t per_rank_mib) -> int64_t {
        if (per_rank_mib <= 0) return 0;
        const __int128 tot = (__int128)per_rank_mib * (__int128)tp_eff;
        const int64_t kMaxMib = INT64_MAX >> 20;
        return tot > (__int128)kMaxMib ? kMaxMib : (int64_t)tot;
    };
    const int64_t total_auto_mib = total_mib_of(auto_mib);

    ResolvedDefault e;
    e.key          = "host-pool-mib";
    e.base_value   = "0";
    e.opt_out_hint = "--host-pool-mib 0";

    /* Config::host_pool_mib stores the per-rank share while CLI/YAML --host-pool-mib and startup
     * reports display the total across all TP ranks (core/config.cpp:2643, 2773). */
    if (user_set) {
        const int64_t total_cur = total_mib_of(cfg->host_pool_mib);
        e.value = std::to_string(total_cur);
        if (policy_active && cfg->host_pool_mib == auto_mib) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = "matches Omni MoE overflow host-pool size (" + std::to_string(total_auto_mib) + " MiB total)";
        } else if (policy_active && cfg->host_pool_mib == 0) {
            e.source = DefaultSource::OptOut;
            e.reason = "explicitly kept --host-pool-mib 0";
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --host-pool-mib";
        }
        e.changed_from_base = (cfg->host_pool_mib != 0);
    } else if (policy_active) {
        cfg->host_pool_mib = auto_mib;
        cfg->given["--host-pool-mib"] = "omni-auto (hw-ram-spill)";
        e.value             = std::to_string(total_auto_mib);
        e.source            = DefaultSource::AutoHw;
        e.reason            = dense_layer_spill
            ? ("dense static weights exceed live free VRAM minus 1.5 GiB: auto-sizes pinned host spill pool (" +
               std::to_string(total_auto_mib) + " MiB total, " +
               std::to_string(auto_mib) + " MiB/rank) from usable system RAM for layer_offload")
            : ("MoE experts exceed card VRAM: auto-sizes pinned host spill pool (" +
               std::to_string(total_auto_mib) + " MiB total, " +
               std::to_string(auto_mib) + " MiB/rank) from usable system RAM so Zero-YAML boot succeeds");
        e.changed_from_base = true;
    } else if (auto_mib > 0 && master_disabled && !mode_blocks) {
        if (was_omni_auto) {
            cfg->host_pool_mib = 0;
            cfg->given.erase("--host-pool-mib");
        }
        e.value             = std::to_string(total_mib_of(cfg->host_pool_mib));
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to 0 via --no-omni-defaults";
        e.changed_from_base = (cfg->host_pool_mib != 0);
    } else {
        if (was_omni_auto) {
            cfg->host_pool_mib = 0;
            cfg->given.erase("--host-pool-mib");
        }
        e.value             = std::to_string(total_mib_of(cfg->host_pool_mib));
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "kept 0 for deterministic/KLD/calib/capture mode";
        e.changed_from_base = (cfg->host_pool_mib != 0);
    }
    out->entries.push_back(std::move(e));
}

/* ---- v3.1.0 Rule: VRAM-Aware Unset max-model-len Guard (OMNI-ONLY — DO NOT UPSTREAM) ----
 * Leaving --max-model-len unset on 1M-context containers (e.g. qwen4.omni, NemoChonk) sizes
 * 1 sequence's KV cache larger than a 16-32 GB card, starving MoE experts to 0 B and causing
 * immediate DID NOT FIT OOM. Applies a VRAM-tier cap (<=18 GiB: 32768, 19-27 GiB: 65536,
 * 28-79 GiB: 131072, >=80 GiB: 262144), never exceeds native model_n_ctx_train, and steps
 * down cleanly across 262144 -> 131072 -> 65536 -> 32768 -> 16384 -> 8192 whenever 1 full
 * sequence's KV would starve resident weights/experts. */
void resolve_max_model_len(const AutoPolicyContext& ctx,
                           bool master_disabled,
                           bool cvec_capture,
                           int64_t vision_static_delta,
                           Config* cfg,
                           ResolvedDefaults* out) {
    const int64_t eff_vram   = effective_card_vram_bytes(ctx);
    const int64_t model_ctx  = ctx.model_n_ctx_train;
    const bool eligible      = (eff_vram > 0) && (model_ctx > 0) &&
                               (ctx.probe.gen_rows <= 0) && !ctx.is_embedding_model;
    const bool user_set      = has_user_flag(*cfg, "--max-model-len");
    const auto git           = cfg->given.find("--max-model-len");
    const bool was_omni_auto = (git != cfg->given.end() && git->second.rfind("omni-auto", 0) == 0);
    if (!eligible && !user_set) {
        if (was_omni_auto) {
            cfg->max_ctx = 0;
            cfg->given.erase("--max-model-len");
        }
        return;
    }

    int64_t tier_cap = kMaxCtx32GbCap;
    const char* tier_label = "32 GB VRAM tier (28-79 GiB/card)";
    if (eff_vram <= kVram16GbTierBytes) {
        tier_cap   = kMaxCtx16GbCap;
        tier_label = "16 GB VRAM tier (<= 18 GiB/card)";
    } else if (eff_vram < kVram32GbTierMinBytes) {
        tier_cap   = kMaxCtx24GbCap;
        tier_label = "24 GB VRAM tier (19-27 GiB/card)";
    } else if (eff_vram >= kVram80GbTierMinBytes) {
        tier_cap   = kMaxCtx80GbCap;
        tier_label = "80+ GB VRAM tier (>= 80 GiB/card)";
    }

    int64_t target = (model_ctx > 0) ? std::min(model_ctx, tier_cap) : tier_cap;
    bool stepped_down_for_headroom = false;

    if (eligible && ctx.kv_bytes_per_tok_bf16 > 0 && ctx.static_weight_bytes_per_card >= 0) {
        const bool is_16g_tier = (eff_vram <= kVram16GbTierBytes);
        const int64_t overhead =
            ctx.est_overhead_bytes_per_card > 0
                ? ctx.est_overhead_bytes_per_card
                : (is_16g_tier ? (1280ll << 20) : (1792ll << 20));
        const int64_t claimable_est = std::max<int64_t>(0, eff_vram - overhead);
        const __int128 sw =
            (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta;
        const int64_t static_w =
            sw <= 0 ? 0 : (sw > (__int128)INT64_MAX ? INT64_MAX : (int64_t)sw);
        const int64_t elastic_est = std::max<int64_t>(0, claimable_est - static_w);
        const int64_t expert_w    = std::max<int64_t>(0, ctx.expert_weight_bytes_per_card);
        const int64_t host_pool_b =
            (cfg->host_pool_mib > 0 && cfg->host_pool_mib <= (INT64_MAX >> 20))
                ? (cfg->host_pool_mib << 20)
                : 0;

        int64_t kv_budget_for_one = 0;
        if (expert_w > 0) {
            constexpr int64_t kExpertSlabMargin = 320ll << 20;
            const int64_t expert_unpooled = std::max<int64_t>(0, expert_w - host_pool_b);
            const int64_t expert_need =
                (INT64_MAX - expert_unpooled < kExpertSlabMargin)
                    ? INT64_MAX
                    : (expert_unpooled + kExpertSlabMargin);
            if (elastic_est > expert_need) {
                /* All unpooled experts fit on card: keep 100% of them resident! */
                kv_budget_for_one = elastic_est - expert_need;
            } else {
                /* Experts exceed card even after host pool: cap 1-seq KV at 25% of elastic
                 * VRAM so experts always keep >= 75% of elastic VRAM (never starved to 0 B). */
                kv_budget_for_one = elastic_est / 4;
            }
        } else {
            /* Dense model: leave 64 MiB rounding cushion out of elastic VRAM. */
            kv_budget_for_one = std::max<int64_t>(0, elastic_est - (64ll << 20));
        }

        const std::string eff_kv_dt = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
        const int64_t kv_bpt        = scaled_kv_bytes_per_tok(ctx.kv_bytes_per_tok_bf16, eff_kv_dt);
#ifdef RAD_OMNI_ONLY
        const bool swa_bf16         = cfg->kv_sliding_bf16 && ctx.model_arch == "gemma4";
        const int64_t kv_win_seq    = swa_bf16
                                          ? ctx.kv_window_bytes_per_seq_bf16
                                          : scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#else
        const int64_t kv_win_seq    = scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#endif
        const int64_t eff_seqs      = std::max<int64_t>(1, cfg->max_seqs);
        const __int128 kv_fixed_rec =
            (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) * (__int128)eff_seqs;

        const __int128 total_bpt_one =
            (__int128)kv_bpt + (__int128)std::max<int64_t>(0, ctx.kv_draft_bytes_per_tok);
        auto fits_one = [&](int64_t cand) -> bool {
            const __int128 kv_win_b = effective_window_kv_bytes(
                kv_bpt, kv_win_seq, ctx.kv_window_tokens, eff_seqs, cand, (__int128)cand,
                cfg->max_tok > 0 ? cfg->max_tok : 2048);
            return kv_fixed_rec + kv_win_b + (__int128)cand * total_bpt_one <=
                   (__int128)kv_budget_for_one;
        };

        if (kv_bpt > 0 && !fits_one(target)) {
            static constexpr int64_t kLadder[] = { 262144, 131072, 65536, 32768, 16384, 8192 };
            int64_t stepped = std::min<int64_t>(target, kMaxCtxStepFloor);
            for (int64_t cand : kLadder) {
                if (cand >= target || cand > model_ctx) continue;
                if (fits_one(cand)) {
                    stepped = cand;
                    break;
                }
            }
            if (stepped < target) {
                target = stepped;
                stepped_down_for_headroom = true;
            }
        }
    }

    const bool needs_cap = eligible && (target < model_ctx);
    if (!needs_cap && !user_set) {
        if (was_omni_auto) {
            cfg->max_ctx = 0;
            cfg->given.erase("--max-model-len");
        }
        return;
    }

    const bool mode_blocks   = cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const bool policy_active = needs_cap && !master_disabled && !mode_blocks;
    const std::string native_str =
        model_ctx > 0 ? std::to_string(model_ctx) : std::string("0");

    ResolvedDefault e;
    e.key          = "max-model-len";
    e.base_value   = native_str;
    e.opt_out_hint = "--max-model-len " + native_str;

    if (user_set) {
        const int64_t eff_user = (cfg->max_ctx == 0 && model_ctx > 0) ? model_ctx : cfg->max_ctx;
        e.value = std::to_string(eff_user);
        if (policy_active && cfg->max_ctx == target) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = std::string("matches ") + tier_label + " context cap (" +
                       std::to_string(target) + ")";
        } else if (policy_active && (cfg->max_ctx == 0 || cfg->max_ctx == model_ctx)) {
            e.source = DefaultSource::OptOut;
            e.reason = "explicitly kept full native context (--max-model-len " +
                       std::to_string(cfg->max_ctx) + ")";
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --max-model-len";
        }
        e.changed_from_base = (model_ctx > 0) ? (eff_user != model_ctx) : (cfg->max_ctx != 0);
    } else if (policy_active) {
        cfg->max_ctx = target;
        cfg->given["--max-model-len"] = "omni-auto (hw-vram)";
        e.value             = std::to_string(target);
        e.source            = DefaultSource::AutoHw;
        e.reason            = std::string(tier_label) + ": caps unset max-model-len (" +
                              native_str + " -> " + std::to_string(target) +
                              (stepped_down_for_headroom
                                   ? ") with elastic headroom step-down so 1-sequence KV never starves weights/experts"
                                   : ") so 1-sequence KV fits comfortably beside weights/experts");
        e.changed_from_base = true;
    } else if (needs_cap && master_disabled && !mode_blocks) {
        if (was_omni_auto) {
            cfg->max_ctx = 0;
            cfg->given.erase("--max-model-len");
        }
        const int64_t eff_cur = (cfg->max_ctx > 0) ? cfg->max_ctx : model_ctx;
        e.value             = std::to_string(eff_cur);
        e.source            = DefaultSource::OptOut;
        e.reason            = "reverted to native context (" + native_str + ") via --no-omni-defaults";
        e.changed_from_base = (eff_cur != model_ctx);
    } else {
        if (was_omni_auto) {
            cfg->max_ctx = 0;
            cfg->given.erase("--max-model-len");
        }
        const int64_t eff_cur = (cfg->max_ctx > 0) ? cfg->max_ctx : model_ctx;
        e.value             = std::to_string(eff_cur);
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "kept native context (" + native_str + ") for deterministic/KLD/calib/capture mode";
        e.changed_from_base = (eff_cur != model_ctx);
    }
    out->entries.push_back(std::move(e));
}

/* ---- Wave-1 Rule: Qwen4 Serial MTP optimal operating point (Bucket B3) ----
 * Empirical basis (DRAFTING_FLAGS_ISOLATED_AB_R9700.md, isolated 0/A/B/A+B on Qwen4-35B-A3B
 * serial MTP): d=2 + draft-suffix on + draft-suffix-max=6 unanimously beats standalone d=3
 * across c=1/2/4/8 and T=0.0/T=0.6 (+10.4%/+13.0% c=1, +7.9%/+8.4% c=8, +39.6% file_edit)
 * with 8/8 bit-exact greedy parity (max=6 avoids M=8 tile tie-break).
 *
 * Strict user-override rule: fires ONLY when user did NOT pass any explicit drafting
 * configuration (--num-speculative-tokens auto is treated as unset, NOT an override).
 * If user explicitly configured ANY drafting knob, ZERO drafting fields are mutated! */
void resolve_qwen4_serial_mtp(const ModelDefaultProfile* profile,
                              const AutoPolicyContext& ctx,
                              bool master_disabled,
                              bool cvec_capture,
                              Config* cfg,
                              ResolvedDefaults* out) {
    const bool is_qwen4_serial_mtp =
        profile && (profile->draft_policy == ModelDraftPolicy::Qwen4Auto) &&
        !ctx.has_dflash2 &&
        (ctx.probe.draft_depth > 0) &&
        !ctx.probe.draft_depth_fixed;
    if (!is_qwen4_serial_mtp) return;

    const std::string base_nspec = std::to_string(ctx.probe.draft_depth);
    const bool mode_forces_spec_off = cfg->kld() || cfg->calib() || cvec_capture;
    const bool user_nspec_flag      = has_user_flag(*cfg, "--num-speculative-tokens");
    /* --num-speculative-tokens auto sets n_spec = -1 and must NOT block auto-policy.
     * In KLD/calib mode, engine_bringup forces n_spec = 0 even if user passed auto. */
    const bool user_nspec_explicit  = user_nspec_flag && cfg->n_spec >= 0 && !mode_forces_spec_off;
    const bool user_suffix          = has_user_flag(*cfg, "--draft-suffix");
    const bool user_suffix_max      = has_user_flag(*cfg, "--draft-suffix-max");
    const bool user_draft_other     = has_any_other_user_drafting_flag(*cfg);

    const bool forced_spec_zero = mode_forces_spec_off || (!user_nspec_flag && cfg->n_spec == 0);
    const bool mode_blocks_suffix =
        cfg->deterministic || forced_spec_zero ||
        cfg->spec_ngram > 0 || cfg->draft_verify_block ||
        cfg->draft_window != DraftWindow::Fixed ||
        ctx.probe.tree_pays != 0;

    const bool user_exact_legacy_bundle =
        !user_draft_other &&
        user_nspec_explicit && cfg->n_spec == 2 &&
        user_suffix && cfg->draft_suffix &&
        user_suffix_max && cfg->draft_suffix_max == 6;

    const bool user_configured_drafting =
        user_draft_other || user_nspec_explicit || user_suffix || user_suffix_max;

    const bool policy_active = !master_disabled && !mode_blocks_suffix;
    const bool auto_apply    = policy_active && !user_configured_drafting;

    /* 1. num-speculative-tokens */
    {
        ResolvedDefault e;
        e.key          = "num-speculative-tokens";
        e.base_value   = base_nspec;
        e.opt_out_hint = "--num-speculative-tokens " + base_nspec;
        if (forced_spec_zero) {
            e.value             = "0";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "speculation disabled by execution mode (KLD/calib/capture/generator)";
            e.changed_from_base = (e.value != e.base_value);
        } else if (user_nspec_explicit) {
            e.value = std::to_string(cfg->n_spec);
            if (cfg->n_spec == 0) {
                e.source = DefaultSource::OptOut;
                e.reason = "speculation explicitly disabled by user";
            } else if (policy_active && user_exact_legacy_bundle) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches Qwen4 serial MTP optimal point (d=2 + suffix max=6)";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user drafting depth";
            }
            e.changed_from_base = (e.value != e.base_value);
        } else if (auto_apply) {
            cfg->n_spec = 2;
            cfg->given["--num-speculative-tokens"] = "omni-auto (qwen4 serial MTP)";
            e.value             = "2";
            e.source            = DefaultSource::AutoModel;
            e.reason            = "Qwen4 serial MTP optimal point (+10..14% c=1..8, 8/8 bit-exact)";
            e.changed_from_base = (e.value != e.base_value);
        } else if (mode_blocks_suffix) {
            e.value             = cfg->n_spec < 0 ? base_nspec : std::to_string(cfg->n_spec);
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "drafter operating point (auto-policy inactive for current mode)";
            e.changed_from_base = false;
        } else {
            e.value             = cfg->n_spec < 0 ? base_nspec : std::to_string(cfg->n_spec);
            e.source            = master_disabled ? DefaultSource::OptOut : DefaultSource::BaseDefault;
            e.reason            = master_disabled
                                      ? "reverted to drafter operating point via --no-omni-defaults"
                                      : "kept at drafter operating point (user configured drafting explicitly)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 2. draft-suffix */
    {
        ResolvedDefault e;
        e.key          = "draft-suffix";
        e.base_value   = "off";
        e.opt_out_hint = "--draft-suffix off";
        if (user_suffix && !cfg->draft_suffix) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "explicitly disabled by user (--draft-suffix off)";
            e.changed_from_base = false;
        } else if (user_suffix && cfg->draft_suffix) {
            e.value             = "on";
            e.source            = (policy_active && user_exact_legacy_bundle)
                                      ? DefaultSource::LegacyOptinIgnored
                                      : DefaultSource::UserOverride;
            e.reason            = (policy_active && user_exact_legacy_bundle)
                                      ? "matches Qwen4 serial MTP policy (+39.6% file_edit, bit-exact)"
                                      : "explicitly enabled by user";
            e.changed_from_base = true;
        } else if (auto_apply) {
            cfg->draft_suffix = true;
            cfg->given["--draft-suffix"] = "omni-auto (qwen4 serial MTP)";
            e.value             = "on";
            e.source            = DefaultSource::AutoModel;
            e.reason            = "Qwen4 serial MTP suffix drafting (+10..14% c=1..8, +39.6% file_edit, 8/8 bit-exact)";
            e.changed_from_base = true;
        } else if (mode_blocks_suffix) {
            e.value             = "off";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "inactive for current execution mode";
            e.changed_from_base = false;
        } else {
            e.value             = "off";
            e.source            = master_disabled ? DefaultSource::OptOut : DefaultSource::BaseDefault;
            e.reason            = master_disabled
                                      ? "disabled via --no-omni-defaults"
                                      : "kept off because user configured drafting explicitly";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 3. draft-suffix-max */
    {
        ResolvedDefault e;
        e.key          = "draft-suffix-max";
        e.base_value   = "7";
        e.opt_out_hint = "--draft-suffix-max 7";
        if (user_suffix_max) {
            e.value = std::to_string(cfg->draft_suffix_max);
            if (policy_active && user_exact_legacy_bundle) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches Qwen4 serial MTP policy (max=6 avoids M=8 tile tie-break)";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user suffix length";
            }
            e.changed_from_base = (e.value != e.base_value);
        } else if (auto_apply) {
            cfg->draft_suffix_max = 6;
            cfg->given["--draft-suffix-max"] = "omni-auto (qwen4 serial MTP)";
            e.value             = "6";
            e.source            = DefaultSource::AutoModel;
            e.reason            = "avoids M=8 tile tie-break on Qwen4 serial MTP (8/8 bit-exact)";
            e.changed_from_base = true;
        } else if (master_disabled && !mode_blocks_suffix && !user_configured_drafting) {
            e.value             = std::to_string(cfg->draft_suffix_max);
            e.source            = DefaultSource::OptOut;
            e.reason            = "disabled via --no-omni-defaults";
            e.changed_from_base = false;
        } else {
            e.value             = std::to_string(cfg->draft_suffix_max);
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "stock default suffix length";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }
}

/* ---- Wave-2 Rule: Qwen4 DFlash2 Adaptive Depth (d=7 adaptive, draft-depth-load=off) ----
 * On qwen4exp + DFlash2 (block drafter):
 *   - Promotes num-speculative-tokens=7, draft-depth=adaptive, draft-coupling=on (required
 *     by Dflash2::declare_coupling / Engine::init_draft), while keeping draft-depth-load=off.
 *   - NEVER enables draft-suffix on block drafters!
 *   - Strictly blocked under deterministic, KLD, calibration, cvec capture, ngram,
 *     tree_pays, draft-verify=block, draft-window=adaptive, missing coupled DFlash2 ops,
 *     or --no-omni-defaults.
 *   - Strict user-override protection: explicit --draft-depth fixed, --num-speculative-tokens N,
 *     --draft-coupling off, or any other drafting flag prevents auto-mutation.
 * For non-Qwen4 DFlash2 models, keeps stock base defaults (draft-depth=fixed). */
void resolve_qwen4_dflash2(const ModelDefaultProfile* profile,
                           const AutoPolicyContext& ctx,
                           bool master_disabled,
                           bool cvec_capture,
                           Config* cfg,
                           ResolvedDefaults* out) {
    if (!ctx.has_dflash2) return;

    const bool profile_auto_df2 =
        profile && (profile->draft_policy == ModelDraftPolicy::Qwen4Auto) &&
        (ctx.probe.draft_depth > 0);
    const int base_depth = ctx.probe.draft_depth > 0 ? ctx.probe.draft_depth : 7;
    const int target_depth =
        (ctx.probe.draft_depth > 0 && ctx.probe.draft_depth < 7) ? ctx.probe.draft_depth : 7;
    const std::string base_nspec = std::to_string(base_depth);
    const std::string target_nspec = std::to_string(target_depth);

    const bool mode_forces_spec_off = cfg->kld() || cfg->calib() || cvec_capture;
    const bool user_nspec_flag      = has_user_flag(*cfg, "--num-speculative-tokens");
    const bool user_nspec_explicit  = user_nspec_flag && cfg->n_spec >= 0 && !mode_forces_spec_off;
    const bool forced_spec_zero     = mode_forces_spec_off || (!user_nspec_flag && cfg->n_spec == 0);
    const bool user_depth           = has_user_flag(*cfg, "--draft-depth");
    const bool user_coupling        = has_user_flag(*cfg, "--draft-coupling");
    const bool user_depth_load      = has_user_flag(*cfg, "--draft-depth-load");
    const bool user_draft_other     = has_any_other_user_df2_drafting_flag(*cfg);
    /* Strictly require BOTH dflash_couple_propose AND mtp_couple_verify device ops (never
     * infer DFlash2 coupling readiness from serial mtp_couple_propose alone). */
    const bool couple_ops_ready     = ctx.has_dflash_couple_ops;

    const bool mode_blocks_adaptive =
        cfg->deterministic || forced_spec_zero ||
        cfg->spec_ngram > 0 || cfg->draft_verify_block ||
        cfg->draft_window != DraftWindow::Fixed ||
        ctx.probe.tree_pays != 0 ||
        !couple_ops_ready;

    const bool policy_active = profile_auto_df2 && !master_disabled && !mode_blocks_adaptive;

    const bool user_blocks_auto =
        user_draft_other ||
        user_nspec_explicit ||
        user_depth ||
        user_coupling ||
        (user_depth_load && cfg->draft_depth_load);

    const bool user_matches_wave2_adaptive =
        !user_draft_other &&
        !(user_depth_load && cfg->draft_depth_load) &&
        !(user_coupling && !cfg->draft_coupling) &&
        (!user_nspec_explicit || cfg->n_spec == target_depth) &&
        user_depth && cfg->draft_depth_adaptive;

    const bool auto_apply = policy_active && !user_blocks_auto;

    if (profile_auto_df2) {
        /* 1. num-speculative-tokens */
        {
            ResolvedDefault e;
            e.key          = "num-speculative-tokens";
            e.base_value   = base_nspec;
            e.opt_out_hint = "--num-speculative-tokens 0";
            if (forced_spec_zero) {
                e.value             = "0";
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "speculation disabled by execution mode (KLD/calib/capture/generator)";
                e.changed_from_base = (e.value != e.base_value);
            } else if (user_nspec_explicit) {
                e.value = std::to_string(cfg->n_spec);
                if (cfg->n_spec == 0) {
                    e.source = DefaultSource::OptOut;
                    e.reason = "speculation explicitly disabled by user";
                } else if (policy_active && user_matches_wave2_adaptive && cfg->n_spec == target_depth) {
                    e.source = DefaultSource::LegacyOptinIgnored;
                    e.reason = "matches Qwen4 DFlash2 Wave-2 default (d=" + target_nspec + " adaptive)";
                } else {
                    e.source = DefaultSource::UserOverride;
                    e.reason = "explicit user drafting depth";
                }
                e.changed_from_base = (e.value != e.base_value);
            } else if (auto_apply) {
                cfg->n_spec = target_depth;
                cfg->given["--num-speculative-tokens"] = "omni-auto (qwen4 DFlash2)";
                e.value             = target_nspec;
                e.source            = DefaultSource::AutoModel;
                e.reason            = "Qwen4 DFlash2 Wave-2 operating point (d=" + target_nspec + " adaptive, draft-depth-load=off)";
                e.changed_from_base = (e.value != e.base_value);
            } else {
                e.value             = cfg->n_spec < 0 ? base_nspec : std::to_string(cfg->n_spec);
                e.source            = (master_disabled && !mode_blocks_adaptive && !user_blocks_auto)
                                          ? DefaultSource::OptOut
                                          : DefaultSource::BaseDefault;
                e.reason            = (e.source == DefaultSource::OptOut)
                                          ? "reverted to drafter operating point via --no-omni-defaults"
                                          : "drafter operating point";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }

        /* 2. draft-depth */
        {
            ResolvedDefault e;
            e.key          = "draft-depth";
            e.base_value   = "fixed";
            e.opt_out_hint = "--draft-depth fixed";
            if (user_depth && !cfg->draft_depth_adaptive) {
                e.value             = "fixed";
                e.source            = policy_active ? DefaultSource::OptOut
                                                    : DefaultSource::LegacyOptinIgnored;
                e.reason            = policy_active
                                          ? "explicitly opted out of Qwen4 DFlash2 adaptive depth (--draft-depth fixed)"
                                          : "matches fixed draft depth";
                e.changed_from_base = false;
            } else if (user_depth && cfg->draft_depth_adaptive) {
                e.value             = "adaptive";
                e.source            = (policy_active && user_matches_wave2_adaptive)
                                          ? DefaultSource::LegacyOptinIgnored
                                          : DefaultSource::UserOverride;
                e.reason            = (policy_active && user_matches_wave2_adaptive)
                                          ? "matches Qwen4 DFlash2 Wave-2 default (d=" + target_nspec + " adaptive, draft-depth-load=off)"
                                          : "explicitly enabled by user";
                e.changed_from_base = true;
            } else if (auto_apply) {
                cfg->draft_depth_adaptive = true;
                cfg->given["--draft-depth"] = "omni-auto (qwen4 DFlash2)";
                cfg->draft_coupling = true;
                cfg->given["--draft-coupling"] = "omni-auto (qwen4 DFlash2)";
                e.value             = "adaptive";
                e.source            = DefaultSource::AutoModel;
                e.reason            = "Qwen4 DFlash2 Wave-2 adaptive depth (d=" + target_nspec + ", draft-depth-load=off)";
                e.changed_from_base = true;
            } else if (mode_blocks_adaptive) {
                e.value             = "fixed";
                e.source            = DefaultSource::BaseDefault;
                e.reason            = !couple_ops_ready
                                          ? "kept fixed (coupled DFlash2 ops unavailable on backend)"
                                          : "kept fixed for current execution mode";
                e.changed_from_base = false;
            } else if (master_disabled) {
                e.value             = "fixed";
                e.source            = DefaultSource::OptOut;
                e.reason            = "reverted to fixed via --no-omni-defaults";
                e.changed_from_base = false;
            } else {
                e.value             = "fixed";
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "kept fixed because user configured drafting explicitly";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }

        /* 3. draft-coupling (reflect auto-enabled coupling required by draft-depth=adaptive) */
        {
            ResolvedDefault e;
            e.key          = "draft-coupling";
            e.base_value   = "off";
            e.opt_out_hint = "--draft-depth fixed";
            if (user_coupling && !cfg->draft_coupling) {
                e.value             = "off";
                e.source            = policy_active ? DefaultSource::OptOut
                                                    : DefaultSource::LegacyOptinIgnored;
                e.reason            = policy_active
                                          ? "explicitly disabled by user (--draft-coupling off)"
                                          : "matches base off default";
                e.changed_from_base = false;
            } else if (user_coupling && cfg->draft_coupling) {
                e.value             = "on";
                e.source            = (policy_active && user_matches_wave2_adaptive)
                                          ? DefaultSource::LegacyOptinIgnored
                                          : DefaultSource::UserOverride;
                e.reason            = (policy_active && user_matches_wave2_adaptive)
                                          ? "matches Qwen4 DFlash2 adaptive depth coupling"
                                          : "explicitly enabled by user";
                e.changed_from_base = true;
            } else if (cfg->draft_coupling) {
                e.value             = "on";
                if (auto_apply) {
                    e.source = DefaultSource::AutoModel;
                    e.reason = "required by Qwen4 DFlash2 adaptive draft depth";
                } else if (policy_active && user_matches_wave2_adaptive) {
                    e.source = DefaultSource::LegacyOptinIgnored;
                    e.reason = "matches Qwen4 DFlash2 adaptive depth coupling";
                } else {
                    e.source = DefaultSource::UserOverride;
                    e.reason = "implied by user --draft-depth adaptive / --draft-verify traversal|block / --spec-online-estimator on";
                }
                e.changed_from_base = true;
            } else {
                e.value             = "off";
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "coupled drafting inactive";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }
    } else {
        /* Muse Glimmer 1.5 & NemoChonk DFlash2:
         *   - Non-causal DFlash2 (Muse Glimmer 1.5, non-causal NemoChonk): lossless
         *     --draft-coupling on + --draft-verify block at trained depth (draft-depth=fixed).
         *   - Causal DFlash2 (e.g. NemoChonk tlwu is_causal=1):
         *       * Non-ExpertTiered all-VRAM (e.g. 2x32GB TP=2, 1x96GB): auto-enables
         *         CausalDflashEwma (--draft-depth adaptive, d in {3,5,7}) + caps
         *         --num-speculative-tokens 7 (halves staging rings & keeps GDP state_copies=2) +
         *         lossless --draft-coupling on + --draft-verify block (exact joint block verify
         *         over uniform between-step d_sel in {3,5,7}).
         *       * Strategy::ExpertTiered (e.g. 1x32GB, 1x16GB): stays fixed d=3 (block=4) +
         *         lossless --draft-coupling on + --draft-verify block (minimal staging, 0% reg).
         *       * Explicit --draft-depth adaptive (on either tier) still gets cap=7 (when
         *         --num-speculative-tokens is unset) and lossless --draft-verify block!
         * Strictly respects user --draft-depth / --num-speculative-tokens / --draft-coupling /
         * --draft-verify / incompatible drafting flags, --no-omni-defaults, --deterministic /
         * KLD / calib / capture, and couple_ops_ready. */
        const bool profile_auto_muse =
            profile && (profile->draft_policy == ModelDraftPolicy::MuseBlockVerify) &&
            (ctx.probe.draft_depth > 0);
        const bool profile_causal_depth =
            profile_auto_muse &&
            (profile->dflash2_causal_default_depth > 0) &&
            ctx.dflash2_is_causal &&
            (ctx.probe.draft_depth > profile->dflash2_causal_default_depth);

        /* Roll back any prior omni-auto drafting mutations so re-resolving on the same Config
         * (including across causal/non-causal or placement changes) is 100% idempotent. */
        auto rollback_omni_auto = [&](const char* flag, auto reset_fn) {
            if (auto it = cfg->given.find(flag);
                it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
                cfg->given.erase(it);
                reset_fn();
            }
        };
        rollback_omni_auto("--draft-depth", [&]() { cfg->draft_depth_adaptive = false; });
        rollback_omni_auto("--num-speculative-tokens", [&]() { cfg->n_spec = -1; });
        rollback_omni_auto("--draft-coupling", [&]() { cfg->draft_coupling = false; });
        rollback_omni_auto("--draft-verify", [&]() { cfg->draft_verify_block = false; });

        if (!profile_causal_depth) {
            /* Non-Qwen4 / non-causal DFlash2 model: keep stock fixed draft-depth. */
            ResolvedDefault e;
            e.key          = "draft-depth";
            e.base_value   = "fixed";
            e.value        = cfg->draft_depth_adaptive ? "adaptive" : "fixed";
            e.opt_out_hint = "--draft-depth fixed";
            if (user_depth && cfg->draft_depth_adaptive) {
                e.source            = DefaultSource::UserOverride;
                e.reason            = "explicitly enabled by user";
                e.changed_from_base = true;
            } else if (user_depth) {
                e.source            = DefaultSource::LegacyOptinIgnored;
                e.reason            = "matches base fixed default";
                e.changed_from_base = false;
            } else {
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "kept fixed (adaptive depth auto-policy verified for qwen4exp / causal DFlash2 only)";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }

        if (profile_auto_muse) {
            const std::string p_tag  = profile->profile_id + " DFlash2";
            const std::string p_name = profile->display_name + " DFlash2";

            const bool user_verify = has_user_flag(*cfg, "--draft-verify");

            /* Detect whether this deployment will use ExpertTiered / layer_offload (e.g. 1x32GB
             * or 1x16GB NemoChonk) vs all-VRAM (e.g. 2x32GB TP=2 or 1x96GB). */
            const int64_t eff_vram = effective_card_vram_bytes(ctx);
            const bool placement_is_tiered =
                (cfg->placement == "expert_tiered" || cfg->placement == "layer_offload");
            const bool placement_is_all_vram = (cfg->placement == "all_vram");
            constexpr int64_t kCausalTieredReserveBytes = 2LL << 30;
            bool weights_need_tiered = false;
            if (!placement_is_all_vram && ctx.static_weight_bytes_per_card >= 0 &&
                ctx.expert_weight_bytes_per_card > 0 && eff_vram > 0) {
                const __int128 total_w =
                    (__int128)ctx.static_weight_bytes_per_card +
                    (__int128)ctx.expert_weight_bytes_per_card;
                weights_need_tiered =
                    (total_w > ((__int128)eff_vram - (__int128)kCausalTieredReserveBytes));
            }
            const bool causal_needs_tiered = placement_is_tiered || weights_need_tiered;

            const bool arch_couple_supported =
                ctx.dflash2_arch_allows_couple &&
                (!profile || !profile->dflash2_couple_requires_causal || ctx.dflash2_is_causal);

            bool causal_ewma_applied = false;
            /* 0. Causal DFlash2 adaptive depth (all-VRAM: EWMA d in {3,5,7} capped at 7;
             *    ExpertTiered: fixed d=3) + num-speculative-tokens resolution. */
            if (profile_causal_depth) {
                const int causal_fixed_target = profile->dflash2_causal_default_depth;
                const int ewma_cap = std::min(7, ctx.probe.draft_depth);
                const bool mode_blocks_causal_ewma =
                    cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture ||
                    forced_spec_zero ||
                    cfg->spec_ngram > 0 ||
                    cfg->draft_suffix ||
                    cfg->grammar_jump_forward ||
                    cfg->draft_depth_load ||
                    cfg->draft_window != DraftWindow::Fixed ||
                    ctx.probe.tree_pays != 0 ||
                    !couple_ops_ready ||
                    !arch_couple_supported;
                const bool causal_ewma_policy_active =
                    !master_disabled && !causal_needs_tiered && !mode_blocks_causal_ewma;
                const bool user_blocks_causal_ewma =
                    user_depth ||
                    user_nspec_explicit ||
                    (user_coupling && !cfg->draft_coupling) ||
                    (user_verify && !cfg->draft_verify_block) ||
                    cfg->spec_online_estimator;
                const bool causal_ewma_auto_apply =
                    causal_ewma_policy_active && !user_blocks_causal_ewma;
                const bool user_matches_causal_ewma =
                    !user_nspec_explicit &&
                    !(user_coupling && !cfg->draft_coupling) &&
                    !(user_verify && !cfg->draft_verify_block) &&
                    !cfg->spec_online_estimator &&
                    user_depth && cfg->draft_depth_adaptive;

                if (causal_ewma_auto_apply) {
                    cfg->draft_depth_adaptive = true;
                    cfg->given["--draft-depth"] = "omni-auto (" + p_tag + ")";
                    causal_ewma_applied = true;
                }

                /* 0a. draft-depth entry for causal DFlash2 */
                {
                    ResolvedDefault e;
                    e.key          = "draft-depth";
                    e.base_value   = "fixed";
                    e.opt_out_hint = "--draft-depth 3";
                    if (user_depth && !cfg->draft_depth_adaptive) {
                        e.value             = "fixed";
                        e.source            = causal_ewma_policy_active ? DefaultSource::OptOut
                                                                        : DefaultSource::LegacyOptinIgnored;
                        e.reason            = causal_ewma_policy_active
                                                  ? ("explicitly opted out of " + p_name + " EWMA adaptive depth")
                                                  : "matches fixed draft depth";
                        e.changed_from_base = false;
                    } else if (user_depth && cfg->draft_depth_adaptive) {
                        e.value             = "adaptive";
                        e.source            = (causal_ewma_policy_active && user_matches_causal_ewma)
                                                  ? DefaultSource::LegacyOptinIgnored
                                                  : DefaultSource::UserOverride;
                        e.reason            = (causal_ewma_policy_active && user_matches_causal_ewma)
                                                  ? ("matches " + p_name + " EWMA adaptive depth (d in {3,5,7})")
                                                  : "explicitly enabled by user";
                        e.changed_from_base = true;
                    } else if (causal_ewma_auto_apply) {
                        e.value             = "adaptive";
                        e.source            = DefaultSource::AutoModel;
                        e.reason            = p_name + " online EWMA adaptive depth (d in {3,5,7}, 100% lossless; --draft-depth 3 overrides)";
                        e.changed_from_base = true;
                    } else if (master_disabled && !causal_needs_tiered && !mode_blocks_causal_ewma &&
                               !user_blocks_causal_ewma) {
                        e.value             = "fixed";
                        e.source            = DefaultSource::OptOut;
                        e.reason            = "reverted to fixed via --no-omni-defaults";
                        e.changed_from_base = false;
                    } else {
                        e.value             = "fixed";
                        e.source            = DefaultSource::BaseDefault;
                        e.reason            = causal_needs_tiered
                                                  ? "kept fixed d=3 on ExpertTiered (minimal staging + lossless block verify)"
                                                  : (!couple_ops_ready
                                                         ? "kept fixed (coupled DFlash2 ops unavailable on backend)"
                                                         : "kept fixed for current execution mode or explicit user flags");
                        e.changed_from_base = false;
                    }
                    out->entries.push_back(std::move(e));
                }

                /* 0b. num-speculative-tokens entry for causal DFlash2:
                 *     - When EWMA adaptive is active (auto or explicit --draft-depth adaptive
                 *       without explicit --num-speculative-tokens): cap at ewma_cap (7) to halve
                 *       draft staging rings and keep GDP state_copies=2.
                 *     - Otherwise (ExpertTiered or fixed depth): causal operating point d=3. */
                const bool use_ewma_cap = cfg->draft_depth_adaptive && !cfg->deterministic;
                const int causal_target = use_ewma_cap ? ewma_cap : causal_fixed_target;
                const std::string causal_target_s = std::to_string(causal_target);
                const bool mode_blocks_causal_depth =
                    cfg->deterministic || forced_spec_zero ||
                    cfg->spec_ngram > 0 ||
                    cfg->draft_window != DraftWindow::Fixed ||
                    ctx.probe.tree_pays != 0;
                const bool causal_depth_policy_active =
                    !master_disabled && !mode_blocks_causal_depth;
                const bool causal_depth_auto_apply =
                    causal_depth_policy_active && !user_nspec_explicit;

                ResolvedDefault e;
                e.key          = "num-speculative-tokens";
                e.base_value   = base_nspec;
                e.opt_out_hint = "--num-speculative-tokens " + base_nspec;
                if (forced_spec_zero) {
                    e.value             = "0";
                    e.source            = DefaultSource::BaseDefault;
                    e.reason            = "speculation disabled by execution mode (KLD/calib/capture/generator)";
                    e.changed_from_base = (e.value != e.base_value);
                } else if (user_nspec_explicit) {
                    e.value = std::to_string(cfg->n_spec);
                    if (cfg->n_spec == 0) {
                        e.source = DefaultSource::OptOut;
                        e.reason = "speculation explicitly disabled by user";
                    } else if (causal_depth_policy_active && cfg->n_spec == causal_target) {
                        e.source = DefaultSource::LegacyOptinIgnored;
                        e.reason = "matches " + p_name + " causal default depth (d=" + causal_target_s + ")";
                    } else if (causal_depth_policy_active && cfg->n_spec == base_depth) {
                        e.source = DefaultSource::OptOut;
                        e.reason = "explicitly opted out of " + p_name +
                                   " causal default depth (--num-speculative-tokens " + base_nspec + ")";
                    } else {
                        e.source = DefaultSource::UserOverride;
                        e.reason = "explicit user drafting depth";
                    }
                    e.changed_from_base = (e.value != e.base_value);
                } else if (causal_depth_auto_apply) {
                    cfg->n_spec = causal_target;
                    cfg->given["--num-speculative-tokens"] = "omni-auto (" + p_tag + ")";
                    e.value             = causal_target_s;
                    e.source            = DefaultSource::AutoModel;
                    e.reason            = use_ewma_cap
                                              ? (p_name + " causal EWMA ceiling (d=" + causal_target_s +
                                                 " for d in {3,5,7}, half staging & GDP state_copies=2; --num-speculative-tokens 15 overrides)")
                                              : (p_name + " causal operating point (d=" + causal_target_s +
                                                 ", block=" + std::to_string(causal_target + 1) +
                                                 "; --num-speculative-tokens 7|15 overrides)");
                    e.changed_from_base = (e.value != e.base_value);
                } else {
                    e.value             = cfg->n_spec < 0 ? base_nspec : std::to_string(cfg->n_spec);
                    e.source            = (master_disabled && !mode_blocks_causal_depth)
                                              ? DefaultSource::OptOut
                                              : DefaultSource::BaseDefault;
                    e.reason            = (e.source == DefaultSource::OptOut)
                                              ? "reverted to drafter operating point via --no-omni-defaults"
                                              : "drafter operating point (auto-depth inactive for current execution mode)";
                    e.changed_from_base = false;
                }
                out->entries.push_back(std::move(e));
            }

            const int eff_muse_n_spec =
                (cfg->n_spec >= 0) ? cfg->n_spec : ctx.probe.draft_depth;
            const bool muse_depth_supported =
                eff_muse_n_spec > 0 && eff_muse_n_spec <= (int)RAD_MTP_COUPLE_MAX_ROUNDS;
            /* Causal DFlash2 runs between-step CausalDflashEwma (uniform d in {3,5,7} chosen from
             * F_{t-1}), which is 100% mathematically exact with --draft-verify block! Non-causal
             * DFlash2 adaptive depth inspects current-step probabilities, so block verify stays
             * disabled whenever !ctx.dflash2_is_causal && draft_depth_adaptive. */
            const bool adaptive_blocks_block_verify =
                cfg->draft_depth_adaptive && (!ctx.dflash2_is_causal || cfg->draft_depth_load);
            const bool mode_blocks_block_verify =
                cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture ||
                forced_spec_zero || !muse_depth_supported ||
                cfg->spec_ngram > 0 ||
                cfg->draft_suffix ||
                cfg->grammar_jump_forward ||
                adaptive_blocks_block_verify ||
                cfg->draft_verify_traversal ||
                cfg->draft_window != DraftWindow::Fixed ||
                ctx.probe.tree_pays != 0 ||
                !couple_ops_ready ||
                !arch_couple_supported;
            const bool muse_policy_active = !master_disabled && !mode_blocks_block_verify;
            const bool muse_user_blocks =
                user_coupling || user_verify || cfg->spec_online_estimator ||
                (user_depth && adaptive_blocks_block_verify);
            const bool muse_auto_apply = muse_policy_active && !muse_user_blocks;
            const bool muse_user_matches_auto =
                !cfg->spec_online_estimator &&
                !(user_depth && adaptive_blocks_block_verify) &&
                !(user_coupling && !cfg->draft_coupling) &&
                user_verify && cfg->draft_verify_block;

            if (muse_auto_apply) {
                if (!cfg->draft_coupling) {
                    cfg->draft_coupling = true;
                    cfg->given["--draft-coupling"] = "omni-auto (" + p_tag + ")";
                }
                cfg->draft_verify_block = true;
                cfg->given["--draft-verify"] = "omni-auto (" + p_tag + ")";
            } else if (causal_ewma_applied && !cfg->draft_coupling && !user_coupling) {
                cfg->draft_coupling = true;
                cfg->given["--draft-coupling"] = "omni-auto (" + p_tag + ")";
            }

            /* 1. draft-coupling */
            {
                ResolvedDefault e;
                e.key          = "draft-coupling";
                e.base_value   = "off";
                e.opt_out_hint = "--draft-coupling off";
                if (user_coupling && !cfg->draft_coupling) {
                    e.value             = "off";
                    e.source            = muse_policy_active ? DefaultSource::OptOut
                                                             : DefaultSource::LegacyOptinIgnored;
                    e.reason            = muse_policy_active
                                              ? "explicitly disabled by user (--draft-coupling off)"
                                              : "matches base off default";
                    e.changed_from_base = false;
                } else if (user_coupling && cfg->draft_coupling) {
                    e.value             = "on";
                    e.source            = (muse_policy_active && muse_user_matches_auto)
                                              ? DefaultSource::LegacyOptinIgnored
                                              : DefaultSource::UserOverride;
                    e.reason            = (muse_policy_active && muse_user_matches_auto)
                                              ? ("matches " + p_name + " lossless coupled block-verify default")
                                              : "explicitly enabled by user";
                    e.changed_from_base = true;
                } else if (muse_auto_apply) {
                    e.value             = "on";
                    e.source            = DefaultSource::AutoModel;
                    e.reason            = p_name + " lossless coupled block verify";
                    e.changed_from_base = true;
                } else if (cfg->draft_coupling) {
                    e.value             = "on";
                    e.source            = (muse_policy_active && muse_user_matches_auto)
                                              ? DefaultSource::LegacyOptinIgnored
                                              : DefaultSource::UserOverride;
                    e.reason            = (muse_policy_active && muse_user_matches_auto)
                                              ? ("matches " + p_name + " lossless coupled block-verify default")
                                              : "implied by user --draft-verify / --draft-depth adaptive / --spec-online-estimator on";
                    e.changed_from_base = true;
                } else if (master_disabled && !mode_blocks_block_verify && !muse_user_blocks) {
                    e.value             = "off";
                    e.source            = DefaultSource::OptOut;
                    e.reason            = "reverted to off via --no-omni-defaults";
                    e.changed_from_base = false;
                } else {
                    e.value             = "off";
                    e.source            = DefaultSource::BaseDefault;
                    e.reason            = !arch_couple_supported
                                              ? (ctx.dflash2_is_causal
                                                     ? "inactive (DFlash2 variant declares no coupled MTP planes)"
                                                     : "inactive (non-causal DFlash2 architecture declares no coupled MTP planes)")
                                              : (!couple_ops_ready
                                                     ? "inactive (coupled DFlash2 ops unavailable on backend)"
                                                     : (user_verify
                                                            ? "kept off because user explicitly configured --draft-verify"
                                                            : "inactive for current execution mode"));
                    e.changed_from_base = false;
                }
                out->entries.push_back(std::move(e));
            }

            /* 2. draft-verify */
            {
                const std::string cur_verify =
                    cfg->draft_verify_block ? "block"
                                            : (cfg->draft_verify_traversal ? "traversal" : "token");
                ResolvedDefault e;
                e.key          = "draft-verify";
                e.base_value   = "token";
                e.opt_out_hint = "--draft-verify token";
                if (user_verify && cfg->draft_verify_block) {
                    e.value             = "block";
                    e.source            = (muse_policy_active && muse_user_matches_auto)
                                              ? DefaultSource::LegacyOptinIgnored
                                              : DefaultSource::UserOverride;
                    e.reason            = (muse_policy_active && muse_user_matches_auto)
                                              ? ("matches " + p_name + " lossless block-verify default")
                                              : "explicitly enabled by user";
                    e.changed_from_base = true;
                } else if (user_verify && cfg->draft_verify_traversal) {
                    e.value             = "traversal";
                    e.source            = DefaultSource::UserOverride;
                    e.reason            = "explicitly selected by user (--draft-verify traversal)";
                    e.changed_from_base = true;
                } else if (user_verify) {
                    e.value             = "token";
                    e.source            = muse_policy_active ? DefaultSource::OptOut
                                                             : DefaultSource::LegacyOptinIgnored;
                    e.reason            = muse_policy_active
                                              ? ("explicitly opted out of " + p_name + " block verify (--draft-verify token)")
                                              : "matches base token verify default";
                    e.changed_from_base = false;
                } else if (muse_auto_apply) {
                    e.value             = "block";
                    e.source            = DefaultSource::AutoModel;
                    e.reason            = p_name + " lossless block verification";
                    e.changed_from_base = true;
                } else if (master_disabled && !mode_blocks_block_verify && !muse_user_blocks) {
                    e.value             = "token";
                    e.source            = DefaultSource::OptOut;
                    e.reason            = "reverted to token via --no-omni-defaults";
                    e.changed_from_base = false;
                } else {
                    e.value             = cur_verify;
                    e.source            = DefaultSource::BaseDefault;
                    e.reason            = !arch_couple_supported
                                              ? (ctx.dflash2_is_causal
                                                     ? "kept token (DFlash2 variant declares no coupled MTP planes)"
                                                     : "kept token (non-causal DFlash2 architecture declares no coupled MTP planes)")
                                              : (!couple_ops_ready
                                                     ? "kept token (coupled DFlash2 ops unavailable on backend)"
                                                     : (user_coupling
                                                            ? "kept token because user explicitly configured --draft-coupling"
                                                            : "kept token for current execution mode"));
                    e.changed_from_base = (cur_verify != "token");
                }
                out->entries.push_back(std::move(e));
            }
        }
    }

    /* spec-verify-budget (remains strictly opt-in 0 unless explicitly set by user) */
    {
        ResolvedDefault e;
        e.key          = "spec-verify-budget";
        e.base_value   = "0";
        e.value        = std::to_string(cfg->spec_verify_budget);
        e.opt_out_hint = "--spec-verify-budget 0";
        const bool given = has_user_flag(*cfg, "--spec-verify-budget");
        if (given && cfg->spec_verify_budget > 0) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicitly enabled by user";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches default (0 / off)";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "opt-in verify budget (default 0 / off)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }
}

/* ---- Wave-2 Rule: Per-Model Official Sampling Defaults (Tier 3) ----
 * Effective 4-tier per-request sampling precedence:
 *   1. API Request Parameter (JSON "temperature": 0.0, etc. -- applied in server/oai.cpp)
 *   2. Explicit Server Config (--temp/--top-p/--top-k/--presence-penalty, --generation-config,
 *      sidecar, or container generation.* metadata)
 *   3. Omni Per-Model Recommended Default (profile->sampling when !master_disabled)
 *   4. Engine Base Default (SamplingParams{}: T=1, top_p=1, top_k=0, presence_penalty=0) */
void resolve_model_sampling(const ModelDefaultProfile* profile,
                            const AutoPolicyContext& ctx,
                            bool master_disabled,
                            const Config& cfg,
                            ResolvedDefaults* out) {
    const bool origin_is_user_file =
        (ctx.file_sampling_origin == "generation-config" || ctx.file_sampling_origin == "sidecar");
    const SamplingParams eff =
        resolve_profile_sampling(profile, !master_disabled, ctx.file_sampling, cfg,
                                 nullptr, origin_is_user_file);
    out->model_profile.effective_sampling = eff;

    const SamplingParams base{};
    const std::string origin_label = ctx.file_sampling_origin.empty()
                                         ? std::string("container metadata")
                                         : ctx.file_sampling_origin;
    const std::string prof_reason =
        (profile && !profile->sampling_evidence.empty())
            ? profile->sampling_evidence
            : (profile ? ("model profile '" + profile->profile_id + "'") : std::string("model profile"));

    auto record_float = [&](const char* key, const char* flag, const char* opt_out_base,
                            float served, float base_val,
                            bool cli_set, bool file_set,
                            bool has_prof, float prof_v) {
        ResolvedDefault e;
        e.key          = key;
        e.base_value   = format_float_short(base_val);
        e.value        = format_float_short(served);
        e.opt_out_hint = opt_out_base;
        e.changed_from_base = !near_f(served, base_val);

        if (cli_set) {
            if (!master_disabled && has_prof && !file_set && near_f(served, prof_v)) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches model-profile recommended default (" + prof_reason + ")";
            } else if (!master_disabled && has_prof && !file_set &&
                       near_f(served, base_val) && !near_f(prof_v, base_val)) {
                e.source = DefaultSource::OptOut;
                e.reason = std::string("explicitly reset to base default via ") + flag;
            } else if ((!has_prof || master_disabled) && !file_set && near_f(served, base_val)) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches engine base default";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = std::string("explicit server config (") + flag + ")";
            }
        } else if (file_set) {
            e.source = origin_is_user_file ? DefaultSource::UserOverride : DefaultSource::AutoModel;
            e.reason = "from " + origin_label;
        } else if (!master_disabled && has_prof) {
            e.source = DefaultSource::AutoModel;
            e.reason = prof_reason;
        } else if (master_disabled && has_prof && !near_f(prof_v, base_val)) {
            e.source = DefaultSource::OptOut;
            e.reason = "reverted to engine base default via --no-omni-defaults";
        } else {
            e.source = DefaultSource::BaseDefault;
            e.reason = "engine base sampling default";
        }
        out->entries.push_back(std::move(e));
    };

    auto record_int = [&](const char* key, const char* flag, const char* opt_out_base,
                          int served, int base_val,
                          bool cli_set, bool file_set,
                          bool has_prof, int prof_v) {
        ResolvedDefault e;
        e.key          = key;
        e.base_value   = std::to_string(base_val);
        e.value        = std::to_string(served);
        e.opt_out_hint = opt_out_base;
        e.changed_from_base = (served != base_val);

        if (cli_set) {
            if (!master_disabled && has_prof && !file_set && served == prof_v) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches model-profile recommended default (" + prof_reason + ")";
            } else if (!master_disabled && has_prof && !file_set &&
                       served == base_val && prof_v != base_val) {
                e.source = DefaultSource::OptOut;
                e.reason = std::string("explicitly reset to base default via ") + flag;
            } else if ((!has_prof || master_disabled) && !file_set && served == base_val) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches engine base default";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = std::string("explicit server config (") + flag + ")";
            }
        } else if (file_set) {
            e.source = origin_is_user_file ? DefaultSource::UserOverride : DefaultSource::AutoModel;
            e.reason = "from " + origin_label;
        } else if (!master_disabled && has_prof) {
            e.source = DefaultSource::AutoModel;
            e.reason = prof_reason;
        } else if (master_disabled && has_prof && prof_v != base_val) {
            e.source = DefaultSource::OptOut;
            e.reason = "reverted to engine base default via --no-omni-defaults";
        } else {
            e.source = DefaultSource::BaseDefault;
            e.reason = "engine base sampling default";
        }
        out->entries.push_back(std::move(e));
    };

    const ModelSamplingDefaults empty_s{};
    const ModelSamplingDefaults& ps = profile ? profile->sampling : empty_s;
    const bool use_explicit_file = origin_is_user_file && ctx.file_sampling.any();
    const bool use_profile = !master_disabled && profile && profile->sampling.any() && !use_explicit_file;
    const bool file_effective = ctx.file_sampling.any() && !use_profile;
    const bool has_ptemp = !use_explicit_file && ps.temperature.has_value();
    const bool has_ptopp = !use_explicit_file && ps.top_p.has_value();
    const bool has_ptopk = !use_explicit_file && ps.top_k.has_value();
    const bool has_pminp = !use_explicit_file && ps.min_p.has_value();

    record_float("default-temperature", "--temp", "--temp 1",
                 eff.temp, base.temp,
                 cfg.sample_temp >= 0.0f, file_effective && ctx.file_sampling.temp >= 0.0f,
                 has_ptemp, has_ptemp ? *ps.temperature : 0.0f);
    record_float("default-top-p", "--top-p", "--top-p 1",
                 eff.top_p, base.top_p,
                 cfg.sample_top_p >= 0.0f, file_effective && ctx.file_sampling.top_p >= 0.0f,
                 has_ptopp, has_ptopp ? *ps.top_p : 0.0f);
    record_int("default-top-k", "--top-k", "--top-k 0",
               eff.top_k, base.top_k,
               cfg.sample_top_k >= 0, file_effective && ctx.file_sampling.top_k >= 0,
               has_ptopk, has_ptopk ? *ps.top_k : 0);
    if (has_pminp || (file_effective && ctx.file_sampling.min_p >= 0.0f) || cfg.sample_min_p >= 0.0f) {
        record_float("default-min-p", "--min-p", "--min-p 0",
                     eff.min_p, base.min_p,
                     cfg.sample_min_p >= 0.0f, file_effective && ctx.file_sampling.min_p >= 0.0f,
                     has_pminp, has_pminp ? *ps.min_p : 0.0f);
    }
    if ((!use_explicit_file && ps.presence_penalty.has_value()) || cfg.sample_pres_penalty.has_value()) {
        const bool has_pp = !use_explicit_file && ps.presence_penalty.has_value();
        record_float("default-presence-penalty", "--presence-penalty", "--presence-penalty 0",
                     eff.pres_penalty, base.pres_penalty,
                     cfg.sample_pres_penalty.has_value(), false,
                     has_pp, has_pp ? *ps.presence_penalty : 0.0f);
    }
}

/* ---- Lossless Hardware / Kernel Env Defaults & Auto-Gates (Read-Only Reflection) ----
 * Every env check below mirrors its real kernel/runtime consumer 1:1 (exact "0", exact "1",
 * atoi != 0, logical-AND for WREAD + WRITE_READ) and strictly gates `"on"` on real backend/model
 * eligibility so no feature is ever reported ON where it cannot execute (even when a process-wide
 * env var is exported for another model in a multi-model fleet). */
void resolve_kernel_and_hw_defaults(const ModelDefaultProfile* profile,
                                    const AutoPolicyContext& ctx,
                                    const Config& cfg,
                                    bool cvec_capture,
                                    const EnvLookup& env_fn,
                                    ResolvedDefaults* out) {
    const int eff_spec = (cfg.kld() || cfg.calib() || cvec_capture)
                             ? 0
                             : (cfg.n_spec >= 0 ? cfg.n_spec
                                                : (ctx.probe.draft_depth > 0 ? ctx.probe.draft_depth : 0));
    const bool backend_is_aql  = (ctx.device_backend == "aql");
    const bool backend_is_cuda = (ctx.device_backend == "cuda");
    const bool is_rdna4        = is_rdna4_arch(ctx.gpu_arch);
    const bool is_bw_sm90      = backend_is_cuda && is_sm90_plus(ctx.gpu_arch);
    const bool has_drafter     = ctx.has_dflash2 || (ctx.probe.draft_depth > 0);
    const bool df2_active      = ctx.has_dflash2 && eff_spec > 0 && cfg.spec_ngram == 0 &&
                                 !cfg.kld() && !cfg.calib() && !cvec_capture;

    /* 1. AQL Chained Launches (core/device/dispatch.cpp:1006: exact "0" disables) */
    bool aql_chain_active = false;
    {
        const char* raw = get_env_raw(env_fn, "RADIANCE_AQL_CHAIN");
        const bool env_off = env_is_exact_zero(raw);
        const bool pays = (ctx.probe.chain_pays == RAD_CHAIN_ALWAYS) ||
                          (eff_spec > 0 && ctx.probe.chain_pays != RAD_CHAIN_NONE);

        ResolvedDefault e;
        e.key          = "aql-chain";
        e.base_value   = (pays && backend_is_aql) ? "on" : "off";
        e.opt_out_hint = "RADIANCE_AQL_CHAIN=0";
        if (env_off) {
            e.value             = "off";
            e.source            = (pays && backend_is_aql) ? DefaultSource::OptOut
                                                           : DefaultSource::LegacyOptinIgnored;
            e.reason            = "disabled via RADIANCE_AQL_CHAIN=0";
            e.changed_from_base = (e.base_value != "off");
        } else if (pays && backend_is_aql) {
            aql_chain_active    = true;
            e.value             = "on";
            e.source            = env_is_exact_one(raw) ? DefaultSource::LegacyOptinIgnored
                                                        : DefaultSource::AutoHw;
            e.reason            = "AQL chained launches where architecture plugin measured a gain";
            e.changed_from_base = false;
        } else {
            e.value             = "off";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = backend_is_aql ? "model plugin did not mark chain_pays active"
                                                 : "device backend does not use AQL chaining";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 2. AQL Host Epoch (core/device/aql.cpp:1752: exact "0" disables; AQL backend only) */
    record_gated_exact_zero_default_on(
        "aql-host-epoch", "RADIANCE_AQL_HOST_EPOCH", "RADIANCE_AQL_HOST_EPOCH=0",
        "skips redundant host epoch bump on AQL queues (-10..-16 us/step, bit-exact)",
        "inactive (device backend is not AQL)",
        backend_is_aql, env_fn, out);

    /* 3. Coalesced Ctx::play_pass (core/runtime/ctx.cpp:1388: exact "0" disables; all backends) */
    record_gated_exact_zero_default_on(
        "ctx-coalesce", "RADIANCE_CTX_COALESCE", "RADIANCE_CTX_COALESCE=0",
        "coalesced Ctx::play_pass replay (-7 us/step, bit-exact)",
        "inactive",
        /*eligible=*/true, env_fn, out);

    /* 4. Steady-decode tier throttle (core/engine.cpp:1425: !e || std::atoi(e) != 0) */
    {
        const char* raw = get_env_raw(env_fn, "RADIANCE_TIER_THROTTLE");
        const bool on = (!raw || std::atoi(raw) != 0);
        ResolvedDefault e;
        e.key          = "tier-throttle";
        e.base_value   = "on";
        e.opt_out_hint = "RADIANCE_TIER_THROTTLE=0";
        if (!on) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.changed_from_base = true;
            e.reason            = "disabled via RADIANCE_TIER_THROTTLE (atoi == 0)";
        } else if (raw != nullptr) {
            e.value             = "on";
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.changed_from_base = false;
            e.reason            = "every-2-step steady-decode heat balance (-13..-15 us/step, bit-exact)";
        } else {
            e.value             = "on";
            e.source            = DefaultSource::DefaultOn;
            e.changed_from_base = false;
            e.reason            = "every-2-step steady-decode heat balance (-13..-15 us/step, bit-exact)";
        }
        out->entries.push_back(std::move(e));
    }

    /* 5. Chained spechub kernels (plugin/spechub/exports.cpp:12,56: declared ONLY under
     * --draft-coupling on with an active drafter, active speculation, and AQL chaining) */
    const bool spechub_eligible = backend_is_aql && aql_chain_active && ctx.has_spechub_device &&
                                  cfg.draft_coupling && has_drafter && eff_spec > 0 &&
                                  cfg.spec_ngram == 0;
    record_gated_exact_zero_default_on(
        "spechub-chain", "RADIANCE_SPECHUB_CHAIN", "RADIANCE_SPECHUB_CHAIN=0",
        "chained spechub coupling/verify ops on AQL (bit-exact)",
        "inactive (requires AQL chaining, device spechub plugin, active speculation, and --draft-coupling on)",
        spechub_eligible, env_fn, out);

    /* 6. RDNA4 2-tile IQR MoE decode (libr4d/r4d_moe_iqr.hip:845: requires RDNA4+AQL and an
     * IQR-trellis MoE model with moe_gemm_iqr kernel loaded) */
    const bool moe_iqr_eligible = is_rdna4 && backend_is_aql && ctx.has_moe_iqr_kernel;
    record_gated_exact_zero_default_on(
        "moe-iqr-rtb2", "RADIANCE_MOE_IQR_RTB2", "RADIANCE_MOE_IQR_RTB2=0",
        "2-tile moe_iqr decode on RDNA4 IQR MoE model (-15 us/step, bit-exact)",
        "inactive (requires RDNA4+AQL and IQR-trellis MoE weights)",
        moe_iqr_eligible, env_fn, out);

    /* 7. DFlash2 fused activation quant (arch/common/rad_block_dflash2.h:1027: requires active
     * rotated-int8/IQR DFlash2 drafter + gated_had_quant_i8g device kernel) */
    const bool df2_act_q_eligible = df2_active && ctx.has_dflash2_act_i8;
    record_gated_exact_zero_default_on(
        "df2-act-q", "RADIANCE_DF2_ACT_Q", "RADIANCE_DF2_ACT_Q=0",
        "fused gated_had_quant_i8g in rotated-int8/IQR DFlash2 (-32..-40 us/step, 0 B VRAM, bit-exact)",
        "inactive (requires active rotated-int8/IQR DFlash2 drafter and gated_had_quant_i8g kernel)",
        df2_act_q_eligible, env_fn, out);

    /* 8. DFlash2 layer replication topology gate (arch/qwen4exp_fp8/qwen4exp_fp8.cpp:394:
     * exact "1" enables; read ONLY by qwen4exp_fp8 when DFlash2 is active and TP > 1) */
    {
        const bool df2_repl_eligible = df2_active && ctx.model_arch == "qwen4exp" && ctx.tp > 1;
        const char* raw = get_env_raw(env_fn, "RADIANCE_DF2_REPL");
        if (df2_repl_eligible || raw != nullptr) {
            ResolvedDefault e;
            e.key          = "df2-repl";
            e.base_value   = "off";
            e.opt_out_hint = "RADIANCE_DF2_REPL=1";
            if (!df2_repl_eligible) {
                e.value             = "off";
                e.source            = env_is_exact_zero(raw) ? DefaultSource::LegacyOptinIgnored
                                                             : DefaultSource::BaseDefault;
                e.reason            = "inactive (only applies to active qwen4exp DFlash2 at TP > 1)";
                e.changed_from_base = false;
            } else if (env_is_exact_one(raw)) {
                e.value             = "on";
                e.source            = DefaultSource::UserOverride;
                e.reason            = "explicitly enabled via RADIANCE_DF2_REPL=1 (replicates DFlash2 layers across TP)";
                e.changed_from_base = true;
            } else if (env_is_exact_zero(raw)) {
                e.value             = "off";
                e.source            = DefaultSource::LegacyOptinIgnored;
                e.reason            = "matches sharded DFlash2 default on TP<=2 (-1.6% step, -110 MiB/card vs replicated)";
                e.changed_from_base = false;
            } else {
                e.value             = "off";
                e.source            = DefaultSource::AutoHw;
                e.reason            = ctx.tp <= 2
                                          ? "sharded DFlash2 beats replicated on TP<=2 (-1.6% step, -110 MiB/card)"
                                          : "sharded DFlash2 default (RADIANCE_DF2_REPL=1 opts in)";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }
    }

    /* 9. HyperConn gates (HC_TA24 & HC_WREAD)
     * RADIANCE_HC_QUANT_E4M3 (rad_block_hc.h:286) enables ONLY on exact "1" for BF16 HC models. */
    const bool hc_quant_on = ctx.has_hc && (ctx.hc_dtype == HcDtype::Bf16) &&
                             env_is_exact_one(get_env_raw(env_fn, "RADIANCE_HC_QUANT_E4M3"));
    const bool eff_e4m3_hc = (ctx.hc_dtype == HcDtype::E4m3) || hc_quant_on;
    const bool eff_bf16_hc = (ctx.hc_dtype == HcDtype::Bf16) && !hc_quant_on;

    /* RADIANCE_HC_TA24 (libr4d/r4d_hc_bf16.hip:7250):
     *   if (!e || !e[0]) -> auto (f8 ? 1 : 0);
     *   else             -> (e[0] == '0' && !e[1]) ? 0 : 1; */
    const char* ta24_raw = get_env_raw(env_fn, "RADIANCE_HC_TA24");
    const bool ta24_env_set = (ta24_raw && ta24_raw[0] != '\0');
    const bool ta24_eligible = ctx.has_hc && ctx.hc_dtype != HcDtype::Unknown &&
                               is_rdna4 && backend_is_aql;
    if (ta24_eligible || ta24_env_set) {
        const bool auto_ta24 = eff_e4m3_hc;
        ResolvedDefault e;
        e.key          = "hc-ta24";
        e.base_value   = (ta24_eligible && auto_ta24) ? "on" : "off";
        e.opt_out_hint = (ta24_eligible && auto_ta24) ? "RADIANCE_HC_TA24=0" : "RADIANCE_HC_TA24=1";
        if (!ta24_eligible) {
            e.value             = "off";
            e.source            = env_is_exact_zero(ta24_raw) ? DefaultSource::LegacyOptinIgnored
                                                              : DefaultSource::BaseDefault;
            e.reason            = "inactive (requires RDNA4+AQL and multi-stream HyperConn model with known HC dtype)";
            e.changed_from_base = false;
        } else if (ta24_env_set) {
            const bool forced_on = !env_is_exact_zero(ta24_raw);
            if (!forced_on) {
                e.value             = "off";
                e.source            = auto_ta24 ? DefaultSource::OptOut
                                                : DefaultSource::LegacyOptinIgnored;
                e.reason            = auto_ta24 ? "disabled via RADIANCE_HC_TA24=0"
                                                : "matches BF16 HC auto-gate (ta=16 avoids -0.78% c=1 regression)";
                e.changed_from_base = auto_ta24;
            } else {
                e.value             = "on";
                e.source            = auto_ta24 ? DefaultSource::LegacyOptinIgnored
                                                : DefaultSource::UserOverride;
                e.reason            = auto_ta24 ? "matches E4M3 HC auto-gate (ta=24)"
                                                : "forced ta=24 on BF16 HC via RADIANCE_HC_TA24";
                e.changed_from_base = !auto_ta24;
            }
        } else {
            e.value             = auto_ta24 ? "on" : "off";
            e.source            = DefaultSource::AutoModel;
            e.reason            = eff_bf16_hc
                                      ? "BF16 HC uses ta=16 (avoids -0.78% c=1 regression on RDNA4)"
                                      : "E4M3 HC uses ta=24";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* RADIANCE_HC_WREAD / RADIANCE_HC_WRITE_READ (arch/common/rad_block_hc.h:434-438,
     * arch/qwen4exp_fp8/qwen4exp_fp8.cpp:2273-2285):
     * Runs ONLY when mix_e4m3 is active, hc_write_read kernel is available, not in calibration,
     * and AR-write (ar_hc_write at TP=2 or ar_hc_write_4rank at exact TP=4) does NOT preempt the
     * non-AR defer path. Disabled if EITHER RADIANCE_HC_WREAD=="0" OR
     * RADIANCE_HC_WRITE_READ=="0" (logical AND). */
    const char* wr1 = get_env_raw(env_fn, "RADIANCE_HC_WREAD");
    const char* wr2 = get_env_raw(env_fn, "RADIANCE_HC_WRITE_READ");
    const bool wr_env_set = (wr1 && wr1[0] != '\0') || (wr2 && wr2[0] != '\0');
    const bool ar_preempts_wread = (ctx.tp == 2) || (ctx.tp == 4 && cfg.tp_wire_exact);
    const bool wr_eligible = ctx.has_hc && eff_e4m3_hc && ctx.has_hc_wread_kernel &&
                             is_rdna4 && backend_is_aql && !ar_preempts_wread && !cfg.calib();
    if (wr_eligible || wr_env_set) {
        const bool wr_env_off = env_is_exact_zero(wr1) || env_is_exact_zero(wr2);
        const bool wr_env_one = env_is_exact_one(wr1) || env_is_exact_one(wr2);
        ResolvedDefault e;
        e.key          = "hc-wread";
        e.base_value   = wr_eligible ? "on" : "off";
        e.opt_out_hint = "RADIANCE_HC_WREAD=0";
        if (!wr_eligible) {
            e.value             = "off";
            e.source            = wr_env_off ? DefaultSource::LegacyOptinIgnored
                                             : DefaultSource::BaseDefault;
            e.reason            = ar_preempts_wread
                                      ? "inactive (preempted by fused ar_hc_write on TP=2 / exact TP=4)"
                                      : "inactive (requires E4M3 HC mixing weights, RDNA4 hc_write_read kernel, and non-calib mode)";
            e.changed_from_base = false;
        } else if (wr_env_off) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "disabled via RADIANCE_HC_WREAD=0 / RADIANCE_HC_WRITE_READ=0";
            e.changed_from_base = true;
        } else if (wr_env_one) {
            e.value             = "on";
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "fused E4M3 hc_write+hc_read where non-AR defer path applies (CAST/HATS wflush safe)";
            e.changed_from_base = false;
        } else {
            e.value             = "on";
            e.source            = DefaultSource::DefaultOn;
            e.reason            = "fused E4M3 hc_write+hc_read where non-AR defer path applies (CAST/HATS wflush safe)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 10. Phase 4e Lossless BF16-HC WMMA & Graph Fusions (RDNA4 + AQL / qwen4exp)
     * All 6 verified 0.000000 True-BF16 KL drift, 0 VGPR spills, +14.6..+21.4% c=1 on 2x R9700. */
    /* 10a. RADIANCE_BF16_HC_MODE (libr4d/r4d_hc_bf16.hip:7380-7390):
     * unset/empty -> wmma (unless RADIANCE_HC_G=0 disables WMMA Form G/S -> scalar),
     * 0|off -> off, 1|scalar|asis -> scalar. */
    const char* hc_g_raw = get_env_raw(env_fn, "RADIANCE_HC_G");
    const bool hc_g_off = env_is_exact_zero(hc_g_raw);
    const char* bf16_mode_raw = get_env_raw(env_fn, "RADIANCE_BF16_HC_MODE");
    const bool bf16_mode_env_set = (bf16_mode_raw && bf16_mode_raw[0] != '\0');
    const bool bf16_mode_is_off =
        bf16_mode_env_set && (!std::strcmp(bf16_mode_raw, "0") || !std::strcmp(bf16_mode_raw, "off"));
    const bool bf16_mode_is_scalar =
        bf16_mode_env_set && (!std::strcmp(bf16_mode_raw, "1") ||
                              !std::strcmp(bf16_mode_raw, "scalar") ||
                              !std::strcmp(bf16_mode_raw, "asis"));
    const bool bf16_hc_eligible = ctx.has_hc && eff_bf16_hc && is_rdna4 && backend_is_aql;
    if (bf16_hc_eligible || bf16_mode_env_set) {
        ResolvedDefault e;
        e.key          = "bf16-hc-mode";
        e.base_value   = bf16_hc_eligible ? "wmma" : "off";
        e.opt_out_hint = "RADIANCE_BF16_HC_MODE=off";
        if (!bf16_hc_eligible) {
            e.value             = "off";
            e.source            = bf16_mode_is_off ? DefaultSource::LegacyOptinIgnored
                                                   : DefaultSource::BaseDefault;
            e.reason            = "inactive (requires RDNA4+AQL and lossless BF16 HyperConn weights)";
            e.changed_from_base = false;
        } else if (bf16_mode_is_off) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "disabled via RADIANCE_BF16_HC_MODE=off";
            e.changed_from_base = true;
        } else if (bf16_mode_is_scalar) {
            e.value             = "scalar";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "forced scalar BF16-HC path via RADIANCE_BF16_HC_MODE=scalar";
            e.changed_from_base = true;
        } else if (hc_g_off) {
            e.value             = "scalar";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "RADIANCE_HC_G=0 disables BF16 WMMA Form G/S (falls back to scalar BF16-HC)";
            e.changed_from_base = true;
        } else if (bf16_mode_env_set) {
            e.value             = "wmma";
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "chained lossless BF16-HC WMMA Form G/S + Kernel B3 (+14.6..+21.4% c=1, 0.000000 KL)";
            e.changed_from_base = false;
        } else {
            e.value             = "wmma";
            e.source            = DefaultSource::DefaultOn;
            e.reason            = "chained lossless BF16-HC WMMA Form G/S + Kernel B3 (+14.6..+21.4% c=1, 0.000000 KL)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 10b. RADIANCE_BF16_HC_WREAD + RADIANCE_HC_WREAD_FORMG (rad_block_hc.h:442, r4d_hc_bf16.hip:7391-7452):
     * Mirrors kernel routing 1:1:
     *   - RADIANCE_HC_WREAD=0 | RADIANCE_HC_WRITE_READ=0 | RADIANCE_BF16_HC_WREAD=0 |
     *     RADIANCE_BF16_HC_MODE=0|off -> "off" (declare_wread skipped)
     *   - RADIANCE_HC_WREAD_FORMG=0 | RADIANCE_BF16_HC_MODE=scalar | RADIANCE_HC_G=0 ->
     *     "scalar-rows<=8" (no WMMA write-read; rows<=8 scalar hc_read_aw_kernel, rows>=9 unfused)
     *   - RADIANCE_HC_WREAD_FORMG=<non-0> -> "rows 1..16" (WMMA Form G-WR + Form S-WR)
     *   - default (auto) -> "rows>8" (WMMA Form S-WR for rows 9..16; rows<=8 uses hot-L2 chained
     *     hc_write_kernel + Form G WMMA) */
    const char* bf16_wr_raw = get_env_raw(env_fn, "RADIANCE_BF16_HC_WREAD");
    const char* formg_raw   = get_env_raw(env_fn, "RADIANCE_HC_WREAD_FORMG");
    const bool bf16_wr_env_set = (bf16_wr_raw && bf16_wr_raw[0] != '\0');
    const bool formg_env_set   = (formg_raw && formg_raw[0] != '\0');
    const bool formg_off       = formg_env_set && env_is_exact_zero(formg_raw);
    const bool formg_forced_on = formg_env_set && !formg_off;
    const bool bf16_wr_eligible = bf16_hc_eligible && ctx.has_hc_wread_kernel &&
                                  !ar_preempts_wread && !cfg.calib();
    if (bf16_wr_eligible || bf16_wr_env_set) {
        const bool bf16_wr_off = env_is_exact_zero(wr1) || env_is_exact_zero(wr2) ||
                                 env_is_exact_zero(bf16_wr_raw) || bf16_mode_is_off;
        const bool bf16_wr_one = env_is_exact_one(bf16_wr_raw);
        ResolvedDefault e;
        e.key          = "bf16-hc-wread";
        e.base_value   = bf16_wr_eligible ? "rows>8" : "off";
        e.opt_out_hint = "RADIANCE_BF16_HC_WREAD=0";
        if (!bf16_wr_eligible) {
            e.value             = "off";
            e.source            = env_is_exact_zero(bf16_wr_raw) ? DefaultSource::LegacyOptinIgnored
                                                                 : DefaultSource::BaseDefault;
            e.reason            = ar_preempts_wread
                                      ? "inactive (preempted by fused ar_hc_write on TP=2 / exact TP=4)"
                                      : "inactive (requires RDNA4+AQL, BF16 HC weights, hc_write_read kernel, and non-calib mode)";
            e.changed_from_base = false;
        } else if (bf16_wr_off) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "disabled via RADIANCE_BF16_HC_WREAD=0 / RADIANCE_HC_WREAD=0 / RADIANCE_BF16_HC_MODE=off";
            e.changed_from_base = true;
        } else if (bf16_mode_is_scalar || hc_g_off || formg_off) {
            e.value             = "scalar-rows<=8";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "WMMA write-read disabled (RADIANCE_HC_WREAD_FORMG=0 / scalar mode / RADIANCE_HC_G=0); rows<=8 scalar hc_read_aw_kernel, rows>=9 unfused";
            e.changed_from_base = true;
        } else if (formg_forced_on) {
            e.value             = "rows 1..16";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "BF16 Form G-WR + Form S-WR forced for rows 1..16 via RADIANCE_HC_WREAD_FORMG";
            e.changed_from_base = true;
        } else if (bf16_wr_one) {
            e.value             = "rows>8";
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "BF16 Form S-WR for rows>8 (+4.7..+14% TP=1 c=4; rows<=8 uses hot-L2 hc_write + Form G WMMA)";
            e.changed_from_base = false;
        } else {
            e.value             = "rows>8";
            e.source            = DefaultSource::DefaultOn;
            e.reason            = "BF16 Form S-WR for rows>8 (+4.7..+14% TP=1 c=4; rows<=8 uses hot-L2 hc_write + Form G WMMA)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 10c. RADIANCE_GEMM_MULTI (rad_block_attn_gated_q.h:461 & rad_block_dflash2.h:962) */
    const bool gemm_multi_eligible = ctx.has_gemm_multi_kernel && backend_is_aql;
    record_gated_exact_zero_default_on(
        "gemm-multi", "RADIANCE_GEMM_MULTI", "RADIANCE_GEMM_MULTI=0",
        "chained gemm_nt_q_multi (M<=16) in QSA & DFlash2 (saves 35 launches/step, bit-exact)",
        "inactive (requires AQL backend and gemm_nt_q_multi kernel)",
        gemm_multi_eligible, env_fn, out);

    /* 10d. RADIANCE_DFLASH_CONV_FUSED (rad_block_dflash2.h:1358) */
    const bool dflash_conv_eligible = df2_active && ctx.has_dflash_conv_fused && backend_is_aql;
    record_gated_exact_zero_default_on(
        "dflash-conv-fused", "RADIANCE_DFLASH_CONV_FUSED", "RADIANCE_DFLASH_CONV_FUSED=0",
        "fused dflash_conv_had_quant_i8g + vectorized dflash_conv_add_rmsnorm (bit-exact)",
        "inactive (requires active DFlash2 drafter, AQL backend, and fused dflash_conv kernels)",
        dflash_conv_eligible, env_fn, out);

    /* 10e. RADIANCE_TAIL_IDENTITY (arch/qwen4exp_fp8/qwen4exp_fp8.cpp:334) */
    const bool tail_ident_eligible = (ctx.model_arch == "qwen4exp");
    record_gated_exact_zero_default_on(
        "tail-identity", "RADIANCE_TAIL_IDENTITY", "RADIANCE_TAIL_IDENTITY=0",
        "out_ids_identity gather_rows bypass + sparse output_hc (-4.0% 8K prefill TTFT, bit-exact)",
        "inactive (only applies to qwen4exp architecture)",
        tail_ident_eligible, env_fn, out);

    /* 10f. RADIANCE_QSA_FUSED_TAIL (arch/common/rad_qsa.h:122) */
    const bool qsa_tail_eligible = ctx.has_qsa_fused_tail && (ctx.model_arch == "qwen4exp") && backend_is_aql;
    record_gated_exact_zero_default_on(
        "qsa-fused-tail", "RADIANCE_QSA_FUSED_TAIL", "RADIANCE_QSA_FUSED_TAIL=0",
        "guarded chained qsa_work_bkey_tail with ckpt_cut fallback (+2.3% c=1 / +13.7% c=4 4K QSA, bit-exact)",
        "inactive (requires qwen4exp, AQL backend, and qsa_work_bkey_tail kernel)",
        qsa_tail_eligible, env_fn, out);

    /* 11. Wave-2 Blackwell sm_90+ & Zero-Sync GPU Multilingual Guard Read-Only Introspection */
    /* 11a. RADIANCE_BW_PDL (libbw/bw_pdl_logic.h: default ON ONLY when CUDA sm_90+ AND a
     * PDL-capable libbw plugin is loaded on the device; case-insensitive bool parser). */
    {
        const char* raw = get_env_raw(env_fn, "RADIANCE_BW_PDL");
        const bool env_set = (raw && raw[0] != '\0');
        const bool pdl_eligible = is_bw_sm90 && ctx.has_bw_pdl_kernel;
        if (pdl_eligible || env_set) {
            const bool parsed = parse_bw_env_bool(raw, true);
            ResolvedDefault e;
            e.key          = "bw-pdl";
            e.base_value   = pdl_eligible ? "on" : "off";
            e.opt_out_hint = "RADIANCE_BW_PDL=0";
            if (!pdl_eligible) {
                e.value             = "off";
                e.source            = bw_env_is_explicit_false(raw) ? DefaultSource::LegacyOptinIgnored
                                                                    : DefaultSource::BaseDefault;
                e.reason            = !is_bw_sm90
                                          ? "inactive (requires CUDA backend on sm_90+ Hopper/Blackwell)"
                                          : "inactive (PDL-capable libbw kernel plugin not loaded on this device)";
                e.changed_from_base = false;
            } else if (!parsed) {
                e.value             = "off";
                e.source            = DefaultSource::OptOut;
                e.reason            = "disabled via RADIANCE_BW_PDL=0";
                e.changed_from_base = true;
            } else if (bw_env_is_explicit_true(raw)) {
                e.value             = "on";
                e.source            = DefaultSource::LegacyOptinIgnored;
                e.reason            = "Programmatic Dependent Launch (PDL) on CUDA sm_90+ (bit-exact)";
                e.changed_from_base = false;
            } else {
                e.value             = "on";
                e.source            = DefaultSource::DefaultOn;
                e.reason            = "Programmatic Dependent Launch (PDL) on CUDA sm_90+ (bit-exact)";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }
    }

    /* 11b. RADIANCE_BW_KV_RAW8 (libbw/bw_attn_logic.h: default OFF opt-in ONLY when CUDA
     * sm_90+, raw8-capable libbw plugin is loaded, and 8-bit KV cache is active). */
    {
        const char* raw = get_env_raw(env_fn, "RADIANCE_BW_KV_RAW8");
        const bool env_set = (raw && raw[0] != '\0');
        const bool kv_is_8bit = (cfg.kv_cache_dtype == "i8" || cfg.kv_cache_dtype == "fp8");
        const bool raw8_hw_ready = is_bw_sm90 && ctx.has_bw_kv_raw8_kernel;
        const bool raw8_eligible = raw8_hw_ready && kv_is_8bit;
        if (raw8_hw_ready || env_set) {
            const bool parsed = parse_bw_env_bool(raw, false);
            ResolvedDefault e;
            e.key          = "bw-kv-raw8";
            e.base_value   = "off";
            e.opt_out_hint = "RADIANCE_BW_KV_RAW8=1";
            if (!raw8_eligible) {
                e.value             = "off";
                e.source            = bw_env_is_explicit_false(raw) ? DefaultSource::LegacyOptinIgnored
                                                                    : DefaultSource::BaseDefault;
                e.reason            = !is_bw_sm90
                                          ? "inactive (requires CUDA backend on sm_90+)"
                                          : (!ctx.has_bw_kv_raw8_kernel
                                                 ? "inactive (raw8-capable libbw kernel plugin not loaded on this device)"
                                                 : "inactive (requires 8-bit kv-cache-dtype: i8 or fp8)");
                e.changed_from_base = false;
            } else if (parsed) {
                e.value             = "on";
                e.source            = DefaultSource::UserOverride;
                e.reason            = "explicit opt-in raw 8-bit KV SMEM staging on sm_90+ (2x lower sK+sV_T SMEM, bit-exact)";
                e.changed_from_base = true;
            } else if (bw_env_is_explicit_false(raw)) {
                e.value             = "off";
                e.source            = DefaultSource::LegacyOptinIgnored;
                e.reason            = "matches opt-in off default (RADIANCE_BW_KV_RAW8=1 enables)";
                e.changed_from_base = false;
            } else {
                e.value             = "off";
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "opt-in raw 8-bit KV SMEM staging on sm_90+ (RADIANCE_BW_KV_RAW8=1)";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }
    }

    /* 11c. RADIANCE_MLGUARD_GPU (core/engine_draft.cpp: exact "0" disables; active when
     * --multilingual-guard is enabled and device guard ops sample_mguard_gate/apply are loaded).
     * SECURITY: NEVER record the guard file path! */
    {
        const char* raw = get_env_raw(env_fn, "RADIANCE_MLGUARD_GPU");
        const bool mguard_active = !cfg.multilingual_guard.empty();
        const bool mlguard_gpu_eligible =
            mguard_active && ctx.has_mlguard_gpu_ops && (ctx.device_backend != "host");
        if (mguard_active || raw != nullptr) {
            ResolvedDefault e;
            e.key          = "mlguard-gpu";
            e.base_value   = mlguard_gpu_eligible ? "on" : "off";
            e.opt_out_hint = "RADIANCE_MLGUARD_GPU=0";
            if (!mguard_active) {
                e.value             = "off";
                e.source            = env_is_exact_zero(raw) ? DefaultSource::LegacyOptinIgnored
                                                             : DefaultSource::BaseDefault;
                e.reason            = "inactive (--multilingual-guard is off)";
                e.changed_from_base = false;
            } else if (!mlguard_gpu_eligible) {
                e.value             = "off";
                e.source            = env_is_exact_zero(raw) ? DefaultSource::LegacyOptinIgnored
                                                             : DefaultSource::BaseDefault;
                e.reason            = "inactive (GPU guard ops sample_mguard_gate/apply unavailable on backend; CPU fallback)";
                e.changed_from_base = false;
            } else if (env_is_exact_zero(raw)) {
                e.value             = "off";
                e.source            = DefaultSource::OptOut;
                e.reason            = "disabled via RADIANCE_MLGUARD_GPU=0 (using CPU fallback path)";
                e.changed_from_base = true;
            } else if (env_is_exact_one(raw)) {
                e.value             = "on";
                e.source            = DefaultSource::LegacyOptinIgnored;
                e.reason            = "zero-sync GPU multilingual guard active (issue-ahead pipelining preserved)";
                e.changed_from_base = false;
            } else {
                e.value             = "on";
                e.source            = DefaultSource::DefaultOn;
                e.reason            = "zero-sync GPU multilingual guard active (issue-ahead pipelining preserved)";
                e.changed_from_base = false;
            }
            out->entries.push_back(std::move(e));
        }
    }

    /* 12. .omni embedded default HATS profile (Bucket B8)
     * Mirrors engine_bringup.cpp:2083: only activates when cfg.control_vector == "disabled" and
     * !cfg.control_vector_given (note: --control-vector-slots N sets control_vector = "off"). */
    if (ctx.is_omni_container && ctx.omni_has_default_hats && ctx.probe.control_vector_ok) {
        ResolvedDefault e;
        e.key          = "control-vector";
        e.base_value   = "disabled";
        e.opt_out_hint = "--control-vector disabled";
        const bool user_cv = cfg.control_vector_given || has_user_flag(cfg, "--control-vector");
        if (user_cv) {
            e.value = cfg.control_vector;
            if (cfg.control_vector == "disabled" || cfg.control_vector == "off") {
                e.source = DefaultSource::OptOut;
                e.reason = "explicitly opted out of .omni embedded default HATS";
            } else if (!out->master_disabled && cfg.control_vector == "on") {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "already auto-enabled for .omni embedded default HATS";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user --control-vector setting";
            }
            e.changed_from_base = (e.value != e.base_value);
        } else if (cfg.control_vector != "disabled") {
            /* e.g. --control-vector-slots N sets control_vector = "off" in config_parse(). */
            e.value             = cfg.control_vector;
            e.source            = DefaultSource::UserOverride;
            e.reason            = "set via --control-vector-slots (does not auto-enable default HATS)";
            e.changed_from_base = false;
        } else if (out->master_disabled) {
            e.value             = "disabled";
            e.source            = DefaultSource::OptOut;
            e.reason            = ".omni embedded default HATS suppressed via --no-omni-defaults";
            e.changed_from_base = false;
        } else {
            e.value             = "on";
            e.source            = DefaultSource::AutoModel;
            e.reason            = ".omni v1.0 container carries embedded default HATS profile";
            e.changed_from_base = true;
        }
        out->entries.push_back(std::move(e));
    }

    /* 13. HATS Per-Route Sampling (--hats-route-sampling auto|on|off) */
    {
        const bool user_given = has_user_flag(cfg, "--hats-route-sampling");
        const bool omni_auto_hats =
            ctx.is_omni_container && ctx.omni_has_default_hats && ctx.probe.control_vector_ok &&
            !out->master_disabled && !cfg.control_vector_given &&
            !has_user_flag(cfg, "--control-vector") && cfg.control_vector == "disabled";
        const bool hats_expected =
            omni_auto_hats || (cfg.control_vector == "on" || cfg.control_vector == "off");

        ResolvedDefault e;
        e.key          = "hats-route-sampling";
        e.base_value   = "off";
        e.opt_out_hint = "--hats-route-sampling off";

        if (cfg.hats_route_sampling == "off") {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "explicitly disabled by user (--hats-route-sampling off)";
            e.changed_from_base = false;
        } else if (cfg.hats_route_sampling == "on") {
            e.value             = "on";
            e.source            = (!out->master_disabled && hats_expected)
                                      ? DefaultSource::LegacyOptinIgnored
                                      : DefaultSource::UserOverride;
            e.reason            = "HATS per-route sampling enabled (user API & CLI/--generation-config always win)";
            e.changed_from_base = true;
        } else if (out->master_disabled) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "HATS per-route sampling suppressed via --no-omni-defaults";
            e.changed_from_base = false;
        } else if (hats_expected) {
            e.value             = "on";
            e.source            = user_given ? DefaultSource::LegacyOptinIgnored : DefaultSource::AutoModel;
            e.reason            = "HATS per-route sampling active on latched prefill route (user API/CLI always wins)";
            e.changed_from_base = true;
        } else {
            e.value             = "off";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "inactive (no HATS CAST profile configured)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 14. HATS Client-Tools Neutral Pass-Through (--hats-tools-neutral off|on|auto; strictly opt-in) */
    {
        const bool user_given = has_user_flag(cfg, "--hats-tools-neutral");

        ResolvedDefault e;
        e.key          = "hats-tools-neutral";
        e.base_value   = "off";
        e.opt_out_hint = "--hats-tools-neutral off";

        if (cfg.hats_tools_neutral == "on") {
            e.value             = "on";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in (neutralize HATS task steering on client tools requests while preserving auto_refusal)";
            e.changed_from_base = true;
        } else if (user_given) {
            e.value             = "off";
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = (cfg.hats_tools_neutral == "auto")
                                      ? "auto resolves to off (strictly opt-in; pass --hats-tools-neutral on to neutralize client tools)"
                                      : "matches safe off default (full HATS steering active alongside client tools)";
            e.changed_from_base = false;
        } else {
            e.value             = "off";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (default off so real-world harnesses keep full HATS steering alongside client tools)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 15. Native C++ In-Runtime `omni_5` Tool Loop (--omni-tools off|auto|omni_5|omni_4_nolua)
     *     Recorded in resolve_omni_tools_policy() below so cfg->omni_tools_mode defaults to
     *     "auto" whenever --omni-defaults is active (activating omni_5 out-of-the-box on verified
     *     tool profiles like qwen4-35b-a3b while other profiles stay off and --omni-tools off /
     *     --no-omni-defaults cleanly opt out). */
}

void resolve_omni_tools_policy(const ModelDefaultProfile* profile,
                               const AutoPolicyContext& ctx,
                               bool master_disabled,
                               bool cvec_capture,
                               Config* cfg,
                               ResolvedDefaults* out) {
    const bool user_given = has_user_flag(*cfg, "--omni-tools");
    const bool mode_blocks =
        cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    const ModelDefaultProfile* prof = profile
        ? profile
        : match_model_profile(ctx.model_arch, ctx.model_name, ctx.model_gqa);
    const std::string prof_default =
        (prof && !prof->omni_tools_default.empty()) ? prof->omni_tools_default : "off";

    /* Ensure idempotent double-resolve when toggling master_disabled / mode_blocks. */
    if (!user_given) {
        if (!master_disabled && !mode_blocks) {
            cfg->omni_tools_mode = "auto";
            cfg->given["--omni-tools"] = "omni-auto";
        } else {
            cfg->omni_tools_mode = "off";
            if (cfg->given.count("--omni-tools") &&
                cfg->given.at("--omni-tools").rfind("omni-auto", 0) == 0) {
                cfg->given.erase("--omni-tools");
            }
        }
    }

    ResolvedDefault e;
    e.key          = "omni-tools";
    e.base_value   = "off";
    e.opt_out_hint = "--omni-tools off";

    if (cfg->omni_tools_mode == "auto") {
        e.value = prof_default;
        if (user_given) {
            if (!master_disabled && !mode_blocks && prof_default != "off") {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "--omni-tools auto matches Omni default for profile '" + prof->profile_id + "'";
            } else {
                e.source = (prof_default != "off") ? DefaultSource::AutoModel : DefaultSource::UserOverride;
                e.reason = (prof_default != "off")
                               ? ("--omni-tools auto resolved via profile '" + prof->profile_id + "'")
                               : "--omni-tools auto resolved to off for this model profile";
            }
        } else {
            e.source = (prof_default != "off") ? DefaultSource::AutoModel : DefaultSource::BaseDefault;
            e.reason = (prof_default != "off")
                           ? ("--omni-tools auto (Omni default) resolved via profile '" + prof->profile_id + "'")
                           : "--omni-tools auto (Omni default) resolved to off for this model profile";
        }
        e.changed_from_base = (prof_default != "off");
    } else if (cfg->omni_tools_mode != "off") {
        e.value             = cfg->omni_tools_mode;
        e.source            = DefaultSource::UserOverride;
        e.reason            = "explicit native C++ in-runtime omni_* tool loop enabled on main server port";
        e.changed_from_base = true;
    } else if (user_given) {
        e.value             = "off";
        e.source            = DefaultSource::OptOut;
        e.reason            = "explicitly disabled (--omni-tools off)";
        e.changed_from_base = false;
    } else if (master_disabled) {
        e.value             = "off";
        e.source            = DefaultSource::OptOut;
        e.reason            = "disabled via --no-omni-defaults";
        e.changed_from_base = false;
    } else {
        e.value             = "off";
        e.source            = DefaultSource::BaseDefault;
        e.reason            = "disabled in deterministic/KLD/calib/capture mode";
        e.changed_from_base = false;
    }
    out->entries.push_back(std::move(e));
}

/* ---- Strict No-Lossy-Defaults & Trade-Off Guardrails (Bucket D — NEVER Auto-Enabled!) ----
 * Note: kv-cache-dtype is resolved earlier in resolve_kv_cache_policy() so verified profiles
 * (e.g. qwen4exp verified-i8) and pinned-bf16-sensitive models (Inkling-2) take effect before
 * hardware/kernel introspection runs. */
void resolve_lossy_and_optin_guardrails(const AutoPolicyContext& ctx,
                                        const Config& cfg,
                                        const EnvLookup& env_fn,
                                        ResolvedDefaults* out) {
    /* 1. state-cache-dtype: strictly lossless f32 default (T2) */
    {
        ResolvedDefault e;
        e.key            = "state-cache-dtype";
        e.base_value     = "f32";
        e.value          = cfg.state_cache_dtype.empty() ? "f32" : cfg.state_cache_dtype;
        e.opt_out_hint   = "--state-cache-dtype f16sr";
        e.is_lossy_guard = true;
        const bool given = has_user_flag(cfg, "--state-cache-dtype");
        if (given && e.value != "f32") {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit user recurrent state dtype override";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches lossless f32 recurrent state default";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "lossless f32 default (No Lossy Defaults)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 3. hc-quant-e4m3: strictly opt-in (+4.19% True-BF16 KL; T5; exact "1" enables on BF16 HC) */
    const char* hcq_raw = get_env_raw(env_fn, "RADIANCE_HC_QUANT_E4M3");
    const bool hcq_eligible = ctx.has_hc && (ctx.hc_dtype == HcDtype::Bf16);
    if (ctx.has_hc || (hcq_raw && hcq_raw[0] != '\0')) {
        ResolvedDefault e;
        e.key            = "hc-quant-e4m3";
        e.base_value     = "off";
        e.opt_out_hint   = "RADIANCE_HC_QUANT_E4M3=1";
        e.is_lossy_guard = true;
        if (!hcq_eligible) {
            e.value             = "off";
            e.source            = env_is_exact_zero(hcq_raw) ? DefaultSource::LegacyOptinIgnored
                                                             : DefaultSource::BaseDefault;
            e.reason            = ctx.has_hc
                                      ? "inactive (model HC weights are not BF16)"
                                      : "inactive (model has no multi-stream HyperConn)";
            e.changed_from_base = false;
        } else if (env_is_exact_one(hcq_raw)) {
            e.value             = "on";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in lossy E4M3 HC (+4.19% True-BF16 KL)";
            e.changed_from_base = true;
        } else if (env_is_exact_zero(hcq_raw)) {
            e.value             = "off";
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches strictly-off lossless default";
            e.changed_from_base = false;
        } else {
            e.value             = "off";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (+4.19% True-BF16 KL; never default ON)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 4. tp-wire: strictly exact default (when TP > 1 or explicitly set) */
    if (ctx.tp > 1 || has_user_flag(cfg, "--tp-wire")) {
        ResolvedDefault e;
        e.key            = "tp-wire";
        e.base_value     = "exact";
        e.value          = cfg.tp_wire_exact ? "exact" : "wht6";
        e.opt_out_hint   = "--tp-wire exact";
        e.is_lossy_guard = true;
        const bool given = has_user_flag(cfg, "--tp-wire");
        if (given && !cfg.tp_wire_exact) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in lossy wht6 all-reduce wire";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches lossless exact wire default";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly lossless exact TP wire (No Lossy Defaults)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 5. multilingual-guard: strictly opt-in (T7).
     * SECURITY: NEVER record the file path in value or reason -- only "on" / "off"! */
    {
        const ResolvedDefault* mg_gpu = out->find("mlguard-gpu");
        const bool gpu_path_on = (mg_gpu && mg_gpu->value == "on");
        ResolvedDefault e;
        e.key            = "multilingual-guard";
        e.base_value     = "off";
        e.value          = cfg.multilingual_guard.empty() ? "off" : "on";
        e.opt_out_hint   = "--multilingual-guard PATH";
        e.is_lossy_guard = true;
        if (!cfg.multilingual_guard.empty()) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = gpu_path_on
                                      ? "explicit opt-in (zero-sync GPU guard active)"
                                      : "explicit opt-in (CPU fallback synchronous readback path)";
            e.changed_from_base = true;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (behavioral script-leak guard; 0% overhead when off)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 6. spec-online-estimator & draft-depth-load: strictly opt-in (proven regressions) */
    {
        ResolvedDefault e;
        e.key            = "spec-online-estimator";
        e.base_value     = "off";
        e.value          = cfg.spec_online_estimator ? "on" : "off";
        e.opt_out_hint   = "--spec-online-estimator off";
        e.is_lossy_guard = true;
        const bool given = has_user_flag(cfg, "--spec-online-estimator");
        if (given && cfg.spec_online_estimator) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches safe off default";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (regressed T=0.6 c=1..2)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    {
        ResolvedDefault e;
        e.key            = "draft-depth-load";
        e.base_value     = "off";
        e.value          = cfg.draft_depth_load ? "on" : "off";
        e.opt_out_hint   = "--draft-depth-load off";
        e.is_lossy_guard = true;
        const bool given = has_user_flag(cfg, "--draft-depth-load");
        if (given && cfg.draft_depth_load) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches safe off default";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (regressed DFlash2 c=2..8)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 7. cognitive-softshield: strictly opt-in (--cognitive-softshield PATH).
     * SECURITY: NEVER record the file path in value or reason -- only "on" / "off"! */
    {
        const bool explicit_off =
            (cfg.cognitive_softshield == "off" || cfg.cognitive_softshield == "none");
        const bool active = !cfg.cognitive_softshield.empty() && !explicit_off;
        ResolvedDefault e;
        e.key            = "cognitive-softshield";
        e.base_value     = "off";
        e.value          = active ? "on" : "off";
        e.opt_out_hint   = "--cognitive-softshield off";
        e.is_lossy_guard = true;
        if (active) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in (on-policy HATS soft-shield probe)";
            e.changed_from_base = true;
        } else if (explicit_off) {
            e.source            = DefaultSource::OptOut;
            e.reason            = "explicitly disabled via --cognitive-softshield off";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (behavioral steering shield; 0% overhead when off)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 8. loop-breaker: strictly opt-in (--loop-breaker off|on|c1). */
    {
        const std::string val = cfg.loop_breaker.empty() ? "off" : cfg.loop_breaker;
        const bool given = has_user_flag(cfg, "--loop-breaker");
        ResolvedDefault e;
        e.key            = "loop-breaker";
        e.base_value     = "off";
        e.value          = val;
        e.opt_out_hint   = "--loop-breaker off";
        e.is_lossy_guard = true;
        if (val != "off") {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in (pure-CPU <think>-scoped C1+C2 loop-breaker)";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches safe off default";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (modifies logits during detected <think> loops; 0% overhead when off)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 9. grammar-jump-forward: strictly opt-in lossless drafter (--grammar-jump-forward on|off).
     * Keep is_lossy_guard=false so it never prints on the startup "lossy :" line. */
    {
        const bool given = has_user_flag(cfg, "--grammar-jump-forward");
        ResolvedDefault e;
        e.key            = "grammar-jump-forward";
        e.base_value     = "off";
        e.value          = cfg.grammar_jump_forward ? "on" : "off";
        e.opt_out_hint   = "--grammar-jump-forward off";
        e.is_lossy_guard = false;
        if (cfg.grammar_jump_forward) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in (lossless token-level grammar-as-drafter jump-forward)";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches safe off default";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (grammar-as-drafter jump-forward; 0% overhead when off)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }
}

/* ---- Dynamic Live-Headroom Hardware Helpers (Solo + Multi-Model Co-Residency) ---- */
int64_t effective_card_vram_bytes(const AutoPolicyContext& ctx) {
    if (ctx.min_card_free_vram_bytes >= 0) return ctx.min_card_free_vram_bytes;
    return ctx.min_card_vram_bytes;
}

int64_t effective_host_ram_bytes(const AutoPolicyContext& ctx) {
    if (ctx.host_mem_usable_bytes >= 0) return ctx.host_mem_usable_bytes;
    return ctx.host_mem_avail_bytes;
}

/* True when live occupancy on any target card indicates another co-resident model or explicit
 * sharing cap (evaluated per-card against raw dp.vram_free in Engine::declare(), or inferred
 * from min_card_free_vram_bytes < 75% of min_card_vram_bytes when unprobed in unit tests). */
bool is_co_resident_vram(const AutoPolicyContext& ctx) {
    if (ctx.vram_co_resident >= 0) return ctx.vram_co_resident != 0;
    return ctx.min_card_vram_bytes > 0 && ctx.min_card_free_vram_bytes >= 0 &&
           ctx.min_card_free_vram_bytes < (ctx.min_card_vram_bytes - ctx.min_card_vram_bytes / 4);
}

/* ---- Wave-3 Rule: Lossless Multi-Turn KV Prefix-Cache & Hardware-Aware Tier Defaults ----
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Dynamically adapts from live available VRAM + usable System RAM (never hardcoded to a
 * filename or fixed hardware tier), scaling cleanly whether running solo on 16 GB / 32 GB /
 * 2x 32 GB OR co-resident with a secondary model under the multi-model Fleet broker:
 *   - checkpoint-interval: kept at stock 2048 (avoids clamping prefill chunks below max_tok;
 *     msg-boundary-ckpt already pins exact chat turn boundaries at zero prefill cost)
 *   - prefix-resume: nearest (resumes from deepest snapshot instead of cold-chunk grid)
 *   - msg-boundary-ckpt: on (pins checkpoints at chat message boundaries for multi-turn branching)
 *   - checkpoint-draft-window: on when a block drafter (DFlash2) is active and usable RAM >= 8 GiB
 *   - prefix-cache-mib: dynamically sized from usable System RAM (and halved/capped when
 *     co-resident or fleet-managed so sibling models always retain host headroom)
 * Every setting honors explicit user CLI/YAML overrides and --no-omni-defaults cleanly. */
void resolve_kv_prefix_defaults(const AutoPolicyContext& ctx,
                                bool master_disabled,
                                bool cvec_capture,
                                Config* cfg,
                                ResolvedDefaults* out) {
    const bool mode_blocks =
        cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture || !cfg->prefix_cache;
    const bool policy_active = !master_disabled && !mode_blocks;
    /* Deduct host RAM already committed to RAM-placed embeddings, vision towers, and any
     * omni-auto MoE overflow host_pool_mib so prefix-cache-mib never double-counts host RAM. */
    const int64_t raw_usable_ram = effective_host_ram_bytes(ctx);
    const int64_t tp_eff = std::max<int64_t>(1, ctx.tp);
    const bool host_pool_is_omni =
        cfg->given.count("--host-pool-mib") &&
        cfg->given.at("--host-pool-mib").rfind("omni-auto", 0) == 0;
    const int64_t ple_ram_pin =
        (ctx.model_arch == "qwen4exp" &&
         cfg->ngram_placement != TablePlacement::Disk &&
         cfg->ngram_placement != TablePlacement::Vram)
            ? ((ctx.ple_ngram_bytes > 0) ? ctx.ple_ngram_bytes : kPleNgramDefaultBytes)
            : 0;
    const __int128 extra_pins =
        ((cfg->embedding_placement == TablePlacement::Ram && ctx.embed_bytes_per_card > 0)
             ? (__int128)ctx.embed_bytes_per_card * tp_eff : (__int128)0) +
        ((cfg->tower_placement == TablePlacement::Ram && ctx.vision_tower_bytes_per_card > 0)
             ? vision_tower_host_pin_bytes(ctx) : (__int128)0) +
        ((host_pool_is_omni && cfg->host_pool_mib > 0)
             ? ((__int128)cfg->host_pool_mib << 20) * tp_eff : (__int128)0) +
        (__int128)ple_ram_pin;
    const int64_t usable_ram =
        (raw_usable_ram > 0 && (__int128)raw_usable_ram > extra_pins)
            ? (int64_t)((__int128)raw_usable_ram - extra_pins)
            : 0;
    const bool co_resident = ctx.fleet_managed || is_co_resident_vram(ctx);

    /* 1. checkpoint-interval: keep stock 2048 (never clamp below max_tok=2048!
     *    Lowering checkpoint-interval to 512 clamps prefill chunks from 2048 -> 512 across all
     *    models (-20% to -25% prefill throughput from 4x smaller GEMM batches & 4x more state
     *    snapshots), whereas msg-boundary-ckpt already snapshots every exact turn boundary. */
    {
        constexpr int64_t kBaseInterval = 2048;
        const bool user_set = has_user_flag(*cfg, "--checkpoint-interval");
        ResolvedDefault e;
        e.key               = "checkpoint-interval";
        e.base_value        = std::to_string(kBaseInterval);
        e.opt_out_hint      = "--checkpoint-interval <N>";
        e.value             = std::to_string(cfg->checkpoint_interval);
        e.changed_from_base = (cfg->checkpoint_interval != kBaseInterval);
        if (user_set) {
            e.source = DefaultSource::UserOverride;
            e.reason = (cfg->checkpoint_interval == kBaseInterval)
                ? "explicitly set stock checkpoint-interval (2048)"
                : "explicit user checkpoint-interval";
        } else {
            e.source = DefaultSource::BaseDefault;
            e.reason = policy_active
                ? "kept stock 2048 so prefill runs at full 2048-token chunks (msg-boundary-ckpt pins exact turn boundaries)"
                : "kept stock 2048 for current execution mode";
        }
        out->entries.push_back(std::move(e));
    }

    /* 2. prefix-resume (base: exact -> omni: nearest; stays exact in deterministic/KLD/calib/capture) */
    {
        const bool user_set = has_user_flag(*cfg, "--prefix-resume");
        ResolvedDefault e;
        e.key          = "prefix-resume";
        e.base_value   = "exact";
        e.opt_out_hint = "--prefix-resume exact";
        if (user_set) {
            e.value = cfg->prefix_exact ? "exact" : "nearest";
            if (policy_active && !cfg->prefix_exact) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches Omni multi-turn prefix-resume default (nearest)";
            } else if (policy_active && cfg->prefix_exact) {
                e.source = DefaultSource::OptOut;
                e.reason = "explicitly pinned exact cold-grid resume (--prefix-resume exact)";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user prefix-resume mode";
            }
            e.changed_from_base = !cfg->prefix_exact;
        } else if (policy_active) {
            cfg->prefix_exact = false;
            cfg->given["--prefix-resume"] = "omni-auto (kv-prefix)";
            e.value             = "nearest";
            e.source            = DefaultSource::DefaultOn;
            e.reason            = "resumes from deepest cached snapshot for minimal multi-turn re-prefill";
            e.changed_from_base = true;
        } else if (master_disabled && !mode_blocks) {
            e.value             = "exact";
            e.source            = DefaultSource::OptOut;
            e.reason            = "reverted to exact via --no-omni-defaults";
            e.changed_from_base = false;
        } else {
            e.value             = cfg->prefix_exact ? "exact" : "nearest";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "kept exact cold-grid resume for deterministic/KLD/calib/capture/no-prefix-cache mode";
            e.changed_from_base = !cfg->prefix_exact;
        }
        out->entries.push_back(std::move(e));
    }

    /* 3. msg-boundary-ckpt (base: off -> omni: on) */
    {
        const bool user_set = has_user_flag(*cfg, "--msg-boundary-ckpt");
        ResolvedDefault e;
        e.key          = "msg-boundary-ckpt";
        e.base_value   = "off";
        e.opt_out_hint = "--msg-boundary-ckpt off";
        if (user_set) {
            e.value = cfg->msg_boundary_ckpt ? "on" : "off";
            if (policy_active && cfg->msg_boundary_ckpt) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches Omni msg-boundary-ckpt default (on)";
            } else if (policy_active && !cfg->msg_boundary_ckpt) {
                e.source = DefaultSource::OptOut;
                e.reason = "explicitly disabled via --msg-boundary-ckpt off";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user msg-boundary-ckpt setting";
            }
            e.changed_from_base = cfg->msg_boundary_ckpt;
        } else if (policy_active) {
            cfg->msg_boundary_ckpt = true;
            cfg->given["--msg-boundary-ckpt"] = "omni-auto (kv-prefix)";
            e.value             = "on";
            e.source            = DefaultSource::DefaultOn;
            e.reason            = "snapshots chat message boundaries for exact multi-turn & tool-loop cache hits";
            e.changed_from_base = true;
        } else if (master_disabled && !mode_blocks) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "reverted to off via --no-omni-defaults";
            e.changed_from_base = false;
        } else {
            e.value             = cfg->msg_boundary_ckpt ? "on" : "off";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "kept off for current execution mode";
            e.changed_from_base = cfg->msg_boundary_ckpt;
        }
        out->entries.push_back(std::move(e));
    }

    /* 4. checkpoint-draft-window (auto-on when block drafter active & usable host RAM >= 8 GiB) */
    {
        constexpr int64_t kMinHostRamBytes = 8ll << 30;
        const int eff_spec = (cfg->kld() || cfg->calib() || cvec_capture)
                                 ? 0
                                 : (cfg->n_spec >= 0
                                        ? cfg->n_spec
                                        : (ctx.probe.draft_depth > 0 ? ctx.probe.draft_depth : 0));
        const bool eligible = ctx.has_dflash2 && eff_spec > 0 && cfg->checkpoint_interval > 0 &&
                              usable_ram >= kMinHostRamBytes;
        const bool user_pos = has_user_flag(*cfg, "--checkpoint-draft-window");
        const bool user_no  = has_user_flag(*cfg, "--no-checkpoint-draft-window");
        const bool user_set = user_pos || user_no;
        if (eligible || user_set) {
            ResolvedDefault e;
            e.key          = "checkpoint-draft-window";
            e.base_value   = "off";
            e.opt_out_hint = "--no-checkpoint-draft-window";
            if (user_set) {
                e.value = cfg->checkpoint_draft_window ? "on" : "off";
                if (policy_active && eligible && cfg->checkpoint_draft_window) {
                    e.source = DefaultSource::LegacyOptinIgnored;
                    e.reason = "matches Omni block-drafter window checkpoint default (~5 MiB/slot)";
                } else if (policy_active && eligible && !cfg->checkpoint_draft_window) {
                    e.source = DefaultSource::OptOut;
                    e.reason = "explicitly disabled via --no-checkpoint-draft-window / checkpoint-draft-window: false";
                } else {
                    e.source = DefaultSource::UserOverride;
                    e.reason = "explicit user checkpoint-draft-window setting";
                }
                e.changed_from_base = cfg->checkpoint_draft_window;
            } else if (policy_active && eligible) {
                cfg->checkpoint_draft_window = true;
                cfg->given["--checkpoint-draft-window"] = "omni-auto (kv-prefix)";
                e.value             = "on";
                e.source            = DefaultSource::AutoModel;
                e.reason            = "preserves block-drafter sliding-window KV across multi-turn hits (~5 MiB/slot)";
                e.changed_from_base = true;
            } else if (master_disabled && eligible && !mode_blocks) {
                e.value             = "off";
                e.source            = DefaultSource::OptOut;
                e.reason            = "reverted to off via --no-omni-defaults";
                e.changed_from_base = false;
            } else {
                e.value             = cfg->checkpoint_draft_window ? "on" : "off";
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "inactive for current execution mode";
                e.changed_from_base = cfg->checkpoint_draft_window;
            }
            out->entries.push_back(std::move(e));
        }
    }

    /* 5. prefix-cache-mib (dynamically sized from usable host RAM after headroom & fleet co-residency:
     * Solo:        >=48 GiB -> 4096, >=24 GiB -> 2048, >=16 GiB -> 1024, >=10 GiB -> 512, else 0.
     * Co-resident: >=48 GiB -> 2048, >=24 GiB -> 1024, >=16 GiB -> 512,  else 0.) */
    {
        int64_t auto_mib = 0;
        if (cfg->kv_resident == 0) {
            if (co_resident) {
                if      (usable_ram >= (48ll << 30)) auto_mib = 2048;
                else if (usable_ram >= (24ll << 30)) auto_mib = 1024;
                else if (usable_ram >= (16ll << 30)) auto_mib = 512;
            } else {
                if      (usable_ram >= (48ll << 30)) auto_mib = 4096;
                else if (usable_ram >= (24ll << 30)) auto_mib = 2048;
                else if (usable_ram >= (16ll << 30)) auto_mib = 1024;
                else if (usable_ram >= (10ll << 30)) auto_mib = 512;
            }
        }
        const bool user_set = has_user_flag(*cfg, "--prefix-cache-mib");
        if (auto_mib > 0 || user_set) {
            ResolvedDefault e;
            e.key          = "prefix-cache-mib";
            e.base_value   = "0";
            e.opt_out_hint = "--prefix-cache-mib 0";
            if (user_set) {
                e.value = std::to_string(cfg->prefix_cache_mib);
                if (policy_active && auto_mib > 0 && cfg->prefix_cache_mib == auto_mib) {
                    e.source = DefaultSource::LegacyOptinIgnored;
                    e.reason = "matches hardware-aware Omni host prefix-cache tier (" + std::to_string(auto_mib) + " MiB)";
                } else if (policy_active && auto_mib > 0 && cfg->prefix_cache_mib == 0) {
                    e.source = DefaultSource::OptOut;
                    e.reason = "explicitly disabled host prefix-cache tier (--prefix-cache-mib 0)";
                } else {
                    e.source = DefaultSource::UserOverride;
                    e.reason = "explicit user host prefix-cache size";
                }
                e.changed_from_base = (cfg->prefix_cache_mib != 0);
            } else if (policy_active && auto_mib > 0) {
                cfg->prefix_cache_mib = auto_mib;
                cfg->given["--prefix-cache-mib"] = "omni-auto (hw-ram)";
                e.value             = std::to_string(auto_mib);
                e.source            = DefaultSource::AutoHw;
                e.reason            = co_resident
                                          ? "co-resident/fleet-aware host KV prefix-cache tier sized from usable system RAM"
                                          : "hardware-aware host KV prefix-cache tier sized from usable system RAM";
                e.changed_from_base = true;
            } else if (master_disabled && auto_mib > 0 && !mode_blocks) {
                e.value             = "0";
                e.source            = DefaultSource::OptOut;
                e.reason            = "reverted to 0 (off) via --no-omni-defaults";
                e.changed_from_base = false;
            } else {
                e.value             = std::to_string(cfg->prefix_cache_mib);
                e.source            = DefaultSource::BaseDefault;
                e.reason            = "host prefix-cache tier inactive for current mode";
                e.changed_from_base = (cfg->prefix_cache_mib != 0);
            }
            out->entries.push_back(std::move(e));
        }
    }
}

/* ---- Wave-3 Rule: RAM-Aware PLE N-Gram Table Placement (qwen4exp) ----
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Forcing --ngram-placement disk unconditionally on 64 GB+ RAM hosts costs -24.2% prefill
 * throughput (12,059 -> 9,138 tok/s on 8K-64K BetterBench prefill) due to random NVMe reads.
 * Compare usable host RAM (after embeddings, vision towers, and omni-auto host_pool_mib) against
 * ple_ngram_bytes + 24 GiB headroom (conservative 40 GiB default when ple_ngram_bytes is unprobed):
 *   - usable_ram >= ple_bytes + 24 GiB (e.g. 19.1 GiB FP8 PLE on 64 GB+ RAM, or 38.1 GiB BF16
 *     PLE on 96 GB+ RAM): keep TablePlacement::Auto (RAM placement -> full 12,000+ tok/s prefill).
 *   - usable_ram <  ple_bytes + 24 GiB (tight RAM: 32-48 GB hosts, or 38 GiB BF16 PLE on 64 GB):
 *     set TablePlacement::Disk (0 B VRAM, 0 B pinned RAM, zero OOM/swap).
 * Explicit --ngram-placement disk|ram|vram|auto always wins. */
void resolve_ngram_placement(const AutoPolicyContext& ctx,
                             bool master_disabled,
                             Config* cfg,
                             ResolvedDefaults* out) {
    const bool eligible = (ctx.model_arch == "qwen4exp");
    const bool user_set = has_user_flag(*cfg, "--ngram-placement");
    if (!eligible && !user_set) return;

    auto name_of = [](TablePlacement p) -> std::string {
        switch (p) {
            case TablePlacement::Auto: return "auto";
            case TablePlacement::Vram: return "vram";
            case TablePlacement::Ram:  return "ram";
            case TablePlacement::Disk: return "disk";
        }
        return "auto";
    };

    const int64_t raw_usable_ram = effective_host_ram_bytes(ctx);
    const int64_t tp_eff = std::max<int64_t>(1, ctx.tp);
    const bool host_pool_is_omni =
        cfg->given.count("--host-pool-mib") &&
        cfg->given.at("--host-pool-mib").rfind("omni-auto", 0) == 0;
    const __int128 extra_pins =
        ((cfg->embedding_placement == TablePlacement::Ram && ctx.embed_bytes_per_card > 0)
             ? (__int128)ctx.embed_bytes_per_card * tp_eff : (__int128)0) +
        ((cfg->tower_placement == TablePlacement::Ram && ctx.vision_tower_bytes_per_card > 0)
             ? vision_tower_host_pin_bytes(ctx) : (__int128)0) +
        ((host_pool_is_omni && cfg->host_pool_mib > 0)
             ? ((__int128)cfg->host_pool_mib << 20) * tp_eff : (__int128)0);
    const int64_t usable_ram =
        (raw_usable_ram > 0 && (__int128)raw_usable_ram > extra_pins)
            ? (int64_t)((__int128)raw_usable_ram - extra_pins)
            : 0;
    const int64_t ple_bytes =
        (ctx.ple_ngram_bytes > 0) ? ctx.ple_ngram_bytes : kPleNgramDefaultBytes;
    const bool enough_ram_for_ple =
        (usable_ram > 0 &&
         ple_bytes <= INT64_MAX - kPleNgramRamHeadroomBytes &&
         usable_ram >= ple_bytes + kPleNgramRamHeadroomBytes);
    const bool want_disk = !master_disabled && eligible && !enough_ram_for_ple;

    /* Ensure idempotent double-resolve when RAM/master_disabled changes. */
    if (!user_set) {
        if (want_disk) {
            cfg->ngram_placement = TablePlacement::Disk;
            cfg->given["--ngram-placement"] = "omni-auto (ple-disk)";
        } else if (cfg->given.count("--ngram-placement") &&
                   cfg->given.at("--ngram-placement").rfind("omni-auto", 0) == 0) {
            cfg->ngram_placement = TablePlacement::Auto;
            cfg->given.erase("--ngram-placement");
        }
    }

    auto fmt_gib = [](int64_t b) -> std::string {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1f GiB", (double)b / (double)(1ll << 30));
        return std::string(buf);
    };

    ResolvedDefault e;
    e.key          = "ngram-placement";
    e.base_value   = "auto";
    e.opt_out_hint = want_disk ? "--ngram-placement auto" : "--ngram-placement disk";
    if (user_set) {
        e.value = name_of(cfg->ngram_placement);
        if (want_disk &&
            cfg->ngram_placement == TablePlacement::Disk && cfg->ngram_disk_dir.empty()) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = "matches qwen4exp tight-RAM PLE disk default (0 B VRAM, 0 B pinned RAM)";
        } else if (want_disk && cfg->ngram_placement == TablePlacement::Auto) {
            e.source = DefaultSource::OptOut;
            e.reason = "explicitly reverted to stock --ngram-placement auto";
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicit user --ngram-placement";
        }
        e.changed_from_base = (cfg->ngram_placement != TablePlacement::Auto);
    } else if (want_disk) {
        e.value             = "disk";
        e.source            = DefaultSource::AutoModel;
        e.reason            = (raw_usable_ram <= 0)
            ? ("unknown host RAM (need >= " + fmt_gib(ple_bytes) +
               " PLE + 24.0 GiB headroom) -> keeps PLE n-gram table on disk (0 B VRAM, 0 B pinned RAM; pass --ngram-placement auto|ram to override)")
            : ("tight host RAM (" + fmt_gib(usable_ram) + " usable < " +
               fmt_gib(ple_bytes) + " PLE + 24.0 GiB headroom) -> keeps PLE n-gram table on disk (0 B VRAM, 0 B pinned RAM; pass --ngram-placement auto|ram to override)");
        e.changed_from_base = true;
    } else if (!master_disabled && eligible) {
        e.value             = "auto";
        e.source            = DefaultSource::AutoHw;
        e.reason            = "ample host RAM (" + fmt_gib(usable_ram) + " usable >= " +
                              fmt_gib(ple_bytes) + " PLE + 24.0 GiB headroom) -> keeps RAM placement for full prefill speed (pass --ngram-placement disk for 0 B RAM)";
        e.changed_from_base = false;
    } else {
        e.value             = name_of(cfg->ngram_placement);
        e.source            = master_disabled ? DefaultSource::OptOut : DefaultSource::BaseDefault;
        e.reason            = master_disabled ? "reverted to auto via --no-omni-defaults"
                                              : "stock automatic placement";
        e.changed_from_base = false;
    }
    out->entries.push_back(std::move(e));
}

/* ---- v3.4.0 Rule: Zero-OOM Fit Ladder Step 4 — Last-Resort Speculative Drafter Auto-Disable (OMNI-ONLY — DO NOT UPSTREAM) ----
 * After vision offload/disable, host-headroom clamp, and max-num-seqs / max-model-len step-downs,
 * if on-card static weights + runtime overhead + minimum 1-seq KV STILL exceed live free VRAM
 * (and layer_offload is not active to spill static weights), auto-disable an optional speculative
 * drafter (--num-speculative-tokens 0) instead of crashing with OOM.
 * Strictly respects explicit user --num-speculative-tokens > 0, --no-omni-defaults, and
 * deterministic/KLD/calib/capture modes. */
void resolve_oom_drafter_guard(const AutoPolicyContext& ctx,
                               bool master_disabled,
                               bool cvec_capture,
                               int64_t vision_static_delta,
                               Config* cfg,
                               ResolvedDefaults* out) {
    const bool mode_blocks =
        cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
    if (master_disabled || mode_blocks) return;
    if (ctx.probe.gen_rows > 0 || ctx.is_embedding_model) return;
    if (ctx.is_unified_memory || ctx.device_backend == "host") return;
    const bool has_drafter = ctx.has_dflash2 || (ctx.probe.draft_depth > 0);
    if (!has_drafter || cfg->n_spec == 0) return;
    /* Respect explicit numeric user lock --num-speculative-tokens N (N > 0). */
    const bool user_nspec_locked =
        has_user_flag(*cfg, "--num-speculative-tokens") && cfg->n_spec > 0;
    if (user_nspec_locked) return;
    /* If layer_offload is active, excess static layers spill cleanly to host RAM. */
    if (cfg->placement == "layer_offload") return;

    const int64_t eff_vram = effective_card_vram_bytes(ctx);
    if (eff_vram <= 0 || ctx.static_weight_bytes_per_card < 0) return;

    const bool is_16g_tier = (eff_vram <= kVram16GbTierBytes);
    const __int128 on_card_static =
        std::max<__int128>(0, (__int128)ctx.static_weight_bytes_per_card + (__int128)vision_static_delta);
    const __int128 min_overhead =
        ctx.est_overhead_bytes_per_card > 0
            ? (__int128)ctx.est_overhead_bytes_per_card
            : (__int128)(is_16g_tier ? (1280ll << 20) : (1792ll << 20));
    const __int128 draft_kv_est =
        (ctx.has_dflash2 && ctx.kv_draft_bytes_per_tok <= 0)
            ? (__int128)(384ll << 20)
            : (__int128)0;
    const std::string eff_kv_dt = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
    const int64_t kv_bpt        = scaled_kv_bytes_per_tok(ctx.kv_bytes_per_tok_bf16, eff_kv_dt);
#ifdef RAD_OMNI_ONLY
    const bool swa_bf16         = cfg->kv_sliding_bf16 && ctx.model_arch == "gemma4";
    const int64_t kv_win_seq    = swa_bf16
                                      ? ctx.kv_window_bytes_per_seq_bf16
                                      : scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#else
    const int64_t kv_win_seq    = scaled_kv_bytes_per_tok(ctx.kv_window_bytes_per_seq_bf16, eff_kv_dt);
#endif
    const int64_t min_ctx = (ctx.model_n_ctx_train > 0)
                                ? std::min<int64_t>(ctx.model_n_ctx_train, kMaxCtxStepFloor)
                                : kMaxCtxStepFloor;
    const int64_t eff_seqs = std::max<int64_t>(1, cfg->max_seqs);
    const __int128 kv_min_raw =
        (__int128)std::max<int64_t>(0, ctx.kv_fixed_bytes_per_seq) * (__int128)eff_seqs +
        (__int128)kv_win_seq * (__int128)eff_seqs +
        (__int128)min_ctx * ((__int128)kv_bpt + (__int128)std::max<int64_t>(0, ctx.kv_draft_bytes_per_tok));
    const __int128 kv_min =
        (kv_min_raw > (__int128)(256ll << 20)) ? kv_min_raw : (__int128)(256ll << 20);

    if (on_card_static + min_overhead + draft_kv_est + kv_min <= (__int128)eff_vram) return;

    /* Last resort before OOM: disable optional speculative drafter and clear any omni-auto
     * drafting companion flags so Engine::declare() never rejects them with n_spec == 0. */
    cfg->n_spec = 0;
    cfg->given["--num-speculative-tokens"] = "omni-auto (zero-oom-drafter-off)";
    if (auto it = cfg->given.find("--draft-suffix");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->draft_suffix = false;
        cfg->given.erase(it);
    }
    if (auto it = cfg->given.find("--draft-suffix-max");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->draft_suffix_max = 7;
        cfg->given.erase(it);
    }
    if (auto it = cfg->given.find("--draft-coupling");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->draft_coupling = false;
        cfg->given.erase(it);
    }
    if (auto it = cfg->given.find("--draft-depth");
        it != cfg->given.end() && it->second.rfind("omni-auto", 0) == 0) {
        cfg->draft_depth_adaptive = false;
        cfg->given.erase(it);
    }

    const std::string base_nspec =
        ctx.probe.draft_depth > 0 ? std::to_string(ctx.probe.draft_depth) : std::string("auto");
    const std::string reason =
        "VRAM short of static weights + min KV even after auto-fit: auto-disabled optional "
        "speculative drafter (--num-speculative-tokens 0) as last resort before OOM "
        "(pass --num-speculative-tokens auto to override)";
    bool updated = false;
    for (ResolvedDefault& e : out->entries) {
        if (e.key == "num-speculative-tokens") {
            e.value             = "0";
            e.source            = DefaultSource::AutoHw;
            e.reason            = reason;
            e.opt_out_hint      = "--num-speculative-tokens auto";
            e.changed_from_base = (e.value != e.base_value);
            updated = true;
            break;
        }
    }
    if (!updated) {
        ResolvedDefault e;
        e.key               = "num-speculative-tokens";
        e.base_value        = base_nspec;
        e.value             = "0";
        e.source            = DefaultSource::AutoHw;
        e.reason            = reason;
        e.opt_out_hint      = "--num-speculative-tokens auto";
        e.changed_from_base = (e.value != e.base_value);
        out->entries.push_back(std::move(e));
    }
}

}  /* namespace */

void resolve_auto_defaults(const AutoPolicyContext& ctx,
                           Config* cfg,
                           ResolvedDefaults* out,
                           const EnvLookup& env_fn) {
    if (!cfg || !out) return;
    *out = ResolvedDefaults{};
    out->master_disabled          = !cfg->omni_defaults;
    out->ctx                      = ctx;
    out->ctx.gpu_arch             = safe_label(ctx.gpu_arch, "unknown");
    out->ctx.device_backend       = safe_label(ctx.device_backend, "unknown");
    out->ctx.model_arch           = safe_label(ctx.model_arch, "unknown");
    out->ctx.container_kind       = safe_container_kind(ctx);
    out->ctx.file_sampling_origin = safe_sampling_origin(ctx.file_sampling_origin);
    /* Never retain raw model_name in resolved context after profile matching (zero path risk). */
    const ModelDefaultProfile* profile =
        match_model_profile(out->ctx.model_arch, ctx.model_name, out->ctx.model_gqa);
    out->ctx.model_name.clear();
    if (out->ctx.tp < 1) out->ctx.tp = 1;
    if (out->ctx.n_cards <= 0) out->ctx.n_cards = out->ctx.tp;
    if (out->ctx.tp <= 1) out->ctx.p2p_ok = false;

    /* Respect explicit --gpu-memory-mib cap even when resolve_auto_defaults() is invoked directly
     * without Engine::declare() pre-clamping min_card_free_vram_bytes (zero double-subtraction
     * because clamping is idempotent). */
    if (cfg->vram_claim <= 0 && cfg->gpu_memory_mib > 0) {
        constexpr int64_t kMiB = 1ll << 20;
        int64_t cap_b =
            (cfg->gpu_memory_mib <= (INT64_MAX >> 20)) ? (cfg->gpu_memory_mib * kMiB) : INT64_MAX;
        if (out->ctx.min_card_vram_bytes > 0 && cap_b > out->ctx.min_card_vram_bytes) {
            cap_b = out->ctx.min_card_vram_bytes;
        }
        if (out->ctx.min_card_free_vram_bytes <= 0 || out->ctx.min_card_free_vram_bytes > cap_b) {
            out->ctx.min_card_free_vram_bytes = cap_b;
        }
    }

    /* Populate static verified profile metadata (zero host paths or secrets). */
    if (profile) {
        out->model_profile.matched              = true;
        out->model_profile.profile_id           = profile->profile_id;
        out->model_profile.display_name         = profile->display_name;
        out->model_profile.kv_test_status       = profile->kv_test_status;
        out->model_profile.kv_evidence          = profile->kv_evidence;
        out->model_profile.recommended_sampling = profile->sampling;
        out->model_profile.sampling_evidence    = profile->sampling_evidence;
    } else {
        out->model_profile.matched        = false;
        out->model_profile.profile_id     = "generic";
        out->model_profile.display_name   = "Generic (untested)";
        out->model_profile.kv_test_status = KvTestStatus::UntestedSafeBf16;
        out->model_profile.kv_evidence    = "Untested model -- stays safe lossless bf16";
    }

    const char* cap_raw = get_env_raw(env_fn, "RADIANCE_CVEC_CAPTURE_FILE");
    const bool cvec_capture = (cap_raw && cap_raw[0] != '\0');
    out->mode_blocks_kv_advisory =
        cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;

    /* Roll back any prior last-resort zero-oom drafter disable so double-resolve on roomier
     * VRAM or with --no-omni-defaults is cleanly idempotent. */
    if (auto it = cfg->given.find("--num-speculative-tokens");
        it != cfg->given.end() && it->second == "omni-auto (zero-oom-drafter-off)") {
        cfg->n_spec = -1;
        cfg->given.erase(it);
    }

    /* Wave-1 + Wave-2 + Wave-3 + v3.1.0 + v3.3.0 + v3.4.0 rules (in dependency order:
     *   1. Desktop tight-RAM host-headroom-mib clamp resolves FIRST so adjusted usable host RAM
     *      flows into vision placement, host-pool spill, max-num-seqs, PLE, and prefix-cache.
     *   2. KV dtype and vision hardware policy resolve BEFORE max-num-seqs, arena guard, and
     *      mm-max-patches so exact post-vision on-card weights & RAM pins guide downstream fits.
     *   3. Drafting resolves before zero-oom drafter last-resort guard and KV prefix-cache /
     *      hardware / kernel reflection so checkpoint-draft-window, bw-kv-raw8, and
     *      spechub-chain see final effective state.) */
    resolve_host_headroom_mib(&out->ctx, out->master_disabled, cvec_capture, cfg, out);
    resolve_defer_think_grammar(out->master_disabled, cfg, out);
    resolve_kv_cache_policy(profile, out->ctx, out->master_disabled, cvec_capture, cfg, out);
    int64_t vision_static_delta = 0;
    resolve_vision_tower_placement(out->ctx, out->master_disabled, cvec_capture, cfg, out,
                                   &vision_static_delta);
    resolve_max_num_seqs(out->ctx, out->master_disabled, cvec_capture, vision_static_delta,
                         cfg, out);
    resolve_max_num_batched_tokens_guard(out->ctx, out->master_disabled, cvec_capture,
                                         vision_static_delta, cfg, out);
    resolve_mm_max_patches_guard(out->ctx, out->master_disabled, cvec_capture,
                                 vision_static_delta, cfg, out);
    resolve_live_tiering_guard(out->ctx, out->master_disabled, cvec_capture, vision_static_delta,
                               cfg, out);
    resolve_host_pool_mib(out->ctx, out->master_disabled, cvec_capture, vision_static_delta,
                          cfg, out);
    resolve_max_model_len(out->ctx, out->master_disabled, cvec_capture, vision_static_delta,
                          cfg, out);
    resolve_qwen4_serial_mtp(profile, out->ctx, out->master_disabled, cvec_capture, cfg, out);
    resolve_qwen4_dflash2(profile, out->ctx, out->master_disabled, cvec_capture, cfg, out);
    resolve_oom_drafter_guard(out->ctx, out->master_disabled, cvec_capture, vision_static_delta,
                              cfg, out);
    resolve_ngram_placement(out->ctx, out->master_disabled, cfg, out);
    resolve_kv_prefix_defaults(out->ctx, out->master_disabled, cvec_capture, cfg, out);
    resolve_model_sampling(profile, out->ctx, out->master_disabled, *cfg, out);
    resolve_kernel_and_hw_defaults(profile, out->ctx, *cfg, cvec_capture, env_fn, out);
    resolve_omni_tools_policy(profile, out->ctx, out->master_disabled, cvec_capture, cfg, out);
    resolve_lossy_and_optin_guardrails(out->ctx, *cfg, env_fn, out);

    /* v3.3.0 Arm B2-Net Thinking-Only Loop Breaker, Universal Remaining-Budget Safety Net,
     * and Opt-In Soft Think Ceiling (OMNI-ONLY — DO NOT UPSTREAM). */
    {
        const bool mode_blocks =
            cfg->deterministic || cfg->kld() || cfg->calib() || cvec_capture;
        const bool policy_active = !out->master_disabled && !mode_blocks;

        auto parse_env_bool = [&](const char* name, bool* val_out) -> bool {
            const char* raw = get_env_raw(env_fn, name);
            if (!raw || !*raw) return false;
            std::string lo = raw;
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if (lo == "1" || lo == "on" || lo == "true" || lo == "yes") {
                *val_out = true;
                return true;
            }
            if (lo == "0" || lo == "off" || lo == "false" || lo == "no") {
                *val_out = false;
                return true;
            }
            return false;
        };

        auto resolve_bool_guard = [&](const char* key, const char* flag, const char* env_name,
                                      bool* field, const char* active_reason,
                                      const char* opt_out_hint) {
            bool user_given = has_user_flag(*cfg, flag);
            if (!user_given) {
                bool ev = false;
                if (parse_env_bool(env_name, &ev)) {
                    *field = ev;
                    cfg->given[flag] = std::string("environment (") + env_name + ")";
                    user_given = true;
                }
            }
            if (!user_given) {
                if (policy_active) {
                    *field = true;
                    cfg->given[flag] = "omni-auto";
                } else {
                    *field = false;
                    if (cfg->given.count(flag) &&
                        cfg->given.at(flag).rfind("omni-auto", 0) == 0) {
                        cfg->given.erase(flag);
                    }
                }
            }

            ResolvedDefault e;
            e.key               = key;
            e.base_value        = "off";
            e.opt_out_hint      = opt_out_hint;
            e.value             = *field ? "on" : "off";
            e.changed_from_base = *field;
            if (user_given) {
                if (!*field) {
                    e.source = DefaultSource::OptOut;
                    e.reason = std::string("explicitly disabled (") + flag + " off)";
                } else if (policy_active) {
                    e.source = DefaultSource::LegacyOptinIgnored;
                    e.reason = std::string(flag) + " on matches Omni default-on policy";
                } else {
                    e.source = DefaultSource::UserOverride;
                    e.reason = std::string("explicitly enabled via ") + flag + " on";
                }
            } else if (policy_active) {
                e.source = DefaultSource::DefaultOn;
                e.reason = active_reason;
            } else if (out->master_disabled) {
                e.source = DefaultSource::OptOut;
                e.reason = "disabled via --no-omni-defaults";
            } else {
                e.source = DefaultSource::BaseDefault;
                e.reason = "disabled in deterministic/KLD/calib/capture mode";
            }
            out->entries.push_back(std::move(e));
        };

        resolve_bool_guard(
            "think-loop-breaker", "--think-loop-breaker", "RADIANCE_THINK_LOOP_BREAKER",
            &cfg->think_loop_breaker,
            "v3.3.0 Arm B2-Net thinking-only pure loop breaker (L in {48,32} x3 in W=4096 or 512-tok 4-gram novelty <28%/<25%, 0% touch on visible output)",
            "--think-loop-breaker off");

        resolve_bool_guard(
            "think-safety-net", "--think-safety-net", "RADIANCE_THINK_SAFETY_NET",
            &cfg->think_safety_net,
            "v3.3.0 universal remaining-budget thinking close reserve (rem <= min(2048, 0.15*max_tokens) when max_tokens >= 1024)",
            "--think-safety-net off");

        /* Strictly opt-in soft ceiling (--think-soft-ceiling N; default 0 = OFF). */
        bool ceil_given = has_user_flag(*cfg, "--think-soft-ceiling");
        if (!ceil_given) {
            const char* raw = get_env_raw(env_fn, "RADIANCE_THINK_SOFT_CEILING");
            if (raw && *raw) {
                char* endp = nullptr;
                const long long v = std::strtoll(raw, &endp, 10);
                if (endp && *endp == '\0' && v >= 0 && v <= 1048576) {
                    cfg->think_soft_ceiling = static_cast<int32_t>(v);
                    cfg->given["--think-soft-ceiling"] = "environment (RADIANCE_THINK_SOFT_CEILING)";
                    ceil_given = true;
                }
            }
        }
        ResolvedDefault ce;
        ce.key               = "think-soft-ceiling";
        ce.base_value        = "0";
        ce.opt_out_hint      = "--think-soft-ceiling 0";
        ce.value             = std::to_string(std::max<int32_t>(0, cfg->think_soft_ceiling));
        ce.changed_from_base = (cfg->think_soft_ceiling > 0);
        if (cfg->think_soft_ceiling > 0) {
            ce.source = DefaultSource::UserOverride;
            ce.reason = "opt-in exact thinking token cap before forced close";
        } else if (ceil_given) {
            ce.source = DefaultSource::OptOut;
            ce.reason = "explicitly disabled (--think-soft-ceiling 0)";
        } else {
            ce.source = DefaultSource::BaseDefault;
            ce.reason = "strictly opt-in exact thinking token ceiling (0 = off; pass --think-soft-ceiling N to cap)";
        }
        out->entries.push_back(std::move(ce));
    }

    out->model_profile.kv_cache_dtype = cfg->kv_cache_dtype.empty() ? "bf16" : cfg->kv_cache_dtype;
    out->effective_n_spec = (cfg->kld() || cfg->calib() || cvec_capture)
                                ? 0
                                : (cfg->n_spec >= 0
                                       ? cfg->n_spec
                                       : (out->ctx.probe.draft_depth > 0 ? out->ctx.probe.draft_depth : 0));
}

bool evaluate_kv_vram_advisory(const Config& cfg,
                               int64_t resolved_kv_tokens,
                               int64_t effective_max_ctx,
                               ResolvedDefaults* rd) {
    if (!rd) return false;
    if (rd->master_disabled) return false;
    if (cfg.deterministic || cfg.kld() || cfg.calib() || rd->mode_blocks_kv_advisory) return false;
    if (cfg.kv_cache_dtype != "bf16") return false;
    /* Only advise i8 on untested models running bf16 when the backend actually supports i8:
     * never advise i8 on KV-sensitive models (PinnedBf16Sensitive, e.g. Inkling-2), on
     * verified-profile capability fallbacks (kv_fallback_reason non-empty, e.g. NemoChonk
     * kv_fp8_ok==0 or missing backend ops), or when the backend lacks i8 KV ops! */
    if (rd->model_profile.kv_test_status != KvTestStatus::UntestedSafeBf16) return false;
    if (!rd->model_profile.kv_fallback_reason.empty()) return false;
    if (!rd->ctx.has_kv_i8_ops) return false;
    if (resolved_kv_tokens <= 0) return false;
    if (resolved_kv_tokens >= kKvAdvisoryTokenThreshold) return false;
    /* Never nudge toward lossy i8 when lossless bf16 already fits the full max context! */
    if (effective_max_ctx > 0 && resolved_kv_tokens >= effective_max_ctx) return false;

    /* Avoid duplicate advisory if called more than once. */
    for (const PolicyAdvisory& a : rd->advisories)
        if (a.key == "kv-cache-dtype") return false;

    char buf[384];
    if (effective_max_ctx > 0) {
        std::snprintf(buf, sizeof buf,
                      "lossless bf16 KV fits %lld tokens (< %lld threshold and < %lld max-model-len); "
                      "pass --kv-cache-dtype i8 for ~2x capacity (unverified on this model; never auto-enabled)",
                      (long long)resolved_kv_tokens,
                      (long long)kKvAdvisoryTokenThreshold,
                      (long long)effective_max_ctx);
    } else {
        std::snprintf(buf, sizeof buf,
                      "lossless bf16 KV fits %lld tokens (< %lld); "
                      "pass --kv-cache-dtype i8 for ~2x capacity (unverified on this model; never auto-enabled)",
                      (long long)resolved_kv_tokens,
                      (long long)kKvAdvisoryTokenThreshold);
    }
    rd->advisories.push_back({ "kv-cache-dtype", std::string(buf) });
    return true;
}

bool hats_route_sampling_effective(const Config& cfg, bool has_cast) {
    if (!has_cast) return false;
    if (cfg.hats_route_sampling == "off") return false;
    if (cfg.hats_route_sampling == "on")  return true;
    return cfg.omni_defaults;
}

bool hats_tools_neutral_effective(const Config& cfg) {
    /* Strictly opt-in: canonical default is "off", and "auto" resolves to "off" as well so
     * real-world agent harnesses always keep full HATS CAST steering alongside client tools. */
    return cfg.hats_tools_neutral == "on";
}

bool think_loop_breaker_effective(const Config& cfg, bool cvec_capture) {
    if (has_user_flag(cfg, "--think-loop-breaker")) return cfg.think_loop_breaker;
    if (!cfg.omni_defaults || cfg.deterministic || cfg.kld() || cfg.calib() || cvec_capture)
        return false;
    return cfg.think_loop_breaker;
}

bool think_safety_net_effective(const Config& cfg, bool cvec_capture) {
    if (has_user_flag(cfg, "--think-safety-net")) return cfg.think_safety_net;
    if (!cfg.omni_defaults || cfg.deterministic || cfg.kld() || cfg.calib() || cvec_capture)
        return false;
    return cfg.think_safety_net;
}

void refresh_post_declare_defaults(const Config& cfg,
                                   bool softshield_active,
                                   bool softshield_from_hats,
                                   const std::string& loop_breaker_mode,
                                   bool grammar_jump_active,
                                   ResolvedDefaults* rd,
                                   int mlguard_gpu_live_state,
                                   int hats_cast_loaded) {
    if (!rd) return;
    auto find_mut = [&](const char* key) -> ResolvedDefault* {
        for (ResolvedDefault& e : rd->entries)
            if (e.key == key) return &e;
        return nullptr;
    };

    /* 1. cognitive-softshield: reflect actual bound runtime state (CLI or .hats manifest). */
    if (ResolvedDefault* e = find_mut("cognitive-softshield")) {
        const bool explicit_off =
            (cfg.cognitive_softshield == "off" || cfg.cognitive_softshield == "none");
        if (softshield_active) {
            e->value             = "on";
            e->source            = softshield_from_hats ? DefaultSource::AutoModel
                                                        : DefaultSource::UserOverride;
            e->reason            = softshield_from_hats
                                       ? "active via .hats manifest cast.cognitive_softshield (tap bound)"
                                       : "explicit opt-in (on-policy HATS soft-shield probe bound)";
            e->changed_from_base = true;
        } else if (explicit_off) {
            e->value             = "off";
            e->source            = DefaultSource::OptOut;
            e->reason            = "explicitly disabled via --cognitive-softshield off";
            e->changed_from_base = false;
        } else if (!cfg.cognitive_softshield.empty()) {
            e->value             = "off";
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "inactive after declare (no active CAST vector or unbound layer tap)";
            e->changed_from_base = false;
        } else {
            e->value             = "off";
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "strictly opt-in (behavioral steering shield; 0% overhead when off)";
            e->changed_from_base = false;
        }
    }

    /* 2. loop-breaker: reflect actual live mode (may be disabled if tokenizer vocab is absent). */
    if (ResolvedDefault* e = find_mut("loop-breaker")) {
        const std::string live = loop_breaker_mode.empty() ? "off" : loop_breaker_mode;
        const bool given = has_user_flag(cfg, "--loop-breaker");
        e->value = live;
        if (live != "off") {
            e->source            = DefaultSource::UserOverride;
            e->reason            = "explicit opt-in (pure-CPU <think>-scoped C1+C2 loop-breaker)";
            e->changed_from_base = true;
        } else if (given && cfg.loop_breaker != "off") {
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "inactive after bringup (no tokenizer vocabulary available)";
            e->changed_from_base = false;
        } else if (given) {
            e->source            = DefaultSource::LegacyOptinIgnored;
            e->reason            = "matches safe off default";
            e->changed_from_base = false;
        } else {
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "strictly opt-in (modifies logits during detected <think> loops; 0% overhead when off)";
            e->changed_from_base = false;
        }
    }

    /* 3. grammar-jump-forward: reflect actual post-declare activation after bringup/fallback.
     * Note: bringup mutates cfg_.grammar_jump_forward = false when disabling it, while the
     * pre-bringup entry recorded e->value == "on" whenever the user requested it. Check
     * `was_requested` before overwriting e->value so bringup-disabled opt-ins report
     * BaseDefault ("inactive after declare") rather than LegacyOptinIgnored. */
    if (ResolvedDefault* e = find_mut("grammar-jump-forward")) {
        const bool given = has_user_flag(cfg, "--grammar-jump-forward");
        const bool was_requested = (e->value == "on") || cfg.grammar_jump_forward;
        e->value = grammar_jump_active ? "on" : "off";
        if (grammar_jump_active) {
            e->source            = DefaultSource::UserOverride;
            e->reason            = "explicit opt-in (lossless token-level grammar-as-drafter jump-forward)";
            e->changed_from_base = true;
        } else if (was_requested) {
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "inactive after declare (disabled for current model/execution mode)";
            e->changed_from_base = false;
        } else if (given) {
            e->source            = DefaultSource::LegacyOptinIgnored;
            e->reason            = "matches safe off default";
            e->changed_from_base = false;
        } else {
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "strictly opt-in (grammar-as-drafter jump-forward; 0% overhead when off)";
            e->changed_from_base = false;
        }
    }

    /* 4. mlguard-gpu: optional post-declare synchronization (0 = CPU fallback/disabled, 1 = active). */
    if (mlguard_gpu_live_state >= 0) {
        if (ResolvedDefault* e = find_mut("mlguard-gpu")) {
            if (mlguard_gpu_live_state == 0 && e->value == "on") {
                e->value             = "off";
                e->source            = DefaultSource::BaseDefault;
                e->reason            = "inactive after declare (fell back to CPU path or disabled)";
                e->changed_from_base = false;
                if (ResolvedDefault* mg = find_mut("multilingual-guard")) {
                    if (mg->value == "on")
                        mg->reason = "explicit opt-in (CPU fallback synchronous readback path)";
                }
            }
        }
    }

    /* 5. hats-route-sampling & hats-tools-neutral: synchronize with actual loaded CAST HATS state. */
    if (hats_cast_loaded >= 0) {
        const bool has_cast = (hats_cast_loaded != 0);
        if (ResolvedDefault* e = find_mut("hats-route-sampling")) {
            if (cfg.hats_route_sampling == "off") {
                e->value             = "off";
                e->source            = DefaultSource::OptOut;
                e->reason            = "explicitly disabled by user (--hats-route-sampling off)";
                e->changed_from_base = false;
            } else if (has_cast && hats_route_sampling_effective(cfg, true)) {
                e->value             = "on";
                e->source            = (cfg.hats_route_sampling == "on")
                                           ? (rd->master_disabled ? DefaultSource::UserOverride
                                                                  : DefaultSource::LegacyOptinIgnored)
                                           : DefaultSource::AutoModel;
                e->reason            = "HATS per-route sampling active on latched prefill route (user API/CLI always wins)";
                e->changed_from_base = true;
            } else if (rd->master_disabled && cfg.hats_route_sampling == "auto") {
                e->value             = "off";
                e->source            = DefaultSource::OptOut;
                e->reason            = "HATS per-route sampling suppressed via --no-omni-defaults";
                e->changed_from_base = false;
            } else {
                e->value             = "off";
                e->source            = DefaultSource::BaseDefault;
                e->reason            = "inactive after declare (no HATS CAST profile loaded)";
                e->changed_from_base = false;
            }
        }
        if (ResolvedDefault* e = find_mut("hats-tools-neutral")) {
            if (hats_tools_neutral_effective(cfg)) {
                e->reason = has_cast
                    ? "explicit opt-in active with HATS CAST (neutralizes task steering on client tools, preserves auto_refusal)"
                    : "explicit opt-in active (client-tools coding sampling protection; no HATS CAST loaded)";
            }
        }
    }
}

void refresh_post_plan_defaults(const Config& cfg,
                                bool vision_fell_back_to_vram,
                                int64_t final_max_ctx,
                                ResolvedDefaults* rd,
                                bool host_pool_reverted) {
    if (!rd) return;
    auto find_mut = [&](const char* key) -> ResolvedDefault* {
        for (ResolvedDefault& e : rd->entries)
            if (e.key == key) return &e;
        return nullptr;
    };

    if (vision_fell_back_to_vram) {
        if (ResolvedDefault* e = find_mut("vision-tower-placement")) {
            e->value             = "vram";
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "reverted to vram after plan (no encoder tower or insufficient host lockable room)";
            e->changed_from_base = false;
        }
    }

    if (host_pool_reverted) {
        if (ResolvedDefault* e = find_mut("host-pool-mib")) {
            e->value             = "0";
            e->source            = DefaultSource::BaseDefault;
            e->reason            = "reverted to 0 after fleet host-room check (insufficient shared host RAM)";
            e->changed_from_base = false;
        }
    }

    if (final_max_ctx > 0) {
        const bool placement_fallback = vision_fell_back_to_vram || host_pool_reverted;
        const char* ctx_reason = placement_fallback
            ? "re-stepped after plan fallback so 1-sequence KV fits beside on-card weights"
            : "re-stepped to fit exact device VRAM budget so 1-sequence KV fits beside on-card weights";
        if (ResolvedDefault* e = find_mut("max-model-len")) {
            const std::string v = std::to_string(final_max_ctx);
            if (e->value != v) {
                e->value             = v;
                e->source            = DefaultSource::AutoHw;
                e->reason            = ctx_reason;
                e->changed_from_base = (v != e->base_value);
            }
        } else if (rd->ctx.model_n_ctx_train > 0 && final_max_ctx < rd->ctx.model_n_ctx_train) {
            ResolvedDefault e;
            e.key               = "max-model-len";
            e.base_value        = std::to_string(rd->ctx.model_n_ctx_train);
            e.value             = std::to_string(final_max_ctx);
            e.source            = DefaultSource::AutoHw;
            e.opt_out_hint      = "--max-model-len " + e.base_value;
            e.reason            = ctx_reason;
            e.changed_from_base = true;
            rd->entries.push_back(std::move(e));
        }
    }
    (void)cfg;
}

PlanRestepResult plan_restep_max_ctx(const Config& cfg,
                                     int64_t model_n_ctx_train,
                                     bool model_eligible,
                                     bool cvec_cap,
                                     const Config& trial_base_cfg,
                                     const std::vector<VramFacts>& check_facts,
                                     int64_t kv_floor,
                                     bool check_fleet_need,
                                     const PlanCandProbeFn& probe_cand) {
    PlanRestepResult res;
    const auto mit = cfg.given.find("--max-model-len");
    const bool user_set_ctx =
        (mit != cfg.given.end() && mit->second.rfind("omni-auto", 0) != 0);
    const int64_t cur_ctx = cfg.max_ctx > 0 ? cfg.max_ctx : model_n_ctx_train;
    res.old_ctx = cur_ctx;
    if (!model_eligible || model_n_ctx_train <= 0 || user_set_ctx || !cfg.omni_defaults ||
        cfg.kv_resident > 0 || cfg.deterministic || cfg.kld() || cfg.calib() || cvec_cap ||
        cur_ctx <= kMaxCtxStepFloor || !probe_cand)
        return res;

    /* Match vram_budget.cpp's actual contract: when all experts fit (b.experts >=
     * b.expert_ceiling), AllVram needs no slab spares and b.experts is capped at
     * b.expert_ceiling (never falsely treated as short of expert_floor > expert_ceiling). */
    auto experts_short = [](const VramBudget& b) -> bool {
        if (b.expert_ceiling <= 0 || b.expert_floor <= 0) return false;
        if (b.experts >= b.expert_ceiling) return false;
        const int64_t req = b.lends ? b.expert_floor : std::min(b.expert_floor, b.expert_ceiling);
        return b.experts < req;
    };

    auto eval_fit = [&](const Config& c, const std::vector<VramFacts>& vf,
                        int64_t req_kv_floor, int* out_st) -> bool {
        VramBudget b{};
        const int st = vram_budget_trial(c, vf, &b);
        if (out_st) *out_st = st;
        if (st != RAD_OK) return false;
        /* When max_seqs == 1 (or pure-stateful / window-capped caches), kv_ceiling can sit just
         * below whole-MiB-rounded kv_one (e.g. +4 KiB RAD_ALIGN_UNIT -> +1 MiB). vram_budget_trial
         * caps b.kv at b.kv_ceiling while vram_budget_resolve rounds cfg.vram_kv_mib up to cover
         * it; clamp the trial floor to b.kv_ceiling so spacious 1-seq runs are never crushed! */
        const int64_t kv_needed =
            (b.kv_ceiling > 0) ? std::min(req_kv_floor, b.kv_ceiling) : req_kv_floor;
        if (b.kv < kv_needed || experts_short(b)) return false;
        /* In Fleet mode with explicit --gpu-memory-mib, Fleet::grant() rejects
         * claim < ask.need where vram_budget_need() includes +2 MiB for MiB pool rounding. */
        if (check_fleet_need && b.capacity > 0 && c.vram_claim > 0) {
            int64_t need = 0, want = 0;
            vram_budget_need(vf, &need, &want);
            if (need > c.vram_claim) return false;
        }
        return true;
    };

    int tst = RAD_OK;
    const bool already_fits = eval_fit(trial_base_cfg, check_facts, kv_floor, &tst);
    if (tst == RAD_E_INVAL || already_fits) return res;

    static constexpr int64_t kStepLadder[] = { 131072, 65536, 32768, 16384, 8192 };
    for (int64_t cand : kStepLadder) {
        if (cand >= cur_ctx) continue;
        std::vector<VramFacts> trial_check = check_facts;
        int64_t cand_kv_floor = 0;
        bool cand_kv_streams = false;
        Config trial_cfg = trial_base_cfg;
        trial_cfg.max_ctx = cand;
        if (!probe_cand(cand, &trial_cfg, &trial_check, &cand_kv_floor, &cand_kv_streams))
            continue;
        int cst = RAD_OK;
        const bool fits = eval_fit(trial_cfg, trial_check, cand_kv_floor, &cst);
        if (fits || cand == kMaxCtxStepFloor) {
            res.stepped        = true;
            res.new_ctx        = cand;
            res.new_kv_floor   = cand_kv_floor;
            res.new_kv_streams = cand_kv_streams;
            res.new_facts      = std::move(trial_check);
            return res;
        }
    }
    return res;
}

const ResolvedDefault* ResolvedDefaults::find(const std::string& key) const {
    for (const ResolvedDefault& e : entries)
        if (e.key == key) return &e;
    return nullptr;
}

std::vector<std::string> ResolvedDefaults::format_startup_lines() const {
    std::vector<std::string> lines;
    if (master_disabled) {
        lines.push_back("[omni-defaults] policy=disabled (opt-out: --no-omni-defaults / "
                        "RADIANCE_OMNI_DEFAULTS=0 | docs/OMNI_DEFAULTS.md)");
    } else {
        lines.push_back("[omni-defaults] policy=active (opt out globally: --no-omni-defaults | "
                        "docs/OMNI_DEFAULTS.md)");
    }

    /* Hardware line */
    {
        char hw[256];
        const int cards = ctx.n_cards > 0 ? ctx.n_cards : ctx.tp;
        const double vram_gib = (double)ctx.min_card_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        const double free_gib = (double)effective_card_vram_bytes(ctx) / (1024.0 * 1024.0 * 1024.0);
        const double host_gib = (double)effective_host_ram_bytes(ctx) / (1024.0 * 1024.0 * 1024.0);
        if (ctx.min_card_vram_bytes > 0) {
            std::snprintf(hw, sizeof hw,
                          "[omni-defaults]   hardware : %s x%d (%.2f GiB/card, free=%.2f GiB, TP=%d, P2P=%s, host_usable=%.1f GiB%s)",
                          ctx.gpu_arch.c_str(), cards, vram_gib, free_gib, ctx.tp,
                          ctx.p2p_ok ? "on" : "off", host_gib,
                          ctx.fleet_managed ? ", fleet" : "");
        } else {
            std::snprintf(hw, sizeof hw,
                          "[omni-defaults]   hardware : %s (%s, TP=%d, host_usable=%.1f GiB%s)",
                          ctx.gpu_arch.c_str(), ctx.device_backend.c_str(), ctx.tp, host_gib,
                          ctx.fleet_managed ? ", fleet" : "");
        }
        lines.emplace_back(hw);
    }

    /* Model line */
    {
        const std::string drf = drafter_label(ctx, effective_n_spec);
        std::string hc_tag;
        if (ctx.has_hc) {
            if (ctx.hc_dtype == HcDtype::Bf16)      hc_tag = ", bf16-hc";
            else if (ctx.hc_dtype == HcDtype::E4m3) hc_tag = ", e4m3-hc";
        }
        std::string hats_tag;
        if (ctx.is_omni_container && ctx.omni_has_default_hats) hats_tag = ", embedded-hats";
        lines.push_back("[omni-defaults]   model    : " + ctx.model_arch +
                        " (." + ctx.container_kind + hc_tag + hats_tag +
                        ", drafter=" + drf + ")");
    }

    /* Per-model verified profile line (Wave-2; zero paths or secrets) */
    {
        std::string samp;
        auto add_s = [&](const std::string& kv) {
            if (!samp.empty()) samp += ", ";
            samp += kv;
        };
        const SamplingParams& sp = model_profile.effective_sampling;
        add_s("T=" + format_float_short(sp.temp));
        add_s("top_p=" + format_float_short(sp.top_p));
        add_s("top_k=" + std::to_string(sp.top_k));
        if (model_profile.recommended_sampling.min_p.has_value() ||
            !near_f(sp.min_p, 0.0f)) {
            add_s("min_p=" + format_float_short(sp.min_p));
        }
        if (model_profile.recommended_sampling.presence_penalty.has_value() ||
            !near_f(sp.pres_penalty, 0.0f)) {
            add_s("pres_pen=" + format_float_short(sp.pres_penalty));
        }
        lines.push_back("[omni-defaults]   profile  : " + model_profile.profile_id +
                        " (kv=" + model_profile.kv_cache_dtype +
                        " [" + kv_test_status_name(model_profile.kv_test_status) + "]" +
                        ", sampling: " + samp + ")");
    }

    /* Active auto/default-on rules */
    bool first_active = true;
    for (const ResolvedDefault& e : entries) {
        if (e.is_lossy_guard) continue;
        if (e.source == DefaultSource::DefaultOn ||
            e.source == DefaultSource::AutoModel ||
            e.source == DefaultSource::AutoHw) {
            std::string prefix = first_active ? "[omni-defaults]   active   : "
                                              : "[omni-defaults]              ";
            first_active = false;
            lines.push_back(prefix + e.key + "=" + e.value + " [" +
                            default_source_name(e.source) + "] (" + e.opt_out_hint + ")");
        }
    }
    if (first_active)
        lines.push_back("[omni-defaults]   active   : none");

    /* Lossy guardrails summary (one scannable line) */
    {
        std::string lossy;
        for (const ResolvedDefault& e : entries) {
            if (!e.is_lossy_guard) continue;
            if (!lossy.empty()) lossy += ", ";
            lossy += e.key + "=" + e.value + " [" + default_source_name(e.source) + "]";
        }
        if (!lossy.empty())
            lines.push_back("[omni-defaults]   lossy    : " + lossy);
    }

    /* Explicit opt-outs / user overrides / legacy opt-ins */
    {
        std::string opts;
        for (const ResolvedDefault& e : entries) {
            if (e.source == DefaultSource::OptOut ||
                e.source == DefaultSource::UserOverride ||
                e.source == DefaultSource::LegacyOptinIgnored) {
                if (!opts.empty()) opts += ", ";
                opts += e.key + "=" + e.value + " [" + default_source_name(e.source) + "]";
            }
        }
        lines.push_back("[omni-defaults]   opt-outs : " + (opts.empty() ? std::string("none") : opts));
    }

    /* Read-only advisories */
    for (const PolicyAdvisory& a : advisories) {
        lines.push_back("[omni-defaults]   ADVISORY : " + a.key + ": " + a.message);
    }
    return lines;
}

std::string ResolvedDefaults::format_startup_block() const {
    const std::vector<std::string> lines = format_startup_lines();
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i) out += '\n';
        out += lines[i];
    }
    return out;
}

std::string ResolvedDefaults::to_json() const {
    Json root;
    root["omni_policy_active"] = !master_disabled;
    root["master_opt_out"]     = "--no-omni-defaults";

    Json c;
    c["gpu_arch"]          = ctx.gpu_arch;
    c["device_backend"]    = ctx.device_backend;
    c["tp"]                = ctx.tp;
    c["p2p"]               = ctx.p2p_ok;
    c["min_card_vram_mib"]      = ctx.min_card_vram_bytes > 0
                                      ? (ctx.min_card_vram_bytes >> 20)
                                      : (int64_t)0;
    c["min_card_free_vram_mib"] = effective_card_vram_bytes(ctx) > 0
                                      ? (effective_card_vram_bytes(ctx) >> 20)
                                      : (int64_t)0;
    c["host_mem_usable_mib"]    = effective_host_ram_bytes(ctx) > 0
                                      ? (effective_host_ram_bytes(ctx) >> 20)
                                      : (int64_t)0;
    c["vram_co_resident"]       = is_co_resident_vram(ctx);
    c["fleet_managed"]          = ctx.fleet_managed;
    c["model_arch"]        = ctx.model_arch;
    c["drafter"]           = drafter_kind_only(ctx);
    c["container_kind"]    = ctx.container_kind;
    root["context"]        = std::move(c);

    Json mp = Json::object();
    mp["matched"]               = model_profile.matched;
    mp["id"]                    = model_profile.profile_id;
    mp["display_name"]          = model_profile.display_name;
    mp["kv_test_status"]        = kv_test_status_name(model_profile.kv_test_status);
    mp["kv_cache_dtype"]        = model_profile.kv_cache_dtype;
    mp["kv_evidence"]           = model_profile.kv_evidence;
    mp["active_backend"]         = model_profile.active_backend;
    mp["verified_i64r_backends"] = model_profile.verified_i64r_backends;
    mp["verified_i6r_backends"]  = model_profile.verified_i6r_backends;
    mp["verified_i4r_backends"]  = model_profile.verified_i4r_backends;
    if (!model_profile.kv_fallback_reason.empty())
        mp["kv_fallback_reason"] = model_profile.kv_fallback_reason;
    Json sd = Json::object();
    if (model_profile.recommended_sampling.temperature)
        sd["temperature"] = static_cast<double>(*model_profile.recommended_sampling.temperature);
    if (model_profile.recommended_sampling.top_p)
        sd["top_p"] = static_cast<double>(*model_profile.recommended_sampling.top_p);
    if (model_profile.recommended_sampling.top_k)
        sd["top_k"] = *model_profile.recommended_sampling.top_k;
    if (model_profile.recommended_sampling.min_p)
        sd["min_p"] = static_cast<double>(*model_profile.recommended_sampling.min_p);
    if (model_profile.recommended_sampling.presence_penalty)
        sd["presence_penalty"] = static_cast<double>(*model_profile.recommended_sampling.presence_penalty);
    mp["sampling_defaults"] = std::move(sd);
    mp["sampling_evidence"] = model_profile.sampling_evidence;
    root["model_profile"]   = std::move(mp);

    Json settings = Json::object();
    for (const ResolvedDefault& e : entries) {
        Json item;
        item["value"]   = e.value;
        item["base"]    = e.base_value;
        item["source"]  = default_source_name(e.source);
        item["opt_out"] = e.opt_out_hint;
        item["reason"]  = e.reason;
        settings[e.key] = std::move(item);
    }
    root["settings"] = std::move(settings);

    Json advs = Json::array();
    for (const PolicyAdvisory& a : advisories) {
        Json item;
        item["key"]     = a.key;
        item["message"] = a.message;
        advs.push_back(std::move(item));
    }
    root["advisories"] = std::move(advs);

    return root.dump(-1, ' ', false, Json::error_handler_t::replace);
}

}  /* namespace rad::omni */

#endif  /* RAD_OMNI_ONLY */
