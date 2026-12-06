/* omni_auto_defaults.cpp -- Radiance Omni Smart Auto-Defaults & Opt-Out Policy Resolver.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Wave-1 strictly proven lossless wins & hardware/model-aware policy table.
 * All T1..T8 trade-offs stay strictly safe/opt-in (AGENTS.md §1a & §2).
 * Structured cleanly so Wave-2 rules (e.g., C1-gated DFlash2 adaptive depth + verify budget,
 * Phase 4e lossless BF16-HC WMMA fusions) drop in as self-contained entries.
 */
#include "config/omni_auto_defaults.h"

#ifdef RAD_OMNI_ONLY

#include "util/json.h"

#include <algorithm>
#include <cctype>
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

namespace {

/* Lookup an environment variable via test callback or std::getenv. */
const char* get_env(const EnvLookup& env_fn, const char* name) {
    if (!name || !*name) return nullptr;
    const char* v = env_fn ? env_fn(name) : std::getenv(name);
    return (v && *v) ? v : nullptr;
}

/* Parse standard 0/1/off/on/false/true env var toggle. Returns -1 when unset or unrecognized. */
int parse_env_tri(const char* v) {
    if (!v || !*v) return -1;
    std::string s(v);
    for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
    if (s == "1" || s == "on" || s == "true" || s == "yes") return 1;
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
    return -1;
}

/* Distinguish an explicit operator-supplied option from provenance tags written by Omni itself. */
bool has_user_flag(const Config& cfg, const char* flag) {
    const auto it = cfg.given.find(flag);
    if (it == cfg.given.end()) return false;
    return it->second.rfind("omni-auto", 0) != 0;
}

/* Sanitize short identifier strings in context so no path separator ever enters /server_info. */
std::string safe_label(const std::string& raw, const char* fallback) {
    if (raw.empty()) return fallback;
    if (raw.find('/') != std::string::npos || raw.find('\\') != std::string::npos)
        return fallback;
    return raw;
}

std::string safe_container_kind(const AutoPolicyContext& ctx) {
    if (ctx.is_omni_container || ctx.container_kind == "omni") return "omni";
    if (ctx.container_kind == "rad" || ctx.container_kind == "checkpoint")
        return ctx.container_kind;
    return "unknown";
}

bool is_rdna4_arch(const std::string& gpu_arch) {
    return gpu_arch.rfind("gfx12", 0) == 0;
}

std::string drafter_label(const AutoPolicyContext& ctx, const Config& cfg) {
    if (ctx.has_dflash2) {
        const int d = cfg.n_spec > 0 ? cfg.n_spec
                                     : (ctx.probe.draft_depth > 0 ? ctx.probe.draft_depth : 0);
        return d > 0 ? ("DFlash2 d=" + std::to_string(d)) : "DFlash2";
    }
    if (ctx.probe.draft_depth > 0) {
        const int d = cfg.n_spec > 0 ? cfg.n_spec : ctx.probe.draft_depth;
        if (ctx.probe.draft_depth_fixed)
            return "block d=" + std::to_string(d);
        return "serial-MTP d=" + std::to_string(d);
    }
    return "none";
}

std::string drafter_kind_only(const AutoPolicyContext& ctx) {
    if (ctx.has_dflash2) return "DFlash2";
    if (ctx.probe.draft_depth > 0)
        return ctx.probe.draft_depth_fixed ? "block" : "serial-MTP";
    return "none";
}

/* Declarative descriptor for read-only Bucket A kernel/runtime env defaults that already default
 * ON in core/kernels. Reflecting them accurately in resolved_defaults keeps logs and /server_info
 * 100% consistent without ever overriding an explicit user env var. */
struct EnvDefaultSpec {
    const char* key;
    const char* env_var;
    const char* alt_env_var;  /* optional secondary env var (e.g. RADIANCE_HC_WRITE_READ) */
    const char* opt_out_hint;
    const char* reason;
};

constexpr EnvDefaultSpec kCoreLosslessEnvDefaults[] = {
    { "spechub-chain",  "RADIANCE_SPECHUB_CHAIN",  nullptr, "RADIANCE_SPECHUB_CHAIN=0",
      "chained spechub coupling/verify ops (bit-exact)" },
    { "ctx-coalesce",   "RADIANCE_CTX_COALESCE",   nullptr, "RADIANCE_CTX_COALESCE=0",
      "coalesced Ctx::play_pass replay (-7 us/step, bit-exact)" },
    { "tier-throttle",  "RADIANCE_TIER_THROTTLE",  nullptr, "RADIANCE_TIER_THROTTLE=0",
      "every-2-step steady-decode heat balance (-13..-15 us/step, bit-exact)" },
};

void record_env_default_on(const EnvDefaultSpec& spec,
                           const EnvLookup& env_fn,
                           ResolvedDefaults* out) {
    const char* raw = get_env(env_fn, spec.env_var);
    if (!raw && spec.alt_env_var) raw = get_env(env_fn, spec.alt_env_var);
    const int tri = parse_env_tri(raw);

    ResolvedDefault e;
    e.key          = spec.key;
    e.base_value   = "on";
    e.opt_out_hint = spec.opt_out_hint;
    e.reason       = spec.reason;
    if (tri == 0) {
        e.value             = "off";
        e.source            = DefaultSource::OptOut;
        e.changed_from_base = true;
        e.reason            = std::string("disabled via ") + spec.opt_out_hint;
    } else if (tri == 1) {
        e.value             = "on";
        e.source            = DefaultSource::LegacyOptinIgnored;
        e.changed_from_base = false;
    } else {
        e.value             = "on";
        e.source            = DefaultSource::DefaultOn;
        e.changed_from_base = false;
    }
    out->entries.push_back(std::move(e));
}

/* ---- Wave-1 Rule: <think>-deferred reasoner grammar (Bucket A1) ---- */
void resolve_defer_think_grammar(bool master_disabled, Config* cfg, ResolvedDefaults* out) {
    const bool user_no  = has_user_flag(*cfg, "--no-defer-think-grammar");
    const bool user_pos = has_user_flag(*cfg, "--defer-think-grammar");
    const bool user_any = user_no || user_pos;

    ResolvedDefault e;
    e.key          = "defer-think-grammar";
    e.base_value   = "off";
    e.opt_out_hint = "--no-defer-think-grammar";

    if (user_any && !cfg->defer_think_grammar) {
        e.value             = "off";
        e.source            = DefaultSource::OptOut;
        e.reason            = "explicitly disabled by user (--no-defer-think-grammar / defer-think-grammar: false)";
        e.changed_from_base = false;
    } else if (user_any && cfg->defer_think_grammar) {
        e.value = "on";
        if (!master_disabled) {
            e.source = DefaultSource::LegacyOptinIgnored;
            e.reason = "already default ON in Omni (-87% GBNF mask walks during <think>, 0 KL drift)";
        } else {
            e.source = DefaultSource::UserOverride;
            e.reason = "explicitly enabled by user while --no-omni-defaults is active";
        }
        e.changed_from_base = true;
    } else if (master_disabled) {
        cfg->defer_think_grammar = false;
        e.value                  = "off";
        e.source                 = DefaultSource::OptOut;
        e.reason                 = "reverted to stock eager grammar via --no-omni-defaults";
        e.changed_from_base      = false;
    } else {
        cfg->defer_think_grammar = true;
        e.value                  = "on";
        e.source                 = DefaultSource::DefaultOn;
        e.reason                 = "-87% GBNF mask walks during <think>, 0 KL drift, 6/6 bit-exact";
        e.changed_from_base      = true;
    }
    out->entries.push_back(std::move(e));
}

/* ---- Wave-1 Rule: Qwen4 Serial MTP optimal operating point (Bucket B3) ----
 * Fires ONLY when:
 *   - !master_disabled
 *   - model_arch == "qwen4exp"
 *   - serial MTP drafter present (!has_dflash2 && probe.draft_depth > 0 && !probe.draft_depth_fixed)
 *   - non-deterministic, non-KLD, non-calib, compatible verify/window modes
 *   - user did NOT explicitly configure drafting (or explicitly opted out of suffix / speculation). */
void resolve_qwen4_serial_mtp(const AutoPolicyContext& ctx,
                              bool master_disabled,
                              Config* cfg,
                              ResolvedDefaults* out) {
    const bool is_qwen4_serial_mtp =
        (ctx.model_arch == "qwen4exp") &&
        !ctx.has_dflash2 &&
        (ctx.probe.draft_depth > 0) &&
        !ctx.probe.draft_depth_fixed;
    if (!is_qwen4_serial_mtp) return;

    const std::string base_nspec = std::to_string(ctx.probe.draft_depth);
    const bool user_nspec      = has_user_flag(*cfg, "--num-speculative-tokens");
    const bool user_suffix     = has_user_flag(*cfg, "--draft-suffix");
    const bool user_suffix_max = has_user_flag(*cfg, "--draft-suffix-max");
    const bool user_draft_other =
        has_user_flag(*cfg, "--draft-depth") ||
        has_user_flag(*cfg, "--draft-window") ||
        has_user_flag(*cfg, "--draft-verify") ||
        has_user_flag(*cfg, "--draft-coupling") ||
        has_user_flag(*cfg, "--spec-ngram");

    const bool mode_blocks_suffix =
        cfg->deterministic || cfg->kld() || cfg->calib() ||
        cfg->spec_ngram > 0 || cfg->draft_verify_block ||
        cfg->draft_window != DraftWindow::Fixed ||
        (!user_nspec && cfg->n_spec == 0);

    const bool user_opted_out_spec = user_nspec && cfg->n_spec == 0;
    const bool user_opted_out_suffix = user_suffix && !cfg->draft_suffix;
    /* Respect explicit manual drafting config (e.g. --num-speculative-tokens 3 alone). */
    const bool user_manual_draft =
        user_draft_other || user_opted_out_spec || user_opted_out_suffix ||
        (user_nspec && !user_suffix);

    const bool auto_eligible = !master_disabled && !mode_blocks_suffix && !user_manual_draft;

    /* 1. num-speculative-tokens */
    {
        ResolvedDefault e;
        e.key          = "num-speculative-tokens";
        e.base_value   = base_nspec;
        e.opt_out_hint = "--num-speculative-tokens " + base_nspec;
        if (user_nspec) {
            e.value = cfg->n_spec < 0 ? base_nspec : std::to_string(cfg->n_spec);
            if (cfg->n_spec == 0) {
                e.source = DefaultSource::OptOut;
                e.reason = "speculation explicitly disabled by user";
            } else if (auto_eligible && cfg->n_spec == 2) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches Qwen4 serial MTP optimal point (d=2 + suffix max=6)";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user drafting depth";
            }
            e.changed_from_base = (e.value != e.base_value);
        } else if (auto_eligible) {
            cfg->n_spec = 2;
            cfg->given["--num-speculative-tokens"] = "omni-auto (qwen4 serial MTP)";
            e.value             = "2";
            e.source            = DefaultSource::AutoModel;
            e.reason            = "Qwen4 serial MTP optimal point (+10..14% c=1..8, 8/8 bit-exact)";
            e.changed_from_base = (e.value != e.base_value);
        } else {
            e.value             = cfg->n_spec < 0 ? base_nspec : std::to_string(cfg->n_spec);
            e.source            = master_disabled ? DefaultSource::OptOut : DefaultSource::BaseDefault;
            e.reason            = master_disabled
                                      ? "reverted to drafter operating point via --no-omni-defaults"
                                      : "drafter operating point";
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
        if (user_opted_out_suffix) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "explicitly disabled by user (--draft-suffix off)";
            e.changed_from_base = false;
        } else if (user_suffix && cfg->draft_suffix) {
            e.value             = "on";
            e.source            = auto_eligible ? DefaultSource::LegacyOptinIgnored
                                                : DefaultSource::UserOverride;
            e.reason            = auto_eligible
                                      ? "already enabled by Qwen4 serial MTP policy (+39.6% file_edit, bit-exact)"
                                      : "explicitly enabled by user";
            e.changed_from_base = true;
        } else if (auto_eligible) {
            cfg->draft_suffix = true;
            cfg->given["--draft-suffix"] = "omni-auto (qwen4 serial MTP)";
            e.value             = "on";
            e.source            = DefaultSource::AutoModel;
            e.reason            = "Qwen4 serial MTP suffix drafting (+10..14% c=1..8, +39.6% file_edit, 8/8 bit-exact)";
            e.changed_from_base = true;
        } else {
            e.value             = "off";
            e.source            = master_disabled ? DefaultSource::OptOut : DefaultSource::BaseDefault;
            e.reason            = master_disabled
                                      ? "disabled via --no-omni-defaults"
                                      : (user_manual_draft ? "kept off because user configured drafting explicitly"
                                                           : "inactive for current execution mode");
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
            if (auto_eligible && cfg->draft_suffix_max == 6) {
                e.source = DefaultSource::LegacyOptinIgnored;
                e.reason = "matches Qwen4 serial MTP policy (max=6 avoids M=8 tile tie-break)";
            } else {
                e.source = DefaultSource::UserOverride;
                e.reason = "explicit user suffix length";
            }
            e.changed_from_base = (e.value != e.base_value);
        } else if (auto_eligible) {
            cfg->draft_suffix_max = 6;
            cfg->given["--draft-suffix-max"] = "omni-auto (qwen4 serial MTP)";
            e.value             = "6";
            e.source            = DefaultSource::AutoModel;
            e.reason            = "avoids M=8 tile tie-break on Qwen4 serial MTP (8/8 bit-exact)";
            e.changed_from_base = true;
        } else {
            e.value             = std::to_string(cfg->draft_suffix_max);
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "stock default suffix length";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }
}

/* ---- Wave-2 Slot (Held for Gate C1): DFlash2 Adaptive Depth + Spec Verify Budget ----
 * Keeping this clean hook makes Wave-2 promotion (d=7 adaptive + spec-verify-budget=32 once C1
 * passes T=0.0 + T=0.6 composition) a 5-line edit while keeping Wave-1 strictly safe. */
void resolve_dflash2_wave2_placeholder(const AutoPolicyContext& ctx,
                                       const Config& cfg,
                                       ResolvedDefaults* out) {
    if (!ctx.has_dflash2) return;

    /* draft-depth (held at fixed in Wave-1) */
    {
        ResolvedDefault e;
        e.key          = "draft-depth";
        e.base_value   = "fixed";
        e.value        = cfg.draft_depth_adaptive ? "adaptive" : "fixed";
        e.opt_out_hint = "--draft-depth fixed";
        const bool given = has_user_flag(cfg, "--draft-depth");
        if (given && cfg.draft_depth_adaptive) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicitly enabled by user (staged for Wave-2 auto-promotion after C1 gate)";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches Wave-1 default (fixed)";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "held at fixed in Wave-1 pending C1 T=0.0+T=0.6 composition gate";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* spec-verify-budget (held at 0 in Wave-1) */
    {
        ResolvedDefault e;
        e.key          = "spec-verify-budget";
        e.base_value   = "0";
        e.value        = std::to_string(cfg.spec_verify_budget);
        e.opt_out_hint = "--spec-verify-budget 0";
        const bool given = has_user_flag(cfg, "--spec-verify-budget");
        if (given && cfg.spec_verify_budget > 0) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicitly enabled by user (staged for Wave-2 auto-promotion after C1 gate)";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches Wave-1 default (0 / off)";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "held at 0 in Wave-1 pending C1 T=0.0+T=0.6 composition gate";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }
}

/* ---- Lossless Hardware / Kernel Env Defaults & Auto-Gates (Read-Only Reflection) ---- */
void resolve_kernel_and_hw_defaults(const AutoPolicyContext& ctx,
                                    const Config& cfg,
                                    const EnvLookup& env_fn,
                                    ResolvedDefaults* out) {
    /* 1. AQL Chained Launches (Bucket A9) */
    {
        const int tri = parse_env_tri(get_env(env_fn, "RADIANCE_AQL_CHAIN"));
        const int eff_spec = cfg.n_spec >= 0 ? cfg.n_spec
                                             : (ctx.probe.draft_depth > 0 ? ctx.probe.draft_depth : 0);
        const bool pays = (ctx.probe.chain_pays == RAD_CHAIN_ALWAYS) ||
                          (eff_spec > 0 && ctx.probe.chain_pays != RAD_CHAIN_NONE);
        const bool backend_chains = (ctx.device_backend == "aql");

        ResolvedDefault e;
        e.key          = "aql-chain";
        e.base_value   = (pays && backend_chains) ? "on" : "off";
        e.opt_out_hint = "RADIANCE_AQL_CHAIN=0";
        if (tri == 0) {
            e.value             = "off";
            e.source            = DefaultSource::OptOut;
            e.reason            = "disabled via RADIANCE_AQL_CHAIN=0";
            e.changed_from_base = (e.base_value != "off");
        } else if (pays && backend_chains) {
            e.value             = "on";
            e.source            = (tri == 1) ? DefaultSource::LegacyOptinIgnored : DefaultSource::AutoHw;
            e.reason            = "AQL chained launches where architecture plugin measured a gain";
            e.changed_from_base = false;
        } else {
            e.value             = "off";
            e.source            = DefaultSource::BaseDefault;
            e.reason            = backend_chains ? "model plugin did not mark chain_pays active"
                                                 : "device backend does not use AQL chaining";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 2. AQL Host Epoch (when on AQL backend or explicitly set) */
    if (ctx.device_backend == "aql" || get_env(env_fn, "RADIANCE_AQL_HOST_EPOCH") != nullptr) {
        constexpr EnvDefaultSpec kHostEpoch = {
            "aql-host-epoch", "RADIANCE_AQL_HOST_EPOCH", nullptr,
            "RADIANCE_AQL_HOST_EPOCH=0",
            "skips redundant host epoch bump on AQL queues (-10..-16 us/step, bit-exact)"
        };
        record_env_default_on(kHostEpoch, env_fn, out);
    }

    /* 3. Core always-on lossless runtime toggles */
    for (const EnvDefaultSpec& spec : kCoreLosslessEnvDefaults)
        record_env_default_on(spec, env_fn, out);

    /* 4. RDNA4 2-tile IQR MoE decode (on gfx12* or when env explicitly set) */
    if (is_rdna4_arch(ctx.gpu_arch) || get_env(env_fn, "RADIANCE_MOE_IQR_RTB2") != nullptr) {
        constexpr EnvDefaultSpec kRtb2 = {
            "moe-iqr-rtb2", "RADIANCE_MOE_IQR_RTB2", nullptr,
            "RADIANCE_MOE_IQR_RTB2=0",
            "2-tile moe_iqr decode on RDNA4 (-15 us/step, bit-exact)"
        };
        record_env_default_on(kRtb2, env_fn, out);
    }

    /* 5. DFlash2 fused activation quant (RADIANCE_DF2_ACT_Q=1) */
    if (ctx.has_dflash2 || get_env(env_fn, "RADIANCE_DF2_ACT_Q") != nullptr) {
        constexpr EnvDefaultSpec kDf2ActQ = {
            "df2-act-q", "RADIANCE_DF2_ACT_Q", nullptr,
            "RADIANCE_DF2_ACT_Q=0",
            "fused gated_had_quant_i8g in DFlash2 (-32..-40 us/step, 0 B VRAM, bit-exact)"
        };
        record_env_default_on(kDf2ActQ, env_fn, out);
    }

    /* 6. DFlash2 layer replication topology gate (RADIANCE_DF2_REPL=0 on TP<=2) */
    if ((ctx.has_dflash2 && ctx.tp > 1) || get_env(env_fn, "RADIANCE_DF2_REPL") != nullptr) {
        const int tri = parse_env_tri(get_env(env_fn, "RADIANCE_DF2_REPL"));
        ResolvedDefault e;
        e.key          = "df2-repl";
        e.base_value   = "off";
        e.opt_out_hint = "RADIANCE_DF2_REPL=1";
        if (tri == 1) {
            e.value             = "on";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicitly enabled via RADIANCE_DF2_REPL=1 (replicates DFlash2 layers across TP)";
            e.changed_from_base = true;
        } else if (tri == 0) {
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

    /* 7. HyperConn gates (when model has multi-stream HC or env explicitly set) */
    const int hc_quant_tri = parse_env_tri(get_env(env_fn, "RADIANCE_HC_QUANT_E4M3"));
    const bool hc_quant_on = (hc_quant_tri == 1);
    if (ctx.has_hc || get_env(env_fn, "RADIANCE_HC_TA24") != nullptr) {
        const int ta24_tri = parse_env_tri(get_env(env_fn, "RADIANCE_HC_TA24"));
        const bool eff_bf16_hc = ctx.has_bf16_hc && !hc_quant_on;
        const bool auto_ta24 = !eff_bf16_hc;

        ResolvedDefault e;
        e.key          = "hc-ta24";
        e.base_value   = auto_ta24 ? "on" : "off";
        e.opt_out_hint = auto_ta24 ? "RADIANCE_HC_TA24=0" : "RADIANCE_HC_TA24=1";
        if (ta24_tri == 0) {
            e.value             = "off";
            e.source            = auto_ta24 ? DefaultSource::OptOut : DefaultSource::LegacyOptinIgnored;
            e.reason            = auto_ta24 ? "disabled via RADIANCE_HC_TA24=0"
                                            : "matches BF16 HC auto-gate (ta=16 avoids -0.78% c=1 regression)";
            e.changed_from_base = auto_ta24;
        } else if (ta24_tri == 1) {
            e.value             = "on";
            e.source            = auto_ta24 ? DefaultSource::LegacyOptinIgnored : DefaultSource::UserOverride;
            e.reason            = auto_ta24 ? "matches E4M3 HC auto-gate (ta=24)"
                                            : "forced ta=24 on BF16 HC via RADIANCE_HC_TA24=1";
            e.changed_from_base = !auto_ta24;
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

    if (ctx.has_hc || get_env(env_fn, "RADIANCE_HC_WREAD") != nullptr ||
        get_env(env_fn, "RADIANCE_HC_WRITE_READ") != nullptr) {
        constexpr EnvDefaultSpec kHcWread = {
            "hc-wread", "RADIANCE_HC_WREAD", "RADIANCE_HC_WRITE_READ",
            "RADIANCE_HC_WREAD=0",
            "fused hc_write+hc_read with CAST/HATS wflush() safety (bit-exact)"
        };
        record_env_default_on(kHcWread, env_fn, out);
    }

    /* 8. .omni embedded default HATS profile (Bucket B8) */
    if (ctx.is_omni_container && ctx.omni_has_default_hats && ctx.probe.control_vector_ok) {
        ResolvedDefault e;
        e.key          = "control-vector";
        e.base_value   = "disabled";
        e.opt_out_hint = "--control-vector disabled";
        if (cfg.control_vector_given || has_user_flag(cfg, "--control-vector")) {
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
}

/* ---- Strict No-Lossy-Defaults & Trade-Off Guardrails (Bucket D — NEVER Auto-Enabled!) ---- */
void resolve_lossy_and_optin_guardrails(const AutoPolicyContext& ctx,
                                        const Config& cfg,
                                        const EnvLookup& env_fn,
                                        ResolvedDefaults* out) {
    /* 1. kv-cache-dtype: strictly lossless bf16 default (T1) */
    {
        ResolvedDefault e;
        e.key            = "kv-cache-dtype";
        e.base_value     = "bf16";
        e.value          = cfg.kv_cache_dtype.empty() ? "bf16" : cfg.kv_cache_dtype;
        e.opt_out_hint   = "--kv-cache-dtype i8";
        e.is_lossy_guard = true;
        const bool given = has_user_flag(cfg, "--kv-cache-dtype");
        if (given && e.value != "bf16") {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit user KV cache dtype override";
            e.changed_from_base = true;
        } else if (given) {
            e.source            = DefaultSource::LegacyOptinIgnored;
            e.reason            = "matches strictly lossless bf16 default";
            e.changed_from_base = false;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly lossless default (No Lossy Defaults)";
            e.changed_from_base = false;
        }
        out->entries.push_back(std::move(e));
    }

    /* 2. state-cache-dtype: strictly lossless f32 default (T2) */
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

    /* 3. hc-quant-e4m3: strictly opt-in (+4.19% True-BF16 KL; T5) */
    const int hcq_tri = parse_env_tri(get_env(env_fn, "RADIANCE_HC_QUANT_E4M3"));
    if (ctx.has_hc || hcq_tri >= 0) {
        ResolvedDefault e;
        e.key            = "hc-quant-e4m3";
        e.base_value     = "off";
        e.opt_out_hint   = "RADIANCE_HC_QUANT_E4M3=1";
        e.is_lossy_guard = true;
        if (hcq_tri == 1) {
            e.value             = "on";
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in lossy E4M3 HC (+4.19% True-BF16 KL)";
            e.changed_from_base = true;
        } else if (hcq_tri == 0) {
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

    /* 5. multilingual-guard: strictly opt-in (-32.5% c=1 TP=2 sync cost; T7).
     * SECURITY: NEVER record the file path in value or reason -- only "on" / "off"! */
    {
        ResolvedDefault e;
        e.key            = "multilingual-guard";
        e.base_value     = "off";
        e.value          = cfg.multilingual_guard.empty() ? "off" : "on";
        e.opt_out_hint   = "--multilingual-guard PATH";
        e.is_lossy_guard = true;
        if (!cfg.multilingual_guard.empty()) {
            e.source            = DefaultSource::UserOverride;
            e.reason            = "explicit opt-in (synchronous readback cost)";
            e.changed_from_base = true;
        } else {
            e.source            = DefaultSource::BaseDefault;
            e.reason            = "strictly opt-in (-32.5% c=1 / -10.9% c=4 TP=2 sync cost)";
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
}

}  /* namespace */

void resolve_auto_defaults(const AutoPolicyContext& ctx,
                           Config* cfg,
                           ResolvedDefaults* out,
                           const EnvLookup& env_fn) {
    if (!cfg || !out) return;
    *out = ResolvedDefaults{};
    out->master_disabled = !cfg->omni_defaults;
    out->ctx             = ctx;
    out->ctx.gpu_arch       = safe_label(ctx.gpu_arch, "unknown");
    out->ctx.device_backend = safe_label(ctx.device_backend, "unknown");
    out->ctx.model_arch     = safe_label(ctx.model_arch, "unknown");
    out->ctx.container_kind = safe_container_kind(ctx);
    if (out->ctx.tp < 1) out->ctx.tp = 1;

    /* Wave-1 rules (strictly proven lossless wins & deterministic hardware/model gates). */
    resolve_defer_think_grammar(out->master_disabled, cfg, out);
    resolve_qwen4_serial_mtp(out->ctx, out->master_disabled, cfg, out);
    resolve_dflash2_wave2_placeholder(out->ctx, *cfg, out);
    resolve_kernel_and_hw_defaults(out->ctx, *cfg, env_fn, out);
    resolve_lossy_and_optin_guardrails(out->ctx, *cfg, env_fn, out);
}

bool evaluate_kv_vram_advisory(const Config& cfg,
                               int64_t resolved_kv_tokens,
                               int64_t effective_max_ctx,
                               ResolvedDefaults* rd) {
    if (!rd) return false;
    if (rd->master_disabled) return false;
    if (cfg.kv_cache_dtype != "bf16") return false;
    if (resolved_kv_tokens <= 0) return false;
    if (resolved_kv_tokens >= kKvAdvisoryTokenThreshold) return false;

    /* Avoid duplicate advisory if called more than once. */
    for (const PolicyAdvisory& a : rd->advisories)
        if (a.key == "kv-cache-dtype") return false;

    char buf[384];
    if (effective_max_ctx > 0 && resolved_kv_tokens < effective_max_ctx) {
        std::snprintf(buf, sizeof buf,
                      "lossless bf16 KV fits %lld tokens (< %lld threshold and < %lld max-model-len); "
                      "pass --kv-cache-dtype i8 for ~2x capacity (slightly lossy; never auto-enabled)",
                      (long long)resolved_kv_tokens,
                      (long long)kKvAdvisoryTokenThreshold,
                      (long long)effective_max_ctx);
    } else {
        std::snprintf(buf, sizeof buf,
                      "lossless bf16 KV fits %lld tokens (< %lld); "
                      "pass --kv-cache-dtype i8 for ~2x capacity (slightly lossy; never auto-enabled)",
                      (long long)resolved_kv_tokens,
                      (long long)kKvAdvisoryTokenThreshold);
    }
    rd->advisories.push_back({ "kv-cache-dtype", std::string(buf) });
    return true;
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
        const double vram_gib = (double)ctx.min_card_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        const double host_gib = (double)ctx.host_mem_avail_bytes / (1024.0 * 1024.0 * 1024.0);
        if (ctx.min_card_vram_bytes > 0) {
            std::snprintf(hw, sizeof hw,
                          "[omni-defaults]   hardware : %s x%d (%.2f GiB/card, TP=%d, P2P=%s, host_avail=%.1f GiB)",
                          ctx.gpu_arch.c_str(), ctx.tp, vram_gib, ctx.tp,
                          ctx.p2p_ok ? "on" : "off", host_gib);
        } else {
            std::snprintf(hw, sizeof hw,
                          "[omni-defaults]   hardware : %s (%s, TP=%d, host_avail=%.1f GiB)",
                          ctx.gpu_arch.c_str(), ctx.device_backend.c_str(), ctx.tp, host_gib);
        }
        lines.emplace_back(hw);
    }

    /* Model line */
    {
        Config dummy;
        const std::string drf = drafter_label(ctx, dummy);
        std::string hc_tag;
        if (ctx.has_hc) hc_tag = ctx.has_bf16_hc ? ", bf16-hc" : ", e4m3-hc";
        std::string hats_tag;
        if (ctx.is_omni_container && ctx.omni_has_default_hats) hats_tag = ", embedded-hats";
        lines.push_back("[omni-defaults]   model    : " + ctx.model_arch +
                        " (." + ctx.container_kind + hc_tag + hats_tag +
                        ", drafter=" + drf + ")");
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
    c["min_card_vram_mib"] = ctx.min_card_vram_bytes > 0
                                 ? (ctx.min_card_vram_bytes >> 20)
                                 : (int64_t)0;
    c["model_arch"]        = ctx.model_arch;
    c["drafter"]           = drafter_kind_only(ctx);
    c["container_kind"]    = ctx.container_kind;
    root["context"]        = std::move(c);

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

    return root.dump();
}

}  /* namespace rad::omni */

#endif  /* RAD_OMNI_ONLY */
