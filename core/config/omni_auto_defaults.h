/* omni_auto_defaults.h -- Radiance Omni Smart Auto-Defaults & Opt-Out Policy Resolver.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Strictly enforces:
 *   1. No Lossy Defaults (AGENTS.md §2): never auto-enables lossy quant/cache/wire modes.
 *   2. Deterministic, zero-inference policy from (GPU arch, VRAM, TP, Model, RadArchProbe).
 *   3. Clean 4-tier precedence:
 *        Explicit User Opt-Out / Override (opt-out | user-override)
 *          > Legacy Opt-In already covered by default (legacy-optin-ignored)
 *          > Omni Auto-Policy (default-on | auto-model | auto-hw)
 *          > Base Default (base-default)
 *   4. Zero host filesystem paths leaked in startup logs or /server_info["resolved_defaults"].
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include "rad_core.h"
#include "rad_builder.h"   /* RadArchProbe */

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rad::omni {

/* Post-VRAM-budget read-only advisory threshold for lossless bf16 KV cache. */
constexpr int64_t kKvAdvisoryTokenThreshold = 32768;

enum class DefaultSource : uint8_t {
    BaseDefault        = 0,  /* "base-default"         -- stock base default */
    DefaultOn          = 1,  /* "default-on"           -- Wave-1 proven lossless default ON */
    AutoModel          = 2,  /* "auto-model"           -- model arch / drafter / .omni container */
    AutoHw             = 3,  /* "auto-hw"              -- GPU arch / VRAM / TP / P2P topology */
    UserOverride       = 4,  /* "user-override"        -- explicit CLI / YAML / env override */
    OptOut             = 5,  /* "opt-out"              -- explicit --no-* / =false / =off / =0 */
    LegacyOptinIgnored = 6,  /* "legacy-optin-ignored" -- explicit legacy opt-in matching active default */
};

const char* default_source_name(DefaultSource s);

/* One resolved policy entry for startup logs and /server_info["resolved_defaults"].
 * All fields hold only canonical key names, scalar values, enum labels, and flag hints --
 * NEVER host filesystem paths or secrets. */
struct ResolvedDefault {
    std::string   key;
    std::string   value;
    std::string   base_value;
    DefaultSource source = DefaultSource::BaseDefault;
    std::string   reason;
    std::string   opt_out_hint;
    bool          changed_from_base = false;
    bool          is_lossy_guard    = false;
};

/* Read-only hardware, topology, and model snapshot gathered in Engine::declare() before
 * drafting / chaining / placement resolution. Contains zero filesystem paths. */
struct AutoPolicyContext {
    std::string  gpu_arch;             /* e.g. "gfx1201", "sm_120", "host" */
    std::string  device_backend;       /* "aql", "cuda", "host" */
    int64_t      min_card_vram_bytes  = 0;
    int64_t      host_mem_avail_bytes = 0;
    int          tp                   = 1;
    bool         p2p_ok               = false;

    std::string  model_arch;           /* meta.arch_id, e.g. "qwen4exp", "qwen35", "deepseek41" */
    std::string  container_kind;       /* "rad", "omni", "checkpoint", "unknown" (never a path) */
    bool         is_omni_container     = false;
    bool         omni_has_default_hats = false;
    bool         has_dflash2           = false;
    int          dflash2_kv_heads      = 0;
    bool         has_hc                = false;  /* model uses multi-stream HyperConn (n_hc > 1) */
    bool         has_bf16_hc           = false;  /* HC mixing matrices stored as BF16 (not E4M3) */
    RadArchProbe probe{};
};

/* Non-destructive advisory (e.g., VRAM-pressure hint for opt-in i8 KV -- NEVER auto-applied). */
struct PolicyAdvisory {
    std::string key;
    std::string message;
};

struct ResolvedDefaults {
    bool                         master_disabled = false;
    AutoPolicyContext            ctx{};
    std::vector<ResolvedDefault> entries;
    std::vector<PolicyAdvisory>  advisories;

    const ResolvedDefault*   find(const std::string& key) const;
    std::vector<std::string> format_startup_lines() const;
    std::string              format_startup_block() const;
    /* RFC-8259 JSON object for /server_info["resolved_defaults"] (zero host paths or secrets). */
    std::string              to_json() const;
};

/* Optional environment lookup override for deterministic, race-free CPU unit testing.
 * Null falls back to std::getenv. */
using EnvLookup = std::function<const char*(const char*)>;

/* Wave-1 deterministic resolver: mutates unset fields of `cfg` per Tier 1..4 precedence
 * (when !master_disabled), records provenance in `cfg->given`, and fills `out`.
 * Pure CPU function -- safe to call with synthetic AutoPolicyContext in unit tests. */
void resolve_auto_defaults(const AutoPolicyContext& ctx,
                           Config* cfg,
                           ResolvedDefaults* out,
                           const EnvLookup& env_fn = nullptr);

/* Post-vram_budget_resolve / configure_kv READ-ONLY advisory check.
 * NEVER mutates `cfg` or switches kv-cache-dtype away from lossless bf16!
 * Appends a PolicyAdvisory to `rd->advisories` and returns true when lossless bf16 KV fits
 * fewer than kKvAdvisoryTokenThreshold (32768) tokens. */
bool evaluate_kv_vram_advisory(const Config& cfg,
                               int64_t resolved_kv_tokens,
                               int64_t effective_max_ctx,
                               ResolvedDefaults* rd);

}  /* namespace rad::omni */

#endif  /* RAD_OMNI_ONLY */
