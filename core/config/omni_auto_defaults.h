/* omni_auto_defaults.h -- Radiance Omni Smart Auto-Defaults & Opt-Out Policy Resolver.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Strictly enforces:
 *   1. Verified-Only Per-Model KV Policy (Wave-2): kv-cache-dtype="i8" is ONLY promoted
 *      when empirically verified via True-BF16 KLD + long-context NIAH (e.g. qwen4exp).
 *      KV-sensitive models (e.g. Inkling-2) are explicitly pinned lossless "bf16",
 *      untested models default safely to "bf16", and deterministic/KLD/calib/capture
 *      modes NEVER auto-switch KV cache or auto-enable drafting. All unverified lossy
 *      tweaks (hc-quant-e4m3, tp-wire=wht6, state-cache-dtype=f16sr) stay strictly opt-in OFF.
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

#include "config/omni_model_profiles.h"
#include "gen_config.h"
#include "mem/vram_budget.h"
#include "rad_core.h"
#include "rad_builder.h"   /* RadArchProbe */

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rad::omni {

/* Post-VRAM-budget read-only advisory threshold for lossless bf16 KV cache. */
constexpr int64_t kKvAdvisoryTokenThreshold = 32768;

/* OMNI-ONLY v3.1.0 VRAM-tier, activation-arena, & Zero-YAML context/concurrency guard constants. */
constexpr int64_t kVram16GbTierBytes        = 18ll << 30;  /* <= 18 GiB/card => 16 GB VRAM tier */
constexpr int64_t kVram32GbTierMinBytes     = 28ll << 30;  /* >= 28 GiB/card => 32 GB+ VRAM tier (18..28 => 24 GB tier) */
constexpr int64_t kVram32GbTierMaxBytes     = 36ll << 30;  /* <= 36 GiB/card => 24-32 GB VRAM tier */
constexpr int64_t kVram80GbTierMinBytes     = 80ll << 30;  /* >= 80 GiB/card => 96 GB+ VRAM tier (RTX PRO 6000 / H100) */
constexpr int64_t kTightKvHeadroomBytes     =  6ll << 30;  /* < 6 GiB remaining after static weights on 32 GB tp=1 / 16 GB vision offload */
constexpr int64_t kTightStatic16GbBytes     = 10ll << 30;  /* legacy constant retained for ABI/test clarity; superseded by kLiveTightHeadroomBytes */
constexpr int64_t kLiveTightHeadroomBytes   =  9ll << 29;  /* 4.5 GiB live headroom: (free_vram - static_weights) < 4.5 GiB -> max_tok=256, mm_max_patches=2048 */
constexpr int64_t kLiveLayerOffloadBytes    =  3ll << 29;  /* 1.5 GiB live headroom: static_weights > free_vram - 1.5 GiB -> auto layer_offload tiering */
constexpr int64_t kBaseGpuHeadroomMiB       = 96;          /* stock default Config::gpu_headroom_mib */
constexpr int64_t kLiveLayerOffloadReserveMiB = 1536;      /* 1.5 GiB live reserve via --gpu-headroom-mib when dense layer_offload engages */
constexpr int64_t kMaxTok16GbCap            = 512;         /* shrinks activation arena ~7.5x (~4.35 GiB -> ~536 MiB) on 16 GB cards */
constexpr int64_t kMaxTok16GbTightStaticCap = 256;         /* tight-static 16 GB (>= 10 GiB static): halves logits+GDN arena (~0.85 -> ~0.42 GiB) */
constexpr int64_t kBaseMmMaxPatches         = 16384;       /* stock default --mm-max-patches when a vision tower is present */
constexpr int64_t kMmMaxPatches16GbTightCap = 2048;        /* tight-static (< 4.5 GiB headroom): cuts ViT activation+staging (~1.40 -> ~0.18 GiB) */
constexpr int64_t kMmMaxPatchesMultiAgentCap = 4096;       /* multi-agent (max_num_seqs >= 4, roomy cards): caps 4K-token image stalls while keeping 100% IDE OCR */
constexpr int64_t kMmMaxPatchesMultiAgentMinSeqs = 4;      /* concurrency threshold for multi-agent mm-max-patches guardrail */
constexpr int64_t kVisionKvFloorMinTokens   = 32768;       /* minimum safe KV token floor preserved before placing vision tower in VRAM */
constexpr int64_t kVisionKvFloorPerSeqTokens = 8192;       /* per-sequence safe KV token floor preserved before placing vision tower in VRAM */
constexpr int64_t kVisionVramSafetyMarginBytes = 3ll << 29; /* 1.5 GiB extra headroom above KV floor + runtime overhead required for VRAM vision placement */
constexpr int64_t kVisionRamPolicyMinTotalBytes = 56ll << 30; /* 56 GiB total RAM threshold (32 GB reports ~31.1 GiB, 64 GB reports ~62-64 GiB) */
constexpr int64_t kVisionVramDirectMinBytes     = 22ll << 30; /* >= 22 GiB VRAM (24 GB+ GPUs) keeps vision tower in VRAM */
constexpr int64_t kDesktopTightRamMaxBytes      = 36ll << 30; /* <= 36 GiB total RAM desktop host threshold for host-headroom clamping */
constexpr int64_t kBaseHostHeadroomMiB          = 4096;       /* stock default Config::host_headroom_mib */
constexpr int64_t kHostHeadroomFloorMiB         = 512;        /* safe auto host-headroom-mib floor on tight <= 36 GiB desktop hosts */

constexpr int64_t kBaseMaxNumSeqs           = 256;         /* stock base --max-num-seqs */
constexpr int64_t kMaxSeqs16Gb              = 2;           /* <= 18 GiB/card */
constexpr int64_t kMaxSeqs24Gb              = 4;           /* (18, 28) GiB/card (24 GB tier) */
constexpr int64_t kMaxSeqs32Gb              = 8;           /* >= 28 GiB/card (32 GB+ tier) */

constexpr int64_t kMaxCtx16GbCap            = 32768;       /* <= 18 GiB/card */
constexpr int64_t kMaxCtx24GbCap            = 65536;       /* (18, 28) GiB/card */
constexpr int64_t kMaxCtx32GbCap            = 131072;      /* [28, 80) GiB/card */
constexpr int64_t kMaxCtx80GbCap            = 262144;      /* >= 80 GiB/card (96 GB RTX PRO 6000 / H100) */
constexpr int64_t kMaxCtxStepFloor          = 8192;        /* step-down floor (clamped to model_n_ctx_train) */
constexpr int64_t kPleNgramDefaultBytes     = 40ll << 30;  /* conservative 40 GiB fallback when PLE n-gram table size is unprobed */
constexpr int64_t kPleNgramRamHeadroomBytes = 24ll << 30;  /* host RAM headroom required above PLE n-gram table to keep RAM placement */

enum class DefaultSource : uint8_t {
    BaseDefault        = 0,  /* "base-default"         -- stock base default */
    DefaultOn          = 1,  /* "default-on"           -- proven lossless default ON */
    AutoModel          = 2,  /* "auto-model"           -- verified model profile / drafter / .omni container */
    AutoHw             = 3,  /* "auto-hw"              -- GPU arch / VRAM / TP / P2P topology */
    UserOverride       = 4,  /* "user-override"        -- explicit CLI / YAML / env override */
    OptOut             = 5,  /* "opt-out"              -- explicit --no-* / =false / =off / =0 */
    LegacyOptinIgnored = 6,  /* "legacy-optin-ignored" -- explicit legacy opt-in matching active default */
};

const char* default_source_name(DefaultSource s);

/* Detected storage dtype of layer-0 HyperConn mixing weights (never guessed when unknown). */
enum class HcDtype : uint8_t {
    Unknown = 0,
    Bf16    = 1,
    E4m3    = 2,
};

/* Ordered list of container/checkpoint tensor names probed to detect HyperConn mixing dtype
 * (.rad/.omni canonical names first, then HF safetensors and GGUF names). */
const std::vector<const char*>& hc_probe_weight_names();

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

/* Resolved Wave-2 per-model profile summary for startup logs and /server_info["resolved_defaults"].
 * Populated strictly from static compiled profile metadata (zero host paths or secrets). */
struct ResolvedModelProfile {
    bool                  matched        = false;
    std::string           profile_id     = "generic";
    std::string           display_name   = "Generic (untested)";
    KvTestStatus          kv_test_status = KvTestStatus::UntestedSafeBf16;
    std::string           kv_cache_dtype = "bf16";
    std::string           kv_evidence;
    std::string           active_backend         = "none";
    std::string           verified_i64r_backends = "none";
    std::string           verified_i6r_backends  = "none";
    std::string           verified_i4r_backends  = "none";
    std::string           kv_fallback_reason;
    ModelSamplingDefaults recommended_sampling{};
    std::string           sampling_evidence;
    SamplingParams        effective_sampling{};
};

/* Read-only hardware, topology, and model snapshot gathered in Engine::declare() before
 * drafting / chaining / placement resolution. Contains zero filesystem paths. */
struct AutoPolicyContext {
    std::string  gpu_arch;             /* e.g. "gfx1201", "sm_120", "host" */
    std::string  device_backend;       /* from rad::device_backend_name(): "aql", "cuda", "hip", "host" */
    int          n_cards                  = 0; /* actual rank device count (0 => fallback to tp) */
    int64_t      min_card_vram_bytes      = 0; /* total physical VRAM of smallest rank card */
    int64_t      min_card_free_vram_bytes = -1; /* live free/claimable VRAM per card after headroom & co-resident models (< 0 => fallback to min_card_vram_bytes) */
    int          vram_co_resident         = -1; /* per-card occupancy probe (< 0 => infer from min_card_free/min_card_vram; 0 => solo; 1 => co-resident/capped) */
    int64_t      host_mem_total_bytes     = 0; /* total physical host RAM (MemTotal / GlobalMemoryStatusEx; 0 => unprobed) */
    int64_t      host_mem_avail_bytes     = 0; /* raw OS MemAvailable */
    int64_t      host_mem_usable_bytes    = -1; /* usable host RAM after cgroup/host_margin/fleet headroom & host pools (< 0 => fallback to host_mem_avail_bytes) */
    bool         fleet_managed            = false; /* true when running inside multi-model Fleet broker */
    bool         is_unified_memory        = false; /* true when any rank reports RadDeviceProps::unified != 0 */
    int          tp                       = 1;
    bool         p2p_ok               = false;

    std::string  model_arch;           /* meta.arch_id, e.g. "qwen4exp", "inkling2", "gemma4" */
    std::string  model_name;           /* meta.name (non-path fallback only; never logged/serialized) */
    int64_t      model_head_dim               = 0;  /* meta.head_dim (or n_embd/n_head when 0) */
    int64_t      model_gqa                    = 0;  /* effective per-rank GQA ratio (after TP head replication) */
    int64_t      model_n_ctx_train            = 0;  /* meta.n_ctx_train (native training context; 0 => unknown) */
    int64_t      static_weight_bytes_per_card = -1; /* estimated resident non-expert GPU weight bytes per card (< 0 => unknown; excludes vision tower when tower_placement == Ram) */
    int64_t      draft_weight_bytes_per_card  = 0;  /* estimated optional speculative drafter weight bytes per card (subset of static_weight_bytes_per_card when drafter active) */
    int64_t      expert_weight_bytes_per_card = 0;  /* estimated routed MoE expert bytes per card (0 => dense) */
    int64_t      vision_tower_bytes_per_card  = 0;  /* active unsharded encoder tower bytes per card whenever media is enabled (0 => no tower / media off) */
    int64_t      vision_tower_sharded_bytes_per_card = 0; /* subset of vision_tower_bytes_per_card that is TP-sharded (each rank pins its own shard; 0 on all currently shipped RAD_SHARD_NONE arch encoders, with resolve_table_placement() / broker pin_for() enforcing post-declare WeightFootprint::tower_sharded) */
    int          vision_tower_present         = -1; /* -1 => infer from vision_tower_bytes_per_card > 0; 0 => no active vision encoder (text-only/audio-only/no decoder); 1 => active vision encoder */
    bool         static_weights_include_vision = true; /* true when static_weight_bytes_per_card includes vision_tower_bytes_per_card */
    int64_t      embed_bytes_per_card         = 0;  /* estimated RAM-placed token embedding bytes per card (0 => VRAM / tied / none) */
    int64_t      ple_ngram_bytes              = 0;  /* exact probed unsharded PLE n-gram table bytes from container/checkpoint (0 => conservative 40 GiB fallback) */
    int64_t      kv_bytes_per_tok_bf16        = 0;  /* estimated per-card paged KV bytes/tok at bf16 (scaled by resolved kv_cache_dtype; 0 => unknown) */
    int64_t      kv_draft_bytes_per_tok       = 0;  /* estimated per-card unbounded drafter KV bytes/tok (unscaled by target kv_cache_dtype; 0 => bounded/none) */
    int64_t      kv_fixed_bytes_per_seq       = 0;  /* estimated per-card fixed linear/conv state bytes per seq (0 => none/unknown) */
    int64_t      kv_window_bytes_per_seq_bf16 = 0;  /* estimated per-card sliding-window KV bytes per seq at bf16 (scaled by resolved kv_cache_dtype; 0 => none) */
    int64_t      kv_window_tokens             = 0;  /* sliding-window length in tokens (0 => unknown/none; mirrors KVManager::window_blocks_for_tokens) */
    int64_t      est_overhead_bytes_per_card  = 0;  /* optional fixed card overhead override (arena+staging+queues+drift; <= 0 => tier default) */
    bool         has_kv_i8_ops                = true;  /* backend supports i8 kv_store + attn_paged across active KV groups */
    bool         has_kv_i6r_ops               = false; /* backend supports rotated i6r across active KV groups */
    bool         has_kv_i64r_ops              = false; /* backend supports rotated asymmetric i6-4r across active KV groups (OMNI-ONLY) */
    bool         has_kv_i4r_ops               = false; /* backend supports rotated i4r across active KV groups */
    bool         has_gemma4_prokv_ops         = false; /* device backend + dense h512 v_from_k=1 model geometry support Gemma-4 PRO-KV i6-4r (OMNI-ONLY) */
    std::string  kv_i8_probe_fail_reason;              /* exact missing op/group reason when !has_kv_i8_ops (zero paths) */
    std::string  kv_i6r_probe_fail_reason;             /* exact missing op/group reason when !has_kv_i6r_ops (zero paths) */
    std::string  kv_i64r_probe_fail_reason;            /* exact missing op/group reason when !has_kv_i64r_ops (zero paths) */
    std::string  kv_i4r_probe_fail_reason;             /* exact missing op/group reason when !has_kv_i4r_ops (zero paths) */
    std::string  gemma4_prokv_probe_fail_reason;       /* exact missing op/geometry reason when !has_gemma4_prokv_ops (zero paths) */
    bool         is_embedding_model           = false; /* true for non-causal embedding/reranker/classifier models (never cap max_tok) */
    std::string  container_kind;       /* "rad", "omni", "checkpoint", "unknown" (never a path) */
    bool         is_omni_container     = false;
    bool         omni_has_default_hats = false;
    bool         has_dflash2           = false;
    bool         dflash2_is_causal     = false; /* DFlash2 drafter attention is causal (is_causal=1) */
    bool         dflash2_arch_allows_couple = true; /* false when arch plugin declares no coupled MTP planes for this DFlash2 variant (e.g. mistrallarge5 non-tlwu TensorFold) */
    bool         has_dflash2_act_i8    = false; /* rotated-int8 DFlash2 + gated_had_quant_i8g kernel available */
    int          dflash2_kv_heads      = 0;
    bool         has_hc                = false; /* model uses multi-stream HyperConn (n_hc > 1) */
    HcDtype      hc_dtype              = HcDtype::Unknown;
    bool         has_hc_wread_kernel   = false; /* loaded kernel library registers hc_write_read */
    bool         has_gemm_multi_kernel = false; /* loaded kernel library registers gemm_nt_q_multi */
    bool         has_dflash_conv_fused = false; /* loaded kernel library registers dflash_conv_had_quant_i8g/add_rmsnorm */
    bool         has_qsa_fused_tail    = false; /* loaded kernel library registers qsa_work_bkey_tail */
    bool         has_spechub_device    = false; /* loaded kernel library registers device spechub rows */
    bool         has_dflash_couple_ops = false; /* loaded kernel library registers dflash_couple_propose + mtp_couple_verify */
    bool         has_mlguard_gpu_ops   = false; /* loaded kernel library registers sample_mguard_gate + sample_mguard_apply */
    bool         has_bw_pdl_kernel     = false; /* loaded CUDA libbw plugin supports Hopper/Blackwell PDL (RADIANCE_BW_PDL) */
    bool         has_bw_kv_raw8_kernel = false; /* loaded CUDA libbw plugin supports raw 8-bit KV SMEM staging (RADIANCE_BW_KV_RAW8) */
    bool         has_moe_iqr_kernel    = false; /* loaded kernel library registers moe_iqr */

    /* File/container sampling metadata snapshot (read-only; origin is a canonical safe label
     * in {"", "generation-config", "sidecar", "container", "checkpoint"}, NEVER a path). */
    GenSampling  file_sampling{};
    std::string  file_sampling_origin;

    RadArchProbe probe{};
};

/* Non-destructive advisory (e.g., VRAM-pressure hint for opt-in i8 KV on untested models). */
struct PolicyAdvisory {
    std::string key;
    std::string message;
};

struct ResolvedDefaults {
    bool                         master_disabled         = false;
    bool                         mode_blocks_kv_advisory = false; /* deterministic/KLD/calib/cvec-capture */
    int                          effective_n_spec        = 0;
    AutoPolicyContext            ctx{};
    ResolvedModelProfile         model_profile{};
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

/* Wave-1 + Wave-2 deterministic resolver: mutates unset fields of `cfg` per Tier 1..4
 * precedence (when !master_disabled), records provenance in `cfg->given`, and fills `out`.
 * Pure CPU function -- safe to call with synthetic AutoPolicyContext in unit tests. */
void resolve_auto_defaults(const AutoPolicyContext& ctx,
                           Config* cfg,
                           ResolvedDefaults* out,
                           const EnvLookup& env_fn = nullptr);

/* Post-vram_budget_resolve / configure_kv READ-ONLY advisory check.
 * NEVER mutates `cfg`!
 * Appends a PolicyAdvisory to `rd->advisories` and returns true only when:
 *   - !rd->master_disabled
 *   - cfg.kv_cache_dtype == "bf16" (never emits a redundant i8 advisory if i8 is already active!)
 *   - rd->model_profile.kv_test_status != KvTestStatus::PinnedBf16Sensitive (never nudges i8
 *     on empirically KV-sensitive models like Inkling-2!)
 *   - lossless bf16 KV fits fewer than kKvAdvisoryTokenThreshold (32768) tokens AND has a
 *     real shortfall relative to effective_max_ctx (when effective_max_ctx > 0). */
bool evaluate_kv_vram_advisory(const Config& cfg,
                               int64_t resolved_kv_tokens,
                               int64_t effective_max_ctx,
                               ResolvedDefaults* rd);

/* Pure-CPU effective toggle resolvers for HATS Per-Route Sampling & Client-Tools Neutral
 * Pass-Through (shared by Engine, Server, resolve_auto_defaults, and unit tests). */
bool hats_route_sampling_effective(const Config& cfg, bool has_cast);
bool hats_tools_neutral_effective(const Config& cfg);

/* Pure-CPU effective toggle resolvers for v3.3.0 Arm B2-Net Thinking-Only Loop Breaker &
 * Universal Remaining-Budget Safety Net (shared by Engine, resolve_auto_defaults, and tests). */
bool think_loop_breaker_effective(const Config& cfg, bool cvec_capture = false);
bool think_safety_net_effective(const Config& cfg, bool cvec_capture = false);

/* Post-declare reflection refresh: synchronizes opt-in Bucket D entries whose effective runtime
 * activation is finalized during Engine::declare() (after resolve_auto_defaults):
 *   - cognitive-softshield (loaded from CLI or .hats manifest and bound to layer tap)
 *   - loop-breaker (disabled if no tokenizer vocabulary is available)
 *   - grammar-jump-forward (disabled by bring-up or post-declare fallback)
 *   - mlguard-gpu (0 = CPU fallback/disabled, 1 = active)
 *   - hats-route-sampling / hats-tools-neutral (synchronized with actual loaded CAST HATS state)
 * Never records host filesystem paths. */
void refresh_post_declare_defaults(const Config& cfg,
                                   bool softshield_active,
                                   bool softshield_from_hats,
                                   const std::string& loop_breaker_mode,
                                   bool grammar_jump_active,
                                   ResolvedDefaults* rd,
                                   int mlguard_gpu_live_state = -1,
                                   int hats_cast_loaded = -1); /* -1 = unchanged, 0 = no CAST, 1 = CAST loaded */

/* Post-plan reflection refresh: synchronizes entries if Engine::plan() / resolve_table_placement()
 * falls back an omni-auto vision-tower RAM offload to VRAM or re-steps an omni-auto max-model-len
 * so startup logs and /server_info["resolved_defaults"] stay 100% truthful. */
void refresh_post_plan_defaults(const Config& cfg,
                                bool vision_fell_back_to_vram,
                                int64_t final_max_ctx,
                                ResolvedDefaults* rd,
                                bool host_pool_reverted = false);

/* Result of checking whether an omni-auto max-model-len must step down to fit exact VramFacts
 * in Engine::plan() (before broker_->grant() or vram_budget_resolve()). */
struct PlanRestepResult {
    bool                   stepped        = false;
    int64_t                old_ctx        = 0;
    int64_t                new_ctx        = 0;
    int64_t                new_kv_floor   = 0;
    bool                   new_kv_streams = false;
    std::vector<VramFacts> new_facts;
};

using PlanCandProbeFn = std::function<bool(int64_t cand,
                                           Config* trial_cfg,
                                           std::vector<VramFacts>* trial_facts,
                                           int64_t* cand_kv_floor,
                                           bool* cand_kv_streams)>;

/* Pure transactional max-model-len re-step selector used by Engine::plan().
 * Immediate O(1) no-op (returns stepped=false without invoking probe_cand) whenever:
 *   - !model_eligible (media generators with gen_rows > 0, embedding/reranker models)
 *   - model_n_ctx_train <= 0
 *   - user explicitly set --max-model-len
 *   - !cfg.omni_defaults, cfg.kv_resident > 0 (declare()-baked kv_resolve blocks),
 *     deterministic, kld, calib, or cvec capture is active
 *   - cur_ctx <= kMaxCtxStepFloor
 *   - vram_budget_trial returns RAD_E_INVAL (let vram_budget_resolve report invalid flags)
 *   - current context already fits VramBudget (and vram_budget_need <= trial_base_cfg.vram_claim
 *     when check_fleet_need is true). */
PlanRestepResult plan_restep_max_ctx(const Config& cfg,
                                     int64_t model_n_ctx_train,
                                     bool model_eligible,
                                     bool cvec_cap,
                                     const Config& trial_base_cfg,
                                     const std::vector<VramFacts>& check_facts,
                                     int64_t kv_floor,
                                     bool check_fleet_need,
                                     const PlanCandProbeFn& probe_cand);

}  /* namespace rad::omni */

#endif  /* RAD_OMNI_ONLY */
