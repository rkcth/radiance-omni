/* head_screen.h -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * Track A1: 3-Bit Lloyd-Max (group=128) lm_head screening -> exact Top-K (K <= 256)
 * full-precision rescoring.
 *
 * Architecture-agnostic core integration:
 *   - Declares auxiliary ops (head_screen_pack_3bit_g128, head_screen_top256_3bit_g128,
 *     logits_gemm_indexed) right behind any eligible trunk `logits_gemm` writing `Program::logits_buf`,
 *     requiring ZERO edits to individual architecture plugins.
 *   - Packs the 3-bit shadow head once at load time right after `load_weights()`.
 *   - Per-step decision logic (`evaluate_head_screen_step`) fails closed to full exact `logits_gemm`
 *     whenever grammar/logprobs/KLD/large-M/logit_bias/top_k>K/coupled-or-tree-verify apply.
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include "rad_core.h"

#include <cstdint>
#include <vector>

namespace rad {

class Builder;
struct StepPlan;

struct HeadScreenDeclareOpts {
    HeadScreenMode mode   = HeadScreenMode::Off;
    int            k      = 256;
    int            max_m  = 16;
};

/* Declares 3-bit Lloyd-Max screening + indexed exact rescoring ops/buffers for eligible trunk
 * `logits_gemm` ops in `b.program()`. Never fails startup if an arch/encoding is ineligible:
 * logs an informative note and leaves `logits_gemm` untouched. */
int head_screen_declare(Builder& b, const HeadScreenDeclareOpts& opts);

/* Pure, unit-testable per-step eligibility + extra_idx (draft token) staging decision.
 * Opt-in Top-K exact-rescore mode (default --head-screen off): when enabled, restricts active
 * candidate support to the exact Top-K (default 256) rescored logits when top_k == 0 or <= K,
 * and fails closed (`active = false`) whenever exact full-vocab logits are required (grammar,
 * logprobs, KLD record/ref, score_rows, think_exit_forced, mguard, logit modifiers, top_k > K,
 * non-greedy/tree/coupled/ahead speculative verification, or M > max_m). */
struct HeadScreenStepQuery {
    HeadScreenMode mode                   = HeadScreenMode::Off;
    bool           site_ready             = false;
    int32_t        k                      = 256;
    int32_t        max_m                  = 16;
    int32_t        max_extra              = 8;
    int64_t        n_out                  = 0;
    int            draft_pass             = 0;
    int            enc                    = 0;
    int            gen                    = 0;
    bool           score_only             = false;
    bool           has_score_rows         = false;
    bool           embedding              = false;
    bool           kld_record             = false;
    bool           kld_ref                = false;
    bool           head_screen_eval       = false;
    bool           draft_coupling         = false;
    bool           ahead_step             = false;
    bool           has_think_or_loop_bias = false;
    bool           has_think_exit_forced  = false;
    bool           has_mguard             = false;
    bool           has_ahead_pending_guard = false;
};

struct HeadScreenRowReq {
    int32_t        first_row             = 0;
    int32_t        n_spec                = 0;
    int32_t        n_probs               = -1;     /* >= 0 => logprobs requested */
    int32_t        top_k                 = 0;
    bool           is_greedy             = false;
    bool           has_unknown_req       = false;
    bool           has_logit_modifier    = false;
    bool           has_grammar           = false;
    bool           grammar_lazy          = false;
    bool           grammar_constraining  = false;
    bool           has_tree_verify       = false;
    bool           device_only_drafts    = false;
    const int32_t* host_draft_tokens     = nullptr;
};

struct HeadScreenStepDecision {
    bool                 active    = false;
    bool                 has_extra = false;
    const char*          bypass_reason = nullptr;
    /* Flattened [n_out * max_extra] global token IDs (-1 for unused slots), populated only when
     * active && has_extra. */
    std::vector<int32_t> extra_ids;
};

HeadScreenStepDecision evaluate_head_screen_step(const HeadScreenStepQuery& q,
                                                 const HeadScreenRowReq* rows,
                                                 size_t n_reqs);

}  /* namespace rad */

#endif  /* RAD_OMNI_ONLY */
