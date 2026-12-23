/* derive.cpp -- the derivation table, one row per name.
 */
#include "derive.h"

#include "cvec.h"
#include "npack_runtime.h"
#include "rad_core.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace rad {

/* ------------------------------------------------------------------ seq_start_index */
/* [n_seq+1] -- where each sequence's tokens begin in this step's flat token array, and the total.
 * A copy of cu_seqlens, so a plugin can name it as an operand instead of reaching into RadBatch. */
static int d_seq_start_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    int64_t n = in.n_seq + 1;
    if (n > cap) return RAD_E_FULL;
    std::memcpy(out, in.cu_seqlens, (size_t)n * sizeof(int32_t));
    *n_out = n;
    return RAD_OK;
}

/* ------------------------------------------------------------------ conv_state_index */
/* [n_seq] -- the conv state cache entry this sequence's update reads from.
 *
 * The conv state is a rolling window of `width-1 + num_spec` entries read at the slot the last
 * accepted token left, so a speculative rejection moves the read offset instead of recomputing
 * (spec §10). Base is the sequence's state slot; offset is the cursor the scheduler advances by
 * 1 + num_accepted per verify. Both live in request bookkeeping, hence a scheduler derivation. */
static int d_conv_state_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.n_seq > cap) return RAD_E_FULL;
    if (!in.conv_slot) return RAD_E_STATE;
    const int32_t W = in.conv_window > 0 ? in.conv_window : 1;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t)i];
        int32_t slot = in.conv_slot[i];
        out[i] = slot < 0 ? -1 : (int32_t)(slot * W + (e.conv_cursor % W));
    }
    *n_out = in.n_seq;
    return RAD_OK;
}

/* ------------------------------------------------------- the linear-state chunk walk */
/* Chunked linear-attention kernels tile each sequence in fixed chunks from the sequence's own
 * origin, not the step's token array. A chunk never crosses a sequence boundary, and interior
 * boundaries land on absolute multiples of the chunk length, or the carried recurrent state would
 * be that of a partial tile. Prefill chunks already end on the quantum (geometry.h); the walk is
 * still needed because a mixed step's decode rows start at arbitrary positions. */
template <bool WantSeq>
static int chunk_walk(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    const int64_t C = in.state_chunk > 0 ? in.state_chunk : 1;
    int64_t k = 0;

    if (!WantSeq) {
        if (cap < 1) return RAD_E_FULL;
        out[k++] = 0;
    }
    for (int64_t i = 0; i < in.n_seq; ++i) {
        int64_t b = in.cu_seqlens[i], e = in.cu_seqlens[i + 1];
        if (e <= b) continue;
        int64_t p0 = in.positions[b];
        /* First interior boundary: the next absolute multiple of C strictly after p0. */
        int64_t next = ((p0 / C) + 1) * C;
        for (int64_t abs = next; abs < p0 + (e - b); abs += C) {
            if (k >= cap) return RAD_E_FULL;
            out[k++] = WantSeq ? (int32_t)i : (int32_t)(b + (abs - p0));
        }
        if (k >= cap) return RAD_E_FULL;
        out[k++] = WantSeq ? (int32_t)i : (int32_t)e;
    }
    *n_out = k;
    return RAD_OK;
}

/* [n_chunks+1] token indices: chunk c covers [out[c], out[c+1]). out[0] is 0 and the last entry is
 * n_tok, like cu_seqlens. */
static int d_state_chunk_bounds(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return chunk_walk<false>(in, out, cap, n_out);
}

/* [n_chunks] -- which sequence each chunk belongs to. Derivable from the bounds, but one shared
 * pass here saves a per-chunk search in every layer. */
static int d_state_chunk_seq(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return chunk_walk<true>(in, out, cap, n_out);
}

/* ------------------------------------------------------- projection_on_rows */
/* [n_tok] -- whether each token's residual stream takes the control vector this step.
 *
 * The switch itself is a per-request choice (SamplingParams::use_control_vector) and the step
 * kernel reads one row's flag, so the mask is expanded here once per step from the plan rather
 * than searched per layer: an architecture issues one projection op after every block's write, and
 * a per-layer search over the sequence bounds would repeat on every one of them.
 *
 * All zeros is the ordinary model, byte for byte: the op skips a zero row without writing, so a
 * request that did not ask for the vector computes what it computes with no vector loaded. */
static int d_projection_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    int max_pass = 1;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        if (e.req && e.req->sp.use_control_vector) {
            if (e.req->cvec_on3) max_pass = 3;
            else if (e.req->cvec_on2 && max_pass < 2) max_pass = 2;
        }
    }
    if (max_pass == 1) {
        if (in.n_tok > cap) return RAD_E_FULL;
        std::memset(out, 0, (size_t) in.n_tok * sizeof(int32_t));
        for (int64_t i = 0; i < in.n_seq; ++i) {
            const StepEntry& e = in.plan->e[(size_t) i];
            /* +(1 + offset) for project, -(1 + offset) for add, 0 for stock. */
            int32_t on = 0;
            if (e.req && e.req->sp.use_control_vector) {
                const int32_t mag = 1 + e.req->cvec_offset;
                on = e.req->cvec_add ? -mag : mag;
            }
            const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
            for (int64_t k = b; k < end && k < in.n_tok; ++k) out[k] = on;
        }
        *n_out = in.n_tok;
        return RAD_OK;
    }

    /* Multi-pass layout [3, max_tok]: row 0 = pass 1, row 1 = pass 2, row 2 = pass 3. */
    const int64_t stride = cap / 3;
    if (stride < in.n_tok || (cap % 3) != 0) return RAD_E_FULL;
    std::memset(out, 0, (size_t) ((int64_t)(max_pass - 1) * stride + in.n_tok) * sizeof(int32_t));
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        int32_t on1 = 0, on2 = 0, on3 = 0;
        if (e.req && e.req->sp.use_control_vector) {
            const int32_t mag1 = 1 + e.req->cvec_offset;
            on1 = e.req->cvec_add ? -mag1 : mag1;
            if (e.req->cvec_on2) {
                const int32_t mag2 = 1 + e.req->cvec_offset2;
                on2 = e.req->cvec_add2 ? -mag2 : mag2;
            }
            if (e.req->cvec_on3) {
                const int32_t mag3 = 1 + e.req->cvec_offset3;
                on3 = e.req->cvec_add3 ? -mag3 : mag3;
            }
        }
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            out[k] = on1;
            if (max_pass >= 2) out[stride + k] = on2;
            if (max_pass >= 3) out[2 * stride + k] = on3;
        }
    }
    *n_out = (int64_t)(max_pass - 1) * stride + in.n_tok;
    return RAD_OK;
}

/* [6, max_tok] -- extended layout when conditional projection is available on the model:
 *   rows 0..2: identical to projection_on_rows (pass 1..3 offset/mode switch)
 *   rows 3..5: optional per-pass conditional flag `((slot & 0xFF) << 16) | ((card & 0xFF) << 8) | phase`
 *     0 = unconditional (fast path)
 *     phase 1 = early prefill token (pos < prompt_len - 1 -> skip, 0.0 perturbation)
 *     phase 2 = last prompt token   (pos == prompt_len - 1 -> probe at condition_layer, then project if active)
 *     phase 3 = decode / verify     (pos >= prompt_len -> project if latched active) */
static int d_projection_on_rows_cond(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    const int64_t stride = cap / 6;
    if (stride < in.n_tok || (cap % 6) != 0) return RAD_E_FULL;
    static const bool trace = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    int max_pass = 1;
    bool any_cond = false;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        if (e.req && e.req->sp.use_control_vector) {
            if (e.req->cvec_on3) max_pass = 3;
            else if (e.req->cvec_on2 && max_pass < 2) max_pass = 2;
            if (e.req->cvec_cond_slot >= 0 || e.req->cvec_rank2 ||
                (e.req->cvec_on2 && (e.req->cvec_cond_slot2 >= 0 || e.req->cvec_rank2_2)) ||
                (e.req->cvec_on3 && (e.req->cvec_cond_slot3 >= 0 || e.req->cvec_rank2_3)))
                any_cond = true;
        }
    }
    const int total_rows = any_cond ? (3 + max_pass) : max_pass;
    std::memset(out, 0, (size_t) ((int64_t)(total_rows - 1) * stride + in.n_tok) * sizeof(int32_t));
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        const Request* r = e.req;
        if (!r || !r->sp.use_control_vector) continue;
        const int32_t mag1 = 1 + r->cvec_offset;
        const int32_t on1 = r->cvec_add ? -mag1 : mag1;
        const int32_t on2 = r->cvec_on2 ? (r->cvec_add2 ? -(1 + r->cvec_offset2) : (1 + r->cvec_offset2)) : 0;
        const int32_t on3 = r->cvec_on3 ? (r->cvec_add3 ? -(1 + r->cvec_offset3) : (1 + r->cvec_offset3)) : 0;
        const int32_t cs[3] = {
            r->cvec_cond_slot,
            r->cvec_on2 ? r->cvec_cond_slot2 : -1,
            r->cvec_on3 ? r->cvec_cond_slot3 : -1
        };
        const int64_t prompt_len = (int64_t) r->prompt.size();
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            out[k] = on1;
            if (max_pass >= 2) out[stride + k] = on2;
            if (max_pass >= 3) out[2 * stride + k] = on3;
            if (!any_cond || e.card < 0 || e.card >= 256 || !in.positions) continue;
            const int64_t pos = in.positions[k];
            const int32_t ph = (prompt_len <= 0)
                ? 3
                : (pos < prompt_len - 1 ? 1 : (pos == prompt_len - 1 ? 2 : 3));
            for (int p = 0; p < max_pass; ++p) {
                if (cs[p] < 0) continue;
                out[(int64_t)(3 + p) * stride + k] =
                    ((cs[p] & 0xFF) << 16) | ((e.card & 0xFF) << 8) | ph;
                if (trace && ph == 2 && in.cond_proj_trace)
                    in.cond_proj_trace->push_back(((cs[p] & 0xFF) << 16) | (e.card & 0xFF));
            }
        }
    }
    *n_out = (int64_t)(total_rows - 1) * stride + in.n_tok;
    return RAD_OK;
}

/* ------------------------------------------------------- cast_on_rows */
static ReasoningSpan effective_cast_reasoning(const Request* r, const CastRuntimeConfig& cfg) {
    if (!r) return ReasoningSpan{};
    ReasoningSpan s = r->sp.reasoning;
    /* Priority matches Stage-2 `cast_think_exit_resolve_span`:
     * explicit bundle override > request span > auto-resolved engine default. */
    if (cfg.explicit_reasoning.has_close_seq()) {
        s.copy_close_from(cfg.explicit_reasoning, /*update_single=*/true);
    } else if (!s.has_close_seq() && cfg.default_reasoning.has_close_seq()) {
        s.copy_close_from(cfg.default_reasoning, /*update_single=*/true);
    }
    if (cfg.explicit_reasoning.effective_open_len() > 0) {
        s.copy_open_from(cfg.explicit_reasoning, /*update_single=*/true);
    } else if (s.effective_open_len() <= 0 && cfg.default_reasoning.effective_open_len() > 0) {
        s.copy_open_from(cfg.default_reasoning, /*update_single=*/true);
    }
    return s;
}

/* [n_tok] -- per-token CAST routing/phase code: 0 for non-CAST or unsteered early prefill tokens;
 * `(scale_q8 << 20) | (turn_ctx << 16) | (card << 8) | also_out_bit | fact_bit | post_tool_bit | pt_bit | phase`
 * where scale_q8 (0 = 1.0f, else scale_q8/128.0f), turn_ctx (bits 16..19 = 4-bit CastTurnContext when
 * has_route_ctx_masks), card (bits 8..15 = 0..255), bit 4 (`0x10`) = per_token_route, bit 5 (`0x20`) =
 * post_tool turn, bit 6 (`0x40`) = factorized_output_route, bit 7 (`0x80`) = route_also_output, and phase is:
 *   1 = ROUTE_PREFILL_LAST     (Thinking ON prefill-last -> latch route on GPU at router_layer)
 *   2 = THINK_EARLY            (inside <think>, body <= think_ramp_start or < think_after)
 *   3 = THINK_LATE             (inside <think>, ramping or >= think_ramp_end / think_after)
 *   4 = OUTPUT                 (after </think>, or thinking disabled)
 *   5 = ROUTE_PREFILL_LAST_OUT (Thinking OFF prefill-last -> latch route AND steer OUTPUT post-router)
 *   6 = REROUTE_THINK_CLOSE    (</think> token when reroute_on_think_close -> re-latch route AND steer OUTPUT post-router)
 *   7 = ROUTE_OUTPUT_ONLY      (Cold multi-turn prefill at last_user_end_tok -> latch OUTPUT_ROUTE only, zero steering)
 *   8 = PREFILL_SUFFIX_OUT     (Thinking OFF prefill suffix `pos >= prompt_len - prefill_suffix_k` -> steer OUTPUT post-router without routing race)
 *   9 = PREFILL_SUFFIX_THINK   (Thinking ON  prefill suffix `pos >= prompt_len - prefill_suffix_k` -> steer THINK_EARLY post-router without routing race) */
static int d_cast_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.n_tok > cap) return RAD_E_FULL;
    std::memset(out, 0, (size_t) in.n_tok * sizeof(int32_t));
    /* Speculative drafter passes (serial MTP / block DFlash2) share the trunk's BatchBuilder but
     * do not run trunk CAST routing; skip early so they never clear seeds, touch out_route_valid_seq,
     * or leak phantom CastRouteEvents onto the next trunk step. */
    if (in.plan && in.plan->draft_pass != 0) {
        *n_out = in.n_tok;
        return RAD_OK;
    }
    static const bool trace = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    CastRuntimeConfig cfg = in.cast_cfg ? *in.cast_cfg : CastRuntimeConfig{};
    cfg.sanitize();
    if (cfg.out_route_seeds) cfg.out_route_seeds->clear();
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        const Request* r = e.req;
        if (!r || !r->use_cast || cast_steer_suppressed(*r, cfg.suppress_steer_on_tools) ||
            e.card < 0 || e.card >= 256)
            continue;
        const int64_t prompt_len = (int64_t) r->prompt.size();
        if (prompt_len <= 0) continue;

        /* HATS Phase 2: factorized OUTPUT_ROUTE persistence across role:tool turns (and
         * assistant-continued prefills, which must never overwrite the user-turn cache). */
        const bool fact_on = cfg.factorized_output_route;
        const bool last_is_tool = (r->cast_turn_ctx & kCastTurnCtxLastRoleTool) != 0u;
        const bool last_is_user = r->cast_last_role_is_user;
        bool out_valid_for_seq = false;
        if (fact_on) {
            if (cfg.out_route_valid_seq) {
                if (e.is_prefill && e.ctx_len == 0) cfg.out_route_valid_seq[e.card] = 0;
                out_valid_for_seq = (cfg.out_route_valid_seq[e.card] == e.seq && e.seq != 0);
            }
            if (e.is_prefill && !last_is_user && !out_valid_for_seq &&
                cfg.out_route_cache && r->cast_last_user_hash != 0) {
                int32_t persisted = -1;
                if (cfg.out_route_cache->get(r->cast_last_user_hash, &persisted)) {
                    if (cfg.out_route_seeds)
                        cfg.out_route_seeds->push_back(CastOutRouteSeed{ e.card, e.seq, persisted });
                    if (cfg.out_route_valid_seq) cfg.out_route_valid_seq[e.card] = e.seq;
                    out_valid_for_seq = true;
                }
            }
        }
        const int64_t cold_user_pos =
            (fact_on && e.is_prefill && last_is_tool && !out_valid_for_seq &&
             r->cast_last_user_end_tok >= 0 &&
             (int64_t) r->cast_last_user_end_tok < prompt_len - 1)
                ? (int64_t) r->cast_last_user_end_tok
                : -1;

        bool is_post_tool = false;
        if (cfg.post_tool_token >= 0) {
            const size_t scan_start = r->prompt.size() > 256 ? r->prompt.size() - 256 : 0;
            for (size_t pi = scan_start; pi < r->prompt.size(); ++pi) {
                if (r->prompt[pi] == cfg.post_tool_token) { is_post_tool = true; break; }
            }
        }
        const int32_t post_tool_bit = is_post_tool ? 0x20 : 0;

        int32_t dec_base_phase = 4;  /* OUTPUT default */
        int64_t think_body = 0;
        bool in_think = false;
        bool just_closed_think = false;
        size_t output_start = 0;
        ReasoningSpan rspan = effective_cast_reasoning(r, cfg);
        if (rspan.has_close_seq()) {
            if (!rspan.starts_open && !reasoning_prompt_closed_think(r->prompt, rspan) &&
                reasoning_prompt_starts_open(r->prompt, rspan))
                rspan.starts_open = true;
            ReasoningCount rc;
            rc.start(rspan);
            size_t lead_frame_end = 0;
            for (size_t oi = 0; oi < r->output.size(); ++oi) {
                const auto prev_st = rc.st;
                const uint8_t prev_om = rc.open_matched;
                rc.push(rspan, r->output[oi]);
                if (prev_st == ReasoningCount::Lead && prev_om == 0 &&
                    rspan.frame >= 0 && r->output[oi] == rspan.frame) {
                    lead_frame_end = oi + 1;
                }
                if (rc.st == ReasoningCount::Done) {
                    if (prev_st == ReasoningCount::Think) {
                        output_start = oi + 1;
                        if (oi + 1 == r->output.size()) just_closed_think = true;
                    } else {
                        /* Lead -> Done: reply never entered <think>; preserve r->output[lead_frame_end..]
                         * so direct code fences / <tool_call> at token 0 are never skipped! */
                        output_start = lead_frame_end;
                    }
                    break;
                }
            }
            if (rc.st == ReasoningCount::Think) {
                in_think = true;
                think_body = rc.body;
            } else if (rc.st == ReasoningCount::Lead && r->output.empty() && rspan.starts_open) {
                in_think = true;
                think_body = 0;
            }
        }
        /* Guard 2: token-level markdown code-fence & <tool_call> OUTPUT steering suspension.
         * Recomputed from committed `r->output[output_start..end)` on every step (no speculative
         * rollback state desync; non-tree steps are exact and device-ahead / tree steps fall back
         * safely to committed state). */
        const bool use_fence_guard =
            !in_think && cfg.suspend_in_code_fences &&
            cfg.fence_vocab && !cfg.fence_vocab->flags.empty();
        CastFenceState initial_fence{};
        CastFenceState committed_fence{};
        CastFenceState chain_fence{};
        CastFenceState replay_fence{};
        size_t replay_fed = output_start;
        int32_t chain_fed = 0;
        if (use_fence_guard) {
            if (!r->cast_continued_text.empty()) {
                /* Raw decoded prefill text always scans text `<tool_call>`/`</tool_call>` too,
                 * even on single-token-tool models (Qwen) where token IDs are not present here. */
                initial_fence.feed_text(r->cast_continued_text);
            }
            committed_fence = initial_fence;
            for (size_t oi = output_start; oi < r->output.size(); ++oi)
                committed_fence.feed_token(r->output[oi], *cfg.fence_vocab);
            chain_fence = committed_fence;
            replay_fence = initial_fence;
        }
        /* Never dereference host `e.draft` / `e.draft_parent` on device-ahead pipelined steps
         * (`e.dev == true`) or prefill entries (`e.is_prefill`): host draft buffers still hold
         * step T's stale/uninitialized proposals before step T commits! */
        const bool use_host_draft = !e.dev && !e.is_prefill;
        const int32_t* draft_toks = use_host_draft ? (e.draft ? e.draft : r->draft) : nullptr;
        const int32_t  raw_dlen   = use_host_draft ? (e.draft ? e.n_draft : r->n_draft) : 0;
        const int32_t  draft_len  = (e.n_spec > 0) ? std::min(raw_dlen, e.n_spec) : 0;
        const int32_t* draft_par  = (use_host_draft && in.plan->spec_is_tree)
                                        ? (e.draft ? e.draft_parent : r->draft_parent)
                                        : nullptr;
        const int64_t committed_last = prompt_len + (int64_t) r->output.size() - 1;
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        int64_t first_draft_k = -1;
        const int64_t suffix_start = (cfg.prefill_suffix_k > 0)
            ? std::max<int64_t>(0, prompt_len - (int64_t) cfg.prefill_suffix_k)
            : prompt_len;
        bool step_has_prefill_last = false;
        if (cfg.prefill_suffix_k > 0 || cold_user_pos >= 0) {
            for (int64_t k = b; k < end && k < in.n_tok; ++k) {
                if (in.positions[k] == prompt_len - 1) { step_has_prefill_last = true; break; }
            }
        }
        bool cold_user_routed_here = false;
        const bool prefill_fence_suspended = use_fence_guard && initial_fence.suspended();
        /* Opt-in Cognitive Soft-Shield factor s in [0, 1] for this sequence (0 when OFF,
         * prefilling/recomputing after KV preemption, or unobserved). Composes strictly
         * conservatively with Guard 1 & Guard 2 on decode OUTPUT rows. */
        float softshield_s = 0.0f;
        if (!e.is_prefill && !in_think && cfg.softshield_by_card && cfg.softshield_card_seq &&
            e.card >= 0 && e.card < 256 &&
            cfg.softshield_card_seq[e.card] == e.seq) {
            const float raw_s = cfg.softshield_by_card[e.card];
            if (std::isfinite(raw_s) && raw_s > 0.0f)
                softshield_s = std::min(raw_s, 1.0f);
        }
        auto apply_softshield_scale = [&](int32_t* ph, int32_t* sq) {
            if (softshield_s <= 0.0f || *ph == 0) return;
            /* Full suppression (s >= 1 - 0.5/128): zero out OUTPUT steering, while preserving
             * prefill-last route latching by downgrading phase 5 -> phase 1. */
            if (softshield_s >= 1.0f - (0.5f / 128.0f)) {
                *ph = (*ph == 5) ? 1 : 0;
                *sq = 0;
                return;
            }
            const float base_sc = (*sq > 0) ? ((float)(*sq) / 128.0f) : 1.0f;
            const float eff_sc  = base_sc * (1.0f - softshield_s);
            const long long q   = std::llround((double) eff_sc * 128.0);
            if (q <= 0) {
                *ph = (*ph == 5) ? 1 : 0;
                *sq = 0;
            } else {
                *sq = (int32_t) std::clamp<long long>(q, 1, 1023);
            }
        };
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            const int64_t pos = in.positions[k];
            int32_t phase = 0;
            int32_t scale_q8 = 0;  /* 0 => 1.0f (v1 compatible) */
            int32_t also_out_bit = 0;
            if (pos < prompt_len - 1) {
                if (cold_user_pos >= 0 && pos == cold_user_pos) {
                    /* Cold multi-turn tool request: latch OUTPUT_ROUTE at the end of the last
                     * role:user turn without steering prompt tokens or touching THINK_ROUTE. */
                    phase = 7;
                    out_valid_for_seq = true;
                    cold_user_routed_here = true;
                    if (cfg.out_route_valid_seq) cfg.out_route_valid_seq[e.card] = e.seq;
                    if (!step_has_prefill_last && r->cast_last_user_hash != 0 && in.cast_route_events) {
                        in.cast_route_events->push_back(CastRouteEvent{
                            e.card, r->id, /*notify_sink=*/false, /*cache_output_route=*/true,
                            /*log_route=*/false, r->cast_last_user_hash, r->cast_turn_ctx });
                    }
                } else {
                    if (cfg.prefill_suffix_k <= 0 || !step_has_prefill_last || pos < suffix_start)
                        continue;
                    if (!in_think && prefill_fence_suspended) continue;
                    /* Uncached prefill suffix token in the chunk that routes at `prompt_len - 1`:
                     * steered ONLY post-router (layers >= router_layer) via phase 8 (OUTPUT) or
                     * phase 9 (THINK_EARLY), skipping shared prefix tokens `< prompt_len - K`. */
                    phase = in_think ? 9 : 8;
                    if (!in_think && std::fabs(cfg.prefill_out_boost - 1.0f) > 1e-4f) {
                        scale_q8 = (int32_t) std::clamp<long long>(
                            std::llround((double) cfg.prefill_out_boost * 128.0), 1, 1023);
                    }
                    if (!in_think) apply_softshield_scale(&phase, &scale_q8);
                }
            } else if (pos == prompt_len - 1) {
                /* When thinking is OFF (!in_think) and assistant prefill did not end inside an open
                 * code/tool fence, prefill-last predicts decode token 0 (OUTPUT), so use phase 5 to
                 * route at router_layer AND steer OUTPUT on layers >= router_layer. Otherwise use
                 * phase 1 (route-only, no OUTPUT steer). */
                const bool steer_prefill_last = !in_think && !prefill_fence_suspended;
                phase = steer_prefill_last ? 5 : 1;
                if (steer_prefill_last && std::fabs(cfg.prefill_out_boost - 1.0f) > 1e-4f) {
                    scale_q8 = (int32_t) std::clamp<long long>(
                        std::llround((double) cfg.prefill_out_boost * 128.0), 1, 1023);
                }
                if (steer_prefill_last) apply_softshield_scale(&phase, &scale_q8);
                bool cache_out = false;
                if (fact_on) {
                    /* Write OUTPUT_ROUTE here when ending on role:user OR as safe fallback when
                     * no valid persisted/cold OUTPUT_ROUTE exists for this seq (prevents stale
                     * route leakage across card reuse). Preserve OUTPUT_ROUTE when last_is_tool
                     * and out_valid_for_seq is already true! */
                    if (last_is_user || !out_valid_for_seq) {
                        also_out_bit = 0x80;
                        if (cfg.out_route_valid_seq) cfg.out_route_valid_seq[e.card] = e.seq;
                        out_valid_for_seq = true;
                        cache_out = (last_is_user && r->cast_last_user_hash != 0);
                    } else if (cold_user_routed_here && r->cast_last_user_hash != 0) {
                        cache_out = true;
                    }
                }
                if ((trace || cfg.report_route_to_sink || cache_out || cfg.route_sampling ||
                     cfg.track_loop_base_route) &&
                    in.cast_route_events) {
                    in.cast_route_events->push_back(CastRouteEvent{
                        e.card, r->id, r->sink != nullptr, cache_out,
                        /*log_route=*/true, r->cast_last_user_hash, r->cast_turn_ctx,
                        /*apply_route_sampling=*/cfg.route_sampling });
                }
            } else if (!in_think) {
                bool fence_suspended = false;
                if (use_fence_guard) {
                    if (pos == committed_last) {
                        fence_suspended = committed_fence.suspended();
                    } else if (pos < committed_last) {
                        /* Replayed committed output token (e.g., hybrid checkpoint replay):
                         * advance incremental replay_fence cursor in O(L) total across the step. */
                        const size_t upto = (size_t) std::max<int64_t>(0, pos - prompt_len);
                        const size_t lim_oi = std::min(upto + 1, r->output.size());
                        if (lim_oi < replay_fed) {
                            replay_fence = initial_fence;
                            replay_fed = output_start;
                        }
                        while (replay_fed < lim_oi) {
                            replay_fence.feed_token(r->output[replay_fed], *cfg.fence_vocab);
                            ++replay_fed;
                        }
                        fence_suspended = replay_fence.suspended();
                    } else if (draft_toks && draft_len > 0) {
                        if (first_draft_k < 0) first_draft_k = k;
                        const int32_t d_idx = (int32_t)(k - first_draft_k);
                        if (d_idx >= 0 && d_idx < draft_len) {
                            if (!draft_par) {
                                while (chain_fed <= d_idx) {
                                    chain_fence.feed_token(draft_toks[chain_fed], *cfg.fence_vocab);
                                    ++chain_fed;
                                }
                                fence_suspended = chain_fence.suspended();
                            } else {
                                /* Tree draft: walk parent chain back to root (0 = committed anchor),
                                 * matching batch.cpp / cvec.h out-of-range fallback to chain parent. */
                                int32_t anc[RAD_SCHED_MAX_SPEC];
                                int na = 0;
                                int32_t cur = d_idx;
                                while (cur >= 0 && cur < draft_len && na < RAD_SCHED_MAX_SPEC) {
                                    anc[na++] = cur;
                                    int32_t p = draft_par[cur];
                                    if (p < 0 || p >= cur + 1) p = cur;
                                    if (p == 0) break;
                                    cur = p - 1;
                                }
                                CastFenceState tree_fence = committed_fence;
                                for (int ai = na - 1; ai >= 0; --ai)
                                    tree_fence.feed_token(draft_toks[anc[ai]], *cfg.fence_vocab);
                                fence_suspended = tree_fence.suspended();
                            }
                        } else {
                            fence_suspended = committed_fence.suspended();
                        }
                    } else {
                        fence_suspended = committed_fence.suspended();
                    }
                }
                if (cfg.reroute_on_think_close && just_closed_think && pos == committed_last) {
                    phase = 6;
                    if (fact_on && last_is_user) also_out_bit = 0x80;
                    if ((trace || cfg.route_sampling) && in.cast_route_events) {
                        in.cast_route_events->push_back(CastRouteEvent{
                            e.card, r->id, false, false, true,
                            r->cast_last_user_hash, r->cast_turn_ctx,
                            /*apply_route_sampling=*/cfg.route_sampling });
                    }
                } else {
                    phase = fence_suspended ? 0 : dec_base_phase;  /* 0 = suspended inside code/tool block; 4 = OUTPUT */
                    if (phase == 4) apply_softshield_scale(&phase, &scale_q8);
                }
            } else {
                /* OMNI-ONLY: Stage-1 brevity-expert steering override while a thinking loop is
                 * inside its grace window (forces full-strength mapped THINK phase on this card). */
                if (!e.is_prefill && cfg.think_loop_steer_phase_by_card &&
                    cfg.think_loop_steer_seq_by_card &&
                    cfg.think_loop_steer_seq_by_card[e.card] == e.seq &&
                    (cfg.think_loop_steer_phase_by_card[e.card] == 2 ||
                     cfg.think_loop_steer_phase_by_card[e.card] == 3)) {
                    phase = cfg.think_loop_steer_phase_by_card[e.card];
                    scale_q8 = 0;
                } else {
                    const int64_t extra = std::max<int64_t>(0, pos - committed_last);
                    const int64_t tb = think_body + extra;
                    if (cfg.think_ramp_end > cfg.think_ramp_start) {
                        if (tb <= cfg.think_ramp_start) {
                            phase = 2;
                        } else if (tb >= cfg.think_ramp_end) {
                            phase = 3;
                        } else {
                            phase = 3;
                            const double frac = (double)(tb - cfg.think_ramp_start) /
                                                (double)(cfg.think_ramp_end - cfg.think_ramp_start);
                            scale_q8 = (int32_t) std::clamp<long long>(std::llround(frac * 128.0), 1, 128);
                        }
                    } else {
                        phase = (tb < cfg.think_after) ? 2 : 3;
                    }
                }
            }
            if (phase == 0) continue; /* Leave exact 0 in out[k] for suspended / inactive rows */
            const int32_t pt_bit   = cfg.per_token_route ? 0x10 : 0;
            const int32_t tl_bit   = post_tool_bit;
            const int32_t fact_bit = fact_on ? 0x40 : 0;
            const int32_t ctx_bits = cfg.has_route_ctx_masks
                                         ? ((int32_t)(r->cast_turn_ctx & kCastTurnCtxMask) << 16)
                                         : 0;
            out[k] = ((scale_q8 & 0x3FF) << 20) | ctx_bits | ((e.card & 0xFF) << 8) |
                     also_out_bit | fact_bit | tl_bit | pt_bit | (phase & 0xF);
        }
    }
    *n_out = in.n_tok;
    return RAD_OK;
}

/* ------------------------------------------------------- prefill_tail */
/* Queries keep their order within each sequence, so a compact suffix attends to precisely
 * the same keys (the causal kernels align Q to the end of K). Scoring can repeat sampled
 * rows and append them out of order. Leave the logits gather's original indices intact. */
template<bool anchors>
static int d_prefill_tail(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* produced) {
    *produced = 0;
    const auto& p = *in.plan;
    if (p.phase == RAD_PHASE_DECODE || p.draft_pass || p.n_seq_decode == in.n_seq) return RAD_OK;
    if (cap < 1) return RAD_E_FULL;
    *produced = 1;
    out[0] = 0;
    if (!in.n_out) return RAD_OK;
    std::vector<uint8_t> keep((size_t)in.n_tok, 0);
    for (int64_t j = 0; j < in.n_out; ++j) {
        const int32_t r = in.out_ids[j];
        if (r < 0 || r >= in.n_tok) return RAD_E_INVAL;
        keep[(size_t)r] = 1;
    }
    /* Every decode row, sampled or not: the compact pass reads its rows [0, DT) as the batch's
     * decode rows (block table, seqused, the stable instance), so they stay whole and in place
     * in both variants (the plugin checks it: hyv4flash.cpp, tail_keeps_decode). */
    std::fill_n(keep.begin(), std::min<int64_t>(p.n_tok_decode, in.n_tok), (uint8_t)1);
    if (anchors) {
        for (int64_t s = p.n_seq_decode; s < in.n_seq; ++s)
            if (in.cu_seqlens[s + 1] > in.cu_seqlens[s])
                keep[(size_t)(in.cu_seqlens[s + 1] - 1)] = 1;
    }
    const int64_t m = std::count(keep.begin(), keep.end(), (uint8_t)1);
    out[0] = (int32_t)m;
    if (m == in.n_tok) return RAD_OK;
    const int64_t size = 4 + 2 * in.n_seq - p.n_seq_decode + (in.rope_pos ? 5 : 2) * m;
    if (size + (in.ckpt_cut ? 3 : 0) > cap) return RAD_E_FULL;
    int32_t* cu = out + 2;
    int32_t* pf_cu = cu + in.n_seq + 1;
    int32_t* ids = pf_cu + in.n_seq - p.n_seq_decode + 1;
    int32_t* pos = ids + m;
    cu[0] = 0;
    int n = 0;
    for (int64_t s = 0; s < in.n_seq; ++s) {
        for (int r = in.cu_seqlens[s]; r < in.cu_seqlens[s + 1]; ++r) {
            if (!keep[(size_t)r]) {
                if (n != cu[s]) { out[0] = (int32_t)in.n_tok; return RAD_OK; }
                continue;
            }
            ids[n] = r;
            pos[n] = in.positions[r];
            if (in.rope_pos)
                for (int j = 0; j < 3; ++j)
                    pos[(j + 1) * m + n] = in.rope_pos[j * in.n_tok + r];
            ++n;
        }
        cu[s + 1] = n;
    }
    out[1] = cu[p.n_seq_decode];
    for (int64_t i = p.n_seq_decode; i <= in.n_seq; ++i)
        pf_cu[i - p.n_seq_decode] = cu[i] - out[1];
    *produced = size;
    if (in.ckpt_cut) {
        /* A checkpoint cut belongs to a single prefill sequence. Translate it from
         * original rows into that sequence's retained suffix. */
        out[size] = 0;
        out[size + 1] = (int32_t)std::clamp<int64_t>(in.ckpt_cut - ids[0], 0, m);
        out[size + 2] = (int32_t)m;
        *produced += 3;
    }
    return RAD_OK;
}

/* ------------------------------------------------------- draft_cvec srows derivations (OMNI-ONLY) */
#ifdef RAD_OMNI_ONLY
static_assert(CastRuntimeConfig::kDraftCvecSlotCap == kCvecMaxSlots,
              "CastRuntimeConfig::kDraftCvecSlotCap must match kCvecMaxSlots");
/* OMNI-ONLY -- DO NOT UPSTREAM: [srows] derived mask for Activity-Routed DFlash2 CAST steering.
 * Separate contiguous buffer sized strictly to `srows` (never concatenated with `qrows`).
 * Early-exits on non-query passes (`draft_pass <= 0`) with zero DMA (`*n_out = 0`).
 * Respects Guard 1 (`suppress_steer_on_tools`), Guard 2 (`suspend_in_code_fences`),
 * Cognitive SoftShield (`softshield_by_card`), `factorized_output_route` (`fact_bit = 0x40`
 * on OUTPUT so `hc_cast_add` reads `seq_out_route[card]`, `0` inside `<think>`),
 * `override_cast`, `pos_scale`, and per-row `draft_max_output_tok` prefix gating. */
static int d_draft_cast_on_srows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (cap <= 0) { *n_out = 0; return RAD_OK; }
    if (!in.plan || in.plan->draft_pass <= 0) {
        std::memset(out, 0, (size_t) cap * sizeof(int32_t));
        *n_out = 0;
        return RAD_OK;
    }
    const int64_t S = in.n_out;
    if (S < 0 || S > cap) return RAD_E_FULL;
    if (S == 0) { *n_out = 0; return RAD_OK; }
    std::memset(out, 0, (size_t) S * sizeof(int32_t));

    CastRuntimeConfig cfg = in.cast_cfg ? *in.cast_cfg : CastRuntimeConfig{};
    cfg.sanitize();

    bool any_batch_eligible = false;
    int64_t out_pos = 0;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        int64_t nr = 0;
        if (e.hidden_row >= 0) nr = e.hidden_n > 0 ? (int64_t) e.hidden_n : (int64_t) e.n_tokens;
        else if (e.produces_token) nr = (int64_t) e.n_spec + 1;
        if (nr <= 0) continue;
        if (out_pos + nr > S) return RAD_E_FULL;

        const Request* r = e.req;
        if (!r || !r->use_cast || cast_steer_suppressed(*r, cfg.suppress_steer_on_tools) ||
            r->cvec_draft_override_cast || e.card < 0 || e.card >= 256) {
            out_pos += nr;
            continue;
        }
        const int64_t committed_out_len = (int64_t) r->output.size();
        if (cfg.draft_max_output_tok > 0 && committed_out_len >= (int64_t) cfg.draft_max_output_tok) {
            out_pos += nr;
            continue;
        }
        any_batch_eligible = true;

        /* Determine phase (2=THINK_EARLY, 3=THINK_LATE, 4=OUTPUT) and OUTPUT-phase guards
         * whenever phase-specific experts, factorized_output_route, Guard 2 code-fence
         * suspension, or Cognitive SoftShield are active. */
        const bool need_think_state = !cfg.draft_phase_agnostic || cfg.factorized_output_route ||
                                      cfg.suspend_in_code_fences ||
                                      (cfg.softshield_by_card != nullptr);
        bool in_think = false;
        int64_t think_body = 0;
        size_t output_start = 0;
        if (need_think_state) {
            ReasoningSpan rspan = effective_cast_reasoning(r, cfg);
            if (rspan.has_close_seq()) {
                if (!rspan.starts_open && !reasoning_prompt_closed_think(r->prompt, rspan) &&
                    reasoning_prompt_starts_open(r->prompt, rspan))
                    rspan.starts_open = true;
                ReasoningCount rc;
                rc.start(rspan);
                size_t lead_frame_end = 0;
                for (size_t oi = 0; oi < r->output.size(); ++oi) {
                    const auto prev_st = rc.st;
                    const uint8_t prev_om = rc.open_matched;
                    rc.push(rspan, r->output[oi]);
                    if (prev_st == ReasoningCount::Lead && prev_om == 0 &&
                        rspan.frame >= 0 && r->output[oi] == rspan.frame) {
                        lead_frame_end = oi + 1;
                    }
                    if (rc.st == ReasoningCount::Done) {
                        output_start = (prev_st == ReasoningCount::Think) ? (oi + 1) : lead_frame_end;
                        break;
                    }
                }
                if (rc.st == ReasoningCount::Think) {
                    in_think = true;
                    think_body = rc.body;
                } else if (rc.st == ReasoningCount::Lead && r->output.empty() && rspan.starts_open) {
                    in_think = true;
                    think_body = 0;
                }
            }
        }
        if (e.dev && in_think && (!cfg.draft_phase_agnostic || cfg.factorized_output_route)) {
            /* Fail closed on device-ahead think steps when phase or route head could flip
             * mid-block on `<|eom|>` / `</think>`. */
            out_pos += nr;
            continue;
        }

        int32_t phase = 4;
        if (!cfg.draft_phase_agnostic) {
            phase = in_think ? ((think_body < cfg.think_after) ? 2 : 3) : 4;
        }

        /* Guard 2: suspend OUTPUT draft steering inside markdown code fences & `<tool_call>`. */
        if (!in_think && cfg.suspend_in_code_fences &&
            cfg.fence_vocab && !cfg.fence_vocab->flags.empty()) {
            CastFenceState committed_fence{};
            if (!r->cast_continued_text.empty())
                committed_fence.feed_text(r->cast_continued_text);
            for (size_t oi = output_start; oi < r->output.size(); ++oi)
                committed_fence.feed_token(r->output[oi], *cfg.fence_vocab);
            if (committed_fence.suspended()) {
                out_pos += nr;
                continue;
            }
        }

        /* Cognitive SoftShield conservative attenuation on OUTPUT decode rows. */
        float softshield_mult = 1.0f;
        if (!e.is_prefill && !in_think && cfg.softshield_by_card && cfg.softshield_card_seq &&
            cfg.softshield_card_seq[e.card] == e.seq) {
            const float raw_s = cfg.softshield_by_card[e.card];
            if (std::isfinite(raw_s) && raw_s > 0.0f) {
                const float clamped_s = std::min(raw_s, 1.0f);
                if (clamped_s >= 1.0f - (0.5f / 128.0f)) {
                    out_pos += nr;
                    continue;
                }
                softshield_mult = 1.0f - clamped_s;
            }
        }

        /* Use trunk's factorized OUTPUT_ROUTE table (`fact_bit = 0x40`) during OUTPUT when
         * factorized_output_route is enabled; otherwise read `seq_route[card]` (`fact_bit = 0`). */
        const uint32_t fact_bit = (!in_think && cfg.factorized_output_route) ? 0x40u : 0u;

        for (int64_t j = 0; j < nr; ++j) {
            if (cfg.draft_max_output_tok > 0 &&
                committed_out_len + j >= (int64_t) cfg.draft_max_output_tok)
                continue;
            const float base_ps = (j < 32) ? cfg.draft_pos_scale[(size_t) j] : 1.0f;
            if (!std::isfinite(base_ps) || !(base_ps > 0.0f)) continue;
            const float ps = base_ps * softshield_mult;
            if (!std::isfinite(ps) || !(ps > 0.0f)) continue;
            uint32_t scale_q8 = 0u;
            if (std::fabs(ps - 1.0f) > 1e-4f) {
                const long long q = std::llround((double) ps * 128.0);
                if (q <= 0) continue;
                scale_q8 = (uint32_t) std::clamp<long long>(q, 1, 1023);
            }
            const uint32_t word = ((scale_q8 & 0x3FFu) << 20) |
                                  ((uint32_t)(e.card & 0xFF) << 8) |
                                  fact_bit |
                                  (uint32_t)(phase & 0xF);
            out[out_pos + j] = (int32_t) word;
        }
        out_pos += nr;
    }
    /* Skip H2D DMA only when no entry is eligible for `batch->control_vector & 8`; when bit 3
     * is set (e.g. Guard 2 or SoftShield suppressed all rows), upload the S zero words so the
     * GPU buffer never retains stale non-zero words from the previous step. */
    *n_out = any_batch_eligible ? S : 0;
    return RAD_OK;
}

/* OMNI-ONLY -- DO NOT UPSTREAM: [3, srows] derived mask for manual-profile DFlash2 steering
 * (`prose_en`, `prose_de`, `auto_uncensored`). Separate contiguous `[3, srows]` buffer
 * (`pass_stride == srows`) with additive `hc_project` element offsets `-(1 + slot * n_embd)`
 * and per-row `max_output_tok` prefix gating (`committed_out_len + j < max_out`). */
static int d_draft_proj_on_srows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (cap == 0) { *n_out = 0; return RAD_OK; }
    if (cap < 0 || (cap % 3) != 0) return RAD_E_FULL;
    const int64_t stride = cap / 3;
    if (!in.plan || in.plan->draft_pass <= 0) {
        std::memset(out, 0, (size_t) cap * sizeof(int32_t));
        *n_out = 0;
        return RAD_OK;
    }
    const int64_t S = in.n_out;
    if (S < 0 || S > stride) return RAD_E_FULL;
    if (S == 0) { *n_out = 0; return RAD_OK; }

    int max_pass = 0;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        const Request* r = e.req;
        if (!r || !r->sp.use_control_vector) continue;
        const int64_t committed = (int64_t) r->output.size();
        const bool pass_on[3] = { true, r->cvec_on2, r->cvec_on3 };
        for (int p = 0; p < 3; ++p) {
            if (!pass_on[p]) continue;
            const int32_t slot = r->cvec_draft_slot[p];
            if (slot < 0 || slot >= kCvecMaxSlots) continue;
            const int32_t max_out = r->cvec_draft_max_out[p];
            if (max_out > 0 && committed >= (int64_t) max_out) continue;
            if (p + 1 > max_pass) max_pass = p + 1;
        }
    }
    if (max_pass == 0) {
        *n_out = 0;
        return RAD_OK;
    }
    const int64_t total_out = (int64_t)(max_pass - 1) * stride + S;
    std::memset(out, 0, (size_t) total_out * sizeof(int32_t));

    const int64_t n_embd = in.cast_cfg ? in.cast_cfg->draft_n_embd : 0;
    if (n_embd <= 0) {
        *n_out = total_out;
        return RAD_OK;
    }

    int64_t out_pos = 0;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        int64_t nr = 0;
        if (e.hidden_row >= 0) nr = e.hidden_n > 0 ? (int64_t) e.hidden_n : (int64_t) e.n_tokens;
        else if (e.produces_token) nr = (int64_t) e.n_spec + 1;
        if (nr <= 0) continue;
        if (out_pos + nr > S) return RAD_E_FULL;

        const Request* r = e.req;
        if (!r || !r->sp.use_control_vector) {
            out_pos += nr;
            continue;
        }
        const int64_t committed_out_len = (int64_t) r->output.size();
        const bool pass_on[3] = { true, r->cvec_on2, r->cvec_on3 };
        for (int p = 0; p < max_pass; ++p) {
            if (!pass_on[p]) continue;
            const int32_t slot = r->cvec_draft_slot[p];
            if (slot < 0 || slot >= kCvecMaxSlots) continue;
            const int32_t max_out = r->cvec_draft_max_out[p];
            if (max_out > 0 && committed_out_len >= (int64_t) max_out) continue;
            const int64_t elem_off = (int64_t) slot * n_embd;
            if (elem_off >= (int64_t) INT32_MAX - 1) continue;
            /* Additive hc_project encoding: negative `-(1 + elem_off)` indexes
             * `slot_dir + slot * n_embd` inside site-major `[1, n_slots, n_embd]`. */
            const int32_t sw = -(int32_t)(1 + elem_off);
            for (int64_t j = 0; j < nr; ++j) {
                if (max_out > 0 && committed_out_len + j >= (int64_t) max_out) continue;
                out[(int64_t) p * stride + out_pos + j] = sw;
            }
        }
        out_pos += nr;
    }
    *n_out = total_out;
    return RAD_OK;
}
#endif

/* ------------------------------------------------------- npack v1 derivations (OMNI-ONLY) */
static int d_npack_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.npack_rt) return in.npack_rt->derive_on_rows(in, out, cap, n_out);
    const int64_t need = in.n_tok * static_cast<int64_t>(kRadNpackOnRowWords);
    if (need > cap) return RAD_E_FULL;
    if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
    *n_out = need;
    return RAD_OK;
}

static int d_npack_probe_keys(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.npack_rt) return in.npack_rt->derive_probe_keys(in, out, cap, n_out);
    const int64_t need = in.n_tok * static_cast<int64_t>(kRadNpackMaxProbes) * 2;
    if (need > cap) return RAD_E_FULL;
    if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
    *n_out = need;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the table */
static const DeriveRow g_rows[] = {
    { "prefill_tail", d_prefill_tail<false>, "compact prefill query suffixes" },
    { "prefill_tail_anchors", d_prefill_tail<true>, "compact query suffixes including draft anchors" },
    { "seq_start_index",  d_seq_start_index,
      "[n_seq+1] first token index of each sequence in this step, and the total" },
    { "conv_state_index", d_conv_state_index,
      "[n_seq] conv rolling-window entry to read, base slot * window + accepted cursor" },
    { "state_chunk_bounds", d_state_chunk_bounds,
      "[n_chunks+1] token indices bounding each linear-state chunk; never crosses a sequence" },
    { "state_chunk_seq",    d_state_chunk_seq,
      "[n_chunks] the sequence each chunk belongs to" },
    { "projection_on_rows", d_projection_on_rows,
      "[n_tok] or [3, max_tok] 0 for stock; +(1 + offset) for project, -(1 + offset) for add "
      "(rows 1..2 are optional stacked slots)" },
    { "projection_on_rows_cond", d_projection_on_rows_cond,
      "[6, max_tok] rows 0..2 = projection_on_rows; rows 3..5 = conditional projection (slot<<16)|(card<<8)|phase" },
    { "cast_on_rows", d_cast_on_rows,
      "[n_tok] 0 for non-CAST or early prefill; (card<<8)|phase for sequence-latched CAST" },
#ifdef RAD_OMNI_ONLY
    { "draft_cast_on_srows", d_draft_cast_on_srows,
      "[srows] OMNI-ONLY DFlash2 sel_h CAST route-steered mask (fact_bit=0x40 on factorized OUTPUT, pos_scale)" },
    { "draft_proj_on_srows", d_draft_proj_on_srows,
      "[3, srows] OMNI-ONLY DFlash2 sel_h manual profile mask (-(1 + slot*n_embd), max_output_tok)" },
#endif
    { "npack_on_rows", d_npack_on_rows,
      "[n_tok, 2] OMNI-ONLY npack v1 per-row active/bypass ring bitmask & (seq_slot<<8)|phase" },
    { "npack_probe_keys", d_npack_probe_keys,
      "[n_tok, 64] OMNI-ONLY npack v1 per-row UTF-8 dual-hash u64 probe keys packed as i32" },
};

int derive_index(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < (int)(sizeof g_rows / sizeof g_rows[0]); ++i)
        if (std::strcmp(g_rows[i].name, name) == 0) return i;
    return -1;
}

const DeriveRow* derive_row(int i) {
    return (i >= 0 && i < (int)(sizeof g_rows / sizeof g_rows[0])) ? &g_rows[i] : nullptr;
}

int derive_count() { return (int)(sizeof g_rows / sizeof g_rows[0]); }

}  /* namespace rad */
