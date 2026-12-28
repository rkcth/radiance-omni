/* head_screen.cpp -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * Track A1 core declaration & fail-closed per-step eligibility gate.
 */
#include "head_screen.h"

#ifdef RAD_OMNI_ONLY

#include "build/rad_build.h"
#include "omni_head_screen.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace rad {

namespace {

static bool head_weight_eligible(const WeightInfo& w, bool* out_is_i8, uint32_t* out_plain_dt,
                                 std::string* why) {
    if (out_is_i8) *out_is_i8 = false;
    if (out_plain_dt) *out_plain_dt = w.decl.dtype;
    if (!w.enc_known) {
        if (w.decl.dtype == RAD_BF16 || w.decl.dtype == RAD_F16 || w.decl.dtype == RAD_F32)
            return true;
        if (why) *why = fmt("unsupported declared dtype %s", rad_dtype_name(w.decl.dtype));
        return false;
    }
    if (rad_enc_is(&w.enc, "plain")) {
        const uint32_t dt = w.enc.n_planes > 0 ? w.enc.plane[0].dtype : w.decl.dtype;
        if (out_plain_dt) *out_plain_dt = dt;
        if (dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32) return true;
        if (why) *why = fmt("unsupported plain head dtype %s", rad_dtype_name(dt));
        return false;
    }
    if (rad_enc_is(&w.enc, "affine") && !w.enc.transform[0] && w.enc.n_planes == 2) {
        int ic = -1, is = -1;
        for (int i = 0; i < w.enc.n_planes; ++i) {
            if (std::strncmp(w.enc.plane[i].role, "codes", RAD_ENC_STR) == 0) ic = i;
            if (std::strncmp(w.enc.plane[i].role, "scale", RAD_ENC_STR) == 0) is = i;
        }
        if (ic >= 0 && is >= 0) {
            const RadEncPlane& c = w.enc.plane[ic];
            const RadEncPlane& s = w.enc.plane[is];
            /* Raw i8 lm_row readers across all 4 backends decode scales strictly as BF16. */
            if (c.kind == RAD_PLANE_TILED && c.dtype == RAD_I8 &&
                c.block[0] == 1 && c.block[1] == 1 &&
                s.kind == RAD_PLANE_TILED && s.dtype == RAD_BF16 &&
                s.block[0] == 1 && s.block[1] == 128) {
                if (out_is_i8) *out_is_i8 = true;
                return true;
            }
        }
    }
    if (why) {
        char buf[256];
        rad_enc_format(&w.enc, buf, sizeof buf);
        *why = fmt("unsupported lm_head encoding '%s' (Track A1 supports plain bf16/f16/f32 and i8*bf16[1x128])",
                   buf);
    }
    return false;
}

static int64_t compute_rank_vocab_off(const Program& P, int64_t n_vocab_local) {
    const int64_t n_vocab = P.meta.n_vocab;
    const int world = P.ctx.world_size;
    const int rank  = P.ctx.rank;
    if (world <= 1 || n_vocab <= 0 || n_vocab_local >= n_vocab) return 0;
    const int64_t ceil_per = (n_vocab + world - 1) / world;
    const int64_t per = (n_vocab % world == 0) ? (n_vocab / world)
                                               : ((ceil_per + 127) / 128) * 128;
    const int64_t voff = per * rank;
    const int64_t want = std::min<int64_t>(per, std::max<int64_t>(0, n_vocab - voff));
    return (voff < n_vocab && want == n_vocab_local) ? voff : -1;
}

static rad_buf decl_hs_buf(Builder& b, const std::string& name, uint32_t dtype,
                           int64_t d0, int64_t d1, uint32_t domain) {
    RadBufDecl d{};
    d.dtype    = dtype;
    d.rank     = 2;
    d.shape[0] = d0;
    d.shape[1] = d1;
    d.kind     = RAD_BUF_PERSIST;
    d.domain   = domain;
    return b.decl_buffer(name.c_str(), &d);
}

static void decline_aux_op(Program& P, rad_op h) {
    if (!h || h >= P.ops.size()) return;
    OpInfo& oi = P.ops[h];
    for (Band& b : oi.bands)
        for (int d = 0; d < RAD_N_DOMAINS; ++d) b.dom[d] = Resolved{};
    oi.weights.clear();
    oi.weight_opd.clear();
    oi.optional_declined = true;
}

}  /* namespace */

int head_screen_declare(Builder& b, const HeadScreenDeclareOpts& opts) {
    if (opts.mode == HeadScreenMode::Off) return RAD_OK;

    Program& P = b.program();
    P.head_screen_sites.clear();
    if (P.pooled_buf != RAD_NULL_HANDLE || P.is_pass_driven() || P.logits_buf == RAD_NULL_HANDLE)
        return RAD_OK;

    /* Snapshot the plugin op count so we only inspect plugin-declared ops. */
    const size_t n_plugin_ops = P.ops.size();

    /* Fail closed whenever any post-logit op transforms Program::logits_buf (e.g. logit_softcap
     * turns -INFINITY into finite -cap on Gemma-4 / Muse Glimmer 1.5; multimax turns -INFINITY
     * into NaN/+INFINITY on ERNIE-5.5). */
    for (size_t i = 1; i < n_plugin_ops; ++i) {
        const std::string& oname = P.ops[i].op;
        if (oname == "logits_gemm") continue;
        const std::vector<rad_buf>& ws = b.op_write_set((rad_op)i);
        const bool writes_logits =
            std::find(ws.begin(), ws.end(), P.logits_buf) != ws.end();
        if (writes_logits || oname == "logit_softcap" || oname == "multimax") {
            RAD_INFO("head_screen: skipping model (post-logit op #%zu '%s' transforms logits_buf)",
                     i, oname.c_str());
            return RAD_OK;
        }
    }

    const int32_t topk = std::clamp<int32_t>(opts.k, 16, rad_hs::kMaxTopK);
    const int32_t max_m = std::clamp<int32_t>(opts.max_m, 1, 128);
    const int32_t max_extra = rad_hs::kMaxExtraPerRow;

    /* Attach only to the first eligible trunk logits_gemm writing Program::logits_buf (matches
     * rad_builder.cpp's trunk-first ordering and avoids duplicating ~100 MiB packed_buf for
     * later-declared MTP drafter logits_gemm ops). */
    for (size_t h = 1; h < n_plugin_ops; ++h) {
        if (!b.op_resolved((rad_op)h)) continue;
        if (P.ops[h].op != "logits_gemm") continue;
        const std::vector<rad_buf> orig_reads  = b.op_read_set((rad_op)h);
        const std::vector<rad_buf> orig_writes = b.op_write_set((rad_op)h);
        const bool writes_logits =
            std::find(orig_writes.begin(), orig_writes.end(), P.logits_buf) != orig_writes.end();
        if (!writes_logits) continue;
        if (P.ops[h].lora_site >= 0) {
            RAD_INFO("head_screen: skipping trunk logits_gemm #%zu (LoRA targets lm_head)", h);
            break;
        }
        if (P.ops[h].weights.empty()) break;
        const rad_weight wh = P.ops[h].weights[0];
        if (wh == RAD_NULL_HANDLE || wh >= P.weights.size()) break;

        int64_t n_vocab = 0, n_embd = 0;
        std::string dtype_str = "bf16";
        for (int pi = 0; pi < P.ops[h].base.n_params(); ++pi) {
            const RadParam& rp = P.ops[h].base.params()[pi];
            if (!rp.key) continue;
            if (rp.kind == RAD_P_INT && std::strcmp(rp.key, "n_vocab") == 0) n_vocab = rp.ival;
            else if (rp.kind == RAD_P_INT && std::strcmp(rp.key, "n_embd") == 0) n_embd = rp.ival;
            else if (rp.kind == RAD_P_STR && std::strcmp(rp.key, "dtype") == 0 && rp.sval) dtype_str = rp.sval;
        }
        if (n_vocab <= 0 || n_embd <= 0 || (n_embd % rad_hs::kGroupSize) != 0) {
            RAD_INFO("head_screen: skipping op #%zu (n_vocab=%lld n_embd=%lld, requires n_embd%%128==0)",
                     h, (long long)n_vocab, (long long)n_embd);
            break;
        }
        /* Gate Auto on global vocabulary size so every TP rank makes the exact same decision. */
        const int64_t global_vocab = (P.meta.n_vocab > 0) ? P.meta.n_vocab : n_vocab;
        if (opts.mode == HeadScreenMode::Auto && global_vocab < rad_hs::kAutoMinVocab) {
            RAD_INFO("head_screen: auto skipped op #%zu (global n_vocab=%lld < %lld)",
                     h, (long long)global_vocab, (long long)rad_hs::kAutoMinVocab);
            break;
        }
        bool is_i8 = false;
        uint32_t plain_dt = RAD_BF16;
        std::string why;
        if (!head_weight_eligible(P.weights[wh], &is_i8, &plain_dt, &why)) {
            RAD_INFO("head_screen: skipping op #%zu (%s)", h, why.c_str());
            break;
        }

        const int64_t voff = compute_rank_vocab_off(P, n_vocab);
        if (voff < 0) {
            RAD_INFO("head_screen: skipping op #%zu (non-contiguous TP vocab split)", h);
            break;
        }

        /* Declare all 3 auxiliary ops FIRST with optional=true so a miss records zero errors in
         * prog_.misses and allocates ZERO persistent VRAM buffers. */
        const RadParam pp_pack[2] = {
            RAD_INT("n_vocab", n_vocab),
            RAD_INT("n_embd",  n_embd),
        };
        const rad_weight w_arr[1] = { wh };
        const rad_op pack_op = b.decl_op("head_screen_pack_3bit_g128", pp_pack, 2, w_arr, 1, true);

        const RadParam pp_scr[5] = {
            RAD_RANGE("M", 1, max_m),
            RAD_INT("n_vocab", n_vocab),
            RAD_INT("n_embd",  n_embd),
            RAD_INT("k",       topk),
            RAD_STR("dtype",   dtype_str.c_str()),
        };
        const rad_op screen_op =
            b.decl_op("head_screen_top256_3bit_g128", pp_scr, 5, nullptr, 0, true);

        const RadParam pp_res[7] = {
            RAD_RANGE("M", 1, max_m),
            RAD_INT("n_vocab",   n_vocab),
            RAD_INT("n_embd",    n_embd),
            RAD_INT("k",         topk),
            RAD_STR("dtype",     dtype_str.c_str()),
            RAD_INT("vocab_off", voff),
            RAD_INT("n_extra",   max_extra),
        };
        const rad_op rescore_op =
            b.decl_op("logits_gemm_indexed", pp_res, 7, w_arr, 1, true);

        /* Verify plain weight dtype compatibility when resolved to a BF16-only device pack row
         * (check both source plane dtype and declared dtype in case load widens bf16 -> f32). */
        bool dtype_ok = true;
        if (pack_op && !is_i8 &&
            (plain_dt != RAD_BF16 || P.weights[wh].decl.dtype != RAD_BF16) &&
            !P.ops[pack_op].bands.empty()) {
            const Resolved& dr = P.ops[pack_op].bands[0].dom[RAD_DOMAIN_DEVICE];
            if (dr && dr.row && dr.row->info && dr.row->info->name &&
                std::strcmp(dr.row->info->name, "head_screen_pack_bf16") == 0) {
                dtype_ok = false;
            }
        }

        if (!pack_op || !screen_op || !rescore_op || !dtype_ok) {
            decline_aux_op(P, pack_op);
            decline_aux_op(P, screen_op);
            decline_aux_op(P, rescore_op);
            RAD_INFO("head_screen: op #%zu could not resolve all 3 screening ops cleanly; falling back to full logits_gemm",
                     h);
            break;
        }

        /* Match buffer domain to Program::logits_buf so host-only / device-only domains agree. */
        const uint32_t buf_dom =
            (P.logits_buf < P.buffers.size()) ? P.buffers[P.logits_buf].decl.domain : RAD_DOMAIN_DEVICE;
        const int64_t prb = rad_hs::row_bytes(n_embd);
        const std::string pfx = fmt("head_screen.%zu.", h);
        const rad_buf packed_buf = decl_hs_buf(b, pfx + "packed", RAD_U8, n_vocab, prb, buf_dom);
        const rad_buf cand_idx   = decl_hs_buf(b, pfx + "cand_idx", RAD_I32, max_m, topk, buf_dom);
        const rad_buf extra_idx  = decl_hs_buf(b, pfx + "extra_idx", RAD_I32, max_m, max_extra, buf_dom);
        if (!packed_buf || !cand_idx || !extra_idx) {
            decline_aux_op(P, pack_op);
            decline_aux_op(P, screen_op);
            decline_aux_op(P, rescore_op);
            break;
        }

        /* Anchor auxiliary ops to the logits_gemm op and register reads/writes through Builder so
         * op_bufs_ and OpInfo::device_bufs stay 100% consistent with logits_op. */
        P.ops[pack_op].anchor    = (int32_t)h;
        P.ops[screen_op].anchor  = (int32_t)h;
        P.ops[rescore_op].anchor = (int32_t)h;

        b.op_writes(pack_op, &packed_buf, 1);

        std::vector<rad_buf> scr_reads = orig_reads;
        scr_reads.push_back(packed_buf);
        b.op_reads(screen_op, scr_reads.data(), (int)scr_reads.size());
        b.op_writes(screen_op, &cand_idx, 1);

        std::vector<rad_buf> res_reads = orig_reads;
        res_reads.push_back(cand_idx);
        res_reads.push_back(extra_idx);
        b.op_reads(rescore_op, res_reads.data(), (int)res_reads.size());
        const rad_buf logits_out = P.logits_buf;
        b.op_writes(rescore_op, &logits_out, 1);

        HeadScreenSite site{};
        site.logits_op   = (uint32_t)h;
        site.w_lm_head   = wh;
        site.pack_op     = pack_op;
        site.screen_op   = screen_op;
        site.rescore_op  = rescore_op;
        site.packed_buf  = packed_buf;
        site.cand_idx    = cand_idx;
        site.extra_idx   = extra_idx;
        site.n_vocab     = n_vocab;
        site.n_embd      = n_embd;
        site.vocab_off   = voff;
        site.k           = topk;
        site.max_m       = max_m;
        site.max_extra   = max_extra;
        site.has_softcap = false;
        site.packed_ready = false;

        P.ops[h].head_screen_site = (int32_t)P.head_screen_sites.size();
        P.head_screen_sites.push_back(site);
        break;
    }

    return RAD_OK;
}

HeadScreenStepDecision evaluate_head_screen_step(const HeadScreenStepQuery& q,
                                                 const HeadScreenRowReq* rows,
                                                 size_t n_reqs) {
    HeadScreenStepDecision d{};
    if (q.mode == HeadScreenMode::Off) { d.bypass_reason = "off"; return d; }
    if (!q.site_ready) { d.bypass_reason = "not_packed"; return d; }
    if (q.draft_pass != 0 || q.enc != 0 || q.gen != 0) { d.bypass_reason = "non_trunk_pass"; return d; }
    if (q.score_only || q.has_score_rows || q.embedding) { d.bypass_reason = "score_or_embed"; return d; }
    if (q.n_out <= 0 || q.n_out > q.max_m) { d.bypass_reason = "batch_M_above_max_m"; return d; }
    if (q.kld_record) { d.bypass_reason = "kld_record"; return d; }
    if (q.kld_ref && !q.head_screen_eval) { d.bypass_reason = "kld_ref_exact"; return d; }
    if (q.has_think_or_loop_bias || q.has_think_exit_forced) {
        d.bypass_reason = "think_or_loop_bias";
        return d;
    }
    if (q.has_mguard) { d.bypass_reason = "multilingual_guard"; return d; }
    if (q.ahead_step && q.has_ahead_pending_guard) {
        d.bypass_reason = "ahead_pending_guard";
        return d;
    }
    /* Explicit --kld-ref --head-screen-eval evaluation mode: KLD prefill scoring emits logits for
     * every prompt token position (b->n_out up to max_m) while plan.e has 0 or 1 produces_token
     * sampler rows. Allow activation without requiring sampler-row coverage, while STILL running
     * every per-row safety check whenever sampler rows are present. */
    const bool kld_eval = q.kld_ref && q.head_screen_eval && !q.kld_record &&
                          q.n_out > 0 && q.n_out <= q.max_m;
    if (kld_eval && q.ahead_step) { d.bypass_reason = "kld_ref_ahead"; return d; }
    if (!kld_eval && (!rows || n_reqs == 0)) { d.bypass_reason = "no_rows_inspected"; return d; }
    if (n_reqs > 0 && !rows) { d.bypass_reason = "no_rows_inspected"; return d; }

    bool need_extra = false;
    int64_t covered_rows = 0;
    for (size_t i = 0; i < n_reqs; ++i) {
        const HeadScreenRowReq& r = rows[i];
        covered_rows += 1 + (int64_t)std::max<int32_t>(0, r.n_spec);
        if (r.has_unknown_req) { d.bypass_reason = "unknown_request"; return d; }
        if (r.n_probs >= 0) { d.bypass_reason = "logprobs"; return d; }
        if (r.top_k > q.k) { d.bypass_reason = "top_k_exceeds_screen_k"; return d; }
        if (r.has_logit_modifier) { d.bypass_reason = "logit_modifier"; return d; }
        if (r.has_grammar) {
            if (!r.grammar_lazy) { d.bypass_reason = "eager_grammar"; return d; }
            if (r.grammar_constraining || r.n_spec > 0 || q.ahead_step) {
                d.bypass_reason = "lazy_grammar_active";
                return d;
            }
        }
        if (r.n_spec > 0) {
            /* Non-greedy speculative verification requires exact full-vocab target probabilities
             * for rejection/residual/bonus sampling; greedy linear host-draft verification is
             * 100% exact when each row's draft token is rescored via extra_idx. */
            if (!r.is_greedy || q.ahead_step || q.draft_coupling || r.has_tree_verify ||
                r.device_only_drafts || !r.host_draft_tokens) {
                d.bypass_reason = "spec_verify_requires_full_logits";
                return d;
            }
            need_extra = true;
        }
    }
    if (!kld_eval && covered_rows != q.n_out) { d.bypass_reason = "row_coverage_mismatch"; return d; }

    d.active = true;
    if (need_extra && q.max_extra > 0) {
        d.has_extra = true;
        d.extra_ids.assign((size_t)(q.n_out * q.max_extra), -1);
        for (size_t i = 0; i < n_reqs; ++i) {
            const HeadScreenRowReq& r = rows[i];
            if (r.n_spec <= 0 || !r.host_draft_tokens) continue;
            for (int32_t j = 0; j < r.n_spec; ++j) {
                const int64_t row = (int64_t)r.first_row + j;
                if (row >= 0 && row < q.n_out) {
                    d.extra_ids[(size_t)(row * q.max_extra)] = r.host_draft_tokens[j];
                }
            }
        }
    }
    return d;
}

}  /* namespace rad */

#endif  /* RAD_OMNI_ONLY */
