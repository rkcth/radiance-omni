// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/qwen35 (v2.9.0), modified for KTQ.
/* rad_block_mtp_ktq.h -- the MTP head over this plugin's layers, after arch/common/rad_block_mtp_q.h
 * with the build's own attention and feed-forward: the head's attention is AttnGatedKTQ (the ktqi
 * records on mad, the same declares a trunk full-attention layer runs), fc an ktqi linear
 * (mtp.fc.weight; decl_ktq_proj's plain-gemm fallback serves a bf16 container), and the draft
 * logits the same head lanes the trunk serves (decl_ktq_proj over the trunk's whole-vocab head
 * handle, the buffer shared). The 2-bit draft head is a later cut; a round proposes through the
 * ordinary sampler chain.
 *
 * The head's feed-forward is the trunk's own kind, so there are two heads, one a build:
 * MtpBlockKTQ (qwen35moe_ktq) runs the routed leg -- the per-layer norm + MoeQKTQ (the block's
 * own copy, rad_block_moe_q_ktq.h), the head's own experts under the trunk's moecfg split
 * (width-sharded or expert-parallel) -- and MtpDenseKTQ (qwen35_ktq) runs MlpKTQ at
 * the trunk's width over the trunk's gate_up / ffn buffers, dead by draft time. One template, not
 * a macro: the test mirror includes both builds into one translation unit, where this header is
 * read once.
 *
 * The indexing, per rad_block_mtp_q.h: head index i reads the trunk's hidden at i and the
 * embedding of the token at i + 1, writes its own K and V at position i (rope position i) and
 * predicts the token at i + 2 -- DeepSeek-V3's layout. A history pass (draft_pass < 0) is one
 * row a token and leaves round 1 on its draft_out_ids rows; a round (> 0) is one row a sequence
 * over the previous pass's own output; round 1 has no pass of its own.
 *
 * Two departures from the stock block, besides the blocks it wires: history passes without
 * drafting rows fill K and V through attn.store_kv. And the token embedding is not the block's op:
 * its kind is the container's (embed_tq / embed_ktqi / embed_lookup over the same table the trunk
 * reads), so the plugin declares it beside this block and the step split leaves room for it:
 * gather() moves the history rows, the plugin embeds into w.e, step() runs the head.
 */
#ifndef RAD_BLOCK_MTP_KTQ_H
#define RAD_BLOCK_MTP_KTQ_H

#include "rad_block_attn_gated_ktq.h"
#include "rad_block_mlp_ktq.h"

#include "rad_block_moe_q_ktq.h"

#include "ktq_dense_op.h"
#include "ktq_fuse.h"

#include <algorithm>
#include <rad_spechub.h>
#include <type_traits>

namespace qwen35_ktq {

using namespace rad::arch;
using namespace rad::ktq;

/* Dense: the leg is MlpKTQ, which owns the head's ffn norm (blk.<l>.ffn_norm) with its own map,
 * weight and norm / addnorm / add ops; otherwise the leg is MoeQKTQ and the norm is the block's. */
template <bool Dense>
struct MtpHeadKTQ {
    using Leg = std::conditional_t<Dense, MlpKTQ, MoeQKTQ>;
    static constexpr int kCoupleTopR = 8;

    struct Wire {
        rad_buf src    = 0;   /* [max_tok, n_embd] the trunk's h, the step just run */
        rad_buf h      = 0;   /* [max_tok, n_embd] the shared working normed buffer the ffn leg
                                * writes (the trunk's b_h, dead by draft time) */
        rad_buf hout   = 0;   /* [max_tok, n_embd] in: the hidden this pass predicts from; out: the
                                * head's own (next round's input) */
        rad_buf e      = 0;   /* [max_tok, n_embd] the embedded token one position on (the plugin
                                * embeds here; its op's kind is the container's) */
        rad_buf c      = 0;   /* [max_tok, 2 * n_embd] the two normed halves, fc's input */
        rad_buf x      = 0;   /* [max_tok, n_embd] the head's own residual stream */
        rad_buf logits = 0;   /* [max_logit_rows, vocab] the trunk's, shared */
        rad_buf didx   = 0;   /* [max_seqs, kCoupleTopR] i32, coupled shortlist and proposal in col 0 */
        rad_buf dval   = 0;   /* [max_seqs, kCoupleTopR] f32, coupled shortlist logits */
        rad_buf dpairs = 0;   /* [max_seqs, kCoupleTopR, 2] f32, sharded vocab-parallel pairs */
        rad_buf dgath  = 0;   /* [max_seqs, world * kCoupleTopR, 2] f32, gathered pairs */
        bool    coupled = false;
        AttnGatedKTQ::Wire  attn{};   /* the trunk's wire, x replaced: the head's own stream */
        typename Leg::Wire   mlp{};    /* the trunk's feed-forward wire, x replaced; its other
                                        * buffers stay the trunk's, dead by draft time */
    };
    struct Src {
        const char* fc                 = nullptr;   /* mtp.fc.weight */
        const char* norm               = nullptr;   /* mtp.norm.weight, the head's final norm */
        const char* pre_norm_hidden    = nullptr;   /* mtp.pre_fc_norm_hidden.weight */
        const char* pre_norm_embedding = nullptr;   /* mtp.pre_fc_norm_embedding.weight */
        const char* ffn_norm            = nullptr;   /* mtp.layers.0.post_attention_layernorm.weight */
        AttnGatedKTQ::Src attn{};
        typename Leg::Src  mlp{};     /* routed: cfg = the head's moecfg split over its own experts; dense: the
                                       * head's gate / up / down (its norm is ffn_norm above) */
    };

    Geom         g{};
    Wire         w{};
    int          layer = 0;      /* absolute, for the KV group's layer_slot */
    int64_t      rows   = 0;     /* the widest pass: one row a token of a prefill chunk */
    int64_t      off_e  = 0, off_h = 0;   /* the two halves' column offsets inside `c` */
    rad_weight   w_pre_h = 0, w_pre_e = 0, w_norm = 0, w_ffn_norm = 0;
    KtqDenseWeight w_fc{};
    KtqI8In i8_fc{};
    AttnGatedKTQ attn{};
    struct {   /* the head's leg: routed, the plugin's per-layer norm + the routed block; dense, MlpKTQ whole */
        Leg leg;
        rad_op op_norm = 0, op_addnorm = 0, op_arn = 0, op_add = 0;
    } ffn{};
    rad_op op_gather = 0, op_dsel = 0, op_dback = 0, op_pre_h = 0, op_pre_e = 0;
    rad_op op_fc = 0, op_norm = 0, op_addnorm = 0, op_arn = 0, op_add = 0, op_lm = 0;
    rad_buf b_lm_span = 0;
    rad_op op_lm_span = 0, op_lm_gather = 0;
    int64_t lm_span_rows = 0;
    rad_op op_dtopk = 0, op_dgather = 0, op_dmerge = 0;
    rad_buf couple_draws = 0, couple_state = 0;
    rad_op op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
    const KtqDenseWeight* lm = nullptr;
    bool sharded = false;
    bool defer_add = false;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                 int64_t rotary_dim, rad_weight tok_embd, const KtqDenseWeight& lm_head,
                 int64_t vocab_rows, float out_wadd, const Wire& wire, const Src& src);
    void gather(RadCtx* c, const RadBatch* batch) const;
    void step(RadCtx* c, const RadBatch* batch) const;
};

using MtpBlockKTQ = MtpHeadKTQ<false>;   /* qwen35moe_ktq: the routed leg */
using MtpDenseKTQ = MtpHeadKTQ<true>;    /* qwen35_ktq: the dense leg */

template <bool Dense>
inline int MtpHeadKTQ<Dense>::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                       rad_kvgroup kv, int64_t rotary_dim, rad_weight tok_embd,
                                       const KtqDenseWeight& lm_head, int64_t vocab_rows,
                                       float out_wadd, const Wire& wire, const Src& src) {
    g = geom; w = wire; layer = l; lm = &lm_head;
    b_lm_span = 0; op_lm_span = op_lm_gather = 0; lm_span_rows = 0;
    rows = g.max_tok;
    const int64_t lrows = std::min(g.max_logit_rows, rows);
    sharded = w.coupled && g.world > 1 && !lm_head.replicated;
    if (rows <= 0 || lrows <= 0 || !tok_embd || !lm || vocab_rows <= 0) return RAD_E_INVAL;
    if (w.coupled) {
        if (g.max_seqs <= 0) return RAD_E_INVAL;
        if (g.max_spec < 1 || g.max_spec > RAD_MTP_COUPLE_MAX_ROUNDS) {
            std::fprintf(stderr, "radiance: Qwen35 MTP coupling requires a draft depth in 1..%d "
                                 "(got %d)\n", RAD_MTP_COUPLE_MAX_ROUNDS, g.max_spec);
            return RAD_E_UNSUPPORTED;
        }
        if (!rad_op_declared(b, "mtp_couple_propose") || !rad_op_declared(b, "row_topk")) {
            std::fprintf(stderr, "radiance: load the spechub and topk kernels for Qwen35 MTP "
                                 "draft coupling\n");
            return RAD_E_UNSUPPORTED;
        }
        if (sharded && (!rad_op_declared(b, "row_topk_merge") || !rad_op_declared(b, "all_gather"))) {
            std::fprintf(stderr, "radiance: sharded Qwen35 MTP draft coupling requires "
                                 "row_topk_merge and all_gather\n");
            return RAD_E_UNSUPPORTED;
        }
    }

    defer_add = ktq_fuse_on(KTQ_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm");
    w.hout = decl_b(b, nm.f("mtp_h"), g.act_dtype, {rows, g.n_embd}, RAD_BUF_PERSIST);
    w.e    = decl_b(b, nm.f("mtp_e"), g.act_dtype, {rows, g.n_embd});
    w.c    = decl_b(b, nm.f("mtp_c"), g.act_dtype, {rows, 2 * g.n_embd});
    w.x    = decl_b(b, nm.f("mtp_x"), g.act_dtype, {rows, g.n_embd});
    if (!w.hout || !w.e || !w.c || !w.x) return RAD_E_INVAL;
    if (!w.src || !w.logits || !w.h) return RAD_E_INVAL;
    if constexpr (Dense) {
        if (!w.attn.x || !w.mlp.x || !w.mlp.h || !w.mlp.gate_up || !w.mlp.ffn) return RAD_E_INVAL;
    } else {
        if (!w.attn.x || !w.mlp.x || !w.mlp.h.x) return RAD_E_INVAL;
    }
    /* the head's own stream in the passed wires: the attn and the routed block read x, everything
     * else (the projections' working set, the shared-arm planes) stays the trunk's, dead by the
     * time a draft pass runs (the gather of `src` names the rows a history pass wants) */
    w.attn.x = w.x;
    w.mlp.x  = w.x;
    off_e = 0;
    off_h = g.n_embd;

    /* The head's own singles, all small and replicated: the three norms f32 (the recipe casts
     * them so), fc a plain ktqi linear whole on every rank (a column shard would save a few MiB
     * and cost an all-reduce a round). The dense leg maps and declares the ffn norm itself. */
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.pre_fc_norm_hidden.weight"),    src.pre_norm_hidden));
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.pre_fc_norm_embedding.weight"), src.pre_norm_embedding));
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.norm.weight"),                  src.norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.fc.weight"),                    src.fc));
    if constexpr (!Dense) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),         src.ffn_norm));
    }

    w_pre_h = decl_w(b, nm.f("mtp.pre_fc_norm_hidden.weight"),    RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_pre_e = decl_w(b, nm.f("mtp.pre_fc_norm_embedding.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_norm  = decl_w(b, nm.f("mtp.norm.weight"),                RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if constexpr (!Dense) {
        w_ffn_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l),    RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    }
    if (!w_pre_h || !w_pre_e || !w_norm || (!Dense && !w_ffn_norm)) return RAD_E_INVAL;
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("mtp.fc.weight"), g.n_embd, 2 * g.n_embd,
                                   RAD_SHARD_NONE, grp_layer(l), 0, nullptr, &w_fc, g.world));

    op_gather = rw(b, RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_NOWEIGHTS),
                    {w.src}, {w.hout});

    /* the two normed halves into fc's input */
    op_pre_h = rw(b, RAD_OP(b, "rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_pre_h)),
                   {w.hout}, {w.c});
    op_pre_e = rw(b, RAD_OP(b, "rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_pre_e)),
                   {w.e}, {w.c});
    if (!op_gather || !op_pre_h || !op_pre_e) return RAD_E_INVAL;

    /* Single-consumer fc has no fusable pre-op: skip KtqAq so decode stays 1-launch DOT. */
    RAD_ARCH_TRY(i8_fc.declare(b, nm.f("mtp.fc_in"), rows, 2 * g.n_embd, w.c, {&w_fc}));
    op_fc = decl_ktq_proj(b, rows, g.n_embd, 2 * g.n_embd, g.dtype, w_fc, w.c, w.x);
    if (!op_fc) return RAD_E_INVAL;

    /* the head's attention: a trunk full-attention layer at the virtual index, its KV bound
     * beforehand by the plugin (the group's one-more-layer slot, overwrite-not-rollback) */
    RAD_ARCH_TRY(attn.declare(b, nm, g, l, kv, rotary_dim, w.attn, src.attn));

    /* round 1's rows (draft_out_ids) move to the front of x before the feed-forward */
    op_dsel = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, lrows), RAD_INT("n", g.n_embd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                  {w.x}, {w.hout});
    op_dback = rw(b, RAD_OP(b, "cast",
                     RAD_PARAMS(RAD_RANGE("M", 1, lrows), RAD_INT("n", g.n_embd),
                                RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                     RAD_NOWEIGHTS),
                  {w.hout}, {w.x});
    if (!op_dsel || !op_dback) return RAD_E_INVAL;

    if constexpr (Dense) {
        /* the dense leg, a trunk layer's MlpKTQ at the virtual index: its norm over x (the head's
         * post_attention_layernorm), gate | up stacked, down, optional residual add into final norm */
        typename Leg::Src ms = src.mlp;
        ms.norm = src.ffn_norm;
        RAD_ARCH_TRY(ffn.leg.declare(b, nm, g, l, w.mlp, ms));
    } else {
        /* the routed leg, as every trunk layer runs it: the plugin's norm over x (ext_in, no AQ site)
         * then the block over the normed h, folding attn's collective/add on draft rounds and deferring
         * the routed residual add/collective into the final norm when defer_add is active. */
        ffn.op_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_ffn_norm)),
                          {w.x}, {w.h});
        ffn.op_addnorm = decl_addnorm(b, g, g.wadd, w_ffn_norm, w.x, w.h);
        ffn.op_arn = defer_add ? decl_ar_rmsnorm(b, g, w_ffn_norm, w.h, w.x, w.h) : 0;
        ffn.op_add = rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                         {w.x, w.h}, {w.x});
        if (!ffn.op_norm || !ffn.op_add) return RAD_E_INVAL;
        ffn.leg.sh_down_first_lo = 2;
        ffn.leg.sh_down_first_hi = 32;
        RAD_ARCH_TRY(ffn.leg.declare(b, nm, g, l, w.mlp, src.mlp, /*fold*/ false,
                                     /*add_out*/ !defer_add, rad::ktq::kArNone, false));
        ffn.leg.ar_out_take = rad::ktq::kArOutExact;
    }

    /* h' = mtp.norm(x): declared after ffn.leg so w.x stays live across ffn.leg's ops. */
    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", out_wadd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)),
                  {w.x}, {w.hout});
    op_addnorm = decl_addnorm_to(b, g, out_wadd, w_norm, w.x, w.h, w.hout);
    if constexpr (!Dense) {
        op_arn = (defer_add && out_wadd == g.wadd)
            ? decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.hout) : 0;
        ffn.leg.ar_out = defer_add && op_arn != 0;
    }
    if (defer_add)
        op_add = rw(b, RAD_OP(b, "add",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                    {w.x, w.h}, {w.x});
    if (!op_norm || (defer_add && !op_add)) return RAD_E_INVAL;

    /* the draft rounds' logits: the trunk's head lanes over the head's own rows, the buffer
     * shared with the trunk's (a draft round is one row a sequence). An unquantized head writes
     * the f32 logits buffer via logits_gemm, matching the trunk's op_logits. */
    if (lm_head.is_ktq) {
        op_lm = decl_ktq_proj(b, lrows, vocab_rows, g.n_embd, g.dtype, lm_head,
                               w.hout, w.logits);
        if (lm_head.is_ktqi && lm_head.replicated && lm_head.r16 && g.world > 1) {
            const int64_t V = g.n_vocab_all, Vr = V / g.world;
            if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
                const int64_t srows = std::min<int64_t>(lrows, KTQI_SPAN_MAX_ROWS);
                b_lm_span = decl_b(b, nm.f("mtp_logits_span"), RAD_F32, {srows, Vr});
                if (!b_lm_span) return RAD_E_INVAL;
                op_lm_span = decl_ktq_proj_span(b, srows, Vr, g.n_embd, lm_head, g.rank * Vr, V,
                                                w.hout, b_lm_span);
                const rad_op og = RAD_OP_OPT(b, "all_gather",
                                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                                        RAD_RANGE("numel", Vr, srows * Vr),
                                                        RAD_STR("dtype", "f32"),
                                                        RAD_INT("row", Vr / 8)),
                                             RAD_NOWEIGHTS);
                op_lm_gather = (og && rad_op_resolved(b, og))
                                   ? rw(b, og, {b_lm_span}, {w.logits}) : 0;
                if (op_lm_span && op_lm_gather && rad_op_resolved(b, op_lm_span))
                    lm_span_rows = srows;
                else
                    op_lm_span = op_lm_gather = 0;
            }
        }
    } else {
        op_lm = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, lrows),
                                        RAD_INT("n_vocab", vocab_rows),
                                        RAD_INT("n_embd", g.n_embd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(lm_head.w_bf16)),
                   {w.hout}, {w.logits});
    }
    if (!op_lm) return RAD_E_INVAL;

    if (w.coupled) {
        w.didx = decl_b(b, nm.f("mtp_didx"), RAD_I32, {g.max_seqs, kCoupleTopR});
        w.dval = decl_b(b, nm.f("mtp_dval"), RAD_F32, {g.max_seqs, kCoupleTopR});
        if (!w.didx || !w.dval) return RAD_E_INVAL;
        if (sharded) {
            w.dpairs = decl_b(b, nm.f("mtp_dpairs"), RAD_F32, {g.max_seqs, kCoupleTopR, 2});
            w.dgath  = decl_b(b, nm.f("mtp_dgath"),  RAD_F32,
                              {g.max_seqs, (int64_t)g.world * kCoupleTopR, 2});
            if (!w.dpairs || !w.dgath) return RAD_E_INVAL;
        }
        couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                              {g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
        couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                              {g.max_spec, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS},
                              RAD_BUF_PERSIST);
        if (!couple_draws || !couple_state) return RAD_E_INVAL;

        op_dtopk = sharded
            ? rw(b, RAD_OP(b, "row_topk",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("N", vocab_rows),
                                      RAD_INT("R", kCoupleTopR), RAD_INT("vocab_off", g.vocab_off),
                                      RAD_STR("dtype", "f32")),
                           RAD_NOWEIGHTS),
                 {w.logits}, {w.didx, w.dval, w.dpairs})
            : rw(b, RAD_OP(b, "row_topk",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("N", vocab_rows),
                                      RAD_INT("R", kCoupleTopR), RAD_STR("dtype", "f32")),
                           RAD_NOWEIGHTS),
                 {w.logits}, {w.didx, w.dval});
        if (!op_dtopk) return RAD_E_INVAL;

        if (sharded) {
            op_dgather = rw(b, RAD_OP(b, "all_gather",
                                      RAD_PARAMS(RAD_INT("world_size", g.world),
                                                 RAD_RANGE("numel", kCoupleTopR * 2,
                                                           g.max_seqs * kCoupleTopR * 2),
                                                 RAD_STR("dtype", "f32"),
                                                 RAD_INT("row", kCoupleTopR * 2)),
                                      RAD_NOWEIGHTS),
                            {w.dpairs}, {w.dgath});
            op_dmerge = rw(b, RAD_OP(b, "row_topk_merge",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                RAD_INT("R", kCoupleTopR),
                                                RAD_INT("world_size", g.world),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_NOWEIGHTS),
                           {w.dgath}, {w.didx, w.dval});
            if (!op_dgather || !op_dmerge) return RAD_E_INVAL;
        }

        for (int rd = 1; rd <= g.max_spec; ++rd) {
            op_couple[rd - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                        RAD_INT("n_vocab", g.n_vocab_all),
                                                        RAD_INT("round", rd),
                                                        RAD_INT("max_rounds", g.max_spec)),
                                             RAD_NOWEIGHTS),
                                   {w.didx, w.dval, couple_draws}, {w.didx, couple_state});
            if (!op_couple[rd - 1]) return RAD_E_INVAL;
        }

        /* Keep hout live through the last coupled op so later rounds still read it. */
        if (rad_op_reads(b, op_couple[g.max_spec - 1], &w.hout, 1) < 0) return RAD_E_INVAL;
    }
    return RAD_OK;
}

template <bool Dense>
inline void MtpHeadKTQ<Dense>::gather(RadCtx* c, const RadBatch* batch) const {
    if (batch->draft_pass < 0 && batch->n_out > 0)
        RAD_ISSUE_N(c, op_gather, batch->n_out,
                    RAD_B(w.src), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(w.hout, batch->n_out));
}

template <bool Dense>
inline void MtpHeadKTQ<Dense>::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const int r = batch->draft_pass;
    if (r == 1) {
        rad_step_fail(c, "the MTP head was handed a draft-round-1 pass: that round is carried by "
                         "the history pass (RadBatch::draft_out_ids) and has no pass of its own");
        return;
    }
    if (w.coupled && (r == 0 || r > g.max_spec)) {
        rad_step_fail(c, "Qwen35 MTP coupled round outside the declared draft depth");
        return;
    }
    const int64_t L_draft = r < 0 ? batch->n_draft_out : T;
    if (w.coupled && (r > 0 || L_draft > 0) &&
        (!batch->seq_ids || L_draft > g.max_seqs || batch->n_seq > g.max_seqs)) {
        rad_step_fail(c, "Qwen35 MTP coupled step requires seq_ids within max_seqs");
        return;
    }

    RAD_ISSUE(c, op_pre_h, brows(w.hout, T), RAD_W(w_pre_h), bcol(w.c, off_h, g.n_embd, T));
    RAD_ISSUE(c, op_pre_e, brows(w.e, T),    RAD_W(w_pre_e), bcol(w.c, off_e, g.n_embd, T));

    i8_fc.issue(c, T);
    issue_ktq_proj(c, op_fc, T, w_fc, w.c, w.x);

    /* a history pass with no drafting rows needs only the head's K and V */
    if (r < 0 && batch->n_draft_out <= 0) {
        attn.store_kv(c, batch);
        return;
    }

    const bool defer_round = r > 0 && defer_add;
    const bool round_ar_fused = !Dense && defer_round && ffn.op_arn && ar_wire_is_exact(g, T);
    attn.step(c, batch, /*pend*/ false, /*defer*/ defer_round, /*pend_ar*/ false,
              /*skip_ar*/ round_ar_fused);

    int64_t L = T;                      /* the rows the stream goes on with */
    if (r < 0) {
        L = batch->n_draft_out;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.x), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hout, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hout, L), brows(w.x, L));
    }

    if constexpr (Dense) {
        ffn.leg.step_rows(c, L, /*pend*/ defer_round, /*defer*/ defer_add);
    } else {
        if (round_ar_fused) {
            RAD_ISSUE_N(c, ffn.op_arn, L, brows(w.h, L), brows(w.x, L),
                        RAD_W(w_ffn_norm), brows(w.h, L));
        } else {
            const KtqAq no_aq{};
            issue_in_norm(c, L, defer_round, ffn.op_add, ffn.op_addnorm, ffn.op_norm,
                          no_aq, w.x, w.h, w_ffn_norm);
        }
        ffn.leg.step_rows(c, L);
    }

    if (!Dense && op_arn && defer_add && ar_wire_is_exact(g, L)) {
        RAD_ISSUE_N(c, op_arn, L, brows(w.h, L), brows(w.x, L), RAD_W(w_norm), brows(w.hout, L));
    } else if (defer_add && op_addnorm) {
        RAD_ISSUE_N(c, op_addnorm, L, brows(w.x, L), brows(w.h, L), RAD_W(w_norm), brows(w.hout, L));
    } else {
        if (defer_add)
            RAD_ISSUE_N(c, op_add, L, brows(w.x, L), brows(w.h, L), brows(w.x, L));
        RAD_ISSUE_N(c, op_norm, L, brows(w.x, L), RAD_W(w_norm), brows(w.hout, L));
    }
    if (op_lm_span && L <= lm_span_rows) {
        issue_ktq_proj(c, op_lm_span, L, *lm, w.hout, b_lm_span);
        RAD_ISSUE_N(c, op_lm_gather, L * (g.n_vocab_all / g.world),
                    brows(b_lm_span, L), brows(w.logits, L));
    } else {
        issue_ktq_proj(c, op_lm, L, *lm, w.hout, w.logits);
    }
    if (w.coupled) {
        if (op_dmerge) {
            RAD_ISSUE_N(c, op_dtopk, L, brows(w.logits, L), brows(w.didx, L), brows(w.dval, L),
                        brows(w.dpairs, L));
            RAD_ISSUE_N(c, op_dgather, L * kCoupleTopR * 2, brows(w.dpairs, L), brows(w.dgath, L));
            RAD_ISSUE_N(c, op_dmerge, L, brows(w.dgath, L), brows(w.didx, L), brows(w.dval, L));
        } else {
            RAD_ISSUE_N(c, op_dtopk, L, brows(w.logits, L), brows(w.didx, L), brows(w.dval, L),
                        RAD_NONE);
        }
        const int rd = r < 0 ? 1 : r;
        RAD_ISSUE_N(c, op_couple[rd - 1], L, brows(w.didx, L), brows(w.dval, L),
                    praw(batch->seq_ids, RAD_I32, batch->n_seq), brows(couple_draws, L),
                    RAD_B(couple_state));
    }
}

}  /* namespace qwen35_ktq */

#endif /* RAD_BLOCK_MTP_KTQ_H */
