// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/common (v2.9.0), modified for KTQ.
/* rad_block_mlp_ktq.h -- SwiGLU feed-forward block, one stacked KTQ gate_up GEMM.
 *
 * Derived from Radiance arch/common/rad_block_mlp.h: the importer stacks gate and up
 * projections into one weight (ktqquant ffn_gate_up rule: gate in rows [0, n_ff) on suh,
 * up in rows [n_ff, 2*n_ff) on suh.1). One stacked KTQ dense op (N = 2*n_ff) feeds
 * silu_mul and op_down, keeping RMSNorm, silu_mul, all-reduce, and residual add.
 * The residual add can fold into the next block norm, and this norm can fold the previous add (ktq_fuse.h). */
#ifndef RAD_BLOCK_MLP_KTQ_H
#define RAD_BLOCK_MLP_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"

namespace rad::ktq {

using namespace rad::arch;

struct MlpKTQ {
    struct Wire {
        rad_buf x    = 0;   /* [max_tok, n_embd] the residual stream */
        rad_buf h    = 0;   /* [max_tok, n_embd] normed input, then down output */
        rad_buf gate_up = 0; /* [max_tok, 2*n_ff] the stacked gate | up */
        rad_buf ffn  = 0;   /* [max_tok, n_ff] */
        KtqAqBuf* aq = nullptr;   /* AQ's shared row buffer (ktq_dense_op.h) */
    };

    struct Src {
        const char* norm = nullptr;   /* post_attention_layernorm.weight */
        const char* gate = nullptr;   /* mlp.gate_proj -- map_concat with up into the stacked weight */
        const char* up   = nullptr;   /* mlp.up_proj */
        const char* down = nullptr;
    };

    Geom g{};
    Wire w{};
    int  layer = 0;

    rad_weight w_norm = 0;
    KtqDenseWeight wt_gate_up{}, wt_down{};
    KtqAq aq_in{}, aq_down{};   /* AQ: the norm for gate_up (its two planes), silu_mul for down */
    KtqI8In i8_in{}, i8_down{};   /* int8 weights (ktq_dense_op.h): gate_up's pair from h, down's from ffn */

    rad_op op_norm = 0, op_gate_up = 0, op_act = 0, op_down = 0, op_ar = 0, op_add = 0;
    rad_op op_addnorm = 0;   /* ktq_fuse.h addnorm: the previous block's add and this norm, 0 if not served */
    /* TP2 exact-wire fused all_reduce + add + rmsnorm (ktq_fuse.h ar_rmsnorm) for the previous block's all-reduce,
     * declared with declare's want_arn; 0 if not served */
    rad_op op_arn = 0;
    /* this step's rows take op_arn: the rows the AQ site does not take, on the exact wire */
    bool arn_at(int64_t T) const { return op_arn && ar_wire_is_exact(g, T) && !aq_in.takes(T); }
    /* Optional row bounds on folding all_reduce into the next block's op_arn (0 = unbounded). */
    int64_t ar_out_min_rows = 0;
    int64_t ar_out_max_rows = 0;
    /* Optional pre-AR weight prefetch (decl_prefetch, rad_arch.h) issued immediately before op_ar. */
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;

    struct Beside {
        rad_op     op_pf = 0;
        rad_weight w     = 0;
        int64_t    pf_h  = 1;
    };

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                 const Src& src, bool want_arn = false);
    /* pend: the previous block left its residual add to this norm; defer: leave this block's to the next;
     * pend_ar: the previous block left its all-reduce too (the caller asked arn_at); skip_ar: leave this block's
     * all-reduce to the next block's op_arn (needs defer) */
    void step(RadCtx* c, const RadBatch* batch, bool pend = false, bool defer = false,
              const Beside* beside = nullptr, bool pend_ar = false, bool skip_ar = false) const;
    /* the same over the stream's first `rows` rows: a trunk layer runs the batch's every token, the dense MTP head's
     * leg only its draft rows (rad_block_mtp_ktq.h; MoeQKTQ::step_rows is the routed twin) */
    void step_rows(RadCtx* c, int64_t rows, bool pend = false, bool defer = false,
                   const Beside* beside = nullptr, bool pend_ar = false, bool skip_ar = false) const;
};

inline int MlpKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                           const Src& src, bool want_arn) {
    g = geom; w = wire; layer = l;

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
    /* The stacked entry is sized by map_concat (spec section 2.4: the checkpoint's gate and up
     * concatenated along dim 0); its data is the ktqi import's stacked gate|up. */
    RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ffn_gate_up.weight", l), { src.gate, src.up }, 0));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down.weight", l), src.down));

    w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* stacked gate | up: row-sharded as two parts, so each rank holds its slice of gate AND of up
     * (N = 2 * g.n_ff per rank; the kernel's stacked path reads the suh.1 plane for the up half) */
    const int64_t gu_parts[2] = {g.n_ff, g.n_ff};
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_gate_up.weight", l), 2 * g.n_ff, g.n_embd,
                                 RAD_SHARD_ROW, grp_layer(l), 2, gu_parts, &wt_gate_up, g.world));

    /* down projection: col-sharded, N = g.n_embd, K = g.n_ff */
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_down.weight", l), g.n_embd, g.n_ff,
                                 RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_down, g.world));

    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});
    op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

    RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype, {&wt_gate_up}, w.aq, w.x,
                               0, w_norm, 0));
    if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);   /* the previous block's add (ktq_fuse.h) */
    if (want_arn) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
    RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ffn_in", l), g.max_tok, g.n_embd, w.h, {&wt_gate_up}));
    op_gate_up = decl_ktq_proj(b, g.max_tok, 2 * g.n_ff, g.n_embd, g.dtype, wt_gate_up, w.h, w.gate_up, &aq_in, 0);

    op_act = rw(b, RAD_OP(b, "silu_mul",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.gate_up}, {w.ffn});

    RAD_ARCH_TRY(aq_down.declare(b, g.max_tok, g.n_ff, "silu_mul", 0.0, 0.0, g.act_dtype, {&wt_down}, w.aq, w.gate_up,
                                 0, 0, 0));
    RAD_ARCH_TRY(i8_down.declare(b, nm.f("blk.%d.ffn_down_in", l), g.max_tok, g.n_ff, w.ffn, {&wt_down}));
    op_down = decl_ktq_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, wt_down, w.ffn, w.h, &aq_down, 0);

    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h}, {w.h});

    op_add = rw(b, RAD_OP(b, "add",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.x, w.h}, {w.x});

    if (!w_norm || !op_norm || !op_gate_up || !op_act || !op_down ||
        (g.world > 1 && !op_ar) || !op_add)
        return RAD_E_INVAL;

    return RAD_OK;
}

inline void MlpKTQ::step(RadCtx* c, const RadBatch* batch, bool pend, bool defer,
                         const Beside* beside, bool pend_ar, bool skip_ar) const {
    if (!beside && op_pf && pf_w) {
        const int64_t pf_h =
            (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= 32) ? 1 : INT64_MAX;
        const Beside auto_b{ op_pf, pf_w, pf_h };
        step_rows(c, batch->n_tok, pend, defer, &auto_b, pend_ar, skip_ar);
        return;
    }
    step_rows(c, batch->n_tok, pend, defer, beside, pend_ar, skip_ar);
}

inline void MlpKTQ::step_rows(RadCtx* c, int64_t T, bool pend, bool defer,
                              const Beside* beside, bool pend_ar, bool skip_ar) const {
    /* AQ: from KTQI_AQ_MIN_ROWS rows the norm writes gate_up's planes, silu_mul down's */
    const KtqAq* aqi = nullptr;
    if (pend && pend_ar && arn_at(T))
        RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
    else
        aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h, w_norm);
    i8_in.issue(c, T);
    issue_ktq_proj(c, op_gate_up, T, wt_gate_up, w.h, w.gate_up, aqi);
    const KtqAq* aqd = aq_down.issue(c, T);
    if (!aqd) RAD_ISSUE_N(c, op_act, T, brows(w.gate_up, T), brows(w.ffn, T));
    i8_down.issue(c, T);
    issue_ktq_proj(c, op_down, T, wt_down, w.ffn, w.h, aqd);
    if (op_ar) {
        if (beside && beside->op_pf && beside->w)
            prefetch_beside(c, beside->op_pf, beside->w, beside->pf_h);
        else if (!beside && op_pf && pf_w)
            prefetch_beside(c, op_pf, pf_w, T);
        const bool fold_ar = skip_ar &&
                             (ar_out_min_rows <= 0 || T >= ar_out_min_rows) &&
                             (ar_out_max_rows <= 0 || T <= ar_out_max_rows);
        if (!fold_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    }
    if (!defer) RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

}  /* namespace rad::ktq */

#endif /* RAD_BLOCK_MLP_KTQ_H */
