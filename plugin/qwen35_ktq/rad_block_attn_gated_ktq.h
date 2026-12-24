// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/qwen35 (v2.9.0), modified for KTQ.
/* rad_block_attn_gated_ktq.h -- gated grouped-query attention with KTQ dense projections.
 *
 * Derived from Radiance's arch/common/rad_block_attn_gated.h:
 * Replaces projection gemm_nt declarations (op_qg, op_kp, op_vp, op_o) with ktqi_dense.
 * Keeps RMSNorm, RoPE (M-RoPE partial rotary), Q/K head norms, sigmoid/gate, kv_store, attn_paged.
 * At decode heights the head norms, the rotary and kv_store may run as one qk_norm_rope_gate_kv_store (ktq_fuse.h qk),
 * and the output gate's sigmoid and product as one act_mul (ktq_fuse.h gate).
 */
#ifndef RAD_BLOCK_ATTN_GATED_KTQ_H
#define RAD_BLOCK_ATTN_GATED_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_block_vit.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"
#include "ktq_host_table.h"

#include <climits>
#include <cstdint>

namespace qwen35_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct KtqEmbed {
    rad_buf    dst      = 0;
    rad_weight w_tok    = 0;
    rad_weight w_scale  = 0;
    rad_weight w_table  = 0;
    rad_weight w_suh    = 0;
    rad_weight w_svh    = 0;
    int        tok_bits = 0;
    int        tok_m    = 0;
    int        tok_cb   = 0;
    int        tok_r16  = 0;
    int64_t    n_embd   = 0;
    KtqHostTable host_table{};
    rad_buf    dst_host = 0;
    rad_op     op       = 0;
    rad_op     op_copy  = 0;
    rad_op     op_zero  = 0;
    rad_op     op_ar    = 0;

    static rad_op decl_ktqi(RadBuilder* b, const Geom& g, int64_t max_rows, rad_buf out,
                             rad_weight tok, rad_weight suh, rad_weight svh,
                             int m, int cb, int r16) {
        const rad_weight wt[3] = { tok, suh, svh };
        return rw(b, RAD_OP(b, "embed_ktqi",
                            RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n_embd", g.n_embd),
                                       RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("m", m),
                                       RAD_STR("codebook", ktqi_codebook_name(cb)),
                                       RAD_INT("r16", r16)),
                            wt, 3),
                  {}, {out});
    }

    int declare(RadBuilder* b, const Geom& g, int64_t max_rows, rad_buf out,
                rad_weight tok, rad_weight scale, rad_weight table, int bits,
                rad_weight suh, rad_weight svh, int m, int cb, int r16,
                bool with_media, double escale = 1.0,
                const KtqHostTable* host = nullptr, const char* host_buf_name = "emb_host") {
        dst = out; w_tok = tok; w_scale = scale; w_table = table;
        w_suh = suh; w_svh = svh;
        tok_bits = bits; tok_m = m; tok_cb = cb; tok_r16 = r16;
        n_embd = g.n_embd;
        host_table = host ? *host : KtqHostTable{};
        dst_host = 0;
        op = 0; op_copy = 0; op_zero = 0; op_ar = 0;
        if (!dst || !w_tok || max_rows <= 0) return RAD_E_INVAL;
        if (host_table.active()) {
            dst_host = decl_b(b, host_buf_name ? host_buf_name : "emb_host", g.act_dtype,
                              {max_rows, g.n_embd}, RAD_BUF_TRANSIENT, RAD_DOMAIN_HOST);
            if (!dst_host) return RAD_E_INVAL;
            op = host_table.declare_op(b, max_rows, g.dtype, escale, 0, dst_host);
            op_copy = cast_op(b, max_rows, g.n_embd, g.dtype, g.dtype, dst_host, dst);
            if (!op || !op_copy) return RAD_E_INVAL;
        } else if (tok_bits) {
            if (escale != 1.0) {
                fprintf(stderr, "%s: embed_tq takes no input_embedding_scale (%g)\n",
                        ktq_log_tag(), escale);
                return RAD_E_UNSUPPORTED;
            }
            if (!w_scale || !w_table) return RAD_E_INVAL;
            const rad_weight wt[3] = { w_tok, w_scale, w_table };
            op = rw(b, RAD_OP(b, "embed_tq",
                              RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("bits", tok_bits)),
                              wt, 3),
                    {}, {dst});
        } else if (tok_m) {
            if (escale != 1.0) {
                fprintf(stderr, "%s: embed_ktqi takes no input_embedding_scale (%g)\n",
                        ktq_log_tag(), escale);
                return RAD_E_UNSUPPORTED;
            }
            if (!w_suh || !w_svh) return RAD_E_INVAL;
            op = decl_ktqi(b, g, max_rows, dst, w_tok, w_suh, w_svh, tok_m, tok_cb, tok_r16);
        } else if (escale != 1.0) {
            op = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off), RAD_F64("mult", escale)),
                              RAD_WEIGHTS(w_tok)),
                    {}, {dst});
        } else {
            op = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(w_tok)),
                    {}, {dst});
        }
        if (!op) return RAD_E_INVAL;
        const bool unsharded = tok_bits || tok_m || host_table.active();
        if (g.world > 1 && (!unsharded || with_media)) {
            if (unsharded && g.rank > 0) {
                op_zero = rw(b, RAD_OP(b, "fill",
                                       RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n", g.n_embd),
                                                  RAD_STR("dtype", g.dtype), RAD_F64("value", 0.0)),
                                       RAD_NOWEIGHTS),
                             {}, {dst});
                if (!op_zero) return RAD_E_INVAL;
            }
            op_ar = rw(b, RAD_OP(b, "all_reduce",
                                 RAD_PARAMS(RAD_INT("world_size", g.world),
                                            RAD_RANGE("numel", g.n_embd, max_rows * g.n_embd),
                                            RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                                 RAD_NOWEIGHTS),
                       {dst}, {dst});
            if (!op_ar) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void issue_embed(RadCtx* c, const RadBatch* batch, int64_t T) const {
        if (host_table.active()) {
            host_table.issue(c, op, T, praw(batch->token_ids, RAD_I32, T), brows(dst_host, T));
            RAD_ISSUE_N(c, op_copy, T, brows(dst_host, T), brows(dst, T));
        } else if (tok_bits) {
            RAD_ISSUE_N(c, op, T,
                        praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), RAD_W(w_scale),
                        RAD_W(w_table), brows(dst, T));
        } else if (tok_m) {
            RAD_ISSUE_N(c, op, T,
                        praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), RAD_W(w_suh),
                        RAD_W(w_svh), brows(dst, T));
        } else {
            RAD_ISSUE(c, op, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(dst, T));
        }
    }

    void step(RadCtx* c, const RadBatch* batch, int64_t T, const MediaRows* mrows = nullptr,
              bool allow_mm = true) const {
        const bool mm_active = allow_mm && mrows && mrows->op && batch->n_mm_rows > 0;
        if (tok_bits || tok_m || host_table.active()) {
            if (mm_active && op_ar) {
                if (op_zero) RAD_ISSUE_N(c, op_zero, T, brows(dst, T));
                else issue_embed(c, batch, T);
                mrows->step(c, batch, dst, T);
                RAD_ISSUE_N(c, op_ar, T * n_embd, brows(dst, T), RAD_NONE);
            } else {
                issue_embed(c, batch, T);
                if (mm_active) mrows->step(c, batch, dst, T);
            }
            return;
        }
        issue_embed(c, batch, T);
        if (allow_mm && mrows) mrows->step(c, batch, dst, T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * n_embd, brows(dst, T), RAD_NONE);
    }
};

struct AttnGatedKTQ {
    struct Wire {
        rad_buf x    = 0;   /* [max_tok, n_embd]              the residual stream */
        rad_buf h    = 0;   /* [max_tok, n_embd]              normed input, then the o output */
        rad_buf qg   = 0;   /* [max_tok, n_head, 2*head_dim]  query and gate, interleaved */
        rad_buf k    = 0;   /* [max_tok, kv_dim] */
        rad_buf v    = 0;   /* [max_tok, kv_dim] */
        rad_buf q    = 0;   /* [max_tok, q_dim]   de-interleaved, normed, rotated */
        rad_buf gate = 0;   /* [max_tok, q_dim]   sigmoid of the de-interleaved gate */
        rad_buf attn = 0;   /* [max_tok, q_dim]   attention output, then gated in place */
        KtqAqBuf* aq = nullptr;   /* AQ's shared row buffer (ktq_dense_op.h) */
        rad_buf cos_sin = 0;  /* [ktq_rope_rows, rot] f32, filled once a step by the model's rope_table; 0: no qk fusion */
    };

    struct Src {
        const char* norm   = nullptr;   /* input_layernorm.weight */
        const char* qg     = nullptr;   /* self_attn.q_proj.weight -- query AND gate */
        const char* k      = nullptr;
        const char* v      = nullptr;
        const char* q_norm = nullptr;
        const char* k_norm = nullptr;
        const char* o      = nullptr;
    };

    Geom        g{};
    Wire        w{};
    int         layer    = 0;
    rad_kvgroup kv       = 0;
    int64_t     n_rot    = 0;
    int64_t     kv_block = 0;
    const char* mode     = "mrope";

    rad_weight w_norm = 0, w_q_norm = 0, w_k_norm = 0;
    KtqDenseWeight wt_qg{}, wt_k{}, wt_v{}, wt_o{};
    KtqAq aq_in{}, aq_o{};   /* AQ: the norm for q / k / v, the gate's mul for o */
    KtqI8In i8_in{}, i8_o{};   /* int8 groups (ktq_dense_op.h): q / k / v's pair from h, o's from the gated attention */

    rad_op op_norm = 0, op_qg = 0, op_kp = 0, op_vp = 0;
    rad_op op_q_norm = 0, op_k_norm = 0, op_rope_q = 0, op_rope_k = 0;
    rad_op op_attn = 0, op_kv_store = 0, op_sigmoid = 0, op_gate = 0;
    rad_op op_o = 0, op_ar = 0, op_ar_ov = 0, op_add = 0;
    int    ar_overlap = 0;
    rad_op op_addnorm = 0;   /* ktq_fuse.h addnorm: the previous block's add and this norm, 0 if not served */
    rad_op op_arn = 0;       /* TP2 exact-wire fused all_reduce + add + rmsnorm, 0 if not served */
    rad_op op_pf = 0;        /* optional pre-AR weight prefetch */
    rad_weight pf_w = 0;
    int64_t pf_rows = 32;
    bool ar_out = false;
    /* this step's rows take op_arn: the previous block's all-reduce, add and this norm in one launch. With declare's
     * arn_aq (the dense trunk) op_arn is declared beside the AQ site and serves the rows the site does not take. */
    bool arn_at(int64_t T) const { return op_arn && ar_wire_is_exact(g, T) && !aq_in.takes(T); }
    /* ktq_fuse.h qk: q / k norms, rotary and kv_store in one launch up to qk_rows rows, 0 if not served */
    rad_op  op_qk_kv = 0;
    int64_t qk_rows = 0;
    rad_op  op_gate_act = 0;   /* ktq_fuse.h gate: sigmoid(gate) * attn in one launch, 0 if not served */
    bool    tree = false;      /* DFlash2 tree verification: declare attn_paged_tree */
    rad_op  op_attn_tree = 0;  /* rad_drafter_tree: verify decode rows as trees */

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                 int64_t rotary_dim, const Wire& wire, const Src& src, bool want_arn = false, bool arn_aq = false);
    /* pend: the previous block left its residual add to this norm; defer: leave this block's to the next */
    void step(RadCtx* c, const RadBatch* batch, bool pend = false, bool defer = false,
              bool pend_ar = false, bool skip_ar = false) const;
    /* step's two halves. front: the norm, q / k / v, K and V into the cache, the attention and its gate over every row
     * of the step (plain_gate: the gated rows into attn, never o's AQ plane); returns o's AQ plane when the gate wrote it.
     * back: o's projection, its all-reduce and the residual add over the first T rows of attn (the last layer's output
     * rows, gathered there by the model; qwen35_ktq.cpp FV-A3). */
    const KtqAq* step_front(RadCtx* c, const RadBatch* batch, bool pend, bool pend_ar, bool plain_gate) const;
    void step_back(RadCtx* c, const RadBatch* batch, int64_t T, const KtqAq* aqo, bool defer, bool skip_ar) const;
    /* K and V into the cache only: MTP chunked history passes without drafting rows, and the last layer of a step
     * with no output rows (pend / pend_ar: the previous block's residual add / all-reduce, as step takes them) */
    void store_kv(RadCtx* c, const RadBatch* batch, bool pend = false, bool pend_ar = false) const;
    bool takes_pieces(const RadBatch* batch, const ArPieces* pieces) const {
        const int64_t T = batch->n_tok;
        const RadKVGroupBatch* kvb = kv_batch(batch, kv);
        return pieces && pieces->cu && pieces->cuts(T) && T <= 2 * pieces->rows &&
               batch->n_seq == 1 && batch->phase == RAD_PHASE_PREFILL &&
               !(op_qk_kv && T <= qk_rows) && batch->positions && !rope_mixed(batch) &&
               kvb && !kvb->stream && kvb->slot_mapping && kvb->block_table && kvb->seqused;
    }
    void issue_ar_add(RadCtx* c, int64_t r0, int64_t rows) const {
        if (op_ar_ov || op_ar)
            RAD_ISSUE_N(c, op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                        brow_slice(w.h, r0, rows, g.n_embd), RAD_NONE);
        RAD_ISSUE_N(c, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                    brow_slice(w.h, r0, rows, g.n_embd), brow_slice(w.x, r0, rows, g.n_embd));
    }
    void step_pieces(RadCtx* c, const RadBatch* batch, ArPieces* pieces) const;
};

inline int AttnGatedKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                  rad_kvgroup group, int64_t rotary_dim, const Wire& wire,
                                  const Src& src, bool want_arn, bool arn_aq) {
    g = geom; w = wire; layer = l; kv = group; n_rot = rotary_dim;
    if (!w.x || !w.h || !w.qg || !w.k || !w.v || !w.q || !w.gate || !w.attn)
        return RAD_E_INVAL;

    const int64_t q_dim   = g.q_dim();
    const int64_t kv_dim  = g.kv_dim();
    const int64_t qg_dim  = 2 * q_dim;

    if (n_rot <= 0 || n_rot > g.head_dim || (n_rot & 1)) {
        fprintf(stderr, "radiance: rotary_dim %lld is not an even width inside head_dim %lld\n",
                (long long)n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),   src.norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_qg.weight", l),     src.qg));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k.weight", l),      src.k));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_v.weight", l),      src.v));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l), src.q_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l), src.k_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l), src.o));

    w_norm   = decl_w(b, nm.f("blk.%d.attn_norm.weight", l),   RAD_F32,  {g.n_embd},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* KTQ projection weights; replicate KV rows when world > n_head_kv_all */
    const bool kv_spanned = g.world > g.n_head_kv_all;
    const int64_t kv_lo  = kv_spanned ? g.kv_off : 0;
    const int64_t kv_hi  = kv_spanned ? g.kv_off + kv_dim : 0;
    const int64_t kv_tot = kv_spanned ? g.n_head_kv_all * g.head_dim : 0;
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_qg.weight", l), qg_dim, g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_qg, g.world));
    RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_k.weight", l), kv_dim, g.n_embd,
                                       RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_k, g.world,
                                       kv_lo, kv_hi, kv_tot));
    RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_v.weight", l), kv_dim, g.n_embd,
                                       RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_v, g.world,
                                       kv_lo, kv_hi, kv_tot));
    RAD_ARCH_TRY(ktq_act_same("attn qg / k / v", l, {&wt_qg, &wt_k, &wt_v}));

    w_q_norm = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32,  {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_k_norm = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32,  {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, q_dim,
                                  RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_o, g.world));

    /* ops */
    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});
    op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

    RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype, {&wt_qg, &wt_k, &wt_v},
                               w.aq, w.x, 0, w_norm, 0));
    if (want_arn && (!aq_in.op || arn_aq)) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
    if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);   /* the previous block's add (ktq_fuse.h) */
    RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, w.h, {&wt_qg, &wt_k, &wt_v}));
    op_qg = decl_ktq_proj(b, g.max_tok, qg_dim, g.n_embd, g.dtype, wt_qg, w.h, w.qg, &aq_in,
                           KtqAq::plane_of({&wt_qg, &wt_k, &wt_v}, &wt_qg));
    op_kp = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_k, w.h, w.k, &aq_in,
                           KtqAq::plane_of({&wt_qg, &wt_k, &wt_v}, &wt_k));
    op_vp = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.h, w.v, &aq_in,
                           KtqAq::plane_of({&wt_qg, &wt_k, &wt_v}, &wt_v));

    op_q_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_q_norm)),
                   {w.qg}, {w.q});
    op_k_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_k_norm)),
                   {w.k}, {w.k});

    op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, n_rot, mode),
                   {w.q}, {w.q});
    op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, mode),
                   {w.k}, {w.k});

    const int64_t attn_bs = kv_block > 0 ? kv_block : (int64_t)RAD_KV_BLOCK;
    op_attn = rw(b, RAD_OP(b, "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                RAD_INT("window", 0),
                                RAD_INT("n_head", g.n_head), RAD_INT("block_size", attn_bs), RAD_INT("max_seqs", g.max_seqs),
                                RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                 {w.q}, {w.attn});

    if (tree && op_attn && rad_op_declared(b, "attn_paged_tree")) {
        const int64_t thi = std::min<int64_t>(g.max_tok, std::max<int64_t>(1, g.max_spec + 1));
        op_attn_tree = rw(b, rad_decl_op(b, "attn_paged_tree",
                                 RAD_PARAMS(RAD_RANGE("q_len", 1, thi), RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                            RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                            RAD_INT("block_size", attn_bs),
                                            RAD_INT("max_seqs", g.max_seqs),
                                            RAD_INT("max_ctx", g.max_ctx),
                                            RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                                 RAD_NOWEIGHTS),
                          {w.q}, {w.attn});
    }

    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     {w.k, w.v}, {});

    /* ktq_fuse.h qk: the prologue with the cache store folded in, declared after attn_paged (the cache block size is
     * read back from it). The kernel rotates NeoX pairs from a table filled at one rotary component a token, exact when
     * the components agree: step() takes it only then. No gate_out: sigmoid reads the gate in qg as before. */
    const bool rope_neox = !std::strcmp(mode, "neox") || !std::strcmp(mode, "mrope") || g.rope_mc;
    if (w.cos_sin && rope_neox && ktq_fuse_on(KTQ_FUSE_QK) && rad_op_declared(b, "qk_norm_rope_gate_kv_store")) {
        const int64_t rows = ktq_qk_rows(g);
        const rad_op o = RAD_OP_OPT(b, "qk_norm_rope_gate_kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", g.head_dim),
                                           RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_INT("rot", n_rot), RAD_STR("q_dtype", g.dtype), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd_qk), RAD_INT("cs_f32", 1),
                                           RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                           RAD_STR("kv_dtype", g.kv_dtype)),
                                RAD_WEIGHTS(w_q_norm, w_k_norm));
        if (o && rad_op_resolved(b, o)) {
            op_qk_kv = rw(b, o, {w.qg, w.k, w.cos_sin, w.v}, {w.q, w.k});
            qk_rows = rows;
        }
    }

    op_sigmoid = rw(b, RAD_OP(b, "sigmoid",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                   RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.qg}, {w.gate});

    op_gate = rw(b, RAD_OP(b, "mul",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 {w.attn, w.gate}, {w.attn});

    /* ktq_fuse.h gate: (token, head) rows of head_dim as the sigmoid's, the gate read in place in qg, the product
     * written over the attention output as mul writes it */
    if (ktq_fuse_on(KTQ_FUSE_GATE) && rad_op_declared(b, "act_mul")) {
        const rad_op o = RAD_OP(b, "act_mul",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head), RAD_INT("n", g.head_dim),
                                           RAD_STR("act", "sigmoid"), RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS);
        if (o && rad_op_resolved(b, o)) op_gate_act = rw(b, o, {w.qg, w.attn}, {w.attn});
    }

    RAD_ARCH_TRY(aq_o.declare(b, g.max_tok, q_dim, "mul", 0.0, 0.0, g.act_dtype, {&wt_o}, w.aq, w.attn, w.gate, 0, 0));
    RAD_ARCH_TRY(i8_o.declare(b, nm.f("blk.%d.attn_o", l), g.max_tok, q_dim, w.attn, {&wt_o}));
    op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, w.h, &aq_o, 0);

    if (g.world > 1) {
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h}, {w.h});
        if (ar_overlap > 0)
            op_ar_ov = decl_all_reduce_overlap(b, g, w.h, ar_overlap);
    }

    op_add = rw(b, RAD_OP(b, "add",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.x, w.h}, {w.x});

    if (!w_norm || !w_q_norm || !w_k_norm || !op_norm || !op_qg || !op_kp || !op_vp ||
        !op_q_norm || !op_k_norm || !op_rope_q || !op_rope_k || !op_attn || !op_kv_store ||
        !op_sigmoid || !op_gate || !op_o || !op_add || (g.world > 1 && !op_ar))
        return RAD_E_INVAL;

    return RAD_OK;
}

inline void AttnGatedKTQ::store_kv(RadCtx* c, const RadBatch* batch, bool pend, bool pend_ar) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const int64_t T = batch->n_tok;

    const KtqAq* aqi = nullptr;
    if (pend && pend_ar && arn_at(T))
        RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
    else
        aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h, w_norm);
    i8_in.issue(c, T);
    issue_ktq_proj(c, op_kp, T, wt_k, w.h, w.k, aqi);
    issue_ktq_proj(c, op_vp, T, wt_v, w.h, w.v, aqi);
    RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv,
                brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
    RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
    RAD_ISSUE(c, op_kv_store,
              brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
}

inline void AttnGatedKTQ::step(RadCtx* c, const RadBatch* batch, bool pend, bool defer,
                                bool pend_ar, bool skip_ar) const {
    const KtqAq* aqo = step_front(c, batch, pend, pend_ar, false);
    step_back(c, batch, batch->n_tok, aqo, defer, skip_ar);
}

inline const KtqAq* AttnGatedKTQ::step_front(RadCtx* c, const RadBatch* batch, bool pend, bool pend_ar,
                                             bool plain_gate) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;

    const int64_t T = batch->n_tok;

    /* AQ: from KTQI_AQ_MIN_ROWS rows the norm writes q / k / v's planes, not h */
    const KtqAq* aqi = nullptr;
    if (pend && pend_ar && arn_at(T)) {
        RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
    } else {
        aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h, w_norm);
    }
    i8_in.issue(c, T);
    issue_ktq_proj(c, op_qg, T, wt_qg, w.h, w.qg, aqi);
    issue_ktq_proj(c, op_kp, T, wt_k,  w.h, w.k, aqi);
    issue_ktq_proj(c, op_vp, T, wt_v,  w.h, w.v, aqi);

    if (op_qk_kv && T <= qk_rows && !rope_mixed(batch)) {
        RAD_ISSUE_N(c, op_qk_kv, T,
                    brows(w.qg, T), brows(w.k, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_W(w_q_norm), RAD_W(w_k_norm),
                    brows(w.q, T), brows(w.k, T), RAD_NONE,
                    brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else {
        RAD_ISSUE_N(c, op_q_norm, T * g.n_head,
                    bcol(w.qg, 0, g.head_dim, T), RAD_W(w_q_norm), brows(w.q, T));
        RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv,
                    brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
        RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
        RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));

        RAD_ISSUE(c, op_kv_store,
                  brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
    }

    int64_t D = 0, DT = 0;
    batch_split(batch, &D, &DT);
    const int64_t pitch = kvb ? kvb->block_table_pitch : 0;
    const int32_t qp = batch->max_q_len_prefill > 0 ? batch->max_q_len_prefill : batch->max_q_len;
    const bool tree_step = op_attn_tree && batch->spec_parent && batch->draft_pass == 0 && D > 0;
    const int32_t qd = batch->phase == RAD_PHASE_MIXED && batch->max_q_len_decode > 0
                           ? batch->max_q_len_decode : batch->max_q_len;
    auto tree_rows = [&]() {
        RAD_ISSUE_N(c, op_attn_tree, qd,
                    brows(w.q, DT), kv_cache(kv, layer),
                    praw2(table, RAD_I32, D, pitch), praw(used, RAD_I32, D),
                    RAD_NONE, RAD_NONE, praw(batch->cu_seqlens, RAD_I32, D + 1),
                    brows(w.attn, DT), praw(batch->spec_parent, RAD_I32, DT));
    };
    if (tree_step && D == batch->n_seq) {
        tree_rows();
    } else if (batch->phase == RAD_PHASE_MIXED && D > 0 && D < batch->n_seq &&
               batch->max_q_len_decode > 0 && qp > batch->max_q_len_decode) {
        const int64_t P = batch->n_seq - D;
        if (tree_step) tree_rows();
        else
            RAD_ISSUE_N(c, op_attn, batch->max_q_len_decode,
                        brows(w.q, DT), kv_cache(kv, layer),
                        praw2(table, RAD_I32, D, pitch), praw(used, RAD_I32, D),
                        RAD_NONE, RAD_NONE, praw(batch->cu_seqlens, RAD_I32, D + 1),
                        brows(w.attn, DT));
        RAD_ISSUE_N(c, op_attn, g.max_tok,
                    brows(w.q, T), kv_cache(kv, layer),
                    praw2(table ? table + D * pitch : nullptr, RAD_I32, P, pitch),
                    praw(used ? used + D : nullptr, RAD_I32, P),
                    RAD_NONE, RAD_NONE, praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                    brows(w.attn, T));
    } else {
        RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, pitch),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn, T));
        if (tree_step) tree_rows();
    }

    /* AQ: the gate's product goes straight to o's plane; else one act_mul where served, else sigmoid then mul */
    const KtqAq* aqo = nullptr;
    if (op_gate_act && (plain_gate || !aq_o.takes(T))) {
        RAD_ISSUE_N(c, op_gate_act, T * g.n_head,
                    bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.attn, T), brows(w.attn, T));
    } else {
        RAD_ISSUE_N(c, op_sigmoid, T * g.n_head,
                    bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.gate, T));
        if (!plain_gate) aqo = aq_o.issue(c, T);
        if (!aqo) RAD_ISSUE(c, op_gate, brows(w.attn, T), brows(w.gate, T), brows(w.attn, T));
    }
    return aqo;
}

inline void AttnGatedKTQ::step_back(RadCtx* c, const RadBatch* batch, int64_t T, const KtqAq* aqo, bool defer,
                                    bool skip_ar) const {
    i8_o.issue(c, T);
    issue_ktq_proj(c, op_o, T, wt_o, w.attn, w.h, aqo);
    const bool ar_folded = skip_ar || (ar_out && ar_wire_is_exact(g, T));
    /* a fold the caller chose without ar_out (skip_ar: the dense trunk's next op_arn) keeps the prefetch beside the
     * fused op, which waits for the peer as the all-reduce does */
    if (!ar_folded || !ar_out) {
        const int64_t pf_h =
            (batch->phase == RAD_PHASE_DECODE && T <= pf_rows) ? 1 : INT64_MAX;
        prefetch_beside(c, op_pf, pf_w, pf_h);
    }
    if (op_ar && !ar_folded) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    if (!defer && !ar_folded) RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

inline void AttnGatedKTQ::step_pieces(RadCtx* c, const RadBatch* batch, ArPieces* pieces) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const int64_t  T     = batch->n_tok;
    const int64_t  R     = pieces->rows;
    const int64_t  hd    = g.head_dim;
    const int64_t  qw    = g.q_dim();
    const int64_t  qgw   = g.n_head * 2 * hd;
    const int64_t  kvw   = g.kv_dim();
    const int64_t  tpitch = kvb ? kvb->block_table_pitch : 0;

    for (int64_t p = 0; p < 2; ++p) {
        const int64_t r0 = p == 0 ? 0 : R;
        const int64_t n  = p == 0 ? R : T - R;
        const int32_t* pos = (batch->rope_pos ? batch->rope_pos : batch->positions) + r0;
        const KtqAq* aqi = aq_in.issue_rows(c, r0, n);
        if (!aqi)
            RAD_ISSUE_N(c, op_norm, n, brow_slice(w.x, r0, n, g.n_embd), RAD_W(w_norm),
                        brow_slice(w.h, r0, n, g.n_embd));
        i8_in.issue_rows(c, r0, n);
        issue_ktq_proj_rows(c, op_qg, n, r0, wt_qg, w.h, g.n_embd, w.qg, qgw, aqi);
        issue_ktq_proj_rows(c, op_kp, n, r0, wt_k,  w.h, g.n_embd, w.k,  kvw, aqi);
        issue_ktq_proj_rows(c, op_vp, n, r0, wt_v,  w.h, g.n_embd, w.v,  kvw, aqi);
        RAD_ISSUE_N(c, op_q_norm, n * g.n_head,
                    bcol_at(w.qg, r0, qgw, 0, hd, n), RAD_W(w_q_norm),
                    brow_slice(w.q, r0, n, qw));
        RAD_ISSUE_N(c, op_k_norm, n * g.n_head_kv,
                    brow_slice(w.k, r0, n, kvw), RAD_W(w_k_norm),
                    brow_slice(w.k, r0, n, kvw));
        RAD_ISSUE_N(c, op_rope_q, n, brow_slice(w.q, r0, n, qw), praw(pos, RAD_I32, n));
        RAD_ISSUE_N(c, op_rope_k, n, brow_slice(w.k, r0, n, kvw), praw(pos, RAD_I32, n));
        RAD_ISSUE_N(c, op_kv_store, n,
                    brow_slice(w.k, r0, n, kvw), brow_slice(w.v, r0, n, kvw),
                    praw(slot + r0, RAD_I32, n), kv_cache(kv, layer));
        RAD_ISSUE_N(c, op_attn, n,
                    brows(w.q, T), kv_cache(kv, layer), praw2(table, RAD_I32, 1, tpitch),
                    praw(p == 0 ? batch->positions + R : used, RAD_I32, 1),
                    RAD_NONE, RAD_NONE, praw(pieces->cu + p, RAD_I32, 2),
                    brows(w.attn, T));
        const KtqAq* aqo = nullptr;
        if (op_gate_act && !(aq_o.op && n >= aq_o.min_rows)) {
            RAD_ISSUE_N(c, op_gate_act, n * g.n_head,
                        bcol_at(w.qg, r0, qgw, hd, hd, n), brow_slice(w.attn, r0, n, qw),
                        brow_slice(w.attn, r0, n, qw));
        } else {
            RAD_ISSUE_N(c, op_sigmoid, n * g.n_head,
                        bcol_at(w.qg, r0, qgw, hd, hd, n), brow_slice(w.gate, r0, n, qw));
            aqo = aq_o.issue_rows(c, r0, n);
            if (!aqo)
                RAD_ISSUE_N(c, op_gate, n, brow_slice(w.attn, r0, n, qw),
                            brow_slice(w.gate, r0, n, qw), brow_slice(w.attn, r0, n, qw));
        }
        i8_o.issue_rows(c, r0, n);
        issue_ktq_proj_rows(c, op_o, n, r0, wt_o, w.attn, qw, w.h, g.n_embd, aqo);
        if (p == 0) pieces->hand(r0, n);
    }
}

}  /* namespace qwen35_ktq */

#endif /* RAD_BLOCK_ATTN_GATED_KTQ_H */
