// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* rad_block_attn_qsa_ktq.h -- gated GQA with KTQ or rotated int8 (i8a8h) dense projections,
 * HyperConn external input, and optional QSA sparse block selection for Qwen4-Exp / Qwen4-MoE.
 *
 * Derived from Radiance's arch/common/rad_block_attn_gated_q.h and plugins/qwen35_ktq's
 * rad_block_attn_gated_ktq.h:
 * - Reads pre-normed input from HyperConn (`w.h`), writes block output to `w.h.x`, and skips
 *   the standalone all_reduce on steps where `HyperConn::write` fuses it.
 * - Hybrid i8a8h mode (`trunk_i8 = true`): uses stock `LinearQ` for q_proj (q|gate), k_proj,
 *   v_proj, and o_proj, unlocking `attn_paged_gate_had_quant` (sparse QSA) and
 *   `gate_had_quant_i8g` (dense fallback) directly into `w.attn.q8`/`w.attn.s8`.
 * - Pure-KTQ / BF16 mode (`trunk_i8 = false`): uses `KtqDenseWeight` (`ktqi_dense` or BF16
 *   fallback) with KV head span replication when `world > n_head_kv_all`, shared `KtqAq`
 *   input quantization (`aq_in`), and fused `sigmoid_mul` / `mul` `KtqAq` (`aq_o_sig`, `aq_o`).
 * - Supports QSA sparse selection (`qsa_sel`, `qsa_sequ`, `kv_block = 4`) above `qsa_exact_to`
 *   and bit-identical dense attention at or below `qsa_exact_to`.
 */
#ifndef RAD_BLOCK_ATTN_QSA_KTQ_H
#define RAD_BLOCK_ATTN_QSA_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"

#include <cstring>

namespace qwen4exp_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct AttnQsaKTQ {
    struct Wire {
        ActQ      h{};              /* [max_tok, n_embd]              HyperConn normed in, o_proj out */
        rad_buf   qg      = 0;      /* [max_tok, n_head, 2*head_dim]  query and gate, interleaved */
        rad_buf   k       = 0;      /* [max_tok, kv_dim] */
        rad_buf   v       = 0;      /* [max_tok, kv_dim] */
        rad_buf   q       = 0;      /* [max_tok, q_dim]               normed, rotated */
        rad_buf   gate    = 0;      /* [max_tok, q_dim]               gate / sigmoid gate buffer */
        ActQ      attn{};           /* [max_tok, q_dim]               attention output, gated in place */
        rad_buf   cos_sin = 0;      /* [qk_rows, rot] f32             optional precomputed rotary table */
        KtqAqBuf* aq      = nullptr;/* shared KTQ AQ row buffer (pure-KTQ a8g128 containers) */
    };

    struct Src {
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
    int64_t     kv_block = RAD_KV_BLOCK;   /* 4 for QSA, 16 for dense */
    const char* mode     = "mrope";
    bool        trunk_i8 = false;          /* true: LinearQ (i8a8h); false: KtqDenseWeight / BF16 */

    /* Optional QSA selection operands (zero when QSA is disabled). */
    rad_buf qsa_sel        = 0;   /* [max_tok, qsa_topk + 1] i32 */
    rad_buf qsa_nsel       = 0;   /* [max_tok] i32 */
    rad_buf qsa_sequ       = 0;   /* [max_tok] i32 */
    int64_t qsa_topk       = 0;
    int64_t qsa_exact_to   = 0;   /* budget + ratio - 1; 0 means always sparse */
    bool    qsa_table_rows = false;
    bool    qsa_exact_host = false;

    static constexpr int64_t kQsaRows = 256;
    int64_t qsa_rows() const { return g.max_seqs > kQsaRows ? g.max_seqs : kQsaRows; }
    int64_t qsa_gq_rows() const { return g.max_tok > qsa_rows() ? g.max_tok : qsa_rows(); }

    rad_weight     w_q_norm = 0, w_k_norm = 0;
    KtqDenseWeight wt_qg{}, wt_k{}, wt_v{}, wt_o{};
    LinearQ        qg_lin{}, k_lin{}, v_lin{}, o_lin{};
    KtqAq          aq_in{}, aq_o{}, aq_o_sig{};
    KtqI8In        i8_in{}, i8_o{};
    QuantAct       q_gate{};

    rad_op  op_qg = 0, op_kp = 0, op_vp = 0, op_qkv_multi = 0;
    static constexpr int64_t kMultiMaxM = 16;
    rad_op  op_q_norm = 0, op_k_norm = 0, op_rope_q = 0, op_rope_k = 0;
    rad_op  op_attn = 0, op_attn_gq = 0, op_kv_store = 0;
    rad_op  op_kv_stream = 0, op_resolve = 0;
    rad_op  op_qk_kv = 0, op_qk_stream = 0;
    int64_t qk_rows  = 0;
    rad_op  op_sigmoid = 0, op_gate = 0, op_gate_act = 0, op_gq = 0;
    rad_op  op_o = 0, op_ar = 0, op_ar_ov = 0;
    int     ar_overlap = 0;
    rad_op  op_pf_o = 0, op_pf_o_v = 0;
    int64_t pf_o_v_rows = 0;
    int64_t kv_first_rows = 0;

    rad_weight pf_o_weight() const { return trunk_i8 ? o_lin.w : wt_o.pf_weight(); }
    int64_t pf_o_bytes(int64_t max_bytes) const {
        return trunk_i8 ? max_bytes : wt_o.pf_bytes(max_bytes);
    }

    int64_t qsa_reach(const RadBatch* batch) const {
        return (int64_t)batch->max_ctx_len + batch->max_q_len;
    }

    bool qsa_within(const RadBatch* batch, const RadKVGroupBatch* kvb) const {
        if (qsa_exact_to <= 0) return false;
        int64_t reach = qsa_reach(batch);
        if (qsa_exact_host && kvb && batch->kv && batch->kv_used_max_h) {
            const int64_t tight = batch->kv_used_max_h[kvb - batch->kv];
            if (tight > 0 && tight < reach) reach = tight;
        }
        return reach <= qsa_exact_to;
    }

    int qsa_use(const RadBatch* batch) const {
        if (!qsa_sel || !qsa_sequ || qsa_eager()) return kQsaSelect;
        const RadKVGroupBatch* kvb = kv_batch(batch, kv);
        if (!kvb || kvb->stream || !kvb->block_table || !kvb->seqused) return kQsaSelect;
        if (!qsa_within(batch, kvb)) return kQsaSelect;
        if (batch->n_tok == batch->n_seq)
            return (qsa_table_rows && batch->max_q_len == 1) ? kQsaUnread : kQsaOnce;
        return qsa_reach(batch) <= qsa_exact_to ? kQsaUnread : kQsaOnce;
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                 int64_t rotary_dim, const Wire& wire, const Src& src);
    void store_stage_identity(RadCtx* c, const int32_t* slot, int64_t T) const;
    void store_cache(RadCtx* c, const RadKVGroupBatch* kvb, const int32_t* slot, int64_t T) const;
    void store_kv(RadCtx* c, const RadBatch* batch) const;
    void step(RadCtx* c, const RadBatch* batch, bool own_ar = true,
              const SideOps* side = nullptr, ArPieces* pieces = nullptr) const;
    bool issues_ar() const { return op_ar != 0; }
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows) const {
        RAD_ISSUE_N(c, op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
};

inline int AttnQsaKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                               rad_kvgroup group, int64_t rotary_dim, const Wire& wire,
                               const Src& src) {
    g = geom;
    w = wire;
    layer = l;
    kv = group;
    n_rot = rotary_dim;

    const int64_t q_dim  = g.q_dim();
    const int64_t kv_dim = g.kv_dim();
    const int64_t qg_dim = 2 * q_dim;

    if (!w.h.x || !w.qg || !w.k || !w.v || !w.q || !w.attn.x) return RAD_E_INVAL;
    if (n_rot <= 0 || n_rot > g.head_dim || (n_rot & 1)) {
        std::fprintf(stderr, "radiance: rotary_dim %lld is not an even width inside head_dim %lld\n",
                     (long long)n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l), src.q_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l), src.k_norm));

    const bool kv_spanned = g.world > g.n_head_kv_all;
    const int64_t kv_lo   = kv_spanned ? g.kv_off : 0;
    const int64_t kv_hi   = kv_spanned ? g.kv_off + kv_dim : 0;
    const int64_t kv_tot  = kv_spanned ? g.n_head_kv_all * g.head_dim : 0;

    if (trunk_i8) {
        RAD_ARCH_TRY(qg_lin.declare(b, nm, g, nm.f("blk.%d.attn_qg", l), qg_dim, g.n_embd,
                                    RAD_SHARD_ROW, grp_layer(l), { src.qg }, w.h, w.qg));
        RAD_ARCH_TRY(k_lin.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                                   RAD_SHARD_ROW, grp_layer(l), { src.k }, w.h, w.k,
                                   0, {}, kv_lo, kv_hi));
        RAD_ARCH_TRY(v_lin.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                                   RAD_SHARD_ROW, grp_layer(l), { src.v }, w.h, w.v,
                                   0, {}, kv_lo, kv_hi));
        if (ktq_fuse_multi_gemm_on() && w.h.q8_fed && w.h.q8_rot &&
            w.h.g8 == RAD_SCALE_GROUP && (g.n_embd % RAD_SCALE_GROUP) == 0 &&
            (qg_dim % 16) == 0 && (kv_dim % 16) == 0 &&
            qg_lin.i8_rot && !qg_lin.iqr && !qg_lin.op_q &&
            k_lin.i8_rot  && !k_lin.iqr  && !k_lin.op_q  &&
            v_lin.i8_rot  && !v_lin.iqr  && !v_lin.op_q  &&
            rad_op_declared(b, "gemm_nt_q_multi")) {
            RadEncoding eq{}, ek{}, ev{};
            const bool plain_i8h =
                weight_enc(b, nm.f("blk.%d.attn_qg.weight", l), &eq) && lora_plain_view_enc(eq) &&
                weight_enc(b, nm.f("blk.%d.attn_k.weight", l),  &ek) && lora_plain_view_enc(ek) &&
                weight_enc(b, nm.f("blk.%d.attn_v.weight", l),  &ev) && lora_plain_view_enc(ev);
            if (plain_i8h) {
                const int64_t m_hi = g.max_tok < kMultiMaxM ? g.max_tok : kMultiMaxM;
                const rad_op o = RAD_OP(
                    b, "gemm_nt_q_multi",
                    RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", g.n_embd),
                               RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "i8a8h"),
                               RAD_INT("N0", qg_dim), RAD_INT("N1", kv_dim), RAD_INT("N2", kv_dim),
                               RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0)),
                    RAD_WEIGHTS(qg_lin.w, qg_lin.ws, k_lin.w, k_lin.ws, v_lin.w, v_lin.ws));
                if (o && rad_op_resolved(b, o))
                    op_qkv_multi = rw(b, o, { w.h.q8, w.h.s8 }, { w.qg, w.k, w.v });
            }
        }
    } else {
        if (!qg_lin.mapped)
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_qg.weight", l), src.qg));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k.weight", l),      src.k));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_v.weight", l),      src.v));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l), src.o));

        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_qg.weight", l), qg_dim, g.n_embd,
                                     RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_qg, g.world));
        RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_k.weight", l), kv_dim, g.n_embd,
                                          RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_k, g.world,
                                          kv_lo, kv_hi, kv_tot));
        RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_v.weight", l), kv_dim, g.n_embd,
                                          RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_v, g.world,
                                          kv_lo, kv_hi, kv_tot));
        RAD_ARCH_TRY(ktq_act_same("attn qg / k / v", l, {&wt_qg, &wt_k, &wt_v}));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, q_dim,
                                     RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_o, g.world));

        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0, g.act_dtype,
                                   {&wt_qg, &wt_k, &wt_v}, w.aq, w.h.x, 0, 0, 0));
        RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, w.h.x,
                                   {&wt_qg, &wt_k, &wt_v}));
        op_qg = decl_ktq_proj(b, g.max_tok, qg_dim, g.n_embd, g.dtype, wt_qg, w.h.x, w.qg,
                              &aq_in, KtqAq::plane_of({&wt_qg, &wt_k, &wt_v}, &wt_qg));
        op_kp = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_k, w.h.x, w.k,
                              &aq_in, KtqAq::plane_of({&wt_qg, &wt_k, &wt_v}, &wt_k));
        op_vp = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.h.x, w.v,
                              &aq_in, KtqAq::plane_of({&wt_qg, &wt_k, &wt_v}, &wt_v));
    }

    w_q_norm = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_k_norm = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    op_q_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_q_norm)),
                   {w.qg}, {w.q});
    op_k_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_k_norm)),
                   {w.k}, {w.k});

    op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, n_rot, mode),
                   {w.q}, {w.q});
    op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, mode),
                   {w.k}, {w.k});

    const int64_t attn_seqs = qsa_sel ? qsa_rows() : g.max_seqs;
    op_attn = RAD_OP(b, "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", kv_block), RAD_INT("max_seqs", attn_seqs),
                                RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS);
    if (op_attn) {
        const rad_buf rd[4] = { w.q, qsa_sel, qsa_sequ, qsa_nsel };
        rad_op_reads(b, op_attn, rd, (qsa_sel && qsa_sequ) ? (qsa_nsel ? 4 : 3) : 1);
        rad_op_writes(b, op_attn, &w.attn.x, 1);
    }

    if (qsa_sel && qsa_nsel)
        op_resolve = kv_resolve_declare(b, g, kv, qsa_sel, qsa_nsel, qsa_topk + 1);

    const int64_t bound_bs = rad_kv_block_size(b, kv);
    const int64_t store_bs = bound_bs > 0 ? bound_bs : kv_block;
    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", store_bs),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     {w.k, w.v}, {});

    if (rad_op_declared(b, "kv_store_streamed")) {
        const rad_op o = RAD_OP(b, "kv_store_streamed",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                           RAD_INT("head_dim", g.head_dim),
                                           RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_INT("block_size", store_bs),
                                           RAD_STR("kv_dtype", g.kv_dtype)),
                                RAD_NOWEIGHTS);
        if (o && rad_op_resolved(b, o))
            op_kv_stream = rw(b, o, {w.k, w.v}, {});
    }

    const bool rope_neox = !std::strcmp(mode, "neox") || !std::strcmp(mode, "mrope") || g.rope_mc;
    if (w.cos_sin && rope_neox && ktq_fuse_on(KTQ_FUSE_QK) &&
        rad_op_declared(b, "qk_norm_rope_gate_kv_store")) {
        const int64_t rows = ktq_qk_rows(g);
        const rad_op o = RAD_OP_OPT(b, "qk_norm_rope_gate_kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", g.head_dim),
                                           RAD_INT("n_head", g.n_head),
                                           RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_INT("rot", n_rot), RAD_STR("q_dtype", g.dtype),
                                           RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                           RAD_INT("cs_f32", 1), RAD_INT("block_size", store_bs),
                                           RAD_STR("kv_dtype", g.kv_dtype)),
                                RAD_WEIGHTS(w_q_norm, w_k_norm));
        if (o && rad_op_resolved(b, o)) {
            op_qk_kv = rw(b, o, {w.qg, w.k, w.cos_sin, w.v}, {w.q, w.k});
            qk_rows = rows;
        }
        if (op_qk_kv && rad_op_declared(b, "qk_norm_rope_gate_kv_store_streamed")) {
            const rad_op os = RAD_OP_OPT(b, "qk_norm_rope_gate_kv_store_streamed",
                                     RAD_PARAMS(RAD_RANGE("M", 1, rows),
                                                RAD_INT("head_dim", g.head_dim),
                                                RAD_INT("n_head", g.n_head),
                                                RAD_INT("n_head_kv", g.n_head_kv),
                                                RAD_INT("rot", n_rot), RAD_STR("q_dtype", g.dtype),
                                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                                RAD_INT("cs_f32", 1),
                                                RAD_INT("block_size", store_bs),
                                                RAD_STR("kv_dtype", g.kv_dtype)),
                                     RAD_WEIGHTS(w_q_norm, w_k_norm));
            if (os && rad_op_resolved(b, os))
                op_qk_stream = rw(b, os, {w.qg, w.k, w.cos_sin, w.v}, {w.q, w.k});
        }
    }

    if (trunk_i8) {
        const char* gq_name = w.attn.q8_rot ? "gate_had_quant_i8g" : "gate_quant_fp8";
        if (w.attn.cq() && rad_op_declared(b, gq_name)) {
            const rad_op o = RAD_OP(b, gq_name,
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                               RAD_INT("n", g.head_dim),
                                               RAD_INT("group", w.attn.cg()),
                                               RAD_STR("dtype", g.dtype),
                                               RAD_STR("act", "sigmoid")),
                                    RAD_NOWEIGHTS);
            if (o && rad_op_resolved(b, o))
                op_gq = rw(b, o, {w.qg, w.attn.x}, {w.attn.cq(), w.attn.cs(), w.attn.x});
        }
        if (!op_gq) {
            op_sigmoid = rw(b, RAD_OP(b, "sigmoid",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                           RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {w.qg}, {w.gate});
            op_gate = rw(b, RAD_OP(b, "mul",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                         {w.attn.x, w.gate}, {w.attn.x});
            RAD_ARCH_TRY(q_gate.declare(b, g, w.attn, q_dim));
            if (!op_sigmoid || !op_gate || !q_gate.op) return RAD_E_INVAL;
        }

        const char* attn_gq = w.attn.q8_rot ? "attn_paged_gate_had_quant" : "attn_paged_gate_quant";
        if (op_attn && qsa_sel && qsa_sequ && w.attn.cq() && w.attn.cg() == RAD_SCALE_GROUP &&
            rad_op_declared(b, attn_gq)) {
            const rad_op o = RAD_OP(b, attn_gq,
                                    RAD_PARAMS(RAD_INT("q_len", 1),
                                               RAD_INT("head_dim", g.head_dim),
                                               RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                               RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                               RAD_INT("block_size", store_bs),
                                               RAD_INT("max_seqs", qsa_gq_rows()),
                                               RAD_INT("max_ctx", g.max_ctx),
                                               RAD_STR("q_dtype", g.dtype),
                                               RAD_STR("kv_dtype", g.kv_dtype),
                                               RAD_INT("group", RAD_SCALE_GROUP),
                                               RAD_STR("act", "sigmoid")),
                                    RAD_NOWEIGHTS);
            if (o && rad_op_resolved(b, o)) {
                const rad_buf rd[4] = { w.q, qsa_sel, qsa_sequ, w.qg };
                const rad_buf wr[3] = { w.attn.x, w.attn.cq(), w.attn.cs() };
                RAD_ARCH_TRY(rad_op_reads (b, o, rd, 4));
                RAD_ARCH_TRY(rad_op_writes(b, o, wr, 3));
                op_attn_gq = o;
            }
        }

        RAD_ARCH_TRY(o_lin.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, q_dim,
                                   RAD_SHARD_COL, grp_layer(l), { src.o }, w.attn, w.h.x));
    } else {
        op_sigmoid = rw(b, RAD_OP(b, "sigmoid",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                       RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                        {w.qg}, {w.gate});
        op_gate = rw(b, RAD_OP(b, "mul",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {w.attn.x, w.gate}, {w.attn.x});
        if (ktq_fuse_on(KTQ_FUSE_GATE) && rad_op_declared(b, "act_mul")) {
            const rad_op o = RAD_OP(b, "act_mul",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                               RAD_INT("n", g.head_dim),
                                               RAD_STR("act", "sigmoid"),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_NOWEIGHTS);
            if (o && rad_op_resolved(b, o)) op_gate_act = rw(b, o, {w.qg, w.attn.x}, {w.attn.x});
        }

        /* KtqAq for pure-KTQ a8g128 attn_output:
         * - aq_o_sig (pre=sigmoid_mul): fuses sigmoid(gate) * attn + rotate + quant when op_qk_kv
         *   de-interleaves raw gate into w.gate (T <= qk_rows, non-mixed RoPE).
         * - aq_o (pre=mul): fuses mul(attn, sigmoid(gate)) + rotate + quant on prefill chunks. */
        if (w.gate) {
            RAD_ARCH_TRY(aq_o.declare(b, g.max_tok, q_dim, "mul", 0.0, 0.0, g.act_dtype,
                                      {&wt_o}, w.aq, w.attn.x, w.gate, 0, 0));
            if (op_qk_kv) {
                RAD_ARCH_TRY(aq_o_sig.declare(b, qk_rows, q_dim, "sigmoid_mul", 0.0, 0.0,
                                              g.act_dtype, {&wt_o}, w.aq, w.attn.x, w.gate, 0, 0));
                if (aq_o_sig.op) {
                    RAD_ARCH_TRY(rad_op_writes(b, op_qk_kv, &w.gate, 1));
                    if (op_qk_stream) RAD_ARCH_TRY(rad_op_writes(b, op_qk_stream, &w.gate, 1));
                }
            }
        }
        RAD_ARCH_TRY(i8_o.declare(b, nm.f("blk.%d.attn_o", l), g.max_tok, q_dim, w.attn.x,
                                  {&wt_o}));
        const KtqAq* aq_site = aq_o.op ? &aq_o : (aq_o_sig.op ? &aq_o_sig : nullptr);
        op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn.x, w.h.x,
                             aq_site, 0);
    }

    if (g.world > 1) {
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h.x}, {w.h.x});
        if (ar_overlap > 0)
            op_ar_ov = decl_all_reduce_overlap(b, g, w.h.x, ar_overlap);
    }

    const bool proj_ok = trunk_i8 ? (qg_lin.op && k_lin.op && v_lin.op && o_lin.op &&
                                     (op_gq || (op_sigmoid && op_gate)))
                                  : (op_qg && op_kp && op_vp && op_sigmoid && op_gate && op_o);
    return (proj_ok && w_q_norm && w_k_norm && op_q_norm && op_k_norm && op_rope_q && op_rope_k &&
            op_attn && op_kv_store)
               ? RAD_OK
               : RAD_E_INVAL;
}

inline void AttnQsaKTQ::store_stage_identity(RadCtx* c, const int32_t* slot, int64_t T) const {
    RAD_ISSUE_N(c, op_kv_store, T, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                kv_cache(kv, layer));
}

inline void AttnQsaKTQ::store_cache(RadCtx* c, const RadKVGroupBatch* kvb,
                                    const int32_t* slot, int64_t T) const {
    if (!kvb || !kvb->stream) {
        RAD_ISSUE(c, op_kv_store,
                  brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
        return;
    }
    const bool staged = kv_stage_wait(c, kv, kvb, layer);
    const KVStreamLayer L = kv_stream_layer(c, kv, layer, kvb);
    if (!op_kv_stream || !L.host || L.blocks <= 0) {
        rad_step_fail(c, "kv streaming: this layer's KV group streams but the build has no "
                         "kv_store_streamed row to write its host mirror with");
        return;
    }
    RAD_ISSUE(c, op_kv_stream,
              brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer),
              praw(L.res, RAD_I32, L.blocks), praw2(L.host, RAD_U8, L.blocks, L.bbytes));
    if (staged) store_stage_identity(c, slot, T);
}

inline void AttnQsaKTQ::store_kv(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const int64_t  T    = batch->n_tok;

    if (trunk_i8) {
        k_lin.step(c, w.h, w.k, T);
        v_lin.step(c, w.h, w.v, T);
    } else {
        const KtqAq* aqi = aq_in.issue(c, T);
        i8_in.issue(c, T);
        issue_ktq_proj(c, op_kp, T, wt_k, w.h.x, w.k, aqi);
        issue_ktq_proj(c, op_vp, T, wt_v, w.h.x, w.v, aqi);
    }
    RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
    RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
    store_cache(c, kvb, slot, T);
}

inline void AttnQsaKTQ::step(RadCtx* c, const RadBatch* batch, bool own_ar,
                             const SideOps* side, ArPieces* pieces) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const int64_t  pitch = kvb ? kvb->block_table_pitch : 0;
    const int64_t  T     = batch->n_tok;

    if (trunk_i8) {
        if (op_qkv_multi && T <= kMultiMaxM) {
            RAD_ISSUE_N(c, op_qkv_multi, T,
                        brows(w.h.q8, T), brows(w.h.s8, T),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(qg_lin.w), RAD_W(qg_lin.ws),
                        RAD_W(k_lin.w),  RAD_W(k_lin.ws),
                        RAD_W(v_lin.w),  RAD_W(v_lin.ws),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        brows(w.qg, T), brows(w.k, T), brows(w.v, T),
                        RAD_NONE, RAD_NONE);
        } else if (T <= kv_first_rows && batch->phase == RAD_PHASE_DECODE) {
            k_lin.step(c, w.h, w.k, T);
            v_lin.step(c, w.h, w.v, T);
            qg_lin.step(c, w.h, w.qg, T);
        } else {
            qg_lin.step(c, w.h, w.qg, T);
            k_lin.step(c, w.h, w.k, T);
            v_lin.step(c, w.h, w.v, T);
        }
    } else {
        const KtqAq* aqi = aq_in.issue(c, T);
        i8_in.issue(c, T);
        if (T <= kv_first_rows && batch->phase == RAD_PHASE_DECODE) {
            issue_ktq_proj(c, op_kp, T, wt_k,  w.h.x, w.k,  aqi);
            issue_ktq_proj(c, op_vp, T, wt_v,  w.h.x, w.v,  aqi);
            issue_ktq_proj(c, op_qg, T, wt_qg, w.h.x, w.qg, aqi);
        } else {
            issue_ktq_proj(c, op_qg, T, wt_qg, w.h.x, w.qg, aqi);
            issue_ktq_proj(c, op_kp, T, wt_k,  w.h.x, w.k,  aqi);
            issue_ktq_proj(c, op_vp, T, wt_v,  w.h.x, w.v,  aqi);
        }
    }
    if (batch->phase == RAD_PHASE_DECODE)
        prefetch_beside(c, op_pf_o_v && T >= pf_o_v_rows ? op_pf_o_v : op_pf_o,
                        pf_o_weight(), T);

    const bool fuse_ok       = T <= qk_rows && !rope_mixed(batch);
    const bool streamed      = kvb && kvb->stream;
    const bool fused_kv      = op_qk_kv && fuse_ok && !streamed;
    const KVStreamLayer L    = (streamed && op_qk_stream && fuse_ok)
                                   ? kv_stream_layer(c, kv, layer, kvb) : KVStreamLayer{};
    const bool folded_stream = L.host && L.blocks > 0;
    const bool used_qk_kv    = folded_stream || fused_kv;
    if (folded_stream) {
        const bool staged = kv_stage_wait(c, kv, kvb, layer);
        const RadOperand gate_out = (!trunk_i8 && aq_o_sig.op) ? brows(w.gate, T) : RAD_NONE;
        RAD_ISSUE_N(c, op_qk_stream, T,
                    brows(w.qg, T), brows(w.k, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_W(w_q_norm), RAD_W(w_k_norm),
                    brows(w.q, T), brows(w.k, T), gate_out,
                    brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer),
                    praw(L.res, RAD_I32, L.blocks), praw2(L.host, RAD_U8, L.blocks, L.bbytes));
        if (staged) store_stage_identity(c, slot, T);
    } else if (fused_kv) {
        const RadOperand gate_out = (!trunk_i8 && aq_o_sig.op) ? brows(w.gate, T) : RAD_NONE;
        RAD_ISSUE_N(c, op_qk_kv, T,
                    brows(w.qg, T), brows(w.k, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_W(w_q_norm), RAD_W(w_k_norm),
                    brows(w.q, T), brows(w.k, T), gate_out,
                    brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else {
        RAD_ISSUE_N(c, op_q_norm, T * g.n_head,
                    bcol(w.qg, 0, g.head_dim, T), RAD_W(w_q_norm), brows(w.q, T));
        RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv,
                    brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
        RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
        RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
        store_cache(c, kvb, slot, T);
    }
    if (side) side->at(0);

    const int64_t reach    = qsa_reach(batch);
    const RadKVStream* st  = kvb ? kvb->stream : nullptr;
    const int64_t st_blocks =
        (st && st->block_bytes > 0) ? st->host_layer_stride / st->block_bytes : 0;
    const bool ring_addressed = st && st->slots > 0 && st_blocks > 0 && st->slots < st_blocks;
    const bool ring_bound     = ring_addressed && !kv_stage_layer(c, kv, kvb, layer);
    const bool sparse         = qsa_sel && qsa_sequ &&
                                (ring_bound || T == batch->n_seq || qsa_exact_to <= 0 ||
                                 reach > qsa_exact_to);
    const bool by_table = sparse && T == batch->n_seq && qsa_use(batch) == kQsaUnread;
    const bool gated    = trunk_i8 && sparse && op_attn_gq != 0;
    const KVStreamLayer res_l = op_resolve ? kv_stream_layer(c, kv, layer, kvb) : KVStreamLayer{};
    auto resolve_sel = [&](int64_t off, int64_t rows) {
        if (by_table) return;
        if (kv_stage_layer(c, kv, kvb, layer)) return;
        if (!res_l.host || res_l.blocks <= 0 || res_l.slots <= 0 || rows <= 0) return;
        kv_resolve_issue(c, op_resolve, res_l, brow_slice(qsa_sel, off, rows, qsa_topk + 1),
                         brow_slice(qsa_nsel, off, rows, 1), kv, layer, rows);
    };

    if (sparse && !own_ar && pieces && pieces->cuts(T)) {
        const int64_t qw  = g.q_dim();
        const int64_t hd  = g.head_dim;
        const int64_t qgw = g.n_head * 2 * hd;
        for (int64_t p0 = 0; p0 < T; p0 += pieces->rows) {
            const int64_t pn = (T - p0) < pieces->rows ? (T - p0) : pieces->rows;
            if (gated) {
                const int64_t chunk = qsa_gq_rows();
                for (int64_t off = p0; off < p0 + pn; off += chunk) {
                    const int64_t rows = (p0 + pn - off) < chunk ? (p0 + pn - off) : chunk;
                    resolve_sel(off, rows);
                    const RadOperand sel = by_table
                        ? praw2(table + off * pitch, RAD_I32, rows, pitch)
                        : brow_slice(qsa_sel, off, rows, qsa_topk + 1);
                    const RadOperand sequ = by_table
                        ? praw(used + off, RAD_I32, rows)
                        : brow_slice(qsa_sequ, off, rows, 1);
                    RAD_ISSUE_N(c, op_attn_gq, 1,
                                brow_slice(w.q, off, rows, qw), kv_cache(kv, layer),
                                sel, sequ, RAD_NONE, RAD_NONE, RAD_NONE,
                                brow_slice(w.attn.x, off, rows, qw),
                                bcol_at(w.qg, off, qgw, hd, hd, rows),
                                brow_slice(w.attn.cq(), off, rows, qw),
                                brow_slice(w.attn.cs(), off, rows, qw / w.attn.cg()));
                }
                o_lin.step(c, w.attn, w.h.x, T, p0, pn);
            } else {
                const int64_t chunk = qsa_rows();
                for (int64_t off = p0; off < p0 + pn; off += chunk) {
                    const int64_t rows = (p0 + pn - off) < chunk ? (p0 + pn - off) : chunk;
                    resolve_sel(off, rows);
                    const RadOperand sel = by_table
                        ? praw2(table + off * pitch, RAD_I32, rows, pitch)
                        : brow_slice(qsa_sel, off, rows, qsa_topk + 1);
                    const RadOperand sequ = by_table
                        ? praw(used + off, RAD_I32, rows)
                        : brow_slice(qsa_sequ, off, rows, 1);
                    RAD_ISSUE_N(c, op_attn, 1,
                                brow_slice(w.q, off, rows, qw), kv_cache(kv, layer),
                                sel, sequ, RAD_NONE, RAD_NONE, RAD_NONE,
                                brow_slice(w.attn.x, off, rows, qw));
                }
                if (trunk_i8) {
                    if (op_gq) {
                        RAD_ISSUE_N(c, op_gq, pn * g.n_head,
                                    bcol_at(w.qg, p0, qgw, hd, hd, pn),
                                    brow_slice(w.attn.x, p0, pn, qw),
                                    brow_slice(w.attn.cq(), p0, pn, qw),
                                    brow_slice(w.attn.cs(), p0, pn, qw / w.attn.cg()),
                                    brow_slice(w.attn.x, p0, pn, qw));
                    } else {
                        RAD_ISSUE_N(c, op_sigmoid, pn * g.n_head,
                                    bcol_at(w.qg, p0, qgw, hd, hd, pn),
                                    brow_slice(w.gate, p0, pn, qw));
                        RAD_ISSUE_N(c, op_gate, pn,
                                    brow_slice(w.attn.x, p0, pn, qw),
                                    brow_slice(w.gate, p0, pn, qw),
                                    brow_slice(w.attn.x, p0, pn, qw));
                        q_gate.step(c, T, p0, pn);
                    }
                    o_lin.step(c, w.attn, w.h.x, T, p0, pn);
                } else {
                    const KtqAq* aqo = nullptr;
                    if (op_gate_act && !(aq_o.op && pn >= aq_o.min_rows)) {
                        RAD_ISSUE_N(c, op_gate_act, pn * g.n_head,
                                    bcol_at(w.qg, p0, qgw, hd, hd, pn),
                                    brow_slice(w.attn.x, p0, pn, qw),
                                    brow_slice(w.attn.x, p0, pn, qw));
                    } else {
                        RAD_ISSUE_N(c, op_sigmoid, pn * g.n_head,
                                    bcol_at(w.qg, p0, qgw, hd, hd, pn),
                                    brow_slice(w.gate, p0, pn, qw));
                        aqo = aq_o.issue_rows(c, p0, pn);
                        if (!aqo)
                            RAD_ISSUE_N(c, op_gate, pn,
                                        brow_slice(w.attn.x, p0, pn, qw),
                                        brow_slice(w.gate, p0, pn, qw),
                                        brow_slice(w.attn.x, p0, pn, qw));
                    }
                    i8_o.issue_rows(c, p0, pn);
                    issue_ktq_proj_rows(c, op_o, pn, p0, wt_o, w.attn.x, qw,
                                        w.h.x, g.n_embd, aqo);
                }
            }
            if (p0 + pn < T) pieces->hand(p0, pn);
        }
        if (streamed) kv_stage_next(c, kv, layer);
        return;
    }

    if (gated) {
        const int64_t chunk = qsa_gq_rows();
        const int64_t qw    = g.q_dim();
        const int64_t hd    = g.head_dim;
        for (int64_t off = 0; off < T; off += chunk) {
            const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
            resolve_sel(off, rows);
            const RadOperand sel = by_table
                ? praw2(table + off * pitch, RAD_I32, rows, pitch)
                : brow_slice(qsa_sel, off, rows, qsa_topk + 1);
            const RadOperand sequ = by_table
                ? praw(used + off, RAD_I32, rows)
                : brow_slice(qsa_sequ, off, rows, 1);
            RAD_ISSUE_N(c, op_attn_gq, 1,
                        brow_slice(w.q, off, rows, qw), kv_cache(kv, layer),
                        sel, sequ, RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(w.attn.x, off, rows, qw),
                        bcol_at(w.qg, off, g.n_head * 2 * hd, hd, hd, rows),
                        brow_slice(w.attn.cq(), off, rows, qw),
                        brow_slice(w.attn.cs(), off, rows, qw / w.attn.cg()));
        }
    } else if (sparse) {
        const int64_t chunk = qsa_rows();
        const int64_t qw    = g.q_dim();
        for (int64_t off = 0; off < T; off += chunk) {
            const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
            resolve_sel(off, rows);
            const RadOperand sel = by_table
                ? praw2(table + off * pitch, RAD_I32, rows, pitch)
                : brow_slice(qsa_sel, off, rows, qsa_topk + 1);
            const RadOperand sequ = by_table
                ? praw(used + off, RAD_I32, rows)
                : brow_slice(qsa_sequ, off, rows, 1);
            RAD_ISSUE_N(c, op_attn, 1,
                        brow_slice(w.q, off, rows, qw), kv_cache(kv, layer),
                        sel, sequ, RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(w.attn.x, off, rows, qw));
        }
    } else {
        if (ring_bound) {
            rad_step_fail(c, "kv streaming: a pass on the streamed group's ring has no selection "
                             "to resolve, so its block ids are not pool addresses");
        } else if (streamed) {
            (void)kv_stage_layer(c, kv, kvb, layer);
        }
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        const int32_t qp = batch->max_q_len_prefill > 0
                               ? batch->max_q_len_prefill : batch->max_q_len;
        if (batch->phase == RAD_PHASE_MIXED && D > 0 && D < batch->n_seq &&
            batch->max_q_len_decode > 0 && qp > batch->max_q_len_decode) {
            const int64_t P = batch->n_seq - D;
            RAD_ISSUE_N(c, op_attn, batch->max_q_len_decode,
                        brows(w.q, DT), kv_cache(kv, layer),
                        praw2(table, RAD_I32, D, pitch), praw(used, RAD_I32, D),
                        RAD_NONE, RAD_NONE, praw(batch->cu_seqlens, RAD_I32, D + 1),
                        brows(w.attn.x, DT));
            RAD_ISSUE_N(c, op_attn, g.max_tok,
                        brows(w.q, T), kv_cache(kv, layer),
                        praw2(table ? table + D * pitch : nullptr, RAD_I32, P, pitch),
                        praw(used ? used + D : nullptr, RAD_I32, P),
                        RAD_NONE, RAD_NONE, praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                        brows(w.attn.x, T));
        } else {
            RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                        brows(w.q, T), kv_cache(kv, layer),
                        praw2(table, RAD_I32, batch->n_seq, pitch),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(w.attn.x, T));
        }
    }

    if (streamed) kv_stage_next(c, kv, layer);
    if (side) side->at(1);
    if (trunk_i8) {
        if (!gated) {
            if (op_gq) {
                RAD_ISSUE_N(c, op_gq, T * g.n_head,
                            bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.attn.x, T),
                            brows(w.attn.cq(), T), brows(w.attn.cs(), T), brows(w.attn.x, T));
            } else {
                RAD_ISSUE_N(c, op_sigmoid, T * g.n_head,
                            bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.gate, T));
                RAD_ISSUE(c, op_gate, brows(w.attn.x, T), brows(w.gate, T), brows(w.attn.x, T));
                q_gate.step(c, T);
            }
            if (side) side->at(2);
        }
        o_lin.step(c, w.attn, w.h.x, T);
    } else {
        const KtqAq* aqo = nullptr;
        if (used_qk_kv && aq_o_sig.takes(T)) {
            aqo = aq_o_sig.issue(c, T);
        } else if (op_gate_act && !aq_o.takes(T)) {
            RAD_ISSUE_N(c, op_gate_act, T * g.n_head,
                        bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.attn.x, T),
                        brows(w.attn.x, T));
        } else {
            RAD_ISSUE_N(c, op_sigmoid, T * g.n_head,
                        bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.gate, T));
            aqo = aq_o.issue(c, T);
            if (!aqo)
                RAD_ISSUE(c, op_gate, brows(w.attn.x, T), brows(w.gate, T), brows(w.attn.x, T));
        }
        i8_o.issue(c, T);
        if (side) side->at(2);
        issue_ktq_proj(c, op_o, T, wt_o, w.attn.x, w.h.x, aqo);
    }
    if (own_ar && op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
}

}  /* namespace qwen4exp_ktq */

#endif /* RAD_BLOCK_ATTN_QSA_KTQ_H */
