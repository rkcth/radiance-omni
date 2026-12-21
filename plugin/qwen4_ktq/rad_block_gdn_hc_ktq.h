// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* rad_block_gdn_hc_ktq.h -- Gated DeltaNet with KTQ or rotated int8 (i8a8h) dense projections,
 * HyperConn external input, and configurable output_gate_type ("sigmoid" or "silu") for
 * Qwen4-Exp / Qwen4-MoE.
 *
 * Derived from Radiance's arch/common/rad_block_gdn_q.h and plugins/qwen35_ktq's
 * rad_block_gdn_ktq.h:
 * - Reads pre-normed input from HyperConn (`w.h`), writes block output to `w.h.x`, and skips
 *   the standalone all_reduce on steps where `HyperConn::write` fuses it.
 * - Hybrid i8a8h mode (`cfg.trunk_i8 = true`): uses stock `LinearQ` for fused `ssm_inz` (or
 *   separate `ssm_qkv` + `ssm_z`), `ssm_out`, fused BF16 `ssm_ab` (or separate `ssm_a`/`ssm_b`),
 *   and `gdn_conv_recurrent_update_had` + `QuantAct` (`had_quant_act_i8g`) for `w.o`.
 * - Pure-KTQ / BF16 mode (`cfg.trunk_i8 = false`): uses `KtqDenseWeight` (`ktqi_dense` or BF16
 *   fallback) for `in_proj_qkv`, `in_proj_z`, `out_proj`, and optional fused `ssm_ab`, with
 *   shared `KtqAq` input activation quantization (`aq_in`).
 * - Passes `cfg.act` ("sigmoid" for Qwen4-Exp / Qwen4-MoE, or "silu") to `gdn_gated_rmsnorm`,
 *   `gdn_recurrent_update`, and `gdn_conv_recurrent_update[_had]`.
 * - Supports single-sequence prefill checkpoint splitting (`batch->ckpt_cut`).
 */
#ifndef RAD_BLOCK_GDN_HC_KTQ_H
#define RAD_BLOCK_GDN_HC_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"

#include <cmath>
#include <cstring>

namespace qwen4exp_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct GdnHcKTQ {
    struct Config {
        int64_t     n_head_k     = 0;   /* per rank */
        int64_t     head_k       = 0;
        int64_t     n_head_v     = 0;   /* per rank */
        int64_t     n_head_v_all = 0;   /* model-wide value heads */
        int64_t     head_v       = 0;
        int64_t     conv_width   = 4;
        int64_t     chunk        = 64;
        int64_t     a_rows       = 0;
        int64_t     b_rows       = 0;
        int64_t     ab_rows      = 0;   /* > 0: fused ssm_ab KTQ trellis weight */
        const char* act          = "sigmoid";
        bool        trunk_i8     = false;   /* true: LinearQ (i8a8h); false: KtqDenseWeight / BF16 */
        bool        fused_inz    = false;   /* true: fused ssm_inz [q|k|v|z] + fused BF16 ssm_ab */
        bool        fused_ab_bf16 = false;  /* pure-KTQ: fused BF16 ssm_ab via map_concat(a, b) */

        int64_t k_dim()    const { return n_head_k * head_k; }
        int64_t v_dim()    const { return n_head_v * head_v; }
        int64_t conv_dim() const { return 2 * k_dim() + v_dim(); }
        int64_t ab_dim()   const { return a_rows + b_rows; }
    };

    struct Wire {
        ActQ      h{};                  /* [max_tok, n_embd]              HyperConn normed in, out_proj out */
        rad_buf   in   = 0;             /* [max_tok, conv_dim] or [max_tok, conv_dim+v_dim] when fused_inz */
        rad_buf   a    = 0;             /* [max_tok, a_rows] */
        rad_buf   b    = 0;             /* [max_tok, b_rows] */
        rad_buf   ab   = 0;             /* [max_tok, ab_rows] or [max_tok, ab_dim] when fused_inz */
        rad_buf   z    = 0;             /* [max_tok, v_dim]               output gate (non-fused_inz) */
        rad_buf   q    = 0;             /* [max_tok, n_head_k, head_k] */
        rad_buf   k    = 0;             /* [max_tok, n_head_k, head_k] */
        rad_buf   v    = 0;             /* [max_tok, n_head_v, head_v] */
        rad_buf   gdec = 0;             /* [max_tok, n_head_v] f32 */
        rad_buf   beta = 0;             /* [max_tok, n_head_v] f32 */
        rad_buf   kkt  = 0;             /* [max_tok, n_head_v, chunk] bf16 */
        ActQ      o{};                  /* [max_tok, n_head_v, head_v] */
        KtqAqBuf* aq   = nullptr;       /* shared KTQ AQ row buffer (pure-KTQ a8g128 containers) */
    };

    struct Src {
        const char* in_qkv   = nullptr;   /* linear_attn.in_proj_qkv.weight */
        const char* in_z     = nullptr;   /* linear_attn.in_proj_z.weight */
        const char* in_a     = nullptr;   /* linear_attn.in_proj_a.weight */
        const char* in_b     = nullptr;   /* linear_attn.in_proj_b.weight */
        const char* conv1d   = nullptr;   /* linear_attn.conv1d.weight */
        const char* a_log    = nullptr;   /* linear_attn.A_log */
        const char* dt_bias  = nullptr;   /* linear_attn.dt_bias */
        const char* out_norm = nullptr;   /* linear_attn.norm.weight */
        const char* out      = nullptr;   /* linear_attn.out_proj.weight */
    };

    Geom        g{};
    Config      cfg{};
    Wire        w{};
    Src         src{};
    int         layer    = 0;
    rad_kvgroup kv_state = 0;
    rad_kvgroup kv_conv  = 0;

    rad_weight     w_conv = 0, w_a_log = 0, w_dt_bias = 0, w_out_norm = 0;
    rad_weight     w_a = 0, w_b = 0, w_ab = 0;
    KtqDenseWeight wt_in{}, wt_z{}, wt_out{}, wt_ab{};
    LinearQ        in_lin{}, z_lin{}, out_lin{};
    QuantAct       q_o{};
    KtqAq          aq_in{}, aq_out{};
    KtqI8In        i8_in{}, i8_out{};
    bool           cr_codes = false;

    rad_op  op_in = 0, op_a = 0, op_b = 0, op_ab = 0, op_z = 0;
    rad_op  op_conv_prep = 0, op_kkt = 0, op_scan = 0, op_gnorm = 0;
    rad_op  op_conv_update = 0, op_recur = 0, op_cr = 0;
    int64_t cr_rows = 0;
    rad_op  op_out = 0, op_ar = 0, op_ar_ov = 0;
    int     ar_overlap = 0;
    rad_op  op_pf_out = 0, op_pf_out_v = 0;
    int64_t pf_out_rows = 0, pf_out_seqs = 0, pf_out_v_rows = 0;

    rad_weight pf_out_weight() const { return cfg.trunk_i8 ? out_lin.w : wt_out.pf_weight(); }
    int64_t pf_out_bytes(int64_t max_bytes) const {
        return cfg.trunk_i8 ? max_bytes : wt_out.pf_bytes(max_bytes);
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                 rad_kvgroup state, rad_kvgroup conv, const Wire& wire, const Src& s);
    void step(RadCtx* c, const RadBatch* batch, bool own_ar = true,
              ArPieces* pieces = nullptr) const;
    bool issues_ar() const { return op_ar != 0; }
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows) const {
        RAD_ISSUE_N(c, op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
};

inline int GdnHcKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                             rad_kvgroup state, rad_kvgroup conv, const Wire& wire,
                             const Src& s) {
    g = geom;
    cfg = c;
    w = wire;
    src = s;
    layer = l;
    kv_state = state;
    kv_conv = conv;

    if (!w.h.x || !w.in || !w.q || !w.k || !w.v || !w.gdec || !w.beta || !w.kkt || !w.o.x)
        return RAD_E_INVAL;
    const bool bf16_fused_ab = !cfg.trunk_i8 && cfg.ab_rows == 0 && cfg.fused_ab_bf16;
    if (!cfg.fused_inz && !w.z) return RAD_E_INVAL;
    if ((cfg.fused_inz || bf16_fused_ab) && (!w.ab || !src.in_a || !src.in_b)) return RAD_E_INVAL;
    if (cfg.n_head_k <= 0 || cfg.head_k <= 0 || cfg.n_head_v <= 0 || cfg.head_v <= 0 ||
        cfg.conv_width <= 0 || cfg.chunk <= 0)
        return RAD_E_INVAL;
    if (cfg.ab_rows > 0 &&
        (cfg.ab_rows < cfg.a_rows + cfg.b_rows || cfg.ab_rows % 128 || !w.ab))
        return RAD_E_INVAL;
    if (cfg.n_head_v % cfg.n_head_k != 0) {
        std::fprintf(stderr, "radiance: %lld value heads is not a multiple of %lld key heads\n",
                     (long long)cfg.n_head_v, (long long)cfg.n_head_k);
        return RAD_E_INVAL;
    }
    if (!cfg.act ||
        (std::strcmp(cfg.act, "silu") != 0 && std::strcmp(cfg.act, "sigmoid") != 0)) {
        std::fprintf(stderr, "radiance: GDN output_gate_type '%s' is unsupported (expected silu "
                             "or sigmoid)\n", cfg.act ? cfg.act : "(null)");
        return RAD_E_INVAL;
    }

    const double  q_scale  = 1.0 / std::sqrt((double)cfg.head_k);
    const int64_t v_dim    = cfg.v_dim();
    const int64_t conv_dim = cfg.conv_dim();
    const bool    fused_ab = cfg.ab_rows > 0 || cfg.fused_inz || bf16_fused_ab;
    const rad_buf z_buf    = cfg.fused_inz ? w.in : w.z;

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_conv1d.weight", l), src.conv1d));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_a_log", l),         src.a_log));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_dt.bias", l),       src.dt_bias));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_norm.weight", l),   src.out_norm));

    if (cfg.trunk_i8) {
        if (cfg.fused_inz) {
            RAD_ARCH_TRY(in_lin.declare(b, nm, g, nm.f("blk.%d.ssm_inz", l), conv_dim + v_dim,
                                        g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                        { src.in_qkv, src.in_z }, w.h, w.in, 0,
                                        { cfg.k_dim(), cfg.k_dim(), cfg.v_dim(), cfg.v_dim() }));
            RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ssm_ab.weight", l), { src.in_a, src.in_b }));
            w_ab = decl_w(b, nm.f("blk.%d.ssm_ab.weight", l), RAD_BF16,
                          { cfg.ab_dim(), g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                          grp_layer(l), 0, { cfg.a_rows, cfg.b_rows });
            if (!w_ab) return RAD_E_INVAL;
            op_ab = rw(b, RAD_OP(b, "gemm_nt",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                            RAD_INT("N", cfg.ab_dim()),
                                            RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                                 RAD_WEIGHTS(w_ab)),
                       {w.h.x}, {w.ab});
        } else {
            RAD_ARCH_TRY(in_lin.declare(b, nm, g, nm.f("blk.%d.ssm_qkv", l), conv_dim, g.n_embd,
                                        RAD_SHARD_ROW, grp_layer(l), { src.in_qkv }, w.h, w.in, 0,
                                        { cfg.k_dim(), cfg.k_dim(), cfg.v_dim() }));
            RAD_ARCH_TRY(z_lin.declare(b, nm, g, nm.f("blk.%d.ssm_z", l), v_dim, g.n_embd,
                                       RAD_SHARD_ROW, grp_layer(l), { src.in_z }, w.h, w.z));
            if (src.in_a) RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_a.weight", l), src.in_a));
            if (src.in_b) RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_b.weight", l), src.in_b));
            w_a = decl_w(b, nm.f("blk.%d.ssm_a.weight", l), RAD_BF16, {cfg.a_rows, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
            w_b = decl_w(b, nm.f("blk.%d.ssm_b.weight", l), RAD_BF16, {cfg.b_rows, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
            op_a = rw(b, RAD_OP(b, "gemm_nt",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cfg.a_rows),
                                           RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_a)),
                      {w.h.x}, {w.a});
            op_b = rw(b, RAD_OP(b, "gemm_nt",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cfg.b_rows),
                                           RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_b)),
                      {w.h.x}, {w.b});
        }
    } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_qkv.weight", l), src.in_qkv));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_z.weight", l),   src.in_z));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_out.weight", l), src.out));
        if (bf16_fused_ab) {
            RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ssm_ab.weight", l), { src.in_a, src.in_b }));
        } else {
            if (src.in_a && cfg.ab_rows == 0)
                RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_a.weight", l), src.in_a));
            if (src.in_b && cfg.ab_rows == 0)
                RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_b.weight", l), src.in_b));
        }

        int64_t qkv_parts[3] = {cfg.k_dim(), cfg.k_dim(), cfg.v_dim()};
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ssm_qkv.weight", l), conv_dim, g.n_embd,
                                     RAD_SHARD_ROW, grp_layer(l), 3, qkv_parts, &wt_in, g.world));
        if (cfg.ab_rows > 0) {
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ssm_ab.weight", l), cfg.ab_rows, g.n_embd,
                                         RAD_SHARD_NONE, grp_layer(l), 0, nullptr, &wt_ab, g.world));
            if (!wt_ab.is_ktq && !wt_ab.is_i8) {
                std::fprintf(stderr, "radiance: blk.%d.ssm_ab.weight is not an ktqi or int8 weight\n", l);
                return RAD_E_FORMAT;
            }
        } else if (bf16_fused_ab) {
            w_ab = decl_w(b, nm.f("blk.%d.ssm_ab.weight", l), RAD_BF16,
                          { cfg.ab_dim(), g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                          grp_layer(l), 0, { cfg.a_rows, cfg.b_rows });
            if (!w_ab) return RAD_E_INVAL;
        } else {
            w_a = decl_w(b, nm.f("blk.%d.ssm_a.weight", l), RAD_BF16, {cfg.a_rows, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
            w_b = decl_w(b, nm.f("blk.%d.ssm_b.weight", l), RAD_BF16, {cfg.b_rows, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        }
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ssm_z.weight", l), v_dim, g.n_embd,
                                     RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_z, g.world));
        if (cfg.ab_rows > 0)
            RAD_ARCH_TRY(ktq_act_same("ssm qkv / z / ab", l, {&wt_in, &wt_z, &wt_ab}));
        else
            RAD_ARCH_TRY(ktq_act_same("ssm qkv / z", l, {&wt_in, &wt_z}));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ssm_out.weight", l), g.n_embd, v_dim,
                                     RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_out, g.world));

        if (cfg.ab_rows > 0) {
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0, g.act_dtype,
                                       {&wt_in, &wt_z, &wt_ab}, w.aq, w.h.x, 0, 0, 0));
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ssm_in", l), g.max_tok, g.n_embd, w.h.x,
                                       {&wt_in, &wt_z, &wt_ab}));
            op_in = decl_ktq_proj(b, g.max_tok, conv_dim, g.n_embd, g.dtype, wt_in, w.h.x, w.in,
                                  &aq_in, KtqAq::plane_of({&wt_in, &wt_z, &wt_ab}, &wt_in));
            op_ab = decl_ktq_proj(b, g.max_tok, cfg.ab_rows, g.n_embd, g.dtype, wt_ab, w.h.x, w.ab,
                                  &aq_in, KtqAq::plane_of({&wt_in, &wt_z, &wt_ab}, &wt_ab));
            op_z  = decl_ktq_proj(b, g.max_tok, v_dim, g.n_embd, g.dtype, wt_z, w.h.x, w.z,
                                  &aq_in, KtqAq::plane_of({&wt_in, &wt_z, &wt_ab}, &wt_z));
        } else {
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0, g.act_dtype,
                                       {&wt_in, &wt_z}, w.aq, w.h.x, 0, 0, 0));
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ssm_in", l), g.max_tok, g.n_embd, w.h.x,
                                       {&wt_in, &wt_z}));
            op_in = decl_ktq_proj(b, g.max_tok, conv_dim, g.n_embd, g.dtype, wt_in, w.h.x, w.in,
                                  &aq_in, KtqAq::plane_of({&wt_in, &wt_z}, &wt_in));
            if (bf16_fused_ab) {
                op_ab = rw(b, RAD_OP(b, "gemm_nt",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                RAD_INT("N", cfg.ab_dim()),
                                                RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(w_ab)),
                           {w.h.x}, {w.ab});
            } else {
                op_a = rw(b, RAD_OP(b, "gemm_nt",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cfg.a_rows),
                                               RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(w_a)),
                          {w.h.x}, {w.a});
                op_b = rw(b, RAD_OP(b, "gemm_nt",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cfg.b_rows),
                                               RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(w_b)),
                          {w.h.x}, {w.b});
            }
            op_z  = decl_ktq_proj(b, g.max_tok, v_dim, g.n_embd, g.dtype, wt_z, w.h.x, w.z,
                                  &aq_in, KtqAq::plane_of({&wt_in, &wt_z}, &wt_z));
        }
    }

    w_conv = decl_w(b, nm.f("blk.%d.ssm_conv1d.weight", l), RAD_BF16,
                    {conv_dim, cfg.conv_width},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l), 0,
                    {cfg.k_dim(), cfg.k_dim(), cfg.v_dim()});
    w_a_log = decl_w(b, nm.f("blk.%d.ssm_a_log", l), RAD_F32, {cfg.n_head_v},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
    w_dt_bias = decl_w(b, nm.f("blk.%d.ssm_dt.bias", l), RAD_F32, {cfg.n_head_v},
                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
    w_out_norm = decl_w(b, nm.f("blk.%d.ssm_norm.weight", l), RAD_F32, {cfg.head_v},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    op_conv_prep = rw(b, RAD_OP(b, "gdn_conv_prep",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_k", cfg.head_k),
                                     RAD_INT("head_v", cfg.head_v), RAD_INT("chunk", cfg.chunk),
                                     RAD_INT("conv_width", cfg.conv_width)),
                          RAD_WEIGHTS(w_conv, w_a_log, w_dt_bias)),
                      fused_ab ? std::initializer_list<rad_buf>{w.in, w.ab}
                               : std::initializer_list<rad_buf>{w.in, w.a, w.b},
                      {w.q, w.k, w.v, w.gdec, w.beta});
    op_kkt = rw(b, RAD_OP(b, "gdn_kkt_solve",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_k", cfg.head_k)),
                    RAD_NOWEIGHTS),
                {w.k, w.beta, w.gdec}, {w.kkt});
    op_scan = rw(b, RAD_OP(b, "gdn_chunk_scan",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_k", cfg.head_k),
                                RAD_INT("head_v", cfg.head_v), RAD_F64("scale", q_scale)),
                     RAD_NOWEIGHTS),
                 {w.q, w.k, w.v, w.kkt, w.gdec, w.beta}, {w.o.x});
    op_gnorm = rw(b, RAD_OP(b, "gdn_gated_rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("channels", cfg.head_v),
                                 RAD_F64("eps", g.eps), RAD_STR("act", cfg.act)),
                      RAD_WEIGHTS(w_out_norm)),
                  {w.o.x, z_buf}, {w.o.x});

    op_conv_update = rw(b, RAD_OP(b, "gdn_conv_update",
                            RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                       RAD_INT("head_k", cfg.head_k),
                                       RAD_INT("head_v", cfg.head_v),
                                       RAD_INT("conv_width", cfg.conv_width)),
                            RAD_WEIGHTS(w_conv)),
                        {w.in}, {w.q, w.k, w.v});
    op_recur = rw(b, RAD_OP(b, "gdn_recurrent_update",
                      RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_k", cfg.head_k),
                                 RAD_INT("head_v", cfg.head_v), RAD_INT("n_head_v", cfg.n_head_v),
                                 RAD_F64("scale", q_scale), RAD_F64("eps", g.eps),
                                 RAD_STR("act", cfg.act),
                                 RAD_STR("state_form",
                                         g.max_spec > 0 ? "anchor" : "per_candidate")),
                      RAD_WEIGHTS(w_a_log, w_dt_bias, w_out_norm)),
                  fused_ab ? std::initializer_list<rad_buf>{w.q, w.k, w.v, w.ab, z_buf}
                           : std::initializer_list<rad_buf>{w.q, w.k, w.v, w.a, w.b, z_buf},
                  {w.o.x});
    if (op_recur && cfg.trunk_i8 && w.o.cq() && !w.o.q8_rot) {
        const rad_buf oq[2] = { w.o.cq(), w.o.cs() };
        RAD_ARCH_TRY(rad_op_writes(b, op_recur, oq, 2));
    }

    if (ktq_fuse_on(KTQ_FUSE_GDN)) {
        const int64_t hi = g.max_tok < 8 ? g.max_tok : 8;
        const bool cr_wide = cfg.trunk_i8 && w.o.q8_rot && w.o.g8 == RAD_I8_GROUP_WIDE &&
                             cfg.n_head_v % 2 == 0;
        cr_codes = cfg.trunk_i8 && w.o.cq() &&
                   (!w.o.q8_rot || w.o.g8 == RAD_SCALE_GROUP || cr_wide);
        const char* cr_name = (cfg.trunk_i8 && w.o.q8_rot && cr_codes)
                                  ? "gdn_conv_recurrent_update_had"
                                  : "gdn_conv_recurrent_update";
        if (rad_op_declared(b, cr_name)) {
            const RadParam cp[] = {
                RAD_RANGE("q_len", 1, hi), RAD_INT("head_k", cfg.head_k),
                RAD_INT("head_v", cfg.head_v), RAD_INT("conv_width", cfg.conv_width),
                RAD_INT("n_head_v", cfg.n_head_v), RAD_F64("scale", q_scale),
                RAD_F64("eps", g.eps), RAD_STR("act", cfg.act),
                RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate"),
                RAD_INT("group", RAD_I8_GROUP_WIDE)
            };
            const rad_weight cw[] = { w_conv, w_a_log, w_dt_bias, w_out_norm };
            const rad_op o = rad_decl_op(b, cr_name, cp,
                                         (int)(sizeof cp / sizeof *cp) - (cr_wide && cr_codes ? 0 : 1),
                                         cw, 4);
            if (o && rad_op_resolved(b, o)) {
                op_cr = rw(b, o,
                           fused_ab ? std::initializer_list<rad_buf>{w.in, w.ab, z_buf}
                                    : std::initializer_list<rad_buf>{w.in, w.a, w.b, z_buf},
                           {w.o.x});
                if (cr_codes) {
                    const rad_buf oq[2] = { w.o.cq(), w.o.cs() };
                    RAD_ARCH_TRY(rad_op_writes(b, op_cr, oq, 2));
                }
                if (g.max_spec + 1 <= hi) cr_rows = hi;
            }
        }
    }

    if (cfg.trunk_i8) {
        RAD_ARCH_TRY(q_o.declare(b, g, w.o, v_dim));
        RAD_ARCH_TRY(out_lin.declare(b, nm, g, nm.f("blk.%d.ssm_out", l), g.n_embd, v_dim,
                                     RAD_SHARD_COL, grp_layer(l), { src.out }, w.o, w.h.x));
    } else {
        if (w.aq && wt_out.is_ktq && ktq_kernel_opts().int8_verify) {
            RAD_ARCH_TRY(aq_out.declare(b, g.max_tok, v_dim, "none", 0.0, 0.0, g.act_dtype,
                                        {&wt_out}, w.aq, w.o.x, 0, 0, 0, /*allow_xb=*/false));
        }
        RAD_ARCH_TRY(i8_out.declare(b, nm.f("blk.%d.ssm_out", l), g.max_tok, v_dim, w.o.x,
                                    {&wt_out}));
        op_out = decl_ktq_proj(b, g.max_tok, g.n_embd, v_dim, g.dtype, wt_out, w.o.x, w.h.x,
                               aq_out.op ? &aq_out : nullptr, 0);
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

    const bool proj_ok = cfg.trunk_i8
                             ? (in_lin.op && out_lin.op &&
                                (cfg.fused_inz ? (op_ab != 0) : (z_lin.op && op_a && op_b)))
                             : (op_in &&
                                ((cfg.ab_rows > 0 || bf16_fused_ab) ? op_ab != 0 : (op_a && op_b)) &&
                                op_z && op_out);
    return (proj_ok && w_conv && w_a_log && w_dt_bias && w_out_norm && op_conv_prep && op_kkt &&
            op_scan && op_gnorm && op_conv_update && op_recur)
               ? RAD_OK
               : RAD_E_INVAL;
}

inline void GdnHcKTQ::step(RadCtx* c, const RadBatch* batch, bool own_ar,
                           ArPieces* pieces) const {
    const RadKVGroupBatch* st = kv_batch(batch, kv_state);
    const RadKVGroupBatch* cv = kv_batch(batch, kv_conv);
    const int32_t* st_idx = st ? st->state_index : nullptr;
    const int64_t  st_w   = st && st->state_index_pitch > 0 ? st->state_index_pitch : 1;
    const int32_t* cv_idx = cv ? cv->state_index : nullptr;

    const int64_t T        = batch->n_tok;
    const int64_t S        = batch->n_seq;
    const int64_t conv_dim = cfg.conv_dim();
    const int64_t v_dim    = cfg.v_dim();
    const int64_t in_w     = conv_dim + v_dim;

    if (cfg.trunk_i8) {
        if (cfg.fused_inz) {
            in_lin.step(c, w.h, w.in, T);
            RAD_ISSUE(c, op_ab, brows(w.h.x, T), RAD_W(w_ab), brows(w.ab, T));
        } else {
            in_lin.step(c, w.h, w.in, T);
            RAD_ISSUE(c, op_a, brows(w.h.x, T), RAD_W(w_a), brows(w.a, T));
            RAD_ISSUE(c, op_b, brows(w.h.x, T), RAD_W(w_b), brows(w.b, T));
            z_lin.step(c, w.h, w.z, T);
        }
    } else {
        const KtqAq* aqi = aq_in.issue(c, T);
        i8_in.issue(c, T);
        issue_ktq_proj(c, op_in, T, wt_in, w.h.x, w.in, aqi);
        if (cfg.ab_rows > 0) {
            issue_ktq_proj(c, op_ab, T, wt_ab, w.h.x, w.ab, aqi);
        } else if (cfg.fused_ab_bf16) {
            RAD_ISSUE(c, op_ab, brows(w.h.x, T), RAD_W(w_ab), brows(w.ab, T));
        } else {
            RAD_ISSUE(c, op_a, brows(w.h.x, T), RAD_W(w_a), brows(w.a, T));
            RAD_ISSUE(c, op_b, brows(w.h.x, T), RAD_W(w_b), brows(w.b, T));
        }
        issue_ktq_proj(c, op_z, T, wt_z, w.h.x, w.z, aqi);
    }

    auto gqkv = [&](int64_t n) {
        return cfg.fused_inz ? bcol(w.in, 0, conv_dim, n) : brows(w.in, n);
    };
    auto gz = [&](int64_t n) {
        return cfg.fused_inz ? bcol(w.in, conv_dim, v_dim, n) : brows(w.z, n);
    };
    auto gz_slice = [&](int64_t r0, int64_t rn) {
        return cfg.fused_inz ? bcol_at(w.in, r0, in_w, conv_dim, v_dim, rn)
                             : brow_slice(w.z, r0, rn, v_dim);
    };
    const bool    sharded_ab = cfg.fused_inz || (!cfg.trunk_i8 && cfg.ab_rows == 0 && cfg.fused_ab_bf16);
    const int64_t av0 = sharded_ab ? 0 : g.rank * cfg.a_rows;
    const int64_t bv0 = sharded_ab ? cfg.a_rows : cfg.n_head_v_all + g.rank * cfg.b_rows;
    const bool    fused_ab = cfg.ab_rows > 0 || sharded_ab;
    auto ga = [&](int64_t n) {
        return fused_ab ? bcol(w.ab, av0, cfg.a_rows, n) : brows(w.a, n);
    };
    auto gb = [&](int64_t n) {
        return fused_ab ? bcol(w.ab, bv0, cfg.b_rows, n) : brows(w.b, n);
    };

    int64_t D = 0, DT = 0;
    batch_split(batch, &D, &DT);
    const int32_t qd = batch->phase == RAD_PHASE_MIXED ? batch->max_q_len_decode : batch->max_q_len;
    const int64_t P  = S - D;
    const int64_t PT = T - DT;

    if (op_pf_out && D > 0 && D <= pf_out_seqs && P == 0 && T <= pf_out_rows) {
        const rad_op pf = op_pf_out_v && T >= pf_out_v_rows ? op_pf_out_v : op_pf_out;
        prefetch_beside(c, pf, pf_out_weight(), T);
    }

    if (D > 0 && op_cr && qd <= cr_rows) {
        RAD_ISSUE_N(c, op_cr, qd,
                    gqkv(DT), RAD_W(w_conv), RAD_NONE, kv_cache(kv_conv, layer),
                    praw(cv_idx, RAD_I32, D),
                    ga(DT), gb(DT),
                    RAD_W(w_a_log), RAD_W(w_dt_bias), kv_cache(kv_state, layer),
                    praw2(st_idx, RAD_I32, D, st_w), praw(batch->num_accepted, RAD_I32, D),
                    praw(batch->cu_seqlens, RAD_I32, D + 1),
                    gz(DT), RAD_W(w_out_norm), brows(w.o.x, DT),
                    cr_codes ? brows(w.o.cq(), DT) : RAD_NONE,
                    cr_codes ? brows(w.o.cs(), DT) : RAD_NONE);
        if (cfg.trunk_i8 && w.o.cq() && !cr_codes) q_o.step(c, T, 0, DT);
    } else if (D > 0) {
        RAD_ISSUE_N(c, op_conv_update, qd,
                    gqkv(DT), RAD_W(w_conv), RAD_NONE, kv_cache(kv_conv, layer),
                    praw(cv_idx, RAD_I32, D), praw(batch->num_accepted, RAD_I32, D),
                    praw(batch->cu_seqlens, RAD_I32, D + 1),
                    brows(w.q, DT), brows(w.k, DT), brows(w.v, DT));
        RAD_ISSUE_N(c, op_recur, qd,
                    brows(w.q, DT), brows(w.k, DT), brows(w.v, DT),
                    ga(DT), gb(DT),
                    RAD_W(w_a_log), RAD_W(w_dt_bias), kv_cache(kv_state, layer),
                    praw2(st_idx, RAD_I32, D, st_w), praw(batch->num_accepted, RAD_I32, D),
                    praw(batch->cu_seqlens, RAD_I32, D + 1),
                    gz(DT), RAD_W(w_out_norm), brows(w.o.x, DT),
                    (cfg.trunk_i8 && w.o.cq() && !w.o.q8_rot) ? brows(w.o.cq(), DT) : RAD_NONE,
                    (cfg.trunk_i8 && w.o.cq() && !w.o.q8_rot) ? brows(w.o.cs(), DT) : RAD_NONE);
        if (cfg.trunk_i8 && w.o.q8_rot) q_o.step(c, T, 0, DT);
    }

    if (P > 0) {
        const int64_t cut = batch->ckpt_cut;
        if (D == 0 && P == 1 && cut > 0 && cut < T && batch->ckpt_cu) {
            /* Split single-sequence prefill at ckpt_cut so the checkpoint snapshot lands on the
             * exact recurrent state after token `cut - 1`. */
            for (int part = 0; part < 2; ++part) {
                const int64_t r0 = part == 0 ? 0 : cut;
                const int64_t rn = part == 0 ? cut : T - cut;
                RAD_ISSUE_N(c, op_conv_prep, rn,
                            gqkv(T), RAD_W(w_conv), RAD_NONE, RAD_W(w_a_log),
                            RAD_W(w_dt_bias), kv_cache(kv_conv, layer),
                            praw(batch->ckpt_cu + part, RAD_I32, 2),
                            ga(T), gb(T),
                            praw(cv_idx, RAD_I32, 1),
                            praw(part == 0 ? batch->ctx_lens : batch->positions + cut, RAD_I32, 1),
                            brows(w.q, T), brows(w.k, T), brows(w.v, T),
                            brows(w.gdec, T), brows(w.beta, T));
                RAD_ISSUE_N(c, op_kkt, rn,
                            brows(w.k, T), brows(w.beta, T), brows(w.gdec, T),
                            praw(batch->ckpt_cu + part, RAD_I32, 2), brows(w.kkt, T));
                RAD_ISSUE_N(c, op_scan, rn,
                            brows(w.q, T), brows(w.k, T), brows(w.v, T), brows(w.kkt, T),
                            brows(w.gdec, T), brows(w.beta, T),
                            kv_cache(kv_state, layer), praw(batch->ckpt_cu + part, RAD_I32, 2),
                            brows(w.o.x, T), kv_cache(kv_state, layer),
                            praw2(st_idx, RAD_I32, 1, st_w));
                if (part == 0) {
                    rad_ckpt_snap(c, kv_conv, layer);
                    rad_ckpt_snap(c, kv_state, layer);
                }
                RAD_ISSUE_N(c, op_gnorm, rn,
                            brow_slice(w.o.x, r0, rn, v_dim), gz_slice(r0, rn),
                            RAD_W(w_out_norm), brow_slice(w.o.x, r0, rn, v_dim));
            }
            if (cfg.trunk_i8) q_o.step(c, T, 0, T);
        } else {
            RAD_ISSUE(c, op_conv_prep,
                      gqkv(T), RAD_W(w_conv), RAD_NONE, RAD_W(w_a_log), RAD_W(w_dt_bias),
                      kv_cache(kv_conv, layer), praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                      ga(T), gb(T),
                      praw(cv_idx ? cv_idx + D : nullptr, RAD_I32, P),
                      praw(batch->ctx_lens + D, RAD_I32, P),
                      brows(w.q, T), brows(w.k, T), brows(w.v, T),
                      brows(w.gdec, T), brows(w.beta, T));
            RAD_ISSUE(c, op_kkt,
                      brows(w.k, T), brows(w.beta, T), brows(w.gdec, T),
                      praw(batch->cu_seqlens + D, RAD_I32, P + 1), brows(w.kkt, T));
            RAD_ISSUE(c, op_scan,
                      brows(w.q, T), brows(w.k, T), brows(w.v, T), brows(w.kkt, T),
                      brows(w.gdec, T), brows(w.beta, T),
                      kv_cache(kv_state, layer), praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                      brows(w.o.x, T), kv_cache(kv_state, layer),
                      praw2(st_idx ? st_idx + D * st_w : nullptr, RAD_I32, P, st_w));
            if (!own_ar && pieces && pieces->cuts(T) && D == 0) {
                for (int64_t r0 = 0; r0 < T; r0 += pieces->rows) {
                    const int64_t n = (T - r0) < pieces->rows ? (T - r0) : pieces->rows;
                    RAD_ISSUE_N(c, op_gnorm, n,
                                brow_slice(w.o.x, r0, n, v_dim), gz_slice(r0, n),
                                RAD_W(w_out_norm), brow_slice(w.o.x, r0, n, v_dim));
                    if (cfg.trunk_i8) {
                        q_o.step(c, T, r0, n);
                        out_lin.step(c, w.o, w.h.x, T, r0, n);
                    } else {
                        i8_out.issue_rows(c, r0, n);
                        issue_ktq_proj_rows(c, op_out, n, r0, wt_out, w.o.x, v_dim,
                                            w.h.x, g.n_embd);
                    }
                    if (r0 + n < T) pieces->hand(r0, n);
                }
                return;
            }
            RAD_ISSUE_N(c, op_gnorm, PT,
                        brow_slice(w.o.x, DT, PT, v_dim), gz_slice(DT, PT),
                        RAD_W(w_out_norm), brow_slice(w.o.x, DT, PT, v_dim));
            if (cfg.trunk_i8) q_o.step(c, T, DT, PT);
        }
    }

    if (cfg.trunk_i8) {
        out_lin.step(c, w.o, w.h.x, T);
    } else {
        const KtqAq* aqo = aq_out.issue(c, T);
        i8_out.issue(c, T);
        issue_ktq_proj(c, op_out, T, wt_out, w.o.x, w.h.x, aqo);
    }
    if (own_ar && op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
}

}  /* namespace qwen4exp_ktq */

#endif /* RAD_BLOCK_GDN_HC_KTQ_H */
