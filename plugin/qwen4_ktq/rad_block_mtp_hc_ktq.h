// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* rad_block_mtp_hc_ktq.h -- KTQ multi-token-prediction head for wide gated-residual
 * (HyperConn) streams in Qwen4-Exp / Qwen4-MoE.
 *
 * Mirrors Radiance's arch/common/rad_block_mtp_hc.h, wiring AttnQsaKTQ, MoeQKTQ, HyperConn,
 * QsaIndexer, and the trunk's KTQ or BF16 lm_head so the 1-layer QSA MTP head works cleanly
 * whether its weights are KTQ or BF16.
 */
#ifndef RAD_BLOCK_MTP_HC_KTQ_H
#define RAD_BLOCK_MTP_HC_KTQ_H

#include <arch/rad_block_hc.h>
#include <arch/rad_block_mtp_q.h>
#include <arch/rad_block_vit.h>
#include <arch/rad_draft_head.h>
#include <rad_spechub.h>
#include "rad_qsa_ktq.h"
#include "rad_block_attn_qsa_ktq.h"
#include "rad_block_mlp_hc_ktq.h"
#include "rad_block_moe_q_ktq.h"
#include "ktq_dense_op.h"
#include "ktq_host_table.h"

#include <cstdio>

namespace qwen4exp_ktq {

using namespace rad::arch;
using namespace rad::ktq;

static constexpr int64_t kMtpDraftTopR = 8;

struct MtpHcKTQ {
    struct Wire {
        rad_buf             src    = 0;   /* [max_tok, hc * n_embd] trunk wide stream */
        rad_buf             hin    = 0;   /* [max_tok, hc * n_embd] round carry input */
        rad_buf             hw     = 0;   /* [max_tok, hc * n_embd] head wide stream */
        rad_buf             e      = 0;   /* [max_tok, n_embd] embedded next token */
        rad_buf             inj    = 0;   /* [max_tok, hc] HyperConn write gains */
        rad_buf             hout   = 0;   /* [max_logit_rows, n_embd] mixer output for lm_head */
        rad_buf             logits = 0;   /* [max_logit_rows, n_vocab] trunk logits buffer */
        ActQ                x{};          /* [max_tok, n_embd] narrow block input (+ optional i8a8h) */
        /* Optional 2-bit draft head working buffers (sized at max_logit_rows). */
        rad_buf             dq = 0, ds = 0, dsum = 0, dlog = 0, didx = 0, dval = 0;
        rad_buf             dpair = 0, dgath = 0;
        /* Optional --draft-coupling PERSIST buffers across serial draft rounds. */
        rad_buf             couple_draws = 0, couple_state = 0;
        AttnQsaKTQ::Wire   attn{};
        MoeQKTQ::Wire      mlp{};
        QsaIndexer::Wire    qsa{};
    };

    struct Src {
        const char*        fc_hidden          = nullptr;
        const char*        fc_embedding       = nullptr;
        const char*        pre_norm_hidden    = nullptr;
        const char*        pre_norm_embedding = nullptr;
        HyperConn::Src     hc_attn{}, hc_mlp{}, hc_mix{};
        AttnQsaKTQ::Src   attn{};
        MoeQKTQ::Src      mlp{};
        QsaIndexer::Config qsa{};
    };

    Geom    g{};
    Wire    w{};
    int     layer  = 0;
    int64_t rows   = 0;
    int     depth  = 0;
    int64_t ngroup = 0;
    bool    q2     = false;
    bool    mtp_attn_i8 = false;
    bool    mtp_sh_i8   = false;

    static const char* head_name(Names& nm) { return nm.f("mtp.draft_head.weight"); }
    static bool    head_sharded(const Geom& g) { return vocab_head_sharded(g); }
    static int64_t head_rows(const Geom& g)    { return vocab_head_rows(g); }

    rad_weight             w_tok = 0;
    KtqHostTable           tok_host{};
    rad_buf                b_e_host = 0;
    rad_op                 op_embed_copy = 0, op_embed_zero = 0;
    const KtqDenseWeight*  wt_lm = nullptr;
    rad_weight             w_lm_rr = 0;
    rad_op                 op_rr_ext = 0;
    rad_weight             rr_w[3] = {};
    rad_weight             w_fc_h = 0, w_fc_e = 0, w_pre_h = 0, w_pre_e = 0;
    DraftHeadQ2            dhead{};

    HyperConn        hc_attn{}, hc_mlp{}, mixer{};
    AttnQsaKTQ      attn{};
    QsaIndexerKTQ   qsa{};
    MoeQKTQ         mlp{};
    const int32_t*   qsa_win_cu = nullptr;

    bool      media = false;
    bool      src_f32 = false; /* trunk wide stream w.src is f32; narrow to bf16 w.hin on entry */
    MediaRows mrows{};

    rad_op  op_gather = 0, op_embed = 0, op_embed_ar = 0, op_enter = 0, op_carry = 0;
    rad_op  op_dsel = 0, op_dback = 0, op_logits = 0;
    rad_buf b_logits_span = 0;
    rad_op  op_logits_span = 0, op_logits_gather = 0;
    int64_t head_span_rows = 0;
    rad_op  op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                 rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd,
                 const KtqDenseWeight* lm_head, const HyperConn::Config& hc,
                 const MoeQKTQ::Config& moecfg, int draft_depth, const Wire& wire,
                 const Src& src, const KtqHostTable* host_tok = nullptr);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MtpHcKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                              rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd,
                              const KtqDenseWeight* lm_head, const HyperConn::Config& hc,
                              const MoeQKTQ::Config& moecfg, int draft_depth, const Wire& wire,
                              const Src& src, const KtqHostTable* host_tok) {
    g = geom;
    w = wire;
    layer = l;
    w_tok = tok_embd;
    tok_host = host_tok ? *host_tok : KtqHostTable{};
    b_e_host = 0;
    op_embed_copy = op_embed_zero = 0;
    wt_lm = lm_head;
    rows = g.max_tok;
    depth = draft_depth;
    /* Flat GemmaRMSNorm over the full [hc*n] wide row (matching vLLM/SGLang and stock v2.11.0). */
    ngroup = 1;
    q2 = false;
    mtp_attn_i8 = false;
    mtp_sh_i8 = false;
    w_lm_rr = 0;
    op_rr_ext = 0;
    b_logits_span = 0;
    op_logits_span = op_logits_gather = 0;
    head_span_rows = 0;
    for (int i = 0; i < 3; ++i) rr_w[i] = 0;
    for (int i = 0; i < RAD_MTP_COUPLE_MAX_ROUNDS; ++i) op_couple[i] = 0;

    if (rows <= 0 || !w_tok || !wt_lm || hc.hc <= 1) return RAD_E_INVAL;
    if (!w.src || !w.hin || !w.hw || !w.e || !w.hout || !w.logits || !w.x.x) return RAD_E_INVAL;
    const int64_t HN = hc.hc * g.n_embd;

    const char* nph = nm.f("mtp.pre_fc_norm_hidden.weight");
    const char* npe = nm.f("mtp.pre_fc_norm_embedding.weight");
    const char* nfh = nm.f("mtp.fc_hidden.weight");
    const char* nfe = nm.f("mtp.fc_embedding.weight");
    RAD_ARCH_TRY(map_copy(b, nph, src.pre_norm_hidden));
    RAD_ARCH_TRY(map_copy(b, npe, src.pre_norm_embedding));
    RAD_ARCH_TRY(map_copy(b, nfh, src.fc_hidden));
    RAD_ARCH_TRY(map_copy(b, nfe, src.fc_embedding));

    const uint32_t fdt = weight_codes_dtype(b, nfh, RAD_BF16);
    if (weight_codes_dtype(b, nfe, RAD_BF16) != fdt || (fdt != RAD_BF16 && fdt != RAD_F8E4M3)) {
        std::fprintf(stderr, "radiance: MTP fc_hidden is %s and fc_embedding %s; expected both "
                             "bf16 or both f8e4m3\n",
                     rad_dtype_name(fdt),
                     rad_dtype_name(weight_codes_dtype(b, nfe, RAD_BF16)));
        return RAD_E_DTYPE;
    }

    w_pre_h = decl_w(b, nph, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_pre_e = decl_w(b, npe, RAD_F32, {g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_h  = decl_w(b, nfh, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_e  = decl_w(b, nfe, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    if (!w_pre_h || !w_pre_e || !w_fc_h || !w_fc_e) return RAD_E_INVAL;

    if (src_f32) {
        if (!rad_op_declared(b, "gather_rows_f32")) {
            std::fprintf(stderr, "radiance: MTP with f32-residual requires gather_rows_f32 "
                                 "(load libr4d_qwen4moe.so in server.kernels)\n");
            return RAD_E_UNSUPPORTED;
        }
        op_gather = rw(b, RAD_OP(b, "gather_rows_f32",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", HN),
                                      RAD_STR("dtype", "f32"), RAD_STR("out_dtype", "bf16")),
                           RAD_NOWEIGHTS),
                       {w.src}, {w.hin});
    } else {
        op_gather = rw(b, RAD_OP(b, "gather_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", HN),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                       {w.src}, {w.hin});
    }
    if (tok_host.active()) {
        b_e_host = decl_b(b, nm.f("mtp_e_host"), g.act_dtype, {rows, g.n_embd}, RAD_BUF_TRANSIENT,
                          RAD_DOMAIN_HOST);
        if (!b_e_host) return RAD_E_INVAL;
        op_embed = tok_host.declare_op(b, rows, g.dtype, 1.0, 0, b_e_host);
        op_embed_copy = cast_op(b, rows, g.n_embd, g.dtype, g.dtype, b_e_host, w.e);
        if (!op_embed || !op_embed_copy) return RAD_E_INVAL;
    } else {
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", g.n_embd),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                     RAD_INT("vocab_offset", g.vocab_off)),
                          RAD_WEIGHTS(w_tok)),
                      {}, {w.e});
    }
    if (media) RAD_ARCH_TRY(mrows.declare(b, rows, g.n_embd, w.e));
    if (g.world > 1 && (!tok_host.active() || media)) {
        if (tok_host.active() && g.rank > 0) {
            op_embed_zero = rw(b, RAD_OP(b, "fill",
                                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", g.dtype), RAD_F64("value", 0.0)),
                                   RAD_NOWEIGHTS),
                               {}, {w.e});
            if (!op_embed_zero) return RAD_E_INVAL;
        }
        op_embed_ar = decl_all_reduce_exact(b, g, w.e, g.n_embd, rows, g.dtype);
    }

    op_enter = rw(b, RAD_OP(b, "mtp_enter",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_INT("hc", hc.hc), RAD_F64("eps", g.eps),
                                 RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                 RAD_INT("ngroup", ngroup),
                                 RAD_STR("fc", fdt == RAD_F8E4M3 ? "e4m3" : "bf16")),
                      RAD_WEIGHTS(w_pre_h, w_pre_e, w_fc_h, w_fc_e)),
                  {w.hin, w.e}, {w.hw});

    /* Probe MTP attention encoding: use fused rotated i8a8h LinearQ path only when MTP attention
     * has no ktqi weight (mixed ktqi + per-tensor i8a8h falls through to AttnQsaKTQ + KtqI8In). */
    {
        const char* qg_wn = nm.f("blk.%d.attn_qg.weight", l);
        if (!attn.qg_lin.mapped) {
            RAD_ARCH_TRY(map_copy(b, qg_wn, src.attn.qg));
            attn.qg_lin.mapped = true;
        }
        bool any_mtp_ktq = false;
        const char* mtp_wns[4] = {
            qg_wn,
            nm.f("blk.%d.attn_k.weight", l),
            nm.f("blk.%d.attn_v.weight", l),
            nm.f("blk.%d.attn_output.weight", l),
        };
        for (const char* wn : mtp_wns) {
            RadEncoding te{};
            if (weight_enc(b, wn, &te) && ktqi_encoding_is(&te)) {
                any_mtp_ktq = true;
                break;
            }
        }
        RadEncoding qg_enc{};
        if (!any_mtp_ktq && weight_enc(b, qg_wn, &qg_enc) && !ktqi_encoding_is(&qg_enc) &&
            (linear_is_w8h(qg_enc) || linear_is_wnh(qg_enc))) {
            if (linear_w8h_group(qg_enc) != RAD_SCALE_GROUP) {
                std::fprintf(stderr,
                             "radiance: MTP rotated int8 attention requires scale group %d "
                             "(got %lld)\n",
                             RAD_SCALE_GROUP, (long long)linear_w8h_group(qg_enc));
                return RAD_E_UNSUPPORTED;
            }
            mtp_attn_i8 = true;
        }
    }

    HyperConn::Config hca = hc;
    Geom g_attn = g;
    HyperConn::Wire hwa{};
    hwa.h   = w.hw;
    hwa.inj = w.inj;
    AttnQsaKTQ::Wire aw = w.attn;
    if (mtp_attn_i8) {
        if (!w.x.q8 || !w.x.s8 || !w.x.q8_rot || !aw.attn.q8 || !aw.attn.s8 || !aw.attn.q8_rot) {
            std::fprintf(stderr, "radiance: MTP rotated int8 attention requires rotated i8 "
                                 "activation buffers\n");
            return RAD_E_INVAL;
        }
        hca.quant     = 1;
        hca.codes_i8  = 1;
        g_attn.w_bf16 = false;
        hwa.x         = w.x;
        aw.h          = w.x;
        aw.aq         = nullptr;
    } else {
        hca.quant     = 0;
        hca.codes_i8  = 0;
        g_attn.w_bf16 = true;
        hwa.x         = ActQ{};
        hwa.x.x       = w.x.x;
        aw.h          = ActQ{};
        aw.h.x        = w.x.x;
        aw.attn       = ActQ{};
        aw.attn.x     = w.attn.attn.x;
    }
    RAD_ARCH_TRY(hc_attn.declare(b, nm, g_attn, nm.f("mtp.attn_hc"), hca, hwa, src.hc_attn));

    attn.trunk_i8 = mtp_attn_i8;
    RAD_ARCH_TRY(attn.declare(b, nm, g_attn, l, kv, rotary_dim, aw, src.attn));
    if (src.qsa.qk_proj) {
        RAD_ARCH_TRY(qsa.declare(b, nm, g_attn, l, src.qsa, w.qsa, aw.h, qsa_bk));
    }

    op_dsel = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", HN),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 {w.hw}, {w.hin});
    op_dback = cast_op(b, g.max_logit_rows, HN, g.dtype, g.dtype, w.hin, w.hw);
    if (!op_dsel || !op_dback) return RAD_E_INVAL;

    MoeQKTQ::Src ms = src.mlp;
    ms.cfg = moecfg;
    ms.cfg.rows = moecfg.rows > 0 ? moecfg.rows : rows;
    if (ms.cfg.probed_layer != l) {
        ms.cfg.probed_layer = -1;
        ms.cfg.probed_expert = ms.cfg.expert_base;
        ms.cfg.probed_count = 0;
        MoeQKTQ::Config pcfg = ms.cfg;
        pcfg.expert_ktqi = 0;
        pcfg.expert_bf16 = 0;
        pcfg.expert_i8   = 0;
        pcfg.expert_iqr  = 0;
        pcfg.expert_w4   = 0;
        pcfg.expert_rot  = 0;
        pcfg.expert_nl   = 0;
        pcfg.expert_g64  = 0;
        pcfg.expert_w5   = 0;
        pcfg.expert_w6   = 0;
        pcfg.expert_ggml = 0;
        pcfg.expert_mx   = 0;
        pcfg.expert_f32_scale = 0;
        RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, l, ms, &pcfg));
        ms.cfg = pcfg;
    }

    /* Probe MTP shared expert gate_up so rotated i8a8h shared experts use the fast path while
     * BF16 / KTQ shared experts remain backward compatible. */
    if (ms.cfg.n_ff_shared > 0 && ms.shared) {
        const char* gu_wn = nm.f("blk.%d.ffn_gate_up_shexp.weight", l);
        const char* sh_g  = ms.shared_mlp_gate ? ms.shared_mlp_gate
                                               : nm.ckpt("%s.gate_proj.weight", ms.shared);
        const char* sh_u  = ms.shared_mlp_up   ? ms.shared_mlp_up
                                               : nm.ckpt("%s.up_proj.weight", ms.shared);
        if (!mlp.sh_gate_up.mapped) {
            RAD_ARCH_TRY(map_linear(b, gu_wn, { sh_g, sh_u }));
            mlp.sh_gate_up.mapped = true;
        }
        RadEncoding sh_enc{};
        if (weight_enc(b, gu_wn, &sh_enc) && !ktqi_encoding_is(&sh_enc) &&
            (linear_is_w8h(sh_enc) || linear_is_wnh(sh_enc))) {
            mtp_sh_i8 = true;
        }
    }

    const bool mlp_i8_in = mtp_sh_i8 || (ms.cfg.expert_rot != 0);
    HyperConn::Config hcm_mlp = hc;
    Geom g_mlp = g;
    HyperConn::Wire hwm{};
    hwm.h   = w.hw;
    hwm.inj = w.inj;
    MoeQKTQ::Wire mw = w.mlp;
    if (mlp_i8_in) {
        if (!w.x.q8 || !w.x.s8 || !w.x.q8_rot) {
            std::fprintf(stderr, "radiance: MTP rotated int8 FFN requires rotated i8 input "
                                 "buffers\n");
            return RAD_E_INVAL;
        }
        hcm_mlp.quant    = 1;
        hcm_mlp.codes_i8 = 1;
        g_mlp.w_bf16     = false;
        hwm.x            = w.x;
        mw.h             = w.x;
        mw.aq            = nullptr;
    } else {
        hcm_mlp.quant    = 0;
        hcm_mlp.codes_i8 = 0;
        g_mlp.w_bf16     = true;
        hwm.x            = ActQ{};
        hwm.x.x          = w.x.x;
        mw.h             = ActQ{};
        mw.h.x           = w.x.x;
    }
    if (!mtp_sh_i8) {
        mw.sff   = ActQ{};
        mw.sff.x = w.mlp.sff.x;
    } else if (!mw.sff.q8 || !mw.sff.s8) {
        std::fprintf(stderr, "radiance: MTP rotated int8 shared expert requires rotated i8 sff "
                             "buffers\n");
        return RAD_E_INVAL;
    }
    if (!ms.cfg.expert_rot) {
        mw.eff   = ActQ{};
        mw.eff.x = w.mlp.eff.x;
    } else if (!mw.eff.q8 || !mw.eff.s8 || !mw.eff.q8_rot) {
        std::fprintf(stderr, "radiance: MTP rotated experts require rotated i8 eff buffers\n");
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(hc_mlp.declare(b, nm, g_mlp, nm.f("mtp.ffn_hc"), hcm_mlp, hwm, src.hc_mlp));

    mlp.ar_out_take = hc_mlp.ar_take();
    RAD_ARCH_TRY(mlp.declare(b, nm, g_mlp, l, mw, ms, false, false, kArNone,
                             hc_mlp.op_ar_write != 0));
    {
        HyperConn::GatherSrc gs{};
        gs.ye     = mlp.w.edn;
        gs.ew     = mlp.w.ew;
        gs.sorted = mlp.w.sorted;
        if (mlp.gfold) {
            gs.sh = mlp.w.sout;
            gs.sg = mlp.w.sgate;
        }
        gs.top_k = mlp.c.top_k;
        gs.rows  = mlp.c.rows;
        RAD_ARCH_TRY(hc_mlp.declare_gather(b, gs));
        mlp.gather_out_rows  = hc_mlp.gather_rows;
        mlp.gather_out_rows6 = hc_mlp.gather_rows6;
    }

    op_carry = cast_op(b, rows, HN, g.dtype, g.dtype, w.hw, w.hin);

    HyperConn::Config hcm = hc;
    hcm.inject = 0;
    hcm.quant = 0;
    hcm.codes_i8 = 0;
    hcm.reduce = 0;
    HyperConn::Wire hwx{};
    hwx.h = w.hw;
    hwx.x.x = w.hout;
    RAD_ARCH_TRY(mixer.declare(b, nm, g, nm.f("mtp.output_hc"), hcm, hwx, src.hc_mix));

    q2 = w.dq && w.ds && w.dsum && w.dlog && w.didx && w.dval;
    if (q2) {
        const bool dh_shard = head_sharded(g) && w.dpair && w.dgath;
        const int  dh_split = dh_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int64_t hrows = dh_shard ? g.n_vocab : g.n_vocab_all;
        const char* dhn = head_name(nm);
        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f("mtp.draft_head.scale"),
                                           hrows, g.n_embd, dh_split, grp_layer(l)));
        RAD_ARCH_TRY(dhead.declare_gemm(b, g, g.max_logit_rows, hrows,
                                        w.hout, w.dq, w.ds, w.dsum, w.dlog));
        RAD_ARCH_TRY(dhead.topk.declare_topk(b, g, g.max_logit_rows, hrows, kMtpDraftTopR,
                                             g.dtype, dh_shard, w.dlog, w.didx, w.dval, w.dpair));
        const bool can_rr = dh_shard || g.world <= 1;
        if (can_rr && !wt_lm->is_ktq && wt_lm->w_bf16) {
            w_lm_rr = wt_lm->w_bf16;
            RAD_ARCH_TRY(dhead.declare_rerank(b, g, g.max_logit_rows, kMtpDraftTopR, g.n_vocab,
                                              dh_shard, w_lm_rr, w.hout, w.didx, w.dval, w.dpair));
        } else if (can_rr && wt_lm->is_ktqi) {
            op_rr_ext = decl_ktqi_rerank(b, *wt_lm, g, g.max_logit_rows, kMtpDraftTopR,
                                         dh_shard, rr_w);
            if (op_rr_ext) {
                const rad_buf rd[2] = { w.hout, w.didx };
                const rad_buf wr[3] = { w.didx, w.dval, w.dpair };
                rad_op_reads (b, op_rr_ext, rd, 2);
                rad_op_writes(b, op_rr_ext, wr, dh_shard ? 3 : 2);
            }
        }
        RAD_ARCH_TRY(dhead.topk.declare_gather_merge(b, g, g.max_logit_rows, kMtpDraftTopR,
                                                     g.dtype, w.dpair, w.dgath, w.didx, w.dval));
        const bool has_rerank = (dhead.op_drerank != 0 || op_rr_ext != 0);
        if (w.couple_draws || w.couple_state) {
            if (!w.couple_draws || !w.couple_state || depth < 1 ||
                depth > RAD_MTP_COUPLE_MAX_ROUNDS || !has_rerank ||
                (g.world > 1 && !dhead.topk.op_merge))
                return RAD_E_UNSUPPORTED;
            for (int round = 1; round <= depth; ++round) {
                op_couple[round - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n_vocab", g.n_vocab_all),
                               RAD_INT("round", round), RAD_INT("max_rounds", depth)),
                    RAD_NOWEIGHTS),
                    { w.didx, w.dval, w.couple_draws }, { w.didx, w.couple_state });
                if (!op_couple[round - 1]) return RAD_E_INVAL;
            }
        }
    } else if (wt_lm->is_ktq) {
        const int64_t lrows = wt_lm->replicated ? g.n_vocab_all : g.n_vocab;
        op_logits = decl_ktq_proj(b, g.max_logit_rows, lrows, g.n_embd, g.dtype, *wt_lm,
                                   w.hout, w.logits);
        if (wt_lm->is_ktqi && wt_lm->replicated && wt_lm->r16 && g.world > 1) {
            const int64_t V = g.n_vocab_all, Vr = V / g.world;
            if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
                const int64_t srows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
                b_logits_span = decl_b(b, nm.f("mtp.logits_span"), RAD_F32, {srows, Vr});
                if (!b_logits_span) return RAD_E_INVAL;
                op_logits_span = decl_ktq_proj_span(b, srows, Vr, g.n_embd, *wt_lm, g.rank * Vr, V,
                                                    w.hout, b_logits_span);
                op_logits_gather = rw(b, RAD_OP(b, "all_gather",
                                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                                       RAD_RANGE("numel", Vr, srows * Vr),
                                                       RAD_STR("dtype", "f32"),
                                                       RAD_INT("row", Vr / 8)),
                                            RAD_NOWEIGHTS),
                                        {b_logits_span}, {w.logits});
                if (op_logits_span && op_logits_gather &&
                    rad_op_resolved(b, op_logits_span) && rad_op_resolved(b, op_logits_gather))
                    head_span_rows = srows;
                else
                    op_logits_span = op_logits_gather = 0;
            }
        }
    } else {
        op_logits = rw(b, RAD_OP(b, "logits_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                      RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(wt_lm->w_bf16)),
                       {w.hout}, {w.logits});
    }
    if (!op_gather || !op_embed || !op_enter || !op_carry || (!q2 && !op_logits))
        return RAD_E_INVAL;
    {
        rad_op last = op_logits_gather ? op_logits_gather : op_logits;
        if (q2) {
            last = dhead.topk.op_merge ? dhead.topk.op_merge
                 : op_rr_ext           ? op_rr_ext
                 : dhead.op_drerank    ? dhead.op_drerank
                                       : dhead.topk.op_topk;
            if (op_couple[0]) last = op_couple[depth - 1];
        }
        if (rad_op_reads(b, last, &w.hin, 1) < 0) return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline void MtpHcKTQ::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const int     r = batch->draft_pass;

    if (r == 1) {
        rad_step_fail(c, "MTP head received draft_pass == 1; round 1 runs on the history pass");
        return;
    }
    if (r < 0 && batch->n_out > 0) {
        RAD_ISSUE_N(c, op_gather, batch->n_out,
                    RAD_B(w.src), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(w.hin, batch->n_out));
    }
    if (tok_host.active()) {
        const bool mm_active = media && mrows.op && batch->n_mm_rows > 0;
        if (op_embed_zero && mm_active) {
            RAD_ISSUE_N(c, op_embed_zero, T, brows(w.e, T));
        } else {
            tok_host.issue(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), brows(b_e_host, T));
            RAD_ISSUE_N(c, op_embed_copy, T, brows(b_e_host, T), brows(w.e, T));
        }
        if (mm_active) {
            mrows.step(c, batch, w.e, T);
            if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * g.n_embd, brows(w.e, T), RAD_NONE);
        }
    } else {
        RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(w.e, T));
        if (media) mrows.step(c, batch, w.e, T);
        if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * g.n_embd, brows(w.e, T), RAD_NONE);
    }

    RAD_ISSUE_N(c, op_enter, T,
                brows(w.hin, T), brows(w.e, T),
                RAD_W(w_pre_h), RAD_W(w_pre_e), RAD_W(w_fc_h), RAD_W(w_fc_e),
                brows(w.hw, T));

    hc_attn.read_pieces(c, T);
    if (r < 0 && batch->n_draft_out <= 0) {
        if (qsa.on()) qsa.store(c, attn.w.h, batch);
        attn.store_kv(c, batch);
        return;
    }

    if (qsa.on()) {
        const int use = attn.qsa_use(batch);
        qsa.step(c, attn.w.h, batch, qsa_win_cu, use, true);
    }
    attn.step(c, batch, !hc_attn.takes_ar(T));
    hc_attn.write(c, T, 0, T);

    int64_t L = T;
    if (r < 0) {
        L = batch->n_draft_out;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.hw), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hin, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hin, L), brows(w.hw, L));
    }

    hc_mlp.read_pieces(c, L);
    mlp.step_rows(c, L);
    hc_mlp.write(c, L, 0, L);

    if (r < 0 ? depth > 1 : r < depth)
        RAD_ISSUE_N(c, op_carry, L, brows(w.hw, L), brows(w.hin, L));

    mixer.read(c, L, 0, L);
    if (q2) {
        dhead.step_logits(c, L, w.hout, w.dq, w.ds, w.dsum, w.dlog);
        if (op_rr_ext) {
            dhead.topk.step_topk(c, L, w.dlog, w.didx, w.dval, w.dpair);
            const RadOperand p_out = dhead.topk.sharded ? brows(w.dpair, L) : RAD_NONE;
            RAD_ISSUE_N(c, op_rr_ext, L, brows(w.hout, L),
                        RAD_W(rr_w[0]), RAD_W(rr_w[1]), RAD_W(rr_w[2]),
                        brows(w.didx, L), brows(w.didx, L), brows(w.dval, L), p_out);
            dhead.topk.step_merge(c, L, w.dpair, w.dgath, w.didx, w.dval);
        } else {
            dhead.step_topk_rerank_merge(c, L, w.hout, w.dlog, w.didx, w.dval,
                                         w.dpair, w.dgath, w_lm_rr);
        }
        if (op_couple[0]) {
            const int round = r < 0 ? 1 : r;
            if (round < 1 || round > depth) {
                rad_step_fail(c, "MTP coupled round exceeds the declared draft depth");
                return;
            }
            RAD_ISSUE_N(c, op_couple[round - 1], L, brows(w.didx, L), brows(w.dval, L),
                        praw(batch->seq_ids, RAD_I32, batch->n_seq),
                        brows(w.couple_draws, L), RAD_B(w.couple_state));
        }
    } else if (op_logits_span && L <= head_span_rows) {
        issue_ktq_proj(c, op_logits_span, L, *wt_lm, w.hout, b_logits_span);
        RAD_ISSUE_N(c, op_logits_gather, L * (g.n_vocab_all / g.world),
                    brows(b_logits_span, L), brows(w.logits, L));
    } else if (wt_lm->is_ktq) {
        issue_ktq_proj(c, op_logits, L, *wt_lm, w.hout, w.logits);
    } else {
        RAD_ISSUE_N(c, op_logits, L,
                    brows(w.hout, L), RAD_W(wt_lm->w_bf16), brows(w.logits, L));
    }
}

/* Dense twin of MtpHcKTQ for Qwen4 dense (`model_type: qwen4`): identical HyperConn + QSA
 * attention leg with a dense SwiGLU MLP (`MlpHcKTQ`) instead of routed MoE. */
struct MtpHcDenseKTQ {
    struct Wire {
        rad_buf             src    = 0;
        rad_buf             hin    = 0;
        rad_buf             hw     = 0;
        rad_buf             e      = 0;
        rad_buf             inj    = 0;
        rad_buf             hout   = 0;
        rad_buf             logits = 0;
        ActQ                x{};
        rad_buf             dq = 0, ds = 0, dsum = 0, dlog = 0, didx = 0, dval = 0;
        rad_buf             dpair = 0, dgath = 0;
        rad_buf             couple_draws = 0, couple_state = 0;
        AttnQsaKTQ::Wire   attn{};
        MlpHcKTQ::Wire     mlp{};
        QsaIndexer::Wire    qsa{};
    };

    struct Src {
        const char*        fc_hidden          = nullptr;
        const char*        fc_embedding       = nullptr;
        const char*        pre_norm_hidden    = nullptr;
        const char*        pre_norm_embedding = nullptr;
        HyperConn::Src     hc_attn{}, hc_mlp{}, hc_mix{};
        AttnQsaKTQ::Src   attn{};
        MlpHcKTQ::Src     mlp{};
        QsaIndexer::Config qsa{};
    };

    Geom    g{};
    Wire    w{};
    int     layer  = 0;
    int64_t rows   = 0;
    int     depth  = 0;
    int64_t ngroup = 0;
    bool    q2     = false;

    static const char* head_name(Names& nm) { return nm.f("mtp.draft_head.weight"); }
    static bool    head_sharded(const Geom& g) { return vocab_head_sharded(g); }
    static int64_t head_rows(const Geom& g)    { return vocab_head_rows(g); }

    rad_weight             w_tok = 0;
    KtqHostTable           tok_host{};
    rad_buf                b_e_host = 0;
    rad_op                 op_embed_copy = 0, op_embed_zero = 0;
    const KtqDenseWeight*  wt_lm = nullptr;
    rad_weight             w_lm_rr = 0;
    rad_op                 op_rr_ext = 0;
    rad_weight             rr_w[3] = {};
    rad_weight             w_fc_h = 0, w_fc_e = 0, w_pre_h = 0, w_pre_e = 0;
    DraftHeadQ2            dhead{};

    HyperConn        hc_attn{}, hc_mlp{}, mixer{};
    AttnQsaKTQ      attn{};
    QsaIndexerKTQ   qsa{};
    MlpHcKTQ        mlp{};
    const int32_t*   qsa_win_cu = nullptr;

    bool      media = false;
    bool      src_f32 = false; /* trunk wide stream w.src is f32; narrow to bf16 w.hin on entry */
    MediaRows mrows{};

    rad_op  op_gather = 0, op_embed = 0, op_embed_ar = 0, op_enter = 0, op_carry = 0;
    rad_op  op_dsel = 0, op_dback = 0, op_logits = 0;
    rad_buf b_logits_span = 0;
    rad_op  op_logits_span = 0, op_logits_gather = 0;
    int64_t head_span_rows = 0;
    rad_op  op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                 rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd,
                 const KtqDenseWeight* lm_head, const HyperConn::Config& hc,
                 int draft_depth, const Wire& wire, const Src& src,
                 const KtqHostTable* host_tok = nullptr);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MtpHcDenseKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                   rad_kvgroup kv, rad_kvgroup* qsa_bk, int64_t rotary_dim,
                                   rad_weight tok_embd, const KtqDenseWeight* lm_head,
                                   const HyperConn::Config& hc, int draft_depth, const Wire& wire,
                                   const Src& src, const KtqHostTable* host_tok) {
    g = geom;
    w = wire;
    layer = l;
    w_tok = tok_embd;
    tok_host = host_tok ? *host_tok : KtqHostTable{};
    b_e_host = 0;
    op_embed_copy = op_embed_zero = 0;
    wt_lm = lm_head;
    rows = g.max_tok;
    depth = draft_depth;
    /* Flat GemmaRMSNorm over the full [hc*n] wide row (matching vLLM/SGLang and stock v2.11.0). */
    ngroup = 1;
    q2 = false;
    w_lm_rr = 0;
    op_rr_ext = 0;
    b_logits_span = 0;
    op_logits_span = op_logits_gather = 0;
    head_span_rows = 0;
    for (int i = 0; i < 3; ++i) rr_w[i] = 0;
    for (int i = 0; i < RAD_MTP_COUPLE_MAX_ROUNDS; ++i) op_couple[i] = 0;

    if (rows <= 0 || !w_tok || !wt_lm || hc.hc <= 1) return RAD_E_INVAL;
    if (!w.src || !w.hin || !w.hw || !w.e || !w.hout || !w.logits || !w.x.x) return RAD_E_INVAL;
    const int64_t HN = hc.hc * g.n_embd;

    const char* nph = nm.f("mtp.pre_fc_norm_hidden.weight");
    const char* npe = nm.f("mtp.pre_fc_norm_embedding.weight");
    const char* nfh = nm.f("mtp.fc_hidden.weight");
    const char* nfe = nm.f("mtp.fc_embedding.weight");
    RAD_ARCH_TRY(map_copy(b, nph, src.pre_norm_hidden));
    RAD_ARCH_TRY(map_copy(b, npe, src.pre_norm_embedding));
    RAD_ARCH_TRY(map_copy(b, nfh, src.fc_hidden));
    RAD_ARCH_TRY(map_copy(b, nfe, src.fc_embedding));

    const uint32_t fdt = weight_codes_dtype(b, nfh, RAD_BF16);
    if (weight_codes_dtype(b, nfe, RAD_BF16) != fdt || (fdt != RAD_BF16 && fdt != RAD_F8E4M3)) {
        std::fprintf(stderr, "radiance: MTP fc_hidden is %s and fc_embedding %s; expected both "
                             "bf16 or both f8e4m3\n",
                     rad_dtype_name(fdt),
                     rad_dtype_name(weight_codes_dtype(b, nfe, RAD_BF16)));
        return RAD_E_DTYPE;
    }

    w_pre_h = decl_w(b, nph, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_pre_e = decl_w(b, npe, RAD_F32, {g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_h  = decl_w(b, nfh, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_e  = decl_w(b, nfe, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    if (!w_pre_h || !w_pre_e || !w_fc_h || !w_fc_e) return RAD_E_INVAL;

    if (src_f32) {
        if (!rad_op_declared(b, "gather_rows_f32")) {
            std::fprintf(stderr, "radiance: MTP with f32-residual requires gather_rows_f32 "
                                 "(load libr4d_qwen4moe.so in server.kernels)\n");
            return RAD_E_UNSUPPORTED;
        }
        op_gather = rw(b, RAD_OP(b, "gather_rows_f32",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", HN),
                                      RAD_STR("dtype", "f32"), RAD_STR("out_dtype", "bf16")),
                           RAD_NOWEIGHTS),
                       {w.src}, {w.hin});
    } else {
        op_gather = rw(b, RAD_OP(b, "gather_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", HN),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                       {w.src}, {w.hin});
    }
    if (tok_host.active()) {
        b_e_host = decl_b(b, nm.f("mtp_e_host"), g.act_dtype, {rows, g.n_embd}, RAD_BUF_TRANSIENT,
                          RAD_DOMAIN_HOST);
        if (!b_e_host) return RAD_E_INVAL;
        op_embed = tok_host.declare_op(b, rows, g.dtype, 1.0, 0, b_e_host);
        op_embed_copy = cast_op(b, rows, g.n_embd, g.dtype, g.dtype, b_e_host, w.e);
        if (!op_embed || !op_embed_copy) return RAD_E_INVAL;
    } else {
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", g.n_embd),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                     RAD_INT("vocab_offset", g.vocab_off)),
                          RAD_WEIGHTS(w_tok)),
                      {}, {w.e});
    }
    if (media) RAD_ARCH_TRY(mrows.declare(b, rows, g.n_embd, w.e));
    if (g.world > 1 && (!tok_host.active() || media)) {
        if (tok_host.active() && g.rank > 0) {
            op_embed_zero = rw(b, RAD_OP(b, "fill",
                                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", g.dtype), RAD_F64("value", 0.0)),
                                   RAD_NOWEIGHTS),
                               {}, {w.e});
            if (!op_embed_zero) return RAD_E_INVAL;
        }
        op_embed_ar = decl_all_reduce_exact(b, g, w.e, g.n_embd, rows, g.dtype);
    }

    op_enter = rw(b, RAD_OP(b, "mtp_enter",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_INT("hc", hc.hc), RAD_F64("eps", g.eps),
                                 RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                 RAD_INT("ngroup", ngroup),
                                 RAD_STR("fc", fdt == RAD_F8E4M3 ? "e4m3" : "bf16")),
                      RAD_WEIGHTS(w_pre_h, w_pre_e, w_fc_h, w_fc_e)),
                  {w.hin, w.e}, {w.hw});

    HyperConn::Config hcc = hc;
    hcc.quant = 0;
    hcc.codes_i8 = 0;
    Geom gm = g;
    gm.w_bf16 = true;
    HyperConn::Wire hwa{};
    hwa.h = w.hw;
    hwa.x.x = w.x.x;
    hwa.inj = w.inj;
    RAD_ARCH_TRY(hc_attn.declare(b, nm, gm, nm.f("mtp.attn_hc"), hcc, hwa, src.hc_attn));

    attn.trunk_i8 = false;
    RAD_ARCH_TRY(attn.declare(b, nm, gm, l, kv, rotary_dim, w.attn, src.attn));
    if (src.qsa.qk_proj) {
        ActQ qin{};
        qin.x = w.x.x;
        RAD_ARCH_TRY(qsa.declare(b, nm, gm, l, src.qsa, w.qsa, qin, qsa_bk));
    }

    op_dsel = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", HN),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 {w.hw}, {w.hin});
    op_dback = cast_op(b, g.max_logit_rows, HN, g.dtype, g.dtype, w.hin, w.hw);
    if (!op_dsel || !op_dback) return RAD_E_INVAL;

    HyperConn::Wire hwm{};
    hwm.h = w.hw;
    hwm.x.x = w.x.x;
    hwm.inj = w.inj;
    RAD_ARCH_TRY(hc_mlp.declare(b, nm, g, nm.f("mtp.ffn_hc"), hcc, hwm, src.hc_mlp));
    RAD_ARCH_TRY(mlp.declare(b, nm, g, l, w.mlp, src.mlp));

    op_carry = cast_op(b, rows, HN, g.dtype, g.dtype, w.hw, w.hin);

    HyperConn::Config hcm = hc;
    hcm.inject = 0;
    hcm.quant = 0;
    hcm.codes_i8 = 0;
    hcm.reduce = 0;
    HyperConn::Wire hwx{};
    hwx.h = w.hw;
    hwx.x.x = w.hout;
    RAD_ARCH_TRY(mixer.declare(b, nm, g, nm.f("mtp.output_hc"), hcm, hwx, src.hc_mix));

    q2 = w.dq && w.ds && w.dsum && w.dlog && w.didx && w.dval;
    if (q2) {
        const bool dh_shard = head_sharded(g) && w.dpair && w.dgath;
        const int  dh_split = dh_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int64_t hrows = dh_shard ? g.n_vocab : g.n_vocab_all;
        const char* dhn = head_name(nm);
        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f("mtp.draft_head.scale"),
                                           hrows, g.n_embd, dh_split, grp_layer(l)));
        RAD_ARCH_TRY(dhead.declare_gemm(b, g, g.max_logit_rows, hrows,
                                        w.hout, w.dq, w.ds, w.dsum, w.dlog));
        RAD_ARCH_TRY(dhead.topk.declare_topk(b, g, g.max_logit_rows, hrows, kMtpDraftTopR,
                                             g.dtype, dh_shard, w.dlog, w.didx, w.dval, w.dpair));
        const bool can_rr = dh_shard || g.world <= 1;
        if (can_rr && !wt_lm->is_ktq && wt_lm->w_bf16) {
            w_lm_rr = wt_lm->w_bf16;
            RAD_ARCH_TRY(dhead.declare_rerank(b, g, g.max_logit_rows, kMtpDraftTopR, g.n_vocab,
                                              dh_shard, w_lm_rr, w.hout, w.didx, w.dval, w.dpair));
        } else if (can_rr && wt_lm->is_ktqi) {
            op_rr_ext = decl_ktqi_rerank(b, *wt_lm, g, g.max_logit_rows, kMtpDraftTopR,
                                         dh_shard, rr_w);
            if (op_rr_ext) {
                const rad_buf rd[2] = { w.hout, w.didx };
                const rad_buf wr[3] = { w.didx, w.dval, w.dpair };
                rad_op_reads (b, op_rr_ext, rd, 2);
                rad_op_writes(b, op_rr_ext, wr, dh_shard ? 3 : 2);
            }
        }
        RAD_ARCH_TRY(dhead.topk.declare_gather_merge(b, g, g.max_logit_rows, kMtpDraftTopR,
                                                     g.dtype, w.dpair, w.dgath, w.didx, w.dval));
        const bool has_rerank = (dhead.op_drerank != 0 || op_rr_ext != 0);
        if (w.couple_draws || w.couple_state) {
            if (!w.couple_draws || !w.couple_state || depth < 1 ||
                depth > RAD_MTP_COUPLE_MAX_ROUNDS || !has_rerank ||
                (g.world > 1 && !dhead.topk.op_merge))
                return RAD_E_UNSUPPORTED;
            for (int round = 1; round <= depth; ++round) {
                op_couple[round - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n_vocab", g.n_vocab_all),
                               RAD_INT("round", round), RAD_INT("max_rounds", depth)),
                    RAD_NOWEIGHTS),
                    { w.didx, w.dval, w.couple_draws }, { w.didx, w.couple_state });
                if (!op_couple[round - 1]) return RAD_E_INVAL;
            }
        }
    } else if (wt_lm->is_ktq) {
        const int64_t lrows = wt_lm->replicated ? g.n_vocab_all : g.n_vocab;
        op_logits = decl_ktq_proj(b, g.max_logit_rows, lrows, g.n_embd, g.dtype, *wt_lm,
                                   w.hout, w.logits);
        if (wt_lm->is_ktqi && wt_lm->replicated && wt_lm->r16 && g.world > 1) {
            const int64_t V = g.n_vocab_all, Vr = V / g.world;
            if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
                const int64_t srows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
                b_logits_span = decl_b(b, nm.f("mtp.logits_span"), RAD_F32, {srows, Vr});
                if (!b_logits_span) return RAD_E_INVAL;
                op_logits_span = decl_ktq_proj_span(b, srows, Vr, g.n_embd, *wt_lm, g.rank * Vr, V,
                                                    w.hout, b_logits_span);
                op_logits_gather = rw(b, RAD_OP(b, "all_gather",
                                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                                       RAD_RANGE("numel", Vr, srows * Vr),
                                                       RAD_STR("dtype", "f32"),
                                                       RAD_INT("row", Vr / 8)),
                                            RAD_NOWEIGHTS),
                                        {b_logits_span}, {w.logits});
                if (op_logits_span && op_logits_gather &&
                    rad_op_resolved(b, op_logits_span) && rad_op_resolved(b, op_logits_gather))
                    head_span_rows = srows;
                else
                    op_logits_span = op_logits_gather = 0;
            }
        }
    } else {
        op_logits = rw(b, RAD_OP(b, "logits_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                      RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(wt_lm->w_bf16)),
                       {w.hout}, {w.logits});
    }
    if (!op_gather || !op_embed || !op_enter || !op_carry || (!q2 && !op_logits))
        return RAD_E_INVAL;
    {
        rad_op last = op_logits_gather ? op_logits_gather : op_logits;
        if (q2) {
            last = dhead.topk.op_merge ? dhead.topk.op_merge
                 : op_rr_ext           ? op_rr_ext
                 : dhead.op_drerank    ? dhead.op_drerank
                                       : dhead.topk.op_topk;
            if (op_couple[0]) last = op_couple[depth - 1];
        }
        if (rad_op_reads(b, last, &w.hin, 1) < 0) return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline void MtpHcDenseKTQ::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const int     r = batch->draft_pass;

    if (r == 1) {
        rad_step_fail(c, "MTP head received draft_pass == 1; round 1 runs on the history pass");
        return;
    }
    if (r < 0 && batch->n_out > 0) {
        RAD_ISSUE_N(c, op_gather, batch->n_out,
                    RAD_B(w.src), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(w.hin, batch->n_out));
    }
    if (tok_host.active()) {
        const bool mm_active = media && mrows.op && batch->n_mm_rows > 0;
        if (op_embed_zero && mm_active) {
            RAD_ISSUE_N(c, op_embed_zero, T, brows(w.e, T));
        } else {
            tok_host.issue(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), brows(b_e_host, T));
            RAD_ISSUE_N(c, op_embed_copy, T, brows(b_e_host, T), brows(w.e, T));
        }
        if (mm_active) {
            mrows.step(c, batch, w.e, T);
            if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * g.n_embd, brows(w.e, T), RAD_NONE);
        }
    } else {
        RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(w.e, T));
        if (media) mrows.step(c, batch, w.e, T);
        if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * g.n_embd, brows(w.e, T), RAD_NONE);
    }

    RAD_ISSUE_N(c, op_enter, T,
                brows(w.hin, T), brows(w.e, T),
                RAD_W(w_pre_h), RAD_W(w_pre_e), RAD_W(w_fc_h), RAD_W(w_fc_e),
                brows(w.hw, T));

    hc_attn.read_pieces(c, T);
    if (r < 0 && batch->n_draft_out <= 0) {
        if (qsa.on()) {
            ActQ qin{};
            qin.x = w.x.x;
            qsa.store(c, qin, batch);
        }
        attn.store_kv(c, batch);
        return;
    }

    if (qsa.on()) {
        const int use = attn.qsa_use(batch);
        ActQ qin{};
        qin.x = w.x.x;
        qsa.step(c, qin, batch, qsa_win_cu, use, true);
    }
    attn.step(c, batch, !hc_attn.takes_ar(T));
    hc_attn.write(c, T, 0, T);

    int64_t L = T;
    if (r < 0) {
        L = batch->n_draft_out;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.hw), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hin, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hin, L), brows(w.hw, L));
    }

    hc_mlp.read_pieces(c, L);
    mlp.step_rows(c, L, !hc_mlp.takes_ar(L));
    hc_mlp.write(c, L, 0, L);

    if (r < 0 ? depth > 1 : r < depth)
        RAD_ISSUE_N(c, op_carry, L, brows(w.hw, L), brows(w.hin, L));

    mixer.read(c, L, 0, L);
    if (q2) {
        dhead.step_logits(c, L, w.hout, w.dq, w.ds, w.dsum, w.dlog);
        if (op_rr_ext) {
            dhead.topk.step_topk(c, L, w.dlog, w.didx, w.dval, w.dpair);
            const RadOperand p_out = dhead.topk.sharded ? brows(w.dpair, L) : RAD_NONE;
            RAD_ISSUE_N(c, op_rr_ext, L, brows(w.hout, L),
                        RAD_W(rr_w[0]), RAD_W(rr_w[1]), RAD_W(rr_w[2]),
                        brows(w.didx, L), brows(w.didx, L), brows(w.dval, L), p_out);
            dhead.topk.step_merge(c, L, w.dpair, w.dgath, w.didx, w.dval);
        } else {
            dhead.step_topk_rerank_merge(c, L, w.hout, w.dlog, w.didx, w.dval,
                                         w.dpair, w.dgath, w_lm_rr);
        }
        if (op_couple[0]) {
            const int round = r < 0 ? 1 : r;
            if (round < 1 || round > depth) {
                rad_step_fail(c, "MTP coupled round exceeds the declared draft depth");
                return;
            }
            RAD_ISSUE_N(c, op_couple[round - 1], L, brows(w.didx, L), brows(w.dval, L),
                        praw(batch->seq_ids, RAD_I32, batch->n_seq),
                        brows(w.couple_draws, L), RAD_B(w.couple_state));
        }
    } else if (op_logits_span && L <= head_span_rows) {
        issue_ktq_proj(c, op_logits_span, L, *wt_lm, w.hout, b_logits_span);
        RAD_ISSUE_N(c, op_logits_gather, L * (g.n_vocab_all / g.world),
                    brows(b_logits_span, L), brows(w.logits, L));
    } else if (wt_lm->is_ktq) {
        issue_ktq_proj(c, op_logits, L, *wt_lm, w.hout, w.logits);
    } else {
        RAD_ISSUE_N(c, op_logits, L,
                    brows(w.hout, L), RAD_W(wt_lm->w_bf16), brows(w.logits, L));
    }
}

}  /* namespace qwen4exp_ktq */

#endif /* RAD_BLOCK_MTP_HC_KTQ_H */
