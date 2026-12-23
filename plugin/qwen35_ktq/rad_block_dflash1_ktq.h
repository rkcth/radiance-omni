// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/qwen35 (v2.9.0), modified for KTQ.
/* rad_block_dflash1_ktq.h -- DFlash (v1) block-diffusion drafter for qwen35_ktq and qwen35moe_ktq.
 *
 * Adapted from Radiance's arch/common/rad_gemma4_dflash.h for Qwen3.5 / Ornith models:
 * - Default input_embedding_scale is 1.0.
 * - Supports embed_ktqi when the trunk token table is an ktqi trellis.
 * - Supports KV-head replication when world > n_head_kv_all.
 * - Maps dflash.draft_head.weight from lm_head.weight (fp8, i8, u2, bf16) and refuses R16 fallback.
 */
#ifndef RAD_BLOCK_DFLASH1_KTQ_H
#define RAD_BLOCK_DFLASH1_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "ktq_dense_op.h"
#include "rad_block_attn_gated_ktq.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace qwen35_ktq {

using namespace rad::arch;
using namespace rad::ktq;

/* Block fp8: fp8_e4m3 codes with a bf16 scale per 128x128 block and no transform. */
inline bool df1_block_fp8_128(const RadEncoding& e) {
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    return rad_enc_is(&e, "affine") && e.n_planes == 2 && !e.transform[0] &&
           e.plane[0].dtype == RAD_F8E4M3 && sc && sc->dtype == RAD_BF16 &&
           sc->block[0] == RAD_SCALE_GROUP && sc->block[1] == RAD_SCALE_GROUP;
}

/* Symmetric int8 w8a8: i8 codes with an f16 scale per [1 x 128] and no transform. */
inline bool df1_linear_w8a8(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 2 || e.transform[0]) return false;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    return e.plane[0].dtype == RAD_I8 && e.plane[0].block[1] == 1 && sc && sc->dtype == RAD_F16 &&
           sc->block[0] == 1 && sc->block[1] == RAD_SCALE_GROUP;
}

/* 2-bit draft head: u2 codes with an f16 scale and u8 zero per group of 128. */
inline bool df1_head_u2(const RadEncoding& e) {
    RadEncoding expected = rad_enc_affine(RAD_U2, RAD_F16, 1, RAD_SCALE_GROUP);
    rad_enc_add_plane(&expected, "zero", RAD_U8, 1, RAD_SCALE_GROUP);
    return rad_enc_equal(&e, &expected);
}

/* dflash_kind() and dflash_block() come from <arch/rad_block_dflash_common.h>. */

struct Dflash1KTQ {
    enum { MAX_LAYERS = 8, MAX_TAPS = 8 };

    struct Config {
        int64_t n_taps = 0;
        int64_t block  = 0;
        int64_t window = 0;
        int     causal = 1;
        int     full[MAX_LAYERS] = {};
        double  escale = 1.0;
        int64_t kv_rep = 1;
        bool    qrow = false;
        int64_t steps() const { return block - 1; }
    };

    static constexpr int64_t kAttnGqa = 4;
    static int64_t kv_rep_for(const Geom& g) {
        const int64_t gqa = g.gqa();
        return gqa > kAttnGqa && gqa % kAttnGqa == 0 ? gqa / kAttnGqa : 1;
    }
    static bool qrow_serves(RadBuilder* b, const Geom& g, const Config& c) {
        bool any_full = false, any_swa = false;
        for (int64_t l = 0; l < g.n_layer; ++l) (c.full[l] ? any_full : any_swa) = true;
        auto ask = [&](int causal, int64_t window) {
            const rad_op h = RAD_OP(b, "attn_paged_qrow",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, c.block), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", causal),
                                RAD_INT("window", window), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS);
            return h != RAD_NULL_HANDLE && rad_op_resolved(b, h);
        };
        return (!any_swa || ask(c.causal, c.window)) && (!any_full || ask(0, 0));
    }

    struct Trunk {
        int64_t                n_taps      = 0;
        double                 escale      = 1.0;
        rad_buf                src         = 0;
        rad_weight             w_tok       = 0;
        const char*            tok_src     = nullptr;
        const char*            tok_src_alt = nullptr;
        int                    base_layer  = 0;
        const KtqDenseWeight* wt_head     = nullptr;
        int                    tok_m       = 0;
        int                    tok_cb      = 0;
        int                    tok_r16     = 0;
        rad_weight             w_tok_suh   = 0;
        rad_weight             w_tok_svh   = 0;
    };

    struct Wire {
        rad_buf src = 0, srcq = 0, srcs = 0;
        rad_buf c = 0, cq = 0, cs = 0;
        rad_buf ck = 0, cv = 0;
        rad_buf ck4 = 0, cv4 = 0;
        rad_buf x = 0, h = 0, hq = 0, hs = 0;
        rad_buf q = 0, k = 0, v = 0;
        rad_buf k4 = 0, v4 = 0;
        rad_buf attn = 0, atq = 0, ats = 0;
        rad_buf gate_up = 0;
        rad_buf ffn = 0, ffq = 0, ffs = 0;
        rad_buf sel_h = 0;
        rad_buf selq = 0, sels = 0, dsum = 0;
        rad_buf dlog = 0;
        rad_buf cand = 0, unary = 0;
        rad_buf dpair = 0, dgath = 0;
        rad_buf tokens = 0;
    };

    struct Lin {
        rad_weight w = 0, s = 0;
        bool       i8 = false;
        DenseQ     f{};

        int declare(RadBuilder* b, Names& nm, const char* base, int64_t N, int64_t K, int access,
                    int shard, RadWeightGroup grp, std::initializer_list<const char*> src,
                    std::initializer_list<int64_t> row_parts = {},
                    int64_t span_lo = 0, int64_t span_hi = 0);
        rad_op gemm(RadBuilder* b, int64_t hi, int64_t N, int64_t K,
                    std::initializer_list<rad_buf> reads,
                    std::initializer_list<rad_buf> writes) const {
            if (!i8) return f.gemm(b, hi, N, K, reads, writes);
            return rw(b, RAD_OP(b, "gemm_nt_q",
                          RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                     RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "w8a8")),
                          RAD_WEIGHTS(w, s)),
                      reads, writes);
        }
        RadOperand bref() const { return i8 ? RAD_NONE : f.bref(); }
    };

    Geom    g{};
    Config  cfg{};
    Wire    w{};
    int     first_layer = 0;
    int64_t qrows = 0, crows = 0, srows = 0, gated_rows = 0;
    rad_kvgroup kv = 0;
    bool    sharded = false;
    bool    i8 = false;

    Lin             w_fc{};
    rad_weight      w_hnorm = 0, w_norm = 0;
    rad_weight      w_tok = 0;
    Lin             w_dh{};
    KtqDenseWeight wt_trunk_head{};
    bool            q_head = false;
    bool            head_u2 = false;
    bool            head_trunk_ktq = false;
    rad_weight      w_anorm[MAX_LAYERS] = {}, w_fnorm[MAX_LAYERS] = {};
    Lin             w_q[MAX_LAYERS]{}, w_k[MAX_LAYERS]{}, w_v[MAX_LAYERS]{}, w_o[MAX_LAYERS]{};
    rad_weight      w_qn[MAX_LAYERS] = {}, w_kn[MAX_LAYERS] = {};
    Lin             w_gu[MAX_LAYERS]{}, w_dn[MAX_LAYERS]{};

    KtqEmbed       embed{};

    rad_op op_qsrc = 0, op_cfc = 0, op_cnorm = 0, op_qc = 0, op_crope = 0, op_cstore = 0;
    rad_op op_rep_ck = 0, op_rep_cv = 0, op_rep_k = 0, op_rep_v = 0;
    rad_op op_ck[MAX_LAYERS] = {}, op_cv[MAX_LAYERS] = {}, op_cknorm[MAX_LAYERS] = {};

    rad_op op_qh = 0, op_qat = 0, op_qff = 0;
    rad_op op_anorm[MAX_LAYERS] = {}, op_fnorm[MAX_LAYERS] = {};
    rad_op op_anq[MAX_LAYERS] = {}, op_fnq[MAX_LAYERS] = {};
    rad_op op_qp[MAX_LAYERS] = {}, op_kp[MAX_LAYERS] = {}, op_vp[MAX_LAYERS] = {};
    rad_op op_op[MAX_LAYERS] = {}, op_qn[MAX_LAYERS] = {}, op_kn[MAX_LAYERS] = {};
    rad_op op_gu[MAX_LAYERS] = {}, op_gug[MAX_LAYERS] = {}, op_dn[MAX_LAYERS] = {};
    rad_op op_qrope = 0, op_krope = 0, op_store = 0, op_attn_swa = 0, op_attn_full = 0;
    rad_op op_act = 0, op_ar = 0, op_add = 0, op_final = 0;
    rad_op op_gather = 0, op_qsel = 0, op_head = 0, op_topk = 0, op_dgather = 0, op_pick = 0;

    static constexpr int64_t kTopR = 2;

    static bool head_sharded(const Geom& g) { return vocab_head_sharded(g); }

    static int declare_drafter(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                               Names& nm, const Geom& trunk, const Trunk& t, Dflash1KTQ* df,
                               rad_kvgroup* kv_out);

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, const Trunk& t,
                 rad_kvgroup group);
    void context(RadCtx* c, const RadBatch* batch) const;
    void step(RadCtx* c, const RadBatch* batch) const;

private:
    int64_t q_dim()  const { return g.n_head * g.head_dim; }
    int64_t kv_dim() const { return g.n_head_kv * g.head_dim; }

    void decl_pair(RadBuilder* b, Names& nm, const char* q, const char* s, int64_t rows, int64_t n,
                   rad_buf* qb, rad_buf* sb) const {
        *qb = decl_b(b, nm.f("%s", q), i8 ? RAD_I8 : RAD_F8E4M3, {rows, n});
        *sb = decl_b(b, nm.f("%s", s), RAD_F32, {rows, i8 ? 1 : scale_groups(n)});
    }
    rad_op decl_quant(RadBuilder* b, int64_t rows, int64_t n, rad_buf x, rad_buf q,
                      rad_buf s) const {
        return rw(b, RAD_OP(b, i8 ? "quant_act_i8" : "quant_act_fp8",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                    RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                  {x}, {q, s});
    }
    void quant(RadCtx* c, rad_op op, int64_t T, rad_buf x, rad_buf q, rad_buf s) const {
        if (i8) RAD_ISSUE_N(c, op, T, brows(x, T), brows(q, T), brows(s, T), RAD_NONE);
        else    RAD_ISSUE_N(c, op, T, brows(x, T), brows(q, T), brows(s, T));
    }
    void norm_quant(RadCtx* c, rad_op op, int64_t T, RadOperand x, RadOperand res,
                    rad_weight gain) const {
        if (i8)
            RAD_ISSUE_N(c, op, T, x, res, RAD_W(gain), brows(w.hq, T), brows(w.hs, T), RAD_NONE,
                        RAD_NONE, RAD_NONE);
        else
            RAD_ISSUE_N(c, op, T, x, res, RAD_W(gain), brows(w.hq, T), brows(w.hs, T), RAD_NONE);
    }
    void rep_kv(RadCtx* c, rad_op op, int64_t T, rad_buf src, rad_buf dst) const {
        const int64_t hd = g.head_dim, r = cfg.kv_rep;
        for (int64_t h = 0; h < g.n_head_kv; ++h)
            for (int64_t i = 0; i < r; ++i)
                RAD_ISSUE(c, op, bcol(src, h * hd, hd, T), bcol(dst, (h * r + i) * hd, hd, T));
    }
    void gemm(RadCtx* c, rad_op op, int64_t T, rad_buf q, rad_buf s, const Lin& l,
              rad_buf y) const {
        RAD_ISSUE_N(c, op, T, brows(q, T), brows(s, T), RAD_W(l.w), RAD_W(l.s), brows(y, T),
                    RAD_NONE, l.bref());
    }
    int need_quantised(RadBuilder* b, const char* wn, const Lin& l) const {
        RadEncoding e{};
        if (!weight_enc(b, wn, &e) || e.n_planes <= 0) return RAD_OK;
        const uint32_t dt = e.plane[0].dtype;
        if (dt != RAD_FP4E2M1 && dt != RAD_I8) {
            fprintf(stderr, "radiance: %s: DFlash linear '%s' is stored %s; convert it with "
                            "`rtn codes=fp4_e2m1 group=32 scale=e8m0` (or `codes=i8 group=128 scale=f16 clamp=sym`)\n",
                    ktq_log_tag(), wn, rad_dtype_name(dt));
            return RAD_E_DTYPE;
        }
        if (l.i8 != i8) {
            fprintf(stderr, "radiance: %s: DFlash linear '%s' (%s) does not match fc (%s)\n",
                    ktq_log_tag(), wn, l.i8 ? "w8a8" : "MXFP4", i8 ? "w8a8" : "MXFP4");
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }
};

inline int Dflash1KTQ::Lin::declare(RadBuilder* b, Names& nm, const char* base, int64_t N, int64_t K,
                                     int access, int shard, RadWeightGroup grp,
                                     std::initializer_list<const char*> src,
                                     std::initializer_list<int64_t> row_parts,
                                     int64_t span_lo, int64_t span_hi) {
    const char* wn = nm.f("%s.weight", base);
    RAD_ARCH_TRY(map_linear(b, wn, src));
    RadEncoding enc{};
    i8 = weight_enc(b, wn, &enc) && df1_linear_w8a8(enc);
    if (!i8) {
        RAD_ARCH_TRY(f.declare(b, nm, base, N, K, access, shard, grp, src, row_parts, true));
        if (span_hi > 0) RAD_ARCH_TRY(f.span(b, span_lo, span_hi));
        w = f.w;
        s = f.s;
        return RAD_OK;
    }
    if (N % 16 || K % RAD_SCALE_GROUP) {
        fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; int8 weights require rows in 16s "
                        "and K in %d-column groups\n",
                base, (long long)N, (long long)K, RAD_SCALE_GROUP);
        return RAD_E_INVAL;
    }
    int64_t p[RAD_MAX_ROW_PARTS] = {0};
    int     np = 0;
    for (int64_t q : row_parts) {
        if (np >= RAD_MAX_ROW_PARTS || q % 16) return RAD_E_INVAL;
        p[np++] = q;
    }
    w = decl_view(b, wn, nullptr, "codes", RAD_I8, { N, K }, access, shard, grp, p, np);
    s = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_F16, { N, K / RAD_SCALE_GROUP },
                  access, shard, grp, p, np);
    if (!w || !s) return RAD_E_INVAL;
    if (span_hi > 0) {
        RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
        RAD_ARCH_TRY(rad_weight_shard_span(b, s, span_lo, span_hi));
    }
    return RAD_OK;
}

inline int Dflash1KTQ::declare_drafter(RadBuilder* b, const RadModelMeta* meta,
                                        const RadBuildCtx* ctx, Names& nm, const Geom& trunk,
                                        const Trunk& t, Dflash1KTQ* df, rad_kvgroup* kv_out) {
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, trunk, meta, "DFlash", /*kv_repl_ok=*/true));
    if (rad_meta_geti(meta, "draft.hidden_size", dg.n_embd) != dg.n_embd) {
        fprintf(stderr, "radiance: %s: drafter width %lld does not match target %lld\n",
                ktq_log_tag(), (long long)rad_meta_geti(meta, "draft.hidden_size", 0), (long long)dg.n_embd);
        return RAD_E_UNSUPPORTED;
    }

    Config dc{};
    dc.n_taps = t.n_taps;
    dc.escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", t.escale);
    const double omul = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    const double scap = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    if (omul != 1.0 || scap != 0.0) {
        fprintf(stderr, "radiance: %s: DFlash checkpoint scales draft logits by %g "
                        "and soft-caps at %g; neither is implemented\n", ktq_log_tag(), omul, scap);
        return RAD_E_UNSUPPORTED;
    }
    const long long trained = dflash_block(meta);
    if (trained < 2) {
        fprintf(stderr, "radiance: %s: DFlash checkpoint states no block_size\n", ktq_log_tag());
        return RAD_E_FORMAT;
    }
    if ((long long)ctx->max_spec + 1 != trained) {
        fprintf(stderr, "radiance: %s: DFlash drafter trained at block_size %lld (%lld drafts), "
                        "but serve asks for %d\n",
                ktq_log_tag(), trained, trained - 1, ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    dc.block = trained;
    if (dg.n_layer > MAX_LAYERS) {
        fprintf(stderr, "radiance: %s: DFlash drafter has %lld layers (max %d)\n",
                ktq_log_tag(), (long long)dg.n_layer, MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }
    {
        std::vector<int> full;
        const char* lt = rad_meta_gets(meta, "draft.layer_types", nullptr);
        if (lt) {
            RAD_ARCH_TRY(parse_layer_kinds("qwen35", lt, {"full_attention"}, "sliding_attention", &full));
            if ((int64_t)full.size() != dg.n_layer) {
                fprintf(stderr, "radiance: %s: draft.layer_types names %zu layers, expected %lld\n",
                        ktq_log_tag(), full.size(), (long long)dg.n_layer);
                return RAD_E_INVAL;
            }
        } else {
            full.assign((size_t)dg.n_layer, 1);
        }
        bool any_swa = false;
        for (int64_t l = 0; l < dg.n_layer; ++l) {
            dc.full[l] = full[(size_t)l];
            any_swa = any_swa || !full[(size_t)l];
        }
        if (any_swa) {
            dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                      rad_meta_geti(meta, "draft.sliding_window", 0));
            if (!rad_meta_geti(meta, "draft.use_sliding_window", 1) || dc.window <= 0) {
                fprintf(stderr, "radiance: %s: DFlash drafter names sliding layers without window\n",
                        ktq_log_tag());
                return RAD_E_INVAL;
            }
            dc.causal = rad_meta_geti(meta, "draft.dflash_config.causal",
                                      rad_meta_geti(meta, "draft.is_causal", 1)) != 0 ? 1 : 0;
        }
    }
    if (!head_sharded(dg) && dg.world > 1) {
        fprintf(stderr, "radiance: %s: vocabulary (%lld) does not split into 16-row blocks "
                        "over %d ranks\n", ktq_log_tag(), (long long)dg.n_vocab_all, dg.world);
        return RAD_E_UNSUPPORTED;
    }

    dc.kv_rep = kv_rep_for(dg);
    if (dc.kv_rep > 1 && rad_op_declared(b, "attn_paged_qrow")) {
        Geom pg = dg;
        const uint32_t d_kv = (ctx && (ctx->kv_dtype == RAD_I4R || ctx->kv_dtype == RAD_I6R))
                                  ? (uint32_t)RAD_I8
                                  : rad_kv_cache_dtype(ctx, RAD_BF16);
        if (d_kv == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
        pg.kv_dtype = rad_dtype_name(d_kv);
        if (qrow_serves(b, pg, dc)) {
            dc.kv_rep = 1;
            dc.qrow = true;
        }
    }
    {
        Geom cg = dg;
        cg.n_head_kv     *= dc.kv_rep;
        cg.n_head_kv_all *= dc.kv_rep;
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, cg, 0, t.base_layer, kv_out));
        dg.kv_dtype = cg.kv_dtype;
    }

    RAD_ARCH_TRY(df->declare(b, nm, dg, dc, t, *kv_out));

    RadDrafterDecl drf{};
    drf.name           = "dflash";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = df->w.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = 0;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id",
                                                rad_meta_geti(meta, "draft.mask_token_id", -1));
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: %s: DFlash checkpoint declares no mask_token_id\n",
                ktq_log_tag());
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));

    const char* hkind = df->head_u2 ? "u2 copy (dflash.draft_head)"
                      : df->q_head  ? (df->w_dh.i8 ? "int8 copy (dflash.draft_head)"
                                                   : "block-fp8 copy (dflash.draft_head)")
                      : df->head_trunk_ktq ? "trunk output.weight (ktqi)"
                                            : "bf16 (lm_head)";
    rad_note(b, "DFlash drafter: %lld layers at %d..%d, %lld heads / %lld kv x %lld, ffn %lld, "
                "%lld tap(s), block %lld -> %lld drafts, head %s, embedded by %s",
             (long long)dg.n_layer, t.base_layer, t.base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim, (long long)dg.n_ff,
             (long long)t.n_taps, (long long)dc.block, (long long)dc.steps(), hkind,
             df->embed.tok_m ? "embed_ktqi" : "embed_lookup");
    return RAD_OK;
}

inline int Dflash1KTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                                const Trunk& t, rad_kvgroup group) {
    g = geom; cfg = c; first_layer = t.base_layer; kv = group; w_tok = t.w_tok;
    w = Wire{};
    w.src = t.src;
    const char* ck = "draft";
    if (!w_tok || !t.tok_src || !t.src) return RAD_E_INVAL;
    if (g.n_layer <= 0 || g.n_layer > MAX_LAYERS) return RAD_E_UNSUPPORTED;
    if (cfg.block < 2 || cfg.n_taps <= 0) return RAD_E_INVAL;
    if (cfg.kv_rep < 1 || g.gqa() % cfg.kv_rep) return RAD_E_INVAL;

    const int64_t qd = q_dim(), kvd = kv_dim(), rep = cfg.kv_rep;
    crows = g.max_tok;
    qrows = g.max_seqs * cfg.block;
    if (qrows > g.max_tok) qrows = g.max_tok;
    srows = g.max_seqs * cfg.steps();
    if (qrows <= 0 || srows <= 0) return RAD_E_INVAL;
    sharded = head_sharded(g);
    const int64_t tw = cfg.n_taps * g.n_embd;

    RAD_ARCH_TRY(w_fc.declare(b, nm, nm.f("dflash.fc"), g.n_embd, tw, RAD_ACCESS_PER_TOKEN,
                              RAD_SHARD_NONE, grp_model(), { nm.ckpt("%s.fc.weight", ck) }));
    i8 = w_fc.i8;
    RAD_ARCH_TRY(need_quantised(b, nm.f("dflash.fc.weight"), w_fc));
    RAD_ARCH_TRY(map_copy(b, nm.f("dflash.hidden_norm.weight"), nm.ckpt("%s.hidden_norm.weight", ck)));
    RAD_ARCH_TRY(map_copy(b, nm.f("dflash.norm.weight"),        nm.ckpt("%s.norm.weight", ck)));
    w_hnorm = decl_w(b, nm.f("dflash.hidden_norm.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    w_norm  = decl_w(b, nm.f("dflash.norm.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());

    decl_pair(b, nm, "df_srcq", "df_srcs", g.max_tok, tw, &w.srcq, &w.srcs);
    w.c  = decl_b(b, nm.f("df_c"), g.act_dtype, {g.max_tok, g.n_embd});
    decl_pair(b, nm, "df_cq", "df_cs", g.max_tok, g.n_embd, &w.cq, &w.cs);
    w.ck = decl_b(b, nm.f("df_ck"), g.act_dtype, {g.max_tok, kvd});
    w.cv = decl_b(b, nm.f("df_cv"), g.act_dtype, {g.max_tok, kvd});
    if (rep > 1) {
        w.ck4 = decl_b(b, nm.f("df_ck4"), g.act_dtype, {g.max_tok, kvd * rep});
        w.cv4 = decl_b(b, nm.f("df_cv4"), g.act_dtype, {g.max_tok, kvd * rep});
    }
    w.x  = decl_b(b, nm.f("df_x"),  g.act_dtype, {qrows, g.n_embd});
    w.h  = decl_b(b, nm.f("df_h"),  g.act_dtype, {qrows, g.n_embd});
    decl_pair(b, nm, "df_hq", "df_hs", qrows, g.n_embd, &w.hq, &w.hs);
    w.q    = decl_b(b, nm.f("df_q"),    g.act_dtype, {qrows, qd});
    w.k    = decl_b(b, nm.f("df_k"),    g.act_dtype, {qrows, kvd});
    w.v    = decl_b(b, nm.f("df_v"),    g.act_dtype, {qrows, kvd});
    if (rep > 1) {
        w.k4 = decl_b(b, nm.f("df_k4"), g.act_dtype, {qrows, kvd * rep});
        w.v4 = decl_b(b, nm.f("df_v4"), g.act_dtype, {qrows, kvd * rep});
    }
    w.attn = decl_b(b, nm.f("df_attn"), g.act_dtype, {qrows, qd});
    decl_pair(b, nm, "df_atq", "df_ats", qrows, qd, &w.atq, &w.ats);
    w.gate_up = decl_b(b, nm.f("df_gate_up"), g.act_dtype, {qrows, 2 * g.n_ff});
    w.ffn  = decl_b(b, nm.f("df_ffn"), g.act_dtype, {qrows, g.n_ff});
    decl_pair(b, nm, "df_ffq", "df_ffs", qrows, g.n_ff, &w.ffq, &w.ffs);
    w.sel_h = decl_b(b, nm.f("df_selh"), g.act_dtype, {srows, g.n_embd});
    w.dlog  = decl_b(b, nm.f("df_dlog"), g.act_dtype, {srows, g.n_vocab});
    if (sharded) {
        w.cand  = decl_b(b, nm.f("df_cand"),  RAD_I32, {srows, kTopR});
        w.unary = decl_b(b, nm.f("df_unary"), RAD_F32, {srows, kTopR});
        w.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {srows, kTopR, 2});
        w.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {srows, (int64_t)g.world * kTopR, 2});
    } else {
        w.unary = decl_b(b, nm.f("df_unary"), RAD_F32, {srows, 1});
    }
    w.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {srows, 1});
    if (!w_hnorm || !w_norm || !w.srcq || !w.srcs || !w.c || !w.cq || !w.cs || !w.ck || !w.cv ||
        !w.x || !w.h || !w.hq || !w.hs || !w.q || !w.k || !w.v || !w.attn || !w.atq || !w.ats ||
        !w.gate_up || !w.ffn || !w.ffq || !w.ffs || !w.sel_h || !w.dlog || !w.unary || !w.tokens ||
        (rep > 1 && (!w.ck4 || !w.cv4 || !w.k4 || !w.v4)) ||
        (sharded && (!w.cand || !w.dpair || !w.dgath)))
        return RAD_E_INVAL;

    const bool kv_spanned = g.world > g.n_head_kv_all;
    const int64_t kv_lo = kv_spanned ? g.kv_off : 0;
    const int64_t kv_hi = kv_spanned ? g.kv_off + kvd : 0;

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        const RadWeightGroup gl = grp_layer(first_layer + i);
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_norm.weight", i),
                              nm.ckpt("%s.layers.%d.input_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.ffn_norm.weight", i),
                              nm.ckpt("%s.layers.%d.post_attention_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_q_norm.weight", i),
                              nm.ckpt("%s.layers.%d.self_attn.q_norm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_k_norm.weight", i),
                              nm.ckpt("%s.layers.%d.self_attn.k_norm.weight", ck, i)));
        w_anorm[i] = decl_w(b, nm.f("dflash.blk.%d.attn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
        w_fnorm[i] = decl_w(b, nm.f("dflash.blk.%d.ffn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
        w_qn[i]    = decl_w(b, nm.f("dflash.blk.%d.attn_q_norm.weight", i), RAD_F32, {g.head_dim},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
        w_kn[i]    = decl_w(b, nm.f("dflash.blk.%d.attn_k_norm.weight", i), RAD_F32, {g.head_dim},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
        if (!w_anorm[i] || !w_fnorm[i] || !w_qn[i] || !w_kn[i]) return RAD_E_INVAL;
        RAD_ARCH_TRY(w_q[i].declare(b, nm, nm.f("dflash.blk.%d.attn_q", i), qd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, gl,
                                    { nm.ckpt("%s.layers.%d.self_attn.q_proj.weight", ck, i) }));
        RAD_ARCH_TRY(w_k[i].declare(b, nm, nm.f("dflash.blk.%d.attn_k", i), kvd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, gl,
                                    { nm.ckpt("%s.layers.%d.self_attn.k_proj.weight", ck, i) },
                                    {}, kv_lo, kv_hi));
        RAD_ARCH_TRY(w_v[i].declare(b, nm, nm.f("dflash.blk.%d.attn_v", i), kvd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, gl,
                                    { nm.ckpt("%s.layers.%d.self_attn.v_proj.weight", ck, i) },
                                    {}, kv_lo, kv_hi));
        RAD_ARCH_TRY(w_o[i].declare(b, nm, nm.f("dflash.blk.%d.attn_output", i), g.n_embd, qd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_COL, gl,
                                    { nm.ckpt("%s.layers.%d.self_attn.o_proj.weight", ck, i) }));
        RAD_ARCH_TRY(w_gu[i].declare(b, nm, nm.f("dflash.blk.%d.ffn_gate_up", i), 2 * g.n_ff,
                                     g.n_embd, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, gl,
                                     { nm.ckpt("%s.layers.%d.mlp.gate_proj.weight", ck, i),
                                       nm.ckpt("%s.layers.%d.mlp.up_proj.weight", ck, i) },
                                     { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(w_dn[i].declare(b, nm, nm.f("dflash.blk.%d.ffn_down", i), g.n_embd, g.n_ff,
                                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_COL, gl,
                                     { nm.ckpt("%s.layers.%d.mlp.down_proj.weight", ck, i) }));
        const Lin* lins[6] = { &w_q[i], &w_k[i], &w_v[i], &w_o[i], &w_gu[i], &w_dn[i] };
        const char* names[6] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_up",
                                 "ffn_down" };
        for (int k = 0; k < 6; ++k)
            RAD_ARCH_TRY(need_quantised(b, nm.f("dflash.blk.%d.%s.weight", i, names[k]), *lins[k]));
    }
    if (i8) {
        const int64_t ns[4] = { g.n_embd, kvd, qd, 2 * g.n_ff };
        const int64_t hi[4] = { crows, crows, qrows, qrows };
        for (int k = 0; k < 4; ++k)
            if (hi[k] > 64 && ns[k] % 256) {
                fprintf(stderr, "radiance: %s: DFlash int8 linear is %lld rows per rank; "
                                "w8a8 prefill requires multiples of 256\n", ktq_log_tag(), (long long)ns[k]);
                return RAD_E_UNSUPPORTED;
            }
    }

    auto attn = [&](int causal, int64_t window) {
        return rw(b, RAD_OP(b, cfg.qrow ? "attn_paged_qrow" : "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, cfg.block), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa() / rep), RAD_INT("causal", causal),
                                RAD_INT("window", window), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                  {w.q}, {w.attn});
    };
    bool any_full = false, any_swa = false;
    for (int64_t l = 0; l < g.n_layer; ++l) (cfg.full[l] ? any_full : any_swa) = true;
    if (any_swa)  op_attn_swa  = attn(cfg.causal, cfg.window);
    if (any_full) op_attn_full = attn(0, 0);

    auto rep_op = [&](int64_t rows, rad_buf src, rad_buf dst) {
        return cast_op(b, rows, g.head_dim, g.dtype, g.dtype, src, dst);
    };

    op_qsrc = decl_quant(b, crows, tw, w.src, w.srcq, w.srcs);
    op_cfc = w_fc.gemm(b, crows, g.n_embd, tw, {w.srcq, w.srcs}, {w.c});
    op_cnorm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_hnorm)),
                 {w.c}, {w.c});
    op_qc = decl_quant(b, crows, g.n_embd, w.c, w.cq, w.cs);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        op_ck[i] = w_k[i].gemm(b, crows, kvd, g.n_embd, {w.cq, w.cs}, {w.ck});
        op_cv[i] = w_v[i].gemm(b, crows, kvd, g.n_embd, {w.cq, w.cs}, {w.cv});
        if (rep > 1 && i == 0) {
            op_rep_ck = rep_op(crows, w.ck, w.ck4);
            op_rep_cv = rep_op(crows, w.cv, w.cv4);
        }
        op_cknorm[i] = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, crows * g.n_head_kv),
                                        RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                        RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_kn[i])),
                         {w.ck}, {w.ck});
    }
    op_crope = rw(b, decl_rotary(b, g, "rope",
                     RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("n_head", g.n_head_kv), RAD_INT("n_head_kv", 0),
                                RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                RAD_STR("mode", "neox")),
                     RAD_NOWEIGHTS),
                 {w.ck}, {w.ck});
    op_cstore = rw(b, RAD_OP(b, "kv_store",
                      RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("head_dim", g.head_dim),
                                 RAD_INT("n_head_kv", g.n_head_kv * rep),
                                 RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                 RAD_STR("kv_dtype", g.kv_dtype)),
                      RAD_NOWEIGHTS),
                  {rep > 1 ? w.ck4 : w.ck, rep > 1 ? w.cv4 : w.cv}, {});

    RAD_ARCH_TRY(embed.declare(b, g, qrows, w.x, t.tok_m > 0 ? t.w_tok : w_tok,
                               0, 0, 0, t.w_tok_suh, t.w_tok_svh,
                               t.tok_m, t.tok_cb, t.tok_r16, /*with_media*/ false, cfg.escale));

    op_qh  = decl_quant(b, qrows, g.n_embd, w.h, w.hq, w.hs);
    op_qat = decl_quant(b, qrows, qd, w.attn, w.atq, w.ats);
    op_qff = decl_quant(b, qrows, g.n_ff, w.ffn, w.ffq, w.ffs);

    const bool has_nq = rad_op_declared(b, i8 ? "rmsnorm_quant_i8" : "rmsnorm_quant_fp8") != 0;
    auto norm_quant_op = [&](rad_weight gain, bool add) -> rad_op {
        if (!has_nq) return (rad_op)0;
        const rad_op h = i8
            ? RAD_OP(b, "rmsnorm_quant_i8",
                     RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                                RAD_F64("wadd", 0.0)),
                     RAD_WEIGHTS(gain))
            : RAD_OP(b, "rmsnorm_quant_fp8",
                     RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("dtype", g.dtype), RAD_F64("wadd", 0.0)),
                     RAD_WEIGHTS(gain));
        return add ? rw(b, h, {w.h, w.x}, {w.x, w.hq, w.hs}) : rw(b, h, {w.x}, {w.hq, w.hs});
    };

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        op_anorm[i] = rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_anorm[i])),
                        {w.x}, {w.h});
        op_anq[i] = norm_quant_op(w_anorm[i], l > 0);
        op_qp[i] = w_q[i].gemm(b, qrows, qd, g.n_embd, {w.hq, w.hs}, {w.q});
        op_kp[i] = w_k[i].gemm(b, qrows, kvd, g.n_embd, {w.hq, w.hs}, {w.k});
        op_vp[i] = w_v[i].gemm(b, qrows, kvd, g.n_embd, {w.hq, w.hs}, {w.v});
        if (rep > 1 && i == 0) {
            op_rep_k = rep_op(qrows, w.k, w.k4);
            op_rep_v = rep_op(qrows, w.v, w.v4);
        }
        op_qn[i] = rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, qrows * g.n_head), RAD_INT("n", g.head_dim),
                                    RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_qn[i])),
                     {w.q}, {w.q});
        op_kn[i] = rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, qrows * g.n_head_kv),
                                    RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                    RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_kn[i])),
                     {w.k}, {w.k});
        op_op[i] = w_o[i].gemm(b, qrows, g.n_embd, qd, {w.atq, w.ats}, {w.h});
        op_fnorm[i] = rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_fnorm[i])),
                        {w.x}, {w.h});
        op_fnq[i] = norm_quant_op(w_fnorm[i], true);
        op_gu[i] = w_gu[i].gemm(b, qrows, 2 * g.n_ff, g.n_embd, {w.hq, w.hs}, {w.gate_up});
        {
            const int64_t hi = qrows < 64 ? qrows : 64;
            if (hi > 0 && !i8 && !w_gu[i].f.mx && !w_gu[i].f.w8h) {
                op_gug[i] = rw(b, RAD_OP(b, "gemm_nt_q_gated",
                                   RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", 2 * g.n_ff),
                                              RAD_INT("K", g.n_embd),
                                              RAD_INT("group", RAD_SCALE_GROUP),
                                              RAD_STR("dtype", "fp8a8"), RAD_STR("act", "silu")),
                                   RAD_WEIGHTS(w_gu[i].w, w_gu[i].s)),
                               {w.hq, w.hs}, {w.ffq, w.ffs});
                if (op_gug[i]) gated_rows = hi;
            }
        }
        op_dn[i] = w_dn[i].gemm(b, qrows, g.n_embd, g.n_ff, {w.ffq, w.ffs}, {w.h});
    }
    op_qrope = rw(b, decl_rotary(b, g, "rope",
                     RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", 0),
                                RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                RAD_STR("mode", "neox")),
                     RAD_NOWEIGHTS),
                 {w.q}, {w.q});
    op_krope = rw(b, decl_rotary(b, g, "rope",
                     RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("n_head", g.n_head_kv), RAD_INT("n_head_kv", 0),
                                RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                RAD_STR("mode", "neox")),
                     RAD_NOWEIGHTS),
                 {w.k}, {w.k});
    op_store = rw(b, RAD_OP(b, "kv_store",
                     RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("n_head_kv", g.n_head_kv * rep),
                                RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                 {rep > 1 ? w.k4 : w.k, rep > 1 ? w.v4 : w.v}, {});
    op_act = rw(b, RAD_OP(b, "silu_mul",
                   RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_ff),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {w.gate_up}, {w.ffn});
    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h, g.n_embd, qrows, g.dtype);
    op_add = rw(b, RAD_OP(b, "add",
                   RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {w.x, w.h}, {w.x});
    op_final = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});

    op_gather = rw(b, RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", g.n_embd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_NOWEIGHTS),
                  {w.h}, {w.sel_h});

    const char* dhn = nm.f("dflash.draft_head.weight");
    RAD_ARCH_TRY(map_copy_alt(b, dhn, t.tok_src, t.tok_src_alt ? t.tok_src_alt : t.tok_src));
    RadEncoding he{};
    const bool known = weight_enc(b, dhn, &he);
    const bool head_fp8  = known && df1_block_fp8_128(he);
    const bool head_i8   = known && df1_linear_w8a8(he);
    const bool head_u2_e = known && df1_head_u2(he);
    const bool head_bf16 = known && rad_enc_is(&he, "plain") && he.n_planes == 1 &&
                           he.plane[0].dtype == RAD_BF16;

    if (known && !head_fp8 && !head_i8 && !head_u2_e && !head_bf16) {
        fprintf(stderr, "radiance: %s: '%s' has an unsupported encoding for DFlash draft_head\n",
                ktq_log_tag(), dhn);
        return RAD_E_DTYPE;
    }

    const int shard = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
    q_head = head_fp8 || head_i8;
    head_u2 = head_u2_e;

    if (head_u2) {
        if (g.n_vocab % 16 || g.n_embd % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: %s: 2-bit draft_head [%lld, %lld] requires 16-row tiles "
                            "and %d-column groups\n", ktq_log_tag(), (long long)g.n_vocab, (long long)g.n_embd, RAD_SCALE_GROUP);
            return RAD_E_INVAL;
        }
        w_dh.w = decl_view(b, dhn, nullptr, "codes", RAD_U2, { g.n_vocab, g.n_embd },
                           RAD_ACCESS_PER_TOKEN, shard, grp_model());
        w_dh.s = decl_view(b, nm.f("dflash.draft_head.scale"), dhn, "scale,zero", RAD_F16,
                           { g.n_vocab, g.n_embd }, RAD_ACCESS_PER_TOKEN, shard, grp_model());
        if (!w_dh.w || !w_dh.s) return RAD_E_INVAL;
        const int64_t spad = ((srows + 15) / 16) * 16;
        w.selq = decl_b(b, nm.f("df_selq"), RAD_I8,  {srows, g.n_embd});
        w.sels = decl_b(b, nm.f("df_sels"), RAD_F32, {srows, 1});
        w.dsum = decl_b(b, nm.f("df_dsum"), RAD_F32, {g.n_embd / RAD_SCALE_GROUP, spad});
        if (!w.selq || !w.sels || !w.dsum) return RAD_E_INVAL;
        op_qsel = rw(b, RAD_OP(b, "quant_act_i8",
                          RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", g.n_embd),
                                     RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                     {w.sel_h}, {w.selq, w.sels, w.dsum});
        op_head = decl_gemm_q(b, srows, g.n_vocab, g.n_embd, RAD_SCALE_GROUP, "w2a8",
                              w_dh.w, w_dh.s, {w.selq, w.sels, w.dsum}, w.dlog);
    } else if (q_head) {
        if ((head_fp8 && (g.n_vocab % RAD_SCALE_GROUP || g.n_embd % RAD_SCALE_GROUP)) ||
            (head_i8  && (g.n_vocab % 16 || g.n_embd % RAD_SCALE_GROUP))) {
            fprintf(stderr, "radiance: %s: 8-bit draft_head [%lld, %lld] is misaligned\n",
                    ktq_log_tag(), (long long)g.n_vocab, (long long)g.n_embd);
            return RAD_E_INVAL;
        }
        w_dh.i8 = head_i8;
        w_dh.w = decl_view(b, dhn, nullptr, "codes", head_i8 ? RAD_I8 : RAD_F8E4M3,
                           { g.n_vocab, g.n_embd }, RAD_ACCESS_PER_TOKEN, shard, grp_model());
        w_dh.s = head_i8
            ? decl_view(b, nm.f("dflash.draft_head.scale"), dhn, "scale", RAD_F16,
                        { g.n_vocab, g.n_embd / RAD_SCALE_GROUP }, RAD_ACCESS_PER_TOKEN, shard,
                        grp_model())
            : decl_view(b, nm.f("dflash.draft_head.scale"), dhn, "scale", RAD_BF16,
                        { scale_groups(g.n_vocab), scale_groups(g.n_embd) }, RAD_ACCESS_PER_TOKEN,
                        shard, grp_model());
        w_dh.f.w = w_dh.w;
        w_dh.f.s = w_dh.s;
        if (!w_dh.w || !w_dh.s) return RAD_E_INVAL;
        w.selq = decl_b(b, nm.f("df_selq"), head_i8 ? RAD_I8 : RAD_F8E4M3, {srows, g.n_embd});
        w.sels = decl_b(b, nm.f("df_sels"), RAD_F32,
                        {srows, head_i8 ? 1 : scale_groups(g.n_embd)});
        if (!w.selq || !w.sels) return RAD_E_INVAL;
        op_qsel = rw(b, RAD_OP(b, head_i8 ? "quant_act_i8" : "quant_act_fp8",
                         RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", g.n_embd),
                                    RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {w.sel_h}, {w.selq, w.sels});
        op_head = w_dh.gemm(b, srows, g.n_vocab, g.n_embd, {w.selq, w.sels}, {w.dlog});
    } else if (head_bf16) {
        w_dh.w = decl_w(b, dhn, RAD_BF16, {g.n_vocab, g.n_embd},
                        RAD_ACCESS_PER_TOKEN, shard, grp_model());
        if (!w_dh.w) return RAD_E_INVAL;
        op_head = rw(b, RAD_OP(b, "gemm_nt",
                        RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", g.n_vocab),
                                   RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                        RAD_WEIGHTS(w_dh.w)),
                    {w.sel_h}, {w.dlog});
    } else {
        if (!t.wt_head) return RAD_E_INVAL;
        if (t.wt_head->is_ktq) {
            if (t.wt_head->r16 || t.wt_head->replicated) {
                fprintf(stderr, "radiance: %s: output.weight is R16-permuted (or replicated) "
                                "and cannot serve as DFlash draft_head without dflash.draft_head.weight\n",
                        ktq_log_tag());
                return RAD_E_UNSUPPORTED;
            }
            wt_trunk_head = *t.wt_head;
            head_trunk_ktq = true;
            op_head = decl_ktq_proj(b, srows, g.n_vocab, g.n_embd, g.dtype, wt_trunk_head,
                                     w.sel_h, w.dlog);
        } else {
            w_dh.w = t.wt_head->w_bf16;
            if (!w_dh.w) return RAD_E_INVAL;
            op_head = rw(b, RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", g.n_vocab),
                                       RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_dh.w)),
                        {w.sel_h}, {w.dlog});
        }
    }

    if (sharded) {
        op_topk = rw(b, RAD_OP(b, "row_topk",
                        RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", g.n_vocab),
                                   RAD_INT("R", kTopR), RAD_INT("vocab_off", g.vocab_off),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.dlog}, {w.cand, w.unary, w.dpair});
        op_dgather = rw(b, RAD_OP(b, "all_gather",
                           RAD_PARAMS(RAD_INT("world_size", g.world),
                                      RAD_RANGE("numel", kTopR * 2, srows * kTopR * 2),
                                      RAD_STR("dtype", "f32"),
                                      RAD_INT("row", kTopR * 2)),
                           RAD_NOWEIGHTS),
                       {w.dpair}, {w.dgath});
        op_pick = rw(b, RAD_OP(b, "pair_argmax",
                        RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", g.world * kTopR),
                                   RAD_STR("dtype", "f32")),
                        RAD_NOWEIGHTS),
                    {w.dgath}, {w.tokens});
        if (!op_pick) {
            fprintf(stderr, "radiance: %s: sharded draft head requires `pair_argmax`\n",
                    ktq_log_tag());
            return RAD_E_UNSUPPORTED;
        }
    } else {
        op_topk = rw(b, RAD_OP(b, "row_topk",
                        RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", g.n_vocab),
                                   RAD_INT("R", 1), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.dlog}, {w.tokens, w.unary});
    }

    if (!op_qsrc || !op_cfc || !op_cnorm || !op_qc || !op_crope || !op_cstore ||
        !op_qh || !op_qat || !op_qff || !op_qrope || !op_krope || !op_store || !op_act ||
        !op_add || !op_final || !op_gather || !op_head || !op_topk ||
        (any_swa && !op_attn_swa) || (any_full && !op_attn_full) ||
        (rep > 1 && (!op_rep_ck || !op_rep_cv || !op_rep_k || !op_rep_v)) ||
        ((head_u2 || q_head) && !op_qsel) ||
        (g.world > 1 && !op_ar) || (sharded && !op_dgather))
        return RAD_E_INVAL;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        if (!op_ck[i] || !op_cv[i] || !op_cknorm[i] || !op_anorm[i] || !op_qp[i] || !op_kp[i] ||
            !op_vp[i] || !op_qn[i] || !op_kn[i] || !op_op[i] || !op_fnorm[i] || !op_gu[i] || !op_dn[i])
            return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline void Dflash1KTQ::context(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;

    quant(c, op_qsrc, T, w.src, w.srcq, w.srcs);
    gemm(c, op_cfc, T, w.srcq, w.srcs, w_fc, w.c);
    RAD_ISSUE_N(c, op_cnorm, T, brows(w.c, T), RAD_W(w_hnorm), brows(w.c, T));
    quant(c, op_qc, T, w.c, w.cq, w.cs);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        gemm(c, op_ck[i], T, w.cq, w.cs, w_k[i], w.ck);
        gemm(c, op_cv[i], T, w.cq, w.cs, w_v[i], w.cv);
        RAD_ISSUE_N(c, op_cknorm[i], T * g.n_head_kv, brows(w.ck, T), RAD_W(w_kn[i]),
                    brows(w.ck, T));
        RAD_ISSUE_N(c, op_crope, T, brows(w.ck, T), praw(batch->positions, RAD_I32, T));
        const bool rep = cfg.kv_rep > 1;
        if (rep) {
            rep_kv(c, op_rep_ck, T, w.ck, w.ck4);
            rep_kv(c, op_rep_cv, T, w.cv, w.cv4);
        }
        RAD_ISSUE_N(c, op_cstore, T, brows(rep ? w.ck4 : w.ck, T), brows(rep ? w.cv4 : w.cv, T),
                    praw(slot, RAD_I32, T), kv_cache(kv, first_layer + i));
    }
}

inline void Dflash1KTQ::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;

    embed.step(c, batch, T);

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        const rad_op op_attn = cfg.full[i] ? op_attn_full : op_attn_swa;

        if (op_anq[i]) {
            norm_quant(c, op_anq[i], T, l > 0 ? brows(w.h, T) : brows(w.x, T),
                       l > 0 ? brows(w.x, T) : RAD_NONE, w_anorm[i]);
        } else {
            RAD_ISSUE_N(c, op_anorm[i], T, brows(w.x, T), RAD_W(w_anorm[i]), brows(w.h, T));
            quant(c, op_qh, T, w.h, w.hq, w.hs);
        }
        gemm(c, op_qp[i], T, w.hq, w.hs, w_q[i], w.q);
        gemm(c, op_kp[i], T, w.hq, w.hs, w_k[i], w.k);
        gemm(c, op_vp[i], T, w.hq, w.hs, w_v[i], w.v);
        RAD_ISSUE_N(c, op_qn[i], T * g.n_head, brows(w.q, T), RAD_W(w_qn[i]), brows(w.q, T));
        RAD_ISSUE_N(c, op_kn[i], T * g.n_head_kv, brows(w.k, T), RAD_W(w_kn[i]), brows(w.k, T));
        RAD_ISSUE_N(c, op_qrope, T, brows(w.q, T), praw(batch->positions, RAD_I32, T));
        RAD_ISSUE_N(c, op_krope, T, brows(w.k, T), praw(batch->positions, RAD_I32, T));
        const bool rep = cfg.kv_rep > 1;
        if (rep) {
            rep_kv(c, op_rep_k, T, w.k, w.k4);
            rep_kv(c, op_rep_v, T, w.v, w.v4);
        }
        RAD_ISSUE_N(c, op_store, T, brows(rep ? w.k4 : w.k, T), brows(rep ? w.v4 : w.v, T),
                    praw(slot, RAD_I32, T), kv_cache(kv, first_layer + i));
        RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, first_layer + i),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(w.attn, T));
        quant(c, op_qat, T, w.attn, w.atq, w.ats);
        gemm(c, op_op[i], T, w.atq, w.ats, w_o[i], w.h);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (op_fnq[i]) {
            norm_quant(c, op_fnq[i], T, brows(w.h, T), brows(w.x, T), w_fnorm[i]);
        } else {
            RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h, T), brows(w.x, T));
            RAD_ISSUE_N(c, op_fnorm[i], T, brows(w.x, T), RAD_W(w_fnorm[i]), brows(w.h, T));
            quant(c, op_qh, T, w.h, w.hq, w.hs);
        }
        if (op_gug[i] && T <= gated_rows) {
            RAD_ISSUE_N(c, op_gug[i], T, brows(w.hq, T), brows(w.hs, T),
                        RAD_W(w_gu[i].w), RAD_W(w_gu[i].s), brows(w.ffq, T), brows(w.ffs, T),
                        RAD_NONE);
        } else {
            gemm(c, op_gu[i], T, w.hq, w.hs, w_gu[i], w.gate_up);
            RAD_ISSUE_N(c, op_act, T, brows(w.gate_up, T), brows(w.ffn, T));
            quant(c, op_qff, T, w.ffn, w.ffq, w.ffs);
        }
        gemm(c, op_dn[i], T, w.ffq, w.ffs, w_dn[i], w.h);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (l + 1 == g.n_layer || !op_anq[i + 1])
            RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
    RAD_ISSUE_N(c, op_final, T, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));

    const int64_t S = batch->n_out;
    if (S <= 0) return;
    RAD_ISSUE_N(c, op_gather, S, RAD_B(w.h), praw(batch->out_ids, RAD_I32, S), brows(w.sel_h, S));
    if (head_u2) {
        RAD_ISSUE_N(c, op_qsel, S, brows(w.sel_h, S), brows(w.selq, S), brows(w.sels, S),
                    RAD_B(w.dsum));
        RAD_ISSUE_N(c, op_head, S, brows(w.selq, S), brows(w.sels, S), RAD_W(w_dh.w),
                    RAD_W(w_dh.s), brows(w.dlog, S), RAD_B(w.dsum), RAD_NONE);
    } else if (q_head) {
        if (w_dh.i8)
            RAD_ISSUE_N(c, op_qsel, S, brows(w.sel_h, S), brows(w.selq, S), brows(w.sels, S),
                        RAD_NONE);
        else
            RAD_ISSUE_N(c, op_qsel, S, brows(w.sel_h, S), brows(w.selq, S), brows(w.sels, S));
        RAD_ISSUE_N(c, op_head, S, brows(w.selq, S), brows(w.sels, S), RAD_W(w_dh.w),
                    RAD_W(w_dh.s), brows(w.dlog, S), RAD_NONE, w_dh.bref());
    } else if (head_trunk_ktq) {
        issue_ktq_proj(c, op_head, S, wt_trunk_head, w.sel_h, w.dlog);
    } else {
        RAD_ISSUE_N(c, op_head, S, brows(w.sel_h, S), RAD_W(w_dh.w), brows(w.dlog, S));
    }
    if (sharded) {
        RAD_ISSUE_N(c, op_topk, S, brows(w.dlog, S), brows(w.cand, S), brows(w.unary, S),
                    brows(w.dpair, S));
        RAD_ISSUE_N(c, op_dgather, S * kTopR * 2, brows(w.dpair, S), brows(w.dgath, S));
        RAD_ISSUE_N(c, op_pick, S, brows(w.dgath, S), brows(w.tokens, S), RAD_NONE);
    } else {
        RAD_ISSUE_N(c, op_topk, S, brows(w.dlog, S), brows(w.tokens, S), brows(w.unary, S),
                    RAD_NONE);
    }
}

}  /* namespace qwen35_ktq */

#endif /* RAD_BLOCK_DFLASH1_KTQ_H */
