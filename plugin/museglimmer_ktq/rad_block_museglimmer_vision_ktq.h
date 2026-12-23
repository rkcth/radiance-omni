// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/museglimmer (v2.10.1), modified for KTQ.
/* rad_block_museglimmer_vision_ktq.h -- Muse Glimmer 1.0 / 1.5 BF16 vision tower for museglimmer_ktq.
 *
 * Implements the full BF16 InternViT-shaped vision tower (50 layers, patch stem, bilinear
 * zero-padded ij position table, window_order, 2D axial RoPE, pixel shuffle merge, 2-layer GELU
 * adapter, vision projection, and weightless perception RMSNorm).
 *
 * Handles two Muse Glimmer 1.5 features:
 *   1. `vision_config.use_ij_pos_encoding=true` matches Radiance's `grid_embed_pad` kernel
 *      bit-for-bit (row over H, col over W, half-pixel centers, out-of-range taps weighted zero).
 *   2. `vision_config.video_compression_ratio=4` (2x2 spatial average pooling in f32 after ln_post
 *      and before pixel shuffle on RAD_MM_VIDEO passes) uses stock ABI 52 ops (`pixtral_merge` ->
 *      `pool_cols(k=4)` -> staged pooled coordinates `v.vcrd` -> `pixtral_merge`), requiring zero
 *      extra kernel ops.
 */
#ifndef RAD_BLOCK_MUSEGLIMMER_VISION_KTQ_H
#define RAD_BLOCK_MUSEGLIMMER_VISION_KTQ_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace museglimmer_ktq {

using namespace rad::arch;

inline int64_t muse_vcr_pool_factor(int64_t vcr) {
    if (vcr <= 0) return 0;
    const int64_t p = (int64_t)std::llround(std::sqrt((double)vcr));
    return p > 0 && p * p == vcr ? p : 0;
}

struct MuseVisionActKTQ {
    rad_buf q = 0, s = 0;
    int declare(RadBuilder* b, Names& nm, const char* name, int64_t rows, int64_t n) {
        if (n % RAD_SCALE_GROUP) return RAD_E_SHAPE;
        q = decl_b(b, nm.f("%s.q", name), RAD_I8, { rows, n });
        s = decl_b(b, nm.f("%s.s", name), RAD_F32, { rows, n / RAD_SCALE_GROUP });
        return q && s ? RAD_OK : RAD_E_INVAL;
    }
};

struct MuseVisionLinearKTQ {
    rad_weight w = 0, ws = 0, bias = 0;
    rad_op op = 0, op_q = 0, op_bias = 0, op_gelu = 0, op_add = 0;
    rad_buf x = 0, y = 0, tmp = 0, residual = 0;
    MuseVisionActKTQ a{};
    int64_t N = 0, K = 0;
    bool quant = false;

    int weights(RadBuilder* b, Names& nm, const char* base, int64_t n, int64_t k,
                RadWeightGroup group, std::initializer_list<const char*> src,
                std::initializer_list<int64_t> parts = {}) {
        N = n;
        K = k;
        const char* wn = nm.f("%s.weight", base);
        if (src.size() == 1) {
            if (map_copy(b, wn, *src.begin()) < 0) return RAD_E_INVAL;
        } else if (map_concat(b, wn, src) < 0) {
            return RAD_E_INVAL;
        }
        RadEncoding enc{};
        const bool known = weight_enc(b, wn, &enc);
        const bool plain = !known || (rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                                       enc.plane[0].dtype == RAD_BF16);
        const int64_t part_n = (int64_t)parts.size();
        int64_t part_w[8] = {};
        int pi = 0;
        for (int64_t p : parts) {
            if (pi >= 8) return RAD_E_INVAL;
            part_w[pi++] = p;
        }
        if (plain) {
            w = decl_w(b, wn, RAD_BF16, { N, K }, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE,
                       group, 0, parts);
            return w ? RAD_OK : RAD_E_INVAL;
        }
        if (const char* gone = known ? linear_retired(enc) : nullptr)
            return linear_refuse_retired(wn, gone);
        if (!known || !linear_is_w8(enc)) {
            char fmt[256];
            if (known) rad_enc_format(&enc, fmt, sizeof fmt);
            else std::snprintf(fmt, sizeof fmt, "an unknown encoding");
            fprintf(stderr, "radiance: museglimmer_ktq vision: '%s' is %s; vision linears serve "
                            "BF16 or int8 with a bf16 scale per (row, 128 of K)\n", wn, fmt);
            return RAD_E_DTYPE;
        }
        if (N % RAD_SCALE_GROUP || K % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: museglimmer_ktq vision: '%s' is %lldx%lld; an int8 linear "
                            "needs N and K in whole 128s\n", wn, (long long)N, (long long)K);
            return RAD_E_SHAPE;
        }
        quant = true;
        w = decl_view(b, wn, nullptr, "codes", RAD_I8, { N, K }, RAD_ACCESS_PER_REQUEST,
                      RAD_SHARD_NONE, group, part_n ? part_w : nullptr, (int)part_n);
        ws = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_BF16,
                       { N, K / RAD_SCALE_GROUP }, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group,
                       part_n ? part_w : nullptr, (int)part_n);
        return w && ws ? RAD_OK : RAD_E_INVAL;
    }

    int ops(RadBuilder* b, int64_t rows, rad_buf in, rad_buf out, const MuseVisionActKTQ& act,
            rad_buf res = 0, rad_buf scratch = 0, const char* activation = "none") {
        x = in;
        y = out;
        residual = res;
        tmp = res ? scratch : out;
        a = act;
        if (!x || !y || !w || (res && !tmp)) return RAD_E_INVAL;
        if (!quant) {
            if (bias) {
                op = res ? rw(b, RAD_OP(b, "gemm_nt_bias",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                         RAD_STR("dtype", "bf16"), RAD_STR("act", activation)),
                              RAD_WEIGHTS(w, bias)), { x, res }, { y })
                         : rw(b, RAD_OP(b, "gemm_nt_bias",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                         RAD_STR("dtype", "bf16"), RAD_STR("act", activation)),
                              RAD_WEIGHTS(w, bias)), { x }, { y });
            } else {
                op = rw(b, RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                       RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w)), { x }, { y });
                if (std::strcmp(activation, "none")) return RAD_E_UNSUPPORTED;
            }
            return op ? RAD_OK : RAD_E_INVAL;
        }
        if (!a.q || !a.s) return RAD_E_INVAL;
        op_q = decl_quant_act(b, "quant_act_i8g", rows, K, RAD_SCALE_GROUP, x, a.q, a.s);
        op = rw(b, RAD_OP(b, "gemm_nt_q",
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                               RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "i8a8"),
                               RAD_INT("w_rb", 1)),
                    RAD_WEIGHTS(w, ws)),
                { a.q, a.s }, { tmp });
        if (bias)
            op_bias = rw(b, RAD_OP(b, "table_add",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", N), RAD_INT("L", 1),
                                       RAD_STR("dtype", "bf16")), RAD_WEIGHTS(bias)),
                         { tmp }, { tmp });
        if (!std::strcmp(activation, "gelu"))
            op_gelu = rw(b, RAD_OP(b, "gelu",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", N),
                                       RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                         { tmp }, { tmp });
        else if (std::strcmp(activation, "none")) return RAD_E_UNSUPPORTED;
        if (res)
            op_add = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", N),
                                      RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                        { tmp, res }, { y });
        return op_q && op && (!bias || op_bias) &&
               (std::strcmp(activation, "gelu") || op_gelu) && (!res || op_add)
                   ? RAD_OK : RAD_E_INVAL;
    }

    void step(RadCtx* c, int64_t rows) const {
        if (!quant) {
            if (bias)
                RAD_ISSUE_N(c, op, rows, brows(x, rows), RAD_W(w), RAD_W(bias),
                            residual ? brows(residual, rows) : RAD_NONE, brows(y, rows));
            else
                RAD_ISSUE_N(c, op, rows, brows(x, rows), RAD_W(w), brows(y, rows));
            return;
        }
        RAD_ISSUE_N(c, op_q, rows, brows(x, rows), brows(a.q, rows), brows(a.s, rows));
        RAD_ISSUE_N(c, op, rows, brows(a.q, rows), brows(a.s, rows), RAD_W(w), RAD_W(ws),
                    brows(tmp, rows), RAD_NONE, RAD_NONE);
        if (op_bias) RAD_ISSUE_N(c, op_bias, rows, brows(tmp, rows), RAD_W(bias), brows(tmp, rows));
        if (op_gelu) RAD_ISSUE_N(c, op_gelu, rows, brows(tmp, rows), brows(tmp, rows));
        if (op_add) RAD_ISSUE_N(c, op_add, rows, brows(tmp, rows), brows(residual, rows),
                                brows(y, rows));
    }
};

struct MuseTowerKTQ {
    int64_t depth = 0, width = 0, heads = 0, head_dim = 0, ff = 0, patch = 0, temporal = 0;
    int64_t merge = 0, side = 0, npos = 0, proj_ff = 0, out_hidden = 0, n_embd = 0;
    int64_t patch_dim = 0, P = 0;
    int64_t video_compression_ratio = 1;
    int64_t video_pool = 1;
    double  eps = 1e-5;
    float   theta = 10000.0f;
    bool    on = false;

    struct Layer {
        bool full = false;
        rad_weight n1w = 0, n1b = 0, n2w = 0, n2b = 0;
        MuseVisionLinearKTQ qkv, proj, up, down;
        rad_op ln1 = 0, rope = 0, attn = 0, ln2 = 0;
        int64_t max_seg = 0;
    };
    std::vector<Layer> L;
    rad_weight w_patch = 0, w_pos = 0, lw_pre = 0, lb_pre = 0, lw_post = 0, lb_post = 0;
    MuseVisionLinearKTQ a1, a2, proj;
    MuseVisionActKTQ a_width, a_ff, a_merged, a_projector;
    rad_op op_patch = 0, op_pos = 0, op_lpre = 0, op_wo = 0, op_gidx = 0, op_ginv = 0;
    rad_op op_lpost = 0, op_merge = 0, op_vpool = 0, op_vmerge = 0, op_g1 = 0, op_g2 = 0, op_perc = 0;
    rad_buf b_x = 0, b_h = 0, b_p = 0, b_qkv = 0, b_att = 0, b_ff = 0;
    rad_buf b_idx = 0, b_inv = 0, b_pos = 0, b_cuw = 0, b_vcrd = 0;
    rad_buf b_mh = 0, b_m1 = 0, b_m2 = 0, b_out = 0;
    mutable std::vector<int32_t> host_vcrd;
    char    sec[48] = {};

    static bool present(const RadModelMeta* m) {
        return rad_meta_geti(m, "vision_config.num_hidden_layers", 0) > 0;
    }

    static int64_t compression_ratio(const RadModelMeta* m) {
        const int64_t v = rad_meta_geti(m, "vision_config.video_compression_ratio", 0);
        if (v != 0) return v;
        return rad_meta_geti(m, "processor.video_processor.video_compression_ratio", 1);
    }

    int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                int64_t model_embd, int first_group);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MuseTowerKTQ::declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx,
                                 Names& nm, int64_t model_embd, int first_group) {
    on = false;
    if (!present(m) || ctx->max_enc_patches <= 0) return RAD_OK;

    depth    = rad_meta_geti(m, "vision_config.num_hidden_layers", 0);
    width    = rad_meta_geti(m, "vision_config.hidden_size", 0);
    heads    = rad_meta_geti(m, "vision_config.num_attention_heads", 0);
    ff       = rad_meta_geti(m, "vision_config.intermediate_size", 0);
    patch    = rad_meta_geti(m, "vision_config.patch_size", 0);
    temporal = rad_meta_geti(m, "vision_config.patch_temporal", 2);
    merge    = rad_meta_geti(m, "vision_config.merge_size", 2);
    side     = rad_meta_geti(m, "vision_config.pos_emb_height", 0);
    eps      = rad_meta_getf(m, "vision_config.layer_norm_eps", 1e-5);
    theta    = (float)rad_meta_getf(m, "vision_config.rope_parameters.rope_theta", 10000.0);
    proj_ff    = rad_meta_geti(m, "projector_hidden_size", 4096);
    out_hidden = rad_meta_geti(m, "out_hidden_size", 6144);
    n_embd     = model_embd;

    video_compression_ratio = compression_ratio(m);
    video_pool = muse_vcr_pool_factor(video_compression_ratio);
    if (video_pool <= 0) {
        fprintf(stderr, "radiance: museglimmer_ktq: vision_config.video_compression_ratio %lld "
                        "must be a positive perfect square\n",
                (long long)video_compression_ratio);
        return RAD_E_INVAL;
    }
    if (video_compression_ratio != 1 && video_compression_ratio != 4) {
        fprintf(stderr, "radiance: museglimmer_ktq: vision_config.video_compression_ratio %lld "
                        "is unsupported; this tower serves 1 or 4\n",
                (long long)video_compression_ratio);
        return RAD_E_UNSUPPORTED;
    }

    if (depth <= 0 || depth > 128 || width <= 0 || heads <= 0 || ff <= 0 || patch <= 0 ||
        temporal <= 0 || merge <= 0 || side <= 0 || side > 512 || proj_ff <= 0 ||
        out_hidden <= 0 || width % heads ||
        rad_meta_geti(m, "vision_config.pos_emb_width", 0) != side) {
        fprintf(stderr, "radiance: museglimmer_ktq: the container's vision_config is incomplete, "
                        "inconsistent, or past what this tower walks (depth %lld, hidden %lld, "
                        "heads %lld, ff %lld, patch %lld, temporal %lld, merge %lld, "
                        "position grid %lld x %lld, projector %lld, merged %lld)\n",
                (long long)depth, (long long)width, (long long)heads, (long long)ff,
                (long long)patch, (long long)temporal, (long long)merge, (long long)side,
                (long long)rad_meta_geti(m, "vision_config.pos_emb_width", 0),
                (long long)proj_ff, (long long)out_hidden);
        return RAD_E_INVAL;
    }
    npos = side * side;
    if (merge != 2) {
        fprintf(stderr, "radiance: museglimmer_ktq: this vision tower states merge_size %lld; "
                        "the merge op folds a 2x2 block\n", (long long)merge);
        return RAD_E_UNSUPPORTED;
    }
    const char* act = rad_meta_gets(m, "vision_config.hidden_act", "gelu");
    const char* pact = rad_meta_gets(m, "projector_hidden_act", "gelu");
    const char* rt = rad_meta_gets(m, "vision_config.rope_parameters.rope_type", "axial");
    if (std::strcmp(act, "gelu") || std::strcmp(pact, "gelu")) {
        fprintf(stderr, "radiance: museglimmer_ktq: this vision tower has hidden_act '%s' and "
                        "projector_hidden_act '%s'; it serves exact gelu\n", act, pact);
        return RAD_E_UNSUPPORTED;
    }
    if (std::strcmp(rt, "axial") && std::strcmp(rt, "default")) {
        fprintf(stderr, "radiance: museglimmer_ktq: this vision tower states rope_type '%s'; "
                        "it serves axial 2D rotary\n", rt);
        return RAD_E_UNSUPPORTED;
    }
    std::vector<int> full;
    const char* kinds = rad_meta_gets(m, "vision_config.layer_types", "");
    if (kinds && *kinds) {
        RAD_ARCH_TRY(parse_layer_kinds("museglimmer_ktq vision", kinds, {"full_attention"},
                                       "window_attention", &full));
        if ((int64_t)full.size() != depth) {
            fprintf(stderr, "radiance: museglimmer_ktq: vision_config.layer_types names %zu "
                            "layers and the tower has %lld\n", full.size(), (long long)depth);
            return RAD_E_INVAL;
        }
        for (int64_t l = 0; l < depth; ++l) {
            const bool rule = is_full_attention(l, 4) || l == depth - 1;
            if ((full[(size_t)l] != 0) != rule) {
                fprintf(stderr, "radiance: museglimmer_ktq: vision_config.layer_types makes tower "
                                "layer %lld %s and the family rule makes it %s\n", (long long)l,
                        full[(size_t)l] ? "full" : "window", rule ? "full" : "window");
                return RAD_E_UNSUPPORTED;
            }
        }
    } else {
        full.assign((size_t)depth, 0);
        for (int64_t l = 0; l < depth; ++l)
            full[(size_t)l] = is_full_attention(l, 4) || l == depth - 1;
    }

    head_dim = width / heads;
    patch_dim = 3 * temporal * patch * patch;
    if (head_dim % 4) return RAD_E_SHAPE;
    std::snprintf(sec, sizeof sec, "%lld %lld", (long long)(head_dim / 4),
                  (long long)(head_dim / 4));
    if (out_hidden != merge * merge * width) {
        fprintf(stderr, "radiance: museglimmer_ktq: out_hidden_size %lld is not merge %lld squared "
                        "times tower width %lld\n", (long long)out_hidden, (long long)merge,
                (long long)width);
        return RAD_E_INVAL;
    }

    const int64_t mm = merge * merge;
    const int64_t vmm = mm * video_compression_ratio;
    P = ctx->max_enc_patches;
    if (ctx->shape_probe) {
        const int64_t r = std::min<int64_t>(P, ctx->max_tok);
        P = std::max<int64_t>(vmm, r / vmm * vmm);
    }
    if (P % mm || (video_pool > 1 && P < vmm)) return RAD_E_SHAPE;
    const int64_t R = P / mm;
    const int64_t ACC = RAD_ACCESS_PER_REQUEST;
    const int64_t win_seg = side * side;

    auto bw = [&](const char* dn, const char* src, std::initializer_list<int64_t> shp,
                  RadWeightGroup g) -> rad_weight {
        if (map_copy(b, dn, src) < 0) return 0;
        RadEncoding e{};
        if (weight_enc(b, dn, &e) &&
            !(rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16)) {
            fprintf(stderr, "radiance: museglimmer_ktq vision: '%s' must remain BF16\n", dn);
            return 0;
        }
        return decl_w(b, dn, RAD_BF16, shp, ACC, RAD_SHARD_NONE, g);
    };
    w_patch = bw(nm.f("v.patch.weight"),
                 nm.ckpt("model.vision_tower.patch_embedder.patch_embedding.weight"),
                 { width, patch_dim }, grp_model());
    w_pos   = bw(nm.f("v.pos.weight"),
                 nm.ckpt("model.vision_tower.patch_embedder.position_embedding_table.weight"),
                 { npos, width }, grp_model());
    lw_pre  = bw(nm.f("v.lnpre.weight"), nm.ckpt("model.vision_tower.ln_pre.weight"), { width },
                 grp_model());
    lb_pre  = bw(nm.f("v.lnpre.bias"), nm.ckpt("model.vision_tower.ln_pre.bias"), { width },
                 grp_model());
    L.assign((size_t)depth, Layer{});
    for (int64_t i = 0; i < depth; ++i) {
        Layer& l = L[(size_t)i];
        const RadWeightGroup g = grp_layer(first_group + (int)i);
        const int li = (int)i;
        auto src = [&](const char* s) { return nm.ckpt("model.vision_tower.layers.%d.%s", li, s); };
        auto dn  = [&](const char* s) { return nm.f("v.blk.%d.%s", li, s); };
        l.n1w = bw(dn("norm1.weight"), src("norm1.weight"), { width }, g);
        l.n1b = bw(dn("norm1.bias"), src("norm1.bias"), { width }, g);
        RAD_ARCH_TRY(l.qkv.weights(b, nm, dn("qkv"), 3 * width, width, g,
                                   { src("attn.q_proj.weight"), src("attn.k_proj.weight"),
                                     src("attn.v_proj.weight") }, { width, width, width }));
        if (map_concat(b, dn("qkv.bias"),
                       { src("attn.q_proj.bias"), src("attn.k_proj.bias"),
                         src("attn.v_proj.bias") }) < 0)
            return RAD_E_INVAL;
        {
            const char* qbn = dn("qkv.bias");
            RadEncoding qb{};
            if (weight_enc(b, qbn, &qb) &&
                !(rad_enc_is(&qb, "plain") && qb.n_planes == 1 && qb.plane[0].dtype == RAD_BF16))
                return RAD_E_DTYPE;
            l.qkv.bias = decl_w(b, qbn, RAD_BF16, { 3 * width }, ACC, RAD_SHARD_NONE, g, 0,
                                { width, width, width });
        }
        RAD_ARCH_TRY(l.proj.weights(b, nm, dn("proj"), width, width, g,
                                    { src("attn.proj.weight") }));
        l.proj.bias = bw(dn("proj.bias"), src("attn.proj.bias"), { width }, g);
        l.n2w = bw(dn("norm2.weight"), src("norm2.weight"), { width }, g);
        l.n2b = bw(dn("norm2.bias"), src("norm2.bias"), { width }, g);
        RAD_ARCH_TRY(l.up.weights(b, nm, dn("fc1"), ff, width, g, { src("mlp.fc1.weight") }));
        l.up.bias = bw(dn("fc1.bias"), src("mlp.fc1.bias"), { ff }, g);
        RAD_ARCH_TRY(l.down.weights(b, nm, dn("fc2"), width, ff, g, { src("mlp.fc2.weight") }));
        l.down.bias = bw(dn("fc2.bias"), src("mlp.fc2.bias"), { width }, g);
        if (!l.n1w || !l.n1b || !l.qkv.bias || !l.proj.bias || !l.n2w || !l.n2b ||
            !l.up.bias || !l.down.bias)
            return RAD_E_INVAL;
        l.full = full[(size_t)i] != 0;
        l.max_seg = l.full ? ctx->max_enc_patches : win_seg;
    }
    lw_post = bw(nm.f("v.lnpost.weight"), nm.ckpt("model.vision_tower.ln_post.weight"), { width },
                 grp_model());
    lb_post = bw(nm.f("v.lnpost.bias"), nm.ckpt("model.vision_tower.ln_post.bias"), { width },
                 grp_model());
    RAD_ARCH_TRY(a1.weights(b, nm, "v.mlp.fc1", proj_ff, out_hidden, grp_model(),
                            { nm.ckpt("model.vision_adapter.fc1.weight") }));
    RAD_ARCH_TRY(a2.weights(b, nm, "v.mlp.fc2", proj_ff, proj_ff, grp_model(),
                            { nm.ckpt("model.vision_adapter.fc2.weight") }));
    RAD_ARCH_TRY(proj.weights(b, nm, "v.proj", n_embd, proj_ff, grp_model(),
                              { nm.ckpt("model.vision_projection.weight") }));
    if (!w_patch || !w_pos || !lw_pre || !lb_pre || !lw_post || !lb_post) return RAD_E_INVAL;

    b_x   = decl_b(b, nm.f("v.x"),   RAD_BF16, { P, width });
    b_h   = decl_b(b, nm.f("v.h"),   RAD_BF16, { P, width });
    b_p   = decl_b(b, nm.f("v.p"),   RAD_BF16, { P, width });
    b_qkv = decl_b(b, nm.f("v.qkv"), RAD_BF16, { P, 3 * width });
    b_att = decl_b(b, nm.f("v.att"), RAD_BF16, { P, width });
    b_ff  = decl_b(b, nm.f("v.ff"),  RAD_BF16, { P, ff });
    b_idx = decl_b(b, nm.f("v.idx"), RAD_I32,  { P });
    b_inv = decl_b(b, nm.f("v.inv"), RAD_I32,  { P });
    b_pos = decl_b(b, nm.f("v.pos"), RAD_I32,  { 2, P });
    b_cuw  = decl_b(b, nm.f("v.cuw"),  RAD_I32,  { P + 1 });
    b_vcrd = video_pool > 1 ? decl_b(b, nm.f("v.vcrd"), RAD_I32, { 4, R }) : 0;
    b_mh   = decl_b(b, nm.f("v.mh"),   RAD_BF16, { R, mm * width });
    b_m1   = decl_b(b, nm.f("v.m1"),   RAD_BF16, { R, proj_ff });
    b_m2   = decl_b(b, nm.f("v.m2"),   RAD_BF16, { R, proj_ff });
    b_out  = decl_b(b, nm.f("v.out"),  RAD_BF16, { R, n_embd });
    if (!b_x || !b_h || !b_p || !b_qkv || !b_att || !b_ff || !b_idx || !b_inv || !b_pos ||
        !b_cuw || (video_pool > 1 && !b_vcrd) || !b_mh || !b_m1 || !b_m2 || !b_out)
        return RAD_E_INVAL;

    bool width_i8 = false, ff_i8 = false;
    for (const Layer& l : L) {
        width_i8 |= l.qkv.quant || l.proj.quant || l.up.quant;
        ff_i8 |= l.down.quant;
    }
    if (width_i8) RAD_ARCH_TRY(a_width.declare(b, nm, "v.i8_width", P, width));
    if (ff_i8) RAD_ARCH_TRY(a_ff.declare(b, nm, "v.i8_ff", P, ff));
    if (a1.quant) RAD_ARCH_TRY(a_merged.declare(b, nm, "v.i8_merged", R, mm * width));
    if (a2.quant || proj.quant)
        RAD_ARCH_TRY(a_projector.declare(b, nm, "v.i8_projector", R, proj_ff));

    auto lnorm = [&](int64_t rows, int64_t n, double e, rad_weight w, rad_weight bias) -> rad_op {
        return RAD_OP(b, "layernorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", e),
                                 RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w, bias));
    };
    auto attn_op = [&](int64_t max_seg) -> rad_op {
        return RAD_OP(b, "attn_dense",
                      RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", head_dim),
                                 RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                 RAD_STR("dtype", "bf16"),
                                 RAD_F64("scale", 1.0 / std::sqrt((double)head_dim)),
                                 RAD_INT("max_seqlen", max_seg)),
                      RAD_NOWEIGHTS);
    };

    op_patch = rw(b, RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", width),
                                       RAD_INT("K", patch_dim), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(w_patch)),
                  {}, { b_x });
    op_pos   = rw(b, RAD_OP(b, "grid_embed_pad",
                            RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                       RAD_INT("side", side), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(w_pos)),
                  { b_x }, { b_x });
    op_lpre  = rw(b, lnorm(P, width, eps, lw_pre, lb_pre), { b_x }, { b_h });
    op_wo    = rw(b, RAD_OP(b, "window_order",
                            RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("window", side)),
                            RAD_NOWEIGHTS),
                  {}, { b_idx, b_inv, b_pos, b_cuw });
    op_gidx  = rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { b_h, b_idx }, { b_p });
    for (Layer& l : L) {
        l.ln1 = rw(b, lnorm(P, width, 1e-5, l.n1w, l.n1b), { b_p }, { b_h });
        RAD_ARCH_TRY(l.qkv.ops(b, P, b_h, b_qkv, a_width));
        l.rope = rw(b, RAD_OP(b, "rope",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", head_dim),
                                         RAD_INT("n_head", heads), RAD_INT("n_head_kv", heads),
                                         RAD_F64("theta", theta), RAD_F64("scale", 1.0),
                                         RAD_STR("mode", "axial"),
                                         RAD_INT("rotary_dim", head_dim),
                                         RAD_STR("sections", sec)),
                              RAD_NOWEIGHTS),
                    { b_qkv, b_pos }, { b_qkv });
        l.attn = rw(b, attn_op(l.max_seg),
                    l.full ? std::initializer_list<rad_buf>{ b_qkv }
                           : std::initializer_list<rad_buf>{ b_qkv, b_cuw },
                    { b_att });
        RAD_ARCH_TRY(l.proj.ops(b, P, b_att, b_p, a_width, b_p, b_h));
        l.ln2 = rw(b, lnorm(P, width, 1e-5, l.n2w, l.n2b), { b_p }, { b_h });
        RAD_ARCH_TRY(l.up.ops(b, P, b_h, b_ff, a_width, 0, 0, "gelu"));
        RAD_ARCH_TRY(l.down.ops(b, P, b_ff, b_p, a_ff, b_p, b_h));
    }
    op_ginv  = rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { b_p, b_inv }, { b_x });
    op_lpost = rw(b, lnorm(P, width, eps, lw_post, lb_post), { b_x }, { b_x });
    op_merge = rw(b, RAD_OP(b, "pixtral_merge",
                            RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                       RAD_INT("merge", merge), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { b_x }, { b_mh });
    op_vpool = 0;
    op_vmerge = 0;
    if (video_pool > 1) {
        /* Muse Glimmer 1.5 compressed video: fold each 2x2 patch block with op_merge into
         * channel-major [P/4, 4*width], average the 4 consecutive spatial entries per channel in
         * f32 back to [P/4, width] with pool_cols, then fold the pooled grid with op_vmerge. */
        op_vpool = rw(b, RAD_OP(b, "pool_cols",
                                RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", mm * width),
                                           RAD_INT("k", mm), RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { b_mh }, { b_h });
        op_vmerge = rw(b, RAD_OP(b, "pixtral_merge",
                                 RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", width),
                                            RAD_INT("merge", merge), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { b_h, b_vcrd }, { b_mh });
        if (!op_vpool || !op_vmerge) return RAD_E_INVAL;
        host_vcrd.assign((size_t)(4 * R), 0);
    }
    RAD_ARCH_TRY(a1.ops(b, R, b_mh, b_m1, a_merged));
    op_g1    = rw(b, RAD_OP(b, "gelu",
                            RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", proj_ff),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { b_m1 }, { b_m2 });
    RAD_ARCH_TRY(a2.ops(b, R, b_m2, b_m1, a_projector));
    op_g2    = rw(b, RAD_OP(b, "gelu",
                            RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", proj_ff),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { b_m1 }, { b_m2 });
    RAD_ARCH_TRY(proj.ops(b, R, b_m2, b_out, a_projector));
    op_perc  = rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", n_embd),
                                       RAD_F64("eps", m->rms_eps), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { b_out }, { b_out });

    if (!ctx->shape_probe) {
        RadEncoderDecl e{};
        e.name        = "vision";
        e.modalities  = RAD_MM_IMAGE | RAD_MM_VIDEO;
        e.patch_dim   = patch_dim;
        e.merge       = mm;
        e.max_patches = ctx->max_enc_patches;
        e.n_embd      = n_embd;
        e.out         = b_out;
        RAD_ARCH_TRY(rad_declare_encoder(b, &e));
        int64_t nfull = 0;
        for (int64_t l = 0; l < depth; ++l) nfull += full[(size_t)l];
        rad_note(b, "vision tower: %lld blocks of %lld (%lld heads x %lld), ff %lld, patch %lld x "
                    "%lld x %lld, merge %lld%s, windows of %lld patches (%lld full attention); "
                    "%lld patches a pass -> %lld image rows of %lld",
                 (long long)depth, (long long)width, (long long)heads, (long long)head_dim,
                 (long long)ff, (long long)temporal, (long long)patch, (long long)patch,
                 (long long)merge, video_pool > 1 ? " (video compression 4x)" : "",
                 (long long)side, (long long)nfull, (long long)P, (long long)R, (long long)n_embd);
    }
    on = true;
    return RAD_OK;
}

inline void MuseTowerKTQ::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t Pn = batch->enc_n_patch, S = batch->enc_n_seg;
    const int64_t mm = merge * merge;
    /* Radiance v2.11.0+ passes the exact per-pass mask (RAD_MM_IMAGE or RAD_MM_VIDEO). Older
     * runtimes pass encoder.modalities (RAD_MM_IMAGE | RAD_MM_VIDEO) on every vision pass.
     * Apply compressed video pooling only when batch->enc == RAD_MM_VIDEO. */
    const bool vpool = video_pool > 1 && batch->enc == RAD_MM_VIDEO;
    const int64_t row_div = vpool ? (mm * video_compression_ratio) : mm;
    if (!on || Pn <= 0 || Pn > P || Pn % row_div || S <= 0 || !batch->enc_coord || !batch->enc_cu ||
        !batch->enc_seg_h || !batch->enc_seg_w || !batch->enc_pixels) {
        rad_step_fail(c, "an encoder pass this program's vision tower cannot serve: no tower, or "
                         "more patches than it was declared for, or not whole merged rows");
        return;
    }
    const int64_t Rn = Pn / row_div;
    int64_t n_win = 0;
    for (int64_t s = 0; s < S; ++s)
        n_win += (batch->enc_seg_h[s] + side - 1) / side *
                 ((batch->enc_seg_w[s] + side - 1) / side);
    if (n_win > P) {
        rad_step_fail(c, "an encoder pass whose window count exceeds the tower's declared rows");
        return;
    }
    const int64_t P_pool = Pn / mm;
    const int64_t R_decl = P / mm;
    if (vpool) {
        const int64_t div_side = merge * video_pool;
        if ((int64_t)host_vcrd.size() != 4 * R_decl) host_vcrd.resize((size_t)(4 * R_decl));
        std::fill(host_vcrd.begin(), host_vcrd.end(), 0);
        int64_t at = 0;
        for (int64_t s = 0; s < S; ++s) {
            const int64_t sh = batch->enc_seg_h[s], sw = batch->enc_seg_w[s];
            if (sh <= 0 || sw <= 0 || sh % div_side || sw % div_side) {
                rad_step_fail(c, "a compressed video segment's grid is not divisible by "
                                 "merge * pool_factor");
                return;
            }
            const int64_t ph = sh / video_pool, pw = sw / video_pool;
            if (ph > (P_pool - at) / pw) {
                rad_step_fail(c, "the compressed video segments exceed the pass's pooled patches");
                return;
            }
            for (int64_t r = 0; r < ph; ++r)
                for (int64_t col = 0; col < pw; ++col, ++at) {
                    host_vcrd[(size_t)(0 * R_decl + at)] = (int32_t)r;
                    host_vcrd[(size_t)(1 * R_decl + at)] = (int32_t)col;
                    host_vcrd[(size_t)(2 * R_decl + at)] = (int32_t)ph;
                    host_vcrd[(size_t)(3 * R_decl + at)] = (int32_t)pw;
                }
        }
        if (at != P_pool) {
            rad_step_fail(c, "the compressed video segments do not cover the pass's pooled patches");
            return;
        }
    }

    const RadOperand pix = praw2(batch->enc_pixels, RAD_BF16, Pn, patch_dim);
    const RadOperand crd = praw2(batch->enc_coord, RAD_I32, 4, Pn);
    const RadOperand cu  = praw(batch->enc_cu, RAD_I32, S + 1);
    RadOperand cuw = RAD_B(b_cuw);
    cuw.rows = n_win + 1;
    RadOperand pos = RAD_B(b_pos);
    pos.rows = 2;
    pos.cols = Pn;

    RAD_ISSUE_N(c, op_patch, Pn, pix, RAD_W(w_patch), brows(b_x, Pn));
    RAD_ISSUE_N(c, op_pos, Pn, brows(b_x, Pn), RAD_W(w_pos), crd);
    RAD_ISSUE_N(c, op_lpre, Pn, brows(b_x, Pn), RAD_W(lw_pre), RAD_W(lb_pre), brows(b_h, Pn));
    RAD_ISSUE_N(c, op_wo, Pn, crd, cu, brows(b_idx, Pn), brows(b_inv, Pn), pos, cuw);
    RAD_ISSUE_N(c, op_gidx, Pn, brows(b_h, Pn), brows(b_idx, Pn), brows(b_p, Pn));
    for (size_t li = 0; li < L.size(); ++li) {
        const Layer& l = L[li];
        RAD_ISSUE_N(c, l.ln1, Pn, brows(b_p, Pn), RAD_W(l.n1w), RAD_W(l.n1b), brows(b_h, Pn));
        l.qkv.step(c, Pn);
        RAD_ISSUE_N(c, l.rope, Pn, brows(b_qkv, Pn), pos);
        RAD_ISSUE_N(c, l.attn, Pn,
                    bcol(b_qkv, 0, width, Pn), bcol(b_qkv, width, width, Pn),
                    bcol(b_qkv, 2 * width, width, Pn),
                    l.full ? cu : cuw, brows(b_att, Pn));
        l.proj.step(c, Pn);
        RAD_ISSUE_N(c, l.ln2, Pn, brows(b_p, Pn), RAD_W(l.n2w), RAD_W(l.n2b), brows(b_h, Pn));
        l.up.step(c, Pn);
        l.down.step(c, Pn);
    }
    RAD_ISSUE_N(c, op_ginv, Pn, brows(b_p, Pn), brows(b_inv, Pn), brows(b_x, Pn));
    RAD_ISSUE_N(c, op_lpost, Pn, brows(b_x, Pn), RAD_W(lw_post), RAD_W(lb_post), brows(b_x, Pn));
    if (!vpool) {
        RAD_ISSUE_N(c, op_merge, Pn, brows(b_x, Pn), crd, brows(b_mh, Rn));
    } else {
        RAD_ISSUE_N(c, op_merge, Pn, brows(b_x, Pn), crd, brows(b_mh, P_pool));
        RAD_ISSUE_N(c, op_vpool, P_pool, brows(b_mh, P_pool), brows(b_h, P_pool));
        void* p_vcrd = rad_buf_ptr(c, b_vcrd);
        if (!p_vcrd || rad_memcpy_async(p_vcrd, host_vcrd.data(),
                                        (int64_t)(host_vcrd.size() * sizeof(int32_t)),
                                        rad_stream(c)) < 0) {
            rad_step_fail(c, "failed to stage pooled coordinates for compressed video");
            return;
        }
        RadOperand vcrd = RAD_B(b_vcrd);
        vcrd.rows = 4;
        vcrd.cols = P_pool;
        RAD_ISSUE_N(c, op_vmerge, P_pool, brows(b_h, P_pool), vcrd, brows(b_mh, Rn));
    }
    a1.step(c, Rn);
    RAD_ISSUE_N(c, op_g1, Rn, brows(b_m1, Rn), brows(b_m2, Rn));
    a2.step(c, Rn);
    RAD_ISSUE_N(c, op_g2, Rn, brows(b_m1, Rn), brows(b_m2, Rn));
    proj.step(c, Rn);
    RAD_ISSUE_N(c, op_perc, Rn, brows(b_out, Rn), RAD_NONE, brows(b_out, Rn));
}

}  /* namespace museglimmer_ktq */

#endif /* RAD_BLOCK_MUSEGLIMMER_VISION_KTQ_H */
