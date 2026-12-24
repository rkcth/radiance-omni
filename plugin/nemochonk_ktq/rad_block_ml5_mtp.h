// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for coupled 2-bit MTP.
/* rad_block_ml5_mtp.h: NemoChonk-Nano MTP draft head (`mtp_*`, `mtp_layers.0.*`) as a serial
 * drafter (`RAD_DRAFT_SERIAL`) wrapping one SDSA and one shortcut-MoE layer at index n_sub (72).
 *
 * Pipeline:
 *   h   = gather(trunk final hidden) on history pass, or previous round's `y` on rounds 2..depth
 *   e   = embed(next-position token_ids) with optional image-row scatter
 *   x0  = mtp_linear @ concat(RMSNorm(e; mtp_norm_e), RMSNorm(h; mtp_norm_h))
 *   a   = SDSA(RMSNorm(x0; attention_norm))
 *   r1  = x0 + a
 *   U   = routed(RMSNorm(x0; shortcut_moe_pre_norm)) + shared(RMSNorm(r1; ffn_norm))
 *   y   = RMSNorm(U + r1; mtp_norm)
 *   logits = y @ output.weight^T (or 2-bit DraftHeadQ2 with optional shortlist remap and rerank)
 *
 * The head uses a single residual stream (no wide residual). History passes (`draft_pass < 0`)
 * populate caches across all trunk rows and run MoE and head on gathered proposal rows only.
 * Draft rounds (`draft_pass > 1`) run one row per sequence end to end. */
#ifndef RAD_BLOCK_ML5_MTP_H
#define RAD_BLOCK_ML5_MTP_H

#include <arch/rad_draft_head.h>
#include <arch/rad_linear.h>
#include <rad_spechub.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace rad {
namespace arch {

struct Ml5Mtp {
    /* The trunk's: its final hidden states and logits, its embedding and head, and the scratch
     * the layer's blocks read and write (the normed activation, the shortcut's, and the branch
     * output both blocks write). */
    struct Wire {
        rad_buf    final_hidden = 0, logits = 0, branch = 0, sout = 0;
        rad_weight token = 0, head = 0;
        ActQ       act{}, route{};
        const char* lm_ckpt = nullptr; /* checkpoint lm_head name ("output.weight") for U2 draft head */
        uint32_t    head_dtype = RAD_BF16;
        bool       images = false;   /* the trunk declares the vision tower: image rows merge here too */
        bool       coupled = false;  /* --draft-coupling on: shortlist + mtp_couple_propose planes */
        int64_t    draft_vocab_parts = 2; /* local-rerank vocab partition count (2 = TP1/2, 4 = TP1/2/4) */
    };
    static constexpr int kDepth = 3;   /* params.json mtp.depth; --num-speculative-tokens auto */
    static constexpr int64_t kCoupleR = 8;
    static constexpr const char* kPre = "mtp_layers.0";

    Names   nm{ "mtp" };
    Geom    g{};
    Wire    w{};
    int     layer = 72;
    int64_t E = 3072;
    bool    head_sharded = false;
    bool    q2 = false;
    int64_t shortlist_rows = 0;        /* total shortlist rows across all ranks (0 = full vocab) */
    DraftHeadQ2 dhead{};
    LinearQ eh_lin{};
    ActQ    eh_act{};
    rad_buf hidden = 0, embedding = 0, concat = 0, x0 = 0, r1 = 0, tmp = 0;
    rad_buf dq = 0, ds = 0, dsum = 0, dlog = 0;
    rad_buf didx = 0, dval = 0, dpairs = 0, dgath = 0;
    rad_buf couple_draws = 0, couple_state = 0;
    rad_weight en = 0, hn = 0, an = 0, fn = 0, sn = 0, norm = 0, w_draft_ids = 0;
    rad_op op_prev = 0, op_embed = 0, op_embed_ar = 0, op_en = 0, op_hn = 0, op_eh_q = 0;
    rad_op op_eh_fused = 0, op_join_fused = 0;
    rad_op op_eh_ar_fused = 0, op_x0_ar = 0, op_x0_ar_fused = 0, op_join_ar_fused = 0, op_head_ar_fused = 0;
    int64_t eh_ar_max_rows = 0, x0_ar_max_rows = 0;
    bool    eh_sharded = false;
    bool    need_ffn_x = true;
    rad_op op_resid = 0, op_sel_x = 0, op_sel_b = 0;
    static bool want_mtp_fuse() {
        const char* e = std::getenv("RADIANCE_NEMO_MTP_FUSE");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_mtp_ar_fuse() {
        const char* e = std::getenv("RADIANCE_NEMO_MTP_AR_FUSE");
        return !(e && e[0] == '0' && !e[1]);
    }
    /* Opt-in column-sharded mtp.eh_proj ([3072, 6144] -> [3072, 6144/world]/rank, saving 9 MiB/card
     * VRAM on TP2). Default off: splitting W_left@enorm(e) + W_right@hnorm(h) across a BF16
     * all_reduce instead of F32 GEMM accumulation drops TP2 pos0 acceptance by ~3-4% while the
     * extra x0 all-reduce offsets the GEMM savings. Enable with RADIANCE_NEMO_MTP_SHARD_EH=1. */
    static bool want_mtp_shard_eh() {
        const char* e = std::getenv("RADIANCE_NEMO_MTP_SHARD_EH");
        return e && e[0] == '1' && !e[1];
    }
    bool can_fuse_ar_join(RadBuilder* b, const Geom& geom) const {
        return want_mtp_fuse() && want_mtp_ar_fuse() &&
               geom.world == 2 && geom.n_embd == 3072 && geom.max_seqs <= 64 &&
               !geom.w_bf16 && w.act.q8_fed && w.act.q8_rot && w.act.q8 && w.act.s8 &&
               w.route.q8_fed && w.route.q8_rot && w.route.q8 && w.route.s8 &&
               w.act.g8 == w.route.g8 && (w.act.g8 == 128 || w.act.g8 == 256) &&
               rad_op_declared(b, "mtp_ar_join_dual_norm_had_quant_i8g");
    }
    bool dh_mapped = false;
    bool dh_ids_mapped = false;
    bool map_dh(RadBuilder* b) {
        if (dh_mapped) return true;
        if (!w.lm_ckpt || !*w.lm_ckpt) return false;
        const char* dhn = nm.f("draft_head.weight");
        if (map_copy_alt(b, dhn, dhn, w.lm_ckpt) < 0) return false;
        dh_mapped = true;
        return true;
    }
    /* Detect whether the 2-bit MTP draft head can be used (full-vocab U2, or shortlisted /
     * permuted U2 paired with `mtp.draft_vocab.ids` when `draft_ids_remap` is available). Shared
     * by can_fuse_ar_head() and declare_head() so both always agree on whether q2 is active. */
    bool detect_q2_head(RadBuilder* b, int64_t* out_shortlist = nullptr, bool warn = false) {
        if (out_shortlist) *out_shortlist = 0;
        if (!map_dh(b)) return false;
        const char* dhn = nm.f("draft_head.weight");
        RadEncoding e{};
        int64_t dh_shape[RAD_MAX_RANK] = {};
        uint32_t dh_rank = 0;
        if (rad_weight_encoding(b, dhn, &e, dh_shape, &dh_rank) != RAD_OK ||
            e.n_planes == 0 || e.plane[0].dtype != RAD_U2)
            return false;
        if (dh_rank != 0 && (dh_rank != 2 || dh_shape[0] <= 0 || dh_shape[1] != E)) {
            if (warn) {
                std::fprintf(stderr, "radiance: nemochonk_ktq: MTP draft_head has unexpected "
                                     "rank/shape (rank=%u, [%lld, %lld], need [*, %lld]); falling "
                                     "back to trunk lm_head\n",
                             dh_rank, (long long)dh_shape[0], (long long)dh_shape[1], (long long)E);
            }
            return false;
        }
        const char* idn = nm.f("draft_vocab.ids");
        if (!dh_ids_mapped) {
            if (map_copy(b, idn, idn) >= 0) dh_ids_mapped = true;
        }
        if (dh_ids_mapped) {
            RadEncoding eid{};
            int64_t id_shape[RAD_MAX_RANK] = {};
            uint32_t id_rank = 0;
            const int id_st = rad_weight_encoding(b, idn, &eid, id_shape, &id_rank);
            if (id_st == RAD_OK) {
                const bool ids_valid =
                    eid.n_planes > 0 && eid.plane[0].dtype == RAD_I32 &&
                    id_rank == 1 && id_shape[0] > 0 && id_shape[0] <= g.n_vocab_all &&
                    dh_rank == 2 && dh_shape[0] == id_shape[0] && dh_shape[1] == E;
                if (!ids_valid) {
                    if (warn) {
                        const uint32_t id_dt = eid.n_planes > 0 ? eid.plane[0].dtype : 0u;
                        std::fprintf(stderr, "radiance: nemochonk_ktq: MTP draft_vocab.ids has "
                                             "invalid dtype/shape (dtype=%s, rank=%u, len=%lld vs "
                                             "draft_head [%lld, %lld]); falling back to trunk "
                                             "lm_head\n",
                                     rad_dtype_name(id_dt), id_rank, (long long)id_shape[0],
                                     (long long)dh_shape[0], (long long)dh_shape[1]);
                    }
                    return false;
                }
                if (!rad_op_declared(b, "draft_ids_remap")) {
                    if (warn) {
                        std::fprintf(stderr, "radiance: nemochonk_ktq: remapped MTP draft head "
                                             "(%lld rows) requires draft_ids_remap; falling back "
                                             "to trunk lm_head\n",
                                     (long long)id_shape[0]);
                    }
                    return false;
                }
                if (out_shortlist) *out_shortlist = id_shape[0];
                return true;
            }
            if (id_st != RAD_E_NOTFOUND) {
                if (warn) {
                    std::fprintf(stderr, "radiance: nemochonk_ktq: failed to query MTP "
                                         "draft_vocab.ids metadata (%s); falling back to trunk "
                                         "lm_head\n",
                                 rad_strerror(id_st));
                }
                return false;
            }
        }
        if (dh_rank != 0 && dh_shape[0] != g.n_vocab_all) {
            if (warn) {
                std::fprintf(stderr, "radiance: nemochonk_ktq: MTP draft_head rows (%lld) != "
                                     "vocab (%lld) without matching draft_vocab.ids; falling back "
                                     "to trunk lm_head\n",
                             (long long)dh_shape[0], (long long)g.n_vocab_all);
            }
            return false;
        }
        return true;
    }
    bool can_fuse_ar_head(RadBuilder* b) {
        if (!want_mtp_fuse() || !want_mtp_ar_fuse() ||
            g.world != 2 || E != 3072 || g.max_seqs > 64 || !w.sout ||
            !rad_op_declared(b, "mtp_ar_add2_rmsnorm_quant_i8"))
            return false;
        return detect_q2_head(b);
    }
    rad_op op_add_norm = 0, op_final = 0, op_norm = 0, op_head = 0;
    rad_op op_ids_remap = 0, op_dtopk = 0, op_dgather = 0, op_dmerge = 0;
    rad_op op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
    NormQuantPair attn_nq{}, ffn_nq{}, route_nq{};
    mistrallarge5::ImageRows images{}; /* rad_block_vision.h (included first): the image rows (0: none) */

    /* The scope the head's declared names take: "mtp", under the model's own scope if any. */
    void scope(const char* model_scope) {
        std::string s = model_scope && *model_scope ? std::string(model_scope) + ".mtp" : "mtp";
        nm = Names(s.c_str());
    }

    /* mtp_linear's name map, once: the plugin asks its encoding before declaring anything else
     * of the head (a container without the head answers none). */
    bool eh_mapped = false;
    int map_eh(RadBuilder* b) {
        if (eh_mapped) return RAD_OK;
        RAD_ARCH_TRY(map_copy(b, nm.f("eh_proj.weight"), nm.ckpt("mtp_linear.weight")));
        eh_mapped = true;
        return RAD_OK;
    }

    /* The buffers, the weights, and the ops up to the attention's input (`w.act`). */
    int declare_inputs(RadBuilder* b, const Geom& geom, const Wire& wire, int l) {
        g = geom;
        w = wire;
        layer = l;
        E = g.n_embd;
        if (!b || !w.final_hidden || !w.logits || !w.branch || !w.token || !w.head || !w.act.x ||
            !w.route.x || g.max_spec < 1)
            return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        hidden = decl_b(b, nm.f("hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
        embedding = decl_b(b, nm.f("embedding"), RAD_BF16, { T, E });
        concat = decl_b(b, nm.f("concat"), RAD_BF16, { T, 2 * E });
        x0 = decl_b(b, nm.f("x0"), RAD_BF16, { T, E });
        r1 = decl_b(b, nm.f("r1"), RAD_BF16, { T, E });
        tmp = decl_b(b, nm.f("rows"), RAD_BF16, { T, E });
        if (!hidden || !embedding || !concat || !x0 || !r1 || !tmp) return RAD_E_INVAL;
        const auto grp = grp_layer(layer);
        auto gain = [&](const char* n, const char* src) {
            const char* name = nm.f("%s", n);
            if (map_copy(b, name, src) < 0) return (rad_weight)0;
            return decl_w(b, name, RAD_F32, { E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        };
        en = gain("enorm.weight", "mtp_norm_e.weight");
        hn = gain("hnorm.weight", "mtp_norm_h.weight");
        norm = gain("output_norm.weight", "mtp_norm.weight");
        char bare[64];
        std::snprintf(bare, sizeof bare, "blk.%d.attn_norm.weight", layer);
        an = gain(bare, nm.ckpt("%s.attention_norm.weight", kPre));
        std::snprintf(bare, sizeof bare, "blk.%d.ffn_norm.weight", layer);
        fn = gain(bare, nm.ckpt("%s.ffn_norm.weight", kPre));
        std::snprintf(bare, sizeof bare, "blk.%d.route_norm.weight", layer);
        sn = gain(bare, nm.ckpt("%s.shortcut_moe_pre_norm.weight", kPre));
        RAD_ARCH_TRY(map_eh(b));
        if (!en || !hn || !norm || !an || !fn || !sn) return RAD_E_INVAL;

        op_prev = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.final_hidden }, { hidden });
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                           RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                           RAD_INT("vocab_offset", g.vocab_off)),
                                RAD_WEIGHTS(w.token)),
                      {}, { embedding });
        if (w.images) RAD_ARCH_TRY(images.declare(b, T, E, embedding));
        if (g.world > 1) {
            /* Vocab-split lookup: each token's row comes from one rank, so the sum is exact. */
            op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                                  RAD_RANGE("numel", E, T * E),
                                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", 1),
                                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                                       RAD_NOWEIGHTS),
                             { embedding }, { embedding });
            if (!op_embed_ar) return RAD_E_INVAL;
        }
        op_en = rmsnorm(b, en, embedding, concat);
        op_hn = rmsnorm(b, hn, hidden, concat);
        if (!op_prev || !op_embed || !op_en || !op_hn) return RAD_E_INVAL;

        /* mtp_linear (eh_proj.weight) supports plain bf16 (legacy containers) and rotated int8
         * (iq8r / i8a8h) seamlessly via LinearQ. */
        eh_act = {};
        eh_act.x = concat;
        eh_lin = {};
        eh_lin.mapped = true;
        op_eh_q = 0;
        RadEncoding eh_enc{};
        if (weight_enc(b, nm.f("eh_proj.weight"), &eh_enc)) {
            const bool eh_w8h = linear_is_w8h(eh_enc) || linear_is_wnh(eh_enc);
            const bool eh_w8  = linear_is_w8(eh_enc);
            if (eh_w8h || eh_w8) {
                const int64_t g8 = linear_w8h_group(eh_enc);
                eh_act.q8 = decl_b(b, nm.f("eh_q8"), RAD_I8, { T, 2 * E });
                eh_act.s8 = decl_b(b, nm.f("eh_s8"), RAD_F32, { T, (2 * E) / g8 });
                if (!eh_act.q8 || !eh_act.s8) return RAD_E_INVAL;
                eh_act.g8 = g8;
                eh_act.q8_fed = true;
                eh_act.q8_rot = eh_w8h;
                op_eh_q = rw(b, RAD_OP(b, eh_w8h ? "had_quant_act_i8g" : "quant_act_i8g",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 2 * E),
                                                  RAD_INT("group", g8), RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS),
                             { concat }, { eh_act.q8, eh_act.s8 });
                if (!op_eh_q) return RAD_E_INVAL;
            }
        }
        eh_sharded = want_mtp_shard_eh() && g.world > 1 && eh_act.q8_fed &&
                     ((2 * E) % g.world == 0) && (((2 * E) / g.world) % eh_act.g8 == 0);
        if (eh_sharded) {
            const int64_t eh_k = (2 * E) / g.world;
            eh_lin.a_full_k = 2 * E;
            eh_lin.a_col_off = (int64_t)g.rank * eh_k;
            RAD_ARCH_TRY(eh_lin.declare(b, nm, g, "eh_proj", E, eh_k, RAD_SHARD_COL, grp,
                                        { nm.ckpt("mtp_linear.weight") }, eh_act, x0));
        } else {
            RAD_ARCH_TRY(eh_lin.declare(b, nm, g, "eh_proj", E, 2 * E, RAD_SHARD_NONE, grp,
                                        { nm.ckpt("mtp_linear.weight") }, eh_act, x0));
        }
        op_eh_fused = 0;
        op_eh_ar_fused = 0;
        op_x0_ar = 0;
        op_x0_ar_fused = 0;
        eh_ar_max_rows = 0;
        x0_ar_max_rows = 0;
        if (want_mtp_fuse() && E == 3072 && eh_act.q8_fed && eh_act.q8_rot && !eh_lin.reads_x &&
            eh_act.q8 && eh_act.s8 && (eh_act.g8 == 128 || eh_act.g8 == 256) &&
            rad_op_declared(b, "mtp_enorm_hnorm_had_quant_i8g")) {
            const rad_op h = RAD_OP_OPT(b, "mtp_enorm_hnorm_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                   RAD_INT("group", eh_act.g8),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(en, hn));
            if (h && rad_op_resolved(b, h))
                op_eh_fused = rw(b, h, { embedding, hidden }, { eh_act.q8, eh_act.s8 });
        }
        if (want_mtp_fuse() && want_mtp_ar_fuse() && g.world == 2 && E == 3072 &&
            eh_act.q8_fed && eh_act.q8_rot && !eh_lin.reads_x &&
            eh_act.q8 && eh_act.s8 && (eh_act.g8 == 128 || eh_act.g8 == 256) &&
            rad_op_declared(b, "mtp_ar_enorm_hnorm_had_quant_i8g")) {
            const int64_t cap = std::min<int64_t>(T, 64);
            const rad_op h = RAD_OP_OPT(b, "mtp_ar_enorm_hnorm_had_quant_i8g",
                                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                                   RAD_RANGE("M", 1, cap), RAD_INT("n", E),
                                                   RAD_INT("group", eh_act.g8),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_STR("dtype", "bf16"),
                                                   RAD_INT("shard_rank", eh_sharded ? g.rank : -1)),
                                        RAD_WEIGHTS(en, hn));
            if (h && rad_op_resolved(b, h)) {
                op_eh_ar_fused = rw(b, h, { embedding, hidden }, { eh_act.q8, eh_act.s8 });
                eh_ar_max_rows = cap;
            }
        }
        if (eh_sharded) {
            op_x0_ar = decl_all_reduce(b, g, x0);
            if (!op_x0_ar) return RAD_E_INVAL;
            if (want_mtp_fuse() && want_mtp_ar_fuse() && g.world == 2 && E == 3072 &&
                w.act.q8_fed && w.act.q8_rot && w.act.q8 && w.act.s8 &&
                (w.act.g8 == 128 || w.act.g8 == 256) &&
                rad_op_declared(b, "mtp_ar_x0_rmsnorm_had_quant_i8g")) {
                const int64_t cap = std::min<int64_t>(T, 64);
                const rad_op h = RAD_OP_OPT(b, "mtp_ar_x0_rmsnorm_had_quant_i8g",
                                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                                       RAD_RANGE("M", 1, cap), RAD_INT("n", E),
                                                       RAD_INT("group", w.act.g8),
                                                       RAD_F64("eps", g.eps),
                                                       RAD_STR("dtype", "bf16")),
                                            RAD_WEIGHTS(an));
                if (h && rad_op_resolved(b, h)) {
                    if (w.act.x)
                        op_x0_ar_fused = rw(b, h, { x0 }, { x0, w.act.q8, w.act.s8, w.act.x });
                    else
                        op_x0_ar_fused = rw(b, h, { x0 }, { x0, w.act.q8, w.act.s8 });
                    x0_ar_max_rows = cap;
                }
            }
        }
        return attn_nq.declare(b, g, an, x0, w.act, E);
    }

    /* Between the attention (which wrote `w.branch`) and the MoE: r1 = x0 + attention; on a
     * history pass the proposal rows of x0 and r1 gathered to the front; the two MoE inputs. */
    int declare_join(RadBuilder* b, bool want_ffn_x = true) {
        const int64_t T = g.max_tok;
        need_ffn_x = want_ffn_x;
        op_sel_x = select(b, x0, tmp);
        op_sel_b = select(b, w.branch, r1);
        op_resid = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { x0, tmp, w.branch, r1 }, { r1 });
        if (!op_resid || !op_sel_x || !op_sel_b) return RAD_E_INVAL;
        RAD_ARCH_TRY(ffn_nq.declare(b, g, fn, r1, w.act, E));
        RAD_ARCH_TRY(route_nq.declare(b, g, sn, x0, w.route, E));
        RAD_ARCH_TRY(rad_op_reads(b, route_nq.op_norm, RAD_BUFS(tmp)));
        op_join_fused = 0;
        op_join_ar_fused = 0;
        if (want_mtp_fuse() && E == 3072 && !g.w_bf16 &&
            w.act.q8_fed && w.act.q8_rot && w.act.q8 && w.act.s8 &&
            w.route.q8_fed && w.route.q8_rot && w.route.q8 && w.route.s8 &&
            w.act.g8 == w.route.g8 && (w.act.g8 == 128 || w.act.g8 == 256)) {
            rad_buf wrs[7];
            int nwrs = 0;
            wrs[nwrs++] = r1;
            wrs[nwrs++] = w.act.q8;
            wrs[nwrs++] = w.act.s8;
            if (need_ffn_x && w.act.x) wrs[nwrs++] = w.act.x;
            wrs[nwrs++] = w.route.q8;
            wrs[nwrs++] = w.route.s8;
            if (w.route.x) wrs[nwrs++] = w.route.x;
            const rad_buf rds[3] = { x0, tmp, w.branch };
            if (want_mtp_ar_fuse() && g.world == 2 && g.max_seqs <= 64 &&
                rad_op_declared(b, "mtp_ar_join_dual_norm_had_quant_i8g")) {
                const rad_op h = RAD_OP_OPT(b, "mtp_ar_join_dual_norm_had_quant_i8g",
                                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                                       RAD_RANGE("M", 1, g.max_seqs),
                                                       RAD_INT("n", E),
                                                       RAD_INT("group", w.act.g8),
                                                       RAD_F64("eps", g.eps),
                                                       RAD_STR("dtype", "bf16")),
                                            RAD_WEIGHTS(fn, sn));
                if (h && rad_op_resolved(b, h)) {
                    rad_op_reads(b, h, rds, 3);
                    rad_op_writes(b, h, wrs, nwrs);
                    op_join_ar_fused = h;
                }
            }
            if (!op_join_ar_fused && rad_op_declared(b, "mtp_join_dual_norm_had_quant_i8g")) {
                const rad_op h = RAD_OP_OPT(b, "mtp_join_dual_norm_had_quant_i8g",
                                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                       RAD_INT("group", w.act.g8),
                                                       RAD_F64("eps", g.eps),
                                                       RAD_STR("dtype", "bf16")),
                                            RAD_WEIGHTS(fn, sn));
                if (h && rad_op_resolved(b, h)) {
                    rad_op_reads(b, h, rds, 3);
                    rad_op_writes(b, h, wrs, nwrs);
                    op_join_fused = h;
                }
            }
        }
        return RAD_OK;
    }

    /* After the MoE (which wrote routed + shared into `w.branch`): the final add and norm
     * (fused add_rmsnorm directly into `hidden` when available, eliminating the tmp/out/copy
     * hop), the logits (or 2-bit DraftHeadQ2 + optional exact logit_rerank when
     * mtp.draft_head.weight is present), and the drafter's declaration. */
    int declare_head(RadBuilder* b, bool reduce_rout = false) {
        const int64_t T = g.max_tok;
        op_add_norm = 0;
        op_final = 0;
        op_norm = 0;
        if (rad_op_declared(b, "add_rmsnorm")) {
            const rad_op h = RAD_OP_OPT(b, "add_rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                   RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(norm));
            if (h && rad_op_resolved(b, h)) op_add_norm = rw(b, h, { r1, w.branch }, { r1, hidden });
        }
        if (!op_add_norm) {
            op_final = add(b, T, w.branch, r1, tmp);
            op_norm = rmsnorm(b, norm, tmp, hidden);
            if (!op_final || !op_norm) return RAD_E_INVAL;
        }

        /* Detect optional 2-bit MTP draft head (`mtp.draft_head.weight`, RAD_U2 + F16 scale +
         * U8 zero per 128). Supports both full-vocab (n_vocab_all rows) and optional baked-in
         * frequency shortlist (`mtp.draft_vocab.ids` I32 [N_short] + `mtp.draft_head.weight`
         * [N_short, E]), remapped via `draft_ids_remap` before exact `logit_rerank_i8` (falling
         * back to trunk lm_head if `draft_ids_remap` is not loaded). */
        q2 = false;
        shortlist_rows = 0;
        w_draft_ids = 0;
        op_ids_remap = 0;
        q2 = detect_q2_head(b, &shortlist_rows, /*warn=*/true);

        if (q2) {
            const int64_t total_rows = shortlist_rows > 0 ? shortlist_rows : g.n_vocab_all;
            const bool can_shard = (g.world > 1) && ((total_rows % (16 * g.world)) == 0);
            head_sharded = can_shard;
            const int64_t hrows = head_sharded ? (total_rows / g.world) : total_rows;
            const int64_t spad  = ((g.max_seqs + 15) / 16) * 16;
            dq   = decl_b(b, nm.f("dq"),   RAD_I8,   { g.max_seqs, E });
            ds   = decl_b(b, nm.f("ds"),   RAD_F32,  { g.max_seqs, 1 });
            dsum = decl_b(b, nm.f("dsum"), RAD_F32,  { E / DraftHeadQ2::W2_GROUP, spad });
            dlog = decl_b(b, nm.f("dlog"), RAD_BF16, { g.max_seqs, hrows });
            didx = decl_b(b, nm.f("didx"), RAD_I32,  { g.max_seqs, kCoupleR });
            dval = decl_b(b, nm.f("dval"), RAD_F32,  { g.max_seqs, kCoupleR });
            if (head_sharded) {
                dpairs = decl_b(b, nm.f("dpairs"), RAD_F32, { g.max_seqs, kCoupleR, 2 });
                dgath  = decl_b(b, nm.f("dgath"),  RAD_F32,
                                { g.max_seqs, (int64_t)g.world * kCoupleR, 2 });
            }
            if (!dq || !ds || !dsum || !dlog || !didx || !dval ||
                (head_sharded && (!dpairs || !dgath)))
                return RAD_E_INVAL;

            RAD_ARCH_TRY(dhead.declare_weights(b, nm.f("draft_head.weight"),
                                               nm.f("draft_head.scale"), hrows, E,
                                               head_sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                                               grp_layer(layer), false, true));
            RAD_ARCH_TRY(dhead.declare_gemm(b, g, g.max_seqs, hrows, hidden, dq, ds, dsum, dlog));
            op_head_ar_fused = 0;
            if (want_mtp_fuse() && want_mtp_ar_fuse() && g.world == 2 && E == 3072 &&
                g.max_seqs <= 64 && w.sout && !dhead.head_i8 && !dhead.head_bf16 &&
                rad_op_declared(b, "mtp_ar_add2_rmsnorm_quant_i8")) {
                const rad_op h = RAD_OP_OPT(b, "mtp_ar_add2_rmsnorm_quant_i8",
                                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                                       RAD_RANGE("M", 1, g.max_seqs),
                                                       RAD_INT("n", E),
                                                       RAD_INT("group", DraftHeadQ2::W2_GROUP),
                                                       RAD_F64("eps", g.eps),
                                                       RAD_STR("dtype", "bf16"),
                                                       RAD_INT("reduce_u2", reduce_rout ? 1 : 0)),
                                            RAD_WEIGHTS(norm));
                if (h && rad_op_resolved(b, h)) {
                    op_head_ar_fused = rw(b, h, { w.sout, w.branch, r1 }, { hidden, dq, ds, dsum });
                }
            }
            Geom g_topk = g;
            if (shortlist_rows > 0) g_topk.vocab_off = 0;
            RAD_ARCH_TRY(dhead.topk.declare_topk(b, g_topk, g.max_seqs, hrows, kCoupleR, "bf16",
                                                 head_sharded, dlog, didx, dval, dpairs));
            if (shortlist_rows > 0) {
                w_draft_ids = decl_w(b, nm.f("draft_vocab.ids"), RAD_I32, { hrows },
                                     RAD_ACCESS_VOCAB,
                                     head_sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                                     grp_layer(layer));
                if (!w_draft_ids) return RAD_E_INVAL;
                rad_op h = RAD_OP(b, "draft_ids_remap",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                             RAD_INT("R", kCoupleR),
                                             RAD_INT("N", hrows)),
                                  RAD_WEIGHTS(w_draft_ids));
                if (!h) return RAD_E_INVAL;
                if (head_sharded)
                    op_ids_remap = rw(b, h, { didx, dval }, { didx, dpairs });
                else
                    op_ids_remap = rw(b, h, { didx }, { didx });
                if (!op_ids_remap) return RAD_E_INVAL;
            }
            const char* re_env = std::getenv("RADIANCE_MTP_RERANK");
            const bool parts_ok = (shortlist_rows == 0) ||
                                  (w.draft_vocab_parts >= g.world &&
                                   (w.draft_vocab_parts % g.world) == 0);
            const bool want_rerank = !(re_env && re_env[0] == '0' && !re_env[1]) && parts_ok;
            const bool head_dt_ok = (w.head_dtype == RAD_I8 || w.head_dtype == RAD_F8E4M3 ||
                                     w.head_dtype == RAD_BF16);
            if (want_rerank && w.head && head_dt_ok && (head_sharded || g.world <= 1) &&
                rad_op_declared(b, "logit_rerank")) {
                RAD_ARCH_TRY(dhead.declare_rerank(b, g, g.max_seqs, kCoupleR, g.n_vocab,
                                                  head_sharded, w.head, hidden, didx, dval, dpairs));
            }
            if (head_sharded) {
                op_dgather = rw(b, RAD_OP(b, "all_gather",
                                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                                     RAD_RANGE("numel", kCoupleR * 2,
                                                               g.max_seqs * kCoupleR * 2),
                                                     RAD_STR("dtype", "f32"),
                                                     RAD_INT("row", kCoupleR * 2)),
                                          RAD_NOWEIGHTS),
                                { dpairs }, { dgath });
                op_dmerge = rw(b, RAD_OP(b, "row_topk_merge",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                    RAD_INT("R", kCoupleR),
                                                    RAD_INT("world_size", g.world),
                                                    RAD_STR("dtype", "f32")),
                                         RAD_NOWEIGHTS),
                               { dgath }, { didx, dval });
                if (!op_dgather || !op_dmerge) return RAD_E_INVAL;
            }
            if (w.coupled) {
                if (g.max_spec < 1 || g.max_spec > RAD_MTP_COUPLE_MAX_ROUNDS) {
                    std::fprintf(stderr, "radiance: nemochonk_ktq: --draft-coupling on requires "
                                         "1..%d draft rounds (got %d)\n",
                                 RAD_MTP_COUPLE_MAX_ROUNDS, g.max_spec);
                    return RAD_E_UNSUPPORTED;
                }
                if (!rad_op_declared(b, "mtp_couple_propose")) {
                    std::fprintf(stderr, "radiance: nemochonk_ktq: --draft-coupling on requires "
                                         "mtp_couple_propose in a loaded kernel library\n");
                    return RAD_E_UNSUPPORTED;
                }
                couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                      { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
                couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                      { g.max_spec, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS },
                                      RAD_BUF_PERSIST);
                if (!couple_draws || !couple_state) return RAD_E_INVAL;
                for (int rd = 1; rd <= g.max_spec; ++rd) {
                    op_couple[rd - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                                RAD_INT("n_vocab", g.n_vocab_all),
                                                                RAD_INT("round", rd),
                                                                RAD_INT("max_rounds", g.max_spec)),
                                                     RAD_NOWEIGHTS),
                                           { didx, dval, couple_draws }, { didx, couple_state });
                    if (!op_couple[rd - 1]) return RAD_E_INVAL;
                }
            }
            const rad_op last_op = w.coupled ? op_couple[g.max_spec - 1]
                                 : head_sharded ? op_dmerge
                                 : dhead.op_drerank ? dhead.op_drerank
                                 : op_ids_remap ? op_ids_remap
                                 : dhead.topk.op_topk;
            if (rad_op_reads(b, last_op, &hidden, 1) < 0) return RAD_E_INVAL;
            RadDrafterDecl dd{};
            dd.name = "mtp";
            dd.kind = RAD_DRAFT_SERIAL;
            dd.depth = (int)g.max_spec;
            dd.proposal = didx;
            dd.proposal_pitch = kCoupleR;
            dd.mask_token = -1;
            return rad_declare_drafter(b, &dd);
        }

        op_head = rw(b, RAD_OP(b, "logits_gemm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                          RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w.head)),
                     { hidden }, { w.logits });
        if (!op_head) return RAD_E_INVAL;
        head_sharded = g.world > 1;
        if (w.coupled) {
            if (g.max_spec < 1 || g.max_spec > RAD_MTP_COUPLE_MAX_ROUNDS) {
                std::fprintf(stderr, "radiance: nemochonk_ktq: --draft-coupling on requires "
                                     "1..%d draft rounds (got %d)\n",
                             RAD_MTP_COUPLE_MAX_ROUNDS, g.max_spec);
                return RAD_E_UNSUPPORTED;
            }
            if (!rad_op_declared(b, "mtp_couple_propose") || !rad_op_declared(b, "row_topk") ||
                (head_sharded &&
                 (!rad_op_declared(b, "all_gather") || !rad_op_declared(b, "row_topk_merge")))) {
                std::fprintf(stderr, "radiance: nemochonk_ktq: --draft-coupling on requires "
                                     "mtp_couple_propose and row_topk%s in a loaded kernel library\n",
                             head_sharded ? " (with all_gather and row_topk_merge)" : "");
                return RAD_E_UNSUPPORTED;
            }
            didx = decl_b(b, nm.f("didx"), RAD_I32, { g.max_seqs, kCoupleR });
            dval = decl_b(b, nm.f("dval"), RAD_F32, { g.max_seqs, kCoupleR });
            if (head_sharded) {
                dpairs = decl_b(b, nm.f("dpairs"), RAD_F32, { g.max_seqs, kCoupleR, 2 });
                dgath  = decl_b(b, nm.f("dgath"), RAD_F32,
                                { g.max_seqs, (int64_t)g.world * kCoupleR, 2 });
            }
            couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                  { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
            couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                  { g.max_spec, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS },
                                  RAD_BUF_PERSIST);
            if (!didx || !dval || (head_sharded && (!dpairs || !dgath)) ||
                !couple_draws || !couple_state)
                return RAD_E_INVAL;
            op_dtopk = head_sharded
                ? rw(b, RAD_OP(b, "row_topk",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                          RAD_INT("N", g.n_vocab),
                                          RAD_INT("R", kCoupleR),
                                          RAD_INT("vocab_off", g.vocab_off),
                                          RAD_STR("dtype", "f32")),
                               RAD_NOWEIGHTS),
                     { w.logits }, { didx, dval, dpairs })
                : rw(b, RAD_OP(b, "row_topk",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                          RAD_INT("N", g.n_vocab),
                                          RAD_INT("R", kCoupleR),
                                          RAD_STR("dtype", "f32")),
                               RAD_NOWEIGHTS),
                     { w.logits }, { didx, dval });
            if (!op_dtopk) return RAD_E_INVAL;
            if (head_sharded) {
                op_dgather = rw(b, RAD_OP(b, "all_gather",
                                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                                     RAD_RANGE("numel", kCoupleR * 2,
                                                               g.max_seqs * kCoupleR * 2),
                                                     RAD_STR("dtype", "f32"),
                                                     RAD_INT("row", kCoupleR * 2)),
                                          RAD_NOWEIGHTS),
                                { dpairs }, { dgath });
                op_dmerge = rw(b, RAD_OP(b, "row_topk_merge",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                    RAD_INT("R", kCoupleR),
                                                    RAD_INT("world_size", g.world),
                                                    RAD_STR("dtype", "f32")),
                                         RAD_NOWEIGHTS),
                               { dgath }, { didx, dval });
                if (!op_dgather || !op_dmerge) return RAD_E_INVAL;
            }
            for (int rd = 1; rd <= g.max_spec; ++rd) {
                op_couple[rd - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                            RAD_INT("n_vocab", g.n_vocab_all),
                                                            RAD_INT("round", rd),
                                                            RAD_INT("max_rounds", g.max_spec)),
                                                 RAD_NOWEIGHTS),
                                       { didx, dval, couple_draws }, { didx, couple_state });
                if (!op_couple[rd - 1]) return RAD_E_INVAL;
            }
            if (rad_op_reads(b, op_couple[g.max_spec - 1], &hidden, 1) < 0) return RAD_E_INVAL;
        }
        RadDrafterDecl dd{};
        dd.name = "mtp";
        dd.kind = RAD_DRAFT_SERIAL;
        dd.depth = (int)g.max_spec;
        dd.proposal = w.coupled ? didx : 0;
        dd.proposal_pitch = w.coupled ? kCoupleR : 0;
        dd.mask_token = -1;
        return rad_declare_drafter(b, &dd);
    }

    /* The rows a pass runs its MoE and head on: the proposal rows of a history pass, every row of
     * a draft round. */
    static int64_t head_rows(const RadBatch* batch) {
        return batch->draft_pass < 0 ? batch->n_draft_out : batch->n_tok;
    }

    void step_inputs(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (batch->draft_pass < 0 && batch->n_out > 0)
            RAD_ISSUE_N(c, op_prev, batch->n_out, RAD_B(w.final_hidden),
                        praw(batch->out_ids, RAD_I32, batch->n_out), brows(hidden, batch->n_out));
        RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                    brows(embedding, T));
        images.step(c, batch, T, E);
        if (op_eh_ar_fused && T <= eh_ar_max_rows) {
            RAD_ISSUE_N(c, op_eh_ar_fused, T, brows(embedding, T), brows(hidden, T),
                        RAD_W(en), RAD_W(hn), brows(eh_act.q8, T), brows(eh_act.s8, T));
        } else {
            if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * E, brows(embedding, T), RAD_NONE);
            if (op_eh_fused) {
                RAD_ISSUE_N(c, op_eh_fused, T, brows(embedding, T), brows(hidden, T),
                            RAD_W(en), RAD_W(hn), brows(eh_act.q8, T), brows(eh_act.s8, T));
            } else {
                RAD_ISSUE_N(c, op_en, T, brows(embedding, T), RAD_W(en), bcol(concat, 0, E, T));
                RAD_ISSUE_N(c, op_hn, T, brows(hidden, T), RAD_W(hn), bcol(concat, E, E, T));
                if (op_eh_q)
                    RAD_ISSUE_N(c, op_eh_q, T, brows(concat, T), brows(eh_act.q8, T), brows(eh_act.s8, T));
            }
        }
        eh_lin.step(c, eh_act, x0, T);
        if (op_x0_ar_fused && T <= x0_ar_max_rows) {
            RAD_ISSUE_N(c, op_x0_ar_fused, T, brows(x0, T), RAD_W(an),
                        brows(w.act.q8, T), brows(w.act.s8, T),
                        w.act.x ? brows(w.act.x, T) : RAD_NONE);
        } else {
            if (op_x0_ar) RAD_ISSUE_N(c, op_x0_ar, T * E, brows(x0, T), RAD_NONE);
            attn_nq.step(c, T, an, x0, w.act);
        }
    }
    void step_join(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        const int64_t L = head_rows(batch);
        const rad_op join_op = op_join_ar_fused ? op_join_ar_fused : op_join_fused;
        if (join_op) {
            const RadOperand ids = (batch->draft_pass < 0)
                ? praw(batch->draft_out_ids, RAD_I32, L) : RAD_NONE;
            RAD_ISSUE_N(c, join_op, L, brows(x0, T), brows(w.branch, T), ids,
                        RAD_W(fn), RAD_W(sn), brows(r1, L),
                        brows(w.act.q8, L), brows(w.act.s8, L),
                        (need_ffn_x && w.act.x) ? brows(w.act.x, L) : RAD_NONE,
                        brows(w.route.q8, L), brows(w.route.s8, L), brows(w.route.x, L));
            return;
        }
        if (batch->draft_pass < 0) {
            const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, L);
            RAD_ISSUE_N(c, op_sel_x, L, RAD_B(x0), ids, brows(tmp, L));
            RAD_ISSUE_N(c, op_sel_b, L, RAD_B(w.branch), ids, brows(r1, L));
            RAD_ISSUE_N(c, op_resid, L, brows(tmp, L), brows(r1, L), brows(r1, L));
            ffn_nq.step(c, L, fn, r1, w.act);
            route_nq.step(c, L, sn, tmp, w.route);
            return;
        }
        RAD_ISSUE_N(c, op_resid, L, brows(x0, L), brows(w.branch, L), brows(r1, L));
        ffn_nq.step(c, L, fn, r1, w.act);
        route_nq.step(c, L, sn, x0, w.route);
    }
    /* History-pass join when SDSA already pruned its output down to L rows in w.branch[0..L-1]. */
    void step_join_pruned(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        const int64_t L = head_rows(batch);
        const rad_op join_op = op_join_ar_fused ? op_join_ar_fused : op_join_fused;
        const bool tail1_slice = join_op && L == 1 && batch->n_seq == 1;
        if (!tail1_slice) {
            RAD_ISSUE_N(c, op_sel_x, L, RAD_B(x0), praw(batch->draft_out_ids, RAD_I32, L),
                        brows(tmp, L));
        }
        if (join_op) {
            const RadOperand x_opd = tail1_slice ? brow_slice(x0, T - 1, 1, E) : brows(tmp, L);
            RAD_ISSUE_N(c, join_op, L, x_opd, brows(w.branch, L), RAD_NONE,
                        RAD_W(fn), RAD_W(sn), brows(r1, L),
                        brows(w.act.q8, L), brows(w.act.s8, L),
                        (need_ffn_x && w.act.x) ? brows(w.act.x, L) : RAD_NONE,
                        brows(w.route.q8, L), brows(w.route.s8, L), brows(w.route.x, L));
            return;
        }
        RAD_ISSUE_N(c, op_resid, L, brows(tmp, L), brows(w.branch, L), brows(r1, L));
        ffn_nq.step(c, L, fn, r1, w.act);
        route_nq.step(c, L, sn, tmp, w.route);
    }
    void step_head(RadCtx* c, const RadBatch* batch) const {
        const int r = batch->draft_pass;
        if (w.coupled && (r == 0 || r > g.max_spec)) {
            rad_step_fail(c, "nemochonk_ktq: MTP coupled round outside the declared draft depth");
            return;
        }
        const int64_t L = head_rows(batch);
        if (op_head_ar_fused) {
            RAD_ISSUE_N(c, op_head_ar_fused, L, brows(w.sout, L), brows(w.branch, L), brows(r1, L),
                        RAD_W(norm), brows(hidden, L), brows(dq, L), brows(ds, L), RAD_B(dsum));
        } else if (op_add_norm) {
            RAD_ISSUE_N(c, op_add_norm, L, brows(r1, L), brows(w.branch, L), RAD_W(norm),
                        brows(hidden, L));
        } else {
            RAD_ISSUE_N(c, op_final, L, brows(w.branch, L), brows(r1, L), brows(tmp, L));
            RAD_ISSUE_N(c, op_norm, L, brows(tmp, L), RAD_W(norm), brows(hidden, L));
        }
        if ((w.coupled || q2) && (L < 1 || L > g.max_seqs || batch->n_seq > g.max_seqs)) {
            rad_step_fail(c, "nemochonk_ktq: MTP draft head step exceeds max_seqs");
            return;
        }
        if (w.coupled && !batch->seq_ids) {
            rad_step_fail(c, "nemochonk_ktq: MTP coupled step requires seq_ids");
            return;
        }
        if (q2) {
            if (op_head_ar_fused) {
                RAD_ISSUE_N(c, dhead.op_dlogits, L, brows(dq, L), brows(ds, L),
                            RAD_W(dhead.w_dh), RAD_W(dhead.w_dhs), brows(dlog, L),
                            RAD_B(dsum), RAD_NONE);
            } else {
                dhead.step_logits(c, L, hidden, dq, ds, dsum, dlog);
            }
            dhead.topk.step_topk(c, L, dlog, didx, dval, dpairs);
            if (op_ids_remap) {
                const RadOperand v_in  = head_sharded ? brows(dval, L)   : RAD_NONE;
                const RadOperand p_out = head_sharded ? brows(dpairs, L) : RAD_NONE;
                RAD_ISSUE_N(c, op_ids_remap, L, RAD_W(w_draft_ids), brows(didx, L), v_in, p_out);
            }
            if (dhead.op_drerank) {
                const RadOperand p_out = head_sharded ? brows(dpairs, L) : RAD_NONE;
                RAD_ISSUE_N(c, dhead.op_drerank, L, brows(hidden, L), RAD_W(w.head),
                            brows(didx, L), brows(didx, L), brows(dval, L), p_out);
            }
            if (head_sharded) {
                RAD_ISSUE_N(c, op_dgather, L * kCoupleR * 2, brows(dpairs, L), brows(dgath, L));
                RAD_ISSUE_N(c, op_dmerge, L, brows(dgath, L), brows(didx, L), brows(dval, L));
            }
            if (w.coupled) {
                const int rd = r < 0 ? 1 : r;
                RAD_ISSUE_N(c, op_couple[rd - 1], L, brows(didx, L), brows(dval, L),
                            praw(batch->seq_ids, RAD_I32, batch->n_seq),
                            brows(couple_draws, L), RAD_B(couple_state));
            }
            return;
        }
        RAD_ISSUE_N(c, op_head, L, brows(hidden, L), RAD_W(w.head), brows(w.logits, L));
        if (w.coupled) {
            if (head_sharded) {
                RAD_ISSUE_N(c, op_dtopk, L, brows(w.logits, L), brows(didx, L), brows(dval, L),
                            brows(dpairs, L));
                RAD_ISSUE_N(c, op_dgather, L * kCoupleR * 2, brows(dpairs, L), brows(dgath, L));
                RAD_ISSUE_N(c, op_dmerge, L, brows(dgath, L), brows(didx, L), brows(dval, L));
            } else {
                RAD_ISSUE_N(c, op_dtopk, L, brows(w.logits, L), brows(didx, L), brows(dval, L),
                            RAD_NONE);
            }
            const int rd = r < 0 ? 1 : r;
            RAD_ISSUE_N(c, op_couple[rd - 1], L, brows(didx, L), brows(dval, L),
                        praw(batch->seq_ids, RAD_I32, batch->n_seq),
                        brows(couple_draws, L), RAD_B(couple_state));
        }
    }

private:
    rad_op rmsnorm(RadBuilder* b, rad_weight gain, rad_buf in, rad_buf o) const {
        return rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", E),
                                       RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(gain)),
                  { in }, { o });
    }
    rad_op add(RadBuilder* b, int64_t rows, rad_buf a, rad_buf c, rad_buf o) const {
        return rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { a, c }, { o });
    }
    rad_op select(RadBuilder* b, rad_buf src, rad_buf dst) const {
        return rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { src }, { dst });
    }
};

}  // namespace arch
}  // namespace rad
#endif
