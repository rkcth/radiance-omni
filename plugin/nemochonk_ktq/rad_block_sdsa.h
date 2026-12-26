// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for KTQ and libr4d_nemochonk.
/* rad_block_sdsa.h: NemoChonk-Nano sparse attention mixer (the `*` sublayers).
 * Runs a NoPE DSA Lightning Indexer (4 heads x 128, top-2048 per query row) and multi-query
 * attention (16 query heads, 1 replicated K/V head of dim 256, scale 1/16).
 *
 * Pipeline:
 *   in -> q|k|v LinearQ [16 x 256 | 256 | 256] -> kv_store or kv_store_fp8ds (core cache)
 *      -> layernorm (q_input_norm, eps 1e-6) -> wq_b [4 x 128] -> dsa_quant (indexer query)
 *      -> [wk; weights_proj] [128 | 4] -> layernorm (k_norm) -> dsa_quant -> dsa_index_store
 *      -> dsa_token_score -> dsa_token_select (top 2048, or dense bypass when live_cols <= 2048)
 *      -> mqa_attn_sparse -> wo LinearQ -> optional all_reduce
 *
 * Tensor parallelism splits the 16 query heads across ranks and replicates the single K/V head
 * and the indexer caches on every rank. Core KV supports BF16 (1 KiB/token) or FP8 (528 B/token). */
#ifndef RAD_BLOCK_NEMOCHONK_SDSA_H
#define RAD_BLOCK_NEMOCHONK_SDSA_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace arch {

struct Sdsa {
    static constexpr int64_t kEmbd     = 3072;
    static constexpr int64_t kHeads    = 16;
    static constexpr int64_t kHeadDim  = 256;              /* q, k and v (v_head_dim == head_dim) */
    static constexpr int64_t kQDim     = kHeads * kHeadDim; /* 4096 */
    static constexpr int64_t kIdxHeads = 4;
    static constexpr int64_t kIdxDim   = 128;
    static constexpr int64_t kIdxKW    = kIdxDim + kIdxHeads; /* merged [wk; weights_proj] rows */
    static constexpr int64_t kTopk     = 2048;
    /* Both caches page at 16 tokens. The selection is token-granular and the attention reads slots,
     * so the page only sizes the block tables (ERNIE pages its latent at 1 for KV streaming, which
     * this block does not do). */
    static constexpr int64_t kKvBlock  = 16;
    static constexpr int64_t kIdxBytes = kIdxDim + 4;      /* 128 E4M3 + one f32 scale (sec.5.2) */
    static constexpr int64_t kFp8Row   = 2 * kHeadDim + 4 * (2 * kHeadDim / 128); /* 528 (sec.5.1) */
    static constexpr double  kScale    = 0.0625;           /* head_dim ** -0.5 (sec.3) */
    static constexpr double  kIdxEps   = 1e-6;             /* indexer_norm_eps, both LayerNorms */
    /* The score plane's budget: rows of max_ctx f32 scores, the step scored in slices of that many
     * rows when it is taller (ERNIE's rule). */
    static constexpr int64_t kScoreMaxBytes   = 256LL << 20;
    static constexpr int64_t kScoreL3Bytes    = 64LL << 20;
    static constexpr int64_t kScoreSliceAlign = 64;
    static constexpr int64_t kScoreShortCols  = 16384;
    static constexpr int64_t kScoreMedCols    = 65536;

    struct Config {
        /* The 528-byte FP8 core row (sec.5.1) instead of bf16 [K | V]. */
        bool fp8_kv = false;
        /* Issue the all-reduce of wo's output here (world > 1). Off when the caller folds the
         * reduction into its residual update. */
        bool reduce_out = true;
        /* Declare multi-sequence MTP history-pruning scratch and ops (MTP SDSA only). */
        bool prune_history = false;
    };

    /* Scratch shared by the eight layers (declare_wire once, then each layer's declare). */
    struct Wire {
        ActQ    in{};        /* [T, 3072]  attention_norm output; the caller declares and writes
                                it, and must write its bf16 plane (the indexer reads it) */
        rad_buf out = 0;     /* [T, 3072]  wo output (reduced when Config::reduce_out) */
        rad_buf qkv = 0;     /* [T, local_q + 512] */
        ActQ    qin{};       /* [T, 3072]  q_input_norm output */
        rad_buf iq = 0;      /* [T, 512]   indexer query, bf16 */
        rad_buf iqq = 0, iqs = 0;   /* [T * 4, 128] E4M3, [T * 4, 1] f32 */
        rad_buf kw = 0;      /* [T, 132]   [indexer key | head weights], bf16 */
        rad_buf ik = 0;      /* [T, 128]   k_norm output, bf16 */
        rad_buf ikq = 0, iks = 0;   /* [T, 128] E4M3, [T, 1] f32 */
        rad_buf gate = 0;    /* [T, 4]     head weights, f32 */
        rad_buf slots = 0;   /* [T, 2048]  selected core-cache slots, -1 padded */
        rad_buf length = 0;  /* [T] */
        rad_buf cu_step = 0, cu_part = 0;   /* the sliced scoring's shifted cu_seqlens */
        ActQ    attn{};      /* [T, local_q] attention output */
        /* Optional TP2 query-row sharding scratch ([ceil(T/2), 4096], shared across SDSA layers). */
        rad_buf q_sh = 0, o_sh_x = 0, o_sh_q8 = 0, o_sh_s8 = 0;
    };

    struct Caches {
        rad_kvgroup core = 0, index = 0;
    };

    Geom    g{};
    Wire    w{};
    Caches  caches{};
    Config  cfg{};
    int     layer = 0;
    int64_t local_q = kQDim;
    int64_t score_cols = 0, score_rows = 0;
    int64_t score_cols_s = 0, score_rows_s = 0;
    int64_t score_cols_m = 0, score_rows_m = 0;
    bool    multi_chunk = false;

    LinearQ    qkv{}, idx_wq_b{}, idx_wkw{}, wo{};
    QuantAct   qin_quant{}, attn_quant{};
    rad_weight w_qn_w = 0, w_qn_b = 0, w_kn_w = 0, w_kn_b = 0;
    rad_buf    scores_s = 0, scores_m = 0, scores_l = 0;
    rad_buf    pos_pruned = 0, q_pruned = 0, kw_pruned = 0;
    rad_op op_kv_store = 0, op_qnorm = 0, op_qnorm_hq = 0, op_iqq = 0;
    rad_op op_knorm = 0, op_ikq = 0, op_idx_store = 0, op_idx_k_store = 0, op_dense_slots = 0;
    rad_op op_dense_prep = 0;
    rad_op op_gate = 0, op_score = 0, op_select = 0, op_attn = 0, op_attn_oq = 0, op_attn_pf = 0,
           op_attn_pf_oq = 0, op_q_exch = 0, op_attn_sh_oq = 0, op_o_exch = 0, op_ar = 0;
    int64_t attn_oq_max_rows = 0;
    rad_op op_score_s = 0, op_select_s = 0, op_score_m = 0, op_select_m = 0;
    rad_op op_cu_fill = 0, op_cu_fill_s = 0, op_cu_fill_m = 0, op_cu_add0 = 0, op_cu_add = 0;
    rad_op op_cu_iota = 0, op_pos_sub = 0, op_sel_in = 0, op_sel_kw = 0, op_sel_q = 0;

    static int64_t score_l3_bytes() {
        if (const char* e = std::getenv("RADIANCE_NEMO_SDSA_L3_MB")) {
            const long long mb = std::atoll(e);
            if (mb >= 0 && mb <= 256) return (int64_t)mb << 20;
        }
        return kScoreL3Bytes;
    }

    static bool want_sdsa_dense_bypass() {
        const char* e = std::getenv("RADIANCE_NEMO_SDSA_DENSE_BYPASS");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_sdsa_fused() {
        const char* e = std::getenv("RADIANCE_NEMO_SDSA_FUSED");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_sdsa_dense_prep() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_SDSA_PREP");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_sdsa_fused_oq() {
        const char* e = std::getenv("RADIANCE_NEMO_SDSA_FUSED_OQ");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_sdsa_stock_pf() {
        const char* e = std::getenv("RADIANCE_NEMO_SDSA_STOCK_PF");
        return !(e && e[0] == '0' && !e[1]);
    }
    static int64_t sdsa_row_shard_min_tok() {
        if (const char* e = std::getenv("RADIANCE_NEMO_SDSA_ROW_SHARD")) {
            if (e[0] == '0' && !e[1]) return 0;
            const long long v = std::atoll(e);
            if (v >= 2) return (int64_t)v;
        }
        return 512;
    }

    static int64_t plane_rows_for(int64_t c) {
        return std::max<int64_t>(1, kScoreMaxBytes / std::max<int64_t>(1, c * (int64_t)sizeof(float)));
    }
    static int64_t plane_rows(const Geom& g) {
        const int64_t c = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        return plane_rows_for(c);
    }
    static void score_bounds(const Geom& g, int64_t* cols, int64_t* rows) {
        *cols = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        *rows = std::min<int64_t>(g.max_tok, plane_rows(g));
    }
    static bool fp8_kv_default(const Geom& g) {
        return g.kv_dtype && (!std::strcmp(g.kv_dtype, "fp8_e4m3") || !std::strcmp(g.kv_dtype, "fp8_ds"));
    }

    /* An activation the trunk's linears read: its bf16 plane, and the trunk's codes unless the
     * linears are bf16 (ActQ::declare_trunk: an IQ8R trunk's rotated int8 pair, or a block-FP8
     * one's ue8m0 E4M3 pair). */
    static int declare_act(RadBuilder* b, Names& nm, const Geom& g, ActQ* a, const char* name,
                           int64_t n) {
        a->x = decl_b(b, nm.f("%s", name), RAD_BF16, { g.max_tok, n });
        if (!a->x) return RAD_E_INVAL;
        return g.w_bf16 ? RAD_OK : a->declare_trunk(b, nm, g, name, n);
    }

    /* The shared scratch. `w->in` and `w->out` are the caller's and must be set first. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w) {
        if (!b || !w || g.n_embd != kEmbd || g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 ||
            g.world < 1 || kHeads % g.world)
            return RAD_E_INVAL;
        if (!w->in.x || !w->out) return RAD_E_INVAL;
        const int64_t T = g.max_tok, lq = kQDim / g.world;
        w->qkv    = decl_b(b, nm.f("sdsa.qkv"), RAD_BF16, { T, lq + 2 * kHeadDim });
        RAD_ARCH_TRY(declare_act(b, nm, g, &w->qin, "sdsa.qin", kEmbd));
        w->iq     = decl_b(b, nm.f("sdsa.iq"), RAD_BF16, { T, kIdxHeads * kIdxDim });
        w->iqq    = decl_b(b, nm.f("sdsa.iqq"), RAD_F8E4M3, { T * kIdxHeads, kIdxDim });
        w->iqs    = decl_b(b, nm.f("sdsa.iqs"), RAD_F32, { T * kIdxHeads, 1 });
        w->kw     = decl_b(b, nm.f("sdsa.kw"), RAD_BF16, { T, kIdxKW });
        w->ik     = decl_b(b, nm.f("sdsa.ik"), RAD_BF16, { T, kIdxDim });
        w->ikq    = decl_b(b, nm.f("sdsa.ikq"), RAD_F8E4M3, { T, kIdxDim });
        w->iks    = decl_b(b, nm.f("sdsa.iks"), RAD_F32, { T, 1 });
        w->gate   = decl_b(b, nm.f("sdsa.gate"), RAD_F32, { T, kIdxHeads });
        w->slots  = decl_b(b, nm.f("sdsa.slots"), RAD_I32, { T, kTopk });
        w->length = decl_b(b, nm.f("sdsa.length"), RAD_I32, { T });
        /* Declared at every max_tok when there are several sequences, so the graph does not depend
         * on the arena level; only a step taller than the score plane issues them (step). */
        if (g.max_seqs > 1) {
            w->cu_step = decl_b(b, nm.f("sdsa.cu_step"), RAD_I32, { 1 });
            w->cu_part = decl_b(b, nm.f("sdsa.cu_part"), RAD_I32, { g.max_seqs + 1 });
            if (!w->cu_step || !w->cu_part) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(declare_act(b, nm, g, &w->attn, "sdsa.attn", lq));
        w->q_sh = w->o_sh_x = w->o_sh_q8 = w->o_sh_s8 = 0;
        if (g.world == 2 && T >= 2 && sdsa_row_shard_min_tok() > 0 &&
            w->attn.q8_fed && w->attn.q8_rot && w->attn.q8 && w->attn.s8 &&
            (w->attn.g8 == 128 || w->attn.g8 == 256) &&
            rad_op_declared(b, "sdsa_tp2_q_exchange") &&
            rad_op_declared(b, "sdsa_tp2_o_exchange_i8g")) {
            const int64_t half_T = (T + 1) / 2;
            w->q_sh    = decl_b(b, nm.f("sdsa.q_sh"), RAD_BF16, { half_T, kQDim });
            w->o_sh_x  = decl_b(b, nm.f("sdsa.o_sh_x"), RAD_BF16, { half_T, kQDim });
            w->o_sh_q8 = decl_b(b, nm.f("sdsa.o_sh_q8"), RAD_I8, { half_T, kQDim });
            w->o_sh_s8 = decl_b(b, nm.f("sdsa.o_sh_s8"), RAD_F32, { half_T, kQDim / w->attn.g8 });
            if (!w->q_sh || !w->o_sh_x || !w->o_sh_q8 || !w->o_sh_s8) return RAD_E_INVAL;
        }
        if (!w->qkv || !w->iq || !w->iqq || !w->iqs || !w->kw || !w->ik || !w->ikq || !w->iks ||
            !w->gate || !w->slots || !w->length)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    /* One `*` layer. `l` names the declared weights (blk.<l>.*), binds the caches and groups the
     * weights; `ckpt` is the checkpoint's prefix for this sublayer ("layers.5.attention"). The
     * caches are shared by every `*` layer: pass the same Caches to each, empty before the first. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt, Caches* out_caches, const Config& config) {
        g = geom;
        w = wire;
        layer = l;
        cfg = config;
        if (!b || !ckpt || !out_caches || g.n_embd != kEmbd || g.max_tok < 1 || g.max_ctx < 1 ||
            g.max_seqs < 1)
            return RAD_E_INVAL;
        if (kHeads % g.world || g.attn_world != g.world || g.attn_zero) {
            fprintf(stderr, "radiance: mistrallarge5's sparse attention splits its 16 query heads "
                            "evenly and replicates its one K/V head; world_size %d (attention "
                            "world %d) does not divide 16\n", g.world, g.attn_world);
            return RAD_E_UNSUPPORTED;
        }
        if (!w.in.x || !w.out || !w.qkv || !w.qin.x || !w.iq || !w.iqq || !w.iqs || !w.kw ||
            !w.ik || !w.ikq || !w.iks || !w.gate || !w.slots || !w.length ||
            !w.attn.x)
            return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        const auto wg = grp_layer(l);
        local_q = kQDim / g.world;
        score_bounds(g, &score_cols, &score_rows);
        multi_chunk = g.max_seqs > 1;
        if (multi_chunk && (!w.cu_step || !w.cu_part)) return RAD_E_INVAL;
        const bool rep = g.world > 1;
        const bool prune = cfg.prune_history && multi_chunk;
        pos_pruned = q_pruned = kw_pruned = 0;
        op_cu_iota = op_pos_sub = op_sel_in = op_sel_kw = op_sel_q = 0;
        if (prune) {
            pos_pruned = decl_b(b, nm.f("blk.%d.sdsa.pos_pruned", l), RAD_I32, { g.max_seqs });
            q_pruned   = decl_b(b, nm.f("blk.%d.sdsa.q_pruned", l), RAD_BF16,
                                { g.max_seqs, local_q });
            kw_pruned  = decl_b(b, nm.f("blk.%d.sdsa.kw_pruned", l), RAD_BF16,
                                { g.max_seqs, kIdxHeads });
            if (!pos_pruned || !q_pruned || !kw_pruned) return RAD_E_INVAL;
        }

        /* 1. q | k | v. A rank owns its query heads and the whole K and V head: a span per row part
         * (AttnQ's replicated-KV form). Pass bare stems to LinearQ::declare so `nm` prefixes the
         * scope (e.g. "mtp.") exactly once. */
        char qkv_stem[64], wqb_stem[64], wkw_stem[64], wo_stem[64];
        std::snprintf(qkv_stem, sizeof qkv_stem, "blk.%d.attn_qkv", l);
        std::snprintf(wqb_stem, sizeof wqb_stem, "blk.%d.attn_idx_wq_b", l);
        std::snprintf(wkw_stem, sizeof wkw_stem, "blk.%d.attn_idx_wkw", l);
        std::snprintf(wo_stem,  sizeof wo_stem,  "blk.%d.attn_output", l);
        RAD_ARCH_TRY(qkv.declare(b, nm, g, qkv_stem, local_q + 2 * kHeadDim,
                                 kEmbd, RAD_SHARD_ROW, wg,
                                 { nm.ckpt("%s.wq.weight", ckpt), nm.ckpt("%s.wk.weight", ckpt),
                                   nm.ckpt("%s.wv.weight", ckpt) },
                                 w.in, w.qkv, 0, { local_q, kHeadDim, kHeadDim }));
        if (g.world > 1) {
            const int64_t lo[3] = { (int64_t)g.rank * local_q, 0, 0 };
            const int64_t hi[3] = { lo[0] + local_q, kHeadDim, kHeadDim };
            const int64_t tot[3] = { kQDim, kHeadDim, kHeadDim };
            RAD_ARCH_TRY(qkv.span_parts(b, lo, hi, tot, 3));
        }

        /* 2. The core cache: declared by the first layer, the store declared right after it so it
         * is the group's block-size consumer (rad_builder.h). */
        const bool fresh_core = !out_caches->core;
        if (fresh_core) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.n_head_kv = 1;
            if (cfg.fp8_kv) {
                d.dtype = RAD_U8;
                d.head_dim = kFp8Row / 2;      /* 528 B row = 2 * 264 U8 */
            } else {
                d.dtype = RAD_BF16;
                d.head_dim = kHeadDim;         /* [K | V], 2 * 256 bf16 */
            }
            out_caches->core = rad_decl_kv_group(b, nm.f("kv_sdsa_core"), &d);
            if (!out_caches->core) return RAD_E_INVAL;
            if (rep) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->core));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->core));
        op_kv_store = cfg.fp8_kv
            ? rw(b, RAD_OP(b, "kv_store_fp8ds",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim),
                                      RAD_INT("block_size", kKvBlock)),
                           RAD_NOWEIGHTS),
                 { w.qkv }, {})
            : rw(b, RAD_OP(b, "kv_store",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim),
                                      RAD_INT("n_head_kv", 1), RAD_INT("block_size", kKvBlock),
                                      RAD_STR("kv_dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { w.qkv }, {});
        if (!op_kv_store || rad_kv_block_size(b, out_caches->core) != kKvBlock) return RAD_E_INVAL;

        /* 3. Indexer query: LayerNorm(x; q_input_norm) -> wq_b -> FP8 per (token, head). */
        const char* qnw = nm.f("blk.%d.attn_idx_qnorm.weight", l);
        const char* qnb = nm.f("blk.%d.attn_idx_qnorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, qnw, nm.ckpt("%s.indexer.q_input_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, qnb, nm.ckpt("%s.indexer.q_input_norm.bias", ckpt)));
        w_qn_w = decl_w(b, qnw, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_qn_b = decl_w(b, qnb, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_qn_w || !w_qn_b) return RAD_E_INVAL;
        if (prune) {
            op_sel_in = rw(b, RAD_OP(b, "gather_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n", kEmbd),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { w.in.x }, { w.out });
            if (!op_sel_in) return RAD_E_INVAL;
        }
        op_qnorm = rw(b, RAD_OP(b, "layernorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                                           RAD_F64("eps", kIdxEps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_qn_w, w_qn_b)),
                      { w.in.x }, { w.qin.x });
        if (!op_qnorm) return RAD_E_INVAL;
        if (prune) RAD_ARCH_TRY(rad_op_reads(b, op_qnorm, RAD_BUFS(w.out)));
        if (w.qin.cq()) RAD_ARCH_TRY(qin_quant.declare(b, g, w.qin, kEmbd));
        RAD_ARCH_TRY(idx_wq_b.declare(b, nm, g, wqb_stem,
                                      kIdxHeads * kIdxDim, kEmbd, RAD_SHARD_NONE, wg,
                                      { nm.ckpt("%s.indexer.wq_b.weight", ckpt) }, w.qin, w.iq));
        op_qnorm_hq = 0;
        if (want_sdsa_fused() && idx_wq_b.i8 && idx_wq_b.i8_rot && !idx_wq_b.reads_x &&
            w.qin.q8_fed && w.qin.q8_rot && w.qin.q8 && w.qin.s8 &&
            (w.qin.g8 == 128 || w.qin.g8 == 256) &&
            rad_op_declared(b, "layernorm_had_quant_i8g")) {
            op_qnorm_hq = rw(b, RAD_OP(b, "layernorm_had_quant_i8g",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                                                  RAD_INT("group", w.qin.g8),
                                                  RAD_F64("eps", kIdxEps),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(w_qn_w, w_qn_b)),
                             { w.in.x }, { w.qin.q8, w.qin.s8 });
            if (!op_qnorm_hq) return RAD_E_INVAL;
            if (prune) RAD_ARCH_TRY(rad_op_reads(b, op_qnorm_hq, RAD_BUFS(w.out)));
        }
        op_iqq = rw(b, RAD_OP(b, "dsa_quant",
                              RAD_PARAMS(RAD_RANGE("M", 1, T * kIdxHeads), RAD_INT("n", kIdxDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.iq }, { w.iqq, w.iqs });
        if (!op_iqq) return RAD_E_INVAL;

        /* 4. Indexer key and head weights: one bf16 GEMM of x by [wk; weights_proj] (no qscale
         * in the checkpoint; sec.2), k_norm, FP8 per token, into the index cache. */
        Geom bg = g;
        bg.w_bf16 = true;
        RAD_ARCH_TRY(idx_wkw.declare(b, nm, bg, wkw_stem, kIdxKW, kEmbd,
                                     RAD_SHARD_NONE, wg,
                                     { nm.ckpt("%s.indexer.wk.weight", ckpt),
                                       nm.ckpt("%s.indexer.weights_proj.weight", ckpt) },
                                     w.in, w.kw, 0, { kIdxDim, kIdxHeads }));
        const char* knw = nm.f("blk.%d.attn_idx_knorm.weight", l);
        const char* knb = nm.f("blk.%d.attn_idx_knorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, knw, nm.ckpt("%s.indexer.k_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, knb, nm.ckpt("%s.indexer.k_norm.bias", ckpt)));
        w_kn_w = decl_w(b, knw, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_kn_b = decl_w(b, knb, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_kn_w || !w_kn_b) return RAD_E_INVAL;
        op_knorm = rw(b, RAD_OP(b, "layernorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                           RAD_F64("eps", kIdxEps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_kn_w, w_kn_b)),
                      { w.kw }, { w.ik });
        op_ikq = rw(b, RAD_OP(b, "dsa_quant",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.ik }, { w.ikq, w.iks });
        if (!op_knorm || !op_ikq) return RAD_E_INVAL;

        if (!out_caches->index) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = RAD_U8;
            d.n_head_kv = 1;
            d.head_dim = kIdxBytes / 2;        /* 132 B row = 2 * 66 U8 */
            out_caches->index = rad_decl_kv_group(b, nm.f("kv_sdsa_index"), &d);
            if (!out_caches->index) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->index));
            if (rep) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->index));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->index));
        op_idx_store = rw(b, RAD_OP(b, "dsa_index_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                               RAD_INT("block_size", kKvBlock)),
                                    RAD_NOWEIGHTS),
                          { w.ikq, w.iks }, {});
        if (!op_idx_store || rad_kv_block_size(b, out_caches->index) != kKvBlock)
            return RAD_E_INVAL;
        op_idx_k_store = 0;
        if (want_sdsa_fused() && rad_op_declared(b, "sdsa_idx_k_store_gate")) {
            op_idx_k_store = rw(b, RAD_OP(b, "sdsa_idx_k_store_gate",
                                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                                     RAD_INT("heads", kIdxHeads),
                                                     RAD_INT("block_size", kKvBlock),
                                                     RAD_F64("eps", kIdxEps),
                                                     RAD_STR("dtype", "bf16")),
                                          RAD_WEIGHTS(w_kn_w, w_kn_b)),
                                { w.kw }, { w.gate });
            if (!op_idx_k_store) return RAD_E_INVAL;
        }
        if (prune) {
            op_sel_kw = rw(b, RAD_OP(b, "gather_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                RAD_INT("n", kIdxHeads), RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { w.kw }, { kw_pruned });
            if (!op_sel_kw) return RAD_E_INVAL;
        }
        op_gate = cast_op(b, T, kIdxHeads, "bf16", "f32", w.kw, w.gate);
        if (!op_gate) return RAD_E_INVAL;
        if (prune) RAD_ARCH_TRY(rad_op_reads(b, op_gate, RAD_BUFS(kw_pruned)));

        if (multi_chunk) {
            op_cu_add0 = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                 RAD_STR("dtype", "i32")),
                                      RAD_NOWEIGHTS),
                            { w.cu_step }, { w.cu_part });
            op_cu_add = rw(b, RAD_OP(b, "add",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                RAD_STR("dtype", "i32")),
                                     RAD_NOWEIGHTS),
                           { w.cu_part, w.cu_step }, { w.cu_part });
            if (!op_cu_add0 || !op_cu_add) return RAD_E_INVAL;
            if (prune) {
                op_cu_iota = rw(b, RAD_OP(b, "iota",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1),
                                                     RAD_INT("start", 0), RAD_INT("step", 1)),
                                          RAD_NOWEIGHTS),
                                {}, { w.cu_part });
                op_pos_sub = rw(b, RAD_OP(b, "sub_i32",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs)),
                                          RAD_NOWEIGHTS),
                                { w.cu_part }, { pos_pruned });
                if (!op_cu_iota || !op_pos_sub) return RAD_E_INVAL;
            }
        }
        op_dense_slots = 0;
        if (want_sdsa_dense_bypass() && rad_op_declared(b, "sdsa_dense_slots")) {
            op_dense_slots = rw(b, RAD_OP(b, "sdsa_dense_slots",
                                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("topk", kTopk),
                                                     RAD_INT("block_size", kKvBlock),
                                                     RAD_INT("seqs", g.max_seqs)),
                                          RAD_NOWEIGHTS),
                                {}, { w.slots, w.length });
            if (!op_dense_slots) return RAD_E_INVAL;
            if (prune)
                RAD_ARCH_TRY(rad_op_reads(b, op_dense_slots, RAD_BUFS(w.cu_part, pos_pruned)));
        }
        op_dense_prep = 0;
        if (want_sdsa_dense_prep() && want_sdsa_dense_bypass() && cfg.fp8_kv &&
            idx_wkw.bf16 && idx_wkw.w && rad_op_declared(b, "sdsa_dense_prep")) {
            const int64_t max_dp = T < 64 ? T : 64;
            op_dense_prep = rw(b, RAD_OP(b, "sdsa_dense_prep",
                                         RAD_PARAMS(RAD_RANGE("M", 1, max_dp),
                                                    RAD_INT("head_dim", kHeadDim),
                                                    RAD_INT("idx_n", kIdxDim),
                                                    RAD_INT("idx_k", kEmbd),
                                                    RAD_INT("topk", kTopk),
                                                    RAD_INT("block_size", kKvBlock),
                                                    RAD_INT("seqs", g.max_seqs),
                                                    RAD_F64("eps", kIdxEps),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_WEIGHTS(idx_wkw.w, w_kn_w, w_kn_b)),
                               { w.qkv, w.in.x }, { w.kw, w.slots, w.length });
            if (!op_dense_prep) return RAD_E_INVAL;
        }

        /* 5. Score and select (sec.4.3-4.4): per-layer disjoint score planes (short <= 16K,
         * med <= 64K, long <= max_ctx) share one 256 MiB arena region with zero extra VRAM while
         * avoiding 40+ tiny row slices during <= 64K prefill. */
        auto decl_score_tier = [&](const char* tag, int64_t cols, int64_t buf_rows,
                                   int64_t step_rows, rad_buf& buf, rad_op& osc, rad_op& osel,
                                   rad_op& ocu) -> int {
            buf = decl_b(b, nm.f("blk.%d.sdsa.scores_%s", l, tag), RAD_F32, { buf_rows, cols });
            if (!buf) return RAD_E_INVAL;
            if (multi_chunk) {
                ocu = rw(b, RAD_OP(b, "fill",
                                   RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                              RAD_STR("dtype", "i32"),
                                              RAD_F64("value", -(double)step_rows)),
                                   RAD_NOWEIGHTS),
                         {}, { w.cu_step });
                if (!ocu) return RAD_E_INVAL;
            }
            osc = rw(b, RAD_OP(b, "dsa_token_score",
                               RAD_PARAMS(RAD_RANGE("M", 1, buf_rows), RAD_INT("n", kIdxDim),
                                          RAD_INT("heads", kIdxHeads), RAD_INT("window", 0),
                                          RAD_INT("block_size", kKvBlock),
                                          RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "fp8_e4m3")),
                               RAD_NOWEIGHTS),
                     { w.iqq, w.iqs, w.gate }, { buf });
            osel = rw(b, RAD_OP(b, "dsa_token_select",
                                RAD_PARAMS(RAD_RANGE("M", 1, buf_rows), RAD_INT("topk", kTopk),
                                           RAD_INT("window", 0), RAD_INT("block_size", kKvBlock),
                                           RAD_INT("seqs", g.max_seqs)),
                                RAD_NOWEIGHTS),
                      { buf }, { w.slots, w.length });
            if (!osc || !osel) return RAD_E_INVAL;
            if (multi_chunk) {
                RAD_ARCH_TRY(rad_op_reads(b, osc, RAD_BUFS(w.cu_part)));
                RAD_ARCH_TRY(rad_op_reads(b, osel, RAD_BUFS(w.cu_part)));
            }
            if (prune) {
                RAD_ARCH_TRY(rad_op_reads(b, osc, RAD_BUFS(pos_pruned)));
                RAD_ARCH_TRY(rad_op_reads(b, osel, RAD_BUFS(pos_pruned)));
            }
            return RAD_OK;
        };
        score_cols_s = score_rows_s = score_cols_m = score_rows_m = 0;
        scores_s = scores_m = scores_l = 0;
        op_score_s = op_select_s = op_cu_fill_s = 0;
        op_score_m = op_select_m = op_cu_fill_m = 0;
        if (score_cols > kScoreShortCols) {
            score_cols_s = kScoreShortCols;
            const int64_t cap_s = plane_rows_for(score_cols_s);
            score_rows_s = std::min<int64_t>(T, cap_s);
            RAD_ARCH_TRY(decl_score_tier("s", score_cols_s, score_rows_s, cap_s, scores_s,
                                         op_score_s, op_select_s, op_cu_fill_s));
        }
        if (score_cols > kScoreMedCols) {
            score_cols_m = kScoreMedCols;
            const int64_t cap_m = plane_rows_for(score_cols_m);
            score_rows_m = std::min<int64_t>(T, cap_m);
            RAD_ARCH_TRY(decl_score_tier("m", score_cols_m, score_rows_m, cap_m, scores_m,
                                         op_score_m, op_select_m, op_cu_fill_m));
        }
        RAD_ARCH_TRY(decl_score_tier("l", score_cols, score_rows, plane_rows(g), scores_l,
                                     op_score, op_select, op_cu_fill));

        /* 6. The attention over the selected slots (sec.3), then wo. The query heads are this rank's
         * columns of qkv, read in place. */
        if (prune) {
            op_sel_q = rw(b, RAD_OP(b, "gather_rows",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n", local_q),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                          { w.qkv }, { q_pruned });
            if (!op_sel_q) return RAD_E_INVAL;
        }
        const char* attn_kv_dt = cfg.fp8_kv ? "fp8_ds" : "bf16";
        op_attn = rw(b, RAD_OP(b, "mqa_attn_sparse",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", kHeads / g.world),
                                          RAD_INT("head_dim", kHeadDim),
                                          RAD_INT("block_size", kKvBlock), RAD_F64("scale", kScale),
                                          RAD_STR("dtype", "bf16"),
                                          RAD_STR("kv_dtype", attn_kv_dt)),
                               RAD_NOWEIGHTS),
                     { w.qkv, w.slots, w.length }, { w.attn.x });
        if (!op_attn) return RAD_E_INVAL;
        if (prune) RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(q_pruned)));
        /* Optional stock v2.11.0 fused o_q/o_scale epilogue for decode (M <= 64, default ON when
         * resolved; disable with RADIANCE_NEMO_SDSA_FUSED_OQ=0). */
        op_attn_oq = 0;
        op_attn_pf = 0;
        op_attn_pf_oq = 0;
        op_q_exch = 0;
        op_attn_sh_oq = 0;
        op_o_exch = 0;
        attn_oq_max_rows = 0;
        const bool can_oq = want_sdsa_fused_oq() && w.attn.q8_fed && w.attn.q8_rot &&
                            w.attn.q8 && w.attn.s8 &&
                            (w.attn.g8 == 128 || w.attn.g8 == 256) &&
                            (kHeadDim % w.attn.g8 == 0) &&
                            rad_op_declared(b, "mqa_attn_sparse");
        if (can_oq) {
            const int64_t decode_max = std::min<int64_t>(T, 64);
            const rad_op hoq = RAD_OP_OPT(b, "mqa_attn_sparse",
                                          RAD_PARAMS(RAD_RANGE("M", 1, decode_max),
                                                     RAD_INT("heads", kHeads / g.world),
                                                     RAD_INT("head_dim", kHeadDim),
                                                     RAD_INT("block_size", kKvBlock),
                                                     RAD_F64("scale", kScale),
                                                     RAD_STR("dtype", "bf16"),
                                                     RAD_STR("kv_dtype", attn_kv_dt)),
                                          RAD_NOWEIGHTS);
            if (hoq && rad_op_resolved(b, hoq)) {
                op_attn_oq = rw(b, hoq, { w.qkv, w.slots, w.length },
                                { w.attn.x, w.attn.q8, w.attn.s8 });
            }
            if (op_attn_oq) {
                attn_oq_max_rows = decode_max;
                RAD_ARCH_TRY(rad_op_reads(b, op_attn_oq, RAD_BUFS(w.iqq, w.iqs, w.gate)));
                if (multi_chunk)
                    RAD_ARCH_TRY(rad_op_reads(b, op_attn_oq, RAD_BUFS(w.cu_step, w.cu_part)));
                if (prune)
                    RAD_ARCH_TRY(rad_op_reads(b, op_attn_oq, RAD_BUFS(q_pruned)));
            }
        }
        /* Prefill MQA with fused o_q/o_scale (stock or libr4d_nemochonk override on mqa_attn_sparse)
         * takes priority on M >= 65. Fall back to unfused nemo_mqa_attn_sparse only when fused
         * o_q/o_scale fails to resolve or RADIANCE_NEMO_SDSA_STOCK_PF=0. */
        if (want_sdsa_stock_pf() && can_oq && T >= 65) {
            const rad_op hpf = RAD_OP_OPT(b, "mqa_attn_sparse",
                                          RAD_PARAMS(RAD_RANGE("M", 65, T),
                                                     RAD_INT("heads", kHeads / g.world),
                                                     RAD_INT("head_dim", kHeadDim),
                                                     RAD_INT("block_size", kKvBlock),
                                                     RAD_F64("scale", kScale),
                                                     RAD_STR("dtype", "bf16"),
                                                     RAD_STR("kv_dtype", attn_kv_dt)),
                                          RAD_NOWEIGHTS);
            if (hpf && rad_op_resolved(b, hpf)) {
                op_attn_pf_oq = rw(b, hpf, { w.qkv, w.slots, w.length },
                                   { w.attn.x, w.attn.q8, w.attn.s8 });
            }
            if (op_attn_pf_oq) {
                RAD_ARCH_TRY(rad_op_reads(b, op_attn_pf_oq, RAD_BUFS(w.iqq, w.iqs, w.gate)));
                if (multi_chunk)
                    RAD_ARCH_TRY(rad_op_reads(b, op_attn_pf_oq,
                                              RAD_BUFS(w.cu_step, w.cu_part)));
            }
        }
        if (!op_attn_pf_oq && (!want_sdsa_stock_pf() || can_oq) &&
            cfg.fp8_kv && T >= 65 && rad_op_declared(b, "nemo_mqa_attn_sparse")) {
            const rad_op hnpf = RAD_OP_OPT(b, "nemo_mqa_attn_sparse",
                                           RAD_PARAMS(RAD_RANGE("M", 65, T),
                                                      RAD_INT("heads", kHeads / g.world),
                                                      RAD_INT("head_dim", kHeadDim),
                                                      RAD_INT("block_size", kKvBlock),
                                                      RAD_F64("scale", kScale),
                                                      RAD_STR("dtype", "bf16"),
                                                      RAD_STR("kv_dtype", "fp8_ds")),
                                           RAD_NOWEIGHTS);
            if (hnpf && rad_op_resolved(b, hnpf)) {
                op_attn_pf = rw(b, hnpf, { w.qkv, w.slots, w.length }, { w.attn.x });
            }
            if (op_attn_pf) {
                RAD_ARCH_TRY(rad_op_reads(b, op_attn_pf, RAD_BUFS(w.iqq, w.iqs, w.gate)));
                if (multi_chunk)
                    RAD_ARCH_TRY(rad_op_reads(b, op_attn_pf, RAD_BUFS(w.cu_step, w.cu_part)));
            }
        }
        /* Optional TP2 query-row sharding for prefill (M >= RADIANCE_NEMO_SDSA_ROW_SHARD, default
         * 512): exchanges query rows so each rank runs all 16 query heads over half the tokens,
         * halving sparse paged KV HBM reads across 16K..1M contexts. */
        if (!cfg.prune_history && g.world == 2 && can_oq && T >= 2 && sdsa_row_shard_min_tok() > 0 &&
            w.q_sh && w.o_sh_x && w.o_sh_q8 && w.o_sh_s8 &&
            rad_op_declared(b, "sdsa_tp2_q_exchange") &&
            rad_op_declared(b, "sdsa_tp2_o_exchange_i8g")) {
            const int64_t half_T = (T + 1) / 2;
            const rad_op hq = RAD_OP_OPT(b, "sdsa_tp2_q_exchange",
                                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                                    RAD_RANGE("M", 2, T),
                                                    RAD_INT("local_q", local_q),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_NOWEIGHTS);
            const rad_op ha = RAD_OP_OPT(b, "mqa_attn_sparse",
                                         RAD_PARAMS(RAD_RANGE("M", 1, half_T),
                                                    RAD_INT("heads", kHeads),
                                                    RAD_INT("head_dim", kHeadDim),
                                                    RAD_INT("block_size", kKvBlock),
                                                    RAD_F64("scale", kScale),
                                                    RAD_STR("dtype", "bf16"),
                                                    RAD_STR("kv_dtype", attn_kv_dt)),
                                         RAD_NOWEIGHTS);
            const rad_op ho = RAD_OP_OPT(b, "sdsa_tp2_o_exchange_i8g",
                                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                                    RAD_RANGE("M", 2, T),
                                                    RAD_INT("local_q", local_q),
                                                    RAD_INT("group", w.attn.g8)),
                                         RAD_NOWEIGHTS);
            if (hq && ha && ho && rad_op_resolved(b, hq) && rad_op_resolved(b, ha) &&
                rad_op_resolved(b, ho)) {
                op_q_exch = rw(b, hq, { w.qkv }, { w.q_sh });
                op_attn_sh_oq = rw(b, ha, { w.q_sh, w.slots, w.length },
                                   { w.o_sh_x, w.o_sh_q8, w.o_sh_s8 });
                op_o_exch = rw(b, ho, { w.o_sh_q8, w.o_sh_s8 }, { w.attn.q8, w.attn.s8 });
                RAD_ARCH_TRY(rad_op_reads(b, op_attn_sh_oq, RAD_BUFS(w.iqq, w.iqs, w.gate)));
                if (multi_chunk)
                    RAD_ARCH_TRY(rad_op_reads(b, op_attn_sh_oq,
                                              RAD_BUFS(w.cu_step, w.cu_part)));
            }
        }
        /* The sliced scoring loop reuses the plane; keep the query codes and weights live to it. */
        RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(w.iqq, w.iqs, w.gate)));
        if (multi_chunk) RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(w.cu_step, w.cu_part)));
        if (w.attn.cq()) RAD_ARCH_TRY(attn_quant.declare(b, g, w.attn, local_q));
        RAD_ARCH_TRY(wo.declare(b, nm, g, wo_stem, kEmbd, local_q,
                                RAD_SHARD_COL, wg, { nm.ckpt("%s.wo.weight", ckpt) }, w.attn,
                                w.out));
        if (g.world > 1 && cfg.reduce_out) {
            op_ar = decl_all_reduce(b, g, w.out);
            if (!op_ar) return RAD_E_INVAL;
        }
        caches = *out_caches;
        return RAD_OK;
    }

    void step(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping || !cb->block_table ||
            !ib->block_table || cb->block_table_pitch < 1 || ib->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch or sequence bounds");
            return;
        }
        if (cb->stream || ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: KV streaming of the sparse-attention caches is not "
                               "implemented");
            return;
        }
        if (T > score_rows && S > 1 && (!op_cu_fill || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: multi-sequence chunking exceeds declared max_seqs");
            return;
        }

        /* 1-2. q | k | v, and K, V into the core cache before anything reads it. */
        qkv.step(ctx, w.in, w.qkv, T);

        /* 3-5. Indexer key/query, score, and select.
         * When live_cols <= kTopk (context <= 2048), dsa_token_select (window=0) selects every
         * causal key 0..pos in ascending order regardless of scores. Populate kv_sdsa_index as
         * usual (so transitions past 2048 tokens are 100% lossless) and skip query/score/select. */
        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool dense_bypass = op_dense_slots &&
                                  (ib->block_table_pitch * kKvBlock <= kTopk) &&
                                  (cb->block_table_pitch * kKvBlock <= kTopk);
        const bool use_dense_prep = dense_bypass && op_dense_prep && T <= 64;
        if (use_dense_prep) {
            RAD_ISSUE_N(ctx, op_dense_prep, T,
                        bcol(w.qkv, local_q, 2 * kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer),
                        brows(w.in.x, T), RAD_W(idx_wkw.w), RAD_W(w_kn_w), RAD_W(w_kn_b),
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                        brows(w.kw, T),
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        brows(w.slots, T), brows(w.length, T));
        } else {
            RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.qkv, local_q, kHeadDim, T),
                        bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer));
            if (dense_bypass) {
                idx_wkw.step(ctx, w.in, w.kw, T);
                if (op_idx_k_store) {
                    RAD_ISSUE_N(ctx, op_idx_k_store, T, brows(w.kw, T), RAD_W(w_kn_w), RAD_W(w_kn_b),
                                praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                                RAD_NONE);
                } else {
                    RAD_ISSUE_N(ctx, op_knorm, T, bcol(w.kw, 0, kIdxDim, T), RAD_W(w_kn_w),
                                RAD_W(w_kn_b), brows(w.ik, T));
                    RAD_ISSUE_N(ctx, op_ikq, T, brows(w.ik, T), brows(w.ikq, T), brows(w.iks, T));
                    RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.ikq, T), brows(w.iks, T),
                                praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));
                }
                RAD_ISSUE_N(ctx, op_dense_slots, T,
                            praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.slots, T), brows(w.length, T));
            } else {
            /* 3. Indexer query. */
            if (op_qnorm_hq) {
                RAD_ISSUE_N(ctx, op_qnorm_hq, T, brows(w.in.x, T), RAD_W(w_qn_w), RAD_W(w_qn_b),
                            brows(w.qin.q8, T), brows(w.qin.s8, T), RAD_NONE);
            } else {
                RAD_ISSUE_N(ctx, op_qnorm, T, brows(w.in.x, T), RAD_W(w_qn_w), RAD_W(w_qn_b),
                            brows(w.qin.x, T));
                qin_quant.step(ctx, T);
            }
            idx_wq_b.step(ctx, w.qin, w.iq, T);
            RAD_ISSUE_N(ctx, op_iqq, T * kIdxHeads, brows(w.iq, T), brows(w.iqq, T * kIdxHeads),
                        brows(w.iqs, T * kIdxHeads));

            /* 4. Indexer key into its cache, and the head weights. */
            idx_wkw.step(ctx, w.in, w.kw, T);
            if (op_idx_k_store) {
                RAD_ISSUE_N(ctx, op_idx_k_store, T, brows(w.kw, T), RAD_W(w_kn_w), RAD_W(w_kn_b),
                            praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                            brows(w.gate, T));
            } else {
                RAD_ISSUE_N(ctx, op_knorm, T, bcol(w.kw, 0, kIdxDim, T), RAD_W(w_kn_w),
                            RAD_W(w_kn_b), brows(w.ik, T));
                RAD_ISSUE_N(ctx, op_ikq, T, brows(w.ik, T), brows(w.ikq, T), brows(w.iks, T));
                RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.ikq, T), brows(w.iks, T),
                            praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));
                RAD_ISSUE_N(ctx, op_gate, T, bcol(w.kw, kIdxDim, kIdxHeads, T), brows(w.gate, T));
            }

            /* 5. Score and select, picking the narrowest score plane that fits live_cols. */
            rad_buf sc_buf = scores_l;
            rad_op  sc_op  = op_score;
            rad_op  sl_op  = op_select;
            rad_op  cf_op  = op_cu_fill;
            int64_t sc_c   = score_cols;
            int64_t sc_r   = score_rows;
            if (scores_s && live_cols <= score_cols_s) {
                sc_buf = scores_s; sc_op = op_score_s; sl_op = op_select_s; cf_op = op_cu_fill_s;
                sc_c = score_cols_s; sc_r = score_rows_s;
            } else if (scores_m && live_cols <= score_cols_m) {
                sc_buf = scores_m; sc_op = op_score_m; sl_op = op_select_m; cf_op = op_cu_fill_m;
                sc_c = score_cols_m; sc_r = score_rows_m;
            }
            const int64_t l3_b = score_l3_bytes();
            if (S == 1 && l3_b > 0 && live_cols > 0) {
                const int64_t l3_floats = l3_b / (int64_t)sizeof(float);
                const int64_t l3_rows = std::max<int64_t>(
                    kScoreSliceAlign, (l3_floats / live_cols) & ~(kScoreSliceAlign - 1));
                sc_r = std::min<int64_t>(sc_r, l3_rows);
            }
            if (T > sc_r && S > 1 && (!cf_op || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
                rad_step_fail(ctx, "mistrallarge5 sdsa: multi-sequence chunking exceeds declared max_seqs");
                return;
            }
            if (T <= sc_r) {
                RAD_ISSUE_N(ctx, sc_op, T, brows(w.iqq, T * kIdxHeads), brows(w.iqs, T * kIdxHeads),
                            brows(w.gate, T), kv_cache(caches.index, layer),
                            praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            bcol_at(sc_buf, 0, sc_c, 0, live_cols, T), RAD_NONE);
                RAD_ISSUE_N(ctx, sl_op, T, bcol_at(sc_buf, 0, sc_c, 0, live_cols, T),
                            praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.slots, T),
                            brows(w.length, T));
            } else {
                if (S > 1) RAD_ISSUE_N(ctx, cf_op, 1, brows(w.cu_step, 1));
                for (int64_t r0 = 0; r0 < T; r0 += sc_r) {
                    const int64_t rn = std::min(sc_r, T - r0);
                    if (S > 1 && r0 > 0) {
                        const bool first_shift = (r0 == sc_r);
                        const RadOperand cu_src = first_shift ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                                                              : brows(w.cu_part, S + 1);
                        RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                    brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                    }
                    const RadOperand cu_opd = (S > 1 && r0 > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    RAD_ISSUE_N(ctx, sc_op, rn,
                                brow_slice(w.iqq, r0 * kIdxHeads, rn * kIdxHeads, kIdxDim),
                                brow_slice(w.iqs, r0 * kIdxHeads, rn * kIdxHeads, 1),
                                brow_slice(w.gate, r0, rn, kIdxHeads), kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn), cu_opd,
                                bcol_at(sc_buf, 0, sc_c, 0, live_cols, rn), RAD_NONE);
                    RAD_ISSUE_N(ctx, sl_op, rn, bcol_at(sc_buf, 0, sc_c, 0, live_cols, rn),
                                praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn), cu_opd,
                                brow_slice(w.slots, r0, rn, kTopk), brow_slice(w.length, r0, rn, 1));
                }
            }
            }
        }

        /* 6. Attention, wo, and the reduction. */
        const bool wo_uses_oq = wo.i8 && wo.i8_rot && !wo.reads_x;
        const int64_t sh_min = sdsa_row_shard_min_tok();
        if (wo_uses_oq && op_q_exch && op_attn_sh_oq && op_o_exch && sh_min > 0 &&
            T >= sh_min && T >= 2) {
            const int64_t mid     = T / 2;
            const int64_t r0      = (g.rank == 0) ? 0 : mid;
            const int64_t rn      = (g.rank == 0) ? mid : (T - mid);
            const int64_t sh_rows = (T + 1) / 2;
            RAD_ISSUE_N(ctx, op_q_exch, T, bcol(w.qkv, 0, local_q, T), brows(w.q_sh, sh_rows));
            RAD_ISSUE_N(ctx, op_attn_sh_oq, rn,
                        brows(w.q_sh, rn), kv_cache(caches.core, layer),
                        brow_slice(w.slots, r0, rn, kTopk), brow_slice(w.length, r0, rn, 1),
                        brows(w.o_sh_x, rn), brows(w.o_sh_q8, rn), brows(w.o_sh_s8, rn));
            RAD_ISSUE_N(ctx, op_o_exch, T,
                        brows(w.o_sh_q8, sh_rows), brows(w.o_sh_s8, sh_rows),
                        brows(w.attn.q8, T), brows(w.attn.s8, T));
        } else if (wo_uses_oq && op_attn_oq && T <= attn_oq_max_rows) {
            RAD_ISSUE_N(ctx, op_attn_oq, T,
                        bcol(w.qkv, 0, local_q, T), kv_cache(caches.core, layer),
                        brows(w.slots, T), brows(w.length, T), brows(w.attn.x, T),
                        brows(w.attn.q8, T), brows(w.attn.s8, T));
        } else if (wo_uses_oq && op_attn_pf_oq && T >= 65) {
            RAD_ISSUE_N(ctx, op_attn_pf_oq, T,
                        bcol(w.qkv, 0, local_q, T), kv_cache(caches.core, layer),
                        brows(w.slots, T), brows(w.length, T), brows(w.attn.x, T),
                        brows(w.attn.q8, T), brows(w.attn.s8, T));
        } else {
            RAD_ISSUE_N(ctx, (op_attn_pf && T >= 65) ? op_attn_pf : op_attn, T,
                        bcol(w.qkv, 0, local_q, T), kv_cache(caches.core, layer),
                        brows(w.slots, T), brows(w.length, T), brows(w.attn.x, T));
            attn_quant.step(ctx, T);
        }
        wo.step(ctx, w.attn, w.out, T);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, T * kEmbd, brows(w.out, T), RAD_NONE);
    }

    /* Cache-only pass for MTP history chunks with no proposal rows (n_draft_out == 0): populates
     * both core K/V and indexer K caches for all T tokens and skips Q-indexer, score, select,
     * attention, wo, and the output all-reduce. */
    void step_kv_only(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch");
            return;
        }
        if (cb->stream || ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: KV streaming of the sparse-attention caches is not "
                               "implemented");
            return;
        }
        qkv.step(ctx, w.in, w.qkv, T);
        RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.qkv, local_q, kHeadDim, T),
                    bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                    praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer));
        idx_wkw.step(ctx, w.in, w.kw, T);
        if (op_idx_k_store) {
            RAD_ISSUE_N(ctx, op_idx_k_store, T, brows(w.kw, T), RAD_W(w_kn_w), RAD_W(w_kn_b),
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                        RAD_NONE);
        } else {
            RAD_ISSUE_N(ctx, op_knorm, T, bcol(w.kw, 0, kIdxDim, T), RAD_W(w_kn_w),
                        RAD_W(w_kn_b), brows(w.ik, T));
            RAD_ISSUE_N(ctx, op_ikq, T, brows(w.ik, T), brows(w.ikq, T), brows(w.iks, T));
            RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.ikq, T), brows(w.iks, T),
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));
        }
    }

    /* Single-sequence MTP history pass with one proposal row at T - 1 (final prefill chunk or b=1
     * verify): populates KV and index caches for all T rows, then runs scoring, selection, sparse
     * attention, wo, and optional AR for row T - 1 alone into w.out[0]. */
    void step_history_tail1(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping || !cb->block_table ||
            !ib->block_table || cb->block_table_pitch < 1 || ib->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch or sequence bounds");
            return;
        }
        if (cb->stream || ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: KV streaming of the sparse-attention caches is not "
                               "implemented");
            return;
        }
        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool dense_bypass = op_dense_slots &&
                                  (ib->block_table_pitch * kKvBlock <= kTopk) &&
                                  (cb->block_table_pitch * kKvBlock <= kTopk);
        const bool use_dense_prep = dense_bypass && op_dense_prep && T <= 64;
        const int64_t last = T - 1;
        qkv.step(ctx, w.in, w.qkv, T);
        const RadOperand pos1 = praw(batch->positions + last, RAD_I32, 1);
        const RadOperand cu1  = praw(batch->cu_seqlens, RAD_I32, 2);
        RadOperand slots1 = brows(w.slots, 1);
        RadOperand len1   = brows(w.length, 1);
        if (use_dense_prep) {
            RAD_ISSUE_N(ctx, op_dense_prep, T,
                        bcol(w.qkv, local_q, 2 * kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer),
                        brows(w.in.x, T), RAD_W(idx_wkw.w), RAD_W(w_kn_w), RAD_W(w_kn_b),
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                        brows(w.kw, T),
                        praw2(cb->block_table, RAD_I32, 1, cb->block_table_pitch),
                        praw(batch->positions, RAD_I32, T), cu1,
                        brows(w.slots, T), brows(w.length, T));
            slots1 = brow_slice(w.slots, last, 1, kTopk);
            len1   = brow_slice(w.length, last, 1, 1);
        } else {
            RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.qkv, local_q, kHeadDim, T),
                        bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer));
            if (!dense_bypass) {
                if (op_qnorm_hq) {
                    RAD_ISSUE_N(ctx, op_qnorm_hq, 1, brow_slice(w.in.x, last, 1, kEmbd),
                                RAD_W(w_qn_w), RAD_W(w_qn_b),
                                brows(w.qin.q8, 1), brows(w.qin.s8, 1), RAD_NONE);
                } else {
                    RAD_ISSUE_N(ctx, op_qnorm, 1, brow_slice(w.in.x, last, 1, kEmbd), RAD_W(w_qn_w),
                                RAD_W(w_qn_b), brows(w.qin.x, 1));
                    qin_quant.step(ctx, 1);
                }
                idx_wq_b.step(ctx, w.qin, w.iq, 1);
                RAD_ISSUE_N(ctx, op_iqq, kIdxHeads, brows(w.iq, 1), brows(w.iqq, kIdxHeads),
                            brows(w.iqs, kIdxHeads));
            }
            idx_wkw.step(ctx, w.in, w.kw, T);
            if (op_idx_k_store) {
                RAD_ISSUE_N(ctx, op_idx_k_store, T, brows(w.kw, T), RAD_W(w_kn_w), RAD_W(w_kn_b),
                            praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                            RAD_NONE);
            } else {
                RAD_ISSUE_N(ctx, op_knorm, T, bcol(w.kw, 0, kIdxDim, T), RAD_W(w_kn_w),
                            RAD_W(w_kn_b), brows(w.ik, T));
                RAD_ISSUE_N(ctx, op_ikq, T, brows(w.ik, T), brows(w.ikq, T), brows(w.iks, T));
                RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.ikq, T), brows(w.iks, T),
                            praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));
            }
            if (dense_bypass) {
                RAD_ISSUE_N(ctx, op_dense_slots, 1,
                            praw2(cb->block_table, RAD_I32, 1, cb->block_table_pitch),
                            pos1, cu1, slots1, len1);
            } else {
                RAD_ISSUE_N(ctx, op_gate, 1, bcol_at(w.kw, last, kIdxKW, kIdxDim, kIdxHeads, 1),
                            brows(w.gate, 1));
                rad_buf sc_buf = scores_l;
                rad_op  sc_op  = op_score;
                rad_op  sl_op  = op_select;
                int64_t sc_c   = score_cols;
                if (scores_s && live_cols <= score_cols_s) {
                    sc_buf = scores_s; sc_op = op_score_s; sl_op = op_select_s; sc_c = score_cols_s;
                } else if (scores_m && live_cols <= score_cols_m) {
                    sc_buf = scores_m; sc_op = op_score_m; sl_op = op_select_m; sc_c = score_cols_m;
                }
                const RadOperand sc = bcol_at(sc_buf, 0, sc_c, 0, live_cols, 1);
                RAD_ISSUE_N(ctx, sc_op, 1, brows(w.iqq, kIdxHeads), brows(w.iqs, kIdxHeads),
                            brows(w.gate, 1), kv_cache(caches.index, layer),
                            praw2(ib->block_table, RAD_I32, 1, ib->block_table_pitch),
                            pos1, cu1, sc, RAD_NONE);
                RAD_ISSUE_N(ctx, sl_op, 1, sc,
                            praw2(cb->block_table, RAD_I32, 1, cb->block_table_pitch),
                            pos1, cu1, slots1, len1);
            }
        }
        const bool wo_uses_oq = wo.i8 && wo.i8_rot && !wo.reads_x;
        const RadOperand q1 = bcol_at(w.qkv, last, local_q + 2 * kHeadDim, 0, local_q, 1);
        if (wo_uses_oq && op_attn_oq && attn_oq_max_rows >= 1) {
            RAD_ISSUE_N(ctx, op_attn_oq, 1, q1, kv_cache(caches.core, layer),
                        slots1, len1, brows(w.attn.x, 1),
                        brows(w.attn.q8, 1), brows(w.attn.s8, 1));
        } else {
            RAD_ISSUE_N(ctx, op_attn, 1, q1, kv_cache(caches.core, layer),
                        slots1, len1, brows(w.attn.x, 1));
            attn_quant.step(ctx, 1);
        }
        wo.step(ctx, w.attn, w.out, 1);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, kEmbd, brows(w.out, 1), RAD_NONE);
    }

    /* Whether a multi-sequence history pass can prune scoring, selection, attention, and wo from
     * T rows down to S rows (one proposal row per sequence in sequence order). */
    bool can_prune_history(const RadBatch* batch) const {
        if (!batch || !op_cu_iota || !op_pos_sub || !op_sel_in || !op_sel_kw || !op_sel_q)
            return false;
        if (batch->draft_pass >= 0 || batch->n_seq <= 1 || batch->n_draft_out != batch->n_seq ||
            batch->n_tok <= batch->n_seq || batch->n_seq > g.max_seqs || !batch->draft_out_ids)
            return false;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->seqused || !cb->block_table || !ib->block_table ||
            cb->block_table_pitch < 1 || ib->block_table_pitch < 1)
            return false;
        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool dense_bypass = op_dense_slots &&
                                  (ib->block_table_pitch * kKvBlock <= kTopk) &&
                                  (cb->block_table_pitch * kKvBlock <= kTopk);
        if (!dense_bypass) {
            int64_t sc_r = score_rows;
            if (scores_s && live_cols <= score_cols_s) sc_r = score_rows_s;
            else if (scores_m && live_cols <= score_cols_m) sc_r = score_rows_m;
            if (batch->n_seq > sc_r) return false;
        }
        return true;
    }

    /* Multi-sequence MTP history pass with one proposal row per sequence (n_draft_out == n_seq,
     * S > 1, T > S): populates KV and index caches for all T rows, then runs scoring, selection,
     * sparse attention, wo, and optional AR for the S proposal rows alone into w.out[0..S-1]. */
    void step_history_pruned(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping || !cb->block_table ||
            !ib->block_table || !cb->seqused || cb->block_table_pitch < 1 ||
            ib->block_table_pitch < 1 || !batch->draft_out_ids) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch or proposal rows");
            return;
        }
        if (cb->stream || ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: KV streaming of the sparse-attention caches is not "
                               "implemented");
            return;
        }
        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool dense_bypass = op_dense_slots &&
                                  (ib->block_table_pitch * kKvBlock <= kTopk) &&
                                  (cb->block_table_pitch * kKvBlock <= kTopk);
        const bool use_dense_prep = dense_bypass && op_dense_prep && T <= 64 &&
                                    batch->positions && batch->cu_seqlens;
        const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, S);
        qkv.step(ctx, w.in, w.qkv, T);
        if (use_dense_prep) {
            /* Replace kv_store_fp8ds + idx_wkw + sdsa_idx_k_store_gate with one chained launch.
             * Refresh contiguous S-row slots/length below via op_dense_slots from seqused so
             * proposal-row semantics stay exact even when positions differ from seqused - 1. */
            RAD_ISSUE_N(ctx, op_dense_prep, T,
                        bcol(w.qkv, local_q, 2 * kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer),
                        brows(w.in.x, T), RAD_W(idx_wkw.w), RAD_W(w_kn_w), RAD_W(w_kn_b),
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                        brows(w.kw, T),
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        brows(w.slots, T), brows(w.length, T));
        } else {
            RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.qkv, local_q, kHeadDim, T),
                        bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer));
            if (!dense_bypass) {
                RAD_ISSUE_N(ctx, op_sel_in, S, brows(w.in.x, T), ids, brows(w.out, S));
                if (op_qnorm_hq) {
                    RAD_ISSUE_N(ctx, op_qnorm_hq, S, brows(w.out, S), RAD_W(w_qn_w), RAD_W(w_qn_b),
                                brows(w.qin.q8, S), brows(w.qin.s8, S), RAD_NONE);
                } else {
                    RAD_ISSUE_N(ctx, op_qnorm, S, brows(w.out, S), RAD_W(w_qn_w), RAD_W(w_qn_b),
                                brows(w.qin.x, S));
                    qin_quant.step(ctx, S);
                }
                idx_wq_b.step(ctx, w.qin, w.iq, S);
                RAD_ISSUE_N(ctx, op_iqq, S * kIdxHeads, brows(w.iq, S), brows(w.iqq, S * kIdxHeads),
                            brows(w.iqs, S * kIdxHeads));
            }
            idx_wkw.step(ctx, w.in, w.kw, T);
            if (op_idx_k_store) {
                RAD_ISSUE_N(ctx, op_idx_k_store, T, brows(w.kw, T), RAD_W(w_kn_w), RAD_W(w_kn_b),
                            praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                            RAD_NONE);
            } else {
                RAD_ISSUE_N(ctx, op_knorm, T, bcol(w.kw, 0, kIdxDim, T), RAD_W(w_kn_w),
                            RAD_W(w_kn_b), brows(w.ik, T));
                RAD_ISSUE_N(ctx, op_ikq, T, brows(w.ik, T), brows(w.ikq, T), brows(w.iks, T));
                RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.ikq, T), brows(w.iks, T),
                            praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));
            }
        }
        if (!dense_bypass) {
            RAD_ISSUE_N(ctx, op_sel_kw, S, bcol(w.kw, kIdxDim, kIdxHeads, T), ids,
                        brows(kw_pruned, S));
            RAD_ISSUE_N(ctx, op_gate, S, brows(kw_pruned, S), brows(w.gate, S));
        }
        RAD_ISSUE_N(ctx, op_cu_iota, S + 1, brows(w.cu_part, S + 1));
        RAD_ISSUE_N(ctx, op_pos_sub, S, praw(cb->seqused, RAD_I32, S),
                    brow_slice(w.cu_part, 1, 1, 1), brows(pos_pruned, S));
        const RadOperand pos_s = brows(pos_pruned, S);
        const RadOperand cu_s  = brows(w.cu_part, S + 1);
        if (dense_bypass) {
            RAD_ISSUE_N(ctx, op_dense_slots, S,
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        pos_s, cu_s, brows(w.slots, S), brows(w.length, S));
        } else {
            rad_buf sc_buf = scores_l;
            rad_op  sc_op  = op_score;
            rad_op  sl_op  = op_select;
            int64_t sc_c   = score_cols;
            if (scores_s && live_cols <= score_cols_s) {
                sc_buf = scores_s; sc_op = op_score_s; sl_op = op_select_s; sc_c = score_cols_s;
            } else if (scores_m && live_cols <= score_cols_m) {
                sc_buf = scores_m; sc_op = op_score_m; sl_op = op_select_m; sc_c = score_cols_m;
            }
            const RadOperand sc = bcol_at(sc_buf, 0, sc_c, 0, live_cols, S);
            RAD_ISSUE_N(ctx, sc_op, S, brows(w.iqq, S * kIdxHeads), brows(w.iqs, S * kIdxHeads),
                        brows(w.gate, S), kv_cache(caches.index, layer),
                        praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                        pos_s, cu_s, sc, RAD_NONE);
            RAD_ISSUE_N(ctx, sl_op, S, sc,
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        pos_s, cu_s, brows(w.slots, S), brows(w.length, S));
        }
        RAD_ISSUE_N(ctx, op_sel_q, S, bcol(w.qkv, 0, local_q, T), ids, brows(q_pruned, S));
        const bool wo_uses_oq = wo.i8 && wo.i8_rot && !wo.reads_x;
        if (wo_uses_oq && op_attn_oq && S <= attn_oq_max_rows) {
            RAD_ISSUE_N(ctx, op_attn_oq, S, brows(q_pruned, S), kv_cache(caches.core, layer),
                        brows(w.slots, S), brows(w.length, S), brows(w.attn.x, S),
                        brows(w.attn.q8, S), brows(w.attn.s8, S));
        } else {
            RAD_ISSUE_N(ctx, op_attn, S, brows(q_pruned, S), kv_cache(caches.core, layer),
                        brows(w.slots, S), brows(w.length, S), brows(w.attn.x, S));
            attn_quant.step(ctx, S);
        }
        wo.step(ctx, w.attn, w.out, S);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, S * kEmbd, brows(w.out, S), RAD_NONE);
    }
};

} // namespace arch
} // namespace rad
#endif
