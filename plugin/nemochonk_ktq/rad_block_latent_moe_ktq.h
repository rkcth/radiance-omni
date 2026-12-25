// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for hybrid KTQ-v1 + MXFP4 MoE.
/* rad_block_latent_moe_ktq.h: NemoChonk feed-forward blocks (shortcut latent MoE `E` and dense
 * clamped-ReLU^2 FFN `-`). The architecture plugin owns the surrounding wide-residual ports.
 *
 * Shortcut latent MoE (`NemoChonkMoe`):
 *   - Router: BF16/F32 GEMM over `shortcut.x`, normalized sigmoid with score-space bias, top-k
 *     renormalized unbiased weights scaled by `route_scale`.
 *   - Routed arm: `routed_expert_down_proj` (hidden -> latent 768) -> grouped experts (`ktqi`,
 *     OCP MXFP4, or BF16) with ungated clamped ReLU^2 -> latent all-reduce across TP ranks ->
 *     `routed_expert_norm` -> `routed_expert_up_proj` (latent -> hidden).
 *   - Shared arm: `shared_experts.w1` -> clamped ReLU^2 -> `shared_experts.w2` over `in`.
 *   - Routed and shared outputs combine either locally (`Config::combine`) or inside WideWrite.
 *
 * Dense FFN (`NemoChonkDense`):
 *   - `ffn.ffn.w1` -> clamped ReLU^2 (`limit = 16`, F32) -> `ffn.ffn.w2`.
 */
#ifndef RAD_BLOCK_NEMOCHONK_LATENT_MOE_KTQ_H
#define RAD_BLOCK_NEMOCHONK_LATENT_MOE_KTQ_H

#define RAD_ML5_RELU2_ROUND 1
#include <arch/rad_linear.h>
#include "rad_block_moe_q_ktq.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace rad {
namespace arch {

using rad::ktq::MoeQKTQ;
using rad::ktq::KtqiMoeBank;


/* The released geometry (params.json, sec.1). The arch unit fills it from metadata; check() refuses a
 * geometry these blocks were not written for. */
struct NemoChonkFfnShape {
    int64_t embd = 3072;          /* dim */
    int64_t dense_ff = 12288;     /* hidden_dim, the `-` FFN's width */
    int64_t experts = 512;        /* moe.num_experts */
    int64_t top_k = 10;           /* moe.num_experts_per_tok */
    int64_t expert_ff = 4096;     /* moe.expert_hidden_dim */
    int64_t latent = 768;         /* moe.expert_latent_dim */
    int64_t shared_ff = 4096;     /* expert_hidden_dim * num_shared_experts (ML5/moe.py:374-381) */
    double  route_scale = 3.16;   /* moe.routed_scale, applied once by the router (sec.4.2) */
    double  clamp = 16.0;         /* squared_relu_tanh_clamp_scale (sec.3) */
    double  eps = 1e-5;           /* norm_eps, routed_expert_norm's (sec.3) */

    int check() const {
        const bool ok = embd > 0 && dense_ff > 0 && experts >= 1 && experts <= 512 && top_k >= 1 &&
                        top_k <= experts && expert_ff > 0 && latent > 0 && shared_ff >= 0 &&
                        std::isfinite(route_scale) && route_scale > 0 && std::isfinite(clamp) &&
                        clamp > 0 && std::isfinite(eps) && eps > 0 &&
                        /* MXFP4 rows are K/2 bytes under an E8M0 a 32 of K, and the grouped GEMM
                         * takes K in 128s (moe_gemm_mxfp4a8): both expert K's. */
                        latent % 128 == 0 && expert_ff % 128 == 0 && embd % RAD_MX_GROUP == 0;
        if (!ok)
            fprintf(stderr, "radiance: mistrallarge5: feed-forward geometry (dim %lld, latent %lld, "
                            "expert ff %lld, %lld experts top-%lld, clamp %g) is not one these "
                            "blocks serve\n",
                    (long long)embd, (long long)latent, (long long)expert_ff, (long long)experts,
                    (long long)top_k, clamp);
        return ok ? RAD_OK : RAD_E_UNSUPPORTED;
    }
};

/* The routed experts' side of a geometry: their activation pairs and MoeQ are declared with codes
 * even on a BF16 trunk (see PRECISION). */
inline Geom mistrallarge5_expert_geom(const Geom& g, int64_t width) {
    Geom ge = g;
    ge.w_bf16 = false;
    ge.n_embd = width;
    return ge;
}

/* One ungated clamped-relu^2 MLP: up [ff, embd] -> relu2_clamped (f32, one rounding: the
 * dense/shared-expert kernel, ML5/mlp.py:17-35, sec.3) -> down [embd, ff]. Supports TP sharding
 * (RAD_SHARD_ROW on up, RAD_SHARD_COL on down + all_reduce) when width divides world * i8_group. */
struct NemoChonkRelu2Mlp {
    LinearQ   up{}, down{};
    GateQuant act{};
    ActQ      in{}, ff{};
    rad_buf   hup = 0, out = 0;
    rad_op    op_act_i8 = 0, op_up_relu2_i8g = 0, op_ar = 0;
    int64_t   n_ff = 0, n_embd = 0, up_relu2_rows = 0;
    bool      sharded = false;
    bool      own_reduce = true;

    static bool want_fuse_up_relu2() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_UP_RELU2");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool can_shard_tp(const Geom& g, int64_t width, int64_t down_g8 = 0) {
        if (g.world <= 1 || width % g.world != 0) return false;
        const int64_t local = width / g.world;
        const int64_t align = down_g8 > 0 ? down_g8
                                          : (g.i8_group > 0 ? g.i8_group : (int64_t)RAD_SCALE_GROUP);
        return local % align == 0;
    }
    static bool want_shard_shared() {
        const char* e = std::getenv("RADIANCE_NEMO_SHARD_SHARED");
        return !(e && e[0] == '0' && !e[1]);
    }
    static int64_t local_width(const Geom& g, int64_t width, bool shard, int64_t down_g8 = 0) {
        return (shard && can_shard_tp(g, width, down_g8)) ? (width / g.world) : width;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* up_base,
                const char* down_base, const char* src_up, const char* src_down, int64_t width,
                double clamp, const ActQ& input, rad_buf up_out, const ActQ& inter,
                rad_buf output, bool shard = true) {
        in = input;
        ff = inter;
        hup = up_out;
        out = output;
        n_embd = g.n_embd;
        if (!down.mapped) RAD_ARCH_TRY(down.probe(b, nm, g, down_base, { src_down }));
        const int64_t down_g8 = down.probed_i8 ? down.probed_g8 : 0;
        const bool do_shard = shard && can_shard_tp(g, width, down_g8);
        sharded = do_shard;
        n_ff = do_shard ? (width / g.world) : width;
        op_act_i8 = 0;
        op_up_relu2_i8g = 0;
        up_relu2_rows = 0;
        op_ar = 0;
        if (!in.x || !hup || !ff.x || !out || n_ff <= 0 || !(clamp > 0)) return RAD_E_INVAL;
        const RadWeightGroup grp = grp_layer(layer);
        RAD_ARCH_TRY(up.declare(b, nm, g, up_base, n_ff, g.n_embd,
                                do_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp,
                                { src_up }, in, hup));
        /* Probe the down projection first: a plain (bf16) one reads the product itself, so the
         * activation writes no codes nobody reads. */
        const int64_t fg8 = ff.g8 > 0 ? ff.g8 : g.i8_group;
        const bool fuse_act_i8 = (down.probed_i8 && down.probed_g8 == fg8 && fg8 > 0 &&
                                  (fg8 == 128 || fg8 == 256) &&
                                  (n_ff % fg8) == 0 && ff.q8 && ff.s8 &&
                                  rad_op_declared(b, "relu2_clamped_had_quant_i8g"));
        if (fuse_act_i8) {
            op_act_i8 = rw(b, RAD_OP(b, "relu2_clamped_had_quant_i8g",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n_ff),
                                                RAD_INT("group", fg8),
                                                RAD_F64("limit", clamp), RAD_INT("round", 0),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { hup }, { ff.q8, ff.s8 });
            if (!op_act_i8) return RAD_E_INVAL;
            ff.q8_fed = true;
            ff.q8_rot = true;
        } else {
            act.silu_only = down.reads_x;
            act.relu2_round = false;
            RAD_ARCH_TRY(act.declare(b, g, hup, ff, n_ff, "relu2", 0, true, false, clamp));
        }
        if (want_fuse_up_relu2() && fuse_act_i8 && fg8 == RAD_SCALE_GROUP &&
            up.i8 && up.i8_rot && !up.iqr && !up.op_q &&
            up.w_dtype == RAD_I8 && up.ws_dtype == RAD_BF16 &&
            up.w_group == RAD_SCALE_GROUP && std::strcmp(up.qdt_name, "i8a8h") == 0 &&
            in.q8_fed && in.q8_rot && in.q8 && in.s8 && in.g8 == RAD_SCALE_GROUP &&
            (n_ff % RAD_SCALE_GROUP) == 0 && (g.n_embd % RAD_SCALE_GROUP) == 0 &&
            rad_op_declared(b, "gemm_nt_q_relu2_had_i8g")) {
            const int64_t hi = std::min<int64_t>(g.max_tok, 64);
            if (hi >= 1) {
                const rad_op h = RAD_OP_OPT(b, "gemm_nt_q_relu2_had_i8g",
                                            RAD_PARAMS(RAD_RANGE("M", 1, hi),
                                                       RAD_INT("N", n_ff),
                                                       RAD_INT("K", g.n_embd),
                                                       RAD_INT("group", RAD_SCALE_GROUP),
                                                       RAD_F64("limit", clamp),
                                                       RAD_INT("round", 0),
                                                       RAD_STR("dtype", "i8a8h")),
                                            RAD_WEIGHTS(up.w, up.ws));
                if (h && rad_op_resolved(b, h)) {
                    op_up_relu2_i8g = rw(b, h, { in.q8, in.s8 }, { ff.q8, ff.s8 });
                    if (op_up_relu2_i8g) up_relu2_rows = hi;
                }
            }
        }
        RAD_ARCH_TRY(down.declare(b, nm, g, down_base, g.n_embd, n_ff,
                                  do_shard ? RAD_SHARD_COL : RAD_SHARD_NONE, grp,
                                  { src_down }, ff, out));
        if (do_shard && own_reduce) {
            op_ar = decl_all_reduce(b, g, out);
            if (!op_ar) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    void step_up(RadCtx* c, int64_t T) const {
        if (op_up_relu2_i8g && T <= up_relu2_rows) {
            RAD_ISSUE_N(c, op_up_relu2_i8g, T,
                        brows(in.q8, T), brows(in.s8, T),
                        RAD_W(up.w), RAD_W(up.ws),
                        brows(ff.q8, T), brows(ff.s8, T),
                        RAD_NONE);
            return;
        }
        up.step(c, in, hup, T);
    }
    void step_act(RadCtx* c, int64_t T) const {
        if (op_up_relu2_i8g && T <= up_relu2_rows) return;
        if (op_act_i8)
            RAD_ISSUE_N(c, op_act_i8, T, brows(hup, T), brows(ff.q8, T), brows(ff.s8, T), RAD_NONE);
        else
            act.step(c, hup, T);
    }
    void step_down(RadCtx* c, int64_t T) const {
        down.step(c, ff, out, T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * n_embd, brows(out, T), RAD_NONE);
    }
    void step(RadCtx* c, int64_t T) const {
        step_up(c, T);
        step_act(c, T);
        step_down(c, T);
    }
};

/* ================================================================== `-`: the dense FFN */
struct NemoChonkDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, embd]      ffn_norm's output, set by the caller */
        rad_buf out = 0;   /* [max_tok, embd]      bf16, the update; set by the caller */
        rad_buf up = 0;    /* [max_tok, dense_ff]  bf16, w1's output */
        ActQ    ff{};      /* [max_tok, dense_ff]  the clamped relu^2 (+ codes for a quantised w2) */
    };
    Geom              g{};
    Wire              w{};
    NemoChonkRelu2Mlp mlp{};

    /* The scratch, once for every dense layer; `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            Wire* w, int64_t ff_g8 = 0) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        const int64_t dff = NemoChonkRelu2Mlp::local_width(g, s.dense_ff, true, ff_g8);
        w->up = decl_b(b, nm.f("mistrallarge5_dense.up"), RAD_BF16, { g.max_tok, dff });
        w->ff.x = decl_b(b, nm.f("mistrallarge5_dense.ff"), RAD_BF16, { g.max_tok, dff });
        if (!w->up || !w->ff.x) return RAD_E_INVAL;
        /* An int8 trunk (Geom::i8_group) reads the down projection's codes; a bf16 trunk keeps the
         * FP8 pair the activation has always carried. */
        const bool i8 = g.i8_group != 0 || ff_g8 > 0;
        const int64_t g8 = ff_g8 > 0 ? ff_g8 : (i8 ? g.i8_group : (int64_t)RAD_SCALE_GROUP);
        return w->ff.declare_qs(b, nm, g, "mistrallarge5_dense.ff", dff, 0, i8, !i8, g8);
    }

    /* `pre`: the checkpoint's "layers.L" for the `-` sublayer itself (dense tensors are filed under
     * the `-` index, sec.2). */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& s,
                const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        if (g.n_embd != s.embd || !w.in.x || !w.out || !w.up || !w.ff.x) {
            fprintf(stderr, "radiance: layer %d: the dense FFN reads Wire::in and writes Wire::out "
                            "at width %lld; its scratch is NemoChonkDense::declare_wire's\n",
                    l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        char up_stem[64], dn_stem[64];
        std::snprintf(up_stem, sizeof up_stem, "blk.%d.ffn_up", l);
        std::snprintf(dn_stem, sizeof dn_stem, "blk.%d.ffn_down", l);
        return mlp.declare(b, nm, g, l, up_stem, dn_stem,
                           nm.ckpt("%s.ffn.ffn.w1.weight", pre),
                           nm.ckpt("%s.ffn.ffn.w2.weight", pre), s.dense_ff, s.clamp, w.in, w.up,
                           w.ff, w.out);
    }
    /* in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const { mlp.step(c, batch->n_tok); }
};

/* ================================================================== `E`: the latent MoE */
struct NemoChonkMoe {
    struct Config {
        /* This rank's experts [expert_base, expert_base + n_expert) of the model's. 0: all. */
        int64_t n_expert = 0, expert_base = 0;
        /* This rank's routed expert intermediate width (0: full s.expert_ff; < s.expert_ff when
         * width-sharded across TP ranks with n_expert == s.experts, expert_base == 0). */
        int64_t n_ff_exp = 0;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is capped at 2048. */
        int64_t rows = 0;
        /* Add the shared expert into `out` (bf16). Off: `out` is the routed update and `sout` the
         * shared one, for a wide-residual write that sums them in f32 (sec.4.5). */
        bool    combine = true;
        /* Round the routed experts' clamp to bf16 before squaring (the reference, sec.3); off squares
         * in f32 like the shared expert. A parity knob. */
        bool    routed_round = true;
    };
    struct Wire {
        ActQ    shortcut{};    /* [max_tok, embd]   shortcut_moe_pre_norm's output; caller's */
        ActQ    in{};          /* [max_tok, embd]   ffn_norm's output; caller's */
        rad_buf out = 0;       /* [max_tok, embd]   the routed update (+ shared); caller's */
        rad_buf sout = 0;      /* [max_tok, embd]   the shared expert's output */
        rad_buf sup = 0;       /* [max_tok, shared_ff] */
        ActQ    sff{};         /* [max_tok, shared_ff] */
        /* routed_expert_down_proj's output with its MXFP8 pair (32/ue8m0); then MoeQ's gather,
         * the routed latent sum, all-reduced in place at world > 1. */
        ActQ    lat{};         /* [max_tok, latent] */
        ActQ    ln{};          /* [max_tok, latent] routed_expert_norm's output */
        /* The routed arm's planes (logits, ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32,
         * edn); its `h` and `route` are set at declare. */
        MoeQKTQ::Wire moe{};
    };

    struct PackAr3840Desc {
        rad_buf    u = 0, S = 0;
        rad_weight wl = 0, rl = 0, r1 = 0, w1 = 0;
        ActQ       ffn_out{};
        int64_t    streams = 3;
        double     max_forget = 0.1;
        bool       want_x1 = false;
    };

    Geom              g{};
    NemoChonkFfnShape s{};
    Config            cfg{};
    Wire              w{};
    int               layer = 0;
    bool              has_lat_q = false;
    rad_weight        w_lnorm = 0;
    LinearQ           fc1{}, fc2{};
    QuantAct          lat_q{};
    NormQuant         ln_nq{};
    NemoChonkRelu2Mlp shared{};
    MoeQKTQ           moe{};
    rad_op            op_fc1_qfp8 = 0;
    int64_t           fc1_qfp8_rows = 0;
    rad_op            op_lat_ar = 0, op_lat_gather_ar = 0, op_pack_ar3840 = 0,
                      op_fc2_ar = 0, op_add = 0;
    int64_t           lat_gather_ar_max_rows = 0, pack_ar3840_max_rows = 0;
    PackAr3840Desc    pk_desc{};
    bool              shared_own_reduce = true;
    bool              fc2_sharded = false;
    bool              fc2_own_reduce = true;

    static bool want_fuse_fc1_qfp8() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_FC1_QFP8");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_pack_ar3840() {
        const char* e = std::getenv("RADIANCE_NEMO_PACK_AR3840");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_fuse_lat_gather_ar() {
        const char* e = std::getenv("RADIANCE_NEMO_FUSE_LAT_GATHER_AR");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_side_shared() {
        const char* e = std::getenv("RADIANCE_NEMO_SIDE_SHARED");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_prefill_overlap() {
        const char* e = std::getenv("RADIANCE_NEMO_PREFILL_OVERLAP");
        return e && e[0] == '1' && !e[1];
    }
    static bool want_shard_fc2() {
        const char* e = std::getenv("RADIANCE_NEMO_SHARD_FC2");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_width_split() {
        const char* e = std::getenv("RADIANCE_NEMO_WIDTH_SPLIT");
        return !(e && e[0] == '0' && !e[1]);
    }
    static bool want_mtp_width_split() {
        const char* e = std::getenv("RADIANCE_NEMO_MTP_WIDTH_SPLIT");
        if (e && *e) return !(e[0] == '0' && !e[1]);
        return want_width_split();
    }
    static bool can_width_split(const NemoChonkFfnShape& s, int world) {
        return world > 1 && (s.expert_ff % ((int64_t)world * 128)) == 0 && (s.experts % 2) == 0;
    }

    static int64_t pass_rows(const Geom& g, const Config& c) {
        const int64_t cap = c.rows > 0 ? c.rows : 2048;
        return cap < g.max_tok ? cap : g.max_tok;
    }
    static int64_t local_experts(const NemoChonkFfnShape& s, const Config& c) {
        return c.n_expert > 0 ? c.n_expert : s.experts;
    }
    static int64_t local_expert_ff(const NemoChonkFfnShape& s, const Config& c) {
        return c.n_ff_exp > 0 ? c.n_ff_exp : s.expert_ff;
    }

    static int check_config(const NemoChonkFfnShape& s, const Config& c) {
        const int64_t ne = local_experts(s, c);
        const int64_t ff = local_expert_ff(s, c);
        if (ne < 1 || c.expert_base < 0 || c.expert_base + ne > s.experts || c.rows < 0 ||
            ff < 128 || ff > s.expert_ff || (ff % 128) != 0) {
            fprintf(stderr, "radiance: mistrallarge5: invalid routed expert slice [%lld, %lld) "
                            "of %lld or local width %lld of %lld\n",
                    (long long)c.expert_base, (long long)(c.expert_base + ne),
                    (long long)s.experts, (long long)ff, (long long)s.expert_ff);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* This rank's even share of whole experts at `world` ranks, or an error naming why not. */
    static int expert_window(const NemoChonkFfnShape& s, int world, int rank, Config* c) {
        if (!c || world < 1 || rank < 0 || rank >= world) return RAD_E_INVAL;
        if (s.experts % world) {
            fprintf(stderr, "radiance: mistrallarge5: %lld experts do not split evenly over %d ranks\n",
                    (long long)s.experts, world);
            return RAD_E_UNSUPPORTED;
        }
        c->n_expert = s.experts / world;
        c->expert_base = (int64_t)rank * c->n_expert;
        c->n_ff_exp = s.expert_ff;
        return RAD_OK;
    }

    /* Configure routed expert TP sharding: width-split (all experts, expert_ff / world per rank)
     * when requested and divisible by world * 128, otherwise expert-parallel whole experts. */
    static int configure_tp(const NemoChonkFfnShape& s, int world, int rank, bool width_split,
                            Config* c) {
        if (!c || world < 1 || rank < 0 || rank >= world) return RAD_E_INVAL;
        if (width_split && can_width_split(s, world)) {
            c->n_expert = s.experts;
            c->expert_base = 0;
            c->n_ff_exp = s.expert_ff / world;
            return RAD_OK;
        }
        return expert_window(s, world, rank, c);
    }

    static void fill_moe_src(Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                             const Config& c, const char* pre, MoeQKTQ::Src* ms) {
        *ms = MoeQKTQ::Src{};
        ms->router = nm.ckpt("%s.gate.weight", pre);
        ms->router_bias = nm.ckpt("%s.router_biases", pre);
        ms->experts = nm.ckpt("%s.experts", pre);
        /* Ungated: w1 is the only up shard and w2 the down projection (ML5/moe.py:366, sec.2). */
        ms->expert_up = "w1";
        ms->expert_down = "w2";
        MoeQKTQ::Config& mc = ms->cfg;
        mc.n_expert = local_experts(s, c);
        mc.n_expert_all = s.experts;
        mc.expert_base = c.expert_base;
        mc.top_k = s.top_k;
        mc.n_ff_exp = local_expert_ff(s, c);
        mc.n_ff_exp_full = s.expert_ff;
        /* NORMALIZED_SIGMOID: sigmoid scores, the F32 bias added to the scores for selection only
         * (router_bias_space "score"), the kept unbiased scores renormalised then x routed_scale
         * (sec.4.2). */
        mc.sigmoid_router = 1;
        mc.router_fuse = 1;
        mc.norm_topk = 1;
        mc.route_scale = s.route_scale;
        mc.router_k = s.embd;
        mc.ungated = 1;
        mc.relu2_limit = s.clamp;
        mc.relu2_round = c.routed_round ? 1 : 0;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = 1;   /* fused into ln_nq (ar_rmsnorm_had_quant_iq8r) or issued via op_lat_ar */
        mc.rows = pass_rows(g, c);
        mc.probed_expert = c.expert_base;
    }

    /* Probe layer `l`'s expert format: accepts KTQ-v1 (ktqi), native MXFP4, or BF16. */
    static int probe(RadBuilder* b, Names& nm, const Geom& g, int l, const NemoChonkFfnShape& s,
                     const Config& c, const char* pre, MoeQKTQ::Src* out) {
        if (!b || !pre || !out) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        fill_moe_src(nm, g, s, c, pre, out);
        MoeQKTQ::Config& mc = out->cfg;
        RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, l, *out, &mc));
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_up_exps.%lld.weight", l,
                              (long long)(mc.probed_expert + mc.probed_count - 1));
        if (!weight_enc(b, pn, &e)) {
            mc.expert_mx = 1;
            return RAD_OK;
        }
        if (!mc.expert_ktqi && !mc.expert_mx && !mc.expert_bf16) {
            char en[256] = {};
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: nemochonk_ktq: '%s' is %s; routed experts must be "
                            "ktqi, OCP MXFP4, or BF16\n", pn, en);
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }

    /* The scratch, once for every MoE layer (the routed planes are sized by the shape and Config,
     * which every layer shares); `shortcut`, `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            const Config& c, Wire* w, bool need_eff_x = true, int64_t fc2_g8 = 0,
                            int64_t sff_g8 = 0) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * s.top_k;
        const int64_t ne = local_experts(s, c), ff = local_expert_ff(s, c);
        const bool i8 = g.i8_group > 0 || sff_g8 > 0;
        const int64_t g8 = sff_g8 > 0 ? sff_g8 : (g.i8_group > 0 ? g.i8_group : (int64_t)RAD_SCALE_GROUP);
        const int64_t sff = NemoChonkRelu2Mlp::local_width(
            g, s.shared_ff, NemoChonkRelu2Mlp::want_shard_shared(), sff_g8);
        w->sup = decl_b(b, nm.f("mistrallarge5_moe.shared_up"), RAD_BF16, { T, sff });
        w->sff.x = decl_b(b, nm.f("mistrallarge5_moe.shared_ff"), RAD_BF16, { T, sff });
        w->sout = decl_b(b, nm.f("mistrallarge5_moe.shared_out"), RAD_BF16, { T, s.embd });
        w->lat.x = decl_b(b, nm.f("mistrallarge5_moe.latent"), RAD_BF16, { T, s.latent });
        w->ln.x = decl_b(b, nm.f("mistrallarge5_moe.latent_norm"), RAD_BF16, { T, s.latent });
        if (!w->sup || !w->sff.x || !w->sout || !w->lat.x || !w->ln.x) return RAD_E_INVAL;
        RAD_ARCH_TRY(w->sff.declare_qs(b, nm, g, "mistrallarge5_moe.shared_ff", sff, 0,
                                       i8, !i8, g8));
        if (want_prefill_overlap() && g.world > 1) {
            /* Exclude shared-arm scratch from routed-arm buffer aliasing so SideOps can overlap.
             * Only register concurrent buffers when prefill overlap is enabled so default runs
             * open zero lane-1 scratch regions or second AQL queues. */
            RAD_ARCH_TRY(rad_buf_concurrent(b, w->sup));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.x));
            if (w->sff.q8) RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.q8));
            if (w->sff.s8) RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.s8));
            if (w->sff.q)  RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.q));
            if (w->sff.s)  RAD_ARCH_TRY(rad_buf_concurrent(b, w->sff.s));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w->sout));
        }
        if (!g.w_bf16) {
            if (fc2_g8 > 0 && fc2_g8 != g.i8_group && g.i8_group > 0) {
                RAD_ARCH_TRY(w->ln.declare_pair(b, nm, g, "mistrallarge5_moe.latent_norm",
                                                s.latent, 0, true, fc2_g8, "rmsnorm_had_quant_i8g"));
            } else {
                RAD_ARCH_TRY(w->ln.declare_trunk(b, nm, g, "mistrallarge5_moe.latent_norm",
                                                 s.latent));
            }
        }
        /* MXFP8 activations for the MXFP4 experts: per-32 E4M3 under E8M0 scales (sec.6.2's
         * activation rule is quant_act_fp8's ue8m0 form), with codes on any trunk. */
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) {
            a.group = RAD_MX_GROUP;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, mistrallarge5_expert_geom(g, width), name, width, rows);
        };
        RAD_ARCH_TRY(decl_exp_act(w->lat, "mistrallarge5_moe.latent", s.latent, 0));

        MoeQKTQ::Wire& m = w->moe;
        m = MoeQKTQ::Wire{};
        m.logits = decl_b(b, nm.f("mistrallarge5_moe.logits"), RAD_F32, { T, s.experts });
        m.ids = decl_b(b, nm.f("mistrallarge5_moe.ids"), RAD_I32, { T, s.top_k });
        m.ew = decl_b(b, nm.f("mistrallarge5_moe.ew"), RAD_F32, { T, s.top_k });
        m.eoff = decl_b(b, nm.f("mistrallarge5_moe.eoff"), RAD_I32, { ne + 1 });
        m.ecnt = decl_b(b, nm.f("mistrallarge5_moe.ecnt"), RAD_I32, { ne }, RAD_BUF_PERSIST);
        m.sorted = decl_b(b, nm.f("mistrallarge5_moe.sorted"), RAD_I32, { slots });
        /* Ungated: the first GEMM is local expert_ff wide, not twice it. Omit the BF16 eff.x plane
         * when all MoE layers use fused MXFP4 activation or KTQ (frees ~160-320 MiB/card arena). */
        m.egu = decl_b(b, nm.f("mistrallarge5_moe.egu"), RAD_BF16, { slots, ff });
        m.eff.x = need_eff_x
            ? decl_b(b, nm.f("mistrallarge5_moe.eff"), RAD_BF16, { slots, ff })
            : 0;
        m.edn = decl_b(b, nm.f("mistrallarge5_moe.edn"), RAD_BF16, { slots, s.latent });
        if (!m.logits || !m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted || !m.egu ||
            (need_eff_x && !m.eff.x) || !m.edn)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(decl_exp_act(m.eff, "mistrallarge5_moe.eff", ff, slots));
        return RAD_OK;
    }

    /* Phase 1 of declare: routed_expert_down_proj (fc1), optional MXFP8 activation quant, router,
     * and routed experts up to edn (before the latent all-reduce). */
    int declare_pre_ar(RadBuilder* b, Names& nm, const Geom& geom, int l,
                       const NemoChonkFfnShape& shape, const Config& config, const Wire& wire,
                       const char* pre, const MoeQKTQ::Src* probed = nullptr) {
        g = geom;
        s = shape;
        cfg = config;
        w = wire;
        layer = l;
        op_fc1_qfp8 = 0;
        fc1_qfp8_rows = 0;
        op_lat_ar = op_lat_gather_ar = op_pack_ar3840 = op_fc2_ar = op_add = 0;
        lat_gather_ar_max_rows = pack_ar3840_max_rows = 0;
        pk_desc = {};
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, cfg));
        const bool lat_ok = w.lat.q && w.lat.s && w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 &&
                            !w.lat.q8_fed && w.moe.eff.q && w.moe.eff.s &&
                            w.moe.eff.group == RAD_MX_GROUP && w.moe.eff.ue8m0;
        if (g.n_embd != s.embd || !w.shortcut.x || !w.in.x || !w.out || !w.sout || !w.sup ||
            !w.sff.x || !w.lat.x || !lat_ok || !w.ln.x || !w.moe.logits || !w.moe.ids ||
            !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE reads Wire::shortcut and Wire::in "
                            "and writes Wire::out at width %lld; its scratch is "
                            "NemoChonkMoe::declare_wire's\n", l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);

        /* ---- routed_expert_down_proj: hidden -> latent over the shortcut. */
        char lat_in[64];
        std::snprintf(lat_in, sizeof lat_in, "blk.%d.ffn_latent_in", l);
        RAD_ARCH_TRY(fc1.declare(b, nm, g, lat_in, s.latent, s.embd,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.routed_expert_down_proj.weight", pre) },
                                 w.shortcut, w.lat.x));

        /* ---- probe routed experts before declaring lat_q (KTQ and BF16 experts read BF16 lat.x directly). */
        MoeQKTQ::Src ms{};
        if (probed) {
            ms = *probed;
        } else {
            RAD_ARCH_TRY(probe(b, nm, g, l, s, cfg, pre, &ms));
        }
        if (!ms.cfg.expert_ktqi && !ms.cfg.expert_mx && !ms.cfg.expert_bf16) return RAD_E_DTYPE;
        if (ms.cfg.expert_bf16 && !w.moe.eff.x) {
            fprintf(stderr, "radiance: layer %d: plain bf16 routed experts require Wire::moe.eff.x\n", l);
            return RAD_E_INVAL;
        }

        const Geom gl = mistrallarge5_expert_geom(g, s.latent);
        has_lat_q = (ms.cfg.expert_mx != 0);
        if (has_lat_q) {
            RAD_ARCH_TRY(lat_q.declare(b, gl, w.lat, s.latent));
            if (want_fuse_fc1_qfp8() && !g.w_bf16 &&
                fc1.i8 && fc1.i8_rot && !fc1.iqr && !fc1.op_q &&
                fc1.w_dtype == RAD_I8 && fc1.ws_dtype == RAD_BF16 &&
                fc1.w_group == RAD_SCALE_GROUP && std::strcmp(fc1.qdt_name, "i8a8h") == 0 &&
                w.shortcut.q8_fed && w.shortcut.q8_rot && w.shortcut.q8 && w.shortcut.s8 &&
                w.shortcut.g8 == RAD_SCALE_GROUP &&
                w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 && !w.lat.q8_fed &&
                (s.latent % RAD_MX_GROUP) == 0 && (s.embd % RAD_SCALE_GROUP) == 0 &&
                rad_op_declared(b, "gemm_nt_q_quant_fp8")) {
                const int64_t hi = std::min<int64_t>(g.max_tok, 64);
                if (hi >= 1) {
                    const rad_op h = RAD_OP_OPT(b, "gemm_nt_q_quant_fp8",
                                                RAD_PARAMS(RAD_RANGE("M", 1, hi),
                                                           RAD_INT("N", s.latent),
                                                           RAD_INT("K", s.embd),
                                                           RAD_INT("group", RAD_SCALE_GROUP),
                                                           RAD_INT("out_group", RAD_MX_GROUP),
                                                           RAD_INT("ue8m0", 1),
                                                           RAD_STR("dtype", "i8a8h")),
                                                RAD_WEIGHTS(fc1.w, fc1.ws));
                    if (h && rad_op_resolved(b, h)) {
                        op_fc1_qfp8 = rw(b, h, { w.shortcut.q8, w.shortcut.s8 },
                                         { w.lat.q, w.lat.s });
                        if (op_fc1_qfp8) fc1_qfp8_rows = hi;
                    }
                }
            }
        }

        Geom ge = gl;
        ge.n_ff_all = s.expert_ff;
        if (ms.cfg.expert_ktqi || ms.cfg.expert_bf16) ge.w_bf16 = true;
        MoeQKTQ::Wire mw = w.moe;
        mw.h = w.lat;
        mw.route = w.shortcut.x;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));
        moe.declare_ktqi_down_gather(b);
        return RAD_OK;
    }

    /* Phase 2 of declare: latent all-reduce + norm (including optional n=768 wire=6 AR and packed
     * 3072+768=3840 mixer+latent collective), fc2, and the shared expert. */
    int declare_post_ar(RadBuilder* b, Names& nm, const char* pre,
                        const PackAr3840Desc* pk = nullptr) {
        const RadWeightGroup grp = grp_layer(layer);
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", layer);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.routed_expert_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { s.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            op_lat_ar = 0;
            if (g.world > 1) {
                op_lat_ar = decl_all_reduce(b, g, w.lat.x, s.latent, g.max_tok, g.dtype);
                if (!op_lat_ar) return RAD_E_INVAL;
            }
            Geom gn = g;
            gn.n_embd = s.latent;
            gn.eps = s.eps;
            const int fuse_ar = (g.world == 2 && !g.w_bf16 && w.ln.q8_fed && w.ln.q8_rot &&
                                 rad_op_declared(b, "ar_rmsnorm_had_quant_i8g"))
                                    ? kArAny : kArNone;
            RAD_ARCH_TRY(ln_nq.declare(b, gn, w_lnorm, w.lat.x, w.ln, s.latent, 0, 0, fuse_ar));
            /* SDK NormQuant skips wire=6 when n % 512 != 0 (s.latent == 768); probe wire=6 via
             * RAD_OP_OPT so stock libr4d's n=768 wire=6 kernel activates automatically. */
            if (fuse_ar == kArAny && !ln_nq.op_arn6 && gn.world == 2 && !gn.wire_exact &&
                s.latent == 768 && w.ln.q8 && w.ln.s8 && w.ln.x) {
                const rad_op h6 = RAD_OP_OPT(
                    b, "ar_rmsnorm_had_quant_i8g",
                    RAD_PARAMS(RAD_RANGE("M", 1, gn.max_tok), RAD_INT("n", s.latent),
                               RAD_F64("eps", gn.eps), RAD_INT("group", w.ln.cg()),
                               RAD_INT("world_size", gn.world), RAD_STR("dtype", gn.dtype),
                               RAD_F64("wadd", gn.wadd), RAD_INT("wire", 6)),
                    RAD_WEIGHTS(w_lnorm));
                if (h6 && rad_op_resolved(b, h6)) {
                    const rad_buf rds6[1] = { w.lat.x };
                    const rad_buf wrs6[4] = { w.ln.q8, w.ln.s8, w.ln.x, w.lat.x };
                    rad_op_reads(b, h6, rds6, 1);
                    rad_op_writes(b, h6, wrs6, 4);
                    ln_nq.op_arn6 = h6;
                }
            }
            op_lat_gather_ar = 0;
            lat_gather_ar_max_rows = 0;
            if (g.world == 2 && !g.w_bf16 && s.latent == 768 && !moe.op_combine &&
                w.ln.q8_fed && w.ln.q8_rot && w.ln.q8 && w.ln.s8 &&
                (w.ln.g8 == 128 || w.ln.g8 == 256) && want_fuse_lat_gather_ar() &&
                rad_op_declared(b, "ar_moe_gather_rmsnorm_had_quant_i8g")) {
                const int64_t cap = std::min<int64_t>(std::min<int64_t>(g.max_tok, moe.c.rows), 64);
                const RadParam lps[] = {
                    RAD_INT("world_size", g.world), RAD_RANGE("M", 1, cap),
                    RAD_INT("n", s.latent), RAD_INT("top_k", s.top_k),
                    RAD_INT("group", w.ln.g8), RAD_F64("eps", s.eps),
                    RAD_STR("dtype", "bf16"),
                };
                const rad_weight lws[] = { w_lnorm };
                rad_op lh = rad_decl_op(b, "ar_moe_gather_rmsnorm_had_quant_i8g",
                                        lps, (int)(sizeof lps / sizeof lps[0]), lws, 1);
                if (!lh) return RAD_E_INVAL;
                const rad_buf rds[] = { w.moe.edn, w.moe.ew, w.moe.sorted };
                const rad_buf wrs[] = { w.ln.q8, w.ln.s8 };
                rad_op_reads(b, lh, rds, 3);
                rad_op_writes(b, lh, wrs, 2);
                op_lat_gather_ar = lh;
                lat_gather_ar_max_rows = cap;
                moe.gather_lat_ar_rows = cap;
            }
            op_pack_ar3840 = 0;
            pack_ar3840_max_rows = 0;
            if (pk && want_pack_ar3840() && want_fuse_lat_gather_ar() &&
                g.world == 2 && !g.w_bf16 && g.n_embd == 3072 && s.latent == 768 &&
                !moe.op_combine && pk->u && pk->S && pk->wl && pk->rl && pk->r1 && pk->w1 &&
                pk->ffn_out.q8_fed && pk->ffn_out.q8_rot && pk->ffn_out.q8 && pk->ffn_out.s8 &&
                (pk->ffn_out.g8 == 128 || pk->ffn_out.g8 == 256) &&
                w.ln.q8_fed && w.ln.q8_rot && w.ln.q8 && w.ln.s8 &&
                (w.ln.g8 == 128 || w.ln.g8 == 256) &&
                rad_op_declared(b, "ar_wres_write_read_moe_gather_norm_had_quant_i8g")) {
                const int64_t cap = std::min<int64_t>(std::min<int64_t>(g.max_tok, moe.c.rows), 64);
                const RadParam pps[] = {
                    RAD_INT("world_size", g.world), RAD_RANGE("M", 1, cap),
                    RAD_INT("n", g.n_embd), RAD_INT("n_lat", s.latent),
                    RAD_INT("top_k", s.top_k), RAD_INT("streams", pk->streams),
                    RAD_INT("group", pk->ffn_out.g8), RAD_INT("lat_group", w.ln.g8),
                    RAD_F64("max_forget", pk->max_forget), RAD_F64("eps", g.eps),
                    RAD_F64("lat_eps", s.eps), RAD_STR("dtype", "bf16"),
                };
                const rad_weight pws[5] = { pk->wl, pk->rl, pk->r1, pk->w1, w_lnorm };
                rad_op ph = rad_decl_op_optional(
                    b, "ar_wres_write_read_moe_gather_norm_had_quant_i8g",
                    pps, (int)(sizeof pps / sizeof pps[0]), pws, 5);
                if (ph && rad_op_resolved(b, ph)) {
                    const rad_buf rds[5] = { pk->u, pk->S, w.moe.edn, w.moe.ew, w.moe.sorted };
                    rad_buf wrs[6];
                    int nwrs = 0;
                    wrs[nwrs++] = pk->S;
                    wrs[nwrs++] = pk->ffn_out.q8;
                    wrs[nwrs++] = pk->ffn_out.s8;
                    if (pk->want_x1 && pk->ffn_out.x) wrs[nwrs++] = pk->ffn_out.x;
                    wrs[nwrs++] = w.ln.q8;
                    wrs[nwrs++] = w.ln.s8;
                    rad_op_reads(b, ph, rds, 5);
                    rad_op_writes(b, ph, wrs, nwrs);
                    op_pack_ar3840 = ph;
                    pack_ar3840_max_rows = cap;
                    pk_desc = *pk;
                    if (cap > moe.gather_lat_ar_rows) moe.gather_lat_ar_rows = cap;
                }
            }
        }
        char fc2_base[64], sh_up[64], sh_dn[64];
        std::snprintf(fc2_base, sizeof fc2_base, "blk.%d.ffn_latent_out", layer);
        std::snprintf(sh_up,    sizeof sh_up,    "blk.%d.ffn_up_shexp",   layer);
        std::snprintf(sh_dn,    sizeof sh_dn,    "blk.%d.ffn_down_shexp", layer);
        const char* fc2_src  = nm.ckpt("%s.routed_expert_up_proj.weight", pre);
        if (!fc2.mapped) RAD_ARCH_TRY(fc2.probe(b, nm, g, fc2_base, { fc2_src }));
        fc2_sharded = (want_shard_fc2() && g.world == 2 && fc2.probed_i8 && fc2.probed_g8 == 128 &&
                       w.ln.q8_fed && w.ln.q8_rot && w.ln.g8 == 128 && (s.latent % 256) == 0);
        op_fc2_ar = 0;
        if (fc2_sharded) {
            const int64_t k_loc = s.latent / g.world;
            fc2.a_full_k = s.latent;
            fc2.a_col_off = (int64_t)g.rank * k_loc;
            RAD_ARCH_TRY(fc2.declare(b, nm, g, fc2_base, s.embd, k_loc, RAD_SHARD_COL, grp,
                                     { fc2_src }, w.ln, w.out));
            if (fc2_own_reduce || cfg.combine) {
                op_fc2_ar = decl_all_reduce(b, g, w.out);
                if (!op_fc2_ar) return RAD_E_INVAL;
            }
        } else {
            RAD_ARCH_TRY(fc2.declare(b, nm, g, fc2_base, s.embd, s.latent, RAD_SHARD_NONE, grp,
                                     { fc2_src }, w.ln, w.out));
        }

        /* ---- the shared expert over ffn_in (sec.4.4), and the combine (sec.4.5). */
        shared.own_reduce = shared_own_reduce || cfg.combine;
        RAD_ARCH_TRY(shared.declare(b, nm, g, layer, sh_up, sh_dn,
                                    nm.ckpt("%s.shared_experts.w1.weight", pre),
                                    nm.ckpt("%s.shared_experts.w2.weight", pre), s.shared_ff,
                                    s.clamp, w.in, w.sup, w.sff, w.sout,
                                    NemoChonkRelu2Mlp::want_shard_shared()));
        op_add = 0;
        if (cfg.combine) {
            op_add = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.embd),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { w.out, w.sout }, { w.out });
            if (!op_add) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& shape,
                const Config& config, const Wire& wire, const char* pre,
                const MoeQKTQ::Src* probed = nullptr) {
        RAD_ARCH_TRY(declare_pre_ar(b, nm, geom, l, shape, config, wire, pre, probed));
        return declare_post_ar(b, nm, pre, nullptr);
    }

    bool takes_pack_ar3840(int64_t T) const {
        return op_pack_ar3840 != 0 && T <= pack_ar3840_max_rows && moe.gather_lat_ar_takes(T);
    }
    bool ln_takes_ar(int64_t T) const {
        return ln_nq.takes_ar(T) || (ln_nq.op_arn6 != 0 && !ar_wire_is_exact(ln_nq.gm, T));
    }
    void step_ln_nq(RadCtx* c, int64_t T) const {
        if (!ln_nq.takes_ar(T) && ln_nq.op_arn6 != 0 && !ar_wire_is_exact(ln_nq.gm, T)) {
            RAD_ISSUE_N(c, ln_nq.op_arn6, T, brows(w.lat.x, T), RAD_NONE, RAD_W(w_lnorm),
                        brows(w.ln.q8, T), brows(w.ln.s8, T), brows(w.ln.x, T));
            return;
        }
        ln_nq.step(c, T);
    }

    bool can_overlap() const {
        return g.world > 1 && moe.op_ar == 0 && !shared.op_ar && !op_add &&
               (op_lat_ar != 0 || ln_nq.op_arn6 != 0 || ln_nq.op_arn != 0);
    }

    void step_pre_ar(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        step_fc1(c, batch, T);
        moe.step(c, batch, nullptr);
    }

    void step_routed_ar_norm(RadCtx* c, int64_t T) const {
        if (op_lat_ar && !ln_takes_ar(T))
            RAD_ISSUE_N(c, op_lat_ar, T * s.latent, brows(w.lat.x, T), RAD_NONE);
        step_ln_nq(c, T);
    }

    void step_shared(RadCtx* c, int64_t T) const {
        shared.step(c, T);
    }

    void step_routed_finish(RadCtx* c, int64_t T) const {
        fc2.step(c, w.ln, w.out, T);
        if (op_fc2_ar) RAD_ISSUE_N(c, op_fc2_ar, T * s.embd, brows(w.out, T), RAD_NONE);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
    }

    void step_post_ar(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (takes_pack_ar3840(T)) {
            RAD_ISSUE_N(c, op_pack_ar3840, T,
                        brows(pk_desc.u, T), RAD_W(pk_desc.wl), RAD_W(pk_desc.rl),
                        brows(pk_desc.S, T), RAD_W(pk_desc.r1), RAD_W(pk_desc.w1),
                        brows(pk_desc.ffn_out.q8, T), brows(pk_desc.ffn_out.s8, T),
                        (pk_desc.want_x1 && pk_desc.ffn_out.x) ? brows(pk_desc.ffn_out.x, T)
                                                               : RAD_NONE,
                        brows(w.moe.edn, T * s.top_k), brows(w.moe.ew, T),
                        brows(w.moe.sorted, T * s.top_k), RAD_W(w_lnorm),
                        brows(w.ln.q8, T), brows(w.ln.s8, T));
        } else if (op_lat_gather_ar && moe.gather_lat_ar_takes(T)) {
            RAD_ISSUE_N(c, op_lat_gather_ar, T,
                        brows(w.moe.edn, T * s.top_k),
                        brows(w.moe.ew, T),
                        brows(w.moe.sorted, T * s.top_k),
                        RAD_W(w_lnorm),
                        brows(w.ln.q8, T),
                        brows(w.ln.s8, T),
                        RAD_NONE);
        } else {
            if (op_lat_ar && !ln_takes_ar(T))
                RAD_ISSUE_N(c, op_lat_ar, T * s.latent, brows(w.lat.x, T), RAD_NONE);
            step_ln_nq(c, T);
        }
        fc2.step(c, w.ln, w.out, T);
        if (op_fc2_ar) RAD_ISSUE_N(c, op_fc2_ar, T * s.embd, brows(w.out, T), RAD_NONE);
        shared.step(c, T);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
    }

    /* shortcut, in -> out (and sout), overwriting both. In declaration order. */
    void step(RadCtx* c, const RadBatch* batch) const { step_impl(c, batch, batch->n_tok); }
    /* The same over the first `T` rows of the wires only (the MTP head's history pass runs its
     * MoE at the proposal rows, gathered to the front: rad_block_ml5_mtp.h). */
    void step_rows(RadCtx* c, int64_t T) const { step_impl(c, nullptr, T); }

private:
    void step_fc1(RadCtx* c, const RadBatch* batch, int64_t T) const {
        const bool skip_lat_q = moe.use_mx_up_relu2(T) &&
                                (!batch || !(batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu));
        if (has_lat_q && !skip_lat_q && op_fc1_qfp8 && T <= fc1_qfp8_rows) {
            RAD_ISSUE_N(c, op_fc1_qfp8, T,
                        brows(w.shortcut.q8, T), brows(w.shortcut.s8, T),
                        RAD_W(fc1.w), RAD_W(fc1.ws),
                        brows(w.lat.q, T), brows(w.lat.s, T),
                        RAD_NONE);
            return;
        }
        fc1.step(c, w.shortcut, w.lat.x, T);
        if (has_lat_q && !skip_lat_q) lat_q.step(c, T);
    }

    struct SharedSide {
        RadCtx* c;
        const NemoChonkRelu2Mlp* sh;
        int64_t T;
        int next = 0;
        static void thunk(void* u, int stage) {
            auto* s = static_cast<SharedSide*>(u);
            if (stage == 0 && s->next <= 0) { s->sh->step_up(s->c, s->T);   s->next = 1; }
            if (stage == 1 && s->next <= 1) { s->sh->step_act(s->c, s->T);  s->next = 2; }
            if (stage == 2 && s->next <= 2) { s->sh->step_down(s->c, s->T); s->next = 3; }
        }
        void flush() {
            if (next <= 0) { sh->step_up(c, T);   next = 1; }
            if (next <= 1) { sh->step_act(c, T);  next = 2; }
            if (next <= 2) { sh->step_down(c, T); next = 3; }
        }
    };

    void step_impl(RadCtx* c, const RadBatch* batch, int64_t T) const {
        step_fc1(c, batch, T);
        const bool use_side = want_side_shared() && want_prefill_overlap() && g.world > 1 &&
                              T <= moe.c.rows;
        SharedSide sd{ c, &shared, T, 0 };
        const SideOps so{ &SharedSide::thunk, &sd };
        const SideOps* sop = use_side ? &so : nullptr;
        if (batch) moe.step(c, batch, sop);
        else       moe.step_rows(c, T, nullptr, nullptr, nullptr, sop);
        if (op_lat_gather_ar && moe.gather_lat_ar_takes(T)) {
            RAD_ISSUE_N(c, op_lat_gather_ar, T,
                        brows(w.moe.edn, T * s.top_k),
                        brows(w.moe.ew, T),
                        brows(w.moe.sorted, T * s.top_k),
                        RAD_W(w_lnorm),
                        brows(w.ln.q8, T),
                        brows(w.ln.s8, T),
                        RAD_NONE);
        } else {
            if (op_lat_ar && !ln_takes_ar(T))
                RAD_ISSUE_N(c, op_lat_ar, T * s.latent, brows(w.lat.x, T), RAD_NONE);
            step_ln_nq(c, T);
        }
        fc2.step(c, w.ln, w.out, T);
        if (op_fc2_ar) RAD_ISSUE_N(c, op_fc2_ar, T * s.embd, brows(w.out, T), RAD_NONE);
        if (use_side) sd.flush();
        else          shared.step(c, T);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_NEMOCHONK_LATENT_MOE_KTQ_H */
