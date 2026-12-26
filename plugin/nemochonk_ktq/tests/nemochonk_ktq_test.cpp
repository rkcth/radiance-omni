// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemochonk_ktq_test.cpp: Host unit tests for nemochonk_ktq invariants.
 *   1. NemoChonkMoe::configure_tp width-split (TP2/TP4) vs EP2/EP4 and pass_rows cap.
 *   2. NemoChonkMoe::declare_wire eff.x omission when no BF16 experts are used.
 *   3. GdpQ per-linear g8=128 vs g8=256 support (TP4 gdp_out K=384).
 *   4. Ml5Mtp draft_vocab_parts TP4 local rerank guard and opt-in eh_proj col-sharding.
 *   5. Mixed-trunk want_x1 and linear_needs_bf16_x guard.
 *   6. Auto-detected fc2 g8=128 col-sharding vs g8=256 replicated fallback.
 *   7. Full nemochonk_ktq::declare() MTP-3 (n_spec=3) single-prefix mtp.blk.72.* tensor names,
 *      shortlisted mtp.draft_vocab.ids (Keptn42 h406/h382) with & without draft_ids_remap,
 *      and non-empty ctx.scope trunk naming. */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../nemochonk_ktq.cpp"

namespace {

using namespace rad::arch;
using namespace nemochonk_ktq;

RadEncoding mk_iq8r(int64_t group) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    if (group == 256) {
        rad_enc_add_plane(&e, "scale", RAD_U8, 1, 256);
        rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    } else {
        rad_enc_add_plane(&e, "scale", RAD_BF16, 1, group);
    }
    return e;
}

RadEncoding mk_bf16() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "plain");
    rad_enc_add_plane(&e, "codes", RAD_BF16, 1, 1);
    return e;
}

RadEncoding mk_u2_head() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_U2, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F16, 1, 128);
    rad_enc_add_plane(&e, "zero", RAD_U8, 1, 128);
    return e;
}

RadEncoding mk_mxfp4() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_FP4E2M1, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_E8M0, 1, 32);
    return e;
}

const rad_fake::RecOp* find_op(const RadBuilder& b, const char* name) {
    for (const auto& o : b.ops)
        if (o.op == name) return &o;
    return nullptr;
}

int64_t op_param_i(const rad_fake::RecOp& o, const char* key, int64_t dflt = -999999) {
    for (const auto& p : o.p)
        if (p.key == key) return p.ival;
    return dflt;
}

const rad_fake::RecWeight* find_weight(const RadBuilder& b, const char* name) {
    for (const auto& w : b.weights)
        if (w.name == name) return &w;
    return nullptr;
}

void test_configure_tp_and_pass_rows() {
    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 512;
    s.top_k = 10;
    s.latent = 768;
    s.expert_ff = 4096;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    NemoChonkMoe::Config c{};
    /* TP1: whole experts, full width */
    assert(NemoChonkMoe::configure_tp(s, 1, 0, true, &c) == RAD_OK);
    assert(c.n_expert == 512 && c.expert_base == 0 && c.n_ff_exp == 4096);

    /* TP2 width-split: all 512 experts, half width 2048 */
    c = {};
    assert(NemoChonkMoe::configure_tp(s, 2, 1, true, &c) == RAD_OK);
    assert(c.n_expert == 512 && c.expert_base == 0 && c.n_ff_exp == 2048);

    /* TP2 EP2: 256 experts/rank, full width 4096 */
    c = {};
    assert(NemoChonkMoe::configure_tp(s, 2, 1, false, &c) == RAD_OK);
    assert(c.n_expert == 256 && c.expert_base == 256 && c.n_ff_exp == 4096);

    /* TP4 width-split: all 512 experts, quarter width 1024 */
    c = {};
    assert(NemoChonkMoe::configure_tp(s, 4, 3, true, &c) == RAD_OK);
    assert(c.n_expert == 512 && c.expert_base == 0 && c.n_ff_exp == 1024);

    /* pass_rows cap for 1M context @ batch=4096, and RADIANCE_NEMO_MOE_PASS_ROWS=8192 override. */
    Geom g{};
    g.max_tok = 4096;
    c = {};
    assert(NemoChonkMoe::pass_rows(g, c) == 2048);
    g.max_tok = 1024;
    assert(NemoChonkMoe::pass_rows(g, c) == 1024);
    setenv("RADIANCE_NEMO_MOE_PASS_ROWS", "8192", 1);
    {
        int64_t moe_pass_cap = 4096;
        if (const char* env_pr = std::getenv("RADIANCE_NEMO_MOE_PASS_ROWS")) {
            const long long v = std::atoll(env_pr);
            if (v >= 128 && v <= 16384) moe_pass_cap = (int64_t)v;
        }
        g.max_tok = 8192;
        c.rows = g.max_tok > moe_pass_cap ? moe_pass_cap : g.max_tok;
        assert(NemoChonkMoe::pass_rows(g, c) == 8192);
    }
    unsetenv("RADIANCE_NEMO_MOE_PASS_ROWS");

    std::printf("  -> configure_tp (TP1/TP2/TP4 WS & EP) + pass_rows(4096)==2048 / 8192 override OK\n");
}

void test_declare_wire_eff_x_omission() {
    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 512;
    s.top_k = 10;
    s.latent = 768;
    s.expert_ff = 4096;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 4096;
    g.max_seqs = 8;
    g.world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.i8_group = 256;

    NemoChonkMoe::Config cfg{};
    assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

    /* Quantized experts (need_eff_x=false): eff.x must be omitted (0) to free ~450 MiB/card. */
    {
        RadBuilder b{};
        Names nm{};
        NemoChonkMoe::Wire w{};
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 256) == RAD_OK);
        assert(w.moe.eff.x == 0);
        assert(w.moe.eff.q != 0 && w.moe.eff.s != 0);
    }
    /* BF16 experts (need_eff_x=true): eff.x must be declared. */
    {
        RadBuilder b{};
        Names nm{};
        NemoChonkMoe::Wire w{};
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, true, 256) == RAD_OK);
        assert(w.moe.eff.x != 0);
    }
    std::printf("  -> declare_wire eff.x omission OK\n");
}

void test_gdp_per_linear_g8_tp4() {
    RadBuilder b{};
    b.encs = {
        { "blk.0.gdp_in.weight", mk_iq8r(256) },
        { "layers.0.attention.wq.weight", mk_iq8r(256) },
        { "layers.0.attention.wk.weight", mk_iq8r(256) },
        { "layers.0.attention.wv.weight", mk_iq8r(256) },
        { "layers.0.attention.wo_gate.weight", mk_iq8r(256) },
        { "layers.0.attention.w_decay.weight", mk_bf16() },
        { "layers.0.attention.w_beta.weight", mk_bf16() },
        /* TP4 gdp_out has K/rank = 384 (divisible by 128, not 256): g8=128 IQ8R weight. */
        { "blk.0.gdp_out.weight", mk_iq8r(128) },
        { "layers.0.attention.wo.weight", mk_iq8r(128) },
    };

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 64;
    g.max_seqs = 4;
    g.world = 4;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 256;

    GdpQ::Config cfg{};
    cfg.n_head_all = 24;
    cfg.n_head = 6; /* TP4: 6 * 64 = 384 */
    cfg.head_k = 128;
    cfg.head_v = 64;
    cfg.conv_width = 4;
    cfg.householder = 3;
    cfg.norm_eps = 1e-5;

    Names nm{};
    GdpQ::Wire w{};
    w.h.x = decl_b(&b, "act_x", RAD_BF16, { 64, 3072 });
    w.h.q8 = decl_b(&b, "act_q8", RAD_I8, { 64, 3072 });
    w.h.s8 = decl_b(&b, "act_s8", RAD_F32, { 64, 3072 / 256 });
    w.h.g8 = 256;
    w.h.q8_fed = true;
    w.h.q8_rot = true;
    w.out = decl_b(&b, "branch", RAD_BF16, { 64, 3072 });
    RadKVGroupDecl sdecl{};
    sdecl.kind = RAD_KV_LINEAR;
    sdecl.dtype = RAD_F32;
    sdecl.n_head_kv = cfg.n_head;
    sdecl.state_dim[0] = cfg.head_v;
    sdecl.state_dim[1] = cfg.head_k;
    RadKVGroupDecl cdecl{};
    cdecl.kind = RAD_KV_CONV;
    cdecl.dtype = RAD_BF16;
    cdecl.n_head_kv = 1;
    cdecl.head_dim = cfg.conv_dim();
    cdecl.conv_width = cfg.conv_width;
    rad_kvgroup kv_state = rad_decl_kv_group(&b, "gdp_s", &sdecl);
    rad_kvgroup kv_conv = rad_decl_kv_group(&b, "gdp_c", &cdecl);
    assert(GdpQ::buffers(&b, nm, g, cfg, &w, true, 128) == RAD_OK);

    GdpQ gdp{};
    assert(gdp.declare(&b, nm, g, cfg, 0, kv_state, kv_conv, w,
                       GdpQ::Src::from(nm, "layers.0.attention")) == RAD_OK);
    assert(gdp.out.probed_i8 && gdp.out.probed_g8 == 128);
    const auto* post = find_op(b, "gdp_post_had_quant_i8g");
    assert(post != nullptr);
    assert(op_param_i(*post, "group") == 128);
    std::printf("  -> GdpQ TP4 per-linear g8=128 (K/rank=384) OK\n");
}

void test_mtp_tp4_rerank_and_eh_shard() {
    auto run_mtp_case = [&](int world, int rank, int64_t parts, bool expect_rerank, bool expect_eh_sharded) {
        RadBuilder b{};
        RadEncoding id_enc{};
        rad_enc_clear(&id_enc);
        rad_enc_copy_str(id_enc.scheme, "plain");
        rad_enc_add_plane(&id_enc, "codes", RAD_I32, 1, 1);
        b.encs = {
            { "mtp.eh_proj.weight", mk_iq8r(256) },
            { "mtp_linear.weight", mk_iq8r(256) },
            { "mtp.draft_head.weight", mk_u2_head() },
            { "mtp.draft_vocab.ids", id_enc },
        };
        b.shapes["mtp.draft_head.weight"] = { 98304, 3072 };
        b.shapes["mtp.draft_vocab.ids"] = { 98304 };

        Geom g{};
        g.n_embd = 3072;
        g.n_vocab_all = 131072;
        g.n_vocab = 131072 / world;
        g.vocab_off = rank * g.n_vocab;
        g.max_tok = 64;
        g.max_seqs = 8;
        g.max_logit_rows = 32;
        g.max_spec = 3;
        g.world = world;
        g.rank = rank;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 256;

        Ml5Mtp::Wire w{};
        w.final_hidden = decl_b(&b, "fh", RAD_BF16, { 64, 3072 });
        w.logits = decl_b(&b, "lg", RAD_F32, { 32, g.n_vocab });
        w.branch = decl_b(&b, "br", RAD_BF16, { 64, 3072 });
        w.sout = decl_b(&b, "so", RAD_BF16, { 64, 3072 });
        w.token = decl_w(&b, "tok", RAD_BF16, { g.n_vocab, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_layer(0));
        w.head = decl_w(&b, "head", RAD_I8, { g.n_vocab, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_layer(0));
        w.lm_ckpt = "output.weight";
        w.head_dtype = RAD_I8;
        w.draft_vocab_parts = parts;
        w.act.x = decl_b(&b, "ax", RAD_BF16, { 64, 3072 });
        w.act.q8 = decl_b(&b, "aq", RAD_I8, { 64, 3072 });
        w.act.s8 = decl_b(&b, "as", RAD_F32, { 64, 12 });
        w.act.g8 = 256;
        w.act.q8_fed = true;
        w.act.q8_rot = true;
        w.route.x = decl_b(&b, "rx", RAD_BF16, { 64, 3072 });
        w.route.q8 = decl_b(&b, "rq", RAD_I8, { 64, 3072 });
        w.route.s8 = decl_b(&b, "rs", RAD_F32, { 64, 12 });
        w.route.g8 = 256;
        w.route.q8_fed = true;
        w.route.q8_rot = true;

        Ml5Mtp mtp{};
        assert(mtp.declare_inputs(&b, g, w, 72) == RAD_OK);
        assert(mtp.eh_sharded == expect_eh_sharded);
        if (expect_eh_sharded) {
            assert(mtp.eh_lin.a_full_k == 6144);
            assert(mtp.eh_lin.a_col_off == (int64_t)rank * (6144 / world));
            const auto* wt = find_weight(b, "mtp.eh_proj.weight");
            assert(wt != nullptr && wt->d.shard == RAD_SHARD_COL);
        }
        assert(mtp.declare_join(&b) == RAD_OK);
        assert(mtp.declare_head(&b, false) == RAD_OK);
        assert((mtp.dhead.op_drerank != 0) == expect_rerank);
    };

    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    run_mtp_case(2, 0, 2, true, false);  /* default: replicated eh_proj for full F32 accuracy */
    setenv("RADIANCE_NEMO_MTP_SHARD_EH", "1", 1);
    run_mtp_case(2, 1, 2, true, true);   /* TP2 + parts=2: rerank ON, eh sharded opt-in */
    run_mtp_case(4, 2, 2, false, true);  /* TP4 + parts=2: rerank OFF (partition guard), eh sharded */
    run_mtp_case(4, 2, 4, true, true);   /* TP4 + parts=4: rerank ON, eh sharded */
    unsetenv("RADIANCE_NEMO_MTP_SHARD_EH");
    std::printf("  -> Ml5Mtp draft_vocab_parts TP4 guard + eh_proj opt-in col-shard OK\n");
}

void test_mixed_trunk_reads_x_guard() {
    RadBuilder b{};
    b.encs = {
        { "w_iq8r.weight", mk_iq8r(256) },
        { "w_bf16.weight", mk_bf16() },
    };
    ActQ act{};
    act.q8_fed = true;
    act.q8_rot = true;
    act.g8 = 256;

    LinearQ l_iq{}, l_bf{};
    l_iq.probed_i8 = true;
    l_iq.probed_g8 = 256;
    l_bf.probed_i8 = false;
    assert(!linear_needs_bf16_x(&b, l_iq, act, "w_iq8r.weight"));
    assert(linear_needs_bf16_x(&b, l_bf, act, "w_bf16.weight"));
    /* Mismatched group (128 vs 256) must also require bf16 x. */
    l_iq.probed_g8 = 128;
    assert(linear_needs_bf16_x(&b, l_iq, act, "w_iq8r.weight"));
    std::printf("  -> linear_needs_bf16_x mixed-trunk guard OK\n");
}

void test_fc2_auto_col_shard() {
    auto run_fc2_case = [&](int64_t fc2_g8, bool expect_sharded) {
        RadBuilder b{};
        const char* pre = "layers.4";
        b.encs = {
            { "blk.4.ffn_latent_in.weight", mk_iq8r(256) },
            { "layers.4.routed_expert_down_proj.weight", mk_iq8r(256) },
            { "blk.4.ffn_latent_out.weight", mk_iq8r(fc2_g8) },
            { "layers.4.routed_expert_up_proj.weight", mk_iq8r(fc2_g8) },
            { "blk.4.ffn_up_shexp.weight", mk_iq8r(256) },
            { "blk.4.ffn_down_shexp.weight", mk_iq8r(256) },
            { "layers.4.shared_experts.w1.weight", mk_iq8r(256) },
            { "layers.4.shared_experts.w2.weight", mk_iq8r(256) },
            { "blk.4.ffn_gate_inp.weight", mk_bf16() },
            { "layers.4.router.weight", mk_bf16() },
            { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
            { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
            { "layers.4.experts.", mk_mxfp4() },
        };

        NemoChonkFfnShape s{};
        s.embd = 3072;
        s.dense_ff = 12288;
        s.experts = 4;
        s.top_k = 2;
        s.latent = 768;
        s.expert_ff = 512;
        s.shared_ff = 4096;
        s.route_scale = 2.0;
        s.clamp = 16.0;
        s.eps = 1e-5;

        Geom g{};
        g.n_embd = 3072;
        g.max_tok = 64;
        g.max_seqs = 4;
        g.world = 2;
        g.rank = 1;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 256;

        NemoChonkMoe::Config cfg{};
        cfg.combine = false;
        assert(NemoChonkMoe::configure_tp(s, 2, 1, true, &cfg) == RAD_OK);

        Names nm{};
        NemoChonkMoe::Wire w{};
        w.shortcut.x = decl_b(&b, "sc_x", RAD_BF16, { 64, 3072 });
        w.shortcut.q8 = decl_b(&b, "sc_q", RAD_I8, { 64, 3072 });
        w.shortcut.s8 = decl_b(&b, "sc_s", RAD_F32, { 64, 12 });
        w.shortcut.g8 = 256;
        w.shortcut.q8_fed = true;
        w.shortcut.q8_rot = true;
        w.in.x = decl_b(&b, "in_x", RAD_BF16, { 64, 3072 });
        w.in.q8 = decl_b(&b, "in_q", RAD_I8, { 64, 3072 });
        w.in.s8 = decl_b(&b, "in_s", RAD_F32, { 64, 12 });
        w.in.g8 = 256;
        w.in.q8_fed = true;
        w.in.q8_rot = true;
        w.out = decl_b(&b, "out", RAD_BF16, { 64, 3072 });
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, fc2_g8) == RAD_OK);

        NemoChonkMoe moe{};
        assert(moe.declare(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);
        assert(moe.fc2_sharded == expect_sharded);
        const auto* wt = find_weight(b, "blk.4.ffn_latent_out.weight");
        assert(wt != nullptr);
        assert(wt->d.shard == (expect_sharded ? RAD_SHARD_COL : RAD_SHARD_NONE));
    };

    run_fc2_case(128, true);
    run_fc2_case(256, false);
    std::printf("  -> NemoChonkMoe auto fc2 col-shard (g8=128 sharded, g8=256 replicated) OK\n");
}

void test_moe_wire6_ln_ar_and_mx_slots() {
    RadBuilder b{};
    const char* pre = "layers.4";
    b.encs = {
        { "blk.4.ffn_latent_in.weight", mk_iq8r(256) },
        { "layers.4.routed_expert_down_proj.weight", mk_iq8r(256) },
        { "blk.4.ffn_latent_out.weight", mk_iq8r(128) },
        { "layers.4.routed_expert_up_proj.weight", mk_iq8r(128) },
        { "blk.4.ffn_up_shexp.weight", mk_iq8r(256) },
        { "blk.4.ffn_down_shexp.weight", mk_iq8r(256) },
        { "layers.4.shared_experts.w1.weight", mk_iq8r(256) },
        { "layers.4.shared_experts.w2.weight", mk_iq8r(256) },
        { "blk.4.ffn_gate_inp.weight", mk_bf16() },
        { "layers.4.router.weight", mk_bf16() },
        { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
        { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
        { "layers.4.experts.", mk_mxfp4() },
    };

    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 64;
    s.top_k = 22;
    s.latent = 768;
    s.expert_ff = 512;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 4096;
    g.max_seqs = 8;
    g.world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 256;
    g.wire_exact = false;
    g.wire_min_bytes = 36864;

    NemoChonkMoe::Config cfg{};
    cfg.combine = false;
    cfg.rows = 4096;
    assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

    Names nm{};
    NemoChonkMoe::Wire w{};
    w.shortcut.x = decl_b(&b, "sc_x", RAD_BF16, { 4096, 3072 });
    w.shortcut.q8 = decl_b(&b, "sc_q", RAD_I8, { 4096, 3072 });
    w.shortcut.s8 = decl_b(&b, "sc_s", RAD_F32, { 4096, 12 });
    w.shortcut.g8 = 256;
    w.shortcut.q8_fed = true;
    w.shortcut.q8_rot = true;
    w.in.x = decl_b(&b, "in_x", RAD_BF16, { 4096, 3072 });
    w.in.q8 = decl_b(&b, "in_q", RAD_I8, { 4096, 3072 });
    w.in.s8 = decl_b(&b, "in_s", RAD_F32, { 4096, 12 });
    w.in.g8 = 256;
    w.in.q8_fed = true;
    w.in.q8_rot = true;
    w.out = decl_b(&b, "out", RAD_BF16, { 4096, 3072 });
    assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128) == RAD_OK);

    unsetenv("RADIANCE_NEMO_MX_MAX_SLOTS");
    NemoChonkMoe moe{};
    assert(moe.declare(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);
    /* Direct RAD_OP_OPT(wire=6) resolves for s.latent = 768 on stock v2.11.0 libr4d.so. */
    assert(moe.ln_nq.op_arn != 0 && moe.ln_nq.op_arn6 != 0);
    assert(moe.ln_takes_ar(8) && moe.ln_takes_ar(4096));
    assert(moe.moe.mx_decode_max_rows == 32);
    std::printf("  -> NemoChonkMoe ln_nq kArAny (n=768 exact + wire=6) + top_k=22 mx_decode_max_rows==32 OK\n");
}

void test_wide_write_prefill_fusions() {
    WideResid::Config wc{};
    wc.streams = 3;
    wc.max_forget = 0.1;

    auto mk_geom = [](bool wire_exact, int world) {
        Geom g{};
        g.n_embd = 3072;
        g.max_tok = 4096;
        g.max_seqs = 8;
        g.world = world;
        g.rank = 0;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 256;
        g.wire_exact = wire_exact;
        return g;
    };

    /* Case A: TP2 exact wire uses stock ar_wres_write_read_had_quant_i8g for M > 64 when (!u2 || red_u2). */
    {
        RadBuilder b{};
        b.undeclared.insert("wres_write_read_norm_had_quant_i8g");
        b.undeclared.insert("wres_write_read2_norm_had_quant_i8g");
        Names nm{};
        Geom g = mk_geom(true, 2);
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 4096, 9216 }, RAD_BUF_PERSIST);
        rad_buf u = decl_b(&b, "u", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        ActQ o1{};
        o1.x = decl_b(&b, "o1x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.q8 = decl_b(&b, "o1q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.s8 = decl_b(&b, "o1s", RAD_F32, { 4096, 12 }, RAD_BUF_PERSIST);
        o1.g8 = 256; o1.q8_fed = true; o1.q8_rot = true;
        WideWrite::NextRead nr{};
        nr.ports = 1;
        nr.r1 = decl_w(&b, "r1", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.w1 = decl_w(&b, "w1", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.out1 = o1;
        nr.want_x1 = false;

        WideWrite ww{};
        WideWrite::Src ws{ "w.wl", "w.rl" };
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, u2, S, true, &nr, true) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.op_ar_write_read_pf != 0);
        assert(ww.fused_read_rows() == 4096);

        RadCtx ctx{ &b };
        ww.step(&ctx, 1024);
        assert(ctx.issues.size() == 1);
        assert(b.op_of(ctx.issues[0].op)->op == "ar_wres_write_read_had_quant_i8g");
        assert(report_lint(lint_step(b, { &ctx })) == 0);

        /* Unreduced u2 (reduce_u2 == false) must NOT fuse into stock ar_wres_write_read_had_quant_i8g. */
        WideWrite ww_rep{};
        assert(ww_rep.declare(&b, nm, g, wc, 1, "blk.1.w", ws, u, u2, S, true, &nr, false) == RAD_OK);
        assert(ww_rep.op_ar_write_read_pf == 0);
        assert(ww_rep.fused_read_rows() == 64);
    }

    /* Case B: wht6 wire fallback uses local wres_write_read* after all_reduce when wht6 fused op is absent. */
    {
        RadBuilder b{};
        b.undeclared.insert("ar_wres_write_readout_wht6_rmsnorm");
        Names nm{};
        Geom g = mk_geom(false, 2);
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 4096, 9216 }, RAD_BUF_PERSIST);
        rad_buf u = decl_b(&b, "u", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf fh = decl_b(&b, "fh", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        WideWrite::NextRead nr{};
        nr.ports = 3;
        nr.r1 = decl_w(&b, "r_out", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.w1 = decl_w(&b, "w_out", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.readout_y = fh;

        WideWrite ww{};
        WideWrite::Src ws{ "w.wl", "w.rl" };
        assert(ww.declare(&b, nm, g, wc, 63, "blk.63.w", ws, u, 0, S, true, &nr, false) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.op_ar_write_read_wht6_pf == 0 && ww.op_write_read != 0);
        assert(ww.fused_read_rows() == 4096);

        RadCtx ctx{ &b };
        ww.step(&ctx, 1024);
        assert(ctx.issues.size() == 2);
        assert(b.op_of(ctx.issues[0].op)->op == "all_reduce");
        assert(b.op_of(ctx.issues[1].op)->op == "wres_write_readout_rmsnorm");
        assert(report_lint(lint_step(b, { &ctx })) == 0);
    }

    /* Case C: TP2 wht6 fused prefill ops (1-port, 2-port, readout) skip pre_add_u2, all_reduce,
     * and local wres_write_read*, and respect RADIANCE_NEMO_WHT6_WRES_FUSE=0. */
    for (int ports : { 1, 2, 3 }) {
        unsetenv("RADIANCE_NEMO_WHT6_WRES_FUSE");
        RadBuilder b{};
        Names nm{};
        Geom g = mk_geom(false, 2);
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 4096, 9216 }, RAD_BUF_PERSIST);
        rad_buf u = decl_b(&b, "u", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf u2 = decl_b(&b, "u2", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        rad_buf fh = decl_b(&b, "fh", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        ActQ o1{}, o2{};
        o1.x = decl_b(&b, "o1x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.q8 = decl_b(&b, "o1q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        o1.s8 = decl_b(&b, "o1s", RAD_F32, { 4096, 12 }, RAD_BUF_PERSIST);
        o1.g8 = 256; o1.q8_fed = true; o1.q8_rot = true;
        o2.x = decl_b(&b, "o2x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        o2.q8 = decl_b(&b, "o2q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        o2.s8 = decl_b(&b, "o2s", RAD_F32, { 4096, 12 }, RAD_BUF_PERSIST);
        o2.g8 = 256; o2.q8_fed = true; o2.q8_rot = true;
        WideWrite::NextRead nr{};
        nr.ports = ports;
        nr.r1 = decl_w(&b, "r1", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        nr.w1 = decl_w(&b, "w1", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        if (ports == 3) {
            nr.readout_y = fh;
        } else {
            nr.out1 = o1;
            nr.want_x1 = false;
            if (ports == 2) {
                nr.r2 = decl_w(&b, "r2", RAD_F32, { 3 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
                nr.w2 = decl_w(&b, "w2", RAD_F32, { 3072 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
                nr.out2 = o2;
                nr.want_x2 = false;
            }
        }
        WideWrite ww{};
        WideWrite::Src ws{ "w.wl", "w.rl" };
        assert(ww.declare(&b, nm, g, wc, 0, "blk.0.w", ws, u, ports == 1 ? u2 : (rad_buf)0, S,
                          true, &nr, ports == 1) == RAD_OK);
        assert(ww.op_ar_write_read != 0 && ww.op_ar_write_read_wht6_pf != 0);
        assert(ww.op_pre_add_u2 == 0 && ww.op_ar_fallback == 0 && ww.op_write_read == 0);
        assert(ww.fused_read_rows() == 4096);

        const char* want_pf = (ports == 3) ? "ar_wres_write_readout_wht6_rmsnorm"
                            : (ports == 2) ? "ar_wres_write_read2_wht6_had_quant_i8g"
                                           : "ar_wres_write_read_wht6_had_quant_i8g";
        const char* want_dc = (ports == 3) ? "ar_wres_write_readout_rmsnorm"
                            : (ports == 2) ? "ar_wres_write_read2_norm_had_quant_i8g"
                                           : "ar_wres_write_read_norm_had_quant_i8g";
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 1024);
            assert(ctx.issues.size() == 1);
            assert(b.op_of(ctx.issues[0].op)->op == want_pf);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }
        {
            RadCtx ctx{ &b };
            ww.step(&ctx, 16);
            assert(ctx.issues.size() == 1);
            assert(b.op_of(ctx.issues[0].op)->op == want_dc);
            assert(report_lint(lint_step(b, { &ctx })) == 0);
        }

        setenv("RADIANCE_NEMO_WHT6_WRES_FUSE", "0", 1);
        WideWrite ww_off{};
        assert(ww_off.declare(&b, nm, g, wc, 1, "blk.1.w", ws, u, 0, S, true, &nr, false) == RAD_OK);
        assert(ww_off.op_ar_write_read_wht6_pf == 0 && ww_off.op_ar_fallback != 0);
        unsetenv("RADIANCE_NEMO_WHT6_WRES_FUSE");
    }
    std::printf("  -> WideWrite prefill fusions (exact ARC2 + wht6 1/2/out fused + fallback) + lint_step OK\n");
}

void test_sdsa_mtp_pruning_and_l3_slicing() {
    RadBuilder b{};
    b.encs = {
        { "attn_qkv.weight", mk_iq8r(256) },
        { "wq.weight", mk_iq8r(256) },
        { "wk.weight", mk_iq8r(256) },
        { "wv.weight", mk_iq8r(256) },
        { "attn_idx_wq_b.weight", mk_iq8r(256) },
        { "indexer.wq_b.weight", mk_iq8r(256) },
        { "attn_output.weight", mk_iq8r(256) },
        { "wo.weight", mk_iq8r(256) },
        { "mtp.eh_proj.weight", mk_iq8r(256) },
        { "mtp_linear.weight", mk_iq8r(256) },
        { "mtp.draft_head.weight", mk_u2_head() },
    };
    b.shapes["mtp.draft_head.weight"] = { 131072, 3072 };

    Geom g{};
    g.n_embd = 3072;
    g.n_vocab_all = 131072;
    g.n_vocab = 65536;
    g.vocab_off = 0;
    g.max_tok = 4096;
    g.max_ctx = 65536;
    g.max_seqs = 8;
    g.max_logit_rows = 32;
    g.max_spec = 3;
    g.world = 2;
    g.attn_world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 256;

    Names nm{ "mtp" };
    ActQ act{}, route{};
    act.x = decl_b(&b, "act_x", RAD_BF16, { 4096, 3072 });
    act.q8 = decl_b(&b, "act_q", RAD_I8, { 4096, 3072 });
    act.s8 = decl_b(&b, "act_s", RAD_F32, { 4096, 12 });
    act.g8 = 256; act.q8_fed = true; act.q8_rot = true;
    route.x = decl_b(&b, "rt_x", RAD_BF16, { 4096, 3072 });
    route.q8 = decl_b(&b, "rt_q", RAD_I8, { 4096, 3072 });
    route.s8 = decl_b(&b, "rt_s", RAD_F32, { 4096, 12 });
    route.g8 = 256; route.q8_fed = true; route.q8_rot = true;
    rad_buf branch = decl_b(&b, "branch", RAD_BF16, { 4096, 3072 });
    rad_buf sout = decl_b(&b, "sout", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
    rad_buf fh = decl_b(&b, "fh", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
    rad_buf logits = decl_b(&b, "logits", RAD_F32, { 32, 65536 }, RAD_BUF_PERSIST);
    rad_weight tok = decl_w(&b, "tok", RAD_BF16, { 65536, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    rad_weight head = decl_w(&b, "head", RAD_I8, { 65536, 3072 }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    Sdsa::Wire sw{};
    sw.in = act;
    sw.out = branch;
    assert(Sdsa::declare_wire(&b, nm, g, &sw) == RAD_OK);

    Ml5Mtp mtp{};
    Ml5Mtp::Wire mw{};
    mw.final_hidden = fh;
    mw.logits = logits;
    mw.branch = branch;
    mw.sout = sout;
    mw.token = tok;
    mw.head = head;
    mw.lm_ckpt = "output.weight";
    mw.head_dtype = RAD_I8;
    mw.act = act;
    mw.route = route;
    assert(mtp.declare_inputs(&b, g, mw, 72) == RAD_OK);

    Sdsa sdsa{};
    Sdsa::Caches caches{};
    Sdsa::Config sc{};
    sc.fp8_kv = true;
    sc.reduce_out = false;
    sc.prune_history = true;
    assert(sdsa.declare(&b, nm, g, 72, sw, "mtp_layers.0.attention", &caches, sc) == RAD_OK);
    assert(mtp.declare_join(&b, false) == RAD_OK);
    assert(mtp.declare_head(&b, false) == RAD_OK);

    std::vector<int32_t> tok_ids(4096, 1), pos(4096, 0), slots(4096, 0);
    for (int i = 0; i < 4096; ++i) pos[i] = 61440 + i;
    std::vector<int32_t> bt(8 * 4096, 0);
    int32_t cu1[2] = { 0, 4096 };
    int32_t out_id1[1] = { 4095 };
    int32_t seq_ids8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t seqused8[8] = { 512, 3000, 1024, 4096, 2500, 3100, 800, 1200 };
    int32_t cu8[9] = { 0, 3, 6, 9, 12, 15, 18, 21, 24 };
    int32_t draft_ids8[8] = { 2, 5, 8, 11, 14, 17, 20, 23 };

    auto mk_kv_batches = [&](int64_t pitch, std::vector<RadKVGroupBatch>& kvb) {
        kvb.assign(2, RadKVGroupBatch{});
        const rad_kvgroup kgs[2] = { caches.core, caches.index };
        for (int idx = 0; idx < 2; ++idx) {
            kvb[idx].group = kgs[idx];
            kvb[idx].slot_mapping = slots.data();
            kvb[idx].block_table = bt.data();
            kvb[idx].block_table_pitch = pitch;
            kvb[idx].seqused = seqused8;
        }
    };

    /* 1) 64K single-sequence prefill chunk: 64 MiB L3 cap slices 4096 rows into 16 x 256-row slices. */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(4096, kvb); /* 4096 * 16 = 65536 live_cols */
        RadBatch batch{};
        batch.n_tok = 4096;
        batch.n_seq = 1;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c_in{ &b, &batch }, c_sdsa{ &b, &batch };
        batch.draft_pass = -1;
        batch.n_out = 1;
        batch.out_ids = out_id1;
        mtp.step_inputs(&c_in, &batch);
        sdsa.step(&c_sdsa, &batch);
        int score_calls = 0;
        for (const auto& is : c_sdsa.issues) {
            if (b.op_of(is.op)->op == "dsa_token_score") {
                ++score_calls;
                assert(is.n == 256);
            }
        }
        assert(score_calls == 16);
        assert(report_lint(lint_step(b, { &c_in, &c_sdsa })) == 0);
    }

    /* 2) step_kv_only (non-final prefill chunk, n_draft_out == 0): zero mqa_attn_sparse issued. */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(4096, kvb);
        RadBatch batch{};
        batch.n_tok = 4096;
        batch.n_seq = 1;
        batch.draft_pass = -1;
        batch.n_draft_out = 0;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_kv_only(&c, &batch);
        for (const auto& is : c.issues)
            assert(b.op_of(is.op)->op != "mqa_attn_sparse");
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    /* 3) step_history_tail1 + step_join_pruned (final prefill chunk / b=1 verify, sparse > 2048). */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(4096, kvb);
        RadBatch batch{};
        batch.n_tok = 4096;
        batch.n_seq = 1;
        batch.draft_pass = -1;
        batch.n_out = 1;
        batch.out_ids = out_id1;
        batch.n_draft_out = 1;
        batch.draft_out_ids = out_id1;
        batch.seq_ids = seq_ids8;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_history_tail1(&c, &batch);
        mtp.step_join_pruned(&c, &batch);
        mtp.step_head(&c, &batch);
        bool saw_attn1 = false;
        for (const auto& is : c.issues) {
            if (b.op_of(is.op)->op == "mqa_attn_sparse") {
                saw_attn1 = true;
                assert(is.n == 1);
            }
        }
        assert(saw_attn1);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    /* 4) step_history_pruned + step_join_pruned (c=8 verify T=24 -> S=8, both dense<=2048 and sparse>2048). */
    for (int64_t pitch : { (int64_t)64, (int64_t)256 }) {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(pitch, kvb);
        RadBatch batch{};
        batch.n_tok = 24;
        batch.n_seq = 8;
        batch.draft_pass = -1;
        batch.n_out = 8;
        batch.out_ids = draft_ids8;
        batch.n_draft_out = 8;
        batch.draft_out_ids = draft_ids8;
        batch.seq_ids = seq_ids8;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu8;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        assert(sdsa.can_prune_history(&batch));
        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_history_pruned(&c, &batch);
        mtp.step_join_pruned(&c, &batch);
        mtp.step_head(&c, &batch);
        bool saw_attn8 = false;
        int dense_prep_cnt = 0, kv_store_cnt = 0, idx_store_cnt = 0, dense_slots_cnt = 0;
        for (const auto& is : c.issues) {
            const std::string& on = b.op_of(is.op)->op;
            if (on == "mqa_attn_sparse") {
                saw_attn8 = true;
                assert(is.n == 8);
            }
            if (on == "sdsa_dense_prep") ++dense_prep_cnt;
            if (on == "kv_store_fp8ds") ++kv_store_cnt;
            if (on == "sdsa_idx_k_store_gate") ++idx_store_cnt;
            if (on == "sdsa_dense_slots") ++dense_slots_cnt;
        }
        assert(saw_attn8);
        if (pitch == 64) {
            assert(dense_prep_cnt == 1 && kv_store_cnt == 0 && idx_store_cnt == 0 &&
                   dense_slots_cnt == 1);
        } else {
            assert(dense_prep_cnt == 0 && kv_store_cnt == 1 && idx_store_cnt == 1);
        }
        assert(report_lint(lint_step(b, { &c })) == 0);
    }

    /* 5) step_history_tail1 dense <= 2048 (T=8, pitch=64): fuses into 1 sdsa_dense_prep launch
     * and feeds row T-1 of slots/length into attention. */
    {
        std::vector<RadKVGroupBatch> kvb;
        mk_kv_batches(64, kvb);
        int32_t cu1_t[2] = { 0, 8 };
        int32_t out_id_t[1] = { 7 };
        RadBatch batch{};
        batch.n_tok = 8;
        batch.n_seq = 1;
        batch.draft_pass = -1;
        batch.n_out = 1;
        batch.out_ids = out_id_t;
        batch.n_draft_out = 1;
        batch.draft_out_ids = out_id_t;
        batch.seq_ids = seq_ids8;
        batch.token_ids = tok_ids.data();
        batch.positions = pos.data();
        batch.cu_seqlens = cu1_t;
        batch.kv = kvb.data();
        batch.n_kv_groups = (int)kvb.size();

        RadCtx c{ &b, &batch };
        mtp.step_inputs(&c, &batch);
        sdsa.step_history_tail1(&c, &batch);
        mtp.step_join_pruned(&c, &batch);
        mtp.step_head(&c, &batch);
        int dense_prep_cnt = 0, kv_store_cnt = 0, idx_store_cnt = 0, dense_slots_cnt = 0;
        bool saw_attn1 = false;
        for (const auto& is : c.issues) {
            const std::string& on = b.op_of(is.op)->op;
            if (on == "sdsa_dense_prep") ++dense_prep_cnt;
            if (on == "kv_store_fp8ds") ++kv_store_cnt;
            if (on == "sdsa_idx_k_store_gate") ++idx_store_cnt;
            if (on == "sdsa_dense_slots") ++dense_slots_cnt;
            if (on == "mqa_attn_sparse") {
                saw_attn1 = true;
                assert(is.n == 1);
                assert(is.opd[2].offset == 7 * Sdsa::kTopk && is.opd[2].rows == 1);
                assert(is.opd[3].offset == 7 && is.opd[3].rows == 1);
            }
        }
        assert(saw_attn1 && dense_prep_cnt == 1 && kv_store_cnt == 0 &&
               idx_store_cnt == 0 && dense_slots_cnt == 0);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }
    std::printf("  -> Sdsa MTP history pruning (kv_only/tail1/pruned + dense_prep) + 64 MiB L3 slicing + lint_step OK\n");
}

void test_allg128_and_pack_ar3840() {
    for (int64_t tg8 : { (int64_t)256, (int64_t)128 }) {
        RadBuilder b{};
        const char* pre = "layers.4";
        b.encs = {
            { "blk.4.ffn_latent_in.weight", mk_iq8r(tg8) },
            { "layers.4.routed_expert_down_proj.weight", mk_iq8r(tg8) },
            { "blk.4.ffn_latent_out.weight", mk_iq8r(128) },
            { "layers.4.routed_expert_up_proj.weight", mk_iq8r(128) },
            { "blk.4.ffn_up_shexp.weight", mk_iq8r(tg8) },
            { "blk.4.ffn_down_shexp.weight", mk_iq8r(tg8) },
            { "layers.4.shared_experts.w1.weight", mk_iq8r(tg8) },
            { "layers.4.shared_experts.w2.weight", mk_iq8r(tg8) },
            { "blk.4.ffn_gate_inp.weight", mk_bf16() },
            { "layers.4.router.weight", mk_bf16() },
            { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
            { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
            { "layers.4.experts.", mk_mxfp4() },
        };

        NemoChonkFfnShape s{};
        s.embd = 3072;
        s.dense_ff = 12288;
        s.experts = 64;
        s.top_k = 22;
        s.latent = 768;
        s.expert_ff = 512;
        s.shared_ff = 4096;
        s.route_scale = 2.0;
        s.clamp = 16.0;
        s.eps = 1e-5;

        Geom g{};
        g.n_embd = 3072;
        g.max_tok = 1024;
        g.max_seqs = 8;
        g.world = 2;
        g.rank = 0;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = tg8;
        g.wire_exact = false;
        g.wire_min_bytes = 36864;

        WideResid::Config wc{};
        wc.streams = 3;
        wc.max_forget = 0.1;

        NemoChonkMoe::Config cfg{};
        cfg.combine = false;
        cfg.rows = 1024;
        assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

        Names nm{};
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 1024, 9216 }, RAD_BUF_PERSIST);
        rad_buf rd = decl_b(&b, "rd", RAD_BF16, { 1024, 3072 });
        rad_buf y = decl_b(&b, "y", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        ActQ act{}, route{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 1024, 3072 / tg8 }, RAD_BUF_PERSIST);
        act.g8 = tg8; act.q8_fed = true; act.q8_rot = true;
        route.x = decl_b(&b, "rt_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.q8 = decl_b(&b, "rt_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.s8 = decl_b(&b, "rt_s", RAD_F32, { 1024, 3072 / tg8 }, RAD_BUF_PERSIST);
        route.g8 = tg8; route.q8_fed = true; route.q8_rot = true;

        NemoChonkMoe::Wire w{};
        w.shortcut = route;
        w.in = act;
        w.out = y;
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128, tg8) == RAD_OK);

        WideRead ffn_rd{};
        WideRead::Src rsrc{ "layers.4.ffn_connection.reader.read_logit", "layers.4.ffn_norm.weight" };
        assert(ffn_rd.declare_weights(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc) == RAD_OK);

        NemoChonkMoe moe{};
        moe.shared_own_reduce = false;
        moe.fc2_own_reduce = false;
        assert(moe.declare_pre_ar(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);

        WideWrite mix_w{};
        WideWrite::NextRead mix_nr{};
        mix_nr.ports = 1;
        mix_nr.r1 = ffn_rd.logit;
        mix_nr.w1 = ffn_rd.gain;
        mix_nr.out1 = act;
        mix_nr.want_x1 = false;
        WideWrite::Src wsrc{ "layers.4.attn.writer.write_logit", "layers.4.attn.writer.discount.retention_logit" };
        assert(mix_w.declare(&b, nm, g, wc, 4, "blk.4.attn_write", wsrc, y, 0, S, true, &mix_nr) == RAD_OK);
        assert(ffn_rd.declare(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc, S, rd, act, false, true) == RAD_OK);

        NemoChonkMoe::PackAr3840Desc pk{};
        pk.u = y;
        pk.S = S;
        pk.wl = mix_w.wl;
        pk.rl = mix_w.rl;
        pk.r1 = ffn_rd.logit;
        pk.w1 = ffn_rd.gain;
        pk.ffn_out = act;
        pk.streams = wc.streams;
        pk.max_forget = wc.max_forget;
        pk.want_x1 = false;
        assert(moe.declare_post_ar(&b, nm, pre, &pk) == RAD_OK);

        if (tg8 == 128) {
            assert(moe.shared.op_up_relu2_i8g != 0);
            assert(moe.op_fc1_qfp8 != 0);
        } else {
            assert(moe.shared.op_up_relu2_i8g == 0);
            assert(moe.op_fc1_qfp8 == 0);
        }
        assert(moe.op_pack_ar3840 != 0);

        /* T = 4 decode/verify: uses packed 3840 collective + (on g128) gemm_nt_q_relu2_had_i8g. */
        {
            int32_t cu[2] = { 0, 4 };
            RadBatch batch{};
            batch.n_tok = 4;
            batch.n_seq = 1;
            batch.cu_seqlens = cu;
            RadCtx c{ &b, &batch };
            moe.step_pre_ar(&c, &batch);
            assert(moe.takes_pack_ar3840(4));
            moe.step_post_ar(&c, &batch);
            bool saw_pack = false, saw_up_r2 = false;
            for (const auto& is : c.issues) {
                const std::string& on = b.op_of(is.op)->op;
                if (on == "ar_wres_write_read_moe_gather_norm_had_quant_i8g") saw_pack = true;
                if (on == "gemm_nt_q_relu2_had_i8g") saw_up_r2 = true;
            }
            assert(saw_pack);
            assert(saw_up_r2 == (tg8 == 128));
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* T = 48 (> mx_decode_max_rows=32, <= 64): on g128 also exercises gemm_nt_q_quant_fp8. */
        {
            int32_t cu[2] = { 0, 48 };
            RadBatch batch{};
            batch.n_tok = 48;
            batch.n_seq = 1;
            batch.cu_seqlens = cu;
            RadCtx c{ &b, &batch };
            moe.step_pre_ar(&c, &batch);
            moe.step_post_ar(&c, &batch);
            bool saw_fc1_fp8 = false;
            for (const auto& is : c.issues)
                if (b.op_of(is.op)->op == "gemm_nt_q_quant_fp8") saw_fc1_fp8 = true;
            assert(saw_fc1_fp8 == (tg8 == 128));
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* T = 1024 prefill: falls back cleanly from packed 3840 to mix_write + wire=6 ln_nq. */
        {
            int32_t cu[2] = { 0, 1024 };
            RadBatch batch{};
            batch.n_tok = 1024;
            batch.n_seq = 1;
            batch.cu_seqlens = cu;
            RadCtx c{ &b, &batch };
            moe.step_pre_ar(&c, &batch);
            assert(!moe.takes_pack_ar3840(1024));
            mix_w.step(&c, 1024);
            if (1024 > mix_w.fused_read_rows()) ffn_rd.step(&c, 1024);
            moe.step_post_ar(&c, &batch);
            bool saw_arn6 = false;
            for (const auto& is : c.issues)
                if (is.op == moe.ln_nq.op_arn6) saw_arn6 = true;
            assert(saw_arn6);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }
    }
    std::printf("  -> allg128 (gemm_nt_q_relu2_had_i8g + gemm_nt_q_quant_fp8) + packed 3840 AR + lint_step OK\n");
}

void test_sdsa_tp2_row_shard() {
    for (int rank : { 0, 1 }) {
        RadBuilder b{};
        b.encs = {
            { "attn_qkv.weight", mk_iq8r(128) },
            { "wq.weight", mk_iq8r(128) },
            { "wk.weight", mk_iq8r(128) },
            { "wv.weight", mk_iq8r(128) },
            { "attn_idx_wq_b.weight", mk_iq8r(128) },
            { "indexer.wq_b.weight", mk_iq8r(128) },
            { "attn_output.weight", mk_iq8r(128) },
            { "wo.weight", mk_iq8r(128) },
        };

        Geom g{};
        g.n_embd = 3072;
        g.max_tok = 4096;
        g.max_ctx = 65536;
        g.max_seqs = 8;
        g.world = 2;
        g.attn_world = 2;
        g.rank = rank;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.eps = 1e-5;
        g.i8_group = 128;

        Names nm{};
        ActQ act{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 4096, 3072 }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 4096, 24 }, RAD_BUF_PERSIST);
        act.g8 = 128; act.q8_fed = true; act.q8_rot = true;
        rad_buf out = decl_b(&b, "out", RAD_BF16, { 4096, 3072 }, RAD_BUF_PERSIST);

        Sdsa::Wire sw{};
        sw.in = act;
        sw.out = out;
        unsetenv("RADIANCE_NEMO_SDSA_ROW_SHARD");
        assert(Sdsa::declare_wire(&b, nm, g, &sw) == RAD_OK);
        assert(sw.q_sh != 0 && sw.o_sh_q8 != 0 && sw.o_sh_s8 != 0);

        Sdsa sdsa{};
        Sdsa::Caches caches{};
        Sdsa::Config sc{};
        sc.fp8_kv = true;
        sc.reduce_out = false;
        assert(sdsa.declare(&b, nm, g, 5, sw, "layers.5.attention", &caches, sc) == RAD_OK);
        assert(sdsa.op_q_exch != 0 && sdsa.op_attn_sh_oq != 0 && sdsa.op_o_exch != 0);

        std::vector<int32_t> pos(4096, 0), slots(4096, 0), bt(4096, 0);
        for (int i = 0; i < 4096; ++i) pos[i] = 8192 + i;
        RadKVGroupBatch kvb[2] = {};
        kvb[0].group = caches.core;  kvb[0].slot_mapping = slots.data(); kvb[0].block_table = bt.data(); kvb[0].block_table_pitch = 1024;
        kvb[1].group = caches.index; kvb[1].slot_mapping = slots.data(); kvb[1].block_table = bt.data(); kvb[1].block_table_pitch = 1024;

        for (int64_t T : { (int64_t)4096, (int64_t)513 }) {
            int32_t cu[2] = { 0, (int32_t)T };
            RadBatch batch{};
            batch.n_tok = T;
            batch.n_seq = 1;
            batch.positions = pos.data();
            batch.cu_seqlens = cu;
            batch.kv = kvb;
            batch.n_kv_groups = 2;

            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            const int64_t expect_rn = (rank == 0) ? (T / 2) : (T - T / 2);
            const int64_t expect_sh = (T + 1) / 2;
            bool saw_q = false, saw_a = false, saw_o = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (ro->op == "sdsa_tp2_q_exchange") {
                    saw_q = true;
                    assert(is.n == T && is.opd[1].rows == expect_sh);
                }
                if (ro->op == "mqa_attn_sparse") {
                    saw_a = true;
                    assert(is.n == expect_rn);
                    assert(op_param_i(*ro, "heads") == 16);
                }
                if (ro->op == "sdsa_tp2_o_exchange_i8g") {
                    saw_o = true;
                    assert(is.n == T && is.opd[0].rows == expect_sh && is.opd[1].rows == expect_sh);
                }
            }
            assert(saw_q && saw_a && saw_o);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }

        /* With row-sharding disabled, M=128 must use fused mqa_attn_sparse (o_q/o_scale),
         * not unfused nemo_mqa_attn_sparse. */
        if (rank == 0) {
            setenv("RADIANCE_NEMO_SDSA_ROW_SHARD", "0", 1);
            int32_t cu[2] = { 0, 128 };
            RadBatch batch{};
            batch.n_tok = 128;
            batch.n_seq = 1;
            batch.positions = pos.data();
            batch.cu_seqlens = cu;
            batch.kv = kvb;
            batch.n_kv_groups = 2;
            RadCtx c{ &b, &batch };
            sdsa.step(&c, &batch);
            bool saw_pf_oq = false, saw_nemo_pf = false;
            for (const auto& is : c.issues) {
                const auto* ro = b.op_of(is.op);
                if (is.op == sdsa.op_attn_pf_oq && ro->op == "mqa_attn_sparse") saw_pf_oq = true;
                if (ro->op == "nemo_mqa_attn_sparse") saw_nemo_pf = true;
            }
            assert(saw_pf_oq && !saw_nemo_pf);
            assert(report_lint(lint_step(b, { &c })) == 0);
            unsetenv("RADIANCE_NEMO_SDSA_ROW_SHARD");
        }
    }
    std::printf("  -> Sdsa TP2 query-row sharding (even 4096 + odd 513, rank 0/1) + fused pf o_q + lint_step OK\n");
}

void test_prefill_overlap_gating() {
    NemoChonkFfnShape s{};
    s.embd = 3072;
    s.dense_ff = 12288;
    s.experts = 64;
    s.top_k = 10;
    s.latent = 768;
    s.expert_ff = 512;
    s.shared_ff = 4096;
    s.route_scale = 2.0;
    s.clamp = 16.0;
    s.eps = 1e-5;

    Geom g{};
    g.n_embd = 3072;
    g.max_tok = 1024;
    g.max_seqs = 8;
    g.world = 2;
    g.rank = 0;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.eps = 1e-5;
    g.i8_group = 128;
    g.wire_exact = false;
    g.wire_min_bytes = 36864;

    NemoChonkMoe::Config cfg{};
    cfg.combine = false;
    cfg.rows = 1024;
    assert(NemoChonkMoe::configure_tp(s, 2, 0, true, &cfg) == RAD_OK);

    /* Default (RADIANCE_NEMO_PREFILL_OVERLAP unset/0): zero rad_buf_concurrent registrations. */
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    assert(!NemoChonkMoe::want_prefill_overlap());
    {
        RadBuilder b{};
        Names nm{};
        NemoChonkMoe::Wire w{};
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128, 128) == RAD_OK);
        assert(b.concurrent.empty());
    }

    /* Opt-in (RADIANCE_NEMO_PREFILL_OVERLAP=1): lane-1 window + concurrent buffers + overlap at T > 64,
     * single-lane decode at T <= 64. */
    setenv("RADIANCE_NEMO_PREFILL_OVERLAP", "1", 1);
    assert(NemoChonkMoe::want_prefill_overlap());
    {
        RadBuilder b{};
        const char* pre = "layers.4";
        b.encs = {
            { "blk.4.ffn_latent_in.weight", mk_iq8r(128) },
            { "layers.4.routed_expert_down_proj.weight", mk_iq8r(128) },
            { "blk.4.ffn_latent_out.weight", mk_iq8r(128) },
            { "layers.4.routed_expert_up_proj.weight", mk_iq8r(128) },
            { "blk.4.ffn_up_shexp.weight", mk_iq8r(128) },
            { "blk.4.ffn_down_shexp.weight", mk_iq8r(128) },
            { "layers.4.shared_experts.w1.weight", mk_iq8r(128) },
            { "layers.4.shared_experts.w2.weight", mk_iq8r(128) },
            { "blk.4.ffn_gate_inp.weight", mk_bf16() },
            { "layers.4.router.weight", mk_bf16() },
            { "blk.4.ffn_up_exps.weight", mk_mxfp4() },
            { "blk.4.ffn_down_exps.weight", mk_mxfp4() },
            { "layers.4.experts.", mk_mxfp4() },
        };
        WideResid::Config wc{};
        wc.streams = 3;
        wc.max_forget = 0.1;

        Names nm{};
        rad_buf S = decl_b(&b, "S", RAD_BF16, { 1024, 9216 }, RAD_BUF_PERSIST);
        rad_buf rd = decl_b(&b, "rd", RAD_BF16, { 1024, 3072 });
        rad_buf y = decl_b(&b, "y", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        ActQ act{}, route{};
        act.x = decl_b(&b, "act_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.q8 = decl_b(&b, "act_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        act.s8 = decl_b(&b, "act_s", RAD_F32, { 1024, 24 }, RAD_BUF_PERSIST);
        act.g8 = 128; act.q8_fed = true; act.q8_rot = true;
        route.x = decl_b(&b, "rt_x", RAD_BF16, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.q8 = decl_b(&b, "rt_q", RAD_I8, { 1024, 3072 }, RAD_BUF_PERSIST);
        route.s8 = decl_b(&b, "rt_s", RAD_F32, { 1024, 24 }, RAD_BUF_PERSIST);
        route.g8 = 128; route.q8_fed = true; route.q8_rot = true;

        NemoChonkMoe::Wire w{};
        w.shortcut = route;
        w.in = act;
        w.out = y;
        assert(NemoChonkMoe::declare_wire(&b, nm, g, s, cfg, &w, false, 128, 128) == RAD_OK);
        assert(!b.concurrent.empty());

        WideRead ffn_rd{};
        WideRead::Src rsrc{ "layers.4.ffn_connection.reader.read_logit", "layers.4.ffn_norm.weight" };
        assert(ffn_rd.declare_weights(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc) == RAD_OK);

        assert(rad_lane1_window_begin(&b) == RAD_OK);
        NemoChonkMoe moe{};
        moe.shared_own_reduce = false;
        moe.fc2_own_reduce = false;
        assert(moe.declare_pre_ar(&b, nm, g, 4, s, cfg, w, pre) == RAD_OK);

        WideWrite mix_w{};
        WideWrite::NextRead mix_nr{};
        mix_nr.ports = 1;
        mix_nr.r1 = ffn_rd.logit;
        mix_nr.w1 = ffn_rd.gain;
        mix_nr.out1 = act;
        mix_nr.want_x1 = false;
        WideWrite::Src wsrc{ "layers.4.attn.writer.write_logit", "layers.4.attn.writer.discount.retention_logit" };
        assert(mix_w.declare(&b, nm, g, wc, 4, "blk.4.attn_write", wsrc, y, 0, S, true, &mix_nr) == RAD_OK);
        assert(ffn_rd.declare(&b, nm, g, wc, 4, "blk.4.ffn_read", rsrc, S, rd, act, false, true) == RAD_OK);
        assert(moe.declare_post_ar(&b, nm, pre, nullptr) == RAD_OK);
        assert(moe.can_overlap());

        WideWrite ffn_w{};
        WideWrite::Src fwsrc{ "layers.4.ffn.writer.write_logit", "layers.4.ffn.writer.discount.retention_logit" };
        assert(ffn_w.declare(&b, nm, g, wc, 4, "blk.4.ffn_write", fwsrc, w.sout, y, S, true, nullptr, true) == RAD_OK);
        assert(rad_lane1_window_end(&b) == RAD_OK);

        const rad_buf cbufs[] = {
            S, y, rd, act.x, act.q8, act.s8, w.lat.x, w.ln.x, w.ln.q8, w.ln.s8,
        };
        for (rad_buf cb : cbufs)
            if (cb) assert(rad_buf_concurrent(&b, cb) == RAD_OK);

        int32_t cu[2] = { 0, 1024 };
        RadBatch batch{};
        batch.n_tok = 1024;
        batch.n_seq = 1;
        batch.cu_seqlens = cu;
        RadCtx c{ &b, &batch };
        assert(rad_lane_join(&c, 0, 1) == RAD_OK && rad_lane(&c, 1) == RAD_OK);
        mix_w.step(&c, 1024);
        assert(rad_lane(&c, 0) == RAD_OK);
        moe.step_pre_ar(&c, &batch);
        assert(rad_lane_join(&c, 1, 0) == RAD_OK);
        assert(rad_lane_join(&c, 0, 1) == RAD_OK && rad_lane(&c, 1) == RAD_OK);
        moe.step_routed_ar_norm(&c, 1024);
        assert(rad_lane(&c, 0) == RAD_OK);
        moe.step_shared(&c, 1024);
        assert(rad_lane_join(&c, 1, 0) == RAD_OK);
        moe.step_routed_finish(&c, 1024);
        ffn_w.step(&c, 1024);

        bool saw_lane1_mix = false, saw_lane1_ln = false, saw_lane0_sh = false;
        for (const auto& is : c.issues) {
            const std::string& on = b.op_of(is.op)->op;
            if (is.lane == 1 && (on == "ar_wres_write_read_wht6_had_quant_i8g" ||
                                 on == "wres_write_read_norm_had_quant_i8g"))
                saw_lane1_mix = true;
            if (is.lane == 1 && is.op == moe.ln_nq.op_arn6)
                saw_lane1_ln = true;
            if (is.lane == 0 && on == "gemm_nt_q")
                saw_lane0_sh = true;
        }
        assert(saw_lane1_mix && saw_lane1_ln && saw_lane0_sh);
        assert(c.joins.size() == 4);
        assert(report_lint(lint_step(b, { &c })) == 0);
    }
    unsetenv("RADIANCE_NEMO_PREFILL_OVERLAP");
    std::printf("  -> prefill overlap gating (default=0 zero concurrent; =1 dual-lane window + lint_step) OK\n");
}

void test_dflash2_tlwu_probe_and_declare() {
    auto make_meta = []() {
        RadModelMeta m{};
        m.arch_id = "mistrallarge5";
        m.name = "test-nemochonk-ktq-df2";
        m.quant = "ktq";
        m.n_layers = 9;
        m.n_embd = 3072;
        m.n_head = 16;
        m.n_head_kv = 1;
        m.head_dim = 256;
        m.n_ff = 12288;
        m.n_vocab = 262144;
        m.n_ctx_train = 32768;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        return m;
    };
    const std::vector<std::pair<std::string, std::string>> kvs = {
        { "hybrid_layer_pattern", "M-M*EMEM-" },
        { "layer_naming_convention", "megatron" },
        { "tied_embeddings", "0" },
        { "nope", "nope" },
        { "ffn_type", "squared_relu" },
        { "squared_relu_tanh_clamp_scale", "16" },
        { "dsa.topk", "2048" },
        { "dsa.n_heads", "4" },
        { "dsa.head_dim", "128" },
        { "dsa.rope_head_dim", "0" },
        { "dsa.norm_eps", "9.9999999999999995e-07" },
        { "dsa.sharing", "off off off full off off off off off" },
        { "moe.num_experts", "512" },
        { "moe.num_experts_per_tok", "10" },
        { "moe.routed_scale", "3.16" },
        { "moe.expert_hidden_dim", "4096" },
        { "moe.num_shared_experts", "1" },
        { "moe.expert_latent_dim", "768" },
        { "moe.expert_latent_rms_norm", "1" },
        { "moe.shortcut_moe_pos1", "1" },
        { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
        { "moe.use_load_balancing_bias", "1" },
        { "moe.router_bias_space", "score" },
        { "gdp.n_qk_heads", "24" },
        { "gdp.n_v_heads", "24" },
        { "gdp.qk_head_dim", "128" },
        { "gdp.v_head_dim", "64" },
        { "gdp.conv_kernel_size", "4" },
        { "gdp.output_gate", "mamba2" },
        { "gdp.decay.activation", "softplus" },
        { "gdp.num_householder", "3" },
        { "residual.wide_residual.num_residuals", "3" },
        { "residual.wide_residual.wide_embedding", "0" },
        { "residual.wide_residual.retention.max_forget", "0.1" },
        { "draft.architectures", "DFlash2DraftModel" },
        { "draft.num_hidden_layers", "5" },
        { "draft.hidden_size", "3072" },
        { "draft.intermediate_size", "6144" },
        { "draft.num_attention_heads", "16" },
        { "draft.num_key_value_heads", "2" },
        { "draft.head_dim", "128" },
        { "draft.sliding_window", "2048" },
        { "draft.use_sliding_window", "1" },
        { "draft.layer_types",
          "sliding_attention,sliding_attention,sliding_attention,sliding_attention,sliding_attention" },
        { "draft.is_causal", "1" },
        { "draft.rms_norm_eps", "1e-6" },
        { "draft.rope_theta", "10000.0" },
        { "draft.dflash_config.block_size", "16" },
        { "draft.dflash_config.mask_token_id", "999" },
        { "draft.dflash_config.conv_kernel_size", "2" },
        { "draft.dflash_config.conv_group_size", "16" },
        { "draft.dflash_config.selector_rank", "256" },
        { "draft.dflash_config.selector_top_k", "32" },
        { "draft.dflash_config.tap_mode", "readout" },
        { "draft.dflash_config.target_layer_ids", "3,5,9" },
    };
    std::vector<const char*> ks, vs;
    for (const auto& p : kvs) { ks.push_back(p.first.c_str()); vs.push_back(p.second.c_str()); }
    RadModelMeta meta = make_meta();
    meta.kv_key = ks.data();
    meta.kv_val = vs.data();
    meta.n_kv = (int)kvs.size();

    RadArchProbe p{};
    assert(nemochonk_ktq::probe(&meta, &p) == RAD_OK);
    assert(p.draft_depth == 15);
    assert(p.draft_depth_fixed == 1);
    assert(p.tree_pays == 0);

    RadEncoding i8_lm{};
    rad_enc_clear(&i8_lm);
    rad_enc_copy_str(i8_lm.scheme, "affine");
    rad_enc_add_plane(&i8_lm, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&i8_lm, "scale", RAD_BF16, 1, 128);

    for (bool u2_mode : { true, false }) {
        for (int max_spec : { 0, 3, 7, 15 }) {
            for (bool repl : { false, true }) {
                if (repl && max_spec == 0) continue;
                if (repl) setenv("RADIANCE_DFLASH2_REPL_LAYERS", "1", 1);
                else      unsetenv("RADIANCE_DFLASH2_REPL_LAYERS");
                RadBuilder b{};
                b.encs = {
                    { "gdp_in.weight", mk_iq8r(128) },
                    { "gdp_out.weight", mk_iq8r(128) },
                    { "attn_qkv.weight", mk_iq8r(128) },
                    { "attn_output.weight", mk_iq8r(128) },
                    { "attn_idx_wq_b.weight", mk_iq8r(128) },
                    { "ffn_up.weight", mk_iq8r(128) },
                    { "ffn_down.weight", mk_iq8r(128) },
                    { "ffn_latent_in.weight", mk_iq8r(128) },
                    { "ffn_latent_out.weight", mk_iq8r(128) },
                    { "ffn_up_shexp.weight", mk_iq8r(128) },
                    { "ffn_down_shexp.weight", mk_iq8r(128) },
                    { "ffn_up_exps.weight", mk_mxfp4() },
                    { "ffn_down_exps.weight", mk_mxfp4() },
                    { "dflash.fc.weight", mk_iq8r(128) },
                    { "dflash.blk.", mk_iq8r(128) },
                    { "output.weight", i8_lm },
                };
                if (u2_mode) b.encs.push_back({ "dflash.draft_head.weight", mk_u2_head() });
                b.encs.push_back({ "", mk_bf16() });

                RadBuildCtx ctx{};
                ctx.rank = 0;
                ctx.world_size = repl ? 2 : 1;
                ctx.max_tok = 256;
                ctx.max_seqs = 4;
                ctx.max_ctx = 4096;
                ctx.max_spec = max_spec;
                ctx.kv_dtype = RAD_F8E4M3;
                ctx.draft_coupling = max_spec > 0 ? 1 : 0;
                ctx.scope = "";
                assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
                const auto& m = *nemochonk_ktq::models[0];
                if (max_spec == 0) {
                    assert(!m.have_df && !m.have_mtp);
                } else {
                    assert(m.have_df && !m.have_mtp);
                    assert(m.df.cfg.block == max_spec + 1);
                    assert(m.df.cfg.causal == 1);
                    assert(m.df.cfg.window == 2048);
                    assert(std::strcmp(m.df.g.kv_dtype, "bf16") == 0);
                    assert(m.df.cfg.repl_layers == repl);
                    assert(u2_mode ? (m.df.w_thead == 0 && m.df.w_lm == m.head)
                                   : (m.df.w_thead == m.head && m.df.w_lm == 0));
                    assert(m.layers[2].op_tap > 0 && m.layers[3].op_tap > 0 && m.op_tap_final > 0);
                    assert(m.layers[2].op_tap < m.layers[3].op_tap);
                    assert(m.layers[3].op_tap < m.op_tap_final);
                    assert(m.op_tap_final < m.head_op);
                }
            }
        }
    }
    unsetenv("RADIANCE_DFLASH2_REPL_LAYERS");
    std::printf("  -> nemochonk_ktq tlwu DFlash2 probe, taps, Mode A/B, BF16 SWA KV, and repl_layers OK\n");
}


void test_mtp_declare_single_prefix_and_shortlist() {
    /* Exact 72-sublayer NemoChonk-Nano schedule (matching Keptn42 h406/h382 so MTP sits at layer 72). */
    static const char* kPattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    assert(std::strlen(kPattern) == 72);

    std::string sharing;
    for (int i = 0; i < 72; ++i) {
        if (i) sharing.push_back(',');
        sharing += (kPattern[i] == '*') ? "full" : "off";
    }

    const std::vector<std::pair<std::string, std::string>> kvs = {
        { "hybrid_layer_pattern", kPattern },
        { "layer_naming_convention", "megatron" },
        { "ffn_type", "squared_relu" },
        { "squared_relu_tanh_clamp_scale", "16" },
        { "tied_embeddings", "0" },
        { "residual.wide_residual.num_residuals", "3" },
        { "residual.wide_residual.wide_embedding", "0" },
        { "residual.wide_residual.retention.max_forget", "0.1" },
        { "gdp.n_qk_heads", "24" },
        { "gdp.n_v_heads", "24" },
        { "gdp.qk_head_dim", "128" },
        { "gdp.v_head_dim", "64" },
        { "gdp.conv_kernel_size", "4" },
        { "gdp.num_householder", "3" },
        { "gdp.output_gate", "mamba2" },
        { "gdp.decay.activation", "softplus" },
        { "nope", "nope" },
        { "dsa.rope_head_dim", "0" },
        { "dsa.n_heads", "4" },
        { "dsa.head_dim", "128" },
        { "dsa.topk", "2048" },
        { "dsa.norm_eps", "1e-6" },
        { "dsa.sharing", sharing },
        { "moe.num_experts", "16" },
        { "moe.num_experts_per_tok", "2" },
        { "moe.expert_latent_dim", "768" },
        { "moe.expert_hidden_dim", "512" },
        { "moe.num_shared_experts", "1" },
        { "moe.routed_scale", "3.16" },
        { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
        { "moe.router_bias_space", "score" },
        { "moe.use_load_balancing_bias", "1" },
        { "moe.expert_latent_rms_norm", "1" },
        { "moe.shortcut_moe_pos1", "1" },
        { "mtp.n_layers", "1" },
        { "mtp.depth", "3" },
        { "mtp.norm_strategy", "megatron" },
        { "mtp.is_moe", "1" },
        { "mtp.shortcut_moe", "1" },
        { "mtp.nope", "nope" },
        { "mtp.dsa.n_heads", "4" },
        { "mtp.dsa.head_dim", "128" },
        { "mtp.dsa.topk", "2048" },
        { "mtp.dsa.rope_head_dim", "0" },
        { "mtp.dsa.norm_eps", "1e-6" },
    };
    std::vector<const char*> kv_k, kv_v;
    for (const auto& kv : kvs) {
        kv_k.push_back(kv.first.c_str());
        kv_v.push_back(kv.second.c_str());
    }

    RadModelMeta meta{};
    meta.arch_id = "mistrallarge5";
    meta.name = "nemochonk-ktq-h406-test";
    meta.quant = "ktq";
    meta.n_layers = 72;
    meta.n_embd = 3072;
    meta.n_head = 16;
    meta.n_head_kv = 1;
    meta.head_dim = 256;
    meta.n_ff = 12288;
    meta.n_vocab = 262144;
    meta.n_ctx_train = 1048576;
    meta.rms_eps = 1e-5f;
    meta.rope_theta = 10000.0f;
    meta.rope_scale = 1.0f;
    meta.n_kv = (int)kvs.size();
    meta.kv_key = kv_k.data();
    meta.kv_val = kv_v.data();

    RadEncoding id_enc{};
    rad_enc_clear(&id_enc);
    rad_enc_copy_str(id_enc.scheme, "plain");
    rad_enc_add_plane(&id_enc, "codes", RAD_I32, 1, 1);

    RadEncoding head_i8{};
    rad_enc_clear(&head_i8);
    rad_enc_copy_str(head_i8.scheme, "affine");
    rad_enc_add_plane(&head_i8, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&head_i8, "scale", RAD_BF16, 1, 128);

    auto populate_h406_encs = [&](RadBuilder& b, bool with_draft_ids) {
        b.encs = {
            { "mtp.eh_proj.weight", mk_iq8r(128) },
            { "mtp.draft_head.weight", mk_u2_head() },
            { "mtp.blk.72.attn_qkv.weight", mk_iq8r(128) },
            { "mtp.blk.72.attn_idx_wq_b.weight", mk_iq8r(128) },
            { "mtp.blk.72.attn_idx_wkw.weight", mk_bf16() },
            { "mtp.blk.72.attn_output.weight", mk_iq8r(128) },
            { "mtp.blk.72.ffn_latent_in.weight", mk_iq8r(128) },
            { "mtp.blk.72.ffn_latent_out.weight", mk_iq8r(128) },
            { "mtp.blk.72.ffn_up_shexp.weight", mk_iq8r(128) },
            { "mtp.blk.72.ffn_down_shexp.weight", mk_iq8r(128) },
            { "mtp.blk.72.ffn_up_exps.", mk_mxfp4() },
            { "mtp.blk.72.ffn_down_exps.", mk_mxfp4() },
            { "ffn_up_exps.", mk_mxfp4() },
            { "ffn_down_exps.", mk_mxfp4() },
            { "attn_idx_wkw.weight", mk_bf16() },
            /* Specific trunk suffixes before "output.weight" (which is a substring of attn_output.weight). */
            { "attn_output.weight", mk_iq8r(128) },
            { "output.weight", head_i8 },
            { "glm_router.weight", mk_bf16() },
            { ".weight", mk_iq8r(128) },
        };
        b.shapes["mtp.draft_head.weight"] = { 98304, 3072 };
        if (with_draft_ids) {
            b.encs.insert(b.encs.begin(), { "mtp.draft_vocab.ids", id_enc });
            b.shapes["mtp.draft_vocab.ids"] = { 98304 };
        }
    };

    auto check_no_double_prefix = [&](const RadBuilder& b, const char* bad_prefix) {
        const size_t n = std::strlen(bad_prefix);
        const std::string allowed_router_prefix = std::string(bad_prefix) + "blk.";
        auto is_upstream_glm_router = [&](const std::string& s) {
            if (s.compare(0, allowed_router_prefix.size(), allowed_router_prefix) != 0)
                return false;
            return s.find(".glm_router.weight") != std::string::npos ||
                   s.find(".glm_router.correction") != std::string::npos;
        };
        for (const auto& w : b.weights) {
            if (w.name.compare(0, n, bad_prefix) == 0 && !is_upstream_glm_router(w.name)) {
                std::fprintf(stderr, "unexpected double-prefixed weight: %s\n", w.name.c_str());
                assert(false);
            }
        }
        for (const auto& mp : b.maps) {
            if (mp.declared.compare(0, n, bad_prefix) == 0 &&
                !is_upstream_glm_router(mp.declared)) {
                std::fprintf(stderr, "unexpected double-prefixed name map: %s\n",
                             mp.declared.c_str());
                assert(false);
            }
        }
    };

    /* 1) TP1 & TP2 with shortlisted MTP-3 + draft_ids_remap available (Keptn42 h406/h382). */
    for (int world : { 1, 2 }) {
        RadBuilder b{};
        populate_h406_encs(b, /*with_draft_ids=*/true);
        RadBuildCtx ctx{};
        ctx.rank = 0;
        ctx.world_size = world;
        ctx.max_tok = 512;
        ctx.max_seqs = 8;
        ctx.max_ctx = 8192;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;

        assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.have_mtp);
        assert(b.drafter.kind == RAD_DRAFT_SERIAL && b.drafter.depth == 3);
        assert(m.mtp.q2 && m.mtp.shortlist_rows == 98304);
        assert(m.mtp.op_ids_remap != 0 && m.mtp.dhead.op_drerank != 0);
        assert((m.mtp.op_head_ar_fused != 0) == (world == 2));

        for (const char* req : {
                 "mtp.enorm.weight",
                 "mtp.hnorm.weight",
                 "mtp.output_norm.weight",
                 "mtp.eh_proj.weight",
                 "mtp.blk.72.attn_norm.weight",
                 "mtp.blk.72.ffn_norm.weight",
                 "mtp.blk.72.route_norm.weight",
                 "mtp.blk.72.attn_qkv.weight",
                 "mtp.blk.72.attn_idx_qnorm.weight",
                 "mtp.blk.72.attn_idx_qnorm.bias",
                 "mtp.blk.72.attn_idx_wq_b.weight",
                 "mtp.blk.72.attn_idx_wkw.weight",
                 "mtp.blk.72.attn_idx_knorm.weight",
                 "mtp.blk.72.attn_idx_knorm.bias",
                 "mtp.blk.72.attn_output.weight",
                 "mtp.blk.72.ffn_latent_in.weight",
                 "mtp.blk.72.ffn_latent_norm.weight",
                 "mtp.blk.72.ffn_latent_out.weight",
                 "mtp.blk.72.ffn_up_shexp.weight",
                 "mtp.blk.72.ffn_down_shexp.weight",
                 "mtp.blk.72.ffn_up_exps.0.weight",
                 "mtp.blk.72.ffn_down_exps.0.weight",
                 "mtp.draft_head.weight",
                 "mtp.draft_head.scale",
                 "mtp.draft_vocab.ids" }) {
            if (!find_weight(b, req)) {
                std::fprintf(stderr, "missing expected MTP weight: %s\n", req);
                assert(false);
            }
        }
        check_no_double_prefix(b, "mtp.mtp.");
        nemochonk_ktq::models[0].reset();
    }

    /* 2) Shortlisted h406/h382 container WITHOUT draft_ids_remap (stock radiance-omni kernels):
     * must cleanly fall back to trunk lm_head (q2=false) instead of failing boot or emitting raw
     * shortlist indices, even if mtp_ar_add2_rmsnorm_quant_i8 is declared on TP2. */
    for (int world : { 1, 2 }) {
        RadBuilder b{};
        populate_h406_encs(b, /*with_draft_ids=*/true);
        b.undeclared.insert("draft_ids_remap");
        RadBuildCtx ctx{};
        ctx.rank = 0;
        ctx.world_size = world;
        ctx.max_tok = 512;
        ctx.max_seqs = 8;
        ctx.max_ctx = 8192;
        ctx.max_spec = 3;
        ctx.kv_dtype = RAD_F8E4M3;

        assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.have_mtp);
        assert(b.drafter.kind == RAD_DRAFT_SERIAL && b.drafter.depth == 3);
        assert(!m.mtp.q2 && m.mtp.shortlist_rows == 0);
        assert(m.mtp.op_ids_remap == 0 && m.mtp.op_head_ar_fused == 0 && m.mtp.op_head != 0);
        check_no_double_prefix(b, "mtp.mtp.");
        nemochonk_ktq::models[0].reset();
    }

    /* 3) Malformed / mismatched draft_head or draft_vocab.ids shapes/dtypes (TP1 & TP2):
     *    a) shortlisted rows without draft_vocab.ids,
     *    b) full-vocab rows with wrong K (1536 != 3072),
     *    c) non-rank-2 draft_head (rank 1),
     *    d) shortlisted with draft_vocab.ids but wrong K (1536 != 3072),
     *    e) valid draft_head [98304, 3072] with mismatched draft_vocab.ids length [65536],
     *    f) valid draft_head [98304, 3072] with wrong draft_vocab.ids dtype (BF16 != I32),
     *    g) valid full-vocab draft_head [262144, 3072] with unreadable draft_vocab.ids metadata
     *       (rank > RAD_MAX_RANK -> RAD_E_SHAPE, non-RAD_E_NOTFOUND).
     *    All must fail closed to trunk lm_head with op_head_ar_fused == 0. */
    struct BadHeadCase {
        std::vector<int64_t> dh_shape;
        bool with_ids;
        std::vector<int64_t> id_shape;
        bool bad_id_dtype;
    };
    const std::vector<BadHeadCase> bad_cases = {
        { { 98304, 3072 },  false, {},                           false },
        { { 262144, 1536 }, false, {},                           false },
        { { 262144 },       false, {},                           false },
        { { 98304, 1536 },  true,  { 98304 },                    false },
        { { 98304, 3072 },  true,  { 65536 },                    false },
        { { 98304, 3072 },  true,  { 98304 },                    true  },
        { { 262144, 3072 }, true,  { 1, 1, 1, 1, 1, 1, 1, 1, 1 }, false },
    };
    for (const auto& bc : bad_cases) {
        for (int world : { 1, 2 }) {
            RadBuilder b{};
            populate_h406_encs(b, /*with_draft_ids=*/bc.with_ids);
            b.shapes["mtp.draft_head.weight"] = bc.dh_shape;
            if (bc.with_ids) {
                b.shapes["mtp.draft_vocab.ids"] = bc.id_shape;
                if (bc.bad_id_dtype) b.encs[0].second = mk_bf16();
            }
            RadBuildCtx ctx{};
            ctx.rank = 0;
            ctx.world_size = world;
            ctx.max_tok = 512;
            ctx.max_seqs = 8;
            ctx.max_ctx = 8192;
            ctx.max_spec = 3;
            assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            const auto& m = *nemochonk_ktq::models[0];
            assert(m.have_mtp && !m.mtp.q2 && m.mtp.shortlist_rows == 0 &&
                   m.mtp.op_ids_remap == 0 && m.mtp.op_head_ar_fused == 0 && m.mtp.op_head != 0);
            nemochonk_ktq::models[0].reset();
        }
    }

    /* 3b) Full-vocab permuted draft_vocab.ids (len == n_vocab_all): uses remap when available,
     * falls back cleanly to trunk lm_head when draft_ids_remap is unavailable. */
    for (bool have_remap : { true, false }) {
        RadBuilder b{};
        populate_h406_encs(b, /*with_draft_ids=*/true);
        b.shapes["mtp.draft_head.weight"] = { 262144, 3072 };
        b.shapes["mtp.draft_vocab.ids"] = { 262144 };
        if (!have_remap) b.undeclared.insert("draft_ids_remap");
        RadBuildCtx ctx{};
        ctx.rank = 0;
        ctx.world_size = 2;
        ctx.max_tok = 512;
        ctx.max_seqs = 8;
        ctx.max_ctx = 8192;
        ctx.max_spec = 3;
        assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        const auto& m = *nemochonk_ktq::models[0];
        assert(m.have_mtp && m.mtp.q2 == have_remap);
        assert(m.mtp.shortlist_rows == (have_remap ? 262144 : 0));
        assert((m.mtp.op_ids_remap != 0) == have_remap);
        assert((m.mtp.op_head_ar_fused != 0) == have_remap);
        assert((m.mtp.op_head != 0) == !have_remap);
        nemochonk_ktq::models[0].reset();
    }

    /* 4) Non-empty ctx.scope (TP1 & TP2): verify trunk weights (WideRead/WideWrite/GdpQ/Dense/
     * MoE/SDSA) are single-prefixed under "alt.blk.*" and never double-prefixed under "alt.alt.". */
    for (int world : { 1, 2 }) {
        RadBuilder b{};
        populate_h406_encs(b, /*with_draft_ids=*/true);
        RadBuildCtx ctx{};
        ctx.rank = 0;
        ctx.world_size = world;
        ctx.max_tok = 512;
        ctx.max_seqs = 8;
        ctx.max_ctx = 8192;
        ctx.max_spec = 0;
        ctx.scope = "alt";
        assert(nemochonk_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(find_weight(b, "alt.blk.0.gdp_in.weight") != nullptr);
        assert(find_weight(b, "alt.blk.0.gdp_out.weight") != nullptr);
        assert(find_weight(b, "alt.blk.1.ffn_up.weight") != nullptr);
        assert(find_weight(b, "alt.blk.1.ffn_down.weight") != nullptr);
        assert(find_weight(b, "alt.blk.5.attn_qkv.weight") != nullptr);
        assert(find_weight(b, "alt.blk.5.attn_output.weight") != nullptr);
        assert(find_weight(b, "alt.blk.5.ffn_latent_in.weight") != nullptr);
        assert(find_weight(b, "alt.blk.5.ffn_latent_out.weight") != nullptr);
        assert(find_weight(b, "alt.blk.5.ffn_up_shexp.weight") != nullptr);
        assert(find_weight(b, "alt.blk.5.ffn_down_shexp.weight") != nullptr);
        assert(find_weight(b, "alt.blk.0.attn_read.logit") != nullptr);
        assert(find_weight(b, "alt.blk.0.attn_write.write_logit") != nullptr);
        check_no_double_prefix(b, "alt.alt.");
        nemochonk_ktq::models[0].reset();
    }

    std::printf("  -> nemochonk_ktq::declare MTP-3 single-prefix mtp.blk.72.* + shortlisted draft_vocab.ids + scoped trunk OK\n");
}

}  // namespace

int main() {
    test_configure_tp_and_pass_rows();
    test_declare_wire_eff_x_omission();
    test_gdp_per_linear_g8_tp4();
    test_mtp_tp4_rerank_and_eh_shard();
    test_mixed_trunk_reads_x_guard();
    test_fc2_auto_col_shard();
    test_moe_wire6_ln_ar_and_mx_slots();
    test_wide_write_prefill_fusions();
    test_sdsa_mtp_pruning_and_l3_slicing();
    test_allg128_and_pack_ar3840();
    test_sdsa_tp2_row_shard();
    test_prefill_overlap_gating();
    test_dflash2_tlwu_probe_and_declare();
    test_mtp_declare_single_prefix_and_shortlist();
    std::printf("nemochonk_ktq_test: ALL PASS\n");
    return 0;
}
