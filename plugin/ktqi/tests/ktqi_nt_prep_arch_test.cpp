// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* ktqi_nt_prep_arch_test.cpp -- host unit tests for KtqNtPrep / KtqNtPrepBuf multi-suh f16
 * rotation wiring, KtqAq + KtqNtPrep coexistence, and DFlash2 rotated-int8 fc row-sharding
 * hardening across TP1, TP2, TP4, and missing all_gather environments. */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include <arch/rad_arch.h>
#include "ktqi_encoding.h"
#include "ktq_dense_op.h"
#include "rad_block_dflash2_ktq.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using rad::arch::Geom;
using rad::arch::Names;
using rad::ktq::Dflash2;
using rad::ktq::KtqActScope;
using rad::ktq::KtqAq;
using rad::ktq::KtqAqBuf;
using rad::ktq::KtqDenseWeight;
using rad::ktq::KtqNtPrep;
using rad::ktq::KtqNtPrepBuf;
using rad::ktq::decl_ktq_proj;
using rad::ktq::decl_ktq_weight;
using rad::ktq::issue_ktq_proj;
using rad::ktq::issue_ktq_proj_rows;
using rad::ktq::ktq_aq_row_width;
using rad::ktq::ktq_aq_xb_row_width;
using rad::ktq::ktq_nt_prep_row_width;

int64_t param_ival(const RecOp* ro, const char* key, int64_t def = -1) {
    for (const RecParam& p : ro->p) {
        if (p.key == key && (p.kind == RAD_P_INT || p.kind == RAD_P_RANGE)) return p.ival;
    }
    return def;
}

int64_t param_ihi(const RecOp* ro, const char* key, int64_t def = -1) {
    for (const RecParam& p : ro->p) {
        if (p.key == key && p.kind == RAD_P_RANGE) return p.ihi;
    }
    return def;
}

bool reads_buf(const RecOp* ro, rad_buf buf) {
    return std::find(ro->reads.begin(), ro->reads.end(), buf) != ro->reads.end();
}

RadEncoding make_i8h_enc(int64_t group = 128) {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    e.n_planes = 2;
    rad_enc_copy_str(e.plane[0].role, "codes");
    e.plane[0].dtype = RAD_I8;
    e.plane[0].block[0] = 1;
    e.plane[0].block[1] = 1;
    rad_enc_copy_str(e.plane[1].role, "scale");
    e.plane[1].dtype = RAD_BF16;
    e.plane[1].block[0] = 1;
    e.plane[1].block[1] = group;
    return e;
}

void add_muse_attn_weights(RadBuilder* b, int64_t qd, int64_t kvd, int64_t K) {
    RadEncoding eq{}, eg{}, ek{}, ev{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, qd, K, &eq) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, qd, K, &eg) == RAD_OK);
    assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, kvd, K, &ek) == RAD_OK);
    assert(ktqi_encoding_make(64, KTQI_CB_MAD, 0, kvd, K, &ev) == RAD_OK);
    b->encs.push_back({ "blk.0.attn_q.weight", eq });
    b->encs.push_back({ "blk.0.attn_gate.weight", eg });
    b->encs.push_back({ "blk.0.attn_k.weight", ek });
    b->encs.push_back({ "blk.0.attn_v.weight", ev });
}

void test_ktq_nt_prep_f16_and_env() {
    std::printf("[TEST] KtqNtPrep on act=f16 (4 projections, step + overlap slices + env toggles)...\n");
    const int64_t K = 6656, qd = 2048, kvd = 128, max_tok = 2048;

    unsetenv("KTQ_FUSE_NT_PREP");
    unsetenv("KTQ_FUSE_NT_PREP_MIN_T");

    {
        RadBuilder b{};
        add_muse_attn_weights(&b, qd, kvd, K);
        rad_fake::MetaKV mkv(RadModelMeta{});
        KtqActScope act_scope(mkv.meta(), "test");

        KtqDenseWeight wq{}, wgate{}, wk{}, wv{};
        assert(decl_ktq_weight(&b, "blk.0.attn_q.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wq) == RAD_OK);
        assert(decl_ktq_weight(&b, "blk.0.attn_gate.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wgate) == RAD_OK);
        assert(decl_ktq_weight(&b, "blk.0.attn_k.weight", kvd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wk) == RAD_OK);
        assert(decl_ktq_weight(&b, "blk.0.attn_v.weight", kvd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wv) == RAD_OK);

        const rad_buf b_h    = rad::arch::decl_b(&b, "h", RAD_BF16, { max_tok, K });
        const rad_buf b_q    = rad::arch::decl_b(&b, "q", RAD_BF16, { max_tok, qd });
        const rad_buf b_gate = rad::arch::decl_b(&b, "gate", RAD_BF16, { max_tok, qd });
        const rad_buf b_k    = rad::arch::decl_b(&b, "k", RAD_BF16, { max_tok, kvd });
        const rad_buf b_v    = rad::arch::decl_b(&b, "v", RAD_BF16, { max_tok, kvd });

        KtqNtPrepBuf pbuf{ "nt_prep", max_tok, ktq_nt_prep_row_width({ { K, 4 } }), 0 };
        KtqNtPrep prep{};
        assert(prep.declare(&b, max_tok, K, RAD_BF16, { &wq, &wgate, &wk, &wv }, &pbuf, b_h) == RAD_OK);
        assert(prep.op != 0 && prep.buf != 0 && prep.planes == 4 && prep.max_rows == max_tok);
        assert(pbuf.buf == prep.buf);
        const RecBuf& rb = b.bufs[prep.buf - 1];
        assert(rb.d.dtype == RAD_F16 && rb.d.shape[0] == max_tok && rb.d.shape[1] == 4 * K);

        const RecOp* ro_p = b.op_of(prep.op);
        assert(ro_p && ro_p->op == "ktqi_nt_prep" && ro_p->w.size() == 4);
        assert(param_ihi(ro_p, "M") == max_tok && param_ival(ro_p, "K") == K && param_ival(ro_p, "planes") == 4);

        const rad_op op_q    = decl_ktq_proj(&b, max_tok, qd,  K, "bf16", wq,    b_h, b_q,    nullptr, 0, &prep);
        const rad_op op_gate = decl_ktq_proj(&b, max_tok, qd,  K, "bf16", wgate, b_h, b_gate, nullptr, 1, &prep);
        const rad_op op_k    = decl_ktq_proj(&b, max_tok, kvd, K, "bf16", wk,    b_h, b_k,    nullptr, 2, &prep);
        const rad_op op_v    = decl_ktq_proj(&b, max_tok, kvd, K, "bf16", wv,    b_h, b_v,    nullptr, 3, &prep);
        assert(op_q && op_gate && op_k && op_v);
        const rad_op ops[4] = { op_q, op_gate, op_k, op_v };
        for (int i = 0; i < 4; ++i) {
            const RecOp* ro = b.op_of(ops[i]);
            assert(ro && ro->op == KTQI_OP_NT);
            assert(param_ival(ro, "aq_plane") == i && param_ival(ro, "aq_planes") == 4);
            assert(reads_buf(ro, b_h) && reads_buf(ro, prep.buf));
        }

        /* Issue at T=16 and row-slice [128, 384) */
        auto k16 = rad_fake::kit(b, {}, { 16 }, 0);
        RadCtx ctx{};
        ctx.b = &b; ctx.batch = &k16->b; ctx.rank = 0; ctx.world = 1;
        const KtqNtPrep* active = prep.issue(&ctx, 16);
        assert(active == &prep);
        issue_ktq_proj(&ctx, op_q,    16, wq,    b_h, b_q,    nullptr, active);
        issue_ktq_proj(&ctx, op_gate, 16, wgate, b_h, b_gate, nullptr, active);
        issue_ktq_proj(&ctx, op_k,    16, wk,    b_h, b_k,    nullptr, active);
        issue_ktq_proj(&ctx, op_v,    16, wv,    b_h, b_v,    nullptr, active);
        assert(ctx.issues.size() == 5);
        assert(ctx.issues[0].op == prep.op && ctx.issues[0].opd.size() == 8);
        assert(ctx.issues[0].opd[0].handle == b_h && ctx.issues[0].opd[7].handle == prep.buf);
        for (int i = 0; i < 4; ++i) {
            const RecIssue& io = ctx.issues[1 + i];
            assert(io.op == ops[i] && io.opd.size() == 7 && io.opd[6].handle == prep.buf);
        }

        ctx.issues.clear();
        const KtqNtPrep* active_sl = prep.issue_rows(&ctx, 128, 256);
        assert(active_sl == &prep);
        issue_ktq_proj_rows(&ctx, op_q, 256, 128, wq, b_h, K, b_q, qd, nullptr, -1, active_sl);
        assert(ctx.issues.size() == 2);
        assert(ctx.issues[0].op == prep.op && ctx.issues[0].n == 256);
        assert(ctx.issues[1].op == op_q && ctx.issues[1].opd.size() == 7 && ctx.issues[1].opd[6].handle == prep.buf);
    }

    /* KTQ_FUSE_NT_PREP=0 disables completely and allocates no buffer. */
    {
        setenv("KTQ_FUSE_NT_PREP", "0", 1);
        RadBuilder b{};
        add_muse_attn_weights(&b, qd, kvd, K);
        rad_fake::MetaKV mkv(RadModelMeta{});
        KtqActScope act_scope(mkv.meta(), "test");
        KtqDenseWeight wq{}, wgate{};
        assert(decl_ktq_weight(&b, "blk.0.attn_q.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wq) == RAD_OK);
        assert(decl_ktq_weight(&b, "blk.0.attn_gate.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wgate) == RAD_OK);
        const rad_buf b_h = rad::arch::decl_b(&b, "h", RAD_BF16, { max_tok, K });
        KtqNtPrepBuf pbuf{ "nt_prep", max_tok, 2 * K, 0 };
        KtqNtPrep prep{};
        assert(prep.declare(&b, max_tok, K, RAD_BF16, { &wq, &wgate }, &pbuf, b_h) == RAD_OK);
        assert(prep.op == 0 && pbuf.buf == 0);
        unsetenv("KTQ_FUSE_NT_PREP");
    }

    /* KTQ_FUSE_NT_PREP_MIN_T=2 skips T=1 and activates at T=2. */
    {
        setenv("KTQ_FUSE_NT_PREP_MIN_T", "2", 1);
        RadBuilder b{};
        add_muse_attn_weights(&b, qd, kvd, K);
        rad_fake::MetaKV mkv(RadModelMeta{});
        KtqActScope act_scope(mkv.meta(), "test");
        KtqDenseWeight wq{}, wgate{};
        assert(decl_ktq_weight(&b, "blk.0.attn_q.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wq) == RAD_OK);
        assert(decl_ktq_weight(&b, "blk.0.attn_gate.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wgate) == RAD_OK);
        const rad_buf b_h = rad::arch::decl_b(&b, "h", RAD_BF16, { max_tok, K });
        KtqNtPrepBuf pbuf{ "nt_prep", max_tok, 2 * K, 0 };
        KtqNtPrep prep{};
        assert(prep.declare(&b, max_tok, K, RAD_BF16, { &wq, &wgate }, &pbuf, b_h) == RAD_OK);
        assert(prep.op != 0 && !prep.takes(1) && prep.takes(2) && prep.takes(16));
        unsetenv("KTQ_FUSE_NT_PREP_MIN_T");
    }

    /* Graceful fallback when loaded ktqi does not declare ktqi_nt_prep. */
    {
        RadBuilder b{};
        b.undeclared.insert("ktqi_nt_prep");
        add_muse_attn_weights(&b, qd, kvd, K);
        rad_fake::MetaKV mkv(RadModelMeta{});
        KtqActScope act_scope(mkv.meta(), "test");
        KtqDenseWeight wq{}, wgate{};
        assert(decl_ktq_weight(&b, "blk.0.attn_q.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wq) == RAD_OK);
        assert(decl_ktq_weight(&b, "blk.0.attn_gate.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wgate) == RAD_OK);
        const rad_buf b_h = rad::arch::decl_b(&b, "h", RAD_BF16, { max_tok, K });
        KtqNtPrepBuf pbuf{ "nt_prep", max_tok, 2 * K, 0 };
        KtqNtPrep prep{};
        assert(prep.declare(&b, max_tok, K, RAD_BF16, { &wq, &wgate }, &pbuf, b_h) == RAD_OK);
        assert(prep.op == 0 && pbuf.buf == 0);
    }

    std::printf("  -> OK\n");
}

void test_ktq_aq_and_nt_prep_coexistence() {
    std::printf("[TEST] KtqAq + KtqNtPrep coexistence on act=a8g128 with int8_verify=1...\n");
    const int64_t K = 6656, qd = 2048, kvd = 128, max_tok = 2048;

    RadBuilder b{};
    add_muse_attn_weights(&b, qd, kvd, K);
    rad_fake::MetaKV mkv(RadModelMeta{});
    mkv.set("ktq.act.*", "a8g128");
    KtqActScope act_scope(mkv.meta(), "test");

    rad::ktq::KtqKernelOpts kopt{};
    kopt.int8_verify = 1;
    rad::ktq::KtqKernelOptsScope kopt_scope(&kopt);

    KtqDenseWeight wq{}, wgate{}, wk{}, wv{};
    assert(decl_ktq_weight(&b, "blk.0.attn_q.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wq) == RAD_OK);
    assert(decl_ktq_weight(&b, "blk.0.attn_gate.weight", qd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wgate) == RAD_OK);
    assert(decl_ktq_weight(&b, "blk.0.attn_k.weight", kvd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wk) == RAD_OK);
    assert(decl_ktq_weight(&b, "blk.0.attn_v.weight", kvd, K, RAD_SHARD_NONE, rad::arch::grp_layer(0), 0, nullptr, &wv) == RAD_OK);

    const rad_weight w_norm = rad::arch::decl_w(&b, "blk.0.attn_norm.weight", RAD_F32, { K },
                                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, rad::arch::grp_layer(0));
    const rad_buf b_x = rad::arch::decl_b(&b, "x", RAD_BF16, { max_tok, K });
    const rad_buf b_h = rad::arch::decl_b(&b, "h", RAD_BF16, { max_tok, K });
    const rad_buf b_q = rad::arch::decl_b(&b, "q", RAD_BF16, { max_tok, qd });

    KtqAqBuf abuf{ "aq", max_tok, ktq_aq_row_width({ { K, 4 } }), 0,
                   "aq_xb", KTQI_AQ_XB_ISSUE_ROWS, ktq_aq_xb_row_width({ { K, 4 } }), 0 };
    KtqAq aq{};
    assert(aq.declare(&b, max_tok, K, "rmsnorm", 1e-5, 1.0, RAD_BF16,
                      { &wq, &wgate, &wk, &wv }, &abuf, b_x, 0, w_norm, 0) == RAD_OK);
    assert(aq.op != 0 && aq.op_xb != 0 && aq.min_rows == KTQI_AQ_I8V_MIN_ROWS);

    KtqNtPrepBuf pbuf{ "nt_prep", max_tok, ktq_nt_prep_row_width({ { K, 4 } }), 0, 0 };
    KtqNtPrep prep{};
    assert(prep.declare(&b, max_tok, K, RAD_BF16, { &wq, &wgate, &wk, &wv }, &pbuf, b_h, &aq) == RAD_OK);
    assert(prep.op != 0 && prep.min_rows == 2 && prep.max_rows == 16 && prep.planes == 4);
    assert(pbuf.alloc_rows == 16 && !prep.takes(1) && prep.takes(2) && prep.takes(16) && !prep.takes(17));

    const rad_op op_q = decl_ktq_proj(&b, max_tok, qd, K, "bf16", wq, b_h, b_q, &aq, 0, &prep);
    assert(op_q != 0);
    const RecOp* ro = b.op_of(op_q);
    assert(ro && param_ival(ro, "aq_plane") == 0 && param_ival(ro, "aq_planes") == 4);
    assert(reads_buf(ro, b_h) && reads_buf(ro, aq.aq) && reads_buf(ro, aq.aq_xb) && reads_buf(ro, prep.buf));

    /* T=1 -> aq.op_xb (RAD_U8), T=16 -> prep.op (RAD_F16), T=17 -> aq.op (RAD_U8). */
    auto check_t = [&](int64_t T, rad_buf want_aq_buf) {
        auto k = rad_fake::kit(b, {}, { (int)T }, 0);
        RadCtx ctx{};
        ctx.b = &b; ctx.batch = &k->b; ctx.rank = 0; ctx.world = 1;
        const KtqAq* aqa = aq.issue(&ctx, T);
        const KtqNtPrep* prepa = aqa ? nullptr : prep.issue(&ctx, T);
        issue_ktq_proj(&ctx, op_q, T, wq, b_h, b_q, aqa, prepa);
        assert(ctx.issues.size() == 2);
        assert(ctx.issues[1].op == op_q && ctx.issues[1].opd.size() == 7 &&
               ctx.issues[1].opd[6].handle == want_aq_buf);
    };
    check_t(1, aq.aq_xb);
    check_t(16, prep.buf);
    check_t(17, aq.aq);

    std::printf("  -> OK\n");
}

void test_dflash2_fc_i8_sharding_hardening() {
    std::printf("[TEST] DFlash2 rotated-int8 fc row-sharding across TP1/TP2/TP4 and missing all_gather...\n");

    auto run_case = [](int world, bool has_ag, bool env_on, int64_t want_fc_rows, int64_t want_fc_share) {
        if (env_on) unsetenv("KTQ_DFLASH_SHARD_FC_I8");
        else setenv("KTQ_DFLASH_SHARD_FC_I8", "0", 1);

        RadBuilder b{};
        if (!has_ag) b.undeclared.insert("all_gather");
        const RadEncoding i8 = make_i8h_enc(128);
        b.encs.push_back({ "dflash.fc.weight", i8 });
        b.encs.push_back({ "dflash.blk.0.attn_q.weight", i8 });
        b.encs.push_back({ "dflash.blk.0.attn_k.weight", i8 });
        b.encs.push_back({ "dflash.blk.0.attn_v.weight", i8 });
        b.encs.push_back({ "dflash.blk.0.attn_output.weight", i8 });
        b.encs.push_back({ "dflash.blk.0.ffn_gate_up.weight", i8 });
        b.encs.push_back({ "dflash.blk.0.ffn_down.weight", i8 });

        Names nm;
        Geom g{};
        g.n_layer = 1;
        g.n_embd = 6656;
        g.n_ff = 16384 / world;
        g.n_head = 32 / world;
        g.n_head_kv = (world <= 2) ? (2 / world) : 1;
        g.n_head_kv_all = 2;
        g.head_dim = 128;
        g.n_vocab = 248320 / world;
        g.n_vocab_all = 248320;
        g.max_tok = 64;
        g.max_seqs = 2;
        g.max_ctx = 128;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.kv_dtype = "bf16";
        g.world = world;
        g.rank = world > 1 ? 1 : 0;
        g.theta = 10000.0f;
        g.eps = 1e-5f;

        Dflash2::Config cfg{};
        cfg.n_taps = 5;
        cfg.block = 16;
        cfg.act_i8 = true;
        cfg.act_g8 = 128;
        cfg.sel_rank = 256;
        cfg.sel_topk = 16;
        cfg.lili = has_ag ? 0 : 1;   /* isolate fc all_gather fallback from head_sharded all_gather */

        Dflash2::Wire w{};
        w.src    = rad::arch::decl_b(&b, "df_src",  RAD_BF16, { g.max_tok, cfg.n_taps * g.n_embd });
        w.c      = rad::arch::decl_b(&b, "df_c",    RAD_BF16, { g.max_tok, g.n_embd });
        w.ck     = rad::arch::decl_b(&b, "df_ck",   RAD_BF16, { g.max_tok, g.n_head_kv * g.head_dim });
        w.cv     = rad::arch::decl_b(&b, "df_cv",   RAD_BF16, { g.max_tok, g.n_head_kv * g.head_dim });
        w.x      = rad::arch::decl_b(&b, "df_x",    RAD_BF16, { 32, g.n_embd });
        w.h      = rad::arch::decl_b(&b, "df_h",    RAD_BF16, { 32, g.n_embd });
        w.h2     = rad::arch::decl_b(&b, "df_h2",   RAD_BF16, { 32, g.n_embd });
        w.coef   = rad::arch::decl_b(&b, "df_coef", RAD_BF16, { 32, cfg.coef_dim(g.n_embd) });
        w.q      = rad::arch::decl_b(&b, "df_q",    RAD_BF16, { 32, g.n_head * g.head_dim });
        w.k      = rad::arch::decl_b(&b, "df_k",    RAD_BF16, { 32, g.n_head_kv * g.head_dim });
        w.v      = rad::arch::decl_b(&b, "df_v",    RAD_BF16, { 32, g.n_head_kv * g.head_dim });
        w.attn   = rad::arch::decl_b(&b, "df_attn", RAD_BF16, { 32, g.n_head * g.head_dim });
        w.gate_up = rad::arch::decl_b(&b, "df_gu",  RAD_BF16, { 32, 2 * g.n_ff });
        w.ffn    = rad::arch::decl_b(&b, "df_ffn",  RAD_BF16, { 32, g.n_ff });
        w.srcq   = rad::arch::decl_b(&b, "df_srcq", RAD_I8,   { g.max_tok, cfg.n_taps * g.n_embd });
        w.srcs   = rad::arch::decl_b(&b, "df_srcs", RAD_F32,  { g.max_tok, cfg.n_taps * g.n_embd / 128 });
        w.cq     = rad::arch::decl_b(&b, "df_cq",   RAD_I8,   { g.max_tok, g.n_embd });
        w.cs     = rad::arch::decl_b(&b, "df_cs",   RAD_F32,  { g.max_tok, g.n_embd / 128 });
        w.h2q    = rad::arch::decl_b(&b, "df_h2q",  RAD_I8,   { 32, g.n_embd });
        w.h2s    = rad::arch::decl_b(&b, "df_h2s",  RAD_F32,  { 32, g.n_embd / 128 });
        w.atq    = rad::arch::decl_b(&b, "df_atq",  RAD_I8,   { 32, g.n_head * g.head_dim });
        w.ats    = rad::arch::decl_b(&b, "df_ats",  RAD_F32,  { 32, g.n_head * g.head_dim / 128 });
        w.ffq    = rad::arch::decl_b(&b, "df_ffq",  RAD_I8,   { 32, g.n_ff });
        w.ffs    = rad::arch::decl_b(&b, "df_ffs",  RAD_F32,  { 32, g.n_ff / 128 });
        w.sel_h  = rad::arch::decl_b(&b, "df_sh",   RAD_BF16, { 30, g.n_embd });
        w.hp     = rad::arch::decl_b(&b, "df_hp",   RAD_BF16, { 30, cfg.sel_rank });
        w.dq     = rad::arch::decl_b(&b, "df_dq",   RAD_I8,   { 30, g.n_embd });
        w.ds     = rad::arch::decl_b(&b, "df_ds",   RAD_F32,  { 30, 1 });
        w.dsum   = rad::arch::decl_b(&b, "df_dsum", RAD_F32,  { g.n_embd / 128, 32 });
        w.dlog   = rad::arch::decl_b(&b, "df_dlog", RAD_BF16, { 30, g.n_vocab });
        w.cand   = rad::arch::decl_b(&b, "df_cand", RAD_I32,  { 30, 16 });
        w.unary  = rad::arch::decl_b(&b, "df_un",   RAD_F32,  { 30, 16 });
        w.tokens = rad::arch::decl_b(&b, "df_tok",  RAD_I32,  { g.max_seqs, 15 });
        if (world > 1) {
            w.dpair = rad::arch::decl_b(&b, "df_dpair", RAD_F32, { 30, 16, 2 });
            w.dgath = rad::arch::decl_b(&b, "df_dgath", RAD_F32, { 30, world * 16, 2 });
        }

        const rad_weight tok_w = rad::arch::decl_w(&b, "token_embd.weight", RAD_BF16,
                                                   { g.n_vocab_all, g.n_embd },
                                                   RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, rad::arch::grp_model());
        RadKVGroupDecl kd{};
        kd.kind = RAD_KV_FULL;
        kd.dtype = RAD_BF16;
        kd.n_head_kv = g.n_head_kv;
        kd.head_dim = g.head_dim;
        const rad_kvgroup kv = rad_decl_kv_group(&b, "df_kv", &kd);
        Dflash2 df{};
        assert(df.declare(&b, nm, g, cfg, 52, kv, tok_w, "draft", "lm_head.weight", w) == RAD_OK);
        assert(df.fc_rows == want_fc_rows && df.fc_share == want_fc_share && df.fc_off == 0);
        if (want_fc_rows > 0) {
            assert(df.w.cpart != 0 && df.op_cgath != 0);
            const RecOp* ro_fc = b.op_of(df.op_cfc);
            assert(ro_fc && param_ival(ro_fc, "N") == want_fc_rows);
            auto k = rad_fake::kit(b, {}, { 16 }, 0);
            RadCtx ctx{};
            ctx.b = &b; ctx.batch = &k->b; ctx.rank = g.rank; ctx.world = world;
            df.context(&ctx, &k->b);
            bool saw_cgath = false;
            for (const RecIssue& io : ctx.issues) {
                if (io.op == df.op_cgath) {
                    saw_cgath = true;
                    /* Direct brows(w.cpart, T): offset 0, cols 0 (whole-row view). */
                    assert(io.opd.size() == 2 && io.opd[0].handle == df.w.cpart &&
                           io.opd[0].offset == 0 && io.opd[0].cols == 0);
                }
            }
            assert(saw_cgath);
        } else {
            assert(df.w.cpart == 0 && df.op_cgath == 0);
            const RecOp* ro_fc = b.op_of(df.op_cfc);
            assert(ro_fc && param_ival(ro_fc, "N") == g.n_embd);
        }
        unsetenv("KTQ_DFLASH_SHARD_FC_I8");
    };

    run_case(1, true,  true,  0,    0);      /* TP1: replicated */
    run_case(2, true,  true,  3328, 3328);   /* TP2: sharded 3328 rows/rank */
    run_case(4, true,  true,  1664, 1664);   /* TP4: sharded 1664 rows/rank */
    run_case(2, true,  false, 0,    0);      /* TP2 KTQ_DFLASH_SHARD_FC_I8=0: replicated */
    run_case(2, false, true,  0,    0);      /* TP2 without all_gather op: safe fallback to replicated */
    std::printf("  -> OK\n");
}

}  // namespace

int main() {
    test_ktq_nt_prep_f16_and_env();
    test_ktq_aq_and_nt_prep_coexistence();
    test_dflash2_fc_i8_sharding_hardening();
    std::printf("ALL KTQI NT_PREP & DFLASH2 HARDENING ARCH TESTS PASSED\n");
    return 0;
}
