// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* ktqi_moe_cohort_arch_test.cpp -- host unit tests for multi-rate MoE cohorts in
 * KtqiMoeBank / MoeQKTQ, gather_q8 + op_dn_gather threshold coexistence, and
 * DFlash2 on_wire ktqi_rerank candidate buffer sizing. */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include <arch/rad_arch.h>
#include "ktq_decode.h"
#include "ktqi_decode.h"
#include "ktqi_encoding.h"
#include "ktq_dense_op.h"
#include "ktq_fuse.h"
#include "rad_block_mlp_ktq.h"
#include "rad_block_moe_q_ktq.h"
#include "rad_block_dflash2_ktq.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using rad::arch::Geom;
using rad::arch::Names;
using rad::ktq::Dflash2;
using rad::ktq::Dflash2MetaOpts;
using rad::ktq::MoeQKTQ;

RadEncoding make_plain_bf16() {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "plain");
    e.n_planes = 1;
    rad_enc_copy_str(e.plane[0].role, "data");
    e.plane[0].dtype = RAD_BF16;
    return e;
}

MoeQKTQ::Wire make_moe_wire(RadBuilder* b, const Geom& g, const MoeQKTQ::Config& cfg,
                            bool with_q8 = false) {
    MoeQKTQ::Wire w{};
    const int64_t T = g.max_tok;
    const int64_t R = cfg.rows > 0 ? cfg.rows : T;
    const int64_t ne_all = cfg.n_expert_all > 0 ? cfg.n_expert_all : cfg.n_expert;
    w.x = rad::arch::decl_b(b, "x", RAD_BF16, { T, g.n_embd }, RAD_BUF_PERSIST);
    w.h.x = rad::arch::decl_b(b, "hx", RAD_BF16, { T, g.n_embd }, RAD_BUF_PERSIST);
    if (with_q8) {
        w.h.q8 = rad::arch::decl_b(b, "hq8", RAD_I8, { T, g.n_embd });
        w.h.s8 = rad::arch::decl_b(b, "hs8", RAD_F32, { T, g.n_embd / 128 });
        w.h.g8 = 128;
        w.h.q8_rot = true;
        w.gather_q8 = rad::arch::decl_b(b, "gq8", RAD_I8, { T, g.n_embd });
        w.gather_s8 = rad::arch::decl_b(b, "gs8", RAD_F32, { T, g.n_embd / 128 });
        w.gather_g8 = 128;
    }
    w.logits = rad::arch::decl_b(b, "logits", RAD_BF16, { R, ne_all });
    w.ids = rad::arch::decl_b(b, "ids", RAD_I32, { R, cfg.top_k });
    w.ew = rad::arch::decl_b(b, "ew", RAD_BF16, { R, cfg.top_k });
    w.sorted = rad::arch::decl_b(b, "sorted", RAD_I32, { R * cfg.top_k });
    w.eoff = rad::arch::decl_b(b, "eoff", RAD_I32, { cfg.n_expert + 1 });
    w.ecnt = rad::arch::decl_b(b, "ecnt", RAD_I32, { cfg.n_expert });
    w.inv = rad::arch::decl_b(b, "inv", RAD_I32, { R * cfg.top_k });
    w.egu = rad::arch::decl_b(b, "egu", RAD_BF16, { R * cfg.top_k, 2 * cfg.n_ff_exp });
    w.eff.x = rad::arch::decl_b(b, "effx", RAD_BF16, { R * cfg.top_k, cfg.n_ff_exp });
    w.edn = rad::arch::decl_b(b, "edn", RAD_BF16, { R * cfg.top_k, g.n_embd });
    w.moe = rad::arch::decl_b(b, "moe", RAD_BF16, { T, g.n_embd });
    return w;
}

void add_ktq_experts(RadBuilder* b, int64_t F_full, int64_t D,
                     const std::vector<int>& m_gu, const std::vector<int>& m_dn) {
    assert(m_gu.size() == m_dn.size());
    const RadEncoding bf16 = make_plain_bf16();
    for (size_t e = 0; e < m_gu.size(); ++e) {
        const std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
        const std::string dnn = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
        if (m_gu[e] == 0 && m_dn[e] == 0) {
            b->encs.push_back({ gun, bf16 });
            b->encs.push_back({ dnn, bf16 });
            continue;
        }
        RadEncoding egu{}, edn{};
        assert(ktqi_encoding_make(m_gu[e], KTQI_CB_MAD, 1, 2 * F_full, D, &egu) == RAD_OK);
        assert(ktqi_encoding_make(m_dn[e], KTQI_CB_MAD, 0, D, F_full, &edn) == RAD_OK);
        b->encs.push_back({ gun, egu });
        b->encs.push_back({ dnn, edn });
    }
}

void test_multirate_ktq_cohorts_and_router_order() {
    std::printf("[TEST] Multi-rate KTQ cohorts + router rad_weight_row_order + protected tail...\n");
    const int64_t D = 512, F_full = 512;
    /* 10 experts: non-contiguous rates 48 (k3.0), 64 (k4.0), 32 (k2.0), and 2 protected BF16.
     * Expected cohorts in order of first appearance:
     *   cohort 0 (m=48/48): experts {0, 3, 6, 8} -> 4 experts, places 0..3
     *   cohort 1 (m=64/64): experts {1, 4}       -> 2 experts, places 4..5
     *   cohort 2 (m=32/48): experts {2, 7}       -> 2 experts, places 6..7
     *   protected bf16:     experts {5, 9}       -> 2 experts, places 8..9 */
    const std::vector<int> m_gu = { 48, 64, 32, 48, 64,  0, 48, 32, 48,  0 };
    const std::vector<int> m_dn = { 48, 64, 48, 48, 64,  0, 48, 48, 48,  0 };

    for (int world : { 1, 2 }) {
        RadBuilder b{};
        add_ktq_experts(&b, F_full, D, m_gu, m_dn);
        Names nm;
        Geom g{};
        g.n_embd = D;
        g.n_ff_all = F_full;
        g.max_tok = 32;
        g.dtype = "bf16";
        g.act_dtype = RAD_BF16;
        g.w_bf16 = true;
        g.world = world;
        g.rank = 0;
        g.eps = 1e-6;

        MoeQKTQ::Src src{};
        src.cfg.n_expert = 10;
        src.cfg.n_expert_all = 10;
        src.cfg.top_k = 4;
        src.cfg.n_ff_exp = F_full / world;
        src.cfg.rows = 16;
        src.cfg.no_reduce = (world == 1) ? 1 : 0;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        src.router_linear_bias = "blk.0.ffn_gate_inp.bias";
        src.experts_gate_up = "blk.0.experts.gate_up_proj";
        src.experts_down = "blk.0.experts.down_proj";

        std::vector<int> rg;
        assert(MoeQKTQ::rate_groups(&b, nm, 0, 10, &rg) == RAD_OK);
        assert(rg.size() == 10);
        assert(rg[0] == rg[3] && rg[0] == rg[6] && rg[0] == rg[8]);
        assert(rg[1] == rg[4] && rg[1] != rg[0]);
        assert(rg[2] == rg[7] && rg[2] != rg[0] && rg[2] != rg[1]);

        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_ktqi == 1);

        MoeQKTQ::Wire w = make_moe_wire(&b, g, src.cfg);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, true) == RAD_OK);
        assert(moe.cohorts.size() == 3);
        assert(moe.ktq_bank.cohorts.size() == 3);
        assert(moe.cohorts[0].base == 0 && moe.cohorts[0].len == 4);
        assert(moe.cohorts[1].base == 4 && moe.cohorts[1].len == 2);
        assert(moe.cohorts[2].base == 6 && moe.cohorts[2].len == 2);
        assert(moe.n_reg == 8);
        assert(moe.prot.size() == 2 && moe.prot[0] == 8 && moe.prot[1] == 9);

        /* Verify rad_weight_row_order recorded on both router weight and router linear bias. */
        const int32_t want_order[10] = { 0, 3, 6, 8, 1, 4, 2, 7, 5, 9 };
        assert(moe.w_router > 0 && moe.w_router_bias > 0);
        assert(moe.op_router_fused == 0);
        const RecWeight& rw_w = b.weights[moe.w_router - 1];
        const RecWeight& rw_b = b.weights[moe.w_router_bias - 1];
        assert(rw_w.row_order.size() == 10 && rw_b.row_order.size() == 10);
        for (int i = 0; i < 10; ++i) {
            assert(rw_w.row_order[i] == want_order[i]);
            assert(rw_b.row_order[i] == want_order[i]);
        }

        /* Execute a step and verify op ordering + eoff slices + buffer lifetime lint. */
        auto k = rad_fake::kit(b, { 8 }, {});
        RadCtx ctx{};
        ctx.b = &b;
        ctx.batch = &k->b;
        ctx.rank = 0;
        ctx.world = world;
        moe.step(&ctx, &k->b);

        std::vector<const RecIssue*> gu_ops, dn_ops;
        for (const RecIssue& io : ctx.issues) {
            const RecOp* ro = b.op_of(io.op);
            assert(ro != nullptr);
            if (ro->op == KTQI_OP_MOE_GU) gu_ops.push_back(&io);
            else if (ro->op == KTQI_OP_MOE_DN) dn_ops.push_back(&io);
        }
        assert(gu_ops.size() == 3 && dn_ops.size() == 3);
        const int64_t want_base[3] = { 0, 4, 6 };
        const int64_t want_len[3] = { 4, 2, 2 };
        const KtqiMoePos* pgu = ktqi_moe_positions(KTQI_MOE_GATE_UP);
        const KtqiMoePos* pdn = ktqi_moe_positions(KTQI_MOE_DOWN);
        for (int ci = 0; ci < 3; ++ci) {
            const RadOperand& ogu = gu_ops[ci]->opd[(size_t)pgu->offset];
            const RadOperand& odn = dn_ops[ci]->opd[(size_t)pdn->offset];
            assert(ogu.kind == RAD_OPK_BUF && ogu.handle == w.eoff);
            assert(ogu.offset == want_base[ci] && ogu.rows == want_len[ci] + 1);
            assert(odn.kind == RAD_OPK_BUF && odn.handle == w.eoff);
            assert(odn.offset == want_base[ci] && odn.rows == want_len[ci] + 1);
        }

        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &ctx })) == 0);
    }

    /* Four-class uneven TP4 (_mod4) with 2 multi-rate cohorts (4 + 4 experts). */
    {
        RadBuilder b{};
        add_ktq_experts(&b, 1024, D,
                        { 48, 64, 48, 64, 48, 64, 48, 64 },
                        { 48, 64, 48, 64, 48, 64, 48, 64 });
        Names nm;
        Geom g{};
        g.n_embd = D; g.n_ff_all = 1024; g.max_tok = 16;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true;
        g.world = 4; g.rank = 0; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = 8; src.cfg.n_expert_all = 8; src.cfg.top_k = 2;
        src.cfg.n_ff_exp = 256; src.cfg.n_ff_exp_full = 1024; src.cfg.rows = 16;
        src.cfg.ff_lo4[0] = 0; src.cfg.ff_hi4[0] = 256;
        src.cfg.ff_lo4[1] = 0; src.cfg.ff_hi4[1] = 128;
        src.cfg.ff_lo4[2] = 0; src.cfg.ff_hi4[2] = 256;
        src.cfg.ff_lo4[3] = 0; src.cfg.ff_hi4[3] = 128;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        src.experts_gate_up = "blk.0.experts.gate_up_proj";
        src.experts_down = "blk.0.experts.down_proj";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_moe_wire(&b, g, src.cfg);
        MoeQKTQ moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, true) == RAD_OK);
        assert(moe.ktq_bank.cohorts.size() == 2);
        auto k = rad_fake::kit(b, { 4 }, {});
        RadCtx ctx{};
        ctx.b = &b; ctx.batch = &k->b; ctx.rank = 0; ctx.world = 4;
        moe.step(&ctx, &k->b);
        assert(rad_fake::report_lint(rad_fake::lint_step(b, { &ctx })) == 0);
    }
    std::printf("  -> OK\n");
}

void test_multirate_refusals_and_preordered_ids() {
    std::printf("[TEST] Multi-rate cohort pre-ordered expert_ids and refusal paths...\n");
    const int64_t D = 512, F = 256;

    auto run_case = [&](const std::vector<int>& rates, const int32_t* ids, bool ep,
                        bool sig_router) {
        RadBuilder b{};
        add_ktq_experts(&b, F, D, rates, rates);
        Names nm;
        Geom g{};
        g.n_embd = D; g.n_ff_all = F; g.max_tok = 16;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true;
        g.world = 1; g.rank = 0; g.eps = 1e-6;
        MoeQKTQ::Src src{};
        src.cfg.n_expert = ep ? (int64_t)rates.size() / 2 : (int64_t)rates.size();
        src.cfg.n_expert_all = (int64_t)rates.size();
        src.cfg.top_k = 2;
        src.cfg.n_ff_exp = F;
        src.cfg.rows = 16;
        src.cfg.no_reduce = 1;
        src.cfg.expert_ids = ids;
        src.cfg.sigmoid_router = sig_router ? 1 : 0;
        src.norm = "blk.0.ffn_norm.weight";
        src.router = "blk.0.ffn_gate_inp.weight";
        if (sig_router) src.router_bias = "blk.0.exp_probs_b.bias";
        src.experts_gate_up = "blk.0.experts.gate_up_proj";
        src.experts_down = "blk.0.experts.down_proj";
        assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQKTQ::Wire w = make_moe_wire(&b, g, src.cfg);
        MoeQKTQ moe{};
        return rad_fake::stderr_of_rc([&] {
            return moe.declare(&b, nm, g, 0, w, src, false, false);
        });
    };

    /* Pre-ordered expert_ids that put rates {48, 64, 48, 64} into contiguous runs {0,2, 1,3}. */
    const int32_t good_ids[4] = { 0, 2, 1, 3 };
    assert(run_case({ 48, 64, 48, 64 }, good_ids, false, false) == RAD_OK);

    /* Non-contiguous pre-ordered expert_ids must be refused with RAD_E_UNSUPPORTED. */
    const int32_t bad_ids[4] = { 0, 1, 2, 3 };
    assert(run_case({ 48, 64, 48, 64 }, bad_ids, false, false) == RAD_E_UNSUPPORTED);

    /* EP without expert_ids and sigmoid_router without expert_ids must be refused. */
    assert(run_case({ 48, 64, 48, 64, 48, 64, 48, 64 }, nullptr, true, false) == RAD_E_UNSUPPORTED);
    assert(run_case({ 48, 64, 48, 64 }, nullptr, false, true) == RAD_E_UNSUPPORTED);

    /* Odd cohort size (3 of m=48, 1 of m=64) under 2 parity classes must fail with RAD_E_INVAL. */
    assert(run_case({ 48, 48, 48, 64 }, nullptr, false, false) == RAD_E_INVAL);

    /* > 8 distinct rate cohorts must fail with RAD_E_DTYPE. */
    assert(run_case({ 16, 16, 20, 20, 24, 24, 28, 28, 32, 32, 36, 36, 40, 40, 44, 44, 48, 48 },
                    nullptr, false, false) == RAD_E_DTYPE);
    std::printf("  -> OK\n");
}

void test_gather_q8_and_dn_gather_threshold() {
    std::printf("[TEST] gather_q8 (< 129) + op_dn_gather (>= 129) threshold coexistence...\n");
    const int64_t D = 512, F = 256;
    RadBuilder b{};
    const std::vector<int> m16(16, 48);
    add_ktq_experts(&b, F, D, m16, m16);
    Names nm;
    Geom g{};
    g.n_embd = D; g.n_ff_all = F; g.max_tok = 256;
    g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.w_bf16 = true;
    g.world = 1; g.rank = 0; g.eps = 1e-6;

    MoeQKTQ::Src src{};
    src.cfg.n_expert = 16; src.cfg.n_expert_all = 16; src.cfg.top_k = 16;
    src.cfg.n_ff_exp = F; src.cfg.rows = 256; src.cfg.no_reduce = 1;
    src.norm = "blk.0.ffn_norm.weight";
    src.router = "blk.0.ffn_gate_inp.weight";
    src.experts_gate_up = "blk.0.experts.gate_up_proj";
    src.experts_down = "blk.0.experts.down_proj";

    assert(MoeQKTQ::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
    MoeQKTQ::Wire w = make_moe_wire(&b, g, src.cfg, true);
    MoeQKTQ moe{};
    assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);
    assert(moe.gather_q8);
    moe.declare_ktqi_down_gather(&b);
    assert(moe.op_dn_gather != 0);

    auto check_rows = [&](int ntok, bool want_dng, bool want_gi8) {
        auto k = rad_fake::kit(b, {}, { ntok }, 0);
        RadCtx ctx{};
        ctx.b = &b; ctx.batch = &k->b; ctx.rank = 0; ctx.world = 1;
        moe.step(&ctx, &k->b);
        bool saw_dng = false, saw_gi8 = false;
        for (const RecIssue& io : ctx.issues) {
            const RecOp* ro = b.op_of(io.op);
            assert(ro != nullptr);
            if (ro->op == KTQI_OP_MOE_DNG) saw_dng = true;
            if (ro->op == "moe_gather_inv_i8g") saw_gi8 = true;
        }
        assert(saw_dng == want_dng);
        assert(saw_gi8 == want_gi8);
    };

    check_rows(64, false, true);
    check_rows(128, false, true);
    check_rows(129, true, false);
    check_rows(256, true, false);
    std::printf("  -> OK\n");
}

void test_dflash2_on_wire_op_rr_ext_width() {
    std::printf("[TEST] DFlash2 declare_dflash2_from_meta sizes df_cand/df_unary to top_w when op_rr_ext != 0...\n");
    RadBuilder b{};
    rad_fake::MetaKV mkv(RadModelMeta{});
    mkv.set("draft.architectures", "DFlash2DraftModel")
       .set("draft.num_hidden_layers", "2")
       .set("draft.hidden_size", "512")
       .set("draft.intermediate_size", "1024")
       .set("draft.num_attention_heads", "8")
       .set("draft.num_key_value_heads", "2")
       .set("draft.head_dim", "64")
       .set("draft.rms_norm_eps", "1e-6")
       .set("draft.rope_theta", "10000")
       .set("draft.vocab_size", "4096")
       .set("draft.dflash_config.target_layer_ids", "1")
       .set("draft.dflash_config.block_size", "8")
       .set("draft.dflash_config.selector_rank", "64")
       .set("draft.dflash_config.selector_top_k", "16")
       .set("draft.dflash_config.mask_token_id", "1");
    const RadModelMeta* meta = mkv.meta();

    RadBuildCtx bctx = rad_fake::spec_ctx(0, 1, 7);
    bctx.max_tok = 64;
    bctx.max_seqs = 2;

    Names nm;
    Geom target{};
    target.n_layer = 4;
    target.n_embd = 512;
    target.n_ff = 1024;
    target.n_head = 8;
    target.n_head_kv = 2;
    target.head_dim = 64;
    target.n_vocab = 4096;
    target.n_vocab_all = 4096;
    target.max_tok = 64;
    target.max_seqs = 2;
    target.max_ctx = 128;
    target.dtype = "bf16";
    target.act_dtype = RAD_BF16;
    target.kv_dtype = "bf16";
    target.w_bf16 = true;
    target.world = 1;
    target.rank = 0;
    target.theta = 10000.0f;
    target.eps = 1e-6f;

    rad_buf src_buf = rad::arch::decl_b(&b, "df_src_tap", RAD_BF16, { 64, 512 }, RAD_BUF_PERSIST);
    rad_weight tok_w = rad::arch::decl_w(&b, "token_embd.weight", RAD_BF16, { 4096, 512 },
                                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, rad::arch::grp_model());

    Dflash2MetaOpts o{};
    o.base_layer = 4;
    o.n_taps = 1;
    o.src_buf = src_buf;
    o.tok_embd = tok_w;
    o.probe_i8 = false;
    o.on_wire = [](RadBuilder* qb, const Geom&, int64_t, int64_t sr,
                   Dflash2& qdf, Dflash2::Wire& qdw, void*) -> int {
        qdf.top_w = Dflash2::kRerankR;
        const RadParam p[] = { RAD_RANGE("M", 1, sr), RAD_INT("R", qdf.top_w) };
        qdf.op_rr_ext = rad_decl_op(qb, "ktqi_rerank", p, 2, nullptr, 0);
        (void)qdw;
        return qdf.op_rr_ext ? RAD_OK : RAD_E_UNSUPPORTED;
    };

    Dflash2 df{};
    Dflash2::Wire dw{};
    rad_kvgroup kv = 0;
    assert(rad::ktq::declare_dflash2_from_meta(&b, nm, meta, &bctx, target, o, &df, &dw, &kv) == RAD_OK);
    assert(df.w_lm == 0 && df.op_rr_ext != 0);
    const RecBuf& cand = b.bufs[dw.cand - 1];
    const RecBuf& unary = b.bufs[dw.unary - 1];
    const int64_t sr = target.max_seqs * 7;
    assert(cand.d.rank == 2 && cand.d.shape[0] == sr && cand.d.shape[1] == Dflash2::kRerankR);
    assert(unary.d.rank == 2 && unary.d.shape[0] == sr && unary.d.shape[1] == Dflash2::kRerankR);
    std::printf("  -> OK\n");
}

}  // namespace

int main() {
    test_multirate_ktq_cohorts_and_router_order();
    test_multirate_refusals_and_preordered_ids();
    test_gather_q8_and_dn_gather_threshold();
    test_dflash2_on_wire_op_rr_ext_width();
    std::printf("ALL KTQI MOE COHORT & DFLASH2 ARCH TESTS PASSED\n");
    return 0;
}
