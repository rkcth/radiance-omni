/* Ricursive / Ripple declaration and step tests (arch/ricursive), without a GPU or checkpoint:
 * plain BF16, IQ8R, IQR-V4 computed-trellis, DFlash2 hybrid SWA+NoPE drafter, control vectors,
 * both KV cache dtypes, TP=1 and TP=2. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "rad_plugin.h"
#include "../arch/ricursive/ricursive.cpp"

using namespace rad_fake;

namespace {

MetaKV ripple_meta(int64_t n_layers = 80) {
    RadModelMeta m{};
    m.arch_id = "ricursive";
    m.name = "test-ripple-65b";
    m.quant = "";
    m.n_layers = n_layers;
    m.n_embd = 5120;
    m.n_head = 80;
    m.n_head_kv = 8;
    m.head_dim = 128;
    m.n_ff = 40960;
    m.n_vocab = 100352;
    m.n_ctx_train = 2097152;
    m.rms_eps = 1e-6f;
    m.rope_theta = 10000.0f;
    MetaKV k(m);
    std::string lt;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (l) lt += ' ';
        lt += ((l + 1) % 5 == 0) ? "full_attention" : "sliding_attention";
    }
    k.set("sliding_window", "1024")
     .set("embed_scale", "71.55417527999327")
     .set("use_valres", "true")
     .set("use_gated_attention", "true")
     .set("gate_full_precision", "true")
     .set("ffn_clamp_threshold", "20.0")
     .set("layer_types", lt.c_str());
    return k;
}

RadEncoding iq8r() {
    RadEncoding e = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

RadEncoding iqr_v4_u4() {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
    const int tid = rad_enc_add_table(&e, "trellis", RAD_I8, 65536, 1);
    e.plane[tid].block[0] = 256;
    e.plane[tid].block[1] = 1;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    return e;
}

void trunk_encs(RadBuilder* b, const RadEncoding& trunk_e) {
    b->encs.clear();
    for (const char* t : { "attn_q.weight", "attn_gate.weight", "attn_k.weight",
                           "attn_v.weight", "attn_output.weight",
                           "ffn_gate_up.weight", "ffn_down.weight" })
        b->encs.push_back({ t, trunk_e });
    b->encs.push_back({ "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) });
}

void steps_lint_clean(RadBuilder& b, int rank, int world) {
    RadBatch d = decode_batch();
    RadCtx c1{.b = &b, .batch = &d, .rank = rank, .world = world};
    ricursive::step(&c1, &d);
    CHECK_LINT(b, &c1);
    CHECK(c1.step_fail.empty());

    RadBatch p = prefill_batch();
    RadCtx c2{.b = &b, .batch = &p, .rank = rank, .world = world};
    ricursive::step(&c2, &p);
    CHECK_LINT(b, &c2);
    CHECK(c2.step_fail.empty());

    RadBatch w = prefill_batch();
    w.n_tok = 200;
    w.max_q_len = 100;
    RadCtx c3{.b = &b, .batch = &w, .rank = rank, .world = world};
    ricursive::step(&c3, &w);
    CHECK_LINT(b, &c3);
    CHECK(c3.step_fail.empty());
}

}  /* namespace */

TEST(bf16_ripple_65b_schedule_valres_gate_clamp_both_kv_and_tp) {
    for (const bool i8 : { false, true }) {
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                MetaKV mk = ripple_meta(10);
                RadBuilder b;
                RadBuildCtx ctx = build_ctx(rank, world);
                if (i8) ctx.kv_dtype = RAD_I8;
                REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);

                const ricursive::Model& m = ricursive::g_model[rank];
                CHECK(m.g.w_bf16);
                CHECK(!m.trunk_rot);
                CHECK(m.use_valres);
                CHECK(m.use_gated_attn);
                CHECK_NEAR(m.embed_scale, 71.55417527999327, 1e-6);
                CHECK_NEAR(m.ffn_clamp, 20.0, 1e-6);

                REQUIRE_EQ(b.kv_groups.size(), (size_t)2);
                for (const auto& g : b.kv_groups)
                    CHECK_EQ(g.d.dtype, (uint32_t)(i8 ? RAD_I8 : RAD_BF16));

                /* 10 layers: 8 sliding (0..3, 5..8) + 2 full/NoPE (4, 9). */
                REQUIRE_EQ(count_op(b, "lerp_sigmoid"), 10);
                REQUIRE_EQ(count_op(b, "act_mul"), 10);
                REQUIRE_EQ(count_op(b, "swiglu_clamped"), 10);
                REQUIRE_EQ(count_op(b, "attn_paged"), 10);
                REQUIRE_EQ(count_op(b, "rope"), 2 * 8);
                REQUIRE_EQ(count_op(b, "qkv_norm_rope_kv_store"), 10);

                for (int l = 0; l < 10; ++l) {
                    const bool full = ((l + 1) % 5 == 0);
                    const RecOp* a = find_op(b, "attn_paged", l);
                    const RecOp* f = find_op(b, "qkv_norm_rope_kv_store", l);
                    REQUIRE(a && f);
                    CHECK_EQ(pint(a, "window"), full ? 0 : 1024);
                    CHECK_EQ(pint(a, "gqa"), 10);
                    CHECK_EQ(pint(a, "causal"), 1);
                    CHECK_EQ(pint(f, "rotary_dim"), full ? 0 : 128);
                }

                steps_lint_clean(b, rank, world);
            }
        }
    }
}

TEST(iq8r_and_iqr_v4_rotated_trunks_declare_and_lint_clean) {
    for (int mode = 0; mode < 2; ++mode) {
        const RadEncoding enc = mode == 0 ? iq8r() : iqr_v4_u4();
        const int64_t exp_g8 = mode == 0 ? 256 : 128;
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                MetaKV mk = ripple_meta(10);
                RadBuilder b;
                trunk_encs(&b, enc);
                RadBuildCtx ctx = build_ctx(rank, world);
                REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);

                const ricursive::Model& m = ricursive::g_model[rank];
                CHECK(!m.g.w_bf16);
                CHECK(m.trunk_rot);
                CHECK_EQ(m.trunk_g8, exp_g8);
                CHECK(m.h.q8_fed && m.h.q8_rot);
                CHECK(m.vin.q8_fed && m.vin.q8_rot);
                CHECK(m.attn.q8_fed && m.attn.q8_rot);
                CHECK(m.ffn.q8_fed && m.ffn.q8_rot);
                CHECK_EQ(count_op(b, "rmsnorm_had_quant_i8g"), 20);
                CHECK_EQ(count_op(b, "gemm_nt"), 0);
                CHECK_EQ(count_op(b, "gemm_nt_q"), 70);

                steps_lint_clean(b, rank, world);
            }
        }
    }
}

TEST(probe_reports_control_vector_and_dflash2_depth) {
    MetaKV mk = ripple_meta(80);
    RadArchProbe out{};
    REQUIRE_EQ(ricursive::probe(mk.meta(), &out), RAD_OK);
    CHECK_EQ(out.control_vector_ok, 1);
    CHECK_EQ(out.draft_depth, 0);

    mk.set("draft.architectures", "DFlash2DraftModel")
      .set("draft.dflash_config.block_size", "16");
    out = RadArchProbe{};
    REQUIRE_EQ(ricursive::probe(mk.meta(), &out), RAD_OK);
    CHECK_EQ(out.control_vector_ok, 1);
    CHECK_EQ(out.draft_depth, 15);
    CHECK_EQ(out.draft_depth_fixed, 1);
}

TEST(dflash2_hybrid_swa_and_nope_declares_and_steps_clean) {
    MetaKV mk = ripple_meta(10);
    mk.set("draft.architectures", "DFlash2DraftModel")
      .set("draft.num_hidden_layers", "5")
      .set("draft.hidden_size", "5120")
      .set("draft.intermediate_size", "40960")
      .set("draft.num_attention_heads", "80")
      .set("draft.num_key_value_heads", "8")
      .set("draft.head_dim", "128")
      .set("draft.rms_norm_eps", "1e-6")
      .set("draft.rope_theta", "10000.0")
      .set("draft.is_causal", "false")
      .set("draft.use_sliding_window", "true")
      .set("draft.sliding_window", "4096")
      .set("draft.layer_types",
           "sliding_attention sliding_attention sliding_attention sliding_attention full_attention")
      .set("draft.no_rope_layers", "4")
      .set("draft.dflash_config.block_size", "16")
      .set("draft.dflash_config.conv_group_size", "16")
      .set("draft.dflash_config.conv_kernel_size", "4")
      .set("draft.dflash_config.mask_token_id", "100278")
      .set("draft.dflash_config.selector_rank", "256")
      .set("draft.dflash_config.selector_top_k", "32")
      .set("draft.dflash_config.target_layer_ids", "1 3 5 7 9");

    RadBuilder b;
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 15;
    REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);

    const ricursive::Model& m = ricursive::g_model[0];
    CHECK(m.have_df);
    CHECK_EQ(m.n_taps, 5);
    CHECK_EQ(m.df.cfg.no_rope_mask, (uint32_t)(1u << 4));
    CHECK_EQ(m.df.cfg.full_attn_mask, (uint32_t)(1u << 4));
    CHECK(m.df.op_attn_full != 0);

    /* Trunk step + DFlash2 context pass (sharing dflash_src) + DFlash2 query pass all lint clean */
    steps_lint_clean(b, 0, 1);
    RadBatch tr_b = decode_batch();
    RadCtx c_tr{.b = &b, .batch = &tr_b, .rank = 0, .world = 1};
    ricursive::step(&c_tr, &tr_b);
    RadBatch ctx_b = decode_batch();
    ctx_b.draft_pass = -1;
    RadCtx c_ctx{.b = &b, .batch = &ctx_b, .rank = 0, .world = 1};
    ricursive::step(&c_ctx, &ctx_b);
    CHECK_EQ(report_lint(lint_step(b, { &c_tr, &c_ctx })), (size_t)0);
    CHECK(c_ctx.step_fail.empty());

    RadBatch qry_b = decode_batch();
    qry_b.draft_pass = 1;
    qry_b.n_seq = 1;
    qry_b.n_tok = 16;
    qry_b.max_q_len = 16;
    RadCtx c_qry{.b = &b, .batch = &qry_b, .rank = 0, .world = 1};
    ricursive::step(&c_qry, &qry_b);
    CHECK_LINT(b, &c_qry);
    CHECK(c_qry.step_fail.empty());
}

RAD_TEST_MAIN()
