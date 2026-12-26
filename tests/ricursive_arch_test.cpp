/* Ricursive / Ripple declaration and step tests (arch/ricursive), without a GPU or checkpoint:
 * plain BF16, IQ8R, IQR-V4 computed-trellis, W4A8/W8A8/unrotated i8a8/GGUF, DFlash2 hybrid
 * SWA+NoPE drafter (TP=1 & TP=2, BF16 & i8 KV, split draft KV, short_block, vocab_real),
 * control vectors (ctx.cvec=1), feature ablations, and negative metadata validation. */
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

void add_dflash2_meta(MetaKV& mk, const char* taps = "1 3 5 7 9") {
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
      .set("draft.dflash_config.target_layer_ids", taps);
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

RadEncoding w4a8_row_i8() {
    return rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
}

RadEncoding i8a8_unrot() {
    return rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
}

RadEncoding w4a16_asym() {
    RadEncoding e = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_add_plane(&e, "zero", RAD_U4, 1, 128);
    return e;
}

void trunk_encs(RadBuilder* b, const RadEncoding& trunk_e, bool include_draft = false) {
    b->encs.clear();
    for (const char* t : { "attn_q.weight", "attn_gate.weight", "attn_k.weight",
                           "attn_v.weight", "attn_output.weight",
                           "ffn_gate_up.weight", "ffn_down.weight" })
        b->encs.push_back({ t, trunk_e });
    b->encs.push_back({ "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) });
    if (include_draft) {
        b->encs.push_back({ "dflash.fc.weight", trunk_e });
        RadEncoding dh = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
        rad_enc_add_plane(&dh, "zero", RAD_U8, 1, 128);
        b->encs.push_back({ "dflash.draft_head.weight", dh });
    }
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

                /* embed_lookup carries mult = embed_scale */
                const RecOp* emb = find_op(b, "embed_lookup", 0);
                REQUIRE(emb != nullptr);
                CHECK_NEAR(pflt(emb, "mult"), 71.55417527999327, 1e-6);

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
                /* Exact wire (default build_ctx): 20 ar_rmsnorm ops at world==2. */
                CHECK_EQ(count_op(b, "ar_rmsnorm"), world == 2 ? 20 : 0);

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

TEST(iq8r_and_iqr_v4_rotated_trunks_fuse_gate_ar_and_residual_fold) {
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
                /* At world==2 (exact wire), 19 of 20 sub-block boundaries fuse into PeriNorm
                 * sandwich, leaving layer 0's attn pre-norm as rmsnorm_had_quant_i8g. */
                CHECK_EQ(count_op(b, "rmsnorm_had_quant_i8g"), world == 2 ? 1 : 20);
                CHECK_EQ(count_op(b, "ar_rmsnorm_post_had_quant_i8g"), world == 2 ? 19 : 0);
                CHECK_EQ(count_op(b, "lerp_sigmoid_had_quant_i8g"), 10);
                CHECK_EQ(count_op(b, "lerp_sigmoid"), 0);
                CHECK_EQ(count_op(b, "gate_had_quant_i8g"), 10);
                CHECK_EQ(count_op(b, "act_mul"), 0);
                CHECK_EQ(count_op(b, "ar_rmsnorm"), world == 2 ? 20 : 0);
                /* Clamped IQR gated fold declared for IQR-V4 (mode==1), not IQ8R (mode==0). */
                CHECK_EQ(count_op(b, "gemm_nt_q_gated"), mode == 1 ? 10 : 0);
                if (mode == 1) {
                    const RecOp* gg = find_op(b, "gemm_nt_q_gated", 0);
                    REQUIRE(gg != nullptr);
                    CHECK_NEAR(pflt(gg, "limit"), 20.0, 1e-6);
                }
                /* Only layer 9's MLP needs an explicit add; the other 19 sub-blocks fold into
                 * the next sub-block's NormQuant / sandwich! */
                CHECK_EQ(count_op(b, "add"), 1);
                CHECK_EQ(count_op(b, "gemm_nt"), 0);
                CHECK_EQ(count_op(b, "gemm_nt_q"), 70);

                steps_lint_clean(b, rank, world);
            }
        }
    }
}

TEST(tp2_wire6_and_perinorm_sandwich_t16_dispatch) {
    for (int rank = 0; rank < 2; ++rank) {
        MetaKV mk = ripple_meta(10);
        RadBuilder b;
        trunk_encs(&b, iqr_v4_u4());
        RadBuildCtx ctx = build_ctx(rank, 2);
        ctx.tp_wire_lossy = 1;
        ctx.tp_wire_min_bytes = 128 * 1024; /* --tp-wire: 160 KiB at T=16 triggers wire=6 */
        REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);

        CHECK_EQ(count_op(b, "ar_rmsnorm"), 40);                  /* 20 exact + 20 wire=6 */
        CHECK_EQ(count_op(b, "ar_rmsnorm_post_had_quant_i8g"), 38); /* 19 exact + 19 wire=6 */
        CHECK_EQ(count_op(b, "lerp_sigmoid_had_quant_i8g"), 10);
        CHECK_EQ(count_op(b, "gemm_nt_q_gated"), 10);

        /* Verify T=16 (160 KiB >= 128 KiB wire6 floor) dispatches wire=6 sandwich, wire=6 final
         * ar_rmsnorm, clamped gemm_nt_q_gated, and lerp_sigmoid_had_quant_i8g with 0 unfused AR. */
        RadBatch v16 = prefill_batch();
        v16.n_tok = 16;
        v16.max_q_len = 16;
        RadCtx cv16{.b = &b, .batch = &v16, .rank = rank, .world = 2};
        ricursive::step(&cv16, &v16);
        CHECK_LINT(b, &cv16);
        CHECK(cv16.step_fail.empty());
        int n_sand_w6 = 0, n_ar_rms_w6 = 0, n_unfused_ar = 0, n_gated = 0, n_valhq = 0;
        for (const auto& is : cv16.issues) {
            const RecOp& ro = b.ops[(size_t)(is.op - 1)];
            if (ro.op == "ar_rmsnorm_post_had_quant_i8g") {
                CHECK_EQ(pint(&ro, "wire"), 6);
                CHECK_NEAR(pflt(&ro, "post_eps"), pflt(&ro, "eps"), 1e-12);
                ++n_sand_w6;
            } else if (ro.op == "ar_rmsnorm") {
                CHECK_EQ(pint(&ro, "wire"), 6);
                ++n_ar_rms_w6;
            } else if (ro.op == "all_reduce") {
                ++n_unfused_ar;
            } else if (ro.op == "gemm_nt_q_gated") {
                ++n_gated;
            } else if (ro.op == "lerp_sigmoid_had_quant_i8g") {
                ++n_valhq;
            }
        }
        CHECK_EQ(n_sand_w6, 19);
        CHECK_EQ(n_ar_rms_w6, 1); /* layer 9 MLP tail */
        CHECK_EQ(n_unfused_ar, 1); /* embed_ar only */
        CHECK_EQ(n_gated, 10);
        CHECK_EQ(n_valhq, 10);
    }
}

TEST(non_rotated_quantized_trunks_emit_zero_fp8_quant_ops) {
    const RadEncoding cases[] = { w4a8_row_i8(), i8a8_unrot(), w4a16_asym() };
    for (int ci = 0; ci < 3; ++ci) {
        MetaKV mk = ripple_meta(5);
        RadBuilder b;
        trunk_encs(&b, cases[ci]);
        RadBuildCtx ctx = build_ctx(0, 1);
        REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);

        CHECK_EQ(count_op(b, "rmsnorm_quant_fp8"), 0);
        CHECK_EQ(count_op(b, "quant_act_fp8"), 0);
        CHECK_EQ(count_op(b, "swiglu_clamped_quant_fp8"), 0);
        CHECK_EQ(count_op(b, "gated_quant_fp8"), 0);
        CHECK_EQ(count_op(b, "swiglu_clamped"), 5);

        steps_lint_clean(b, 0, 1);
    }
}

TEST(feature_ablations_and_control_vectors_lint_clean) {
    /* Ablate valres, gated_attention, embed_scale=null, ffn_clamp=0 */
    {
        MetaKV mk = ripple_meta(5);
        mk.set("use_valres", "false")
          .set("use_gated_attention", "false")
          .set("embed_scale", "null")
          .set("ffn_clamp_threshold", "0.0");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);
        const ricursive::Model& m = ricursive::g_model[0];
        CHECK(!m.use_valres);
        CHECK(!m.use_gated_attn);
        CHECK_NEAR(m.embed_scale, 1.0, 1e-9);
        CHECK_NEAR(m.ffn_clamp, 0.0, 1e-9);
        CHECK_EQ(count_op(b, "lerp_sigmoid"), 0);
        CHECK_EQ(count_op(b, "act_mul"), 0);
        CHECK_EQ(count_op(b, "swiglu_clamped"), 0);
        CHECK_EQ(count_op(b, "silu_mul"), 5);
        steps_lint_clean(b, 0, 1);
    }

    /* Control vectors (ctx.cvec != nullptr) on rotated IQR-V4 trunk at TP=2 */
    std::vector<float> cv_dir((size_t)(5 * 5120), 0.01f);
    std::vector<float> cv_scales(5, 1.0f);
    const RadControlVector cv{ cv_dir.data(), cv_scales.data(), 5120, 5 };
    for (int rank = 0; rank < 2; ++rank) {
        MetaKV mk = ripple_meta(5);
        RadBuilder b;
        trunk_encs(&b, iqr_v4_u4());
        RadBuildCtx ctx = build_ctx(rank, 2);
        ctx.cvec = &cv;
        REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);
        /* Per-layer !lay.proj.steered() fold: only steered layers + final layer emit MLP add (4 vs 5). */
        CHECK_EQ(count_op(b, "add"), 4);
        CHECK_EQ(count_op(b, "hc_project"), 4);
        steps_lint_clean(b, rank, 2);
    }
}

TEST(probe_reports_control_vector_and_dflash2_depth) {
    MetaKV mk = ripple_meta(80);
    RadArchProbe out{};
    REQUIRE_EQ(ricursive::probe(mk.meta(), &out), RAD_OK);
    CHECK_EQ(out.shape_probe_ok, 1);
    CHECK_EQ(out.control_vector_ok, 1);
    CHECK_EQ(out.draft_depth, 0);

    mk.set("draft.architectures", "DFlash2DraftModel")
      .set("draft.dflash_config.block_size", "16");
    out = RadArchProbe{};
    REQUIRE_EQ(ricursive::probe(mk.meta(), &out), RAD_OK);
    CHECK_EQ(out.shape_probe_ok, 1);
    CHECK_EQ(out.control_vector_ok, 1);
    CHECK_EQ(out.draft_depth, 15);
    CHECK_EQ(out.draft_depth_fixed, 1);
}

TEST(dflash2_production_iqr_tp2_i8kv_split_kv_and_short_block) {
    for (const bool i8 : { false, true }) {
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                MetaKV mk = ripple_meta(10);
                add_dflash2_meta(mk, "1 3 5 7 9");

                RadBuilder b;
                trunk_encs(&b, iqr_v4_u4(), /*include_draft=*/true);
                RadBuildCtx ctx = build_ctx(rank, world);
                ctx.max_spec = 15;
                if (i8) ctx.kv_dtype = RAD_I8;
                REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);

                const ricursive::Model& m = ricursive::g_model[rank];
                CHECK(m.have_df);
                CHECK_EQ(m.n_taps, 5);
                CHECK_EQ(m.df.cfg.no_rope_mask, (uint32_t)(1u << 4));
                CHECK_EQ(m.df.cfg.full_attn_mask, (uint32_t)(1u << 4));
                CHECK_EQ(m.df.cfg.window, (int64_t)4096);
                CHECK_EQ(m.df.cfg.full_window, (int64_t)16384);
                CHECK_EQ(m.df.cfg.vocab_real, (int64_t)100278);
                CHECK_EQ(m.df.block_lo, (int64_t)4);
                CHECK(m.df.op_attn_full != 0);
                /* Feature 2 #4/#5: DFlash2 fuses context hidden_norm+quant, IQR gate_up+silu+quant,
                 * and head_dim=128 qkv_norm_rope_kv_store on both query and context passes. */
                CHECK(m.df.op_cnorm_q != 0);
                CHECK(m.df.op_gug[0] != 0);
                CHECK(m.df.op_qkr[0] != 0);
                CHECK(m.df.op_cqkr[0] != 0);
                CHECK(m.kv_draft != 0 && m.kv_draft_full != 0);
                CHECK_EQ(m.df.kv_full, m.kv_draft_full);
                /* 2 trunk KV groups + 2 split drafter KV groups (4096 window + 16384 window) */
                REQUIRE_EQ(b.kv_groups.size(), (size_t)4);
                CHECK_EQ(b.kv_groups[2].d.kind, (int)RAD_KV_WINDOW);
                CHECK_EQ(b.kv_groups[2].d.window, (int64_t)4096);
                CHECK_EQ(b.kv_groups[3].d.kind, (int)RAD_KV_WINDOW);
                CHECK_EQ(b.kv_groups[3].d.window, (int64_t)16384);
                /* Rank 1 (or world=1) holds padded vocab [100278..100352) and declares op_dpad */
                if (world == 1 || rank == 1) CHECK(m.df.op_dpad != 0);
                else                         CHECK(m.df.op_dpad == 0);

                /* Trunk + context pass + full-block query pass + short-block (4) query pass */
                steps_lint_clean(b, rank, world);

                RadBatch tr_b = decode_batch();
                RadCtx c_tr{.b = &b, .batch = &tr_b, .rank = rank, .world = world};
                ricursive::step(&c_tr, &tr_b);

                RadBatch ctx_b = decode_batch();
                ctx_b.draft_pass = -1;
                RadCtx c_ctx{.b = &b, .batch = &ctx_b, .rank = rank, .world = world};
                ricursive::step(&c_ctx, &ctx_b);
                CHECK_EQ(report_lint(lint_step(b, { &c_tr, &c_ctx })), (size_t)0);
                CHECK(c_ctx.step_fail.empty());
                /* Context pass uses fused qkv_norm_rope_kv_store on all 5 layers (head_dim=128),
                 * with NoPE layer 4 declaring rotary_dim=0 and fused op_cnorm_q. */
                int ctx_qkr = 0, ctx_ropes = 0, ctx_cnq = 0;
                for (const auto& is : c_ctx.issues) {
                    const RecOp& ro = b.ops[(size_t)(is.op - 1)];
                    if (ro.op == "qkv_norm_rope_kv_store") {
                        ++ctx_qkr;
                        if (ctx_qkr == 5) CHECK_EQ(pint(&ro, "rotary_dim"), 0);
                    } else if (ro.op == "rope") {
                        ++ctx_ropes;
                    } else if (ro.op == "rmsnorm_had_quant_i8g") {
                        ++ctx_cnq;
                    }
                }
                CHECK_EQ(ctx_qkr, 5);
                CHECK_EQ(ctx_ropes, 0);
                CHECK_EQ(ctx_cnq, 1);

                for (int64_t blk : { (int64_t)16, (int64_t)4 }) {
                    RadBatch qry_b = decode_batch();
                    qry_b.draft_pass = 1;
                    qry_b.n_seq = 1;
                    qry_b.n_tok = blk;
                    qry_b.max_q_len = blk;
                    RadCtx c_qry{.b = &b, .batch = &qry_b, .rank = rank, .world = world};
                    ricursive::step(&c_qry, &qry_b);
                    CHECK_LINT(b, &c_qry);
                    CHECK(c_qry.step_fail.empty());
                }
            }
        }
    }
}

TEST(negative_validation_rejects_bad_configs) {
    /* 1. world > n_head_kv (n_head_kv = 8, world = 16) */
    {
        MetaKV mk = ripple_meta(5);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 16);
        CHECK(ricursive::declare(&b, mk.meta(), &ctx) < 0);
    }
    /* 2. Out-of-range target_layer_ids */
    {
        MetaKV mk = ripple_meta(10);
        add_dflash2_meta(mk, "1 3 5 7 99");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        CHECK(ricursive::declare(&b, mk.meta(), &ctx) < 0);
    }
    /* 3. Duplicate target_layer_ids */
    {
        MetaKV mk = ripple_meta(10);
        add_dflash2_meta(mk, "1 3 5 5 9");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        CHECK(ricursive::declare(&b, mk.meta(), &ctx) < 0);
    }
    /* 4. Non-power-of-two block_size (max_spec = 6 -> block = 7) */
    {
        MetaKV mk = ripple_meta(10);
        add_dflash2_meta(mk, "1 3 5 7 9");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 6;
        CHECK(ricursive::declare(&b, mk.meta(), &ctx) < 0);
    }
    /* 5. Clamped sr when max_seqs * block > max_tok */
    {
        MetaKV mk = ripple_meta(10);
        add_dflash2_meta(mk, "1 3 5 7 9");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        ctx.max_seqs = 256;
        ctx.max_tok = 2048;
        REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);
        const ricursive::Model& m = ricursive::g_model[0];
        CHECK_EQ(m.df.qrows, (int64_t)2048);
        CHECK_EQ(m.df.srows, (int64_t)((2048 / 16) * 15));
    }
}

TEST(ricursive_chat_format_declares_hermes_tool_calls_and_think) {
    const RadChatFormat* cf = ricursive::ricursive_chat_format();
    REQUIRE(cf != nullptr);
    CHECK_EQ(cf->struct_size, (uint32_t)sizeof(RadChatFormat));
    CHECK_EQ(std::string(cf->name), std::string("ricursive"));
    CHECK_EQ(std::string(cf->reasoning_open), std::string("<think>\n"));
    CHECK_EQ(std::string(cf->reasoning_close), std::string("</think>\n"));
    CHECK_EQ(cf->reasoning_in_prompt, (uint32_t)RAD_CHAT_THINK_FROM_PROMPT);
    CHECK_EQ(cf->n_reasoning_breaks, (uint32_t)1);
    CHECK_EQ(std::string(cf->reasoning_breaks[0]), std::string("<tool_call>"));
    CHECK_EQ(std::string(cf->name_prefix), std::string("<tool_call>"));
    CHECK_EQ(std::string(cf->name_suffix), std::string(""));
    CHECK_EQ(std::string(cf->call_end), std::string("</tool_call>"));
    CHECK_EQ(cf->args_form, (uint32_t)RAD_CHAT_ARGS_OBJECT);
    CHECK_EQ(std::string(cf->object_args_key), std::string("arguments"));
    CHECK_EQ(cf->n_triggers, (uint32_t)1);
    CHECK_EQ(std::string(cf->triggers[0]), std::string("<tool_call>"));
}

TEST(ricursive_cast_v3_wires_router_add_and_skips_sand_on_cast_layers) {
    MetaKV mk = ripple_meta(8);
    RadBuilder b;
    RadBuildCtx ctx = build_ctx(0, 1);

    float dummy_dir[8] = {};
    float dummy_router[8] = {};
    int32_t dummy_rmap[4] = { 0, 1, 0, 1 };
    int32_t dummy_seq_route[4] = {};
    float dummy_scales[8] = { 0, 0, 1, 1, 1, 1, 0, 0 };
    RadControlVector cv{};
    cv.n_layers = 8;
    cv.n_embd = 5120;
    cv.dir = dummy_dir;
    cv.scales = dummy_scales;
    cv.cast_dir = dummy_dir;
    cv.cast_n_routes = 4;
    cv.cast_n_experts = 2;
    cv.cast_max_slots = 256;
    cv.cast_router_layer = 2;
    cv.cast_first = 2;
    cv.cast_last = 5;
    cv.cast_flags = 1u;
    cv.cast_router = dummy_router;
    cv.cast_rmap = dummy_rmap;
    cv.cast_seq_route = dummy_seq_route;
    ctx.cvec = &cv;

    REQUIRE_EQ(ricursive::declare(&b, mk.meta(), &ctx), RAD_OK);
    const ricursive::Model& m = ricursive::g_model[0];
    CHECK(m.b_cast_on != RAD_NULL_HANDLE);
    CHECK(m.layers[2].cast_route.op != RAD_NULL_HANDLE);
    CHECK(m.layers[2].cast_add.op != RAD_NULL_HANDLE);
    CHECK(m.layers[3].cast_add.op != RAD_NULL_HANDLE);
    CHECK(m.layers[5].cast_add.op != RAD_NULL_HANDLE);
    CHECK_EQ(m.layers[1].cast_add.op, RAD_NULL_HANDLE);
    CHECK_EQ(m.layers[6].cast_add.op, RAD_NULL_HANDLE);
    CHECK(m.layers[2].mlp.op_add != RAD_NULL_HANDLE);
    CHECK(m.layers[3].mlp.op_add != RAD_NULL_HANDLE);
    CHECK_EQ(m.layers[3].attn.op_sand_exact, RAD_NULL_HANDLE);
    CHECK_EQ(m.layers[4].attn.op_sand_exact, RAD_NULL_HANDLE);
}

RAD_TEST_MAIN()
