// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* museglimmer_ktq_test.cpp -- host graph and step tests for museglimmer_ktq (ABI 52):
 *   - KTQ trunk declarations and steps (8 layers, [sliding RoPE x3, full NoPE], gated attention,
 *     four Gemma-2 centered norms, weightless embed and Q/K norms, final norm + softcap)
 *   - TP2 even sharding and TP4 KV-head replication (2 KV heads over 4 ranks via shard spans)
 *   - KtqAq producer-fused activation quantization (a8g128) and mixed rotated-i8 / BF16 linears
 *   - Optional libr4d_museglimmer fusions, tree verify, FV-A3, and TP2 prefill pipelining
 *   - Hybrid vocabulary edges (embed_ktqi, embed_tq, KtqHostTable i8, ktqi R16 lm_head + span)
 *   - Complete BF16 vision tower with Muse Glimmer 1.5 video_compression_ratio=4 (stock ops)
 *   - Official DFlash-2 drafter (BF16 head and ktqi head + ktqi_rerank) and DFlash-1 fallback
 *   - Multi-instance slot isolation and named refusals */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

struct TestWeight {
    std::string name;
    int         m = 48;
    int         cb = KTQI_CB_MAD;
    int         stacked = 0;
    int64_t     rows = 0, cols = 0;
    int         r16 = 0;
    int         i8 = 0;
};

static std::vector<TestWeight> g_weights;
static int g_tok_form = 0; /* 0=bf16, >0=embed_tq bits, -m=embed_ktqi rate, -999=host_table i8 */
static int64_t g_tok_rows = 2048, g_tok_cols = 512;

static int make_tok_enc(int form, int64_t rows, int64_t cols, RadEncoding* out) {
    if (form == -999) {
        rad_enc_clear(out);
        rad_enc_copy_str(out->scheme, "affine");
        rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
        rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
        return RAD_OK;
    }
    if (form < 0) return ktqi_encoding_make(-form, KTQI_CB_MAD, 0, rows, cols, out);
    char dt[16];
    std::snprintf(dt, sizeof dt, "u%d", form);
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, "affine");
    rad_enc_copy_str(out->transform, "fwht128");
    rad_enc_add_plane(out, "codes", rad_dtype_parse(dt), 1, 1);
    rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
    rad_enc_add_table(out, "table", RAD_F32, 1, (int64_t)1 << form);
    return RAD_OK;
}

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    if (source && g_tok_form != 0 && !std::strcmp(source, "token_embd.weight")) {
        if (shape) { shape[0] = g_tok_rows; shape[1] = g_tok_cols; }
        if (rank) *rank = 2;
        return make_tok_enc(g_tok_form, g_tok_rows, g_tok_cols, out);
    }
    for (const auto& w : g_weights) {
        if (source && w.name == source) {
            if (shape) { shape[0] = w.rows; shape[1] = w.cols; }
            if (rank) *rank = 2;
            if (w.i8) {
                rad_enc_clear(out);
                rad_enc_copy_str(out->scheme, "affine");
                rad_enc_copy_str(out->transform, "fwht128");
                rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
                rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
                return RAD_OK;
            }
            return w.r16 ? ktqi_encoding_make_r16(w.m, w.cb, w.stacked, w.rows, w.cols, out)
                         : ktqi_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
        }
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../museglimmer_ktq.cpp"
#undef rad_weight_encoding

namespace {

constexpr int64_t kLayers = 8;
constexpr int64_t kEmbd   = 512;
constexpr int64_t kHeads  = 8;
constexpr int64_t kKvAll  = 2;
constexpr int64_t kHd     = 128;
constexpr int64_t kFf     = 1024;
constexpr int64_t kVocab  = 2048;

MetaKV muse_meta() {
    RadModelMeta m{};
    m.arch_id    = "museglimmer";
    m.name       = "test-museglimmer-ktq";
    m.quant      = "ktq";
    m.n_layers   = kLayers;
    m.n_embd     = kEmbd;
    m.n_head     = kHeads;
    m.n_head_kv  = kKvAll;
    m.head_dim   = kHd;
    m.n_ff       = kFf;
    m.n_vocab    = kVocab;
    m.rms_eps    = 1e-5f;
    m.rope_theta = 500000.0f;
    MetaKV k(m);
    for (const char* pre : { "", "text_config." }) {
        k.set((std::string(pre) + "sliding_window").c_str(), "2048")
         .set((std::string(pre) + "qk_scale_factor").c_str(), "3.87")
         .set((std::string(pre) + "post_norm_eps").c_str(), "1e-8")
         .set((std::string(pre) + "output_multiplier").c_str(), "0.19611613513818404")
         .set((std::string(pre) + "final_logit_softcapping").c_str(), "20")
         .set((std::string(pre) + "rope_parameters.rope_theta").c_str(), "500000")
         .set((std::string(pre) + "rope_parameters.rope_type").c_str(), "default")
         .set((std::string(pre) + "layer_types").c_str(),
              "sliding_attention sliding_attention sliding_attention full_attention "
              "sliding_attention sliding_attention sliding_attention full_attention")
         .set((std::string(pre) + "layer_rope_theta").c_str(),
              "500000 500000 500000 0 500000 500000 500000 0");
    }
    return k;
}

MetaKV with_vision(MetaKV k, int vcr = 1) {
    k.set("vision_config.model_type", "muse_glimmer_vision")
     .set("vision_config.num_hidden_layers", "4")
     .set("vision_config.hidden_size", "96")
     .set("vision_config.num_attention_heads", "8")
     .set("vision_config.intermediate_size", "256")
     .set("vision_config.patch_size", "14")
     .set("vision_config.patch_temporal", "2")
     .set("vision_config.merge_size", "2")
     .set("vision_config.pos_emb_height", "4")
     .set("vision_config.pos_emb_width", "4")
     .set("vision_config.layer_norm_eps", "1e-05")
     .set("vision_config.hidden_act", "gelu")
     .set("vision_config.rope_parameters.rope_type", "axial")
     .set("vision_config.rope_parameters.rope_theta", "10000")
     .set("vision_config.layer_types",
          "window_attention window_attention window_attention full_attention")
     .set("vision_config.use_ij_pos_encoding", "true")
     .set("projector_hidden_size", "128")
     .set("projector_hidden_act", "gelu")
     .set("out_hidden_size", "384");
    if (vcr != 1)
        k.set("vision_config.video_compression_ratio", std::to_string(vcr).c_str());
    return k;
}

MetaKV with_dflash2(MetaKV k) {
    k.set("draft.architectures", "DFlash2DraftModel")
     .set("draft.num_hidden_layers", "2")
     .set("draft.hidden_size", std::to_string(kEmbd).c_str())
     .set("draft.intermediate_size", "512")
     .set("draft.num_attention_heads", std::to_string(kHeads).c_str())
     .set("draft.num_key_value_heads", std::to_string(kKvAll).c_str())
     .set("draft.head_dim", std::to_string(kHd).c_str())
     .set("draft.rms_norm_eps", "1e-5")
     .set("draft.rope_theta", "500000")
     .set("draft.is_causal", "0")
     .set("draft.use_sliding_window", "1")
     .set("draft.sliding_window", "2048")
     .set("draft.dflash_config.block_size", "16")
     .set("draft.dflash_config.mask_token_id", "1")
     .set("draft.dflash_config.conv_kernel_size", "2")
     .set("draft.dflash_config.conv_group_size", "16")
     .set("draft.dflash_config.selector_rank", "64")
     .set("draft.dflash_config.selector_top_k", "16")
     .set("draft.target_layer_ids", "1 5");
    return k;
}

void add_dflash2_i8_weights() {
    const int64_t qd = kHeads * kHd;
    const int64_t kvd = kKvAll * kHd;
    const int64_t df_ff = 512;
    g_weights.push_back({ "dflash.fc.weight", 0, 0, 0, kEmbd, 2 * kEmbd, 0, 1 });
    for (int l = 0; l < 2; ++l) {
        auto add = [&](const char* suf, int stacked, int64_t r, int64_t c) {
            g_weights.push_back({ "dflash.blk." + std::to_string(l) + "." + suf + ".weight",
                                  0, 0, stacked, r, c, 0, 1 });
        };
        add("attn_q",      0, qd,        kEmbd);
        add("attn_k",      0, kvd,       kEmbd);
        add("attn_v",      0, kvd,       kEmbd);
        add("attn_output", 0, kEmbd,     qd);
        add("ffn_gate_up", 1, 2 * df_ff, kEmbd);
        add("ffn_down",    0, kEmbd,     df_ff);
    }
}

void fill_ktq_trunk(int m = 64) {
    g_weights.clear();
    g_tok_form = 0;
    const int64_t qd = kHeads * kHd;
    const int64_t kvd = kKvAll * kHd;
    for (int l = 0; l < kLayers; ++l) {
        auto add = [&](const char* suf, int stacked, int64_t r, int64_t c) {
            g_weights.push_back({ "blk." + std::to_string(l) + "." + suf + ".weight",
                                  m, KTQI_CB_MAD, stacked, r, c, 0, 0 });
        };
        add("attn_q",      0, qd,     kEmbd);
        add("attn_gate",   0, qd,     kEmbd);
        add("attn_k",      0, kvd,    kEmbd);
        add("attn_v",      0, kvd,    kEmbd);
        add("attn_output", 0, kEmbd,  qd);
        add("ffn_gate_up", 1, 2*kFf,  kEmbd);
        add("ffn_down",    0, kEmbd,  kFf);
    }
}

std::string param_s(const RecOp& op, const char* key) {
    for (const auto& p : op.p)
        if (p.key == key) return p.sval;
    return "";
}

long long param_i(const RecOp& op, const char* key, long long dflt = -1) {
    for (const auto& p : op.p)
        if (p.key == key) return p.ival;
    return dflt;
}

double param_d(const RecOp& op, const char* key, double dflt = -1.0) {
    for (const auto& p : op.p)
        if (p.key == key) return p.dval;
    return dflt;
}

int count_issued(const RadBuilder& b, const RadCtx& c, const char* op_name) {
    int n = 0;
    for (const auto& is : c.issues) {
        const RecOp* ro = b.op_of(is.op);
        if (ro && ro->op == op_name) ++n;
    }
    return n;
}

void test_ktq_trunk_declares_and_steps() {
    std::printf("[TEST] KTQ trunk declares 56 ktqi_dense ops, 2 KV groups, gated attn, double norms...\n");
    fill_ktq_trunk(64);
    MetaKV mk = muse_meta();
    const RadModelMeta* meta = mk.meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx(0, 1);
    assert(museglimmer_ktq::declare(&b, meta, &ctx) == RAD_OK);

    assert(count_op(b, "ktqi_dense") == 56);
    assert(count_op(b, "gemm_nt") == 0);
    assert(count_op(b, "sigmoid") == 8);
    assert(count_op(b, "mul") == 8);
    assert(count_op(b, "silu_mul") == 8);
    assert(count_op(b, "rope") == 12);  /* 6 sliding layers * (Q + K), 2 full NoPE layers */
    assert(count_op(b, "logits_gemm") == 1);
    assert(count_op(b, "logit_softcap") == 1);
    assert(b.kv_groups.size() == 2);
    assert(b.kv_groups[0].d.kind == RAD_KV_WINDOW && b.kv_groups[0].d.window == 2048);
    assert(b.kv_groups[1].d.kind == RAD_KV_FULL);
    assert(b.binds.size() == 8);
    for (int l = 0; l < 8; ++l)
        assert(b.binds[(size_t)l].second == (rad_kvgroup)((l % 4 == 3) ? 2 : 1));

    /* Check QK norm mult=3.87 and final norm mult=output_multiplier, wadd=0. */
    int qn_mult = 0, centered_pre = 0, centered_post = 0, final_plain = 0;
    for (const auto& op : b.ops) {
        if (op.op != "rmsnorm") continue;
        const double mult = param_d(op, "mult", -1.0);
        const double wadd = param_d(op, "wadd", -1.0);
        const double eps  = param_d(op, "eps", -1.0);
        if (std::fabs(mult - 3.87) < 1e-4) ++qn_mult;
        if (std::fabs(wadd - 1.0) < 1e-6 && std::fabs(eps - 1e-5) < 1e-9) ++centered_pre;
        if (std::fabs(wadd - 1.0) < 1e-6 && std::fabs(eps - 1e-8) < 1e-11) ++centered_post;
        if (std::fabs(wadd - 0.0) < 1e-6 && std::fabs(mult - 0.19611613513818404) < 1e-5) ++final_plain;
    }
    assert(qn_mult == 8);
    assert(centered_pre == 16);
    assert(centered_post == 16);
    assert(final_plain == 1);

    /* Run a trunk step and validate liveness/lint. */
    auto pk = kit(b, { 4 }, {});
    auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
    assert(passes.size() == 1);
    assert(passes[0]->step_fail.empty());
    assert(report_lint(lint_step(b, view(passes))) == 0);
    assert(count_issued(b, *passes[0], "ktqi_dense") == 56);
    assert(count_issued(b, *passes[0], "ktqi_nt_prep") == kLayers);
    assert(count_issued(b, *passes[0], "muse_logits_gemm_softcap") == 1);
    assert(count_issued(b, *passes[0], "logits_gemm") == 0);
    assert(count_issued(b, *passes[0], "logit_softcap") == 0);
    std::printf("  -> OK\n");
}

void test_tp2_and_tp4_kv_replication() {
    std::printf("[TEST] TP2 even split and TP4 KV-head replication (2 KV heads across 4 ranks)...\n");
    fill_ktq_trunk(48);
    MetaKV mk = muse_meta();
    const RadModelMeta* meta = mk.meta();

    for (int world : { 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(museglimmer_ktq::declare(&b, meta, &ctx) == RAD_OK);
            assert(count_op(b, "ktqi_dense") == 56);
            assert(count_op(b, "all_reduce") == 17);  /* 1 embed + 8 attn + 8 ffn */

            int spanned_kv = 0;
            for (const auto& w : b.weights) {
                if (w.name.find(".attn_k.weight.record") != std::string::npos ||
                    w.name.find(".attn_v.weight.record") != std::string::npos) {
                    if (world == 4) {
                        const int64_t want_lo = ((rank / 2) * kHd) / 16;
                        const int64_t want_hi = want_lo + kHd / 16;
                        assert(w.span_set && w.span_lo == want_lo && w.span_hi == want_hi);
                        ++spanned_kv;
                    } else {
                        assert(!w.span_set);
                    }
                }
            }
            if (world == 4) assert(spanned_kv == 16);  /* 8 layers * (k + v) */
        }
    }
    std::printf("  -> OK\n");
}

void test_aq_and_mixed_i8_bf16() {
    std::printf("[TEST] KtqAq producer fusion (sigmoid_mul + sandwich post_eps=1e-8) and mixed i8/BF16...\n");
    fill_ktq_trunk(64);
    MetaKV mk = muse_meta();
    mk.set("ktq.act.*", "a8g128");
    RadBuilder b;
    /* Keep libr4d_museglimmer ops absent here to test pure ktqi + stock path. */
    b.undeclared.insert("muse_rope_table");
    b.undeclared.insert("muse_qk_norm_rope_kv");
    b.undeclared.insert("muse_attn_paged_gate");
    b.undeclared.insert("muse_attn_paged_gate_tree");
    b.undeclared.insert("muse_sigmoid_mul");
    b.undeclared.insert("muse_post_norm_add");
    b.undeclared.insert("muse_sandwich_norm");
    b.undeclared.insert("muse_ar_post_norm_add");
    b.undeclared.insert("muse_ar_sandwich_norm");
    b.undeclared.insert("muse_logits_gemm_softcap");
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 15;
    assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
    assert(count_op(b, "ktqi_actq") >= 40);

    int n_sigmul = 0, n_sw_post_eps = 0;
    for (const auto& op : b.ops) {
        if (op.op != "ktqi_actq") continue;
        if (param_s(op, "pre") == "sigmoid_mul") ++n_sigmul;
        if (param_i(op, "post", 0) == 1 && std::fabs(param_d(op, "post_eps", 0.0) - 1e-8) < 1e-11)
            ++n_sw_post_eps;
    }
    assert(n_sigmul >= 8);
    assert(n_sw_post_eps >= 15);  /* 8 attn->ffn + 7 ffn->next */

    /* Step at T=1 (xb sandwich + sigmoid_mul), T=16 (DFlash-2 verify), and T=200 (prefill A8). */
    for (int T : { 1, 16, 200 }) {
        auto pk = (T == 200) ? kit(b, {}, { 200 }) : kit(b, { T }, {});
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
        if (T == 1 || T == 200) {
            /* All 8 sigmoid+mul and 15 inter-block sandwiches fold into ktqi_actq. */
            assert(count_issued(b, *passes[0], "ktqi_nt_prep") == 0);
            assert(count_issued(b, *passes[0], "sigmoid") == 0);
            assert(count_issued(b, *passes[0], "mul") == 0);
            assert(count_issued(b, *passes[0], "add") == 1);  /* only final layer close */
            /* Without libr4d_museglimmer, tail falls back cleanly to stock logits_gemm + logit_softcap. */
            assert(count_issued(b, *passes[0], "logits_gemm") == 1);
            assert(count_issued(b, *passes[0], "logit_softcap") == 1);
        } else {
            /* T=16 verify band (below int8_verify=17): ktqi_nt_prep rotates Q/gate/K/V once per layer! */
            assert(count_issued(b, *passes[0], "ktqi_nt_prep") == kLayers);
        }
    }

    /* Mixed container: layer 0 attn_q..v rotated i8, layer 1 BF16, rest KTQ. */
    fill_ktq_trunk(48);
    for (auto& w : g_weights) {
        if (w.name.rfind("blk.0.attn_", 0) == 0 && w.name.find("output") == std::string::npos)
            w.i8 = 1;
    }
    g_weights.erase(
        std::remove_if(g_weights.begin(), g_weights.end(),
                       [](const TestWeight& w) { return w.name.rfind("blk.1.", 0) == 0; }),
        g_weights.end());
    RadBuilder b2;
    MetaKV mk2 = muse_meta();
    assert(museglimmer_ktq::declare(&b2, mk2.meta(), &ctx) == RAD_OK);
    assert(count_op(b2, "gemm_nt") == 7);
    assert(count_op(b2, "gemm_nt_q") == 4);
    assert(count_op(b2, "ktqi_dense") == 45);
    std::printf("  -> OK\n");
}

void test_libr4d_museglimmer_fusions_tp1_tp2() {
    std::printf("[TEST] Optional libr4d_museglimmer fusions on TP1 & TP2 (T=1, 16, 32, 200) + taps...\n");
    fill_ktq_trunk(64);
    add_dflash2_i8_weights();
    MetaKV mk = with_dflash2(muse_meta());
    mk.set("ktq.act.*", "a8g128");

    for (int world : { 1, 2 }) {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 15;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "muse_rope_table") == 1);
        assert(count_op(b, "muse_qk_norm_rope_kv") == kLayers);
        assert(count_op(b, "muse_sigmoid_mul") == kLayers);
        assert(count_op(b, "muse_sandwich_norm") == 2 * kLayers - 1);
        /* Every libr4d_museglimmer fusion op must be declared optional to avoid startup holes. */
        for (const auto& op : b.ops) {
            if (op.op.rfind("muse_", 0) == 0) assert(op.optional);
        }
        if (world == 2) {
            assert(count_op(b, "muse_ar_post_norm_add") == 2 * kLayers);
            assert(count_op(b, "muse_ar_sandwich_norm") == 2 * kLayers - 1);
        } else {
            assert(count_op(b, "muse_ar_post_norm_add") == 0);
            assert(count_op(b, "muse_ar_sandwich_norm") == 0);
        }

        for (int T : { 1, 16, 32, 200 }) {
            auto pk = (T == 200) ? kit(b, {}, { 200 })
                    : (T == 32)  ? kit(b, { 16, 16 }, {})
                                 : kit(b, { T }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "muse_rope_table") == 1);
            assert(count_issued(b, *passes[0], "muse_qk_norm_rope_kv") == kLayers);
            assert(count_issued(b, *passes[0], "kv_store") == 0);
            assert(count_issued(b, *passes[0], "rope") == 0);
            if (T == 16) {
                /* DFlash-2 verify T=16: zero unfused sigmoid/mul/add; TP2 uses chained AR. */
                assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == kLayers);
                assert(count_issued(b, *passes[0], "sigmoid") == 0);
                assert(count_issued(b, *passes[0], "mul") == 0);
                assert(count_issued(b, *passes[0], "add") == 0);
                if (world == 1) {
                    assert(count_issued(b, *passes[0], "muse_sandwich_norm") == 2 * kLayers - 1);
                    assert(count_issued(b, *passes[0], "muse_post_norm_add") == 1);
                } else {
                    assert(count_issued(b, *passes[0], "muse_ar_sandwich_norm") == 2 * kLayers - 1);
                    assert(count_issued(b, *passes[0], "muse_ar_post_norm_add") == 1);
                    /* Only the embed all_reduce remains un-fused on TP2 T=16. */
                    assert(count_issued(b, *passes[0], "all_reduce") == 1);
                }
            } else if (world == 2 && (T == 1 || T == 32)) {
                /* TP2 T=1 or T=32 (KtqAq active): all 16 trunk ARs use muse_ar_post_norm_add. */
                assert(count_issued(b, *passes[0], "muse_ar_post_norm_add") == 2 * kLayers);
                assert(count_issued(b, *passes[0], "all_reduce") == 1);  /* embed only */
            }
        }
    }
    std::printf("  -> OK\n");
}

void test_hybrid_vocab_edges() {
    std::printf("[TEST] Hybrid token_embd (embed_ktqi / embed_tq / KtqHostTable) and ktqi R16 head...\n");
    MetaKV mk = muse_meta();
    for (int form : { -48, 4, -999 }) {
        fill_ktq_trunk(48);
        g_tok_form = form;
        g_tok_rows = kVocab;
        g_tok_cols = kEmbd;
        g_weights.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, kVocab, kEmbd, 1, 0 });
        for (int rank : { 0, 1 }) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, 2);
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            if (form == -48) assert(count_op(b, "embed_ktqi") == 1);
            if (form == 4)   assert(count_op(b, "embed_tq") == 1);
            if (form == -999) assert(count_op(b, "embed_lookup_planes") == 1);
            /* R16 head at TP2 declares whole ktqi_dense + span ktqi_dense + all_gather (row=Vr/8). */
            assert(count_op(b, "logits_gemm") == 0);
            assert(count_op(b, "ktqi_dense") == 58);
            assert(count_op(b, "all_gather") == 1);
            for (const auto& op : b.ops) {
                if (op.op == "all_gather")
                    assert(param_i(op, "row", -1) == (kVocab / 2) / 8);
            }
        }
    }
    g_tok_form = 0;
    std::printf("  -> OK\n");
}

void test_vision_1_5_video_compression() {
    std::printf("[TEST] Vision tower with Muse Glimmer 1.5 video_compression_ratio=4 (stock ops)...\n");
    fill_ktq_trunk(48);
    MetaKV mk = with_vision(muse_meta(), 4);
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_enc_patches = 64;

    RadBuilder b;
    assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
    assert(b.encoder.merge == 4);
    /* Zero-new-op compressed video: 2 pixtral_merge ops + 1 pool_cols(k=4) op. */
    assert(count_op(b, "pixtral_merge") == 2);
    assert(count_op(b, "pool_cols") == 1);
    assert(count_op(b, "pixtral_pool_merge") == 0);

    std::vector<uint16_t> pix(16 * 3 * 2 * 14 * 14, 0);
    std::vector<int32_t> crd(4 * 16, 0);
    std::vector<int32_t> cu = { 0, 16 };
    std::vector<int32_t> sh = { 4 }, sw = { 4 };

    /* 1. Still image pass: single pixtral_merge, no pool_cols. */
    RadBatch b_img{};
    b_img.enc = RAD_MM_IMAGE;
    b_img.enc_n_patch = 16;
    b_img.enc_n_seg = 1;
    b_img.enc_pixels = pix.data();
    b_img.enc_coord = crd.data();
    b_img.enc_cu = cu.data();
    b_img.enc_seg_h = sh.data();
    b_img.enc_seg_w = sw.data();
    RadCtx c_img{};
    c_img.b = &b;
    c_img.batch = &b_img;
    museglimmer_ktq::step(&c_img, &b_img);
    assert(c_img.step_fail.empty());
    assert(count_issued(b, c_img, "pixtral_merge") == 1);
    assert(count_issued(b, c_img, "pool_cols") == 0);

    /* 2. Compressed video pass: pixtral_merge -> pool_cols -> stage v.vcrd -> pixtral_merge. */
    RadBatch b_vid = b_img;
    b_vid.enc = RAD_MM_VIDEO;
    RadCtx c_vid{};
    c_vid.b = &b;
    c_vid.batch = &b_vid;
    museglimmer_ktq::step(&c_vid, &b_vid);
    assert(c_vid.step_fail.empty());
    assert(count_issued(b, c_vid, "pixtral_merge") == 2);
    assert(count_issued(b, c_vid, "pool_cols") == 1);

    /* 3. Legacy combined-mask compatibility: older runtimes pass encoder.modalities
     * (RAD_MM_IMAGE | RAD_MM_VIDEO) on image passes; fall back to 2x2 image merge. */
    RadBatch b_v210 = b_img;
    b_v210.enc = RAD_MM_IMAGE | RAD_MM_VIDEO;
    RadCtx c_v210{};
    c_v210.b = &b;
    c_v210.batch = &b_v210;
    museglimmer_ktq::step(&c_v210, &b_v210);
    assert(c_v210.step_fail.empty());
    assert(count_issued(b, c_v210, "pixtral_merge") == 1);
    assert(count_issued(b, c_v210, "pool_cols") == 0);

    /* 4. Segment grid not divisible by merge * pool_factor rejected upfront with 0 ops issued. */
    std::vector<int32_t> bad_sh = { 2 }, bad_sw = { 8 };
    RadBatch b_bad = b_vid;
    b_bad.enc_seg_h = bad_sh.data();
    b_bad.enc_seg_w = bad_sw.data();
    RadCtx c_bad{};
    c_bad.b = &b;
    c_bad.batch = &b_bad;
    museglimmer_ktq::step(&c_bad, &b_bad);
    assert(!c_bad.step_fail.empty());
    assert(c_bad.issues.empty());
    std::printf("  -> OK\n");
}

void test_dflash2_drafter() {
    std::printf("[TEST] Official DFlash-2 drafter (BF16 head and ktqi head + ktqi_rerank)...\n");
    fill_ktq_trunk(48);
    add_dflash2_i8_weights();
    MetaKV mk = with_dflash2(muse_meta());
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 15;

    {
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(b.drafter.depth == 15);
    }

    /* With ktqi lm_head: activates ktqi_rerank on DFlash2. */
    g_weights.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, kVocab, kEmbd, 1, 0 });
    {
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(count_op(b, "ktqi_rerank") == 1);
    }
    std::printf("  -> OK\n");
}

void test_multi_instance_and_refusals() {
    std::printf("[TEST] Multi-instance slots and named refusals...\n");
    fill_ktq_trunk(48);
    MetaKV mk = muse_meta();
    RadBuilder b0, b1;
    RadBuildCtx c0 = build_ctx(0, 1);
    RadBuildCtx c1 = build_ctx(0, 1);
    c1.slot_base = 2;
    assert(museglimmer_ktq::declare(&b0, mk.meta(), &c0) == RAD_OK);
    assert(museglimmer_ktq::declare(&b1, mk.meta(), &c1) == RAD_OK);

    /* Refusal: MoE checkpoint. */
    {
        MetaKV bad = muse_meta();
        bad.m.n_expert = 8;
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &c0) == RAD_E_UNSUPPORTED);
    }
    /* Refusal: mrope_section. */
    {
        MetaKV bad = muse_meta();
        bad.set("rope_parameters.mrope_section", "16 24 24");
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &c0) == RAD_E_UNSUPPORTED);
    }
    /* Refusal: bad layer_types schedule. */
    {
        MetaKV bad = muse_meta();
        bad.set("layer_types",
                "full_attention sliding_attention sliding_attention full_attention "
                "sliding_attention sliding_attention sliding_attention full_attention");
        bad.set("text_config.layer_types",
                "full_attention sliding_attention sliding_attention full_attention "
                "sliding_attention sliding_attention sliding_attention full_attention");
        RadBuilder b;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &c0) == RAD_E_UNSUPPORTED);
    }
    /* Refusal: non-square video_compression_ratio=3 (RAD_E_INVAL) and unsupported square 9. */
    {
        MetaKV bad = with_vision(muse_meta(), 3);
        RadBuilder b;
        RadBuildCtx cv = build_ctx(0, 1);
        cv.max_enc_patches = 64;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &cv) == RAD_E_INVAL);
    }
    {
        MetaKV bad = with_vision(muse_meta(), 9);
        RadBuilder b;
        RadBuildCtx cv = build_ctx(0, 1);
        cv.max_enc_patches = 64;
        assert(museglimmer_ktq::declare(&b, bad.meta(), &cv) == RAD_E_UNSUPPORTED);
    }
    std::printf("  -> OK\n");
}

void test_optimize_to_death_paths() {
    std::printf("[TEST] Tier-1 opt paths: attn_gate (gqa=16/8), --draft-tree, FV-A3, TP2 pipe, IQ8R fc shard...\n");

    /* 1. Muse Glimmer GQA=16 (TP1/TP2) and GQA=8 (TP4) with DFlash-2 --draft-tree. */
    auto fill_gqa16_trunk = [&](int m_rate) {
        g_weights.clear();
        for (int l = 0; l < kLayers; ++l) {
            char buf[64];
            auto add = [&](const char* fmt, int64_t r, int64_t c, int stk) {
                std::snprintf(buf, sizeof buf, fmt, l);
                g_weights.push_back({ buf, m_rate, KTQI_CB_MAD, stk, r, c, 0, 0 });
            };
            add("blk.%d.attn_q.weight",      32 * kHd, kEmbd, 0);
            add("blk.%d.attn_gate.weight",   32 * kHd, kEmbd, 0);
            add("blk.%d.attn_k.weight",      kKvAll * kHd, kEmbd, 0);
            add("blk.%d.attn_v.weight",      kKvAll * kHd, kEmbd, 0);
            add("blk.%d.attn_output.weight", kEmbd, 32 * kHd, 0);
            add("blk.%d.ffn_gate_up.weight", 2 * kFf, kEmbd, 1);
            add("blk.%d.ffn_down.weight",    kEmbd, kFf, 0);
        }
    };
    MetaKV mk16 = with_dflash2(muse_meta());
    mk16.m.n_head = 32;  /* gqa=16 on TP1/TP2, gqa=8 on TP4 */
    mk16.set("ktq.act.*", "a8g128");

    for (int world : { 1, 2, 4 }) {
        fill_gqa16_trunk(48);
        add_dflash2_i8_weights();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 16;   /* 16-node DFlash-2 tree uses 17 verify rows. */
        ctx.draft_tree = 1;
        assert(museglimmer_ktq::declare(&b, mk16.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "muse_rope_table") == 1);
        assert(count_op(b, "muse_attn_paged_gate") == kLayers);
        assert(count_op(b, "muse_attn_paged_gate_tree") == kLayers);
        assert(count_op(b, "attn_paged_qrow_tree") == kLayers);
        assert(b.drafter_parents != 0);

        /* Verify IQ8R dflash.fc row-sharding at TP2/TP4. */
        int fc_sharded = 0;
        for (const auto& w : b.weights) {
            if (w.name == "dflash.fc.weight") {
                if (world > 1) {
                    assert(w.d.shard == RAD_SHARD_ROW && w.d.shape[0] == kEmbd / world);
                    ++fc_sharded;
                } else {
                    assert(w.d.shard == RAD_SHARD_NONE && w.d.shape[0] == kEmbd);
                }
            }
        }
        if (world > 1) assert(fc_sharded == 1);

        /* Non-tree verify T=16: uses fused muse_attn_paged_gate and zero standalone sigmoid_mul. */
        {
            auto pk = kit(b, { 16 }, {});
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate") == kLayers);
            assert(count_issued(b, *passes[0], "attn_paged") == 0);
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
            assert(count_issued(b, *passes[0], "sigmoid") == 0);
            assert(count_issued(b, *passes[0], "mul") == 0);
        }

        /* Pure 15-node tree verify (16 rows, aq_o off): uses fused muse_attn_paged_gate_tree. */
        {
            auto pk = kit(b, { 16 }, {});
            std::vector<int32_t> sp(16, -1);
            for (int i = 1; i < 16; ++i) sp[i] = i - 1;
            pk->b.spec_parent = sp.data();
            pk->b.n_seq_decode = 1;
            pk->b.n_tok_decode = 16;
            pk->b.max_q_len_decode = 16;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree") == kLayers);
            assert(count_issued(b, *passes[0], "attn_paged_qrow_tree") == 0);
            assert(count_issued(b, *passes[0], "attn_paged") == 0);
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
        }

        /* Pure 16-node tree verify (17 rows) under a8g128: aq_o takes T=17, so non-gated
         * attn_paged_qrow_tree runs and aq_o folds sigmoid_mul (never double-gating). */
        {
            auto pk = kit(b, { 17 }, {});
            std::vector<int32_t> sp(17, -1);
            for (int i = 1; i < 17; ++i) sp[i] = i - 1;
            pk->b.spec_parent = sp.data();
            pk->b.n_seq_decode = 1;
            pk->b.n_tok_decode = 17;
            pk->b.max_q_len_decode = 17;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "attn_paged_qrow_tree") == kLayers);
            assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree") == 0);
            assert(count_issued(b, *passes[0], "attn_paged") == 0);
            assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
        }

        /* Mixed decode tree + prefill chunk: ordinary attn_paged + attn_paged_qrow_tree. */
        {
            auto pk = kit(b, { 17 }, { 48 });
            std::vector<int32_t> sp(17, -1);
            for (int i = 1; i < 17; ++i) sp[i] = i - 1;
            pk->b.spec_parent = sp.data();
            pk->b.n_seq_decode = 1;
            pk->b.n_tok_decode = 17;
            pk->b.max_q_len_decode = 17;
            auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, world);
            assert(passes.size() == 1 && passes[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(passes))) == 0);
            assert(count_issued(b, *passes[0], "attn_paged") == kLayers);
            assert(count_issued(b, *passes[0], "attn_paged_qrow_tree") == kLayers);
        }
    }

    /* 1b. Shipped f16 activation mode + 16-node tree (17 rows): muse_attn_paged_gate_tree fires. */
    {
        fill_gqa16_trunk(48);
        add_dflash2_i8_weights();
        MetaKV mk_f16 = with_dflash2(muse_meta());
        mk_f16.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_spec = 16;
        ctx.draft_tree = 1;
        assert(museglimmer_ktq::declare(&b, mk_f16.meta(), &ctx) == RAD_OK);
        auto pk = kit(b, { 17 }, {});
        std::vector<int32_t> sp(17, -1);
        for (int i = 1; i < 17; ++i) sp[i] = i - 1;
        pk->b.spec_parent = sp.data();
        pk->b.n_seq_decode = 1;
        pk->b.n_tok_decode = 17;
        pk->b.max_q_len_decode = 17;
        auto passes = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 2);
        assert(passes.size() == 1 && passes[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(passes))) == 0);
        assert(count_issued(b, *passes[0], "muse_attn_paged_gate_tree") == kLayers);
        assert(count_issued(b, *passes[0], "muse_sigmoid_mul") == 0);
    }

    /* 2. FV-A3 last-layer prefill elision (mid-chunk n_out=0 and final-chunk n_out=1). */
    {
        fill_gqa16_trunk(48);
        MetaKV mk = muse_meta();
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

        /* Mid-chunk prefill (n_out == 0): last layer skips Q/Gate/Attn/O/FFN. */
        auto pk_mid = kit(b, {}, { 128 });
        pk_mid->b.n_out = 0;
        pk_mid->b.out_ids = nullptr;
        auto p_mid = run_passes(b, museglimmer_ktq::step, { pk_mid.get() }, 0, 1);
        assert(p_mid.size() == 1 && p_mid[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_mid))) == 0);
        assert(count_issued(b, *p_mid[0], "ktqi_dense") == 7 * kLayers - 5);
        assert(count_issued(b, *p_mid[0], "attn_paged") == kLayers - 1);
        assert(count_issued(b, *p_mid[0], "kv_store") == 1);  /* last layer KV-only */

        /* Final-chunk prefill (n_out == 1 < T): gathers 1 row before last-layer O/FFN, skips op_gather. */
        auto pk_fin = kit(b, {}, { 128 });
        auto p_fin = run_passes(b, museglimmer_ktq::step, { pk_fin.get() }, 0, 1);
        assert(p_fin.size() == 1 && p_fin[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_fin))) == 0);
        assert(count_issued(b, *p_fin[0], "gather_rows") == 3);  /* fv_gx + fv_ga + fv_gg (no op_gather) */
        assert(count_issued(b, *p_fin[0], "muse_logits_gemm_softcap") == 1);
        assert(count_issued(b, *p_fin[0], "logits_gemm") == 0);
        assert(count_issued(b, *p_fin[0], "logit_softcap") == 0);
    }

    /* 2b. Tail fusion guards: M > 64 fallback, RADIANCE_MUSE_FUSE_LOGITS_CAP=0, i8 head, and probe tree_pays. */
    {
        fill_gqa16_trunk(48);
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_out_rows = 80;
        if (ctx.max_tok < 80) ctx.max_tok = 80;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "muse_logits_gemm_softcap") == 1);
        /* M = 16 <= 64: fused muse_logits_gemm_softcap fires. */
        auto pk16 = kit(b, { 16 }, {});
        auto p16 = run_passes(b, museglimmer_ktq::step, { pk16.get() }, 0, 1);
        assert(p16.size() == 1 && p16[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p16))) == 0);
        assert(count_issued(b, *p16[0], "muse_logits_gemm_softcap") == 1);
        assert(count_issued(b, *p16[0], "logit_softcap") == 0);
        /* M = 70 > 64: falls back cleanly to stock logits_gemm + logit_softcap. */
        auto pk70 = kit(b, { 70 }, {});
        auto p70 = run_passes(b, museglimmer_ktq::step, { pk70.get() }, 0, 1);
        assert(p70.size() == 1 && p70[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p70))) == 0);
        assert(count_issued(b, *p70[0], "muse_logits_gemm_softcap") == 0);
        assert(count_issued(b, *p70[0], "logits_gemm") == 1);
        assert(count_issued(b, *p70[0], "logit_softcap") == 1);

        /* RADIANCE_MUSE_FUSE_LOGITS_CAP=0 disables fused BF16 tail declaration cleanly. */
        setenv("RADIANCE_MUSE_FUSE_LOGITS_CAP", "0", 1);
        RadBuilder bnofuse;
        assert(museglimmer_ktq::declare(&bnofuse, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(bnofuse, "muse_logits_gemm_softcap") == 0);
        assert(count_op(bnofuse, "logits_gemm") == 1);
        assert(count_op(bnofuse, "logit_softcap") == 1);
        unsetenv("RADIANCE_MUSE_FUSE_LOGITS_CAP");

        /* i8 lm_head must NOT declare BF16 muse_logits_gemm_softcap. */
        g_weights.push_back({ "output.weight", 0, 0, 0, kVocab, kEmbd, 0, 1 });
        RadBuilder bi8;
        assert(museglimmer_ktq::declare(&bi8, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(bi8, "muse_logits_gemm_softcap") == 0);
        assert(count_op(bi8, "logits_gemm") == 1);
        assert(count_op(bi8, "logit_softcap") == 1);

        /* probe() tree_pays respects RADIANCE_MUSE_DRAFT_TREE (default 0, toggleable to 1). */
        unsetenv("RADIANCE_MUSE_DRAFT_TREE");
        RadArchProbe pb0{};
        assert(museglimmer_ktq::probe(mk.meta(), &pb0) == RAD_OK && pb0.tree_pays == 0);
        setenv("RADIANCE_MUSE_DRAFT_TREE", "1", 1);
        RadArchProbe pb1{};
        assert(museglimmer_ktq::probe(mk.meta(), &pb1) == RAD_OK && pb1.tree_pays == 1);
        unsetenv("RADIANCE_MUSE_DRAFT_TREE");
    }

    /* 3. 2-Lane TP2 prefill pipelining (trunk_overlap, T=1024, with and without FV-A3). */
    {
        fill_gqa16_trunk(48);
        add_dflash2_i8_weights();
        MetaKV mk = with_dflash2(muse_meta());
        mk.m.n_head = 32;
        mk.set("ktq.act.*", "a8g128");
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_tok = 1024;
        ctx.max_spec = 15;
        ctx.tp_wire_lossy = 0;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);

        /* T=1024 final-chunk prefill (n_out=1): overlaps layers 0..6 on 2 lanes and FV-A3 on layer 7. */
        auto pk_fin = kit(b, {}, { 1024 });
        auto p_fin = run_passes(b, museglimmer_ktq::step, { pk_fin.get() }, 0, 2);
        assert(p_fin.size() == 1 && p_fin[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_fin))) == 0);
        assert(count_issued(b, *p_fin[0], "all_reduce") >= 1 + 4 * (kLayers - 1));

        /* T=1024 mid-chunk prefill (n_out=0): overlaps layers 0..6 and KV-only layer 7. */
        auto pk_mid = kit(b, {}, { 1024 });
        pk_mid->b.n_out = 0;
        pk_mid->b.out_ids = nullptr;
        auto p_mid = run_passes(b, museglimmer_ktq::step, { pk_mid.get() }, 0, 2);
        assert(p_mid.size() == 1 && p_mid[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_mid))) == 0);
        assert(count_issued(b, *p_mid[0], "ktqi_nt_prep") == 0);  /* A8 prefill uses ktqi_actq */
    }

    /* 4. Multi-suh ktqi_nt_prep on f16 trunk (overlap slices + FV-A3 skip) and KTQ_FUSE_NT_PREP=0. */
    {
        fill_gqa16_trunk(48);
        MetaKV mk = muse_meta();
        mk.m.n_head = 32;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_tok = 1024;
        ctx.tp_wire_lossy = 0;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(b, "ktqi_nt_prep") == kLayers);

        /* T=1024 mid-chunk prefill on f16: 2 slices per overlapped layer (0..6), skipped on FV-A3 layer 7. */
        auto pk_mid = kit(b, {}, { 1024 });
        pk_mid->b.n_out = 0;
        pk_mid->b.out_ids = nullptr;
        auto p_mid = run_passes(b, museglimmer_ktq::step, { pk_mid.get() }, 0, 2);
        assert(p_mid.size() == 1 && p_mid[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(p_mid))) == 0);
        assert(count_issued(b, *p_mid[0], "ktqi_nt_prep") == 2 * (kLayers - 1));

        /* KTQ_FUSE_NT_PREP=0 disables ktqi_nt_prep declaration cleanly. */
        setenv("KTQ_FUSE_NT_PREP", "0", 1);
        RadBuilder boff;
        assert(museglimmer_ktq::declare(&boff, mk.meta(), &ctx) == RAD_OK);
        assert(count_op(boff, "ktqi_nt_prep") == 0);
        unsetenv("KTQ_FUSE_NT_PREP");
    }

    std::printf("  -> OK\n");
}

void test_control_vector_and_cast() {
    std::printf("test_control_vector_and_cast...\n");
    fill_ktq_trunk(48);
    MetaKV mk = muse_meta();
    mk.set("ktq.act.*", "a8g128");

    /* probe() advertises control_vector_ok == 1 and chat_format uses strict Muse ATEM mode. */
    RadArchProbe pr{};
    assert(museglimmer_ktq::probe(mk.meta(), &pr) == RAD_OK && pr.control_vector_ok == 1);
    const RadChatFormat* cf = museglimmer_ktq::chat_format(mk.meta());
    assert(cf != nullptr && cf->args_form == RAD_CHAT_ARGS_MUSE &&
           cf->reasoning_breaks == nullptr && cf->n_reasoning_breaks == 0);

    /* Non-vacuous baseline: without cvec, inter-layer FFN->next-attn sandwich AQ and FV-A3 are ON. */
    {
        RadBuilder bb;
        RadBuildCtx bctx = build_ctx(0, 1);
        assert(museglimmer_ktq::declare(&bb, mk.meta(), &bctx) == RAD_OK);
        const auto& bm = museglimmer_ktq::g_model[0];
        assert(bm.fv_on && bm.fv_kv_only);
        assert(bm.layers[1].aq_attn.op_sw != 0);
    }

    /* 1. HcProject only (b_proj_on != 0, b_cast_on == 0). */
    {
        std::vector<float> dirs((size_t)(kLayers * kEmbd), 0.125f);
        std::vector<float> scales((size_t)kLayers, 0.0f);
        scales[0] = 0.5f;   /* HcProject skips layer <= 0 */
        scales[1] = 1.0f;
        scales[3] = -0.25f;
        RadControlVector cv{};
        cv.dir = dirs.data();
        cv.scales = scales.data();
        cv.n_layers = kLayers;
        cv.n_embd = kEmbd;

        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.cvec = &cv;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        const auto& m = museglimmer_ktq::g_model[0];
        assert(m.b_proj_on != 0 && m.b_cast_on == 0);
        assert(!m.fv_on && !m.fv_kv_only);
        for (int l = 1; l < kLayers; ++l) {
            assert(m.layers[(size_t)l].aq_attn.op_sw == 0);
            assert(m.layers[(size_t)(l - 1)].op_sw_ffn_next == 0);
            assert(m.layers[(size_t)(l - 1)].op_ar_sw_ffn_next == 0);
        }
        assert(count_op(b, "hc_project") == 2);

        auto pk = kit(b, { 1 }, {});
        pk->b.control_vector = 1;
        auto ps = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
        assert(ps.size() == 1 && ps[0]->step_fail.empty());
        assert(report_lint(lint_step(b, view(ps))) == 0);
        assert(count_issued(b, *ps[0], "hc_project") == 2);

        pk->b.control_vector = 0;
        auto ps0 = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
        assert(ps0.size() == 1 && ps0[0]->step_fail.empty());
        assert(count_issued(b, *ps0[0], "hc_project") == 0);
    }

    /* 2. CAST v3+ only (b_proj_on == 0, b_cast_on != 0), verifying both normal step() and
     *    2-lane TP2 trunk_overlap (T=1024) issue hc_cast_route + hc_cast_add and disable
     *    inter-layer sandwich fusions + FV-A3 elision. */
    {
        const int64_t n_routes = 2, n_experts = 2, max_slots = 256;
        std::vector<float>   cast_dir((size_t)(kLayers * n_experts * kEmbd), 0.1f);
        std::vector<float>   cast_router((size_t)((1 + n_routes) * kEmbd + 2 * n_routes), 0.1f);
        std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
        std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);

        RadControlVector cv{};
        cv.n_layers          = kLayers;
        cv.n_embd            = kEmbd;
        cv.cast_dir          = cast_dir.data();
        cv.cast_router       = cast_router.data();
        cv.cast_rmap         = cast_rmap.data();
        cv.cast_seq_route    = cast_seq.data();
        cv.cast_router_layer = 2;
        cv.cast_n_routes     = n_routes;
        cv.cast_n_experts    = n_experts;
        cv.cast_max_slots    = max_slots;
        cv.cast_first        = 2;
        cv.cast_last         = kLayers - 1;
        cv.cast_min_margin   = 0.05f;
        cv.cast_flags        = 1u;

        /* TP=1 decode + prefill */
        {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, 1);
            ctx.cvec = &cv;
            assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            const auto& m = museglimmer_ktq::g_model[0];
            assert(m.b_proj_on == 0 && m.b_cast_on != 0);
            assert(!m.fv_on && !m.fv_kv_only);
            for (int l = 1; l < kLayers; ++l) {
                assert(m.layers[(size_t)l].aq_attn.op_sw == 0);
                assert(m.layers[(size_t)(l - 1)].op_sw_ffn_next == 0);
                assert(m.layers[(size_t)(l - 1)].op_ar_sw_ffn_next == 0);
            }
            assert(count_op(b, "hc_cast_route") == 1);
            assert(count_op(b, "hc_cast_add") == kLayers - 2);

            auto pk = kit(b, { 1 }, {});
            pk->b.control_vector = 8;
            auto ps = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
            assert(ps.size() == 1 && ps[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(ps))) == 0);
            assert(count_issued(b, *ps[0], "hc_cast_route") == 1);
            assert(count_issued(b, *ps[0], "hc_cast_add") == kLayers - 2);

            pk->b.control_vector = 0;
            auto ps0 = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
            assert(ps0.size() == 1 && ps0[0]->step_fail.empty());
            assert(count_issued(b, *ps0[0], "hc_cast_route") == 0);
            assert(count_issued(b, *ps0[0], "hc_cast_add") == 0);
        }

        /* TP=2 prefill (T=1024): CAST disables 2-lane trunk_overlap to prevent cross-slice
         * seq_route[slot] write-before-read races, issuing single-pass hc_cast_route + hc_cast_add. */
        {
            fill_ktq_trunk(48);
            MetaKV mk2 = muse_meta();
            mk2.set("ktq.act.*", "a8g128");
            RadBuilder b2;
            RadBuildCtx ctx2 = build_ctx(0, 2);
            ctx2.max_tok = 1024;
            ctx2.tp_wire_lossy = 0;
            ctx2.cvec = &cv;
            assert(museglimmer_ktq::declare(&b2, mk2.meta(), &ctx2) == RAD_OK);
            assert(!museglimmer_ktq::g_model[0].overlap);
            auto pk2 = kit(b2, {}, { 1024 });
            pk2->b.control_vector = 8;
            auto ps2 = run_passes(b2, museglimmer_ktq::step, { pk2.get() }, 0, 2);
            assert(ps2.size() == 1 && ps2[0]->step_fail.empty());
            assert(report_lint(lint_step(b2, view(ps2))) == 0);
            assert(count_issued(b2, *ps2[0], "hc_cast_route") == 1);
            assert(count_issued(b2, *ps2[0], "hc_cast_add") == kLayers - 2);
        }
    }
    std::printf("  -> OK\n");
}

#ifdef RAD_OMNI_ONLY
void test_dflash2_draft_cvec_hooks() {
    std::printf("[TEST] DFlash-2 draft_cvec sel_h hooks, CEXT+THSS coexistence, Arm Z & zero-overhead absent...\n");
    fill_ktq_trunk(48);
    add_dflash2_i8_weights();
    MetaKV mk = with_dflash2(muse_meta());

    const int64_t n_routes = 4, n_experts = 3, max_slots = 256;
    const int64_t draft_layers = 2; /* matches with_dflash2() */
    std::vector<float>   cast_dir((size_t)(kLayers * n_experts * kEmbd), 0.1f);
    std::vector<float>   cast_router((size_t)((1 + n_routes) * kEmbd + 2 * n_routes), 0.1f);
    std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
    std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);

    /* 1. Absent draft_cvec (legacy CAST on trunk only): ZERO df_cast_on / df_proj_on buffers
     *    and ZERO hc_cast_add / hc_project ops in DFlash2! */
    {
        RadControlVector cv{};
        cv.n_layers          = kLayers;
        cv.n_embd            = kEmbd;
        cv.cast_dir          = cast_dir.data();
        cv.cast_router       = cast_router.data();
        cv.cast_rmap         = cast_rmap.data();
        cv.cast_seq_route    = cast_seq.data();
        cv.cast_router_layer = 2;
        cv.cast_n_routes     = n_routes;
        cv.cast_n_experts    = n_experts;
        cv.cast_max_slots    = max_slots;
        cv.cast_first        = 2;
        cv.cast_last         = kLayers - 1;
        cv.cast_min_margin   = 0.05f;
        cv.cast_flags        = 1u;

        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        ctx.cvec = &cv;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        const auto& m = museglimmer_ktq::g_model[0];
        assert(m.df2.b_draft_cast_on == 0);
        assert(m.df2.b_draft_proj_on == 0);
        assert(!m.df2.draft_cast_add_sel.steered());
        assert(!m.df2.draft_proj_add_sel.steered());
        assert(count_op(b, "hc_cast_add") == kLayers - 2);
        assert(count_op(b, "hc_project") == 0);
    }

    /* 2. CEXT trailer with BOTH SoftShield ("THSS") AND draft_cvec ("DFCV", CAST + manual slots),
     *    plus odd-layer memcpy alignment verification! */
    {
        std::vector<float>   df_cast_dir((size_t)(n_experts * kEmbd), 0.0f); /* Arm Z zero test! */
        std::vector<int32_t> df_cast_rmap((size_t)(n_routes * 3), 0);
        std::vector<float>   df_slot_dir((size_t)(64 * kEmbd), 0.0f);
        int64_t ss_rt[rad::arch::HC_SOFTSHIELD_TAP_RT_ELEMS] = {};
        uint8_t dummy_tap[64] = {};

        rad::arch::HcCvecExtTrailer ext{};
        ext.magic   = rad::arch::HC_CVEC_EXT_MAGIC;
        ext.version = 1u;
        ext.flags   = 3u; /* bit 0 = softshield, bit 1 = draft_cvec */
        ext.softshield.magic         = rad::arch::HC_SOFTSHIELD_TAP_MAGIC;
        ext.softshield.layer_idx     = 2;
        ext.softshield.max_rows      = 64;
        ext.softshield.d_model       = (int32_t) kEmbd;
        ext.softshield.n_embd        = kEmbd;
        ext.softshield.max_row_bytes = kEmbd * 4;
        ext.softshield.tap_dev       = dummy_tap;
        ext.softshield.rt            = ss_rt;
        ext.draft_cvec.magic          = rad::arch::HC_DRAFT_CVEC_MAGIC;
        ext.draft_cvec.flags          = 3u; /* CAST + manual */
        ext.draft_cvec.n_draft_layers = (int32_t) draft_layers;
        ext.draft_cvec.site_first     = (int32_t) draft_layers;
        ext.draft_cvec.site_last      = (int32_t) draft_layers;
        ext.draft_cvec.n_sites        = 1;
        ext.draft_cvec.n_routes       = (int32_t) n_routes;
        ext.draft_cvec.n_experts      = (int32_t) n_experts;
        ext.draft_cvec.n_slots        = 64;
        ext.draft_cvec.n_embd         = kEmbd;
        ext.draft_cvec.cast_dir       = df_cast_dir.data();
        ext.draft_cvec.cast_rmap      = df_cast_rmap.data();
        ext.draft_cvec.slot_dir       = df_slot_dir.data();
        for (int i = 0; i < rad::arch::HC_DRAFT_MAX_STEPS; ++i)
            ext.draft_cvec.pos_scale[i] = 1.0f;

        /* Verify odd n_layers (5) memcpy coexistence without UBSan alignment fault! */
        constexpr int64_t kOddLayers = 5;
        std::vector<float> scales_odd((size_t) kOddLayers + (sizeof(ext) + 3) / 4, 0.0f);
        std::memcpy(scales_odd.data() + (size_t) kOddLayers, &ext, sizeof(ext));
        RadControlVector cv_odd{};
        cv_odd.n_layers       = kOddLayers;
        cv_odd.n_embd         = kEmbd;
        cv_odd.scales         = scales_odd.data();
        cv_odd.cast_seq_route = cast_seq.data();
        cv_odd.cast_n_routes  = n_routes;
        cv_odd.cast_max_slots = (int64_t)((uint64_t) max_slots | (1ull << 63));
        rad::arch::HcSoftShieldTapDesc ss_out{};
        rad::arch::HcDraftCvecDesc     dc_out{};
        assert(rad::arch::hc_cast_read_softshield_tap(&cv_odd, &ss_out));
        assert(ss_out.layer_idx == 2 && ss_out.tap_dev == dummy_tap);
        assert(rad::arch::hc_read_draft_cvec(&cv_odd, &dc_out));
        assert(dc_out.magic == rad::arch::HC_DRAFT_CVEC_MAGIC && dc_out.n_slots == 64);

        /* Declare museglimmer_ktq with CEXT trailer (kLayers = 4) and run DFlash2 query pass! */
        std::vector<float> scales((size_t) kLayers + (sizeof(ext) + 3) / 4, 0.0f);
        std::memcpy(scales.data() + (size_t) kLayers, &ext, sizeof(ext));
        RadControlVector cv{};
        cv.n_layers          = kLayers;
        cv.n_embd            = kEmbd;
        cv.scales            = scales.data();
        cv.cast_dir          = cast_dir.data();
        cv.cast_router       = cast_router.data();
        cv.cast_rmap         = cast_rmap.data();
        cv.cast_seq_route    = cast_seq.data();
        cv.cast_router_layer = 2;
        cv.cast_n_routes     = n_routes;
        cv.cast_n_experts    = n_experts;
        cv.cast_max_slots    = (int64_t)((uint64_t) max_slots | (1ull << 63));
        cv.cast_first        = 2;
        cv.cast_last         = kLayers - 1;
        cv.cast_min_margin   = 0.05f;
        cv.cast_flags        = 1u;

        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 15;
        ctx.cvec = &cv;
        assert(museglimmer_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        const auto& m = museglimmer_ktq::g_model[0];
        assert(ss_rt[rad::arch::HC_SOFTSHIELD_TAP_RT_BOUND] == 1); /* SoftShield coexists! */
        assert(m.df2.b_draft_cast_on != 0);
        assert(m.df2.b_draft_proj_on != 0);
        assert(m.df2.draft_cast_add_sel.steered());
        assert(m.df2.draft_proj_add_sel.steered());
        /* Trunk has (kLayers - 2) hc_cast_add + DFlash2 sel_h adds 1 hc_cast_add + 1 hc_project! */
        assert(count_op(b, "hc_cast_add") == (kLayers - 2) + 1);
        assert(count_op(b, "hc_project") == 1);

        /* Run DFlash2 query pass (draft_pass = 1, 1 seq x 16 rows, n_out = 15 predicting rows). */
        auto run_df_query = [&](int32_t cvec_bits) {
            auto pk = kit(b, { 16 }, {});
            pk->b.draft_pass     = 1;
            pk->b.n_out          = 15;
            pk->b.control_vector = cvec_bits;
            std::vector<int32_t> oids(15);
            for (int i = 0; i < 15; ++i) oids[(size_t)i] = i + 1;
            pk->b.out_ids = oids.data();
            auto ps = run_passes(b, museglimmer_ktq::step, { pk.get() }, 0, 1);
            assert(ps.size() == 1 && ps[0]->step_fail.empty());
            assert(report_lint(lint_step(b, view(ps))) == 0);
            return ps;
        };

        /* Arm 0 (control_vector == 0): zero steering ops issued! */
        {
            auto ps = run_df_query(0);
            assert(count_issued(b, *ps[0], "hc_cast_add") == 0);
            assert(count_issued(b, *ps[0], "hc_project") == 0);
        }
        /* CAST only (control_vector == 8): 1 hc_cast_add on sel_h, 0 hc_project! */
        {
            auto ps = run_df_query(8);
            assert(count_issued(b, *ps[0], "hc_cast_add") == 1);
            assert(count_issued(b, *ps[0], "hc_project") == 0);
        }
        /* Manual pass 1 (control_vector == 1): 0 hc_cast_add, 1 hc_project on sel_h! */
        {
            auto ps = run_df_query(1);
            assert(count_issued(b, *ps[0], "hc_cast_add") == 0);
            assert(count_issued(b, *ps[0], "hc_project") == 1);
        }
        /* Composition (auto_uncensored: control_vector == 8 | 1): BOTH issued on sel_h! */
        {
            auto ps = run_df_query(8 | 1);
            assert(count_issued(b, *ps[0], "hc_cast_add") == 1);
            assert(count_issued(b, *ps[0], "hc_project") == 1);
        }
    }
    std::printf("  -> OK\n");
}
#endif /* RAD_OMNI_ONLY */

}  /* namespace */

int main() {
    std::printf("museglimmer_ktq_test (ABI %u):\n", RAD_ABI_VERSION);
    test_ktq_trunk_declares_and_steps();
    test_tp2_and_tp4_kv_replication();
    test_aq_and_mixed_i8_bf16();
    test_libr4d_museglimmer_fusions_tp1_tp2();
    test_hybrid_vocab_edges();
    test_vision_1_5_video_compression();
    test_dflash2_drafter();
    test_multi_instance_and_refusals();
    test_optimize_to_death_paths();
    test_control_vector_and_cast();
#ifdef RAD_OMNI_ONLY
    test_dflash2_draft_cvec_hooks();
#endif
    std::printf("ALL museglimmer_ktq_test CHECKS PASSED\n");
    return 0;
}
