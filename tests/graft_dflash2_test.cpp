/* graft_dflash2_test.cpp -- End-to-end CPU regression test for tools/rad-graft-dflash2.
 *
 * Directly guards the two Phase 2B live P0 fixes and the core grafting invariants:
 *   1. Vocab copy with non-zero flags (RAD_VOCAB_IGNORE_MERGES) passes section_file_off = 0 to
 *      vocab_serialize() and round-trips ignore_merges cleanly.
 *   2. Running against a real RADIANCE_HOME containing $HOME/quantizers/libquant.so succeeds
 *      without double-loading libquant (and quantizes dflash.* linears via --recipe).
 *   3. --strip-mtp removes all mtp.* weights and mtp.* metadata keys cleanly.
 *   4. --head u2 raw-copies base full-vocab RAD_U2 mtp.draft_head.weight to
 *      dflash.draft_head.weight byte-for-byte (zero double quantization), while --head shared
 *      omits dflash.draft_head.weight.
 *   5. output.weight is preserved byte-for-byte and post-seal declare lint passes at
 *      max_spec = 0, 3, 7, and 15.
 */
#include "rad_test.h"
#include "tiny_model.h"

#include "format/encoding.h"
#include "format/radfile.h"
#include "text/tokenizer.h"

#include <sys/stat.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

RadEncoding u2_head_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_U2, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F16, 1, 128);
    rad_enc_add_plane(&e, "zero", RAD_U8, 1, 128);
    return e;
}

std::string entry_bytes(const RadFile& f, const RadFileEntry& e) {
    std::string out;
    for (uint32_t k = 0; k < e.n_planes; ++k) {
        const RadFilePlane& p = f.plane(e, (int)k);
        out.append(reinterpret_cast<const char*>(f.data(p)), (size_t)p.bytes);
    }
    return out;
}

/* Write a tiny 2-sublayer ("M-") mistrallarge5 base .rad with RAD_VOCAB_IGNORE_MERGES vocab,
 * dummy mtp.* metadata/weights, and a full-vocab RAD_U2 mtp.draft_head.weight. */
bool write_base_rad(const std::string& path) {
    constexpr int64_t E = 128, FF = 256, V = 256, S = 3;
    constexpr int64_t H_GDP = 2, DK = 128, DV = 64, CONV = 4, NH = 3;
    RadWriter w;
    if (w.begin(path.c_str()) != RAD_OK) return false;
    w.set_arch("mistrallarge5");
    w.set_model_name("tiny-nemochonk-graft-test");
    w.set_quant("");
    w.set_created_by("graft_dflash2_test");

    w.meta_i("n_layers", 2);
    w.meta_i("n_embd", E);
    w.meta_i("n_head", 4);
    w.meta_i("n_head_kv", 1);
    w.meta_i("head_dim", 128);
    w.meta_i("n_ff", FF);
    w.meta_i("n_vocab", V);
    w.meta_i("n_ctx_train", 4096);
    w.meta_f("rms_eps", 1e-5);
    w.meta_f("rope_theta", 10000.0);

    w.meta_s("hybrid_layer_pattern", "M-");
    w.meta_s("layer_naming_convention", "megatron");
    w.meta_s("tied_embeddings", "0");
    w.meta_s("nope", "nope");
    w.meta_s("ffn_type", "squared_relu");
    w.meta_s("squared_relu_tanh_clamp_scale", "16");
    w.meta_s("unemb_logits_in_fp32", "1");
    w.meta_s("ssmax_scaling", "0");
    w.meta_s("lerope", "0");
    w.meta_s("dsa.sharing", "off off");
    w.meta_s("dsa.fp8_kv_cache", "1");
    w.meta_s("moe.expert_parallel", "1");
    w.meta_s("moe.route_every_n", "1");
    w.meta_s("moe.first_k_dense_replace", "0");
    w.meta_s("moe.num_experts", "4");
    w.meta_s("moe.num_experts_per_tok", "2");
    w.meta_s("moe.num_expert_groups", "1");
    w.meta_s("moe.num_expert_groups_per_tok", "1");
    w.meta_s("moe.routed_scale", "1.0");
    w.meta_s("moe.expert_hidden_dim", "128");
    w.meta_s("moe.num_shared_experts", "1");
    w.meta_s("moe.expert_latent_dim", "128");
    w.meta_s("moe.expert_latent_rms_norm", "1");
    w.meta_s("moe.shortcut_moe_pos1", "1");
    w.meta_s("moe.experts_fake_quant", "mxfp4");
    w.meta_s("moe.renorm_strategy", "NORMALIZED_SIGMOID");
    w.meta_s("moe.use_load_balancing_bias", "1");
    w.meta_s("moe.router_bias_space", "score");
    w.meta_s("gdp.n_qk_heads", std::to_string(H_GDP));
    w.meta_s("gdp.n_v_heads", std::to_string(H_GDP));
    w.meta_s("gdp.qk_head_dim", std::to_string(DK));
    w.meta_s("gdp.v_head_dim", std::to_string(DV));
    w.meta_s("gdp.conv_kernel_size", std::to_string(CONV));
    w.meta_s("gdp.output_gate", "mamba2");
    w.meta_s("gdp.decay.activation", "softplus");
    w.meta_s("gdp.num_householder", std::to_string(NH));
    w.meta_s("residual.wide_residual.num_residuals", std::to_string(S));
    w.meta_s("residual.wide_residual.wide_embedding", "0");
    w.meta_s("residual.wide_residual.write_init_scale", "0.01");
    w.meta_s("residual.wide_residual.retention.init", "0.999");
    w.meta_s("residual.wide_residual.retention.max_forget", "0.1");
    w.meta_s("mtp.n_layers", "1");
    w.meta_s("mtp.depth", "3");

    /* Vocab with RAD_VOCAB_IGNORE_MERGES set (non-zero section.h->flags = 1)! */
    VocabBuild vb;
    vb.kind = RAD_TOK_BPE;
    vb.ignore_merges = true;
    vb.tokens.resize((size_t)V);
    for (int64_t i = 0; i < V; ++i) vb.tokens[(size_t)i] = "t" + std::to_string(i);
    vb.bos = 0;
    vb.eos = 1;
    struct Sink : StringSink {
        RadWriter& writer;
        explicit Sink(RadWriter& ww) : writer(ww) {}
        rad_stroff intern(std::string_view s) override { return writer.intern_string(s); }
    } sink(w);
    std::vector<uint8_t> vblob;
    if (vocab_serialize(vb, sink, 0, vblob) != RAD_OK) return false;
    if (w.set_vocab_section(vblob.data(), vblob.size()) != RAD_OK) return false;

    /* Exact GDP dims from arch/mistrallarge5/rad_block_gdp.h:
     *   q_dim = H*DK, k_dim = H*NH*DK, v_dim = H*NH*DV, z_dim = H*DV
     *   conv_dim = q_dim + k_dim + v_dim = 256 + 768 + 384 = 1408
     *   in_dim   = conv_dim + z_dim = 1536
     *   ab_dim   = H * (1 + NH) = 8 */
    constexpr int64_t z_dim    = H_GDP * DV;                      /* 128 */
    constexpr int64_t conv_d   = H_GDP * (DK + NH * (DK + DV));   /* 1408 */
    constexpr int64_t in_d     = conv_d + z_dim;                  /* 1536 */
    constexpr int64_t ab_d     = H_GDP * (1 + NH);                /* 8 */

    struct WSpec {
        std::string name;
        RadEncoding enc;
        std::vector<int64_t> shape;
        int32_t layer;
        uint8_t fill;
    };
    const RadEncoding bf16 = rad_enc_plain(RAD_BF16);
    const RadEncoding f32  = rad_enc_plain(RAD_F32);
    const RadEncoding u2   = u2_head_enc();

    std::vector<WSpec> specs = {
        { "token_embd.weight",             bf16, { V, E },         -1, 0x11 },
        { "output.weight",                 bf16, { V, E },         -1, 0x2a },
        { "output_read.logit",             f32,  { S },            -1, 0x00 },
        { "output_norm.weight",            f32,  { E },            -1, 0x00 },
        /* Sublayer 0 (M: GDP) */
        { "blk.0.attn_read.logit",         f32,  { S },             0, 0x00 },
        { "blk.0.attn_read_norm.weight",   f32,  { E },             0, 0x00 },
        { "blk.0.attn_write.write_logit",  f32,  { S },             0, 0x00 },
        { "blk.0.attn_write.retention_logit", f32, { S },           0, 0x00 },
        { "blk.0.gdp_in.weight",           bf16, { in_d, E },       0, 0x01 },
        { "blk.0.gdp_ab.weight",           bf16, { ab_d, E },       0, 0x01 },
        { "blk.0.gdp_conv1d.weight",       bf16, { conv_d, CONV },  0, 0x01 },
        { "blk.0.gdp_a_log",               f32,  { H_GDP },         0, 0x00 },
        { "blk.0.gdp_dt.bias",             f32,  { H_GDP },         0, 0x00 },
        { "blk.0.gdp_norm.weight",         f32,  { z_dim },         0, 0x00 },
        { "blk.0.gdp_out.weight",          bf16, { E, z_dim },      0, 0x01 },
        /* Sublayer 1 (-: dense FFN) */
        { "blk.1.ffn_read.logit",          f32,  { S },             1, 0x00 },
        { "blk.1.ffn_read_norm.weight",    f32,  { E },             1, 0x00 },
        { "blk.1.ffn_write.write_logit",   f32,  { S },             1, 0x00 },
        { "blk.1.ffn_write.retention_logit", f32, { S },            1, 0x00 },
        { "blk.1.ffn_up.weight",           bf16, { FF, E },         1, 0x01 },
        { "blk.1.ffn_down.weight",         bf16, { E, FF },         1, 0x01 },
        /* MTP tensors (to be stripped by --strip-mtp; draft_head raw-copied by --head u2) */
        { "mtp.draft_head.weight",         u2,   { V, E },          2, 0x5c },
        { "mtp.dummy.weight",              bf16, { 16, E },         2, 0x77 },
    };

    std::vector<int64_t> ids;
    for (const WSpec& s : specs) {
        RadWriter::Weight rw{};
        rw.name = s.name;
        rw.enc = s.enc;
        rw.rank = (uint32_t)s.shape.size();
        for (size_t d = 0; d < s.shape.size(); ++d) rw.shape[d] = s.shape[d];
        rw.layer = s.layer;
        const int64_t idx = w.add_weight(rw);
        if (idx < 0) return false;
        ids.push_back(idx);
    }
    if (w.seal() != RAD_OK) return false;
    for (size_t i = 0; i < specs.size(); ++i) {
        for (int k = 0; k < specs[i].enc.n_planes; ++k) {
            const int64_t nb = w.plane_bytes(ids[i], k);
            std::vector<uint8_t> data((size_t)nb, (uint8_t)(specs[i].fill ^ (uint8_t)(k * 17)));
            if (w.write_plane(ids[i], k, 0, data.data(), nb) != RAD_OK) return false;
        }
    }
    return w.finish() == RAD_OK;
}

/* Write a tiny 1-layer causal tlwu DFlash2 safetensors checkpoint directory. */
bool write_draft_dir(const std::string& dir) {
    constexpr int64_t E = 128, FF = 256, V = 256, NH = 4, NKV = 1, HD = 32;
    constexpr int64_t SEL_RANK = 32, TAPS = 2, GRP = 16;
    constexpr int64_t N_TAPS = 2; /* target_layer_ids = [0, 2] (sublayer 0 mixer + final readout) */
    constexpr int64_t CD = 2 * TAPS * (E / GRP); /* 2 * 2 * 8 = 32 */
    if (mkdir(dir.c_str(), 0755) != 0) return false;

    const std::string cfg =
        "{\n"
        "  \"architectures\": [\"DFlash2DraftModel\"],\n"
        "  \"num_hidden_layers\": 1,\n"
        "  \"hidden_size\": 128,\n"
        "  \"intermediate_size\": 256,\n"
        "  \"num_attention_heads\": 4,\n"
        "  \"num_key_value_heads\": 1,\n"
        "  \"head_dim\": 32,\n"
        "  \"sliding_window\": 2048,\n"
        "  \"use_sliding_window\": true,\n"
        "  \"layer_types\": [\"sliding_attention\"],\n"
        "  \"is_causal\": true,\n"
        "  \"rms_norm_eps\": 1e-6,\n"
        "  \"rope_theta\": 10000.0,\n"
        "  \"dflash_config\": {\n"
        "    \"block_size\": 16,\n"
        "    \"mask_token_id\": 2,\n"
        "    \"conv_kernel_size\": 2,\n"
        "    \"conv_group_size\": 16,\n"
        "    \"selector_rank\": 32,\n"
        "    \"selector_top_k\": 32,\n"
        "    \"tap_mode\": \"readout\",\n"
        "    \"target_layer_ids\": [0, 2]\n"
        "  }\n"
        "}\n";
    if (!tiny::write_text(dir + "/config.json", cfg)) return false;

    tiny::Rng rng(42);
    auto mk = [&](std::string name, std::vector<int64_t> shape, float val = 0.05f) {
        return tiny::noise(std::move(name), std::move(shape), rng, 0.02f, val, "BF16");
    };
    std::vector<tiny::Tensor> ts = {
        mk("fc.weight",                                        { E, N_TAPS * E }),
        mk("hidden_norm.weight",                               { E }, 1.0f),
        mk("norm.weight",                                      { E }, 1.0f),
        mk("candidate_selector.hidden_projection.weight",      { SEL_RANK, E }),
        mk("candidate_selector.predecessor_codebook",          { V, SEL_RANK }),
        mk("candidate_selector.successor_codebook",            { V, SEL_RANK }),
        mk("layers.0.input_layernorm.weight",                  { E }, 1.0f),
        mk("layers.0.post_attention_layernorm.weight",         { E }, 1.0f),
        mk("layers.0.self_attn.q_norm.weight",                 { HD }, 1.0f),
        mk("layers.0.self_attn.k_norm.weight",                 { HD }, 1.0f),
        mk("layers.0.self_attn.q_proj.weight",                 { NH * HD, E }),
        mk("layers.0.self_attn.k_proj.weight",                 { NKV * HD, E }),
        mk("layers.0.self_attn.v_proj.weight",                 { NKV * HD, E }),
        mk("layers.0.self_attn.o_proj.weight",                 { E, NH * HD }),
        mk("layers.0.mlp.gate_proj.weight",                    { FF, E }),
        mk("layers.0.mlp.up_proj.weight",                      { FF, E }),
        mk("layers.0.mlp.down_proj.weight",                    { E, FF }),
        mk("layers.0.attention_conv.kernel_projection.weight", { CD, E }),
        mk("layers.0.attention_conv.base_kernel",              { 2, TAPS, E }),
        mk("layers.0.mlp_conv.kernel_projection.weight",       { CD, E }),
        mk("layers.0.mlp_conv.base_kernel",                    { 2, TAPS, E }),
    };
    return tiny::write_safetensors(dir + "/model.safetensors", ts);
}

}  /* namespace */

TEST(rad_graft_dflash2_vocab_flags_quantizers_and_head_modes) {
    tiny::TempDir dir("graft_df2");
    REQUIRE(dir.ok());
    const std::string base_rad   = dir / "base.rad";
    const std::string draft_dir  = dir / "draft";
    const std::string recipe     = dir / "graft.recipe";
    const std::string out_u2     = dir / "out_u2.rad";
    const std::string out_shared = dir / "out_shared.rad";

    REQUIRE(write_base_rad(base_rad));
    REQUIRE(write_draft_dir(draft_dir));
    REQUIRE(tiny::write_text(
        recipe,
        "dflash.fc.weight                rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_q.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_k.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_v.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_output.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.ffn_gate_up.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.ffn_down.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"));

    const std::vector<std::string> env = {
        "ROCR_VISIBLE_DEVICES=99",
        "OMP_WAIT_POLICY=passive",
        "OMP_NUM_THREADS=2",
        std::string("RADIANCE_HOME=") + RAD_E2E_HOME,
    };

    /* 1. Mode A (--head u2 --strip-mtp --recipe): exercises vocab_serialize(..., 0, ...) on a
     *    container with RAD_VOCAB_IGNORE_MERGES, plugin loading with $HOME/quantizers/libquant.so
     *    present (no duplicate libquant error!), and coupled post-seal lint (spechub + libref). */
    {
        std::string log;
        const char* mode_a_kernels =
#ifdef RAD_TEST_HAS_SPECHUB
            "spechub,libref";
#else
            "libref";
#endif
        const int rc = tiny::run(
            { RAD_GRAFT_DFLASH2_BIN, base_rad, "--draft", draft_dir, "--recipe", recipe,
              "--head", "u2", "--strip-mtp", "--kernels", mode_a_kernels, "-o", out_u2 },
            env, &log);
        if (rc != 0) std::fprintf(stderr, "rad-graft-dflash2 (--head u2) failed:\n%s\n", log.c_str());
        REQUIRE_EQ(rc, 0);
        CHECK(log.find("max_spec=0/3/7/15") != std::string::npos);

        RadFile base_f, out_f;
        REQUIRE_EQ(base_f.open(base_rad.c_str()), RAD_OK);
        REQUIRE_EQ(out_f.open(out_u2.c_str()), RAD_OK);

        /* Vocab round-trip preserved RAD_VOCAB_IGNORE_MERGES and exact token strings. */
        const VocabSection vs = out_f.vocab();
        REQUIRE(static_cast<bool>(vs));
        CHECK_EQ(vs.h->flags, (uint64_t)RAD_VOCAB_IGNORE_MERGES);
        VocabBuild vb;
        REQUIRE_EQ(vocab_deserialize(out_f.base(), out_f.size(), vs.h, vb), RAD_OK);
        CHECK(vb.ignore_merges);
        REQUIRE_EQ(vb.tokens.size(), (size_t)256);
        CHECK_EQ(vb.tokens[0], std::string("t0"));
        CHECK_EQ(vb.tokens[1], std::string("t1"));
        CHECK_EQ(vb.tokens[255], std::string("t255"));
        CHECK_EQ(vb.bos, 0);
        CHECK_EQ(vb.eos, 1);

        /* MTP weights & metadata stripped; DFlash2 metadata present. */
        CHECK(out_f.find("mtp.draft_head.weight") == nullptr);
        CHECK(out_f.find("mtp.dummy.weight") == nullptr);
        CHECK(out_f.get_s("mtp.n_layers", nullptr) == nullptr);
        CHECK(out_f.get_s("mtp.depth", nullptr) == nullptr);
        CHECK_EQ(std::string(out_f.get_s("draft.architectures", "")),
                 std::string("DFlash2DraftModel"));
        CHECK_EQ(std::string(out_f.get_s("draft.is_causal", "")), std::string("1"));

        /* output.weight byte-unchanged; dflash.draft_head.weight raw-copied from base U2 head;
         * dflash.fc.weight quantized via libquant.so recipe rule. */
        const RadFileEntry* b_out = base_f.find("output.weight");
        const RadFileEntry* o_out = out_f.find("output.weight");
        REQUIRE(b_out != nullptr && o_out != nullptr);
        CHECK_EQ(entry_bytes(base_f, *b_out), entry_bytes(out_f, *o_out));

        const RadFileEntry* b_mtp_dh = base_f.find("mtp.draft_head.weight");
        const RadFileEntry* o_df_dh  = out_f.find("dflash.draft_head.weight");
        REQUIRE(b_mtp_dh != nullptr && o_df_dh != nullptr);
        CHECK_EQ(out_f.encoding(*o_df_dh).plane[0].dtype, (uint32_t)RAD_U2);
        CHECK_EQ(entry_bytes(base_f, *b_mtp_dh), entry_bytes(out_f, *o_df_dh));

        const RadFileEntry* o_fc = out_f.find("dflash.fc.weight");
        REQUIRE(o_fc != nullptr);
        CHECK_EQ(out_f.encoding(*o_fc).plane[0].dtype, (uint32_t)RAD_I8);
    }

    /* 2. Mode B (--head shared --strip-mtp --recipe): omits dflash.draft_head.weight cleanly
     *    and runs uncoupled post-seal lint when spechub is not in --kernels. */
    {
        std::string log;
        const int rc = tiny::run(
            { RAD_GRAFT_DFLASH2_BIN, base_rad, "--draft", draft_dir, "--recipe", recipe,
              "--head", "shared", "--strip-mtp", "--kernels", "libref", "-o", out_shared },
            env, &log);
        if (rc != 0) std::fprintf(stderr, "rad-graft-dflash2 (--head shared) failed:\n%s\n", log.c_str());
        REQUIRE_EQ(rc, 0);

        RadFile out_f;
        REQUIRE_EQ(out_f.open(out_shared.c_str()), RAD_OK);
        CHECK(out_f.find("dflash.draft_head.weight") == nullptr);
        CHECK(out_f.find("mtp.draft_head.weight") == nullptr);
        CHECK(out_f.find("dflash.fc.weight") != nullptr);
        /* Omitting --tap-mode preserves the drafter config.json's tap_mode ("readout"). */
        CHECK_EQ(std::string(out_f.get_s("draft.dflash_config.tap_mode", "")),
                 std::string("readout"));
    }
}

namespace {

/* Write a tiny 2-layer BF16 qwen4exp base .rad (layer 0 GDN, layer 1 gated full attention)
 * with a full-vocab RAD_U2 mtp.draft_head.weight for --tap-mode hc_mean round-trip testing. */
bool write_qwen4exp_base_rad(const std::string& path) {
    constexpr int64_t E = 128, HC = 4, HN = HC * E, LR = 64, V = 256;
    constexpr int64_t NH = 4, NKV = 1, HD = 64, NFF = 128, NEXP = 2;
    constexpr int64_t GDN_NK = 2, GDN_NV = 4, GDN_DK = 32, GDN_DV = 32, GDN_CONV = 4;
    constexpr int64_t QKV_D = GDN_NK * GDN_DK * 2 + GDN_NV * GDN_DV; /* 256 */
    constexpr int64_t V_D   = GDN_NV * GDN_DV;                       /* 128 */
    constexpr int64_t AB_D  = GDN_NV * 2;                            /* 8 */

    RadWriter w;
    if (w.begin(path.c_str()) != RAD_OK) return false;
    w.set_arch("qwen4exp");
    w.set_model_name("tiny-qwen4exp-hcmean-graft-test");
    w.set_quant("");
    w.set_created_by("graft_dflash2_test");

    w.meta_i("n_layers", 2);
    w.meta_i("n_embd", E);
    w.meta_i("n_head", NH);
    w.meta_i("n_head_kv", NKV);
    w.meta_i("head_dim", HD);
    w.meta_i("n_ff", NFF);
    w.meta_i("n_vocab", V);
    w.meta_i("n_ctx_train", 4096);
    w.meta_f("rms_eps", 1e-6);
    w.meta_f("rope_theta", 10000.0);

    w.meta_s("full_attention_interval", "2");
    w.meta_s("hc_count", std::to_string(HC));
    w.meta_s("hc_lowrank", std::to_string(LR));
    w.meta_s("hidden_act", "silu");
    w.meta_s("layer_types", "linear_attention full_attention");
    w.meta_s("linear_conv_kernel_dim", std::to_string(GDN_CONV));
    w.meta_s("linear_key_head_dim", std::to_string(GDN_DK));
    w.meta_s("linear_num_key_heads", std::to_string(GDN_NK));
    w.meta_s("linear_num_value_heads", std::to_string(GDN_NV));
    w.meta_s("linear_value_head_dim", std::to_string(GDN_DV));
    w.meta_s("moe_intermediate_size", std::to_string(NFF));
    w.meta_s("mtp_num_hidden_layers", "1");
    w.meta_s("num_experts", std::to_string(NEXP));
    w.meta_s("num_experts_per_tok", "1");
    w.meta_s("output_gate_type", "sigmoid");
    w.meta_s("partial_rotary_factor", "0.25");
    w.meta_s("rope_parameters.partial_rotary_factor", "0.25");
    w.meta_s("shared_expert_intermediate_size", std::to_string(NFF));

    struct WSpec {
        std::string name;
        RadEncoding enc;
        std::vector<int64_t> shape;
        int32_t layer;
        uint8_t fill;
    };
    const RadEncoding bf16 = rad_enc_plain(RAD_BF16);
    const RadEncoding f32  = rad_enc_plain(RAD_F32);
    const RadEncoding u2   = u2_head_enc();

    std::vector<WSpec> specs = {
        { "token_embd.weight",          bf16, { V, E },    -1, 0x11 },
        { "output.weight",              bf16, { V, E },    -1, 0x3b },
        { "output_hc_norm.weight",      bf16, { HN },      -1, 0x01 },
        { "output_hc_down.weight",      bf16, { LR, HN },  -1, 0x01 },
        { "output_hc_up.weight",        bf16, { HN, LR },  -1, 0x01 },
        /* Layer 0: GDN + MoE */
        { "blk.0.attn_hc_norm.weight",    bf16, { HN },            0, 0x01 },
        { "blk.0.attn_hc_down.weight",    bf16, { LR, HN },        0, 0x01 },
        { "blk.0.attn_hc_up.weight",      bf16, { HN, LR },        0, 0x01 },
        { "blk.0.attn_hc_inject.weight",  bf16, { HC, HN },        0, 0x01 },
        { "blk.0.ssm_inz.weight",         bf16, { QKV_D + V_D, E }, 0, 0x01 },
        { "blk.0.ssm_in_ba.weight",       bf16, { AB_D, E },       0, 0x01 },
        { "blk.0.ssm_conv1d.weight",      bf16, { QKV_D, GDN_CONV }, 0, 0x01 },
        { "blk.0.ssm_a_log",              f32,  { GDN_NV },        0, 0x00 },
        { "blk.0.ssm_dt.bias",            bf16, { GDN_NV },        0, 0x01 },
        { "blk.0.ssm_norm.weight",        bf16, { GDN_DV },        0, 0x01 },
        { "blk.0.ssm_out.weight",         bf16, { E, V_D },        0, 0x01 },
        { "blk.0.ffn_hc_norm.weight",     bf16, { HN },            0, 0x01 },
        { "blk.0.ffn_hc_down.weight",     bf16, { LR, HN },        0, 0x01 },
        { "blk.0.ffn_hc_up.weight",       bf16, { HN, LR },        0, 0x01 },
        { "blk.0.ffn_hc_inject.weight",   bf16, { HC, HN },        0, 0x01 },
        { "blk.0.ffn_gate_inp.weight",    bf16, { NEXP, E },       0, 0x01 },
        { "blk.0.ffn_gate_up_exps.0.weight", bf16, { 2 * NFF, E }, 0, 0x01 },
        { "blk.0.ffn_down_exps.0.weight",    bf16, { E, NFF },     0, 0x01 },
        { "blk.0.ffn_gate_up_exps.1.weight", bf16, { 2 * NFF, E }, 0, 0x01 },
        { "blk.0.ffn_down_exps.1.weight",    bf16, { E, NFF },     0, 0x01 },
        { "blk.0.ffn_gate_up_shexp.weight",  bf16, { 2 * NFF, E }, 0, 0x01 },
        { "blk.0.ffn_down_shexp.weight",     bf16, { E, NFF },     0, 0x01 },
        { "blk.0.ffn_gate_inp_shexp.weight", bf16, { 1, E },       0, 0x01 },
        /* Layer 1: Gated full attention + MoE */
        { "blk.1.attn_hc_norm.weight",    bf16, { HN },            1, 0x01 },
        { "blk.1.attn_hc_down.weight",    bf16, { LR, HN },        1, 0x01 },
        { "blk.1.attn_hc_up.weight",      bf16, { HN, LR },        1, 0x01 },
        { "blk.1.attn_hc_inject.weight",  bf16, { HC, HN },        1, 0x01 },
        { "blk.1.attn_qg.weight",         bf16, { 2 * NH * HD, E }, 1, 0x01 },
        { "blk.1.attn_k.weight",          bf16, { NKV * HD, E },   1, 0x01 },
        { "blk.1.attn_v.weight",          bf16, { NKV * HD, E },   1, 0x01 },
        { "blk.1.attn_q_norm.weight",     bf16, { HD },            1, 0x01 },
        { "blk.1.attn_k_norm.weight",     bf16, { HD },            1, 0x01 },
        { "blk.1.attn_output.weight",     bf16, { E, NH * HD },    1, 0x01 },
        { "blk.1.ffn_hc_norm.weight",     bf16, { HN },            1, 0x01 },
        { "blk.1.ffn_hc_down.weight",     bf16, { LR, HN },        1, 0x01 },
        { "blk.1.ffn_hc_up.weight",       bf16, { HN, LR },        1, 0x01 },
        { "blk.1.ffn_hc_inject.weight",   bf16, { HC, HN },        1, 0x01 },
        { "blk.1.ffn_gate_inp.weight",    bf16, { NEXP, E },       1, 0x01 },
        { "blk.1.ffn_gate_up_exps.0.weight", bf16, { 2 * NFF, E }, 1, 0x01 },
        { "blk.1.ffn_down_exps.0.weight",    bf16, { E, NFF },     1, 0x01 },
        { "blk.1.ffn_gate_up_exps.1.weight", bf16, { 2 * NFF, E }, 1, 0x01 },
        { "blk.1.ffn_down_exps.1.weight",    bf16, { E, NFF },     1, 0x01 },
        { "blk.1.ffn_gate_up_shexp.weight",  bf16, { 2 * NFF, E }, 1, 0x01 },
        { "blk.1.ffn_down_shexp.weight",     bf16, { E, NFF },     1, 0x01 },
        { "blk.1.ffn_gate_inp_shexp.weight", bf16, { 1, E },       1, 0x01 },
        /* MTP head (stripped by --strip-mtp; draft_head raw-copied by --head auto) */
        { "mtp.draft_head.weight",        u2,   { V, E },          2, 0x6d },
    };

    std::vector<int64_t> ids;
    for (const WSpec& s : specs) {
        RadWriter::Weight rw{};
        rw.name = s.name;
        rw.enc = s.enc;
        rw.rank = (uint32_t)s.shape.size();
        for (size_t d = 0; d < s.shape.size(); ++d) rw.shape[d] = s.shape[d];
        rw.layer = s.layer;
        const int64_t idx = w.add_weight(rw);
        if (idx < 0) return false;
        ids.push_back(idx);
    }
    if (w.seal() != RAD_OK) return false;
    for (size_t i = 0; i < specs.size(); ++i) {
        for (int k = 0; k < specs[i].enc.n_planes; ++k) {
            const int64_t nb = w.plane_bytes(ids[i], k);
            std::vector<uint8_t> data((size_t)nb, (uint8_t)(specs[i].fill ^ (uint8_t)(k * 13)));
            if (w.write_plane(ids[i], k, 0, data.data(), nb) != RAD_OK) return false;
        }
    }
    return w.finish() == RAD_OK;
}

bool write_qwen4exp_draft_dir(const std::string& dir, const char* tap_mode_json,
                              const char* target_ids_json, int64_t n_taps) {
    constexpr int64_t E = 128, FF = 256, V = 256, NH = 4, NKV = 1, HD = 32;
    constexpr int64_t SEL_RANK = 32, TAPS = 2, GRP = 16;
    constexpr int64_t CD = 2 * TAPS * (E / GRP);
    if (mkdir(dir.c_str(), 0755) != 0) return false;

    std::string cfg =
        "{\n"
        "  \"architectures\": [\"DFlash2DraftModel\"],\n"
        "  \"num_hidden_layers\": 1,\n"
        "  \"hidden_size\": 128,\n"
        "  \"intermediate_size\": 256,\n"
        "  \"num_attention_heads\": 4,\n"
        "  \"num_key_value_heads\": 1,\n"
        "  \"head_dim\": 32,\n"
        "  \"sliding_window\": 2048,\n"
        "  \"use_sliding_window\": true,\n"
        "  \"layer_types\": [\"sliding_attention\"],\n"
        "  \"is_causal\": false,\n"
        "  \"rms_norm_eps\": 1e-6,\n"
        "  \"rope_theta\": 10000.0,\n"
        "  \"dflash_config\": {\n"
        "    \"block_size\": 8,\n"
        "    \"mask_token_id\": 2,\n"
        "    \"conv_kernel_size\": 2,\n"
        "    \"conv_group_size\": 16,\n"
        "    \"selector_rank\": 32,\n"
        "    \"selector_top_k\": 16,\n";
    if (tap_mode_json && *tap_mode_json) {
        cfg += "    \"tap_mode\": \"";
        cfg += tap_mode_json;
        cfg += "\",\n";
    }
    cfg += "    \"target_layer_ids\": ";
    cfg += target_ids_json;
    cfg += "\n  }\n}\n";
    if (!tiny::write_text(dir + "/config.json", cfg)) return false;

    tiny::Rng rng(77);
    auto mk = [&](std::string name, std::vector<int64_t> shape, float val = 0.05f) {
        return tiny::noise(std::move(name), std::move(shape), rng, 0.02f, val, "BF16");
    };
    std::vector<tiny::Tensor> ts = {
        mk("fc.weight",                                        { E, n_taps * E }),
        mk("hidden_norm.weight",                               { E }, 1.0f),
        mk("norm.weight",                                      { E }, 1.0f),
        mk("candidate_selector.hidden_projection.weight",      { SEL_RANK, E }),
        mk("candidate_selector.predecessor_codebook",          { V, SEL_RANK }),
        mk("candidate_selector.successor_codebook",            { V, SEL_RANK }),
        mk("layers.0.input_layernorm.weight",                  { E }, 1.0f),
        mk("layers.0.post_attention_layernorm.weight",         { E }, 1.0f),
        mk("layers.0.self_attn.q_norm.weight",                 { HD }, 1.0f),
        mk("layers.0.self_attn.k_norm.weight",                 { HD }, 1.0f),
        mk("layers.0.self_attn.q_proj.weight",                 { NH * HD, E }),
        mk("layers.0.self_attn.k_proj.weight",                 { NKV * HD, E }),
        mk("layers.0.self_attn.v_proj.weight",                 { NKV * HD, E }),
        mk("layers.0.self_attn.o_proj.weight",                 { E, NH * HD }),
        mk("layers.0.mlp.gate_proj.weight",                    { FF, E }),
        mk("layers.0.mlp.up_proj.weight",                      { FF, E }),
        mk("layers.0.mlp.down_proj.weight",                    { E, FF }),
        mk("layers.0.attention_conv.kernel_projection.weight", { CD, E }),
        mk("layers.0.attention_conv.base_kernel",              { 2, TAPS, E }),
        mk("layers.0.mlp_conv.kernel_projection.weight",       { CD, E }),
        mk("layers.0.mlp_conv.base_kernel",                    { 2, TAPS, E }),
    };
    return tiny::write_safetensors(dir + "/model.safetensors", ts);
}

int count_meta_key(const RadFile& f, const char* key) {
    int n = 0;
    for (int64_t i = 0; i < f.meta_count(); ++i)
        if (std::strcmp(f.str(f.meta_at(i).key), key) == 0) ++n;
    return n;
}

}  /* namespace */

TEST(rad_graft_dflash2_qwen4exp_tap_mode_hc_mean) {
    tiny::TempDir dir("graft_qfn_hcmean");
    REQUIRE(dir.ok());
    const std::string base_rad      = dir / "qwen4exp_base.rad";
    const std::string draft_unset   = dir / "draft_unset";
    const std::string draft_a_xx    = dir / "draft_a_xx";
    const std::string out_hcmean    = dir / "out_hcmean.rad";
    const std::string out_default   = dir / "out_default.rad";
    const std::string out_override  = dir / "out_override.rad";
    const std::string out_bad       = dir / "out_bad.rad";
    const std::string recipe        = dir / "qfn.recipe";

    REQUIRE(write_qwen4exp_base_rad(base_rad));
    /* draft_unset: no tap_mode in config.json (like incoai/Qwen3.8-Flash-Next-DFlash2); taps [0]. */
    REQUIRE(write_qwen4exp_draft_dir(draft_unset, nullptr, "[0]", 1));
    /* draft_a_xx: config.json sets tap_mode="a_x.x" with final-layer tap [0, 1] -> only valid once
     * overridden via --tap-mode hc_mean (proving no duplicate/shadowed tap_mode key!). */
    REQUIRE(write_qwen4exp_draft_dir(draft_a_xx, "a_x.x", "[0, 1]", 2));
    REQUIRE(tiny::write_text(
        recipe,
        "dflash.draft_head.weight        rtn codes=u2 zero=u8 group=128 scale=f16 rule=search\n"
        "dflash.fc.weight                rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_q.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_k.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_v.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.attn_output.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.ffn_gate_up.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"
        "dflash.blk.*.ffn_down.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n"));

    const std::vector<std::string> env = {
        "ROCR_VISIBLE_DEVICES=99",
        "OMP_WAIT_POLICY=passive",
        "OMP_NUM_THREADS=2",
        std::string("RADIANCE_HOME=") + RAD_E2E_HOME,
    };

    /* 1. --tap-mode hc_mean writes draft.dflash_config.tap_mode=hc_mean cleanly & passes lint. */
    {
        std::string log;
        const int rc = tiny::run(
            { RAD_GRAFT_DFLASH2_BIN, base_rad, "--draft", draft_unset, "--recipe", recipe,
              "--tap-mode", "hc_mean", "--head", "auto", "--strip-mtp",
              "--kernels", "libref", "-o", out_hcmean },
            env, &log);
        if (rc != 0) std::fprintf(stderr, "rad-graft-dflash2 (hc_mean) failed:\n%s\n", log.c_str());
        REQUIRE_EQ(rc, 0);

        RadFile out_f;
        REQUIRE_EQ(out_f.open(out_hcmean.c_str()), RAD_OK);
        CHECK_EQ(count_meta_key(out_f, "draft.dflash_config.tap_mode"), 1);
        CHECK_EQ(std::string(out_f.get_s("draft.dflash_config.tap_mode", "")),
                 std::string("hc_mean"));
        CHECK(out_f.find("dflash.draft_head.weight") != nullptr);
        CHECK(out_f.find("mtp.draft_head.weight") == nullptr);
    }

    /* 2. Omitting --tap-mode leaves draft.dflash_config.tap_mode unset when absent in config.json. */
    {
        std::string log;
        const int rc = tiny::run(
            { RAD_GRAFT_DFLASH2_BIN, base_rad, "--draft", draft_unset, "--recipe", recipe,
              "--head", "shared", "--strip-mtp", "--kernels", "libref", "-o", out_default },
            env, &log);
        if (rc != 0) std::fprintf(stderr, "rad-graft-dflash2 (default) failed:\n%s\n", log.c_str());
        REQUIRE_EQ(rc, 0);

        RadFile out_f;
        REQUIRE_EQ(out_f.open(out_default.c_str()), RAD_OK);
        CHECK_EQ(count_meta_key(out_f, "draft.dflash_config.tap_mode"), 0);
        CHECK(out_f.get_s("draft.dflash_config.tap_mode", nullptr) == nullptr);
    }

    /* 3. --tap-mode hc_mean cleanly overrides an existing config.json tap_mode without duplicates
     *    (and enables final-layer tap id 1 on the 2-layer model). */
    {
        std::string log;
        const int rc = tiny::run(
            { RAD_GRAFT_DFLASH2_BIN, base_rad, "--draft", draft_a_xx, "--recipe", recipe,
              "--tap-mode", "hc_mean", "--head", "shared", "--strip-mtp",
              "--kernels", "libref", "-o", out_override },
            env, &log);
        if (rc != 0) std::fprintf(stderr, "rad-graft-dflash2 (override) failed:\n%s\n", log.c_str());
        REQUIRE_EQ(rc, 0);

        RadFile out_f;
        REQUIRE_EQ(out_f.open(out_override.c_str()), RAD_OK);
        CHECK_EQ(count_meta_key(out_f, "draft.dflash_config.tap_mode"), 1);
        CHECK_EQ(std::string(out_f.get_s("draft.dflash_config.tap_mode", "")),
                 std::string("hc_mean"));
    }

    /* 4. Unknown --tap-mode fails closed during declare/lint and publishes no output file. */
    {
        std::string log;
        const int rc = tiny::run(
            { RAD_GRAFT_DFLASH2_BIN, base_rad, "--draft", draft_unset, "--recipe", recipe,
              "--tap-mode", "bogus", "--head", "shared", "--strip-mtp",
              "--kernels", "libref", "-o", out_bad },
            env, &log);
        CHECK(rc != 0);
        struct stat st{};
        CHECK(::lstat(out_bad.c_str(), &st) != 0);
    }
}

RAD_TEST_MAIN()
