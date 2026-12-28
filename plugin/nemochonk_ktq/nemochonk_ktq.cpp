// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), modified for KTQ-v1 + MXFP4 + libr4d_nemochonk.
// Modified by Radiance Omni: wired Omni HATS/CAST v3+ (HcProject/HcCastRoute/HcCastAdd) on the 3-stream wide residual.
/* nemochonk_ktq.cpp: Mistral Large 5 (NemoChonk-Nano-95B-A7B-Preview) KTQ architecture plugin.
 *
 * Schedule:
 *   `hybrid_layer_pattern` has one character per sublayer (72 total): `M` (GDP linear attention),
 *   `*` (sparse attention, SDSA), `-` (dense FFN), and `E` (shortcut MoE). Each block pairs one
 *   mixer with the immediately following FFN symbol, if present (40 blocks: 4 M-, 8 M, 8 *E,
 *   20 ME). Mixer tensors use the mixer sublayer index, dense FFN tensors use the `-` index, and
 *   shortcut MoE tensors use their mixer's index.
 *
 * Wide residual:
 *   Three streams live in one [T, 3 * 3072] buffer (rad_block_wide_resid.h). The embedding enters
 *   every stream. Each block runs:
 *     M / *   x = norm(read(S)) -> mixer -> write(S)
 *     M-      then x = norm(read(S)) -> dense FFN -> write(S)
 *     ME / *E x_mix = norm(read(S)), x_route = norm(shortcut_read(S)) from block input;
 *             mixer -> write(S); x_ffn = norm(read(S));
 *             U = routed(x_route) + shared(x_ffn) -> write(S)
 *   The final readout, model norm, and untied head emit F32 logits from BF16 operands.
 *
 * Blocks and towers:
 *   - GDP linear attention: rad_block_gdp.h (GdpQ) with anchor-form speculative decode support.
 *   - Sparse attention: rad_block_sdsa.h (Sdsa) with BF16 or FP8 core KV cache.
 *   - Shortcut latent MoE and dense FFN: rad_block_latent_moe_ktq.h (NemoChonkMoe, NemoChonkDense).
 *   - Serial and coupled MTP draft head: rad_block_ml5_mtp.h (Ml5Mtp) at layer index n_sub (72).
 *   - Pixtral BF16 vision tower: rad_block_vision.h (PixtralNative, ImageRows).
 *
 * Metadata contract:
 *   Reads standard HF fields from RadModelMeta plus flattened params.json keys
 *   (`hybrid_layer_pattern`, `gdp.*`, `dsa.*`, `moe.*`, `residual.wide_residual.*`, `ffn_type`,
 *   `squared_relu_tanh_clamp_scale`, `tied_embeddings`, `softmax_tanh_gating`, `mtp.*`,
 *   `vision_encoder.*`). Refuses unsupported variant keys explicitly in read_shape(). */
#include <arch/rad_linear.h>
#include <arch/rad_block_hc.h>
#include "rad_block_dflash2_ktq.h"

#include "rad_block_wide_resid.h"
#include "rad_block_gdp.h"
#include "rad_block_sdsa.h"
#include "rad_block_latent_moe_ktq.h"
#include "chat.h"
#include "rad_block_vision.h"
#include "rad_block_ml5_mtp.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace nemochonk_ktq {
using namespace rad::arch;
using mistrallarge5::ImageRows;
using mistrallarge5::PixtralNative;
inline const RadChatFormat* chat_format(const RadModelMeta* m) { return mistrallarge5::chat_format(m); }

/* The release's MTP depth (params.json mtp.n_layers = 1): its one layer, mtp_layers.0, owns weight
 * group and layer index n_sub; anything grouped after the trunk starts past it. */
constexpr int kMtpLayers = 1;

/* One block of the schedule: its mixer, its FFN, and the sublayer indices the checkpoint uses. */
struct Block {
    char mixer = 'M';   /* 'M' GDP, '*' SDSA */
    char ffn = 0;       /* 0 none, '-' dense, 'E' shortcut MoE */
    int  mix = 0;       /* the mixer's sublayer index: its tensors, its KV binding */
    int  ffn_at = -1;   /* the sublayer whose index names the FFN's tensors */
};

/* The released geometry this graph is written for; a checkpoint that differs is refused by name. */
struct Shape {
    int64_t n_embd = 0, n_sub = 0, ff_dense = 0;
    double  clamp = 0.0;
    std::string pattern;
    std::vector<Block> blocks;
    WideResid::Config wr{};
    GdpQ::Config      gdp{};          /* the checkpoint's heads (n_head = n_head_all); a rank splits */
    NemoChonkFfnShape moe{};          /* the routed and shared geometry (dense_ff = the `-` width) */
    int n_gdp = 0, n_sdsa = 0, n_dense = 0, n_moe = 0;
    int n_mtp = 0;                    /* mtp.n_layers: 1 when the checkpoint carries the head */
};

static const char* gets(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, ""); }
static bool has(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, nullptr); }
static bool is(const RadModelMeta* m, const char* k, const char* v) {
    return !std::strcmp(gets(m, k), v);
}
/* Check whether metadata carries any flattened dotted child under `k.`. */
static bool has_child(const RadModelMeta* m, const char* k) {
    const size_t n = std::strlen(k);
    for (int i = 0; i < m->n_kv; ++i) {
        const char* key = m->kv_key[i];
        if (key && !std::strncmp(key, k, n) && key[n] == '.') return true;
    }
    return false;
}
/* A flag or optional setting that must be off: absent (JSON null), empty, 0 or false, and not an
 * object with any child set (an object-valued setting such as yarn is on whatever it holds). */
static bool off(const RadModelMeta* m, const char* k) {
    if (has_child(m, k)) return false;
    const char* v = rad_meta_gets(m, k, nullptr);
    return !v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "false") ||
           !std::strcmp(v, "False") || !std::strcmp(v, "None") || !std::strcmp(v, "null");
}

/* The pattern into blocks (vLLM's layer_pattern.py:19-52): a mixer opens a block, an FFN symbol
 * attaches to the mixer right before it. */
static bool parse_pattern(const std::string& p, std::vector<Block>& out) {
    out.clear();
    for (size_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        if (c == 'M' || c == '*') {
            Block bl;
            bl.mixer = c;
            bl.mix = (int)i;
            out.push_back(bl);
        } else if (c == '-' || c == 'E') {
            if (out.empty() || out.back().ffn || out.back().mix != (int)i - 1) return false;
            out.back().ffn = c;
            /* The MoE's tensors are stored under the mixer's index (moe.shortcut_moe_pos1). */
            out.back().ffn_at = c == 'E' ? out.back().mix : (int)i;
        } else {
            return false;
        }
    }
    return !out.empty();
}

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.pattern = gets(meta, "hybrid_layer_pattern");
    s.n_sub = (int64_t)s.pattern.size();
    const bool pattern_ok = parse_pattern(s.pattern, s.blocks);
    for (const Block& bl : s.blocks) {
        s.n_gdp += bl.mixer == 'M';
        s.n_sdsa += bl.mixer == '*';
        s.n_dense += bl.ffn == '-';
        s.n_moe += bl.ffn == 'E';
    }
    s.ff_dense = meta->n_ff;
    s.clamp = rad_meta_getf(meta, "squared_relu_tanh_clamp_scale", 0.0);

    s.n_mtp = (int)rad_meta_geti(meta, "mtp.n_layers", 0);
    s.wr.streams = rad_meta_geti(meta, "residual.wide_residual.num_residuals", 0);
    s.wr.max_forget = rad_meta_getf(meta, "residual.wide_residual.retention.max_forget", -1.0);

    s.gdp.n_head_all = rad_meta_geti(meta, "gdp.n_qk_heads", 0);
    s.gdp.n_head = s.gdp.n_head_all;
    s.gdp.head_k = rad_meta_geti(meta, "gdp.qk_head_dim", 0);
    s.gdp.head_v = rad_meta_geti(meta, "gdp.v_head_dim", 0);
    s.gdp.conv_width = rad_meta_geti(meta, "gdp.conv_kernel_size", 0);
    s.gdp.householder = rad_meta_geti(meta, "gdp.num_householder", 0);
    s.gdp.norm_eps = meta->rms_eps;

    s.moe.embd = s.n_embd;
    s.moe.dense_ff = s.ff_dense;
    s.moe.experts = rad_meta_geti(meta, "moe.num_experts", 0);
    s.moe.top_k = rad_meta_geti(meta, "moe.num_experts_per_tok", 0);
    s.moe.latent = rad_meta_geti(meta, "moe.expert_latent_dim", 0);
    s.moe.expert_ff = rad_meta_geti(meta, "moe.expert_hidden_dim", 0);
    s.moe.shared_ff = s.moe.expert_ff * rad_meta_geti(meta, "moe.num_shared_experts", 0);
    s.moe.route_scale = rad_meta_getf(meta, "moe.routed_scale", 0.0);
    s.moe.clamp = s.clamp;
    s.moe.eps = meta->rms_eps;

    /* dsa.sharing: one entry per sublayer, `full` at every `*` sublayer (each SDSA layer owns
     * its own indexer) and `off` elsewhere; an absent key means the same. */
    bool sharing_ok = true;
    {
        int64_t i = 0;
        for_each_token(gets(meta, "dsa.sharing"), [&](const char* t, size_t n) {
            const bool star = i < s.n_sub && s.pattern[(size_t)i] == '*';
            sharing_ok = sharing_ok && token_is(t, n, star ? "full" : "off");
            ++i;
            return true;
        });
        sharing_ok = sharing_ok && (i == 0 || i == s.n_sub);
    }
    /* The variant keys Flash differs from Nano by. Nano serves a null decay lower bound and a
     * score-space router bias; a value for either is a different model, and its math is not
     * written here, so it is refused by name. */
    if (s.n_gdp && has(meta, "gdp.decay.lower_bound")) {
        fprintf(stderr, "radiance: mistrallarge5: gdp.decay.lower_bound is %s; this plugin serves "
                        "null (NemoChonk-Nano), a bounded decay is not written yet\n",
                gets(meta, "gdp.decay.lower_bound"));
        return RAD_E_UNSUPPORTED;
    }
    if (s.n_moe && has(meta, "moe.router_bias_space") &&
        !is(meta, "moe.router_bias_space", "score")) {
        fprintf(stderr, "radiance: mistrallarge5: moe.router_bias_space is %s; this plugin serves "
                        "score (NemoChonk-Nano), a logit-space router bias is not written yet\n",
                gets(meta, "moe.router_bias_space"));
        return RAD_E_UNSUPPORTED;
    }
    const bool any_sdsa = s.n_sdsa > 0, any_moe = s.n_moe > 0;
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a hybrid_layer_pattern of M, *, - and E, each - or E right after a mixer",
          pattern_ok },
        { "num_hidden_layers equal to the pattern's sublayer count",
          pattern_ok && meta->n_layers == s.n_sub },
        { "megatron layer naming", !has(meta, "layer_naming_convention") ||
                                       is(meta, "layer_naming_convention", "megatron") },
        { "a wide residual of 1 to 8 streams with max_forget in [0, 1]",
          WideResid::config_ok(s.wr) },
        { "replicated embeddings into the streams (wide_embedding false)",
          off(meta, "residual.wide_residual.wide_embedding") },
        { "no residual discount", off(meta, "residual.residual_discount") },
        { "a residual stream in the activation dtype (residual_in_fp32 false)",
          off(meta, "residual_in_fp32") },
        { "untied embeddings", off(meta, "tied_embeddings") && off(meta, "tie_word_embeddings") },
        { "no logit soft-cap (softmax_tanh_gating null)", off(meta, "softmax_tanh_gating") },
        { "no llama-4 attention scaling, YaRN, ssmax scaling or KV sharing",
          off(meta, "llama_4_scaling") && off(meta, "yarn") && off(meta, "ssmax_scaling") &&
              off(meta, "kv_sharing") && off(meta, "lerope") },
        { "no q LoRA (the SDSA core is plain MQA)", off(meta, "q_lora_rank") },
        { "squared_relu FFNs with a positive tanh clamp scale",
          is(meta, "ffn_type", "squared_relu") && s.clamp > 0 && std::isfinite(s.clamp) },
        { "a dense FFN width (intermediate_size) of whole 128-column blocks",
          s.n_dense == 0 || (s.ff_dense > 0 && s.ff_dense % RAD_SCALE_GROUP == 0) },
        { "GDP heads: qk and v head counts, dims, a conv width and Householder steps",
          s.n_gdp == 0 || (s.gdp.n_head_all > 0 &&
                           rad_meta_geti(meta, "gdp.n_v_heads", 0) == s.gdp.n_head_all &&
                           s.gdp.head_k > 0 && s.gdp.head_v > 0 && s.gdp.conv_width > 1 &&
                           s.gdp.householder >= 1) },
        { "a mamba2 output gate and softplus decay",
          s.n_gdp == 0 || (is(meta, "gdp.output_gate", "mamba2") &&
                           is(meta, "gdp.decay.activation", "softplus")) },
        { "NoPE sparse attention (dsa.rope_head_dim 0, nope)",
          !any_sdsa || (rad_meta_geti(meta, "dsa.rope_head_dim", -1) == 0 &&
                        (!has(meta, "nope") || is(meta, "nope", "nope"))) },
        { "an indexer of 4 heads x 128 with a top-2048 selection and a 1e-6 norm eps",
          !any_sdsa || (rad_meta_geti(meta, "dsa.n_heads", 0) == Sdsa::kIdxHeads &&
                        rad_meta_geti(meta, "dsa.head_dim", 0) == Sdsa::kIdxDim &&
                        rad_meta_geti(meta, "dsa.topk", 0) == Sdsa::kTopk &&
                        rad_meta_getf(meta, "dsa.norm_eps", 0.0) == Sdsa::kIdxEps &&
                        off(meta, "dsa.ssmax_scaling")) },
        { "dsa.sharing full exactly at the sparse-attention sublayers", sharing_ok },
        { "NORMALIZED_SIGMOID routing with a score-space load-balancing bias",
          !any_moe || (is(meta, "moe.renorm_strategy", "NORMALIZED_SIGMOID") &&
                       is(meta, "moe.router_bias_space", "score") &&
                       !off(meta, "moe.use_load_balancing_bias")) },
        { "ungrouped routing every layer", !any_moe ||
              (rad_meta_geti(meta, "moe.num_expert_groups", 1) == 1 &&
               rad_meta_geti(meta, "moe.num_expert_groups_per_tok", 1) == 1 &&
               rad_meta_geti(meta, "moe.route_every_n", 1) == 1) },
        { "routed experts (at most 512) with a top-k, a latent with its RMSNorm, one shared "
          "expert and a positive routed scale",
          !any_moe || (s.moe.experts > 0 && s.moe.experts <= 512 && s.moe.top_k > 0 &&
                       s.moe.top_k <= s.moe.experts && s.moe.latent > 0 &&
                       !off(meta, "moe.expert_latent_rms_norm") && s.moe.expert_ff > 0 &&
                       rad_meta_geti(meta, "moe.num_shared_experts", 0) == 1 &&
                       s.moe.route_scale > 0) },
        { "the shortcut MoE in position 1 (moe.shortcut_moe_pos1)",
          !any_moe || !off(meta, "moe.shortcut_moe_pos1") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: this plugin serves %s, and the checkpoint "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* Check that the checkpoint's MTP config matches the supported single-layer sequential head. */
static int check_mtp(const RadModelMeta* m) {
    auto str_is = [&](const char* k, const char* v) { return !has(m, k) || is(m, k, v); };
    auto int_is = [&](const char* k, int64_t v) { return !has(m, k) || rad_meta_geti(m, k, v) == v; };
    auto on = [&](const char* k) { return !has(m, k) || !off(m, k); };
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "one MTP layer (mtp.n_layers 1)", rad_meta_geti(m, "mtp.n_layers", 0) == 1 },
        { "megatron input norms (mtp.norm_strategy)", str_is("mtp.norm_strategy", "megatron") },
        { "a shortcut MoE layer (mtp.is_moe, mtp.shortcut_moe)",
          on("mtp.is_moe") && on("mtp.shortcut_moe") },
        { "NoPE attention (mtp.nope)", str_is("mtp.nope", "nope") &&
                                           int_is("mtp.dsa.rope_head_dim", 0) },
        { "an indexer of 4 heads x 128, top-2048, norm eps 1e-6, unshared",
          int_is("mtp.dsa.n_heads", Sdsa::kIdxHeads) && int_is("mtp.dsa.head_dim", Sdsa::kIdxDim) &&
              int_is("mtp.dsa.topk", Sdsa::kTopk) &&
              (!has(m, "mtp.dsa.norm_eps") ||
               rad_meta_getf(m, "mtp.dsa.norm_eps", 0.0) == Sdsa::kIdxEps) &&
              !has(m, "mtp.dsa.sharing") && !has_child(m, "mtp.dsa.sharing") &&
              off(m, "mtp.dsa.ssmax_scaling") },
        { "a sequential MTP head (no mtp.dspark, no ragged attention)",
          off(m, "mtp.dspark") && off(m, "mtp.ragged_attention") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: the MTP head served is %s, and the "
                            "checkpoint's differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* One all-reduce of [rows, n_embd] in place, or 0 at one rank. */
static rad_op reduce(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return rw(b, RAD_OP(b, "all_reduce",
                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                   RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                   RAD_STR("dtype", g.dtype),
                                   RAD_INT("exact", exact ? 1 : g.wire_exact),
                                   RAD_INT("min_bytes", g.wire_min_bytes)),
                        RAD_NOWEIGHTS),
              { x }, { x });
}

/* A block's declared pieces, in issue order. */
struct Layer {
    Block          bl{};
    WideRead       mix_read{}, route_read{}, ffn_read{};
    WideRead2      read2{};
    WideWrite      mix_write{}, ffn_write{};
    int64_t        mix_read_fused_rows = 0, ffn_read_fused_rows = 0;
    GdpQ           gdp{};
    Sdsa           sdsa{};
    NemoChonkDense dense{};
    NemoChonkMoe   moe{};
    MoeQKTQ::Src   moe_probed{};
    bool           moe_is_probed = false;
    HcProject      mix_proj{}, ffn_proj{};
    HcCastRoute    mix_cast_route{}, ffn_cast_route{};
    HcCastAdd      mix_cast_add{}, ffn_cast_add{};
    int            tap_slot = -1;
    rad_op         op_tap = 0;
};

struct Model {
    Names nm{};
    Geom  g{};
    Shape s{};
    std::vector<Layer> layers;
    /* This rank's GDP geometry (whole heads), and the per-model state and conv groups. */
    GdpQ::Config gdp_cfg{};
    rad_kvgroup  gdp_state = 0, gdp_conv = 0;
    GdpQ::Wire   gdp_wire{};
    Sdsa::Wire   sdsa_wire{};
    Sdsa::Caches sdsa_caches{};
    Sdsa::Config sdsa_cfg{};
    NemoChonkDense::Wire dense_wire{};
    NemoChonkMoe::Config moe_cfg{}, mtp_moe_cfg{};
    NemoChonkMoe::Wire   moe_wire{}, mtp_moe_wire{};
    NemoChonkFfnShape    moe_shape{};
    /* An int8 trunk (i8 codes, a scale per 128 or IQ8R's 256 of K), from the first dense FFN's w2;
     * a bf16 trunk sets Geom::w_bf16 instead. */
    bool    trunk_i8 = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    int64_t ffn_in_g8 = RAD_SCALE_GROUP;
    int64_t dff_g8 = RAD_SCALE_GROUP;
    int64_t sff_g8 = RAD_SCALE_GROUP;
    int64_t gdp_out_g8 = RAD_SCALE_GROUP;
    int64_t fc2_g8 = RAD_SCALE_GROUP;
    int64_t draft_vocab_parts = 2;
    int64_t readout_fused_rows = 0;
    bool    need_moe_eff_x = true;
    bool    dual_lane = false;
    rad_buf embd = 0, S = 0, rd = 0, y = 0, final_hidden = 0, logit_input = 0, logits = 0;
    rad_buf b_proj_on = 0, b_cast_on = 0, b_dfsrc = 0;
    mutable HcCaptureState cap_state{};
    ActQ    act{}, ffn_act{}, route{};
    rad_weight token = 0, head = 0;
    rad_op  embed = 0, embed_ar = 0, gather = 0, head_op = 0, op_tap_final = 0;
    /* The vision tower and the scatter of its rows into the embedding (0 when not declared). */
    PixtralNative vision{};
    ImageRows     inject{};
    WideEnter   enter{};
    WideReadout readout{};
    /* The draft head: either the serial MTP layer (index n_sub) or a DFlash2 drafter (layers
     * n_sub .. n_sub + L_D - 1), mutually exclusive and declared only when speculating. */
    bool                    want_mtp = false, have_mtp = false;
    bool                    want_df = false, have_df = false;
    int                     n_taps = 0, tap_final_slot = -1;
    rad::ktq::Dflash2       df{};
    rad::ktq::Dflash2::Wire dfw{};
    rad_kvgroup             kv_draft = 0;
    Ml5Mtp                  mtp{};
    Sdsa                    mtp_sdsa{};
    NemoChonkMoe            mtp_moe{};
    MoeQKTQ::Src            mtp_moe_probed{};
    bool                    mtp_moe_is_probed = false;
};
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

static bool linear_needs_bf16_x(RadBuilder* b, const LinearQ& lin, const ActQ& act,
                                const char* wn) {
    if (!act.q8_fed || !act.q8_rot || !lin.probed_i8 || lin.probed_g8 != act.g8)
        return true;
    RadEncoding e{};
    if (!weight_enc(b, wn, &e)) return true;
    return !(linear_is_w8h(e) || linear_is_wnh(e));
}

/* Probe the trunk format from the first dense FFN w2 (plain BF16 or rotated int8),
 * then probe the first GDP output and MoE fc2 projections for per-linear scale groups. */
static int probe_trunk(RadBuilder* b, Model& m) {
    bool found_dense = false;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        char dn[64];
        std::snprintf(dn, sizeof dn, "blk.%d.ffn_down", j);
        RAD_ARCH_TRY(lay.dense.mlp.down.probe(b, m.nm, m.g, dn,
                                              { m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j) }));
        RadEncoding e{};
        const bool known = weight_enc(b, m.nm.f("%s.weight", dn), &e);
        const bool plain = known && rad_enc_is(&e, "plain") && e.n_planes == 1 &&
                           e.plane[0].dtype == RAD_BF16;
        m.trunk_i8 = lay.dense.mlp.down.probed_i8;
        m.trunk_g8 = lay.dense.mlp.down.probed_g8;
        m.g.w_bf16 = plain;
        if (!plain && !m.trunk_i8) {
            fprintf(stderr, "radiance: mistrallarge5: the trunk linears are served as plain bf16 "
                            "(the release as stored) or int8 (the IQ8R recipe); '%s' is neither\n",
                    m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j));
            return RAD_E_UNSUPPORTED;
        }
        found_dense = true;
        break;
    }
    if (!found_dense) {
        /* No dense FFN: the trunk's form is the mixers' business. */
        m.g.w_bf16 = true;
    }
    m.dff_g8 = m.trunk_g8;
    m.ffn_in_g8 = m.trunk_g8;
    m.sff_g8 = m.trunk_g8;
    /* Probe first GDP layer's input and output projections so mixer act (trunk_g8) and gdp_o
     * (gdp_out_g8) match even on mixed g256-mixer / g128-FFN containers. */
    m.gdp_out_g8 = m.trunk_g8;
    for (Layer& lay : m.layers) {
        if (lay.bl.mixer != 'M') continue;
        const int i = lay.bl.mix;
        const char* pre = m.nm.ckpt("layers.%d.attention", i);
        char gdp_in[64], gdp_out[64];
        std::snprintf(gdp_in,  sizeof gdp_in,  "blk.%d.gdp_in",  i);
        std::snprintf(gdp_out, sizeof gdp_out, "blk.%d.gdp_out", i);
        RAD_ARCH_TRY(lay.gdp.in.probe(b, m.nm, m.g, gdp_in,
                                      { m.nm.ckpt("%s.wq.weight", pre),
                                        m.nm.ckpt("%s.wk.weight", pre),
                                        m.nm.ckpt("%s.wv.weight", pre),
                                        m.nm.ckpt("%s.wo_gate.weight", pre) }));
        if (lay.gdp.in.probed_i8) m.trunk_g8 = lay.gdp.in.probed_g8;
        RAD_ARCH_TRY(lay.gdp.out.probe(b, m.nm, m.g, gdp_out,
                                       { m.nm.ckpt("%s.wo.weight", pre) }));
        if (lay.gdp.out.probed_i8) m.gdp_out_g8 = lay.gdp.out.probed_g8;
        break;
    }
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        char ffn_up[64];
        std::snprintf(ffn_up, sizeof ffn_up, "blk.%d.ffn_up", j);
        RAD_ARCH_TRY(lay.dense.mlp.up.probe(b, m.nm, m.g, ffn_up,
                                            { m.nm.ckpt("layers.%d.ffn.ffn.w1.weight", j) }));
        if (lay.dense.mlp.up.probed_i8) m.ffn_in_g8 = lay.dense.mlp.up.probed_g8;
        break;
    }
    /* Probe first MoE layer's fc2 and shared expert w1/w2 so per-linear groups (128 or 256) match. */
    m.fc2_g8 = m.trunk_g8;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        const int j = lay.bl.ffn_at;
        char fc2_stem[64], sh_up_stem[64], sh_dn_stem[64];
        std::snprintf(fc2_stem,   sizeof fc2_stem,   "blk.%d.ffn_latent_out", j);
        std::snprintf(sh_up_stem, sizeof sh_up_stem, "blk.%d.ffn_up_shexp",   j);
        std::snprintf(sh_dn_stem, sizeof sh_dn_stem, "blk.%d.ffn_down_shexp", j);
        RAD_ARCH_TRY(lay.moe.fc2.probe(b, m.nm, m.g, fc2_stem,
                                       { m.nm.ckpt("layers.%d.routed_expert_up_proj.weight", j) }));
        if (lay.moe.fc2.probed_i8) m.fc2_g8 = lay.moe.fc2.probed_g8;
        RAD_ARCH_TRY(lay.moe.shared.up.probe(
            b, m.nm, m.g, sh_up_stem,
            { m.nm.ckpt("layers.%d.shared_experts.w1.weight", j) }));
        if (lay.moe.shared.up.probed_i8) m.ffn_in_g8 = lay.moe.shared.up.probed_g8;
        RAD_ARCH_TRY(lay.moe.shared.down.probe(
            b, m.nm, m.g, sh_dn_stem,
            { m.nm.ckpt("layers.%d.shared_experts.w2.weight", j) }));
        if (lay.moe.shared.down.probed_i8) m.sff_g8 = lay.moe.shared.down.probed_g8;
        break;
    }
    return RAD_OK;
}

/* Probe all MoE layers before allocating shared scratch so the BF16 eff.x plane can be omitted
 * when no layer uses plain BF16 experts and relu2_clamped_quant_fp8 is available. */
static int probe_moe_experts(RadBuilder* b, Model& m) {
    const bool has_mx_act = rad_op_declared(b, "relu2_clamped_quant_fp8");
    bool any_bf16 = false;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        const int j = lay.bl.ffn_at;
        RAD_ARCH_TRY(NemoChonkMoe::probe(b, m.nm, m.g, j, m.moe_shape, m.moe_cfg,
                                         m.nm.ckpt("layers.%d", j), &lay.moe_probed));
        lay.moe_is_probed = true;
        if (lay.moe_probed.cfg.expert_bf16) any_bf16 = true;
    }
    if (m.want_mtp) {
        const int l = (int)m.s.n_sub;
        RAD_ARCH_TRY(NemoChonkMoe::probe(b, m.mtp.nm, m.g, l, m.moe_shape, m.mtp_moe_cfg,
                                         Ml5Mtp::kPre, &m.mtp_moe_probed));
        m.mtp_moe_is_probed = true;
        if (m.mtp_moe_probed.cfg.expert_bf16) any_bf16 = true;
    }
    m.need_moe_eff_x = !has_mx_act || any_bf16;
    return RAD_OK;
}

/* The two per-model state groups of the GDP mixers: the recurrent state (f32, whole heads a rank,
 * [head_v, head_k] per head) and the causal conv window (bf16, this rank's conv channels). */
static int declare_gdp_groups(RadBuilder* b, Model& m) {
    RadKVGroupDecl st{};
    st.kind = RAD_KV_LINEAR;
    st.dtype = RAD_F32;
    st.n_head_kv = m.gdp_cfg.n_head;
    st.state_dim[0] = m.gdp_cfg.head_v;
    st.state_dim[1] = m.gdp_cfg.head_k;
    m.gdp_state = rad_decl_kv_group(b, m.nm.f("kv_gdp_state"), &st);
    if (m.gdp_state)
        RAD_ARCH_TRY(rad_kv_group_head_span(b, m.gdp_state, m.g.rank * m.gdp_cfg.n_head,
                                            m.s.gdp.n_head_all));
    RadKVGroupDecl cv{};
    cv.kind = RAD_KV_CONV;
    cv.dtype = RAD_BF16;
    cv.n_head_kv = 1;
    cv.head_dim = m.gdp_cfg.conv_dim();
    cv.conv_width = m.gdp_cfg.conv_width;
    m.gdp_conv = rad_decl_kv_group(b, m.nm.f("kv_gdp_conv"), &cv);
    return m.gdp_state && m.gdp_conv ? RAD_OK : RAD_E_INVAL;
}

static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.embd = bf("embed", { T, E });
    m.S = bf("wres", { T, s.wr.streams * E });
    m.rd = bf("wres_read", { T, E });
    m.y = bf("branch", { T, E });
    m.act.x = bf("normed", { T, E });
    RAD_ARCH_TRY(m.act.declare_pair(b, nm, g, "normed", E, 0, m.trunk_i8, m.trunk_g8,
                                    "rmsnorm_had_quant_i8g"));
    m.ffn_act = m.act;
    if (m.trunk_i8 && m.ffn_in_g8 > 0 && m.ffn_in_g8 != m.trunk_g8 && (E % m.ffn_in_g8 == 0)) {
        m.ffn_act.s8 = decl_b(b, nm.f("ffn_normed_s8"), RAD_F32, { T, E / m.ffn_in_g8 });
        if (!m.ffn_act.s8) return RAD_E_INVAL;
        m.ffn_act.g8 = m.ffn_in_g8;
    }
    const bool need_moe = s.n_moe || m.want_mtp, need_sdsa = s.n_sdsa || m.want_mtp;
    if (need_moe) {
        m.route.x = bf("route_normed", { T, E });
        RAD_ARCH_TRY(m.route.declare_pair(b, nm, g, "route_normed", E, 0, m.trunk_i8, m.trunk_g8,
                                          "rmsnorm_had_quant_i8g"));
    }
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
    if (m.want_df) {
        m.b_dfsrc = bf("dflash_src", { T, (int64_t)m.n_taps * E });
        if (!m.b_dfsrc) return RAD_E_INVAL;
    }
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    if (!m.embd || !m.S || !m.rd || !m.y || !m.act.x || !m.final_hidden || !m.logit_input ||
        !m.logits || (need_moe && !m.route.x))
        return RAD_E_INVAL;

    /* The blocks' scratch, shared by every layer of a kind (each declare binds the layer's own
     * weights). The mixers and the FFNs read the normed input (act) and write the branch (y). */
    if (s.n_gdp) {
        m.gdp_wire.h = m.act;
        m.gdp_wire.out = m.y;
        RAD_ARCH_TRY(GdpQ::buffers(b, nm, g, m.gdp_cfg, &m.gdp_wire, m.trunk_i8, m.gdp_out_g8));
    }
    if (need_sdsa) {
        m.sdsa_wire.in = m.act;
        m.sdsa_wire.out = m.y;
        RAD_ARCH_TRY(Sdsa::declare_wire(b, nm, g, &m.sdsa_wire));
    }
    if (s.n_dense) {
        m.dense_wire.in = m.ffn_act;
        m.dense_wire.out = m.y;
        RAD_ARCH_TRY(NemoChonkDense::declare_wire(b, nm, g, m.moe_shape, &m.dense_wire, m.dff_g8));
    }
    if (need_moe) {
        if (s.n_moe) {
            m.moe_wire.shortcut = m.route;
            m.moe_wire.in = m.ffn_act;
            m.moe_wire.out = m.y;
            RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, nm, g, m.moe_shape, m.moe_cfg, &m.moe_wire,
                                                    m.need_moe_eff_x, m.fc2_g8, m.sff_g8));
        }
        if (m.want_mtp) {
            const bool same_wire =
                s.n_moe > 0 && m.ffn_in_g8 == m.trunk_g8 &&
                NemoChonkMoe::local_experts(m.moe_shape, m.moe_cfg) ==
                    NemoChonkMoe::local_experts(m.moe_shape, m.mtp_moe_cfg) &&
                NemoChonkMoe::local_expert_ff(m.moe_shape, m.moe_cfg) ==
                    NemoChonkMoe::local_expert_ff(m.moe_shape, m.mtp_moe_cfg);
            if (same_wire) {
                m.mtp_moe_wire = m.moe_wire;
            } else {
                m.mtp_moe_wire.shortcut = m.route;
                m.mtp_moe_wire.in = m.act;
                m.mtp_moe_wire.out = m.y;
                RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, m.mtp.nm, g, m.moe_shape, m.mtp_moe_cfg,
                                                        &m.mtp_moe_wire, m.need_moe_eff_x,
                                                        m.fc2_g8, m.sff_g8));
            }
        }
    }
    return RAD_OK;
}

/* Build checkpoint names for a wide-residual read port and its RMSNorm gain. */
static WideRead::Src read_src(Names& nm, int i, const char* conn, const char* norm) {
    WideRead::Src r;
    r.logit = nm.ckpt("layers.%d.%s.reader.read_logit", i, conn);
    r.gain = nm.ckpt("layers.%d.%s.weight", i, norm);
    return r;
}
static WideWrite::Src write_src(Names& nm, int i, const char* conn) {
    WideWrite::Src w;
    w.write_logit = nm.ckpt("layers.%d.%s.writer.write_logit", i, conn);
    w.retention_logit = nm.ckpt("layers.%d.%s.writer.discount.retention_logit", i, conn);
    return w;
}

/* The MTP head (rad_block_ml5_mtp.h) around its SDSA and shortcut-MoE layer at index n_sub: the
 * same blocks as the trunk's, over the same scratch, binding the same core and index cache groups
 * at its own layer, its weights under `mtp_layers.0` and its declared names under the `mtp` scope.
 * Declared after the trunk's head, in the order draft_pass issues it. */
static int declare_mtp(RadBuilder* b, Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const int l = (int)m.s.n_sub;
    Ml5Mtp::Wire w;
    w.images = m.vision.on;
    w.coupled = ctx->draft_coupling != 0;
    w.draft_vocab_parts = m.draft_vocab_parts;
    w.final_hidden = m.final_hidden;
    w.logits = m.logits;
    w.branch = m.y;
    w.sout = m.mtp_moe_wire.sout;
    w.token = m.token;
    w.head = m.head;
    w.lm_ckpt = m.nm.ckpt("output.weight");
    w.head_dtype = weight_codes_dtype(b, m.nm.f("output.weight"), RAD_BF16);
    w.act = m.act;
    w.route = m.route;
    RAD_ARCH_TRY(m.mtp.declare_inputs(b, g, w, l));
    Sdsa::Config sc = m.sdsa_cfg;
    sc.reduce_out = !m.mtp.can_fuse_ar_join(b, g);
    sc.prune_history = g.max_seqs > 1;
    RAD_ARCH_TRY(m.mtp_sdsa.declare(b, m.mtp.nm, g, l, m.sdsa_wire,
                                    m.mtp.nm.ckpt("%s.attention", Ml5Mtp::kPre), &m.sdsa_caches,
                                    sc));
    char sh_base[64];
    std::snprintf(sh_base, sizeof sh_base, "blk.%d.ffn_up_shexp", l);
    RAD_ARCH_TRY(m.mtp_moe.shared.up.probe(
        b, m.mtp.nm, g, sh_base, { m.mtp.nm.ckpt("%s.shared_experts.w1.weight", Ml5Mtp::kPre) }));
    const bool need_mtp_ffn_x =
        !m.trunk_i8 || linear_needs_bf16_x(b, m.mtp_moe.shared.up, m.act,
                                           m.mtp.nm.f("%s.weight", sh_base));
    RAD_ARCH_TRY(m.mtp.declare_join(b, need_mtp_ffn_x));
    if (!sc.reduce_out && !m.mtp.op_join_ar_fused) {
        fprintf(stderr, "radiance: nemochonk_ktq: mtp_ar_join_dual_norm_had_quant_i8g declared "
                        "but failed to resolve\n");
        return RAD_E_UNSUPPORTED;
    }
    /* When mtp_ar_add2_rmsnorm_quant_i8 is available on TP2 + U2 draft head, skip MTP MoE's
     * shared all_reduce and routed+shared add and fuse both into step_head. */
    NemoChonkMoe::Config mc = m.mtp_moe_cfg;
    const bool fuse_head_ar = m.mtp.can_fuse_ar_head(b);
    mc.combine = !fuse_head_ar;
    m.mtp_moe.shared_own_reduce = !fuse_head_ar;
    m.mtp_moe.fc2_own_reduce = !fuse_head_ar;
    RAD_ARCH_TRY(m.mtp_moe.declare(b, m.mtp.nm, g, l, m.moe_shape, mc, m.mtp_moe_wire,
                                   Ml5Mtp::kPre,
                                   m.mtp_moe_is_probed ? &m.mtp_moe_probed : nullptr));
    RAD_ARCH_TRY(m.mtp.declare_head(b, fuse_head_ar && m.mtp_moe.fc2_sharded));
    if (fuse_head_ar && !m.mtp.op_head_ar_fused) {
        fprintf(stderr, "radiance: nemochonk_ktq: mtp_ar_add2_rmsnorm_quant_i8 declared "
                        "but failed to resolve\n");
        return RAD_E_UNSUPPORTED;
    }
    m.have_mtp = true;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    auto& s = m.s;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: mistrallarge5: --tp %d; the head splits are built for 1, 2 or 4 "
                        "ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    const bool has_df2 = dflash_kind(meta) == 2;
    if ((s.n_gdp && s.gdp.n_head_all % world) ||
        ((s.n_moe || (!has_df2 && s.n_mtp && rad_ctx_draft_head(ctx))) && s.moe.experts % world)) {
        fprintf(stderr, "radiance: nemochonk_ktq: %lld GDP heads or %lld routed experts do not "
                        "split over %d ranks\n", (long long)s.gdp.n_head_all,
                (long long)s.moe.experts, world);
        return RAD_E_UNSUPPORTED;
    }
    m.want_df = rad_ctx_draft_head(ctx) != 0 && has_df2;
    m.want_mtp = rad_ctx_draft_head(ctx) != 0 && !has_df2;
    m.draft_vocab_parts = rad_meta_geti(meta, "mtp.draft_vocab_parts", 2);
    if (m.want_mtp) {
        if (s.n_mtp == 0) {
            fprintf(stderr, "radiance: nemochonk_ktq: --num-speculative-tokens %d and the checkpoint "
                            "carries no MTP head (mtp.n_layers); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(check_mtp(meta));
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    /* geom_from checked the SDSA core's heads (n_head / world, the one KV head replicated). */

    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_F8E4M3) {
        fprintf(stderr, "radiance: nemochonk_ktq: --kv-cache-dtype %s; the sparse-MQA cache holds "
                        "bf16 or fp8\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    m.gdp_cfg = s.gdp;
    m.gdp_cfg.n_head = s.gdp.n_head_all / world;
    m.moe_shape = s.moe;
    m.sdsa_cfg.fp8_kv = (ctx->kv_dtype == RAD_F8E4M3) || Sdsa::fp8_kv_default(g);
    if (s.n_moe || m.want_mtp) {
        RAD_ARCH_TRY(NemoChonkMoe::configure_tp(s.moe, world, ctx->rank,
                                                NemoChonkMoe::want_width_split(), &m.moe_cfg));
        RAD_ARCH_TRY(NemoChonkMoe::configure_tp(s.moe, world, ctx->rank,
                                                NemoChonkMoe::want_mtp_width_split(),
                                                &m.mtp_moe_cfg));
    }
    /* Cap MoE pass rows at 4096 by default (RADIANCE_NEMO_MOE_PASS_ROWS accepts 128..16384,
     * including 8192 when max_tok >= 8192) to balance expert reads against KV arena headroom. */
    int64_t moe_pass_cap = 4096;
    if (const char* env_pr = std::getenv("RADIANCE_NEMO_MOE_PASS_ROWS")) {
        const long long v = std::atoll(env_pr);
        if (v >= 128 && v <= 16384) moe_pass_cap = (int64_t)v;
    }
    m.moe_cfg.rows = g.max_tok > moe_pass_cap ? moe_pass_cap : g.max_tok;
    m.mtp_moe_cfg.rows = m.moe_cfg.rows;
    /* The routed and shared updates are summed in the wide write (sec.4.5), not in the MoE. */
    m.moe_cfg.combine = false;
    m.mtp_moe_cfg.combine = false;

    m.layers.resize(s.blocks.size());
    for (size_t k = 0; k < s.blocks.size(); ++k) m.layers[k].bl = s.blocks[k];
    if (m.want_df) {
        const char* tap_mode = rad_meta_gets(meta, "draft.dflash_config.tap_mode",
                                             rad_meta_gets(meta, "draft.tap_mode", "readout"));
        if (std::strcmp(tap_mode, "readout") != 0) {
            fprintf(stderr, "radiance: nemochonk_ktq: DFlash2 tap_mode '%s' is not supported "
                            "(only tap_mode='readout' is wired)\n", tap_mode);
            return RAD_E_UNSUPPORTED;
        }
        const char* tids_s = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids",
                                           rad_meta_gets(meta, "draft.target_layer_ids", ""));
        std::vector<int> tids;
        bool parse_ok = true;
        for_each_token(tids_s, [&](const char* tok, size_t n) {
            std::string tmp(tok, n);
            char* end = nullptr;
            long long v = std::strtoll(tmp.c_str(), &end, 10);
            if (!end || *end != '\0' || v < 0 || v > s.n_sub) { parse_ok = false; return false; }
            tids.push_back((int)v);
            return true;
        });
        if (!parse_ok || tids.empty() || tids.size() > 16) {
            fprintf(stderr, "radiance: nemochonk_ktq: invalid DFlash2 target_layer_ids '%s'\n",
                    tids_s);
            return RAD_E_UNSUPPORTED;
        }
        m.n_taps = (int)tids.size();
        m.tap_final_slot = -1;
        for (int slot_i = 0; slot_i < m.n_taps; ++slot_i) {
            const int tid = tids[(size_t)slot_i];
            if (tid == (int)s.n_sub) {
                if (m.tap_final_slot >= 0) {
                    fprintf(stderr, "radiance: nemochonk_ktq: duplicate DFlash2 tap id %d\n", tid);
                    return RAD_E_UNSUPPORTED;
                }
                m.tap_final_slot = slot_i;
            } else {
                bool found = false;
                for (Layer& lay : m.layers) {
                    if (lay.bl.mix == tid) {
                        if (lay.tap_slot >= 0) {
                            fprintf(stderr, "radiance: nemochonk_ktq: duplicate DFlash2 tap id %d\n",
                                    tid);
                            return RAD_E_UNSUPPORTED;
                        }
                        lay.tap_slot = slot_i;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    fprintf(stderr, "radiance: nemochonk_ktq: DFlash2 target_layer_id %d does not "
                                    "name a mixer sublayer or final readout (%lld)\n",
                            tid, (long long)s.n_sub);
                    return RAD_E_UNSUPPORTED;
                }
            }
        }
    }
    RAD_ARCH_TRY(probe_trunk(b, m));
    /* A container converted before the head was declared (or with --max-spec 0) has none of its
     * tensors. Only a serve reads a container (rad-convert reads the checkpoint, which has them),
     * so this is a speculative serve: refused by name rather than left to the missing weight.
     * Asked through mtp_linear's name map, which the head's declare reuses. */
    if (m.want_mtp) {
        m.mtp.scope(ctx->scope);
        RAD_ARCH_TRY(m.mtp.map_eh(b));
        RadEncoding e{};
        if (!weight_enc(b, m.mtp.nm.f("eh_proj.weight"), &e)) {
            fprintf(stderr, "radiance: mistrallarge5: --num-speculative-tokens %d and the container "
                            "has no MTP head (mtp_linear, mtp_layers.0.*: converted with --max-spec "
                            "0, or before the head was declared); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
    }
    /* The int8 trunk's activations are quantised per the trunk's scale group (declare_trunk). */
    g.i8_group = m.trunk_i8 ? m.trunk_g8 : 0;
    if (m.trunk_i8 && s.n_dense && s.ff_dense % m.trunk_g8) {
        fprintf(stderr, "radiance: mistrallarge5: the int8 trunk keeps a scale per %lld columns, "
                        "which does not divide the %lld-wide dense FFN\n",
                (long long)m.trunk_g8, (long long)s.ff_dense);
        return RAD_E_UNSUPPORTED;
    }
    if (s.n_moe || m.want_mtp) RAD_ARCH_TRY(probe_moe_experts(b, m));
    RAD_ARCH_TRY(buffers(b, m));
    if (s.n_gdp) RAD_ARCH_TRY(declare_gdp_groups(b, m));

    /* Register token embedding (vocab-split with exact reduce) and untied output head. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("tok_embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("output.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, g.n_embd },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.head = decl_w(b, nm.f("output.weight"),
                    weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                    { g.n_vocab, g.n_embd }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.token || !m.head) return RAD_E_INVAL;
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.embd });
    /* Images: the tower's rows replace their [IMG] placeholders' embeddings before the exact
     * reduce (rank 0 carries them, the others zeros, as nemotronh's MediaRows). Its weight groups
     * follow the sublayers' and the MTP layer's: layer group n_sub belongs to the MTP head
     * (mtp_layers.0, declared at layer index n_sub), so the tower starts at n_sub + 1 whether or
     * not the deployment speculates, as hyv4flash puts its ViT after the draft layers. */
    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, g.n_embd, (int)s.n_sub + kMtpLayers));
    if (m.vision.on) RAD_ARCH_TRY(m.inject.declare(b, g.max_tok, g.n_embd, m.embd));
    m.embed_ar = reduce(b, g, m.embd, true);
    if (!m.embed || (g.world > 1 && !m.embed_ar)) return RAD_E_INVAL;
    RAD_ARCH_TRY(m.enter.declare(b, g, s.wr, m.embd, m.S));

    /* Pre-declare all wide-residual read weights so each block's WideWrite can fuse the
     * immediately following block's 1- or 2-port read/RMSNorm/FWHT128/i8g on TP2 decode/verify. */
    for (Layer& lay : m.layers) {
        const Block& bl = lay.bl;
        const int i = bl.mix;
        char attn_rd[64];
        std::snprintf(attn_rd, sizeof attn_rd, "blk.%d.attn_read", i);
        RAD_ARCH_TRY(lay.mix_read.declare_weights(b, nm, g, s.wr, i, attn_rd,
                                                  read_src(nm, i, "attention_connection",
                                                           "attention_norm")));
        if (bl.ffn == 'E') {
            WideRead::Src rs;
            rs.logit = nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", i);
            rs.gain = nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", i);
            char route_rd[64];
            std::snprintf(route_rd, sizeof route_rd, "blk.%d.route_read", i);
            RAD_ARCH_TRY(lay.route_read.declare_weights(b, nm, g, s.wr, i, route_rd, rs));
        }
        if (bl.ffn) {
            const int j = bl.ffn_at;
            char ffn_rd[64];
            std::snprintf(ffn_rd, sizeof ffn_rd, "blk.%d.ffn_read", j);
            RAD_ARCH_TRY(lay.ffn_read.declare_weights(b, nm, g, s.wr, j, ffn_rd,
                                                      read_src(nm, j, "ffn_connection",
                                                               "ffn_norm")));
        }
    }

    /* Pre-declare final WideReadout weights so the last block's WideWrite can fuse it on TP2. */
    RAD_ARCH_TRY(m.readout.declare_weights(b, nm, g, s.wr,
                                           nm.ckpt("wide_residual_readout.read_logit"),
                                           nm.ckpt("norm.weight")));
    m.readout_fused_rows = 0;

    /* Omni HATS/CAST v3+ control vector switch buffers (0 when no vector is loaded). */
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    m.b_cast_on = HcCastRoute::declare_mask(b, nm.f("cast_on"), g, ctx->cvec);
    const bool allow_boundary_fuse = (!m.b_proj_on && !m.b_cast_on && !cvec_capture_on());

    /* The blocks, each declared in the order step() issues it (the buffer plan reads liveness
     * from declaration order). */
    const bool can_read2 = (g.n_embd == 3072 && m.trunk_i8 &&
                            (m.trunk_g8 == 128 || m.trunk_g8 == 256) &&
                            m.act.q8_fed && m.act.q8_rot && m.route.q8_fed && m.route.q8_rot &&
                            rad_op_declared(b, "wres_read2_norm_had_quant_i8g"));
    const bool can_ar_write = (world == 2 && rad_op_declared(b, "ar_wres_write"));
    const bool lane1_win = !cvec_capture_on() && g.world > 1 && s.n_moe > 0 &&
                           NemoChonkMoe::want_prefill_overlap();
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_begin(b));
    auto make_next_block_read = [&](const Layer& nxt) -> WideWrite::NextRead {
        WideWrite::NextRead nr{};
        if (nxt.bl.ffn == 'E') {
            nr.ports = 2;
            nr.r1 = nxt.mix_read.logit;   nr.w1 = nxt.mix_read.gain;   nr.out1 = m.act;   nr.want_x1 = true;
            nr.r2 = nxt.route_read.logit; nr.w2 = nxt.route_read.gain; nr.out2 = m.route; nr.want_x2 = true;
        } else {
            nr.ports = 1;
            nr.r1 = nxt.mix_read.logit;   nr.w1 = nxt.mix_read.gain;   nr.out1 = m.act;   nr.want_x1 = true;
        }
        /* Defensive invariant: any tapped mixer block must materialize BF16 m.act.x for op_tap. */
        if (nxt.tap_slot >= 0) nr.want_x1 = true;
        return nr;
    };
    for (size_t k = 0; k < m.layers.size(); ++k) {
        Layer& lay = m.layers[k];
        const Block& bl = lay.bl;
        const int i = bl.mix;
        const bool use_read2 = (bl.ffn == 'E' && can_read2);
        char attn_rd[64], route_rd[64], attn_wr[64];
        std::snprintf(attn_rd,  sizeof attn_rd,  "blk.%d.attn_read",  i);
        std::snprintf(route_rd, sizeof route_rd, "blk.%d.route_read", i);
        std::snprintf(attn_wr,  sizeof attn_wr,  "blk.%d.attn_write", i);
        RAD_ARCH_TRY(lay.mix_read.declare(b, nm, g, s.wr, i, attn_rd,
                                          read_src(nm, i, "attention_connection",
                                                   "attention_norm"),
                                          m.S, m.rd, m.act, true, !use_read2));
        if (bl.ffn == 'E') {
            WideRead::Src rs;
            rs.logit = nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", i);
            rs.gain = nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", i);
            RAD_ARCH_TRY(lay.route_read.declare(b, nm, g, s.wr, i, route_rd,
                                                rs, m.S, m.rd, m.route, true, !use_read2));
            if (use_read2)
                RAD_ARCH_TRY(lay.read2.declare(b, g, s.wr, m.S, lay.mix_read, lay.route_read,
                                               m.act, m.route));
        }
        if (lay.tap_slot >= 0) {
            lay.op_tap = cast_op(b, g.max_tok, g.n_embd, "bf16", "bf16", m.act.x, m.b_dfsrc);
            if (!lay.op_tap) return RAD_E_INVAL;
        }
        const char* pre = nm.ckpt("layers.%d.attention", i);
        if (bl.mixer == 'M') {
            lay.gdp.own_reduce = !can_ar_write;
            RAD_ARCH_TRY(lay.gdp.declare(b, nm, g, m.gdp_cfg, i, m.gdp_state, m.gdp_conv,
                                         m.gdp_wire, GdpQ::Src::from(nm, pre)));
        } else {
            Sdsa::Config sc = m.sdsa_cfg;
            sc.reduce_out = !can_ar_write;
            RAD_ARCH_TRY(lay.sdsa.declare(b, nm, g, i, m.sdsa_wire, pre, &m.sdsa_caches, sc));
        }
        bool need_ffn_x = !m.trunk_i8;
        if (bl.ffn) {
            const int j = bl.ffn_at;
            if (bl.ffn == '-') {
                char base[64];
                std::snprintf(base, sizeof base, "blk.%d.ffn_up", j);
                if (!lay.dense.mlp.up.mapped) {
                    RAD_ARCH_TRY(lay.dense.mlp.up.probe(
                        b, nm, g, base, { nm.ckpt("layers.%d.ffn.ffn.w1.weight", j) }));
                }
                need_ffn_x = linear_needs_bf16_x(b, lay.dense.mlp.up, m.ffn_act,
                                                 nm.f("%s.weight", base));
            } else {
                char base[64];
                std::snprintf(base, sizeof base, "blk.%d.ffn_up_shexp", j);
                if (!lay.moe.shared.up.mapped) {
                    RAD_ARCH_TRY(lay.moe.shared.up.probe(
                        b, nm, g, base, { nm.ckpt("layers.%d.shared_experts.w1.weight", j) }));
                }
                need_ffn_x = linear_needs_bf16_x(b, lay.moe.shared.up, m.ffn_act,
                                                 nm.f("%s.weight", base));
                const bool sh_will_shard =
                    NemoChonkRelu2Mlp::want_shard_shared() &&
                    NemoChonkRelu2Mlp::can_shard_tp(g, m.moe_shape.shared_ff, m.sff_g8);
                lay.moe.shared_own_reduce = !can_ar_write;
                lay.moe.fc2_own_reduce = !(can_ar_write && sh_will_shard);
                RAD_ARCH_TRY(lay.moe.declare_pre_ar(
                    b, nm, g, j, m.moe_shape, m.moe_cfg, m.moe_wire,
                    nm.ckpt("layers.%d", j),
                    lay.moe_is_probed ? &lay.moe_probed : nullptr));
            }
        }
        WideWrite::NextRead mix_nr{};
        const WideWrite::NextRead* mix_nr_p = nullptr;
        if (allow_boundary_fuse) {
            if (m.trunk_i8) {
                if (bl.ffn) {
                    mix_nr.ports = 1;
                    mix_nr.r1 = lay.ffn_read.logit; mix_nr.w1 = lay.ffn_read.gain;
                    mix_nr.out1 = m.ffn_act; mix_nr.want_x1 = need_ffn_x;
                    mix_nr_p = &mix_nr;
                } else if (k + 1 < m.layers.size()) {
                    mix_nr = make_next_block_read(m.layers[k + 1]);
                    mix_nr_p = &mix_nr;
                } else {
                    mix_nr.ports = 3;
                    mix_nr.r1 = m.readout.logit; mix_nr.w1 = m.readout.gain;
                    mix_nr.readout_y = m.final_hidden;
                    mix_nr_p = &mix_nr;
                }
            } else if (!bl.ffn && k + 1 == m.layers.size()) {
                mix_nr.ports = 3;
                mix_nr.r1 = m.readout.logit; mix_nr.w1 = m.readout.gain;
                mix_nr.readout_y = m.final_hidden;
                mix_nr_p = &mix_nr;
            }
        }
        RAD_ARCH_TRY(lay.mix_write.declare(b, nm, g, s.wr, i, attn_wr,
                                           write_src(nm, i, "attention_connection"), m.y, 0,
                                           m.S, can_ar_write, mix_nr_p));
        if (lay.mix_write.fused_read_rows() > 0) {
            if (bl.ffn) lay.ffn_read_fused_rows = lay.mix_write.fused_read_rows();
            else if (k + 1 < m.layers.size())
                m.layers[k + 1].mix_read_fused_rows = lay.mix_write.fused_read_rows();
            else
                m.readout_fused_rows = lay.mix_write.fused_read_rows();
        }
        /* Sublayer i (0 .. s.n_sub-1 == meta->n_layers-1) HATS/CAST v3+ hooks on wide residual S. */
        RAD_ARCH_TRY(lay.mix_proj.declare(b, nm.f("blk.%d.proj", i), g, (int64_t)i,
                                          ctx->cvec, m.b_proj_on, m.S, s.wr.streams));
        RAD_ARCH_TRY(lay.mix_cast_route.declare(b, nm.f("blk.%d.cast_route", i), g, (int64_t)i,
                                                ctx->cvec, m.b_cast_on, m.S, s.wr.streams));
        RAD_ARCH_TRY(lay.mix_cast_add.declare(b, nm.f("blk.%d.cast_add", i), g, (int64_t)i,
                                              ctx->cvec, m.b_cast_on, m.S, s.wr.streams));
        if (!bl.ffn) continue;
        const int j = bl.ffn_at;
        char ffn_rd[64], ffn_wr[64];
        std::snprintf(ffn_rd, sizeof ffn_rd, "blk.%d.ffn_read",  j);
        std::snprintf(ffn_wr, sizeof ffn_wr, "blk.%d.ffn_write", j);
        RAD_ARCH_TRY(lay.ffn_read.declare(b, nm, g, s.wr, j, ffn_rd,
                                          read_src(nm, j, "ffn_connection", "ffn_norm"), m.S,
                                          m.rd, m.ffn_act, need_ffn_x, true));
        rad_buf u1 = m.y, u2 = 0;
        bool ffn_fuse_ar = false;
        bool ffn_reduce_u2 = false;
        if (bl.ffn == '-') {
            lay.dense.mlp.own_reduce = !can_ar_write;
            RAD_ARCH_TRY(lay.dense.declare(b, nm, g, j, m.moe_shape, m.dense_wire,
                                           nm.ckpt("layers.%d", j)));
            ffn_fuse_ar = can_ar_write && lay.dense.mlp.sharded;
        } else {
            NemoChonkMoe::PackAr3840Desc pk{};
            const NemoChonkMoe::PackAr3840Desc* pk_p = nullptr;
            if (allow_boundary_fuse && can_ar_write && m.trunk_i8 && lay.mix_write.wl && lay.mix_write.rl &&
                lay.ffn_read.logit && lay.ffn_read.gain) {
                pk.u = m.y;
                pk.S = m.S;
                pk.wl = lay.mix_write.wl;
                pk.rl = lay.mix_write.rl;
                pk.r1 = lay.ffn_read.logit;
                pk.w1 = lay.ffn_read.gain;
                pk.ffn_out = m.ffn_act;
                pk.streams = s.wr.streams;
                pk.max_forget = s.wr.max_forget;
                pk.want_x1 = need_ffn_x;
                pk_p = &pk;
            }
            RAD_ARCH_TRY(lay.moe.declare_post_ar(b, nm, nm.ckpt("layers.%d", j), pk_p));
            if (lane1_win && lay.moe.can_overlap()) m.dual_lane = true;
            if (can_ar_write && lay.moe.shared.sharded) {
                u1 = m.moe_wire.sout;   /* partial shared output (reduced by ar_wres_write) */
                u2 = m.y;               /* routed output (added after reduce, or before if fc2 sharded) */
                ffn_fuse_ar = true;
                ffn_reduce_u2 = lay.moe.fc2_sharded;
            } else {
                u1 = m.y;
                u2 = m.moe_wire.sout;
            }
        }
        {
            const LinearQ& ffn_up = (bl.ffn == '-') ? lay.dense.mlp.up : lay.moe.shared.up;
            const bool ffn_reads_x = ffn_up.bf16 || ffn_up.ggml != nullptr || ffn_up.row_i8 ||
                                     ffn_up.w4 || (ffn_up.i8 && ffn_up.op_q != 0);
            if (ffn_reads_x && !need_ffn_x) {
                fprintf(stderr, "radiance: nemochonk_ktq: layer %d FFN up consumer reads bf16 x "
                                "while ffn_read suppressed want_x\n", j);
                return RAD_E_DTYPE;
            }
        }
        WideWrite::NextRead ffn_nr{};
        const WideWrite::NextRead* ffn_nr_p = nullptr;
        if (allow_boundary_fuse && m.trunk_i8 && k + 1 < m.layers.size()) {
            ffn_nr = make_next_block_read(m.layers[k + 1]);
            ffn_nr_p = &ffn_nr;
        } else if (allow_boundary_fuse && k + 1 == m.layers.size()) {
            ffn_nr.ports = 3;
            ffn_nr.r1 = m.readout.logit; ffn_nr.w1 = m.readout.gain;
            ffn_nr.readout_y = m.final_hidden;
            ffn_nr_p = &ffn_nr;
        }
        RAD_ARCH_TRY(lay.ffn_write.declare(b, nm, g, s.wr, j, ffn_wr,
                                           write_src(nm, j, "ffn_connection"), u1, u2, m.S,
                                           ffn_fuse_ar, ffn_nr_p, ffn_reduce_u2));
        if (lay.ffn_write.fused_read_rows() > 0) {
            if (k + 1 < m.layers.size())
                m.layers[k + 1].mix_read_fused_rows = lay.ffn_write.fused_read_rows();
            else
                m.readout_fused_rows = lay.ffn_write.fused_read_rows();
        }
        /* FFN sublayer index in hybrid_layer_pattern (0 .. meta->n_layers-1): parse_pattern()
         * enforces bl.mix == ffn_pos - 1 for both '-' and 'E', so the sublayer index is i + 1
         * (whereas j = bl.ffn_at == i for shortcut-MoE 'E' is solely the checkpoint weight stem). */
        const int ffn_sub = i + 1;
        RAD_ARCH_TRY(lay.ffn_proj.declare(b, nm.f("blk.%d.proj", ffn_sub), g, (int64_t)ffn_sub,
                                          ctx->cvec, m.b_proj_on, m.S, s.wr.streams));
        RAD_ARCH_TRY(lay.ffn_cast_route.declare(b, nm.f("blk.%d.cast_route", ffn_sub), g, (int64_t)ffn_sub,
                                                ctx->cvec, m.b_cast_on, m.S, s.wr.streams));
        RAD_ARCH_TRY(lay.ffn_cast_add.declare(b, nm.f("blk.%d.cast_add", ffn_sub), g, (int64_t)ffn_sub,
                                              ctx->cvec, m.b_cast_on, m.S, s.wr.streams));
    }
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_end(b));
    if (m.dual_lane) {
        const rad_buf cbufs[] = {
            m.S, m.y, m.rd,
            m.act.x, m.act.q8, m.act.s8, m.act.q, m.act.s,
            m.ffn_act.x, m.ffn_act.q8, m.ffn_act.s8,
            m.moe_wire.lat.x,
            m.moe_wire.ln.x, m.moe_wire.ln.q8, m.moe_wire.ln.s8,
            m.moe_wire.ln.q, m.moe_wire.ln.s,
        };
        const size_t ncb = sizeof cbufs / sizeof cbufs[0];
        for (size_t ci = 0; ci < ncb; ++ci) {
            const rad_buf cb = cbufs[ci];
            if (!cb) continue;
            bool dup = false;
            for (size_t cj = 0; cj < ci; ++cj)
                if (cbufs[cj] == cb) { dup = true; break; }
            if (!dup) RAD_ARCH_TRY(rad_buf_concurrent(b, cb));
        }
    }

    /* Final readout port, model norm, and untied head emitting F32 logits from BF16 inputs. */
    RAD_ARCH_TRY(m.readout.declare(b, nm, g, s.wr, nm.ckpt("wide_residual_readout.read_logit"),
                                   nm.ckpt("norm.weight"), m.S, m.rd, m.final_hidden));
    if (m.tap_final_slot >= 0) {
        m.op_tap_final = cast_op(b, g.max_tok, g.n_embd, "bf16", "bf16", m.final_hidden, m.b_dfsrc);
        if (!m.op_tap_final) return RAD_E_INVAL;
    }
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    m.head_op = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.head)),
                   { m.logit_input }, { m.logits });
    if (!m.gather || !m.head_op) return RAD_E_INVAL;
    if (m.want_mtp) RAD_ARCH_TRY(declare_mtp(b, m, ctx));
    if (m.want_df) {
        const char* dh_name = nm.f("dflash.draft_head.weight");
        const char* th_env = std::getenv("RADIANCE_DFLASH_TARGET_HEAD");
        const bool force_target_head = (th_env && th_env[0] == '1' && !th_env[1]);
        bool has_dedicated_q_head = false;
        if (!force_target_head) {
            /* Register map_copy BEFORE weight_enc() per Radiance's rad-convert/builder contract
             * so recipe rules targeting dflash.draft_head.weight resolve via prog.name_map. */
            RAD_ARCH_TRY(map_copy(b, dh_name, nm.ckpt("output.weight")));
            RadEncoding dhe{};
            auto is_supported_q_head = [](const RadEncoding& e) -> bool {
                if (!rad_enc_is(&e, "affine") || e.n_planes < 2 || e.transform[0]) return false;
                if (e.plane[0].block[0] != 1 || e.plane[0].block[1] != 1) return false;
                const RadEncPlane* sc = rad_enc_plane(&e, "scale");
                if (!sc || sc->dtype != RAD_F16 || sc->block[0] != 1 || sc->block[1] != 128)
                    return false;
                if (e.plane[0].dtype == RAD_I8) return e.n_planes == 2;
                if (e.plane[0].dtype == RAD_U2) {
                    const RadEncPlane* zp = rad_enc_plane(&e, "zero");
                    return e.n_planes == 3 && zp != nullptr && zp->dtype == RAD_U8 &&
                           zp->block[0] == 1 && zp->block[1] == 128;
                }
                return false;
            };
            has_dedicated_q_head = weight_enc(b, dh_name, &dhe) && is_supported_q_head(dhe);
        }
        const bool use_target_head = force_target_head || !has_dedicated_q_head;
        const char* repl_env = std::getenv("RADIANCE_DFLASH2_REPL_LAYERS");
        const bool repl_on = (repl_env && repl_env[0] == '1' && !repl_env[1]);
        const int vis_layers = PixtralNative::present(meta)
            ? (int)std::max<int64_t>(0, rad_meta_geti(meta, "vision_encoder.num_hidden_layers", 0))
            : 0;

        rad::ktq::Dflash2MetaOpts o{};
        o.tag               = "NemoChonk KTQ DFlash2";
        o.log_prefix        = "radiance: nemochonk_ktq";
        o.ck_head           = "output.weight";
        o.base_layer        = (int)s.n_sub + kMtpLayers + vis_layers;
        o.n_taps            = m.n_taps;
        o.prefetch          = (int64_t)12 << 20;
        o.src_buf           = m.b_dfsrc;
        o.tok_embd          = m.token;
        o.head_w            = m.head;
        o.use_target_head   = use_target_head;
        o.head_mapped       = !force_target_head;
        o.kv_dtype_override = RAD_BF16;
        o.rerank_bf16       = true;
        o.kv_repl_ok        = true;
        o.repl_layers       = (world > 1 && repl_on);
        o.check_embd        = true;
        o.speculators       = true;
        o.short_block       = true;
        o.allow_couple      = true;
        RAD_ARCH_TRY(rad::ktq::declare_dflash2_from_meta(b, nm, meta, ctx, g, o,
                                                         &m.df, &m.dfw, &m.kv_draft));
        if (m.df.cfg.window <= 0 || !m.df.g.kv_dtype || std::strcmp(m.df.g.kv_dtype, "bf16") != 0) {
            fprintf(stderr, "radiance: nemochonk_ktq: DFlash2 requires a bounded sliding window "
                            "(window=%lld) with bf16 draft KV (got %s)\n",
                    (long long)m.df.cfg.window, m.df.g.kv_dtype ? m.df.g.kv_dtype : "");
            return RAD_E_UNSUPPORTED;
        }
        m.have_df = true;
    }
    char mtp_tag[64] = "";
    if (m.have_df) {
        std::snprintf(mtp_tag, sizeof mtp_tag, " (%s)",
                      m.df.w_thead ? "shared-head" : "u2+rerank");
    } else if (m.have_mtp && m.mtp.q2) {
        if (m.mtp.shortlist_rows > 0)
            std::snprintf(mtp_tag, sizeof mtp_tag, " (u2-short%lld%s)",
                          (long long)m.mtp.shortlist_rows,
                          m.mtp.dhead.op_drerank ? "+rerank" : "");
        else
            std::snprintf(mtp_tag, sizeof mtp_tag, " (u2%s)",
                          m.mtp.dhead.op_drerank ? "+rerank" : "");
    }
    rad_note(b,
             "NemoChonk-Nano (nemochonk_ktq): TP%d, %zu blocks over %lld sublayers: %d GDP, %d "
             "sparse attention, %d dense FFN, %d shortcut MoE (pass_rows=%lld, %s ff=%lld, "
             "prefill_overlap=%s); a %lld-stream wide residual; "
             "%s trunk; draft head %s%s; Pixtral tower %s",
             world, s.blocks.size(), (long long)s.n_sub, s.n_gdp, s.n_sdsa, s.n_dense, s.n_moe,
             (long long)NemoChonkMoe::pass_rows(g, m.moe_cfg),
             NemoChonkMoe::local_expert_ff(s.moe, m.moe_cfg) < s.moe.expert_ff ? "width-split" : "ep",
             (long long)NemoChonkMoe::local_expert_ff(s.moe, m.moe_cfg),
             m.dual_lane ? "on" : "off",
             (long long)s.wr.streams, g.w_bf16 ? "bf16" : "int8",
             m.have_df ? "dflash2" : (m.have_mtp ? "mtp" : "disabled"), mtp_tag,
             m.vision.on ? "on" : "off");
    return RAD_OK;
}

/* One draft pass (RadBatch::draft_pass): a history pass (< 0) over every row of the trunk step,
 * its MoE and head at the proposal rows, or round r > 1 at one row a sequence. */
static void draft_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    if (m.have_df) {
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(c, "nemochonk_ktq: no MTP draft head is declared, or a draft round 1 pass "
                         "(the history pass carries round 1)");
        return;
    }
    if (!m.mtp.images.ok(batch, batch->n_tok)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    m.mtp.step_inputs(c, batch);
    if (batch->draft_pass < 0) {
        if (batch->n_draft_out <= 0) {
            m.mtp_sdsa.step_kv_only(c, batch);
            return;
        }
        if (batch->n_draft_out == 1 && batch->n_seq == 1 && batch->n_tok > 1) {
            m.mtp_sdsa.step_history_tail1(c, batch);
            m.mtp.step_join_pruned(c, batch);
        } else if (m.mtp_sdsa.can_prune_history(batch)) {
            m.mtp_sdsa.step_history_pruned(c, batch);
            m.mtp.step_join_pruned(c, batch);
        } else {
            m.mtp_sdsa.step(c, batch);
            m.mtp.step_join(c, batch);
        }
    } else {
        m.mtp_sdsa.step(c, batch);
        m.mtp.step_join(c, batch);
    }
    m.mtp_moe.step_rows(c, Ml5Mtp::head_rows(batch));
    m.mtp.step_head(c, batch);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    if (batch->enc) {
        if (!m.vision.on) {
            rad_step_fail(c, "mistrallarge5: an encoder pass, and no vision tower is declared");
            return;
        }
        m.vision.step(c, batch);
        return;
    }
    if (batch->draft_pass) {
        draft_pass(c, m, batch);
        return;
    }
    if (!m.inject.ok(batch, T)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                brows(m.embd, T));
    m.inject.step(c, batch, T, E);
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
    m.enter.step(c, m.embd, m.S, T);
    for (const Layer& l : m.layers) {
        /* Both reads of a shortcut block read the block input before the mixer writes S.
         * Skip them when the preceding WideWrite fused them into its TP2 collective. */
        if (T > l.mix_read_fused_rows) {
            if (l.read2.op) {
                l.read2.step(c, T);
            } else {
                l.mix_read.step(c, T);
                if (l.bl.ffn == 'E') l.route_read.step(c, T);
            }
        }
        if (l.op_tap)
            RAD_ISSUE_N(c, l.op_tap, T, brows(m.act.x, T),
                        bcol(m.b_dfsrc, (int64_t)l.tap_slot * E, E, T));
        if (l.bl.mixer == 'M') l.gdp.step(c, batch);
        else                   l.sdsa.step(c, batch);
        if (l.bl.ffn == 'E') {
            const bool mix_steered = l.mix_proj.steered() || l.mix_cast_route.steered() ||
                                     l.mix_cast_add.steered();
            if (!mix_steered && !cvec_capture_on() && m.dual_lane && T > 64 &&
                l.moe.can_overlap() && !l.moe.takes_pack_ar3840(T)) {
                /* Dual-lane prefill overlap (T > 64 only; decode stays 100% single-lane):
                 * Overlap #1: mixer wide-residual write (+ read) on lane 1 beside routed compute
                 * (fc1 + router + routed experts over m.route) on lane 0.
                 * Overlap #2: latent AR + norm on lane 1 beside shared expert on lane 0. */
                if (rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
                    l.mix_write.step(c, T);
                    if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
                    rad_lane(c, 0);
                    l.moe.step_pre_ar(c, batch);
                    rad_lane_join(c, 1, 0);
                } else {
                    rad_lane(c, 0);
                    l.moe.step_pre_ar(c, batch);
                    l.mix_write.step(c, T);
                    if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
                }
                if (rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK) {
                    l.moe.step_routed_ar_norm(c, T);
                    rad_lane(c, 0);
                    l.moe.step_shared(c, T);
                    rad_lane_join(c, 1, 0);
                } else {
                    rad_lane(c, 0);
                    l.moe.step_routed_ar_norm(c, T);
                    l.moe.step_shared(c, T);
                }
                l.moe.step_routed_finish(c, T);
                l.ffn_write.step(c, T);
                l.ffn_proj.step(c, batch, 0, T);
                l.ffn_cast_route.step(c, batch, 0, T);
                l.ffn_cast_add.step(c, batch, 0, T);
                continue;
            }
            l.moe.step_pre_ar(c, batch);
            if (!l.moe.takes_pack_ar3840(T)) {
                l.mix_write.step(c, T);
                l.mix_proj.step(c, batch, 0, T);
                hc_capture_residual(c, batch, l.bl.mix, m.S, m.g.n_embd, m.s.wr.streams, m.g.dtype,
                                    0, T, &m.cap_state);
                l.mix_cast_route.step(c, batch, 0, T);
                l.mix_cast_add.step(c, batch, 0, T);
                if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
            }
            l.moe.step_post_ar(c, batch);
            l.ffn_write.step(c, T);
            l.ffn_proj.step(c, batch, 0, T);
            hc_capture_residual(c, batch, l.bl.mix + 1, m.S, m.g.n_embd, m.s.wr.streams, m.g.dtype,
                                0, T, &m.cap_state);
            l.ffn_cast_route.step(c, batch, 0, T);
            l.ffn_cast_add.step(c, batch, 0, T);
            continue;
        }
        l.mix_write.step(c, T);
        l.mix_proj.step(c, batch, 0, T);
        hc_capture_residual(c, batch, l.bl.mix, m.S, m.g.n_embd, m.s.wr.streams, m.g.dtype,
                            0, T, &m.cap_state);
        l.mix_cast_route.step(c, batch, 0, T);
        l.mix_cast_add.step(c, batch, 0, T);
        if (!l.bl.ffn) continue;
        if (T > l.ffn_read_fused_rows) l.ffn_read.step(c, T);
        l.dense.step(c, batch);
        l.ffn_write.step(c, T);
        l.ffn_proj.step(c, batch, 0, T);
        hc_capture_residual(c, batch, l.bl.mix + 1, m.S, m.g.n_embd, m.s.wr.streams, m.g.dtype,
                            0, T, &m.cap_state);
        l.ffn_cast_route.step(c, batch, 0, T);
        l.ffn_cast_add.step(c, batch, 0, T);
    }
    if (T > m.readout_fused_rows) m.readout.step(c, T);
    if (m.op_tap_final)
        RAD_ISSUE_N(c, m.op_tap_final, T, brows(m.final_hidden, T),
                    bcol(m.b_dfsrc, (int64_t)m.tap_final_slot * E, E, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* Every declare uses the same graph at any max_tok. The vision tower merges 2x2 patches, so
     * an encoder pass bound is whole merged rows. Chaining stays on with or without the MTP head,
     * and FP8 KV is wired into SDSA via kv_dtype. */
    out->shape_probe_ok = 1;
    out->chain_pays = cvec_capture_on() ? RAD_CHAIN_NONE : RAD_CHAIN_ALWAYS;
    out->kv_fp8_ok = 1;
    out->control_vector_ok = 1;
    if (dflash_kind(meta) == 2) {
        const long long bs = dflash_block(meta);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
        out->tree_pays = 0;
    } else if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1) {
        out->draft_depth = rad_meta_geti(meta, "mtp.depth", 3);
    }
    if (PixtralNative::present(meta)) {
        if (rad_meta_geti(meta, "vision_encoder.spatial_merge_size", 0) != 2)
            return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}
}  // namespace nemochonk_ktq

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(nemochonk_ktq)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
/* The reply grammar: [THINK] reasoning and [TOOL_CALLS] calls (chat.h). */
RAD_ARCH_CHAT_FORMAT(nemochonk_ktq)
/* Claim KTQ (and legacy container tag) for NemoChonk (`mistrallarge5` arch_id). */
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    nemochonk_ktq,
    "nemochonk_ktq",
    "0.1.0",
    "NemoChonk (Mistral Large 5 KTQ): GDP linear attention, DSA sparse MQA, "
    "shortcut latent KTQ MoE, 3-stream wide residual, Pixtral vision",
    { "mistrallarge5", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
    { "mistrallarge5", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
#endif
