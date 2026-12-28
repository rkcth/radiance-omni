// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// Derived from StillDeadcode/radiance arch/qwen35 (v2.9.0), modified for KTQ.
// Modified by Radiance Omni: wired Omni HATS/CAST v3+ (HcCastRoute/HcCastAdd) and ABI 52 HcProject.
/* qwen35_ktq.cpp -- Qwen 3.5 / 3.6 / 3.8 architecture plugin with KTQ weights (ABI 52).
 *
 * Implements the out-of-tree architecture plugin for Plugin ABI 52.
 * GDN, Attention, and MLP blocks derive from Radiance's BF16 blocks
 * (rad_block_gdn_ktq.h, rad_block_attn_gated_ktq.h, rad_block_mlp_ktq.h) and replace
 * dense projections with ktqi_dense (or per-tensor stock i8a8h gemm_nt_q).
 *
 * Media and speculation reuse stock Radiance blocks unchanged: VisionTower (BF16 vision/video)
 * and DFlash2 / DFlash1 drafters.
 *
 * One source compiles twice into qwen35_ktq.so via qwen35_ktq_plugin.cpp:
 *   - QWEN35_KTQ_MOE == 0: dense claim ("qwen35", "ktq").
 *   - QWEN35_KTQ_MOE == 1: routed MoE claim ("qwen35moe", "ktq") via MoeQKTQ (expert_ktqi
 *     format 15, written by ktquant as blk.<L>.ffn_{gate_up,down}_exps.<E>.weight and run
 *     through moe_ktq_gate_up / moe_ktq_down in ktqi.so). At world > 1, width-shards experts
 *     when moe_intermediate_size divides world * 128 (unless RADIANCE_EXPERTS_WHOLE=1) and
 *     falls back to whole-expert parallelism otherwise.
 */

#ifndef QWEN35_KTQ_MOE
#define QWEN35_KTQ_MOE 0
#endif
#ifndef QWEN35_KTQ_NS
#define QWEN35_KTQ_NS qwen35_ktq
#endif
#include <arch/rad_arch.h>
#include "rad_block_dflash2_ktq.h"
#include <arch/rad_block_hc.h>
#include <arch/rad_block_vit.h>
#if QWEN35_KTQ_MOE
#include "rad_block_moe_q_ktq.h"
#endif
#include "ktq_dense_op.h"
#include "ktqi_rerank.h"
#include "rad_block_attn_gated_ktq.h"
#include "rad_block_dflash1_ktq.h"
#include "rad_block_gdn_ktq.h"
#include "rad_block_mlp_ktq.h"
#include "rad_block_mtp_ktq.h"
#include "ktq_fuse.h"

#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace QWEN35_KTQ_NS {

/* the block headers and the trunk helpers live in the dense plugin's namespace */
using namespace qwen35_ktq;

using namespace rad::arch;
using namespace rad::ktq;

constexpr int64_t kPrefetchBytes       = (int64_t)12 << 20;
constexpr int64_t kPrefetchStepRows    = 32;
constexpr int64_t kGdnOutPrefetchBytes = (int64_t)8 << 20;
constexpr int64_t kGdnOutPrefetchSeqs  = 4;
constexpr uint32_t kCastFlagPid        = 1u << 28;
#if !QWEN35_KTQ_MOE
constexpr int64_t kPipeMinRows         = 1024;
static inline int64_t pipe_rows(int64_t T) { return ((T + 1) / 2 + 63) / 64 * 64; }
#endif

struct Layer {
    int           full = 0;
    AttnGatedKTQ attn;
    GdnKTQ       gdn;
#if QWEN35_KTQ_MOE
    MoeQKTQ      moe;
#else
    MlpKTQ       mlp;
    rad_op       op_ar_mlp_ov = 0;
#endif
    HcProject     proj{};
    HcCastRoute   cast_route{};
    HcCastAdd     cast_add{};
    rad_op        op_pf_next = 0;
    rad_weight    pf_next_w = 0;

    bool steered() const { return proj.steered() || cast_route.steered() || cast_add.steered(); }
};

#if QWEN35_KTQ_MOE
/* the routed layer's own norm leg, the block's ext_in contract (Src::norm null: the
 * architecture prepared the input): the ffn weight, the plain rmsnorm into h, the ktq_fuse
 * addnorm / ar_rmsnorm that folds the previous block's residual add / TP2 AR, the plain add
 * when the fuse is off -- the same arm MlpKTQ declares for its dense twin. */
struct MoeNorm {
    rad_weight w = 0;
    rad_op     op_norm = 0, op_addnorm = 0, op_arn = 0, op_add = 0;
};
#endif

/* The MTP head with the trunk's own feed-forward (rad_block_mtp_ktq.h), and the build's name at the front of the
 * refusals both builds share (a literal, so each build's message is one string). */
#undef QWEN35_KTQ_TAG
#if QWEN35_KTQ_MOE
using MtpHead = MtpBlockKTQ;
#define QWEN35_KTQ_TAG "qwen35moe_ktq"
#else
using MtpHead = MtpDenseKTQ;
#define QWEN35_KTQ_TAG "qwen35_ktq"
#endif

struct Model {
    Names           nm{""};
    Geom            g{};
    GdnKTQ::Config gcfg{};
    int64_t         n_rot  = 0;
    int64_t         n_main = 0;

    rad_kvgroup kv_full = 0, kv_state = 0, kv_conv = 0;

    /* Residual stream & activations */
    rad_buf b_x = 0, b_h = 0, b_hout = 0, b_logits = 0, b_proj_on = 0, b_cast_on = 0;
#if QWEN35_KTQ_MOE
    /* the routed arm's buffers (qwen35_fp8.cpp's names, the block's wire): the routing is
     * step-tall, the routed planes a pass tall (the block's rule), the shared expert's
     * step-tall -- shared by every layer, so the buffer plan reuses them. The routed logits and
     * the kept weights ride the bf16 activation (the plain softmax router, no sigmoid arm);
     * egu / eff / moe are absent: the ktqi branch of the block's pass reads none of them, it
     * gathers into h directly. */
    rad_buf b_rlogits = 0, b_eids = 0, b_ew = 0, b_sorted = 0, b_eoff = 0, b_ecnt = 0;
    rad_buf b_edn = 0;
    rad_buf b_sgu = 0, b_sout = 0, b_sgate = 0;
    rad_buf b_sff = 0;   /* the shared arm's activation, bf16: the ktqi build declares no code pair */
    MoeQKTQ::Config moecfg{};
    std::vector<MoeNorm> norms;
#endif
    /* Full attention */
    rad_buf b_qg = 0, b_k = 0, b_v = 0, b_q = 0, b_gate = 0, b_attn = 0;
    /* ktq_fuse.h qk: the rope cos / sin table every attention layer reads ([ktq_rope_rows, n_rot] f32, PERSIST: its
     * rows outlive the step that wrote them) and its once-a-step fill; 0 when the fusion is off or not served */
    rad_buf b_rope_cs = 0;
    rad_op  op_rope_cs = 0;
    /* GDN */
    rad_buf b_in = 0, b_z = 0, b_gq = 0, b_gk = 0, b_gv = 0;
    rad_buf b_ga = 0, b_gb = 0;   /* the GDN gate and beta projections, plain bf16 */
    rad_buf b_gab = 0;            /* fused layers: ssm_ab's output, a | b | padding */
    std::vector<int64_t> ab_rows; /* per layer: ssm_ab's rows when it is a trellis weight, 0 for plain a / b */
    rad_buf b_gdec = 0, b_beta = 0, b_kkt = 0, b_go = 0;
#if !QWEN35_KTQ_MOE
    /* MLP */
    rad_buf b_mlp_gate_up = 0, b_ffn = 0;
#endif
    /* AQ: the producers' int8 rows for their ktqi A8 consumers (declared by the first site that turns on) */
    KtqAqBuf aq{};

    /* ---- media (arch/common/rad_block_vit.h), as qwen35_bf16: the vision tower and the scatter of its rows */
    bool        media = false;
    VisionTower vit{};
    MediaRows   mrows{};
    MediaRows   mrows_mtp{};

    /* ---- the DFlash2 drafter (arch/common/rad_block_dflash2.h), as qwen35_fp8: its block, KV group and wire,
     * and the trunk's taps (the residual stream after each named layer, copied into its column of dflash_src) */
    bool          have_df = false;
    bool          tree = false;
    Dflash2       df{};
    Dflash2::Wire dfw{};
    bool          have_df1 = false;
    Dflash1KTQ   df1{};
    rad_kvgroup   kv_draft = 0;
    enum { MAX_TAPS = 8 };
    int      n_taps = 0;
    int      tap_layer[MAX_TAPS] = {};
    rad_buf  b_dfsrc = 0;   /* [max_tok, n_taps * n_embd] */
    rad_op   op_tap = 0;

    /* ---- the MTP drafter (rad_block_mtp_ktq.h): the head's block and the head's own embed op -- the
     * trunk writes b_x, the head's table kind is the same but its e buffer is the head's */
    MtpHead      mtp{};
    bool         have_mtp = false;
    KtqEmbed    embed{}, embed_mtp{};

    /* Vocabulary edges */
    rad_weight      w_out_norm = 0;
    KtqDenseWeight wt_head{};
    rad_op          op_final_norm = 0, op_gather = 0, op_logits = 0;
    /* A replicated R16 head split over the ranks (world > 1) up to head_span_rows rows: each rank computes its span of the
     * stored rows (ktqi_abi.h version 9) into b_logits_span, and a row-interleaved all_gather lays the spans out as the
     * whole-vocab logits, bit for bit the replicated head's. 0: every rank computes the whole head. */
    rad_buf         b_logits_span = 0;
    rad_op          op_logits_span = 0, op_logits_gather = 0;
    int64_t         head_span_rows = 0;
    /* ktq_fuse.h addnorm: each block leaves its residual add to the next norm (the last one's to op_final_addnorm);
     * a block whose norm is not served takes it as a plain add first, so `defer_add` needs only the switch */
    bool            defer_add = false;
    rad_op          op_final_add = 0, op_final_addnorm = 0, op_final_arn = 0;
#if !QWEN35_KTQ_MOE
    /* FV-A3: a step with fewer output rows than rows runs the last layer (full attention) past its K / V on the output
     * rows only. Every row's K / V and attention as before; then the output rows of the residual (x) and the gated
     * attention move to the front of their buffers (gather_rows into b_fv_*, cast back) and o, the feed-forward and the
     * final norm run on those rows; the head's input is a copy of them (op_fv_ch: a gather's indices must be a batch
     * field, which the engine stages on the card). No output rows: K / V only (store_kv).
     * 0 when not served; off with an MTP or DFlash1 drafter (they read the trunk's final rows) or a tapped / steered
     * last layer. */
    rad_buf              b_fv_x = 0, b_fv_attn = 0;
    rad_op               op_fv_gx = 0, op_fv_ga = 0, op_fv_cx = 0, op_fv_ca = 0, op_fv_ch = 0;
    bool                 fv_on = false;
    bool                 pipe_on = false;
    bool                 pipe_noted = false;
    bool                 pipe_serial_noted = false;
    bool                 pipe_tbl_tried = false;
    bool                 cvec_has_pid = false;
    rad_buf              b_pipe_cu = 0;
    int32_t*             pipe_tbl = nullptr;
#endif

    std::vector<Layer> layers;
};

/* One Model per instance slot (rad_build_slot at declare, rad_slot in step), so several engines in one
 * process may serve this plugin at once (rad_arch_multi_instance, below). */
static Model g_model[MAX_SLOTS];

/* The DFlash2 drafter: qwen35_fp8.cpp's declare_dflash2, unchanged but for what this trunk does not
 * have: no prefetch beside all-reduces (the trunk's ktqi weights are sharded by the loader's plane slices), and
 * candidates are rescored against a copy of the original lm_head the recipe adds (`dflash.rerank_head`, below)
 * instead of the target's head (logit_rerank reads an fp8 or int8 head; this one is ktqi or bf16) -- or, with
 * no copy and an ktqi head, against that head itself by ktqi_rerank (tp 1 only: its kernel reads the head where
 * ktqi_dense's layout put it, and a replicated R16 head's per-rank geometry it does not know). The draft head
 * (`dflash.draft_head`, the block's) maps the
 * checkpoint's lm_head too, so both come from the bf16 original whatever head the trunk imports. Its geometry, KV
 * group (the window, at absolute layers base_layer..), activations, the selector's planes and the drafter declaration
 * are stock's. */
static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m, int base_layer) {
    Names& nm = m.nm;
    Geom   dg{};
    /* Plain RMS norm: the drafter uses the ordinary norm where the trunk uses GemmaRMSNorm
     * (rad_block_dflash2.h). */
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "DFlash2", /*kv_repl_ok=*/true));

    Dflash2::Config dc{};
    dc.short_block = 1;   /* rad_drafter_short_block below */
    /* the reads beside the query pass's collectives: not in the dense build (as its trunk's, below; at TP2, 2.00,
     * DFlash2 b1 19.91 -> 19.79 ms a step without them, b4 even; w293) */
    dc.prefetch    = (QWEN35_KTQ_MOE && m.g.world > 1 && !ctx->weight_prefetch_off) ? kPrefetchBytes : 0;
    dc.n_taps   = m.n_taps;
    dc.block    = ctx->max_spec + 1;
    {
        const long long tb = dflash_block(meta);
        if (m.tree && tb > 1) {
            dc.block      = tb;
            dc.tree_nodes = ctx->max_spec;
        }
    }
    dc.taps     = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
    dc.group    = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
    dc.sel_rank = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
    dc.sel_topk = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
    dc.causal   = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
    if (rad_meta_geti(meta, "draft.use_sliding_window", 0))
        dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                  rad_meta_geti(meta, "draft.sliding_window", 0));
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: the DFlash2 drafter states no selector geometry "
                        "(rank %lld, top_k %lld). Without it the block of drafts has no path "
                        "through it.\n", (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }
    if (dc.sel_topk > Dflash2::kRerankR) {
        fprintf(stderr, QWEN35_KTQ_TAG ": DFlash2 selector_top_k %lld exceeds ceiling %lld\n",
                (long long)dc.sel_topk, (long long)Dflash2::kRerankR);
        return RAD_E_UNSUPPORTED;
    }
    const long long trained = dflash_block(meta);
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: DFlash2's convolution masks the block position with "
                        "block_size - 1, so the query block has to be a power of two. This serve "
                        "asks for %d draft tokens, which makes it %lld; the checkpoint was trained "
                        "at %lld (%lld draft tokens).\n",
                ctx->max_spec, (long long)dc.block, trained, trained - 1);
        return RAD_E_UNSUPPORTED;
    }
    if (dg.max_tok < dc.block) {
        fprintf(stderr, QWEN35_KTQ_TAG ": DFlash2 max_tok %lld is smaller than block_size %lld\n",
                (long long)dg.max_tok, (long long)dc.block);
        return RAD_E_INVAL;
    }
    if (trained > 0 && trained != dc.block)
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld draft tokens) and runs at "
                    "%lld; it accepts less away from its trained block length",
                 trained, trained - 1, (long long)dc.block);
    const double escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    const double omul   = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    const double scap   = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    if (escale != 1.0 || omul != 1.0 || scap != 0.0) {
        fprintf(stderr, "radiance: this DFlash2 checkpoint scales its input embedding by %g and "
                        "its draft logits by %g, and soft-caps them at %g. None of the three is "
                        "implemented, and a drafter that ignored them would just accept less.\n",
                escale, omul, scap);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, &m.kv_draft));

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),    dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("df_cv"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.x       = decl_b(b, nm.f("df_x"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h       = decl_b(b, nm.f("df_h"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h2      = decl_b(b, nm.f("df_h2"),   dg.act_dtype, {qr, dg.n_embd});
    dw.coef    = decl_b(b, nm.f("df_coef"), dg.act_dtype, {qr, dc.coef_dim(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("df_q"),    dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("df_k"),    dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("df_v"),    dg.act_dtype, {qr, kvd});
    dw.attn    = decl_b(b, nm.f("df_attn"), dg.act_dtype, {qr, qd});
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn     = decl_b(b, nm.f("df_ffn"),  dg.act_dtype, {qr, dg.n_ff});
    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: a rotated int8 drafter takes widths in whole %lld-column scale groups; "
                        "this one is n_embd %lld, q %lld, n_ff %lld\n", (long long)dqg,
                (long long)dg.n_embd, (long long)qd, (long long)dg.n_ff);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq    = decl_b(b, nm.f("df_srcq"), dqt,
                        {dg.max_tok, dc.n_taps * dg.n_embd});
    dw.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32,
                        {dg.max_tok, dqs(dc.n_taps * dg.n_embd)});
    dw.cq      = decl_b(b, nm.f("df_cq"),   dqt,     {dg.max_tok, dg.n_embd});
    dw.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32, {dg.max_tok, dqs(dg.n_embd)});
    dw.h2q     = decl_b(b, nm.f("df_h2q"),  dqt,     {qr, dg.n_embd});
    dw.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32, {qr, dqs(dg.n_embd)});
    dw.atq     = decl_b(b, nm.f("df_atq"),  dqt,     {qr, qd});
    dw.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32, {qr, dqs(qd)});
    dw.ffq     = decl_b(b, nm.f("df_ffq"),  dqt,     {qr, dg.n_ff});
    dw.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32, {qr, dqs(dg.n_ff)});
    dw.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, dg.n_embd});
    dw.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    dw.dq      = decl_b(b, nm.f("df_dq"),   RAD_I8,  {sr, dg.n_embd});
    dw.ds      = decl_b(b, nm.f("df_ds"),   RAD_F32, {sr, 1});
    dw.dsum    = decl_b(b, nm.f("df_dsum"), RAD_F32, {dg.n_embd / 128, spad});
    dw.dlog    = decl_b(b, nm.f("df_dlog"), dg.act_dtype, {sr, Dflash2::head_rows(dg)});
    /* The rescoring head: logit_rerank reads fp8 or int8 rows and this trunk's head is ktqi, so
     * the container may carry its own copy, `dflash.rerank_head.weight`, made by the recipe from the checkpoint's
     * lm_head -- the original bf16 one, never the trunk's quantised output.weight (which is an import of its own) --
     * as `codes=i8 group=128 scale=f16 clamp=sym` or block fp8. Then the coarse head proposes kRerankR candidates and
     * the selector reads the best sel_topk by the exact logits, as qwen35_fp8 does against its fp8 head. Mapped for
     * every drafter and declared only when the recipe put it on one of those grids: a container without the line
     * writes no copy (a mapped name nobody declares is not written) and keeps the coarse head's scores. */
    {
        const char* rn = nm.f("dflash.rerank_head.weight");
        RAD_ARCH_TRY(map_copy(b, rn, nm.ckpt("lm_head.weight")));
        const uint32_t hd = weight_codes_dtype(b, rn, RAD_BF16);
        if ((hd == RAD_F8E4M3 || hd == RAD_I8) && (Dflash2::head_sharded(dg) || dg.world <= 1)) {
            m.df.w_lm  = decl_w(b, rn, hd, {dg.n_vocab, dg.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
            if (!m.df.w_lm) return RAD_E_INVAL;
            m.df.top_w = Dflash2::kRerankR;
        }
    }
    /* No copy and an ktqi head: ktqi_rerank rescores the candidates against the trunk's own
     * output.weight, read where ktqi_dense's layout put it (the same stored form, so no byte more of VRAM): the value
     * ktqi_dense's decode form -- what scores the verify rows -- writes at that row, to f32 rounding
     * (include/ktqi_rerank.h). Only where a kernel serves it (TP1, or TP2/TP4 when the draft head is
     * vocab-sharded); the test pin rerank_off (KtqTestPins) keeps the coarse head's own scores. */
    const bool dh_shard = Dflash2::head_sharded(dg);
    if (!m.df.w_lm) {
        const rad_op o = decl_ktqi_rerank(b, m.wt_head, m.g, sr, Dflash2::kRerankR,
                                          dh_shard, m.df.rr_w);
        if (o) {
            m.df.op_rr_ext = o;
            m.df.top_w = Dflash2::kRerankR;
        }
    }
    /* A trellis token table: the drafter embeds its block (the anchor and the mask tokens) through
     * embed_ktqi, the rows the trunk's own embedding gives, decoded exactly from the stored record -- the mask token's
     * row too, so no bf16 row is kept beside the trellis. */
    if (m.embed.host_table.active()) {
        m.df.emb_host = m.embed.host_table;
    } else if (m.embed.tok_m) {
        const rad_op o = KtqEmbed::decl_ktqi(b, m.g, qr, dw.x, m.embed.w_tok, m.embed.w_suh,
                                               m.embed.w_svh, m.embed.tok_m, m.embed.tok_cb,
                                               m.embed.tok_r16);
        if (!o) return RAD_E_INVAL;
        m.df.op_embed_ext = o;
        m.df.emb_w[0] = m.embed.w_tok;
        m.df.emb_w[1] = m.embed.w_suh;
        m.df.emb_w[2] = m.embed.w_svh;
    }
    if ((m.df.w_lm || m.df.op_rr_ext) && m.df.top_w < dc.sel_topk) return RAD_E_INVAL;
    const int64_t tw = m.df.w_lm || m.df.op_rr_ext ? m.df.top_w : dc.sel_topk;
    dw.cand    = decl_b(b, nm.f("df_cand"), RAD_I32, {sr, tw});
    dw.unary   = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, tw});
    if (dh_shard) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, tw, 2});
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * tw, 2});
    }
    if (m.df.op_rr_ext) {
        const rad_buf rd[2] = { dw.sel_h, dw.cand };
        const rad_buf wr[3] = { dw.cand, dw.unary, dw.dpair };
        rad_op_reads (b, m.df.op_rr_ext, rd, 2);
        rad_op_writes(b, m.df.op_rr_ext, wr, dh_shard ? 3 : 2);
    }
    const int64_t nodes = dc.tree_nodes > 0 ? dc.tree_nodes : dc.steps();
    dw.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, nodes});
    if (m.tree) {
        dc.tree      = true;
        dc.tree_temp = 1.25;
        dw.parents   = decl_b(b, nm.f("dflash_parents"), RAD_I32, {dg.max_seqs, nodes});
    }
    if (!dw.c || !dw.ck || !dw.cv || !dw.x || !dw.h || !dw.h2 || !dw.coef || !dw.q || !dw.k ||
        !dw.v || !dw.attn || !dw.gate_up || !dw.ffn || !dw.srcq || !dw.srcs || !dw.cq || !dw.cs ||
        !dw.h2q || !dw.h2s || !dw.atq || !dw.ats || !dw.ffq || !dw.ffs || !dw.sel_h || !dw.hp ||
        !dw.dq || !dw.ds || !dw.dsum || !dw.dlog || !dw.cand || !dw.unary || !dw.tokens ||
        (dh_shard && (!dw.dpair || !dw.dgath)) || (m.tree && !dw.parents))
        return RAD_E_INVAL;

    if (ctx->draft_coupling) {   /* --draft-coupling: as qwen35_fp8 (abi/rad_spechub.h) */
        if (!rad_op_declared(b, "dflash_couple_propose")) {
            fprintf(stderr, QWEN35_KTQ_TAG ": --draft-coupling on with DFlash2 requires "
                            "dflash_couple_propose\n");
            return RAD_E_UNSUPPORTED;
        }
        if (dc.steps() > RAD_MTP_COUPLE_MAX_ROUNDS || dc.sel_topk > RAD_DFLASH_COUPLE_MAX_K ||
            dc.sel_rank % RAD_DFLASH_EDGE_PARTS || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
            rad_note(b, "--draft-coupling on: DFlash2's coupled walk takes at most %d drafts, %d "
                        "candidates and a selector rank that is a multiple of %d up to %d",
                     RAD_MTP_COUPLE_MAX_ROUNDS, RAD_DFLASH_COUPLE_MAX_K, RAD_DFLASH_EDGE_PARTS,
                     RAD_DFLASH_COUPLE_MAX_R);
            return RAD_E_UNSUPPORTED;
        }
        dc.q_temp = 0.6;
        dw.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                 {dg.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
        dw.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                 {dc.steps(), dg.max_seqs, RAD_MTP_COUPLE_STATE_WORDS},
                                 RAD_BUF_PERSIST);
        if (!dw.couple_draws || !dw.couple_state) return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.embed.w_tok, "draft",
                              nm.ckpt("lm_head.weight"), dw));
    m.have_df = true;
    m.tree = m.df.cfg.tree;
    if (!m.tree && nodes != dc.steps()) {
        fprintf(stderr, "radiance: a DFlash2 tree of %lld nodes needs dflash_tree, which no library "
                        "serves here; the block's chain is %lld\n", (long long)nodes,
                (long long)dc.steps());
        return RAD_E_UNSUPPORTED;
    }

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = nodes;
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id",
                                                rad_meta_geti(meta, "draft.mask_token_id", -1));
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: this DFlash2 checkpoint declares no "
                        "dflash_config.mask_token_id, and every drafted position embeds it -- "
                        "there is nothing to run.\n");
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (m.tree) {
        RAD_ARCH_TRY(rad_drafter_tree(b, dw.parents));
        rad_note(b, "DFlash2 drafter: a tree of %lld nodes a step (softmax temperature %.3g) over "
                    "the lattice of its %lld-row block, verified in %lld rows", (long long)nodes,
                 dc.tree_temp, (long long)dc.block, (long long)nodes + 1);
    }
    if (m.df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, m.df.block_lo));

    rad_note(b, "DFlash2 drafter: %lld layers at absolute %d..%d, %lld heads / %lld kv x %lld, "
                "ffn %lld, %s attention with a %lld-token window, %d trunk tap(s); one forward "
                "proposes %lld tokens through the candidate selector; %s head, %s; block embedded by %s",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             m.n_taps, (long long)dc.steps(), m.df.head_i8 ? "int8" : "2-bit",
             m.df.w_lm ? "its top 32 rescored against dflash.rerank_head"
             : m.df.op_rr_ext ? "its top 32 rescored against output.weight itself (ktqi_rerank, no copy)"
                              : "its own scores (no rescoring head)",
             m.df.op_embed_ext ? "embed_ktqi (the trunk's trellis table)" : "embed_lookup");
    return RAD_OK;
}

/* One meta value by exact key, or null when the key is absent (the rad_meta_get* reads answer a default, not presence). */
static const char* meta_val(const RadModelMeta* m, const char* key) {
    if (!m || !key || !m->kv_key || !m->kv_val) return nullptr;
    for (int i = 0; i < m->n_kv; ++i)
        if (m->kv_key[i] && !std::strcmp(m->kv_key[i], key)) return m->kv_val[i];
    return nullptr;
}

/* The speculation depth the container's drafter supports, answered before declare (qwen35_fp8's probe): DFlash /
 * DFlash2 proposes its trained block in one pass, so the depth is block_size - 1 and fixed; the MTP head runs its
 * rounds serial, the depth capped at the family's 3; 0 without a drafter. A block_size under 2 that the meta states
 * is refused by name. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    *out = RadArchProbe{};
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->state_f16_ok = 1;
    out->control_vector_ok = 1;
    out->ckpt_snap_ok = 1;
    if (VisionTower::present(meta)) {
        const int64_t k = rad_meta_geti(meta, "vision_config.spatial_merge_size", 0);
        if (k > 0 && k <= INT64_MAX / k) out->enc_merge = k * k;
    }
    const int kind = dflash_kind(meta);
    if (kind == 2) {
        const char* bs_val = meta_val(meta, "draft.dflash_config.block_size");
        if (!bs_val) bs_val = meta_val(meta, "draft.block_size");
        const long long bs = dflash_block(meta);
        if (bs_val && *bs_val && bs < 2) {
            std::fprintf(stderr, "radiance: this DFlash2 checkpoint's draft.dflash_config.block_size is %s: "
                                 "a trained block is at least 2\n", bs_val);
            return RAD_E_FORMAT;
        }
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 7;
        out->draft_depth_fixed = 1;
#if !QWEN35_KTQ_MOE
        out->tree_pays = 1;
#endif
    } else if (kind == 1) {
        const char* bs_val = meta_val(meta, "draft.block_size");
        if (!bs_val) bs_val = meta_val(meta, "draft.dflash_config.block_size");
        const long long bs = dflash_block(meta);
        if (bs_val && *bs_val && bs < 2) {
            std::fprintf(stderr, "radiance: this DFlash checkpoint's block_size is %s: "
                                 "a trained block is at least 2\n", bs_val);
            return RAD_E_FORMAT;
        }
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
    } else if (meta_int2(meta, "qwen35.nextn_predict_layers", "mtp_num_hidden_layers", 0) > 0) {
        out->draft_depth = 3;
    }
    return RAD_OK;
}

#if !QWEN35_KTQ_MOE
/* the dense leg runs the head's feed-forward over the trunk's gate_up / ffn rows, so it serves the trunk's
 * intermediate_size only: refuse a head whose own mlp is wider (by name) */
static int mtp_ffn_width_ok(RadBuilder* b, const Geom& g, int l, const MlpKTQ::Src& s) {
    auto dim = [&](const char* name, int d) -> int64_t {
        RadEncoding enc{};
        int64_t sh[RAD_MAX_RANK] = {0};
        uint32_t rk = 0;
        if (!name || rad_weight_encoding(b, name, &enc, sh, &rk) != RAD_OK || rk != 2) return -1;
        return sh[d] > 0 ? sh[d] : -1;
    };
    char gu[96], dn[96];
    std::snprintf(gu, sizeof gu, "blk.%d.ffn_gate_up.weight", l);
    std::snprintf(dn, sizeof dn, "blk.%d.ffn_down.weight", l);
    int64_t ff_g = dim(gu, 0);
    ff_g = ff_g > 0 ? ff_g / 2 : dim(s.gate, 0);   /* the stacked entry is gate | up */
    int64_t ff_d = dim(dn, 1);
    if (ff_d < 0) ff_d = dim(s.down, 1);
    if ((ff_g > 0 && ff_g != g.n_ff_all) || (ff_d > 0 && ff_d != g.n_ff_all)) {
        fprintf(stderr, QWEN35_KTQ_TAG ": the MTP head's feed-forward (mtp.layers.0.mlp) is %lld wide at gate_proj and "
                        "%lld at down_proj; the dense leg serves the trunk's intermediate_size %lld only (it runs "
                        "over the trunk's gate_up and ffn rows)\n",
                (long long)ff_g, (long long)ff_d, (long long)g.n_ff_all);
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}
#endif

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int slot = rad_build_slot(ctx);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || (!ctx->shape_probe && (slot < 0 || slot >= MAX_SLOTS)))
        return RAD_E_INVAL;

    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[slot];
#if !QWEN35_KTQ_MOE
    if (!ctx->shape_probe && m.pipe_tbl) rad_dev_free(m.pipe_tbl, RAD_MEM_HOST_PINNED);
#endif
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
    KtqActScope act_scope(meta, QWEN35_KTQ_TAG);   /* the weights' activation modes (ktq_act.h keys) for decl_ktq_weight */
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom&  g  = m.g;
    Names& nm = m.nm;
    /* the model's kernel options (ktq_kernel_opts.h), from the trunk's dense weights: read by the shared helpers below */
    const KtqKernelOpts kopts = ktq_kernel_opts_build(
        b, QWEN35_KTQ_TAG, (int)g.n_layer,
        { "blk.%d.attn_qg.weight", "blk.%d.attn_k.weight", "blk.%d.attn_v.weight", "blk.%d.attn_output.weight",
          "blk.%d.ssm_qkv.weight", "blk.%d.ssm_z.weight", "blk.%d.ssm_ab.weight", "blk.%d.ssm_out.weight",
          "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight" },
        [&](const char* pattern, int l) { return nm.f(pattern, l); }, !ctx->shape_probe && ctx->rank == 0);
    KtqKernelOptsScope kopts_scope(&kopts);

#if QWEN35_KTQ_MOE
    /* ---- the routed build: a qwen35moe container whose experts the block reads at
     * expert_ktqi, format 15. The dense trunk above it (attention, GDN, embeddings, the
     * head) is this plugin's own; the dense MLP is not served. */
    if (meta->n_expert <= 0) {
        fprintf(stderr, "qwen35moe_ktq: needs a routed checkpoint and this one declares no "
                        "experts (num_experts %lld); that is qwen35\n", (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }
    /* Every linear of this build is an ktqi routed expert or a plain bf16 weight (the shared
     * expert's dense arm over the same normed input, the block's bf16 rails), so the block's
     * geometry rides its bf16 lines: no fused norm-and-quantiser (ext_in instead, the plugin
     * declares the norm), no activation code pair anywhere. */
    m.g.w_bf16 = true;
    {
        /* The routing geometry, read here so a refusal names the container's key
         * (qwen35_fp8.cpp's reads, the block's Config): `n_ff` is the expert's intermediate
         * width, moe_intermediate_size. */
        /* Width-shard every expert across ranks when world > 1, moe_intermediate_size divides
         * world * 128, and RADIANCE_EXPERTS_WHOLE is not "1". Otherwise fall back to expert
         * parallel (whole experts per rank). In both modes the router stays replicated
         * (n_expert_all) and the per-layer collective sums the partials. */
        const int64_t world = ctx->world_size > 1 ? ctx->world_size : 1;
        const int64_t rnk = ctx->rank > 0 ? ctx->rank : 0;
        const bool whole_env = experts_whole_env();
        const bool shard_w = world > 1 && g.n_ff_all % (world * RAD_SCALE_GROUP) == 0 && !whole_env;
        if (!shard_w && world > 1 && meta->n_expert % world) {
            fprintf(stderr, "qwen35moe_ktq: this model's %lld experts do not divide over %lld "
                            "ranks; expert parallel serves whole experts\n",
                    (long long)meta->n_expert, (long long)world);
            return RAD_E_UNSUPPORTED;
        }
        MoeQKTQ::Config& mc = m.moecfg;
        mc.n_expert     = shard_w ? meta->n_expert : meta->n_expert / world;
        mc.n_expert_all = meta->n_expert;
        mc.expert_base  = shard_w ? 0 : rnk * mc.n_expert;
        mc.top_k = meta->n_expert_used > 0 ? meta->n_expert_used
                                           : meta_int2(meta, "qwen35.expert_used_count",
                                                       "num_experts_per_tok", 0, nullptr);
        /* Per-rank expert width: g.n_ff_all / world when width-sharded, else full g.n_ff_all. */
        mc.n_ff_exp = shard_w ? g.n_ff_all / world : g.n_ff_all;
        if (world > 1)
            rad_note(b, "qwen35moe_ktq: routed experts %s (%lld experts/rank, ff=%lld/rank)",
                     shard_w ? "width-sharded" : "expert-parallel",
                     (long long)mc.n_expert, (long long)mc.n_ff_exp);
        mc.norm_topk = (int)meta_int2(meta, "qwen35.expert_weights_norm", "norm_topk_prob", 1,
                                      nullptr);
        mc.n_ff_shared = meta_int2(meta, "qwen35.expert_shared_feed_forward_length",
                                   "shared_expert_intermediate_size", 0, nullptr);
        /* The pass height (qwen35_fp8.cpp's): one pass at the shipped prefill chunk, sliced above. */
        const int64_t moe_rows = 2048;
        mc.rows = g.max_tok < moe_rows ? g.max_tok : moe_rows;
        if (mc.top_k <= 0 || mc.top_k > mc.n_expert_all) {
            fprintf(stderr, "qwen35moe_ktq: num_experts_per_tok %lld is not in [1, %lld] "
                            "(num_experts); the container must give num_experts_per_tok\n",
                    (long long)mc.top_k, (long long)mc.n_expert_all);
            return RAD_E_INVAL;
        }
        if (mc.n_expert < 2 || mc.n_expert % 2) {
            fprintf(stderr, "qwen35moe_ktq: num_experts %lld; the routed ops take an even "
                            "count, the two parity tables of a class each (rad_block_moe_q_ktq.h)\n",
                    (long long)mc.n_expert);
            return RAD_E_INVAL;
        }
        if (g.n_embd % 128 != 0 || g.n_ff_all % 128 != 0) {
            fprintf(stderr, "qwen35moe_ktq: hidden_size %lld and moe_intermediate_size %lld; "
                            "the routed ops read both in 128s (the ktqi MoE ABI's geometry)\n",
                    (long long)g.n_embd, (long long)g.n_ff_all);
            return RAD_E_INVAL;
        }
        if (mc.n_ff_shared < 0 || mc.n_ff_shared % 128 != 0) {
            fprintf(stderr, "qwen35moe_ktq: shared_expert_intermediate_size %lld is not a "
                            "whole number of 128s; the shared expert's rows read it so\n",
                    (long long)mc.n_ff_shared);
            return RAD_E_INVAL;
        }
        /* The shared weights stay whole on every rank (replicated); the compute slices its
         * columns and the block's per-layer collective adds the partial -- its Config's
         * [shared_lo, shared_hi) with `n_ff_shared` the slice's width. */
        if (world > 1 && mc.n_ff_shared % (128 * world) != 0) {
            fprintf(stderr, "qwen35moe_ktq: the shared expert's %lld columns do not divide into "
                            "128-blocks over %lld ranks\n",
                    (long long)mc.n_ff_shared, (long long)world);
            return RAD_E_INVAL;
        }
        mc.n_ff_shared_all = mc.n_ff_shared;
        if (world > 1) {
            mc.shared_lo = rnk * (mc.n_ff_shared / world);
            mc.shared_hi = mc.shared_lo + mc.n_ff_shared / world;
            mc.n_ff_shared = mc.n_ff_shared / world;
        }
        /* The experts' stored form, read from layer 0's first expert as qwen35moe_fp8 does, and
         * refused by name when it is not an ktqi record on mad: this build serves ktqi
         * experts only (the plain bf16 or fp8 families are their own builds). */
        {
            MoeQKTQ::Src ps{};
            RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "format",
                                            "model.language_model.layers.0.mlp.experts", &ps));
            /* the probe names the first expert this rank owns (the block's model numbering) */
            mc.probed_expert = mc.expert_base;
            RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, 0, ps, &mc));
        }
        if (mc.expert_bf16) {
            fprintf(stderr, "qwen35moe_ktq: experts are stored as plain bf16; convert with "
                            "the ktquant rule for the ktqi format\n");
            return RAD_E_UNSUPPORTED;
        }
        if (mc.expert_ktqi == 0) {
            fprintf(stderr, "qwen35moe_ktq: experts use an unsupported format; convert with "
                            "the ktquant rule to emit KTQ ktqi records\n");
            return RAD_E_UNSUPPORTED;
        }
    }
#else
    if (meta->n_expert > 0) {
        fprintf(stderr, "qwen35_ktq: refuses checkpoint with %lld experts (MoE)\n",
                (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }
#endif

    const int64_t interval = meta_int2(meta, "qwen35.full_attention_interval",
                                       "full_attention_interval", 4);

    if (interval <= 0) {
        fprintf(stderr, QWEN35_KTQ_TAG ": invalid full_attention_interval %lld\n", (long long)interval);
        return RAD_E_INVAL;
    }

    /* Check layer schedule if layer_types string is present in metadata */
    const char* layer_types = meta_text_gets(meta, "layer_types", nullptr);
    if (!layer_types) layer_types = meta_text_gets(meta, "text_config.layer_types", nullptr);
    RAD_ARCH_TRY(check_layer_schedule("qwen35", layer_types, g.n_layer, interval, {"full_attention"}));

    /* Trunk layers: the text layers. The vision tower and optional DFlash / DFlash2 / MTP drafters
     * are declared beside them below when the container carries them and the deployment asks for them. */
    m.n_main = g.n_layer;

    /* Norm eps and GEMM additions */
    g.wadd    = 1.0f;
    g.wadd_qk = 1.0f;
    const float final_wadd = 1.0f;

    /* Rotary width (partial_rotary_factor 0.25 -> 64) */
    m.n_rot = meta_int2(meta, "qwen35.rope.dimension_count", "rope_dimension_count", 0);
    if (m.n_rot <= 0) {
        double prf = rad_meta_getf(meta, "partial_rotary_factor", 0.0);
        if (!(prf > 0.0)) prf = rad_meta_getf(meta, "rope_parameters.partial_rotary_factor", 0.0);
        if (!(prf > 0.0)) prf = rad_meta_getf(meta, "text_config.partial_rotary_factor", 0.0);
        if (prf > 0.0) m.n_rot = (int64_t)(g.head_dim * prf);
        else m.n_rot = (int64_t)(g.head_dim * 0.25); /* default for Qwen3.5 */
    }
    if (m.n_rot <= 0 || m.n_rot > g.head_dim || (m.n_rot & 1)) {
        fprintf(stderr, QWEN35_KTQ_TAG ": invalid rotary width %lld (head_dim %lld)\n",
                (long long)m.n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(yarn_from(g, meta, "", m.n_rot));

    /* GDN geometry */
    GdnKTQ::Config& gc = m.gcfg;
    const int64_t n_head_k_all = meta_int2(meta, "qwen35.ssm.group_count", "linear_num_key_heads", 16);
    const int64_t n_head_v_all = meta_int2(meta, "qwen35.ssm.time_step_rank", "linear_num_value_heads", 48);
    gc.head_k     = meta_int2(meta, "qwen35.ssm.state_size", "linear_key_head_dim", 128);
    gc.head_v     = meta_int2(meta, "qwen35.ssm.value_head_dim", "linear_value_head_dim", 128);
    gc.conv_width = meta_int2(meta, "qwen35.ssm.conv_kernel", "linear_conv_kernel_dim", 4);
    if (gc.head_v <= 0) {
        const int64_t inner = meta_int2(meta, "qwen35.ssm.inner_size", "linear_inner_size", 0);
        if (inner > 0 && n_head_v_all > 0) gc.head_v = inner / n_head_v_all;
    }
    if (n_head_k_all <= 0 || n_head_v_all <= 0 || gc.head_k <= 0 || gc.head_v <= 0 || gc.conv_width <= 0) {
        fprintf(stderr, QWEN35_KTQ_TAG ": incomplete GDN parameters in metadata\n");
        return RAD_E_INVAL;
    }
    gc.chunk = 64;

    int s;
    if ((s = divide_or_fail(n_head_k_all, g.world, "linear_num_key_heads",   &gc.n_head_k)) < 0) return s;
    if ((s = divide_or_fail(n_head_v_all, g.world, "linear_num_value_heads", &gc.n_head_v)) < 0) return s;
    gc.n_head_v_all = n_head_v_all;   /* ssm_ab's a | b split: the rank's a / b column views within the full output */

    const int64_t q_dim    = g.q_dim();
    const int64_t kv_dim   = g.kv_dim();
    const int64_t v_dim    = gc.v_dim();

    /* KV groups */
    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype_i4r(ctx, RAD_BF16);
    if (fd.dtype == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
    const bool rotated_kv = rad_kvr_is_rot_kv(fd.dtype);
    if (rotated_kv && !rad_kv_i4r_hd_ok(g.head_dim)) {
        fprintf(stderr, QWEN35_KTQ_TAG ": --kv-cache-dtype %s requires power-of-2 head_dim in "
                        "[32, %d] (got head_dim=%lld); use i8 or bf16\n",
                rad_dtype_name(fd.dtype), RAD_KV_I4R_MAX_HD, (long long)g.head_dim);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t gqa_r = g.gqa();
    const bool rot_bs4 = rotated_kv && g.head_dim == 256 &&
                         (gqa_r == 4 || gqa_r == 6 || gqa_r == 8 || gqa_r == 12);
    const int64_t full_kv_block = rot_bs4 ? 4 : 0;
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    g.kv_dtype = rad_dtype_name(fd.dtype);

    RadKVGroupDecl sd{};
    sd.kind         = RAD_KV_LINEAR;
    sd.dtype        = ctx->state_dtype == RAD_F16 ? RAD_F16 : RAD_F32;
    if (sd.dtype == RAD_F16) rad_note(b, "GDN state cache f16 (--state-cache-dtype f16)");
    sd.n_head_kv    = gc.n_head_v;
    sd.state_dim[0] = gc.head_v;
    sd.state_dim[1] = gc.head_k;
    m.kv_state = rad_decl_kv_group(b, nm.f("kv_gdn_state"), &sd);
    if (m.kv_state)
        RAD_ARCH_TRY(rad_kv_group_head_span(b, m.kv_state, g.rank * gc.n_head_v, n_head_v_all));

    RadKVGroupDecl cd{};
    cd.kind       = RAD_KV_CONV;
    cd.dtype      = RAD_BF16;
    cd.n_head_kv  = 2 * gc.n_head_k + gc.n_head_v;
    cd.head_dim   = gc.head_k;
    cd.conv_width = gc.conv_width;
    m.kv_conv = rad_decl_kv_group(b, nm.f("kv_gdn_conv"), &cd);
    if (!m.kv_full || !m.kv_state || !m.kv_conv) return RAD_E_INVAL;

    /* The GDN's a/b (gate and beta) projections are plain bf16 in the checkpoint and in the
     * published KTQ exports, and the fused ssm_in (q|k|v|a|b) is not in 128s at this model, so
     * the block serves ssm_qkv ktq beside plain a/b. Their row counts are not in the geometry
     * (48 and 128 at 27B): map every GDN layer's a/b (the buffer plan needs them before the
     * layer loop) and read the source extents.
     *
     * A layer may instead hold them as one trellis weight, ssm_ab: a's rows, b's, then the first rows of a
     * again up to a multiple of 128 (the quantizer's LDLQ takes 128s; the padding is stored and its outputs unread),
     * one row per value head each. It is mapped for every GDN layer; a layer whose ssm_ab is an ktqi weight (a
     * recipe line at convert, the container's entry at load) serves it, every other its plain a / b. A stock int8 ssm_ab
     * (ktq_i8_encoding) is served the same way, in an int8 qkv / z group (KtqI8In). */
    const int64_t ab_pair = 2 * n_head_v_all;
    const int64_t ab_rows = (ab_pair + 127) / 128 * 128;
    m.ab_rows.assign((size_t)g.n_layer, 0);
    int64_t n_fused = 0, n_plain = 0, l_plain = -1;
    for (int l = 0; l < (int)g.n_layer; ++l) {
        if (is_full_attention(l, interval)) continue;
        const char* in_a = nm.ckpt("model.language_model.layers.%d.linear_attn.in_proj_a.weight", l);
        const char* in_b = nm.ckpt("model.language_model.layers.%d.linear_attn.in_proj_b.weight", l);
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_a.weight", l), in_a));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_b.weight", l), in_b));
        if (ab_rows - ab_pair <= n_head_v_all) {   /* the padding is a's first rows: at most all of them */
            if (ab_rows > ab_pair)
                RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_ab.weight", l),
                                      { { in_a, 0, n_head_v_all }, { in_b, 0, n_head_v_all }, { in_a, 0, ab_rows - ab_pair } }));
            else
                RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_ab.weight", l), { { in_a, 0, n_head_v_all }, { in_b, 0, n_head_v_all } }));
            RadEncoding enc{};
            int64_t sh[RAD_MAX_RANK] = {0};
            uint32_t rk = 0;
            if (rad_weight_encoding(b, nm.f("blk.%d.ssm_ab.weight", l), &enc, sh, &rk) == RAD_OK &&
                (ktqi_encoding_is(&enc) || ktq_i8_encoding(enc))) {
                if (rk != 2 || sh[0] != ab_rows || sh[1] != g.n_embd) {
                    fprintf(stderr, QWEN35_KTQ_TAG ": blk.%d.ssm_ab is [%lld, %lld]; a | b | padding is [%lld, %lld]\n", l,
                            (long long)sh[0], (long long)sh[1], (long long)ab_rows, (long long)g.n_embd);
                    return RAD_E_SHAPE;
                }
                /* At world > 1 the weight serves whole on every rank (decl_ktq_weight; its GEMM is 128 rows
                 * and the rank's a / b rows are not a slice of the trellis record): the block reads its
                 * v heads' gate and beta as column views of the full output. */
                m.ab_rows[(size_t)l] = ab_rows;
                ++n_fused;
                continue;
            }
        }
        ++n_plain;
        if (l_plain < 0) l_plain = l;
    }
    gc.a_rows = gc.b_rows = n_head_v_all / g.world;   /* per rank: one row per v head, row-sharded with them */
    if (n_plain > 0) {
        RadEncoding enc{};
        int64_t sh[RAD_MAX_RANK] = {0};
        uint32_t rk = 0;
        RAD_ARCH_TRY(rad_weight_encoding(b, nm.f("blk.%d.ssm_a.weight", (int)l_plain), &enc, sh, &rk));
        if (rk != 2 || sh[0] <= 0 || sh[1] != g.n_embd) {
            fprintf(stderr, QWEN35_KTQ_TAG ": in_proj_a is not [rows, n_embd] in the checkpoint\n");
            return RAD_E_FORMAT;
        }
        if (sh[0] % g.world != 0) {
            fprintf(stderr, QWEN35_KTQ_TAG ": in_proj_a's %lld rows do not split over %d ranks\n", (long long)sh[0], g.world);
            return RAD_E_UNSUPPORTED;
        }
        gc.a_rows = sh[0] / g.world;   /* per rank: one row per v head, row-sharded with them */
        RAD_ARCH_TRY(rad_weight_encoding(b, nm.f("blk.%d.ssm_b.weight", (int)l_plain), &enc, sh, &rk));
        if (rk != 2 || sh[0] <= 0 || sh[1] != g.n_embd) {
            fprintf(stderr, QWEN35_KTQ_TAG ": in_proj_b is not [rows, n_embd] in the checkpoint\n");
            return RAD_E_FORMAT;
        }
        if (sh[0] % g.world != 0) {
            fprintf(stderr, QWEN35_KTQ_TAG ": in_proj_b's %lld rows do not split over %d ranks\n", (long long)sh[0], g.world);
            return RAD_E_UNSUPPORTED;
        }
        gc.b_rows = sh[0] / g.world;   /* per rank: one row per v head, row-sharded with them */
        if (n_fused > 0 && (gc.a_rows * g.world != n_head_v_all || gc.b_rows * g.world != n_head_v_all)) {
            fprintf(stderr, QWEN35_KTQ_TAG ": in_proj_a / in_proj_b are %lld / %lld rows, not one a value head (%lld): "
                            "ssm_ab's split would not be theirs\n", (long long)gc.a_rows, (long long)gc.b_rows,
                    (long long)n_head_v_all);
            return RAD_E_FORMAT;
        }
    }
    if (n_fused > 0)
        rad_note(b, QWEN35_KTQ_TAG ": %lld GDN layer(s) serve a | b as one trellis weight (ssm_ab, %lld rows), %lld plain a / b",
                 (long long)n_fused, (long long)ab_rows, (long long)n_plain);

    /* Activation buffers */
    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    m.b_cast_on = HcCastRoute::declare_mask(b, nm.f("cast_on"), g, ctx->cvec);
    m.b_h       = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
#if !QWEN35_KTQ_MOE
    /* Inherit pipe_on from a validated live slot during shape_probe so Engine::probe_arena_levels()
     * at max_tok < kPipeMinRows keeps identical buffer declarations (pipe_cu), while never indexing
     * g_model[slot] when slot is an out-of-range sentinel or uninitialized. */
    const bool has_cvec_ctrl = m.b_proj_on != 0 || m.b_cast_on != 0 ||
                               (ctx->cvec && hc_cast_softshield_layer(ctx->cvec) >= 0);
    m.cvec_has_pid = (ctx->cvec && ((ctx->cvec->cast_flags & kCastFlagPid) != 0));
    const bool live_slot = slot >= 0 && slot < MAX_SLOTS &&
                           g_model[slot].g.max_tok > 0 && g_model[slot].g.world == g.world;
    if (ctx->shape_probe && live_slot) {
        m.pipe_on = g_model[slot].pipe_on && !has_cvec_ctrl;
    } else {
        m.pipe_on = g.world == 2 && g.max_tok >= kPipeMinRows && !has_cvec_ctrl;
    }
    if (m.pipe_on) {
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_h));
        m.b_pipe_cu = decl_b(b, nm.f("pipe_cu"), RAD_I32, {4});
        if (!m.b_pipe_cu) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_pipe_cu));
    }
#endif
    /* Media: the vision tower (rad_block_vit.h, bf16) and the scatter of its rows into x (MediaRows), as qwen35_bf16
     * declares them, when the deployment asked for media and the container carries the tower's weights -- not only its
     * config: a container packed text-only (an older build of this plugin, or a recipe without the tower) keeps the
     * checkpoint's vision_config. The tower's own gate (gate_weights: the stem's map, then its encoding, which convert
     * answers from the checkpoint and load from the container) decides, so it is declared here, ahead of the trunk
     * (the stock archs declare it last; its encoder pass runs alone and hands its rows over through the engine's media
     * staging, so the order only moves its activations in the arena plan), and MediaRows follows its answer. */
    if (VisionTower::present(meta) && ctx->max_enc_patches > 0) {
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer + 64, false, true));
        m.media = m.vit.on;
        if (!m.media)
            rad_note(b, QWEN35_KTQ_TAG ": vision_config names a tower this container does not carry; serving text only");
    }
    if (m.media) RAD_ARCH_TRY(m.mrows.declare(b, g.max_tok, g.n_embd, m.b_x));

    m.b_qg      = decl_b(b, nm.f("attn_qg"),  g.act_dtype, {g.max_tok, g.n_head, 2 * g.head_dim});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_v       = decl_b(b, nm.f("attn_v"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.b_gate    = decl_b(b, nm.f("attn_gate"),g.act_dtype, {g.max_tok, q_dim});
    m.b_attn    = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});

    m.b_in      = decl_b(b, nm.f("gdn_in"),   g.act_dtype, {g.max_tok, gc.conv_dim()});
    if (n_plain > 0) {
        m.b_ga  = decl_b(b, nm.f("gdn_a"),    g.act_dtype, {g.max_tok, gc.a_rows});
        m.b_gb  = decl_b(b, nm.f("gdn_b"),    g.act_dtype, {g.max_tok, gc.b_rows});
    }
    if (n_fused > 0)
        m.b_gab = decl_b(b, nm.f("gdn_ab"),   g.act_dtype, {g.max_tok, ab_rows});
    m.b_z       = decl_b(b, nm.f("gdn_z"),    g.act_dtype, {g.max_tok, v_dim});
    m.b_gq      = decl_b(b, nm.f("gdn_q"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gk      = decl_b(b, nm.f("gdn_k"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gv      = decl_b(b, nm.f("gdn_v"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
    m.b_gdec    = decl_b(b, nm.f("gdn_g"),    RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_beta    = decl_b(b, nm.f("gdn_beta"), RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_kkt     = decl_b(b, nm.f("gdn_kkt"),  RAD_BF16,    {g.max_tok, gc.n_head_v, gc.chunk});
    m.b_go      = decl_b(b, nm.f("gdn_o"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
#if QWEN35_KTQ_MOE
    /* the routed arm's planes (qwen35_fp8.cpp's names; the block's wire): the routing
     * step-tall, the routed planes a pass tall, the shared expert's step-tall; the histogram
     * PERSIST (its only reader is rad_route_report, not a declared op, so liveness would see it
     * dead the moment moe_scatter wrote it). No egu / eff / moe planes: the ktqi branch of the
     * block's pass reads none (it gathers the routed delta into h), and the shared arm rides the
     * bf16 rails. */
    {
        const MoeQKTQ::Config& mc = m.moecfg;
        const int64_t R = g.max_tok, K = mc.rows * mc.top_k;
        m.b_rlogits = decl_b(b, nm.f("moe_logits"), g.act_dtype, {R, mc.n_expert_all});
        m.b_eids    = decl_b(b, nm.f("moe_ids"),    RAD_I32,     {R, mc.top_k});
        m.b_ew      = decl_b(b, nm.f("moe_w"),      g.act_dtype, {R, mc.top_k});
        m.b_sorted  = decl_b(b, nm.f("moe_sorted"), RAD_I32,     {K});
        m.b_eoff    = decl_b(b, nm.f("moe_off"),    RAD_I32,     {mc.n_expert + 1});
        m.b_ecnt    = decl_b(b, nm.f("moe_cnt"),    RAD_I32,     {mc.n_expert},
                             RAD_BUF_PERSIST);
        m.b_edn     = decl_b(b, nm.f("moe_down"),   g.act_dtype, {K, g.n_embd});
        if (mc.n_ff_shared > 0) {
            m.b_sgu   = decl_b(b, nm.f("shexp_gate_up"), g.act_dtype, {R, 2 * mc.n_ff_shared});
            m.b_sff   = decl_b(b, nm.f("shexp_ffn"),     g.act_dtype, {R, mc.n_ff_shared});
            m.b_sout  = decl_b(b, nm.f("shexp_out"),     g.act_dtype, {R, g.n_embd});
            m.b_sgate = decl_b(b, nm.f("shexp_gate"),    g.act_dtype, {R, 1});
        }
    }
#else

    m.b_mlp_gate_up = decl_b(b, nm.f("mlp_gate_up"), g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn      = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    if (!m.b_mlp_gate_up || !m.b_ffn) return RAD_E_INVAL;
#endif
    if (!m.b_x || !m.b_h || !m.b_qg || !m.b_k || !m.b_v || !m.b_q || !m.b_gate || !m.b_attn ||
        !m.b_in || !m.b_z || !m.b_gq || !m.b_gk || !m.b_gv || !m.b_gdec || !m.b_beta ||
        !m.b_kkt || !m.b_go || (n_plain > 0 && (!m.b_ga || !m.b_gb)) ||
        (n_fused > 0 && !m.b_gab))
        return RAD_E_INVAL;
#if QWEN35_KTQ_MOE
    if (!m.b_rlogits || !m.b_eids || !m.b_ew || !m.b_sorted || !m.b_eoff || !m.b_ecnt || !m.b_edn ||
        (m.moecfg.n_ff_shared > 0 && (!m.b_sgu || !m.b_sff || !m.b_sout || !m.b_sgate)))
        return RAD_E_INVAL;
#endif

    /* AQ's widest row: the routed build has no dense MLP site -- the attention norm's three
     * planes, o's, and the GDN's / gate_up's two measure the row (the routed experts read the
     * bf16 input directly, no AQ site; the shared expert's dense arm is plain bf16 too) */
    m.aq.name  = nm.f("aq");
    m.aq.rows  = g.max_tok;
#if QWEN35_KTQ_MOE
    m.aq.width = ktq_aq_row_width({ { g.n_embd, 3 }, { 2 * g.n_embd, 1 }, { gc.v_dim(), 1 }, { q_dim, 1 } });
#else
    m.aq.width = ktq_aq_row_width({ { g.n_embd, 3 }, { 2 * g.n_embd, 1 }, { gc.v_dim(), 1 }, { g.n_ff, 1 }, { q_dim, 1 } });
#endif
    m.aq.name_xb  = nm.f("aq_xb");   /* the decode band's (mad, form xb) */
    m.aq.rows_xb  = std::min<int64_t>(g.max_tok, KTQI_AQ_XB_ISSUE_ROWS);
#if QWEN35_KTQ_MOE
    m.aq.width_xb = ktq_aq_xb_row_width({ { g.n_embd, 3 }, { 2 * g.n_embd, 1 }, { gc.v_dim(), 1 }, { q_dim, 1 } });
#else
    m.aq.width_xb = ktq_aq_xb_row_width({ { g.n_embd, 3 }, { 2 * g.n_embd, 1 }, { gc.v_dim(), 1 }, { g.n_ff, 1 }, { q_dim, 1 } });
#endif

    m.b_hout    = decl_b(b, nm.f("h_out"),    g.act_dtype, {g.max_logit_rows, g.n_embd});
    if (!m.b_hout) return RAD_E_INVAL;

    /* The DFlash / DFlash2 drafter's taps, only when the container carries the drafter and the deployment
     * speculates with a draft head enabled (rad_ctx_draft_head: off under --spec-ngram / --draft-head off,
     * on during speculative serve and rad-convert): one residual row per tap, copied by `cast` into its column
     * slice after the layer. Declared before the layers, so dflash_src is live from the first tap's write. */
    const bool draft_on = rad_ctx_draft_head(ctx) != 0;
    if (draft_on) {
        if (dflash_kind(meta) > 0) {
            const char* aux = rad_meta_gets(meta, "draft.aux_hidden_state_layer_ids", nullptr);
            if (aux) {
                int raw[Model::MAX_TAPS];
                const int m_aux = parse_layer_ids(aux, m.n_main + 1, raw, Model::MAX_TAPS);
                m.n_taps = 0;
                for (int i = 0; i < m_aux; ++i) {
                    if (raw[i] < 1) {
                        fprintf(stderr, QWEN35_KTQ_TAG ": DFlash drafter taps aux hidden state 0, "
                                        "the embedding, which no trunk layer outputs\n");
                        return RAD_E_UNSUPPORTED;
                    }
                    m.tap_layer[m.n_taps++] = raw[i] - 1;
                }
            } else {
                const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
                if (!ids) ids = rad_meta_gets(meta, "draft.target_layer_ids", nullptr);
                m.n_taps = parse_layer_ids(ids, m.n_main, m.tap_layer, Model::MAX_TAPS);
            }
            if (draft_on && m.n_taps > 0) {
                m.b_dfsrc = decl_b(b, nm.f("dflash_src"), g.act_dtype, {g.max_tok, (int64_t)m.n_taps * g.n_embd});
                m.op_tap = rw(b, RAD_OP(b, "cast",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                                  RAD_NOWEIGHTS),
                              {m.b_x}, {m.b_dfsrc});
                if (!m.b_dfsrc || !m.op_tap) return RAD_E_INVAL;
            }
        }
    }

    /* Vocabulary edges */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("model.language_model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.language_model.embed_tokens.weight")));

    /* The token table as the container holds it: the checkpoint's bf16 (embed_lookup, sharded by
     * vocabulary rows), or codebook-quantised under fwht128 (recipe: `token_embd.weight rtn table=<2^B
     * values> group=128 scale=bf16 transform=fwht128 rule=search`) for embed_tq, which every rank reads whole
     * (so it is declared at the full n_vocab_all, not the rank's vocab shard). */
    int tok_bits = 0, tok_m = 0, tok_cb = 0, tok_r16 = 0;
    KtqHostTable tok_host{};
    rad_weight w_tok = 0, w_tok_scale = 0, w_tok_table = 0, w_tok_suh = 0, w_tok_svh = 0;
    {
        RadEncoding te{};
        const bool known = weight_enc(b, nm.f("token_embd.weight"), &te);
        if (known && rad_enc_is(&te, "affine") &&
            rad_enc_find(&te, "table") >= 0 && rad_enc_fwht(&te) == 128) {
            const int ic = rad_enc_find(&te, "codes");
            tok_bits = ic >= 0 ? (int)rad_dtype_bits(te.plane[ic].dtype) : 0;
            if (tok_bits < 1 || tok_bits > 8) return RAD_E_DTYPE;
        } else if (known && ktqi_encoding_is(&te)) {
            /* recipe: `token_embd.weight ktqi src=<the embedding's level> codebook=mad [rows=r16]` */
            int st = 0;
            int64_t er = 0, ec = 0;
            if (ktqi_encoding_read_r16(&te, &tok_m, &tok_cb, &st, &er, &ec, &tok_r16) != RAD_OK || st ||
                er != g.n_vocab_all || ec != g.n_embd) {
                fprintf(stderr, QWEN35_KTQ_TAG ": token_embd is ktqi but not a [%lld, %lld] unstacked table (mad, any rate in "
                                "1/8 steps): refused at load\n", (long long)g.n_vocab_all, (long long)g.n_embd);
                return RAD_E_FORMAT;
            }
        } else if (known && KtqHostTable::probe(te, g.n_vocab_all, g.n_embd)) {
            RAD_ARCH_TRY(tok_host.declare_weights(
                b, nm, nm.f("token_embd.weight"), "token_embd", g.n_vocab_all, g.n_embd, te));
            w_tok = tok_host.w0;
        }
    }
    if (tok_host.active()) {
        /* weights declared by tok_host.declare_weights above */
    } else if (tok_bits) {
        const char* src = nm.f("token_embd.weight");
        char cdt[4];
        std::snprintf(cdt, sizeof cdt, "u%d", tok_bits);
        w_tok = decl_view(b, nm.f("token_embd.codes"), src, "codes", rad_dtype_parse(cdt),
                          {g.n_vocab_all, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        w_tok_scale = decl_view(b, nm.f("token_embd.scale"), src, "scale", RAD_BF16,
                                {g.n_vocab_all, g.n_embd / 128}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        w_tok_table = decl_view(b, nm.f("token_embd.table"), src, "table", RAD_F32,
                                {1, (int64_t)1 << tok_bits}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        if (!w_tok || !w_tok_scale || !w_tok_table) return RAD_E_INVAL;
    } else if (tok_m) {   /* the trellis as stored: every rank reads the whole table, as embed_tq's */
        const char* src = nm.f("token_embd.weight");
        w_tok = decl_view(b, nm.f("token_embd.record"), src, "record", RAD_U32,
                          {g.n_vocab_all / 16, ktqi_row_words(g.n_embd, tok_m)}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                          grp_model());
        w_tok_suh = decl_view(b, nm.f("token_embd.suh"), src, "suh", RAD_F16, {1, g.n_embd},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        w_tok_svh = decl_view(b, nm.f("token_embd.svh"), src, "svh", RAD_F16, {g.n_vocab_all, 1},
                              RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        if (!w_tok || !w_tok_suh || !w_tok_svh) return RAD_E_INVAL;
    } else {
        w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                       RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        if (!w_tok) return RAD_E_INVAL;
    }
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    if (!m.w_out_norm) return RAD_E_INVAL;

    /* LM Head projection. An R16 ktqi head (the release heads: the rows stored permuted) cannot be
     * row-sharded -- a rank's vocab slice is not a slice of the stored rows -- so decl_ktq_weight serves it
     * whole on every rank at world > 1 (wt_head.replicated); the engine's whole-vocab logits layout then
     * reads rank 0 only (KLD) and every rank samples the same full distribution (serve). */
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, g.n_embd,
                                  RAD_SHARD_ROW, grp_model(), 0, nullptr, &m.wt_head, g.world));
    if (m.wt_head.is_i8) {   /* the trunk's int8 groups only: the head writes f32 logits, which gemm_nt_q does not */
        fprintf(stderr, "radiance: " QWEN35_KTQ_TAG ": 'output.weight' is an int8 weight; the head is served as a ktqi or "
                        "bf16 weight\n");
        return RAD_E_FORMAT;
    }
    const int64_t head_vocab = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
    m.b_logits  = decl_b(b, nm.f("logits"),   RAD_F32,     {g.max_logit_rows, head_vocab});
    if (!m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    RAD_ARCH_TRY(m.embed.declare(b, g, g.max_tok, m.b_x, w_tok, w_tok_scale, w_tok_table, tok_bits,
                                 w_tok_suh, w_tok_svh, tok_m, tok_cb, tok_r16, m.media, 1.0,
                                 tok_host.active() ? &tok_host : nullptr, nm.f("x_host")));

    /* ktq_fuse.h qk: the rope table and its fill, declared before the layers that read it; without a fill the
     * attention blocks keep their norm + rope + store chain. Its band is the fused prologue's (ktq_qk_rows). */
    if (ktq_fuse_on(KTQ_FUSE_QK) && rad_op_declared(b, "qk_norm_rope_gate_kv_store") &&
        rad_op_declared(b, "rope_table")) {
        m.b_rope_cs = decl_b(b, nm.f("rope_cs"), RAD_F32, {ktq_rope_rows(g), m.n_rot}, RAD_BUF_PERSIST);
        m.op_rope_cs = rw(b, decl_rotary(b, g, "rope_table",
                                 RAD_PARAMS(RAD_RANGE("M", 1, ktq_qk_rows(g)), RAD_INT("rot", m.n_rot),
                                            RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                            RAD_STR("dtype", "f32")),
                                 RAD_NOWEIGHTS),
                          {}, {m.b_rope_cs});
    }

    /* Trunk layers */
    AttnGatedKTQ::Wire aw{};
    aw.x = m.b_x; aw.h = m.b_h; aw.qg = m.b_qg; aw.k = m.b_k; aw.v = m.b_v;
    aw.q = m.b_q; aw.gate = m.b_gate; aw.attn = m.b_attn; aw.aq = &m.aq;
    aw.cos_sin = m.op_rope_cs ? m.b_rope_cs : 0;

    GdnKTQ::Wire gw{};
    gw.x = m.b_x; gw.h = m.b_h; gw.in = m.b_in; gw.a = m.b_ga; gw.b = m.b_gb; gw.ab = m.b_gab; gw.z = m.b_z;
    gw.q = m.b_gq; gw.k = m.b_gk; gw.v = m.b_gv;
    gw.gdec = m.b_gdec; gw.beta = m.b_beta; gw.kkt = m.b_kkt; gw.o = m.b_go; gw.aq = &m.aq;

#if QWEN35_KTQ_MOE
    /* the routed arm's wire (the block's field set the ktqi build serves): the bf16 h carries
     * the block's normed input in x alone -- this build declares no activation code pair -- and
     * the block gathers the routed delta into it, the residual add its own op (add_out). x is
     * the stream; the shared expert rides the block's dense arm; the PERSIST histogram above. */
    MoeQKTQ::Wire mow{};
    mow.x = m.b_x; mow.h.x = m.b_h;
    mow.logits = m.b_rlogits; mow.ids = m.b_eids; mow.ew = m.b_ew;
    mow.sorted = m.b_sorted; mow.eoff = m.b_eoff; mow.ecnt = m.b_ecnt;
    mow.edn = m.b_edn;
    mow.sgu = m.b_sgu; mow.sff.x = m.b_sff; mow.sout = m.b_sout; mow.sgate = m.b_sgate;
#else
    MlpKTQ::Wire mw{};
    mw.x = m.b_x; mw.h = m.b_h; mw.gate_up = m.b_mlp_gate_up; mw.ffn = m.b_ffn; mw.aq = &m.aq;
#endif

    m.defer_add = ktq_fuse_on(KTQ_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm");

    m.layers.resize((size_t)m.n_main);
#if QWEN35_KTQ_MOE
    m.norms.resize((size_t)m.n_main);
#endif
    const long long tb = dflash_block(meta);
    const long long tree_chain = (tb > 1 ? tb : 8) - 1;
    const bool tree_want = ctx->max_spec > tree_chain && m.n_taps > 0 &&
                           dflash_kind(meta) == 2 && ctx->draft_tree != 0 && !ctx->draft_coupling;
    if (ctx->draft_coupling && ctx->draft_tree != 0 && ctx->max_spec > tree_chain &&
        m.n_taps > 0 && dflash_kind(meta) == 2)
        rad_note(b, "DFlash2 tree: --draft-coupling on uses chain verification");
    bool tree_all = tree_want;
    for (int64_t l = 0; l < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.full = is_full_attention(l, interval) ? 1 : 0;
        lay.attn.kv_block = full_kv_block;
        lay.attn.tree = lay.gdn.tree = tree_want;
        lay.attn.pf_rows = kPrefetchStepRows;
        lay.gdn.pf_rows = kPrefetchStepRows;
#if !QWEN35_KTQ_MOE
        lay.attn.ar_overlap = lay.gdn.ar_overlap = m.pipe_on ? 1 : 0;
#endif
        const bool want_arn = QWEN35_KTQ_MOE != 0 && m.defer_add && l > 0;
        /* the dense trunk at TP2: each block's input norm takes the block before's all-reduce and add as one
         * ar_rmsnorm at the rows its AQ site does not take (arn_at; issued by step) */
        const bool dense_arn = QWEN35_KTQ_MOE == 0 && m.defer_add && g.world == 2;

        const char* pre = "model.language_model.layers";
        if (lay.full) {
            AttnGatedKTQ::Src as{};
            as.norm   = nm.ckpt("%s.%lld.input_layernorm.weight",     pre, (long long)l);
            as.qg     = nm.ckpt("%s.%lld.self_attn.q_proj.weight",    pre, (long long)l);
            as.k      = nm.ckpt("%s.%lld.self_attn.k_proj.weight",    pre, (long long)l);
            as.v      = nm.ckpt("%s.%lld.self_attn.v_proj.weight",    pre, (long long)l);
            as.q_norm = nm.ckpt("%s.%lld.self_attn.q_norm.weight",    pre, (long long)l);
            as.k_norm = nm.ckpt("%s.%lld.self_attn.k_norm.weight",    pre, (long long)l);
            as.o      = nm.ckpt("%s.%lld.self_attn.o_proj.weight",    pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                          want_arn || (dense_arn && l > 0), dense_arn));
        } else {
            GdnKTQ::Src gs{};
            gs.norm     = nm.ckpt("%s.%lld.input_layernorm.weight",           pre, (long long)l);
            gs.in_qkv   = nm.ckpt("%s.%lld.linear_attn.in_proj_qkv.weight",   pre, (long long)l);
            gs.in_z     = nm.ckpt("%s.%lld.linear_attn.in_proj_z.weight",     pre, (long long)l);
            gs.conv1d   = nm.ckpt("%s.%lld.linear_attn.conv1d.weight",        pre, (long long)l);
            gs.a_log    = nm.ckpt("%s.%lld.linear_attn.A_log",                pre, (long long)l);
            gs.dt_bias  = nm.ckpt("%s.%lld.linear_attn.dt_bias",              pre, (long long)l);
            gs.out_norm = nm.ckpt("%s.%lld.linear_attn.norm.weight",          pre, (long long)l);
            gs.out      = nm.ckpt("%s.%lld.linear_attn.out_proj.weight",      pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_conv));
            GdnKTQ::Config lc = gc;
            lc.ab_rows = m.ab_rows[(size_t)l];
            RAD_ARCH_TRY(lay.gdn.declare(b, nm, g, lc, (int)l, m.kv_state, m.kv_conv, gw, gs,
                                         want_arn || (dense_arn && l > 0), dense_arn));
        }
        if (tree_want && !(lay.full ? lay.attn.op_attn_tree : lay.gdn.op_cr_tree))
            tree_all = false;

        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long)l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1));
        RAD_ARCH_TRY(lay.cast_route.declare(b, nm.f("blk.%lld.cast_route", (long long)l), g, l,
                                            ctx->cvec, m.b_cast_on, m.b_x, 1));
        RAD_ARCH_TRY(lay.cast_add.declare(b, nm.f("blk.%lld.cast_add", (long long)l), g, l,
                                          ctx->cvec, m.b_cast_on, m.b_x, 1));
#if QWEN35_KTQ_MOE
        /* the routed layer: the plugin's norm leg (ext_in, Src::norm null -- the block reads h
         * already normed), then the block over the routed experts and the shared arm */
        MoeNorm& mn = m.norms[(size_t)l];
        {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", (int)l),
                                  nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
            mn.w = decl_w(b, nm.f("blk.%d.ffn_norm.weight", (int)l), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer((int)l));
            mn.op_norm = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(mn.w)),
                           {m.b_x}, {m.b_h});
            mn.op_addnorm = decl_addnorm(b, g, g.wadd, mn.w, m.b_x, m.b_h);
            mn.op_arn = m.defer_add ? decl_ar_rmsnorm(b, g, mn.w, m.b_h, m.b_x, m.b_h) : 0;
            mn.op_add = rw(b, RAD_OP(b, "add",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                          {m.b_x, m.b_h}, {m.b_x});
            if (!mn.w || !mn.op_norm || !mn.op_add) return RAD_E_INVAL;
            if (mn.op_arn && m.defer_add) {
                if (lay.full) lay.attn.ar_out = true;
                else          lay.gdn.ar_out = true;
            }
        }
        MoeQKTQ::Src ms{};
        ms.cfg    = m.moecfg;
        ms.router = nm.ckpt("%s.%lld.mlp.gate.weight",                    pre, (long long)l);
        RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "layer",
                                        nm.ckpt("%s.%lld.mlp.experts", pre, (long long)l), &ms));
        if (m.moecfg.n_ff_shared > 0) {
            ms.shared      = nm.ckpt("%s.%lld.mlp.shared_expert",             pre, (long long)l);
            ms.shared_gate = nm.ckpt("%s.%lld.mlp.shared_expert_gate.weight", pre, (long long)l);
        }
        {
            const bool fold = false;   /* ext_in: the plugin's norm owns the fold */
            bool tap = false;
            for (int t = 0; t < m.n_taps; ++t) tap = tap || m.tap_layer[t] == (int)l;
            const bool add_out = !(m.defer_add && !tap && !lay.steered());
            lay.moe.sh_down_first_lo = 2;
            lay.moe.sh_down_first_hi = 32;
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, (int)l, mow, ms, fold, add_out));
        }
#else
        MlpKTQ::Src ms{};
        ms.norm = nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l);
        ms.gate = nm.ckpt("%s.%lld.mlp.gate_proj.weight",            pre, (long long)l);
        ms.up   = nm.ckpt("%s.%lld.mlp.up_proj.weight",              pre, (long long)l);
        ms.down = nm.ckpt("%s.%lld.mlp.down_proj.weight",            pre, (long long)l);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, dense_arn));
        if (m.pipe_on && g.world > 1)
            lay.op_ar_mlp_ov = decl_all_reduce_overlap(b, g, m.b_h, 1);
#endif
    }
    if (tree_want && !tree_all)
        rad_note(b, "DFlash2 tree: no library serves tree attention or GDN tree fold for every layer; proposing a chain");
    m.tree = tree_all && !ctx->draft_coupling;

    /* Final norm and gather */
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", final_wadd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.b_h});
    m.op_final_addnorm = decl_addnorm(b, g, final_wadd, m.w_out_norm, m.b_x, m.b_h);
    if (m.defer_add)   /* the last block's add, when the final norm is not served fused */
        m.op_final_add = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {m.b_x, m.b_h}, {m.b_x});
#if QWEN35_KTQ_MOE
    for (int64_t l = 0; l + 1 < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        if (lay.moe.op_add) continue;
        const Layer& nx = m.layers[(size_t)l + 1];
        const rad_op nx_arn = nx.full ? nx.attn.op_arn : nx.gdn.op_arn;
        if (nx_arn) {
            lay.moe.ar_out = true;
            lay.moe.ar_out_take = rad::ktq::kArOutExact;
        }
    }
    if (m.defer_add && !m.layers.empty() && !m.layers.back().moe.op_add && final_wadd == g.wadd) {
        m.op_final_arn = decl_ar_rmsnorm(b, g, m.w_out_norm, m.b_h, m.b_x, m.b_h);
        if (m.op_final_arn) {
            m.layers.back().moe.ar_out = true;
            m.layers.back().moe.ar_out_take = rad::ktq::kArOutExact;
        }
    }
#else
    if (m.defer_add && g.world == 2 && final_wadd == g.wadd)   /* the last block's all-reduce and add (step) */
        m.op_final_arn = decl_ar_rmsnorm(b, g, m.w_out_norm, m.b_h, m.b_x, m.b_h);
#endif

    /* The weight reads beside the decode collectives and the delta net's out projection. The dense trunk declares none:
     * on R9700s (2.00 file, w293) every byte read there cost its GEMVs time and bought none back -- at TP2 12 MB beside
     * each all-reduce +0.94 ms a batch-1 step (+1.4 ms with DFlash2), 4 MB +0.19, 1 MB +-0, the out projection's 8 MB
     * +0.36; at TP1 the out projection's +0.43 ms. (The trunk's decode GEMVs read their weights nontemporally,
     * KTQR4D_NT, which may be why a line read ahead does not help them.) */
    if (QWEN35_KTQ_MOE && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        for (int64_t l = 0; l < m.n_main; ++l) {
            Layer& lay = m.layers[(size_t)l];
            if (!lay.full && !lay.gdn.wt_out.is_ktq) {
                lay.gdn.op_pf_out   = decl_prefetch(b, lay.gdn.wt_out.pf_weight(),
                                                    lay.gdn.wt_out.pf_bytes(kGdnOutPrefetchBytes));
                lay.gdn.pf_out_rows = kPrefetchStepRows;
                lay.gdn.pf_out_seqs = kGdnOutPrefetchSeqs;
            }
            if (g.world > 1) {
                const bool attn_folded = (lay.full ? lay.attn.ar_out : lay.gdn.ar_out) && g.wire_exact;
                if (!attn_folded) {
#if QWEN35_KTQ_MOE
                    const rad_weight ffn_w = lay.moe.sh_gu_ktq
                                                 ? (lay.moe.wt_sh_gu.is_ktq ? (rad_weight)0
                                                                            : lay.moe.wt_sh_gu.pf_weight())
                                                 : lay.moe.sh_gate_up.w;
                    const int64_t ffn_b = lay.moe.sh_gu_ktq
                                              ? lay.moe.wt_sh_gu.pf_bytes(kPrefetchBytes)
                                              : kPrefetchBytes;
#else
                    const rad_weight ffn_w = lay.mlp.wt_gate_up.is_ktq ? (rad_weight)0
                                                                       : lay.mlp.wt_gate_up.pf_weight();
                    const int64_t ffn_b = lay.mlp.wt_gate_up.pf_bytes(kPrefetchBytes);
#endif
                    if (ffn_w) {
                        if (lay.full) {
                            lay.attn.pf_w  = ffn_w;
                            lay.attn.op_pf = decl_prefetch(b, lay.attn.pf_w, ffn_b);
                        } else {
                            lay.gdn.pf_w  = ffn_w;
                            lay.gdn.op_pf = decl_prefetch(b, lay.gdn.pf_w, ffn_b);
                        }
                    }
                }
                bool ffn_folded = false;
#if QWEN35_KTQ_MOE
                ffn_folded = lay.moe.ar_out && g.wire_exact;
#endif
                if (!ffn_folded && l + 1 < m.n_main) {
                    const Layer& nx = m.layers[(size_t)l + 1];
                    const KtqDenseWeight& nx_wt = nx.full ? nx.attn.wt_qg : nx.gdn.wt_in;
                    if (!nx_wt.is_ktq) {
                        lay.pf_next_w  = nx_wt.pf_weight();
                        lay.op_pf_next = decl_prefetch(b, lay.pf_next_w,
                                                       nx_wt.pf_bytes(kPrefetchBytes));
                    }
                }
            }
        }
    }
    /* ktq_fuse.h qk: no fill when no attention layer's prologue resolved (the MTP head's prologue joins
     * the count where it declares, below) */
    bool qk_any = false;
    for (const Layer& lay : m.layers) qk_any = qk_any || (lay.full && lay.attn.op_qk_kv);

    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.b_h}, {m.b_hout});
#if !QWEN35_KTQ_MOE
    if (!m.layers.empty() && m.layers.back().full) {
        const int64_t R = g.max_logit_rows, qd = g.q_dim();
        m.b_fv_x    = decl_b(b, nm.f("fv_x"),    g.act_dtype, {R, g.n_embd});
        m.b_fv_attn = decl_b(b, nm.f("fv_attn"), g.act_dtype, {R, qd});
        if (!m.b_fv_x || !m.b_fv_attn) return RAD_E_INVAL;
        auto gather = [&](int64_t n, rad_buf src, rad_buf dst) {
            return rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                      {src}, {dst});
        };
        auto copy = [&](int64_t n, rad_buf src, rad_buf dst) {
            return rw(b, RAD_OP(b, "cast",
                            RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", n),
                                       RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                            RAD_NOWEIGHTS),
                      {src}, {dst});
        };
        m.op_fv_gx = gather(g.n_embd, m.b_x, m.b_fv_x);
        m.op_fv_ga = gather(qd, m.b_attn, m.b_fv_attn);
        m.op_fv_cx = copy(g.n_embd, m.b_fv_x, m.b_x);
        m.op_fv_ca = copy(qd, m.b_fv_attn, m.b_attn);
        m.op_fv_ch = copy(g.n_embd, m.b_h, m.b_hout);
        const int last = (int)m.layers.size() - 1;
        bool tapped = false;
        for (int t = 0; t < m.n_taps; ++t) tapped = tapped || m.tap_layer[t] == last;
        m.fv_on = m.op_fv_gx && m.op_fv_ga && m.op_fv_cx && m.op_fv_ca && m.op_fv_ch &&
                  rad_op_resolved(b, m.op_fv_gx) && rad_op_resolved(b, m.op_fv_ga) && rad_op_resolved(b, m.op_fv_cx) &&
                  rad_op_resolved(b, m.op_fv_ca) && rad_op_resolved(b, m.op_fv_ch) && !tapped &&
                  !m.layers.back().steered();
    }
#endif

    /* LM Head projection */
    /* An unquantized head writes the f32 logits buffer: logits_gemm, as in the bf16 arch (gemm_nt's output is the
     * activation dtype, which would leave bf16 bytes in an f32 buffer). The issue call is the same for both. */
    if (m.wt_head.is_ktq)
        m.op_logits = decl_ktq_proj(b, g.max_logit_rows, head_vocab, g.n_embd, g.dtype, m.wt_head, m.b_hout, m.b_logits);
    else
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                        RAD_INT("n_vocab", g.n_vocab),
                                        RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.wt_head.w_bf16)),
                         {m.b_hout}, {m.b_logits});
    if (!m.op_final_norm || !m.op_gather || !m.op_logits || (m.defer_add && !m.op_final_add))
        return RAD_E_INVAL;
    /* The replicated R16 head split over the ranks at decode heights: rank r takes stored rows [r V / world, (r + 1) V /
     * world) (whole 128-row column blocks), an R16 weight of its own -- its outputs are runs of V / 8 / world vocabulary
     * rows, one in each eighth of the vocabulary -- and all_gather (row = the run) interleaves the ranks' runs into
     * the natural order. The same column blocks and sums as the whole head, so the same logits. */
    if (m.wt_head.is_ktqi && m.wt_head.replicated && m.wt_head.r16 && g.world > 1) {
        const int64_t V = g.n_vocab_all, Vr = V / g.world;
        if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
            const int64_t rows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
            m.b_logits_span = decl_b(b, nm.f("logits_span"), RAD_F32, {rows, Vr});
            if (!m.b_logits_span) return RAD_E_INVAL;
            m.op_logits_span = decl_ktq_proj_span(b, rows, Vr, g.n_embd, m.wt_head, g.rank * Vr, V,
                                                  m.b_hout, m.b_logits_span);
            const rad_op og = RAD_OP_OPT(b, "all_gather",
                                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                                    RAD_RANGE("numel", Vr, rows * Vr),
                                                    RAD_STR("dtype", "f32"), RAD_INT("row", Vr / 8)),
                                         RAD_NOWEIGHTS);
            m.op_logits_gather = (og && rad_op_resolved(b, og))
                                     ? rw(b, og, {m.b_logits_span}, {m.b_logits}) : 0;
            /* optional: without a served span or gather every rank computes the whole head, as before */
            if (m.op_logits_span && m.op_logits_gather && rad_op_resolved(b, m.op_logits_span))
                m.head_span_rows = rows;
            else
                m.op_logits_span = m.op_logits_gather = 0;
        }
    }

    /* The DFlash / DFlash2 drafter at absolute layers n_main.. of its own KV group (n_taps > 0 only when the container
     * names a DFlash drafter and max_spec is positive). It embeds its block through the target's token table, read
     * as a bf16 table, or an ktqi trellis one through embed_ktqi (op_embed_ext): a table-quantised one
     * (embed_tq) is refused by name. */
    if (draft_on && m.n_taps > 0) {
        const int df_kind = dflash_kind(meta);
        if (m.embed.tok_bits) {
            fprintf(stderr, QWEN35_KTQ_TAG ": the %s drafter embeds through the bf16 or ktqi token table; this "
                            "container's token_embd is table-quantised (embed_tq, %d bits) -- convert it to speculate\n",
                    df_kind == 2 ? "DFlash2" : "DFlash", m.embed.tok_bits);
            return RAD_E_UNSUPPORTED;
        }
        if (df_kind == 2) {
            RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m, (int)m.n_main));
        } else if (df_kind == 1) {
            if (m.embed.host_table.active()) {
                fprintf(stderr, QWEN35_KTQ_TAG ": DFlash (v1) does not support %s token_embd; "
                                "use DFlash2 or MTP\n", m.embed.host_table.form());
                return RAD_E_UNSUPPORTED;
            }
            if (ctx->draft_coupling != 0) {
                fprintf(stderr, QWEN35_KTQ_TAG ": --draft-coupling on is not supported with DFlash (v1); "
                                "use DFlash2 or MTP, or disable --draft-coupling\n");
                return RAD_E_UNSUPPORTED;
            }
            Dflash1KTQ::Trunk dt{};
            dt.n_taps      = m.n_taps;
            dt.escale      = 1.0;
            dt.src         = m.b_dfsrc;
            dt.w_tok       = m.embed.w_tok;
            dt.tok_src     = nm.ckpt("lm_head.weight");
            dt.tok_src_alt = nm.ckpt("model.language_model.embed_tokens.weight");
            dt.base_layer  = (int)m.n_main;
            dt.wt_head     = &m.wt_head;
            dt.tok_m       = m.embed.tok_m;
            dt.tok_cb      = m.embed.tok_cb;
            dt.tok_r16     = m.embed.tok_r16;
            dt.w_tok_suh   = m.embed.w_suh;
            dt.w_tok_svh   = m.embed.w_svh;
            RAD_ARCH_TRY(Dflash1KTQ::declare_drafter(b, meta, ctx, nm, m.g, dt, &m.df1, &m.kv_draft));
            m.have_df1 = true;
        }
    }

    /* ---- the MTP drafter (rad_block_mtp_ktq.h), the stock qwen35 household: declared only when
     * the container carries the head and the deployment speculates, never beside the DFlash2
     * drafter (its one-forward-a-block beats one-a-token here, the stock's exclusivity at
     * qwen35_fp8.cpp:1355), and after the trunk's tail ops -- a drafter before them shares a trunk
     * buffer with one of the head's, correct output and zero acceptance -- plus the serial
     * drafter row for the engine. The virtual layer's naming is the recipe's: everything with a
     * trunk shape at the index n_main (the container rows blk.<n_main>.*),
     * the head's own trees under mtp.*. Its feed-forward is the trunk's kind: in the routed build
     * its experts use the trunk's moecfg split (width-sharded or expert-parallel), in the dense build an MlpKTQ at the
     * trunk's width. */
    {
        const int64_t nextn = meta_int2(meta, "qwen35.nextn_predict_layers",
                                        "mtp_num_hidden_layers", 0);
        if (nextn > 1) {
            fprintf(stderr, QWEN35_KTQ_TAG ": nextn_predict_layers %lld: the build serves the one MTP "
                            "layer (mtp.layers.0, a serial drafter); everything it reads names that scope\n",
                    (long long)nextn);
            return RAD_E_UNSUPPORTED;
        }
        if (nextn > 0 && draft_on && m.n_taps == 0) {
            if (m.embed.tok_bits) {
                fprintf(stderr, QWEN35_KTQ_TAG ": the MTP head embeds through the bf16 or ktqi token table; "
                                "this container's token_embd is table-quantised (embed_tq, %d bits) -- "
                                "convert it to speculate\n",
                        m.embed.tok_bits);
                return RAD_E_UNSUPPORTED;
            }
            MtpHead::Wire tw{};
            tw.src    = m.b_h;      /* the trunk's hidden, the step just run */
            tw.h      = m.b_h;      /* the head's ffn leg norms into it (the shared working normed buffer) */
            tw.logits = m.b_logits; /* the shared whole-vocab logits rows */
            tw.attn   = aw;         /* x replaced inside the block: the head's own stream */
#if QWEN35_KTQ_MOE
            tw.mlp    = mow;        /* the routed row and shared-arm buffers stay the trunk's, dead by draft time */
#else
            tw.mlp    = mw;         /* the trunk's gate_up / ffn rows and AQ planes, dead by draft time */
#endif
            tw.coupled = ctx->draft_coupling != 0;

            MtpHead::Src ts{};
            ts.fc                 = nm.ckpt("mtp.fc.weight");
            ts.norm               = nm.ckpt("mtp.norm.weight");
            ts.pre_norm_hidden    = nm.ckpt("mtp.pre_fc_norm_hidden.weight");
            ts.pre_norm_embedding = nm.ckpt("mtp.pre_fc_norm_embedding.weight");
            ts.ffn_norm           = nm.ckpt("mtp.layers.0.post_attention_layernorm.weight");
            ts.attn.norm   = nm.ckpt("mtp.layers.0.input_layernorm.weight");
            ts.attn.qg     = nm.ckpt("mtp.layers.0.self_attn.q_proj.weight");
            ts.attn.k      = nm.ckpt("mtp.layers.0.self_attn.k_proj.weight");
            ts.attn.v      = nm.ckpt("mtp.layers.0.self_attn.v_proj.weight");
            ts.attn.q_norm = nm.ckpt("mtp.layers.0.self_attn.q_norm.weight");
            ts.attn.k_norm = nm.ckpt("mtp.layers.0.self_attn.k_norm.weight");
            ts.attn.o      = nm.ckpt("mtp.layers.0.self_attn.o_proj.weight");
#if QWEN35_KTQ_MOE
            ts.mlp.cfg    = m.moecfg;   /* the head's own experts follow the trunk's moecfg split */
            ts.mlp.router = nm.ckpt("mtp.layers.0.mlp.gate.weight");
            RAD_ARCH_TRY(moe_qktq_expert_sources(b, nm, "mtp", nm.ckpt("mtp.layers.0.mlp.experts"), &ts.mlp));
            if (m.moecfg.n_ff_shared > 0) {
                ts.mlp.shared      = nm.ckpt("mtp.layers.0.mlp.shared_expert");
                ts.mlp.shared_gate = nm.ckpt("mtp.layers.0.mlp.shared_expert_gate.weight");
            }
#else
            ts.mlp.gate = nm.ckpt("mtp.layers.0.mlp.gate_proj.weight");
            ts.mlp.up   = nm.ckpt("mtp.layers.0.mlp.up_proj.weight");
            ts.mlp.down = nm.ckpt("mtp.layers.0.mlp.down_proj.weight");
            RAD_ARCH_TRY(mtp_ffn_width_ok(b, g, (int)m.n_main, ts.mlp));
#endif

            /* one more layer of the trunk's full-attention group, at the absolute index n_main:
             * a draft round writes its K and V at the trunk token's slot, so a rejected draft is
             * overwritten, not rolled back (the stock's bind, qwen35_fp8.cpp:1445) */
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)m.n_main, m.kv_full));
            m.mtp.attn.kv_block = full_kv_block;
            RAD_ARCH_TRY(m.mtp.declare(b, nm, g, (int)m.n_main, m.kv_full, m.n_rot, m.embed.w_tok,
                                       m.wt_head, head_vocab, final_wadd, tw, ts));
            m.have_mtp = true;

            /* the head's own embed op, the trunk's table through the head's e buffer */
            if (m.media) RAD_ARCH_TRY(m.mrows_mtp.declare(b, g.max_tok, g.n_embd, m.mtp.w.e));
            RAD_ARCH_TRY(m.embed_mtp.declare(b, g, g.max_tok, m.mtp.w.e, m.embed.w_tok, 0, 0, 0,
                                             m.embed.w_suh, m.embed.w_svh, m.embed.tok_m,
                                             m.embed.tok_cb, m.embed.tok_r16, m.media, 1.0,
                                             m.embed.host_table.active() ? &m.embed.host_table : nullptr,
                                             nm.f("mtp_e_host")));

            /* serial drafter: max_spec dependent passes, each embedding the last one's proposal.
             * Coupled mode reads column 0 of didx (pitch 8); uncoupled proposes through the
             * ordinary sampler chain (proposal 0, pitch 1). */
            RadDrafterDecl dd{};
            dd.name           = "mtp";
            dd.kind           = RAD_DRAFT_SERIAL;
            dd.depth          = ctx->max_spec;
            dd.proposal       = tw.coupled ? m.mtp.w.didx : 0;
            dd.proposal_pitch = tw.coupled ? MtpHead::kCoupleTopR : 1;
            dd.mask_token     = -1;
            RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
        }
    }
    qk_any = qk_any || m.mtp.attn.op_qk_kv;
    if (!qk_any) m.op_rope_cs = 0;

#if !QWEN35_KTQ_MOE
    m.fv_on = m.fv_on && !m.have_mtp && !m.have_df1;   /* both drafters read the trunk's final rows */
    if (m.fv_on) rad_note(b, QWEN35_KTQ_TAG ": FV-A3: past its K / V the last layer runs on a step's output rows only");
#endif

    return RAD_OK;
}

#if !QWEN35_KTQ_MOE
/* The host test's FV-A3 switch (qwen35_ktq_test.cpp: its step counts assume every row through the last layer). Its own
 * internal-linkage flag, not a KtqTestPins field: ktq_test_pins() is one process-wide object shared by every loaded
 * plugin build, so a field one build adds reads past an older build's object. */
static bool& fv_test_off() {
    static bool off = false;
    return off;
}

/* FV-A3 (Model::fv_on): this step runs its last layer past K / V on its output rows only. Without output rows the
 * layer stores K / V by store_kv, which takes the unfused rotary path: the step's fused qk_kv rows keep the whole layer. */
static bool fv_takes(const Model& m, const Layer& l, const RadBatch* batch) {
    if (!m.fv_on || !l.full || fv_test_off()) return false;
    const int64_t T = batch->n_tok, R = batch->n_out;
    if (R >= T || R > m.g.max_logit_rows || (R > 0 && (!batch->out_ids || batch->lora_slot != nullptr)))
        return false;
    if (R == 0 && l.attn.op_qk_kv && T <= l.attn.qk_rows && !rope_mixed(batch)) return false;
    return true;
}

template <class F>
static void pipe_on1(RadCtx* c, const F& issue) {
    rad_lane(c, 1);
    rad_lane_join(c, 0, 1);
    issue();
    rad_lane(c, 0);
}

static void pipe_wait1(RadCtx* c) { rad_lane_join(c, 1, 0); }

static void pipe_boundary(RadCtx* c, const Model& m, int64_t s, int64_t r0, int64_t n) {
    const Geom& g = m.g;
    const int64_t li = s / 2;
    const Layer& l = m.layers[(size_t)li];
    if (s % 2 == 0) {
        if (l.full) l.attn.issue_ar_add(c, r0, n);
        else        l.gdn.issue_ar_add(c, r0, n);
        return;
    }
    const rad_op ar = l.op_ar_mlp_ov ? l.op_ar_mlp_ov : l.mlp.op_ar;
    if (ar)
        RAD_ISSUE_N(c, ar, n * g.n_embd, brow_slice(m.b_h, r0, n, g.n_embd), RAD_NONE);
    if (l.mlp.op_add)
        RAD_ISSUE_N(c, l.mlp.op_add, n, brow_slice(m.b_x, r0, n, g.n_embd),
                    brow_slice(m.b_h, r0, n, g.n_embd), brow_slice(m.b_x, r0, n, g.n_embd));
    if (li + 1 == (int64_t)m.layers.size()) {
        RAD_ISSUE_N(c, m.op_final_norm, n, brow_slice(m.b_x, r0, n, g.n_embd),
                    RAD_W(m.w_out_norm), brow_slice(m.b_h, r0, n, g.n_embd));
    }
}

static void pipe_taps(RadCtx* c, const Model& m, int64_t li, int64_t r0, int64_t n) {
    for (int t = 0; t < m.n_taps; ++t) {
        if (m.tap_layer[t] != (int)li) continue;
        RAD_ISSUE_N(c, m.op_tap, n, brow_slice(m.b_x, r0, n, m.g.n_embd),
                    bcol_at(m.b_dfsrc, r0, (int64_t)m.n_taps * m.g.n_embd,
                            (int64_t)t * m.g.n_embd, m.g.n_embd, n));
    }
}

static void pipe_mlp_piece(RadCtx* c, const Model& m, const Layer& l, int64_t r0, int64_t n) {
    const Geom& g = m.g;
    const KtqAq* aqi = l.mlp.aq_in.issue_rows(c, r0, n);
    if (!aqi)
        RAD_ISSUE_N(c, l.mlp.op_norm, n, brow_slice(m.b_x, r0, n, g.n_embd),
                    RAD_W(l.mlp.w_norm), brow_slice(m.b_h, r0, n, g.n_embd));
    l.mlp.i8_in.issue_rows(c, r0, n);
    issue_ktq_proj_rows(c, l.mlp.op_gate_up, n, r0, l.mlp.wt_gate_up, m.b_h, g.n_embd,
                        m.b_mlp_gate_up, 2 * g.n_ff, aqi);
    const KtqAq* aqd = l.mlp.aq_down.issue_rows(c, r0, n);
    if (!aqd)
        RAD_ISSUE_N(c, l.mlp.op_act, n, brow_slice(m.b_mlp_gate_up, r0, n, 2 * g.n_ff),
                    brow_slice(m.b_ffn, r0, n, g.n_ff));
    l.mlp.i8_down.issue_rows(c, r0, n);
    issue_ktq_proj_rows(c, l.mlp.op_down, n, r0, l.mlp.wt_down, m.b_ffn, g.n_ff,
                        m.b_h, g.n_embd, aqd);
}

struct PipeHand {
    RadCtx*      c = nullptr;
    const Model* m = nullptr;
    int64_t      T = 0, s = 0;
};

static void pipe_hand(void* u, int64_t r0, int64_t n) {
    const PipeHand& h = *static_cast<const PipeHand*>(u);
    pipe_wait1(h.c);
    if (h.s >= 2) {
        const int64_t R = pipe_rows(h.T);
        pipe_taps(h.c, *h.m, h.s / 2 - 1, R, h.T - R);
    }
    pipe_on1(h.c, [&] { pipe_boundary(h.c, *h.m, h.s, r0, n); });
}

static const int32_t* pipe_ready(RadCtx* c, const RadBatch* batch, Model& m, bool* failed) {
    const int64_t T = batch->n_tok;
    if (!m.pipe_on || !m.b_pipe_cu || T < kPipeMinRows || T > m.g.max_tok ||
        batch->phase != RAD_PHASE_PREFILL)
        return nullptr;
    if (m.cvec_has_pid && (batch->n_tok_decode > 0 || batch->control_vector != 0))
        return nullptr;
    auto serial = [&](const char* why) -> const int32_t* {
        if (!m.pipe_serial_noted && m.g.rank == 0)
            fprintf(stderr, "radiance: %s: a %lld-row prefill step runs serially: %s\n",
                    QWEN35_KTQ_TAG, (long long)T, why);
        m.pipe_serial_noted = true;
        return nullptr;
    };
    if (batch->control_vector != 0) return serial("control vector is active");
    if (batch->ckpt_cut > 0 && batch->ckpt_cut < T) return serial("checkpoint cut inside step");
    if (batch->n_seq != 1 || batch->n_seq_decode != 0) return serial("more than one sequence");
    if (!batch->positions) return serial("no positions");
    if (rope_mixed(batch) || batch->n_mm_rows > 0) return serial("media rows in the step");
    int32_t* d = (int32_t*)rad_buf_ptr(c, m.b_pipe_cu);
    if (!d) {
        rad_step_fail(c, QWEN35_KTQ_TAG ": the pipelined prefill's bounds have no storage");
        *failed = true;
        return nullptr;
    }
    const int64_t R = pipe_rows(T);
    ArPieces pc{};
    pc.rows = R; pc.done = pipe_hand; pc.cu = d; pc.in_ready = true;
    for (const Layer& l : m.layers) {
        if (!(l.full ? l.attn.takes_pieces(batch, &pc) : l.gdn.takes_pieces(batch, &pc)))
            return serial(l.full ? "an attention block cannot run in pieces"
                                 : "a delta-net block cannot run in pieces");
        if (!(l.full ? l.attn.op_ar_ov : l.gdn.op_ar_ov) || !l.op_ar_mlp_ov)
            return serial("a block declares no overlap all-reduce");
    }
    if (!m.pipe_tbl_tried) {
        m.pipe_tbl_tried = true;
        const int64_t n = m.g.max_tok + 1;
        m.pipe_tbl = (int32_t*)rad_dev_alloc(3 * n * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
        if (m.pipe_tbl) {
            for (int64_t t = 0; t < n; ++t) {
                m.pipe_tbl[3 * t]     = 0;
                m.pipe_tbl[3 * t + 1] = (int32_t)pipe_rows(t);
                m.pipe_tbl[3 * t + 2] = (int32_t)t;
            }
        }
    }
    if (!m.pipe_tbl ||
        rad_memcpy_async(d, m.pipe_tbl + 3 * T, 3 * (int64_t)sizeof(int32_t), rad_stream(c)) !=
            RAD_OK) {
        rad_step_fail(c, QWEN35_KTQ_TAG ": the pipelined prefill's piece bounds could not be put "
                         "on the card");
        *failed = true;
        return nullptr;
    }
    return d;
}

static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* pcu) {
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, R = pipe_rows(T);
    const int64_t L = (int64_t)m.layers.size();
    if (!m.pipe_noted) {
        m.pipe_noted = true;
        if (g.rank == 0)
            fprintf(stderr, "radiance: %s: prefill steps of one sequence from %lld rows are "
                            "pipelined: two pieces, block boundaries on the second lane\n",
                    QWEN35_KTQ_TAG, (long long)kPipeMinRows);
    }

    m.embed.issue_embed(c, batch, T);
    /* pipe_ready() guarantees text-only prefill (n_mm_rows == 0). Unsharded embeddings
     * (embed_ktqi, embed_tq, host tables) already hold identical full rows on every rank;
     * reducing them via a media-declared op_ar would double the embedding (x + x = 2 * x). */
    const bool unsharded_embed = m.embed.tok_bits || m.embed.tok_m || m.embed.host_table.active();
    if (m.embed.op_ar && !unsharded_embed) {
        pipe_on1(c, [&] {
            RAD_ISSUE_N(c, m.embed.op_ar, T * g.n_embd, brows(m.b_x, T), RAD_NONE);
        });
        pipe_wait1(c);
    }
    if (m.op_rope_cs && T <= ktq_qk_rows(g) && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_rope_cs, T, rope_pos1(batch, T), RAD_B(m.b_rope_cs));

    for (int64_t li = 0; li < L; ++li) {
        const Layer& l = m.layers[(size_t)li];
        PipeHand h{c, &m, T, 2 * li};
        ArPieces pc{};
        pc.rows = R; pc.done = pipe_hand; pc.u = &h; pc.cu = pcu; pc.in_ready = true;
        if (l.full) l.attn.step_pieces(c, batch, &pc);
        else        l.gdn.step_pieces(c, batch, &pc);
        if (pc.handed != 1) {
            rad_step_fail(c, QWEN35_KTQ_TAG ": a mixer did not run its two pieces in a pipelined "
                             "prefill step");
            return;
        }
        pipe_wait1(c);
        pipe_on1(c, [&] { pipe_boundary(c, m, 2 * li, R, T - R); });
        pipe_mlp_piece(c, m, l, 0, R);
        pipe_wait1(c);
        pipe_on1(c, [&] { pipe_boundary(c, m, 2 * li + 1, 0, R); });
        pipe_mlp_piece(c, m, l, R, T - R);
        pipe_wait1(c);
        pipe_taps(c, m, li, 0, R);
        pipe_on1(c, [&] { pipe_boundary(c, m, 2 * li + 1, R, T - R); });
    }
    pipe_wait1(c);
    if (L > 0) pipe_taps(c, m, L - 1, R, T - R);

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_h, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
            issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.b_hout, m.b_logits_span);
            RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * (g.n_vocab_all / g.world),
                        brows(m.b_logits_span, batch->n_out), brows(m.b_logits, batch->n_out));
        } else {
            issue_ktq_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, m.b_logits);
        }
    }
}
#endif

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    const int slot = rad_slot(c);
    if (rank < 0 || rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS) {
        rad_step_fail(c, QWEN35_KTQ_TAG ": rank or slot out of range");
        return;
    }
    Model& m = g_model[slot];
    if (!m.embed.op) {
        rad_step_fail(c, QWEN35_KTQ_TAG ": model is not declared");
        return;
    }

    /* An encoder pass runs only the vision tower (RadBatch::enc). */
    if (batch->enc) {
        if (!m.media) {
            rad_step_fail(c, QWEN35_KTQ_TAG ": vision encoder step requested on a text-only model");
            return;
        }
        m.vit.step(c, batch);
        return;
    }
    /* A drafter pass runs only the drafter: positive the query pass (the whole block), negative the context pass
     * (the committed tokens' taps into the drafter's K and V). */
    if (batch->draft_pass != 0) {
        if (m.have_df) {
            if (batch->draft_pass > 0) m.df.step(c, batch);
            else                       m.df.context(c, batch);
            return;
        }
        if (m.have_df1) {
            if (batch->draft_pass > 0) m.df1.step(c, batch);
            else                       m.df1.context(c, batch);
            return;
        }
        if (!m.have_mtp) {
            rad_step_fail(c, "the batch asks for a drafter pass and no drafter is declared: the container has "
                             "neither an `mtp.` block nor a `draft.` one, or declare ran at max_spec 0");
            return;
        }
        const int r = batch->draft_pass;
        if (r == 1) {
            rad_step_fail(c, "the MTP head was handed a draft-round-1 pass: that round is carried by "
                             "the history pass (RadBatch::draft_out_ids) and has no pass of its own");
            return;
        }
        if (m.mtp.w.coupled && (r == 0 || r > m.mtp.g.max_spec)) {
            rad_step_fail(c, "Qwen35 MTP coupled round outside the declared draft depth");
            return;
        }
        const int64_t l_draft = r < 0 ? batch->n_draft_out : batch->n_tok;
        if (m.mtp.w.coupled && (r > 0 || l_draft > 0) &&
            (!batch->seq_ids || l_draft > m.mtp.g.max_seqs || batch->n_seq > m.mtp.g.max_seqs)) {
            rad_step_fail(c, "Qwen35 MTP coupled step requires seq_ids within max_seqs");
            return;
        }
        /* the cos / sin rows past the committed end first: the MTP head's round k sits at
         * head_i + k - 1 and a stale row would silently cost acceptance; re-filling is idempotent. */
        if (m.op_rope_cs && batch->n_tok <= ktq_qk_rows(m.g) && !rope_mixed(batch))
            RAD_ISSUE_N(c, m.op_rope_cs, batch->n_tok, rope_pos1(batch, batch->n_tok), RAD_B(m.b_rope_cs));
        /* the MTP head: the history rows gather first, the head's embedding into its own e is the
         * table's kind (the pair the declare built), then the head over the two */
        m.mtp.gather(c, batch);
        m.embed_mtp.step(c, batch, batch->n_tok, &m.mrows_mtp, batch->draft_pass < 0);
        m.mtp.step(c, batch);
        return;
    }

#if !QWEN35_KTQ_MOE
    bool pipe_failed = false;
    if (const int32_t* pcu = pipe_ready(c, batch, m, &pipe_failed)) {
        step_pipelined(c, batch, m, pcu);
        return;
    }
    if (pipe_failed) return;
#endif

    m.embed.step(c, batch, batch->n_tok, &m.mrows, true);

    /* ktq_fuse.h qk: the rope table's rows for this step, read by every attention layer's fused prologue */
    if (m.op_rope_cs && batch->n_tok <= ktq_qk_rows(m.g) && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_rope_cs, batch->n_tok, rope_pos1(batch, batch->n_tok), RAD_B(m.b_rope_cs));

    /* pend: the last block left its residual add (x += h) to the next norm (ktq_fuse.h addnorm) */
    const int64_t pf_h =
        batch->phase == RAD_PHASE_DECODE && batch->n_tok <= kPrefetchStepRows ? 1 : INT64_MAX;
    const int64_t T = batch->n_tok;
    bool pend = false;
    bool pend_ar = false;
    /* FV-A3: the rows past the last layer (the output rows, in order, when it ran on those alone) */
    int64_t T_out = T;
    bool    fv    = false;
    for (int64_t li = 0; li < (int64_t)m.layers.size(); ++li) {
        const Layer& l = m.layers[(size_t)li];
#if QWEN35_KTQ_MOE
        const MoeNorm& mn = m.norms[(size_t)li];
        const bool skip_attn_ar = m.defer_add && mn.op_arn && ar_wire_is_exact(m.g, T);
        if (l.full) l.attn.step(c, batch, pend, m.defer_add, pend_ar, skip_attn_ar);
        else        l.gdn.step(c, batch, pend, m.defer_add, pend_ar, skip_attn_ar);
        if (skip_attn_ar) {
            RAD_ISSUE_N(c, mn.op_arn, T, brows(m.b_h, T), brows(m.b_x, T),
                        RAD_W(mn.w), brows(m.b_h, T));
        } else {
            const KtqAq no_aq{};   /* the routed build's norm has no AQ site */
            issue_in_norm(c, T, m.defer_add, mn.op_add, mn.op_addnorm, mn.op_norm,
                          no_aq, m.b_x, m.b_h, mn.w);
        }
        const MoeQKTQ::Beside pf{ nullptr, nullptr, l.op_pf_next, l.pf_next_w, pf_h };
        l.moe.step(c, batch, pf);
        l.proj.step(c, batch, 0, T);
        l.cast_route.step(c, batch, 0, T);
        l.cast_add.step(c, batch, 0, T);
        pend = (l.moe.op_add == 0);
        pend_ar = pend && l.moe.ar_out && ar_wire_is_exact(m.g, T);
#else
        if (li + 1 == (int64_t)m.layers.size() && fv_takes(m, l, batch)) {
            const int64_t R = batch->n_out;
            fv = true;
            T_out = R;
            if (R == 0) {   /* no output rows: the layer's K / V, nothing past them */
                l.attn.store_kv(c, batch, pend, pend_ar);
                pend = false;
                break;
            }
            l.attn.step_front(c, batch, pend, pend_ar, true);
            RAD_ISSUE_N(c, m.op_fv_gx, R, brows(m.b_x, T), praw(batch->out_ids, RAD_I32, R), brows(m.b_fv_x, R));
            RAD_ISSUE_N(c, m.op_fv_ga, R, brows(m.b_attn, T), praw(batch->out_ids, RAD_I32, R),
                        brows(m.b_fv_attn, R));
            RAD_ISSUE_N(c, m.op_fv_cx, R, brows(m.b_fv_x, R), brows(m.b_x, R));
            RAD_ISSUE_N(c, m.op_fv_ca, R, brows(m.b_fv_attn, R), brows(m.b_attn, R));
            const bool ar_mlp = m.defer_add && l.mlp.arn_at(R);
            l.attn.step_back(c, batch, R, nullptr, m.defer_add, ar_mlp);
            const bool defer_here = m.defer_add;   /* fv_takes: the last layer is neither tapped nor steered */
            const bool ar_next = defer_here && m.op_final_arn && ar_wire_is_exact(m.g, R);
            const MlpKTQ::Beside pf{ l.op_pf_next, l.pf_next_w, pf_h };
            l.mlp.step_rows(c, R, m.defer_add, defer_here, &pf, ar_mlp, ar_next);
            l.proj.step(c, batch, 0, R);
            l.cast_route.step(c, batch, 0, R);
            l.cast_add.step(c, batch, 0, R);
            pend = defer_here;
            pend_ar = ar_next;
            break;
        }
        /* TP2: an all-reduce goes into the next norm's ar_rmsnorm at the rows that norm takes it (arn_at) */
        const bool ar_mlp = m.defer_add && l.mlp.arn_at(T);
        if (l.full) l.attn.step(c, batch, pend, m.defer_add, pend_ar, ar_mlp);
        else        l.gdn.step(c, batch, pend, m.defer_add, pend_ar, ar_mlp);
        /* a tapped or steered layer finishes x itself: the tap or steering reads it */
        bool tap = false;
        for (int t = 0; t < m.n_taps; ++t) tap = tap || m.tap_layer[t] == (int)li;
        const bool defer_here = m.defer_add && !tap && !l.steered();
        bool ar_next = false;
        if (defer_here && li + 1 < (int64_t)m.layers.size()) {
            const Layer& nx = m.layers[(size_t)li + 1];
            ar_next = nx.full ? nx.attn.arn_at(T) : nx.gdn.arn_at(T);
        } else if (defer_here) {
            ar_next = m.op_final_arn && ar_wire_is_exact(m.g, T);
        }
        const MlpKTQ::Beside pf{ l.op_pf_next, l.pf_next_w, pf_h };
        l.mlp.step(c, batch, m.defer_add, defer_here, &pf, ar_mlp, ar_next);
        l.proj.step(c, batch, 0, T);
        l.cast_route.step(c, batch, 0, T);
        l.cast_add.step(c, batch, 0, T);
        pend = defer_here;
        pend_ar = ar_next;
#endif
        /* The tap, after the layer: the drafter conditions on this layer's output, which the next layer overwrites */
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] != (int)li) continue;
            RAD_ISSUE(c, m.op_tap, brows(m.b_x, T),
                      bcol(m.b_dfsrc, (int64_t)t * m.g.n_embd, m.g.n_embd, T));
        }
    }

    if (fv && T_out == 0) {
        /* FV-A3 without output rows: no final norm, no head */
    } else if (pend && pend_ar && m.op_final_arn && ar_wire_is_exact(m.g, T_out)) {
        RAD_ISSUE_N(c, m.op_final_arn, T_out, brows(m.b_h, T_out), brows(m.b_x, T_out), RAD_W(m.w_out_norm),
                    brows(m.b_h, T_out));
    } else if (pend && m.op_final_addnorm) {
        RAD_ISSUE_N(c, m.op_final_addnorm, T_out, brows(m.b_x, T_out), brows(m.b_h, T_out), RAD_W(m.w_out_norm),
                    brows(m.b_h, T_out));
    } else {
        if (pend)
            RAD_ISSUE_N(c, m.op_final_add, T_out, brows(m.b_x, T_out), brows(m.b_h, T_out), brows(m.b_x, T_out));
        RAD_ISSUE_N(c, m.op_final_norm, T_out, brows(m.b_x, T_out), RAD_W(m.w_out_norm), brows(m.b_h, T_out));
    }

    if (batch->n_out > 0) {
#if !QWEN35_KTQ_MOE
        if (fv)   /* the output rows are b_h's first, in order */
            RAD_ISSUE_N(c, m.op_fv_ch, batch->n_out, brows(m.b_h, batch->n_out), brows(m.b_hout, batch->n_out));
        else
#endif
            RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                        brows(m.b_h, batch->n_tok),
                        praw(batch->out_ids, RAD_I32, batch->n_out),
                        brows(m.b_hout, batch->n_out));
        if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
            issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.b_hout, m.b_logits_span);
            RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * (m.g.n_vocab_all / m.g.world),
                        brows(m.b_logits_span, batch->n_out), brows(m.b_logits, batch->n_out));
        } else {
            issue_ktq_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, m.b_logits);
        }
    }
}

} /* namespace QWEN35_KTQ_NS */
