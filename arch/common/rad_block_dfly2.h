/* rad_block_dfly2.h -- Q4DFly2DraftModel (DFly2-KV) 4-layer zero-KV QSA-aligned block drafter.
 *
 * Clean-room implementation matching shisuiki/Qwen4-35B-A3B-DFly2 (Apache-2.0) and
 * keptn42/radiance-ktq#144.
 *
 * Architecture summary (block size B = gamma + 1, default 8 -> 7 draft tokens):
 *   1. Zero draft KV cache and zero context pass: each of the L (= 4) backbone layers cross-attends
 *      directly to its paired target full-attention layer's post-RoPE (K, V) cache
 *      (target_kv_layers = [27, 31, 35, 39]) plus the B ephemeral intra-block draft (K_d, V_d)
 *      tokens via exact online softmax (`attn_paged_lse` + `dfly2_intra_merge`).
 *   2. Exact QSA-aligned O(1) context selection:
 *      - Above QSA's exactness bound (`use_qsa == true`): gathers the paired target layer's
 *        already-computed QSA selection (<= 2051 entries) at `batch->anchor_rows` (`anchor_pos - 1`).
 *      - At or below QSA's exactness bound (`use_qsa == false`, ctx <= 2051): reads the target
 *        sequence block table with `batch->ctx_lens` (`= anchor_pos`), NEVER `kv_full->seqused`
 *        (which ADV_BLOCK sets to `anchor_pos + block`).
 *   3. Exact Qwen4 zero-centered RMSNorm (`wadd = 1.0`, configurable for pre-added GGUF weights)
 *      and dedicated learned `mask_embedding[H]` for slots 1..B-1 (never `embed_tokens[mask_id]`).
 *   4. Sequential block-gated hidden-state correction (`Q4HiddenStatesCorrection` +
 *      `Q4AttentiveCorrection`):
 *      - Slot 0 warm-up computes ONLY `k_blk`/`v_blk` + `k_blk_norm` + partial RoPE into slot 0 of
 *        the slot-major intra-block cache (bit-exact with discarding slot 0's hidden output).
 *      - Slots 1..B-1 run SwiGLU MLP + additive L39 context read (stock unmodified `attn_paged`,
 *        `q_len = 1, causal = 0`) + causal `dfly2_block_gated_attn` + draft `lm_head` (reusing
 *        `DraftHeadQ2` U2+rerank / Q4 / I8 / BF16 when present, or falling back cleanly to target
 *        `output.weight`).
 */
#ifndef RAD_BLOCK_DFLY2_H
#define RAD_BLOCK_DFLY2_H

#include "rad_arch.h"
#include "rad_draft_head.h"
#include "rad_linear.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace rad {
namespace arch {

/* True when the container metadata declares a Q4DFly2DraftModel (DFly2-KV) drafter under `draft.`. */
inline bool dfly2_detected(const RadModelMeta* meta) {
    if (!meta) return false;
    const char* mt = rad_meta_gets(meta, "draft.model_type", "");
    if (mt && std::strcmp(mt, "q4_dfly2_kv") == 0) return true;
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "Q4DFly2DraftModel") != nullptr;
}

/* Check whether `e` is a draft-head encoding supported by DraftHeadQ2::declare_weights
 * (allow_i8_bf16=true). Sets `*needs_rerank` true for U2/I4 heads that benefit from target
 * lm_head rescoring. Plain BF16 is only accepted when `allow_bf16` is true (i.e. when the
 * tensor already exists natively under `head_name`, not via fallback `map_copy` from `ck_lm`). */
inline bool dfly2_draft_head_enc_ok(const RadEncoding& e, bool allow_bf16, bool* needs_rerank) {
    if (e.n_planes <= 0) return false;
    const uint32_t dt = e.plane[0].dtype;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    const bool affine_sym = rad_enc_is(&e, "affine") && e.n_planes == 2 && !e.transform[0] &&
                            e.plane[0].block[1] == 1 && sc && sc->dtype == RAD_F16 &&
                            sc->block[0] == 1 && sc->block[1] == DraftHeadQ2::W2_GROUP;
    if (affine_sym && (dt == RAD_I8 || dt == RAD_I4)) {
        if (needs_rerank) *needs_rerank = (dt == RAD_I4);
        return true;
    }
    if (rad_enc_is(&e, "affine") && !e.transform[0] && dt == RAD_U2 && sc &&
        sc->dtype == RAD_F16 && sc->block[0] == 1 && sc->block[1] == DraftHeadQ2::W2_GROUP &&
        rad_enc_plane(&e, "zero") != nullptr) {
        if (needs_rerank) *needs_rerank = true;
        return true;
    }
    if (allow_bf16 && rad_enc_is(&e, "plain") && e.n_planes == 1 && dt == RAD_BF16) {
        if (needs_rerank) *needs_rerank = false;
        return true;
    }
    return false;
}

/* Probe whether a container carries a dedicated draft head under `head_name` (either natively
 * present, or synthesized via a recipe rule from `ck_lm` during rad-convert). */
inline bool dfly2_probe_draft_head(RadBuilder* b, const char* head_name, const char* ck_lm,
                                   bool* needs_rerank = nullptr) {
    if (!b || !head_name) return false;
    RadEncoding e{};
    if (weight_enc(b, head_name, &e)) {
        return dfly2_draft_head_enc_ok(e, /*allow_bf16=*/true, needs_rerank);
    }
    if (!ck_lm || map_copy(b, head_name, ck_lm) < 0) return false;
    if (!weight_enc(b, head_name, &e)) return false;
    return dfly2_draft_head_enc_ok(e, /*allow_bf16=*/false, needs_rerank);
}

struct DFly2 {
    enum {
        MAX_LAYERS      = 16,
        MAX_BLOCK_SLOTS = 16,
        kRerankR        = 32,
    };

    struct Config {
        int64_t block             = 8;     /* anchor + gamma draft slots (2..MAX_BLOCK_SLOTS) */
        int64_t n_rot             = 64;    /* partial NeoX rotary dims (head_dim * 0.25) */
        int64_t max_block_slots   = MAX_BLOCK_SLOTS;
        int64_t hc_inter          = 2048;  /* hidden_correction_intermediate_size */
        int64_t kv_block          = 4;     /* target KV page size (QSA block size = 4) */
        int64_t qsa_topk          = 512;   /* target QSA topk blocks (selection width = topk + 1) */
        double  wadd              = 1.0;   /* Qwen4RMSNorm zero-centered gain: (1 + w) * norm(x) */
        bool    mtp_fusion        = true;
        bool    hidden_correction = true;
        bool    attentive_corr    = true;
        bool    block_gated       = true;
        bool    causal_draft_attn = false;
        bool    use_rerank        = false; /* rescore U2/I4 draft head candidates with target lm_head */
        bool    q0_mapped         = false; /* caller already called map_copy for blk.0.attn_qg */
        bool    dh_mapped         = false; /* caller already called map_copy for draft_head */
        int     target_kv_layers[MAX_LAYERS] = {};
        int     n_target_layers   = 0;

        int64_t steps() const { return block - 1; }
    };

    struct Wire {
        /* Trunk outputs kept live into the DFly2 query pass. */
        rad_buf trunk_h   = 0;                      /* [max_tok, H] post-mixer hidden state */
        rad_buf qsa_sel[MAX_LAYERS]  = {};          /* [max_tok, topk + 1] i32 per paired layer */
        rad_buf qsa_sequ[MAX_LAYERS] = {};          /* [max_tok] i32 per paired layer */

        /* Block-level working buffers ([max_seqs * block, ...]). */
        rad_buf x         = 0;                      /* [qr, H] residual stream */
        ActQ    a_h{};                              /* [qr, H] normed input to attn / MLP */
        rad_buf qg        = 0;                      /* [qr, 2 * q_dim] */
        rad_buf q         = 0;                      /* [qr, q_dim] */
        rad_buf k         = 0;                      /* [qr, kv_dim] */
        rad_buf v         = 0;                      /* [qr, kv_dim] */
        rad_buf gate      = 0;                      /* [qr, q_dim] */
        rad_buf ctx_out   = 0;                      /* [qr, q_dim] */
        rad_buf ctx_lse   = 0;                      /* [qr, n_head] f32 */
        ActQ    a_attn{};                           /* [qr, q_dim] merged + gated attn output */
        rad_buf out_h     = 0;                      /* [qr, H] linear output / residual addend */
        rad_buf gate_up   = 0;                      /* [qr, 2 * n_ff] */
        ActQ    a_ffn{};                            /* [qr, n_ff] */
        rad_buf rope_cs   = 0;                      /* [qr, n_rot] f32 cos/sin table */

        /* Per-sequence / slot-level buffers ([max_seqs, ...]). */
        rad_buf tok_s     = 0;                      /* [max_seqs] i32 scratch token ids */
        rad_buf pos_s     = 0;                      /* [max_seqs] i32 scratch positions */
        rad_buf idx_s     = 0;                      /* [max_seqs] i32 iota gather indices */
        rad_buf sel_s     = 0;                      /* [max_seqs, topk + 1] i32 gathered QSA sel */
        rad_buf sequ_s    = 0;                      /* [max_seqs] i32 gathered QSA seqused */
        rad_buf prev_h    = 0;                      /* [max_seqs, H] gathered trunk_h[anchor_rows] */
        rad_buf anchor_e  = 0;                      /* [max_seqs, H] anchor token embedding */
        rad_buf prev_e    = 0;                      /* [max_seqs, H] slot prev token embedding */
        ActQ    a_cat{};                            /* [max_seqs, 2 * H] concat [norm_a, norm_b] */
        rad_buf mtp_delta = 0;                      /* [max_seqs, H] eh_proj(cat) */
        rad_buf h_slots   = 0;                      /* [block * max_seqs, H] slot-major post-norm h */

        /* HiddenStatesCorrection + AttentiveCorrection buffers. */
        rad_buf hc_gu     = 0;                      /* [max_seqs, 2 * hc_inter] */
        ActQ    a_hc_ffn{};                         /* [max_seqs, hc_inter] */
        rad_buf hc_delta  = 0;                      /* [max_seqs, H] */
        rad_buf hc_q      = 0;                      /* [max_seqs, q_dim] */
        rad_buf hc_ctx    = 0;                      /* [max_seqs, q_dim] */
        rad_buf hc_graw   = 0;                      /* [max_seqs, n_head] */
        ActQ    a_hc_ao{};                          /* [max_seqs, q_dim] */
        rad_buf hc_adelta = 0;                      /* [max_seqs, H] */
        rad_buf hc_out    = 0;                      /* [max_seqs, H] corrected hidden for lm_head */
        rad_buf blk_k     = 0;                      /* [block * max_seqs, kv_dim] slot-major */
        rad_buf blk_v     = 0;                      /* [block * max_seqs, kv_dim] slot-major */

        /* Draft head & proposal buffers. */
        rad_buf dq        = 0;                      /* [max_seqs, H] i8 */
        rad_buf ds        = 0;                      /* [max_seqs, 1] f32 */
        rad_buf dsum      = 0;                      /* [H / 128, pad16(max_seqs)] f32 */
        rad_buf dlog      = 0;                      /* [max_seqs, head_rows] dtype or f32 */
        rad_buf didx      = 0;                      /* [max_seqs, R] i32 */
        rad_buf dval      = 0;                      /* [max_seqs, R] f32 */
        rad_buf dpair     = 0;                      /* [max_seqs, R, 2] f32 */
        rad_buf dgath     = 0;                      /* [max_seqs, world * R, 2] f32 */
        rad_buf tokens    = 0;                      /* [max_seqs, block - 1] i32 final proposals */
    };

    Geom        g{};
    Config      cfg{};
    Wire        w{};
    rad_kvgroup kv_full = 0;
    rad_weight  w_tok   = 0;
    rad_weight  w_lm    = 0;                        /* target lm_head for rerank or fallback */
    rad_weight  w_thead = 0;                        /* non-zero when falling back to target head */
    int64_t     top_r   = 1;

    /* Shared & MTP fusion weights. */
    rad_weight w_mask_emb = 0;
    rad_weight w_norm     = 0;
    rad_weight w_mtp_enorm = 0, w_mtp_hnorm = 0, w_mtp_gate = 0;
    LinearQ    l_mtp_eh{};

    /* 4 backbone layers. */
    rad_weight w_anorm[MAX_LAYERS] = {};
    rad_weight w_fnorm[MAX_LAYERS] = {};
    rad_weight w_qn[MAX_LAYERS]    = {};
    rad_weight w_kn[MAX_LAYERS]    = {};
    LinearQ    l_qg[MAX_LAYERS]{};
    LinearQ    l_k[MAX_LAYERS]{};
    LinearQ    l_v[MAX_LAYERS]{};
    LinearQ    l_o[MAX_LAYERS]{};
    LinearQ    l_gu[MAX_LAYERS]{};
    LinearQ    l_dn[MAX_LAYERS]{};

    /* HiddenStatesCorrection + AttentiveCorrection weights. */
    rad_weight w_hc_hnorm = 0, w_hc_enorm = 0;
    LinearQ    l_hc_gu{}, l_hc_dn{};
    rad_weight w_hc_qn = 0, w_hc_kn = 0;
    LinearQ    l_hc_qin{}, l_hc_kblk{}, l_hc_vblk{}, l_hc_o{};
    rad_weight w_hc_bgate = 0;
    rad_weight w_hc_sink = 0, w_hc_rbias = 0, w_hc_gbias = 0;

    /* Draft head. */
    DraftHeadQ2 dhead{};

    /* Optional FP8 activation quantizers (only declared when an ActQ carries a block-FP8 pair). */
    rad_op op_q_h_a[MAX_LAYERS]  = {};
    rad_op op_q_h_f[MAX_LAYERS]  = {};
    rad_op op_q_attn[MAX_LAYERS] = {};
    rad_op op_q_ffn[MAX_LAYERS]  = {};
    rad_op op_q_mtp_cat          = 0;
    rad_op op_q_hc_cat           = 0;
    rad_op op_q_hc_ffn           = 0;
    rad_op op_q_hc_ao            = 0;

    /* Ops (declared in exact execution order so the buffer planner packs every arena slot cleanly). */
    rad_op op_iota[MAX_BLOCK_SLOTS]      = {};
    rad_op op_gather_i32_1               = 0;
    rad_op op_gather_sel[MAX_LAYERS]     = {};
    rad_op op_gather_sequ[MAX_LAYERS]    = {};
    rad_op op_gather_prev                = 0;
    rad_op op_gather_slot                = 0;
    rad_op op_embed                      = 0;
    rad_op op_embed_ar                   = 0;
    rad_op op_mtp_enorm                  = 0;
    rad_op op_mtp_hnorm                  = 0;
    rad_op op_init_block                 = 0;
    rad_op op_rope_cs                    = 0;
    rad_op op_anorm[MAX_LAYERS]          = {};
    rad_op op_fnorm[MAX_LAYERS]          = {};
    rad_op op_qk_prep[MAX_LAYERS]        = {};
    rad_op op_qn[MAX_LAYERS]             = {};
    rad_op op_kn[MAX_LAYERS]             = {};
    rad_op op_rope_q[MAX_LAYERS]         = {};
    rad_op op_rope_k[MAX_LAYERS]         = {};
    rad_op op_attn_lse[MAX_LAYERS]       = {};
    rad_op op_intra_merge[MAX_LAYERS]    = {};
    rad_op op_ar_a[MAX_LAYERS]           = {};
    rad_op op_add_a[MAX_LAYERS]          = {};
    rad_op op_silu_blk[MAX_LAYERS]       = {};
    rad_op op_ar_f[MAX_LAYERS]           = {};
    rad_op op_add_f[MAX_LAYERS]          = {};
    rad_op op_final_norm                 = 0;
    rad_op op_hc_hnorm                   = 0;
    rad_op op_hc_enorm                   = 0;
    rad_op op_hc_silu                    = 0;
    rad_op op_hc_qn                      = 0;
    rad_op op_hc_kn                      = 0;
    rad_op op_hc_rope_q                  = 0;
    rad_op op_hc_rope_k                  = 0;
    rad_op op_hc_attn_ctx                = 0;
    rad_op op_hc_bgate                   = 0;
    rad_op op_hc_bga[MAX_BLOCK_SLOTS]    = {};
    rad_op op_hc_add_attn                = 0;
    rad_op op_hc_ar                      = 0;
    rad_op op_hc_add_out                 = 0;
    rad_op op_pair_argmax_tok            = 0;

    static bool head_sharded(const Geom& g) { return vocab_head_sharded(g); }
    static int64_t head_rows(const Geom& g) { return vocab_head_rows(g); }
    static bool qk_fused_ok(RadBuilder* b, const Geom& g) {
        return g.act_dtype == RAD_BF16 &&
               (g.head_dim == 64 || g.head_dim == 128 || g.head_dim == 256) &&
               rad_op_declared(b, "qk_norm_rope_gate") &&
               rad_op_declared(b, "rope_table");
    }

    /* Declare buffers (sized for max_seqs and cfg.block) and populate `w` before `declare()`. */
    static int declare_buffers(RadBuilder* b, Names& nm, const Geom& dg, const Config& c,
                               bool use_thead, bool draft_i8, int64_t draft_g8,
                               bool draft_fp8, Wire* out);

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int base_layer,
                rad_kvgroup target_kv_full, rad_weight tok_embd, rad_weight target_lm_head,
                const char* ck, const char* draft_head_name, const char* ck_lm,
                const Wire& wire);

    /* Query pass (draft_pass > 0).
     *   use_qsa == false: ctx <= qsa_exact_to; reads target block_table with batch->ctx_lens.
     *   use_qsa == true:  ctx >  qsa_exact_to; gathers w.qsa_sel[i]/qsa_sequ[i] at anchor_rows. */
    void step(RadCtx* c, const RadBatch* batch, bool use_qsa) const;

    /* Context pass (draft_pass < 0): DFly2-KV is zero-KV, so this is an intentional no-op. */
    void context(RadCtx*, const RadBatch*) const {}
};

inline int DFly2::declare_buffers(RadBuilder* b, Names& nm, const Geom& dg, const Config& c,
                                  bool use_thead, bool draft_i8, int64_t draft_g8,
                                  bool draft_fp8, Wire* w) {
    const int64_t S    = dg.max_seqs;
    const int64_t qr   = S * c.block;
    const int64_t qd   = dg.n_head * dg.head_dim;
    const int64_t kvd  = dg.n_head_kv * dg.head_dim;
    const int64_t spad = ((S + 15) / 16) * 16;
    /* Target output.weight (`use_thead`) is always row-sharded across all ranks (including uneven
     * vocab splits such as TP3); dedicated draft heads shard iff vocab_head_sharded(dg). */
    const bool    sharded = use_thead ? (dg.world > 1) : head_sharded(dg);
    const int64_t hrows   = sharded ? dg.n_vocab : dg.n_vocab_all;
    const int64_t R       = c.use_rerank ? (int64_t)kRerankR : (sharded ? 2 : 1);
    if (c.hidden_correction && dg.world > 1 && (c.hc_inter % dg.world) != 0) return RAD_E_SHAPE;
    const int64_t hc_ff_local = dg.world > 1 ? c.hc_inter / dg.world : c.hc_inter;
    const bool want_rope_cs = qk_fused_ok(b, dg);

    w->x       = decl_b(b, nm.f("dfly_x"),       dg.act_dtype, {qr, dg.n_embd});
    w->a_h.x   = decl_b(b, nm.f("dfly_h"),       dg.act_dtype, {qr, dg.n_embd});
    w->qg      = decl_b(b, nm.f("dfly_qg"),      dg.act_dtype, {qr, dg.n_head, 2 * dg.head_dim});
    w->q       = decl_b(b, nm.f("dfly_q"),       dg.act_dtype, {qr, qd});
    w->k       = decl_b(b, nm.f("dfly_k"),       dg.act_dtype, {qr, kvd});
    w->v       = decl_b(b, nm.f("dfly_v"),       dg.act_dtype, {qr, kvd});
    w->gate    = decl_b(b, nm.f("dfly_gate"),    dg.act_dtype, {qr, qd});
    w->ctx_out = decl_b(b, nm.f("dfly_ctx_o"),   dg.act_dtype, {qr, qd});
    w->ctx_lse = decl_b(b, nm.f("dfly_ctx_lse"), RAD_F32,      {qr, dg.n_head});
    w->a_attn.x = decl_b(b, nm.f("dfly_attn"),   dg.act_dtype, {qr, qd});
    w->out_h   = decl_b(b, nm.f("dfly_outh"),    dg.act_dtype, {qr, dg.n_embd});
    w->gate_up = decl_b(b, nm.f("dfly_gu"),      dg.act_dtype, {qr, 2 * dg.n_ff});
    w->a_ffn.x = decl_b(b, nm.f("dfly_ffn"),     dg.act_dtype, {qr, dg.n_ff});
    if (want_rope_cs && !w->rope_cs)
        w->rope_cs = decl_b(b, nm.f("dfly_ropecs"), RAD_F32, {rope_table_rows(dg) + c.block, c.n_rot});
    else if (!want_rope_cs)
        w->rope_cs = 0;

    w->tok_s   = decl_b(b, nm.f("dfly_tok_s"),   RAD_I32,      {S});
    w->pos_s   = decl_b(b, nm.f("dfly_pos_s"),   RAD_I32,      {S});
    w->idx_s   = decl_b(b, nm.f("dfly_idx_s"),   RAD_I32,      {S});
    if (c.qsa_topk > 0) {
        w->sel_s  = decl_b(b, nm.f("dfly_sel_s"),  RAD_I32, {S, c.qsa_topk + 1});
        w->sequ_s = decl_b(b, nm.f("dfly_sequ_s"), RAD_I32, {S});
    }
    w->prev_h   = decl_b(b, nm.f("dfly_prev_h"),   dg.act_dtype, {S, dg.n_embd});
    w->anchor_e = decl_b(b, nm.f("dfly_anchor_e"), dg.act_dtype, {S, dg.n_embd});
    w->prev_e   = decl_b(b, nm.f("dfly_prev_e"),   dg.act_dtype, {S, dg.n_embd});
    w->a_cat.x  = decl_b(b, nm.f("dfly_cat"),      dg.act_dtype, {S, 2 * dg.n_embd});
    w->mtp_delta = decl_b(b, nm.f("dfly_mtp_d"),   dg.act_dtype, {S, dg.n_embd});
    w->h_slots  = decl_b(b, nm.f("dfly_hslots"),   dg.act_dtype, {c.block * S, dg.n_embd});

    if (c.hidden_correction) {
        w->hc_gu      = decl_b(b, nm.f("dfly_hc_gu"),   dg.act_dtype, {S, 2 * hc_ff_local});
        w->a_hc_ffn.x = decl_b(b, nm.f("dfly_hc_ffn"),  dg.act_dtype, {S, hc_ff_local});
        w->hc_delta   = decl_b(b, nm.f("dfly_hc_d"),    dg.act_dtype, {S, dg.n_embd});
        if (c.attentive_corr) {
            w->hc_q      = decl_b(b, nm.f("dfly_hc_q"),   dg.act_dtype, {S, qd});
            w->hc_ctx    = decl_b(b, nm.f("dfly_hc_ctx"), dg.act_dtype, {S, qd});
            w->a_hc_ao.x = decl_b(b, nm.f("dfly_hc_ao"),  dg.act_dtype, {S, qd});
            w->hc_adelta = decl_b(b, nm.f("dfly_hc_ad"),  dg.act_dtype, {S, dg.n_embd});
            if (c.block_gated) {
                w->hc_graw = decl_b(b, nm.f("dfly_hc_gr"), dg.act_dtype, {S, dg.n_head});
                w->blk_k   = decl_b(b, nm.f("dfly_blkk"),  dg.act_dtype, {c.block * S, kvd});
                w->blk_v   = decl_b(b, nm.f("dfly_blkv"),  dg.act_dtype, {c.block * S, kvd});
            }
        }
        w->hc_out = decl_b(b, nm.f("dfly_hc_out"), dg.act_dtype, {S, dg.n_embd});
    }

    if (!dg.w_bf16 && (draft_i8 || draft_fp8)) {
        RAD_ARCH_TRY(w->a_h.declare_qs(b, nm, dg, "dfly_h", dg.n_embd, qr, draft_i8, draft_fp8, draft_g8));
        RAD_ARCH_TRY(w->a_attn.declare_qs(b, nm, dg, "dfly_attn", qd, qr, draft_i8, draft_fp8, draft_g8));
        RAD_ARCH_TRY(w->a_ffn.declare_qs(b, nm, dg, "dfly_ffn", dg.n_ff, qr, draft_i8, draft_fp8, draft_g8));
        RAD_ARCH_TRY(w->a_cat.declare_qs(b, nm, dg, "dfly_cat", 2 * dg.n_embd, S, draft_i8, draft_fp8, draft_g8));
        if (c.hidden_correction) {
            RAD_ARCH_TRY(w->a_hc_ffn.declare_qs(b, nm, dg, "dfly_hc_ffn", hc_ff_local, S, draft_i8, draft_fp8, draft_g8));
            if (c.attentive_corr)
                RAD_ARCH_TRY(w->a_hc_ao.declare_qs(b, nm, dg, "dfly_hc_ao", qd, S, draft_i8, draft_fp8, draft_g8));
        }
    }

    if (!use_thead) {
        const int64_t ng = dg.n_embd >= DraftHeadQ2::W2_GROUP ? (dg.n_embd / DraftHeadQ2::W2_GROUP) : 1;
        w->dq   = decl_b(b, nm.f("dfly_dq"),   RAD_I8,  {S, dg.n_embd});
        w->ds   = decl_b(b, nm.f("dfly_ds"),   RAD_F32, {S, 1});
        w->dsum = decl_b(b, nm.f("dfly_dsum"), RAD_F32, {ng, spad});
    }
    w->dlog   = decl_b(b, nm.f("dfly_dlog"),  use_thead ? (uint32_t)RAD_F32 : dg.act_dtype, {S, hrows});
    w->didx   = decl_b(b, nm.f("dfly_didx"),  RAD_I32, {S, R});
    w->dval   = decl_b(b, nm.f("dfly_dval"),  RAD_F32, {S, R});
    w->dpair  = decl_b(b, nm.f("dfly_dpair"), RAD_F32, {S, R, 2});
    if (sharded)
        w->dgath = decl_b(b, nm.f("dfly_dgath"), RAD_F32, {S, (int64_t)dg.world * R, 2});
    w->tokens = decl_b(b, nm.f("dfly_tokens"), RAD_I32, {S, c.steps()}, RAD_BUF_PERSIST);

    if (!w->x || !w->a_h.x || !w->qg || !w->q || !w->k || !w->v || !w->gate || !w->ctx_out ||
        !w->ctx_lse || !w->a_attn.x || !w->out_h || !w->gate_up || !w->a_ffn.x ||
        (want_rope_cs && !w->rope_cs) ||
        !w->tok_s || !w->pos_s || !w->idx_s || !w->prev_h || !w->anchor_e || !w->prev_e ||
        !w->a_cat.x || !w->mtp_delta || !w->h_slots || !w->dlog || !w->didx || !w->dval ||
        !w->dpair || (sharded && !w->dgath) || !w->tokens)
        return RAD_E_INVAL;
    return RAD_OK;
}

inline int DFly2::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                          int base_layer, rad_kvgroup target_kv_full, rad_weight tok_embd,
                          rad_weight target_lm_head, const char* ck, const char* draft_head_name,
                          const char* ck_lm, const Wire& wire) {
    g = geom;
    cfg = c;
    w = wire;
    kv_full = target_kv_full;
    w_tok = tok_embd;
    w_lm = target_lm_head;

    if (!b || !ck || !kv_full || !w_tok) return RAD_E_INVAL;
    if (g.n_layer <= 0 || g.n_layer > MAX_LAYERS) return RAD_E_UNSUPPORTED;
    if (cfg.block < 2 || cfg.block > cfg.max_block_slots || cfg.max_block_slots > MAX_BLOCK_SLOTS)
        return RAD_E_UNSUPPORTED;
    if (cfg.n_target_layers != (int)g.n_layer) return RAD_E_INVAL;
    if (cfg.n_rot <= 0 || cfg.n_rot > g.head_dim || (cfg.n_rot & 1)) return RAD_E_SHAPE;

    const int64_t S   = g.max_seqs;
    const int64_t qr  = S * cfg.block;
    const int64_t qd  = g.n_head * g.head_dim;
    const int64_t kvd = g.n_head_kv * g.head_dim;
    const bool kv_rep = g.world > 1 && g.world > g.n_head_kv_all;
    const int  kv_shd = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
    const int64_t kv_lo = kv_rep ? g.kv_off : 0;
    const int64_t kv_hi = kv_rep ? (g.kv_off + kvd) : 0;

    auto rw_nz = [&](rad_op h, std::initializer_list<rad_buf> rds,
                     std::initializer_list<rad_buf> wrs) -> rad_op {
        if (h == RAD_NULL_HANDLE) return h;
        rad_buf rtmp[16], wtmp[16];
        int nr = 0, nw = 0;
        for (rad_buf x : rds) if (x && nr < 16) rtmp[nr++] = x;
        for (rad_buf x : wrs) if (x && nw < 16) wtmp[nw++] = x;
        if (nr > 0) rad_op_reads(b, h, rtmp, nr);
        if (nw > 0) rad_op_writes(b, h, wtmp, nw);
        return h;
    };

    /* ---- Map and declare weights ---- */
    RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.mask_embedding"), nm.ckpt("%s.mask_embedding", ck)));
    w_mask_emb = decl_w(b, nm.f("dfly2.mask_embedding"), g.act_dtype, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(base_layer));
    RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.output_norm.weight"), nm.ckpt("%s.norm.weight", ck)));
    w_norm = decl_w(b, nm.f("dfly2.output_norm.weight"), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(base_layer + (int)g.n_layer - 1));
    if (!w_mask_emb || !w_norm) return RAD_E_INVAL;

    if (cfg.mtp_fusion) {
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.mtp_fusion.enorm.weight"),
                              nm.ckpt("%s.mtp_fusion.enorm.weight", ck)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.mtp_fusion.hnorm.weight"),
                              nm.ckpt("%s.mtp_fusion.hnorm.weight", ck)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.mtp_fusion.gate"),
                              nm.ckpt("%s.mtp_fusion.gate", ck)));
        w_mtp_enorm = decl_w(b, nm.f("dfly2.mtp_fusion.enorm.weight"), RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(base_layer));
        w_mtp_hnorm = decl_w(b, nm.f("dfly2.mtp_fusion.hnorm.weight"), RAD_F32, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(base_layer));
        w_mtp_gate  = decl_w(b, nm.f("dfly2.mtp_fusion.gate"), g.act_dtype, {g.n_embd},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(base_layer));
        if (!w_mtp_enorm || !w_mtp_hnorm || !w_mtp_gate) return RAD_E_INVAL;
    }

    /* ---- Utility ops: iota, i32 gathers, trunk_h gather, embed, init_block, rope_table ---- */
    for (int64_t slot = 0; slot < cfg.block; ++slot) {
        op_iota[slot] = rw(b, RAD_OP(b, "iota",
                              RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("start", slot),
                                         RAD_INT("step", cfg.block)),
                              RAD_NOWEIGHTS),
                           {}, {w.idx_s});
        if (!op_iota[slot]) return RAD_E_INVAL;
    }
    op_gather_i32_1 = rw_nz(RAD_OP(b, "gather_rows",
                                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", 1),
                                           RAD_STR("dtype", "i32")),
                                RAD_NOWEIGHTS),
                            {w.idx_s}, {w.tok_s, w.pos_s});
    if (!op_gather_i32_1) return RAD_E_INVAL;

    if (w.trunk_h) {
        op_gather_prev = rw(b, RAD_OP(b, "gather_rows",
                                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {w.trunk_h}, {w.prev_h});
        if (!op_gather_prev) return RAD_E_INVAL;
    }

    op_embed = rw(b, RAD_OP(b, "embed_lookup",
                      RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n_embd", g.n_embd),
                                 RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                 RAD_INT("vocab_offset", g.vocab_off)),
                      RAD_WEIGHTS(w_tok)),
                  {w.tok_s}, {w.anchor_e, w.prev_e});
    if (!op_embed) return RAD_E_INVAL;
    if (g.world > 1) {
        op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                        RAD_RANGE("numel", g.n_embd, S * g.n_embd),
                                        RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                             RAD_NOWEIGHTS),
                         {w.anchor_e, w.prev_e}, {w.anchor_e, w.prev_e});
        if (!op_embed_ar) return RAD_E_INVAL;
    }

    if (cfg.mtp_fusion) {
        op_mtp_enorm = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                         RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_mtp_enorm)),
                          {w.anchor_e}, {w.a_cat.x});
        op_mtp_hnorm = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                         RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_mtp_hnorm)),
                          {w.prev_h}, {w.a_cat.x});
        if (w.a_cat.q) {
            op_q_mtp_cat = decl_quant_act_ex(b, "quant_act_fp8", S, 2 * g.n_embd, RAD_SCALE_GROUP,
                                             g.dtype, w.a_cat.ue8m0, w.a_cat.x, w.a_cat.q, w.a_cat.s);
            if (!op_q_mtp_cat) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(l_mtp_eh.declare(b, nm, g, nm.f("dfly2.mtp_fusion.eh_proj"),
                                      g.n_embd, 2 * g.n_embd, RAD_SHARD_NONE,
                                      grp_layer(base_layer),
                                      {nm.ckpt("%s.mtp_fusion.eh_proj.weight", ck)},
                                      w.a_cat, w.mtp_delta, S));
        op_init_block = rw(b, RAD_OP(b, "dfly2_init_block",
                               RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("block", cfg.block),
                                          RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_mtp_gate, w_mask_emb)),
                           {w.anchor_e, w.mtp_delta}, {w.x});
        if (!op_mtp_enorm || !op_mtp_hnorm || !op_init_block) return RAD_E_INVAL;
    } else {
        op_init_block = rw(b, RAD_OP(b, "dfly2_init_block",
                               RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("block", cfg.block),
                                          RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_mask_emb)),
                           {w.anchor_e}, {w.x});
        if (!op_init_block) return RAD_E_INVAL;
    }

    const bool use_qk_fused = qk_fused_ok(b, g) && w.rope_cs != 0;
    if (use_qk_fused) {
        op_rope_cs = rw(b, decl_rotary(b, g, "rope_table",
                               RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("rot", cfg.n_rot),
                                          RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                          RAD_STR("dtype", "f32")),
                               RAD_NOWEIGHTS),
                        {}, {w.rope_cs});
        if (!op_rope_cs) return RAD_E_INVAL;
    }

    /* ---- 4 Parallel Backbone Layers (declared in exact execution order for optimal liveness) ---- */
    for (int i = 0; i < (int)g.n_layer; ++i) {
        const RadWeightGroup grp = grp_layer(base_layer + i);
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.blk.%d.attn_norm.weight", i),
                              nm.ckpt("%s.layers.%d.input_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.blk.%d.ffn_norm.weight", i),
                              nm.ckpt("%s.layers.%d.post_attention_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.blk.%d.attn_q_norm.weight", i),
                              nm.ckpt("%s.layers.%d.self_attn.q_norm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.blk.%d.attn_k_norm.weight", i),
                              nm.ckpt("%s.layers.%d.self_attn.k_norm.weight", ck, i)));
        w_anorm[i] = decl_w(b, nm.f("dfly2.blk.%d.attn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_fnorm[i] = decl_w(b, nm.f("dfly2.blk.%d.ffn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_qn[i]    = decl_w(b, nm.f("dfly2.blk.%d.attn_q_norm.weight", i), RAD_F32, {g.head_dim},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_kn[i]    = decl_w(b, nm.f("dfly2.blk.%d.attn_k_norm.weight", i), RAD_F32, {g.head_dim},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_anorm[i] || !w_fnorm[i] || !w_qn[i] || !w_kn[i]) return RAD_E_INVAL;

        op_anorm[i] = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_anorm[i])),
                         {w.x}, {w.a_h.x});
        if (!op_anorm[i]) return RAD_E_INVAL;
        if (w.a_h.q) {
            op_q_h_a[i] = decl_quant_act_ex(b, "quant_act_fp8", qr, g.n_embd, RAD_SCALE_GROUP,
                                            g.dtype, w.a_h.ue8m0, w.a_h.x, w.a_h.q, w.a_h.s);
            if (!op_q_h_a[i]) return RAD_E_INVAL;
        }
        if (i == 0 && cfg.q0_mapped) l_qg[i].mapped = true;
        RAD_ARCH_TRY(l_qg[i].declare(b, nm, g, nm.f("dfly2.blk.%d.attn_qg", i),
                                     2 * qd, g.n_embd, g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                                     grp, {nm.ckpt("%s.layers.%d.self_attn.q_proj.weight", ck, i)},
                                     w.a_h, w.qg, qr));
        RAD_ARCH_TRY(l_k[i].declare(b, nm, g, nm.f("dfly2.blk.%d.attn_k", i),
                                    kvd, g.n_embd, kv_shd, grp,
                                    {nm.ckpt("%s.layers.%d.self_attn.k_proj.weight", ck, i)},
                                    w.a_h, w.k, qr, {}, kv_lo, kv_hi));
        RAD_ARCH_TRY(l_v[i].declare(b, nm, g, nm.f("dfly2.blk.%d.attn_v", i),
                                    kvd, g.n_embd, kv_shd, grp,
                                    {nm.ckpt("%s.layers.%d.self_attn.v_proj.weight", ck, i)},
                                    w.a_h, w.v, qr, {}, kv_lo, kv_hi));
        if (use_qk_fused) {
            op_qk_prep[i] = rw(b, RAD_OP(b, "qk_norm_rope_gate",
                                   RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("head_dim", g.head_dim),
                                              RAD_INT("n_head", g.n_head),
                                              RAD_INT("n_head_kv", g.n_head_kv),
                                              RAD_INT("rot", cfg.n_rot),
                                              RAD_STR("q_dtype", g.dtype), RAD_F64("eps", g.eps),
                                              RAD_F64("wadd", cfg.wadd), RAD_INT("cs_f32", 1)),
                                   RAD_WEIGHTS(w_qn[i], w_kn[i])),
                               {w.qg, w.k, w.rope_cs}, {w.q, w.k, w.gate});
            if (!op_qk_prep[i]) return RAD_E_INVAL;
        } else {
            op_qn[i] = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, qr * g.n_head), RAD_INT("n", g.head_dim),
                                         RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_qn[i])),
                          {w.qg}, {w.q});
            op_kn[i] = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, qr * g.n_head_kv), RAD_INT("n", g.head_dim),
                                         RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_kn[i])),
                          {w.k}, {w.k});
            op_rope_q[i] = rw(b, decl_rope(b, g, qr, g.head_dim, g.n_head, 0, cfg.n_rot, "neox"),
                              {w.q}, {w.q});
            op_rope_k[i] = rw(b, decl_rope(b, g, qr, g.head_dim, g.n_head_kv, 0, cfg.n_rot, "neox"),
                              {w.k}, {w.k});
            if (!op_qn[i] || !op_kn[i] || !op_rope_q[i] || !op_rope_k[i]) return RAD_E_INVAL;
        }

        if (w.sel_s && cfg.qsa_topk > 0) {
            op_gather_sel[i] = rw_nz(RAD_OP(b, "gather_rows",
                                       RAD_PARAMS(RAD_RANGE("M", 1, S),
                                                  RAD_INT("n", cfg.qsa_topk + 1),
                                                  RAD_STR("dtype", "i32")),
                                       RAD_NOWEIGHTS),
                                     {w.qsa_sel[i]}, {w.sel_s});
            op_gather_sequ[i] = rw_nz(RAD_OP(b, "gather_rows",
                                        RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", 1),
                                                   RAD_STR("dtype", "i32")),
                                        RAD_NOWEIGHTS),
                                      {w.qsa_sequ[i]}, {w.sequ_s});
            if (!op_gather_sel[i] || !op_gather_sequ[i]) return RAD_E_INVAL;
        }

        op_attn_lse[i] = rw_nz(RAD_OP(b, "attn_paged_lse",
                                 RAD_PARAMS(RAD_RANGE("q_len", 1, cfg.block),
                                            RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                            RAD_INT("block_size", cfg.kv_block),
                                            RAD_INT("causal", 0), RAD_INT("window", 0),
                                            RAD_INT("n_head", g.n_head),
                                            RAD_INT("max_seqs", S), RAD_INT("max_ctx", g.max_ctx),
                                            RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                                 RAD_NOWEIGHTS),
                               {w.q, w.sel_s, w.sequ_s}, {w.ctx_out, w.ctx_lse});
        op_intra_merge[i] = rw(b, RAD_OP(b, "dfly2_intra_merge",
                                   RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("block", cfg.block),
                                              RAD_INT("n_head", g.n_head),
                                              RAD_INT("n_head_kv", g.n_head_kv),
                                              RAD_INT("head_dim", g.head_dim),
                                              RAD_INT("causal", cfg.causal_draft_attn ? 1 : 0),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_NOWEIGHTS),
                               {w.q, w.k, w.v, w.ctx_out, w.ctx_lse, use_qk_fused ? w.gate : w.qg},
                               {w.a_attn.x});
        if (!op_attn_lse[i] || !op_intra_merge[i]) return RAD_E_INVAL;
        if (w.a_attn.q) {
            op_q_attn[i] = decl_quant_act_ex(b, "quant_act_fp8", qr, qd, RAD_SCALE_GROUP,
                                             g.dtype, w.a_attn.ue8m0, w.a_attn.x,
                                             w.a_attn.q, w.a_attn.s);
            if (!op_q_attn[i]) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(l_o[i].declare(b, nm, g, nm.f("dfly2.blk.%d.attn_output", i),
                                    g.n_embd, qd, g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE,
                                    grp, {nm.ckpt("%s.layers.%d.self_attn.o_proj.weight", ck, i)},
                                    w.a_attn, w.out_h, qr));
        if (g.world > 1) {
            op_ar_a[i] = rw(b, RAD_OP(b, "all_reduce",
                              RAD_PARAMS(RAD_INT("world_size", g.world),
                                         RAD_RANGE("numel", g.n_embd, qr * g.n_embd),
                                         RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                              RAD_NOWEIGHTS),
                            {w.out_h}, {w.out_h});
            if (!op_ar_a[i]) return RAD_E_INVAL;
        }
        op_add_a[i] = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("n", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                         {w.x, w.out_h}, {w.x});
        op_fnorm[i] = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_fnorm[i])),
                         {w.x}, {w.a_h.x});
        if (!op_add_a[i] || !op_fnorm[i]) return RAD_E_INVAL;
        if (w.a_h.q) {
            op_q_h_f[i] = decl_quant_act_ex(b, "quant_act_fp8", qr, g.n_embd, RAD_SCALE_GROUP,
                                            g.dtype, w.a_h.ue8m0, w.a_h.x, w.a_h.q, w.a_h.s);
            if (!op_q_h_f[i]) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(l_gu[i].declare(b, nm, g, nm.f("dfly2.blk.%d.ffn_gate_up", i),
                                     2 * g.n_ff, g.n_embd,
                                     g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp,
                                     {nm.ckpt("%s.layers.%d.mlp.gate_proj.weight", ck, i),
                                      nm.ckpt("%s.layers.%d.mlp.up_proj.weight", ck, i)},
                                     w.a_h, w.gate_up, qr, {g.n_ff, g.n_ff}));
        op_silu_blk[i] = rw(b, RAD_OP(b, "silu_mul",
                              RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("n", g.n_ff),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                            {w.gate_up}, {w.a_ffn.x});
        if (!op_silu_blk[i]) return RAD_E_INVAL;
        if (w.a_ffn.q) {
            op_q_ffn[i] = decl_quant_act_ex(b, "quant_act_fp8", qr, g.n_ff, RAD_SCALE_GROUP,
                                            g.dtype, w.a_ffn.ue8m0, w.a_ffn.x,
                                            w.a_ffn.q, w.a_ffn.s);
            if (!op_q_ffn[i]) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(l_dn[i].declare(b, nm, g, nm.f("dfly2.blk.%d.ffn_down", i),
                                     g.n_embd, g.n_ff,
                                     g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE, grp,
                                     {nm.ckpt("%s.layers.%d.mlp.down_proj.weight", ck, i)},
                                     w.a_ffn, w.out_h, qr));
        if (g.world > 1) {
            op_ar_f[i] = rw(b, RAD_OP(b, "all_reduce",
                              RAD_PARAMS(RAD_INT("world_size", g.world),
                                         RAD_RANGE("numel", g.n_embd, qr * g.n_embd),
                                         RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                              RAD_NOWEIGHTS),
                            {w.out_h}, {w.out_h});
            if (!op_ar_f[i]) return RAD_E_INVAL;
        }
        op_add_f[i] = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("n", g.n_embd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                         {w.x, w.out_h}, {w.x});
        if (!op_add_f[i]) return RAD_E_INVAL;
    }

    op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                           RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("n", g.n_embd),
                                      RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(w_norm)),
                       {w.x}, {w.a_h.x, w.h_slots});
    op_gather_slot = rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                        {w.a_h.x, w.idx_s}, {w.h_slots});
    if (!op_final_norm || !op_gather_slot) return RAD_E_INVAL;

    /* ---- HiddenStatesCorrection + AttentiveCorrection ---- */
    const RadWeightGroup hc_grp = grp_layer(base_layer + (int)g.n_layer);
    if (cfg.hidden_correction) {
        if (g.world > 1 && (cfg.hc_inter % g.world) != 0) return RAD_E_SHAPE;
        const int64_t hc_ff_local = g.world > 1 ? cfg.hc_inter / g.world : cfg.hc_inter;
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.hidden_norm.weight"),
                              nm.ckpt("%s.hidden_correction.hidden_norm.weight", ck)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.embed_norm.weight"),
                              nm.ckpt("%s.hidden_correction.embed_norm.weight", ck)));
        w_hc_hnorm = decl_w(b, nm.f("dfly2.hc.hidden_norm.weight"), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, hc_grp);
        w_hc_enorm = decl_w(b, nm.f("dfly2.hc.embed_norm.weight"), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, hc_grp);
        if (!w_hc_hnorm || !w_hc_enorm) return RAD_E_INVAL;

        op_hc_hnorm = rw_nz(RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                         RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_hc_hnorm)),
                            {w.h_slots, w.blk_k, w.blk_v}, {w.a_cat.x});
        op_hc_enorm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", cfg.wadd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_hc_enorm)),
                         {w.anchor_e, w.prev_e}, {w.a_cat.x});
        if (!op_hc_hnorm || !op_hc_enorm) return RAD_E_INVAL;
        if (w.a_cat.q) {
            op_q_hc_cat = decl_quant_act_ex(b, "quant_act_fp8", S, 2 * g.n_embd, RAD_SCALE_GROUP,
                                            g.dtype, w.a_cat.ue8m0, w.a_cat.x,
                                            w.a_cat.q, w.a_cat.s);
            if (!op_q_hc_cat) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(l_hc_gu.declare(b, nm, g, nm.f("dfly2.hc.gate_up"),
                                     2 * hc_ff_local, 2 * g.n_embd,
                                     g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE, hc_grp,
                                     {nm.ckpt("%s.hidden_correction.gate_proj.weight", ck),
                                      nm.ckpt("%s.hidden_correction.up_proj.weight", ck)},
                                     w.a_cat, w.hc_gu, S, {hc_ff_local, hc_ff_local}));
        op_hc_silu = rw(b, RAD_OP(b, "silu_mul",
                            RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", hc_ff_local),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                        {w.hc_gu}, {w.a_hc_ffn.x});
        if (!op_hc_silu) return RAD_E_INVAL;
        if (w.a_hc_ffn.q) {
            op_q_hc_ffn = decl_quant_act_ex(b, "quant_act_fp8", S, hc_ff_local, RAD_SCALE_GROUP,
                                            g.dtype, w.a_hc_ffn.ue8m0, w.a_hc_ffn.x,
                                            w.a_hc_ffn.q, w.a_hc_ffn.s);
            if (!op_q_hc_ffn) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(l_hc_dn.declare(b, nm, g, nm.f("dfly2.hc.down"),
                                     g.n_embd, hc_ff_local,
                                     g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE, hc_grp,
                                     {nm.ckpt("%s.hidden_correction.down_proj.weight", ck)},
                                     w.a_hc_ffn, w.hc_delta, S));

        if (cfg.attentive_corr) {
            RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.attn_q_norm.weight"),
                                  nm.ckpt("%s.hidden_correction.attention.q_norm.weight", ck)));
            w_hc_qn = decl_w(b, nm.f("dfly2.hc.attn_q_norm.weight"), RAD_F32, {g.head_dim},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, hc_grp);
            if (!w_hc_qn) return RAD_E_INVAL;

            RAD_ARCH_TRY(l_hc_qin.declare(b, nm, g, nm.f("dfly2.hc.attn_q_in"),
                                          qd, 2 * g.n_embd,
                                          g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE, hc_grp,
                                          {nm.ckpt("%s.hidden_correction.attention.q_in.weight", ck)},
                                          w.a_cat, w.hc_q, S));
            op_hc_qn = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, S * g.n_head),
                                         RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                         RAD_F64("wadd", cfg.wadd), RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_hc_qn)),
                          {w.hc_q}, {w.hc_q});
            op_hc_rope_q = rw(b, decl_rope(b, g, S, g.head_dim, g.n_head, 0, cfg.n_rot, "neox"),
                              {w.hc_q, w.pos_s}, {w.hc_q});
            /* Stock unmodified attn_paged (q_len = 1, causal = 0) over target L39 KV! */
            op_hc_attn_ctx = rw_nz(RAD_OP(b, "attn_paged",
                                     RAD_PARAMS(RAD_RANGE("q_len", 1, 1),
                                                RAD_INT("head_dim", g.head_dim),
                                                RAD_INT("gqa", g.gqa()),
                                                RAD_INT("block_size", cfg.kv_block),
                                                RAD_INT("causal", 0), RAD_INT("window", 0),
                                                RAD_INT("n_head", g.n_head),
                                                RAD_INT("max_seqs", S),
                                                RAD_INT("max_ctx", g.max_ctx),
                                                RAD_STR("q_dtype", g.dtype),
                                                RAD_STR("kv_dtype", g.kv_dtype)),
                                     RAD_NOWEIGHTS),
                                   {w.hc_q, w.sel_s, w.sequ_s},
                                   {cfg.block_gated ? w.hc_ctx : w.a_hc_ao.x});
            if (!op_hc_qn || !op_hc_rope_q || !op_hc_attn_ctx) return RAD_E_INVAL;

            if (cfg.block_gated) {
                RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.attn_k_blk_norm.weight"),
                                      nm.ckpt("%s.hidden_correction.attention.k_blk_norm.weight", ck)));
                RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.attn_block_gate.weight"),
                                      nm.ckpt("%s.hidden_correction.attention.block_gate.weight", ck)));
                RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.attn_block_sink"),
                                      nm.ckpt("%s.hidden_correction.attention.block_sink", ck)));
                RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.attn_block_rel_bias"),
                                      nm.ckpt("%s.hidden_correction.attention.block_rel_bias", ck)));
                RAD_ARCH_TRY(map_copy(b, nm.f("dfly2.hc.attn_block_gate_bias"),
                                      nm.ckpt("%s.hidden_correction.attention.block_gate_bias", ck)));

                const int hshard = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
                w_hc_kn    = decl_w(b, nm.f("dfly2.hc.attn_k_blk_norm.weight"), RAD_F32,
                                    {g.head_dim}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, hc_grp);
                w_hc_bgate = decl_w(b, nm.f("dfly2.hc.attn_block_gate.weight"), g.act_dtype,
                                    {g.n_head, 2 * g.n_embd}, RAD_ACCESS_PER_TOKEN, hshard, hc_grp);
                w_hc_sink  = decl_w(b, nm.f("dfly2.hc.attn_block_sink"), RAD_F32,
                                    {g.n_head}, RAD_ACCESS_PER_TOKEN, hshard, hc_grp);
                w_hc_rbias = decl_w(b, nm.f("dfly2.hc.attn_block_rel_bias"), RAD_F32,
                                    {g.n_head, cfg.max_block_slots}, RAD_ACCESS_PER_TOKEN,
                                    hshard, hc_grp);
                w_hc_gbias = decl_w(b, nm.f("dfly2.hc.attn_block_gate_bias"), RAD_F32,
                                    {g.n_head, cfg.max_block_slots}, RAD_ACCESS_PER_TOKEN,
                                    hshard, hc_grp);
                if (!w_hc_kn || !w_hc_bgate || !w_hc_sink || !w_hc_rbias || !w_hc_gbias)
                    return RAD_E_INVAL;

                RAD_ARCH_TRY(l_hc_kblk.declare(b, nm, g, nm.f("dfly2.hc.attn_k_blk"),
                                               kvd, 2 * g.n_embd, kv_shd, hc_grp,
                                               {nm.ckpt("%s.hidden_correction.attention.k_blk_proj.weight", ck)},
                                               w.a_cat, w.blk_k, S, {}, kv_lo, kv_hi));
                RAD_ARCH_TRY(l_hc_vblk.declare(b, nm, g, nm.f("dfly2.hc.attn_v_blk"),
                                               kvd, 2 * g.n_embd, kv_shd, hc_grp,
                                               {nm.ckpt("%s.hidden_correction.attention.v_blk_proj.weight", ck)},
                                               w.a_cat, w.blk_v, S, {}, kv_lo, kv_hi));
                op_hc_kn = rw(b, RAD_OP(b, "rmsnorm",
                                  RAD_PARAMS(RAD_RANGE("M", 1, S * g.n_head_kv),
                                             RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                             RAD_F64("wadd", cfg.wadd), RAD_STR("dtype", g.dtype)),
                                  RAD_WEIGHTS(w_hc_kn)),
                              {w.blk_k}, {w.blk_k});
                op_hc_rope_k = rw(b, decl_rope(b, g, S, g.head_dim, g.n_head_kv, 0, cfg.n_rot, "neox"),
                                  {w.blk_k, w.pos_s}, {w.blk_k});
                op_hc_bgate = rw(b, RAD_OP(b, "gemm_nt",
                                     RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", g.n_head),
                                                RAD_INT("K", 2 * g.n_embd),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(w_hc_bgate)),
                                 {w.a_cat.x}, {w.hc_graw});
                if (!op_hc_kn || !op_hc_rope_k || !op_hc_bgate) return RAD_E_INVAL;

                for (int64_t slot = 1; slot < cfg.block; ++slot) {
                    op_hc_bga[slot] = rw(b, RAD_OP(b, "dfly2_block_gated_attn",
                                             RAD_PARAMS(RAD_RANGE("M", 1, S),
                                                        RAD_INT("slot", slot),
                                                        RAD_INT("max_slots", cfg.max_block_slots),
                                                        RAD_INT("n_head", g.n_head),
                                                        RAD_INT("n_head_kv", g.n_head_kv),
                                                        RAD_INT("head_dim", g.head_dim),
                                                        RAD_STR("dtype", g.dtype)),
                                             RAD_WEIGHTS(w_hc_rbias, w_hc_sink, w_hc_gbias)),
                                         {w.hc_q, w.blk_k, w.blk_v, w.hc_ctx, w.hc_graw},
                                         {w.a_hc_ao.x});
                    if (!op_hc_bga[slot]) return RAD_E_INVAL;
                }
            }

            if (w.a_hc_ao.q) {
                op_q_hc_ao = decl_quant_act_ex(b, "quant_act_fp8", S, qd, RAD_SCALE_GROUP,
                                               g.dtype, w.a_hc_ao.ue8m0, w.a_hc_ao.x,
                                               w.a_hc_ao.q, w.a_hc_ao.s);
                if (!op_q_hc_ao) return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(l_hc_o.declare(b, nm, g, nm.f("dfly2.hc.attn_output"),
                                        g.n_embd, qd,
                                        g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE, hc_grp,
                                        {nm.ckpt("%s.hidden_correction.attention.o_proj.weight", ck)},
                                        w.a_hc_ao, w.hc_adelta, S));
            op_hc_add_attn = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                                {w.hc_delta, w.hc_adelta}, {w.hc_delta});
            if (!op_hc_add_attn) return RAD_E_INVAL;
        }

        if (g.world > 1) {
            op_hc_ar = rw(b, RAD_OP(b, "all_reduce",
                              RAD_PARAMS(RAD_INT("world_size", g.world),
                                         RAD_RANGE("numel", g.n_embd, S * g.n_embd),
                                         RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                              RAD_NOWEIGHTS),
                          {w.hc_delta}, {w.hc_delta});
            if (!op_hc_ar) return RAD_E_INVAL;
        }
        op_hc_add_out = rw(b, RAD_OP(b, "add",
                             RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", g.n_embd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                           {w.h_slots, w.hc_delta}, {w.hc_out});
        if (!op_hc_add_out) return RAD_E_INVAL;
    }

    /* ---- Draft Head (DraftHeadQ2 U2+rerank / Q4 / I8 / BF16, or fallback to target w_lm) ---- */
    const rad_buf head_in = cfg.hidden_correction ? w.hc_out : w.h_slots;
    const bool have_draft_head = draft_head_name && draft_head_name[0] != '\0';
    const bool sharded = have_draft_head ? head_sharded(g) : (g.world > 1);
    const int64_t hrows = sharded ? g.n_vocab : g.n_vocab_all;
    w_thead = have_draft_head ? (rad_weight)0 : w_lm;
    if (!have_draft_head && !w_thead) return RAD_E_INVAL;

    if (have_draft_head) {
        if (ck_lm && !cfg.dh_mapped) RAD_ARCH_TRY(map_copy(b, draft_head_name, ck_lm));
        const int dh_shard = sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        RAD_ARCH_TRY(dhead.declare_weights(b, draft_head_name, nm.f("dfly2.draft_head.scale"),
                                           hrows, g.n_embd, dh_shard, hc_grp,
                                           /*allow_i8_bf16=*/true, /*verify_u2=*/false));
        if (sharded && g.world > 1) {
            RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dh, g.vocab_off, g.vocab_off + hrows));
            if (dhead.w_dhs)
                RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dhs, g.vocab_off, g.vocab_off + hrows));
        }
    }

    RAD_ARCH_TRY(dhead.declare_gemm(b, g, S, hrows, head_in, w.dq, w.ds, w.dsum, w.dlog, w_thead));
    const char* const dlt = w_thead ? "f32" : g.dtype;
    const bool can_rerank = have_draft_head && w_lm && !dhead.head_bf16 && !dhead.head_i8 &&
                            (sharded || g.world <= 1);
    if (cfg.use_rerank && !can_rerank) return RAD_E_INVAL;
    const bool use_rerank = cfg.use_rerank;
    top_r = use_rerank ? (int64_t)kRerankR : (sharded ? 2 : 1);

    /* Always emit `dpair` so `pair_argmax` writes directly to the strided `w.tokens[:, slot-1]`
     * column AND contiguous `w.tok_s` for the next slot's embedding lookup. */
    dhead.topk.sharded     = sharded;
    dhead.topk.pair_always = true;
    dhead.topk.merge_topk  = false;
    dhead.topk.op_topk = sharded
        ? rw(b, RAD_OP(b, "row_topk",
                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", hrows), RAD_INT("R", top_r),
                           RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", dlt)),
                RAD_NOWEIGHTS),
             {w.dlog}, {w.didx, w.dval, w.dpair})
        : rw(b, RAD_OP(b, "row_topk",
                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", hrows), RAD_INT("R", top_r),
                           RAD_STR("dtype", dlt)),
                RAD_NOWEIGHTS),
             {w.dlog}, {w.didx, w.dval, w.dpair});
    if (!dhead.topk.op_topk) return RAD_E_INVAL;

    if (use_rerank) {
        RAD_ARCH_TRY(dhead.declare_rerank(b, g, S, top_r, g.n_vocab, /*is_sharded=*/true,
                                          w_lm, head_in, w.didx, w.dval, w.dpair));
    }

    if (sharded) {
        dhead.topk.op_gather = rw(b, RAD_OP(b, "all_gather",
                                      RAD_PARAMS(RAD_INT("world_size", g.world),
                                                 RAD_RANGE("numel", top_r * 2, S * top_r * 2),
                                                 RAD_STR("dtype", "f32"),
                                                 RAD_INT("row", top_r * 2)),
                                      RAD_NOWEIGHTS),
                                  {w.dpair}, {w.dgath});
        if (!dhead.topk.op_gather) return RAD_E_INVAL;
    }

    const int64_t pair_n = sharded ? (int64_t)g.world * top_r : top_r;
    const rad_buf pair_in = sharded ? w.dgath : w.dpair;
    /* Extend liveness of every buffer carried across iterations of the slot=1..B-1 loop through
     * the final op so the arena packer never aliases them with draft-head or correction scratch. */
    op_pair_argmax_tok = rw_nz(RAD_OP(b, "pair_argmax",
                                 RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", pair_n),
                                            RAD_STR("dtype", "f32")),
                                 RAD_NOWEIGHTS),
                               {pair_in, w.h_slots, w.blk_k, w.blk_v, w.sel_s, w.sequ_s,
                                w.idx_s, w.pos_s, w.prev_e, w.anchor_e},
                               {w.tokens, w.tok_s});
    if (!op_pair_argmax_tok) return RAD_E_INVAL;

    return RAD_OK;
}

inline void DFly2::step(RadCtx* c, const RadBatch* batch, bool use_qsa) const {
    const int64_t S = batch->n_seq;
    const int64_t T = batch->n_tok;
    if (S <= 0 || T <= 0) return;
    if (T != S * cfg.block) {
        char msg[128];
        std::snprintf(msg, sizeof msg, "dfly2: query batch n_tok (%lld) != n_seq (%lld) * block (%lld)",
                      (long long)T, (long long)S, (long long)cfg.block);
        rad_step_fail(c, msg);
        return;
    }
    const RadKVGroupBatch* atb = kv_batch(batch, kv_full);
    if (!atb || !atb->block_table) {
        rad_step_fail(c, "dfly2: missing target full-attention KV group in query batch");
        return;
    }
    if (atb->stream) {
        rad_step_fail(c, "dfly2: streamed target KV group is not supported");
        return;
    }
    if (rope_mixed(batch)) {
        rad_step_fail(c, "dfly2: mixed M-RoPE components in draft pass are not supported");
        return;
    }
    if (!use_qsa && !batch->ctx_lens) {
        rad_step_fail(c, "dfly2: dense path (ctx <= exact_to) requires batch->ctx_lens");
        return;
    }
    if (use_qsa && (!batch->anchor_rows || !op_gather_sel[0])) {
        rad_step_fail(c, "dfly2: QSA path requires batch->anchor_rows and QSA selection buffers");
        return;
    }

    const int64_t kvd  = g.n_head_kv * g.head_dim;
    const int64_t steps = cfg.steps();
    const int32_t* rpos = batch->rope_pos ? batch->rope_pos : batch->positions;

    /* Helper: get [S] i32 rotary positions for a given block slot. */
    auto get_slot_pos = [&](int64_t slot) -> RadOperand {
        if (S == 1) return praw(rpos + slot, RAD_I32, 1);
        RAD_ISSUE_N(c, op_iota[slot], S, brows(w.idx_s, S));
        RAD_ISSUE_N(c, op_gather_i32_1, S,
                    praw2(rpos, RAD_I32, T, 1), brows(w.idx_s, S), brows(w.pos_s, S));
        return brows(w.pos_s, S);
    };

    /* 1. Embed ONLY anchor tokens (slot 0 of each sequence) -- never touch mask_token_id! */
    RadOperand tok0 = praw(batch->token_ids, RAD_I32, 1);
    if (S > 1) {
        RAD_ISSUE_N(c, op_iota[0], S, brows(w.idx_s, S));
        RAD_ISSUE_N(c, op_gather_i32_1, S,
                    praw2(batch->token_ids, RAD_I32, T, 1), brows(w.idx_s, S), brows(w.tok_s, S));
        tok0 = brows(w.tok_s, S);
    }
    RAD_ISSUE_N(c, op_embed, S, tok0, RAD_W(w_tok), brows(w.anchor_e, S));
    if (op_embed_ar)
        RAD_ISSUE_N(c, op_embed_ar, S * g.n_embd, brows(w.anchor_e, S), RAD_NONE);

    auto quant_fp8 = [&](rad_op qop, const ActQ& a, int64_t rows) {
        if (!qop || !a.q) return;
        RAD_ISSUE_N(c, qop, rows, brows(a.x, rows), brows(a.q, rows), brows(a.s, rows));
    };

    /* 2. Q4MTPFusion + draft block initialization (`mask_embedding` on slots 1..block-1). */
    if (cfg.mtp_fusion) {
        if (op_gather_prev) {
            if (!batch->anchor_rows) {
                rad_step_fail(c, "dfly2: mtp_fusion requires batch->anchor_rows");
                return;
            }
            RAD_ISSUE_N(c, op_gather_prev, S, RAD_B(w.trunk_h),
                        praw(batch->anchor_rows, RAD_I32, S), brows(w.prev_h, S));
        }
        RAD_ISSUE_N(c, op_mtp_enorm, S, brows(w.anchor_e, S), RAD_W(w_mtp_enorm),
                    bcol_at(w.a_cat.x, 0, 2 * g.n_embd, 0, g.n_embd, S));
        RAD_ISSUE_N(c, op_mtp_hnorm, S, brows(w.prev_h, S), RAD_W(w_mtp_hnorm),
                    bcol_at(w.a_cat.x, 0, 2 * g.n_embd, g.n_embd, g.n_embd, S));
        quant_fp8(op_q_mtp_cat, w.a_cat, S);
        l_mtp_eh.step(c, w.a_cat, w.mtp_delta, S);
        RAD_ISSUE_N(c, op_init_block, S, brows(w.anchor_e, S), brows(w.mtp_delta, S),
                    RAD_W(w_mtp_gate), RAD_W(w_mask_emb), brows(w.x, T));
    } else {
        RAD_ISSUE_N(c, op_init_block, S, brows(w.anchor_e, S), RAD_NONE, RAD_NONE,
                    RAD_W(w_mask_emb), brows(w.x, T));
    }

    /* Precompute partial RoPE cos/sin table for fused qk_norm_rope_gate when available. */
    if (op_rope_cs)
        RAD_ISSUE_N(c, op_rope_cs, T, rope_pos1(batch, T), RAD_B(w.rope_cs));

    /* Helper: resolve (block_table, seqused) for target layer index `i`.
     * CRITICAL TRAP #1: for `!use_qsa` (ctx <= 2051), pass `batch->ctx_lens` (= base),
     * NEVER `atb->seqused` (which ADV_BLOCK sets to base + block)! */
    auto target_ctx_bt_su = [&](int i, RadOperand* bt_out, RadOperand* su_out) {
        if (use_qsa) {
            RAD_ISSUE_N(c, op_gather_sel[i], S, RAD_B(w.qsa_sel[i]),
                        praw(batch->anchor_rows, RAD_I32, S), brows(w.sel_s, S));
            RAD_ISSUE_N(c, op_gather_sequ[i], S, RAD_B(w.qsa_sequ[i]),
                        praw(batch->anchor_rows, RAD_I32, S), brows(w.sequ_s, S));
            *bt_out = brows(w.sel_s, S);
            *su_out = brows(w.sequ_s, S);
        } else {
            *bt_out = praw2(atb->block_table, RAD_I32, S, atb->block_table_pitch);
            *su_out = praw(batch->ctx_lens, RAD_I32, S);
        }
    };

    /* 3. Four Parallel Backbone Layers (Q4QSASharedAttention + Q4SwiGLUMLP). */
    for (int i = 0; i < (int)g.n_layer; ++i) {
        const int tgt_l = cfg.target_kv_layers[i];
        RAD_ISSUE_N(c, op_anorm[i], T, brows(w.x, T), RAD_W(w_anorm[i]), brows(w.a_h.x, T));
        quant_fp8(op_q_h_a[i], w.a_h, T);
        l_qg[i].step(c, w.a_h, w.qg, T);
        l_k[i].step(c, w.a_h, w.k, T);
        l_v[i].step(c, w.a_h, w.v, T);
        if (op_qk_prep[i]) {
            RAD_ISSUE_N(c, op_qk_prep[i], T,
                        brows(w.qg, T), brows(w.k, T), RAD_B(w.rope_cs),
                        rope_pos1(batch, T), RAD_W(w_qn[i]), RAD_W(w_kn[i]),
                        brows(w.q, T), brows(w.k, T), brows(w.gate, T));
        } else {
            RAD_ISSUE_N(c, op_qn[i], T * g.n_head,
                        bcol(w.qg, 0, g.head_dim, T), RAD_W(w_qn[i]), brows(w.q, T));
            RAD_ISSUE_N(c, op_kn[i], T * g.n_head_kv,
                        brows(w.k, T), RAD_W(w_kn[i]), brows(w.k, T));
            RAD_ISSUE_N(c, op_rope_q[i], T, brows(w.q, T), rope_pos1(batch, T));
            RAD_ISSUE_N(c, op_rope_k[i], T, brows(w.k, T), rope_pos1(batch, T));
        }

        RadOperand bt_i{}, su_i{};
        target_ctx_bt_su(i, &bt_i, &su_i);
        RAD_ISSUE_N(c, op_attn_lse[i], cfg.block,
                    brows(w.q, T), kv_cache(kv_full, tgt_l), bt_i, su_i,
                    RAD_NONE, RAD_NONE,
                    RAD_NONE, brows(w.ctx_out, T), brows(w.ctx_lse, T));
        const RadOperand gate_op = op_qk_prep[i] ? brows(w.gate, T)
                                                 : bcol(w.qg, g.head_dim, g.head_dim, T);
        RAD_ISSUE_N(c, op_intra_merge[i], T,
                    brows(w.q, T), brows(w.k, T), brows(w.v, T),
                    brows(w.ctx_out, T), brows(w.ctx_lse, T), gate_op,
                    brows(w.a_attn.x, T));
        quant_fp8(op_q_attn[i], w.a_attn, T);
        l_o[i].step(c, w.a_attn, w.out_h, T);
        if (op_ar_a[i]) RAD_ISSUE_N(c, op_ar_a[i], T * g.n_embd, brows(w.out_h, T), RAD_NONE);
        RAD_ISSUE_N(c, op_add_a[i], T, brows(w.x, T), brows(w.out_h, T), brows(w.x, T));

        RAD_ISSUE_N(c, op_fnorm[i], T, brows(w.x, T), RAD_W(w_fnorm[i]), brows(w.a_h.x, T));
        quant_fp8(op_q_h_f[i], w.a_h, T);
        l_gu[i].step(c, w.a_h, w.gate_up, T);
        RAD_ISSUE_N(c, op_silu_blk[i], T, brows(w.gate_up, T), brows(w.a_ffn.x, T));
        quant_fp8(op_q_ffn[i], w.a_ffn, T);
        l_dn[i].step(c, w.a_ffn, w.out_h, T);
        if (op_ar_f[i]) RAD_ISSUE_N(c, op_ar_f[i], T * g.n_embd, brows(w.out_h, T), RAD_NONE);
        RAD_ISSUE_N(c, op_add_f[i], T, brows(w.x, T), brows(w.out_h, T), brows(w.x, T));
    }

    /* Final RMSNorm -> slot-major [block, S, H] in w.h_slots. */
    if (S == 1) {
        /* For S == 1, [1, block, H] is already identical to [block, 1, H]. */
        RAD_ISSUE_N(c, op_final_norm, cfg.block, brows(w.x, cfg.block), RAD_W(w_norm),
                    brows(w.h_slots, cfg.block));
    } else {
        RAD_ISSUE_N(c, op_final_norm, T, brows(w.x, T), RAD_W(w_norm), brows(w.a_h.x, T));
        for (int64_t slot = 0; slot < cfg.block; ++slot) {
            RAD_ISSUE_N(c, op_iota[slot], S, brows(w.idx_s, S));
            RAD_ISSUE_N(c, op_gather_slot, S, brows(w.a_h.x, T), brows(w.idx_s, S),
                        brow_slice(w.h_slots, slot * S, S, g.n_embd));
        }
    }

    /* 4. Sequential Block-Gated Correction + Draft LM Head (`slot = 0` warm-up, `slot = 1..B-1`). */
    const int last_i   = (int)g.n_layer - 1;
    const int last_tgt = cfg.target_kv_layers[last_i];
    RadOperand bt_last{}, su_last{};
    if (cfg.hidden_correction && cfg.attentive_corr) {
        /* Note: if use_qsa, w.sel_s / w.sequ_s ALREADY hold layer `last_i`'s gathered QSA
         * selection from the final backbone loop iteration above! Zero redundant gather! */
        if (use_qsa) {
            bt_last = brows(w.sel_s, S);
            su_last = brows(w.sequ_s, S);
        } else {
            bt_last = praw2(atb->block_table, RAD_I32, S, atb->block_table_pitch);
            su_last = praw(batch->ctx_lens, RAD_I32, S);
        }
    }

    /* Slot 0 warm-up: compute ONLY k_blk[0] / v_blk[0] + k_blk_norm + RoPE (100% bit-exact!). */
    if (cfg.hidden_correction && cfg.attentive_corr && cfg.block_gated) {
        RAD_ISSUE_N(c, op_hc_hnorm, S, brow_slice(w.h_slots, 0, S, g.n_embd), RAD_W(w_hc_hnorm),
                    bcol_at(w.a_cat.x, 0, 2 * g.n_embd, 0, g.n_embd, S));
        RAD_ISSUE_N(c, op_hc_enorm, S, brows(w.anchor_e, S), RAD_W(w_hc_enorm),
                    bcol_at(w.a_cat.x, 0, 2 * g.n_embd, g.n_embd, g.n_embd, S));
        quant_fp8(op_q_hc_cat, w.a_cat, S);
        l_hc_kblk.step(c, w.a_cat, w.blk_k, S, 0, S, 0);
        l_hc_vblk.step(c, w.a_cat, w.blk_v, S, 0, S, 0);
        RAD_ISSUE_N(c, op_hc_kn, S * g.n_head_kv, brow_slice(w.blk_k, 0, S, kvd), RAD_W(w_hc_kn),
                    brow_slice(w.blk_k, 0, S, kvd));
        RAD_ISSUE_N(c, op_hc_rope_k, S, brow_slice(w.blk_k, 0, S, kvd), get_slot_pos(0));
    }

    for (int64_t slot = 1; slot < cfg.block; ++slot) {
        const RadOperand h_slot = brow_slice(w.h_slots, slot * S, S, g.n_embd);
        RadOperand head_h = h_slot;

        if (cfg.hidden_correction) {
            /* Slot 1 reuses already-embedded anchor_e; slots 2..B-1 embed previous draft token. */
            RadOperand e_prev = brows(w.anchor_e, S);
            if (slot > 1) {
                RAD_ISSUE_N(c, op_embed, S, brows(w.tok_s, S), RAD_W(w_tok), brows(w.prev_e, S));
                if (op_embed_ar)
                    RAD_ISSUE_N(c, op_embed_ar, S * g.n_embd, brows(w.prev_e, S), RAD_NONE);
                e_prev = brows(w.prev_e, S);
            }

            RAD_ISSUE_N(c, op_hc_hnorm, S, h_slot, RAD_W(w_hc_hnorm),
                        bcol_at(w.a_cat.x, 0, 2 * g.n_embd, 0, g.n_embd, S));
            RAD_ISSUE_N(c, op_hc_enorm, S, e_prev, RAD_W(w_hc_enorm),
                        bcol_at(w.a_cat.x, 0, 2 * g.n_embd, g.n_embd, g.n_embd, S));
            quant_fp8(op_q_hc_cat, w.a_cat, S);

            /* SwiGLU MLP delta. */
            l_hc_gu.step(c, w.a_cat, w.hc_gu, S);
            RAD_ISSUE_N(c, op_hc_silu, S, brows(w.hc_gu, S), brows(w.a_hc_ffn.x, S));
            quant_fp8(op_q_hc_ffn, w.a_hc_ffn, S);
            l_hc_dn.step(c, w.a_hc_ffn, w.hc_delta, S);

            if (cfg.attentive_corr) {
                const RadOperand pos_k = get_slot_pos(slot);
                l_hc_qin.step(c, w.a_cat, w.hc_q, S);
                RAD_ISSUE_N(c, op_hc_qn, S * g.n_head, brows(w.hc_q, S), RAD_W(w_hc_qn),
                            brows(w.hc_q, S));
                RAD_ISSUE_N(c, op_hc_rope_q, S, brows(w.hc_q, S), pos_k);

                /* Stock attn_paged on target L39 KV (additive, q_len = 1, causal = 0). */
                RAD_ISSUE_N(c, op_hc_attn_ctx, 1,
                            brows(w.hc_q, S), kv_cache(kv_full, last_tgt), bt_last, su_last,
                            RAD_NONE, RAD_NONE,
                            RAD_NONE, brows(cfg.block_gated ? w.hc_ctx : w.a_hc_ao.x, S));

                if (cfg.block_gated) {
                    l_hc_kblk.step(c, w.a_cat, w.blk_k, S, 0, S, slot * S);
                    l_hc_vblk.step(c, w.a_cat, w.blk_v, S, 0, S, slot * S);
                    RAD_ISSUE_N(c, op_hc_kn, S * g.n_head_kv,
                                brow_slice(w.blk_k, slot * S, S, kvd), RAD_W(w_hc_kn),
                                brow_slice(w.blk_k, slot * S, S, kvd));
                    RAD_ISSUE_N(c, op_hc_rope_k, S, brow_slice(w.blk_k, slot * S, S, kvd), pos_k);
                    RAD_ISSUE_N(c, op_hc_bgate, S, brows(w.a_cat.x, S), RAD_W(w_hc_bgate),
                                brows(w.hc_graw, S));
                    RAD_ISSUE_N(c, op_hc_bga[slot], S,
                                brows(w.hc_q, S),
                                brows(w.blk_k, (slot + 1) * S),
                                brows(w.blk_v, (slot + 1) * S),
                                brows(w.hc_ctx, S),
                                brows(w.hc_graw, S),
                                RAD_W(w_hc_rbias), RAD_W(w_hc_sink), RAD_W(w_hc_gbias),
                                brows(w.a_hc_ao.x, S));
                }

                quant_fp8(op_q_hc_ao, w.a_hc_ao, S);
                l_hc_o.step(c, w.a_hc_ao, w.hc_adelta, S);
                RAD_ISSUE_N(c, op_hc_add_attn, S, brows(w.hc_delta, S), brows(w.hc_adelta, S),
                            brows(w.hc_delta, S));
            }

            if (op_hc_ar)
                RAD_ISSUE_N(c, op_hc_ar, S * g.n_embd, brows(w.hc_delta, S), RAD_NONE);
            RAD_ISSUE_N(c, op_hc_add_out, S, h_slot, brows(w.hc_delta, S), brows(w.hc_out, S));
            head_h = brows(w.hc_out, S);
        }

        /* Draft LM head -> top-1 proposal into w.tokens[:, slot - 1] & w.tok_s. */
        const rad_buf head_buf = cfg.hidden_correction ? w.hc_out : w.h_slots;
        if (cfg.hidden_correction) {
            dhead.step_logits(c, S, head_buf, w.dq, w.ds, w.dsum, w.dlog, w_thead);
        } else {
            if (w_thead) {
                RAD_ISSUE_N(c, dhead.op_dlogits, S, head_h, RAD_W(w_thead), brows(w.dlog, S));
            } else if (dhead.head_bf16) {
                RAD_ISSUE_N(c, dhead.op_dlogits, S, head_h, RAD_W(dhead.w_dh), brows(w.dlog, S));
            } else {
                RAD_ISSUE_N(c, dhead.op_dquant, S, head_h, brows(w.dq, S), brows(w.ds, S),
                            RAD_B(w.dsum));
                RAD_ISSUE_N(c, dhead.op_dlogits, S, brows(w.dq, S), brows(w.ds, S),
                            RAD_W(dhead.w_dh), RAD_W(dhead.w_dhs), brows(w.dlog, S),
                            (dhead.head_i8 || dhead.head_i4) ? RAD_NONE : RAD_B(w.dsum), RAD_NONE);
            }
        }

        RAD_ISSUE_N(c, dhead.topk.op_topk, S, brows(w.dlog, S), brows(w.didx, S),
                    brows(w.dval, S), brows(w.dpair, S));
        if (dhead.op_drerank) {
            RAD_ISSUE_N(c, dhead.op_drerank, S, head_h, RAD_W(w_lm), brows(w.didx, S),
                        brows(w.didx, S), brows(w.dval, S), brows(w.dpair, S));
        }
        const rad_buf pair_in = dhead.topk.sharded ? w.dgath : w.dpair;
        if (dhead.topk.sharded)
            RAD_ISSUE_N(c, dhead.topk.op_gather, S * top_r * 2, brows(w.dpair, S),
                        brows(w.dgath, S));

        RAD_ISSUE_N(c, op_pair_argmax_tok, S, brows(pair_in, S),
                    bcol_at(w.tokens, 0, steps, slot - 1, 1, S), RAD_NONE);
        if (slot + 1 < cfg.block) {
            RAD_ISSUE_N(c, op_pair_argmax_tok, S, brows(pair_in, S),
                        brows(w.tok_s, S), RAD_NONE);
        }
    }
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_DFLY2_H */
