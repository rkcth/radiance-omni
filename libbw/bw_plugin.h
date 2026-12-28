/* bw_plugin.h -- shared host/device declarations for libbw (NVIDIA Ada sm_89 & Blackwell sm_120).
 *
 * Pure C/C++ header: includes only the Radiance ABI headers (never <cuda_runtime.h>), so the
 * plugin metadata, schema table (bw_rows.cpp), layout hooks (bw_iqr_layout.cpp), and operand
 * shape hooks (bw_shapes.cpp) compile cleanly with the host C++ compiler even without CUDA.
 *
 * Target hardware: NVIDIA Ada Lovelace (sm_89) & Blackwell (sm_120 / compute_120 PTX),
 * supporting single-GPU RTX 40-series (4090/4080/4070 Ti Super), RTX 50-series (5060 Ti/5070 Ti/
 * 5080/5090), and RTX PRO 6000 with dynamic VRAM/attribute discovery and zero >16 GB assumptions.
 */
#ifndef RAD_BW_PLUGIN_H
#define RAD_BW_PLUGIN_H

#include "rad_abi.h"
#include "rad_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Priority ladder for libbw rows (higher wins over lower within libbw, and all device rows sit
 * well above libref's priority 0 so Blackwell device kernels are selected whenever a Blackwell
 * GPU is active). */
enum {
    BW_PRIO_AR_TWOSHOT  = 65,
    BW_PRIO_AR_ONESHOT  = 60,
    BW_PRIO_GEMM_DENSE  = 60,
    BW_PRIO_GEMM_IQR    = 60,
    BW_PRIO_GEMM_I8     = 60,
    BW_PRIO_GEMM_QUANT  = 60,
    BW_PRIO_ATTN_PAGED  = 60,
    BW_PRIO_LOGITS      = 60,
    BW_PRIO_LOGITS_I8   = 62,
    BW_PRIO_RERANK_I8   = 52,
    BW_PRIO_ONLY        = 50,
};

/* Compile-time architecture capabilities (bw_arch_caps.cu / bw_stubs.cpp). */
const char* bw_build_target(void);
int         bw_arch_supported(int major, int minor);

/* ================================================================== launch shims */
/* Norms (bw_norm.cu) */
int bw_rad_rmsnorm      (const RadArgs*, RadStream);
int bw_rad_rmsnorm_add  (const RadArgs*, RadStream);
int bw_rad_rmsnorm_p    (const RadArgs*, RadStream);
int bw_rad_layernorm    (const RadArgs*, RadStream);

/* Elementwise & activations (bw_elem.cu) */
int bw_rad_add            (const RadArgs*, RadStream);
int bw_rad_mul            (const RadArgs*, RadStream);
int bw_rad_mul_weight     (const RadArgs*, RadStream);
int bw_rad_scale_rows     (const RadArgs*, RadStream);
int bw_rad_scale          (const RadArgs*, RadStream);
int bw_rad_sigmoid        (const RadArgs*, RadStream);
int bw_rad_silu           (const RadArgs*, RadStream);
int bw_rad_gelu           (const RadArgs*, RadStream);
int bw_rad_gelu_tanh      (const RadArgs*, RadStream);
int bw_rad_clamp          (const RadArgs*, RadStream);
int bw_rad_logit_softcap  (const RadArgs*, RadStream);
int bw_rad_silu_mul       (const RadArgs*, RadStream);
int bw_rad_swiglu_clamped (const RadArgs*, RadStream);
int bw_rad_gelu_mul       (const RadArgs*, RadStream);
int bw_rad_act_mul        (const RadArgs*, RadStream);
int bw_rad_lerp_sigmoid   (const RadArgs*, RadStream);
int bw_rad_embed_lookup   (const RadArgs*, RadStream);
int bw_rad_gather_rows    (const RadArgs*, RadStream);
int bw_rad_scatter_rows   (const RadArgs*, RadStream);
int bw_rad_cast           (const RadArgs*, RadStream);
int bw_rad_fill           (const RadArgs*, RadStream);

/* RoPE & KV store (bw_rope_kv.cu) */
int bw_rad_rope                       (const RadArgs*, RadStream);
int bw_rad_ds41_rope_rows             (const RadArgs*, RadStream);
int bw_rad_rope_table                 (const RadArgs*, RadStream);
int bw_rad_qk_norm_rope               (const RadArgs*, RadStream);
int bw_rad_kv_store                            (const RadArgs*, RadStream);
int bw_rad_kv_store_streamed                   (const RadArgs*, RadStream);
int bw_rad_qkv_norm_rope                       (const RadArgs*, RadStream);
int bw_rad_qkv_norm_rope_kv_store              (const RadArgs*, RadStream);
int bw_rad_qk_norm_rope_gate                   (const RadArgs*, RadStream);
int bw_rad_qk_norm_rope_gate_kv_store          (const RadArgs*, RadStream);
int bw_rad_qk_norm_rope_gate_kv_store_streamed (const RadArgs*, RadStream);

/* Live Host-RAM Sparse-KV Streaming (bw_kv_resolve.cu) */
int     bw_rad_kv_resolve         (const RadArgs*, RadStream);
int64_t bw_rad_kv_resolve_scratch (const RadArgs*);

/* Paged attention (bw_attn.cu) */
int bw_rad_attn_paged       (const RadArgs*, RadStream);
int bw_rad_attn_paged_lse   (const RadArgs*, RadStream);
int bw_rad_attn_paged_ahead (const RadArgs*, RadStream);

/* Dense GEMM & logits (bw_gemm.cu) */
int      bw_rad_gemm_init      (const RadParam*, int, int, int, void**);
void     bw_rad_gemm_fini      (void*);
int64_t  bw_rad_gemm_scratch   (const RadArgs*);
int      bw_rad_gemm_nt        (const RadArgs*, RadStream);
int      bw_rad_logits_gemm    (const RadArgs*, RadStream);
uint64_t bw_gemm_lt_hits       (void);
uint64_t bw_gemm_fallback_hits (void);
void*    bw_shared_lt_handle   (int dev, int allow_create);
uint64_t bw_mla_lt_hits        (void);
void     bw_mla_lt_cache_clear (void);
void     bw_gemm_shutdown      (void);

/* Quantized GEMM & dequant (bw_iqr.cu) */
int     bw_rad_dequant_w4       (const RadArgs*, RadStream);
int64_t bw_rad_gemm_iqr_scratch (const RadArgs*);
int     bw_rad_gemm_iqr         (const RadArgs*, RadStream);
int     bw_rad_gemm_i8a8        (const RadArgs*, RadStream);
int     bw_rad_gemm_w2a8        (const RadArgs*, RadStream);
int     bw_rad_gemm_w8a8        (const RadArgs*, RadStream);
int     bw_rad_logits_gemm_i8   (const RadArgs*, RadStream);
#ifdef RAD_OMNI_ONLY
int     bw_rad_head_screen_pack_bf16      (const RadArgs*, RadStream);
int     bw_rad_head_screen_pack_i8        (const RadArgs*, RadStream);
int     bw_rad_head_screen_top256         (const RadArgs*, RadStream);
int64_t bw_rad_head_screen_top256_scratch (const RadArgs*);
int     bw_rad_logits_gemm_indexed_bf16   (const RadArgs*, RadStream);
int     bw_rad_logits_gemm_indexed_i8     (const RadArgs*, RadStream);
int     bw_rad_layout_i8_logits_op0       (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int     bw_rad_relayout_i8_logits_op0     (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int     bw_rad_unrelayout_i8_logits_op0   (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
#endif

/* Host weight layout / relayout / unrelayout hooks (bw_iqr_layout.cpp) */
int bw_rad_layout_iqr           (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_iqr         (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_iqr       (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_i8_block      (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_i8_block    (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_i8_block  (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_w2a8          (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_w2a8        (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_w2a8      (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_w8a8          (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_w8a8        (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_w8a8      (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_i8_logits     (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_i8_logits   (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_i8_logits (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_moe_iqr           (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_moe_iqr         (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_moe_iqr       (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_moe_iqr_mod4      (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_moe_iqr_mod4    (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_moe_iqr_mod4  (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_moe_i8            (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_moe_i8          (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_moe_i8        (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int bw_rad_layout_moe_i8_mod4       (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bw_rad_relayout_moe_i8_mod4     (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_moe_i8_mod4   (const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

/* Activation quantizers & FWHT-128 fusions (bw_quant_act.cu) */
int bw_rad_had_quant_act_i8g            (const RadArgs*, RadStream);
int bw_rad_rmsnorm_had_quant_i8g        (const RadArgs*, RadStream);
int bw_rad_gated_had_quant_i8g          (const RadArgs*, RadStream);
int bw_rad_swiglu_clamped_had_quant_i8g (const RadArgs*, RadStream);
int bw_rad_gate_had_quant_i8g           (const RadArgs*, RadStream);
int bw_rad_quant_act_i8g                (const RadArgs*, RadStream);
int bw_rad_quant_act_i8                 (const RadArgs*, RadStream);

/* DFlash2 / DFly2 speculative decoding & selection (bw_dflash.cu) */
int     bw_rad_dflash_conv            (const RadArgs*, RadStream);
int     bw_rad_row_topk               (const RadArgs*, RadStream);
int64_t bw_rad_row_topk_scratch       (const RadArgs*);
int     bw_rad_row_topk_merge         (const RadArgs*, RadStream);
int     bw_rad_logit_rerank_bf16      (const RadArgs*, RadStream);
int     bw_rad_logit_rerank_i8        (const RadArgs*, RadStream);
int     bw_rad_dflash_select          (const RadArgs*, RadStream);
int     bw_rad_dflash_tree            (const RadArgs*, RadStream);
int     bw_rad_dfly2_init_block       (const RadArgs*, RadStream);
int     bw_rad_dfly2_intra_merge      (const RadArgs*, RadStream);
int     bw_rad_dfly2_block_gated_attn (const RadArgs*, RadStream);

/* Sampling (bw_sample.cu) */
int bw_rad_sample_penalties    (const RadArgs*, RadStream);
int bw_rad_sample_dry          (const RadArgs*, RadStream);
int bw_rad_sample_ngram_ban    (const RadArgs*, RadStream);
int bw_rad_sample_temp         (const RadArgs*, RadStream);
int bw_rad_sample_mask         (const RadArgs*, RadStream);
int bw_rad_sample_logit_bias   (const RadArgs*, RadStream);
int bw_rad_sample_topk         (const RadArgs*, RadStream);
int bw_rad_sample_topp         (const RadArgs*, RadStream);
int bw_rad_sample_minp         (const RadArgs*, RadStream);
int bw_rad_sample_typical      (const RadArgs*, RadStream);
int bw_rad_sample_xtc          (const RadArgs*, RadStream);
int bw_rad_sample_pick         (const RadArgs*, RadStream);
int bw_rad_sample_reject       (const RadArgs*, RadStream);
int bw_rad_sample_argmax       (const RadArgs*, RadStream);
int bw_rad_sample_logprobs     (const RadArgs*, RadStream);
/* OMNI-ONLY — DO NOT UPSTREAM: Multilingual Vocab Guard v2 */
int bw_rad_sample_mguard_gate  (const RadArgs*, RadStream);
int bw_rad_sample_mguard_apply (const RadArgs*, RadStream);

/* HATS / CAST v3+ & Code-000 extensions (bw_hc.cu) */
int bw_rad_hc_project         (const RadArgs*, RadStream);
int bw_rad_hc_cast_route      (const RadArgs*, RadStream);
int bw_rad_hc_cast_add        (const RadArgs*, RadStream);
int bw_rad_hc_token_gate_eval (const RadArgs*, RadStream);

/* Hyper-Connections (hc=4) & mHC (bw_mhc.cu) */
int     bw_rad_hc_enter        (const RadArgs*, RadStream);
int64_t bw_rad_hc_read_scratch (const RadArgs*);
int     bw_rad_hc_read         (const RadArgs*, RadStream);
int     bw_rad_hc_write        (const RadArgs*, RadStream);
int64_t bw_rad_mtp_enter_scratch(const RadArgs*);
int     bw_rad_mtp_enter       (const RadArgs*, RadStream);
int bw_rad_mhc_pre         (const RadArgs*, RadStream);
int bw_rad_mhc_pre_partial (const RadArgs*, RadStream);
int bw_rad_mhc_pre_finish  (const RadArgs*, RadStream);
int bw_rad_mhc_post        (const RadArgs*, RadStream);
int bw_rad_mhc_contract    (const RadArgs*, RadStream);
int bw_rad_mhc_mix         (const RadArgs*, RadStream);
int bw_rad_mhc_collapse    (const RadArgs*, RadStream);
int bw_rad_mhc_head        (const RadArgs*, RadStream);
int bw_rad_stream_gate_add (const RadArgs*, RadStream);

/* GDN / Linear-Attention / Conv1d (bw_gdn.cu) */
int bw_rad_gdn_conv_prep                  (const RadArgs*, RadStream);
int bw_rad_gdn_conv_update                (const RadArgs*, RadStream);
int bw_rad_gdn_conv_update_tree           (const RadArgs*, RadStream);
int bw_rad_gdn_kkt_solve                  (const RadArgs*, RadStream);
int bw_rad_gdn_chunk_scan                 (const RadArgs*, RadStream);
int bw_rad_gdn_recurrent_update           (const RadArgs*, RadStream);
int bw_rad_gdn_recurrent_update_tree      (const RadArgs*, RadStream);
int bw_rad_gdn_conv_recurrent_update      (const RadArgs*, RadStream);
int bw_rad_gdn_conv_recurrent_update_tree (const RadArgs*, RadStream);
int bw_rad_gdn_gated_rmsnorm              (const RadArgs*, RadStream);
#ifdef RAD_OMNI_ONLY
int bw_rad_recurrent_state_edit           (const RadArgs*, RadStream);
#endif
int bw_rad_conv1d_dw                      (const RadArgs*, RadStream);

/* MoE routers, scatter/gather, grouped GEMMs (bw_moe.cu) */
int     bw_rad_router_topk                (const RadArgs*, RadStream);
int     bw_rad_router_sigmoid_topk        (const RadArgs*, RadStream);
int     bw_rad_router_scored_topk         (const RadArgs*, RadStream);
int     bw_rad_router_sigmoid_group_topk  (const RadArgs*, RadStream);
int     bw_rad_moe_scatter                (const RadArgs*, RadStream);
int     bw_rad_router_topk_scatter        (const RadArgs*, RadStream);
int     bw_rad_router_gemm_topk_scatter   (const RadArgs*, RadStream);
int64_t bw_rad_moe_gather_scratch         (const RadArgs*);
int     bw_rad_moe_gather                 (const RadArgs*, RadStream);
int     bw_rad_moe_gemm                   (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_iqr               (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_iqr_mod4          (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_i8a8              (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_i8a8_mod4         (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_w4a8              (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_fp8               (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_fp8_mod4          (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_mxfp4a8           (const RadArgs*, RadStream);
int     bw_rad_moe_gemm_mxfp4a8_mod4      (const RadArgs*, RadStream);

/* Wave B2A: Split-KV FlashDecoding, Tree/Dense Attn, Dense Quant GEMMs, FP8 Quant, PLE, Vision, MLA, QSA */
int64_t bw_rad_attn_paged_scratch         (const RadArgs*);
int     bw_rad_attn_paged_tree            (const RadArgs*, RadStream);
int     bw_rad_attn_dense                 (const RadArgs*, RadStream);
int     bw_rad_gemm_nt_bias               (const RadArgs*, RadStream);
int     bw_rad_gemm_nt_f32                (const RadArgs*, RadStream);
int     bw_rad_gemm_fp8a8                 (const RadArgs*, RadStream);
int     bw_rad_gemm_w4a8                  (const RadArgs*, RadStream);
int     bw_rad_gemm_mxfp4a8               (const RadArgs*, RadStream);
int     bw_rad_quant_act_fp8              (const RadArgs*, RadStream);
int     bw_rad_rmsnorm_quant_fp8          (const RadArgs*, RadStream);
int     bw_rad_gated_quant_fp8            (const RadArgs*, RadStream);
int     bw_rad_gate_quant_fp8             (const RadArgs*, RadStream);
int     bw_rad_rmsnorm_quant_i8           (const RadArgs*, RadStream);
int     bw_rad_rmsnorm_quant_i8g          (const RadArgs*, RadStream);
int     bw_rad_gelu_mul_quant_i8          (const RadArgs*, RadStream);
int     bw_rad_gelu_mul_quant_i8g         (const RadArgs*, RadStream);
int     bw_rad_gemm_nt_q_gated            (const RadArgs*, RadStream);
int     bw_rad_embed_lookup_q             (const RadArgs*, RadStream);
int     bw_rad_ple_gate                   (const RadArgs*, RadStream);
int     bw_rad_ple_conv                   (const RadArgs*, RadStream);
int     bw_rad_ngram_ids                  (const RadArgs*, RadStream);
int     bw_rad_grid_embed                 (const RadArgs*, RadStream);
int     bw_rad_grid_embed_hw              (const RadArgs*, RadStream);
int     bw_rad_grid_embed_pad             (const RadArgs*, RadStream);
int     bw_rad_pool_rows                  (const RadArgs*, RadStream);
int     bw_rad_pool_cols                  (const RadArgs*, RadStream);
int     bw_rad_relu                       (const RadArgs*, RadStream);
int     bw_rad_situ_mul                   (const RadArgs*, RadStream);
int     bw_rad_swiglu_step                (const RadArgs*, RadStream);
int     bw_rad_iota                       (const RadArgs*, RadStream);
int     bw_rad_scatter_add_rows           (const RadArgs*, RadStream);
int     bw_rad_pixtral_merge              (const RadArgs*, RadStream);
int     bw_rad_window_order               (const RadArgs*, RadStream);
int     bw_rad_table_add                  (const RadArgs*, RadStream);
int     bw_rad_mla_project                (const RadArgs*, RadStream);
int     bw_rad_mla_attn                   (const RadArgs*, RadStream);
int     bw_rad_mla_attn_sparse            (const RadArgs*, RadStream);
int     bw_rad_qsa_block_key              (const RadArgs*, RadStream);
int     bw_rad_qsa_score                  (const RadArgs*, RadStream);
int     bw_rad_qsa_select                 (const RadArgs*, RadStream);
int     bw_rad_qsa_tail_store             (const RadArgs*, RadStream);
int     bw_rad_qsa_work                   (const RadArgs*, RadStream);

/* Wave B2B: DeepSeek-V4.1 Sparse-KV / Indexer / Engram, Sinks, Markov Greedy, Pair Argmax, Plane Embed */
int     bw_rad_attn_paged_sink            (const RadArgs*, RadStream);
int     bw_rad_dflash_markov_greedy       (const RadArgs*, RadStream);
int     bw_rad_dflash_markov_greedy_f32   (const RadArgs*, RadStream);
int     bw_rad_pair_argmax                (const RadArgs*, RadStream);
int     bw_rad_embed_lookup_planes        (const RadArgs*, RadStream);
int     bw_rad_quant_roundtrip            (const RadArgs*, RadStream);
int     bw_rad_softmax_pool               (const RadArgs*, RadStream);
int     bw_rad_attn_sparse_sink           (const RadArgs*, RadStream);
int     bw_rad_index_score                (const RadArgs*, RadStream);
int     bw_rad_index_candidates           (const RadArgs*, RadStream);
int     bw_rad_index_topk                 (const RadArgs*, RadStream);
int     bw_rad_entry_store                (const RadArgs*, RadStream);
int     bw_rad_token_map                  (const RadArgs*, RadStream);

/* Multi-GPU collectives (bw_ar.cu) */
int     bw_rad_ar_init                    (const RadParam*, int, int, int, void**);
int     bw_rad_ar_host_init               (const RadParam*, int, int, int, void**);
int     bw_rad_ar_gather_init             (const RadParam*, int, int, int, void**);
int     bw_rad_ar_gather_host_init        (const RadParam*, int, int, int, void**);
int     bw_rad_ar_rmsnorm_init            (const RadParam*, int, int, int, void**);
int     bw_rad_ar_rmsnorm_host_init       (const RadParam*, int, int, int, void**);
void    bw_rad_ar_fini                    (void*);
void    bw_ar_shutdown                    (void);
int     bw_rad_all_reduce_oneshot         (const RadArgs*, RadStream);
int     bw_rad_all_reduce_twoshot         (const RadArgs*, RadStream);
int     bw_rad_all_gather                 (const RadArgs*, RadStream);
int     bw_rad_ar_rmsnorm                 (const RadArgs*, RadStream);
int64_t bw_rad_mla_attn_scratch           (const RadArgs*);
int64_t bw_rad_mla_attn_sparse_scratch    (const RadArgs*);

/* Multi-LoRA (bw_lora.cu) */
int     bw_rad_lora_shrink                (const RadArgs*, RadStream);
int     bw_rad_lora_expand                (const RadArgs*, RadStream);
int     bw_rad_lora_expand_mm             (const RadArgs*, RadStream);

/* Speculative maximal-coupling kernels (bw_spechub.cu) */
int     bw_rad_mtp_couple_propose         (const RadArgs*, RadStream);
int     bw_rad_mtp_couple_verify          (const RadArgs*, RadStream);
int     bw_rad_dflash_couple_propose      (const RadArgs*, RadStream);
int     bw_rad_mtp_trav_verify            (const RadArgs*, RadStream);

/* ================================================================== operand shape hooks */
int bw_shape_rmsnorm               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rmsnorm_add           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_layernorm             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_add                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mul                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mul_weight            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_scale_rows            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_silu_mul              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_swiglu_clamped        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gelu_mul              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_act_mul               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_lerp_sigmoid          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_embed_lookup          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gather_rows           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_cast                  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_fill                  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rope                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ds41_rope_rows         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_kv_store                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qkv_norm_rope              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qkv_norm_rope_kv_store     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qk_norm_rope_gate          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qk_norm_rope_gate_kv_store (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_attn_paged              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_attn_paged_lse          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dflash_tree             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dfly2_init_block        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dfly2_intra_merge       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dfly2_block_gated_attn  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gemm_nt               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_logits_gemm           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dequant_w4            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_had_quant_act_i8g     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rmsnorm_had_quant_i8g (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gated_had_quant_i8g          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_swiglu_clamped_had_quant_i8g (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gate_had_quant_i8g           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_quant_act_i8g         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_quant_act_i8          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dflash_conv           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_row_topk              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_row_topk_merge        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dflash_select         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_penalties      (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_dry            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_ngram_ban      (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_temp           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_mask           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_logit_bias     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_topk           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_narrow         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_pick           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_reject         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_argmax         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_logprobs       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_project            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_cast_route         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_cast_add           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_token_gate_eval    (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_unary                 (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_scale                 (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_clamp                 (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_scatter_rows          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qk_norm_rope          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rope_table            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_enter              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_read               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_write              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mtp_enter             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_pre               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_pre_partial       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_pre_finish        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_post              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_contract          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_mix               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_collapse          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mhc_head              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_stream_gate_add       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_conv_prep         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_conv_update       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_conv_update_tree  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_kkt_solve         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_chunk_scan        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_recurrent         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_recurrent_tree    (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_conv_rec          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_conv_rec_tree     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdn_gated_rmsnorm     (const RadParam*, int, int, RadOpdDesc*);
#ifdef RAD_OMNI_ONLY
int bw_shape_recurrent_state_edit  (const RadParam*, int, int, RadOpdDesc*);
#endif
int bw_shape_conv1d_dw             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_router_topk           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_router_sigmoid        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_router_sigmoid_group  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_moe_scatter           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_router_topk_scatter   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_router_gemm_scatter   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_moe_gather            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_moe_gemm              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_moe_gemm_q            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_moe_gemm_q_mod4       (const RadParam*, int, int, RadOpdDesc*);

/* Wave B2A shape hooks */
int bw_shape_gemm_nt_bias          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gemm_nt_f32           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_quant_act_fp8         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rmsnorm_quant_fp8     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gated_quant_fp8       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gate_quant_fp8        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rmsnorm_quant_i8      (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rmsnorm_quant_i8g     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gelu_mul_quant_i8     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gelu_mul_quant_i8g    (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gemm_nt_q_gated       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_embed_lookup_q        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ple_gate              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ple_conv              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ngram_ids             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_grid_embed            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_grid_embed_hw         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_pool_rows             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_pool_cols             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_iota                  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_attn_paged_tree       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_attn_dense            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mla_project           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mla_attn              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mla_attn_sparse       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qsa_block_key         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qsa_score             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qsa_select            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qsa_tail_store        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qsa_work              (const RadParam*, int, int, RadOpdDesc*);

/* Wave B2B shape hooks */
int bw_shape_attn_paged_sink       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dflash_markov_greedy  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dflash_markov_f32     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_pair_argmax           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_embed_lookup_planes   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_quant_roundtrip       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_softmax_pool          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_attn_sparse_sink      (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_index_score           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_index_candidates      (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_index_topk            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_entry_store           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_token_map             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_lora_shrink           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_lora_expand           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_lora_expand_mm        (const RadParam*, int, int, RadOpdDesc*);

/* Collective shape & fusion hooks */
int bw_shape_all_reduce            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_all_gather            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ar_rmsnorm            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_pixtral_merge         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_window_order          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_table_add             (const RadParam*, int, int, RadOpdDesc*);
int bw_fuse_ar_rmsnorm             (const RadParam*, int, uint64_t, int, RadFuseStep*);

/* Speculative maximal-coupling shape hooks */
int bw_shape_mtp_couple_propose    (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mtp_couple_verify     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dflash_couple_propose (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mtp_trav_verify       (const RadParam*, int, int, RadOpdDesc*);

/* NemoChonk / MistralLarge5 + SDSA + Pixtral Vision (bw_ml5.cu, bw_sdsa.cu, bw_ple_vision.cu) */
int bw_rad_sub_i32                     (const RadArgs*, RadStream);
int bw_rad_add_rmsnorm                 (const RadArgs*, RadStream);
int bw_rad_relu2_clamped               (const RadArgs*, RadStream);
int bw_rad_relu2_clamped_quant_fp8     (const RadArgs*, RadStream);
int bw_rad_relu2_clamped_had_quant_i8g (const RadArgs*, RadStream);
int bw_rad_wres_read                   (const RadArgs*, RadStream);
int bw_rad_wres_write                  (const RadArgs*, RadStream);
int bw_rad_wres_read_had_quant_i8g     (const RadArgs*, RadStream);
int bw_rad_gdp_gate_norm_had_quant_i8g (const RadArgs*, RadStream);
int bw_rad_gdp_update                  (const RadArgs*, RadStream);
int bw_rad_gdp_chunk                   (const RadArgs*, RadStream);
int bw_rad_dsa_quant                   (const RadArgs*, RadStream);
int bw_rad_kv_store_fp8ds              (const RadArgs*, RadStream);
int bw_rad_dsa_index_store             (const RadArgs*, RadStream);
int bw_rad_dsa_token_score             (const RadArgs*, RadStream);
int bw_rad_dsa_token_select            (const RadArgs*, RadStream);
int bw_rad_mqa_attn_sparse             (const RadArgs*, RadStream);
int bw_rad_pixtral_rope                (const RadArgs*, RadStream);
int bw_rad_embed_attn                  (const RadArgs*, RadStream);

int bw_shape_sub_i32                     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_add_rmsnorm                 (const RadParam*, int, int, RadOpdDesc*);
int bw_fuse_add_rmsnorm                  (const RadParam*, int, uint64_t, int, RadFuseStep*);
int bw_shape_relu2_clamped               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_relu2_clamped_quant_fp8     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_relu2_clamped_had_quant_i8g (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_wres_read                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_wres_write                  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_wres_read_had_quant_i8g     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdp_gate_norm_had_quant_i8g (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdp_update                  (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gdp_chunk                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dsa_quant                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_kv_store_fp8ds              (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dsa_index_store             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dsa_token_score             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dsa_token_select            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mqa_attn_sparse             (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_pixtral_rope                (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_embed_attn                  (const RadParam*, int, int, RadOpdDesc*);

int bw_shape_kv_store_streamed                   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_qk_norm_rope_gate_kv_store_streamed (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_kv_resolve                          (const RadParam*, int, int, RadOpdDesc*);

/* GPTQ calibration Gram accumulator & Gemma-4 Audio conformer ops (bw_audio_gram.cu) */
int bw_rad_gram_accum     (const RadArgs*, RadStream);
int bw_rad_rel_sinusoid   (const RadArgs*, RadStream);
int bw_rad_conv2d         (const RadArgs*, RadStream);
int bw_rad_attn_local_rel (const RadArgs*, RadStream);

int bw_shape_gram_accum     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rel_sinusoid   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_conv2d         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_attn_local_rel (const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* RAD_BW_PLUGIN_H */
