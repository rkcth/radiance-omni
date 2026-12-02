/* bw_plugin.h -- shared host/device declarations for libbw (NVIDIA Blackwell sm_120).
 *
 * Pure C/C++ header: includes only the Radiance ABI headers (never <cuda_runtime.h>), so the
 * plugin metadata, schema table (bw_rows.cpp), and operand shape hooks (bw_shapes.cpp) compile
 * cleanly with the host C++ compiler even on a machine without the CUDA toolkit.
 *
 * Target hardware: NVIDIA Blackwell compute capability 12.0 (sm_120 / sm_120-virtual PTX),
 * supporting both workstation/server RTX PRO 6000 (96 GB, GB202) and consumer RTX 5070 Ti
 * (16 GB GDDR7, GB203) with dynamic VRAM/attribute discovery and zero >16 GB assumptions.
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
    BW_PRIO_GEMM_DENSE  = 60,
    BW_PRIO_ATTN_PAGED  = 60,
    BW_PRIO_LOGITS      = 60,
    BW_PRIO_ONLY        = 50,
};

/* ================================================================== launch shims */
/* Norms (bw_norm.cu) */
int bw_rad_rmsnorm      (const RadArgs*, RadStream);
int bw_rad_rmsnorm_add  (const RadArgs*, RadStream);
int bw_rad_layernorm    (const RadArgs*, RadStream);

/* Elementwise & activations (bw_elem.cu) */
int bw_rad_add            (const RadArgs*, RadStream);
int bw_rad_mul            (const RadArgs*, RadStream);
int bw_rad_mul_weight     (const RadArgs*, RadStream);
int bw_rad_scale_rows     (const RadArgs*, RadStream);
int bw_rad_silu_mul       (const RadArgs*, RadStream);
int bw_rad_swiglu_clamped (const RadArgs*, RadStream);
int bw_rad_gelu_mul       (const RadArgs*, RadStream);
int bw_rad_act_mul        (const RadArgs*, RadStream);
int bw_rad_lerp_sigmoid   (const RadArgs*, RadStream);
int bw_rad_embed_lookup   (const RadArgs*, RadStream);
int bw_rad_gather_rows    (const RadArgs*, RadStream);
int bw_rad_cast           (const RadArgs*, RadStream);

/* RoPE & KV store (bw_rope_kv.cu) */
int bw_rad_rope     (const RadArgs*, RadStream);
int bw_rad_kv_store (const RadArgs*, RadStream);

/* Paged attention (bw_attn.cu) */
int bw_rad_attn_paged (const RadArgs*, RadStream);

/* Dense GEMM & logits (bw_gemm.cu) */
int      bw_rad_gemm_init      (const RadParam*, int, int, int, void**);
int64_t  bw_rad_gemm_scratch   (const RadArgs*);
int      bw_rad_gemm_nt        (const RadArgs*, RadStream);
int      bw_rad_logits_gemm    (const RadArgs*, RadStream);
uint64_t bw_gemm_lt_hits       (void);
uint64_t bw_gemm_fallback_hits (void);
void     bw_gemm_shutdown      (void);

/* Quantized dequant (bw_iqr.cu) */
int bw_rad_dequant_w4 (const RadArgs*, RadStream);

/* Sampling (bw_sample.cu) */
int bw_rad_sample_temp   (const RadArgs*, RadStream);
int bw_rad_sample_topk   (const RadArgs*, RadStream);
int bw_rad_sample_pick   (const RadArgs*, RadStream);
int bw_rad_sample_argmax (const RadArgs*, RadStream);

/* HATS / CAST v3+ & Code-000 extensions (bw_hc.cu) */
int bw_rad_hc_project         (const RadArgs*, RadStream);
int bw_rad_hc_cast_route      (const RadArgs*, RadStream);
int bw_rad_hc_cast_add        (const RadArgs*, RadStream);
int bw_rad_hc_token_gate_eval (const RadArgs*, RadStream);

/* ================================================================== operand shape hooks */
int bw_shape_rmsnorm            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rmsnorm_add        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_layernorm          (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_add                (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mul                (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_mul_weight         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_scale_rows         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_silu_mul           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_swiglu_clamped     (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gelu_mul           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_act_mul            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_lerp_sigmoid       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_embed_lookup       (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gather_rows        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_cast               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_rope               (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_kv_store           (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_attn_paged         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_gemm_nt            (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_logits_gemm        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_dequant_w4         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_temp        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_topk        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_pick        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_sample_argmax      (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_project         (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_cast_route      (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_cast_add        (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_hc_token_gate_eval (const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* RAD_BW_PLUGIN_H */
