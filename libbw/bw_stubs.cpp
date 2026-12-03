/* bw_stubs.cpp -- weak fallback stubs for host-only schema probe builds.
 *
 * When libbw is compiled with CUDA (RAD_CUDA_FOUND=ON), every strong definition in bw_*.cu
 * overrides these weak symbols at link time. On CPU-only hosts without nvcc, tests link
 * bw_plugin.cpp + bw_rows.cpp + bw_shapes.cpp + bw_iqr_layout.cpp + bw_stubs.cpp to verify
 * 0 schema disagreements via rad-schemas and ops_doc_check.sh.
 */
#include "bw_plugin.h"

#define BW_WEAK_STUB(fn) \
    extern "C" __attribute__((weak)) int fn(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

BW_WEAK_STUB(bw_rad_rmsnorm)
BW_WEAK_STUB(bw_rad_rmsnorm_add)
BW_WEAK_STUB(bw_rad_layernorm)
BW_WEAK_STUB(bw_rad_add)
BW_WEAK_STUB(bw_rad_mul)
BW_WEAK_STUB(bw_rad_mul_weight)
BW_WEAK_STUB(bw_rad_scale_rows)
BW_WEAK_STUB(bw_rad_silu_mul)
BW_WEAK_STUB(bw_rad_swiglu_clamped)
BW_WEAK_STUB(bw_rad_gelu_mul)
BW_WEAK_STUB(bw_rad_act_mul)
BW_WEAK_STUB(bw_rad_lerp_sigmoid)
BW_WEAK_STUB(bw_rad_fill)
BW_WEAK_STUB(bw_rad_embed_lookup)
BW_WEAK_STUB(bw_rad_gather_rows)
BW_WEAK_STUB(bw_rad_cast)
BW_WEAK_STUB(bw_rad_rope)
BW_WEAK_STUB(bw_rad_kv_store)
BW_WEAK_STUB(bw_rad_qkv_norm_rope_kv_store)
BW_WEAK_STUB(bw_rad_attn_paged)
BW_WEAK_STUB(bw_rad_gemm_nt)
BW_WEAK_STUB(bw_rad_logits_gemm)
BW_WEAK_STUB(bw_rad_logits_gemm_i8)
BW_WEAK_STUB(bw_rad_gemm_iqr)
BW_WEAK_STUB(bw_rad_gemm_i8a8)
BW_WEAK_STUB(bw_rad_gemm_w2a8)
BW_WEAK_STUB(bw_rad_gemm_w8a8)
BW_WEAK_STUB(bw_rad_dequant_w4)
BW_WEAK_STUB(bw_rad_had_quant_act_i8g)
BW_WEAK_STUB(bw_rad_rmsnorm_had_quant_i8g)
BW_WEAK_STUB(bw_rad_gated_had_quant_i8g)
BW_WEAK_STUB(bw_rad_swiglu_clamped_had_quant_i8g)
BW_WEAK_STUB(bw_rad_gate_had_quant_i8g)
BW_WEAK_STUB(bw_rad_quant_act_i8g)
BW_WEAK_STUB(bw_rad_quant_act_i8)
BW_WEAK_STUB(bw_rad_dflash_conv)
BW_WEAK_STUB(bw_rad_dflash_select)
BW_WEAK_STUB(bw_rad_row_topk)
BW_WEAK_STUB(bw_rad_row_topk_merge)
BW_WEAK_STUB(bw_rad_logit_rerank_bf16)
BW_WEAK_STUB(bw_rad_logit_rerank_i8)
BW_WEAK_STUB(bw_rad_sample_penalties)
BW_WEAK_STUB(bw_rad_sample_dry)
BW_WEAK_STUB(bw_rad_sample_ngram_ban)
BW_WEAK_STUB(bw_rad_sample_temp)
BW_WEAK_STUB(bw_rad_sample_mask)
BW_WEAK_STUB(bw_rad_sample_topk)
BW_WEAK_STUB(bw_rad_sample_topp)
BW_WEAK_STUB(bw_rad_sample_minp)
BW_WEAK_STUB(bw_rad_sample_typical)
BW_WEAK_STUB(bw_rad_sample_xtc)
BW_WEAK_STUB(bw_rad_sample_pick)
BW_WEAK_STUB(bw_rad_sample_argmax)
BW_WEAK_STUB(bw_rad_sample_logprobs)
BW_WEAK_STUB(bw_rad_hc_project)
BW_WEAK_STUB(bw_rad_hc_cast_route)
BW_WEAK_STUB(bw_rad_hc_cast_add)
BW_WEAK_STUB(bw_rad_hc_token_gate_eval)

extern "C" __attribute__((weak)) int bw_rad_gemm_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_OK;
}
extern "C" __attribute__((weak)) int64_t bw_rad_gemm_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) uint64_t bw_gemm_lt_hits(void) { return 0; }
extern "C" __attribute__((weak)) uint64_t bw_gemm_fallback_hits(void) { return 0; }
extern "C" __attribute__((weak)) void bw_gemm_shutdown(void) {}
