/* bw_stubs.cpp -- weak fallback stubs for host-only schema probe builds.
 *
 * When libbw is compiled with CUDA (RAD_CUDA_FOUND=ON), every strong definition in bw_*.cu
 * overrides these weak symbols at link time. On CPU-only hosts without nvcc, tests link
 * bw_plugin.cpp + bw_rows.cpp + bw_shapes.cpp + bw_iqr_layout.cpp + bw_stubs.cpp to verify
 * 0 schema disagreements via rad-schemas and ops_doc_check.sh.
 */
#include "bw_plugin.h"

extern "C" __attribute__((weak)) const char* bw_build_target(void) {
    return "host";
}
extern "C" __attribute__((weak)) int bw_arch_supported(int /*major*/, int /*minor*/) {
    return 0;
}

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
BW_WEAK_STUB(bw_rad_kv_store_streamed)
BW_WEAK_STUB(bw_rad_qkv_norm_rope)
BW_WEAK_STUB(bw_rad_qkv_norm_rope_kv_store)
BW_WEAK_STUB(bw_rad_qk_norm_rope_gate)
BW_WEAK_STUB(bw_rad_qk_norm_rope_gate_kv_store)
BW_WEAK_STUB(bw_rad_qk_norm_rope_gate_kv_store_streamed)
BW_WEAK_STUB(bw_rad_kv_resolve)
BW_WEAK_STUB(bw_rad_attn_paged)
BW_WEAK_STUB(bw_rad_attn_paged_lse)
BW_WEAK_STUB(bw_rad_attn_paged_ahead)
/* OMNI-ONLY — DO NOT UPSTREAM: Multilingual Vocab Guard v2 */
BW_WEAK_STUB(bw_rad_sample_mguard_gate)
BW_WEAK_STUB(bw_rad_sample_mguard_apply)
BW_WEAK_STUB(bw_rad_dflash_tree)
BW_WEAK_STUB(bw_rad_dfly2_init_block)
BW_WEAK_STUB(bw_rad_dfly2_intra_merge)
BW_WEAK_STUB(bw_rad_dfly2_block_gated_attn)
BW_WEAK_STUB(bw_rad_gemm_nt)
BW_WEAK_STUB(bw_rad_logits_gemm)
BW_WEAK_STUB(bw_rad_logits_gemm_i8)
#ifdef RAD_OMNI_ONLY
BW_WEAK_STUB(bw_rad_head_screen_pack_bf16)
BW_WEAK_STUB(bw_rad_head_screen_pack_i8)
BW_WEAK_STUB(bw_rad_head_screen_top256)
BW_WEAK_STUB(bw_rad_logits_gemm_indexed_bf16)
BW_WEAK_STUB(bw_rad_logits_gemm_indexed_i8)
#endif
BW_WEAK_STUB(bw_rad_gemm_iqr)
BW_WEAK_STUB(bw_rad_ktqi_dense)
BW_WEAK_STUB(bw_rad_ktqi_actq)
BW_WEAK_STUB(bw_rad_ktqi_nt_prep)
BW_WEAK_STUB(bw_rad_ktqi_rerank)
BW_WEAK_STUB(bw_rad_ktqi_moe_gu)
BW_WEAK_STUB(bw_rad_ktqi_moe_dn)
BW_WEAK_STUB(bw_rad_ktqi_moe_up)
BW_WEAK_STUB(bw_rad_ktqi_moe_gu4)
BW_WEAK_STUB(bw_rad_ktqi_moe_dn4)
BW_WEAK_STUB(bw_rad_ktqi_moe_dng)
BW_WEAK_STUB(bw_rad_embed_ktqi)
BW_WEAK_STUB(bw_rad_embed_tq)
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
BW_WEAK_STUB(bw_rad_sample_logit_bias)
BW_WEAK_STUB(bw_rad_sample_topk)
BW_WEAK_STUB(bw_rad_sample_topp)
BW_WEAK_STUB(bw_rad_sample_minp)
BW_WEAK_STUB(bw_rad_sample_typical)
BW_WEAK_STUB(bw_rad_sample_xtc)
BW_WEAK_STUB(bw_rad_sample_pick)
BW_WEAK_STUB(bw_rad_sample_reject)
BW_WEAK_STUB(bw_rad_sample_argmax)
BW_WEAK_STUB(bw_rad_sample_logprobs)
BW_WEAK_STUB(bw_rad_hc_project)
BW_WEAK_STUB(bw_rad_hc_cast_route)
BW_WEAK_STUB(bw_rad_hc_cast_add)
BW_WEAK_STUB(bw_rad_hc_token_gate_eval)
BW_WEAK_STUB(bw_rad_rmsnorm_p)
BW_WEAK_STUB(bw_rad_scale)
BW_WEAK_STUB(bw_rad_sigmoid)
BW_WEAK_STUB(bw_rad_silu)
BW_WEAK_STUB(bw_rad_gelu)
BW_WEAK_STUB(bw_rad_gelu_tanh)
BW_WEAK_STUB(bw_rad_clamp)
BW_WEAK_STUB(bw_rad_logit_softcap)
BW_WEAK_STUB(bw_rad_scatter_rows)
BW_WEAK_STUB(bw_rad_ds41_rope_rows)
BW_WEAK_STUB(bw_rad_rope_table)
BW_WEAK_STUB(bw_rad_qk_norm_rope)
BW_WEAK_STUB(bw_rad_hc_enter)
BW_WEAK_STUB(bw_rad_hc_read)
BW_WEAK_STUB(bw_rad_hc_write)
BW_WEAK_STUB(bw_rad_mtp_enter)
BW_WEAK_STUB(bw_rad_mhc_pre)
BW_WEAK_STUB(bw_rad_mhc_pre_partial)
BW_WEAK_STUB(bw_rad_mhc_pre_finish)
BW_WEAK_STUB(bw_rad_mhc_post)
BW_WEAK_STUB(bw_rad_mhc_contract)
BW_WEAK_STUB(bw_rad_mhc_mix)
BW_WEAK_STUB(bw_rad_mhc_collapse)
BW_WEAK_STUB(bw_rad_mhc_head)
BW_WEAK_STUB(bw_rad_stream_gate_add)
BW_WEAK_STUB(bw_rad_gdn_conv_prep)
BW_WEAK_STUB(bw_rad_gdn_conv_update)
BW_WEAK_STUB(bw_rad_gdn_conv_update_tree)
BW_WEAK_STUB(bw_rad_gdn_kkt_solve)
BW_WEAK_STUB(bw_rad_gdn_chunk_scan)
BW_WEAK_STUB(bw_rad_gdn_recurrent_update)
BW_WEAK_STUB(bw_rad_gdn_recurrent_update_tree)
BW_WEAK_STUB(bw_rad_gdn_conv_recurrent_update)
BW_WEAK_STUB(bw_rad_gdn_conv_recurrent_update_tree)
BW_WEAK_STUB(bw_rad_gdn_gated_rmsnorm)
#ifdef RAD_OMNI_ONLY
BW_WEAK_STUB(bw_rad_recurrent_state_edit)
#endif
BW_WEAK_STUB(bw_rad_conv1d_dw)
BW_WEAK_STUB(bw_rad_router_topk)
BW_WEAK_STUB(bw_rad_router_sigmoid_topk)
BW_WEAK_STUB(bw_rad_router_scored_topk)
BW_WEAK_STUB(bw_rad_router_sigmoid_group_topk)
BW_WEAK_STUB(bw_rad_moe_scatter)
BW_WEAK_STUB(bw_rad_router_topk_scatter)
BW_WEAK_STUB(bw_rad_router_gemm_topk_scatter)
BW_WEAK_STUB(bw_rad_moe_gather)
BW_WEAK_STUB(bw_rad_moe_gemm)
BW_WEAK_STUB(bw_rad_moe_gemm_iqr)
BW_WEAK_STUB(bw_rad_moe_gemm_iqr_mod4)
BW_WEAK_STUB(bw_rad_moe_gemm_i8a8)
BW_WEAK_STUB(bw_rad_moe_gemm_i8a8_mod4)
BW_WEAK_STUB(bw_rad_moe_gemm_w4a8)
BW_WEAK_STUB(bw_rad_moe_gemm_fp8)
BW_WEAK_STUB(bw_rad_moe_gemm_fp8_mod4)
BW_WEAK_STUB(bw_rad_moe_gemm_mxfp4a8)
BW_WEAK_STUB(bw_rad_moe_gemm_mxfp4a8_mod4)
BW_WEAK_STUB(bw_rad_attn_paged_tree)
BW_WEAK_STUB(bw_rad_attn_dense)
BW_WEAK_STUB(bw_rad_gemm_nt_bias)
BW_WEAK_STUB(bw_rad_gemm_nt_f32)
BW_WEAK_STUB(bw_rad_gemm_fp8a8)
BW_WEAK_STUB(bw_rad_gemm_w4a8)
BW_WEAK_STUB(bw_rad_gemm_mxfp4a8)
BW_WEAK_STUB(bw_rad_quant_act_fp8)
BW_WEAK_STUB(bw_rad_rmsnorm_quant_fp8)
BW_WEAK_STUB(bw_rad_gated_quant_fp8)
BW_WEAK_STUB(bw_rad_gate_quant_fp8)
BW_WEAK_STUB(bw_rad_rmsnorm_quant_i8)
BW_WEAK_STUB(bw_rad_rmsnorm_quant_i8g)
BW_WEAK_STUB(bw_rad_gelu_mul_quant_i8)
BW_WEAK_STUB(bw_rad_gelu_mul_quant_i8g)
BW_WEAK_STUB(bw_rad_gemm_nt_q_gated)
BW_WEAK_STUB(bw_rad_embed_lookup_q)
BW_WEAK_STUB(bw_rad_ple_gate)
BW_WEAK_STUB(bw_rad_ple_conv)
BW_WEAK_STUB(bw_rad_ngram_ids)
BW_WEAK_STUB(bw_rad_grid_embed)
BW_WEAK_STUB(bw_rad_grid_embed_hw)
BW_WEAK_STUB(bw_rad_grid_embed_pad)
BW_WEAK_STUB(bw_rad_pool_rows)
BW_WEAK_STUB(bw_rad_pool_cols)
BW_WEAK_STUB(bw_rad_relu)
BW_WEAK_STUB(bw_rad_situ_mul)
BW_WEAK_STUB(bw_rad_swiglu_step)
BW_WEAK_STUB(bw_rad_iota)
BW_WEAK_STUB(bw_rad_scatter_add_rows)
BW_WEAK_STUB(bw_rad_pixtral_merge)
BW_WEAK_STUB(bw_rad_window_order)
BW_WEAK_STUB(bw_rad_table_add)
BW_WEAK_STUB(bw_rad_mla_project)
BW_WEAK_STUB(bw_rad_mla_attn)
BW_WEAK_STUB(bw_rad_mla_attn_sparse)
BW_WEAK_STUB(bw_rad_qsa_block_key)
BW_WEAK_STUB(bw_rad_qsa_score)
BW_WEAK_STUB(bw_rad_qsa_select)
BW_WEAK_STUB(bw_rad_qsa_tail_store)
BW_WEAK_STUB(bw_rad_qsa_work)
BW_WEAK_STUB(bw_rad_attn_paged_sink)
BW_WEAK_STUB(bw_rad_dflash_markov_greedy)
BW_WEAK_STUB(bw_rad_dflash_markov_greedy_f32)
BW_WEAK_STUB(bw_rad_pair_argmax)
BW_WEAK_STUB(bw_rad_embed_lookup_planes)
BW_WEAK_STUB(bw_rad_quant_roundtrip)
BW_WEAK_STUB(bw_rad_softmax_pool)
BW_WEAK_STUB(bw_rad_attn_sparse_sink)
BW_WEAK_STUB(bw_rad_index_score)
BW_WEAK_STUB(bw_rad_index_candidates)
BW_WEAK_STUB(bw_rad_index_topk)
BW_WEAK_STUB(bw_rad_entry_store)
BW_WEAK_STUB(bw_rad_token_map)
BW_WEAK_STUB(bw_rad_all_reduce_oneshot)
BW_WEAK_STUB(bw_rad_all_reduce_twoshot)
BW_WEAK_STUB(bw_rad_all_gather)
BW_WEAK_STUB(bw_rad_ar_rmsnorm)
BW_WEAK_STUB(bw_rad_lora_shrink)
BW_WEAK_STUB(bw_rad_lora_expand)
BW_WEAK_STUB(bw_rad_lora_expand_mm)
BW_WEAK_STUB(bw_rad_mtp_couple_propose)
BW_WEAK_STUB(bw_rad_mtp_couple_verify)
BW_WEAK_STUB(bw_rad_dflash_couple_propose)
BW_WEAK_STUB(bw_rad_mtp_trav_verify)
BW_WEAK_STUB(bw_rad_sub_i32)
BW_WEAK_STUB(bw_rad_add_rmsnorm)
BW_WEAK_STUB(bw_rad_relu2_clamped)
BW_WEAK_STUB(bw_rad_relu2_clamped_quant_fp8)
BW_WEAK_STUB(bw_rad_relu2_clamped_had_quant_i8g)
BW_WEAK_STUB(bw_rad_wres_read)
BW_WEAK_STUB(bw_rad_wres_write)
BW_WEAK_STUB(bw_rad_wres_read_had_quant_i8g)
BW_WEAK_STUB(bw_rad_gdp_gate_norm_had_quant_i8g)
BW_WEAK_STUB(bw_rad_gdp_update)
BW_WEAK_STUB(bw_rad_gdp_chunk)
BW_WEAK_STUB(bw_rad_dsa_quant)
BW_WEAK_STUB(bw_rad_kv_store_fp8ds)
BW_WEAK_STUB(bw_rad_dsa_index_store)
BW_WEAK_STUB(bw_rad_dsa_token_score)
BW_WEAK_STUB(bw_rad_dsa_token_select)
BW_WEAK_STUB(bw_rad_mqa_attn_sparse)
BW_WEAK_STUB(bw_rad_pixtral_rope)
BW_WEAK_STUB(bw_rad_embed_attn)
BW_WEAK_STUB(bw_rad_gram_accum)
BW_WEAK_STUB(bw_rad_rel_sinusoid)
BW_WEAK_STUB(bw_rad_conv2d)
BW_WEAK_STUB(bw_rad_attn_local_rel)

extern "C" __attribute__((weak)) int bw_rad_ar_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_E_UNSUPPORTED;
}
extern "C" __attribute__((weak)) int bw_rad_ar_host_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_E_UNSUPPORTED;
}
extern "C" __attribute__((weak)) int bw_rad_ar_gather_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_E_UNSUPPORTED;
}
extern "C" __attribute__((weak)) int bw_rad_ar_gather_host_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_E_UNSUPPORTED;
}
extern "C" __attribute__((weak)) int bw_rad_ar_rmsnorm_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_E_UNSUPPORTED;
}
extern "C" __attribute__((weak)) int bw_rad_ar_rmsnorm_host_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_E_UNSUPPORTED;
}
extern "C" __attribute__((weak)) void bw_rad_ar_fini(void*) {}
extern "C" __attribute__((weak)) void bw_ar_shutdown(void) {}

extern "C" __attribute__((weak)) int bw_rad_gemm_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    return RAD_OK;
}
extern "C" __attribute__((weak)) void bw_rad_gemm_fini(void*) {}
extern "C" __attribute__((weak)) int64_t bw_rad_gemm_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_gemm_iqr_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_hc_read_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_mtp_enter_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_row_topk_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_moe_gather_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_attn_paged_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_mla_attn_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_mla_attn_sparse_scratch(const RadArgs*) { return 0; }
extern "C" __attribute__((weak)) int64_t bw_rad_kv_resolve_scratch(const RadArgs*) { return 0; }
#ifdef RAD_OMNI_ONLY
extern "C" __attribute__((weak)) int64_t bw_rad_head_screen_top256_scratch(const RadArgs*) { return 0; }
#endif
extern "C" __attribute__((weak)) uint64_t bw_gemm_lt_hits(void) { return 0; }
extern "C" __attribute__((weak)) uint64_t bw_gemm_fallback_hits(void) { return 0; }
extern "C" __attribute__((weak)) void*    bw_shared_lt_handle(int, int) { return nullptr; }
extern "C" __attribute__((weak)) uint64_t bw_mla_lt_hits(void) { return 0; }
extern "C" __attribute__((weak)) void     bw_mla_lt_cache_clear(void) {}
extern "C" __attribute__((weak)) void     bw_gemm_shutdown(void) {}
