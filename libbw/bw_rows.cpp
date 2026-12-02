/* bw_rows.cpp -- op schemas and kernel registration table for libbw (NVIDIA Blackwell sm_120).
 *
 * Pure host C++ (no CUDA headers). Every op schema declared here matches libref/ref_registry.cpp
 * and docs/OPS.md byte-for-byte (verified by tests/kernel_schema_sync.sh and
 * tools/ops_doc_check.sh with 0 disagreements).
 */
#include "bw_plugin.h"

#include <cstring>

#define P_INT(k)   { k, RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE }
#define P_INTO(k)  { k, RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE }
#define P_INTD(k)  { k, RAD_P_INT, RAD_DERIVED,  RAD_PROLE_NONE }
#define P_STR(k)   { k, RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE }
#define P_STRO(k)  { k, RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE }
#define P_F64(k)   { k, RAD_P_F64, RAD_REQUIRED, RAD_PROLE_NONE }
#define P_F64O(k)  { k, RAD_P_F64, RAD_OPTIONAL, RAD_PROLE_NONE }

#define OPD(n)     { n, RAD_OPD_IN,     0 }
#define OPD_O(n)   { n, RAD_OPD_IN,     1 }
#define OUT(n)     { n, RAD_OPD_OUT,    0 }
#define OUT_O(n)   { n, RAD_OPD_OUT,    1 }
#define INOUT(n)   { n, RAD_OPD_INOUT,  0 }
#define INOUT_O(n) { n, RAD_OPD_INOUT,  1 }
#define WGT(n)     { n, RAD_OPD_WEIGHT, 0 }
#define WGT_O(n)   { n, RAD_OPD_WEIGHT, 1 }

#define ARR(a) (a), (int)(sizeof(a) / sizeof((a)[0]))

/* ================================================================== op schemas (100% synced) */

static const RadParamSpec   pRmsnorm[] = { P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"),
                                           P_F64O("wadd"), P_F64O("mult") };
static const RadOperandSpec oRmsnorm[] = { OPD("x"), WGT_O("w"), OUT("y") };

static const RadParamSpec   pRmsnormAdd[] = { P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"),
                                              P_F64O("wadd") };
static const RadOperandSpec oRmsnormAdd[] = { OPD("x"), OPD("residual"), WGT("w"),
                                              OUT("y"), OUT("residual_out") };

static const RadParamSpec   pLayernorm[] = { P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype") };
static const RadOperandSpec oLayernorm[] = { OPD("x"), WGT("w"), WGT_O("b"), OUT("y") };

static const RadParamSpec   pAdd[]    = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("div") };
static const RadParamSpec   pMnD[]    = { P_INT("M"), P_INT("n"), P_STR("dtype") };
static const RadOperandSpec oBinary[] = { OPD("a"), OPD("b"), OUT("y") };

static const RadParamSpec   pMulWeight[] = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_INTO("scalar") };
static const RadOperandSpec oMulWeight[] = { OPD("x"), WGT("w"), OUT("y") };

static const RadParamSpec   pScaleRows[] = { P_INT("M"), P_INT("n"), P_STR("act"), P_STR("dtype") };
static const RadOperandSpec oScaleRows[] = { OPD("x"), OPD("s"), OPD_O("add"), OUT("y") };

static const RadOperandSpec oGateUp[] = { OPD("gate_up"), OUT("y") };
static const RadParamSpec   pSwigluClamped[] = { P_INT("M"), P_INT("n"), P_F64("limit"), P_STR("dtype") };
static const RadParamSpec   pActMul[] = { P_INT("M"), P_INT("n"), P_STR("act"), P_STR("dtype") };

static const RadOperandSpec oLerpSigmoid[] = { OPD("a"), OPD("b"), WGT("w"), OUT("y") };

static const RadParamSpec   pEmbedM[] = { P_INT("M"), P_INT("n_embd"), P_INT("n_vocab"),
                                          P_STR("dtype"), P_INTO("vocab_offset"),
                                          P_F64O("wscale"), P_F64O("mult") };
static const RadOperandSpec oEmbed[]  = { OPD("tokens"), WGT("wte"), OUT("x") };

static const RadOperandSpec oGather[] = { OPD("x"), OPD("idx"), OUT("y") };

static const RadParamSpec   pCast[]  = { P_INT("M"), P_INT("n"), P_STR("from"), P_STR("to") };
static const RadOperandSpec oUnary[] = { OPD("x"), OUT("y") };

static const RadParamSpec pRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("scale"), P_STR("mode"), P_INTO("rotary_dim"),
    P_STRO("sections"), P_F64O("yarn_factor"), P_F64O("yarn_low"),
    P_F64O("yarn_high"), P_F64O("yarn_magnitude"), P_STRO("ladder"),
    P_F64O("llama3_factor"), P_F64O("llama3_low"), P_F64O("llama3_high"),
    P_F64O("llama3_orig"), P_INTO("rotary_offset"), P_INTO("inverse")
};
static const RadOperandSpec oRope[] = { INOUT("qkv"), OPD("positions") };

static const RadParamSpec pKvStore[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head_kv"), P_INT("block_size"),
    P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale")
};
static const RadOperandSpec oKvStore[] = {
    OPD("k"), OPD("v"), OPD("slot_mapping"), INOUT("kv_cache")
};

static const RadParamSpec pAttnPaged[] = {
    P_INT("q_len"), P_INT("head_dim"), P_INT("gqa"), P_INTD("block_size"), P_INT("causal"),
    P_INT("window"), P_STR("q_dtype"), P_STR("kv_dtype"), P_F64O("scale"), P_INTO("max_ctx"),
    P_INTO("n_head"), P_INTO("max_seqs"), P_INTO("prefill_fp8")
};
static const RadOperandSpec oAttnPaged[] = {
    OPD("q"), OPD("kv_cache"), OPD("block_table"), OPD("seqused"),
    OPD_O("k_descale"), OPD_O("v_descale"), OPD_O("cu_seqlens"), OUT("out")
};

static const RadParamSpec   pGemm[] = { P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype") };
static const RadOperandSpec oGemm[] = { OPD("a"), WGT("b"), OUT("y") };

static const RadParamSpec   pLogits[] = { P_INT("M"), P_INT("n_vocab"), P_INT("n_embd"), P_STR("dtype") };
static const RadOperandSpec oLogits[] = { OPD("x"), WGT("lm_head"), OUT("logits") };

static const RadParamSpec   pDequantW4[] = { P_INT("N"), P_INT("K"), P_INT("group"), P_STR("dtype"), P_INT("twos") };
static const RadOperandSpec oDequantW4[] = { WGT("wq"), WGT("ws"), OUT("y") };

static const RadParamSpec   pMVocab[] = { P_INT("M"), P_INT("n_vocab") };
static const RadParamSpec   pMCand[]  = { P_INT("M"), P_INT("n_cand") };
static const RadParamSpec   pTopk[]   = { P_INT("M"), P_INT("n_vocab"), P_INTO("vocab_off") };
static const RadOperandSpec oTemp[]   = { INOUT("logits"), OPD("params") };
static const RadOperandSpec oTopk[]   = { OPD("logits"), OPD("params"), OUT("cand_idx"), OUT("cand_val"), OUT_O("pairs") };
static const RadOperandSpec oPick[]   = { OPD("cand_idx"), OPD("cand_val"), OPD("params"), OUT("token") };
static const RadOperandSpec oArgmax[] = { OPD("logits"), OPD("params"), OUT("token") };

static const RadParamSpec pHcProject[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_F64("scale"),
    P_INTO("layer_idx"), P_INTO("cond_slots"), P_STR("dtype")
};
static const RadOperandSpec oHcProject[] = {
    INOUT("h"), OPD("v"), OPD("on"), OPD_O("cond_on"), OPD_O("cond_tbl"), INOUT_O("cond_state")
};

static const RadParamSpec pHcCastRoute[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("n_routes"), P_INT("max_slots"),
    P_F64("min_margin"), P_F64O("soft_margin"), P_F64O("top2_min_score"),
    P_INTO("ood_rank"), P_INTO("ood_whiten_mode"), P_INTO("router_full_stream"), P_STR("dtype")
};
static const RadOperandSpec oHcCastRoute[] = {
    OPD("h"), OPD("rtbl"), OPD("on"), INOUT("seq_route"), INOUT_O("tok_route"), INOUT_O("ood_dist")
};

static const RadParamSpec pHcCastAdd[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("n_routes"), P_INT("n_experts"),
    P_INT("max_slots"), P_INT("post_router"), P_INTO("inject_mode"),
    P_F64O("target_proj"), P_INTO("layer_idx"), P_INTO("n_gates"), P_STR("dtype")
};
static const RadOperandSpec oHcCastAdd[] = {
    INOUT("h"), OPD("dir"), OPD("rmap"), OPD("seq_route"), OPD("on"),
    OPD_O("tok_route"), OPD_O("gate_u"), OPD_O("gate_tbl")
};

static const RadParamSpec pHcTokenGateEval[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("n_gates"), P_INT("max_slots"), P_STR("dtype")
};
static const RadOperandSpec oHcTokenGateEval[] = {
    OPD("h"), OPD("gate_tbl"), OPD("on"), OPD("gate_state"), OUT("row_scores"), OUT("row_u")
};

static const RadOpSchema kBwSchemas[] = {
    { "rmsnorm",            ARR(pRmsnorm),         ARR(oRmsnorm),         "RMSNorm on Blackwell sm_120." },
    { "rmsnorm_add",        ARR(pRmsnormAdd),      ARR(oRmsnormAdd),      "Fused residual add + RMSNorm on Blackwell sm_120." },
    { "layernorm",          ARR(pLayernorm),       ARR(oLayernorm),       "LayerNorm on Blackwell sm_120." },
    { "add",                ARR(pAdd),             ARR(oBinary),          "Elementwise add on Blackwell sm_120." },
    { "mul",                ARR(pMnD),             ARR(oBinary),          "Elementwise mul on Blackwell sm_120." },
    { "mul_weight",         ARR(pMulWeight),       ARR(oMulWeight),       "Weight multiply on Blackwell sm_120." },
    { "scale_rows",         ARR(pScaleRows),       ARR(oScaleRows),       "Per-row gated scale (+ optional add) on Blackwell sm_120." },
    { "silu_mul",           ARR(pMnD),             ARR(oGateUp),          "SwiGLU (silu(gate)*up) on Blackwell sm_120." },
    { "swiglu_clamped",     ARR(pSwigluClamped),   ARR(oGateUp),          "Clamped SwiGLU on Blackwell sm_120." },
    { "gelu_mul",           ARR(pMnD),             ARR(oGateUp),          "GeGLU (gelu(gate)*up) on Blackwell sm_120." },
    { "act_mul",            ARR(pActMul),          ARR(oBinary),          "Activation(a) * b on Blackwell sm_120." },
    { "lerp_sigmoid",       ARR(pMnD),             ARR(oLerpSigmoid),     "Ripple/Ricursive lerp(a, b, rd(sigmoid(w[0]))) on Blackwell sm_120." },
    { "embed_lookup",       ARR(pEmbedM),          ARR(oEmbed),           "Embedding gather on Blackwell sm_120." },
    { "gather_rows",        ARR(pMnD),             ARR(oGather),          "Row gather on Blackwell sm_120." },
    { "cast",               ARR(pCast),            ARR(oUnary),           "Exact RTNE dtype cast on Blackwell sm_120." },
    { "rope",               ARR(pRope),            ARR(oRope),            "Rotary position embedding on Blackwell sm_120." },
    { "kv_store",           ARR(pKvStore),         ARR(oKvStore),         "Paged KV cache store on Blackwell sm_120." },
    { "attn_paged",         ARR(pAttnPaged),       ARR(oAttnPaged),       "Paged FlashAttention-style warp-cooperative attention on Blackwell sm_120." },
    { "gemm_nt",            ARR(pGemm),            ARR(oGemm),            "cuBLASLt BF16/FP16/F32 dense GEMM (Y = A @ B^T) on Blackwell sm_120." },
    { "logits_gemm",        ARR(pLogits),          ARR(oLogits),          "cuBLASLt LM head logits projection on Blackwell sm_120." },
    { "dequant_w4",         ARR(pDequantW4),       ARR(oDequantW4),       "4-bit fragment-order dequantization on Blackwell sm_120." },
    { "sample_temp",        ARR(pMVocab),          ARR(oTemp),            "Per-row temperature scaling on Blackwell sm_120." },
    { "sample_topk",        ARR(pTopk),            ARR(oTopk),            "Top-k logit selection on Blackwell sm_120." },
    { "sample_pick",        ARR(pMCand),           ARR(oPick),            "Seeded inverse-CDF sampling on Blackwell sm_120." },
    { "sample_argmax",      ARR(pMVocab),          ARR(oArgmax),          "Greedy argmax sampling on Blackwell sm_120." },
    { "hc_project",         ARR(pHcProject),       ARR(oHcProject),       "Control-vector projection & CAST conditional probe on Blackwell sm_120." },
    { "hc_cast_route",      ARR(pHcCastRoute),     ARR(oHcCastRoute),     "CAST v3+ ridge router (full-stream + OOD whitening) on Blackwell sm_120." },
    { "hc_cast_add",        ARR(pHcCastAdd),       ARR(oHcCastAdd),       "CAST v3+ steering injection (norm-preserving + target-cos + token gates) on Blackwell sm_120." },
    { "hc_token_gate_eval", ARR(pHcTokenGateEval), ARR(oHcTokenGateEval), "CAST v3+ commit-only Leaky-PID & soft-ramp token gate evaluator on Blackwell sm_120." },
};

/* ================================================================== constraint sets */

static const RadConstraint cFloatDt[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cActMul[] = {
    { "act",   RAD_C_IN, 0, "silu,gelu,gelu_tanh,sigmoid,quick_gelu,relu" },
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cFloatCast[] = {
    { "from", RAD_C_IN, 0, "bf16,f16,f32,fp8_e4m3" },
    { "to",   RAD_C_IN, 0, "bf16,f16,f32,fp8_e4m3" },
};
static const RadConstraint cGemmDense[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cKvStore[] = {
    { "block_size", RAD_C_EQ, 16, nullptr },
    { "kv_dtype",   RAD_C_IN,  0, "bf16,f16,fp8_e4m3,i8" },
};
static const RadConstraint cAttnPagedClean[] = {
    { "block_size", RAD_C_EQ, 16, nullptr },
    { "head_dim",   RAD_C_GE, 32, nullptr },
    { "head_dim",   RAD_C_LE, 256, nullptr },
    { "gqa",        RAD_C_GE,  1, nullptr },
    { "gqa",        RAD_C_LE, 16, nullptr },
    { "q_dtype",    RAD_C_IN,  0, "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0, "bf16,f16,fp8_e4m3,i8" },
};
static const RadConstraint cDequantW4[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cScaleRows[] = {
    { "act",   RAD_C_IN, 0, "sigmoid,none" },
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cRope[] = {
    { "mode", RAD_C_IN, 0, "neox,gptj,mrope,imrope,axial" },
};
static const RadConstraint cNone[] = {
    { "M", RAD_C_GE, 1, nullptr },
};

#define BW_ROW_EX(name_, op_, fam_, doc_, prio_, c_, init_, fn_, scratch_, sh_, caps_) { \
    name_, op_, fam_, doc_, "any", "bf16,f16,f32",                                       \
    RAD_DOMAIN_DEVICE, prio_,                                                            \
    ARR(c_), nullptr, 0, nullptr,                                                        \
    init_, nullptr, fn_, scratch_, nullptr, nullptr,                                     \
    sh_, nullptr, nullptr, caps_                                                         \
}

#define BW_ROW(name_, op_, fam_, doc_, prio_, c_, fn_, sh_, caps_) \
    BW_ROW_EX(name_, op_, fam_, doc_, prio_, c_, nullptr, fn_, nullptr, sh_, caps_)

static const RadKernelInfo kBwKernels[] = {
    BW_ROW("bw_rmsnorm",            "rmsnorm",            "norm",   "sm_120 RMSNorm",              BW_PRIO_ONLY,       cFloatDt,        bw_rad_rmsnorm,            bw_shape_rmsnorm,            0),
    BW_ROW("bw_rmsnorm_add",        "rmsnorm_add",        "norm",   "sm_120 fused residual+RMSNorm", BW_PRIO_ONLY,     cFloatDt,        bw_rad_rmsnorm_add,        bw_shape_rmsnorm_add,        0),
    BW_ROW("bw_layernorm",          "layernorm",          "norm",   "sm_120 LayerNorm",            BW_PRIO_ONLY,       cFloatDt,        bw_rad_layernorm,          bw_shape_layernorm,          0),
    BW_ROW("bw_add",                "add",                "elem",   "sm_120 elementwise add",      BW_PRIO_ONLY,       cFloatDt,        bw_rad_add,                bw_shape_add,                0),
    BW_ROW("bw_mul",                "mul",                "elem",   "sm_120 elementwise mul",      BW_PRIO_ONLY,       cFloatDt,        bw_rad_mul,                bw_shape_mul,                0),
    BW_ROW("bw_mul_weight",         "mul_weight",         "elem",   "sm_120 weight multiply",      BW_PRIO_ONLY,       cFloatDt,        bw_rad_mul_weight,         bw_shape_mul_weight,         0),
    BW_ROW("bw_scale_rows",         "scale_rows",         "elem",   "sm_120 gated row scale",      BW_PRIO_ONLY,       cScaleRows,      bw_rad_scale_rows,         bw_shape_scale_rows,         0),
    BW_ROW("bw_silu_mul",           "silu_mul",           "elem",   "sm_120 SwiGLU",               BW_PRIO_ONLY,       cFloatDt,        bw_rad_silu_mul,           bw_shape_silu_mul,           0),
    BW_ROW("bw_swiglu_clamped",     "swiglu_clamped",     "elem",   "sm_120 clamped SwiGLU",       BW_PRIO_ONLY,       cFloatDt,        bw_rad_swiglu_clamped,     bw_shape_swiglu_clamped,     0),
    BW_ROW("bw_gelu_mul",           "gelu_mul",           "elem",   "sm_120 GeGLU",                BW_PRIO_ONLY,       cFloatDt,        bw_rad_gelu_mul,           bw_shape_gelu_mul,           0),
    BW_ROW("bw_act_mul",            "act_mul",            "elem",   "sm_120 act(a)*b",             BW_PRIO_ONLY,       cActMul,         bw_rad_act_mul,            bw_shape_act_mul,            0),
    BW_ROW("bw_lerp_sigmoid",       "lerp_sigmoid",       "elem",   "sm_120 Ripple lerp_sigmoid",  BW_PRIO_ONLY,       cFloatDt,        bw_rad_lerp_sigmoid,       bw_shape_lerp_sigmoid,       0),
    BW_ROW("bw_embed_lookup",       "embed_lookup",       "elem",   "sm_120 embedding gather",     BW_PRIO_ONLY,       cFloatDt,        bw_rad_embed_lookup,       bw_shape_embed_lookup,       0),
    BW_ROW("bw_gather_rows",        "gather_rows",        "elem",   "sm_120 row gather",           BW_PRIO_ONLY,       cFloatDt,        bw_rad_gather_rows,        bw_shape_gather_rows,        0),
    BW_ROW("bw_cast",               "cast",               "elem",   "sm_120 RTNE dtype cast",      BW_PRIO_ONLY,       cFloatCast,      bw_rad_cast,               bw_shape_cast,               0),
    BW_ROW("bw_rope",               "rope",               "attn",   "sm_120 RoPE (neox/gptj/mrope)", BW_PRIO_ONLY,     cRope,           bw_rad_rope,               bw_shape_rope,               0),
    BW_ROW("bw_kv_store",           "kv_store",           "attn",   "sm_120 paged KV store",       BW_PRIO_ONLY,       cKvStore,        bw_rad_kv_store,           bw_shape_kv_store,           0),
    BW_ROW("bw_attn_paged",         "attn_paged",         "attn",   "sm_120 paged FlashAttention", BW_PRIO_ATTN_PAGED, cAttnPagedClean, bw_rad_attn_paged,         bw_shape_attn_paged,         0),
    BW_ROW_EX("bw_gemm_nt",         "gemm_nt",            "gemm",   "sm_120 cuBLASLt dense GEMM",  BW_PRIO_GEMM_DENSE, cGemmDense,      bw_rad_gemm_init, bw_rad_gemm_nt,     bw_rad_gemm_scratch, bw_shape_gemm_nt,     0),
    BW_ROW_EX("bw_logits_gemm",     "logits_gemm",        "gemm",   "sm_120 cuBLASLt logits GEMM", BW_PRIO_LOGITS,     cGemmDense,      bw_rad_gemm_init, bw_rad_logits_gemm, bw_rad_gemm_scratch, bw_shape_logits_gemm, 0),
    BW_ROW("bw_dequant_w4",         "dequant_w4",         "quant",  "sm_120 W4 dequant",           BW_PRIO_ONLY,       cDequantW4,      bw_rad_dequant_w4,         bw_shape_dequant_w4,         0),
    BW_ROW("bw_sample_temp",        "sample_temp",        "sample", "sm_120 temperature scaling",  BW_PRIO_ONLY,       cNone,           bw_rad_sample_temp,        bw_shape_sample_temp,        0),
    BW_ROW("bw_sample_topk",        "sample_topk",        "sample", "sm_120 top-k sampler",        BW_PRIO_ONLY,       cNone,           bw_rad_sample_topk,        bw_shape_sample_topk,        0),
    BW_ROW("bw_sample_pick",        "sample_pick",        "sample", "sm_120 seeded inverse-CDF",   BW_PRIO_ONLY,       cNone,           bw_rad_sample_pick,        bw_shape_sample_pick,        0),
    BW_ROW("bw_sample_argmax",      "sample_argmax",      "sample", "sm_120 greedy argmax",        BW_PRIO_ONLY,       cNone,           bw_rad_sample_argmax,      bw_shape_sample_argmax,      0),
    BW_ROW("bw_hc_project",         "hc_project",         "norm",   "sm_120 HATS/cvec projection", BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_project,         bw_shape_hc_project,         RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD),
    BW_ROW("bw_hc_cast_route",      "hc_cast_route",      "norm",   "sm_120 CAST v3+ router",      BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_cast_route,      bw_shape_hc_cast_route,      0),
    BW_ROW("bw_hc_cast_add",        "hc_cast_add",        "norm",   "sm_120 CAST v3+ steering",    BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_cast_add,        bw_shape_hc_cast_add,        0),
    BW_ROW("bw_hc_token_gate_eval", "hc_token_gate_eval", "norm",   "sm_120 CAST v3+ token gates", BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_token_gate_eval, bw_shape_hc_token_gate_eval, 0),
};

extern "C" {

int rad_kernel_schema_count(void) {
    return (int)(sizeof(kBwSchemas) / sizeof(kBwSchemas[0]));
}

const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    return &kBwSchemas[i];
}

int rad_kernel_count(void) {
    return (int)(sizeof(kBwKernels) / sizeof(kBwKernels[0]));
}

const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kBwKernels[i];
}

}  /* extern "C" */
