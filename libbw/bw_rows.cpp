/* bw_rows.cpp -- op schemas and kernel registration table for libbw (NVIDIA Blackwell sm_120).
 *
 * Pure host C++ (no CUDA headers). Every op schema declared here matches libref/ref_registry.cpp,
 * libr4d/r4d_rows.cpp, and docs/OPS.md byte-for-byte (verified by tests/kernel_schema_sync.sh and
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

static const RadParamSpec   pFill[] = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("value") };
static const RadOperandSpec oFill[] = { OUT("y") };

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

static const RadParamSpec pGemmQ[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_INT("group"), P_STR("dtype"),
    P_INTO("pb1"), P_INTO("pb2"), P_INTO("split_n"), P_INTO("w_rb")
};
static const RadOperandSpec oGemmQ[] = {
    OPD("a"), OPD_O("a_scale"), WGT("b"), WGT("b_scale"), OUT("y"), OPD_O("a_sum"), WGT_O("b_ref")
};

static const RadParamSpec   pLogits[] = { P_INT("M"), P_INT("n_vocab"), P_INT("n_embd"), P_STR("dtype") };
static const RadOperandSpec oLogits[] = { OPD("x"), WGT("lm_head"), OUT("logits") };

static const RadParamSpec   pDequantW4[] = { P_INT("N"), P_INT("K"), P_INT("group"), P_STR("dtype"), P_INT("twos") };
static const RadOperandSpec oDequantW4[] = { WGT("wq"), WGT("ws"), OUT("y") };

/* Quantization & FWHT-128 fusions */
static const RadParamSpec   pQuant[]     = { P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype") };
static const RadOperandSpec oQuant[]     = { OPD("x"), OUT("q"), OUT("scale"), OUT_O("asum") };
static const RadOperandSpec oQuantGroup[] = { OPD("x"), OUT("q"), OUT("scale") };

static const RadParamSpec   pRmsQuantFp8[] = { P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("group"),
                                               P_STR("dtype"), P_F64O("wadd") };
static const RadOperandSpec oRmsQuantFp8[] = { OPD("x"), INOUT_O("residual"), WGT("w"),
                                               OUT("q"), OUT("scale"), OUT_O("out_bf16") };

static const RadParamSpec   pGatedQuantFp8[] = { P_INT("M"), P_INT("n"), P_INT("group"),
                                                 P_STR("dtype"), P_STRO("act") };
static const RadParamSpec   pSwigluClampedHad[] = { P_INT("M"), P_INT("n"), P_F64("limit"),
                                                    P_INT("group"), P_STR("dtype") };
static const RadOperandSpec oGatedQuantFp8[] = { OPD("gate_up"), OUT("q"), OUT("scale"), OUT_O("out_bf16") };
static const RadOperandSpec oGateQuantFp8[]  = { OPD("gate"), OPD("x"), OUT("q"), OUT("scale"), OUT_O("out_bf16") };

static const RadParamSpec pQkvNormRopeKv[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"), P_INTO("v_from_k"),
    P_STR("dtype"), P_INTO("v_norm"), P_INT("block_size"), P_STR("kv_dtype"),
    P_F64O("k_scale"), P_F64O("v_scale")
};
static const RadOperandSpec oQkvNormRopeKv[] = {
    INOUT("q"), INOUT("k"), INOUT("v"), OPD("positions"),
    WGT("q_w"), WGT("k_w"), OPD("slot_mapping"), INOUT("kv_cache")
};

/* DFlash2 & selection ops */
static const RadParamSpec   pDflashConv[] = { P_INT("T"), P_INT("hidden_size"), P_INT("taps"),
                                              P_INT("group_size"), P_INT("NG"), P_INT("block_size"),
                                              P_STR("dtype") };
static const RadOperandSpec oDflashConv[] = { OPD("x"), OPD("delta"), WGT("base"), OUT("out") };

static const RadParamSpec   pDflashSelect[] = { P_INT("M"), P_INT("steps"), P_INT("top_k"),
                                                P_INT("rank"), P_INT("n_vocab"),
                                                P_INTO("anchor_stride"), P_STR("dtype") };
static const RadOperandSpec oDflashSelect[] = { OPD("cand"), OPD("unary"), OPD_O("hp"),
                                                OPD("anchor"), WGT("pred"), WGT("succ"),
                                                OUT("tokens") };

static const RadParamSpec   pRowTopk[]      = { P_INT("M"), P_INT("N"), P_INT("R"), P_INTO("vocab_off"),
                                                P_STR("dtype") };
static const RadOperandSpec oRowTopk[]      = { OPD("x"), OUT("idx"), OUT("val"), OUT_O("pairs") };

static const RadParamSpec   pRowTopkMerge[] = { P_INT("M"), P_INT("R"), P_INT("world_size"),
                                                P_STR("dtype") };
static const RadOperandSpec oRowTopkMerge[] = { OPD("gathered"), OUT("idx"), OUT("val") };

static const RadParamSpec   pLogitRerank[]  = { P_INT("M"), P_INT("R"), P_INT("n_vocab"),
                                                P_INT("n_embd"), P_INTO("vocab_off"), P_STR("dtype") };
static const RadOperandSpec oLogitRerank[]  = { OPD("x"), WGT("head"), OPD("idx_in"),
                                                OUT("idx"), OUT("val"), OUT_O("pairs") };

/* Full sampler stage schemas */
static const RadParamSpec   pMVocab[]    = { P_INT("M"), P_INT("n_vocab") };
static const RadParamSpec   pMCand[]     = { P_INT("M"), P_INT("n_cand") };
static const RadParamSpec   pPenal[]     = { P_INT("M"), P_INT("n_vocab"), P_INTO("vocab_off") };
static const RadParamSpec   pTopk[]      = { P_INT("M"), P_INT("n_vocab"), P_INTO("vocab_off") };
static const RadParamSpec   pLogprobs[]  = { P_INT("M"), P_INT("n_vocab"), P_INT("k"), P_INTO("vocab_off") };
static const RadOperandSpec oPenalties[] = { INOUT("logits"), OPD("params"), OPD("history") };
static const RadOperandSpec oDry[]       = { INOUT("logits"), OPD("params"), OPD("history"), OPD_O("breakers") };
static const RadOperandSpec oNgramBan[]  = { INOUT("logits"), OPD("params"), OPD("history"),
                                             OPD("ngram"), OPD_O("whitelist") };
static const RadOperandSpec oTemp[]      = { INOUT("logits"), OPD("params") };
static const RadOperandSpec oMask[]      = { INOUT("logits"), OPD("params"), OPD("bitmask") };
static const RadOperandSpec oTopk[]      = { OPD("logits"), OPD("params"), OUT("cand_idx"), OUT("cand_val"), OUT_O("pairs") };
static const RadOperandSpec oNarrow[]    = { INOUT("cand_idx"), INOUT("cand_val"), OPD("params") };
static const RadOperandSpec oPick[]      = { OPD("cand_idx"), OPD("cand_val"), OPD("params"), OUT("token") };
static const RadOperandSpec oArgmax[]    = { OPD("logits"), OPD("params"), OUT("token") };
static const RadOperandSpec oLogprobs[]  = { OPD("logits"), OPD_O("params"), OUT("stats") };

/* HATS / CAST v3+ */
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
    { "rmsnorm",                ARR(pRmsnorm),         ARR(oRmsnorm),         "RMSNorm on Blackwell sm_120." },
    { "rmsnorm_add",            ARR(pRmsnormAdd),      ARR(oRmsnormAdd),      "Fused residual add + RMSNorm on Blackwell sm_120." },
    { "layernorm",              ARR(pLayernorm),       ARR(oLayernorm),       "LayerNorm on Blackwell sm_120." },
    { "add",                    ARR(pAdd),             ARR(oBinary),          "Elementwise add on Blackwell sm_120." },
    { "mul",                    ARR(pMnD),             ARR(oBinary),          "Elementwise mul on Blackwell sm_120." },
    { "mul_weight",             ARR(pMulWeight),       ARR(oMulWeight),       "Weight multiply on Blackwell sm_120." },
    { "scale_rows",             ARR(pScaleRows),       ARR(oScaleRows),       "Per-row gated scale (+ optional add) on Blackwell sm_120." },
    { "silu_mul",               ARR(pMnD),             ARR(oGateUp),          "SwiGLU (silu(gate)*up) on Blackwell sm_120." },
    { "swiglu_clamped",         ARR(pSwigluClamped),   ARR(oGateUp),          "Clamped SwiGLU on Blackwell sm_120." },
    { "gelu_mul",               ARR(pMnD),             ARR(oGateUp),          "GeGLU (gelu(gate)*up) on Blackwell sm_120." },
    { "act_mul",                ARR(pActMul),          ARR(oBinary),          "Activation(a) * b on Blackwell sm_120." },
    { "lerp_sigmoid",           ARR(pMnD),             ARR(oLerpSigmoid),     "Ripple/Ricursive lerp(a, b, rd(sigmoid(w[0]))) on Blackwell sm_120." },
    { "fill",                   ARR(pFill),            ARR(oFill),            "Constant fill on Blackwell sm_120." },
    { "embed_lookup",           ARR(pEmbedM),          ARR(oEmbed),           "Embedding gather on Blackwell sm_120." },
    { "gather_rows",            ARR(pMnD),             ARR(oGather),          "Row gather on Blackwell sm_120." },
    { "cast",                   ARR(pCast),            ARR(oUnary),           "Exact RTNE dtype cast on Blackwell sm_120." },
    { "rope",                   ARR(pRope),            ARR(oRope),            "Rotary position embedding on Blackwell sm_120." },
    { "kv_store",               ARR(pKvStore),         ARR(oKvStore),         "Paged KV cache store on Blackwell sm_120." },
    { "qkv_norm_rope_kv_store", ARR(pQkvNormRopeKv),   ARR(oQkvNormRopeKv),   "Fused per-head QK RMSNorm + NeoX RoPE + paged KV store on Blackwell sm_120." },
    { "attn_paged",             ARR(pAttnPaged),       ARR(oAttnPaged),       "Paged FlashAttention-style warp-cooperative attention on Blackwell sm_120." },
    { "gemm_nt",                ARR(pGemm),            ARR(oGemm),            "cuBLASLt BF16/FP16/F32 dense GEMM (Y = A @ B^T) on Blackwell sm_120." },
    { "gemm_nt_q",              ARR(pGemmQ),           ARR(oGemmQ),           "Quantized GEMM (IQR-V4 TrellisMad, i8a8/i8a8h/IQ8R, w2a8, w8a8) on Blackwell sm_120." },
    { "logits_gemm",            ARR(pLogits),          ARR(oLogits),          "LM head logits projection (BF16/F16/F32 and INT8) on Blackwell sm_120." },
    { "dequant_w4",             ARR(pDequantW4),       ARR(oDequantW4),       "4-bit fragment-order dequantization on Blackwell sm_120." },
    { "had_quant_act_i8g",      ARR(pQuant),           ARR(oQuantGroup),      "FWHT-128 + per-group symmetric INT8 quantizer on Blackwell sm_120." },
    { "rmsnorm_had_quant_i8g",  ARR(pRmsQuantFp8),     ARR(oRmsQuantFp8),     "Fused RMSNorm + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "gated_had_quant_i8g",          ARR(pGatedQuantFp8),    ARR(oGatedQuantFp8),   "Fused gated product + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "swiglu_clamped_had_quant_i8g", ARR(pSwigluClampedHad), ARR(oGatedQuantFp8),   "Fused clamped SwiGLU + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "gate_had_quant_i8g",           ARR(pGatedQuantFp8),    ARR(oGateQuantFp8),    "Fused separate gate*x + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "quant_act_i8g",          ARR(pQuant),           ARR(oQuantGroup),      "Per-group symmetric INT8 quantizer on Blackwell sm_120." },
    { "quant_act_i8",           ARR(pQuant),           ARR(oQuant),           "Per-row symmetric INT8 quantizer + optional group asum on Blackwell sm_120." },
    { "dflash_conv",            ARR(pDflashConv),      ARR(oDflashConv),      "DFlash2 grouped dynamic causal depthwise conv on Blackwell sm_120." },
    { "dflash_select",          ARR(pDflashSelect),    ARR(oDflashSelect),    "DFlash2 low-rank greedy candidate lattice walk on Blackwell sm_120." },
    { "row_topk",               ARR(pRowTopk),         ARR(oRowTopk),         "Exact per-row descending top-R selection on Blackwell sm_120." },
    { "row_topk_merge",         ARR(pRowTopkMerge),    ARR(oRowTopkMerge),    "Exact multi-rank top-R merge on Blackwell sm_120." },
    { "logit_rerank",           ARR(pLogitRerank),     ARR(oLogitRerank),     "Exact candidate rescoring against BF16 or INT8 LM head on Blackwell sm_120." },
    { "sample_penalties",       ARR(pPenal),           ARR(oPenalties),       "Repetition/frequency/presence penalties on Blackwell sm_120." },
    { "sample_dry",             ARR(pPenal),           ARR(oDry),             "DRY repetition penalty on Blackwell sm_120." },
    { "sample_ngram_ban",       ARR(pPenal),           ARR(oNgramBan),        "Windowed no-repeat n-gram ban on Blackwell sm_120." },
    { "sample_temp",            ARR(pMVocab),          ARR(oTemp),            "Per-row temperature scaling on Blackwell sm_120." },
    { "sample_mask",            ARR(pMVocab),          ARR(oMask),            "GBNF grammar bitmask on Blackwell sm_120." },
    { "sample_topk",            ARR(pTopk),            ARR(oTopk),            "Top-k logit selection on Blackwell sm_120." },
    { "sample_topp",            ARR(pMCand),           ARR(oNarrow),          "Nucleus top-p candidate narrowing on Blackwell sm_120." },
    { "sample_minp",            ARR(pMCand),           ARR(oNarrow),          "Min-p candidate narrowing on Blackwell sm_120." },
    { "sample_typical",         ARR(pMCand),           ARR(oNarrow),          "Locally typical candidate narrowing on Blackwell sm_120." },
    { "sample_xtc",             ARR(pMCand),           ARR(oNarrow),          "XTC candidate narrowing on Blackwell sm_120." },
    { "sample_pick",            ARR(pMCand),           ARR(oPick),            "Seeded inverse-CDF sampling on Blackwell sm_120." },
    { "sample_argmax",          ARR(pMVocab),          ARR(oArgmax),          "Greedy argmax sampling on Blackwell sm_120." },
    { "sample_logprobs",        ARR(pLogprobs),        ARR(oLogprobs),        "Raw distribution logprobs summary on Blackwell sm_120." },
    { "hc_project",             ARR(pHcProject),       ARR(oHcProject),       "Control-vector projection & CAST conditional probe on Blackwell sm_120." },
    { "hc_cast_route",          ARR(pHcCastRoute),     ARR(oHcCastRoute),     "CAST v3+ ridge router (full-stream + OOD whitening) on Blackwell sm_120." },
    { "hc_cast_add",            ARR(pHcCastAdd),       ARR(oHcCastAdd),       "CAST v3+ steering injection (norm-preserving + target-cos + token gates) on Blackwell sm_120." },
    { "hc_token_gate_eval",     ARR(pHcTokenGateEval), ARR(oHcTokenGateEval), "CAST v3+ commit-only Leaky-PID & soft-ramp token gate evaluator on Blackwell sm_120." },
};

/* ================================================================== constraint sets */

static const RadConstraint cFloatDt[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cFillDt[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32,i32" },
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
static const RadConstraint cLogitsI8[] = {
    { "dtype",  RAD_C_IN,  0,   "bf16,f16,f32" },
    { "n_embd", RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cGemmIqr[] = {
    { "dtype", RAD_C_IN,  0,   "i8a8,i8a8h" },
    { "group", RAD_C_EQ,  128, nullptr },
    { "N",     RAD_C_DIV, 16,  nullptr },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cGemmI8A8[] = {
    { "dtype", RAD_C_IN,  0,   "i8a8,i8a8h" },
    { "group", RAD_C_EQ,  128, nullptr },
    { "N",     RAD_C_DIV, 16,  nullptr },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cGemmIq8r[] = {
    { "dtype", RAD_C_IN,  0,   "i8a8h" },
    { "group", RAD_C_EQ,  256, nullptr },
    { "N",     RAD_C_DIV, 16,  nullptr },
    { "K",     RAD_C_DIV, 256, nullptr },
};
static const RadConstraint cGemmW2A8[] = {
    { "dtype", RAD_C_IN,  0,   "w2a8" },
    { "group", RAD_C_EQ,  128, nullptr },
    { "N",     RAD_C_DIV, 16,  nullptr },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cGemmW8A8[] = {
    { "dtype", RAD_C_IN,  0,   "w8a8" },
    { "group", RAD_C_EQ,  128, nullptr },
    { "N",     RAD_C_DIV, 16,  nullptr },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cHadQuantI8g[] = {
    { "dtype", RAD_C_IN,  0,   "bf16,f16,f32" },
    { "group", RAD_C_EQ,  128, nullptr },
    { "n",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cHadQuantIq8r[] = {
    { "dtype", RAD_C_IN,  0,   "bf16,f16,f32" },
    { "group", RAD_C_EQ,  256, nullptr },
    { "n",     RAD_C_DIV, 256, nullptr },
};
static const RadConstraint cQkvNormRopeKv[] = {
    { "head_dim",   RAD_C_EQ, 128, nullptr },
    { "mode",       RAD_C_IN, 0,   "neox" },
    { "block_size", RAD_C_EQ, 16,  nullptr },
    { "dtype",      RAD_C_IN, 0,   "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN, 0,   "bf16,f16,fp8_e4m3,i8" },
};
static const RadConstraint cQuantI8[] = {
    { "dtype", RAD_C_IN,  0,  "bf16,f16,f32" },
    { "n",     RAD_C_DIV, 16, nullptr },
};
static const RadConstraint cDflashConv[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
    { "taps",  RAD_C_GE, 1, nullptr },
};
static const RadConstraint cDflashSelect[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
    { "M",     RAD_C_GE, 1, nullptr },
};
static const RadConstraint cRowTopk[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
    { "R",     RAD_C_GE, 1, nullptr },
};
static const RadConstraint cRowTopkMerge[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
    { "R",     RAD_C_GE, 1, nullptr },
};
static const RadConstraint cLogitRerank[] = {
    { "dtype", RAD_C_IN, 0,  "bf16,f16,f32" },
    { "R",     RAD_C_GE, 1,  nullptr },
    { "R",     RAD_C_LE, 64, nullptr },
};
static const RadConstraint cLogitRerankI8[] = {
    { "dtype",  RAD_C_IN,  0,   "bf16,f16,f32" },
    { "R",      RAD_C_GE,  1,   nullptr },
    { "R",      RAD_C_LE,  64,  nullptr },
    { "n_embd", RAD_C_DIV, 128, nullptr },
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

#define BW_ROW_FULL(name_, op_, fam_, doc_, prio_, c_, init_, fn_, scratch_, lay_, relay_, sh_, unlay_, caps_) { \
    name_, op_, fam_, doc_, "any", "bf16,f16,f32",                                                                \
    RAD_DOMAIN_DEVICE, prio_,                                                                                     \
    ARR(c_), nullptr, 0, nullptr,                                                                                 \
    init_, nullptr, fn_, scratch_, lay_, relay_,                                                                  \
    sh_, unlay_, nullptr, caps_                                                                                   \
}

#define BW_ROW_EX(name_, op_, fam_, doc_, prio_, c_, init_, fn_, scratch_, sh_, caps_) \
    BW_ROW_FULL(name_, op_, fam_, doc_, prio_, c_, init_, fn_, scratch_, nullptr, nullptr, sh_, nullptr, caps_)

#define BW_ROW(name_, op_, fam_, doc_, prio_, c_, fn_, sh_, caps_) \
    BW_ROW_EX(name_, op_, fam_, doc_, prio_, c_, nullptr, fn_, nullptr, sh_, caps_)

static const RadKernelInfo kBwKernels[] = {
    /* Norms */
    BW_ROW("bw_rmsnorm",                "rmsnorm",                "norm",   "sm_120 RMSNorm",                     BW_PRIO_ONLY,       cFloatDt,        bw_rad_rmsnorm,               bw_shape_rmsnorm,               0),
    BW_ROW("bw_rmsnorm_add",            "rmsnorm_add",            "norm",   "sm_120 fused residual+RMSNorm",        BW_PRIO_ONLY,       cFloatDt,        bw_rad_rmsnorm_add,           bw_shape_rmsnorm_add,           0),
    BW_ROW("bw_layernorm",              "layernorm",              "norm",   "sm_120 LayerNorm",                   BW_PRIO_ONLY,       cFloatDt,        bw_rad_layernorm,             bw_shape_layernorm,             0),

    /* Elementwise & activations */
    BW_ROW("bw_add",                    "add",                    "elem",   "sm_120 elementwise add",             BW_PRIO_ONLY,       cFloatDt,        bw_rad_add,                   bw_shape_add,                   0),
    BW_ROW("bw_mul",                    "mul",                    "elem",   "sm_120 elementwise mul",             BW_PRIO_ONLY,       cFloatDt,        bw_rad_mul,                   bw_shape_mul,                   0),
    BW_ROW("bw_mul_weight",             "mul_weight",             "elem",   "sm_120 weight multiply",             BW_PRIO_ONLY,       cFloatDt,        bw_rad_mul_weight,            bw_shape_mul_weight,            0),
    BW_ROW("bw_scale_rows",             "scale_rows",             "elem",   "sm_120 gated row scale",             BW_PRIO_ONLY,       cScaleRows,      bw_rad_scale_rows,            bw_shape_scale_rows,            0),
    BW_ROW("bw_silu_mul",               "silu_mul",               "elem",   "sm_120 SwiGLU",                      BW_PRIO_ONLY,       cFloatDt,        bw_rad_silu_mul,              bw_shape_silu_mul,              0),
    BW_ROW("bw_swiglu_clamped",         "swiglu_clamped",         "elem",   "sm_120 clamped SwiGLU",              BW_PRIO_ONLY,       cFloatDt,        bw_rad_swiglu_clamped,        bw_shape_swiglu_clamped,        0),
    BW_ROW("bw_gelu_mul",               "gelu_mul",               "elem",   "sm_120 GeGLU",                       BW_PRIO_ONLY,       cFloatDt,        bw_rad_gelu_mul,              bw_shape_gelu_mul,              0),
    BW_ROW("bw_act_mul",                "act_mul",                "elem",   "sm_120 act(a)*b",                    BW_PRIO_ONLY,       cActMul,         bw_rad_act_mul,               bw_shape_act_mul,               0),
    BW_ROW("bw_lerp_sigmoid",           "lerp_sigmoid",           "elem",   "sm_120 Ripple lerp_sigmoid",         BW_PRIO_ONLY,       cFloatDt,        bw_rad_lerp_sigmoid,          bw_shape_lerp_sigmoid,          0),
    BW_ROW("bw_fill",                   "fill",                   "elem",   "sm_120 constant fill",               BW_PRIO_ONLY,       cFillDt,         bw_rad_fill,                  bw_shape_fill,                  0),
    BW_ROW("bw_embed_lookup",           "embed_lookup",           "elem",   "sm_120 embedding gather",            BW_PRIO_ONLY,       cFloatDt,        bw_rad_embed_lookup,          bw_shape_embed_lookup,          0),
    BW_ROW("bw_gather_rows",            "gather_rows",            "elem",   "sm_120 row gather",                  BW_PRIO_ONLY,       cFloatDt,        bw_rad_gather_rows,           bw_shape_gather_rows,           0),
    BW_ROW("bw_cast",                   "cast",                   "elem",   "sm_120 RTNE dtype cast",             BW_PRIO_ONLY,       cFloatCast,      bw_rad_cast,                  bw_shape_cast,                  0),

    /* Attention & RoPE & KV */
    BW_ROW("bw_rope",                   "rope",                   "attn",   "sm_120 RoPE (neox/gptj/mrope)",      BW_PRIO_ONLY,       cRope,           bw_rad_rope,                   bw_shape_rope,                   0),
    BW_ROW("bw_kv_store",               "kv_store",               "attn",   "sm_120 paged KV store",              BW_PRIO_ONLY,       cKvStore,        bw_rad_kv_store,               bw_shape_kv_store,               0),
    BW_ROW("bw_qkv_norm_rope_kv_store", "qkv_norm_rope_kv_store", "attn",   "sm_120 fused QK norm+RoPE+KV store", BW_PRIO_ONLY,       cQkvNormRopeKv,  bw_rad_qkv_norm_rope_kv_store, bw_shape_qkv_norm_rope_kv_store, 0),
    BW_ROW("bw_attn_paged",             "attn_paged",             "attn",   "sm_120 paged FlashAttention",        BW_PRIO_ATTN_PAGED, cAttnPagedClean, bw_rad_attn_paged,             bw_shape_attn_paged,             0),

    /* Dense & quantized GEMMs */
    BW_ROW_EX("bw_gemm_nt",             "gemm_nt",                "gemm",   "sm_120 cuBLASLt dense GEMM",         BW_PRIO_GEMM_DENSE, cGemmDense,      bw_rad_gemm_init, bw_rad_gemm_nt,     bw_rad_gemm_scratch, bw_shape_gemm_nt,     0),
    BW_ROW_EX("bw_logits_gemm",         "logits_gemm",            "gemm",   "sm_120 cuBLASLt logits GEMM",        BW_PRIO_LOGITS,     cGemmDense,      bw_rad_gemm_init, bw_rad_logits_gemm, bw_rad_gemm_scratch, bw_shape_logits_gemm, 0),
    BW_ROW_FULL("bw_logits_gemm_i8",    "logits_gemm",            "gemm",   "sm_120 INT8 lm_row logits GEMM",     BW_PRIO_LOGITS_I8,  cLogitsI8,       nullptr, bw_rad_logits_gemm_i8, nullptr, bw_rad_layout_i8_logits, bw_rad_relayout_i8_logits, nullptr, bw_rad_unrelayout_i8_logits, 0),
    BW_ROW_FULL("bw_gemm_iqr",          "gemm_nt_q",              "gemm",   "sm_120 IQR-V4 TrellisMad GEMM",      BW_PRIO_GEMM_IQR,   cGemmIqr,        nullptr, bw_rad_gemm_iqr,       nullptr, bw_rad_layout_iqr,       bw_rad_relayout_iqr,       nullptr, bw_rad_unrelayout_iqr,       0),
    BW_ROW_FULL("bw_gemm_i8a8",         "gemm_nt_q",              "gemm",   "sm_120 INT8 group-128 block GEMM",   BW_PRIO_GEMM_I8,    cGemmI8A8,       nullptr, bw_rad_gemm_i8a8,      nullptr, bw_rad_layout_i8_block,  bw_rad_relayout_i8_block,  nullptr, bw_rad_unrelayout_i8_block,  0),
    BW_ROW_FULL("bw_gemm_iq8r",         "gemm_nt_q",              "gemm",   "sm_120 IQ8R group-256 block GEMM",   BW_PRIO_GEMM_I8,    cGemmIq8r,       nullptr, bw_rad_gemm_i8a8,      nullptr, bw_rad_layout_i8_block,  bw_rad_relayout_i8_block,  nullptr, bw_rad_unrelayout_i8_block,  0),
    BW_ROW_FULL("bw_gemm_w2a8",         "gemm_nt_q",              "gemm",   "sm_120 DFlash2 u2 draft head GEMM",  BW_PRIO_GEMM_QUANT, cGemmW2A8,       nullptr, bw_rad_gemm_w2a8,      nullptr, bw_rad_layout_w2a8,      bw_rad_relayout_w2a8,      nullptr, bw_rad_unrelayout_w2a8,      0),
    BW_ROW_FULL("bw_gemm_w8a8",         "gemm_nt_q",              "gemm",   "sm_120 symmetric w8a8 GEMM",         BW_PRIO_GEMM_QUANT, cGemmW8A8,       nullptr, bw_rad_gemm_w8a8,      nullptr, bw_rad_layout_w8a8,      bw_rad_relayout_w8a8,      nullptr, bw_rad_unrelayout_w8a8,      0),
    BW_ROW("bw_dequant_w4",             "dequant_w4",             "quant",  "sm_120 W4 dequant",                  BW_PRIO_ONLY,       cDequantW4,      bw_rad_dequant_w4,            bw_shape_dequant_w4,            0),

    /* FWHT-128 & INT8 activation quantizers (group=128 IQR-V4 & group=256 IQ8R) */
    BW_ROW("bw_had_quant_act_i8g",            "had_quant_act_i8g",            "quant",  "sm_120 warp-shuffle FWHT-128 + i8",         BW_PRIO_ONLY, cHadQuantI8g,  bw_rad_had_quant_act_i8g,            bw_shape_had_quant_act_i8g,            0),
    BW_ROW("bw_had_quant_act_iq8r",           "had_quant_act_i8g",            "quant",  "sm_120 warp-shuffle FWHT-128 + IQ8R i8",    BW_PRIO_ONLY, cHadQuantIq8r, bw_rad_had_quant_act_i8g,            bw_shape_had_quant_act_i8g,            0),
    BW_ROW("bw_rmsnorm_had_quant_i8g",        "rmsnorm_had_quant_i8g",        "quant",  "sm_120 RMSNorm + FWHT-128 + i8",            BW_PRIO_ONLY, cHadQuantI8g,  bw_rad_rmsnorm_had_quant_i8g,        bw_shape_rmsnorm_had_quant_i8g,        0),
    BW_ROW("bw_rmsnorm_had_quant_iq8r",       "rmsnorm_had_quant_i8g",        "quant",  "sm_120 RMSNorm + FWHT-128 + IQ8R i8",       BW_PRIO_ONLY, cHadQuantIq8r, bw_rad_rmsnorm_had_quant_i8g,        bw_shape_rmsnorm_had_quant_i8g,        0),
    BW_ROW("bw_gated_had_quant_i8g",          "gated_had_quant_i8g",          "quant",  "sm_120 gated + FWHT-128 + i8",              BW_PRIO_ONLY, cHadQuantI8g,  bw_rad_gated_had_quant_i8g,          bw_shape_gated_had_quant_i8g,          0),
    BW_ROW("bw_gated_had_quant_iq8r",         "gated_had_quant_i8g",          "quant",  "sm_120 gated + FWHT-128 + IQ8R i8",         BW_PRIO_ONLY, cHadQuantIq8r, bw_rad_gated_had_quant_i8g,          bw_shape_gated_had_quant_i8g,          0),
    BW_ROW("bw_swiglu_clamped_had_quant_i8g", "swiglu_clamped_had_quant_i8g", "quant",  "sm_120 clamped SwiGLU + FWHT-128 + i8",     BW_PRIO_ONLY, cHadQuantI8g,  bw_rad_swiglu_clamped_had_quant_i8g, bw_shape_swiglu_clamped_had_quant_i8g, 0),
    BW_ROW("bw_swiglu_clamped_had_quant_iq8r","swiglu_clamped_had_quant_i8g", "quant",  "sm_120 clamped SwiGLU + FWHT-128 + IQ8R",   BW_PRIO_ONLY, cHadQuantIq8r, bw_rad_swiglu_clamped_had_quant_i8g, bw_shape_swiglu_clamped_had_quant_i8g, 0),
    BW_ROW("bw_gate_had_quant_i8g",           "gate_had_quant_i8g",           "quant",  "sm_120 gate*x + FWHT-128 + i8",             BW_PRIO_ONLY, cHadQuantI8g,  bw_rad_gate_had_quant_i8g,           bw_shape_gate_had_quant_i8g,           0),
    BW_ROW("bw_gate_had_quant_iq8r",          "gate_had_quant_i8g",           "quant",  "sm_120 gate*x + FWHT-128 + IQ8R i8",        BW_PRIO_ONLY, cHadQuantIq8r, bw_rad_gate_had_quant_i8g,           bw_shape_gate_had_quant_i8g,           0),
    BW_ROW("bw_quant_act_i8g",                "quant_act_i8g",                "quant",  "sm_120 per-group i8 quantizer",             BW_PRIO_ONLY, cFloatDt,      bw_rad_quant_act_i8g,                bw_shape_quant_act_i8g,                0),
    BW_ROW("bw_quant_act_i8",                 "quant_act_i8",                 "quant",  "sm_120 per-row i8 + asum quantizer",        BW_PRIO_ONLY, cQuantI8,      bw_rad_quant_act_i8,                 bw_shape_quant_act_i8,                 0),

    /* DFlash2 speculative decoding & selection */
    BW_ROW("bw_dflash_conv",            "dflash_conv",            "dflash", "sm_120 DFlash2 grouped causal conv", BW_PRIO_ONLY,       cDflashConv,     bw_rad_dflash_conv,           bw_shape_dflash_conv,           0),
    BW_ROW("bw_dflash_select",          "dflash_select",          "dflash", "sm_120 DFlash2 lattice selector",    BW_PRIO_ONLY,       cDflashSelect,   bw_rad_dflash_select,         bw_shape_dflash_select,         0),
    BW_ROW("bw_row_topk",               "row_topk",               "select", "sm_120 exact per-row top-R",         BW_PRIO_ONLY,       cRowTopk,        bw_rad_row_topk,              bw_shape_row_topk,              0),
    BW_ROW("bw_row_topk_merge",         "row_topk_merge",         "select", "sm_120 multi-rank top-R merge",      BW_PRIO_ONLY,       cRowTopkMerge,   bw_rad_row_topk_merge,        bw_shape_row_topk_merge,        0),
    BW_ROW_FULL("bw_logit_rerank_i8",   "logit_rerank",           "select", "sm_120 INT8 head candidate rerank",  BW_PRIO_RERANK_I8,  cLogitRerankI8,  nullptr, bw_rad_logit_rerank_i8, nullptr, bw_rad_layout_i8_logits, bw_rad_relayout_i8_logits, nullptr, bw_rad_unrelayout_i8_logits, 0),
    BW_ROW("bw_logit_rerank_bf16",      "logit_rerank",           "select", "sm_120 BF16 head candidate rerank",  BW_PRIO_ONLY,       cLogitRerank,    bw_rad_logit_rerank_bf16,     nullptr,                        0),

    /* Complete sampler chain (0 device holes at engine bringup) */
    BW_ROW("bw_sample_penalties",       "sample_penalties",       "sample", "sm_120 rep/freq/pres penalties",     BW_PRIO_ONLY,       cNone,           bw_rad_sample_penalties,      bw_shape_sample_penalties,      0),
    BW_ROW("bw_sample_dry",             "sample_dry",             "sample", "sm_120 DRY repetition penalty",      BW_PRIO_ONLY,       cNone,           bw_rad_sample_dry,            bw_shape_sample_dry,            0),
    BW_ROW("bw_sample_ngram_ban",       "sample_ngram_ban",       "sample", "sm_120 windowed n-gram ban",         BW_PRIO_ONLY,       cNone,           bw_rad_sample_ngram_ban,      bw_shape_sample_ngram_ban,      0),
    BW_ROW("bw_sample_temp",            "sample_temp",            "sample", "sm_120 temperature scaling",         BW_PRIO_ONLY,       cNone,           bw_rad_sample_temp,           bw_shape_sample_temp,           0),
    BW_ROW("bw_sample_mask",            "sample_mask",            "sample", "sm_120 grammar bitmask",             BW_PRIO_ONLY,       cNone,           bw_rad_sample_mask,           bw_shape_sample_mask,           0),
    BW_ROW("bw_sample_topk",            "sample_topk",            "sample", "sm_120 top-k sampler",               BW_PRIO_ONLY,       cNone,           bw_rad_sample_topk,           bw_shape_sample_topk,           0),
    BW_ROW("bw_sample_topp",            "sample_topp",            "sample", "sm_120 top-p narrowing",             BW_PRIO_ONLY,       cNone,           bw_rad_sample_topp,           bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_minp",            "sample_minp",            "sample", "sm_120 min-p narrowing",             BW_PRIO_ONLY,       cNone,           bw_rad_sample_minp,           bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_typical",         "sample_typical",         "sample", "sm_120 locally typical narrowing",   BW_PRIO_ONLY,       cNone,           bw_rad_sample_typical,        bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_xtc",             "sample_xtc",             "sample", "sm_120 XTC narrowing",               BW_PRIO_ONLY,       cNone,           bw_rad_sample_xtc,            bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_pick",            "sample_pick",            "sample", "sm_120 seeded inverse-CDF",          BW_PRIO_ONLY,       cNone,           bw_rad_sample_pick,           bw_shape_sample_pick,           0),
    BW_ROW("bw_sample_argmax",          "sample_argmax",          "sample", "sm_120 greedy argmax",               BW_PRIO_ONLY,       cNone,           bw_rad_sample_argmax,         bw_shape_sample_argmax,         0),
    BW_ROW("bw_sample_logprobs",        "sample_logprobs",        "sample", "sm_120 logprobs summary",            BW_PRIO_ONLY,       cNone,           bw_rad_sample_logprobs,       bw_shape_sample_logprobs,       0),

    /* HATS / CAST v3+ */
    BW_ROW("bw_hc_project",             "hc_project",             "norm",   "sm_120 HATS/cvec projection",        BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_project,            bw_shape_hc_project,            RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD),
    BW_ROW("bw_hc_cast_route",          "hc_cast_route",          "norm",   "sm_120 CAST v3+ router",             BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_cast_route,         bw_shape_hc_cast_route,         0),
    BW_ROW("bw_hc_cast_add",            "hc_cast_add",            "norm",   "sm_120 CAST v3+ steering",           BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_cast_add,           bw_shape_hc_cast_add,           0),
    BW_ROW("bw_hc_token_gate_eval",     "hc_token_gate_eval",     "norm",   "sm_120 CAST v3+ token gates",        BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_token_gate_eval,    bw_shape_hc_token_gate_eval,    0),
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
