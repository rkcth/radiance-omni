/* bw_rows.cpp -- op schemas and kernel registration table for libbw (NVIDIA Blackwell sm_120).
 *
 * Pure host C++ (no CUDA headers). Every op schema declared here matches libref/ref_registry.cpp,
 * libr4d/r4d_rows.cpp, and docs/OPS.md byte-for-byte (verified by tests/kernel_schema_sync.sh and
 * tools/ops_doc_check.sh with 0 disagreements).
 */
#include "bw_plugin.h"
#include "bw_ktqi.h"
#include "bw_ktqi_moe.h"
#include "embed_ktqi.h"
#include "embed_tq.h"
#include "embed_packed.h"
#include "rad_spechub.h"
#include "bw_ar_logic.h"
#include "mguard_schemas.h"

#include <cstring>

#define P_INT(k)   { k, RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE }
#define P_INTO(k)  { k, RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE }
#define P_INTD(k)  { k, RAD_P_INT, RAD_DERIVED,  RAD_PROLE_NONE }
#define P_CHUNK(k) { k, RAD_P_INT, RAD_DERIVED,  RAD_PROLE_SEQ_CHUNK }
#define P_CAP(k)   { k, RAD_P_INT, RAD_REQUIRED, RAD_PROLE_CAPACITY }
#define P_CAPO(k)  { k, RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_CAPACITY }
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
#define WTAB(n)    { n, RAD_OPD_WTAB,   0 }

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
    P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale"), P_INTO("rope_dim")
};
static const RadOperandSpec oKvStore[] = {
    OPD("k"), OPD("v"), OPD("slot_mapping"), INOUT("kv_cache")
};
static const RadOperandSpec oKvStoreStreamed[] = {
    OPD("k"), OPD("v"), OPD("slot_mapping"), INOUT("kv_cache"),
    INOUT("res"), INOUT("host"), INOUT_O("slot_block")
};

static const RadParamSpec pKvResolve[] = {
    P_INT("M"), P_INT("blocks"), P_INT("slots"), P_INT("sel_pitch"), P_INT("block_bytes")
};
static const RadOperandSpec oKvResolve[] = {
    INOUT("sel"), OPD("nsel"), INOUT("res"), INOUT("slot_block"),
    INOUT("slot_state"), INOUT("ctl"), OPD("host"), INOUT("kv_cache")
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
static const RadOperandSpec oAttnPagedLse[] = {
    OPD("q"), OPD("kv_cache"), OPD("block_table"), OPD("seqused"),
    OPD_O("k_descale"), OPD_O("v_descale"), OPD_O("cu_seqlens"), OUT("out"), OUT("lse")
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
                                                 P_STR("dtype"), P_STRO("act"),
                                                 P_F64O("gate_cap"), P_F64O("up_cap"),
                                                 P_INTO("ue8m0") };
static const RadParamSpec   pGatedHadQuantI8g[] = { P_INT("M"), P_INT("n"), P_INT("group"),
                                                    P_STR("dtype"), P_STRO("act"),
                                                    P_F64O("gate_cap"), P_F64O("up_cap") };
static const RadParamSpec   pGateQuant[] = { P_INT("M"), P_INT("n"), P_INT("group"),
                                             P_STR("dtype"), P_STRO("act"), P_INTO("x_groups") };
static const RadParamSpec   pSwigluClampedHad[] = { P_INT("M"), P_INT("n"), P_F64("limit"),
                                                    P_INT("group"), P_STR("dtype") };
static const RadOperandSpec oGatedQuantFp8[] = { OPD("gate_up"), OUT("q"), OUT("scale"), OUT_O("out_bf16") };
static const RadOperandSpec oGateQuantFp8[]  = { OPD("gate"), OPD("x"), OUT("q"), OUT("scale"), OUT_O("out_bf16") };

static const RadParamSpec pQkvNormRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"), P_F64O("q_mult"),
    P_INTO("v_from_k"), P_INTO("v_norm"), P_STR("dtype"),
    P_F64O("yarn_factor"), P_F64O("yarn_low"), P_F64O("yarn_high"), P_F64O("yarn_magnitude")
};
static const RadOperandSpec oQkvNormRope[] = {
    INOUT("q"), INOUT("k"), INOUT("v"), OPD_O("positions"), WGT_O("q_w"), WGT_O("k_w")
};

static const RadParamSpec pQkvNormRopeKv[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"), P_F64O("q_mult"),
    P_INTO("v_from_k"), P_STR("dtype"), P_INTO("v_norm"), P_INT("block_size"),
    P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale"),
    P_F64O("yarn_factor"), P_F64O("yarn_low"), P_F64O("yarn_high"), P_F64O("yarn_magnitude")
};
static const RadOperandSpec oQkvNormRopeKv[] = {
    INOUT("q"), INOUT("k"), INOUT("v"), OPD_O("positions"),
    WGT_O("q_w"), WGT_O("k_w"), OPD("slot_mapping"), INOUT("kv_cache")
};

static const RadParamSpec pQkNormRopeGate[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_INT("rot"), P_STR("q_dtype"), P_F64O("eps"), P_F64O("wadd"),
    P_INTO("cs_f32"), P_INTO("pos_i64"), P_INTO("no_norm")
};
static const RadOperandSpec oQkNormRopeGate[] = {
    OPD_O("q_gate"), OPD("k"), OPD("cos_sin"), OPD("positions"),
    WGT_O("q_w"), WGT_O("k_w"), OUT_O("q_out"), OUT("k_out"), OUT_O("gate_out")
};

static const RadParamSpec pQkNormRopeGateKv[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_INT("rot"), P_STR("q_dtype"), P_F64O("eps"), P_F64O("wadd"),
    P_INTO("cs_f32"), P_INTO("pos_i64"), P_INTO("no_norm"), P_INT("block_size"),
    P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale")
};
static const RadOperandSpec oQkNormRopeGateKv[] = {
    OPD_O("q_gate"), OPD("k"), OPD("cos_sin"), OPD("positions"),
    WGT_O("q_w"), WGT_O("k_w"), OUT_O("q_out"), OUT("k_out"), OUT_O("gate_out"),
    OPD("v"), OPD("slot_mapping"), INOUT("kv_cache")
};
static const RadOperandSpec oQkNormRopeGateKvStreamed[] = {
    OPD_O("q_gate"), OPD("k"), OPD("cos_sin"), OPD("positions"),
    WGT_O("q_w"), WGT_O("k_w"), OUT_O("q_out"), OUT("k_out"), OUT_O("gate_out"),
    OPD("v"), OPD("slot_mapping"), INOUT("kv_cache"),
    INOUT("res"), INOUT("host"), INOUT_O("slot_block")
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

static const RadParamSpec   pDflashTree[]   = { P_INT("M"), P_INT("steps"), P_INT("top_k"),
                                                P_INT("rank"), P_INT("n_vocab"),
                                                P_INTO("anchor_stride"), P_INT("nodes"),
                                                P_F64O("temp"), P_STR("dtype") };
static const RadOperandSpec oDflashTree[]   = { OPD("cand"), OPD("unary"), OPD_O("hp"),
                                                OPD("anchor"), WGT("pred"), WGT("succ"),
                                                OUT("tokens"), OUT("parents") };

static const RadParamSpec   pDfly2InitBlock[]   = { P_INT("M"), P_INT("block"), P_INT("n"), P_STR("dtype") };
static const RadOperandSpec oDfly2InitBlock[]   = { OPD("anchor_emb"), OPD_O("mtp_delta"), WGT_O("mtp_gate"),
                                                    WGT("mask_emb"), OUT("out") };

static const RadParamSpec   pDfly2IntraMerge[]  = { P_INT("M"), P_INT("block"), P_INT("n_head"),
                                                    P_INT("n_head_kv"), P_INT("head_dim"), P_INT("causal"),
                                                    P_STR("dtype"), P_F64O("scale") };
static const RadOperandSpec oDfly2IntraMerge[]  = { OPD("q"), OPD("k_d"), OPD("v_d"), OPD("ctx_out"),
                                                    OPD("ctx_lse"), OPD_O("gate"), OUT("out") };

static const RadParamSpec   pDfly2BlockGated[]  = { P_INT("M"), P_INT("slot"), P_INT("max_slots"),
                                                    P_INT("n_head"), P_INT("n_head_kv"), P_INT("head_dim"),
                                                    P_STR("dtype"), P_F64O("scale") };
static const RadOperandSpec oDfly2BlockGated[]  = { OPD("q"), OPD("k_blk"), OPD("v_blk"), OPD("ctx_out"),
                                                    OPD("gate_in"), WGT("rel_bias"), WGT("sink"),
                                                    WGT("gate_bias"), OUT("out") };

static const RadParamSpec   pRowTopk[]      = { P_INT("M"), P_INT("N"), P_INT("R"), P_INTO("vocab_off"),
                                                P_STR("dtype") };
static const RadOperandSpec oRowTopk[]      = { OPD("x"), OUT("idx"), OUT("val"), OUT_O("pairs"), OPD_O("ids") };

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
static const RadOperandSpec oLogitBias[] = { INOUT("logits"), OPD("entries"), OPD("values") };
static const RadOperandSpec oTopk[]      = { OPD("logits"), OPD("params"), OUT("cand_idx"), OUT("cand_val"), OUT_O("pairs") };
static const RadOperandSpec oNarrow[]    = { INOUT("cand_idx"), INOUT("cand_val"), OPD("params") };
static const RadOperandSpec oPick[]      = { OPD("cand_idx"), OPD("cand_val"), OPD("params"), OUT("token") };
static const RadOperandSpec oReject[]    = { OPD("cand_idx"), OPD("cand_val"), OPD("params"),
                                             OPD("draft_tok"), OPD("draft_q"),
                                             OPD_O("draft_probs"), OPD_O("draft_idx"),
                                             OUT("token") };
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

/* ---- Wave B1 op schemas ---- */
static const RadParamSpec   pMnCap[]       = { P_INT("M"), P_INT("n"), P_F64("cap"), P_STR("dtype") };
static const RadOperandSpec oScale[]       = { OPD("x"), WGT("s"), OUT("y") };
static const RadOperandSpec oClamp[]       = { OPD("x"), WGT("lo"), WGT("hi"), OUT("y") };
static const RadOperandSpec oScatterRows[] = { OPD("v"), OPD("idx"), INOUT("x") };

static const RadParamSpec pRopeTable[] = {
    P_INT("M"), P_INT("rot"), P_F64("theta"), P_F64("scale"), P_STR("dtype"),
    P_F64O("yarn_factor"), P_F64O("yarn_low"), P_F64O("yarn_high"), P_F64O("yarn_magnitude"),
    P_INTO("head_dim"), P_STRO("ladder")
};
static const RadOperandSpec oRopeTable[] = { OPD("positions"), OUT("cos_sin") };
static const RadParamSpec   pDs41RopeRows[] = {
    P_INT("M"), P_INT("n_head"), P_INT("head_dim"),
    P_INT("rot"), P_INT("off"), P_STR("mode"), P_INT("inverse"), P_STR("dtype")
};
static const RadOperandSpec oDs41RopeRows[] = { INOUT("x"), OPD("cos_sin"), OPD("positions") };

static const RadParamSpec pQkNormRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"), P_INTO("rotary_dim"),
    P_F64O("wadd"), P_INTO("v_norm"), P_STRO("sections"), P_STRO("comps")
};
static const RadOperandSpec oQkNormRope[] = { INOUT("qkv"), OPD_O("positions"), WGT_O("q_w"), WGT_O("k_w") };

static const RadParamSpec   pHcWrite[] = { P_INT("M"), P_INT("n"), P_INT("hc"), P_STR("dtype") };
static const RadOperandSpec oHcEnter[] = { OPD("x"), OUT("h") };
static const RadOperandSpec oHcWrite[] = { OPD("y"), OPD("inj"), INOUT("h") };
static const RadParamSpec   pHcRead[]  = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("lowrank"), P_F64("eps"), P_STR("dtype"),
    P_F64O("wadd"), P_INTO("inject"), P_INTO("group"), P_INTO("rotate"), P_STRO("mix"),
    P_INTO("det")
};
static const RadOperandSpec oHcRead[]  = {
    OPD("h"), WGT("w"), WGT("mix_down"), WGT("mix_up"), WGT_O("inject_w"),
    OUT("x"), OUT_O("inj"), OUT_O("q"), OUT_O("scale"), OUT_O("rq"), OUT_O("rscale")
};
static const RadParamSpec   pMtpEnter[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_F64("eps"), P_STR("dtype"),
    P_F64O("wadd"), P_INTO("ngroup"), P_STRO("fc")
};
static const RadOperandSpec oMtpEnter[] = {
    OPD("h"), OPD("e"), WGT("w_h"), WGT("w_e"), WGT("fc_h"), WGT("fc_e"), OUT("x")
};

static const RadParamSpec   pMhcPre[]        = { P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("iterations"),
                                                 P_F64("eps"), P_F64("hc_eps"), P_INTO("eps_outside"), P_STR("dtype") };
static const RadOperandSpec oMhcPre[]        = { OPD("h"), WGT("fn"), WGT("scale"), WGT("base"),
                                                 OUT("x"), OUT("post"), OUT("comb") };
static const RadParamSpec   pMhcPrePartial[] = { P_INT("M"), P_INT("n"), P_INT("hc"),
                                                 P_INT("chunk"), P_INT("first"), P_INT("chunks"), P_STR("dtype") };
static const RadOperandSpec oMhcPrePartial[] = { OPD("h"), WGT("fn"), OUT("part") };
static const RadParamSpec   pMhcPreFinish[]  = { P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("iterations"),
                                                 P_F64("eps"), P_F64("hc_eps"), P_INT("chunk"),
                                                 P_INTO("eps_outside"), P_STR("dtype") };
static const RadOperandSpec oMhcPreFinish[]  = { OPD("part"), OPD("h"), WGT("scale"), WGT("base"),
                                                 OUT("x"), OUT("post"), OUT("comb") };
static const RadOperandSpec oMhcPost[]       = { OPD("x"), OPD("h"), OPD("post"), OPD("comb"), OUT("out") };
static const RadOperandSpec oMhcContract[]   = { OPD("h"), OUT("x") };
static const RadParamSpec   pMhcMix[]        = { P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("iterations"),
                                                 P_F64("eps"), P_F64("hc_eps"), P_STR("dtype") };
static const RadOperandSpec oMhcMix[]        = { OPD("h"), WGT("fn"), WGT("scale"), WGT("base"),
                                                 OUT("pre"), OUT("post"), OUT("comb") };
static const RadOperandSpec oMhcCollapse[]   = { OPD("h"), OPD("pre"), OUT("x") };
static const RadParamSpec   pMhcHead[]       = { P_INT("M"), P_INT("n"), P_INT("hc"),
                                                 P_F64("eps"), P_F64("hc_eps"), P_INTO("eps_outside"), P_STR("dtype") };
static const RadOperandSpec oMhcHead[]       = { OPD("h"), WGT("fn"), WGT("scale"), WGT("base"), OUT("x") };
static const RadParamSpec   pStreamGate[]    = { P_INT("M"), P_INT("n"), P_INT("hc"), P_F64("eps"),
                                                 P_F64("gate_eps"), P_STR("dtype") };
static const RadOperandSpec oStreamGate[]    = { OPD("h"), OPD("k"), OPD("v"), WGT("w"), OUT("out"), OPD_O("mask") };

static const RadParamSpec   pConvPrep[]      = { P_INT("M"), P_INT("head_k"), P_INT("head_v"),
                                                 P_CHUNK("chunk"), P_INT("conv_width"),
                                                 P_F64O("l2_eps"), P_F64O("softplus_thr") };
static const RadOperandSpec oConvPrep[]      = { OPD("x"), WGT("w"), WGT_O("b"), WGT("A_log"), WGT("dt_bias"),
                                                 INOUT("conv_state"), OPD("cu"), OPD_O("a"), OPD_O("b_gate"),
                                                 OPD_O("cache_idx"), OPD_O("has_init"),
                                                 OUT("q"), OUT("k"), OUT("v"), OUT("g"), OUT("beta") };
static const RadParamSpec   pConvUpdate[]    = { P_INT("q_len"), P_INT("head_k"), P_INT("head_v"),
                                                 P_INT("conv_width"), P_INTO("max_query_len") };
static const RadOperandSpec oConvUpdate[]    = { OPD("x"), WGT("w"), WGT_O("b"), INOUT("conv_state"),
                                                 OPD("state_idx"), OPD("num_accepted"), OPD("cu"),
                                                 OUT("q"), OUT("k"), OUT("v") };
static const RadOperandSpec oConvUpdateTree[]= { OPD("x"), WGT("w"), WGT_O("b"), INOUT("conv_state"),
                                                 OPD("state_idx"), OPD("num_accepted"), OPD("cu"),
                                                 OUT("q"), OUT("k"), OUT("v"), OPD("spec_parent") };
static const RadParamSpec   pKkt[]           = { P_INT("M"), P_INT("head_k"), P_CHUNK("chunk") };
static const RadOperandSpec oKkt[]           = { OPD("k"), OPD("beta"), OPD("g"), OPD("cu"), OUT("A") };
static const RadParamSpec   pChunkScan[]     = { P_INT("M"), P_INT("head_k"), P_INT("head_v"),
                                                 P_CHUNK("chunk"), P_F64O("scale"), P_INTO("state_fp16"),
                                                 P_INTO("stochastic_round"), P_INTO("sr_seed"), P_INTO("sr_head_offset") };
static const RadOperandSpec oChunkScan[]     = { OPD("q"), OPD("k"), OPD("v"), OPD("A"), OPD("g"), OPD("beta"),
                                                 OPD_O("h0"), OPD("cu"), OUT("o"), OUT_O("ht"), OPD_O("state_idx") };
static const RadParamSpec   pRecurrent[]     = { P_INT("q_len"), P_INT("head_k"), P_INT("head_v"),
                                                 P_INTO("n_head_v"), P_F64O("scale"), P_F64O("eps"),
                                                 P_F64O("l2_eps"), P_F64O("softplus_thr"), P_STRO("act"),
                                                 P_INTO("state_fp16"), P_STRO("state_form"),
                                                 P_INTO("stochastic_round"), P_INTO("sr_seed"), P_INTO("sr_head_offset") };
static const RadOperandSpec oRecurrent[]     = { OPD("q"), OPD("k"), OPD("v"), OPD("a"), OPD("b"),
                                                 WGT("A_log"), WGT("dt_bias"), INOUT("state"), OPD("state_idx"),
                                                 OPD("num_accepted"), OPD("cu"), OPD_O("z"), WGT_O("norm_w"),
                                                 OUT("o"), OUT_O("o_q"), OUT_O("o_scale") };
static const RadOperandSpec oRecurrentTree[] = { OPD("q"), OPD("k"), OPD("v"), OPD("a"), OPD("b"),
                                                 WGT("A_log"), WGT("dt_bias"), INOUT("state"), OPD("state_idx"),
                                                 OPD("num_accepted"), OPD("cu"), OPD_O("z"), WGT_O("norm_w"),
                                                 OUT("o"), OUT_O("o_q"), OUT_O("o_scale"), OPD("spec_parent") };
static const RadParamSpec   pConvRecurrent[] = { P_INT("q_len"), P_INT("head_k"), P_INT("head_v"),
                                                 P_INT("conv_width"), P_INTO("n_head_v"), P_F64O("scale"),
                                                 P_F64O("eps"), P_F64O("l2_eps"), P_F64O("softplus_thr"),
                                                 P_STRO("act"), P_INTO("state_fp16"), P_STRO("state_form"),
                                                 P_INTO("stochastic_round"), P_INTO("sr_seed"), P_INTO("sr_head_offset") };
static const RadOperandSpec oConvRecurrent[] = { OPD("x"), WGT("conv_w"), WGT_O("conv_b"), INOUT("conv_state"),
                                                 OPD("conv_idx"), OPD("a"), OPD("b"), WGT("A_log"), WGT("dt_bias"),
                                                 INOUT("state"), OPD("state_idx"), OPD("num_accepted"), OPD("cu"),
                                                 OPD("z"), WGT("norm_w"), OUT("o"), OUT_O("o_q"), OUT_O("o_scale") };
static const RadOperandSpec oConvRecTree[]   = { OPD("x"), WGT("conv_w"), WGT_O("conv_b"), INOUT("conv_state"),
                                                 OPD("conv_idx"), OPD("a"), OPD("b"), WGT("A_log"), WGT("dt_bias"),
                                                 INOUT("state"), OPD("state_idx"), OPD("num_accepted"), OPD("cu"),
                                                 OPD("z"), WGT("norm_w"), OUT("o"), OUT_O("o_q"), OUT_O("o_scale"),
                                                 OPD("spec_parent") };
static const RadParamSpec   pGatedNorm[]     = { P_INT("M"), P_INT("channels"), P_F64("eps"), P_STR("act") };
static const RadOperandSpec oGatedNorm[]     = { OPD("x"), OPD("z"), WGT("w"), OUT("o") };
#ifdef RAD_OMNI_ONLY
static const RadParamSpec   pRecurrentStateEdit[] = {
    P_INT("n_layers"), P_INT("n_head"), P_INT("head_v"), P_INT("head_k"),
    P_F64("scale"), P_F64O("eps")
};
static const RadOperandSpec oRecurrentStateEdit[] = {
    INOUT("state"), OPD("bias"), OPD("gain")
};
/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream)): Gemma-4 PRO-KV */
static const RadParamSpec pAttnPagedProkv[] = {
    P_INT("q_len"), P_INT("head_dim"), P_INT("gqa"), P_INTD("block_size"),
    P_INT("causal"), P_INT("window"), P_STR("q_dtype"), P_STR("kv_dtype"),
    P_F64O("scale"), P_INTO("max_ctx"), P_INTO("n_head"), P_INTO("max_seqs"),
    P_INTO("n_sink"), P_INTO("prokv"), P_F64O("theta"), P_F64O("rope_scale"),
    P_INTO("rotary_dim"), P_STRO("ladder")
};
static const RadOperandSpec oAttnPagedProkv[] = {
    OPD("q"), OPD("kv_cache"), OPD("block_table"), OPD("seqused"),
    OPD_O("k_descale"), OPD_O("v_descale"), OPD_O("cu_seqlens"), OUT("out"),
    OPD("state_index"), OPD("prokv_state")
};
static const RadOperandSpec oAttnPagedProkvTree[] = {
    OPD("q"), OPD("kv_cache"), OPD("block_table"), OPD("seqused"),
    OPD_O("k_descale"), OPD_O("v_descale"), OPD_O("cu_seqlens"), OUT("out"),
    OPD("spec_parent"), OPD("state_index"), OPD("prokv_state")
};
static const RadParamSpec pGemma4ProkvUpdate[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head_kv"), P_F64("eps"),
    P_F64O("wadd"), P_INTO("n_sink"), P_INTO("prokv"), P_STR("dtype")
};
static const RadOperandSpec oGemma4ProkvUpdate[] = {
    OPD("k"), WGT("k_w"), OPD("positions"), OPD("cu_seqlens"),
    OPD("state_index"), INOUT("prokv_state")
};
static const RadParamSpec pGemma4ProkvQnrStore[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"), P_F64O("q_mult"),
    P_INTO("v_from_k"), P_STR("dtype"), P_INTO("v_norm"), P_INT("block_size"),
    P_STR("kv_dtype"), P_INTO("n_sink"), P_INTO("prokv")
};
static const RadOperandSpec oGemma4ProkvQnrStore[] = {
    INOUT("q"), INOUT("k"), INOUT("v"), OPD("positions"),
    WGT("q_w"), WGT("k_w"), OPD("slot_mapping"), INOUT("kv_cache"),
    OPD("cu_seqlens"), OPD("seqused"), OPD("state_index"), INOUT("prokv_state")
};
#endif
static const RadParamSpec   pConv1dDw[]      = { P_INT("M"), P_INT("n"), P_INT("k"), P_INTO("cu_div"),
                                                 P_INTO("dil"), P_STR("dtype"), P_INTO("causal"),
                                                 P_INTO("pad") };
static const RadOperandSpec oConv1dDw[]      = { OPD("x"), WGT("w"), OPD("cu_seqlens"), OUT("y"), WGT_O("b") };

static const RadParamSpec   pRouter[]              = { P_INT("M"), P_INT("n_expert"), P_INT("top_k"), P_INT("norm"), P_STR("dtype") };
static const RadOperandSpec oRouter[]              = { OPD("logits"), OUT("expert_ids"), OUT("expert_w") };
static const RadParamSpec   pRouterSigmoid[]       = { P_INT("M"), P_INT("n_expert"), P_INT("top_k"), P_INT("norm"),
                                                       P_F64("route_scale"), P_STR("dtype"), P_INTO("logit_bias") };
static const RadOperandSpec oRouterSigmoid[]       = { OPD("logits"), WGT("bias"), OUT("ids"), OUT("weights") };
static const RadParamSpec   pRouterScored[]        = { P_INT("M"), P_INT("n_expert"), P_INT("top_k"), P_INT("norm"),
                                                       P_F64("route_scale"), P_STR("score"), P_STR("dtype") };
static const RadParamSpec   pRouterSigmoidGroup[]  = { P_INT("M"), P_INT("n_expert"), P_INT("top_k"),
                                                       P_INT("n_group"), P_INT("topk_group"), P_INT("norm"),
                                                       P_F64("route_scale"), P_STR("dtype") };
static const RadParamSpec   pScatter[]             = { P_INT("M"), P_INT("n_expert"), P_INT("top_k"),
                                                       P_INTO("expert_base"), P_STRO("protect") };
static const RadOperandSpec oScatter[]             = { OPD("expert_ids"), OUT("sorted_tok"),
                                                       OUT("expert_offset"), OUT("expert_count") };
static const RadParamSpec   pRouterTopkScatter[]   = { P_INT("M"), P_INT("n_expert"), P_INTO("n_local"),
                                                       P_INT("top_k"), P_INT("norm"), P_STR("dtype"),
                                                       P_INTO("expert_base"), P_STRO("protect") };
static const RadOperandSpec oRouterTopkScatter[]   = { OPD("logits"), OUT("expert_ids"), OUT("expert_w"),
                                                       OUT("sorted_tok"), OUT("expert_offset"), OUT("expert_count") };
static const RadParamSpec   pRouterGemmScatter[]   = { P_INT("M"), P_INT("K"), P_INT("n_expert"), P_INTO("n_local"),
                                                       P_INT("top_k"), P_INT("norm"), P_STR("dtype"),
                                                       P_INTO("expert_base"), P_STRO("protect") };
static const RadOperandSpec oRouterGemmScatter[]   = { OPD("a"), WGT("b"), WGT_O("gate_b"), OUT("logits"),
                                                       OUT("expert_ids"), OUT("expert_w"), OUT("sorted_tok"),
                                                       OUT("expert_offset"), OUT("expert_count"), OUT_O("gate") };
static const RadParamSpec   pMoeGather[]           = { P_INT("M"), P_INT("n"), P_INT("top_k"), P_STR("dtype"), P_STRO("act") };
static const RadOperandSpec oMoeGather[]           = { OPD("y_expert"), OPD("expert_w"), OPD("sorted_tok"),
                                                       OPD_O("shared"), OPD_O("shared_gate"), OUT("y") };
static const RadParamSpec   pMoeGemm[]             = { P_INT("M"), P_INT("N"), P_INT("K"), P_INT("n_expert"),
                                                       P_INT("top_k"), P_STR("a_order"), P_STR("dtype") };
static const RadOperandSpec oMoeGemm[]             = { OPD("a"), WTAB("w"), OPD("sorted_tok"), OPD("expert_offset"), OUT("y") };
static const RadParamSpec   pMoeGemmQ[]            = { P_INT("M"), P_INT("N"), P_INT("K"), P_INT("n_expert"),
                                                       P_INT("top_k"), P_INT("group"), P_STR("a_order"), P_STR("dtype"),
                                                       P_INTO("N_odd"), P_INTO("K_odd"), P_INTO("parts"), P_INTO("a_group"),
                                                       P_INTO("dot_wide"), P_INTO("no_zero_tail") };
static const RadOperandSpec oMoeGemmQ[]            = { OPD("a"), OPD_O("a_scale"), WTAB("w"), WTAB("w_scale"),
                                                       OPD("sorted_tok"), OPD("expert_offset"),
                                                       WTAB("w_odd"), WTAB("w_odd_scale"), OUT("y"), OPD_O("split") };
static const RadParamSpec   pMoeGemmQMod4[]        = { P_INT("M"), P_INT("N"), P_INT("K"), P_INT("n_expert"),
                                                       P_INT("top_k"), P_INT("group"), P_STR("a_order"), P_STR("dtype"),
                                                       P_INTO("N_1"), P_INTO("K_1"), P_INTO("N_2"), P_INTO("K_2"),
                                                       P_INTO("N_3"), P_INTO("K_3"), P_INTO("parts"), P_INTO("a_group"),
                                                       P_INTO("dot_wide") };
static const RadOperandSpec oMoeGemmQMod4[]        = { OPD("a"), OPD_O("a_scale"), WTAB("w"), WTAB("w_scale"),
                                                       OPD("sorted_tok"), OPD("expert_offset"),
                                                       WTAB("w_1"), WTAB("w_1_scale"), WTAB("w_2"), WTAB("w_2_scale"),
                                                       WTAB("w_3"), WTAB("w_3_scale"), OUT("y"), OPD_O("split") };

/* Wave B2A param & operand specs */
static const RadParamSpec   pGemmBias[] = { P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype"), P_STRO("act") };
static const RadOperandSpec oGemmBias[] = { OPD("a"), WGT("b"), WGT("bias"), OPD_O("res"), OUT("y") };
static const RadParamSpec   pGemmNtF32[] = { P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype"), P_STRO("w_dtype") };
static const RadParamSpec   pQuantFp8[] = { P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"), P_INTO("ue8m0") };
static const RadOperandSpec oQuantFp8[] = { OPD("x"), OUT("q"), OUT("scale") };
static const RadParamSpec   pRmsQuantI8[] = { P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"), P_F64O("wadd") };
static const RadOperandSpec oRmsQuantI8[] = { OPD("x"), INOUT_O("residual"), WGT("w"),
                                              OUT("q"), OUT("scale"), OUT_O("out_bf16"),
                                              WGT_O("w_post"), WGT_O("scalar") };
static const RadParamSpec   pGemmNtQGated[] = { P_INT("M"), P_INT("N"), P_INT("K"), P_INT("group"),
                                                P_STR("dtype"), P_STR("act"), P_F64O("limit") };
static const RadOperandSpec oGemmNtQGated[] = { OPD("a"), OPD("a_scale"), WGT("b"), WGT("b_scale"),
                                                OUT("q"), OUT("scale"), OUT_O("out_bf16") };
static const RadParamSpec   pEmbedQ[] = { P_INT("M"), P_INT("n_embd"), P_INT("n_vocab"), P_STR("dtype"), P_INTO("vocab_offset"), P_F64O("wscale") };
static const RadOperandSpec oEmbedQ[] = { OPD("tokens"), WGT("wte"), WGT_O("scale"), OUT("x"), OPD_O("ahead") };
static const RadParamSpec   pPleGate[] = { P_INT("M"), P_INT("n"), P_INT("hc"), P_F64("eps"), P_STR("dtype"), P_F64O("wadd"), P_F64O("gate_eps") };
static const RadOperandSpec oPleGate[] = { OPD("k"), OPD("q"), OPD("v"), WGT("w_key"), WGT("w_query"), WGT("w_conv"), OUT("gv"), OUT("gvn") };
static const RadParamSpec   pPleConv[] = { P_INT("M"), P_INT("n"), P_INT("width"), P_INT("dilation"), P_STR("dtype") };
static const RadOperandSpec oPleConv[] = { OPD("x"), WGT("w"), INOUT("conv_state"), OPD("cu"), OPD_O("resid"), OPD_O("cache_idx"), OPD_O("has_init"), OPD_O("num_accepted"), OUT("y") };
static const RadParamSpec   pNgramIds[] = { P_INT("M"), P_INT("heads"), P_INT("ngram"), P_INT("eos") };
static const RadOperandSpec oNgramIds[] = { OPD("tok"), INOUT("state"), OPD("cu"), WGT("mult"), WGT("vocab_sizes"), WGT("offsets"), OPD_O("cache_idx"), OPD_O("has_init"), OPD_O("num_accepted"), OUT("ids"), OUT_O("ahead_ids") };
static const RadParamSpec   pGridEmbed[] = { P_INT("M"), P_INT("n"), P_INT("side"), P_STR("dtype") };
static const RadOperandSpec oGridEmbed[] = { INOUT("x"), WGT("table"), OPD("coord") };
static const RadParamSpec   pGridEmbedCpe[] = { P_INT("M"), P_INT("n"), P_INT("side"), P_STR("dtype"), P_INTO("n_prefix") };
static const RadOperandSpec oGridEmbedCpe[] = { INOUT("x"), WGT("table"), OPD("coord"), WGT_O("prefix") };
static const RadParamSpec   pPoolRows[] = { P_INT("M"), P_INT("n"), P_INT("k"), P_F64O("mult"), P_STR("dtype") };
static const RadParamSpec   pSituMul[] = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("gate_cap"), P_F64O("up_cap") };
static const RadParamSpec   pIota[] = { P_INT("M"), P_INT("start"), P_INT("step"), P_INTO("period") };
static const RadOperandSpec oIota[] = { OUT("y") };
static const RadOperandSpec oAttnPagedTree[] = { OPD("q"), OPD("kv_cache"), OPD("block_table"), OPD("seqused"), OPD_O("k_descale"), OPD_O("v_descale"), OPD_O("cu_seqlens"), OUT("out"), OPD("spec_parent") };
static const RadParamSpec   pAttnDense[] = { P_INT("M"), P_INT("head_dim"), P_INT("gqa"), P_INT("causal"), P_STR("dtype"), P_F64O("scale"), P_CAPO("max_seqlen"), P_INTO("window"), P_INTO("cu_div"), P_INTO("block"), P_INTO("window_right") };
static const RadOperandSpec oAttnDense[] = { OPD("q"), OPD("k"), OPD("v"), OPD("cu_seqlens"), OUT("out") };
static const RadParamSpec   pMlaProject[] = { P_INT("M"), P_INT("heads"), P_INT("head_dim"), P_INT("latent_dim"), P_STR("mode"), P_STR("dtype"), P_INTO("w_stride"), P_INTO("w_offset") };
static const RadParamSpec   pMlaAttn[] = { P_INT("M"), P_INT("latent_dim"), P_INT("heads"), P_INT("blocks"), P_INT("block_size"), P_F64("scale"), P_STR("dtype"), P_STRO("kv_dtype") };
static const RadOperandSpec oMlaAttn[] = { OPD("q"), OPD("kv"), OPD("bt"), OPD("length"), OUT("out") };
static const RadParamSpec   pMlaAttnSparse[] = { P_INT("M"), P_INT("heads"), P_INT("latent_dim"), P_INT("rope_dim"), P_INT("block_size"), P_F64("scale"), P_STR("dtype"), P_STRO("kv_dtype") };
static const RadOperandSpec oMlaAttnSparse[] = { OPD("q"), OPD_O("q_rope"), OPD("kv"), OPD("slots"), OPD("length"), WGT_O("sinks"), OUT("out") };
static const RadParamSpec   pQsaBlockKey[] = { P_INT("M"), P_INT("n"), P_INT("ratio"), P_INT("rotary_dim"), P_INTO("pos0"), P_INTO("block_size"), P_F64("eps"), P_F64("theta"), P_F64O("scale"), P_F64O("wadd"), P_STR("dtype"), P_STRO("mode"), P_STRO("sections"), P_F64O("yarn_factor"), P_F64O("yarn_low"), P_F64O("yarn_high"), P_F64O("yarn_magnitude") };
static const RadOperandSpec oQsaBlockKey[] = { OPD("k"), WGT("w"), OPD_O("page"), OPD_O("pos"), OUT("out") };
static const RadParamSpec   pQsaScore[] = { P_INT("M"), P_INT("n"), P_INT("heads"), P_INT("blocks"), P_INT("seqs"), P_STR("dtype") };
static const RadOperandSpec oQsaScore[] = { OPD("q"), OPD("bk"), OPD("bt"), OPD("cu"), OPD("nc"), OUT("score") };
static const RadParamSpec   pQsaSelect[] = { P_INT("M"), P_INT("blocks"), P_INT("topk"), P_INT("ratio"), P_INT("seqs"), P_INTO("signed") };
static const RadOperandSpec oQsaSelect[] = { OPD("score"), OPD("bt"), OPD("nc"), OPD("pos"), OPD("cu"), OUT("sel"), OUT("nsel"), OUT("seqused") };
static const RadParamSpec   pQsaTailStore[] = { P_INT("M"), P_INT("n"), P_INT("ratio"), P_INT("ring"), P_INT("seqs"), P_STR("dtype") };
static const RadOperandSpec oQsaTailStore[] = { OPD("k"), OPD("pos"), OPD("cu"), INOUT("state"), OPD("sidx") };
static const RadParamSpec   pQsaWork[] = { P_INT("M"), P_INT("n"), P_INT("ratio"), P_INT("ring"), P_INT("seqs"), P_CAP("work"), P_STR("dtype") };
static const RadOperandSpec oQsaWork[] = { OPD("k"), OPD("pos"), OPD("cu"), OPD("state"), OPD("sidx"), OPD("bt"), OPD_O("rope"), OUT("stage"), OUT("page"), OUT("bpos"), OUT("nc") };

/* Wave B2B schemas */
static const RadOperandSpec oAttnPagedSink[] = {
    OPD("q"), OPD("kv_cache"), OPD("block_table"), OPD("seqused"),
    OPD_O("k_descale"), OPD_O("v_descale"), OPD_O("cu_seqlens"), WGT("sinks"), OUT("out")
};
static const RadParamSpec   pDflashMarkov[] = {
    P_INT("M"), P_INT("steps"), P_INT("rank"), P_INT("n_vocab"), P_INTO("anchor_stride"), P_STR("dtype")
};
static const RadOperandSpec oDflashMarkov[] = {
    OPD("logits"), OPD("anchor"), WGT("pred"), WGT("succ"), OUT("tile_scores"), OUT("tile_tokens"), OUT("tokens")
};
static const RadParamSpec   pPairArgmax[] = { P_INT("M"), P_INT("n"), P_STR("dtype") };
static const RadOperandSpec oPairArgmax[] = { OPD("pairs"), OUT("idx"), OUT_O("val") };
static const RadParamSpec   pEmbedPlanes[] = {
    P_INT("M"), P_INT("n_embd"), P_INT("n_vocab"), P_INT("group"), P_STR("dtype"), P_INTO("vocab_offset"), P_F64O("mult")
};
static const RadOperandSpec oEmbedPlanes[] = { OPD("tokens"), WGT("codes"), WGT("scale"), WGT_O("table"), OUT("x") };
static const RadParamSpec   pQuantRoundtrip[] = { P_INT("M"), P_INT("n"), P_INT("block"), P_STR("format"), P_STR("scale"), P_STR("dtype") };
static const RadOperandSpec oQuantRoundtrip[] = { INOUT("x") };
static const RadParamSpec   pSoftmaxPool[] = { P_INT("M"), P_INT("n"), P_INT("ratio"), P_STR("dtype") };
static const RadOperandSpec oSoftmaxPool[] = { OPD("stage"), OUT("out"), OPD_O("page") };
static const RadParamSpec   pAttnSparseSink[] = {
    P_INT("M"), P_INT("heads"), P_INT("dim"), P_INT("window"), P_INT("ratio"), P_INT("topk"),
    P_F64("scale"), P_STR("dtype"), P_STRO("latent_format")
};
static const RadOperandSpec oAttnSparseSink[] = {
    OPD("q"), OPD("window_cache"), OPD("window_bt"), OPD("window_used"),
    OPD_O("comp_cache"), OPD_O("comp_bt"), OPD_O("sel"), OPD("positions"), OPD("cu_seqlens"),
    WGT("sinks"), OUT("out")
};
static const RadParamSpec   pIndexScore[] = {
    P_INT("M"), P_INT("heads"), P_INT("dim"), P_INT("ratio"), P_INT("width"), P_F64("wscale"),
    P_STR("dtype"), P_INTO("row_part"), P_STRO("key_format")
};
static const RadOperandSpec oIndexScore[] = {
    OPD("q"), OPD("w"), OPD("index_cache"), OPD("bt"), OPD("positions"), OPD("cu_seqlens"), OUT("score")
};
static const RadParamSpec   pIndexCand[] = { P_INT("M"), P_INT("width"), P_INT("block"), P_INT("topk_blocks"), P_INT("ratio") };
static const RadOperandSpec oIndexCand[] = { OPD("score"), OPD("positions"), OUT("keep") };
static const RadParamSpec   pIndexTopk[] = { P_INT("M"), P_INT("width"), P_INT("topk"), P_INT("ratio"), P_INTO("block") };
static const RadOperandSpec oIndexTopk[] = { OPD("score"), OPD_O("keep"), OPD("positions"), OUT("sel") };
static const RadParamSpec   pEntryStore[] = { P_INT("M"), P_INT("n"), P_INT("block_size"), P_STR("dtype"), P_STRO("format") };
static const RadOperandSpec oEntryStore[] = { OPD("x"), OPD("page"), INOUT("cache") };
static const RadParamSpec   pTokenMap[] = { P_INT("M"), P_INT("n_vocab") };
static const RadOperandSpec oTokenMap[] = { OPD("ids"), WGT("table"), OUT("mapped") };

/* Multi-GPU collectives (100% schema-synced with libref and libr4d). */
static const RadParamSpec   pAllReduce[] = {
    P_INT("world_size"), P_INT("numel"), P_STR("dtype"), P_INT("exact"),
    P_INTO("min_bytes"), P_INTO("hops"), P_INTO("overlap"),
};
static const RadOperandSpec oAllReduce[] = { INOUT("x"), OUT_O("y") };

static const RadParamSpec   pAllGather[] = {
    P_INT("world_size"), P_INT("numel"), P_STR("dtype"), P_INTO("row"),
};
static const RadOperandSpec oAllGather[] = { OPD("x"), OUT("y") };

static const RadParamSpec   pPixtralMerge[] = { P_INT("M"), P_INT("n"), P_INT("merge"), P_STR("dtype") };
static const RadOperandSpec oPixtralMerge[] = { OPD("x"), OPD("coord"), OUT("y") };

/* NemoChonk / MistralLarge5 + SDSA + Pixtral Vision schemas (synced 1:1 with abi/rad_op_schemas.h) */
static const RadParamSpec   pSubI32[]      = { P_INT("M") };
static const RadOperandSpec oSubI32[]      = { OPD("x"), OPD("s"), OUT("y") };

static const RadParamSpec   pAddRmsnorm[]  = { P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"),
                                               P_F64O("wadd"), P_F64O("mult") };
static const RadOperandSpec oAddRmsnorm[]  = { INOUT("x"), OPD("a"), WGT("w"), OUT("y") };

static const RadParamSpec   pRelu2Clamped[]     = { P_INT("M"), P_INT("n"), P_F64("limit"),
                                                    P_INTO("round"), P_STR("dtype") };
static const RadParamSpec   pRelu2ClampedQfp8[] = { P_INT("M"), P_INT("n"), P_F64("limit"),
                                                    P_INTO("round"), P_INT("group"), P_INTO("ue8m0"),
                                                    P_STR("dtype") };
static const RadOperandSpec oRelu2ClampedQfp8[] = { OPD("x"), OUT("q"), OUT("scale"),
                                                    OUT_O("out_bf16"), OPD_O("active_rows") };
static const RadParamSpec   pRelu2ClampedHad[]  = { P_INT("M"), P_INT("n"), P_F64("limit"),
                                                    P_INTO("round"), P_INT("group"), P_STR("dtype") };
static const RadOperandSpec oRelu2ClampedHad[]  = { OPD("x"), OUT("q"), OUT("scale"), OUT_O("out_bf16") };

static const RadParamSpec   pWresRead[]    = { P_INT("M"), P_INT("n"), P_INT("streams"), P_STR("dtype") };
static const RadOperandSpec oWresRead[]    = { OPD("s"), WGT("r"), OUT("y") };

static const RadParamSpec   pWresWrite[]   = { P_INT("M"), P_INT("n"), P_INT("streams"),
                                               P_F64("max_forget"), P_STR("dtype") };
static const RadOperandSpec oWresWrite[]   = { OPD("u"), OPD_O("u2"), WGT("w"), WGT("ret"), INOUT("s") };

static const RadParamSpec   pWresReadHad[] = { P_INT("M"), P_INT("n"), P_INT("streams"), P_F64("eps"),
                                               P_F64O("wadd"), P_INT("group"), P_STR("dtype") };
static const RadOperandSpec oWresReadHad[] = { OPD("s"), WGT("r"), WGT("w"), OUT("q"), OUT("scale"),
                                               OUT_O("out_bf16") };

static const RadParamSpec   pGdpGateHad[]  = { P_INT("M"), P_INT("n"), P_INT("head_dim"), P_F64("eps"),
                                               P_INT("group"), P_STR("dtype") };
static const RadOperandSpec oGdpGateHad[]  = { OPD("z"), OPD("o"), WGT("w"), OUT("q"), OUT("scale"),
                                               OUT_O("out_bf16") };

static const RadParamSpec   pGdpUpdate[]   = { P_INT("M"), P_INT("heads"), P_INT("head_k"),
                                               P_INT("head_v"), P_INT("householder"), P_F64("scale"),
                                               P_F64("l2_eps"), P_STR("mode"), P_STR("dtype"),
                                               P_STRO("state_form"), P_F64O("norm_eps"), P_F64O("lower_bound") };
static const RadOperandSpec oGdpUpdate[]   = { OPD("q"), OPD("k"), OPD("v"), OPD_O("a"), OPD_O("b"),
                                               WGT("A_log"), WGT("dt_bias"), INOUT("state"),
                                               OPD("state_idx"), OPD("cu"), OPD_O("num_accepted"),
                                               OPD_O("has_init"), OUT("o"), WGT_O("conv_w"),
                                               INOUT_O("conv_state"), OPD_O("conv_idx"), OPD_O("in_x"),
                                               WGT_O("ab_w"), OPD_O("z_gate"), WGT_O("o_norm_w"),
                                               OUT_O("o_q"), OUT_O("o_scale") };

static const RadParamSpec   pGdpChunk[]    = { P_INT("M"), P_INT("heads"), P_INT("head_k"),
                                               P_INT("head_v"), P_INT("householder"), P_INTO("chunk"),
                                               P_F64("scale"), P_F64("l2_eps"), P_STR("dtype"),
                                               P_F64O("lower_bound") };
static const RadOperandSpec oGdpChunk[]    = { OPD("q"), OPD("k"), OPD("v"), OPD("a"), OPD("b"),
                                               WGT("A_log"), WGT("dt_bias"), INOUT("state"),
                                               OPD("state_idx"), OPD("cu"), OPD_O("has_init"), OUT("o") };

static const RadParamSpec   pDsaQuant[]    = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("floor") };
static const RadOperandSpec oDsaQuant[]    = { OPD("x"), OUT("q"), OUT("scale") };

static const RadParamSpec   pKvStoreFp8ds[] = { P_INT("M"), P_INT("head_dim"), P_INT("block_size") };
static const RadOperandSpec oKvStoreFp8ds[] = { OPD("k"), OPD("v"), OPD("slot_mapping"), INOUT("kv_cache") };

static const RadParamSpec   pDsaIndexStore[] = { P_INT("M"), P_INT("n"), P_INT("block_size"), P_F64O("eps") };
static const RadOperandSpec oDsaIndexStore[] = { OPD("k"), OPD_O("k_scale"), OPD("slot_mapping"),
                                                 INOUT("cache"), WGT_O("norm_w"), WGT_O("norm_b"),
                                                 OPD_O("gate_in"), OUT_O("gate_out") };

static const RadParamSpec   pDsaTokenScore[] = { P_INT("M"), P_INT("n"), P_INT("heads"), P_INT("window"),
                                                 P_INT("block_size"), P_INT("seqs"), P_STR("dtype"),
                                                 P_INTO("row_part") };
static const RadOperandSpec oDsaTokenScore[] = { OPD("q"), OPD("q_scale"), OPD("gate"), OPD("cache"),
                                                 OPD("bt"), OPD("positions"), OPD("cu"), OUT("score"),
                                                 OUT_O("cu_part") };

static const RadParamSpec   pDsaTokenSelect[] = { P_INT("M"), P_INT("topk"), P_INT("window"),
                                                  P_INT("block_size"), P_INT("seqs") };
static const RadOperandSpec oDsaTokenSelect[] = { OPD_O("scores"), OPD("kv_bt"), OPD("positions"),
                                                  OPD("cu_seqlens"), OUT("slots"), OUT("length") };

static const RadParamSpec   pMqaAttnSparse[] = { P_INT("M"), P_INT("heads"), P_INT("head_dim"),
                                                 P_INT("block_size"), P_F64("scale"), P_STR("dtype"),
                                                 P_STRO("kv_dtype") };
static const RadOperandSpec oMqaAttnSparse[] = { OPD("q"), OPD("kv"), OPD("slots"), OPD("length"),
                                                 OUT("out"), OUT_O("o_q"), OUT_O("o_scale") };

static const RadParamSpec   pPixtralRope[] = { P_INT("M"), P_INT("head_dim"), P_INT("n_head"),
                                               P_F64("theta"), P_STR("dtype") };
static const RadOperandSpec oPixtralRope[] = { INOUT("qkv"), OPD("coord") };

static const RadParamSpec   pEmbedAttn[]   = { P_INT("M"), P_INT("head_dim"), P_INT("gqa"), P_INT("causal"),
                                               P_INTO("max_seqlen"), P_STR("dtype"), P_F64O("scale") };
static const RadOperandSpec oEmbedAttn[]   = { OPD("q"), OPD("k"), OPD("v"), OPD("cu_seqlens"), OUT("out") };

/* GPTQ calibration Gram accumulator & Gemma-4 Audio conformer schemas (match abi/rad_op_schemas.h) */
static const RadParamSpec   pGramAccum[]    = { P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"),
                                                P_INTO("upper") };
static const RadOperandSpec oGramAccum[]    = { OPD("a"), OPD_O("a_scale"), INOUT("h") };
static const RadParamSpec   pRelSinusoid[]  = { P_INT("M"), P_INT("n"), P_F64O("max_timescale"),
                                                P_STR("dtype") };
static const RadOperandSpec oRelSinusoid[]  = { OUT("y") };
static const RadParamSpec   pConv2d[]       = { P_INT("M"), P_INT("width"), P_INT("cin"), P_INT("cout"),
                                                P_INT("kh"), P_INT("kw"), P_INT("stride"), P_INT("pad"),
                                                P_INTO("cu_div"), P_INTO("valid_stride"), P_STR("dtype"),
                                                P_INTO("t_last"), P_STRO("act"), P_INTO("stride_w"),
                                                P_INTO("groups") };
static const RadOperandSpec oConv2d[]       = { OPD("x"), WGT("w"), OPD("cu_seqlens"), OPD_O("valid"),
                                                OUT("y"), WGT_O("b") };
static const RadParamSpec   pAttnLocalRel[] = { P_INT("M"), P_INT("head_dim"), P_INT("n_head"),
                                                P_INT("left"), P_INT("right"), P_F64("softcap"),
                                                P_INTO("cu_div"), P_STR("dtype") };
static const RadOperandSpec oAttnLocalRel[] = { OPD("q"), OPD("k"), OPD("v"), OPD("relk"), WGT("pds"),
                                                OPD("cu_seqlens"), OUT("out") };
static const RadParamSpec   pWindowOrder[]  = { P_INT("M"), P_INT("window") };
static const RadOperandSpec oWindowOrder[]  = { OPD("crd"), OPD_O("cu"), OUT("idx"), OUT("inv"), OUT("pos"), OUT("cuw") };
static const RadParamSpec   pTableAdd[]     = { P_INT("M"), P_INT("n"), P_INT("L"), P_STR("dtype") };
static const RadOperandSpec oTableAdd[]     = { OPD("x"), WGT("t"), OUT("y") };

static const RadParamSpec   pArRmsNorm[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("world_size"), P_STR("dtype"),
    P_F64O("wadd"), P_INTO("wire"),
};
static const RadOperandSpec oArRmsNorm[] = { INOUT("x"), INOUT_O("residual"), WGT("w"), OUT("y") };

/* Runtime multi-LoRA schemas (exact match to libref/ref_registry.cpp & libr4d/r4d_rows.cpp) */
static const RadParamSpec   pLoraShrink[] = { P_INT("M"), P_INT("K"), P_INT("R"), P_INT("S"),
                                              P_INTO("group"), P_STR("dtype") };
static const RadOperandSpec oLoraShrink[] = { OPD("a"), OPD_O("a_scale"), OPD("slot"),
                                              OPD("lora_a"), OUT("t"), OPD_O("r_scale") };
static const RadParamSpec   pLoraExpand[] = { P_INT("M"), P_INT("N"), P_INT("R"), P_INT("S"),
                                              P_STR("dtype") };
static const RadOperandSpec oLoraExpand[] = { OPD("t"), OPD("slot"), OPD("lora_b"), OPD("scale"),
                                              INOUT("y") };

/* Speculative maximal-coupling schemas (exact match to plugin/spechub/spechub.cpp & docs/OPS.md) */
static const RadParamSpec   pSpecPropose[] = {
    P_INT("M"), P_INT("n_vocab"), P_INT("round"), P_INT("max_rounds"), P_F64O("q_temp"),
};
static const RadOperandSpec oSpecPropose[] = {
    INOUT("idx"), OPD("val"), OPD("seq_ids"), OPD("draw"), INOUT("state"),
    OUT_O("tokens"), OUT_O("prev"),
};
static const RadParamSpec   pSpecVerify[] = {
    P_INT("M"), P_INT("n_cand"), P_INT("n_vocab"),
};
static const RadOperandSpec oSpecVerify[] = {
    OPD("cand_idx"), OPD("cand_val"), OPD("params"), OPD("state"), INOUT("token"),
};
static const RadOperandSpec oSpecTrav[] = {
    OPD("cand_idx"), OPD("cand_val"), OPD("params"), OPD("state"), INOUT("token"), OPD("topo"),
};
static const RadParamSpec   pSpecDflash[] = {
    P_INT("M"), P_INT("steps"), P_INT("top_k"), P_INT("rank"), P_INT("n_vocab"),
    P_INT("anchor_stride"), P_INT("max_rounds"), P_F64O("q_temp"),
};
static const RadOperandSpec oSpecDflash[] = {
    OPD("cand"), OPD("unary"), OPD_O("hp"), OPD("anchor"), WGT("pred"), WGT("succ"),
    OPD("seq_ids"), OPD("draw"), INOUT("tokens"), INOUT("state"),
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
    { "kv_store",                   ARR(pKvStore),          ARR(oKvStore),          "Paged KV cache store on Ada sm_89 & Blackwell sm_120." },
    { "kv_store_streamed",          ARR(pKvStore),          ARR(oKvStoreStreamed),  "Streamed paged KV cache store (pinned host mirror always + resident VRAM ring slot) on Ada sm_89 & Blackwell sm_120." },
    { "kv_resolve",                 ARR(pKvResolve),        ARR(oKvResolve),        "Device-resident sparse-KV residency map, CLOCK eviction, and PCIe host->VRAM miss copy on Ada sm_89 & Blackwell sm_120." },
    { "qkv_norm_rope",              ARR(pQkvNormRope),      ARR(oQkvNormRope),      "Fused per-head QK RMSNorm + NeoX RoPE on separate Q/K/V on Blackwell sm_120." },
    { "qkv_norm_rope_kv_store",     ARR(pQkvNormRopeKv),    ARR(oQkvNormRopeKv),    "Fused per-head QK RMSNorm + NeoX RoPE + paged KV store on Blackwell sm_120." },
    { "qk_norm_rope_gate",          ARR(pQkNormRopeGate),   ARR(oQkNormRopeGate),   "Fused [q|gate] split + QK RMSNorm + table NeoX RoPE on Blackwell sm_120." },
    { "qk_norm_rope_gate_kv_store",          ARR(pQkNormRopeGateKv), ARR(oQkNormRopeGateKv),         "Fused [q|gate] split + QK RMSNorm + table NeoX RoPE + paged KV store on Ada sm_89 & Blackwell sm_120." },
    { "qk_norm_rope_gate_kv_store_streamed", ARR(pQkNormRopeGateKv), ARR(oQkNormRopeGateKvStreamed), "Fused [q|gate] split + QK RMSNorm + table NeoX RoPE + streamed KV store (host mirror + resident ring) on Ada sm_89 & Blackwell sm_120." },
    { "attn_paged",             ARR(pAttnPaged),       ARR(oAttnPaged),       "Paged FlashAttention-style warp-cooperative attention on Blackwell sm_120." },
    { "attn_paged_lse",         ARR(pAttnPaged),       ARR(oAttnPagedLse),    "Paged FlashAttention + Split-KV also emitting per-(row, head) natural-log softmax LSE on Blackwell sm_120." },
    { "attn_paged_qrow",        ARR(pAttnPaged),       ARR(oAttnPaged),       "Paged FlashAttention reading q at its own row pitch on Blackwell sm_120." },
    { "attn_paged_qrow_tree",   ARR(pAttnPaged),       ARR(oAttnPagedTree),   "Paged speculative tree FlashAttention reading q at its own row pitch on Blackwell sm_120." },
    { "attn_paged_ahead",       ARR(pAttnPaged),       ARR(oAttnPaged),       "Non-causal paged attention with behind-only sliding window on Blackwell sm_120." },
    { "attn_paged_qrow_ahead",  ARR(pAttnPaged),       ARR(oAttnPaged),       "Non-causal paged attention with behind-only window reading q at its own row pitch on Blackwell sm_120." },
    { "gemm_nt",                ARR(pGemm),            ARR(oGemm),            "cuBLASLt BF16/FP16/F32 dense GEMM (Y = A @ B^T) on Blackwell sm_120." },
    { "gemm_nt_q",              ARR(pGemmQ),           ARR(oGemmQ),           "Quantized GEMM (IQR-V4 TrellisMad, i8a8/i8a8h/IQ8R, w2a8, w8a8) on Blackwell sm_120." },
    { "logits_gemm",            ARR(pLogits),          ARR(oLogits),          "LM head logits projection (BF16/F16/F32 and INT8) on Blackwell sm_120." },
    { "dequant_w4",             ARR(pDequantW4),       ARR(oDequantW4),       "4-bit fragment-order dequantization on Blackwell sm_120." },
    { "had_quant_act_i8g",      ARR(pQuant),           ARR(oQuantGroup),      "FWHT-128 + per-group symmetric INT8 quantizer on Blackwell sm_120." },
    { "rmsnorm_had_quant_i8g",  ARR(pRmsQuantFp8),     ARR(oRmsQuantFp8),     "Fused RMSNorm + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "gated_had_quant_i8g",          ARR(pGatedHadQuantI8g), ARR(oGatedQuantFp8),   "Fused gated product + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "swiglu_clamped_had_quant_i8g", ARR(pSwigluClampedHad), ARR(oGatedQuantFp8),   "Fused clamped SwiGLU + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "gate_had_quant_i8g",           ARR(pGateQuant),        ARR(oGateQuantFp8),    "Fused separate gate*x + FWHT-128 + per-group INT8 quantizer on Blackwell sm_120." },
    { "quant_act_i8g",          ARR(pQuant),           ARR(oQuantGroup),      "Per-group symmetric INT8 quantizer on Blackwell sm_120." },
    { "quant_act_i8",           ARR(pQuant),           ARR(oQuant),           "Per-row symmetric INT8 quantizer + optional group asum on Blackwell sm_120." },
    { "dflash_conv",            ARR(pDflashConv),      ARR(oDflashConv),      "DFlash2 grouped dynamic causal depthwise conv on Blackwell sm_120." },
    { "dflash_select",          ARR(pDflashSelect),    ARR(oDflashSelect),    "DFlash2 low-rank greedy candidate lattice walk on Blackwell sm_120." },
    { "dflash_tree",            ARR(pDflashTree),      ARR(oDflashTree),      "DFlash2 best-first speculative tree growth over candidate lattice on Blackwell sm_120." },
    { "dfly2_init_block",       ARR(pDfly2InitBlock),  ARR(oDfly2InitBlock),  "DFly2-KV draft block initialization on Blackwell sm_120." },
    { "dfly2_intra_merge",      ARR(pDfly2IntraMerge), ARR(oDfly2IntraMerge), "DFly2-KV online-softmax merge of paged context attention with ephemeral intra-block KV on Blackwell sm_120." },
    { "dfly2_block_gated_attn", ARR(pDfly2BlockGated), ARR(oDfly2BlockGated), "DFly2-KV attentive correction causal intra-block read with relative bias, sink, and tanh gate on Blackwell sm_120." },
    { "row_topk",               ARR(pRowTopk),         ARR(oRowTopk),         "Exact per-row descending top-R selection on Blackwell sm_120." },
    { "row_topk_merge",         ARR(pRowTopkMerge),    ARR(oRowTopkMerge),    "Exact multi-rank top-R merge on Blackwell sm_120." },
    { "logit_rerank",           ARR(pLogitRerank),     ARR(oLogitRerank),     "Exact candidate rescoring against BF16 or INT8 LM head on Blackwell sm_120." },
    { "sample_penalties",       ARR(pPenal),           ARR(oPenalties),       "Repetition/frequency/presence penalties on Blackwell sm_120." },
    { "sample_dry",             ARR(pPenal),           ARR(oDry),             "DRY repetition penalty on Blackwell sm_120." },
    { "sample_ngram_ban",       ARR(pPenal),           ARR(oNgramBan),        "Windowed no-repeat n-gram ban on Blackwell sm_120." },
    { "sample_temp",            ARR(pMVocab),          ARR(oTemp),            "Per-row temperature scaling on Blackwell sm_120." },
    { "sample_mask",            ARR(pMVocab),          ARR(oMask),            "GBNF grammar bitmask on Blackwell sm_120." },
    { "sample_logit_bias",      ARR(pMVocab),          ARR(oLogitBias),       "Sparse finite-only additive logit bias on Blackwell sm_120." },
    { "sample_topk",            ARR(pTopk),            ARR(oTopk),            "Top-k logit selection on Blackwell sm_120." },
    { "sample_topp",            ARR(pMCand),           ARR(oNarrow),          "Nucleus top-p candidate narrowing on Blackwell sm_120." },
    { "sample_minp",            ARR(pMCand),           ARR(oNarrow),          "Min-p candidate narrowing on Blackwell sm_120." },
    { "sample_typical",         ARR(pMCand),           ARR(oNarrow),          "Locally typical candidate narrowing on Blackwell sm_120." },
    { "sample_xtc",             ARR(pMCand),           ARR(oNarrow),          "XTC candidate narrowing on Blackwell sm_120." },
    { "sample_pick",            ARR(pMCand),           ARR(oPick),            "Seeded inverse-CDF sampling on Blackwell sm_120." },
    { "sample_reject",          ARR(pMCand),           ARR(oReject),          "Exact stochastic rejection sampling with residual resampling on Blackwell sm_120." },
    { "sample_argmax",          ARR(pMVocab),          ARR(oArgmax),          "Greedy argmax sampling on Blackwell sm_120." },
    { "sample_logprobs",        ARR(pLogprobs),        ARR(oLogprobs),        "Raw distribution logprobs summary on Blackwell sm_120." },
    /* OMNI-ONLY — DO NOT UPSTREAM: Multilingual Vocab Guard v2 */
    { "sample_mguard_gate",     ARR(kMguardSp_mguard_gate),  ARR(kMguardSo_mguard_gate),  "Zero-sync GPU Multilingual Vocab Guard Stage 1 on Blackwell sm_120." },
    { "sample_mguard_apply",    ARR(kMguardSp_mguard_apply), ARR(kMguardSo_mguard_apply), "Zero-sync GPU Multilingual Vocab Guard Stage 2 on Blackwell sm_120." },
    { "hc_project",             ARR(pHcProject),       ARR(oHcProject),       "Control-vector projection & CAST conditional probe on Blackwell sm_120." },
    { "hc_cast_route",          ARR(pHcCastRoute),     ARR(oHcCastRoute),     "CAST v3+ ridge router (full-stream + OOD whitening) on Blackwell sm_120." },
    { "hc_cast_add",            ARR(pHcCastAdd),       ARR(oHcCastAdd),       "CAST v3+ steering injection (norm-preserving + target-cos + geodesic-cos + token gates) on Blackwell sm_120." },
    { "hc_token_gate_eval",     ARR(pHcTokenGateEval), ARR(oHcTokenGateEval), "CAST v3+ commit-only Leaky-PID & soft-ramp token gate evaluator on Blackwell sm_120." },
    /* Wave B1: Elem / Norm / RoPE */
    { "rmsnorm_p",              ARR(pLayernorm),       ARR(oUnary),           "Weightless RMSNorm on Blackwell sm_120." },
    { "scale",                  ARR(pMnD),             ARR(oScale),           "Scalar tensor scale on Blackwell sm_120." },
    { "sigmoid",                ARR(pMnD),             ARR(oUnary),           "Elementwise sigmoid on Blackwell sm_120." },
    { "silu",                   ARR(pMnD),             ARR(oUnary),           "Elementwise SiLU on Blackwell sm_120." },
    { "gelu",                   ARR(pMnD),             ARR(oUnary),           "Exact erf GeLU on Blackwell sm_120." },
    { "gelu_tanh",              ARR(pMnD),             ARR(oUnary),           "Tanh GeLU approximation on Blackwell sm_120." },
    { "clamp",                  ARR(pMnD),             ARR(oClamp),           "Scalar-bounds clamp on Blackwell sm_120." },
    { "logit_softcap",          ARR(pMnCap),           ARR(oUnary),           "Final-logit softcap on Blackwell sm_120." },
    { "scatter_rows",           ARR(pMnD),             ARR(oScatterRows),     "Row scatter on Blackwell sm_120." },
    { "rope_rows",              ARR(pRope),            ARR(oRope),            "Row-form RoPE on Blackwell sm_120." },
    { "ds41_rope_rows",         ARR(pDs41RopeRows),    ARR(oDs41RopeRows),    "Table-driven row-form RoPE on Blackwell sm_120." },
    { "rope_table",             ARR(pRopeTable),       ARR(oRopeTable),       "Position-indexed cos/sin RoPE table on Blackwell sm_120." },
    { "qk_norm_rope",           ARR(pQkNormRope),      ARR(oQkNormRope),      "Per-head QK RMSNorm + RoPE on Blackwell sm_120." },
    /* Wave B1: HC=4 & mHC */
    { "hc_enter",               ARR(pHcWrite),         ARR(oHcEnter),         "Hyper-connections stream entry on Blackwell sm_120." },
    { "hc_read",                ARR(pHcRead),          ARR(oHcRead),          "Hyper-connections grouped RMSNorm + low-rank gated read on Blackwell sm_120." },
    { "hc_write",               ARR(pHcWrite),         ARR(oHcWrite),         "Hyper-connections gated stream write on Blackwell sm_120." },
    { "mtp_enter",              ARR(pMtpEnter),        ARR(oMtpEnter),        "MTP head entry (two norms + per-sub-stream fc_h + broadcast fc_e) on Blackwell sm_120." },
    { "mhc_pre",                ARR(pMhcPre),          ARR(oMhcPre),          "Manifold HC pre-projection + Sinkhorn mixing + collapse on Blackwell sm_120." },
    { "mhc_pre_partial",        ARR(pMhcPrePartial),   ARR(oMhcPrePartial),   "Manifold HC column-chunked partial projection on Blackwell sm_120." },
    { "mhc_pre_finish",         ARR(pMhcPreFinish),    ARR(oMhcPreFinish),    "Manifold HC finish from column-chunked partials on Blackwell sm_120." },
    { "mhc_post",               ARR(pHcWrite),         ARR(oMhcPost),         "Manifold HC post-projection stream update on Blackwell sm_120." },
    { "mhc_contract",           ARR(pHcWrite),         ARR(oMhcContract),     "Manifold HC stream mean contraction on Blackwell sm_120." },
    { "mhc_mix",                ARR(pMhcMix),          ARR(oMhcMix),          "Manifold HC Sinkhorn mixing coefficients on Blackwell sm_120." },
    { "mhc_collapse",           ARR(pHcWrite),         ARR(oMhcCollapse),     "Manifold HC pre-weighted stream collapse on Blackwell sm_120." },
    { "mhc_head",               ARR(pMhcHead),         ARR(oMhcHead),         "Manifold HC learned head contraction on Blackwell sm_120." },
    { "stream_gate_add",        ARR(pStreamGate),      ARR(oStreamGate),      "Stream-gated residual add on Blackwell sm_120." },
    /* Wave B1: GDN / Linear-Attention / Conv1d */
    { "gdn_conv_prep",                  ARR(pConvPrep),      ARR(oConvPrep),      "GDN prefill conv + L2-norm + gate cumsum on Blackwell sm_120." },
    { "gdn_conv_update",                ARR(pConvUpdate),    ARR(oConvUpdate),    "GDN decode rolling conv update on Blackwell sm_120." },
    { "gdn_conv_update_tree",           ARR(pConvUpdate),    ARR(oConvUpdateTree),"GDN tree-verify rolling conv update on Blackwell sm_120." },
    { "gdn_kkt_solve",                  ARR(pKkt),           ARR(oKkt),           "GDN chunk KKT triangular inverse solve on Blackwell sm_120." },
    { "gdn_chunk_scan",                 ARR(pChunkScan),     ARR(oChunkScan),     "GDN register-resident chunked scan on Blackwell sm_120." },
    { "gdn_recurrent_update",           ARR(pRecurrent),     ARR(oRecurrent),     "GDN decode recurrent update + gated RMSNorm on Blackwell sm_120." },
    { "gdn_recurrent_update_tree",      ARR(pRecurrent),     ARR(oRecurrentTree), "GDN low-rank tree-verify recurrent update on Blackwell sm_120." },
    { "gdn_conv_recurrent_update",      ARR(pConvRecurrent), ARR(oConvRecurrent), "GDN fused inline conv + recurrent update on Blackwell sm_120." },
    { "gdn_conv_recurrent_update_tree", ARR(pConvRecurrent), ARR(oConvRecTree),   "GDN fused inline conv + tree-verify recurrent update on Blackwell sm_120." },
    { "gdn_gated_rmsnorm",              ARR(pGatedNorm),     ARR(oGatedNorm),     "GDN gated RMSNorm on Blackwell sm_120." },
#ifdef RAD_OMNI_ONLY
    { "recurrent_state_edit",           ARR(pRecurrentStateEdit), ARR(oRecurrentStateEdit), "OMNI-ONLY: one-shot post-prefill LPTune-style recurrent-state edit on sm_89/sm_120." },
    /* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream)): Gemma-4 PRO-KV */
    { "gemma4_prokv_update",            ARR(pGemma4ProkvUpdate),  ARR(oGemma4ProkvUpdate),  "OMNI-ONLY: freeze per-sequence Gemma-4 PRO-KV means mu_V and mu_K = mu_V * w_kn on sm_89/sm_120." },
    { "gemma4_prokv_qnr_store",         ARR(pGemma4ProkvQnrStore),ARR(oGemma4ProkvQnrStore),"OMNI-ONLY: Gemma-4 global qkv_norm_rope + lossless <bos> sink capture + PRO-KV centering + paged KV store on sm_89/sm_120." },
    { "attn_paged_prokv",               ARR(pAttnPagedProkv),     ARR(oAttnPagedProkv),     "OMNI-ONLY: Gemma-4 h512 paged attention with lossless <bos> sink + PRO-KV restoration on sm_89/sm_120." },
    { "attn_paged_prokv_tree",          ARR(pAttnPagedProkv),     ARR(oAttnPagedProkvTree), "OMNI-ONLY: attn_paged_prokv with tree-verify spec_parent mask on sm_89/sm_120." },
#endif
    { "conv1d_dw",                      ARR(pConv1dDw),      ARR(oConv1dDw),      "Segment-wise causal depthwise 1D conv on Blackwell sm_120." },
    /* Wave B1: MoE */
    { "router_topk",                    ARR(pRouter),             ARR(oRouter),             "Softmax + exact top-k MoE router on Blackwell sm_120." },
    { "router_sigmoid_topk",            ARR(pRouterSigmoid),      ARR(oRouterSigmoid),      "Sigmoid correction-bias MoE router on Blackwell sm_120." },
    { "router_scored_topk",             ARR(pRouterScored),       ARR(oRouterSigmoid),      "Scored (sigmoid/sqrtsoftplus/softmax) MoE router on Blackwell sm_120." },
    { "router_sigmoid_group_topk",      ARR(pRouterSigmoidGroup), ARR(oRouterSigmoid),      "Group-limited sigmoid MoE router on Blackwell sm_120." },
    { "moe_scatter",                    ARR(pScatter),            ARR(oScatter),            "Zero-scratch stable counting sort by expert on Blackwell sm_120." },
    { "router_topk_scatter",            ARR(pRouterTopkScatter),  ARR(oRouterTopkScatter),  "Fused router_topk + moe_scatter on Blackwell sm_120." },
    { "router_gemm_topk_scatter",       ARR(pRouterGemmScatter),  ARR(oRouterGemmScatter),  "Fused router GEMM + opt gate + topk + scatter on Blackwell sm_120." },
    { "moe_gather",                     ARR(pMoeGather),          ARR(oMoeGather),          "Deterministic ascending-slot MoE gather on Blackwell sm_120." },
    { "moe_gemm",                       ARR(pMoeGemm),            ARR(oMoeGemm),            "Grouped BF16/F16/F32 MoE expert GEMM on Blackwell sm_120." },
    { "moe_gemm_q",                     ARR(pMoeGemmQ),           ARR(oMoeGemmQ),           "Grouped quantized MoE GEMM (IQR-V4, i8a8, w4a8, fp8) on Blackwell sm_120." },
    { "moe_gemm_q_mod4",                ARR(pMoeGemmQMod4),       ARR(oMoeGemmQMod4),       "Grouped 4-class quantized MoE GEMM on Blackwell sm_120." },
    /* Wave B2A: Dense Quant/Bias/F32 GEMM, FP8 Quant, PLE, Vision, Tree/Dense Attn, MLA, QSA */
    { "gemm_nt_bias",                   ARR(pGemmBias),           ARR(oGemmBias),           "Dense GEMM with bias, activation, and residual epilogue on Blackwell sm_120." },
    { "gemm_nt_f32",                    ARR(pGemmNtF32),          ARR(oGemm),               "BF16 x (BF16/F32) -> F32 GEMM on Blackwell sm_120." },
    { "quant_act_fp8",                  ARR(pQuantFp8),           ARR(oQuantFp8),           "Group-scaled FP8 E4M3 activation quantizer on Blackwell sm_120." },
    { "rmsnorm_quant_fp8",              ARR(pRmsQuantFp8),        ARR(oRmsQuantFp8),        "Fused residual-add + RMSNorm + FP8/I8 quantizer on Blackwell sm_120." },
    { "gated_quant_fp8",                ARR(pGatedQuantFp8),      ARR(oGatedQuantFp8),      "Fused gated activation + FP8/I8 quantizer on Blackwell sm_120." },
    { "gate_quant_fp8",                 ARR(pGateQuant),          ARR(oGateQuantFp8),       "Fused separate gate*x + FP8/I8 quantizer on Blackwell sm_120." },
    { "rmsnorm_quant_i8",               ARR(pRmsQuantI8),         ARR(oRmsQuantI8),         "Fused sandwich post-norm + residual + RMSNorm + per-row INT8 quantizer on Blackwell sm_120." },
    { "rmsnorm_quant_i8g",              ARR(pRmsQuantI8),         ARR(oRmsQuantI8),         "Fused sandwich post-norm + residual + RMSNorm + per-128 INT8 quantizer on Blackwell sm_120." },
    { "gelu_mul_quant_i8",              ARR(pMnD),                ARR(oGatedQuantFp8),      "Fused GeGLU + per-row INT8 quantizer on Blackwell sm_120." },
    { "gelu_mul_quant_i8g",             ARR(pMnD),                ARR(oGatedQuantFp8),      "Fused GeGLU + per-128 INT8 quantizer on Blackwell sm_120." },
    { "gemm_nt_q_gated",                ARR(pGemmNtQGated),       ARR(oGemmNtQGated),       "Fused FP8/MXFP4 gate_up GEMM + gated activation + FP8/I8 quantizer on Blackwell sm_120." },
    { "embed_lookup_q",                 ARR(pEmbedQ),             ARR(oEmbedQ),             "Scaled quantized embedding lookup on Blackwell sm_120." },
    { "ple_gate",                       ARR(pPleGate),            ARR(oPleGate),            "PLE grouped-norm signed-sqrt gated projection on Blackwell sm_120." },
    { "ple_conv",                       ARR(pPleConv),            ARR(oPleConv),            "PLE dilated causal depthwise 1D convolution on Blackwell sm_120." },
    { "ngram_ids",                      ARR(pNgramIds),           ARR(oNgramIds),           "PLE n-gram hash row index generator on Blackwell sm_120." },
    { "grid_embed",                     ARR(pGridEmbed),          ARR(oGridEmbed),          "Align-corners bilinear 2D position embedding on Blackwell sm_120." },
    { "grid_embed_hw",                  ARR(pGridEmbedCpe),       ARR(oGridEmbedCpe),       "Align-false HW bilinear 2D position embedding on Blackwell sm_120." },
    { "grid_embed_pad",                 ARR(pGridEmbed),          ARR(oGridEmbed),          "Zero-padded bilinear 2D position embedding on Blackwell sm_120." },
    { "pixtral_merge",                  ARR(pPixtralMerge),       ARR(oPixtralMerge),       "Channel-major spatial patch merger packing on Blackwell sm_120." },
    { "window_order",                   ARR(pWindowOrder),        ARR(oWindowOrder),        "Vision window-attention permutation and rotary coordinates on Blackwell sm_120." },
    { "table_add",                      ARR(pTableAdd),           ARR(oTableAdd),           "Broadcast row plus learned table rows (f32 sum rounded once) on Blackwell sm_120." },
    { "pool_rows",                      ARR(pPoolRows),           ARR(oUnary),              "Vision k-row mean pooler on Blackwell sm_120." },
    { "pool_cols",                      ARR(pPoolRows),           ARR(oUnary),              "Vision k-column mean pooler on Blackwell sm_120." },
    { "relu",                           ARR(pMnD),                ARR(oUnary),              "Elementwise ReLU on Blackwell sm_120." },
    { "situ_mul",                       ARR(pSituMul),            ARR(oGateUp),             "Softcapped SiTU gated product on Blackwell sm_120." },
    { "swiglu_step",                    ARR(pSwigluClamped),      ARR(oGateUp),             "Post-SiLU clamped SwiGLU on Blackwell sm_120." },
    { "iota",                           ARR(pIota),               ARR(oIota),               "Integer arithmetic sequence fill on Blackwell sm_120." },
    { "scatter_add_rows",               ARR(pMnD),                ARR(oScatterRows),        "Deterministic row scatter-add on Blackwell sm_120." },
    { "attn_paged_tree",                ARR(pAttnPaged),          ARR(oAttnPagedTree),      "Paged speculative tree FlashAttention + Split-KV on Blackwell sm_120." },
    { "attn_dense",                     ARR(pAttnDense),          ARR(oAttnDense),          "Varlen dense/ViT FlashAttention on Blackwell sm_120." },
    { "mla_project",                    ARR(pMlaProject),         ARR(oGemm),               "MLA absorb/expand per-head projection on Blackwell sm_120." },
    { "mla_attn",                       ARR(pMlaAttn),            ARR(oMlaAttn),            "MLA paged latent attention on Blackwell sm_120." },
    { "mla_attn_sparse",                ARR(pMlaAttnSparse),      ARR(oMlaAttnSparse),      "MLA sparse slot latent attention on Blackwell sm_120." },
    { "qsa_block_key",                  ARR(pQsaBlockKey),        ARR(oQsaBlockKey),        "QSA pooled-norm-RoPE block key generator on Blackwell sm_120." },
    { "qsa_score",                      ARR(pQsaScore),           ARR(oQsaScore),           "QSA ReLU block indexer scorer on Blackwell sm_120." },
    { "qsa_select",                     ARR(pQsaSelect),          ARR(oQsaSelect),          "QSA exact radix top-k page selector on Blackwell sm_120." },
    { "qsa_tail_store",                 ARR(pQsaTailStore),       ARR(oQsaTailStore),       "QSA rolling tail ring store on Blackwell sm_120." },
    { "qsa_work",                       ARR(pQsaWork),            ARR(oQsaWork),            "QSA completed-block work-list builder on Blackwell sm_120." },
    /* Wave B2B: DeepSeek-V4.1 Sparse-KV / Indexer / Engram, Sinks, Markov Greedy, Pair Argmax, Plane Embed */
    { "attn_paged_sink",                ARR(pAttnPaged),          ARR(oAttnPagedSink),      "Paged FlashAttention + Split-KV with per-head attention sinks on Blackwell sm_120." },
    { "dflash_markov_greedy",           ARR(pDflashMarkov),       ARR(oDflashMarkov),       "Full-vocabulary greedy Markov walk (BF16 base logits) on Blackwell sm_120." },
    { "dflash_markov_greedy_f32",       ARR(pDflashMarkov),       ARR(oDflashMarkov),       "Full-vocabulary greedy Markov walk (F32 base logits) on Blackwell sm_120." },
    { "pair_argmax",                    ARR(pPairArgmax),         ARR(oPairArgmax),         "Per-row top-1 over packed (int32 id, f32 val) pairs on Blackwell sm_120." },
    { "embed_lookup_planes",            ARR(pEmbedPlanes),        ARR(oEmbedPlanes),        "Affine-plane quantized embedding gather (i8/u8/i4/u4) on Blackwell sm_120." },
    { "quant_roundtrip",                ARR(pQuantRoundtrip),     ARR(oQuantRoundtrip),     "Block-scaled FP8/FP4 quantise-dequantise round trip on Blackwell sm_120." },
    { "softmax_pool",                   ARR(pSoftmaxPool),        ARR(oSoftmaxPool),        "Channel-wise softmax pooling of ratio rows on Blackwell sm_120." },
    { "attn_sparse_sink",               ARR(pAttnSparseSink),     ARR(oAttnSparseSink),     "Latent sparse attention with per-head sink over paged caches on Blackwell sm_120." },
    { "index_score",                    ARR(pIndexScore),         ARR(oIndexScore),         "Paged multi-head ReLU index scorer on Blackwell sm_120." },
    { "index_candidates",               ARR(pIndexCand),          ARR(oIndexCand),          "Two-level top-k level-1 block-max bitmask selector on Blackwell sm_120." },
    { "index_topk",                     ARR(pIndexTopk),          ARR(oIndexTopk),          "Two-level top-k level-2 ascending position selector on Blackwell sm_120." },
    { "entry_store",                    ARR(pEntryStore),         ARR(oEntryStore),         "Paged compressed/index entry store (bf16/E4M3) on Blackwell sm_120." },
    { "token_map",                      ARR(pTokenMap),           ARR(oTokenMap),           "Compressed-vocabulary token id remap table on Blackwell sm_120." },
    /* Multi-GPU collectives */
    { "all_reduce",                     ARR(pAllReduce),          ARR(oAllReduce),          "Direct P2P / host-mailbox multi-GPU exact all-reduce on Blackwell sm_120." },
    { "all_gather",                     ARR(pAllGather),          ARR(oAllGather),          "Direct P2P / host-mailbox multi-GPU all-gather (flat and row-interleaved) on Blackwell sm_120." },
    { "ar_rmsnorm",                     ARR(pArRmsNorm),          ARR(oArRmsNorm),          "Fused exact all-reduce + optional residual add + RMSNorm on Blackwell sm_120." },
    /* Runtime multi-LoRA */
    { "lora_shrink",                    ARR(pLoraShrink),         ARR(oLoraShrink),         "Per-row multi-adapter LoRA shrink (t = x @ lora_a[slot]^T) on Blackwell sm_120." },
    { "lora_expand",                    ARR(pLoraExpand),         ARR(oLoraExpand),         "Per-row multi-adapter LoRA expand (y += scale * t @ lora_b[slot]^T) on Blackwell sm_120." },
    { "lora_expand_mm",                 ARR(pLoraExpand),         ARR(oLoraExpand),         "SM120 Tensor-Core BF16-t multi-adapter LoRA expand on Blackwell sm_120." },
    /* Speculative maximal-coupling ops (Track C1) */
    { "mtp_couple_propose",             ARR(pSpecPropose),        ARR(oSpecPropose),        "Linear MTP coupled proposal (FP64 T1 softmax top-8) on Blackwell sm_120." },
    { "mtp_couple_verify",              ARR(pSpecVerify),         ARR(oSpecVerify),         "Maximal coupling / RRS / block verification on Blackwell sm_120." },
    { "dflash_couple_propose",          ARR(pSpecDflash),         ARR(oSpecDflash),         "DFlash2 coupled candidate lattice walk on Blackwell sm_120." },
    { "mtp_trav_verify",                ARR(pSpecVerify),         ARR(oSpecTrav),           "Traversal Verification (fixed-point integer masses, FP64 walk) on Blackwell sm_120." },
    /* NemoChonk / MistralLarge5 + SDSA + Pixtral Vision ops */
    { "sub_i32",                        ARR(pSubI32),             ARR(oSubI32),             "Device int32 vector minus device scalar on Blackwell sm_120." },
    { "add_rmsnorm",                    ARR(pAddRmsnorm),         ARR(oAddRmsnorm),         "Fused in-place residual add + RMSNorm over rounded sum on Blackwell sm_120." },
    { "relu2_clamped",                  ARR(pRelu2Clamped),       ARR(oUnary),              "Tanh-clamped squared ReLU on Blackwell sm_120." },
    { "relu2_clamped_quant_fp8",        ARR(pRelu2ClampedQfp8),   ARR(oRelu2ClampedQfp8),   "Fused relu2_clamped + per-group E4M3/ue8m0 activation quant on Blackwell sm_120." },
    { "relu2_clamped_had_quant_i8g",    ARR(pRelu2ClampedHad),    ARR(oRelu2ClampedHad),    "Fused relu2_clamped + FWHT-128 + per-group int8 quant on Blackwell sm_120." },
    { "wres_read",                      ARR(pWresRead),           ARR(oWresRead),           "NemoChonk wide-residual read port on Blackwell sm_120." },
    { "wres_write",                     ARR(pWresWrite),          ARR(oWresWrite),          "NemoChonk wide-residual write port with retention on Blackwell sm_120." },
    { "wres_read_had_quant_i8g",        ARR(pWresReadHad),        ARR(oWresReadHad),        "Fused wide-residual read + RMSNorm + FWHT-128 + int8 quant on Blackwell sm_120." },
    { "gdp_gate_norm_had_quant_i8g",    ARR(pGdpGateHad),         ARR(oGdpGateHad),         "Fused Mamba-2 SiLU gate + per-head RMSNorm + FWHT-128 + int8 on Blackwell sm_120." },
    { "gdp_update",                     ARR(pGdpUpdate),          ARR(oGdpUpdate),          "NemoChonk gated DeltaProduct recurrent update on Blackwell sm_120." },
    { "gdp_chunk",                      ARR(pGdpChunk),           ARR(oGdpChunk),           "NemoChonk gated DeltaProduct prefill recurrence on Blackwell sm_120." },
    { "dsa_quant",                      ARR(pDsaQuant),           ARR(oDsaQuant),           "Power-of-two E4M3 row quantization (no Hadamard) on Blackwell sm_120." },
    { "kv_store_fp8ds",                 ARR(pKvStoreFp8ds),       ARR(oKvStoreFp8ds),       "Paged 528-byte FP8 K|V cache store with per-128 pow2 scales on Blackwell sm_120." },
    { "dsa_index_store",                ARR(pDsaIndexStore),      ARR(oDsaIndexStore),      "Paged U8 indexer key+scale scatter (unfused FP8 & fused BF16 LN) on Blackwell sm_120." },
    { "dsa_token_score",                ARR(pDsaTokenScore),      ARR(oDsaTokenScore),      "Multi-head FP8 ReLU causal remote indexer scoring on Blackwell sm_120." },
    { "dsa_token_select",               ARR(pDsaTokenSelect),     ARR(oDsaTokenSelect),     "Deterministic radix top-k remote selection union local window on Blackwell sm_120." },
    { "mqa_attn_sparse",                ARR(pMqaAttnSparse),      ARR(oMqaAttnSparse),      "Sparse MQA over selected physical slots (bf16/fp8_ds + optional o_q) on Blackwell sm_120." },
    { "pixtral_rope",                   ARR(pPixtralRope),        ARR(oPixtralRope),        "Pixtral 2D axial rotary with BF16 product rounding on Blackwell sm_120." },
    { "embed_attn",                     ARR(pEmbedAttn),          ARR(oEmbedAttn),          "Whole noncausal segment vision attention with dtype-rounded scores on Blackwell sm_120." },
    { "gram_accum",                     ARR(pGramAccum),          ARR(oGramAccum),          "GPTQ calibration Gram matrix accumulation H += X^T X in FP32 on Blackwell sm_120." },
    { "rel_sinusoid",                   ARR(pRelSinusoid),        ARR(oRelSinusoid),        "Sinusoidal relative-position table (Gemma 4 audio) on Blackwell sm_120." },
    { "conv2d",                         ARR(pConv2d),             ARR(oConv2d),             "Segment-wise 2D convolution over (time, width) channels-innermost on Blackwell sm_120." },
    { "attn_local_rel",                 ARR(pAttnLocalRel),       ARR(oAttnLocalRel),       "Local attention with relative-position keys and softcap (Gemma 4 audio) on Blackwell sm_120." },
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
    { "from", RAD_C_IN, 0, "bf16,f16,f32,fp8_e4m3,i32" },
    { "to",   RAD_C_IN, 0, "bf16,f16,f32,fp8_e4m3,i32" },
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
static const RadConstraint cQkvNormRope[] = {
    { "head_dim",   RAD_C_GE,  2,   nullptr },
    { "head_dim",   RAD_C_LE,  512, nullptr },
    { "head_dim",   RAD_C_DIV, 2,   nullptr },
    { "dtype",      RAD_C_IN,  0,   "bf16,f16,f32" },
};
static const RadConstraint cQkvNormRopeKv[] = {
    { "head_dim",   RAD_C_GE,  2,   nullptr },
    { "head_dim",   RAD_C_LE,  512, nullptr },
    { "head_dim",   RAD_C_DIV, 2,   nullptr },
    { "block_size", RAD_C_GE,  1,   nullptr },
    { "dtype",      RAD_C_IN,  0,   "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0,   "bf16,f16,f32,fp8_e4m3,i8" },
};
#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY — DO NOT UPSTREAM: include asymmetric 6-bit K / 4-bit V rotated KV (i6-4r). */
#define BW_ROT_KV_DTYPES "i4r,i6r,i6-4r"
#else
#define BW_ROT_KV_DTYPES "i4r,i6r"
#endif

static const RadConstraint cQkvNormRopeKvRot[] = {
    { "head_dim",   RAD_C_IN,  0,   "32,64,128,256,512" },
    { "block_size", RAD_C_GE,  1,   nullptr },
    { "dtype",      RAD_C_IN,  0,   "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0,   BW_ROT_KV_DTYPES },
};
static const RadConstraint cQkNormRopeGate[] = {
    { "head_dim",   RAD_C_GE,  2,   nullptr },
    { "head_dim",   RAD_C_LE,  512, nullptr },
    { "head_dim",   RAD_C_DIV, 2,   nullptr },
    { "q_dtype",    RAD_C_IN,  0,   "bf16,f16,f32" },
};
static const RadConstraint cQkNormRopeGateKv[] = {
    { "head_dim",   RAD_C_GE,  2,   nullptr },
    { "head_dim",   RAD_C_LE,  512, nullptr },
    { "head_dim",   RAD_C_DIV, 2,   nullptr },
    { "q_dtype",    RAD_C_IN,  0,   "bf16,f16,f32" },
    { "block_size", RAD_C_GE,  1,   nullptr },
    { "kv_dtype",   RAD_C_IN,  0,   "bf16,f16,f32,fp8_e4m3,i8" },
};
static const RadConstraint cQkNormRopeGateKvRot[] = {
    { "head_dim",   RAD_C_IN,  0,   "32,64,128,256,512" },
    { "q_dtype",    RAD_C_IN,  0,   "bf16,f16,f32" },
    { "block_size", RAD_C_GE,  1,   nullptr },
    { "kv_dtype",   RAD_C_IN,  0,   BW_ROT_KV_DTYPES },
};
static const RadConstraint cQkNormRopeGateKvStreamed[] = {
    { "head_dim",   RAD_C_GE,  2,   nullptr },
    { "head_dim",   RAD_C_LE,  512, nullptr },
    { "head_dim",   RAD_C_DIV, 2,   nullptr },
    { "q_dtype",    RAD_C_IN,  0,   "bf16,f16,f32" },
    { "block_size", RAD_C_GE,  1,   nullptr },
    { "kv_dtype",   RAD_C_IN,  0,   "bf16,fp8_e4m3,i8" },
};
static const RadConstraint cQkNormRopeGateKvStreamedRot[] = {
    { "head_dim",   RAD_C_IN,  0,   "32,64,128,256,512" },
    { "q_dtype",    RAD_C_IN,  0,   "bf16,f16,f32" },
    { "block_size", RAD_C_GE,  1,   nullptr },
    { "kv_dtype",   RAD_C_IN,  0,   BW_ROT_KV_DTYPES },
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
static const RadConstraint cDflashTree[] = {
    { "dtype", RAD_C_IN, 0,   "bf16,f16,f32" },
    { "M",     RAD_C_GE, 1,   nullptr },
    { "steps", RAD_C_GE, 1,   nullptr },
    { "steps", RAD_C_LE, 255, nullptr },
    { "top_k", RAD_C_GE, 1,   nullptr },
    { "top_k", RAD_C_LE, 64,  nullptr },
    { "rank",  RAD_C_GE, 1,   nullptr },
    { "rank",  RAD_C_LE, 512, nullptr },
    { "nodes", RAD_C_GE, 1,   nullptr },
    { "nodes", RAD_C_LE, 64,  nullptr },
};
static const RadConstraint cDfly2InitBlock[] = {
    { "M",     RAD_C_GE, 1,  nullptr },
    { "block", RAD_C_GE, 1,  nullptr },
    { "block", RAD_C_LE, 64, nullptr },
    { "n",     RAD_C_GE, 1,  nullptr },
    { "dtype", RAD_C_IN, 0,  "bf16,f16,f32" },
};
static const RadConstraint cDfly2IntraMerge[] = {
    { "M",         RAD_C_GE, 1,    nullptr },
    { "block",     RAD_C_GE, 1,    nullptr },
    { "block",     RAD_C_LE, 64,   nullptr },
    { "n_head",    RAD_C_GE, 1,    nullptr },
    { "n_head_kv", RAD_C_GE, 1,    nullptr },
    { "head_dim",  RAD_C_GE, 1,    nullptr },
    { "head_dim",  RAD_C_LE, 2048, nullptr },
    { "dtype",     RAD_C_IN, 0,    "bf16,f16,f32" },
};
static const RadConstraint cDfly2BlockGated[] = {
    { "M",         RAD_C_GE, 1,    nullptr },
    { "slot",      RAD_C_GE, 0,    nullptr },
    { "max_slots", RAD_C_GE, 1,    nullptr },
    { "max_slots", RAD_C_LE, 64,   nullptr },
    { "n_head",    RAD_C_GE, 1,    nullptr },
    { "n_head_kv", RAD_C_GE, 1,    nullptr },
    { "head_dim",  RAD_C_GE, 1,    nullptr },
    { "head_dim",  RAD_C_LE, 2048, nullptr },
    { "dtype",     RAD_C_IN, 0,    "bf16,f16,f32" },
};
/* OMNI-ONLY — DO NOT UPSTREAM: Multilingual Vocab Guard v2 */
static const RadConstraint cSampleMguardGate[] = {
    { "M",        RAD_C_GE, 1,  nullptr },
    { "d_model",  RAD_C_GE, 1,  nullptr },
    { "n_groups", RAD_C_GE, 1,  nullptr },
    { "n_groups", RAD_C_LE, 64, nullptr },
};
static const RadConstraint cSampleMguardApply[] = {
    { "M",       RAD_C_GE, 1,    nullptr },
    { "n_vocab", RAD_C_GE, 1,    nullptr },
    { "n_cand",  RAD_C_GE, 1,    nullptr },
    { "n_cand",  RAD_C_LE, 4096, nullptr },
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
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "kv_dtype",   RAD_C_IN,  0, "bf16,f16,fp8_e4m3,i8" },
};
static const RadConstraint cKvStoreRot[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_IN,  0, "32,64,128,256,512" },
    { "kv_dtype",   RAD_C_IN,  0, BW_ROT_KV_DTYPES },
};
static const RadConstraint cKvStoreStreamed[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "kv_dtype",   RAD_C_IN,  0, "bf16,fp8_e4m3,i8" },
};
static const RadConstraint cKvStoreStreamedRot[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_IN,  0, "32,64,128,256,512" },
    { "kv_dtype",   RAD_C_IN,  0, BW_ROT_KV_DTYPES },
};
static const RadConstraint cKvResolve[] = {
    { "blocks",      RAD_C_GE, 1, nullptr },
    { "slots",       RAD_C_GE, 1, nullptr },
    { "sel_pitch",   RAD_C_GE, 1, nullptr },
    { "block_bytes", RAD_C_GE, 1, nullptr },
};
static const RadConstraint cAttnPagedClean[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_GE, 32,  nullptr },
    { "head_dim",   RAD_C_LE, 512, nullptr },
    { "gqa",        RAD_C_GE,  1, nullptr },
    { "gqa",        RAD_C_LE, 16, nullptr },
    { "q_dtype",    RAD_C_IN,  0, "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0, "bf16,f16,fp8_e4m3,i8" },
};
static const RadConstraint cAttnPagedRot[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_IN,  0, "32,64,128,256,512" },
    { "gqa",        RAD_C_GE,  1, nullptr },
    { "gqa",        RAD_C_LE, 16, nullptr },
    { "q_dtype",    RAD_C_IN,  0, "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0, BW_ROT_KV_DTYPES },
};
static const RadConstraint cAttnPagedAhead[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_GE, 32,  nullptr },
    { "head_dim",   RAD_C_LE, 512, nullptr },
    { "gqa",        RAD_C_GE,  1, nullptr },
    { "gqa",        RAD_C_LE, 16, nullptr },
    { "causal",     RAD_C_EQ,  0, nullptr },
    { "window",     RAD_C_GE,  1, nullptr },
    { "q_dtype",    RAD_C_IN,  0, "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0, "bf16,f16,fp8_e4m3,i8" },
};
static const RadConstraint cAttnPagedAheadRot[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_IN,  0, "32,64,128,256,512" },
    { "gqa",        RAD_C_GE,  1, nullptr },
    { "gqa",        RAD_C_LE, 16, nullptr },
    { "causal",     RAD_C_EQ,  0, nullptr },
    { "window",     RAD_C_GE,  1, nullptr },
    { "q_dtype",    RAD_C_IN,  0, "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0, BW_ROT_KV_DTYPES },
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
static const RadConstraint cSpecPropose[] = {
    { "M",          RAD_C_GE, 1, nullptr },
    { "max_rounds", RAD_C_LE, RAD_MTP_COUPLE_MAX_ROUNDS, nullptr },
};
static const RadConstraint cSpecVerify[] = {
    { "M",      RAD_C_GE, 1, nullptr },
    { "n_cand", RAD_C_GE, 1, nullptr },
};
static const RadConstraint cSpecDflash[] = {
    { "M",          RAD_C_GE,  1, nullptr },
    { "max_rounds", RAD_C_LE,  RAD_MTP_COUPLE_MAX_ROUNDS, nullptr },
    { "top_k",      RAD_C_LE,  RAD_DFLASH_COUPLE_MAX_K, nullptr },
    { "rank",       RAD_C_LE,  RAD_DFLASH_COUPLE_MAX_R, nullptr },
    { "rank",       RAD_C_DIV, RAD_DFLASH_EDGE_PARTS, nullptr },
};
static const RadConstraint cQkNormRope[] = {
    { "M",        RAD_C_GE, 1, nullptr },
    { "head_dim", RAD_C_GE, 2, nullptr },
};
static const RadConstraint cDs41RopeRows[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
    { "mode",  RAD_C_IN, 0, "neox,gptj" },
};
static const RadConstraint cHcRead[] = {
    { "dtype",   RAD_C_IN, 0,   "bf16,f16,f32" },
    { "hc",      RAD_C_LE, 16,  nullptr },
    { "lowrank", RAD_C_LE, 512, nullptr },
    { "mix",     RAD_C_IN, 0,   "bf16,f16,f32" },
};
static const RadConstraint cMtpEnter[] = {
    { "dtype", RAD_C_IN, 0,  "bf16,f16,f32" },
    { "hc",    RAD_C_GE, 2,  nullptr },
    { "hc",    RAD_C_LE, 16, nullptr },
    { "fc",    RAD_C_IN, 0,  "bf16,f16,f32" },
};
static const RadConstraint cMhc[] = {
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
    { "hc",    RAD_C_GE, 2, nullptr },
    { "hc",    RAD_C_LE, 8, nullptr },
};
static const RadConstraint cStreamGate[] = {
    { "dtype", RAD_C_IN, 0,  "bf16,f16,f32" },
    { "hc",    RAD_C_GE, 1,  nullptr },
    { "hc",    RAD_C_LE, 16, nullptr },
};
static const RadConstraint cGdnConvPrep[] = {
    { "chunk",      RAD_C_EQ, 64,  nullptr },
    { "head_k",     RAD_C_LE, 128, nullptr },
    { "conv_width", RAD_C_LE, 17,  nullptr },
};
static const RadConstraint cGdnChunk64[] = {
    { "chunk",  RAD_C_EQ, 64,  nullptr },
    { "head_k", RAD_C_LE, 128, nullptr },
};
static const RadConstraint cGdnChunkScan[] = {
    { "chunk",  RAD_C_EQ, 64,  nullptr },
    { "head_k", RAD_C_LE, 128, nullptr },
    { "head_v", RAD_C_LE, 128, nullptr },
};
static const RadConstraint cGdnRec[] = {
    { "head_k", RAD_C_LE, 128, nullptr },
    { "head_v", RAD_C_LE, 128, nullptr },
};
static const RadConstraint cGdnRecTree[] = {
    { "head_k", RAD_C_LE, 128, nullptr },
    { "head_v", RAD_C_LE, 128, nullptr },
    { "q_len",  RAD_C_LE, 32,  nullptr },
};
static const RadConstraint cGdnConvRec[] = {
    { "head_k",     RAD_C_LE, 128, nullptr },
    { "head_v",     RAD_C_LE, 128, nullptr },
    { "conv_width", RAD_C_LE, 17,  nullptr },
};
static const RadConstraint cGdnConvRecTree[] = {
    { "head_k",     RAD_C_LE, 128, nullptr },
    { "head_v",     RAD_C_LE, 128, nullptr },
    { "q_len",      RAD_C_LE, 32,  nullptr },
    { "conv_width", RAD_C_LE, 17,  nullptr },
};
static const RadConstraint cGdnConvUp[] = {
    { "q_len",      RAD_C_GE, 1,  nullptr },
    { "conv_width", RAD_C_LE, 17, nullptr },
};
static const RadConstraint cGdnGatedNorm[] = {
    { "act", RAD_C_IN, 0, "silu,sigmoid" },
};
static const RadConstraint cRouterSigmoid512[] = {
    { "dtype",    RAD_C_IN, 0,   "bf16,f16,f32" },
    { "n_expert", RAD_C_LE, 512, nullptr },
};
static const RadConstraint cRouterScored[] = {
    { "score",    RAD_C_IN, 0,   "sigmoid,sigmoid_logit,sqrtsoftplus,softmax" },
    { "dtype",    RAD_C_IN, 0,   "bf16,f16,f32" },
    { "n_expert", RAD_C_LE, 512, nullptr },
};
static const RadConstraint cMoeGemmIqr[] = {
    { "dtype", RAD_C_IN,  0,   "i8a8h" },
    { "group", RAD_C_EQ,  128, nullptr },
    { "N",     RAD_C_DIV, 16,  nullptr },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cMoeGemmI8[] = {
    { "dtype", RAD_C_IN,  0,   "i8a8,i8a8h" },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cMoeGemmW4[] = {
    { "dtype", RAD_C_IN,  0,   "w4a8" },
    { "group", RAD_C_EQ,  128, nullptr },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cMoeGemmFp8[] = {
    { "dtype", RAD_C_IN,  0,   "fp8a8,fp8a8f32" },
    { "K",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cMoeGemmMxFp4[] = {
    { "dtype", RAD_C_IN,  0,  "mxfp4a8" },
    { "K",     RAD_C_DIV, 32, nullptr },
};

/* Wave B2A constraints */
static const RadConstraint cGemmFp8A8[] = {
    { "dtype", RAD_C_IN, 0, "fp8a8,fp8a8f32" },
};
static const RadConstraint cGemmW4A8[] = {
    { "dtype", RAD_C_IN,  0,  "w4a8" },
    { "K",     RAD_C_DIV, 16, nullptr },
};
static const RadConstraint cGemmMxFp4A8[] = {
    { "dtype", RAD_C_IN,  0,  "mxfp4a8" },
    { "K",     RAD_C_DIV, 16, nullptr },
};
static const RadConstraint cGemmNtQGatedFp8[] = {
    { "dtype", RAD_C_IN,  0, "fp8a8" },
    { "act",   RAD_C_IN,  0, "silu,sigmoid" },
    { "N",     RAD_C_DIV, 2, nullptr },
};
static const RadConstraint cGemmNtQGatedMxFp4[] = {
    { "dtype", RAD_C_IN,  0,  "mxfp4a8" },
    { "act",   RAD_C_IN,  0,  "silu,sigmoid" },
    { "N",     RAD_C_DIV, 2,  nullptr },
    { "K",     RAD_C_DIV, 32, nullptr },
};
static const RadConstraint cBf16Only[] = {
    { "dtype", RAD_C_IN,  0, "bf16" },
};
static const RadConstraint cQuantI8Div16[] = {
    { "dtype", RAD_C_IN,  0,  "bf16" },
    { "n",     RAD_C_DIV, 16, nullptr },
};
static const RadConstraint cQuantI8Div128[] = {
    { "dtype", RAD_C_IN,  0,   "bf16" },
    { "n",     RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cGemmNtF32[] = {
    { "dtype", RAD_C_IN, 0, "bf16" },
};
static const RadConstraint cPleConv[] = {
    { "dtype",    RAD_C_IN, 0,  "bf16,f16,f32" },
    { "width",    RAD_C_LE, 65, nullptr },
    { "dilation", RAD_C_LE, 64, nullptr },
};
static const RadConstraint cNgramIds[] = {
    { "M",     RAD_C_GE, 1, nullptr },
    { "ngram", RAD_C_GE, 2, nullptr },
    { "ngram", RAD_C_LE, 8, nullptr },
};
static const RadConstraint cAttnPagedTree[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_GE, 32,  nullptr },
    { "head_dim",   RAD_C_LE, 512, nullptr },
    { "gqa",        RAD_C_GE,  1,  nullptr },
    { "gqa",        RAD_C_LE, 16,  nullptr },
    { "q_len",      RAD_C_LE, 64,  nullptr },
    { "causal",     RAD_C_EQ,  1,  nullptr },
    { "q_dtype",    RAD_C_IN,  0,  "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0,  "bf16,f16,fp8_e4m3,i8" },
};
static const RadConstraint cAttnPagedTreeRot[] = {
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "head_dim",   RAD_C_IN,  0,  "32,64,128,256,512" },
    { "gqa",        RAD_C_GE,  1,  nullptr },
    { "gqa",        RAD_C_LE, 16,  nullptr },
    { "q_len",      RAD_C_LE, 64,  nullptr },
    { "causal",     RAD_C_EQ,  1,  nullptr },
    { "q_dtype",    RAD_C_IN,  0,  "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN,  0,  BW_ROT_KV_DTYPES },
};
static const RadConstraint cAttnDense[] = {
    { "head_dim", RAD_C_GE, 1,   nullptr },
    { "head_dim", RAD_C_LE, 512, nullptr },
    { "dtype",    RAD_C_IN, 0,   "bf16,f16,f32" },
};
static const RadConstraint cMlaProject[] = {
    { "mode",  RAD_C_IN, 0, "absorb,expand" },
    { "dtype", RAD_C_IN, 0, "bf16" },
};
/* Note: glm5next omits "kv_dtype" when serving bf16 (matching libr4d/r4d_rows.cpp:cMlaAttn), so
 * cMlaAttn leaves kv_dtype optional while bw_shape_mla_attn & bw_rad_mla_attn fail closed on
 * rotated KV dtypes (RAD_E_UNSUPPORTED / RAD_E_DTYPE). cMlaAttnSparse callers always state
 * kv_dtype and are constrained directly here. */
static const RadConstraint cMlaAttn[] = {
    { "latent_dim", RAD_C_LE, 2048, nullptr },
    { "dtype",      RAD_C_IN, 0,    "bf16,f16,f32" },
};
/* bw_rad_mla_attn_sparse supports bf16/f16/f32/fp8_e4m3 only (no i8 or rotated KV). */
static const RadConstraint cMlaAttnSparse[] = {
    { "latent_dim", RAD_C_LE, 2048, nullptr },
    { "rope_dim",   RAD_C_LE, 512,  nullptr },
    { "dtype",      RAD_C_IN, 0,    "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN, 0,    "bf16,f16,f32,fp8_e4m3" },
};
static const RadConstraint cQsaBlockKey[] = {
    { "n",     RAD_C_LE, 256, nullptr },
    { "dtype", RAD_C_IN, 0,   "bf16,f16,f32" },
};
static const RadConstraint cKtqiDenseF16[] = {
    { "M",        RAD_C_GE,  1,   nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
    { "act",      RAD_C_IN,  0,   "f16" },
    { "K",        RAD_C_GE,  128, nullptr },
    { "K",        RAD_C_DIV, 128, nullptr },
    { "N",        RAD_C_GE,  128, nullptr },
    { "N",        RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cKtqiDenseA8[] = {
    { "M",        RAD_C_GE,  1,   nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
    { "act",      RAD_C_IN,  0,   "a8t a8g128 a8g256 a8g512 a8g1024" },
    { "K",        RAD_C_GE,  128, nullptr },
    { "K",        RAD_C_DIV, 128, nullptr },
    { "N",        RAD_C_GE,  128, nullptr },
    { "N",        RAD_C_DIV, 128, nullptr },
};
static const RadConstraint cKtqiActq[] = {
    { "M",      RAD_C_GE,  1,                  nullptr },
    { "K",      RAD_C_GE,  128,                nullptr },
    { "K",      RAD_C_DIV, 128,                nullptr },
    { "planes", RAD_C_GE,  1,                  nullptr },
    { "planes", RAD_C_LE,  KTQI_AQ_MAX_PLANES, nullptr },
};
static const RadConstraint cKtqiNtPrep[] = {
    { "M",      RAD_C_GE,  1,                    nullptr },
    { "K",      RAD_C_GE,  128,                  nullptr },
    { "K",      RAD_C_DIV, 128,                  nullptr },
    { "planes", RAD_C_GE,  1,                    nullptr },
    { "planes", RAD_C_LE,  KTQI_PREP_MAX_PLANES, nullptr },
};
static const RadConstraint cKtqiRerank[] = {
    { "M",        RAD_C_GE,  1,                 nullptr },
    { "R",        RAD_C_GE,  1,                 nullptr },
    { "R",        RAD_C_LE,  KTQI_RERANK_MAX_R, nullptr },
    { "codebook", RAD_C_IN,  0,                 "mad" },
    { "K",        RAD_C_GE,  128,               nullptr },
    { "K",        RAD_C_DIV, 128,               nullptr },
    { "N",        RAD_C_GE,  128,               nullptr },
    { "N",        RAD_C_DIV, 128,               nullptr },
};
static const RadConstraint cKtqiMoeGu[] = {
    { "M",        RAD_C_GE,  1,   nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
    { "a_rot",    RAD_C_EQ,  0,   nullptr },
    { "K",        RAD_C_GE,  128, nullptr },
    { "K",        RAD_C_DIV, 128, nullptr },
    { "N",        RAD_C_GE,  256, nullptr },
    { "N",        RAD_C_DIV, 256, nullptr },
    { "n_expert", RAD_C_GE,  1,   nullptr },
    { "top_k",    RAD_C_GE,  1,   nullptr },
};
static const RadConstraint cKtqiMoeDn[] = {
    { "M",        RAD_C_GE,  1,   nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
    { "K",        RAD_C_GE,  128, nullptr },
    { "K",        RAD_C_DIV, 128, nullptr },
    { "N",        RAD_C_GE,  128, nullptr },
    { "N",        RAD_C_DIV, 128, nullptr },
    { "n_expert", RAD_C_GE,  1,   nullptr },
    { "top_k",    RAD_C_GE,  1,   nullptr },
};
static const RadConstraint cKtqiMoeUp[] = {
    { "M",        RAD_C_GE,  1,   nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
    { "act",      RAD_C_IN,  0,   "relu2" },
    { "K",        RAD_C_GE,  128, nullptr },
    { "K",        RAD_C_DIV, 128, nullptr },
    { "N",        RAD_C_GE,  128, nullptr },
    { "N",        RAD_C_DIV, 128, nullptr },
    { "n_expert", RAD_C_GE,  1,   nullptr },
    { "top_k",    RAD_C_GE,  1,   nullptr },
};
static const RadConstraint cKtqiMoeGu4[] = {
    { "M",        RAD_C_GE,  1,   nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
    { "a_rot",    RAD_C_EQ,  0,   nullptr },
    { "K",        RAD_C_GE,  128, nullptr },
    { "K",        RAD_C_DIV, 128, nullptr },
    { "N",        RAD_C_GE,  256, nullptr },
    { "N",        RAD_C_DIV, 256, nullptr },
    { "N_1",      RAD_C_GE,  256, nullptr },
    { "N_1",      RAD_C_DIV, 256, nullptr },
    { "N_2",      RAD_C_GE,  256, nullptr },
    { "N_2",      RAD_C_DIV, 256, nullptr },
    { "N_3",      RAD_C_GE,  256, nullptr },
    { "N_3",      RAD_C_DIV, 256, nullptr },
    { "n_expert", RAD_C_GE,  1,   nullptr },
    { "top_k",    RAD_C_GE,  1,   nullptr },
};
static const RadConstraint cKtqiMoeDn4[] = {
    { "M",        RAD_C_GE,  1,   nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
    { "K",        RAD_C_GE,  128, nullptr },
    { "K",        RAD_C_DIV, 128, nullptr },
    { "K_1",      RAD_C_GE,  128, nullptr },
    { "K_1",      RAD_C_DIV, 128, nullptr },
    { "K_2",      RAD_C_GE,  128, nullptr },
    { "K_2",      RAD_C_DIV, 128, nullptr },
    { "K_3",      RAD_C_GE,  128, nullptr },
    { "K_3",      RAD_C_DIV, 128, nullptr },
    { "N",        RAD_C_GE,  128, nullptr },
    { "N",        RAD_C_DIV, 128, nullptr },
    { "n_expert", RAD_C_GE,  1,   nullptr },
    { "top_k",    RAD_C_GE,  1,   nullptr },
};
static const RadConstraint cEmbedKtqi[] = {
    { "n_embd",   RAD_C_GE,  128, nullptr },
    { "n_embd",   RAD_C_DIV, 128, nullptr },
    { "n_vocab",  RAD_C_GE,  128, nullptr },
    { "n_vocab",  RAD_C_DIV, 128, nullptr },
    { "codebook", RAD_C_IN,  0,   "mad" },
};
static const RadConstraint cEmbedTq[] = {
    { "n_embd",   RAD_C_GE,  128, nullptr },
    { "n_embd",   RAD_C_DIV, 128, nullptr },
    { "n_vocab",  RAD_C_GE,  1,   nullptr },
    { "bits",     RAD_C_GE,  1,   nullptr },
    { "bits",     RAD_C_LE,  8,   nullptr },
};

static const RadConstraint cLoraShrink[] = {
    { "R",     RAD_C_GE, 1,       nullptr },
    { "R",     RAD_C_LE, 65536,   nullptr },
    { "S",     RAD_C_GE, 1,       nullptr },
    { "S",     RAD_C_LE, 1048576, nullptr },
    { "dtype", RAD_C_IN, 0,       "bf16,f16,f32,fp8_e4m3,fp8_e5m2,i8" },
};
static const RadConstraint cLoraExpand[] = {
    { "R",     RAD_C_GE, 1,       nullptr },
    { "R",     RAD_C_LE, 65536,   nullptr },
    { "S",     RAD_C_GE, 1,       nullptr },
    { "S",     RAD_C_LE, 1048576, nullptr },
    { "dtype", RAD_C_IN, 0,       "bf16,f16,f32" },
};

/* Multi-GPU collective constraints (P2P = 1 vs pinned host-mailbox = 0). */
#define BW_AR_ONESHOT_CONSTRAINTS(name_, ws_, p2p_)                              \
    static const RadConstraint name_[] = {                                       \
        { "world_size", RAD_C_EQ, (ws_), nullptr },                              \
        { "exact",      RAD_C_EQ, 1,     nullptr },                              \
        { "dtype",      RAD_C_IN, 0,     "bf16,f16,fp16,f32,fp32" },             \
        { RAD_FACT_P2P, RAD_C_EQ, (p2p_), nullptr },                             \
    }

BW_AR_ONESHOT_CONSTRAINTS(cArExact2,     2, 1);
BW_AR_ONESHOT_CONSTRAINTS(cArExact3,     3, 1);
BW_AR_ONESHOT_CONSTRAINTS(cArExact4,     4, 1);
BW_AR_ONESHOT_CONSTRAINTS(cArExact8,     8, 1);
BW_AR_ONESHOT_CONSTRAINTS(cArExact2Host, 2, 0);
BW_AR_ONESHOT_CONSTRAINTS(cArExact3Host, 3, 0);
BW_AR_ONESHOT_CONSTRAINTS(cArExact4Host, 4, 0);
BW_AR_ONESHOT_CONSTRAINTS(cArExact8Host, 8, 0);

#define BW_AR_TWOSHOT_CONSTRAINTS(name_, ws_, p2p_)                                           \
    static const RadConstraint name_[] = {                                                    \
        { "world_size", RAD_C_EQ,  (ws_), nullptr },                                          \
        { "exact",      RAD_C_EQ,  1,     nullptr },                                          \
        { "dtype",      RAD_C_IN,  0,     "bf16,f16,fp16,f32,fp32" },                         \
        { "numel",      RAD_C_DIV, 64,    nullptr },                                          \
        { "numel",      RAD_C_GE,  bw_ar::kOneShotMaxElems + 1, nullptr },                    \
        { "numel",      RAD_C_LE,  bw_ar::kTwoShotMaxElems,     nullptr },                    \
        { RAD_FACT_P2P, RAD_C_EQ,  (p2p_), nullptr },                                         \
    }

BW_AR_TWOSHOT_CONSTRAINTS(cArTsExact4,     4, 1);
BW_AR_TWOSHOT_CONSTRAINTS(cArTsExact8,     8, 1);
BW_AR_TWOSHOT_CONSTRAINTS(cArTsExact4Host, 4, 0);
BW_AR_TWOSHOT_CONSTRAINTS(cArTsExact8Host, 8, 0);

#define BW_AR_RMSNORM_CONSTRAINTS(name_, ws_, p2p_)                              \
    static const RadConstraint name_[] = {                                       \
        { "n",          RAD_C_DIV, 8,     nullptr },                             \
        { "dtype",      RAD_C_IN,  0,     "bf16" },                              \
        { "world_size", RAD_C_EQ,  (ws_), nullptr },                             \
        { RAD_FACT_P2P, RAD_C_EQ,  (p2p_), nullptr },                            \
    }

BW_AR_RMSNORM_CONSTRAINTS(cArRms2,     2, 1);
BW_AR_RMSNORM_CONSTRAINTS(cArRms3,     3, 1);
BW_AR_RMSNORM_CONSTRAINTS(cArRms4,     4, 1);
BW_AR_RMSNORM_CONSTRAINTS(cArRms8,     8, 1);
BW_AR_RMSNORM_CONSTRAINTS(cArRms2Host, 2, 0);
BW_AR_RMSNORM_CONSTRAINTS(cArRms3Host, 3, 0);
BW_AR_RMSNORM_CONSTRAINTS(cArRms4Host, 4, 0);
BW_AR_RMSNORM_CONSTRAINTS(cArRms8Host, 8, 0);

#define BW_AR_GATHER_CONSTRAINTS(name_, ws_, p2p_)                                   \
    static const RadConstraint name_[] = {                                           \
        { "world_size", RAD_C_EQ, (ws_), nullptr },                                  \
        { "dtype",      RAD_C_IN, 0,     "bf16,f16,fp16,f32,fp32,i32,u32,i8,u8" },   \
        { RAD_FACT_P2P, RAD_C_EQ, (p2p_), nullptr },                                 \
    }

BW_AR_GATHER_CONSTRAINTS(cArGather2,     2, 1);
BW_AR_GATHER_CONSTRAINTS(cArGather3,     3, 1);
BW_AR_GATHER_CONSTRAINTS(cArGather4,     4, 1);
BW_AR_GATHER_CONSTRAINTS(cArGather8,     8, 1);
BW_AR_GATHER_CONSTRAINTS(cArGather2Host, 2, 0);
BW_AR_GATHER_CONSTRAINTS(cArGather3Host, 3, 0);
BW_AR_GATHER_CONSTRAINTS(cArGather4Host, 4, 0);
BW_AR_GATHER_CONSTRAINTS(cArGather8Host, 8, 0);

static const RadConstraint cPixtralMerge[] = {
    { "M",     RAD_C_GE, 1, nullptr },
    { "n",     RAD_C_GE, 1, nullptr },
    { "merge", RAD_C_GE, 1, nullptr },
    { "dtype", RAD_C_IN, 0, "bf16,f32" },
};
static const RadConstraint cWindowOrder[] = {
    { "M", RAD_C_GE, 1, nullptr },
};
static const RadConstraint cTableAdd[] = {
    { "M",     RAD_C_GE, 1, nullptr },
    { "n",     RAD_C_GE, 1, nullptr },
    { "L",     RAD_C_GE, 1, nullptr },
    { "dtype", RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cWres[] = {
    { "streams", RAD_C_GE, 1, nullptr },
    { "streams", RAD_C_LE, 8, nullptr },
    { "dtype",   RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cWresHad128[] = {
    { "streams", RAD_C_GE,  1,   nullptr },
    { "streams", RAD_C_LE,  8,   nullptr },
    { "group",   RAD_C_EQ,  128, nullptr },
    { "n",       RAD_C_DIV, 128, nullptr },
    { "dtype",   RAD_C_IN,  0,   "bf16,f16,f32" },
};
static const RadConstraint cWresHad256[] = {
    { "streams", RAD_C_GE,  1,   nullptr },
    { "streams", RAD_C_LE,  8,   nullptr },
    { "group",   RAD_C_EQ,  256, nullptr },
    { "n",       RAD_C_DIV, 256, nullptr },
    { "dtype",   RAD_C_IN,  0,   "bf16,f16,f32" },
};
static const RadConstraint cGdpUpdate[] = {
    { "heads",       RAD_C_GE, 1,   nullptr },
    { "head_k",      RAD_C_GE, 1,   nullptr },
    { "head_k",      RAD_C_LE, 128, nullptr },
    { "head_v",      RAD_C_GE, 1,   nullptr },
    { "head_v",      RAD_C_LE, 128, nullptr },
    { "householder", RAD_C_GE, 1,   nullptr },
    { "householder", RAD_C_LE, 4,   nullptr },
    { "mode",        RAD_C_IN, 0,   "verify,prefill" },
    { "dtype",       RAD_C_IN, 0,   "bf16,f16,f32" },
};
static const RadConstraint cGdpChunk[] = {
    { "heads",       RAD_C_GE, 1,   nullptr },
    { "head_k",      RAD_C_GE, 1,   nullptr },
    { "head_k",      RAD_C_LE, 128, nullptr },
    { "head_v",      RAD_C_GE, 1,   nullptr },
    { "head_v",      RAD_C_LE, 128, nullptr },
    { "householder", RAD_C_GE, 1,   nullptr },
    { "householder", RAD_C_LE, 4,   nullptr },
    { "dtype",       RAD_C_IN, 0,   "bf16,f16,f32" },
};
static const RadConstraint cDsaQuant[] = {
    { "n",     RAD_C_GE, 1,    nullptr },
    { "n",     RAD_C_LE, 4096, nullptr },
    { "dtype", RAD_C_IN, 0,    "bf16" },
};
static const RadConstraint cKvStoreFp8ds[] = {
    { "head_dim",   RAD_C_GE,  128, nullptr },
    { "head_dim",   RAD_C_DIV, 128, nullptr },
    { "block_size", RAD_C_GE,  1,   nullptr },
};
static const RadConstraint cDsaIndexStore[] = {
    { "n",          RAD_C_GE,  4, nullptr },
    { "n",          RAD_C_DIV, 4, nullptr },
    { "block_size", RAD_C_GE,  1, nullptr },
};
static const RadConstraint cSubI32[] = {
    { "M", RAD_C_GE, 1, nullptr },
};
static const RadConstraint cDsaTokenScore[] = {
    { "n",          RAD_C_GE,  4,  nullptr },
    { "n",          RAD_C_DIV, 4,  nullptr },
    { "heads",      RAD_C_GE,  1,  nullptr },
    { "heads",      RAD_C_LE,  64, nullptr },
    { "window",     RAD_C_GE,  0,  nullptr },
    { "block_size", RAD_C_GE,  1,  nullptr },
    { "seqs",       RAD_C_GE,  1,  nullptr },
    { "dtype",      RAD_C_IN,  0,  "fp8_e4m3" },
};
static const RadConstraint cDsaTokenSelect[] = {
    { "topk",       RAD_C_GE, 1, nullptr },
    { "window",     RAD_C_GE, 0, nullptr },
    { "block_size", RAD_C_GE, 1, nullptr },
    { "seqs",       RAD_C_GE, 1, nullptr },
};
static const RadConstraint cMqaAttnSparse[] = {
    { "heads",      RAD_C_GE, 1, nullptr },
    { "head_dim",   RAD_C_GE, 1, nullptr },
    { "block_size", RAD_C_GE, 1, nullptr },
    { "dtype",      RAD_C_IN, 0, "bf16,f16,f32" },
    { "kv_dtype",   RAD_C_IN, 0, "bf16,f16,f32,fp8_ds" },
};
static const RadConstraint cGramAccum[] = {
    { "n",     RAD_C_GE, 1, nullptr },
    { "dtype", RAD_C_IN, 0, "bf16,fp8a8,i8a8" },
};
static const RadConstraint cConv2d[] = {
    { "width",  RAD_C_GE, 1, nullptr },
    { "cin",    RAD_C_GE, 1, nullptr },
    { "cout",   RAD_C_GE, 1, nullptr },
    { "kh",     RAD_C_GE, 1, nullptr },
    { "kw",     RAD_C_GE, 1, nullptr },
    { "stride", RAD_C_GE, 1, nullptr },
    { "dtype",  RAD_C_IN, 0, "bf16,f16,f32" },
};
static const RadConstraint cAttnLocalRel[] = {
    { "head_dim", RAD_C_GE, 1,   nullptr },
    { "head_dim", RAD_C_LE, 512, nullptr },
    { "n_head",   RAD_C_GE, 1,   nullptr },
    { "left",     RAD_C_GE, 0,   nullptr },
    { "right",    RAD_C_EQ, 0,   nullptr },
    { "dtype",    RAD_C_IN, 0,   "bf16,f16,f32" },
};
static const RadConstraint cPixtralRope[] = {
    { "M",        RAD_C_GE,  1, nullptr },
    { "head_dim", RAD_C_GE,  4, nullptr },
    { "head_dim", RAD_C_DIV, 4, nullptr },
    { "n_head",   RAD_C_GE,  1, nullptr },
    { "dtype",    RAD_C_IN,  0, "bf16,f32" },
};
static const RadConstraint cEmbedAttn[] = {
    { "M",        RAD_C_GE, 1,    nullptr },
    { "head_dim", RAD_C_GE, 1,    nullptr },
    { "head_dim", RAD_C_LE, 2048, nullptr },
    { "gqa",      RAD_C_GE, 1,    nullptr },
    { "causal",   RAD_C_EQ, 0,    nullptr },
    { "dtype",    RAD_C_IN, 0,    "bf16,f32" },
};
#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream)): Gemma-4 PRO-KV constraints */
static const RadConstraint cGemma4ProkvUpdate[] = {
    { "head_dim", RAD_C_EQ, 512, nullptr },
    { "dtype",    RAD_C_IN, 0,   "bf16" },
    { "n_sink",   RAD_C_LE, 4,   nullptr },
};
static const RadConstraint cGemma4ProkvQnrStore[] = {
    { "head_dim",   RAD_C_EQ, 512, nullptr },
    { "dtype",      RAD_C_IN, 0,   "bf16" },
    { "v_from_k",   RAD_C_EQ, 1,   nullptr },
    { "block_size", RAD_C_GE, 1,   nullptr },
    { "kv_dtype",   RAD_C_IN, 0,   "bf16,i8,i4r,i6r,i6-4r" },
    { "n_sink",     RAD_C_LE, 4,   nullptr },
    { "rotary_dim", RAD_C_LE, 128, nullptr },
    { "ladder",     RAD_C_IN, 0,   "head" },
};
static const RadConstraint cAttnPagedProkv[] = {
    { "head_dim",   RAD_C_EQ, 512, nullptr },
    { "gqa",        RAD_C_IN, 0,   "1,2,4,8,16" },
    { "block_size", RAD_C_EQ, 16,  nullptr },
    { "q_dtype",    RAD_C_IN, 0,   "bf16" },
    { "kv_dtype",   RAD_C_IN, 0,   "bf16,i8,i4r,i6r,i6-4r" },
    { "n_sink",     RAD_C_LE, 4,   nullptr },
    { "rotary_dim", RAD_C_LE, 128, nullptr },
    { "ladder",     RAD_C_IN, 0,   "head" },
};
static const RadConstraint cAttnPagedProkvTree[] = {
    { "head_dim",   RAD_C_EQ, 512, nullptr },
    { "gqa",        RAD_C_IN, 0,   "1,2,4,8,16" },
    { "block_size", RAD_C_EQ, 16,  nullptr },
    { "causal",     RAD_C_EQ, 1,   nullptr },
    { "q_len",      RAD_C_LE, 64,  nullptr },
    { "q_dtype",    RAD_C_IN, 0,   "bf16" },
    { "kv_dtype",   RAD_C_IN, 0,   "bf16,i8,i4r,i6r,i6-4r" },
    { "n_sink",     RAD_C_LE, 4,   nullptr },
    { "rotary_dim", RAD_C_LE, 128, nullptr },
    { "ladder",     RAD_C_IN, 0,   "head" },
};
#endif

#define BW_ROW_AR_DT(name_, op_, fam_, doc_, dts_, prio_, c_, init_, fini_, fn_, sh_, fuse_) { \
    name_, op_, fam_, doc_, "any", (dts_),                                                     \
    RAD_DOMAIN_DEVICE, prio_,                                                                  \
    ARR(c_), nullptr, 0, nullptr,                                                              \
    init_, fini_, fn_, nullptr, nullptr, nullptr,                                              \
    sh_, nullptr, fuse_, 0                                                                     \
}

#define BW_ROW_AR(name_, op_, fam_, doc_, prio_, c_, init_, fini_, fn_, sh_, fuse_)            \
    BW_ROW_AR_DT(name_, op_, fam_, doc_, "bf16,f16,f32", prio_, c_, init_, fini_, fn_, sh_, fuse_)

#define BW_ROW_FULL(name_, op_, fam_, doc_, prio_, c_, init_, fn_, scratch_, lay_, relay_, sh_, unlay_, caps_) { \
    name_, op_, fam_, doc_, "any", "bf16,f16,f32",                                                                \
    RAD_DOMAIN_DEVICE, prio_,                                                                                     \
    ARR(c_), nullptr, 0, nullptr,                                                                                 \
    init_, (init_) ? bw_rad_gemm_fini : nullptr, fn_, scratch_, lay_, relay_,                                     \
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
    BW_ROW("bw_add",                    "add",                    "elem",   "sm_120 elementwise add",             BW_PRIO_ONLY,       cFillDt,         bw_rad_add,                   bw_shape_add,                   0),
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
    BW_ROW("bw_kv_store",               "kv_store",               "attn",   "sm_89/120 paged KV store",              BW_PRIO_ONLY,       cKvStore,        bw_rad_kv_store,               bw_shape_kv_store,               0),
    BW_ROW("bw_kv_store_rot",           "kv_store",               "attn",   "sm_89/120 Hadamard-rotated i4r/i6r KV store", BW_PRIO_ONLY, cKvStoreRot,     bw_rad_kv_store,               bw_shape_kv_store,               0),
    BW_ROW("bw_kv_store_streamed",      "kv_store_streamed",      "attn",   "sm_89/120 streamed paged KV store",     BW_PRIO_ONLY,       cKvStoreStreamed, bw_rad_kv_store_streamed,     bw_shape_kv_store_streamed,      0),
    BW_ROW("bw_kv_store_streamed_rot",  "kv_store_streamed",      "attn",   "sm_89/120 streamed i4r/i6r KV store",   BW_PRIO_ONLY,       cKvStoreStreamedRot, bw_rad_kv_store_streamed,  bw_shape_kv_store_streamed,      0),
    BW_ROW_EX("bw_kv_resolve",          "kv_resolve",             "attn",   "sm_89/120 sparse-KV residency & PCIe miss copy", BW_PRIO_ONLY, cKvResolve, nullptr, bw_rad_kv_resolve, bw_rad_kv_resolve_scratch, bw_shape_kv_resolve, 0),
    BW_ROW("bw_qkv_norm_rope",              "qkv_norm_rope",              "attn", "sm_120 fused QK norm+RoPE (sep Q/K/V)", BW_PRIO_ONLY, cQkvNormRope,      bw_rad_qkv_norm_rope,              bw_shape_qkv_norm_rope,              0),
    BW_ROW("bw_qkv_norm_rope_kv_store",     "qkv_norm_rope_kv_store",     "attn", "sm_120 fused QK norm+RoPE+KV store",    BW_PRIO_ONLY, cQkvNormRopeKv,    bw_rad_qkv_norm_rope_kv_store,     bw_shape_qkv_norm_rope_kv_store,     0),
    BW_ROW("bw_qkv_norm_rope_kv_store_rot", "qkv_norm_rope_kv_store",     "attn", "sm_120 fused QK norm+RoPE+i4r/i6r KV",  BW_PRIO_ONLY, cQkvNormRopeKvRot, bw_rad_qkv_norm_rope_kv_store,     bw_shape_qkv_norm_rope_kv_store,     0),
    BW_ROW("bw_qk_norm_rope_gate",          "qk_norm_rope_gate",          "attn", "sm_120 fused [q|gate] norm+table RoPE", BW_PRIO_ONLY, cQkNormRopeGate,   bw_rad_qk_norm_rope_gate,          bw_shape_qk_norm_rope_gate,          0),
    BW_ROW("bw_qk_norm_rope_gate_kv_store", "qk_norm_rope_gate_kv_store", "attn", "sm_120 fused [q|gate] norm+RoPE+KV",    BW_PRIO_ONLY, cQkNormRopeGateKv, bw_rad_qk_norm_rope_gate_kv_store, bw_shape_qk_norm_rope_gate_kv_store, 0),
    BW_ROW("bw_qk_norm_rope_gate_kv_store_rot", "qk_norm_rope_gate_kv_store", "attn", "sm_120 fused [q|gate] norm+RoPE+i4r/i6r KV", BW_PRIO_ONLY, cQkNormRopeGateKvRot, bw_rad_qk_norm_rope_gate_kv_store, bw_shape_qk_norm_rope_gate_kv_store, 0),
    BW_ROW("bw_qk_norm_rope_gate_kv_store_streamed",     "qk_norm_rope_gate_kv_store_streamed", "attn", "sm_89/120 fused [q|gate] norm+RoPE+streamed KV",         BW_PRIO_ONLY, cQkNormRopeGateKvStreamed,    bw_rad_qk_norm_rope_gate_kv_store_streamed, bw_shape_qk_norm_rope_gate_kv_store_streamed, 0),
    BW_ROW("bw_qk_norm_rope_gate_kv_store_streamed_rot", "qk_norm_rope_gate_kv_store_streamed", "attn", "sm_89/120 fused [q|gate] norm+RoPE+streamed i4r/i6r KV", BW_PRIO_ONLY, cQkNormRopeGateKvStreamedRot, bw_rad_qk_norm_rope_gate_kv_store_streamed, bw_shape_qk_norm_rope_gate_kv_store_streamed, 0),
    BW_ROW_EX("bw_attn_paged",          "attn_paged",             "attn",   "sm_120 paged FlashAttention + Split-KV", BW_PRIO_ATTN_PAGED, cAttnPagedClean, nullptr, bw_rad_attn_paged, bw_rad_attn_paged_scratch, bw_shape_attn_paged, 0),
    BW_ROW_EX("bw_attn_paged_rot",      "attn_paged",             "attn",   "sm_120 Hadamard-rotated i4r/i6r paged FA2 + Split-KV", BW_PRIO_ATTN_PAGED, cAttnPagedRot, nullptr, bw_rad_attn_paged, bw_rad_attn_paged_scratch, bw_shape_attn_paged, 0),
    BW_ROW_EX("bw_attn_paged_lse",      "attn_paged_lse",         "attn",   "sm_120 paged FlashAttention + LSE",      BW_PRIO_ATTN_PAGED, cAttnPagedClean, nullptr, bw_rad_attn_paged_lse, bw_rad_attn_paged_scratch, bw_shape_attn_paged_lse, 0),
    BW_ROW_EX("bw_attn_paged_lse_rot",  "attn_paged_lse",         "attn",   "sm_120 i4r/i6r paged FA2 + LSE",         BW_PRIO_ATTN_PAGED, cAttnPagedRot,   nullptr, bw_rad_attn_paged_lse, bw_rad_attn_paged_scratch, bw_shape_attn_paged_lse, 0),
    BW_ROW_EX("bw_attn_paged_qrow",     "attn_paged_qrow",        "attn",   "sm_120 paged FA2 (strided Q pitch)",     BW_PRIO_ATTN_PAGED, cAttnPagedClean, nullptr, bw_rad_attn_paged, bw_rad_attn_paged_scratch, nullptr, 0),
    BW_ROW_EX("bw_attn_paged_qrow_rot", "attn_paged_qrow",        "attn",   "sm_120 i4r/i6r paged FA2 (strided Q)",   BW_PRIO_ATTN_PAGED, cAttnPagedRot,   nullptr, bw_rad_attn_paged, bw_rad_attn_paged_scratch, nullptr, 0),
    BW_ROW_EX("bw_attn_paged_qrow_tree",     "attn_paged_qrow_tree", "attn", "sm_120 paged tree FA2 (strided Q)",     BW_PRIO_ATTN_PAGED, cAttnPagedTree,    nullptr, bw_rad_attn_paged_tree, bw_rad_attn_paged_scratch, nullptr, 0),
    BW_ROW_EX("bw_attn_paged_qrow_tree_rot", "attn_paged_qrow_tree", "attn", "sm_120 i4r/i6r tree FA2 (strided Q)",   BW_PRIO_ATTN_PAGED, cAttnPagedTreeRot, nullptr, bw_rad_attn_paged_tree, bw_rad_attn_paged_scratch, nullptr, 0),
    BW_ROW_EX("bw_attn_paged_ahead",         "attn_paged_ahead",     "attn", "sm_120 non-causal behind-window FA2",   BW_PRIO_ATTN_PAGED, cAttnPagedAhead,    nullptr, bw_rad_attn_paged_ahead, bw_rad_attn_paged_scratch, nullptr, 0),
    BW_ROW_EX("bw_attn_paged_ahead_rot",     "attn_paged_ahead",     "attn", "sm_120 i4r/i6r behind-window FA2",      BW_PRIO_ATTN_PAGED, cAttnPagedAheadRot, nullptr, bw_rad_attn_paged_ahead, bw_rad_attn_paged_scratch, nullptr, 0),
    BW_ROW_EX("bw_attn_paged_qrow_ahead",    "attn_paged_qrow_ahead","attn", "sm_120 behind-window FA2 (strided Q)",  BW_PRIO_ATTN_PAGED, cAttnPagedAhead,    nullptr, bw_rad_attn_paged_ahead, bw_rad_attn_paged_scratch, nullptr, 0),
    BW_ROW_EX("bw_attn_paged_qrow_ahead_rot","attn_paged_qrow_ahead","attn", "sm_120 i4r/i6r behind-window (strided Q)", BW_PRIO_ATTN_PAGED, cAttnPagedAheadRot, nullptr, bw_rad_attn_paged_ahead, bw_rad_attn_paged_scratch, nullptr, 0),

    /* Dense & quantized GEMMs */
    BW_ROW_EX("bw_gemm_nt",             "gemm_nt",                "gemm",   "sm_120 cuBLASLt dense GEMM",         BW_PRIO_GEMM_DENSE, cGemmDense,      bw_rad_gemm_init, bw_rad_gemm_nt,     bw_rad_gemm_scratch, bw_shape_gemm_nt,     0),
    BW_ROW_EX("bw_logits_gemm",         "logits_gemm",            "gemm",   "sm_120 cuBLASLt logits GEMM",        BW_PRIO_LOGITS,     cGemmDense,      bw_rad_gemm_init, bw_rad_logits_gemm, bw_rad_gemm_scratch, bw_shape_logits_gemm, 0),
    BW_ROW_FULL("bw_logits_gemm_i8",    "logits_gemm",            "gemm",   "sm_120 INT8 lm_row logits GEMM",     BW_PRIO_LOGITS_I8,  cLogitsI8,       nullptr, bw_rad_logits_gemm_i8, nullptr, bw_rad_layout_i8_logits, bw_rad_relayout_i8_logits, nullptr, bw_rad_unrelayout_i8_logits, 0),
    BW_ROW_FULL("bw_gemm_iqr",          "gemm_nt_q",              "gemm",   "sm_120 IQR-V4 TrellisMad GEMM",      BW_PRIO_GEMM_IQR,   cGemmIqr,        nullptr, bw_rad_gemm_iqr,       bw_rad_gemm_iqr_scratch, bw_rad_layout_iqr,       bw_rad_relayout_iqr,       nullptr, bw_rad_unrelayout_iqr,       0),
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
    BW_ROW("bw_dflash_tree",            "dflash_tree",            "draft",  "sm_120 DFlash2 best-first tree",     BW_PRIO_ONLY,       cDflashTree,     bw_rad_dflash_tree,           bw_shape_dflash_tree,           0),
    BW_ROW("bw_dfly2_init_block",       "dfly2_init_block",       "draft",  "sm_120 DFly2-KV draft block init",   BW_PRIO_ONLY,       cDfly2InitBlock, bw_rad_dfly2_init_block,      bw_shape_dfly2_init_block,      0),
    BW_ROW("bw_dfly2_intra_merge",      "dfly2_intra_merge",      "draft",  "sm_120 DFly2-KV intra-block merge",  BW_PRIO_ONLY,       cDfly2IntraMerge,bw_rad_dfly2_intra_merge,     bw_shape_dfly2_intra_merge,     0),
    BW_ROW("bw_dfly2_block_gated_attn", "dfly2_block_gated_attn", "draft",  "sm_120 DFly2-KV block gated attn",   BW_PRIO_ONLY,       cDfly2BlockGated,bw_rad_dfly2_block_gated_attn,bw_shape_dfly2_block_gated_attn,0),
    BW_ROW_EX("bw_row_topk",            "row_topk",               "select", "sm_120 exact per-row top-R",         BW_PRIO_ONLY,       cRowTopk,        nullptr, bw_rad_row_topk, bw_rad_row_topk_scratch, bw_shape_row_topk, 0),
    BW_ROW("bw_row_topk_merge",         "row_topk_merge",         "select", "sm_120 multi-rank top-R merge",      BW_PRIO_ONLY,       cRowTopkMerge,   bw_rad_row_topk_merge,        bw_shape_row_topk_merge,        0),
    BW_ROW_FULL("bw_logit_rerank_i8",   "logit_rerank",           "select", "sm_120 INT8 head candidate rerank",  BW_PRIO_RERANK_I8,  cLogitRerankI8,  nullptr, bw_rad_logit_rerank_i8, nullptr, bw_rad_layout_i8_logits, bw_rad_relayout_i8_logits, nullptr, bw_rad_unrelayout_i8_logits, 0),
    BW_ROW("bw_logit_rerank_bf16",      "logit_rerank",           "select", "sm_120 BF16 head candidate rerank",  BW_PRIO_ONLY,       cLogitRerank,    bw_rad_logit_rerank_bf16,     nullptr,                        0),

    /* Complete sampler chain (0 device holes at engine bringup) */
    BW_ROW("bw_sample_penalties",       "sample_penalties",       "sample", "sm_120 rep/freq/pres penalties",     BW_PRIO_ONLY,       cNone,           bw_rad_sample_penalties,      bw_shape_sample_penalties,      0),
    BW_ROW("bw_sample_dry",             "sample_dry",             "sample", "sm_120 DRY repetition penalty",      BW_PRIO_ONLY,       cNone,           bw_rad_sample_dry,            bw_shape_sample_dry,            0),
    BW_ROW("bw_sample_ngram_ban",       "sample_ngram_ban",       "sample", "sm_120 windowed n-gram ban",         BW_PRIO_ONLY,       cNone,           bw_rad_sample_ngram_ban,      bw_shape_sample_ngram_ban,      0),
    BW_ROW("bw_sample_temp",            "sample_temp",            "sample", "sm_120 temperature scaling",         BW_PRIO_ONLY,       cNone,           bw_rad_sample_temp,           bw_shape_sample_temp,           0),
    BW_ROW("bw_sample_mask",            "sample_mask",            "sample", "sm_120 grammar bitmask",             BW_PRIO_ONLY,       cNone,           bw_rad_sample_mask,           bw_shape_sample_mask,           0),
    BW_ROW("bw_sample_logit_bias",      "sample_logit_bias",      "sample", "sm_120 sparse additive logit bias",  BW_PRIO_ONLY,       cNone,           bw_rad_sample_logit_bias,     bw_shape_sample_logit_bias,     0),
    BW_ROW("bw_sample_topk",            "sample_topk",            "sample", "sm_120 top-k sampler",               BW_PRIO_ONLY,       cNone,           bw_rad_sample_topk,           bw_shape_sample_topk,           0),
    BW_ROW("bw_sample_topp",            "sample_topp",            "sample", "sm_120 top-p narrowing",             BW_PRIO_ONLY,       cNone,           bw_rad_sample_topp,           bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_minp",            "sample_minp",            "sample", "sm_120 min-p narrowing",             BW_PRIO_ONLY,       cNone,           bw_rad_sample_minp,           bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_typical",         "sample_typical",         "sample", "sm_120 locally typical narrowing",   BW_PRIO_ONLY,       cNone,           bw_rad_sample_typical,        bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_xtc",             "sample_xtc",             "sample", "sm_120 XTC narrowing",               BW_PRIO_ONLY,       cNone,           bw_rad_sample_xtc,            bw_shape_sample_narrow,         0),
    BW_ROW("bw_sample_pick",            "sample_pick",            "sample", "sm_120 seeded inverse-CDF",          BW_PRIO_ONLY,       cNone,           bw_rad_sample_pick,           bw_shape_sample_pick,           0),
    BW_ROW("bw_sample_reject",          "sample_reject",          "sample", "sm_120 exact rejection sampling",    BW_PRIO_ONLY,       cNone,           bw_rad_sample_reject,         bw_shape_sample_reject,         0),
    BW_ROW("bw_sample_argmax",          "sample_argmax",          "sample", "sm_120 greedy argmax",               BW_PRIO_ONLY,       cNone,           bw_rad_sample_argmax,         bw_shape_sample_argmax,         0),
    BW_ROW("bw_sample_logprobs",        "sample_logprobs",        "sample", "sm_120 logprobs summary",            BW_PRIO_ONLY,       cNone,           bw_rad_sample_logprobs,       bw_shape_sample_logprobs,       0),
    /* OMNI-ONLY — DO NOT UPSTREAM: Multilingual Vocab Guard v2 */
    BW_ROW("bw_sample_mguard_gate",     "sample_mguard_gate",     "sample", "sm_120 multilingual vocab guard stage 1", BW_PRIO_ONLY,  cSampleMguardGate,  bw_rad_sample_mguard_gate,  nullptr,                        0),
    BW_ROW("bw_sample_mguard_apply",    "sample_mguard_apply",    "sample", "sm_120 multilingual vocab guard stage 2", BW_PRIO_ONLY,  cSampleMguardApply, bw_rad_sample_mguard_apply, nullptr,                        0),

    /* HATS / CAST v3+ */
    BW_ROW("bw_hc_project",             "hc_project",             "norm",   "sm_120 HATS/cvec projection",        BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_project,            bw_shape_hc_project,            RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD),
    BW_ROW("bw_hc_cast_route",          "hc_cast_route",          "norm",   "sm_120 CAST v3+ router",             BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_cast_route,         bw_shape_hc_cast_route,         0),
    BW_ROW("bw_hc_cast_add",            "hc_cast_add",            "norm",   "sm_120 CAST v3+ steering",           BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_cast_add,           bw_shape_hc_cast_add,           0),
    BW_ROW("bw_hc_token_gate_eval",     "hc_token_gate_eval",     "norm",   "sm_120 CAST v3+ token gates",        BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_token_gate_eval,    bw_shape_hc_token_gate_eval,    0),

    /* Wave B1: Elem / Norm / RoPE */
    BW_ROW("bw_rmsnorm_p",              "rmsnorm_p",              "norm",   "sm_120 weightless RMSNorm",          BW_PRIO_ONLY,       cFloatDt,        bw_rad_rmsnorm_p,             bw_shape_unary,                 0),
    BW_ROW("bw_scale",                  "scale",                  "elem",   "sm_120 scalar scale",                BW_PRIO_ONLY,       cFloatDt,        bw_rad_scale,                 bw_shape_scale,                 0),
    BW_ROW("bw_sigmoid",                "sigmoid",                "elem",   "sm_120 sigmoid",                     BW_PRIO_ONLY,       cFloatDt,        bw_rad_sigmoid,               bw_shape_unary,                 0),
    BW_ROW("bw_silu",                   "silu",                   "elem",   "sm_120 SiLU",                        BW_PRIO_ONLY,       cFloatDt,        bw_rad_silu,                  bw_shape_unary,                 0),
    BW_ROW("bw_gelu",                   "gelu",                   "elem",   "sm_120 exact erf GeLU",              BW_PRIO_ONLY,       cFloatDt,        bw_rad_gelu,                  bw_shape_unary,                 0),
    BW_ROW("bw_gelu_tanh",              "gelu_tanh",              "elem",   "sm_120 tanh GeLU",                   BW_PRIO_ONLY,       cFloatDt,        bw_rad_gelu_tanh,             bw_shape_unary,                 0),
    BW_ROW("bw_clamp",                  "clamp",                  "elem",   "sm_120 scalar clamp",                BW_PRIO_ONLY,       cFloatDt,        bw_rad_clamp,                 bw_shape_clamp,                 0),
    BW_ROW("bw_logit_softcap",          "logit_softcap",          "elem",   "sm_120 logit softcap",               BW_PRIO_ONLY,       cFloatDt,        bw_rad_logit_softcap,         bw_shape_unary,                 0),
    BW_ROW("bw_scatter_rows",           "scatter_rows",           "elem",   "sm_120 row scatter",                 BW_PRIO_ONLY,       cFloatDt,        bw_rad_scatter_rows,          bw_shape_scatter_rows,          0),
    BW_ROW("bw_rope_rows",              "rope_rows",              "attn",   "sm_120 row-form RoPE",               BW_PRIO_ONLY,       cRope,           bw_rad_rope,                  bw_shape_rope,                  0),
    BW_ROW("bw_ds41_rope_rows",         "ds41_rope_rows",         "attn",   "sm_120 table-driven row-form RoPE",  BW_PRIO_ONLY,       cDs41RopeRows,   bw_rad_ds41_rope_rows,        bw_shape_ds41_rope_rows,        0),
    BW_ROW("bw_rope_table",             "rope_table",             "attn",   "sm_120 position RoPE table",         BW_PRIO_ONLY,       cFloatDt,        bw_rad_rope_table,            bw_shape_rope_table,            0),
    BW_ROW("bw_qk_norm_rope",           "qk_norm_rope",           "attn",   "sm_120 QK norm + RoPE",              BW_PRIO_ONLY,       cQkNormRope,     bw_rad_qk_norm_rope,          bw_shape_qk_norm_rope,          0),

    /* Wave B1: HC=4 & mHC */
    BW_ROW("bw_hc_enter",               "hc_enter",               "norm",   "sm_120 HC stream entry",             BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_enter,              bw_shape_hc_enter,              0),
    BW_ROW_EX("bw_hc_read",             "hc_read",                "norm",   "sm_120 HC grouped-norm gated read",  BW_PRIO_ONLY,       cHcRead,         nullptr, bw_rad_hc_read, bw_rad_hc_read_scratch, bw_shape_hc_read, 0),
    BW_ROW("bw_hc_write",               "hc_write",               "norm",   "sm_120 HC gated stream write",       BW_PRIO_ONLY,       cFloatDt,        bw_rad_hc_write,              bw_shape_hc_write,              0),
    BW_ROW_EX("bw_mtp_enter",           "mtp_enter",              "norm",   "sm_120 MTP head entry",              BW_PRIO_ONLY,       cMtpEnter,       nullptr, bw_rad_mtp_enter, bw_rad_mtp_enter_scratch, bw_shape_mtp_enter, 0),
    BW_ROW("bw_mhc_pre",                "mhc_pre",                "norm",   "sm_120 mHC Sinkhorn pre",            BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_pre,               bw_shape_mhc_pre,               0),
    BW_ROW("bw_mhc_pre_partial",        "mhc_pre_partial",        "norm",   "sm_120 mHC pre partial",             BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_pre_partial,       bw_shape_mhc_pre_partial,       0),
    BW_ROW("bw_mhc_pre_finish",         "mhc_pre_finish",         "norm",   "sm_120 mHC pre finish",              BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_pre_finish,        bw_shape_mhc_pre_finish,        0),
    BW_ROW("bw_mhc_post",               "mhc_post",               "norm",   "sm_120 mHC post update",             BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_post,              bw_shape_mhc_post,              0),
    BW_ROW("bw_mhc_contract",           "mhc_contract",           "norm",   "sm_120 mHC stream mean",             BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_contract,          bw_shape_mhc_contract,          0),
    BW_ROW("bw_mhc_mix",                "mhc_mix",                "norm",   "sm_120 mHC Sinkhorn mix",            BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_mix,               bw_shape_mhc_mix,               0),
    BW_ROW("bw_mhc_collapse",           "mhc_collapse",           "norm",   "sm_120 mHC weighted collapse",       BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_collapse,          bw_shape_mhc_collapse,          0),
    BW_ROW("bw_mhc_head",               "mhc_head",               "norm",   "sm_120 mHC head contraction",        BW_PRIO_ONLY,       cMhc,            bw_rad_mhc_head,              bw_shape_mhc_head,              0),
    BW_ROW("bw_stream_gate_add",        "stream_gate_add",        "norm",   "sm_120 stream-gated residual add",   BW_PRIO_ONLY,       cStreamGate,     bw_rad_stream_gate_add,       bw_shape_stream_gate_add,       0),

    /* Wave B1: GDN / Linear-Attention / Conv1d */
    BW_ROW("bw_gdn_conv_prep",                  "gdn_conv_prep",                  "gdn",  "sm_120 GDN prefill conv+norm+gate",  BW_PRIO_ONLY, cGdnConvPrep,    bw_rad_gdn_conv_prep,                  bw_shape_gdn_conv_prep,        0),
    BW_ROW("bw_gdn_conv_update",                "gdn_conv_update",                "gdn",  "sm_120 GDN decode rolling conv",     BW_PRIO_ONLY, cGdnConvUp,      bw_rad_gdn_conv_update,                bw_shape_gdn_conv_update,      0),
    BW_ROW("bw_gdn_conv_update_tree",           "gdn_conv_update_tree",           "gdn",  "sm_120 GDN tree rolling conv",       BW_PRIO_ONLY, cGdnConvUp,      bw_rad_gdn_conv_update_tree,           bw_shape_gdn_conv_update_tree, 0),
    BW_ROW("bw_gdn_kkt_solve",                  "gdn_kkt_solve",                  "gdn",  "sm_120 GDN chunk KKT inverse",       BW_PRIO_ONLY, cGdnChunk64,     bw_rad_gdn_kkt_solve,                  bw_shape_gdn_kkt_solve,        0),
    BW_ROW("bw_gdn_chunk_scan",                 "gdn_chunk_scan",                 "gdn",  "sm_120 GDN chunked scan",            BW_PRIO_ONLY, cGdnChunkScan,   bw_rad_gdn_chunk_scan,                 bw_shape_gdn_chunk_scan,       0),
    BW_ROW("bw_gdn_recurrent_update",           "gdn_recurrent_update",           "gdn",  "sm_120 GDN decode recurrence",       BW_PRIO_ONLY, cGdnRec,         bw_rad_gdn_recurrent_update,           bw_shape_gdn_recurrent,        0),
    BW_ROW("bw_gdn_recurrent_update_tree",      "gdn_recurrent_update_tree",      "gdn",  "sm_120 GDN tree recurrence",         BW_PRIO_ONLY, cGdnRecTree,     bw_rad_gdn_recurrent_update_tree,      bw_shape_gdn_recurrent_tree,   0),
    BW_ROW("bw_gdn_conv_recurrent_update",      "gdn_conv_recurrent_update",      "gdn",  "sm_120 GDN fused conv+recurrence",   BW_PRIO_ONLY, cGdnConvRec,     bw_rad_gdn_conv_recurrent_update,      bw_shape_gdn_conv_rec,         0),
    BW_ROW("bw_gdn_conv_recurrent_update_tree", "gdn_conv_recurrent_update_tree", "gdn",  "sm_120 GDN fused tree conv+rec",     BW_PRIO_ONLY, cGdnConvRecTree, bw_rad_gdn_conv_recurrent_update_tree, bw_shape_gdn_conv_rec_tree,    0),
    BW_ROW("bw_gdn_gated_rmsnorm",              "gdn_gated_rmsnorm",              "gdn",  "sm_120 GDN gated RMSNorm",           BW_PRIO_ONLY, cGdnGatedNorm,   bw_rad_gdn_gated_rmsnorm,              bw_shape_gdn_gated_rmsnorm,    0),
#ifdef RAD_OMNI_ONLY
    BW_ROW("bw_recurrent_state_edit",           "recurrent_state_edit",           "gdn",  "OMNI-ONLY sm_89/sm_120 recurrent state edit", BW_PRIO_ONLY, cNone, bw_rad_recurrent_state_edit, bw_shape_recurrent_state_edit, 0),
#endif
    BW_ROW("bw_conv1d_dw",                      "conv1d_dw",                      "elem", "sm_120 causal depthwise 1D conv",    BW_PRIO_ONLY, cFloatDt,        bw_rad_conv1d_dw,                      bw_shape_conv1d_dw,            0),

    /* Wave B1: MoE */
    BW_ROW("bw_router_topk",                    "router_topk",                    "moe",  "sm_120 softmax top-k router",        BW_PRIO_ONLY,      cFloatDt,          bw_rad_router_topk,               bw_shape_router_topk,          0),
    BW_ROW("bw_router_sigmoid_topk",            "router_sigmoid_topk",            "moe",  "sm_120 sigmoid bias router",         BW_PRIO_ONLY,      cRouterSigmoid512, bw_rad_router_sigmoid_topk,       bw_shape_router_sigmoid,       0),
    BW_ROW("bw_router_scored_topk",             "router_scored_topk",             "moe",  "sm_120 scored bias router",          BW_PRIO_ONLY,      cRouterScored,     bw_rad_router_scored_topk,        bw_shape_router_sigmoid,       0),
    BW_ROW("bw_router_sigmoid_group_topk",      "router_sigmoid_group_topk",      "moe",  "sm_120 group-limited sigmoid router",BW_PRIO_ONLY,      cRouterSigmoid512, bw_rad_router_sigmoid_group_topk, bw_shape_router_sigmoid_group, 0),
    BW_ROW("bw_moe_scatter",                    "moe_scatter",                    "moe",  "sm_120 stable counting sort",        BW_PRIO_ONLY,      cNone,             bw_rad_moe_scatter,               bw_shape_moe_scatter,          0),
    BW_ROW("bw_router_topk_scatter",            "router_topk_scatter",            "moe",  "sm_120 fused router+scatter",        BW_PRIO_ONLY,      cFloatDt,          bw_rad_router_topk_scatter,       bw_shape_router_topk_scatter,  0),
    BW_ROW("bw_router_gemm_topk_scatter",       "router_gemm_topk_scatter",       "moe",  "sm_120 fused router GEMM+scatter",   BW_PRIO_ONLY,      cFloatDt,          bw_rad_router_gemm_topk_scatter,  bw_shape_router_gemm_scatter,  0),
    BW_ROW_EX("bw_moe_gather",                  "moe_gather",                     "moe",  "sm_120 ascending-slot MoE gather",   BW_PRIO_ONLY,      cFloatDt,          nullptr, bw_rad_moe_gather, bw_rad_moe_gather_scratch, bw_shape_moe_gather, 0),
    BW_ROW("bw_moe_gemm",                       "moe_gemm",                       "moe",  "sm_120 grouped BF16/F16/F32 MoE",    BW_PRIO_ONLY,      cFloatDt,          bw_rad_moe_gemm,                  bw_shape_moe_gemm,             0),
    BW_ROW_FULL("bw_moe_gemm_iqr",              "moe_gemm_q",                     "moe",  "sm_120 IQR-V4 grouped MoE GEMM",     BW_PRIO_GEMM_IQR,  cMoeGemmIqr,       nullptr, bw_rad_moe_gemm_iqr,      nullptr, bw_rad_layout_moe_iqr,      bw_rad_relayout_moe_iqr,      nullptr,                  bw_rad_unrelayout_moe_iqr,      0),
    BW_ROW_FULL("bw_moe_gemm_iqr_mod4",         "moe_gemm_q_mod4",                "moe",  "sm_120 IQR-V4 4-class MoE GEMM",     BW_PRIO_GEMM_IQR,  cMoeGemmIqr,       nullptr, bw_rad_moe_gemm_iqr_mod4, nullptr, bw_rad_layout_moe_iqr_mod4, bw_rad_relayout_moe_iqr_mod4, nullptr,                  bw_rad_unrelayout_moe_iqr_mod4, 0),
    BW_ROW_FULL("bw_moe_gemm_i8a8",             "moe_gemm_q",                     "moe",  "sm_120 INT8/IQ8R grouped MoE GEMM",  BW_PRIO_GEMM_I8,   cMoeGemmI8,    nullptr, bw_rad_moe_gemm_i8a8,     nullptr, bw_rad_layout_moe_i8,       bw_rad_relayout_moe_i8,       bw_shape_moe_gemm_q,      bw_rad_unrelayout_moe_i8,       0),
    BW_ROW_FULL("bw_moe_gemm_i8a8_mod4",        "moe_gemm_q_mod4",                "moe",  "sm_120 INT8/IQ8R 4-class MoE GEMM",  BW_PRIO_GEMM_I8,   cMoeGemmI8,    nullptr, bw_rad_moe_gemm_i8a8_mod4,nullptr, bw_rad_layout_moe_i8_mod4,  bw_rad_relayout_moe_i8_mod4,  bw_shape_moe_gemm_q_mod4, bw_rad_unrelayout_moe_i8_mod4,  0),
    BW_ROW("bw_moe_gemm_w4a8",                  "moe_gemm_q",                     "moe",  "sm_120 INT4-A8 grouped MoE GEMM",    BW_PRIO_GEMM_QUANT,cMoeGemmW4,    bw_rad_moe_gemm_w4a8,             bw_shape_moe_gemm_q,           0),
    BW_ROW("bw_moe_gemm_fp8",                   "moe_gemm_q",                     "moe",  "sm_120 FP8 grouped MoE GEMM",        BW_PRIO_GEMM_QUANT,cMoeGemmFp8,   bw_rad_moe_gemm_fp8,              bw_shape_moe_gemm_q,           0),
    BW_ROW("bw_moe_gemm_fp8_mod4",              "moe_gemm_q_mod4",                "moe",  "sm_120 FP8 4-class MoE GEMM",        BW_PRIO_GEMM_QUANT,cMoeGemmFp8,   bw_rad_moe_gemm_fp8_mod4,         bw_shape_moe_gemm_q_mod4,      0),
    BW_ROW("bw_moe_gemm_mxfp4a8",               "moe_gemm_q",                     "moe",  "sm_120 MXFP4 grouped MoE GEMM",      BW_PRIO_GEMM_QUANT,cMoeGemmMxFp4, bw_rad_moe_gemm_mxfp4a8,          bw_shape_moe_gemm_q,           0),
    BW_ROW("bw_moe_gemm_mxfp4a8_mod4",          "moe_gemm_q_mod4",                "moe",  "sm_120 MXFP4 4-class MoE GEMM",      BW_PRIO_GEMM_QUANT,cMoeGemmMxFp4, bw_rad_moe_gemm_mxfp4a8_mod4,     bw_shape_moe_gemm_q_mod4,      0),

    /* Wave B2A: Dense Quantized GEMMs & Linear */
    BW_ROW("bw_gemm_fp8a8",                     "gemm_nt_q",                      "gemm", "sm_120 dense FP8A8 block-scaled GEMM",  BW_PRIO_GEMM_QUANT, cGemmFp8A8,    bw_rad_gemm_fp8a8,                nullptr,                       0),
    BW_ROW("bw_gemm_w4a8",                      "gemm_nt_q",                      "gemm", "sm_120 dense W4A8 dp4a GEMM",           BW_PRIO_GEMM_QUANT, cGemmW4A8,     bw_rad_gemm_w4a8,                 nullptr,                       0),
    BW_ROW("bw_gemm_mxfp4a8",                   "gemm_nt_q",                      "gemm", "sm_120 dense MXFP4A8 E8M0 GEMM",        BW_PRIO_GEMM_QUANT, cGemmMxFp4A8,  bw_rad_gemm_mxfp4a8,              nullptr,                       0),
    BW_ROW_EX("bw_gemm_nt_bias",                "gemm_nt_bias",                   "gemm", "sm_120 cuBLASLt GEMM + bias/act/res",   BW_PRIO_GEMM_DENSE, cGemmDense,    bw_rad_gemm_init, bw_rad_gemm_nt_bias, bw_rad_gemm_scratch, bw_shape_gemm_nt_bias, 0),
    BW_ROW_EX("bw_gemm_nt_f32",                 "gemm_nt_f32",                    "gemm", "sm_120 BF16x(BF16/F32)->F32 GEMM",      BW_PRIO_GEMM_DENSE, cGemmNtF32,    bw_rad_gemm_init, bw_rad_gemm_nt_f32,  bw_rad_gemm_scratch, bw_shape_gemm_nt_f32,  0),

    /* Wave B2A: FP8 Activation Quantizers & Scaled Embedding */
    BW_ROW("bw_quant_act_fp8",                  "quant_act_fp8",                  "quant","sm_120 group-scaled FP8 quantizer",     BW_PRIO_ONLY,       cFloatDt,           bw_rad_quant_act_fp8,             bw_shape_quant_act_fp8,        0),
    BW_ROW("bw_rmsnorm_quant_fp8",              "rmsnorm_quant_fp8",              "quant","sm_120 fused RMSNorm + FP8 quant",      BW_PRIO_ONLY,       cFloatDt,           bw_rad_rmsnorm_quant_fp8,         bw_shape_rmsnorm_quant_fp8,    0),
    BW_ROW("bw_gated_quant_fp8",                "gated_quant_fp8",                "quant","sm_120 fused gated + FP8 quant",        BW_PRIO_ONLY,       cFloatDt,           bw_rad_gated_quant_fp8,           bw_shape_gated_quant_fp8,      0),
    BW_ROW("bw_gate_quant_fp8",                 "gate_quant_fp8",                 "quant","sm_120 fused gate*x + FP8 quant",       BW_PRIO_ONLY,       cBf16Only,          bw_rad_gate_quant_fp8,            bw_shape_gate_quant_fp8,       0),
    BW_ROW("bw_rmsnorm_quant_i8",               "rmsnorm_quant_i8",               "quant","sm_120 fused RMSNorm + per-row INT8",   BW_PRIO_ONLY,       cQuantI8Div16,      bw_rad_rmsnorm_quant_i8,          bw_shape_rmsnorm_quant_i8,     0),
    BW_ROW("bw_rmsnorm_quant_i8g",              "rmsnorm_quant_i8g",              "quant","sm_120 fused RMSNorm + per-128 INT8",   BW_PRIO_ONLY,       cQuantI8Div128,     bw_rad_rmsnorm_quant_i8g,         bw_shape_rmsnorm_quant_i8g,    0),
    BW_ROW("bw_gelu_mul_quant_i8",              "gelu_mul_quant_i8",              "quant","sm_120 fused GeGLU + per-row INT8",     BW_PRIO_ONLY,       cQuantI8Div16,      bw_rad_gelu_mul_quant_i8,         bw_shape_gelu_mul_quant_i8,    0),
    BW_ROW("bw_gelu_mul_quant_i8g",             "gelu_mul_quant_i8g",             "quant","sm_120 fused GeGLU + per-128 INT8",     BW_PRIO_ONLY,       cQuantI8Div128,     bw_rad_gelu_mul_quant_i8g,        bw_shape_gelu_mul_quant_i8g,   0),
    BW_ROW("bw_gemm_nt_q_gated_fp8",            "gemm_nt_q_gated",                "gemm", "sm_120 fused FP8 gate_up GEMM + quant", BW_PRIO_GEMM_QUANT, cGemmNtQGatedFp8,   bw_rad_gemm_nt_q_gated,           bw_shape_gemm_nt_q_gated,      0),
    BW_ROW("bw_gemm_nt_q_gated_mxfp4",          "gemm_nt_q_gated",                "gemm", "sm_120 fused MXFP4 gate_up GEMM+quant", BW_PRIO_GEMM_QUANT, cGemmNtQGatedMxFp4, bw_rad_gemm_nt_q_gated,           bw_shape_gemm_nt_q_gated,      0),
    BW_ROW("bw_embed_lookup_q",                 "embed_lookup_q",                 "elem", "sm_120 scaled E4M3/BF16 embed gather",  BW_PRIO_ONLY,       cFloatDt,      bw_rad_embed_lookup_q,            bw_shape_embed_lookup_q,       0),

    /* Wave B2A: PLE, Vision, & Elementwise */
    BW_ROW("bw_ple_gate",                       "ple_gate",                       "elem", "sm_120 PLE grouped-norm signed-sqrt",   BW_PRIO_ONLY,       cFloatDt,      bw_rad_ple_gate,                  bw_shape_ple_gate,             0),
    BW_ROW("bw_ple_conv",                       "ple_conv",                       "elem", "sm_120 PLE dilated causal conv1d",      BW_PRIO_ONLY,       cPleConv,      bw_rad_ple_conv,                  bw_shape_ple_conv,             0),
    BW_ROW("bw_ngram_ids",                      "ngram_ids",                      "elem", "sm_120 PLE n-gram hash row ids",        BW_PRIO_ONLY,       cNgramIds,     bw_rad_ngram_ids,                 bw_shape_ngram_ids,            0),
    BW_ROW("bw_grid_embed",                     "grid_embed",                     "elem", "sm_120 bilinear 2D grid pos embed",     BW_PRIO_ONLY,       cFloatDt,      bw_rad_grid_embed,                bw_shape_grid_embed,           0),
    BW_ROW("bw_grid_embed_hw",                  "grid_embed_hw",                  "elem", "sm_120 align-false HW grid pos embed",  BW_PRIO_ONLY,       cFloatDt,      bw_rad_grid_embed_hw,             bw_shape_grid_embed_hw,        0),
    BW_ROW("bw_grid_embed_pad",                 "grid_embed_pad",                 "elem", "sm_120 zero-padded 2D grid pos embed",  BW_PRIO_ONLY,       cFloatDt,      bw_rad_grid_embed_pad,            bw_shape_grid_embed,           0),
    BW_ROW("bw_pixtral_merge",                  "pixtral_merge",                  "vision","sm_120 spatial patch merger pack",       BW_PRIO_ONLY,       cPixtralMerge, bw_rad_pixtral_merge,             bw_shape_pixtral_merge,        0),
    BW_ROW("bw_window_order",                   "window_order",                   "elem",  "sm_120 vision window permutation",       BW_PRIO_ONLY,       cWindowOrder,  bw_rad_window_order,              bw_shape_window_order,         0),
    BW_ROW("bw_table_add",                      "table_add",                      "elem",  "sm_120 row plus learned table rows",     BW_PRIO_ONLY,       cTableAdd,     bw_rad_table_add,                 bw_shape_table_add,            0),
    BW_ROW("bw_pool_rows",                      "pool_rows",                      "elem", "sm_120 vision k-row mean pool",         BW_PRIO_ONLY,       cFloatDt,      bw_rad_pool_rows,                 bw_shape_pool_rows,            0),
    BW_ROW("bw_pool_cols",                      "pool_cols",                      "elem", "sm_120 vision k-col mean pool",         BW_PRIO_ONLY,       cFloatDt,      bw_rad_pool_cols,                 bw_shape_pool_cols,            0),
    BW_ROW("bw_relu",                           "relu",                           "elem", "sm_120 ReLU",                           BW_PRIO_ONLY,       cFloatDt,      bw_rad_relu,                      bw_shape_unary,                0),
    BW_ROW("bw_situ_mul",                       "situ_mul",                       "elem", "sm_120 softcapped SiTU gate*up",        BW_PRIO_ONLY,       cFloatDt,      bw_rad_situ_mul,                  bw_shape_silu_mul,             0),
    BW_ROW("bw_swiglu_step",                    "swiglu_step",                    "elem", "sm_120 post-SiLU clamped SwiGLU",       BW_PRIO_ONLY,       cFloatDt,      bw_rad_swiglu_step,               bw_shape_swiglu_clamped,       0),
    BW_ROW("bw_iota",                           "iota",                           "elem", "sm_120 integer sequence iota",          BW_PRIO_ONLY,       cNone,         bw_rad_iota,                      bw_shape_iota,                 0),
    BW_ROW("bw_scatter_add_rows",               "scatter_add_rows",               "elem", "sm_120 deterministic row scatter-add",  BW_PRIO_ONLY,       cFloatDt,      bw_rad_scatter_add_rows,          bw_shape_scatter_rows,         0),

    /* Wave B2A: Tree/Dense Attention, MLA, & QSA Sparse-KV */
    BW_ROW_EX("bw_attn_paged_tree",             "attn_paged_tree",                "attn", "sm_120 speculative tree FlashDecoding", BW_PRIO_ATTN_PAGED, cAttnPagedTree, nullptr, bw_rad_attn_paged_tree, bw_rad_attn_paged_scratch, bw_shape_attn_paged_tree, 0),
    BW_ROW_EX("bw_attn_paged_tree_rot",         "attn_paged_tree",                "attn", "sm_120 i4r/i6r speculative tree FlashDecoding", BW_PRIO_ATTN_PAGED, cAttnPagedTreeRot, nullptr, bw_rad_attn_paged_tree, bw_rad_attn_paged_scratch, bw_shape_attn_paged_tree, 0),
    BW_ROW("bw_attn_dense",                     "attn_dense",                     "attn", "sm_120 varlen dense/ViT FlashAttention",BW_PRIO_ONLY,       cAttnDense,    bw_rad_attn_dense,                bw_shape_attn_dense,           0),
    BW_ROW_EX("bw_mla_project",                 "mla_project",                    "attn", "sm_120 MLA absorb/expand projection",   BW_PRIO_ONLY,       cMlaProject,   bw_rad_gemm_init, bw_rad_mla_project, nullptr, bw_shape_mla_project, 0),
    BW_ROW_EX("bw_mla_attn",                    "mla_attn",                       "attn", "sm_120 MLA paged Split-KV attention",   BW_PRIO_ONLY,       cMlaAttn,      nullptr, bw_rad_mla_attn,        bw_rad_mla_attn_scratch,        bw_shape_mla_attn,        0),
    BW_ROW_EX("bw_mla_attn_sparse",             "mla_attn_sparse",                "attn", "sm_120 MLA sparse Split-KV attention",  BW_PRIO_ONLY,       cMlaAttnSparse,nullptr, bw_rad_mla_attn_sparse, bw_rad_mla_attn_sparse_scratch, bw_shape_mla_attn_sparse, 0),
    BW_ROW("bw_qsa_block_key",                  "qsa_block_key",                  "attn", "sm_120 QSA pooled-norm-RoPE block key", BW_PRIO_ONLY,       cQsaBlockKey,  bw_rad_qsa_block_key,             bw_shape_qsa_block_key,        0),
    BW_ROW("bw_qsa_score",                      "qsa_score",                      "attn", "sm_120 QSA ReLU block indexer score",   BW_PRIO_ONLY,       cFloatDt,      bw_rad_qsa_score,                 bw_shape_qsa_score,            0),
    BW_ROW("bw_qsa_select",                     "qsa_select",                     "attn", "sm_120 QSA exact SMEM top-k select",    BW_PRIO_ONLY,       cNone,         bw_rad_qsa_select,                bw_shape_qsa_select,           0),
    BW_ROW("bw_qsa_tail_store",                 "qsa_tail_store",                 "attn", "sm_120 QSA rolling tail ring store",    BW_PRIO_ONLY,       cFloatDt,      bw_rad_qsa_tail_store,            bw_shape_qsa_tail_store,       0),
    BW_ROW("bw_qsa_work",                       "qsa_work",                       "attn", "sm_120 QSA completed-block work list",  BW_PRIO_ONLY,       cFloatDt,      bw_rad_qsa_work,                  bw_shape_qsa_work,             0),

    /* Wave B2B: DeepSeek-V4.1 Sparse-KV / Indexer / Engram, Sinks, Markov Greedy, Pair Argmax, Plane Embed */
    BW_ROW_EX("bw_attn_paged_sink",             "attn_paged_sink",                "attn", "sm_120 paged attention + sinks",        BW_PRIO_ATTN_PAGED, cAttnPagedClean, nullptr, bw_rad_attn_paged_sink, bw_rad_attn_paged_scratch, bw_shape_attn_paged_sink, 0),
    BW_ROW_EX("bw_attn_paged_sink_rot",         "attn_paged_sink",                "attn", "sm_120 i4r/i6r paged attention + sinks",BW_PRIO_ATTN_PAGED, cAttnPagedRot,   nullptr, bw_rad_attn_paged_sink, bw_rad_attn_paged_scratch, bw_shape_attn_paged_sink, 0),
    BW_ROW("bw_dflash_markov_greedy",           "dflash_markov_greedy",           "draft","sm_120 full-vocab Markov greedy BF16",  BW_PRIO_ONLY,       cFloatDt,      bw_rad_dflash_markov_greedy,      bw_shape_dflash_markov_greedy, 0),
    BW_ROW("bw_dflash_markov_greedy_f32",       "dflash_markov_greedy_f32",       "draft","sm_120 full-vocab Markov greedy F32",   BW_PRIO_ONLY,       cFloatDt,      bw_rad_dflash_markov_greedy_f32,  bw_shape_dflash_markov_f32,    0),
    BW_ROW("bw_pair_argmax",                    "pair_argmax",                    "moe",  "sm_120 packed-pair top-1 argmax",       BW_PRIO_ONLY,       cFloatDt,      bw_rad_pair_argmax,               bw_shape_pair_argmax,          0),
    BW_ROW("bw_embed_lookup_planes",            "embed_lookup_planes",            "vocab","sm_120 affine-plane embed gather",      BW_PRIO_ONLY,       cFloatDt,      bw_rad_embed_lookup_planes,       bw_shape_embed_lookup_planes,  0),
    BW_ROW("bw_quant_roundtrip",                "quant_roundtrip",                "quant","sm_120 FP8/FP4 quant roundtrip",        BW_PRIO_ONLY,       cFloatDt,      bw_rad_quant_roundtrip,           bw_shape_quant_roundtrip,      0),
    BW_ROW("bw_softmax_pool",                   "softmax_pool",                   "attn", "sm_120 channel-wise softmax pool",      BW_PRIO_ONLY,       cFloatDt,      bw_rad_softmax_pool,              bw_shape_softmax_pool,         0),
    BW_ROW("bw_attn_sparse_sink",               "attn_sparse_sink",               "attn", "sm_120 latent sparse attn + sink",      BW_PRIO_ONLY,       cFloatDt,      bw_rad_attn_sparse_sink,          bw_shape_attn_sparse_sink,     0),
    BW_ROW("bw_index_score",                    "index_score",                    "attn", "sm_120 paged ReLU index scorer",        BW_PRIO_ONLY,       cFloatDt,      bw_rad_index_score,               bw_shape_index_score,          0),
    BW_ROW("bw_index_candidates",               "index_candidates",               "attn", "sm_120 index block-max bitmask",        BW_PRIO_ONLY,       cNone,         bw_rad_index_candidates,          bw_shape_index_candidates,     0),
    BW_ROW("bw_index_topk",                     "index_topk",                     "attn", "sm_120 index ascending top-k",          BW_PRIO_ONLY,       cNone,         bw_rad_index_topk,                bw_shape_index_topk,           0),
    BW_ROW("bw_entry_store",                    "entry_store",                    "attn", "sm_120 paged compressed entry store",   BW_PRIO_ONLY,       cFloatDt,      bw_rad_entry_store,               bw_shape_entry_store,          0),
    BW_ROW("bw_token_map",                      "token_map",                      "embed","sm_120 Engram token id remap",          BW_PRIO_ONLY,       cNone,         bw_rad_token_map,                 bw_shape_token_map,            0),
    /* Multi-GPU Collectives (P2P direct peer-memory + pinned host-mailbox twins, CUDA-Graph safe) */
    BW_ROW_AR("bw_ar_oneshot_2rank_exact",      "all_reduce", "ar", "sm_120 2-rank one-shot P2P exact all-reduce",           BW_PRIO_AR_ONESHOT, cArExact2,     bw_rad_ar_init,         bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_oneshot_3rank_exact",      "all_reduce", "ar", "sm_120 3-rank one-shot P2P exact all-reduce",           BW_PRIO_AR_ONESHOT, cArExact3,     bw_rad_ar_init,         bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_oneshot_4rank_exact",      "all_reduce", "ar", "sm_120 4-rank one-shot P2P exact all-reduce",           BW_PRIO_AR_ONESHOT, cArExact4,     bw_rad_ar_init,         bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_oneshot_8rank_exact",      "all_reduce", "ar", "sm_120 8-rank one-shot P2P exact all-reduce",           BW_PRIO_AR_ONESHOT, cArExact8,     bw_rad_ar_init,         bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_twoshot_4rank_exact",      "all_reduce", "ar", "sm_120 4-rank two-shot P2P exact all-reduce",           BW_PRIO_AR_TWOSHOT, cArTsExact4,   bw_rad_ar_init,         bw_rad_ar_fini, bw_rad_all_reduce_twoshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_twoshot_8rank_exact",      "all_reduce", "ar", "sm_120 8-rank two-shot P2P exact all-reduce",           BW_PRIO_AR_TWOSHOT, cArTsExact8,   bw_rad_ar_init,         bw_rad_ar_fini, bw_rad_all_reduce_twoshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_oneshot_2rank_exact_host", "all_reduce", "ar", "sm_120 2-rank one-shot host-mailbox exact all-reduce",  BW_PRIO_AR_ONESHOT, cArExact2Host, bw_rad_ar_host_init,    bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_oneshot_3rank_exact_host", "all_reduce", "ar", "sm_120 3-rank one-shot host-mailbox exact all-reduce",  BW_PRIO_AR_ONESHOT, cArExact3Host, bw_rad_ar_host_init,    bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_oneshot_4rank_exact_host", "all_reduce", "ar", "sm_120 4-rank one-shot host-mailbox exact all-reduce",  BW_PRIO_AR_ONESHOT, cArExact4Host, bw_rad_ar_host_init,    bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_oneshot_8rank_exact_host", "all_reduce", "ar", "sm_120 8-rank one-shot host-mailbox exact all-reduce",  BW_PRIO_AR_ONESHOT, cArExact8Host, bw_rad_ar_host_init,    bw_rad_ar_fini, bw_rad_all_reduce_oneshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_twoshot_4rank_exact_host", "all_reduce", "ar", "sm_120 4-rank two-shot host-mailbox exact all-reduce",  BW_PRIO_AR_TWOSHOT, cArTsExact4Host, bw_rad_ar_host_init,  bw_rad_ar_fini, bw_rad_all_reduce_twoshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR("bw_ar_twoshot_8rank_exact_host", "all_reduce", "ar", "sm_120 8-rank two-shot host-mailbox exact all-reduce",  BW_PRIO_AR_TWOSHOT, cArTsExact8Host, bw_rad_ar_host_init,  bw_rad_ar_fini, bw_rad_all_reduce_twoshot, bw_shape_all_reduce, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_2rank",          "all_gather", "ar", "sm_120 2-rank one-shot P2P all-gather",                 "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather2,     bw_rad_ar_gather_init,      bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_3rank",          "all_gather", "ar", "sm_120 3-rank one-shot P2P all-gather",                 "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather3,     bw_rad_ar_gather_init,      bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_4rank",          "all_gather", "ar", "sm_120 4-rank one-shot P2P all-gather",                 "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather4,     bw_rad_ar_gather_init,      bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_8rank",          "all_gather", "ar", "sm_120 8-rank one-shot P2P all-gather",                 "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather8,     bw_rad_ar_gather_init,      bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_2rank_host",     "all_gather", "ar", "sm_120 2-rank one-shot host-mailbox all-gather",        "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather2Host, bw_rad_ar_gather_host_init, bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_3rank_host",     "all_gather", "ar", "sm_120 3-rank one-shot host-mailbox all-gather",        "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather3Host, bw_rad_ar_gather_host_init, bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_4rank_host",     "all_gather", "ar", "sm_120 4-rank one-shot host-mailbox all-gather",        "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather4Host, bw_rad_ar_gather_host_init, bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR_DT("bw_ar_gather_8rank_host",     "all_gather", "ar", "sm_120 8-rank one-shot host-mailbox all-gather",        "bf16,f16,f32,i32,u32,i8,u8", BW_PRIO_AR_ONESHOT, cArGather8Host, bw_rad_ar_gather_host_init, bw_rad_ar_fini, bw_rad_all_gather, bw_shape_all_gather, nullptr),
    BW_ROW_AR("bw_ar_rmsnorm_2rank_bf16",       "ar_rmsnorm", "ar", "sm_120 2-rank fused P2P all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms2,     bw_rad_ar_rmsnorm_init,      bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),
    BW_ROW_AR("bw_ar_rmsnorm_3rank_bf16",       "ar_rmsnorm", "ar", "sm_120 3-rank fused P2P all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms3,     bw_rad_ar_rmsnorm_init,      bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),
    BW_ROW_AR("bw_ar_rmsnorm_4rank_bf16",       "ar_rmsnorm", "ar", "sm_120 4-rank fused P2P all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms4,     bw_rad_ar_rmsnorm_init,      bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),
    BW_ROW_AR("bw_ar_rmsnorm_8rank_bf16",       "ar_rmsnorm", "ar", "sm_120 8-rank fused P2P all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms8,     bw_rad_ar_rmsnorm_init,      bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),
    BW_ROW_AR("bw_ar_rmsnorm_2rank_bf16_host",  "ar_rmsnorm", "ar", "sm_120 2-rank fused host-mailbox all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms2Host, bw_rad_ar_rmsnorm_host_init, bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),
    BW_ROW_AR("bw_ar_rmsnorm_3rank_bf16_host",  "ar_rmsnorm", "ar", "sm_120 3-rank fused host-mailbox all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms3Host, bw_rad_ar_rmsnorm_host_init, bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),
    BW_ROW_AR("bw_ar_rmsnorm_4rank_bf16_host",  "ar_rmsnorm", "ar", "sm_120 4-rank fused host-mailbox all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms4Host, bw_rad_ar_rmsnorm_host_init, bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),
    BW_ROW_AR("bw_ar_rmsnorm_8rank_bf16_host",  "ar_rmsnorm", "ar", "sm_120 8-rank fused host-mailbox all-reduce + residual + RMSNorm", BW_PRIO_ONLY, cArRms8Host, bw_rad_ar_rmsnorm_host_init, bw_rad_ar_fini, bw_rad_ar_rmsnorm, bw_shape_ar_rmsnorm, bw_fuse_ar_rmsnorm),

    /* Runtime multi-LoRA */
    BW_ROW("bw_lora_shrink",                    "lora_shrink",                    "gemm", "sm_120 multi-LoRA shrink (MMA+scalar)", BW_PRIO_ONLY,       cLoraShrink,   bw_rad_lora_shrink,               bw_shape_lora_shrink,          0),
    BW_ROW("bw_lora_expand",                    "lora_expand",                    "gemm", "sm_120 multi-LoRA tiled FP32 expand",   BW_PRIO_ONLY,       cLoraExpand,   bw_rad_lora_expand,               bw_shape_lora_expand,          0),
    BW_ROW("bw_lora_expand_mm",                 "lora_expand_mm",                 "gemm", "sm_120 multi-LoRA MMA expand",          BW_PRIO_ONLY,       cLoraExpand,   bw_rad_lora_expand_mm,            bw_shape_lora_expand_mm,       0),

    /* EXL3 / KTQ Phase 1 Dense MVP (bw_ktqi.cu, KTQI_IFACE_VERSION 10) */
    BW_ROW_FULL("bw_ktqi_dense_f16",            KTQI_OP_NT,                       "gemm", "sm_120 KTQ/EXL3 dense linear (f16 HMMA)",    BW_PRIO_GEMM_IQR,   cKtqiDenseF16, nullptr, bw_rad_ktqi_dense,   bw_rad_ktqi_dense_scratch,  bw_rad_layout_ktqi_dense,   bw_rad_relayout_ktqi_dense,   bw_shape_ktqi_dense,   bw_rad_unrelayout_ktqi_dense,   0),
    BW_ROW_FULL("bw_ktqi_dense_a8",             KTQI_OP_NT,                       "gemm", "sm_120 KTQ/EXL3 dense linear (dp4a + IMMA)", BW_PRIO_GEMM_IQR,   cKtqiDenseA8,  nullptr, bw_rad_ktqi_dense,   bw_rad_ktqi_dense_scratch,  bw_rad_layout_ktqi_dense,   bw_rad_relayout_ktqi_dense,   bw_shape_ktqi_dense,   bw_rad_unrelayout_ktqi_dense,   0),
    BW_ROW_FULL("bw_ktqi_actq",                 KTQI_OP_ACTQ,                     "quant","sm_120 KTQ/EXL3 multi-plane A8 quantizer",   BW_PRIO_ONLY,       cKtqiActq,     nullptr, bw_rad_ktqi_actq,    nullptr,                    bw_rad_layout_ktqi_actq,    bw_rad_relayout_ktqi_actq,    bw_shape_ktqi_actq,    bw_rad_unrelayout_ktqi_actq,    0),
    BW_ROW_FULL("bw_ktqi_nt_prep",              KTQI_OP_PREP,                     "quant","sm_120 KTQ/EXL3 multi-suh f16 rotation",     BW_PRIO_ONLY,       cKtqiNtPrep,   nullptr, bw_rad_ktqi_nt_prep, nullptr,                    bw_rad_layout_ktqi_nt_prep, bw_rad_relayout_ktqi_nt_prep, bw_shape_ktqi_nt_prep, bw_rad_unrelayout_ktqi_nt_prep, 0),
    BW_ROW_FULL("bw_ktqi_rerank",               KTQI_OP_RERANK,                   "select","sm_120 KTQ/EXL3 candidate head rerank",     BW_PRIO_ONLY,       cKtqiRerank,   nullptr, bw_rad_ktqi_rerank,  bw_rad_ktqi_rerank_scratch, bw_rad_layout_ktqi_dense,   bw_rad_relayout_ktqi_dense,   bw_shape_ktqi_rerank,  bw_rad_unrelayout_ktqi_dense,   0),

    /* EXL3 / KTQ Phase 2 MoE & Quantized Embeddings (bw_ktqi_moe.cu, KTQI_MOE_IFACE_VERSION 7) */
    BW_ROW_FULL("bw_ktqi_moe_gate_up",          KTQI_OP_MOE_GU,                   "moe",  "sm_120 KTQ/EXL3 routed MoE gate_up",         BW_PRIO_GEMM_IQR,   cKtqiMoeGu,    nullptr, bw_rad_ktqi_moe_gu,  bw_rad_ktqi_moe_gu_scratch, bw_rad_layout_ktqi_moe_gu,  bw_rad_relayout_ktqi_moe_gu,  bw_shape_ktqi_moe_gu,  bw_rad_unrelayout_ktqi_moe_gu,  0),
    BW_ROW_FULL("bw_ktqi_moe_down",             KTQI_OP_MOE_DN,                   "moe",  "sm_120 KTQ/EXL3 routed MoE down",            BW_PRIO_GEMM_IQR,   cKtqiMoeDn,    nullptr, bw_rad_ktqi_moe_dn,  bw_rad_ktqi_moe_dn_scratch, bw_rad_layout_ktqi_moe_dn,  bw_rad_relayout_ktqi_moe_dn,  bw_shape_ktqi_moe_dn,  bw_rad_unrelayout_ktqi_moe_dn,  0),
    BW_ROW_FULL("bw_ktqi_moe_up",               KTQI_OP_MOE_UP,                   "moe",  "sm_120 KTQ/EXL3 routed MoE up (relu2)",      BW_PRIO_GEMM_IQR,   cKtqiMoeUp,    nullptr, bw_rad_ktqi_moe_up,  bw_rad_ktqi_moe_up_scratch, bw_rad_layout_ktqi_moe_up,  bw_rad_relayout_ktqi_moe_up,  bw_shape_ktqi_moe_up,  bw_rad_unrelayout_ktqi_moe_up,  0),
    BW_ROW_FULL("bw_ktqi_moe_gate_up_mod4",     KTQI_OP_MOE_GU4,                  "moe",  "sm_120 KTQ/EXL3 4-class MoE gate_up",        BW_PRIO_GEMM_IQR,   cKtqiMoeGu4,   nullptr, bw_rad_ktqi_moe_gu4, bw_rad_ktqi_moe_gu4_scratch,bw_rad_layout_ktqi_moe_gu4, bw_rad_relayout_ktqi_moe_gu4, bw_shape_ktqi_moe_gu4, bw_rad_unrelayout_ktqi_moe_gu4, 0),
    BW_ROW_FULL("bw_ktqi_moe_down_mod4",        KTQI_OP_MOE_DN4,                  "moe",  "sm_120 KTQ/EXL3 4-class MoE down",           BW_PRIO_GEMM_IQR,   cKtqiMoeDn4,   nullptr, bw_rad_ktqi_moe_dn4, bw_rad_ktqi_moe_dn4_scratch,bw_rad_layout_ktqi_moe_dn4, bw_rad_relayout_ktqi_moe_dn4, bw_shape_ktqi_moe_dn4, bw_rad_unrelayout_ktqi_moe_dn4, 0),
    BW_ROW_FULL("bw_ktqi_moe_down_gather",      KTQI_OP_MOE_DNG,                  "moe",  "sm_120 KTQ/EXL3 MoE down + i32 gather + HC", BW_PRIO_GEMM_IQR,   cKtqiMoeDn,    nullptr, bw_rad_ktqi_moe_dng, bw_rad_ktqi_moe_dng_scratch,bw_rad_layout_ktqi_moe_dng, bw_rad_relayout_ktqi_moe_dng, bw_shape_ktqi_moe_dng, bw_rad_unrelayout_ktqi_moe_dng, 0),
    BW_ROW_FULL("bw_embed_ktqi",                EMBED_KTQI_OP,                    "vocab","sm_120 KTQ/EXL3 trellis embed gather",       BW_PRIO_ONLY,       cEmbedKtqi,    nullptr, bw_rad_embed_ktqi,   nullptr,                    bw_rad_layout_embed_ktqi,   nullptr,                      bw_shape_embed_ktqi,   nullptr,                        0),
    BW_ROW_FULL("bw_embed_tq",                  EMBED_TQ_OP,                      "vocab","sm_120 FWHT-128 codebook embed gather",      BW_PRIO_ONLY,       cEmbedTq,      nullptr, bw_rad_embed_tq,     nullptr,                    bw_rad_layout_embed_tq,     nullptr,                      bw_shape_embed_tq,     nullptr,                        0),
    {
        "bw_host_embed_lookup_packed", EMBED_PACKED_OP, "vocab",
        "Host ktq_hpack lossless Huffman embedding gather (Zero-VRAM)",
        "any n_embd, n_vocab > 0", "i32/i64 tokens, ktq_hpack stream, bf16/f32 x",
        RAD_DOMAIN_HOST, 50,
        nullptr, 0, nullptr, 0, nullptr,
        nullptr, nullptr, bw_rad_host_embed_lookup_packed, nullptr,
        bw_rad_layout_embed_packed, nullptr,
        bw_shape_embed_packed, nullptr, nullptr, 0
    },

    /* Speculative maximal-coupling kernels (bw_spechub.cu) */
    BW_ROW("bw_mtp_couple_propose",             "mtp_couple_propose",             "draft","sm_120 coupled MTP propose (FP64)",     BW_PRIO_ONLY,       cSpecPropose,  bw_rad_mtp_couple_propose,        bw_shape_mtp_couple_propose,   0),
    BW_ROW("bw_mtp_couple_verify",              "mtp_couple_verify",              "draft","sm_120 coupled/RRS/block verify",       BW_PRIO_ONLY,       cSpecVerify,   bw_rad_mtp_couple_verify,         bw_shape_mtp_couple_verify,    0),
    BW_ROW("bw_dflash_couple_propose",          "dflash_couple_propose",          "draft","sm_120 DFlash2 coupled walk (FP64)",    BW_PRIO_ONLY,       cSpecDflash,   bw_rad_dflash_couple_propose,     bw_shape_dflash_couple_propose,0),
    BW_ROW("bw_mtp_trav_verify",                "mtp_trav_verify",                "draft","sm_120 Traversal Verification",         BW_PRIO_ONLY,       cSpecVerify,   bw_rad_mtp_trav_verify,           bw_shape_mtp_trav_verify,      0),

    /* NemoChonk / MistralLarge5 + SDSA + Pixtral Vision (bw_ml5.cu, bw_sdsa.cu, bw_ple_vision.cu) */
    BW_ROW("bw_sub_i32",                        "sub_i32",                        "elem", "sm_120 int32 vector minus scalar",      BW_PRIO_ONLY,       cSubI32,         bw_rad_sub_i32,                     bw_shape_sub_i32,                     0),
    BW_ROW_AR("bw_add_rmsnorm",                 "add_rmsnorm",                    "norm", "sm_120 fused in-place add + RMSNorm",   BW_PRIO_ONLY,       cFloatDt,        nullptr, nullptr, bw_rad_add_rmsnorm, bw_shape_add_rmsnorm, bw_fuse_add_rmsnorm),
    BW_ROW("bw_relu2_clamped",                  "relu2_clamped",                  "elem", "sm_120 tanh-clamped squared ReLU",      BW_PRIO_ONLY,       cFloatDt,        bw_rad_relu2_clamped,               bw_shape_relu2_clamped,               0),
    BW_ROW("bw_relu2_clamped_quant_fp8",        "relu2_clamped_quant_fp8",        "quant","sm_120 relu2_clamped + E4M3 quant",     BW_PRIO_ONLY,       cFloatDt,        bw_rad_relu2_clamped_quant_fp8,     bw_shape_relu2_clamped_quant_fp8,     0),
    BW_ROW("bw_relu2_clamped_had_quant_i8g",    "relu2_clamped_had_quant_i8g",    "quant","sm_120 relu2_clamped + FWHT-128 + i8",  BW_PRIO_ONLY,       cHadQuantI8g,    bw_rad_relu2_clamped_had_quant_i8g, bw_shape_relu2_clamped_had_quant_i8g, 0),
    BW_ROW("bw_relu2_clamped_had_quant_iq8r",   "relu2_clamped_had_quant_i8g",    "quant","sm_120 relu2_clamped + FWHT-128 IQ8R",  BW_PRIO_ONLY,       cHadQuantIq8r,   bw_rad_relu2_clamped_had_quant_i8g, bw_shape_relu2_clamped_had_quant_i8g, 0),
    BW_ROW("bw_wres_read",                      "wres_read",                      "norm", "sm_120 wide-residual read port",        BW_PRIO_ONLY,       cWres,           bw_rad_wres_read,                   bw_shape_wres_read,                   0),
    BW_ROW("bw_wres_write",                     "wres_write",                     "norm", "sm_120 wide-residual write port",       BW_PRIO_ONLY,       cWres,           bw_rad_wres_write,                  bw_shape_wres_write,                  0),
    BW_ROW("bw_wres_read_had_quant_i8g",        "wres_read_had_quant_i8g",        "quant","sm_120 wres_read + RMSNorm + FWHT i8",  BW_PRIO_ONLY,       cWresHad128,     bw_rad_wres_read_had_quant_i8g,     bw_shape_wres_read_had_quant_i8g,     0),
    BW_ROW("bw_wres_read_had_quant_iq8r",       "wres_read_had_quant_i8g",        "quant","sm_120 wres_read + RMSNorm + IQ8R i8",  BW_PRIO_ONLY,       cWresHad256,     bw_rad_wres_read_had_quant_i8g,     bw_shape_wres_read_had_quant_i8g,     0),
    BW_ROW("bw_gdp_gate_norm_had_quant_i8g",    "gdp_gate_norm_had_quant_i8g",    "quant","sm_120 GDP gate+RMSNorm+FWHT-128 i8",   BW_PRIO_ONLY,       cHadQuantI8g,    bw_rad_gdp_gate_norm_had_quant_i8g, bw_shape_gdp_gate_norm_had_quant_i8g, 0),
    BW_ROW("bw_gdp_gate_norm_had_quant_iq8r",   "gdp_gate_norm_had_quant_i8g",    "quant","sm_120 GDP gate+RMSNorm+FWHT IQ8R i8",  BW_PRIO_ONLY,       cHadQuantIq8r,   bw_rad_gdp_gate_norm_had_quant_i8g, bw_shape_gdp_gate_norm_had_quant_i8g, 0),
    BW_ROW("bw_gdp_update",                     "gdp_update",                     "gdn",  "sm_120 Gated DeltaProduct recurrence",  BW_PRIO_ONLY,       cGdpUpdate,      bw_rad_gdp_update,                  bw_shape_gdp_update,                  0),
    BW_ROW("bw_gdp_chunk",                      "gdp_chunk",                      "gdn",  "sm_120 Gated DeltaProduct prefill",     BW_PRIO_ONLY,       cGdpChunk,       bw_rad_gdp_chunk,                   bw_shape_gdp_chunk,                   0),
    BW_ROW("bw_dsa_quant",                      "dsa_quant",                      "attn", "sm_120 pow2 E4M3 indexer quantizer",    BW_PRIO_ONLY,       cDsaQuant,       bw_rad_dsa_quant,                   bw_shape_dsa_quant,                   0),
    BW_ROW("bw_kv_store_fp8ds",                 "kv_store_fp8ds",                 "attn", "sm_120 528B FP8 K|V paged cache store", BW_PRIO_ONLY,       cKvStoreFp8ds,   bw_rad_kv_store_fp8ds,              bw_shape_kv_store_fp8ds,              0),
    BW_ROW("bw_dsa_index_store",                "dsa_index_store",                "attn", "sm_120 paged U8 indexer key scatter",   BW_PRIO_ONLY,       cDsaIndexStore,  bw_rad_dsa_index_store,             bw_shape_dsa_index_store,             0),
    BW_ROW("bw_dsa_token_score",                "dsa_token_score",                "attn", "sm_120 multi-head FP8 ReLU scorer",     BW_PRIO_ONLY,       cDsaTokenScore,  bw_rad_dsa_token_score,             bw_shape_dsa_token_score,             0),
    BW_ROW("bw_dsa_token_select",               "dsa_token_select",               "attn", "sm_120 deterministic radix top-k sel",  BW_PRIO_ONLY,       cDsaTokenSelect, bw_rad_dsa_token_select,            bw_shape_dsa_token_select,            0),
    BW_ROW("bw_mqa_attn_sparse",                "mqa_attn_sparse",                "attn", "sm_120 sparse MQA (bf16/fp8_ds + o_q)", BW_PRIO_ONLY,       cMqaAttnSparse,  bw_rad_mqa_attn_sparse,             bw_shape_mqa_attn_sparse,             0),
    BW_ROW("bw_pixtral_rope",                   "pixtral_rope",                   "attn", "sm_120 Pixtral 2D axial RoPE",          BW_PRIO_ONLY,       cPixtralRope,    bw_rad_pixtral_rope,                bw_shape_pixtral_rope,                0),
    BW_ROW("bw_embed_attn",                     "embed_attn",                     "attn", "sm_120 noncausal vision embed attn",    BW_PRIO_ONLY,       cEmbedAttn,      bw_rad_embed_attn,                  bw_shape_embed_attn,                  0),
    /* GPTQ calibration Gram accumulator & Gemma-4 Audio conformer ops (bw_audio_gram.cu) */
    { "bw_gram_accum", "gram_accum", "quant", "sm_120 GPTQ Gram H += X^T X (FP32)", "any", "bf16,fp8a8,i8a8",
      RAD_DOMAIN_DEVICE, BW_PRIO_ONLY, ARR(cGramAccum), nullptr, 0, nullptr,
      bw_rad_gemm_init, bw_rad_gemm_fini, bw_rad_gram_accum, bw_rad_gemm_scratch, nullptr, nullptr,
      bw_shape_gram_accum, nullptr, nullptr, 0 },
    BW_ROW("bw_rel_sinusoid",                   "rel_sinusoid",                   "elem", "sm_120 sinusoidal rel-pos table",       BW_PRIO_ONLY,       cFloatDt,        bw_rad_rel_sinusoid,                bw_shape_rel_sinusoid,                0),
    BW_ROW("bw_conv2d",                         "conv2d",                         "elem", "sm_120 segment-wise 2D convolution",    BW_PRIO_ONLY,       cConv2d,         bw_rad_conv2d,                      bw_shape_conv2d,                      0),
    BW_ROW("bw_attn_local_rel",                 "attn_local_rel",                 "attn", "sm_120 local attn + rel-pos + softcap", BW_PRIO_ONLY,       cAttnLocalRel,   bw_rad_attn_local_rel,              bw_shape_attn_local_rel,              0),
#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream)): Gemma-4 PRO-KV (bw_prokv.cu) */
    BW_ROW("bw_gemma4_prokv_update",            "gemma4_prokv_update",            "attn", "OMNI-ONLY sm_89/sm_120 Gemma-4 PRO-KV mean freeze",      BW_PRIO_ONLY,       cGemma4ProkvUpdate,   bw_rad_gemma4_prokv_update,    bw_shape_gemma4_prokv_update,    0),
    BW_ROW("bw_gemma4_prokv_qnr_store",         "gemma4_prokv_qnr_store",         "attn", "OMNI-ONLY sm_89/sm_120 Gemma-4 PRO-KV norm+RoPE+store",  BW_PRIO_ONLY,       cGemma4ProkvQnrStore, bw_rad_gemma4_prokv_qnr_store, bw_shape_gemma4_prokv_qnr_store, 0),
    BW_ROW_EX("bw_attn_paged_prokv",            "attn_paged_prokv",               "attn", "OMNI-ONLY sm_89/sm_120 Gemma-4 h512 PRO-KV paged attn",  BW_PRIO_ATTN_PAGED, cAttnPagedProkv,      nullptr, bw_rad_attn_paged_prokv,      bw_rad_attn_paged_prokv_scratch, bw_shape_attn_paged_prokv,      0),
    BW_ROW_EX("bw_attn_paged_prokv_tree",       "attn_paged_prokv_tree",          "attn", "OMNI-ONLY sm_89/sm_120 Gemma-4 h512 PRO-KV tree verify", BW_PRIO_ATTN_PAGED, cAttnPagedProkvTree,  nullptr, bw_rad_attn_paged_prokv_tree, bw_rad_attn_paged_prokv_scratch, bw_shape_attn_paged_prokv_tree, 0),
#endif
};

extern "C" {

int rad_kernel_schema_count(void) {
    return (int)(sizeof(kBwSchemas) / sizeof(kBwSchemas[0])) + 7 + ktqi_moe_schema_count();
}

const RadOpSchema* rad_kernel_schema_at(int i) {
    const int base = (int)(sizeof(kBwSchemas) / sizeof(kBwSchemas[0]));
    const int n_moe = ktqi_moe_schema_count();
    if (i < 0 || i >= base + 7 + n_moe) return nullptr;
    if (i < base) return &kBwSchemas[i];
    const int j = i - base;
    if (j == 0) return ktqi_schema_at(0);
    if (j == 1) return ktqi_schema_at(1);
    if (j == 2) return ktqi_prep_schema();
    if (j == 3) return ktqi_rerank_schema();
    if (j == 4) return bw_embed_tq_schema();
    if (j == 5) return bw_embed_ktqi_schema();
    if (j == 6) return bw_embed_packed_schema();
    return ktqi_moe_schema_at(j - 7);
}

int rad_kernel_count(void) {
    return (int)(sizeof(kBwKernels) / sizeof(kBwKernels[0]));
}

const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kBwKernels[i];
}

int rad_kernel_collective(int i) {
    if (i < 0 || i >= rad_kernel_count()) return 0;
    const char* fam = kBwKernels[i].family;
    return (fam && std::strcmp(fam, "ar") == 0) ? 1 : 0;
}

}  /* extern "C" */
