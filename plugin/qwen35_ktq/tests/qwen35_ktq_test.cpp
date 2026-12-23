// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* qwen35_ktq_test.cpp -- Integration test proving the ktqi linears, Radiance block code structure (GDN,
 * AttnGated, MLP), and step execution: the main suite at world 1, plus test_ktqi's TP2 arm (the ktqi planes at
 * the rank's extents) and test_tp -- the whole container at TP2 / TP4 (the trunk sharded, ssm_ab / the R16 head /
 * the trellis table whole).
 */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG   /* the checks below are assert()s: keep them in a Release build (CMAKE_BUILD_TYPE=Release sets NDEBUG) */

#include "arch_fakes.h"
#include "ktqi_encoding.h"

/* The fakes' rad_weight_encoding answers an encoding by name but no checkpoint shape, and declare reads the GDN's
 * plain a/b extents from it (48 rows of n_embd at 27B): the plugin's calls go through this wrapper, which answers
 * V3_WEIGHTS' exact names as ktqi, a/b as plain bf16 [48, 5120] (a container of plain a / b, as every container
 * before the ssm_ab form), the routed build's plain bf16 shared expert (the block's dense arm over the same
 * normed input: the shared gate [1, n_embd], the stacked gate_up [2 n_ff, n_embd], down [n_embd, n_ff]) and
 * everything else as the fakes do. The GDN's fused a | b (ssm_ab) is absent unless listed. r16: the rows are
 * stored in R16 order (ktqi_encoding_make_r16; the head). bad_cb: a transform the read refuses, to drive the
 * codebook class of the routed refusals. i8: the entry is radiance's own rotated int8 (i8a8h: int8 codes, a bf16 scale a
 * (row, 128 of K), fwht128), served per tensor beside the ktqi weights (test_int8_records). */
struct V3Weight { const char* name; int m, cb, stacked; int64_t rows, cols; int r16 = 0; int bad_cb = 0; int i8 = 0; int legacy = 0; };
static const V3Weight* V3_WEIGHTS = nullptr;
static int N_V3 = 0;
static int EXPERTS_PLAIN = 0;   /* the routed build's refusal class: the experts' encoding answers plain bf16 */
static int PLAIN_AB = 0;   /* test_ab's refusal case: with it set, an ssm_ab's second encoding read answers plain */
static int AB_READS = 0;   /* ssm_ab reads since PLAIN_AB was set: the first two are the kernel options' survey (layers 0
                            * and 2, ktq_kernel_opts.h), the third the geometry pre-pass, then the block's */
static int64_t TEST_N_EMBD = 5120;
static int64_t TEST_N_HEAD_V = 48;
static int64_t TEST_N_FF_EXP = 1024;
static int64_t TEST_N_FF_SHEXP = 512;
static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out, int64_t* shape, uint32_t* rank) {
    for (int i = 0; source && i < N_V3; ++i)
        if (!std::strcmp(source, V3_WEIGHTS[i].name)) {
            if (PLAIN_AB && std::strstr(source, ".ssm_ab.") && ++AB_READS > 3) {
                /* the pre-pass mapped the layer from an ktqi answer, this read (the block's) is not one */
                *out = rad_enc_plain(RAD_BF16);
                if (shape) { shape[0] = V3_WEIGHTS[i].rows; shape[1] = V3_WEIGHTS[i].cols; }
                if (rank) *rank = 2;
                return RAD_OK;
            }
            if (shape) { shape[0] = V3_WEIGHTS[i].rows; shape[1] = V3_WEIGHTS[i].cols; }
            if (rank) *rank = 2;
            if (V3_WEIGHTS[i].i8) {
                *out = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
                rad_enc_copy_str(out->transform, "fwht128");
                return RAD_OK;
            }
            const int s = V3_WEIGHTS[i].r16 ? ktqi_encoding_make_r16(V3_WEIGHTS[i].m, V3_WEIGHTS[i].cb, V3_WEIGHTS[i].stacked,
                                                                     V3_WEIGHTS[i].rows, V3_WEIGHTS[i].cols, out)
                                           : ktqi_encoding_make(V3_WEIGHTS[i].m, V3_WEIGHTS[i].cb, V3_WEIGHTS[i].stacked,
                                                                  V3_WEIGHTS[i].rows, V3_WEIGHTS[i].cols, out);
            if (s == RAD_OK && V3_WEIGHTS[i].legacy)
                rad_enc_copy_str(out->scheme, KTQI_LEGACY_SCHEME);
            if (s == RAD_OK && V3_WEIGHTS[i].bad_cb)
                rad_enc_copy_str(out->transform, "fake/h128/k2.625");
            return s;
        }
    if (source && std::strstr(source, ".ssm_ab.")) return RAD_E_NOTFOUND;
    if (source && (std::strstr(source, ".ssm_a.") || std::strstr(source, ".ssm_b."))) {
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = TEST_N_HEAD_V; shape[1] = TEST_N_EMBD; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    /* the routed build's shared expert: plain bf16, the block's own dense arm over the same
     * normed input (a small weight stays dense; the ktqi routed experts read the bf16 input) */
    if (source && std::strstr(source, ".ffn_gate_up_shexp")) {
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = 2 * TEST_N_FF_SHEXP; shape[1] = TEST_N_EMBD; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && std::strstr(source, ".ffn_down_shexp")) {
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = TEST_N_EMBD; shape[1] = TEST_N_FF_SHEXP; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && std::strstr(source, ".ffn_gate_shexp")) {
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = 1; shape[1] = TEST_N_EMBD; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    /* the routed experts: ktqi records whole on the rank (the block's declare_ktqi answers the
     * encoding by the plugin name, the shape never asked; [2 n_ff, n_embd] gate_up stacked,
     * [n_embd, n_ff] down), plain bf16 where the refusal test wants it */
    if (source && std::strstr(source, ".ffn_gate_up_exps.")) {
        if (EXPERTS_PLAIN) {
            *out = rad_enc_plain(RAD_BF16);
        } else {
            ktqi_encoding_make(64, KTQI_CB_MAD, 1, 2 * TEST_N_FF_EXP, TEST_N_EMBD, out);
        }
        if (shape) { shape[0] = 2 * TEST_N_FF_EXP; shape[1] = TEST_N_EMBD; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && std::strstr(source, ".ffn_down_exps.")) {
        if (EXPERTS_PLAIN) {
            *out = rad_enc_plain(RAD_BF16);
        } else {
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, TEST_N_EMBD, TEST_N_FF_EXP, out);
        }
        if (shape) { shape[0] = TEST_N_EMBD; shape[1] = TEST_N_FF_EXP; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}
#define rad_weight_encoding test_weight_encoding
#include "../qwen35_ktq.cpp"
#undef rad_weight_encoding

/* The routed build of the same source, the engine's own two-CU shape (qwen35moe_ktq.cpp in the
 * real build): the wrappers and the fake builder shared, the namespaces apart so both builds'
 * statics sit in the one test mirror. The MoE block comes from the plugin's own copy
 * (rad_block_moe_q_ktq.h), not the radiance install the plugin pins. */
#undef QWEN35_KTQ_MOE
#undef QWEN35_KTQ_NS
#define rad_weight_encoding test_weight_encoding
#define QWEN35_KTQ_MOE 1
#define QWEN35_KTQ_NS qwen35moe_ktq
#include "../qwen35_ktq.cpp"
#undef QWEN35_KTQ_NS
#undef QWEN35_KTQ_MOE
#undef rad_weight_encoding

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

/* qwen35_ktq's head split (a replicated R16 head over the ranks, ktqi_abi.h version 9) gathers into the logits buffer;
 * the drafters' all_gathers write their own buffers. These count / find the drafters' alone. */
bool head_gather(const RadBuilder& b, const RecOp* o) {
    if (!o || o->op != "all_gather") return false;
    for (size_t i = 0; i < b.bufs.size(); ++i)   /* a buffer's id is its index + 1 */
        if (b.bufs[i].name == "logits")
            for (rad_buf w : o->writes) if (w == (rad_buf)(i + 1)) return true;
    return false;
}
int n_drafter_gathers(const RadBuilder& b) {
    int n = 0;
    for (const auto& o : b.ops) n += o.op == "all_gather" && !head_gather(b, &o);
    return n;
}
const RecOp* drafter_gather(const RadBuilder& b) {
    for (const auto& o : b.ops) if (o.op == "all_gather" && !head_gather(b, &o)) return &o;
    return nullptr;
}
int n_drafter_gathers_issued(const RadBuilder& b, const RadCtx& c) {
    int n = 0;
    for (const auto& i : c.issues) { const RecOp* o = b.op_of(i.op); n += o && o->op == "all_gather" && !head_gather(b, o); }
    return n;
}
const RecIssue* drafter_gather_issue(const RadBuilder& b, const RadCtx& c) {
    for (const auto& i : c.issues) { const RecOp* o = b.op_of(i.op); if (o && o->op == "all_gather" && !head_gather(b, o)) return &i; }
    return nullptr;
}

RadModelMeta make_qwen35_meta(int64_t n_layers = 64) {
    RadModelMeta m{};
    m.arch_id = "qwen35";
    m.name = "test-qwen35-27b";
    m.quant = "ktq";
    m.n_layers = n_layers;
    m.n_embd = 5120;
    m.n_ff = 17408;
    m.n_head = 24;
    m.n_head_kv = 4;
    m.head_dim = 256;
    m.n_vocab = 248320;
    m.rms_eps = 1e-6f;
    m.rope_theta = 1e7f;
    m.rope_scale = 1.0f;
    return m;
}

RadBuildCtx make_ctx(int rank = 0, int world = 1, int64_t max_tok = 128, int64_t max_ctx = 262144) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 1;
    c.max_ctx = max_ctx;
    return c;
}

/* Every projection weight of the model as an ktqi trellis (K4 = m 64, mad), the whole weight's extents (the record
 * plane goes whole to every slice: a tensor-parallel split of an ktqi weight is refused, test_ktqi). The GDN's 16
 * key / 48 value heads of 128 dims and the attention interval 4 are the meta's absent-key defaults. V3_WEIGHTS points
 * at the result for the wrapper; the names outlive the table. */
static std::vector<std::string> V3_ALL_NAMES;
static std::vector<V3Weight> V3_ALL;
static void reg_all_ktqi(const RadModelMeta& m, bool with_head = true, bool with_mtp_head = false,
                          int64_t head_ff = 0) {
    V3_ALL.clear(); V3_ALL_NAMES.clear();
    V3_ALL_NAMES.reserve((size_t)m.n_layers * 7 + 2);
    const int64_t ne = m.n_embd, nf = m.n_ff;
    const int64_t qd = m.n_head * m.head_dim, kvd = m.n_head_kv * m.head_dim;
    const int64_t kh = 16 * 128, vh = TEST_N_HEAD_V * 128;   /* the GDN's k / v dims */
    auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int stacked) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        V3_ALL_NAMES.push_back(nm);
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, stacked, rows, cols });
    };
    /* the MTP head's rows ride the virtual layer = n_layers (the recipe's naming): a
     * full-attention layer's entries at that index and its own feed-forward at the model's width
     * (head_ff > 0 drives the refusal test's mismatched head) */
    const int last = (int)m.n_layers - 1 + (with_mtp_head ? 1 : 0);
    for (int l = 0; l <= last; ++l) {
        const bool head = l == (int)m.n_layers;
        const int64_t hf = head ? (head_ff > 0 ? head_ff : nf) : nf;
        if (head || rad::arch::is_full_attention(l, 4)) {
            add("blk.%d.attn_qg.weight", l, 2 * qd, ne, 0);
            add("blk.%d.attn_k.weight", l, kvd, ne, 0);
            add("blk.%d.attn_v.weight", l, kvd, ne, 0);
            add("blk.%d.attn_output.weight", l, ne, qd, 0);
        } else {
            add("blk.%d.ssm_qkv.weight", l, 2 * kh + vh, ne, 0);
            add("blk.%d.ssm_z.weight", l, vh, ne, 0);
            add("blk.%d.ssm_out.weight", l, ne, vh, 0);
        }
        add("blk.%d.ffn_gate_up.weight", l, 2 * hf, ne, 1);
        add("blk.%d.ffn_down.weight", l, ne, hf, 0);
    }
    if (with_mtp_head) {
        V3_ALL_NAMES.push_back("mtp.fc.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, 0, ne, 2 * ne });
    }
    if (with_head) {
        V3_ALL_NAMES.push_back("output.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, 0, m.n_vocab, ne });
    }
    V3_WEIGHTS = V3_ALL.data(); N_V3 = (int)V3_ALL.size();
}

void test_64_layers_declare_and_blocks() {
    printf("[TEST] Checking full 64-layer declaration with derived Radiance blocks and KTQ op...\n");
    RadBuilder b{};
    RadModelMeta m = make_qwen35_meta(64);
    RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);

    /* Every projection weight an ktqi trellis (whole-weight extents) */
    reg_all_ktqi(m);

    int res = qwen35_ktq::declare(&b, &m, &ctx);
    assert(res == RAD_OK);

    /* Verify Radiance blocks declared their intrinsic ops:
     * - GDN: gdn_conv_prep, gdn_kkt_solve, gdn_chunk_scan, gdn_gated_rmsnorm, gdn_conv_update, gdn_recurrent_update
     * - AttnGated: attn_paged, kv_store, sigmoid, mul, rmsnorm
     * - Projections: ktqi_dense
     */
    int ktq_op_count = 0;
    int gdn_prep_count = 0;
    int gdn_scan_count = 0;
    int gdn_recur_count = 0;
    int attn_paged_count = 0;
    int sigmoid_count = 0;

    for (const auto& op : b.ops) {
        if (op.op == qwen35_ktq::kKtqiDenseOp) {
            ktq_op_count++;
            long long N = 0, K = 0;
            for (const auto& p : op.p) {
                if (p.key == "N") N = p.ival;
                if (p.key == "K") K = p.ival;
            }
            /* 128-alignment assertion */
            assert(N % 128 == 0);
            assert(K % 128 == 0);
        } else if (op.op == "gdn_conv_prep") {
            gdn_prep_count++;
        } else if (op.op == "gdn_chunk_scan") {
            gdn_scan_count++;
        } else if (op.op == "gdn_recurrent_update") {
            gdn_recur_count++;
        } else if (op.op == "attn_paged") {
            attn_paged_count++;
        } else if (op.op == "sigmoid") {
            sigmoid_count++;
        }
    }

    /* 48 GDN layers and 16 Full Attn layers */
    assert(gdn_prep_count == 48);
    assert(gdn_scan_count == 48);
    assert(gdn_recur_count == 48);
    assert(attn_paged_count == 16);
    assert(sigmoid_count == 16);

    /*
     * Projections declared via ktqi_dense:
     * - 16 Attn layers * 4 linears (qg, k, v, o) = 64
     * - 48 GDN layers * 3 linears (in, z, out) = 144
     * - 64 MLP layers * 2 linears (gate_up stacked, down) = 128
     * - 1 LM Head linear = 1
     * Total = 64 + 144 + 128 + 1 = 337 ktqi_dense ops (the model's 337 linears).
     */
    if (ktq_op_count != 337) fprintf(stderr, "ktqi_dense ops: %d\n", ktq_op_count);
    assert(ktq_op_count == 337);
    printf("  -> OK (Verified 48 GDN blocks with conv/recurrence, 16 AttnGated blocks with RoPE/sigmoid, 337 %s ops)\n",
           qwen35_ktq::kKtqiDenseOp);
}

void test_step_execution_and_ordering() {
    printf("[TEST] Checking step execution across GDN and AttnGated blocks...\n");
    RadBuilder b{};
    RadModelMeta m = make_qwen35_meta(4);
    RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);

    reg_all_ktqi(m);

    int res = qwen35_ktq::declare(&b, &m, &ctx);
    assert(res == RAD_OK);

    RadCtx c{};
    c.rank = 0;
    int32_t fake_toks[16] = {0};
    int32_t fake_out[1] = {0};
    int32_t fake_cu[3] = {0, 16, 16};
    RadBatch batch{};
    batch.n_tok = 16;
    batch.n_seq = 1;
    batch.n_out = 1;
    batch.token_ids = fake_toks;
    batch.out_ids = fake_out;
    batch.cu_seqlens = fake_cu;

    qwen35_ktq::step(&c, &batch);
    assert(c.issues.size() > 0);

    /* Verify op issues: GDN chunk scan & recurrent update, attn_paged, and ktqi_dense */
    bool saw_gdn = false;
    bool saw_attn = false;
    bool saw_ktq = false;

    for (const auto& issue : c.issues) {
        const auto* op_desc = b.op_of(issue.op);
        if (!op_desc) continue;
        if (op_desc->op == "gdn_chunk_scan" || op_desc->op == "gdn_conv_prep") saw_gdn = true;
        if (op_desc->op == "attn_paged") saw_attn = true;
        if (op_desc->op == qwen35_ktq::kKtqiDenseOp) saw_ktq = true;
    }
    assert(saw_gdn);
    assert(saw_attn);
    assert(saw_ktq);
    printf("  -> OK (Verified execution of block ops and %s projections in step)\n", qwen35_ktq::kKtqiDenseOp);
}

} /* namespace */

/* The weights' activation modes: ktq.act.<weight> metadata keys reach the op as "act" (f16 where absent), and a
 * value that is not a mode refuses the declaration, as does a shared-input group (ssm qkv / z here) given two modes. */
void test_act_modes() {
    printf("[TEST] Checking per-weight activation modes (ktq.act.* metadata -> op parameter act)...\n");
    RadModelMeta m = make_qwen35_meta(4);
    const char* keys[] = { "ktq.act.blk.3.ffn_down.weight", "ktq.act.blk.0.ssm_qkv.weight", "ktq.act.blk.0.ssm_z.weight" };
    const char* vals[] = { "a8g128", "a8t", "a8t" };
    m.n_kv = 3; m.kv_key = keys; m.kv_val = vals;
    RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
    reg_all_ktqi(m);
    {
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        int n = 0, n_a8g = 0, n_a8t = 0, n_f16 = 0;
        for (const auto& op : b.ops) {
            if (op.op != qwen35_ktq::kKtqiDenseOp) continue;
            ++n;
            std::string act;
            for (const auto& p : op.p) if (p.key == "act") act = p.sval;
            const std::string w = b.weights[op.w[0] - 1].name;   /* the record plane: "<weight>.record" */
            if (w == "blk.3.ffn_down.weight.record") { assert(act == "a8g128"); ++n_a8g; }
            else if (w == "blk.0.ssm_qkv.weight.record" || w == "blk.0.ssm_z.weight.record") { assert(act == "a8t"); ++n_a8t; }
            else { assert(act == "f16"); ++n_f16; }
        }
        assert(n_a8g == 1 && n_a8t == 2 && n_f16 == n - 3);
        printf("  -> OK (%d ktqi_dense ops: 1 a8g128, 2 a8t, %d f16)\n", n, n_f16);
    }
    {
        const char* mixed[] = { "a8g128", "a8t", "a8g256" };   /* ssm qkv a8t, ssm z a8g256: one group, three modes */
        m.kv_val = mixed;
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) != RAD_OK);
        printf("  -> OK (a shared-input group with two modes refused)\n");
    }
    {
        const char* bad[] = { "a8g100", "a8t", "a8t" };
        m.kv_val = bad;
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) != RAD_OK);
        printf("  -> OK (a8g100 refused)\n");
    }
}

/* The trunk (and the head) as ktqi weights: each declares its record plane (u32 [rows/16, (cols/16) m/2], a stacked
 * weight's row parts in 16-row groups) and an ktqi_dense op with rate / codebook / act and no dtype; at TP2 the
 * planes are the rank's extents. */
void test_ktqi() {
    printf("[TEST] Checking ktqi (KTQ) weights: the rates in 1/8 steps, their record planes, TP2 at the rank's extents...\n");
    /* four rates beside the K4 default, on an otherwise all-K4 trunk */
    static const V3Weight v3[] = {
        { "blk.0.ffn_down.weight", 40, KTQI_CB_MAD, 0, 5120, 17408 },            /* K2.5 */
        { "blk.0.ffn_gate_up.weight", 36, KTQI_CB_MAD, 1, 34816, 5120 },        /* K2.25, stacked */
        { "blk.3.attn_qg.weight", 8, KTQI_CB_MAD, 0, 12288, 5120 },            /* K0.5 */
        { "blk.1.ssm_out.weight", 100, KTQI_CB_MAD, 0, 5120, 6144 },           /* K6.25 */
    };
    RadModelMeta m = make_qwen35_meta(4);
    reg_all_ktqi(m);
    for (int i = 0; i < 4; ++i)
        for (auto& w : V3_ALL)
            if (std::strcmp(w.name, v3[i].name) == 0) { w.m = v3[i].m; w.cb = v3[i].cb; }
    {
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        int ni = 0, seen = 0;
        for (const auto& op : b.ops) {
            if (op.op != qwen35_ktq::kKtqiDenseOp) continue;
            ++ni;
            std::string rate, cb, act;
            bool dtype = false;
            for (const auto& p : op.p) {
                if (p.key == "rate") rate = p.sval;
                if (p.key == "codebook") cb = p.sval;
                if (p.key == "act") act = p.sval;
                if (p.key == "dtype") dtype = true;
            }
            assert(!dtype && act == "f16");
            const auto& rec = b.weights[op.w[0] - 1];
            for (int i = 0; i < 4; ++i) {
                if (rec.name != std::string(v3[i].name) + ".record") continue;
                ++seen;
                char want[16];
                assert(rate == ktqi_rate_str(v3[i].m, want) && cb == ktqi_codebook_name(v3[i].cb));
                assert(rec.d.dtype == RAD_U32 && rec.d.rank == 2 && rec.d.shape[0] == v3[i].rows / 16 &&
                       rec.d.shape[1] == ktqi_row_words(v3[i].cols, v3[i].m));
                assert(rec.d.planes && !std::strcmp(rec.d.planes, "record"));
                for (int j = 0; j < (int)rec.d.n_row_parts; ++j) assert(rec.d.row_parts[j] * 16 == m.n_ff);
                assert(op.w.size() == (size_t)(v3[i].stacked ? 4 : 3));
            }
        }
        assert(ni == 22 && seen == 4);   /* the 21 trunk weights + the head, all ktqi; the four rates kept */
        printf("  -> OK (22 ktqi_dense ops: the four rates 0.5 / 2.25 / 2.5 / 6.25 beside K4, every record plane)\n");
    }
    {
        /* TP2: the same container serves sharded -- the loader cuts each plane in its own elements (the record by
         * 16-row groups, the scales along their axis), so the declarations are the rank's extents: a row shard's
         * record [rows / 2 / 16, words(K)] with the suh whole and the svh halved, a column shard's record
         * [rows / 16, words(K / 2)] with the suh halved and the svh whole. */
        RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        auto recw = [&](const char* n) -> const RecWeight* {
            for (const auto& w : b.weights) if (w.name == n) return &w;
            return nullptr;
        };
        {   /* ffn_down: column shard, [5120, 17408] -> the rank's K 8704 */
            const RecWeight* c = recw("blk.0.ffn_down.weight.record");
            assert(c && c->d.shard == RAD_SHARD_COL && c->d.shape[0] == 5120 / 16 &&
                   c->d.shape[1] == ktqi_row_words(8704, 40));
            const RecWeight* s = recw("blk.0.ffn_down.weight.suh");
            const RecWeight* v = recw("blk.0.ffn_down.weight.svh");
            assert(s && s->d.shard == RAD_SHARD_COL && s->d.shape[1] == 8704 &&
                   v && v->d.shard == RAD_SHARD_NONE && v->d.shape[0] == 5120);
        }
        {   /* ffn_gate_up: row shard in two parts, [34816, 5120] -> the rank's 17408 rows (8704 a part) */
            const RecWeight* c = recw("blk.0.ffn_gate_up.weight.record");
            assert(c && c->d.shard == RAD_SHARD_ROW && c->d.n_row_parts == 2 && c->d.row_parts[0] == 8704 / 16 &&
                   c->d.shape[0] == 17408 / 16 && c->d.shape[1] == ktqi_row_words(5120, 36));
            const RecWeight* s = recw("blk.0.ffn_gate_up.weight.suh");
            const RecWeight* v = recw("blk.0.ffn_gate_up.weight.svh");
            assert(s && s->d.shard == RAD_SHARD_NONE && s->d.shape[1] == 5120 &&
                   v && v->d.shard == RAD_SHARD_ROW && v->d.n_row_parts == 2 && v->d.row_parts[0] == 8704 &&
                   v->d.shape[0] == 17408);
        }
        {   /* attn_qg: row shard, [12288, 5120] -> 6144 rows */
            const RecWeight* c = recw("blk.3.attn_qg.weight.record");
            assert(c && c->d.shard == RAD_SHARD_ROW && c->d.shape[0] == 6144 / 16 &&
                   c->d.shape[1] == ktqi_row_words(5120, 8));
        }
        {   /* ssm_out: column shard, [5120, 6144] -> the rank's K 3072 */
            const RecWeight* c = recw("blk.1.ssm_out.weight.record");
            assert(c && c->d.shard == RAD_SHARD_COL && c->d.shape[0] == 5120 / 16 &&
                   c->d.shape[1] == ktqi_row_words(3072, 100));
        }
        {   /* ssm_qkv: row shard in three parts, [10240, 5120] -> the rank's 5120 rows, a slice of each of q / k / v */
            const RecWeight* c = recw("blk.1.ssm_qkv.weight.record");
            assert(c && c->d.shard == RAD_SHARD_ROW && c->d.n_row_parts == 3 && c->d.row_parts[0] == 1024 / 16 &&
                   c->d.row_parts[1] == 1024 / 16 && c->d.row_parts[2] == 3072 / 16 && c->d.shape[0] == 5120 / 16 &&
                   c->d.shape[1] == ktqi_row_words(5120, 64));
            const RecWeight* v = recw("blk.1.ssm_qkv.weight.svh");
            assert(v && v->d.shard == RAD_SHARD_ROW && v->d.n_row_parts == 3 && v->d.row_parts[0] == 1024 &&
                   v->d.row_parts[1] == 1024 && v->d.row_parts[2] == 3072 && v->d.shape[0] == 5120);
        }
        int nsh = 0;
        for (const auto& o : b.ops) if (o.op == "all_reduce" && o.resolved) ++nsh;
        assert(nsh == 9);   /* 3 GDN out + 1 attention o + 4 MLP down, plus the row-sharded bf16 embed (this test's table) */
        printf("  -> OK (TP2: the ktqi planes declared at the rank's extents, record cut by 16-row groups, 9 all_reduces)\n");
    }
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

/* AQ (ktqi_abi.h version 3): every trunk weight ktqi a8g128 mad (the one codebook).
 * Declared: one ktqi_actq a producer site (GDN norm -> qkv / z with h; attention norm -> qg / k / v; gate mul -> o; MLP
 * norm -> gate_up; silu_mul -> down), each consumer's aq_plane / aq_planes, the shared buffer once at the widest row.
 * A step of 16 rows issues as before; one of 1024 rows issues the sites in place of their producers and the consumers
 * with the aq operand. The step lint is clean over both. The aq_off pin declares none. The step's fusions are off here
 * (the fuse_off pin at every fusion: the counts are the unfused chain's); test_fuse has them with AQ. */
void test_aq() {
    printf("[TEST] Checking AQ: producer sites, consumers' planes, steps at 16 and 1024 rows...\n");
    qwen35_ktq::ktq_test_pins().fuse_off = 0xF;
    static std::vector<V3Weight> v3;
    static std::vector<std::string> names, keys_s;
    static std::vector<const char*> keys, vals;
    v3.clear(); names.clear(); keys_s.clear(); keys.clear(); vals.clear();
    names.reserve(64);
    auto add = [&](const char* fmt, int l) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        names.push_back(nm);
        keys_s.push_back(std::string("ktq.act.") + nm);
    };
    struct Sh { const char* fmt; int64_t rows, cols; int stacked; };
    const Sh gdn[] = { { "blk.%d.ssm_qkv.weight", 10240, 5120, 0 }, { "blk.%d.ssm_z.weight", 6144, 5120, 0 },
                       { "blk.%d.ssm_out.weight", 5120, 6144, 0 } };
    const Sh att[] = { { "blk.%d.attn_qg.weight", 12288, 5120, 0 }, { "blk.%d.attn_k.weight", 1024, 5120, 0 },
                       { "blk.%d.attn_v.weight", 1024, 5120, 0 }, { "blk.%d.attn_output.weight", 5120, 6144, 0 } };
    const Sh mlp[] = { { "blk.%d.ffn_gate_up.weight", 34816, 5120, 1 }, { "blk.%d.ffn_down.weight", 5120, 17408, 0 } };
    std::vector<std::pair<const Sh*, int>> all;
    for (int l = 0; l < 4; ++l) {
        if (l == 3) for (const Sh& x : att) all.push_back({ &x, l });
        else for (const Sh& x : gdn) all.push_back({ &x, l });
        for (const Sh& x : mlp) all.push_back({ &x, l });
    }
    for (auto& e : all) add(e.first->fmt, e.second);
    for (size_t i = 0; i < all.size(); ++i) {
        const Sh& x = *all[i].first;
        v3.push_back({ names[i].c_str(), 64, KTQI_CB_MAD, x.stacked, x.rows, x.cols });
        keys.push_back(keys_s[i].c_str());
        vals.push_back("a8g128");
    }
    V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
    RadModelMeta m = make_qwen35_meta(4);
    m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();
    RadBuildCtx ctx = make_ctx(0, 1, 4096, 262144);
    RadBuilder b{};
    assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);

    auto pint = [](const RecOp& op, const char* k, long long dflt) {
        for (const auto& p : op.p) if (p.key == k) return (long long)p.ival;
        return dflt;
    };
    auto pstr = [](const RecOp& op, const char* k) {
        for (const auto& p : op.p) if (p.key == k) return p.sval;
        return std::string();
    };
    /* the sites (every trunk weight mad, so every layer's gate_up is served by AQ): 4 layers' gate_up norms, 3 GDN and 1
     * attention norms, layer 3's gate mul, and 4 silu_mul (down); single-consumer pre=none ssm_out skips AQ. */
    int n_site = 0, n_xb_site = 0, n_rms = 0, n_silu = 0, n_mul = 0;
    for (const auto& op : b.ops) {
        if (op.op != KTQI_OP_ACTQ) continue;
        if (pstr(op, "form") == "xb") { ++n_xb_site; continue; }
        ++n_site;
        const std::string pre = pstr(op, "pre");
        const long long pl = pint(op, "planes", 0);
        assert(op.w.size() == (size_t)(KTQI_AQ_MAX_PLANES + (pre == "rmsnorm" ? 1 : 0)));
        if (pre == "rmsnorm") { ++n_rms; assert(pl == 2 || pl == 3); assert(pint(op, "K", 0) == 5120); }
        else if (pre == "silu_mul") { ++n_silu; assert(pl == 1 && pint(op, "K", 0) == 17408); }
        else if (pre == "mul") { ++n_mul; assert(pl == 1 && pint(op, "K", 0) == 6144); }
        else assert(0);
        for (size_t i = (size_t)pl; i < KTQI_AQ_MAX_PLANES; ++i) assert(op.w[i] == op.w[0]);   /* s0 stands in for the absent planes */
    }
    assert(n_rms == 3 + 1 + 4 && n_silu == 4 && n_mul == 1 && n_site == 13 && n_xb_site == 13);
    /* the consumers' planes */
    int n_aq = 0, n_plain = 0;
    for (const auto& op : b.ops) {
        if (op.op != qwen35_ktq::kKtqiDenseOp) continue;
        const std::string w = b.weights[op.w[0] - 1].name;
        const long long p0 = pint(op, "aq_plane", -1), np = pint(op, "aq_planes", 0);
        if (np == 0) { ++n_plain; continue; }
        ++n_aq;
        if (w.find("attn_qg") != std::string::npos) assert(p0 == 0 && np == 3);
        else if (w.find("attn_k.") != std::string::npos) assert(p0 == 1 && np == 3);
        else if (w.find("attn_v.") != std::string::npos) assert(p0 == 2 && np == 3);
        else if (w.find("ssm_qkv") != std::string::npos) assert(p0 == 0 && np == 2);
        else if (w.find("ssm_z") != std::string::npos) assert(p0 == 1 && np == 2);
        else if (w.find("gate_up") != std::string::npos) assert(p0 == 0 && np == 2);
        else assert(p0 == 0 && np == 1);   /* down, o */
    }
    assert(n_aq == 18 && n_plain == 3);   /* 18 trunk ktqi weights on AQ; 3 GDN ssm_out stay plain */
    int n_aqbuf = 0;
    for (const auto& bf : b.bufs)
        if (bf.name == "aq") {
            ++n_aqbuf;
            assert(bf.d.dtype == RAD_U8 && bf.d.shape[0] == 4096 && bf.d.shape[1] == ktqi_aq_row_bytes(17408, 1));
        }
    assert(n_aqbuf == 1);

    auto run = [&](int64_t T, RadCtx& c) {
        static std::vector<int32_t> toks;
        toks.assign((size_t)T, 0);
        static int32_t out1[1] = { 0 };
        static int32_t cu[3];
        cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
        c.rank = 0;
        RadBatch batch{};
        batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
        qwen35_ktq::step(&c, &batch);
    };
    auto count = [&](const RadCtx& c, const char* opn, int* with_aq) {
        int n = 0;
        if (with_aq) *with_aq = 0;
        for (const auto& is : c.issues) {
            const auto* d = b.op_of(is.op);
            if (!d || d->op != opn) continue;
            ++n;
            if (with_aq && is.opd.size() > 6 && is.opd[6].kind == RAD_OPK_BUF) ++*with_aq;
        }
        return n;
    };
    {
        RadCtx c{};
        run(16, c);
        int wa = 0;
        assert(count(c, KTQI_OP_ACTQ, nullptr) == 0);
        assert(count(c, qwen35_ktq::kKtqiDenseOp, &wa) == 21 && wa == 0);   /* the 21 trunk weights; the head is bf16 */
        assert(count(c, "silu_mul", nullptr) == 4);
        const auto lint = lint_step(b, { &c });
        assert(report_lint(lint) == 0);
        printf("  -> OK (16 rows: no ktqi_actq, 21 ktqi_dense without aq, lint clean)\n");
    }
    {
        RadCtx c{};
        run(1024, c);
        int wa = 0;
        assert(count(c, KTQI_OP_ACTQ, nullptr) == 13);
        assert(count(c, qwen35_ktq::kKtqiDenseOp, &wa) == 21 && wa == 18);   /* 18 trunk weights on AQ; 3 ssm_out plain */
        assert(count(c, "silu_mul", nullptr) == 0 && count(c, "mul", nullptr) == 0);
        const int n_norm = count(c, "rmsnorm", nullptr);
        RadCtx c16{};
        run(16, c16);
        assert(n_norm == count(c16, "rmsnorm", nullptr) - 8);   /* the 8 norm sites are AQ's producers */
        const auto lint = lint_step(b, { &c });
        assert(report_lint(lint) == 0);
        printf("  -> OK (1024 rows: 13 ktqi_actq in place of 8 norms, 4 silu_mul, 1 mul; 18 of 21 ktqi_dense on aq; lint "
               "clean)\n");
    }
    {
        qwen35_ktq::ktq_test_pins().aq_off = true;
        RadBuilder b0{};
        assert(qwen35_ktq::declare(&b0, &m, &ctx) == RAD_OK);
        qwen35_ktq::ktq_test_pins().aq_off = false;
        for (const auto& op : b0.ops) assert(op.op != KTQI_OP_ACTQ && pint(op, "aq_planes", 0) == 0);
        for (const auto& bf : b0.bufs) assert(bf.name != "aq");
        printf("  -> OK (aq_off pin: no site, no aq buffer)\n");
    }
    {
        RadBuilder b1{};
        b1.undeclared.insert(KTQI_OP_ACTQ);   /* an ktqi from before version 3 */
        assert(qwen35_ktq::declare(&b1, &m, &ctx) == RAD_OK);
        for (const auto& op : b1.ops) assert(op.op != KTQI_OP_ACTQ && pint(op, "aq_planes", 0) == 0);
        printf("  -> OK (no ktqi_actq in the vocabulary: the producers as before)\n");
    }
    qwen35_ktq::ktq_test_pins().fuse_off = 0;
    /* an ktqi_actq issue with the residual add (ktqi version 5: param res 1) */
    auto is_res = [&](const RadBuilder& bb, const RadCtx& c, const char* form) {
        int n = 0;
        for (const auto& is : c.issues) {
            const auto* d = bb.op_of(is.op);
            n += d && d->op == KTQI_OP_ACTQ && pint(*d, "res", 0) == 1 && pstr(*d, "form") == form;
        }
        return n;
    };
    {   /* with the step's fusions (test_fuse): the add inside each AQ site but the first (actq's res), inside add_rmsnorm
         * where the norm is a plain one (the final norm, every norm at 16 rows) */
        RadBuilder b4{};
        assert(qwen35_ktq::declare(&b4, &m, &ctx) == RAD_OK);
        auto n4 = [&](const RadCtx& c, const char* opn) {
            int n = 0;
            for (const auto& is : c.issues) { const auto* d = b4.op_of(is.op); n += d && d->op == opn; }
            return n;
        };
        for (int64_t T : { (int64_t)1024, (int64_t)16 }) {
            static std::vector<int32_t> toks;
            toks.assign((size_t)T, 0);
            static int32_t out1[1] = { 0 };
            static int32_t cu[3];
            cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
            RadCtx c{};
            c.rank = 0;
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
            batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
            qwen35_ktq::step(&c, &batch);
            if (T == 1024) assert(n4(c, "add") == 0 && n4(c, "add_rmsnorm") == 1 && n4(c, KTQI_OP_ACTQ) == 13 &&
                                  is_res(b4, c, "") == 7);
            else           assert(n4(c, "add") == 0 && n4(c, "add_rmsnorm") == 8 && n4(c, KTQI_OP_ACTQ) == 0);
            assert(report_lint(lint_step(b4, { &c })) == 0);
        }
        printf("  -> OK (with the fusions: 1024 rows no add alone, 7 sites with the add + 1 add_rmsnorm, 16 rows 8 "
               "add_rmsnorm)\n");
    }
    {   /* mad consumers (version 4): at 1 row the sites issue their xb op, so the fusions leave them the norm (with the
         * add: version 5's xb form with res) and the gate's product as at 1024 rows (sigmoid then the site); 2 rows are
         * past the band: no site, 8 add_rmsnorm, act_mul */
        std::vector<V3Weight> v3m(v3);
        V3_WEIGHTS = v3m.data();
        RadBuilder b5{};
        qwen35_ktq::ktq_test_pins().aq_xb_off = false;   /* decode-band xb sites are on by default */
        assert(qwen35_ktq::declare(&b5, &m, &ctx) == RAD_OK);
        int n_xb = 0, n_xb_res = 0, n_res = 0;   /* the 7 rmsnorm sites have both forms with the add (version 5) too */
        for (const auto& op : b5.ops) {
            if (op.op != KTQI_OP_ACTQ) continue;
            const bool xb = pstr(op, "form") == "xb", res = pint(op, "res", 0) == 1;
            n_xb += xb && !res; n_xb_res += xb && res; n_res += !xb && res;
        }
        /* layer 1's gate_up is an AQ site now (mad, after a residual add): one more site, so one more op in each class (the
         * xb form without res from declare, the xb and plain forms with res from declare_res) */
        assert(n_xb == 13 && n_xb_res == 8 && n_res == 8);
        auto n5 = [&](const RadCtx& c, const char* opn) {
            int n = 0;
            for (const auto& is : c.issues) { const auto* d = b5.op_of(is.op); n += d && d->op == opn; }
            return n;
        };
        for (int64_t T : { (int64_t)1, (int64_t)2 }) {
            static std::vector<int32_t> toks;
            toks.assign((size_t)T, 0);
            static int32_t out1[1] = { 0 };
            static int32_t cu[3];
            cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
            RadCtx c{};
            c.rank = 0;
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
            batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
            qwen35_ktq::step(&c, &batch);
            if (T == 1) assert(n5(c, "add") == 0 && n5(c, "add_rmsnorm") == 1 && n5(c, KTQI_OP_ACTQ) == 13 &&
                               is_res(b5, c, "xb") == 7 && n5(c, "sigmoid") == 1 && n5(c, "act_mul") == 0 &&
                               n5(c, "mul") == 0);
            else        assert(n5(c, "add") == 0 && n5(c, "add_rmsnorm") == 8 && n5(c, KTQI_OP_ACTQ) == 0 &&
                               n5(c, "sigmoid") == 0 && n5(c, "act_mul") == 1);
            assert(report_lint(lint_step(b5, { &c })) == 0);
        }
        printf("  -> OK (mad, with the fusions: 1 row 7 xb sites with the add + 1 add_rmsnorm, no add alone, the gate's "
               "sigmoid then o's site; 2 rows 8 add_rmsnorm, 1 act_mul)\n");
    }
    {   /* TP2 (ktq_fuse.h ar_rmsnorm): at rows no AQ site takes (2) each trunk all-reduce goes into the next norm, the
         * add and the norm as one ar_rmsnorm, the last one into the final norm's; where the sites take the rows (1 row:
         * xb, 1024: A8) the blocks' all-reduces stay alone and only the final norm's folds */
        V3_WEIGHTS = v3.data();
        RadBuilder b6{};
        RadBuildCtx ctx2 = make_ctx(0, 2, 4096, 262144);
        assert(qwen35_ktq::declare(&b6, &m, &ctx2) == RAD_OK);
        auto n6 = [&](const RadCtx& c, const char* opn) {
            int n = 0;
            for (const auto& is : c.issues) { const auto* d = b6.op_of(is.op); n += d && d->op == opn; }
            return n;
        };
        for (int64_t T : { (int64_t)1, (int64_t)2, (int64_t)1024 }) {
            static std::vector<int32_t> toks;
            toks.assign((size_t)T, 0);
            static int32_t out1[1] = { 0 };
            static int32_t cu[3];
            cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
            RadCtx c{};
            c.rank = 0;
            c.world = 2;
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
            batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
            qwen35_ktq::step(&c, &batch);
            const int n_ar = n6(c, "all_reduce"), n_arn = n6(c, "ar_rmsnorm");
            /* + the embedding's own all-reduce (the vocab-sharded table), which no norm takes */
            if (T == 2) assert(n_ar == 1 && n_arn == 8);
            else        assert(n_ar == 1 + 7 && n_arn == 1);
            assert(n6(c, "add") == 0 && n6(c, "add_rmsnorm") == 0);
            assert(report_lint(lint_step(b6, { &c })) == 0);
        }
        printf("  -> OK (TP2: 2 rows 8 ar_rmsnorm, only the embedding's all_reduce alone; 1 / 1024 rows 7 trunk all_reduce "
               "+ the final norm's ar_rmsnorm)\n");
    }
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

/* The model's kernel options (ktq_kernel_opts.h) at declare: test_aq's trunk (every weight ktqi a8g128 mad) at K4 and
 * at K6. K4 (4.00 bpw surveyed, under qwen35_ktq's 5.1): every ktqi_dense declaration carries int8_verify 1 and a
 * 17-row step issues the 13 AQ sites (from KTQI_AQ_I8V_MIN_ROWS rows) with 18 consumers on aq; 16 rows none. K6: every
 * declaration int8_verify 0, no site below KTQI_AQ_MIN_ROWS (17 and 128 rows), the sites at 129. The environment does
 * not move it (KTQI_INT8_VERIFY=1 set at K6). The fusions are off (the fuse_off pin), as in test_aq. */
void test_kernel_opts() {
    printf("[TEST] Checking the kernel options: int8_verify by the surveyed rate, the AQ sites' rows...\n");
    qwen35_ktq::ktq_test_pins().fuse_off = 0xF;
    static std::vector<V3Weight> v3;
    static std::vector<std::string> names, keys_s;
    static std::vector<const char*> keys, vals;
    struct Sh { const char* fmt; int64_t rows, cols; int stacked; };
    const Sh gdn[] = { { "blk.%d.ssm_qkv.weight", 10240, 5120, 0 }, { "blk.%d.ssm_z.weight", 6144, 5120, 0 },
                       { "blk.%d.ssm_out.weight", 5120, 6144, 0 } };
    const Sh att[] = { { "blk.%d.attn_qg.weight", 12288, 5120, 0 }, { "blk.%d.attn_k.weight", 1024, 5120, 0 },
                       { "blk.%d.attn_v.weight", 1024, 5120, 0 }, { "blk.%d.attn_output.weight", 5120, 6144, 0 } };
    const Sh mlp[] = { { "blk.%d.ffn_gate_up.weight", 34816, 5120, 1 }, { "blk.%d.ffn_down.weight", 5120, 17408, 0 } };
    auto pint = [](const RecOp& op, const char* k, long long dflt) {
        for (const auto& p : op.p) if (p.key == k) return (long long)p.ival;
        return dflt;
    };
    auto pstr = [](const RecOp& op, const char* k) {
        for (const auto& p : op.p) if (p.key == k) return p.sval;
        return std::string();
    };
    for (const int rate : { 64, 96 }) {
        v3.clear(); names.clear(); keys_s.clear(); keys.clear(); vals.clear();
        names.reserve(64);
        std::vector<std::pair<const Sh*, int>> all;
        for (int l = 0; l < 4; ++l) {
            if (l == 3) for (const Sh& x : att) all.push_back({ &x, l });
            else for (const Sh& x : gdn) all.push_back({ &x, l });
            for (const Sh& x : mlp) all.push_back({ &x, l });
        }
        for (auto& e : all) {
            char nm[96];
            std::snprintf(nm, sizeof nm, e.first->fmt, e.second);
            names.push_back(nm);
            keys_s.push_back(std::string("ktq.act.") + nm);
        }
        for (size_t i = 0; i < all.size(); ++i) {
            const Sh& x = *all[i].first;
            v3.push_back({ names[i].c_str(), rate, KTQI_CB_MAD, x.stacked, x.rows, x.cols });
            keys.push_back(keys_s[i].c_str());
            vals.push_back("a8g128");
        }
        V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
        RadModelMeta m = make_qwen35_meta(4);
        m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();
        RadBuildCtx ctx = make_ctx(0, 1, 4096, 262144);
        {
            const int want = rate == 64;
            if (!want) setenv("KTQI_INT8_VERIFY", "1", 1);
            RadBuilder b{};
            assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
            unsetenv("KTQI_INT8_VERIFY");
            int n_dense = 0;
            for (const auto& op : b.ops) {
                if (op.op != qwen35_ktq::kKtqiDenseOp) continue;
                ++n_dense;
                assert(pint(op, "int8_verify", -1) == want);
            }
            assert(n_dense == 21);
            auto run = [&](int64_t T, int* n_actq, int* with_aq) {
                static std::vector<int32_t> toks;
                toks.assign((size_t)T, 0);
                static int32_t out1[1] = { 0 };
                static int32_t cu[3];
                cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
                RadCtx c{};
                c.rank = 0;
                RadBatch batch{};
                batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
                batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
                qwen35_ktq::step(&c, &batch);
                *n_actq = 0; *with_aq = 0;
                for (const auto& is : c.issues) {
                    const auto* d = b.op_of(is.op);
                    if (!d) continue;
                    if (d->op == KTQI_OP_ACTQ && pstr(*d, "form") != "xb") ++*n_actq;
                    if (d->op == qwen35_ktq::kKtqiDenseOp && is.opd.size() > 6 && is.opd[6].kind == RAD_OPK_BUF) ++*with_aq;
                }
                assert(report_lint(lint_step(b, { &c })) == 0);
            };
            int na = 0, wa = 0;
            run(16, &na, &wa);
            assert(na == 0 && wa == 0);
            for (int64_t T : { (int64_t)KTQI_AQ_I8V_MIN_ROWS, (int64_t)KTQI_AQ_MIN_ROWS - 1 }) {
                run(T, &na, &wa);
                assert(want ? (na == 13 && wa == 18) : (na == 0 && wa == 0));
            }
            run(KTQI_AQ_MIN_ROWS, &na, &wa);
            assert(na == 13 && wa == 18);
        }
    }
    qwen35_ktq::ktq_test_pins().fuse_off = 0;
    V3_WEIGHTS = nullptr; N_V3 = 0;
    printf("  -> OK (K4: int8_verify 1 on all 21 declarations, AQ sites from 17 rows; K6: 0, sites from 129, "
           "KTQI_INT8_VERIFY ignored)\n");
}

/* The step's fusions (ktq_fuse.h): a 4-layer trunk (GDN 0-2, attention 3), TP1. Declared: an add_rmsnorm a block
 * plus the final norm's, gdn_conv_recurrent_update in each GDN layer, the rope table with its fill and
 * qk_norm_rope_gate_kv_store in the attention layer. A decode step issues the residual adds only inside add_rmsnorm (one
 * plain rmsnorm: layer 0's input norm), the GDN fold in place of conv + recurrent update, the prologue in place of the q /
 * k norms, ropes and kv_store; a 512-row prefill chunk (past the prologue's band) and a mixed step of 102 rows the chain
 * there (the mixed step's decode rows the fold); a verify of 9 tokens a sequence the GDN pair (past the fold's window)
 * and the prologue. Every pass lints clean. The fuse_off pin at every fusion, a subset, a library that resolves none of the fused ops:
 * the chain where off. With AQ (every trunk weight ktqi a8g128 mad): at 1024 rows the add is issued alone before each
 * site after the first, at 16 rows inside add_rmsnorm. */
void test_fuse() {
    printf("[TEST] Checking the step's fusions (addnorm, gdn conv + recurrent, qk prologue)...\n");
    RadModelMeta m = make_qwen35_meta(4);
    reg_all_ktqi(m);
    auto build = [&](RadBuilder& b) {
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 4;
        ctx.max_spec = 8;   /* a verify's rows sampled */
        return qwen35_ktq::declare(&b, &m, &ctx);
    };
    auto nops = [](const RadBuilder& b, const char* op) {
        int n = 0;
        for (const auto& o : b.ops) n += o.op == op;
        return n;
    };
    auto nis = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) { const auto* d = b.op_of(is.op); n += d && d->op == op; }
        return n;
    };
    RadBuilder b;
    assert(build(b) == RAD_OK);
    assert(nops(b, "add_rmsnorm") == 8 + 1 && nops(b, "gdn_conv_recurrent_update") == 3);
    assert(nops(b, "qk_norm_rope_gate_kv_store") == 1 && nops(b, "rope_table") == 1);
    bool cs = false;
    for (const auto& bf : b.bufs)
        if (bf.name == "rope_cs") { cs = true; assert(bf.d.kind == RAD_BUF_PERSIST && bf.d.shape[1] == 64); }
    assert(cs);
    const auto dec = kit(b, { 1, 1, 1, 1 }, {});
    const auto pre = kit(b, {}, { 512 });
    const auto mix = kit(b, { 1, 1 }, { 100 });
    const auto ver = kit(b, std::vector<int>(4, 9), {});
    {
        const auto v = run_passes(b, qwen35_ktq::step, { dec.get() });
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        const RadCtx& c = *v[0];
        assert(nis(b, c, "add") == 0 && nis(b, c, "add_rmsnorm") == 8 && nis(b, c, "rmsnorm") == 1);
        assert(nis(b, c, "gdn_conv_recurrent_update") == 3 && nis(b, c, "gdn_conv_update") == 0 &&
               nis(b, c, "gdn_recurrent_update") == 0);
        assert(nis(b, c, "rope_table") == 1 && nis(b, c, "qk_norm_rope_gate_kv_store") == 1);
        assert(nis(b, c, "rope") == 0 && nis(b, c, "kv_store") == 0);
        assert(nis(b, c, "act_mul") == 1 && nis(b, c, "sigmoid") == 0 && nis(b, c, "mul") == 0);
        printf("  -> OK (decode: 8 add_rmsnorm, no add, 3 GDN folds, rope_table + 1 prologue, 1 act_mul; lint clean)\n");
    }
    {
        const auto v = run_passes(b, qwen35_ktq::step, { pre.get() });
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        const RadCtx& c = *v[0];
        assert(c.snaps.empty());
        assert(nis(b, c, "add") == 0 && nis(b, c, "add_rmsnorm") == 8 && nis(b, c, "rmsnorm") == 1 + 2);
        assert(nis(b, c, "rope_table") == 0 && nis(b, c, "qk_norm_rope_gate_kv_store") == 0);
        assert(nis(b, c, "rope") == 2 && nis(b, c, "kv_store") == 1 && nis(b, c, "gdn_conv_recurrent_update") == 0);
        /* Mid-chunk checkpoint snapshot (ckpt_snap_ok): splits the 3 GDN layers at ckpt_cut and snaps state + conv. */
        auto pre_ck = kit(b, {}, { 512 });
        int32_t ck_cu[3] = { 0, 256, 512 };
        pre_ck->b.ckpt_cut = 256;
        pre_ck->b.ckpt_cu = ck_cu;
        const auto vc = run_passes(b, qwen35_ktq::step, { pre_ck.get() });
        assert(steps_ok(vc) && report_lint(lint_step(b, view(vc))) == 0);
        assert(vc[0]->snaps.size() == 6);
        assert(nis(b, *vc[0], "gdn_conv_prep") == 6 && nis(b, *vc[0], "gdn_chunk_scan") == 6);
        const auto vm = run_passes(b, qwen35_ktq::step, { mix.get() });
        assert(steps_ok(vm) && report_lint(lint_step(b, view(vm))) == 0);
        assert(nis(b, *vm[0], "gdn_conv_recurrent_update") == 3 && nis(b, *vm[0], "gdn_conv_prep") == 3);
        assert(nis(b, *vm[0], "qk_norm_rope_gate_kv_store") == 0 && nis(b, *vm[0], "rope") == 2);
        const auto vv = run_passes(b, qwen35_ktq::step, { ver.get() });
        assert(steps_ok(vv) && report_lint(lint_step(b, view(vv))) == 0);
        assert(nis(b, *vv[0], "gdn_conv_recurrent_update") == 0 && nis(b, *vv[0], "gdn_recurrent_update") == 3);
        assert(nis(b, *vv[0], "qk_norm_rope_gate_kv_store") == 1);
        printf("  -> OK (512-row prefill / 102-row mixed: the prologue's chain, mixed decode rows folded; 9-token verify: "
               "the GDN pair; lint clean)\n");
    }
    auto chain = [&](RadBuilder& b0, bool add, bool gdn, bool qk) {
        assert((nops(b0, "add_rmsnorm") > 0) == add && (nops(b0, "gdn_conv_recurrent_update") > 0) == gdn);
        assert((nops(b0, "qk_norm_rope_gate_kv_store") > 0) == qk && (nops(b0, "rope_table") > 0) == qk);
        const auto d0 = kit(b0, { 1, 1, 1, 1 }, {});
        const auto v = run_passes(b0, qwen35_ktq::step, { d0.get() });
        assert(steps_ok(v) && report_lint(lint_step(b0, view(v))) == 0);
        const RadCtx& c = *v[0];
        assert(nis(b0, c, "add") == (add ? 0 : 8) && nis(b0, c, "rmsnorm") == (add ? 1 : 9) + (qk ? 0 : 2));
        assert(nis(b0, c, "gdn_conv_update") == (gdn ? 0 : 3) && nis(b0, c, "kv_store") == (qk ? 0 : 1));
        assert(nis(b0, c, "act_mul") == (qk ? 1 : 0) && nis(b0, c, "sigmoid") == (qk ? 0 : 1));   /* gate rides with qk */
    };
    {
        qwen35_ktq::ktq_test_pins().fuse_off = 0xF;
        RadBuilder b0;
        assert(build(b0) == RAD_OK);
        chain(b0, false, false, false);
        qwen35_ktq::ktq_test_pins().fuse_off = qwen35_ktq::KTQ_FUSE_ADDNORM;   /* gdn, qk and gate on */
        RadBuilder b1;
        assert(build(b1) == RAD_OK);
        chain(b1, false, true, true);
        qwen35_ktq::ktq_test_pins().fuse_off = 0xF & ~qwen35_ktq::KTQ_FUSE_ADDNORM;   /* addnorm alone on */
        RadBuilder b2;
        assert(build(b2) == RAD_OK);
        chain(b2, true, false, false);
        qwen35_ktq::ktq_test_pins().fuse_off = 0;
        printf("  -> OK (fusions off / gdn,qk,gate / addnorm: the chain where off; lint clean)\n");
    }
    {
        RadBuilder b3;
        b3.refuse = { "add_rmsnorm", "gdn_conv_recurrent_update", "qk_norm_rope_gate_kv_store", "act_mul" };
        assert(build(b3) == RAD_OK);
        for (const auto& o : b3.ops) assert(o.resolved || b3.refuse.count(o.op));
        const auto d3 = kit(b3, { 1, 1, 1, 1 }, {});
        const auto v = run_passes(b3, qwen35_ktq::step, { d3.get() });
        assert(steps_ok(v) && report_lint(lint_step(b3, view(v))) == 0);
        const RadCtx& c = *v[0];
        /* the adds left to the next norm are issued alone: 7 by the next blocks, the last before the final norm */
        assert(nis(b3, c, "add") == 8 && nis(b3, c, "rmsnorm") == 9 + 2 && nis(b3, c, "gdn_conv_update") == 3);
        assert(nis(b3, c, "kv_store") == 1 && nis(b3, c, "rope_table") == 0 && nis(b3, c, "sigmoid") == 1);
        printf("  -> OK (no library resolves the fused ops: adds alone before the norms, the GDN pair, the chain)\n");
    }
}

/* The GDN's a | b as one trellis weight: ssm_ab ktqi K4 mad [128, 5120] in layers 0 and 2 (layer 1 keeps its
 * plain a / b), every trunk weight a8g128. A fused layer declares one ktqi_dense of N 128 and no a / b gemm_nt, the
 * GDN norm's site serves three planes (qkv 0, z 1, ab 2) and writes no h, and the GDN ops read a and b as 48-column
 * views of gdn_ab at prefill (16 and 1024 rows) and decode; layer 1 is as before. Refused: ssm_ab at another act mode
 * than qkv / z, a wrong shape, tensor parallelism 2. */
/* Capture stderr around a refused declare, so the refusal's status and the name it points at are
 * both asserted (the review's ask on this case). The capture never hides a sanitizer report: the
 * ctor names the capture file on fd 2 before the redirect, and text() copies a capture with a
 * sanitizer marker back to the real fd 2, so ctest still sees a report the window swallowed; the
 * dtor does the same for a window nobody read. */
struct AbStderr {
    int         saved_fd = -1, cap_fd = -1;
    std::string path;
    explicit AbStderr() {
        char nm[] = "/tmp/qwen35_ktq_test_err.XXXXXX";
        cap_fd = mkstemp(nm);
        path = nm;
        dprintf(2, "qwen35_ktq_test: fd 2 capture -> %s\n", path.c_str());
        saved_fd = dup(2);
        dup2(cap_fd, 2);
    }
    ~AbStderr() {
        dup2(saved_fd, 2);
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        std::remove(path.c_str());   /* the usual path: text() already read and removed it */
        pass_sanitizer_text_through(ss.str());
        close(saved_fd);
        close(cap_fd);
    }
    std::string text() const {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        pass_sanitizer_text_through(ss.str());
        std::remove(path.c_str());
        return ss.str();
    }
private:
    void pass_sanitizer_text_through(const std::string& t) const {
        std::string mark;
        for (const std::string& l : {"ERROR: AddressSanitizer", "ERROR: LeakSanitizer",
                                    "ERROR: ThreadSanitizer", "runtime error:"})
            if (t.find(l) != std::string::npos && (mark.empty() || t.find(l) < t.find(mark)))
                mark = l;
        if (mark.empty()) return;
        dprintf(saved_fd, "%s", t.substr(t.find(mark)).c_str());
    }
};

void test_ab() {
    printf("[TEST] Checking the fused GDN a | b (ssm_ab)...\n");
    static std::vector<V3Weight> v3;
    static std::vector<std::string> names, keys_s;
    static std::vector<const char*> keys, vals;
    v3.clear(); names.clear(); keys_s.clear(); keys.clear(); vals.clear();
    names.reserve(64);
    struct Sh { const char* fmt; int64_t rows, cols; int stacked; };
    const Sh gdn[] = { { "blk.%d.ssm_qkv.weight", 10240, 5120, 0 }, { "blk.%d.ssm_z.weight", 6144, 5120, 0 },
                       { "blk.%d.ssm_out.weight", 5120, 6144, 0 } };
    const Sh ab = { "blk.%d.ssm_ab.weight", 128, 5120, 0 };
    const Sh att[] = { { "blk.%d.attn_qg.weight", 12288, 5120, 0 }, { "blk.%d.attn_k.weight", 1024, 5120, 0 },
                       { "blk.%d.attn_v.weight", 1024, 5120, 0 }, { "blk.%d.attn_output.weight", 5120, 6144, 0 } };
    const Sh mlp[] = { { "blk.%d.ffn_gate_up.weight", 34816, 5120, 1 }, { "blk.%d.ffn_down.weight", 5120, 17408, 0 } };
    std::vector<std::pair<const Sh*, int>> all;
    for (int l = 0; l < 4; ++l) {
        if (l == 3) for (const Sh& x : att) all.push_back({ &x, l });
        else for (const Sh& x : gdn) all.push_back({ &x, l });
        if (l == 0 || l == 2) all.push_back({ &ab, l });
        for (const Sh& x : mlp) all.push_back({ &x, l });
    }
    for (auto& e : all) {
        char nm[96];
        std::snprintf(nm, sizeof nm, e.first->fmt, e.second);
        names.push_back(nm);
        keys_s.push_back(std::string("ktq.act.") + nm);
    }
    for (size_t i = 0; i < all.size(); ++i) {
        const Sh& x = *all[i].first;
        v3.push_back({ names[i].c_str(), 64, KTQI_CB_MAD, x.stacked, x.rows, x.cols });
        keys.push_back(keys_s[i].c_str());
        vals.push_back("a8g128");
    }
    V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
    RadModelMeta m = make_qwen35_meta(4);
    m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();
    RadBuildCtx ctx = make_ctx(0, 1, 4096, 262144);
    RadBuilder b{};
    assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);

    auto pint = [](const RecOp& op, const char* k, long long dflt) {
        for (const auto& p : op.p) if (p.key == k) return (long long)p.ival;
        return dflt;
    };
    auto buf = [&](const char* n) {
        for (size_t i = 0; i < b.bufs.size(); ++i) if (b.bufs[i].name == n) return (rad_buf)(i + 1);
        return (rad_buf)0;
    };
    const rad_buf gab = buf("gdn_ab"), ga = buf("gdn_a"), gb = buf("gdn_b"), h = buf("h");
    assert(gab && ga && gb && h);
    assert(b.bufs[gab - 1].d.shape[0] == 4096 && b.bufs[gab - 1].d.shape[1] == 128);
    /* the weights: ssm_ab in layers 0 and 2, plain a / b in layer 1 only */
    int n_abw = 0, n_aw = 0;
    for (const auto& w : b.weights) {
        if (w.name.find(".ssm_ab.weight.record") != std::string::npos) {
            ++n_abw;
            assert(w.d.shape[0] == 128 / 16 && w.d.shape[1] == ktqi_row_words(5120, 64));
        }
        if (w.name == "blk.1.ssm_a.weight" || w.name == "blk.1.ssm_b.weight") ++n_aw;
        assert(w.name != "blk.0.ssm_a.weight" && w.name != "blk.2.ssm_b.weight");
    }
    assert(n_abw == 2 && n_aw == 2);
    /* the ops: one ktqi_dense of N 128 a fused layer, on plane 2 of 3; qkv / z on 0 / 1 of 3 there, of 2 in layer 1 */
    int n_ab = 0, n_gemm_ab = 0, n_site3 = 0;
    for (const auto& op : b.ops) {
        if (op.op == "gemm_nt" && pint(op, "N", 0) == 48) ++n_gemm_ab;
        if (op.op == KTQI_OP_ACTQ && pint(op, "K", 0) == 5120) {
            const long long pl = pint(op, "planes", 0);
            if (pl == 3 && op.writes.size() == 1 && pstr(&op, "form") != "xb")
                ++n_site3;   /* the aq rows only: no h */
        }
        if (op.op != qwen35_ktq::kKtqiDenseOp) continue;
        const std::string w = b.weights[op.w[0] - 1].name;
        const long long p0 = pint(op, "aq_plane", -1), np = pint(op, "aq_planes", 0);
        const bool fused = w.rfind("blk.0.", 0) == 0 || w.rfind("blk.2.", 0) == 0;
        if (w.find("ssm_ab") != std::string::npos) {
            ++n_ab;
            assert(pint(op, "N", 0) == 128 && pint(op, "K", 0) == 5120 && p0 == 2 && np == 3);
            assert(op.reads.size() == 4 && op.reads[0] == h && op.writes.size() == 1 && op.writes[0] == gab);
        } else if (w.find("ssm_qkv") != std::string::npos) assert(p0 == 0 && np == (fused ? 3 : 2));
        else if (w.find("ssm_z") != std::string::npos) assert(p0 == 1 && np == (fused ? 3 : 2));
    }
    assert(n_ab == 2 && n_gemm_ab == 2 && n_site3 == 3);   /* the two fused GDN norms and the attention norm */
    for (const auto& op : b.ops)
        if (op.op == "gdn_conv_prep" || op.op == "gdn_recurrent_update") {
            const bool rd_ab = std::find(op.reads.begin(), op.reads.end(), gab) != op.reads.end();
            const bool rd_a = std::find(op.reads.begin(), op.reads.end(), ga) != op.reads.end();
            assert(rd_ab != rd_a);
        }

    auto run = [&](int64_t T, bool decode, RadCtx& c, int rank = 0) {
        static std::vector<int32_t> toks;
        toks.assign((size_t)T, 0);
        static int32_t out1[1] = { 0 };
        static int32_t cu[3];
        cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
        c.rank = rank;
        RadBatch batch{};
        batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
        if (decode) { batch.phase = RAD_PHASE_DECODE; batch.max_q_len = 1; }
        else batch.phase = RAD_PHASE_PREFILL;
        qwen35_ktq::step(&c, &batch);
    };
    /* the a / b operands of the GDN ops at one step: column views of gdn_ab (fused) or the plain buffers */
    auto check_gdn = [&](const RadCtx& c, const char* opn, size_t ia, size_t ib, int64_t rows, int a_off, int b_off) {
        int n_fused = 0, n_plain = 0;
        for (const auto& is : c.issues) {
            const auto* d = b.op_of(is.op);
            if (!d || d->op != opn) continue;
            const RadOperand& a = is.opd[ia];
            const RadOperand& bb = is.opd[ib];
            if (a.handle == gab) {
                ++n_fused;
                assert(bb.handle == gab && a.offset == a_off && a.cols == 48 && bb.offset == b_off && bb.cols == 48);
                assert(a.rows == rows && bb.rows == rows);
            } else {
                ++n_plain;
                assert(a.handle == ga && bb.handle == gb && a.cols == 0 && bb.cols == 0);
            }
        }
        assert(n_fused == 2 && n_plain == 1);
    };
    auto count = [&](const RadCtx& c, const char* opn, int64_t N) {
        int n = 0;
        for (const auto& is : c.issues) {
            const auto* d = b.op_of(is.op);
            if (d && d->op == opn && (N == 0 || pint(*d, "N", 0) == N)) ++n;
        }
        return n;
    };
    for (int64_t T : { (int64_t)16, (int64_t)1024 }) {
        RadCtx c{};
        run(T, false, c);
        check_gdn(c, "gdn_conv_prep", 7, 8, T, 0, 48);
        assert(count(c, qwen35_ktq::kKtqiDenseOp, 128) == 2 && count(c, "gemm_nt", 48) == 2);
        assert(count(c, KTQI_OP_ACTQ, 0) == (T >= 512 ? 13 : 0));   /* 3 GDN + 1 attention + 4 MLP norms, 4 silu_mul, 1 mul */
        const auto lint = lint_step(b, { &c });
        assert(report_lint(lint) == 0);
    }
    {
        RadCtx c{};
        run(1, true, c);
        check_gdn(c, "gdn_conv_recurrent_update", 5, 6, 1, 0, 48);   /* ktq_fuse.h gdn: the fold reads a / b at decode */
        assert(count(c, "gdn_recurrent_update", 0) == 0);
        assert(count(c, qwen35_ktq::kKtqiDenseOp, 128) == 2 && count(c, "gemm_nt", 48) == 2);
        const auto lint = lint_step(b, { &c });
        assert(report_lint(lint) == 0);
    }
    printf("  -> OK (2 fused layers: one ktqi_dense N 128 on AQ plane 2 of 3, the site writes no h, a / b column views "
           "of gdn_ab at prefill 16 / 1024 and decode (the GDN fold); the plain layer as before; lint clean)\n");

    /* refusals */
    {
        vals[2 * 0 + 0] = "f16";   /* layer 0's ssm_qkv f16 against z / ab a8g128 */
        RadBuilder b1{};
        assert(qwen35_ktq::declare(&b1, &m, &ctx) == RAD_E_FORMAT);
        vals[0] = "a8g128";
        for (auto& w : v3) if (std::strstr(w.name, "ssm_ab")) w.rows = 256;
        RadBuilder b2{};
        assert(qwen35_ktq::declare(&b2, &m, &ctx) == RAD_E_SHAPE);
        for (auto& w : v3) if (std::strstr(w.name, "ssm_ab")) w.rows = 128;
        /* the plan read ssm_ab as ktqi (the layer fuses) but the block's read answers plain: the GDN's guard
         * refuses by name, RAD_E_FORMAT, and the captured stderr carries the name and the reason */
        AB_READS = 0; PLAIN_AB = 1;
        RadBuilder b3{};
        int s_ab = 0;
        std::string err_ab;
        {
            AbStderr ce;
            s_ab = qwen35_ktq::declare(&b3, &m, &ctx);
            err_ab = ce.text();
        }
        PLAIN_AB = 0;
        assert(s_ab == RAD_E_FORMAT);
        assert(err_ab.find("blk.0.ssm_ab.weight") != std::string::npos);
        assert(err_ab.find("not an ktqi weight") != std::string::npos);
        printf("  -> OK (refused: an act mode other than qkv / z's, a 256-row ssm_ab, a plain ssm_ab naming blk.0.ssm_ab.weight)\n");
    }

    /* TP2: ssm_ab serves whole on every rank (its a / b rows are not a slice of the trellis record); the rank's gate and
     * beta are its own value heads' columns -- a at rank * 24, b at 48 + rank * 24 of the full 128-wide output. */
    {
        RadBuildCtx ctx2 = make_ctx(0, 2, 4096, 262144);
        RadBuilder b2{};
        assert(qwen35_ktq::declare(&b2, &m, &ctx2) == RAD_OK);
        int n_whole = 0;
        for (const auto& w : b2.weights)
            if (w.name.find(".ssm_ab.weight.record") != std::string::npos) {
                ++n_whole;
                assert(w.d.shard == RAD_SHARD_NONE && w.d.shape[0] == 128 / 16 &&
                       w.d.shape[1] == ktqi_row_words(5120, 64));
            }
        assert(n_whole == 2);
        const RecBuf* ab2 = nullptr;
        for (const auto& bf : b2.bufs) if (bf.name == "gdn_ab") ab2 = &bf;
        assert(ab2 && ab2->d.shape[1] == 128);   /* the full a | b | padding on every rank */
        int nar = 0;
        for (const auto& o : b2.ops) if (o.op == "all_reduce" && o.resolved) ++nar;
        assert(nar == 17);   /* 9 unsplit (3 GDN + 1 attn + 4 MLP + 1 embed) + 8 pipelined overlap all-reduces */
        for (int rank : { 0, 1 }) {
            RadBuildCtx ctxr = make_ctx(rank, 2, 4096, 262144);
            RadBuilder br{};
            assert(qwen35_ktq::declare(&br, &m, &ctxr) == RAD_OK);
            rad_buf gabr = 0;
            for (size_t i = 0; i < br.bufs.size(); ++i) if (br.bufs[i].name == "gdn_ab") gabr = (rad_buf)(i + 1);
            assert(gabr);
            RadCtx c{};
            run(16, false, c, rank);
            int n_fused = 0;
            for (const auto& is : c.issues) {
                const auto* d = br.op_of(is.op);
                if (!d || d->op != "gdn_conv_prep") continue;
                const RadOperand& a = is.opd[7];
                const RadOperand& bb = is.opd[8];
                if (a.handle != gabr) continue;   /* the plain layer's */
                ++n_fused;
                assert(bb.handle == gabr && a.offset == rank * 24 && a.cols == 24 &&
                       bb.offset == 48 + rank * 24 && bb.cols == 24 && a.rows == 16 && bb.rows == 16);
            }
            assert(n_fused == 2);
            const auto lint = lint_step(br, { &c });
            assert(report_lint(lint) == 0);
        }
        printf("  -> OK (TP2: ssm_ab whole on both ranks, a / b the rank's columns (offsets 0 / 48 and 24 / 72 of 24))\n");
    }
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

/* Media and DFlash2: an 8-layer trunk with the Qwen3.8 vision tower cut to two blocks and a DFlash2
 * drafter merged under `draft.` (two layers reading trunk layers 1, 3, 5; block 8; selector rank 64 over 8), its
 * linears MXFP4, the trunk ktqi. Declared: the encoder "vision" and the scatter, the taps into dflash_src (one `cast`),
 * the block drafter at depth 7, and the probe's fixed depth 7. Every pass an engine step runs -- decode, prefill, a
 * mixed step, a verify followed by the drafter's context and query passes, an encoder pass -- runs without a step
 * failure and lints clean. Without --max-spec no drafter or taps; without media no tower. */
struct EncKit {
    std::vector<uint16_t> pix;
    std::vector<int32_t>  coord, cu;
    RadBatch b{};
};
static std::unique_ptr<EncKit> enc_pass(int32_t mod, int64_t n, int64_t patch_dim) {
    auto k = std::make_unique<EncKit>();
    k->pix.assign((size_t)(n * patch_dim), 0);
    k->coord.assign((size_t)(4 * n), 1);
    k->cu = { 0, (int32_t)n };
    k->b.enc = mod; k->b.enc_n_patch = n; k->b.enc_pixels = k->pix.data(); k->b.enc_coord = k->coord.data();
    k->b.enc_n_seg = 1; k->b.enc_cu = k->cu.data(); k->b.enc_max_seg = (int32_t)n;
    return k;
}

void test_media_and_dflash2() {
    printf("[TEST] Checking the vision tower and the DFlash2 drafter (stock blocks over the ktqi trunk)...\n");
    MetaKV mk(make_qwen35_meta(8));
    mk.set("rope_parameters.mrope_section", "11 11 10").set("rope_parameters.mrope_interleaved", "1")
      .set("vision_config.depth", "2").set("vision_config.hidden_size", "1152").set("vision_config.num_heads", "16")
      .set("vision_config.intermediate_size", "4304").set("vision_config.patch_size", "16")
      .set("vision_config.temporal_patch_size", "2").set("vision_config.in_channels", "3")
      .set("vision_config.spatial_merge_size", "2").set("vision_config.out_hidden_size", "5120")
      .set("vision_config.num_position_embeddings", "2304").set("vision_config.deepstack_visual_indexes", "")
      .set("vision_config.hidden_act", "gelu_pytorch_tanh")
      .set("draft.architectures", "DFlash2DraftModel").set("draft.num_hidden_layers", "2")
      .set("draft.head_dim", "128").set("draft.num_attention_heads", "32").set("draft.num_key_value_heads", "8")
      .set("draft.intermediate_size", "8192").set("draft.rms_norm_eps", "1e-06").set("draft.rope_theta", "10000000")
      .set("draft.vocab_size", "248320").set("draft.dflash_config.target_layer_ids", "1 3 5")
      .set("draft.dflash_config.block_size", "8").set("draft.dflash_config.mask_token_id", "248070")
      .set("draft.dflash_config.selector_rank", "64").set("draft.dflash_config.selector_top_k", "8")
      .set("draft.dflash_config.conv_kernel_size", "2").set("draft.dflash_config.conv_group_size", "16");
    reg_all_ktqi(*mk.meta(), false);   /* the 8-layer trunk ktqi (whole-weight extents); the head stays plain */
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    auto build = [&](RadBuilder& b, int max_spec, int64_t patches) {
        b.encs = { { "v.", rad_enc_plain(RAD_BF16) }, { "dflash.draft_head", rad_enc_plain(RAD_BF16) },
                   { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 4;
        ctx.max_spec = max_spec;
        ctx.max_enc_patches = patches;
        return qwen35_ktq::declare(&b, mk.meta(), &ctx);
    };
    RadBuilder b;
    assert(build(b, 7, 1024) == RAD_OK);
    assert(b.encoder_name == "vision" && b.encoder.max_patches == 1024);
    {   /* every declared name mapped once (the builder refuses a second COPY map of one weight; the fakes record it) */
        std::map<std::string, int> nmap;
        for (const auto& mp : b.maps) ++nmap[mp.declared];
        for (const auto& [k, n] : nmap) { if (n != 1) fprintf(stderr, "    '%s' mapped %d times\n", k.c_str(), n); assert(n == 1); }
        assert(nmap.count("v.patch.weight") == 1);
    }
    assert(b.drafter.kind == RAD_DRAFT_BLOCK && b.drafter.depth == 7 && b.drafter.block == 8 && b.drafter.mask_token == 248070);
    int n_cast = 0, n_sel = 0, n_scatter = 0;
    for (const auto& o : b.ops) {
        /* the taps' cast into dflash_src (FV-A3 declares two casts of its own) */
        n_cast += o.op == "cast" && o.writes.size() == 1 && b.bufs[o.writes[0] - 1].name == "dflash_src";
        n_sel += o.op == "dflash_select";
        n_scatter += o.op == "scatter_rows";
    }
    assert(n_cast == 1 && n_sel >= 1 && n_scatter >= 1);
    bool src = false;
    for (const auto& bf : b.bufs)
        if (bf.name == "dflash_src") { src = true; assert(bf.d.shape[0] == 2048 && bf.d.shape[1] == 3 * 5120); }
    assert(src);
    {
        RadArchProbe pr{};
        assert(qwen35_ktq::probe(mk.meta(), &pr) == RAD_OK && pr.draft_depth == 7 && pr.draft_depth_fixed == 1);
        RadModelMeta plain = make_qwen35_meta(8);
        RadArchProbe p0{};
        assert(qwen35_ktq::probe(&plain, &p0) == RAD_OK && p0.draft_depth == 0);
    }
    {
        /* draft.dflash_config.block_size 0 or 1, present in the meta: the probe refuses by name; it does
         * not read them as the absent default's depth 7 */
        static const char* ks[] = { "draft.architectures", "draft.dflash_config.block_size" };
        static const char* v0[] = { "DFlash2DraftModel", "0" };
        static const char* v1[] = { "DFlash2DraftModel", "1" };
        static const char* v16[] = { "DFlash2DraftModel", "16" };
        RadModelMeta b0 = *mk.meta();
        b0.n_kv = 2; b0.kv_key = ks; b0.kv_val = v0;
        RadArchProbe pr{};
        assert(qwen35_ktq::probe(&b0, &pr) == RAD_E_FORMAT);
        b0.kv_val = v1;
        assert(qwen35_ktq::probe(&b0, &pr) == RAD_E_FORMAT);
        b0.kv_val = v16;
        assert(qwen35_ktq::probe(&b0, &pr) == RAD_OK && pr.draft_depth == 15 && pr.draft_depth_fixed == 1);
    }
    /* the engine's passes, linted */
    const auto dec = kit(b, { 1, 1, 1, 1 }, {});
    const auto pre = kit(b, {}, { 32, 32 });
    const auto mix = kit(b, { 1, 8 }, { 6 });
    const auto ver = kit(b, std::vector<int>(4, 8), {});
    for (const Kit* k : { dec.get(), pre.get(), mix.get() }) {
        const auto v = run_passes(b, qwen35_ktq::step, { k });
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
    }
    const auto cx = context_pass(b, *ver);
    const auto qp = query_pass(b, 4, 8, 7);
    const auto v = run_passes(b, qwen35_ktq::step, { ver.get(), cx.get(), qp.get() });
    assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
    int taps = 0;
    for (const auto& is : v[0]->issues) { const auto* o = b.op_of(is.op); taps += o && o->op == "cast"; }
    assert(taps == 3);   /* a trunk step writes each tap once */
    const auto en = enc_pass(RAD_MM_IMAGE, 256, 3 * 2 * 16 * 16);
    {
        std::vector<std::unique_ptr<RadCtx>> ve;
        ve.push_back(std::make_unique<RadCtx>());
        ve[0]->b = &b; ve[0]->batch = &en->b; ve[0]->rank = 0; ve[0]->world = 1;
        qwen35_ktq::step(ve[0].get(), &en->b);
        assert(steps_ok(ve) && !ve[0]->issues.empty() && report_lint(lint_step(b, view(ve))) == 0);
    }
    printf("  -> OK (encoder 'vision', taps 1 3 5 into dflash_src, block drafter depth 7; decode / prefill / mixed / "
           "verify + context + query / encoder passes clean)\n");
    {
        RadBuilder b0;
        assert(build(b0, 0, 0) == RAD_OK);
        assert(b0.encoder_name.empty() && b0.drafter.kind == 0);
        for (const auto& bf : b0.bufs) assert(bf.name != "dflash_src");
        for (const auto& w : b0.weights) assert(w.name.rfind("v.", 0) != 0 && w.name.rfind("dflash.", 0) != 0);
        printf("  -> OK (max_spec 0, no media: no drafter, no taps, no tower)\n");
    }
    {   /* media asked for, but the container packed text-only (vision_config kept, no v.* weights): text only */
        RadBuilder b1;
        b1.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 4; ctx.max_spec = 7; ctx.max_enc_patches = 1024;
        assert(qwen35_ktq::declare(&b1, mk.meta(), &ctx) == RAD_OK);
        assert(b1.encoder_name.empty());
        int n_scatter = 0;
        for (const auto& o : b1.ops) n_scatter += o.op == "scatter_rows";
        for (const auto& w : b1.weights) assert(w.name.rfind("v.", 0) != 0);
        assert(n_scatter == 0 && b1.drafter.kind == RAD_DRAFT_BLOCK);
        const auto pre1 = kit(b1, {}, { 32, 32 });
        const auto v1 = run_passes(b1, qwen35_ktq::step, { pre1.get() });
        assert(steps_ok(v1) && report_lint(lint_step(b1, view(v1))) == 0);
        printf("  -> OK (a text-only container with vision_config: no tower, no scatter, the drafter still declared)\n");
    }
    /* the rescoring head: absent from a container without the recipe line (above: mapped, not declared, no
     * logit_rerank, candidates sel_topk wide); an int8 copy of lm_head turns logit_rerank on at kRerankR candidates */
    auto cand_width = [](const RadBuilder& bb) {
        for (const auto& bf : bb.bufs) if (bf.name == "df_cand") return bf.d.shape[1];
        return (int64_t)-1;
    };
    auto n_op = [](const RadBuilder& bb, const char* name) {
        int n = 0;
        for (const auto& o : bb.ops) n += o.op == name;
        return n;
    };
    {
        bool rh = false;
        for (const auto& w : b.weights) rh |= w.name == "dflash.rerank_head.weight";
        int nmap = 0;
        for (const auto& mp : b.maps) nmap += mp.declared == "dflash.rerank_head.weight";
        assert(!rh && nmap == 1 && n_op(b, "logit_rerank") == 0 && cand_width(b) == 8);
    }
    for (const RadEncoding& re : { rad_enc_affine(RAD_I8, RAD_F16, 1, 128), rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128) }) {
        RadBuilder b2;
        b2.encs = { { "v.", rad_enc_plain(RAD_BF16) }, { "dflash.rerank_head", re },
                    { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 4; ctx.max_spec = 7; ctx.max_enc_patches = 1024;
        assert(qwen35_ktq::declare(&b2, mk.meta(), &ctx) == RAD_OK);
        bool rh = false;
        for (const auto& w : b2.weights)
            if (w.name == "dflash.rerank_head.weight") {
                rh = true;
                assert(w.d.dtype == re.plane[0].dtype && w.d.shape[0] == 248320 && w.d.shape[1] == 5120);
            }
        assert(rh && n_op(b2, "logit_rerank") == 1 && cand_width(b2) == qwen35_ktq::Dflash2::kRerankR);
        const auto ver2 = kit(b2, std::vector<int>(4, 8), {});
        const auto cx2  = context_pass(b2, *ver2);
        const auto qp2  = query_pass(b2, 4, 8, 7);
        const auto v2 = run_passes(b2, qwen35_ktq::step, { ver2.get(), cx2.get(), qp2.get() });
        assert(steps_ok(v2) && report_lint(lint_step(b2, view(v2))) == 0);
        int reranks = 0;
        for (const auto& is : v2[2]->issues) { const auto* o = b2.op_of(is.op); reranks += o && o->op == "logit_rerank"; }
        assert(reranks == 1);
    }
    printf("  -> OK (rescoring head: none without the recipe line; an int8 / block-fp8 copy of lm_head -> logit_rerank "
           "over 32 candidates in the query pass)\n");
    /* an ktqi head and no copy -> ktqi_rerank over the head's own record / suh / svh (the handles ktqi_dense
     * reads), 32 candidates, issued once in the query pass; a copy wins (logit_rerank); the rerank_off pin, an ktqi
     * library without the op, or no kernel for it -> the coarse head's own scores, sel_topk wide */
    {
        RadEncoding he{};
        assert(ktqi_encoding_make_r16(64, KTQI_CB_MAD, 0, 248320, 5120, &he) == RAD_OK);
        enum { PLAIN, OFF, UNDECLARED, NOKERNEL, COPY };
        for (int mode : { PLAIN, OFF, UNDECLARED, NOKERNEL, COPY }) {
            RadBuilder b3;
            /* the trunk stays ktqi (the wrapper's table); the head answers the R16 encoding he */
            b3.encs = { { "v.", rad_enc_plain(RAD_BF16) }, { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx },
                        { "output.", he } };
            if (mode == COPY) b3.encs.insert(b3.encs.begin(), { "dflash.rerank_head", rad_enc_affine(RAD_I8, RAD_F16, 1, 128) });
            if (mode == UNDECLARED) b3.undeclared.insert(KTQI_OP_RERANK);
            if (mode == NOKERNEL) b3.refuse.insert(KTQI_OP_RERANK);
            if (mode == OFF) qwen35_ktq::ktq_test_pins().rerank_off = true;
            RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
            ctx.max_seqs = 4; ctx.max_spec = 7; ctx.max_enc_patches = 1024;
            assert(qwen35_ktq::declare(&b3, mk.meta(), &ctx) == RAD_OK);
            qwen35_ktq::ktq_test_pins().rerank_off = false;
            const RecOp* rr = nullptr;
            int nrr = 0;
            for (const auto& o : b3.ops) if (o.op == KTQI_OP_RERANK && o.resolved) { rr = &o; ++nrr; }
            if (mode == PLAIN) {
                assert(nrr == 1 && n_op(b3, "logit_rerank") == 0 && cand_width(b3) == qwen35_ktq::Dflash2::kRerankR);
                std::string rate, cbn;
                int64_t R = 0, N = 0, K = 0;
                for (const auto& p : rr->p) {
                    if (p.key == "rate") rate = p.sval;
                    if (p.key == "codebook") cbn = p.sval;
                    if (p.key == "R") R = p.ival;
                    if (p.key == "N") N = p.ival;
                    if (p.key == "K") K = p.ival;
                }
                assert(rate == "4" && cbn == "mad" && R == 32 && N == 248320 && K == 5120);
                /* the head's own planes: the weights ktqi_dense (the logits op) reads */
                const RecOp* lg = nullptr;
                for (const auto& o : b3.ops)
                    if (o.op == "ktqi_dense") for (const auto& p : o.p) if (p.key == "N" && p.ival == 248320) lg = &o;
                assert(lg && rr->w.size() == 3 && lg->w.size() >= 3);
                for (int i = 0; i < 3; ++i) assert(rr->w[i] == lg->w[i]);
            } else if (mode == COPY) {
                assert(nrr == 0 && n_op(b3, "logit_rerank") == 1 && cand_width(b3) == qwen35_ktq::Dflash2::kRerankR);
            } else {
                assert(nrr == 0 && n_op(b3, "logit_rerank") == 0 && cand_width(b3) == 8);
            }
            const auto ver3 = kit(b3, std::vector<int>(4, 8), {});
            const auto cx3  = context_pass(b3, *ver3);
            const auto qp3  = query_pass(b3, 4, 8, 7);
            const auto v3 = run_passes(b3, qwen35_ktq::step, { ver3.get(), cx3.get(), qp3.get() });
            assert(steps_ok(v3) && report_lint(lint_step(b3, view(v3))) == 0);
            int issued = 0;
            for (const auto& is : v3[2]->issues) { const auto* o = b3.op_of(is.op); issued += o && o->op == KTQI_OP_RERANK; }
            assert(issued == (mode == PLAIN ? 1 : 0));
        }
    }
    printf("  -> OK (an ktqi head without a copy -> ktqi_rerank over output.weight's own planes, 32 candidates, issued "
           "once in the query pass; a copy -> logit_rerank; off / undeclared / no kernel -> no rescoring)\n");
    /* an ktqi trellis token table (K2.5 mad) and the drafter -> the query pass embeds its block through
     * embed_ktqi over the trunk's own record / suh / svh (M up to the query rows, 4 x 8), writing df_x, no embed_lookup
     * anywhere and no all-reduce; issued once in the query pass, lint clean */
    {
        RadEncoding te{};
        assert(ktqi_encoding_make_r16(40, KTQI_CB_MAD, 0, 248320, 5120, &te) == RAD_OK);
        RadBuilder b4;
        b4.encs = { { "v.", rad_enc_plain(RAD_BF16) }, { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx },
                    { "token_embd.", te } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 4; ctx.max_spec = 7; ctx.max_enc_patches = 1024;
        assert(qwen35_ktq::declare(&b4, mk.meta(), &ctx) == RAD_OK);
        assert(b4.drafter.kind == RAD_DRAFT_BLOCK && n_op(b4, "embed_lookup") == 0);
        std::vector<const RecOp*> em;
        for (const auto& o : b4.ops) if (o.op == "embed_ktqi") em.push_back(&o);
        assert(em.size() == 2);
        int64_t mmax[2] = {};
        for (int i = 0; i < 2; ++i) {
            int64_t mm = 0, nv = 0;
            std::string cbn;
            for (const auto& p : em[i]->p) {
                if (p.key == "M") mmax[i] = p.ihi;
                if (p.key == "m") mm = p.ival;
                if (p.key == "n_vocab") nv = p.ival;
                if (p.key == "codebook") cbn = p.sval;
            }
            assert(mm == 40 && nv == 248320 && cbn == "mad" && em[i]->w.size() == 3);
        }
        for (int i = 0; i < 3; ++i) assert(em[0]->w[i] == em[1]->w[i]);   /* one table, the trunk's */
        const RecOp* dq = mmax[0] == 32 ? em[0] : em[1];
        assert((mmax[0] == 32) != (mmax[1] == 32) && dq->writes.size() == 1);
        rad_buf dfx = 0;
        for (size_t i = 0; i < b4.bufs.size(); ++i) if (b4.bufs[i].name == "df_x") dfx = (rad_buf)(i + 1);
        assert(dfx && dq->writes[0] == dfx);
        const auto ver4 = kit(b4, std::vector<int>(4, 8), {});
        const auto cx4  = context_pass(b4, *ver4);
        const auto qp4  = query_pass(b4, 4, 8, 7);
        const auto v4 = run_passes(b4, qwen35_ktq::step, { ver4.get(), cx4.get(), qp4.get() });
        assert(steps_ok(v4) && report_lint(lint_step(b4, view(v4))) == 0);
        int issued = 0;
        for (const auto& is : v4[2]->issues) { const auto* o = b4.op_of(is.op); issued += o == dq; }
        assert(issued == 1);
    }
    printf("  -> OK (an ktqi token table: the drafter's block embedded by embed_ktqi over the trunk's planes, no "
           "embed_lookup, issued once in the query pass)\n");
}

/* The whole container at tensor parallelism (world 2 and 4): every trunk weight ktqi mad a8g128 (the one
 * codebook), ssm_ab fused in layers 0 and 2, the head ktqi R16 (serves whole, whole-vocab logits), the token table an
 * ktqi trellis (whole on every rank, no all-reduce after the embed). The trunk's record / suh / svh are the rank's
 * extents (the loader cuts them), one all_reduce on every row-parallel output, the step lint clean at both ranks. */
void test_tp() {
    printf("[TEST] Checking the whole ktqi container at TP2 and TP4 (sharded trunk, whole R16 head, whole trellis embed)...\n");
    static std::vector<V3Weight> v3;
    static std::vector<std::string> names, keys_s;
    static std::vector<const char*> keys, vals;
    auto reset = [&]() {
        v3.clear(); names.clear(); keys_s.clear(); keys.clear(); vals.clear();
        names.reserve(64);
    };
    struct Sh { const char* fmt; int64_t rows, cols; int stacked; };
    const Sh gdn[] = { { "blk.%d.ssm_qkv.weight", 10240, 5120, 0 }, { "blk.%d.ssm_z.weight", 6144, 5120, 0 },
                       { "blk.%d.ssm_out.weight", 5120, 6144, 0 } };
    const Sh ab = { "blk.%d.ssm_ab.weight", 128, 5120, 0 };
    const Sh att[] = { { "blk.%d.attn_qg.weight", 12288, 5120, 0 }, { "blk.%d.attn_k.weight", 1024, 5120, 0 },
                       { "blk.%d.attn_v.weight", 1024, 5120, 0 }, { "blk.%d.attn_output.weight", 5120, 6144, 0 } };
    const Sh mlp[] = { { "blk.%d.ffn_gate_up.weight", 34816, 5120, 1 }, { "blk.%d.ffn_down.weight", 5120, 17408, 0 } };
    for (int world : { 2, 4 }) {
        reset();
        std::vector<std::pair<const Sh*, int>> all;
        for (int l = 0; l < 4; ++l) {
            if (l == 3) for (const Sh& x : att) all.push_back({ &x, l });
            else for (const Sh& x : gdn) all.push_back({ &x, l });
            if (l == 0 || l == 2) all.push_back({ &ab, l });
            for (const Sh& x : mlp) all.push_back({ &x, l });
        }
        for (auto& e : all) {
            char nm[96];
            std::snprintf(nm, sizeof nm, e.first->fmt, e.second);
            names.push_back(nm);
            keys_s.push_back(std::string("ktq.act.") + nm);
        }
        for (size_t i = 0; i < all.size(); ++i) {
            const Sh& x = *all[i].first;
            v3.push_back({ names[i].c_str(), 64, KTQI_CB_MAD, x.stacked, x.rows, x.cols });
            keys.push_back(keys_s[i].c_str());
            vals.push_back("a8g128");
        }
        v3.push_back({ "output.weight", 56, KTQI_CB_MAD, 0, 248320, 5120, 1 });   /* the R16 head, K3.5 */
        v3.push_back({ "token_embd.weight", 30, KTQI_CB_MAD, 0, 248320, 5120, 0 });
        V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();

        RadModelMeta m = make_qwen35_meta(4);
        m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();

        RadBuildCtx ctx = make_ctx(0, world, 4096, 262144);
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);

        auto recw = [&](const char* n) -> const RecWeight* {
            for (const auto& w : b.weights) if (w.name == n) return &w;
            return nullptr;
        };
        const int64_t W = world;
        {   /* the rank's extents: row shards cut the rows (record / 16, suh whole, svh with the rows), column shards
             * the K (record whole, suh with the K, svh whole) */
            const struct { const char* w; int64_t rr, rc; bool col; } want[] = {
                { "blk.0.ssm_qkv.weight", 10240, 5120, false },
                { "blk.0.ssm_z.weight",   6144, 5120, false },
                { "blk.0.ssm_out.weight", 5120, 6144, true },
                { "blk.3.attn_qg.weight", 12288, 5120, false },
                { "blk.3.attn_k.weight",  1024, 5120, false },
                { "blk.0.ffn_gate_up.weight", 34816, 5120, false },
                { "blk.0.ffn_down.weight", 5120, 17408, true },
            };
            for (const auto& x : want) {
                char n[128];
                std::snprintf(n, sizeof n, "%s.record", x.w);
                const RecWeight* c = recw(n);
                const int64_t nr = x.col ? x.rr : x.rr / W;
                const int64_t nk = x.col ? x.rc / W : x.rc;
                assert(c && c->d.shard == (x.col ? RAD_SHARD_COL : RAD_SHARD_ROW) && c->d.shape[0] == nr / 16 &&
                       c->d.shape[1] == ktqi_row_words(nk, 64));
                std::snprintf(n, sizeof n, "%s.suh", x.w);
                const RecWeight* s = recw(n);
                assert(s && s->d.shard == (x.col ? RAD_SHARD_COL : RAD_SHARD_NONE) && s->d.shape[1] == nk);
                std::snprintf(n, sizeof n, "%s.svh", x.w);
                const RecWeight* v = recw(n);
                assert(v && v->d.shard == (x.col ? RAD_SHARD_NONE : RAD_SHARD_ROW) && v->d.shape[0] == nr);
            }
        }
        {   /* row parts: a rank owns a slice of each stacked projection (the record by 16-row groups, the svh rows) --
             * without the parts the loader cuts one contiguous slice and the rank's k / v rows are the q rows' */
            char n[128];
            std::snprintf(n, sizeof n, "blk.0.ssm_qkv.weight.record");
            const RecWeight* c = recw(n);
            assert(c && c->d.n_row_parts == 3 && c->d.row_parts[0] == 2048 / W / 16 && c->d.row_parts[1] == 2048 / W / 16 &&
                   c->d.row_parts[2] == 6144 / W / 16);
            std::snprintf(n, sizeof n, "blk.0.ssm_qkv.weight.svh");
            const RecWeight* v = recw(n);
            assert(v && v->d.n_row_parts == 3 && v->d.row_parts[0] == 2048 / W && v->d.row_parts[1] == 2048 / W &&
                   v->d.row_parts[2] == 6144 / W);
            const int64_t ff = 17408 / W;
            std::snprintf(n, sizeof n, "blk.0.ffn_gate_up.weight.record");
            const RecWeight* gu = recw(n);
            assert(gu && gu->d.n_row_parts == 2 && gu->d.row_parts[0] == ff / 16 && gu->d.row_parts[1] == ff / 16);
        }
        {   /* ssm_ab whole on every rank; the head R16 whole with the whole-vocab logits; the trellis table whole */
            for (int l : { 0, 2 }) {
                char n[128];
                std::snprintf(n, sizeof n, "blk.%d.ssm_ab.weight.record", l);
                const RecWeight* c = recw(n);
                assert(c && c->d.shard == RAD_SHARD_NONE && c->d.shape[0] == 128 / 16 &&
                       c->d.shape[1] == ktqi_row_words(5120, 64));
            }
            const RecWeight* h = recw("output.weight.record");
            assert(h && h->d.shard == RAD_SHARD_NONE && h->d.shape[0] == 248320 / 16 &&
                   h->d.shape[1] == ktqi_row_words(5120, 56));
            const RecWeight* e = recw("token_embd.record");
            assert(e && e->d.shard == RAD_SHARD_NONE && e->d.shape[0] == 248320 / 16 &&
                   e->d.shape[1] == ktqi_row_words(5120, 30));
            const RecBuf* lg = nullptr;
            for (const auto& bf : b.bufs) if (bf.name == "logits") lg = &bf;
            assert(lg && lg->d.shape[1] == 248320 && lg->d.dtype == RAD_F32);
            int n_ar_plain = 0, n_ar_ov = 0;
            for (const auto& o : b.ops) {
                if (o.op != "all_reduce" || !o.resolved) continue;
                bool is_ov = false;
                for (const auto& p : o.p)
                    if (p.key == "overlap" && p.ival > 0) is_ov = true;
                if (is_ov) ++n_ar_ov;
                else       ++n_ar_plain;
            }
            assert(n_ar_plain == 8);   /* 3 GDN out + 1 attention o + 4 MLP down; whole embed reduces nothing */
            assert(n_ar_ov == (world == 2 ? 8 : 0));   /* TP2 max_tok>=1024 declares overlap=1 ARs for step_pipelined */
        }
        for (int rank : { 0, (int)W - 1 }) {
            RadBuildCtx ctxr = make_ctx(rank, world, 4096, 262144);
            RadBuilder br{};
            assert(qwen35_ktq::declare(&br, &m, &ctxr) == RAD_OK);
            RadCtx c{};
            static std::vector<int32_t> toks;
            toks.assign(16, 0);
            static int32_t out1[1] = { 0 };
            static int32_t cu[3] = { 0, 16, 16 };
            c.rank = rank;
            RadBatch batch{};
            batch.n_tok = 16; batch.n_seq = 1; batch.n_out = 1;
            batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
            batch.phase = RAD_PHASE_PREFILL;
            qwen35_ktq::step(&c, &batch);
            const auto lint = lint_step(br, { &c });
            assert(report_lint(lint) == 0);
        }
        printf("  -> OK (world %d: the trunk's planes at the rank's extents, ssm_ab / R16 head / trellis table whole, "
               "8 all_reduces, lint clean at both edge ranks)\n", world);
    }
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

/* ---- the routed build (qwen35moe_ktq, the second translation unit of the same source): the
 * container and the experts' form by their refusal classes, then the full 64-layer declaration
 * and a step. The experts are ktqi records whole on the rank (the wrapper's name fallback);
 * the shared expert plain bf16; the trunk (attention, GDN, the head) this plugin's own. */
RadModelMeta make_qwen35moe_meta() {
    RadModelMeta m = make_qwen35_meta(64);
    m.name = "test-qwen35moe-mini";
    m.n_expert = 8;
    m.n_expert_used = 4;
    m.n_expert_shared = 1;
    m.n_ff = 1024;   /* the routed expert's intermediate width */
    m.n_vocab = 512;
    static const char* keys[] = { "shared_expert_intermediate_size", "mtp_num_hidden_layers" };
    static const char* vals[] = { "512", "1" };
    m.n_kv = 2;
    m.kv_key = keys;
    m.kv_val = vals;
    return m;
}

void test_moe_ktqi() {
    printf("[TEST] Checking the routed build (qwen35moe, the second CU of the same source)...\n");

    {   /* the dense build refuses a routed container by name */
        RadModelMeta m = make_qwen35moe_meta();
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        reg_all_ktqi(m);
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_E_UNSUPPORTED);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        printf("  -> OK (the dense build refuses a routed container by name)\n");
    }
    {   /* the routed build refuses a dense container by name */
        RadModelMeta m = make_qwen35_meta(4);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        RadBuilder b{};
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_E_UNSUPPORTED);
        printf("  -> OK (the routed build refuses a dense container by name)\n");
    }
    {   /* plain bf16 experts: the form the ktqi build does not read */
        RadModelMeta m = make_qwen35moe_meta();
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        reg_all_ktqi(m);
        EXPERTS_PLAIN = 1;
        RadBuilder b{};
        int r = qwen35moe_ktq::declare(&b, &m, &ctx);
        EXPERTS_PLAIN = 0;
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(r == RAD_E_UNSUPPORTED);
        printf("  -> OK (plain bf16 experts refused)\n");
    }
    {   /* a codebook the ktqi read refuses, on one expert */
        RadModelMeta m = make_qwen35moe_meta();
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        reg_all_ktqi(m);
        V3_ALL_NAMES.push_back("blk.3.ffn_gate_up_exps.0.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, KTQI_CB_MAD, 1, 2048, 5120 });
        V3_ALL.back().bad_cb = 1;
        V3_WEIGHTS = V3_ALL.data(); N_V3 = (int)V3_ALL.size();
        RadBuilder b{};
        int r = qwen35moe_ktq::declare(&b, &m, &ctx);
        V3_ALL.pop_back(); V3_ALL_NAMES.pop_back();
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(r == RAD_E_DTYPE);
        printf("  -> OK (a codebook the read refuses is refused by name)\n");
    }
    {   /* an uneven expert split refuses when EP fallback applies; width-sharding serves it when divisible */
        struct WholeEnvGuard {
            bool had = false;
            std::string prev;
            WholeEnvGuard() {
                if (const char* p = std::getenv("RADIANCE_EXPERTS_WHOLE")) { had = true; prev = p; }
            }
            ~WholeEnvGuard() {
                if (had) setenv("RADIANCE_EXPERTS_WHOLE", prev.c_str(), 1);
                else unsetenv("RADIANCE_EXPERTS_WHOLE");
            }
        } env_guard;

        /* 1) n_ff = 640 at world = 4 is not divisible by 4 * 128 -> EP fallback -> 6 % 4 refuses */
        const int64_t saved_ff = TEST_N_FF_EXP;
        TEST_N_FF_EXP = 640;
        {
            RadModelMeta m = make_qwen35moe_meta();
            m.n_ff = 640;
            m.n_expert = 6; m.n_expert_used = 2;
            reg_all_ktqi(m);
            RadBuildCtx ctx = make_ctx(0, 4, 128, 262144);
            RadBuilder b{};
            int r = qwen35moe_ktq::declare(&b, &m, &ctx);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(r == RAD_E_UNSUPPORTED);
        }
        TEST_N_FF_EXP = saved_ff;

        /* 2) n_ff = 1024 at world = 4 is divisible -> width-sharding succeeds for n_expert = 6;
         *    setting RADIANCE_EXPERTS_WHOLE=1 forces EP fallback and refuses 6 % 4 */
        {
            RadModelMeta m = make_qwen35moe_meta();
            m.n_expert = 6; m.n_expert_used = 2;
            reg_all_ktqi(m);
            RadBuildCtx ctx = make_ctx(0, 4, 128, 262144);
            RadBuilder b{};
            unsetenv("RADIANCE_EXPERTS_WHOLE");
            assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
            assert(qwen35moe_ktq::g_model[0].moecfg.n_expert == 6);
            assert(qwen35moe_ktq::g_model[0].moecfg.expert_base == 0);
            assert(qwen35moe_ktq::g_model[0].moecfg.n_ff_exp == 256);

            setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
            reg_all_ktqi(m);
            RadBuilder bw{};
            int rw = qwen35moe_ktq::declare(&bw, &m, &ctx);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(rw == RAD_E_UNSUPPORTED);
        }
        printf("  -> OK (uneven expert split succeeds under width-sharding, refuses under EP fallback)\n");
    }
    {   /* the shared compute slices by columns over the replicated weights; a shared width that
         * cannot divide into 128-blocks over the ranks refuses */
        static const char* vk[] = { "shared_expert_intermediate_size" };
        static const char* vv[] = { "384" };
        RadModelMeta m = make_qwen35moe_meta();
        m.n_kv = 1; m.kv_key = vk; m.kv_val = vv;
        reg_all_ktqi(m);
        RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);
        RadBuilder b{};
        int r = qwen35moe_ktq::declare(&b, &m, &ctx);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(r == RAD_E_INVAL);
        printf("  -> OK (a shared width that does not divide into 128-blocks over the ranks is "
               "refused by name)\n");
    }
    {   /* the full 64-layer declaration: the routed arm, the shared one, the trunk */
        RadModelMeta m = make_qwen35moe_meta();
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        reg_all_ktqi(m);
        RadBuilder b{};
        int r = qwen35moe_ktq::declare(&b, &m, &ctx);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(r == RAD_OK);
        int n_gu = 0, n_dn = 0, n_gdn = 0, n_attn = 0;
        for (const auto& op : b.ops) {
            if (op.op == "moe_ktq_gate_up") ++n_gu;
            else if (op.op == "moe_ktq_down") ++n_dn;
            else if (op.op == "gdn_conv_prep") ++n_gdn;
            else if (op.op == "attn_paged") ++n_attn;
        }
        assert(n_gu == 64 && n_dn == 64);
        assert(n_gdn == 48 && n_attn == 16);
        printf("  -> OK (64 layers: 64 routed expert pairs, 48 GDN, 16 full attention)\n");
    }
    {   /* the step: the plugin's norm leg, the routed ops, the shared arm */
        RadModelMeta m = make_qwen35moe_meta();
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        reg_all_ktqi(m);
        RadBuilder b{};
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        RadCtx c{};
        c.rank = 0;
        int32_t toks[16] = {0};
        int32_t out[1] = {0};
        int32_t cu[3] = {0, 16, 16};
        RadBatch batch{};
        batch.n_tok = 16;
        batch.n_seq = 1;
        batch.n_out = 1;
        batch.token_ids = toks;
        batch.out_ids = out;
        batch.cu_seqlens = cu;
        qwen35moe_ktq::step(&c, &batch);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        bool saw_norm = false, saw_gu = false, saw_dn = false, saw_shexp = false;
        for (const auto& issue : c.issues) {
            const RecOp* d = b.op_of(issue.op);
            if (!d) continue;
            if (d->op == "rmsnorm") saw_norm = true;
            else if (d->op == "moe_ktq_gate_up") saw_gu = true;
            else if (d->op == "moe_ktq_down") saw_dn = true;
            else if (d->op == "gemm_nt") {
                for (const auto& p : d->p)
                    if (p.key == "N" && p.ival == 1) saw_shexp = true;   /* the separate shared gate */
            }
        }
        /* The fused router of 2.3.0 writes the shared gate itself (its second weight) and the separate
         * N=1 gemm stays unissued: the gate is there when the fused op carries it. */
        if (!saw_shexp)
            for (const auto& op : b.ops) {
                if (op.op != "router_gemm_topk_scatter" || op.w.size() != 2) continue;
                if (b.weights[op.w[1] - 1].name.find("ffn_gate_shexp") != std::string::npos)
                    saw_shexp = true;
            }
        assert(saw_norm && saw_gu && saw_dn && saw_shexp);
        printf("  -> OK (the step issues the norm leg, the routed ops and the shared gate)\n");
    }
}

/* The routed build at tensor parallelism 2 (width-sharded default when n_ff % (world * 128) == 0):
 * every rank owns all n_expert_all experts at 1/world width (expert_base == 0, gate_up record and
 * svh RAD_SHARD_ROW with 2 row_parts, down record and suh RAD_SHARD_COL), the router scores the
 * model's expert count, the shared compute slices its columns over the replicated weights, and each
 * layer's tape ends gather -> all_reduce -> residual add. */
void test_moe_ktqi_tp2() {
    printf("[TEST] Checking the routed build at tensor parallelism 2 (width-sharded default)...\n");
    const int64_t NL = 64;
    const int64_t NE = 8;    /* all 8 experts on each rank */
    const int64_t F  = 512;  /* 1024 / 2 per rank */
    const int64_t SH = 512;  /* the moe meta's shared_expert_intermediate_size */
    /* The single-rank declare of the same container gives the full planes' shapes for comparison. */
    RadModelMeta m1 = make_qwen35moe_meta();
    reg_all_ktqi(m1);
    RadBuildCtx ctx1 = make_ctx(0, 1, 4096, 262144);
    RadBuilder b1{};
    assert(qwen35moe_ktq::declare(&b1, &m1, &ctx1) == RAD_OK);
    V3_WEIGHTS = nullptr; N_V3 = 0;
    auto refw = [&](const std::string& n) -> const RecWeight* {
        for (const auto& w : b1.weights) if (w.name == n) return &w;
        return nullptr;
    };
    auto same_shape = [](const RecWeight* a, const RecWeight* b) {
        if (!a || !b || a->d.rank != b->d.rank || a->d.dtype != b->d.dtype ||
            a->d.shard != b->d.shard || a->d.n_row_parts != b->d.n_row_parts)
            return false;
        for (int i = 0; i < (int)a->d.rank && i < RAD_MAX_RANK; ++i)
            if (a->d.shape[i] != b->d.shape[i]) return false;
        for (int i = 0; i < a->d.n_row_parts && i < RAD_MAX_ROW_PARTS; ++i)
            if (a->d.row_parts[i] != b->d.row_parts[i]) return false;
        return true;
    };
    std::vector<std::pair<int64_t, int64_t>> tiles[2];
    for (int rnk = 0; rnk < 2; ++rnk) {
        RadModelMeta m = make_qwen35moe_meta();
        reg_all_ktqi(m);
        RadBuildCtx ctx = make_ctx(rnk, 2, 4096, 262144);
        RadBuilder b{};
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(qwen35moe_ktq::g_model[rnk].moecfg.expert_base == 0);
        assert(qwen35moe_ktq::g_model[rnk].moecfg.probed_expert == 0);
        assert(qwen35moe_ktq::g_model[rnk].moecfg.n_expert == NE);
        assert(qwen35moe_ktq::g_model[rnk].moecfg.n_expert_all == NE);
        assert(qwen35moe_ktq::g_model[rnk].moecfg.n_ff_exp == F);
        const RecOp *gu = nullptr, *dn = nullptr;
        int n_ar_decl = 0, n_router = 0;
        for (const auto& op : b.ops) {
            if (op.op == "moe_ktq_gate_up" && !gu) gu = &op;
            if (op.op == "moe_ktq_down" && !dn) dn = &op;
            if (op.op == "all_reduce") ++n_ar_decl;
            if (op.op == "router_gemm_topk_scatter") {
                bool wide = false;
                for (const auto& q : op.p)
                    if (q.key == "n_expert" && q.ival == m.n_expert) wide = true;
                if (wide) ++n_router;   /* the router, model-wide */
            }
        }
        assert(gu && dn);
        /* Every rank's parity tables name all NE experts in parity order (even then odd) with
         * expert_base == 0: record, suh, suh.1, svh, down's suh; down: record, suh, svh. */
        assert((int)gu->w.size() == 5 * NE);
        const auto gu_name = [&](int i) { return b.weights[gu->w[(size_t)i] - 1].name; };
        assert(gu_name(0) == "blk.0.ffn_gate_up_exps.0.weight.record");
        assert(gu_name(5 * NE / 2 + NE / 2 - 1) ==
               "blk.0.ffn_gate_up_exps." + std::to_string(NE - 1) + ".weight.record");
        assert((int)dn->w.size() == 3 * NE);
        const auto dn_name = [&](int i) { return b.weights[dn->w[(size_t)i] - 1].name; };
        assert(dn_name(0) == "blk.0.ffn_down_exps.0.weight.record");
        assert(dn_name(3 * NE / 2 + NE / 2 - 1) ==
               "blk.0.ffn_down_exps." + std::to_string(NE - 1) + ".weight.record");
        /* Width-sharded experts: gate_up record/svh use RAD_SHARD_ROW with 2 row_parts;
         * down record/suh use RAD_SHARD_COL; gate_up suh/suh.1 and down svh stay RAD_SHARD_NONE. */
        auto recw2 = [&](const std::string& n) -> const RecWeight* {
            for (const auto& w : b.weights) if (w.name == n) return &w;
            return nullptr;
        };
        for (int e2 = 0; e2 < (int)NE; ++e2) {
            char gu_nm[96], dn_nm[96], nm2[128];
            std::snprintf(gu_nm, sizeof gu_nm, "blk.0.ffn_gate_up_exps.%d.weight.record", e2);
            std::snprintf(dn_nm, sizeof dn_nm, "blk.0.ffn_down_exps.%d.weight.record", e2);
            const RecWeight* gur = recw2(gu_nm);
            const RecWeight* gu1 = refw(gu_nm);
            assert(gur && gu1 && !gur->span_set);
            assert(gur->d.shard == RAD_SHARD_ROW && gur->d.n_row_parts == 2 &&
                   gur->d.row_parts[0] == F / 16 && gur->d.row_parts[1] == F / 16 &&
                   gur->d.shape[0] == (2 * F) / 16 && gur->d.shape[0] == gu1->d.shape[0] / 2 &&
                   gur->d.shape[1] == gu1->d.shape[1]);
            std::snprintf(nm2, sizeof nm2, "blk.0.ffn_gate_up_exps.%d.weight.suh", e2);
            const RecWeight* gus = recw2(nm2);
            assert(gus && gus->d.shard == RAD_SHARD_NONE && gus->d.shape[0] == 1 && gus->d.shape[1] == 5120);
            std::snprintf(nm2, sizeof nm2, "blk.0.ffn_gate_up_exps.%d.weight.suh.1", e2);
            const RecWeight* gus1 = recw2(nm2);
            assert(gus1 && gus1->d.shard == RAD_SHARD_NONE && gus1->d.shape[0] == 1 && gus1->d.shape[1] == 5120);
            std::snprintf(nm2, sizeof nm2, "blk.0.ffn_gate_up_exps.%d.weight.svh", e2);
            const RecWeight* guv = recw2(nm2);
            assert(guv && guv->d.shard == RAD_SHARD_ROW && guv->d.n_row_parts == 2 &&
                   guv->d.row_parts[0] == F && guv->d.row_parts[1] == F &&
                   guv->d.shape[0] == 2 * F && guv->d.shape[1] == 1);

            const RecWeight* dnr = recw2(dn_nm);
            const RecWeight* dn1 = refw(dn_nm);
            assert(dnr && dn1 && !dnr->span_set);
            assert(dnr->d.shard == RAD_SHARD_COL && dnr->d.n_row_parts == 0 &&
                   dnr->d.shape[0] == dn1->d.shape[0] && dnr->d.shape[1] == ktqi_row_words(F, 64));
            std::snprintf(nm2, sizeof nm2, "blk.0.ffn_down_exps.%d.weight.suh", e2);
            const RecWeight* dns = recw2(nm2);
            assert(dns && dns->d.shard == RAD_SHARD_COL && dns->d.shape[0] == 1 && dns->d.shape[1] == F);
            std::snprintf(nm2, sizeof nm2, "blk.0.ffn_down_exps.%d.weight.svh", e2);
            const RecWeight* dnv = recw2(nm2);
            assert(dnv && dnv->d.shard == RAD_SHARD_NONE && dnv->d.shape[0] == 5120 && dnv->d.shape[1] == 1);
        }
        for (const auto& bf : b.bufs) {
            if (bf.name == "moe_off") assert(bf.d.shape[0] == NE + 1);
            if (bf.name == "moe_cnt") assert(bf.d.shape[0] == NE);
        }
        /* the shared arm: the weights map whole on every rank, the rank's planes declare the
         * slice it computes; across the two ranks the spans tile the shared width (no gap, no
         * overlap), and the one-row gate stays whole */
        const char* sh_names[] = { "blk.0.ffn_gate_up_shexp.weight",
                                   "blk.0.ffn_down_shexp.weight",
                                   "blk.0.ffn_gate_shexp.weight" };
        for (int s = 0; s < 3; ++s) {
            const RecWeight* w1 = refw(sh_names[s]);
            const RecWeight* w2 = recw2(sh_names[s]);
            assert(w1 && w2);
            if (s == 2) {
                assert(!w2->span_set && same_shape(w1, w2));
                continue;
            }
            assert(w2->span_set && w2->span_hi > w2->span_lo);
            tiles[s].push_back({ w2->span_lo, w2->span_hi });
        }
        if (rnk == 1)
            for (int s = 0; s < 2; ++s) {
                assert(tiles[s].size() == 2);
                assert(tiles[s][0].first == 0 && tiles[s][1].second == SH);   /* the whole */
                assert(tiles[s][0].second == tiles[s][1].first);              /* no gap, no overlap */
            }
        /* the router reads the model's expert count; the collective is declared a layer */
        assert(n_router == NL);
        assert(n_ar_decl >= NL);
        /* the shared compute halves its columns over the replicated weights */
        const RadBufDecl* bl = nullptr;
        for (const auto& x : b.bufs)
            if (x.name == std::string("shexp_gate_up")) bl = &x.d;
        assert(bl && bl->shape[1] == 2 * SH / 2);   /* the rank's columns */
        bl = nullptr;
        for (const auto& x : b.bufs)
            if (x.name == std::string("shexp_ffn")) bl = &x.d;
        assert(bl && bl->shape[1] == SH / 2);
        /* a decode step: the fold's gather, the collective, the residual add, in that order */
        RadCtx c{};
        c.rank = rnk;
        c.world = 2;
        std::vector<int32_t> toks(16, 0);
        int32_t out1[1] = {0};
        static std::vector<int32_t> cu2 = {0, 16, 16};
        RadBatch batch{};
        batch.n_tok = 16; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu2.data();
        batch.phase = RAD_PHASE_DECODE;
        qwen35moe_ktq::step(&c, &batch);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        std::vector<std::string> names;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            names.push_back(o ? o->op : std::string("?"));
        }
        auto is_res_fold = [&](size_t idx) {
            return names[idx] == "add" || names[idx] == "add_rmsnorm" || names[idx] == "ar_rmsnorm" ||
                   names[idx] == KTQI_OP_ACTQ;
        };
        int n_issue_gu = 0, n_arn = 0, n_fixed_order = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "moe_ktq_gate_up") ++n_issue_gu;
            if (names[i] == "ar_rmsnorm") ++n_arn;
            if (names[i] != "moe_gather") continue;
            size_t j = i + 1;
            for (; j < names.size() && names[j] != "all_reduce" && names[j] != "ar_rmsnorm"; ++j)
                assert(!is_res_fold(j));   /* the collective before the residual add/fold */
            if (j < names.size() && names[j] == "ar_rmsnorm") {
                ++n_fixed_order;
                continue;
            }
            size_t k = j + 1;
            for (; k < names.size() && !is_res_fold(k); ++k) {}
            if (j < names.size() && k < names.size()) ++n_fixed_order;
        }
        assert(n_issue_gu == NL);
        assert(n_arn == 2 * NL);   /* 4 MoeNorm + 3 inter-layer GDN/Attn + 1 final norm */
        assert(n_fixed_order == NL);
        const auto dec = kit(b, { 1 }, {});
        const auto v = run_passes(b, qwen35moe_ktq::step, { dec.get() }, rnk, 2);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        printf("  -> OK (rank %d: width-sharded experts with 2 row_parts/col shard, "
               "the router model-wide, the shared arm sliced over complementary spans, "
               "%d collectives folded via %d ar_rmsnorm)\n", rnk, n_fixed_order, n_arn);
    }
    /* When wire_exact is off (lossy wire with min_bytes=0) or KTQ_FUSE_ADDNORM is off,
     * standalone all_reduce -> add/add_rmsnorm ordering is preserved. */
    {
        RadModelMeta m = make_qwen35moe_meta();
        m.n_layers = 4;
        reg_all_ktqi(m);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 4096, 262144);
        ctx.tp_wire_lossy = 1;
        ctx.tp_wire_min_bytes = 0;
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        const auto dec = kit(b, { 1 }, {});
        const auto v = run_passes(b, qwen35moe_ktq::step, { dec.get() }, 0, 2);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        int n_ar = 0, n_arn = 0;
        for (const auto& is : v[0]->issues) {
            const RecOp* o = b.op_of(is.op);
            if (o && o->op == "all_reduce") ++n_ar;
            if (o && o->op == "ar_rmsnorm") ++n_arn;
        }
        assert(n_ar == 1 + 2 * 4 && n_arn == 0);
    }
}

/* Additional width-sharding and EP fallback coverage:
 * 1) world == 4 width-sharding (n_ff = 512 -> 512 / 4 = 128 per rank).
 * 2) Non-divisible EP fallback (world == 2 at n_ff = 384; world == 4 at n_ff = 640).
 * 3) RADIANCE_EXPERTS_WHOLE=1 EP fallback at world == 2 (n_ff = 1024). */
void test_moe_ktqi_width_shard_and_ep_fallbacks() {
    printf("[TEST] Checking MoE TP4 width-sharding (512/4=128), non-divisible EP fallback, "
           "and RADIANCE_EXPERTS_WHOLE=1 fallback...\n");

    struct TestStateGuard {
        int64_t saved_ff = TEST_N_FF_EXP;
        bool had_env = false;
        std::string prev_env;
        TestStateGuard() {
            if (const char* p = std::getenv("RADIANCE_EXPERTS_WHOLE")) {
                had_env = true;
                prev_env = p;
            }
        }
        ~TestStateGuard() {
            TEST_N_FF_EXP = saved_ff;
            if (had_env) setenv("RADIANCE_EXPERTS_WHOLE", prev_env.c_str(), 1);
            else unsetenv("RADIANCE_EXPERTS_WHOLE");
        }
    } guard;

    auto recw = [](const RadBuilder& b, const std::string& n) -> const RecWeight* {
        for (const auto& w : b.weights) if (w.name == n) return &w;
        return nullptr;
    };

    /* 1. world == 4 width-sharding: n_ff = 512 -> 128 per rank. */
    unsetenv("RADIANCE_EXPERTS_WHOLE");
    TEST_N_FF_EXP = 512;
    for (int rnk : { 0, 3 }) {
        RadModelMeta m = make_qwen35moe_meta();
        m.n_layers = 4;
        m.n_ff = 512;
        reg_all_ktqi(m);
        RadBuildCtx ctx = make_ctx(rnk, 4, 2048, 262144);
        RadBuilder b{};
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        const auto& mc = qwen35moe_ktq::g_model[rnk].moecfg;
        assert(mc.expert_base == 0 && mc.probed_expert == 0);
        assert(mc.n_expert == 8 && mc.n_expert_all == 8 && mc.n_ff_exp == 128);

        const RecWeight* gur = recw(b, "blk.0.ffn_gate_up_exps.0.weight.record");
        const RecWeight* guv = recw(b, "blk.0.ffn_gate_up_exps.0.weight.svh");
        const RecWeight* dnr = recw(b, "blk.0.ffn_down_exps.0.weight.record");
        const RecWeight* dns = recw(b, "blk.0.ffn_down_exps.0.weight.suh");
        assert(gur && gur->d.shard == RAD_SHARD_ROW && gur->d.n_row_parts == 2 &&
               gur->d.row_parts[0] == 128 / 16 && gur->d.row_parts[1] == 128 / 16 &&
               gur->d.shape[0] == 256 / 16);
        assert(guv && guv->d.shard == RAD_SHARD_ROW && guv->d.n_row_parts == 2 &&
               guv->d.row_parts[0] == 128 && guv->d.row_parts[1] == 128 &&
               guv->d.shape[0] == 256);
        assert(dnr && dnr->d.shard == RAD_SHARD_COL &&
               dnr->d.shape[1] == ktqi_row_words(128, 64));
        assert(dns && dns->d.shard == RAD_SHARD_COL && dns->d.shape[1] == 128);

        const auto dec = kit(b, { 1 }, {});
        const auto v = run_passes(b, qwen35moe_ktq::step, { dec.get() }, rnk, 4);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
    }

    /* 2. Non-divisible intermediate width -> EP fallback. */
    struct EpCase { int world; int64_t n_ff; };
    for (const EpCase& ec : { EpCase{ 2, 384 }, EpCase{ 4, 640 } }) {
        TEST_N_FF_EXP = ec.n_ff;
        const int64_t per = 8 / ec.world;
        for (int rnk : { 0, ec.world - 1 }) {
            RadModelMeta m = make_qwen35moe_meta();
            m.n_layers = 4;
            m.n_ff = ec.n_ff;
            reg_all_ktqi(m);
            RadBuildCtx ctx = make_ctx(rnk, ec.world, 2048, 262144);
            RadBuilder b{};
            assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;

            const auto& mc = qwen35moe_ktq::g_model[rnk].moecfg;
            assert(mc.n_expert == per && mc.n_expert_all == 8);
            assert(mc.expert_base == rnk * per && mc.probed_expert == mc.expert_base);
            assert(mc.n_ff_exp == ec.n_ff);

            const RecOp *gu = nullptr, *dn = nullptr;
            for (const auto& op : b.ops) {
                if (op.op == "moe_ktq_gate_up" && !gu) gu = &op;
                if (op.op == "moe_ktq_down" && !dn) dn = &op;
            }
            assert(gu && dn && (int)gu->w.size() == 5 * per && (int)dn->w.size() == 3 * per);
            const std::string first_gu = "blk.0.ffn_gate_up_exps." + std::to_string(rnk * per) + ".weight.record";
            const std::string first_dn = "blk.0.ffn_down_exps." + std::to_string(rnk * per) + ".weight.record";
            assert(b.weights[gu->w[0] - 1].name == first_gu);
            assert(b.weights[dn->w[0] - 1].name == first_dn);
            const RecWeight* gur = recw(b, first_gu);
            const RecWeight* dnr = recw(b, first_dn);
            assert(gur && gur->d.shard == RAD_SHARD_NONE && gur->d.n_row_parts == 0 &&
                   gur->d.shape[0] == (2 * ec.n_ff) / 16);
            assert(dnr && dnr->d.shard == RAD_SHARD_NONE &&
                   dnr->d.shape[1] == ktqi_row_words(ec.n_ff, 64));
            for (const auto& bf : b.bufs) {
                if (bf.name == "moe_off") assert(bf.d.shape[0] == per + 1);
                if (bf.name == "moe_cnt") assert(bf.d.shape[0] == per);
            }

            const auto dec = kit(b, { 1 }, {});
            const auto v = run_passes(b, qwen35moe_ktq::step, { dec.get() }, rnk, ec.world);
            assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        }
    }

    /* 3. RADIANCE_EXPERTS_WHOLE=1 forces EP fallback at world == 2 even when divisible (n_ff = 1024). */
    TEST_N_FF_EXP = 1024;
    setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
    {
        RadModelMeta m1 = make_qwen35moe_meta();
        reg_all_ktqi(m1);
        RadBuildCtx ctx1 = make_ctx(0, 1, 4096, 262144);
        RadBuilder b1{};
        assert(qwen35moe_ktq::declare(&b1, &m1, &ctx1) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        for (int rnk = 0; rnk < 2; ++rnk) {
            RadModelMeta m = make_qwen35moe_meta();
            reg_all_ktqi(m);
            RadBuildCtx ctx = make_ctx(rnk, 2, 4096, 262144);
            RadBuilder b{};
            assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;

            const int64_t PER = 4;
            const auto& mc = qwen35moe_ktq::g_model[rnk].moecfg;
            assert(mc.n_expert == PER && mc.n_expert_all == 8);
            assert(mc.expert_base == rnk * PER && mc.probed_expert == mc.expert_base);
            assert(mc.n_ff_exp == 1024);

            const RecOp *gu = nullptr, *dn = nullptr;
            for (const auto& op : b.ops) {
                if (op.op == "moe_ktq_gate_up" && !gu) gu = &op;
                if (op.op == "moe_ktq_down" && !dn) dn = &op;
            }
            assert(gu && dn && (int)gu->w.size() == 5 * PER && (int)dn->w.size() == 3 * PER);
            const auto gu_name = [&](int i) { return b.weights[gu->w[(size_t)i] - 1].name; };
            const auto dn_name = [&](int i) { return b.weights[dn->w[(size_t)i] - 1].name; };
            assert(gu_name(0) == "blk.0.ffn_gate_up_exps." + std::to_string(PER * rnk) + ".weight.record");
            assert(gu_name(5 * PER / 2 + 1) ==
                   "blk.0.ffn_gate_up_exps." + std::to_string(PER * rnk + PER - 1) + ".weight.record");
            assert(dn_name(0) == "blk.0.ffn_down_exps." + std::to_string(PER * rnk) + ".weight.record");
            assert(dn_name(3 * PER / 2 + 1) ==
                   "blk.0.ffn_down_exps." + std::to_string(PER * rnk + PER - 1) + ".weight.record");

            for (int e2 = 0; e2 < (int)PER; ++e2) {
                std::string gun = "blk.0.ffn_gate_up_exps." + std::to_string(PER * rnk + e2) + ".weight.record";
                std::string dnn = "blk.0.ffn_down_exps." + std::to_string(PER * rnk + e2) + ".weight.record";
                const RecWeight* gur = recw(b, gun);
                const RecWeight* gu1 = recw(b1, gun);
                const RecWeight* dnr = recw(b, dnn);
                const RecWeight* dn1 = recw(b1, dnn);
                assert(gur && gu1 && !gur->span_set && gur->d.shard == RAD_SHARD_NONE &&
                       gur->d.n_row_parts == 0 && gur->d.shape[0] == gu1->d.shape[0] &&
                       gur->d.shape[1] == gu1->d.shape[1]);
                assert(dnr && dn1 && !dnr->span_set && dnr->d.shard == RAD_SHARD_NONE &&
                       dnr->d.shape[0] == dn1->d.shape[0] && dnr->d.shape[1] == dn1->d.shape[1]);
            }

            const auto dec = kit(b, { 1 }, {});
            const auto v = run_passes(b, qwen35moe_ktq::step, { dec.get() }, rnk, 2);
            assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        }
    }

    printf("  -> OK (TP4 512/4=128 width-sharding, non-divisible EP fallback, RADIANCE_EXPERTS_WHOLE=1 EP fallback)\n");
}

/* The MTP head on the routed build (rad_block_mtp_ktq.h, MtpBlockKTQ): declared at the virtual layer
 * = n_layers when the container carries the head and the deployment speculates, its experts on the expert-parallel
 * split over the trunk's moecfg, the serial drafter at the deployment's depth, and the history pass's
 * tape gather -> embed -> the pre-norms -> fc -> the head's layer -> mtp.norm -> the lm. */
void test_moe_mtp() {
    printf("[TEST] Checking the MTP drafter on the routed build (declare, tape, refusals)...\n");

    {   /* at max_spec > 0 the head rides the virtual layer, the serial drafter at the depth */
        RadModelMeta m = make_qwen35moe_meta();
        reg_all_ktqi(m, true, true);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_spec = 2;
        RadBuilder b{};
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        auto has = [&](const char* n) {
            for (const auto& w : b.weights) if (w.name == n) return true;
            return false;
        };
        auto has_row = [&](const char* n) {   /* a linear lands as its .record plane when ktqi */
            return has(n) || has((std::string(n) + ".record").c_str());
        };
        /* the head's singles and buffers: fc reads the level's trellis, so it declares as planes */
        assert((has_row("mtp.fc.weight")) &&
               has("mtp.norm.weight") && has("mtp.pre_fc_norm_hidden.weight") &&
               has("mtp.pre_fc_norm_embedding.weight"));
        for (const char* n : { "mtp_h", "mtp_e", "mtp_c", "mtp_x" }) {
            bool f = false;
            for (const auto& x : b.bufs) f = f || (x.name == n);
            assert(f);
        }
        /* the virtual layer's rows: the head's attention and its experts (the twin's naming) */
        const int nat = (int)m.n_layers;
        char nm[128];
        for (const char* stem : { "attn_qg", "attn_k", "attn_v", "attn_output", "ffn_norm" }) {
            std::snprintf(nm, sizeof nm, "blk.%d.%s.weight", nat, stem);
            assert(has_row(nm));
        }
        for (int e = 0; e < (int)m.n_expert; ++e) {
            std::snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_exps.%d.weight", nat, e);
            assert(has_row(nm));
            std::snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.%d.weight", nat, e);
            assert(has_row(nm));
        }
        /* the serial drafter, at the deployment's depth; the bf16 head proposes through the
         * sampler chain (no 2-bit proposal buffer in this cut) */
        assert(b.drafter.kind == RAD_DRAFT_SERIAL && b.drafter.depth == 2 &&
               b.drafter.proposal == 0 && b.drafter_name == "mtp");
        printf("  -> OK (the head at layer %d: fc + the singles, the attention and expert rows, "
               "the serial drafter at depth 2)\n", nat);
    }
    {   /* at max_spec 0 nothing of the head declares: the weights cost nothing unshipped */
        RadModelMeta m = make_qwen35moe_meta();
        reg_all_ktqi(m, true, true);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        RadBuilder b{};
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        auto finds = [&](const std::string& n) {
            for (const auto& w : b.weights) if (w.name == n) return true;
            return false;
        };
        bool any = finds("mtp.fc.weight") || finds("mtp.fc.weight.record") ||
                   finds("mtp.norm.weight") ||
                   finds("blk." + std::to_string(m.n_layers) + ".attn_qg.weight") ||
                   finds("blk." + std::to_string(m.n_layers) + ".attn_qg.weight.record");
        assert(!any && b.drafter_name.empty());
        printf("  -> OK (max_spec 0: none of the head declares)\n");
    }
    {   /* more than one MTP layer is refused by name */
        RadModelMeta m = make_qwen35moe_meta();
        static const char* k_two[] = { "shared_expert_intermediate_size", "mtp_num_hidden_layers" };
        static const char* v_two[] = { "512", "2" };
        m.n_kv = 2; m.kv_key = k_two; m.kv_val = v_two;
        reg_all_ktqi(m, true, true);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_spec = 2;
        RadBuilder b{};
        AbStderr ce;
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_E_UNSUPPORTED);
        const std::string err = ce.text();
        assert(err.find("nextn_predict_layers") != std::string::npos &&
               err.find("mtp.layers.0") != std::string::npos);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        printf("  -> OK (two MTP layers refused by name)\n");
    }
    {   /* at tp 2 the head's experts follow the trunk's moecfg split (width-sharded by default,
         * EP fallback when RADIANCE_EXPERTS_WHOLE=1) and its replicated rows stay whole */
        struct WholeEnvGuard {
            bool had = false;
            std::string prev;
            WholeEnvGuard() {
                if (const char* p = std::getenv("RADIANCE_EXPERTS_WHOLE")) { had = true; prev = p; }
            }
            ~WholeEnvGuard() {
                if (had) setenv("RADIANCE_EXPERTS_WHOLE", prev.c_str(), 1);
                else unsetenv("RADIANCE_EXPERTS_WHOLE");
            }
        } env_guard;

        RadModelMeta m1 = make_qwen35moe_meta();
        reg_all_ktqi(m1, true, true);
        RadBuildCtx ctx1 = make_ctx(0, 1, 128, 262144);
        ctx1.max_spec = 2;
        RadBuilder b1{};
        assert(qwen35moe_ktq::declare(&b1, &m1, &ctx1) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        auto w1_of = [&](const std::string& n) -> const RecWeight* {
            for (const auto& w : b1.weights) if (w.name == n) return &w;
            return nullptr;
        };
        for (int whole : { 0, 1 }) {
            if (whole) setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
            else unsetenv("RADIANCE_EXPERTS_WHOLE");
            for (int rnk = 0; rnk < 2; ++rnk) {
                RadModelMeta m = make_qwen35moe_meta();
                reg_all_ktqi(m, true, true);
                RadBuildCtx ctx = make_ctx(rnk, 2, 128, 262144);
                ctx.max_spec = 2;
                RadBuilder b{};
                assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
                V3_WEIGHTS = nullptr; N_V3 = 0;
                const int nat = (int)m.n_layers;
                auto rec2 = [&](const std::string& n) -> const RecWeight* {
                    for (const auto& w : b.weights) if (w.name == n) return &w;
                    return nullptr;
                };
                for (int e = 0; e < (int)m.n_expert; ++e) {
                    std::string gu = "blk." + std::to_string(nat) + ".ffn_gate_up_exps." +
                                     std::to_string(e) + ".weight.record";
                    std::string dn = "blk." + std::to_string(nat) + ".ffn_down_exps." +
                                     std::to_string(e) + ".weight.record";
                    const RecWeight* xg = rec2(gu);
                    const RecWeight* xd = rec2(dn);
                    const RecWeight* rg = w1_of(gu);
                    const RecWeight* rd = w1_of(dn);
                    if (!whole) {
                        assert(xg && rg && xg->d.shard == RAD_SHARD_ROW &&
                               xg->d.n_row_parts == 2 && xg->d.row_parts[0] == 512 / 16 &&
                               xg->d.shape[0] == rg->d.shape[0] / 2 &&
                               xg->d.shape[1] == rg->d.shape[1] && !xg->span_set);
                        assert(xd && rd && xd->d.shard == RAD_SHARD_COL &&
                               xd->d.shape[0] == rd->d.shape[0] &&
                               xd->d.shape[1] == ktqi_row_words(512, 64) && !xd->span_set);
                    } else if ((e < 4) == (rnk == 0)) {
                        assert(xg && rg && xg->d.shard == RAD_SHARD_NONE &&
                               xg->d.shape[0] == rg->d.shape[0] &&
                               xg->d.shape[1] == rg->d.shape[1] && !xg->span_set);
                        assert(xd && rd && xd->d.shard == RAD_SHARD_NONE &&
                               xd->d.shape[0] == rd->d.shape[0] &&
                               xd->d.shape[1] == rd->d.shape[1] && !xd->span_set);
                    } else {
                        assert(!xg && !xd);
                    }
                }
                /* fc replicated: the record's shape equals the single-rank one on both ranks */
                {
                    const RecWeight* x = rec2("mtp.fc.weight.record");
                    const RecWeight* ref = w1_of("mtp.fc.weight.record");
                    assert(x && ref && x->d.shard == RAD_SHARD_NONE &&
                           x->d.shape[0] == ref->d.shape[0] && x->d.shape[1] == ref->d.shape[1]);
                }
                /* the drafter still declares at the depth on every rank */
                assert(b.drafter_name == "mtp" && b.drafter.depth == 2);
            }
        }
        printf("  -> OK (tp 2: the head's experts width-shard by default and split under EP fallback, "
               "fc replicates whole, the serial drafter at the depth on both ranks)\n");
    }
    {   /* a history pass: the gather, the head's embedding, the fc, the head's own attention and
         * routed leg, mtp.norm, then the lm over the round-1 rows */
        RadModelMeta m = make_qwen35moe_meta();
        reg_all_ktqi(m, true, true);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_spec = 2;
        RadBuilder b{};
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        RadCtx c{};
        c.rank = 0;
        std::vector<int32_t> toks(4, 0);
        int32_t out1[1] = { 0 };
        int32_t cu2[3] = { 0, 4, 4 };
        int32_t draft_out[1] = { 0 };
        RadBatch batch{};
        batch.n_tok = 4; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu2;
        batch.phase = RAD_PHASE_DECODE;
        batch.draft_pass = -1;
        batch.draft_out_ids = draft_out; batch.n_draft_out = 1;
        qwen35moe_ktq::step(&c, &batch);
        std::vector<std::string> names;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            names.push_back(o ? o->op : std::string("?"));
        }
        /* the fixed order: the head's gather (the history rows), the head's table lookup, the two
         * pre-norms' rmsnorm, the fc, then the head's own attention (a rmsnorm leads it), its
         * routed leg, the final mtp.norm and the trunk's lm lanes */
        auto pos = [&](const char* n, size_t from) {
            for (size_t i = from; i < names.size(); ++i) if (names[i] == n) return i;
            return (size_t)-1;
        };
        size_t g = pos("gather_rows", 0);
        size_t el = pos("embed_lookup", g + 1);
        size_t ns = pos("rmsnorm", el + 1);
        size_t fc = pos(qwen35_ktq::kKtqiDenseOp, ns + 1);
        assert(g != (size_t)-1 && el != (size_t)-1 && ns != (size_t)-1 && fc != (size_t)-1 &&
               el > g && ns > el && fc > ns);
        assert(names[names.size() - 2] == "add_rmsnorm");   /* mtp.norm folds routed residual add */
        assert(names[names.size() - 1] == qwen35_ktq::kKtqiDenseOp);
        printf("  -> OK (the history pass: gather -> embed -> pre-norms -> fc -> the head's layer, "
               "mtp.norm(add_rmsnorm) then the lm; %zu ops)\n", names.size());
    }
}

/* The vision tower on the routed build: the stock tower beside the experts, the
 * dense build's media path. Declared when the container carries the tower's rows and the
 * deployment asked for media; text-only otherwise. An encoder pass runs the tower through the
 * routed step. */
void test_moe_media() {
    printf("[TEST] Checking the vision tower on the routed build (the stock tower beside the experts)...\n");
    MetaKV mk(make_qwen35moe_meta());
    mk.set("vision_config.depth", "2").set("vision_config.hidden_size", "1152").set("vision_config.num_heads", "16")
       .set("vision_config.intermediate_size", "4304").set("vision_config.patch_size", "16")
       .set("vision_config.temporal_patch_size", "2").set("vision_config.in_channels", "3")
       .set("vision_config.spatial_merge_size", "2").set("vision_config.out_hidden_size", "5120")
       .set("vision_config.num_position_embeddings", "2304").set("vision_config.deepstack_visual_indexes", "")
       .set("vision_config.hidden_act", "gelu_pytorch_tanh");
    reg_all_ktqi(*mk.meta());
    auto n_v = [](const RadBuilder& bb) {
        int n = 0;
        for (const auto& w : bb.weights) n += w.name.rfind("v.", 0) == 0;
        return n;
    };
    auto build = [&](RadBuilder& b, int64_t patches, bool tower_rows) -> int {
        if (tower_rows) b.encs = { { "v.", rad_enc_plain(RAD_BF16) } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 4;
        ctx.max_enc_patches = patches;
        return qwen35moe_ktq::declare(&b, mk.meta(), &ctx);
    };
    {   /* the tower registered: the encoder "vision", every name mapped once, the scatter declared */
        RadBuilder b;
        assert(build(b, 1024, true) == RAD_OK);
        assert(b.encoder_name == "vision" && b.encoder.max_patches == 1024);
        std::map<std::string, int> nmap;
        for (const auto& mp : b.maps) ++nmap[mp.declared];
        for (const auto& [k, n] : nmap) { if (n != 1) fprintf(stderr, "    '%s' mapped %d times\n", k.c_str(), n); assert(n == 1); }
        assert(nmap.count("v.patch.weight") == 1);
        assert(n_v(b) > 0);
        int n_scatter = 0;
        for (const auto& o : b.ops) n_scatter += o.op == "scatter_rows";
        assert(n_scatter == 1);
        printf("  -> OK (the tower beside the experts: encoder 'vision' at 1024 patches, v.* mapped once, one scatter_rows)\n");
    }
    {   /* a recipe without the tower's rows: vision_config kept, the container packed text-only -> text only */
        RadBuilder b;
        assert(build(b, 1024, false) == RAD_OK);
        assert(b.encoder_name.empty() && n_v(b) == 0);
        int n_scatter = 0;
        for (const auto& o : b.ops) n_scatter += o.op == "scatter_rows";
        assert(n_scatter == 0);
        printf("  -> OK (no v.* rows: text only, the tower's own gate keeps it)\n");
    }
    {   /* vision_config.depth 0: the container names no tower at all */
        mk.set("vision_config.depth", "0");
        RadBuilder b;
        assert(build(b, 1024, true) == RAD_OK);
        assert(b.encoder_name.empty() && n_v(b) == 0);
        mk.set("vision_config.depth", "2");
        printf("  -> OK (vision_config.depth 0: no tower, no scatter)\n");
    }
    {   /* mm-max-patches 0: the deployment never asked for media */
        RadBuilder b;
        assert(build(b, 0, true) == RAD_OK);
        assert(b.encoder_name.empty() && n_v(b) == 0);
        printf("  -> OK (mm-max-patches 0: the tower stays out of the graph)\n");
    }
    {   /* the tower itself runs: an encoder pass through the routed step, the blocks' attention counted */
        RadBuilder b;
        assert(build(b, 1024, true) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        const auto en = enc_pass(RAD_MM_IMAGE, 256, 3 * 2 * 16 * 16);
        RadCtx c{}; c.rank = 0; c.world = 1; c.b = &b; c.batch = &en->b;
        qwen35moe_ktq::step(&c, &en->b);
        assert(!c.issues.empty());
        int grid = 0, dense = 0, unknown = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = b.op_of(is.op);
            if (!o) { ++unknown; continue; }
            grid += o->op == "grid_embed";
            dense += o->op == "attn_dense";
        }
        assert(unknown == 0 && grid == 1 && dense == 2);   /* one position map, one attention a block */
        printf("  -> OK (an encoder pass through the routed step runs the tower: grid_embed once, 2 block attentions)\n");
    }
}

/* The dense build's MTP head (MtpDenseKTQ) at the fixture's 4-layer geometry: the head at the
 * virtual layer 4, its leg an MlpKTQ over the trunk's gate_up / ffn rows, the probe's depth, and
 * the leg's tensor-parallel split. */
void test_mtp_dense_declare() {
    printf("[TEST] Checking the dense build's MTP head (declare, probe, tp 2)...\n");
    RadModelMeta m = make_qwen35_meta(4);
    static const char* k_mtp[] = { "mtp_num_hidden_layers" };
    static const char* v_mtp[] = { "1" };
    m.n_kv = 1; m.kv_key = k_mtp; m.kv_val = v_mtp;   /* the container carries the one MTP layer */
    const int64_t ne = m.n_embd, nf = m.n_ff;
    int dense0 = 0;
    auto n_op = [](const RadBuilder& b, const char* op) {
        int n = 0;
        for (const auto& x : b.ops) if (x.op == op) ++n;
        return n;
    };
    auto rec_of = [](const RadBuilder& b, const std::string& n) -> const RecWeight* {
        for (const auto& w : b.weights) if (w.name == n) return &w;
        return nullptr;
    };
    {   /* max_spec 0: the trunk alone */
        reg_all_ktqi(m, true, false);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        dense0 = n_op(b, qwen35_ktq::kKtqiDenseOp);
        assert(dense0 > 0);
        assert(!rec_of(b, "mtp.fc.weight.record") && !rec_of(b, "mtp.norm.weight") &&
               !rec_of(b, "blk.4.ffn_gate_up.weight.record") && b.drafter_name.empty());
    }
    {   /* max_spec 3: the head at layer 4, the serial drafter at depth 3 */
        reg_all_ktqi(m, true, true);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_spec = 3;
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rec_of(b, "mtp.fc.weight.record") && rec_of(b, "mtp.norm.weight") &&
               rec_of(b, "mtp.pre_fc_norm_hidden.weight") && rec_of(b, "mtp.pre_fc_norm_embedding.weight"));
        for (const char* s : { "attn_qg", "attn_k", "attn_v", "attn_output", "ffn_gate_up", "ffn_down" })
            assert(rec_of(b, std::string("blk.4.") + s + ".weight.record"));
        assert(rec_of(b, "blk.4.attn_norm.weight") && rec_of(b, "blk.4.ffn_norm.weight"));
        const RecWeight* gu = rec_of(b, "blk.4.ffn_gate_up.weight.record");
        assert(gu && gu->d.shape[0] == 2 * nf / 16 && gu->d.shape[1] == ktqi_row_words(ne, 64) &&
               gu->d.n_row_parts == 2);
        /* fc, the attention's four, gate | up, down and the draft logits over the trunk's head */
        assert(n_op(b, qwen35_ktq::kKtqiDenseOp) == dense0 + 8);
        for (const char* n : { "mtp_h", "mtp_e", "mtp_c", "mtp_x" }) {
            bool f = false;
            for (const auto& x : b.bufs) f = f || x.name == n;
            assert(f);
        }
        assert(b.drafter.kind == RAD_DRAFT_SERIAL && b.drafter.depth == 3 && b.drafter.proposal == 0 &&
               b.drafter_name == "mtp");
    }
    {   /* the probe, before declare */
        RadArchProbe p{};
        assert(qwen35_ktq::probe(&m, &p) == RAD_OK && p.draft_depth == 3 && p.draft_depth_fixed == 0);
        RadModelMeta m0 = m;
        m0.n_kv = 0;   /* no MTP layer named */
        RadArchProbe p0{};
        assert(qwen35_ktq::probe(&m0, &p0) == RAD_OK && p0.draft_depth == 0);
    }
    for (int rnk = 0; rnk < 2; ++rnk) {   /* tp 2, both ranks */
        int ar[2] = { 0, 0 };
        for (int spec : { 0, 3 }) {
            reg_all_ktqi(m, true, spec > 0);
            RadBuildCtx ctx = make_ctx(rnk, 2, 128, 262144);
            ctx.max_spec = spec;
            RadBuilder b{};
            assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            ar[spec ? 1 : 0] = n_op(b, "all_reduce");
            if (!spec) continue;
            for (const char* s : { "ffn_gate_up", "ffn_down" }) {
                const RecWeight* h = rec_of(b, std::string("blk.4.") + s + ".weight.record");
                const RecWeight* t = rec_of(b, std::string("blk.0.") + s + ".weight.record");
                assert(h && t && h->d.shard == t->d.shard && h->d.shape[0] == t->d.shape[0] &&
                       h->d.shape[1] == t->d.shape[1] && h->d.n_row_parts == t->d.n_row_parts);
            }
            const RecWeight* fc = rec_of(b, "mtp.fc.weight.record");
            assert(fc && fc->d.shard == RAD_SHARD_NONE && fc->d.shape[0] == ne / 16 &&
                   fc->d.shape[1] == ktqi_row_words(2 * ne, 64));
            assert(b.drafter_name == "mtp" && b.drafter.depth == 3);
        }
        assert(ar[1] == ar[0] + 3);
    }
    printf("  -> OK (layer 4: fc, the singles, attention and the MlpKTQ leg, %d + 8 ktqi_dense, the "
           "serial drafter at depth 3; max_spec 0: none of it; probe 3 / 0; tp 2: the leg split as a "
           "trunk layer's, fc whole, 3 all-reduces more)\n", dense0);
}

/* The dense head's passes lint clean: a verify step's trunk pass, the head's history pass and draft rounds
 * 2 and 3, and a prompt's last chunk with its history pass, at tp 1 and at both ranks of tp 2. The history
 * pass runs the gather, the head's embedding, the pre-norms and fc, the head's attention, the draft rows'
 * move, the dense leg over them (gate | up, silu_mul, down, its add), mtp.norm and the draft logits. */
void test_mtp_dense_step() {
    printf("[TEST] Checking the dense MTP head's passes (verify + history + rounds, prefill + history; "
           "lint)...\n");
    RadModelMeta m = make_qwen35_meta(4);
    static const char* k_mtp[] = { "mtp_num_hidden_layers" };
    static const char* v_mtp[] = { "1" };
    m.n_kv = 1; m.kv_key = k_mtp; m.kv_val = v_mtp;   /* the container carries the one MTP layer */
    const int runs[][2] = { { 0, 1 }, { 0, 2 }, { 1, 2 } };   /* { rank, world } */
    size_t n_hist = 0;
    for (const auto& run : runs) {
        const int rnk = run[0], world = run[1];
        reg_all_ktqi(m, true, true);
        RadBuildCtx ctx = make_ctx(rnk, world, 256, 262144);
        ctx.max_seqs = 2;
        ctx.max_spec = 3;
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        const auto ver = kit(b, { 4, 4 }, {});   /* two sequences, each verifying three drafts */
        const auto his = history_pass(b, *ver);
        const auto r2 = round_pass(b, 2, 2), r3 = round_pass(b, 2, 3);
        const auto v = run_passes(b, qwen35_ktq::step, { ver.get(), his.get(), r2.get(), r3.get() },
                                  rnk, world);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);

        const auto pre = kit(b, {}, { 64 });
        const auto phis = history_pass(b, *pre);
        const auto vp = run_passes(b, qwen35_ktq::step, { pre.get(), phis.get() }, rnk, world);
        assert(steps_ok(vp) && report_lint(lint_step(b, view(vp))) == 0);

        if (world != 1) continue;
        std::vector<std::string> names;
        for (const auto& i : v[1]->issues) {
            const RecOp* o = b.op_of(i.op);
            names.push_back(o ? o->op : std::string("?"));
        }
        auto pos = [&](const char* n, size_t from) {
            for (size_t i = from; i < names.size(); ++i) if (names[i] == n) return i;
            return (size_t)-1;
        };
        const size_t g  = pos("gather_rows", 0);
        const size_t el = pos("embed_lookup", g + 1);
        const size_t ns = pos("rmsnorm", el + 1);
        const size_t fc = pos(qwen35_ktq::kKtqiDenseOp, ns + 1);
        const size_t mv = pos("cast", fc + 1);       /* the draft rows back to the front of x */
        const size_t su = pos("silu_mul", mv + 1);   /* the dense leg */
        const size_t dn = pos(qwen35_ktq::kKtqiDenseOp, su + 1);   /* dense down deferred into add_rmsnorm */
        assert(g != (size_t)-1 && el != (size_t)-1 && ns != (size_t)-1 && fc != (size_t)-1 && mv != (size_t)-1 &&
               su != (size_t)-1 && dn != (size_t)-1);
        assert(dn + 1 == names.size() - 2 && names[names.size() - 2] == "add_rmsnorm" &&
               names[names.size() - 1] == qwen35_ktq::kKtqiDenseOp);   /* mtp.norm(add_rmsnorm), then draft logits */
        n_hist = names.size();
    }
    printf("  -> OK (tp 1 and both ranks of tp 2: verify + history + rounds 2, 3 and prefill + history "
           "lint clean; the history pass gather -> embed -> pre-norms -> fc -> attention -> the leg -> "
           "mtp.norm(add_rmsnorm) -> logits, %zu ops)\n", n_hist);
}

/* The dense head's refusals, one a class, the status and the field it names: a head whose feed-forward is not
 * the trunk's width (the leg runs over the trunk's gate_up and ffn rows), a container with two MTP layers, and
 * a token table the head cannot embed from. */
void test_mtp_dense_refusals() {
    printf("[TEST] Checking the dense MTP head's refusals (status and the field's name)...\n");
    RadModelMeta m = make_qwen35_meta(4);
    static const char* k_mtp[] = { "mtp_num_hidden_layers" };
    static const char* v_mtp[] = { "1" };
    m.n_kv = 1; m.kv_key = k_mtp; m.kv_val = v_mtp;
    {
        reg_all_ktqi(m, true, true, 6144);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_spec = 3;
        RadBuilder b{};
        int s = 0;
        std::string err;
        {
            AbStderr ce;
            s = qwen35_ktq::declare(&b, &m, &ctx);
            err = ce.text();
        }
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(s == RAD_E_SHAPE && err.find("mtp.layers.0.mlp") != std::string::npos &&
               err.find("6144") != std::string::npos &&
               err.find("intermediate_size 17408") != std::string::npos);
    }
    {
        RadModelMeta m2 = m;
        static const char* k_two[] = { "mtp_num_hidden_layers" };
        static const char* v_two[] = { "2" };
        m2.n_kv = 1; m2.kv_key = k_two; m2.kv_val = v_two;
        reg_all_ktqi(m2, true, true);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_spec = 3;
        RadBuilder b{};
        int s = 0;
        std::string err;
        {
            AbStderr ce;
            s = qwen35_ktq::declare(&b, &m2, &ctx);
            err = ce.text();
        }
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(s == RAD_E_UNSUPPORTED &&
               err.find("qwen35_ktq: nextn_predict_layers 2") != std::string::npos &&
               err.find("mtp.layers.0") != std::string::npos);
    }
    {
        /* a token table the head cannot embed from: the container's token_embd rides the
         * tq form (affine RAD_U4 codes beside an f32 lookup table under the
         * fwht128 transform, the recipe's group 128), the deployment speculates over the
         * one MTP layer, and the dense declare refuses the pair by name */
        reg_all_ktqi(m, true, true);
        RadEncoding tq = rad_enc_affine(RAD_U4, RAD_BF16, 1, 128);
        rad_enc_add_plane(&tq, "table", RAD_F32, 1, 16);
        rad_enc_copy_str(tq.transform, "fwht128");
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_spec = 3;
        RadBuilder b{};
        b.encs = { { "token_embd", tq } };
        int s = 0;
        std::string err;
        {
            AbStderr ce;
            s = qwen35_ktq::declare(&b, &m, &ctx);
            err = ce.text();
        }
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(s == RAD_E_UNSUPPORTED && err.find("embed_tq") != std::string::npos &&
               err.find("table-quantised") != std::string::npos &&
               err.find("the MTP head") != std::string::npos);
    }
    printf("  -> OK (a head 6144 wide against the trunk's 17408: RAD_E_SHAPE naming mtp.layers.0.mlp; two "
           "MTP layers: RAD_E_UNSUPPORTED naming nextn_predict_layers; a table-quantised token table: "
           "RAD_E_UNSUPPORTED naming embed_tq)\n");
}

/* Two engines in one process (rad_arch_multi_instance): each declare writes its own slot of g_model
 * (RadBuildCtx::slot_base) and each step reads its own (rad_slot), so a second engine neither clobbers the
 * first's state nor serves it. Engine A has 4 layers, engine B 2: one shared slot would make both steps issue
 * the same graph. Each engine's count is first taken alone (slot 0), then both run side by side, twice, in
 * either order. The fakes' rad_slot honours slot_base (arch_fakes.h). */
static int ktqi_issues(RadBuilder& b, RadCtx& c) {
    int n = 0;
    for (const auto& issue : c.issues) {
        const auto* op_desc = b.op_of(issue.op);
        n += op_desc && op_desc->op == qwen35_ktq::kKtqiDenseOp;
    }
    return n;
}
static int step_alone(int64_t n_layers) {
    RadBuilder b{};
    RadModelMeta m = make_qwen35_meta(n_layers);
    RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
    reg_all_ktqi(m);
    assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
    int32_t toks[16] = {0}, out[1] = {0}, cu[3] = {0, 16, 16};
    RadBatch batch{}; batch.n_tok = 16; batch.n_seq = 1; batch.n_out = 1;
    batch.token_ids = toks; batch.out_ids = out; batch.cu_seqlens = cu;
    RadCtx c{}; c.rank = 0;
    qwen35_ktq::step(&c, &batch);
    return ktqi_issues(b, c);
}
void test_two_engines_in_one_process() {
    printf("[TEST] two engines in one process keep their own g_model slots...\n");
    const int n4 = step_alone(4), n2 = step_alone(2);
    assert(n4 > n2 && n2 > 0);

    RadBuilder b0{}, b1{};
    RadModelMeta m0 = make_qwen35_meta(4), m1 = make_qwen35_meta(2);
    RadBuildCtx ctx0 = make_ctx(0, 1, 128, 262144);          /* slot 0 */
    reg_all_ktqi(m0);
    assert(qwen35_ktq::declare(&b0, &m0, &ctx0) == RAD_OK);
    RadBuildCtx ctx1 = make_ctx(0, 1, 128, 262144);
    ctx1.slot_base = 1;                                       /* slot 1: the second engine's */
    reg_all_ktqi(m1);
    assert(qwen35_ktq::declare(&b1, &m1, &ctx1) == RAD_OK);

    for (int round = 0; round < 2; ++round) {
        int32_t toks[16] = {0}, out[1] = {0}, cu[3] = {0, 16, 16};
        RadBatch p0{}; p0.n_tok = 16; p0.n_seq = 1; p0.n_out = 1; p0.token_ids = toks; p0.out_ids = out; p0.cu_seqlens = cu;
        RadBatch p1 = p0;
        RadCtx c0{}; c0.rank = 0; c0.slot_base = 0;
        RadCtx c1{}; c1.rank = 0; c1.slot_base = 1;
        if (round == 0) { qwen35_ktq::step(&c0, &p0); qwen35_ktq::step(&c1, &p1); }
        else            { qwen35_ktq::step(&c1, &p1); qwen35_ktq::step(&c0, &p0); }
        assert(ktqi_issues(b0, c0) == n4);
        assert(ktqi_issues(b1, c1) == n2);
    }
    printf("  -> OK (%d and %d %s ops a step, from each engine's own slot, in either order)\n", n4, n2,
           qwen35_ktq::kKtqiDenseOp);
}

/* Ornith 1.5 122B-like geometry (n_head_kv = 2, n_head = 32, n_embd = 3072, n_ff_shared = 1024)
 * with DFlash2 on qwen35moe_ktq at TP1, TP2, and TP4: verifies KV-head replication spans on
 * trunk wt_k / wt_v and drafter k / v, dflash_src taps, rescoring head paths, MTP suppression,
 * max_spec = 0, and clean step linting across verify + context + query passes. */
void test_moe_dflash2_tp4() {
    printf("[TEST] Checking Ornith 122B-like MoE + DFlash2 at TP1, TP2, and TP4 (KV replication)...\n");
    TEST_N_EMBD = 3072; TEST_N_HEAD_V = 64; TEST_N_FF_EXP = 1024; TEST_N_FF_SHEXP = 1024;

    RadModelMeta base = make_qwen35moe_meta();
    base.n_layers = 8;
    base.n_embd = 3072;
    base.n_head = 32;
    base.n_head_kv = 2;
    base.head_dim = 256;
    base.n_ff = 1024;
    base.n_expert = 16;
    base.n_expert_used = 4;
    base.n_vocab = 248320;
    MetaKV mk(base);
    mk.set("shared_expert_intermediate_size", "1024")
      .set("linear_num_key_heads", "16")
      .set("linear_num_value_heads", "64")
      .set("mtp_num_hidden_layers", "1")
      .set("draft.architectures", "DFlash2DraftModel")
      .set("draft.num_hidden_layers", "2")
      .set("draft.head_dim", "128")
      .set("draft.num_attention_heads", "16")
      .set("draft.num_key_value_heads", "2")
      .set("draft.intermediate_size", "4096")
      .set("draft.rms_norm_eps", "1e-06")
      .set("draft.rope_theta", "10000000")
      .set("draft.vocab_size", "248320")
      .set("draft.dflash_config.target_layer_ids", "1 3 5")
      .set("draft.dflash_config.block_size", "8")
      .set("draft.dflash_config.mask_token_id", "248070")
      .set("draft.dflash_config.selector_rank", "64")
      .set("draft.dflash_config.selector_top_k", "8")
      .set("draft.dflash_config.conv_kernel_size", "2")
      .set("draft.dflash_config.conv_group_size", "16");

    {
        RadArchProbe pr{};
        assert(qwen35moe_ktq::probe(mk.meta(), &pr) == RAD_OK && pr.draft_depth == 7 && pr.draft_depth_fixed == 1);
    }

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const RadEncoding i8r = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
    RadEncoding u2h = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&u2h, "zero", RAD_U8, 1, 128);

    auto recw = [](const RadBuilder& b, const std::string& n) -> const RecWeight* {
        for (const auto& w : b.weights) if (w.name == n) return &w;
        return nullptr;
    };
    auto n_op = [](const RadBuilder& b, const char* op) {
        int n = 0;
        for (const auto& o : b.ops) if (o.op == op) ++n;
        return n;
    };
    auto cand_w = [](const RadBuilder& b) -> int64_t {
        for (const auto& bf : b.bufs) if (bf.name == "df_cand") return bf.d.shape[1];
        return -1;
    };

    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            if (world == 4 && rank != 0 && rank != 2) continue;
            reg_all_ktqi(*mk.meta(), true);
            RadBuilder b{};
            b.encs = { { "dflash.rerank_head", i8r }, { "dflash.draft_head", u2h }, { "dflash.", mx } };
            RadBuildCtx ctx = make_ctx(rank, world, 2048, 262144);
            ctx.max_seqs = 4;
            ctx.max_spec = 7;
            assert(qwen35moe_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;

            assert(b.drafter_name == "dflash2" && b.drafter.kind == RAD_DRAFT_BLOCK && b.drafter.depth == 7);
            for (const auto& bf : b.bufs) assert(bf.name != "mtp_x");
            assert(n_op(b, "logit_rerank") == 1 && cand_w(b) == qwen35moe_ktq::Dflash2::kRerankR);

            /* Buffer liveness: dflash_src is written before moe_down and read after the trunk loop. */
            {
                rad_buf b_src = 0, b_edn = 0;
                for (size_t i = 0; i < b.bufs.size(); ++i) {
                    if (b.bufs[i].name == "dflash_src") b_src = (rad_buf)(i + 1);
                    if (b.bufs[i].name == "moe_down")   b_edn = (rad_buf)(i + 1);
                }
                assert(b_src > 0 && b_edn > 0);
                int first_src = -1, last_edn = -1;
                for (size_t i = 0; i < b.ops.size(); ++i)
                    for (rad_buf w : b.ops[i].writes) {
                        if (w == b_src && first_src < 0) first_src = (int)i;
                        if (w == b_edn) last_edn = (int)i;
                    }
                assert(first_src >= 0 && last_edn >= 0 && first_src < last_edn);
            }

            if (world == 4) {
                const int64_t kv_off = (rank / 2) * 256;
                for (const char* wstem : { "blk.3.attn_k.weight", "blk.3.attn_v.weight" }) {
                    const RecWeight* rc = recw(b, std::string(wstem) + ".record");
                    const RecWeight* sv = recw(b, std::string(wstem) + ".svh");
                    const RecWeight* su = recw(b, std::string(wstem) + ".suh");
                    assert(rc && rc->span_set && rc->span_lo == kv_off / 16 &&
                           rc->span_hi == (kv_off + 256) / 16 && rc->d.shape[0] == 16);
                    assert(sv && sv->span_set && sv->span_lo == kv_off && sv->span_hi == kv_off + 256);
                    assert(su && !su->span_set && su->d.shard == RAD_SHARD_NONE);
                }
                const int64_t dkv_off = (rank / 2) * 128;
                for (const char* dstem : { "dflash.blk.0.attn_k.weight", "dflash.blk.0.attn_v.weight" }) {
                    const RecWeight* dw = recw(b, dstem);
                    assert(dw && dw->span_set && dw->span_lo == dkv_off && dw->span_hi == dkv_off + 128);
                }
            }

            if (rank == 0) {
                const auto ver = kit(b, std::vector<int>(4, 8), {});
                const auto cx  = context_pass(b, *ver);
                const auto qp  = query_pass(b, 4, 8, 7);
                const auto v = run_passes(b, qwen35moe_ktq::step, { ver.get(), cx.get(), qp.get() }, rank, world);
                assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
            }
        }
    }

    /* Without dflash.rerank_head: TP1, TP2, and TP4 use ktqi_rerank (32 candidates) for both natural
     * and replicated R16 heads when the draft head is vocab-sharded; non-sharded vocab, rerank_off, or
     * refusing ktqi_rerank falls back to coarse scores (8). */
    {
        auto param_i64 = [](const RecOp* op, const char* k, int64_t dflt) -> int64_t {
            for (const auto& p : op->p) if (p.key == k) return p.ival;
            return dflt;
        };
        auto has_param = [](const RecOp* op, const char* k) -> bool {
            for (const auto& p : op->p) if (p.key == k) return true;
            return false;
        };

        for (bool r16_head : { false, true }) {
            for (int world : { 1, 2, 4 }) {
                const int rank = world == 4 ? 2 : (world == 2 ? 1 : 0);
                reg_all_ktqi(*mk.meta(), true);
                if (r16_head) V3_ALL.back().r16 = 1;
                RadBuilder br{};
                br.encs = { { "dflash.draft_head", u2h }, { "dflash.", mx } };
                RadBuildCtx ctx = make_ctx(rank, world, 2048, 262144);
                ctx.max_seqs = 4; ctx.max_spec = 7;
                assert(qwen35moe_ktq::declare(&br, mk.meta(), &ctx) == RAD_OK);
                V3_WEIGHTS = nullptr; N_V3 = 0;

                assert(n_op(br, KTQI_OP_RERANK) == 1 && n_op(br, "logit_rerank") == 0 &&
                       cand_w(br) == qwen35moe_ktq::Dflash2::kRerankR);
                const RecOp* rr = nullptr;
                for (const auto& o : br.ops) if (o.op == KTQI_OP_RERANK && o.resolved) rr = &o;
                assert(rr != nullptr);
                const bool repl = r16_head && world > 1;
                const int64_t want_n = repl ? 248320 : (248320 / world);
                const int64_t want_voff = repl ? 0 : (int64_t)rank * (248320 / world);
                assert(param_i64(rr, "N", -1) == want_n);
                if (world > 1) {
                    assert(has_param(rr, "vocab_off") && param_i64(rr, "vocab_off", -1) == want_voff);
                    assert(rr->writes.size() == 3);
                    assert(br.bufs[rr->writes[2] - 1].name == "df_dpair");
                } else {
                    assert(!has_param(rr, "vocab_off"));
                    assert(rr->writes.size() == 2);
                }

                const auto ver = kit(br, std::vector<int>(4, 8), {});
                const auto cx  = context_pass(br, *ver);
                const auto qp  = query_pass(br, 4, 8, 7);
                const auto v = run_passes(br, qwen35moe_ktq::step,
                                          { ver.get(), cx.get(), qp.get() }, rank, world);
                assert(steps_ok(v) && report_lint(lint_step(br, view(v))) == 0);
                int issued_rr = 0;
                for (const auto& is : v[2]->issues) {
                    const auto* o = br.op_of(is.op);
                    if (o && o->op == KTQI_OP_RERANK) ++issued_rr;
                }
                assert(issued_rr == 1);
            }
        }

        /* Fallback to coarse scores when rerank_off, refused, or undeclared at TP4. */
        for (int fb : { 0, 1, 2 }) {
            reg_all_ktqi(*mk.meta(), true);
            RadBuilder b4{};
            b4.encs = { { "dflash.draft_head", u2h }, { "dflash.", mx } };
            if (fb == 0) qwen35moe_ktq::ktq_test_pins().rerank_off = true;
            if (fb == 1) b4.refuse.insert(KTQI_OP_RERANK);
            if (fb == 2) b4.undeclared.insert(KTQI_OP_RERANK);
            RadBuildCtx ctx4 = make_ctx(2, 4, 2048, 262144);
            ctx4.max_seqs = 4; ctx4.max_spec = 7;
            const int rc = qwen35moe_ktq::declare(&b4, mk.meta(), &ctx4);
            qwen35moe_ktq::ktq_test_pins().rerank_off = false;
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(rc == RAD_OK);
            int n_rr_res = 0;
            for (const auto& o : b4.ops) if (o.op == KTQI_OP_RERANK && o.resolved) ++n_rr_res;
            if (fb != 1) assert(n_op(b4, KTQI_OP_RERANK) == 0);
            assert(n_rr_res == 0 && n_op(b4, "logit_rerank") == 0 && cand_w(b4) == 8);
        }
    }

    /* Rotated int8 DFlash2 linears (Dflash2::probe_i8): fwht128 activates RAD_I8 buffers. */
    {
        RadEncoding w8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        rad_enc_copy_str(w8h.transform, "fwht128");
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder bi{};
        bi.encs = { { "dflash.rerank_head", i8r }, { "dflash.draft_head", u2h }, { "dflash.", w8h } };
        RadBuildCtx ctxi = make_ctx(0, 1, 2048, 262144);
        ctxi.max_seqs = 4; ctxi.max_spec = 7;
        assert(qwen35moe_ktq::declare(&bi, mk.meta(), &ctxi) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(n_op(bi, "had_quant_act_i8g") > 0);
        const auto ver = kit(bi, std::vector<int>(4, 8), {});
        const auto cx  = context_pass(bi, *ver);
        const auto qp  = query_pass(bi, 4, 8, 7);
        const auto v = run_passes(bi, qwen35moe_ktq::step, { ver.get(), cx.get(), qp.get() });
        assert(steps_ok(v) && report_lint(lint_step(bi, view(v))) == 0);
    }

    /* max_spec = 0: clean trunk without drafter or taps. */
    {
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder b0{};
        RadBuildCtx ctx0 = make_ctx(0, 4, 2048, 262144);
        ctx0.max_spec = 0;
        assert(qwen35moe_ktq::declare(&b0, mk.meta(), &ctx0) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(b0.drafter.kind == 0 && b0.drafter_name.empty());
        for (const auto& bf : b0.bufs) assert(bf.name != "dflash_src");
    }

    TEST_N_EMBD = 5120; TEST_N_HEAD_V = 48; TEST_N_FF_EXP = 1024; TEST_N_FF_SHEXP = 512;
    printf("  -> OK (122B-like MoE + DFlash2 at TP1/TP2/TP4: KV spans, rerank_head vs ktqi_rerank, MTP suppressed, lint clean)\n");
}

/* Ornith 1.5 35B-A3B-like geometry with DFlash (v1, DFlashDraftModel): verifies probe depth 15,
 * block_size < 2 refusal, gqa=8 attn_paged_qrow + kv_rep=2 fallback, fp8/i8/u2 draft_head,
 * embed_ktqi, R16 trunk head fallback refusal, TP1/TP4, and clean step linting. */
void test_moe_dflash1() {
    printf("[TEST] Checking Ornith 35B-A3B-like MoE + DFlash v1 (probe, qrow/kv_rep, heads, embed_ktqi, R16 refusal)...\n");
    TEST_N_EMBD = 2048; TEST_N_HEAD_V = 32; TEST_N_FF_EXP = 512; TEST_N_FF_SHEXP = 512;

    RadModelMeta base = make_qwen35moe_meta();
    base.n_layers = 8;
    base.n_embd = 2048;
    base.n_head = 16;
    base.n_head_kv = 2;
    base.head_dim = 256;
    base.n_ff = 512;
    base.n_expert = 16;
    base.n_expert_used = 4;
    base.n_vocab = 248320;
    MetaKV mk(base);
    mk.set("shared_expert_intermediate_size", "512")
      .set("linear_num_key_heads", "16")
      .set("linear_num_value_heads", "32")
      .set("mtp_num_hidden_layers", "1")
      .set("draft.architectures", "DFlashDraftModel")
      .set("draft.num_hidden_layers", "2")
      .set("draft.head_dim", "128")
      .set("draft.num_attention_heads", "32")
      .set("draft.num_key_value_heads", "4")
      .set("draft.intermediate_size", "6144")
      .set("draft.rms_norm_eps", "1e-06")
      .set("draft.rope_theta", "10000000")
      .set("draft.vocab_size", "248320")
      .set("draft.block_size", "16")
      .set("draft.dflash_config.mask_token_id", "248077")
      .set("draft.dflash_config.target_layer_ids", "1 3 5");

    /* probe(): fixed depth 15, block_size < 2 refused as RAD_E_FORMAT. */
    {
        RadArchProbe pr{};
        assert(qwen35moe_ktq::probe(mk.meta(), &pr) == RAD_OK && pr.draft_depth == 15 && pr.draft_depth_fixed == 1);
        MetaKV bad(*mk.meta());
        bad.set("draft.block_size", "1");
        assert(qwen35moe_ktq::probe(bad.meta(), &pr) == RAD_E_FORMAT);
    }

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const RadEncoding i8w = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
    RadEncoding u2h = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&u2h, "zero", RAD_U8, 1, 128);

    auto has_op = [](const RadBuilder& b, const char* op) {
        for (const auto& o : b.ops) if (o.op == op && o.resolved) return true;
        return false;
    };
    auto has_buf = [](const RadBuilder& b, const char* nm) {
        for (const auto& bf : b.bufs) if (bf.name == nm) return true;
        return false;
    };

    /* TP1 + TP4 with MXFP4 linears, i8 draft_head, attn_paged_qrow, and embed_ktqi. */
    for (int world : { 1, 4 }) {
        RadEncoding te{};
        assert(ktqi_encoding_make_r16(40, KTQI_CB_MAD, 0, 248320, 2048, &te) == RAD_OK);
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", i8w }, { "dflash.", mx }, { "token_embd.", te } };
        RadBuildCtx ctx = make_ctx(world == 4 ? 2 : 0, world, 2048, 262144);
        ctx.max_seqs = 2;
        ctx.max_spec = 15;
        assert(qwen35moe_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        assert(b.drafter_name == "dflash" && b.drafter.kind == RAD_DRAFT_BLOCK &&
               b.drafter.depth == 15 && b.drafter.block == 16 && b.drafter.mask_token == 248077);
        assert(has_buf(b, "dflash_src") && !has_buf(b, "mtp_x"));
        assert(has_op(b, "attn_paged_qrow") && has_op(b, "embed_ktqi"));
        assert(!has_op(b, "embed_lookup"));

        const auto ver = kit(b, std::vector<int>(2, 16), {});
        const auto cx  = context_pass(b, *ver);
        const auto qp  = query_pass(b, 2, 16, 15);
        const auto v = run_passes(b, qwen35moe_ktq::step, { ver.get(), cx.get(), qp.get() },
                                  ctx.rank, world);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
    }

    /* kv_rep=2 fallback when attn_paged_qrow is refused, plus MXFP4+u2 and w8a8(i8)+i8 variants. */
    for (int mode : { 0, 1 }) {
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder b{};
        b.refuse.insert("attn_paged_qrow");
        b.encs = mode == 0
            ? std::vector<std::pair<std::string, RadEncoding>>{ { "dflash.draft_head", u2h }, { "dflash.", mx } }
            : std::vector<std::pair<std::string, RadEncoding>>{ { "dflash.draft_head", i8w }, { "dflash.", i8w } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 2; ctx.max_spec = 15;
        assert(qwen35moe_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(has_buf(b, "df_ck4") && has_buf(b, "df_k4") && !has_op(b, "attn_paged_qrow"));
        if (mode == 0) assert(has_buf(b, "df_dsum"));

        const auto ver = kit(b, std::vector<int>(2, 16), {});
        const auto cx  = context_pass(b, *ver);
        const auto qp  = query_pass(b, 2, 16, 15);
        const auto v = run_passes(b, qwen35moe_ktq::step, { ver.get(), cx.get(), qp.get() });
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
    }

    /* Non-causal sliding attention (draft.dflash_config.causal = 0): qrow_serves probes
     * causal=0 (never hardcoded 1), op_attn_swa declares causal=0, and kv_rep=2 fallback
     * matches when attn_paged_qrow is refused. */
    {
        auto pint = [](const RecOp& op, const char* k, long long dflt) {
            for (const auto& p : op.p) if (p.key == k) return (long long)p.ival;
            return dflt;
        };
        MetaKV mk_nc(*mk.meta());
        mk_nc.set("draft.layer_types", "sliding_attention full_attention")
             .set("draft.sliding_window", "2048")
             .set("draft.dflash_config.causal", "0");
        for (bool refuse_qrow : { false, true }) {
            reg_all_ktqi(*mk_nc.meta(), true);
            RadBuilder bn{};
            if (refuse_qrow) bn.refuse.insert("attn_paged_qrow");
            bn.encs = { { "dflash.draft_head", u2h }, { "dflash.", mx } };
            RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
            ctx.max_seqs = 2; ctx.max_spec = 15;
            assert(qwen35moe_ktq::declare(&bn, mk_nc.meta(), &ctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;

            const char* attn_op = refuse_qrow ? "attn_paged" : "attn_paged_qrow";
            int n_qrow_swa_nc = 0, n_qrow_full = 0, n_attn_swa_nc = 0;
            for (const auto& o : bn.ops) {
                if (o.op == "attn_paged_qrow") {
                    assert(pint(o, "causal", -1) == 0);
                    if (pint(o, "window", -1) == 2048) ++n_qrow_swa_nc;
                    if (pint(o, "window", -1) == 0)    ++n_qrow_full;
                }
                if (o.op == attn_op && o.resolved &&
                    pint(o, "causal", -1) == 0 && pint(o, "window", -1) == 2048)
                    ++n_attn_swa_nc;
            }
            if (refuse_qrow) {
                assert(n_qrow_swa_nc == 1 && has_buf(bn, "df_ck4") && has_buf(bn, "df_k4"));
                assert(n_attn_swa_nc == 1);
            } else {
                assert(n_qrow_swa_nc == 2 && n_qrow_full == 2 && n_attn_swa_nc == 2);
                assert(!has_buf(bn, "df_ck4") && !has_buf(bn, "df_k4"));
            }

            const auto ver = kit(bn, std::vector<int>(2, 16), {});
            const auto cx  = context_pass(bn, *ver);
            const auto qp  = query_pass(bn, 2, 16, 15);
            const auto v = run_passes(bn, qwen35moe_ktq::step, { ver.get(), cx.get(), qp.get() });
            assert(steps_ok(v) && report_lint(lint_step(bn, view(v))) == 0);
        }
    }

    /* R16 output.weight fallback without dflash.draft_head must be refused explicitly. */
    {
        RadEncoding he_r16{};
        assert(ktqi_encoding_make_r16(64, KTQI_CB_MAD, 0, 248320, 2048, &he_r16) == RAD_OK);
        reg_all_ktqi(*mk.meta(), false);
        RadBuilder br{};
        br.encs = { { "dflash.fc", mx }, { "dflash.blk.", mx }, { "output.", he_r16 } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 2; ctx.max_spec = 15;
        AbStderr ce;
        int rc = qwen35moe_ktq::declare(&br, mk.meta(), &ctx);
        std::string err = ce.text();
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rc == RAD_E_UNSUPPORTED && err.find("R16") != std::string::npos);
    }

    TEST_N_EMBD = 5120; TEST_N_HEAD_V = 48; TEST_N_FF_EXP = 1024; TEST_N_FF_SHEXP = 512;
    printf("  -> OK (35B-A3B-like MoE + DFlash v1: probe, qrow & kv_rep=2, mxfp4/i8/u2, embed_ktqi, R16 refusal, lint clean)\n");
}

void test_parity_state_cvec_tree_prefetch() {
    printf("[TEST] Parity: state_f16_ok, control_vector_ok/HcProject, dense DFlash2 tree_pays, prefetch_beside...\n");

    auto has_op_name = [](const RadBuilder& b, const char* op) {
        int n = 0;
        for (const auto& o : b.ops) if (o.op == op && o.resolved) ++n;
        return n;
    };
    auto count_issued_op = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = b.op_of(is.op);
            if (o && o->op == op) ++n;
        }
        return n;
    };

    /* 1. AUD-13 state_f16_ok + RAD_F16 kv_gdn_state for both dense and MoE. */
    {
        RadModelMeta md = make_qwen35_meta(4);
        RadModelMeta mm = make_qwen35moe_meta();
        mm.n_layers = 4;
        RadArchProbe pd{}, pm{};
        assert(qwen35_ktq::probe(&md, &pd) == RAD_OK && pd.state_f16_ok == 1 && pd.control_vector_ok == 1);
        assert(qwen35moe_ktq::probe(&mm, &pm) == RAD_OK && pm.state_f16_ok == 1 && pm.control_vector_ok == 1);

        reg_all_ktqi(md);
        RadBuilder bd{};
        RadBuildCtx ctxd = make_ctx(0, 1, 128, 262144);
        ctxd.state_dtype = RAD_F16;
        assert(qwen35_ktq::declare(&bd, &md, &ctxd) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        bool f16_state = false;
        for (const auto& kv : bd.kv_groups)
            if (kv.name == "kv_gdn_state" && kv.d.dtype == RAD_F16) f16_state = true;
        assert(f16_state);

        reg_all_ktqi(mm);
        RadBuilder bm{};
        RadBuildCtx ctxm = make_ctx(0, 1, 128, 262144);
        ctxm.state_dtype = RAD_F16;
        assert(qwen35moe_ktq::declare(&bm, &mm, &ctxm) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        bool f16_state_m = false;
        for (const auto& kv : bm.kv_groups)
            if (kv.name == "kv_gdn_state" && kv.d.dtype == RAD_F16) f16_state_m = true;
        assert(f16_state_m);
    }

    /* 2. AUD-13 control_vector_ok + HcProject (including layer 0 non-zero scale no-desync) for dense and MoE. */
    for (int is_moe : { 0, 1 }) {
        RadModelMeta m = is_moe ? make_qwen35moe_meta() : make_qwen35_meta(4);
        m.n_layers = 4;
        std::vector<float> dirs((size_t)(m.n_layers * m.n_embd), 0.125f);
        std::vector<float> scales = { 0.75f, 1.0f, 0.0f, -0.5f }; /* layer 0 non-zero must be skipped consistently */
        RadControlVector cv{};
        cv.dir = dirs.data();
        cv.scales = scales.data();
        cv.n_layers = m.n_layers;
        cv.n_embd = m.n_embd;

        reg_all_ktqi(m);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_seqs = 2;
        ctx.cvec = &cv;
        const int rc = is_moe ? qwen35moe_ktq::declare(&b, &m, &ctx)
                              : qwen35_ktq::declare(&b, &m, &ctx);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rc == RAD_OK);

        bool has_mask = false;
        for (const auto& bf : b.bufs)
            if (bf.name == "projection_on" && bf.d.kind == RAD_BUF_DERIVED &&
                std::strcmp(bf.d.derive, "projection_on_rows") == 0)
                has_mask = true;
        assert(has_mask);
        /* Layers 1 and 3 only (layer 0 skipped by HcProject, layer 2 has scale 0). */
        assert(has_op_name(b, "hc_project") == 2);

        const auto k_on = kit(b, { 1, 1 }, {});
        k_on->b.control_vector = 1;
        const auto k_off = kit(b, { 1, 1 }, {});
        k_off->b.control_vector = 0;
        const auto k_pf = kit(b, {}, { 16, 16 });
        k_pf->b.control_vector = 3;

        auto fn = is_moe ? qwen35moe_ktq::step : qwen35_ktq::step;
        const auto v_on  = run_passes(b, fn, { k_on.get() });
        const auto v_off = run_passes(b, fn, { k_off.get() });
        const auto v_pf  = run_passes(b, fn, { k_pf.get() });
        assert(steps_ok(v_on) && report_lint(lint_step(b, view(v_on))) == 0);
        assert(steps_ok(v_off) && report_lint(lint_step(b, view(v_off))) == 0);
        assert(steps_ok(v_pf) && report_lint(lint_step(b, view(v_pf))) == 0);
        assert(count_issued_op(b, *v_on[0], "hc_project") == 2);
        assert(count_issued_op(b, *v_off[0], "hc_project") == 0);
        assert(count_issued_op(b, *v_pf[0], "hc_project") == 4); /* 2-bit mask (1 | 2) -> 2 issues per steered layer */
    }

    /* 3. AUD-13 dense DFlash2 tree_pays = 1 (and MoE tree_pays = 0). */
    {
        RadModelMeta base = make_qwen35_meta(8);
        MetaKV mk(base);
        mk.set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "32")
          .set("draft.num_key_value_heads", "8")
          .set("draft.intermediate_size", "4096")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320")
          .set("draft.dflash_config.target_layer_ids", "1 3 5")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248070")
          .set("draft.dflash_config.selector_rank", "64")
          .set("draft.dflash_config.selector_top_k", "8")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16");

        RadArchProbe pd{};
        assert(qwen35_ktq::probe(mk.meta(), &pd) == RAD_OK && pd.tree_pays == 1);
        MetaKV mk_m(*mk.meta());
        mk_m.m.n_expert = 16; mk_m.m.n_expert_used = 4;
        RadArchProbe pm{};
        assert(qwen35moe_ktq::probe(mk_m.meta(), &pm) == RAD_OK && pm.tree_pays == 0);

        const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder bt{};
        bt.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctxt = make_ctx(0, 1, 2048, 262144);
        ctxt.max_seqs = 2;
        ctxt.max_spec = 15;
        ctxt.draft_tree = 1;
        assert(qwen35_ktq::declare(&bt, mk.meta(), &ctxt) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        assert(has_op_name(bt, "attn_paged_tree") == 2);
        assert(has_op_name(bt, "gdn_conv_recurrent_update_tree") == 6);
        assert(has_op_name(bt, "dflash_tree") == 2); /* full block + short block */
        assert(bt.drafter_parents != 0 && bt.drafter.block == 8 && bt.drafter.proposal_pitch == 15);

        const auto ver = kit(bt, std::vector<int>(2, 16), {});
        std::vector<int32_t> parents((size_t)(2 * 16), -1);
        for (int s = 0; s < 2; ++s)
            for (int i = 1; i < 16; ++i) parents[(size_t)(s * 16 + i)] = i - 1;
        ver->b.spec_parent = parents.data();
        const auto cx = context_pass(bt, *ver);
        const auto qp = query_pass(bt, 2, 8, 7);
        const auto v = run_passes(bt, qwen35_ktq::step, { ver.get(), cx.get(), qp.get() });
        assert(steps_ok(v) && report_lint(lint_step(bt, view(v))) == 0);
        assert(count_issued_op(bt, *v[0], "attn_paged_tree") == 2);
        assert(count_issued_op(bt, *v[0], "gdn_conv_recurrent_update_tree") == 6);
        assert(count_issued_op(bt, *v[2], "dflash_tree") == 1);

        /* Refusing attn_paged_tree falls back cleanly to chain; refusing dflash_tree when nodes != steps() refuses. */
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder bt_ref{};
        bt_ref.encs = bt.encs;
        bt_ref.refuse.insert("attn_paged_tree");
        assert(qwen35_ktq::declare(&bt_ref, mk.meta(), &ctxt) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(bt_ref.drafter_parents == 0 && has_op_name(bt_ref, "attn_paged_tree") == 0 &&
               has_op_name(bt_ref, "dflash_tree") == 0);

        reg_all_ktqi(*mk.meta(), true);
        RadBuilder bt_df_ref{};
        bt_df_ref.encs = bt.encs;
        bt_df_ref.refuse.insert("dflash_tree");
        const int rc_ref = stderr_of_rc([&]() { return qwen35_ktq::declare(&bt_df_ref, mk.meta(), &ctxt); });
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rc_ref == RAD_E_UNSUPPORTED);

        /* MoE probe has tree_pays = 0, while explicit draft_tree = 1 enables tree on MoE too. */
        RadModelMeta base_moe = make_qwen35moe_meta();
        base_moe.n_layers = 8;
        MetaKV mk_moe(base_moe);
        mk_moe.set("draft.architectures", "DFlash2DraftModel")
              .set("draft.num_hidden_layers", "2").set("draft.head_dim", "128")
              .set("draft.num_attention_heads", "32").set("draft.num_key_value_heads", "8")
              .set("draft.intermediate_size", "4096").set("draft.rms_norm_eps", "1e-06")
              .set("draft.rope_theta", "10000000").set("draft.vocab_size", "512")
              .set("draft.dflash_config.target_layer_ids", "1 3 5")
              .set("draft.dflash_config.block_size", "8")
              .set("draft.dflash_config.mask_token_id", "248070")
              .set("draft.dflash_config.selector_rank", "64")
              .set("draft.dflash_config.selector_top_k", "8")
              .set("draft.dflash_config.conv_kernel_size", "2")
              .set("draft.dflash_config.conv_group_size", "16");
        RadArchProbe p_moe{};
        assert(qwen35moe_ktq::probe(mk_moe.meta(), &p_moe) == RAD_OK && p_moe.tree_pays == 0);
        reg_all_ktqi(*mk_moe.meta(), true);
        RadBuilder bm_tree{};
        bm_tree.encs = bt.encs;
        assert(qwen35moe_ktq::declare(&bm_tree, mk_moe.meta(), &ctxt) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(has_op_name(bm_tree, "attn_paged_tree") == 2 &&
               has_op_name(bm_tree, "gdn_conv_recurrent_update_tree") == 6 &&
               has_op_name(bm_tree, "dflash_tree") == 2 && bm_tree.drafter_parents != 0);
    }

    /* 4. prefetch_beside at TP1 (gdn.op_pf_out on BF16 trunk, 0 on ktqi trunk) and TP2 (dense + MoE
     * exact/lossy wire + DFlash2), lane 1 vs ChainOn(1), and weight_prefetch_off. */
    {
        RadModelMeta m1 = make_qwen35moe_meta();
        m1.n_layers = 4;
        /* Pure-KTQ trunk skips nontemporal ktqi ssm_out prefetch. */
        reg_all_ktqi(m1, true);
        RadBuilder b1_ktq{};
        RadBuildCtx ctx1 = make_ctx(0, 1, 2048, 262144);
        ctx1.max_seqs = 4;
        assert(qwen35moe_ktq::declare(&b1_ktq, &m1, &ctx1) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(has_op_name(b1_ktq, "prefetch") == 0);

        /* BF16 trunk keeps TP1 3 GDN op_pf_out prefetches. */
        RadBuilder b1{};
        assert(qwen35moe_ktq::declare(&b1, &m1, &ctx1) == RAD_OK);
        assert(has_op_name(b1, "prefetch") == 3);
        const auto k1 = kit(b1, { 1, 1 }, {});
        const auto v1 = run_passes(b1, qwen35moe_ktq::step, { k1.get() }, 0, 1);
        assert(steps_ok(v1) && report_lint(lint_step(b1, view(v1))) == 0);
        assert(count_issued_op(b1, *v1[0], "prefetch") == 3);
    }
    for (int is_moe : { 0, 1 }) {
        RadModelMeta base = is_moe ? make_qwen35moe_meta() : make_qwen35_meta(4);
        base.n_layers = 4;
        MetaKV mk(base);
        if (!is_moe) {
            mk.set("draft.architectures", "DFlash2DraftModel")
              .set("draft.num_hidden_layers", "2")
              .set("draft.head_dim", "128")
              .set("draft.num_attention_heads", "32")
              .set("draft.num_key_value_heads", "8")
              .set("draft.intermediate_size", "4096")
              .set("draft.rms_norm_eps", "1e-06")
              .set("draft.rope_theta", "10000000")
              .set("draft.vocab_size", "248320")
              .set("draft.dflash_config.target_layer_ids", "1 3")
              .set("draft.dflash_config.block_size", "8")
              .set("draft.dflash_config.mask_token_id", "248070")
              .set("draft.dflash_config.selector_rank", "64")
              .set("draft.dflash_config.selector_top_k", "8")
              .set("draft.dflash_config.conv_kernel_size", "2")
              .set("draft.dflash_config.conv_group_size", "16");
        }
        const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder bp{};
        if (!is_moe) bp.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, 2048, 262144);
        ctx.max_seqs = 4;
        ctx.max_spec = is_moe ? 0 : 7;
        /* MoE exact wire with ktqi trunk declares 0 prefetches; BF16 trunk declares 3 GDN op_pf_out.
         * MoE lossy wire with ktqi trunk declares only the 4 BF16 shared-expert sh_gate_up prefetches. */
        if (is_moe) {
            RadBuilder bex{};
            assert(qwen35moe_ktq::declare(&bex, mk.meta(), &ctx) == RAD_OK);
            assert(has_op_name(bex, "prefetch") == 0);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            RadBuilder bex_bf16{};
            assert(qwen35moe_ktq::declare(&bex_bf16, mk.meta(), &ctx) == RAD_OK);
            assert(has_op_name(bex_bf16, "prefetch") == 3);
            reg_all_ktqi(*mk.meta(), true);
            ctx.tp_wire_lossy = 1;
            ctx.tp_wire_min_bytes = 0;
        }
        const int rc = is_moe ? qwen35moe_ktq::declare(&bp, mk.meta(), &ctx)
                              : qwen35_ktq::declare(&bp, mk.meta(), &ctx);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rc == RAD_OK);

        /* MoE, 4 layers on ktqi trunk: 4 pre-AR BF16 sh_gate_up prefetches (0 ktqi ssm_out/nx_wt). */
        const int n_pf = has_op_name(bp, "prefetch");
        assert(is_moe ? n_pf == 4 : n_pf >= 0);
        if (!is_moe)
            for (const auto& o : bp.ops)
                if (o.op == "prefetch") assert(!o.w.empty() && bp.weights[o.w[0] - 1].name.rfind("blk.", 0) != 0);

        auto fn = is_moe ? qwen35moe_ktq::step : qwen35_ktq::step;
        /* Decode 2 seqs (<= 4) -> prefetches on lane 1 when ChainOn(0), lane 0 when ChainOn(1). */
        const auto k_dec = kit(bp, { 1, 1 }, {});
        const auto v0 = run_passes(bp, fn, { k_dec.get() }, 0, 2);
        assert(steps_ok(v0) && report_lint(lint_step(bp, view(v0))) == 0);
        const int got_pf0 = count_issued_op(bp, *v0[0], "prefetch");
        assert(got_pf0 == (is_moe ? 4 : 0));
        int lane1_pf = 0;
        for (const auto& is : v0[0]->issues) {
            const RecOp* o = bp.op_of(is.op);
            if (o && o->op == "prefetch" && is.lane == 1) ++lane1_pf;
        }
        assert(lane1_pf == got_pf0 && (!is_moe || !v0[0]->joins.empty()));

        {
            ChainOn ch(1);
            const auto v1 = run_passes(bp, fn, { k_dec.get() }, 0, 2);
            assert(steps_ok(v1) && report_lint(lint_step(bp, view(v1))) == 0);
            assert(count_issued_op(bp, *v1[0], "prefetch") == got_pf0);
            int lane0_pf = 0;
            for (const auto& is : v1[0]->issues) {
                const RecOp* o = bp.op_of(is.op);
                if (o && o->op == "prefetch" && is.lane == 0) ++lane0_pf;
            }
            assert(lane0_pf == got_pf0 && v1[0]->joins.empty());
        }

        /* Prefill (> 32 rows) issues 0 prefetches. */
        const auto k_pf = kit(bp, {}, { 64 });
        const auto vp = run_passes(bp, fn, { k_pf.get() }, 0, 2);
        assert(steps_ok(vp) && report_lint(lint_step(bp, view(vp))) == 0);
        assert(count_issued_op(bp, *vp[0], "prefetch") == 0);

        /* weight_prefetch_off = 1 declares 0 prefetches. */
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder boff{};
        boff.encs = bp.encs;
        ctx.weight_prefetch_off = 1;
        const int rcoff = is_moe ? qwen35moe_ktq::declare(&boff, mk.meta(), &ctx)
                                 : qwen35_ktq::declare(&boff, mk.meta(), &ctx);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rcoff == RAD_OK && has_op_name(boff, "prefetch") == 0);
    }

    printf("  -> OK (state_f16_ok, control_vector_ok/HcProject, dense DFlash2 tree_pays, prefetch_beside)\n");
}

void test_shape_probe_preserves_live_slot() {
    printf("[TEST] probe reports shape_probe_ok=1 and shape_probe declare does not clobber live g_model[0]...\n");
    RadModelMeta m4 = make_qwen35_meta(4);
    RadModelMeta m8 = make_qwen35_meta(8);
    RadArchProbe p{};
    assert(qwen35_ktq::probe(&m4, &p) == RAD_OK);
    assert(p.shape_probe_ok == 1);

    RadBuilder b0{}, bp{}, bp_oob_lo{}, bp_oob_hi{};
    RadBuildCtx c0 = make_ctx(0, 1, 128, 262144);
    RadBuildCtx cp = make_ctx(0, 1, 128, 262144);
    cp.shape_probe = 1;
    assert(qwen35_ktq::declare(&b0, &m4, &c0) == RAD_OK);
    assert(qwen35_ktq::declare(&bp, &m8, &cp) == RAD_OK);
    assert(qwen35_ktq::g_model[0].n_main == 4);
    /* Out-of-range sentinel slots with shape_probe=1 must never index g_model[slot]. */
    RadBuildCtx cp_lo = cp;
    cp_lo.slot_base = -1;
    assert(qwen35_ktq::declare(&bp_oob_lo, &m8, &cp_lo) == RAD_OK);
    RadBuildCtx cp_hi = cp;
    cp_hi.slot_base = rad::arch::MAX_SLOTS + 4;
    assert(qwen35_ktq::declare(&bp_oob_hi, &m8, &cp_hi) == RAD_OK);
    assert(qwen35_ktq::g_model[0].n_main == 4);

    /* TP2 arena-level probing: real declare at max_tok=2048 enables pipe_on (declares pipe_cu);
     * subsequent shape_probe at max_tok=256 (< kPipeMinRows) MUST inherit pipe_on so buffer count
     * and pipe_cu declaration stay identical for plan_level(). */
    {
        RadBuilder b_full{}, b_lvl{};
        RadBuildCtx cf = make_ctx(0, 2, 2048, 262144);
        RadBuildCtx cl = make_ctx(0, 2, 256, 262144);
        cl.shape_probe = 1;
        assert(qwen35_ktq::declare(&b_full, &m4, &cf) == RAD_OK);
        assert(find_b(b_full, "pipe_cu") != nullptr);
        assert(qwen35_ktq::declare(&b_lvl, &m4, &cl) == RAD_OK);
        assert(find_b(b_lvl, "pipe_cu") != nullptr);
        assert(b_lvl.bufs.size() == b_full.bufs.size());
    }
    printf("  -> OK\n");
}

void test_tp2_n_ff_shared_all() {
    printf("[TEST] TP2 n_ff_shared_all preserves full shared width across sharded ranks...\n");
    const int64_t saved_sh = TEST_N_FF_SHEXP;
    TEST_N_FF_SHEXP = 1024;
    RadModelMeta base = make_qwen35moe_meta();
    base.n_layers = 4;
    MetaKV mk(base);
    mk.set("shared_expert_intermediate_size", "1024");

    /* 1. BF16 shared expert at TP2: moecfg records full 1024 and per-rank 512. */
    reg_all_ktqi(*mk.meta(), false);
    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);
    assert(qwen35moe_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
    V3_WEIGHTS = nullptr; N_V3 = 0;
    assert(qwen35moe_ktq::g_model[0].moecfg.n_ff_shared_all == 1024);
    assert(qwen35moe_ktq::g_model[0].moecfg.n_ff_shared == 512);

    /* 2. KTQ shared expert at TP2: uses n_ff_shared_all == 1024 for weight span and skips sh_down.probe. */
    reg_all_ktqi(*mk.meta(), false);
    std::vector<V3Weight> v3 = V3_ALL;
    v3.push_back({ "blk.0.ffn_gate_up_shexp.weight", 64, KTQI_CB_MAD, 1, 2 * 1024, 5120 });
    v3.push_back({ "blk.0.ffn_down_shexp.weight", 64, KTQI_CB_MAD, 0, 5120, 1024 });
    V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
    RadBuilder b2{};
    assert(qwen35moe_ktq::declare(&b2, mk.meta(), &ctx) == RAD_OK);
    V3_WEIGHTS = nullptr; N_V3 = 0;
    assert(qwen35moe_ktq::g_model[0].moecfg.n_ff_shared_all == 1024);
    assert(qwen35moe_ktq::g_model[0].moecfg.n_ff_shared == 512);

    auto recw = [&](const char* n) -> const RecWeight* {
        for (const auto& w : b2.weights) if (w.name == n) return &w;
        return nullptr;
    };
    const RecWeight* dn_rec = recw("blk.0.ffn_down_shexp.weight.record");
    const RecWeight* dn_suh = recw("blk.0.ffn_down_shexp.weight.suh");
    assert(dn_rec && dn_rec->span_set && dn_rec->span_lo == 0 &&
           dn_rec->span_hi == ktqi_row_words(512, 64));
    assert(dn_suh && dn_suh->span_set && dn_suh->span_lo == 0 && dn_suh->span_hi == 512);

    TEST_N_FF_SHEXP = saved_sh;
    printf("  -> OK\n");
}

void test_mtp_draft_coupling() {
    printf("[TEST] Checking MTP draft_coupling (TP1/TP2 sharded & R16 replicated, BF16 logits_gemm, "
           "DFlash1 refusal, step_fail guard)...\n");

    auto find_buf = [](const RadBuilder& b, const char* name) -> const RecBuf* {
        for (const auto& bf : b.bufs) if (bf.name == name) return &bf;
        return nullptr;
    };
    auto buf_id = [](const RadBuilder& b, const char* name) -> rad_buf {
        for (size_t i = 0; i < b.bufs.size(); ++i)
            if (b.bufs[i].name == name) return (rad_buf)(i + 1);
        return 0;
    };
    auto n_op = [](const RadBuilder& b, const char* op) {
        int n = 0;
        for (const auto& o : b.ops) if (o.op == op && o.resolved) ++n;
        return n;
    };
    auto count_issued_op = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = b.op_of(is.op);
            if (o && o->op == op) ++n;
        }
        return n;
    };
    auto pint = [](const RecOp& op, const char* k, long long dflt) -> long long {
        for (const auto& p : op.p) if (p.key == k) return p.ival;
        return dflt;
    };
    auto pstr = [](const RecOp& op, const char* k) -> std::string {
        for (const auto& p : op.p) if (p.key == k) return p.sval;
        return std::string();
    };
    auto has_param = [](const RecOp& op, const char* k) -> bool {
        for (const auto& p : op.p) if (p.key == k) return true;
        return false;
    };

    /* 1. TP1 & TP2 (sharded non-R16, replicated R16, and BF16 lm_head) for both dense and MoE. */
    struct Case {
        bool is_moe;
        int world;
        bool with_head;
        bool r16_head;
    };
    const Case cases[] = {
        { false, 1, true,  false },
        { true,  1, true,  false },
        { false, 2, true,  false },
        { true,  2, true,  false },
        { false, 2, true,  true  },
        { true,  2, true,  true  },
        { false, 1, false, false },
        { false, 2, false, false },
        { true,  2, false, false },
    };
    for (const Case& cs : cases) {
        RadModelMeta m = cs.is_moe ? make_qwen35moe_meta() : make_qwen35_meta(4);
        m.n_layers = 4;
        MetaKV mk(m);
        mk.set("mtp_num_hidden_layers", "1");
        if (cs.is_moe) mk.set("shared_expert_intermediate_size", "512");
        const bool sharded = cs.world > 1 && !(cs.with_head && cs.r16_head);

        for (int rank = 0; rank < cs.world; ++rank) {
            reg_all_ktqi(*mk.meta(), cs.with_head, true);
            if (cs.with_head && cs.r16_head) V3_ALL.back().r16 = 1;
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(rank, cs.world, 256, 262144);
            ctx.max_seqs = 2;
            ctx.max_spec = 3;
            ctx.draft_coupling = 1;
            const int rc = cs.is_moe ? qwen35moe_ktq::declare(&b, mk.meta(), &ctx)
                                     : qwen35_ktq::declare(&b, mk.meta(), &ctx);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(rc == RAD_OK);

            assert(b.drafter_name == "mtp" && b.drafter.kind == RAD_DRAFT_SERIAL &&
                   b.drafter.depth == 3);
            assert(b.drafter.proposal == buf_id(b, "mtp_didx") && b.drafter.proposal != 0);
            assert(b.drafter.proposal_pitch == 8);

            const RecBuf* didx = find_buf(b, "mtp_didx");
            const RecBuf* dval = find_buf(b, "mtp_dval");
            const RecBuf* cd   = find_buf(b, "mtp_couple_draws");
            const RecBuf* cstv = find_buf(b, "mtp_couple_state");
            assert(didx && didx->d.dtype == RAD_I32 && didx->d.shape[0] == 2 && didx->d.shape[1] == 8);
            assert(dval && dval->d.dtype == RAD_F32 && dval->d.shape[0] == 2 && dval->d.shape[1] == 8);
            assert(cd && cd->d.kind == RAD_BUF_PERSIST && cd->d.dtype == RAD_U32 &&
                   cd->d.shape[0] == 2 && cd->d.shape[1] == RAD_MTP_COUPLE_DRAW_WORDS);
            assert(cstv && cstv->d.kind == RAD_BUF_PERSIST && cstv->d.dtype == RAD_U32 &&
                   cstv->d.shape[0] == 3 && cstv->d.shape[1] == 2 &&
                   cstv->d.shape[2] == RAD_MTP_COUPLE_STATE_WORDS);

            const RecBuf* dp = find_buf(b, "mtp_dpairs");
            const RecBuf* dg = find_buf(b, "mtp_dgath");
            if (sharded) {
                assert(dp && dp->d.dtype == RAD_F32 && dp->d.rank == 3 &&
                       dp->d.shape[0] == 2 && dp->d.shape[1] == 8 && dp->d.shape[2] == 2);
                assert(dg && dg->d.dtype == RAD_F32 && dg->d.rank == 3 &&
                       dg->d.shape[0] == 2 && dg->d.shape[1] == cs.world * 8 && dg->d.shape[2] == 2);
            } else {
                assert(!dp && !dg);
            }

            if (!cs.with_head) {
                assert(n_op(b, "logits_gemm") == 2);
                const RecOp* lm_mtp = find_op(b, "logits_gemm", 1);
                assert(lm_mtp && lm_mtp->reads.size() == 1 &&
                       lm_mtp->reads[0] == buf_id(b, "mtp_h") &&
                       lm_mtp->writes.size() == 1 &&
                       lm_mtp->writes[0] == buf_id(b, "logits") &&
                       pstr(*lm_mtp, "dtype") == "bf16");
            }

            assert(n_op(b, "row_topk") == 1);
            assert(n_drafter_gathers(b) == (sharded ? 1 : 0));
            assert(n_op(b, "row_topk_merge") == (sharded ? 1 : 0));
            assert(n_op(b, "mtp_couple_propose") == 3);

            const RecOp* rtk = find_op(b, "row_topk");
            assert(rtk && pstr(*rtk, "dtype") == "f32" && pint(*rtk, "R", -1) == 8);
            const int64_t want_n = sharded ? (m.n_vocab / cs.world) : m.n_vocab;
            assert(pint(*rtk, "N", -1) == want_n);
            if (sharded) {
                assert(has_param(*rtk, "vocab_off") &&
                       pint(*rtk, "vocab_off", -1) == (int64_t)rank * (m.n_vocab / cs.world));
                assert(rtk->writes.size() == 3);
            } else {
                assert(!has_param(*rtk, "vocab_off"));
                assert(rtk->writes.size() == 2);
            }

            /* Last coupled op keeps mtp_h (hout) live. */
            const RecOp* cpl3 = find_op(b, "mtp_couple_propose", 2);
            assert(cpl3 && pint(*cpl3, "round", -1) == 3 && pint(*cpl3, "max_rounds", -1) == 3 &&
                   pint(*cpl3, "n_vocab", -1) == m.n_vocab);
            const rad_buf hout = buf_id(b, "mtp_h");
            assert(hout != 0 && in(cpl3->reads, hout));

            auto fn = cs.is_moe ? qwen35moe_ktq::step : qwen35_ktq::step;
            const auto ver = kit(b, { 4, 4 }, {});
            const auto his = history_pass(b, *ver);
            const auto r2  = round_pass(b, 2, 2);
            const auto r3  = round_pass(b, 2, 3);
            const auto cx_nodraft = context_pass(b, *ver);
            int32_t sids[2] = { 0, 1 };
            his->b.seq_ids = sids; r2->b.seq_ids = sids; r3->b.seq_ids = sids;
            cx_nodraft->b.seq_ids = sids;

            const auto v = run_passes(b, fn, { ver.get(), his.get(), r2.get(), r3.get() },
                                      rank, cs.world);
            assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
            for (int pi : { 1, 2, 3 }) {
                assert(count_issued_op(b, *v[(size_t)pi], "row_topk") == 1);
                assert(n_drafter_gathers_issued(b, *v[(size_t)pi]) == (sharded ? 1 : 0));
                assert(count_issued_op(b, *v[(size_t)pi], "row_topk_merge") == (sharded ? 1 : 0));
                assert(count_issued_op(b, *v[(size_t)pi], "mtp_couple_propose") == 1);
                const RecIssue* ci = issue_of(b, *v[(size_t)pi], "mtp_couple_propose");
                const RecOp* co = ci ? b.op_of(ci->op) : nullptr;
                assert(co && pint(*co, "round", -1) == (pi == 1 ? 1 : pi));
                if (!cs.with_head) assert(count_issued_op(b, *v[(size_t)pi], "logits_gemm") == 1);
            }

            /* History pass with n_draft_out == 0 skips row_topk and mtp_couple_propose. */
            const auto v0 = run_passes(b, fn, { ver.get(), cx_nodraft.get() }, rank, cs.world);
            assert(steps_ok(v0) && report_lint(lint_step(b, view(v0))) == 0);
            assert(count_issued_op(b, *v0[1], "row_topk") == 0);
            assert(count_issued_op(b, *v0[1], "mtp_couple_propose") == 0);

            /* Out-of-range draft_pass triggers rad_step_fail cleanly. */
            {
                const auto r4 = round_pass(b, 2, 4);
                r4->b.seq_ids = sids;
                const auto v4 = run_passes(b, fn, { r4.get() }, rank, cs.world);
                assert(!v4[0]->step_fail.empty());
                assert(v4[0]->step_fail.find("outside the declared draft depth") != std::string::npos);
            }
            if (rank == 0) {
                RadCtx cz{};
                cz.b = &b; cz.rank = 0; cz.world = cs.world;
                RadBatch bz = r2->b;
                bz.draft_pass = 0;
                cz.batch = &bz;
                if (cs.is_moe) qwen35moe_ktq::g_model[0].mtp.step(&cz, &bz);
                else           qwen35_ktq::g_model[0].mtp.step(&cz, &bz);
                assert(!cz.step_fail.empty());
                assert(cz.step_fail.find("outside the declared draft depth") != std::string::npos);
            }
        }
    }

    /* 2. DFlash1 refuses draft_coupling != 0 cleanly with RAD_E_UNSUPPORTED. */
    {
        RadModelMeta base = make_qwen35moe_meta();
        base.n_layers = 4;
        MetaKV mk(base);
        mk.set("shared_expert_intermediate_size", "512")
          .set("draft.architectures", "DFlashDraftModel")
          .set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "32")
          .set("draft.num_key_value_heads", "4")
          .set("draft.intermediate_size", "4096")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320")
          .set("draft.block_size", "16")
          .set("draft.dflash_config.mask_token_id", "248077")
          .set("draft.dflash_config.target_layer_ids", "1 3");
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 2; ctx.max_spec = 15; ctx.draft_coupling = 1;
        AbStderr ce;
        const int rc = qwen35moe_ktq::declare(&b, mk.meta(), &ctx);
        const std::string err = ce.text();
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rc == RAD_E_UNSUPPORTED && err.find("draft-coupling") != std::string::npos &&
               err.find("DFlash") != std::string::npos);
    }

    /* 3. MTP draft_coupling declare refusals (depth > max rounds, missing ops). */
    {
        RadModelMeta m = make_qwen35_meta(4);
        MetaKV mk(m);
        mk.set("mtp_num_hidden_layers", "1");

        auto check_refusal = [&](int world, int max_spec, const char* hide_op) {
            reg_all_ktqi(*mk.meta(), true, true);
            RadBuilder b{};
            if (hide_op) b.undeclared.insert(hide_op);
            RadBuildCtx ctx = make_ctx(0, world, 256, 262144);
            ctx.max_seqs = 2; ctx.max_spec = max_spec; ctx.draft_coupling = 1;
            const int rc = stderr_of_rc([&]() { return qwen35_ktq::declare(&b, mk.meta(), &ctx); });
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(rc == RAD_E_UNSUPPORTED);
        };
        check_refusal(1, RAD_MTP_COUPLE_MAX_ROUNDS + 1, nullptr);
        check_refusal(1, 3, "mtp_couple_propose");
        check_refusal(1, 3, "row_topk");
        check_refusal(2, 3, "row_topk_merge");
        check_refusal(2, 3, "all_gather");
    }

    printf("  -> OK (MTP draft_coupling TP1/TP2 sharded & R16 replicated, BF16 logits_gemm, "
           "DFlash1 refusal, declare & step_fail guards)\n");
}

void test_m6_hardening_and_perf() {
    printf("[TEST] Checking M6 fixes, TP MM quantized embed, MTP store_kv/MM, and perf round...\n");
    auto has_op = [](const RadBuilder& b, const char* op) {
        int n = 0;
        for (const auto& o : b.ops) n += o.op == op;
        return n;
    };
    auto count_issued = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = b.op_of(is.op);
            if (o && o->op == op) ++n;
        }
        return n;
    };
    auto find_buf = [](const RadBuilder& b, const char* name) -> const RecBuf* {
        for (const auto& bf : b.bufs) if (bf.name == name) return &bf;
        return nullptr;
    };
    auto with_vit = [](MetaKV& mk) {
        mk.set("vision_config.depth", "2").set("vision_config.hidden_size", "1152")
          .set("vision_config.num_heads", "16").set("vision_config.intermediate_size", "4304")
          .set("vision_config.patch_size", "16").set("vision_config.temporal_patch_size", "2")
          .set("vision_config.in_channels", "3").set("vision_config.spatial_merge_size", "2")
          .set("vision_config.out_hidden_size", "5120").set("vision_config.num_position_embeddings", "2304")
          .set("vision_config.deepstack_visual_indexes", "").set("vision_config.hidden_act", "gelu_pytorch_tanh");
    };
    auto add_df2 = [](MetaKV& mk) {
        mk.set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "2").set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "32").set("draft.num_key_value_heads", "8")
          .set("draft.intermediate_size", "4096").set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000").set("draft.vocab_size", "248320")
          .set("draft.dflash_config.target_layer_ids", "1 3")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248070")
          .set("draft.dflash_config.selector_rank", "64")
          .set("draft.dflash_config.selector_top_k", "8")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16");
    };
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);

    /* 1. DFlash2 draft_coupling + draft_tree conflict clears tree mode cleanly, and missing
     * dflash_couple_propose is refused before m.df.declare. */
    {
        MetaKV mk(make_qwen35_meta(4));
        add_df2(mk);
        mk.set("draft.dflash_config.block_size", "4");
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 2048, 262144);
        ctx.max_seqs = 4; ctx.max_spec = 7;
        ctx.draft_tree = 1;
        ctx.draft_coupling = 1;
        assert(qwen35_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(b.drafter_parents == 0 && b.drafter.block == 8 && b.drafter.proposal_pitch == 7);
        assert(has_op(b, "attn_paged_tree") == 0 && has_op(b, "gdn_conv_recurrent_update_tree") == 0 &&
               has_op(b, "dflash_tree") == 0 && has_op(b, "dflash_couple_propose") == 2);

        reg_all_ktqi(*mk.meta(), true);
        RadBuilder bref{};
        bref.encs = b.encs;
        bref.undeclared.insert("dflash_couple_propose");
        const int rc = stderr_of_rc([&]() { return qwen35_ktq::declare(&bref, mk.meta(), &ctx); });
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(rc == RAD_E_UNSUPPORTED);
    }

    /* 2. max_out_rows > max_tok and kv_cache_dtype i8 / i4r / i6r acceptance and geometry guard. */
    {
        auto op_int_param = [](const RecOp& op, const char* k, int64_t* out) {
            for (const auto& rp : op.p) if (rp.key == k && rp.kind == RAD_P_INT) { *out = rp.ival; return true; }
            return false;
        };
        auto op_str_param = [](const RecOp& op, const char* k) -> const char* {
            for (const auto& rp : op.p) if (rp.key == k && rp.kind == RAD_P_STR) return rp.sval.c_str();
            return nullptr;
        };

        MetaKV mk(make_qwen35moe_meta());
        mk.set("qwen35.nextn_predict_layers", "1");
        reg_all_ktqi(*mk.meta(), true, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 64, 262144);
        ctx.max_seqs = 2; ctx.max_spec = 2; ctx.draft_coupling = 1;
        ctx.max_out_rows = 256;
        ctx.kv_dtype = RAD_I8;
        assert(qwen35moe_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        const RecBuf* hout = find_buf(b, "h_out");
        const RecBuf* lg   = find_buf(b, "logits");
        assert(hout && hout->d.shape[0] == 256 && lg && lg->d.shape[0] == 256);
        bool saw_full = false;
        for (const auto& kg : b.kv_groups)
            if (kg.d.kind == RAD_KV_FULL) { saw_full = true; assert(kg.d.dtype == RAD_I8); }
        assert(saw_full);
        const RecBuf* mtp_h = find_buf(b, "mtp_h");
        assert(mtp_h && mtp_h->d.kind == RAD_BUF_PERSIST);

        /* Rotated i4r and i6r accepted on MoE (hd=256, gqa=6) with MTP head at block_size=4. */
        for (uint32_t kdt : { (uint32_t)RAD_I4R, (uint32_t)RAD_I6R }) {
            const char* want_name = (kdt == RAD_I6R) ? "i6r" : "i4r";
            reg_all_ktqi(*mk.meta(), true, true);
            RadBuilder br{};
            br.kv_block = 4;
            ctx.kv_dtype = kdt;
            assert(qwen35moe_ktq::declare(&br, mk.meta(), &ctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            bool saw_rot_kv = false;
            for (const auto& kg : br.kv_groups)
                if (kg.d.kind == RAD_KV_FULL) { saw_rot_kv = true; assert(kg.d.dtype == kdt); }
            assert(saw_rot_kv);
            int n_attn = 0;
            for (const auto& op : br.ops) {
                if (op.op != "attn_paged") continue;
                int64_t bs = 0;
                const char* dt = op_str_param(op, "kv_dtype");
                assert(op_int_param(op, "block_size", &bs) && bs == 4);
                assert(dt && std::strcmp(dt, want_name) == 0);
                ++n_attn;
            }
            assert(n_attn == 17);   /* 16 trunk full-attention layers + 1 MTP head */
        }

        /* Dense Qwen3.5 + DFlash2 with i6r/i4r: trunk kv_attn gets i6r/i4r (bs=4), kv_draft falls back to i8. */
        for (uint32_t kdt : { (uint32_t)RAD_I4R, (uint32_t)RAD_I6R }) {
            const char* want_name = (kdt == RAD_I6R) ? "i6r" : "i4r";
            MetaKV dmk(make_qwen35_meta(4));
            add_df2(dmk);
            reg_all_ktqi(*dmk.meta(), true);
            RadBuilder bd{};
            bd.kv_block = 4;
            bd.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx dctx = make_ctx(0, 1, 128, 262144);
            dctx.max_seqs = 2; dctx.max_spec = 7; dctx.kv_dtype = kdt;
            assert(qwen35_ktq::declare(&bd, dmk.meta(), &dctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            bool saw_trunk = false, saw_draft = false;
            for (const auto& kg : bd.kv_groups) {
                if (kg.name == "kv_attn")  { saw_trunk = true; assert(kg.d.dtype == kdt); }
                if (kg.name == "kv_draft") { saw_draft = true; assert(kg.d.dtype == RAD_I8); }
            }
            assert(saw_trunk && saw_draft);
            bool saw_trunk_attn = false;
            for (const auto& op : bd.ops) {
                if (op.op != "attn_paged") continue;
                const char* dt = op_str_param(op, "kv_dtype");
                int64_t bs = 0;
                if (dt && std::strcmp(dt, want_name) == 0) {
                    assert(op_int_param(op, "block_size", &bs) && bs == 4);
                    saw_trunk_attn = true;
                }
            }
            assert(saw_trunk_attn);
        }

        /* Rotated i6r accepted on MoE gqa=8 (16Q/2KV) and gqa=4 (16Q/4KV) at hd=256. */
        for (int64_t nkv : { (int64_t)2, (int64_t)4 }) {
            RadModelMeta gm = make_qwen35moe_meta();
            gm.n_layers = 4; gm.n_head = 16; gm.n_head_kv = nkv; gm.head_dim = 256;
            MetaKV gmk(gm);
            reg_all_ktqi(*gmk.meta(), true);
            RadBuilder bg{};
            bg.kv_block = 4;
            RadBuildCtx gctx = make_ctx(0, 1, 64, 262144);
            gctx.kv_dtype = RAD_I6R;
            assert(qwen35moe_ktq::declare(&bg, gmk.meta(), &gctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;
        }

        /* Refusal on unsupported rotated KV geometries: head_dim != 256 or unsupported gqa (e.g. gqa=2). */
        for (uint32_t kdt : { (uint32_t)RAD_I4R, (uint32_t)RAD_I6R }) {
            RadModelMeta bad_hd = make_qwen35_meta(4);
            bad_hd.head_dim = 128;
            RadBuilder b1{};
            RadBuildCtx c1 = make_ctx(0, 1, 64, 262144);
            c1.kv_dtype = kdt;
            const int rc1 = stderr_of_rc([&]() { return qwen35_ktq::declare(&b1, &bad_hd, &c1); });
            assert(rc1 == RAD_E_UNSUPPORTED);

            RadModelMeta bad_gqa = make_qwen35_meta(4);
            bad_gqa.n_head = 8; bad_gqa.n_head_kv = 4; bad_gqa.head_dim = 256;   /* gqa = 2 */
            RadBuilder b2{};
            const int rc2 = stderr_of_rc([&]() { return qwen35_ktq::declare(&b2, &bad_gqa, &c1); });
            assert(rc2 == RAD_E_UNSUPPORTED);
        }
    }

    /* 3. TP2/TP4 multimodal + quantized token_embd (tok_m > 0 and tok_bits > 0): text-only skips
     * fill/all_reduce; MM runs embed (rank 0) / fill (rank > 0) + scatter_rows + all_reduce. */
    for (int use_tq : { 0, 1 }) {
        RadEncoding te{};
        if (use_tq) {
            te = rad_enc_affine(RAD_U4, RAD_BF16, 1, 128);
            rad_enc_add_plane(&te, "table", RAD_F32, 1, 16);
            rad_enc_copy_str(te.transform, "fwht128");
        } else {
            assert(ktqi_encoding_make_r16(40, KTQI_CB_MAD, 0, 248320, 5120, &te) == RAD_OK);
        }
        for (int world : { 2, 4 }) {
            for (int rnk : { 0, 1 }) {
                MetaKV mk(make_qwen35_meta(4));
                with_vit(mk);
                reg_all_ktqi(*mk.meta(), true);
                RadBuilder b{};
                b.encs = { { "v.", rad_enc_plain(RAD_BF16) }, { "token_embd", te } };
                RadBuildCtx ctx = make_ctx(rnk, world, 128, 262144);
                ctx.max_seqs = 2; ctx.max_enc_patches = 256;
                assert(qwen35_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
                V3_WEIGHTS = nullptr; N_V3 = 0;

                const auto p_txt = kit(b, {}, { 8 });
                const auto p_mm  = kit(b, {}, { 8 });
                std::vector<int32_t> mm_rows = { 1, 2 };
                std::vector<uint16_t> mm_embd((size_t)2 * 5120, 0);
                p_mm->b.n_mm_rows = 2;
                p_mm->b.mm_rows = mm_rows.data();
                p_mm->b.mm_embd = mm_embd.data();
                const auto v_txt = run_passes(b, qwen35_ktq::step, { p_txt.get() }, rnk, world);
                const auto v_mm  = run_passes(b, qwen35_ktq::step, { p_mm.get() }, rnk, world);
                assert(steps_ok(v_txt) && report_lint(lint_step(b, view(v_txt))) == 0);
                assert(steps_ok(v_mm) && report_lint(lint_step(b, view(v_mm))) == 0);

                const char* em_name = use_tq ? "embed_tq" : "embed_ktqi";
                assert(count_issued(b, *v_txt[0], em_name) == 1);
                assert(count_issued(b, *v_txt[0], "fill") == 0);
                assert(count_issued(b, *v_txt[0], "scatter_rows") == 0);
                /* TP2: below the AQ sites' rows every trunk all-reduce goes into the next norm's ar_rmsnorm (the last
                 * one into the final norm's); the embedding's stays alone */
                const int n_fold = world == 2 ? 4 * 2 : 0;
                assert(count_issued(b, *v_txt[0], "all_reduce") == 4 * 2 - n_fold);
                assert(count_issued(b, *v_txt[0], "ar_rmsnorm") == n_fold);

                assert(count_issued(b, *v_mm[0], "scatter_rows") == 1);
                assert(count_issued(b, *v_mm[0], "all_reduce") == 1 + 4 * 2 - n_fold);
                assert(count_issued(b, *v_mm[0], "ar_rmsnorm") == n_fold);
                if (rnk == 0) {
                    assert(count_issued(b, *v_mm[0], em_name) == 1);
                    assert(count_issued(b, *v_mm[0], "fill") == 0);
                } else {
                    assert(count_issued(b, *v_mm[0], em_name) == 0);
                    assert(count_issued(b, *v_mm[0], "fill") == 1);
                }
            }
        }
    }

    /* 4. Multimodal + MTP (history scatter into mtp_e on quantized & BF16 embeds) + MTP
     * n_draft_out == 0 uses attn.store_kv() (no attn_paged / moe). */
    for (int tok_ktq : { 0, 1 }) {
        RadModelMeta mbase = make_qwen35moe_meta();
        mbase.n_layers = 4;
        RadEncoding te{};
        if (tok_ktq) assert(ktqi_encoding_make_r16(40, KTQI_CB_MAD, 0, mbase.n_vocab, 5120, &te) == RAD_OK);
        MetaKV mk(mbase);
        with_vit(mk);
        mk.set("qwen35.nextn_predict_layers", "1");
        reg_all_ktqi(*mk.meta(), true, true);
        RadBuilder b{};
        b.encs = { { "v.", rad_enc_plain(RAD_BF16) } };
        if (tok_ktq) b.encs.push_back({ "token_embd", te });
        RadBuildCtx ctx = make_ctx(1, 2, 128, 262144);
        ctx.max_seqs = 2; ctx.max_spec = 2; ctx.max_enc_patches = 256;
        assert(qwen35moe_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        /* Chunked history pass without draft rows (n_draft_out == 0) calls store_kv only. */
        const auto ver0 = kit(b, {}, { 8 });
        auto chunk = history_pass(b, *ver0);
        chunk->b.n_draft_out = 0; chunk->b.draft_out_ids = nullptr;
        chunk->b.n_out = 0; chunk->b.out_ids = nullptr;
        const auto vc = run_passes(b, qwen35moe_ktq::step, { ver0.get(), chunk.get() }, 1, 2);
        assert(steps_ok(vc) && report_lint(lint_step(b, view(vc))) == 0);
        assert(count_issued(b, *vc[1], "kv_store") == 1 && count_issued(b, *vc[1], "attn_paged") == 0 &&
               count_issued(b, *vc[1], "moe_ktq_gate_up") == 0);

        /* History pass with MM rows scatters into mtp_e + reduces cleanly; draft round 2 skips MM. */
        std::vector<int32_t> mm_rows = { 0, 1 };
        std::vector<uint16_t> mm_embd((size_t)2 * 5120, 0);
        auto hist_mm = history_pass(b, *ver0);
        hist_mm->b.n_mm_rows = 2; hist_mm->b.mm_rows = mm_rows.data(); hist_mm->b.mm_embd = mm_embd.data();
        const auto r2 = round_pass(b, 2, 2);
        const auto vm = run_passes(b, qwen35moe_ktq::step, { ver0.get(), hist_mm.get(), r2.get() }, 1, 2);
        assert(steps_ok(vm) && report_lint(lint_step(b, view(vm))) == 0);
        assert(count_issued(b, *vm[1], "scatter_rows") == 1);
        assert(count_issued(b, *vm[2], "scatter_rows") == 0);
        if (tok_ktq) {
            assert(count_issued(b, *vm[1], "fill") == 1 && count_issued(b, *vm[1], "embed_ktqi") == 0);
            assert(count_issued(b, *vm[2], "fill") == 0 && count_issued(b, *vm[2], "embed_ktqi") == 1);
        }
    }

    /* 5. batch->enc on a text-only model fails cleanly via rad_step_fail; undeclared slot fails. */
    {
        RadModelMeta m = make_qwen35_meta(4);
        reg_all_ktqi(m, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        RadCtx c{}; c.rank = 0;
        RadBatch eb{}; eb.enc = 1;
        qwen35_ktq::step(&c, &eb);
        assert(!c.step_fail.empty() && c.step_fail.find("text-only") != std::string::npos);

        RadCtx cu{}; cu.rank = 0; cu.slot_base = 7;
        qwen35_ktq::step(&cu, &eb);
        assert(!cu.step_fail.empty());
    }

    /* 6. HcProject pend parity + MoE sh_down_first_lo/hi (T=1 vs T=4 vs T=64). */
    {
        RadModelMeta m = make_qwen35moe_meta();
        m.n_layers = 4;
        reg_all_ktqi(m, true);
        static float dirs[4 * 5120] = { 1.0f };
        static float scales[4] = { 0.0f, 0.5f, 0.0f, 0.0f };
        RadControlVector cv{}; cv.n_layers = 4; cv.n_embd = 5120; cv.dir = dirs; cv.scales = scales;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_seqs = 4;
        ctx.cvec = &cv;
        assert(qwen35moe_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        /* T=4 triggers sh_down_first (2 <= T <= 32): shared down gemm_nt precedes moe_ktq_down. */
        const auto d1  = kit(b, { 1 }, {});
        const auto d4  = kit(b, { 1, 1, 1, 1 }, {});
        const auto d64 = kit(b, {}, { 64 });
        d1->b.control_vector = 1;
        d4->b.control_vector = 15;
        d64->b.control_vector = 1;
        const auto v = run_passes(b, qwen35moe_ktq::step, { d1.get(), d4.get(), d64.get() });
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);

        auto sh_before_routed_dn = [&](const RadCtx& cx) {
            int n = 0;
            bool seen_hc = false;
            size_t last_add = (size_t)-1;
            for (size_t i = 0; i < cx.issues.size(); ++i) {
                const RecOp* o = b.op_of(cx.issues[i].op);
                if (!o) continue;
                if (o->op == "add") last_add = i;
                if (o->op == "hc_project") {
                    assert(last_add != (size_t)-1 && last_add < i);
                    seen_hc = true;
                }
                if (o->op == "moe_ktq_down") {
                    /* Look right before moe_ktq_down vs after moe_gather for shared down gemm_nt (N=5120). */
                    if (i >= 1) {
                        const RecOp* prev = b.op_of(cx.issues[i - 1].op);
                        if (prev && prev->op == "gemm_nt") ++n;
                    }
                }
            }
            assert(seen_hc);
            return n;
        };
        assert(sh_before_routed_dn(*v[0]) == 0);   /* T=1: below lo=2 */
        assert(sh_before_routed_dn(*v[1]) == 4);   /* T=4: inside [2, 32] */
        assert(sh_before_routed_dn(*v[2]) == 0);   /* T=64: above hi=32 */
    }

    /* 7. probe meta_val guard handles missing kv arrays cleanly. */
    {
        RadModelMeta mp{};
        mp.n_layers = 4; mp.n_embd = 5120; mp.n_head = 16; mp.n_head_kv = 4; mp.head_dim = 256;
        mp.n_vocab = 248320;
        RadArchProbe out{};
        assert(qwen35_ktq::probe(&mp, &out) == RAD_OK && out.shape_probe_ok == 1);
    }

    /* 8. Stage 3 Challenger regression (MTP coupled seq_ids/L guard, lrows bound on op_dsel/op_dback/op_lm,
     * and L=1 < max_seqs all_gather numel slice). */
    {
        auto param_range = [](const RecOp& op, const char* k, long long* lo, long long* hi) {
            for (const auto& rp : op.p) {
                if (rp.key == k) { *lo = rp.ival; *hi = rp.ihi; return true; }
            }
            return false;
        };
        RadModelMeta m = make_qwen35_meta(4);
        MetaKV mk(m);
        mk.set("mtp_num_hidden_layers", "1");
        reg_all_ktqi(*mk.meta(), true, false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 64, 262144);
        ctx.max_seqs = 4; ctx.max_spec = 2; ctx.draft_coupling = 1;
        ctx.max_out_rows = 256;
        assert(qwen35_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        /* 8a. op_dsel (last gather_rows), op_dback (last cast), and op_lm (last ktqi_dense) bound by min(256, 64) = 64. */
        const RecOp *op_dsel = nullptr, *op_dback = nullptr, *op_lm = nullptr, *op_dgath = nullptr;
        for (const auto& op : b.ops) {
            if (op.op == "gather_rows") op_dsel = &op;
            if (op.op == "cast")        op_dback = &op;
            if (op.op == qwen35_ktq::kKtqiDenseOp) op_lm = &op;
            if (op.op == "all_gather" && !head_gather(b, &op)) op_dgath = &op;
        }
        long long lo = -1, hi = -1;
        assert(op_dsel && param_range(*op_dsel, "M", &lo, &hi) && lo == 1 && hi == 64);
        assert(op_dback && param_range(*op_dback, "M", &lo, &hi) && lo == 1 && hi == 64);
        assert(op_lm && param_range(*op_lm, "M", &lo, &hi) && lo == 1 && hi == 64);
        assert(op_dgath && param_range(*op_dgath, "numel", &lo, &hi) &&
               lo == qwen35_ktq::MtpDenseKTQ::kCoupleTopR * 2 &&
               hi == 4 * qwen35_ktq::MtpDenseKTQ::kCoupleTopR * 2);

        /* 8b. Execute history_pass (max_out_rows > max_tok, L=1 < max_seqs) + round_pass + lint_step. */
        int32_t sids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        const auto ver1 = kit(b, { 4 }, {});
        auto his1 = history_pass(b, *ver1);
        auto r2_1 = round_pass(b, 1, 2);
        his1->b.seq_ids = sids; r2_1->b.seq_ids = sids;
        const auto v1 = run_passes(b, qwen35_ktq::step, { ver1.get(), his1.get(), r2_1.get() }, 0, 2);
        assert(steps_ok(v1) && report_lint(lint_step(b, view(v1))) == 0);
        for (size_t pi : { (size_t)1, (size_t)2 }) {
            const RecIssue* gi = drafter_gather_issue(b, *v1[pi]);
            assert(gi && gi->n == 1 * qwen35_ktq::MtpDenseKTQ::kCoupleTopR * 2);
        }

        /* 8c. Coupled MTP step refuses seq_ids=nullptr, L > max_seqs, and batch->n_seq > max_seqs;
         * chunked history pass with n_draft_out == 0 still succeeds with seq_ids == nullptr. */
        {
            auto his_nosid = history_pass(b, *ver1);
            his_nosid->b.seq_ids = nullptr;
            const auto vf1 = run_passes(b, qwen35_ktq::step, { his_nosid.get() }, 0, 2);
            assert(!vf1[0]->step_fail.empty() &&
                   vf1[0]->step_fail.find("seq_ids within max_seqs") != std::string::npos);
            assert(vf1[0]->issues.empty());

            auto r2_nosid = round_pass(b, 1, 2);
            r2_nosid->b.seq_ids = nullptr;
            const auto vf2 = run_passes(b, qwen35_ktq::step, { r2_nosid.get() }, 0, 2);
            assert(!vf2[0]->step_fail.empty() &&
                   vf2[0]->step_fail.find("seq_ids within max_seqs") != std::string::npos);

            auto r2_big = round_pass(b, 5, 2);
            r2_big->b.seq_ids = sids;
            const auto vf3 = run_passes(b, qwen35_ktq::step, { r2_big.get() }, 0, 2);
            assert(!vf3[0]->step_fail.empty() &&
                   vf3[0]->step_fail.find("seq_ids within max_seqs") != std::string::npos);

            auto his_big = history_pass(b, *ver1);
            his_big->b.n_draft_out = 5;
            std::vector<int32_t> dout = { 0, 1, 2, 3, 4 };
            his_big->b.draft_out_ids = dout.data();
            his_big->b.seq_ids = sids;
            const auto vf4 = run_passes(b, qwen35_ktq::step, { his_big.get() }, 0, 2);
            assert(!vf4[0]->step_fail.empty() &&
                   vf4[0]->step_fail.find("seq_ids within max_seqs") != std::string::npos);

            auto chunk_nosid = history_pass(b, *ver1);
            chunk_nosid->b.n_draft_out = 0; chunk_nosid->b.draft_out_ids = nullptr;
            chunk_nosid->b.n_out = 0; chunk_nosid->b.out_ids = nullptr;
            chunk_nosid->b.seq_ids = nullptr;
            const auto vok = run_passes(b, qwen35_ktq::step, { ver1.get(), chunk_nosid.get() }, 0, 2);
            assert(steps_ok(vok) && report_lint(lint_step(b, view(vok))) == 0);
        }
    }

    /* 9. Stage 3 Challenger regression (DFlash2 selector_top_k=64 + rerank refusal & max_tok < block refusal). */
    {
        const RadEncoding i8r = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
        for (bool with_rerank : { false, true }) {
            MetaKV mk(make_qwen35_meta(4));
            add_df2(mk);
            mk.set("draft.dflash_config.selector_top_k", "64");
            reg_all_ktqi(*mk.meta(), true);
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            if (with_rerank) b.encs.push_back({ "dflash.rerank_head", i8r });
            RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
            ctx.max_seqs = 2; ctx.max_spec = 7;
            const int rc = stderr_of_rc([&]() { return qwen35_ktq::declare(&b, mk.meta(), &ctx); });
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(rc == RAD_E_UNSUPPORTED);
        }
        {
            MetaKV mk(make_qwen35_meta(4));
            add_df2(mk);
            reg_all_ktqi(*mk.meta(), true);
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx ctx = make_ctx(0, 1, 4, 262144);
            ctx.max_seqs = 1; ctx.max_spec = 7;
            const int rc = stderr_of_rc([&]() { return qwen35_ktq::declare(&b, mk.meta(), &ctx); });
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(rc == RAD_E_INVAL);
        }
    }

    /* 10. Stage 3 Challenger regression (TP2 DFlash1 S=1 < max_seqs all_gather numel range + slice). */
    {
        TEST_N_EMBD = 2048; TEST_N_HEAD_V = 32; TEST_N_FF_EXP = 512; TEST_N_FF_SHEXP = 512;
        RadModelMeta base = make_qwen35moe_meta();
        base.n_layers = 4;
        base.n_embd = 2048; base.n_head = 16; base.n_head_kv = 2; base.head_dim = 256;
        base.n_ff = 512; base.n_expert = 16; base.n_expert_used = 4; base.n_vocab = 248320;
        MetaKV mk(base);
        mk.set("shared_expert_intermediate_size", "512")
          .set("linear_num_key_heads", "16").set("linear_num_value_heads", "32")
          .set("draft.architectures", "DFlashDraftModel").set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128").set("draft.num_attention_heads", "32")
          .set("draft.num_key_value_heads", "4").set("draft.intermediate_size", "4096")
          .set("draft.rms_norm_eps", "1e-06").set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320").set("draft.block_size", "4")
          .set("draft.dflash_config.mask_token_id", "248077")
          .set("draft.dflash_config.target_layer_ids", "1 3");
        reg_all_ktqi(*mk.meta(), true);
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);
        ctx.max_seqs = 4; ctx.max_spec = 3;
        assert(qwen35moe_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        auto param_range = [](const RecOp& op, const char* k, long long* lo, long long* hi) {
            for (const auto& rp : op.p) if (rp.key == k) { *lo = rp.ival; *hi = rp.ihi; return true; }
            return false;
        };
        const RecOp* op_dgath = drafter_gather(b);
        long long lo = -1, hi = -1;
        assert(op_dgath && param_range(*op_dgath, "numel", &lo, &hi) &&
               lo == qwen35moe_ktq::Dflash1KTQ::kTopR * 2 &&
               hi == 12 * qwen35moe_ktq::Dflash1KTQ::kTopR * 2);

        const auto ver = kit(b, { 4 }, {});
        const auto cx  = context_pass(b, *ver);
        const auto qp  = query_pass(b, 1, 4, 3);
        const auto v = run_passes(b, qwen35moe_ktq::step, { ver.get(), cx.get(), qp.get() }, 0, 2);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        const RecIssue* gi = drafter_gather_issue(b, *v[2]);
        assert(gi && gi->n == 3 * qwen35moe_ktq::Dflash1KTQ::kTopR * 2);
        TEST_N_EMBD = 5120; TEST_N_HEAD_V = 48; TEST_N_FF_EXP = 1024; TEST_N_FF_SHEXP = 512;
    }

    printf("  -> OK (DFlash2 coupling/tree, max_out_rows, i8/i4r KV, TP2/TP4 MM quant embed, "
           "MTP store_kv/MM, enc/slot guards, HcProject pend, MoeQKTQ sh_down_first, meta_val, "
           "Gate2 Challenger guards)\n");
}

/* FV-A3 (qwen35_ktq.cpp Model::fv_on): a step with fewer output rows than rows runs its last layer (full attention)
 * past K / V on the output rows only. test_aq's trunk (every weight ktqi a8g128 mad, layer 3 the attention layer), the
 * step's fusions on, TP1 and TP2, 16 and 1024 rows: against the fv_test_off step the R output rows' o / gate_up /
 * down issue at R rows (the other trunk projections at T), the residual and the gated attention move by two
 * gather_rows + two casts, the head's input is a cast of b_h's first R rows (no index gather), every issue past the
 * move names its rows (RAD_ISSUE_N), every all_reduce past layer 3's attention is R rows tall; no output row: no q
 * projection, no attention, o / feed-forward / final norm for layer 3 (its K / V still stored), except at the fused
 * qk_kv rows (<= 64: the whole layer). The step lint is clean throughout. */
void test_fv() {
    printf("[TEST] Checking FV-A3: the last layer on the output rows only...\n");
    static std::vector<V3Weight> v3;
    static std::vector<std::string> names, keys_s;
    static std::vector<const char*> keys, vals;
    v3.clear(); names.clear(); keys_s.clear(); keys.clear(); vals.clear();
    names.reserve(64);
    struct Sh { const char* fmt; int64_t rows, cols; int stacked; };
    const Sh gdn[] = { { "blk.%d.ssm_qkv.weight", 10240, 5120, 0 }, { "blk.%d.ssm_z.weight", 6144, 5120, 0 },
                       { "blk.%d.ssm_out.weight", 5120, 6144, 0 } };
    const Sh att[] = { { "blk.%d.attn_qg.weight", 12288, 5120, 0 }, { "blk.%d.attn_k.weight", 1024, 5120, 0 },
                       { "blk.%d.attn_v.weight", 1024, 5120, 0 }, { "blk.%d.attn_output.weight", 5120, 6144, 0 } };
    const Sh mlp[] = { { "blk.%d.ffn_gate_up.weight", 34816, 5120, 1 }, { "blk.%d.ffn_down.weight", 5120, 17408, 0 } };
    std::vector<const Sh*> sh;
    for (int l = 0; l < 4; ++l) {
        if (l == 3) for (const Sh& x : att) { sh.push_back(&x); }
        else for (const Sh& x : gdn) { sh.push_back(&x); }
        for (const Sh& x : mlp) sh.push_back(&x);
    }
    for (size_t i = 0; i < sh.size(); ++i) {
        const int l = i < 15 ? (int)(i / 5) : 3;
        char nm[96];
        std::snprintf(nm, sizeof nm, sh[i]->fmt, l);
        names.push_back(nm);
        keys_s.push_back(std::string("ktq.act.") + nm);
    }
    for (size_t i = 0; i < sh.size(); ++i) {
        v3.push_back({ names[i].c_str(), 64, KTQI_CB_MAD, sh[i]->stacked, sh[i]->rows, sh[i]->cols });
        keys.push_back(keys_s[i].c_str());
        vals.push_back("a8g128");
    }
    V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
    RadModelMeta m = make_qwen35_meta(4);
    m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();

    for (int world : { 1, 2 }) {
        RadBuildCtx ctx = make_ctx(0, world, 4096, 262144);
        ctx.max_seqs = 4;   /* max_logit_rows 4: room for the 3-output-row steps */
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        auto run = [&](int64_t T, int64_t R, const int32_t* ids, RadCtx& c) {
            static std::vector<int32_t> toks;
            toks.assign((size_t)T, 0);
            static int32_t cu[3];
            cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
            c.rank = 0;
            c.world = world;
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = 1; batch.n_out = R;
            batch.token_ids = toks.data(); batch.out_ids = R > 0 ? ids : nullptr; batch.cu_seqlens = cu;
            qwen35_ktq::step(&c, &batch);
        };
        auto count = [&](const RadCtx& c, const char* opn, int64_t n = -1) {
            int k = 0;
            for (const auto& is : c.issues) {
                const auto* d = b.op_of(is.op);
                k += d && d->op == opn && (n < 0 || is.n == n);
            }
            return k;
        };
        auto dense_rows = [&](const RadCtx& c, int64_t n) {
            int k = 0;
            for (const auto& is : c.issues) {
                const auto* d = b.op_of(is.op);
                k += d && d->op == qwen35_ktq::kKtqiDenseOp && is.n == n;
            }
            return k;
        };
        static const int32_t ids1[1] = { 0 };
        for (int64_t T : { (int64_t)16, (int64_t)1024 }) {
            const int32_t idsN[3] = { 2, 7, (int32_t)T - 1 };
            for (int64_t R : { (int64_t)0, (int64_t)1, (int64_t)3 }) {
                const int32_t* ids = R == 1 ? ids1 : idsN;
                RadCtx c0{}, c1{};
                qwen35_ktq::fv_test_off() = true;
                run(T, R, ids, c0);
                qwen35_ktq::fv_test_off() = false;
                run(T, R, ids, c1);
                assert(report_lint(lint_step(b, { &c1 })) == 0);
                const int d0 = dense_rows(c0, T);
                if (R > 0) {
                    assert(dense_rows(c1, T) == d0 - 3 && dense_rows(c1, R) == 3);   /* o, gate_up, down */
                    /* two gathers in, the head's gather replaced by a copy (its indices would not be a batch field) */
                    assert(count(c1, "gather_rows") == count(c0, "gather_rows") + 1);
                    assert(count(c1, "cast") == count(c0, "cast") + 3);
                    /* past the move every issue names its rows (RAD_ISSUE_N): the step's band (RAD_N_BATCH) is n_tok's */
                    bool moved = false;
                    for (const auto& is : c1.issues) {
                        const auto* d = b.op_of(is.op);
                        moved = moved || (d && d->op == "gather_rows" && is.n == R && !d->reads.empty() &&
                                          b.bufs[d->reads[0] - 1].name == "attn_out");
                        if (moved) assert(is.n != RAD_N_BATCH);
                    }
                    assert(moved);
                    /* the head's input: b_h's first R rows copied into h_out */
                    int heads = 0;
                    for (const auto& is : c1.issues) {
                        const auto* d = b.op_of(is.op);
                        heads += d && d->op == "cast" && is.n == R && d->writes.size() == 1 &&
                                 b.bufs[d->writes[0] - 1].name == "h_out";
                    }
                    assert(heads == 1);
                    if (world == 2) {
                        /* past layer 3's attention every all-reduce is the R rows' */
                        int n_ar_r = 0;
                        for (const auto& is : c1.issues) {
                            const auto* d = b.op_of(is.op);
                            n_ar_r += d && d->op == "all_reduce" && is.n == R * m.n_embd;
                        }
                        assert(n_ar_r + count(c1, "ar_rmsnorm", R) >= 1);
                    }
                } else if (T <= 64) {
                    /* the step's fused qk_kv rows (ktq_qk_rows): the whole layer, as with the pin */
                    assert(c1.issues.size() == c0.issues.size());
                } else {
                    /* layer 3: K / V only -- no qg, o, gate_up, down; no attention; no final norm, no head */
                    assert(dense_rows(c1, T) == d0 - 4);
                    assert(c1.issues.size() < c0.issues.size());
                    assert(count(c1, "gather_rows") == 0);
                }
            }
        }
        printf("  -> OK (TP%d: 16 / 1024 rows, 0 / 1 / 3 output rows; lint clean)\n", world);
    }
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

/* Wave 2/3 mainline sync and P0/P1 regressions for qwen35_ktq and qwen35moe_ktq:
 * - P0.2: rad_ctx_draft_head(ctx) skips DFlash2 and native MTP when draft_head_off != 0.
 * - P0.3: MtpHeadKTQ decl_ktq_proj_span + all_gather on replicated rows=r16 output.weight at L <= 16.
 * - v2.9.0 Section 3.2: cvec_row_gates declaration + TP2 two-stream step_pipelined (T >= 1024). */
void test_mainline_sync_and_p0_fixes() {
    printf("[TEST] Checking mainline v2.9.0 sync (step_pipelined, cvec_row_gates), draft_head_off, and MTP r16 span...\n");

    auto count_issued_op = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = b.op_of(is.op);
            if (o && o->op == op) ++n;
        }
        return n;
    };

    /* 1. P0.2: draft_head_off = 1 skips DFlash2 and MTP drafter declarations while max_spec > 0. */
    {
        const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
        MetaKV mk_df(make_qwen35_meta(4));
        mk_df.set("draft.architectures", "DFlash2DraftModel")
             .set("draft.num_hidden_layers", "2")
             .set("draft.head_dim", "128")
             .set("draft.num_attention_heads", "32")
             .set("draft.num_key_value_heads", "8")
             .set("draft.intermediate_size", "4096")
             .set("draft.rms_norm_eps", "1e-06")
             .set("draft.rope_theta", "10000000")
             .set("draft.vocab_size", "248320")
             .set("draft.dflash_config.target_layer_ids", "1 3")
             .set("draft.dflash_config.block_size", "8")
             .set("draft.dflash_config.mask_token_id", "248070")
             .set("draft.dflash_config.selector_rank", "64")
             .set("draft.dflash_config.selector_top_k", "8")
             .set("draft.dflash_config.conv_kernel_size", "2")
             .set("draft.dflash_config.conv_group_size", "16");
        reg_all_ktqi(*mk_df.meta(), true);
        RadBuilder b_df_off{};
        b_df_off.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx_off = make_ctx(0, 1, 128, 262144);
        ctx_off.max_seqs = 2;
        ctx_off.max_spec = 7;
        ctx_off.draft_head_off = 1;
        assert(qwen35_ktq::declare(&b_df_off, mk_df.meta(), &ctx_off) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(b_df_off.drafter_name.empty());
        assert(find_b(b_df_off, "dflash_src") == nullptr);

        MetaKV mk_mtp(make_qwen35_meta(4));
        mk_mtp.set("mtp_num_hidden_layers", "1");
        reg_all_ktqi(*mk_mtp.meta(), true, true);
        RadBuilder b_mtp_off{};
        RadBuildCtx ctx_mtp_off = make_ctx(0, 1, 128, 262144);
        ctx_mtp_off.max_seqs = 2;
        ctx_mtp_off.max_spec = 3;
        ctx_mtp_off.draft_head_off = 1;
        assert(qwen35_ktq::declare(&b_mtp_off, mk_mtp.meta(), &ctx_mtp_off) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(b_mtp_off.drafter_name.empty());
    }

    /* 2. P0.3: TP2 MtpHeadKTQ with replicated r16 output.weight issues op_lm_span + all_gather at L <= 16. */
    {
        MetaKV mk(make_qwen35_meta(4));
        mk.set("mtp_num_hidden_layers", "1");
        reg_all_ktqi(*mk.meta(), true, true);
        for (auto& w : V3_ALL)
            if (std::strcmp(w.name, "output.weight") == 0) w.r16 = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);
        ctx.max_seqs = 20;
        ctx.max_spec = 2;
        assert(qwen35_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;

        /* Trunk head gather + MTP head gather = 2 all_gather ops. */
        assert(count_op(b, "all_gather") == 2);

        const auto ver2 = kit(b, { 3, 3 }, {});
        const auto his2 = history_pass(b, *ver2);
        const auto r2_2 = round_pass(b, 2, 2);
        const auto v_lo = run_passes(b, qwen35_ktq::step, { ver2.get(), his2.get(), r2_2.get() }, 0, 2);
        assert(steps_ok(v_lo) && report_lint(lint_step(b, view(v_lo))) == 0);
        assert(count_issued_op(b, *v_lo[0], "all_gather") == 1);
        assert(count_issued_op(b, *v_lo[1], "all_gather") == 1);
        assert(count_issued_op(b, *v_lo[2], "all_gather") == 1);

        /* L = 20 > 16 falls back to full op_lm without drafter all_gather. */
        const auto r2_20 = round_pass(b, 20, 2);
        const auto v_hi = run_passes(b, qwen35_ktq::step, { r2_20.get() }, 0, 2);
        assert(steps_ok(v_hi) && report_lint(lint_step(b, view(v_hi))) == 0);
        assert(count_issued_op(b, *v_hi[0], "all_gather") == 0);
    }

    /* 3. Omni HATS/CAST v3+ (HcCastRoute / HcCastAdd / PID gate) + TP2 two-stream step_pipelined at T = 1024. */
    {
        RadModelMeta m = make_qwen35_meta(4);
        const int64_t E = 5120, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
        std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
        std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
        std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
        std::vector<int32_t> cast_seq((size_t)(max_slots + 4096 + 65536), 0);
        RadControlVector cv{};
        cv.n_layers          = n_layers;
        cv.n_embd            = E;
        cv.cast_dir          = cast_dir.data();
        cv.cast_router       = cast_router.data();
        cv.cast_rmap         = cast_rmap.data();
        cv.cast_seq_route    = cast_seq.data();
        cv.cast_router_layer = 1;
        cv.cast_n_routes     = n_routes;
        cv.cast_n_experts    = n_experts;
        cv.cast_max_slots    = max_slots | (1ll << 53); /* gate_layer = 1 */
        cv.cast_first        = 1;
        cv.cast_last         = 2;
        cv.cast_min_margin   = 0.05f;
        cv.cast_flags        = 1u | (1u << 28); /* CAST + PID token gate */

        reg_all_ktqi(m, true);
        RadBuilder bc{};
        RadBuildCtx ctxc = make_ctx(0, 1, 128, 262144);
        ctxc.cvec = &cv;
        assert(qwen35_ktq::declare(&bc, &m, &ctxc) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(find_b(bc, "cast_on") != nullptr);
        assert(count_op(bc, "hc_cast_route") == 1);
        assert(count_op(bc, "hc_token_gate_eval") == 1);
        assert(count_op(bc, "hc_cast_add") == 2);
        assert(qwen35_ktq::g_model[0].cvec_has_pid);

        /* TP2 max_tok = 2048 WITH CAST-only cvec (b_proj_on == 0, b_cast_on != 0) MUST disable pipe_on. */
        reg_all_ktqi(m, true);
        RadBuilder bp_cv{};
        RadBuildCtx ctxp_cv = make_ctx(0, 2, 2048, 262144);
        ctxp_cv.cvec = &cv;
        assert(qwen35_ktq::declare(&bp_cv, &m, &ctxp_cv) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(find_b(bp_cv, "pipe_cu") == nullptr);
        assert(!qwen35_ktq::g_model[0].pipe_on);

        /* TP2 max_tok = 2048 without cvec enables two-stream step_pipelined at T >= 1024. */
        static std::vector<std::string> a8_keys_s;
        static std::vector<const char*> a8_keys, a8_vals;
        a8_keys_s.clear(); a8_keys.clear(); a8_vals.clear();
        reg_all_ktqi(m, true);
        for (const auto& w : V3_ALL) {
            if (std::strcmp(w.name, "output.weight") == 0) continue;
            a8_keys_s.push_back(std::string("ktq.act.") + w.name);
        }
        for (const auto& ks : a8_keys_s) {
            a8_keys.push_back(ks.c_str());
            a8_vals.push_back("a8g128");
        }
        m.n_kv = (int)a8_keys.size();
        m.kv_key = a8_keys.data();
        m.kv_val = a8_vals.data();

        RadBuilder bp{};
        RadBuildCtx ctxp = make_ctx(0, 2, 2048, 262144);
        assert(qwen35_ktq::declare(&bp, &m, &ctxp) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(find_b(bp, "pipe_cu") != nullptr);
        assert(bp.concurrent.size() >= 3);

        const auto k1024 = kit(bp, {}, { 1024 });
        const auto v1024 = run_passes(bp, qwen35_ktq::step, { k1024.get() }, 0, 2);
        assert(steps_ok(v1024) && report_lint(lint_step(bp, view(v1024))) == 0);
        assert(!v1024[0]->joins.empty());
        int lane1_ar = 0, lane1_actq = 0;
        for (const auto& is : v1024[0]->issues) {
            const RecOp* o = bp.op_of(is.op);
            if (!o) continue;
            if (o->op == "all_reduce" && is.lane == 1) ++lane1_ar;
            if (o->op == KTQI_OP_ACTQ && is.lane == 1) ++lane1_actq;
        }
        assert(lane1_ar >= 16);   /* 2 pieces across 8 blocks (+ embed AR) on lane 1 */
        assert(lane1_actq == 0);  /* shared KtqAqBuf stays strictly on lane 0 */

        /* T = 512 < 1024 stays serial (0 lane-1 issues, 0 joins). */
        const auto k512 = kit(bp, {}, { 512 });
        const auto v512 = run_passes(bp, qwen35_ktq::step, { k512.get() }, 0, 2);
        assert(steps_ok(v512) && report_lint(lint_step(bp, view(v512))) == 0);
        assert(v512[0]->joins.empty());
    }
    printf("  -> OK (draft_head_off, TP2 MTP r16 span, Omni HATS/CAST v3+ PID + pipe_on guard, TP2 step_pipelined T=1024)\n");
}

/* Omni HATS/CAST v3+ (HcProject + HcCastRoute + HcCastAdd + SoftShield + TP2/TP4 symmetry +
 * router-only + drafter tap ordering + FV-A3/defer_add) & Hero422/qwen3.8-27b-exl3-v3-rad
 * (3.50 bpw, m=56, legacy "exl3" quant claim + "exl3i" scheme + "exl3.act.*" metadata). */
void test_omni_hats_cast_and_legacy_exl3_350bpw() {
    printf("[TEST] Omni HATS/CAST v3+ (HATS+CAST A+B, router-only, tap order, SoftShield, TP2/TP4) & legacy exl3 3.50 bpw...\n");

    constexpr uint32_t kCastFlagEnabled    = 1u;
    constexpr uint32_t kCastFlagPid        = 1u << 28;
    constexpr int      kCastGateLayerShift = 53;
    constexpr uint64_t kCastSoftShieldBit  = 1ull << 63;

    auto count_issued_op = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = b.op_of(is.op);
            if (o && o->op == op) ++n;
        }
        return n;
    };
    auto param_str = [](const RecOp& o, const char* k) -> std::string {
        for (const auto& pr : o.p)
            if (pr.key == k) return pr.sval;
        return {};
    };

    /* 1. Dense & MoE CAST-only (dir == nullptr -> b_proj_on == 0, b_cast_on != 0) + HATS+CAST A+B. */
    for (int is_moe : { 0, 1 }) {
        for (int with_hats : { 0, 1 }) {
            RadModelMeta m = is_moe ? make_qwen35moe_meta() : make_qwen35_meta(4);
            m.n_layers = 4;
            const int64_t E = m.n_embd, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
            std::vector<float>   dirs((size_t)(n_layers * E), 0.125f);
            std::vector<float>   scales = { 0.0f, 1.0f, 0.0f, -0.5f };
            std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
            std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
            std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
            std::vector<int32_t> cast_seq((size_t)(max_slots + 4096 + 65536), 0);
            RadControlVector cv{};
            cv.n_layers          = n_layers;
            cv.n_embd            = E;
            if (with_hats) {
                cv.dir    = dirs.data();
                cv.scales = scales.data();
            }
            cv.cast_dir          = cast_dir.data();
            cv.cast_router       = cast_router.data();
            cv.cast_rmap         = cast_rmap.data();
            cv.cast_seq_route    = cast_seq.data();
            cv.cast_router_layer = 1;
            cv.cast_n_routes     = n_routes;
            cv.cast_n_experts    = n_experts;
            cv.cast_max_slots    = max_slots | (1ll << kCastGateLayerShift); /* gate_layer = 1 */
            cv.cast_first        = 1;
            cv.cast_last         = 3; /* includes last layer (3) -> must disable FV-A3 on dense */
            cv.cast_min_margin   = 0.05f;
            cv.cast_flags        = kCastFlagEnabled | kCastFlagPid;

            reg_all_ktqi(m, !is_moe);
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
            ctx.max_seqs = 2;
            ctx.cvec = &cv;
            const int rc = is_moe ? qwen35moe_ktq::declare(&b, &m, &ctx)
                                  : qwen35_ktq::declare(&b, &m, &ctx);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            assert(rc == RAD_OK);
            assert(find_b(b, "cast_on") != nullptr);
            assert((find_b(b, "projection_on") != nullptr) == (with_hats != 0));
            assert(count_op(b, "hc_project") == (with_hats ? 2 : 0));
            assert(count_op(b, "hc_cast_route") == 1);
            assert(count_op(b, "hc_token_gate_eval") == 1);
            assert(count_op(b, "hc_cast_add") == 3);
            if (!is_moe) {
                /* Last layer (3) is CAST-steered -> FV-A3 MUST be off. */
                assert(!qwen35_ktq::g_model[0].fv_on);
            }

            auto fn = is_moe ? qwen35moe_ktq::step : qwen35_ktq::step;
            const auto k_on = kit(b, { 1, 1 }, {});
            k_on->b.control_vector = with_hats ? (1 | 8) : 8; /* HATS bit 0 + CAST bit 3 */
            const auto k_off = kit(b, { 1, 1 }, {});
            k_off->b.control_vector = 0;
            const auto v_on  = run_passes(b, fn, { k_on.get() });
            const auto v_off = run_passes(b, fn, { k_off.get() });
            assert(steps_ok(v_on) && report_lint(lint_step(b, view(v_on))) == 0);
            assert(steps_ok(v_off) && report_lint(lint_step(b, view(v_off))) == 0);
            assert(count_issued_op(b, *v_on[0], "hc_project") == (with_hats ? 2 : 0));
            assert(count_issued_op(b, *v_on[0], "hc_cast_route") == 1);
            assert(count_issued_op(b, *v_on[0], "hc_token_gate_eval") == 1);
            assert(count_issued_op(b, *v_on[0], "hc_cast_add") == 3);
            assert(count_issued_op(b, *v_off[0], "hc_project") == 0);
            assert(count_issued_op(b, *v_off[0], "hc_cast_route") == 0);
            assert(count_issued_op(b, *v_off[0], "hc_token_gate_eval") == 0);
            assert(count_issued_op(b, *v_off[0], "hc_cast_add") == 0);
            /* Steered layers flush residual add before hc_project / hc_cast_route / hc_cast_add,
             * and on layer 1 (where HATS + CAST route + PID gate + CAST add all coincide), verify
             * the exact sequence: add -> [hc_project] -> hc_cast_route -> hc_token_gate_eval -> hc_cast_add. */
            const auto& iss = v_on[0]->issues;
            bool saw_exact_l1 = false;
            for (size_t i = 0; i < iss.size(); ++i) {
                const RecOp* o = b.op_of(iss[i].op);
                if (!o) continue;
                if (o->op == "hc_cast_route") {
                    if (with_hats) {
                        assert(i >= 2 && i + 2 < iss.size());
                        assert(b.op_of(iss[i - 2].op)->op == "add");
                        assert(b.op_of(iss[i - 1].op)->op == "hc_project");
                        assert(b.op_of(iss[i + 1].op)->op == "hc_token_gate_eval");
                        assert(b.op_of(iss[i + 2].op)->op == "hc_cast_add");
                    } else {
                        assert(i >= 1 && i + 2 < iss.size());
                        assert(b.op_of(iss[i - 1].op)->op == "add");
                        assert(b.op_of(iss[i + 1].op)->op == "hc_token_gate_eval");
                        assert(b.op_of(iss[i + 2].op)->op == "hc_cast_add");
                    }
                    saw_exact_l1 = true;
                }
                if (o->op == "hc_project" || o->op == "hc_cast_route" || o->op == "hc_cast_add") {
                    assert(i > 0);
                    const RecOp* prev = b.op_of(iss[i - 1].op);
                    assert(prev && (prev->op == "add" || prev->op == "hc_cast_route" ||
                                    prev->op == "hc_token_gate_eval" || prev->op == "hc_project"));
                }
            }
            assert(saw_exact_l1);
        }
    }

    /* 2. Router-only layer (L1 routes, L2 adds) + HATS+CAST + DFlash2 tap ordering on SAME layer (L1). */
    {
        const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
        MetaKV mk(make_qwen35_meta(4));
        mk.set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "32")
          .set("draft.num_key_value_heads", "8")
          .set("draft.intermediate_size", "4096")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320")
          .set("draft.dflash_config.target_layer_ids", "1 2")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248070")
          .set("draft.dflash_config.selector_rank", "64")
          .set("draft.dflash_config.selector_top_k", "8")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16");
        const int64_t E = 5120, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
        std::vector<float>   dirs((size_t)(n_layers * E), 0.125f);
        std::vector<float>   scales = { 0.0f, 1.0f, 0.0f, 0.0f }; /* L1 HATS */
        std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
        std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
        std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
        std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
        RadControlVector cv{};
        cv.n_layers = n_layers; cv.n_embd = E;
        cv.dir = dirs.data(); cv.scales = scales.data();
        cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
        cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
        cv.cast_router_layer = 1; /* router-only on L1 */
        cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
        cv.cast_max_slots = max_slots;
        cv.cast_first = 2; cv.cast_last = 2; /* add only on L2 */
        cv.cast_min_margin = 0.05f; cv.cast_flags = kCastFlagEnabled;

        reg_all_ktqi(*mk.meta(), true);
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        ctx.max_seqs = 2; ctx.max_spec = 7; ctx.cvec = &cv;
        assert(qwen35_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        /* Non-vacuous FV-A3 check: L3 is neither tapped nor steered -> fv_on stays true. */
        assert(qwen35_ktq::g_model[0].fv_on);

        const auto k = kit(b, { 1, 1 }, {});
        k->b.control_vector = 1 | 8;
        const auto v = run_passes(b, qwen35_ktq::step, { k.get() });
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        /* Verify exact ordering on L1: add -> hc_project -> hc_cast_route -> cast(dflash_src).
         * And on L2: add -> hc_cast_add -> cast(dflash_src). */
        int pos_proj = -1, pos_route = -1, pos_tap1 = -1, pos_add2 = -1, pos_tap2 = -1;
        for (int i = 0; i < (int)v[0]->issues.size(); ++i) {
            const RecOp* o = b.op_of(v[0]->issues[(size_t)i].op);
            if (!o) continue;
            if (o->op == "hc_project") pos_proj = i;
            if (o->op == "hc_cast_route") pos_route = i;
            if (o->op == "hc_cast_add") pos_add2 = i;
            if (o->op == "cast" && o->writes.size() == 1 && b.bufs[o->writes[0] - 1].name == "dflash_src") {
                if (pos_tap1 < 0) pos_tap1 = i;
                else              pos_tap2 = i;
            }
        }
        assert(pos_proj > 0 && pos_route == pos_proj + 1 && pos_tap1 == pos_route + 1);
        assert(pos_add2 > pos_tap1 && pos_tap2 == pos_add2 + 1);
        assert(b.op_of(v[0]->issues[(size_t)(pos_proj - 1)].op)->op == "add");
        assert(b.op_of(v[0]->issues[(size_t)(pos_add2 - 1)].op)->op == "add");
    }

    /* 3. Cognitive SoftShield tap on last layer (layer 3) disables FV-A3 and TP2 pipe_on. */
    {
        RadModelMeta m = make_qwen35_meta(4);
        const int64_t E = 5120, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
        /* Scales buffer has n_layers floats followed by HcSoftShieldTapDesc (48 bytes = 12 floats). */
        std::vector<float>   scales((size_t)(n_layers + 16), 0.0f);
        std::vector<uint8_t> tap_storage((size_t)(16 * E * 2), 0);
        int64_t              tap_rt[rad::arch::HC_SOFTSHIELD_TAP_RT_ELEMS] = {};
        rad::arch::HcSoftShieldTapDesc desc{};
        desc.magic         = rad::arch::HC_SOFTSHIELD_TAP_MAGIC;
        desc.layer_idx     = 3; /* last layer */
        desc.max_rows      = 16;
        desc.d_model       = (int32_t)E;
        desc.n_embd        = E;
        desc.max_row_bytes = E * 2;
        desc.tap_dev       = tap_storage.data();
        desc.rt            = tap_rt;
        std::memcpy(scales.data() + n_layers, &desc, sizeof(desc));

        std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
        std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
        std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
        std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
        RadControlVector cv{};
        cv.n_layers = n_layers; cv.n_embd = E;
        cv.scales = scales.data();
        cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
        cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
        cv.cast_router_layer = 1; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
        cv.cast_max_slots = (int64_t)((uint64_t)max_slots | kCastSoftShieldBit);
        cv.cast_first = 1; cv.cast_last = 2; /* CAST add stops at L2; ONLY SoftShield tap is on L3 */
        cv.cast_min_margin = 0.05f; cv.cast_flags = kCastFlagEnabled;

        reg_all_ktqi(m, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 2048, 262144);
        ctx.cvec = &cv;
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(qwen35_ktq::g_model[0].layers[3].cast_route.has_tap);
        assert(qwen35_ktq::g_model[0].layers[3].steered());
        assert(!qwen35_ktq::g_model[0].fv_on);   /* SoftShield tap on last layer disables FV-A3 */
        assert(!qwen35_ktq::g_model[0].pipe_on); /* TP2 pipelining disabled */
    }

    /* 4. TP2 & TP4 HATS+CAST step/lint & rank-by-rank collective symmetry across T=1, T=2 (arn_at), T=128. */
    for (int is_moe : { 0, 1 }) {
        for (int world : { 2, 4 }) {
            RadModelMeta m = is_moe ? make_qwen35moe_meta() : make_qwen35_meta(4);
            m.n_layers = 4;
            const int64_t E = m.n_embd, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
            std::vector<float>   dirs((size_t)(n_layers * E), 0.125f);
            std::vector<float>   scales = { 0.0f, 1.0f, 0.0f, 0.0f };
            std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
            std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
            std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
            std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
            RadControlVector cv{};
            cv.n_layers = n_layers; cv.n_embd = E;
            cv.dir = dirs.data(); cv.scales = scales.data();
            cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
            cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
            cv.cast_router_layer = 1; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
            cv.cast_max_slots = max_slots; cv.cast_first = 1; cv.cast_last = 2;
            cv.cast_min_margin = 0.05f; cv.cast_flags = kCastFlagEnabled;

            std::string ref_coll_seq[3];
            for (int rnk = 0; rnk < world; ++rnk) {
                reg_all_ktqi(m, !is_moe);
                RadBuilder b{};
                RadBuildCtx ctx = make_ctx(rnk, world, 256, 262144);
                ctx.max_seqs = 2;
                ctx.cvec = &cv;
                const int rc = is_moe ? qwen35moe_ktq::declare(&b, &m, &ctx)
                                      : qwen35_ktq::declare(&b, &m, &ctx);
                V3_WEIGHTS = nullptr; N_V3 = 0;
                assert(rc == RAD_OK);

                auto fn = is_moe ? qwen35moe_ktq::step : qwen35_ktq::step;
                const auto k1   = kit(b, { 1 }, {});
                const auto k2   = kit(b, { 1, 1 }, {});
                const auto k128 = kit(b, {}, { 128 });
                k1->b.control_vector = k2->b.control_vector = k128->b.control_vector = 1 | 8;
                const auto vp = run_passes(b, fn, { k1.get(), k2.get(), k128.get() }, rnk, world);
                assert(steps_ok(vp) && report_lint(lint_step(b, view(vp))) == 0);
                for (int pi = 0; pi < 3; ++pi) {
                    assert(count_issued_op(b, *vp[(size_t)pi], "hc_project") == 1);
                    assert(count_issued_op(b, *vp[(size_t)pi], "hc_cast_route") == 1);
                    assert(count_issued_op(b, *vp[(size_t)pi], "hc_cast_add") == 2);
                    std::string seq;
                    const auto& iss = vp[(size_t)pi]->issues;
                    for (size_t i = 0; i < iss.size(); ++i) {
                        const RecOp* o = b.op_of(iss[i].op);
                        if (!o) continue;
                        if (o->op == "all_reduce" || o->op == "ar_rmsnorm" || o->op == "all_gather") {
                            seq += o->op + "(" + std::to_string(iss[i].n) + "," + param_str(*o, "dtype") + "),";
                        }
                        if (o->op == "hc_project" || o->op == "hc_cast_route" || o->op == "hc_cast_add") {
                            assert(i > 0);
                            const RecOp* prev = b.op_of(iss[i - 1].op);
                            assert(prev && (prev->op == "add" || prev->op == "hc_cast_route" ||
                                            prev->op == "hc_project"));
                        }
                    }
                    if (rnk == 0) ref_coll_seq[pi] = seq;
                    else          assert(seq == ref_coll_seq[pi]);
                }
            }
        }
    }

    /* 5. Hero422/qwen3.8-27b-exl3-v3-rad profile (non-vacuous): 3.50 bpw (m=56), legacy "exl3"
     * quant claim, legacy "exl3i" scheme, and legacy "exl3.act.*" metadata (using local weight copy
     * so global V3_ALL is never mutated). */
    {
        MetaKV mk_base(make_qwen35_meta(4));
        reg_all_ktqi(*mk_base.meta(), true);
        std::vector<V3Weight> v3_legacy = V3_ALL;
        V3_WEIGHTS = nullptr; N_V3 = 0;
        for (auto& w : v3_legacy) {
            if (std::strcmp(w.name, "output.weight") != 0) w.m = 56; /* 3.50 bpw */
            else w.r16 = 1;
            w.legacy = 1; /* KTQI_LEGACY_SCHEME ("exl3i") */
        }
        /* Sanity-check encoding actually uses legacy "exl3i" scheme. */
        {
            RadEncoding probe_enc{};
            assert(ktqi_encoding_make(56, KTQI_CB_MAD, 0, 5120, 5120, &probe_enc) == RAD_OK);
            rad_enc_copy_str(probe_enc.scheme, KTQI_LEGACY_SCHEME);
            assert(ktqi_encoding_is_legacy(&probe_enc) && ktqi_encoding_is(&probe_enc));
        }
        auto run_legacy_act = [&](const char* ktq_act, const char* exl3_act,
                                  const char* want_act, bool want_aq) {
            MetaKV mk(make_qwen35_meta(4));
            mk.m.quant = "exl3";
            if (ktq_act)  mk.set("ktq.act.*", ktq_act);
            if (exl3_act) mk.set("exl3.act.*", exl3_act);
            V3_WEIGHTS = v3_legacy.data(); N_V3 = (int)v3_legacy.size();
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(0, 1, 256, 262144);
            ctx.max_seqs = 2;
            assert(qwen35_ktq::declare(&b, mk.meta(), &ctx) == RAD_OK);
            V3_WEIGHTS = nullptr; N_V3 = 0;
            int n_350 = 0, n_want_act = 0;
            for (const auto& o : b.ops) {
                if (o.op == KTQI_OP_NT) {
                    if (param_str(o, "rate") == "3.5") {
                        ++n_350;
                        if (param_str(o, "act") == want_act) ++n_want_act;
                    }
                }
            }
            assert(n_350 > 0 && n_want_act == n_350);
            const int n_aq = count_op(b, KTQI_OP_ACTQ);
            assert(want_aq ? (n_aq > 0) : (n_aq == 0));
            const auto k = kit(b, { 1 }, { 16 });
            const auto v = run_passes(b, qwen35_ktq::step, { k.get() });
            assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
        };
        /* Only exl3.act.*="a8g128" -> drives AQ and act="a8g128" (non-vacuous). */
        run_legacy_act(nullptr, "a8g128", "a8g128", true);
        /* Neither key -> falls back to act="f16" and 0 AQ ops. */
        run_legacy_act(nullptr, nullptr, "f16", false);
        /* Canonical ktq.act.*="f16" overrides conflicting exl3.act.*="a8g128". */
        run_legacy_act("f16", "a8g128", "f16", false);
    }

    /* 6. TP2 dense VLM + unsharded embed_ktqi at T=1024 (step_pipelined): must NOT issue
     * m.embed.op_ar (which is declared for media scatter only) on text-only prefill, or it would
     * double embeddings (x + x = 2 * x). */
    {
        MetaKV mk(make_qwen35_meta(4));
        mk.set("rope_parameters.mrope_section", "11 11 10").set("rope_parameters.mrope_interleaved", "1")
          .set("vision_config.depth", "2").set("vision_config.hidden_size", "1152").set("vision_config.num_heads", "16")
          .set("vision_config.intermediate_size", "4304").set("vision_config.patch_size", "16")
          .set("vision_config.temporal_patch_size", "2").set("vision_config.in_channels", "3")
          .set("vision_config.spatial_merge_size", "2").set("vision_config.out_hidden_size", "5120")
          .set("vision_config.num_position_embeddings", "2304").set("vision_config.deepstack_visual_indexes", "")
          .set("vision_config.hidden_act", "gelu_pytorch_tanh")
          .set("ktq.act.*", "a8g128");
        reg_all_ktqi(*mk.meta(), true);
        std::vector<V3Weight> v3_vlm = V3_ALL;
        v3_vlm.push_back({ "token_embd.weight", 64, KTQI_CB_MAD, 0, mk.meta()->n_vocab, mk.meta()->n_embd, 0, 0, 0, 0 });
        V3_WEIGHTS = v3_vlm.data(); N_V3 = (int)v3_vlm.size();
        RadBuilder bv{};
        bv.encs = { { "v.", rad_enc_plain(RAD_BF16) } };
        RadBuildCtx ctxv = make_ctx(0, 2, 2048, 262144);
        ctxv.max_enc_patches = 1024;
        assert(qwen35_ktq::declare(&bv, mk.meta(), &ctxv) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(qwen35_ktq::g_model[0].media);
        assert(qwen35_ktq::g_model[0].pipe_on);
        assert(qwen35_ktq::g_model[0].embed.op_ar != 0); /* media declared op_ar for scatter */
        assert(qwen35_ktq::g_model[0].embed.tok_m == 64);

        const auto k1024 = kit(bv, {}, { 1024 });
        const auto v1024 = run_passes(bv, qwen35_ktq::step, { k1024.get() }, 0, 2);
        assert(steps_ok(v1024) && report_lint(lint_step(bv, view(v1024))) == 0);
        assert(!v1024[0]->joins.empty()); /* ran step_pipelined */
        /* Verify 0 all_reduce issued between embed_ktqi and the first layer op. */
        bool saw_embed = false;
        int ar_before_trunk = 0;
        for (const auto& is : v1024[0]->issues) {
            const RecOp* o = bv.op_of(is.op);
            if (!o) continue;
            if (o->op == "embed_ktqi") { saw_embed = true; continue; }
            if (!saw_embed) continue;
            if (o->op == "all_reduce") ++ar_before_trunk;
            if (o->op == KTQI_OP_ACTQ || o->op == "rmsnorm" || o->op == KTQI_OP_NT) break;
        }
        assert(saw_embed && ar_before_trunk == 0);
    }
    printf("  -> OK (HATS+CAST A+B, router-only, tap order, SoftShield, TP2/TP4 symmetry, VLM embed_ktqi pipe, non-vacuous legacy exl3/exl3i 3.50 bpw)\n");
}

void test_host_tables_i8_per_row_and_hpack() {
    printf("[TEST] Issue #326 host tables (i8 per-row block=1x* and ktq_hpack) on TP1 & TP2...\n");
    auto n_op = [](const RadBuilder& b, const char* op) {
        int c = 0;
        for (const auto& o : b.ops) if (o.op == op) ++c;
        return c;
    };
    RadModelMeta m = make_qwen35_meta(4);
    m.n_layers = 4;

    /* 1. affine i8 per-row (block=1x*, block[1]==0) -> embed_lookup_planes + host copy, no AR */
    for (int world : { 1, 2 }) {
        reg_all_ktqi(m);
        RadBuilder b{};
        b.encs.push_back({ "token_embd.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 0) });
        RadBuildCtx ctx = make_ctx(0, world, 128, 262144);
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(n_op(b, "embed_lookup_planes") == 1);
        assert(n_op(b, "embed_lookup") == 0);
        const auto k = kit(b, { 1 }, {});
        const auto v = run_passes(b, qwen35_ktq::step, { k.get() }, 0, world);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
    }

    /* 2. ktq_hpack -> embed_lookup_packed + host copy, no AR */
    RadEncoding hp{};
    assert(ktq_hpack_encoding_make(m.n_vocab, m.n_embd, KTQ_HPACK_I8, RAD_BF16, 0,
                                   m.n_vocab * m.n_embd, &hp) == RAD_OK);
    for (int world : { 1, 2 }) {
        reg_all_ktqi(m);
        RadBuilder b{};
        b.encs.push_back({ "token_embd.weight", hp });
        RadBuildCtx ctx = make_ctx(0, world, 128, 262144);
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        V3_WEIGHTS = nullptr; N_V3 = 0;
        assert(n_op(b, "embed_lookup_packed") == 1);
        assert(n_op(b, "embed_lookup") == 0);
        const auto k = kit(b, { 1 }, {});
        const auto v = run_passes(b, qwen35_ktq::step, { k.get() }, 0, world);
        assert(steps_ok(v) && report_lint(lint_step(b, view(v))) == 0);
    }
    printf("  -> OK\n");
}

/* Per-tensor stock int8 records (ktq_dense_op.h KtqI8In; w375): a 4-layer trunk of ktqi a8g128 weights where layer 0's
 * GDN input group (ssm_qkv / ssm_z), its ssm_out and ffn_gate_up, and layer 3's attention input group (qg / k / v), its
 * attn_output and ffn_down are radiance's rotated int8 (i8a8h). Declared: each int8 group's one had_quant_act_i8g over
 * the group's bf16 input (6 groups), one gemm_nt_q at i8a8h a weight (9) reading that pair, the codes and scale views at
 * the rank's extents (row parts kept), no AQ plane for those groups; the other weights keep ktqi_dense and their sites.
 * Steps of 1, 16 and 1024 rows issue every pair before its readers, lint clean; TP2 the same. Refused by name: a group
 * mixing int8 with ktqi, an int8 head. */
void test_int8_records() {
    printf("[TEST] Checking per-tensor int8 records: one quantiser a group, gemm_nt_q at i8a8h, TP2, refusals...\n");
    static std::vector<V3Weight> v3;
    static std::vector<std::string> names, keys_s;
    static std::vector<const char*> keys, vals;
    v3.clear(); names.clear(); keys_s.clear(); keys.clear(); vals.clear();
    names.reserve(64);
    struct Sh { const char* fmt; int64_t rows, cols; int stacked; };
    const Sh gdn[] = { { "blk.%d.ssm_qkv.weight", 10240, 5120, 0 }, { "blk.%d.ssm_z.weight", 6144, 5120, 0 },
                       { "blk.%d.ssm_out.weight", 5120, 6144, 0 } };
    const Sh att[] = { { "blk.%d.attn_qg.weight", 12288, 5120, 0 }, { "blk.%d.attn_k.weight", 1024, 5120, 0 },
                       { "blk.%d.attn_v.weight", 1024, 5120, 0 }, { "blk.%d.attn_output.weight", 5120, 6144, 0 } };
    const Sh mlp[] = { { "blk.%d.ffn_gate_up.weight", 34816, 5120, 1 }, { "blk.%d.ffn_down.weight", 5120, 17408, 0 } };
    const char* int8[] = { "blk.0.ssm_qkv.weight", "blk.0.ssm_z.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate_up.weight",
                           "blk.3.attn_qg.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_output.weight",
                           "blk.3.ffn_down.weight" };
    std::vector<std::pair<const Sh*, int>> all;
    for (int l = 0; l < 4; ++l) {
        if (l == 3) for (const Sh& x : att) all.push_back({ &x, l });
        else for (const Sh& x : gdn) all.push_back({ &x, l });
        for (const Sh& x : mlp) all.push_back({ &x, l });
    }
    for (auto& e : all) {
        char nm[96];
        std::snprintf(nm, sizeof nm, e.first->fmt, e.second);
        names.push_back(nm);
        keys_s.push_back(std::string("ktq.act.") + nm);
    }
    for (size_t i = 0; i < all.size(); ++i) {
        const Sh& x = *all[i].first;
        int is8 = 0;
        for (const char* n : int8) is8 |= names[i] == n;
        v3.push_back({ names[i].c_str(), 64, KTQI_CB_MAD, x.stacked, x.rows, x.cols, 0, 0, is8 });
        keys.push_back(keys_s[i].c_str());
        vals.push_back("a8g128");
    }
    V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
    RadModelMeta m = make_qwen35_meta(4);
    m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();
    auto pint = [](const RecOp& op, const char* k, long long dflt) {
        for (const auto& p : op.p) if (p.key == k) return (long long)p.ival;
        return dflt;
    };
    auto pstr = [](const RecOp& op, const char* k) {
        for (const auto& p : op.p) if (p.key == k) return p.sval;
        return std::string();
    };
    auto buf_name = [](const RadBuilder& b, rad_buf h) { return h && h <= b.bufs.size() ? b.bufs[h - 1].name : std::string(); };
    for (int world : { 1, 2 }) {
        RadBuildCtx ctx = make_ctx(0, world, 4096, 262144);
        RadBuilder b{};
        assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
        int n_q = 0, n_gq = 0, n_ktqi = 0;
        for (const auto& op : b.ops) {
            if (op.op == "had_quant_act_i8g") {
                ++n_q;
                assert(pint(op, "group", 0) == 128 && op.reads.size() == 1 && op.writes.size() == 2);
                const std::string x = buf_name(b, op.reads[0]);
                const long long n = pint(op, "n", 0);
                assert((x == "h" && n == 5120) || (x == "attn_out" && n == 6144 / world) || (x == "gdn_o" && n == 6144 / world) ||
                       (x == "ffn" && n == 17408 / world));
            } else if (op.op == "gemm_nt_q") {
                ++n_gq;
                assert(pstr(op, "dtype") == "i8a8h" && pint(op, "group", 0) == 128 && op.w.size() == 2 && op.reads.size() == 2);
                const auto& wc = b.weights[op.w[0] - 1];
                const auto& ws = b.weights[op.w[1] - 1];
                bool listed = false;
                for (const char* n : int8) listed |= wc.name == n;
                assert(listed && wc.d.dtype == RAD_I8 && wc.d.planes && !std::strcmp(wc.d.planes, "codes"));
                assert(ws.d.dtype == RAD_BF16 && ws.d.planes && !std::strcmp(ws.d.planes, "scale") &&
                       ws.name == wc.name.substr(0, wc.name.size() - 7) + ".scale" &&
                       ws.d.shape[0] == wc.d.shape[0] && ws.d.shape[1] * 128 == wc.d.shape[1] &&
                       ws.d.shard == wc.d.shard && ws.d.n_row_parts == wc.d.n_row_parts);
                assert(pint(op, "N", 0) == wc.d.shape[0] && pint(op, "K", 0) == wc.d.shape[1]);
                if (wc.name == "blk.0.ssm_qkv.weight")
                    assert(wc.d.shard == RAD_SHARD_ROW && wc.d.n_row_parts == 3 && wc.d.shape[0] == 10240 / world &&
                           wc.d.row_parts[2] == 6144 / world);
                if (wc.name == "blk.0.ffn_gate_up.weight")
                    assert(wc.d.n_row_parts == 2 && wc.d.row_parts[0] == 17408 / world && wc.d.shape[0] == 34816 / world);
                if (wc.name == "blk.3.ffn_down.weight")
                    assert(wc.d.shard == RAD_SHARD_COL && wc.d.shape[1] == 17408 / world && ws.d.shape[1] == 136 / world);
                /* its input is the pair one had_quant_act_i8g writes */
                int writers = 0;
                for (const auto& q : b.ops)
                    if (q.op == "had_quant_act_i8g" && q.writes[0] == op.reads[0] && q.writes[1] == op.reads[1]) ++writers;
                assert(writers == 1);
            } else if (op.op == qwen35_ktq::kKtqiDenseOp) {
                ++n_ktqi;
                const std::string w = b.weights[op.w[0] - 1].name;
                for (const char* n : int8) assert(w != std::string(n) + ".record");
            }
        }
        assert(n_q == 6 && n_gq == 9 && n_ktqi == 21 - 9);   /* the 12 other trunk weights; the head is bf16 here */
        for (int64_t T : { (int64_t)1, (int64_t)16, (int64_t)1024 }) {
            static std::vector<int32_t> toks;
            toks.assign((size_t)T, 0);
            static int32_t out1[1] = { 0 };
            static int32_t cu[3];
            cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
            RadCtx c{};
            c.rank = 0;
            c.world = world;
            RadBatch batch{};
            batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
            batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
            qwen35_ktq::step(&c, &batch);
            int iq = 0, ig = 0;
            std::vector<rad_buf> written;
            for (const auto& is : c.issues) {
                const auto* d = b.op_of(is.op);
                if (!d) continue;
                if (d->op == "had_quant_act_i8g") { ++iq; written.push_back(d->writes[0]); }
                if (d->op == "gemm_nt_q") {
                    ++ig;
                    assert(std::find(written.begin(), written.end(), d->reads[0]) != written.end());   /* pair first */
                }
            }
            assert(iq == 6 && ig == 9);
            assert(report_lint(lint_step(b, { &c })) == 0);
        }
    }
    printf("  -> OK (6 int8 groups: one had_quant_act_i8g each, 9 gemm_nt_q i8a8h over its pair, views at the rank's "
           "extents; 1 / 16 / 1024 rows at TP1 and TP2, lint clean)\n");
    {   /* the engine's arena probe declares at several step sizes on parallel threads (shape_probe): the int8 views' names come
         * from one shared pool (ktq_name), which must hold under that. Every thread declares the same container 8 times. */
        std::atomic<int> bad{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 6; ++t)
            th.emplace_back([&, t] {
                for (int k = 0; k < 8; ++k) {
                    RadBuildCtx ctx = make_ctx(0, 1 + (k & 1), 256 << (t % 3), 262144);
                    ctx.shape_probe = 1;
                    RadBuilder b{};
                    if (qwen35_ktq::declare(&b, &m, &ctx) != RAD_OK) { ++bad; continue; }
                    int gq = 0;
                    for (const auto& op : b.ops) gq += op.op == "gemm_nt_q";
                    if (gq != 9) ++bad;
                }
            });
        for (auto& x : th) x.join();
        assert(bad == 0);
    }
    printf("  -> OK (6 threads x 8 parallel shape-probe declares of the int8 container)\n");
    {   /* layer 0 with the fused a | b (ssm_ab) int8 too: the layer fuses, ab joins the qkv / z pair (one quantiser), whole on
         * every rank at TP2 */
        static std::vector<V3Weight> va;
        va = v3;
        va.push_back({ "blk.0.ssm_ab.weight", 64, KTQI_CB_MAD, 0, 128, 5120, 0, 0, 1 });
        V3_WEIGHTS = va.data(); N_V3 = (int)va.size();
        for (int world : { 1, 2 }) {
            RadBuildCtx ctx = make_ctx(0, world, 4096, 262144);
            RadBuilder b{};
            assert(qwen35_ktq::declare(&b, &m, &ctx) == RAD_OK);
            int n_q = 0, n_gq = 0, n_ab = 0;
            rad_buf ab_q8 = 0, qkv_q8 = 0;
            for (const auto& op : b.ops) {
                n_q += op.op == "had_quant_act_i8g";
                if (op.op != "gemm_nt_q") continue;
                ++n_gq;
                const auto& wc = b.weights[op.w[0] - 1];
                if (wc.name == "blk.0.ssm_ab.weight") {
                    ++n_ab; ab_q8 = op.reads[0];
                    assert(wc.d.shard == RAD_SHARD_NONE && wc.d.shape[0] == 128 && pint(op, "N", 0) == 128);
                }
                if (wc.name == "blk.0.ssm_qkv.weight") qkv_q8 = op.reads[0];
            }
            assert(n_q == 6 && n_gq == 10 && n_ab == 1 && ab_q8 && ab_q8 == qkv_q8);
            for (int64_t T : { (int64_t)1, (int64_t)1024 }) {
                static std::vector<int32_t> toks;
                toks.assign((size_t)T, 0);
                static int32_t out1[1] = { 0 };
                static int32_t cu[3];
                cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
                RadCtx c{};
                c.rank = 0;
                c.world = world;
                RadBatch batch{};
                batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
                batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
                qwen35_ktq::step(&c, &batch);
                assert(report_lint(lint_step(b, { &c })) == 0);
            }
        }
        V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
        printf("  -> OK (an int8 ssm_ab: the layer fuses, ab reads the qkv / z pair; whole at TP2; lint clean)\n");
    }
    {   /* a group mixing int8 with ktqi: refused by name */
        for (auto& w : v3) if (!std::strcmp(w.name, "blk.0.ssm_z.weight")) w.i8 = 0;
        RadBuildCtx ctx = make_ctx(0, 1, 4096, 262144);
        RadBuilder b{};
        int st = 0;
        std::string err;
        {
            AbStderr ce;
            st = qwen35_ktq::declare(&b, &m, &ctx);
            err = ce.text();
        }
        for (auto& w : v3) if (!std::strcmp(w.name, "blk.0.ssm_z.weight")) w.i8 = 1;
        assert(st == RAD_E_FORMAT && err.find("int8 as a whole") != std::string::npos &&
               err.find("blk.0.ssm_qkv.weight") != std::string::npos);
    }
    {   /* an int8 head: refused by name */
        static std::vector<V3Weight> vh;
        vh = v3;
        vh.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, 248320, 5120, 0, 0, 1 });
        V3_WEIGHTS = vh.data(); N_V3 = (int)vh.size();
        RadBuildCtx ctx = make_ctx(0, 1, 4096, 262144);
        RadBuilder b{};
        int st = 0;
        std::string err;
        {
            AbStderr ce;
            st = qwen35_ktq::declare(&b, &m, &ctx);
            err = ce.text();
        }
        assert(st == RAD_E_FORMAT && err.find("'output.weight' is an int8 weight") != std::string::npos);
    }
    printf("  -> OK (refused by name: ssm_qkv int8 beside a ktqi ssm_z, an int8 head)\n");
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

int main() {
    qwen35_ktq::fv_test_off() = true;   /* the tests below count the step's issues with every row through
                                                  * the last layer; test_fv has FV-A3 on */
    test_64_layers_declare_and_blocks();
    test_step_execution_and_ordering();
    test_act_modes();
    test_ktqi();
    test_aq();
    test_kernel_opts();
    test_fuse();
    test_ab();
    test_int8_records();
    test_tp();
    test_moe_ktqi();
    test_moe_ktqi_tp2();
    test_moe_ktqi_width_shard_and_ep_fallbacks();
    test_moe_mtp();
    test_moe_media();
    test_mtp_dense_declare();
    test_mtp_dense_step();
    test_mtp_dense_refusals();
    test_media_and_dflash2();
    test_two_engines_in_one_process();
    test_moe_dflash2_tp4();
    test_moe_dflash1();
    test_parity_state_cvec_tree_prefetch();
    test_shape_probe_preserves_live_slot();
    test_tp2_n_ff_shared_all();
    test_mtp_draft_coupling();
    test_m6_hardening_and_perf();
    test_mainline_sync_and_p0_fixes();
    test_omni_hats_cast_and_legacy_exl3_350bpw();
    test_host_tables_i8_per_row_and_hpack();
    qwen35_ktq::fv_test_off() = false;
    test_fv();
    printf("ALL TESTS PASSED.\n");
    return 0;
}
