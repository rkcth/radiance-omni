// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// Modified by Radiance Omni: added Omni HATS/CAST v3+ dense & MoE steering test coverage.
/* gemma4_ktq_test.cpp -- the declared graph of the gemma4_ktq architecture plugin, with the fakes of
 * tests/arch_fakes.h (no GPU, no model file): a KTQ container's trunk linears become ktqi_dense ops,
 * the residual junctions write the bf16 norm row they read, at tensor parallelism 2 and 4 each rank declares its
 * share (a KV head shared by some ranks replicates its head's row span), a step
 * issues them, and two engines in one process keep
 * their own g_model slots. Geometries: Gemma 4 31B and 12B cut to twelve layers, and E4B whole (KV-shared layers,
 * per-layer embeddings); and 26B-A4B whole (the routed branch: KTQ experts beside the dense arm, junctions, prefetch).
 */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG   /* the checks below are assert()s: keep them in a Release build */

#include "arch_fakes.h"
#include "ktqi_encoding.h"

/* The container: these weights answer ktqi encodings, every other weight the fakes' (plain bf16). */
struct V3Weight { std::string name; int m, cb, stacked; int64_t rows, cols; int r16 = 0; int i8 = 0; };
static std::vector<V3Weight> g_v3;

/* A vocabulary table's form, answered for token_embd.weight (g_tok) and for the E-series' ple_token_embd.weight
 * (g_ple): 0 the fakes' bf16; B > 0 tq, B-bit codes with a bf16 scale per 128 columns and a 2^B table under fwht128
 * (a B past 8 is a u9 plane, which embed_tq does not take); -m a ktqi trellis at rate m over [rows, cols], stacked
 * when asked. */
static int     g_tok = 0, g_tok_stacked = 0, g_ple = 0;
static int64_t g_tok_rows = 262144, g_tok_cols = 5376, g_ple_rows = 262144, g_ple_cols = 42 * 256;
static int table_encoding(int form, int stacked, int64_t rows, int64_t cols, RadEncoding* out) {
    if (form < 0) return ktqi_encoding_make(-form, KTQI_CB_MAD, stacked, rows, cols, out);
    char dt[8];
    std::snprintf(dt, sizeof dt, "u%d", form);
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, "affine");
    rad_enc_copy_str(out->transform, "fwht128");
    rad_enc_add_plane(out, "codes", rad_dtype_parse(dt), 1, 1);
    rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
    rad_enc_add_table(out, "table", RAD_F32, 1, (int64_t)1 << (form <= 8 ? form : 8));
    return RAD_OK;
}
static int tok_encoding(RadEncoding* out) { return table_encoding(g_tok, g_tok_stacked, g_tok_rows, g_tok_cols, out); }

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out, int64_t* shape, uint32_t* rank) {
    if (source && g_tok && !std::strcmp(source, "token_embd.weight")) return tok_encoding(out);
    if (source && g_ple && !std::strcmp(source, "ple_token_embd.weight"))
        return table_encoding(g_ple, 0, g_ple_rows, g_ple_cols, out);
    for (const auto& w : g_v3)
        if (source && w.name == source) {
            if (shape) { shape[0] = w.rows; shape[1] = w.cols; }
            if (rank) *rank = 2;
            if (w.i8) {
                rad_enc_clear(out);
                rad_enc_copy_str(out->scheme, "affine");
                rad_enc_copy_str(out->transform, "fwht128");
                rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
                rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
                return RAD_OK;
            }
            return w.r16 ? ktqi_encoding_make_r16(w.m, w.cb, w.stacked, w.rows, w.cols, out)
                         : ktqi_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
        }
    return rad_weight_encoding(b, source, out, shape, rank);
}
#define rad_weight_encoding test_weight_encoding
#include "../gemma4_ktq.cpp"
#undef rad_weight_encoding

#include <cassert>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

/* Gemma 4 31B's text geometry cut to twelve layers: global layers at (l + 1) % 6 == 0 (5 and 11), ten sliding. */
const char* k_keys[] = {
    "sliding_window", "global_head_dim", "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v",
};
const char* k_vals[] = { "1024", "512", "4", "10000", "1000000", "0.25", "0", "30", "6", "1" };

constexpr int64_t kEmbd = 5376, kFf = 21504, kHeads = 32, kKvS = 16, kKvG = 4, kHdS = 256, kHdG = 512;

/* A model's text geometry: Gemma 4 31B (the constants above) and Gemma 4 12B, whose global layers have one KV head. */
struct Geo { int64_t embd, ff, heads, kv_s, hd_s, hd_g; };
constexpr Geo k31{ kEmbd, kFf, kHeads, kKvS, kHdS, kHdG };
constexpr Geo k12{ 3840, 15360, 16, 8, 256, 512 };

RadModelMeta make_meta(const std::vector<const char*>& keys, const std::vector<const char*>& vals,
                       const Geo& geo = k31) {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-ktq";
    m.quant       = "ktq";
    m.n_layers    = 12;
    m.n_embd      = geo.embd;
    m.n_head      = geo.heads;
    m.n_head_kv   = geo.kv_s;
    m.head_dim    = geo.hd_s;
    m.n_ff        = geo.ff;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)keys.size();
    m.kv_key      = keys.data();
    m.kv_val      = vals.data();
    return m;
}

RadModelMeta base_meta() {
    static std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    static std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    return make_meta(keys, vals);
}

/* The trunk's container weights for layers [l0, l1): attn_q / attn_k / attn_v (none on a global layer) / attn_o,
 * the stacked ffn_gate_up and ffn_down, each at the rate m (16 K, ktqi_encoding.h) and codebook mad. */
void fill_container(int l0, int l1, int m, int64_t kv_g = kKvG, const Geo& geo = k31) {
    g_v3.clear();
    for (int l = l0; l < l1; ++l) {
        const bool global = (l + 1) % 6 == 0;
        const int64_t qd = geo.heads * (global ? geo.hd_g : geo.hd_s);
        const int64_t kvd = global ? kv_g * geo.hd_g : geo.kv_s * geo.hd_s;
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, KTQI_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, geo.embd);
        add("attn_k", 0, kvd, geo.embd);
        if (!global) add("attn_v", 0, kvd, geo.embd);
        add("attn_o", 0, geo.embd, qd);
        add("ffn_gate_up", 1, 2 * geo.ff, geo.embd);
        add("ffn_down", 0, geo.embd, geo.ff);
    }
}

int count_prefix(const RadBuilder& b, const char* prefix) {
    int n = 0;
    for (const auto& op : b.ops)
        if (op.op.rfind(prefix, 0) == 0) ++n;
    return n;
}

std::string param_s(const RecOp& op, const char* key) {
    for (const auto& p : op.p)
        if (p.key == key) return p.sval;
    return "";
}

void test_container_declares_ktqi_ops() {
    printf("[TEST] every trunk linear of a KTQ container is a ktqi_dense op, fed by the junctions...\n");
    fill_container(0, 12, 40);   /* K2.5 */
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);

    /* 10 sliding x 6 (q, k, v, o, gate_up, down) + 2 global x 5 (no v) */
    assert(count_op(b, "ktqi_dense") == 70);
    assert(count_op(b, "gemm_nt") == 0);
    assert(count_op(b, "ktq_dense") == 0);
    /* nothing quantises an activation for a ktq linear: they read bf16. KTQ layer 0 skips the
     * entry junction (no prior residual; folds rmsnorm directly), leaving attention -> feed-forward
     * in 12 layers, feed-forward -> attention in 11, and j_last fusing layer 11 tail + op_final
     * (24 non-grouped rmsnorm_quant_i8 junctions total). */
    assert(count_prefix(b, "quant_act") == 0);
    assert(count_op(b, "rmsnorm_quant_i8") == 24);
    assert(count_op(b, "rmsnorm_quant_i8g") == 0);
    assert(count_prefix(b, "ar_rmsnorm_quant") == 0);
    assert(count_prefix(b, "gelu_mul_quant") == 0);
    assert(count_op(b, "gelu_mul") == 12);
    assert(count_op(b, "logits_gemm") == 1);   /* the head stays stock */

    std::set<std::string> seen;
    for (const auto& op : b.ops) {
        if (op.op != "ktqi_dense") continue;
        assert(param_s(op, "act") == "f16");   /* no ktq.act.* key: f16 */
        for (const auto& p : op.p) assert(p.key != "aq_planes" || p.ival == 0);
        const auto& rec = b.weights[op.w[0] - 1];
        seen.insert(rec.name);
        const V3Weight* w = nullptr;
        for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
        assert(w);
        long long N = 0, K = 0;
        for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
        assert(N == w->rows && K == w->cols && N % 128 == 0 && K % 128 == 0);
        assert(op.w.size() == (size_t)(w->stacked ? 4 : 3));
        char want[16];
        assert(param_s(op, "rate") == ktqi_rate_str(w->m, want));
        assert(param_s(op, "codebook") == "mad");
    }
    assert(seen.size() == 70);
    printf("  -> OK (70 ktqi_dense ops, record planes of the 70 container weights)\n");
}

/* Tensor parallelism 2 and 4 over a KTQ container: every trunk linear is still one ktqi_dense op a rank,
 * declared at this rank's extents (ktq_dense_op.h: the loader cuts each plane). q, k, v and the stacked ffn_gate_up
 * split their rows, attn_o and ffn_down their columns. A row split cuts the record by 16-row groups and svh with it
 * (gate_up's record and svh with their two parts) and reads suh whole; a column split cuts the record's K and suh and
 * reads svh whole. */
void test_tp_two_and_four_declare_each_rank_s_share() {
    printf("[TEST] at tensor parallelism 2 and 4 each rank declares its share of every ktqi weight...\n");
    fill_container(0, 12, 40);
    for (int world : { 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = base_meta();
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "ktqi_dense") == 70);
            int n_row = 0, n_col = 0;
            for (const auto& op : b.ops) {
                if (op.op != "ktqi_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) {
                    if (p.key == "N") N = p.ival;
                    if (p.key == "K") K = p.ival;
                }
                const bool by_cols = rec.d.shard == RAD_SHARD_COL;
                assert(by_cols || rec.d.shard == RAD_SHARD_ROW);
                const bool o_or_down = w->name.find(".attn_o.") != std::string::npos ||
                                       w->name.find(".ffn_down.") != std::string::npos;
                assert(by_cols == o_or_down);
                assert(by_cols ? (N == w->rows && K * world == w->cols) : (N * world == w->rows && K == w->cols));
                assert(rec.d.shape[0] == N / 16 && rec.d.shape[1] == ktqi_row_words(K, w->m));
                assert(rec.d.n_row_parts == (w->stacked ? 2 : 0));
                if (w->stacked) assert(rec.d.row_parts[0] == kFf / world / 16);
                const auto& suh = b.weights[op.w[1] - 1];
                const auto& svh = b.weights[op.w[2] - 1];
                assert(svh.d.shard == (by_cols ? RAD_SHARD_NONE : RAD_SHARD_ROW));
                assert(suh.d.shard == (by_cols ? RAD_SHARD_COL : RAD_SHARD_NONE));
                if (w->stacked) assert(svh.d.n_row_parts == 2 && svh.d.row_parts[0] == kFf / world);
                if (by_cols) ++n_col; else ++n_row;
            }
            /* 12 layers: o and down by columns (24); q, k, v (no v on the 2 global layers) and gate_up by rows (46) */
            assert(n_col == 24 && n_row == 46);
        }
    }
    printf("  -> OK (TP2 and TP4, first and last rank: 70 ktqi_dense ops, 46 row shares, 24 column shares)\n");
}

/* A KV head shared by some ranks (two global KV heads at four ranks) gives each rank pair
 * the replicated row span of one KV head via decl_ktq_weight_span, and an even share at
 * two ranks declares cleanly too. */
void test_a_kv_head_shared_by_some_ranks_is_refused() {
    printf("[TEST] a KV head shared by some ranks over ktqi weights replicates its head span at tp 4...\n");
    fill_container(0, 12, 40, 2);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "2";   /* num_global_key_value_heads */
    for (int world : { 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadModelMeta meta = make_meta(keys, vals);
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "ktqi_dense") == 70);
            if (world == 4) {
                int spanned_k = 0;
                const int head_idx = rank / 2;   /* ranks 0,1 share head 0; ranks 2,3 share head 1 */
                for (const auto& op : b.ops) {
                    if (op.op != "ktqi_dense") continue;
                    const auto& rec = b.weights[op.w[0] - 1];
                    if (rec.name.find(".attn_k.") == std::string::npos) continue;
                    const auto& svh = b.weights[op.w[2] - 1];
                    if (rec.span_set) {
                        assert(rec.d.shard == RAD_SHARD_ROW);
                        assert(rec.span_lo == head_idx * (k31.hd_g / 16) &&
                               rec.span_hi == (head_idx + 1) * (k31.hd_g / 16));
                        assert(svh.span_set && svh.span_lo == head_idx * k31.hd_g &&
                               svh.span_hi == (head_idx + 1) * k31.hd_g);
                        long long op_N = 0;
                        for (const auto& p : op.p) if (p.key == "N") op_N = p.ival;
                        assert(op_N == k31.hd_g);
                        ++spanned_k;
                    }
                }
                assert(spanned_k == 2);   /* 2 global layers */
            }
            RadBatch batch = decode_batch();
            RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        }
    }
    printf("  -> OK (two and four ranks declare cleanly; TP4 replicates global KV head spans)\n");
}

/* The prefill overlap (two ranks, a step past two slices) issues the junctions as row slices. A KTQ linear reads
 * the bf16 norm row on every row, so each slice writes that row (the junction's out_bf16): without it the KTQ
 * linears of a tensor-parallel prefill read a stale row. The test fails if no slice is issued at all. */
void test_overlap_slices_write_the_bf16_row() {
    printf("[TEST] the tensor-parallel prefill overlap's junction slices write the bf16 row the ktqi linears read...\n");
    fill_container(0, 12, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx(0, 2);
    ctx.max_tok = 4096;   /* past two slices of the overlap */
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    const int64_t T = 2048;
    std::vector<int32_t> pos((size_t)T);
    for (int64_t i = 0; i < T; ++i) pos[(size_t)i] = (int32_t)i;
    const int32_t out[1] = { (int32_t)(T - 1) };
    RadBatch batch{};
    batch.phase = RAD_PHASE_PREFILL; batch.n_tok = T; batch.n_seq = 1; batch.max_q_len = T;
    batch.max_ctx_len = T; batch.positions = pos.data(); batch.n_out = 1; batch.out_ids = out;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 2; c.batch = &batch;
    gemma4_ktq::step(&c, &batch);
    int slices = 0, without = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "rmsnorm_quant_i8" || i.n < 0 || i.n >= T) continue;
        ++slices;
        if (i.opd.size() < 6 || i.opd[5].kind != RAD_OPK_BUF || i.opd[5].handle == 0) ++without;
    }
    printf("  junction slices %d, without the bf16 row %d\n", slices, without);
    assert(slices > 0);
    assert(without == 0);
    printf("  -> OK\n");
}

/* Gemma 4 12B's geometry (hidden 3840, ffn 15360, 16 q heads, 8 sliding KV heads of 256, one global KV head of 512).
 * At one rank every trunk linear is a ktqi_dense op at its container's extents. At two and four ranks each rank
 * holds the one global KV head whole: its k weight serves whole on every rank (no row share), and the other linears
 * split as at 31B. */
void test_the_12b_s_one_global_kv_head_serves_whole_on_every_rank() {
    printf("[TEST] Gemma 4 12B's geometry: ktqi_dense ops at tp 1, the one global KV head whole on every rank...\n");
    fill_container(0, 12, 40, 1, k12);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "1";   /* num_global_key_value_heads */
    for (int world : { 1, 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = make_meta(keys, vals, k12);
            RadBuildCtx ctx = build_ctx(rank, world);
            const int rc = gemma4_ktq::declare(&b, &meta, &ctx);
            printf("  tp %d rank %d: declare rc %d\n", world, rank, rc);
            assert(rc == RAD_OK);
            assert(count_op(b, "ktqi_dense") == 70);
            int whole = 0;
            for (const auto& op : b.ops) {
                if (op.op != "ktqi_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) {
                    if (p.key == "N") N = p.ival;
                    if (p.key == "K") K = p.ival;
                }
                assert(N % 128 == 0 && K % 128 == 0);
                if (rec.d.shard == RAD_SHARD_NONE) {
                    assert(N == w->rows && K == w->cols);
                    if (world > 1) {
                        /* only a global layer's k: 2 of the 12 layers */
                        assert(w->name.find(".attn_k.") != std::string::npos && w->rows == k12.hd_g);
                        ++whole;
                    }
                } else if (rec.d.shard == RAD_SHARD_COL) {
                    assert(N == w->rows && K * world == w->cols);
                } else {
                    assert(rec.d.shard == RAD_SHARD_ROW && N * world == w->rows && K == w->cols);
                }
            }
            assert(whole == (world > 1 ? 2 : 0));
        }
    }
    printf("  -> OK (70 ktqi_dense ops at tp 1, 2 and 4; at tp 2 and 4 the two global k weights whole)\n");
}

void test_act_modes_reach_the_op() {
    printf("[TEST] ktq.act.* keys reach the op as act...\n");
    fill_container(0, 12, 40);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    keys.push_back("ktq.act.blk.0.attn_q.weight");   vals.push_back("a8g128");
    keys.push_back("ktq.act.blk.3.ffn_down.weight"); vals.push_back("a8t");
    RadBuilder b;
    RadModelMeta meta = make_meta(keys, vals);
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    int a8g = 0, a8t = 0, f16 = 0;
    for (const auto& op : b.ops) {
        if (op.op != "ktqi_dense") continue;
        const std::string act = param_s(op, "act");
        const std::string rec = b.weights[op.w[0] - 1].name;
        if (act == "a8g128") { ++a8g; assert(rec == "blk.0.attn_q.weight.record"); }
        else if (act == "a8t") { ++a8t; assert(rec == "blk.3.ffn_down.weight.record"); }
        else ++f16;
    }
    assert(a8g == 1 && a8t == 1 && f16 == 68);

    /* a value that is not a mode refuses the declaration */
    keys.push_back("ktq.act.blk.1.attn_o.weight"); vals.push_back("a7x");
    RadBuilder b2;
    RadModelMeta meta2 = make_meta(keys, vals);
    assert(gemma4_ktq::declare(&b2, &meta2, &ctx) != RAD_OK);
    printf("  -> OK\n");
}

/* One step over every shape: the declared ops are issued, the lint (operand order, buffer liveness) is clean. */
void run_step(const RadBuilder& b, RadBatch batch, int want_ktqi) {
    RadCtx c; c.b = const_cast<RadBuilder*>(&b); c.rank = 0; c.world = 1; c.batch = &batch;
    gemma4_ktq::step(&c, &batch);
    assert(c.step_fail.empty());
    assert(report_lint(lint_step(b, { &c })) == 0);
    int n = 0;
    for (const std::string& o : issued_ops(b, c)) if (o == "ktqi_dense") ++n;
    assert(n == want_ktqi);
}

void test_step_issues_the_ktq_ops() {
    printf("[TEST] a step issues the ktqi_dense ops in the layers' order...\n");
    fill_container(0, 12, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    run_step(b, prefill_batch(), 70);
    run_step(b, decode_batch(), 70);
    /* the junctions are issued, and nothing of the chains they replace: no add into the residual
     * stream and no layer scalar between blocks */
    for (RadBatch batch : { prefill_batch(), decode_batch() }) {
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
        gemma4_ktq::step(&c, &batch);
        int junc = 0, add = 0, scale = 0;
        for (const std::string& o : issued_ops(b, c)) {
            junc  += o == "rmsnorm_quant_i8";
            add   += o == "add";
            scale += o == "scale";
        }
        assert(junc == 24);
        assert(add == 0 && scale == 0);   /* j_last folds the last layer's post-norm, add, scalar, and op_final */
    }
    printf("  -> OK (prefill and decode steps, 24 junctions including j_last)\n");
}

void test_mixed_container() {
    printf("[TEST] a container with ktqi in layer 0 only: the other layers stay plain bf16...\n");
    fill_container(0, 1, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    assert(count_op(b, "ktqi_dense") == 6);
    assert(count_op(b, "gemm_nt") == 64);
    /* a bf16 linear reads neither a pair nor a junction's row: no junction anywhere, every block
     * keeps its own norm, post-norm and add */
    assert(count_prefix(b, "rmsnorm_quant") == 0);
    run_step(b, prefill_batch(), 6);
    printf("  -> OK (6 ktqi_dense, 64 gemm_nt, no junction)\n");
}

/* Two engines in one process (rad_arch_multi_instance): each declare writes its own slot of g_model
 * (RadBuildCtx::slot_base), and each step reads its own, so a second engine neither clobbers the first's
 * state nor serves it. Engine A holds a full KTQ container (70 ktqi ops), engine B a layer-0-only one
 * (6): one shared slot would fail the counts. The fakes' rad_slot honours slot_base (arch_fakes.h); at
 * slot_base zero, every other test, the slot stays the rank. */
void test_two_engines_in_one_process() {
    printf("[TEST] two engines in one process keep their own g_model slots...\n");
    fill_container(0, 12, 40);
    RadBuilder b0;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx0 = build_ctx();                     /* slot 0 */
    assert(gemma4_ktq::declare(&b0, &meta, &ctx0) == RAD_OK);
    assert(count_op(b0, "ktqi_dense") == 70);

    fill_container(0, 1, 40);
    RadBuilder b1;
    RadBuildCtx ctx1 = build_ctx();
    ctx1.slot_base = 1;                                 /* slot 1: the second engine's */
    assert(gemma4_ktq::declare(&b1, &meta, &ctx1) == RAD_OK);
    assert(count_op(b1, "ktqi_dense") == 6);

    for (int round = 0; round < 2; ++round) {           /* twice, in either order */
        RadBatch p0 = prefill_batch(), p1 = prefill_batch();
        RadCtx c0; c0.b = &b0; c0.rank = 0; c0.world = 1; c0.slot_base = 0; c0.batch = &p0;
        RadCtx c1; c1.b = &b1; c1.rank = 0; c1.world = 1; c1.slot_base = 1; c1.batch = &p1;
        gemma4_ktq::step(&c0, &p0);
        gemma4_ktq::step(&c1, &p1);
        assert(c0.step_fail.empty() && c1.step_fail.empty());
        assert(report_lint(lint_step(b0, { &c0 })) == 0);
        assert(report_lint(lint_step(b1, { &c1 })) == 0);
        int n0 = 0, n1 = 0;
        for (const std::string& o : issued_ops(b0, c0)) n0 += o == "ktqi_dense";
        for (const std::string& o : issued_ops(b1, c1)) n1 += o == "ktqi_dense";
        assert(n0 == 70 && n1 == 6);
    }
    printf("  -> OK (70 and 6 ktqi ops a step, from each engine's own slot, twice)\n");
}


/* ---- the token table (G4TokTable) */

/* One parameter's value, integer or float. */
long long param_i(const RecOp& op, const char* key) {
    for (const auto& p : op.p) if (p.key == key) return p.ival;
    return LLONG_MIN;
}
double param_d(const RecOp& op, const char* key) {
    for (const auto& p : op.p) if (p.key == key) return p.dval;
    return -1.0;
}

/* The ops of the trunk's embedding: the gather (embed_tq or embed_ktqi), the scale's fill and mul, a zero fill on a
 * rank past 0, the all-reduce. Found by what they read and write, from the gather's or the zero fill's output. */
struct EmbedOps { const RecOp *gather = nullptr, *sfill = nullptr, *mul = nullptr, *zero = nullptr, *ar = nullptr;
                  rad_op h_gather = 0, h_sfill = 0, h_mul = 0, h_zero = 0, h_ar = 0; int n_gather = 0; };
EmbedOps embed_ops(const RadBuilder& b, int64_t embd, double scale) {
    EmbedOps e;
    rad_buf x = 0;
    for (size_t i = 0; i < b.ops.size(); ++i) {
        const RecOp& o = b.ops[i];
        if (o.op == "embed_tq" || o.op == "embed_ktqi") {
            ++e.n_gather;
            if (!e.gather) { e.gather = &o; e.h_gather = (rad_op)(i + 1); x = o.writes.at(0); }
        }
        if (o.op == "fill" && param_i(o, "n") == embd && param_d(o, "value") == 0.0 && !e.zero &&
            (!x || o.writes.at(0) == x)) {
            e.zero = &o; e.h_zero = (rad_op)(i + 1); x = o.writes.at(0);
        }
    }
    for (size_t i = 0; i < b.ops.size(); ++i) {
        const RecOp& o = b.ops[i];
        if (o.op == "fill" && param_i(o, "n") == embd && param_d(o, "value") == scale && param_i(o, "M") == 1 &&
            !e.sfill) { e.sfill = &o; e.h_sfill = (rad_op)(i + 1); }
        if (o.op == "mul" && e.sfill && o.reads.size() == 2 && o.reads[0] == x && o.reads[1] == e.sfill->writes.at(0) &&
            o.writes.at(0) == x) { e.mul = &o; e.h_mul = (rad_op)(i + 1); }
        if (o.op == "all_reduce" && !o.reads.empty() && o.reads[0] == x && !e.ar) {
            e.ar = &o; e.h_ar = (rad_op)(i + 1);
        }
    }
    return e;
}

/* The position of an op's first issue in a step, or -1. */
int issued_at(const RadCtx& c, rad_op h) {
    for (size_t i = 0; i < c.issues.size(); ++i) if (c.issues[i].op == h) return (int)i;
    return -1;
}

/* A quantised token table (tq at 4 and 5 bits, a ktqi trellis at rate 4) on Gemma 4 12B's geometry. Every rank
 * gathers it whole (n_vocab 262144, every plane unsharded), and each plane is read by that gather alone: the placement
 * finds a table by its readers in each rank's program and stops the start where a rank reads none (tp 2 with no draft
 * head). Rank 0 scales the rows by sqrt(n_embd) rounded to bf16, 62.0 at 3840: a fill of one row and a
 * mul, since neither gather scales. A rank past 0 writes zeros over its rows instead, and the all-reduce stays at two
 * ranks, so the media rows rank 0 alone holds still sum in exactly. No embed_lookup reads the table. A step issues
 * the gather, then the scale or the zeros, before the all-reduce and before the first block. */
void test_a_quantised_token_table_is_gathered_on_every_rank_and_scaled_on_rank_0() {
    printf("[TEST] a quantised token table: every rank gathers, rank 0 scales by bf16(sqrt(n_embd)), others zero...\n");
    assert(gemma4::embed_scale(3840) == 62.0 && gemma4::embed_scale(5376) == 73.5);
    fill_container(0, 12, 64, 1, k12);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "1";   /* num_global_key_value_heads */
    g_tok_rows = 262144; g_tok_cols = k12.embd; g_tok_stacked = 0;
    for (int form : { 4, 5, -64 }) {
        g_tok = form;
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                RadModelMeta meta = make_meta(keys, vals, k12);
                RadBuildCtx ctx = build_ctx(rank, world);
                assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
                assert(count_op(b, "embed_lookup") == 0);
                const EmbedOps e = embed_ops(b, k12.embd, 62.0);
                assert((world > 1) == (e.ar != nullptr));
                assert(e.n_gather == 1 && e.gather);
                {
                    assert(e.gather->op == (form > 0 ? "embed_tq" : "embed_ktqi"));
                    assert(param_i(*e.gather, "n_vocab") == 262144 && param_i(*e.gather, "n_embd") == k12.embd);
                    assert(e.gather->w.size() == 3);
                    for (rad_weight pw : e.gather->w) {   /* read by the gather alone, on this rank too */
                        int readers = 0;
                        for (const RecOp& o : b.ops) for (rad_weight x : o.w) readers += x == pw;
                        assert(readers == 1);
                    }
                    const auto& p0 = b.weights[e.gather->w[0] - 1].d;
                    const auto& p1 = b.weights[e.gather->w[1] - 1].d;
                    const auto& p2 = b.weights[e.gather->w[2] - 1].d;
                    for (const auto* d : { &p0, &p1, &p2 }) assert(d->shard == RAD_SHARD_NONE);
                    if (form > 0) {
                        assert(param_i(*e.gather, "bits") == form);
                        assert(p0.shape[0] == 262144 && p0.shape[1] == k12.embd && rad_dtype_bits(p0.dtype) == form);
                        assert(p1.shape[0] == 262144 && p1.shape[1] == k12.embd / 128 && p1.dtype == RAD_BF16);
                        assert(p2.shape[0] == 1 && p2.shape[1] == (1 << form) && p2.dtype == RAD_F32);
                    } else {
                        assert(param_i(*e.gather, "m") == 64 && param_s(*e.gather, "codebook") == "mad");
                        assert(p0.shape[0] == 262144 / 16 && p0.shape[1] == ktqi_row_words(k12.embd, 64));
                        assert(p1.shape[0] == 1 && p1.shape[1] == k12.embd && p1.dtype == RAD_F16);
                        assert(p2.shape[0] == 262144 && p2.shape[1] == 1 && p2.dtype == RAD_F16);
                    }
                }
                if (rank == 0) {
                    assert(e.sfill && e.mul && !e.zero);
                    assert(param_d(*e.sfill, "value") == gemma4::embed_scale(k12.embd));
                } else {
                    assert(e.zero && !e.sfill && !e.mul);
                }
                for (RadBatch batch : { prefill_batch(), decode_batch() }) {
                    RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                    gemma4_ktq::step(&c, &batch);
                    assert(c.step_fail.empty());
                    assert(report_lint(lint_step(b, { &c })) == 0);
                    int first_block = -1;
                    for (size_t i = 0; i < c.issues.size() && first_block < 0; ++i) {
                        const RecOp* o = b.op_of(c.issues[i].op);
                        if (o && o->op == "ktqi_dense") first_block = (int)i;
                    }
                    const int last = rank == 0 ? issued_at(c, e.h_mul) : issued_at(c, e.h_zero);
                    const int g = issued_at(c, e.h_gather);
                    assert(g >= 0 && last > g);
                    assert(c.issues[(size_t)g].n == batch.n_tok && c.issues[(size_t)last].n == batch.n_tok);
                    if (rank == 0) assert(issued_at(c, e.h_sfill) > g && last > issued_at(c, e.h_sfill));
                    assert(last >= 0 && first_block > last);
                    if (world > 1) assert(issued_at(c, e.h_ar) > last && issued_at(c, e.h_ar) < first_block);
                }
            }
        }
    }
    g_tok = 0;
    printf("  -> OK (tq 4 and 5 bits and ktqi K4, at tp 1 and 2, every rank, prefill and decode)\n");
}

/* The assistant head embeds through the trunk's table, scaled as the trunk scales it. With a quantised table every
 * rank gathers whole rows into the head's entry, so there is no all-reduce there at two ranks, and the fill and the
 * mul follow the gather. The head's own lm_head is untouched. */
void test_the_assistant_head_embeds_through_a_quantised_table() {
    printf("[TEST] the assistant head gathers and scales a quantised trunk table on every rank, no all-reduce...\n");
    fill_container(0, 12, 64);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    const char* dk[] = { "draft.architectures", "draft.hidden_size", "draft.backbone_hidden_size",
                         "draft.num_hidden_layers", "draft.num_attention_heads", "draft.num_key_value_heads",
                         "draft.num_global_key_value_heads", "draft.head_dim", "draft.global_head_dim",
                         "draft.intermediate_size", "draft.sliding_window", "draft.vocab_size", "draft.rms_norm_eps",
                         "draft.rope_parameters.sliding_attention.rope_theta",
                         "draft.rope_parameters.full_attention.rope_theta",
                         "draft.rope_parameters.full_attention.partial_rotary_factor", "draft.layer_types" };
    const char* dv[] = { "Gemma4AssistantForCausalLM", "1024", "5376", "4", "32", "16", "4", "256", "512", "4096",
                         "1024", "262144", "1e-06", "10000", "1000000", "0.25",
                         "sliding_attention sliding_attention sliding_attention full_attention" };
    for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    g_tok_rows = 262144; g_tok_cols = kEmbd; g_tok_stacked = 0;
    for (int form : { 0, 4, -64 }) {
        g_tok = form;
        for (int world : { 1, 2 }) {
            RadBuilder b;
            RadModelMeta meta = make_meta(keys, vals);
            RadBuildCtx ctx = spec_ctx(0, world, 3);
            const int rc = gemma4_ktq::declare(&b, &meta, &ctx);
            printf("  form %d tp %d: declare rc %d\n", form, world, rc);
            assert(rc == RAD_OK);
            const int lookups = count_op(b, "embed_lookup"), tq = count_op(b, "embed_tq"),
                      x3 = count_op(b, "embed_ktqi");
            /* the trunk's and the head's gather: two of one kind */
            assert(form == 0 ? (lookups == 2 && tq == 0 && x3 == 0)
                             : (lookups == 0 && (form > 0 ? tq : x3) == 2 && (form > 0 ? x3 : tq) == 0));
            /* the head's gather is the one at its rows (max_seqs) */
            const RecOp* hg = nullptr;
            for (const auto& o : b.ops)
                if ((o.op == "embed_lookup" || o.op == "embed_tq" || o.op == "embed_ktqi") && o.p.size() &&
                    o.p[0].key == "M" && o.p[0].ihi == ctx.max_seqs) hg = &o;
            assert(hg);
            const rad_buf e = hg->writes.at(0);
            int ar_on_e = 0, mul_on_e = 0;
            for (const auto& o : b.ops) {
                ar_on_e  += o.op == "all_reduce" && !o.reads.empty() && o.reads[0] == e;
                mul_on_e += o.op == "mul" && !o.reads.empty() && o.reads[0] == e && o.writes.at(0) == e;
            }
            assert(ar_on_e == (form == 0 && world > 1 ? 1 : 0));
            assert(mul_on_e == (form == 0 ? 0 : 1));
            if (form == 0) assert(param_d(*hg, "mult") == 73.5);

            /* a decode step, the head's history pass over its rows, then a drafting round: each pass embeds */
            RadBatch tb = decode_batch(), hb = decode_batch(), rb = decode_batch();
            hb.draft_pass = -1; hb.n_draft_out = hb.n_tok;
            rb.draft_pass = 1;
            RadCtx ct; ct.b = &b; ct.rank = 0; ct.world = world; ct.batch = &tb;
            RadCtx ch; ch.b = &b; ch.rank = 0; ch.world = world; ch.batch = &hb;
            RadCtx cr; cr.b = &b; cr.rank = 0; cr.world = world; cr.batch = &rb;
            gemma4_ktq::step(&ct, &tb);
            gemma4_ktq::step(&ch, &hb);
            gemma4_ktq::step(&cr, &rb);
            assert(ct.step_fail.empty() && ch.step_fail.empty() && cr.step_fail.empty());
            assert(report_lint(lint_step(b, { &ct, &ch, &cr })) == 0);
            for (const RadCtx* c : { &ch, &cr }) {
                int g = -1, m = -1;
                for (size_t i = 0; i < c->issues.size(); ++i) {
                    const RecOp* o = b.op_of(c->issues[i].op);
                    if (o == hg) g = (int)i;
                    if (o && o->op == "mul" && o->writes.at(0) == e) m = (int)i;
                }
                assert(g >= 0 && (form == 0 ? m < 0 : m > g));
            }
        }
    }
    g_tok = 0;
    printf("  -> OK (bf16, tq and ktqi at tp 1 and 2: the head's gather at its rows, scaled, no all-reduce)\n");
}

/* Token tables the gathers do not serve are refused at declare, each by name: a ktqi table that is stacked or not
 * [n_vocab, n_embd], tq codes wider than 8 bits, and a quantised table under a DFlash drafter, which embeds through
 * the bf16 table. The same container with a bf16 table, or without the drafter, declares. */
void test_token_tables_the_gathers_do_not_serve_are_refused() {
    printf("[TEST] token tables the gathers do not serve, and a quantised one under DFlash, are refused...\n");
    fill_container(0, 12, 64);
    auto declare_rc = [](int form, int stacked, int64_t rows, bool dflash) {
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        if (dflash) {
            keys.push_back("draft.architectures"); vals.push_back("DFlashDraftModel");
            keys.push_back("draft.target_layer_ids"); vals.push_back("1 5");
        }
        g_tok = form; g_tok_stacked = stacked; g_tok_rows = rows; g_tok_cols = kEmbd;
        RadBuilder b;
        RadModelMeta meta = make_meta(keys, vals);
        RadBuildCtx ctx = spec_ctx(0, 1, dflash ? 4 : 0);
        const int rc = gemma4_ktq::declare(&b, &meta, &ctx);
        g_tok = 0; g_tok_stacked = 0; g_tok_rows = 262144;
        /* the drafter's taps were read (layers 1 and 5): the refusal is the table's, not the tap list's */
        if (dflash) assert(gemma4_ktq::g_model[0].n_taps == 2);
        return rc;
    };
    assert(declare_rc(-64, 1, 262144, false) == RAD_E_FORMAT);   /* stacked */
    assert(declare_rc(-64, 0, 131072, false) == RAD_E_FORMAT);   /* not n_vocab rows */
    assert(declare_rc(9, 0, 262144, false) == RAD_E_DTYPE);      /* u9 codes */
    assert(declare_rc(4, 0, 262144, true) == RAD_E_UNSUPPORTED);
    assert(declare_rc(-64, 0, 262144, true) == RAD_E_UNSUPPORTED);
    assert(declare_rc(4, 0, 262144, false) == RAD_OK);
    printf("  -> OK (four refusals by name; the served form declares)\n");
}

/* Gemma 4 E4B's text geometry, all 42 layers: global layers at (l + 1) % 6 == 0, two KV heads in both classes
 * (no num_global_key_value_heads, so the global layers take num_key_value_heads), a global layer with its own v
 * (attention_k_eq_v 0), the last 18 layers KV-shared, per-layer embeddings 256 wide. */
const char* k_e4b_keys[] = {
    "sliding_window", "global_head_dim", "num_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v", "hidden_size_per_layer_input",
};
const char* k_e4b_vals[] = { "512", "512", "2", "10000", "1000000", "0.25", "18", "30", "6", "0", "256" };
constexpr Geo kE4b{ 2560, 10240, 8, 2, 256, 512 };
constexpr int kE4bLayers = 42, kE4bOwn = 24;   /* layers 24..41 share KV */

RadModelMeta e4b_meta() {
    static std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
    static std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
    RadModelMeta m = make_meta(keys, vals, kE4b);
    m.n_layers = kE4bLayers;
    return m;
}

/* E4B's container: a layer with a cache of its own holds q, k, v (a global layer too), o, gate_up and down; a
 * KV-shared layer holds q, o, gate_up and down (the checkpoint's k and v of these layers are unused). The
 * per-layer branch's linears are not in it: they stay bf16. */
void fill_e4b(int m) {
    g_v3.clear();
    for (int l = 0; l < kE4bLayers; ++l) {
        const bool global = (l + 1) % 6 == 0;
        const int64_t qd = kE4b.heads * (global ? kE4b.hd_g : kE4b.hd_s);
        const int64_t kvd = kE4b.kv_s * (global ? kE4b.hd_g : kE4b.hd_s);
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, KTQI_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, kE4b.embd);
        if (l < kE4bOwn) {
            add("attn_k", 0, kvd, kE4b.embd);
            add("attn_v", 0, kvd, kE4b.embd);
        }
        add("attn_o", 0, kE4b.embd, qd);
        add("ffn_gate_up", 1, 2 * kE4b.ff, kE4b.embd);
        add("ffn_down", 0, kE4b.embd, kE4b.ff);
    }
}

/* Gemma 4 E4B at one rank: every container weight is a ktqi_dense op, a KV-shared layer declares no k or v
 * and binds no cache, and its attention reads the last earlier layer of its class that keeps one (sliding 22,
 * global 23). The per-layer branch (each layer's gate and projection, the model projection) stays bf16 gemm_nt.
 * A prefill and a decode step issue every ktqi op and lint clean. */
void test_the_e4b_s_shared_layers_hold_no_k_or_v_and_its_per_layer_branch_stays_bf16() {
    printf("[TEST] Gemma 4 E4B at tp 1: ktqi_dense ops, no k or v on the 18 KV-shared layers, the per-layer branch bf16...\n");
    fill_e4b(40);
    /* 24 layers x 6 (q, k, v, o, gate_up, down) + 18 KV-shared x 4 (q, o, gate_up, down) */
    const int want = kE4bOwn * 6 + (kE4bLayers - kE4bOwn) * 4;
    assert((int)g_v3.size() == want);
    RadBuilder b;
    RadModelMeta meta = e4b_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    assert(count_op(b, "ktqi_dense") == want);
    /* the per-layer branch: a gate and a projection a layer, and the model projection of the embedding */
    assert(count_op(b, "gemm_nt") == 2 * kE4bLayers + 1);
    assert(count_op(b, "act_mul") == kE4bLayers);
    assert(count_op(b, "embed_lookup") == 2);   /* the token table and the per-layer table */
    assert((int)b.binds.size() == kE4bOwn);
    for (const auto& bd : b.binds) assert((int)bd.first < kE4bOwn);
    for (const auto& w : b.weights)
        for (int l = kE4bOwn; l < kE4bLayers; ++l)
            for (const char* kv : { ".attn_k.", ".attn_v.", ".attn_k_norm." })
                assert(w.name.rfind("blk." + std::to_string(l) + kv, 0) != 0);
    for (const auto& op : b.ops) {
        if (op.op != "ktqi_dense") continue;
        const auto& rec = b.weights[op.w[0] - 1];
        const V3Weight* w = nullptr;
        for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
        assert(w);
        long long N = 0, K = 0;
        for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
        assert(N == w->rows && K == w->cols && N % 128 == 0 && K % 128 == 0);
    }
    run_step(b, prefill_batch(), want);
    run_step(b, decode_batch(), want);

    RadBatch batch = decode_batch();
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    gemma4_ktq::step(&c, &batch);
    std::vector<int64_t> src;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || (o->op != "attn_paged" && o->op != "attn_paged_qrow")) continue;
        assert(i.opd.size() > 1 && i.opd[1].kind == RAD_OPK_KV);
        src.push_back(i.opd[1].offset);
    }
    assert((int)src.size() == kE4bLayers);
    for (int l = 0; l < kE4bLayers; ++l)
        assert(src[(size_t)l] == (l < kE4bOwn ? l : (l + 1) % 6 == 0 ? 23 : 22));
    printf("  -> OK (%d ktqi_dense ops, %d gemm_nt in the per-layer branch, %d caches, shared layers read 22 / 23)\n",
           want, 2 * kE4bLayers + 1, kE4bOwn);
}

/* Gemma 4 E4B above one rank: at two ranks each rank holds one KV head of each class, an even share, and every
 * ktqi weight declares this rank's share. At four ranks each KV head is shared by a pair of ranks and declares
 * via decl_ktq_weight_span (each rank takes one head's row span). */
void test_the_e4b_declares_at_two_ranks_and_is_refused_at_four() {
    printf("[TEST] Gemma 4 E4B: tp 2 declares each rank's share, tp 4 replicates shared KV head spans...\n");
    fill_e4b(40);
    const int want = kE4bOwn * 6 + (kE4bLayers - kE4bOwn) * 4;
    for (int rank : { 0, 1 }) {
        RadBuilder b;
        RadModelMeta meta = e4b_meta();
        RadBuildCtx ctx = build_ctx(rank, 2);
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(count_op(b, "ktqi_dense") == want);
        int n_row = 0, n_col = 0;
        for (const auto& op : b.ops) {
            if (op.op != "ktqi_dense") continue;
            const auto& rec = b.weights[op.w[0] - 1];
            const V3Weight* w = nullptr;
            for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
            assert(w);
            long long N = 0, K = 0;
            for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
            if (rec.d.shard == RAD_SHARD_COL) { assert(N == w->rows && K * 2 == w->cols); ++n_col; }
            else { assert(rec.d.shard == RAD_SHARD_ROW && N * 2 == w->rows && K == w->cols); ++n_row; }
        }
        /* o and down by columns (2 a layer); q, gate_up and, on the 24 layers with a cache, k and v by rows */
        assert(n_col == 2 * kE4bLayers && n_row == want - 2 * kE4bLayers);
    }
    for (int rank : { 0, 3 }) {
        RadBuilder b;
        RadModelMeta meta = e4b_meta();
        RadBuildCtx ctx = build_ctx(rank, 4);
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(count_op(b, "ktqi_dense") == want);
        int spanned_kv = 0;
        for (const auto& op : b.ops) {
            if (op.op != "ktqi_dense") continue;
            const auto& rec = b.weights[op.w[0] - 1];
            if (rec.span_set) {
                assert(rec.name.find(".attn_k.") != std::string::npos ||
                       rec.name.find(".attn_v.") != std::string::npos);
                ++spanned_kv;
            }
        }
        assert(spanned_kv == 2 * kE4bOwn);
    }
    printf("  -> OK (tp 2 and tp 4 declare cleanly: %d ktqi_dense ops, TP4 spans 2x%d KV weights)\n",
           want, kE4bOwn);
}

/* E4B's per-layer table (262144 x 42 * 256 = 10752 wide), quantised as the token table may be (tq at 4, 5 and 8 bits,
 * a ktqi trellis at rate 4). Every rank gathers whole rows (every plane unsharded and read by the gather alone, so
 * the placement finds the table on each rank), the rows are scaled by sqrt(256) = 16 with a fill and a mul, and no
 * all-reduce reads them: each rank's rows are whole already. The bf16 token table keeps its embed_lookup. A prefill
 * and a decode step issue gather, fill and mul before the first per-layer read, at tp 1 and 2, and lint clean. */
void test_a_quantised_per_layer_table_is_gathered_whole_on_every_rank_and_scaled_by_sqrt_n_ple() {
    printf("[TEST] E4B's per-layer table quantised: every rank gathers whole rows, scaled by 16, no all-reduce...\n");
    fill_e4b(40);
    const int64_t P = (int64_t)kE4bLayers * 256;
    g_ple_rows = 262144; g_ple_cols = P;
    for (int form : { 4, 5, 8, -64 }) {
        g_ple = form;
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                RadModelMeta meta = e4b_meta();
                RadBuildCtx ctx = build_ctx(rank, world);
                assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
                assert(count_op(b, "embed_lookup") == 1);   /* the bf16 token table only */
                const RecOp* gather = nullptr;
                rad_op hg = 0, hf = 0, hm = 0;
                for (size_t i = 0; i < b.ops.size(); ++i) {
                    const RecOp& o = b.ops[i];
                    if ((o.op == "embed_tq" || o.op == "embed_ktqi") && param_i(o, "n_embd") == P) {
                        assert(!gather); gather = &o; hg = (rad_op)(i + 1);
                    }
                }
                assert(gather && gather->op == (form > 0 ? "embed_tq" : "embed_ktqi"));
                assert(param_i(*gather, "n_vocab") == 262144);
                if (form > 0) assert(param_i(*gather, "bits") == form);
                const rad_buf x = gather->writes.at(0);
                for (rad_weight pw : gather->w) {
                    assert(b.weights[pw - 1].d.shard == RAD_SHARD_NONE);
                    int readers = 0;
                    for (const RecOp& o : b.ops) for (rad_weight y : o.w) readers += y == pw;
                    assert(readers == 1);
                }
                if (form > 0) {
                    const auto& c0 = b.weights[gather->w[0] - 1].d;
                    assert(c0.shape[0] == 262144 && c0.shape[1] == P && rad_dtype_bits(c0.dtype) == form);
                }
                for (size_t i = 0; i < b.ops.size(); ++i) {
                    const RecOp& o = b.ops[i];
                    if (o.op == "fill" && param_i(o, "n") == P && param_d(o, "value") == 16.0) hf = (rad_op)(i + 1);
                    if (o.op == "mul" && o.reads.size() == 2 && o.reads[0] == x && o.writes.at(0) == x) hm = (rad_op)(i + 1);
                    assert(!(o.op == "all_reduce" && !o.reads.empty() && o.reads[0] == x));
                }
                assert(hf && hm);
                for (RadBatch batch : { prefill_batch(), decode_batch() }) {
                    RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                    gemma4_ktq::step(&c, &batch);
                    assert(c.step_fail.empty());
                    assert(report_lint(lint_step(b, { &c })) == 0);
                    const int g = issued_at(c, hg), f = issued_at(c, hf), mu = issued_at(c, hm);
                    assert(g >= 0 && f > g && mu > f);
                    assert(c.issues[(size_t)g].n == batch.n_tok && c.issues[(size_t)mu].n == batch.n_tok);
                    int first_read = -1;   /* the first op after the mul that reads the rows */
                    for (size_t i = (size_t)mu + 1; i < c.issues.size() && first_read < 0; ++i) {
                        const RecOp* o = b.op_of(c.issues[i].op);
                        if (o) for (rad_buf r : o->reads) if (r == x) first_read = (int)i;
                    }
                    assert(first_read > mu);
                }
            }
        }
    }
    g_ple = 0;
    printf("  -> OK (tq 4, 5 and 8 bits and ktqi K4, at tp 1 and 2, every rank, prefill and decode)\n");
}

/* The per-layer table's refusals, by name: a ktqi one that is not [n_vocab, n_layer * n_ple], and tq codes wider
 * than 8 bits. */
void test_per_layer_tables_the_gathers_do_not_serve_are_refused() {
    printf("[TEST] per-layer tables the gathers do not serve are refused...\n");
    fill_e4b(40);
    auto rc = [](int form, int64_t rows, int64_t cols) {
        g_ple = form; g_ple_rows = rows; g_ple_cols = cols;
        RadBuilder b;
        RadModelMeta meta = e4b_meta();
        RadBuildCtx ctx = build_ctx();
        const int r = gemma4_ktq::declare(&b, &meta, &ctx);
        g_ple = 0; g_ple_rows = 262144; g_ple_cols = (int64_t)kE4bLayers * 256;
        return r;
    };
    const int64_t P = (int64_t)kE4bLayers * 256;
    assert(rc(-64, 131072, P) == RAD_E_FORMAT);       /* not n_vocab rows */
    assert(rc(-64, 262144, P - 256) == RAD_E_FORMAT); /* not n_layer x n_ple wide */
    assert(rc(9, 262144, P) == RAD_E_DTYPE);          /* u9 codes */
    assert(rc(4, 262144, P) == RAD_OK);
    printf("  -> OK (three refusals by name; the served form declares)\n");
}

/* ---- the DFlash drafters beside KTQ trunk linears */

/* The drafter's linears and the table's head copy on the int8 grid (w8a8), as a recipe makes them for radiance 2. */
void dflash_encs(RadBuilder& b) {
    const RadEncoding q8 = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
    b.encs = { { "dflash.fc.", q8 }, { "dflash.blk.", q8 }, { "dflash.draft_head.", q8 } };
}

int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i) if (b.bufs[i].name == name) return (int)i + 1;
    return 0;
}

int writes_to(const RadBuilder& b, const RadCtx& c, int buf) {
    int n = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o) for (rad_buf w : o->writes) n += (int)w == buf;
    }
    return n;
}

/* One decode step, then the drafter's context pass and its query pass, linted together (the context pass reads the
 * taps the step wrote). Neither pass issues a trunk linear. Returns the step's writes to the tap buffer. */
int dflash_step_and_passes(RadBuilder& b, int rank, int world) {
    const int src = buf_named(b, "dflash_src");
    assert(src > 0);
    RadBatch bd = decode_batch(), bc = decode_batch(), bq = decode_batch();
    bc.draft_pass = -1; bq.draft_pass = 1;
    RadCtx cd, cc, cq;
    for (auto [c, bt] : { std::pair<RadCtx*, RadBatch*>{ &cd, &bd }, { &cc, &bc }, { &cq, &bq } }) {
        c->b = &b; c->rank = rank; c->world = world; c->batch = bt;
        gemma4_ktq::step(c, bt);
        assert(c->step_fail.empty());
    }
    assert(report_lint(lint_step(b, { &cd, &cc, &cq })) == 0);
    for (const RadCtx* c : { &cc, &cq }) {
        const std::vector<std::string> ops = issued_ops(b, *c);
        assert(!ops.empty() && count_issued(ops, "ktqi_dense") == 0);
    }
    assert(issued_ops(b, cq).front() == "embed_lookup");
    return writes_to(b, cd, src);
}

/* A DFlash drafter (z-lab/gemma-4-31B-it-DFlash's shape: 5376 wide, 64 heads / 8 kv x 128, ffn 10752, five layers at
 * block 16) merged under `draft.` on the twelve-layer 31B container, reading the trunk at layers 1, 5 and 9. It
 * declares as gemma4_bf16 declares it, a block drafter past the trunk with its own cache, and a decode step writes each
 * tap once: the junctions leave the tapped rows whole. The context pass and the query pass run the drafter alone, and
 * the decode step and both passes lint clean. */
void test_a_dflash_drafter_declares_beside_ktq_trunk_linears_and_reads_whole_rows() {
    printf("[TEST] a DFlash drafter beside KTQ trunk linears: declared, three taps written, its passes clean...\n");
    fill_container(0, 12, 64);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    const char* dk[] = { "draft.architectures", "draft.num_hidden_layers", "draft.head_dim", "draft.num_attention_heads",
                         "draft.num_key_value_heads", "draft.intermediate_size", "draft.rms_norm_eps", "draft.rope_theta",
                         "draft.hidden_size", "draft.vocab_size", "draft.block_size", "draft.dflash_config.target_layer_ids",
                         "draft.dflash_config.mask_token_id", "draft.layer_types", "draft.sliding_window" };
    const char* dv[] = { "[\"DFlashDraftModel\"]", "5", "128", "64", "8", "10752", "1e-06", "1000000", "5376", "262144", "16",
                         "[1, 5, 9]", "4",
                         "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                         "\"full_attention\"]", "2048" };
    for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    RadBuilder b;
    dflash_encs(b);
    RadModelMeta meta = make_meta(keys, vals);
    RadBuildCtx ctx = spec_ctx(0, 1, 15);
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    assert(b.drafter_name == "dflash" && (int)b.drafter.kind == (int)RAD_DRAFT_BLOCK);
    assert(b.drafter.depth == 15 && (int)b.drafter.block == 16 && b.drafter.mask_token == 4);
    assert(gemma4_ktq::g_model[0].n_taps == 3);
    assert(count_op(b, "ktqi_dense") == (int)g_v3.size());
    assert(dflash_step_and_passes(b, 0, 1) == 3);
    printf("  -> OK (block 16, depth 15, three taps written once a decode step, both passes clean)\n");
}

/* Nemotron-3.5-Bolt-E4B's DFlash drafter on Gemma 4 E4B's geometry: 2560 wide, 32 heads / 8 kv x 128, ffn 5120, five
 * sliding layers over a 1024 window at block 8, reading the trunk at layers 5, 11, 17, 23 and 35 (the last a KV-shared
 * layer, whose row is written all the same). It declares at tp 1 and at both ranks of tp 2 beside the per-layer branch,
 * every rank writes the five taps a decode step, and the step and both passes lint clean. */
void test_bolt_e4b_s_dflash_drafter_declares_at_one_and_two_ranks_beside_the_per_layer_branch() {
    printf("[TEST] Bolt-E4B's DFlash drafter on E4B: declared at tp 1 and 2, five taps a step, its passes clean...\n");
    fill_e4b(40);
    static std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
    static std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
    if (keys.size() == sizeof k_e4b_keys / sizeof k_e4b_keys[0]) {
        const char* dk[] = { "draft.architectures", "draft.num_hidden_layers", "draft.head_dim", "draft.num_attention_heads",
                             "draft.num_key_value_heads", "draft.intermediate_size", "draft.rms_norm_eps",
                             "draft.rope_theta", "draft.hidden_size", "draft.vocab_size", "draft.block_size",
                             "draft.dflash_config.target_layer_ids", "draft.dflash_config.mask_token_id",
                             "draft.dflash_config.use_swa", "draft.dflash_config.swa_window_size",
                             "draft.dflash_config.causal", "draft.layer_types", "draft.sliding_window" };
        const char* dv[] = { "[\"DFlashDraftModel\"]", "5", "128", "32", "8", "5120", "1e-06", "1000000.0", "2560", "262144",
                             "8", "[5, 11, 17, 23, 35]", "4", "1", "1024", "0",
                             "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                             "\"sliding_attention\"]", "1024" };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    }
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            dflash_encs(b);
            RadModelMeta meta = make_meta(keys, vals, kE4b);
            meta.n_layers = kE4bLayers;
            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            assert(b.drafter_name == "dflash" && (int)b.drafter.block == 8 && b.drafter.depth == 7);
            assert(gemma4_ktq::g_model[0].n_taps == 5);
            assert(dflash_step_and_passes(b, rank, world) == 5);
        }
    }
    printf("  -> OK (block 8, five taps incl. the KV-shared layer 35, tp 1 and both ranks of tp 2)\n");
}

/* ---- Gemma 4 E2B */

/* Gemma 4 E2B's text geometry as google/gemma-4-E2B-it's config.json states it (revision 4adf1574): 35 layers, hidden
 * 1536, 8 q heads over 1 KV head in both classes (sliding 256, global 512, a global layer with its own v), a global
 * layer every fifth, the last 20 layers KV-shared, per-layer embeddings 256 wide, and use_double_wide_mlp: ffn 6144,
 * 12288 on the KV-shared layers. */
const char* k_e2b_keys[] = {
    "sliding_window", "global_head_dim", "num_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v", "hidden_size_per_layer_input",
    "use_double_wide_mlp",
};
const char* k_e2b_vals[] = { "512", "512", "1", "10000", "1000000", "0.25", "20", "30", "5", "0", "256", "true" };
constexpr Geo kE2b{ 1536, 6144, 8, 1, 256, 512 };
constexpr int kE2bLayers = 35, kE2bOwn = 15;   /* layers 15..34 share KV and have the double-wide MLP */

RadModelMeta e2b_meta() {
    static std::vector<const char*> keys(std::begin(k_e2b_keys), std::end(k_e2b_keys));
    static std::vector<const char*> vals(std::begin(k_e2b_vals), std::end(k_e2b_vals));
    RadModelMeta m = make_meta(keys, vals, kE2b);
    m.n_layers = kE2bLayers;
    return m;
}

/* E2B's container: a layer with a cache of its own holds q, k, v (a global layer too), o, gate_up and down; a KV-shared
 * layer holds q, o, gate_up and down, the last two twice as wide. */
void fill_e2b(int m) {
    g_v3.clear();
    for (int l = 0; l < kE2bLayers; ++l) {
        const bool global = (l + 1) % 5 == 0;
        const int64_t qd = kE2b.heads * (global ? kE2b.hd_g : kE2b.hd_s);
        const int64_t kvd = kE2b.kv_s * (global ? kE2b.hd_g : kE2b.hd_s);
        const int64_t ff = l < kE2bOwn ? kE2b.ff : 2 * kE2b.ff;
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, KTQI_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, kE2b.embd);
        if (l < kE2bOwn) {
            add("attn_k", 0, kvd, kE2b.embd);
            add("attn_v", 0, kvd, kE2b.embd);
        }
        add("attn_o", 0, kE2b.embd, qd);
        add("ffn_gate_up", 1, 2 * ff, kE2b.embd);
        add("ffn_down", 0, kE2b.embd, ff);
    }
}

/* Gemma 4 E2B at tp 1, 2, 4 and 8: every container weight is a ktqi_dense op whose N and K are multiples of 128 on
 * every rank (each width of E2B is: 1536, 2048, 4096, 256, 512, 6144, 12288, and their shares). The one KV head is held
 * whole on every rank (unsharded); q, gate_up by rows and o, down by columns. A KV-shared layer declares no k or v and
 * the 15 others bind a cache each; the KV-shared layers' MLP is double-wide. A prefill and a decode step at tp 1, and a
 * decode step on each rank at tp 2, lint clean. tp 3 is refused: 8 heads do not split into three. */
void test_e2b_declares_at_one_two_four_and_eight_ranks_and_is_refused_at_three() {
    printf("[TEST] Gemma 4 E2B: tp 1, 2, 4 and 8 declare each rank's share, 128-multiples, tp 3 refused...\n");
    fill_e2b(40);
    const int want = kE2bOwn * 6 + (kE2bLayers - kE2bOwn) * 4;
    assert((int)g_v3.size() == want);
    for (int world : { 1, 2, 4, 8 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = e2b_meta();
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "ktqi_dense") == want);
            assert((int)b.binds.size() == kE2bOwn);
            int n_none = 0, n_wide = 0;
            for (const auto& op : b.ops) {
                if (op.op != "ktqi_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
                assert(N % 128 == 0 && K % 128 == 0);
                if (w->name.find(".ffn_gate_up.") != std::string::npos && w->rows == 4 * kE2b.ff) ++n_wide;
                if (world == 1 || rec.d.shard == RAD_SHARD_NONE) {
                    assert(N == w->rows && K == w->cols);
                    if (world > 1) ++n_none;
                } else if (rec.d.shard == RAD_SHARD_COL) {
                    assert(N == w->rows && K * world == w->cols);
                } else {
                    assert(rec.d.shard == RAD_SHARD_ROW && N * world == w->rows && K == w->cols);
                }
            }
            assert(n_wide == kE2bLayers - kE2bOwn);
            if (world > 1) assert(n_none == 2 * kE2bOwn);   /* k and v, whole on every rank */
            for (const auto& wt : b.weights)
                for (int l = kE2bOwn; l < kE2bLayers; ++l)
                    for (const char* kv : { ".attn_k.", ".attn_v.", ".attn_k_norm." })
                        assert(wt.name.rfind("blk." + std::to_string(l) + kv, 0) != 0);
            if (world == 1) {
                run_step(b, prefill_batch(), want);
                run_step(b, decode_batch(), want);
            } else if (world == 2) {
                RadBatch batch = decode_batch();
                RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                gemma4_ktq::step(&c, &batch);
                assert(c.step_fail.empty());
                assert(report_lint(lint_step(b, { &c })) == 0);
            }
        }
    }
    RadBuilder b;
    RadModelMeta meta = e2b_meta();
    RadBuildCtx ctx = build_ctx(0, 3);
    const int rc = gemma4_ktq::declare(&b, &meta, &ctx);
    printf("  tp 3: declare rc %d\n", rc);
    assert(rc == RAD_E_INVAL);   /* "n_head = 8 is not divisible by world_size = 3" */
    printf("  -> OK (%d ktqi_dense ops at tp 1, 2, 4 and 8, first and last rank; k and v whole; tp 3 refused)\n", want);
}

/* ---- Media container: the conditional-generation tower carried beside the 26B trunk.
 * This slim tower uses width 64 (4 heads x 16), ff 128, 2 layers, 2x2 pooling, a 32-entry position
 * table, 8x8 patches, the standardiser, and clipped linears. It pins the graph structure and weight
 * names rather than 26B dimensions. Tower weights are plain bf16 rows declared without a row probe,
 * so any trunk quantisation serves the tower. The two flags below select tower variants. */
const char* k_vis_keys[] = {
    "vision_config.model_type", "vision_config.hidden_size", "vision_config.num_attention_heads",
    "vision_config.head_dim", "vision_config.intermediate_size", "vision_config.pooling_kernel_size",
    "vision_config.position_embedding_size", "vision_config.num_hidden_layers",
    "vision_config.patch_size", "vision_config.num_key_value_heads", "vision_config.rms_norm_eps",
    "vision_config.rope_parameters.rope_theta", "vision_config.rope_parameters.rope_type",
    "vision_config.hidden_activation", "vision_config.standardize", "vision_config.use_clipped_linears",
};
constexpr int64_t kVisL = 2, kVisP = 1024, kVisR = kVisP / 4;   /* layers, patches, pooled rows */

/* The tower's keys appended to any meta, `rotary`, `activation` and `layers` the three fields the
 * refusals vary (the values below are the ones the arch serves). */
void with_tower(std::vector<const char*>& keys, std::vector<const char*>& vals, const char* rotary,
                const char* activation, const char* layers) {
    const char* const v[] = { "gemma4_vision", "64", "4", "16", "128", "2", "32", layers, "8", "4",
                              "1e-6", "10000", rotary, activation, "1", "1" };
    for (int i = 0; i < 16; ++i) { keys.push_back(k_vis_keys[i]); vals.push_back(v[i]); }
}

/* ---- Gemma 4 26B-A4B routed branch. Uses padded checkpoint dimensions (hidden 2816, 128 experts of
 * 768, top 8, dense arm 2560, 5 full layers with 16 q / 2 kv heads x 512, 25 sliding layers with 16 q /
 * 8 kv heads x 256) across all 30 layers. Trunk and dense arm weights use encoding 40 (K2.5); expert
 * gate_up uses 42 (K2.625) and expert down uses 26 (K1.625). */
const char* k_moe_extra_keys[] = { "enable_moe_block", "moe_intermediate_size", "num_experts", "top_k_experts" };
constexpr Geo k26{ 2816, 2560, 16, 8, 256, 512 };
constexpr int kMoeLayers = 30, kMoeExperts = 128, kMoeTop = 8;
constexpr int64_t kMoeWidth = 768;

/* Model metadata for routed tests. `ff` and `width` set dense and expert widths (unpadded 2112/704,
 * padded 2560/768). `kv_g` sets global KV heads (2 in 26B; 4 lets 4 ranks hold one head each, since
 * a ktqi record cannot split a shared head). Non-copyable because metadata points into vectors. */
struct MoeMeta {
    std::vector<const char*> keys, vals;
    std::string width, experts;
    RadModelMeta m{};
    explicit MoeMeta(int64_t ff = k26.ff, int64_t width_ = kMoeWidth, int n_expert = kMoeExperts,
                     int kv_g = 2, bool tower = false) {
        keys.assign(std::begin(k_keys), std::end(k_keys));
        vals.assign(std::begin(k_vals), std::end(k_vals));
        kv_g_s = std::to_string(kv_g);
        vals[2] = kv_g_s.c_str();   /* num_global_key_value_heads */
        width = std::to_string(width_);
        experts = std::to_string(n_expert);
        for (const char* k : k_moe_extra_keys) keys.push_back(k);
        vals.push_back("true");
        vals.push_back(width.c_str());
        vals.push_back(experts.c_str());
        vals.push_back("8");
        if (tower) with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        Geo geo = k26;
        geo.ff = ff;
        m = make_meta(keys, vals, geo);
        m.n_layers = kMoeLayers;
        m.n_expert = n_expert;
        m.n_expert_used = kMoeTop;
    }
    MoeMeta(const MoeMeta&) = delete;
    std::string kv_g_s;
};

/* The container: the trunk and the dense arm as fill_container, and every expert's stacked gate_up and plain down. */
void fill_moe_container(int m_trunk, int m_gu, int m_dn, int64_t width = kMoeWidth, int n_expert = kMoeExperts,
                        int64_t kv_g = 2, int64_t ff = k26.ff) {
    Geo geo = k26;
    geo.ff = ff;
    fill_container(0, kMoeLayers, m_trunk, kv_g, geo);
    for (int l = 0; l < kMoeLayers; ++l)
        for (int e = 0; e < n_expert; ++e) {
            const std::string s = "blk." + std::to_string(l);
            g_v3.push_back({ s + ".ffn_gate_up_exps." + std::to_string(e) + ".weight", m_gu, KTQI_CB_MAD, 1,
                             2 * width, k26.embd });
            g_v3.push_back({ s + ".ffn_down_exps." + std::to_string(e) + ".weight", m_dn, KTQI_CB_MAD, 0,
                             k26.embd, width });
        }
}

/* declare's status, and what it printed. */
int declare_moe(RadBuilder& b, MoeMeta& mm, const RadBuildCtx& ctx, std::string* err = nullptr) {
    int rc = 0;
    const std::string e = stderr_of([&] { rc = gemma4_ktq::declare(&b, &mm.m, &ctx); });
    if (err) *err = e;
    return rc;
}

/* How many declared ops of `name` carry a range parameter `key` whose upper bound is `hi`. */
int count_range_hi(const RadBuilder& b, const char* name, const char* key, long long hi) {
    int n = 0;
    for (const auto& op : b.ops)
        if (op.op == name)
            for (const auto& p : op.p)
                if (p.key == key && p.kind == RAD_P_RANGE && p.ihi == hi) ++n;
    return n;
}

/* Verify routed declare at TP 1, 2, and 4. Each layer declares arch/gemma4's routed chain with
 * moe_ktq_gate_up and moe_ktq_down, the ktqi_dense MLP arm, and no junctions. Checks op counts,
 * expert parameters (N, K, dtype, a_rot 0, glu gelu_tanh, h_rot 1), rank-local parity tables, the
 * shared [2T, n_embd] layer all-reduce at TP 2 and 4, and buffer shapes. */
void test_moe_declares_the_routed_chain_at_one_two_and_four_ranks() {
    printf("[TEST] a routed checkpoint (26B-A4B, 30 layers) declares the dense arm and the KTQ experts...\n");
    struct Case { int world; int rank; int kv_g; bool force_ep; };
    const Case cases[] = {
        { 1, 0, 2, false },
        { 2, 0, 2, false },  /* width-sharded TP2: 768 / 2 = 384 (multiple of 128) */
        { 2, 1, 2, false },
        { 2, 1, 2, true  },  /* RADIANCE_EXPERTS_WHOLE=1 forces EP at TP2 */
        { 4, 0, 4, false },  /* TP4: 768 / 4 = 192 (not multiple of 128) -> EP */
        { 4, 3, 4, false },
        { 4, 2, 2, false },  /* real 26B-A4B (kv_g = 2) at TP4 via replicated KV span */
    };
    for (const Case& cs : cases) {
        if (cs.force_ep) setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
        else             unsetenv("RADIANCE_EXPERTS_WHOLE");
        const int world = cs.world;
        const bool shard_w = world > 1 && (kMoeWidth % (world * 128) == 0) && !cs.force_ep;
        const int64_t NL = shard_w ? kMoeExperts : (kMoeExperts / world);
        const int64_t base = shard_w ? 0 : ((int64_t)cs.rank * NL);
        const int64_t ffe = shard_w ? (kMoeWidth / world) : kMoeWidth;
        const int64_t ffr = k26.ff / world;
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, cs.kv_g);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, cs.kv_g);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(cs.rank, world);
        std::string err;
        const int rc = declare_moe(b, mm, ctx, &err);
        if (rc != RAD_OK) fprintf(stderr, "%s\n", err.c_str());
        assert(rc == RAD_OK);

        /* a routed layer is two KTQ expert ops, the router, its top-k and the sort (fused with them at
         * decode heights too: both forms are declared), the scale, and the gather */
        assert(count_op(b, "moe_ktq_gate_up") == kMoeLayers && count_op(b, "moe_ktq_down") == kMoeLayers);
        assert(count_op(b, "router_topk") == kMoeLayers && count_op(b, "moe_scatter") == kMoeLayers);
        assert(count_op(b, "router_topk_scatter") == kMoeLayers);
        assert(count_op(b, "router_gemm_topk_scatter") == kMoeLayers);
        assert(count_op(b, "expert_scale") == kMoeLayers && count_op(b, "moe_gather") == kMoeLayers);
        assert(count_op(b, "embed_lookup") == 1);   /* the token table's; the scale is expert_scale's */
        assert(count_op(b, "gemm_nt") == kMoeLayers);   /* the routers: everything else is ktqi */
        assert(count_op(b, "gelu_mul") == kMoeLayers);  /* the dense arm's; the experts' is inside gate_up */
        assert(count_op(b, "act_mul") == 0 && count_op(b, "moe_gemm") == 0 && count_op(b, "moe_gemm_q") == 0);
        /* 25 sliding layers x (q, k, v, o, gate_up, down) and 5 full x (q, k, o, gate_up, down), none of the experts */
        assert(count_op(b, "ktqi_dense") == 25 * 6 + 5 * 5);
        assert(count_op(b, "norm_add_norm") == kMoeLayers);
        assert(count_op(b, "join_add_scale") == kMoeLayers);
        assert(count_op(b, "scale") == 0);
        assert(count_op(b, "rmsnorm_quant_i8") == (world == 1 ? 0 : kMoeLayers));
        assert(count_op(b, "rmsnorm_quant_i8g") == 0);
        assert(count_op(b, "ar_rmsnorm_quant_i8") == (world == 2 || world == 4 ? kMoeLayers : 0));
        if (world == 1) {
            assert(find_b(b, "junction.q8") == nullptr && find_b(b, "junction.s8") == nullptr);
        }
        assert(count_op(b, "prefetch") == (world > 1 ? 1 : 0));   /* output.weight only; KTQ weights skip prefetch */
        assert(count_op(b, "logits_gemm") == 1);
        /* the post-norms of the join: the two arms', the sum's, in every layer */
        for (const char* w : { "ffn_post_norm1", "ffn_post_norm2", "ffn_post_norm", "ffn_norm_exps", "ffn_norm" })
            assert(find_w(b, std::string("blk.17.") + w + ".weight"));
        assert(find_w(b, "blk.17.ffn_gate_inp.scale"));
        const RecWeight* router = find_w(b, "blk.17.ffn_gate_inp.weight");
        assert(router && router->d.shape[0] == kMoeExperts && router->d.shape[1] == k26.embd);
        const RecWeight* escale = find_w(b, "blk.17.ffn_exp_scale");
        assert(escale && escale->d.shape[0] == kMoeExperts);
        /* the checkpoint's names: each expert a dim-0 slice of the layer's stacked tensor, as arch/gemma4 */
        const RecMap* mg = find_map(b, "blk.0.ffn_gate_up_exps." + std::to_string(base) + ".weight");
        assert(mg && mg->src.size() == 1 && mg->src_index.size() == 1 && mg->src_index[0] == base);
        assert(mg->src[0].find("layers.0.experts.gate_up_proj") != std::string::npos);
        const RecMap* md = find_map(b, "blk.0.ffn_down_exps." + std::to_string(base + 1) + ".weight");
        assert(md && md->src.size() == 1 && md->src_index.size() == 1 && md->src_index[0] == base + 1);
        assert(md->src[0].find("layers.0.experts.down_proj") != std::string::npos);
        assert(find_map(b, "blk.0.ffn_down_exps." + std::to_string(base + NL - 1) + ".weight"));
        assert(find_map(b, "blk.0.ffn_exp_scale") && find_map(b, "blk.0.ffn_gate_inp.scale"));
        /* under EP, experts of another rank are not declared; under width-sharding, every rank declares all */
        assert(!find_map(b, "blk.0.ffn_down_exps." + std::to_string((base + NL) % kMoeExperts) + ".weight") ||
               world == 1 || shard_w);

        const RecOp* gu = find_op(b, "moe_ktq_gate_up");
        const RecOp* dn = find_op(b, "moe_ktq_down");
        assert(pint(gu, "N") == 2 * ffe && pint(gu, "K") == k26.embd);
        assert(pint(gu, "n_expert") == NL && pint(gu, "top_k") == kMoeTop);
        assert(pstr(gu, "dtype") == "2.625" && pstr(gu, "codebook") == "mad");
        assert(pint(gu, "N_odd") == 2 * ffe && pint(gu, "K_odd") == k26.embd);
        assert(pint(gu, "h_rot") == 1 && pint(gu, "a_rot") == 0 && pstr(gu, "glu") == "gelu_tanh");   /* Gemma's gated activation, not silu */
        assert(param(gu, "M")->ival == 1 && param(gu, "M")->ihi == 256);
        assert(pint(dn, "N") == k26.embd && pint(dn, "K") == ffe);
        assert(pint(dn, "n_expert") == NL && pint(dn, "top_k") == kMoeTop);
        assert(pstr(dn, "dtype") == "1.625" && pstr(dn, "codebook") == "mad");
        assert(pint(dn, "N_odd") == k26.embd && pint(dn, "K_odd") == ffe);
        assert(pint(dn, "h_rot") == 1 && pstr(dn, "glu") == "<absent>");   /* down has no activation */

        /* the tables, in the ops' operand order: a class a plane, its half of this rank's experts a run */
        auto tab = [&](const RecOp* op, int i) { return b.weights[op->w[i] - 1].name; };
        const int half = (int)NL / 2;
        assert((int)gu->w.size() == 5 * NL && (int)dn->w.size() == 3 * NL);
        auto gu_at = [&](int q, int t, int j) { return tab(gu, (q * 5 + t) * half + j); };
        auto dn_at = [&](int q, int t, int j) { return tab(dn, (q * 3 + t) * half + j); };
        const std::string gp = "blk.0.ffn_gate_up_exps.", dp = "blk.0.ffn_down_exps.";
        assert(gu_at(0, 0, 0) == gp + std::to_string(base) + ".weight.record");
        assert(gu_at(1, 0, 0) == gp + std::to_string(base + 1) + ".weight.record");
        assert(gu_at(0, 0, half - 1) == gp + std::to_string(base + NL - 2) + ".weight.record");
        assert(gu_at(1, 0, half - 1) == gp + std::to_string(base + NL - 1) + ".weight.record");
        assert(gu_at(0, 1, 0) == gp + std::to_string(base) + ".weight.suh");
        assert(gu_at(0, 2, 0) == gp + std::to_string(base) + ".weight.suh.1");
        assert(gu_at(0, 3, 0) == gp + std::to_string(base) + ".weight.svh");
        assert(gu_at(0, 4, 0) == dp + std::to_string(base) + ".weight.suh");   /* down's suh: h_rot's rotation */
        assert(gu_at(1, 4, 0) == dp + std::to_string(base + 1) + ".weight.suh");
        assert(dn_at(0, 0, 0) == dp + std::to_string(base) + ".weight.record");
        assert(dn_at(1, 0, 0) == dp + std::to_string(base + 1) + ".weight.record");
        assert(dn_at(0, 2, 0) == dp + std::to_string(base) + ".weight.svh");
        const auto& r0 = b.weights[gu->w[0] - 1];
        assert(r0.d.dtype == (uint32_t)RAD_U32 && r0.d.shape[0] == 2 * ffe / 16);
        assert(r0.d.shape[1] == ktqi_row_words(k26.embd, 42));
        assert(r0.d.shard == (shard_w ? RAD_SHARD_ROW : RAD_SHARD_NONE));
        assert(r0.d.n_row_parts == (shard_w ? 2 : 0));
        if (shard_w) assert(r0.d.row_parts[0] == ffe / 16 && r0.d.row_parts[1] == ffe / 16);
        const auto& gu_svh0 = b.weights[gu->w[3 * half] - 1];
        assert(gu_svh0.d.shard == (shard_w ? RAD_SHARD_ROW : RAD_SHARD_NONE));
        assert(gu_svh0.d.n_row_parts == (shard_w ? 2 : 0));
        if (shard_w) assert(gu_svh0.d.row_parts[0] == ffe && gu_svh0.d.row_parts[1] == ffe);
        const auto& d0 = b.weights[dn->w[0] - 1];
        assert(d0.d.shape[0] == k26.embd / 16 && d0.d.shape[1] == ktqi_row_words(ffe, 26));
        assert(d0.d.shard == (shard_w ? RAD_SHARD_COL : RAD_SHARD_NONE));
        const auto& dn_suh0 = b.weights[dn->w[half] - 1];
        assert(dn_suh0.d.shard == (shard_w ? RAD_SHARD_COL : RAD_SHARD_NONE));
        const auto& dn_svh0 = b.weights[dn->w[2 * half] - 1];
        assert(dn_svh0.d.shard == RAD_SHARD_NONE);

        /* the dense arm is the MLP's ktqi pair at this rank's share of 2560, gate_up by rows and down by columns */
        for (const auto& op : b.ops) {
            if (op.op != "ktqi_dense") continue;
            const auto& rec = b.weights[op.w[0] - 1];
            if (rec.name.find("blk.0.ffn_gate_up.") == 0) assert(pint(&op, "N") == 2 * ffr && pint(&op, "K") == k26.embd);
            if (rec.name.find("blk.0.ffn_down.") == 0) assert(pint(&op, "N") == k26.embd && pint(&op, "K") == ffr);
        }

        /* one all-reduce carries both arms: [2T, n_embd]. Attention's is [T, n_embd], and the embedding's the same */
        const long long TE = 256LL * k26.embd;
        assert(count_range_hi(b, "all_reduce", "numel", 2 * TE) == (world > 1 ? kMoeLayers : 0));
        assert(count_range_hi(b, "all_reduce", "numel", TE) == (world > 1 ? kMoeLayers + 1 : 0));
        assert(count_op(b, "all_reduce") == (world > 1 ? 2 * kMoeLayers + 1 : 0));

        /* the buffers: the join's two halves, the routing planes a pass tall, the experts' f16 h and bf16 rows */
        const RecBuf* x = find_b(b, "ff2");
        assert(x && x->d.shape[0] == 2 * 256 && x->d.shape[1] == k26.embd);
        x = find_b(b, "moe_sorted");    assert(x && x->d.shape[0] == 256 * kMoeTop);
        x = find_b(b, "moe_eoff");      assert(x && x->d.shape[0] == NL + 1);
        x = find_b(b, "moe_ecnt");      assert(x && x->d.shape[0] == NL);
        x = find_b(b, "moe_logits");    assert(x && x->d.shape[0] == 256 && x->d.shape[1] == kMoeExperts);
        x = find_b(b, "moe_ktq_h");
        assert(x && x->d.dtype == (uint32_t)RAD_F16 && x->d.shape[0] == 256 * kMoeTop && x->d.shape[1] == ffe);
        x = find_b(b, "moe_edn");       assert(x && x->d.dtype == (uint32_t)RAD_BF16 && x->d.shape[1] == k26.embd);
        printf("  tp %d rank %d (%s): %d experts from %lld, width %lld, dense arm %lld a rank: ok\n",
               world, cs.rank, shard_w ? "width-sharded" : "whole", (int)NL,
               (long long)base, (long long)ffe, (long long)ffr);
    }
    unsetenv("RADIANCE_EXPERTS_WHOLE");
    printf("  -> OK (30 layers at tp 1, 2 width-sharded, 2 forced-EP, and 4 EP: counts, shards, tables, buffers)\n");
}

/* Verify routed step execution across all router paths and lint checks. Tests fused router (<= 64
 * rows), pair router_topk_scatter (<= 128 rows), separate top-k/scatter (> 128 rows), and multi-pass
 * routing (3000 tokens split into 2048 + 952). Checks op counts, routing reports, TP 2/4 all-reduces,
 * and layer scalars. */
void test_moe_step_issues_the_chain_on_every_router_path() {
    printf("[TEST] a routed step issues the dense arm, the routed chain and the join, lint clean...\n");
    struct Case { int world; int rank; int kv_g; };
    const Case cases[] = { { 1, 0, 2 }, { 2, 1, 2 }, { 4, 2, 4 } };
    for (const Case& cs : cases) {
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, cs.kv_g);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, cs.kv_g);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(cs.rank, cs.world);
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        struct Path { int n_tok; int fused, pair, sep; };
        const Path paths[] = { { 4, 1, 0, 0 }, { 64, 1, 0, 0 }, { 100, 0, 1, 0 },
                               { 200, 0, 0, 1 }, { 256, 0, 0, 1 } };
        for (const Path& p : paths) {
            RadBatch batch = p.n_tok <= 4 ? decode_batch() : prefill_batch();
            batch.n_tok = p.n_tok;
            RadCtx c; c.b = &b; c.rank = cs.rank; c.world = cs.world; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty());
            assert(report_lint(lint_step(b, { &c })) == 0);
            int n[18] = {};
            const char* names[] = { "moe_ktq_gate_up", "moe_ktq_down", "router_gemm_topk_scatter",
                                    "router_topk_scatter", "router_topk", "moe_scatter", "expert_scale",
                                    "moe_gather", "gemm_nt", "gelu_mul", "all_reduce", "scale", "rmsnorm",
                                    "add", "ktqi_dense", "moe_ktq_down_gather", "norm_add_norm",
                                    "join_add_scale" };
            for (const std::string& o : issued_ops(b, c))
                for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i) n[i] += o == names[i];
            const bool fused_dng = p.n_tok >= 256;
            assert(n[0] == kMoeLayers && n[6] == kMoeLayers);
            assert(n[1] == (fused_dng ? 0 : kMoeLayers));
            assert(n[7] == (fused_dng ? 0 : kMoeLayers));
            assert(n[15] == (fused_dng ? kMoeLayers : 0));
            assert(n[2] == p.fused * kMoeLayers && n[3] == p.pair * kMoeLayers);
            assert(n[4] == p.sep * kMoeLayers && n[5] == p.sep * kMoeLayers);
            assert(n[8] == (p.fused ? 0 : kMoeLayers));   /* the router GEMM, where it is not fused into the top-k */
            assert(n[9] == kMoeLayers);
            /* At TP2 exact and TP4 (T <= kAr4FoldRows=16), j_am folds attention's all_reduce into
             * ar_rmsnorm_quant_i8; otherwise norm_add_norm folds attention post-norm + add + ffn_norm. */
            const bool j_am_ar = (cs.world == 2) || (cs.world == 4 && p.n_tok <= 16);
            assert(n[10] == (j_am_ar ? kMoeLayers + 1 : cs.world > 1 ? 2 * kMoeLayers + 1 : 0));
            assert(n[11] == 0);   /* join_add_scale folds all 30 layer scalars + next/final norms */
            assert(n[14] == 25 * 6 + 5 * 5);
            assert(n[16] == (j_am_ar ? 0 : kMoeLayers));
            assert(n[17] == kMoeLayers);
            /* SideOps dense-arm interleaving on layer 0:
             * - T = 4 (4 * 8 = 32 < 100): dense gate_up runs after moe_ktq_gate_up, and sh_down_first
             *   (T in [2, 32]) runs dense down before moe_ktq_down.
             * - T = 64 (64 * 8 = 512 >= 100): dense gate_up runs before moe_ktq_gate_up, and
             *   T > 32 runs dense down after moe_ktq_down and before moe_gather. */
            if (p.n_tok == 4 || p.n_tok == 64) {
                int idx_mgu = -1, idx_mdn = -1, idx_mgath = -1, idx_dgu = -1, idx_ddn = -1;
                for (int ii = 0; ii < (int)c.issues.size(); ++ii) {
                    const RecOp* ro = b.op_of(c.issues[ii].op);
                    if (!ro) continue;
                    if (idx_mgu < 0 && ro->op == "moe_ktq_gate_up") idx_mgu = ii;
                    if (idx_mdn < 0 && ro->op == "moe_ktq_down")    idx_mdn = ii;
                    if (idx_mgath < 0 && ro->op == "moe_gather")     idx_mgath = ii;
                    if (ro->op == "ktqi_dense" && !ro->w.empty()) {
                        const std::string& wn = b.weights[ro->w[0] - 1].name;
                        if (idx_dgu < 0 && wn.find("blk.0.ffn_gate_up.") == 0) idx_dgu = ii;
                        if (idx_ddn < 0 && wn.find("blk.0.ffn_down.") == 0)    idx_ddn = ii;
                    }
                }
                assert(idx_mgu >= 0 && idx_mdn > idx_mgu && idx_mgath > idx_mdn &&
                       idx_dgu >= 0 && idx_ddn > idx_dgu);
                if (p.n_tok == 4)  assert(idx_dgu > idx_mgu && idx_ddn > idx_dgu && idx_ddn < idx_mdn);
                if (p.n_tok == 64) assert(idx_dgu < idx_mgu && idx_ddn > idx_mdn && idx_ddn < idx_mgath);
            }
            /* At T = 1 (decode), sh_down_first is false so dense down runs after moe_ktq_down. */
            if (p.n_tok == 4) {
                RadBatch b1 = decode_batch();
                b1.n_tok = 1;
                RadCtx c1; c1.b = &b; c1.rank = cs.rank; c1.world = cs.world; c1.batch = &b1;
                gemma4_ktq::step(&c1, &b1);
                assert(c1.step_fail.empty() && report_lint(lint_step(b, { &c1 })) == 0);
                int idx_mdn = -1, idx_ddn = -1;
                for (int ii = 0; ii < (int)c1.issues.size(); ++ii) {
                    const RecOp* ro = b.op_of(c1.issues[ii].op);
                    if (!ro) continue;
                    if (idx_mdn < 0 && ro->op == "moe_ktq_down") idx_mdn = ii;
                    if (idx_ddn < 0 && ro->op == "ktqi_dense" && !ro->w.empty() &&
                        b.weights[ro->w[0] - 1].name.find("blk.0.ffn_down.") == 0) idx_ddn = ii;
                }
                assert(idx_mdn >= 0 && idx_ddn > idx_mdn);
            }
            /* every layer reported its routing to the stager, once */
            assert((int)c.routed_layers.size() == kMoeLayers);
        }
        if (cs.world == 1) {
            /* a step of 3000 tokens in a deployment of 4096 is two routed passes of 2048 and 952 */
            RadBuilder b2;
            RadBuildCtx big = build_ctx(0, 1);
            big.max_tok = 4096;
            MoeMeta mm2(k26.ff, kMoeWidth, kMoeExperts, 2);
            assert(declare_moe(b2, mm2, big) == RAD_OK);
            const RecOp* gu = find_op(b2, "moe_ktq_gate_up");
            assert(param(gu, "M")->ihi == 2048);
            RadBatch batch = prefill_batch();
            batch.n_tok = 3000;
            RadCtx c; c.b = &b2; c.rank = 0; c.world = 1; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty());
            assert(report_lint(lint_step(b2, { &c })) == 0);
            int n_gu = 0;
            for (const std::string& o : issued_ops(b2, c)) n_gu += o == "moe_ktq_gate_up";
            assert(n_gu == 2 * kMoeLayers);
            assert((int)c.routed_layers.size() == kMoeLayers);   /* reported once, on the last pass */
        }
        printf("  tp %d rank %d: fused, pair and separate router paths lint clean\n", cs.world, cs.rank);
    }
    printf("  -> OK (decode, 64, 100 and 200 rows at tp 1, 2 and 4; two passes at 3000 rows)\n");
}

/* Verify all routed refusals name the offending field and fix: unpadded expert width (704), unpadded
 * dense width (2112 at TP 1 and 2), mixed rates within a layer projection, plain bf16 or missing
 * experts, world sizes that leave fractional or odd expert counts, and assistant heads on a routed
 * trunk. Also verifies the padded container declares cleanly. */
void test_moe_refusals_name_the_field_and_the_fix() {
    printf("[TEST] a routed checkpoint is refused by name: unpadded widths, mixed rates, non-ktqi experts, worlds...\n");
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };

    {   /* an unpadded expert width: 704 is 5.5 groups of 128 */
        fill_moe_container(40, 42, 26, 704);
        MoeMeta mm(k26.ff, 704);
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_SHAPE);
        assert(has(err, "moe_intermediate_size 704") && has(err, "pad the checkpoint first") &&
               has(err, "experts to 768") && has(err, "dense arm to 2560"));
    }
    for (int world : { 1, 2 }) {   /* an unpadded dense arm: 2112 whole, and 1056 a rank at two */
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, 2, 2112);
        MoeMeta mm(2112, kMoeWidth);
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(0, world), &err) == RAD_E_SHAPE);
        assert(has(err, "intermediate_size 2112") && has(err, "pad the checkpoint first"));
        assert(world == 1 || has(err, "1056 a rank"));
    }
    {   /* experts of one layer and projection at different rates: expert 5 of layer 3 is K3
        * where its siblings are K2.625 */
        fill_moe_container(40, 42, 26);
        for (auto& w : g_v3)
            if (w.name == "blk.3.ffn_gate_up_exps.5.weight") w.m = 48;
        MoeMeta mm;
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_DTYPE);
        assert(has(err, "blk.3.ffn_gate_up_exps.5.weight") && has(err, "one rate and codebook") &&
               has(err, "layer 3"));
    }
    {   /* an expert that is a plain bf16 weight, not a ktqi record */
        fill_moe_container(40, 42, 26);
        g_v3.erase(std::remove_if(g_v3.begin(), g_v3.end(),
                                  [](const V3Weight& w) { return w.name == "blk.2.ffn_down_exps.7.weight"; }),
                   g_v3.end());
        MoeMeta mm;
        RadBuilder b;
        b.encs.push_back({ "blk.2.ffn_down_exps.7.weight", rad_enc_plain(RAD_BF16) });
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_DTYPE);
        assert(has(err, "blk.2.ffn_down_exps.7.weight") && has(err, "ktqi"));
    }
    {   /* an expert the builder knows nothing of */
        fill_moe_container(40, 42, 26);
        g_v3.erase(std::remove_if(g_v3.begin(), g_v3.end(),
                                  [](const V3Weight& w) { return w.name == "blk.0.ffn_gate_up_exps.0.weight"; }),
                   g_v3.end());
        MoeMeta mm;
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_DTYPE);
        assert(has(err, "blk.0.ffn_gate_up_exps.0.weight") && has(err, "no encoding"));
    }
    {   /* a container whose experts are not the config's width: the config says 768, the weights 704 */
        fill_moe_container(40, 42, 26, 704);
        MoeMeta mm;   /* config 768 */
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_SHAPE);
        assert(has(err, "blk.0.ffn_gate_up_exps.0.weight") && has(err, "convert the padded checkpoint"));
    }
    {   /* width-sharded TP2 refuses odd expert count (129); EP (RADIANCE_EXPERTS_WHOLE=1) refuses 129 and 130 */
        fill_moe_container(40, 42, 26, kMoeWidth, 4);
        {
            unsetenv("RADIANCE_EXPERTS_WHOLE");
            MoeMeta mm(k26.ff, kMoeWidth, 129);
            RadBuilder b;
            std::string err;
            assert(declare_moe(b, mm, build_ctx(0, 2), &err) == RAD_E_INVAL);
            assert(has(err, "num_experts") && has(err, "even number"));
        }
        setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
        for (int ne : { 129, 130 }) {
            MoeMeta mm(k26.ff, kMoeWidth, ne);
            RadBuilder b;
            std::string err;
            assert(declare_moe(b, mm, build_ctx(0, 2), &err) == RAD_E_INVAL);
            assert(has(err, "num_experts") && has(err, ne == 129 ? "whole experts" : "even number"));
        }
        unsetenv("RADIANCE_EXPERTS_WHOLE");
    }
    {   /* a checkpoint without the routed arm's switch: enable_moe_block is not true, and
         * the build serves routed experts only */
        fill_moe_container(40, 42, 26);
        MoeMeta mm;
        mm.vals[mm.vals.size() - 4] = "false";   /* enable_moe_block */
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_UNSUPPORTED);
        assert(has(err, "enable_moe_block is not true") && has(err, "serves routed experts only") &&
               has(err, "128 experts"));
    }
    {   /* the counts: top_k_experts 0 and past the 128 experts, the fields all named */
        fill_moe_container(40, 42, 26);
        for (const char* tk : { "0", "129" }) {
            MoeMeta mm;
            mm.vals[mm.vals.size() - 1] = tk;   /* top_k_experts */
            RadBuilder b;
            std::string err;
            assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_INVAL);
            assert(has(err, "enable_moe_block with num_experts") && has(err, "top_k_experts") &&
                   has(err, "moe_intermediate_size"));
        }
    }
    {   /* the assistant head over a routed trunk: refused by name when the serve speculates, ignored when it does not */
        fill_moe_container(40, 42, 26);
        MoeMeta mm;
        mm.keys.push_back("draft.architectures");
        mm.vals.push_back("Gemma4AssistantForCausalLM");
        mm.m = make_meta(mm.keys, mm.vals, k26);
        mm.m.n_layers = kMoeLayers; mm.m.n_expert = kMoeExperts; mm.m.n_expert_used = kMoeTop;
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, spec_ctx(0, 1, 3), &err) == RAD_E_UNSUPPORTED);
        assert(has(err, "assistant (MTP) head") && has(err, "routed-expert trunk"));
        RadBuilder b2;
        assert(declare_moe(b2, mm, build_ctx()) == RAD_OK);   /* no speculation: the head is not declared */
    }
    {   /* and the padded container declares, at one rank */
        fill_moe_container(40, 42, 26);
        MoeMeta mm;
        RadBuilder b;
        assert(declare_moe(b, mm, build_ctx()) == RAD_OK);
    }
    printf("  -> OK (unpadded experts and dense arm, mixed rates, plain and missing experts, a wrong width, two worlds, the switch off, the counts, the head)\n");
}

/* The tower's weights on a builder: 0 when no tower is declared. */
int count_v_weights(const RadBuilder& b) {
    int n = 0;
    for (const auto& w : b.weights) n += w.name.rfind("v.", 0) == 0;
    return n;
}

/* Verify the declared vision tower graph beside a trunk. Checks encoder metadata, unique tower maps
 * and weights, source tensor counts (position table sliced twice), and tower op counts added to
 * trunk base counts. */
void assert_tower_graph(RadBuilder& b, int64_t embd, int gemm, int lookup, int act, int fill, int mul,
                        int scat) {
    assert(b.encoder_name == "vision");
    assert(b.encoder.modalities == (RAD_MM_IMAGE | RAD_MM_VIDEO));
    assert(b.encoder.max_patches == kVisP && b.encoder.merge == 4 && b.encoder.patch_dim == 192);
    assert(b.encoder.n_embd == embd && b.encoder.out != 0);
    std::set<std::string> names, wnames;
    std::map<std::string, int> cited;
    int n_maps = 0, n_ws = 0, n_srcs = 0, twice = 0;
    for (const auto& m : b.maps) {
        if (m.declared.rfind("v.", 0) != 0) continue;
        ++n_maps;
        assert(names.insert(m.declared).second);
        for (const auto& s : m.src) ++cited[s];
        n_srcs += (int)m.src.size();
    }
    for (const auto& w : b.weights)
        if (w.name.rfind("v.", 0) == 0) { ++n_ws; assert(wnames.insert(w.name).second); }
    /* the standardiser's two rows, then two layers of ten weights and nine clamp pairs each */
    assert(n_maps == n_ws && n_maps == 6 + 28 * (int)kVisL);
    assert(n_srcs == 6 + 31 * (int)kVisL);   /* the qkv and gate_up concats carry 3 and 2 rows */
    for (const auto& c : cited) twice += c.second == 2;
    assert(twice == 1 && cited["model.vision_tower.patch_embedder.position_embedding_table"] == 2);
    const RecMap* p = find_map(b, "v.patch.weight");
    assert(p && p->src.size() == 1 &&
           p->src[0] == "model.vision_tower.patch_embedder.input_proj.weight");
    const RecMap* qkv = find_map(b, "v.blk.1.qkv");
    assert(qkv && qkv->src.size() == 3 &&
           qkv->src[0].find(".self_attn.q_proj.linear.weight") != std::string::npos &&
           qkv->src[1].find(".self_attn.k_proj.linear.weight") != std::string::npos &&
           qkv->src[2].find(".self_attn.v_proj.linear.weight") != std::string::npos);
    const RecMap* gu = find_map(b, "v.blk.0.gate_up");
    assert(gu && gu->src.size() == 2 && gu->src[0].find(".mlp.gate_proj.linear.weight") != std::string::npos &&
           gu->src[1].find(".mlp.up_proj.linear.weight") != std::string::npos);
    const RecWeight* pw = find_w(b, "v.patch.weight");
    assert(pw && pw->d.shape[0] == 64 && pw->d.shape[1] == 192);
    for (const char* n : { "v.patch.weight", "v.pos_x.weight", "v.pos_y.weight", "v.embed.weight",
                           "v.std_bias", "v.blk.0.qkv", "v.blk.1.down", "v.blk.0.clip0.lo",
                           "v.blk.1.clip8.hi" }) assert(find_w(b, n));
    for (const char* n : { "v.x", "v.h", "v.o", "v.qkv", "v.att", "v.gu", "v.ff", "v.px", "v.py",
                           "v.pool", "v.sb", "v.pn", "v.out" }) assert(find_b(b, n));
    const RecBuf* ob = find_b(b, "v.out");
    assert(ob && ob->d.shape[0] == kVisR && ob->d.shape[1] == embd);
    /* the patch projection, each layer's four gemms and the embed projection; the position table's
     * two lookups; the ops no trunk of this arch declares: the tower's attention and rope, the
     * pooling, the clamps, the standardiser's fill and its two gains; the trunk's media scatter */
    assert(count_op(b, "gemm_nt") == gemm + 2 + 4 * (int)kVisL);
    assert(count_op(b, "embed_lookup") == lookup + 2);
    assert(count_op(b, "act_mul") == act + (int)kVisL);
    assert(count_op(b, "attn_dense") == (int)kVisL && count_op(b, "qk_norm_rope") == (int)kVisL);
    assert(count_op(b, "pool_rows") == 1 && count_op(b, "clamp") == 9 * (int)kVisL);
    assert(count_op(b, "fill") == fill && count_op(b, "mul_weight") == mul);
    assert(count_op(b, "scatter_rows") == scat);
}

/* Verify vision tower declaration on dense 31B and routed 26B-A4B trunks. Checks graceful fallback
 * to text-only when tower keys or max_enc_patches are absent, and checks named refusals for
 * unsupported rotary type, unsupported activation, and zero layers. */
void test_the_media_graph_declares_on_the_dense_and_routed_arms() {
    printf("[TEST] a vision tower declares beside the dense and the routed arm, absent and refused by name...\n");
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };

    {   /* the dense arm: the 31B's fixture, the tower's keys, 1024 patches a pass */
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert_tower_graph(b, k31.embd, 0, 1, 0, 1, 2, 1);
    }
    {   /* the routed arm: the same tower beside the 26B-A4B's chain */
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2, true);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        assert_tower_graph(b, k26.embd, kMoeLayers, 1, 0, 1, 2, 1);
    }
    {   /* a container without the tower's keys is text-only, patches or not */
        fill_container(0, 12, 40);
        RadModelMeta meta = base_meta();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(b.encoder_name.empty() && b.encoder.max_patches == 0);
        assert(count_v_weights(b) == 0 && count_op(b, "scatter_rows") == 0);
    }
    {   /* a tower the deployment serves no patches to stays undeclared: the weights of this arch
         * carry no row probe, so the ctx's bound -- not a container row -- is the gate */
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(b.encoder_name.empty() && count_v_weights(b) == 0);
        assert(count_op(b, "scatter_rows") == 0 && count_op(b, "attn_dense") == 0);
    }
    {   /* the refusals: the two by name, the third by the shape field */
        struct Refusal { const char *rotary, *act, *layers, *needle; int rc; };
        const Refusal cases[] = {
            { "full", "gelu_pytorch_tanh", "2", "'full' rotary", RAD_E_UNSUPPORTED },
            { "default", "silu", "2", "'silu' activation", RAD_E_UNSUPPORTED },
            { "default", "gelu_pytorch_tanh", "0", "vision_config is incomplete", RAD_E_INVAL },
        };
        for (const Refusal& rf : cases) {
            fill_container(0, 12, 40);
            std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
            std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
            with_tower(keys, vals, rf.rotary, rf.act, rf.layers);
            RadModelMeta meta = make_meta(keys, vals);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx();
            ctx.max_enc_patches = kVisP;
            int rc = 0;
            const std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &meta, &ctx); });
            assert(rc == rf.rc && has(err, rf.needle));
            assert(b.encoder_name.empty() && count_v_weights(b) == 0);
        }
    }
    printf("  -> OK (the tower's 62 maps and weights on both arms, the degrades, the refusals by name)\n");
}

/* Verify encoder-only stepping and text-pass media scattering. Confirms an encoder pass issues only
 * tower ops and a text pass scatters media rows on both dense and routed trunks. */
void test_an_encoder_pass_steps_the_tower_and_the_trunk_scatters_the_media_rows() {
    printf("[TEST] an encoder pass runs the tower alone; a text pass scatters the media rows in...\n");

    RadBatch batch{};   /* an encoder pass carries no token rows, no KV, no logits of its own */
    static int32_t coord[4 * 16], cu[3] = { 0, 8, 16 };
    static char pixels[16 * 192 * 2];
    for (int i = 0; i < 16; ++i) {
        coord[i] = i % 4; coord[16 + i] = (i / 4) % 2; coord[32 + i] = 8; coord[48 + i] = 2;
    }
    batch.enc = RAD_MM_IMAGE; batch.enc_n_patch = 16; batch.enc_n_seg = 2;
    batch.enc_coord = coord; batch.enc_cu = cu; batch.enc_pixels = pixels;

    {   /* the routed arm's encoder pass: every tower op issues, and nothing of the trunk's */
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2, true);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
        gemma4_ktq::step(&c, &batch);
        assert(c.step_fail.empty());
        assert(report_lint(lint_step(b, { &c })) == 0);
        const char* const names[] = { "gemm_nt", "rmsnorm", "add", "embed_lookup", "qk_norm_rope",
                                      "attn_dense", "act_mul", "pool_rows", "clamp", "fill",
                                      "mul_weight" };
        int n[16] = {}, total = 0, other = 0;
        for (const std::string& o : issued_ops(b, c)) {
            ++total;
            bool known = false;
            for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i)
                if (o == names[i]) { ++n[i]; known = true; }
            if (!known && o.rfind("ktqi_dense", 0) != 0) ++other;   /* the trunk's ops, tower excepted */
        }
        /* the patch gemm, per layer the qkv/o/gate_up/down four, the embed projection; two lookups;
         * the clamps; the pooling; the standardiser's fill, add and two gains. Nothing else steps. */
        assert(n[0] == 10 && n[1] == 4 * (int)kVisL + 1 && n[2] == 2 * (int)kVisL + 3);
        assert(n[3] == 2 && n[4] == (int)kVisL && n[5] == (int)kVisL && n[6] == (int)kVisL);
        assert(n[7] == 1 && n[8] == 9 * (int)kVisL && n[9] == 1 && n[10] == 2);
        assert(other == 0);   /* no router, no scatter, no logits */
    }
    static int32_t mm_rows[2] = { 3, 7 };
    {   /* the same two image rows on a dense text pass: one scatter into the embedding, and none
         * without media rows */
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        static char emb[2 * (int)k31.embd * 2];
        for (int with_media = 0; with_media < 2; ++with_media) {
            RadBatch p = decode_batch();
            if (with_media) { p.n_mm_rows = 2; p.mm_rows = mm_rows; p.mm_embd = emb; }
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &p;
            gemma4_ktq::step(&c, &p);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int scat = 0;
            for (const std::string& o : issued_ops(b, c)) scat += o == "scatter_rows";
            assert(scat == with_media);
        }
    }
    {   /* the routed arm's text pass: the scatter rides beside the whole routed chain */
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2, true);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        static char emb[2 * (int)k26.embd * 2];
        RadBatch p = decode_batch();
        p.n_mm_rows = 2; p.mm_rows = mm_rows; p.mm_embd = emb;
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &p;
        gemma4_ktq::step(&c, &p);
        assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        int scat = 0, routed = 0;
        for (const std::string& o : issued_ops(b, c)) {
            scat += o == "scatter_rows";
            routed += o == "moe_ktq_gate_up";
        }
        assert(scat == 1 && routed == kMoeLayers);
    }
    printf("  -> OK (the tower alone in an encoder pass; one scatter a text pass, beside the chain)\n");
}

/* Verify E-series per-layer image placeholders wire alongside a vision tower. Checks the pad row
 * slice of the per-layer table and its fill/mul/scatter trio alongside the trunk media scatter. */
void test_the_e_series_image_placeholders_wire_under_a_media_container() {
    printf("[TEST] a ple-bearing container that carries a tower wires its image placeholders...\n");
    fill_e4b(40);
    std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
    std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
    with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
    RadModelMeta meta = make_meta(keys, vals, kE4b);
    meta.n_layers = kE4bLayers;
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_enc_patches = kVisP;
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    /* the tower itself, beside the E4B's branches */
    assert_tower_graph(b, kE4b.embd, 2 * kE4bLayers + 1, 2, kE4bLayers, 2, 3, 2);
    /* the placeholders: the pad row (the 262144-row table's row pad_token_id), its buffer, the trio */
    const RecWeight* pad = find_w(b, "ple_pad_row.weight");
    assert(pad && pad->d.shape[0] == (int64_t)kE4bLayers * 256);
    const RecMap* pm = find_map(b, "ple_pad_row.weight");
    assert(pm && pm->src.size() == 1 &&
           pm->src[0] == "model.language_model.embed_tokens_per_layer.weight" &&
           pm->src_index.size() == 1 && pm->src_index[0] == 0);
    assert(find_b(b, "ple_pad"));
    /* a text pass with two image rows: the trunk's scatter and the placeholder trio's */
    static int32_t mm_rows[2] = { 3, 7 };
    static char emb[2 * (int)kE4b.embd * 2];
    RadBatch batch = decode_batch();
    batch.n_mm_rows = 2; batch.mm_rows = mm_rows; batch.mm_embd = emb;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    gemma4_ktq::step(&c, &batch);
    assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
    int scat = 0, fill = 0, mul = 0;
    for (const std::string& o : issued_ops(b, c)) {
        if (o == "scatter_rows") ++scat; else if (o == "fill") ++fill; else if (o == "mul_weight") ++mul;
    }
    assert(scat == 2 && fill == 1 && mul == 1);
    printf("  -> OK (the pad row, its buffer, the fill/mul/scatter trio, the trunk scatter)\n");
}

/* Verify KtqAq sites on a8g128 dense and routed containers: shared aq_qkv (3 planes sliding,
 * 2 planes global k_eq_v), aq_gu (2 planes), and aq_down (pre=gelu_mul, 1 plane). Checks both
 * prefill (T >= 64), decode (T == 1 xb), and TP2 overlap slices (falling back cleanly to BF16
 * row slices without aq). */
void test_aq_sites_in_dense_and_moe() {
    printf("[TEST] a8g128 dense and routed containers wire KtqAq sites (aq_qkv, aq_gu, gelu_mul aq_down)...\n");
    {   /* Dense 31B geometry (12 layers: 10 sliding, 2 global k_eq_v) */
        fill_container(0, 12, 40);
        std::vector<std::string> akeys;
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        for (const auto& w : g_v3) akeys.push_back("ktq.act." + w.name);
        for (const auto& k : akeys) { keys.push_back(k.c_str()); vals.push_back("a8g128"); }
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_tok = 512;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);

        /* 12 layers x (aq_qkv [int8+xb] + aq_down [int8+xb] + aq_o [int8] + aq_gu [int8]) = 72
         * + sandwich ops: 12 aq_gu [sw+sw_xb] + 11 aq_qkv [sw+sw_xb] = 46 -> 118 ktqi_actq. */
        assert(count_op(b, KTQI_OP_ACTQ) == 118);
        assert(gemma4_ktq::g_model[0].j0.op == 0);
        int gelu_sites = 0, norm_sites = 0, sw_sites = 0, p3 = 0, p2 = 0, p1_none = 0;
        for (const auto& op : b.ops) {
            if (op.op != KTQI_OP_ACTQ || param_s(op, "form") == "xb") continue;
            if (param_s(op, "pre") == "gelu_mul") ++gelu_sites;
            else if (param_i(op, "post") == 1) ++sw_sites;
            else {
                if (param_s(op, "pre") == "rmsnorm") ++norm_sites;
                if (param_i(op, "planes") == 3) ++p3;
                else if (param_i(op, "planes") == 2) ++p2;
                else if (param_i(op, "planes") == 1) ++p1_none;
            }
        }
        /* 10 sliding aq_qkv (3p), 2 global aq_qkv (2p) + 12 aq_gu (2p), 12 aq_o (1p), 12 gelu_mul, 23 sandwich */
        assert(norm_sites == 1 && sw_sites == 23 && p3 == 10 && p2 == 14 && p1_none == 12 && gelu_sites == 12);

        /* T=1 (xb): 36 actq (layer 0 aq_qkv + 23 sandwich junctions + 12 aq_down), only 1 rmsnorm_quant_i8 (j_last);
         * T=8 (2..16 band, n_out=8): 0 actq, 12 standalone gelu_mul, 24 rmsnorm_quant_i8;
         * T=64 (int8_verify 17..128) and T=512 (prefill >= 129) with FV-A3 n_out=2 (prefill_batch):
         * 11 full layers x 4 + last layer (sandwich aq_qkv at T, standalone j_am + gelu_mul + j_last at R=2)
         * = 45 actq, 1 gelu_mul, 2 rmsnorm_quant_i8. */
        for (int T : { 1, 8, 64, 512 }) {
            RadBatch batch = T <= 8 ? decode_batch() : prefill_batch();
            batch.n_tok = T;
            if (T == 8) batch.n_out = 8;
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_aq = 0, n_gelu = 0, n_rq = 0;
            for (const std::string& o : issued_ops(b, c)) {
                n_aq += o == KTQI_OP_ACTQ;
                n_gelu += o == "gelu_mul";
                n_rq += o == "rmsnorm_quant_i8";
            }
            if (T == 1)      assert(n_aq == 36 && n_gelu == 0 && n_rq == 1);
            else if (T == 8) assert(n_aq == 0 && n_gelu == 12 && n_rq == 24);
            else             assert(n_aq == 45 && n_gelu == 1 && n_rq == 2);
        }

        /* TP2 prefill overlap (T=2048, n_out=1 with FV-A3): 11 overlap layers x 2 slices x 4 sites (88)
         * + last layer (aq_qkv at T + aq_down xb at R=1 = 2) = 90 actq; only output.weight prefetches. */
        RadBuilder btp;
        RadBuildCtx ctp = build_ctx(0, 2);
        ctp.max_tok = 4096;
        assert(gemma4_ktq::declare(&btp, &meta, &ctp) == RAD_OK);
        assert(count_op(btp, "prefetch") == 1);
        int pf_ktq = 0;
        for (const auto& op : btp.ops) {
            if (op.op != "prefetch") continue;
            if (btp.weights[op.w[0] - 1].name.find(".record") != std::string::npos) ++pf_ktq;
        }
        assert(pf_ktq == 0);   /* KTQ weights use NT loads; only output.weight prefetches */
        std::vector<int32_t> ov_pos(2048);
        for (int i = 0; i < 2048; ++i) ov_pos[(size_t)i] = i;
        const int32_t out[1] = { 2047 };
        RadBatch ov{};
        ov.phase = RAD_PHASE_PREFILL; ov.n_tok = 2048; ov.n_seq = 1; ov.max_q_len = 2048;
        ov.max_ctx_len = 2048; ov.positions = ov_pos.data(); ov.n_out = 1; ov.out_ids = out;
        RadCtx c; c.b = &btp; c.rank = 0; c.world = 2; c.batch = &ov;
        gemma4_ktq::step(&c, &ov);
        assert(c.step_fail.empty() && report_lint(lint_step(btp, { &c })) == 0);
        int ov_aq = 0, ov_dense_aq = 0;
        for (const auto& is : c.issues) {
            const RecOp* o = btp.op_of(is.op);
            if (!o) continue;
            if (o->op == KTQI_OP_ACTQ) ++ov_aq;
            if (o->op == "ktqi_dense" && is.opd.size() == 7) ++ov_dense_aq;
        }
        assert(ov_aq == 90 && ov_dense_aq == 133);

        /* Mixed act modes in layer 0 (q=a8g128, k/v=f16) keep aq_qkv off cleanly on that layer. */
        {
            std::vector<const char*> mk(std::begin(k_keys), std::end(k_keys));
            std::vector<const char*> mv(std::begin(k_vals), std::end(k_vals));
            mk.push_back("ktq.act.blk.0.attn_q.weight");
            mv.push_back("a8g128");
            RadModelMeta mmeta = make_meta(mk, mv);
            RadBuilder bm;
            RadBuildCtx cm = build_ctx();
            cm.max_tok = 512;
            assert(gemma4_ktq::declare(&bm, &mmeta, &cm) == RAD_OK);
            assert(count_op(bm, KTQI_OP_ACTQ) == 0);
        }
    }

    {   /* Routed 26B-A4B geometry: G4Junction j_ma and j_am are active, so only layer 0 aq_qkv
         * folds rmsnorm directly (single-consumer pre=none aq_gu is off, matching dense Gemma4Mlp). */
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2);
        mm.keys.push_back("ktq.act.*");
        mm.vals.push_back("a8g128");
        mm.m.n_kv = (int)mm.keys.size();
        mm.m.kv_key = mm.keys.data();
        mm.m.kv_val = mm.vals.data();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_tok = 512;
        assert(declare_moe(b, mm, ctx) == RAD_OK);

        int norm_sites = 0, gelu_sites = 0;
        for (const auto& op : b.ops) {
            if (op.op != KTQI_OP_ACTQ || param_s(op, "form") == "xb") continue;
            if (param_s(op, "pre") == "rmsnorm") ++norm_sites;
            if (param_s(op, "pre") == "gelu_mul") ++gelu_sites;
        }
        assert(norm_sites == 2 * kMoeLayers && gelu_sites == kMoeLayers);

        int32_t fake_counts[kMoeExperts] = {};
        for (int T : { 1, 8, 64, 512 }) {
            RadBatch batch = T <= 8 ? decode_batch() : prefill_batch();
            batch.n_tok = T;
            if (T == 8) batch.n_out = 8;
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
            c.route_counts_ptr = fake_counts;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_aq = 0, n_gelu = 0, n_ecnt_buf = 0;
            for (const auto& is : c.issues) {
                const RecOp* o = b.op_of(is.op);
                if (!o) continue;
                n_aq += o->op == KTQI_OP_ACTQ;
                n_gelu += o->op == "gelu_mul";
                if (o->op == "router_gemm_topk_scatter") {
                    assert(is.opd.size() > 8 && is.opd[8].kind == RAD_OPK_BUF);
                    ++n_ecnt_buf;
                } else if (o->op == "router_topk_scatter") {
                    assert(is.opd.size() > 5 && is.opd[5].kind == RAD_OPK_BUF);
                    ++n_ecnt_buf;
                } else if (o->op == "moe_scatter") {
                    assert(is.opd.size() > 3 && is.opd[3].kind == RAD_OPK_BUF);
                    ++n_ecnt_buf;
                }
            }
            assert(n_ecnt_buf == kMoeLayers);
            if (T == 1)      assert(n_aq == 3 * kMoeLayers && n_gelu == 0);
            else if (T == 8) assert(n_aq == 0 && n_gelu == kMoeLayers);
            else             assert(n_aq == 4 * kMoeLayers && n_gelu == 0);
        }

        /* probe() must not advertise assistant draft_depth on routed MoE checkpoints. */
        mm.keys.push_back("draft.architectures");
        mm.vals.push_back("Gemma4AssistantForCausalLM");
        mm.m.n_kv = (int)mm.keys.size();
        mm.m.kv_key = mm.keys.data();
        mm.m.kv_val = mm.vals.data();
        RadArchProbe mp{};
        assert(gemma4_ktq::probe(&mm.m, &mp) == RAD_OK);
        assert(mp.draft_depth == 0);
    }

    {   /* Issue #203: KTQ output.weight (natural sharded and replicated R16 TP2+ head split with
         * decl_ktq_proj_span + all_gather at n_out <= 16, whole fallback at n_out > 16, and no
         * MALL prefetch on NT ktqi output.weight). */
        for (int r16 : { 0, 1 }) {
            fill_container(0, 12, 40);
            RadModelMeta meta = base_meta();
            g_v3.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, meta.n_vocab, k31.embd, r16 });

            /* TP1 */
            RadBuilder b1;
            RadBuildCtx c1 = build_ctx();
            assert(gemma4_ktq::declare(&b1, &meta, &c1) == RAD_OK);
            RadBatch d1 = decode_batch();
            RadCtx s1; s1.b = &b1; s1.rank = 0; s1.world = 1; s1.batch = &d1;
            gemma4_ktq::step(&s1, &d1);
            assert(s1.step_fail.empty() && report_lint(lint_step(b1, { &s1 })) == 0);

            /* TP2: natural rows shard across ranks; R16 replicates whole and splits via row0/rec_rows + all_gather */
            RadBuilder b2;
            RadBuildCtx c2 = build_ctx(0, 2);
            c2.max_out_rows = 32;
            assert(gemma4_ktq::declare(&b2, &meta, &c2) == RAD_OK);
            assert(count_op(b2, "prefetch") == 0);
            const RecBuf* lbuf = find_b(b2, "logits");
            assert(lbuf && lbuf->d.shape[1] == (r16 ? meta.n_vocab : meta.n_vocab / 2));
            assert((find_b(b2, "logits_span") != nullptr) == (r16 != 0));

            /* Decode n_out = 1 (takes span + all_gather when r16 == 1) */
            RadBatch d2 = decode_batch();
            RadCtx s2_dec; s2_dec.b = &b2; s2_dec.rank = 0; s2_dec.world = 2; s2_dec.batch = &d2;
            gemma4_ktq::step(&s2_dec, &d2);
            assert(s2_dec.step_fail.empty() && report_lint(lint_step(b2, { &s2_dec })) == 0);
            int n_ag = 0;
            for (const std::string& o : issued_ops(b2, s2_dec)) n_ag += (o == "all_gather");
            assert(n_ag == (r16 ? 1 : 0));

            /* Wide logit batch n_out = 20 (> KTQI_SPAN_MAX_ROWS = 16 -> falls back to full op_logits) */
            static int32_t out20[20];
            for (int i = 0; i < 20; ++i) out20[i] = i;
            RadBatch d20 = decode_batch();
            d20.n_tok = 20; d20.n_out = 20; d20.out_ids = out20;
            static int32_t pos20[20], tok20[20];
            for (int i = 0; i < 20; ++i) { pos20[i] = i; tok20[i] = i + 1; }
            d20.positions = pos20; d20.token_ids = tok20;
            RadCtx s2_wide; s2_wide.b = &b2; s2_wide.rank = 0; s2_wide.world = 2; s2_wide.batch = &d20;
            gemma4_ktq::step(&s2_wide, &d20);
            assert(s2_wide.step_fail.empty() && report_lint(lint_step(b2, { &s2_wide })) == 0);
            int n_ag_wide = 0;
            for (const std::string& o : issued_ops(b2, s2_wide)) n_ag_wide += (o == "all_gather");
            assert(n_ag_wide == 0);
        }
    }
    printf("  -> OK (dense prefill/decode/TP2-overlap and MoE rmsnorm+gelu_mul AQ sites lint clean)\n");
}

void test_control_vector() {
    printf("[TEST] Control vector (probe.control_vector_ok, !m.b_proj_on junction gate, HcProject declare/step)...\n");
    /* 1. Dense KTQ: probe advertises control_vector_ok = 1; junctions turn off when ctx->cvec is set,
     * and HcProject declares and issues only for l > 0 with non-zero scale. */
    {
        fill_container(0, 12, 40);
        RadModelMeta meta = base_meta();
        RadArchProbe pr{};
        assert(gemma4_ktq::probe(&meta, &pr) == RAD_OK && pr.control_vector_ok == 1);

        std::vector<float> dirs((size_t)(meta.n_layers * meta.n_embd), 0.125f);
        std::vector<float> scales((size_t)meta.n_layers, 0.0f);
        scales[0] = 0.5f;   /* HcProject skips layer <= 0 */
        scales[1] = 1.0f;
        scales[5] = -0.25f;

        RadControlVector cv{};
        cv.dir = dirs.data();
        cv.scales = scales.data();
        cv.n_layers = meta.n_layers;
        cv.n_embd = meta.n_embd;

        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.cvec = &cv;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);

        const RecBuf* pon = find_b(b, "projection_on");
        assert(pon && pon->d.kind == RAD_BUF_DERIVED && std::string(pon->d.derive) == "projection_on_rows");
        assert(count_op(b, "hc_project") == 2);
        assert(count_op(b, "rmsnorm_quant_i8g") == 0);   /* !m.b_proj_on disables residual junctions */
        assert(!gemma4_ktq::g_model[0].fuse);

        for (RadBatch batch : { prefill_batch(), decode_batch() }) {
            batch.control_vector = 1;
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_proj = 0;
            for (const std::string& o : issued_ops(b, c)) n_proj += (o == "hc_project");
            assert(n_proj == 2);
        }
        {
            RadBatch batch = decode_batch();
            batch.control_vector = 0;
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_proj = 0;
            for (const std::string& o : issued_ops(b, c)) n_proj += (o == "hc_project");
            assert(n_proj == 0);
        }
    }

    /* 2. MoE KTQ: probe advertises control_vector_ok = 1 and HcProject declares and steps cleanly. */
    {
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2, true);
        RadArchProbe mp{};
        assert(gemma4_ktq::probe(&mm.m, &mp) == RAD_OK && mp.control_vector_ok == 1);

        std::vector<float> dirs((size_t)(mm.m.n_layers * mm.m.n_embd), 0.125f);
        std::vector<float> scales((size_t)mm.m.n_layers, 0.0f);
        scales[1] = 1.0f;
        RadControlVector cv{};
        cv.dir = dirs.data();
        cv.scales = scales.data();
        cv.n_layers = mm.m.n_layers;
        cv.n_embd = mm.m.n_embd;

        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.cvec = &cv;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        assert(count_op(b, "hc_project") == 1);

        RadBatch batch = decode_batch();
        batch.control_vector = 3;   /* both passes */
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
        gemma4_ktq::step(&c, &batch);
        assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        int n_proj = 0;
        for (const std::string& o : issued_ops(b, c)) n_proj += (o == "hc_project");
        assert(n_proj == 2);
    }

    /* 3. Omni HATS/CAST v3+ steering ONLY (b_proj_on == 0, b_cast_on != 0):
     *    verifies !m.b_proj_on && !m.b_cast_on disables junctions AND sandwich AQ non-vacuously
     *    (with a8g128 active), and disables FV-A3 last-layer elision when CAST hits the final layer. */
    {
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        keys.push_back("ktq.act.*"); vals.push_back("a8g128");
        RadModelMeta meta = make_meta(keys, vals);

        /* Baseline without CAST must have active junctions and/or sandwich AQ so the guard check is non-vacuous. */
        int base_sandwich = 0;
        {
            RadBuilder bb;
            RadBuildCtx bctx = build_ctx();
            assert(gemma4_ktq::declare(&bb, &meta, &bctx) == RAD_OK);
            for (const auto& op : bb.ops) {
                if (op.op == "ktqi_actq") {
                    for (const auto& rp : op.p) {
                        if ((rp.key == "post" || rp.key == "scale") && rp.ival != 0) ++base_sandwich;
                    }
                }
            }
            assert(base_sandwich > 0);
        }

        const int64_t E = meta.n_embd;
        const int64_t n_routes = 2, n_experts = 2, max_slots = 256;
        std::vector<float>   cast_dir((size_t)(meta.n_layers * n_experts * E), 0.1f);
        std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
        std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
        std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);

        RadControlVector cv{};
        cv.n_layers          = meta.n_layers;
        cv.n_embd            = E;
        cv.cast_dir          = cast_dir.data();
        cv.cast_router       = cast_router.data();
        cv.cast_rmap         = cast_rmap.data();
        cv.cast_seq_route    = cast_seq.data();
        cv.cast_router_layer = 2;
        cv.cast_n_routes     = n_routes;
        cv.cast_n_experts    = n_experts;
        cv.cast_max_slots    = max_slots;
        cv.cast_first        = 2;
        cv.cast_last         = meta.n_layers - 1; /* hits final layer -> disables FV-A3 elision */
        cv.cast_min_margin   = 0.05f;
        cv.cast_flags        = 1u;   /* CAST enabled; dir == nullptr -> b_proj_on == 0 */

        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.cvec = &cv;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);

        assert(find_b(b, "projection_on") == nullptr);
        const RecBuf* con = find_b(b, "cast_on");
        assert(con && con->d.kind == RAD_BUF_DERIVED && std::string(con->d.derive) == "cast_on_rows");
        assert(count_op(b, "hc_cast_route") == 1);
        assert(count_op(b, "hc_cast_add") == meta.n_layers - 2);
        /* !m.b_proj_on && !m.b_cast_on MUST disable residual junctions, sandwich AQ, and FV-A3 elision! */
        assert(count_op(b, "rmsnorm_quant_i8") == 0);
        assert(count_op(b, "rmsnorm_quant_i8g") == 0);
        assert(!gemma4_ktq::g_model[0].fuse);
        assert(!gemma4_ktq::g_model[0].fv_on && !gemma4_ktq::g_model[0].fv_kv_only);
        for (const auto& op : b.ops) {
            if (op.op == "ktqi_actq") {
                for (const auto& rp : op.p) {
                    if (rp.key == "post" || rp.key == "scale") assert(rp.ival == 0);
                }
            }
        }

        for (RadBatch batch : { prefill_batch(), decode_batch() }) {
            batch.control_vector = 8;   /* CAST bit */
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_cr = 0, n_ca = 0;
            for (const std::string& o : issued_ops(b, c)) {
                n_cr += (o == "hc_cast_route");
                n_ca += (o == "hc_cast_add");
            }
            assert(n_cr == 1 && n_ca == meta.n_layers - 2);
        }
        {
            RadBatch batch = decode_batch();
            batch.control_vector = 0;
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_cr = 0, n_ca = 0;
            for (const std::string& o : issued_ops(b, c)) {
                n_cr += (o == "hc_cast_route");
                n_ca += (o == "hc_cast_add");
            }
            assert(n_cr == 0 && n_ca == 0);
        }
    }

    printf("  -> OK (dense + MoE control_vector_ok, !m.b_proj_on && !m.b_cast_on junction/sandwich gate, HcProject/HcCastRoute/HcCastAdd)\n");
}

void test_shape_probe_preserves_live_slot() {
    printf("[TEST] probe reports shape_probe_ok=0 (matching stock gemma4) and shape_probe declare does not clobber live g_model[0]...\n");
    fill_container(0, 12, 40);
    RadModelMeta meta = base_meta();
    RadArchProbe p{};
    assert(gemma4_ktq::probe(&meta, &p) == RAD_OK);
    assert(p.shape_probe_ok == 0);

    RadBuilder b0{};
    RadBuildCtx c0 = build_ctx();
    assert(gemma4_ktq::declare(&b0, &meta, &c0) == RAD_OK);

    /* Run shape_probe with E4B metadata against slot 0; g_model[0] must remain the 31B model. */
    fill_e4b(40);
    RadModelMeta em = e4b_meta();
    RadBuilder bp{};
    RadBuildCtx cp = build_ctx();
    cp.shape_probe = 1;
    assert(gemma4_ktq::declare(&bp, &em, &cp) == RAD_OK);
    assert(gemma4_ktq::g_model[0].g.n_embd == k31.embd);
    run_step(b0, decode_batch(), 70);
    printf("  -> OK\n");
}

void test_dflash2_draft_coupling() {
    printf("[TEST] DFlash2 --draft-coupling on, combined --draft-tree + --draft-coupling on, and coupling refusals...\n");
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };
    struct Df2Meta {
        std::vector<const char*> keys, vals;
        RadModelMeta m{};
        Df2Meta(const char* block_size, const char* rank, const char* top_k) {
            keys.assign(std::begin(k_keys), std::end(k_keys));
            vals.assign(std::begin(k_vals), std::end(k_vals));
            const char* dk[] = {
                "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
                "draft.num_attention_heads", "draft.num_key_value_heads", "draft.intermediate_size",
                "draft.rms_norm_eps", "draft.rope_theta", "draft.hidden_size", "draft.vocab_size",
                "draft.block_size", "draft.selector_rank", "draft.selector_top_k",
                "draft.mask_token_id", "draft.aux_hidden_state_layer_ids", "draft.layer_types",
                "draft.sliding_window", "draft.sliding_window_non_causal", "draft.conv_kernel_size",
                "draft.conv_group_size",
            };
            const char* dv[] = {
                "[\"DFlash2DraftModel\"]", "2", "128", "32", "8", "10752", "1e-06", "1000000", "5376",
                "262144", block_size, rank, top_k, "4", "[1, 6, 12]",
                "[\"sliding_attention\", \"sliding_attention\"]", "2048", "1", "2", "16",
            };
            for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) {
                keys.push_back(dk[i]);
                vals.push_back(dv[i]);
            }
            m = make_meta(keys, vals);
        }
    };

    /* 1. DFlash2 with --draft-coupling on and combined --draft-tree + --draft-coupling on:
     *    m.tree is cleared before declare_dflash2, dc.q_temp == 0.6, couple_draws & couple_state
     *    are PERSIST RAD_U32 buffers, dflash_couple_propose is declared and issued after
     *    dflash_select, and no dflash_tree / parents buffer is declared. */
    for (int with_tree : { 0, 1 }) {
        fill_container(0, 12, 64);
        Df2Meta dfm("8", "256", "16");
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        ctx.draft_coupling = 1;
        ctx.draft_tree = with_tree;
        assert(gemma4_ktq::declare(&b, &dfm.m, &ctx) == RAD_OK);
        assert(b.drafter_name == "dflash2" && (int)b.drafter.kind == (int)RAD_DRAFT_BLOCK);
        assert(b.drafter.depth == 7 && (int)b.drafter.block == 8 && b.drafter.proposal_pitch == 7);
        assert(!gemma4_ktq::g_model[0].tree);
        assert(b.drafter_parents == 0 && b.drafter_short == 0);
        assert(count_op(b, "dflash_tree") == 0);
        assert(count_op(b, "dflash_couple_propose") == 1);
        const RecOp* cop = find_op(b, "dflash_couple_propose");
        assert(cop && param_d(*cop, "q_temp") == 0.6 && param_i(*cop, "steps") == 7 &&
               param_i(*cop, "top_k") == 16 && param_i(*cop, "rank") == 256);

        const RecBuf* draws = find_b(b, "mtp_couple_draws");
        const RecBuf* state = find_b(b, "mtp_couple_state");
        assert(draws && draws->d.dtype == RAD_U32 && draws->d.kind == RAD_BUF_PERSIST &&
               draws->d.shape[0] == ctx.max_seqs && draws->d.shape[1] == (int64_t)RAD_MTP_COUPLE_DRAW_WORDS);
        assert(state && state->d.dtype == RAD_U32 && state->d.kind == RAD_BUF_PERSIST &&
               state->d.shape[0] == 7 && state->d.shape[1] == ctx.max_seqs &&
               state->d.shape[2] == (int64_t)RAD_MTP_COUPLE_STATE_WORDS);

        if (with_tree) {
            bool saw_note = false;
            for (const std::string& n : b.notes)
                if (has(n, "--draft-coupling") && has(n, "chain")) saw_note = true;
            assert(saw_note);
        }

        /* Step decode, DFlash2 context pass (-1), and DFlash2 query pass (1), linted together. */
        static int32_t seq_ids[1] = { 0 };
        static int32_t q_tok[8] = { 1, 4, 4, 4, 4, 4, 4, 4 };
        static int32_t q_pos[8] = { 10, 11, 12, 13, 14, 15, 16, 17 };
        static int32_t q_out[7] = { 1, 2, 3, 4, 5, 6, 7 };
        RadBatch bd = decode_batch();
        bd.n_tok = 1; bd.n_seq = 1; bd.n_out = 1; bd.seq_ids = seq_ids;
        RadBatch bc = bd;
        bc.draft_pass = -1;
        RadBatch bq{};
        bq.phase = RAD_PHASE_DECODE;
        bq.draft_pass = 1;
        bq.n_tok = 8;
        bq.n_seq = 1;
        bq.max_q_len = 8;
        bq.max_ctx_len = 100;
        bq.token_ids = q_tok;
        bq.positions = q_pos;
        bq.n_out = 7;
        bq.out_ids = q_out;
        bq.seq_ids = seq_ids;

        RadCtx cd, cc, cq;
        for (auto [c, bt] : { std::pair<RadCtx*, RadBatch*>{ &cd, &bd },
                              { &cc, &bc },
                              { &cq, &bq } }) {
            c->b = &b; c->rank = 0; c->world = 1; c->batch = bt;
            gemma4_ktq::step(c, bt);
            assert(c->step_fail.empty());
        }
        assert(report_lint(lint_step(b, { &cd, &cc, &cq })) == 0);
        int sel_at = -1, cop_at = -1;
        const std::vector<std::string> q_ops = issued_ops(b, cq);
        for (size_t i = 0; i < q_ops.size(); ++i) {
            if (q_ops[i] == "dflash_select") sel_at = (int)i;
            if (q_ops[i] == "dflash_couple_propose") cop_at = (int)i;
        }
        assert(sel_at >= 0 && cop_at > sel_at);
    }

    /* 2. Missing dflash_couple_propose op is refused with RAD_E_UNSUPPORTED without calling rad_decl_op. */
    {
        fill_container(0, 12, 64);
        Df2Meta dfm("8", "256", "16");
        RadBuilder b;
        b.undeclared.insert("dflash_couple_propose");
        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        ctx.draft_coupling = 1;
        int rc = 0;
        const std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &dfm.m, &ctx); });
        assert(rc == RAD_E_UNSUPPORTED && has(err, "dflash_couple_propose"));
        assert(b.asked_undeclared.empty());
    }

    /* 3. Coupled walk bounds: rounds > RAD_MTP_COUPLE_MAX_ROUNDS, top_k > RAD_DFLASH_COUPLE_MAX_K,
     *    rank % RAD_DFLASH_EDGE_PARTS != 0, and rank > RAD_DFLASH_COUPLE_MAX_R are all refused. */
    {
        struct Bad { int max_spec; const char *bs, *rank, *top_k; };
        const Bad bads[] = {
            { 31, "32", "256", "16" },   /* steps 31 > RAD_MTP_COUPLE_MAX_ROUNDS (15) */
            { 7,  "8",  "256", "64" },   /* sel_topk 64 > RAD_DFLASH_COUPLE_MAX_K (32) */
            { 7,  "8",  "12",  "16" },   /* sel_rank 12 % RAD_DFLASH_EDGE_PARTS (8) != 0 */
            { 7,  "8",  "1024", "16" },  /* sel_rank 1024 > RAD_DFLASH_COUPLE_MAX_R (512) */
        };
        for (const Bad& bd : bads) {
            fill_container(0, 12, 64);
            Df2Meta dfm(bd.bs, bd.rank, bd.top_k);
            RadBuilder b;
            RadBuildCtx ctx = spec_ctx(0, 1, bd.max_spec);
            ctx.draft_coupling = 1;
            int rc = 0;
            const std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &dfm.m, &ctx); });
            assert(rc == RAD_E_UNSUPPORTED && has(err, "--draft-coupling on"));
        }
    }
    /* 4. Optional DFlash2 fused probes (such as 4-tap-only dflash_conv_quant_fp8 refused on 2-tap
     *    models) must use RAD_OP_OPT so refusal leaves zero non-optional unresolved device bands
     *    and falls back to unfused dflash_conv cleanly. */
    {
        fill_container(0, 12, 64);
        Df2Meta dfm("8", "256", "16");
        RadBuilder b;
        b.refuse.insert("dflash_conv_quant_fp8");
        b.refuse.insert("dflash_conv_had_quant_i8g");
        b.refuse.insert("dflash_conv_add_rmsnorm");
        b.refuse.insert("add_rmsnorm");
        b.refuse.insert("qkv_norm_rope_kv_store");
        b.refuse.insert("rmsnorm_quant_fp8");
        b.refuse.insert("gated_quant_fp8");
        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        assert(gemma4_ktq::declare(&b, &dfm.m, &ctx) == RAD_OK);
        bool saw_refused_conv = false;
        for (const RecOp& r : b.ops) {
            if (!r.resolved) {
                assert(r.optional);
                if (r.op == "dflash_conv_quant_fp8" || r.op == "dflash_conv_add_rmsnorm")
                    saw_refused_conv = true;
            }
        }
        assert(saw_refused_conv);
        assert(count_op(b, "dflash_conv") > 0);
    }
    printf("  -> OK (DFlash2 coupled declare/step, --draft-tree override, missing op, bounds, and RAD_OP_OPT fallback)\n");
}

void test_draft_coupling_refused_on_assistant_and_dflash1() {
    printf("[TEST] --draft-coupling on is refused cleanly on assistant head and DFlash1...\n");
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };

    /* 1. Assistant head (Gemma4Head) refuses --draft-coupling on when speculating, allows max_spec == 0. */
    {
        fill_container(0, 12, 64);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        const char* dk[] = {
            "draft.architectures", "draft.hidden_size", "draft.backbone_hidden_size",
            "draft.num_hidden_layers", "draft.num_attention_heads", "draft.num_key_value_heads",
            "draft.num_global_key_value_heads", "draft.head_dim", "draft.global_head_dim",
            "draft.intermediate_size", "draft.sliding_window", "draft.vocab_size",
            "draft.rms_norm_eps", "draft.rope_parameters.sliding_attention.rope_theta",
            "draft.rope_parameters.full_attention.rope_theta",
            "draft.rope_parameters.full_attention.partial_rotary_factor", "draft.layer_types",
        };
        const char* dv[] = {
            "Gemma4AssistantForCausalLM", "1024", "5376", "4", "32", "16", "4", "256", "512", "4096",
            "1024", "262144", "1e-06", "10000", "1000000", "0.25",
            "sliding_attention sliding_attention sliding_attention full_attention",
        };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
        RadModelMeta meta = make_meta(keys, vals);

        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 1, 3);
        ctx.draft_coupling = 1;
        int rc = 0;
        const std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &meta, &ctx); });
        assert(rc == RAD_E_UNSUPPORTED && has(err, "--draft-coupling on") && has(err, "assistant head"));

        RadBuilder b0;
        RadBuildCtx ctx0 = build_ctx();
        ctx0.draft_coupling = 1;
        assert(gemma4_ktq::declare(&b0, &meta, &ctx0) == RAD_OK);
    }

    /* 2. DFlash1 refuses --draft-coupling on when speculating, allows max_spec == 0. */
    {
        fill_container(0, 12, 64);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        const char* dk[] = {
            "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
            "draft.num_attention_heads", "draft.num_key_value_heads", "draft.intermediate_size",
            "draft.rms_norm_eps", "draft.rope_theta", "draft.hidden_size", "draft.vocab_size",
            "draft.block_size", "draft.dflash_config.target_layer_ids",
            "draft.dflash_config.mask_token_id", "draft.layer_types", "draft.sliding_window",
        };
        const char* dv[] = {
            "[\"DFlashDraftModel\"]", "5", "128", "64", "8", "10752", "1e-06", "1000000", "5376",
            "262144", "16", "[1, 5, 9]", "4",
            "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
            "\"full_attention\"]", "2048",
        };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
        RadModelMeta meta = make_meta(keys, vals);

        RadBuilder b;
        dflash_encs(b);
        RadBuildCtx ctx = spec_ctx(0, 1, 15);
        ctx.draft_coupling = 1;
        int rc = 0;
        const std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &meta, &ctx); });
        assert(rc == RAD_E_UNSUPPORTED && has(err, "--draft-coupling on") && has(err, "DFlash (v1)"));

        RadBuilder b0;
        dflash_encs(b0);
        RadBuildCtx ctx0 = build_ctx();
        ctx0.draft_coupling = 1;
        assert(gemma4_ktq::declare(&b0, &meta, &ctx0) == RAD_OK);
    }
    printf("  -> OK (assistant head and DFlash1 refuse --draft-coupling on with RAD_E_UNSUPPORTED)\n");
}

/* M7: G4TokTable refuses unrecognized weight encodings with RAD_E_DTYPE and refuses
 * quantised tables on non-bf16 deployments with RAD_E_UNSUPPORTED. */
void test_m7_tok_table_refusals() {
    printf("[TEST] M7 G4TokTable refuses unrecognized encodings (RAD_E_DTYPE) and non-bf16 deploy (RAD_E_UNSUPPORTED)...\n");
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };
    {
        fill_container(0, 12, 64);
        RadBuilder b;
        b.encs.push_back({ "token_embd.weight", rad_enc_plain(RAD_F16) });
        RadModelMeta meta = base_meta();
        RadBuildCtx ctx = build_ctx();
        int rc = 0;
        const std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &meta, &ctx); });
        assert(rc == RAD_E_DTYPE && has(err, "token_embd") && has(err, "refused at load"));
    }
    {
        fill_e4b(40);
        RadBuilder b;
        b.encs.push_back({ "ple_token_embd.weight", rad_enc_affine(RAD_I8, RAD_F16, 1, 128) });
        RadModelMeta meta = e4b_meta();
        RadBuildCtx ctx = build_ctx();
        int rc = 0;
        const std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &meta, &ctx); });
        assert(rc == RAD_E_DTYPE && has(err, "ple_token_embd") && has(err, "refused at load"));
    }
    printf("  -> OK (G4TokTable RAD_E_DTYPE refusals verified)\n");
}

/* M7: non-KTQ Gemma4Moe dense-arm scratch buffers (q8, s8, a16) are registered via
 * rad_buf_concurrent so SideOps overlap never aliases routed transients. */
void test_m7_moe_non_ktq_dense_arm_concurrent() {
    printf("[TEST] M7 non-KTQ Gemma4Moe dense-arm q8/s8/a16 mark rad_buf_concurrent...\n");
    for (int mode : { 0, 1 }) {   /* 0: w4a8 (q8, s8); 1: asymmetric i4 (q8, s8, a16) */
        fill_moe_container(40, 42, 26);
        g_v3.erase(std::remove_if(g_v3.begin(), g_v3.end(), [](const V3Weight& w) {
            return w.name.find(".ffn_gate_up.") != std::string::npos ||
                   w.name.find(".ffn_down.") != std::string::npos;
        }), g_v3.end());
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2);
        RadBuilder b;
        RadEncoding a4{};
        rad_enc_clear(&a4);
        rad_enc_copy_str(a4.scheme, "affine");
        rad_enc_add_plane(&a4, "codes", RAD_U4, 1, 1);
        rad_enc_add_plane(&a4, "scale", RAD_F16, 1, 128);
        rad_enc_add_plane(&a4, "zero", RAD_U8, 1, 128);
        const RadEncoding w4 = mode == 0 ? rad_enc_affine(RAD_I4, RAD_F16, 1, 128) : a4;
        for (int l = 0; l < kMoeLayers; ++l) {
            b.encs.push_back({ "blk." + std::to_string(l) + ".ffn_gate_up.weight", w4 });
            b.encs.push_back({ "blk." + std::to_string(l) + ".ffn_down.weight", w4 });
        }
        RadBuildCtx ctx = build_ctx();
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        std::set<rad_buf> conc(b.concurrent.begin(), b.concurrent.end());
        for (int l = 0; l < kMoeLayers; ++l) {
            const std::string p = "blk." + std::to_string(l);
            for (const std::string& suf : { ".ffn_gate_up.q8", ".ffn_gate_up.s8",
                                            ".ffn_down.q8", ".ffn_down.s8" }) {
                const int bid = buf_named(b, (p + suf).c_str());
                assert(bid > 0 && conc.count((rad_buf)bid) == 1);
            }
            if (mode == 1) {
                for (const std::string& suf : { ".ffn_gate_up.a16", ".ffn_down.a16" }) {
                    const int bid = buf_named(b, (p + suf).c_str());
                    assert(bid > 0 && conc.count((rad_buf)bid) == 1);
                }
            }
        }
        RadBatch bd = decode_batch(), bp = prefill_batch();
        bd.n_tok = 4; bp.n_tok = 64;
        for (RadBatch bt : { bd, bp }) {
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &bt;
            gemma4_ktq::step(&c, &bt);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        }
    }
    printf("  -> OK (w4a8 and a4 dense arms register q8/s8/a16 rad_buf_concurrent and lint clean)\n");
}

/* M7: 26B-A4B MoE + DFlash1 at TP1 & TP2 step + lint_step, RADIANCE_EXPERTS_WHOLE=1
 * step + lint_step, and weight_prefetch_off = 1 gating on MoE and DFlash2. */
void test_m7_moe_dflash1_and_whole_ep() {
    printf("[TEST] M7 26B-A4B + DFlash1 TP1/TP2, RADIANCE_EXPERTS_WHOLE=1 step/lint, and weight_prefetch_off...\n");
    for (int world : { 1, 2 }) {
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, 2);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2);
        const char* dk[] = {
            "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
            "draft.num_attention_heads", "draft.num_key_value_heads", "draft.intermediate_size",
            "draft.rms_norm_eps", "draft.rope_theta", "draft.hidden_size", "draft.vocab_size",
            "draft.block_size", "draft.dflash_config.target_layer_ids",
            "draft.dflash_config.mask_token_id", "draft.layer_types", "draft.sliding_window",
        };
        const char* dv[] = {
            "[\"DFlashDraftModel\"]", "5", "128", "32", "8", "10752", "1e-06", "1000000", "2816",
            "262144", "16", "[1, 10, 20]", "4",
            "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
            "\"full_attention\"]", "2048",
        };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) {
            mm.keys.push_back(dk[i]); mm.vals.push_back(dv[i]);
        }
        mm.m = make_meta(mm.keys, mm.vals, k26);
        mm.m.n_layers = kMoeLayers; mm.m.n_expert = kMoeExperts; mm.m.n_expert_used = kMoeTop;

        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            dflash_encs(b);
            RadBuildCtx ctx = spec_ctx(rank, world, 15);
            assert(declare_moe(b, mm, ctx) == RAD_OK);
            assert(b.drafter_name == "dflash" && gemma4_ktq::g_model[0].n_taps == 3);
            assert(count_op(b, "prefetch") == (world > 1 ? 1 : 0));   /* output.weight only */
            assert(dflash_step_and_passes(b, rank, world) == 3);
        }
    }

    /* RADIANCE_EXPERTS_WHOLE=1 step() + lint_step() at TP2 (decode T=4 and prefill T=200). */
    setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
    for (int rank : { 0, 1 }) {
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, 2);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(rank, 2);
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        for (int T : { 4, 200 }) {
            RadBatch bt = T == 4 ? decode_batch() : prefill_batch();
            bt.n_tok = T;
            RadCtx c; c.b = &b; c.rank = rank; c.world = 2; c.batch = &bt;
            gemma4_ktq::step(&c, &bt);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        }
    }
    unsetenv("RADIANCE_EXPERTS_WHOLE");

    /* weight_prefetch_off = 1 suppresses prefetch on both MoE and DFlash2 at TP2. */
    {
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, 2);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.weight_prefetch_off = 1;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        assert(count_op(b, "prefetch") == 0);
    }
    {
        fill_container(0, 12, 64);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        const char* dk[] = {
            "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
            "draft.num_attention_heads", "draft.num_key_value_heads", "draft.intermediate_size",
            "draft.rms_norm_eps", "draft.rope_theta", "draft.hidden_size", "draft.vocab_size",
            "draft.block_size", "draft.selector_rank", "draft.selector_top_k",
            "draft.mask_token_id", "draft.aux_hidden_state_layer_ids", "draft.layer_types",
            "draft.sliding_window", "draft.sliding_window_non_causal", "draft.conv_kernel_size",
            "draft.conv_group_size",
        };
        const char* dv[] = {
            "[\"DFlash2DraftModel\"]", "2", "128", "32", "8", "10752", "1e-06", "1000000", "5376",
            "262144", "8", "256", "16", "4", "[1, 6, 12]",
            "[\"sliding_attention\", \"sliding_attention\"]", "2048", "1", "2", "16",
        };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
        RadModelMeta meta = make_meta(keys, vals);
        for (int off : { 0, 1 }) {
            RadBuilder b;
            RadBuildCtx ctx = spec_ctx(0, 2, 7);
            ctx.weight_prefetch_off = off;
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            assert(off ? (count_op(b, "prefetch") == 0) : (count_op(b, "prefetch") > 0));
        }
    }
    printf("  -> OK (MoE+DFlash1 TP1/TP2, RADIANCE_EXPERTS_WHOLE=1 step/lint, weight_prefetch_off)\n");
}

/* M7: standalone draft_tree = 1, bidirectional vision attention, max_out_rows, kv_cache_dtype
 * (i8 / i4r), Gemma4Audio, and Gemma4UnifiedVision coverage. */
void test_m7_hardening_and_coverage() {
    printf("[TEST] M7 draft_tree, bidirectional vision, max_out_rows, i8/i4r KV, audio, unified vision...\n");
    /* 1. Standalone draft_tree = 1 on DFlash2 enables m.tree and trunk tree attention ops. */
    {
        fill_container(0, 12, 64);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        const char* dk[] = {
            "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
            "draft.num_attention_heads", "draft.num_key_value_heads", "draft.intermediate_size",
            "draft.rms_norm_eps", "draft.rope_theta", "draft.hidden_size", "draft.vocab_size",
            "draft.block_size", "draft.selector_rank", "draft.selector_top_k",
            "draft.mask_token_id", "draft.aux_hidden_state_layer_ids", "draft.layer_types",
            "draft.sliding_window", "draft.sliding_window_non_causal", "draft.conv_kernel_size",
            "draft.conv_group_size",
        };
        const char* dv[] = {
            "[\"DFlash2DraftModel\"]", "2", "128", "32", "8", "10752", "1e-06", "1000000", "5376",
            "262144", "8", "256", "16", "4", "[1, 6, 12]",
            "[\"sliding_attention\", \"sliding_attention\"]", "2048", "1", "2", "16",
        };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        ctx.draft_tree = 1;
        ctx.draft_coupling = 0;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(gemma4_ktq::g_model[0].tree);
        assert(b.drafter_parents != 0);
        assert(count_op(b, "dflash_tree") == 1);
    }

    /* 2. use_bidirectional_attention = "vision" + max_out_rows + kv_cache_dtype i8/i4r/i6r (served). */
    struct KvCase { int dt; const char* name; bool ok; };
    for (const KvCase kdt : { KvCase{ RAD_I8, "i8", true }, KvCase{ RAD_I4R, "i4r", true },
                              KvCase{ RAD_I6R, "i6r", true } }) {
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        keys.push_back("use_bidirectional_attention"); vals.push_back("vision");
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        ctx.max_out_rows = 32;
        ctx.kv_dtype = kdt.dt;
        std::string err;
        int rc = 0;
        err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &meta, &ctx); });
        if (kdt.ok) {
            assert(rc == RAD_OK);
            assert(gemma4_ktq::g_model[0].bidi);
            int bidi_ops = 0;
            for (const auto& op : b.ops)
                if (op.op == "attn_paged" && param_i(op, "causal") == 0) ++bidi_ops;
            assert(bidi_ops == 10);   /* 10 sliding layers bidirectional; 2 global causal */
            const RecBuf* hout = find_b(b, "h_out");
            const RecBuf* lg   = find_b(b, "logits");
            assert(hout && hout->d.shape[0] == 32 && lg && lg->d.shape[0] == 32);
            assert((int)b.kv_groups.size() == 2);
            for (const auto& kg : b.kv_groups) assert(kg.d.dtype == (uint32_t)kdt.dt);
            int saw_attn_kv = 0;
            for (const auto& op : b.ops)
                if (op.op == "attn_paged" && pstr(&op, "kv_dtype") == kdt.name) ++saw_attn_kv;
            assert(saw_attn_kv > 0);
        }
    }
    /* Negative control: non-power-of-2 head_dim (192) must be rejected for i4r/i6r. */
    for (int bad_dt : { (int)RAD_I4R, (int)RAD_I6R }) {
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        for (size_t i = 0; i < keys.size(); ++i)
            if (std::strcmp(keys[i], "global_head_dim") == 0) vals[i] = "192";
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.kv_dtype = bad_dt;
        int rc = 0;
        std::string err = stderr_of([&] { rc = gemma4_ktq::declare(&b, &meta, &ctx); });
        assert(rc == RAD_E_UNSUPPORTED);
        assert(err.find("power-of-2") != std::string::npos);
        assert(b.kv_groups.empty());
    }

    /* 3. Gemma4Audio (E4B audio conformer) + Gemma4UnifiedVision (12B unified vision embedder). */
    {
        fill_e4b(40);
        std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
        std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
        const char* ak[] = {
            "audio_config.model_type", "audio_config.hidden_size", "audio_config.num_attention_heads",
            "audio_config.output_proj_dims", "audio_config.attention_chunk_size",
            "audio_config.attention_context_left", "audio_config.attention_context_right",
            "audio_config.attention_logit_cap", "audio_config.rms_norm_eps",
            "audio_config.num_hidden_layers", "audio_config.conv_kernel_size",
            "audio_config.residual_weight", "audio_config.hidden_act",
            "audio_config.subsampling_conv_channels", "processor.feature_extractor.feature_size",
        };
        const char* av[] = {
            "gemma4_audio", "1024", "8", "2560", "12", "13", "0", "50", "1e-06", "2", "5", "0.5",
            "silu", "128 32", "128",
        };
        for (size_t i = 0; i < sizeof ak / sizeof ak[0]; ++i) { keys.push_back(ak[i]); vals.push_back(av[i]); }
        RadModelMeta meta = make_meta(keys, vals, kE4b);
        meta.n_layers = kE4bLayers;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_audio_frames = 3000;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert((b.audio_encoder.modalities & RAD_MM_AUDIO) != 0);
        assert(find_w(b, "a.out.w") != nullptr);
    }
    {
        fill_container(0, 12, 40, 1, k12);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        vals[2] = "1";
        const char* uk[] = {
            "vision_config.model_type", "vision_config.mm_embed_dim", "vision_config.mm_posemb_size",
            "vision_config.model_patch_size", "vision_config.output_proj_dims",
            "vision_config.rms_norm_eps",
        };
        const char* uv[] = { "gemma4_unified_vision", "1152", "1024", "16", "1152", "1e-06" };
        for (size_t i = 0; i < sizeof uk / sizeof uk[0]; ++i) { keys.push_back(uk[i]); vals.push_back(uv[i]); }
        RadModelMeta meta = make_meta(keys, vals, k12);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert((b.encoder.modalities & RAD_MM_IMAGE) != 0);
        assert(find_w(b, "v.in.weight") != nullptr && find_w(b, "v.embed.weight") != nullptr);
    }
    printf("  -> OK (draft_tree, bidirectional vision, max_out_rows, i8/i4r KV, audio, unified vision)\n");
}

/* Issue #198 fast wins: skip KTQ prefetches, gate junction op_ar on exact wire (wht6),
 * unlock TP4 4-rank ar_rmsnorm_quant_i8, use attn_paged_qrow for global h512 layers (and
 * attn_paged_qrow_tree when unfused), and fuse layer L-1 tail + op_final via j_last. */
void test_fast_wins_tp2_wht6_tp4_h512_qrow_and_j_last() {
    printf("[TEST] Issue #198: KTQ prefetch off, TP2 wht6 & TP4 AR junctions, h512 qrow, j_last...\n");
    fill_container(0, 12, 64);
    RadModelMeta meta = base_meta();

    /* 1. Unfused global h512 layers use attn_paged_qrow (2 global, 10 sliding attn_paged). */
    {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(count_op(b, "attn_paged_qrow") == 2);
        assert(count_op(b, "attn_paged") == 10);
        const RecBuf* js = find_b(b, "junction.s8");
        assert(js && js->d.shape[1] == 1);
        RadBatch bt = decode_batch();
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &bt;
        gemma4_ktq::step(&c, &bt);
        assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        int n_qrow = 0, n_junc = 0, n_final_norm = 0, n_scale = 0;
        for (const std::string& o : issued_ops(b, c)) {
            n_qrow       += (o == "attn_paged_qrow");
            n_junc       += (o == "rmsnorm_quant_i8");
            n_final_norm += (o == "rmsnorm");
            n_scale      += (o == "scale");
        }
        /* Only layer 0 entry rmsnorm runs standalone (j_last folds layer 11 post_norm + op_final). */
        assert(n_qrow == 2 && n_junc == 24 && n_final_norm == 1 && n_scale == 0);
    }

    /* 2. TP2 with tp-wire: wht6 (tp_wire_exact = 0, tp_wire_min_bytes = 131072):
     *    T = 1 (10,752 B < 131,072 B) fuses all 24 ARs into ar_rmsnorm_quant_i8;
     *    T = 16 (172,032 B >= 131,072 B) keeps standalone all_reduce (25 total: embed + 24). */
    {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.tp_wire_lossy = 1;
        ctx.tp_wire_min_bytes = 131072;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(count_op(b, "ar_rmsnorm_quant_i8") == 24);
        assert(count_op(b, "prefetch") == 1);   /* output.weight only */

        RadBatch b1 = decode_batch();
        b1.n_tok = 1; b1.n_out = 1;
        RadCtx c1; c1.b = &b; c1.rank = 0; c1.world = 2; c1.batch = &b1;
        gemma4_ktq::step(&c1, &b1);
        assert(c1.step_fail.empty() && report_lint(lint_step(b, { &c1 })) == 0);
        int ar1 = 0, arq1 = 0, jq1 = 0;
        for (const std::string& o : issued_ops(b, c1)) {
            ar1  += (o == "all_reduce");
            arq1 += (o == "ar_rmsnorm_quant_i8");
            jq1  += (o == "rmsnorm_quant_i8");
        }
        assert(ar1 == 1 && arq1 == 24 && jq1 == 0);

        RadBatch b16 = prefill_batch();
        b16.n_tok = 16; b16.n_out = 1;
        gemma4_ktq::fv_test_off() = true;
        RadCtx c16; c16.b = &b; c16.rank = 0; c16.world = 2; c16.batch = &b16;
        gemma4_ktq::step(&c16, &b16);
        gemma4_ktq::fv_test_off() = false;
        assert(c16.step_fail.empty() && report_lint(lint_step(b, { &c16 })) == 0);
        int ar16 = 0, arq16 = 0, jq16 = 0;
        for (const std::string& o : issued_ops(b, c16)) {
            ar16  += (o == "all_reduce");
            arq16 += (o == "ar_rmsnorm_quant_i8");
            jq16  += (o == "rmsnorm_quant_i8");
        }
        assert(ar16 == 25 && arq16 == 0 && jq16 == 24);
    }

    /* 3. TP4 exact: T = 4 fuses all 24 ARs into ar_rmsnorm_quant_i8; T = 32 (> 16) runs apart. */
    {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 4);
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(count_op(b, "ar_rmsnorm_quant_i8") == 24);
        assert(count_op(b, "prefetch") == 1);

        RadBatch b4 = decode_batch();
        b4.n_tok = 4; b4.n_out = 4;
        RadCtx c4; c4.b = &b; c4.rank = 0; c4.world = 4; c4.batch = &b4;
        gemma4_ktq::step(&c4, &b4);
        assert(c4.step_fail.empty() && report_lint(lint_step(b, { &c4 })) == 0);
        int ar4 = 0, arq4 = 0;
        for (const std::string& o : issued_ops(b, c4)) {
            ar4  += (o == "all_reduce");
            arq4 += (o == "ar_rmsnorm_quant_i8");
        }
        assert(ar4 == 1 && arq4 == 24);

        RadBatch b32 = prefill_batch();
        b32.n_tok = 32; b32.n_out = 1;
        gemma4_ktq::fv_test_off() = true;
        RadCtx c32; c32.b = &b; c32.rank = 0; c32.world = 4; c32.batch = &b32;
        gemma4_ktq::step(&c32, &b32);
        gemma4_ktq::fv_test_off() = false;
        assert(c32.step_fail.empty() && report_lint(lint_step(b, { &c32 })) == 0);
        int ar32 = 0, arq32 = 0;
        for (const std::string& o : issued_ops(b, c32)) {
            ar32  += (o == "all_reduce");
            arq32 += (o == "ar_rmsnorm_quant_i8");
        }
        assert(ar32 == 25 && arq32 == 0);
    }

    printf("  -> OK (KTQ prefetch off, TP2 wht6 & TP4 AR junctions, h512 qrow, j_last)\n");
}

/* Issue #202: honor draft_head_off for --spec-ngram, guard T <= 0, and fuse Assistant Head
 * per-layer residual junctions (plus h512 attn_paged_qrow on head layer 3). */
void test_issue_202_draft_head_off_zero_tok_and_head_junctions() {
    printf("[TEST] Issue #202: draft_head_off, T <= 0 guard, and Assistant Head junctions...\n");
    fill_container(0, 12, 64);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    const char* dk[] = { "draft.architectures", "draft.hidden_size", "draft.backbone_hidden_size",
                         "draft.num_hidden_layers", "draft.num_attention_heads", "draft.num_key_value_heads",
                         "draft.num_global_key_value_heads", "draft.head_dim", "draft.global_head_dim",
                         "draft.intermediate_size", "draft.sliding_window", "draft.vocab_size", "draft.rms_norm_eps",
                         "draft.rope_parameters.sliding_attention.rope_theta",
                         "draft.rope_parameters.full_attention.rope_theta",
                         "draft.rope_parameters.full_attention.partial_rotary_factor", "draft.layer_types" };
    const char* dv[] = { "Gemma4AssistantForCausalLM", "1024", "5376", "4", "32", "16", "4", "256", "512", "4096",
                         "1024", "262144", "1e-06", "10000", "1000000", "0.25",
                         "sliding_attention sliding_attention sliding_attention full_attention" };
    for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    RadModelMeta meta = make_meta(keys, vals);

    /* 1. --spec-ngram sets max_spec > 0 and draft_head_off = 1: must NOT declare Gemma4Head. */
    {
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 2, 3);
        ctx.draft_head_off = 1;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(!gemma4_ktq::g_model[0].have_head);
        assert(b.drafter_name.empty());
    }

    /* 2. T <= 0 guard: step() emits 0 ops without failing. */
    {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        RadBatch b0 = decode_batch();
        b0.n_tok = 0; b0.n_out = 0;
        RadCtx c0; c0.b = &b; c0.rank = 0; c0.world = 1; c0.batch = &b0;
        gemma4_ktq::step(&c0, &b0);
        assert(c0.step_fail.empty() && c0.issues.empty());
    }

    /* 3. Assistant Head fuses all 8 junctions + global h512 attn_paged_qrow across TP1, TP2 wht6, TP4. */
    for (int world : { 1, 2, 4 }) {
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, world, 3);
        if (world == 2) { ctx.tp_wire_lossy = 1; ctx.tp_wire_min_bytes = 131072; }
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(gemma4_ktq::g_model[0].have_head);
        assert(gemma4_ktq::g_model[0].head.fuse);
        if (world > 1) assert(gemma4_ktq::g_model[0].head.fuse_ar);

        RadBatch tb = decode_batch(), hb = decode_batch(), rb = decode_batch();
        hb.draft_pass = -1; hb.n_draft_out = hb.n_tok;
        rb.draft_pass = 1;
        RadCtx ct; ct.b = &b; ct.rank = 0; ct.world = world; ct.batch = &tb;
        RadCtx ch; ch.b = &b; ch.rank = 0; ch.world = world; ch.batch = &hb;
        RadCtx cr; cr.b = &b; cr.rank = 0; cr.world = world; cr.batch = &rb;
        gemma4_ktq::step(&ct, &tb);
        gemma4_ktq::step(&ch, &hb);
        gemma4_ktq::step(&cr, &rb);
        assert(ct.step_fail.empty() && ch.step_fail.empty() && cr.step_fail.empty());
        assert(report_lint(lint_step(b, { &ct, &ch, &cr })) == 0);

        int h_junc = 0, h_ar_junc = 0, h_ar = 0, h_add = 0, h_scale = 0, h_qrow = 0;
        for (const std::string& o : issued_ops(b, cr)) {
            h_junc    += (o == "rmsnorm_quant_i8");
            h_ar_junc += (o == "ar_rmsnorm_quant_i8");
            h_ar      += (o == "all_reduce");
            h_add     += (o == "add");
            h_scale   += (o == "scale");
            h_qrow    += (o == "attn_paged_qrow");
        }
        assert(h_qrow == 1);      /* layer 3 (full_attention h512) uses chained attn_paged_qrow */
        assert(h_add == 0 && h_scale == 0);
        if (world == 1) {
            assert(h_junc == 8 && h_ar_junc == 0 && h_ar == 0);
        } else {
            /* Only embed_lookup's all_reduce (BF16 tok table) runs standalone; all 8 head ARs fold. */
            assert(h_junc == 0 && h_ar_junc == 8 && h_ar == 1);
        }
    }

    printf("  -> OK (draft_head_off, T <= 0 guard, Assistant Head 8 fused junctions + h512 qrow)\n");
}

/* Issue #199: FV-A3 last-layer output-rows-only prefill elision (R == 0 KV-only, 0 < R < T
 * sparse output rows, trunk_overlap, Assistant Head scatter-back, tapped/steered disable)
 * and automatic int8_verify wiring via ktq_kernel_opts_build. */
void test_issue_199_fva3_and_int8_verify() {
    printf("[TEST] Issue #199: FV-A3 last-layer prefill elision + int8_verify wiring...\n");
    RadModelMeta meta = base_meta();

    /* 1. ktq_kernel_opts_build: K4 (4.0 bpw <= 5.1) -> int8_verify=1; K6 (6.0 bpw > 5.1) -> 0. */
    for (int m_rate : { 64, 96 }) {
        fill_container(0, 12, m_rate);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        const int want = (m_rate == 64) ? 1 : 0;
        int n_ktqi = 0;
        for (const RecOp& o : b.ops) {
            if (o.op != "ktqi_dense") continue;
            ++n_ktqi;
            const RecParam* p = param(&o, "int8_verify");
            assert(p && p->ival == want);
        }
        assert(n_ktqi == 70);
    }

    /* 2. FV-A3 on TP1 and TP2 trunk_overlap (T = 64 and T = 2048): R == 0 KV-only and R = 1 / 3. */
    fill_container(0, 12, 64);
    for (int world : { 1, 2 }) {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 4096;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(gemma4_ktq::g_model[0].fv_kv_only);
        assert(gemma4_ktq::g_model[0].fv_on);

        const int64_t T = world == 1 ? 64 : 2048;
        std::vector<int32_t> pos((size_t)T);
        for (int64_t i = 0; i < T; ++i) pos[(size_t)i] = (int32_t)i;

        /* 2a. R == 0 (mid-prefill chunk): skips last-layer Q, attention, o_proj, MLP, final norm, head. */
        {
            RadBatch b0 = prefill_batch();
            b0.n_seq = 1; b0.n_tok = T; b0.max_q_len = T; b0.max_ctx_len = T;
            b0.positions = pos.data(); b0.n_out = 0; b0.out_ids = nullptr;
            RadCtx c0; c0.b = &b; c0.rank = 0; c0.world = world; c0.batch = &b0;
            gemma4_ktq::step(&c0, &b0);
            assert(c0.step_fail.empty() && report_lint(lint_step(b, { &c0 })) == 0);
            int n_logits = 0, n_kv = 0, n_qrow = 0, n_jlast = 0;
            for (const auto& is : c0.issues) {
                const RecOp* o = b.op_of(is.op);
                if (!o) continue;
                n_logits += (o->op == "logits_gemm");
                n_kv     += (o->op == "kv_store");
                n_qrow   += (o->op == "attn_paged_qrow");
                n_jlast  += (is.op == gemma4_ktq::g_model[0].j_last.op ||
                             is.op == gemma4_ktq::g_model[0].j_last.op_ar);
            }
            /* Last layer (layer 11) is global k_eq_v (2 global layers total: 5 and 11).
             * On R == 0, layer 11 runs store_kv (1 kv_store) and skips attn_paged_qrow, j_last, logits. */
            assert(n_logits == 0 && n_jlast == 0 && n_kv == 1);
            if (world == 1) assert(n_qrow == 1);   /* only layer 5 ran global attention */
            else            assert(n_qrow == 2);   /* layer 5 ran 2 overlap slices; layer 11 ran 0 */
        }

        /* 2b. 0 < R < T (R = 3): gathers R rows, runs last-layer o_proj/j_am/MLP/j_last at R rows. */
        {
            const int32_t out3[3] = { 0, (int32_t)(T / 2), (int32_t)(T - 1) };
            RadBatch br = prefill_batch();
            br.n_seq = 1; br.n_tok = T; br.max_q_len = T; br.max_ctx_len = T;
            br.positions = pos.data(); br.n_out = 3; br.out_ids = out3;
            RadCtx cr; cr.b = &b; cr.rank = 0; cr.world = world; cr.batch = &br;
            gemma4_ktq::step(&cr, &br);
            assert(cr.step_fail.empty() && report_lint(lint_step(b, { &cr })) == 0);
            int n_gather = 0, n_fv_ch = 0, n_jlast_r3 = 0;
            bool past_ca = false;
            int tail_wrong_rows = 0;
            for (const auto& is : cr.issues) {
                if (is.op == gemma4_ktq::g_model[0].op_gather) ++n_gather;
                if (is.op == gemma4_ktq::g_model[0].op_fv_ch) ++n_fv_ch;
                if (is.op == gemma4_ktq::g_model[0].j_last.op ||
                    is.op == gemma4_ktq::g_model[0].j_last.op_ar) {
                    assert(is.n == 3);
                    ++n_jlast_r3;
                }
                if (past_ca) {
                    const RecOp* o = b.op_of(is.op);
                    if (o && (o->op == "ktqi_dense" || o->op == "rmsnorm_quant_i8" ||
                              o->op == "ar_rmsnorm_quant_i8" || o->op == "logits_gemm")) {
                        if (is.n != 3) ++tail_wrong_rows;
                    }
                }
                if (is.op == gemma4_ktq::g_model[0].op_fv_ca) past_ca = true;
            }
            assert(past_ca && n_gather == 0 && n_fv_ch == 1 && n_jlast_r3 == 1 && tail_wrong_rows == 0);
        }
    }

    /* 3. Assistant Head + FV-A3: R == 0 skips last layer; R = 1 scatters b_hout back into b_h for head. */
    {
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        const char* dk[] = { "draft.architectures", "draft.hidden_size", "draft.backbone_hidden_size",
                             "draft.num_hidden_layers", "draft.num_attention_heads", "draft.num_key_value_heads",
                             "draft.num_global_key_value_heads", "draft.head_dim", "draft.global_head_dim",
                             "draft.intermediate_size", "draft.sliding_window", "draft.vocab_size", "draft.rms_norm_eps",
                             "draft.rope_parameters.sliding_attention.rope_theta",
                             "draft.rope_parameters.full_attention.rope_theta",
                             "draft.rope_parameters.full_attention.partial_rotary_factor", "draft.layer_types" };
        const char* dv[] = { "Gemma4AssistantForCausalLM", "1024", "5376", "4", "32", "16", "4", "256", "512", "4096",
                             "1024", "262144", "1e-06", "10000", "1000000", "0.25",
                             "sliding_attention sliding_attention sliding_attention full_attention" };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
        RadModelMeta hmeta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 2, 3);
        ctx.tp_wire_lossy = 1; ctx.tp_wire_min_bytes = 131072;
        assert(gemma4_ktq::declare(&b, &hmeta, &ctx) == RAD_OK);
        assert(gemma4_ktq::g_model[0].have_head);
        assert(gemma4_ktq::g_model[0].fv_kv_only && gemma4_ktq::g_model[0].fv_on);

        RadBatch bp = prefill_batch();   /* T = 64, n_out = 1 */
        RadBatch hb = decode_batch();
        hb.draft_pass = -1; hb.n_draft_out = hb.n_tok;
        RadCtx cp; cp.b = &b; cp.rank = 0; cp.world = 2; cp.batch = &bp;
        RadCtx ch; ch.b = &b; ch.rank = 0; ch.world = 2; ch.batch = &hb;
        gemma4_ktq::step(&cp, &bp);
        gemma4_ktq::step(&ch, &hb);
        assert(cp.step_fail.empty() && ch.step_fail.empty());
        assert(report_lint(lint_step(b, { &cp, &ch })) == 0);
        int n_sh = 0;
        for (const auto& is : cp.issues) n_sh += (is.op == gemma4_ktq::g_model[0].op_fv_sh);
        assert(n_sh == 1);
    }

    /* 4. Steering on the last layer disables FV-A3. */
    {
        std::vector<float> dirs((size_t)(meta.n_layers * meta.n_embd), 0.125f);
        std::vector<float> scales((size_t)meta.n_layers, 0.0f);
        scales[meta.n_layers - 1] = 1.0f;
        RadControlVector cv{};
        cv.dir = dirs.data(); cv.scales = scales.data();
        cv.n_layers = meta.n_layers; cv.n_embd = meta.n_embd;
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.cvec = &cv;
        assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
        assert(!gemma4_ktq::g_model[0].fv_kv_only && !gemma4_ktq::g_model[0].fv_on);
    }

    printf("  -> OK (int8_verify auto K4/K6, FV-A3 R==0 KV-only, R<T TP1/TP2 overlap + Assistant Head scatter)\n");
}

/* Issue #201: sandwich-norm ktqi_actq eliminates dead rmsnorm_quant_i8 junctions at TP1 (all T
 * in AQ bands) and non-AR-fused TP2 steps (prefill, int8_verify, overlap slices), while keeping
 * single-launch ar_rmsnorm_quant_i8 when TP2 AR folds at T <= 12. */
void test_issue_201_sandwich_aq() {
    printf("[TEST] Issue #201: sandwich-norm ktqi_actq on TP1 and TP2 wht6...\n");
    fill_container(0, 12, 64);
    std::vector<std::string> akeys;
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    for (const auto& w : g_v3) akeys.push_back("ktq.act." + w.name);
    for (const auto& k : akeys) { keys.push_back(k.c_str()); vals.push_back("a8g128"); }
    RadModelMeta meta = make_meta(keys, vals);

    /* TP2 wht6: T = 1 keeps 24 ar_rmsnorm_quant_i8 and 0 rmsnorm_quant_i8 (no extra aq_gu xb);
     * T = 64 (!far, int8_verify, n_out = 1) eliminates all 22 non-AR rmsnorm_quant_i8 via sandwich ktqi_actq. */
    RadBuilder b;
    RadBuildCtx ctx = build_ctx(0, 2);
    ctx.tp_wire_lossy = 1;
    ctx.tp_wire_min_bytes = 131072;
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);

    {
        RadBatch b1 = decode_batch();
        b1.n_tok = 1; b1.n_out = 1;
        RadCtx c1; c1.b = &b; c1.rank = 0; c1.world = 2; c1.batch = &b1;
        gemma4_ktq::step(&c1, &b1);
        assert(c1.step_fail.empty() && report_lint(lint_step(b, { &c1 })) == 0);
        int n_ar_j = 0, n_rq = 0, n_aq = 0;
        for (const std::string& o : issued_ops(b, c1)) {
            n_ar_j += o == "ar_rmsnorm_quant_i8";
            n_rq   += o == "rmsnorm_quant_i8";
            n_aq   += o == KTQI_OP_ACTQ;
        }
        assert(n_ar_j == 24 && n_rq == 0 && n_aq == 24);
    }
    {
        RadBatch b64 = prefill_batch();
        b64.n_tok = 64; b64.n_out = 1;
        RadCtx c64; c64.b = &b; c64.rank = 0; c64.world = 2; c64.batch = &b64;
        gemma4_ktq::step(&c64, &b64);
        assert(c64.step_fail.empty() && report_lint(lint_step(b, { &c64 })) == 0);
        int n_ar_j = 0, n_rq = 0, n_sw = 0;
        for (const auto& is : c64.issues) {
            const RecOp* o = b.op_of(is.op);
            if (!o) continue;
            n_ar_j += o->op == "ar_rmsnorm_quant_i8";
            n_rq   += o->op == "rmsnorm_quant_i8";
            n_sw   += (o->op == KTQI_OP_ACTQ && param_i(*o, "post") == 1);
        }
        /* Layers 0..10: 11 j_am + 11 j_ma (into layer 11) = 22 sandwich ktqi_actq, 0 plain rmsnorm_quant_i8;
         * layer 11 FV-A3 at R = 1 uses ar_rmsnorm_quant_i8 for j_am and j_last (2). */
        assert(n_rq == 0 && n_sw == 22 && n_ar_j == 2);
    }
    printf("  -> OK (TP2 wht6 T=1 keeps 24 AR-fused junctions; T=64 fuses all 22 non-AR junctions into sandwich ktqi_actq)\n");
}

void test_issue_254_moe_aq_sandwich_dng_overlap() {
    printf("[TEST] Issue #254: MoE join_add_scale/norm_add_norm + aq_gu sandwich + dng>=256 + !moe overlap + PLE AQ/sandwich/j_last...\n");
    fill_moe_container(40, 42, 26);
    MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2);
    std::vector<std::string> akeys;
    for (const auto& w : g_v3) {
        if (w.name.find("_exps.") == std::string::npos)
            akeys.push_back("ktq.act." + w.name);
    }
    for (const auto& k : akeys) { mm.keys.push_back(k.c_str()); mm.vals.push_back("a8g128"); }
    mm.m.n_kv = (int)mm.keys.size();
    mm.m.kv_key = mm.keys.data();
    mm.m.kv_val = mm.vals.data();

    /* 1. MoE TP1 & TP2 exact wire, max_tok=2048:
     *    - m.overlap stays off on MoE (!m.moe) so 128-expert prefill chunks do not stream twice;
     *    - kDownGatherMinRows = 256 keeps c=8 DFlash1 verify (T=128) on chained moe_ktq_down + moe_gather,
     *      while T=256 and T=2048 use single-slice moe_ktq_down_gather;
     *    - norm_add_norm and 7-op/9-op join_add_scale coexist with next-layer KtqAq(pre="rmsnorm"). */
    int32_t fake_counts[kMoeExperts] = {};
    for (int world : { 1, 2 }) {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 2048;
        assert(declare_moe(b, mm, ctx) == RAD_OK);

        const gemma4_ktq::Model& gm = gemma4_ktq::g_model[0];
        assert(gm.moe && !gm.overlap);
        assert(gm.j_last.op == 0);
        if (world == 1) assert(!gm.fuse && find_b(b, "junction.q8") == nullptr);
        else            assert(gm.fuse && gm.fuse_ar);
        for (int l = 0; l < kMoeLayers; ++l) {
            const auto& lay = gm.layers[(size_t)l];
            assert(lay.op_join_a != 0 && lay.op_join_f9 != 0);
            if (l + 1 < kMoeLayers) assert(lay.op_join_f7 != 0);
            else                    assert(lay.op_join_f7 == 0);
            assert(lay.moe.aq_gu.op != 0 && lay.moe.aq_gu.op_sw != 0 && lay.moe.aq_gu.op_xb_sw != 0);
            assert(lay.moe.op_dn_gather != 0);
            assert(lay.j_ma.op == 0 && lay.j_ma.op_ar == 0);
            assert(lay.attn.aq_qkv.op != 0 && lay.attn.aq_qkv.g != 0 && lay.attn.aq_qkv.op_sw == 0);
        }

        /* Decode T=1: op_dn + moe_gather; op_join_f7 on 0..28 + next aq_qkv(xb), op_join_f9 on 29. */
        {
            RadBatch batch = decode_batch();
            batch.n_tok = 1;
            RadCtx c; c.b = &b; c.rank = 0; c.world = world; c.batch = &batch;
            c.route_counts_ptr = fake_counts;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_dng = 0, n_dn = 0, n_sw = 0, n_jf7 = 0, n_jf9 = 0, n_ja = 0, n_arq = 0, n_fin = 0;
            for (const auto& is : c.issues) {
                const RecOp* o = b.op_of(is.op);
                if (!o) continue;
                n_dng += o->op == KTQI_OP_MOE_DNG;
                n_dn  += o->op == KTQI_OP_MOE_DN;
                n_sw  += (o->op == KTQI_OP_ACTQ && param_i(*o, "post") == 1);
                n_ja  += o->op == "norm_add_norm";
                n_arq += o->op == "ar_rmsnorm_quant_i8";
                n_fin += (is.op == gm.op_final);
                if (o->op == "join_add_scale") {
                    if (is.opd.size() == 9) ++n_jf9;
                    else                    ++n_jf7;
                }
            }
            assert(n_dng == 0 && n_dn == kMoeLayers && n_fin == 0);
            assert(n_jf7 == kMoeLayers - 1 && n_jf9 == 1);
            if (world == 1) assert(n_sw == kMoeLayers && n_ja == kMoeLayers - kMoeLayers && n_arq == 0);
            else            assert(n_sw == 0 && n_ja == 0 && n_arq == kMoeLayers);
        }

        /* Gap band T=8 (!aq_qkv.takes(8)): op_join_f9 folds next/final norm on all 30 layers. */
        {
            RadBatch batch = decode_batch();
            batch.n_tok = 8; batch.n_out = 8;
            RadCtx c; c.b = &b; c.rank = 0; c.world = world; c.batch = &batch;
            c.route_counts_ptr = fake_counts;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_jf7 = 0, n_jf9 = 0, n_ja = 0, n_fin = 0;
            for (const auto& is : c.issues) {
                const RecOp* o = b.op_of(is.op);
                if (!o) continue;
                n_ja  += o->op == "norm_add_norm";
                n_fin += (is.op == gm.op_final);
                if (o->op == "join_add_scale") {
                    if (is.opd.size() == 9) ++n_jf9;
                    else                    ++n_jf7;
                }
            }
            assert(n_jf7 == 0 && n_jf9 == kMoeLayers && n_fin == 0);
            assert(n_ja == (world == 1 ? kMoeLayers : 0));
        }

        /* Verify T=128 (c=8 DFlash1 verify, < 256): stays on moe_ktq_down + moe_gather;
         * Prefill T=256 and T=2048: single-slice moe_ktq_down_gather (1 * kMoeLayers). */
        for (int T : { 128, 256, 2048 }) {
            RadBatch batch = prefill_batch();
            batch.n_tok = T; batch.n_out = 1;
            RadCtx c; c.b = &b; c.rank = 0; c.world = world; c.batch = &batch;
            c.route_counts_ptr = fake_counts;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int n_dng = 0, n_dn = 0, n_jf7 = 0, n_jf9 = 0;
            for (const auto& is : c.issues) {
                const RecOp* o = b.op_of(is.op);
                if (!o) continue;
                n_dng += o->op == KTQI_OP_MOE_DNG;
                n_dn  += o->op == KTQI_OP_MOE_DN;
                if (o->op == "join_add_scale") {
                    if (is.opd.size() == 9) ++n_jf9;
                    else                    ++n_jf7;
                }
            }
            if (T < 256) assert(n_dng == 0 && n_dn == kMoeLayers);
            else         assert(n_dng == kMoeLayers && n_dn == 0);
            assert(n_jf7 == kMoeLayers - 1 && n_jf9 == 1);
        }
    }

    /* 2. Fallback when norm_add_norm and join_add_scale are undeclared: G4Junction + sandwich AQ work. */
    {
        RadBuilder b;
        b.undeclared.insert("norm_add_norm");
        b.undeclared.insert("join_add_scale");
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_tok = 512;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        const gemma4_ktq::Model& gm = gemma4_ktq::g_model[0];
        assert(gm.fuse && gm.j_last.op != 0 && gm.j_last.op_ar == 0);
        for (int T : { 1, 8, 64 }) {
            RadBatch batch = T <= 8 ? decode_batch() : prefill_batch();
            batch.n_tok = T;
            if (T == 8) batch.n_out = 8;
            RadCtx c; c.b = &b; c.rank = 0; c.world = 2; c.batch = &batch;
            c.route_counts_ptr = fake_counts;
            gemma4_ktq::step(&c, &batch);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        }
    }

    /* 3. Wave 3 PLE (E4B, m.n_ple = 256, 18 KV-shared layers):
     *    - Gemma4Attn::declare_shared wires aq_qkv (pre="none", allow_xb=false, reserve_xb=true);
     *    - j_am sandwich, j_ma PLE sandwich (even when far=true on TP2), and m.j_last turn on;
     *    - op_ple_post, op_ple_add, op_scale, and op_final issue 0 times across all 42 layers. */
    {
        fill_e4b(40);
        std::vector<std::string> ekeys;
        for (const auto& w : g_v3) ekeys.push_back("ktq.act." + w.name);
        std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
        std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
        for (const auto& k : ekeys) { keys.push_back(k.c_str()); vals.push_back("a8g128"); }
        RadModelMeta emeta = make_meta(keys, vals, kE4b);
        emeta.n_layers = kE4bLayers;

        for (int world : { 1, 2 }) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_tok = 512;
            assert(gemma4_ktq::declare(&b, &emeta, &ctx) == RAD_OK);
            const gemma4_ktq::Model& gm = gemma4_ktq::g_model[0];
            assert(gm.n_ple == 256 && gm.fuse && gm.j_last.op != 0 && gm.j_last.op_ar == 0);
            if (world == 2) assert(gm.fuse_ar);
            for (int l = 0; l < kE4bLayers; ++l) {
                const auto& lay = gm.layers[(size_t)l];
                assert(lay.attn.aq_qkv.op != 0);
                if (l >= kE4bOwn) {
                    assert(lay.attn.shared && lay.attn.aq_qkv.op_xb == 0 && lay.attn.aq_qkv.aq_xb != 0);
                }
                assert(lay.mlp.aq_gu.op_sw != 0 && lay.mlp.aq_gu.op_xb_sw != 0);
                if (l > 0) assert(lay.attn.aq_qkv.op_sw != 0 && lay.attn.aq_qkv.op_xb_sw != 0);
                if (l + 1 < kE4bLayers) assert(lay.j_ma.op != 0 && lay.j_ma.op_ar == 0);
            }

            for (int T : { 1, 8, 64 }) {
                RadBatch batch = T <= 8 ? decode_batch() : prefill_batch();
                batch.n_tok = T;
                if (T == 8) batch.n_out = 8;
                RadCtx c; c.b = &b; c.rank = 0; c.world = world; c.batch = &batch;
                gemma4_ktq::step(&c, &batch);
                assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
                int n_sw = 0, n_arq = 0, n_rq = 0, n_jlast = 0, n_scale = 0, n_add = 0, n_fin = 0;
                for (const auto& is : c.issues) {
                    const RecOp* o = b.op_of(is.op);
                    if (!o) continue;
                    n_sw    += (o->op == KTQI_OP_ACTQ && param_i(*o, "post") == 1);
                    n_arq   += o->op == "ar_rmsnorm_quant_i8";
                    n_rq    += o->op == "rmsnorm_quant_i8";
                    n_jlast += (is.op == gm.j_last.op);
                    n_scale += o->op == "scale";
                    n_add   += o->op == "add";
                    n_fin   += (is.op == gm.op_final);
                }
                assert(n_jlast == 1 && n_scale == 0 && n_add == kE4bLayers + 1 && n_fin == 0);
                if (T == 1 && world == 1) {
                    assert(n_sw == 2 * kE4bLayers - 1 && n_arq == 0 && n_rq == 1);
                } else if (T == 1 && world == 2) {
                    /* j_am folds AR (42 ar_rmsnorm_quant_i8), j_ma uses PLE sandwich (41), j_last (1). */
                    assert(n_arq == kE4bLayers && n_sw == kE4bLayers - 1 && n_rq == 1);
                } else if (T == 8 && world == 2) {
                    assert(n_arq == kE4bLayers && n_sw == 0 && n_rq == kE4bLayers);
                } else if (T == 64 && world == 1) {
                    assert(n_sw == 2 * kE4bLayers - 1 && n_arq == 0 && n_rq == 1);
                }
            }
        }
    }
    printf("  -> OK (MoE join_add_scale/norm_add_norm, dng>=256, !moe overlap, fallback, and PLE AQ/sandwich/j_last)\n");
}

/* Replicated R16 KTQ assistant head at TP2: T <= head_span_rows (16) uses the span + all_gather
 * fast path, and T > head_span_rows falls back to full op_logits into logits (not b_logits_span). */
void test_assistant_head_r16_span_fallback() {
    printf("[TEST] assistant head R16 KTQ span fallback past KTQI_SPAN_MAX_ROWS...\n");
    fill_container(0, 12, 64);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    const char* dk[] = { "draft.architectures", "draft.hidden_size", "draft.backbone_hidden_size",
                         "draft.num_hidden_layers", "draft.num_attention_heads", "draft.num_key_value_heads",
                         "draft.num_global_key_value_heads", "draft.head_dim", "draft.global_head_dim",
                         "draft.intermediate_size", "draft.sliding_window", "draft.vocab_size", "draft.rms_norm_eps",
                         "draft.rope_parameters.sliding_attention.rope_theta",
                         "draft.rope_parameters.full_attention.rope_theta",
                         "draft.rope_parameters.full_attention.partial_rotary_factor", "draft.layer_types" };
    const char* dv[] = { "Gemma4AssistantForCausalLM", "1024", "5376", "4", "32", "16", "4", "256", "512", "4096",
                         "1024", "262144", "1e-06", "10000", "1000000", "0.25",
                         "sliding_attention sliding_attention sliding_attention full_attention" };
    for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    RadModelMeta meta = make_meta(keys, vals);
    g_v3.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, meta.n_vocab, kEmbd, 1 });
    g_v3.push_back({ "mtp.output.weight", 64, KTQI_CB_MAD, 0, meta.n_vocab, 1024, 1 });

    RadBuilder b;
    RadBuildCtx ctx = spec_ctx(0, 2, 3);
    ctx.max_seqs = 20;
    ctx.max_out_rows = 20;
    assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
    const auto& hd = gemma4_ktq::g_model[0].head;
    assert(hd.op_logits_span != 0 && hd.op_logits_gather != 0 && !hd.sharded_gather &&
           hd.head_span_rows == 16);

    /* T = 4 (<= 16): trunk + history + round pass; history and round use op_logits_span + all_gather. */
    RadBatch tb4 = decode_batch(), hb4 = decode_batch(), rb4 = decode_batch();
    hb4.draft_pass = -1; hb4.n_draft_out = hb4.n_tok;
    rb4.draft_pass = 1;
    RadCtx ct4; ct4.b = &b; ct4.rank = 0; ct4.world = 2; ct4.batch = &tb4;
    RadCtx ch4; ch4.b = &b; ch4.rank = 0; ch4.world = 2; ch4.batch = &hb4;
    RadCtx cr4; cr4.b = &b; cr4.rank = 0; cr4.world = 2; cr4.batch = &rb4;
    gemma4_ktq::step(&ct4, &tb4);
    gemma4_ktq::step(&ch4, &hb4);
    gemma4_ktq::step(&cr4, &rb4);
    assert(ct4.step_fail.empty() && ch4.step_fail.empty() && cr4.step_fail.empty());
    assert(report_lint(lint_step(b, { &ct4, &ch4, &cr4 })) == 0);
    int ag_h4 = 0, ag_r4 = 0;
    for (const std::string& o : issued_ops(b, ch4)) ag_h4 += (o == "all_gather");
    for (const std::string& o : issued_ops(b, cr4)) ag_r4 += (o == "all_gather");
    assert(ag_h4 == 1 && ag_r4 == 1);

    /* T = 20 (> 16): trunk + history + round pass; head falls back to op_logits writing logits directly, zero all_gather. */
    static int32_t out20[20], pos20[20], tok20[20];
    for (int i = 0; i < 20; ++i) { out20[i] = i; pos20[i] = i; tok20[i] = i + 1; }
    RadBatch tb20 = decode_batch();
    tb20.n_tok = 20; tb20.n_seq = 20; tb20.n_out = 20;
    tb20.out_ids = out20; tb20.positions = pos20; tb20.token_ids = tok20;
    RadBatch hb20 = tb20, rb20 = tb20;
    hb20.draft_pass = -1; hb20.n_draft_out = 20;
    rb20.draft_pass = 1;
    RadCtx ct20; ct20.b = &b; ct20.rank = 0; ct20.world = 2; ct20.batch = &tb20;
    RadCtx ch20; ch20.b = &b; ch20.rank = 0; ch20.world = 2; ch20.batch = &hb20;
    RadCtx cr20; cr20.b = &b; cr20.rank = 0; cr20.world = 2; cr20.batch = &rb20;
    gemma4_ktq::step(&ct20, &tb20);
    gemma4_ktq::step(&ch20, &hb20);
    gemma4_ktq::step(&cr20, &rb20);
    assert(ct20.step_fail.empty() && ch20.step_fail.empty() && cr20.step_fail.empty());
    assert(report_lint(lint_step(b, { &ct20, &ch20, &cr20 })) == 0);
    int ag_h20 = 0, ag_r20 = 0;
    for (const std::string& o : issued_ops(b, ch20)) ag_h20 += (o == "all_gather");
    for (const std::string& o : issued_ops(b, cr20)) ag_r20 += (o == "all_gather");
    assert(ag_h20 == 0 && ag_r20 == 0);
    g_v3.clear();
    printf("  -> OK (T=4 uses span + all_gather; T=20 falls back cleanly to op_logits)\n");
}

} /* namespace */

int main() {
    test_container_declares_ktqi_ops();
    test_tp_two_and_four_declare_each_rank_s_share();
    test_a_kv_head_shared_by_some_ranks_is_refused();
    test_the_12b_s_one_global_kv_head_serves_whole_on_every_rank();
    test_the_e4b_s_shared_layers_hold_no_k_or_v_and_its_per_layer_branch_stays_bf16();
    test_the_e4b_declares_at_two_ranks_and_is_refused_at_four();
    test_overlap_slices_write_the_bf16_row();
    test_act_modes_reach_the_op();
    test_step_issues_the_ktq_ops();
    test_mixed_container();
    test_two_engines_in_one_process();
    test_a_quantised_token_table_is_gathered_on_every_rank_and_scaled_on_rank_0();
    test_the_assistant_head_embeds_through_a_quantised_table();
    test_token_tables_the_gathers_do_not_serve_are_refused();
    test_a_quantised_per_layer_table_is_gathered_whole_on_every_rank_and_scaled_by_sqrt_n_ple();
    test_per_layer_tables_the_gathers_do_not_serve_are_refused();
    test_a_dflash_drafter_declares_beside_ktq_trunk_linears_and_reads_whole_rows();
    test_bolt_e4b_s_dflash_drafter_declares_at_one_and_two_ranks_beside_the_per_layer_branch();
    test_e2b_declares_at_one_two_four_and_eight_ranks_and_is_refused_at_three();
    test_moe_declares_the_routed_chain_at_one_two_and_four_ranks();
    test_moe_step_issues_the_chain_on_every_router_path();
    test_moe_refusals_name_the_field_and_the_fix();
    test_the_media_graph_declares_on_the_dense_and_routed_arms();
    test_an_encoder_pass_steps_the_tower_and_the_trunk_scatters_the_media_rows();
    test_the_e_series_image_placeholders_wire_under_a_media_container();
    test_aq_sites_in_dense_and_moe();
    test_control_vector();
    test_shape_probe_preserves_live_slot();
    test_dflash2_draft_coupling();
    test_draft_coupling_refused_on_assistant_and_dflash1();
    test_m7_tok_table_refusals();
    test_m7_moe_non_ktq_dense_arm_concurrent();
    test_m7_moe_dflash1_and_whole_ep();
    test_m7_hardening_and_coverage();
    test_fast_wins_tp2_wht6_tp4_h512_qrow_and_j_last();
    test_issue_202_draft_head_off_zero_tok_and_head_junctions();
    test_issue_199_fva3_and_int8_verify();
    test_issue_201_sandwich_aq();
    test_issue_254_moe_aq_sandwich_dng_overlap();
    test_assistant_head_r16_span_fallback();
    {
        printf("[TEST] Issue #326 host tables (i8 per-row block=1x* and ktq_hpack) on token_embd & ple_token_embd...\n");
        fill_container(0, 12, 40);
        RadModelMeta meta = base_meta();
        /* 1. token_embd as affine i8 per-row (block=1x*) */
        {
            RadBuilder b;
            b.encs.push_back({ "token_embd.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 0) });
            RadBuildCtx ctx = build_ctx(0, 1);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "embed_lookup_planes") == 1 && count_op(b, "embed_lookup") == 0);
            RadBatch bt = decode_batch();
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &bt;
            gemma4_ktq::step(&c, &bt);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        }
        /* 2. token_embd as ktq_hpack */
        {
            RadEncoding hp{};
            assert(ktq_hpack_encoding_make(meta.n_vocab, meta.n_embd, KTQ_HPACK_I8, RAD_BF16, 0,
                                           meta.n_vocab * meta.n_embd, &hp) == RAD_OK);
            RadBuilder b;
            b.encs.push_back({ "token_embd.weight", hp });
            RadBuildCtx ctx = build_ctx(0, 1);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "embed_lookup_packed") == 1 && count_op(b, "embed_lookup") == 0);
            RadBatch bt = decode_batch();
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &bt;
            gemma4_ktq::step(&c, &bt);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        }
        printf("  -> OK\n");
    }
    {
        printf("[TEST] Per-tensor stock int8 (i8a8h) records beside ktqi weights (TP1/TP2 + refusals)...\n");
        fill_container(0, 12, 40);
        const char* i8_list[] = {
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
            "blk.0.attn_o.weight", "blk.0.ffn_gate_up.weight", "blk.0.ffn_down.weight",
            "blk.5.attn_q.weight", "blk.5.attn_k.weight", "blk.5.attn_o.weight",
            "blk.5.ffn_down.weight",
        };
        for (auto& w : g_v3) {
            for (const char* n : i8_list)
                if (w.name == n) w.i8 = 1;
        }
        RadModelMeta meta = base_meta();
        for (int world : { 1, 2 }) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, world);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_OK);
            int n_q = 0, n_gq = 0;
            for (const auto& op : b.ops) {
                if (op.op == "had_quant_act_i8g") ++n_q;
                if (op.op == "gemm_nt_q") {
                    ++n_gq;
                    assert(param_s(op, "dtype") == "i8a8h");
                }
            }
            /* 7 quantiser groups: L0(q/k/v, o, gu, dn), L5(q/k, o, dn); 10 i8a8h GEMMs. */
            assert(n_q == 7 && n_gq == 10);
            assert(count_op(b, "ktqi_dense") == 70 - 10);
            RadBatch bd = decode_batch();
            RadCtx cd; cd.b = &b; cd.rank = 0; cd.world = world; cd.batch = &bd;
            gemma4_ktq::step(&cd, &bd);
            assert(cd.step_fail.empty() && report_lint(lint_step(b, { &cd })) == 0);
            int iq = 0, ig = 0;
            for (const auto& is : cd.issues) {
                const auto* d = b.op_of(is.op);
                if (!d) continue;
                if (d->op == "had_quant_act_i8g") ++iq;
                if (d->op == "gemm_nt_q") ++ig;
            }
            assert(iq == 7 && ig == 10);
        }
        /* Mixed int8 + ktqi inside layer 0 Q/K/V shared-input group -> refused. */
        for (auto& w : g_v3) if (w.name == "blk.0.attn_k.weight") w.i8 = 0;
        {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, 1);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_E_FORMAT);
        }
        for (auto& w : g_v3) if (w.name == "blk.0.attn_k.weight") w.i8 = 1;
        /* Rotated int8 output.weight -> refused. */
        g_v3.push_back({ "output.weight", 64, KTQI_CB_MAD, 0, meta.n_vocab, meta.n_embd, 0, 1 });
        {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(0, 1);
            assert(gemma4_ktq::declare(&b, &meta, &ctx) == RAD_E_FORMAT);
        }
        g_v3.clear();
        printf("  -> OK (gemma4_ktq per-tensor i8a8h + TP1/TP2 + refusals)\n");
    }
    printf("ALL TESTS PASSED.\n");
    return 0;
}
