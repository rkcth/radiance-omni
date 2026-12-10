/* hyv4flash_test.cpp -- Unit tests for the Hy4-Flash architecture plugin (arch/hyv4flash):
 * probe flags, metadata validation, KV cache dtype gating (bf16 & i8, refusing f16/fp8),
 * TP=1/TP=2 graph declaration, Engram & DFly2 drafter declaration, shape_probe isolation,
 * exact-by-default indexer policy (no lossy default), libref vocabulary coverage, and pass_key(). */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/hyv4flash/hyv4flash.cpp"
#pragma GCC diagnostic pop

namespace {

struct EnvGuard {
    std::string key;
    bool had = false;
    std::string old;
    explicit EnvGuard(const char* k, const char* v = nullptr) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~EnvGuard() {
        if (had) setenv(key.c_str(), old.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

/* Minimal valid Hy4-Flash metadata (4 layers: sliding, sparse, sliding, sparse; dense + 3 MoE;
 * optional Engram on layer 2 and optional DFly2 1-layer drafter). */
struct Hy4Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};

    explicit Hy4Meta(bool engram = true, bool dfly = false) {
        const std::pair<const char*, const char*> kv[] = {
            { "hc_mult", "4" },
            { "q_lora_rank", "128" },
            { "kv_lora_rank", "512" },
            { "num_attention_heads", "16" },
            { "qk_nope_head_dim", "192" },
            { "qk_rope_head_dim", "64" },
            { "v_head_dim", "256" },
            { "intermediate_size", "512" },
            { "moe_intermediate_size", "256" },
            { "routed_expert_hidden_size", "128" },
            { "n_shared_experts", "1" },
            { "num_experts_per_tok", "2" },
            { "routed_scaling_factor", "1.0" },
            { "swiglu_limit", "7.0" },
            { "norm_topk_prob", "1" },
            { "hc_eps", "1e-6" },
            { "hc_magnitude", "2.0" },
            { "index_n_heads", "16" },
            { "index_head_dim", "128" },
            { "compressed_indexer_compress_ratio", "4" },
            { "compressed_indexer_group_topk", "4" },
            { "sliding_window", "128" },
            { "use_mla", "1" },
            { "gated_mla", "1" },
            { "learnable_sink", "1" },
            { "sandwich_norm", "1" },
            { "enable_ihc", "1" },
            { "use_dsa", "1" },
            { "use_compressed_indexer", "1" },
            { "attention_bias", "0" },
            { "moe_router_use_sigmoid", "1" },
            { "moe_router_enable_expert_bias", "1" },
            { "layer_types", "sliding_attention,deepseek_sparse_attention,sliding_attention,deepseek_sparse_attention" },
            { "mlp_layer_types", "dense,sparse,sparse,sparse" },
        };
        for (const auto& e : kv) { k.push_back(e.first); v.push_back(e.second); }
        if (engram) {
            const std::pair<const char*, const char*> ek[] = {
                { "engram_max_ngram_size", "3" },
                { "engram_n_head_per_ngram", "2" },
                { "engram_n_embed_per_ngram", "128" },
                { "engram_layer_ids", "2" },
                { "engram_layer_head_vocab_sizes.2", "101,103,107,109" },
                { "engram_pad_id", "0" },
                { "engram_lookup_table_size", "1200" },
            };
            for (const auto& e : ek) { k.push_back(e.first); v.push_back(e.second); }
        }
        if (dfly) {
            const std::pair<const char*, const char*> dk[] = {
                { "dfly_num_hidden_layers", "1" },
                { "dfly_mask_token_id", "9" },
                { "dfly_context_local_window", "0" },
                { "dfly_target_index_topk", "16" },
                { "dfly_target_kv_layers", "1" },
                { "dfly_target_index_layer", "1" },
            };
            for (const auto& e : dk) { k.push_back(e.first); v.push_back(e.second); }
        }
        rebuild();
        meta.arch_id = "hyv4flash";
        meta.n_layers = 4;
        meta.n_embd = 256;
        meta.n_ff = 512;
        meta.n_head = 16;
        meta.n_head_kv = 1;
        meta.head_dim = 256;
        meta.n_vocab = 1200;
        meta.n_expert = 8;
        meta.n_expert_used = 2;
        meta.n_expert_shared = 1;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 10000.0f;
    }

    void set(const char* key, const char* val) {
        for (size_t i = 0; i < k.size(); ++i) {
            if (k[i] == key) {
                v[i] = val;
                rebuild();
                return;
            }
        }
        k.push_back(key);
        v.push_back(val);
        rebuild();
    }

    void rebuild() {
        kp.clear();
        vp.clear();
        for (size_t i = 0; i < k.size(); ++i) {
            kp.push_back(k[i].c_str());
            vp.push_back(v[i].c_str());
        }
        meta.n_kv = (int)kp.size();
        meta.kv_key = kp.data();
        meta.kv_val = vp.data();
    }
};

RadBuildCtx hy4_ctx(int kv_dtype, int rank, int world, int max_spec = 0, int shape_probe = 0) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = 64;
    c.max_seqs = 4;
    c.max_ctx = 256;
    c.max_spec = max_spec;
    c.kv_dtype = kv_dtype;
    c.shape_probe = shape_probe;
    return c;
}

const std::set<std::string>& libref_vocab_set() {
    static const std::set<std::string> vocab = [] {
        std::set<std::string> s;
        const char* home = std::getenv("RADIANCE_HOME");
        if (!home || !*home) return s;
        const std::string path = std::string(home) + "/kernels/libref.so";
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) return s;
        auto open_fn = (int (*)(void))dlsym(h, "rad_plugin_open");
        auto count_fn = (int (*)(void))dlsym(h, "rad_kernel_count");
        auto info_fn = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        if (open_fn && count_fn && info_fn && open_fn() == RAD_OK) {
            const int n = count_fn();
            for (int i = 0; i < n; ++i) {
                if (const RadKernelInfo* ki = info_fn(i)) {
                    if (ki->op && *ki->op) s.insert(ki->op);
                }
            }
        }
        return s;
    }();
    return vocab;
}

}  // namespace

TEST(hyv4flash_probe_flags_and_guards) {
    RadArchProbe pb{};
    CHECK_EQ(hyv4flash::probe(nullptr, &pb), RAD_E_INVAL);
    Hy4Meta plain(true, false);
    CHECK_EQ(hyv4flash::probe(&plain.meta, nullptr), RAD_E_INVAL);

    {
        EnvGuard eg("RADIANCE_HY4_SHAPE_PROBE", nullptr);
        REQUIRE_EQ(hyv4flash::probe(&plain.meta, &pb), RAD_OK);
        CHECK_EQ(pb.draft_depth_fixed, 0);
        CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
        CHECK_EQ(pb.kv_stream_ok, 1);
        CHECK_EQ(pb.control_vector_ok, 1);
        CHECK_EQ(pb.shape_probe_ok, 1);
    }
    {
        Hy4Meta dfly(true, true);
        REQUIRE_EQ(hyv4flash::probe(&dfly.meta, &pb), RAD_OK);
        CHECK_EQ(pb.draft_depth_fixed, 1);
    }
    {
        EnvGuard eg("RADIANCE_HY4_SHAPE_PROBE", "0");
        REQUIRE_EQ(hyv4flash::probe(&plain.meta, &pb), RAD_OK);
        CHECK_EQ(pb.shape_probe_ok, 0);
    }
}

TEST(hyv4flash_meta_validation_rejects_bad_configs) {
    {
        Hy4Meta m;
        m.set("use_mla", "0");
        RadBuilder b;
        b.kv_block = 4;
        const RadBuildCtx c = hy4_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        (void)stderr_of([&] { rc = hyv4flash::declare(&b, &m.meta, &c); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }
    {
        Hy4Meta m;
        m.set("attention_bias", "1");
        RadBuilder b;
        b.kv_block = 4;
        const RadBuildCtx c = hy4_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        (void)stderr_of([&] { rc = hyv4flash::declare(&b, &m.meta, &c); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }
    {
        Hy4Meta m;
        m.set("layer_types", "sliding_attention,deepseek_sparse_attention");
        RadBuilder b;
        b.kv_block = 4;
        const RadBuildCtx c = hy4_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        (void)stderr_of([&] { rc = hyv4flash::declare(&b, &m.meta, &c); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }
    {
        Hy4Meta m(true, false);
        m.set("engram_layer_head_vocab_sizes.2", "101,103");
        RadBuilder b;
        b.kv_block = 4;
        const RadBuildCtx c = hy4_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        (void)stderr_of([&] { rc = hyv4flash::declare(&b, &m.meta, &c); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }
    {
        Hy4Meta m;
        for (int bad_dt : { (int)RAD_F16, (int)RAD_F8E4M3 }) {
            RadBuilder b;
            b.kv_block = 4;
            const RadBuildCtx c = hy4_ctx(bad_dt, 0, 1);
            int rc = RAD_OK;
            (void)stderr_of([&] { rc = hyv4flash::declare(&b, &m.meta, &c); });
            CHECK_EQ(rc, RAD_E_UNSUPPORTED);
        }
    }
}

TEST(hyv4flash_declare_bf16_and_i8_kv_tp1_and_tp2_exact_indexer_default) {
    EnvGuard idx_guard("RADIANCE_HY4_INDEXER", nullptr);
    const std::set<std::string>& vocab = libref_vocab_set();

    for (int world : { 1, 2 }) {
        for (int kv_dt : { (int)RAD_BF16, (int)RAD_I8 }) {
            const int rank = world - 1;
            Hy4Meta m(true, false);
            RadBuilder b;
            b.kv_block = 4;
            if (!vocab.empty()) b.vocab = &vocab;
            const RadBuildCtx c = hy4_ctx(kv_dt, rank, world);
            int rc = RAD_OK;
            const std::string err = stderr_of([&] { rc = hyv4flash::declare(&b, &m.meta, &c); });
            if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            CHECK(b.logits != 0);
            CHECK(b.asked_undeclared.empty());

            int n_idx_exact = 0, n_idx_lossy = 0, n_ihc_pre = 0, n_engram_gate = 0, n_ar = 0;
            for (const auto& o : b.ops) {
                if (o.op == "idx_pool_gated" || o.op == "idx_score") ++n_idx_exact;
                if (o.op == "idx_pool_gated_fp8" || o.op == "idx_pool_gated_i8") ++n_idx_lossy;
                if (o.op == "ihc_pre" || o.op == "rmsnorm_ihc_junction") ++n_ihc_pre;
                if (o.op == "engram_gate" || o.op == "engram_gate_ihc_attn") ++n_engram_gate;
                if (o.op == "all_reduce") {
                    ++n_ar;
                    CHECK_EQ(pint(&o, "exact"), 1);
                    CHECK_EQ(pint(&o, "world_size"), world);
                }
            }
            CHECK(n_idx_exact > 0);
            CHECK_EQ(n_idx_lossy, 0);
            CHECK(n_ihc_pre > 0);
            CHECK(n_engram_gate > 0);
            if (world > 1) CHECK(n_ar > 0);
            else CHECK_EQ(n_ar, 0);

            bool found_i8_kv = false;
            for (const auto& g : b.kv_groups) {
                if (g.d.dtype == RAD_I8) found_i8_kv = true;
            }
            CHECK_EQ(found_i8_kv, kv_dt == (int)RAD_I8);
        }
    }
}

TEST(hyv4flash_declare_dfly2_and_shape_probe_isolation) {
    Hy4Meta m(true, true);
    RadBuilder full;
    full.kv_block = 4;
    const RadBuildCtx c_full = hy4_ctx(RAD_BF16, 0, 1, /*max_spec=*/3, /*shape_probe=*/0);
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = hyv4flash::declare(&full, &m.meta, &c_full); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);
    CHECK_EQ(full.drafter_name, std::string("dfly2"));
    CHECK_EQ(full.drafter.kind, (int)RAD_DRAFT_BLOCK);
    CHECK_EQ(full.drafter.depth, 3);
    CHECK_EQ(full.drafter.block, 4);
    bool has_dfly_sel = false;
    for (const auto& o : full.ops)
        if (o.op == "dfly_sel") has_dfly_sel = true;
    CHECK(has_dfly_sel);

    /* Capture real slot state pointer, run a shape_probe sizing declare, verify slot untouched. */
    const hyv4flash::Model* real_ptr = hyv4flash::models[0].get();
    REQUIRE(real_ptr != nullptr);
    RadBuilder small;
    small.kv_block = 4;
    RadBuildCtx c_small = hy4_ctx(RAD_BF16, 0, 1, /*max_spec=*/3, /*shape_probe=*/1);
    c_small.max_tok = 16;
    rc = RAD_OK;
    (void)stderr_of([&] { rc = hyv4flash::declare(&small, &m.meta, &c_small); });
    REQUIRE_EQ(rc, RAD_OK);
    CHECK_EQ(hyv4flash::models[0].get(), real_ptr);
}

TEST(hyv4flash_pass_key_separates_decode_regimes) {
    Hy4Meta m(false, false);
    RadBuilder b;
    b.kv_block = 4;
    const RadBuildCtx c = hy4_ctx(RAD_BF16, 0, 1);
    int rc = RAD_OK;
    (void)stderr_of([&] { rc = hyv4flash::declare(&b, &m.meta, &c); });
    REQUIRE_EQ(rc, RAD_OK);

    RadCtx fake_ctx{};
    RadBatch batch{};
    int32_t pos_dense[2] = { 4, 8 };
    int32_t pos_select[2] = { 4, 64 };  /* > dense_limit = group_topk(4) * ratio(4) = 16 */
    int32_t seq_ids[2] = { 0, 1 };
    int32_t out_ids[2] = { 0, 1 };
    int32_t seq_starts[3] = { 0, 1, 2 };

    batch.n_tok = 2;
    batch.n_seq = 2;
    batch.n_out = 2;
    batch.n_seq_decode = 2;
    batch.n_tok_decode = 2;
    batch.positions = pos_dense;
    batch.positions_h = pos_dense;
    batch.seq_ids = seq_ids;
    batch.out_ids = out_ids;
    batch.cu_seqlens = seq_starts;

    /* Prefill returns 0 (unrecorded). */
    batch.phase = RAD_PHASE_PREFILL;
    CHECK_EQ(hyv4flash::pass_key(&fake_ctx, &batch, nullptr), 0u);

    /* Draft passes return fixed non-zero keys. */
    batch.draft_pass = 1;
    CHECK_EQ(hyv4flash::pass_key(&fake_ctx, &batch, nullptr), 9u);
    batch.draft_pass = -1;
    CHECK_EQ(hyv4flash::pass_key(&fake_ctx, &batch, nullptr), 17u);
    batch.draft_pass = 0;

    /* Decode dense vs selecting produce distinct keys. */
    batch.phase = RAD_PHASE_DECODE;
    const uint64_t k_dense_all = hyv4flash::pass_key(&fake_ctx, &batch, nullptr);
    batch.positions = pos_select;
    batch.positions_h = pos_select;
    const uint64_t k_sel_all = hyv4flash::pass_key(&fake_ctx, &batch, nullptr);
    batch.n_out = 1;
    const uint64_t k_sel_sub = hyv4flash::pass_key(&fake_ctx, &batch, nullptr);

    CHECK(k_dense_all != 0u);
    CHECK(k_sel_all != k_dense_all);
    CHECK(k_sel_sub != k_sel_all);
}

RAD_TEST_MAIN()
