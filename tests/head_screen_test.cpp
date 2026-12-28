/* head_screen_test.cpp -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * Comprehensive unit, recall, parity, TP2, fallback-matrix, and hostile-boundary tests
 * for Track A1: 3-Bit Lloyd-Max (group=128) head_screen -> exact Top-K rescoring.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_core.h"

#ifdef RAD_OMNI_ONLY
#include "build/rad_build.h"
#include "fleet/config.h"
#include "head_screen.h"
#include "omni_head_screen.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace rad;

TEST(head_screen_abi53_frozen) {
    CHECK_EQ(RAD_ABI_VERSION, 53u);
}

#ifdef RAD_OMNI_ONLY

namespace {

struct PluginApi {
    void* handle = nullptr;
    int (*kernel_count)(void) = nullptr;
    const RadKernelInfo* (*kernel_at)(int) = nullptr;

    ~PluginApi() { if (handle) dlclose(handle); }

    bool load(const std::string& path) {
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) return false;
        kernel_count = reinterpret_cast<int (*)(void)>(dlsym(handle, "rad_kernel_count"));
        kernel_at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(handle, "rad_kernel_at"));
        return kernel_count && kernel_at;
    }

    const RadKernelInfo* find_op(const char* op) const {
        if (!kernel_count || !kernel_at) return nullptr;
        const int n = kernel_count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = kernel_at(i);
            if (k && k->op && std::strcmp(k->op, op) == 0) return k;
        }
        return nullptr;
    }
};

static std::string find_plugin(const char* name) {
    const char* home = std::getenv("RADIANCE_HOME");
    std::vector<std::string> dirs;
    if (home && *home) dirs.push_back(std::string(home) + "/kernels");
    dirs.push_back("./radiance_home/kernels");
    dirs.push_back("../radiance_home/kernels");
    for (const auto& d : dirs) {
        std::string p = d + "/" + name;
        if (FILE* f = std::fopen(p.c_str(), "rb")) {
            std::fclose(f);
            return p;
        }
    }
    return {};
}

static RadTensor mk_t2(void* data, uint32_t dt, int64_t d0, int64_t d1) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0; t.shape[1] = d1;
    t.stride[0] = d1; t.stride[1] = 1;
    return t;
}

static RadParam mk_pi(const char* k, int64_t v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = (long long)v; return p;
}

static RadParam mk_ps(const char* k, const char* s) {
    RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = s; return p;
}

static int64_t i8_lm_row_bytes(int64_t K) {
    const int64_t used = K + 2 * (K / 128);
    return (used + 15) & ~(int64_t)15;
}

}  /* namespace */

TEST(head_screen_default_config_is_off) {
    Config c{};
    CHECK(c.head_screen == HeadScreenMode::Off);
    CHECK_EQ(c.head_screen_k, 256);
    CHECK_EQ(c.head_screen_max_m, 16);
    CHECK(!c.head_screen_eval);

    const char* argv_on[] = { "radiance", "--model", "/m/x.rad",
                              "--head-screen", "on", "--head-screen-k", "128",
                              "--head-screen-max-m", "8", "--head-screen-eval" };
    Config c2{};
    CHECK_EQ(config_parse(10, const_cast<char**>(argv_on), &c2), RAD_OK);
    CHECK(c2.head_screen == HeadScreenMode::On);
    CHECK_EQ(c2.head_screen_k, 128);
    CHECK_EQ(c2.head_screen_max_m, 8);
    CHECK(c2.head_screen_eval);

    const char* argv_auto[] = { "radiance", "--model", "/m/x.rad", "--head-screen", "auto" };
    Config c3{};
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_auto), &c3), RAD_OK);
    CHECK(c3.head_screen == HeadScreenMode::Auto);

    const char* argv_bad[] = { "radiance", "--model", "/m/x.rad", "--head-screen", "bogus" };
    Config c4{};
    CHECK(config_parse(5, const_cast<char**>(argv_bad), &c4) < 0);

    /* --head-screen-max-m upper bound: 128 accepted, 129 rejected. */
    const char* argv_m128[] = { "radiance", "--model", "/m/x.rad", "--head-screen-max-m", "128" };
    Config c5{};
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_m128), &c5), RAD_OK);
    CHECK_EQ(c5.head_screen_max_m, 128);
    const char* argv_m129[] = { "radiance", "--model", "/m/x.rad", "--head-screen-max-m", "129" };
    Config c6{};
    CHECK(config_parse(5, const_cast<char**>(argv_m129), &c6) < 0);

    /* YAML fleet config boolean flag parsing for head-screen-eval: true (regression for "" vs nullptr). */
    const std::string yaml_eval =
        "models:\n"
        "  test-hs:\n"
        "    model: /m/x.rad\n"
        "    head-screen: on\n"
        "    head-screen-k: 256\n"
        "    head-screen-max-m: 64\n"
        "    head-screen-eval: true\n";
    fleet::FleetConfig fc{};
    CHECK_EQ(fleet::parse(yaml_eval, "hs.yaml", &fc, /*dry_run=*/true), RAD_OK);
    CHECK_EQ(fc.models.size(), (size_t)1);
    CHECK(fc.models[0].cfg.head_screen == HeadScreenMode::On);
    CHECK_EQ(fc.models[0].cfg.head_screen_k, 256);
    CHECK_EQ(fc.models[0].cfg.head_screen_max_m, 64);
    CHECK(fc.models[0].cfg.head_screen_eval);

    const std::string yaml_eval_false =
        "models:\n"
        "  test-hs:\n"
        "    model: /m/x.rad\n"
        "    head-screen: on\n"
        "    head-screen-eval: false\n";
    fleet::FleetConfig fc_off{};
    CHECK_EQ(fleet::parse(yaml_eval_false, "hs_off.yaml", &fc_off, /*dry_run=*/true), RAD_OK);
    CHECK_EQ(fc_off.models.size(), (size_t)1);
    CHECK(!fc_off.models[0].cfg.head_screen_eval);
}

TEST(head_screen_lloyd_max_3bit_pack_sqnr_and_edge_cases) {
    const int64_t K = 512;
    const int64_t rb = rad_hs::row_bytes(K);
    CHECK_EQ(rb % 16, 0);
    CHECK_EQ(rb, ((4 * 50 + 15) & ~15));

    std::mt19937 rng(1337u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w(K), x(K);
    for (int64_t i = 0; i < K; ++i) { w[i] = nd(rng); x[i] = nd(rng); }

    std::vector<uint8_t> packed(rb, 0xAAu);
    rad_hs::pack_row_f32(w.data(), K, packed.data());

    /* Verify padding bytes zeroed. */
    const int64_t used = rad_hs::code_bytes(K) + rad_hs::scale_bytes(K);
    for (int64_t i = used; i < rb; ++i) CHECK_EQ(packed[i], 0u);

    /* Verify SQNR > 13.5 dB on unit Gaussian (theoretical 3-bit Lloyd-Max is ~14.6 dB). */
    const uint32_t* words = reinterpret_cast<const uint32_t*>(packed.data());
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(packed.data() + rad_hs::code_bytes(K));
    double sig = 0.0, err = 0.0;
    for (int64_t g = 0; g < K / 128; ++g) {
        const float sc = rad_hs::f16_to_f32(scales[g]);
        for (int s = 0; s < 4; ++s) {
            const int64_t woff = (g * 4 + s) * 3;
            const uint32_t b0 = words[woff + 0];
            const uint32_t b1 = words[woff + 1];
            const uint32_t b2 = words[woff + 2];
            for (int j = 0; j < 32; ++j) {
                const float recon = sc * rad_hs::centroid_from_bits(
                    (b0 >> j) & 1u, (b1 >> j) & 1u, (b2 >> j) & 1u);
                const float orig = w[g * 128 + s * 32 + j];
                sig += (double)orig * orig;
                err += (double)(orig - recon) * (orig - recon);
            }
        }
    }
    const double sqnr_db = 10.0 * std::log10(sig / std::max(err, 1e-12));
    CHECK(sqnr_db > 13.5);

    /* Zero group produces zero scale and exact zero dot. */
    std::vector<float> z(K, 0.0f);
    rad_hs::pack_row_f32(z.data(), K, packed.data());
    CHECK_EQ(rad_hs::dot_row_f32(x.data(), packed.data(), K), 0.0f);
}

TEST(head_screen_ref_and_avx_recall_and_exact_rescore) {
    const std::string ref_path = find_plugin("libref.so");
    CHECK(!ref_path.empty());
    PluginApi ref;
    CHECK(ref.load(ref_path));

    const RadKernelInfo* r_pack = ref.find_op("head_screen_pack_3bit_g128");
    const RadKernelInfo* r_scr  = ref.find_op("head_screen_top256_3bit_g128");
    const RadKernelInfo* r_res  = ref.find_op("logits_gemm_indexed");
    const RadKernelInfo* r_full = ref.find_op("logits_gemm");
    CHECK(r_pack && r_scr && r_res && r_full);

    /* Load libavx if present (x86-64 builds). */
    const std::string avx_path = find_plugin("libavx.so");
    PluginApi avx;
    const bool have_avx = !avx_path.empty() && avx.load(avx_path);
    const RadKernelInfo* a_pack = have_avx ? avx.find_op("head_screen_pack_3bit_g128") : nullptr;
    const RadKernelInfo* a_scr  = have_avx ? avx.find_op("head_screen_top256_3bit_g128") : nullptr;
    const RadKernelInfo* a_res  = have_avx ? avx.find_op("logits_gemm_indexed") : nullptr;
    if (have_avx) CHECK(a_pack && a_scr && a_res);

    /* Realistic heavy-tailed + Gaussian lm_head weights (V = 4096, K = 512, M = 4). */
    const int64_t NV = 4096, NE = 512, M = 4, TOPK = 256, NEX = 3;
    const int64_t PRB = rad_hs::row_bytes(NE);
    std::mt19937 rng(2026u);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    std::vector<uint16_t> w_bf16(NV * NE), x_bf16(M * NE);
    for (int64_t i = 0; i < NV * NE; ++i) {
        float v = nd(rng);
        if ((i % 257) == 0) v *= 3.5f;  /* heavy-tailed outlier channel */
        w_bf16[i] = rad_f32_to_bf16(v);
    }
    for (int64_t m = 0; m < M; ++m) {
        /* Make top-16 tokens clearly separated + realistic background distribution. */
        for (int64_t d = 0; d < NE; ++d) x_bf16[m * NE + d] = rad_f32_to_bf16(nd(rng));
    }

    std::vector<float> full_logits(M * NV, 0.0f);
    RadParam p_full[4] = { mk_pi("M", M), mk_pi("n_vocab", NV), mk_pi("n_embd", NE), mk_ps("dtype", "bf16") };
    RadTensor t_full[3] = { mk_t2(x_bf16.data(), RAD_BF16, M, NE),
                            mk_t2(w_bf16.data(), RAD_BF16, NV, NE),
                            mk_t2(full_logits.data(), RAD_F32, M, NV) };
    RadArgs a_full{}; a_full.t = t_full; a_full.n_t = 3; a_full.p = p_full; a_full.n_p = 4;
    CHECK_EQ(r_full->launch(&a_full, nullptr), RAD_OK);

    std::vector<uint8_t> packed_ref(NV * PRB, 0u);
    RadParam p_pack[2] = { mk_pi("n_vocab", NV), mk_pi("n_embd", NE) };
    RadTensor t_pack[2] = { mk_t2(w_bf16.data(), RAD_BF16, NV, NE),
                            mk_t2(packed_ref.data(), RAD_U8, NV, PRB) };
    RadArgs a_pack_args{}; a_pack_args.t = t_pack; a_pack_args.n_t = 2; a_pack_args.p = p_pack; a_pack_args.n_p = 2;
    CHECK_EQ(r_pack->launch(&a_pack_args, nullptr), RAD_OK);

    std::vector<int32_t> cid_ref(M * TOPK, -1);
    std::vector<float> cv_ref(M * TOPK, 0.0f);
    RadParam p_scr[5] = { mk_pi("M", M), mk_pi("n_vocab", NV), mk_pi("n_embd", NE),
                          mk_pi("k", TOPK), mk_ps("dtype", "bf16") };
    RadTensor t_scr[4] = { mk_t2(x_bf16.data(), RAD_BF16, M, NE),
                           mk_t2(packed_ref.data(), RAD_U8, NV, PRB),
                           mk_t2(cid_ref.data(), RAD_I32, M, TOPK),
                           mk_t2(cv_ref.data(), RAD_F32, M, TOPK) };
    RadArgs a_scr_args{}; a_scr_args.t = t_scr; a_scr_args.n_t = 4; a_scr_args.p = p_scr; a_scr_args.n_p = 5;
    CHECK_EQ(r_scr->launch(&a_scr_args, nullptr), RAD_OK);

    /* Hostile extra_idx: duplicate ids, out-of-range id, negative id, valid tail id. */
    std::vector<int32_t> extra_idx = {
        7, 7, -1,
        123, 999999, 123,
        4095, 0, -5,
        2048, 2048, 17
    };
    std::vector<float> hs_logits(M * NV, 0.0f);
    RadParam p_res[7] = { mk_pi("M", M), mk_pi("n_vocab", NV), mk_pi("n_embd", NE),
                          mk_pi("k", TOPK), mk_ps("dtype", "bf16"),
                          mk_pi("vocab_off", 0), mk_pi("n_extra", NEX) };
    RadTensor t_res[5] = { mk_t2(x_bf16.data(), RAD_BF16, M, NE),
                           mk_t2(w_bf16.data(), RAD_BF16, NV, NE),
                           mk_t2(cid_ref.data(), RAD_I32, M, TOPK),
                           mk_t2(hs_logits.data(), RAD_F32, M, NV),
                           mk_t2(extra_idx.data(), RAD_I32, M, NEX) };
    RadArgs a_res_args{}; a_res_args.t = t_res; a_res_args.n_t = 5; a_res_args.p = p_res; a_res_args.n_p = 7;
    CHECK_EQ(r_res->launch(&a_res_args, nullptr), RAD_OK);

    /* Check 100% Top-1 & Top-16 recall, exact rescore parity, and -inf non-candidates. */
    for (int64_t m = 0; m < M; ++m) {
        std::vector<int32_t> order(NV);
        for (int64_t v = 0; v < NV; ++v) order[v] = (int32_t)v;
        std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](int32_t a1, int32_t b1) {
            return rad_hs::better(full_logits[m * NV + a1], a1, full_logits[m * NV + b1], b1);
        });
        std::set<int32_t> cset(cid_ref.begin() + m * TOPK, cid_ref.begin() + (m + 1) * TOPK);
        /* 100% Top-1 and Top-16 recall! */
        for (int r = 0; r < 16; ++r) CHECK(cset.count(order[r]) == 1u);

        std::set<int32_t> active = cset;
        for (int64_t e = 0; e < NEX; ++e) {
            const int32_t gid = extra_idx[m * NEX + e];
            if (gid >= 0 && gid < NV) active.insert(gid);
        }
        for (int64_t v = 0; v < NV; ++v) {
            const float got = hs_logits[m * NV + v];
            if (active.count((int32_t)v)) {
                CHECK(std::fabs(got - full_logits[m * NV + v]) < 1e-4f);
            } else {
                CHECK(std::isinf(got) && got < 0.0f);
            }
        }
    }

    /* Verify libavx exact parity vs libref. */
    if (have_avx) {
        std::vector<uint8_t> packed_avx(NV * PRB, 0u);
        RadTensor t_ap[2] = { mk_t2(w_bf16.data(), RAD_BF16, NV, NE),
                              mk_t2(packed_avx.data(), RAD_U8, NV, PRB) };
        RadArgs aa_p{}; aa_p.t = t_ap; aa_p.n_t = 2; aa_p.p = p_pack; aa_p.n_p = 2;
        CHECK_EQ(a_pack->launch(&aa_p, nullptr), RAD_OK);
        CHECK(packed_avx == packed_ref);

        std::vector<int32_t> cid_avx(M * TOPK, -1);
        std::vector<float> cv_avx(M * TOPK, 0.0f);
        RadTensor t_as[4] = { mk_t2(x_bf16.data(), RAD_BF16, M, NE),
                              mk_t2(packed_avx.data(), RAD_U8, NV, PRB),
                              mk_t2(cid_avx.data(), RAD_I32, M, TOPK),
                              mk_t2(cv_avx.data(), RAD_F32, M, TOPK) };
        RadArgs aa_s{}; aa_s.t = t_as; aa_s.n_t = 4; aa_s.p = p_scr; aa_s.n_p = 5;
        CHECK_EQ(a_scr->launch(&aa_s, nullptr), RAD_OK);
        CHECK(cid_avx == cid_ref);

        std::vector<float> log_avx(M * NV, 0.0f);
        RadTensor t_ar[5] = { mk_t2(x_bf16.data(), RAD_BF16, M, NE),
                              mk_t2(w_bf16.data(), RAD_BF16, NV, NE),
                              mk_t2(cid_avx.data(), RAD_I32, M, TOPK),
                              mk_t2(log_avx.data(), RAD_F32, M, NV),
                              mk_t2(extra_idx.data(), RAD_I32, M, NEX) };
        RadArgs aa_r{}; aa_r.t = t_ar; aa_r.n_t = 5; aa_r.p = p_res; aa_r.n_p = 7;
        CHECK_EQ(a_res->launch(&aa_r, nullptr), RAD_OK);
        for (int64_t i = 0; i < M * NV; ++i) {
            if (std::isinf(hs_logits[i])) {
                CHECK(std::isinf(log_avx[i]) && log_avx[i] < 0.0f);
            } else {
                CHECK(std::fabs(log_avx[i] - hs_logits[i]) < 1e-4f);
            }
        }
    }
}

TEST(head_screen_small_vocab_ties_tp2_and_i8_lm) {
    const std::string ref_path = find_plugin("libref.so");
    CHECK(!ref_path.empty());
    PluginApi ref;
    CHECK(ref.load(ref_path));
    const RadKernelInfo* r_pack = ref.find_op("head_screen_pack_3bit_g128");
    const RadKernelInfo* r_scr  = ref.find_op("head_screen_top256_3bit_g128");
    const RadKernelInfo* r_res  = ref.find_op("logits_gemm_indexed");
    CHECK(r_pack && r_scr && r_res);

    /* 1. Small vocab V=37 < K=256 with identical tied rows -> ascending ids 0..36 then -1 pads. */
    const int64_t NV_S = 37, NE = 256, TOPK = 256;
    const int64_t PRB = rad_hs::row_bytes(NE);
    std::vector<uint16_t> w_tied(NV_S * NE, rad_f32_to_bf16(0.5f));
    std::vector<uint16_t> x_one(NE, rad_f32_to_bf16(1.0f));
    std::vector<uint8_t> packed_s(NV_S * PRB, 0u);
    std::vector<int32_t> cid_s(TOPK, -99);
    std::vector<float> cv_s(TOPK, 0.0f);

    RadParam pp[2] = { mk_pi("n_vocab", NV_S), mk_pi("n_embd", NE) };
    RadTensor tp[2] = { mk_t2(w_tied.data(), RAD_BF16, NV_S, NE),
                        mk_t2(packed_s.data(), RAD_U8, NV_S, PRB) };
    RadArgs ap{}; ap.t = tp; ap.n_t = 2; ap.p = pp; ap.n_p = 2;
    CHECK_EQ(r_pack->launch(&ap, nullptr), RAD_OK);

    RadParam ps[5] = { mk_pi("M", 1), mk_pi("n_vocab", NV_S), mk_pi("n_embd", NE),
                       mk_pi("k", TOPK), mk_ps("dtype", "bf16") };
    RadTensor ts[4] = { mk_t2(x_one.data(), RAD_BF16, 1, NE),
                        mk_t2(packed_s.data(), RAD_U8, NV_S, PRB),
                        mk_t2(cid_s.data(), RAD_I32, 1, TOPK),
                        mk_t2(cv_s.data(), RAD_F32, 1, TOPK) };
    RadArgs as{}; as.t = ts; as.n_t = 4; as.p = ps; as.n_p = 5;
    CHECK_EQ(r_scr->launch(&as, nullptr), RAD_OK);
    for (int i = 0; i < NV_S; ++i) CHECK_EQ(cid_s[i], i);
    for (int i = NV_S; i < TOPK; ++i) {
        CHECK_EQ(cid_s[i], -1);
        CHECK(std::isinf(cv_s[i]) && cv_s[i] < 0.0f);
    }

    /* 2. TP=2 vocab-parallel + INT8 lm_row test: rank 0 owns [0..512), rank 1 owns [512..1024). */
    const int64_t V_LOC = 512, I8RB = i8_lm_row_bytes(NE);
    std::mt19937 rng(99u);
    std::uniform_int_distribution<int> idist(-120, 120);
    std::vector<uint8_t> wi8_r0(V_LOC * I8RB, 0u), wi8_r1(V_LOC * I8RB, 0u);
    auto fill_i8 = [&](std::vector<uint8_t>& buf) {
        for (int64_t v = 0; v < V_LOC; ++v) {
            uint8_t* rp = &buf[v * I8RB];
            int8_t* c = reinterpret_cast<int8_t*>(rp);
            uint16_t* sc = reinterpret_cast<uint16_t*>(rp + NE);
            for (int64_t d = 0; d < NE; ++d) c[d] = (int8_t)idist(rng);
            for (int64_t g = 0; g < NE / 128; ++g) sc[g] = rad_f32_to_bf16(0.02f);
        }
    };
    fill_i8(wi8_r0);
    fill_i8(wi8_r1);

    std::vector<uint8_t> p0(V_LOC * PRB), p1(V_LOC * PRB);
    std::vector<int32_t> c0(64, -1), c1(64, -1);
    std::vector<float> l0(V_LOC, 0.0f), l1(V_LOC, 0.0f);
    std::vector<int32_t> g_draft = { 17, 700 };  /* 17 on rank 0, 700 (local 188) on rank 1! */

    auto run_rank = [&](std::vector<uint8_t>& wi8, std::vector<uint8_t>& pk,
                        std::vector<int32_t>& cid, std::vector<float>& lg, int64_t voff) {
        RadParam p_pk[2] = { mk_pi("n_vocab", V_LOC), mk_pi("n_embd", NE) };
        RadTensor t_pk[2] = { mk_t2(wi8.data(), RAD_I8, V_LOC, NE),
                              mk_t2(pk.data(), RAD_U8, V_LOC, PRB) };
        RadArgs a_pk{}; a_pk.t = t_pk; a_pk.n_t = 2; a_pk.p = p_pk; a_pk.n_p = 2;
        CHECK_EQ(r_pack->launch(&a_pk, nullptr), RAD_OK);

        RadParam p_sc[5] = { mk_pi("M", 1), mk_pi("n_vocab", V_LOC), mk_pi("n_embd", NE),
                             mk_pi("k", 64), mk_ps("dtype", "bf16") };
        RadTensor t_sc[4] = { mk_t2(x_one.data(), RAD_BF16, 1, NE),
                              mk_t2(pk.data(), RAD_U8, V_LOC, PRB),
                              mk_t2(cid.data(), RAD_I32, 1, 64), RadTensor{} };
        RadArgs a_sc{}; a_sc.t = t_sc; a_sc.n_t = 4; a_sc.p = p_sc; a_sc.n_p = 5;
        CHECK_EQ(r_scr->launch(&a_sc, nullptr), RAD_OK);

        RadParam p_rs[7] = { mk_pi("M", 1), mk_pi("n_vocab", V_LOC), mk_pi("n_embd", NE),
                             mk_pi("k", 64), mk_ps("dtype", "bf16"),
                             mk_pi("vocab_off", voff), mk_pi("n_extra", 2) };
        RadTensor t_rs[5] = { mk_t2(x_one.data(), RAD_BF16, 1, NE),
                              mk_t2(wi8.data(), RAD_I8, V_LOC, NE),
                              mk_t2(cid.data(), RAD_I32, 1, 64),
                              mk_t2(lg.data(), RAD_F32, 1, V_LOC),
                              mk_t2(g_draft.data(), RAD_I32, 1, 2) };
        RadArgs a_rs{}; a_rs.t = t_rs; a_rs.n_t = 5; a_rs.p = p_rs; a_rs.n_p = 7;
        CHECK_EQ(r_res->launch(&a_rs, nullptr), RAD_OK);
    };
    run_rank(wi8_r0, p0, c0, l0, 0);
    run_rank(wi8_r1, p1, c1, l1, V_LOC);

    /* Both rank 0's global token 17 and rank 1's global token 700 (local 188) MUST be finite! */
    CHECK(std::isfinite(l0[17]));
    CHECK(std::isfinite(l1[700 - V_LOC]));
}

TEST(head_screen_fallback_safety_matrix) {
    HeadScreenStepQuery base{};
    base.mode       = HeadScreenMode::On;
    base.site_ready = true;
    base.k          = 256;
    base.max_m      = 16;
    base.max_extra  = 8;
    base.n_out      = 1;

    HeadScreenRowReq req{};
    req.first_row = 0;
    req.n_probs   = -1;

    /* 1. Normal decode -> active, no extra_ids. */
    {
        auto d = evaluate_head_screen_step(base, &req, 1);
        CHECK(d.active);
        CHECK(!d.has_extra);
    }
    /* 2. Large batch M > max_m -> bypass. */
    {
        auto q = base; q.n_out = 17;
        auto d = evaluate_head_screen_step(q, &req, 1);
        CHECK(!d.active);
    }
    /* 3. Eager grammar -> bypass. */
    {
        auto r = req; r.has_grammar = true; r.grammar_lazy = false;
        CHECK(!evaluate_head_screen_step(base, &r, 1).active);
    }
    /* 4. Lazy grammar untriggered -> active; triggered -> bypass; ahead -> bypass. */
    {
        auto r = req; r.has_grammar = true; r.grammar_lazy = true; r.grammar_constraining = false;
        CHECK(evaluate_head_screen_step(base, &r, 1).active);
        r.grammar_constraining = true;
        CHECK(!evaluate_head_screen_step(base, &r, 1).active);
        r.grammar_constraining = false;
        auto q = base; q.ahead_step = true;
        CHECK(!evaluate_head_screen_step(q, &r, 1).active);
    }
    /* 5. Logprobs -> bypass; top_k > K -> bypass; logit_modifier -> bypass. */
    {
        auto r = req; r.n_probs = 0;
        CHECK(!evaluate_head_screen_step(base, &r, 1).active);
        r = req; r.top_k = 512;
        CHECK(!evaluate_head_screen_step(base, &r, 1).active);
        r = req; r.has_logit_modifier = true;
        CHECK(!evaluate_head_screen_step(base, &r, 1).active);
    }
    /* 6. KLD safety: --kld-record ALWAYS bypasses; --kld-ref bypasses unless --head-screen-eval.
     *    When --kld-ref --head-screen-eval is active, prefill scoring steps have n_out <= max_m
     *    with 0 or 1 produces_token sampler rows and MUST activate cleanly! */
    {
        auto q = base; q.kld_record = true; q.head_screen_eval = true;
        CHECK(!evaluate_head_screen_step(q, &req, 1).active);
        CHECK(!evaluate_head_screen_step(q, nullptr, 0).active);
        /* Combined kld_record + kld_ref + head_screen_eval MUST still fail closed! */
        q.kld_ref = true;
        CHECK(!evaluate_head_screen_step(q, &req, 1).active);
        CHECK(!evaluate_head_screen_step(q, nullptr, 0).active);
        q = base; q.kld_ref = true; q.head_screen_eval = false;
        CHECK(!evaluate_head_screen_step(q, &req, 1).active);
        CHECK(!evaluate_head_screen_step(q, nullptr, 0).active);
        q.head_screen_eval = true;
        CHECK(evaluate_head_screen_step(q, &req, 1).active);
        /* KLD prefill chunk (n_out=64, 0 sampler rows) -> active! */
        q.max_m = 64; q.n_out = 64;
        CHECK(evaluate_head_screen_step(q, nullptr, 0).active);
        /* KLD doc-ending chunk (n_out=64, 1 produces_token row != 64) -> active! */
        CHECK(evaluate_head_screen_step(q, &req, 1).active);
        /* KLD chunk with a sampler row that has a logit modifier MUST still fail closed! */
        {
            auto rm = req; rm.has_logit_modifier = true;
            CHECK(!evaluate_head_screen_step(q, &rm, 1).active);
        }
        /* KLD prefill chunk exceeding max_m -> still bypasses! */
        q.n_out = 65;
        CHECK(!evaluate_head_screen_step(q, nullptr, 0).active);
        /* KLD ahead_step -> bypasses defensively. */
        q.n_out = 64; q.ahead_step = true;
        CHECK(!evaluate_head_screen_step(q, nullptr, 0).active);
    }
    /* 7. Speculative verify: greedy linear host drafts inject into extra_ids;
     *    non-greedy, ahead_step, tree, coupled, and device-only drafts ALL fail closed! */
    {
        int32_t drafts[3] = { 101, 202, 303 };
        auto q = base; q.n_out = 4;
        auto r = req; r.n_spec = 3; r.is_greedy = true; r.host_draft_tokens = drafts;
        auto d = evaluate_head_screen_step(q, &r, 1);
        CHECK(d.active);
        CHECK(d.has_extra);
        CHECK_EQ((int)d.extra_ids.size(), 4 * 8);
        CHECK_EQ(d.extra_ids[0 * 8], 101);
        CHECK_EQ(d.extra_ids[1 * 8], 202);
        CHECK_EQ(d.extra_ids[2 * 8], 303);
        CHECK_EQ(d.extra_ids[3 * 8], -1);  /* bonus row has no draft token */

        auto rng_req = r; rng_req.is_greedy = false;
        CHECK(!evaluate_head_screen_step(q, &rng_req, 1).active);
        auto qa = q; qa.ahead_step = true;
        CHECK(!evaluate_head_screen_step(qa, &r, 1).active);
        auto rt = r; rt.has_tree_verify = true;
        CHECK(!evaluate_head_screen_step(q, &rt, 1).active);
        auto rd = r; rd.device_only_drafts = true;
        CHECK(!evaluate_head_screen_step(q, &rd, 1).active);
        auto qc = q; qc.draft_coupling = true;
        CHECK(!evaluate_head_screen_step(qc, &r, 1).active);
    }
    /* 8. Think-exit / loop-breaker / forced close / TokenScores / mguard -> bypass. */
    {
        auto q = base; q.has_think_or_loop_bias = true;
        CHECK(!evaluate_head_screen_step(q, &req, 1).active);
        q = base; q.has_think_exit_forced = true;
        CHECK(!evaluate_head_screen_step(q, &req, 1).active);
        q = base; q.has_score_rows = true;
        CHECK(!evaluate_head_screen_step(q, &req, 1).active);
        q = base; q.has_mguard = true;
        CHECK(!evaluate_head_screen_step(q, &req, 1).active);
    }
    /* 9. Fail-closed structural coverage: empty reqs, unknown req, row coverage mismatch,
     *    and ahead_step pending guard (think_loop_guard / loop_breaker / CAST route). */
    {
        CHECK(!evaluate_head_screen_step(base, nullptr, 0).active);
        CHECK(!evaluate_head_screen_step(base, &req, 0).active);
        auto ru = req; ru.has_unknown_req = true;
        CHECK(!evaluate_head_screen_step(base, &ru, 1).active);
        auto qm = base; qm.n_out = 2; /* 1 req covers 1 row != 2 */
        CHECK(!evaluate_head_screen_step(qm, &req, 1).active);
        auto qa = base; qa.ahead_step = true; qa.has_ahead_pending_guard = true;
        CHECK(!evaluate_head_screen_step(qa, &req, 1).active);
        qa.has_ahead_pending_guard = false;
        CHECK(evaluate_head_screen_step(qa, &req, 1).active);
    }
}

TEST(head_screen_ctx_pass_key_drafter_invariance) {
    /* Ctx::pass_key must distinguish head_screen states on trunk passes (draft_pass==0, enc==0,
     * gen==0), and remain 100% INVARIANT across head_screen toggles on drafter/encoder/gen passes
     * so stale trunk flags can never fragment drafter PassTape recordings. */
    Ctx ctx;
    RadBatch b_trunk{};
    b_trunk.n_tok = 1; b_trunk.n_out = 1;
    b_trunk.draft_pass = 0; b_trunk.enc = 0; b_trunk.gen = 0;

    ctx.set_head_screen_step(false, false);
    const uint64_t k_trunk_off = ctx.pass_key(&b_trunk);
    ctx.set_head_screen_step(true, false);
    const uint64_t k_trunk_on = ctx.pass_key(&b_trunk);
    ctx.set_head_screen_step(true, true);
    const uint64_t k_trunk_ex = ctx.pass_key(&b_trunk);
    CHECK(k_trunk_off != 0u);
    CHECK(k_trunk_off != k_trunk_on);
    CHECK(k_trunk_on != k_trunk_ex);
    CHECK(k_trunk_off != k_trunk_ex);

    auto check_invariant = [&](RadBatch b) {
        ctx.set_head_screen_step(false, false);
        const uint64_t k0 = ctx.pass_key(&b);
        ctx.set_head_screen_step(true, false);
        const uint64_t k1 = ctx.pass_key(&b);
        ctx.set_head_screen_step(true, true);
        const uint64_t k2 = ctx.pass_key(&b);
        CHECK_EQ(k0, k1);
        CHECK_EQ(k1, k2);
    };
    RadBatch b_draft = b_trunk; b_draft.draft_pass = 1;
    check_invariant(b_draft);
    RadBatch b_enc = b_trunk; b_enc.enc = 1;
    check_invariant(b_enc);
    RadBatch b_gen = b_trunk; b_gen.gen = 1;
    check_invariant(b_gen);
}

TEST(head_screen_fp16_subnormals_pad_nan_and_misaligned_host) {
    /* 1. Exact IEEE-754 binary16 subnormal decode & round-trip (regression for off-by-2 bug). */
    const float smallest_sub = std::ldexp(1.0f, -24);  /* 0x0001 = 2^-24 */
    const float half_min_norm = std::ldexp(1.0f, -15); /* 0x0200 = 2^-15 */
    const float min_norm = std::ldexp(1.0f, -14);      /* 0x0400 = 2^-14 */
    const float max_sub = std::ldexp(1023.0f, -24);    /* 0x03ff = 1023 * 2^-24 */
    CHECK(rad_hs::f16_to_f32(0x0001u) == smallest_sub);
    CHECK(rad_hs::f16_to_f32(0x8001u) == -smallest_sub);
    CHECK(rad_hs::f16_to_f32(0x0200u) == half_min_norm);
    CHECK(rad_hs::f16_to_f32(0x03ffu) == max_sub);
    CHECK(rad_hs::f16_to_f32(0x0400u) == min_norm);
    CHECK_EQ(rad_hs::f32_to_f16_finite(smallest_sub), (uint16_t)0x0001u);
    CHECK_EQ(rad_hs::f32_to_f16_finite(half_min_norm), (uint16_t)0x0200u);
    CHECK_EQ(rad_hs::f32_to_f16_finite(max_sub), (uint16_t)0x03ffu);
    CHECK_EQ(rad_hs::f32_to_f16_finite(min_norm), (uint16_t)0x0400u);

    /* Pack & dot a subnormal-RMS group (~2^-17) and verify scale + reconstruction accuracy. */
    std::vector<float> sub_row(128);
    for (int i = 0; i < 128; ++i)
        sub_row[i] = std::ldexp(1.0f, -17) * ((i & 1) ? 1.5f : -1.5f);
    std::vector<uint8_t> sub_pk((size_t)rad_hs::row_bytes(128), 0u);
    rad_hs::pack_row_f32(sub_row.data(), 128, sub_pk.data());
    const float dot_sub = rad_hs::dot_row_f32(sub_row.data(), sub_pk.data(), 128);
    float exact_sub = 0.0f;
    for (float v : sub_row) exact_sub += v * v;
    CHECK(dot_sub > 0.7f * exact_sub && dot_sub < 1.3f * exact_sub);

    /* 2. kPadIdx must sort strictly worse than EVERY real entry, including NaN! */
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    CHECK(rad_hs::better(qnan, 0, -INFINITY, rad_hs::kPadIdx));
    CHECK(!rad_hs::better(-INFINITY, rad_hs::kPadIdx, qnan, 0));
    CHECK(rad_hs::better(-INFINITY, 42, -INFINITY, rad_hs::kPadIdx));
    CHECK(!rad_hs::better(-INFINITY, rad_hs::kPadIdx, -INFINITY, rad_hs::kPadIdx));
    CHECK(rad_hs::better(qnan, 3, qnan, 7));
    CHECK(!rad_hs::better(qnan, 7, qnan, 3));

    /* 3. Unaligned host buffers (addr % 8 == 1 and addr % 8 == 4) under ASan + UBSan! */
    const std::string ref_path = find_plugin("libref.so");
    const std::string avx_path = find_plugin("libavx.so");
    PluginApi ref, avx;
    CHECK(ref.load(ref_path));
    const bool have_avx = !avx_path.empty() && avx.load(avx_path);
    const int64_t NV = 32, NE = 256, PRB = rad_hs::row_bytes(NE);
    const int64_t I8RB = i8_lm_row_bytes(NE);
    std::vector<uint8_t> wi8_raw((size_t)(NV * I8RB + 16), 0u);
    std::vector<uint8_t> pk_raw((size_t)(NV * PRB + 16), 0u);
    uint8_t* wi8_mis = wi8_raw.data() + 1;  /* 1-byte misaligned! */
    uint8_t* pk_mis  = pk_raw.data() + 4;   /* 4-byte misaligned! */
    for (int64_t v = 0; v < NV; ++v) {
        uint8_t* rp = wi8_mis + v * I8RB;
        for (int64_t d = 0; d < NE; ++d) rp[d] = (uint8_t)(int8_t)((v + d) % 31 - 15);
        for (int64_t g = 0; g < NE / 128; ++g)
            rad_hs::store_u16(rp + NE + g * 2, rad_f32_to_bf16(0.05f));
    }
    std::vector<uint16_t> x_bf16((size_t)NE, rad_f32_to_bf16(0.5f));
    std::vector<int32_t> cid(16, -1);
    std::vector<float> logits((size_t)NV, 0.0f);

    auto test_misaligned = [&](const PluginApi& pl) {
        const RadKernelInfo* kp = pl.find_op("head_screen_pack_3bit_g128");
        const RadKernelInfo* ks = pl.find_op("head_screen_top256_3bit_g128");
        const RadKernelInfo* kr = pl.find_op("logits_gemm_indexed");
        CHECK(kp && ks && kr);
        RadParam pp[2] = { mk_pi("n_vocab", NV), mk_pi("n_embd", NE) };
        RadTensor tp[2] = { mk_t2(wi8_mis, RAD_I8, NV, NE), mk_t2(pk_mis, RAD_U8, NV, PRB) };
        RadArgs ap{}; ap.t = tp; ap.n_t = 2; ap.p = pp; ap.n_p = 2;
        CHECK_EQ(kp->launch(&ap, nullptr), RAD_OK);

        RadParam ps[5] = { mk_pi("M", 1), mk_pi("n_vocab", NV), mk_pi("n_embd", NE),
                           mk_pi("k", 16), mk_ps("dtype", "bf16") };
        RadTensor ts[4] = { mk_t2(x_bf16.data(), RAD_BF16, 1, NE), mk_t2(pk_mis, RAD_U8, NV, PRB),
                            mk_t2(cid.data(), RAD_I32, 1, 16), RadTensor{} };
        RadArgs as{}; as.t = ts; as.n_t = 4; as.p = ps; as.n_p = 5;
        CHECK_EQ(ks->launch(&as, nullptr), RAD_OK);

        RadParam pr[7] = { mk_pi("M", 1), mk_pi("n_vocab", NV), mk_pi("n_embd", NE),
                           mk_pi("k", 16), mk_ps("dtype", "bf16"),
                           mk_pi("vocab_off", 0), mk_pi("n_extra", 0) };
        RadTensor tr[5] = { mk_t2(x_bf16.data(), RAD_BF16, 1, NE), mk_t2(wi8_mis, RAD_I8, NV, NE),
                            mk_t2(cid.data(), RAD_I32, 1, 16), mk_t2(logits.data(), RAD_F32, 1, NV),
                            RadTensor{} };
        RadArgs ar{}; ar.t = tr; ar.n_t = 5; ar.p = pr; ar.n_p = 7;
        CHECK_EQ(kr->launch(&ar, nullptr), RAD_OK);

        /* Negative vocab_off and excessive n_extra must fail with RAD_E_SHAPE. */
        RadParam pr_bad[7] = { mk_pi("M", 1), mk_pi("n_vocab", NV), mk_pi("n_embd", NE),
                               mk_pi("k", 16), mk_ps("dtype", "bf16"),
                               mk_pi("vocab_off", -1), mk_pi("n_extra", 0) };
        ar.p = pr_bad;
        CHECK_EQ(kr->launch(&ar, nullptr), RAD_E_SHAPE);
    };
    test_misaligned(ref);
    if (have_avx) test_misaligned(avx);
}

TEST(head_screen_declare_softcap_multimax_mtp_and_tp_auto) {
    const std::string ref_path = find_plugin("libref.so");
    const std::string avx_path = find_plugin("libavx.so");
    CHECK(!ref_path.empty());
    CHECK(!avx_path.empty());

    Registry reg;
    reg.set_no_device_code(true);
    CHECK_EQ(reg.load_plugin(avx_path, 0), RAD_OK);
    CHECK_EQ(reg.load_plugin(ref_path, 1), RAD_OK);
    CHECK_EQ(reg.check_complete(), RAD_OK);

    auto run_declare = [&](bool add_softcap, bool add_multimax, bool add_mtp,
                           int world_size, int rank, int64_t global_vocab, int64_t local_vocab,
                           HeadScreenMode mode, bool bad_i8_f16_scale,
                           size_t* out_sites, int64_t* out_voff, bool* out_bufs_ok) {
        RadModelMeta meta{};
        meta.n_vocab  = global_vocab;
        meta.n_embd   = 256;
        meta.n_layers = 1;
        RadBuildCtx ctx{};
        ctx.max_tok    = 64;
        ctx.world_size = world_size;
        ctx.rank       = rank;

        Builder b(reg, meta, ctx);
        b.set_instances(false);
        b.set_allow_unsized_sources(true);
        if (bad_i8_f16_scale) {
            b.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name != "lm_head.weight") return RAD_E_NOTFOUND;
                *out = WeightSource{};
                std::snprintf(out->enc.scheme, RAD_ENC_STR, "affine");
                out->enc.n_planes = 2;
                std::snprintf(out->enc.plane[0].role, RAD_ENC_STR, "codes");
                out->enc.plane[0].kind = RAD_PLANE_TILED;
                out->enc.plane[0].dtype = RAD_I8;
                out->enc.plane[0].block[0] = 1; out->enc.plane[0].block[1] = 1;
                std::snprintf(out->enc.plane[1].role, RAD_ENC_STR, "scale");
                out->enc.plane[1].kind = RAD_PLANE_TILED;
                out->enc.plane[1].dtype = RAD_F16;  /* invalid for BF16-only i8 lm_row! */
                out->enc.plane[1].block[0] = 1; out->enc.plane[1].block[1] = 128;
                out->rank = 2; out->shape[0] = local_vocab; out->shape[1] = 256;
                return RAD_OK;
            });
        }

        RadWeightDecl wd{};
        wd.dtype = bad_i8_f16_scale ? RAD_I8 : RAD_BF16;
        wd.rank  = 2;
        wd.shape[0] = local_vocab; wd.shape[1] = 256;
        const rad_weight w_head = b.decl_weight("lm_head.weight", &wd);
        CHECK(w_head != RAD_NULL_HANDLE);

        RadBufDecl bd_h{};
        bd_h.dtype = RAD_BF16; bd_h.rank = 2; bd_h.shape[0] = 64; bd_h.shape[1] = 256;
        bd_h.kind = RAD_BUF_TRANSIENT; bd_h.domain = RAD_DOMAIN_HOST;
        const rad_buf h_buf = b.decl_buffer("hidden", &bd_h);

        RadBufDecl bd_l{};
        bd_l.dtype = RAD_F32; bd_l.rank = 2; bd_l.shape[0] = 64; bd_l.shape[1] = local_vocab;
        bd_l.kind = RAD_BUF_PERSIST; bd_l.domain = RAD_DOMAIN_HOST;
        const rad_buf l_buf = b.decl_buffer("logits", &bd_l);
        CHECK_EQ(b.declare_logits(l_buf), RAD_OK);

        const RadParam lg_p[4] = {
            RAD_RANGE("M", 1, 64), RAD_INT("n_vocab", local_vocab),
            RAD_INT("n_embd", 256), RAD_STR("dtype", "bf16"),
        };
        const rad_op lg_trunk = b.decl_op("logits_gemm", lg_p, 4, &w_head, 1);
        CHECK(lg_trunk != RAD_NULL_HANDLE);
        b.op_reads(lg_trunk, &h_buf, 1);
        b.op_writes(lg_trunk, &l_buf, 1);

        if (add_mtp) {
            const rad_op lg_mtp = b.decl_op("logits_gemm", lg_p, 4, &w_head, 1);
            CHECK(lg_mtp != RAD_NULL_HANDLE);
            b.op_reads(lg_mtp, &h_buf, 1);
            b.op_writes(lg_mtp, &l_buf, 1);
        }
        if (add_softcap) {
            const RadParam sc_p[4] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", local_vocab),
                RAD_F64("cap", 30.0), RAD_STR("dtype", "f32"),
            };
            const rad_op sc = b.decl_op("logit_softcap", sc_p, 4, nullptr, 0);
            CHECK(sc != RAD_NULL_HANDLE);
            b.op_reads(sc, &l_buf, 1);
            b.op_writes(sc, &l_buf, 1);
        }
        if (add_multimax) {
            /* Any post-logit op writing logits_buf (e.g. multimax / scale) must fail closed. */
            RadWeightDecl swd{};
            swd.dtype = RAD_F32; swd.rank = 1; swd.shape[0] = 1;
            const rad_weight w_sc = b.decl_weight("logits.scale", &swd);
            CHECK(w_sc != RAD_NULL_HANDLE);
            const RadParam mm_p[3] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", local_vocab), RAD_STR("dtype", "f32"),
            };
            const rad_op mm = b.decl_op("scale", mm_p, 3, &w_sc, 1);
            CHECK(mm != RAD_NULL_HANDLE);
            b.op_reads(mm, &l_buf, 1);
            b.op_writes(mm, &l_buf, 1);
        }

        const size_t bufs_before = b.program().buffers.size();
        HeadScreenDeclareOpts hopts{};
        hopts.mode = mode; hopts.k = 256; hopts.max_m = 16;
        CHECK_EQ(head_screen_declare(b, hopts), RAD_OK);
        CHECK_EQ(b.finish(), RAD_OK);

        const Program& P = b.program();
        *out_sites = P.head_screen_sites.size();
        *out_voff  = P.head_screen_sites.empty() ? -1 : P.head_screen_sites[0].vocab_off;
        if (P.head_screen_sites.empty()) {
            *out_bufs_ok = (P.buffers.size() == bufs_before);
        } else {
            const HeadScreenSite& s = P.head_screen_sites[0];
            *out_bufs_ok = (P.buffers[s.packed_buf].decl.domain == RAD_DOMAIN_HOST) &&
                           !b.op_read_set(s.screen_op).empty() &&
                           !b.op_write_set(s.rescore_op).empty();
        }
    };

    size_t n_sites = 0;
    int64_t voff = -1;
    bool bufs_ok = false;

    /* 1. Trunk + MTP drafter: attaches ONLY 1 site to trunk, populates op_bufs_, matches domain. */
    run_declare(false, false, true, 1, 0, 4096, 4096, HeadScreenMode::On, false,
                &n_sites, &voff, &bufs_ok);
    CHECK_EQ(n_sites, (size_t)1);
    CHECK_EQ(voff, 0);
    CHECK(bufs_ok);

    /* 2. logit_softcap -> fails closed with 0 sites and 0 extra buffers allocated. */
    run_declare(true, false, false, 1, 0, 4096, 4096, HeadScreenMode::On, false,
                &n_sites, &voff, &bufs_ok);
    CHECK_EQ(n_sites, (size_t)0);
    CHECK(bufs_ok);

    /* 3. Post-logit transform op writing logits_buf -> fails closed with 0 sites & 0 buffers. */
    run_declare(false, true, false, 1, 0, 4096, 4096, HeadScreenMode::On, false,
                &n_sites, &voff, &bufs_ok);
    CHECK_EQ(n_sites, (size_t)0);
    CHECK(bufs_ok);

    /* 4. TP=2 Auto uses global P.meta.n_vocab (40000 >= 32768) even when shard is 20000 < 32768. */
    run_declare(false, false, false, 2, 1, 40000, 20000, HeadScreenMode::Auto, false,
                &n_sites, &voff, &bufs_ok);
    CHECK_EQ(n_sites, (size_t)1);
    CHECK_EQ(voff, 20000);
    CHECK(bufs_ok);

    /* 5. i8 * f16[1x128] scale plane is rejected (raw i8 lm_row readers decode BF16 only). */
    run_declare(false, false, false, 1, 0, 4096, 4096, HeadScreenMode::On, true,
                &n_sites, &voff, &bufs_ok);
    CHECK_EQ(n_sites, (size_t)0);
    CHECK(bufs_ok);
}

#endif  /* RAD_OMNI_ONLY */
