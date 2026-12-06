/* cognitive_softshield_test.cpp -- Unit & parity tests for Phase 5 Step 2 Cognitive-State
 * On-Policy Soft-Shield + EMA + Hysteresis (`core/cvec_softshield.{h,cpp}`, `d_cast_on_rows`,
 * and zero-ABI host tap handshake). */
#include "rad_test.h"

#include "cvec.h"
#include "cvec_softshield.h"
#include "rad_core.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "sched/batch.h"
#include "sched/derive.h"
#include "text/tokenizer.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

/* Track hot-path heap allocations under non-sanitizer builds. */
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#if defined(__has_feature)
#if !__has_feature(address_sanitizer) && !__has_feature(thread_sanitizer)
#define RAD_TEST_COUNT_NEW 1
#endif
#else
#define RAD_TEST_COUNT_NEW 1
#endif
#endif

#ifdef RAD_TEST_COUNT_NEW
static std::atomic<int64_t> g_new_count{0};
static thread_local bool    g_track_new = false;

void* operator new(std::size_t sz) {
    if (g_track_new) g_new_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

using namespace rad;

struct SoftShieldBuilder {
    uint32_t version          = kSoftShieldVersion;
    uint32_t flags            = kSoftShieldFlagHasMu; /* FP16, sigmoid, binary Schmitt trigger */
    uint32_t d_model          = 8;
    uint32_t n_heads          = 4;
    uint32_t layer_idx        = 26;
    uint32_t shield_head_mask = (1u << 1) | (1u << 2);
    float    ema_alpha        = 0.65f;
    float    hyst_margin      = 0.12f;
    float    tau_shield       = 0.60f;
    float    combo_weight     = 0.0f;
    int32_t  comm_head_idx    = 3;
    uint32_t eval_stride      = 1;
    uint8_t  reserved_pad[8]{};
    std::vector<float> bias;
    std::vector<float> head_taus;
    std::vector<float> mu;
    std::vector<float> W;

    static void put_u16(std::vector<uint8_t>& out, uint16_t v) {
        out.push_back((uint8_t)(v & 0xFFu));
        out.push_back((uint8_t)((v >> 8) & 0xFFu));
    }
    static void put_u32(std::vector<uint8_t>& out, uint32_t v) {
        out.push_back((uint8_t)(v & 0xFFu));
        out.push_back((uint8_t)((v >> 8) & 0xFFu));
        out.push_back((uint8_t)((v >> 16) & 0xFFu));
        out.push_back((uint8_t)((v >> 24) & 0xFFu));
    }
    static void put_f32(std::vector<uint8_t>& out, float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        put_u32(out, u);
    }

    std::vector<uint8_t> build() const {
        std::vector<uint8_t> out;
        out.insert(out.end(), kSoftShieldMagic, kSoftShieldMagic + 8);
        put_u32(out, version);
        put_u32(out, flags);
        put_u32(out, d_model);
        put_u32(out, n_heads);
        put_u32(out, layer_idx);
        put_u32(out, shield_head_mask);
        put_f32(out, ema_alpha);
        put_f32(out, hyst_margin);
        put_f32(out, tau_shield);
        put_f32(out, combo_weight);
        uint32_t ci = 0;
        std::memcpy(&ci, &comm_head_idx, 4);
        put_u32(out, ci);
        put_u32(out, eval_stride);
        out.insert(out.end(), reserved_pad, reserved_pad + 8);
        for (float v : bias) put_f32(out, v);
        for (float v : head_taus) put_f32(out, v);
        const bool f32_w = (flags & kSoftShieldFlagWeightF32) != 0u;
        if (flags & kSoftShieldFlagHasMu) {
            for (float v : mu) {
                if (f32_w) put_f32(out, v);
                else       put_u16(out, rad_f32_to_f16(v));
            }
        }
        for (float v : W) {
            if (f32_w) put_f32(out, v);
            else       put_u16(out, rad_f32_to_f16(v));
        }
        return out;
    }
};

SoftShieldBuilder make_valid_synthetic(uint32_t d = 8, uint32_t flags = kSoftShieldFlagHasMu) {
    SoftShieldBuilder b;
    b.flags = flags;
    b.d_model = d;
    b.n_heads = 4;
    b.layer_idx = 26;
    b.shield_head_mask = (1u << 1) | (1u << 2);
    b.ema_alpha = 0.65f;
    b.hyst_margin = 0.12f;
    b.tau_shield = 0.60f;
    b.combo_weight = 0.0f;
    b.comm_head_idx = 3;
    b.bias = { 0.0f, 0.0f, 0.0f, 0.0f };
    b.head_taus = { 0.53f, 0.58f, 0.58f, 0.53f };
    b.mu.assign(d, 0.0f);
    b.W.assign(4u * d, 0.0f);
    /* Orthogonal unit-like basis heads along dims 0, 1, 2, 3 with scale 4.0 */
    b.W[0u * d + 0u] = 4.0f; /* thinking */
    b.W[1u * d + 1u] = 4.0f; /* code_synthesis */
    b.W[2u * d + 2u] = 4.0f; /* tool_execution */
    b.W[3u * d + 3u] = 4.0f; /* communication */
    return b;
}

}  /* namespace */

/* ------------------------------------------------------------------ 1. Parser & hardening */

TEST(softshield_rejects_corrupted_truncated_nan_overflow_and_pad_bytes) {
    CognitiveSoftShield ss;
    std::string why;

    /* Valid baseline loads cleanly. */
    const auto good = make_valid_synthetic().build();
    CHECK_EQ(ss.load_memory(good.data(), good.size(), "good", &why), RAD_OK);
    CHECK(ss.loaded());
    CHECK_EQ(ss.d_model(), 8);
    CHECK_EQ(ss.n_heads(), 4);
    CHECK_EQ(ss.layer_idx(), 26);
    CHECK_EQ(ss.eval_stride(), 1u);
    CHECK_EQ(ss.shield_head_mask(), 0x6u);
    CHECK(std::fabs(ss.tau_low() - 0.48f) < 1e-6f);
    CHECK(ss.should_eval_token(0));
    CHECK(ss.should_eval_token(1));

    /* Stride-16 cadence evaluates token 0 and every 16th output token thereafter. */
    {
        auto b = make_valid_synthetic();
        b.eval_stride = 16;
        auto v = b.build();
        CHECK_EQ(ss.load_memory(v.data(), v.size(), "stride16", &why), RAD_OK);
        CHECK_EQ(ss.eval_stride(), 16u);
        CHECK(ss.should_eval_token(0));
        CHECK(!ss.should_eval_token(1));
        CHECK(!ss.should_eval_token(15));
        CHECK(ss.should_eval_token(16));
        CHECK(!ss.should_eval_token(17));
        CHECK(ss.should_eval_token(32));
        /* Restore baseline state for subsequent checks. */
        CHECK_EQ(ss.load_memory(good.data(), good.size(), "good", &why), RAD_OK);
    }

    /* Short buffer / truncated payload / trailing garbage byte. */
    CHECK(ss.load_memory(good.data(), 63, "short", &why) < 0);
    CHECK(!ss.loaded());
    CHECK(ss.load_memory(good.data(), good.size() - 1, "trunc", &why) < 0);
    auto extra = good;
    extra.push_back(0);
    CHECK(ss.load_memory(extra.data(), extra.size(), "trail", &why) < 0);

    /* Bad magic. */
    auto bad_magic = good;
    bad_magic[7] = '2';
    CHECK(ss.load_memory(bad_magic.data(), bad_magic.size(), "magic", &why) < 0);

    /* Unsupported version. */
    {
        auto b = make_valid_synthetic();
        b.version = 2;
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "ver", &why) < 0);
    }

    /* Unknown header flag bits. */
    {
        auto b = make_valid_synthetic();
        b.flags |= (1u << 4);
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "flags", &why) < 0);
    }

    /* Out-of-range eval_stride (0 or > kSoftShieldMaxStride) and non-zero pad bytes [56..63]. */
    {
        auto b = make_valid_synthetic();
        b.eval_stride = 0;
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "stride0", &why) < 0);
    }
    {
        auto b = make_valid_synthetic();
        b.eval_stride = kSoftShieldMaxStride + 1;
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "stride_oob", &why) < 0);
    }
    for (int pi = 0; pi < 8; ++pi) {
        auto b = make_valid_synthetic();
        b.reserved_pad[pi] = 0xAA;
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "pad", &why) < 0);
    }

    /* Dimension, head-count, layer, and mask bounds. */
    {
        auto b = make_valid_synthetic();
        b.d_model = 0;
        b.mu.clear(); b.W.clear();
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "d0", &why) < 0);
    }
    {
        auto v = good;
        uint32_t huge_d = kSoftShieldMaxDim + 1;
        std::memcpy(v.data() + 16, &huge_d, 4);
        CHECK(ss.load_memory(v.data(), v.size(), "dhuge", &why) < 0);
    }
    {
        auto v = good;
        uint32_t bad_h = kSoftShieldMaxHeads + 1;
        std::memcpy(v.data() + 20, &bad_h, 4);
        CHECK(ss.load_memory(v.data(), v.size(), "nhuge", &why) < 0);
    }
    {
        auto b = make_valid_synthetic();
        b.layer_idx = 0;
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "l0", &why) < 0);
    }
    {
        auto b = make_valid_synthetic();
        b.layer_idx = kSoftShieldMaxLayer + 1;
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "lhuge", &why) < 0);
    }
    {
        auto b = make_valid_synthetic();
        b.shield_head_mask = 0;
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "mask0", &why) < 0);
    }
    {
        auto b = make_valid_synthetic();
        b.shield_head_mask = (1u << 4); /* bit 4 out of range for n_heads=4 */
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "mask_oob", &why) < 0);
    }

    /* Scalar hyperparameter range & NaN/Inf checks. */
    {
        auto b = make_valid_synthetic(); b.ema_alpha = 0.0f;
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "ema0", &why) < 0);
    }
    {
        auto b = make_valid_synthetic(); b.ema_alpha = std::numeric_limits<float>::quiet_NaN();
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "ema_nan", &why) < 0);
    }
    {
        auto b = make_valid_synthetic(); b.hyst_margin = 1.0f;
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "hyst1", &why) < 0);
    }
    {
        auto b = make_valid_synthetic(); b.tau_shield = 0.0f;
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "tau0", &why) < 0);
    }
    {
        auto b = make_valid_synthetic(); b.combo_weight = 0.3f; b.comm_head_idx = -1;
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "combo_nocomm", &why) < 0);
    }
    {
        auto b = make_valid_synthetic(); b.combo_weight = 0.3f; b.comm_head_idx = 1; /* overlaps shield mask */
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "combo_overlap", &why) < 0);
    }

    /* Non-finite bias, head_tau, FP16 mu, FP16 W, and FP32 W. */
    {
        auto b = make_valid_synthetic(); b.bias[2] = std::numeric_limits<float>::infinity();
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "bias_inf", &why) < 0);
    }
    {
        auto b = make_valid_synthetic(); b.head_taus[0] = 0.0f;
        auto v = b.build(); CHECK(ss.load_memory(v.data(), v.size(), "htau0", &why) < 0);
    }
    {
        /* Inject raw FP16 NaN (0x7E00) into mu[0]. */
        auto v = good;
        const size_t mu_off = kSoftShieldHeaderBytes + 4u * 4u + 4u * 4u;
        v[mu_off] = 0x00; v[mu_off + 1] = 0x7E;
        CHECK(ss.load_memory(v.data(), v.size(), "mu_f16_nan", &why) < 0);
    }
    {
        /* Inject raw FP16 +Inf (0x7C00) into W[0]. */
        auto v = good;
        const size_t w_off = kSoftShieldHeaderBytes + 4u * 4u + 4u * 4u + 8u * 2u;
        v[w_off] = 0x00; v[w_off + 1] = 0x7C;
        CHECK(ss.load_memory(v.data(), v.size(), "w_f16_inf", &why) < 0);
    }
    {
        auto b = make_valid_synthetic(8, kSoftShieldFlagHasMu | kSoftShieldFlagWeightF32);
        b.W[3] = std::numeric_limits<float>::quiet_NaN();
        auto v = b.build();
        CHECK(ss.load_memory(v.data(), v.size(), "w_f32_nan", &why) < 0);
    }

    /* File-level checks: missing file, directory rejection, and non-blocking FIFO rejection. */
    CHECK_EQ(ss.load("/nonexistent/path/softshield.bin", &why), RAD_E_NOTFOUND);
    CHECK(ss.load("/tmp", &why) < 0);
    {
        const std::string fifo_path =
            "/tmp/rad_softshield_test_fifo_" + std::to_string((long long) ::getpid());
        (void) ::unlink(fifo_path.c_str());
        if (::mkfifo(fifo_path.c_str(), 0600) == 0) {
            CHECK_EQ(ss.load(fifo_path, &why), RAD_E_INVAL);
            (void) ::unlink(fifo_path.c_str());
        }
    }

    /* Geometry overflow-safety checks. */
    CHECK_EQ(ss.load_memory(good.data(), good.size(), "good2", &why), RAD_OK);
    CHECK(!ss.matches_geometry(0, 4));
    CHECK(!ss.matches_geometry(8, 0));
    CHECK(!ss.matches_geometry(-8, 1));
    CHECK(!ss.matches_geometry(1000000000, 1000000000));
}

/* ------------------------------------------------------------------ 2. Real artifact parity */

TEST(softshield_real_packed_v1_bin_parity_and_zero_hotpath_allocs) {
    const char* env_bin = std::getenv("RAD_TEST_SOFTSHIELD_BIN");
    const std::string bin_path = (env_bin && *env_bin)
        ? std::string(env_bin)
        : std::string(
            "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/cognitive_v2_dev/"
            "qwen4_cognitive_softshield_v1.bin");
    if (!std::filesystem::exists(bin_path)) {
        std::fprintf(stderr, "  [skip] real artifact not present at %s\n", bin_path.c_str());
        return;
    }

    CognitiveSoftShield ss;
    std::string why;
    CHECK_EQ(ss.load(bin_path, &why), RAD_OK);
    CHECK(ss.loaded());
    CHECK_EQ(ss.d_model(), 8192);
    CHECK_EQ(ss.n_heads(), 4);
    CHECK_EQ(ss.layer_idx(), 26);
    CHECK_EQ(ss.eval_stride(), 16u);
    CHECK_EQ(ss.shield_head_mask(), 0x6u);
    CHECK_EQ(ss.comm_head_idx(), 3);
    CHECK(std::fabs(ss.ema_alpha() - 0.65f) < 1e-6f);
    CHECK(std::fabs(ss.hyst_margin() - 0.12f) < 1e-6f);
    CHECK(std::fabs(ss.tau_shield() - 0.60f) < 1e-6f);
    CHECK(std::fabs(ss.tau_low() - 0.48f) < 1e-6f);
    CHECK(std::fabs(ss.combo_weight() - 0.0f) < 1e-6f);
    CHECK(ss.matches_geometry(2048, 4));
    CHECK(!ss.matches_geometry(2048, 1));

    /* Golden reference outputs computed directly in float64 from armB_onpolicy_l26_softshield.npz
     * (`p_sh = max(p_code, p_tool)` for live-validated `combo_weight = 0.0, tau = 0.60`). */
    struct Case {
        const char* name;
        int         kind;
        double      p[4];
        double      p_sh;
    };
    const Case cases[4] = {
        { "mu_plus_w_code", 0, { 0.1755048, 0.9806455, 0.5942103, 0.3322066 }, 0.9806455 },
        { "mu_plus_w_tool", 1, { 0.2443032, 0.6237879, 0.9799384, 0.3334252 }, 0.9799384 },
        { "mu_plus_w_comm", 2, { 0.0278807, 0.2220481, 0.1951665, 0.9800879 }, 0.2220481 },
        { "sin_probe",      3, { 0.5086427, 0.3325423, 0.3036322, 0.4453058 }, 0.3325423 },
    };

    const float* mu = ss.mu_data();
    const float* W  = ss.weights_data();
    std::vector<float>    h_f32(8192);
    std::vector<uint16_t> h_bf16(8192);
    std::vector<uint16_t> h_f16(8192);

    for (const Case& tc : cases) {
        for (int j = 0; j < 8192; ++j) {
            double v = 0.0;
            if (tc.kind == 0)      v = (double)mu[j] + 3.0 * (double)W[1 * 8192 + j];
            else if (tc.kind == 1) v = (double)mu[j] + 3.0 * (double)W[2 * 8192 + j];
            else if (tc.kind == 2) v = (double)mu[j] + 3.0 * (double)W[3 * 8192 + j];
            else                   v = (double)mu[j] + std::sin((double)j * 0.013 + 0.7) * 1.5 +
                                       std::cos((double)j * 0.029) * 0.5;
            h_f32[(size_t)j]  = (float)v;
            h_bf16[(size_t)j] = rad_f32_to_bf16((float)v);
            h_f16[(size_t)j]  = rad_f32_to_f16((float)v);
        }

        float p_f32[kSoftShieldMaxHeads]{}, raw_f32 = 0.0f;
        CHECK(ss.evaluate_f32(h_f32.data(), 2048, 4, p_f32, &raw_f32));
        for (int c = 0; c < 4; ++c) {
            CHECK(std::fabs((double)p_f32[c] - tc.p[c]) < 1e-4);
        }
        CHECK(std::fabs((double)raw_f32 - tc.p_sh) < 1e-4);

        /* BF16 & F16 inputs also agree tightly with F32. */
        float p_bf16[kSoftShieldMaxHeads]{}, raw_bf16 = 0.0f;
        float p_f16[kSoftShieldMaxHeads]{}, raw_f16 = 0.0f;
        CHECK(ss.evaluate_raw(h_bf16.data(), RAD_BF16, 2048, 4, p_bf16, &raw_bf16));
        CHECK(ss.evaluate_raw(h_f16.data(),  RAD_F16,  2048, 4, p_f16,  &raw_f16));
        CHECK(std::fabs(raw_bf16 - raw_f32) < 5e-3f);
        CHECK(std::fabs(raw_f16  - raw_f32) < 1e-3f);
    }

    /* Prove ZERO heap allocations on the hot path and measure microbenchmark latency. */
    CognitiveSoftShieldState st{};
    CognitiveSoftShieldResult res{};
#ifdef RAD_TEST_COUNT_NEW
    g_new_count.store(0, std::memory_order_relaxed);
    g_track_new = true;
#endif
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 200;
    for (int it = 0; it < kIters; ++it) {
        (void)ss.step_raw(h_bf16.data(), RAD_BF16, 2048, 4, &st, &res);
    }
    const auto t1 = std::chrono::steady_clock::now();
#ifdef RAD_TEST_COUNT_NEW
    g_track_new = false;
    CHECK_EQ(g_new_count.load(std::memory_order_relaxed), 0);
#endif
    CHECK(res.valid);
    const double us_per_step =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)kIters;
    std::fprintf(stderr, "  [bench] real 8192-dim 4-head BF16 step_raw: %.2f us/step (0 allocs)\n",
                 us_per_step);
}

/* ------------------------------------------------------------------ 3. Softmax, stream-mean, NaN */

TEST(softshield_softmax_stream_mean_l15_fallback_and_nan_safety) {
    /* Softmax + no_mu + F32 weights + L15 fallback + stream-mean (d_model=4, hc=4). */
    SoftShieldBuilder b = make_valid_synthetic(
        4, kSoftShieldFlagWeightF32 | kSoftShieldFlagSoftmax);
    b.layer_idx = 15; /* pre-steering L15 fallback */
    b.bias = { 0.2f, -0.1f, 0.3f, -0.2f };
    auto blob = b.build();

    CognitiveSoftShield ss;
    std::string why;
    CHECK_EQ(ss.load_memory(blob.data(), blob.size(), "sm_l15", &why), RAD_OK);
    CHECK(ss.is_softmax());
    CHECK(!ss.has_mu());
    CHECK_EQ(ss.layer_idx(), 15);
    CHECK(ss.matches_geometry(4, 4)); /* stream-mean match! */

    /* 4 streams whose mean is [0, 3, 0, 0] -> normalized [0, 1, 0, 0]. */
    float h_4stream[16] = {
        0, 1, 0, 0,
        0, 2, 0, 0,
        0, 4, 0, 0,
        0, 5, 0, 0,
    };
    float probs[kSoftShieldMaxHeads]{}, raw = 0.0f;
    CHECK(ss.evaluate_f32(h_4stream, 4, 4, probs, &raw));

    /* Exact reference softmax for logits = [0.2, 3.9, 0.3, -0.2]. */
    const double logits[4] = { 0.2, 3.9, 0.3, -0.2 };
    double mx = 3.9, sum = 0.0, ex[4];
    for (int c = 0; c < 4; ++c) { ex[c] = std::exp(logits[c] - mx); sum += ex[c]; }
    double p_sum = 0.0;
    for (int c = 0; c < 4; ++c) {
        CHECK(std::fabs((double)probs[c] - ex[c] / sum) < 1e-6);
        p_sum += probs[c];
    }
    CHECK(std::fabs(p_sum - 1.0) < 1e-5);
    CHECK(std::fabs(raw - probs[1]) < 1e-6f);

    /* Non-finite activation leaves sequence state untouched. */
    CognitiveSoftShieldState st{};
    const float f0 = ss.step_f32(h_4stream, 4, 4, &st);
    CHECK_EQ(f0, 1.0f);
    CHECK(st.shield_active);
    const uint64_t prev_steps = st.steps;
    h_4stream[7] = std::numeric_limits<float>::quiet_NaN();
    const float f_nan = ss.step_f32(h_4stream, 4, 4, &st);
    CHECK_EQ(f_nan, f0);
    CHECK_EQ(st.steps, prev_steps);
    CHECK(std::isfinite(st.ema_shield));
}

/* ------------------------------------------------------------------ 4. EMA + Hysteresis flicker */

TEST(softshield_ema_hysteresis_suppresses_flicker_and_supports_smooth_ramp) {
    /* Binary Schmitt-trigger hysteresis: tau_hi=0.60, hyst=0.12 => tau_lo=0.48, alpha=0.65. */
    auto blob = make_valid_synthetic().build();
    CognitiveSoftShield ss;
    CHECK_EQ(ss.load_memory(blob.data(), blob.size()), RAD_OK);

    /* Borderline oscillating trace right across tau_hi=0.60:
     * Raw threshold (p >= 0.60) flips on EVERY step after step 0; EMA + hysteresis latches ON
     * and stays rock-steady with ZERO flips! */
    const float seq[] = { 0.72f, 0.56f, 0.64f, 0.55f, 0.63f, 0.54f, 0.62f, 0.55f };
    CognitiveSoftShieldState st{};
    int raw_flips = 0, hyst_flips = 0;
    int prev_raw = -1, prev_hyst = -1;
    for (float p : seq) {
        const float probs[4] = { 0.1f, p, 0.1f, 1.0f - p };
        const int r = (p >= 0.60f) ? 1 : 0;
        const float s = ss.update_state(probs, p, &st);
        const int h = (s >= 0.5f) ? 1 : 0;
        if (prev_raw >= 0 && r != prev_raw) ++raw_flips;
        if (prev_hyst >= 0 && h != prev_hyst) ++hyst_flips;
        prev_raw = r;
        prev_hyst = h;
    }
    CHECK(raw_flips >= 6);
    CHECK_EQ(hyst_flips, 0);
    CHECK(st.shield_active);
    CHECK_EQ(st.shield_factor, 1.0f);

    /* Sustained drop below tau_lo=0.48 cleanly releases the shield. */
    const float prose_p[4] = { 0.05f, 0.10f, 0.08f, 0.90f };
    ss.update_state(prose_p, 0.10f, &st);
    CHECK(!st.shield_active);
    CHECK_EQ(st.shield_factor, 0.0f);

    /* Smooth-ramp mode produces intermediate s in (0, 1) inside (tau_lo, tau_hi). */
    auto b_sm = make_valid_synthetic(8, kSoftShieldFlagHasMu | kSoftShieldFlagSmoothRamp);
    auto v_sm = b_sm.build();
    CognitiveSoftShield ss_sm;
    CHECK_EQ(ss_sm.load_memory(v_sm.data(), v_sm.size()), RAD_OK);
    CHECK(ss_sm.is_smooth_ramp());
    CognitiveSoftShieldState st_sm{};
    const float mid_p[4] = { 0.10f, 0.54f, 0.10f, 0.40f }; /* halfway between 0.48 and 0.60 */
    const float s_mid = ss_sm.update_state(mid_p, 0.54f, &st_sm);
    CHECK(!st_sm.shield_active);
    CHECK(std::fabs(s_mid - 0.5f) < 1e-4f);
    /* Pushing above tau_hi latches 1.0f. */
    const float hi_p[4] = { 0.05f, 0.90f, 0.10f, 0.05f };
    CHECK_EQ(ss_sm.update_state(hi_p, 0.90f, &st_sm), 1.0f);
    CHECK(st_sm.shield_active);

    /* Low tau_shield (< 0.05f) never inverts the hysteresis band (tau_low <= tau_shield)
     * and never oscillates on a steady signal slightly above tau_shield. */
    {
        auto b_lo = make_valid_synthetic();
        b_lo.tau_shield  = 0.03f;
        b_lo.hyst_margin = 0.12f;
        auto v_lo = b_lo.build();
        CognitiveSoftShield ss_lo;
        CHECK_EQ(ss_lo.load_memory(v_lo.data(), v_lo.size()), RAD_OK);
        CHECK(ss_lo.tau_low() <= ss_lo.tau_shield());
        CHECK(std::fabs(ss_lo.tau_low() - 0.03f) < 1e-6f);
        CognitiveSoftShieldState st_lo{};
        const float steady_p[4] = { 0.01f, 0.04f, 0.01f, 0.90f };
        for (int i = 0; i < 6; ++i) {
            CHECK_EQ(ss_lo.update_state(steady_p, 0.04f, &st_lo), 1.0f);
            CHECK(st_lo.shield_active);
        }
    }

    /* Optional combo_weight > 0 blends max_shield with (1 - p_comm). */
    {
        auto b_cb = make_valid_synthetic();
        b_cb.combo_weight = 0.30f;
        auto v_cb = b_cb.build();
        CognitiveSoftShield ss_cb;
        CHECK_EQ(ss_cb.load_memory(v_cb.data(), v_cb.size()), RAD_OK);
        float h[8] = { 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float probs[kSoftShieldMaxHeads]{}, raw = 0.0f;
        CHECK(ss_cb.evaluate_f32(h, 8, 1, probs, &raw));
        const double expected = 0.70 * (double)probs[1] + 0.30 * (1.0 - (double)probs[3]);
        CHECK(std::fabs((double)raw - expected) < 1e-6);
    }
}

/* ------------------------------------------------------------------ 5. Guard 1/2 + derive compose */

TEST(softshield_guard12_composition_and_d_cast_on_rows_integration) {
    /* Pure helper composition checks. */
    CHECK_EQ(CognitiveSoftShield::compose_alpha_scale(0.01f, true,  false, 0.0f), 0.0f);
    CHECK_EQ(CognitiveSoftShield::compose_alpha_scale(0.01f, false, true,  0.0f), 0.0f);
    CHECK_EQ(CognitiveSoftShield::compose_alpha_scale(0.01f, false, false, 1.0f), 0.0f);
    CHECK(std::fabs(CognitiveSoftShield::compose_alpha_scale(0.01f, false, false, 0.5f) - 0.005f) < 1e-7f);
    CHECK(std::fabs(CognitiveSoftShield::compose_alpha_scale(0.01f, false, false, 0.0f) - 0.01f) < 1e-7f);

    /* Real scheduler derivation `cast_on_rows` check! */
    const int idx = derive_index("cast_on_rows");
    CHECK(idx >= 0);
    const DeriveRow* row = derive_row(idx);
    CHECK(row != nullptr);

    auto run_cast_on = [&](const Request& req, const CastRuntimeConfig& cfg,
                           int32_t pos, int32_t card, bool is_prefill) -> int32_t {
        StepPlan plan{};
        StepEntry e{};
        e.req = &req;
        e.seq = req.id;
        e.card = card;
        e.n_tokens = 1;
        e.ctx_len = pos;
        e.is_prefill = is_prefill;
        plan.e.push_back(e);
        plan.n_tok = 1;
        int32_t cu[2] = { 0, 1 };
        int32_t positions[1] = { pos };
        DeriveInput in{};
        in.plan = &plan;
        in.n_seq = 1;
        in.n_tok = 1;
        in.cu_seqlens = cu;
        in.positions = positions;
        in.cast_cfg = &cfg;
        int32_t out[1] = { -1 };
        int64_t n_out = 0;
        CHECK_EQ(row->fn(in, out, 1, &n_out), RAD_OK);
        CHECK_EQ(n_out, 1);
        return out[0];
    };

    Request req{};
    req.id = 42;
    req.use_cast = true;
    req.prompt = { 10, 11, 12, 13 };
    req.output = { 20, 21 };

    /* A) Default OFF (null pointers): OUTPUT row gets phase 4, scale_q8=0 (1.0f). */
    CastRuntimeConfig cfg_off{};
    const int32_t flag_off = run_cast_on(req, cfg_off, 5, 3, false);
    CHECK_EQ(flag_off & 0xF, 4);
    CHECK_EQ((flag_off >> 20) & 0x3FF, 0);

    /* B) Active binary soft-shield (s = 1.0f) suppresses OUTPUT row completely (exact 0). */
    float    by_card[kCastMaxSeqSlots]{};
    uint64_t card_seq[kCastMaxSeqSlots]{};
    by_card[3] = 1.0f;
    card_seq[3] = 42;
    CastRuntimeConfig cfg_on = cfg_off;
    cfg_on.softshield_by_card  = by_card;
    cfg_on.softshield_card_seq = card_seq;
    CHECK_EQ(run_cast_on(req, cfg_on, 5, 3, false), 0);

    /* C) Smooth partial soft-shield (s = 0.5f) scales alpha_eff to 0.5 (scale_q8 = 64). */
    by_card[3] = 0.5f;
    const int32_t flag_half = run_cast_on(req, cfg_on, 5, 3, false);
    CHECK_EQ(flag_half & 0xF, 4);
    CHECK_EQ((flag_half >> 20) & 0x3FF, 64);

    /* D) Zero soft-shield (s = 0.0f) is bit-identical to default OFF. */
    by_card[3] = 0.0f;
    CHECK_EQ(run_cast_on(req, cfg_on, 5, 3, false), flag_off);

    /* E) Prefill & KV-preemption re-prefill (is_prefill == true) MUST NOT apply stale soft-shield
     *    state: prefill-last stays phase 5 and replayed output stays phase 4. */
    by_card[3] = 1.0f;
    const int32_t flag_pf_recompute = run_cast_on(req, cfg_on, 3, 3, true);
    CHECK_EQ(flag_pf_recompute & 0xF, 5);
    const int32_t flag_replay_pf = run_cast_on(req, cfg_on, 4, 3, true);
    CHECK_EQ(flag_replay_pf & 0xF, 4);

    /* E2) Non-prefill entry hitting prompt_len - 1 with full soft-shield downgrades phase 5 -> 1
     *     so CAST route STILL latches while OUTPUT steering is suppressed. */
    const int32_t flag_pf_nonpre = run_cast_on(req, cfg_on, 3, 3, false);
    CHECK_EQ(flag_pf_nonpre & 0xF, 1);

    /* F) Reused card slot with a DIFFERENT seq_id never inherits stale shield state! */
    Request req_new = req;
    req_new.id = 99;
    CHECK_EQ(run_cast_on(req_new, cfg_on, 5, 3, false), flag_off);

    /* G) Inside <think>: soft-shield NEVER suppresses thinking phase (phase 2/3). */
    Request req_think = req;
    req_think.sp.reasoning.open = 100;
    req_think.sp.reasoning.close = 101;
    req_think.sp.reasoning.set_open_seq(&req_think.sp.reasoning.open, 1);
    req_think.sp.reasoning.set_close_seq(&req_think.sp.reasoning.close, 1);
    req_think.sp.reasoning.starts_open = true;
    req_think.output = { 20, 21 }; /* still inside <think> */
    by_card[3] = 1.0f;
    const int32_t flag_think = run_cast_on(req_think, cfg_on, 5, 3, false);
    CHECK_EQ(flag_think & 0xF, 2);

    /* H) Guard 1 composition: even if soft-shield is 0.0f, Guard 1 keeps steering suppressed. */
    Request req_g1 = req;
    req_g1.cast_suppress_steer = true;
    cfg_on.suppress_steer_on_tools = true;
    by_card[3] = 0.0f;
    CHECK_EQ(run_cast_on(req_g1, cfg_on, 5, 3, false), 0);
}

/* ------------------------------------------------------------------ 6. Speculative rollback */

TEST(softshield_commit_only_speculative_rollback_invariance) {
    auto blob = make_valid_synthetic().build();
    CognitiveSoftShield ss;
    CHECK_EQ(ss.load_memory(blob.data(), blob.size()), RAD_OK);

    std::vector<float> h_prose(8, 0.0f); h_prose[3] = 1.0f; /* comm */
    std::vector<float> h_code(8, 0.0f);  h_code[1]  = 1.0f; /* code */
    std::vector<float> h_tool(8, 0.0f);  h_tool[2]  = 1.0f; /* tool */

    /* Reference step-by-step committed stream: prose, prose, code. */
    CognitiveSoftShieldState ref{};
    ss.step_f32(h_prose.data(), 8, 1, &ref);
    ss.step_f32(h_prose.data(), 8, 1, &ref);
    ss.step_f32(h_code.data(),  8, 1, &ref);

    /* Speculative verify stream where drafts proposed [prose, tool, tool] and ONLY 1 draft
     * (prose) was accepted while the 2 tool drafts were rejected; next step commits code. */
    CognitiveSoftShieldState spec{};
    const std::vector<float>* step1_rows[4] = { &h_prose, &h_prose, &h_tool, &h_tool };
    const int accepted = 1; /* commit rows 0..accepted => rows 0 and 1 ONLY */
    for (int r = 0; r <= accepted; ++r) {
        ss.step_f32(step1_rows[r]->data(), 8, 1, &spec);
    }
    /* Next step commits code. */
    ss.step_f32(h_code.data(), 8, 1, &spec);

    CHECK_EQ(spec.steps, ref.steps);
    CHECK_EQ(spec.shield_active, ref.shield_active);
    CHECK_EQ(spec.shield_factor, ref.shield_factor);
    CHECK(std::fabs(spec.ema_shield - ref.ema_shield) < 1e-7f);
    for (int c = 0; c < 4; ++c) {
        CHECK(std::fabs(spec.ema_heads[c] - ref.ema_heads[c]) < 1e-7f);
    }
}

/* ------------------------------------------------------------------ 7. Zero-ABI tap trailer */

TEST(softshield_tap_trailer_layout_and_roundtrip) {
    constexpr int64_t n_layers = 40;
    std::vector<float> scales((size_t)n_layers + kSoftShieldTapTrailerFloats, 0.0f);
    int64_t rt[kSoftShieldTapRtElems]{};
    int dummy_dev = 0;
    SoftShieldTapDesc desc{};
    desc.magic         = kSoftShieldTapMagic;
    desc.layer_idx     = 26;
    desc.max_rows      = 128;
    desc.d_model       = 8192;
    desc.n_embd        = 2048;
    desc.max_row_bytes = 8192 * 4;
    desc.tap_dev       = &dummy_dev;
    desc.rt            = rt;
    std::memcpy(scales.data() + (size_t)n_layers, &desc, sizeof(desc));

    RadControlVector cv{};
    cv.n_layers = n_layers;
    cv.n_embd   = 2048;
    cv.scales   = scales.data();
    cv.cast_max_slots = (int64_t)(kCastMaxSeqSlots + kCastPerTokCap);

    /* Bit 63 clear => trailer is ignored. */
    CHECK_EQ((((uint64_t)cv.cast_max_slots) & (1ull << 63)), 0ull);

    /* Bit 63 set => trailer decodes cleanly without touching abi/RadControlVector layout. */
    cv.cast_max_slots = (int64_t)(((uint64_t)cv.cast_max_slots) | (1ull << 63));
    SoftShieldTapDesc decoded{};
    std::memcpy(&decoded, cv.scales + (size_t)cv.n_layers, sizeof(decoded));
    CHECK_EQ(decoded.magic, kSoftShieldTapMagic);
    CHECK_EQ(decoded.layer_idx, 26);
    CHECK_EQ(decoded.max_rows, 128);
    CHECK_EQ(decoded.d_model, 8192);
    CHECK_EQ(decoded.n_embd, 2048);
    CHECK_EQ(decoded.tap_dev, &dummy_dev);
    CHECK_EQ(decoded.rt, rt);
    CHECK_EQ((size_t)kSoftShieldTapRtElems, (size_t)6);
}

RAD_TEST_MAIN()
