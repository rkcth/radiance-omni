/* multilingual_guard_test.cpp -- unit & integration tests for the HATS v3 Zero-KL Gated
 * Rank-2 Margin Multilingual Vocab Guard (`core/sample/multilingual_guard.{h,cpp}`). */

#include "rad_test.h"
#include "build/rad_build.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#include "sample/multilingual_guard.h"
#include "sample/sampler.h"
#include "util/simd.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

/* Optional allocation counter for proving zero hot-path heap allocations. */
static std::atomic<int>    g_track_alloc{ 0 };
static std::atomic<size_t> g_alloc_count{ 0 };

struct NoAllocScope {
    NoAllocScope() {
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_alloc.fetch_add(1, std::memory_order_acq_rel);
    }
    ~NoAllocScope() {
        g_track_alloc.fetch_sub(1, std::memory_order_acq_rel);
    }
    size_t count() const { return g_alloc_count.load(std::memory_order_acquire); }
};

} /* anonymous namespace */

/* Complete ASan-safe global operator new/delete replacement set (matching tests/sched_test.cpp). */
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

void* operator new(std::size_t n) {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(n ? n : 1);
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept { return operator new(n, t); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace rad {
namespace {

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0xFFu) {
        /* Preserve NaN / Inf in BF16. */
        return (uint16_t)((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15)   return (uint16_t)(sign | 0x7C00u);
    if (exp >= -14) {
        return (uint16_t)(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)(mant >> 13));
    }
    if (exp >= -24) {
        const uint32_t m = (mant | 0x00800000u) >> (uint32_t)(-14 - exp + 13);
        return (uint16_t)(sign | (uint16_t)m);
    }
    return sign;
}

inline void write_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
}

inline void write_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
}

inline void write_f32_le(std::vector<uint8_t>& out, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    write_u32_le(out, u);
}

/* Build a clean synthetic Q4MG0001 artifact:
 *   K = 3 groups (0 = ko, 1 = ja, 2 = ru)
 *   D = 8 hidden dims (row k of A_proj is unit basis vector e_k)
 *   V = 64 vocab tokens:
 *     - class 0 (tokens 0..15):  Simplified Hanzi (penalized -4.8125 for all groups)
 *     - class 1 (tokens 16..31): Korean Hangul    (0 for ko, -4.8125 for ja/ru)
 *     - class 2 (tokens 32..47): Japanese Kana    (0 for ja, -4.8125 for ko/ru)
 *     - class 3 (tokens 48..55): Russian Cyrillic (0 for ru, -4.8125 for ko/ja)
 *     - class 4 (tokens 56..63): Neutral punct/ws (0 for ALL groups -> NOT true-native!) */
struct SyntheticFixture {
    static constexpr uint32_t K = 3;
    static constexpr uint32_t D = 8;
    static constexpr uint32_t V = 64;
    static constexpr uint32_t U = 5;

    static std::vector<uint8_t> build_bytes(uint32_t version = 1, uint32_t flags = 0,
                                            float tau_on = 0.42f, float tau_off = 0.22f,
                                            float scale_width = 0.25f, float margin_lo = 2.5f,
                                            float margin_hi = 3.5f, float ema_alpha = 0.35f) {
        std::vector<uint8_t> buf;
        buf.reserve(64 + K * D * 2 + V + U * K * 2);
        const char magic[8] = { 'Q', '4', 'M', 'G', '0', '0', '0', '1' };
        buf.insert(buf.end(), magic, magic + 8);
        write_u32_le(buf, version);
        write_u32_le(buf, K);
        write_u32_le(buf, D);
        write_u32_le(buf, V);
        write_u32_le(buf, U);
        write_u32_le(buf, flags);
        write_f32_le(buf, tau_on);
        write_f32_le(buf, tau_off);
        write_f32_le(buf, scale_width);
        write_f32_le(buf, margin_lo);
        write_f32_le(buf, margin_hi);
        write_f32_le(buf, ema_alpha);
        for (int i = 0; i < 8; ++i) buf.push_back(0);
        CHECK_EQ(buf.size(), (size_t)64);

        /* A_proj [K, D]: row k = e_k */
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t d = 0; d < D; ++d) {
                write_u16_le(buf, f32_to_bf16_bits(k == d ? 1.0f : 0.0f));
            }
        }

        /* token_class [V] */
        for (uint32_t t = 0; t < V; ++t) {
            uint8_t cls = 4;
            if (t < 16)      cls = 0; /* Hanzi */
            else if (t < 32) cls = 1; /* Korean */
            else if (t < 48) cls = 2; /* Japanese */
            else if (t < 56) cls = 3; /* Russian */
            else             cls = 4; /* Neutral */
            buf.push_back(cls);
        }

        /* class_lut [U, K] */
        const float lut[U][K] = {
            { -4.8125f, -4.8125f, -4.8125f }, /* 0: Hanzi */
            {  0.0f,    -4.8125f, -4.8125f }, /* 1: Korean */
            { -4.8125f,  0.0f,    -4.8125f }, /* 2: Japanese */
            { -4.8125f, -4.8125f,  0.0f    }, /* 3: Russian */
            {  0.0f,     0.0f,     0.0f    }, /* 4: Neutral */
        };
        for (uint32_t c = 0; c < U; ++c) {
            for (uint32_t k = 0; k < K; ++k) {
                write_u16_le(buf, f32_to_bf16_bits(lut[c][k]));
            }
        }
        return buf;
    }

    static std::vector<uint8_t> build_custom_shape(uint32_t K_c, uint32_t D_c) {
        std::vector<uint8_t> buf;
        const uint32_t V_c = 16, U_c = 2;
        const char magic[8] = { 'Q', '4', 'M', 'G', '0', '0', '0', '1' };
        buf.insert(buf.end(), magic, magic + 8);
        write_u32_le(buf, 1);
        write_u32_le(buf, K_c);
        write_u32_le(buf, D_c);
        write_u32_le(buf, V_c);
        write_u32_le(buf, U_c);
        write_u32_le(buf, 0);
        write_f32_le(buf, 0.42f);
        write_f32_le(buf, 0.22f);
        write_f32_le(buf, 0.25f);
        write_f32_le(buf, 2.5f);
        write_f32_le(buf, 3.5f);
        write_f32_le(buf, 0.35f);
        for (int i = 0; i < 8; ++i) buf.push_back(0);
        for (uint32_t k = 0; k < K_c; ++k) {
            for (uint32_t d = 0; d < D_c; ++d) {
                const float v = ((float)((k * 17u + d * 13u) % 29u) - 14.0f) * 0.0625f;
                write_u16_le(buf, f32_to_bf16_bits(v));
            }
        }
        for (uint32_t t = 0; t < V_c; ++t) buf.push_back((uint8_t)(t & 1u));
        for (uint32_t c = 0; c < U_c; ++c) {
            for (uint32_t k = 0; k < K_c; ++k) {
                write_u16_le(buf, f32_to_bf16_bits(c == 0 ? -4.0f : 0.0f));
            }
        }
        return buf;
    }
};

static bool file_exists(const char* p) {
    struct stat st{};
    return p && *p && ::stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t nw = data.empty() ? 0 : std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
    return nw == data.size();
}

/* ------------------------------------------------------------------ 1. Validation & Disk Load */

TEST(binary_loader_rejects_corrupted_truncated_and_nan_artifacts) {
    const std::vector<uint8_t> good =
        SyntheticFixture::build_bytes(1, 0, 0.43f, 0.21f, 0.27f, 2.4f, 3.6f, 0.37f);
    MultilingualGuard g;
    std::string why;
    CHECK_EQ(g.load_memory(good.data(), good.size(), "good", &why), RAD_OK);
    CHECK(g.loaded());
    CHECK_EQ(g.n_groups(), 3);
    CHECK_EQ(g.d_model(), 8);
    CHECK_EQ(g.n_vocab(), 64);
    CHECK_EQ(g.n_classes(), 5);
    CHECK(!g.is_true_native_class(4)); /* Neutral class excluded */
    CHECK(g.is_true_native_class(1));
    CHECK(g.is_non_ascii_script_class(0));

    /* Verify header_config() preserves all 6 calibrated header hyperparameters verbatim. */
    const MultilingualGuardConfig hcfg = g.header_config();
    CHECK_NEAR(hcfg.tau_on,      0.43f, 1e-6f);
    CHECK_NEAR(hcfg.tau_off,     0.21f, 1e-6f);
    CHECK_NEAR(hcfg.scale_width, 0.27f, 1e-6f);
    CHECK_NEAR(hcfg.margin_lo,   2.4f,  1e-6f);
    CHECK_NEAR(hcfg.margin_hi,   3.6f,  1e-6f);
    CHECK_NEAR(hcfg.ema_alpha,   0.37f, 1e-6f);
    CHECK_EQ(hcfg.native_prob_min, 0.0f); /* Default OFF (matches proven guard_core.py) */

    /* Self-contained disk load() test using radtest::tmpdir(). */
    {
        const std::string dir = radtest::tmpdir();
        const std::string ok_path = radtest::tmp_path("mguard_valid.bin");
        const std::string tr_path = radtest::tmp_path("mguard_trunc.bin");
        CHECK(write_file_bytes(ok_path, good));
        auto trunc = good;
        trunc.pop_back();
        CHECK(write_file_bytes(tr_path, trunc));

        MultilingualGuard gd;
        CHECK_EQ(gd.load(ok_path, &why), RAD_OK);
        CHECK(gd.loaded());
        CHECK_EQ(gd.file_bytes(), good.size());
        CHECK_NEAR(gd.header_config().tau_on, 0.43f, 1e-6f);

        CHECK_EQ(gd.load(tr_path, &why), (int)RAD_E_FORMAT);
        CHECK(!gd.loaded());
        CHECK_EQ(gd.load(dir, &why), (int)RAD_E_INVAL);
        CHECK_EQ(gd.load(dir + "/missing.bin", &why), (int)RAD_E_IO);
    }

    /* Bad magic, version, flags, non-zero pad bytes */
    {
        auto b = good;
        b[0] = 'X';
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_magic", &why), (int)RAD_E_FORMAT);
        CHECK(!g.loaded());
    }
    {
        auto b = SyntheticFixture::build_bytes(/*version=*/2);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_ver", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = SyntheticFixture::build_bytes(/*version=*/1, /*flags=*/1);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_flags", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = good;
        b[60] = 0x01; /* non-zero reserved pad byte */
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_pad", &why), (int)RAD_E_FORMAT);
    }
    /* Truncated header, truncated payload, trailing garbage */
    CHECK_EQ(g.load_memory(good.data(), 32, "trunc_hdr", &why), (int)RAD_E_FORMAT);
    CHECK_EQ(g.load_memory(good.data(), good.size() - 1, "trunc_pay", &why), (int)RAD_E_FORMAT);
    {
        auto b = good;
        b.push_back(0);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "extra_byte", &why), (int)RAD_E_FORMAT);
    }
    /* Invalid header floats */
    {
        auto b = SyntheticFixture::build_bytes(1, 0, std::nanf(""), 0.22f, 0.25f);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "nan_hdr", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = SyntheticFixture::build_bytes(1, 0, 0.20f, 0.30f, 0.25f);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_tau", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = SyntheticFixture::build_bytes(1, 0, 0.42f, 0.22f, 0.0f);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_width", &why), (int)RAD_E_FORMAT);
    }
    /* NaN / Inf in A_proj */
    {
        auto b = good;
        const uint16_t qnan = 0x7FC0u;
        b[64] = (uint8_t)(qnan & 0xFFu);
        b[65] = (uint8_t)(qnan >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "nan_a", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = good;
        const uint16_t inf = 0x7F80u;
        b[64] = (uint8_t)(inf & 0xFFu);
        b[65] = (uint8_t)(inf >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "inf_a", &why), (int)RAD_E_FORMAT);
    }
    /* Out-of-bounds token_class (>= n_classes) */
    {
        auto b = good;
        const size_t tc_off = 64 + SyntheticFixture::K * SyntheticFixture::D * 2;
        b[tc_off + 5] = (uint8_t)SyntheticFixture::U;
        CHECK_EQ(g.load_memory(b.data(), b.size(), "oob_tc", &why), (int)RAD_E_FORMAT);
    }
    /* NaN and positive (> 0) entry in class_lut */
    {
        auto b = good;
        const size_t lut_off = 64 + SyntheticFixture::K * SyntheticFixture::D * 2 + SyntheticFixture::V;
        const uint16_t qnan = 0x7FC0u;
        b[lut_off] = (uint8_t)(qnan & 0xFFu);
        b[lut_off + 1] = (uint8_t)(qnan >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "nan_lut", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = good;
        const size_t lut_off = 64 + SyntheticFixture::K * SyntheticFixture::D * 2 + SyntheticFixture::V;
        const uint16_t pos = f32_to_bf16_bits(1.0f);
        b[lut_off] = (uint8_t)(pos & 0xFFu);
        b[lut_off + 1] = (uint8_t)(pos >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "pos_lut", &why), (int)RAD_E_FORMAT);
    }
}

/* ------------------------------------------------------------------ 2. F16 & Cross-ISA Parity */

TEST(projection_f16_and_cross_isa_simd_levels_agree_on_non_aligned_shapes) {
    /* Non-multiple-of-4 K=7 and non-multiple-of-16 D=23 exercises every SIMD & tail loop. */
    const auto bytes = SyntheticFixture::build_custom_shape(7, 23);
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "non_aligned"), RAD_OK);

    /* Include normals, negative zero, and subnormal values in F16. */
    std::vector<float>    h_f32(23, 0.0f);
    std::vector<uint16_t> h_f16(23, 0);
    std::vector<uint16_t> h_bf16(23, 0);
    for (int d = 0; d < 23; ++d) {
        if (d == 0) {
            h_f16[d] = 0x8000u; /* -0.0f */
            h_f32[d] = -0.0f;
        } else if (d == 1) {
            h_f16[d] = 0x0001u; /* smallest positive F16 subnormal: 2^-24 */
            h_f32[d] = std::ldexp(1.0f, -24);
        } else if (d == 2) {
            h_f16[d] = 0x800Au; /* negative F16 subnormal: -10 * 2^-24 */
            h_f32[d] = -std::ldexp(10.0f, -24);
        } else {
            const float v = ((float)((d * 7) % 15) - 7.0f) * 0.125f;
            h_f16[d] = f32_to_f16_bits(v);
            h_f32[d] = v;
        }
        h_bf16[d] = f32_to_bf16_bits(h_f32[d]);
    }

    /* Reference scalar projection. */
    const int orig_lvl = simd::level();
    simd::force_level(simd::kScalar);
    float ref_f32[kMultilingualGuardMaxGroups]{};
    float ref_f16[kMultilingualGuardMaxGroups]{};
    CHECK(g.project_scores(h_f32.data(), ref_f32));
    CHECK(g.project_scores_f16(h_f16.data(), ref_f16));
    for (int k = 0; k < 7; ++k) {
        CHECK_NEAR(ref_f16[k], ref_f32[k], 1e-5f);
    }

    /* Non-finite F16 (NaN / Inf) fails closed cleanly. */
    {
        auto h_nan = h_f16;
        h_nan[3] = 0x7E00u; /* F16 qNaN */
        float sc[kMultilingualGuardMaxGroups]{};
        CHECK(!g.project_scores_f16(h_nan.data(), sc));
    }
    {
        auto h_inf = h_f16;
        h_inf[3] = 0x7C00u; /* F16 +Inf */
        float sc[kMultilingualGuardMaxGroups]{};
        CHECK(!g.project_scores_f16(h_inf.data(), sc));
    }

    /* Force every supported SIMD level (kScalar, kAvx2, kAvx512) and verify parity. */
    for (int lvl : { (int)simd::kScalar, (int)simd::kAvx2, (int)simd::kAvx512 }) {
        simd::force_level(lvl);
        float sc_f32[kMultilingualGuardMaxGroups]{};
        float sc_bf16[kMultilingualGuardMaxGroups]{};
        float sc_f16[kMultilingualGuardMaxGroups]{};
        CHECK(g.project_scores(h_f32.data(), sc_f32));
        CHECK(g.project_scores_bf16(h_bf16.data(), sc_bf16));
        CHECK(g.project_scores_f16(h_f16.data(), sc_f16));
        for (int k = 0; k < 7; ++k) {
            CHECK_NEAR(sc_f32[k], ref_f32[k], 1e-5f);
            CHECK_NEAR(sc_f16[k], ref_f32[k], 1e-5f);
            CHECK_NEAR(sc_bf16[k], ref_f32[k], 1e-3f);
        }
    }
    simd::force_level(orig_lvl);
}

/* ------------------------------------------------------------------ 3. Inactive & Non-Inversion */

TEST(inactive_negative_projection_and_guard1_guard2_produce_exact_zero_delta) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg = g.header_config();

    std::vector<float> base_logits(SyntheticFixture::V, 0.0f);
    base_logits[0]  = 10.0f; /* Hanzi */
    base_logits[16] = 9.0f;  /* Korean */
    base_logits[32] = 8.0f;  /* Japanese */

    /* (a) EN / Code / zh-CN low scores (< tau_on) -> exact 0.0f delta. */
    {
        MultilingualGuardState st;
        auto logits = base_logits;
        const float h_en[8] = { 0.10f, 0.15f, -0.05f, 0, 0, 0, 0, 0 };
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_en), 0);
        CHECK(logits == base_logits);
        CHECK_EQ(st.active_group, -1);
    }

    /* (b) Negative sign-inversion proof: strong negative projection (-5.0f) MUST NOT boost Hanzi! */
    {
        MultilingualGuardState st;
        auto logits = base_logits;
        const float h_neg[8] = { -5.0f, -4.0f, -3.0f, 0, 0, 0, 0, 0 };
        int32_t k_act = -99;
        float   gate  = -99.0f;
        g.step_gate(cfg, st, h_neg, &k_act, &gate);
        CHECK_EQ(k_act, -1);
        CHECK_EQ(gate, 0.0f);
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_neg), 0);
        CHECK(logits == base_logits);
    }

    /* (c) Non-finite hidden state -> fail-closed, EMA uncorrupted. */
    {
        MultilingualGuardState st;
        auto logits = base_logits;
        const float h_nan[8] = { std::nanf(""), 1.0f, 0, 0, 0, 0, 0, 0 };
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_nan), 0);
        CHECK(logits == base_logits);
        CHECK(!st.ema_initialized);
    }

    /* (d) Guard 1: active JSON/GBNF/tool schema auto-zeros even on strong Korean hidden state. */
    {
        MultilingualGuardState st;
        st.set_schema_suspended(true);
        auto logits = base_logits;
        const float h_ko[8] = { 1.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0 };
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);
        CHECK_EQ(st.steps_suspended, (uint64_t)1);
    }

    /* (e) Guard 2: code fence (``` split across chunks) and <tool_call>...</tool_call>. */
    {
        MultilingualGuardState st;
        const float h_ko[8] = { 1.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0 };

        st.observe_generated_text("Here is code:\n`");
        CHECK(!st.in_code_fence);
        st.observe_generated_text("``python\nx = 1\n");
        CHECK(st.in_code_fence);
        auto logits = base_logits;
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);

        st.observe_generated_text("```\nDone.");
        CHECK(!st.in_code_fence);
        CHECK(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko) > 0);

        st.observe_generated_text("<tool_");
        CHECK(!st.in_tool_call);
        st.observe_generated_text("call>{\"name\":\"f\"}");
        CHECK(st.in_tool_call);
        logits = base_logits;
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);

        st.observe_generated_text("</tool_call>");
        CHECK(!st.in_tool_call);
        CHECK(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko) > 0);
    }
}

/* ------------------------------------------------------------------ 4. Rank-2 Margin & Sharding */

TEST(rank2_true_native_margin_suppresses_leaks_and_preserves_intentional_translations) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg = g.header_config(); /* native_prob_min == 0.0f by default */
    const float h_ko[8] = { 1.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0 };

    /* (a) Leaking Hanzi top-1 (10.0) with competitive Korean rank-2 (8.5, gap = 1.5 <= 2.5):
     * MUST suppress Hanzi by -4.8125 so Korean token 16 wins! */
    {
        MultilingualGuardState st;
        std::vector<float> logits(SyntheticFixture::V, -20.0f);
        logits[0]  = 10.0f; /* Hanzi leak */
        logits[16] = 8.5f;  /* Korean native rank-2 */
        logits[56] = 9.5f;  /* Neutral punctuation */
        const int32_t mod = g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko);
        CHECK(mod >= 1);
        CHECK_NEAR(logits[0], 10.0f - 4.8125f, 1e-4f);
        CHECK_EQ(logits[16], 8.5f);
        CHECK_EQ(logits[56], 9.5f);
        CHECK_EQ(st.top1_flips, (uint64_t)1);
    }

    /* (b) Intentional Hanzi translation: Hanzi top-1 (10.0) vs cluster of 4 Korean tokens at 6.0
     * (gap = 4.0 >= margin_hi=3.5). With default native_prob_min=0.0f -> MUST ABSTAIN! */
    {
        MultilingualGuardState st;
        const int32_t ids[6]  = { 0, 16, 17, 18, 19, 56 };
        float         vals[6] = { 10.0f, 6.0f, 6.0f, 6.0f, 6.0f, 9.5f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 6), 0);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(st.steps_margin_abstained, (uint64_t)1);
    }

    /* (c) Opt-in native_prob_min=0.05f triggers when cluster probability mass >= 5%. */
    {
        MultilingualGuardConfig prob_cfg = cfg;
        prob_cfg.native_prob_min = 0.05f;
        MultilingualGuardState st;
        const int32_t ids[5]  = { 0, 16, 17, 18, 19 };
        float         vals[5] = { 10.0f, 6.4f, 6.4f, 6.4f, 6.4f }; /* P_native ~= 0.098 >= 0.05 */
        CHECK_EQ(g.apply_to_candidates(prob_cfg, st, 0, 1.0f, ids, vals, 5), 1);
        CHECK_NEAR(vals[0], 10.0f - 4.8125f, 1e-4f);
    }

    /* (d) Intentional foreign token with ONLY neutral punctuation in top-K -> MUST ABSTAIN! */
    {
        MultilingualGuardState st;
        const int32_t ids[3]  = { 0, 56, 57 };
        float         vals[3] = { 10.0f, 9.8f, 9.5f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 3), 0);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(st.steps_margin_abstained, (uint64_t)1);
    }

    /* (e) Smooth linear taper in (margin_lo=2.5, margin_hi=3.5) and logit_scale != 1.0f! */
    {
        MultilingualGuardState st;
        const int32_t ids[2]  = { 0, 16 };
        /* Scaled logits at temp = 0.5 (raw_z = val * 0.5): raw 10.0 vs 7.0 -> gap = 3.0 -> w = 0.5.
         * Delta in scaled space = (0.5 * -4.8125) / 0.5 = -4.8125! */
        float vals[2] = { 20.0f, 14.0f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 2, /*logit_scale=*/0.5f), 1);
        CHECK_NEAR(vals[0], 20.0f - 4.8125f, 1e-4f);
        CHECK_EQ(vals[1], 14.0f);

        /* At temp = 2.0 (raw_z = val * 2.0): raw 10.0 vs 8.0 -> gap = 2.0 <= 2.5 -> w = 1.0.
         * Delta in scaled space = -4.8125 / 2.0 = -2.40625! */
        float vals2[2] = { 5.0f, 4.0f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals2, 2, /*logit_scale=*/2.0f), 1);
        CHECK_NEAR(vals2[0], 5.0f - 4.8125f / 2.0f, 1e-4f);
    }

    /* (f) Vocab-sharded compute_sparse_biases: global top-K has Hanzi 0 (shard 0), Korean 16
     * (shard 0), and Japanese 34 (shard 1). Each shard receives ONLY its own local columns! */
    {
        const int32_t ids[3]  = { 0, 16, 34 };
        const float   vals[3] = { 10.0f, 8.5f, 8.0f }; /* gap = 1.5 <= 2.5 -> both 0 & 34 penalized */
        MultilingualGuardState st0, st1;
        std::vector<int32_t> p0, p1;
        std::vector<float>   v0, v1;
        /* Rank 0 owns [0, 32), Rank 1 owns [32, 64). */
        CHECK_EQ(g.compute_sparse_biases(cfg, st0, 0, 1.0f, ids, vals, 3, /*row=*/1,
                                         0, 32, &p0, &v0), 2);
        CHECK_EQ(g.compute_sparse_biases(cfg, st1, 0, 1.0f, ids, vals, 3, /*row=*/1,
                                         32, 64, &p1, &v1), 2);
        CHECK_EQ(v0.size(), (size_t)1);
        CHECK_EQ(p0[0], 1);  CHECK_EQ(p0[1], 0); /* local col 0 on shard 0 */
        CHECK_NEAR(v0[0], -4.8125f, 1e-4f);

        CHECK_EQ(v1.size(), (size_t)1);
        CHECK_EQ(p1[0], 1);  CHECK_EQ(p1[1], 2); /* global 34 - vocab_off 32 = local col 2 */
        CHECK_NEAR(v1[0], -4.8125f, 1e-4f);
    }

    /* (g) Prompt-script relaxation: prompt in Korean (3 tokens) quoting 1 Russian token relaxes
     * Russian class 3 while still suppressing unquoted Hanzi class 0! */
    {
        MultilingualGuardConfig pr_cfg = cfg;
        pr_cfg.enable_prompt_relax = true;
        MultilingualGuardState st;
        const int32_t prompt[4] = { 16, 17, 18, 48 }; /* 3x ko (cls 1), 1x ru (cls 3) */
        st.init_prompt_relax(g, prompt, 4);
        CHECK(!st.is_prompt_relaxed(1));
        CHECK(st.is_prompt_relaxed(3));
        CHECK(!st.is_prompt_relaxed(0));

        const int32_t ids[3]  = { 16, 48, 0 };
        float         vals[3] = { 10.0f, 9.0f, 8.5f };
        CHECK_EQ(g.apply_to_candidates(pr_cfg, st, 0, 1.0f, ids, vals, 3), 1);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(vals[1], 9.0f);
        CHECK_NEAR(vals[2], 8.5f - 4.8125f, 1e-4f);
    }
}

/* ------------------------------------------------------------------ 5. Hysteresis & Zero-Alloc */

TEST(hysteresis_latch_switch_and_zero_hotpath_allocations) {
    const auto bytes = SyntheticFixture::build_bytes(1, 0, 0.42f, 0.22f, 0.25f, 2.5f, 3.5f, 0.50f);
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg = g.header_config(); /* tau_on=0.42, tau_off=0.22, width=0.25, ema=0.50 */

    MultilingualGuardState st;
    int32_t k_act = -1;
    float   gate  = 0.0f;

    /* Step 1: below tau_on (0.35 < 0.42) -> inactive. */
    const float h1[8] = { 0.35f, 0, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h1, &k_act, &gate);
    CHECK_EQ(k_act, -1);
    CHECK_EQ(gate, 0.0f);

    /* Step 2: push EMA above tau_on: 0.5*0.35 + 0.5*0.65 = 0.50 >= 0.42 -> latches group 0! */
    const float h2[8] = { 0.65f, 0, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h2, &k_act, &gate);
    CHECK_EQ(k_act, 0);
    CHECK_NEAR(gate, 1.0f, 1e-5f);

    /* Step 3 (switch_hysteresis block): challenger group 1 reaches EMA=0.55 vs cur=0.50 (margin
     * 0.05 <= switch_hysteresis=0.10) -> MUST STAY on group 0! */
    const float h_weak_ch[8] = { 0.50f, 1.10f, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h_weak_ch, &k_act, &gate);
    CHECK_EQ(k_act, 0);

    /* Step 4 (switch_hysteresis switch): challenger group 1 reaches EMA=0.775 vs cur=0.45
     * (margin 0.325 > 0.10 and >= tau_on) -> MUST SWITCH to group 1! */
    const float h_strong_ch[8] = { 0.40f, 1.00f, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h_strong_ch, &k_act, &gate);
    CHECK_EQ(k_act, 1);
    CHECK_NEAR(gate, 1.0f, 1e-5f);

    /* Step 5: dip group 1 to 0.3875 >= tau_off (0.22) -> stays latched on group 1! */
    const float h_dip[8] = { 0.0f, 0.0f, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h_dip, &k_act, &gate);
    CHECK_EQ(k_act, 1);
    CHECK_NEAR(gate, (0.3875f - 0.22f) / 0.25f, 1e-4f);

    /* Step 6: drop group 1 to 0.19375 < tau_off (0.22) -> unlatches! */
    g.step_gate(cfg, st, h_dip, &k_act, &gate);
    CHECK_EQ(k_act, -1);
    CHECK_EQ(gate, 0.0f);

    /* Hot-path zero heap allocations verification! */
    std::vector<float> logits(SyntheticFixture::V, 0.0f);
    logits[0]  = 10.0f;
    logits[16] = 9.0f;
    std::vector<int32_t> pairs;
    std::vector<float>   vals;
    pairs.reserve(128);
    vals.reserve(64);
    const int32_t cids[2] = { 0, 16 };
    float         cvals[2] = { 10.0f, 9.0f };
    uint16_t      h_bf16[8];
    uint16_t      h_f16[8];
    for (int i = 0; i < 8; ++i) {
        h_bf16[i] = f32_to_bf16_bits(h2[i]);
        h_f16[i]  = f32_to_f16_bits(h2[i]);
    }

    {
        NoAllocScope guard_alloc;
        for (int it = 0; it < 32; ++it) {
            logits[0] = 10.0f;
            logits[16] = 9.0f;
            cvals[0] = 10.0f;
            cvals[1] = 9.0f;
            pairs.clear();
            vals.clear();
            float scores[kMultilingualGuardMaxGroups];
            st.observe_generated_text("hello");
            g.project_scores_f16(h_f16, scores);
            g.step_gate(cfg, st, h2, &k_act, &gate);
            g.step_gate_bf16(cfg, st, h_bf16, &k_act, &gate);
            g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h2);
            g.apply_to_candidates(cfg, st, 0, 1.0f, cids, cvals, 2);
            g.compute_sparse_biases(cfg, st, 0, 1.0f, cids, cvals, 2, 0, 0, 64, &pairs, &vals);
        }
        CHECK_EQ(guard_alloc.count(), (size_t)0);
    }
}

/* ------------------------------------------------------------------ 6. Real Qwen4 Artifact */

TEST(real_qwen4_multilingual_guard_v1_artifact_loads_and_executes_fast) {
    const char* env_path = std::getenv("RAD_TEST_MGUARD_BIN");
    const char* path = (env_path && *env_path)
        ? env_path
        : "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/multilingual_guard/"
          "qwen4_multilingual_guard_v1.bin";
    if (!file_exists(path)) {
        RAD_INFO("skipping real artifact check (not present at %s)", path);
        return;
    }

    MultilingualGuard g;
    std::string why;
    CHECK_EQ(g.load(path, &why), RAD_OK);
    CHECK(g.loaded());
    CHECK_EQ(g.version(), 1u);
    CHECK_EQ(g.n_groups(), 29);
    CHECK_EQ(g.d_model(), 2048);
    CHECK_EQ(g.n_vocab(), 248320);
    CHECK_EQ(g.n_classes(), 41);
    CHECK_EQ(g.file_bytes(), (size_t)369546);

    /* Verify BF16 and F32 projections agree on a vector aligned with group 15 (ko). */
    double norm2 = 0.0;
    for (int32_t d = 0; d < g.d_model(); ++d) {
        const double a = (double)g.a_proj()[15u * (size_t)g.d_model() + (size_t)d];
        norm2 += a * a;
    }
    CHECK(norm2 > 0.0);
    const float scale = (float)(0.85 / norm2);
    std::vector<uint16_t> h_bf16((size_t)g.d_model());
    std::vector<float>    h_f32((size_t)g.d_model());
    for (int32_t d = 0; d < g.d_model(); ++d) {
        const float v = g.a_proj()[15u * (size_t)g.d_model() + (size_t)d] * scale;
        h_bf16[(size_t)d] = f32_to_bf16_bits(v);
        uint32_t bits = (uint32_t)h_bf16[(size_t)d] << 16;
        std::memcpy(&h_f32[(size_t)d], &bits, 4);
    }
    float s_f32[kMultilingualGuardMaxGroups]{};
    float s_bf16[kMultilingualGuardMaxGroups]{};
    CHECK(g.project_scores(h_f32.data(), s_f32));
    CHECK(g.project_scores_bf16(h_bf16.data(), s_bf16));
    for (int32_t k = 0; k < g.n_groups(); ++k) {
        CHECK_NEAR(s_f32[k], s_bf16[k], 1e-4f);
    }
    CHECK(s_f32[15] > 0.5f);

    const MultilingualGuardConfig cfg = g.header_config();
    MultilingualGuardState st;
    int32_t k_act = -1;
    float   gate  = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    {
        NoAllocScope guard_alloc;
        for (int i = 0; i < 1000; ++i) {
            g.step_gate_bf16(cfg, st, h_bf16.data(), &k_act, &gate);
        }
        CHECK_EQ(guard_alloc.count(), (size_t)0);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 1000.0;
    CHECK_EQ(k_act, 15);
    CHECK(gate > 0.0f);
    RAD_INFO("qwen4_multilingual_guard_v1.bin: step_gate_bf16 avg = %.2f us/step (K=29, D=2048)", us);
}

/* ------------------------------------------------------------------ 7. Builder & Sampler E2E */

TEST(builder_keep_logits_hidden_is_opt_in_and_plan_level_consistent) {
    Registry reg;
    if (reg.load_plugin(home() + "/kernels/libref.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    auto run_build = [&](bool keep_hidden, const Program* ref, int64_t max_tok) {
        RadModelMeta meta{};
        meta.arch_id = "mg_builder_test";
        meta.name    = "mg_builder_test";
        meta.n_vocab = SyntheticFixture::V;
        meta.n_embd  = SyntheticFixture::D;
        RadBuildCtx bc{};
        bc.rank = 0; bc.world_size = 1; bc.max_seqs = 2; bc.max_tok = max_tok; bc.max_ctx = 64;
        bc.shape_probe = (ref != nullptr) ? 1 : 0;
        bc.scope = "";
        Builder b(reg, meta, bc);
        if (ref) b.set_reference(ref);
        b.set_keep_logits_hidden(keep_hidden);

        RadBufDecl hd{};
        hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = 2; hd.shape[1] = SyntheticFixture::D;
        hd.kind = RAD_BUF_TRANSIENT; hd.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_hout = rad_decl_buffer(&b, "hout", &hd);
        CHECK(b_hout != RAD_NULL_HANDLE);

        RadBufDecl ld{};
        ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = SyntheticFixture::V;
        ld.kind = RAD_BUF_TRANSIENT; ld.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_logits = rad_decl_buffer(&b, "logits", &ld);
        CHECK(b_logits != RAD_NULL_HANDLE);
        CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);

        RadWeightDecl wd{};
        wd.dtype = RAD_BF16; wd.rank = 2; wd.shape[0] = SyntheticFixture::V;
        wd.shape[1] = SyntheticFixture::D; wd.access = RAD_ACCESS_VOCAB;
        const rad_weight w_head = rad_decl_weight(&b, "output.weight", &wd);
        CHECK(w_head != RAD_NULL_HANDLE);

        RadParam lp[] = {
            { "M", RAD_P_RANGE, 1, 2, nullptr },
            { "n_vocab", RAD_P_INT, (long long)SyntheticFixture::V, 0, nullptr },
            { "n_embd", RAD_P_INT, (long long)SyntheticFixture::D, 0, nullptr },
            { "dtype", RAD_P_STR, 0, 0, "bf16" },
        };
        const rad_op op_lg = rad_decl_op(&b, "logits_gemm", lp, 4, &w_head, 1);
        CHECK(op_lg != RAD_NULL_HANDLE);
        CHECK_EQ(rad_op_reads(&b, op_lg, &b_hout, 1), RAD_OK);
        CHECK_EQ(rad_op_writes(&b, op_lg, &b_logits, 1), RAD_OK);

        SamplerConfig sc{};
        sc.n_vocab = SyntheticFixture::V;
        sc.n_vocab_local = SyntheticFixture::V;
        sc.max_seqs = 2;
        sc.max_tok = 4;
        sc.max_candidates = 32;
        sc.multilingual_guard = keep_hidden;
        sc.multilingual_guard_top_k = 16;
        Sampler smp;
        CHECK_EQ(smp.declare(&b, sc), RAD_OK);
        CHECK_EQ(b.finish(), RAD_OK);
        return std::make_pair(std::move(b.program()), b_hout);
    };

    auto [prog_off, hout_off] = run_build(false, nullptr, 4);
    CHECK_EQ(prog_off.logits_hidden_buf, (rad_buf)RAD_NULL_HANDLE);
    const int32_t last_op_off = (int32_t)prog_off.ops.size() - 1;
    CHECK(prog_off.buffers[hout_off].last_use < last_op_off);

    auto [prog_on, hout_on] = run_build(true, nullptr, 4);
    CHECK_EQ(prog_on.logits_hidden_buf, hout_on);
    const int32_t last_op_on = (int32_t)prog_on.ops.size() - 1;
    CHECK_EQ(prog_on.buffers[hout_on].last_use, last_op_on);

    /* Verify sizing probe (plan_level / set_reference) matches buffer list and liveness. */
    auto [prog_probe, hout_probe] = run_build(true, &prog_on, 2);
    CHECK_EQ(prog_probe.buffers.size(), prog_on.buffers.size());
    CHECK_EQ(prog_probe.logits_hidden_buf, hout_probe);
    CHECK_EQ(prog_probe.buffers[hout_probe].last_use, (int32_t)prog_probe.ops.size() - 1);
}

TEST(sampler_probe_raw_topk_and_mguard_logit_bias_flip_leaking_hanzi_on_libref) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig mcfg = g.header_config();

    Registry reg;
    if (reg.load_plugin(home() + "/kernels/libref.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    RadModelMeta meta{};
    meta.arch_id = "mguard_sampler_test";
    meta.name    = "mguard_sampler_test";
    meta.n_vocab = SyntheticFixture::V;
    meta.n_embd  = SyntheticFixture::D;
    RadBuildCtx bctx{};
    bctx.rank = 0;
    bctx.world_size = 1;
    bctx.max_tok = 4;
    bctx.max_seqs = 2;
    bctx.max_ctx = 64;
    bctx.scope = "";

    Builder b(reg, meta, bctx);
    RadBufDecl ld{};
    ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = SyntheticFixture::V;
    ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
    const rad_buf b_logits = rad_decl_buffer(&b, "logits", &ld);
    CHECK(b_logits != RAD_NULL_HANDLE);
    CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);

    RadBufDecl td{};
    td.dtype = RAD_I32; td.rank = 2; td.shape[0] = 2; td.shape[1] = 1;
    td.kind = RAD_BUF_PERSIST; td.domain = RAD_DOMAIN_DEVICE;
    const rad_buf b_tok = rad_decl_buffer(&b, "tokens", &td);
    CHECK(b_tok != RAD_NULL_HANDLE);

    SamplerConfig sc{};
    sc.n_vocab = SyntheticFixture::V;
    sc.n_vocab_local = SyntheticFixture::V;
    sc.max_seqs = 2;
    sc.max_tok = 4;
    sc.max_hist = 64;
    sc.max_candidates = 12; /* deliberately smaller than top_k=64 to test mguard_k() clamping! */
    sc.multilingual_guard = true;
    sc.multilingual_guard_top_k = 64;

    Sampler smp;
    CHECK_EQ(smp.declare(&b, sc), RAD_OK);
    CHECK_EQ(b.finish(), RAD_OK);
    CHECK(smp.has_mguard_probe());
    CHECK(smp.has_mguard_logit_bias());
    CHECK_EQ(smp.mguard_k(), (int64_t)12);

    Program prog = std::move(b.program());
    Ctx ctx;
    CtxDesc cd{};
    cd.program = &prog;
    cd.record_passes = false;
    CHECK_EQ(ctx.init(cd), RAD_OK);
    for (size_t i = 1; i < prog.ops.size(); ++i)
        CHECK_EQ(ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);

    Request r0, r1;
    r0.id = 1; r0.sp.temp = 0.0f;
    r1.id = 2; r1.sp.temp = 0.0f;
    std::string err;
    CHECK_EQ(smp.begin_request(r0.id, r0.sp, &err), RAD_OK);
    CHECK_EQ(smp.begin_request(r1.id, r1.sp, &err), RAD_OK);
    std::vector<Request*> reqs = { &r0, &r1 };
    CHECK_EQ(smp.build_step(reqs, 1), RAD_OK);

    float* lp = static_cast<float*>(ctx.buf_ptr(b_logits));
    CHECK(lp != nullptr);
    for (int i = 0; i < 2 * (int)SyntheticFixture::V; ++i) lp[i] = -10.0f;
    lp[0]  = 10.0f;
    lp[16] = 8.5f;
    lp[SyntheticFixture::V + 0]  = 10.0f;
    lp[SyntheticFixture::V + 16] = 8.5f;

    const int32_t k = (int32_t)smp.mguard_k();
    const uint8_t active[2] = { 1, 0 };
    std::vector<int32_t> cids((size_t)(2 * k), -1);
    std::vector<float>   cvals((size_t)(2 * k), -INFINITY);
    CHECK_EQ(smp.probe_raw_topk(&ctx, b_logits, 2, active, k, cids.data(), cvals.data()), RAD_OK);
    CHECK_EQ(cids[0], 0);
    CHECK_EQ(cids[1], 16);

    MultilingualGuardState st0;
    std::vector<int32_t> pairs;
    std::vector<float>   vals;
    CHECK(g.compute_sparse_biases(mcfg, st0, /*k_act=*/0, /*g=*/1.0f,
                                  cids.data(), cvals.data(), k, /*row=*/0,
                                  0, SyntheticFixture::V, &pairs, &vals) >= 1);
    CHECK_EQ(smp.apply_mguard_logit_bias(&ctx, b_logits, 2, pairs.data(), vals.data(),
                                         (int64_t)vals.size()),
             RAD_OK);

    CHECK_EQ(smp.run(&ctx, b_logits, b_tok), RAD_OK);
    CHECK_EQ(rad_stream_sync(ctx.stream()), RAD_OK);

    const int32_t* toks = static_cast<const int32_t*>(ctx.buf_ptr(b_tok));
    CHECK(toks != nullptr);
    CHECK_EQ(toks[0], 16); /* Row 0 flipped cleanly from Hanzi 0 -> Korean 16! */
    CHECK_EQ(toks[1], 0);  /* Row 1 untouched (inactive -> kept 0)! */

    ctx.shutdown();
}

TEST(vocab_parallel_two_rank_probe_raw_topk_and_cross_shard_margin_flip) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig mcfg = g.header_config();

    Registry reg;
    if (reg.load_plugin(home() + "/kernels/libref.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    /* Rank 0 owns [0, 32) (Hanzi 0..15, Korean 16..31).
     * Rank 1 owns [32, 64) (Japanese 32..47, Russian 48..55, Neutral 56..63).
     * Row 0 is active Japanese (group 1): leaking Hanzi 0 (on Rank 0, logit 10.0) competes with
     * true-native Japanese 32 (on Rank 1, logit 8.5 -> cross-shard gap = 1.5 <= 2.5!).
     * Row 1 is inactive (identical logits -> must stay at 0!). */
    struct RankHarness {
        Program prog;
        Sampler smp;
        Ctx     ctx;
        rad_buf b_logits = 0;
        rad_buf b_tok    = 0;
        int     st       = RAD_OK;
        int32_t tok0     = -1;
        int32_t tok1     = -1;
    };
    RankHarness rh[2];

    /* Declare concurrently so ref_collective_init rendezvous across both ranks succeeds. */
    std::thread decl_th[2];
    for (int r = 0; r < 2; ++r) {
        decl_th[r] = std::thread([&, r] {
            RadModelMeta meta{};
            meta.arch_id = "mguard_vp_test";
            meta.name    = "mguard_vp_test";
            meta.n_vocab = SyntheticFixture::V;
            meta.n_embd  = SyntheticFixture::D;
            RadBuildCtx bc{};
            bc.rank = r; bc.world_size = 2; bc.max_tok = 4; bc.max_seqs = 2; bc.max_ctx = 64;
            bc.scope = "";
            Builder b(reg, meta, bc);
            RadBufDecl ld{};
            ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = 32;
            ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
            rh[r].b_logits = rad_decl_buffer(&b, "logits", &ld);
            if (!rh[r].b_logits || rad_declare_logits(&b, rh[r].b_logits) < 0) {
                rh[r].st = RAD_E_STATE; return;
            }
            RadBufDecl td{};
            td.dtype = RAD_I32; td.rank = 2; td.shape[0] = 2; td.shape[1] = 1;
            td.kind = RAD_BUF_PERSIST; td.domain = RAD_DOMAIN_DEVICE;
            rh[r].b_tok = rad_decl_buffer(&b, "tokens", &td);
            SamplerConfig sc{};
            sc.n_vocab = SyntheticFixture::V;
            sc.n_vocab_local = 32;
            sc.vocab_off = r * 32;
            sc.rank = r;
            sc.world_size = 2;
            sc.max_seqs = 2;
            sc.max_tok = 4;
            sc.max_hist = 64;
            sc.max_candidates = 16;
            sc.multilingual_guard = true;
            sc.multilingual_guard_top_k = 16;
            rh[r].st = rh[r].smp.declare(&b, sc);
            if (rh[r].st < 0) return;
            rh[r].st = b.finish();
            if (rh[r].st < 0) return;
            rh[r].prog = std::move(b.program());
        });
    }
    for (int r = 0; r < 2; ++r) decl_th[r].join();
    REQUIRE_EQ(rh[0].st, RAD_OK);
    REQUIRE_EQ(rh[1].st, RAD_OK);
    CHECK(rh[0].smp.has_mguard_probe());
    CHECK(rh[1].smp.has_mguard_probe());

    for (int r = 0; r < 2; ++r) {
        CtxDesc cd{};
        cd.program = &rh[r].prog;
        cd.rank = r;
        cd.world_size = 2;
        cd.record_passes = false;
        REQUIRE_EQ(rh[r].ctx.init(cd), RAD_OK);
        for (size_t i = 1; i < rh[r].prog.ops.size(); ++i)
            REQUIRE_EQ(rh[r].ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);

        Request q0, q1;
        q0.id = 1; q0.sp.temp = 0.0f;
        q1.id = 2; q1.sp.temp = 0.0f;
        std::string err;
        REQUIRE_EQ(rh[r].smp.begin_request(q0.id, q0.sp, &err), RAD_OK);
        REQUIRE_EQ(rh[r].smp.begin_request(q1.id, q1.sp, &err), RAD_OK);
        std::vector<Request*> reqs = { &q0, &q1 };
        REQUIRE_EQ(rh[r].smp.build_step(reqs, 1), RAD_OK);

        float* lp = static_cast<float*>(rh[r].ctx.buf_ptr(rh[r].b_logits));
        for (int i = 0; i < 2 * 32; ++i) lp[i] = -10.0f;
        if (r == 0) {
            lp[0]      = 10.0f; /* row 0: Hanzi 0 (leak) */
            lp[32 + 0] = 10.0f; /* row 1: Hanzi 0 (inactive) */
        } else {
            lp[0]      = 8.5f;  /* row 0: global 32 (Japanese native rank-2!) */
            lp[32 + 0] = 8.5f;  /* row 1: global 32 (inactive) */
        }
    }

    std::thread run_th[2];
    for (int r = 0; r < 2; ++r) {
        run_th[r] = std::thread([&, r] {
            const uint8_t active[2] = { 1, 0 };
            const int32_t k = (int32_t)rh[r].smp.mguard_k();
            std::vector<int32_t> cids((size_t)(2 * k), -1);
            std::vector<float>   cvals((size_t)(2 * k), -INFINITY);
            int st = rh[r].smp.probe_raw_topk(&rh[r].ctx, rh[r].b_logits, 2, active, k,
                                              cids.data(), cvals.data());
            if (st < 0) { rh[r].st = st; return; }

            MultilingualGuardState mst;
            std::vector<int32_t> pairs;
            std::vector<float>   vals;
            const int64_t voff = (int64_t)r * 32;
            g.compute_sparse_biases(mcfg, mst, /*k_act=*/1 /*ja*/, /*g=*/1.0f,
                                    cids.data(), cvals.data(), k, /*row=*/0,
                                    voff, voff + 32, &pairs, &vals);
            if (!vals.empty()) {
                st = rh[r].smp.apply_mguard_logit_bias(&rh[r].ctx, rh[r].b_logits, 2,
                                                       pairs.data(), vals.data(),
                                                       (int64_t)vals.size());
                if (st < 0) { rh[r].st = st; return; }
            }
            st = rh[r].smp.run(&rh[r].ctx, rh[r].b_logits, rh[r].b_tok);
            if (st < 0) { rh[r].st = st; return; }
            st = rad_stream_sync(rh[r].ctx.stream());
            rh[r].st = st;
            if (st >= 0) {
                const int32_t* t = static_cast<const int32_t*>(rh[r].ctx.buf_ptr(rh[r].b_tok));
                rh[r].tok0 = t[0];
                rh[r].tok1 = t[1];
            }
        });
    }
    for (int r = 0; r < 2; ++r) run_th[r].join();
    CHECK_EQ(rh[0].st, RAD_OK);
    CHECK_EQ(rh[1].st, RAD_OK);
    CHECK_EQ(rh[0].tok0, 32); /* Cross-shard flip: Hanzi 0 (Rank 0) -> Japanese 32 (Rank 1)! */
    CHECK_EQ(rh[1].tok0, 32);
    CHECK_EQ(rh[0].tok1, 0);  /* Inactive row 1 untouched on both ranks! */
    CHECK_EQ(rh[1].tok1, 0);

    for (int r = 0; r < 2; ++r) rh[r].ctx.shutdown();
}

TEST(tp_rendezvous_all_abort_and_active_paths_never_deadlock) {
    MguardTpRendezvous tp;
    constexpr size_t W = 4;

    /* 1. Active happy path: all 4 ranks arrive pre-sync, rank 0 syncs + publishes, all enter collective. */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> synced{0};
        std::atomic<int> entered{0};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                MguardTpRendezvous::Decision dec{};
                if (r == 0) {
                    int st = tp.wait_followers_before_sync();
                    if (st >= 0) synced.fetch_add(1, std::memory_order_relaxed);
                    dec = tp.publish_rank0(ep, st, st >= 0 ? 2 : 0);
                } else {
                    dec = tp.wait_follower(ep);
                }
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active == 0) { res[r] = RAD_OK; return; }
                entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(synced.load(), 1);
        CHECK_EQ(entered.load(), (int)W);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_OK);
    }

    /* 2. Follower aborts BEFORE rank 0 reaches pre-sync gate: rank 0 NEVER calls stream_sync. */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> synced{0};
        std::atomic<int> entered{0};
        std::atomic<bool> f1_aborted{false};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                if (r == 1) {
                    tp.abort(RAD_E_DEVICE);
                    f1_aborted.store(true, std::memory_order_release);
                    res[r] = RAD_E_DEVICE;
                    return;
                }
                if (r == 0) {
                    while (!f1_aborted.load(std::memory_order_acquire)) std::this_thread::yield();
                    int st = tp.wait_followers_before_sync();
                    if (st >= 0) synced.fetch_add(1, std::memory_order_relaxed);
                    auto dec = tp.publish_rank0(ep, st, st >= 0 ? 3 : 0);
                    res[r] = dec.aborted || dec.status < 0 ? dec.status : RAD_OK;
                    if (!dec.aborted && dec.status >= 0 && dec.n_active > 0)
                        entered.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                auto dec = tp.wait_follower(ep);
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(synced.load(), 0);
        CHECK_EQ(entered.load(), 0);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_E_DEVICE);
    }

    /* 3. Follower aborts AFTER rank 0 enters wait_followers_before_sync() (simulating late
     *    follower !mine or mid-run_step failure): rank 0 wakes and NEVER enters stream_sync! */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> synced{0};
        std::atomic<int> entered{0};
        std::atomic<bool> r0_waiting{false};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                if (r == 3) {
                    while (!r0_waiting.load(std::memory_order_acquire)) std::this_thread::yield();
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    tp.abort(RAD_E_NOMEM);
                    res[r] = RAD_E_NOMEM;
                    return;
                }
                MguardTpRendezvous::Decision dec{};
                if (r == 0) {
                    r0_waiting.store(true, std::memory_order_release);
                    int st = tp.wait_followers_before_sync();
                    if (st >= 0) synced.fetch_add(1, std::memory_order_relaxed);
                    dec = tp.publish_rank0(ep, st, st >= 0 ? 2 : 0);
                } else {
                    dec = tp.wait_follower(ep);
                }
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(synced.load(), 0);
        CHECK_EQ(entered.load(), 0);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_E_NOMEM);
    }

    /* 4. Rank 0 fails (abort before pre-sync OR stream_sync error after pre-sync):
     *    all followers wake cleanly with the error and 0 ranks enter collective. */
    for (int mode = 0; mode < 2; ++mode) {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> entered{0};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                if (r == 0) {
                    if (mode == 0) {
                        tp.abort(RAD_E_STATE);
                        res[r] = RAD_E_STATE;
                    } else {
                        int st = tp.wait_followers_before_sync();
                        CHECK_EQ(st, RAD_OK);
                        auto dec = tp.publish_rank0(ep, RAD_E_DEVICE, 0);
                        res[r] = dec.status;
                    }
                    return;
                }
                auto dec = tp.wait_follower(ep);
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(entered.load(), 0);
        const int want = (mode == 0) ? RAD_E_STATE : RAD_E_DEVICE;
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], want);
    }

    /* 5. Inactive fast path (n_active == 0): after pre-sync arrival, rank 0 publishes n_active=0
     *    and all ranks skip collective with RAD_OK. */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> entered{0};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                MguardTpRendezvous::Decision dec{};
                if (r == 0) {
                    int st = tp.wait_followers_before_sync();
                    dec = tp.publish_rank0(ep, st, 0);
                } else {
                    dec = tp.wait_follower(ep);
                }
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(entered.load(), 0);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_OK);
    }
}

TEST(extreme_subnormal_logit_scale_never_corrupts_top1_flips) {
    /* 1. All foreign penalties overflow to -Inf at logit_scale = 1e-38f -> 0 modifications, 0 flips. */
    {
        const auto bytes = SyntheticFixture::build_bytes();
        MultilingualGuard g;
        CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
        const MultilingualGuardConfig cfg = g.header_config();

        MultilingualGuardState st;
        const int32_t ids[4]  = { 0 /*Hanzi*/, 16 /*Korean*/, 56 /*Neutral*/, 1 };
        float         vals[4] = { 10.0f, 9.0f, 5.0f, 4.0f };
        const int32_t n_mod = g.apply_to_candidates(cfg, st, /*k_act=*/0, /*g=*/1.0f,
                                                    ids, vals, 4, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_mod, 0);
        CHECK_EQ(st.top1_flips, 0u);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(vals[1], 9.0f);

        std::vector<int32_t> pairs;
        std::vector<float>   bvals;
        const int32_t n_sp = g.compute_sparse_biases(cfg, st, /*k_act=*/0, /*g=*/1.0f,
                                                     ids, vals, 4, /*row=*/0,
                                                     0, SyntheticFixture::V,
                                                     &pairs, &bvals, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_sp, 0);
        CHECK(pairs.empty());
        CHECK(bvals.empty());
        CHECK_EQ(st.top1_flips, 0u);
    }

    /* 2. Mixed overflow + finite penalty: top-1 Hanzi (pen = -5.0f -> overflows to -Inf at
     *    logit_scale = 1e-38f) stays unmodified at 10.0f while runner-up foreign Russian token
     *    (pen = -1/128 -> finite -7.8125e35f) IS modified (n_mod == 1). Verifies top1_flips
     *    stays 0 (was spuriously incremented to 1 if -Inf leaked into `after`). */
    {
        auto bytes = SyntheticFixture::build_bytes();
        /* Patch class_lut[cls=3 (Russian), group=0 (Korean)] = -0.0078125f (-1/128, exact BF16). */
        const size_t lut_off = 64
            + (size_t)SyntheticFixture::K * (size_t)SyntheticFixture::D * 2
            + (size_t)SyntheticFixture::V;
        const size_t entry_off = lut_off + ((size_t)3 * (size_t)SyntheticFixture::K + 0) * 2;
        const uint16_t bf_small = f32_to_bf16_bits(-0.0078125f);
        bytes[entry_off + 0] = (uint8_t)(bf_small & 0xffu);
        bytes[entry_off + 1] = (uint8_t)((bf_small >> 8) & 0xffu);

        MultilingualGuard g;
        CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn_mixed"), RAD_OK);
        const MultilingualGuardConfig cfg = g.header_config();

        MultilingualGuardState st;
        const int32_t ids[3]  = { 0 /*Hanzi*/, 16 /*Korean*/, 48 /*Russian*/ };
        float         vals[3] = { 10.0f, 9.0f, 8.0f };
        const int32_t n_mod = g.apply_to_candidates(cfg, st, /*k_act=*/0, /*g=*/1.0f,
                                                    ids, vals, 3, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_mod, 1);
        CHECK_EQ(st.top1_flips, 0u);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(vals[1], 9.0f);
        CHECK(vals[2] < 8.0f && std::isfinite(vals[2]));

        MultilingualGuardState st_sp;
        const float raw_vals[3] = { 10.0f, 9.0f, 8.0f };
        std::vector<int32_t> pairs;
        std::vector<float>   bvals;
        const int32_t n_sp = g.compute_sparse_biases(cfg, st_sp, /*k_act=*/0, /*g=*/1.0f,
                                                     ids, raw_vals, 3, /*row=*/0,
                                                     0, SyntheticFixture::V,
                                                     &pairs, &bvals, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_sp, 1);
        CHECK_EQ(bvals.size(), 1u);
        CHECK_EQ(pairs.size(), 2u);
        CHECK_EQ(pairs[1], 48);
        CHECK(std::isfinite(bvals[0]) && bvals[0] < 0.0f);
        CHECK_EQ(st_sp.top1_flips, 0u);
    }
}

} /* namespace */
} /* namespace rad */

RAD_TEST_MAIN()
