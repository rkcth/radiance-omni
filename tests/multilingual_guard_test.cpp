/* multilingual_guard_test.cpp -- unit & integration tests for the HATS v3 Zero-KL Gated
 * Rank-2 Margin Multilingual Vocab Guard (`core/sample/multilingual_guard.{h,cpp}`). */

#include "rad_test.h"
#include "build/rad_build.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#include "sample/multilingual_guard.h"
#include "sample/sampler.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/stat.h>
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

__attribute__((noinline)) void* operator new(std::size_t n) {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) throw std::bad_alloc();
    return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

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
                                            float margin_hi = 3.5f, float ema_alpha = 0.50f) {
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
};

static bool file_exists(const char* p) {
    struct stat st{};
    return ::stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

/* ------------------------------------------------------------------ 1. Validation & Security */

TEST(binary_loader_rejects_corrupted_truncated_and_nan_artifacts) {
    const std::vector<uint8_t> good = SyntheticFixture::build_bytes();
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

    /* Bad magic */
    {
        auto b = good;
        b[0] = 'X';
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_magic", &why), (int)RAD_E_FORMAT);
        CHECK(!g.loaded());
    }
    /* Bad version */
    {
        auto b = SyntheticFixture::build_bytes(/*version=*/2);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_ver", &why), (int)RAD_E_FORMAT);
    }
    /* Non-zero flags */
    {
        auto b = SyntheticFixture::build_bytes(/*version=*/1, /*flags=*/1);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_flags", &why), (int)RAD_E_FORMAT);
    }
    /* Truncated header */
    {
        CHECK_EQ(g.load_memory(good.data(), 32, "trunc_hdr", &why), (int)RAD_E_FORMAT);
    }
    /* Truncated payload (-1 byte) */
    {
        CHECK_EQ(g.load_memory(good.data(), good.size() - 1, "trunc_pay", &why), (int)RAD_E_FORMAT);
    }
    /* Trailing garbage (+1 byte) */
    {
        auto b = good;
        b.push_back(0);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "extra_byte", &why), (int)RAD_E_FORMAT);
    }
    /* Invalid header floats (NaN, tau_on < tau_off, scale_width <= 0) */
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
    /* Non-existent file & directory rejected */
    CHECK_EQ(g.load("/nonexistent/path/qwen4_multilingual_guard_v1.bin", &why), (int)RAD_E_IO);
    CHECK_EQ(g.load("/tmp", &why), (int)RAD_E_INVAL);
}

/* ------------------------------------------------------------------ 2. Inactive & Non-Inversion */

TEST(inactive_negative_projection_and_guard1_guard2_produce_exact_zero_delta) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg{};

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

        /* Open ``` across two chunks: "`" + "``python\n" */
        st.observe_generated_text("Here is code:\n`");
        CHECK(!st.in_code_fence);
        st.observe_generated_text("``python\nx = 1\n");
        CHECK(st.in_code_fence);
        auto logits = base_logits;
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);

        /* Close fence -> guard resumes cleanly! */
        st.observe_generated_text("```\nDone.");
        CHECK(!st.in_code_fence);
        CHECK(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko) > 0);

        /* Open <tool_call> across split tokens -> auto-zeros! */
        st.observe_generated_text("<tool_");
        CHECK(!st.in_tool_call);
        st.observe_generated_text("call>{\"name\":\"f\"}");
        CHECK(st.in_tool_call);
        logits = base_logits;
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);

        /* Close </tool_call> -> resumes! */
        st.observe_generated_text("</tool_call>");
        CHECK(!st.in_tool_call);
        CHECK(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko) > 0);
    }
}

/* ------------------------------------------------------------------ 3. Rank-2 Margin Tie-Breaker */

TEST(rank2_true_native_margin_suppresses_leaks_and_preserves_intentional_translations) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg{};
    const float h_ko[8] = { 1.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0 }; /* saturates g = 1.0 for group 0 (ko) */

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
        CHECK_EQ(logits[16], 8.5f);  /* Korean untouched */
        CHECK_EQ(logits[56], 9.5f);  /* Neutral untouched */
        CHECK_EQ(st.top1_flips, (uint64_t)1);
    }

    /* (b) Intentional Hanzi translation: Hanzi top-1 (12.0), best Korean token at 7.0
     * (gap = 5.0 >= 3.5, P_native = 0.0067 < 0.05) -> MUST ABSTAIN (exact 0 delta)! */
    {
        MultilingualGuardState st;
        std::vector<float> logits(SyntheticFixture::V, -20.0f);
        logits[0]  = 12.0f; /* Intentional Hanzi */
        logits[16] = 7.0f;  /* Distant Korean */
        logits[56] = 11.5f; /* Neutral punct close to top-1 MUST NOT count as true-native! */
        const auto ref = logits;
        const int32_t mod = g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko);
        CHECK_EQ(mod, 0);
        CHECK(logits == ref);
        CHECK_EQ(st.steps_margin_abstained, (uint64_t)1);
    }

    /* (c) Intentional foreign token with ONLY neutral punctuation in top-K (zero true-native
     * tokens) -> MUST ABSTAIN (exact 0 delta)! */
    {
        MultilingualGuardState st;
        const int32_t ids[3]  = { 0, 56, 57 };
        float         vals[3] = { 10.0f, 9.8f, 9.5f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 3), 0);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(st.steps_margin_abstained, (uint64_t)1);
    }

    /* (d) Smooth taper in (margin_lo=2.5, margin_hi=3.5) when P_native < 0.05:
     * gap = 3.0 -> w_margin = 0.5, unless P_native >= 0.05; test with native_prob_min=0 to
     * verify exact linear taper, then test P_native >= 0.05 cluster activation! */
    {
        MultilingualGuardConfig taper_cfg = cfg;
        taper_cfg.native_prob_min = 0.0f;
        MultilingualGuardState st;
        const int32_t ids[2]  = { 0, 16 };
        float         vals[2] = { 10.0f, 7.0f }; /* gap = 3.0 -> w = 0.5 */
        CHECK_EQ(g.apply_to_candidates(taper_cfg, st, 0, 1.0f, ids, vals, 2), 1);
        CHECK_NEAR(vals[0], 10.0f - 0.5f * 4.8125f, 1e-4f);
        CHECK_EQ(vals[1], 7.0f);
    }
    {
        /* Cluster of 4 competitive Korean tokens at 10.0 - 3.6 = 6.4 -> gap=3.6 >= 3.5,
         * but combined P_native = 4*exp(-3.6)/(1 + 4*exp(-3.6)) ~= 0.098 >= 0.05 -> fires! */
        MultilingualGuardState st;
        const int32_t ids[5]  = { 0, 16, 17, 18, 19 };
        float         vals[5] = { 10.0f, 6.4f, 6.4f, 6.4f, 6.4f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 5), 1);
        CHECK_NEAR(vals[0], 10.0f - 4.8125f, 1e-4f);
    }

    /* (e) Prompt-script relaxation: prompt in Korean (3 tokens) quoting 1 Russian token relaxes
     * Russian class 3 while still suppressing unquoted Hanzi class 0! */
    {
        MultilingualGuardConfig pr_cfg = cfg;
        pr_cfg.enable_prompt_relax = true;
        MultilingualGuardState st;
        const int32_t prompt[4] = { 16, 17, 18, 48 }; /* 3x ko (cls 1), 1x ru (cls 3) */
        st.init_prompt_relax(g, prompt, 4);
        CHECK(!st.is_prompt_relaxed(1)); /* dominant ko not relaxed */
        CHECK(st.is_prompt_relaxed(3));  /* minority quoted ru relaxed */
        CHECK(!st.is_prompt_relaxed(0)); /* unquoted Hanzi NOT relaxed */

        const int32_t ids[3]  = { 16, 48, 0 };
        float         vals[3] = { 10.0f, 9.0f, 8.5f };
        CHECK_EQ(g.apply_to_candidates(pr_cfg, st, 0, 1.0f, ids, vals, 3), 1);
        CHECK_EQ(vals[0], 10.0f);                 /* Korean untouched */
        CHECK_EQ(vals[1], 9.0f);                  /* Prompt-quoted Russian relaxed! */
        CHECK_NEAR(vals[2], 8.5f - 4.8125f, 1e-4f); /* Unquoted Hanzi still damped! */
    }
}

/* ------------------------------------------------------------------ 4. Hysteresis & Zero-Alloc */

TEST(hysteresis_latch_switch_and_zero_hotpath_allocations) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg{}; /* tau_on=0.42, tau_off=0.22, width=0.25, ema=0.50 */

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
    CHECK_NEAR(gate, 1.0f, 1e-5f); /* (0.50 - 0.22)/0.25 = 1.12 -> clamped to 1.0 */

    /* Step 3: dip to 0.14 -> EMA = 0.5*0.50 + 0.5*0.14 = 0.32 >= tau_off (0.22) -> stays latched! */
    const float h3[8] = { 0.14f, 0, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h3, &k_act, &gate);
    CHECK_EQ(k_act, 0);
    CHECK_NEAR(gate, (0.32f - 0.22f) / 0.25f, 1e-4f);

    /* Step 4: drop below tau_off: 0.5*0.32 + 0.5*0.0 = 0.16 < 0.22 -> unlatches! */
    const float h4[8] = { 0.0f, 0, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h4, &k_act, &gate);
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
    for (int i = 0; i < 8; ++i) h_bf16[i] = f32_to_bf16_bits(h2[i]);

    {
        NoAllocScope guard_alloc;
        for (int it = 0; it < 32; ++it) {
            logits[0] = 10.0f;
            logits[16] = 9.0f;
            cvals[0] = 10.0f;
            cvals[1] = 9.0f;
            pairs.clear();
            vals.clear();
            st.observe_generated_text("hello");
            g.step_gate(cfg, st, h2, &k_act, &gate);
            g.step_gate_bf16(cfg, st, h_bf16, &k_act, &gate);
            g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h2);
            g.apply_to_candidates(cfg, st, 0, 1.0f, cids, cvals, 2);
            g.compute_sparse_biases(cfg, st, 0, 1.0f, cids, cvals, 2, 0, 0, 64, &pairs, &vals);
        }
        CHECK_EQ(guard_alloc.count(), (size_t)0);
    }
}

/* ------------------------------------------------------------------ 5. Real Qwen4 Artifact */

TEST(real_qwen4_multilingual_guard_v1_artifact_loads_and_executes_fast) {
    const char* path =
        "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/multilingual_guard/"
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

    /* Verify BF16 and F32 projections agree identically on a BF16-quantized vector aligned with
     * group 15 (ko), scaled so exact dot(A[15], h) ~= 0.85f. */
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
        const float v = g.a_proj()[15u * (size_t)g.d_model() + (size_t)d] * scale; /* group 15 = ko */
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

    /* Verify zero allocations + latency on real 29x2048 artifact (BF16 projection + gate). */
    MultilingualGuardConfig cfg{};
    MultilingualGuardState  st;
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

/* ------------------------------------------------------------------ 6. Builder & Sampler E2E */

TEST(builder_keep_logits_hidden_is_opt_in_and_extends_liveness_only_when_enabled) {
    Registry reg;
    if (reg.load_plugin(home() + "/kernels/libref.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    auto run_build = [&](bool keep_hidden) {
        RadModelMeta meta{};
        meta.arch_id = "mg_builder_test";
        meta.name    = "mg_builder_test";
        meta.n_vocab = SyntheticFixture::V;
        meta.n_embd  = SyntheticFixture::D;
        RadBuildCtx bc{};
        bc.rank = 0; bc.world_size = 1; bc.max_seqs = 2; bc.max_tok = 4; bc.max_ctx = 64;
        bc.scope = "";
        Builder b(reg, meta, bc);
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

        /* Declare sampler ops after op_lg so last_op > op_lg. */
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

    auto [prog_off, hout_off] = run_build(false);
    CHECK_EQ(prog_off.logits_hidden_buf, (rad_buf)RAD_NULL_HANDLE);
    const int32_t last_op_off = (int32_t)prog_off.ops.size() - 1;
    CHECK(prog_off.buffers[hout_off].last_use < last_op_off);

    auto [prog_on, hout_on] = run_build(true);
    CHECK_EQ(prog_on.logits_hidden_buf, hout_on);
    const int32_t last_op_on = (int32_t)prog_on.ops.size() - 1;
    CHECK_EQ(prog_on.buffers[hout_on].last_use, last_op_on);
}

TEST(sampler_probe_raw_topk_and_mguard_logit_bias_flip_leaking_hanzi_on_libref) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig mcfg{};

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
    sc.max_candidates = 32;
    sc.multilingual_guard = true;
    sc.multilingual_guard_top_k = 16;

    Sampler smp;
    CHECK_EQ(smp.declare(&b, sc), RAD_OK);
    CHECK_EQ(b.finish(), RAD_OK);
    CHECK(smp.has_mguard_probe());
    CHECK(smp.has_mguard_logit_bias());

    Program prog = std::move(b.program());
    Ctx ctx;
    CtxDesc cd{};
    cd.program = &prog;
    cd.record_passes = false;
    CHECK_EQ(ctx.init(cd), RAD_OK);
    for (size_t i = 1; i < prog.ops.size(); ++i)
        CHECK_EQ(ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);

    /* Build 2 greedy requests: row 0 = Korean with Hanzi leak; row 1 = inactive EN. */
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
    /* Row 0: Hanzi token 0 = 10.0 (leak), Korean token 16 = 8.5 (true native) */
    lp[0]  = 10.0f;
    lp[16] = 8.5f;
    /* Row 1: Hanzi token 0 = 10.0, Korean token 16 = 8.5 (inactive -> untouched!) */
    lp[SyntheticFixture::V + 0]  = 10.0f;
    lp[SyntheticFixture::V + 16] = 8.5f;

    const uint8_t active[2] = { 1, 0 };
    std::vector<int32_t> cids(2 * 16, -1);
    std::vector<float>   cvals(2 * 16, -INFINITY);
    CHECK_EQ(smp.probe_raw_topk(&ctx, b_logits, 2, active, 16, cids.data(), cvals.data()), RAD_OK);
    CHECK_EQ(cids[0], 0);
    CHECK_EQ(cids[1], 16);

    MultilingualGuardState st0;
    std::vector<int32_t> pairs;
    std::vector<float>   vals;
    CHECK(g.compute_sparse_biases(mcfg, st0, /*k_act=*/0, /*g=*/1.0f,
                                  cids.data(), cvals.data(), 16, /*row=*/0,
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

} /* namespace */
} /* namespace rad */

RAD_TEST_MAIN()
