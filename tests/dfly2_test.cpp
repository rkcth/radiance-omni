/* tests/dfly2_test.cpp -- Unit, parity, end-to-end differential, and qwen4exp plugin tests for
 * Q4DFly2DraftModel (DFly2-KV 4-layer zero-KV QSA-aligned block drafter,
 * shisuiki/Qwen4-35B-A3B-DFly2 [Apache-2.0], keptn42/radiance-ktq#144).
 *
 * Covers:
 *   1. Direct op unit & libref-vs-libavx parity tests:
 *        - attn_paged_lse (F32, BF16, I8, I4R KV caches; causal=0/1; ctx=0 -> -inf LSE)
 *        - dfly2_init_block (with & without MTP fusion; dedicated mask_embedding on slots 1..B-1)
 *        - dfly2_intra_merge (concatenated [K_ctx || K_d] softmax vs single-pass FP64 oracle;
 *          causal=0/1; contiguous & rank-3 strided gate; ctx_lse=-inf)
 *        - dfly2_block_gated_attn (causal slots 0..slot; rel_bias; sink; tanh gate; additive)
 *   2. End-to-end 4-layer Q4DFly2DraftModel differential test through real rad::Builder +
 *      rad::Ctx on BOTH libref and libavx, compared against an independent FP64/FP32 oracle
 *      implementing the exact equations of reference_model.py:
 *        - Trap #1 dense path (use_qsa=false) with poisoned atb->seqused = base + block and NaN
 *          in KV slots [base..base+block-1], proving batch->ctx_lens (= base) is used.
 *        - Multi-sequence S=2 dense & sparse QSA path (use_qsa=true) gathering per-layer
 *          qsa_sel/qsa_sequ at batch->anchor_rows with unselected KV pages poisoned with NaN.
 *        - Dedicated draft head (BF16 / I8) and fallback to target output.weight.
 *   3. qwen4exp_fp8 plugin probe() + declare() smoke & zero-regression tests (stock Qwen4, MTP,
 *      DFlash2, and DFly2-KV with & without dedicated draft head).
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_kv_i4r.h"
#include "build/rad_build.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#include "arch/rad_block_dfly2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

/* ------------------------------------------------------------------ deterministic PRNG & bf16 */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (float)(lo + (hi - lo) * u);
    }
};

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}
static inline float rd_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }

static inline uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}
static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float f = std::ldexp((float)mant, -24);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

static std::string find_plugin(const char* rel) {
    std::vector<std::string> cands;
    if (const char* home = std::getenv("RADIANCE_HOME"))
        cands.push_back(std::string(home) + "/" + rel);
    cands.push_back(std::string("radiance_home/") + rel);
    cands.push_back(std::string("../radiance_home/") + rel);
    cands.push_back(std::string("build/radiance_home/") + rel);
    for (const auto& p : cands) {
        std::ifstream f(p);
        if (f.good()) return p;
    }
    return {};
}

struct KPlugin {
    void*                dl = nullptr;
    int                  (*count)(void) = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;

    bool load(const char* name) {
        const std::string path = find_plugin(name);
        if (path.empty()) return false;
        dl = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dl) return false;
        count = (int (*)(void))dlsym(dl, "rad_kernel_count");
        at    = (const RadKernelInfo* (*)(int))dlsym(dl, "rad_kernel_at");
        return count && at;
    }
    const RadKernelInfo* find_op(const char* op) const {
        if (!count || !at) return nullptr;
        for (int i = 0; i < count(); ++i) {
            const RadKernelInfo* k = at(i);
            if (k && k->op && std::strcmp(k->op, op) == 0) return k;
        }
        return nullptr;
    }
    ~KPlugin() { if (dl) dlclose(dl); }
};

static RadTensor make_t(void* data, uint32_t dt, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t i = 0;
    for (int64_t d : shape) t.shape[i++] = d;
    int64_t st = 1;
    for (int64_t d = (int64_t)t.rank - 1; d >= 0; --d) {
        t.stride[d] = st;
        st *= t.shape[d];
    }
    return t;
}

static void fill_buf(uint32_t dt, void* dst, const std::vector<float>& src) {
    if (dt == RAD_F32) {
        std::memcpy(dst, src.data(), src.size() * sizeof(float));
    } else {
        auto* p = static_cast<uint16_t*>(dst);
        for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_bf16(src[i]);
    }
}

static std::vector<float> read_buf(uint32_t dt, const void* src, size_t n) {
    std::vector<float> out(n);
    if (dt == RAD_F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
    } else {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    }
    return out;
}

/* ================================================================== PART A: Direct Op Tests */

static void test_attn_paged_lse_impl(const KPlugin& ref, const KPlugin* avx,
                                     uint32_t qdt, uint32_t kvdt, int causal) {
    const RadKernelInfo* kref = ref.find_op("attn_paged_lse");
    REQUIRE(kref != nullptr);
    const RadKernelInfo* kavx = avx ? avx->find_op("attn_paged_lse") : nullptr;

    const int64_t S = 3, q_len = 4, n_head = 4, n_kv = 2, gqa = 2, hd = 32, bs = 4;
    const int64_t rows = S * q_len;
    const int64_t max_blk = 4;
    const int64_t n_blocks = 12;
    const float scale = 1.0f / std::sqrt((float)hd);

    Rng rng(1001 + qdt * 17 + kvdt * 31 + causal * 7);
    std::vector<float> q_f(rows * n_head * hd);
    for (float& v : q_f) v = rng.uniform(-0.8f, 0.8f);
    if (qdt == RAD_BF16) for (float& v : q_f) v = rd_bf16(v);

    /* Sequence 0: ctx=10; Sequence 1: ctx=6; Sequence 2: ctx=0 (tests -INF LSE!) */
    std::vector<int32_t> su = { 10, 6, 0 };
    std::vector<int32_t> bt = {
        2, 5, 7, 0,
        1, 9, 0, 0,
        0, 0, 0, 0,
    };

    /* Raw K/V in [n_blocks, n_kv, bs, 2*hd] */
    std::vector<float> kv_f(n_blocks * n_kv * bs * 2 * hd);
    for (float& v : kv_f) v = rng.uniform(-0.7f, 0.7f);
    if (kvdt == RAD_BF16) for (float& v : kv_f) v = rd_bf16(v);

    /* Pack KV according to kvdt and store exact dequantized K/V for the FP64 oracle. */
    std::vector<uint8_t> kv_bytes;
    RadTensor t_kv{};
    std::vector<float> kv_deq = kv_f;
    if (kvdt == RAD_F32 || kvdt == RAD_BF16) {
        const size_t el = kvdt == RAD_F32 ? 4 : 2;
        kv_bytes.resize(kv_f.size() * el);
        fill_buf(kvdt, kv_bytes.data(), kv_f);
        t_kv = make_t(kv_bytes.data(), kvdt, {n_blocks, n_kv, bs, 2 * hd});
    } else if (kvdt == RAD_I8) {
        const int64_t row_w = 2 * hd + 4;
        kv_bytes.resize((size_t)(n_blocks * n_kv * bs * row_w));
        for (int64_t r = 0; r < n_blocks * n_kv * bs; ++r) {
            uint8_t* dst = kv_bytes.data() + r * row_w;
            const float* src = kv_f.data() + r * 2 * hd;
            float* deq = kv_deq.data() + r * 2 * hd;
            for (int half = 0; half < 2; ++half) {
                float amax = 1e-6f;
                for (int64_t d = 0; d < hd; ++d)
                    amax = std::max(amax, std::fabs(src[half * hd + d]));
                const uint16_t sh = f32_to_f16(amax / 127.0f);
                const float sc = f16_to_f32(sh);
                std::memcpy(dst + 2 * hd + half * 2, &sh, 2);
                for (int64_t d = 0; d < hd; ++d) {
                    int qv = (int)std::lrint(src[half * hd + d] / sc);
                    qv = std::max(-127, std::min(127, qv));
                    ((int8_t*)dst)[half * hd + d] = (int8_t)qv;
                    deq[half * hd + d] = (float)qv * sc;
                }
            }
        }
        t_kv = make_t(kv_bytes.data(), RAD_I8, {n_blocks, n_kv, bs, row_w});
    } else {
        REQUIRE(kvdt == RAD_I4R);
        const int64_t row_w = rad_kv_i4r_row_bytes(hd);
        kv_bytes.resize((size_t)(n_blocks * n_kv * bs * row_w));
        for (int64_t r = 0; r < n_blocks * n_kv * bs; ++r) {
            uint8_t* dst = kv_bytes.data() + r * row_w;
            const float* src = kv_f.data() + r * 2 * hd;
            float* deq = kv_deq.data() + r * 2 * hd;
            rad_kvr_put(dst, (int)hd, 4, 0, src);
            rad_kvr_put(dst, (int)hd, 4, 1, src + hd);
            rad_kvr_get(dst, (int)hd, 4, 0, deq);
            rad_kvr_get(dst, (int)hd, 4, 1, deq + hd);
        }
        t_kv = make_t(kv_bytes.data(), RAD_I4R, {n_blocks, n_kv, bs, row_w});
    }

    /* Independent FP64 oracle */
    std::vector<double> o_gold(rows * n_head * hd, 0.0);
    std::vector<double> lse_gold(rows * n_head, -std::numeric_limits<double>::infinity());
    for (int64_t s = 0; s < S; ++s) {
        const int64_t ctx = su[s];
        for (int64_t qi = 0; qi < q_len; ++qi) {
            const int64_t r = s * q_len + qi;
            const int64_t pos = ctx - q_len + qi;
            const int64_t lim = causal ? std::min(ctx, pos + 1) : ctx;
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t kh = h / gqa;
                if (lim <= 0) {
                    lse_gold[r * n_head + h] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                std::vector<double> scores((size_t)lim);
                double mx = -std::numeric_limits<double>::infinity();
                for (int64_t j = 0; j < lim; ++j) {
                    const int64_t blk = bt[s * max_blk + j / bs];
                    const int64_t off = j % bs;
                    const float* kr = kv_deq.data() + (((blk * n_kv + kh) * bs + off) * 2 * hd);
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double)q_f[(r * n_head + h) * hd + d] * (double)kr[d];
                    scores[j] = dot * (double)scale;
                    mx = std::max(mx, scores[j]);
                }
                double sum = 0.0;
                std::vector<double> acc(hd, 0.0);
                for (int64_t j = 0; j < lim; ++j) {
                    const double w = std::exp(scores[j] - mx);
                    sum += w;
                    const int64_t blk = bt[s * max_blk + j / bs];
                    const int64_t off = j % bs;
                    const float* vr = kv_deq.data() + (((blk * n_kv + kh) * bs + off) * 2 * hd) + hd;
                    for (int64_t d = 0; d < hd; ++d) acc[d] += w * (double)vr[d];
                }
                lse_gold[r * n_head + h] = mx + std::log(sum);
                for (int64_t d = 0; d < hd; ++d)
                    o_gold[(r * n_head + h) * hd + d] = acc[d] / sum;
            }
        }
    }

    auto run_k = [&](const RadKernelInfo* k, std::vector<float>* o_out, std::vector<float>* lse_out) {
        const size_t qel = qdt == RAD_F32 ? 4 : 2;
        std::vector<uint8_t> q_b(q_f.size() * qel), o_b(q_f.size() * qel, 0);
        fill_buf(qdt, q_b.data(), q_f);
        lse_out->assign(rows * n_head, 0.0f);

        RadTensor ts[9]{};
        ts[0] = make_t(q_b.data(), qdt, {rows, n_head, hd});
        ts[1] = t_kv;
        ts[2] = make_t(bt.data(), RAD_I32, {S, max_blk});
        ts[3] = make_t(su.data(), RAD_I32, {S});
        ts[7] = make_t(o_b.data(), qdt, {rows, n_head, hd});
        ts[8] = make_t(lse_out->data(), RAD_F32, {rows, n_head});

        RadParam ps[] = {
            RAD_INT("q_len", q_len), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
            RAD_INT("block_size", bs), RAD_INT("causal", causal), RAD_INT("window", 0),
            RAD_INT("n_head", n_head), RAD_INT("max_seqs", S), RAD_INT("max_ctx", 64),
            RAD_STR("q_dtype", qdt == RAD_F32 ? "f32" : "bf16"),
            RAD_STR("kv_dtype", kvdt == RAD_F32 ? "f32" : kvdt == RAD_BF16 ? "bf16" :
                                kvdt == RAD_I8 ? "i8" : "i4r"),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 9; a.p = ps; a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));
        REQUIRE_EQ(k->launch(&a, nullptr), RAD_OK);
        *o_out = read_buf(qdt, o_b.data(), q_f.size());
    };

    std::vector<float> o_ref, lse_ref;
    run_k(kref, &o_ref, &lse_ref);
    const double otol = (qdt == RAD_BF16 || kvdt == RAD_BF16 || kvdt == RAD_I4R) ? 1.5e-2 : 2e-5;
    const double ltol = (qdt == RAD_BF16 || kvdt == RAD_BF16 || kvdt == RAD_I4R) ? 1.5e-2 : 2e-5;
    for (size_t i = 0; i < o_gold.size(); ++i)
        CHECK(std::fabs((double)o_ref[i] - o_gold[i]) <= otol);
    for (size_t i = 0; i < lse_gold.size(); ++i) {
        if (!std::isfinite(lse_gold[i])) CHECK(std::isinf(lse_ref[i]) && lse_ref[i] < 0.0f);
        else CHECK(std::fabs((double)lse_ref[i] - lse_gold[i]) <= ltol);
    }

    if (kavx) {
        std::vector<float> o_avx, lse_avx;
        run_k(kavx, &o_avx, &lse_avx);
        for (size_t i = 0; i < o_ref.size(); ++i)
            CHECK(std::fabs(o_avx[i] - o_ref[i]) <= otol);
        for (size_t i = 0; i < lse_ref.size(); ++i) {
            if (!std::isfinite(lse_ref[i])) CHECK(std::isinf(lse_avx[i]) && lse_avx[i] < 0.0f);
            else CHECK(std::fabs(lse_avx[i] - lse_ref[i]) <= ltol);
        }
    }
}

TEST(dfly2_op_attn_paged_lse) {
    KPlugin ref, avx;
    REQUIRE(ref.load("kernels/libref.so"));
    const bool has_avx = avx.load("kernels/libavx.so");
    for (int causal : {0, 1}) {
        test_attn_paged_lse_impl(ref, has_avx ? &avx : nullptr, RAD_F32,  RAD_F32,  causal);
        test_attn_paged_lse_impl(ref, has_avx ? &avx : nullptr, RAD_BF16, RAD_BF16, causal);
        test_attn_paged_lse_impl(ref, has_avx ? &avx : nullptr, RAD_BF16, RAD_I8,   causal);
        test_attn_paged_lse_impl(ref, has_avx ? &avx : nullptr, RAD_BF16, RAD_I4R,  causal);
    }
}

TEST(dfly2_op_init_block) {
    KPlugin ref, avx;
    REQUIRE(ref.load("kernels/libref.so"));
    const bool has_avx = avx.load("kernels/libavx.so");
    const RadKernelInfo* kref = ref.find_op("dfly2_init_block");
    const RadKernelInfo* kavx = has_avx ? avx.find_op("dfly2_init_block") : nullptr;
    REQUIRE(kref != nullptr);

    const int64_t S = 2, block = 8, n = 64;
    for (uint32_t dt : {RAD_F32, RAD_BF16}) {
        for (bool use_mtp : {false, true}) {
            Rng rng(2001 + dt * 13 + (use_mtp ? 1 : 0));
            std::vector<float> ae(S * n), de(S * n), gt(n), mk(n);
            for (float& v : ae) v = rng.uniform(-1.0f, 1.0f);
            for (float& v : de) v = rng.uniform(-1.0f, 1.0f);
            for (float& v : gt) v = rng.uniform(-0.5f, 0.5f);
            for (float& v : mk) v = rng.uniform(-1.0f, 1.0f);
            if (dt == RAD_BF16) {
                for (float& v : ae) v = rd_bf16(v);
                for (float& v : de) v = rd_bf16(v);
                for (float& v : gt) v = rd_bf16(v);
                for (float& v : mk) v = rd_bf16(v);
            }

            auto run = [&](const RadKernelInfo* k) {
                const size_t el = dt == RAD_F32 ? 4 : 2;
                std::vector<uint8_t> aeb(ae.size() * el), deb(de.size() * el),
                                     gtb(gt.size() * el), mkb(mk.size() * el),
                                     yb(S * block * n * el, 0);
                fill_buf(dt, aeb.data(), ae);
                fill_buf(dt, deb.data(), de);
                fill_buf(dt, gtb.data(), gt);
                fill_buf(dt, mkb.data(), mk);
                RadTensor ts[5]{};
                ts[0] = make_t(aeb.data(), dt, {S, n});
                if (use_mtp) {
                    ts[1] = make_t(deb.data(), dt, {S, n});
                    ts[2] = make_t(gtb.data(), dt, {n});
                }
                ts[3] = make_t(mkb.data(), dt, {n});
                ts[4] = make_t(yb.data(), dt, {S * block, n});
                RadParam ps[] = {
                    RAD_INT("M", S), RAD_INT("block", block), RAD_INT("n", n),
                    RAD_STR("dtype", dt == RAD_F32 ? "f32" : "bf16"),
                };
                RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 4;
                CHECK_EQ(k->launch(&a, nullptr), RAD_OK);
                return read_buf(dt, yb.data(), (size_t)(S * block * n));
            };

            const auto yref = run(kref);
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t slot = 0; slot < block; ++slot) {
                    for (int64_t c = 0; c < n; ++c) {
                        const float got = yref[(s * block + slot) * n + c];
                        float want = mk[c];
                        if (slot == 0) {
                            want = use_mtp ? (ae[s * n + c] + de[s * n + c] * gt[c]) : ae[s * n + c];
                            if (dt == RAD_BF16) want = rd_bf16(want);
                        }
                        CHECK(std::fabs(got - want) <= (dt == RAD_BF16 ? 1e-2f : 1e-6f));
                    }
                }
            }
            if (kavx) {
                const auto yavx = run(kavx);
                for (size_t i = 0; i < yref.size(); ++i)
                    CHECK(std::fabs(yavx[i] - yref[i]) <= 1e-6f);
            }
        }
    }
}

TEST(dfly2_op_intra_merge_concat_oracle) {
    KPlugin ref, avx;
    REQUIRE(ref.load("kernels/libref.so"));
    const bool has_avx = avx.load("kernels/libavx.so");
    const RadKernelInfo* k_lse_ref = ref.find_op("attn_paged_lse");
    const RadKernelInfo* k_mrg_ref = ref.find_op("dfly2_intra_merge");
    const RadKernelInfo* k_mrg_avx = has_avx ? avx.find_op("dfly2_intra_merge") : nullptr;
    REQUIRE(k_lse_ref != nullptr && k_mrg_ref != nullptr);

    const int64_t S = 2, block = 4, n_head = 4, n_kv = 2, gqa = 2, hd = 32, bs = 4;
    const int64_t rows = S * block;
    const float scale = 1.0f / std::sqrt((float)hd);

    for (uint32_t dt : {RAD_F32, RAD_BF16}) {
        for (int causal : {0, 1}) {
            for (int gate_mode : {0, 1, 2}) {  /* 0=none, 1=contiguous, 2=rank-3 strided qg */
                Rng rng(3001 + dt * 29 + causal * 11 + gate_mode * 5);
                std::vector<float> q_f(rows * n_head * hd), k_f(rows * n_kv * hd), v_f(rows * n_kv * hd);
                std::vector<float> qg_f(rows * n_head * 2 * hd), gate_f(rows * n_head * hd);
                for (float& x : q_f) x = rng.uniform(-0.7f, 0.7f);
                for (float& x : k_f) x = rng.uniform(-0.7f, 0.7f);
                for (float& x : v_f) x = rng.uniform(-0.7f, 0.7f);
                for (float& x : gate_f) x = rng.uniform(-1.5f, 1.5f);
                if (dt == RAD_BF16) {
                    for (float& x : q_f) x = rd_bf16(x);
                    for (float& x : k_f) x = rd_bf16(x);
                    for (float& x : v_f) x = rd_bf16(x);
                    for (float& x : gate_f) x = rd_bf16(x);
                }
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t h = 0; h < n_head; ++h)
                        for (int64_t d = 0; d < hd; ++d) {
                            qg_f[(r * n_head + h) * 2 * hd + d] = q_f[(r * n_head + h) * hd + d];
                            qg_f[(r * n_head + h) * 2 * hd + hd + d] = gate_f[(r * n_head + h) * hd + d];
                        }

                /* Seq 0: ctx = 6 (2 blocks); Seq 1: ctx = 0 (empty ctx, -inf LSE!) */
                const int64_t n_blocks = 4, max_blk = 2;
                std::vector<int32_t> su = { 6, 0 };
                std::vector<int32_t> bt = { 1, 3, 0, 0 };
                std::vector<float> kv_f(n_blocks * n_kv * bs * 2 * hd);
                for (float& x : kv_f) x = rng.uniform(-0.7f, 0.7f);
                if (dt == RAD_BF16) for (float& x : kv_f) x = rd_bf16(x);

                /* Step 1: attn_paged_lse for context part */
                const size_t el = dt == RAD_F32 ? 4 : 2;
                std::vector<uint8_t> qb(q_f.size() * el), kb(k_f.size() * el), vb(v_f.size() * el);
                std::vector<uint8_t> kvb(kv_f.size() * el), cob(q_f.size() * el, 0);
                std::vector<uint8_t> gb(gate_f.size() * el), qgb(qg_f.size() * el);
                fill_buf(dt, qb.data(), q_f);
                fill_buf(dt, kb.data(), k_f);
                fill_buf(dt, vb.data(), v_f);
                fill_buf(dt, kvb.data(), kv_f);
                fill_buf(dt, gb.data(), gate_f);
                fill_buf(dt, qgb.data(), qg_f);
                std::vector<float> ctx_lse(rows * n_head, 0.0f);
                {
                    RadTensor ts[9]{};
                    ts[0] = make_t(qb.data(), dt, {rows, n_head, hd});
                    ts[1] = make_t(kvb.data(), dt, {n_blocks, n_kv, bs, 2 * hd});
                    ts[2] = make_t(bt.data(), RAD_I32, {S, max_blk});
                    ts[3] = make_t(su.data(), RAD_I32, {S});
                    ts[7] = make_t(cob.data(), dt, {rows, n_head, hd});
                    ts[8] = make_t(ctx_lse.data(), RAD_F32, {rows, n_head});
                    RadParam ps[] = {
                        RAD_INT("q_len", block), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
                        RAD_INT("block_size", bs), RAD_INT("causal", 0), RAD_INT("window", 0),
                        RAD_INT("n_head", n_head), RAD_INT("max_seqs", S), RAD_INT("max_ctx", 32),
                        RAD_STR("q_dtype", dt == RAD_F32 ? "f32" : "bf16"),
                        RAD_STR("kv_dtype", dt == RAD_F32 ? "f32" : "bf16"),
                    };
                    RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 11;
                    REQUIRE_EQ(k_lse_ref->launch(&a, nullptr), RAD_OK);
                }

                /* Single-pass FP64 concatenated [K_ctx || K_d] softmax oracle */
                std::vector<double> gold(rows * n_head * hd, 0.0);
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t ctx = su[s];
                    for (int64_t slot = 0; slot < block; ++slot) {
                        const int64_t r = s * block + slot;
                        const int64_t jlim = causal ? (slot + 1) : block;
                        for (int64_t h = 0; h < n_head; ++h) {
                            const int64_t kh = h / gqa;
                            std::vector<double> sc((size_t)(ctx + jlim));
                            double mx = -std::numeric_limits<double>::infinity();
                            for (int64_t j = 0; j < ctx; ++j) {
                                const int64_t blk = bt[s * max_blk + j / bs];
                                const int64_t off = j % bs;
                                const float* kr = kv_f.data() + (((blk * n_kv + kh) * bs + off) * 2 * hd);
                                double dot = 0.0;
                                for (int64_t d = 0; d < hd; ++d)
                                    dot += (double)q_f[(r * n_head + h) * hd + d] * (double)kr[d];
                                sc[j] = dot * (double)scale;
                                mx = std::max(mx, sc[j]);
                            }
                            for (int64_t j = 0; j < jlim; ++j) {
                                const float* kr = k_f.data() + (((s * block + j) * n_kv + kh) * hd);
                                double dot = 0.0;
                                for (int64_t d = 0; d < hd; ++d)
                                    dot += (double)q_f[(r * n_head + h) * hd + d] * (double)kr[d];
                                sc[ctx + j] = dot * (double)scale;
                                mx = std::max(mx, sc[ctx + j]);
                            }
                            double denom = 0.0;
                            std::vector<double> acc(hd, 0.0);
                            for (int64_t j = 0; j < ctx; ++j) {
                                const double w = std::exp(sc[j] - mx);
                                denom += w;
                                const int64_t blk = bt[s * max_blk + j / bs];
                                const int64_t off = j % bs;
                                const float* vr = kv_f.data() + (((blk * n_kv + kh) * bs + off) * 2 * hd) + hd;
                                for (int64_t d = 0; d < hd; ++d) acc[d] += w * (double)vr[d];
                            }
                            for (int64_t j = 0; j < jlim; ++j) {
                                const double w = std::exp(sc[ctx + j] - mx);
                                denom += w;
                                const float* vr = v_f.data() + (((s * block + j) * n_kv + kh) * hd);
                                for (int64_t d = 0; d < hd; ++d) acc[d] += w * (double)vr[d];
                            }
                            for (int64_t d = 0; d < hd; ++d) {
                                double val = acc[d] / denom;
                                if (gate_mode != 0) {
                                    const double gv = (double)gate_f[(r * n_head + h) * hd + d];
                                    val *= 1.0 / (1.0 + std::exp(-gv));
                                }
                                gold[(r * n_head + h) * hd + d] = val;
                            }
                        }
                    }
                }

                auto run_merge = [&](const RadKernelInfo* k) {
                    std::vector<uint8_t> ob(q_f.size() * el, 0);
                    RadTensor ts[7]{};
                    ts[0] = make_t(qb.data(), dt, {rows, n_head * hd});
                    ts[1] = make_t(kb.data(), dt, {rows, n_kv * hd});
                    ts[2] = make_t(vb.data(), dt, {rows, n_kv * hd});
                    ts[3] = make_t(cob.data(), dt, {rows, n_head * hd});
                    ts[4] = make_t(ctx_lse.data(), RAD_F32, {rows, n_head});
                    if (gate_mode == 1) {
                        ts[5] = make_t(gb.data(), dt, {rows, n_head * hd});
                    } else if (gate_mode == 2) {
                        /* Rank-3 strided gate slice from [rows, n_head, 2*hd] at col offset hd. */
                        RadTensor gt{};
                        gt.data = qgb.data() + (size_t)hd * el;
                        gt.dtype = dt;
                        gt.rank = 3;
                        gt.shape[0] = rows; gt.shape[1] = n_head; gt.shape[2] = hd;
                        gt.stride[0] = n_head * 2 * hd; gt.stride[1] = 2 * hd; gt.stride[2] = 1;
                        ts[5] = gt;
                    }
                    ts[6] = make_t(ob.data(), dt, {rows, n_head * hd});
                    RadParam ps[] = {
                        RAD_INT("M", rows), RAD_INT("block", block), RAD_INT("n_head", n_head),
                        RAD_INT("n_head_kv", n_kv), RAD_INT("head_dim", hd),
                        RAD_INT("causal", causal), RAD_STR("dtype", dt == RAD_F32 ? "f32" : "bf16"),
                    };
                    RadArgs a{}; a.t = ts; a.n_t = 7; a.p = ps; a.n_p = 7;
                    CHECK_EQ(k->launch(&a, nullptr), RAD_OK);
                    return read_buf(dt, ob.data(), q_f.size());
                };

                const auto oref = run_merge(k_mrg_ref);
                const double tol = dt == RAD_BF16 ? 1.5e-2 : 2e-5;
                for (size_t i = 0; i < gold.size(); ++i)
                    CHECK(std::fabs((double)oref[i] - gold[i]) <= tol);
                if (k_mrg_avx) {
                    const auto oavx = run_merge(k_mrg_avx);
                    for (size_t i = 0; i < oref.size(); ++i)
                        CHECK(std::fabs(oavx[i] - oref[i]) <= (dt == RAD_BF16 ? 1e-2f : 1e-5f));
                }
            }
        }
    }
}

TEST(dfly2_op_block_gated_attn) {
    KPlugin ref, avx;
    REQUIRE(ref.load("kernels/libref.so"));
    const bool has_avx = avx.load("kernels/libavx.so");
    const RadKernelInfo* kref = ref.find_op("dfly2_block_gated_attn");
    const RadKernelInfo* kavx = has_avx ? avx.find_op("dfly2_block_gated_attn") : nullptr;
    REQUIRE(kref != nullptr);

    const int64_t S = 2, n_head = 4, n_kv = 2, gqa = 2, hd = 32, max_slots = 16;
    const float scale = 1.0f / std::sqrt((float)hd);

    for (uint32_t dt : {RAD_F32, RAD_BF16}) {
        for (int64_t slot : {1, 3, 7}) {
            Rng rng(4001 + dt * 19 + slot * 7);
            std::vector<float> q(S * n_head * hd), kb((slot + 1) * S * n_kv * hd),
                               vb((slot + 1) * S * n_kv * hd), co(S * n_head * hd),
                               gi(S * n_head), rb(n_head * max_slots), sk(n_head),
                               gb(n_head * max_slots);
            for (float& v : q)  v = rng.uniform(-0.7f, 0.7f);
            for (float& v : kb) v = rng.uniform(-0.7f, 0.7f);
            for (float& v : vb) v = rng.uniform(-0.7f, 0.7f);
            for (float& v : co) v = rng.uniform(-0.7f, 0.7f);
            for (float& v : gi) v = rng.uniform(-1.0f, 1.0f);
            for (float& v : rb) v = rng.uniform(-0.5f, 0.5f);
            for (float& v : sk) v = rng.uniform(-0.5f, 0.5f);
            for (float& v : gb) v = rng.uniform(-0.5f, 0.5f);
            if (dt == RAD_BF16) {
                for (float& v : q)  v = rd_bf16(v);
                for (float& v : kb) v = rd_bf16(v);
                for (float& v : vb) v = rd_bf16(v);
                for (float& v : co) v = rd_bf16(v);
                for (float& v : gi) v = rd_bf16(v);
            }

            /* FP64 oracle */
            std::vector<double> gold(S * n_head * hd, 0.0);
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t h = 0; h < n_head; ++h) {
                    const int64_t kh = h / gqa;
                    std::vector<double> lg((size_t)(slot + 2));
                    double mx = (double)sk[h];
                    for (int64_t j = 0; j <= slot; ++j) {
                        double dot = 0.0;
                        for (int64_t d = 0; d < hd; ++d)
                            dot += (double)q[(s * n_head + h) * hd + d] *
                                   (double)kb[((j * S + s) * n_kv + kh) * hd + d];
                        lg[j] = dot * (double)scale + (double)rb[h * max_slots + (slot - j)];
                        mx = std::max(mx, lg[j]);
                    }
                    lg[slot + 1] = (double)sk[h];
                    double denom = std::exp(lg[slot + 1] - mx);
                    std::vector<double> rd(hd, 0.0);
                    for (int64_t j = 0; j <= slot; ++j) {
                        const double w = std::exp(lg[j] - mx);
                        denom += w;
                        for (int64_t d = 0; d < hd; ++d)
                            rd[d] += w * (double)vb[((j * S + s) * n_kv + kh) * hd + d];
                    }
                    const double gate = std::tanh((double)gi[s * n_head + h] +
                                                  (double)gb[h * max_slots + slot]);
                    for (int64_t d = 0; d < hd; ++d)
                        gold[(s * n_head + h) * hd + d] =
                            (double)co[(s * n_head + h) * hd + d] + (rd[d] / denom) * gate;
                }
            }

            auto run = [&](const RadKernelInfo* k) {
                const size_t el = dt == RAD_F32 ? 4 : 2;
                std::vector<uint8_t> qb(q.size() * el), kbb(kb.size() * el), vbb(vb.size() * el),
                                     cob(co.size() * el), gib(gi.size() * el), ob(q.size() * el, 0);
                fill_buf(dt, qb.data(), q);
                fill_buf(dt, kbb.data(), kb);
                fill_buf(dt, vbb.data(), vb);
                fill_buf(dt, cob.data(), co);
                fill_buf(dt, gib.data(), gi);
                RadTensor ts[9]{};
                ts[0] = make_t(qb.data(), dt, {S, n_head * hd});
                ts[1] = make_t(kbb.data(), dt, {(slot + 1) * S, n_kv * hd});
                ts[2] = make_t(vbb.data(), dt, {(slot + 1) * S, n_kv * hd});
                ts[3] = make_t(cob.data(), dt, {S, n_head * hd});
                ts[4] = make_t(gib.data(), dt, {S, n_head});
                ts[5] = make_t(rb.data(), RAD_F32, {n_head, max_slots});
                ts[6] = make_t(sk.data(), RAD_F32, {n_head});
                ts[7] = make_t(gb.data(), RAD_F32, {n_head, max_slots});
                ts[8] = make_t(ob.data(), dt, {S, n_head * hd});
                RadParam ps[] = {
                    RAD_INT("M", S), RAD_INT("slot", slot), RAD_INT("max_slots", max_slots),
                    RAD_INT("n_head", n_head), RAD_INT("n_head_kv", n_kv), RAD_INT("head_dim", hd),
                    RAD_STR("dtype", dt == RAD_F32 ? "f32" : "bf16"),
                };
                RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 7;
                CHECK_EQ(k->launch(&a, nullptr), RAD_OK);
                return read_buf(dt, ob.data(), q.size());
            };

            const auto oref = run(kref);
            const double tol = dt == RAD_BF16 ? 1.5e-2 : 2e-5;
            for (size_t i = 0; i < gold.size(); ++i)
                CHECK(std::fabs((double)oref[i] - gold[i]) <= tol);
            if (kavx) {
                const auto oavx = run(kavx);
                for (size_t i = 0; i < oref.size(); ++i)
                    CHECK(std::fabs(oavx[i] - oref[i]) <= (dt == RAD_BF16 ? 1e-2f : 1e-5f));
            }
        }
    }
}

/* ================================================================== PART B: Full Q4DFly2DraftModel
 * Independent reference_model.py oracle + real rad::Builder + rad::Ctx end-to-end execution */

struct SynthDFly2Weights {
    int64_t n_layer = 4;
    int64_t H = 64, n_ff = 128, n_head = 4, n_kv = 2, hd = 32, rot = 8, vocab = 128;
    int64_t hc_inter = 64, max_slots = 16;
    float   eps = 1e-6f, theta = 10000000.0f, wadd = 1.0f;

    std::vector<float> tok_embd, lm_head, mask_emb, out_norm;
    std::vector<float> mtp_enorm, mtp_hnorm, mtp_gate, mtp_eh;
    struct LayerW {
        std::vector<float> anorm, fnorm, qn, kn, qg, k, v, o, gu, dn;
    };
    std::vector<LayerW> layers;
    std::vector<float> hc_hnorm, hc_enorm, hc_gu, hc_dn;
    std::vector<float> hc_qn, hc_kn, hc_qin, hc_kblk, hc_vblk, hc_o, hc_bgate;
    std::vector<float> hc_sink, hc_rbias, hc_gbias;

    void init(uint64_t seed) {
        Rng rng(seed);
        auto fill = [&](std::vector<float>& v, size_t n, float sc) {
            v.resize(n);
            for (float& x : v) x = rng.uniform(-sc, sc);
        };
        const int64_t qd = n_head * hd, kvd = n_kv * hd;
        fill(tok_embd, (size_t)(vocab * H), 0.4f);
        fill(lm_head,  (size_t)(vocab * H), 0.4f);
        fill(mask_emb, (size_t)H, 0.3f);
        fill(out_norm, (size_t)H, 0.2f);
        fill(mtp_enorm, (size_t)H, 0.2f);
        fill(mtp_hnorm, (size_t)H, 0.2f);
        fill(mtp_gate,  (size_t)H, 0.3f);
        fill(mtp_eh,    (size_t)(H * 2 * H), 0.15f);
        layers.resize((size_t)n_layer);
        for (int64_t i = 0; i < n_layer; ++i) {
            auto& L = layers[(size_t)i];
            fill(L.anorm, (size_t)H, 0.2f);
            fill(L.fnorm, (size_t)H, 0.2f);
            fill(L.qn,    (size_t)hd, 0.2f);
            fill(L.kn,    (size_t)hd, 0.2f);
            fill(L.qg,    (size_t)(2 * qd * H), 0.15f);
            fill(L.k,     (size_t)(kvd * H), 0.15f);
            fill(L.v,     (size_t)(kvd * H), 0.15f);
            fill(L.o,     (size_t)(H * qd), 0.15f);
            fill(L.gu,    (size_t)(2 * n_ff * H), 0.15f);
            fill(L.dn,    (size_t)(H * n_ff), 0.15f);
        }
        fill(hc_hnorm, (size_t)H, 0.2f);
        fill(hc_enorm, (size_t)H, 0.2f);
        fill(hc_gu,    (size_t)(2 * hc_inter * 2 * H), 0.12f);
        fill(hc_dn,    (size_t)(H * hc_inter), 0.15f);
        fill(hc_qn,    (size_t)hd, 0.2f);
        fill(hc_kn,    (size_t)hd, 0.2f);
        fill(hc_qin,   (size_t)(qd * 2 * H), 0.12f);
        fill(hc_kblk,  (size_t)(kvd * 2 * H), 0.12f);
        fill(hc_vblk,  (size_t)(kvd * 2 * H), 0.12f);
        fill(hc_o,     (size_t)(H * qd), 0.15f);
        fill(hc_bgate, (size_t)(n_head * 2 * H), 0.12f);
        fill(hc_sink,  (size_t)n_head, 0.3f);
        fill(hc_rbias, (size_t)(n_head * max_slots), 0.3f);
        fill(hc_gbias, (size_t)(n_head * max_slots), 0.3f);
    }
};

/* Independent FP64 implementation of reference_model.py (Q4DFly2DraftModel) */
struct RefOut {
    std::vector<int32_t> tokens; /* [S, block - 1] */
    std::vector<double>  logits; /* [S, block - 1, vocab] */
};

static RefOut run_reference_model_py_oracle(
    const SynthDFly2Weights& W, int64_t S, int64_t block, int64_t bs,
    const std::vector<int32_t>& anchor_tok,
    const std::vector<int32_t>& positions,      /* [S * block] */
    const std::vector<float>&   prev_h,         /* [S * H] */
    const std::vector<std::vector<float>>& kv_pool, /* [n_layer][n_blocks * n_kv * bs * 2 * hd] */
    const std::vector<std::vector<int32_t>>& bt_per_layer, /* [n_layer][S * pitch] */
    int64_t bt_pitch,
    const std::vector<std::vector<int32_t>>& su_per_layer, /* [n_layer][S] */
    bool bf16_mode = false, bool bf16_logits = false)
{
    const int64_t H = W.H, n_head = W.n_head, n_kv = W.n_kv, gqa = n_head / n_kv, hd = W.hd;
    const int64_t qd = n_head * hd, kvd = n_kv * hd;
    const double scale = 1.0 / std::sqrt((double)hd);

    auto qdt = [&](double v) -> double {
        return bf16_mode ? (double)rd_bf16((float)v) : v;
    };
    auto qvec = [&](std::vector<double>& v) {
        if (!bf16_mode) return;
        for (double& e : v) e = (double)rd_bf16((float)e);
    };

    auto rmsnorm = [&](const std::vector<double>& x, int64_t M, int64_t D,
                       const std::vector<float>& w) {
        std::vector<double> y((size_t)(M * D));
        for (int64_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (int64_t d = 0; d < D; ++d) ss += x[m * D + d] * x[m * D + d];
            const double inv = 1.0 / std::sqrt(ss / (double)D + (double)W.eps);
            for (int64_t d = 0; d < D; ++d)
                y[m * D + d] = qdt(x[m * D + d] * inv * ((double)W.wadd + (double)w[d]));
        }
        return y;
    };
    auto linear = [&](const std::vector<double>& x, int64_t M, int64_t K,
                      const std::vector<float>& w, int64_t N, bool round_out = true) {
        std::vector<double> y((size_t)(M * N), 0.0);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k)
                    acc += x[m * K + k] * (double)w[n * K + k];
                y[m * N + n] = round_out ? qdt(acc) : acc;
            }
        return y;
    };
    auto rope_neox = [&](std::vector<double>& x, int64_t M, int64_t nh, const int32_t* pos) {
        const int64_t half = W.rot / 2;
        for (int64_t m = 0; m < M; ++m) {
            const double p = (double)pos[m];
            for (int64_t h = 0; h < nh; ++h) {
                double* row = x.data() + (m * nh + h) * hd;
                for (int64_t i = 0; i < half; ++i) {
                    const double inv = 1.0 / std::pow((double)W.theta, (double)(2 * i) / (double)W.rot);
                    const double ang = p * inv;
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double x0 = row[i], x1 = row[i + half];
                    row[i]        = qdt(x0 * c - x1 * s);
                    row[i + half] = qdt(x0 * s + x1 * c);
                }
            }
        }
    };
    auto embed = [&](const std::vector<int32_t>& ids) {
        std::vector<double> e((size_t)(ids.size() * H));
        for (size_t s = 0; s < ids.size(); ++s)
            for (int64_t c = 0; c < H; ++c)
                e[s * H + c] = qdt((double)W.tok_embd[(size_t)ids[s] * H + c]);
        return e;
    };

    /* 1. Anchor embed + Q4MTPFusion + mask_embedding */
    const auto anchor_e = embed(anchor_tok);
    std::vector<double> prev_hd(prev_h.begin(), prev_h.end());
    const auto en = rmsnorm(anchor_e, S, H, W.mtp_enorm);
    const auto hn = rmsnorm(prev_hd,  S, H, W.mtp_hnorm);
    std::vector<double> cat((size_t)(S * 2 * H));
    for (int64_t s = 0; s < S; ++s) {
        for (int64_t c = 0; c < H; ++c) {
            cat[s * 2 * H + c]     = en[s * H + c];
            cat[s * 2 * H + H + c] = hn[s * H + c];
        }
    }
    const auto delta = linear(cat, S, 2 * H, W.mtp_eh, H);
    const int64_t T = S * block;
    std::vector<double> x((size_t)(T * H));
    for (int64_t s = 0; s < S; ++s) {
        for (int64_t c = 0; c < H; ++c)
            x[(s * block) * H + c] = qdt(anchor_e[s * H + c] + delta[s * H + c] * (double)W.mtp_gate[c]);
        for (int64_t slot = 1; slot < block; ++slot)
            for (int64_t c = 0; c < H; ++c)
                x[(s * block + slot) * H + c] = qdt((double)W.mask_emb[c]);
    }

    /* 2. Four Parallel Backbone Layers (Q4QSASharedAttention + Q4SwiGLUMLP) */
    for (int64_t li = 0; li < W.n_layer; ++li) {
        const auto& L = W.layers[(size_t)li];
        const auto nx = rmsnorm(x, T, H, L.anorm);
        const auto qg = linear(nx, T, H, L.qg, 2 * qd);
        std::vector<double> q((size_t)(T * qd)), gate((size_t)(T * qd));
        for (int64_t r = 0; r < T; ++r)
            for (int64_t h = 0; h < n_head; ++h)
                for (int64_t d = 0; d < hd; ++d) {
                    q[(r * n_head + h) * hd + d]    = qg[(r * n_head + h) * 2 * hd + d];
                    gate[(r * n_head + h) * hd + d] = qg[(r * n_head + h) * 2 * hd + hd + d];
                }
        auto k = linear(nx, T, H, L.k, kvd);
        auto v = linear(nx, T, H, L.v, kvd);
        q = rmsnorm(q, T * n_head, hd, L.qn);
        k = rmsnorm(k, T * n_kv,   hd, L.kn);
        rope_neox(q, T, n_head, positions.data());
        rope_neox(k, T, n_kv,   positions.data());

        /* Concatenated [K_ctx || K_d] softmax + sigmoid gate */
        std::vector<double> attn((size_t)(T * qd), 0.0);
        for (int64_t s = 0; s < S; ++s) {
            const int64_t ctx = su_per_layer[(size_t)li][s];
            for (int64_t slot = 0; slot < block; ++slot) {
                const int64_t r = s * block + slot;
                for (int64_t h = 0; h < n_head; ++h) {
                    const int64_t kh = h / gqa;
                    std::vector<double> sc((size_t)(ctx + block));
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int64_t j = 0; j < ctx; ++j) {
                        const int64_t blk = bt_per_layer[(size_t)li][s * bt_pitch + j / bs];
                        const int64_t off = j % bs;
                        const float* kr = kv_pool[(size_t)li].data() + (((blk * n_kv + kh) * bs + off) * 2 * hd);
                        double dot = 0.0;
                        for (int64_t d = 0; d < hd; ++d)
                            dot += q[(r * n_head + h) * hd + d] * (double)kr[d];
                        sc[j] = dot * scale;
                        mx = std::max(mx, sc[j]);
                    }
                    for (int64_t j = 0; j < block; ++j) {
                        double dot = 0.0;
                        for (int64_t d = 0; d < hd; ++d)
                            dot += q[(r * n_head + h) * hd + d] * k[((s * block + j) * n_kv + kh) * hd + d];
                        sc[ctx + j] = dot * scale;
                        mx = std::max(mx, sc[ctx + j]);
                    }
                    double denom = 0.0;
                    std::vector<double> acc(hd, 0.0);
                    for (int64_t j = 0; j < ctx; ++j) {
                        const double w = std::exp(sc[j] - mx);
                        denom += w;
                        const int64_t blk = bt_per_layer[(size_t)li][s * bt_pitch + j / bs];
                        const int64_t off = j % bs;
                        const float* vr = kv_pool[(size_t)li].data() + (((blk * n_kv + kh) * bs + off) * 2 * hd) + hd;
                        for (int64_t d = 0; d < hd; ++d) acc[d] += w * (double)vr[d];
                    }
                    for (int64_t j = 0; j < block; ++j) {
                        const double w = std::exp(sc[ctx + j] - mx);
                        denom += w;
                        for (int64_t d = 0; d < hd; ++d)
                            acc[d] += w * v[((s * block + j) * n_kv + kh) * hd + d];
                    }
                    for (int64_t d = 0; d < hd; ++d) {
                        const double sig = qdt(1.0 / (1.0 + std::exp(-gate[(r * n_head + h) * hd + d])));
                        attn[(r * n_head + h) * hd + d] = qdt(qdt(acc[d] / denom) * sig);
                    }
                }
            }
        }
        const auto ao = linear(attn, T, qd, L.o, H);
        for (size_t i = 0; i < x.size(); ++i) x[i] = qdt(x[i] + ao[i]);

        const auto fx = rmsnorm(x, T, H, L.fnorm);
        const auto gu = linear(fx, T, H, L.gu, 2 * W.n_ff);
        std::vector<double> act((size_t)(T * W.n_ff));
        for (int64_t r = 0; r < T; ++r)
            for (int64_t c = 0; c < W.n_ff; ++c) {
                const double g = gu[r * 2 * W.n_ff + c];
                const double u = gu[r * 2 * W.n_ff + W.n_ff + c];
                act[r * W.n_ff + c] = qdt((g / (1.0 + std::exp(-g))) * u);
            }
        const auto mo = linear(act, T, W.n_ff, L.dn, H);
        for (size_t i = 0; i < x.size(); ++i) x[i] = qdt(x[i] + mo[i]);
    }

    const auto h_all = rmsnorm(x, T, H, W.out_norm);

    /* 3. Sequential HiddenStatesCorrection + AttentiveCorrection (slot 0 warm-up, slots 1..B-1) */
    const int64_t last_li = W.n_layer - 1;
    std::vector<std::vector<double>> blk_k((size_t)block), blk_v((size_t)block);
    auto make_cat = [&](int64_t slot, const std::vector<double>& e_prev) {
        std::vector<double> hs((size_t)(S * H));
        for (int64_t s = 0; s < S; ++s)
            for (int64_t c = 0; c < H; ++c)
                hs[s * H + c] = h_all[(s * block + slot) * H + c];
        const auto nh = rmsnorm(hs, S, H, W.hc_hnorm);
        const auto ne = rmsnorm(e_prev, S, H, W.hc_enorm);
        std::vector<double> c2((size_t)(S * 2 * H));
        for (int64_t s = 0; s < S; ++s)
            for (int64_t c = 0; c < H; ++c) {
                c2[s * 2 * H + c]     = nh[s * H + c];
                c2[s * 2 * H + H + c] = ne[s * H + c];
            }
        return c2;
    };
    auto slot_pos = [&](int64_t slot) {
        std::vector<int32_t> p((size_t)S);
        for (int64_t s = 0; s < S; ++s) p[s] = positions[s * block + slot];
        return p;
    };

    /* Slot 0 warm-up */
    {
        const auto c0 = make_cat(0, anchor_e);
        blk_k[0] = rmsnorm(linear(c0, S, 2 * H, W.hc_kblk, kvd), S * n_kv, hd, W.hc_kn);
        const auto p0 = slot_pos(0);
        rope_neox(blk_k[0], S, n_kv, p0.data());
        blk_v[0] = linear(c0, S, 2 * H, W.hc_vblk, kvd);
    }

    RefOut res;
    res.tokens.resize((size_t)(S * (block - 1)));
    res.logits.resize((size_t)(S * (block - 1) * W.vocab));
    std::vector<int32_t> prev_tok = anchor_tok;

    for (int64_t slot = 1; slot < block; ++slot) {
        const auto e_prev = (slot == 1) ? anchor_e : embed(prev_tok);
        const auto ck = make_cat(slot, e_prev);

        /* SwiGLU MLP delta */
        const auto gu = linear(ck, S, 2 * H, W.hc_gu, 2 * W.hc_inter);
        std::vector<double> act((size_t)(S * W.hc_inter));
        for (int64_t s = 0; s < S; ++s)
            for (int64_t c = 0; c < W.hc_inter; ++c) {
                const double g = gu[s * 2 * W.hc_inter + c];
                const double u = gu[s * 2 * W.hc_inter + W.hc_inter + c];
                act[s * W.hc_inter + c] = qdt((g / (1.0 + std::exp(-g))) * u);
            }
        auto delta_mlp = linear(act, S, W.hc_inter, W.hc_dn, H);

        /* AttentiveCorrection: L39 additive context read + block-gated causal intra-block */
        const auto pk = slot_pos(slot);
        auto qk = rmsnorm(linear(ck, S, 2 * H, W.hc_qin, qd), S * n_head, hd, W.hc_qn);
        rope_neox(qk, S, n_head, pk.data());

        blk_k[slot] = rmsnorm(linear(ck, S, 2 * H, W.hc_kblk, kvd), S * n_kv, hd, W.hc_kn);
        rope_neox(blk_k[slot], S, n_kv, pk.data());
        blk_v[slot] = linear(ck, S, 2 * H, W.hc_vblk, kvd);

        const auto graw = linear(ck, S, 2 * H, W.hc_bgate, n_head);
        std::vector<double> ao_in((size_t)(S * qd), 0.0);
        for (int64_t s = 0; s < S; ++s) {
            const int64_t ctx = su_per_layer[(size_t)last_li][s];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t kh = h / gqa;
                /* Context read (L39, causal=0) */
                std::vector<double> ctx_o(hd, 0.0);
                if (ctx > 0) {
                    std::vector<double> sc((size_t)ctx);
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int64_t j = 0; j < ctx; ++j) {
                        const int64_t blk = bt_per_layer[(size_t)last_li][s * bt_pitch + j / bs];
                        const int64_t off = j % bs;
                        const float* kr = kv_pool[(size_t)last_li].data() +
                                          (((blk * n_kv + kh) * bs + off) * 2 * hd);
                        double dot = 0.0;
                        for (int64_t d = 0; d < hd; ++d)
                            dot += qk[(s * n_head + h) * hd + d] * (double)kr[d];
                        sc[j] = dot * scale;
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0.0;
                    for (int64_t j = 0; j < ctx; ++j) {
                        const double w = std::exp(sc[j] - mx);
                        sum += w;
                        const int64_t blk = bt_per_layer[(size_t)last_li][s * bt_pitch + j / bs];
                        const int64_t off = j % bs;
                        const float* vr = kv_pool[(size_t)last_li].data() +
                                          (((blk * n_kv + kh) * bs + off) * 2 * hd) + hd;
                        for (int64_t d = 0; d < hd; ++d) ctx_o[d] += w * (double)vr[d];
                    }
                    for (int64_t d = 0; d < hd; ++d) ctx_o[d] = qdt(ctx_o[d] / sum);
                }
                /* Block-gated causal intra-block read (slots 0..slot + sink) */
                std::vector<double> lg((size_t)(slot + 2));
                double mx = (double)W.hc_sink[h];
                for (int64_t j = 0; j <= slot; ++j) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += qk[(s * n_head + h) * hd + d] *
                               blk_k[j][(s * n_kv + kh) * hd + d];
                    lg[j] = dot * scale + (double)W.hc_rbias[h * W.max_slots + (slot - j)];
                    mx = std::max(mx, lg[j]);
                }
                lg[slot + 1] = (double)W.hc_sink[h];
                double denom = std::exp(lg[slot + 1] - mx);
                std::vector<double> rd(hd, 0.0);
                for (int64_t j = 0; j <= slot; ++j) {
                    const double w = std::exp(lg[j] - mx);
                    denom += w;
                    for (int64_t d = 0; d < hd; ++d)
                        rd[d] += w * blk_v[j][(s * n_kv + kh) * hd + d];
                }
                const double gate = std::tanh(graw[s * n_head + h] +
                                              (double)W.hc_gbias[h * W.max_slots + slot]);
                for (int64_t d = 0; d < hd; ++d)
                    ao_in[(s * n_head + h) * hd + d] = qdt(ctx_o[d] + qdt((rd[d] / denom) * gate));
            }
        }
        const auto delta_attn = linear(ao_in, S, qd, W.hc_o, H);

        std::vector<double> hc_out((size_t)(S * H));
        for (int64_t s = 0; s < S; ++s)
            for (int64_t c = 0; c < H; ++c)
                hc_out[s * H + c] = qdt(h_all[(s * block + slot) * H + c] +
                                        qdt(delta_mlp[s * H + c] + delta_attn[s * H + c]));

        const auto lg = linear(hc_out, S, H, W.lm_head, W.vocab, bf16_logits);
        (void)qvec;
        for (int64_t s = 0; s < S; ++s) {
            int32_t best = 0;
            double bval = -std::numeric_limits<double>::infinity();
            for (int64_t v = 0; v < W.vocab; ++v) {
                const double lv = lg[s * W.vocab + v];
                res.logits[(s * (block - 1) + (slot - 1)) * W.vocab + v] = lv;
                if (lv > bval) { bval = lv; best = (int32_t)v; }
            }
            res.tokens[s * (block - 1) + (slot - 1)] = best;
            prev_tok[s] = best;
        }
    }
    return res;
}

static std::function<void(RadCtx*, const RadBatch*)> g_dfly2_step_fn;
static void dfly2_step_trampoline(RadCtx* c, const RadBatch* b) {
    if (g_dfly2_step_fn) g_dfly2_step_fn(c, b);
}

/* Runs full 4-layer DFly2::declare + DFly2::step via real rad::Builder + rad::Ctx! */
static void run_e2e_dfly2_case(const char* kernel_so, uint32_t act_dt, int64_t S,
                               bool use_qsa, bool use_dedicated_bf16_head,
                               const char* dump_json_path = nullptr,
                               int32_t rope_pos_offset = 0,
                               bool check_step_guards = false) {
    setenv("ROCR_VISIBLE_DEVICES", "99", 1);
    const std::string kpath = find_plugin(kernel_so);
    REQUIRE(!kpath.empty());

    rad::Registry reg;
    reg.set_no_device_code(true);
    REQUIRE_EQ(reg.load_plugin(kpath, 0), RAD_OK);
    REQUIRE_EQ(reg.check_complete(), RAD_OK);

    SynthDFly2Weights W;
    W.init(7777);
    const int64_t block = 4, bs = 4, max_ctx = 64, qsa_topk = 4;
    const int tgt_layers[4] = {1, 3, 5, 7};

    RadModelMeta meta{};
    meta.arch_id = "qwen4exp";
    meta.n_layers = 8;
    meta.n_embd = W.H;
    meta.n_head = W.n_head;
    meta.n_head_kv = W.n_kv;
    meta.head_dim = W.hd;
    meta.n_ff = W.n_ff;
    meta.n_vocab = W.vocab;
    meta.rms_eps = W.eps;
    meta.rope_theta = W.theta;

    RadBuildCtx bctx{};
    bctx.rank = 0;
    bctx.world_size = 1;
    bctx.max_tok = 32;
    bctx.max_seqs = (int)S;
    bctx.max_ctx = (int)max_ctx;
    bctx.max_spec = (int)(block - 1);
    bctx.kv_dtype = act_dt;

    rad::Builder builder(reg, meta, bctx);
    builder.set_sources([&](const std::string& name, const rad::Program&, rad::WeightSource* out) -> int {
        if (name == "dfly2.draft_head.weight" && use_dedicated_bf16_head) {
            out->enc = rad_enc_plain(RAD_BF16);
            out->rank = 2; out->shape[0] = W.vocab; out->shape[1] = W.H;
            return RAD_OK;
        }
        return RAD_E_NOTFOUND;
    });

    using namespace rad::arch;
    Names nm;
    Geom g{};
    g.world = 1; g.rank = 0; g.attn_world = 1; g.attn_rank = 0;
    g.n_layer = W.n_layer; g.n_embd = W.H;
    g.n_head = W.n_head; g.n_head_all = W.n_head;
    g.n_head_kv = W.n_kv; g.n_head_kv_all = W.n_kv;
    g.head_dim = W.hd; g.n_ff = W.n_ff; g.n_ff_all = W.n_ff;
    g.n_vocab = W.vocab; g.n_vocab_all = W.vocab;
    g.eps = W.eps; g.theta = W.theta; g.rope_scale = 1.0f;
    g.max_tok = bctx.max_tok; g.max_seqs = S; g.max_ctx = max_ctx; g.max_spec = block - 1;
    g.act_dtype = act_dt;
    g.dtype = (act_dt == RAD_F32) ? "f32" : "bf16";
    g.kv_dtype = g.dtype;
    g.w_bf16 = (act_dt == RAD_BF16);

    /* Declare target KV group & target tok/lm_head weights */
    RadKVGroupDecl kvd{};
    kvd.kind = RAD_KV_FULL;
    kvd.dtype = act_dt;
    kvd.n_head_kv = W.n_kv;
    kvd.head_dim = W.hd;
    const rad_kvgroup kv_full = builder.decl_kv_group("kv_full", &kvd);
    REQUIRE(kv_full != 0);
    for (int i = 0; i < 4; ++i) REQUIRE_EQ(builder.bind_layer_kv(tgt_layers[i], kv_full), RAD_OK);

    const rad_weight w_tok = decl_w(&builder, "token_embd.weight", act_dt, {W.vocab, W.H},
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
    const rad_weight w_lm  = decl_w(&builder, "output.weight", act_dt, {W.vocab, W.H},
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
    REQUIRE(w_tok && w_lm);

    DFly2::Config dc{};
    dc.block = block; dc.n_rot = W.rot; dc.max_block_slots = W.max_slots;
    dc.hc_inter = W.hc_inter; dc.kv_block = bs;
    dc.qsa_topk = use_qsa ? qsa_topk : 0;
    dc.wadd = W.wadd;
    dc.mtp_fusion = true; dc.hidden_correction = true;
    dc.attentive_corr = true; dc.block_gated = true;
    dc.n_target_layers = 4;
    for (int i = 0; i < 4; ++i) dc.target_kv_layers[i] = tgt_layers[i];

    /* Persistent trunk buffers feeding DFly2 */
    DFly2::Wire dw{};
    dw.trunk_h = decl_b(&builder, "trunk_h", act_dt, {bctx.max_tok, W.H}, RAD_BUF_PERSIST);
    if (use_qsa) {
        for (int i = 0; i < 4; ++i) {
            dw.qsa_sel[i]  = decl_b(&builder, nm.f("qsa_sel.%d", i), RAD_I32,
                                    {bctx.max_tok, qsa_topk + 1}, RAD_BUF_PERSIST);
            dw.qsa_sequ[i] = decl_b(&builder, nm.f("qsa_sequ.%d", i), RAD_I32,
                                    {bctx.max_tok}, RAD_BUF_PERSIST);
        }
    }

    const bool use_thead = !use_dedicated_bf16_head;
    g.w_bf16 = true;
    REQUIRE_EQ(DFly2::declare_buffers(&builder, nm, g, dc, use_thead,
                                      /*draft_i8=*/false, 128, /*draft_fp8=*/false, &dw), RAD_OK);

    DFly2 dfly{};
    const char* dh_name = use_dedicated_bf16_head ? "dfly2.draft_head.weight" : nullptr;
    REQUIRE_EQ(dfly.declare(&builder, nm, g, dc, /*base_layer=*/8, kv_full, w_tok, w_lm,
                            "draft", dh_name, "lm_head.weight", dw), RAD_OK);

    /* Check F32 LinearQ weights: LinearQ::declare(w_bf16=true) declares weights at RAD_BF16 unless
     * overridden. For F32 test, convert all weights in Program::weights that are RAD_BF16 to F32
     * if act_dt == RAD_F32? Wait: gemm_nt in libref supports F32 x BF16 OR F32 x F32! Let's bind
     * exact weight dtype from Program::weights[i].decl.dtype! */
    REQUIRE_EQ(builder.finish(), RAD_OK);
    rad::Program& prog = builder.program();

    /* Allocate and fill every weight tensor according to its declared dtype! */
    std::map<std::string, const std::vector<float>*> wmap;
    wmap["token_embd.weight"] = &W.tok_embd;
    wmap["output.weight"] = &W.lm_head;
    wmap["dfly2.draft_head.weight"] = &W.lm_head;
    wmap["dfly2.mask_embedding"] = &W.mask_emb;
    wmap["dfly2.output_norm.weight"] = &W.out_norm;
    wmap["dfly2.mtp_fusion.enorm.weight"] = &W.mtp_enorm;
    wmap["dfly2.mtp_fusion.hnorm.weight"] = &W.mtp_hnorm;
    wmap["dfly2.mtp_fusion.gate"] = &W.mtp_gate;
    wmap["dfly2.mtp_fusion.eh_proj.weight"] = &W.mtp_eh;
    for (int i = 0; i < 4; ++i) {
        auto sfx = [&](const char* f) {
            char buf[128]; std::snprintf(buf, sizeof buf, f, i); return std::string(buf);
        };
        wmap[sfx("dfly2.blk.%d.attn_norm.weight")] = &W.layers[(size_t)i].anorm;
        wmap[sfx("dfly2.blk.%d.ffn_norm.weight")]  = &W.layers[(size_t)i].fnorm;
        wmap[sfx("dfly2.blk.%d.attn_q_norm.weight")] = &W.layers[(size_t)i].qn;
        wmap[sfx("dfly2.blk.%d.attn_k_norm.weight")] = &W.layers[(size_t)i].kn;
        wmap[sfx("dfly2.blk.%d.attn_qg.weight")]     = &W.layers[(size_t)i].qg;
        wmap[sfx("dfly2.blk.%d.attn_k.weight")]      = &W.layers[(size_t)i].k;
        wmap[sfx("dfly2.blk.%d.attn_v.weight")]      = &W.layers[(size_t)i].v;
        wmap[sfx("dfly2.blk.%d.attn_output.weight")] = &W.layers[(size_t)i].o;
        wmap[sfx("dfly2.blk.%d.ffn_gate_up.weight")] = &W.layers[(size_t)i].gu;
        wmap[sfx("dfly2.blk.%d.ffn_down.weight")]    = &W.layers[(size_t)i].dn;
    }
    wmap["dfly2.hc.hidden_norm.weight"] = &W.hc_hnorm;
    wmap["dfly2.hc.embed_norm.weight"]  = &W.hc_enorm;
    wmap["dfly2.hc.gate_up.weight"]     = &W.hc_gu;
    wmap["dfly2.hc.down.weight"]        = &W.hc_dn;
    wmap["dfly2.hc.attn_q_norm.weight"] = &W.hc_qn;
    wmap["dfly2.hc.attn_q_in.weight"]   = &W.hc_qin;
    wmap["dfly2.hc.attn_output.weight"] = &W.hc_o;
    wmap["dfly2.hc.attn_k_blk_norm.weight"] = &W.hc_kn;
    wmap["dfly2.hc.attn_block_gate.weight"] = &W.hc_bgate;
    wmap["dfly2.hc.attn_block_sink"]        = &W.hc_sink;
    wmap["dfly2.hc.attn_block_rel_bias"]    = &W.hc_rbias;
    wmap["dfly2.hc.attn_block_gate_bias"]   = &W.hc_gbias;
    wmap["dfly2.hc.attn_k_blk.weight"]      = &W.hc_kblk;
    wmap["dfly2.hc.attn_v_blk.weight"]      = &W.hc_vblk;

    /* For exact parity with BF16 weights declared by LinearQ::declare(w_bf16=true), round any
     * BF16-declared weights in W_eff too so the oracle compares against the exact stored weights! */
    SynthDFly2Weights W_eff = W;
    std::map<std::string, std::vector<float>*> wmap_eff;
    wmap_eff["token_embd.weight"] = &W_eff.tok_embd;
    wmap_eff["output.weight"] = &W_eff.lm_head;
    wmap_eff["dfly2.draft_head.weight"] = &W_eff.lm_head;
    wmap_eff["dfly2.mask_embedding"] = &W_eff.mask_emb;
    wmap_eff["dfly2.output_norm.weight"] = &W_eff.out_norm;
    wmap_eff["dfly2.mtp_fusion.enorm.weight"] = &W_eff.mtp_enorm;
    wmap_eff["dfly2.mtp_fusion.hnorm.weight"] = &W_eff.mtp_hnorm;
    wmap_eff["dfly2.mtp_fusion.gate"] = &W_eff.mtp_gate;
    wmap_eff["dfly2.mtp_fusion.eh_proj.weight"] = &W_eff.mtp_eh;
    for (int i = 0; i < 4; ++i) {
        auto sfx = [&](const char* f) {
            char buf[128]; std::snprintf(buf, sizeof buf, f, i); return std::string(buf);
        };
        wmap_eff[sfx("dfly2.blk.%d.attn_norm.weight")] = &W_eff.layers[(size_t)i].anorm;
        wmap_eff[sfx("dfly2.blk.%d.ffn_norm.weight")]  = &W_eff.layers[(size_t)i].fnorm;
        wmap_eff[sfx("dfly2.blk.%d.attn_q_norm.weight")] = &W_eff.layers[(size_t)i].qn;
        wmap_eff[sfx("dfly2.blk.%d.attn_k_norm.weight")] = &W_eff.layers[(size_t)i].kn;
        wmap_eff[sfx("dfly2.blk.%d.attn_qg.weight")]     = &W_eff.layers[(size_t)i].qg;
        wmap_eff[sfx("dfly2.blk.%d.attn_k.weight")]      = &W_eff.layers[(size_t)i].k;
        wmap_eff[sfx("dfly2.blk.%d.attn_v.weight")]      = &W_eff.layers[(size_t)i].v;
        wmap_eff[sfx("dfly2.blk.%d.attn_output.weight")] = &W_eff.layers[(size_t)i].o;
        wmap_eff[sfx("dfly2.blk.%d.ffn_gate_up.weight")] = &W_eff.layers[(size_t)i].gu;
        wmap_eff[sfx("dfly2.blk.%d.ffn_down.weight")]    = &W_eff.layers[(size_t)i].dn;
    }
    wmap_eff["dfly2.hc.hidden_norm.weight"] = &W_eff.hc_hnorm;
    wmap_eff["dfly2.hc.embed_norm.weight"]  = &W_eff.hc_enorm;
    wmap_eff["dfly2.hc.gate_up.weight"]     = &W_eff.hc_gu;
    wmap_eff["dfly2.hc.down.weight"]        = &W_eff.hc_dn;
    wmap_eff["dfly2.hc.attn_q_norm.weight"] = &W_eff.hc_qn;
    wmap_eff["dfly2.hc.attn_q_in.weight"]   = &W_eff.hc_qin;
    wmap_eff["dfly2.hc.attn_output.weight"] = &W_eff.hc_o;
    wmap_eff["dfly2.hc.attn_k_blk_norm.weight"] = &W_eff.hc_kn;
    wmap_eff["dfly2.hc.attn_block_gate.weight"] = &W_eff.hc_bgate;
    wmap_eff["dfly2.hc.attn_block_sink"]        = &W_eff.hc_sink;
    wmap_eff["dfly2.hc.attn_block_rel_bias"]    = &W_eff.hc_rbias;
    wmap_eff["dfly2.hc.attn_block_gate_bias"]   = &W_eff.hc_gbias;
    wmap_eff["dfly2.hc.attn_k_blk.weight"]      = &W_eff.hc_kblk;
    wmap_eff["dfly2.hc.attn_v_blk.weight"]      = &W_eff.hc_vblk;

    std::vector<std::vector<uint8_t>> w_storage(prog.weights.size());
    for (size_t i = 1; i < prog.weights.size(); ++i) {
        auto& wi = prog.weights[i];
        auto it = wmap.find(wi.name);
        REQUIRE(it != wmap.end());
        const auto& src = *it->second;
        const size_t el = (wi.decl.dtype == RAD_F32) ? 4 : 2;
        w_storage[i].resize(src.size() * el);
        fill_buf(wi.decl.dtype, w_storage[i].data(), src);
        wi.ptr = w_storage[i].data();
        if (wi.decl.dtype == RAD_BF16) {
            auto* dst_eff = wmap_eff[wi.name];
            for (float& v : *dst_eff) v = rd_bf16(v);
        }
    }

    /* Build target KV cache pool: 4 bound layers x n_blocks pages of [n_kv, bs, 2*hd] */
    const int64_t n_blocks = 16;
    const size_t kv_el = (act_dt == RAD_F32) ? 4 : 2;
    const int64_t layer_elems = n_blocks * W.n_kv * bs * 2 * W.hd;
    const int64_t layer_bytes = layer_elems * (int64_t)kv_el;
    std::vector<uint8_t> kv_mem((size_t)(4 * layer_bytes), 0);
    std::vector<std::vector<float>> kv_pool(4, std::vector<float>((size_t)layer_elems, 0.0f));
    Rng krng(9009);
    for (int li = 0; li < 4; ++li) {
        for (float& v : kv_pool[(size_t)li]) v = krng.uniform(-0.6f, 0.6f);
        if (act_dt == RAD_BF16) for (float& v : kv_pool[(size_t)li]) v = rd_bf16(v);
    }

    /* Set up block tables, ctx_lens, and NaN poisoning! */
    const int64_t max_blk_dense = 6;
    std::vector<int32_t> ctx_lens((size_t)S), poisoned_seqused((size_t)S);
    std::vector<int32_t> dense_bt((size_t)(S * max_blk_dense), 0);
    std::vector<int32_t> anchor_tok((size_t)S), anchor_rows((size_t)S);
    std::vector<int32_t> token_ids((size_t)(S * block), 0);
    std::vector<int32_t> positions((size_t)(S * block), 0);

    for (int64_t s = 0; s < S; ++s) {
        ctx_lens[s]         = (int32_t)(6 + s * 4);       /* seq 0: 6, seq 1: 10 */
        poisoned_seqused[s] = ctx_lens[s] + (int32_t)block; /* TRAP #1: ADV_BLOCK = base + block! */
        anchor_tok[s]       = (int32_t)(7 + s * 19);
        anchor_rows[s]      = (int32_t)(2 + s * 3);
        token_ids[s * block] = anchor_tok[s];
        /* Put an out-of-range mask_token_id in slots 1..block-1 to prove embed_lookup never reads it! */
        for (int64_t slot = 1; slot < block; ++slot)
            token_ids[s * block + slot] = (int32_t)(W.vocab + 999);
        for (int64_t slot = 0; slot < block; ++slot)
            positions[s * block + slot] = ctx_lens[s] + (int32_t)slot;
        for (int64_t b = 0; b < max_blk_dense; ++b)
            dense_bt[s * max_blk_dense + b] = (int32_t)(s * 6 + b + 1);
    }

    /* Per-layer oracle block tables & seqused */
    std::vector<std::vector<int32_t>> bt_oracle(4), su_oracle(4);
    const int64_t bt_pitch_oracle = use_qsa ? (qsa_topk + 1) : max_blk_dense;

    if (!use_qsa) {
        /* TRAP #1 POISONING: write NaN into KV slots [ctx_lens[s] .. ctx_lens[s] + block - 1]!
         * If DFly2 mistakenly reads atb->seqused instead of batch->ctx_lens, output turns NaN! */
        for (int li = 0; li < 4; ++li) {
            bt_oracle[(size_t)li] = dense_bt;
            su_oracle[(size_t)li] = ctx_lens;
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t j = ctx_lens[s]; j < ctx_lens[s] + block; ++j) {
                    const int64_t blk = dense_bt[s * max_blk_dense + j / bs];
                    const int64_t off = j % bs;
                    for (int64_t kh = 0; kh < W.n_kv; ++kh) {
                        float* p = kv_pool[(size_t)li].data() +
                                   (((blk * W.n_kv + kh) * bs + off) * 2 * W.hd);
                        for (int64_t d = 0; d < 2 * W.hd; ++d)
                            p[d] = std::numeric_limits<float>::quiet_NaN();
                    }
                }
            }
        }
    } else {
        /* SPARSE QSA PATH: each paired target layer has distinct selected pages; poison all
         * UNSELECTED pages with NaN so any wrong layer or wrong anchor_row immediately fails! */
        for (int li = 0; li < 4; ++li) {
            bt_oracle[(size_t)li].assign((size_t)(S * (qsa_topk + 1)), 0);
            su_oracle[(size_t)li].assign((size_t)S, 0);
            std::vector<bool> used_blk((size_t)n_blocks, false);
            for (int64_t s = 0; s < S; ++s) {
                const int64_t n_sel = 2 + ((li + s) % 2); /* 2 or 3 pages */
                su_oracle[(size_t)li][s] = (int32_t)(n_sel * bs - 1);
                for (int64_t k = 0; k < n_sel; ++k) {
                    const int32_t blk = (int32_t)((1 + li * 2 + s * 5 + k * 3) % (n_blocks - 1) + 1);
                    bt_oracle[(size_t)li][s * (qsa_topk + 1) + k] = blk;
                    used_blk[(size_t)blk] = true;
                }
            }
            for (int64_t blk = 0; blk < n_blocks; ++blk) {
                if (used_blk[(size_t)blk]) continue;
                for (int64_t kh = 0; kh < W.n_kv; ++kh)
                    for (int64_t off = 0; off < bs; ++off) {
                        float* p = kv_pool[(size_t)li].data() +
                                   (((blk * W.n_kv + kh) * bs + off) * 2 * W.hd);
                        for (int64_t d = 0; d < 2 * W.hd; ++d)
                            p[d] = std::numeric_limits<float>::quiet_NaN();
                    }
            }
        }
    }

    for (int li = 0; li < 4; ++li)
        fill_buf(act_dt, kv_mem.data() + li * layer_bytes, kv_pool[(size_t)li]);

    /* Bind KV pool (indexed by 1-based rad_kvgroup handle) and init Ctx */
    rad::KVPoolBinding kvb{};
    kvb.base = kv_mem.data();
    kvb.layer_stride = layer_bytes;
    kvb.bytes = 4 * layer_bytes;
    kvb.dtype = act_dt;
    kvb.rank = 4;
    kvb.shape[0] = n_blocks; kvb.shape[1] = W.n_kv; kvb.shape[2] = bs; kvb.shape[3] = 2 * W.hd;
    kvb.layer_slot.assign(8, -1);
    for (int i = 0; i < 4; ++i) kvb.layer_slot[(size_t)tgt_layers[i]] = i;

    {
    rad::Ctx ctx;
    rad::CtxDesc cdesc{};
    cdesc.program = &prog;
    cdesc.rank = 0;
    cdesc.world_size = 1;
    cdesc.arch_step = dfly2_step_trampoline;
    cdesc.kv.resize((size_t)kv_full + 1);
    cdesc.kv[(size_t)kv_full] = kvb;
    cdesc.registry = &reg;
    cdesc.record_passes = false;
    REQUIRE_EQ(ctx.init(cdesc), RAD_OK);

    /* Populate trunk_h at anchor_rows (poison other rows with NaN!) and QSA selection buffers */
    std::vector<float> trunk_all((size_t)(bctx.max_tok * W.H),
                                 std::numeric_limits<float>::quiet_NaN());
    std::vector<float> prev_h((size_t)(S * W.H));
    for (int64_t s = 0; s < S; ++s) {
        for (int64_t c = 0; c < W.H; ++c) {
            float v = krng.uniform(-0.8f, 0.8f);
            if (act_dt == RAD_BF16) v = rd_bf16(v);
            prev_h[s * W.H + c] = v;
            trunk_all[(size_t)anchor_rows[s] * W.H + c] = v;
        }
    }
    fill_buf(act_dt, ctx.buf_ptr(dw.trunk_h), trunk_all);

    if (use_qsa) {
        for (int li = 0; li < 4; ++li) {
            auto* sel_p  = static_cast<int32_t*>(ctx.buf_ptr(dw.qsa_sel[li]));
            auto* sequ_p = static_cast<int32_t*>(ctx.buf_ptr(dw.qsa_sequ[li]));
            std::fill(sel_p, sel_p + bctx.max_tok * (qsa_topk + 1), 0);
            std::fill(sequ_p, sequ_p + bctx.max_tok, 0);
            for (int64_t s = 0; s < S; ++s) {
                const int32_t row = anchor_rows[s];
                sequ_p[row] = su_oracle[(size_t)li][s];
                for (int64_t k = 0; k < qsa_topk + 1; ++k)
                    sel_p[row * (qsa_topk + 1) + k] = bt_oracle[(size_t)li][s * (qsa_topk + 1) + k];
            }
        }
    }

    /* Run DFly2::step! */
    RadKVGroupBatch kvg{};
    kvg.group = kv_full;
    kvg.block_table = dense_bt.data();
    kvg.block_table_pitch = (int)max_blk_dense;
    kvg.seqused = poisoned_seqused.data(); /* Intentionally poisoned (base + block) for Trap #1! */

    std::vector<int32_t> rope_pos((size_t)(S * block));
    for (int64_t i = 0; i < S * block; ++i)
        rope_pos[(size_t)i] = positions[(size_t)i] + rope_pos_offset;

    RadBatch batch{};
    batch.phase = RAD_PHASE_DECODE;
    batch.step = 1;
    batch.draft_pass = 1;
    batch.n_tok = (int)(S * block);
    batch.n_seq = (int)S;
    batch.max_q_len = (int)block;
    batch.token_ids = token_ids.data();
    batch.positions = positions.data();
    batch.rope_pos  = rope_pos_offset != 0 ? rope_pos.data() : nullptr;
    batch.rope_mixed = 0;
    batch.ctx_lens = ctx_lens.data();
    batch.anchor_rows = anchor_rows.data();
    batch.kv = &kvg;
    batch.n_kv_groups = 1;

    /* Capture final slot's logits as well as all drafted tokens! */
    g_dfly2_step_fn = [&](RadCtx* c, const RadBatch* b) {
        dfly.step(c, b, use_qsa);
    };
    REQUIRE_EQ(ctx.run_step(&batch), RAD_OK);

    const auto* got_tokens = static_cast<const int32_t*>(ctx.buf_ptr(dw.tokens));
    const auto  got_last_logits = read_buf(use_thead ? (uint32_t)RAD_F32 : act_dt,
                                           ctx.buf_ptr(dw.dlog), (size_t)(S * W.vocab));

    const RefOut gold = run_reference_model_py_oracle(
        W_eff, S, block, bs, anchor_tok, rope_pos_offset != 0 ? rope_pos : positions, prev_h,
        kv_pool, bt_oracle, bt_pitch_oracle, su_oracle,
        /*bf16_mode=*/(act_dt == RAD_BF16), /*bf16_logits=*/use_dedicated_bf16_head);

    if (check_step_guards) {
        /* Guard P1-7: missing anchor_rows with mtp_fusion fails cleanly. */
        {
            RadBatch bad = batch;
            bad.anchor_rows = nullptr;
            CHECK(ctx.run_step(&bad) != RAD_OK);
        }
        /* Guard P1-4: rope_mixed != 0 fails cleanly. */
        {
            RadBatch bad = batch;
            bad.rope_pos = rope_pos.data();
            bad.rope_mixed = 1;
            CHECK(ctx.run_step(&bad) != RAD_OK);
        }
        /* Guard P0-3: streamed target KV group fails cleanly. */
        {
            RadKVStream dummy_stream{};
            RadKVGroupBatch kv_st = kvg;
            kv_st.stream = &dummy_stream;
            RadBatch bad = batch;
            bad.kv = &kv_st;
            CHECK(ctx.run_step(&bad) != RAD_OK);
        }
    }
    g_dfly2_step_fn = nullptr;

    double max_abs_diff = 0.0, max_mag = 1.0;
    for (int64_t s = 0; s < S; ++s) {
        for (int64_t v = 0; v < W.vocab; ++v) {
            const double got = (double)got_last_logits[s * W.vocab + v];
            const double exp = gold.logits[(s * (block - 1) + (block - 2)) * W.vocab + v];
            REQUIRE(std::isfinite(got));
            max_mag = std::max(max_mag, std::fabs(exp));
            max_abs_diff = std::max(max_abs_diff, std::fabs(got - exp));
        }
        if (act_dt == RAD_F32 || !use_dedicated_bf16_head) {
            for (int64_t st = 0; st < block - 1; ++st)
                CHECK_EQ(got_tokens[s * (block - 1) + st], gold.tokens[s * (block - 1) + st]);
        }
    }
    if (act_dt == RAD_F32 && !use_dedicated_bf16_head) {
        CHECK(max_abs_diff < 1e-4);
    } else if (!use_dedicated_bf16_head) {
        /* BF16 has 7 mantissa bits (~0.78% ULP); across 4 layers + HC + AC + head, < 3% relative. */
        CHECK(max_abs_diff / max_mag < 3e-2);
    } else {
        /* Dedicated BF16 draft head: when slot-0 top-2 logits are within 1 BF16 ULP, an earlier
         * autoregressive tie-break can diverge; verify finite logits & valid token ids in [0, V). */
        for (int64_t i = 0; i < S * (block - 1); ++i)
            CHECK(got_tokens[i] >= 0 && got_tokens[i] < W.vocab);
        if (use_qsa) CHECK(max_abs_diff / max_mag < 3e-2);
    }

    if (dump_json_path) {
        /* Optional dump for external Python/NumPy differential cross-check against reference_model.py */
        std::ofstream os(dump_json_path, std::ios::binary);
        REQUIRE(os.good());
        auto write_f = [&](const std::vector<float>& v) {
            uint64_t n = v.size(); os.write((const char*)&n, 8);
            os.write((const char*)v.data(), (std::streamsize)(n * 4));
        };
        auto write_i = [&](const std::vector<int32_t>& v) {
            uint64_t n = v.size(); os.write((const char*)&n, 8);
            os.write((const char*)v.data(), (std::streamsize)(n * 4));
        };
        int32_t hdr[12] = {(int32_t)S, (int32_t)block, (int32_t)bs, (int32_t)W.n_layer,
                           (int32_t)W.H, (int32_t)W.n_ff, (int32_t)W.n_head, (int32_t)W.n_kv,
                           (int32_t)W.hd, (int32_t)W.rot, (int32_t)W.vocab, (int32_t)W.hc_inter};
        os.write((const char*)hdr, sizeof hdr);
        int32_t p_hdr[2] = {(int32_t)bt_pitch_oracle, (int32_t)W.max_slots};
        os.write((const char*)p_hdr, sizeof p_hdr);
        write_i(anchor_tok); write_i(positions); write_f(prev_h);
        write_f(W_eff.tok_embd); write_f(W_eff.lm_head); write_f(W_eff.mask_emb); write_f(W_eff.out_norm);
        write_f(W_eff.mtp_enorm); write_f(W_eff.mtp_hnorm); write_f(W_eff.mtp_gate); write_f(W_eff.mtp_eh);
        for (int i = 0; i < 4; ++i) {
            const auto& L = W_eff.layers[(size_t)i];
            write_f(L.anorm); write_f(L.fnorm); write_f(L.qn); write_f(L.kn);
            write_f(L.qg); write_f(L.k); write_f(L.v); write_f(L.o); write_f(L.gu); write_f(L.dn);
            write_f(kv_pool[(size_t)i]); write_i(bt_oracle[(size_t)i]); write_i(su_oracle[(size_t)i]);
        }
        write_f(W_eff.hc_hnorm); write_f(W_eff.hc_enorm); write_f(W_eff.hc_gu); write_f(W_eff.hc_dn);
        write_f(W_eff.hc_qn); write_f(W_eff.hc_kn); write_f(W_eff.hc_qin); write_f(W_eff.hc_kblk);
        write_f(W_eff.hc_vblk); write_f(W_eff.hc_o); write_f(W_eff.hc_bgate);
        write_f(W_eff.hc_sink); write_f(W_eff.hc_rbias); write_f(W_eff.hc_gbias);
        std::vector<int32_t> tok_out(got_tokens, got_tokens + S * (block - 1));
        write_i(tok_out);
        write_f(got_last_logits);
    }

    }
    reg.close();
}

TEST(dfly2_e2e_ref_dense_trap1_s1_and_s2) {
    const char* dump_p = std::getenv("DFLY2_DUMP_BIN");
    run_e2e_dfly2_case("kernels/libref.so", RAD_F32,  1, false, false, dump_p);
    run_e2e_dfly2_case("kernels/libref.so", RAD_F32,  2, false, false);
    run_e2e_dfly2_case("kernels/libref.so", RAD_BF16, 1, false, false);
    run_e2e_dfly2_case("kernels/libref.so", RAD_BF16, 2, false, false);
}

TEST(dfly2_e2e_ref_sparse_qsa_s2) {
    const char* dump_q = std::getenv("DFLY2_DUMP_QSA_BIN");
    run_e2e_dfly2_case("kernels/libref.so", RAD_F32,  2, true, false, dump_q);
    run_e2e_dfly2_case("kernels/libref.so", RAD_BF16, 2, true, false);
}

TEST(dfly2_e2e_dedicated_draft_head) {
    run_e2e_dfly2_case("kernels/libref.so", RAD_BF16, 2, false, true);
    run_e2e_dfly2_case("kernels/libref.so", RAD_BF16, 2, true,  true);
}

TEST(dfly2_e2e_avx_full_parity) {
    if (find_plugin("kernels/libavx.so").empty()) SKIP("libavx.so not built");
    run_e2e_dfly2_case("kernels/libavx.so", RAD_F32,  2, false, false);
    run_e2e_dfly2_case("kernels/libavx.so", RAD_F32,  2, true,  false);
    run_e2e_dfly2_case("kernels/libavx.so", RAD_BF16, 2, false, false);
    run_e2e_dfly2_case("kernels/libavx.so", RAD_BF16, 2, true,  true);
}

/* ================================================================== PART C: qwen4exp_fp8 Plugin
 * probe() + declare() smoke and zero-regression checks */

TEST(dfly2_qwen4exp_probe_and_declare) {
    setenv("ROCR_VISIBLE_DEVICES", "99", 1);
    const std::string arch_so = find_plugin("architectures/qwen4exp_fp8.so");
    const std::string ref_so  = find_plugin("kernels/libref.so");
    REQUIRE(!arch_so.empty() && !ref_so.empty());

    rad::Registry reg;
    reg.set_no_device_code(true);
    REQUIRE_EQ(reg.load_plugin(ref_so, 0), RAD_OK);
    REQUIRE_EQ(reg.load_plugin(arch_so, 0), RAD_OK);
    REQUIRE_EQ(reg.check_complete(), RAD_OK);

    const rad::Plugin* arch_p = nullptr;
    for (const auto& p : reg.plugins())
        if (p.kind == RAD_PLUGIN_ARCH) { arch_p = &p; break; }
    REQUIRE(arch_p != nullptr && arch_p->arch_probe && arch_p->arch_declare);

    /* 1. probe(): Stock vs MTP vs DFlash2 vs DFly2 */
    auto run_probe = [&](std::vector<const char*> ks, std::vector<const char*> vs) -> RadArchProbe {
        RadModelMeta m{};
        m.arch_id = "qwen4exp";
        m.kv_key = ks.data(); m.kv_val = vs.data(); m.n_kv = (int)ks.size();
        RadArchProbe out{};
        const int st = arch_p->arch_probe(&m, &out);
        CHECK_EQ(st, RAD_OK);
        return out;
    };
    {
        auto p = run_probe({}, {});
        CHECK_EQ(p.draft_depth, 0);
        CHECK_EQ(p.draft_depth_fixed, 0);
    }
    {
        auto p = run_probe({"mtp_num_hidden_layers"}, {"1"});
        CHECK_EQ(p.draft_depth, 3);
        CHECK_EQ(p.draft_depth_fixed, 0);
    }
    {
        auto p = run_probe({"draft.architectures", "draft.dflash_config.block_size"},
                           {"Qwen3DFlash2DraftModel", "8"});
        CHECK_EQ(p.draft_depth, 7);
        CHECK_EQ(p.draft_depth_fixed, 1);
    }
    {
        auto p = run_probe({"draft.model_type", "draft.architectures", "draft.block_size"},
                           {"q4_dfly2_kv", "Q4DFly2DraftModel", "8"});
        CHECK_EQ(p.draft_depth, 7);
        CHECK_EQ(p.draft_depth_fixed, 1);
    }

    /* 2. declare(): tiny 8-layer Qwen4 + 2-layer DFly2 (target_kv_layers = "3,7") */
    for (bool with_draft_head : {false, true}) {
        const char* keys[] = {
            "full_attention_interval",
            "partial_rotary_factor",
            "hc_count",
            "hc_lowrank",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "indexer_budget",
            "indexer_compress_ratio",
            "indexer_n_heads",
            "indexer_head_dim",
            "draft.model_type",
            "draft.architectures",
            "draft.num_hidden_layers",
            "draft.hidden_size",
            "draft.intermediate_size",
            "draft.num_attention_heads",
            "draft.num_key_value_heads",
            "draft.head_dim",
            "draft.partial_rotary_factor",
            "draft.rms_norm_eps",
            "draft.rope_theta",
            "draft.block_size",
            "draft.target_kv_layers",
            "draft.mtp_fusion",
            "draft.enable_hidden_correction",
            "draft.hidden_correction_intermediate_size",
            "draft.attentive_correction",
            "draft.attentive_correction_block_gated",
            "draft.mask_token_id",
        };
        const char* vals[] = {
            "4", "0.25", "4", "64", "2", "4", "64", "64", "4",
            "8", "2", "256", "256",
            "64", "4", "3", "64",
            "q4_dfly2_kv", "Q4DFly2DraftModel",
            "2", "256", "512", "4", "2", "128", "0.25", "1e-6", "10000000",
            "8", "3,7", "1", "1", "256", "1", "1", "1023",
        };
        RadModelMeta meta{};
        meta.arch_id = "qwen4exp";
        meta.n_layers = 8;
        meta.n_embd = 256;
        meta.n_head = 4;
        meta.n_head_kv = 2;
        meta.head_dim = 128;
        meta.n_ff = 256;
        meta.n_vocab = 1024;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 10000000.0f;
        meta.kv_key = keys;
        meta.kv_val = vals;
        meta.n_kv = (int)(sizeof(keys) / sizeof(keys[0]));

        RadBuildCtx bctx{};
        bctx.rank = 0; bctx.world_size = 1;
        bctx.max_tok = 64; bctx.max_seqs = 2; bctx.max_ctx = 256; bctx.max_spec = 7;
        bctx.kv_dtype = RAD_BF16;
        bctx.shape_probe = 0;

        rad::Builder builder(reg, meta, bctx);
        builder.set_instances(false);
        builder.set_sources([&](const std::string& name, const rad::Program&,
                                rad::WeightSource* out) -> int {
            if (name == "dfly2.draft_head.weight") {
                if (!with_draft_head) return RAD_E_NOTFOUND;
                out->enc = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
                out->rank = 2; out->shape[0] = 1024; out->shape[1] = 256;
                return RAD_OK;
            }
            return RAD_E_NOTFOUND;
        });

        REQUIRE_EQ(arch_p->arch_declare(&builder, &meta, &bctx), RAD_OK);
        REQUIRE_EQ(builder.finish(), RAD_OK);

        const rad::Program& prog = builder.program();
        CHECK_EQ(prog.drafter_name, std::string("dfly2"));
        CHECK_EQ(prog.drafter.kind, (int)RAD_DRAFT_BLOCK);
        CHECK_EQ(prog.drafter.block, 8);
        CHECK_EQ(prog.drafter.depth, 7);
        CHECK_EQ(prog.drafter.window, 0); /* ZERO draft KV cache! */

        /* Verify ZERO draft KV group created and paired dfly_qsa_sel buffers exist */
        bool found_draft_kv = false;
        for (size_t i = 1; i < prog.kv_groups.size(); ++i)
            if (prog.kv_groups[i].name.find("draft") != std::string::npos)
                found_draft_kv = true;
        CHECK(!found_draft_kv);

        bool has_sel0 = false, has_sel1 = false, has_mask_emb = false, has_dh = false;
        for (size_t i = 1; i < prog.buffers.size(); ++i) {
            if (prog.buffers[i].name == "dfly_qsa_sel.0") has_sel0 = true;
            if (prog.buffers[i].name == "dfly_qsa_sel.1") has_sel1 = true;
        }
        for (size_t i = 1; i < prog.weights.size(); ++i) {
            if (prog.weights[i].name == "dfly2.mask_embedding") has_mask_emb = true;
            if (prog.weights[i].name == "dfly2.draft_head.weight") has_dh = true;
        }
        CHECK(has_sel0 && has_sel1 && has_mask_emb);
        CHECK_EQ(has_dh, with_draft_head);

        /* Every declared op must resolve cleanly on libref! */
        for (size_t i = 1; i < prog.ops.size(); ++i) {
            for (const auto& band : prog.ops[i].bands)
                CHECK(band.dom[RAD_DOMAIN_HOST].row != nullptr);
        }

        /* Verify PassTape replay safety (P0-2): calling arch_pass_key() on trunk passes
         * crossing the QSA exactness bound (64 + 4 - 1 = 67) WITHOUT calling arch_step()
         * MUST keep dfly_qsa_valid synchronized for the subsequent DFly2 draft pass! */
        if (!with_draft_head && arch_p->arch_pass_key) {
            rad_kvgroup kv_full = 0;
            for (size_t i = 1; i < prog.kv_groups.size(); ++i) {
                if (prog.kv_groups[i].decl.kind == RAD_KV_FULL) {
                    kv_full = (rad_kvgroup)i;
                    break;
                }
            }
            REQUIRE(kv_full != 0);

            rad::Ctx ctx;
            rad::CtxDesc cdesc{};
            cdesc.program = const_cast<rad::Program*>(&prog);
            cdesc.rank = 0;
            cdesc.world_size = 1;
            cdesc.registry = &reg;
            cdesc.record_passes = false;
            REQUIRE_EQ(ctx.init(cdesc), RAD_OK);
            std::vector<int32_t> bt(64, 0), su_short(1, 32), su_long(1, 128);
            int32_t used_short = 32, used_long = 128;

            RadKVGroupBatch kv_s{};
            kv_s.group = kv_full;
            kv_s.block_table = bt.data();
            kv_s.block_table_pitch = 64;
            kv_s.seqused = su_short.data();

            RadKVGroupBatch kv_l = kv_s;
            kv_l.seqused = su_long.data();

            RadBatch b_trunk_short{};
            b_trunk_short.phase = RAD_PHASE_DECODE;
            b_trunk_short.n_seq = 1; b_trunk_short.n_tok = 1;
            b_trunk_short.max_q_len = 1; b_trunk_short.max_ctx_len = 64;
            b_trunk_short.n_kv_groups = 1; b_trunk_short.kv = &kv_s;
            b_trunk_short.kv_used_max_h = &used_short;
            b_trunk_short.draft_pass = 0;

            RadBatch b_trunk_long = b_trunk_short;
            b_trunk_long.max_ctx_len = 256;
            b_trunk_long.kv = &kv_l;
            b_trunk_long.kv_used_max_h = &used_long;

            RadBatch b_draft{};
            b_draft.phase = RAD_PHASE_DECODE;
            b_draft.n_seq = 1; b_draft.n_tok = 8;
            b_draft.max_q_len = 8; b_draft.max_ctx_len = 256;
            b_draft.n_kv_groups = 1; b_draft.kv = &kv_l;
            b_draft.draft_pass = 1;

            /* Sequence: long trunk (QSA) -> draft (sel=2 -> key=3)
             *        -> replayed short trunk (dense, NO arch_step!) -> draft (sel=0 -> key=1)
             *        -> replayed long trunk (QSA, NO arch_step!) -> draft (sel=2 -> key=3) */
            const uint64_t kl1 = arch_p->arch_pass_key(&ctx, &b_trunk_long, &used_long);
            CHECK_EQ(kl1, (uint64_t)1);
            CHECK_EQ(arch_p->arch_pass_key(&ctx, &b_draft, &used_long), (uint64_t)3);

            const uint64_t ks1 = arch_p->arch_pass_key(&ctx, &b_trunk_short, &used_short);
            CHECK_EQ(ks1, (uint64_t)3);
            CHECK_EQ(arch_p->arch_pass_key(&ctx, &b_draft, &used_short), (uint64_t)1);

            const uint64_t kl2 = arch_p->arch_pass_key(&ctx, &b_trunk_long, &used_long);
            CHECK_EQ(kl2, (uint64_t)1);
            CHECK_EQ(arch_p->arch_pass_key(&ctx, &b_draft, &used_long), (uint64_t)3);
        }
    }

    /* 3. Block clamping (P1-3) and streamed-KV decline (P0-3) in qwen4exp_fp8 declare() */
    {
        const char* keys[] = {
            "full_attention_interval", "partial_rotary_factor", "hc_count", "hc_lowrank",
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
            "linear_value_head_dim", "linear_conv_kernel_dim", "num_experts",
            "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
            "indexer_budget", "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
            "draft.model_type", "draft.architectures", "draft.num_hidden_layers",
            "draft.hidden_size", "draft.intermediate_size", "draft.num_attention_heads",
            "draft.num_key_value_heads", "draft.head_dim", "draft.partial_rotary_factor",
            "draft.rms_norm_eps", "draft.rope_theta", "draft.block_size",
            "draft.target_kv_layers", "draft.mtp_fusion", "draft.enable_hidden_correction",
            "draft.hidden_correction_intermediate_size", "draft.attentive_correction",
            "draft.attentive_correction_block_gated", "draft.mask_token_id",
        };
        const char* vals[] = {
            "4", "0.25", "4", "64", "2", "4", "64", "64", "4", "8", "2", "256", "256",
            "64", "4", "3", "64", "q4_dfly2_kv", "Q4DFly2DraftModel",
            "2", "256", "512", "4", "2", "128", "0.25", "1e-6", "10000000",
            "8", "3,7", "1", "1", "256", "1", "1", "1023",
        };
        RadModelMeta meta{};
        meta.arch_id = "qwen4exp"; meta.n_layers = 8; meta.n_embd = 256;
        meta.n_head = 4; meta.n_head_kv = 2; meta.head_dim = 128;
        meta.n_ff = 256; meta.n_vocab = 1024; meta.rms_eps = 1e-6f; meta.rope_theta = 10000000.0f;
        meta.kv_key = keys; meta.kv_val = vals; meta.n_kv = (int)(sizeof(keys) / sizeof(keys[0]));

        /* 3a: max_spec = 12 (> trained_bs - 1 = 7) returns RAD_E_UNSUPPORTED cleanly (matching
         * DFlash2 & rad_declare_drafter's depth == max_spec contract). */
        RadBuildCtx bctx{};
        bctx.rank = 0; bctx.world_size = 1;
        bctx.max_tok = 64; bctx.max_seqs = 2; bctx.max_ctx = 256; bctx.max_spec = 12;
        bctx.kv_dtype = RAD_BF16;
        rad::Builder b_over(reg, meta, bctx);
        b_over.set_instances(false);
        CHECK_EQ(arch_p->arch_declare(&b_over, &meta, &bctx), RAD_E_UNSUPPORTED);

        /* 3b: streamed KV (kv_resident_blocks > 0) cleanly declines DFly2 instead of corrupting. */
        bctx.max_spec = 7;
        bctx.kv_resident_blocks = 128;
        rad::Builder b_stream(reg, meta, bctx);
        b_stream.set_instances(false);
        REQUIRE_EQ(arch_p->arch_declare(&b_stream, &meta, &bctx), RAD_OK);
        REQUIRE_EQ(b_stream.finish(), RAD_OK);
        CHECK(b_stream.program().drafter_name.empty());

        /* 3c: sparse_tail (hc_out_gather) MUST NOT be declared when DFly2 is active, even when
         * libavx.so is loaded (rad_op_declared("gather_rows") != 0), so output_hc always writes
         * m.a_x.x for DFly2's mtp_fusion anchor_rows gather (Round-2 P0-1)! */
        const std::string avx_path = find_plugin("kernels/libavx.so");
        if (!avx_path.empty()) {
            rad::Registry reg_avx;
            reg_avx.set_no_device_code(true);
            REQUIRE_EQ(reg_avx.load_plugin(find_plugin("kernels/libref.so"), 0), RAD_OK);
            REQUIRE_EQ(reg_avx.load_plugin(avx_path, 0), RAD_OK);
            bctx.max_spec = 7;
            bctx.kv_resident_blocks = 0;
            rad::Builder b_avx(reg_avx, meta, bctx);
            b_avx.set_instances(false);
            REQUIRE_EQ(arch_p->arch_declare(&b_avx, &meta, &bctx), RAD_OK);
            REQUIRE_EQ(b_avx.finish(), RAD_OK);
            CHECK_EQ(b_avx.program().drafter_name, std::string("dfly2"));
            bool has_sparse_tail = false;
            for (size_t i = 1; i < b_avx.program().buffers.size(); ++i)
                if (b_avx.program().buffers[i].name == "hc_out_gather") has_sparse_tail = true;
            CHECK(!has_sparse_tail);
            reg_avx.close();
        }
    }

    reg.close();
}

TEST(dfly2_intra_merge_ctx0_and_nan_propagation) {
    /* Verify P1-1 + Fable P2-6 across both libref and libavx:
     *  1) ctx_lse == -INF with NaN/+Inf poisoned ctx_out MUST NOT produce NaN (no 0*NaN!).
     *  2) ctx_lse == NaN or +INF MUST propagate NaN (never silently mask upstream corruption!). */
    KPlugin ref, avx;
    REQUIRE(ref.load("kernels/libref.so"));
    const bool have_avx = avx.load("kernels/libavx.so");

    std::vector<const KPlugin*> plugins = { &ref };
    if (have_avx) plugins.push_back(&avx);

    const int64_t S = 1, block = 4, nh = 4, nkv = 2, hd = 32;
    const int64_t rows = S * block;
    Rng rng(501);
    std::vector<float> q((size_t)(rows * nh * hd)), k((size_t)(rows * nkv * hd)),
        v((size_t)(rows * nkv * hd));
    for (float& x : q) x = rng.uniform(-0.8f, 0.8f);
    for (float& x : k) x = rng.uniform(-0.8f, 0.8f);
    for (float& x : v) x = rng.uniform(-0.8f, 0.8f);

    for (const KPlugin* pl : plugins) {
        const RadKernelInfo* fn = pl->find_op("dfly2_intra_merge");
        REQUIRE(fn != nullptr);

        /* Case A: ctx_lse = -INF, ctx_out = NaN/+Inf -> exact finite intra-only output */
        std::vector<float> ctx_out_nan((size_t)(rows * nh * hd), std::numeric_limits<float>::quiet_NaN());
        ctx_out_nan[0] = std::numeric_limits<float>::infinity();
        std::vector<float> ctx_out_zero((size_t)(rows * nh * hd), 0.0f);
        std::vector<float> ctx_lse_minf((size_t)(rows * nh), -std::numeric_limits<float>::infinity());
        std::vector<float> out_nan((size_t)(rows * nh * hd), -99.0f);
        std::vector<float> out_zero((size_t)(rows * nh * hd), -99.0f);

        auto run_merge = [&](std::vector<float>& co, std::vector<float>& lse,
                             std::vector<float>& out) {
            RadTensor ts[7] = {
                make_t(q.data(), RAD_F32, {rows, nh, hd}),
                make_t(k.data(), RAD_F32, {rows, nkv, hd}),
                make_t(v.data(), RAD_F32, {rows, nkv, hd}),
                make_t(co.data(), RAD_F32, {rows, nh, hd}),
                make_t(lse.data(), RAD_F32, {rows, nh}),
                RadTensor{},
                make_t(out.data(), RAD_F32, {rows, nh, hd}),
            };
            RadParam ps[6] = {
                RAD_INT("block", block), RAD_INT("n_head", nh), RAD_INT("n_head_kv", nkv),
                RAD_INT("head_dim", hd), RAD_INT("causal", 0),
                RAD_F64("scale", 1.0 / std::sqrt((double)hd)),
            };
            RadArgs args{};
            args.t = ts; args.n_t = 7; args.p = ps; args.n_p = 6;
            REQUIRE_EQ(fn->launch(&args, nullptr), RAD_OK);
        };

        run_merge(ctx_out_nan, ctx_lse_minf, out_nan);
        run_merge(ctx_out_zero, ctx_lse_minf, out_zero);
        for (size_t i = 0; i < out_nan.size(); ++i) {
            CHECK(std::isfinite(out_nan[i]));
            CHECK_NEAR(out_nan[i], out_zero[i], 1e-6);
        }

        /* Case B: ctx_lse = NaN on (r=0, h=1) and +INF on (r=1, h=2) MUST propagate NaN */
        std::vector<float> lse_bad = ctx_lse_minf;
        lse_bad[0 * nh + 1] = std::numeric_limits<float>::quiet_NaN();
        lse_bad[1 * nh + 2] = std::numeric_limits<float>::infinity();
        std::vector<float> out_bad((size_t)(rows * nh * hd), 0.0f);
        run_merge(ctx_out_zero, lse_bad, out_bad);
        for (int64_t d = 0; d < hd; ++d) {
            CHECK(std::isnan(out_bad[(0 * nh + 1) * hd + d]));
            CHECK(std::isnan(out_bad[(1 * nh + 2) * hd + d]));
            CHECK(std::isfinite(out_bad[(0 * nh + 0) * hd + d]));
        }
    }
}

TEST(dfly2_draft_head_probe_rules) {
    /* Verify P1-2: dfly2_probe_draft_head strictly matches DraftHeadQ2::declare_weights. */
    const std::string ref_path = find_plugin("kernels/libref.so");
    REQUIRE(!ref_path.empty());
    rad::Registry reg;
    reg.set_no_device_code(true);
    REQUIRE_EQ(reg.load_plugin(ref_path, 0), RAD_OK);

    RadModelMeta meta{};
    meta.arch_id = "qwen4exp"; meta.n_layers = 4; meta.n_embd = 256;
    meta.n_head = 4; meta.n_head_kv = 2; meta.head_dim = 64;
    meta.n_ff = 256; meta.n_vocab = 512;
    RadBuildCtx bctx{};
    bctx.rank = 0; bctx.world_size = 1; bctx.max_tok = 16; bctx.max_seqs = 1; bctx.max_ctx = 64;

    auto probe_case = [&](std::function<int(const std::string&, rad::WeightSource*)> src,
                          bool expect_ok, bool expect_rerank) {
        rad::Builder b(reg, meta, bctx);
        b.set_sources([&](const std::string& name, const rad::Program&, rad::WeightSource* out) {
            return src(name, out);
        });
        bool nr = false;
        const bool ok = rad::arch::dfly2_probe_draft_head(&b, "dfly2.draft_head.weight",
                                                          "lm_head.weight", &nr);
        CHECK_EQ(ok, expect_ok);
        if (expect_ok) CHECK_EQ(nr, expect_rerank);
    };

    /* 1. Native valid I8 affine (group 128, F16 scale, unrotated) -> OK, no rerank */
    probe_case([](const std::string& n, rad::WeightSource* o) {
        if (n != "dfly2.draft_head.weight") return RAD_E_NOTFOUND;
        o->enc = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
        o->rank = 2; o->shape[0] = 512; o->shape[1] = 256;
        return RAD_OK;
    }, true, false);

    /* 2. Native valid I4 affine (group 128, F16 scale) -> OK, rerank */
    probe_case([](const std::string& n, rad::WeightSource* o) {
        if (n != "dfly2.draft_head.weight") return RAD_E_NOTFOUND;
        o->enc = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
        o->rank = 2; o->shape[0] = 512; o->shape[1] = 256;
        return RAD_OK;
    }, true, true);

    /* 3. Native valid U2 affine (F16 scale + U8 zero) -> OK, rerank */
    probe_case([](const std::string& n, rad::WeightSource* o) {
        if (n != "dfly2.draft_head.weight") return RAD_E_NOTFOUND;
        o->enc = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
        rad_enc_add_plane(&o->enc, "zero", RAD_U8, 1, 128);
        o->rank = 2; o->shape[0] = 512; o->shape[1] = 256;
        return RAD_OK;
    }, true, true);

    /* 4. Native plain BF16 draft_head -> OK, no rerank */
    probe_case([](const std::string& n, rad::WeightSource* o) {
        if (n != "dfly2.draft_head.weight") return RAD_E_NOTFOUND;
        o->enc = rad_enc_plain(RAD_BF16);
        o->rank = 2; o->shape[0] = 512; o->shape[1] = 256;
        return RAD_OK;
    }, true, false);

    /* 5. Fallback lm_head.weight plain BF16 (no native draft_head) -> REJECT (avoid 1GB copy) */
    probe_case([](const std::string& n, rad::WeightSource* o) {
        if (n != "lm_head.weight") return RAD_E_NOTFOUND;
        o->enc = rad_enc_plain(RAD_BF16);
        o->rank = 2; o->shape[0] = 512; o->shape[1] = 256;
        return RAD_OK;
    }, false, false);

    /* 6. Unsupported I8 (BF16 scale) -> REJECT (must not fall through to U2!) */
    probe_case([](const std::string& n, rad::WeightSource* o) {
        if (n != "dfly2.draft_head.weight") return RAD_E_NOTFOUND;
        o->enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        o->rank = 2; o->shape[0] = 512; o->shape[1] = 256;
        return RAD_OK;
    }, false, false);

    /* 7. Unsupported rotated I8 (transform = fwht128) -> REJECT */
    probe_case([](const std::string& n, rad::WeightSource* o) {
        if (n != "dfly2.draft_head.weight") return RAD_E_NOTFOUND;
        o->enc = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
        std::snprintf(o->enc.transform, sizeof o->enc.transform, "fwht128");
        o->rank = 2; o->shape[0] = 512; o->shape[1] = 256;
        return RAD_OK;
    }, false, false);

    reg.close();
}

TEST(dfly2_tp2_buffer_sharding_and_step_guards) {
    /* Part 1: Verify P0-1 + P1-5: TP2 (world = 2) DFly2::declare_buffers sizes hc_gu and
     * a_hc_ffn.x to sharded hc_inter / world, skips unused rope_cs on F32 CPU, and resolves
     * all ops cleanly on libref. */
    const std::string ref_path = find_plugin("kernels/libref.so");
    REQUIRE(!ref_path.empty());
    rad::Registry reg;
    reg.set_no_device_code(true);
    REQUIRE_EQ(reg.load_plugin(ref_path, 0), RAD_OK);
    REQUIRE_EQ(reg.check_complete(), RAD_OK);

    SynthDFly2Weights W;
    W.init(9090);
    const int64_t block = 4, bs = 4, max_ctx = 64;
    const int tgt_layers[4] = {1, 3, 5, 7};

    {
        RadModelMeta meta{};
        meta.arch_id = "qwen4exp"; meta.n_layers = 8; meta.n_embd = W.H;
        meta.n_head = W.n_head; meta.n_head_kv = W.n_kv; meta.head_dim = W.hd;
        meta.n_ff = W.n_ff; meta.n_vocab = W.vocab; meta.rms_eps = W.eps; meta.rope_theta = W.theta;

        RadBuildCtx bctx{};
        bctx.rank = 0; bctx.world_size = 2;
        bctx.max_tok = 32; bctx.max_seqs = 2; bctx.max_ctx = (int)max_ctx;
        bctx.max_spec = (int)(block - 1); bctx.kv_dtype = RAD_F32;

        rad::Builder builder(reg, meta, bctx);
        using namespace rad::arch;
        Names nm;
        Geom g{};
        g.world = 2; g.rank = 0; g.attn_world = 2; g.attn_rank = 0;
        g.n_layer = W.n_layer; g.n_embd = W.H;
        g.n_head = W.n_head / 2; g.n_head_all = W.n_head;
        g.n_head_kv = W.n_kv / 2; g.n_head_kv_all = W.n_kv;
        g.head_dim = W.hd;
        g.n_ff = W.n_ff / 2; g.n_ff_all = W.n_ff;
        g.n_vocab = W.vocab / 2; g.n_vocab_all = W.vocab; g.vocab_off = 0;
        g.eps = W.eps; g.theta = W.theta; g.rope_scale = 1.0f;
        g.max_tok = bctx.max_tok; g.max_seqs = 2; g.max_ctx = max_ctx; g.max_spec = block - 1;
        g.act_dtype = RAD_F32; g.dtype = "f32"; g.kv_dtype = "f32"; g.w_bf16 = true;

        RadKVGroupDecl kvd{};
        kvd.kind = RAD_KV_FULL; kvd.dtype = RAD_F32;
        kvd.n_head_kv = g.n_head_kv; kvd.head_dim = g.head_dim;
        const rad_kvgroup kv_full = builder.decl_kv_group("kv_full", &kvd);
        for (int i = 0; i < 4; ++i) REQUIRE_EQ(builder.bind_layer_kv(tgt_layers[i], kv_full), RAD_OK);

        const rad_weight w_tok = decl_w(&builder, "token_embd.weight", RAD_F32,
                                        {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW,
                                        grp_layer(0));
        const rad_weight w_lm = decl_w(&builder, "output.weight", RAD_F32,
                                       {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW,
                                       grp_layer(0));
        REQUIRE(w_tok && w_lm);

        DFly2::Config dc{};
        dc.block = block; dc.n_rot = W.rot; dc.max_block_slots = W.max_slots;
        dc.hc_inter = W.hc_inter; dc.kv_block = bs; dc.qsa_topk = 0;
        dc.wadd = W.wadd; dc.mtp_fusion = true; dc.hidden_correction = true;
        dc.attentive_corr = true; dc.block_gated = true; dc.n_target_layers = 4;
        for (int i = 0; i < 4; ++i) dc.target_kv_layers[i] = tgt_layers[i];

        DFly2::Wire dw{};
        dw.trunk_h = decl_b(&builder, "trunk_h", RAD_F32, {bctx.max_tok, W.H}, RAD_BUF_PERSIST);
        REQUIRE_EQ(DFly2::declare_buffers(&builder, nm, g, dc, /*use_thead=*/true,
                                          false, 128, false, &dw), RAD_OK);
        DFly2 dfly{};
        REQUIRE_EQ(dfly.declare(&builder, nm, g, dc, 8, kv_full, w_tok, w_lm, "draft",
                                nullptr, nullptr, dw), RAD_OK);
        REQUIRE_EQ(builder.finish(), RAD_OK);

        const rad::Program& prog = builder.program();
        CHECK_EQ(prog.buffers[dw.hc_gu].decl.shape[1], W.hc_inter);
        CHECK_EQ(prog.buffers[dw.a_hc_ffn.x].decl.shape[1], W.hc_inter / 2);
        CHECK_EQ(dw.rope_cs, (rad_buf)0);
        for (size_t i = 1; i < prog.ops.size(); ++i)
            for (const auto& band : prog.ops[i].bands)
                CHECK(band.dom[RAD_DOMAIN_HOST].row != nullptr);
    }

    /* Part 1b: Uneven TP3 target lm_head fallback (use_thead=true, !vocab_head_sharded) (Round-2 P1-1):
     * Must still shard dlog to g.n_vocab (not g.n_vocab_all) and allocate dgath for all_gather! */
    {
        RadModelMeta meta{};
        meta.arch_id = "qwen4exp"; meta.n_layers = 8; meta.n_embd = W.H;
        meta.n_head = 6; meta.n_head_kv = 2; meta.head_dim = W.hd;
        meta.n_ff = 192; meta.n_vocab = 200;
        meta.rms_eps = W.eps; meta.rope_theta = W.theta;

        RadBuildCtx bctx{};
        bctx.rank = 2; bctx.world_size = 3;
        bctx.max_tok = 32; bctx.max_seqs = 2; bctx.max_ctx = (int)max_ctx;
        bctx.max_spec = (int)(block - 1); bctx.kv_dtype = RAD_F32;

        rad::Builder builder(reg, meta, bctx);
        builder.set_instances(false);
        using namespace rad::arch;
        Names nm;
        Geom g{};
        g.world = 3; g.rank = 2; g.attn_world = 3; g.attn_rank = 2;
        g.n_layer = W.n_layer; g.n_embd = W.H;
        g.n_head = 2; g.n_head_all = 6;
        g.n_head_kv = 1; g.n_head_kv_all = 2;
        g.head_dim = W.hd;
        g.n_ff = 64; g.n_ff_all = 192;
        g.n_vocab = 56; g.n_vocab_all = 200; g.vocab_off = 144;
        g.eps = W.eps; g.theta = W.theta; g.rope_scale = 1.0f;
        g.max_tok = bctx.max_tok; g.max_seqs = 2; g.max_ctx = max_ctx; g.max_spec = block - 1;
        g.act_dtype = RAD_F32; g.dtype = "f32"; g.kv_dtype = "f32"; g.w_bf16 = true;
        CHECK(!DFly2::head_sharded(g));

        RadKVGroupDecl kvd{};
        kvd.kind = RAD_KV_FULL; kvd.dtype = RAD_F32;
        kvd.n_head_kv = g.n_head_kv; kvd.head_dim = g.head_dim;
        const rad_kvgroup kv_full = builder.decl_kv_group("kv_full", &kvd);
        for (int i = 0; i < 4; ++i) REQUIRE_EQ(builder.bind_layer_kv(tgt_layers[i], kv_full), RAD_OK);

        const rad_weight w_tok = decl_w(&builder, "token_embd.weight", RAD_F32,
                                        {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW,
                                        grp_layer(0));
        const rad_weight w_lm = decl_w(&builder, "output.weight", RAD_F32,
                                       {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW,
                                       grp_layer(0));
        REQUIRE(w_tok && w_lm);
        REQUIRE_EQ(rad_weight_shard_span(&builder, w_tok, g.vocab_off, g.vocab_off + g.n_vocab), RAD_OK);
        REQUIRE_EQ(rad_weight_shard_span(&builder, w_lm, g.vocab_off, g.vocab_off + g.n_vocab), RAD_OK);

        DFly2::Config dc{};
        dc.block = block; dc.n_rot = W.rot; dc.max_block_slots = W.max_slots;
        dc.hc_inter = 192;
        dc.kv_block = bs; dc.qsa_topk = 0;
        dc.wadd = W.wadd; dc.mtp_fusion = true; dc.hidden_correction = true;
        dc.attentive_corr = true; dc.block_gated = true; dc.n_target_layers = 4;
        for (int i = 0; i < 4; ++i) dc.target_kv_layers[i] = tgt_layers[i];

        DFly2::Wire dw{};
        dw.trunk_h = decl_b(&builder, "trunk_h", RAD_F32, {bctx.max_tok, W.H}, RAD_BUF_PERSIST);
        REQUIRE_EQ(DFly2::declare_buffers(&builder, nm, g, dc, /*use_thead=*/true,
                                          false, 128, false, &dw), RAD_OK);
        DFly2 dfly{};
        REQUIRE_EQ(dfly.declare(&builder, nm, g, dc, 8, kv_full, w_tok, w_lm, "draft",
                                nullptr, nullptr, dw), RAD_OK);
        REQUIRE_EQ(builder.finish(), RAD_OK);

        const rad::Program& prog = builder.program();
        CHECK_EQ(prog.buffers[dw.dlog].decl.shape[1], g.n_vocab);
        CHECK(dw.dgath != (rad_buf)0);
        CHECK(dfly.dhead.topk.sharded);
    }

    reg.close();

    /* Part 2: Shifted M-RoPE rope_pos (+17 != positions) exact oracle match + step guards! */
    run_e2e_dfly2_case("kernels/libref.so", RAD_F32, /*S=*/2, /*use_qsa=*/false,
                       /*use_dedicated_bf16_head=*/false, nullptr, /*rope_pos_offset=*/17,
                       /*check_step_guards=*/true);
}

}  /* namespace */

RAD_TEST_MAIN()
