/* kv_i4r_test.cpp -- the rotated int4 and int6 KV caches' format (abi/rad_kv_i4r.h), on the host.
 *
 * The codec is header-only and shared by libref, libavx and the libr4d selftest, so it is tested
 * here once: the rotation is orthogonal and its own inverse's transpose, a code means
 * (c + 0.5) * scale, the scale search never loses to the plain absmax scale, the error is bounded
 * relative to the head's energy, and a few large channels (keys' outliers) cost the rotated cache
 * little while they cost an unrotated int4 cache most of its precision. The error statistics the
 * report quotes are printed (RAD_I4R_STATS=1), against the int8 cache's on the same rows.
 *
 * Attention through the cache (rotate the query, read levels, un-rotate the output) is libref's and
 * is held to a float reference in ref_test.cpp; the row layout and the cache sizing are held in
 * arch_test.cpp and mem_test.cpp's terms below (rad_kv_row_elems). */
#include "rad_test.h"
#include "rad_builder.h"
#include "rad_kv_i4r.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

/* A Gaussian head, optionally with `nout` channels `big` times larger (and a shared offset `bias`
 * on them), as keys carry them. */
std::vector<float> head(std::mt19937& g, int n, int nout = 0, float big = 1.0f, float bias = 0.0f) {
    std::normal_distribution<float> N(0.0f, 1.0f);
    std::vector<float> x((size_t)n);
    for (int i = 0; i < n; ++i) x[(size_t)i] = N(g);
    for (int k = 0; k < nout; ++k) {
        const int c = (k * 37 + 3) % n;
        x[(size_t)c] = x[(size_t)c] * big + bias;
    }
    return x;
}

/* One head through a row and back, in the model's basis, at 4 or 6 bits. */
std::vector<float> roundtrip(const std::vector<float>& x, int half = 0, int bits = 4) {
    const int n = (int)x.size();
    std::vector<uint8_t> row((size_t)rad_kvr_row_bytes(n, bits), 0xAB);
    rad_kvr_put(row.data(), n, bits, half, x.data());
    std::vector<float> y((size_t)n);
    rad_kvr_get(row.data(), n, bits, half, y.data());
    return y;
}

double sq(const std::vector<float>& a) {
    double s = 0;
    for (float v : a) s += (double)v * v;
    return s;
}
double sqerr(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    return s;
}

/* The int8 cache's round trip (kv_store_i8's rule), for comparison. */
std::vector<float> i8_roundtrip(const std::vector<float>& x) {
    float am = 0;
    for (float v : x) am = std::fmax(am, std::fabs(v));
    const float sc = rad_f16_to_f32(rad_f32_to_f16(std::fmin(am / 127.0f, 515.0f)));
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float r = sc > 0 ? std::nearbyint(x[i] / sc) : 0.0f;
        y[i] = std::fmin(std::fmax(r, -127.0f), 127.0f) * sc;
    }
    return y;
}
/* An unrotated int4 head (midrise, absmax / 7.5): what the rotation buys. */
std::vector<float> plain4_roundtrip(const std::vector<float>& x) {
    float am = 0;
    for (float v : x) am = std::fmax(am, std::fabs(v));
    const float sc = rad_f16_to_f32(rad_f32_to_f16(am / 7.5f));
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        y[i] = sc > 0 ? rad_kv_i4r_level(rad_kv_i4r_code_of(x[i], sc, 1.0f / sc), sc) : 0.0f;
    return y;
}

}  /* namespace */

TEST(row_is_head_dim_plus_four_bytes_and_the_dtype_is_a_byte_row) {
    CHECK_EQ(rad_kv_row_elems(RAD_I4R, 256), (int64_t)260);
    CHECK_EQ(rad_kv_row_elems(RAD_I4R, 128), (int64_t)132);
    CHECK_EQ(rad_kv_row_elems(RAD_I8, 256), (int64_t)516);
    CHECK_EQ(rad_kv_row_elems(RAD_BF16, 256), (int64_t)512);
    CHECK_EQ(rad_dtype_bytes(RAD_I4R, 260), (int64_t)260);
    CHECK(std::strcmp(rad_dtype_name(RAD_I4R), "i4r") == 0);
    CHECK_EQ(rad_dtype_parse("i4r"), (uint32_t)RAD_I4R);
    /* Flash-Next at four ranks: 13 attention layers of one KV head at head_dim 256. A token costs
     * 13 * 260 bytes against the int8 cache's 13 * 516, 1.98x; with the QSA indexer's bf16 keys
     * (0.81 KiB a token, unchanged) the whole token is 7.36 -> 4.11 KiB, 1.79x. */
    const double i8_tok = 13.0 * 516, i4r_tok = 13.0 * 260, idx = 0.8125 * 1024;
    CHECK_NEAR((i8_tok + idx) / (i4r_tok + idx), 1.79, 0.01);
    CHECK(rad_kv_i4r_hd_ok(512) && rad_kv_i4r_hd_ok(256) && rad_kv_i4r_hd_ok(64) && rad_kv_i4r_hd_ok(32));
    CHECK(!rad_kv_i4r_hd_ok(96) && !rad_kv_i4r_hd_ok(1024) && !rad_kv_i4r_hd_ok(16));
}

TEST(the_rotation_is_orthogonal_and_inverts) {
    std::mt19937 g(1);
    for (int n : { 32, 64, 128, 256, 512 }) {
        std::vector<float> x = head(g, n, 3, 20.0f, 5.0f), y = x;
        rad_kv_i4r_fwd(y.data(), n);
        /* |R x| = |x| */
        CHECK_NEAR(sq(y) / sq(x), 1.0, 1e-5);
        rad_kv_i4r_inv(y.data(), n);
        CHECK(sqerr(x, y) / sq(x) < 1e-11);
        /* q . k = (R q) . (R k) */
        std::vector<float> q = head(g, n), k = head(g, n, 2, 30.0f), rq = q, rk = k;
        rad_kv_i4r_fwd(rq.data(), n);
        rad_kv_i4r_fwd(rk.data(), n);
        double d0 = 0, d1 = 0;
        for (int i = 0; i < n; ++i) { d0 += (double)q[i] * k[i]; d1 += (double)rq[i] * rk[i]; }
        CHECK_NEAR(d1, d0, 1e-4 * std::sqrt(sq(q) * sq(k)));
    }
    /* A constant head (a shared bias over the channels) is one Walsh function: H alone would put
     * it all in one coefficient, D spreads it. */
    std::vector<float> c(256, 1.0f);
    rad_kv_i4r_fwd(c.data(), 256);
    float am = 0;
    for (float v : c) am = std::fmax(am, std::fabs(v));
    CHECK(am < 4.0f);   /* sqrt(256) = 16 without the signs */
}

TEST(a_code_is_c_plus_a_half_times_the_scale_and_nibbles_pack_low_first) {
    uint8_t codes[2] = { 0, 0 };
    /* y = [-7.5, 7.5, 0.25, -0.25] at scale 1: codes -8, 7, 0, -1 */
    const float s = 1.0f;
    const int c0 = rad_kv_i4r_code_of(-7.5f, s, 1.0f), c1 = rad_kv_i4r_code_of(7.5f, s, 1.0f);
    const int c2 = rad_kv_i4r_code_of(0.25f, s, 1.0f), c3 = rad_kv_i4r_code_of(-0.25f, s, 1.0f);
    CHECK_EQ(c0, -8); CHECK_EQ(c1, 7); CHECK_EQ(c2, 0); CHECK_EQ(c3, -1);
    CHECK_EQ(rad_kv_i4r_code_of(100.0f, s, 1.0f), 7);
    CHECK_EQ(rad_kv_i4r_code_of(-100.0f, s, 1.0f), -8);
    codes[0] = (uint8_t)((c0 & 15) | ((c1 & 15) << 4));
    codes[1] = (uint8_t)((c2 & 15) | ((c3 & 15) << 4));
    CHECK_EQ((int)codes[0], 0x78);
    CHECK_EQ((int)codes[1], 0xF0);
    CHECK_EQ(rad_kv_i4r_code(codes, 0), -8);
    CHECK_EQ(rad_kv_i4r_code(codes, 1), 7);
    CHECK_EQ(rad_kv_i4r_code(codes, 2), 0);
    CHECK_EQ(rad_kv_i4r_code(codes, 3), -1);
    CHECK_EQ(rad_kv_i4r_level(-8, 2.0f), -15.0f);
    CHECK_EQ(rad_kv_i4r_level(7, 2.0f), 15.0f);
    CHECK_EQ(rad_kv_i4r_level(0, 2.0f), 1.0f);
}

TEST(the_row_layout_k_codes_v_codes_then_two_f16_scales) {
    std::mt19937 g(2);
    const int n = 64;
    std::vector<float> k = head(g, n), v = head(g, n, 0, 1.0f);
    for (float& x : v) x *= 3.0f;
    std::vector<uint8_t> row((size_t)n + 4, 0);
    rad_kv_i4r_put(row.data(), n, 0, k.data());
    const std::vector<uint8_t> after_k = row;
    rad_kv_i4r_put(row.data(), n, 1, v.data());
    /* V's put leaves K's codes and scale alone. */
    CHECK(std::memcmp(row.data(), after_k.data(), (size_t)n / 2) == 0);
    CHECK(std::memcmp(row.data() + n, after_k.data() + n, 2) == 0);
    /* The scales sit after the codes, K's first, as f16; V's is about three times K's. */
    const float ks = rad_kv_i4r_scale(row.data(), n, 0), vs = rad_kv_i4r_scale(row.data(), n, 1);
    uint16_t kh, vh;
    std::memcpy(&kh, row.data() + n, 2);
    std::memcpy(&vh, row.data() + n + 2, 2);
    CHECK_EQ(ks, rad_f16_to_f32(kh));
    CHECK_EQ(vs, rad_f16_to_f32(vh));
    CHECK(ks > 0 && vs / ks > 1.5f && vs / ks < 6.0f);
}

TEST(all_zero_head_stores_zero_scale_and_reads_zeros) {
    std::vector<float> z(256, 0.0f);
    std::vector<uint8_t> row(260, 0x55);
    rad_kv_i4r_put(row.data(), 256, 1, z.data());
    CHECK_EQ(rad_kv_i4r_scale(row.data(), 256, 1), 0.0f);
    for (int i = 128; i < 256; ++i) CHECK_EQ((int)row[(size_t)i], 0);
    std::vector<float> y(256);
    rad_kv_i4r_get(row.data(), 256, 1, y.data());
    CHECK_EQ(sq(y), 0.0);
}

TEST(huge_heads_clamp_the_scale_and_stay_finite_in_f16) {
    std::mt19937 g(3);
    std::vector<float> x = head(g, 256);
    for (float& v : x) v *= 30000.0f;
    std::vector<uint8_t> row(260, 0);
    rad_kv_i4r_put(row.data(), 256, 0, x.data());
    const float s = rad_kv_i4r_scale(row.data(), 256, 0);
    CHECK(s <= 8192.0f);
    CHECK(std::isfinite(7.5f * s) && 7.5f * s < 65504.0f);
}

/* The search's first candidate is absmax / 7.5, so the chosen scale's error is never above it. */
TEST(the_scale_search_never_loses_to_absmax) {
    std::mt19937 g(4);
    for (int t = 0; t < 200; ++t) {
        std::vector<float> y = head(g, 256, t % 5, 1.0f + (float)(t % 7) * 4.0f);
        rad_kv_i4r_fwd(y.data(), 256);
        uint8_t codes[128];
        const float s = rad_f16_to_f32(rad_kv_i4r_quant(y.data(), 256, codes));
        double e = 0, e0 = 0;
        float am = 0;
        for (float v : y) am = std::fmax(am, std::fabs(v));
        const float s0 = rad_f16_to_f32(rad_kv_i4r_scale_of(am, 0));
        for (int i = 0; i < 256; ++i) {
            const double d = rad_kv_i4r_level(rad_kv_i4r_code(codes, i), s) - y[(size_t)i];
            const double d0 = rad_kv_i4r_level(rad_kv_i4r_code_of(y[(size_t)i], s0, 1.0f / s0), s0) - y[(size_t)i];
            e += d * d;
            e0 += d0 * d0;
        }
        CHECK(e <= e0 * (1.0 + 1e-6));
    }
}

/* The quantiser is a pure function of its input: the same bytes every time, whatever the row held
 * before. */
TEST(the_store_is_deterministic) {
    std::mt19937 g(5);
    std::vector<float> x = head(g, 256, 4, 25.0f);
    std::vector<uint8_t> a(260, 0x00), b(260, 0xFF);
    rad_kv_i4r_put(a.data(), 256, 0, x.data());
    rad_kv_i4r_put(b.data(), 256, 0, x.data());
    CHECK(std::memcmp(a.data(), b.data(), 128) == 0);
    CHECK(std::memcmp(a.data() + 256, b.data() + 256, 2) == 0);
}

/* The error bounds: relative mean square error over many heads, per kind of head. A 4-bit code of
 * a Gaussian at the best uniform step has about 1.2% (midrise, 16 levels); the int8 cache 0.005%.
 * Large channels raise an unrotated int4 head's error tenfold and more; the rotated one's barely
 * moves, and stays within its bound on every single head. */
TEST(error_bounds_random_and_outlier_heads) {
    std::mt19937 g(6);
    struct Kind { const char* name; int nout; float big; float bias; double bound_mean, bound_max; };
    const Kind kinds[] = {
        { "gaussian",                          0,  1.0f, 0.0f, 0.0125, 0.025 },
        { "4 channels x12 (keys' outliers)",   4, 12.0f, 0.0f, 0.0125, 0.032 },
        { "4 channels x12 + offset 8",         4, 12.0f, 8.0f, 0.0125, 0.032 },
        { "1 channel x40",                     1, 40.0f, 0.0f, 0.0125, 0.032 },
        { "16 channels x6",                   16,  6.0f, 0.0f, 0.0125, 0.032 },
    };
    const bool print = std::getenv("RAD_I4R_STATS") != nullptr;
    for (const Kind& k : kinds) {
        double e4r = 0, e4 = 0, e8 = 0, en = 0, worst = 0;
        for (int t = 0; t < 400; ++t) {
            const std::vector<float> x = head(g, 256, k.nout, k.big, k.bias);
            const double nx = sq(x);
            const double a = sqerr(x, roundtrip(x));
            e4r += a;
            e4  += sqerr(x, plain4_roundtrip(x));
            e8  += sqerr(x, i8_roundtrip(x));
            en  += nx;
            worst = std::fmax(worst, a / nx);
        }
        const double r4r = e4r / en, r4 = e4 / en, r8 = e8 / en;
        if (print)
            std::printf("  %-34s relMSE i4r %.3e (worst head %.3e)  int4 unrotated %.3e  i8 %.3e\n",
                        k.name, r4r, worst, r4, r8);
        CHECK(r4r < k.bound_mean);
        CHECK(worst < k.bound_max);
        CHECK(r8 < 2e-3);
        /* Outliers: the rotation must beat the unrotated int4 cache by a wide margin. */
        if (k.nout > 0 && k.big >= 12.0f) CHECK(r4 > 4.0 * r4r);
    }
}

/* What attention sees: q . k through the cache against q . k exact, over a head's worth of keys.
 * The score error is the key's error projected on q, so its spread is |q| * rms(error); with the
 * rotation it does not depend on whether q points at the outlier channels. */
TEST(score_error_is_isotropic_under_outlier_keys) {
    std::mt19937 g(7);
    const int n = 256;
    double e_out = 0, e_in = 0, cnt = 0;
    for (int t = 0; t < 300; ++t) {
        const std::vector<float> k = head(g, n, 4, 12.0f);
        const std::vector<float> kq = roundtrip(k);
        /* q along an outlier channel, and q random */
        std::vector<float> qo((size_t)n, 0.0f);
        qo[3] = 1.0f;
        std::vector<float> qr = head(g, n);
        const double nr = std::sqrt(sq(qr));
        double so = 0, sr = 0;
        for (int i = 0; i < n; ++i) {
            so += (double)qo[(size_t)i] * ((double)kq[(size_t)i] - k[(size_t)i]);
            sr += (double)qr[(size_t)i] / nr * ((double)kq[(size_t)i] - k[(size_t)i]);
        }
        e_out += so * so;
        e_in  += sr * sr;
        cnt += 1;
    }
    const double r = std::sqrt(e_out / e_in);
    if (std::getenv("RAD_I4R_STATS"))
        std::printf("  score error along an outlier channel / along a random direction: %.3f\n", r);
    CHECK(r > 0.6 && r < 1.6);
}

/* The ablation (RADIANCE_KV_I4R_ROTATE): attention through the cache stored plain, with K rotated
 * only, and with K and V rotated, against exact attention, on random K/V and on K/V with a few large
 * channels (keys carry them per channel; values here get two). 2048 keys of head_dim 256, 32 queries
 * a case leaning on random keys so the softmax is peaked; the score scale 1/16. Reported: K and V
 * relative mean square error, the output's relative error, and KL(exact || cache) of the attention
 * weights. Rotating K must win on the outlier keys; the i8 cache is printed for scale. */
namespace {
struct Ablation { double k, v, out, kl; };
Ablation ablate(int rotk, int rotv, int i8, bool outliers, uint32_t seed, int bits = 4) {
    const int n = 256, N = 2048, Q = 32;
    std::mt19937 g(seed);
    std::normal_distribution<float> Nd(0.0f, 1.0f);
    std::vector<float> K((size_t)N * n), V((size_t)N * n), Kq(K.size()), Vq(V.size());
    for (int t = 0; t < N; ++t)
        for (int d = 0; d < n; ++d) {
            float k = Nd(g), v = Nd(g);
            if (outliers && (d == 3 || d == 131 || d == 70 || d == 198)) k = k * 12.0f + 8.0f;
            if (outliers && (d == 5 || d == 9)) v *= 8.0f;
            K[(size_t)t * n + d] = k;
            V[(size_t)t * n + d] = v;
        }
    double ek = 0, nk = 0, ev = 0, nv = 0;
    for (int t = 0; t < N; ++t) {
        std::vector<float> k(K.begin() + (size_t)t * n, K.begin() + (size_t)(t + 1) * n);
        std::vector<float> v(V.begin() + (size_t)t * n, V.begin() + (size_t)(t + 1) * n);
        std::vector<float> kq, vq;
        if (i8) { kq = i8_roundtrip(k); vq = i8_roundtrip(v); }
        else {
            std::vector<uint8_t> row((size_t)rad_kvr_row_bytes(n, bits));
            rad_kvr_put_rot(row.data(), n, bits, 0, k.data(), rotk);
            rad_kvr_put_rot(row.data(), n, bits, 1, v.data(), rotv);
            kq.resize(n); vq.resize(n);
            rad_kvr_get_mode(row.data(), n, bits, 0, kq.data(), rotk);
            rad_kvr_get_mode(row.data(), n, bits, 1, vq.data(), rotv);
        }
        std::copy(kq.begin(), kq.end(), Kq.begin() + (size_t)t * n);
        std::copy(vq.begin(), vq.end(), Vq.begin() + (size_t)t * n);
        ek += sqerr(k, kq); nk += sq(k); ev += sqerr(v, vq); nv += sq(v);
    }
    double eo = 0, no = 0, kl = 0;
    std::vector<double> p(N), pq(N);
    for (int q = 0; q < Q; ++q) {
        std::vector<float> qv(n);
        const int tk = (int)(g() % N);
        for (int d = 0; d < n; ++d)
            qv[d] = 0.5f * K[(size_t)tk * n + d] / ((outliers && (d == 3 || d == 131 || d == 70 || d == 198)) ? 12.0f : 1.0f) + Nd(g);
        double m = -1e300, mq = -1e300;
        for (int t = 0; t < N; ++t) {
            double a = 0, b = 0;
            for (int d = 0; d < n; ++d) { a += (double)qv[d] * K[(size_t)t * n + d]; b += (double)qv[d] * Kq[(size_t)t * n + d]; }
            p[t] = a / 16; pq[t] = b / 16; m = std::max(m, p[t]); mq = std::max(mq, pq[t]);
        }
        double z = 0, zq = 0;
        for (int t = 0; t < N; ++t) { p[t] = std::exp(p[t] - m); pq[t] = std::exp(pq[t] - mq); z += p[t]; zq += pq[t]; }
        for (int t = 0; t < N; ++t) { p[t] /= z; pq[t] /= zq; if (p[t] > 0) kl += p[t] * std::log(p[t] / std::max(pq[t], 1e-300)); }
        for (int d = 0; d < n; ++d) {
            double o = 0, oq = 0;
            for (int t = 0; t < N; ++t) { o += p[t] * V[(size_t)t * n + d]; oq += pq[t] * Vq[(size_t)t * n + d]; }
            eo += (o - oq) * (o - oq); no += o * o;
        }
    }
    return { ek / nk, ev / nv, std::sqrt(eo / no), kl / Q };
}
}  /* namespace */

TEST(ablation_plain_keys_only_and_full_rotation) {
    const bool print = std::getenv("RAD_I4R_STATS") != nullptr;
    for (int outl = 0; outl < 2; ++outl) {
        const Ablation i8 = ablate(0, 0, 1, outl, 11), plain = ablate(0, 0, 0, outl, 11),
                       konly = ablate(1, 0, 0, outl, 11), full = ablate(1, 1, 0, outl, 11),
                       plain6 = ablate(0, 0, 0, outl, 11, 6), full6 = ablate(1, 1, 0, outl, 11, 6);
        if (print) {
            std::printf("  %s K/V (2048 keys, head 256, 32 peaked queries):\n", outl ? "outlier" : "random");
            const struct { const char* n; Ablation a; } rows[] = {
                { "i8", i8 }, { "i6 plain", plain6 }, { "i6r K and V", full6 }, { "i4 plain", plain },
                { "i4r keys only", konly }, { "i4r K and V", full } };
            for (const auto& r : rows)
                std::printf("    %-14s K relMSE %.3e  V relMSE %.3e  out rel err %.3e  KL(attn) %.3e\n",
                            r.n, r.a.k, r.a.v, r.a.out, r.a.kl);
        }
        CHECK(i8.out < full.out);
        CHECK(full.out < 0.25);
        /* i6r sits between: 64 levels, about a sixteenth of i4r's mean square error, still above
         * the int8 cache's. */
        CHECK(i8.out < full6.out && full6.out < 0.5 * full.out);
        CHECK(full6.k < 0.12 * full.k && full6.v < 0.12 * full.v);
        CHECK(full6.kl < 0.25 * full.kl);
        if (!outl) CHECK(konly.out < 0.25 && plain.out < 0.25);
        if (outl) {
            /* Keys: the rotation takes the error from 14% to under 1% and the attention's KL by an
             * order of magnitude; values with large channels need their own rotation too. */
            CHECK(full.k < 0.1 * plain.k);
            CHECK(full.kl < 0.2 * plain.kl);
            CHECK(konly.kl < 0.2 * plain.kl);
            CHECK(full.out < konly.out && konly.out < plain.out);
            CHECK(full6.k < 0.1 * plain6.k && full6.out < plain6.out);
        }
    }
}

/* ---- the 6-bit width (i6r) ------------------------------------------------------------------ */

TEST(i6r_row_is_one_and_a_half_head_dims_plus_four_bytes) {
    CHECK_EQ(rad_kv_row_elems(RAD_I6R, 256), (int64_t)388);
    CHECK_EQ(rad_kv_row_elems(RAD_I6R, 64), (int64_t)100);
    CHECK_EQ(rad_kvr_row_bytes(256, 6), (int64_t)388);
    CHECK_EQ(rad_kvr_row_bytes(256, 4), (int64_t)260);
    CHECK_EQ(rad_dtype_bytes(RAD_I6R, 388), (int64_t)388);
    CHECK(std::strcmp(rad_dtype_name(RAD_I6R), "i6r") == 0);
    CHECK_EQ(rad_dtype_parse("i6r"), (uint32_t)RAD_I6R);
    CHECK_EQ(rad_kvr_bits(RAD_I6R), 6);
    CHECK_EQ(rad_kvr_bits(RAD_I4R), 4);
    CHECK_EQ(rad_kvr_bits(RAD_I8), 0);
    /* The row: nibbles of K and V where i4r's codes are, then the high pairs, then the scales. */
    CHECK_EQ(rad_kvr_lo_off(256, 1), (int64_t)128);
    CHECK_EQ(rad_kvr_hi_off(256, 0), (int64_t)256);
    CHECK_EQ(rad_kvr_hi_off(256, 1), (int64_t)320);
    CHECK_EQ(rad_kvr_scale_off(256, 6, 0), (int64_t)384);
    CHECK_EQ(rad_kvr_scale_off(256, 6, 1), (int64_t)386);
    CHECK_EQ(rad_kvr_scale_off(256, 4, 1), (int64_t)258);
    /* Flash-Next at four ranks (13 attention layers of one KV head at 256, the indexer's bf16 keys
     * 0.81 KiB a token): 7.36 KiB a token at i8, 5.74 at i6r, 4.11 at i4r: i6r holds 1.28x i8's
     * tokens, i4r 1.79x. */
    const double idx = 0.8125 * 1024, i8_tok = 13.0 * 516 + idx, i6r_tok = 13.0 * 388 + idx;
    CHECK_NEAR(i8_tok / i6r_tok, 1.28, 0.01);
    CHECK_NEAR(i6r_tok / 1024.0, 5.74, 0.01);
}

/* A 6-bit code is its nibble in the low plane and its top two bits in its chunk's high-pair word:
 * element d of a chunk at byte (d % 8) / 2, bit 4 ((d / 8) % 2) + 2 (d % 2). */
TEST(i6r_codes_pack_nibbles_then_high_pairs_and_read_back) {
    const int n = 64;
    /* Every code of -32..31 at some element, twice over, through the quantiser at scale 1. */
    std::vector<float> y((size_t)n);
    for (int d = 0; d < n; ++d) y[(size_t)d] = (float)((d * 17) % 64 - 32) + 0.5f;
    uint8_t lo[32], hi[16];
    std::memset(lo, 0xEE, sizeof lo);
    std::memset(hi, 0xEE, sizeof hi);
    const uint16_t sh = rad_kvr_quant(y.data(), n, 6, lo, hi);
    const float s = rad_f16_to_f32(sh);
    CHECK_EQ(s, 1.0f);   /* the absmax 31.5 over 31.5: the first candidate, exact */
    for (int d = 0; d < n; ++d) {
        const int c = (d * 17) % 64 - 32;
        CHECK_EQ(rad_kvr_code_at(lo, hi, 6, d), c);
        CHECK_EQ((lo[d / 2] >> (4 * (d % 2))) & 15, c & 15);
        CHECK_EQ((hi[4 * (d / 16) + (d % 8) / 2] >> (4 * ((d / 8) % 2) + 2 * (d % 2))) & 3,
                 (c >> 4) & 3);
    }
    /* The range: -32 and 31 at the ends, clamped beyond. */
    CHECK_EQ(rad_kvr_code_of(-31.5f, 1.0f, 1.0f, 6), -32);
    CHECK_EQ(rad_kvr_code_of(31.5f, 1.0f, 1.0f, 6), 31);
    CHECK_EQ(rad_kvr_code_of(1000.0f, 1.0f, 1.0f, 6), 31);
    CHECK_EQ(rad_kvr_code_of(-1000.0f, 1.0f, 1.0f, 6), -32);
    CHECK_EQ(rad_kvr_code_of(1000.0f, 1.0f, 1.0f, 4), 7);
}

TEST(i6r_halves_and_scales_keep_to_their_bytes) {
    std::mt19937 g(12);
    const int n = 128;
    std::vector<float> k = head(g, n, 2, 10.0f), v = head(g, n);
    std::vector<uint8_t> row((size_t)rad_kvr_row_bytes(n, 6), 0);
    rad_kvr_put(row.data(), n, 6, 0, k.data());
    const std::vector<uint8_t> after_k = row;
    rad_kvr_put(row.data(), n, 6, 1, v.data());
    /* V's put leaves K's nibbles, K's high pairs and K's scale alone. */
    CHECK(std::memcmp(row.data(), after_k.data(), (size_t)n / 2) == 0);
    CHECK(std::memcmp(row.data() + n, after_k.data() + n, (size_t)n / 4) == 0);
    CHECK(std::memcmp(row.data() + n * 3 / 2, after_k.data() + n * 3 / 2, 2) == 0);
    /* The same bytes whatever the row held. */
    std::vector<uint8_t> other(row.size(), 0xFF);
    rad_kvr_put(other.data(), n, 6, 0, k.data());
    rad_kvr_put(other.data(), n, 6, 1, v.data());
    CHECK(other == row);
    /* An all-zero head: zero scale, zero codes. */
    std::vector<float> z((size_t)n, 0.0f), back((size_t)n);
    rad_kvr_put(row.data(), n, 6, 1, z.data());
    CHECK_EQ(rad_kvr_scale(row.data(), n, 6, 1), 0.0f);
    rad_kvr_get(row.data(), n, 6, 1, back.data());
    CHECK_EQ(sq(back), 0.0);
}

TEST(i6r_huge_heads_clamp_the_scale_and_stay_finite_in_f16) {
    std::mt19937 g(13);
    std::vector<float> x = head(g, 256);
    for (float& v : x) v *= 30000.0f;
    std::vector<uint8_t> row(388, 0);
    rad_kvr_put(row.data(), 256, 6, 0, x.data());
    const float s = rad_kvr_scale(row.data(), 256, 6, 0);
    CHECK(s <= 2048.0f);
    CHECK(std::isfinite(31.5f * s) && 31.5f * s < 65504.0f);
}

/* As at 4 bits, the first candidate is the absmax's scale, so the search never loses to it. */
TEST(i6r_scale_search_never_loses_to_absmax) {
    std::mt19937 g(14);
    for (int t = 0; t < 200; ++t) {
        std::vector<float> y = head(g, 256, t % 5, 1.0f + (float)(t % 7) * 4.0f);
        rad_kv_i4r_fwd(y.data(), 256);
        uint8_t lo[128], hi[64];
        const float s = rad_f16_to_f32(rad_kvr_quant(y.data(), 256, 6, lo, hi));
        float am = 0;
        for (float v : y) am = std::fmax(am, std::fabs(v));
        const float s0 = rad_f16_to_f32(rad_kvr_scale_of(am, 6, 0));
        double e = 0, e0 = 0;
        for (int i = 0; i < 256; ++i) {
            const double d = rad_kvr_level(rad_kvr_code_at(lo, hi, 6, i), s) - y[(size_t)i];
            const double d0 = rad_kvr_level(rad_kvr_code_of(y[(size_t)i], s0, 1.0f / s0, 6), s0) - y[(size_t)i];
            e += d * d;
            e0 += d0 * d0;
        }
        CHECK(e <= e0 * (1.0 + 1e-6));
    }
}

/* The error bounds at 6 bits: a 64-level midrise code of a Gaussian at its best step has about
 * 0.075%; keys' outlier channels leave the rotated head's error where it was (the rotation makes
 * every head near-Gaussian), and it stays between i8's and i4r's on every kind of head. */
TEST(i6r_error_bounds_random_and_outlier_heads) {
    std::mt19937 g(15);
    struct Kind { const char* name; int nout; float big; float bias; };
    const Kind kinds[] = {
        { "gaussian",                          0,  1.0f, 0.0f },
        { "4 channels x12 (keys' outliers)",   4, 12.0f, 0.0f },
        { "4 channels x12 + offset 8",         4, 12.0f, 8.0f },
        { "1 channel x40",                     1, 40.0f, 0.0f },
        { "16 channels x6",                   16,  6.0f, 0.0f },
    };
    const bool print = std::getenv("RAD_I4R_STATS") != nullptr;
    for (const Kind& k : kinds) {
        double e6 = 0, e4 = 0, e8 = 0, en = 0, worst = 0;
        for (int t = 0; t < 400; ++t) {
            const std::vector<float> x = head(g, 256, k.nout, k.big, k.bias);
            const double nx = sq(x);
            const double a = sqerr(x, roundtrip(x, 0, 6));
            e6 += a;
            e4 += sqerr(x, roundtrip(x, 0, 4));
            e8 += sqerr(x, i8_roundtrip(x));
            en += nx;
            worst = std::fmax(worst, a / nx);
        }
        const double r6 = e6 / en, r4 = e4 / en, r8 = e8 / en;
        if (print)
            std::printf("  %-34s relMSE i6r %.3e (worst head %.3e)  i4r %.3e  i8 %.3e\n",
                        k.name, r6, worst, r4, r8);
        CHECK(r6 < 1.0e-3);
        CHECK(worst < 2.0e-3);
        CHECK(r6 < 0.1 * r4);
    }
}

/* ---- Phase 1 (v3.2.0): WHT-512 normative ABI compatibility & golden regression checks ---- */

TEST(wht512_frozen_signs_and_hd_le_256_zero_drift) {
    /* 1. Words 0..7 are frozen forever for HD <= 256; words 0..15 match exact splitmix64
     *    starting from seed 0x4934524b56313234ULL ("I4RKV124"), emitting lo32 then hi32 per step. */
    static const uint32_t kFrozen0to7[8] = {
        0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
        0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
    };
    for (int i = 0; i < 8; ++i) CHECK_EQ(RAD_KV_I4R_SIGNS[i], kFrozen0to7[i]);

    uint64_t s = 0x4934524b56313234ULL;
    for (int step = 0; step < 8; ++step) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        CHECK_EQ(RAD_KV_I4R_SIGNS[2 * step + 0], (uint32_t)(z & 0xffffffffu));
        CHECK_EQ(RAD_KV_I4R_SIGNS[2 * step + 1], (uint32_t)((z >> 32) & 0xffffffffu));
    }

    /* 2. Frozen FNV-1a byte hashes of rad_kvr_put_rot outputs at HD in {32, 64, 128, 256}
     *    captured directly from pre-WHT-512 origin/main (bit-exact zero drift). */
    auto sm64 = [](uint64_t* st) -> uint64_t {
        uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    auto fnv1a = [](const uint8_t* p, size_t n) -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
        return h;
    };

    struct GoldenHash { int bits; int hd; int64_t bytes; uint64_t fnv; };
    const GoldenHash goldens[] = {
        { 4,  32,  36, 0xc5fc8aef46073760ULL },
        { 4,  64,  68, 0xc47cc11974ebd0fbULL },
        { 4, 128, 132, 0x302b0a123ce790d7ULL },
        { 4, 256, 260, 0x15cc045fca577697ULL },
        { 6,  32,  52, 0x4764b3f1f54fa72bULL },
        { 6,  64, 100, 0xea899ac723c83f84ULL },
        { 6, 128, 196, 0x3a6eb1c8618b3304ULL },
        { 6, 256, 388, 0x703e11a3f6a587e2ULL },
    };
    for (const GoldenHash& g : goldens) {
        CHECK_EQ(rad_kvr_row_bytes(g.hd, g.bits), g.bytes);
        uint64_t st = 0x123456789abcdef0ULL ^ ((uint64_t)g.bits << 16) ^ (uint64_t)g.hd;
        std::vector<float> k((size_t)g.hd), v((size_t)g.hd);
        for (int i = 0; i < g.hd; ++i) {
            const int ik = (int)(sm64(&st) & 0x1FFu) - 256;
            const int iv = (int)(sm64(&st) & 0x1FFu) - 256;
            k[(size_t)i] = (float)ik * 0.015625f + (i == 3 ? 18.5f : 0.0f);
            v[(size_t)i] = (float)iv * 0.015625f + (i == 7 ? -11.25f : 0.0f);
        }
        std::vector<uint8_t> row((size_t)g.bytes, 0);
        rad_kvr_put_rot(row.data(), g.hd, g.bits, 0, k.data(), 1);
        rad_kvr_put_rot(row.data(), g.hd, g.bits, 1, v.data(), 1);
        CHECK_EQ(fnv1a(row.data(), row.size()), g.fnv);
    }
}

TEST(wht512_orthogonality_determinism_isotropy_odd_slot_and_old_reader) {
    /* 1. Row byte geometry & invariant row_bytes % 8 == 4 for ALL HD >= 32, bits in {4, 6}. */
    CHECK_EQ(RAD_KV_I4R_MAX_HD, 512);
    CHECK_EQ(rad_kvr_row_bytes(512, 4), (int64_t)516);
    CHECK_EQ(rad_kvr_row_bytes(512, 6), (int64_t)772);
    CHECK_EQ(rad_kv_row_elems(RAD_I4R, 512), (int64_t)516);
    CHECK_EQ(rad_kv_row_elems(RAD_I6R, 512), (int64_t)772);
    CHECK_EQ(rad_kvr_lo_off(512, 1), (int64_t)256);
    CHECK_EQ(rad_kvr_hi_off(512, 0), (int64_t)512);
    CHECK_EQ(rad_kvr_hi_off(512, 1), (int64_t)640);
    CHECK_EQ(rad_kvr_scale_off(512, 4, 0), (int64_t)512);
    CHECK_EQ(rad_kvr_scale_off(512, 4, 1), (int64_t)514);
    CHECK_EQ(rad_kvr_scale_off(512, 6, 0), (int64_t)768);
    CHECK_EQ(rad_kvr_scale_off(512, 6, 1), (int64_t)770);
    for (int bits : { 4, 6 })
        for (int hd : { 32, 64, 128, 256, 512 })
            CHECK_EQ(rad_kvr_row_bytes(hd, bits) % 8, (int64_t)4);

    /* 2. Direct upper-half sign-table verification (i = 0..511), exact orthogonality (R^T R = I
     *    with normative inv order: FWHT -> * norm -> sign flip), and constant-head sign spreading
     *    at HD = 512. Also proves RAD_KV_I4R_SIGNS[8..15] are genuinely consumed for i in [256, 512). */
    for (int i = 0; i < 512; ++i) {
        CHECK_EQ(rad_kv_i4r_flip(i), (int)((RAD_KV_I4R_SIGNS[i >> 5] >> (i & 31)) & 1u));
    }
    {
        /* Impulse vector supported solely on [256..511]: compare rad_kv_i4r_fwd against a broken
         * version that erroneously wraps i to (i & 255) (reusing SIGNS[0..7]). Must differ! */
        std::vector<float> upper_ok(512, 0.0f), upper_wrapped(512, 0.0f);
        for (int i = 256; i < 512; ++i) upper_ok[(size_t)i] = upper_wrapped[(size_t)i] = 1.0f;
        rad_kv_i4r_fwd(upper_ok.data(), 512);
        for (int i = 256; i < 512; ++i)
            if (rad_kv_i4r_flip(i & 255)) upper_wrapped[(size_t)i] = -upper_wrapped[(size_t)i];
        rad_kv_i4r_wht(upper_wrapped.data(), 512);
        const float nrm512 = rad_kv_i4r_norm(512);
        for (int i = 0; i < 512; ++i) upper_wrapped[(size_t)i] *= nrm512;
        CHECK(sqerr(upper_ok, upper_wrapped) > 10.0);
    }
    std::mt19937 g(512);
    {
        std::vector<float> x = head(g, 512, 4, 20.0f, 5.0f), y = x;
        rad_kv_i4r_fwd(y.data(), 512);
        CHECK_NEAR(sq(y) / sq(x), 1.0, 1e-5);
        /* Explicit normative inverse check: FWHT -> * rad_kv_i4r_norm(512) -> sign flip. */
        std::vector<float> manual_inv = y;
        rad_kv_i4r_wht(manual_inv.data(), 512);
        const float nrm = rad_kv_i4r_norm(512);
        for (int i = 0; i < 512; ++i) {
            manual_inv[(size_t)i] *= nrm;
            if (rad_kv_i4r_flip(i)) manual_inv[(size_t)i] = -manual_inv[(size_t)i];
        }
        rad_kv_i4r_inv(y.data(), 512);
        CHECK(y == manual_inv);
        CHECK(sqerr(x, y) / sq(x) < 1e-11);

        std::vector<float> c(512, 1.0f);
        rad_kv_i4r_fwd(c.data(), 512);
        float am = 0.0f;
        for (float v : c) am = std::fmax(am, std::fabs(v));
        CHECK(am < 5.0f); /* sqrt(512) ~= 22.6 without the sign flips */
    }

    /* 3. Determinism & odd-slot addr % 8 == 4 alignment safety at HD = 512 (i4r & i6r). */
    for (int bits : { 4, 6 }) {
        const int64_t rb = rad_kvr_row_bytes(512, bits);
        const std::vector<float> k = head(g, 512, 4, 20.0f, 4.0f);
        const std::vector<float> v = head(g, 512, 2, 10.0f, -2.0f);
        std::vector<uint8_t> a((size_t)rb, 0x00), b((size_t)rb, 0xFF);
        rad_kvr_put_rot(a.data(), 512, bits, 0, k.data(), 1);
        rad_kvr_put_rot(a.data(), 512, bits, 1, v.data(), 1);
        rad_kvr_put_rot(b.data(), 512, bits, 0, k.data(), 1);
        rad_kvr_put_rot(b.data(), 512, bits, 1, v.data(), 1);
        CHECK(a == b);

        /* Allocate 4 contiguous slots aligned to 16 B -> slots 1 & 3 sit at addr % 8 == 4! */
        alignas(16) uint8_t slab[4 * 772];
        std::memset(slab, 0xA5, sizeof slab);
        CHECK_EQ(reinterpret_cast<uintptr_t>(slab) % 16, (uintptr_t)0);
        for (int slot = 0; slot < 4; ++slot) {
            uint8_t* rp = slab + (size_t)slot * (size_t)rb;
            CHECK_EQ(reinterpret_cast<uintptr_t>(rp) % 8, (uintptr_t)((slot & 1) ? 4 : 0));
            rad_kvr_put_rot(rp, 512, bits, 0, k.data(), 1);
            rad_kvr_put_rot(rp, 512, bits, 1, v.data(), 1);
            CHECK(std::memcmp(rp, a.data(), (size_t)rb) == 0);
            std::vector<float> k_out(512), v_out(512);
            rad_kvr_get_mode(rp, 512, bits, 0, k_out.data(), 1);
            rad_kvr_get_mode(rp, 512, bits, 1, v_out.data(), 1);
            const double bound = (bits == 6) ? 1.5e-3 : 2.5e-2;
            CHECK(sqerr(k, k_out) / sq(k) < bound);
            CHECK(sqerr(v, v_out) / sq(v) < bound);
        }
    }

    /* 4. Outlier isotropy at HD = 512 for BOTH i4r and i6r, with outliers in BOTH lower (<256)
     *    and upper (>=256, directly exercising RAD_KV_I4R_SIGNS[8..15]) halves! */
    {
        double e4_out = 0.0, e4_in = 0.0;
        double e6_out = 0.0, e6_in = 0.0;
        double e4r = 0.0, e4 = 0.0, e6r = 0.0, en = 0.0;
        for (int t = 0; t < 200; ++t) {
            std::vector<float> k = head(g, 512, 0, 1.0f, 0.0f);
            for (int c : { 3, 131, 259, 387 }) k[(size_t)c] = k[(size_t)c] * 12.0f + 6.0f;
            const std::vector<float> k4 = roundtrip(k, 0, 4);
            const std::vector<float> k6 = roundtrip(k, 0, 6);
            e4r += sqerr(k, k4);
            e6r += sqerr(k, k6);
            e4  += sqerr(k, plain4_roundtrip(k));
            en  += sq(k);

            /* Probe an upper-half outlier channel (259 >= 256) vs a random unit direction. */
            std::vector<float> qo(512, 0.0f);
            qo[259] = 1.0f;
            const std::vector<float> qr = head(g, 512);
            const double nr = std::sqrt(sq(qr));
            double s4o = 0.0, s4r = 0.0, s6o = 0.0, s6r = 0.0;
            for (int i = 0; i < 512; ++i) {
                const double d4 = (double)k4[(size_t)i] - k[(size_t)i];
                const double d6 = (double)k6[(size_t)i] - k[(size_t)i];
                s4o += (double)qo[(size_t)i] * d4;
                s4r += (double)qr[(size_t)i] / nr * d4;
                s6o += (double)qo[(size_t)i] * d6;
                s6r += (double)qr[(size_t)i] / nr * d6;
            }
            e4_out += s4o * s4o;
            e4_in  += s4r * s4r;
            e6_out += s6o * s6o;
            e6_in  += s6r * s6r;
        }
        const double r4 = std::sqrt(e4_out / e4_in);
        const double r6 = std::sqrt(e6_out / e6_in);
        CHECK(r4 > 0.6 && r4 < 1.6);
        CHECK(r6 > 0.6 && r6 < 1.6);
        CHECK(e4r / en < 0.013);
        CHECK(e6r / en < 1.0e-3);
        CHECK(e4 > 4.0 * e4r);
    }

    /* 5. Old-reader backward-safety check: a reader compiled with max HD = 256 cleanly rejects
     *    HD = 512 via the exact power-of-two range predicate (no OOB RAD_KV_I4R_SIGNS read). */
    auto old_reader_hd_ok = [](int64_t hd) -> int {
        constexpr int64_t kOldMaxHd = 256;
        return hd >= 32 && hd <= kOldMaxHd && (hd & (hd - 1)) == 0;
    };
    CHECK_EQ(old_reader_hd_ok(256), 1);
    CHECK_EQ(old_reader_hd_ok(512), 0);
    CHECK_EQ(rad_kv_i4r_hd_ok(512), 1);
    CHECK_EQ(rad_kv_i4r_hd_ok(1024), 0);
}

#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY — DO NOT UPSTREAM: Asymmetric 6/4-bit Hadamard-rotated KV (`i6-4r`, `RAD_I6_4R`). */
TEST(i64r_layout_roundtrip_odd_slot_zero_scale_and_isolation) {
    /* 1. Exact ABI row byte sizes across HD = 32..512 and odd-slot invariant (row % 8 == 4). */
    const int64_t hds[]  = { 32, 64, 128, 256, 512 };
    const int64_t rows[] = { 44, 84, 164, 324, 644 };
    for (int i = 0; i < 5; ++i) {
        CHECK_EQ(rad_kv_row_elems(RAD_I6_4R, hds[i]), rows[i]);
        CHECK_EQ(rad_kvr_row_bytes_dt(hds[i], RAD_I6_4R), rows[i]);
        CHECK_EQ(rad_dtype_bytes(RAD_I6_4R, rows[i]), rows[i]);
        CHECK_EQ(rows[i] % 8, (int64_t)4);
        CHECK_EQ(rad_kvr_scale_off_kv(hds[i], 6, 4, 0), hds[i] * 5 / 4);
        CHECK_EQ(rad_kvr_scale_off_kv(hds[i], 6, 4, 1), hds[i] * 5 / 4 + 2);
    }
    CHECK(std::strcmp(rad_dtype_name(RAD_I6_4R), "i6-4r") == 0);
    CHECK_EQ(rad_dtype_parse("i6-4r"), (uint32_t)RAD_I6_4R);
    CHECK_EQ(rad_dtype_parse("i64r"),  (uint32_t)RAD_I6_4R);
    /* Symmetric MLA helper must keep returning 0 for asymmetric i6-4r! */
    CHECK_EQ(rad_kvr_bits(RAD_I6_4R), 0);
    CHECK_EQ(rad_kvr_k_bits(RAD_I6_4R), 6);
    CHECK_EQ(rad_kvr_v_bits(RAD_I6_4R), 4);
    CHECK_EQ(rad_kvr_is_rot_kv(RAD_I6_4R), 1);

    /* 2. Exact byte-level isolation & cross-format parity:
     *    - K bytes ([0, HD/2) lo, [HD, HD+HD/4) hi, scale @ 5*HD/4) MUST match i6r K bytes identically.
     *    - V bytes ([HD/2, HD) lo, scale @ 5*HD/4+2) MUST match i4r V bytes identically.
     *    - Writing V must NEVER touch K's lo/hi/scale bytes; writing K must NEVER touch V's bytes.
     *    - Odd slots (addr % 8 == 4) roundtrip cleanly for all HD = 32..512 and all rot masks. */
    std::mt19937 g(6401);
    for (int i = 0; i < 5; ++i) {
        const int64_t hd = hds[i];
        const int64_t rb = rows[i];
        const std::vector<float> k = head(g, (int)hd, 3, 18.0f, 4.0f);
        const std::vector<float> v = head(g, (int)hd, 2, 10.0f, -2.0f);

        std::vector<uint8_t> r6((size_t)rad_kvr_row_bytes(hd, 6), 0xA5);
        std::vector<uint8_t> r4((size_t)rad_kvr_row_bytes(hd, 4), 0xA5);
        rad_kvr_put_rot(r6.data(), (int)hd, 6, 0, k.data(), 1);
        rad_kvr_put_rot(r4.data(), (int)hd, 4, 1, v.data(), 1);

        alignas(16) uint8_t slab[4 * 644];
        std::memset(slab, 0xCC, sizeof slab);
        for (int slot = 0; slot < 4; ++slot) {
            uint8_t* rp = slab + (size_t)slot * (size_t)rb;
            CHECK_EQ(reinterpret_cast<uintptr_t>(rp) % 8, (uintptr_t)((slot & 1) ? 4 : 0));
            /* Write K first, verify V's bytes stay sentinel 0xCC. */
            rad_kvr_put_rot_kv(rp, (int)hd, 6, 4, 0, k.data(), 1);
            for (int64_t b = hd / 2; b < hd; ++b) CHECK_EQ((int)rp[b], 0xCC);
            CHECK_EQ((int)rp[hd * 5 / 4 + 2], 0xCC);
            CHECK_EQ((int)rp[hd * 5 / 4 + 3], 0xCC);
            /* Write V next, verify K bytes match i6r K and V bytes match i4r V byte-for-byte. */
            rad_kvr_put_rot_kv(rp, (int)hd, 6, 4, 1, v.data(), 1);
            CHECK(std::memcmp(rp, r6.data(), (size_t)(hd / 2)) == 0);
            CHECK(std::memcmp(rp + hd / 2, r4.data() + hd / 2, (size_t)(hd / 2)) == 0);
            CHECK(std::memcmp(rp + hd, r6.data() + hd, (size_t)(hd / 4)) == 0);
            CHECK(std::memcmp(rp + hd * 5 / 4, r6.data() + hd * 3 / 2, 2) == 0);
            CHECK(std::memcmp(rp + hd * 5 / 4 + 2, r4.data() + hd + 2, 2) == 0);

            /* Roundtrip check: K has 6-bit precision (< 1.5e-3), V has 4-bit precision (< 2.5e-2). */
            std::vector<float> ko((size_t)hd), vo((size_t)hd);
            rad_kvr_get_mode_kv(rp, (int)hd, 6, 4, 0, ko.data(), 1);
            rad_kvr_get_mode_kv(rp, (int)hd, 6, 4, 1, vo.data(), 1);
            CHECK(sqerr(k, ko) / sq(k) < 1.5e-3);
            CHECK(sqerr(v, vo) / sq(v) < 2.5e-2);
        }

        /* 3. Zero-scale exactness on odd slot 1 (addr % 8 == 4). */
        uint8_t* zp = slab + (size_t)rb;
        std::vector<float> z((size_t)hd, 0.0f), out((size_t)hd, 1.0f);
        rad_kvr_put_rot_kv(zp, (int)hd, 6, 4, 0, z.data(), 1);
        rad_kvr_put_rot_kv(zp, (int)hd, 6, 4, 1, z.data(), 1);
        CHECK_EQ(rad_kvr_scale_kv(zp, (int)hd, 6, 4, 0), 0.0f);
        CHECK_EQ(rad_kvr_scale_kv(zp, (int)hd, 6, 4, 1), 0.0f);
        for (int half = 0; half < 2; ++half) {
            rad_kvr_get_mode_kv(zp, (int)hd, 6, 4, half, out.data(), 1);
            for (float x : out) CHECK_EQ(x, 0.0f);
        }
    }
}
#endif

RAD_TEST_MAIN()
