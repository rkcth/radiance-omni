/* sample_topk_filter_cases.h -- the adversarial rows, the word oracle and a host model of
 * libgeneric's filtered top-k select (filtered_topk_sort, gen_sample_stages_f32.hip), shared by
 * sample_topk_filter_test.cpp (host, every tier) and gen_sample_topk_filter_ab.cpp (the card A/B).
 *
 * The oracle is the definition both device selects must meet: the k largest 64-bit words
 * fkey(logit) << 32 | ~id, in descending order. fkey orders the float's bits (sign flipped for a
 * positive, every bit for a negative), so NaN, -0.0 and the infinities have places in that order
 * and no float compare is involved. The radix path (radix_topk_sort) and the filtered path both
 * claim exactly this set; the card test holds each to it and to each other byte for byte.
 *
 * The host model replays the filtered path's decisions (the 11/11/10-bit coarse passes, the buffer
 * capacity rule, the whole-group and id-select exits, the 8-bit refine over buffered words) one
 * thread at a time, so the arithmetic of those decisions is checked on every build, and reports
 * which exit a row took, so a case list can be shown to reach every one. It is a model, not the
 * kernel: the kernel's own bytes are held on the card. */
#ifndef RAD_TEST_SAMPLE_TOPK_FILTER_CASES_H
#define RAD_TEST_SAMPLE_TOPK_FILTER_CASES_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace topk_filter {

inline uint32_t fkey(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline uint64_t word(float f, uint32_t i) { return ((uint64_t)fkey(f) << 32) | (uint64_t)(~i); }
inline float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

/* xorshift64: a case is the same on every run and every library. */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    float uniform(float a, float b) { return a + (float)unit() * (b - a); }
    uint32_t bits() { return (uint32_t)(next() >> 32); }
    /* Box-Muller, enough for a logit-shaped row. */
    float normal() {
        const double u1 = std::max(unit(), 1e-300), u2 = unit();
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

enum Pattern {
    P_LOGITS,        /* N(-2, 2.5): an LM head's spread, thousands in the k-th coarse bin at k=1024 */
    P_RANDOM,        /* a heavy-headed spread of distinct values */
    P_UNIFORM_BITS,  /* random finite bit patterns: every exponent, both signs */
    P_TIES,          /* a nine-value alphabet: exact ties everywhere */
    P_TIES_AT_K,     /* the top 2k+333 are one value, the rest another: the k-th is a mass tie */
    P_ONE_VALUE,     /* the whole row is one value */
    P_ZEROS,         /* -0.0 and +0.0 alternating above a negative tail */
    P_NARROW,        /* every value in [1, 1.25): one 11-bit bin, then one 22-bit bin per few */
    P_ULP,           /* values a few ulps apart around 3.0: the refine reaches the low key bits */
    P_MASK_FEW,      /* GBNF: 7 live logits, the rest -infinity (fewer live than k) */
    P_MASK_MANY,     /* GBNF: k + 700 live logits, the rest -infinity */
    P_ALL_NEGINF,    /* every logit -infinity */
    P_NAN_SCATTER,   /* a NaN in ~1/1024 columns (positive NaN sorts above +infinity) */
    P_NAN_MIXED,     /* positive and negative NaNs, quiet and signalling payloads, +-infinity */
    P_NAN_FIRST,     /* a NaN in column 0 */
    P_POSINF_AT_K,   /* +infinity in more than k columns */
    P_CAP_EQ,        /* the k-th coarse bin holds exactly the id buffer's capacity, 8192 - 2k */
    P_CAP_PLUS1,     /* ...and one more: the first row that must refine on the next 11 bits */
    P_COUNT
};

inline const char* pattern_name(int p) {
    static const char* n[] = { "logits", "random", "uniform-bits", "ties", "ties-at-k", "one-value",
                               "zeros", "narrow", "ulp", "mask-few", "mask-many", "all-neginf",
                               "nan-scatter", "nan-mixed", "nan-first", "posinf-at-k", "cap-eq",
                               "cap+1" };
    return p >= 0 && p < P_COUNT ? n[p] : "?";
}

constexpr uint32_t kIdSlots = 8192;   /* kFiltIdSlots: 32 KiB of u32 */

inline void fill(std::vector<float>& row, int p, uint64_t seed, uint32_t k) {
    Rng rng(seed);
    const size_t n = row.size();
    switch (p) {
        case P_CAP_EQ:
        case P_CAP_PLUS1: {
            /* `above` distinct values in [64, 128) (higher coarse bins), then a group of distinct
             * values in [8, 10) -- one 11-bit bin -- of the buffer's capacity (+1), the rest -50.
             * Positions are j * 7919 mod n (7919 is prime and does not divide the vocabularies). */
            for (size_t i = 0; i < n; ++i) row[i] = -50.0f;
            const size_t cap = kIdSlots > 2 * (size_t)k ? kIdSlots - 2 * (size_t)k : 0;
            const size_t above = std::min<size_t>(k / 2, n / 4);
            size_t group = std::max<size_t>(cap, 1) + (p == P_CAP_PLUS1 ? 1 : 0);
            group = std::min(group, n - above);
            for (size_t j = 0; j < above + group; ++j) {
                const size_t at = (j * 7919u) % n;
                row[at] = j < above ? 64.0f + 63.0f * (float)j / (float)(above + 1)
                                    : 8.0f + 1.99f * (float)(j - above) / (float)(group + 1);
            }
            break;
        }
        case P_LOGITS:
            for (size_t i = 0; i < n; ++i) row[i] = -2.0f + 2.5f * rng.normal();
            break;
        case P_RANDOM:
            for (size_t i = 0; i < n; ++i)
                row[i] = (rng.uniform(-1.0f, 1.0f) + rng.uniform(-1.0f, 1.0f)) * rng.uniform(0.5f, 6.0f);
            break;
        case P_UNIFORM_BITS:
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = rng.bits() & 0x7f7fffffu;
                if (rng.bits() & 1u) u |= 0x80000000u;
                row[i] = bits_f(u);
            }
            break;
        case P_TIES: {
            static const float v[] = { -0.0f, 0.0f, 0.5f, 1.25f, 2.0f, 3.5f, 7.0f, -1.0f, 100.0f };
            for (size_t i = 0; i < n; ++i) row[i] = v[rng.bits() % 9u];
            break;
        }
        case P_TIES_AT_K:
            for (size_t i = 0; i < n; ++i) row[i] = -5.0f;
            /* scattered, not a prefix, so the lowest-id rule has work to do */
            for (size_t c = 0; c < 2 * (size_t)k + 333 && c < n; ++c) row[rng.bits() % n] = 2.5f;
            break;
        case P_ONE_VALUE:
            for (size_t i = 0; i < n; ++i) row[i] = 0.75f;
            break;
        case P_ZEROS:
            for (size_t i = 0; i < n; ++i)
                row[i] = i < (size_t)k + 17 ? ((i & 1u) ? 0.0f : -0.0f) : -rng.uniform(1.0f, 4.0f);
            break;
        case P_NARROW:
            for (size_t i = 0; i < n; ++i) row[i] = rng.uniform(1.0f, 1.25f);
            break;
        case P_ULP:
            for (size_t i = 0; i < n; ++i) row[i] = bits_f(0x40400000u + (rng.bits() % 5000u));
            break;
        case P_MASK_FEW:
            for (size_t i = 0; i < n; ++i) row[i] = -INFINITY;
            for (int c = 0; c < 7; ++c) row[rng.bits() % n] = rng.uniform(-3.0f, 3.0f);
            break;
        case P_MASK_MANY:
            for (size_t i = 0; i < n; ++i) row[i] = -INFINITY;
            for (size_t c = 0; c < (size_t)k + 700; ++c) row[rng.bits() % n] = rng.uniform(-3.0f, 3.0f);
            break;
        case P_ALL_NEGINF:
            for (size_t i = 0; i < n; ++i) row[i] = -INFINITY;
            break;
        case P_NAN_SCATTER:
            for (size_t i = 0; i < n; ++i) {
                row[i] = rng.uniform(-2.0f, 2.0f);
                if ((rng.bits() & 0x3ffu) == 0) row[i] = NAN;
            }
            break;
        case P_NAN_MIXED: {
            static const uint32_t nan[] = { 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
                                            0x7fffffffu, 0xffffffffu, 0x7f800000u, 0xff800000u };
            for (size_t i = 0; i < n; ++i) {
                row[i] = rng.uniform(-2.0f, 2.0f);
                if ((rng.bits() & 0x7fu) == 0) row[i] = bits_f(nan[rng.bits() % 8u]);
            }
            break;
        }
        case P_NAN_FIRST:
            for (size_t i = 0; i < n; ++i) row[i] = rng.uniform(-2.0f, 2.0f);
            row[0] = NAN;
            break;
        case P_POSINF_AT_K:
            for (size_t i = 0; i < n; ++i) {
                row[i] = rng.uniform(-2.0f, 2.0f);
                if (i % 97 == 3) row[i] = INFINITY;
                else if (i % 211 == 5) row[i] = NAN;
                else if (i % 13 == 7) row[i] = -INFINITY;
            }
            break;
    }
}

/* The k largest words, descending. */
inline std::vector<uint64_t> oracle_words(const float* row, uint32_t n, uint32_t k) {
    std::vector<uint64_t> w(n);
    for (uint32_t i = 0; i < n; ++i) w[i] = word(row[i], i);
    k = std::min(k, n);
    std::partial_sort(w.begin(), w.begin() + k, w.end(), std::greater<uint64_t>());
    w.resize(k);
    return w;
}

/* ---------------------------------------------------------------- the host model */

enum Exit { X_BUFFER0, X_BUFFER1, X_BUFFER2, X_WHOLE0, X_WHOLE1, X_WHOLE2, X_IDSELECT, X_N };
inline const char* exit_name(int x) {
    static const char* n[] = { "buffer@11", "buffer@22", "buffer@32", "whole@11", "whole@22",
                               "whole@32", "id-select" };
    return x >= 0 && x < X_N ? n[x] : "?";
}

/* The kernel's two scans, thread by thread: they must leave exactly one writer of the result slot.
 *
 * Coarse (2048 bins, 1024 threads): thread t owns bins 2t, 2t+1 (c0, c1); x is the wave's inclusive
 * suffix of c0 + c1 over lanes >= lane; fwt[wave] the lane-0 total; s0 = x + the later waves' fwt;
 * s1 = s0 - c0; s2 = s1 - c1; thread t writes bin 2t+1 if s1 >= rem > s2, else bin 2t if
 * s0 >= rem > s1. Refine (256 bins, threads 0..255, one bin each): scan[t] = the inclusive suffix;
 * thread t writes if scan[t] >= rem > scan[t+1]. Returns the writers; *b and *cum the last one's. */
inline int scan_writers(const std::vector<uint32_t>& h, uint32_t rem, uint32_t* b, uint32_t* cum) {
    const bool coarse = h.size() == 2048;
    const uint32_t T = coarse ? 1024u : 256u, W = T / 32u;
    std::vector<uint32_t> v(T), x(T), fwt(W);
    for (uint32_t t = 0; t < T; ++t) v[t] = coarse ? h[2 * t] + h[2 * t + 1] : h[t];
    for (uint32_t t = 0; t < T; ++t) {
        uint32_t acc = 0;
        for (uint32_t l = t; l < (t / 32u + 1) * 32u; ++l) acc += v[l];
        x[t] = acc;
    }
    for (uint32_t w = 0; w < W; ++w) fwt[w] = x[w * 32u];
    std::vector<uint32_t> sc(T);
    for (uint32_t t = 0; t < T; ++t) {
        uint32_t add = 0;
        for (uint32_t w = t / 32u + 1; w < W; ++w) add += fwt[w];
        sc[t] = x[t] + add;
    }
    int writers = 0;
    for (uint32_t t = 0; t < T; ++t) {
        if (coarse) {
            const uint32_t s0 = sc[t], s1 = s0 - h[2 * t], s2 = s1 - h[2 * t + 1];
            if (s1 >= rem && s2 < rem)      { ++writers; *b = 2 * t + 1; *cum = s2; }
            else if (s0 >= rem && s1 < rem) { ++writers; *b = 2 * t;     *cum = s1; }
        } else {
            const uint32_t before = t < 255 ? sc[t + 1] : 0u;
            if (sc[t] >= rem && before < rem) { ++writers; *b = t; *cum = before; }
        }
    }
    return writers;
}

/* Scans whose writer count was not exactly one, over every model_words call. */
inline long& scan_faults() { static long n = 0; return n; }

/* The filtered select's set, sorted descending, as the kernel takes it (k >= 2, k <= 4096,
 * k <= n). *exit_out is the exit the row took; *rounds_out the refine rounds it ran. */
inline std::vector<uint64_t> model_words(const float* row, uint32_t n, uint32_t k, int* exit_out,
                                         int* rounds_out) {
    const uint32_t cap = kIdSlots - 2 * k;
    uint32_t P = 0, M = 0, rem = k, nb = 0, last_shift = 0;
    int mode = 2, at = 2;
    std::vector<uint32_t> h(2048);
    for (int r = 0; r < 3; ++r) {
        const uint32_t shift = r == 0 ? 21u : (r == 1 ? 10u : 0u);
        const uint32_t dmask = r == 2 ? 0x3ffu : 0x7ffu;
        std::fill(h.begin(), h.end(), 0u);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t key = fkey(row[i]);
            if ((key & M) == P) ++h[(key >> shift) & dmask];
        }
        /* the one bin with count(>= b) >= rem > count(>= b + 1), as the threads find it */
        uint32_t above = 0, b = 2048;
        if (scan_writers(h, rem, &b, &above) != 1) { ++scan_faults(); return {}; }
        rem -= above;
        nb = h[b];
        P |= b << shift;
        M |= dmask << shift;
        last_shift = shift;
        at = r;
        if (nb == rem) { mode = 1; break; }
        if (nb <= cap) { mode = 0; break; }
    }
    std::vector<uint64_t> out;
    int rounds = 0;
    if (mode == 1) {
        for (uint32_t i = 0; i < n; ++i)
            if ((fkey(row[i]) & M) >= P) out.push_back(word(row[i], i));
        *exit_out = X_WHOLE0 + at;
    } else if (mode == 2) {
        /* the radix path's id passes find the rem lowest ids of key P; any exact rule does */
        uint32_t taken = 0, idx_cut = 0;
        for (uint32_t i = 0; i < n && taken < rem; ++i)
            if (fkey(row[i]) == P) { ++taken; idx_cut = i; }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t key = fkey(row[i]);
            if (key > P || (key == P && i <= idx_cut)) out.push_back(word(row[i], i));
        }
        *exit_out = X_IDSELECT;
    } else {
        std::vector<uint64_t> mid;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t key = fkey(row[i]);
            if ((key & M) > P) out.push_back(word(row[i], i));
            else if ((key & M) == P) mid.push_back(word(row[i], i));
        }
        if (mid.size() > cap) return {};
        uint64_t Pw = (uint64_t)P << 32, Mw = (uint64_t)M << 32;
        uint32_t rr = rem;
        std::vector<uint32_t> g(256);
        for (int s = 32 + (int)last_shift - 8;; s -= 8) {
            const uint32_t sh = s < 0 ? 0u : (uint32_t)s;
            ++rounds;
            std::fill(g.begin(), g.end(), 0u);
            for (uint64_t w : mid)
                if ((w & Mw) == Pw) ++g[(uint32_t)(w >> sh) & 0xffu];
            uint32_t above = 0, b = 256;
            if (scan_writers(g, rr, &b, &above) != 1) { ++scan_faults(); return {}; }
            const uint32_t nbin = g[b];
            rr -= above;
            Pw |= (uint64_t)b << sh;
            Mw |= 0xffull << sh;
            if (nbin == rr || sh == 0) break;
        }
        for (uint64_t w : mid)
            if ((w & Mw) >= Pw) out.push_back(w);
        *exit_out = X_BUFFER0 + at;
    }
    *rounds_out = rounds;
    if (out.size() != k) return {};                      /* the kernel's guard: radix rerun */
    std::sort(out.begin(), out.end(), std::greater<uint64_t>());
    return out;
}

}  /* namespace topk_filter */

#endif
