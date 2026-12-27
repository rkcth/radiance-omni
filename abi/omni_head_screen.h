/* omni_head_screen.h -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * Track A1: 3-Bit Lloyd-Max (group=128) lm_head screening wire layout, exact centroids,
 * and portable host/device helpers.
 *
 * Pure inline C++ header: adds ZERO fields to frozen RAD_ABI_VERSION == 53u structs.
 *
 * Row layout (16-byte aligned, per vocabulary row v in [0, n_vocab), n_embd % 128 == 0):
 *   n_groups    = n_embd / 128
 *   codes       = [0, 48 * n_groups) bytes
 *                 For each group g in [0, n_groups), 4 sub-blocks s in [0, 4) of 32 elements:
 *                 3 little-endian uint32_t bit-planes (b0, b1, b2) at offset (g * 4 + s) * 12:
 *                   code(g*128 + s*32 + j) = ((b0 >> j) & 1)
 *                                          | (((b1 >> j) & 1) << 1)
 *                                          | (((b2 >> j) & 1) << 2)   for j in [0, 32).
 *   scales      = [48 * n_groups, 50 * n_groups) bytes
 *                 n_groups IEEE-754 binary16 (uint16_t) per-group RMS scales.
 *   pad         = zero bytes up to row_bytes = ((50 * n_groups + 15) & ~15).
 *
 * Storage density: 50 bytes / 128 weights = 3.125 bpw (~5.12x smaller than BF16, ~2.60x vs INT8).
 * Centroids: exact 8-level Gaussian Lloyd-Max codebook calibrated on real activations
 * (TRACK_A1_REAL_ACTIVATION_GATE.md: 100.00% Top-1 / 100.00% Top-16 / 100.00% min_p=0.05 recall
 * at K=256).
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RAD_HS_HD __host__ __device__ __forceinline__
#else
#define RAD_HS_HD inline
#endif

namespace rad_hs {

static constexpr int64_t kGroupSize       = 128;
static constexpr int64_t kSubBlockSize    = 32;
static constexpr int64_t kSubBlocksPerGrp = 4;
static constexpr int64_t kCodeBytesPerGrp = 48;   /* 4 * 3 * sizeof(uint32_t) */
static constexpr int64_t kScaleBytesPerGrp = 2;   /* 1 * sizeof(uint16_t) fp16 */
static constexpr int32_t kDefaultTopK     = 256;
static constexpr int32_t kMaxTopK         = 256;
static constexpr int32_t kDefaultMaxM     = 16;
static constexpr int32_t kMaxExtraPerRow  = 8;
static constexpr int64_t kAutoMinVocab    = 32768;
static constexpr int32_t kPadIdx          = 0x7fffffff;

/* Exact 8-level Lloyd-Max centroids for 3bit_g128 (per_group_rms_fp16). */
static constexpr float kC0 = -2.259514f;
static constexpr float kC1 = -1.380690f;
static constexpr float kC2 = -0.767772f;
static constexpr float kC3 = -0.248358f;
static constexpr float kC4 =  0.244502f;
static constexpr float kC5 =  0.760813f;
static constexpr float kC6 =  1.369011f;
static constexpr float kC7 =  2.239527f;

/* Exact decision midpoints between adjacent centroids: 0.5 * (kC[j] + kC[j+1]). */
static constexpr float kT0 = -1.820102f;
static constexpr float kT1 = -1.074231f;
static constexpr float kT2 = -0.508065f;
static constexpr float kT3 = -0.001928f;
static constexpr float kT4 =  0.5026575f;
static constexpr float kT5 =  1.064912f;
static constexpr float kT6 =  1.804269f;

static constexpr float kCentroids[8] = { kC0, kC1, kC2, kC3, kC4, kC5, kC6, kC7 };

RAD_HS_HD int64_t code_bytes(int64_t n_embd) {
    return (n_embd / kGroupSize) * kCodeBytesPerGrp;
}

RAD_HS_HD int64_t scale_bytes(int64_t n_embd) {
    return (n_embd / kGroupSize) * kScaleBytesPerGrp;
}

RAD_HS_HD int64_t row_bytes(int64_t n_embd) {
    const int64_t used = code_bytes(n_embd) + scale_bytes(n_embd);
    return (used + 15) & ~(int64_t)15;
}

/* Branchless register-muxed centroid lookup (zero local memory / zero spills on GPU). */
RAD_HS_HD float centroid_from_bits(uint32_t bit0, uint32_t bit1, uint32_t bit2) {
    const float c01 = bit0 ? kC1 : kC0;
    const float c23 = bit0 ? kC3 : kC2;
    const float c45 = bit0 ? kC5 : kC4;
    const float c67 = bit0 ? kC7 : kC6;
    const float lo  = bit1 ? c23 : c01;
    const float hi  = bit1 ? c67 : c45;
    return bit2 ? hi : lo;
}

RAD_HS_HD uint32_t quant_code(float x) {
    uint32_t c = 0u;
    c += (x >= kT0) ? 1u : 0u;
    c += (x >= kT1) ? 1u : 0u;
    c += (x >= kT2) ? 1u : 0u;
    c += (x >= kT3) ? 1u : 0u;
    c += (x >= kT4) ? 1u : 0u;
    c += (x >= kT5) ? 1u : 0u;
    c += (x >= kT6) ? 1u : 0u;
    return c;
}

/* Deterministic Top-K comparator:
 *  - Every real index (even with NaN score) strictly beats kPadIdx padding sentinels.
 *  - Among real indices: finite/non-NaN beats NaN; higher score wins; ties break to LOWER token
 *    index (matching Radiance's row_topk / logit_rerank tie-break contract). */
RAD_HS_HD bool better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia == kPadIdx || ib == kPadIdx) {
        if (ia == ib) return false;
        return ia != kPadIdx;
    }
    const bool a_nan = (va != va);
    const bool b_nan = (vb != vb);
    if (a_nan != b_nan) return !a_nan;
    if (a_nan && b_nan) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}

/* Portable IEEE-754 binary16 <-> float32 conversions (round-to-nearest-even, clamps large finite
 * values to max normal 65504.0f so RMS scales are always finite). */
RAD_HS_HD float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t m = (uint32_t)(h & 0x3ffu);
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            int shift = 0;
            uint32_t mm = m;
            while ((mm & 0x400u) == 0u) { mm <<= 1; --shift; }
            mm &= 0x3ffu;
            const uint32_t exp = (uint32_t)(127 - 14 + shift);
            bits = s | (exp << 23) | (mm << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out = 0.0f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    out = __uint_as_float(bits);
#else
    std::memcpy(&out, &bits, sizeof(out));
#endif
    return out;
}

RAD_HS_HD uint16_t f32_to_f16_finite(float f) {
    uint32_t x = 0u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    x = __float_as_uint(f);
#else
    std::memcpy(&x, &f, sizeof(x));
#endif
    const uint32_t s = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x477fe000u) {
        /* Clamp overflow / NaN / Inf to max finite f16 (65504.0f) for scales (0 if NaN). */
        if (absx > 0x7f800000u) return (uint16_t)0u;
        return (uint16_t)(s | 0x7bffu);
    }
    if (absx < 0x38800000u) {
        /* Subnormal or underflow to zero. */
        if (absx < 0x33000000u) return (uint16_t)s;
        const uint32_t exp = (absx >> 23);
        const uint32_t mant = (absx & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t rounded = (mant + half - 1u + lsb) >> shift;
        return (uint16_t)(s | rounded);
    }
    const uint32_t exp = ((absx >> 23) - 112u) << 10;
    const uint32_t mant = absx & 0x7fffffu;
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = mant + 0x0fffu + lsb;
    return (uint16_t)(s | (exp + (rounded >> 13)));
}

/* Unaligned-safe host load/store helpers (zero codegen overhead on x86-64/ARM64, UBSan-clean). */
inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store_u16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); }
inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, sizeof(v)); }

/* Pack one float32 weight row of length n_embd (multiple of 128) into 3-bit Lloyd-Max g=128. */
inline void pack_row_f32(const float* src, int64_t n_embd, uint8_t* dst) {
    const int64_t n_groups = n_embd / kGroupSize;
    const int64_t cb = code_bytes(n_embd);
    const int64_t rb = row_bytes(n_embd);
    uint8_t* sc_base = dst + cb;

    for (int64_t g = 0; g < n_groups; ++g) {
        const float* grp = src + g * kGroupSize;
        double sum_sq = 0.0;
        for (int i = 0; i < (int)kGroupSize; ++i) {
            const float v = grp[i];
            if (v == v) sum_sq += (double)v * (double)v;
        }
        const float rms = (float)std::sqrt(sum_sq * (1.0 / (double)kGroupSize));
        uint16_t sc_h = 0u;
        float inv_s = 0.0f;
        if (rms >= 1e-12f) {
            sc_h = f32_to_f16_finite(rms);
            const float sc_f = f16_to_f32(sc_h);
            if (sc_f > 0.0f) inv_s = 1.0f / sc_f;
            else sc_h = 0u;
        }
        store_u16(sc_base + g * 2, sc_h);

        for (int s = 0; s < (int)kSubBlocksPerGrp; ++s) {
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u;
            const float* sub = grp + s * (int)kSubBlockSize;
            for (int j = 0; j < (int)kSubBlockSize; ++j) {
                const float v = (sub[j] == sub[j]) ? sub[j] : 0.0f;
                const uint32_t q = (inv_s > 0.0f) ? quant_code(v * inv_s) : 3u;
                b0 |= (q & 1u) << (uint32_t)j;
                b1 |= ((q >> 1) & 1u) << (uint32_t)j;
                b2 |= ((q >> 2) & 1u) << (uint32_t)j;
            }
            const int64_t boff = (g * kSubBlocksPerGrp + s) * 12;
            store_u32(dst + boff + 0, b0);
            store_u32(dst + boff + 4, b1);
            store_u32(dst + boff + 8, b2);
        }
    }
    const int64_t used = cb + n_groups * kScaleBytesPerGrp;
    if (rb > used) std::memset(dst + used, 0, (size_t)(rb - used));
}

/* Exact scalar dot product between float32 activation row x[n_embd] and packed 3-bit row. */
inline float dot_row_f32(const float* x, const uint8_t* row, int64_t n_embd) {
    const int64_t n_groups = n_embd / kGroupSize;
    const uint8_t* sc_base = row + code_bytes(n_embd);
    float total = 0.0f;
    for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = f16_to_f32(load_u16(sc_base + g * 2));
        if (sc == 0.0f) continue;
        float gsum = 0.0f;
        const float* xg = x + g * kGroupSize;
        for (int s = 0; s < (int)kSubBlocksPerGrp; ++s) {
            const int64_t boff = (g * kSubBlocksPerGrp + s) * 12;
            const uint32_t b0 = load_u32(row + boff + 0);
            const uint32_t b1 = load_u32(row + boff + 4);
            const uint32_t b2 = load_u32(row + boff + 8);
            const float* xs = xg + s * (int)kSubBlockSize;
            for (int j = 0; j < (int)kSubBlockSize; ++j) {
                const float w = centroid_from_bits((b0 >> j) & 1u, (b1 >> j) & 1u, (b2 >> j) & 1u);
                gsum += xs[j] * w;
            }
        }
        total += gsum * sc;
    }
    return total;
}

}  /* namespace rad_hs */
