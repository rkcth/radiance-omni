/* bw_fp_math.h -- pure host/device FP8, MXFP4, NVFP4, UE8M0, and MMA-fragment math helpers.
 *
 * Includes zero CUDA runtime headers so both CUDA (.cu) kernels and CPU C++20 unit tests
 * compile the exact same bit-level quantization, dequantization, and warp MMA layout logic.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define BW_HD __host__ __device__ __forceinline__
#else
#define BW_HD static inline
#endif

namespace bw_math {

BW_HD uint32_t f32_to_u32(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

BW_HD float u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

/* ================================================================== BF16 exact RTNE */

BW_HD float bf16_to_f32(uint16_t h) {
    return u32_to_f32(static_cast<uint32_t>(h) << 16);
}

BW_HD uint16_t f32_to_bf16(float f) {
    const uint32_t u = f32_to_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* ================================================================== OCP FP8 E4M3 exact RTNE */

BW_HD float fp8e4m3_to_f32(uint8_t b) {
    const uint32_t s = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t e = static_cast<uint32_t>(b >> 3) & 0xfu;
    uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | (static_cast<uint32_t>(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return u32_to_f32(u);
}

BW_HD uint8_t f32_to_fp8e4m3(float f) {
    const uint32_t u = f32_to_u32(f);
    const uint8_t  s = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint8_t>(s | 0x7fu);
    if (a >= 0x43e00000u) return static_cast<uint8_t>(s | 0x7eu);
    const int e = static_cast<int>(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q  = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return static_cast<uint8_t>(s | q);
    }
    uint32_t q  = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return static_cast<uint8_t>(s | 0x7eu);
    return static_cast<uint8_t>(s | (static_cast<uint32_t>(ee) << 3) | q);
}

/* ================================================================== OCP MXFP4 (E2M1) & UE8M0 */

BW_HD float mxfp4_to_f32(uint8_t nib) {
    constexpr float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const float v = kMag[nib & 0x7u];
    return (nib & 0x8u) ? -v : v;
}

/* Exact RTNE quantization of float -> OCP FP4 E2M1 nibble (sign in bit 3, {0,0.5,1,1.5,2,3,4,6}). */
BW_HD uint8_t f32_to_mxfp4(float f) {
    const uint32_t u = f32_to_u32(f);
    const uint8_t s = static_cast<uint8_t>((u >> 28) & 0x8u);
    const float a = u32_to_f32(u & 0x7fffffffu);
    if (!(a > 0.25f)) return s;                /* NaN or <= 0.25 (tie 0.25 -> 0, even) */
    uint8_t mag = 7u;
    if (a < 0.75f)       mag = 1u;             /* 0.5  (tie 0.75 -> 2, even) */
    else if (a <= 1.25f) mag = 2u;             /* 1.0  (tie 1.25 -> 2, even) */
    else if (a < 1.75f)  mag = 3u;             /* 1.5  (tie 1.75 -> 4, even) */
    else if (a <= 2.5f)  mag = 4u;             /* 2.0  (tie 2.5  -> 4, even) */
    else if (a < 3.5f)   mag = 5u;             /* 3.0  (tie 3.5  -> 6, even) */
    else if (a <= 5.0f)  mag = 6u;             /* 4.0  (tie 5.0  -> 6, even) */
    else                 mag = 7u;             /* 6.0  (saturated) */
    return static_cast<uint8_t>(s | mag);
}

/* Every OCP E2M1 value is 100% bit-exact in OCP FP8 E4M3. */
BW_HD uint8_t mxfp4_to_e4m3(uint8_t nib) {
    constexpr uint8_t kE2M1ToE4M3[8] = {
        0x00u, 0x30u, 0x38u, 0x3cu, 0x40u, 0x44u, 0x48u, 0x4cu
    };
    return static_cast<uint8_t>(kE2M1ToE4M3[nib & 0x7u] | ((nib & 0x8u) << 4));
}

/* Unpack 2 packed FP4 bytes (= 4 E2M1 nibbles) into 1 uint32_t (= 4 exact E4M3 bytes). */
BW_HD uint32_t mxfp4x4_to_e4m3x4(uint16_t two_bytes) {
    const uint32_t b0 = mxfp4_to_e4m3(static_cast<uint8_t>(two_bytes & 0xFu));
    const uint32_t b1 = mxfp4_to_e4m3(static_cast<uint8_t>((two_bytes >> 4) & 0xFu));
    const uint32_t b2 = mxfp4_to_e4m3(static_cast<uint8_t>((two_bytes >> 8) & 0xFu));
    const uint32_t b3 = mxfp4_to_e4m3(static_cast<uint8_t>((two_bytes >> 12) & 0xFu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/* OCP UE8M0 scale: 2^(e - 127), e == 0 -> 2^-127 (subnormal f32), e == 255 -> NaN. */
BW_HD float e8m0_to_f32(uint8_t e) {
    if (e == 0xffu) return u32_to_f32(0x7fc00000u);
    if (e == 0x00u) return u32_to_f32(0x00400000u);
    return u32_to_f32(static_cast<uint32_t>(e) << 23);
}

BW_HD float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = f32_to_u32(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return u32_to_f32(e);
}

/* Convert a positive power-of-two or arbitrary float to its ceiling UE8M0 code (1..254). */
BW_HD uint8_t f32_to_ue8m0_ceil_code(float raw) {
    if (!(raw > 0.0f)) return 127u; /* 2^0 = 1.0 for zero/NaN */
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = f32_to_u32(raw);
    uint32_t exp = (bits >> 23) & 0xffu;
    if ((bits & 0x7fffffu) != 0u && exp < 254u) ++exp;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

/* NVFP4 unsigned E4M3 scale factor (sign bit 0, bias 7, finite values in [0, 448]). */
BW_HD float ue4m3_to_f32(uint8_t b) {
    return fp8e4m3_to_f32(static_cast<uint8_t>(b & 0x7fu));
}

BW_HD uint8_t f32_to_ue4m3(float f) {
    if (!(f > 0.0f)) return 0x00u;
    return static_cast<uint8_t>(f32_to_fp8e4m3(f) & 0x7fu);
}

/* ================================================================== Activations & block quant */

BW_HD float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

BW_HD float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

BW_HD float gelu_tanh_f32(float x) {
    constexpr float k0 = 0.7978845608028654f;
    constexpr float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

BW_HD uint8_t ue8m0_ceil_u8(float x) {
    if (!(x > 0.0f)) return 127u;
    const uint32_t u = f32_to_u32(x);
    uint32_t e = (u >> 23) & 0xffu;
    if (e == 0xffu) return 254u;
    if (e == 0u) return 1u;
    if (u & 0x7fffffu) {
        if (e < 254u) ++e;
    }
    return static_cast<uint8_t>(e);
}

/* Fused 1x32 OCP MXFP4 (E2M1 + UE8M0) block quantization over 32 floats -> 16 packed bytes. */
BW_HD void quant_mxfp4_group32(const float in[32], uint8_t out_packed[16], uint8_t* out_ue8m0) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float av = fabsf(in[i]);
        if (av > amax) amax = av;
    }
    const uint8_t sc_u8 = (amax > 0.0f) ? ue8m0_ceil_u8(amax * (1.0f / 6.0f)) : 127u;
    const float sc = e8m0_to_f32(sc_u8);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    *out_ue8m0 = sc_u8;
    for (int i = 0; i < 16; ++i) {
        const uint8_t lo = f32_to_mxfp4(in[2 * i + 0] * inv);
        const uint8_t hi = f32_to_mxfp4(in[2 * i + 1] * inv);
        out_packed[i] = static_cast<uint8_t>((lo & 0x0fu) | ((hi & 0x0fu) << 4));
    }
}

/* Fused 1x16 NVFP4 (E2M1 + UE4M3) block quantization over 16 floats -> 8 packed bytes.
 * `global_inv_scale` = 1 / tensor_amax_scale (maps local scale amax/6 into UE4M3 range [0, 448]). */
BW_HD void quant_nvfp4_group16(const float in[16], float global_inv_scale,
                               uint8_t out_packed[8], uint8_t* out_ue4m3) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float av = fabsf(in[i]);
        if (av > amax) amax = av;
    }
    const float sc_raw = (amax > 0.0f) ? (amax * (1.0f / 6.0f) * global_inv_scale) : 0.0f;
    const uint8_t sc_u8 = (amax > 0.0f) ? f32_to_ue4m3(sc_raw) : 0x38u;  /* 1.0 in UE4M3 */
    const float sc_eff = (global_inv_scale > 0.0f) ? (ue4m3_to_f32(sc_u8) / global_inv_scale) : 0.0f;
    const float inv = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    *out_ue4m3 = sc_u8;
    for (int i = 0; i < 8; ++i) {
        const uint8_t lo = f32_to_mxfp4(in[2 * i + 0] * inv);
        const uint8_t hi = f32_to_mxfp4(in[2 * i + 1] * inv);
        out_packed[i] = static_cast<uint8_t>((lo & 0x0fu) | ((hi & 0x0fu) << 4));
    }
}

/* ================================================================== Step & MMA layout helpers */

/* INT8 activation step permutation (swaps dwords 1 and 2 within each 16-byte chunk). */
BW_HD int64_t i8_step_pos(int64_t c) {
    return (c & ~static_cast<int64_t>(12)) | ((c & 4) << 1) | ((c & 8) >> 1);
}

/* Warp-level mma.sync.aligned.m16n8k{32,64} accumulator coordinate mapping for lane 0..31. */
BW_HD int mma_m16n8_row0(int lane) { return lane >> 2; }
BW_HD int mma_m16n8_row1(int lane) { return (lane >> 2) + 8; }
BW_HD int mma_m16n8_col0(int lane) { return (lane & 3) * 2; }
BW_HD int mma_m16n8_col1(int lane) { return (lane & 3) * 2 + 1; }

}  /* namespace bw_math */
