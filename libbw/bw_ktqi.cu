// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from turboderp/exllamav3 specification (MIT, clean-room CUDA transcription).
/* bw_ktqi.cu -- Clean-room NVIDIA Blackwell (sm_120) CUDA kernels for EXL3 / KTQ Phase 1 Dense MVP:
 *   1. ktqi_dense:
 *        - bw_ktqi_mad_gemv_kernel<1|2|4|8> (M=1..8, a8g128, dp4a.u32.s32 + Split-K + r16 + span + suh1)
 *        - bw_ktqi_mad_imma_kernel<16|64>   (verify M=9..64 w/ Split-K, prefill M>64 BM=64, m16n8k32 IMMA)
 *        - bw_ktqi_f16_hmma_kernel          (f16 / aq_f16 / noa8 / r16 fallback, m16n8k16 FP16 HMMA + Split-K)
 *        - bw_ktqi_splitk_epilogue_kernel   (deterministic Split-K reduce + FWHT-128 + svh + r16)
 *   2. ktqi_actq:
 *        - bw_ktqi_actq_elem_kernel         (none / silu_mul / mul / gelu_mul / sigmoid_mul / swiglu_clamped, i8 & xb)
 *        - bw_ktqi_actq_rmsnorm_kernel      (rmsnorm + optional res/xo + sandwich post/scale, i8 & xb, in-place safe)
 *   3. ktqi_nt_prep:
 *        - bw_ktqi_nt_prep_f16_kernel       (single-read multi-suh FWHT-128 -> [planes][K] f16)
 *   4. ktqi_rerank:
 *        - bw_ktqi_nt_prep_f16_kernel       (1-plane rotate x * suh -> f16)
 *        - bw_ktqi_rerank_score_kernel      (candidate-only 128-row Hadamard block decode + bit-exact cone)
 *        - bw_ktqi_rerank_sort_kernel       (deterministic descending tie-breaking rank sort)
 *
 * 100% CUDA-Graph safe (zero dynamic device allocations, all scratch via RadArgs::scratch).
 */
#include "bw_common.cuh"
#include "bw_iqr_common.cuh"
#include "bw_ktqi.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr float kKtqiRS = 0.08838834764831845f; /* 1 / sqrt(128) */

inline bool mul_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a > 0 && b > INT64_MAX / a) return false;
    *out = a * b;
    return true;
}

/* Matches AMD ktqi nt.c mad_gemv_rows(): max rows the standalone byte-sum GEMV takes without external aq. */
inline int bw_ktqi_mad_gemv_rows(int m, int64_t N) {
    if (m > 32 && N < 65536) return 0;
    return m < 64 ? 2 : 1;
}

/* Cached per-device SM count (metadata-only, CUDA-Graph safe). */
static int bw_ktqi_sm_count() {
    static std::atomic<int> s_sm[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 188;
    }
    if (dev >= 0 && dev < 16) {
        const int v = s_sm[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            s_sm[dev].store(sms, std::memory_order_relaxed);
            return sms;
        }
        (void)cudaGetLastError();
    }
    return 188;
}

/* Tensor Core FP16 HMMA (sm_80..sm_120): D[16,8] (f32) += A[16,16] (f16) * B[16,8] (f16 col-major). */
__device__ __forceinline__ void bw_mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* ================================================================== bit-ring & warp FWHT helpers */

/* Decode 32-bit masked `mad` hash `h = ((st * 0xD0474B + 0x2545F491) & 0x3F3F3F3F)` for ring
 * position `pos` in [0, 255] of a tile with `nw = m / 2` uint32 words in `words[0..nw-1]`.
 * Works for ALL valid even `m` in [2, 128] (integer, fractional 1/8 steps, and sub-1 rates). */
__device__ __forceinline__ uint32_t bw_ktqi_decode_pos_hash(const uint32_t* __restrict__ words,
                                                            int m, int pos) {
    const int ka  = m >> 4;
    const int nex = m & 15;
    const int nw  = m >> 1;
    const int R   = nw << 5;
    const int q   = pos >> 4;
    const int j   = pos & 15;
    const int ex0 = (j * nex) >> 4;
    const int ex1 = ((j + 1) * nex) >> 4;
    const int d   = ka + (ex1 - ex0);
    const int S   = q * m + (j + 1) * ka + ex1;
    const int start = (S >= 16) ? (S - 16) : (S - 16 + R);
    const int wi    = start >> 5;
    const int o     = start & 31;
    const int wi1   = (wi + 1 < nw) ? (wi + 1) : 0;
    const uint64_t w2 = (static_cast<uint64_t>(words[wi]) << 32) | static_cast<uint64_t>(words[wi1]);
    uint32_t st = static_cast<uint32_t>((w2 >> (48 - o)) & 0xFFFFu);
    if (d == 0) st ^= (0x9E37u * static_cast<uint32_t>(j + 1)) & 0xFFFFu;
    return (st * 0xD0474Bu + 0x2545F491u) & 0x3F3F3F3Fu;
}

__device__ __forceinline__ int32_t bw_ktqi_hash_to_q(uint32_t h) {
    return bw_iqr_dev::dp4a_u32_s32(h, 0x01010101, -126);
}

/* Warp-register 128-point FWHT (lane l holds elements 4*l + 0..3). */
__device__ __forceinline__ void bw_ktqi_fwht128_warp(float v[4], int lane) {
    {
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[1] = a1 + a3;
        v[2] = a0 - a2; v[3] = a1 - a3;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float p = __shfl_xor_sync(0xffffffffu, v[e], mask);
            v[e] = hi ? (p - v[e]) : (v[e] + p);
        }
    }
}

/* Matches ktqi rotate128_math: f16(x * suh) -> FWHT-128 in f32 -> f16(v * 1/sqrt(128)). */
__device__ __forceinline__ void bw_ktqi_rotate128_warp(const uint16_t xraw[4], bool x_bf16,
                                                       const uint16_t sraw[4], int lane,
                                                       float out_f32[4], uint16_t out_f16[4]) {
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float xv = x_bf16 ? bw::bf16_to_f32(xraw[e]) : bw::f16_to_f32(xraw[e]);
        const float sv = bw::f16_to_f32(sraw[e]);
        v[e] = bw::f16_to_f32(bw::f32_to_f16(xv * sv));
    }
    bw_ktqi_fwht128_warp(v, lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        /* Single-rounding of exact f32*f32 product to f16 (bit-exact with AMD rotate128_math / rerank_ref / libref). */
        const uint16_t h = __half_as_ushort(__double2half(static_cast<double>(v[e]) * static_cast<double>(kKtqiRS)));
        out_f16[e] = h;
        out_f32[e] = bw::f16_to_f32(h);
    }
}

__device__ __forceinline__ int8_t bw_ktqi_a8_q(float v, float inv) {
    const float s = v * inv;
    if (isnan(s)) return 0;
    const float r = rintf(s);
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(r);
}

__device__ __forceinline__ void bw_ktqi_a8_scale_inv(float amax, float* sc, float* inv) {
    /* Matches ktqi_a8.h: an all-zero (or NaN) group has scale 0 and q 0. */
    if (!(amax > 0.0f)) {
        *sc  = 0.0f;
        *inv = 0.0f;
        return;
    }
    *sc  = amax / 127.0f;
    *inv = 127.0f / amax;
}

__device__ __forceinline__ int64_t bw_ktqi_r16_dst(int64_t s, int64_t N, int r16) {
    if (!r16) return s;
    return ((s >> 4) & 7) * (N >> 3) + (s >> 7) * 16 + (s & 15);
}

__device__ __forceinline__ int64_t bw_ktqi_rerank_src(int64_t v, int64_t N, int r16) {
    if (!r16) return v;
    const int64_t e8 = N >> 3;
    return ((v % e8) >> 4) * 128 + (v / e8) * 16 + (v & 15);
}

/* Store 128 output elements of row `m`, block `cb` (4 elements per lane) after FWHT-128 + svh + r16. */
__device__ __forceinline__ void bw_ktqi_epilogue_warp_store(
    float v[4], int lane, int64_t m, int64_t cb, int64_t N, int64_t row0, int r16,
    const uint16_t* __restrict__ svh, void* __restrict__ Y, uint32_t y_dt, int64_t y_pitch) {
    bw_ktqi_fwht128_warp(v, lane);
    const int64_t s0 = cb * 128 + lane * 4;
    const uint2 sv2  = *reinterpret_cast<const uint2*>(svh + row0 + s0);
    const uint16_t sv[4] = {
        static_cast<uint16_t>(sv2.x & 0xFFFFu), static_cast<uint16_t>(sv2.x >> 16),
        static_cast<uint16_t>(sv2.y & 0xFFFFu), static_cast<uint16_t>(sv2.y >> 16)
    };
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float out_val = (v[e] * kKtqiRS) * bw::f16_to_f32(sv[e]);
        const int64_t dst   = bw_ktqi_r16_dst(s0 + e, N, r16);
        bw::st_dt(y_dt, Y, m * y_pitch + dst, out_val);
    }
}

/* ================================================================== 1. ktqi_actq kernels */

struct BwKtqiAqParams {
    const uint16_t* x;
    const uint16_t* x2;
    const void*     g;
    const uint16_t* res;
    const void*     w_post;
    const void*     scalar;
    const uint16_t* s[KTQI_AQ_MAX_PLANES];
    uint8_t*        out;
    uint16_t*       h;
    uint16_t*       xo;
    int64_t         x_pitch, x2_pitch, h_pitch, res_pitch, xo_pitch, out_ld;
    int64_t         M, K;
    int             planes;
    int             x_bf16;
    int             g_f32, wp_f32, scl_f32;
    float           eps, post_eps, wadd, limit;
    int             pad;
};
static_assert(sizeof(BwKtqiAqParams) ==
                  (9 + KTQI_AQ_MAX_PLANES) * sizeof(void*) + 8 * sizeof(int64_t) +
                  6 * sizeof(int) + 4 * sizeof(float),
              "BwKtqiAqParams must have zero implicit padding for CUDA Graph tape_diff");

__device__ __forceinline__ void bw_ktqi_aq_emit_plane(
    const BwKtqiAqParams& a, const uint16_t xraw[4], bool x_bf16,
    int64_t row, int64_t kb, int lane, int p, bool is_xb) {
    const int64_t nkb = a.K >> 7;
    const uint2 s2 = *reinterpret_cast<const uint2*>(a.s[p] + kb * 128 + lane * 4);
    const uint16_t sraw[4] = {
        static_cast<uint16_t>(s2.x & 0xFFFFu), static_cast<uint16_t>(s2.x >> 16),
        static_cast<uint16_t>(s2.y & 0xFFFFu), static_cast<uint16_t>(s2.y >> 16)
    };
    float    vf[4];
    uint16_t vh[4];
    bw_ktqi_rotate128_warp(xraw, x_bf16, sraw, lane, vf, vh);

    float amax = fmaxf(0.0f, fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))));
    amax = bw::warp_max_f32(amax);
    float sc = 0.0f, inv = 0.0f;
    bw_ktqi_a8_scale_inv(amax, &sc, &inv);

    const int8_t q0 = bw_ktqi_a8_q(vf[0], inv);
    const int8_t q1 = bw_ktqi_a8_q(vf[1], inv);
    const int8_t q2 = bw_ktqi_a8_q(vf[2], inv);
    const int8_t q3 = bw_ktqi_a8_q(vf[3], inv);

    uint8_t* const out_row = a.out + row * a.out_ld;
    if (is_xb) {
        const int64_t xbp = KTQI_AQ_XB_PLANE_BYTES(a.K);
        uint8_t* const pb = out_row + p * xbp;
        uint4 xb;
        xb.x = static_cast<uint32_t>(static_cast<uint8_t>(q0)) * 0x01010101u;
        xb.y = static_cast<uint32_t>(static_cast<uint8_t>(q1)) * 0x01010101u;
        xb.z = static_cast<uint32_t>(static_cast<uint8_t>(q2)) * 0x01010101u;
        xb.w = static_cast<uint32_t>(static_cast<uint8_t>(q3)) * 0x01010101u;
        *reinterpret_cast<uint4*>(pb + (kb * 128 + lane * 4) * 4) = xb;

        /* Even lanes (lane & 1 == 0) -> half 0; odd lanes (lane & 1 == 1) -> half 1. */
        int32_t s4 = static_cast<int32_t>(q0) + static_cast<int32_t>(q1) +
                     static_cast<int32_t>(q2) + static_cast<int32_t>(q3);
        s4 += __shfl_xor_sync(0xffffffffu, s4, 2);
        s4 += __shfl_xor_sync(0xffffffffu, s4, 4);
        s4 += __shfl_xor_sync(0xffffffffu, s4, 8);
        s4 += __shfl_xor_sync(0xffffffffu, s4, 16);
        if (lane == 0) reinterpret_cast<float*>(pb + 4 * a.K)[kb] = sc;
        if (lane < 2)  reinterpret_cast<int32_t*>(pb + 4 * a.K + 4 * nkb)[2 * kb + lane] = 126 * s4;
    } else {
        const uint32_t q4 = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        *reinterpret_cast<uint32_t*>(out_row + p * a.K + kb * 128 + lane * 4) = q4;
        if (lane == 0) reinterpret_cast<float*>(out_row + a.planes * a.K)[p * nkb + kb] = sc;
    }
}

template <int PRE, bool IS_XB>
__global__ __launch_bounds__(256, 4) void bw_ktqi_actq_elem_kernel(BwKtqiAqParams a) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t nkb  = a.K >> 7;
    const int64_t task = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    if (task >= a.M * nkb) return;
    const int64_t row = task / nkb;
    const int64_t kb  = task % nkb;
    const int64_t c   = kb * 128 + lane * 4;
    const uint16_t* const xr = a.x + row * a.x_pitch;

    uint16_t xraw[4];
    if constexpr (PRE == KTQI_AQ_PRE_NONE) {
        const uint2 xv = *reinterpret_cast<const uint2*>(xr + c);
        xraw[0] = static_cast<uint16_t>(xv.x & 0xFFFFu);
        xraw[1] = static_cast<uint16_t>(xv.x >> 16);
        xraw[2] = static_cast<uint16_t>(xv.y & 0xFFFFu);
        xraw[3] = static_cast<uint16_t>(xv.y >> 16);
    } else {
        constexpr bool kStacked = (PRE == KTQI_AQ_PRE_SILU_MUL || PRE == KTQI_AQ_PRE_GELU_MUL ||
                                   PRE == KTQI_AQ_PRE_SWIGLU_CLAMPED);
        const uint2 gv = *reinterpret_cast<const uint2*>(xr + c);
        const uint2 uv = kStacked ? *reinterpret_cast<const uint2*>(xr + a.K + c)
                                  : *reinterpret_cast<const uint2*>(a.x2 + row * a.x2_pitch + c);
        const uint16_t graw[4] = {
            static_cast<uint16_t>(gv.x & 0xFFFFu), static_cast<uint16_t>(gv.x >> 16),
            static_cast<uint16_t>(gv.y & 0xFFFFu), static_cast<uint16_t>(gv.y >> 16)
        };
        const uint16_t uraw[4] = {
            static_cast<uint16_t>(uv.x & 0xFFFFu), static_cast<uint16_t>(uv.x >> 16),
            static_cast<uint16_t>(uv.y & 0xFFFFu), static_cast<uint16_t>(uv.y >> 16)
        };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float gf = bw::bf16_to_f32(graw[e]);
            const float uf = bw::bf16_to_f32(uraw[e]);
            if constexpr (PRE == KTQI_AQ_PRE_SILU_MUL) {
                xraw[e] = bw::f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
            } else if constexpr (PRE == KTQI_AQ_PRE_GELU_MUL) {
                const float av = 0.5f * gf * (1.0f + tanhf(0.7978845608028654f *
                                                           (gf + 0.044715f * gf * gf * gf)));
                xraw[e] = bw::f32_to_bf16(av * uf);
            } else if constexpr (PRE == KTQI_AQ_PRE_SWIGLU_CLAMPED) {
                const float gc = fminf(gf, a.limit);
                const float uc = fminf(fmaxf(uf, -a.limit), a.limit);
                xraw[e] = bw::f32_to_bf16((gc / (1.0f + expf(-gc))) * uc);
            } else if constexpr (PRE == KTQI_AQ_PRE_SIGMOID_MUL) {
                const uint16_t sb = bw::f32_to_bf16(1.0f / (1.0f + expf(-uf)));
                xraw[e] = bw::f32_to_bf16(gf * bw::bf16_to_f32(sb));
            } else { /* KTQI_AQ_PRE_MUL */
                xraw[e] = bw::f32_to_bf16(gf * uf);
            }
        }
        if (a.h) {
            uint2 ho;
            ho.x = static_cast<uint32_t>(xraw[0]) | (static_cast<uint32_t>(xraw[1]) << 16);
            ho.y = static_cast<uint32_t>(xraw[2]) | (static_cast<uint32_t>(xraw[3]) << 16);
            *reinterpret_cast<uint2*>(a.h + row * a.h_pitch + c) = ho;
        }
    }

    const bool in_bf16 = (PRE != KTQI_AQ_PRE_NONE) || (a.x_bf16 != 0);
    for (int p = 0; p < a.planes; ++p) {
        bw_ktqi_aq_emit_plane(a, xraw, in_bf16, row, kb, lane, p, IS_XB);
    }
}

__device__ __forceinline__ float bw_ktqi_gain_at(const void* g, int64_t idx, int f32) {
    return f32 ? static_cast<const float*>(g)[idx]
               : bw::bf16_to_f32(static_cast<const uint16_t*>(g)[idx]);
}

/* 1 CTA (256 threads) per row: computes optional post-norm on res, residual add + optional layer
 * scalar -> xo, main RMSNorm -> h, and quantizes 1..6 planes into int8 or xb.
 * All reads for the reduction complete before __syncthreads(), making xo==x and h==res 100% safe. */
template <bool SANDWICH, bool IS_XB>
__global__ __launch_bounds__(256, 4) void bw_ktqi_actq_rmsnorm_kernel(BwKtqiAqParams a) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= a.M) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const uint16_t* const xr = a.x + row * a.x_pitch;
    const uint16_t* const rr = a.res ? (a.res + row * a.res_pitch) : nullptr;

    float s1 = 1.0f;
    float scl_f = 1.0f;
    if constexpr (SANDWICH) {
        if (a.scalar) scl_f = bw_ktqi_gain_at(a.scalar, 0, a.scl_f32);
        if (a.w_post && rr) {
            float ss1 = 0.0f;
            for (int64_t i = tid; i < a.K; i += 256) {
                const float v = bw::bf16_to_f32(rr[i]);
                ss1 += v * v;
            }
            const float tot1 = bw::block_sum_f32<256>(ss1);
            s1 = rsqrtf(tot1 / static_cast<float>(a.K) + a.post_eps);
        }
    }

    auto sw_comb = [&](uint16_t xh, uint16_t rh, int64_t idx) -> uint16_t {
        uint16_t bh = rh;
        if constexpr (SANDWICH) {
            if (a.w_post) {
                bh = bw::f32_to_bf16(bw::bf16_to_f32(rh) * s1 *
                                     (bw_ktqi_gain_at(a.w_post, idx, a.wp_f32) + a.wadd));
            }
        }
        uint16_t v = bw::f32_to_bf16(bw::bf16_to_f32(xh) + bw::bf16_to_f32(bh));
        if constexpr (SANDWICH) {
            if (a.scalar) v = bw::f32_to_bf16(bw::bf16_to_f32(v) * scl_f);
        }
        return v;
    };

    float ss = 0.0f;
    for (int64_t i = tid; i < a.K; i += 256) {
        float v;
        if (rr) {
            v = bw::bf16_to_f32(sw_comb(xr[i], rr[i], i));
        } else {
            v = bw::bf16_to_f32(xr[i]);
        }
        ss += v * v;
    }
    const float tot = bw::block_sum_f32<256>(ss);
    const float sc  = rsqrtf(tot / static_cast<float>(a.K) + a.eps);

    const int64_t nkb = a.K >> 7;
    for (int64_t kb = wid; kb < nkb; kb += 8) {
        const int64_t c = kb * 128 + lane * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(xr + c);
        uint16_t xraw[4] = {
            static_cast<uint16_t>(xv.x & 0xFFFFu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xFFFFu), static_cast<uint16_t>(xv.y >> 16)
        };
        if (rr) {
            const uint2 rv = *reinterpret_cast<const uint2*>(rr + c);
            const uint16_t rraw[4] = {
                static_cast<uint16_t>(rv.x & 0xFFFFu), static_cast<uint16_t>(rv.x >> 16),
                static_cast<uint16_t>(rv.y & 0xFFFFu), static_cast<uint16_t>(rv.y >> 16)
            };
#pragma unroll
            for (int e = 0; e < 4; ++e) xraw[e] = sw_comb(xraw[e], rraw[e], c + e);
            uint2 xoo;
            xoo.x = static_cast<uint32_t>(xraw[0]) | (static_cast<uint32_t>(xraw[1]) << 16);
            xoo.y = static_cast<uint32_t>(xraw[2]) | (static_cast<uint32_t>(xraw[3]) << 16);
            *reinterpret_cast<uint2*>(a.xo + row * a.xo_pitch + c) = xoo;
        }
        uint16_t hraw[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float gv = bw_ktqi_gain_at(a.g, c + e, a.g_f32);
            hraw[e] = bw::f32_to_bf16(bw::bf16_to_f32(xraw[e]) * sc * (gv + a.wadd));
        }
        if (a.h) {
            uint2 ho;
            ho.x = static_cast<uint32_t>(hraw[0]) | (static_cast<uint32_t>(hraw[1]) << 16);
            ho.y = static_cast<uint32_t>(hraw[2]) | (static_cast<uint32_t>(hraw[3]) << 16);
            *reinterpret_cast<uint2*>(a.h + row * a.h_pitch + c) = ho;
        }
        for (int p = 0; p < a.planes; ++p) {
            bw_ktqi_aq_emit_plane(a, hraw, true, row, kb, lane, p, IS_XB);
        }
    }
}

/* ================================================================== 2. ktqi_nt_prep kernel */

struct BwKtqiPrepParams {
    const uint16_t* x;
    const uint16_t* s[KTQI_PREP_MAX_PLANES];
    uint16_t*       out;
    int64_t         x_pitch, out_pitch;
    int64_t         M, K;
    int             planes;
    int             x_bf16;
};

__global__ __launch_bounds__(256, 4) void bw_ktqi_nt_prep_f16_kernel(BwKtqiPrepParams a) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t nkb  = a.K >> 7;
    const int64_t task = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    if (task >= a.M * nkb) return;
    const int64_t row = task / nkb;
    const int64_t kb  = task % nkb;
    const int64_t c   = kb * 128 + lane * 4;

    const uint2 xv = *reinterpret_cast<const uint2*>(a.x + row * a.x_pitch + c);
    const uint16_t xraw[4] = {
        static_cast<uint16_t>(xv.x & 0xFFFFu), static_cast<uint16_t>(xv.x >> 16),
        static_cast<uint16_t>(xv.y & 0xFFFFu), static_cast<uint16_t>(xv.y >> 16)
    };
    const bool x_bf16 = (a.x_bf16 != 0);

#pragma unroll
    for (int p = 0; p < KTQI_PREP_MAX_PLANES; ++p) {
        if (p >= a.planes) break;
        const uint2 sv = *reinterpret_cast<const uint2*>(a.s[p] + c);
        const uint16_t sraw[4] = {
            static_cast<uint16_t>(sv.x & 0xFFFFu), static_cast<uint16_t>(sv.x >> 16),
            static_cast<uint16_t>(sv.y & 0xFFFFu), static_cast<uint16_t>(sv.y >> 16)
        };
        float    vf[4];
        uint16_t vh[4];
        bw_ktqi_rotate128_warp(xraw, x_bf16, sraw, lane, vf, vh);
        uint2 ov;
        ov.x = static_cast<uint32_t>(vh[0]) | (static_cast<uint32_t>(vh[1]) << 16);
        ov.y = static_cast<uint32_t>(vh[2]) | (static_cast<uint32_t>(vh[3]) << 16);
        *reinterpret_cast<uint2*>(a.out + row * a.out_pitch + p * a.K + c) = ov;
    }
}

/* Internal A8 quantizer for arbitrary group size (a8t or a8g<G>) when aq is absent. */
__global__ __launch_bounds__(256, 4) void bw_ktqi_internal_actq_group_kernel(
    const uint16_t* __restrict__ x, int64_t x_pitch, int x_bf16,
    const uint16_t* __restrict__ suh, const uint16_t* __restrict__ suh1,
    uint8_t* __restrict__ out, int64_t out_ld,
    int64_t M, int64_t K, int64_t group, int mats) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t G    = K / group;
    const int64_t nbg  = group >> 7;
    const int64_t nkb  = K >> 7;
    const int64_t per  = M * G;
    const int64_t task = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    if (task >= per * mats) return;

    const int     mat = static_cast<int>(task / per);
    const int64_t rem = task % per;
    const int64_t row = rem / G;
    const int64_t g   = rem % G;
    const int64_t kb0 = g * nbg;
    const uint16_t* const xr = x + row * x_pitch;
    const uint16_t* const su = mat ? suh1 : suh;

    float amax = 0.0f;
    for (int64_t b = 0; b < nbg; ++b) {
        const int64_t c = (kb0 + b) * 128 + lane * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(xr + c);
        const uint2 sv = *reinterpret_cast<const uint2*>(su + c);
        const uint16_t xraw[4] = {
            static_cast<uint16_t>(xv.x & 0xFFFFu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xFFFFu), static_cast<uint16_t>(xv.y >> 16)
        };
        const uint16_t sraw[4] = {
            static_cast<uint16_t>(sv.x & 0xFFFFu), static_cast<uint16_t>(sv.x >> 16),
            static_cast<uint16_t>(sv.y & 0xFFFFu), static_cast<uint16_t>(sv.y >> 16)
        };
        float vf[4]; uint16_t vh[4];
        bw_ktqi_rotate128_warp(xraw, x_bf16 != 0, sraw, lane, vf, vh);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))));
    }
    amax = bw::warp_max_f32(amax);
    float sc = 1.0f, inv = 0.0f;
    bw_ktqi_a8_scale_inv(amax, &sc, &inv);

    uint8_t* const out_row = out + row * out_ld;
    float*   const so      = reinterpret_cast<float*>(out_row + mats * K);
    for (int64_t b = 0; b < nbg; ++b) {
        const int64_t c = (kb0 + b) * 128 + lane * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(xr + c);
        const uint2 sv = *reinterpret_cast<const uint2*>(su + c);
        const uint16_t xraw[4] = {
            static_cast<uint16_t>(xv.x & 0xFFFFu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xFFFFu), static_cast<uint16_t>(xv.y >> 16)
        };
        const uint16_t sraw[4] = {
            static_cast<uint16_t>(sv.x & 0xFFFFu), static_cast<uint16_t>(sv.x >> 16),
            static_cast<uint16_t>(sv.y & 0xFFFFu), static_cast<uint16_t>(sv.y >> 16)
        };
        float vf[4]; uint16_t vh[4];
        bw_ktqi_rotate128_warp(xraw, x_bf16 != 0, sraw, lane, vf, vh);
        const uint32_t q4 = (static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[0], inv)))) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[1], inv))) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[2], inv))) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[3], inv))) << 24);
        *reinterpret_cast<uint32_t*>(out_row + mat * K + (kb0 + b) * 128 + lane * 4) = q4;
        if (lane == 0) so[mat * nkb + kb0 + b] = sc;
    }
}

/* ================================================================== 3. ktqi_dense kernels */

/* 3a. Decode byte-sum GEMV (M = 1..8, a8g128, dp4a.u32.s32 + deterministic Split-K + r16 + span + suh1).
 * Grid (N / 128, 1, SK), Block 128 (4 warps, 2 row tiles per warp = full 128-row Hadamard block). */
template <int TT>
__global__ __launch_bounds__(128, (TT >= 8 ? 2 : 4)) void bw_ktqi_mad_gemv_kernel(
    const uint8_t* __restrict__ aq_xb, int64_t aq_ld, int aq_plane,
    const uint32_t* __restrict__ tiles, int64_t nt_stride, int64_t row0,
    const uint16_t* __restrict__ svh,
    void* __restrict__ Y, uint32_t y_dt, int64_t y_pitch,
    float* __restrict__ partial,
    int64_t M, int64_t N, int64_t K, int m, int stacked, int r16, int SK) {
    const int64_t cb = static_cast<int64_t>(blockIdx.x);
    const int     sk = static_cast<int>(blockIdx.z);
    if (cb * 128 >= N || sk >= SK) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int nw   = m >> 1;
    const int64_t nkb    = K >> 7;
    const int64_t kb_beg = (nkb * sk) / SK;
    const int64_t kb_end = (nkb * (sk + 1)) / SK;
    const int mat        = (stacked && cb * 128 >= (N >> 1)) ? 1 : 0;
    const int64_t xbp    = KTQI_AQ_XB_PLANE_BYTES(K);
    const uint8_t* const plane_base = aq_xb + static_cast<int64_t>(aq_plane + mat) * xbp;

    /* Per-lane tile mapping: lane = 4*col_lo + r_grp; covers cols {col_lo, col_lo+8} and
     * 4 k-rows r_idx = 2*r_grp + {0, 1, 8, 9}. The 4 lanes sharing col_lo partition all 16 k-rows! */
    const int col_lo = lane >> 2;
    const int r_grp  = lane & 3;
    const int r_off[4] = { 2 * r_grp, 2 * r_grp + 1, 2 * r_grp + 8, 2 * r_grp + 9 };

    __shared__ uint32_t s_words[4][64];
    __shared__ int32_t  s_xb[TT >= 8 ? TT : 1][16];
    __shared__ float    s_out[TT][128];

    float acc[2][2][TT]; /* [tile_in_warp 0..1][col_hi 0..1][t 0..TT-1] */
#pragma unroll
    for (int tw = 0; tw < 2; ++tw)
#pragma unroll
        for (int ch = 0; ch < 2; ++ch)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[tw][ch][t] = 0.0f;

    const int64_t tn_base = (row0 >> 4) + cb * 8 + wid * 2;

    for (int64_t kb = kb_beg; kb < kb_end; ++kb) {
        int32_t ai[2][2][TT];
#pragma unroll
        for (int tw = 0; tw < 2; ++tw)
#pragma unroll
            for (int ch = 0; ch < 2; ++ch)
#pragma unroll
                for (int t = 0; t < TT; ++t) ai[tw][ch][t] = 0;

        for (int u = 0; u < 8; ++u) {
            const int64_t tk = kb * 8 + u;
            const int64_t k_base = tk * 16;

            int32_t xv_reg[TT <= 4 ? TT : 1][4];
            if constexpr (TT >= 8) {
                /* Cooperatively stage 16 xb words per token into SMEM (saves 32 regs/thread at TT=8). */
                for (int idx = tid; idx < TT * 16; idx += 128) {
                    const int t = idx >> 4;
                    const int r = idx & 15;
                    const int64_t rt = (t < M) ? t : 0;
                    const uint32_t* xb_row = reinterpret_cast<const uint32_t*>(plane_base + rt * aq_ld);
                    s_xb[t][r] = static_cast<int32_t>(xb_row[k_base + r]);
                }
                __syncthreads();
            } else {
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const int64_t rt = (t < M) ? t : 0;
                    const uint32_t* xb_row = reinterpret_cast<const uint32_t*>(plane_base + rt * aq_ld);
#pragma unroll
                    for (int e = 0; e < 4; ++e) xv_reg[t][e] = static_cast<int32_t>(xb_row[k_base + r_off[e]]);
                }
            }

#pragma unroll
            for (int tw = 0; tw < 2; ++tw) {
                const uint32_t* tptr = tiles + (tk * nt_stride + tn_base + tw) * nw;
                for (int w = lane; w < nw; w += 32) s_words[wid][w] = tptr[w];
                __syncwarp();

                uint32_t h0[4], h1[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    h0[e] = bw_ktqi_decode_pos_hash(s_words[wid], m, lane * 8 + e);
                    h1[e] = bw_ktqi_decode_pos_hash(s_words[wid], m, lane * 8 + 4 + e);
                }
                __syncwarp(); /* Prevent WAR hazard on s_words[wid] before next tw/u load. */
#pragma unroll
                for (int t = 0; t < TT; ++t) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        int32_t xv;
                        if constexpr (TT >= 8) xv = s_xb[t][r_off[e]];
                        else                   xv = xv_reg[t][e];
                        ai[tw][0][t] = bw_iqr_dev::dp4a_u32_s32(h0[e], xv, ai[tw][0][t]);
                        ai[tw][1][t] = bw_iqr_dev::dp4a_u32_s32(h1[e], xv, ai[tw][1][t]);
                    }
                }
            }
            if constexpr (TT >= 8) __syncthreads(); /* Prevent WAR hazard on s_xb before next u load. */
        }

        /* Combine the 4 k-row lanes (r_grp 0..3) to get the exact 128-K integer dot product,
         * subtract total block bias = bias[2*kb] + bias[2*kb+1], and scale by sa[kb]. */
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int64_t rt = (t < M) ? t : 0;
            const uint8_t* pb = plane_base + rt * aq_ld;
            const float   sa = reinterpret_cast<const float*>(pb + 4 * K)[kb];
            const int32_t* bp = reinterpret_cast<const int32_t*>(pb + 4 * K + 4 * nkb);
            const int32_t bs = bp[2 * kb] + bp[2 * kb + 1];
#pragma unroll
            for (int tw = 0; tw < 2; ++tw) {
#pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    int32_t d = ai[tw][ch][t];
                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                    d += __shfl_xor_sync(0xffffffffu, d, 2);
                    acc[tw][ch][t] = fmaf(static_cast<float>(d - bs), sa, acc[tw][ch][t]);
                }
            }
        }
    }

    const float step = bw::f16_to_f32(0x26EEu);
    if (SK > 1) {
        if (r_grp == 0) {
            const int64_t sk_base = static_cast<int64_t>(sk) * M * N;
#pragma unroll
            for (int tw = 0; tw < 2; ++tw) {
#pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    const int64_t out_n = cb * 128 + (wid * 2 + tw) * 16 + ch * 8 + col_lo;
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (t < M) partial[sk_base + t * N + out_n] = acc[tw][ch][t] * step;
                    }
                }
            }
        }
        return;
    }

    if (r_grp == 0) {
#pragma unroll
        for (int tw = 0; tw < 2; ++tw) {
#pragma unroll
            for (int ch = 0; ch < 2; ++ch) {
                const int local_n = (wid * 2 + tw) * 16 + ch * 8 + col_lo;
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t < M) s_out[t][local_n] = acc[tw][ch][t] * step;
                }
            }
        }
    }
    __syncthreads();

    for (int t = wid; t < M; t += 4) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = s_out[t][lane * 4 + e];
        bw_ktqi_epilogue_warp_store(v, lane, t, cb, N, row0, r16, svh, Y, y_dt, y_pitch);
    }
}

/* Cooperative warp decode of one 16x128 weight strip (8 k-tiles `tk = 8*kb + 0..7`, fixed row tile `tn`)
 * into SMEM `dst_i8[16][144]` (for IMMA) or `dst_f16[16][136]` (for FP16 HMMA). */
__device__ __forceinline__ void bw_ktqi_decode_strip_i8(
    const uint32_t* __restrict__ tiles, int64_t nt_stride, int64_t tn, int64_t kb, int m,
    uint32_t* __restrict__ w_smem, int8_t (*dst_i8)[144], int lane) {
    const int nw     = m >> 1;
    const int col_lo = lane >> 2;
    const int r_grp  = lane & 3;
    const int r_off[4] = { 2 * r_grp, 2 * r_grp + 1, 2 * r_grp + 8, 2 * r_grp + 9 };
    for (int u = 0; u < 8; ++u) {
        const int64_t tk = kb * 8 + u;
        const uint32_t* tptr = tiles + (tk * nt_stride + tn) * nw;
        for (int w = lane; w < nw; w += 32) w_smem[w] = tptr[w];
        __syncwarp();
        const int k0 = u * 16;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t h0 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + e);
            const uint32_t h1 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + 4 + e);
            dst_i8[col_lo][k0 + r_off[e]]     = static_cast<int8_t>(bw_ktqi_hash_to_q(h0));
            dst_i8[col_lo + 8][k0 + r_off[e]] = static_cast<int8_t>(bw_ktqi_hash_to_q(h1));
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void bw_ktqi_decode_strip_f16(
    const uint32_t* __restrict__ tiles, int64_t nt_stride, int64_t tn, int64_t kb, int m,
    uint32_t* __restrict__ w_smem, uint16_t (*dst_f16)[136], int lane) {
    const int nw     = m >> 1;
    const int col_lo = lane >> 2;
    const int r_grp  = lane & 3;
    const int r_off[4] = { 2 * r_grp, 2 * r_grp + 1, 2 * r_grp + 8, 2 * r_grp + 9 };
    for (int u = 0; u < 8; ++u) {
        const int64_t tk = kb * 8 + u;
        const uint32_t* tptr = tiles + (tk * nt_stride + tn) * nw;
        for (int w = lane; w < nw; w += 32) w_smem[w] = tptr[w];
        __syncwarp();
        const int k0 = u * 16;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t h0 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + e);
            const uint32_t h1 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + 4 + e);
            dst_f16[col_lo][k0 + r_off[e]]     = bw::f32_to_f16(static_cast<float>(bw_ktqi_hash_to_q(h0)));
            dst_f16[col_lo + 8][k0 + r_off[e]] = bw::f32_to_f16(static_cast<float>(bw_ktqi_hash_to_q(h1)));
        }
        __syncwarp();
    }
}

/* 3b. INT8 Tensor Core IMMA Verify & Prefill (BM=16 for M=9..64 with Split-K; BM=64 for M>64).
 * Grid (N / 128, (M + BM - 1) / BM, SK), Block 256 (8 warps, each owns 16 N-rows = full 128-row block). */
template <int BM>
__global__ __launch_bounds__(256, (BM >= 64 ? 1 : 2)) void bw_ktqi_mad_imma_kernel(
    const uint8_t* __restrict__ aq_i8, int64_t aq_ld, int aq_plane, int aq_planes,
    const uint32_t* __restrict__ tiles, int64_t nt_stride, int64_t row0,
    const uint16_t* __restrict__ svh,
    void* __restrict__ Y, uint32_t y_dt, int64_t y_pitch,
    float* __restrict__ partial,
    int64_t M, int64_t N, int64_t K, int m, int stacked, int r16, int SK) {
    static_assert(BM == 16 || BM == 64, "BM must be 16 or 64");
    constexpr int kMTiles = BM / 16;

    const int64_t cb = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int     sk = static_cast<int>(blockIdx.z);
    if (cb * 128 >= N || m0 >= M || sk >= SK) return;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wid     = tid >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t nkb    = K >> 7;
    const int64_t kb_beg = (nkb * sk) / SK;
    const int64_t kb_end = (nkb * (sk + 1)) / SK;
    const int mat        = (stacked && cb * 128 >= (N >> 1)) ? 1 : 0;
    const int p_idx      = aq_plane + mat;
    const int64_t tn     = (row0 >> 4) + cb * 8 + wid;

    union alignas(16) SmemImma {
        struct {
            alignas(16) int8_t   W[8][16][144];
            alignas(16) int8_t   A[BM][144];
            alignas(16) uint32_t tw[8][64];
        } tile;
        alignas(16) float out[16][128];
    };
    __shared__ SmemImma sm;

    float acc[kMTiles][2][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mt][nt][r] = 0.0f;

    for (int64_t kb = kb_beg; kb < kb_end; ++kb) {
        /* 1. Each warp decodes its 16x128 weight strip into sm.tile.W[wid][16][144]. */
        bw_ktqi_decode_strip_i8(tiles, nt_stride, tn, kb, m, sm.tile.tw[wid], sm.tile.W[wid], lane);

        /* 2. All 8 warps cooperatively load BM x 128 int8 activations into sm.tile.A[BM][144]. */
        for (int mr = wid; mr < BM; mr += 8) {
            const int64_t gm = m0 + mr;
            uint32_t a4 = 0u;
            if (gm < M) {
                const uint8_t* rowb = aq_i8 + gm * aq_ld;
                a4 = *reinterpret_cast<const uint32_t*>(rowb + p_idx * K + kb * 128 + lane * 4);
            }
            *reinterpret_cast<uint32_t*>(&sm.tile.A[mr][lane * 4]) = a4;
        }
        __syncthreads();

        /* 3. Tensor Core m16n8k32 IMMA over kk = 0, 32, 64, 96. */
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int64_t gm0 = m0 + mt * 16 + groupID;
            const int64_t gm8 = gm0 + 8;
            const float sa0 = (gm0 < M)
                ? reinterpret_cast<const float*>(aq_i8 + gm0 * aq_ld + aq_planes * K)[p_idx * nkb + kb]
                : 0.0f;
            const float sa8 = (gm8 < M)
                ? reinterpret_cast<const float*>(aq_i8 + gm8 * aq_ld + aq_planes * K)[p_idx * nkb + kb]
                : 0.0f;

            int32_t c[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[mt * 16 + groupID][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[mt * 16 + groupID + 8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[mt * 16 + groupID][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[mt * 16 + groupID + 8][kk + 16 + tid4 * 4]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 16 + tid4 * 4]);
                    bw_iqr_dev::mma_s8_m16n8k32(c[nt][0], c[nt][1], c[nt][2], c[nt][3],
                                                a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[mt][nt][0] = fmaf(static_cast<float>(c[nt][0]), sa0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(static_cast<float>(c[nt][1]), sa0, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(static_cast<float>(c[nt][2]), sa8, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(static_cast<float>(c[nt][3]), sa8, acc[mt][nt][3]);
            }
        }
        __syncthreads();
    }

    const float step = bw::f16_to_f32(0x26EEu);
    if (SK > 1) {
        const int64_t sk_base = static_cast<int64_t>(sk) * M * N;
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int64_t gm0 = m0 + mt * 16 + groupID;
            const int64_t gm8 = gm0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int64_t gn0 = cb * 128 + wid * 16 + nt * 8 + tid4 * 2;
                if (gm0 < M) {
                    partial[sk_base + gm0 * N + gn0 + 0] = acc[mt][nt][0] * step;
                    partial[sk_base + gm0 * N + gn0 + 1] = acc[mt][nt][1] * step;
                }
                if (gm8 < M) {
                    partial[sk_base + gm8 * N + gn0 + 0] = acc[mt][nt][2] * step;
                    partial[sk_base + gm8 * N + gn0 + 1] = acc[mt][nt][3] * step;
                }
            }
        }
        return;
    }

    /* Inline FWHT-128 + svh + r16 epilogue, 16 M-rows at a time through sm.out[16][128]. */
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ln0 = wid * 16 + nt * 8 + tid4 * 2;
            sm.out[groupID][ln0 + 0]     = acc[mt][nt][0] * step;
            sm.out[groupID][ln0 + 1]     = acc[mt][nt][1] * step;
            sm.out[groupID + 8][ln0 + 0] = acc[mt][nt][2] * step;
            sm.out[groupID + 8][ln0 + 1] = acc[mt][nt][3] * step;
        }
        __syncthreads();
        for (int r = wid; r < 16; r += 8) {
            const int64_t gm = m0 + mt * 16 + r;
            if (gm < M) {
                float v[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) v[e] = sm.out[r][lane * 4 + e];
                bw_ktqi_epilogue_warp_store(v, lane, gm, cb, N, row0, r16, svh, Y, y_dt, y_pitch);
            }
        }
    }
}

/* 3c. FP16 Tensor Core HMMA (`act=f16`, `aq_f16`, or `noa8`/`r16` fallback).
 * Grid (N / 128, (M + 15) / 16, SK), Block 256 (8 warps, full 128-row Hadamard block). */
__global__ __launch_bounds__(256, 2) void bw_ktqi_f16_hmma_kernel(
    const uint16_t* __restrict__ xr_f16, int64_t xr_pitch, int aq_plane,
    const uint32_t* __restrict__ tiles, int64_t nt_stride, int64_t row0,
    const uint16_t* __restrict__ svh,
    void* __restrict__ Y, uint32_t y_dt, int64_t y_pitch,
    float* __restrict__ partial,
    int64_t M, int64_t N, int64_t K, int m, int stacked, int r16, int SK) {
    const int64_t cb = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 16;
    const int     sk = static_cast<int>(blockIdx.z);
    if (cb * 128 >= N || m0 >= M || sk >= SK) return;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wid     = tid >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t nkb    = K >> 7;
    const int64_t kb_beg = (nkb * sk) / SK;
    const int64_t kb_end = (nkb * (sk + 1)) / SK;
    const int mat        = (stacked && cb * 128 >= (N >> 1)) ? 1 : 0;
    const int p_idx      = aq_plane + mat;
    const int64_t tn     = (row0 >> 4) + cb * 8 + wid;

    union alignas(16) SmemHmma {
        struct {
            alignas(16) uint16_t W[8][16][136];
            alignas(16) uint16_t A[16][136];
            alignas(16) uint32_t tw[8][64];
        } tile;
        alignas(16) float out[16][128];
    };
    __shared__ SmemHmma sm;

    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

    for (int64_t kb = kb_beg; kb < kb_end; ++kb) {
        bw_ktqi_decode_strip_f16(tiles, nt_stride, tn, kb, m, sm.tile.tw[wid], sm.tile.W[wid], lane);

        /* Load 16 x 128 f16 activations cooperatively (4 f16s per lane). */
        for (int mr = wid; mr < 16; mr += 8) {
            const int64_t gm = m0 + mr;
            uint2 v = make_uint2(0u, 0u);
            if (gm < M) {
                v = *reinterpret_cast<const uint2*>(xr_f16 + gm * xr_pitch + p_idx * K + kb * 128 + lane * 4);
            }
            *reinterpret_cast<uint2*>(&sm.tile.A[mr][lane * 4]) = v;
        }
        __syncthreads();

        /* Tensor Core m16n8k16 FP16 HMMA over kk = 0..112 step 16. */
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID][kk + tid4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID + 8][kk + tid4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID][kk + 8 + tid4 * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID + 8][kk + 8 + tid4 * 2]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 8 + tid4 * 2]);
                bw_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float step = bw::f16_to_f32(0x26EEu);
    if (SK > 1) {
        const int64_t sk_base = static_cast<int64_t>(sk) * M * N;
        const int64_t gm0 = m0 + groupID;
        const int64_t gm8 = gm0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int64_t gn0 = cb * 128 + wid * 16 + nt * 8 + tid4 * 2;
            if (gm0 < M) {
                partial[sk_base + gm0 * N + gn0 + 0] = acc[nt][0] * step;
                partial[sk_base + gm0 * N + gn0 + 1] = acc[nt][1] * step;
            }
            if (gm8 < M) {
                partial[sk_base + gm8 * N + gn0 + 0] = acc[nt][2] * step;
                partial[sk_base + gm8 * N + gn0 + 1] = acc[nt][3] * step;
            }
        }
        return;
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int ln0 = wid * 16 + nt * 8 + tid4 * 2;
        sm.out[groupID][ln0 + 0]     = acc[nt][0] * step;
        sm.out[groupID][ln0 + 1]     = acc[nt][1] * step;
        sm.out[groupID + 8][ln0 + 0] = acc[nt][2] * step;
        sm.out[groupID + 8][ln0 + 1] = acc[nt][3] * step;
    }
    __syncthreads();

    for (int r = wid; r < 16; r += 8) {
        const int64_t gm = m0 + r;
        if (gm < M) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = sm.out[r][lane * 4 + e];
            bw_ktqi_epilogue_warp_store(v, lane, gm, cb, N, row0, r16, svh, Y, y_dt, y_pitch);
        }
    }
}

/* 3d. Deterministic Split-K reduce + FWHT-128 + svh + r16 epilogue.
 * Grid (N / 128, M), Block 32 (1 warp per 128-row output block). */
__global__ __launch_bounds__(32, 16) void bw_ktqi_splitk_epilogue_kernel(
    const float* __restrict__ partial,
    const uint16_t* __restrict__ svh,
    void* __restrict__ Y, uint32_t y_dt, int64_t y_pitch,
    int64_t M, int64_t N, int64_t row0, int r16, int SK) {
    const int64_t cb = static_cast<int64_t>(blockIdx.x);
    const int64_t mi = static_cast<int64_t>(blockIdx.y);
    if (cb * 128 >= N || mi >= M) return;
    const int lane = threadIdx.x & 31;
    const int64_t s0 = cb * 128 + lane * 4;

    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int sk = 0; sk < SK; ++sk) {
        const float4 p = *reinterpret_cast<const float4*>(partial + (static_cast<int64_t>(sk) * M + mi) * N + s0);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    bw_ktqi_epilogue_warp_store(v, lane, mi, cb, N, row0, r16, svh, Y, y_dt, y_pitch);
}

/* ================================================================== 4. ktqi_rerank kernels */

/* 4a. Candidate-only 128-row Hadamard block decode + dot + Hadamard cone for element j.
 * Exact bit-for-bit summation order of ktqi_rerank.h:26-33:
 *   z_i = (A_0 + A_1) * step, A_h = fmaf-chained over cc -> tq (4*h..+3) -> rt (0..15).
 * Grid (R, M), Block 256 (8 warps = 1 warp per 16-row strip st; lane = 16*hf + ct). */
__device__ __forceinline__ int bw_ktqi_tile_pos(int r, int c) {
    const int lane = 4 * (c & 7) + ((r & 7) >> 1);
    const int j    = 4 * (c >> 3) + ((r & 1) | ((r >> 3) << 1));
    return 8 * lane + j;
}

__global__ __launch_bounds__(256, 2) void bw_ktqi_rerank_score_kernel(
    const uint16_t* __restrict__ xr_f16,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    const int32_t* __restrict__ idx_in, int64_t in_pitch,
    float* __restrict__ scores,
    int64_t M, int64_t R, int64_t N, int64_t K, int64_t voff, int m, int r16) {
    const int64_t r  = static_cast<int64_t>(blockIdx.x);
    const int64_t mi = static_cast<int64_t>(blockIdx.y);
    if (r >= R || mi >= M) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int st   = tid >> 5;   /* strip 0..7 */
    const int hf   = lane >> 4;  /* half 0..1 */
    const int ct   = lane & 15;  /* column 0..15 within strip */

    const int32_t gid = idx_in[mi * in_pitch + r];
    const bool valid  = (gid >= 0 && static_cast<int64_t>(gid) >= voff &&
                         (static_cast<int64_t>(gid) - voff) < N);
    if (!valid) {
        if (tid == 0) scores[mi * R + r] = -INFINITY;
        return;
    }

    const int64_t local = static_cast<int64_t>(gid) - voff;
    const int64_t s = bw_ktqi_rerank_src(local, N, r16);
    const int64_t b = s >> 7;
    const int     j = static_cast<int>(s & 127);

    const int nw = m >> 1;
    const int64_t nt_total = N >> 4;
    const int64_t nkb      = K >> 7;
    const int64_t tn       = b * 8 + st;

    __shared__ uint32_t s_words[8][2][64];
    __shared__ float    s_z[128];

    const uint16_t* const xrow = xr_f16 + mi * K;
    const float step = bw::f16_to_f32(0x26EEu);

    float acc = 0.0f;
    for (int64_t cc = 0; cc < nkb; ++cc) {
#pragma unroll
        for (int tq = 0; tq < 4; ++tq) {
            const int64_t tk = cc * 8 + hf * 4 + tq;
            const uint32_t* tptr = tiles + (tk * nt_total + tn) * nw;
            for (int w = ct; w < nw; w += 16) s_words[st][hf][w] = tptr[w];
            __syncwarp();
            const uint16_t* const xk = xrow + tk * 16;
#pragma unroll
            for (int rt = 0; rt < 16; ++rt) {
                const int pos = bw_ktqi_tile_pos(rt, ct);
                const float q = static_cast<float>(bw_ktqi_hash_to_q(
                    bw_ktqi_decode_pos_hash(s_words[st][hf], m, pos)));
                acc = fmaf(q, bw::f16_to_f32(xk[rt]), acc);
            }
            __syncwarp(); /* Prevent WAR hazard on s_words[st][hf] before next tq load. */
        }
    }

    const float other = __shfl_xor_sync(0xffffffffu, acc, 16);
    if (hf == 0) {
        s_z[st * 16 + ct] = (acc + other) * step;
    }
    __syncthreads();

    /* Exact Hadamard cone for element j in [0, 127]: two-phase barrier avoids all WAR races. */
    for (int w = 64, h = 1; w >= 1; w >>= 1, h <<= 1) {
        float out_v = 0.0f;
        if (tid < w) {
            const float a = s_z[2 * tid], bval = s_z[2 * tid + 1];
            out_v = (j & h) ? (a - bval) : (a + bval);
        }
        __syncthreads();
        if (tid < w) s_z[tid] = out_v;
        __syncthreads();
    }
    if (tid == 0) {
        scores[mi * R + r] = (s_z[0] * kKtqiRS) * bw::f16_to_f32(svh[s]);
    }
}

__device__ __forceinline__ bool bw_ktqi_better_cand(float va, int32_t ia, int ca,
                                                    float vb, int32_t ib, int cb) {
    if (isnan(va)) va = -INFINITY;
    if (isnan(vb)) vb = -INFINITY;
    return (va > vb) || (va == vb && (ia < ib || (ia == ib && ca < cb)));
}

/* 4b. Deterministic parallel rank sort (R <= 256), safe for in-place idx == idx_in. */
__global__ __launch_bounds__(256, 4) void bw_ktqi_rerank_sort_kernel(
    const int32_t* idx_in, int64_t in_pitch,
    const float* __restrict__ scores,
    int32_t* idx_out, int64_t idx_pitch,
    float* __restrict__ val_out, int64_t val_pitch,
    float* __restrict__ pairs,
    int64_t M, int64_t R, int64_t N, int64_t voff) {
    const int64_t mi = static_cast<int64_t>(blockIdx.x);
    if (mi >= M) return;
    const int tid = threadIdx.x;

    __shared__ int32_t s_id[KTQI_RERANK_MAX_R];
    __shared__ float   s_sc[KTQI_RERANK_MAX_R];
    __shared__ uint8_t s_ok[KTQI_RERANK_MAX_R];

    if (tid < R) {
        const int32_t gid = idx_in[mi * in_pitch + tid];
        const bool valid  = (gid >= 0 && static_cast<int64_t>(gid) >= voff &&
                             (static_cast<int64_t>(gid) - voff) < N);
        s_id[tid] = gid;
        s_ok[tid] = valid ? 1 : 0;
        s_sc[tid] = valid ? scores[mi * R + tid] : -INFINITY;
    }
    __syncthreads();

    if (tid >= R) return;
    int nv = 0;
    for (int d = 0; d < R; ++d) nv += s_ok[d];

    int32_t* const io = idx_out + mi * idx_pitch;
    float*   const vo = val_out + mi * val_pitch;
    float*   const po = pairs ? (pairs + mi * R * 2) : nullptr;

    if (s_ok[tid]) {
        int rank = 0;
        const float   vc = s_sc[tid];
        const int32_t ic = s_id[tid];
        for (int d = 0; d < R; ++d) {
            if (d != tid && s_ok[d] && bw_ktqi_better_cand(s_sc[d], s_id[d], d, vc, ic, tid)) ++rank;
        }
        io[rank] = ic;
        vo[rank] = vc;
        if (po) {
            po[rank * 2 + 0] = __int_as_float(ic);
            po[rank * 2 + 1] = vc;
        }
    }
    if (tid >= nv) {
        const int32_t pad = -1;
        io[tid] = pad;
        vo[tid] = -INFINITY;
        if (po) {
            po[tid * 2 + 0] = __int_as_float(pad);
            po[tid * 2 + 1] = -INFINITY;
        }
    }
}

/* ================================================================== host validation helpers */

int64_t flat_width(const RadTensor* t) {
    if (!t || t->rank < 2 || t->rank > 3) return -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->shape[0] < 0 || t->shape[1] <= 0) return -1;
    if (t->rank == 3) {
        if (t->shape[2] <= 0 || t->stride[1] != t->shape[2]) return -1;
    }
    int64_t w = t->shape[1];
    if (t->rank == 3 && !mul_ok(w, t->shape[2], &w)) return -1;
    return t->stride[0] >= w ? w : -1;
}

int64_t pitch2(const RadTensor* t, int64_t rows, int64_t width) {
    if (!t || rows < 0 || width <= 0 || t->rank < 1 || t->rank > 3 || t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) {
        int64_t need = 0;
        return (mul_ok(rows, width, &need) && t->shape[0] >= need) ? width : -1;
    }
    if (t->shape[0] < rows || t->shape[1] <= 0) return -1;
    int64_t w = t->shape[1];
    if (t->rank == 3) {
        if (t->shape[2] <= 0 || t->stride[1] != t->shape[2]) return -1;
        if (!mul_ok(w, t->shape[2], &w)) return -1;
    }
    if (w != width || t->stride[0] < width) return -1;
    return t->stride[0];
}

}  /* namespace */

/* ================================================================== C launch shims */

extern "C" {

int bw_rad_ktqi_actq(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < KTQI_AQ_N_OPD_MIN) return RAD_E_INVAL;
    int64_t M_param = 0, K = 0;
    int planes = 0, pre = 0;
    const int rc = ktqi_aq_parse(a->p, a->n_p, &M_param, &K, &planes, &pre);
    if (rc != RAD_OK) return rc;
    const int form      = ktqi_aq_form_parse(rad_param_gets(a->p, a->n_p, "form", 0));
    const int has_res   = ktqi_aq_res(a->p, a->n_p);
    const int has_post  = ktqi_aq_post(a->p, a->n_p);
    const int has_scale = ktqi_aq_scale(a->p, a->n_p);
    const int64_t rowb  = (form == KTQI_AQ_FORM_XB) ? ktqi_aq_xb_row_bytes(K, planes)
                                                    : ktqi_aq_row_bytes(K, planes);

    const RadTensor* tx  = rad_arg_in(a, KTQI_AQ_X);
    const RadTensor* to  = rad_arg_in(a, KTQI_AQ_OUT);
    const RadTensor* tx2 = a->n_t > KTQI_AQ_X2     ? rad_arg_in(a, KTQI_AQ_X2)     : nullptr;
    const RadTensor* tg  = a->n_t > KTQI_AQ_G      ? rad_arg_in(a, KTQI_AQ_G)      : nullptr;
    const RadTensor* th  = a->n_t > KTQI_AQ_H      ? rad_arg_in(a, KTQI_AQ_H)      : nullptr;
    const RadTensor* tr  = a->n_t > KTQI_AQ_RES    ? rad_arg_in(a, KTQI_AQ_RES)    : nullptr;
    const RadTensor* txo = a->n_t > KTQI_AQ_XO     ? rad_arg_in(a, KTQI_AQ_XO)     : nullptr;
    const RadTensor* twp = a->n_t > KTQI_AQ_WPOST  ? rad_arg_in(a, KTQI_AQ_WPOST)  : nullptr;
    const RadTensor* tsc = a->n_t > KTQI_AQ_SCALAR ? rad_arg_in(a, KTQI_AQ_SCALAR) : nullptr;
    if (!tx || !to || !tx->data || !to->data) return RAD_E_INVAL;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (pre != KTQI_AQ_PRE_NONE && tx->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rad_dtype_bytes(to->dtype, 1) != 1) return RAD_E_DTYPE;

    const int64_t xw = flat_width(tx), T = tx->shape[0];
    const bool stacked_pre = (pre == KTQI_AQ_PRE_SILU_MUL || pre == KTQI_AQ_PRE_GELU_MUL ||
                              pre == KTQI_AQ_PRE_SWIGLU_CLAMPED);
    const bool x2_pre      = (pre == KTQI_AQ_PRE_MUL || pre == KTQI_AQ_PRE_SIGMOID_MUL);
    if (xw < (stacked_pre ? 2 * K : K) || T < 1 || to->rank != 2 || to->shape[0] < T ||
        to->shape[1] < rowb || to->stride[1] != 1 ||
        to->stride[0] < to->shape[1] || to->stride[0] % (form == KTQI_AQ_FORM_XB ? 256 : 4) != 0 ||
        (form == KTQI_AQ_FORM_XB && T > KTQI_AQ_XB_MAX_ROWS))
        return RAD_E_SHAPE;
    if (!rad_ptr_aligned(tx->data, 8) || (tx->stride[0] * 2) % 8 != 0 ||
        !rad_ptr_aligned(to->data, form == KTQI_AQ_FORM_XB ? 256 : 16))
        return RAD_E_ALIGN;

    BwKtqiAqParams q{};
    for (int i = 0; i < planes; ++i) {
        const RadTensor* sv = rad_arg_in(a, KTQI_AQ_S0 + i);
        if (!sv || !sv->data || sv->dtype != RAD_F16 || rad_tensor_numel(sv) != K) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(sv)) return RAD_E_STRIDE;
        if (!rad_ptr_aligned(sv->data, 8)) return RAD_E_ALIGN;
        q.s[i] = static_cast<const uint16_t*>(sv->data);
    }
    if (x2_pre) {
        if (!tx2 || !tx2->data || tx2->dtype != RAD_BF16) return RAD_E_INVAL;
        if (flat_width(tx2) < K || tx2->shape[0] < T) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(tx2->data, 8) || (tx2->stride[0] * 2) % 8 != 0) return RAD_E_ALIGN;
        q.x2       = static_cast<const uint16_t*>(tx2->data);
        q.x2_pitch = tx2->stride[0];
    }
    if (pre == KTQI_AQ_PRE_RMSNORM) {
        if (!tg || !tg->data || (tg->dtype != RAD_F32 && tg->dtype != RAD_BF16)) return RAD_E_INVAL;
        if (rad_tensor_numel(tg) != K) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(tg)) return RAD_E_STRIDE;
        const double de = rad_param_getf(a->p, a->n_p, "eps", 1e-6);
        const float fe = static_cast<float>(de);
        if (!std::isfinite(de) || !std::isfinite(fe) || fe < 0.0f) return RAD_E_SHAPE;
        q.g        = tg->data;
        q.g_f32    = (tg->dtype == RAD_F32) ? 1 : 0;
        q.eps      = fe;
        q.wadd     = static_cast<float>(rad_param_getf(a->p, a->n_p, "wadd", 0.0));
        q.post_eps = q.eps;
    }
    if (pre == KTQI_AQ_PRE_SWIGLU_CLAMPED) {
        const double lim = rad_param_getf(a->p, a->n_p, "limit", 20.0);
        const float flim = static_cast<float>(lim);
        if (!std::isfinite(lim) || !std::isfinite(flim) || flim <= 0.0f) return RAD_E_SHAPE;
        q.limit = flim;
    }
    if (th && th->data) {
        if (pre == KTQI_AQ_PRE_NONE || th->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (th->data == tx->data && !has_res) return RAD_E_INVAL;
        if (flat_width(th) < K || th->shape[0] < T) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(th->data, 8) || (th->stride[0] * 2) % 8 != 0) return RAD_E_ALIGN;
        q.h       = static_cast<uint16_t*>(th->data);
        q.h_pitch = th->stride[0];
    }
    if (has_res) {
        if (!tr || !tr->data || !txo || !txo->data) return RAD_E_INVAL;
        if (tr->dtype != RAD_BF16 || txo->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (flat_width(tr) < K || tr->shape[0] < T || flat_width(txo) < K || txo->shape[0] < T)
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(tr->data, 8) || (tr->stride[0] * 2) % 8 != 0 ||
            !rad_ptr_aligned(txo->data, 8) || (txo->stride[0] * 2) % 8 != 0)
            return RAD_E_ALIGN;
        q.res       = static_cast<const uint16_t*>(tr->data);
        q.res_pitch = tr->stride[0];
        q.xo        = static_cast<uint16_t*>(txo->data);
        q.xo_pitch  = txo->stride[0];
        if (has_post) {
            if (!twp || !twp->data || (twp->dtype != RAD_F32 && twp->dtype != RAD_BF16)) return RAD_E_INVAL;
            if (rad_tensor_numel(twp) != K) return RAD_E_SHAPE;
            if (!rad_tensor_is_contiguous(twp)) return RAD_E_STRIDE;
            const double pe = rad_param_getf(a->p, a->n_p, "post_eps", static_cast<double>(q.eps));
            const float fpe = static_cast<float>(pe);
            if (!std::isfinite(pe) || !std::isfinite(fpe) || fpe <= 0.0f) return RAD_E_SHAPE;
            q.w_post   = twp->data;
            q.wp_f32   = (twp->dtype == RAD_F32) ? 1 : 0;
            q.post_eps = fpe;
        }
        if (has_scale) {
            if (!tsc || !tsc->data || (tsc->dtype != RAD_F32 && tsc->dtype != RAD_BF16)) return RAD_E_INVAL;
            if (rad_tensor_numel(tsc) != 1) return RAD_E_SHAPE;
            if (!rad_tensor_is_contiguous(tsc)) return RAD_E_STRIDE;
            q.scalar  = tsc->data;
            q.scl_f32 = (tsc->dtype == RAD_F32) ? 1 : 0;
        }
    }

    q.x       = static_cast<const uint16_t*>(tx->data);
    q.out     = static_cast<uint8_t*>(to->data);
    q.x_pitch = tx->stride[0];
    q.out_ld  = to->stride[0];
    q.M       = T;
    q.K       = K;
    q.planes  = planes;
    q.x_bf16  = (tx->dtype == RAD_BF16) ? 1 : 0;

    bw::drain_stale_error("bw_rad_ktqi_actq");
    const cudaStream_t s = bw::to_cuda_stream(stream);
    const bool is_xb = (form == KTQI_AQ_FORM_XB);

    if (pre == KTQI_AQ_PRE_RMSNORM) {
        if (!bw::grid_fits_1d(T)) return RAD_E_SHAPE;
        const bool sw = (has_post || has_scale);
        if (sw) {
            if (is_xb) bw_ktqi_actq_rmsnorm_kernel<true, true><<<static_cast<unsigned>(T), 256, 0, s>>>(q);
            else       bw_ktqi_actq_rmsnorm_kernel<true, false><<<static_cast<unsigned>(T), 256, 0, s>>>(q);
        } else {
            if (is_xb) bw_ktqi_actq_rmsnorm_kernel<false, true><<<static_cast<unsigned>(T), 256, 0, s>>>(q);
            else       bw_ktqi_actq_rmsnorm_kernel<false, false><<<static_cast<unsigned>(T), 256, 0, s>>>(q);
        }
        return bw::check_cuda(cudaGetLastError());
    }

    const int64_t tasks = T * (K >> 7);
    const int64_t grid  = (tasks + 7) / 8;
    if (!bw::grid_fits_1d(grid)) return RAD_E_SHAPE;
    const unsigned gx = static_cast<unsigned>(grid);
#define LAUNCH_ELEM(PVAL) do { \
    if (is_xb) bw_ktqi_actq_elem_kernel<PVAL, true><<<gx, 256, 0, s>>>(q); \
    else       bw_ktqi_actq_elem_kernel<PVAL, false><<<gx, 256, 0, s>>>(q); \
} while (0)
    switch (pre) {
        case KTQI_AQ_PRE_NONE:           LAUNCH_ELEM(KTQI_AQ_PRE_NONE); break;
        case KTQI_AQ_PRE_SILU_MUL:       LAUNCH_ELEM(KTQI_AQ_PRE_SILU_MUL); break;
        case KTQI_AQ_PRE_MUL:            LAUNCH_ELEM(KTQI_AQ_PRE_MUL); break;
        case KTQI_AQ_PRE_GELU_MUL:       LAUNCH_ELEM(KTQI_AQ_PRE_GELU_MUL); break;
        case KTQI_AQ_PRE_SIGMOID_MUL:    LAUNCH_ELEM(KTQI_AQ_PRE_SIGMOID_MUL); break;
        case KTQI_AQ_PRE_SWIGLU_CLAMPED: LAUNCH_ELEM(KTQI_AQ_PRE_SWIGLU_CLAMPED); break;
        default: return RAD_E_SCHEMA;
    }
#undef LAUNCH_ELEM
    return bw::check_cuda(cudaGetLastError());
}

int bw_rad_ktqi_nt_prep(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < KTQI_PREP_N_OPD) return RAD_E_INVAL;
    int64_t M_param = 0, K = 0;
    int planes = 0;
    const int rc = ktqi_prep_parse(a->p, a->n_p, &M_param, &K, &planes);
    if (rc != RAD_OK) return rc;
    const RadTensor* tx = rad_arg_in(a, KTQI_PREP_X);
    const RadTensor* to = rad_arg_in(a, KTQI_PREP_OUT);
    if (!tx || !to || !tx->data || !to->data) return RAD_E_INVAL;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (to->dtype != RAD_F16) return RAD_E_DTYPE;
    const int64_t xw = flat_width(tx), T = tx->shape[0];
    const int64_t need_elems = ktqi_prep_row_elems(K, planes);
    if (xw < K || T < 1 || to->rank != 2 || to->shape[0] < T || to->shape[1] < need_elems ||
        to->stride[0] < to->shape[1] || to->stride[0] % 8 != 0 || to->stride[1] != 1)
        return RAD_E_SHAPE;
    if (!rad_ptr_aligned(tx->data, 8) || (tx->stride[0] * 2) % 8 != 0 || !rad_ptr_aligned(to->data, 16))
        return RAD_E_ALIGN;

    BwKtqiPrepParams q{};
    for (int i = 0; i < planes; ++i) {
        const RadTensor* sv = rad_arg_in(a, KTQI_PREP_S0 + i);
        if (!sv || !sv->data || sv->dtype != RAD_F16 || rad_tensor_numel(sv) != K) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(sv)) return RAD_E_STRIDE;
        if (!rad_ptr_aligned(sv->data, 8)) return RAD_E_ALIGN;
        q.s[i] = static_cast<const uint16_t*>(sv->data);
    }
    q.x         = static_cast<const uint16_t*>(tx->data);
    q.out       = static_cast<uint16_t*>(to->data);
    q.x_pitch   = tx->stride[0];
    q.out_pitch = to->stride[0];
    q.M         = T;
    q.K         = K;
    q.planes    = planes;
    q.x_bf16    = (tx->dtype == RAD_BF16) ? 1 : 0;

    const int64_t grid = (T * (K >> 7) + 7) / 8;
    if (!bw::grid_fits_1d(grid)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_rad_ktqi_nt_prep");
    bw_ktqi_nt_prep_f16_kernel<<<static_cast<unsigned>(grid), 256, 0, bw::to_cuda_stream(stream)>>>(q);
    return bw::check_cuda(cudaGetLastError());
}

int bw_rad_ktqi_dense(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < KTQI_N_OPD_MIN) return RAD_E_INVAL;
    const RadTensor* tx  = rad_arg_in(a, KTQI_OPD_A);
    const RadTensor* tr  = rad_arg_in(a, KTQI_OPD_RECORD);
    const RadTensor* ts  = rad_arg_in(a, KTQI_OPD_SUH);
    const RadTensor* tv  = rad_arg_in(a, KTQI_OPD_SVH);
    const RadTensor* ts1 = rad_arg_in(a, KTQI_OPD_SUH1);
    const RadTensor* ty  = rad_arg_in(a, KTQI_OPD_Y);
    const RadTensor* taq = a->n_t > KTQI_OPD_AQ ? rad_arg_in(a, KTQI_OPD_AQ) : nullptr;
    if (!tx || !tr || !ts || !tv || !ty) return RAD_E_INVAL;
    if (!tx->data || !tr->data || !ts->data || !tv->data || !ty->data) return RAD_E_INVAL;

    KtqiGeom g;
    int rc = ktqi_geom_parse(a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    int64_t row0 = 0, rec_rows = 0;
    rc = ktqi_span_parse(a->p, a->n_p, g.N, &row0, &rec_rows);
    if (rc != RAD_OK) return rc;

    const bool stacked = (ts1 && ts1->data != nullptr);
    if (stacked && (g.N % 256 != 0)) return RAD_E_SHAPE;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (ty->dtype != RAD_BF16 && ty->dtype != RAD_F16 && ty->dtype != RAD_F32) return RAD_E_DTYPE;
    if (ts->dtype != RAD_F16 || tv->dtype != RAD_F16) return RAD_E_DTYPE;
    if (stacked && ts1->dtype != RAD_F16) return RAD_E_DTYPE;

    const int64_t xw = flat_width(tx), yw = flat_width(ty);
    if (xw < 0 || yw < 0) return RAD_E_STRIDE;
    const int64_t T = tx->shape[0];
    if (T < 1 || ty->shape[0] < T || xw < g.K || yw != g.N) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(tx->data, 8) || (tx->stride[0] * 2) % 8 != 0) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(ty->data, 16) || rad_dtype_bytes(ty->dtype, ty->stride[0]) % 16 != 0) return RAD_E_ALIGN;
    if (!rad_tensor_is_contiguous(tr) || !rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(tv) ||
        (stacked && !rad_tensor_is_contiguous(ts1)))
        return RAD_E_STRIDE;
    if (!rad_ptr_aligned(tr->data, 256)) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(ts->data, 8) || !rad_ptr_aligned(tv->data, 16)) return RAD_E_ALIGN;
    if (stacked && !rad_ptr_aligned(ts1->data, 8)) return RAD_E_ALIGN;
    if (a->scratch && !rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;
    if (rad_tensor_numel(ts) != g.K || rad_tensor_numel(tv) != rec_rows) return RAD_E_SHAPE;
    if (stacked && rad_tensor_numel(ts1) != g.K) return RAD_E_SHAPE;

    if (tr->dtype != KTQI_DT_TILES && tr->dtype != KTQI_DT_TILES_R16) return RAD_E_DTYPE;
    const int r16 = (tr->dtype == KTQI_DT_TILES_R16) ? 1 : 0;
    const bool mad_a8g128 = (g.cb == KTQI_CB_MAD && g.act.kind == KTQ_ACT_A8G && g.act.group == 128);
    if (r16 && ((g.act.kind != KTQ_ACT_F16 && !mad_a8g128) || stacked || g.N % 128 != 0))
        return RAD_E_UNSUPPORTED;
    if (tr->rank != 2 || tr->shape[0] != rec_rows / 16 || tr->shape[1] != ktqi_row_words(g.K, g.m))
        return RAD_E_SHAPE;

    const bool is_span = (rec_rows != g.N || row0 != 0);
    if (is_span && stacked) return RAD_E_UNSUPPORTED;
    if (is_span && T > KTQI_SPAN_MAX_ROWS) return RAD_E_SHAPE;

    int64_t a8_group = 0;
    if (g.act.kind == KTQ_ACT_A8T) {
        a8_group = g.K;
    } else if (g.act.kind == KTQ_ACT_A8G) {
        if (g.act.group < 128 || g.act.group % 128 != 0 || g.K % g.act.group != 0) return RAD_E_SHAPE;
        a8_group = g.act.group;
    }

    const int mats = stacked ? 2 : 1;
    const int64_t nkb = g.K >> 7;
    const int64_t cb  = g.N >> 7;
    if (!bw::grid_fits_1d(cb)) return RAD_E_SHAPE;
    const int64_t nt_stride = rec_rows >> 4;
    const int64_t aq_planes = rad_param_geti(a->p, a->n_p, "aq_planes", 0);
    const int64_t aq_plane  = rad_param_geti(a->p, a->n_p, "aq_plane", -1);
    const bool int8_verify  = rad_param_geti(a->p, a->n_p, "int8_verify", 0) != 0;
    const bool aq_on  = (taq && taq->data && aq_planes > 0);
    const bool i8v_band = int8_verify && mad_a8g128 && !r16 && !is_span &&
                          T >= KTQI_AQ_I8V_MIN_ROWS && T < KTQI_AQ_MIN_ROWS;
    const bool aq_f16 = aq_on && taq->dtype == RAD_F16 &&
                        (g.act.kind == KTQ_ACT_F16 || (T < KTQI_AQ_MIN_ROWS && !i8v_band));
    const bool aq_xb  = aq_on && !aq_f16 && mad_a8g128 && T <= KTQI_AQ_XB_MAX_ROWS;
    const bool aq_i8  = aq_on && !aq_f16 && !aq_xb && mad_a8g128 && !r16 && !is_span &&
                        (T >= KTQI_AQ_MIN_ROWS || i8v_band);
    if (aq_on && !aq_f16 && !aq_xb && !aq_i8) return RAD_E_SHAPE;

    if (aq_on) {
        if (aq_planes < 1 || aq_planes > KTQI_AQ_MAX_PLANES || aq_plane < 0 || aq_plane + mats > aq_planes)
            return RAD_E_SHAPE;
        if (taq->rank != 2 || taq->shape[0] < T || taq->stride[1] != 1) return RAD_E_SHAPE;
        if (aq_f16) {
            const int64_t need = ktqi_prep_row_elems(g.K, static_cast<int>(aq_planes));
            if (taq->shape[1] < need || taq->stride[0] < taq->shape[1] || taq->stride[0] % 8 != 0)
                return RAD_E_SHAPE;
            if (!rad_ptr_aligned(taq->data, 16)) return RAD_E_ALIGN;
        } else if (aq_xb) {
            const int64_t need = ktqi_aq_xb_row_bytes(g.K, static_cast<int>(aq_planes));
            if (rad_dtype_bytes(taq->dtype, 1) != 1 || taq->shape[1] < need ||
                taq->stride[0] < taq->shape[1] || taq->stride[0] % 256 != 0)
                return RAD_E_SHAPE;
            if (!rad_ptr_aligned(taq->data, 256)) return RAD_E_ALIGN;
        } else {
            const int64_t need = ktqi_aq_row_bytes(g.K, static_cast<int>(aq_planes));
            if (rad_dtype_bytes(taq->dtype, 1) != 1 || taq->shape[1] < need ||
                taq->stride[0] < taq->shape[1] || taq->stride[0] % 16 != 0)
                return RAD_E_SHAPE;
            if (!rad_ptr_aligned(taq->data, 16)) return RAD_E_ALIGN;
        }
    }

    bw::drain_stale_error("bw_rad_ktqi_dense");
    const cudaStream_t s   = bw::to_cuda_stream(stream);
    const int num_sms      = bw_ktqi_sm_count();
    const uint32_t* tiles  = static_cast<const uint32_t*>(tr->data);
    const uint16_t* svh    = static_cast<const uint16_t*>(tv->data);
    uint8_t* const  scr    = static_cast<uint8_t*>(a->scratch);
    const int64_t   scr_b  = a->scratch_bytes;

    /* ---- Path 1: Decode Byte-Sum GEMV (a8g128: external aq_xb for T<=8, or standalone up to mad_gemv_rows). */
    const int standalone_gemv_max = bw_ktqi_mad_gemv_rows(g.m, g.N);
    if (aq_xb || (!aq_on && mad_a8g128 && T <= standalone_gemv_max)) {
        const uint8_t* xb_ptr = nullptr;
        int64_t xb_ld = 0;
        int xb_plane = 0;
        int64_t used_scr = 0;

        if (aq_xb) {
            xb_ptr   = static_cast<const uint8_t*>(taq->data);
            xb_ld    = taq->stride[0];
            xb_plane = static_cast<int>(aq_plane);
        } else {
            xb_ld = ktqi_aq_xb_row_bytes(g.K, mats);
            int64_t raw_scr = 0;
            if (!mul_ok(T, xb_ld, &raw_scr)) return RAD_E_SCRATCH;
            used_scr = bw_ktqi_align256(raw_scr);
            if (used_scr < 0 || !scr || scr_b < used_scr) return RAD_E_SCRATCH;
            BwKtqiAqParams aq{};
            aq.x       = static_cast<const uint16_t*>(tx->data);
            aq.s[0]    = static_cast<const uint16_t*>(ts->data);
            aq.s[1]    = stacked ? static_cast<const uint16_t*>(ts1->data) : nullptr;
            aq.out     = scr;
            aq.x_pitch = tx->stride[0];
            aq.out_ld  = xb_ld;
            aq.M       = T;
            aq.K       = g.K;
            aq.planes  = mats;
            aq.x_bf16  = (tx->dtype == RAD_BF16) ? 1 : 0;
            const int64_t gx = (T * nkb + 7) / 8;
            if (!bw::grid_fits_1d(gx)) return RAD_E_SHAPE;
            bw_ktqi_actq_elem_kernel<KTQI_AQ_PRE_NONE, true><<<static_cast<unsigned>(gx), 256, 0, s>>>(aq);
            const int lrc = bw::check_cuda(cudaGetLastError());
            if (lrc != RAD_OK) return lrc;
            xb_ptr   = scr;
            xb_plane = 0;
        }

        const int64_t avail_sk = (scr && scr_b > used_scr) ? (scr_b - used_scr) : 0;
        const int SK = (T <= 65535) ? bw_ktqi_choose_splitk(T, g.N, nkb, cb, 2, num_sms, avail_sk) : 1;
        float* const partial = (SK > 1) ? reinterpret_cast<float*>(scr + used_scr) : nullptr;
        const dim3 grid(static_cast<unsigned>(cb), 1u, static_cast<unsigned>(SK));
        if (T <= 1) {
            bw_ktqi_mad_gemv_kernel<1><<<grid, 128, 0, s>>>(
                xb_ptr, xb_ld, xb_plane, tiles, nt_stride, row0, svh,
                ty->data, ty->dtype, ty->stride[0], partial,
                T, g.N, g.K, g.m, stacked ? 1 : 0, r16, SK);
        } else if (T <= 2) {
            bw_ktqi_mad_gemv_kernel<2><<<grid, 128, 0, s>>>(
                xb_ptr, xb_ld, xb_plane, tiles, nt_stride, row0, svh,
                ty->data, ty->dtype, ty->stride[0], partial,
                T, g.N, g.K, g.m, stacked ? 1 : 0, r16, SK);
        } else if (T <= 4) {
            bw_ktqi_mad_gemv_kernel<4><<<grid, 128, 0, s>>>(
                xb_ptr, xb_ld, xb_plane, tiles, nt_stride, row0, svh,
                ty->data, ty->dtype, ty->stride[0], partial,
                T, g.N, g.K, g.m, stacked ? 1 : 0, r16, SK);
        } else {
            bw_ktqi_mad_gemv_kernel<8><<<grid, 128, 0, s>>>(
                xb_ptr, xb_ld, xb_plane, tiles, nt_stride, row0, svh,
                ty->data, ty->dtype, ty->stride[0], partial,
                T, g.N, g.K, g.m, stacked ? 1 : 0, r16, SK);
        }
        int lrc = bw::check_cuda(cudaGetLastError());
        if (lrc != RAD_OK) return lrc;
        if (SK > 1) {
            const dim3 egrid(static_cast<unsigned>(cb), static_cast<unsigned>(T));
            bw_ktqi_splitk_epilogue_kernel<<<egrid, 32, 0, s>>>(
                partial, svh, ty->data, ty->dtype, ty->stride[0], T, g.N, row0, r16, SK);
            lrc = bw::check_cuda(cudaGetLastError());
        }
        return lrc;
    }

    /* ---- Path 2: INT8 Tensor Core IMMA (matches AMD nt.c: T >= KTQI_AQ_MIN_ROWS or explicit i8v_band). */
    const bool use_imma = aq_i8 || (!aq_on && g.act.kind != KTQ_ACT_F16 && !r16 && !is_span &&
                                    (T >= KTQI_AQ_MIN_ROWS || i8v_band));
    if (use_imma) {
        const uint8_t* i8_ptr = nullptr;
        int64_t i8_ld = 0;
        int i8_plane = 0, i8_planes = 0;
        int64_t used_scr = 0;

        if (aq_i8) {
            i8_ptr    = static_cast<const uint8_t*>(taq->data);
            i8_ld     = taq->stride[0];
            i8_plane  = static_cast<int>(aq_plane);
            i8_planes = static_cast<int>(aq_planes);
        } else {
            i8_ld = bw_ktqi_align256(ktqi_aq_row_bytes(g.K, mats));
            int64_t raw_scr = 0;
            if (i8_ld < 0 || !mul_ok(T, i8_ld, &raw_scr)) return RAD_E_SCRATCH;
            used_scr = bw_ktqi_align256(raw_scr);
            if (used_scr < 0 || !scr || scr_b < used_scr) return RAD_E_SCRATCH;
            const int64_t gx = (mats * T * (g.K / a8_group) + 7) / 8;
            if (!bw::grid_fits_1d(gx)) return RAD_E_SHAPE;
            bw_ktqi_internal_actq_group_kernel<<<static_cast<unsigned>(gx), 256, 0, s>>>(
                static_cast<const uint16_t*>(tx->data), tx->stride[0], tx->dtype == RAD_BF16 ? 1 : 0,
                static_cast<const uint16_t*>(ts->data), stacked ? static_cast<const uint16_t*>(ts1->data) : nullptr,
                scr, i8_ld, T, g.K, a8_group, mats);
            const int lrc = bw::check_cuda(cudaGetLastError());
            if (lrc != RAD_OK) return lrc;
            i8_ptr    = scr;
            i8_plane  = 0;
            i8_planes = mats;
        }

        if (T > 64) {
            const int64_t gy = (T + 63) / 64;
            if (gy > 65535) return RAD_E_SHAPE;
            const dim3 grid(static_cast<unsigned>(cb), static_cast<unsigned>(gy), 1u);
            bw_ktqi_mad_imma_kernel<64><<<grid, 256, 0, s>>>(
                i8_ptr, i8_ld, i8_plane, i8_planes, tiles, nt_stride, row0, svh,
                ty->data, ty->dtype, ty->stride[0], nullptr,
                T, g.N, g.K, g.m, stacked ? 1 : 0, r16, 1);
            return bw::check_cuda(cudaGetLastError());
        } else {
            const int64_t gy = (T + 15) / 16;
            const int64_t avail_sk = (scr && scr_b > used_scr) ? (scr_b - used_scr) : 0;
            const int SK = (T <= 65535) ? bw_ktqi_choose_splitk(T, g.N, nkb, cb * gy, 4, num_sms, avail_sk) : 1;
            float* const partial = (SK > 1) ? reinterpret_cast<float*>(scr + used_scr) : nullptr;
            const dim3 grid(static_cast<unsigned>(cb), static_cast<unsigned>(gy), static_cast<unsigned>(SK));
            bw_ktqi_mad_imma_kernel<16><<<grid, 256, 0, s>>>(
                i8_ptr, i8_ld, i8_plane, i8_planes, tiles, nt_stride, row0, svh,
                ty->data, ty->dtype, ty->stride[0], partial,
                T, g.N, g.K, g.m, stacked ? 1 : 0, r16, SK);
            int lrc = bw::check_cuda(cudaGetLastError());
            if (lrc != RAD_OK) return lrc;
            if (SK > 1) {
                const dim3 egrid(static_cast<unsigned>(cb), static_cast<unsigned>(T));
                bw_ktqi_splitk_epilogue_kernel<<<egrid, 32, 0, s>>>(
                    partial, svh, ty->data, ty->dtype, ty->stride[0], T, g.N, row0, r16, SK);
                lrc = bw::check_cuda(cudaGetLastError());
            }
            return lrc;
        }
    }

    /* ---- Path 3: FP16 Tensor Core HMMA (act=f16, aq_f16, or R16 / non-int8_verify / T<129 fallback). */
    const uint16_t* xr_ptr = nullptr;
    int64_t xr_pitch = 0;
    int xr_plane = 0;
    int64_t used_scr = 0;

    if (aq_f16) {
        xr_ptr   = static_cast<const uint16_t*>(taq->data);
        xr_pitch = taq->stride[0];
        xr_plane = static_cast<int>(aq_plane);
    } else {
        xr_pitch = static_cast<int64_t>(mats) * g.K;
        int64_t raw_elems = 0, raw_scr = 0;
        if (!mul_ok(T, xr_pitch, &raw_elems) || !mul_ok(raw_elems, 2, &raw_scr)) return RAD_E_SCRATCH;
        used_scr = bw_ktqi_align256(raw_scr);
        if (used_scr < 0 || !scr || scr_b < used_scr) return RAD_E_SCRATCH;
        BwKtqiPrepParams pp{};
        pp.x         = static_cast<const uint16_t*>(tx->data);
        pp.s[0]      = static_cast<const uint16_t*>(ts->data);
        pp.s[1]      = stacked ? static_cast<const uint16_t*>(ts1->data) : nullptr;
        pp.out       = reinterpret_cast<uint16_t*>(scr);
        pp.x_pitch   = tx->stride[0];
        pp.out_pitch = xr_pitch;
        pp.M         = T;
        pp.K         = g.K;
        pp.planes    = mats;
        pp.x_bf16    = (tx->dtype == RAD_BF16) ? 1 : 0;
        const int64_t gx = (T * nkb + 7) / 8;
        if (!bw::grid_fits_1d(gx)) return RAD_E_SHAPE;
        bw_ktqi_nt_prep_f16_kernel<<<static_cast<unsigned>(gx), 256, 0, s>>>(pp);
        const int lrc = bw::check_cuda(cudaGetLastError());
        if (lrc != RAD_OK) return lrc;
        xr_ptr   = reinterpret_cast<const uint16_t*>(scr);
        xr_plane = 0;
    }

    const int64_t gy = (T + 15) / 16;
    if (gy > 65535) return RAD_E_SHAPE;
    const int64_t avail_sk = (scr && scr_b > used_scr) ? (scr_b - used_scr) : 0;
    const int SK = (T <= 65535) ? bw_ktqi_choose_splitk(T, g.N, nkb, cb * gy, 4, num_sms, avail_sk) : 1;
    float* const partial = (SK > 1) ? reinterpret_cast<float*>(scr + used_scr) : nullptr;
    const dim3 grid(static_cast<unsigned>(cb), static_cast<unsigned>(gy), static_cast<unsigned>(SK));
    bw_ktqi_f16_hmma_kernel<<<grid, 256, 0, s>>>(
        xr_ptr, xr_pitch, xr_plane, tiles, nt_stride, row0, svh,
        ty->data, ty->dtype, ty->stride[0], partial,
        T, g.N, g.K, g.m, stacked ? 1 : 0, r16, SK);
    int lrc = bw::check_cuda(cudaGetLastError());
    if (lrc != RAD_OK) return lrc;
    if (SK > 1) {
        const dim3 egrid(static_cast<unsigned>(cb), static_cast<unsigned>(T));
        bw_ktqi_splitk_epilogue_kernel<<<egrid, 32, 0, s>>>(
            partial, svh, ty->data, ty->dtype, ty->stride[0], T, g.N, row0, r16, SK);
        lrc = bw::check_cuda(cudaGetLastError());
    }
    return lrc;
}

int bw_rad_ktqi_rerank(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < KTQI_RR_PAIRS) return RAD_E_INVAL;
    KtqiGeom g;
    int rc = ktqi_geom_parse(a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (!rad_param_find(a->p, a->n_p, "R")) return RAD_E_SCHEMA;
    const int64_t Mx   = rad_param_getdim(a->p, a->n_p, "M", 0);
    const int64_t R    = rad_param_geti(a->p, a->n_p, "R", 0);
    const int64_t voff = rad_param_geti(a->p, a->n_p, "vocab_off", 0);
    if (Mx < 1 || R < 1 || R > KTQI_RERANK_MAX_R || voff < 0 || voff > INT32_MAX) return RAD_E_SHAPE;
    if (g.act.kind != KTQ_ACT_F16) return RAD_E_DTYPE;

    const RadTensor* tx  = rad_arg_in(a, KTQI_RR_X);
    const RadTensor* tr  = rad_arg_in(a, KTQI_RR_RECORD);
    const RadTensor* tsu = rad_arg_in(a, KTQI_RR_SUH);
    const RadTensor* tsv = rad_arg_in(a, KTQI_RR_SVH);
    const RadTensor* tin = rad_arg_in(a, KTQI_RR_IDX_IN);
    const RadTensor* tix = rad_arg_in(a, KTQI_RR_IDX);
    const RadTensor* tva = rad_arg_in(a, KTQI_RR_VAL);
    const RadTensor* tpr = a->n_t > KTQI_RR_PAIRS ? rad_arg_in(a, KTQI_RR_PAIRS) : nullptr;
    if (!tx || !tr || !tsu || !tsv || !tin || !tix || !tva) return RAD_E_INVAL;
    if (!tx->data || !tr->data || !tsu->data || !tsv->data || !tin->data || !tix->data || !tva->data)
        return RAD_E_INVAL;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (tin->dtype != RAD_I32 || tix->dtype != RAD_I32 || tva->dtype != RAD_F32) return RAD_E_DTYPE;
    if (tsu->dtype != RAD_F16 || tsv->dtype != RAD_F16) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(tr) || !rad_tensor_is_contiguous(tsu) || !rad_tensor_is_contiguous(tsv))
        return RAD_E_STRIDE;
    if (rad_tensor_numel(tsu) != g.K || rad_tensor_numel(tsv) != g.N) return RAD_E_SHAPE;
    if ((tr->dtype != KTQI_DT_TILES && tr->dtype != KTQI_DT_TILES_R16) ||
        tr->rank != 2 || tr->shape[0] != g.N / 16 || tr->shape[1] != ktqi_row_words(g.K, g.m))
        return RAD_E_SHAPE;
    if (tx->rank < 2 || tx->rank > 3) return RAD_E_SHAPE;
    const int64_t M = tx->shape[0];
    if (M < 0 || M > Mx) return RAD_E_SHAPE;
    const int64_t xp = pitch2(tx, M, g.K);
    const int64_t ip = pitch2(tin, M, R);
    const int64_t dp = pitch2(tix, M, R);
    const int64_t vp = pitch2(tva, M, R);
    if (xp < 0 || ip < 0 || dp < 0 || vp < 0) return RAD_E_STRIDE;
    if (tix->data == tin->data && ip != dp) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(tx->data, 8) || (xp * 2) % 8 != 0 ||
        !rad_ptr_aligned(tr->data, 256) || !rad_ptr_aligned(tsu->data, 8))
        return RAD_E_ALIGN;
    if (a->scratch && !rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;
    if (tpr && tpr->data) {
        int64_t mr2 = 0;
        if (tpr->dtype != RAD_F32 || !mul_ok(M, R * 2, &mr2) || rad_tensor_numel(tpr) < mr2)
            return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(tpr)) return RAD_E_STRIDE;
    }
    if (M == 0) return RAD_OK;

    int64_t xr_raw = 0, sc_raw = 0;
    if (!mul_ok(M, g.K, &xr_raw) || !mul_ok(xr_raw, 2, &xr_raw)) return RAD_E_SCRATCH;
    if (!mul_ok(M, R, &sc_raw) || !mul_ok(sc_raw, 4, &sc_raw)) return RAD_E_SCRATCH;
    const int64_t xr_bytes = bw_ktqi_align256(xr_raw);
    const int64_t sc_bytes = bw_ktqi_align256(sc_raw);
    if (xr_bytes < 0 || sc_bytes < 0 || xr_bytes > INT64_MAX - sc_bytes ||
        !a->scratch || a->scratch_bytes < xr_bytes + sc_bytes)
        return RAD_E_SCRATCH;

    uint16_t* const xr_buf = static_cast<uint16_t*>(a->scratch);
    float*    const sc_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(a->scratch) + xr_bytes);
    const cudaStream_t s   = bw::to_cuda_stream(stream);
    bw::drain_stale_error("bw_rad_ktqi_rerank");

    /* Step 1: Rotate x * suh -> f16 xr_buf [M, K]. */
    {
        BwKtqiPrepParams pp{};
        pp.x         = static_cast<const uint16_t*>(tx->data);
        pp.s[0]      = static_cast<const uint16_t*>(tsu->data);
        pp.out       = xr_buf;
        pp.x_pitch   = xp;
        pp.out_pitch = g.K;
        pp.M         = M;
        pp.K         = g.K;
        pp.planes    = 1;
        pp.x_bf16    = (tx->dtype == RAD_BF16) ? 1 : 0;
        const int64_t gx = (M * (g.K >> 7) + 7) / 8;
        if (!bw::grid_fits_1d(gx)) return RAD_E_SHAPE;
        bw_ktqi_nt_prep_f16_kernel<<<static_cast<unsigned>(gx), 256, 0, s>>>(pp);
        const int lrc = bw::check_cuda(cudaGetLastError());
        if (lrc != RAD_OK) return lrc;
    }

    /* Step 2: Candidate-only 128-row Hadamard block decode + bit-exact cone -> sc_buf [M, R]. */
    {
        if (M > 65535) return RAD_E_SHAPE;
        const dim3 grid(static_cast<unsigned>(R), static_cast<unsigned>(M));
        const int r16 = (tr->dtype == KTQI_DT_TILES_R16) ? 1 : 0;
        bw_ktqi_rerank_score_kernel<<<grid, 256, 0, s>>>(
            xr_buf, static_cast<const uint32_t*>(tr->data), static_cast<const uint16_t*>(tsv->data),
            static_cast<const int32_t*>(tin->data), ip, sc_buf,
            M, R, g.N, g.K, voff, g.m, r16);
        const int lrc = bw::check_cuda(cudaGetLastError());
        if (lrc != RAD_OK) return lrc;
    }

    /* Step 3: Deterministic descending tie-breaking rank sort. */
    {
        if (!bw::grid_fits_1d(M)) return RAD_E_SHAPE;
        bw_ktqi_rerank_sort_kernel<<<static_cast<unsigned>(M), 256, 0, s>>>(
            static_cast<const int32_t*>(tin->data), ip, sc_buf,
            static_cast<int32_t*>(tix->data), dp, static_cast<float*>(tva->data), vp,
            (tpr && tpr->data) ? static_cast<float*>(tpr->data) : nullptr,
            M, R, g.N, voff);
        return bw::check_cuda(cudaGetLastError());
    }
}

}  /* extern "C" */
