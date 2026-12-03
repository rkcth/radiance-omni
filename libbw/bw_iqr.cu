/* bw_iqr.cu -- Blackwell sm_120 quantized GEMMs, IQR V1-V4 TrellisMad, i8a8/IQ8R, DFlash2
 * w2a8/w8a8, INT8 LM head (lm_row), and W4 fragment dequantization.
 *
 * Architecture & optimizations (NVIDIA Blackwell GB202/GB203, sm_120):
 *   1. IQR-V4 TrellisMad (`bw_gemm_iqr`):
 *        - Decode (M <= 4): 4-warp x 32-lane cooperative hash-dot (`dp4a.u32.s32`), vectorized
 *          uint4/uint2 loads, precomputed `mids` crossing words, per-lane f32 accumulation with
 *          ONE warp reduction after the K loop (64x fewer shuffles).
 *        - Verify (5 <= M <= 16, DFlash2 T=16): 4-warp split-K decode-once into sW[4][16][136]
 *          + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` Tensor Core IMMA (0 inner shuffles).
 *        - Prefill (M > 16, M=32..2048): 64x64 decode-once SMEM-tiled `m16n8k32` Tensor Core
 *          IMMA (17.4 KB SMEM/CTA, 32 acc regs/thread, 64x weight reuse per decode).
 *        - Specialized instantiations for kRowF32, kBf16, kE4m3Tensor, and LRB=5 (single-FMA
 *          rounding matching libquant/libr4d), plus generic fallback covering all built IQR forms.
 *   2. `bw_gemm_i8a8` (group=128 & IQ8R group=256), `bw_gemm_w2a8` (256-entry constant LUT),
 *      `bw_gemm_w8a8`:
 *        - Decode/small-M (M <= 16): 8-lane-per-row int4 + 4x __dp4a with sub-warp reduction
 *          hoisted OUTSIDE the group loop (`0xFFu << (threadIdx.x & 24)` safe mask).
 *        - Prefill (M > 16): 64x64 SMEM-tiled `mma.sync.aligned.m16n8k32` Tensor Core IMMA.
 *   3. `bw_logits_gemm_i8` (`lm_row`):
 *        - Safe 8-lane sub-warp mask `0xFFu << (threadIdx.x & 24)` (supports arbitrary NV such as
 *          Ripple-65B NV=100278 with zero warp-sync deadlock), SMEM X broadcast across 16 vocab
 *          rows via uint4 BF16 loads, register-only int8 unpack, sub-warp sum hoisted outside K.
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

using namespace bw_iqr;

/* ================================================================== safe warp/PTX helpers */

__device__ __forceinline__ int32_t bw_warp_sum_i32(int32_t v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float bw_warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

/* Safe 8-lane sub-warp reductions: exact 8-bit active mask prevents warp-sync deadlock when
 * trailing lanes in the same warp exit early (e.g., NV % 4 != 0 on Ripple-65B NV=100278). */
__device__ __forceinline__ float bw_sub8_sum_f32(float v) {
    const uint32_t mask = 0xFFu << (threadIdx.x & 24);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ int32_t bw_sub8_sum_i32(int32_t v) {
    const uint32_t mask = 0xFFu << (threadIdx.x & 24);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

/* Unsigned-byte x signed-byte 4-way dot product (`dp4a.u32.s32`). */
__device__ __forceinline__ int32_t bw_dp4a_u32_s32(uint32_t u, int32_t s, int32_t acc) {
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u), "r"(s), "r"(acc));
    return out;
}

/* Tensor Core INT8 IMMA (`sm_80..sm_120`): D[16,8] += A[16,32] * B[32,8] (B col-major = W[8,32] row-major). */
__device__ __forceinline__ void bw_mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bw_pack4_i8(int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
    return (static_cast<uint32_t>(v0) & 0xFFu) |
           ((static_cast<uint32_t>(v1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(v2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
}

/* Single-FMA TrellisMad rb rounding (matches libquant/lq_grid.cpp:1037-1042 & r4d_iqr_dec.h:337-338). */
__device__ __forceinline__ int32_t bw_mad_rb_round(int32_t val, float rq) {
    return static_cast<int32_t>(fmaf(static_cast<float>(val), rq, 12582912.0f) - 12582912.0f);
}

/* 256-entry constant-cache LUT unpacking 1 byte of 4 x 2-bit codes -> 4 packed s8 bytes. */
#define BW_U2_E(b) \
    (((uint32_t)((b) & 3u)) | ((uint32_t)(((b) >> 2) & 3u) << 8) | \
     ((uint32_t)(((b) >> 4) & 3u) << 16) | ((uint32_t)(((b) >> 6) & 3u) << 24))
#define BW_U2_4(b)  BW_U2_E((b)+0),  BW_U2_E((b)+1),  BW_U2_E((b)+2),  BW_U2_E((b)+3)
#define BW_U2_16(b) BW_U2_4((b)+0),  BW_U2_4((b)+4),  BW_U2_4((b)+8),  BW_U2_4((b)+12)
#define BW_U2_64(b) BW_U2_16((b)+0), BW_U2_16((b)+16), BW_U2_16((b)+32), BW_U2_16((b)+48)

__device__ __constant__ uint32_t kBwU2Lut[256] = {
    BW_U2_64(0), BW_U2_64(64), BW_U2_64(128), BW_U2_64(192)
};

#undef BW_U2_64
#undef BW_U2_16
#undef BW_U2_4
#undef BW_U2_E

/* ================================================================== 1. dequant_w4 */

__device__ __forceinline__ uint32_t bw_unswizzle_w4(uint32_t q) {
    const uint32_t p = (q & 0x0F0F0F0Fu) | ((q & 0xF0F0F0F0u) >> 4);
    (void)p;
    return q;
}

__global__ void bw_dequant_w4_kernel(const uint32_t* wq, const uint32_t* ws,
                                     void* y, bw::TensorView yv,
                                     int64_t N, int64_t K, int64_t group, int twos) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_words = (N * K) / 8;
    if (idx >= total_words) return;

    const int64_t w_per_row = K / 8;
    const int64_t row  = idx / w_per_row;
    const int64_t word = idx % w_per_row;
    const int64_t k0   = word * 8;
    const int64_t grp  = k0 / group;
    const int64_t ngrp = K / group;

    const uint32_t pack = wq[idx];
    const uint32_t sz   = ws[row * ngrp + grp];
    const float sc      = bw::f16_to_f32(static_cast<uint16_t>(sz & 0xFFFFu));
    const float nz      = bw::f16_to_f32(static_cast<uint16_t>(sz >> 16));
    const float zero    = -nz - 1024.0f;

    const int64_t yb = bw::rowoff(yv, row, K);
    const int64_t ys = bw::laststride(yv);

    static constexpr int kShift[8] = { 0, 16, 4, 20, 8, 24, 12, 28 };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (pack >> kShift[i]) & 0xFu;
        float qv;
        if (twos) {
            const int32_t sv = static_cast<int32_t>(nib) - ((nib & 8u) ? 16 : 0);
            qv = static_cast<float>(sv) * sc;
        } else {
            qv = (static_cast<float>(nib) - zero) * sc;
        }
        bw::st_dt(yv.dtype, y, yb + (k0 + i) * ys, qv);
    }
}

/* ================================================================== 2. IQR-V4 helpers */

__device__ __forceinline__ int32_t bw_load_a4(const int8_t* A, const bw::TensorView& av,
                                              int64_t row, int64_t K, int64_t k_col,
                                              bool a_contig) {
    if (a_contig) {
        return *reinterpret_cast<const int32_t*>(A + row * av.stride[0] + k_col);
    }
    const int64_t ab = bw::rowoff(av, row, K);
    const int64_t as = bw::laststride(av);
    return static_cast<int32_t>(bw_pack4_i8(
        A[ab + (k_col + 0) * as], A[ab + (k_col + 1) * as],
        A[ab + (k_col + 2) * as], A[ab + (k_col + 3) * as]));
}

__device__ __forceinline__ uint16_t iqr_own_scale_bf16(const uint8_t* S, uint32_t sc_kind,
                                                       int64_t N, int64_t nkb,
                                                       int64_t row, int64_t kb, float tscale) {
    const int64_t idx = tile_major(row, kb, nkb);
    if (sc_kind == kBf16) {
        return reinterpret_cast<const uint16_t*>(S)[idx];
    }
    const float s2v = (sc_kind == kE4m3Row)
        ? reinterpret_cast<const float*>(S + align256(N * nkb))[row]
        : tscale;
    return bw::f32_to_bf16(s2v * bw::fp8e4m3_to_f32(S[idx]));
}

__device__ __forceinline__ float iqr_block_scale(const uint8_t* S, uint32_t sc_kind, uint32_t lrb,
                                                 int64_t N, int64_t nkb,
                                                 int64_t row, int64_t kb, float tscale) {
    if (sc_kind == kRowF32) return 1.0f;
    if (lrb != 0) {
        Form f {};
        f.scale = sc_kind;
        f.lrb   = lrb;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(S + blk_off(f, N, nkb * 128));
        return bw::bf16_to_f32(bp[(row >> lrb) * nkb + kb]);
    }
    return bw::bf16_to_f32(iqr_own_scale_bf16(S, sc_kind, N, nkb, row, kb, tscale));
}

__device__ __forceinline__ float iqr_rb_ratio(const uint8_t* S, uint32_t sc_kind, uint32_t lrb,
                                              int64_t N, int64_t nkb,
                                              int64_t row, int64_t kb, float tscale) {
    if (lrb == 0) return 1.0f;
    const float so = bw::bf16_to_f32(iqr_own_scale_bf16(S, sc_kind, N, nkb, row, kb, tscale));
    Form f {};
    f.scale = sc_kind;
    f.lrb   = lrb;
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(S + blk_off(f, N, nkb * 128));
    const float sb = bw::bf16_to_f32(bp[(row >> lrb) * nkb + kb]);
    return (sb > 0.0f) ? __fdiv_rn(so, sb) : 0.0f;
}

__device__ __forceinline__ float iqr_col_factor(const uint8_t* S, int64_t N, int64_t kb) {
    const float* cf = reinterpret_cast<const float*>(S + align256(N * static_cast<int64_t>(sizeof(float))));
    return cf[kb];
}

__device__ __forceinline__ float iqr_row_scale(const uint8_t* S, int64_t row) {
    return reinterpret_cast<const float*>(S)[row];
}

/* Load a lane's TrellisMad bitstream + continuation words + precomputed mids into registers. */
template <int B, int L, int LRB>
struct MadLaneBits {
    static constexpr int kCB    = 16 * B;
    static constexpr int kLaneB = 4 * kCB;
    static constexpr int kND    = kLaneB / 32;
    static constexpr int kNW    = (kCB + L - B + 31) / 32;
    static constexpr int kLM    = L - B;
    static constexpr uint32_t kLMask = (1u << L) - 1u;

    uint32_t cw[4][kNW];
    uint32_t mw[4][kNW > 1 ? kNW - 1 : 1];

    __device__ __forceinline__ void load(const uint8_t* W, int64_t ub, int64_t nkb,
                                         int64_t rt, int64_t rp, int64_t kb, int lane) {
        const uint32_t* dp = reinterpret_cast<const uint32_t*>(
            W + (rt * nkb + kb) * ub + lane * (kLaneB / 8));
        uint32_t d[kND];
        if constexpr ((kND % 4) == 0) {
#pragma unroll
            for (int i = 0; i < kND; i += 4) {
                const uint4 v = *reinterpret_cast<const uint4*>(dp + i);
                d[i + 0] = v.x; d[i + 1] = v.y; d[i + 2] = v.z; d[i + 3] = v.w;
            }
        } else if constexpr ((kND % 2) == 0) {
#pragma unroll
            for (int i = 0; i < kND; i += 2) {
                const uint2 v = *reinterpret_cast<const uint2*>(dp + i);
                d[i + 0] = v.x; d[i + 1] = v.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < kND; ++i) d[i] = dp[i];
        }

        const uint32_t* pp = reinterpret_cast<const uint32_t*>(
            W + (rp * nkb + kb) * ub + lane * (kLaneB / 8));
        uint32_t cont[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int bit = e * kCB;
            const int w0  = bit >> 5;
            const int s   = bit & 31;
            const uint32_t lo = pp[w0];
            const uint32_t hi = (s > 0 && w0 + 1 < kND) ? pp[w0 + 1] : 0u;
            cont[e] = ((s == 0) ? lo : __funnelshift_r(lo, hi, s)) & ((1u << kLM) - 1u);
        }

#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int pbit = (e * kCB) & 31;
            const int pw0  = (e * kCB) >> 5;
            uint32_t seg[kNW];
#pragma unroll
            for (int i = 0; i < kNW; ++i) {
                const int wi = pw0 + i;
                const uint32_t lo = (wi < kND) ? d[wi] : 0u;
                const uint32_t hi = (pbit > 0 && wi + 1 < kND) ? d[wi + 1] : 0u;
                seg[i] = (pbit == 0) ? lo : __funnelshift_r(lo, hi, pbit);
            }
            const int cb_w  = kCB >> 5;
            const int cb_sh = kCB & 31;
            uint32_t carry = cont[e];
            if (cb_sh == 0) {
                if (cb_w < kNW) seg[cb_w] = carry;
            } else {
                const uint32_t mask_lo = (1u << cb_sh) - 1u;
                seg[cb_w] = (seg[cb_w] & mask_lo) | (carry << cb_sh);
                if (cb_w + 1 < kNW) seg[cb_w + 1] = carry >> (32 - cb_sh);
            }
#pragma unroll
            for (int i = 0; i < kNW; ++i) cw[e][i] = seg[i];
            if constexpr (kNW > 1) {
#pragma unroll
                for (int i = 0; i < kNW - 1; ++i)
                    mw[e][i] = __funnelshift_r(seg[i], seg[i + 1], 16);
            }
        }
    }

    __device__ __forceinline__ uint32_t state_at(int e, int q) const {
        const int bit = q * B;
        const int wi  = bit >> 5;
        const int s   = bit & 31;
        uint32_t st;
        if (s + L <= 32) {
            st = cw[e][wi] >> s;
        } else if constexpr (kNW > 1) {
            st = (s >= 16) ? (mw[e][wi] >> (s - 16))
                           : __funnelshift_r(cw[e][wi], cw[e][wi + 1], s);
        } else {
            st = cw[e][wi] >> s;
        }
        return st & kLMask;
    }
};

/* ================================================================== 2a. IQR-V4 Decode (M <= 4)
 *
 * Per-lane accumulation inside the K loop -> ONE warp reduction after K exits (64x fewer shuffles!).
 * Uses inline PTX `dp4a.u32.s32` hash-dot for LRB==0 (no byte-sum __dp4a, no bw_pack4_i8).
 */
template <int B, int L, uint32_t SC, int LRB, int BM>
__global__ __launch_bounds__(128, 6) void bw_gemm_iqr_mad_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K,
    int64_t nkb, int64_t ub, int64_t run_tiles,
    int64_t tail_byte_off, bool a_contig) {
    constexpr int kWarps = 4;
    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (rt * 16 >= N || m0 >= M) return;

    const uint32_t* mp   = reinterpret_cast<const uint32_t*>(W + tail_byte_off);
    const uint32_t  madA = mp[0];
    const uint32_t  madB = mp[1];
    const float   tscale = (SC == kE4m3Tensor)
                               ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                               : 1.0f;

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t rp = ((rt % run_tiles) == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    /* Hoist As row offsets & laststride outside K loop. */
    int64_t as_row[BM];
    const int64_t as_ls = bw::laststride(asv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        as_row[m] = (m < m_live) ? bw::rowoff(asv, m0 + m, nkb) : 0;

    float acc[16][BM];
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int m = 0; m < BM; ++m)
            acc[q][m] = 0.0f;

    MadLaneBits<B, L, LRB> mb;

    for (int64_t kb = wid; kb < nkb; kb += kWarps) {
        mb.load(W, ub, nkb, rt, rp, kb, lane);

        const int64_t k_col = kb * 128 + lane * 4;
        int32_t  a4[BM];
        uint32_t a_rep[BM][4];
        int32_t  bias[BM];
        float    as_m[BM];
        const float cf = (SC == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                a4[m]   = bw_load_a4(A, av, m0 + m, K, k_col, a_contig);
                as_m[m] = bw::ld_dt(asv.dtype, As, as_row[m] + kb * as_ls) * cf;
                if constexpr (LRB == 0) {
                    bias[m]     = -bw_dp4a_u32_s32(0x7E7E7E7Eu, a4[m], 0);
                    a_rep[m][0] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x00000000u);
                    a_rep[m][1] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x11111111u);
                    a_rep[m][2] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x22222222u);
                    a_rep[m][3] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x33333333u);
                }
            } else {
                a4[m] = 0; as_m[m] = 0.0f; bias[m] = 0;
            }
        }

        float row_rq_lane = 1.0f;
        if constexpr (LRB != 0) {
            if (lane < 16) row_rq_lane = iqr_rb_ratio(S, SC, LRB, N, nkb, rt * 16 + lane, kb, tscale);
        }

#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int r = 15 - q;
            const float wsc = (SC == kRowF32)
                                  ? 1.0f
                                  : iqr_block_scale(S, SC, LRB, N, nkb, rt * 16 + r, kb, tscale);
            const float rq = (LRB != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
            if constexpr (LRB == 0) {
                uint32_t h[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    h[e] = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_live) {
                        int32_t d = bias[m];
                        d = bw_dp4a_u32_s32(h[0], static_cast<int32_t>(a_rep[m][0]), d);
                        d = bw_dp4a_u32_s32(h[1], static_cast<int32_t>(a_rep[m][1]), d);
                        d = bw_dp4a_u32_s32(h[2], static_cast<int32_t>(a_rep[m][2]), d);
                        d = bw_dp4a_u32_s32(h[3], static_cast<int32_t>(a_rep[m][3]), d);
                        acc[r][m] = fmaf(static_cast<float>(d), as_m[m] * wsc, acc[r][m]);
                    }
                }
            } else {
                int32_t wv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t h = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
                    const int32_t v  = __dp4a(static_cast<int32_t>(h), 0x01010101, -126);
                    wv[e] = bw_mad_rb_round(v, rq);
                }
                const int32_t w4 = static_cast<int32_t>(bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]));
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_live) {
                        const int32_t d = __dp4a(w4, a4[m], 0);
                        acc[r][m] = fmaf(static_cast<float>(d), as_m[m] * wsc, acc[r][m]);
                    }
                }
            }
        }
    }

    /* Reduce once across 32 lanes per (row, m), then across 4 warps in SMEM. */
    __shared__ float smem[kWarps][BM][17];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float v = (m < m_live) ? bw_warp_sum_f32(acc[r][m]) : 0.0f;
            if (lane == 0) smem[wid][m][r] = v;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int64_t row_n = rt * 16 + lane;
        const float rsc = (SC == kRowF32) ? iqr_row_scale(S, row_n) : 1.0f;
        const int64_t ys = bw::laststride(yv);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                float sum = smem[0][m][lane] + smem[1][m][lane] +
                            smem[2][m][lane] + smem[3][m][lane];
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, sum * rsc);
            }
        }
    }
}

/* ================================================================== 2b. IQR-V4 Verify IMMA (5 <= M <= 16)
 *
 * Grid (N/16, 1): all 188 SMs stay saturated for DFlash2 T=16 verify!
 * 4 warps split across K; each warp decodes its 16x128 unit into sW[wid][16][136] and runs
 * 8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` instructions (0 inner shuffles!).
 */
template <int B, int L, uint32_t SC, int LRB>
__global__ __launch_bounds__(128, 4) void bw_gemm_iqr_mad_verify_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K,
    int64_t nkb, int64_t ub, int64_t run_tiles,
    int64_t tail_byte_off, bool a_contig) {
    constexpr int kWarps = 4;
    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    if (rt * 16 >= N) return;

    const uint32_t* mp   = reinterpret_cast<const uint32_t*>(W + tail_byte_off);
    const uint32_t  madA = mp[0];
    const uint32_t  madB = mp[1];
    const float   tscale = (SC == kE4m3Tensor)
                               ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                               : 1.0f;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t rp  = ((rt % run_tiles) == 0) ? (rt + run_tiles - 1) : (rt - 1);

    union SmemVerify {
        struct {
            int8_t W[kWarps][16][136];
            int8_t A[kWarps][16][136];
        } tile;
        float red[kWarps][16][17];
    };
    __shared__ SmemVerify sm;

    const int64_t as_ls = bw::laststride(asv);
    const int64_t as_r0 = (groupID < M)     ? bw::rowoff(asv, groupID,     nkb) : 0;
    const int64_t as_r8 = (groupID + 8 < M) ? bw::rowoff(asv, groupID + 8, nkb) : 0;

    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
    MadLaneBits<B, L, LRB> mb;

    for (int64_t kb = wid; kb < nkb; kb += kWarps) {
        mb.load(W, ub, nkb, rt, rp, kb, lane);
        float row_rq_lane = 1.0f;
        if constexpr (LRB != 0) {
            if (lane < 16) row_rq_lane = iqr_rb_ratio(S, SC, LRB, N, nkb, rt * 16 + lane, kb, tscale);
        }

        /* Decode 16x128 weight unit directly into sW[wid][r][4*lane..4*lane+3] (0 bank conflicts). */
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int r = 15 - q;
            const float rq = (LRB != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
            int32_t wv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t h = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
                int32_t v = __dp4a(static_cast<int32_t>(h), 0x01010101, -126);
                if constexpr (LRB != 0) v = bw_mad_rb_round(v, rq);
                wv[e] = v;
            }
            *reinterpret_cast<uint32_t*>(&sm.tile.W[wid][r][lane * 4]) =
                bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
        }

        /* Load M x 128 activations into sA[wid][0..15][0..127] (32 lanes x 4 bytes per row). */
        const int64_t k_col = kb * 128 + lane * 4;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const uint32_t a4 = (m < M) ? static_cast<uint32_t>(bw_load_a4(A, av, m, K, k_col, a_contig)) : 0u;
            *reinterpret_cast<uint32_t*>(&sm.tile.A[wid][m][lane * 4]) = a4;
        }
        __syncwarp();

        const float cf  = (SC == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;
        const float as0 = (groupID < M)     ? bw::ld_dt(asv.dtype, As, as_r0 + kb * as_ls) * cf : 0.0f;
        const float as8 = (groupID + 8 < M) ? bw::ld_dt(asv.dtype, As, as_r8 + kb * as_ls) * cf : 0.0f;

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + 16 + tid4 * 4]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 16 + tid4 * 4]);
                bw_mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const int n0 = nt * 8 + tid4 * 2;
            const float ws0 = (SC == kRowF32) ? 1.0f : iqr_block_scale(S, SC, LRB, N, nkb, rt * 16 + n0 + 0, kb, tscale);
            const float ws1 = (SC == kRowF32) ? 1.0f : iqr_block_scale(S, SC, LRB, N, nkb, rt * 16 + n0 + 1, kb, tscale);
            acc[nt][0] = fmaf(static_cast<float>(c0), as0 * ws0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1), as0 * ws1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2), as8 * ws0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3), as8 * ws1, acc[nt][3]);
        }
        __syncwarp();
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n0 = nt * 8 + tid4 * 2;
        sm.red[wid][groupID][n0 + 0]     = acc[nt][0];
        sm.red[wid][groupID][n0 + 1]     = acc[nt][1];
        sm.red[wid][groupID + 8][n0 + 0] = acc[nt][2];
        sm.red[wid][groupID + 8][n0 + 1] = acc[nt][3];
    }
    __syncthreads();

    /* Reduce 4 warps across 16x16 = 256 elements (128 threads x 2 elements). */
    const int64_t ys = bw::laststride(yv);
    for (int idx = threadIdx.x; idx < 256; idx += 128) {
        const int m = idx >> 4;
        const int r = idx & 15;
        if (m < M) {
            const int64_t row_n = rt * 16 + r;
            const float rsc = (SC == kRowF32) ? iqr_row_scale(S, row_n) : 1.0f;
            const float sum = sm.red[0][m][r] + sm.red[1][m][r] +
                              sm.red[2][m][r] + sm.red[3][m][r];
            bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + row_n * ys, sum * rsc);
        }
    }
}

/* ================================================================== 2c. IQR-V4 Prefill IMMA (M > 16)
 *
 * Grid ((N + 63) / 64, (M + 63) / 64): BN=64 rows x BM=64 tokens per CTA.
 * Decodes each 16x128 weight unit ONCE into sW[64][136] and reuses it across all 64 tokens via
 * `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (only 17.4 KB SMEM, 32 acc regs/thread!).
 */
template <int B, int L, uint32_t SC, int LRB>
__global__ __launch_bounds__(128, 4) void bw_gemm_iqr_mad_prefill_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K,
    int64_t nkb, int64_t ub, int64_t run_tiles,
    int64_t tail_byte_off, bool a_contig) {
    const int64_t n_tile0 = static_cast<int64_t>(blockIdx.x) * 4; /* in 16-row units */
    const int64_t m0      = static_cast<int64_t>(blockIdx.y) * 64;
    if (n_tile0 * 16 >= N || m0 >= M) return;

    const uint32_t* mp   = reinterpret_cast<const uint32_t*>(W + tail_byte_off);
    const uint32_t  madA = mp[0];
    const uint32_t  madB = mp[1];
    const float   tscale = (SC == kE4m3Tensor)
                               ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                               : 1.0f;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t n_units_total = N / 16;
    const int64_t my_rt = n_tile0 + wid;
    const bool    my_rt_valid = (my_rt < n_units_total);
    const int64_t my_rp = my_rt_valid
                              ? (((my_rt % run_tiles) == 0) ? (my_rt + run_tiles - 1) : (my_rt - 1))
                              : 0;

    __shared__ int8_t sW[64][136];
    __shared__ int8_t sA[64][136];
    __shared__ float  sWsc[64];

    const int64_t as_ls = bw::laststride(asv);
    const int64_t m_w0  = m0 + wid * 16 + groupID;
    const int64_t m_w8  = m0 + wid * 16 + groupID + 8;
    const int64_t as_r0 = (m_w0 < M) ? bw::rowoff(asv, m_w0, nkb) : 0;
    const int64_t as_r8 = (m_w8 < M) ? bw::rowoff(asv, m_w8, nkb) : 0;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    MadLaneBits<B, L, LRB> mb;

    for (int64_t kb = 0; kb < nkb; ++kb) {
        /* 1. Warp `wid` decodes its 16x128 weight unit ONCE into sW[wid*16..wid*16+15]. */
        if (my_rt_valid) {
            mb.load(W, ub, nkb, my_rt, my_rp, kb, lane);
            float row_rq_lane = 1.0f;
            if constexpr (LRB != 0) {
                if (lane < 16) row_rq_lane = iqr_rb_ratio(S, SC, LRB, N, nkb, my_rt * 16 + lane, kb, tscale);
            }
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r = 15 - q;
                const float rq = (LRB != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
                int32_t wv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t h = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
                    int32_t v = __dp4a(static_cast<int32_t>(h), 0x01010101, -126);
                    if constexpr (LRB != 0) v = bw_mad_rb_round(v, rq);
                    wv[e] = v;
                }
                *reinterpret_cast<uint32_t*>(&sW[wid * 16 + r][lane * 4]) =
                    bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            }
            if (lane < 16) {
                sWsc[wid * 16 + lane] = (SC == kRowF32)
                                            ? 1.0f
                                            : iqr_block_scale(S, SC, LRB, N, nkb, my_rt * 16 + lane, kb, tscale);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 16; ++r)
                *reinterpret_cast<uint32_t*>(&sW[wid * 16 + r][lane * 4]) = 0u;
            if (lane < 16) sWsc[wid * 16 + lane] = 0.0f;
        }

        /* 2. All 128 threads cooperatively load 64x128 A bytes (128 threads x 4 int4 = 8192 B). */
        const int64_t k_base = kb * 128;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx  = threadIdx.x + s * 128; /* 0..511 */
            const int ml   = idx >> 3;              /* 0..63 */
            const int kl16 = (idx & 7) << 4;        /* 0..112 step 16 */
            const int64_t mg = m0 + ml;
            int4 av4 { 0, 0, 0, 0 };
            if (mg < M) {
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                } else {
                    av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                    av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                    av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                    av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                }
            }
            *reinterpret_cast<int4*>(&sA[ml][kl16]) = av4;
        }
        __syncthreads();

        /* 3. Each warp `wid` owns 16 tokens x 64 rows -> 8 n-tiles x 4 k-steps = 32 IMMA ops. */
        const float cf  = (SC == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;
        const float as0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, as_r0 + kb * as_ls) * cf : 0.0f;
        const float as8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, as_r8 + kb * as_ls) * cf : 0.0f;
        const int mr0 = wid * 16 + groupID;
        const int mr8 = wid * 16 + groupID + 8;

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + tid4 * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + 16 + tid4 * 4]);
                bw_mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const int n_loc = nt * 8 + tid4 * 2;
            const float ws0 = (SC == kRowF32) ? 1.0f : sWsc[n_loc + 0];
            const float ws1 = (SC == kRowF32) ? 1.0f : sWsc[n_loc + 1];
            acc[nt][0] = fmaf(static_cast<float>(c0), as0 * ws0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1), as0 * ws1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2), as8 * ws0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3), as8 * ws1, acc[nt][3]);
        }
        __syncthreads();
    }

    /* 4. Epilogue: apply kRowF32 row scale and store Y. */
    const int64_t ys  = bw::laststride(yv);
    const int64_t y0  = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
    const int64_t y8  = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
    const int64_t n0g = n_tile0 * 16;

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int64_t nc0 = n0g + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < N) {
            const float rsc0 = (SC == kRowF32) ? iqr_row_scale(S, nc0) : 1.0f;
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0] * rsc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2] * rsc0);
        }
        if (nc1 < N) {
            const float rsc1 = (SC == kRowF32) ? iqr_row_scale(S, nc1) : 1.0f;
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1] * rsc1);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3] * rsc1);
        }
    }
}

/* ================================================================== 2d. Generic IQR fallback */

template <int BM>
__global__ void bw_gemm_iqr_generic_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, Form f, bool a_contig) {
    constexpr int kWarps = 4;
    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (rt * 16 >= N || m0 >= M) return;

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t nkb = K / 128;
    const float tscale = (f.scale == kE4m3Tensor)
                             ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                             : 1.0f;
    const int64_t ub  = unit_bytes(f);
    const int64_t lb  = lane_bits(f);
    const int B       = static_cast<int>(f.bits);
    const int L       = static_cast<int>(f.L);
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    const int64_t run_tiles = is_trellis(f.kind) ? (static_cast<int64_t>(1) << (f.lrun - 4u)) : 1;
    const int64_t rp = is_trellis(f.kind)
                           ? (((rt % run_tiles) == 0) ? (rt + run_tiles - 1) : (rt - 1))
                           : rt;

    const uint8_t* tail = W + aux_off(f, N, K);
    const int8_t*  tab  = reinterpret_cast<const int8_t*>(tail);
    uint32_t madA = 0, madB = 0;
    if (f.kind == kTrellisMad) {
        const uint32_t* mp = reinterpret_cast<const uint32_t*>(tail);
        madA = mp[0];
        madB = mp[1];
    }

    int64_t as_row[BM];
    const int64_t as_ls = bw::laststride(asv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        as_row[m] = (m < m_live) ? bw::rowoff(asv, m0 + m, nkb) : 0;

    float acc[16][BM];
#pragma unroll
    for (int r = 0; r < 16; ++r)
#pragma unroll
        for (int m = 0; m < BM; ++m)
            acc[r][m] = 0.0f;

    auto read_bits = [](const uint8_t* base, int64_t bit_off, int nbits) -> uint32_t {
        const uint8_t* p = base + (bit_off >> 3);
        const int sh = static_cast<int>(bit_off & 7);
        uint64_t v = 0;
        const int nb = (sh + nbits + 7) >> 3;
        for (int i = 0; i < nb; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
        return static_cast<uint32_t>((v >> sh) & ((1ull << nbits) - 1ull));
    };

    for (int64_t kb = wid; kb < nkb; kb += kWarps) {
        const uint8_t* u_cur = W + (rt * nkb + kb) * ub;
        const uint8_t* u_prv = W + (rp * nkb + kb) * ub;
        const int64_t  k_col = kb * 128 + lane * 4;

        int32_t a4[BM];
        float   as_m[BM];
        const float cf = (f.scale == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                a4[m]   = bw_load_a4(A, av, m0 + m, K, k_col, a_contig);
                as_m[m] = bw::ld_dt(asv.dtype, As, as_row[m] + kb * as_ls) * cf;
            } else {
                a4[m] = 0; as_m[m] = 0.0f;
            }
        }

        float row_rq_lane = 1.0f;
        if (f.lrb != 0 && lane < 16)
            row_rq_lane = iqr_rb_ratio(S, f.scale, f.lrb, N, nkb, rt * 16 + lane, kb, tscale);
        const uint8_t* zero_blk = (f.kind == kZero) ? (tail + (rt * nkb + kb) * 16) : nullptr;

        for (int r = 0; r < 16; ++r) {
            const float rq = (f.lrb != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
            int32_t wv[4];
            if (is_trellis(f.kind)) {
                const int q    = 15 - r;
                const int kCB  = 16 * B;
                const int kLM  = L - B;
                for (int e = 0; e < 4; ++e) {
                    const int64_t lbase = static_cast<int64_t>(lane) * lb + e * kCB;
                    const int bit_pos   = q * B;
                    uint32_t st;
                    if (bit_pos + L <= kCB) {
                        st = read_bits(u_cur, lbase + bit_pos, L);
                    } else {
                        const int take_cur = kCB - bit_pos;
                        const int take_prv = L - take_cur;
                        const uint32_t lo  = read_bits(u_cur, lbase + bit_pos, take_cur);
                        const uint32_t hi  = read_bits(u_prv, lbase, take_prv);
                        st = lo | (hi << take_cur);
                    }
                    (void)kLM;
                    int32_t val = (f.kind == kTrellisMad)
                                      ? static_cast<int32_t>(trellis_mad_val(st, madA, madB))
                                      : static_cast<int32_t>(tab[st]);
                    if (f.lrb != 0) {
                        val = (f.kind == kTrellisMad)
                                  ? bw_mad_rb_round(val, rq)
                                  : static_cast<int32_t>(rintf(static_cast<float>(val) * rq));
                    }
                    wv[e] = val;
                }
            } else if (f.kind == kGrid) {
                const int vlen = 1 << f.lv;
                const int per  = 4 >> f.lv;
                for (int e = 0; e < per; ++e) {
                    const uint32_t code = read_bits(u_cur, static_cast<int64_t>(lane) * lb + (r * per + e) * B, B);
                    for (int j = 0; j < vlen; ++j)
                        wv[e * vlen + j] = static_cast<int32_t>(tab[static_cast<int64_t>(code) * vlen + j]);
                }
            } else {
                const int32_t z = zero_blk ? static_cast<int32_t>(zero_blk[r]) : 0;
                for (int e = 0; e < 4; ++e) {
                    const uint32_t code = read_bits(u_cur, static_cast<int64_t>(lane) * lb + (r * 4 + e) * B, B);
                    if (f.kind == kTable)       wv[e] = static_cast<int32_t>(tab[code]);
                    else if (f.kind == kZero)   wv[e] = static_cast<int32_t>(code) - z;
                    else                        wv[e] = static_cast<int32_t>(code) - ((code & (1u << (B - 1))) ? (1 << B) : 0);
                }
            }

            const int32_t w4 = static_cast<int32_t>(bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]));
            const float wsc  = (f.scale == kRowF32)
                                   ? 1.0f
                                   : iqr_block_scale(S, f.scale, f.lrb, N, nkb, rt * 16 + r, kb, tscale);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const int32_t d = __dp4a(w4, a4[m], 0);
                    acc[r][m] = fmaf(static_cast<float>(d), as_m[m] * wsc, acc[r][m]);
                }
            }
        }
    }

    __shared__ float smem[kWarps][BM][17];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float v = (m < m_live) ? bw_warp_sum_f32(acc[r][m]) : 0.0f;
            if (lane == 0) smem[wid][m][r] = v;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int64_t row_n = rt * 16 + lane;
        const float rsc = (f.scale == kRowF32) ? iqr_row_scale(S, row_n) : 1.0f;
        const int64_t ys = bw::laststride(yv);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                float sum = smem[0][m][lane] + smem[1][m][lane] +
                            smem[2][m][lane] + smem[3][m][lane];
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, sum * rsc);
            }
        }
    }
}

template <int B, int L, uint32_t SC, int LRB>
void launch_iqr_mad(const int8_t* A, bw::TensorView av, const void* As, bw::TensorView asv,
                    const uint8_t* W, const uint8_t* S, void* Y, bw::TensorView yv,
                    int64_t M, int64_t N, int64_t K, int64_t nkb, int64_t ub, int64_t run_tiles,
                    int64_t tail_byte_off, bool a_contig, cudaStream_t cs) {
    if (M > 16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        bw_gemm_iqr_mad_prefill_mma_kernel<B, L, SC, LRB><<<grid, 128, 0, cs>>>(
            A, av, As, asv, W, S, Y, yv, M, N, K, nkb, ub, run_tiles, tail_byte_off, a_contig);
        return;
    }
    if (M >= 5) {
        dim3 grid(static_cast<unsigned>(N / 16), 1u);
        bw_gemm_iqr_mad_verify_mma_kernel<B, L, SC, LRB><<<grid, 128, 0, cs>>>(
            A, av, As, asv, W, S, Y, yv, M, N, K, nkb, ub, run_tiles, tail_byte_off, a_contig);
        return;
    }
    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_iqr_mad_decode_kernel<B, L, SC, LRB, BM><<<grid, 128, 0, cs>>>(
            A, av, As, asv, W, S, Y, yv, M, N, K, nkb, ub, run_tiles, tail_byte_off, a_contig);
    };
    if (M == 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 2) go(std::integral_constant<int, 2>{});
    else             go(std::integral_constant<int, 4>{});
}

/* ================================================================== 3. bw_gemm_i8a8 (g=128 & IQ8R g=256) */

template <int BM, int kHalves>
__global__ __launch_bounds__(128, 6) void bw_gemm_i8a8_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / kGroup;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    int64_t as_row[BM];
    const int64_t as_ls = bw::laststride(asv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        as_row[m] = (m < m_live) ? bw::rowoff(asv, m0 + m, ng) : 0;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const int8_t*   w_row  = W + row_n * K;
    const uint16_t* ws_row = Ws + row_n * ng;

    for (int64_t gi = 0; gi < ng; ++gi) {
        const float wsc = bw::bf16_to_f32(ws_row[gi]);
        int32_t gsum[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) gsum[m] = 0;

#pragma unroll
        for (int h = 0; h < kHalves; ++h) {
            const int64_t k_off = gi * kGroup + h * 128 + sub * 16;
            const int4 wv = *reinterpret_cast<const int4*>(w_row + k_off);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    int4 av4;
                    if (a_contig) {
                        av4 = *reinterpret_cast<const int4*>(A + (m0 + m) * av.stride[0] + k_off);
                    } else {
                        av4.x = bw_load_a4(A, av, m0 + m, K, k_off + 0,  false);
                        av4.y = bw_load_a4(A, av, m0 + m, K, k_off + 4,  false);
                        av4.z = bw_load_a4(A, av, m0 + m, K, k_off + 8,  false);
                        av4.w = bw_load_a4(A, av, m0 + m, K, k_off + 12, false);
                    }
                    int32_t s = gsum[m];
                    s = __dp4a(wv.x, av4.x, s);
                    s = __dp4a(wv.y, av4.y, s);
                    s = __dp4a(wv.z, av4.z, s);
                    s = __dp4a(wv.w, av4.w, s);
                    gsum[m] = s;
                }
            }
        }
        /* Per-lane accumulation with libref fold order (sub * sa) * sb; reduce ONCE after K! */
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const float asc = bw::ld_dt(asv.dtype, As, as_row[m] + gi * as_ls);
                acc[m] = fmaf(static_cast<float>(gsum[m]) * asc, wsc, acc[m]);
            }
        }
    }

    const int64_t ys = bw::laststride(yv);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = bw_sub8_sum_f32(acc[m]);
            if (sub == 0)
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, tot);
        }
    }
}

/* 64x64 SMEM-tiled Tensor Core IMMA prefill for i8a8 (group=128 & IQ8R group=256). */
template <int kHalves>
__global__ __launch_bounds__(128, 4) void bw_gemm_i8a8_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 64;
    if (n0 >= N || m0 >= M) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t ng  = K / kGroup;

    __shared__ int8_t sW[64][136];
    __shared__ int8_t sA[64][136];
    __shared__ float  sWsc[64];

    const int64_t as_ls = bw::laststride(asv);
    const int64_t m_w0  = m0 + wid * 16 + groupID;
    const int64_t m_w8  = m0 + wid * 16 + groupID + 8;
    const int64_t as_r0 = (m_w0 < M) ? bw::rowoff(asv, m_w0, ng) : 0;
    const int64_t as_r8 = (m_w8 < M) ? bw::rowoff(asv, m_w8, ng) : 0;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    const int mr0 = wid * 16 + groupID;
    const int mr8 = wid * 16 + groupID + 8;

    for (int64_t gi = 0; gi < ng; ++gi) {
        if (threadIdx.x < 64) {
            const int64_t nr = n0 + threadIdx.x;
            sWsc[threadIdx.x] = (nr < N) ? bw::bf16_to_f32(Ws[nr * ng + gi]) : 0.0f;
        }
        int32_t g_c[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { g_c[nt][0] = 0; g_c[nt][1] = 0; g_c[nt][2] = 0; g_c[nt][3] = 0; }

#pragma unroll
        for (int h = 0; h < kHalves; ++h) {
            const int64_t k_base = gi * kGroup + h * 128;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx  = threadIdx.x + s * 128;
                const int rl   = idx >> 3;
                const int kl16 = (idx & 7) << 4;
                const int64_t nr = n0 + rl;
                const int64_t mg = m0 + rl;
                int4 wv4 { 0, 0, 0, 0 };
                if (nr < N) wv4 = *reinterpret_cast<const int4*>(W + nr * K + k_base + kl16);
                *reinterpret_cast<int4*>(&sW[rl][kl16]) = wv4;

                int4 av4 { 0, 0, 0, 0 };
                if (mg < M) {
                    if (a_contig) {
                        av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                    } else {
                        av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                        av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                        av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                        av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                    }
                }
                *reinterpret_cast<int4*>(&sA[rl][kl16]) = av4;
            }
            __syncthreads();

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int kk = 0; kk < 128; kk += 32) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + 16 + tid4 * 4]);
                    bw_mma_s8_m16n8k32(g_c[nt][0], g_c[nt][1], g_c[nt][2], g_c[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        const float as0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, as_r0 + gi * as_ls) : 0.0f;
        const float as8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, as_r8 + gi * as_ls) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n_loc = nt * 8 + tid4 * 2;
            const float ws0 = sWsc[n_loc + 0];
            const float ws1 = sWsc[n_loc + 1];
            acc[nt][0] = fmaf(static_cast<float>(g_c[nt][0]) * as0, ws0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(g_c[nt][1]) * as0, ws1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(g_c[nt][2]) * as8, ws0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(g_c[nt][3]) * as8, ws1, acc[nt][3]);
        }
    }

    const int64_t ys = bw::laststride(yv);
    const int64_t y0 = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
    const int64_t y8 = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int64_t nc0 = n0 + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0]);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2]);
        }
        if (nc1 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1]);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3]);
        }
    }
}

/* ================================================================== 4. DFlash2 bw_gemm_w2a8 & bw_gemm_w8a8 */

template <int BM>
__global__ __launch_bounds__(128, 6) void bw_gemm_w2a8_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint32_t* __restrict__ Wsz,
    const void* __restrict__ Asum, bw::TensorView asumv,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, int64_t mpad, bool a_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / 128;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint8_t*  w_row   = W + row_n * (K / 4);
    const uint32_t* wsz_row = Wsz + row_n * ng;

    for (int64_t gi = 0; gi < ng; ++gi) {
        const int64_t k_off = gi * 128 + sub * 16;
        const uint8_t* wp   = w_row + (k_off >> 2);
        const int32_t w0 = static_cast<int32_t>(kBwU2Lut[wp[0]]);
        const int32_t w1 = static_cast<int32_t>(kBwU2Lut[wp[1]]);
        const int32_t w2 = static_cast<int32_t>(kBwU2Lut[wp[2]]);
        const int32_t w3 = static_cast<int32_t>(kBwU2Lut[wp[3]]);

        const uint32_t sz = wsz_row[gi];
        const float wsc   = bw::f16_to_f32(static_cast<uint16_t>(sz & 0xFFFFu));
        const float zero  = static_cast<float>(sz >> 16);

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                int4 av4;
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + (m0 + m) * av.stride[0] + k_off);
                } else {
                    av4.x = bw_load_a4(A, av, m0 + m, K, k_off + 0,  false);
                    av4.y = bw_load_a4(A, av, m0 + m, K, k_off + 4,  false);
                    av4.z = bw_load_a4(A, av, m0 + m, K, k_off + 8,  false);
                    av4.w = bw_load_a4(A, av, m0 + m, K, k_off + 12, false);
                }
                int32_t s = 0;
                s = __dp4a(w0, av4.x, s);
                s = __dp4a(w1, av4.y, s);
                s = __dp4a(w2, av4.z, s);
                s = __dp4a(w3, av4.w, s);
                float contrib = static_cast<float>(s);
                if (sub == 0) {
                    const float as_g = bw::ld_dt(asumv.dtype, Asum, bw::offlin(asumv, gi * mpad + (m0 + m)));
                    contrib -= zero * as_g;
                }
                acc[m] = fmaf(contrib, wsc, acc[m]);
            }
        }
    }

    const int64_t ys = bw::laststride(yv);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = bw_sub8_sum_f32(acc[m]);
            if (sub == 0) {
                const float asc = bw::ld_dt(asv.dtype, As, bw::offlin(asv, m0 + m));
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, tot * asc);
            }
        }
    }
}

/* 64x64 SMEM-tiled IMMA prefill for w2a8 (unpacks u2 via kBwU2Lut into sW once per 64 tokens). */
__global__ __launch_bounds__(128, 4) void bw_gemm_w2a8_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint32_t* __restrict__ Wsz,
    const void* __restrict__ Asum, bw::TensorView asumv,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, int64_t mpad, bool a_contig) {
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 64;
    if (n0 >= N || m0 >= M) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t ng  = K / 128;

    __shared__ int8_t   sW[64][136];
    __shared__ int8_t   sA[64][136];
    __shared__ uint32_t sWsz[64];

    const int64_t m_w0 = m0 + wid * 16 + groupID;
    const int64_t m_w8 = m0 + wid * 16 + groupID + 8;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    const int mr0 = wid * 16 + groupID;
    const int mr8 = wid * 16 + groupID + 8;

    for (int64_t gi = 0; gi < ng; ++gi) {
        if (threadIdx.x < 64) {
            const int64_t nr = n0 + threadIdx.x;
            sWsz[threadIdx.x] = (nr < N) ? Wsz[nr * ng + gi] : 0u;
        }
        const int64_t k_base = gi * 128;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx  = threadIdx.x + s * 128;
            const int rl   = idx >> 3;
            const int kl16 = (idx & 7) << 4;
            const int64_t nr = n0 + rl;
            const int64_t mg = m0 + rl;
            uint4 wv4 { 0u, 0u, 0u, 0u };
            if (nr < N) {
                const uint8_t* wp = W + nr * (K / 4) + ((k_base + kl16) >> 2);
                wv4.x = kBwU2Lut[wp[0]];
                wv4.y = kBwU2Lut[wp[1]];
                wv4.z = kBwU2Lut[wp[2]];
                wv4.w = kBwU2Lut[wp[3]];
            }
            *reinterpret_cast<uint4*>(&sW[rl][kl16]) = wv4;

            int4 av4 { 0, 0, 0, 0 };
            if (mg < M) {
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                } else {
                    av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                    av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                    av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                    av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                }
            }
            *reinterpret_cast<int4*>(&sA[rl][kl16]) = av4;
        }
        __syncthreads();

        const float as_g0 = (m_w0 < M) ? bw::ld_dt(asumv.dtype, Asum, bw::offlin(asumv, gi * mpad + m_w0)) : 0.0f;
        const float as_g8 = (m_w8 < M) ? bw::ld_dt(asumv.dtype, Asum, bw::offlin(asumv, gi * mpad + m_w8)) : 0.0f;

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + tid4 * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + 16 + tid4 * 4]);
                bw_mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const int n_loc  = nt * 8 + tid4 * 2;
            const uint32_t sz0 = sWsz[n_loc + 0], sz1 = sWsz[n_loc + 1];
            const float sc0 = bw::f16_to_f32(static_cast<uint16_t>(sz0 & 0xFFFFu));
            const float zp0 = static_cast<float>(sz0 >> 16);
            const float sc1 = bw::f16_to_f32(static_cast<uint16_t>(sz1 & 0xFFFFu));
            const float zp1 = static_cast<float>(sz1 >> 16);
            acc[nt][0] = fmaf(static_cast<float>(c0) - zp0 * as_g0, sc0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1) - zp1 * as_g0, sc1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2) - zp0 * as_g8, sc0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3) - zp1 * as_g8, sc1, acc[nt][3]);
        }
        __syncthreads();
    }

    const float asc0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w0)) : 0.0f;
    const float asc8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w8)) : 0.0f;
    const int64_t ys = bw::laststride(yv);
    const int64_t y0 = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
    const int64_t y8 = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int64_t nc0 = n0 + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2] * asc8);
        }
        if (nc1 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3] * asc8);
        }
    }
}

template <int BM>
__global__ __launch_bounds__(128, 6) void bw_gemm_w8a8_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / 128;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const int8_t*   w_row  = W + row_n * K;
    const uint16_t* ws_row = Ws + row_n * ng;

    for (int64_t gi = 0; gi < ng; ++gi) {
        const float wsc = bw::f16_to_f32(ws_row[gi]);
        const int64_t k_off = gi * 128 + sub * 16;
        const int4 wv = *reinterpret_cast<const int4*>(w_row + k_off);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                int4 av4;
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + (m0 + m) * av.stride[0] + k_off);
                } else {
                    av4.x = bw_load_a4(A, av, m0 + m, K, k_off + 0,  false);
                    av4.y = bw_load_a4(A, av, m0 + m, K, k_off + 4,  false);
                    av4.z = bw_load_a4(A, av, m0 + m, K, k_off + 8,  false);
                    av4.w = bw_load_a4(A, av, m0 + m, K, k_off + 12, false);
                }
                int32_t s = 0;
                s = __dp4a(wv.x, av4.x, s);
                s = __dp4a(wv.y, av4.y, s);
                s = __dp4a(wv.z, av4.z, s);
                s = __dp4a(wv.w, av4.w, s);
                acc[m] = fmaf(static_cast<float>(s), wsc, acc[m]);
            }
        }
    }

    const int64_t ys = bw::laststride(yv);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = bw_sub8_sum_f32(acc[m]);
            if (sub == 0) {
                const float asc = bw::ld_dt(asv.dtype, As, bw::offlin(asv, m0 + m));
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, tot * asc);
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void bw_gemm_w8a8_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 64;
    if (n0 >= N || m0 >= M) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t ng  = K / 128;

    __shared__ int8_t sW[64][136];
    __shared__ int8_t sA[64][136];
    __shared__ float  sWsc[64];

    const int64_t m_w0 = m0 + wid * 16 + groupID;
    const int64_t m_w8 = m0 + wid * 16 + groupID + 8;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    const int mr0 = wid * 16 + groupID;
    const int mr8 = wid * 16 + groupID + 8;

    for (int64_t gi = 0; gi < ng; ++gi) {
        if (threadIdx.x < 64) {
            const int64_t nr = n0 + threadIdx.x;
            sWsc[threadIdx.x] = (nr < N) ? bw::f16_to_f32(Ws[nr * ng + gi]) : 0.0f;
        }
        const int64_t k_base = gi * 128;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx  = threadIdx.x + s * 128;
            const int rl   = idx >> 3;
            const int kl16 = (idx & 7) << 4;
            const int64_t nr = n0 + rl;
            const int64_t mg = m0 + rl;
            int4 wv4 { 0, 0, 0, 0 };
            if (nr < N) wv4 = *reinterpret_cast<const int4*>(W + nr * K + k_base + kl16);
            *reinterpret_cast<int4*>(&sW[rl][kl16]) = wv4;

            int4 av4 { 0, 0, 0, 0 };
            if (mg < M) {
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                } else {
                    av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                    av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                    av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                    av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                }
            }
            *reinterpret_cast<int4*>(&sA[rl][kl16]) = av4;
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + tid4 * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + 16 + tid4 * 4]);
                bw_mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const int n_loc = nt * 8 + tid4 * 2;
            const float ws0 = sWsc[n_loc + 0], ws1 = sWsc[n_loc + 1];
            acc[nt][0] = fmaf(static_cast<float>(c0), ws0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1), ws1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2), ws0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3), ws1, acc[nt][3]);
        }
        __syncthreads();
    }

    const float asc0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w0)) : 0.0f;
    const float asc8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w8)) : 0.0f;
    const int64_t ys = bw::laststride(yv);
    const int64_t y0 = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
    const int64_t y8 = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int64_t nc0 = n0 + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2] * asc8);
        }
        if (nc1 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3] * asc8);
        }
    }
}

/* ================================================================== 5. INT8 LM head (lm_row)
 *
 * - Safe 8-lane sub-warp mask `0xFFu << (threadIdx.x & 24)` (zero deadlock on NV % 4 != 0).
 * - SMEM X broadcast across all 16 vocab rows in the CTA (16x less L1/L2 traffic on X).
 * - Register-only int8 sign extraction (zero `&wv` stack spill) + hoisted sub-warp reduction.
 */
__device__ __forceinline__ float bw_dot4_s8_f32(int32_t w4, const float* xp) {
    const float w0 = static_cast<float>((w4 << 24) >> 24);
    const float w1 = static_cast<float>((w4 << 16) >> 24);
    const float w2 = static_cast<float>((w4 << 8)  >> 24);
    const float w3 = static_cast<float>(w4 >> 24);
    float p = fmaf(w0, xp[0], 0.0f);
    p = fmaf(w1, xp[1], p);
    p = fmaf(w2, xp[2], p);
    p = fmaf(w3, xp[3], p);
    return p;
}

template <int BM>
__global__ __launch_bounds__(128, 6) void bw_logits_gemm_i8_kernel(
    const void* __restrict__ X, bw::TensorView xv,
    const uint8_t* __restrict__ W,
    void* __restrict__ L, bw::TensorView lv,
    int64_t M, int64_t NV, int64_t K, int64_t row_bytes, bool x_bf16_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (m0 >= M) return;

    const int64_t nkb    = K / 128;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;
    const bool    row_ok = (row_n < NV);

    /* Hoist X row bases outside K loop. */
    int64_t x_row[BM];
    const int64_t x_ls = bw::laststride(xv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        x_row[m] = (m < m_live) ? bw::rowoff(xv, m0 + m, K) : 0;

    /* Shared X tile [BM][128] loaded once per 128-K block and shared by all 16 vocab rows. */
    __shared__ float sX[BM][132];

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint8_t*  w_row  = row_ok ? (W + row_n * row_bytes) : W;
    const uint16_t* ws_row = reinterpret_cast<const uint16_t*>(w_row + K);

    for (int64_t kb = 0; kb < nkb; ++kb) {
        const int64_t k_base = kb * 128;
        /* Cooperative load of [m_live][128] X values into SMEM (128 threads = 1 elem/thread/row). */
        if (x_bf16_contig) {
            const uint16_t* xbf = static_cast<const uint16_t*>(X);
            if (threadIdx.x < 16) {
                /* 16 threads x uint4 (8 BF16s) = 128 elements per row! */
                const int c0 = threadIdx.x * 8;
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_live) {
                        const uint4 v = *reinterpret_cast<const uint4*>(xbf + x_row[m] + k_base + c0);
                        sX[m][c0 + 0] = bw::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
                        sX[m][c0 + 1] = bw::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
                        sX[m][c0 + 2] = bw::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
                        sX[m][c0 + 3] = bw::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
                        sX[m][c0 + 4] = bw::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
                        sX[m][c0 + 5] = bw::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
                        sX[m][c0 + 6] = bw::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
                        sX[m][c0 + 7] = bw::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
                    }
                }
            }
        } else {
            const int c = threadIdx.x;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live)
                    sX[m][c] = bw::ld_dt(xv.dtype, X, x_row[m] + (k_base + c) * x_ls);
            }
        }
        __syncthreads();

        if (row_ok) {
            const float wsc = bw::bf16_to_f32(ws_row[kb]);
            const int64_t k_off = k_base + sub * 16;
            const int4 wv = *reinterpret_cast<const int4*>(w_row + k_off);
            const int sx_off = sub * 16;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const float* xp = &sX[m][sx_off];
                    float p = bw_dot4_s8_f32(wv.x, xp + 0)
                            + bw_dot4_s8_f32(wv.y, xp + 4)
                            + bw_dot4_s8_f32(wv.z, xp + 8)
                            + bw_dot4_s8_f32(wv.w, xp + 12);
                    acc[m] = fmaf(p, wsc, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    /* Reduce once per row after K exits (all 8 lanes of each active row participate cleanly). */
    if (row_ok) {
        const int64_t ls = bw::laststride(lv);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const float tot = bw_sub8_sum_f32(acc[m]);
                if (sub == 0)
                    bw::st_dt(lv.dtype, L, bw::rowoff(lv, m0 + m, NV) + row_n * ls, tot);
            }
        }
    }
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int bw_rad_dequant_w4(const RadArgs* a, RadStream s) {
    const RadTensor* wq = rad_arg_in(a, 0);
    const RadTensor* ws = rad_arg_in(a, 1);
    const RadTensor* ty = rad_arg_in(a, 2);
    if (!wq || !ws || !ty) return RAD_E_INVAL;
    if (wq->dtype != RAD_I4 || ws->dtype != RAD_F32) return RAD_E_DTYPE;
    if (ty->dtype != RAD_BF16 && ty->dtype != RAD_F16 && ty->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t N     = rad_args_geti_or(a, "N", 0);
    const int64_t K     = rad_args_geti_or(a, "K", 0);
    const int64_t group = rad_args_geti_or(a, "group", 64);
    const int twos      = static_cast<int>(rad_args_geti_or(a, "twos", 1));
    if (N <= 0 || K <= 0 || group <= 0 || (K % 8) != 0 || (K % group) != 0)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(wq) < N * K || rad_tensor_numel(ws) < N * (K / group) ||
        rad_tensor_numel(ty) < N * K)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dequant_w4");
    const int64_t words = (N * K) / 8;
    const unsigned grid = static_cast<unsigned>((words + 255) / 256);
    bw_dequant_w4_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const uint32_t*>(wq->data),
        static_cast<const uint32_t*>(ws->data),
        ty->data, bw::make_view(ty), N, K, group, twos);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_iqr(const RadArgs* a, RadStream s) {
    const RadTensor* A  = rad_arg_in(a, 0);
    const RadTensor* As = rad_arg_in(a, 1);
    const RadTensor* W  = rad_arg_in(a, 2);
    const RadTensor* S  = rad_arg_in(a, 3);
    const RadTensor* Y  = rad_arg_in(a, 4);
    if (!A || !As || !W || !S || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_I8) return RAD_E_DTYPE;
    if ((W->dtype & ~kWordMask) != BW_DT_IQR_W || (S->dtype & ~kWordMask) != BW_DT_IQR_S)
        return RAD_E_DTYPE;
    const uint32_t fw = W->dtype & kWordMask;
    if (fw != (S->dtype & kWordMask) || !built(fw)) return RAD_E_DTYPE;

    const Form f = form(fw);
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (is_trellis(f.kind) && (f.lrun < 4u || f.lrun > 15u || (N % (static_cast<int64_t>(1) << f.lrun)) != 0))
        return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data) || !bw::is_aligned16(S->data)) return RAD_E_STRIDE;

    const int64_t M = bw::tensor_rows_for(A, K);
    const int64_t nkb = K / 128;
    if (M <= 0 || rad_tensor_numel(As) < M * nkb || rad_tensor_numel(Y) < M * N)
        return RAD_E_SHAPE;

    const int64_t ub        = unit_bytes(f);
    const int64_t run_tiles = is_trellis(f.kind) ? (static_cast<int64_t>(1) << (f.lrun - 4u)) : 1;
    const bool a_contig     = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                               (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_iqr");

    if (f.kind == kTrellisMad) {
        const int64_t tail_byte_off = aux_off(f, N, K);
        const auto* Ap = static_cast<const int8_t*>(A->data);
        const auto* Wp = static_cast<const uint8_t*>(W->data);
        const auto* Sp = static_cast<const uint8_t*>(S->data);
        const auto  av  = bw::make_view(A);
        const auto  asv = bw::make_view(As);
        const auto  yv  = bw::make_view(Y);

#define DISPATCH_MAD(BVAL, LVAL, SCVAL, LRBVAL)                                              \
        do {                                                                                 \
            launch_iqr_mad<BVAL, LVAL, SCVAL, LRBVAL>(                                       \
                Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, nkb, ub, run_tiles,     \
                tail_byte_off, a_contig, cs);                                                \
            return bw::check_cuda(cudaGetLastError());                                       \
        } while (0)

        if (f.lrb == 0 && f.scale == kRowF32) {
            if (f.bits == 2 && f.L == 15) DISPATCH_MAD(2, 15, kRowF32, 0);
            if (f.bits == 2 && f.L == 16) DISPATCH_MAD(2, 16, kRowF32, 0);
            if (f.bits == 3 && f.L == 16) DISPATCH_MAD(3, 16, kRowF32, 0);
            if (f.bits == 4 && f.L == 16) DISPATCH_MAD(4, 16, kRowF32, 0);
            if (f.bits == 5 && f.L == 16) DISPATCH_MAD(5, 16, kRowF32, 0);
            if (f.bits == 6 && f.L == 16) DISPATCH_MAD(6, 16, kRowF32, 0);
            if (f.bits == 7 && f.L == 16) DISPATCH_MAD(7, 16, kRowF32, 0);
        } else if (f.lrb == 0 && f.scale == kBf16) {
            if (f.bits == 2 && f.L == 16) DISPATCH_MAD(2, 16, kBf16, 0);
            if (f.bits == 3 && f.L == 16) DISPATCH_MAD(3, 16, kBf16, 0);
            if (f.bits == 4 && f.L == 16) DISPATCH_MAD(4, 16, kBf16, 0);
            if (f.bits == 5 && f.L == 16) DISPATCH_MAD(5, 16, kBf16, 0);
            if (f.bits == 6 && f.L == 16) DISPATCH_MAD(6, 16, kBf16, 0);
            if (f.bits == 7 && f.L == 16) DISPATCH_MAD(7, 16, kBf16, 0);
        } else if (f.lrb == 0 && f.scale == kE4m3Tensor) {
            if (f.bits == 2 && f.L == 16) DISPATCH_MAD(2, 16, kE4m3Tensor, 0);
            if (f.bits == 3 && f.L == 16) DISPATCH_MAD(3, 16, kE4m3Tensor, 0);
            if (f.bits == 4 && f.L == 16) DISPATCH_MAD(4, 16, kE4m3Tensor, 0);
            if (f.bits == 5 && f.L == 16) DISPATCH_MAD(5, 16, kE4m3Tensor, 0);
            if (f.bits == 6 && f.L == 16) DISPATCH_MAD(6, 16, kE4m3Tensor, 0);
            if (f.bits == 7 && f.L == 16) DISPATCH_MAD(7, 16, kE4m3Tensor, 0);
        } else if (f.lrb == 5 && f.scale == kE4m3Tensor && f.L == 16) {
            if (f.bits == 2) DISPATCH_MAD(2, 16, kE4m3Tensor, 5);
            if (f.bits == 3) DISPATCH_MAD(3, 16, kE4m3Tensor, 5);
            if (f.bits == 4) DISPATCH_MAD(4, 16, kE4m3Tensor, 5);
            if (f.bits == 5) DISPATCH_MAD(5, 16, kE4m3Tensor, 5);
            if (f.bits == 6) DISPATCH_MAD(6, 16, kE4m3Tensor, 5);
            if (f.bits == 7) DISPATCH_MAD(7, 16, kE4m3Tensor, 5);
        }
#undef DISPATCH_MAD
    }

    auto go_gen = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_iqr_generic_kernel<BM><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint8_t*>(S->data),
            Y->data, bw::make_view(Y), M, N, K, f, a_contig);
    };
    if (M == 1)      go_gen(std::integral_constant<int, 1>{});
    else if (M <= 4) go_gen(std::integral_constant<int, 4>{});
    else             go_gen(std::integral_constant<int, 8>{});
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_i8a8(const RadArgs* a, RadStream s) {
    const RadTensor* A  = rad_arg_in(a, 0);
    const RadTensor* As = rad_arg_in(a, 1);
    const RadTensor* W  = rad_arg_in(a, 2);
    const RadTensor* Ws = rad_arg_in(a, 3);
    const RadTensor* Y  = rad_arg_in(a, 4);
    if (!A || !As || !W || !Ws || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || W->dtype != RAD_I8 || Ws->dtype != RAD_BF16) return RAD_E_DTYPE;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || (G != 128 && G != 256) || (N % 16) != 0 || (K % G) != 0)
        return RAD_E_SHAPE;
    const int64_t M  = bw::tensor_rows_for(A, K);
    const int64_t ng = K / G;
    if (M <= 0 || rad_tensor_numel(As) < M * ng || rad_tensor_numel(W) < N * K ||
        rad_tensor_numel(Ws) < N * ng || rad_tensor_numel(Y) < M * N)
        return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data) || !bw::is_contig_tensor(W) || !bw::is_contig_tensor(Ws))
        return RAD_E_STRIDE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                           (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_i8a8");

    if (M > 16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        if (G == 256) {
            bw_gemm_i8a8_mma_kernel<2><<<grid, 128, 0, cs>>>(
                static_cast<const int8_t*>(A->data), bw::make_view(A),
                As->data, bw::make_view(As),
                static_cast<const int8_t*>(W->data),
                static_cast<const uint16_t*>(Ws->data),
                Y->data, bw::make_view(Y), M, N, K, a_contig);
        } else {
            bw_gemm_i8a8_mma_kernel<1><<<grid, 128, 0, cs>>>(
                static_cast<const int8_t*>(A->data), bw::make_view(A),
                As->data, bw::make_view(As),
                static_cast<const int8_t*>(W->data),
                static_cast<const uint16_t*>(Ws->data),
                Y->data, bw::make_view(Y), M, N, K, a_contig);
        }
        return bw::check_cuda(cudaGetLastError());
    }

    auto go = [&](auto bm_tag, auto h_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int H  = decltype(h_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_i8a8_decode_kernel<BM, H><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const int8_t*>(W->data),
            static_cast<const uint16_t*>(Ws->data),
            Y->data, bw::make_view(Y), M, N, K, a_contig);
    };
    if (G == 256) {
        if (M == 1)      go(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else if (M <= 4) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        else if (M <= 8) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
        else             go(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    } else {
        if (M == 1)      go(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else if (M <= 4) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        else if (M <= 8) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        else             go(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_w2a8(const RadArgs* a, RadStream s) {
    const RadTensor* A    = rad_arg_in(a, 0);
    const RadTensor* As   = rad_arg_in(a, 1);
    const RadTensor* W    = rad_arg_in(a, 2);
    const RadTensor* Wsz  = rad_arg_in(a, 3);
    const RadTensor* Y    = rad_arg_in(a, 4);
    const RadTensor* Asum = rad_arg_in(a, 5);
    if (!A || !As || !W || !Wsz || !Y || !Asum) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || W->dtype != BW_DT_W2_PACK || Wsz->dtype != BW_DT_W2_SZ)
        return RAD_E_DTYPE;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M    = bw::tensor_rows_for(A, K);
    const int64_t ng   = K / 128;
    const int64_t mpad = (M + 15) / 16 * 16;
    if (M <= 0 || rad_tensor_numel(As) < M || rad_tensor_numel(Asum) < ng * mpad ||
        rad_tensor_numel(Y) < M * N)
        return RAD_E_SHAPE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                           (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_w2a8");

    if (M > 16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        bw_gemm_w2a8_mma_kernel<<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint32_t*>(Wsz->data),
            Asum->data, bw::make_view(Asum),
            Y->data, bw::make_view(Y), M, N, K, mpad, a_contig);
        return bw::check_cuda(cudaGetLastError());
    }

    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_w2a8_decode_kernel<BM><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint32_t*>(Wsz->data),
            Asum->data, bw::make_view(Asum),
            Y->data, bw::make_view(Y), M, N, K, mpad, a_contig);
    };
    if (M == 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else if (M <= 8) go(std::integral_constant<int, 8>{});
    else             go(std::integral_constant<int, 16>{});
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_w8a8(const RadArgs* a, RadStream s) {
    const RadTensor* A  = rad_arg_in(a, 0);
    const RadTensor* As = rad_arg_in(a, 1);
    const RadTensor* W  = rad_arg_in(a, 2);
    const RadTensor* Ws = rad_arg_in(a, 3);
    const RadTensor* Y  = rad_arg_in(a, 4);
    if (!A || !As || !W || !Ws || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || W->dtype != BW_DT_W8_PACK || Ws->dtype != BW_DT_W8_S)
        return RAD_E_DTYPE;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(A, K);
    if (M <= 0 || rad_tensor_numel(As) < M || rad_tensor_numel(Y) < M * N) return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data)) return RAD_E_STRIDE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                           (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_w8a8");

    if (M > 16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        bw_gemm_w8a8_mma_kernel<<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const int8_t*>(W->data),
            static_cast<const uint16_t*>(Ws->data),
            Y->data, bw::make_view(Y), M, N, K, a_contig);
        return bw::check_cuda(cudaGetLastError());
    }

    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_w8a8_decode_kernel<BM><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const int8_t*>(W->data),
            static_cast<const uint16_t*>(Ws->data),
            Y->data, bw::make_view(Y), M, N, K, a_contig);
    };
    if (M == 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else if (M <= 8) go(std::integral_constant<int, 8>{});
    else             go(std::integral_constant<int, 16>{});
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_logits_gemm_i8(const RadArgs* a, RadStream s) {
    const RadTensor* X = rad_arg_in(a, 0);
    const RadTensor* W = rad_arg_in(a, 1);
    const RadTensor* L = rad_arg_in(a, 2);
    if (!X || !W || !L) return RAD_E_INVAL;
    if (W->dtype != BW_DT_I8_LM) return RAD_E_DTYPE;

    const int64_t NV = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t K  = rad_args_geti_or(a, "n_embd", 0);
    if (NV <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(X, K);
    if (M <= 0 || rad_tensor_numel(L) < M * NV) return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data)) return RAD_E_STRIDE;

    const int64_t rb = lm_row_bytes(K);
    const bool x_bf16_contig = (X->dtype == RAD_BF16 && X->rank == 2 && X->shape[1] == K &&
                                X->stride[1] == 1 && (X->stride[0] & 7) == 0 &&
                                bw::is_aligned16(X->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_logits_gemm_i8");

    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((NV + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_logits_gemm_i8_kernel<BM><<<grid, 128, 0, cs>>>(
            X->data, bw::make_view(X),
            static_cast<const uint8_t*>(W->data),
            L->data, bw::make_view(L), M, NV, K, rb, x_bf16_contig);
    };
    if (M == 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else if (M <= 8) go(std::integral_constant<int, 8>{});
    else             go(std::integral_constant<int, 16>{});
    return bw::check_cuda(cudaGetLastError());
}
