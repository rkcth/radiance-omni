/* bw_gemm_q.cu -- Dense quantized GEMMs (`gemm_nt_q`: fp8a8, w4a8, mxfp4a8) for Blackwell sm_120.
 *
 * Matches libref/ref_gemm.cpp & ref_gemm.h scale-stream semantics (per-row, per-group, 2D block-scaled
 * [ceil(N/rblk), ceil(K/group)], E8M0 exponents, ParoQuant pb1/pb2 multi-part activations, and
 * i8_step_pos ordering for w4a8 INT8 activations).
 *
 * Kernels:
 *   1. bw_gemm_fp8a8:   FP8 E4M3 x FP8 E4M3 with group/block scales (vectorized decode + shared-mem tiled prefill)
 *   2. bw_gemm_w4a8:    INT4 (packed nibbles) x INT8 (dp4a + i8_step_pos) or FP8 E4M3
 *   3. bw_gemm_mxfp4a8: FP4 E2M1 (packed nibbles) + E8M0 (group 32) x FP8/I8/BF16 with pb1/pb2 parts
 */
#include "bw_common.cuh"

#include <algorithm>
#include <cstring>

namespace {

/* Mirrors ref::Scales (libref/ref_gemm.h) for device-side scale indexing. */
struct BwScales {
    const void* p;
    uint32_t    dt;
    int64_t     rs;
    int64_t     cs;
    int64_t     group;
    int64_t     rblk;
    int         e8m0;

    __device__ __forceinline__ float grp(int64_t row, int64_t g) const {
        if (!p) return 1.0f;
        const int64_t idx = (rblk > 1 ? (row / rblk) : row) * rs + g * cs;
        if (e8m0) return bw::e8m0_to_f32(static_cast<const uint8_t*>(p)[idx]);
        return bw::ld_dt(dt, p, idx);
    }

    __device__ __forceinline__ float at(int64_t row, int64_t k) const {
        return grp(row, group > 0 ? (k / group) : 0);
    }
};

static inline int64_t bw_grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return ((ext + b - 1) / b == blocks) ? b : lo;
}

static inline BwScales make_bw_scales(const RadTensor* s, int64_t rows, int64_t K, bool mxfp4_weight) {
    BwScales q{};
    q.rblk = 1;
    if (!s || !s->data || rows <= 0 || rad_tensor_numel(s) <= 0) {
        q.p = nullptr;
        q.group = K;
        q.dt = RAD_F32;
        q.e8m0 = 0;
        return q;
    }
    q.p  = s->data;
    q.dt = s->dtype;
    int64_t groups = 0;
    if (s->rank >= 2) {
        const int64_t srows = s->shape[s->rank - 2];
        q.rblk = (srows >= rows) ? 1 : bw_grid_block(rows, srows);
        groups = s->shape[s->rank - 1];
        q.rs   = s->stride[s->rank - 2];
        q.cs   = s->stride[s->rank - 1];
    } else {
        const int64_t nel = rad_tensor_numel(s);
        if (nel >= rows) {
            groups = nel / rows;
            q.rs   = groups;
        } else {
            groups = 1;
            q.rblk = bw_grid_block(rows, nel);
            q.rs   = 1;
        }
        q.cs = 1;
    }
    q.group = bw_grid_block(K, groups);
    q.e8m0  = ((s->dtype == RAD_E8M0) || (mxfp4_weight && s->dtype == RAD_U8)) ? 1 : 0;
    return q;
}

static inline int64_t bw_mat_row_stride(const RadTensor* t, int64_t cols) {
    if (!t || t->rank < 2) return cols;
    int64_t span = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span == cols) return (i > 0) ? t->stride[i - 1] : cols;
        if (span > cols) break;
    }
    return t->stride[t->rank - 2];
}

/* ================================================================== 1. Dense FP8A8 GEMM */

/* Decode / small-M warp-per-output kernel (handles arbitrary K, strides, 2D block scales). */
__global__ void bw_gemm_fp8a8_warp_kernel(const uint8_t* __restrict__ A, int64_t ars, int64_t acs,
                                          const uint8_t* __restrict__ B, int64_t brs, int64_t bcs,
                                          BwScales SA, BwScales SB,
                                          void* __restrict__ Y, bw::TensorView yv,
                                          int64_t M, int64_t N, int64_t K) {
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * N) return;
    const int64_t m = widx / N;
    const int64_t n = widx % N;
    const int64_t g = (SB.group > 0) ? SB.group : K;
    const int64_t ngrp = (K + g - 1) / g;
    const bool coarse_a = (!SA.p || SA.group >= g);
    const bool contig = (acs == 1 && bcs == 1);
    const uint8_t* ar = A + m * ars;
    const uint8_t* br = B + n * brs;

    float acc = 0.0f;
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        const int64_t len = k1 - k0;
        const float sb = SB.grp(n, gi);
        float sub = 0.0f;
        if (coarse_a) {
            if (contig && ((k0 & 3) == 0) && (len >= 128) && ((len & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(ar + k0) & 3u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(br + k0) & 3u) == 0u)) {
                const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar + k0);
                const uint32_t* b4 = reinterpret_cast<const uint32_t*>(br + k0);
                const int64_t n4 = len >> 2;
                for (int64_t j = lane; j < n4; j += 32) {
                    const uint32_t av = a4[j];
                    const uint32_t bv = b4[j];
                    sub = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(av)),
                               bw::fp8e4m3_to_f32(static_cast<uint8_t>(bv)), sub);
                    sub = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(av >> 8)),
                               bw::fp8e4m3_to_f32(static_cast<uint8_t>(bv >> 8)), sub);
                    sub = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(av >> 16)),
                               bw::fp8e4m3_to_f32(static_cast<uint8_t>(bv >> 16)), sub);
                    sub = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(av >> 24)),
                               bw::fp8e4m3_to_f32(static_cast<uint8_t>(bv >> 24)), sub);
                }
            } else {
                for (int64_t k = k0 + lane; k < k1; k += 32) {
                    sub = fmaf(bw::fp8e4m3_to_f32(ar[k * acs]),
                               bw::fp8e4m3_to_f32(br[k * bcs]), sub);
                }
            }
            sub = bw::warp_sum_f32(sub);
            if (lane == 0) acc += (sub * SA.at(m, k0)) * sb;
        } else {
            for (int64_t k = k0 + lane; k < k1; k += 32) {
                sub = fmaf(bw::fp8e4m3_to_f32(ar[k * acs]) * SA.at(m, k),
                           bw::fp8e4m3_to_f32(br[k * bcs]), sub);
            }
            sub = bw::warp_sum_f32(sub);
            if (lane == 0) acc += sub * sb;
        }
    }
    if (lane == 0) {
        bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + n * bw::laststride(yv), acc);
    }
}

/* Prefill shared-memory tiled FP8A8 kernel: BM=16, BN=16, BK=64 with 100% coalesced sA & sB loads. */
__global__ void bw_gemm_fp8a8_tiled_kernel(const uint8_t* __restrict__ A, int64_t ars,
                                           const uint8_t* __restrict__ B, int64_t brs,
                                           BwScales SA, BwScales SB,
                                           void* __restrict__ Y, bw::TensorView yv,
                                           int64_t M, int64_t N, int64_t K) {
    constexpr int BM = 16, BN = 16, BK = 64;
    const int tx = threadIdx.x;  /* 0..15 -> n (compute), k (coalesced load!) */
    const int ty = threadIdx.y;  /* 0..15 -> m (compute), row (coalesced load!) */
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
    const int64_t m  = m0 + ty;
    const int64_t n  = n0 + tx;
    const int64_t nb = n0 + ty;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    const int64_t g = (SB.group > 0) ? SB.group : K;
    const int64_t ngrp = (K + g - 1) / g;
    float acc = 0.0f;

    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        float sub = 0.0f;
        for (int64_t ks = k0; ks < k1; ks += BK) {
            const int64_t kl = (ks + BK < k1) ? BK : (k1 - ks);
            for (int c = tx; c < BK; c += BN) {
                sA[ty][c] = (m < M && c < kl) ? bw::fp8e4m3_to_f32(A[m * ars + ks + c]) : 0.0f;
                sB[ty][c] = (nb < N && c < kl) ? bw::fp8e4m3_to_f32(B[nb * brs + ks + c]) : 0.0f;
            }
            __syncthreads();
            if (m < M && n < N) {
#pragma unroll 8
                for (int c = 0; c < BK; ++c) {
                    sub = fmaf(sA[ty][c], sB[tx][c], sub);
                }
            }
            __syncthreads();
        }
        if (m < M && n < N) {
            acc += (sub * SA.at(m, k0)) * SB.grp(n, gi);
        }
    }
    if (m < M && n < N) {
        bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + n * bw::laststride(yv), acc);
    }
}

/* ================================================================== 2. Dense W4A8 GEMM */

__device__ __forceinline__ int64_t bw_i8_step_pos(int64_t c) {
    return (c & ~static_cast<int64_t>(12)) | ((c & 4) << 1) | ((c & 8) >> 1);
}

__device__ __forceinline__ int32_t bw_unpack_i4x4(uint16_t two_bytes) {
    /* 4 signed 2's-complement nibbles -> packed int8x4 for __dp4a */
    const uint32_t n0 = (two_bytes & 0xFu);
    const uint32_t n1 = ((two_bytes >> 4) & 0xFu);
    const uint32_t n2 = ((two_bytes >> 8) & 0xFu);
    const uint32_t n3 = ((two_bytes >> 12) & 0xFu);
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((n0 ^ 8u) - 8u)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((n1 ^ 8u) - 8u)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((n2 ^ 8u) - 8u)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((n3 ^ 8u) - 8u)));
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__global__ void bw_gemm_w4a8_i8_dp4a_kernel(const int8_t* __restrict__ A, int64_t ars,
                                            const uint8_t* __restrict__ B, int64_t b_row_bytes,
                                            BwScales SA, BwScales SB,
                                            void* __restrict__ Y, bw::TensorView yv,
                                            int64_t M, int64_t N, int64_t K) {
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * N) return;
    const int64_t m = widx / N;
    const int64_t n = widx % N;
    const int64_t g = (SB.group > 0) ? SB.group : K;
    const int64_t ngrp = (K + g - 1) / g;
    const bool coarse_a = (!SA.p || SA.group >= g);
    const int8_t*  ar = A + m * ars;
    const uint8_t* br = B + n * b_row_bytes;

    float acc = 0.0f;
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        const int64_t len = k1 - k0;
        const float sb = SB.grp(n, gi);
        if (coarse_a && ((k0 & 15) == 0) && ((len & 15) == 0)) {
            int32_t isum = 0;
            const int64_t n16 = len >> 4;
            for (int64_t s = lane; s < n16; s += 32) {
                const int64_t kk = k0 + (s << 4);
                /* Load 16 i8 bytes in step order: dwords 1 and 2 are swapped relative to column order. */
                uint32_t a0, a1, a2, a3;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(ar + kk);
                if ((addr & 15u) == 0u) {
                    const uint4 av = *reinterpret_cast<const uint4*>(ar + kk);
                    a0 = av.x; a1 = av.z; a2 = av.y; a3 = av.w;
                } else if ((addr & 3u) == 0u) {
                    const uint32_t* ap = reinterpret_cast<const uint32_t*>(ar + kk);
                    a0 = ap[0]; a1 = ap[2]; a2 = ap[1]; a3 = ap[3];
                } else {
                    const uint8_t* p8 = reinterpret_cast<const uint8_t*>(ar + kk);
                    auto ld32 = [&](int off) -> uint32_t {
                        return static_cast<uint32_t>(p8[off])
                             | (static_cast<uint32_t>(p8[off + 1]) << 8)
                             | (static_cast<uint32_t>(p8[off + 2]) << 16)
                             | (static_cast<uint32_t>(p8[off + 3]) << 24);
                    };
                    a0 = ld32(0); a1 = ld32(8); a2 = ld32(4); a3 = ld32(12);
                }
                const uint8_t* bp = br + (kk >> 1);
                const uint16_t w0 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const uint16_t w1 = static_cast<uint16_t>(bp[2]) | (static_cast<uint16_t>(bp[3]) << 8);
                const uint16_t w2 = static_cast<uint16_t>(bp[4]) | (static_cast<uint16_t>(bp[5]) << 8);
                const uint16_t w3 = static_cast<uint16_t>(bp[6]) | (static_cast<uint16_t>(bp[7]) << 8);
                isum = __dp4a(static_cast<int32_t>(a0), bw_unpack_i4x4(w0), isum);
                isum = __dp4a(static_cast<int32_t>(a1), bw_unpack_i4x4(w1), isum);
                isum = __dp4a(static_cast<int32_t>(a2), bw_unpack_i4x4(w2), isum);
                isum = __dp4a(static_cast<int32_t>(a3), bw_unpack_i4x4(w3), isum);
            }
            for (int off = 16; off > 0; off >>= 1) isum += __shfl_xor_sync(0xFFFFFFFFu, isum, off);
            if (lane == 0) acc += (static_cast<float>(isum) * SA.at(m, k0)) * sb;
        } else {
            float sub = 0.0f;
            for (int64_t k = k0 + lane; k < k1; k += 32) {
                const float av = static_cast<float>(ar[bw_i8_step_pos(k)]);
                const uint8_t b = br[k >> 1];
                const uint8_t nib = (k & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0xFu);
                const float wv = static_cast<float>(static_cast<int>(nib ^ 8u) - 8);
                sub = fmaf(coarse_a ? av : (av * SA.at(m, k)), wv, sub);
            }
            sub = bw::warp_sum_f32(sub);
            if (lane == 0) acc += (coarse_a ? (sub * SA.at(m, k0)) : sub) * sb;
        }
    }
    if (lane == 0) {
        bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + n * bw::laststride(yv), acc);
    }
}

__global__ void bw_gemm_w4a8_generic_kernel(const void* __restrict__ A, uint32_t adt,
                                            int64_t ars, int64_t acs,
                                            const uint8_t* __restrict__ B, int64_t b_row_bytes,
                                            BwScales SA, BwScales SB,
                                            void* __restrict__ Y, bw::TensorView yv,
                                            int64_t M, int64_t N, int64_t K) {
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * N) return;
    const int64_t m = widx / N;
    const int64_t n = widx % N;
    const int64_t g = (SB.group > 0) ? SB.group : K;
    const int64_t ngrp = (K + g - 1) / g;
    const bool coarse_a = (!SA.p || SA.group >= g);
    const int64_t a0 = m * ars;
    const uint8_t* br = B + n * b_row_bytes;

    float acc = 0.0f;
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        const float sb = SB.grp(n, gi);
        float sub = 0.0f;
        for (int64_t k = k0 + lane; k < k1; k += 32) {
            const float av = bw::ld_dt(adt, A, a0 + k * acs);
            const uint8_t b = br[k >> 1];
            const uint8_t nib = (k & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0xFu);
            const float wv = static_cast<float>(static_cast<int>(nib ^ 8u) - 8);
            sub = fmaf(coarse_a ? av : (av * SA.at(m, k)), wv, sub);
        }
        sub = bw::warp_sum_f32(sub);
        if (lane == 0) acc += (coarse_a ? (sub * SA.at(m, k0)) : sub) * sb;
    }
    if (lane == 0) {
        bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + n * bw::laststride(yv), acc);
    }
}

/* ================================================================== 3. Dense MXFP4A8 GEMM */

__global__ void bw_gemm_mxfp4a8_warp_kernel(const void* __restrict__ A, uint32_t adt,
                                            int64_t ars, int64_t acs,
                                            const uint8_t* __restrict__ B, int64_t b_row_bytes,
                                            BwScales SA, BwScales SB,
                                            void* __restrict__ Y, bw::TensorView yv,
                                            int64_t M, int64_t N, int64_t K,
                                            int64_t e1, int64_t e2, int64_t sa_part) {
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * N) return;
    const int64_t m = widx / N;
    const int64_t n = widx % N;
    const int64_t part = (n < e1) ? 0 : ((n < e2) ? 1 : 2);
    const int64_t ak0  = part * K;
    const int64_t sk0  = part * sa_part;
    const int64_t g    = (SB.group > 0) ? SB.group : 32;
    const int64_t ngrp = (K + g - 1) / g;
    const bool coarse_a = (!SA.p || SA.group >= g);
    const int64_t a0 = m * ars;
    const uint8_t* br = B + n * b_row_bytes;

    float acc = 0.0f;
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        const float sb = SB.grp(n, gi);
        float sub = 0.0f;
        for (int64_t k = k0 + lane; k < k1; k += 32) {
            const float av = bw::ld_dt(adt, A, a0 + (ak0 + k) * acs);
            const uint8_t b = br[k >> 1];
            const uint8_t nib = (k & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0xFu);
            const float wv = bw::mxfp4_to_f32(nib);
            if (coarse_a) {
                sub = fmaf(av, wv, sub);
            } else {
                const float sa = SA.p ? SA.grp(m, sk0 + (SA.group > 0 ? (k / SA.group) : 0)) : 1.0f;
                sub = fmaf(av * sa, wv, sub);
            }
        }
        sub = bw::warp_sum_f32(sub);
        if (lane == 0) {
            const float sa = (coarse_a && SA.p) ? SA.grp(m, sk0 + (SA.group > 0 ? (k0 / SA.group) : 0)) : 1.0f;
            acc += (sub * sa) * sb;
        }
    }
    if (lane == 0) {
        bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + n * bw::laststride(yv), acc);
    }
}

/* Prefill shared-memory tiled MXFP4A8 kernel with 100% coalesced sA & sB loads + ParoQuant part slice. */
__global__ void bw_gemm_mxfp4a8_tiled_kernel(const void* __restrict__ A, uint32_t adt, int64_t ars,
                                             const uint8_t* __restrict__ B, int64_t b_row_bytes,
                                             BwScales SA, BwScales SB,
                                             void* __restrict__ Y, bw::TensorView yv,
                                             int64_t M, int64_t N_total, int64_t n_beg, int64_t n_end,
                                             int64_t K, int64_t ak0, int64_t sk0) {
    constexpr int BM = 16, BN = 16, BK = 32;
    const int tx = threadIdx.x;  /* 0..15 -> n (compute), k/byte (coalesced load!) */
    const int ty = threadIdx.y;  /* 0..15 -> m (compute), row (coalesced load!) */
    const int64_t m  = static_cast<int64_t>(blockIdx.y) * BM + ty;
    const int64_t n0 = n_beg + static_cast<int64_t>(blockIdx.x) * BN;
    const int64_t n  = n0 + tx;
    const int64_t nb = n0 + ty;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    const int64_t ngrp = K / 32;
    float acc = 0.0f;
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * 32;
        for (int c = tx; c < 32; c += BN) {
            sA[ty][c] = (m < M) ? bw::ld_dt(adt, A, m * ars + ak0 + k0 + c) : 0.0f;
        }
        /* Each thread loads 1 packed byte (= 2 nibbles) -> 16 contiguous bytes per row, 0 duplicate reads! */
        if (nb < n_end) {
            const uint8_t b = B[nb * b_row_bytes + (k0 >> 1) + tx];
            sB[ty][tx * 2 + 0] = bw::mxfp4_to_f32(static_cast<uint8_t>(b & 0xFu));
            sB[ty][tx * 2 + 1] = bw::mxfp4_to_f32(static_cast<uint8_t>(b >> 4));
        } else {
            sB[ty][tx * 2 + 0] = 0.0f;
            sB[ty][tx * 2 + 1] = 0.0f;
        }
        __syncthreads();
        if (m < M && n < n_end) {
            float sub = 0.0f;
#pragma unroll 8
            for (int c = 0; c < 32; ++c) sub = fmaf(sA[ty][c], sB[tx][c], sub);
            const float sa = SA.p ? SA.grp(m, sk0 + (SA.group > 0 ? (k0 / SA.group) : 0)) : 1.0f;
            acc += (sub * sa) * SB.grp(n, gi);
        }
        __syncthreads();
    }
    if (m < M && n < n_end) {
        bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N_total) + n * bw::laststride(yv), acc);
    }
}

}  /* namespace */

extern "C" int bw_rad_gemm_fp8a8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* A   = rad_arg_in(a, 0);
    const RadTensor* as_ = rad_arg_in(a, 1);
    const RadTensor* B   = rad_arg_in(a, 2);
    const RadTensor* bs_ = rad_arg_in(a, 3);
    const RadTensor* Y   = rad_arg_in(a, 4);
    if (!A || !B || !Y) return RAD_E_INVAL;
    if (rad_arg_in(a, 5) || rad_arg_in(a, 6)) return RAD_E_UNSUPPORTED;
    if (rad_args_geti_or(a, "pb1", 0) != 0 || rad_args_geti_or(a, "pb2", 0) != 0)
        return RAD_E_UNSUPPORTED;
    if (A->dtype != RAD_F8E4M3 || B->dtype != RAD_F8E4M3 || !bw::is_float_dt(Y->dtype))
        return RAD_E_DTYPE;
    if (as_ && !bw::is_float_dt(as_->dtype) && as_->dtype != RAD_E8M0) return RAD_E_DTYPE;
    if (bs_ && !bw::is_float_dt(bs_->dtype) && bs_->dtype != RAD_E8M0) return RAD_E_DTYPE;

    const int64_t K = rad_args_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = rad_args_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || N <= 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(Y, N);
    if (M <= 0 || rad_tensor_numel(A) < M * K || rad_tensor_numel(B) < N * K) return RAD_E_SHAPE;

    const BwScales SA = make_bw_scales(as_, M, K, false);
    const BwScales SB = make_bw_scales(bs_, N, K, false);
    const int64_t gp = rad_args_geti_or(a, "group", 0);
    if (gp > 0 && SB.p && SB.group != gp) return RAD_E_SHAPE;

    const int64_t ars = bw_mat_row_stride(A, K);
    const int64_t acs = (A->rank >= 2) ? A->stride[A->rank - 1] : 1;
    const int64_t brs = bw_mat_row_stride(B, K);
    const int64_t bcs = (B->rank >= 2) ? B->stride[B->rank - 1] : 1;

    bw::drain_stale_error("bw_gemm_fp8a8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    const bool coarse_a = (!SA.p || SA.group >= (SB.group > 0 ? SB.group : K));
    if (M > 4 && acs == 1 && bcs == 1 && coarse_a) {
        dim3 block(16, 16);
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
        bw_gemm_fp8a8_tiled_kernel<<<grid, block, 0, cs>>>(
            static_cast<const uint8_t*>(A->data), ars,
            static_cast<const uint8_t*>(B->data), brs,
            SA, SB, Y->data, bw::make_view(Y), M, N, K);
    } else {
        constexpr int kThreads = 256;
        const int64_t warps = M * N;
        const unsigned grid = static_cast<unsigned>((warps * 32 + kThreads - 1) / kThreads);
        bw_gemm_fp8a8_warp_kernel<<<grid, kThreads, 0, cs>>>(
            static_cast<const uint8_t*>(A->data), ars, acs,
            static_cast<const uint8_t*>(B->data), brs, bcs,
            SA, SB, Y->data, bw::make_view(Y), M, N, K);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_w4a8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* A   = rad_arg_in(a, 0);
    const RadTensor* as_ = rad_arg_in(a, 1);
    const RadTensor* B   = rad_arg_in(a, 2);
    const RadTensor* bs_ = rad_arg_in(a, 3);
    const RadTensor* Y   = rad_arg_in(a, 4);
    if (!A || !B || !Y) return RAD_E_INVAL;
    if (rad_arg_in(a, 5) || rad_arg_in(a, 6)) return RAD_E_UNSUPPORTED;
    if (rad_args_geti_or(a, "pb1", 0) != 0 || rad_args_geti_or(a, "pb2", 0) != 0)
        return RAD_E_UNSUPPORTED;
    if (B->dtype != RAD_I4 || !bw::is_float_dt(Y->dtype)) return RAD_E_DTYPE;
    if (A->dtype != RAD_I8 && A->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    if (as_ && !bw::is_float_dt(as_->dtype) && as_->dtype != RAD_E8M0) return RAD_E_DTYPE;
    if (bs_ && !bw::is_float_dt(bs_->dtype) && bs_->dtype != RAD_E8M0) return RAD_E_DTYPE;

    const int64_t K = rad_args_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = rad_args_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || (K & 1) != 0 || N <= 0) return RAD_E_SHAPE;
    if (B->rank >= 2 && B->shape[B->rank - 1] != K) return RAD_E_SHAPE;
    if (A->dtype == RAD_I8 && (K % 16) != 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(Y, N);
    if (M <= 0 || rad_tensor_numel(A) < M * K || rad_tensor_numel(B) < N * K) return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(B)) return RAD_E_STRIDE;

    const BwScales SA = make_bw_scales(as_, M, K, false);
    const BwScales SB = make_bw_scales(bs_, N, K, false);
    const int64_t gp = rad_args_geti_or(a, "group", 0);
    if (gp > 0 && SB.p && SB.group != gp) return RAD_E_SHAPE;

    const int64_t ars = bw_mat_row_stride(A, K);
    const int64_t acs = (A->rank >= 2) ? A->stride[A->rank - 1] : 1;
    if (A->dtype == RAD_I8 && acs != 1) return RAD_E_STRIDE;
    const int64_t b_row_bytes = K / 2;

    bw::drain_stale_error("bw_gemm_w4a8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    constexpr int kThreads = 256;
    const int64_t warps = M * N;
    const unsigned grid = static_cast<unsigned>((warps * 32 + kThreads - 1) / kThreads);
    if (A->dtype == RAD_I8) {
        bw_gemm_w4a8_i8_dp4a_kernel<<<grid, kThreads, 0, cs>>>(
            static_cast<const int8_t*>(A->data), ars,
            static_cast<const uint8_t*>(B->data), b_row_bytes,
            SA, SB, Y->data, bw::make_view(Y), M, N, K);
    } else {
        bw_gemm_w4a8_generic_kernel<<<grid, kThreads, 0, cs>>>(
            A->data, A->dtype, ars, acs,
            static_cast<const uint8_t*>(B->data), b_row_bytes,
            SA, SB, Y->data, bw::make_view(Y), M, N, K);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_mxfp4a8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* A   = rad_arg_in(a, 0);
    const RadTensor* as_ = rad_arg_in(a, 1);
    const RadTensor* B   = rad_arg_in(a, 2);
    const RadTensor* bs_ = rad_arg_in(a, 3);
    const RadTensor* Y   = rad_arg_in(a, 4);
    if (!A || !B || !Y) return RAD_E_INVAL;
    if (rad_arg_in(a, 5)) return RAD_E_UNSUPPORTED;  /* a_sum not used */
    /* a[6] (b_ref) is accepted and ignored, matching ref_gemm.cpp:418. */
    if (B->dtype != RAD_FP4E2M1 || !bw::is_float_dt(Y->dtype)) return RAD_E_DTYPE;
    if (A->dtype != RAD_F8E4M3 && A->dtype != RAD_I8 && !bw::is_float_dt(A->dtype))
        return RAD_E_DTYPE;
    if (as_ && !bw::is_float_dt(as_->dtype) && as_->dtype != RAD_E8M0) return RAD_E_DTYPE;
    if (bs_ && bs_->dtype != RAD_E8M0 && bs_->dtype != RAD_U8 && !bw::is_float_dt(bs_->dtype))
        return RAD_E_DTYPE;

    const int64_t K = rad_args_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = rad_args_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || (K % 32) != 0 || N <= 0) return RAD_E_SHAPE;
    if (B->rank >= 2 && B->shape[B->rank - 1] != K) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(Y, N);
    if (M <= 0 || rad_tensor_numel(B) < N * K) return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(B)) return RAD_E_STRIDE;

    const int64_t pb1 = rad_args_geti_or(a, "pb1", 0);
    const int64_t pb2 = rad_args_geti_or(a, "pb2", 0);
    const int64_t e1  = (pb1 > 0) ? std::min<int64_t>(pb1, N) : N;
    const int64_t e2  = (pb2 > 0) ? std::max<int64_t>(e1, std::min<int64_t>(pb2, N)) : N;
    const int64_t parts = (e2 < N) ? 3 : ((e1 < N) ? 2 : 1);
    const int64_t acols = parts * K;
    if (parts > 1) {
        if (A->rank < 2 || A->shape[A->rank - 1] != acols || (e1 % 16) != 0 || (e2 % 16) != 0)
            return RAD_E_SHAPE;
        if (!as_ || as_->rank < 2 || as_->shape[as_->rank - 2] <= 0 ||
            as_->shape[as_->rank - 1] <= 0 || (as_->shape[as_->rank - 1] % parts) != 0)
            return RAD_E_SHAPE;
    }
    if (rad_tensor_numel(A) < M * acols) return RAD_E_SHAPE;

    BwScales SA{};
    int64_t sa_part = 0;
    if (parts > 1) {
        sa_part = as_->shape[as_->rank - 1] / parts;
        const int64_t srows = as_->shape[as_->rank - 2];
        SA.p     = as_->data;
        SA.dt    = as_->dtype;
        SA.rs    = as_->stride[as_->rank - 2];
        SA.cs    = as_->stride[as_->rank - 1];
        SA.rblk  = (srows >= M) ? 1 : bw_grid_block(M, srows);
        SA.group = bw_grid_block(K, sa_part);
        SA.e8m0  = (as_->dtype == RAD_E8M0) ? 1 : 0;
    } else {
        SA = make_bw_scales(as_, M, K, false);
        SA.e8m0 = (as_ && as_->dtype == RAD_E8M0) ? 1 : 0;
    }
    const BwScales SB = make_bw_scales(bs_, N, K, true);
    const int64_t gp = rad_args_geti_or(a, "group", 0);
    if (gp > 0 && SB.p && SB.group != gp) return RAD_E_SHAPE;

    const int64_t ars = bw_mat_row_stride(A, acols);
    const int64_t acs = (A->rank >= 2) ? A->stride[A->rank - 1] : 1;
    const int64_t b_row_bytes = K / 2;

    bw::drain_stale_error("bw_gemm_mxfp4a8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    const bool coarse_a = (!SA.p || SA.group >= (SB.group > 0 ? SB.group : 32));
    if (M > 4 && acs == 1 && SB.group == 32 && coarse_a) {
        /* Host-loop ParoQuant parts so multi-part prefills stay on the coalesced tiled kernel! */
        const int64_t bounds[4] = { 0, e1, e2, N };
        dim3 block(16, 16);
        for (int p = 0; p < parts; ++p) {
            const int64_t nb = bounds[p];
            const int64_t ne = (p == parts - 1) ? N : bounds[p + 1];
            if (ne <= nb) continue;
            dim3 grid(static_cast<unsigned>((ne - nb + 15) / 16), static_cast<unsigned>((M + 15) / 16));
            bw_gemm_mxfp4a8_tiled_kernel<<<grid, block, 0, cs>>>(
                A->data, A->dtype, ars,
                static_cast<const uint8_t*>(B->data), b_row_bytes,
                SA, SB, Y->data, bw::make_view(Y), M, N, nb, ne, K, p * K, p * sa_part);
            const int rc = bw::check_cuda(cudaGetLastError());
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    } else {
        constexpr int kThreads = 256;
        const int64_t warps = M * N;
        const unsigned grid = static_cast<unsigned>((warps * 32 + kThreads - 1) / kThreads);
        bw_gemm_mxfp4a8_warp_kernel<<<grid, kThreads, 0, cs>>>(
            A->data, A->dtype, ars, acs,
            static_cast<const uint8_t*>(B->data), b_row_bytes,
            SA, SB, Y->data, bw::make_view(Y), M, N, K, e1, e2, sa_part);
    }
    return bw::check_cuda(cudaGetLastError());
}
