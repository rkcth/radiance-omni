/* bw_gemm_q.cu -- Dense quantized GEMMs (`gemm_nt_q`: fp8a8, w4a8) for Blackwell sm_120.
 *
 * Matches libref/ref_gemm.cpp & ref_gemm.h scale-stream semantics (per-row, per-group, 2D block-scaled
 * [ceil(N/rblk), ceil(K/group)], E8M0 exponents, and i8_step_pos ordering for w4a8 INT8 activations).
 *
 * Kernels:
 *   1. bw_gemm_fp8a8:   sm_120 native FP8 Tensor Core MMA
 *                       (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32, BM=32 BN=32 BK=64)
 *                       for prefill + shared-mem tiled fallback + vectorized decode GEMV
 *   2. bw_gemm_w4a8:    sm_120 Tensor Core IMMA (m16n8k32.s32.s8.s8.s32) for INT8 prefill +
 *                       dp4a decode GEMV (with exact i8_step_pos ordering) + FP8 generic
 *
 * MXFP4 / NVFP4 block-scaled dense GEMMs (`bw_rad_gemm_mxfp4a8`) live in bw_gemm_fp4.cu.
 */
#include "bw_common.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstring>

namespace {

/* ================================================================== sm_120 MMA PTX helpers */

__device__ __forceinline__ void bw_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void bw_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* Mirrors ref::Scales (libref/ref_gemm.h) for device-side scale indexing.
 * Explicitly zero-padded (48 B) for CUDA Graph tape_diff byte-exactness. */
struct BwScales {
    const void* p;
    int64_t     rs;
    int64_t     cs;
    int64_t     group;
    int64_t     rblk;
    uint32_t    dt;
    uint32_t    e8m0;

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
static_assert(sizeof(BwScales) == sizeof(void*) + 4 * sizeof(int64_t) + 2 * sizeof(uint32_t),
              "BwScales must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwScales>::value,
              "BwScales must be trivially copyable");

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
    const bool coarse_a = (!SA.p || SA.group >= K || (SA.group >= g && (SA.group % g) == 0));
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

/* Prefill shared-memory tiled FP8A8 kernel (1D grid: unlimited M; fallback for non-16 K/group). */
__global__ void bw_gemm_fp8a8_tiled_kernel(const uint8_t* __restrict__ A, int64_t ars,
                                           const uint8_t* __restrict__ B, int64_t brs,
                                           BwScales SA, BwScales SB,
                                           void* __restrict__ Y, bw::TensorView yv,
                                           int64_t M, int64_t N, int64_t K, int64_t n_tiles_n) {
    constexpr int BM = 16, BN = 16, BK = 64;
    const int tx = threadIdx.x;  /* 0..15 -> n (compute), k (coalesced load!) */
    const int ty = threadIdx.y;  /* 0..15 -> m (compute), row (coalesced load!) */
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = (bid / n_tiles_n) * BM;
    const int64_t n0 = (bid % n_tiles_n) * BN;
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

__device__ __forceinline__ uint32_t bw_ld_e4m3x4_safe(const uint8_t* p, int64_t rem) {
    if (rem >= 4) {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return *reinterpret_cast<const uint32_t*>(p);
        }
        return static_cast<uint32_t>(p[0])
             | (static_cast<uint32_t>(p[1]) << 8)
             | (static_cast<uint32_t>(p[2]) << 16)
             | (static_cast<uint32_t>(p[3]) << 24);
    }
    uint32_t v = 0u;
    if (rem >= 1) v |= static_cast<uint32_t>(p[0]);
    if (rem >= 2) v |= static_cast<uint32_t>(p[1]) << 8;
    if (rem >= 3) v |= static_cast<uint32_t>(p[2]) << 16;
    return v;
}

/* Blackwell sm_120 native FP8 Tensor Core MMA FP8A8 kernel: BM=32, BN=32, BK=64 (4 warps, 128 thr).
 * Uses native mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 directly on E4M3 bytes (2x FP8
 * tensor throughput vs f16-conversion m16n8k16, zero cvt overhead) with FP32 block-scale epilogue.
 * Tail K elements past `kl` are zero-padded with 0x00 (+0.0f in E4M3) in BOTH sA and sB. */
__global__ __launch_bounds__(128) void bw_gemm_fp8a8_mma_kernel(
    const uint8_t* __restrict__ A, int64_t ars,
    const uint8_t* __restrict__ B, int64_t brs,
    BwScales SA, BwScales SB,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, int64_t g_step, int64_t n_tiles_n) {
    constexpr int BM = 32, BN = 32, BK = 64;
    constexpr int S_STRIDE = 20;  /* 16 uint32_t (= 64 E4M3 bytes) + 4 pad -> 0 bank conflicts */
    __shared__ uint32_t sA[BM][S_STRIDE];
    __shared__ uint32_t sB[BN][S_STRIDE];

    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t m0  = (bid / n_tiles_n) * BM;
    const int64_t n0  = (bid % n_tiles_n) * BN;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tg   = lane & 3;
    const int wm   = (wid >> 1) * 16;
    const int wn   = (wid & 1) * 16;

    const int64_t g    = (g_step > 0) ? g_step : K;
    const int64_t ngrp = (K + g - 1) / g;

    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        float sub[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

        for (int64_t ks = k0; ks < k1; ks += BK) {
            const int64_t kl = (ks + BK < k1) ? BK : (k1 - ks);
            /* 128 threads load 32 x 16 dwords (= 512 uint32_t = 4 dwords / 16B per thread). */
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid + it * 128;
                const int row = idx >> 4;   /* 0..31 */
                const int dw  = idx & 15;   /* 0..15 -> k = 4*dw */
                const int64_t kk = static_cast<int64_t>(dw) * 4;
                const int64_t rem = kl - kk;
                uint32_t va = 0u, vb = 0u;
                if (rem > 0) {
                    if (m0 + row < M) {
                        va = bw_ld_e4m3x4_safe(A + (m0 + row) * ars + ks + kk, rem);
                    }
                    if (n0 + row < N) {
                        vb = bw_ld_e4m3x4_safe(B + (n0 + row) * brs + ks + kk, rem);
                    }
                }
                sA[row][dw] = va;
                sB[row][dw] = vb;
            }
            __syncthreads();

#pragma unroll
            for (int kk_step = 0; kk_step < 2; ++kk_step) {
                if (kk_step == 1 && kl <= 32) break;
                const int koff = kk_step * 8;
                const uint32_t a0 = sA[wm + grp][koff + tg];
                const uint32_t a1 = sA[wm + grp + 8][koff + tg];
                const uint32_t a2 = sA[wm + grp][koff + tg + 4];
                const uint32_t a3 = sA[wm + grp + 8][koff + tg + 4];
#pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const uint32_t b0 = sB[wn + nh * 8 + grp][koff + tg];
                    const uint32_t b1 = sB[wn + nh * 8 + grp][koff + tg + 4];
                    bw_mma_m16n8k32_e4m3(sub[nh][0], sub[nh][1], sub[nh][2], sub[nh][3],
                                         a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        const int64_t rm0 = m0 + wm + grp;
        const int64_t rm1 = rm0 + 8;
        const float sa0 = (rm0 < M) ? SA.at(rm0, k0) : 0.0f;
        const float sa1 = (rm1 < M) ? SA.at(rm1, k0) : 0.0f;
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int64_t cn0 = n0 + wn + nh * 8 + tg * 2;
            const int64_t cn1 = cn0 + 1;
            const float sb0 = (cn0 < N) ? SB.at(cn0, k0) : 0.0f;
            const float sb1 = (cn1 < N) ? SB.at(cn1, k0) : 0.0f;
            acc[nh][0] += (sub[nh][0] * sa0) * sb0;
            acc[nh][1] += (sub[nh][1] * sa0) * sb1;
            acc[nh][2] += (sub[nh][2] * sa1) * sb0;
            acc[nh][3] += (sub[nh][3] * sa1) * sb1;
        }
    }

    const int64_t rm0 = m0 + wm + grp;
    const int64_t rm1 = rm0 + 8;
    const int64_t ys  = bw::laststride(yv);
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        const int64_t cn0 = n0 + wn + nh * 8 + tg * 2;
        const int64_t cn1 = cn0 + 1;
        if (rm0 < M) {
            const int64_t yb0 = bw::rowoff(yv, rm0, N);
            if (cn0 < N) bw::st_dt(yv.dtype, Y, yb0 + cn0 * ys, acc[nh][0]);
            if (cn1 < N) bw::st_dt(yv.dtype, Y, yb0 + cn1 * ys, acc[nh][1]);
        }
        if (rm1 < M) {
            const int64_t yb1 = bw::rowoff(yv, rm1, N);
            if (cn0 < N) bw::st_dt(yv.dtype, Y, yb1 + cn0 * ys, acc[nh][2]);
            if (cn1 < N) bw::st_dt(yv.dtype, Y, yb1 + cn1 * ys, acc[nh][3]);
        }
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
    const bool coarse_a = (!SA.p || SA.group >= K || (SA.group >= g && (SA.group % g) == 0));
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

/* Blackwell sm_120 Tensor Core IMMA W4A8 kernel: BM=32, BN=32, BK=32 (4 warps, 128 threads).
 * Un-swaps i8_step_pos dwords (1 <-> 2 per 16B chunk) into SMEM, unpacks I4->S8, and runs
 * exact mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32. */
__global__ void bw_gemm_w4a8_i8_mma_kernel(const int8_t* __restrict__ A, int64_t ars,
                                           const uint8_t* __restrict__ B, int64_t b_row_bytes,
                                           BwScales SA, BwScales SB,
                                           void* __restrict__ Y, bw::TensorView yv,
                                           int64_t M, int64_t N, int64_t K, int64_t n_tiles_n) {
    constexpr int BM = 32, BN = 32, BK = 32;
    constexpr int S_STRIDE = 12;  /* 8 uint32_t (= 32 int8_t) + 4 pad -> 0 bank conflicts */
    __shared__ uint32_t sA[BM][S_STRIDE];
    __shared__ uint32_t sB[BN][S_STRIDE];

    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t m0  = (bid / n_tiles_n) * BM;
    const int64_t n0  = (bid % n_tiles_n) * BN;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tg   = lane & 3;
    const int wm   = (wid >> 1) * 16;
    const int wn   = (wid & 1) * 16;

    const int64_t g    = (SB.group > 0) ? SB.group : K;
    const int64_t ngrp = (K + g - 1) / g;

    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        int32_t isub[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };

        for (int64_t ks = k0; ks < k1; ks += BK) {
            /* 128 threads load 32 x 8 dwords (= 256 uint32_t = 2 per thread). */
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int row = idx >> 3;   /* 0..31 */
                const int dw  = idx & 7;    /* 0..7 -> linear dword in [0, 32) */
                /* Invert i8_step_pos: within each 4-dword (16B) chunk, swap dw 1 <-> dw 2! */
                const int src_dw = (dw & 4) | (((dw & 3) == 1) ? 2 : (((dw & 3) == 2) ? 1 : (dw & 3)));
                uint32_t va = 0u, vb = 0u;
                if (m0 + row < M) {
                    const uint8_t* ap = reinterpret_cast<const uint8_t*>(A + (m0 + row) * ars + ks + src_dw * 4);
                    if ((reinterpret_cast<uintptr_t>(ap) & 3u) == 0u) {
                        va = *reinterpret_cast<const uint32_t*>(ap);
                    } else {
                        va = static_cast<uint32_t>(ap[0]) | (static_cast<uint32_t>(ap[1]) << 8)
                           | (static_cast<uint32_t>(ap[2]) << 16) | (static_cast<uint32_t>(ap[3]) << 24);
                    }
                }
                if (n0 + row < N) {
                    const uint8_t* bp = B + (n0 + row) * b_row_bytes + (ks >> 1) + dw * 2;
                    const uint16_t w2 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                    vb = static_cast<uint32_t>(bw_unpack_i4x4(w2));
                }
                sA[row][dw] = va;
                sB[row][dw] = vb;
            }
            __syncthreads();

            const uint32_t a0 = sA[wm + grp][tg];
            const uint32_t a1 = sA[wm + grp + 8][tg];
            const uint32_t a2 = sA[wm + grp][tg + 4];
            const uint32_t a3 = sA[wm + grp + 8][tg + 4];
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const uint32_t b0 = sB[wn + nh * 8 + grp][tg];
                const uint32_t b1 = sB[wn + nh * 8 + grp][tg + 4];
                bw_mma_m16n8k32_s8(isub[nh][0], isub[nh][1], isub[nh][2], isub[nh][3],
                                   a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }

        const int64_t rm0 = m0 + wm + grp;
        const int64_t rm1 = rm0 + 8;
        const float sa0 = (rm0 < M) ? SA.at(rm0, k0) : 0.0f;
        const float sa1 = (rm1 < M) ? SA.at(rm1, k0) : 0.0f;
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int64_t cn0 = n0 + wn + nh * 8 + tg * 2;
            const int64_t cn1 = cn0 + 1;
            const float sb0 = (cn0 < N) ? SB.grp(cn0, gi) : 0.0f;
            const float sb1 = (cn1 < N) ? SB.grp(cn1, gi) : 0.0f;
            acc[nh][0] += (static_cast<float>(isub[nh][0]) * sa0) * sb0;
            acc[nh][1] += (static_cast<float>(isub[nh][1]) * sa0) * sb1;
            acc[nh][2] += (static_cast<float>(isub[nh][2]) * sa1) * sb0;
            acc[nh][3] += (static_cast<float>(isub[nh][3]) * sa1) * sb1;
        }
    }

    const int64_t rm0 = m0 + wm + grp;
    const int64_t rm1 = rm0 + 8;
    const int64_t ys  = bw::laststride(yv);
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        const int64_t cn0 = n0 + wn + nh * 8 + tg * 2;
        const int64_t cn1 = cn0 + 1;
        if (rm0 < M) {
            const int64_t yb0 = bw::rowoff(yv, rm0, N);
            if (cn0 < N) bw::st_dt(yv.dtype, Y, yb0 + cn0 * ys, acc[nh][0]);
            if (cn1 < N) bw::st_dt(yv.dtype, Y, yb0 + cn1 * ys, acc[nh][1]);
        }
        if (rm1 < M) {
            const int64_t yb1 = bw::rowoff(yv, rm1, N);
            if (cn0 < N) bw::st_dt(yv.dtype, Y, yb1 + cn0 * ys, acc[nh][2]);
            if (cn1 < N) bw::st_dt(yv.dtype, Y, yb1 + cn1 * ys, acc[nh][3]);
        }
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
    const bool coarse_a = (!SA.p || SA.group >= K || (SA.group >= g && (SA.group % g) == 0));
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
    if (as_ && !bw::is_float_dt(as_->dtype) && as_->dtype != RAD_E8M0 && as_->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;
    if (bs_ && !bw::is_float_dt(bs_->dtype) && bs_->dtype != RAD_E8M0 && bs_->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;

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
    const int64_t sg = (SB.group > 0) ? SB.group : K;
    const int64_t ag = (SA.p && SA.group > 0) ? SA.group : K;
    const bool coarse_a = (!SA.p || ag >= K || (ag >= sg && (ag % sg) == 0));
    const bool fine_a_div = (SA.p && ag > 0 && ag < sg && (sg % ag) == 0);
    const int64_t g_step = coarse_a ? sg : (fine_a_div ? ag : 0);
    if (M >= 8 && acs == 1 && bcs == 1 && g_step >= 16 && (g_step % 16) == 0) {
        const int64_t ntm = (M + 31) / 32;
        const int64_t ntn = (N + 31) / 32;
        if (!bw::grid_fits_1d(ntm * ntn)) return RAD_E_SHAPE;
        bw_gemm_fp8a8_mma_kernel<<<static_cast<unsigned>(ntm * ntn), 128, 0, cs>>>(
            static_cast<const uint8_t*>(A->data), ars,
            static_cast<const uint8_t*>(B->data), brs,
            SA, SB, Y->data, bw::make_view(Y), M, N, K, g_step, ntn);
    } else if (M > 4 && acs == 1 && bcs == 1 && coarse_a) {
        const int64_t ntm = (M + 15) / 16;
        const int64_t ntn = (N + 15) / 16;
        if (!bw::grid_fits_1d(ntm * ntn)) return RAD_E_SHAPE;
        dim3 block(16, 16);
        bw_gemm_fp8a8_tiled_kernel<<<static_cast<unsigned>(ntm * ntn), block, 0, cs>>>(
            static_cast<const uint8_t*>(A->data), ars,
            static_cast<const uint8_t*>(B->data), brs,
            SA, SB, Y->data, bw::make_view(Y), M, N, K, ntn);
    } else {
        constexpr int kThreads = 256;
        const int64_t warps = M * N;
        const int64_t g1d = (warps * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gemm_fp8a8_warp_kernel<<<static_cast<unsigned>(g1d), kThreads, 0, cs>>>(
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
    if (as_ && !bw::is_float_dt(as_->dtype) && as_->dtype != RAD_E8M0 && as_->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;
    if (bs_ && !bw::is_float_dt(bs_->dtype) && bs_->dtype != RAD_E8M0 && bs_->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;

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
    const int64_t sg = (SB.group > 0) ? SB.group : K;
    const bool coarse_a = (!SA.p || SA.group >= K || (SA.group >= sg && (SA.group % sg) == 0));
    if (A->dtype == RAD_I8 && M >= 8 && coarse_a && (sg % 32) == 0 && (K % 32) == 0) {
        const int64_t ntm = (M + 31) / 32;
        const int64_t ntn = (N + 31) / 32;
        if (!bw::grid_fits_1d(ntm * ntn)) return RAD_E_SHAPE;
        bw_gemm_w4a8_i8_mma_kernel<<<static_cast<unsigned>(ntm * ntn), 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), ars,
            static_cast<const uint8_t*>(B->data), b_row_bytes,
            SA, SB, Y->data, bw::make_view(Y), M, N, K, ntn);
    } else if (A->dtype == RAD_I8) {
        constexpr int kThreads = 256;
        const int64_t warps = M * N;
        const int64_t g1d = (warps * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gemm_w4a8_i8_dp4a_kernel<<<static_cast<unsigned>(g1d), kThreads, 0, cs>>>(
            static_cast<const int8_t*>(A->data), ars,
            static_cast<const uint8_t*>(B->data), b_row_bytes,
            SA, SB, Y->data, bw::make_view(Y), M, N, K);
    } else {
        constexpr int kThreads = 256;
        const int64_t warps = M * N;
        const int64_t g1d = (warps * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gemm_w4a8_generic_kernel<<<static_cast<unsigned>(g1d), kThreads, 0, cs>>>(
            A->data, A->dtype, ars, acs,
            static_cast<const uint8_t*>(B->data), b_row_bytes,
            SA, SB, Y->data, bw::make_view(Y), M, N, K);
    }
    return bw::check_cuda(cudaGetLastError());
}
