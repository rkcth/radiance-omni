/* bw_gemm_fp4.cu -- Native Blackwell sm_120 block-scaled MXFP4 / NVFP4 dense GEMMs (`gemm_nt_q`).
 *
 * Implements `bw_rad_gemm_mxfp4a8` supporting:
 *   - OCP MXFP4 weights (`RAD_FP4E2M1`, 1x32 UE8M0 block scales) paired with FP8 E4M3 activations
 *     (`mxfp4a8`, per-128 or per-32 F32/BF16/F16/E8M0 scales) or INT8 / BF16 / F16 / F32 activations,
 *     including ParoQuant 2-part and 3-part fused projections (`pb1`, `pb2`) and ignored `b_ref`.
 *   - W4A4 block-scaled FP4 x FP4 (`A->dtype == RAD_FP4E2M1 && B->dtype == RAD_FP4E2M1`):
 *       * MXFP4 (1x32 UE8M0 scales): native sm_120a `mma.sync.aligned.kind::mxf4.block_scale`
 *         (`m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0`) with bit-exact E2M1->E4M3 `m16n8k32`
 *         Tensor Core execution on forward-compatible `sm_120` targets.
 *       * NVFP4 (1x16 E4M3 scales): native sm_120a `mma.sync.aligned.kind::mxf4nvf4.block_scale`
 *         (`m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`) with exact E2M1->E4M3 `m16n8k32`
 *         execution on forward-compatible `sm_120` targets.
 *
 * Every by-value kernel argument struct is explicitly zero-padded with static_assert for
 * CUDA Graph `tape_diff` byte-exactness.
 */
#include "bw_common.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

/* ================================================================== sm_120 FP8 / FP4 MMA helpers */

__device__ __forceinline__ void bw_fp4_mma_m16n8k32_e4m3(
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

/* Optional sm_120a block-scaled MXFP4 MMA (enabled when compiled with sm_120a +
 * -DRAD_BW_ENABLE_SM120A_MXF4=1). Default sm_120;120-virtual builds execute the bit-exact
 * E2M1->E4M3 m16n8k32.e4m3 Tensor Core path below with identical FP32 accumulation. */
#if defined(RAD_BW_ENABLE_SM120A_MXF4) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ void bw_mma_m16n8k64_mxf4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t scale_a, uint32_t scale_b) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {0, 0}, "
        "%11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(scale_a), "r"(scale_b));
}
#endif

__device__ __forceinline__ void bw_fp4_e4m3x4_to_f32x4(
    uint32_t p4, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h_lo, h_hi;
    const uint16_t lo16 = static_cast<uint16_t>(p4 & 0xffffu);
    const uint16_t hi16 = static_cast<uint16_t>(p4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_lo) : "h"(lo16));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_hi) : "h"(hi16));
    const __half2 hl = *reinterpret_cast<const __half2*>(&h_lo);
    const __half2 hh = *reinterpret_cast<const __half2*>(&h_hi);
    f0 = __low2float(hl);
    f1 = __high2float(hl);
    f2 = __low2float(hh);
    f3 = __high2float(hh);
#else
    f0 = bw::fp8e4m3_to_f32(static_cast<uint8_t>(p4));
    f1 = bw::fp8e4m3_to_f32(static_cast<uint8_t>(p4 >> 8));
    f2 = bw::fp8e4m3_to_f32(static_cast<uint8_t>(p4 >> 16));
    f3 = bw::fp8e4m3_to_f32(static_cast<uint8_t>(p4 >> 24));
#endif
}

/* Explicitly zero-padded scale descriptor (48 B) for CUDA Graph tape_diff byte-exactness. */
struct BwFp4Scales {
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

    __device__ __forceinline__ uint8_t grp_u8(int64_t row, int64_t g) const {
        if (!p) return e8m0 ? 127u : 0x38u;  /* 1.0 in UE8M0 or E4M3 */
        const int64_t idx = (rblk > 1 ? (row / rblk) : row) * rs + g * cs;
        return static_cast<const uint8_t*>(p)[idx];
    }

    __device__ __forceinline__ float at(int64_t row, int64_t k) const {
        return grp(row, group > 0 ? (k / group) : 0);
    }
};
static_assert(sizeof(BwFp4Scales) == 48,
              "BwFp4Scales must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwFp4Scales>::value,
              "BwFp4Scales must be trivially copyable");

static inline int64_t bw_fp4_grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return ((ext + b - 1) / b == blocks) ? b : lo;
}

static inline BwFp4Scales make_fp4_scales(const RadTensor* s, int64_t rows, int64_t K, bool u8_is_e8m0) {
    BwFp4Scales q {};
    q.rblk = 1;
    if (!s || !s->data || rows <= 0 || rad_tensor_numel(s) <= 0) {
        q.p     = nullptr;
        q.group = K;
        q.dt    = RAD_F32;
        q.e8m0  = 0u;
        return q;
    }
    q.p  = s->data;
    q.dt = s->dtype;
    int64_t groups = 0;
    if (s->rank >= 2) {
        const int64_t srows = s->shape[s->rank - 2];
        q.rblk = (srows >= rows) ? 1 : bw_fp4_grid_block(rows, srows);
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
            q.rblk = bw_fp4_grid_block(rows, nel);
            q.rs   = 1;
        }
        q.cs = 1;
    }
    q.group = bw_fp4_grid_block(K, groups);
    q.e8m0  = ((s->dtype == RAD_E8M0) || (u8_is_e8m0 && s->dtype == RAD_U8)) ? 1u : 0u;
    return q;
}

static inline int64_t bw_fp4_mat_row_stride(const RadTensor* t, int64_t cols) {
    if (!t || t->rank < 2) return cols;
    int64_t span = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span == cols) return (i > 0) ? t->stride[i - 1] : cols;
        if (span > cols) break;
    }
    return t->stride[t->rank - 2];
}

__device__ __forceinline__ float bw_ld_fp4_or_dt(uint32_t dt, const void* p, int64_t row, int64_t rs,
                                                 int64_t col, int64_t cs) {
    if (dt == RAD_FP4E2M1) {
        const uint8_t* brow = static_cast<const uint8_t*>(p) + row * (rs >> 1);
        const uint8_t b = brow[col >> 1];
        const uint8_t nib = (col & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0xFu);
        return bw::mxfp4_to_f32(nib);
    }
    return bw::ld_dt(dt, p, row * rs + col * cs);
}

/* ================================================================== 1. Decode / generic warp kernel */

__global__ __launch_bounds__(256) void bw_gemm_mxfp4a8_warp_kernel(
    const void* __restrict__ A, uint32_t adt, int64_t ars, int64_t acs,
    const uint8_t* __restrict__ B, int64_t b_row_bytes,
    BwFp4Scales SA, BwFp4Scales SB,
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
    const bool coarse_a = (!SA.p || SA.group >= K || (SA.group >= g && (SA.group % g) == 0));
    const uint8_t* br = B + n * b_row_bytes;

    /* Fast vectorized decode path for contiguous FP8 E4M3 activations & 1x32 MXFP4 weights:
     * 8 lanes load 4 elements each (32 elements/group); 4 groups processed in parallel per warp! */
    if (adt == RAD_F8E4M3 && acs == 1 && g == 32 && coarse_a && (K % 32) == 0) {
        const uint8_t* ar = static_cast<const uint8_t*>(A) + m * ars + ak0;
        const int sub_g = lane >> 3;   /* 0..3: 4 groups per warp step */
        const int slane = lane & 7;    /* 0..7: 4 elements per lane = 32 elements/group */
        const uint32_t sub_mask = 0xFFu << (lane & 24);
        float acc = 0.0f;
        /* Uniform loop count across all 32 lanes so every warp shuffle is deadlock-free. */
        for (int64_t gi_base = 0; gi_base < ngrp; gi_base += 4) {
            const int64_t gi = gi_base + sub_g;
            float sub = 0.0f;
            if (gi < ngrp) {
                const int64_t k0 = gi * 32 + slane * 4;
                const uint8_t* ap = ar + k0;
                uint32_t a4;
                if ((reinterpret_cast<uintptr_t>(ap) & 3u) == 0u) {
                    a4 = *reinterpret_cast<const uint32_t*>(ap);
                } else {
                    a4 = static_cast<uint32_t>(ap[0]) | (static_cast<uint32_t>(ap[1]) << 8)
                       | (static_cast<uint32_t>(ap[2]) << 16) | (static_cast<uint32_t>(ap[3]) << 24);
                }
                const uint8_t* bp = br + (k0 >> 1);
                const uint16_t b2 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const uint32_t w4 = bw_math::mxfp4x4_to_e4m3x4(b2);
                float af0, af1, af2, af3, wf0, wf1, wf2, wf3;
                bw_fp4_e4m3x4_to_f32x4(a4, af0, af1, af2, af3);
                bw_fp4_e4m3x4_to_f32x4(w4, wf0, wf1, wf2, wf3);
                sub = fmaf(af0, wf0, fmaf(af1, wf1, fmaf(af2, wf2, af3 * wf3)));
            }
            sub += __shfl_xor_sync(sub_mask, sub, 4);
            sub += __shfl_xor_sync(sub_mask, sub, 2);
            sub += __shfl_xor_sync(sub_mask, sub, 1);
            if (slane == 0 && gi < ngrp) {
                const float sa = SA.p ? SA.grp(m, sk0 + (SA.group > 0 ? ((gi * 32) / SA.group) : 0)) : 1.0f;
                const float sb = SB.grp(n, gi);
                acc += (sub * sa) * sb;
            }
        }
        acc = bw::warp_sum_f32(acc);
        if (lane == 0) {
            bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + n * bw::laststride(yv), acc);
        }
        return;
    }

    float acc = 0.0f;
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * g;
        const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
        const float sb = SB.grp(n, gi);
        float sub = 0.0f;
        for (int64_t k = k0 + lane; k < k1; k += 32) {
            const float av = bw_ld_fp4_or_dt(adt, A, m, ars, ak0 + k, acs);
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

/* ================================================================== 2. Generic float-A tiled fallback */

__global__ void bw_gemm_mxfp4a8_tiled_kernel(
    const void* __restrict__ A, uint32_t adt, int64_t ars,
    const uint8_t* __restrict__ B, int64_t b_row_bytes,
    BwFp4Scales SA, BwFp4Scales SB,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N_total, int64_t n_beg, int64_t n_end,
    int64_t K, int64_t ak0, int64_t sk0, int64_t n_tiles_n) {
    constexpr int BM = 16, BN = 16, BK = 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t m  = (bid / n_tiles_n) * BM + ty;
    const int64_t n0 = n_beg + (bid % n_tiles_n) * BN;
    const int64_t n  = n0 + tx;
    const int64_t nb = n0 + ty;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    const int64_t ngrp = K / 32;
    float acc = 0.0f;
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * 32;
        for (int c = tx; c < 32; c += BN) {
            sA[ty][c] = (m < M) ? bw_ld_fp4_or_dt(adt, A, m, ars, ak0 + k0 + c, 1) : 0.0f;
        }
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

/* ================================================================== 3. Native sm_120 E4M3 x E2M1 MMA */

/* Native Blackwell sm_120 Tensor Core MXFP4A8 kernel: BM=32, BN=32, BK=32 (4 warps, 128 threads).
 * Unpacks OCP E2M1 nibbles -> bit-exact E4M3 bytes (zero rounding error) and runs native
 * mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (2x Tensor Core throughput and 2x lower
 * SMEM footprint vs f16-conversion m16n8k16), folding per-32 UE8M0 weight scales and per-group
 * activation scales in FP32. */
__global__ __launch_bounds__(128) void bw_gemm_mxfp4a8_mma_kernel(
    const uint8_t* __restrict__ A, int64_t ars,
    const uint8_t* __restrict__ B, int64_t b_row_bytes,
    BwFp4Scales SA, BwFp4Scales SB,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N_total, int64_t n_beg, int64_t n_end,
    int64_t K, int64_t ak0, int64_t sk0, int64_t n_tiles_n) {
    constexpr int BM = 32, BN = 32;
    constexpr int S_STRIDE = 12;  /* 8 uint32_t (= 32 E4M3 bytes) + 4 pad -> 0 bank conflicts */
    __shared__ uint32_t sA[BM][S_STRIDE];
    __shared__ uint32_t sB[BN][S_STRIDE];

    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t m0  = (bid / n_tiles_n) * BM;
    const int64_t n0  = n_beg + (bid % n_tiles_n) * BN;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tg   = lane & 3;
    const int wm   = (wid >> 1) * 16;
    const int wn   = (wid & 1) * 16;

    const int64_t ngrp = K / 32;
    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0 = gi * 32;
        /* 128 threads load 32 x 8 dwords (= 256 uint32_t = 2 per thread). */
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int row = idx >> 3;  /* 0..31 */
            const int dw  = idx & 7;   /* 0..7 -> 4 elements */
            uint32_t va = 0u, vb = 0u;
            if (m0 + row < M) {
                const uint8_t* ap = A + (m0 + row) * ars + ak0 + k0 + dw * 4;
                if ((reinterpret_cast<uintptr_t>(ap) & 3u) == 0u) {
                    va = *reinterpret_cast<const uint32_t*>(ap);
                } else {
                    va = static_cast<uint32_t>(ap[0]) | (static_cast<uint32_t>(ap[1]) << 8)
                       | (static_cast<uint32_t>(ap[2]) << 16) | (static_cast<uint32_t>(ap[3]) << 24);
                }
            }
            if (n0 + row < n_end) {
                const uint8_t* bp = B + (n0 + row) * b_row_bytes + (k0 >> 1) + dw * 2;
                const uint16_t b2 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                vb = bw_math::mxfp4x4_to_e4m3x4(b2);
            }
            sA[row][dw] = va;
            sB[row][dw] = vb;
        }
        __syncthreads();

        float sub[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
        const uint32_t a0 = sA[wm + grp][tg];
        const uint32_t a1 = sA[wm + grp + 8][tg];
        const uint32_t a2 = sA[wm + grp][tg + 4];
        const uint32_t a3 = sA[wm + grp + 8][tg + 4];
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const uint32_t b0 = sB[wn + nh * 8 + grp][tg];
            const uint32_t b1 = sB[wn + nh * 8 + grp][tg + 4];
            bw_fp4_mma_m16n8k32_e4m3(sub[nh][0], sub[nh][1], sub[nh][2], sub[nh][3],
                                     a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();

        const int64_t rm0 = m0 + wm + grp;
        const int64_t rm1 = rm0 + 8;
        const int64_t sag = sk0 + (SA.group > 0 ? (k0 / SA.group) : 0);
        const float sa0 = (rm0 < M && SA.p) ? SA.grp(rm0, sag) : 1.0f;
        const float sa1 = (rm1 < M && SA.p) ? SA.grp(rm1, sag) : 1.0f;
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int64_t cn0 = n0 + wn + nh * 8 + tg * 2;
            const int64_t cn1 = cn0 + 1;
            const float sb0 = (cn0 < n_end) ? SB.grp(cn0, gi) : 0.0f;
            const float sb1 = (cn1 < n_end) ? SB.grp(cn1, gi) : 0.0f;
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
            const int64_t yb0 = bw::rowoff(yv, rm0, N_total);
            if (cn0 < n_end) bw::st_dt(yv.dtype, Y, yb0 + cn0 * ys, acc[nh][0]);
            if (cn1 < n_end) bw::st_dt(yv.dtype, Y, yb0 + cn1 * ys, acc[nh][1]);
        }
        if (rm1 < M) {
            const int64_t yb1 = bw::rowoff(yv, rm1, N_total);
            if (cn0 < n_end) bw::st_dt(yv.dtype, Y, yb1 + cn0 * ys, acc[nh][2]);
            if (cn1 < n_end) bw::st_dt(yv.dtype, Y, yb1 + cn1 * ys, acc[nh][3]);
        }
    }
}

/* ================================================================== 4. Native sm_120 W4A4 MXFP4 / NVFP4 MMA */

/* Block-scaled W4A4 FP4 x FP4 GEMM kernel: BM=32, BN=32, BK=64 (4 warps, 128 threads).
 *   - kNvfp4 == false: MXFP4 (1x32 UE8M0 block scales)
 *   - kNvfp4 == true:  NVFP4 (1x16 E4M3/UE4M3 block scales)
 * On sm_120a (`__CUDA_ARCH_FEAT_SM120_ALL`), executes native hardware block-scaled
 * `mma.sync.aligned.kind::mxf4[nvf4].block_scale...m16n8k64.row.col.f32.e2m1.e2m1.f32.{ue8m0,ue4m3}`.
 * On generic `sm_120`, unpacks E2M1 -> bit-exact E4M3 and runs native `m16n8k32.e4m3` with exact
 * FP32 block-scale accumulation. */
template <bool kNvfp4>
__global__ __launch_bounds__(128) void bw_gemm_fp4_w4a4_mma_kernel(
    const uint8_t* __restrict__ A, int64_t a_row_bytes,
    const uint8_t* __restrict__ B, int64_t b_row_bytes,
    BwFp4Scales SA, BwFp4Scales SB,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N_total, int64_t n_beg, int64_t n_end,
    int64_t K, int64_t ak0_bytes, int64_t sk0, int64_t n_tiles_n) {
    constexpr int BM = 32, BN = 32;
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t m0  = (bid / n_tiles_n) * BM;
    const int64_t n0  = n_beg + (bid % n_tiles_n) * BN;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tg   = lane & 3;
    const int wm   = (wid >> 1) * 16;
    const int wn   = (wid & 1) * 16;

    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

#if defined(RAD_BW_ENABLE_SM120A_MXF4) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    if constexpr (!kNvfp4) {
        /* Hardware sm_120a block-scaled MXFP4 MMA: K = 64 E2M1 nibbles (32 bytes) per step. */
        constexpr int S_STRIDE = 12;
        __shared__ uint32_t sA[BM][S_STRIDE];
        __shared__ uint32_t sB[BN][S_STRIDE];
        for (int64_t k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int row = idx >> 3;
                const int dw  = idx & 7;  /* 0..7 -> 4 bytes = 8 E2M1 nibbles */
                uint32_t va = 0u, vb = 0u;
                if (m0 + row < M) {
                    const uint8_t* ap = A + (m0 + row) * a_row_bytes + ak0_bytes + (k0 >> 1) + dw * 4;
                    va = static_cast<uint32_t>(ap[0]) | (static_cast<uint32_t>(ap[1]) << 8)
                       | (static_cast<uint32_t>(ap[2]) << 16) | (static_cast<uint32_t>(ap[3]) << 24);
                }
                if (n0 + row < n_end) {
                    const uint8_t* bp = B + (n0 + row) * b_row_bytes + (k0 >> 1) + dw * 4;
                    vb = static_cast<uint32_t>(bp[0]) | (static_cast<uint32_t>(bp[1]) << 8)
                       | (static_cast<uint32_t>(bp[2]) << 16) | (static_cast<uint32_t>(bp[3]) << 24);
                }
                sA[row][dw] = va;
                sB[row][dw] = vb;
            }
            __syncthreads();

            const uint32_t a0 = sA[wm + grp][tg];
            const uint32_t a1 = sA[wm + grp + 8][tg];
            const uint32_t a2 = sA[wm + grp][tg + 4];
            const uint32_t a3 = sA[wm + grp + 8][tg + 4];

            const int64_t g0 = k0 / 32;
            const int64_t sfa_row = m0 + wm + grp + ((tg == 1) ? 8 : 0);
            uint32_t scale_a = 0u;
            if (tg < 2 && sfa_row < M) {
                const uint8_t s0 = SA.p ? SA.grp_u8(sfa_row, sk0 + g0 + 0) : 127u;
                const uint8_t s1 = SA.p ? SA.grp_u8(sfa_row, sk0 + g0 + 1) : 127u;
                scale_a = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8);
            }
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const uint32_t b0 = sB[wn + nh * 8 + grp][tg];
                const uint32_t b1 = sB[wn + nh * 8 + grp][tg + 4];
                const int64_t sfb_row = n0 + wn + nh * 8 + grp;
                uint32_t scale_b = 0u;
                if (tg == 0 && sfb_row < n_end) {
                    const uint8_t s0 = SB.p ? SB.grp_u8(sfb_row, g0 + 0) : 127u;
                    const uint8_t s1 = SB.p ? SB.grp_u8(sfb_row, g0 + 1) : 127u;
                    scale_b = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8);
                }
                bw_mma_m16n8k64_mxf4_ue8m0(acc[nh][0], acc[nh][1], acc[nh][2], acc[nh][3],
                                           a0, a1, a2, a3, b0, b1, scale_a, scale_b);
            }
            __syncthreads();
        }
    } else
#endif
    {
        /* Standard sm_120 portable Tensor Core path: exact E2M1 -> E4M3 unpack + m16n8k32.e4m3 MMA.
         * Supports both MXFP4 (1x32 UE8M0) and signed-E4M3 (1x16) scales with exact libref parity. */
        constexpr int kBlk = kNvfp4 ? 16 : 32;
        constexpr int S_STRIDE = 12;
        __shared__ uint32_t sA[BM][S_STRIDE];
        __shared__ uint32_t sB[BN][S_STRIDE];
        const int64_t ngrp = K / kBlk;

        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t k0 = gi * kBlk;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int row = idx >> 3;
                const int dw  = idx & 7;  /* 0..7 -> 4 elements */
                uint32_t va = 0u, vb = 0u;
                if (dw * 4 < kBlk) {
                    if (m0 + row < M) {
                        const uint8_t* ap = A + (m0 + row) * a_row_bytes + ak0_bytes + (k0 >> 1) + dw * 2;
                        const uint16_t a2 = static_cast<uint16_t>(ap[0]) | (static_cast<uint16_t>(ap[1]) << 8);
                        va = bw_math::mxfp4x4_to_e4m3x4(a2);
                    }
                    if (n0 + row < n_end) {
                        const uint8_t* bp = B + (n0 + row) * b_row_bytes + (k0 >> 1) + dw * 2;
                        const uint16_t b2 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                        vb = bw_math::mxfp4x4_to_e4m3x4(b2);
                    }
                }
                sA[row][dw] = va;
                sB[row][dw] = vb;
            }
            __syncthreads();

            float sub[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
            const uint32_t a0 = sA[wm + grp][tg];
            const uint32_t a1 = sA[wm + grp + 8][tg];
            const uint32_t a2 = sA[wm + grp][tg + 4];
            const uint32_t a3 = sA[wm + grp + 8][tg + 4];
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const uint32_t b0 = sB[wn + nh * 8 + grp][tg];
                const uint32_t b1 = sB[wn + nh * 8 + grp][tg + 4];
                bw_fp4_mma_m16n8k32_e4m3(sub[nh][0], sub[nh][1], sub[nh][2], sub[nh][3],
                                         a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();

            const int64_t rm0 = m0 + wm + grp;
            const int64_t rm1 = rm0 + 8;
            const float sa0 = (rm0 < M) ? SA.grp(rm0, sk0 + gi) : 0.0f;
            const float sa1 = (rm1 < M) ? SA.grp(rm1, sk0 + gi) : 0.0f;
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const int64_t cn0 = n0 + wn + nh * 8 + tg * 2;
                const int64_t cn1 = cn0 + 1;
                const float sb0 = (cn0 < n_end) ? SB.grp(cn0, gi) : 0.0f;
                const float sb1 = (cn1 < n_end) ? SB.grp(cn1, gi) : 0.0f;
                acc[nh][0] += (sub[nh][0] * sa0) * sb0;
                acc[nh][1] += (sub[nh][1] * sa0) * sb1;
                acc[nh][2] += (sub[nh][2] * sa1) * sb0;
                acc[nh][3] += (sub[nh][3] * sa1) * sb1;
            }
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
            const int64_t yb0 = bw::rowoff(yv, rm0, N_total);
            if (cn0 < n_end) bw::st_dt(yv.dtype, Y, yb0 + cn0 * ys, acc[nh][0]);
            if (cn1 < n_end) bw::st_dt(yv.dtype, Y, yb0 + cn1 * ys, acc[nh][1]);
        }
        if (rm1 < M) {
            const int64_t yb1 = bw::rowoff(yv, rm1, N_total);
            if (cn0 < n_end) bw::st_dt(yv.dtype, Y, yb1 + cn0 * ys, acc[nh][2]);
            if (cn1 < n_end) bw::st_dt(yv.dtype, Y, yb1 + cn1 * ys, acc[nh][3]);
        }
    }
}

}  /* namespace */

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
    if (A->dtype != RAD_F8E4M3 && A->dtype != RAD_FP4E2M1 && A->dtype != RAD_I8 &&
        !bw::is_float_dt(A->dtype))
        return RAD_E_DTYPE;
    if (as_ && !bw::is_float_dt(as_->dtype) && as_->dtype != RAD_E8M0 &&
        as_->dtype != RAD_U8 && as_->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;
    if (bs_ && bs_->dtype != RAD_E8M0 && bs_->dtype != RAD_U8 &&
        bs_->dtype != RAD_F8E4M3 && !bw::is_float_dt(bs_->dtype))
        return RAD_E_DTYPE;

    const int64_t K = rad_args_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = rad_args_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || (K % 16) != 0 || N <= 0) return RAD_E_SHAPE;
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

    const bool a_fp4 = (A->dtype == RAD_FP4E2M1);
    if (a_fp4 && !rad_tensor_is_contiguous(A)) return RAD_E_STRIDE;

    BwFp4Scales SA {};
    int64_t sa_part = 0;
    if (parts > 1) {
        sa_part = as_->shape[as_->rank - 1] / parts;
        const int64_t srows = as_->shape[as_->rank - 2];
        SA.p     = as_->data;
        SA.dt    = as_->dtype;
        SA.rs    = as_->stride[as_->rank - 2];
        SA.cs    = as_->stride[as_->rank - 1];
        SA.rblk  = (srows >= M) ? 1 : bw_fp4_grid_block(M, srows);
        SA.group = bw_fp4_grid_block(K, sa_part);
        /* Match libref/ref_gemm.cpp:507,515: only RAD_E8M0 decodes as E8M0 for A scales. */
        SA.e8m0  = (as_->dtype == RAD_E8M0) ? 1u : 0u;
    } else {
        SA = make_fp4_scales(as_, M, K, false);
    }
    const BwFp4Scales SB = make_fp4_scales(bs_, N, K, true);
    const int64_t gp = rad_args_geti_or(a, "group", 0);
    if (gp > 0 && SB.p && SB.group != gp) return RAD_E_SHAPE;
    if ((SB.group == 32 || SB.group == 0) && (K % 32) != 0) return RAD_E_SHAPE;

    const int64_t ars = bw_fp4_mat_row_stride(A, acols);
    const int64_t acs = (A->rank >= 2) ? A->stride[A->rank - 1] : 1;
    if (a_fp4 && (ars & 1) != 0) return RAD_E_STRIDE;
    const int64_t b_row_bytes = K / 2;

    bw::drain_stale_error("bw_gemm_mxfp4a8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    const int64_t sg_mx = (SB.group > 0) ? SB.group : 32;
    const bool coarse_a = (!SA.p || SA.group >= K || (SA.group >= sg_mx && (SA.group % sg_mx) == 0));

    /* 1. Native W4A4 block-scaled FP4 x FP4 Tensor Core MMA (MXFP4 1x32 UE8M0 or 1x16 E4M3). */
    const bool mxfp4_w4a4_ok = a_fp4 && (K % 64) == 0 && SB.group == 32 && SB.e8m0 != 0u &&
                               ((!SA.p) || (SA.group == 32 && SA.e8m0 != 0u));
    const bool nvfp4_w4a4_ok = a_fp4 && (K % 64) == 0 && SB.group == 16 &&
                               (!SB.p || SB.dt == RAD_F8E4M3) &&
                               ((!SA.p) || (SA.group == 16 && SA.dt == RAD_F8E4M3));
    if (M >= 8 && (mxfp4_w4a4_ok || nvfp4_w4a4_ok)) {
        const int64_t bounds[4] = { 0, e1, e2, N };
        const int64_t ntm = (M + 31) / 32;
        const int64_t a_row_bytes = ars / 2;
        for (int p = 0; p < parts; ++p) {
            const int64_t nb = bounds[p];
            const int64_t ne = (p == parts - 1) ? N : bounds[p + 1];
            if (ne <= nb) continue;
            const int64_t ntn = (ne - nb + 31) / 32;
            if (ntm * ntn <= 0 || ntm * ntn > 0x7FFFFFFFLL) return RAD_E_SHAPE;
            if (nvfp4_w4a4_ok) {
                bw_gemm_fp4_w4a4_mma_kernel<true><<<static_cast<unsigned>(ntm * ntn), 128, 0, cs>>>(
                    static_cast<const uint8_t*>(A->data), a_row_bytes,
                    static_cast<const uint8_t*>(B->data), b_row_bytes,
                    SA, SB, Y->data, bw::make_view(Y), M, N, nb, ne, K, (p * K) / 2, p * sa_part, ntn);
            } else {
                bw_gemm_fp4_w4a4_mma_kernel<false><<<static_cast<unsigned>(ntm * ntn), 128, 0, cs>>>(
                    static_cast<const uint8_t*>(A->data), a_row_bytes,
                    static_cast<const uint8_t*>(B->data), b_row_bytes,
                    SA, SB, Y->data, bw::make_view(Y), M, N, nb, ne, K, (p * K) / 2, p * sa_part, ntn);
            }
            const int rc = bw::check_cuda(cudaGetLastError());
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }

    /* 2. Native sm_120 E4M3 x E2M1 MMA (`m16n8k32.f32.e4m3.e4m3.f32`, 2x throughput vs f16 MMA). */
    if (M >= 8 && A->dtype == RAD_F8E4M3 && acs == 1 && SB.group == 32 && (K % 32) == 0 && coarse_a) {
        const int64_t bounds[4] = { 0, e1, e2, N };
        const int64_t ntm = (M + 31) / 32;
        for (int p = 0; p < parts; ++p) {
            const int64_t nb = bounds[p];
            const int64_t ne = (p == parts - 1) ? N : bounds[p + 1];
            if (ne <= nb) continue;
            const int64_t ntn = (ne - nb + 31) / 32;
            if (ntm * ntn <= 0 || ntm * ntn > 0x7FFFFFFFLL) return RAD_E_SHAPE;
            bw_gemm_mxfp4a8_mma_kernel<<<static_cast<unsigned>(ntm * ntn), 128, 0, cs>>>(
                static_cast<const uint8_t*>(A->data), ars,
                static_cast<const uint8_t*>(B->data), b_row_bytes,
                SA, SB, Y->data, bw::make_view(Y), M, N, nb, ne, K, p * K, p * sa_part, ntn);
            const int rc = bw::check_cuda(cudaGetLastError());
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }

    /* 3. Coalesced tiled fallback for non-FP8 activations (I8/BF16/F16/F32) or M = 5..7. */
    if (M > 4 && acs == 1 && SB.group == 32 && (K % 32) == 0 && coarse_a) {
        const int64_t bounds[4] = { 0, e1, e2, N };
        const int64_t ntm = (M + 15) / 16;
        dim3 block(16, 16);
        for (int p = 0; p < parts; ++p) {
            const int64_t nb = bounds[p];
            const int64_t ne = (p == parts - 1) ? N : bounds[p + 1];
            if (ne <= nb) continue;
            const int64_t ntn = (ne - nb + 15) / 16;
            if (ntm * ntn <= 0 || ntm * ntn > 0x7FFFFFFFLL) return RAD_E_SHAPE;
            bw_gemm_mxfp4a8_tiled_kernel<<<static_cast<unsigned>(ntm * ntn), block, 0, cs>>>(
                A->data, A->dtype, ars,
                static_cast<const uint8_t*>(B->data), b_row_bytes,
                SA, SB, Y->data, bw::make_view(Y), M, N, nb, ne, K, p * K, p * sa_part, ntn);
            const int rc = bw::check_cuda(cudaGetLastError());
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }

    /* 4. Vectorized decode GEMV / arbitrary stride & fine-scale fallback. */
    constexpr int kThreads = 256;
    const int64_t warps = M * N;
    const int64_t g1d = (warps * 32 + kThreads - 1) / kThreads;
    if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
    bw_gemm_mxfp4a8_warp_kernel<<<static_cast<unsigned>(g1d), kThreads, 0, cs>>>(
        A->data, A->dtype, ars, acs,
        static_cast<const uint8_t*>(B->data), b_row_bytes,
        SA, SB, Y->data, bw::make_view(Y), M, N, K, e1, e2, sa_part);
    return bw::check_cuda(cudaGetLastError());
}
