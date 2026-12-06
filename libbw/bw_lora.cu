/* bw_lora.cu -- Blackwell sm_120 runtime multi-LoRA kernels (`lora_shrink`, `lora_expand`,
 * `lora_expand_mm`) with SM120 Tensor-Core MMA, rank-aware shared-memory tiling, multi-adapter
 * batch routing, and zero-padded CUDA-Graph-safe argument structs.
 *
 * Mathematical contract (matching libref/ref_lora.cpp & docs/OPS.md):
 *   - lora_shrink:    t[m, j] = sum_k x(m, k) * lora_a[s, j, k]           (s = slot[m] in [0, S))
 *   - lora_expand:    y[m, n] = y[m, n] + scale[s, n] * sum_j t[m, j] * lora_b[s, n, j]
 *   - lora_expand_mm: y[m, n] = y[m, n] + scale[s, n] * sum_j bf16(t[m, j]) * lora_b[s, n, j]
 *   - Base rows (slot[m] < 0 || slot[m] >= S) are strictly untouched: shrink writes no `t` row,
 *     and expand neither reads nor writes `y` (preserving -0.0 bit-for-bit).
 *   - Grid depends only on (M, K/N, R, S); active adapters are resolved dynamically on device
 *     from `slot`, and no dynamic device counters/scratch are needed (100% CUDA-Graph safe).
 */
#include "bw_common.cuh"
#include "bw_lora_logic.h"

#include <cstring>

namespace {

using bw_lora::kBF16;
using bw_lora::kF16;
using bw_lora::kF32;
using bw_lora::kE4M3;
using bw_lora::kE5M2;
using bw_lora::kI8;

struct ShrinkArgs {
    const void*     a;
    int64_t         a_rs, a_cs;
    const float*    as;
    int64_t         s_rs, s_cs;
    const int32_t*  slot;
    int64_t         slot_st;
    const uint16_t* la;
    int64_t         la_s0, la_s1, la_s2;
    float*          t;
    int64_t         t_rs, t_cs;
    const float*    rs;
    int64_t         rs_rs, rs_cs;
    int64_t         M;
    int             K, group, R, S;
    int             jt, Z;
};
static_assert(sizeof(ShrinkArgs) == 6 * sizeof(void*) + 13 * sizeof(int64_t) + 6 * sizeof(int),
              "ShrinkArgs must have no implicit padding");

struct ExpandArgs {
    const float*    t;
    int64_t         t_rs, t_cs;
    const int32_t*  slot;
    int64_t         slot_st;
    const uint16_t* lb;
    int64_t         lb_s0, lb_s1, lb_s2;
    const float*    sc;
    int64_t         sc_rs, sc_cs;
    void*           y;
    int64_t         y_rs, y_cs;
    int64_t         M, N;
    int             R, S, Z, pad_tail;
};
static_assert(sizeof(ExpandArgs) == 5 * sizeof(void*) + 12 * sizeof(int64_t) + 4 * sizeof(int),
              "ExpandArgs must have no implicit padding");

/* ================================================================== device dtype & MMA helpers */

__device__ __forceinline__ float bw_e5m2_to_f32(uint8_t b) {
    return bw::f16_to_f32(static_cast<uint16_t>(static_cast<uint32_t>(b) << 8));
}

template <int ADT>
__device__ __forceinline__ float bw_ld_act_f32(const void* p, int64_t idx) {
    if constexpr (ADT == kBF16) return bw::bf16_to_f32(static_cast<const uint16_t*>(p)[idx]);
    if constexpr (ADT == kF16)  return bw::f16_to_f32(static_cast<const uint16_t*>(p)[idx]);
    if constexpr (ADT == kF32)  return static_cast<const float*>(p)[idx];
    if constexpr (ADT == kE4M3) return bw::fp8e4m3_to_f32(static_cast<const uint8_t*>(p)[idx]);
    if constexpr (ADT == kE5M2) return bw_e5m2_to_f32(static_cast<const uint8_t*>(p)[idx]);
    return static_cast<float>(static_cast<const int8_t*>(p)[idx]);
}

/* Exact code -> BF16 conversion (E4M3, E5M2, and I8 all fit inside BF16 with 0 rounding loss). */
template <int ADT>
__device__ __forceinline__ uint16_t bw_ld_act_bf16(const void* p, int64_t idx) {
    if constexpr (ADT == kBF16) {
        return static_cast<const uint16_t*>(p)[idx];
    } else if constexpr (ADT == kE4M3) {
        const uint8_t b = static_cast<const uint8_t*>(p)[idx];
        const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 8;
        const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0xfu;
        const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
        if (e == 0u) return static_cast<uint16_t>(s | (__float_as_uint(static_cast<float>(m) * 0.001953125f) >> 16));
        if (e == 0xfu && m == 0x7u) return static_cast<uint16_t>(s | 0x7fc0u);
        return static_cast<uint16_t>(s | ((e + 120u) << 7) | (m << 4));
    } else if constexpr (ADT == kE5M2) {
        const uint8_t b = static_cast<const uint8_t*>(p)[idx];
        const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 8;
        const uint32_t e = (static_cast<uint32_t>(b) >> 2) & 0x1fu;
        const uint32_t m = static_cast<uint32_t>(b) & 0x3u;
        if (e == 0u) return static_cast<uint16_t>(s | (__float_as_uint(static_cast<float>(m) * 1.52587890625e-05f) >> 16));
        if (e == 0x1fu) return static_cast<uint16_t>(s | 0x7f80u | (m << 5));
        return static_cast<uint16_t>(s | ((e + 112u) << 7) | (m << 5));
    } else { /* kI8 */
        const int8_t v = static_cast<const int8_t*>(p)[idx];
        return static_cast<uint16_t>(__float_as_uint(static_cast<float>(v)) >> 16);
    }
}

template <int YDT>
__device__ __forceinline__ void bw_add_y(void* y, int64_t off, float d) {
    if constexpr (YDT == kBF16) {
        uint16_t* p = static_cast<uint16_t*>(y) + off;
        *p = bw::f32_to_bf16(bw::bf16_to_f32(*p) + d);
    } else if constexpr (YDT == kF16) {
        uint16_t* p = static_cast<uint16_t*>(y) + off;
        *p = bw::f32_to_f16(bw::f16_to_f32(*p) + d);
    } else {
        float* p = static_cast<float*>(y) + off;
        *p = *p + d;
    }
}

__device__ __forceinline__ uint32_t bw_ld_u32_pair(const uint16_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
}

__device__ __forceinline__ void bw_lora_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
#error "bw_lora_mma_m16n8k16_bf16 requires sm_80 or newer"
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* ================================================================== 1. lora_shrink */

/* Scalar warp-per-(row, rank) shrink: exact FP32 accumulation for F16/F32 activations and
 * unaligned scale groups. 1 block per row, 8 warps (256 threads), M-invariant summation order. */
template <int ADT>
__global__ __launch_bounds__(256) void bw_lora_shrink_scalar_kernel(ShrinkArgs A) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= A.M) return;
    const int s = A.slot[m * A.slot_st];
    if (s < 0 || s >= A.S) return; /* base row: untouched */

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int64_t x0 = m * A.a_rs;
    const int64_t s0 = m * A.s_rs;

    for (int j = wave; j < A.R; j += 8) {
        const uint16_t* arow = A.la + static_cast<int64_t>(s) * A.la_s0 + static_cast<int64_t>(j) * A.la_s1;
        float acc = 0.0f;
        for (int k = lane; k < A.K; k += 32) {
            float x = bw_ld_act_f32<ADT>(A.a, x0 + static_cast<int64_t>(k) * A.a_cs);
            if (A.as) x = x * A.as[s0 + static_cast<int64_t>(k / A.group) * A.s_cs];
            acc = acc + x * bw::bf16_to_f32(arow[static_cast<int64_t>(k) * A.la_s2]);
        }
        acc = bw::warp_sum_f32(acc);
        if (lane == 0) {
            if (A.rs) acc *= A.rs[static_cast<int64_t>(s) * A.rs_rs + static_cast<int64_t>(j) * A.rs_cs];
            A.t[m * A.t_rs + static_cast<int64_t>(j) * A.t_cs] = acc;
        }
    }
}

/* SM120 Tensor-Core MMA shrink: 16-row x 16-rank tiles, 4 warps splitting K in 32-wide steps
 * (two m16n8k16 MMAs per step), multi-adapter batch routing with instant base-tile ballot exit.
 * Summation order depends only on K (never M): wave w sums steps w, w+4, ..., then waves are
 * reduced 0..3 in ascending order through SMEM. */
template <int ADT>
__global__ __launch_bounds__(128) void bw_lora_shrink_mma_kernel(ShrinkArgs A) {
    constexpr int BM       = bw_lora::kShMT;    /* 16 */
    constexpr int BJ       = bw_lora::kShJT;    /* 16 */
    constexpr int BK       = bw_lora::kShStep;  /* 32 */
    constexpr int H_STRIDE = 40;                /* 32 bf16 + 8 pad (80 B = 16B-aligned) */

    alignas(16) __shared__ uint16_t sX[4][BM][H_STRIDE];
    alignas(16) __shared__ uint16_t sA[4][BJ][H_STRIDE];
    __shared__ float sh_red[4][BM][BJ];
    __shared__ int   sh_slot[BM];
    __shared__ int   sh_list[BM];
    __shared__ int   sh_n;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;   /* 0..3 */
    const int lane = tid & 31;
    const int grp  = lane >> 2;  /* 0..7 */
    const int tg   = lane & 3;   /* 0..3 */

    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t rt  = bid / A.jt;
    const int     jt  = static_cast<int>(bid - rt * A.jt);
    const int64_t m0  = rt * BM;
    const int     j0  = jt * BJ;
    const int     z   = static_cast<int>(blockIdx.y);

    /* Read tile slots in every warp: a pure base-row tile exits immediately with zero barriers. */
    int my = -1;
    if (lane < BM && m0 + lane < A.M) {
        const int sv = A.slot[(m0 + lane) * A.slot_st];
        if (sv >= 0 && sv < A.S) my = sv;
    }
    if (__ballot_sync(0xffffffffu, my >= 0) == 0u) return;

    if (wid == 0 && lane < BM) sh_slot[lane] = my;
    __syncthreads();
    if (tid == 0) sh_n = bw_lora::distinct_slots(sh_slot, sh_list, BM);
    __syncthreads();

    const int npass = sh_n;
    if (z >= npass) return;

    const int nsteps = (A.K + BK - 1) / BK;

    for (int p = z; p < npass; p += A.Z) {
        const int s = sh_list[p];
        const uint16_t* la_s = A.la + static_cast<int64_t>(s) * A.la_s0;

        float acc[2][4] = {
            { 0.0f, 0.0f, 0.0f, 0.0f },
            { 0.0f, 0.0f, 0.0f, 0.0f }
        };

        for (int st = wid; st < nsteps; st += 4) {
            const int k0 = st * BK;
            /* Warp-local cooperative load of 16 x 32 elements of X and A[s]. */
            for (int r = 0; r < BM; ++r) {
                const int k = k0 + lane;
                const bool k_in = (k < A.K);
                const bool x_on = (sh_slot[r] == s) && k_in;
                const bool a_on = (j0 + r < A.R) && k_in;
                sX[wid][r][lane] = x_on
                    ? bw_ld_act_bf16<ADT>(A.a, (m0 + r) * A.a_rs + static_cast<int64_t>(k) * A.a_cs)
                    : 0u;
                sA[wid][r][lane] = a_on
                    ? la_s[static_cast<int64_t>(j0 + r) * A.la_s1 + static_cast<int64_t>(k) * A.la_s2]
                    : 0u;
            }
            __syncwarp();

            if constexpr (ADT == kBF16) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int koff = kk * 16;
                    const uint32_t a0 = bw_ld_u32_pair(&sX[wid][grp][koff + tg * 2]);
                    const uint32_t a1 = bw_ld_u32_pair(&sX[wid][grp + 8][koff + tg * 2]);
                    const uint32_t a2 = bw_ld_u32_pair(&sX[wid][grp][koff + tg * 2 + 8]);
                    const uint32_t a3 = bw_ld_u32_pair(&sX[wid][grp + 8][koff + tg * 2 + 8]);
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        const uint32_t b0 = bw_ld_u32_pair(&sA[wid][nh * 8 + grp][koff + tg * 2]);
                        const uint32_t b1 = bw_ld_u32_pair(&sA[wid][nh * 8 + grp][koff + tg * 2 + 8]);
                        bw_lora_mma_m16n8k16_bf16(acc[nh][0], acc[nh][1], acc[nh][2], acc[nh][3],
                                                  a0, a1, a2, a3, b0, b1);
                    }
                }
            } else {
                float sub[2][4] = {
                    { 0.0f, 0.0f, 0.0f, 0.0f },
                    { 0.0f, 0.0f, 0.0f, 0.0f }
                };
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int koff = kk * 16;
                    const uint32_t a0 = bw_ld_u32_pair(&sX[wid][grp][koff + tg * 2]);
                    const uint32_t a1 = bw_ld_u32_pair(&sX[wid][grp + 8][koff + tg * 2]);
                    const uint32_t a2 = bw_ld_u32_pair(&sX[wid][grp][koff + tg * 2 + 8]);
                    const uint32_t a3 = bw_ld_u32_pair(&sX[wid][grp + 8][koff + tg * 2 + 8]);
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        const uint32_t b0 = bw_ld_u32_pair(&sA[wid][nh * 8 + grp][koff + tg * 2]);
                        const uint32_t b1 = bw_ld_u32_pair(&sA[wid][nh * 8 + grp][koff + tg * 2 + 8]);
                        bw_lora_mma_m16n8k16_bf16(sub[nh][0], sub[nh][1], sub[nh][2], sub[nh][3],
                                                  a0, a1, a2, a3, b0, b1);
                    }
                }
                const int gi = k0 / A.group;
                const float sc0 = (A.as && sh_slot[grp] == s)
                                ? A.as[(m0 + grp) * A.s_rs + static_cast<int64_t>(gi) * A.s_cs] : 0.0f;
                const float sc1 = (A.as && sh_slot[grp + 8] == s)
                                ? A.as[(m0 + grp + 8) * A.s_rs + static_cast<int64_t>(gi) * A.s_cs] : 0.0f;
#pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    acc[nh][0] = acc[nh][0] + sub[nh][0] * sc0;
                    acc[nh][1] = acc[nh][1] + sub[nh][1] * sc0;
                    acc[nh][2] = acc[nh][2] + sub[nh][2] * sc1;
                    acc[nh][3] = acc[nh][3] + sub[nh][3] * sc1;
                }
            }
            __syncwarp();
        }

        /* Write warp partials and reduce waves 0..3 in fixed ascending order. */
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int c0 = nh * 8 + tg * 2;
            sh_red[wid][grp][c0]         = acc[nh][0];
            sh_red[wid][grp][c0 + 1]     = acc[nh][1];
            sh_red[wid][grp + 8][c0]     = acc[nh][2];
            sh_red[wid][grp + 8][c0 + 1] = acc[nh][3];
        }
        __syncthreads();

        for (int idx = tid; idx < BM * BJ; idx += 128) {
            const int r = idx >> 4;
            const int c = idx & 15;
            if (sh_slot[r] != s || j0 + c >= A.R) continue;
            float v = sh_red[0][r][c];
            v = v + sh_red[1][r][c];
            v = v + sh_red[2][r][c];
            v = v + sh_red[3][r][c];
            if (A.rs) v *= A.rs[static_cast<int64_t>(s) * A.rs_rs + static_cast<int64_t>(j0 + c) * A.rs_cs];
            A.t[(m0 + r) * A.t_rs + static_cast<int64_t>(j0 + c) * A.t_cs] = v;
        }
        __syncthreads();
    }
}

/* ================================================================== 2. lora_expand */

/* Rank-aware shared-memory tiled expand: 32 rows x 128 columns, 8 warps (256 threads).
 * Wave w owns rows 4w..4w+3; lane l owns cols 4l..4l+3 (16 outputs/thread). Stages B[s] slab
 * [32 rank][128 cols] and t slab [32 rank][32 rows] in SMEM as exact FP32, accumulating strictly
 * in ascending j order (bit-exact parity with libref/ref_lora.cpp). Base rows never read/written. */
template <int YDT>
__global__ __launch_bounds__(256) void bw_lora_expand_tiled_kernel(ExpandArgs A) {
    constexpr int BM = bw_lora::kExMT;  /* 32 */
    constexpr int BN = bw_lora::kExNT;  /* 128 */
    constexpr int BJ = bw_lora::kExJC;  /* 32 */

    __shared__ float sB[BJ][BN + 1];    /* +1 pad eliminates SMEM bank conflicts */
    __shared__ float sT[BJ][BM + 1];
    __shared__ int   ex_slot[BM];
    __shared__ int   ex_list[BM];
    __shared__ int   ex_n;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;  /* 0..7 */

    const int64_t nt  = (A.N + BN - 1) / BN;
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t rt  = bid / nt;
    const int64_t ct  = bid - rt * nt;
    const int64_t m0  = rt * BM;
    const int64_t n0  = ct * BN;
    const int     z   = static_cast<int>(blockIdx.y);

    int my = -1;
    if (m0 + lane < A.M) {
        const int sv = A.slot[(m0 + lane) * A.slot_st];
        if (sv >= 0 && sv < A.S) my = sv;
    }
    if (__ballot_sync(0xffffffffu, my >= 0) == 0u) return;

    if (wave == 0) ex_slot[lane] = my;
    __syncthreads();
    if (tid == 0) ex_n = bw_lora::distinct_slots(ex_slot, ex_list, BM);
    __syncthreads();

    const int npass = ex_n;
    if (z >= npass) return;

    for (int p = z; p < npass; p += A.Z) {
        const int s = ex_list[p];
        const uint16_t* bp = A.lb + static_cast<int64_t>(s) * A.lb_s0;
        const bool live = (ex_slot[4 * wave]     == s) || (ex_slot[4 * wave + 1] == s) ||
                          (ex_slot[4 * wave + 2] == s) || (ex_slot[4 * wave + 3] == s);

        float acc[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

        for (int j0 = 0; j0 < A.R; j0 += BJ) {
            const int jc = (j0 + BJ < A.R) ? BJ : (A.R - j0);
            __syncthreads();
            for (int v = tid; v < jc * BN; v += 256) {
                const int jj = v / BN;
                const int nl = v - jj * BN;
                const int64_t n = n0 + nl;
                sB[jj][nl] = (n < A.N)
                    ? bw::bf16_to_f32(bp[n * A.lb_s1 + static_cast<int64_t>(j0 + jj) * A.lb_s2])
                    : 0.0f;
            }
            for (int v = tid; v < jc * BM; v += 256) {
                const int jj = v / BM;
                const int r  = v - jj * BM;
                sT[jj][r] = (ex_slot[r] == s)
                    ? A.t[(m0 + r) * A.t_rs + static_cast<int64_t>(j0 + jj) * A.t_cs]
                    : 0.0f;
            }
            __syncthreads();
            if (!live) continue;

            for (int jj = 0; jj < jc; ++jj) {
                float tv[4], bv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) tv[r] = sT[jj][4 * wave + r];
#pragma unroll
                for (int c = 0; c < 4; ++c) bv[c] = sB[jj][4 * lane + c];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = acc[r][c] + tv[r] * bv[c];
            }
        }

        if (live) {
            const float* sc_s = A.sc + static_cast<int64_t>(s) * A.sc_rs;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = 4 * wave + r;
                if (ex_slot[row] != s) continue;
                const int64_t m = m0 + row;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int64_t n = n0 + 4 * lane + c;
                    if (n >= A.N) continue;
                    const float d = sc_s[n * A.sc_cs] * acc[r][c];
                    bw_add_y<YDT>(A.y, m * A.y_rs + n * A.y_cs, d);
                }
            }
        }
    }
}

/* ================================================================== 3. lora_expand_mm */

/* SM120 Tensor-Core MMA expand (`lora_expand_mm`): 64 rows x 64 cols x 32 rank slab, 4 warps
 * (128 threads), `t` rounded to BF16, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. */
template <int YDT>
__global__ __launch_bounds__(128) void bw_lora_expand_mm_kernel(ExpandArgs A) {
    constexpr int BM       = bw_lora::kMmMT;  /* 64 */
    constexpr int BN       = bw_lora::kMmNT;  /* 64 */
    constexpr int BJ       = bw_lora::kMmJC;  /* 32 */
    constexpr int H_STRIDE = 40;              /* 32 bf16 + 8 pad (80 B = 16B-aligned) */

    alignas(16) __shared__ uint16_t sT[BM][H_STRIDE];
    alignas(16) __shared__ uint16_t sB[BN][H_STRIDE];
    __shared__ int mm_slot[BM];
    __shared__ int mm_list[BM];
    __shared__ int mm_n;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;   /* 0..3 */
    const int lane = tid & 31;
    const int grp  = lane >> 2;  /* 0..7 */
    const int tg   = lane & 3;   /* 0..3 */
    const int wm   = (wid >> 1) * 32;  /* 0 or 32 (2 M-tiles of 16) */
    const int wn   = (wid & 1) * 32;   /* 0 or 32 (4 N-tiles of 8) */

    const int64_t nt  = (A.N + BN - 1) / BN;
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t rt  = bid / nt;
    const int64_t ct  = bid - rt * nt;
    const int64_t m0  = rt * BM;
    const int64_t n0  = ct * BN;

    if (tid < BM) {
        int sv = -1;
        if (m0 + tid < A.M) {
            const int raw = A.slot[(m0 + tid) * A.slot_st];
            if (raw >= 0 && raw < A.S) sv = raw;
        }
        mm_slot[tid] = sv;
    }
    __syncthreads();
    if (tid == 0) mm_n = bw_lora::distinct_slots(mm_slot, mm_list, BM);
    __syncthreads();

    const int npass = mm_n;
    if (npass == 0) return;

    for (int p = 0; p < npass; ++p) {
        const int s = mm_list[p];
        const uint16_t* bp = A.lb + static_cast<int64_t>(s) * A.lb_s0;

        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt_i = 0; nt_i < 4; ++nt_i)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][nt_i][k] = 0.0f;

        for (int j0 = 0; j0 < A.R; j0 += BJ) {
            __syncthreads();
            /* 128 threads cooperatively stage 64 x 32 elements of T (rounded to BF16) and B[s]. */
            for (int idx = tid; idx < BM * BJ; idx += 128) {
                const int r  = idx >> 5;
                const int jj = idx & 31;
                const int j  = j0 + jj;
                sT[r][jj] = (mm_slot[r] == s && j < A.R)
                    ? bw::f32_to_bf16(A.t[(m0 + r) * A.t_rs + static_cast<int64_t>(j) * A.t_cs])
                    : 0u;
            }
            for (int idx = tid; idx < BN * BJ; idx += 128) {
                const int c  = idx >> 5;
                const int jj = idx & 31;
                const int j  = j0 + jj;
                const int64_t n = n0 + c;
                sB[c][jj] = (n < A.N && j < A.R)
                    ? bp[n * A.lb_s1 + static_cast<int64_t>(j) * A.lb_s2]
                    : 0u;
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int koff = kk * 16;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int mr = wm + mt * 16;
                    const uint32_t a0 = bw_ld_u32_pair(&sT[mr + grp][koff + tg * 2]);
                    const uint32_t a1 = bw_ld_u32_pair(&sT[mr + grp + 8][koff + tg * 2]);
                    const uint32_t a2 = bw_ld_u32_pair(&sT[mr + grp][koff + tg * 2 + 8]);
                    const uint32_t a3 = bw_ld_u32_pair(&sT[mr + grp + 8][koff + tg * 2 + 8]);
#pragma unroll
                    for (int nt_i = 0; nt_i < 4; ++nt_i) {
                        const int nc = wn + nt_i * 8;
                        const uint32_t b0 = bw_ld_u32_pair(&sB[nc + grp][koff + tg * 2]);
                        const uint32_t b1 = bw_ld_u32_pair(&sB[nc + grp][koff + tg * 2 + 8]);
                        bw_lora_mma_m16n8k16_bf16(
                            acc[mt][nt_i][0], acc[mt][nt_i][1], acc[mt][nt_i][2], acc[mt][nt_i][3],
                            a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }

        const float* sc_s = A.sc + static_cast<int64_t>(s) * A.sc_rs;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = wm + mt * 16 + grp;
            const int r1 = r0 + 8;
            const bool on0 = (mm_slot[r0] == s);
            const bool on1 = (mm_slot[r1] == s);
            const int64_t m_row0 = m0 + r0;
            const int64_t m_row1 = m0 + r1;
#pragma unroll
            for (int nt_i = 0; nt_i < 4; ++nt_i) {
                const int64_t n_c0 = n0 + wn + nt_i * 8 + tg * 2;
                const int64_t n_c1 = n_c0 + 1;
                if (on0) {
                    if (n_c0 < A.N) bw_add_y<YDT>(A.y, m_row0 * A.y_rs + n_c0 * A.y_cs, sc_s[n_c0 * A.sc_cs] * acc[mt][nt_i][0]);
                    if (n_c1 < A.N) bw_add_y<YDT>(A.y, m_row0 * A.y_rs + n_c1 * A.y_cs, sc_s[n_c1 * A.sc_cs] * acc[mt][nt_i][1]);
                }
                if (on1) {
                    if (n_c0 < A.N) bw_add_y<YDT>(A.y, m_row1 * A.y_rs + n_c0 * A.y_cs, sc_s[n_c0 * A.sc_cs] * acc[mt][nt_i][2]);
                    if (n_c1 < A.N) bw_add_y<YDT>(A.y, m_row1 * A.y_rs + n_c1 * A.y_cs, sc_s[n_c1 * A.sc_cs] * acc[mt][nt_i][3]);
                }
            }
        }
    }
}

/* ================================================================== host operand parsing */

static bool as_rows(const RadTensor* t, int64_t cols, int64_t* rows, int64_t* rs, int64_t* cs) {
    if (!t || t->rank < 1 || cols <= 0) return false;
    const int r = static_cast<int>(t->rank);
    int i = r - 1;
    int64_t span = t->shape[i];
    while (span < cols && i > 0) {
        if (t->stride[i - 1] != t->stride[i] * t->shape[i]) return false;
        --i;
        span *= t->shape[i];
    }
    if (span != cols) return false;
    int64_t n = 1;
    for (int d = 0; d < i; ++d) n *= t->shape[d];
    for (int d = 0; d + 1 < i; ++d) {
        if (t->shape[d + 1] > 1 && t->stride[d] != t->stride[d + 1] * t->shape[d + 1]) return false;
    }
    *rows = n;
    *rs   = (i > 0) ? t->stride[i - 1] : cols;
    *cs   = t->stride[r - 1];
    return true;
}

static bool as_vec(const RadTensor* t, int64_t* n, int64_t* st) {
    if (!t) return false;
    if (t->rank == 1) { *n = t->shape[0]; *st = t->stride[0]; return true; }
    int64_t cs = 0;
    return as_rows(t, 1, n, st, &cs);
}

static void pool3(const RadTensor* t, int64_t rows, int64_t cols,
                  int64_t* s0, int64_t* s1, int64_t* s2) {
    if (t->rank == 3) { *s0 = t->stride[0]; *s1 = t->stride[1]; *s2 = t->stride[2]; return; }
    *s0 = rows * cols; *s1 = cols; *s2 = 1;
}

static bool dtype_agrees(const RadArgs* a, uint32_t dt) {
    const char* d = rad_args_gets(a, "dtype");
    return !d || rad_dtype_parse(d) == dt;
}

static int parse_shrink_args(const RadArgs* a, ShrinkArgs* out, int* adt_out) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* X  = rad_arg_in(a, 0);
    const RadTensor* XS = rad_arg_in(a, 1);
    const RadTensor* SL = rad_arg_in(a, 2);
    const RadTensor* LA = rad_arg_in(a, 3);
    const RadTensor* T  = rad_arg_in(a, 4);
    const RadTensor* RS = (a->n_t > 5) ? rad_arg_in(a, 5) : nullptr;
    if (!X || !SL || !LA || !T) return RAD_E_INVAL;
    if (XS && XS->dtype == RAD_DT_INVALID) XS = nullptr;
    if (RS && RS->dtype == RAD_DT_INVALID) RS = nullptr;

    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t R = rad_args_geti_or(a, "R", 0);
    const int64_t S = rad_args_geti_or(a, "S", 0);
    if (K <= 0 || K > 0x7fffffff || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20))
        return RAD_E_SHAPE;

    int adt = 0;
    switch (X->dtype) {
        case RAD_BF16:   adt = kBF16; break;
        case RAD_F16:    adt = kF16;  break;
        case RAD_F32:    adt = kF32;  break;
        case RAD_F8E4M3: adt = kE4M3; break;
        case RAD_F8E5M2: adt = kE5M2; break;
        case RAD_I8:     adt = kI8;   break;
        default:         return RAD_E_DTYPE;
    }
    if (!dtype_agrees(a, X->dtype)) return RAD_E_DTYPE;
    if (adt >= kE4M3 && !XS) return RAD_E_INVAL;
    if (LA->dtype != RAD_BF16 || T->dtype != RAD_F32 || SL->dtype != RAD_I32) return RAD_E_DTYPE;

    int64_t M = 0, t_rs = 0, t_cs = 0, xr = 0, x_rs = 0, x_cs = 0, sr = 0, sl_st = 0;
    if (!as_rows(T, R, &M, &t_rs, &t_cs) || M <= 0) return RAD_E_SHAPE;
    const int64_t band = rad_args_geti_or(a, "M", 0);
    if (band > 0 && M > band) return RAD_E_SHAPE;
    if (!as_rows(X, K, &xr, &x_rs, &x_cs) || xr < M) return RAD_E_SHAPE;
    if (!as_vec(SL, &sr, &sl_st) || sr < M) return RAD_E_SHAPE;
    if (rad_tensor_numel(LA) < S * R * K) return RAD_E_SHAPE;
    int64_t rs_rs = R, rs_cs = 1;
    if (RS) {
        if (!RS->data) return RAD_E_INVAL;
        if (RS->dtype != RAD_F32) return RAD_E_DTYPE;
        if (RS->rank >= 2) {
            int64_t rs_rows = 0;
            if (!as_rows(RS, R, &rs_rows, &rs_rs, &rs_cs) || rs_rows < S) return RAD_E_SHAPE;
        } else if (RS->rank == 1) {
            if (RS->stride[0] != 1) return RAD_E_STRIDE;
            if (RS->shape[0] < S * R) return RAD_E_SHAPE;
        } else {
            return RAD_E_SHAPE;
        }
    }
    if (M > 0x7fffffff) return RAD_E_SHAPE;

    ShrinkArgs P;
    std::memset(&P, 0, sizeof P);
    P.a = X->data; P.a_rs = x_rs; P.a_cs = x_cs;
    if (RS) {
        P.rs    = static_cast<const float*>(RS->data);
        P.rs_rs = rs_rs;
        P.rs_cs = rs_cs;
    }
    if (XS) {
        if (XS->dtype != RAD_F32) return RAD_E_DTYPE;
        int64_t groups = 0;
        if (XS->rank >= 2) {
            if (XS->shape[XS->rank - 2] < M) return RAD_E_SHAPE;
            groups = XS->shape[XS->rank - 1];
            P.s_rs = XS->stride[XS->rank - 2];
            P.s_cs = XS->stride[XS->rank - 1];
        } else {
            const int64_t nel = rad_tensor_numel(XS);
            if (nel < M) return RAD_E_SHAPE;
            groups = nel / M;
            P.s_rs = groups;
            P.s_cs = 1;
        }
        if (groups <= 0) return RAD_E_SHAPE;
        const int64_t group = bw_lora::grid_block(K, groups);
        const int64_t gp = rad_args_geti_or(a, "group", 0);
        if (gp > 0 && (K + gp - 1) / gp != (K + group - 1) / group) return RAD_E_SHAPE;
        P.group = static_cast<int>(group);
        P.as    = static_cast<const float*>(XS->data);
    } else {
        P.group = static_cast<int>(K);
    }
    P.slot = static_cast<const int32_t*>(SL->data); P.slot_st = sl_st;
    P.la   = static_cast<const uint16_t*>(LA->data);
    pool3(LA, R, K, &P.la_s0, &P.la_s1, &P.la_s2);
    P.t    = static_cast<float*>(T->data); P.t_rs = t_rs; P.t_cs = t_cs;
    P.M    = M;
    P.K    = static_cast<int>(K);
    P.R    = static_cast<int>(R);
    P.S    = static_cast<int>(S);

    *out     = P;
    *adt_out = adt;
    return RAD_OK;
}

static int parse_expand_args(const RadArgs* a, ExpandArgs* out, int* ydt_out) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* T  = rad_arg_in(a, 0);
    const RadTensor* SL = rad_arg_in(a, 1);
    const RadTensor* LB = rad_arg_in(a, 2);
    const RadTensor* SC = rad_arg_in(a, 3);
    const RadTensor* Y  = rad_arg_in(a, 4);
    if (!T || !SL || !LB || !SC || !Y) return RAD_E_INVAL;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t R = rad_args_geti_or(a, "R", 0);
    const int64_t S = rad_args_geti_or(a, "S", 0);
    if (N <= 0 || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20)) return RAD_E_SHAPE;

    int ydt = 0;
    switch (Y->dtype) {
        case RAD_BF16: ydt = kBF16; break;
        case RAD_F16:  ydt = kF16;  break;
        case RAD_F32:  ydt = kF32;  break;
        default:       return RAD_E_DTYPE;
    }
    if (!dtype_agrees(a, Y->dtype)) return RAD_E_DTYPE;
    if (T->dtype != RAD_F32 || SC->dtype != RAD_F32 || LB->dtype != RAD_BF16 || SL->dtype != RAD_I32)
        return RAD_E_DTYPE;

    int64_t M = 0, y_rs = 0, y_cs = 0, tr = 0, t_rs = 0, t_cs = 0, sr = 0, sl_st = 0;
    if (!as_rows(Y, N, &M, &y_rs, &y_cs) || M <= 0) return RAD_E_SHAPE;
    const int64_t band = rad_args_geti_or(a, "M", 0);
    if (band > 0 && M > band) return RAD_E_SHAPE;
    if (!as_rows(T, R, &tr, &t_rs, &t_cs) || tr < M) return RAD_E_SHAPE;
    if (!as_vec(SL, &sr, &sl_st) || sr < M) return RAD_E_SHAPE;
    if (rad_tensor_numel(LB) < S * N * R || rad_tensor_numel(SC) < S * N) return RAD_E_SHAPE;
    if (M > 0x7fffffff) return RAD_E_SHAPE;

    ExpandArgs P;
    std::memset(&P, 0, sizeof P);
    P.t    = static_cast<const float*>(T->data); P.t_rs = t_rs; P.t_cs = t_cs;
    P.slot = static_cast<const int32_t*>(SL->data); P.slot_st = sl_st;
    P.lb   = static_cast<const uint16_t*>(LB->data);
    pool3(LB, N, R, &P.lb_s0, &P.lb_s1, &P.lb_s2);
    P.sc   = static_cast<const float*>(SC->data);
    P.sc_rs = (SC->rank >= 2) ? SC->stride[SC->rank - 2] : N;
    P.sc_cs = (SC->rank >= 2) ? SC->stride[SC->rank - 1] : 1;
    P.y    = Y->data; P.y_rs = y_rs; P.y_cs = y_cs;
    P.M    = M; P.N = N;
    P.R    = static_cast<int>(R);
    P.S    = static_cast<int>(S);

    *out     = P;
    *ydt_out = ydt;
    return RAD_OK;
}

}  /* namespace */

extern "C" int bw_rad_lora_shrink(const RadArgs* a, RadStream s) {
    ShrinkArgs P;
    int adt = 0;
    const int rc = parse_shrink_args(a, &P, &adt);
    if (rc != RAD_OK) return rc;

    bw::drain_stale_error("bw_lora_shrink");
    cudaStream_t cs = bw::to_cuda_stream(s);

    if (bw_lora::use_shrink_mma(adt, P.K, P.group, P.as != nullptr)) {
        const int64_t rt = (P.M + bw_lora::kShMT - 1) / bw_lora::kShMT;
        const int64_t jt = (P.R + bw_lora::kShJT - 1) / bw_lora::kShJT;
        if (rt * jt > 0x7fffffff) return RAD_E_SHAPE;
        P.jt = static_cast<int>(jt);
        P.Z  = bw_lora::z_fan(rt * jt, P.S, P.M, bw_lora::kShMT);
        const dim3 grid(static_cast<unsigned>(rt * jt), static_cast<unsigned>(P.Z), 1u);
        switch (adt) {
            case kBF16: bw_lora_shrink_mma_kernel<kBF16><<<grid, 128, 0, cs>>>(P); break;
            case kE4M3: bw_lora_shrink_mma_kernel<kE4M3><<<grid, 128, 0, cs>>>(P); break;
            case kE5M2: bw_lora_shrink_mma_kernel<kE5M2><<<grid, 128, 0, cs>>>(P); break;
            default:    bw_lora_shrink_mma_kernel<kI8><<<grid, 128, 0, cs>>>(P);   break;
        }
        return bw::check_cuda(cudaGetLastError());
    }

    const unsigned grid = static_cast<unsigned>(P.M);
    switch (adt) {
        case kBF16: bw_lora_shrink_scalar_kernel<kBF16><<<grid, 256, 0, cs>>>(P); break;
        case kF16:  bw_lora_shrink_scalar_kernel<kF16><<<grid, 256, 0, cs>>>(P);  break;
        case kF32:  bw_lora_shrink_scalar_kernel<kF32><<<grid, 256, 0, cs>>>(P);  break;
        case kE4M3: bw_lora_shrink_scalar_kernel<kE4M3><<<grid, 256, 0, cs>>>(P); break;
        case kE5M2: bw_lora_shrink_scalar_kernel<kE5M2><<<grid, 256, 0, cs>>>(P); break;
        default:    bw_lora_shrink_scalar_kernel<kI8><<<grid, 256, 0, cs>>>(P);   break;
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_lora_expand(const RadArgs* a, RadStream s) {
    ExpandArgs P;
    int ydt = 0;
    const int rc = parse_expand_args(a, &P, &ydt);
    if (rc != RAD_OK) return rc;

    const int64_t rt = (P.M + bw_lora::kExMT - 1) / bw_lora::kExMT;
    const int64_t nt = (P.N + bw_lora::kExNT - 1) / bw_lora::kExNT;
    if (rt * nt > 0x7fffffff) return RAD_E_SHAPE;
    P.Z = bw_lora::z_fan(rt * nt, P.S, P.M, bw_lora::kExMT);

    bw::drain_stale_error("bw_lora_expand");
    cudaStream_t cs = bw::to_cuda_stream(s);
    const dim3 grid(static_cast<unsigned>(rt * nt), static_cast<unsigned>(P.Z), 1u);
    switch (ydt) {
        case kBF16: bw_lora_expand_tiled_kernel<kBF16><<<grid, 256, 0, cs>>>(P); break;
        case kF16:  bw_lora_expand_tiled_kernel<kF16><<<grid, 256, 0, cs>>>(P);  break;
        default:    bw_lora_expand_tiled_kernel<kF32><<<grid, 256, 0, cs>>>(P);  break;
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_lora_expand_mm(const RadArgs* a, RadStream s) {
    ExpandArgs P;
    int ydt = 0;
    const int rc = parse_expand_args(a, &P, &ydt);
    if (rc != RAD_OK) return rc;

    const int64_t rt = (P.M + bw_lora::kMmMT - 1) / bw_lora::kMmMT;
    const int64_t nt = (P.N + bw_lora::kMmNT - 1) / bw_lora::kMmNT;
    if (rt * nt > 0x7fffffff) return RAD_E_SHAPE;
    P.Z = 1;

    bw::drain_stale_error("bw_lora_expand_mm");
    cudaStream_t cs = bw::to_cuda_stream(s);
    const unsigned grid = static_cast<unsigned>(rt * nt);
    switch (ydt) {
        case kBF16: bw_lora_expand_mm_kernel<kBF16><<<grid, 128, 0, cs>>>(P); break;
        case kF16:  bw_lora_expand_mm_kernel<kF16><<<grid, 128, 0, cs>>>(P);  break;
        default:    bw_lora_expand_mm_kernel<kF32><<<grid, 128, 0, cs>>>(P);  break;
    }
    return bw::check_cuda(cudaGetLastError());
}
