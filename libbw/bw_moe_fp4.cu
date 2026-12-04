/* bw_moe_fp4.cu -- Native Blackwell sm_120 block-scaled MXFP4 / NVFP4 grouped MoE GEMM.
 *
 * Implements `moe_gemm_q` (`bw_moe_gemm_mxfp4a8`) and `moe_gemm_q_mod4` (`bw_moe_gemm_mxfp4a8_mod4`):
 *   - Weights: canonical OCP MXFP4 (`RAD_FP4E2M1`, 2 nibbles/byte) + UE8M0 1x32 scales
 *     (`RAD_E8M0` / `RAD_U8`, or float scales), both WTAB (`stride[0]==0`) and stacked 3D.
 *   - Activations: FP8 E4M3 (`RAD_F8E4M3`) with `a_group` 32 / 128 / 256 (or any multiple of 32
 *     dividing K) in F32/BF16/F16/E8M0/F8E4M3 (or null), OR OCP FP4 E2M1 (`RAD_FP4E2M1`) for W4A4.
 *   - Execution paths:
 *       1. Decode (`rlen <= 2`): 4-warp K-split vectorized packed-nibble GEMV (zero SMEM transpose,
 *          exact per-32 UE8M0 scale fold in FP32).
 *       2. Prefill (`rlen > 2`, E4M3 A): run-aware 16x16 CTA tiling with native sm_120 FP8 Tensor
 *          Core `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (exact E2M1 -> E4M3 LUT).
 *       3. Prefill (`rlen > 2`, E2M1 A): native sm_120a `kind::mxf4.block_scale` (`m16n8k64.ue8m0`)
 *          with forward-compatible `sm_120` E2M1->E4M3 `m16n8k32` Tensor Core fallback.
 *       4. Generic fallback for non-aligned pointers or arbitrary activation scale groups.
 *
 * Every by-value kernel argument struct is explicitly zero-padded with static_assert for
 * CUDA Graph `tape_diff` byte-exactness.
 */
#include "bw_common.cuh"
#include "bw_plugin.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

/* Explicitly zero-padded per-class MoE expert table descriptor (80 B). */
struct BwMoeFp4Cls {
    const void* w;
    const void* s;
    size_t      w_s0;   /* 0 for WTAB pointer table, else byte stride per expert */
    size_t      s_s0;   /* 0 for WTAB pointer table, else byte stride per expert */
    int64_t     N;
    int64_t     K;
    int64_t     fc;     /* N / parts */
    int64_t     w_rs;   /* row stride in elements (bytes = w_rs / 2) */
    int64_t     s_rs;   /* scale row stride in elements */
    int64_t     ws_e8m0;/* 1 if weight scale bytes are OCP UE8M0, else 0 (use ws_dt) */
};
static_assert(sizeof(BwMoeFp4Cls) == 80,
              "BwMoeFp4Cls must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwMoeFp4Cls>::value,
              "BwMoeFp4Cls must be trivially copyable");

__device__ __forceinline__ void bw_moe_fp4_mma_e4m3(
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

#if defined(RAD_BW_ENABLE_SM120A_MXF4) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ void bw_moe_fp4_mma_mxf4_k64(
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

__device__ __forceinline__ void bw_moe_fp4_e4m3x4_to_f32x4(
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

__device__ __forceinline__ const uint8_t* fp4_wtab_ptr(const void* tab, size_t stride0_bytes, int64_t idx) {
    if (!tab) return nullptr;
    if (stride0_bytes == 0) {
        const void* const* ptrs = reinterpret_cast<const void* const*>(tab);
        return reinterpret_cast<const uint8_t*>(ptrs[idx]);
    }
    return reinterpret_cast<const uint8_t*>(tab) + static_cast<size_t>(idx) * stride0_bytes;
}

__device__ __forceinline__ int32_t fp4_find_expert(const void* off, const bw::TensorView& offv,
                                                   int32_t n_expert, int32_t row_i) {
    int32_t lo = 0, hi = n_expert;
    while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (bw::ld_int(offv.dtype, off, bw::offlin(offv, mid)) <= row_i) lo = mid;
        else hi = mid;
    }
    const int32_t s0 = static_cast<int32_t>(bw::ld_int(offv.dtype, off, bw::offlin(offv, lo)));
    const int32_t s1 = static_cast<int32_t>(bw::ld_int(offv.dtype, off, bw::offlin(offv, lo + 1)));
    return (row_i >= s0 && row_i < s1) ? lo : -1;
}

__device__ __forceinline__ uint32_t fp4_load_a_e4m3x4(
    const void* A, const bw::TensorView& av, int64_t row, int64_t a_row_bytes, int64_t K, int64_t k_col, bool a_contig) {
    if (av.dtype == RAD_FP4E2M1) {
        const uint8_t* p = static_cast<const uint8_t*>(A) + row * a_row_bytes + (k_col >> 1);
        const uint16_t b2 = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
        return bw_math::mxfp4x4_to_e4m3x4(b2);
    }
    if (a_contig) {
        return *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(A) + row * av.stride[0] + k_col);
    }
    const int64_t ab = bw::rowoff(av, row, K);
    const int64_t ls = bw::laststride(av);
    const uint8_t* p = static_cast<const uint8_t*>(A);
    return static_cast<uint32_t>(p[ab + (k_col + 0) * ls])
         | (static_cast<uint32_t>(p[ab + (k_col + 1) * ls]) << 8)
         | (static_cast<uint32_t>(p[ab + (k_col + 2) * ls]) << 16)
         | (static_cast<uint32_t>(p[ab + (k_col + 3) * ls]) << 24);
}

__device__ __forceinline__ float fp4_load_ws(const uint8_t* Sp, uint32_t ws_dt, int64_t ws_e8m0,
                                             int64_t row, int64_t s_rs, int64_t g32) {
    if (!Sp) return 1.0f;
    const int64_t idx = row * s_rs + g32;
    if (ws_e8m0) return bw::e8m0_to_f32(Sp[idx]);
    return bw::ld_dt(ws_dt, Sp, idx);
}

/* Run-aware grouped MXFP4 MoE GEMM kernel (4 warps / 128 threads per 16 sorted rows x 16 cols). */
__global__ __launch_bounds__(128) void bw_moe_gemm_mxfp4_kernel(
    const void* A, bw::TensorView av, int64_t a_row_bytes,
    const void* As, bw::TensorView asv, int64_t as_cols,
    BwMoeFp4Cls c0, BwMoeFp4Cls c1, BwMoeFp4Cls c2, BwMoeFp4Cls c3,
    uint32_t ws_dt,
    const void* sorted, bw::TensorView sv,
    const void* off, bw::TensorView offv,
    void* Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N_out, int64_t K_max, int32_t n_expert, int64_t top_k,
    int64_t parts, int64_t a_group, int ncls, int sorted_a, bool a_contig) {
    constexpr int kWarps = 4;

    const int64_t fy        = N_out / parts;
    const int64_t f_tiles   = (fy + 15) / 16;
    const int64_t n_tiles   = parts * f_tiles;
    const int64_t bid       = static_cast<int64_t>(blockIdx.x);
    const int64_t i0        = (bid / n_tiles) * 16;
    const int64_t rt_global = bid % n_tiles;
    if (i0 >= T || rt_global >= n_tiles) return;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;

    const int64_t pp     = (parts > 1) ? (rt_global / f_tiles) : 0;
    const int64_t lt     = (parts > 1) ? (rt_global % f_tiles) : rt_global;
    const int64_t y_col0 = pp * fy + lt * 16;
    const int m_live     = static_cast<int>((i0 + 16 < T) ? 16 : (T - i0));
    const int y_n_live   = static_cast<int>((lt * 16 + 16 <= fy) ? 16 : (fy - lt * 16));

    __shared__ int32_t s_exp[16];
    __shared__ int64_t s_arow[16];
    union SharedBuf {
        struct {
            alignas(16) uint8_t W[kWarps][16][48]; /* 32 E4M3 bytes + 16 pad -> 0 bank conflicts */
            alignas(16) uint8_t A[kWarps][16][48];
        } tile;
        float red[kWarps][16][16];
    };
    __shared__ SharedBuf sm;

    if (tid < 16) {
        int32_t e  = -1;
        int64_t ar = -1;
        if (tid < m_live) {
            const int64_t flat = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i0 + tid));
            if (flat >= 0) {
                const int32_t ex  = fp4_find_expert(off, offv, n_expert, static_cast<int32_t>(i0 + tid));
                const int64_t tok = sorted_a ? (i0 + tid) : (flat / top_k);
                if (ex >= 0 && tok >= 0 && tok < AR) { e = ex; ar = tok; }
            }
        }
        s_exp[tid]  = e;
        s_arow[tid] = ar;
    }
    __syncthreads();

    const int64_t y_cs  = bw::laststride(yv);
    const int64_t as_ls = As ? bw::laststride(asv) : 1;
    const int64_t n_as  = (as_cols > 0) ? as_cols : 1;
    const int64_t off0  = bw::ld_int(offv.dtype, off, bw::offlin(offv, 0));

    /* Zero dropped rows ONLY at or after off[0] so protected-expert slices (off[0] > 0)
     * never overwrite rows owned by regular experts. */
    for (int idx = tid; idx < m_live * y_n_live; idx += 128) {
        const int r = idx / y_n_live;
        const int c = idx % y_n_live;
        if (s_exp[r] < 0 && (i0 + r) >= off0)
            bw::st_dt(yv.dtype, Y, (i0 + r) * y_rs + (y_col0 + c) * y_cs, 0.0f);
    }

    BwMoeFp4Cls cls_arr[4] = { c0, c1, c2, c3 };
    int r0 = 0;
    while (r0 < m_live) {
        const int32_t e = s_exp[r0];
        if (e < 0) { ++r0; continue; }
        int r1 = r0 + 1;
        while (r1 < m_live && s_exp[r1] == e) ++r1;
        const int rlen = r1 - r0;

        const int q = (ncls == 4) ? (e & 3) : (e & 1);
        const int64_t ix = (ncls == 4) ? (e >> 2) : (e >> 1);
        const BwMoeFp4Cls& cl = cls_arr[q];

        if (lt * 16 >= cl.fc) {
            for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
                const int rr = idx / y_n_live;
                const int c  = idx % y_n_live;
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, 0.0f);
            }
            r0 = r1;
            continue;
        }

        const int n_live      = static_cast<int>((lt * 16 + 16 <= cl.fc) ? 16 : (cl.fc - lt * 16));
        const int64_t w_r0    = pp * cl.fc + lt * 16;
        const uint8_t* Wp     = fp4_wtab_ptr(cl.w, cl.w_s0, ix);
        const uint8_t* Sp     = fp4_wtab_ptr(cl.s, cl.s_s0, ix);
        const int64_t Ke      = cl.K;
        const int64_t ng32    = Ke / 32;
        const int64_t w_rb    = cl.w_rs / 2;  /* packed bytes per weight row */
        const int64_t s_rs    = cl.s_rs;
        const bool coarse_a   = (!As || a_group >= Ke || (a_group >= 32 && (a_group % 32) == 0));
        const bool fast_ok    = (coarse_a && (Ke % 32) == 0 &&
                                 (av.dtype == RAD_F8E4M3 || av.dtype == RAD_FP4E2M1));

        if (fast_ok && rlen <= 2) {
            /* Decode fast path (rlen <= 2): 4 warps split 32-wide groups; within each warp,
             * 4 sub-groups of 8 lanes process 4 consecutive 32-wide blocks in parallel! */
            float acc[16][2];
#pragma unroll
            for (int r = 0; r < 16; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; }

            const int64_t ar0   = s_arow[r0];
            const int64_t ar1   = (rlen > 1) ? s_arow[r0 + 1] : ar0;
            const int64_t as_r0 = As ? bw::rowoff(asv, ar0, n_as) : 0;
            const int64_t as_r1 = (As && rlen > 1) ? bw::rowoff(asv, ar1, n_as) : 0;
            const int sub_g     = lane >> 3;  /* 0..3 */
            const int slane     = lane & 7;   /* 0..7 -> 4 elements */

            for (int64_t g32 = static_cast<int64_t>(wid) * 4 + sub_g; g32 < ng32; g32 += kWarps * 4) {
                const int64_t k_col = g32 * 32 + slane * 4;
                const uint32_t a4_0 = fp4_load_a_e4m3x4(A, av, ar0, a_row_bytes, K_max, k_col, a_contig);
                float af0, af1, af2, af3;
                bw_moe_fp4_e4m3x4_to_f32x4(a4_0, af0, af1, af2, af3);
                float bf0 = 0.0f, bf1 = 0.0f, bf2 = 0.0f, bf3 = 0.0f;
                if (rlen > 1) {
                    const uint32_t a4_1 = fp4_load_a_e4m3x4(A, av, ar1, a_row_bytes, K_max, k_col, a_contig);
                    bw_moe_fp4_e4m3x4_to_f32x4(a4_1, bf0, bf1, bf2, bf3);
                }
                const int64_t as_g = (a_group > 0) ? ((g32 * 32) / a_group) : 0;
                const float as0 = As ? bw::ld_dt(asv.dtype, As, as_r0 + as_g * as_ls) : 1.0f;
                const float as1 = (rlen > 1) ? (As ? bw::ld_dt(asv.dtype, As, as_r1 + as_g * as_ls) : 1.0f) : 0.0f;

#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r < n_live) {
                        const uint8_t* bp = Wp + (w_r0 + r) * w_rb + (k_col >> 1);
                        const uint16_t b2 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                        const uint32_t w4 = bw_math::mxfp4x4_to_e4m3x4(b2);
                        float wf0, wf1, wf2, wf3;
                        bw_moe_fp4_e4m3x4_to_f32x4(w4, wf0, wf1, wf2, wf3);
                        const float ws = fp4_load_ws(Sp, ws_dt, cl.ws_e8m0, w_r0 + r, s_rs, g32);
                        const float d0 = fmaf(af0, wf0, fmaf(af1, wf1, fmaf(af2, wf2, af3 * wf3)));
                        acc[r][0] = fmaf(d0 * as0, ws, acc[r][0]);
                        if (rlen > 1) {
                            const float d1 = fmaf(bf0, wf0, fmaf(bf1, wf1, fmaf(bf2, wf2, bf3 * wf3)));
                            acc[r][1] = fmaf(d1 * as1, ws, acc[r][1]);
                        }
                    }
                }
            }

            __syncthreads();
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float v0 = (r < n_live) ? bw::warp_sum_f32(acc[r][0]) : 0.0f;
                const float v1 = (r < n_live && rlen > 1) ? bw::warp_sum_f32(acc[r][1]) : 0.0f;
                if (lane == 0) {
                    sm.red[wid][0][r] = v0;
                    if (rlen > 1) sm.red[wid][1][r] = v1;
                }
            }
            __syncthreads();

            for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
                const int rr = idx / y_n_live;
                const int c  = idx % y_n_live;
                const float val = (c < n_live)
                    ? (sm.red[0][rr][c] + sm.red[1][rr][c] + sm.red[2][rr][c] + sm.red[3][rr][c])
                    : 0.0f;
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, val);
            }
            __syncthreads();
        } else if (fast_ok) {
            /* Prefill native Tensor Core path: 4 warps split 32-wide MXFP4 blocks along K.
             * On sm_120a (`__CUDA_ARCH_FEAT_SM120_ALL`) with W4A4 (FP4 A + UE8M0 scales + K%64==0),
             * executes native block-scaled `kind::mxf4.block_scale` m16n8k64. Otherwise stages
             * 16 x 32 exact E4M3 bytes per warp and issues native m16n8k32.e4m3 MMA. */
            float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

            const int64_t as_r0 = (As && groupID < rlen)     ? bw::rowoff(asv, s_arow[r0 + groupID], n_as)     : 0;
            const int64_t as_r8 = (As && groupID + 8 < rlen) ? bw::rowoff(asv, s_arow[r0 + groupID + 8], n_as) : 0;

#if defined(RAD_BW_ENABLE_SM120A_MXF4) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
            if (av.dtype == RAD_FP4E2M1 && a_group == 32 && (Ke % 64) == 0 &&
                (!As || asv.dtype == RAD_E8M0) && cl.ws_e8m0 != 0) {
                const int64_t ng64 = Ke / 64;
                const int64_t a_rb = a_row_bytes;
                for (int64_t g64 = wid; g64 < ng64; g64 += kWarps) {
                    const int64_t k0 = g64 * 64;
                    const int64_t g32 = g64 * 2;
#pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int idx = lane + it * 32;
                        const int row = idx >> 3;  /* 0..15 */
                        const int dw  = idx & 7;   /* 0..7 -> 4 bytes = 8 E2M1 nibbles */
                        uint32_t w8 = 0u, a8 = 0u;
                        if (row < n_live) {
                            const uint8_t* bp = Wp + (w_r0 + row) * w_rb + (k0 >> 1) + dw * 4;
                            w8 = static_cast<uint32_t>(bp[0]) | (static_cast<uint32_t>(bp[1]) << 8)
                               | (static_cast<uint32_t>(bp[2]) << 16) | (static_cast<uint32_t>(bp[3]) << 24);
                        }
                        if (row < rlen) {
                            const uint8_t* ap = static_cast<const uint8_t*>(A) + s_arow[r0 + row] * a_rb + (k0 >> 1) + dw * 4;
                            a8 = static_cast<uint32_t>(ap[0]) | (static_cast<uint32_t>(ap[1]) << 8)
                               | (static_cast<uint32_t>(ap[2]) << 16) | (static_cast<uint32_t>(ap[3]) << 24);
                        }
                        *reinterpret_cast<uint32_t*>(&sm.tile.W[wid][row][dw * 4]) = w8;
                        *reinterpret_cast<uint32_t*>(&sm.tile.A[wid][row][dw * 4]) = a8;
                    }
                    __syncwarp();

                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][tid4 * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][tid4 * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][16 + tid4 * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][16 + tid4 * 4]);

                    uint32_t scale_a = 0u;
                    const int sfa_r = groupID + ((tid4 == 1) ? 8 : 0);
                    if (tid4 < 2 && sfa_r < rlen) {
                        const int64_t as_rr = As ? bw::rowoff(asv, s_arow[r0 + sfa_r], n_as) : 0;
                        const uint8_t s0 = As ? static_cast<const uint8_t*>(As)[as_rr + (g32 + 0) * as_ls] : 127u;
                        const uint8_t s1 = As ? static_cast<const uint8_t*>(As)[as_rr + (g32 + 1) * as_ls] : 127u;
                        scale_a = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8);
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][tid4 * 4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][16 + tid4 * 4]);
                        uint32_t scale_b = 0u;
                        const int sfb_c = nt * 8 + groupID;
                        if (tid4 == 0 && sfb_c < n_live) {
                            const uint8_t s0 = Sp ? Sp[(w_r0 + sfb_c) * s_rs + g32 + 0] : 127u;
                            const uint8_t s1 = Sp ? Sp[(w_r0 + sfb_c) * s_rs + g32 + 1] : 127u;
                            scale_b = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8);
                        }
                        bw_moe_fp4_mma_mxf4_k64(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                                a0, a1, a2, a3, b0, b1, scale_a, scale_b);
                    }
                    __syncwarp();
                }
            } else
#endif
            for (int64_t g32 = wid; g32 < ng32; g32 += kWarps) {
                const int64_t k0 = g32 * 32;
                /* 32 lanes cooperatively load 16 x 8 dwords (= 128 uint32_t = 4 per lane). */
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = lane + it * 32;  /* 0..127 */
                    const int row = idx >> 3;        /* 0..15 */
                    const int dw  = idx & 7;         /* 0..7 -> 4 elements */
                    uint32_t w4 = 0u, a4 = 0u;
                    if (row < n_live) {
                        const uint8_t* bp = Wp + (w_r0 + row) * w_rb + (k0 >> 1) + dw * 2;
                        const uint16_t b2 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                        w4 = bw_math::mxfp4x4_to_e4m3x4(b2);
                    }
                    if (row < rlen) {
                        a4 = fp4_load_a_e4m3x4(A, av, s_arow[r0 + row], a_row_bytes, K_max, k0 + dw * 4, a_contig);
                    }
                    *reinterpret_cast<uint32_t*>(&sm.tile.W[wid][row][dw * 4]) = w4;
                    *reinterpret_cast<uint32_t*>(&sm.tile.A[wid][row][dw * 4]) = a4;
                }
                __syncwarp();

                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][16 + tid4 * 4]);

                const int64_t as_g = (a_group > 0) ? (k0 / a_group) : 0;
                const float as0 = (groupID < rlen)     ? (As ? bw::ld_dt(asv.dtype, As, as_r0 + as_g * as_ls) : 1.0f) : 0.0f;
                const float as8 = (groupID + 8 < rlen) ? (As ? bw::ld_dt(asv.dtype, As, as_r8 + as_g * as_ls) : 1.0f) : 0.0f;

#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    float sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][16 + tid4 * 4]);
                    bw_moe_fp4_mma_e4m3(sub0, sub1, sub2, sub3, a0, a1, a2, a3, b0, b1);

                    const int n0 = nt * 8 + tid4 * 2;
                    const float ws0 = (n0 < n_live)     ? fp4_load_ws(Sp, ws_dt, cl.ws_e8m0, w_r0 + n0, s_rs, g32) : 0.0f;
                    const float ws1 = (n0 + 1 < n_live) ? fp4_load_ws(Sp, ws_dt, cl.ws_e8m0, w_r0 + n0 + 1, s_rs, g32) : 0.0f;
                    acc[nt][0] = fmaf(sub0 * as0, ws0, acc[nt][0]);
                    acc[nt][1] = fmaf(sub1 * as0, ws1, acc[nt][1]);
                    acc[nt][2] = fmaf(sub2 * as8, ws0, acc[nt][2]);
                    acc[nt][3] = fmaf(sub3 * as8, ws1, acc[nt][3]);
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

            for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
                const int rr = idx / y_n_live;
                const int c  = idx % y_n_live;
                const float val = (c < n_live)
                    ? (sm.red[0][rr][c] + sm.red[1][rr][c] + sm.red[2][rr][c] + sm.red[3][rr][c])
                    : 0.0f;
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, val);
            }
            __syncthreads();
        } else {
            /* Generic fallback for arbitrary activation dtypes or fine activation scale groups. */
            for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
                const int rr = idx / y_n_live;
                const int c  = idx % y_n_live;
                if (c >= n_live) {
                    bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, 0.0f);
                    continue;
                }
                const int64_t ar    = s_arow[r0 + rr];
                const int64_t ab    = bw::rowoff(av, ar, K_max);
                const int64_t as_s  = bw::laststride(av);
                const int64_t as_b  = As ? bw::rowoff(asv, ar, n_as) : 0;
                const uint8_t* wrow = Wp + (w_r0 + c) * w_rb;
                float sum = 0.0f;
                for (int64_t g32 = 0; g32 < ng32; ++g32) {
                    const int64_t k0 = g32 * 32;
                    const float ws = fp4_load_ws(Sp, ws_dt, cl.ws_e8m0, w_r0 + c, s_rs, g32);
                    float dot = 0.0f;
                    for (int64_t k = 0; k < 32; ++k) {
                        const int64_t kk = k0 + k;
                        float af;
                        if (av.dtype == RAD_FP4E2M1) {
                            const uint8_t ab_u = static_cast<const uint8_t*>(A)[ar * a_row_bytes + (kk >> 1)];
                            af = bw::mxfp4_to_f32((kk & 1) ? static_cast<uint8_t>(ab_u >> 4) : static_cast<uint8_t>(ab_u & 0xFu));
                        } else {
                            af = bw::ld_dt(av.dtype, A, ab + kk * as_s);
                        }
                        if (!coarse_a && As && a_group > 0) {
                            af *= bw::ld_dt(asv.dtype, As, as_b + (kk / a_group) * as_ls);
                        }
                        const uint8_t wb = wrow[kk >> 1];
                        const float wf = bw::mxfp4_to_f32((kk & 1) ? static_cast<uint8_t>(wb >> 4) : static_cast<uint8_t>(wb & 0xFu));
                        dot = fmaf(af, wf, dot);
                    }
                    const float asc = (coarse_a && As && a_group > 0)
                        ? bw::ld_dt(asv.dtype, As, as_b + (k0 / a_group) * as_ls)
                        : 1.0f;
                    sum = fmaf(dot * asc, ws, sum);
                }
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, sum);
            }
            __syncthreads();
        }
        r0 = r1;
    }
}

static inline int64_t fp4_moe_grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return ((ext + b - 1) / b == blocks) ? b : lo;
}

static int fp4_wtab_fill(const RadTensor* t, int64_t elem_bits, int64_t cnt, int64_t rows, int64_t cols,
                         bool exact_cols, const void** tab, size_t* s0_bytes, int64_t* rs) {
    if (!t || !t->data || t->rank != 3) return RAD_E_SHAPE;
    if (t->shape[0] < cnt || t->shape[1] < rows ||
        (exact_cols ? (t->shape[2] != cols) : (t->shape[2] < cols)))
        return RAD_E_SHAPE;
    if (t->stride[2] != 1) return RAD_E_STRIDE;
    if (elem_bits == 4 && ((t->stride[1] & 1) != 0 || (t->stride[0] & 1) != 0))
        return RAD_E_STRIDE;
    *tab      = t->data;
    *s0_bytes = static_cast<size_t>((t->stride[0] * elem_bits) / 8);
    *rs       = t->stride[1];
    return RAD_OK;
}

static int bw_moe_gemm_mxfp4_impl(const RadArgs* a, int ncls, RadStream s) {
    const int n_req = (ncls == 4) ? 13 : 9;
    if (!a || a->n_t < n_req) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *As = rad_arg_in(a, 1), *sorted = &a->t[4], *off = &a->t[5];
    const RadTensor *Y = &a->t[ncls == 4 ? 12 : 8];
    const RadTensor *Wc[4]  = { &a->t[2], &a->t[6],
                                ncls == 4 ? &a->t[8]  : &a->t[2],
                                ncls == 4 ? &a->t[10] : &a->t[2] };
    const RadTensor *Wsc[4] = { rad_arg_in(a, 3), rad_arg_in(a, 7),
                                ncls == 4 ? rad_arg_in(a, 9)  : rad_arg_in(a, 3),
                                ncls == 4 ? rad_arg_in(a, 11) : rad_arg_in(a, 3) };
    if (!A->data || !sorted->data || !off->data || !Y->data) return RAD_E_INVAL;
    if ((A->dtype != RAD_F8E4M3 && A->dtype != RAD_FP4E2M1 && !bw::is_float_dt(A->dtype)) ||
        Wc[0]->dtype != RAD_FP4E2M1 || !bw::is_float_dt(Y->dtype))
        return RAD_E_DTYPE;
    if (As && !bw::is_float_dt(As->dtype) && As->dtype != RAD_F8E4M3 &&
        As->dtype != RAD_E8M0 && As->dtype != RAD_U8)
        return RAD_E_DTYPE;

    const char* ord = rad_args_gets_or(a, "a_order", "token");
    const int sorted_a = (std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    if (!sorted_a && std::strcmp(ord, "token") != 0) return RAD_E_UNSUPPORTED;

    const int64_t parts    = rad_args_geti_or(a, "parts", 1);
    const int64_t n_expert = rad_args_geti_or(a, "n_expert", 0);
    const int64_t top_k    = rad_args_geti_or(a, "top_k", 1);
    const int64_t grp_p    = rad_args_geti_or(a, "group", 0);
    const int64_t gp_req   = rad_args_geti_or(a, "a_group", grp_p);
    if (parts <= 0 || n_expert <= 0 || top_k <= 0) return RAD_E_SHAPE;

    static const char* const kN4[4] = { "N", "N_1", "N_2", "N_3" };
    static const char* const kK4[4] = { "K", "K_1", "K_2", "K_3" };
    int64_t Nc[4] = {}, Kc[4] = {};
    Nc[0] = rad_args_geti_or(a, "N", Wc[0]->rank >= 3 ? Wc[0]->shape[1] : 0);
    Kc[0] = rad_args_geti_or(a, "K", Wc[0]->rank >= 3 ? Wc[0]->shape[2] : 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = rad_args_geti_or(a, ncls == 4 ? kN4[q] : "N_odd", Nc[0]);
        Kc[q] = rad_args_geti_or(a, ncls == 4 ? kK4[q] : "K_odd", Kc[0]);
    }

    uint32_t ws_dt = static_cast<uint32_t>(RAD_E8M0);
    for (int q = 0; q < ncls; ++q) {
        const int64_t cnt = (n_expert + ncls - 1 - q) / ncls;
        if (cnt > 0 && Wsc[q]) { ws_dt = Wsc[q]->dtype; break; }
    }
    if (ws_dt != RAD_E8M0 && ws_dt != RAD_U8 && ws_dt != RAD_F32 &&
        ws_dt != RAD_BF16 && ws_dt != RAD_F16 && ws_dt != RAD_F8E4M3)
        return RAD_E_DTYPE;
    const int64_t ws_bits = (ws_dt == RAD_F32) ? 32
                          : ((ws_dt == RAD_BF16 || ws_dt == RAD_F16) ? 16 : 8);
    const int64_t ws_e8m0 = (ws_dt == RAD_E8M0 || ws_dt == RAD_U8) ? 1 : 0;

    int64_t N_out = 0, K_max = 0;
    BwMoeFp4Cls cls[4] {};
    for (int q = 0; q < ncls; ++q) {
        const int64_t cnt = (n_expert + ncls - 1 - q) / ncls;
        if (Nc[q] <= 0 || Kc[q] <= 0 || (Kc[q] % 32) != 0 || (Nc[q] % parts) != 0)
            return RAD_E_SHAPE;
        cls[q].ws_e8m0 = ws_e8m0;
        if (cnt > 0) {
            if (Wc[q]->dtype != RAD_FP4E2M1) return RAD_E_DTYPE;
            const int rcw = fp4_wtab_fill(Wc[q], 4, cnt, Nc[q], Kc[q], false, &cls[q].w, &cls[q].w_s0, &cls[q].w_rs);
            if (rcw != RAD_OK) return rcw;
            if (Wsc[q]) {
                if (Wsc[q]->dtype != ws_dt) return RAD_E_DTYPE;
                const int rcs = fp4_wtab_fill(Wsc[q], ws_bits, cnt, Nc[q], Kc[q] / 32, true,
                                              &cls[q].s, &cls[q].s_s0, &cls[q].s_rs);
                if (rcs != RAD_OK) return rcs;
            }
        }
        cls[q].N  = Nc[q];
        cls[q].K  = Kc[q];
        cls[q].fc = Nc[q] / parts;
        if (Nc[q] > N_out) N_out = Nc[q];
        if (Kc[q] > K_max) K_max = Kc[q];
    }
    for (int q = ncls; q < 4; ++q) cls[q] = cls[0];

    const int64_t T  = rad_tensor_numel(Y) / N_out;
    const int64_t M  = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || rad_tensor_numel(A) < AR * K_max ||
        rad_tensor_numel(sorted) < T || rad_tensor_numel(off) < n_expert + 1)
        return RAD_E_SHAPE;
    const int64_t a_rs = bw::row_stride(A, K_max);
    if (A->dtype == RAD_FP4E2M1) {
        if (!rad_tensor_is_contiguous(A)) return RAD_E_STRIDE;
        if ((a_rs & 1) != 0) return RAD_E_STRIDE;
    }
    const int64_t a_row_bytes = a_rs >> 1;

    /* Infer activation scale group size from As->shape (matching libref/ref_moe.cpp:529-533). */
    int64_t a_group = K_max;
    int64_t as_cols = 1;
    if (As) {
        if (As->rank >= 2) {
            if (As->shape[As->rank - 2] < AR) return RAD_E_SHAPE;
            as_cols = As->shape[As->rank - 1];
        } else {
            const int64_t nel = rad_tensor_numel(As);
            if (nel < AR || (nel % AR) != 0) return RAD_E_SHAPE;
            as_cols = nel / AR;
        }
        if (as_cols <= 0 || rad_tensor_numel(As) < AR * as_cols) return RAD_E_SHAPE;
        a_group = fp4_moe_grid_block(K_max, as_cols);
        if (gp_req > 0 && a_group != gp_req) return RAD_E_SHAPE;
    } else if (gp_req > 0) {
        a_group = gp_req;
    }

    const bool a_contig = (A->dtype == RAD_F8E4M3 && A->rank == 2 && A->shape[1] == K_max &&
                           A->stride[1] == 1 && (A->stride[0] & 3) == 0 &&
                           (reinterpret_cast<uintptr_t>(A->data) & 3u) == 0);
    const int64_t y_rs    = bw::row_stride(Y, N_out);
    const int64_t fy      = N_out / parts;
    const int64_t n_tiles = parts * ((fy + 15) / 16);
    const int64_t n_blocks = ((T + 15) / 16) * n_tiles;
    if (!bw::grid_fits_1d(n_blocks)) return RAD_E_SHAPE;

    /* Match libref/ref_moe.cpp:529: only RAD_E8M0 decodes as E8M0 for A scales (never RAD_U8). */
    bw::drain_stale_error("bw_moe_gemm_mxfp4a8");
    bw_moe_gemm_mxfp4_kernel<<<static_cast<unsigned>(n_blocks), 128, 0, bw::to_cuda_stream(s)>>>(
        A->data, bw::make_view(A), a_row_bytes,
        As ? As->data : nullptr, bw::make_view(As), as_cols,
        cls[0], cls[1], cls[2], cls[3], ws_dt,
        sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
        Y->data, bw::make_view(Y), y_rs,
        T, AR, N_out, K_max, static_cast<int32_t>(n_expert), top_k,
        parts, a_group, ncls, sorted_a, a_contig);
    return bw::check_cuda(cudaGetLastError());
}

}  /* namespace */

extern "C" int bw_rad_moe_gemm_mxfp4a8(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_mxfp4_impl(a, 2, s);
}

extern "C" int bw_rad_moe_gemm_mxfp4a8_mod4(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_mxfp4_impl(a, 4, s);
}
