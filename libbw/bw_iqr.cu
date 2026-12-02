/* bw_iqr.cu -- Quantized GEMM & dequant kernels for NVIDIA Blackwell sm_120:
 *   - `bw_rad_dequant_w4`:   4-bit fragment-order dequantization (exact match with libref)
 *   - `bw_rad_gemm_iqr`:     IQR-V1/V2/V3/V4 (TrellisMad u2..u7 L=15|16 kRowF32/kBf16/kE4m3*,
 *                            Trellis, Table, Zero, Grid, Signed) warp-cooperative __dp4a GEMM
 *   - `bw_rad_gemm_i8a8`:    Symmetric INT8 block-scaled (`i8a8`/`i8a8h` group=128 & `IQ8R` 256)
 *   - `bw_rad_gemm_w2a8`:    Asymmetric 2-bit DFlash2 draft head (`u2` + `f16` scale + `zero` + `asum`)
 *   - `bw_rad_gemm_w8a8`:    Symmetric INT8 with F16 group scales (`w8a8`, against `quant_act_i8`)
 *   - `bw_rad_logits_gemm_i8`: INT8 LM head (`lm_row` codes + bf16 tail scales, exact f32 logits)
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

#include <cmath>
#include <cstring>
#include <type_traits>

using namespace bw_iqr;

namespace {

/* ================================================================== helpers */

__device__ __forceinline__ int32_t bw_warp_sum_i32(int32_t v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ int32_t bw_sub8_sum_i32(int32_t v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float bw_sub8_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t bw_pack4_i8(int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
    return (static_cast<uint32_t>(v0) & 0xFFu)
         | ((static_cast<uint32_t>(v1) & 0xFFu) << 8)
         | ((static_cast<uint32_t>(v2) & 0xFFu) << 16)
         | ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
}

__device__ __forceinline__ int32_t bw_load_a4(const int8_t* a_ptr, const bw::TensorView& av,
                                              int64_t m, int64_t K, int64_t k_off, bool fast_contig) {
    if (fast_contig) {
        return *reinterpret_cast<const int32_t*>(a_ptr + m * av.stride[0] + k_off);
    }
    const int64_t rb = bw::rowoff(av, m, K);
    const int64_t cs = bw::laststride(av);
    const int32_t c0 = static_cast<int32_t>(a_ptr[rb + (k_off + 0) * cs]);
    const int32_t c1 = static_cast<int32_t>(a_ptr[rb + (k_off + 1) * cs]);
    const int32_t c2 = static_cast<int32_t>(a_ptr[rb + (k_off + 2) * cs]);
    const int32_t c3 = static_cast<int32_t>(a_ptr[rb + (k_off + 3) * cs]);
    return static_cast<int32_t>(bw_pack4_i8(c0, c1, c2, c3));
}

/* ================================================================== 1. dequant_w4 */

__device__ __constant__ int kW4Koff[8] = { 0, 8, 1, 9, 2, 10, 3, 11 };

__global__ void bw_dequant_w4_kernel(const uint32_t* Wq, const uint32_t* Ws,
                                     void* Y, bw::TensorView yv,
                                     int64_t N, int64_t K, int64_t group, int twos) {
    const int64_t total_words = (N * K) / 8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;

    const int64_t nkb = K / 64;
    const int64_t ng  = K / group;

    const int s  = static_cast<int>(idx & 3);
    const int r  = static_cast<int>((idx >> 2) & 15);
    const int lh = static_cast<int>((idx >> 6) & 1);
    const int kb = static_cast<int>((idx >> 7) % nkb);
    const int t  = static_cast<int>((idx >> 7) / nkb);

    const int64_t row_n = static_cast<int64_t>(t) * 16 + r;
    const uint32_t w = Wq[idx];
    const int64_t kbase = static_cast<int64_t>(kb) * 64 + static_cast<int64_t>(s) * 16 + 4 * lh;
    const uint32_t sz = Ws[(static_cast<int64_t>(t) * ng + kbase / group) * 16 + r];
    const float sc   = bw::f16_to_f32(static_cast<uint16_t>(sz & 0xFFFFu));
    const float nz   = bw::f16_to_f32(static_cast<uint16_t>(sz >> 16));
    const float zero = -nz - 1024.0f;

    const int64_t yb = bw::rowoff(yv, row_n, K);
    const int64_t ys = bw::laststride(yv);
    for (int i = 0; i < 8; ++i) {
        const int nib = static_cast<int>((w >> (4 * i)) & 0xFu);
        const float q = twos ? static_cast<float>((nib ^ 8) - 8) : static_cast<float>(nib);
        const int64_t k = kbase + kW4Koff[i];
        bw::st_dt(yv.dtype, Y, yb + k * ys, (q - (twos ? 0.0f : zero)) * sc);
    }
}

/* ================================================================== 2. IQR GEMM (sm_120) */

__device__ __forceinline__ uint32_t iqr_own_scale_bf16(const uint8_t* S, const Form& f,
                                                       int64_t N, int64_t nkb, int64_t r, int64_t kb) {
    const int64_t idx = tile_major(r, kb, nkb);
    if (f.scale == kBf16) {
        return reinterpret_cast<const uint16_t*>(S)[idx];
    }
    const float* s2 = reinterpret_cast<const float*>(S + s2_off(f, N, nkb * 128));
    const float sv  = s2[(f.scale == kE4m3Row) ? r : 0] * bw::fp8e4m3_to_f32(S[idx]);
    return bw::f32_to_bf16(sv);
}

__device__ __forceinline__ float iqr_fold_scale_f32(const uint8_t* S, const Form& f,
                                                    int64_t N, int64_t nkb, int64_t r, int64_t kb) {
    if (f.scale == kRowF32) {
        const float* cf = reinterpret_cast<const float*>(S + cf_off(f, N, nkb * 128));
        return cf[kb];
    }
    if (f.lrb != 0) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(S + blk_off(f, N, nkb * 128));
        return bw::bf16_to_f32(bp[(r >> f.lrb) * nkb + kb]);
    }
    return bw::bf16_to_f32(static_cast<uint16_t>(iqr_own_scale_bf16(S, f, N, nkb, r, kb)));
}

__device__ __forceinline__ float iqr_rb_ratio(const uint8_t* S, const Form& f,
                                              int64_t N, int64_t nkb, int64_t r, int64_t kb) {
    if (f.lrb == 0) return 1.0f;
    const float so = bw::bf16_to_f32(static_cast<uint16_t>(iqr_own_scale_bf16(S, f, N, nkb, r, kb)));
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(S + blk_off(f, N, nkb * 128));
    const float sb = bw::bf16_to_f32(bp[(r >> f.lrb) * nkb + kb]);
    return (sb > 0.0f) ? __fdiv_rn(so, sb) : 0.0f;
}

/* Fast compile-time specialized IQR-V4 TrellisMad kernel (B in {2,3,4,5,6,7}, L in {15,16},
 * SC in {kRowF32, kBf16, kE4m3Tensor}, LRB in {0, 5}).
 *
 * Grid:  dim3(N / 16, ceil(M / BM))
 * Block: 128 threads = 4 warps, splitting K/128 across the 4 warps (zero global split-K scratch).
 * Inside each warp:
 *   - 32 lanes map 1:1 to the 32 lane segments of the 16x128 IQR unit (4 columns per lane).
 *   - All 32 lanes decode 4 columns of each row q=0..15 in registers with 1x __dp4a per state
 *     for the TrellisMad byte-sum + 1x __dp4a per token for the dot product.
 *   - After warp_sum_i32 for row r = 15 - q, ONLY lane r accumulates into acc[m], keeping live
 *     accumulators at BM floats per thread (zero register spills even at BM=16).
 */
template <int B, int L, int SC, int LRB, int BM>
__global__ void bw_gemm_iqr_mad_kernel(const int8_t* __restrict__ A, bw::TensorView av,
                                       const void* __restrict__ As, bw::TensorView asv,
                                       const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                       void* __restrict__ Y, bw::TensorView yv,
                                       int64_t M, int64_t N, int64_t K,
                                       uint32_t run_tiles, bool a_contig) {
    constexpr int kWarps   = 4;
    constexpr int kLaneB   = 64 * B;                  /* bits per lane segment */
    constexpr int kND      = kLaneB / 32;             /* dwords per lane segment (exact: 2*B) */
    constexpr int kCB      = 16 * B;                  /* bits per column in 16-row tile */
    constexpr int kNW      = (15 * B + L + 31) / 32;  /* dwords per column stream incl. continuation */
    constexpr uint32_t kLMask = (L == 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
    constexpr int64_t  kUnitBytes = 4 * kLaneB;

    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (rt * 16 >= N || m0 >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t nkb = K / 128;

    const Form f{ kTrellisMad, static_cast<uint32_t>(B), 0, static_cast<uint32_t>(L),
                  static_cast<uint32_t>(LRB), static_cast<uint32_t>(SC), 0, 0 };
    const uint32_t* ab = reinterpret_cast<const uint32_t*>(W + aux_off(f, N, K));
    const uint32_t madA = ab[0] & 0xFFFFFFu;
    const uint32_t madB = ab[1];

    const uint32_t rp = (static_cast<uint32_t>(rt) % run_tiles == 0u)
                      ? (static_cast<uint32_t>(rt) + run_tiles - 1u)
                      : (static_cast<uint32_t>(rt) - 1u);

    const float* cf_ptr = (SC == kRowF32)
        ? reinterpret_cast<const float*>(S + cf_off(f, N, K)) : nullptr;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    for (int64_t kb = wid; kb < nkb; kb += kWarps) {
        /* 1. Load this lane's activation int32 (4 columns) and scales for all BM rows. */
        int32_t a4[BM];
        float   as[BM];
        const int64_t k_col = kb * 128 + 4 * lane;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                a4[m] = bw_load_a4(A, av, m0 + m, K, k_col, a_contig);
                as[m] = bw::ld_dt(asv.dtype, As, bw::rowoff(asv, m0 + m, nkb) + kb * bw::laststride(asv));
            } else {
                a4[m] = 0;
                as[m] = 0.0f;
            }
        }

        /* 2. Load this lane's weight dwords + 4 continuation dwords from unit above (`rp`). */
        const uint8_t* unit_cur = W + (rt * nkb + kb) * kUnitBytes + static_cast<int64_t>(lane) * (kLaneB / 8);
        const uint8_t* unit_up  = W + (static_cast<int64_t>(rp) * nkb + kb) * kUnitBytes
                                    + static_cast<int64_t>(lane) * (kLaneB / 8);
        uint32_t d[kND];
        const uint32_t* dp = reinterpret_cast<const uint32_t*>(unit_cur);
#pragma unroll
        for (int i = 0; i < kND; ++i) d[i] = dp[i];

        const uint32_t* up = reinterpret_cast<const uint32_t*>(unit_up);
        uint32_t p[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) p[e] = up[(e * kCB) / 32];

        /* 3. Build 4 column bitstreams cw[4][kNW] using hardware funnel shift. */
        uint32_t cw[4][kNW];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int pbit = (e * kCB) % 32;
#pragma unroll
            for (int i = 0; i < kNW; ++i) {
                const int a  = e * kCB + 32 * i;
                const int oe = e * kCB + kCB;
                const int q  = a >> 5;
                const int s  = a & 31;
                if (a + 32 <= oe) {
                    cw[e][i] = (s == 0) ? d[q] : __funnelshift_r(d[q], d[q + 1], s);
                } else if (a >= oe) {
                    cw[e][i] = p[e] >> (pbit + (a - oe));
                } else {
                    const int n0 = oe - a;
                    const uint32_t lo_part = (s + n0 <= 32)
                        ? ((d[q] >> s) & ((1u << n0) - 1u))
                        : (__funnelshift_r(d[q], (q + 1 < kND) ? d[q + 1] : 0u, s) & ((1u << n0) - 1u));
                    cw[e][i] = lo_part | ((p[e] >> pbit) << n0);
                }
            }
        }

        /* 4. Per-row weight fold scale & optional tcq_rb ratio (lane 0..15 owns row rt*16+lane). */
        float row_wscale = 1.0f;
        float row_ratio  = 1.0f;
        if (lane < 16) {
            const int64_t r_glob = rt * 16 + lane;
            if constexpr (SC == kRowF32) {
                row_wscale = cf_ptr[kb];
            } else {
                row_wscale = iqr_fold_scale_f32(S, f, N, nkb, r_glob, kb);
            }
            if constexpr (LRB != 0) {
                row_ratio = iqr_rb_ratio(S, f, N, nkb, r_glob, kb);
            }
        }

        /* 5. Step through the 16 rows bottom-up (q=0 -> r=15, ..., q=15 -> r=0). */
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int r = 15 - q;
            float rq = 1.0f;
            if constexpr (LRB != 0) {
                rq = __shfl_sync(0xffffffffu, row_ratio, r);
            }

            int32_t tv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int o  = q * B;
                const int wi = o >> 5;
                const int s  = o & 31;
                const uint32_t st = (s + L <= 32)
                    ? ((cw[e][wi] >> s) & kLMask)
                    : (__funnelshift_r(cw[e][wi], (wi + 1 < kNW) ? cw[e][wi + 1] : 0u, s) & kLMask);
                const uint32_t h = (st * madA + madB) & 0x3F3F3F3Fu;
                int32_t val = __dp4a(static_cast<int32_t>(h), 0x01010101, -126);
                if constexpr (LRB != 0) {
                    val = static_cast<int32_t>(rintf(static_cast<float>(val) * rq));
                }
                tv[e] = val;
            }
            const int32_t w4 = static_cast<int32_t>(bw_pack4_i8(tv[0], tv[1], tv[2], tv[3]));

#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const int32_t dot = bw_warp_sum_i32(__dp4a(w4, a4[m], 0));
                if (lane == r) {
                    acc[m] += static_cast<float>(dot) * (as[m] * row_wscale);
                }
            }
        }
    }

    /* 6. Cross-warp reduction in shared memory (4 warps x BM x 16 rows, zero bank conflicts). */
    __shared__ float smem[kWarps][BM][17];
    if (lane < 16) {
#pragma unroll
        for (int m = 0; m < BM; ++m) smem[wid][m][lane] = acc[m];
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int64_t r_glob = rt * 16 + lane;
        const float rscale = (SC == kRowF32) ? reinterpret_cast<const float*>(S)[r_glob] : 1.0f;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                float sum = smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane];
                sum *= rscale;
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + r_glob * bw::laststride(yv), sum);
            }
        }
    }
}

/* Generic IQR kernel covering ALL remaining built() forms (kTrellis, kTable, kZero, kGrid, kSigned,
 * or non-specialized TrellisMad combinations). Uses the exact same 4-warp x 32-lane cooperative
 * __dp4a architecture so every IQR container runs cleanly on sm_120. */
template <int BM>
__global__ void bw_gemm_iqr_generic_kernel(const int8_t* __restrict__ A, bw::TensorView av,
                                           const void* __restrict__ As, bw::TensorView asv,
                                           const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                           void* __restrict__ Y, bw::TensorView yv,
                                           int64_t M, int64_t N, int64_t K,
                                           uint32_t fword, bool a_contig) {
    constexpr int kWarps = 4;
    const Form f = form(fword);
    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (rt * 16 >= N || m0 >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t nkb = K / 128;
    const int64_t ub  = unit_bytes(f);
    const int64_t lb_bits = lane_bits(f);
    const int B = static_cast<int>(f.bits);
    const bool tr = is_trellis(f.kind);
    const uint32_t run_tiles = tr ? (1u << (f.lrun - 4u)) : 1u;
    const uint32_t rp = tr ? ((static_cast<uint32_t>(rt) % run_tiles == 0u)
                              ? (static_cast<uint32_t>(rt) + run_tiles - 1u)
                              : (static_cast<uint32_t>(rt) - 1u)) : 0u;

    const uint8_t* aux_ptr = W + aux_off(f, N, K);
    const uint32_t madA = (f.kind == kTrellisMad) ? (reinterpret_cast<const uint32_t*>(aux_ptr)[0] & 0xFFFFFFu) : 0u;
    const uint32_t madB = (f.kind == kTrellisMad) ? reinterpret_cast<const uint32_t*>(aux_ptr)[1] : 0u;
    const int8_t*  tab  = reinterpret_cast<const int8_t*>(aux_ptr);
    const uint32_t lmask = (f.L >= 32u) ? 0xFFFFFFFFu : ((1u << f.L) - 1u);
    const uint32_t bmask = (B >= 32) ? 0xFFFFFFFFu : ((1u << B) - 1u);

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    for (int64_t kb = wid; kb < nkb; kb += kWarps) {
        int32_t a4[BM];
        float   as[BM];
        const int64_t k_col = kb * 128 + 4 * lane;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                a4[m] = bw_load_a4(A, av, m0 + m, K, k_col, a_contig);
                as[m] = bw::ld_dt(asv.dtype, As, bw::rowoff(asv, m0 + m, nkb) + kb * bw::laststride(asv));
            } else {
                a4[m] = 0;
                as[m] = 0.0f;
            }
        }

        float row_wscale = 1.0f;
        float row_ratio  = 1.0f;
        uint8_t row_zero = 0;
        if (lane < 16) {
            const int64_t r_glob = rt * 16 + lane;
            row_wscale = iqr_fold_scale_f32(S, f, N, nkb, r_glob, kb);
            if (f.lrb != 0) row_ratio = iqr_rb_ratio(S, f, N, nkb, r_glob, kb);
            if (f.kind == kZero) row_zero = aux_ptr[tile_major(r_glob, kb, nkb)];
        }

        const uint64_t u_bit  = static_cast<uint64_t>((rt * nkb + kb) * ub) * 8ull
                              + static_cast<uint64_t>(lane) * static_cast<uint64_t>(lb_bits);
        const uint64_t up_bit = tr ? (static_cast<uint64_t>((static_cast<int64_t>(rp) * nkb + kb) * ub) * 8ull
                                      + static_cast<uint64_t>(lane) * static_cast<uint64_t>(lb_bits)) : 0ull;

        for (int q = 0; q < 16; ++q) {
            const int r = tr ? (15 - q) : q;
            int32_t w4 = 0;

            if (tr) {
                const float rq = (f.lrb != 0) ? __shfl_sync(0xffffffffu, row_ratio, r) : 1.0f;
                int32_t tv[4];
                const int cb = 16 * B;
                for (int e = 0; e < 4; ++e) {
                    const int col_off = e * cb;
                    const int pos_in_col = q * B;
                    const int rem = cb - pos_in_col;
                    uint32_t st = 0;
                    if (rem >= static_cast<int>(f.L)) {
                        st = read_bits(W, u_bit + static_cast<uint64_t>(col_off + pos_in_col), f.L);
                    } else {
                        const uint32_t lo_b = read_bits(W, u_bit + static_cast<uint64_t>(col_off + pos_in_col),
                                                        static_cast<uint32_t>(rem));
                        const uint32_t hi_b = read_bits(W, up_bit + static_cast<uint64_t>(col_off),
                                                        static_cast<uint32_t>(static_cast<int>(f.L) - rem));
                        st = (lo_b | (hi_b << rem)) & lmask;
                    }
                    int32_t val = (f.kind == kTrellisMad)
                        ? __dp4a(static_cast<int32_t>((st * madA + madB) & 0x3F3F3F3Fu), 0x01010101, -126)
                        : static_cast<int32_t>(tab[st]);
                    if (f.lrb != 0) val = static_cast<int32_t>(rintf(static_cast<float>(val) * rq));
                    tv[e] = val;
                }
                w4 = static_cast<int32_t>(bw_pack4_i8(tv[0], tv[1], tv[2], tv[3]));
            } else if (f.kind == kGrid) {
                const int V   = 1 << f.lv;
                const int per = 4 >> f.lv;
                int32_t tv[4];
                for (int e = 0; e < per; ++e) {
                    const uint32_t code = read_bits(W, u_bit + static_cast<uint64_t>((r * per + e) * B),
                                                    static_cast<uint32_t>(B));
                    for (int j = 0; j < V; ++j)
                        tv[e * V + j] = static_cast<int32_t>(tab[code * V + j]);
                }
                w4 = static_cast<int32_t>(bw_pack4_i8(tv[0], tv[1], tv[2], tv[3]));
            } else {
                const int32_t z = (f.kind == kZero)
                    ? static_cast<int32_t>(__shfl_sync(0xffffffffu, static_cast<int>(row_zero), r)) : 0;
                int32_t tv[4];
                for (int e = 0; e < 4; ++e) {
                    const uint32_t code = read_bits(W, u_bit + static_cast<uint64_t>((r * 4 + e) * B),
                                                    static_cast<uint32_t>(B)) & bmask;
                    if (f.kind == kSigned) {
                        tv[e] = static_cast<int32_t>(code << (32 - B)) >> (32 - B);
                    } else if (f.kind == kTable) {
                        tv[e] = static_cast<int32_t>(tab[code]);
                    } else {
                        tv[e] = static_cast<int32_t>(code) - z;
                    }
                }
                w4 = static_cast<int32_t>(bw_pack4_i8(tv[0], tv[1], tv[2], tv[3]));
            }

#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const int32_t dot = bw_warp_sum_i32(__dp4a(w4, a4[m], 0));
                if (lane == r) {
                    acc[m] += static_cast<float>(dot) * (as[m] * row_wscale);
                }
            }
        }
    }

    __shared__ float smem[kWarps][BM][17];
    if (lane < 16) {
#pragma unroll
        for (int m = 0; m < BM; ++m) smem[wid][m][lane] = acc[m];
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int64_t r_glob = rt * 16 + lane;
        const float rscale = (f.scale == kRowF32) ? reinterpret_cast<const float*>(S)[r_glob] : 1.0f;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                float sum = smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane];
                sum *= rscale;
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + r_glob * bw::laststride(yv), sum);
            }
        }
    }
}

template <int B, int L, int SC, int LRB>
void launch_iqr_mad_bm(const int8_t* A, const bw::TensorView& av,
                       const void* As, const bw::TensorView& asv,
                       const uint8_t* W, const uint8_t* S,
                       void* Y, const bw::TensorView& yv,
                       int64_t M, int64_t N, int64_t K,
                       uint32_t run_tiles, bool a_contig, cudaStream_t stream) {
    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_iqr_mad_kernel<B, L, SC, LRB, BM><<<grid, 128, 0, stream>>>(
            A, av, As, asv, W, S, Y, yv, M, N, K, run_tiles, a_contig);
    };
    if (M <= 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else if (M <= 8) go(std::integral_constant<int, 8>{});
    else             go(std::integral_constant<int, 16>{});
}

/* ================================================================== 3. INT8 block / IQ8R GEMM */

/* 8 lanes per output row, 4 output rows per warp, 16 output rows per 128-thread block.
 * Each lane loads 16 contiguous int8 codes (int4 = 4 dwords -> 4x __dp4a) per 128-K chunk.
 * Zero shared memory, zero __syncthreads(), pure L1/L2 coalesced 128-bit traffic. */
template <int BM>
__global__ void bw_gemm_i8a8_kernel(const int8_t* __restrict__ A, bw::TensorView av,
                                    const void* __restrict__ As, bw::TensorView asv,
                                    const int8_t* __restrict__ W,
                                    const uint16_t* __restrict__ Ws,
                                    void* __restrict__ Y, bw::TensorView yv,
                                    int64_t M, int64_t N, int64_t K, int64_t group,
                                    bool a_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / group;
    const int64_t chunks = group / 128;  /* 1 for group=128, 2 for IQ8R group=256 */
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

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

        for (int64_t ch = 0; ch < chunks; ++ch) {
            const int64_t k_off = gi * group + ch * 128 + sub * 16;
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
                    gsum[m] = __dp4a(wv.x, av4.x, gsum[m]);
                    gsum[m] = __dp4a(wv.y, av4.y, gsum[m]);
                    gsum[m] = __dp4a(wv.z, av4.z, gsum[m]);
                    gsum[m] = __dp4a(wv.w, av4.w, gsum[m]);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const int32_t dot = bw_sub8_sum_i32(gsum[m]);
                if (sub == 0) {
                    const float asc = bw::ld_dt(asv.dtype, As,
                                                bw::rowoff(asv, m0 + m, ng) + gi * bw::laststride(asv));
                    acc[m] += static_cast<float>(dot) * (asc * wsc);
                }
            }
        }
    }

    if (sub == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * bw::laststride(yv), acc[m]);
            }
        }
    }
}

/* ================================================================== 4. DFlash2 w2a8 & w8a8 GEMM */

__device__ __forceinline__ int32_t bw_unpack_u2_byte(uint32_t b) {
    return static_cast<int32_t>((b & 3u)
                              | (((b >> 2) & 3u) << 8)
                              | (((b >> 4) & 3u) << 16)
                              | (((b >> 6) & 3u) << 24));
}

template <int BM>
__global__ void bw_gemm_w2a8_kernel(const int8_t* __restrict__ A, bw::TensorView av,
                                    const void* __restrict__ As, bw::TensorView asv,
                                    const uint8_t* __restrict__ W,
                                    const uint32_t* __restrict__ Wsz,
                                    const void* __restrict__ Asum, bw::TensorView asumv,
                                    void* __restrict__ Y, bw::TensorView yv,
                                    int64_t M, int64_t N, int64_t K, int64_t mpad,
                                    bool a_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / 128;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint32_t* w_row   = reinterpret_cast<const uint32_t*>(W + row_n * (K / 4));
    const uint32_t* wsz_row = Wsz + row_n * ng;

    for (int64_t gi = 0; gi < ng; ++gi) {
        /* 8 lanes * 4 bytes = 32 bytes = 128 u2 codes per group (in i8_step_pos order). */
        const uint32_t pack = w_row[gi * 8 + sub];
        const int32_t w0 = bw_unpack_u2_byte(pack & 0xFFu);
        const int32_t w1 = bw_unpack_u2_byte((pack >> 8) & 0xFFu);
        const int32_t w2 = bw_unpack_u2_byte((pack >> 16) & 0xFFu);
        const int32_t w3 = bw_unpack_u2_byte((pack >> 24) & 0xFFu);
        const int64_t k_off = gi * 128 + sub * 16;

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
                const int32_t dot = bw_sub8_sum_i32(s);
                if (sub == 0) {
                    const float as_g = bw::ld_dt(asumv.dtype, Asum, bw::offlin(asumv, gi * mpad + (m0 + m)));
                    acc[m] += (static_cast<float>(dot) - zero * as_g) * wsc;
                }
            }
        }
    }

    if (sub == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const float asc = bw::ld_dt(asv.dtype, As, bw::rowoff(asv, m0 + m, 1));
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * bw::laststride(yv), acc[m] * asc);
            }
        }
    }
}

template <int BM>
__global__ void bw_gemm_w8a8_kernel(const int8_t* __restrict__ A, bw::TensorView av,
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
                const int32_t dot = bw_sub8_sum_i32(s);
                if (sub == 0) acc[m] += static_cast<float>(dot) * wsc;
            }
        }
    }

    if (sub == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const float asc = bw::ld_dt(asv.dtype, As, bw::rowoff(asv, m0 + m, 1));
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * bw::laststride(yv), acc[m] * asc);
            }
        }
    }
}

/* ================================================================== 5. INT8 logits_gemm */

template <int BM>
__global__ void bw_logits_gemm_i8_kernel(const void* __restrict__ X, bw::TensorView xv,
                                         const uint8_t* __restrict__ W,
                                         float* __restrict__ Y, bw::TensorView yv,
                                         int64_t M, int64_t NV, int64_t K) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= NV || m0 >= M) return;

    const int64_t nkb    = K / 128;
    const int64_t stride = lm_row_bytes(K);
    const uint8_t*  w_base  = W + row_n * stride;
    const uint16_t* ws_base = reinterpret_cast<const uint16_t*>(w_base + K);
    const int64_t   m_live  = ((M - m0) < BM) ? (M - m0) : BM;

    const bool fast_bf16 = (xv.dtype == RAD_BF16 && bw::laststride(xv) == 1);

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int64_t kb = 0; kb < nkb; ++kb) {
        const float sc = bw::bf16_to_f32(ws_base[kb]);
        const int64_t k_off = kb * 128 + sub * 16;
        /* Vectorized 128-bit load of 16 int8 weight codes. */
        const int4 wv = *reinterpret_cast<const int4*>(w_base + k_off);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                float p = 0.0f;
                const int64_t xb = bw::rowoff(xv, m0 + m, K);
                if (fast_bf16) {
                    const uint16_t* xp = static_cast<const uint16_t*>(X) + xb + k_off;
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        p += bw::bf16_to_f32(xp[j]) * static_cast<float>(wb[j]);
                } else {
                    const int64_t xs = bw::laststride(xv);
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        p += bw::ld_dt(xv.dtype, X, xb + (k_off + j) * xs) * static_cast<float>(wb[j]);
                }
                const float gsum = bw_sub8_sum_f32(p);
                if (sub == 0) acc[m] += gsum * sc;
            }
        }
    }

    if (sub == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                Y[bw::rowoff(yv, m0 + m, NV) + row_n * bw::laststride(yv)] = acc[m];
            }
        }
    }
}

}  /* namespace */

/* ================================================================== C ABI launch shims */

extern "C" int bw_rad_dequant_w4(const RadArgs* a, RadStream s) {
    const RadTensor* wq = rad_arg_in(a, 0);
    const RadTensor* ws = rad_arg_in(a, 1);
    const RadTensor* y  = rad_arg_in(a, 2);
    if (!wq || !ws || !y) return RAD_E_INVAL;
    const int64_t N     = rad_args_geti_or(a, "N", y->rank >= 2 ? y->shape[0] : 0);
    const int64_t K     = rad_args_geti_or(a, "K", y->rank >= 2 ? y->shape[1] : 0);
    const int64_t group = rad_args_geti_or(a, "group", 128);
    const int     twos  = static_cast<int>(rad_args_geti_or(a, "twos", 1));
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 64) != 0 || group < 1 || (K % group) != 0)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(y) < N * K) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dequant_w4");
    const int64_t total_words = (N * K) / 8;
    const unsigned grid = static_cast<unsigned>((total_words + 255) / 256);
    bw_dequant_w4_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const uint32_t*>(wq->data),
        static_cast<const uint32_t*>(ws->data),
        y->data, bw::make_view(y), N, K, group, twos);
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
    if (!is_weight_dtype(W->dtype) || !is_scale_dtype(S->dtype)) return RAD_E_DTYPE;
    const uint32_t fw = W->dtype & kWordMask;
    if (fw != (S->dtype & kWordMask) || !built(fw)) return RAD_E_DTYPE;

    const int64_t N = rad_args_geti_or(a, "N", rad_tensor_lastdim(Y));
    const int64_t K = rad_args_geti_or(a, "K", rad_tensor_lastdim(A));
    const int64_t M = bw::tensor_rows_for(Y, N);
    if (M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (rad_tensor_numel(A) < M * K || rad_tensor_numel(As) < M * (K / 128)) return RAD_E_SHAPE;

    const Form f = form(fw);
    const uint32_t run_tiles = is_trellis(f.kind) ? (1u << (f.lrun - 4u)) : 1u;
    const bw::TensorView av  = bw::make_view(A);
    const bw::TensorView asv = bw::make_view(As);
    const bw::TensorView yv  = bw::make_view(Y);
    const bool a_contig = (A->rank == 2 && A->stride[1] == 1 && (A->stride[0] % 4) == 0 &&
                           (reinterpret_cast<uintptr_t>(A->data) & 3u) == 0);
    const int8_t*  Ap = static_cast<const int8_t*>(A->data);
    const uint8_t* Wp = static_cast<const uint8_t*>(W->data);
    const uint8_t* Sp = static_cast<const uint8_t*>(S->data);
    cudaStream_t stream = bw::to_cuda_stream(s);

    bw::drain_stale_error("bw_gemm_iqr");

    /* Fast compile-time specialized dispatch for Ripple-65B / IQR-V4 TrellisMad forms. */
    if (f.kind == kTrellisMad && f.lrb == 0 && f.scale == kRowF32) {
        if (f.bits == 2 && f.L == 15) {
            launch_iqr_mad_bm<2, 15, kRowF32, 0>(Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, run_tiles, a_contig, stream);
            return bw::check_cuda(cudaGetLastError());
        }
        if (f.bits == 2 && f.L == 16) {
            launch_iqr_mad_bm<2, 16, kRowF32, 0>(Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, run_tiles, a_contig, stream);
            return bw::check_cuda(cudaGetLastError());
        }
        if (f.bits == 3 && f.L == 16) {
            launch_iqr_mad_bm<3, 16, kRowF32, 0>(Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, run_tiles, a_contig, stream);
            return bw::check_cuda(cudaGetLastError());
        }
        if (f.bits == 4 && f.L == 16) {
            launch_iqr_mad_bm<4, 16, kRowF32, 0>(Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, run_tiles, a_contig, stream);
            return bw::check_cuda(cudaGetLastError());
        }
        if (f.bits == 5 && f.L == 16) {
            launch_iqr_mad_bm<5, 16, kRowF32, 0>(Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, run_tiles, a_contig, stream);
            return bw::check_cuda(cudaGetLastError());
        }
        if (f.bits == 6 && f.L == 16) {
            launch_iqr_mad_bm<6, 16, kRowF32, 0>(Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, run_tiles, a_contig, stream);
            return bw::check_cuda(cudaGetLastError());
        }
        if (f.bits == 7 && f.L == 16) {
            launch_iqr_mad_bm<7, 16, kRowF32, 0>(Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, run_tiles, a_contig, stream);
            return bw::check_cuda(cudaGetLastError());
        }
    }

    auto launch_gen = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_iqr_generic_kernel<BM><<<grid, 128, 0, stream>>>(
            Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, fw, a_contig);
    };
    if (M <= 1)      launch_gen(std::integral_constant<int, 1>{});
    else if (M <= 4) launch_gen(std::integral_constant<int, 4>{});
    else             launch_gen(std::integral_constant<int, 8>{});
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

    const int64_t N = rad_args_geti_or(a, "N", rad_tensor_lastdim(Y));
    const int64_t K = rad_args_geti_or(a, "K", rad_tensor_lastdim(A));
    const int64_t G = rad_args_geti_or(a, "group", 128);
    const int64_t M = bw::tensor_rows_for(Y, N);
    if (M <= 0 || N <= 0 || K <= 0 || (G != 128 && G != 256) || (N % 16) != 0 || (K % G) != 0)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(A) < M * K || rad_tensor_numel(As) < M * (K / G) ||
        rad_tensor_numel(W) < N * K || rad_tensor_numel(Ws) < N * (K / G))
        return RAD_E_SHAPE;

    const bool a_contig = (A->rank == 2 && A->stride[1] == 1 && (A->stride[0] % 16) == 0 &&
                           (reinterpret_cast<uintptr_t>(A->data) & 15u) == 0);
    const bw::TensorView av  = bw::make_view(A);
    const bw::TensorView asv = bw::make_view(As);
    const bw::TensorView yv  = bw::make_view(Y);
    cudaStream_t stream = bw::to_cuda_stream(s);

    bw::drain_stale_error("bw_gemm_i8a8");
    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_i8a8_kernel<BM><<<grid, 128, 0, stream>>>(
            static_cast<const int8_t*>(A->data), av, As->data, asv,
            static_cast<const int8_t*>(W->data), static_cast<const uint16_t*>(Ws->data),
            Y->data, yv, M, N, K, G, a_contig);
    };
    if (M <= 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else             go(std::integral_constant<int, 8>{});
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

    const int64_t N = rad_args_geti_or(a, "N", rad_tensor_lastdim(Y));
    const int64_t K = rad_args_geti_or(a, "K", rad_tensor_lastdim(A));
    const int64_t G = rad_args_geti_or(a, "group", 128);
    const int64_t M = bw::tensor_rows_for(Y, N);
    if (M <= 0 || N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0)
        return RAD_E_SHAPE;
    const int64_t mpad = ((M + 15) / 16) * 16;
    if (rad_tensor_numel(A) < M * K || rad_tensor_numel(As) < M ||
        rad_tensor_numel(Asum) < (K / 128) * mpad)
        return RAD_E_SHAPE;

    const bool a_contig = (A->rank == 2 && A->stride[1] == 1 && (A->stride[0] % 16) == 0 &&
                           (reinterpret_cast<uintptr_t>(A->data) & 15u) == 0);
    const bw::TensorView av    = bw::make_view(A);
    const bw::TensorView asv   = bw::make_view(As);
    const bw::TensorView asumv = bw::make_view(Asum);
    const bw::TensorView yv    = bw::make_view(Y);
    cudaStream_t stream = bw::to_cuda_stream(s);

    bw::drain_stale_error("bw_gemm_w2a8");
    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_w2a8_kernel<BM><<<grid, 128, 0, stream>>>(
            static_cast<const int8_t*>(A->data), av, As->data, asv,
            static_cast<const uint8_t*>(W->data), static_cast<const uint32_t*>(Wsz->data),
            Asum->data, asumv, Y->data, yv, M, N, K, mpad, a_contig);
    };
    if (M <= 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else             go(std::integral_constant<int, 8>{});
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

    const int64_t N = rad_args_geti_or(a, "N", rad_tensor_lastdim(Y));
    const int64_t K = rad_args_geti_or(a, "K", rad_tensor_lastdim(A));
    const int64_t G = rad_args_geti_or(a, "group", 128);
    const int64_t M = bw::tensor_rows_for(Y, N);
    if (M <= 0 || N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(A) < M * K || rad_tensor_numel(As) < M) return RAD_E_SHAPE;

    const bool a_contig = (A->rank == 2 && A->stride[1] == 1 && (A->stride[0] % 16) == 0 &&
                           (reinterpret_cast<uintptr_t>(A->data) & 15u) == 0);
    const bw::TensorView av  = bw::make_view(A);
    const bw::TensorView asv = bw::make_view(As);
    const bw::TensorView yv  = bw::make_view(Y);
    cudaStream_t stream = bw::to_cuda_stream(s);

    bw::drain_stale_error("bw_gemm_w8a8");
    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_w8a8_kernel<BM><<<grid, 128, 0, stream>>>(
            static_cast<const int8_t*>(A->data), av, As->data, asv,
            static_cast<const int8_t*>(W->data), static_cast<const uint16_t*>(Ws->data),
            Y->data, yv, M, N, K, a_contig);
    };
    if (M <= 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else             go(std::integral_constant<int, 8>{});
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_logits_gemm_i8(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = rad_arg_in(a, 0);
    const RadTensor* tlm = rad_arg_in(a, 1);
    const RadTensor* tlg = rad_arg_in(a, 2);
    if (!tx || !tlm || !tlg) return RAD_E_INVAL;
    if (tlm->dtype != BW_DT_I8_LM || tlg->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t K  = rad_args_geti_or(a, "n_embd", rad_tensor_lastdim(tx));
    const int64_t NV = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(tlg));
    const int64_t M  = bw::tensor_rows_for(tlg, NV);
    if (M <= 0 || NV <= 0 || K <= 0 || (K % 128) != 0 || rad_tensor_numel(tx) < M * K)
        return RAD_E_SHAPE;

    const bw::TensorView xv = bw::make_view(tx);
    const bw::TensorView yv = bw::make_view(tlg);
    cudaStream_t stream = bw::to_cuda_stream(s);

    bw::drain_stale_error("bw_logits_gemm_i8");
    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((NV + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_logits_gemm_i8_kernel<BM><<<grid, 128, 0, stream>>>(
            tx->data, xv, static_cast<const uint8_t*>(tlm->data),
            static_cast<float*>(tlg->data), yv, M, NV, K);
    };
    if (M <= 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else             go(std::integral_constant<int, 8>{});
    return bw::check_cuda(cudaGetLastError());
}
