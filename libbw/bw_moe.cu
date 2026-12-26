/* bw_moe.cu -- Blackwell (sm_120) MoE routing, scatter/gather, and grouped expert GEMMs.
 *
 * Wave B1 ops implemented here (zero host synchronization anywhere):
 *   Routers:
 *     - router_topk                 (softmax -> exact top-k, ties to lower id, optional renorm)
 *     - router_sigmoid_topk         (sigmoid + correction bias selection, unbiased scaled weights)
 *     - router_scored_topk          (sigmoid / sqrtsoftplus / softmax + correction bias)
 *     - router_sigmoid_group_topk   (DeepSeek-V3 group-limited top-2-per-group sigmoid routing)
 *     - moe_scatter                 (ZERO-scratch stable counting sort, expert_base + protect)
 *     - router_topk_scatter         (exact fused router_topk + moe_scatter)
 *     - router_gemm_topk_scatter    (warp-parallel router GEMM + opt gate GEMM + topk + scatter)
 *   Gather:
 *     - moe_gather                  (ascending-slot deterministic gather + optional folded shared)
 *   Grouped Expert GEMMs (WTAB stride[0]==0 AND stacked [E, N, K] supported):
 *     - moe_gemm                    (BF16 / F16 / F32 run-aware tiled SMEM + decode fast path)
 *     - moe_gemm_q / moe_gemm_q_mod4:
 *         * bw_rad_moe_gemm_iqr[_mod4]   (IQR-V4 TrellisMad, dp4a decode + sm_120 IMMA m16n8k32)
 *         * bw_rad_moe_gemm_i8a8[_mod4]  (INT8 / IQ8R block-scaled, dp4a + sm_120 IMMA m16n8k32)
 *         * bw_rad_moe_gemm_w4a8         (INT4 nibble weights + BF16 scales, i8 or E4M3 act)
 *         * bw_rad_moe_gemm_fp8[_mod4]   (E4M3 weights + 128x128 scales, native sm_120 FP8 MMA m16n8k32)
 */
#include "bw_common.cuh"
#include "bw_iqr.h"
#include "bw_iqr_common.cuh"
#include "bw_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <cstring>

namespace {

using namespace bw_iqr;

constexpr int kMaxRouterExpert = 512;
constexpr int kMaxProtect      = 8;
constexpr int kScatterTile     = 1024;
constexpr int kGatherSelfT     = 512;
constexpr int kGatherSlots     = 64;

struct BwProtect {
    uint32_t n;
    int32_t  e[kMaxProtect];
};
static_assert(sizeof(BwProtect) == 4 + 4 * kMaxProtect,
              "BwProtect must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwProtect>::value,
              "BwProtect must be trivially copyable");

__device__ __forceinline__ int32_t bw_sort_place(int32_t e, int32_t n_expert, const BwProtect& p) {
    int32_t below = 0;
#pragma unroll
    for (uint32_t j = 0; j < kMaxProtect; ++j) {
        if (j >= p.n) break;
        if (p.e[j] == e)
            return n_expert - static_cast<int32_t>(p.n) + static_cast<int32_t>(j);
        below += (p.e[j] < e) ? 1 : 0;
    }
    return e - below;
}

static int parse_protect(const char* s, int64_t n_expert, BwProtect* p) {
    *p = BwProtect{};
    if (!s || !*s) return RAD_OK;
    int64_t prev = -1;
    while (*s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v <= prev || v >= n_expert || p->n >= kMaxProtect)
            return RAD_E_SHAPE;
        p->e[p->n++] = static_cast<int32_t>(v);
        prev = v;
        s = end;
        if (*s == ',') ++s;
        else if (*s) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

/* Verbatim port of libref/ref_gemm.h:82-95 grid_block for partial-last-block FP8 scale grids. */
static inline int64_t bw_grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return (ext + b - 1) / b == blocks ? b : lo;
}

__device__ __forceinline__ float bw_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bw_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ int32_t bw_dp4a_s32(int32_t a, int32_t b, int32_t c) {
    return bw_iqr_dev::dp4a_s32(a, b, c);
}

__device__ __forceinline__ int32_t bw_dp4a_u32_s32(uint32_t a, int32_t b, int32_t c) {
    return bw_iqr_dev::dp4a_u32_s32(a, b, c);
}

__device__ __forceinline__ void bw_mma_s8_m16n8k32(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    bw_iqr_dev::mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void bw_mma_e4m3_m16n8k32(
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

__device__ __forceinline__ void bw_e4m3x4_to_f32x4(uint32_t p4, float& f0, float& f1, float& f2, float& f3) {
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

/* Warp-level argmax returning (best_val, best_idx) with ties broken to lower idx; NaN never wins. */
__device__ __forceinline__ void warp_argmax(float& val, int32_t& idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (oi >= 0 && (idx < 0 || ov > val || (ov == val && oi < idx))) {
            val = ov;
            idx = oi;
        }
    }
    val = __shfl_sync(0xFFFFFFFFu, val, 0);
    idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ int32_t warp_incl_scan_i32(int32_t x, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) x += n;
    }
    return x;
}

/* Resolve an expert's data pointer from either a RAD_OPD_WTAB device pointer table (stride0 == 0)
 * or a stacked 3D buffer (stride0 > 0, in bytes). Null-safe for optional scale tables. */
__device__ __forceinline__ const uint8_t* wtab_ptr(const void* tab, size_t stride0_bytes, int64_t idx) {
    if (!tab) return nullptr;
    if (stride0_bytes == 0) {
        const void* const* ptrs = reinterpret_cast<const void* const*>(tab);
        return reinterpret_cast<const uint8_t*>(ptrs[idx]);
    }
    return reinterpret_cast<const uint8_t*>(tab) + static_cast<size_t>(idx) * stride0_bytes;
}

__device__ __forceinline__ int32_t find_expert(const void* off, const bw::TensorView& offv,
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

/* ================================================================== 1. Routers */

/* 1a. router_topk: 1 warp per row (4 warps / 128 threads per CTA). */
__global__ void bw_router_topk_kernel(const void* lg, bw::TensorView lgv,
                                      void* ids, bw::TensorView idv,
                                      void* w, bw::TensorView wv,
                                      int64_t M, int64_t n_expert, int64_t top_k, int norm) {
    const int64_t m = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (m >= M) return;

    const int64_t lb = bw::rowoff(lgv, m, n_expert), ls = bw::laststride(lgv);
    const int64_t ib = bw::rowoff(idv, m, top_k),    is = bw::laststride(idv);
    const int64_t wb = bw::rowoff(wv, m, top_k),     ws = bw::laststride(wv);

    float lmax = -INFINITY;
    for (int64_t e = lane; e < n_expert; e += 32) {
        const float v = bw::ld_dt(lgv.dtype, lg, lb + e * ls);
        if (v > lmax) lmax = v;
    }
    const float mx = bw::warp_max_f32(lmax);

    float lsum = 0.0f;
    for (int64_t e = lane; e < n_expert; e += 32) {
        const float v = bw::ld_dt(lgv.dtype, lg, lb + e * ls);
        lsum += expf(v - mx);
    }
    const float sum = bw::warp_sum_f32(lsum);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    /* Select top_k by logit (exact tie-break to lower expert id; matches ref topk_next).
     * Keep up to 512 picks in per-lane registers so we store ids/w ONCE in FP32 with zero
     * intra-warp global RAW race and zero BF16/F16 double-rounding. */
    int32_t kept_id[16];
    float   kept_sc[16];
    float pv = INFINITY;
    int32_t pi = -1;
    int64_t kept = 0;
    float wsum = 0.0f;

    for (int64_t r = 0; r < top_k; ++r) {
        float bv = -INFINITY;
        int32_t bi = -1;
        for (int64_t e = lane; e < n_expert; e += 32) {
            const float v = bw::ld_dt(lgv.dtype, lg, lb + e * ls);
            const bool below_prev = (pi < 0) ? true : (v < pv || (v == pv && static_cast<int32_t>(e) > pi));
            if (below_prev && !isnan(v)) {
                if (bi < 0 || v > bv || (v == bv && static_cast<int32_t>(e) < bi)) {
                    bv = v;
                    bi = static_cast<int32_t>(e);
                }
            }
        }
        warp_argmax(bv, bi);
        if (bi < 0) break;
        pv = bv;
        pi = bi;
        const float p = expf(bv - mx) * inv;
        wsum += p;
        if (r < 512) {
            if ((r & 31) == lane) {
                kept_id[r >> 5] = bi;
                kept_sc[r >> 5] = p;
            }
        } else if ((r & 31) == lane) {
            /* Same owning lane writes and later normalizes r >= 512 -> zero cross-lane RAW race! */
            bw::st_int(idv.dtype, ids, ib + r * is, bi);
            bw::st_dt(wv.dtype, w, wb + r * ws, p);
        }
        ++kept;
    }

    const float mult = (norm && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
    const int64_t reg_kept = (kept < 512) ? kept : 512;
    for (int64_t r = lane; r < reg_kept; r += 32) {
        bw::st_int(idv.dtype, ids, ib + r * is, kept_id[r >> 5]);
        bw::st_dt(wv.dtype, w, wb + r * ws, kept_sc[r >> 5] * mult);
    }
    if (kept > 512 && norm && wsum > 0.0f) {
        for (int64_t r = 512 + lane; r < kept; r += 32) {
            const int64_t off = wb + r * ws;
            bw::st_dt(wv.dtype, w, off, bw::ld_dt(wv.dtype, w, off) * mult);
        }
    }
    for (int64_t r = kept + lane; r < top_k; r += 32) {
        bw::st_int(idv.dtype, ids, ib + r * is, -1);
        bw::st_dt(wv.dtype, w, wb + r * ws, 0.0f);
    }
}

/* 1b. router_sigmoid_topk / router_scored_topk: score_mode 0=sigmoid, 1=sqrtsoftplus, 2=softmax, 3=sigmoid_logit. */
__global__ void bw_router_scored_topk_kernel(const void* lg, bw::TensorView lgv,
                                             const void* bias, bw::TensorView bv,
                                             void* ids, bw::TensorView idv,
                                             void* w, bw::TensorView wv,
                                             int64_t M, int64_t ne, int64_t top_k,
                                             float scale, int norm, int score_mode) {
    const int64_t m = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (m >= M) return;

    const int64_t lb = bw::rowoff(lgv, m, ne), ls = bw::laststride(lgv);
    const int64_t bs = bw::laststride(bv);
    const int64_t ib = bw::rowoff(idv, m, top_k), is = bw::laststride(idv);
    const int64_t wb = bw::rowoff(wv, m, top_k),  ws = bw::laststride(wv);

    float mx = -INFINITY, inv_den = 1.0f;
    if (score_mode == 2) {
        float lmax = -INFINITY;
        for (int64_t e = lane; e < ne; e += 32) {
            const float v = bw::ld_dt(lgv.dtype, lg, lb + e * ls);
            if (v > lmax) lmax = v;
        }
        mx = bw::warp_max_f32(lmax);
        float lsum = 0.0f;
        for (int64_t e = lane; e < ne; e += 32)
            lsum += expf(bw::ld_dt(lgv.dtype, lg, lb + e * ls) - mx);
        const float den = bw::warp_sum_f32(lsum);
        inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    }

    /* Cache per-lane scores & biased selection values in registers (ne <= 512 -> <= 16 per lane). */
    float sc_reg[16];
    float sel_reg[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int64_t e = lane + t * 32;
        if (e < ne) {
            const float l = bw::ld_dt(lgv.dtype, lg, lb + e * ls);
            float sc = 0.0f;
            if (score_mode == 0 || score_mode == 3) sc = bw_sigmoid(l);
            else if (score_mode == 1)               sc = sqrtf(bw_softplus(l));
            else                                    sc = expf(l - mx) * inv_den;
            sc_reg[t]  = sc;
            const float rank_base = (score_mode == 3) ? l : sc;
            sel_reg[t] = rank_base + bw::ld_dt(bv.dtype, bias, e * bs);
        } else {
            sc_reg[t]  = 0.0f;
            sel_reg[t] = -INFINITY;
        }
    }

    int32_t kept_id[16];
    float   kept_sc[16];
    int64_t kept = 0;
    float chosen_sum = 0.0f;
    for (int64_t r = 0; r < top_k; ++r) {
        float bv_l = -INFINITY;
        int32_t bi_l = -1;
        int best_t = -1;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int64_t e = lane + t * 32;
            if (e < ne && sel_reg[t] > -INFINITY) {
                if (bi_l < 0 || sel_reg[t] > bv_l) {
                    bv_l = sel_reg[t];
                    bi_l = static_cast<int32_t>(e);
                    best_t = t;
                }
            }
        }
        float bv_g = bv_l;
        int32_t bi_g = bi_l;
        warp_argmax(bv_g, bi_g);
        if (bi_g < 0) break;

        float picked_sc = 0.0f;
        if (bi_g == bi_l && best_t >= 0) {
            picked_sc = sc_reg[best_t];
            sel_reg[best_t] = -INFINITY;
        }
        picked_sc = __shfl_sync(0xFFFFFFFFu, picked_sc, bi_g & 31);
        chosen_sum += picked_sc;
        if ((r & 31) == lane) {
            kept_id[r >> 5] = bi_g;
            kept_sc[r >> 5] = picked_sc;
        }
        ++kept;
    }

    const float mult = norm ? (scale / (chosen_sum + 1e-20f)) : scale;
    for (int64_t r = lane; r < top_k; r += 32) {
        if (r < kept) {
            bw::st_int(idv.dtype, ids, ib + r * is, kept_id[r >> 5]);
            bw::st_dt(wv.dtype, w, wb + r * ws, kept_sc[r >> 5] * mult);
        } else {
            bw::st_int(idv.dtype, ids, ib + r * is, -1);
            bw::st_dt(wv.dtype, w, wb + r * ws, 0.0f);
        }
    }
}

/* 1c. router_sigmoid_group_topk: 1 warp per row (ne <= 512). */
__global__ void bw_router_sigmoid_group_topk_kernel(const void* lg, bw::TensorView lgv,
                                                    const void* bias, bw::TensorView bv,
                                                    void* ids, bw::TensorView idv,
                                                    void* w, bw::TensorView wv,
                                                    int64_t M, int64_t ne, int64_t top_k,
                                                    int64_t ng, int64_t kg,
                                                    float scale, int norm) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid   = threadIdx.x;
    if (m >= M) return;

    __shared__ float s_sc[kMaxRouterExpert];
    __shared__ float s_sel[kMaxRouterExpert];
    __shared__ float s_gs[kMaxRouterExpert];
    __shared__ uint8_t s_keep[kMaxRouterExpert];
    __shared__ float s_chosen[kMaxRouterExpert];
    __shared__ int32_t s_idx[kMaxRouterExpert];

    const int64_t lb = bw::rowoff(lgv, m, ne), ls = bw::laststride(lgv);
    const int64_t bs = bw::laststride(bv);
    const int64_t gsz = ne / ng;

    for (int64_t e = tid; e < ne; e += blockDim.x) {
        const float sc = bw_sigmoid(bw::ld_dt(lgv.dtype, lg, lb + e * ls));
        s_sc[e]   = sc;
        s_sel[e]  = sc + bw::ld_dt(bv.dtype, bias, e * bs);
        s_keep[e] = 0;
    }
    __syncthreads();

    for (int64_t gi = tid; gi < ng; gi += blockDim.x) {
        float t0 = -INFINITY, t1 = -INFINITY;
        for (int64_t e = gi * gsz; e < (gi + 1) * gsz; ++e) {
            const float v = s_sel[e];
            if (v > t0)      { t1 = t0; t0 = v; }
            else if (v > t1) { t1 = v; }
        }
        s_gs[gi] = t0 + t1;
    }
    __syncthreads();

    if (tid == 0) {
        for (int64_t j = 0; j < kg; ++j) {
            int64_t best = -1;
            for (int64_t gi = 0; gi < ng; ++gi) {
                if (s_gs[gi] > -INFINITY && (best < 0 || s_gs[gi] > s_gs[best]))
                    best = gi;
            }
            if (best < 0) break;
            for (int64_t e = best * gsz; e < (best + 1) * gsz; ++e) s_keep[e] = 1;
            s_gs[best] = -INFINITY;
        }
        const int64_t ib = bw::rowoff(idv, m, top_k), is = bw::laststride(idv);
        const int64_t wb = bw::rowoff(wv, m, top_k),  ws = bw::laststride(wv);
        int64_t kept = 0;
        float sum = 0.0f;
        for (int64_t r = 0; r < top_k; ++r) {
            int64_t best = -1;
            for (int64_t e = 0; e < ne; ++e) {
                if (s_keep[e] && s_sel[e] > -INFINITY && (best < 0 || s_sel[e] > s_sel[best]))
                    best = e;
            }
            if (best < 0) break;
            s_idx[kept]    = static_cast<int32_t>(best);
            s_chosen[kept] = s_sc[best];
            sum += s_sc[best];
            s_sel[best] = -INFINITY;
            ++kept;
        }
        const float mult = norm ? (scale / (sum + 1e-20f)) : scale;
        for (int64_t r = 0; r < top_k; ++r) {
            if (r < kept) {
                bw::st_int(idv.dtype, ids, ib + r * is, s_idx[r]);
                bw::st_dt(wv.dtype, w, wb + r * ws, s_chosen[r] * mult);
            } else {
                bw::st_int(idv.dtype, ids, ib + r * is, -1);
                bw::st_dt(wv.dtype, w, wb + r * ws, 0.0f);
            }
        }
    }
}

/* 1d. Vectorized uint4 BF16 router GEMM (1x weight read across BM rows, 257+ CTAs across all SMs). */
template <int BM>
__global__ __launch_bounds__(128, 8) void bw_router_gemm_bf16_u4_kernel(
    const uint16_t* __restrict__ A, int64_t a_rs,
    const uint16_t* __restrict__ B, int64_t b_rs,
    const uint16_t* __restrict__ GB,
    void* __restrict__ L, bw::TensorView lv,
    void* __restrict__ G, bw::TensorView gv,
    int64_t M, int64_t N_e, int64_t K) {
    const int64_t n  = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t n_tot = N_e + (GB ? 1 : 0);
    if (n >= n_tot || m0 >= M) return;

    const int m_live = static_cast<int>((M - m0 < BM) ? (M - m0) : BM);
    const int64_t k8 = K >> 3;
    const uint4* bp = (n < N_e) ? reinterpret_cast<const uint4*>(B + n * b_rs)
                                : reinterpret_cast<const uint4*>(GB);

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int64_t i8 = threadIdx.x; i8 < k8; i8 += 128) {
        const uint4 bv = bp[i8];
        const float b0 = bw::bf16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
        const float b1 = bw::bf16_to_f32(static_cast<uint16_t>(bv.x >> 16));
        const float b2 = bw::bf16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
        const float b3 = bw::bf16_to_f32(static_cast<uint16_t>(bv.y >> 16));
        const float b4 = bw::bf16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu));
        const float b5 = bw::bf16_to_f32(static_cast<uint16_t>(bv.z >> 16));
        const float b6 = bw::bf16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu));
        const float b7 = bw::bf16_to_f32(static_cast<uint16_t>(bv.w >> 16));
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const uint4 av = reinterpret_cast<const uint4*>(A + (m0 + m) * a_rs)[i8];
                float s = acc[m];
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu)), b0, s);
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.x >> 16)),      b1, s);
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu)), b2, s);
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.y >> 16)),      b3, s);
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu)), b4, s);
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.z >> 16)),      b5, s);
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu)), b6, s);
                s = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(av.w >> 16)),      b7, s);
                acc[m] = s;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = bw::block_sum_f32<128>(acc[m]);
            if (threadIdx.x == 0) {
                if (n < N_e) {
                    bw::st_dt(lv.dtype, L, bw::rowoff(lv, m0 + m, N_e) + n * bw::laststride(lv), tot);
                } else {
                    bw::st_dt(gv.dtype, G, bw::rowoff(gv, m0 + m, 1), tot);
                }
            }
        }
    }
}

/* 1e. Fused single-CTA register-cached router_topk + 1-pass stable scatter for decode
 * (M <= 32, ne <= 512, top_k <= 16, T = M * top_k <= 256, nl <= 512).
 * Eliminates 1 kernel launch, 10x global re-reads of L, and 3-pass kScatterTile=1024 scatter! */
__global__ __launch_bounds__(256) void bw_router_topk_scatter_fused_small_kernel(
    const void* __restrict__ lg, bw::TensorView lgv,
    void* __restrict__ ids, bw::TensorView idv,
    void* __restrict__ w, bw::TensorView wv,
    void* __restrict__ sorted, bw::TensorView sv,
    void* __restrict__ off, bw::TensorView offv,
    void* __restrict__ cnt, bw::TensorView cntv,
    int64_t M, int64_t ne, int64_t nl, int64_t top_k, int norm, int64_t base, BwProtect prot) {
    constexpr int kWarps = 8;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int T    = static_cast<int>(M * top_k);

    __shared__ int32_t s_e[256];
    __shared__ int32_t s_cnt[kMaxRouterExpert];
    __shared__ int32_t s_off[kMaxRouterExpert];
    __shared__ int32_t s_wt[2][kWarps];

    const int64_t ls = bw::laststride(lgv);
    const int64_t is = bw::laststride(idv);
    const int64_t ws = bw::laststride(wv);

    /* Phase 1: Warp-per-row register-cached softmax + top-k (single global read of L!). */
    for (int64_t m = wid; m < M; m += kWarps) {
        const int64_t lb = bw::rowoff(lgv, m, ne);
        const int64_t ib = bw::rowoff(idv, m, top_k);
        const int64_t wb = bw::rowoff(wv, m, top_k);

        float lreg[16];
        float lmax = -INFINITY;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int64_t e = lane + t * 32;
            if (e < ne) {
                const float v = bw::ld_dt(lgv.dtype, lg, lb + e * ls);
                lreg[t] = v;
                if (v > lmax) lmax = v;
            } else {
                lreg[t] = -INFINITY;
            }
        }
        const float mx = bw::warp_max_f32(lmax);

        float lsum = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int64_t e = lane + t * 32;
            if (e < ne) lsum += expf(lreg[t] - mx);
        }
        const float sum = bw::warp_sum_f32(lsum);
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        uint16_t used_mask = 0u;
        int32_t kept_id = -1;
        float   kept_sc = 0.0f;
        float   wsum    = 0.0f;
        int64_t kept    = 0;

        for (int64_t r = 0; r < top_k; ++r) {
            float   bv_l = -INFINITY;
            int32_t bi_l = -1;
            int     bt_l = -1;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int64_t e = lane + t * 32;
                if (e < ne && !(used_mask & (1u << t)) && !isnan(lreg[t])) {
                    if (bi_l < 0 || lreg[t] > bv_l) {
                        bv_l = lreg[t];
                        bi_l = static_cast<int32_t>(e);
                        bt_l = t;
                    }
                }
            }
            float   bv_g = bv_l;
            int32_t bi_g = bi_l;
            warp_argmax(bv_g, bi_g);
            if (bi_g < 0) break;
            if (bi_g == bi_l && bt_l >= 0) used_mask |= static_cast<uint16_t>(1u << bt_l);
            const float p = expf(bv_g - mx) * inv;
            wsum += p;
            if (lane == static_cast<int>(r)) {
                kept_id = bi_g;
                kept_sc = p;
            }
            ++kept;
        }

        const float mult = (norm && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        if (lane < static_cast<int>(top_k)) {
            const int32_t id_out = (lane < static_cast<int>(kept)) ? kept_id : -1;
            const float   w_out  = (lane < static_cast<int>(kept)) ? (kept_sc * mult) : 0.0f;
            bw::st_int(idv.dtype, ids, ib + lane * is, id_out);
            bw::st_dt(wv.dtype, w, wb + lane * ws, w_out);
            const int64_t raw64 = static_cast<int64_t>(id_out) - base;
            s_e[m * top_k + lane] = (raw64 >= 0 && raw64 < nl)
                ? bw_sort_place(static_cast<int32_t>(raw64), static_cast<int32_t>(nl), prot)
                : -1;
        }
    }

    for (int e = tid; e < static_cast<int>(nl); e += 256) s_cnt[e] = 0;
    __syncthreads();

    /* Phase 2: 1-pass exact stable scatter from SMEM s_e[0..T-1] (zero global id reads!). */
    if (tid < T && s_e[tid] >= 0) atomicAdd(&s_cnt[s_e[tid]], 1);
    __syncthreads();

    int32_t carry = 0;
    for (int b = 0, ti = 0; b < static_cast<int>(nl); b += 256, ++ti) {
        const int e = b + tid;
        const int32_t v = (e < static_cast<int>(nl)) ? s_cnt[e] : 0;
        const int32_t x = warp_incl_scan_i32(v, lane);
        if (lane == 31) s_wt[ti][wid] = x;
        __syncthreads();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (int k = 0; k < kWarps; ++k) {
            const int32_t c = s_wt[ti][k];
            if (k < wid) below += c;
            tot += c;
        }
        if (e < static_cast<int>(nl)) {
            const int32_t o = carry + below + (x - v);
            s_off[e] = o;
            bw::st_int(offv.dtype, off, bw::offlin(offv, e), o);
            bw::st_int(cntv.dtype, cnt, bw::offlin(cntv, e), v);
        }
        carry += tot;
        __syncthreads();
    }
    if (tid == 0) bw::st_int(offv.dtype, off, bw::offlin(offv, nl), carry);
    if (tid >= carry && tid < T) bw::st_int(sv.dtype, sorted, bw::offlin(sv, tid), -1);

    if (tid < T) {
        const int32_t pl = s_e[tid];
        if (pl >= 0) {
            int32_t rank = 0;
            for (int j = 0; j < tid; ++j) {
                if (s_e[j] == pl) ++rank;
            }
            bw::st_int(sv.dtype, sorted, bw::offlin(sv, s_off[pl] + rank), static_cast<int64_t>(tid));
        }
    }
}

/* 1f. Warp-parallel router GEMM + optional shared-expert 1-col gate GEMM (generic fallback). */
__global__ void bw_router_gemm_kernel(const void* A, bw::TensorView av,
                                      const void* B, bw::TensorView bv,
                                      const void* GB, bw::TensorView gbv,
                                      void* L, bw::TensorView lv,
                                      void* G, bw::TensorView gv,
                                      int64_t M, int64_t N_e, int64_t K) {
    const int64_t n_tot = N_e + (GB ? 1 : 0);
    const int64_t widx  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    if (widx >= M * n_tot) return;

    const int64_t m = widx / n_tot;
    const int64_t n = widx % n_tot;
    const int64_t ab = bw::rowoff(av, m, K), as = bw::laststride(av);
    float acc = 0.0f;
    if (n < N_e) {
        const int64_t bb = bw::rowoff(bv, n, K), bs = bw::laststride(bv);
        for (int64_t k = lane; k < K; k += 32)
            acc = fmaf(bw::ld_dt(av.dtype, A, ab + k * as),
                       bw::ld_dt(bv.dtype, B, bb + k * bs), acc);
        acc = bw::warp_sum_f32(acc);
        if (lane == 0) bw::st_dt(lv.dtype, L, bw::rowoff(lv, m, N_e) + n * bw::laststride(lv), acc);
    } else {
        const int64_t gbb = bw::rowoff(gbv, 0, K), gbs = bw::laststride(gbv);
        for (int64_t k = lane; k < K; k += 32)
            acc = fmaf(bw::ld_dt(av.dtype, A, ab + k * as),
                       bw::ld_dt(gbv.dtype, GB, gbb + k * gbs), acc);
        acc = bw::warp_sum_f32(acc);
        if (lane == 0) bw::st_dt(gv.dtype, G, bw::rowoff(gv, m, 1), acc);
    }
}

/* ================================================================== 2. moe_scatter (ZERO scratch) */

/* Single-CTA 256-thread stable counting sort for n_expert <= 512 and ANY T (tile-batched
 * in chunks of kScatterTile=1024 so SMEM stays ~18 KB regardless of T!). */
__global__ __launch_bounds__(256) void bw_moe_scatter_fast_kernel(
    const void* ids, bw::TensorView idv,
    void* sorted, bw::TensorView sv,
    void* off, bw::TensorView offv,
    void* cnt, bw::TensorView cntv,
    int64_t T, int32_t n_expert, int32_t base, BwProtect prot) {
    constexpr int kWarps = 8;
    __shared__ int32_t s_cnt[kMaxRouterExpert];
    __shared__ int64_t s_cur[kMaxRouterExpert];
    __shared__ int32_t s_tcnt[kMaxRouterExpert];
    __shared__ int32_t s_toff[kMaxRouterExpert];
    __shared__ int32_t s_wt[2][kWarps];
    __shared__ int32_t s_e[kScatterTile];
    __shared__ int32_t s_tk[kScatterTile];
    __shared__ int32_t s_run[kScatterTile];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    for (int e = tid; e < n_expert; e += 256) s_cnt[e] = 0;
    __syncthreads();

    /* Pass 1: global histogram over all T slots. */
    for (int64_t i = tid; i < T; i += 256) {
        const int64_t raw64 = bw::ld_int(idv.dtype, ids, bw::offlin(idv, i)) - base;
        if (raw64 >= 0 && raw64 < n_expert) {
            const int32_t pl = bw_sort_place(static_cast<int32_t>(raw64), n_expert, prot);
            atomicAdd(&s_cnt[pl], 1);
        }
    }
    __syncthreads();

    /* Pass 2: exclusive prefix scan -> off[0..n_expert], cnt[0..n_expert), s_cur[0..n_expert). */
    int64_t carry = 0;
    for (int b = 0, t = 0; b < n_expert; b += 256, ++t) {
        const int e = b + tid;
        const int32_t v = (e < n_expert) ? s_cnt[e] : 0;
        const int32_t x = warp_incl_scan_i32(v, lane);
        if (lane == 31) s_wt[t][wid] = x;
        __syncthreads();
        int64_t below = 0, tot = 0;
#pragma unroll
        for (int k = 0; k < kWarps; ++k) {
            const int64_t c = s_wt[t][k];
            if (k < wid) below += c;
            tot += c;
        }
        if (e < n_expert) {
            const int64_t o = carry + below + static_cast<int64_t>(x - v);
            s_cur[e] = o;
            bw::st_int(offv.dtype, off, bw::offlin(offv, e), o);
            bw::st_int(cntv.dtype, cnt, bw::offlin(cntv, e), v);
        }
        carry += tot;
        __syncthreads();
    }
    if (tid == 0) bw::st_int(offv.dtype, off, bw::offlin(offv, n_expert), carry);
    for (int64_t i = carry + tid; i < T; i += 256)
        bw::st_int(sv.dtype, sorted, bw::offlin(sv, i), -1);
    __syncthreads();

    /* Pass 3: tile-batched stable placement in ascending slot order. */
    for (int64_t t0 = 0; t0 < T; t0 += kScatterTile) {
        const int n_tile = static_cast<int>((t0 + kScatterTile < T) ? kScatterTile : (T - t0));
        for (int e = tid; e < n_expert; e += 256) s_tcnt[e] = 0;
        __syncthreads();

        for (int k = tid; k < n_tile; k += 256) {
            const int64_t raw64 = bw::ld_int(idv.dtype, ids, bw::offlin(idv, t0 + k)) - base;
            if (raw64 >= 0 && raw64 < n_expert) {
                const int32_t pl = bw_sort_place(static_cast<int32_t>(raw64), n_expert, prot);
                s_e[k]  = pl;
                s_tk[k] = atomicAdd(&s_tcnt[pl], 1);
            } else {
                s_e[k]  = -1;
                s_tk[k] = 0;
            }
        }
        __syncthreads();

        int32_t tcarry = 0;
        for (int b = 0, ti = 0; b < n_expert; b += 256, ++ti) {
            const int e = b + tid;
            const int32_t v = (e < n_expert) ? s_tcnt[e] : 0;
            const int32_t x = warp_incl_scan_i32(v, lane);
            if (lane == 31) s_wt[ti][wid] = x;
            __syncthreads();
            int32_t below = 0, tot = 0;
#pragma unroll
            for (int k = 0; k < kWarps; ++k) {
                const int32_t c = s_wt[ti][k];
                if (k < wid) below += c;
                tot += c;
            }
            if (e < n_expert) s_toff[e] = tcarry + below + x - v;
            tcarry += tot;
            __syncthreads();
        }

        for (int k = tid; k < n_tile; k += 256) {
            const int32_t pl = s_e[k];
            if (pl >= 0) s_run[s_toff[pl] + s_tk[k]] = k;
        }
        __syncthreads();

        for (int k = tid; k < n_tile; k += 256) {
            const int32_t pl = s_e[k];
            if (pl < 0) continue;
            const int32_t ro = s_toff[pl], rn = s_tcnt[pl];
            int32_t rank = 0;
            for (int32_t j = 0; j < rn; ++j) rank += (s_run[ro + j] < k) ? 1 : 0;
            bw::st_int(sv.dtype, sorted, bw::offlin(sv, s_cur[pl] + rank), t0 + k);
        }
        __syncthreads();

        for (int e = tid; e < n_expert; e += 256) s_cur[e] += s_tcnt[e];
        __syncthreads();
    }
}

/* Fallback single-thread stable scatter for n_expert > 512 (never fails any shape). */
__global__ void bw_moe_scatter_large_e_kernel(
    const void* ids, bw::TensorView idv,
    void* sorted, bw::TensorView sv,
    void* off, bw::TensorView offv,
    void* cnt, bw::TensorView cntv,
    int64_t T, int32_t n_expert, int32_t base, BwProtect prot) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int32_t e = 0; e < n_expert; ++e) bw::st_int(cntv.dtype, cnt, bw::offlin(cntv, e), 0);
    for (int64_t i = 0; i < T; ++i) {
        const int64_t raw = bw::ld_int(idv.dtype, ids, bw::offlin(idv, i)) - static_cast<int64_t>(base);
        if (raw < 0 || raw >= static_cast<int64_t>(n_expert)) continue;
        const int32_t pl = bw_sort_place(static_cast<int32_t>(raw), n_expert, prot);
        const int64_t o  = bw::offlin(cntv, pl);
        bw::st_int(cntv.dtype, cnt, o, bw::ld_int(cntv.dtype, cnt, o) + 1);
    }
    int64_t run = 0;
    for (int32_t e = 0; e < n_expert; ++e) {
        bw::st_int(offv.dtype, off, bw::offlin(offv, e), run);
        run += bw::ld_int(cntv.dtype, cnt, bw::offlin(cntv, e));
    }
    bw::st_int(offv.dtype, off, bw::offlin(offv, n_expert), run);
    for (int64_t i = run; i < T; ++i) bw::st_int(sv.dtype, sorted, bw::offlin(sv, i), -1);
    /* Temporarily borrow cnt[] as per-expert placement counter, then restore cnt[] = off[e+1]-off[e]. */
    for (int32_t e = 0; e < n_expert; ++e)
        bw::st_int(cntv.dtype, cnt, bw::offlin(cntv, e), bw::ld_int(offv.dtype, off, bw::offlin(offv, e)));
    for (int64_t i = 0; i < T; ++i) {
        const int64_t raw = bw::ld_int(idv.dtype, ids, bw::offlin(idv, i)) - static_cast<int64_t>(base);
        if (raw < 0 || raw >= static_cast<int64_t>(n_expert)) continue;
        const int32_t pl  = bw_sort_place(static_cast<int32_t>(raw), n_expert, prot);
        const int64_t o   = bw::offlin(cntv, pl);
        const int64_t cur = bw::ld_int(cntv.dtype, cnt, o);
        bw::st_int(cntv.dtype, cnt, o, cur + 1);
        bw::st_int(sv.dtype, sorted, bw::offlin(sv, cur), i);
    }
    for (int32_t e = 0; e < n_expert; ++e) {
        const int64_t c = bw::ld_int(offv.dtype, off, bw::offlin(offv, e + 1)) -
                          bw::ld_int(offv.dtype, off, bw::offlin(offv, e));
        bw::st_int(cntv.dtype, cnt, bw::offlin(cntv, e), c);
    }
}

/* ================================================================== 3. moe_gather */

__global__ void bw_moe_inv_init_kernel(int32_t* inv, int64_t T) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < T) inv[i] = -1;
}

__global__ void bw_moe_inv_build_kernel(const void* sorted, bw::TensorView sv,
                                        int32_t* inv, int64_t T) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= T) return;
    const int64_t f = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i));
    if (f >= 0 && f < T) inv[f] = static_cast<int32_t>(i);
}

__global__ __launch_bounds__(256) void bw_moe_gather_kernel(
    const void* ye, bw::TensorView yev, int64_t ye_rs,
    const void* ew, bw::TensorView ewv,
    const void* sorted, bw::TensorView sv,
    const int32_t* inv,
    const void* sh, bw::TensorView shv,
    const void* sg, bw::TensorView sgv,
    void* Y, bw::TensorView yv, int64_t y_rs,
    int64_t M, int64_t n, int64_t top_k, int64_t T, int sig) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= M) return;

    __shared__ int32_t s_i[kGatherSlots];
    __shared__ float   s_w[kGatherSlots];

    const bool cached = (top_k <= kGatherSlots);
    const int64_t ewb = bw::rowoff(ewv, t, top_k), ews = bw::laststride(ewv);

    if (!inv) {
        /* Self-scan sorted_tok directly in SMEM (decode fast path, 0 scratch!). */
        for (int64_t j = threadIdx.x; j < top_k; j += 256) s_i[j] = -1;
        __syncthreads();
        const int64_t lo = t * top_k, hi = lo + top_k;
        for (int64_t i = threadIdx.x; i < T; i += 256) {
            const int64_t f = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i));
            if (f >= lo && f < hi) s_i[f - lo] = static_cast<int32_t>(i);
        }
        for (int64_t j = threadIdx.x; j < top_k; j += 256)
            s_w[j] = bw::ld_dt(ewv.dtype, ew, ewb + j * ews);
        __syncthreads();
    } else if (cached) {
        for (int64_t j = threadIdx.x; j < top_k; j += 256) {
            s_i[j] = inv[t * top_k + j];
            s_w[j] = bw::ld_dt(ewv.dtype, ew, ewb + j * ews);
        }
        __syncthreads();
    }

    float gate = 0.0f;
    if (sh) {
        const float v0 = bw::ld_dt(sgv.dtype, sg, bw::rowoff(sgv, t, 1));
        gate = sig ? bw_sigmoid(v0) : v0;
    }

    const int64_t ye_cs = bw::laststride(yev);
    const int64_t y_cs  = bw::laststride(yv);
    const int64_t shb   = sh ? bw::rowoff(shv, t, n) : 0;
    const int64_t shs   = sh ? bw::laststride(shv)   : 1;

    for (int64_t c = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x; c < n;
         c += static_cast<int64_t>(gridDim.y) * 256) {
        float acc = 0.0f;
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t idx = cached ? s_i[j] : inv[t * top_k + j];
            if (idx < 0) continue;
            const float wj = cached ? s_w[j] : bw::ld_dt(ewv.dtype, ew, ewb + j * ews);
            acc = fmaf(wj, bw::ld_dt(yev.dtype, ye, static_cast<int64_t>(idx) * ye_rs + c * ye_cs), acc);
        }
        const int64_t yo = t * y_rs + c * y_cs;
        if (!sh) {
            bw::st_dt(yv.dtype, Y, yo, acc);
        } else {
            /* Match ref_moe_gather double-rounding contract exactly. */
            const float g = bw::round_dt(yv.dtype, acc);
            const float p = bw::round_dt(yv.dtype, bw::ld_dt(shv.dtype, sh, shb + c * shs) * gate);
            bw::st_dt(yv.dtype, Y, yo, p + g);
        }
    }
}

/* ================================================================== 4. moe_gemm (BF16/F16/F32) */

/* Run-aware grouped GEMM: 128 threads (4 warps) per (16 sorted rows, 64 output cols).
 * Within the 16 sorted rows, each contiguous run of expert `e` stages W[e] tiles [64 x 32]
 * into conflict-free SMEM and reuses W across all rows in the run! */
__global__ __launch_bounds__(128) void bw_moe_gemm_plain_kernel(
    const void* A, bw::TensorView av,
    const void* Wtab, size_t w_stride0_bytes, uint32_t w_dt, int64_t w_rs, int64_t w_cs,
    const void* sorted, bw::TensorView sv,
    const void* off, bw::TensorView offv,
    void* Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N, int64_t K, int32_t n_expert, int64_t top_k, int sorted_a) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 32;

    const int64_t n_tiles = (N + BN - 1) / BN;
    const int64_t bid     = static_cast<int64_t>(blockIdx.x);
    const int64_t i0      = (bid / n_tiles) * BM;
    const int64_t n0      = (bid % n_tiles) * BN;
    if (i0 >= T || n0 >= N) return;

    const int tid = threadIdx.x;
    const int m_live = static_cast<int>((i0 + BM < T) ? BM : (T - i0));
    const int n_live = static_cast<int>((n0 + BN < N) ? BN : (N - n0));

    __shared__ int32_t s_exp[BM];
    __shared__ int64_t s_arow[BM];
    __shared__ float sA[BM][BK + 1];
    __shared__ float sW[BN][BK + 1];

    if (tid < BM) {
        int32_t e = -1;
        int64_t ar = -1;
        if (tid < m_live) {
            const int64_t flat = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i0 + tid));
            if (flat >= 0) {
                const int32_t ex = find_expert(off, offv, n_expert, static_cast<int32_t>(i0 + tid));
                const int64_t tok = sorted_a ? (i0 + tid) : (flat / top_k);
                if (ex >= 0 && tok >= 0 && tok < AR) { e = ex; ar = tok; }
            }
        }
        s_exp[tid]  = e;
        s_arow[tid] = ar;
    }
    __syncthreads();

    const int64_t as   = bw::laststride(av);
    const int64_t y_cs = bw::laststride(yv);
    const int64_t off0 = bw::ld_int(offv.dtype, off, bw::offlin(offv, 0));

    /* Zero dropped rows in [0, m_live) ONLY at or after off[0] so protected-expert calls
     * (where off[0] > 0) never overwrite regular experts' output rows. */
    for (int idx = tid; idx < m_live * n_live; idx += 128) {
        const int r = idx / n_live;
        const int c = idx % n_live;
        if (s_exp[r] < 0 && (i0 + r) >= off0)
            bw::st_dt(yv.dtype, Y, (i0 + r) * y_rs + (n0 + c) * y_cs, 0.0f);
    }

    /* Walk contiguous expert runs inside [0, m_live). */
    int r0 = 0;
    while (r0 < m_live) {
        const int32_t e = s_exp[r0];
        if (e < 0) { ++r0; continue; }
        int r1 = r0 + 1;
        while (r1 < m_live && s_exp[r1] == e) ++r1;
        const int rlen = r1 - r0;

        const uint8_t* Wp = wtab_ptr(Wtab, w_stride0_bytes, e);

        /* Each thread computes 8 outputs across (r_sub, c_sub): 128 threads cover [BM=16, BN=64]
         * as 16 rows x 8 cols per thread? Even simpler: thread (tid) owns 1 col-pair (c0 = tid%64)
         * and 8 rows (half = tid/64 -> rows [0..7] or [8..15])! */
        const int col = tid & 63;
        const int half = tid >> 6;  /* 0 or 1 */
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

        for (int64_t k0 = 0; k0 < K; k0 += BK) {
            const int k_live = static_cast<int>((k0 + BK < K) ? BK : (K - k0));
            /* Load sW[BN][BK]: 128 threads load 64*32 = 2048 elems (16 per thread). */
            for (int u = tid; u < BN * BK; u += 128) {
                const int cn = u >> 5;
                const int ck = u & 31;
                sW[cn][ck] = (cn < n_live && ck < k_live)
                                 ? bw::ld_dt(w_dt, Wp, (n0 + cn) * w_rs + (k0 + ck) * w_cs)
                                 : 0.0f;
            }
            /* Load sA[rlen][BK]. */
            for (int u = tid; u < rlen * BK; u += 128) {
                const int rr = u >> 5;
                const int ck = u & 31;
                const int64_t ar = s_arow[r0 + rr];
                sA[rr][ck] = (ck < k_live)
                                 ? bw::ld_dt(av.dtype, A, bw::rowoff(av, ar, K) + (k0 + ck) * as)
                                 : 0.0f;
            }
            __syncthreads();

            if (col < n_live) {
                for (int kk = 0; kk < k_live; ++kk) {
                    const float wv = sW[col][kk];
#pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        const int r_in = half * 8 + rr;
                        if (r_in < rlen) acc[rr] = fmaf(sA[r_in][kk], wv, acc[rr]);
                    }
                }
            }
            __syncthreads();
        }

        if (col < n_live) {
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r_in = half * 8 + rr;
                if (r_in < rlen) {
                    bw::st_dt(yv.dtype, Y, (i0 + r0 + r_in) * y_rs + (n0 + col) * y_cs, acc[rr]);
                }
            }
        }
        r0 = r1;
    }
}

/* ================================================================== 5. moe_gemm_iqr[_mod4] (sm_120 IMMA + dp4a) */

struct BwMoeCls {
    const void* w;
    const void* s;
    size_t   w_s0;   /* 0 for WTAB pointer table, else byte stride per expert */
    size_t   s_s0;   /* 0 for WTAB pointer table, else byte stride per expert */
    int64_t  N;
    int64_t  K;
    int64_t  fc;     /* N / parts */
    int64_t  w_rs;   /* row stride in elements (non-IQR formats) */
    int64_t  s_rs;   /* scale row stride in elements (non-IQR formats) */
    int64_t  s_rblk; /* FP8 weight scale row block size (1 or 128 via grid_block) */
};
static_assert(sizeof(BwMoeCls) == 80,
              "BwMoeCls must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwMoeCls>::value,
              "BwMoeCls must be trivially copyable");

__device__ __forceinline__ uint32_t moe_load_fp8_4(const void* A, const bw::TensorView& av,
                                                   int64_t row, int64_t K, int64_t k_col, bool a_contig) {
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

__device__ __forceinline__ int32_t moe_load_a4(const void* A, const bw::TensorView& av,
                                               int64_t row, int64_t K, int64_t k_col, bool a_contig) {
    if (a_contig) {
        const int8_t* p = reinterpret_cast<const int8_t*>(A) + row * av.stride[0] + k_col;
        return *reinterpret_cast<const int32_t*>(p);
    }
    const int64_t ab = bw::rowoff(av, row, K), as = bw::laststride(av);
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(bw::ld_int(RAD_I8, A, ab + (k_col + 0) * as)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(bw::ld_int(RAD_I8, A, ab + (k_col + 1) * as)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(bw::ld_int(RAD_I8, A, ab + (k_col + 2) * as)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(bw::ld_int(RAD_I8, A, ab + (k_col + 3) * as)));
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

template <int B, int L>
__global__ __launch_bounds__(128) void bw_moe_gemm_iqr_kernel(
    const void* A, bw::TensorView av, const void* As, bw::TensorView asv,
    BwMoeCls c0, BwMoeCls c1, BwMoeCls c2, BwMoeCls c3,
    const void* sorted, bw::TensorView sv,
    const void* off, bw::TensorView offv,
    void* Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N_out, int64_t K_max, int32_t n_expert, int64_t top_k,
    int64_t parts, int64_t rp, int ncls, int sorted_a, int ag_shift, bool a_contig, bool dot_wide) {
    constexpr int kWarps = 4;
    constexpr Form F{ kTrellisMad, static_cast<uint32_t>(B), 0, static_cast<uint32_t>(L), 0, kRowF32, 0, 0 };
    constexpr int64_t kUb = unit_bytes(F);

    const int64_t n_tiles   = N_out / 16;
    const int64_t bid       = static_cast<int64_t>(blockIdx.x);
    const int64_t i0        = (bid / n_tiles) * 16;
    const int64_t rt_global = bid % n_tiles;
    if (i0 >= T || rt_global >= n_tiles) return;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;

    const int64_t fy       = N_out / parts;
    const int64_t f_tiles  = fy / 16;
    const int64_t pp       = (parts > 1) ? (rt_global / f_tiles) : 0;
    const int64_t lt       = (parts > 1) ? (rt_global % f_tiles) : rt_global;
    const int64_t y_col0   = pp * fy + lt * 16;
    const int m_live       = static_cast<int>((i0 + 16 < T) ? 16 : (T - i0));

    __shared__ int32_t s_exp[16];
    __shared__ int64_t s_arow[16];
    union SharedBuf {
        struct {
            alignas(16) int8_t W[kWarps][16][144];
            alignas(16) int8_t A[kWarps][16][144];
        } tile;
        float red[kWarps][16][16];
    };
    __shared__ SharedBuf sm;

    if (tid < 16) {
        int32_t e = -1;
        int64_t ar = -1;
        if (tid < m_live) {
            const int64_t flat = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i0 + tid));
            if (flat >= 0) {
                const int32_t ex = find_expert(off, offv, n_expert, static_cast<int32_t>(i0 + tid));
                const int64_t tok = sorted_a ? (i0 + tid) : (flat / top_k);
                if (ex >= 0 && tok >= 0 && tok < AR) { e = ex; ar = tok; }
            }
        }
        s_exp[tid]  = e;
        s_arow[tid] = ar;
    }
    __syncthreads();

    const int64_t y_cs  = bw::laststride(yv);
    const int64_t as_ls = bw::laststride(asv);
    const int64_t n_ag_max = (K_max / 128) >> ag_shift;
    const int64_t off0  = bw::ld_int(offv.dtype, off, bw::offlin(offv, 0));

    /* Zero dropped rows in this tile ONLY at or after off[0]. */
    for (int idx = tid; idx < m_live * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (s_exp[r] < 0 && (i0 + r) >= off0)
            bw::st_dt(yv.dtype, Y, (i0 + r) * y_rs + (y_col0 + c) * y_cs, 0.0f);
    }

    BwMoeCls cls_arr[4] = { c0, c1, c2, c3 };
    int r0 = 0;
    while (r0 < m_live) {
        const int32_t e = s_exp[r0];
        if (e < 0) { ++r0; continue; }
        int r1 = r0 + 1;
        while (r1 < m_live && s_exp[r1] == e) ++r1;
        const int rlen = r1 - r0;

        const int q = (ncls == 4) ? (e & 3) : (e & 1);
        const int64_t ix = (ncls == 4) ? (e >> 2) : (e >> 1);
        const BwMoeCls& cl = cls_arr[q];

        /* Narrower class padding columns -> write zeros. */
        if (lt * 16 >= cl.fc) {
            for (int idx = tid; idx < rlen * 16; idx += 128) {
                const int rr = idx >> 4;
                const int c  = idx & 15;
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, 0.0f);
            }
            r0 = r1;
            continue;
        }

        const uint8_t* Wp = wtab_ptr(cl.w, cl.w_s0, ix);
        const uint8_t* Sp = wtab_ptr(cl.s, cl.s_s0, ix);
        const int64_t Ne  = cl.N;
        const int64_t Ke  = cl.K;
        const int64_t nkb = Ke / 128;
        const int64_t e_rt    = (pp * cl.fc) / 16 + lt;
        const int64_t prev_rt = ((e_rt % rp) == 0) ? (e_rt + rp - 1) : (e_rt - 1);

        const uint32_t* mp   = reinterpret_cast<const uint32_t*>(Wp + aux_off(F, Ne, Ke));
        const uint32_t madA  = mp[0] & 0xFFFFFFu;
        const uint32_t madB  = mp[1];
        const float*   cf_p  = reinterpret_cast<const float*>(Sp + cf_off(F, Ne, Ke));
        const float*   rsc_p = reinterpret_cast<const float*>(Sp);

        bw_iqr_dev::MadLaneBits<B, L, 0> mb;

        if (!dot_wide && rlen <= 2) {
            /* Decode fast path: dp4a.u32.s32 hash-dot algebra (ZERO SMEM transpose!). */
            float acc[16][2];
#pragma unroll
            for (int r = 0; r < 16; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; }

            const int64_t ar0 = s_arow[r0];
            const int64_t ar1 = (rlen > 1) ? s_arow[r0 + 1] : ar0;
            const int64_t as_r0 = bw::rowoff(asv, ar0, n_ag_max);
            const int64_t as_r1 = (rlen > 1) ? bw::rowoff(asv, ar1, n_ag_max) : 0;

            for (int64_t kb = wid; kb < nkb; kb += kWarps) {
                mb.load(Wp, kUb, nkb, e_rt, prev_rt, kb, lane);
                const int64_t k_col = kb * 128 + lane * 4;
                const float cf = cf_p[kb];
                const int64_t as_kb = kb >> ag_shift;

                int32_t a4[2];
                uint32_t a_rep[2][4];
                int32_t bias[2];
                float as_m[2];

                a4[0]       = moe_load_a4(A, av, ar0, K_max, k_col, a_contig);
                as_m[0]     = bw::ld_dt(asv.dtype, As, as_r0 + as_kb * as_ls) * cf;
                bias[0]     = -bw_dp4a_u32_s32(0x7E7E7E7Eu, a4[0], 0);
                a_rep[0][0] = __byte_perm(static_cast<uint32_t>(a4[0]), 0u, 0x00000000u);
                a_rep[0][1] = __byte_perm(static_cast<uint32_t>(a4[0]), 0u, 0x11111111u);
                a_rep[0][2] = __byte_perm(static_cast<uint32_t>(a4[0]), 0u, 0x22222222u);
                a_rep[0][3] = __byte_perm(static_cast<uint32_t>(a4[0]), 0u, 0x33333333u);

                if (rlen > 1) {
                    a4[1]       = moe_load_a4(A, av, ar1, K_max, k_col, a_contig);
                    as_m[1]     = bw::ld_dt(asv.dtype, As, as_r1 + as_kb * as_ls) * cf;
                    bias[1]     = -bw_dp4a_u32_s32(0x7E7E7E7Eu, a4[1], 0);
                    a_rep[1][0] = __byte_perm(static_cast<uint32_t>(a4[1]), 0u, 0x00000000u);
                    a_rep[1][1] = __byte_perm(static_cast<uint32_t>(a4[1]), 0u, 0x11111111u);
                    a_rep[1][2] = __byte_perm(static_cast<uint32_t>(a4[1]), 0u, 0x22222222u);
                    a_rep[1][3] = __byte_perm(static_cast<uint32_t>(a4[1]), 0u, 0x33333333u);
                }

#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int r = 15 - q;
                    uint32_t h[4];
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4)
                        h[e4] = (mb.state_at(e4, q) * madA + madB) & 0x3F3F3F3Fu;
                    int32_t d0 = bias[0];
                    d0 = bw_dp4a_u32_s32(h[0], static_cast<int32_t>(a_rep[0][0]), d0);
                    d0 = bw_dp4a_u32_s32(h[1], static_cast<int32_t>(a_rep[0][1]), d0);
                    d0 = bw_dp4a_u32_s32(h[2], static_cast<int32_t>(a_rep[0][2]), d0);
                    d0 = bw_dp4a_u32_s32(h[3], static_cast<int32_t>(a_rep[0][3]), d0);
                    acc[r][0] = fmaf(static_cast<float>(d0), as_m[0], acc[r][0]);
                    if (rlen > 1) {
                        int32_t d1 = bias[1];
                        d1 = bw_dp4a_u32_s32(h[0], static_cast<int32_t>(a_rep[1][0]), d1);
                        d1 = bw_dp4a_u32_s32(h[1], static_cast<int32_t>(a_rep[1][1]), d1);
                        d1 = bw_dp4a_u32_s32(h[2], static_cast<int32_t>(a_rep[1][2]), d1);
                        d1 = bw_dp4a_u32_s32(h[3], static_cast<int32_t>(a_rep[1][3]), d1);
                        acc[r][1] = fmaf(static_cast<float>(d1), as_m[1], acc[r][1]);
                    }
                }
            }

            /* Warp-reduce each row & combine across 4 warps in SMEM. */
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float v0 = bw::warp_sum_f32(acc[r][0]);
                const float v1 = (rlen > 1) ? bw::warp_sum_f32(acc[r][1]) : 0.0f;
                if (lane == 0) {
                    sm.red[wid][0][r] = v0;
                    if (rlen > 1) sm.red[wid][1][r] = v1;
                }
            }
            __syncthreads();

            for (int idx = tid; idx < rlen * 16; idx += 128) {
                const int rr = idx >> 4;
                const int c  = idx & 15;
                const float sum = sm.red[0][rr][c] + sm.red[1][rr][c] +
                                  sm.red[2][rr][c] + sm.red[3][rr][c];
                const float rsc = rsc_p[e_rt * 16 + c];
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, sum * rsc);
            }
            __syncthreads();
        } else {
            /* Prefill IMMA path: sm_120 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32! */
            float acc[2][4];
            acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
            acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

            const int64_t as_r0 = (groupID < rlen)     ? bw::rowoff(asv, s_arow[r0 + groupID], n_ag_max)     : 0;
            const int64_t as_r8 = (groupID + 8 < rlen) ? bw::rowoff(asv, s_arow[r0 + groupID + 8], n_ag_max) : 0;

            for (int64_t kb = wid; kb < nkb; kb += kWarps) {
                mb.load(Wp, kUb, nkb, e_rt, prev_rt, kb, lane);
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int r = 15 - q;
                    uint32_t w4 = 0u;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const uint32_t x = (mb.state_at(e4, q) * madA + madB) & 0x3F3F3F3Fu;
                        const int32_t val = bw_dp4a_u32_s32(x, 0x01010101, -126);
                        w4 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(val))) << (e4 * 8));
                    }
                    *reinterpret_cast<uint32_t*>(&sm.tile.W[wid][r][lane * 4]) = w4;
                }

                const int64_t k_col = kb * 128 + lane * 4;
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const uint32_t a4 = (m < rlen)
                        ? static_cast<uint32_t>(moe_load_a4(A, av, s_arow[r0 + m], K_max, k_col, a_contig))
                        : 0u;
                    *reinterpret_cast<uint32_t*>(&sm.tile.A[wid][m][lane * 4]) = a4;
                }
                __syncwarp();

                const float cf = cf_p[kb];
                const int64_t as_kb = kb >> ag_shift;
                const float as0 = (groupID < rlen)     ? bw::ld_dt(asv.dtype, As, as_r0 + as_kb * as_ls) * cf : 0.0f;
                const float as8 = (groupID + 8 < rlen) ? bw::ld_dt(asv.dtype, As, as_r8 + as_kb * as_ls) * cf : 0.0f;

#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int32_t cc0 = 0, cc1 = 0, cc2 = 0, cc3 = 0;
#pragma unroll
                    for (int kk = 0; kk < 128; kk += 32) {
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + tid4 * 4]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + tid4 * 4]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + 16 + tid4 * 4]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + 16 + tid4 * 4]);
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 16 + tid4 * 4]);
                        bw_mma_s8_m16n8k32(cc0, cc1, cc2, cc3, a0, a1, a2, a3, b0, b1);
                    }
                    acc[nt][0] = fmaf(static_cast<float>(cc0), as0, acc[nt][0]);
                    acc[nt][1] = fmaf(static_cast<float>(cc1), as0, acc[nt][1]);
                    acc[nt][2] = fmaf(static_cast<float>(cc2), as8, acc[nt][2]);
                    acc[nt][3] = fmaf(static_cast<float>(cc3), as8, acc[nt][3]);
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

            for (int idx = tid; idx < rlen * 16; idx += 128) {
                const int rr = idx >> 4;
                const int c  = idx & 15;
                const float sum = sm.red[0][rr][c] + sm.red[1][rr][c] +
                                  sm.red[2][rr][c] + sm.red[3][rr][c];
                const float rsc = rsc_p[e_rt * 16 + c];
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, sum * rsc);
            }
            __syncthreads();
        }
        r0 = r1;
    }
}

struct BwMoeSharedCls {
    const int8_t*  Wp;
    const uint8_t* Sp;
    int64_t        Ke;
    int64_t        w_rs;
    int64_t        s_rs;
    int64_t        fc;
};

__device__ __forceinline__ BwMoeCls bw_select_moe_cls(
    const BwMoeCls& c0, const BwMoeCls& c1, const BwMoeCls& c2, const BwMoeCls& c3,
    int ncls, int q) {
    if (ncls == 4) {
        if (q == 0) return c0;
        if (q == 1) return c1;
        if (q == 2) return c2;
        return c3;
    }
    return (q == 0) ? c0 : c1;
}

__device__ __forceinline__ float bw_moe_ld_ws(uint32_t ws_dt, const uint8_t* Sp, int64_t idx) {
    if (ws_dt == RAD_BF16) {
        return bw::bf16_to_f32(reinterpret_cast<const uint16_t*>(Sp)[idx]);
    }
    return bw::ld_dt(ws_dt, Sp, idx);
}

/* Inner run-grouped compute + store helper: reads expert weights ONCE across up to RCAP consecutive
 * tokens sharing the same expert, with 1 or 2 output rows per 8-lane sub-warp (TN_ROWS in {1,2}),
 * 16B int4 coalesced loads, 4x dp4a, and overlapped scale loads. */
template <int TN_ROWS, int RCAP>
__device__ __forceinline__ void bw_moe_i8a8_run_compute_and_store(
    const void* __restrict__ A, const bw::TensorView& av,
    const float* __restrict__ As_f32, int64_t as_ls,
    const int8_t* __restrict__ Wp, const uint8_t* __restrict__ Sp,
    uint32_t ws_dt, int64_t w_rs, int64_t s_rs,
    int64_t w_row0, int64_t w_row1, bool has_r2,
    int64_t nkb, int64_t grp, int n_sub, int ag_shift,
    int64_t K_max, bool a_contig16, bool w_aligned16, int64_t a_rs,
    const int32_t* s_arow, const int64_t* s_as_r, int rlen,
    int sub_lane, unsigned sub_mask,
    void* __restrict__ Y, const bw::TensorView& yv, int64_t y_rs, int64_t y_cs,
    int64_t rs, int64_t y_col0, int r) {
    constexpr int kR2 = (TN_ROWS == 2) ? RCAP : 1;
    float acc0[RCAP];
    [[maybe_unused]] float acc1[kR2];
#pragma unroll
    for (int m = 0; m < RCAP; ++m) {
        acc0[m] = 0.0f;
        if constexpr (TN_ROWS == 2) acc1[m] = 0.0f;
    }

    int32_t ar_reg[RCAP];
#pragma unroll
    for (int m = 0; m < RCAP; ++m) {
        ar_reg[m] = (m < rlen) ? s_arow[m] : -1;
    }

    const int8_t* W_row0_p = Wp + w_row0 * w_rs;
    [[maybe_unused]] const int8_t* W_row1_p = (TN_ROWS == 2 && has_r2) ? (Wp + w_row1 * w_rs) : W_row0_p;

    if (a_contig16 && w_aligned16) {
        const int8_t* A_base = reinterpret_cast<const int8_t*>(A);
        for (int64_t kb = 0; kb < nkb; ++kb) {
            const float ws0 = (sub_lane == 0) ? bw_moe_ld_ws(ws_dt, Sp, w_row0 * s_rs + kb) : 0.0f;
            [[maybe_unused]] float ws1 = 0.0f;
            if constexpr (TN_ROWS == 2) {
                if (has_r2 && sub_lane == 0) ws1 = bw_moe_ld_ws(ws_dt, Sp, w_row1 * s_rs + kb);
            }
            int32_t d0[RCAP];
            [[maybe_unused]] int32_t d1[kR2];
#pragma unroll
            for (int m = 0; m < RCAP; ++m) {
                d0[m] = 0;
                if constexpr (TN_ROWS == 2) d1[m] = 0;
            }

            if (n_sub == 1) {
                const int64_t kbase = kb * grp + sub_lane * 16;
                const int4 w16a = *reinterpret_cast<const int4*>(W_row0_p + kbase);
                [[maybe_unused]] int4 w16b {};
                if constexpr (TN_ROWS == 2) {
                    if (has_r2) w16b = *reinterpret_cast<const int4*>(W_row1_p + kbase);
                }
#pragma unroll
                for (int m = 0; m < RCAP; ++m) {
                    if (ar_reg[m] >= 0) {
                        const int4 a16 = *reinterpret_cast<const int4*>(
                            A_base + static_cast<int64_t>(ar_reg[m]) * a_rs + kbase);
                        d0[m] = bw_dp4a_s32(a16.x, w16a.x, d0[m]);
                        d0[m] = bw_dp4a_s32(a16.y, w16a.y, d0[m]);
                        d0[m] = bw_dp4a_s32(a16.z, w16a.z, d0[m]);
                        d0[m] = bw_dp4a_s32(a16.w, w16a.w, d0[m]);
                        if constexpr (TN_ROWS == 2) {
                            if (has_r2) {
                                d1[m] = bw_dp4a_s32(a16.x, w16b.x, d1[m]);
                                d1[m] = bw_dp4a_s32(a16.y, w16b.y, d1[m]);
                                d1[m] = bw_dp4a_s32(a16.z, w16b.z, d1[m]);
                                d1[m] = bw_dp4a_s32(a16.w, w16b.w, d1[m]);
                            }
                        }
                    }
                }
            } else {
                for (int sub = 0; sub < 2; ++sub) {
                    const int64_t kbase = kb * grp + static_cast<int64_t>(sub) * 128 + sub_lane * 16;
                    const int4 w16a = *reinterpret_cast<const int4*>(W_row0_p + kbase);
                    [[maybe_unused]] int4 w16b {};
                    if constexpr (TN_ROWS == 2) {
                        if (has_r2) w16b = *reinterpret_cast<const int4*>(W_row1_p + kbase);
                    }
#pragma unroll
                    for (int m = 0; m < RCAP; ++m) {
                        if (ar_reg[m] >= 0) {
                            const int4 a16 = *reinterpret_cast<const int4*>(
                                A_base + static_cast<int64_t>(ar_reg[m]) * a_rs + kbase);
                            d0[m] = bw_dp4a_s32(a16.x, w16a.x, d0[m]);
                            d0[m] = bw_dp4a_s32(a16.y, w16a.y, d0[m]);
                            d0[m] = bw_dp4a_s32(a16.z, w16a.z, d0[m]);
                            d0[m] = bw_dp4a_s32(a16.w, w16a.w, d0[m]);
                            if constexpr (TN_ROWS == 2) {
                                if (has_r2) {
                                    d1[m] = bw_dp4a_s32(a16.x, w16b.x, d1[m]);
                                    d1[m] = bw_dp4a_s32(a16.y, w16b.y, d1[m]);
                                    d1[m] = bw_dp4a_s32(a16.z, w16b.z, d1[m]);
                                    d1[m] = bw_dp4a_s32(a16.w, w16b.w, d1[m]);
                                }
                            }
                        }
                    }
                }
            }

            const int64_t as_kb = (kb >> ag_shift) * as_ls;
#pragma unroll
            for (int m = 0; m < RCAP; ++m) {
                if (ar_reg[m] >= 0) {
                    d0[m] += __shfl_xor_sync(sub_mask, d0[m], 4);
                    d0[m] += __shfl_xor_sync(sub_mask, d0[m], 2);
                    d0[m] += __shfl_xor_sync(sub_mask, d0[m], 1);
                    if constexpr (TN_ROWS == 2) {
                        if (has_r2) {
                            d1[m] += __shfl_xor_sync(sub_mask, d1[m], 4);
                            d1[m] += __shfl_xor_sync(sub_mask, d1[m], 2);
                            d1[m] += __shfl_xor_sync(sub_mask, d1[m], 1);
                        }
                    }
                    if (sub_lane == 0) {
                        const float as_v = As_f32[s_as_r[m] + as_kb];
                        acc0[m] = fmaf(static_cast<float>(d0[m]), as_v * ws0, acc0[m]);
                        if constexpr (TN_ROWS == 2) {
                            if (has_r2) acc1[m] = fmaf(static_cast<float>(d1[m]), as_v * ws1, acc1[m]);
                        }
                    }
                }
            }
        }
    } else {
        const bool a_c4 = (av.rank == 2 && av.shape[1] == K_max && av.stride[1] == 1 &&
                           (av.stride[0] & 3) == 0 && (reinterpret_cast<uintptr_t>(A) & 3u) == 0);
        const bool w_a4 = ((w_rs & 3) == 0) && ((reinterpret_cast<uintptr_t>(Wp) & 3u) == 0);
        const int8_t* A_base = reinterpret_cast<const int8_t*>(A);
        auto ld_w4 = [&](const int8_t* wp, int64_t kc) -> int32_t {
            if (w_a4) return *reinterpret_cast<const int32_t*>(wp + kc);
            const uint32_t b0 = static_cast<uint8_t>(wp[kc + 0]);
            const uint32_t b1 = static_cast<uint8_t>(wp[kc + 1]);
            const uint32_t b2 = static_cast<uint8_t>(wp[kc + 2]);
            const uint32_t b3 = static_cast<uint8_t>(wp[kc + 3]);
            return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };
        for (int64_t kb = 0; kb < nkb; ++kb) {
            const float ws0 = (sub_lane == 0) ? bw_moe_ld_ws(ws_dt, Sp, w_row0 * s_rs + kb) : 0.0f;
            [[maybe_unused]] float ws1 = 0.0f;
            if constexpr (TN_ROWS == 2) {
                if (has_r2 && sub_lane == 0) ws1 = bw_moe_ld_ws(ws_dt, Sp, w_row1 * s_rs + kb);
            }
            int32_t d0[RCAP];
            [[maybe_unused]] int32_t d1[kR2];
#pragma unroll
            for (int m = 0; m < RCAP; ++m) {
                d0[m] = 0;
                if constexpr (TN_ROWS == 2) d1[m] = 0;
            }
            for (int sub = 0; sub < n_sub; ++sub) {
                const int64_t kbase = kb * grp + static_cast<int64_t>(sub) * 128 + sub_lane * 16;
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int64_t kc = kbase + q4 * 4;
                    const int32_t w4a = ld_w4(W_row0_p, kc);
                    [[maybe_unused]] int32_t w4b = 0;
                    if constexpr (TN_ROWS == 2) {
                        if (has_r2) w4b = ld_w4(W_row1_p, kc);
                    }
#pragma unroll
                    for (int m = 0; m < RCAP; ++m) {
                        if (ar_reg[m] >= 0) {
                            const int64_t ar64 = static_cast<int64_t>(ar_reg[m]);
                            const int32_t a4 = a_contig16
                                ? *reinterpret_cast<const int32_t*>(A_base + ar64 * a_rs + kc)
                                : moe_load_a4(A, av, ar64, K_max, kc, a_c4);
                            d0[m] = bw_dp4a_s32(a4, w4a, d0[m]);
                            if constexpr (TN_ROWS == 2) {
                                if (has_r2) d1[m] = bw_dp4a_s32(a4, w4b, d1[m]);
                            }
                        }
                    }
                }
            }
            const int64_t as_kb = (kb >> ag_shift) * as_ls;
#pragma unroll
            for (int m = 0; m < RCAP; ++m) {
                if (ar_reg[m] >= 0) {
                    d0[m] += __shfl_xor_sync(sub_mask, d0[m], 4);
                    d0[m] += __shfl_xor_sync(sub_mask, d0[m], 2);
                    d0[m] += __shfl_xor_sync(sub_mask, d0[m], 1);
                    if constexpr (TN_ROWS == 2) {
                        if (has_r2) {
                            d1[m] += __shfl_xor_sync(sub_mask, d1[m], 4);
                            d1[m] += __shfl_xor_sync(sub_mask, d1[m], 2);
                            d1[m] += __shfl_xor_sync(sub_mask, d1[m], 1);
                        }
                    }
                    if (sub_lane == 0) {
                        const float as_v = As_f32[s_as_r[m] + as_kb];
                        acc0[m] = fmaf(static_cast<float>(d0[m]), as_v * ws0, acc0[m]);
                        if constexpr (TN_ROWS == 2) {
                            if (has_r2) acc1[m] = fmaf(static_cast<float>(d1[m]), as_v * ws1, acc1[m]);
                        }
                    }
                }
            }
        }
    }

    if (sub_lane == 0) {
#pragma unroll
        for (int m = 0; m < RCAP; ++m) {
            if (m < rlen) {
                const float v0 = (ar_reg[m] >= 0) ? acc0[m] : 0.0f;
                bw::st_dt(yv.dtype, Y, (rs + m) * y_rs + (y_col0 + r) * y_cs, v0);
                if constexpr (TN_ROWS == 2) {
                    if (has_r2) {
                        const float v1 = (ar_reg[m] >= 0) ? acc1[m] : 0.0f;
                        bw::st_dt(yv.dtype, Y, (rs + m) * y_rs + (y_col0 + r + 16) * y_cs, v1);
                    }
                }
            }
        }
    }
}

/* Run-grouped, zero-spill decode kernel for moe_gemm_i8a8[_mod4] (T <= 256, n_expert <= 512):
 *   - Precondition: `off[0..n_expert]` is a monotonic prefix sum produced by moe_scatter
 *     (matching find_expert's precondition).
 *   - Groups consecutive slots hitting the same expert into run-tiles of height <= kBM (8),
 *     reading each active expert's weights ONCE across up to 8 tokens!
 *   - Parallel 128-thread prefix scan over off[0..n_expert] replaces 128x redundant binary
 *     searches; selected expert descriptor lives in 48B __shared__ (eliminating 224B/thread
 *     cls_arr[4] local-memory spill!).
 *   - TN_ROWS=1 (16 rows/CTA) for fy < 1024 (gate_up), TN_ROWS=2 (32 rows/CTA, 2-row ILP
 *     reusing loaded activations across 2 weight rows) for fy >= 1024 (down). */
template <int TN_ROWS>
__global__ __launch_bounds__(128, 4) void bw_moe_gemm_i8a8_run_decode_kernel(
    const void* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    BwMoeCls c0, BwMoeCls c1, BwMoeCls c2, BwMoeCls c3,
    uint32_t ws_dt,
    const void* __restrict__ sorted, bw::TensorView sv,
    const void* __restrict__ off, bw::TensorView offv,
    void* __restrict__ Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N_out, int64_t K_max, int32_t n_expert, int64_t top_k,
    int64_t parts, int64_t grp, int ncls, int sorted_a, int ag_shift,
    bool a_contig16, int64_t a_rs, bool off_i32_contig) {
    constexpr int kBM  = 8;
    constexpr int kTN  = 16 * TN_ROWS;
    constexpr int kNpt = 4; /* 128 * 4 = 512 >= n_expert */

    const int64_t rt_global = static_cast<int64_t>(blockIdx.x);
    const int64_t fy        = N_out / parts;
    const int64_t f_tiles   = (fy + kTN - 1) / kTN;
    if (rt_global >= parts * f_tiles) return;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int r        = tid >> 3; /* 0..15 sub-warp index */
    const int sub_lane = tid & 7;  /* 0..7 lane along 128B K group */

    const int64_t pp       = (parts > 1) ? (rt_global / f_tiles) : 0;
    const int64_t lt       = (parts > 1) ? (rt_global % f_tiles) : rt_global;
    const int64_t y_col0   = pp * fy + lt * kTN;
    const int     y_n_live = static_cast<int>((lt * kTN + kTN <= fy) ? kTN : (fy - lt * kTN));
    const int64_t y_cs     = bw::laststride(yv);

    auto ld_off_clamped = [&](int32_t idx) -> int32_t {
        const int64_t raw = off_i32_contig
            ? static_cast<int64_t>(static_cast<const int32_t*>(off)[idx])
            : bw::ld_int(offv.dtype, off, bw::offlin(offv, idx));
        if (raw <= 0) return 0;
        if (raw >= T) return static_cast<int32_t>(T);
        return static_cast<int32_t>(raw);
    };

    /* Dedicated trailing block zeroes rows past off[n_expert] (dropped/protected slots). */
    if (blockIdx.y == gridDim.y - 1) {
        const int32_t off0 = ld_off_clamped(0);
        const int32_t offN = ld_off_clamped(n_expert);
        const int32_t live_end = (offN > off0) ? offN : off0;
        if (live_end < static_cast<int32_t>(T)) {
            const int64_t n_rows = T - static_cast<int64_t>(live_end);
            for (int64_t idx = tid; idx < n_rows * y_n_live; idx += 128) {
                const int64_t rr = static_cast<int64_t>(live_end) + (idx / y_n_live);
                const int64_t cc = idx % y_n_live;
                bw::st_dt(yv.dtype, Y, rr * y_rs + (y_col0 + cc) * y_cs, 0.0f);
            }
        }
        return;
    }

    /* Parallel 128-thread scan of off[0..n_expert] to map blockIdx.y -> (expert, rs, rlen). */
    int32_t ov[kNpt + 1];
#pragma unroll
    for (int k = 0; k <= kNpt; ++k) {
        const int32_t x = tid * kNpt + k;
        ov[k] = (x <= n_expert) ? ld_off_clamped(x) : static_cast<int32_t>(T);
    }
    int32_t nt[kNpt];
    int32_t cnt = 0;
#pragma unroll
    for (int k = 0; k < kNpt; ++k) {
        const int32_t e_idx = tid * kNpt + k;
        const int32_t len   = (e_idx < n_expert && ov[k + 1] > ov[k]) ? (ov[k + 1] - ov[k]) : 0;
        nt[k] = (len > 0) ? ((len + kBM - 1) / kBM) : 0;
        cnt += nt[k];
    }

    __shared__ int32_t        s_warp_tot[4];
    __shared__ int32_t        s_e;
    __shared__ int32_t        s_run0;
    __shared__ int32_t        s_rlen;
    __shared__ int32_t        s_arow[kBM];
    __shared__ int64_t        s_as_r[kBM];
    __shared__ BwMoeSharedCls s_cl;

    const int32_t inc = warp_incl_scan_i32(cnt, lane);
    if (lane == 31) s_warp_tot[wid] = inc;
    __syncthreads();

    int32_t before = inc - cnt;
    int32_t total_tiles = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int32_t wt = s_warp_tot[w];
        if (w < wid) before += wt;
        total_tiles += wt;
    }

    const int32_t j = static_cast<int32_t>(blockIdx.y);
    if (j >= total_tiles) return; /* block-uniform early exit */

    if (j >= before && j < before + cnt) {
        int32_t rem = j - before;
#pragma unroll
        for (int k = 0; k < kNpt; ++k) {
            if (rem < nt[k]) {
                const int32_t rs_f = ov[k] + rem * kBM;
                const int32_t re_f = (rs_f + kBM < ov[k + 1]) ? (rs_f + kBM) : ov[k + 1];
                s_e    = tid * kNpt + k;
                s_run0 = rs_f;
                s_rlen = re_f - rs_f;
                break;
            }
            rem -= nt[k];
        }
    }
    __syncthreads();

    const int32_t e    = s_e;
    const int64_t rs   = static_cast<int64_t>(s_run0);
    const int     rlen = s_rlen;
    const int64_t n_ag_max = (K_max / grp) >> ag_shift;

    if (tid == 0) {
        const int q      = (ncls == 4) ? (e & 3) : (e & 1);
        const int64_t ix = (ncls == 4) ? (e >> 2) : (e >> 1);
        const BwMoeCls cl = bw_select_moe_cls(c0, c1, c2, c3, ncls, q);
        s_cl.Wp   = reinterpret_cast<const int8_t*>(wtab_ptr(cl.w, cl.w_s0, ix));
        s_cl.Sp   = wtab_ptr(cl.s, cl.s_s0, ix);
        s_cl.Ke   = cl.K;
        s_cl.w_rs = cl.w_rs;
        s_cl.s_rs = cl.s_rs;
        s_cl.fc   = cl.fc;
    }
    if (tid < rlen) {
        const int64_t row_i = rs + tid;
        const int64_t flat  = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, row_i));
        int32_t ar = -1;
        if (flat >= 0) {
            const int64_t tok = sorted_a ? row_i : (flat / top_k);
            if (tok >= 0 && tok < AR) ar = static_cast<int32_t>(tok);
        }
        s_arow[tid] = ar;
        s_as_r[tid] = (ar >= 0) ? bw::rowoff(asv, static_cast<int64_t>(ar), n_ag_max) : 0;
    }
    __syncthreads();

    const int64_t cl_fc = s_cl.fc;
    if (lt * kTN >= cl_fc) {
        for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
            const int m = idx / y_n_live;
            const int c = idx % y_n_live;
            bw::st_dt(yv.dtype, Y, (rs + m) * y_rs + (y_col0 + c) * y_cs, 0.0f);
        }
        return;
    }

    const int n_live = static_cast<int>((lt * kTN + kTN <= cl_fc) ? kTN : (cl_fc - lt * kTN));
    if (r >= n_live) {
        if (sub_lane == 0) {
            for (int m = 0; m < rlen; ++m) {
                if (r < y_n_live)
                    bw::st_dt(yv.dtype, Y, (rs + m) * y_rs + (y_col0 + r) * y_cs, 0.0f);
                if constexpr (TN_ROWS == 2) {
                    if (r + 16 < y_n_live)
                        bw::st_dt(yv.dtype, Y, (rs + m) * y_rs + (y_col0 + r + 16) * y_cs, 0.0f);
                }
            }
        }
        return;
    }

    const bool has_r2 = (TN_ROWS == 2) ? (r + 16 < n_live) : false;
    if constexpr (TN_ROWS == 2) {
        if (!has_r2 && (r + 16 < y_n_live) && sub_lane == 0) {
            for (int m = 0; m < rlen; ++m) {
                bw::st_dt(yv.dtype, Y, (rs + m) * y_rs + (y_col0 + r + 16) * y_cs, 0.0f);
            }
        }
    }

    const int8_t*  Wp   = s_cl.Wp;
    const uint8_t* Sp   = s_cl.Sp;
    const int64_t  nkb  = s_cl.Ke / grp;
    const int64_t  w_rs = s_cl.w_rs;
    const int64_t  s_rs = s_cl.s_rs;
    const int      n_sub = (grp == 256) ? 2 : 1;
    const bool     w_aligned16 = ((w_rs & 15) == 0) && ((reinterpret_cast<uintptr_t>(Wp) & 15u) == 0);
    const int64_t  w_row0 = pp * cl_fc + lt * kTN + r;
    const int64_t  w_row1 = (TN_ROWS == 2 && has_r2) ? (w_row0 + 16) : w_row0;
    const float*   As_f32 = static_cast<const float*>(As);
    const int64_t  as_ls  = bw::laststride(asv);
    const unsigned sub_mask = 0xFFu << ((r & 3) * 8);

    if (rlen == 1) {
        bw_moe_i8a8_run_compute_and_store<TN_ROWS, 1>(
            A, av, As_f32, as_ls, Wp, Sp, ws_dt, w_rs, s_rs,
            w_row0, w_row1, has_r2, nkb, grp, n_sub, ag_shift,
            K_max, a_contig16, w_aligned16, a_rs, s_arow, s_as_r, rlen,
            sub_lane, sub_mask, Y, yv, y_rs, y_cs, rs, y_col0, r);
    } else if (rlen == 2) {
        bw_moe_i8a8_run_compute_and_store<TN_ROWS, 2>(
            A, av, As_f32, as_ls, Wp, Sp, ws_dt, w_rs, s_rs,
            w_row0, w_row1, has_r2, nkb, grp, n_sub, ag_shift,
            K_max, a_contig16, w_aligned16, a_rs, s_arow, s_as_r, rlen,
            sub_lane, sub_mask, Y, yv, y_rs, y_cs, rs, y_col0, r);
    } else if (rlen <= 4) {
        bw_moe_i8a8_run_compute_and_store<TN_ROWS, 4>(
            A, av, As_f32, as_ls, Wp, Sp, ws_dt, w_rs, s_rs,
            w_row0, w_row1, has_r2, nkb, grp, n_sub, ag_shift,
            K_max, a_contig16, w_aligned16, a_rs, s_arow, s_as_r, rlen,
            sub_lane, sub_mask, Y, yv, y_rs, y_cs, rs, y_col0, r);
    } else {
        bw_moe_i8a8_run_compute_and_store<TN_ROWS, 8>(
            A, av, As_f32, as_ls, Wp, Sp, ws_dt, w_rs, s_rs,
            w_row0, w_row1, has_r2, nkb, grp, n_sub, ag_shift,
            K_max, a_contig16, w_aligned16, a_rs, s_arow, s_as_r, rlen,
            sub_lane, sub_mask, Y, yv, y_rs, y_cs, rs, y_col0, r);
    }
}

/* Fallback per-slot zero-spill decode kernel for moe_gemm_i8a8[_mod4] when n_expert > 512, T <= 64. */
__global__ __launch_bounds__(128, 8) void bw_moe_gemm_i8a8_decode_kernel(
    const void* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    BwMoeCls c0, BwMoeCls c1, BwMoeCls c2, BwMoeCls c3,
    uint32_t ws_dt,
    const void* __restrict__ sorted, bw::TensorView sv,
    const void* __restrict__ off, bw::TensorView offv,
    void* __restrict__ Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N_out, int64_t K_max, int32_t n_expert, int64_t top_k,
    int64_t parts, int64_t grp, int ncls, int sorted_a, int ag_shift,
    bool a_contig16, int64_t a_rs) {
    const int64_t rt_global = static_cast<int64_t>(blockIdx.x);
    const int64_t i         = static_cast<int64_t>(blockIdx.y);
    if (i >= T) return;

    const int64_t fy      = N_out / parts;
    const int64_t f_tiles = (fy + 15) / 16;
    if (rt_global >= parts * f_tiles) return;

    const int tid      = threadIdx.x;
    const int r        = tid >> 3;   /* 0..15 output row within tile */
    const int sub_lane = tid & 7;    /* 0..7 lane along K group (8 x 16B = 128B) */

    const int64_t pp       = (parts > 1) ? (rt_global / f_tiles) : 0;
    const int64_t lt       = (parts > 1) ? (rt_global % f_tiles) : rt_global;
    const int64_t y_col0   = pp * fy + lt * 16;
    const int     y_n_live = static_cast<int>((lt * 16 + 16 <= fy) ? 16 : (fy - lt * 16));
    const int64_t y_cs     = bw::laststride(yv);

    __shared__ int32_t        s_e;
    __shared__ int64_t        s_ar;
    __shared__ BwMoeSharedCls s_cl;
    if (tid == 0) {
        const int64_t flat = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i));
        int32_t ex_out = -1;
        int64_t ar_out = -1;
        if (flat >= 0) {
            const int32_t ex  = find_expert(off, offv, n_expert, static_cast<int32_t>(i));
            const int64_t tok = sorted_a ? i : (flat / top_k);
            if (ex >= 0 && tok >= 0 && tok < AR) { ex_out = ex; ar_out = tok; }
        }
        s_e  = ex_out;
        s_ar = ar_out;
        if (ex_out >= 0) {
            const int q      = (ncls == 4) ? (ex_out & 3) : (ex_out & 1);
            const int64_t ix = (ncls == 4) ? (ex_out >> 2) : (ex_out >> 1);
            const BwMoeCls cl = bw_select_moe_cls(c0, c1, c2, c3, ncls, q);
            s_cl.Wp   = reinterpret_cast<const int8_t*>(wtab_ptr(cl.w, cl.w_s0, ix));
            s_cl.Sp   = wtab_ptr(cl.s, cl.s_s0, ix);
            s_cl.Ke   = cl.K;
            s_cl.w_rs = cl.w_rs;
            s_cl.s_rs = cl.s_rs;
            s_cl.fc   = cl.fc;
        }
    }
    __syncthreads();

    const int32_t e  = s_e;
    const int64_t ar = s_ar;

    if (e < 0) {
        if (sub_lane == 0 && r < y_n_live) {
            const int64_t off0 = bw::ld_int(offv.dtype, off, bw::offlin(offv, 0));
            if (i >= off0) bw::st_dt(yv.dtype, Y, i * y_rs + (y_col0 + r) * y_cs, 0.0f);
        }
        return;
    }

    const int64_t cl_fc = s_cl.fc;
    if (lt * 16 >= cl_fc) {
        if (sub_lane == 0 && r < y_n_live)
            bw::st_dt(yv.dtype, Y, i * y_rs + (y_col0 + r) * y_cs, 0.0f);
        return;
    }

    const int n_live = static_cast<int>((lt * 16 + 16 <= cl_fc) ? 16 : (cl_fc - lt * 16));
    if (r >= n_live) {
        if (sub_lane == 0 && r < y_n_live)
            bw::st_dt(yv.dtype, Y, i * y_rs + (y_col0 + r) * y_cs, 0.0f);
        return;
    }

    const int64_t  w_row = pp * cl_fc + lt * 16 + r;
    const int8_t*  Wp    = s_cl.Wp;
    const uint8_t* Sp    = s_cl.Sp;
    const int64_t  Ke    = s_cl.Ke;
    const int64_t  nkb   = Ke / grp;
    const int64_t  w_rs  = s_cl.w_rs;
    const int64_t  s_rs  = s_cl.s_rs;
    const int      n_sub = (grp == 256) ? 2 : 1;

    const int64_t n_ag_max = (K_max / grp) >> ag_shift;
    const int64_t as_r     = bw::rowoff(asv, ar, n_ag_max);
    const int64_t as_ls    = bw::laststride(asv);

    const bool w_aligned16 = ((w_rs & 15) == 0) && ((reinterpret_cast<uintptr_t>(Wp) & 15u) == 0);
    const int8_t* W_row_p  = Wp + w_row * w_rs;
    const int8_t* A_row_p  = a_contig16 ? (reinterpret_cast<const int8_t*>(A) + ar * a_rs) : nullptr;

    const unsigned sub_mask = 0xFFu << ((r & 3) * 8);
    float acc = 0.0f;
    if (a_contig16 && w_aligned16) {
        for (int64_t kb = 0; kb < nkb; ++kb) {
            int32_t dot = 0;
            const int64_t kbase = kb * grp + sub_lane * 16;
            if (n_sub == 1) {
                const int4 a16 = *reinterpret_cast<const int4*>(A_row_p + kbase);
                const int4 w16 = *reinterpret_cast<const int4*>(W_row_p + kbase);
                dot = bw_dp4a_s32(a16.x, w16.x, dot);
                dot = bw_dp4a_s32(a16.y, w16.y, dot);
                dot = bw_dp4a_s32(a16.z, w16.z, dot);
                dot = bw_dp4a_s32(a16.w, w16.w, dot);
            } else {
                const int4 a16_0 = *reinterpret_cast<const int4*>(A_row_p + kbase);
                const int4 w16_0 = *reinterpret_cast<const int4*>(W_row_p + kbase);
                dot = bw_dp4a_s32(a16_0.x, w16_0.x, dot);
                dot = bw_dp4a_s32(a16_0.y, w16_0.y, dot);
                dot = bw_dp4a_s32(a16_0.z, w16_0.z, dot);
                dot = bw_dp4a_s32(a16_0.w, w16_0.w, dot);
                const int4 a16_1 = *reinterpret_cast<const int4*>(A_row_p + kbase + 128);
                const int4 w16_1 = *reinterpret_cast<const int4*>(W_row_p + kbase + 128);
                dot = bw_dp4a_s32(a16_1.x, w16_1.x, dot);
                dot = bw_dp4a_s32(a16_1.y, w16_1.y, dot);
                dot = bw_dp4a_s32(a16_1.z, w16_1.z, dot);
                dot = bw_dp4a_s32(a16_1.w, w16_1.w, dot);
            }
            /* Exact 8-lane subgroup int32 sum (zero __syncthreads, zero SMEM). */
            dot += __shfl_xor_sync(sub_mask, dot, 4);
            dot += __shfl_xor_sync(sub_mask, dot, 2);
            dot += __shfl_xor_sync(sub_mask, dot, 1);
            if (sub_lane == 0) {
                const float as_v = bw::ld_dt(asv.dtype, As, as_r + (kb >> ag_shift) * as_ls);
                const float ws_v = bw::ld_dt(ws_dt, Sp, w_row * s_rs + kb);
                acc = fmaf(static_cast<float>(dot), as_v * ws_v, acc);
            }
        }
    } else {
        const bool a_c4 = (av.rank == 2 && av.shape[1] == K_max && av.stride[1] == 1 &&
                           (av.stride[0] & 3) == 0 && (reinterpret_cast<uintptr_t>(A) & 3u) == 0);
        for (int64_t kb = 0; kb < nkb; ++kb) {
            int32_t dot = 0;
            for (int sub = 0; sub < n_sub; ++sub) {
                const int64_t kbase = kb * grp + static_cast<int64_t>(sub) * 128 + sub_lane * 16;
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int64_t kc = kbase + q4 * 4;
                    const int32_t a4 = a_contig16
                        ? *reinterpret_cast<const int32_t*>(A_row_p + kc)
                        : moe_load_a4(A, av, ar, K_max, kc, a_c4);
                    int32_t w4 = 0;
                    if (((w_rs & 3) == 0) && ((reinterpret_cast<uintptr_t>(Wp) & 3u) == 0)) {
                        w4 = *reinterpret_cast<const int32_t*>(W_row_p + kc);
                    } else {
                        const uint32_t b0 = static_cast<uint8_t>(W_row_p[kc + 0]);
                        const uint32_t b1 = static_cast<uint8_t>(W_row_p[kc + 1]);
                        const uint32_t b2 = static_cast<uint8_t>(W_row_p[kc + 2]);
                        const uint32_t b3 = static_cast<uint8_t>(W_row_p[kc + 3]);
                        w4 = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                    }
                    dot = bw_dp4a_s32(a4, w4, dot);
                }
            }
            dot += __shfl_xor_sync(sub_mask, dot, 4);
            dot += __shfl_xor_sync(sub_mask, dot, 2);
            dot += __shfl_xor_sync(sub_mask, dot, 1);
            if (sub_lane == 0) {
                const float as_v = bw::ld_dt(asv.dtype, As, as_r + (kb >> ag_shift) * as_ls);
                const float ws_v = bw::ld_dt(ws_dt, Sp, w_row * s_rs + kb);
                acc = fmaf(static_cast<float>(dot), as_v * ws_v, acc);
            }
        }
    }

    if (sub_lane == 0) {
        bw::st_dt(yv.dtype, Y, i * y_rs + (y_col0 + r) * y_cs, acc);
    }
}

/* ================================================================== 6. moe_gemm_i8a8[_mod4] (IMMA + dp4a) */

__global__ __launch_bounds__(128) void bw_moe_gemm_i8a8_kernel(
    const void* A, bw::TensorView av, const void* As, bw::TensorView asv,
    BwMoeCls c0, BwMoeCls c1, BwMoeCls c2, BwMoeCls c3,
    uint32_t ws_dt,
    const void* sorted, bw::TensorView sv,
    const void* off, bw::TensorView offv,
    void* Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N_out, int64_t K_max, int32_t n_expert, int64_t top_k,
    int64_t parts, int64_t grp, int ncls, int sorted_a, int ag_shift, bool a_contig, bool dot_wide) {
    constexpr int kWarps = 4;

    const int64_t fy      = N_out / parts;
    const int64_t f_tiles = (fy + 15) / 16;
    const int64_t n_tiles = parts * f_tiles;
    const int64_t bid     = static_cast<int64_t>(blockIdx.x);
    const int64_t i0      = (bid / n_tiles) * 16;
    const int64_t rt_global = bid % n_tiles;
    if (i0 >= T || rt_global >= n_tiles) return;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;

    const int64_t pp      = (parts > 1) ? (rt_global / f_tiles) : 0;
    const int64_t lt      = (parts > 1) ? (rt_global % f_tiles) : rt_global;
    const int64_t y_col0  = pp * fy + lt * 16;
    const int m_live      = static_cast<int>((i0 + 16 < T) ? 16 : (T - i0));
    const int y_n_live    = static_cast<int>((lt * 16 + 16 <= fy) ? 16 : (fy - lt * 16));

    __shared__ int32_t s_exp[16];
    __shared__ int64_t s_arow[16];
    union SharedBuf {
        struct {
            alignas(16) int8_t W[kWarps][16][144];
            alignas(16) int8_t A[kWarps][16][144];
        } tile;
        float red[kWarps][16][16];
    };
    __shared__ SharedBuf sm;

    if (tid < 16) {
        int32_t e = -1;
        int64_t ar = -1;
        if (tid < m_live) {
            const int64_t flat = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i0 + tid));
            if (flat >= 0) {
                const int32_t ex = find_expert(off, offv, n_expert, static_cast<int32_t>(i0 + tid));
                const int64_t tok = sorted_a ? (i0 + tid) : (flat / top_k);
                if (ex >= 0 && tok >= 0 && tok < AR) { e = ex; ar = tok; }
            }
        }
        s_exp[tid]  = e;
        s_arow[tid] = ar;
    }
    __syncthreads();

    const int64_t y_cs  = bw::laststride(yv);
    const int64_t as_ls = bw::laststride(asv);
    const int64_t n_ag_max = (K_max / grp) >> ag_shift;
    const int64_t off0  = bw::ld_int(offv.dtype, off, bw::offlin(offv, 0));

    for (int idx = tid; idx < m_live * y_n_live; idx += 128) {
        const int r = idx / y_n_live;
        const int c = idx % y_n_live;
        if (s_exp[r] < 0 && (i0 + r) >= off0)
            bw::st_dt(yv.dtype, Y, (i0 + r) * y_rs + (y_col0 + c) * y_cs, 0.0f);
    }

    BwMoeCls cls_arr[4] = { c0, c1, c2, c3 };
    int r0 = 0;
    while (r0 < m_live) {
        const int32_t e = s_exp[r0];
        if (e < 0) { ++r0; continue; }
        int r1 = r0 + 1;
        while (r1 < m_live && s_exp[r1] == e) ++r1;
        const int rlen = r1 - r0;

        const int q = (ncls == 4) ? (e & 3) : (e & 1);
        const int64_t ix = (ncls == 4) ? (e >> 2) : (e >> 1);
        const BwMoeCls& cl = cls_arr[q];

        if (lt * 16 >= cl.fc) {
            for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
                const int rr = idx / y_n_live;
                const int c  = idx % y_n_live;
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, 0.0f);
            }
            r0 = r1;
            continue;
        }

        const int n_live  = static_cast<int>((lt * 16 + 16 <= cl.fc) ? 16 : (cl.fc - lt * 16));
        const int64_t w_r0 = pp * cl.fc + lt * 16;
        const int8_t* Wp  = reinterpret_cast<const int8_t*>(wtab_ptr(cl.w, cl.w_s0, ix));
        const uint8_t* Sp = wtab_ptr(cl.s, cl.s_s0, ix);
        const int64_t Ke  = cl.K;
        const int64_t nkb = Ke / grp;
        const int64_t w_rs = cl.w_rs;
        const int64_t s_rs = cl.s_rs;
        const bool fast_ok = ((grp == 128 || grp == 256) && (w_rs & 3) == 0 &&
                              (reinterpret_cast<uintptr_t>(Wp) & 3u) == 0);
        const int n_sub = (grp == 256) ? 2 : 1;

        if (!dot_wide && fast_ok && rlen <= 2) {
            /* Decode fast path (grp == 128 or IQ8R grp == 256): dp4a.s32.s32, ZERO SMEM transpose! */
            float acc[16][2];
#pragma unroll
            for (int r = 0; r < 16; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; }

            const int64_t ar0   = s_arow[r0];
            const int64_t ar1   = (rlen > 1) ? s_arow[r0 + 1] : ar0;
            const int64_t as_r0 = bw::rowoff(asv, ar0, n_ag_max);
            const int64_t as_r1 = (rlen > 1) ? bw::rowoff(asv, ar1, n_ag_max) : 0;

            for (int64_t kb = wid; kb < nkb; kb += kWarps) {
                const int64_t as_kb = kb >> ag_shift;
                const float as0 = bw::ld_dt(asv.dtype, As, as_r0 + as_kb * as_ls);
                const float as1 = (rlen > 1) ? bw::ld_dt(asv.dtype, As, as_r1 + as_kb * as_ls) : 0.0f;

                int32_t d0[16];
                int32_t d1[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) { d0[r] = 0; d1[r] = 0; }

                for (int sub = 0; sub < n_sub; ++sub) {
                    const int64_t k_col = kb * grp + static_cast<int64_t>(sub) * 128 + lane * 4;
                    const int32_t a4_0  = moe_load_a4(A, av, ar0, K_max, k_col, a_contig);
                    const int32_t a4_1  = (rlen > 1) ? moe_load_a4(A, av, ar1, K_max, k_col, a_contig) : 0;
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        if (r < n_live) {
                            const int32_t w4 = *reinterpret_cast<const int32_t*>(Wp + (w_r0 + r) * w_rs + k_col);
                            d0[r] = bw_dp4a_s32(a4_0, w4, d0[r]);
                            if (rlen > 1) d1[r] = bw_dp4a_s32(a4_1, w4, d1[r]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r < n_live) {
                        const float ws = bw::ld_dt(ws_dt, Sp, (w_r0 + r) * s_rs + kb);
                        acc[r][0] = fmaf(static_cast<float>(d0[r]), as0 * ws, acc[r][0]);
                        if (rlen > 1) acc[r][1] = fmaf(static_cast<float>(d1[r]), as1 * ws, acc[r][1]);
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
            /* Prefill IMMA path (both grp == 128 and IQ8R grp == 256!). */
            float acc[2][4];
            acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
            acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

            const int64_t as_r0 = (groupID < rlen)     ? bw::rowoff(asv, s_arow[r0 + groupID], n_ag_max)     : 0;
            const int64_t as_r8 = (groupID + 8 < rlen) ? bw::rowoff(asv, s_arow[r0 + groupID + 8], n_ag_max) : 0;

            for (int64_t kb = wid; kb < nkb; kb += kWarps) {
                int32_t cc[2][4];
                cc[0][0] = cc[0][1] = cc[0][2] = cc[0][3] = 0;
                cc[1][0] = cc[1][1] = cc[1][2] = cc[1][3] = 0;

                for (int sub = 0; sub < n_sub; ++sub) {
                    const int64_t k_col = kb * grp + static_cast<int64_t>(sub) * 128 + lane * 4;
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const uint32_t w4 = (r < n_live)
                            ? *reinterpret_cast<const uint32_t*>(Wp + (w_r0 + r) * w_rs + k_col)
                            : 0u;
                        *reinterpret_cast<uint32_t*>(&sm.tile.W[wid][r][lane * 4]) = w4;
                    }
#pragma unroll
                    for (int m = 0; m < 16; ++m) {
                        const uint32_t a4 = (m < rlen)
                            ? static_cast<uint32_t>(moe_load_a4(A, av, s_arow[r0 + m], K_max, k_col, a_contig))
                            : 0u;
                        *reinterpret_cast<uint32_t*>(&sm.tile.A[wid][m][lane * 4]) = a4;
                    }
                    __syncwarp();

#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int kk = 0; kk < 128; kk += 32) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + tid4 * 4]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + tid4 * 4]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + 16 + tid4 * 4]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + 16 + tid4 * 4]);
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 16 + tid4 * 4]);
                            bw_mma_s8_m16n8k32(cc[nt][0], cc[nt][1], cc[nt][2], cc[nt][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    __syncwarp();
                }

                const int64_t as_kb = kb >> ag_shift;
                const float as0 = (groupID < rlen)     ? bw::ld_dt(asv.dtype, As, as_r0 + as_kb * as_ls) : 0.0f;
                const float as8 = (groupID + 8 < rlen) ? bw::ld_dt(asv.dtype, As, as_r8 + as_kb * as_ls) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n0 = nt * 8 + tid4 * 2;
                    const float ws0 = (n0 + 0 < n_live) ? bw::ld_dt(ws_dt, Sp, (w_r0 + n0 + 0) * s_rs + kb) : 0.0f;
                    const float ws1 = (n0 + 1 < n_live) ? bw::ld_dt(ws_dt, Sp, (w_r0 + n0 + 1) * s_rs + kb) : 0.0f;
                    acc[nt][0] = fmaf(static_cast<float>(cc[nt][0]), as0 * ws0, acc[nt][0]);
                    acc[nt][1] = fmaf(static_cast<float>(cc[nt][1]), as0 * ws1, acc[nt][1]);
                    acc[nt][2] = fmaf(static_cast<float>(cc[nt][2]), as8 * ws0, acc[nt][2]);
                    acc[nt][3] = fmaf(static_cast<float>(cc[nt][3]), as8 * ws1, acc[nt][3]);
                }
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
            /* Generic unaligned / non-{128,256} group-size fallback. */
            for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
                const int rr = idx / y_n_live;
                const int c  = idx % y_n_live;
                if (c >= n_live) {
                    bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, 0.0f);
                    continue;
                }
                const int64_t ar = s_arow[r0 + rr];
                const int64_t as_r = bw::rowoff(asv, ar, n_ag_max);
                const int64_t ab = bw::rowoff(av, ar, K_max), as = bw::laststride(av);
                float sum = 0.0f;
                for (int64_t kb = 0; kb < nkb; ++kb) {
                    int32_t dot = 0;
                    const int64_t k0 = kb * grp;
                    for (int64_t k = 0; k < grp; ++k) {
                        const int32_t av_i = static_cast<int8_t>(bw::ld_int(RAD_I8, A, ab + (k0 + k) * as));
                        const int32_t wv_i = Wp[(w_r0 + c) * w_rs + k0 + k];
                        dot += av_i * wv_i;
                    }
                    const float asc = bw::ld_dt(asv.dtype, As, as_r + (kb >> ag_shift) * as_ls);
                    const float wsc = bw::ld_dt(ws_dt, Sp, (w_r0 + c) * s_rs + kb);
                    sum = fmaf(static_cast<float>(dot), asc * wsc, sum);
                }
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, sum);
            }
            __syncthreads();
        }
        r0 = r1;
    }
}

/* ================================================================== 7. moe_gemm_w4a8 */

__device__ __forceinline__ int32_t bw_w4_nibble(const uint8_t* row, int64_t k) {
    const int32_t nib = (k & 1) ? ((row[k >> 1] >> 4) & 0xF) : (row[k >> 1] & 0xF);
    return (nib >= 8) ? (nib - 16) : nib;
}

__global__ __launch_bounds__(128) void bw_moe_gemm_w4a8_kernel(
    const void* A, bw::TensorView av, const void* As, bw::TensorView asv,
    BwMoeCls c0, BwMoeCls c1,
    const void* sorted, bw::TensorView sv,
    const void* off, bw::TensorView offv,
    void* Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N, int64_t K, int32_t n_expert, int64_t top_k,
    int sorted_a, int is_e4m3) {
    /* 1 warp per (sorted row i, output col n), grid-strided for arbitrary T*N. */
    const int lane         = threadIdx.x & 31;
    const int64_t w_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const int64_t y_cs     = bw::laststride(yv);
    const int64_t nkb      = K / 128;
    const int64_t off0     = bw::ld_int(offv.dtype, off, bw::offlin(offv, 0));

    for (int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         widx < T * N; widx += w_stride) {
        const int64_t i = widx / N;
        const int64_t n = widx % N;
        const int64_t flat = bw::ld_int(sv.dtype, sorted, bw::offlin(sv, i));
        const int64_t src  = (flat >= 0) ? (sorted_a ? i : (flat / top_k)) : -1;
        const int32_t e    = (src >= 0 && src < AR)
            ? find_expert(off, offv, n_expert, static_cast<int32_t>(i)) : -1;
        if (e < 0) {
            if (lane == 0 && i >= off0) bw::st_dt(yv.dtype, Y, i * y_rs + n * y_cs, 0.0f);
            continue;
        }

        const BwMoeCls& cl = (e & 1) ? c1 : c0;
        const int64_t ix   = e >> 1;
        const uint8_t* Wp  = wtab_ptr(cl.w, cl.w_s0, ix);
        const uint16_t* Sp = reinterpret_cast<const uint16_t*>(wtab_ptr(cl.s, cl.s_s0, ix));

        const uint8_t*  wrow  = Wp + static_cast<size_t>(n) * static_cast<size_t>(cl.w_rs) / 2;
        const uint16_t* wsrow = Sp + static_cast<size_t>(n) * static_cast<size_t>(cl.s_rs);
        const int64_t ab   = bw::rowoff(av, src, K), as_s = bw::laststride(av);
        const int64_t as_b = bw::rowoff(asv, src, nkb), as_ls = bw::laststride(asv);

        float acc = 0.0f;
        for (int64_t b = 0; b < nkb; ++b) {
            const int64_t k0 = b * 128 + lane * 4;
            const float wsc  = bw::bf16_to_f32(wsrow[b]);
            const float asc  = bw::ld_dt(asv.dtype, As, as_b + b * as_ls);
            if (is_e4m3) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float af = bw::ld_dt(RAD_F8E4M3, A, ab + (k0 + j) * as_s);
                    dot = fmaf(af, static_cast<float>(bw_w4_nibble(wrow, k0 + j)), dot);
                }
                const float gdot = bw::warp_sum_f32(dot);
                acc = fmaf(gdot * asc, wsc, acc);
            } else {
                int32_t w4 = 0, a4 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int8_t wv   = static_cast<int8_t>(bw_w4_nibble(wrow, k0 + j));
                    const int8_t av_b = static_cast<int8_t>(bw::ld_int(RAD_I8, A, ab + (k0 + j) * as_s));
                    w4 |= static_cast<int32_t>(static_cast<uint8_t>(wv)) << (j * 8);
                    a4 |= static_cast<int32_t>(static_cast<uint8_t>(av_b)) << (j * 8);
                }
                const int32_t sub = warp_sum_i32(bw_dp4a_s32(a4, w4, 0));
                acc = fmaf(static_cast<float>(sub) * asc, wsc, acc);
            }
        }
        if (lane == 0) bw::st_dt(yv.dtype, Y, i * y_rs + n * y_cs, acc);
    }
}

/* ================================================================== 8. moe_gemm_fp8[_mod4] (sm_120 FP8 MMA) */

/* Run-aware grouped FP8 MoE kernel (1 CTA = 4 warps = 128 threads per 16 sorted rows x 16 cols):
 *   - rlen <= 2 (decode): vectorized 4-byte E4M3 loads + cvt.rn.f16x2.e4m3x2 FMA, 4-warp K-split
 *   - rlen > 2 (prefill): native sm_120 mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
 *   - fallback: scalar loop for unaligned pointers or non-{32,64,128,256} group sizes. */
__global__ __launch_bounds__(128) void bw_moe_gemm_fp8_kernel(
    const void* A, bw::TensorView av, const void* As, bw::TensorView asv,
    BwMoeCls c0, BwMoeCls c1, BwMoeCls c2, BwMoeCls c3,
    uint32_t ws_dt,
    const void* sorted, bw::TensorView sv,
    const void* off, bw::TensorView offv,
    void* Y, bw::TensorView yv, int64_t y_rs,
    int64_t T, int64_t AR, int64_t N_out, int64_t K_max, int32_t n_expert, int64_t top_k,
    int64_t parts, int64_t grp, int ncls, int sorted_a, int ag_shift, bool a_contig, bool dot_wide) {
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
            alignas(16) uint8_t W[kWarps][16][144];
            alignas(16) uint8_t A[kWarps][16][144];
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
                const int32_t ex  = find_expert(off, offv, n_expert, static_cast<int32_t>(i0 + tid));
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
    const int64_t n_as  = (K_max / grp) >> ag_shift;
    const int64_t off0  = bw::ld_int(offv.dtype, off, bw::offlin(offv, 0));

    /* Zero dropped rows in [0, m_live) ONLY at or after off[0] so protected-expert slices
     * (where off[0] > 0) preserve rows owned by regular experts. */
    for (int idx = tid; idx < m_live * y_n_live; idx += 128) {
        const int r = idx / y_n_live;
        const int c = idx % y_n_live;
        if (s_exp[r] < 0 && (i0 + r) >= off0)
            bw::st_dt(yv.dtype, Y, (i0 + r) * y_rs + (y_col0 + c) * y_cs, 0.0f);
    }

    BwMoeCls cls_arr[4] = { c0, c1, c2, c3 };
    int r0 = 0;
    while (r0 < m_live) {
        const int32_t e = s_exp[r0];
        if (e < 0) { ++r0; continue; }
        int r1 = r0 + 1;
        while (r1 < m_live && s_exp[r1] == e) ++r1;
        const int rlen = r1 - r0;

        const int q = (ncls == 4) ? (e & 3) : (e & 1);
        const int64_t ix = (ncls == 4) ? (e >> 2) : (e >> 1);
        const BwMoeCls& cl = cls_arr[q];

        if (lt * 16 >= cl.fc) {
            for (int idx = tid; idx < rlen * y_n_live; idx += 128) {
                const int rr = idx / y_n_live;
                const int c  = idx % y_n_live;
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, 0.0f);
            }
            r0 = r1;
            continue;
        }

        const int n_live    = static_cast<int>((lt * 16 + 16 <= cl.fc) ? 16 : (cl.fc - lt * 16));
        const int64_t w_r0  = pp * cl.fc + lt * 16;
        const uint8_t* Wp   = wtab_ptr(cl.w, cl.w_s0, ix);
        const uint8_t* Sp   = wtab_ptr(cl.s, cl.s_s0, ix);
        const int64_t Ke    = cl.K;
        const int64_t nkb   = Ke / grp;
        const int64_t w_rs  = cl.w_rs;
        const int64_t s_rs  = cl.s_rs;
        const bool fast_ok  = ((grp == 32 || grp == 64 || grp == 128 || grp == 256) &&
                               (w_rs & 3) == 0 && (reinterpret_cast<uintptr_t>(Wp) & 3u) == 0);
        const int sub_k     = (grp == 256) ? 128 : static_cast<int>(grp);
        const int n_sub     = (grp == 256) ? 2 : 1;

        if (!dot_wide && fast_ok && rlen <= 2) {
            /* Decode fast path (rlen <= 2): vectorized 4-byte E4M3 loads, 4-warp K-split. */
            float acc[16][2];
#pragma unroll
            for (int r = 0; r < 16; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; }

            const int64_t ar0   = s_arow[r0];
            const int64_t ar1   = (rlen > 1) ? s_arow[r0 + 1] : ar0;
            const int64_t as_r0 = As ? bw::rowoff(asv, ar0, n_as) : 0;
            const int64_t as_r1 = (As && rlen > 1) ? bw::rowoff(asv, ar1, n_as) : 0;

            for (int64_t kb = wid; kb < nkb; kb += kWarps) {
                const int64_t as_kb = kb >> ag_shift;
                const float as0 = As ? bw::ld_dt(asv.dtype, As, as_r0 + as_kb * as_ls) : 1.0f;
                const float as1 = (rlen > 1) ? (As ? bw::ld_dt(asv.dtype, As, as_r1 + as_kb * as_ls) : 1.0f) : 0.0f;

                float d0[16], d1[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) { d0[r] = 0.0f; d1[r] = 0.0f; }

                for (int sub = 0; sub < n_sub; ++sub) {
                    if (lane * 4 < sub_k) {
                        const int64_t k_col = kb * grp + static_cast<int64_t>(sub) * 128 + lane * 4;
                        const uint32_t a4_0 = moe_load_fp8_4(A, av, ar0, K_max, k_col, a_contig);
                        float af0, af1, af2, af3;
                        bw_e4m3x4_to_f32x4(a4_0, af0, af1, af2, af3);
                        float bf0 = 0.0f, bf1 = 0.0f, bf2 = 0.0f, bf3 = 0.0f;
                        if (rlen > 1) {
                            const uint32_t a4_1 = moe_load_fp8_4(A, av, ar1, K_max, k_col, a_contig);
                            bw_e4m3x4_to_f32x4(a4_1, bf0, bf1, bf2, bf3);
                        }
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            if (r < n_live) {
                                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(Wp + (w_r0 + r) * w_rs + k_col);
                                float wf0, wf1, wf2, wf3;
                                bw_e4m3x4_to_f32x4(w4, wf0, wf1, wf2, wf3);
                                d0[r] = fmaf(af0, wf0, fmaf(af1, wf1, fmaf(af2, wf2, fmaf(af3, wf3, d0[r]))));
                                if (rlen > 1) {
                                    d1[r] = fmaf(bf0, wf0, fmaf(bf1, wf1, fmaf(bf2, wf2, fmaf(bf3, wf3, d1[r]))));
                                }
                            }
                        }
                    }
                }
                if (lane * 4 < sub_k) {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        if (r < n_live) {
                            const int64_t sr = (cl.s_rblk > 1) ? ((w_r0 + r) / cl.s_rblk) : (w_r0 + r);
                            const float ws   = Sp ? bw::ld_dt(ws_dt, Sp, sr * s_rs + kb) : 1.0f;
                            acc[r][0] = fmaf(d0[r] * as0, ws, acc[r][0]);
                            if (rlen > 1) acc[r][1] = fmaf(d1[r] * as1, ws, acc[r][1]);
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
            /* Prefill native sm_120 FP8 Tensor Core path: mma.sync.aligned.m16n8k32.f32.e4m3.e4m3.f32. */
            float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

            const int64_t as_r0 = (As && groupID < rlen)     ? bw::rowoff(asv, s_arow[r0 + groupID], n_as)     : 0;
            const int64_t as_r8 = (As && groupID + 8 < rlen) ? bw::rowoff(asv, s_arow[r0 + groupID + 8], n_as) : 0;

            for (int64_t kb = wid; kb < nkb; kb += kWarps) {
                float sub_acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

                for (int sub = 0; sub < n_sub; ++sub) {
                    if (lane * 4 < sub_k) {
                        const int64_t k_col = kb * grp + static_cast<int64_t>(sub) * 128 + lane * 4;
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            const uint32_t w4 = (r < n_live)
                                ? *reinterpret_cast<const uint32_t*>(Wp + (w_r0 + r) * w_rs + k_col)
                                : 0u;
                            *reinterpret_cast<uint32_t*>(&sm.tile.W[wid][r][lane * 4]) = w4;
                        }
#pragma unroll
                        for (int m = 0; m < 16; ++m) {
                            const uint32_t a4 = (m < rlen)
                                ? moe_load_fp8_4(A, av, s_arow[r0 + m], K_max, k_col, a_contig)
                                : 0u;
                            *reinterpret_cast<uint32_t*>(&sm.tile.A[wid][m][lane * 4]) = a4;
                        }
                    }
                    __syncwarp();

#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        for (int kk = 0; kk < sub_k; kk += 32) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + tid4 * 4]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + tid4 * 4]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + 16 + tid4 * 4]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + 16 + tid4 * 4]);
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 16 + tid4 * 4]);
                            bw_mma_e4m3_m16n8k32(sub_acc[nt][0], sub_acc[nt][1], sub_acc[nt][2], sub_acc[nt][3],
                                                 a0, a1, a2, a3, b0, b1);
                        }
                    }
                    __syncwarp();
                }

                const int64_t as_kb = kb >> ag_shift;
                const float as0 = (groupID < rlen)     ? (As ? bw::ld_dt(asv.dtype, As, as_r0 + as_kb * as_ls) : 1.0f) : 0.0f;
                const float as8 = (groupID + 8 < rlen) ? (As ? bw::ld_dt(asv.dtype, As, as_r8 + as_kb * as_ls) : 1.0f) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n0 = nt * 8 + tid4 * 2;
                    const int64_t sr0 = (cl.s_rblk > 1) ? ((w_r0 + n0) / cl.s_rblk) : (w_r0 + n0);
                    const int64_t sr1 = (cl.s_rblk > 1) ? ((w_r0 + n0 + 1) / cl.s_rblk) : (w_r0 + n0 + 1);
                    const float ws0 = (n0 < n_live)     ? (Sp ? bw::ld_dt(ws_dt, Sp, sr0 * s_rs + kb) : 1.0f) : 0.0f;
                    const float ws1 = (n0 + 1 < n_live) ? (Sp ? bw::ld_dt(ws_dt, Sp, sr1 * s_rs + kb) : 1.0f) : 0.0f;
                    acc[nt][0] = fmaf(sub_acc[nt][0] * as0, ws0, acc[nt][0]);
                    acc[nt][1] = fmaf(sub_acc[nt][1] * as0, ws1, acc[nt][1]);
                    acc[nt][2] = fmaf(sub_acc[nt][2] * as8, ws0, acc[nt][2]);
                    acc[nt][3] = fmaf(sub_acc[nt][3] * as8, ws1, acc[nt][3]);
                }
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
            /* Generic unaligned / arbitrary group-size fallback. */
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
                const int64_t w_row = w_r0 + c;
                const int64_t sr    = (cl.s_rblk > 1) ? (w_row / cl.s_rblk) : w_row;
                float sum = 0.0f;
                for (int64_t kb = 0; kb < nkb; ++kb) {
                    float dot = 0.0f;
                    const int64_t k0 = kb * grp;
                    for (int64_t k = 0; k < grp; ++k) {
                        const float af = bw::ld_dt(av.dtype, A, ab + (k0 + k) * as_s);
                        const float wf = bw::fp8e4m3_to_f32(Wp[w_row * w_rs + k0 + k]);
                        dot = fmaf(af, wf, dot);
                    }
                    const float asc = As ? bw::ld_dt(asv.dtype, As, as_b + (kb >> ag_shift) * as_ls) : 1.0f;
                    const float wsc = Sp ? bw::ld_dt(ws_dt, Sp, sr * s_rs + kb) : 1.0f;
                    sum = fmaf(dot * asc, wsc, sum);
                }
                bw::st_dt(yv.dtype, Y, (i0 + r0 + rr) * y_rs + (y_col0 + c) * y_cs, sum);
            }
            __syncthreads();
        }
        r0 = r1;
    }
}

/* ================================================================== Launch helpers */

static int wtab_fill(const RadTensor* t, int64_t elem_bits, int64_t cnt, int64_t rows, int64_t cols,
                     const void** tab, size_t* s0_bytes, int64_t* rs) {
    if (!t || !t->data || t->rank != 3) return RAD_E_SHAPE;
    if (t->shape[0] < cnt || t->shape[1] < rows || t->shape[2] < cols) return RAD_E_SHAPE;
    if (t->stride[2] != 1) return RAD_E_STRIDE;
    if (elem_bits == 4 && ((t->stride[1] & 1) != 0 || (t->stride[0] & 1) != 0))
        return RAD_E_STRIDE;
    *tab = t->data;
    *s0_bytes = static_cast<size_t>((t->stride[0] * elem_bits) / 8);
    *rs = t->stride[1];
    return RAD_OK;
}

static int bw_moe_scatter_impl(const RadTensor* ids, const RadTensor* sorted,
                               const RadTensor* off, const RadTensor* cnt,
                               int64_t n_expert, int64_t top_k, int64_t base,
                               const char* prot_s, RadStream s) {
    if (!ids || !sorted || !off || !cnt ||
        !ids->data || !sorted->data || !off->data || !cnt->data)
        return RAD_E_INVAL;
    if (n_expert <= 0 || top_k <= 0 || base < 0) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(ids) / top_k;
    const int64_t T = M * top_k;
    if (M <= 0 || rad_tensor_numel(sorted) < T ||
        rad_tensor_numel(off) < n_expert + 1 || rad_tensor_numel(cnt) < n_expert)
        return RAD_E_SHAPE;
    BwProtect prot;
    const int prc = parse_protect(prot_s, n_expert, &prot);
    if (prc != RAD_OK) return prc;

    bw::drain_stale_error("bw_moe_scatter");
    if (n_expert <= kMaxRouterExpert) {
        bw_moe_scatter_fast_kernel<<<1, 256, 0, bw::to_cuda_stream(s)>>>(
            ids->data, bw::make_view(ids), sorted->data, bw::make_view(sorted),
            off->data, bw::make_view(off), cnt->data, bw::make_view(cnt),
            T, static_cast<int32_t>(n_expert), static_cast<int32_t>(base), prot);
    } else {
        bw_moe_scatter_large_e_kernel<<<1, 1, 0, bw::to_cuda_stream(s)>>>(
            ids->data, bw::make_view(ids), sorted->data, bw::make_view(sorted),
            off->data, bw::make_view(off), cnt->data, bw::make_view(cnt),
            T, static_cast<int32_t>(n_expert), static_cast<int32_t>(base), prot);
    }
    return bw::check_cuda(cudaGetLastError());
}

static int bw_router_topk_impl(const RadTensor* lg, const RadTensor* ids, const RadTensor* w,
                               int64_t n_expert, int64_t top_k, int norm, RadStream s) {
    if (!lg || !ids || !w || !lg->data || !ids->data || !w->data) return RAD_E_INVAL;
    if (n_expert <= 0 || top_k <= 0 || top_k > n_expert) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(lg) / n_expert;
    if (M <= 0 || rad_tensor_numel(ids) < M * top_k || rad_tensor_numel(w) < M * top_k)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_router_topk");
    const unsigned grid = static_cast<unsigned>((M * 32 + 127) / 128);
    bw_router_topk_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        lg->data, bw::make_view(lg), ids->data, bw::make_view(ids),
        w->data, bw::make_view(w), M, n_expert, top_k, norm);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_router_scored_impl(const RadArgs* a, int score_mode, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *lg = &a->t[0], *bias = &a->t[1], *ids = &a->t[2], *w = &a->t[3];
    if (!lg->data || !bias->data || !ids->data || !w->data) return RAD_E_INVAL;
    const int64_t ne = rad_args_geti_or(a, "n_expert", 0);
    const int64_t k  = rad_args_geti_or(a, "top_k", 0);
    const float scale = static_cast<float>(rad_args_getf_or(a, "route_scale", 0.0));
    const int norm    = rad_args_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    if (ne < 1 || ne > kMaxRouterExpert || k < 1 || k > ne || !std::isfinite(scale) || scale <= 0.0f ||
        lg->rank != 2 || lg->shape[0] < 1 || lg->shape[1] != ne ||
        bias->rank != 1 || bias->shape[0] != ne || bias->dtype != RAD_F32 ||
        ids->dtype != RAD_I32 || ids->rank != 2 || w->rank != 2 ||
        ids->shape[0] != lg->shape[0] || w->shape[0] != lg->shape[0] ||
        ids->shape[1] != k || w->shape[1] != k)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_router_scored_topk");
    const int64_t M = lg->shape[0];
    const unsigned grid = static_cast<unsigned>((M * 32 + 127) / 128);
    bw_router_scored_topk_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        lg->data, bw::make_view(lg), bias->data, bw::make_view(bias),
        ids->data, bw::make_view(ids), w->data, bw::make_view(w),
        M, ne, k, scale, norm, score_mode);
    return bw::check_cuda(cudaGetLastError());
}

static inline void parse_moe_nk_classes(const RadArgs* a, const RadTensor* W0, int ncls,
                                        int64_t Nc[4], int64_t Kc[4]) {
    static const char* const kN4[4] = { "N", "N_1", "N_2", "N_3" };
    static const char* const kK4[4] = { "K", "K_1", "K_2", "K_3" };
    Nc[0] = rad_args_geti_or(a, "N", W0->rank >= 3 ? W0->shape[1] : 0);
    Kc[0] = rad_args_geti_or(a, "K", W0->rank >= 3 ? W0->shape[2] : 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = rad_args_geti_or(a, ncls == 4 ? kN4[q] : "N_odd", Nc[0]);
        Kc[q] = rad_args_geti_or(a, ncls == 4 ? kK4[q] : "K_odd", Kc[0]);
    }
}

static inline int parse_moe_a_order(const RadArgs* a, int* sorted_a) {
    const char* ord = rad_args_gets_or(a, "a_order", "token");
    *sorted_a = (std::strcmp(ord, "sorted") == 0) ? 1 : 0;
    return (*sorted_a || std::strcmp(ord, "token") == 0) ? RAD_OK : RAD_E_UNSUPPORTED;
}

static int bw_moe_gemm_iqr_impl(const RadArgs* a, int ncls, RadStream s) {
    const int n_req = (ncls == 4) ? 13 : 9;
    if (!a || a->n_t < n_req) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *As = &a->t[1], *sorted = &a->t[4], *off = &a->t[5];
    const RadTensor *Y = &a->t[ncls == 4 ? 12 : 8];
    const RadTensor *Wc[4]  = { &a->t[2], &a->t[6],
                                ncls == 4 ? &a->t[8]  : &a->t[2],
                                ncls == 4 ? &a->t[10] : &a->t[2] };
    const RadTensor *Wsc[4] = { &a->t[3], &a->t[7],
                                ncls == 4 ? &a->t[9]  : &a->t[3],
                                ncls == 4 ? &a->t[11] : &a->t[3] };
    if (!A->data || !As->data || !sorted->data || !off->data || !Y->data) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || As->dtype != RAD_F32 ||
        (Y->dtype != RAD_BF16 && Y->dtype != RAD_F16 && Y->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const uint32_t wdt = Wc[0]->dtype;
    if (!is_weight_dtype(wdt)) return RAD_E_DTYPE;
    const uint32_t word_ = wdt & kWordMask;
    const Form fm = form(word_);
    if (fm.kind != kTrellisMad || fm.scale != kRowF32 || fm.lrb != 0 || fm.lrun < 4)
        return RAD_E_DTYPE;
    const int64_t rp = (int64_t(1) << fm.lrun) / 16;

    int sorted_a = 0;
    if (parse_moe_a_order(a, &sorted_a) != RAD_OK) return RAD_E_UNSUPPORTED;

    const int64_t parts    = rad_args_geti_or(a, "parts", 1);
    const int64_t n_expert = rad_args_geti_or(a, "n_expert", 0);
    const int64_t top_k    = rad_args_geti_or(a, "top_k", 1);
    const int64_t grp      = rad_args_geti_or(a, "group", 128);
    const int64_t a_group  = rad_args_geti_or(a, "a_group", grp);
    if (parts <= 0 || n_expert <= 0 || top_k <= 0 || grp != 128) return RAD_E_SHAPE;
    if (a_group != 128 && a_group != 256) return RAD_E_UNSUPPORTED;
    const int ag_shift = (a_group == 256) ? 1 : 0;

    int64_t Nc[4] = {}, Kc[4] = {};
    parse_moe_nk_classes(a, Wc[0], ncls, Nc, Kc);

    int64_t N_out = 0, K_max = 0;
    BwMoeCls cls[4] {};
    for (int q = 0; q < ncls; ++q) {
        const int64_t cnt = (n_expert + ncls - 1 - q) / ncls;
        if (Nc[q] <= 0 || Kc[q] <= 0 || (Kc[q] % a_group) != 0 ||
            (Nc[q] % (16 * parts)) != 0 || ((Nc[q] / parts) % (rp * 16)) != 0)
            return RAD_E_SHAPE;
        if (cnt > 0) {
            if (Wc[q]->dtype != wdt || Wsc[q]->dtype != (BW_DT_IQR_S | word_)) return RAD_E_DTYPE;
            if (!Wc[q]->data || !Wsc[q]->data || Wc[q]->rank < 3 || Wsc[q]->rank < 3 ||
                Wc[q]->shape[0] < cnt || Wsc[q]->shape[0] < cnt)
                return RAD_E_SHAPE;
            if (Wc[q]->stride[0] != 0 &&
                (!bw::is_aligned16(Wc[q]->data) || ((weight_bytes(fm, Nc[q], Kc[q]) & 15) != 0)))
                return RAD_E_ALIGN;
        }
        cls[q].w    = Wc[q]->data;
        cls[q].s    = Wsc[q]->data;
        cls[q].w_s0 = (Wc[q]->stride[0] == 0) ? 0 : static_cast<size_t>(weight_bytes(fm, Nc[q], Kc[q]));
        cls[q].s_s0 = (Wsc[q]->stride[0] == 0) ? 0 : static_cast<size_t>(scale_bytes(fm, Nc[q], Kc[q]));
        cls[q].N    = Nc[q];
        cls[q].K    = Kc[q];
        cls[q].fc   = Nc[q] / parts;
        if (Nc[q] > N_out) N_out = Nc[q];
        if (Kc[q] > K_max) K_max = Kc[q];
    }
    for (int q = ncls; q < 4; ++q) cls[q] = cls[0];

    const int64_t T = rad_tensor_numel(Y) / N_out;
    const int64_t M = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || rad_tensor_numel(A) < AR * K_max ||
        rad_tensor_numel(As) < AR * (K_max / a_group) ||
        rad_tensor_numel(sorted) < T || rad_tensor_numel(off) < n_expert + 1)
        return RAD_E_SHAPE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K_max && A->stride[1] == 1 &&
                           (A->stride[0] & 3) == 0 && (reinterpret_cast<uintptr_t>(A->data) & 3u) == 0);
    const int64_t y_rs  = bw::row_stride(Y, N_out);
    const int64_t n_blocks = ((T + 15) / 16) * (N_out / 16);
    if (n_blocks <= 0 || n_blocks > 0x7FFFFFFFLL) return RAD_E_SHAPE;

    const bool dot_wide = rad_args_geti_or(a, "dot_wide", 0) != 0;
    bw::drain_stale_error("bw_moe_gemm_iqr");
    bool launched = false;
#define BW_MOE_IQR_CASE(b_, l_)                                                                   \
    if (fm.bits == b_ && fm.L == l_) {                                                            \
        bw_moe_gemm_iqr_kernel<b_, l_><<<static_cast<unsigned>(n_blocks), 128, 0,                 \
                                         bw::to_cuda_stream(s)>>>(                                \
            A->data, bw::make_view(A), As->data, bw::make_view(As),                               \
            cls[0], cls[1], cls[2], cls[3],                                                       \
            sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),                   \
            Y->data, bw::make_view(Y), y_rs,                                                      \
            T, AR, N_out, K_max, static_cast<int32_t>(n_expert), top_k,                           \
            parts, rp, ncls, sorted_a, ag_shift, a_contig, dot_wide);                             \
        launched = true;                                                                          \
    }
    BW_MOE_IQR_CASE(2, 16)
    BW_MOE_IQR_CASE(3, 16)
    BW_MOE_IQR_CASE(4, 16)
    BW_MOE_IQR_CASE(5, 16)
    BW_MOE_IQR_CASE(6, 16)
    BW_MOE_IQR_CASE(7, 16)
    BW_MOE_IQR_CASE(2, 15)
#undef BW_MOE_IQR_CASE
    if (!launched) return RAD_E_DTYPE;
    return bw::check_cuda(cudaGetLastError());
}

static int bw_moe_gemm_i8a8_impl(const RadArgs* a, int ncls, RadStream s) {
    const int n_req = (ncls == 4) ? 13 : 9;
    if (!a || a->n_t < n_req) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *As = &a->t[1], *sorted = &a->t[4], *off = &a->t[5];
    const RadTensor *Y = &a->t[ncls == 4 ? 12 : 8];
    const RadTensor *Wc[4]  = { &a->t[2], &a->t[6],
                                ncls == 4 ? &a->t[8]  : &a->t[2],
                                ncls == 4 ? &a->t[10] : &a->t[2] };
    const RadTensor *Wsc[4] = { &a->t[3], &a->t[7],
                                ncls == 4 ? &a->t[9]  : &a->t[3],
                                ncls == 4 ? &a->t[11] : &a->t[3] };
    if (!A->data || !As->data || !sorted->data || !off->data || !Y->data) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || As->dtype != RAD_F32 || !bw::is_float_dt(Y->dtype))
        return RAD_E_DTYPE;

    const bool packed_i8 = (Wc[0]->dtype == BW_DT_I8_BLK_W);
    if (!packed_i8 && Wc[0]->dtype != RAD_I8) return RAD_E_DTYPE;
    const uint32_t ws_dt = (Wsc[0]->dtype == BW_DT_I8_BLK_S) ? static_cast<uint32_t>(RAD_BF16) : Wsc[0]->dtype;
    if (ws_dt != RAD_BF16 && ws_dt != RAD_F32 && ws_dt != RAD_F16) return RAD_E_DTYPE;
    const int64_t ws_bits = (ws_dt == RAD_F32) ? 32 : 16;

    int sorted_a = 0;
    if (parse_moe_a_order(a, &sorted_a) != RAD_OK) return RAD_E_UNSUPPORTED;

    const int64_t parts    = rad_args_geti_or(a, "parts", 1);
    const int64_t n_expert = rad_args_geti_or(a, "n_expert", 0);
    const int64_t top_k    = rad_args_geti_or(a, "top_k", 1);
    const int64_t grp      = rad_args_geti_or(a, "group", 128);
    const int64_t a_group  = rad_args_geti_or(a, "a_group", grp);
    if (parts <= 0 || n_expert <= 0 || top_k <= 0 || grp <= 0) return RAD_E_SHAPE;
    if (a_group != grp && a_group != 2 * grp) return RAD_E_UNSUPPORTED;
    const int ag_shift = (a_group == 2 * grp) ? 1 : 0;

    int64_t Nc[4] = {}, Kc[4] = {};
    parse_moe_nk_classes(a, Wc[0], ncls, Nc, Kc);

    int64_t N_out = 0, K_max = 0;
    BwMoeCls cls[4] {};
    for (int q = 0; q < ncls; ++q) {
        const int64_t cnt = (n_expert + ncls - 1 - q) / ncls;
        if (Nc[q] <= 0 || Kc[q] <= 0 || (Kc[q] % a_group) != 0 || (Nc[q] % parts) != 0)
            return RAD_E_SHAPE;
        if (cnt > 0) {
            if (Wc[q]->dtype != Wc[0]->dtype || Wsc[q]->dtype != Wsc[0]->dtype) return RAD_E_DTYPE;
            const int rcw = wtab_fill(Wc[q], 8, cnt, Nc[q], Kc[q], &cls[q].w, &cls[q].w_s0, &cls[q].w_rs);
            const int rcs = wtab_fill(Wsc[q], ws_bits, cnt, Nc[q], Kc[q] / grp, &cls[q].s, &cls[q].s_s0, &cls[q].s_rs);
            if (rcw != RAD_OK) return rcw;
            if (rcs != RAD_OK) return rcs;
        }
        cls[q].N  = Nc[q];
        cls[q].K  = Kc[q];
        cls[q].fc = Nc[q] / parts;
        if (Nc[q] > N_out) N_out = Nc[q];
        if (Kc[q] > K_max) K_max = Kc[q];
    }
    for (int q = ncls; q < 4; ++q) cls[q] = cls[0];

    const int64_t T = rad_tensor_numel(Y) / N_out;
    const int64_t M = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || rad_tensor_numel(A) < AR * K_max ||
        rad_tensor_numel(As) < AR * (K_max / a_group) ||
        rad_tensor_numel(sorted) < T || rad_tensor_numel(off) < n_expert + 1)
        return RAD_E_SHAPE;

    int64_t a_unif_ld = K_max;
    const bool a_unif = bw::is_uniform_2d(A, K_max, &a_unif_ld);
    const bool a_contig = (A->rank == 2 && A->shape[1] == K_max && A->stride[1] == 1 &&
                           (A->stride[0] & 3) == 0 && (reinterpret_cast<uintptr_t>(A->data) & 3u) == 0);
    const bool a_contig16 = a_unif && ((a_unif_ld & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(A->data) & 15u) == 0);
    const bool off_i32_contig = (off->dtype == RAD_I32 && off->rank == 1 && off->stride[0] == 1);
    const int64_t y_rs  = bw::row_stride(Y, N_out);
    const int64_t fy = N_out / parts;
    const int64_t n_tiles = parts * ((fy + 15) / 16);

    const bool dot_wide = rad_args_geti_or(a, "dot_wide", 0) != 0;
    bw::drain_stale_error("bw_moe_gemm_i8a8");
    if (!dot_wide && T <= 256 && n_expert <= kMaxRouterExpert && (grp == 128 || grp == 256)) {
        constexpr int64_t kBM = 8;
        const int64_t max_run_tiles = std::min<int64_t>(T, n_expert + (T - 1) / kBM);
        const int64_t grid_y = max_run_tiles + 1; /* +1 trailing zeroing block */
        if (fy >= 1024) {
            const int64_t n_tiles32 = parts * ((fy + 31) / 32);
            if (n_tiles32 > 0 && n_tiles32 <= 0x7FFFFFFFLL && grid_y <= 65535) {
                const dim3 grid(static_cast<unsigned>(n_tiles32), static_cast<unsigned>(grid_y));
                bw_moe_gemm_i8a8_run_decode_kernel<2><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
                    A->data, bw::make_view(A), As->data, bw::make_view(As),
                    cls[0], cls[1], cls[2], cls[3], ws_dt,
                    sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
                    Y->data, bw::make_view(Y), y_rs,
                    T, AR, N_out, K_max, static_cast<int32_t>(n_expert), top_k,
                    parts, grp, ncls, sorted_a, ag_shift,
                    a_contig16, a_unif_ld, off_i32_contig);
                return bw::check_cuda(cudaGetLastError());
            }
        } else {
            if (n_tiles > 0 && n_tiles <= 0x7FFFFFFFLL && grid_y <= 65535) {
                const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(grid_y));
                bw_moe_gemm_i8a8_run_decode_kernel<1><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
                    A->data, bw::make_view(A), As->data, bw::make_view(As),
                    cls[0], cls[1], cls[2], cls[3], ws_dt,
                    sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
                    Y->data, bw::make_view(Y), y_rs,
                    T, AR, N_out, K_max, static_cast<int32_t>(n_expert), top_k,
                    parts, grp, ncls, sorted_a, ag_shift,
                    a_contig16, a_unif_ld, off_i32_contig);
                return bw::check_cuda(cudaGetLastError());
            }
        }
    }
    if (!dot_wide && T <= 64 && (grp == 128 || grp == 256) && n_tiles > 0 && n_tiles <= 0x7FFFFFFFLL) {
        const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(T));
        bw_moe_gemm_i8a8_decode_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            A->data, bw::make_view(A), As->data, bw::make_view(As),
            cls[0], cls[1], cls[2], cls[3], ws_dt,
            sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
            Y->data, bw::make_view(Y), y_rs,
            T, AR, N_out, K_max, static_cast<int32_t>(n_expert), top_k,
            parts, grp, ncls, sorted_a, ag_shift,
            a_contig16, a_unif_ld);
        return bw::check_cuda(cudaGetLastError());
    }

    const int64_t n_blocks = ((T + 15) / 16) * n_tiles;
    if (n_blocks <= 0 || n_blocks > 0x7FFFFFFFLL) return RAD_E_SHAPE;

    bw_moe_gemm_i8a8_kernel<<<static_cast<unsigned>(n_blocks), 128, 0, bw::to_cuda_stream(s)>>>(
        A->data, bw::make_view(A), As->data, bw::make_view(As),
        cls[0], cls[1], cls[2], cls[3], ws_dt,
        sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
        Y->data, bw::make_view(Y), y_rs,
        T, AR, N_out, K_max, static_cast<int32_t>(n_expert), top_k,
        parts, grp, ncls, sorted_a, ag_shift, a_contig, dot_wide);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_moe_gemm_fp8_impl(const RadArgs* a, int ncls, RadStream s) {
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
    if (A->dtype != RAD_F8E4M3 || Wc[0]->dtype != RAD_F8E4M3 || !bw::is_float_dt(Y->dtype))
        return RAD_E_DTYPE;
    if (As && !bw::is_float_dt(As->dtype) && As->dtype != RAD_F8E4M3 && As->dtype != RAD_E8M0)
        return RAD_E_DTYPE;

    int sorted_a = 0;
    if (parse_moe_a_order(a, &sorted_a) != RAD_OK) return RAD_E_UNSUPPORTED;

    const int64_t parts    = rad_args_geti_or(a, "parts", 1);
    const int64_t n_expert = rad_args_geti_or(a, "n_expert", 0);
    const int64_t top_k    = rad_args_geti_or(a, "top_k", 1);
    const int64_t grp      = rad_args_geti_or(a, "group", 128);
    const int64_t a_group  = rad_args_geti_or(a, "a_group", grp);
    if (parts <= 0 || n_expert <= 0 || top_k <= 0 || grp <= 0) return RAD_E_SHAPE;
    if (a_group != grp && a_group != 2 * grp) return RAD_E_UNSUPPORTED;
    const int ag_shift = (a_group == 2 * grp) ? 1 : 0;

    int64_t Nc[4] = {}, Kc[4] = {};
    parse_moe_nk_classes(a, Wc[0], ncls, Nc, Kc);

    uint32_t ws_dt = static_cast<uint32_t>(RAD_F32);
    for (int q = 0; q < ncls; ++q) {
        const int64_t cnt = (n_expert + ncls - 1 - q) / ncls;
        if (cnt > 0 && Wsc[q]) { ws_dt = Wsc[q]->dtype; break; }
    }
    if (ws_dt != RAD_F32 && ws_dt != RAD_BF16 && ws_dt != RAD_F16 && ws_dt != RAD_F8E4M3)
        return RAD_E_DTYPE;
    const int64_t ws_bits = (ws_dt == RAD_F32) ? 32 : ((ws_dt == RAD_F8E4M3) ? 8 : 16);

    int64_t N_out = 0, K_max = 0;
    BwMoeCls cls[4] {};
    for (int q = 0; q < ncls; ++q) {
        const int64_t cnt = (n_expert + ncls - 1 - q) / ncls;
        if (Nc[q] <= 0 || Kc[q] <= 0 || (Kc[q] % a_group) != 0 || (Nc[q] % parts) != 0)
            return RAD_E_SHAPE;
        cls[q].s_rblk = 1;
        if (cnt > 0) {
            if (Wc[q]->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
            const int rcw = wtab_fill(Wc[q], 8, cnt, Nc[q], Kc[q], &cls[q].w, &cls[q].w_s0, &cls[q].w_rs);
            if (rcw != RAD_OK) return rcw;
            if (Wsc[q]) {
                if (Wsc[q]->dtype != ws_dt) return RAD_E_DTYPE;
                if (Wsc[q]->rank != 3 || Wsc[q]->shape[1] <= 0) return RAD_E_SHAPE;
                const int64_t srows = Wsc[q]->shape[1];
                cls[q].s_rblk = (srows >= Nc[q]) ? 1 : bw_grid_block(Nc[q], srows);
                const int rcs = wtab_fill(Wsc[q], ws_bits, cnt, srows, Kc[q] / grp, &cls[q].s, &cls[q].s_s0, &cls[q].s_rs);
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

    const int64_t T = rad_tensor_numel(Y) / N_out;
    const int64_t M = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || rad_tensor_numel(A) < AR * K_max ||
        (As && rad_tensor_numel(As) < AR * (K_max / a_group)) ||
        rad_tensor_numel(sorted) < T || rad_tensor_numel(off) < n_expert + 1)
        return RAD_E_SHAPE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K_max && A->stride[1] == 1 &&
                           (A->stride[0] & 3) == 0 && (reinterpret_cast<uintptr_t>(A->data) & 3u) == 0);
    const int64_t y_rs  = bw::row_stride(Y, N_out);
    const int64_t fy    = N_out / parts;
    const int64_t n_tiles  = parts * ((fy + 15) / 16);
    const int64_t n_blocks = ((T + 15) / 16) * n_tiles;
    if (n_blocks <= 0 || n_blocks > 0x7FFFFFFFLL) return RAD_E_SHAPE;
    const bool dot_wide = rad_args_geti_or(a, "dot_wide", 0) != 0;
    bw::drain_stale_error("bw_moe_gemm_fp8");
    bw_moe_gemm_fp8_kernel<<<static_cast<unsigned>(n_blocks), 128, 0, bw::to_cuda_stream(s)>>>(
        A->data, bw::make_view(A), As ? As->data : nullptr, bw::make_view(As),
        cls[0], cls[1], cls[2], cls[3], ws_dt,
        sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
        Y->data, bw::make_view(Y), y_rs,
        T, AR, N_out, K_max, static_cast<int32_t>(n_expert), top_k,
        parts, grp, ncls, sorted_a, ag_shift, a_contig, dot_wide);
    return bw::check_cuda(cudaGetLastError());
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int bw_rad_router_topk(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const int64_t ne = rad_args_geti_or(a, "n_expert", a->t[0].rank >= 2 ? a->t[0].shape[a->t[0].rank - 1] : 0);
    const int64_t k  = rad_args_geti_or(a, "top_k", 1);
    const int norm   = rad_args_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    return bw_router_topk_impl(&a->t[0], &a->t[1], &a->t[2], ne, k, norm, s);
}

extern "C" int bw_rad_router_sigmoid_topk(const RadArgs* a, RadStream s) {
    const int logit_bias = rad_args_geti_or(a, "logit_bias", 0) != 0 ? 1 : 0;
    return bw_router_scored_impl(a, logit_bias ? 3 : 0, s);
}

extern "C" int bw_rad_router_scored_topk(const RadArgs* a, RadStream s) {
    const char* sc = rad_args_gets_or(a, "score", "");
    int mode = -1;
    if (std::strcmp(sc, "sigmoid") == 0)            mode = 0;
    else if (std::strcmp(sc, "sqrtsoftplus") == 0)  mode = 1;
    else if (std::strcmp(sc, "softmax") == 0)       mode = 2;
    else if (std::strcmp(sc, "sigmoid_logit") == 0) mode = 3;
    else return RAD_E_UNSUPPORTED;
    return bw_router_scored_impl(a, mode, s);
}

extern "C" int bw_rad_router_sigmoid_group_topk(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *lg = &a->t[0], *bias = &a->t[1], *ids = &a->t[2], *w = &a->t[3];
    if (!lg->data || !bias->data || !ids->data || !w->data) return RAD_E_INVAL;
    const int64_t ne = rad_args_geti_or(a, "n_expert", 0);
    const int64_t k  = rad_args_geti_or(a, "top_k", 0);
    const int64_t ng = rad_args_geti_or(a, "n_group", 0);
    const int64_t kg = rad_args_geti_or(a, "topk_group", 0);
    const float scale = static_cast<float>(rad_args_getf_or(a, "route_scale", 0.0));
    const int norm    = rad_args_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    if (ne < 1 || ne > kMaxRouterExpert || k < 1 || ng < 1 || (ne % ng) != 0 || (ne / ng) < 2 ||
        kg < 1 || kg > ng || k > kg * (ne / ng) || !std::isfinite(scale) || scale <= 0.0f ||
        lg->rank != 2 || lg->shape[0] < 1 || lg->shape[1] != ne ||
        bias->rank != 1 || bias->shape[0] != ne || bias->dtype != RAD_F32 ||
        ids->dtype != RAD_I32 || ids->rank != 2 || w->rank != 2 ||
        ids->shape[0] != lg->shape[0] || w->shape[0] != lg->shape[0] ||
        ids->shape[1] != k || w->shape[1] != k)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_router_sigmoid_group_topk");
    bw_router_sigmoid_group_topk_kernel<<<static_cast<unsigned>(lg->shape[0]), 128, 0, bw::to_cuda_stream(s)>>>(
        lg->data, bw::make_view(lg), bias->data, bw::make_view(bias),
        ids->data, bw::make_view(ids), w->data, bw::make_view(w),
        lg->shape[0], ne, k, ng, kg, scale, norm);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_moe_scatter(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const int64_t ne   = rad_args_geti_or(a, "n_expert", 0);
    const int64_t k    = rad_args_geti_or(a, "top_k", 1);
    const int64_t base = rad_args_geti_or(a, "expert_base", 0);
    const char* prot   = rad_args_gets_or(a, "protect", nullptr);
    return bw_moe_scatter_impl(&a->t[0], &a->t[1], &a->t[2], &a->t[3], ne, k, base, prot, s);
}

extern "C" int bw_rad_router_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const int64_t ne   = rad_args_geti_or(a, "n_expert", 0);
    const int64_t nl   = rad_args_geti_or(a, "n_local", ne);
    const int64_t k    = rad_args_geti_or(a, "top_k", 1);
    const int norm     = rad_args_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    const int64_t base = rad_args_geti_or(a, "expert_base", 0);
    const char* prot   = rad_args_gets_or(a, "protect", nullptr);
    if (ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne) return RAD_E_SHAPE;
    const int rc = bw_router_topk_impl(&a->t[0], &a->t[1], &a->t[2], ne, k, norm, s);
    if (rc != RAD_OK) return rc;
    return bw_moe_scatter_impl(&a->t[1], &a->t[3], &a->t[4], &a->t[5], nl, k, base, prot, s);
}

extern "C" int bw_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const bool has_gb = (a->n_t > 2 && a->t[2].data != nullptr);
    const bool has_g  = (a->n_t > 9 && a->t[9].data != nullptr);
    if (has_gb != has_g) return RAD_E_INVAL;
    for (int i : {0, 1, 3, 4, 5, 6, 7, 8})
        if (!a->t[i].data) return RAD_E_INVAL;

    const int64_t ne   = rad_args_geti_or(a, "n_expert", 0);
    const int64_t nl   = rad_args_geti_or(a, "n_local", ne);
    const int64_t k    = rad_args_geti_or(a, "top_k", 1);
    const int64_t K    = rad_args_geti_or(a, "K", 0);
    const int norm     = rad_args_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    const int64_t base = rad_args_geti_or(a, "expert_base", 0);
    const char* prot   = rad_args_gets_or(a, "protect", nullptr);
    if (ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne || K <= 0) return RAD_E_SHAPE;

    const RadTensor *A = &a->t[0], *B = &a->t[1], *L = &a->t[3];
    const RadTensor *GB = has_gb ? &a->t[2] : nullptr;
    const RadTensor *G  = has_g  ? &a->t[9] : nullptr;
    const int64_t M = rad_tensor_numel(A) / K;
    if (M <= 0 || base < 0 || rad_tensor_numel(B) < ne * K || rad_tensor_numel(L) < M * ne)
        return RAD_E_SHAPE;
    if (GB && (rad_tensor_numel(GB) < K || rad_tensor_numel(G) < M)) return RAD_E_SHAPE;
    if (rad_tensor_numel(&a->t[4]) < M * k || rad_tensor_numel(&a->t[5]) < M * k ||
        rad_tensor_numel(&a->t[6]) < M * k || rad_tensor_numel(&a->t[7]) < nl + 1 ||
        rad_tensor_numel(&a->t[8]) < nl)
        return RAD_E_SHAPE;

    BwProtect pspec {};
    const int prc = parse_protect(prot, nl, &pspec);
    if (prc != RAD_OK) return prc;

    bw::drain_stale_error("bw_router_gemm_topk_scatter");
    const int64_t n_tot = ne + (GB ? 1 : 0);
    int64_t a_rs = 0, b_rs = 0, gb_rs = 0;
    const bool fast_bf16_u4 =
        (A->dtype == RAD_BF16 && B->dtype == RAD_BF16 && (!GB || GB->dtype == RAD_BF16) &&
         (K & 7) == 0 && bw::grid_fits_1d(n_tot) && ((M + 7) / 8) <= 65535 &&
         bw::is_uniform_2d(A, K, &a_rs) && bw::is_uniform_2d(B, K, &b_rs) &&
         (!GB || bw::is_uniform_2d(GB, K, &gb_rs)) &&
         (a_rs & 7) == 0 && (b_rs & 7) == 0 &&
         bw::is_aligned16(A->data) && bw::is_aligned16(B->data) &&
         (!GB || bw::is_aligned16(GB->data)));
    if (fast_bf16_u4) {
        auto launch_gemm = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            const dim3 g(static_cast<unsigned>(n_tot), static_cast<unsigned>((M + BM - 1) / BM));
            bw_router_gemm_bf16_u4_kernel<BM><<<g, 128, 0, bw::to_cuda_stream(s)>>>(
                reinterpret_cast<const uint16_t*>(A->data), a_rs,
                reinterpret_cast<const uint16_t*>(B->data), b_rs,
                GB ? reinterpret_cast<const uint16_t*>(GB->data) : nullptr,
                L->data, bw::make_view(L), G ? G->data : nullptr, bw::make_view(G),
                M, ne, K);
        };
        if (M == 1)      launch_gemm(std::integral_constant<int, 1>{});
        else if (M <= 2) launch_gemm(std::integral_constant<int, 2>{});
        else if (M <= 4) launch_gemm(std::integral_constant<int, 4>{});
        else             launch_gemm(std::integral_constant<int, 8>{});
    } else {
        const unsigned grid = static_cast<unsigned>((M * n_tot * 32 + 127) / 128);
        bw_router_gemm_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            A->data, bw::make_view(A), B->data, bw::make_view(B),
            GB ? GB->data : nullptr, bw::make_view(GB),
            L->data, bw::make_view(L), G ? G->data : nullptr, bw::make_view(G),
            M, ne, K);
    }
    const int grc = bw::check_cuda(cudaGetLastError());
    if (grc != RAD_OK) return grc;

    if (M <= 32 && ne <= kMaxRouterExpert && nl <= kMaxRouterExpert && k <= 16 && M * k <= 256 &&
        (rad_tensor_numel(L) / ne) == M && (rad_tensor_numel(&a->t[4]) / k) == M) {
        bw_router_topk_scatter_fused_small_kernel<<<1, 256, 0, bw::to_cuda_stream(s)>>>(
            L->data, bw::make_view(L),
            a->t[4].data, bw::make_view(&a->t[4]),
            a->t[5].data, bw::make_view(&a->t[5]),
            a->t[6].data, bw::make_view(&a->t[6]),
            a->t[7].data, bw::make_view(&a->t[7]),
            a->t[8].data, bw::make_view(&a->t[8]),
            M, ne, nl, k, norm, base, pspec);
        return bw::check_cuda(cudaGetLastError());
    }

    const int trc = bw_router_topk_impl(L, &a->t[4], &a->t[5], ne, k, norm, s);
    if (trc != RAD_OK) return trc;
    return bw_moe_scatter_impl(&a->t[4], &a->t[6], &a->t[7], &a->t[8], nl, k, base, prot, s);
}

extern "C" int64_t bw_rad_moe_gather_scratch(const RadArgs* a) {
    if (!a) return 0;
    const int64_t M = rad_args_geti_or(a, "M", 0);
    const int64_t k = rad_args_geti_or(a, "top_k", 1);
    if (M <= 0 || k <= 0) return 0;
    const int64_t T = M * k;
    if (T <= kGatherSelfT && k <= kGatherSlots) return 0;
    return ((T * 4) + 255) & ~int64_t(255);
}

extern "C" int bw_rad_moe_gather(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor *ye = &a->t[0], *ew = &a->t[1], *sorted = &a->t[2], *Y = &a->t[5];
    if (!ye->data || !ew->data || !sorted->data || !Y->data) return RAD_E_INVAL;
    if (!bw::is_float_dt(ye->dtype) || !bw::is_float_dt(ew->dtype) || !bw::is_float_dt(Y->dtype))
        return RAD_E_DTYPE;
    const RadTensor *sh = rad_arg_in(a, 3), *sg = rad_arg_in(a, 4);
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    if (sh && (!bw::is_float_dt(sh->dtype) || !bw::is_float_dt(sg->dtype))) return RAD_E_DTYPE;
    const char* act = rad_args_gets_or(a, "act", "none");
    const int sig = (std::strcmp(act, "sigmoid") == 0) ? 1 : 0;
    if (sh && !sig && std::strcmp(act, "none") != 0) return RAD_E_INVAL;

    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t top_k = rad_args_geti_or(a, "top_k", 1);
    if (n <= 0 || top_k <= 0) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(Y) / n;
    const int64_t T = M * top_k;
    if (M <= 0 || rad_tensor_numel(sorted) < T || rad_tensor_numel(ew) < T ||
        rad_tensor_numel(ye) < T * n)
        return RAD_E_SHAPE;
    if (sh && (rad_tensor_numel(sh) < M * n || rad_tensor_numel(sg) < M))
        return RAD_E_SHAPE;

    const int32_t* inv_ptr = nullptr;
    bw::drain_stale_error("bw_moe_gather");
    if (T > kGatherSelfT || top_k > kGatherSlots) {
        if (!a->scratch || a->scratch_bytes < T * 4) return RAD_E_SCRATCH;
        int32_t* inv = static_cast<int32_t*>(a->scratch);
        const unsigned g_inv = static_cast<unsigned>((T + 255) / 256);
        bw_moe_inv_init_kernel<<<g_inv, 256, 0, bw::to_cuda_stream(s)>>>(inv, T);
        bw_moe_inv_build_kernel<<<g_inv, 256, 0, bw::to_cuda_stream(s)>>>(
            sorted->data, bw::make_view(sorted), inv, T);
        inv_ptr = inv;
    }

    const int64_t ye_rs = bw::row_stride(ye, n);
    const int64_t y_rs  = bw::row_stride(Y, n);
    const unsigned gy = static_cast<unsigned>((n + 255) / 256);
    const dim3 grid(static_cast<unsigned>(M), gy > 0 ? (gy > 65535u ? 65535u : gy) : 1u);
    bw_moe_gather_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        ye->data, bw::make_view(ye), ye_rs, ew->data, bw::make_view(ew),
        sorted->data, bw::make_view(sorted), inv_ptr,
        sh ? sh->data : nullptr, bw::make_view(sh),
        sg ? sg->data : nullptr, bw::make_view(sg),
        Y->data, bw::make_view(Y), y_rs, M, n, top_k, T, sig);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_moe_gemm(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *W = &a->t[1], *sorted = &a->t[2], *off = &a->t[3], *Y = &a->t[4];
    if (!A->data || !W->data || !sorted->data || !off->data || !Y->data) return RAD_E_INVAL;
    if (!bw::is_float_dt(A->dtype) || !bw::is_float_dt(W->dtype) || !bw::is_float_dt(Y->dtype))
        return RAD_E_DTYPE;

    int sorted_a = 0;
    if (parse_moe_a_order(a, &sorted_a) != RAD_OK) return RAD_E_UNSUPPORTED;

    const int64_t N        = rad_args_geti_or(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t K        = rad_args_geti_or(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    const int64_t n_expert = rad_args_geti_or(a, "n_expert", W->rank >= 3 ? W->shape[0] : 0);
    const int64_t top_k    = rad_args_geti_or(a, "top_k", 1);
    if (N <= 0 || K <= 0 || n_expert <= 0 || top_k <= 0) return RAD_E_SHAPE;

    const int64_t w_bits = (W->dtype == RAD_F32) ? 32 : 16;

    const void* wtab = nullptr;
    size_t w_s0 = 0;
    int64_t w_rs = 0;
    const int rcw = wtab_fill(W, w_bits, n_expert, N, K, &wtab, &w_s0, &w_rs);
    if (rcw != RAD_OK) return rcw;

    const int64_t T  = rad_tensor_numel(Y) / N;
    const int64_t M  = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || rad_tensor_numel(A) < AR * K ||
        rad_tensor_numel(sorted) < T || rad_tensor_numel(off) < n_expert + 1)
        return RAD_E_SHAPE;

    const int64_t y_rs     = bw::row_stride(Y, N);
    const int64_t n_blocks = ((T + 15) / 16) * ((N + 63) / 64);
    if (n_blocks <= 0 || n_blocks > 0x7FFFFFFFLL) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_moe_gemm");
    bw_moe_gemm_plain_kernel<<<static_cast<unsigned>(n_blocks), 128, 0, bw::to_cuda_stream(s)>>>(
        A->data, bw::make_view(A), wtab, w_s0, W->dtype, w_rs, W->stride[2],
        sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
        Y->data, bw::make_view(Y), y_rs, T, AR, N, K, static_cast<int32_t>(n_expert), top_k, sorted_a);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_moe_gemm_iqr(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_iqr_impl(a, 2, s);
}

extern "C" int bw_rad_moe_gemm_iqr_mod4(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_iqr_impl(a, 4, s);
}

extern "C" int bw_rad_moe_gemm_i8a8(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_i8a8_impl(a, 2, s);
}

extern "C" int bw_rad_moe_gemm_i8a8_mod4(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_i8a8_impl(a, 4, s);
}

extern "C" int bw_rad_moe_gemm_w4a8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *As = &a->t[1], *W = &a->t[2], *Ws = &a->t[3];
    const RadTensor *sorted = &a->t[4], *off = &a->t[5];
    const RadTensor *Wo = &a->t[6], *Wso = &a->t[7], *Y = &a->t[8];
    if (!A->data || !As->data || !W->data || !Ws->data || !sorted->data || !off->data || !Y->data)
        return RAD_E_INVAL;
    const int is_e4m3 = (A->dtype == RAD_F8E4M3) ? 1 : 0;
    if (A->dtype != RAD_I8 && !is_e4m3) return RAD_E_DTYPE;
    if (As->dtype != RAD_F32 || W->dtype != RAD_I4 || Ws->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    int sorted_a = 0;
    if (parse_moe_a_order(a, &sorted_a) != RAD_OK) return RAD_E_UNSUPPORTED;

    const int64_t n_expert = rad_args_geti_or(a, "n_expert", W->rank >= 3 ? W->shape[0] * 2 : 0);
    const int64_t top_k    = rad_args_geti_or(a, "top_k", 1);
    const int64_t N        = rad_args_geti_or(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t K        = rad_args_geti_or(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    const int64_t grp      = rad_args_geti_or(a, "group", 128);
    const int64_t parts    = rad_args_geti_or(a, "parts", 1);
    const int64_t N_odd    = rad_args_geti_or(a, "N_odd", N);
    const int64_t K_odd    = rad_args_geti_or(a, "K_odd", K);
    if (n_expert <= 0 || top_k <= 0 || N <= 0 || K <= 0 || (K % 128) != 0 ||
        grp != 128 || parts <= 0 || (N % parts) != 0 || N_odd != N || K_odd != K)
        return RAD_E_SHAPE;

    const int64_t n_even = (n_expert + 1) / 2, n_odd = n_expert / 2;
    BwMoeCls c0 {}, c1 {};
    const int r0 = wtab_fill(W, 4, n_even, N, K, &c0.w, &c0.w_s0, &c0.w_rs);
    const int r1 = wtab_fill(Ws, 16, n_even, N, K / 128, &c0.s, &c0.s_s0, &c0.s_rs);
    if (r0 != RAD_OK) return r0;
    if (r1 != RAD_OK) return r1;
    if (n_odd > 0) {
        if (!Wo->data || !Wso->data || Wo->dtype != RAD_I4 || Wso->dtype != RAD_BF16)
            return RAD_E_DTYPE;
        const int r2 = wtab_fill(Wo, 4, n_odd, N, K, &c1.w, &c1.w_s0, &c1.w_rs);
        const int r3 = wtab_fill(Wso, 16, n_odd, N, K / 128, &c1.s, &c1.s_s0, &c1.s_rs);
        if (r2 != RAD_OK) return r2;
        if (r3 != RAD_OK) return r3;
    }

    const int64_t T  = rad_tensor_numel(Y) / N;
    const int64_t M  = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (T <= 0 || M <= 0 || rad_tensor_numel(A) < AR * K ||
        rad_tensor_numel(As) < AR * (K / 128) ||
        rad_tensor_numel(sorted) < T || rad_tensor_numel(off) < n_expert + 1)
        return RAD_E_SHAPE;

    const int64_t y_rs  = bw::row_stride(Y, N);
    const int64_t n_blk = (T * N + 3) / 4;
    const unsigned grid = static_cast<unsigned>(n_blk > 0x1000000LL ? 0x1000000LL : n_blk);
    bw::drain_stale_error("bw_moe_gemm_w4a8");
    bw_moe_gemm_w4a8_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        A->data, bw::make_view(A), As->data, bw::make_view(As), c0, c1,
        sorted->data, bw::make_view(sorted), off->data, bw::make_view(off),
        Y->data, bw::make_view(Y), y_rs, T, AR, N, K, static_cast<int32_t>(n_expert), top_k,
        sorted_a, is_e4m3);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_moe_gemm_fp8(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_fp8_impl(a, 2, s);
}

extern "C" int bw_rad_moe_gemm_fp8_mod4(const RadArgs* a, RadStream s) {
    return bw_moe_gemm_fp8_impl(a, 4, s);
}
