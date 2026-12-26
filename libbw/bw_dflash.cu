/* bw_dflash.cu -- DFlash2 speculative decoding & candidate selection kernels for Blackwell sm_120:
 *   - dflash_conv      (grouped dynamic causal depthwise conv; T in grid.x for T > 65535!)
 *   - row_topk         (2-pass 11-bit FP32 radix-select for large N*R + fast exact selection)
 *   - row_topk_merge   (arbitrary W*R multi-rank merge with strided TensorView support)
 *   - logit_rerank     (BF16 and INT8 lm_row candidate rescoring; FP32 + int4/uint4 + SMEM X reuse)
 *   - dflash_select    (register-only low-rank trilinear greedy lattice walk)
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

/* ================================================================== 1. dflash_conv
 *
 * Grid (T, (vpr + 255) / 256): puts T in gridDim.x (2^31-1 limit) so T > 65535 never fails (P0-4).
 */
template <int kTaps>
__global__ __launch_bounds__(256, 4) void bw_dflash_conv_bf16_vec8_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base,
    uint16_t* __restrict__ out,
    int64_t T, int64_t H, int64_t group_size, int64_t NG, int64_t block_size,
    int64_t x_rs, int64_t o_rs, int64_t d_rs, int64_t d_ts, int64_t d_gs) {
    const int64_t t  = static_cast<int64_t>(blockIdx.x);
    const int64_t vi = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t h0 = vi * 8;
    if (t >= T || h0 >= H) return;

    const int64_t g    = h0 / group_size;
    const int64_t tpos = t % block_size;

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

#pragma unroll
    for (int j = 0; j < kTaps; ++j) {
        if (j > 0 && tpos < j) continue;
        const float dj = bw::bf16_to_f32(delta[t * d_rs + j * d_ts + g * d_gs]);
        const uint4 bv = *reinterpret_cast<const uint4*>(base + j * H + h0);
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (t - j) * x_rs + h0);

        const uint32_t bw_arr[4] = { bv.x, bv.y, bv.z, bv.w };
        const uint32_t xw_arr[4] = { xv.x, xv.y, xv.z, xv.w };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float c0 = bw::bf16_to_f32(static_cast<uint16_t>(bw_arr[p] & 0xFFFFu)) + dj;
            const float c1 = bw::bf16_to_f32(static_cast<uint16_t>(bw_arr[p] >> 16)) + dj;
            const float x0 = bw::bf16_to_f32(static_cast<uint16_t>(xw_arr[p] & 0xFFFFu));
            const float x1 = bw::bf16_to_f32(static_cast<uint16_t>(xw_arr[p] >> 16));
            acc[2 * p + 0] = (j == 0) ? (c0 * x0) : fmaf(c0, x0, acc[2 * p + 0]);
            acc[2 * p + 1] = (j == 0) ? (c1 * x1) : fmaf(c1, x1, acc[2 * p + 1]);
        }
    }

    uint4 ov;
    ov.x = static_cast<uint32_t>(bw::f32_to_bf16(acc[0])) | (static_cast<uint32_t>(bw::f32_to_bf16(acc[1])) << 16);
    ov.y = static_cast<uint32_t>(bw::f32_to_bf16(acc[2])) | (static_cast<uint32_t>(bw::f32_to_bf16(acc[3])) << 16);
    ov.z = static_cast<uint32_t>(bw::f32_to_bf16(acc[4])) | (static_cast<uint32_t>(bw::f32_to_bf16(acc[5])) << 16);
    ov.w = static_cast<uint32_t>(bw::f32_to_bf16(acc[6])) | (static_cast<uint32_t>(bw::f32_to_bf16(acc[7])) << 16);
    *reinterpret_cast<uint4*>(out + t * o_rs + h0) = ov;
}

__global__ void bw_dflash_conv_kernel(const void* __restrict__ x, uint32_t x_dt,
                                      const void* __restrict__ delta, uint32_t d_dt,
                                      const void* __restrict__ base, bw::TensorView bv,
                                      void* __restrict__ out, uint32_t o_dt,
                                      int64_t T, int64_t H, int64_t taps,
                                      int64_t group_size, int64_t block_size,
                                      int64_t x_rs, int64_t x_cs,
                                      int64_t o_rs, int64_t o_cs,
                                      int64_t d_rs, int64_t d_ts, int64_t d_gs) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int64_t t = idx / H;
    const int64_t h = idx % H;
    const int64_t g = h / group_size;
    const int64_t tpos = t % block_size;
    const int64_t bs_ls = bw::laststride(bv);

    float acc = 0.0f;
    for (int64_t j = 0; j < taps; ++j) {
        if (j > 0 && tpos < j) continue;
        const float b = bw::ld_dt(bv.dtype, base, bw::rowoff(bv, j, H) + h * bs_ls);
        const float d = bw::ld_dt(d_dt, delta, t * d_rs + j * d_ts + g * d_gs);
        const float v = bw::ld_dt(x_dt, x, (t - j) * x_rs + h * x_cs);
        const float term = (b + d) * v;
        acc = (j == 0) ? term : (acc + term);
    }
    bw::st_dt(o_dt, out, t * o_rs + h * o_cs, acc);
}

/* ================================================================== 2. row_topk (2-pass radix-select + exact fallback) */

struct BwValIdx {
    float   val;
    int32_t idx;
};

__device__ __forceinline__ bool bw_better_vi(const BwValIdx& a, const BwValIdx& b) {
    if (a.idx < 0) return false;
    if (b.idx < 0) return true;
    return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
}

__device__ __forceinline__ void bw_write_pair(float* pairs, const bw::TensorView& pv,
                                              int64_t pair_row, int32_t gid, float val) {
    const int64_t pb = bw::rowoff(pv, pair_row, 2);
    const int64_t ps = bw::laststride(pv);
    pairs[pb]      = __int_as_float(gid);
    pairs[pb + ps] = val;
}

__device__ __forceinline__ uint32_t bw_f32_to_sortable_u32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u; /* canonicalize -0.0f == +0.0f for boundary ties */
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* Packed 64-bit descending top-k key:
 *   - High 32 bits: sortable IEEE-754 float (>= 0x007FFFFF for -INF, never 0 for non-NaN)
 *   - Low  32 bits: ~col_idx (lower column wins ties)
 *   - Key 0ull is the reserved empty sentinel (NaNs map to 0ull and are skipped). */
__device__ __forceinline__ uint64_t bw_topk_make_key(float v, uint32_t col) {
    if (isnan(v)) return 0ull;
    const uint32_t u = bw_f32_to_sortable_u32(v);
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - col);
}

__device__ __forceinline__ uint32_t bw_topk_key_idx(uint64_t w) {
    return 0xFFFFFFFFu - static_cast<uint32_t>(w & 0xFFFFFFFFull);
}

template <int PT>
__device__ __forceinline__ void bw_topk_insert(uint64_t t[PT], uint64_t k) {
    if (k > t[PT - 1]) {
        uint64_t c = k;
#pragma unroll
        for (int q = 0; q < PT; ++q) {
            const uint64_t hi = (t[q] > c) ? t[q] : c;
            c = (t[q] > c) ? c : t[q];
            t[q] = hi;
        }
    }
}

template <int PT>
__device__ __forceinline__ uint64_t bw_topk_warp_round(uint64_t t[PT]) {
    unsigned long long m = static_cast<unsigned long long>(t[0]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long p = __shfl_xor_sync(0xFFFFFFFFu, m, off);
        if (p > m) m = p;
    }
    const uint64_t win = static_cast<uint64_t>(m);
    if (win != 0ull && t[0] == win) {
#pragma unroll
        for (int q = 0; q < PT - 1; ++q) t[q] = t[q + 1];
        t[PT - 1] = 0ull;
    }
    return win;
}

/* 2-stage multi-CTA register top-k (100% exact when PT >= R and RC == R):
 *   - Stage 1: kWPB=4 independent warps per CTA (128 threads, 0 barriers, 0 SMEM).
 *     Each warp scans its chunk with 4x-unrolled 16B coalesced loads (uint4 BF16 / float4 F32)
 *     and emits its exact top-R keys to scratch.
 *   - Stage 2: 1 warp per row scans nch * R survivors and writes bit-exact idx/val/pairs
 *     (reading original x[col] for the final R winners to preserve exact -0.0f bits). */
constexpr int kRowTopkWpb    = 4;
constexpr int kRowTopkUnroll = 4;

template <int PT, bool IS_BF16>
__global__ __launch_bounds__(32 * kRowTopkWpb) void bw_row_topk_stage1_kernel(
    const void* __restrict__ x, int64_t x_ld,
    uint64_t* __restrict__ partial,
    int64_t M, int64_t N, int64_t R, int64_t nch, int64_t ch_w) {
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    const int64_t c = static_cast<int64_t>(blockIdx.x) * kRowTopkWpb + (threadIdx.x >> 5);
    if (m >= M || c >= nch) return;

    const int lane = threadIdx.x & 31;
    const int64_t c0 = c * ch_w;
    const int64_t c1 = (c0 + ch_w < N) ? (c0 + ch_w) : N;

    uint64_t t[PT];
#pragma unroll
    for (int q = 0; q < PT; ++q) t[q] = 0ull;

    if (c0 < c1) {
        if constexpr (IS_BF16) {
            const uint16_t* row = static_cast<const uint16_t*>(x) + m * x_ld;
            const int64_t v0 = c0 >> 3;
            const int64_t v1 = c1 >> 3;
            const int64_t step = 32 * kRowTopkUnroll;
            int64_t v = v0 + lane;
            for (; v + (kRowTopkUnroll - 1) * 32 < v1; v += step) {
                uint4 p[kRowTopkUnroll];
#pragma unroll
                for (int u = 0; u < kRowTopkUnroll; ++u) {
                    p[u] = *reinterpret_cast<const uint4*>(row + (v + u * 32) * 8);
                }
#pragma unroll
                for (int u = 0; u < kRowTopkUnroll; ++u) {
                    const uint32_t base = static_cast<uint32_t>((v + u * 32) * 8);
                    const uint32_t w0 = p[u].x, w1 = p[u].y, w2 = p[u].z, w3 = p[u].w;
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu)), base + 0u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w0 >> 16)),      base + 1u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu)), base + 2u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w1 >> 16)),      base + 3u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu)), base + 4u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w2 >> 16)),      base + 5u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w3 & 0xFFFFu)), base + 6u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(w3 >> 16)),      base + 7u));
                }
            }
            for (; v < v1; v += 32) {
                const uint4 p = *reinterpret_cast<const uint4*>(row + v * 8);
                const uint32_t base = static_cast<uint32_t>(v * 8);
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu)), base + 0u));
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.x >> 16)),      base + 1u));
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu)), base + 2u));
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.y >> 16)),      base + 3u));
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu)), base + 4u));
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.z >> 16)),      base + 5u));
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu)), base + 6u));
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(static_cast<uint16_t>(p.w >> 16)),      base + 7u));
            }
            for (int64_t i = (v1 << 3) + lane; i < c1; i += 32) {
                bw_topk_insert<PT>(t, bw_topk_make_key(bw::bf16_to_f32(row[i]), static_cast<uint32_t>(i)));
            }
        } else {
            const float* row = static_cast<const float*>(x) + m * x_ld;
            const int64_t v0 = c0 >> 2;
            const int64_t v1 = c1 >> 2;
            const int64_t step = 32 * kRowTopkUnroll;
            int64_t v = v0 + lane;
            for (; v + (kRowTopkUnroll - 1) * 32 < v1; v += step) {
                float4 p[kRowTopkUnroll];
#pragma unroll
                for (int u = 0; u < kRowTopkUnroll; ++u) {
                    p[u] = *reinterpret_cast<const float4*>(row + (v + u * 32) * 4);
                }
#pragma unroll
                for (int u = 0; u < kRowTopkUnroll; ++u) {
                    const uint32_t base = static_cast<uint32_t>((v + u * 32) * 4);
                    bw_topk_insert<PT>(t, bw_topk_make_key(p[u].x, base + 0u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(p[u].y, base + 1u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(p[u].z, base + 2u));
                    bw_topk_insert<PT>(t, bw_topk_make_key(p[u].w, base + 3u));
                }
            }
            for (; v < v1; v += 32) {
                const float4 p = *reinterpret_cast<const float4*>(row + v * 4);
                const uint32_t base = static_cast<uint32_t>(v * 4);
                bw_topk_insert<PT>(t, bw_topk_make_key(p.x, base + 0u));
                bw_topk_insert<PT>(t, bw_topk_make_key(p.y, base + 1u));
                bw_topk_insert<PT>(t, bw_topk_make_key(p.z, base + 2u));
                bw_topk_insert<PT>(t, bw_topk_make_key(p.w, base + 3u));
            }
            for (int64_t i = (v1 << 2) + lane; i < c1; i += 32) {
                bw_topk_insert<PT>(t, bw_topk_make_key(row[i], static_cast<uint32_t>(i)));
            }
        }
    }

    uint64_t* out = partial + (m * nch + c) * R;
    for (int64_t r = 0; r < R; ++r) {
        const uint64_t w = bw_topk_warp_round<PT>(t);
        if (lane == 0) out[r] = w;
    }
}

template <int PT>
__global__ __launch_bounds__(32) void bw_row_topk_stage2_kernel(
    const uint64_t* __restrict__ partial,
    const void* __restrict__ x, bw::TensorView xv,
    void* __restrict__ idx_out, bw::TensorView iv,
    void* __restrict__ val_out, bw::TensorView vv,
    float* __restrict__ pairs, bw::TensorView pv,
    const int32_t* __restrict__ ids_tab,
    int64_t M, int64_t N, int64_t R, int64_t n_cand, int64_t vocab_off) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int lane = threadIdx.x;

    uint64_t t[PT];
#pragma unroll
    for (int q = 0; q < PT; ++q) t[q] = 0ull;

    const uint64_t* p = partial + m * n_cand;
    int64_t i = lane;
    for (; i + (kRowTopkUnroll - 1) * 32 < n_cand; i += 32 * kRowTopkUnroll) {
        uint64_t k[kRowTopkUnroll];
#pragma unroll
        for (int u = 0; u < kRowTopkUnroll; ++u) k[u] = p[i + u * 32];
#pragma unroll
        for (int u = 0; u < kRowTopkUnroll; ++u) bw_topk_insert<PT>(t, k[u]);
    }
    for (; i < n_cand; i += 32) bw_topk_insert<PT>(t, p[i]);

    const int64_t xb = bw::rowoff(xv, m, N), xs = bw::laststride(xv);
    const int64_t ib = bw::rowoff(iv, m, R), is = bw::laststride(iv);
    const int64_t vb = bw::rowoff(vv, m, R), vs = bw::laststride(vv);

    for (int64_t r = 0; r < R; ++r) {
        const uint64_t w = bw_topk_warp_round<PT>(t);
        if (lane == 0) {
            int64_t gid64 = -1;
            float   ov    = -INFINITY;
            if (w != 0ull) {
                const uint32_t col = bw_topk_key_idx(w);
                gid64 = ids_tab ? static_cast<int64_t>(ids_tab[col])
                                : static_cast<int64_t>(col) + vocab_off;
                ov    = bw::ld_dt(xv.dtype, x, xb + static_cast<int64_t>(col) * xs);
            }
            bw::st_int(iv.dtype, idx_out, ib + r * is, gid64);
            bw::st_dt(vv.dtype, val_out, vb + r * vs, ov);
            if (pairs) bw_write_pair(pairs, pv, m * R + r, static_cast<int32_t>(gid64), ov);
        }
    }
}

template <int kThreads>
__device__ __forceinline__ BwValIdx bw_block_best_vi(BwValIdx v) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float   s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, v.val, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, v.idx, off);
        BwValIdx other { ov, oi };
        if (bw_better_vi(other, v)) v = other;
    }
    if (lane == 0) { s_val[wid] = v.val; s_idx[wid] = v.idx; }
    __syncthreads();
    BwValIdx out = (threadIdx.x < kWarps) ? BwValIdx{ s_val[threadIdx.x], s_idx[threadIdx.x] }
                                          : BwValIdx{ -INFINITY, -1 };
    if (wid == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, out.val, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, out.idx, off);
            BwValIdx other { ov, oi };
            if (bw_better_vi(other, out)) out = other;
        }
        if (lane == 0) { s_val[0] = out.val; s_idx[0] = out.idx; }
    }
    __syncthreads();
    BwValIdx res { s_val[0], s_idx[0] };
    __syncthreads();
    return res;
}

/* 2-pass 11-bit radix-select row_topk: reads vocab TWICE instead of R times (~15-30x faster
 * on V=100K, R=32..64), with exact bit-for-bit tie-breaking (lower col wins) and NaN exclusion. */
template <int kThreads>
__global__ void bw_row_topk_kernel(const void* __restrict__ x, bw::TensorView xv,
                                   void* __restrict__ idx_out, bw::TensorView iv,
                                   void* __restrict__ val_out, bw::TensorView vv,
                                   float* __restrict__ pairs, bw::TensorView pv,
                                   const int32_t* __restrict__ ids_tab,
                                   int64_t M, int64_t N, int64_t R, int64_t vocab_off) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    const int64_t xb = bw::rowoff(xv, m, N), xs = bw::laststride(xv);
    const int64_t ib = bw::rowoff(iv, m, R), is = bw::laststride(iv);
    const int64_t vb = bw::rowoff(vv, m, R), vs = bw::laststride(vv);

    /* Fast path for large N and moderate R <= 256: 2-level 11-bit FP32 radix filter. */
    constexpr int kBins    = 2048;
    constexpr int kMaxCand = 2048;
    __shared__ uint32_t s_hist[kBins];
    __shared__ float    s_cval[kMaxCand];
    __shared__ int32_t  s_cidx[kMaxCand];
    __shared__ uint8_t  s_flag[kThreads];
    __shared__ int32_t  s_cut_bin;
    __shared__ int32_t  s_cut_shift;
    __shared__ int32_t  s_cut_mode;
    __shared__ uint64_t s_above1;
    __shared__ int32_t  s_cand_cnt;
    __shared__ int32_t  s_overflow;

    const bool try_radix = (N > 512 && R > 4 && R <= 256);
    if (try_radix) {
        for (int b = threadIdx.x; b < kBins; b += kThreads) s_hist[b] = 0u;
        if (threadIdx.x == 0) {
            s_cut_bin = -1; s_cut_shift = 21; s_cut_mode = 0; s_above1 = 0;
            s_cand_cnt = 0; s_overflow = 0;
        }
        __syncthreads();

        /* Pass 1a: top 11-bit histogram over non-NaN logits. */
        for (int64_t i = threadIdx.x; i < N; i += kThreads) {
            const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
            if (!isnan(v)) {
                const uint32_t bin = bw_f32_to_sortable_u32(v) >> 21;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            uint64_t cum = 0;
            int32_t cut = 0;
            uint64_t above = 0;
            for (int b = kBins - 1; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (cum + cnt >= static_cast<uint64_t>(R)) {
                    above = cum;
                    cum += cnt;
                    cut = b;
                    break;
                }
                cum += cnt;
            }
            if (cum == 0) {
                s_cut_bin = kBins; s_cut_shift = 21; s_cut_mode = 0;
            } else if (cum <= static_cast<uint64_t>(kMaxCand)) {
                s_cut_bin = cut; s_cut_shift = 21; s_cut_mode = 0;
            } else {
                s_cut_bin = cut; s_above1 = above; s_cut_mode = 1;
            }
        }
        __syncthreads();

        /* Pass 1b: 2nd 11-bit histogram inside the cut bin (22-bit precision). */
        if (s_cut_mode == 1) {
            const uint32_t cut1 = static_cast<uint32_t>(s_cut_bin);
            for (int b = threadIdx.x; b < kBins; b += kThreads) s_hist[b] = 0u;
            __syncthreads();

            for (int64_t i = threadIdx.x; i < N; i += kThreads) {
                const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
                if (!isnan(v)) {
                    const uint32_t key = bw_f32_to_sortable_u32(v);
                    if ((key >> 21) == cut1) {
                        atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
                    }
                }
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                uint64_t cum = s_above1;
                int32_t cut2 = 0;
                for (int b = kBins - 1; b >= 0; --b) {
                    cum += s_hist[b];
                    if (cum >= static_cast<uint64_t>(R)) {
                        cut2 = b;
                        break;
                    }
                }
                const uint32_t cut22  = (cut1 << 11) | static_cast<uint32_t>(cut2);
                const uint32_t ninf22 = bw_f32_to_sortable_u32(-INFINITY) >> 10;
                if (cum <= static_cast<uint64_t>(kMaxCand)) {
                    s_cut_bin = static_cast<int32_t>(cut22);
                    s_cut_shift = 10;
                    s_cut_mode = 0;
                } else if (cut22 == ninf22) {
                    s_cut_bin = static_cast<int32_t>(cut22);
                    s_cut_shift = 10;
                    s_cut_mode = 2;
                } else {
                    s_overflow = 1;
                }
            }
            __syncthreads();
        }

        if (!s_overflow) {
            const uint32_t cut   = static_cast<uint32_t>(s_cut_bin);
            const int32_t  shift = s_cut_shift;
            const int32_t  mode  = s_cut_mode;
            /* Pass 2: gather all items above threshold into SMEM (<= kMaxCand). */
            for (int64_t i = threadIdx.x; i < N; i += kThreads) {
                const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
                if (!isnan(v)) {
                    const uint32_t bin = bw_f32_to_sortable_u32(v) >> shift;
                    const bool keep = (mode == 2) ? (bin > cut) : (bin >= cut);
                    if (keep) {
                        const int32_t pos = atomicAdd(&s_cand_cnt, 1);
                        if (pos < kMaxCand) {
                            s_cval[pos] = v;
                            s_cidx[pos] = static_cast<int32_t>(i);
                        }
                    }
                }
            }
            __syncthreads();

            if (mode == 2) {
                for (int64_t base = 0; base < N && s_cand_cnt < static_cast<int32_t>(R); base += kThreads) {
                    const int64_t i = base + threadIdx.x;
                    s_flag[threadIdx.x] = (i < N && bw::ld_dt(xv.dtype, x, xb + i * xs) == -INFINITY) ? 1u : 0u;
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        for (int t = 0; t < kThreads && s_cand_cnt < static_cast<int32_t>(R); ++t) {
                            if (s_flag[t]) {
                                const int32_t pos = s_cand_cnt++;
                                if (pos < kMaxCand) {
                                    s_cval[pos] = -INFINITY;
                                    s_cidx[pos] = static_cast<int32_t>(base + t);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            const int32_t ncand = s_cand_cnt;
            float   prev_val = INFINITY;
            int32_t prev_idx = -1;
            bool exhausted = false;
            for (int64_t r = 0; r < R; ++r) {
                BwValIdx best { -INFINITY, -1 };
                if (!exhausted) {
                    for (int32_t c = threadIdx.x; c < ncand; c += kThreads) {
                        const float   v  = s_cval[c];
                        const int32_t ii = s_cidx[c];
                        if (prev_idx >= 0) {
                            if (v > prev_val) continue;
                            if (v == prev_val && ii <= prev_idx) continue;
                        }
                        BwValIdx cand { v, ii };
                        if (bw_better_vi(cand, best)) best = cand;
                    }
                    best = bw_block_best_vi<kThreads>(best);
                    if (best.idx < 0) exhausted = true;
                }
                const bool ok = !exhausted && best.idx >= 0;
                const int64_t gid64 = ok ? (ids_tab ? static_cast<int64_t>(ids_tab[best.idx])
                                                    : static_cast<int64_t>(best.idx) + vocab_off)
                                         : -1;
                const float   ov  = ok ? best.val : -INFINITY;
                if (threadIdx.x == 0) {
                    bw::st_int(iv.dtype, idx_out, ib + r * is, gid64);
                    bw::st_dt(vv.dtype, val_out, vb + r * vs, ov);
                    if (pairs) bw_write_pair(pairs, pv, m * R + r, static_cast<int32_t>(gid64), ov);
                }
                if (ok) { prev_val = best.val; prev_idx = best.idx; }
                __syncthreads();
            }
            return;
        }
    }

    /* Exact general fallback (small N, small R <= 4, or degenerate >2048 tie bin). */
    float   prev_val = INFINITY;
    int32_t prev_idx = -1;
    bool exhausted = false;

    for (int64_t r = 0; r < R; ++r) {
        BwValIdx best { -INFINITY, -1 };
        if (!exhausted) {
            for (int64_t i = threadIdx.x; i < N; i += kThreads) {
                const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
                if (isnan(v)) continue;
                const int32_t ii = static_cast<int32_t>(i);
                if (prev_idx >= 0) {
                    if (v > prev_val) continue;
                    if (v == prev_val && ii <= prev_idx) continue;
                }
                BwValIdx cand { v, ii };
                if (bw_better_vi(cand, best)) best = cand;
            }
            best = bw_block_best_vi<kThreads>(best);
            if (best.idx < 0) exhausted = true;
        }
        const bool ok = !exhausted && best.idx >= 0;
        const int64_t gid64 = ok ? (ids_tab ? static_cast<int64_t>(ids_tab[best.idx])
                                            : static_cast<int64_t>(best.idx) + vocab_off)
                                 : -1;
        const float   ov  = ok ? best.val : -INFINITY;
        if (threadIdx.x == 0) {
            bw::st_int(iv.dtype, idx_out, ib + r * is, gid64);
            bw::st_dt(vv.dtype, val_out, vb + r * vs, ov);
            if (pairs) bw_write_pair(pairs, pv, m * R + r, static_cast<int32_t>(gid64), ov);
        }
        if (ok) { prev_val = best.val; prev_idx = best.idx; }
        __syncthreads();
    }
}

/* ================================================================== 3. row_topk_merge
 *
 * Supports arbitrary W*R <= 8192 (using a shared bitset) and strided TensorView `gv` (P1-8, P1-9).
 */
__global__ void bw_row_topk_merge_kernel(const float* __restrict__ g, bw::TensorView gv,
                                         void* __restrict__ idx_out, bw::TensorView iv,
                                         void* __restrict__ val_out, bw::TensorView vv,
                                         int64_t M, int64_t R, int64_t W) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    const int64_t ncand = W * R;
    const int64_t gs    = bw::laststride(gv);
    const int64_t ib    = bw::rowoff(iv, m, R), is = bw::laststride(iv);
    const int64_t vb    = bw::rowoff(vv, m, R), vs = bw::laststride(vv);

    constexpr int kBitWords = 256; /* supports up to 8192 candidates */
    __shared__ uint32_t s_used[kBitWords];
    const int nwords = static_cast<int>((ncand + 31) >> 5);
    for (int w = threadIdx.x; w < nwords; w += blockDim.x) s_used[w] = 0u;
    __syncthreads();

    for (int64_t r = 0; r < R; ++r) {
        BwValIdx best { -INFINITY, -1 };
        int32_t  best_c = -1;
        for (int64_t c = threadIdx.x; c < ncand; c += blockDim.x) {
            if ((s_used[c >> 5] >> (c & 31)) & 1u) continue;
            const int64_t gb  = bw::rowoff(gv, m * ncand + c, 2);
            const int32_t cid = __float_as_int(g[gb]);
            const float   val = g[gb + gs];
            if (cid < 0 || isnan(val)) continue;
            BwValIdx cand { val, cid };
            if (bw_better_vi(cand, best)) {
                best   = cand;
                best_c = static_cast<int32_t>(c);
            }
        }
        /* Warp reduction (1 warp = 32 threads per row). */
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best.val, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best.idx, off);
            const int32_t oc = __shfl_xor_sync(0xffffffffu, best_c,   off);
            BwValIdx other { ov, oi };
            if (bw_better_vi(other, best) ||
                (other.idx >= 0 && best.idx >= 0 && other.val == best.val &&
                 other.idx == best.idx && oc < best_c)) {
                best   = other;
                best_c = oc;
            }
        }
        if (threadIdx.x == 0) {
            if (best_c >= 0) s_used[best_c >> 5] |= (1u << (best_c & 31));
            bw::st_int(iv.dtype, idx_out, ib + r * is, best_c >= 0 ? best.idx : -1);
            bw::st_dt(vv.dtype, val_out, vb + r * vs, best_c >= 0 ? best.val : -INFINITY);
        }
        __syncwarp();
    }
}

/* ================================================================== 4. logit_rerank (BF16 & INT8)
 *
 * - Removed `__restrict__` from `idx_in`/`idx_out` for safe in-place aliasing (P1-3).
 * - FP32 accumulation + int4/uint4 loads + SMEM `sX` tiling across all R candidates (Opt #7).
 * - Strided TensorView `pv` for `pairs` (P1-9).
 */
__device__ __forceinline__ float bw_rerank_dot4_s8(int32_t w4, const float* xp) {
    const float w0 = static_cast<float>((w4 << 24) >> 24);
    const float w1 = static_cast<float>((w4 << 16) >> 24);
    const float w2 = static_cast<float>((w4 << 8)  >> 24);
    const float w3 = static_cast<float>(w4 >> 24);
    return fmaf(w3, xp[3], fmaf(w2, xp[2], fmaf(w1, xp[1], w0 * xp[0])));
}

template <bool kInt8Head>
__global__ __launch_bounds__(128, 4) void bw_logit_rerank_kernel(
    const void* __restrict__ x, bw::TensorView xv,
    const void* __restrict__ head, bw::TensorView hv,
    const void* idx_in, bw::TensorView iiv,
    void* idx_out, bw::TensorView iov,
    void* __restrict__ val_out, bw::TensorView vv,
    float* __restrict__ pairs, bw::TensorView pv,
    int64_t M, int64_t R, int64_t NV, int64_t K, int64_t vocab_off, int64_t lm_rb) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    constexpr int kMaxR = 64;
    constexpr int kChunk = 512; /* 512 floats = 2 KB SMEM */
    __shared__ int32_t s_id[kMaxR];
    __shared__ float   s_sc[kMaxR];
    __shared__ float   s_x[kChunk];

    const int wid  = threadIdx.x >> 5; /* 0..3 */
    const int lane = threadIdx.x & 31;

    const int64_t iib = bw::rowoff(iiv, m, R), iis = bw::laststride(iiv);
    const int64_t xb  = bw::rowoff(xv, m, K),  xs  = bw::laststride(xv);
    const int64_t hs  = bw::laststride(hv);

    if (threadIdx.x < R) {
        s_id[threadIdx.x] = static_cast<int32_t>(bw::ld_int(iiv.dtype, idx_in, iib + threadIdx.x * iis));
        s_sc[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    /* Stream K in 512-element chunks into s_x once per row; 4 warps rescore all R candidates. */
    for (int64_t k0 = 0; k0 < K; k0 += kChunk) {
        const int64_t klen = ((K - k0) < kChunk) ? (K - k0) : kChunk;
        for (int64_t j = threadIdx.x; j < klen; j += 128)
            s_x[j] = bw::ld_dt(xv.dtype, x, xb + (k0 + j) * xs);
        __syncthreads();

        for (int c = wid; c < static_cast<int>(R); c += 4) {
            const int32_t gid   = s_id[c];
            const int64_t local = static_cast<int64_t>(gid) - vocab_off;
            if (gid < 0 || local < 0 || local >= NV) continue;

            float part = 0.0f;
            if constexpr (kInt8Head) {
                const uint8_t*  w_row  = static_cast<const uint8_t*>(head) + local * lm_rb;
                const uint16_t* ws_row = reinterpret_cast<const uint16_t*>(w_row + K);
                /* klen is a multiple of 128 because K % 128 == 0 and kChunk == 512. */
                for (int64_t off = 0; off < klen; off += 128) {
                    const int64_t kb = (k0 + off) >> 7;
                    const float wsc  = bw::bf16_to_f32(ws_row[kb]);
                    const int32_t w4 = *reinterpret_cast<const int32_t*>(w_row + k0 + off + lane * 4);
                    part = fmaf(bw_rerank_dot4_s8(w4, &s_x[off + lane * 4]), wsc, part);
                }
            } else {
                const int64_t hb = bw::rowoff(hv, local, K);
                for (int64_t j = lane; j < klen; j += 32) {
                    const float wv = bw::ld_dt(hv.dtype, head, hb + (k0 + j) * hs);
                    part = fmaf(s_x[j], wv, part);
                }
            }
            part = bw::warp_sum_f32(part);
            if (lane == 0) s_sc[c] += part;
        }
        __syncthreads();
    }

    if (threadIdx.x < R) {
        const int32_t gid   = s_id[threadIdx.x];
        const int64_t local = static_cast<int64_t>(gid) - vocab_off;
        if (gid < 0 || local < 0 || local >= NV) {
            s_id[threadIdx.x] = -1;
            s_sc[threadIdx.x] = -INFINITY;
        }
    }
    __syncthreads();

    /* Exact descending selection sort (ties -> lower global id; -1 pads at tail). */
    if (threadIdx.x == 0) {
        const int64_t iob = bw::rowoff(iov, m, R), ios = bw::laststride(iov);
        const int64_t vb  = bw::rowoff(vv, m, R),  vs  = bw::laststride(vv);
        uint64_t used = 0;
        for (int r = 0; r < static_cast<int>(R); ++r) {
            int best_c = -1;
            BwValIdx best { -INFINITY, -1 };
            for (int c = 0; c < static_cast<int>(R); ++c) {
                if ((used >> c) & 1ull) continue;
                const int32_t id = s_id[c];
                const float   v  = s_sc[c];
                if (id < 0 || isnan(v)) continue;
                BwValIdx cand { v, id };
                if (bw_better_vi(cand, best)) { best = cand; best_c = c; }
            }
            if (best_c >= 0) used |= (1ull << best_c);
            const int32_t out_id = (best_c >= 0) ? best.idx : -1;
            const float   out_v  = (best_c >= 0) ? best.val : -INFINITY;
            bw::st_int(iov.dtype, idx_out, iob + r * ios, out_id);
            bw::st_dt(vv.dtype, val_out, vb + r * vs, out_v);
            if (pairs) bw_write_pair(pairs, pv, m * R + r, out_id, out_v);
        }
    }
}

/* ================================================================== 5. dflash_select
 *
 * Register-only `float ax[8]` (zero SMEM, zero __syncwarp() barriers! Opt #10).
 */
__global__ __launch_bounds__(32, 16) void bw_dflash_select_kernel(
    const void* __restrict__ cand, bw::TensorView cv,
    const void* __restrict__ unary, bw::TensorView uv,
    const void* __restrict__ hp, bw::TensorView hpv,
    const void* __restrict__ anchor, bw::TensorView av,
    const void* __restrict__ pred, bw::TensorView prv,
    const void* __restrict__ succ, bw::TensorView suv,
    void* __restrict__ tokens, bw::TensorView tv,
    int64_t M, int64_t steps, int64_t K, int64_t R, int64_t NV, int64_t a_stride) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int lane = threadIdx.x & 31;

    const int64_t ab  = bw::offlin(av, m * a_stride);
    int64_t pid       = bw::ld_int(av.dtype, anchor, ab);
    const int64_t prs = bw::laststride(prv);
    const int64_t sus = bw::laststride(suv);
    const int64_t hps = hp ? bw::laststride(hpv) : 1;
    const int64_t cs  = bw::laststride(cv);
    const int64_t us  = bw::laststride(uv);
    const int64_t tb  = (tv.rank == 2 && tv.shape[1] >= steps)
                      ? (m * tv.stride[0])
                      : bw::rowoff(tv, m, steps);
    const int64_t ts  = (tv.rank == 2 && tv.shape[1] >= steps)
                      ? tv.stride[1]
                      : bw::laststride(tv);

    for (int64_t s = 0; s < steps; ++s) {
        const bool pid_ok = (pid >= 0 && pid < NV);
        const int64_t prb = pid_ok ? bw::rowoff(prv, pid, R) : 0;
        const int64_t hpb = hp ? bw::rowoff(hpv, m * steps + s, R) : 0;

        float ax[8];
        if (pid_ok) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int64_t r = lane + t * 32;
                if (r < R) {
                    const float pv = bw::ld_dt(prv.dtype, pred, prb + r * prs);
                    const float hv = hp ? bw::ld_dt(hpv.dtype, hp, hpb + r * hps) : 1.0f;
                    ax[t] = pv * hv;
                }
            }
        }

        const int64_t cb = bw::rowoff(cv, m * steps + s, K);
        const int64_t ub = bw::rowoff(uv, m * steps + s, K);
        int64_t best_tok = -1;
        float   best_sc  = -INFINITY;

        for (int64_t k = 0; k < K; ++k) {
            const int64_t tok = bw::ld_int(cv.dtype, cand, cb + k * cs);
            float sc = bw::ld_dt(uv.dtype, unary, ub + k * us);
            if (pid_ok && tok >= 0 && tok < NV) {
                const int64_t sub = bw::rowoff(suv, tok, R);
                float dot = 0.0f;
                for (int64_t r = lane; r < R; r += 32) {
                    const int t = static_cast<int>(r >> 5);
                    float a_val;
                    if (t < 8) {
                        a_val = ax[t];
                    } else {
                        const float pv = bw::ld_dt(prv.dtype, pred, prb + r * prs);
                        const float hv = hp ? bw::ld_dt(hpv.dtype, hp, hpb + r * hps) : 1.0f;
                        a_val = pv * hv;
                    }
                    dot = fmaf(a_val, bw::ld_dt(suv.dtype, succ, sub + r * sus), dot);
                }
                sc += bw::warp_sum_f32(dot);
            }
            if (k == 0 || sc > best_sc) {
                best_sc  = sc;
                best_tok = tok;
            }
        }
        if (lane == 0) bw::st_int(tv.dtype, tokens, tb + s * ts, best_tok);
        pid = best_tok;
    }
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int bw_rad_dflash_conv(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = rad_arg_in(a, 0);
    const RadTensor* tdl = rad_arg_in(a, 1);
    const RadTensor* tbs = rad_arg_in(a, 2);
    const RadTensor* to  = rad_arg_in(a, 3);
    if (!tx || !tdl || !tbs || !to) return RAD_E_INVAL;
    if (tx->data == to->data) return RAD_E_INVAL;
    if (tx->rank != 2 || to->rank != 2) return RAD_E_SHAPE;

    const int64_t T     = tx->shape[0];
    const int64_t H     = tx->shape[1];
    const int64_t taps  = rad_args_geti_or(a, "taps", 0);
    const int64_t group = rad_args_geti_or(a, "group_size", 0);
    const int64_t NG    = rad_args_geti_or(a, "NG", 0);
    const int64_t bsz   = rad_args_geti_or(a, "block_size", 0);
    if (T <= 0 || H <= 0 || taps <= 0 || group <= 0 || NG <= 0 || bsz <= 0) return RAD_E_SHAPE;
    if (to->shape[0] != T || to->shape[1] != H || H != NG * group) return RAD_E_SHAPE;
    if (rad_tensor_numel(tbs) < taps * H) return RAD_E_SHAPE;

    int64_t d_rs = 0, d_ts = 0, d_gs = 0;
    if (tdl->rank == 3) {
        if (tdl->shape[0] < T || tdl->shape[1] < taps || tdl->shape[2] < NG) return RAD_E_SHAPE;
        d_rs = tdl->stride[0]; d_ts = tdl->stride[1]; d_gs = tdl->stride[2];
    } else if (tdl->rank == 2) {
        if (tdl->shape[0] < T || tdl->shape[1] < taps * NG) return RAD_E_SHAPE;
        d_rs = tdl->stride[0]; d_gs = tdl->stride[1]; d_ts = NG * d_gs;
    } else {
        return RAD_E_SHAPE;
    }

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_dflash_conv");

    const bool bs_contig = (tbs->rank == 1)
                               ? (tbs->stride[0] == 1)
                               : (tbs->rank == 2 && tbs->stride[1] == 1 && tbs->stride[0] == H);
    const bool fast_bf16 = (tx->dtype == RAD_BF16 && tdl->dtype == RAD_BF16 &&
                            tbs->dtype == RAD_BF16 && to->dtype == RAD_BF16 &&
                            (H % 8) == 0 && (group % 8) == 0 &&
                            tx->stride[1] == 1 && to->stride[1] == 1 &&
                            (tx->stride[0] % 8) == 0 && (to->stride[0] % 8) == 0 &&
                            bs_contig && bw::is_aligned16(tx->data) &&
                            bw::is_aligned16(tbs->data) && bw::is_aligned16(to->data));

    if (fast_bf16 && (taps == 4 || taps == 2)) {
        const int64_t vpr = H / 8;
        /* T in gridDim.x (2^31-1 limit), H/8 tiles in gridDim.y (P0-4 fixed!). */
        dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((vpr + 255) / 256));
        if (taps == 4) {
            bw_dflash_conv_bf16_vec8_kernel<4><<<grid, 256, 0, cs>>>(
                static_cast<const uint16_t*>(tx->data),
                static_cast<const uint16_t*>(tdl->data),
                static_cast<const uint16_t*>(tbs->data),
                static_cast<uint16_t*>(to->data),
                T, H, group, NG, bsz, tx->stride[0], to->stride[0], d_rs, d_ts, d_gs);
        } else {
            bw_dflash_conv_bf16_vec8_kernel<2><<<grid, 256, 0, cs>>>(
                static_cast<const uint16_t*>(tx->data),
                static_cast<const uint16_t*>(tdl->data),
                static_cast<const uint16_t*>(tbs->data),
                static_cast<uint16_t*>(to->data),
                T, H, group, NG, bsz, tx->stride[0], to->stride[0], d_rs, d_ts, d_gs);
        }
        return bw::check_cuda(cudaGetLastError());
    }

    const unsigned grid = static_cast<unsigned>((T * H + 255) / 256);
    bw_dflash_conv_kernel<<<grid, 256, 0, cs>>>(
        tx->data, tx->dtype, tdl->data, tdl->dtype, tbs->data, bw::make_view(tbs),
        to->data, to->dtype, T, H, taps, group, bsz,
        tx->stride[0], tx->stride[1], to->stride[0], to->stride[1], d_rs, d_ts, d_gs);
    return bw::check_cuda(cudaGetLastError());
}

static inline int64_t bw_row_topk_nch(int64_t M, int64_t N) {
    int64_t nch = (M <= 4) ? 256 : ((M <= 16) ? 128 : ((M <= 64) ? 64 : 32));
    int64_t max_ch = N / 256;
    if (max_ch < 1) max_ch = 1;
    if (nch > max_ch) nch = max_ch;
    return nch;
}

extern "C" int64_t bw_rad_row_topk_scratch(const RadArgs* a) {
    if (!a) return 0;
    const RadTensor* tx = (a->n_t > 0) ? rad_arg_in(a, 0) : nullptr;
    if (tx && tx->dtype != RAD_BF16 && tx->dtype != RAD_F32) return 0;
    const char* dt = rad_args_gets_or(a, "dtype", nullptr);
    if (dt && std::strcmp(dt, "bf16") != 0 && std::strcmp(dt, "f32") != 0) return 0;
    const int64_t N = rad_args_geti_or(a, "N", tx ? rad_tensor_lastdim(tx) : 0);
    const int64_t R = rad_args_geti_or(a, "R", 1);
    if (N < 4096 || N > 0x7FFFFFFFLL || R < 1 || R > 32) return 0;
    int64_t m_cap = rad_args_geti_or(a, "M", tx ? bw::tensor_rows_for(tx, N) : 64);
    if (m_cap <= 0) m_cap = 64;
    if (m_cap > 256) m_cap = 256;
    /* Upper-bound across all regime breakpoints <= m_cap so smaller M never exceeds planned scratch. */
    const int64_t probes[4] = { m_cap, (m_cap < 4 ? m_cap : 4), (m_cap < 16 ? m_cap : 16), (m_cap < 64 ? m_cap : 64) };
    int64_t max_slots = 0;
    for (int i = 0; i < 4; ++i) {
        const int64_t pm = probes[i];
        if (pm > 0) {
            const int64_t slots = pm * bw_row_topk_nch(pm, N);
            if (slots > max_slots) max_slots = slots;
        }
    }
    return max_slots * R * static_cast<int64_t>(sizeof(uint64_t));
}

extern "C" int bw_rad_row_topk(const RadArgs* a, RadStream s) {
    const RadTensor* tx    = rad_arg_in(a, 0);
    const RadTensor* tidx  = rad_arg_in(a, 1);
    const RadTensor* tval  = rad_arg_in(a, 2);
    const RadTensor* pairs = rad_arg_in(a, 3);
    const RadTensor* tids  = rad_arg_in(a, 4);
    if (!tx || !tidx || !tval) return RAD_E_INVAL;

    const int64_t N   = rad_args_geti_or(a, "N", rad_tensor_lastdim(tx));
    const int64_t R   = rad_args_geti_or(a, "R", 1);
    const int64_t off = rad_args_geti_or(a, "vocab_off", 0);
    if (N <= 0 || R <= 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(tx, N);
    if (M <= 0 || rad_tensor_numel(tidx) < M * R || rad_tensor_numel(tval) < M * R)
        return RAD_E_SHAPE;
    if (pairs && (pairs->dtype != RAD_F32 || rad_tensor_numel(pairs) < M * R * 2))
        return RAD_E_SHAPE;
    if (tids && (tids->dtype != RAD_I32 || tids->rank != 1 || tids->shape[0] < N ||
                 tids->stride[0] != 1 || (reinterpret_cast<uintptr_t>(tids->data) & 3u) != 0u))
        return RAD_E_SHAPE;
    const int32_t* const ids_tab = tids ? static_cast<const int32_t*>(tids->data) : nullptr;

    bw::drain_stale_error("bw_row_topk");
    cudaStream_t cs = bw::to_cuda_stream(s);

    /* Fast 2-stage multi-CTA register top-k for wide vocabularies (N >= 4096, R <= 32, M <= 256). */
    int64_t x_ld = 0;
    const bool is_bf16 = (tx->dtype == RAD_BF16);
    const bool is_f32  = (tx->dtype == RAD_F32);
    const int64_t elem_b = is_bf16 ? 2 : (is_f32 ? 4 : 0);
    if ((is_bf16 || is_f32) && N >= 4096 && N <= 0x7FFFFFFFLL && R >= 1 && R <= 32 &&
        M >= 1 && M <= 256 && a->scratch && ((reinterpret_cast<uintptr_t>(a->scratch) & 7u) == 0) &&
        bw::is_uniform_2d(tx, N, &x_ld) &&
        ((reinterpret_cast<uintptr_t>(tx->data) & 15u) == 0) &&
        (M == 1 || (((x_ld * elem_b) & 15) == 0))) {
        int64_t nch = bw_row_topk_nch(M, N);
        const int64_t max_nch_by_scratch = a->scratch_bytes / (M * R * static_cast<int64_t>(sizeof(uint64_t)));
        if (max_nch_by_scratch < nch) nch = max_nch_by_scratch;
        if (nch >= 2) {
            int64_t ch_w = ((N + nch - 1) / nch + 7) & ~7LL;
            if (ch_w < 8) ch_w = 8;
            const int64_t eff_nch = (N + ch_w - 1) / ch_w;
            uint64_t* partial = static_cast<uint64_t*>(a->scratch);
            const dim3 g1(static_cast<unsigned>((eff_nch + kRowTopkWpb - 1) / kRowTopkWpb),
                          static_cast<unsigned>(M));
            int rc1 = RAD_OK;
            auto launch_2stage = [&](auto pt_tag) {
                constexpr int PT = decltype(pt_tag)::value;
                if (is_bf16) {
                    bw_row_topk_stage1_kernel<PT, true><<<g1, 32 * kRowTopkWpb, 0, cs>>>(
                        tx->data, x_ld, partial, M, N, R, eff_nch, ch_w);
                } else {
                    bw_row_topk_stage1_kernel<PT, false><<<g1, 32 * kRowTopkWpb, 0, cs>>>(
                        tx->data, x_ld, partial, M, N, R, eff_nch, ch_w);
                }
                rc1 = bw::check_cuda(cudaGetLastError());
                if (rc1 != RAD_OK) return;
                bw_row_topk_stage2_kernel<PT><<<static_cast<unsigned>(M), 32, 0, cs>>>(
                    partial, tx->data, bw::make_view(tx), tidx->data, bw::make_view(tidx),
                    tval->data, bw::make_view(tval),
                    pairs ? static_cast<float*>(pairs->data) : nullptr, bw::make_view(pairs),
                    ids_tab, M, N, R, eff_nch * R, off);
            };
            if (R <= 8)       launch_2stage(std::integral_constant<int, 8>{});
            else if (R <= 16) launch_2stage(std::integral_constant<int, 16>{});
            else              launch_2stage(std::integral_constant<int, 32>{});
            if (rc1 != RAD_OK) return rc1;
            return bw::check_cuda(cudaGetLastError());
        }
    }

    constexpr int kT = 256;
    bw_row_topk_kernel<kT><<<static_cast<unsigned>(M), kT, 0, cs>>>(
        tx->data, bw::make_view(tx), tidx->data, bw::make_view(tidx),
        tval->data, bw::make_view(tval),
        pairs ? static_cast<float*>(pairs->data) : nullptr, bw::make_view(pairs),
        ids_tab, M, N, R, off);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_row_topk_merge(const RadArgs* a, RadStream s) {
    const RadTensor* tg   = rad_arg_in(a, 0);
    const RadTensor* tidx = rad_arg_in(a, 1);
    const RadTensor* tval = rad_arg_in(a, 2);
    if (!tg || !tidx || !tval) return RAD_E_INVAL;

    const int64_t R = rad_args_geti_or(a, "R", 1);
    const int64_t W = rad_args_geti_or(a, "world_size", 1);
    if (R <= 0 || W <= 0 || W * R > 8192) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(tg) / (W * R * 2);
    if (M <= 0 || tg->dtype != RAD_F32 || rad_tensor_numel(tg) < M * W * R * 2) return RAD_E_SHAPE;
    if (rad_tensor_numel(tidx) < M * R || rad_tensor_numel(tval) < M * R) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_row_topk_merge");
    bw_row_topk_merge_kernel<<<static_cast<unsigned>(M), 32, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(tg->data), bw::make_view(tg),
        tidx->data, bw::make_view(tidx),
        tval->data, bw::make_view(tval), M, R, W);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_logit_rerank(const RadArgs* a, RadStream s, bool i8_head) {
    const RadTensor* tx    = rad_arg_in(a, 0);
    const RadTensor* th    = rad_arg_in(a, 1);
    const RadTensor* tiin  = rad_arg_in(a, 2);
    const RadTensor* tiout = rad_arg_in(a, 3);
    const RadTensor* tval  = rad_arg_in(a, 4);
    const RadTensor* pairs = rad_arg_in(a, 5);
    if (!tx || !th || !tiin || !tiout || !tval) return RAD_E_INVAL;
    if (i8_head && th->dtype != bw_iqr::BW_DT_I8_LM) return RAD_E_DTYPE;
    if (!i8_head && th->dtype != RAD_BF16 && th->dtype != RAD_F16 && th->dtype != RAD_F32)
        return RAD_E_DTYPE;

    const int64_t R   = rad_args_geti_or(a, "R", 0);
    const int64_t NV  = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t K   = rad_args_geti_or(a, "n_embd", 0);
    const int64_t off = rad_args_geti_or(a, "vocab_off", 0);
    if (R <= 0 || R > 64 || NV <= 0 || K <= 0) return RAD_E_SHAPE;
    if (i8_head && ((K % 128) != 0 || !bw::is_aligned16(th->data))) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(tx, K);
    if (M <= 0 || rad_tensor_numel(tiin) < M * R || rad_tensor_numel(tiout) < M * R ||
        rad_tensor_numel(tval) < M * R)
        return RAD_E_SHAPE;
    if (pairs && (pairs->dtype != RAD_F32 || rad_tensor_numel(pairs) < M * R * 2))
        return RAD_E_SHAPE;

    const int64_t lm_rb = i8_head ? bw_iqr::lm_row_bytes(K) : 0;
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error(i8_head ? "bw_logit_rerank_i8" : "bw_logit_rerank_bf16");
    if (i8_head) {
        bw_logit_rerank_kernel<true><<<static_cast<unsigned>(M), 128, 0, cs>>>(
            tx->data, bw::make_view(tx), th->data, bw::make_view(th),
            tiin->data, bw::make_view(tiin), tiout->data, bw::make_view(tiout),
            tval->data, bw::make_view(tval),
            pairs ? static_cast<float*>(pairs->data) : nullptr, bw::make_view(pairs),
            M, R, NV, K, off, lm_rb);
    } else {
        bw_logit_rerank_kernel<false><<<static_cast<unsigned>(M), 128, 0, cs>>>(
            tx->data, bw::make_view(tx), th->data, bw::make_view(th),
            tiin->data, bw::make_view(tiin), tiout->data, bw::make_view(tiout),
            tval->data, bw::make_view(tval),
            pairs ? static_cast<float*>(pairs->data) : nullptr, bw::make_view(pairs),
            M, R, NV, K, off, 0);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_logit_rerank_bf16(const RadArgs* a, RadStream s) {
    return bw_launch_logit_rerank(a, s, false);
}

extern "C" int bw_rad_logit_rerank_i8(const RadArgs* a, RadStream s) {
    return bw_launch_logit_rerank(a, s, true);
}

extern "C" int bw_rad_dflash_select(const RadArgs* a, RadStream s) {
    const RadTensor* tcand = rad_arg_in(a, 0);
    const RadTensor* tun   = rad_arg_in(a, 1);
    const RadTensor* thp   = rad_arg_in(a, 2);  /* optional */
    const RadTensor* tanch = rad_arg_in(a, 3);
    const RadTensor* tpred = rad_arg_in(a, 4);
    const RadTensor* tsucc = rad_arg_in(a, 5);
    const RadTensor* ttok  = rad_arg_in(a, 6);
    if (!tcand || !tun || !tanch || !tpred || !tsucc || !ttok) return RAD_E_INVAL;

    const int64_t steps    = rad_args_geti_or(a, "steps", 0);
    const int64_t K        = rad_args_geti_or(a, "top_k", 0);
    const int64_t R        = rad_args_geti_or(a, "rank", 0);
    const int64_t NV       = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t a_stride = rad_args_geti_or(a, "anchor_stride", 1);
    if (steps <= 0 || K <= 0 || R <= 0 || NV <= 0 || a_stride <= 0) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(tcand) / (steps * K);
    if (M <= 0 || rad_tensor_numel(tun) < M * steps * K || rad_tensor_numel(ttok) < M * steps)
        return RAD_E_SHAPE;
    if (ttok->rank == 2 && (ttok->shape[0] < M || ttok->shape[1] < steps)) return RAD_E_SHAPE;
    if (thp && rad_tensor_numel(thp) < M * steps * R) return RAD_E_SHAPE;
    if (rad_tensor_numel(tanch) < (M - 1) * a_stride + 1) return RAD_E_SHAPE;
    if (rad_tensor_numel(tpred) < NV * R || rad_tensor_numel(tsucc) < NV * R) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dflash_select");
    bw_dflash_select_kernel<<<static_cast<unsigned>(M), 32, 0, bw::to_cuda_stream(s)>>>(
        tcand->data, bw::make_view(tcand),
        tun->data, bw::make_view(tun),
        thp ? thp->data : nullptr, bw::make_view(thp),
        tanch->data, bw::make_view(tanch),
        tpred->data, bw::make_view(tpred),
        tsucc->data, bw::make_view(tsucc),
        ttok->data, bw::make_view(ttok),
        M, steps, K, R, NV, a_stride);
    return bw::check_cuda(cudaGetLastError());
}

namespace {

/* Stage 1 of full-vocab Markov greedy: 1 block of 64 threads per (m, tile), computing the exact
 * tile max (score, token) over 64 consecutive vocab tokens for step `l`. */
__global__ void bw_markov_tile_kernel(const void* logits, bw::TensorView lv,
                                      const void* anchor, bw::TensorView av,
                                      const void* pred, bw::TensorView pv,
                                      const void* succ, bw::TensorView sv,
                                      void* tscores, bw::TensorView tsv,
                                      void* ttokens, bw::TensorView ttv,
                                      const void* out, bw::TensorView ov,
                                      int64_t M, int64_t steps, int64_t R, int64_t V,
                                      int64_t astr, int64_t n_tiles, int64_t l, int is_f32) {
    const int64_t mt   = static_cast<int64_t>(blockIdx.x);
    const int64_t m    = mt / n_tiles;
    const int64_t tile = mt % n_tiles;
    if (m >= M) return;

    const int64_t first = tile * 64;
    const int64_t token = first + threadIdx.x;
    const int64_t ob    = (ov.rank == 2 && ov.shape[1] >= steps)
                        ? (m * ov.stride[0])
                        : bw::rowoff(ov, m, steps);
    const int64_t os    = (ov.rank == 2 && ov.shape[1] >= steps)
                        ? ov.stride[1]
                        : bw::laststride(ov);
    const int64_t pid   = (l == 0)
                        ? bw::ld_int(av.dtype, anchor, bw::offlin(av, m * astr))
                        : bw::ld_int(ov.dtype, out, ob + (l - 1) * os);
    const bool pid_ok   = (pid >= 0 && pid < V);
    const int64_t pb    = pid_ok ? bw::rowoff(pv, pid, R) : 0;
    const int64_t ps    = bw::laststride(pv);

    float my_sc  = -INFINITY;
    int64_t my_t = first;
    if (token < V) {
        const int64_t row  = m * steps + l;
        const float   base = bw::ld_dt(lv.dtype, logits, bw::rowoff(lv, row, V) + token * bw::laststride(lv));
        float sc = is_f32 ? 0.0f : base;
        if (pid_ok) {
            const int64_t sb = bw::rowoff(sv, token, R), ss = bw::laststride(sv);
            for (int64_t r = 0; r < R; ++r) {
                sc += bw::ld_dt(pv.dtype, pred, pb + r * ps) * bw::ld_dt(sv.dtype, succ, sb + r * ss);
            }
        }
        if (is_f32) sc += base;
        if (!isnan(sc)) {
            my_sc = sc;
            my_t  = token;
        }
    }

    __shared__ float   s_sc[2];
    __shared__ int64_t s_tk[2];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   osc = __shfl_down_sync(0xffffffffu, my_sc, off);
        const int64_t otk = __shfl_down_sync(0xffffffffu, my_t,  off);
        if (osc > my_sc || (osc == my_sc && otk < my_t)) { my_sc = osc; my_t = otk; }
    }
    if (lane == 0) { s_sc[wid] = my_sc; s_tk[wid] = my_t; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float   best = s_sc[0];
        int64_t bt   = s_tk[0];
        if (s_sc[1] > best || (s_sc[1] == best && s_tk[1] < bt)) { best = s_sc[1]; bt = s_tk[1]; }
        bw::st_dt(tsv.dtype, tscores, bw::rowoff(tsv, m, n_tiles) + tile * bw::laststride(tsv), best);
        bw::st_int(ttv.dtype, ttokens, bw::rowoff(ttv, m, n_tiles) + tile * bw::laststride(ttv), bt);
    }
}

/* Stage 2: reduce n_tiles per row m to out[m, l]. */
__global__ void bw_markov_reduce_kernel(const void* tscores, bw::TensorView tsv,
                                        const void* ttokens, bw::TensorView ttv,
                                        void* out, bw::TensorView ov,
                                        int64_t M, int64_t steps, int64_t n_tiles, int64_t l) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int64_t tsb = bw::rowoff(tsv, m, n_tiles), tss = bw::laststride(tsv);
    const int64_t ttb = bw::rowoff(ttv, m, n_tiles), tts = bw::laststride(ttv);

    float   best = -INFINITY;
    int64_t bt   = 0;
    bool    has  = false;
    for (int64_t t = threadIdx.x; t < n_tiles; t += 256) {
        const float   sc = bw::ld_dt(tsv.dtype, tscores, tsb + t * tss);
        const int64_t tk = bw::ld_int(ttv.dtype, ttokens, ttb + t * tts);
        if (isnan(sc)) continue;
        if (!has || sc > best || (sc == best && tk < bt)) { best = sc; bt = tk; has = true; }
    }

    __shared__ float   s_sc[8];
    __shared__ int64_t s_tk[8];
    __shared__ int     s_has[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   osc = __shfl_down_sync(0xffffffffu, best, off);
        const int64_t otk = __shfl_down_sync(0xffffffffu, bt,   off);
        const int     oh  = __shfl_down_sync(0xffffffffu, has ? 1 : 0, off);
        if (oh && (!has || osc > best || (osc == best && otk < bt))) { best = osc; bt = otk; has = true; }
    }
    if (lane == 0) { s_sc[wid] = best; s_tk[wid] = bt; s_has[wid] = has ? 1 : 0; }
    __syncthreads();
    if (wid == 0) {
        float   b = (lane < 8 && s_has[lane]) ? s_sc[lane] : -INFINITY;
        int64_t k = (lane < 8 && s_has[lane]) ? s_tk[lane] : 0;
        int     h = (lane < 8) ? s_has[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   osc = __shfl_down_sync(0xffffffffu, b, off);
            const int64_t otk = __shfl_down_sync(0xffffffffu, k, off);
            const int     oh  = __shfl_down_sync(0xffffffffu, h, off);
            if (oh && (!h || osc > b || (osc == b && otk < k))) { b = osc; k = otk; h = 1; }
        }
        if (lane == 0) {
            const int64_t ob = (ov.rank == 2 && ov.shape[1] >= steps)
                             ? (m * ov.stride[0])
                             : bw::rowoff(ov, m, steps);
            const int64_t os = (ov.rank == 2 && ov.shape[1] >= steps)
                             ? ov.stride[1]
                             : bw::laststride(ov);
            bw::st_int(ov.dtype, out, ob + l * os, h ? k : 0);
        }
    }
}

int bw_launch_markov_greedy(const RadArgs* a, RadStream s, uint32_t logits_dtype, const char* who) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* logits      = rad_arg_in(a, 0);
    const RadTensor* anchor      = rad_arg_in(a, 1);
    const RadTensor* pred        = rad_arg_in(a, 2);
    const RadTensor* succ        = rad_arg_in(a, 3);
    const RadTensor* tile_scores = rad_arg_in(a, 4);
    const RadTensor* tile_tokens = rad_arg_in(a, 5);
    const RadTensor* out         = rad_arg_in(a, 6);
    if (!logits || !anchor || !pred || !succ || !tile_scores || !tile_tokens || !out) return RAD_E_INVAL;
    if (logits->dtype != logits_dtype || pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 ||
        tile_scores->dtype != RAD_F32 || tile_tokens->dtype != RAD_I32 || out->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (anchor->dtype != RAD_I32) return RAD_E_SHAPE;

    const int64_t steps = rad_args_geti_or(a, "steps", 0);
    const int64_t R     = rad_args_geti_or(a, "rank", 0);
    const int64_t V     = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t astr  = rad_args_geti_or(a, "anchor_stride", 1);
    const int64_t M     = (steps > 0 && V > 0) ? (rad_tensor_numel(logits) / (steps * V)) : 0;
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || astr <= 0) return RAD_E_SHAPE;
    const int64_t n_tiles = (V + 63) / 64;
    if (rad_tensor_numel(logits) < M * steps * V || rad_tensor_numel(anchor) < (M - 1) * astr + 1 ||
        rad_tensor_numel(pred) < V * R || rad_tensor_numel(succ) < V * R ||
        rad_tensor_numel(tile_scores) < M * n_tiles || rad_tensor_numel(tile_tokens) < M * n_tiles ||
        rad_tensor_numel(out) < M * steps)
        return RAD_E_SHAPE;

    bw::drain_stale_error(who);
    cudaStream_t cs = bw::to_cuda_stream(s);
    const int is_f32 = (logits_dtype == RAD_F32) ? 1 : 0;
    for (int64_t l = 0; l < steps; ++l) {
        bw_markov_tile_kernel<<<static_cast<unsigned>(M * n_tiles), 64, 0, cs>>>(
            logits->data, bw::make_view(logits), anchor->data, bw::make_view(anchor),
            pred->data, bw::make_view(pred), succ->data, bw::make_view(succ),
            tile_scores->data, bw::make_view(tile_scores),
            tile_tokens->data, bw::make_view(tile_tokens),
            out->data, bw::make_view(out), M, steps, R, V, astr, n_tiles, l, is_f32);
        const int rc1 = bw::check_cuda(cudaGetLastError());
        if (rc1 != RAD_OK) return rc1;
        bw_markov_reduce_kernel<<<static_cast<unsigned>(M), 256, 0, cs>>>(
            tile_scores->data, bw::make_view(tile_scores),
            tile_tokens->data, bw::make_view(tile_tokens),
            out->data, bw::make_view(out), M, steps, n_tiles, l);
        const int rc2 = bw::check_cuda(cudaGetLastError());
        if (rc2 != RAD_OK) return rc2;
    }
    return RAD_OK;
}

}  /* namespace */

extern "C" int bw_rad_dflash_markov_greedy(const RadArgs* a, RadStream s) {
    return bw_launch_markov_greedy(a, s, RAD_BF16, "bw_dflash_markov_greedy");
}

extern "C" int bw_rad_dflash_markov_greedy_f32(const RadArgs* a, RadStream s) {
    return bw_launch_markov_greedy(a, s, RAD_F32, "bw_dflash_markov_greedy_f32");
}

/* ================================================================== dflash_tree
 * Best-first tree growth over DFlash2's candidate lattice (exact parity with libref/ref_quant.cpp):
 *   - 1 CTA of 128 threads per sequence m.
 *   - Static SMEM <= 45 KiB (supports nodes <= 64, top_k <= 64, nodes * top_k <= 4096, rank <= 512,
 *     steps <= 255): zero dynamic alloc, zero cudaFuncSetAttribute, 100% CUDA-Graph safe, 0 B spills.
 */
namespace {

static constexpr int kDfTreeThreads   = 128;
static constexpr int kDfTreeMaxNodes  = 64;
static constexpr int kDfTreeMaxFront  = 4096;
static constexpr int kDfTreeMaxRank   = 512;
static constexpr int kDfTreeMaxK      = 64;

struct DflashTreeCfg {
    int64_t M;
    int64_t steps;
    int64_t K;
    int64_t R;
    int64_t nv;
    int64_t astr;
    int64_t N;
    float   temp;
    int     has_hp;
    bw::TensorView cand_v;
    bw::TensorView un_v;
    bw::TensorView hp_v;
    bw::TensorView anc_v;
    bw::TensorView pred_v;
    bw::TensorView succ_v;
    bw::TensorView out_v;
    bw::TensorView par_v;
};
static_assert(sizeof(DflashTreeCfg) == 7 * sizeof(int64_t) + 2 * sizeof(int) + 8 * sizeof(bw::TensorView),
              "DflashTreeCfg must have no implicit padding");

__global__ __launch_bounds__(kDfTreeThreads) void bw_dflash_tree_kernel(
    const void* cand, const void* un, const void* hp, const void* anc,
    const void* pred, const void* succ, void* out, void* par, DflashTreeCfg cfg) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= cfg.M) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ float    f_lp[kDfTreeMaxFront];
    __shared__ int32_t  f_tok[kDfTreeMaxFront];
    __shared__ uint16_t f_par_l[kDfTreeMaxFront];
    __shared__ uint32_t f_taken[kDfTreeMaxFront / 32];
    __shared__ float    s_ax[kDfTreeMaxRank];
    __shared__ float    s_x[kDfTreeMaxK];
    __shared__ int32_t  s_ctok[kDfTreeMaxK];
    __shared__ float    sel_lp[kDfTreeMaxNodes + 1];
    __shared__ int32_t  sel_tok[kDfTreeMaxNodes + 1];
    __shared__ int16_t  sel_l[kDfTreeMaxNodes + 1];
    __shared__ int32_t  s_fcount;
    __shared__ int32_t  s_sel_cnt;
    __shared__ float    s_wbest_lp[4];
    __shared__ int32_t  s_wbest_id[4];
    __shared__ int32_t  s_best_f;

    for (int i = tid; i < kDfTreeMaxFront / 32; i += kDfTreeThreads) f_taken[i] = 0u;
    if (tid == 0) {
        s_fcount   = 0;
        s_sel_cnt  = 1;
        sel_l[0]   = -1;
        sel_tok[0] = static_cast<int32_t>(bw::ld_int(cfg.anc_v.dtype, anc, bw::offlin(cfg.anc_v, m * cfg.astr)));
        sel_lp[0]  = 0.0f;
    }
    __syncthreads();

    const int64_t cs  = bw::laststride(cfg.cand_v);
    const int64_t us  = bw::laststride(cfg.un_v);
    const int64_t hs  = cfg.has_hp ? bw::laststride(cfg.hp_v) : 1;
    const int64_t ps  = bw::laststride(cfg.pred_v);
    const int64_t sxs = bw::laststride(cfg.succ_v);
    const int64_t os  = bw::laststride(cfg.out_v);
    const int64_t pps = bw::laststride(cfg.par_v);

    auto expand_node = [&](int32_t n_idx) {
        const int32_t l = static_cast<int32_t>(sel_l[n_idx]) + 1;
        if (l >= cfg.steps) return;
        const int64_t r  = m * cfg.steps + l;
        const int64_t cb = bw::rowoff(cfg.cand_v, r, cfg.K);
        const int64_t ub = bw::rowoff(cfg.un_v, r, cfg.K);
        const int64_t hb = cfg.has_hp ? bw::rowoff(cfg.hp_v, r, cfg.R) : 0;
        const int64_t pid = static_cast<int64_t>(sel_tok[n_idx]);
        const bool pid_ok = (pid >= 0 && pid < cfg.nv);
        const int64_t pb = pid_ok ? bw::rowoff(cfg.pred_v, pid, cfg.R) : 0;

        for (int64_t i = tid; i < cfg.R; i += kDfTreeThreads) {
            const float pv = pid_ok ? bw::ld_dt(cfg.pred_v.dtype, pred, pb + i * ps) : 0.0f;
            const float hv = cfg.has_hp ? bw::ld_dt(cfg.hp_v.dtype, hp, hb + i * hs) : 1.0f;
            s_ax[i] = pv * hv;
        }
        __syncthreads();

        for (int64_t c = tid; c < cfg.K; c += kDfTreeThreads) {
            const int64_t tok = bw::ld_int(cfg.cand_v.dtype, cand, cb + c * cs);
            s_ctok[c] = static_cast<int32_t>(tok);
            if (tok >= 0 && tok < cfg.nv) {
                float sc = bw::ld_dt(cfg.un_v.dtype, un, ub + c * us);
                const int64_t sb = bw::rowoff(cfg.succ_v, tok, cfg.R);
                for (int64_t i = 0; i < cfg.R; ++i) {
                    sc += s_ax[i] * bw::ld_dt(cfg.succ_v.dtype, succ, sb + i * sxs);
                }
                s_x[c] = sc / cfg.temp;
            } else {
                s_x[c] = -INFINITY;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float mx = -INFINITY;
            for (int64_t c = 0; c < cfg.K; ++c) {
                if (s_x[c] > mx) mx = s_x[c];
            }
            if (mx > -INFINITY) {
                float sum = 0.0f;
                for (int64_t c = 0; c < cfg.K; ++c) {
                    if (s_x[c] > -INFINITY) sum += expf(s_x[c] - mx);
                }
                const float lse = mx + logf(sum);
                const float parent_lp = sel_lp[n_idx];
                int32_t fc = s_fcount;
                for (int64_t c = 0; c < cfg.K; ++c) {
                    if (!(s_x[c] > -INFINITY)) continue;
                    if (fc < kDfTreeMaxFront) {
                        f_lp[fc]    = parent_lp + (s_x[c] - lse);
                        f_tok[fc]   = s_ctok[c];
                        f_par_l[fc] = static_cast<uint16_t>((static_cast<uint32_t>(n_idx) & 0xFFu) |
                                                            ((static_cast<uint32_t>(l) & 0xFFu) << 8));
                        ++fc;
                    }
                }
                s_fcount = fc;
            }
        }
        __syncthreads();
    };

    expand_node(0);

    const int64_t out_row = bw::rowoff(cfg.out_v, m, cfg.N);
    const int64_t par_row = bw::rowoff(cfg.par_v, m, cfg.N);

    for (int64_t j = 1; j <= cfg.N; ++j) {
        const int32_t fc = s_fcount;
        float   my_lp = -INFINITY;
        int32_t my_id = -1;
        for (int32_t f = tid; f < fc; f += kDfTreeThreads) {
            if ((f_taken[f >> 5] >> (f & 31)) & 1u) continue;
            const float lp = f_lp[f];
            if (my_id < 0 || lp > my_lp || (lp == my_lp && f < my_id)) {
                my_lp = lp;
                my_id = f;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   olp = __shfl_down_sync(0xffffffffu, my_lp, off);
            const int32_t oid = __shfl_down_sync(0xffffffffu, my_id, off);
            if (oid >= 0 && (my_id < 0 || olp > my_lp || (olp == my_lp && oid < my_id))) {
                my_lp = olp;
                my_id = oid;
            }
        }
        if (lane == 0) { s_wbest_lp[wid] = my_lp; s_wbest_id[wid] = my_id; }
        __syncthreads();

        if (tid == 0) {
            float   blp = -INFINITY;
            int32_t bid = -1;
            for (int w = 0; w < 4; ++w) {
                const int32_t oid = s_wbest_id[w];
                const float   olp = s_wbest_lp[w];
                if (oid >= 0 && (bid < 0 || olp > blp || (olp == blp && oid < bid))) {
                    blp = olp;
                    bid = oid;
                }
            }
            s_best_f = bid;
            const int32_t sc = s_sel_cnt;
            int32_t tok_out = 0;
            int32_t par_out = sc - 1;
            if (bid < 0) {
                sel_l[sc]   = static_cast<int16_t>(cfg.steps);
                sel_tok[sc] = 0;
                sel_lp[sc]  = -INFINITY;
            } else {
                f_taken[bid >> 5] |= (1u << (bid & 31));
                const uint16_t pl = f_par_l[bid];
                par_out     = static_cast<int32_t>(pl & 0xFFu);
                sel_l[sc]   = static_cast<int16_t>(pl >> 8);
                sel_tok[sc] = f_tok[bid];
                sel_lp[sc]  = f_lp[bid];
                tok_out     = f_tok[bid];
            }
            s_sel_cnt = sc + 1;
            bw::st_int(cfg.out_v.dtype, out, out_row + (j - 1) * os, tok_out);
            bw::st_int(cfg.par_v.dtype, par, par_row + (j - 1) * pps, par_out);
        }
        __syncthreads();

        if (j < cfg.N && s_best_f >= 0) {
            expand_node(static_cast<int32_t>(j));
        }
    }
}

/* ================================================================== DFly2-KV drafter ops
 * Clean-room Blackwell sm_120 implementations of dfly2_init_block, dfly2_intra_merge, and
 * dfly2_block_gated_attn matching libref/ref_attn.cpp:1989-2242 verbatim (0 B spills, CUDA-Graph safe).
 */
struct Dfly2HeadStrides {
    int64_t rs, hs, ds;
};

/* Exact parity with libref/ref_attn.cpp::head_strides (using bw::row_stride, NOT rank-3 shortcut,
 * so 3D [S, block, hd] / [slot+1, S, hd] with n_head_kv == 1 AND flattened 3D [S, block, nh*hd]
 * never alias hs to a row/block stride!). */
static inline Dfly2HeadStrides bw_dfly2_head_strides(const RadTensor* t, int64_t nh, int64_t hd) {
    if (!t || t->rank == 0) return { nh * hd, hd, 1 };
    const int64_t ds = t->stride[t->rank - 1];
    const bool split_heads = (t->rank >= 3 && t->shape[t->rank - 1] == hd && t->shape[t->rank - 2] == nh);
    const int64_t hs = split_heads ? t->stride[t->rank - 2] : (hd * ds);
    return { bw::row_stride(t, nh * hd), hs, ds };
}

/* Verify that leading dimensions above a flattened 2D row view (stride rs) are dense-compatible. */
static inline bool bw_dfly2_leading_strides_ok(const RadTensor* t, int64_t cols, int64_t rs) {
    if (!t || t->rank <= 2) return true;
    int64_t span = 1;
    int first_outer = static_cast<int>(t->rank) - 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span >= cols) { first_outer = i - 1; break; }
    }
    if (first_outer < 0) return true;
    int64_t row_span = t->shape[first_outer];
    for (int i = first_outer - 1; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != row_span * rs) return false;
        row_span *= t->shape[i];
    }
    return true;
}

static inline bool bw_dfly2_head_layout_ok(const RadTensor* t, int64_t nh, int64_t hd, int64_t rs) {
    if (!t) return false;
    if (t->rank >= 3) {
        const int64_t last = t->shape[t->rank - 1];
        const bool is_split_heads = (last == hd && t->shape[t->rank - 2] == nh);
        const bool is_flat_heads  = (last == nh * hd);
        const bool is_mqa_3d      = (nh == 1 && last == hd);
        if (!is_split_heads && !is_flat_heads && !is_mqa_3d) return false;
    }
    return bw_dfly2_leading_strides_ok(t, nh * hd, rs);
}

struct Dfly2InitCfg {
    bw::TensorView av;
    bw::TensorView dv;
    bw::TensorView gv;
    bw::TensorView mv;
    bw::TensorView ov;
    int64_t S;
    int64_t block;
    int64_t n;
    int     has_mtp;
    int     pad0;
};
static_assert(sizeof(Dfly2InitCfg) == 5 * sizeof(bw::TensorView) + 3 * sizeof(int64_t) + 2 * sizeof(int),
              "Dfly2InitCfg must have no implicit padding");

__global__ void bw_dfly2_init_block_kernel(
    const void* anchor_emb, const void* mtp_delta,
    const void* mtp_gate, const void* mask_emb,
    void* out, Dfly2InitCfg cfg) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = cfg.S * cfg.block * cfg.n;
    if (idx >= total) return;

    const int64_t d    = idx % cfg.n;
    const int64_t rem  = idx / cfg.n;
    const int64_t slot = rem % cfg.block;
    const int64_t s    = rem / cfg.block;

    const int64_t ob   = bw::rowoff(cfg.ov, s * cfg.block + slot, cfg.n);
    const int64_t o_ds = bw::laststride(cfg.ov);

    if (slot == 0) {
        const int64_t ab = bw::rowoff(cfg.av, s, cfg.n);
        float v = bw::ld_dt(cfg.av.dtype, anchor_emb, ab + d * bw::laststride(cfg.av));
        if (cfg.has_mtp) {
            const int64_t db = bw::rowoff(cfg.dv, s, cfg.n);
            const float g  = bw::ld_dt(cfg.gv.dtype, mtp_gate, bw::offlin(cfg.gv, d));
            const float md = bw::ld_dt(cfg.dv.dtype, mtp_delta, db + d * bw::laststride(cfg.dv));
            v += bw::round_dt(cfg.ov.dtype, md * g);
        }
        bw::st_dt(cfg.ov.dtype, out, ob + d * o_ds, v);
    } else {
        const float mv_val = bw::ld_dt(cfg.mv.dtype, mask_emb, bw::offlin(cfg.mv, d));
        bw::st_dt(cfg.ov.dtype, out, ob + d * o_ds, mv_val);
    }
}

struct Dfly2IntraMergeCfg {
    int64_t rows;
    int64_t block;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t gqa;
    int64_t head_dim;
    int     causal;
    int     has_gate;
    float   scale;
    uint32_t q_dt;
    uint32_t k_dt;
    uint32_t v_dt;
    uint32_t co_dt;
    uint32_t g_dt;
    uint32_t o_dt;
    int     pad_dt;
    Dfly2HeadStrides qs, ks, vs, cos, gs, os;
    int64_t lse_rs, lse_cs;
};
static_assert(sizeof(Dfly2IntraMergeCfg) == 26 * sizeof(int64_t) + 10 * sizeof(int),
              "Dfly2IntraMergeCfg must have no implicit padding");

__global__ __launch_bounds__(256) void bw_dfly2_intra_merge_kernel(
    const void* q, const void* k_d, const void* v_d,
    const void* ctx_out, const float* ctx_lse, const void* gate,
    void* out, Dfly2IntraMergeCfg cfg) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int warp_loc = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    if (wid >= cfg.rows * cfg.n_head) return;

    __shared__ float s_wd[8][64];
    float* wd = s_wd[warp_loc];

    const int64_t h    = wid % cfg.n_head;
    const int64_t r    = wid / cfg.n_head;
    const int64_t s    = r / cfg.block;
    const int64_t slot = r % cfg.block;
    const int64_t kh   = h / cfg.gqa;
    const int64_t jlim = cfg.causal ? (slot + 1) : cfg.block;
    const int64_t r0   = s * cfg.block;

    const int64_t qb  = r * cfg.qs.rs + h * cfg.qs.hs;
    const int64_t ob  = r * cfg.os.rs + h * cfg.os.hs;

    const float lse_c = ctx_lse[r * cfg.lse_rs + h * cfg.lse_cs];
    if (isnan(lse_c) || lse_c == INFINITY) {
        for (int64_t d = lane; d < cfg.head_dim; d += 32) {
            bw::st_dt(cfg.o_dt, out, ob + d * cfg.os.ds, NAN);
        }
        return;
    }

    float md = -INFINITY;
    for (int64_t j = 0; j < jlim; ++j) {
        const int64_t kb = (r0 + j) * cfg.ks.rs + kh * cfg.ks.hs;
        float dot = 0.0f;
        for (int64_t d = lane; d < cfg.head_dim; d += 32) {
            dot = fmaf(bw::ld_dt(cfg.q_dt, q, qb + d * cfg.qs.ds),
                       bw::ld_dt(cfg.k_dt, k_d, kb + d * cfg.ks.ds), dot);
        }
        const float sc = bw::warp_sum_f32(dot) * cfg.scale;
        if (lane == 0) wd[j] = sc;
        if (sc > md) md = sc;
    }
    __syncwarp();

    const bool has_ctx = (lse_c != -INFINITY);
    const float mx = has_ctx ? fmaxf(lse_c, md) : md;
    if (!isfinite(mx)) {
        for (int64_t d = lane; d < cfg.head_dim; d += 32) {
            bw::st_dt(cfg.o_dt, out, ob + d * cfg.os.ds, 0.0f);
        }
        return;
    }

    const float w_ctx = has_ctx ? expf(lse_c - mx) : 0.0f;
    float denom = w_ctx;
    if (lane == 0) {
        for (int64_t j = 0; j < jlim; ++j) {
            const float wj = expf(wd[j] - mx);
            wd[j] = wj;
            denom += wj;
        }
    }
    denom = __shfl_sync(0xffffffffu, denom, 0);
    __syncwarp();
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const int64_t cob = r * cfg.cos.rs + h * cfg.cos.hs;
    const int64_t gb  = cfg.has_gate ? (r * cfg.gs.rs + h * cfg.gs.hs) : 0;

    for (int64_t d = lane; d < cfg.head_dim; d += 32) {
        float acc = has_ctx ? (w_ctx * bw::ld_dt(cfg.co_dt, ctx_out, cob + d * cfg.cos.ds)) : 0.0f;
        for (int64_t j = 0; j < jlim; ++j) {
            const int64_t vb = (r0 + j) * cfg.vs.rs + kh * cfg.vs.hs;
            acc = fmaf(wd[j], bw::ld_dt(cfg.v_dt, v_d, vb + d * cfg.vs.ds), acc);
        }
        float val = acc * inv;
        if (cfg.has_gate) {
            const float gv  = bw::ld_dt(cfg.g_dt, gate, gb + d * cfg.gs.ds);
            const float sig = bw::round_dt(cfg.o_dt, 1.0f / (1.0f + expf(-gv)));
            val = bw::round_dt(cfg.o_dt, val) * sig;
        }
        bw::st_dt(cfg.o_dt, out, ob + d * cfg.os.ds, val);
    }
}

struct Dfly2BlockGatedCfg {
    int64_t S;
    int64_t slot;
    int64_t max_slots;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t gqa;
    int64_t head_dim;
    float   scale;
    uint32_t q_dt;
    uint32_t k_dt;
    uint32_t v_dt;
    uint32_t co_dt;
    uint32_t gi_dt;
    uint32_t rb_dt;
    uint32_t sk_dt;
    uint32_t gb_dt;
    uint32_t o_dt;
    Dfly2HeadStrides qs, ks, vs, cos, os;
    int64_t gi_rs, gi_cs;
    int64_t rb_rs, rb_cs;
    int64_t gb_rs, gb_cs;
    bw::TensorView sk_v;
};
static_assert(sizeof(Dfly2BlockGatedCfg) == 28 * sizeof(int64_t) + 10 * sizeof(int) + sizeof(bw::TensorView),
              "Dfly2BlockGatedCfg must have no implicit padding");

__global__ __launch_bounds__(256) void bw_dfly2_block_gated_attn_kernel(
    const void* q, const void* k_blk, const void* v_blk,
    const void* ctx_out, const void* gate_in,
    const void* rel_bias, const void* sink, const void* gate_bias,
    void* out, Dfly2BlockGatedCfg cfg) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int warp_loc = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    if (wid >= cfg.S * cfg.n_head) return;

    __shared__ float s_w[8][64];
    float* w = s_w[warp_loc];

    const int64_t h  = wid % cfg.n_head;
    const int64_t s  = wid / cfg.n_head;
    const int64_t kh = h / cfg.gqa;
    const int64_t qb = s * cfg.qs.rs + h * cfg.qs.hs;

    const float sk = bw::ld_dt(cfg.sk_dt, sink, bw::offlin(cfg.sk_v, h));
    float mx = sk;
    for (int64_t j = 0; j <= cfg.slot; ++j) {
        const int64_t kb = (j * cfg.S + s) * cfg.ks.rs + kh * cfg.ks.hs;
        float dot = 0.0f;
        for (int64_t d = lane; d < cfg.head_dim; d += 32) {
            dot = fmaf(bw::ld_dt(cfg.q_dt, q, qb + d * cfg.qs.ds),
                       bw::ld_dt(cfg.k_dt, k_blk, kb + d * cfg.ks.ds), dot);
        }
        const float rb = bw::ld_dt(cfg.rb_dt, rel_bias, h * cfg.rb_rs + (cfg.slot - j) * cfg.rb_cs);
        const float lg = bw::warp_sum_f32(dot) * cfg.scale + rb;
        if (lane == 0) w[j] = lg;
        if (lg > mx) mx = lg;
    }
    __syncwarp();

    float sum_exp = expf(sk - mx);
    if (lane == 0) {
        for (int64_t j = 0; j <= cfg.slot; ++j) {
            const float wj = expf(w[j] - mx);
            w[j] = wj;
            sum_exp += wj;
        }
    }
    sum_exp = __shfl_sync(0xffffffffu, sum_exp, 0);
    __syncwarp();

    const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    const float gate_v = tanhf(bw::ld_dt(cfg.gi_dt, gate_in, s * cfg.gi_rs + h * cfg.gi_cs) +
                               bw::ld_dt(cfg.gb_dt, gate_bias, h * cfg.gb_rs + cfg.slot * cfg.gb_cs));

    const int64_t cob = s * cfg.cos.rs + h * cfg.cos.hs;
    const int64_t ob  = s * cfg.os.rs + h * cfg.os.hs;
    for (int64_t d = lane; d < cfg.head_dim; d += 32) {
        float acc = 0.0f;
        for (int64_t j = 0; j <= cfg.slot; ++j) {
            const int64_t vb = (j * cfg.S + s) * cfg.vs.rs + kh * cfg.vs.hs;
            acc = fmaf(w[j], bw::ld_dt(cfg.v_dt, v_blk, vb + d * cfg.vs.ds), acc);
        }
        const float term = bw::round_dt(cfg.o_dt, (acc * inv) * gate_v);
        const float base_v = bw::ld_dt(cfg.co_dt, ctx_out, cob + d * cfg.cos.ds);
        bw::st_dt(cfg.o_dt, out, ob + d * cfg.os.ds, base_v + term);
    }
}

}  /* namespace */

extern "C" int bw_rad_dflash_tree(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* cand = rad_arg_in(a, 0);
    const RadTensor* un   = rad_arg_in(a, 1);
    const RadTensor* hp   = rad_arg_in(a, 2);  /* optional */
    const RadTensor* anc  = rad_arg_in(a, 3);
    const RadTensor* pred = rad_arg_in(a, 4);
    const RadTensor* succ = rad_arg_in(a, 5);
    const RadTensor* out  = rad_arg_in(a, 6);
    const RadTensor* par  = rad_arg_in(a, 7);
    if (!cand || !un || !anc || !pred || !succ || !out || !par) return RAD_E_INVAL;
    if (!bw::is_int_dt(cand->dtype) || !bw::is_float_dt(un->dtype) ||
        (hp && !bw::is_float_dt(hp->dtype)) || !bw::is_int_dt(anc->dtype) ||
        !bw::is_float_dt(pred->dtype) || !bw::is_float_dt(succ->dtype) ||
        !bw::is_int_dt(out->dtype) || !bw::is_int_dt(par->dtype))
        return RAD_E_DTYPE;

    DflashTreeCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.steps = rad_args_geti_or(a, "steps", 0);
    cfg.K     = rad_args_geti_or(a, "top_k", 0);
    if (cfg.steps <= 0 || cfg.K <= 0 || cfg.steps > INT64_MAX / cfg.K) return RAD_E_SHAPE;
    const int64_t sk = cfg.steps * cfg.K;
    const int64_t cand_nel = rad_tensor_numel(cand);
    if (cand_nel <= 0 || (cand_nel % sk) != 0) return RAD_E_SHAPE;
    cfg.M = bw::band_rows(cand_nel / sk, rad_args_geti_or(a, "M", 0));
    cfg.R     = rad_args_geti_or(a, "rank", pred->rank >= 2 ? pred->shape[pred->rank - 1] : 0);
    cfg.nv    = rad_args_geti_or(a, "n_vocab", pred->rank >= 2 ? pred->shape[pred->rank - 2] : 0);
    cfg.astr  = rad_args_geti_or(a, "anchor_stride", 1);
    cfg.N     = rad_args_geti_or(a, "nodes", cfg.steps);
    cfg.temp  = static_cast<float>(rad_args_getf_or(a, "temp", 1.0));
    if (cfg.M <= 0 || !bw::grid_fits_1d(cfg.M) || cfg.R <= 0 || cfg.nv <= 0 ||
        cfg.astr <= 0 || cfg.N <= 0 || !(cfg.temp > 0.0f) || !std::isfinite(cfg.temp))
        return RAD_E_SHAPE;
    if (cfg.N > kDfTreeMaxNodes || cfg.K > kDfTreeMaxK || cfg.R > kDfTreeMaxRank ||
        cfg.steps > 255 || cfg.N * cfg.K > kDfTreeMaxFront)
        return RAD_E_UNSUPPORTED;
    if (cfg.M > INT64_MAX / sk || cfg.nv > INT64_MAX / cfg.R ||
        (cfg.M - 1) > (INT64_MAX - 1) / cfg.astr || cfg.M > INT64_MAX / cfg.N ||
        cfg.M > INT64_MAX / (cfg.steps * cfg.R))
        return RAD_E_SHAPE;
    if (rad_tensor_numel(un) < cfg.M * sk ||
        rad_tensor_numel(anc) < (cfg.M - 1) * cfg.astr + 1 ||
        rad_tensor_numel(out) < cfg.M * cfg.N ||
        rad_tensor_numel(par) < cfg.M * cfg.N ||
        rad_tensor_numel(pred) < cfg.nv * cfg.R ||
        rad_tensor_numel(succ) < cfg.nv * cfg.R ||
        (hp && rad_tensor_numel(hp) < cfg.M * cfg.steps * cfg.R))
        return RAD_E_SHAPE;

    cfg.has_hp = hp ? 1 : 0;
    cfg.cand_v = bw::make_view(cand);
    cfg.un_v   = bw::make_view(un);
    cfg.hp_v   = bw::make_view(hp);
    cfg.anc_v  = bw::make_view(anc);
    cfg.pred_v = bw::make_view(pred);
    cfg.succ_v = bw::make_view(succ);
    cfg.out_v  = bw::make_view(out);
    cfg.par_v  = bw::make_view(par);

    bw::drain_stale_error("bw_dflash_tree");
    bw_dflash_tree_kernel<<<static_cast<unsigned>(cfg.M), kDfTreeThreads, 0, bw::to_cuda_stream(s)>>>(
        cand->data, un->data, hp ? hp->data : nullptr, anc->data,
        pred->data, succ->data, out->data, par->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_dfly2_init_block(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* anchor_emb = rad_arg_in(a, 0);
    const RadTensor* mtp_delta  = rad_arg_in(a, 1);  /* optional */
    const RadTensor* mtp_gate   = rad_arg_in(a, 2);  /* optional */
    const RadTensor* mask_emb   = rad_arg_in(a, 3);
    const RadTensor* out        = rad_arg_in(a, 4);
    if (!anchor_emb || !mask_emb || !out) return RAD_E_INVAL;
    if ((mtp_delta != nullptr) != (mtp_gate != nullptr)) return RAD_E_INVAL;
    if (!bw::is_float_dt(anchor_emb->dtype) || !bw::is_float_dt(mask_emb->dtype) || !bw::is_float_dt(out->dtype))
        return RAD_E_DTYPE;
    if (mtp_delta && (!bw::is_float_dt(mtp_delta->dtype) || !bw::is_float_dt(mtp_gate->dtype)))
        return RAD_E_DTYPE;

    const int64_t block = rad_args_geti_or(a, "block", 0);
    const int64_t n     = rad_args_geti_or(a, "n", 0);
    if (block < 1 || block > 64 || n <= 0) return RAD_E_SHAPE;
    const int64_t S = rad_tensor_numel(anchor_emb) / n;
    if (S <= 0 || rad_tensor_numel(anchor_emb) != S * n) return RAD_E_SHAPE;
    if (S > INT64_MAX / block || S * block > INT64_MAX / n) return RAD_E_SHAPE;
    const int64_t total = S * block * n;
    const int64_t grid_i64 = (total + 255) / 256;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    if (rad_tensor_numel(mask_emb) != n) return RAD_E_SHAPE;
    if (rad_tensor_numel(out) < total) return RAD_E_SHAPE;
    if (mtp_delta && (rad_tensor_numel(mtp_delta) < S * n || rad_tensor_numel(mtp_gate) != n))
        return RAD_E_SHAPE;

    Dfly2InitCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.av      = bw::make_view(anchor_emb);
    cfg.dv      = bw::make_view(mtp_delta);
    cfg.gv      = bw::make_view(mtp_gate);
    cfg.mv      = bw::make_view(mask_emb);
    cfg.ov      = bw::make_view(out);
    cfg.S       = S;
    cfg.block   = block;
    cfg.n       = n;
    cfg.has_mtp = mtp_delta ? 1 : 0;

    bw::drain_stale_error("bw_dfly2_init_block");
    bw_dfly2_init_block_kernel<<<static_cast<unsigned>(grid_i64), 256, 0, bw::to_cuda_stream(s)>>>(
        anchor_emb->data, mtp_delta ? mtp_delta->data : nullptr,
        mtp_gate ? mtp_gate->data : nullptr, mask_emb->data, out->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_dfly2_intra_merge(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* q       = rad_arg_in(a, 0);
    const RadTensor* k_d     = rad_arg_in(a, 1);
    const RadTensor* v_d     = rad_arg_in(a, 2);
    const RadTensor* ctx_out = rad_arg_in(a, 3);
    const RadTensor* ctx_lse = rad_arg_in(a, 4);
    const RadTensor* gate    = rad_arg_in(a, 5);  /* optional */
    const RadTensor* out     = rad_arg_in(a, 6);
    if (!q || !k_d || !v_d || !ctx_out || !ctx_lse || !out) return RAD_E_INVAL;
    if (ctx_lse->dtype != RAD_F32) return RAD_E_DTYPE;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(k_d->dtype) || !bw::is_float_dt(v_d->dtype) ||
        !bw::is_float_dt(ctx_out->dtype) || !bw::is_float_dt(out->dtype) ||
        (gate && !bw::is_float_dt(gate->dtype)))
        return RAD_E_DTYPE;

    Dfly2IntraMergeCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.block     = rad_args_geti_or(a, "block", 0);
    cfg.n_head    = rad_args_geti_or(a, "n_head", 0);
    cfg.n_head_kv = rad_args_geti_or(a, "n_head_kv", 0);
    cfg.head_dim  = rad_args_geti_or(a, "head_dim", 0);
    cfg.causal    = static_cast<int>(rad_args_geti_or(a, "causal", 0));
    if (cfg.block < 1 || cfg.block > 64 || cfg.n_head <= 0 || cfg.n_head_kv <= 0 ||
        (cfg.n_head % cfg.n_head_kv) != 0 || cfg.head_dim <= 0 || cfg.head_dim > 2048 ||
        cfg.n_head > INT64_MAX / cfg.head_dim)
        return RAD_E_SHAPE;
    const int64_t q_row_w  = cfg.n_head * cfg.head_dim;
    const int64_t kv_row_w = cfg.n_head_kv * cfg.head_dim;
    cfg.gqa  = cfg.n_head / cfg.n_head_kv;
    cfg.rows = rad_tensor_numel(q) / q_row_w;
    if (cfg.rows <= 0 || (cfg.rows % cfg.block) != 0 ||
        cfg.rows > INT64_MAX / q_row_w || cfg.rows > INT64_MAX / kv_row_w)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(k_d) < cfg.rows * kv_row_w ||
        rad_tensor_numel(v_d) < cfg.rows * kv_row_w ||
        rad_tensor_numel(ctx_out) < cfg.rows * q_row_w ||
        rad_tensor_numel(ctx_lse) < cfg.rows * cfg.n_head ||
        rad_tensor_numel(out) < cfg.rows * q_row_w ||
        (gate && rad_tensor_numel(gate) < cfg.rows * q_row_w))
        return RAD_E_SHAPE;

    cfg.scale    = static_cast<float>(rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(cfg.head_dim))));
    if (!std::isfinite(cfg.scale)) return RAD_E_INVAL;
    cfg.has_gate = gate ? 1 : 0;
    cfg.q_dt     = q->dtype;
    cfg.k_dt     = k_d->dtype;
    cfg.v_dt     = v_d->dtype;
    cfg.co_dt    = ctx_out->dtype;
    cfg.g_dt     = gate ? gate->dtype : static_cast<uint32_t>(RAD_BF16);
    cfg.o_dt     = out->dtype;
    cfg.qs       = bw_dfly2_head_strides(q, cfg.n_head, cfg.head_dim);
    cfg.ks       = bw_dfly2_head_strides(k_d, cfg.n_head_kv, cfg.head_dim);
    cfg.vs       = bw_dfly2_head_strides(v_d, cfg.n_head_kv, cfg.head_dim);
    cfg.cos      = bw_dfly2_head_strides(ctx_out, cfg.n_head, cfg.head_dim);
    cfg.gs       = gate ? bw_dfly2_head_strides(gate, cfg.n_head, cfg.head_dim) : Dfly2HeadStrides{ 0, 0, 1 };
    cfg.os       = bw_dfly2_head_strides(out, cfg.n_head, cfg.head_dim);
    cfg.lse_rs   = bw::row_stride(ctx_lse, cfg.n_head);
    cfg.lse_cs   = (ctx_lse->rank >= 1) ? ctx_lse->stride[ctx_lse->rank - 1] : 1;
    if (!bw_dfly2_head_layout_ok(q, cfg.n_head, cfg.head_dim, cfg.qs.rs) ||
        !bw_dfly2_head_layout_ok(k_d, cfg.n_head_kv, cfg.head_dim, cfg.ks.rs) ||
        !bw_dfly2_head_layout_ok(v_d, cfg.n_head_kv, cfg.head_dim, cfg.vs.rs) ||
        !bw_dfly2_head_layout_ok(ctx_out, cfg.n_head, cfg.head_dim, cfg.cos.rs) ||
        !bw_dfly2_head_layout_ok(out, cfg.n_head, cfg.head_dim, cfg.os.rs) ||
        !bw_dfly2_leading_strides_ok(ctx_lse, cfg.n_head, cfg.lse_rs) ||
        (gate && !bw_dfly2_head_layout_ok(gate, cfg.n_head, cfg.head_dim, cfg.gs.rs)))
        return RAD_E_STRIDE;

    bw::drain_stale_error("bw_dfly2_intra_merge");
    if (cfg.rows > INT64_MAX / cfg.n_head) return RAD_E_SHAPE;
    const int64_t n_warps  = cfg.rows * cfg.n_head;
    const int64_t grid_i64 = (n_warps + 7) / 8;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    bw_dfly2_intra_merge_kernel<<<static_cast<unsigned>(grid_i64), 256, 0, bw::to_cuda_stream(s)>>>(
        q->data, k_d->data, v_d->data, ctx_out->data,
        static_cast<const float*>(ctx_lse->data), gate ? gate->data : nullptr,
        out->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_dfly2_block_gated_attn(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* q         = rad_arg_in(a, 0);
    const RadTensor* k_blk     = rad_arg_in(a, 1);
    const RadTensor* v_blk     = rad_arg_in(a, 2);
    const RadTensor* ctx_out   = rad_arg_in(a, 3);
    const RadTensor* gate_in   = rad_arg_in(a, 4);
    const RadTensor* rel_bias  = rad_arg_in(a, 5);
    const RadTensor* sink      = rad_arg_in(a, 6);
    const RadTensor* gate_bias = rad_arg_in(a, 7);
    const RadTensor* out       = rad_arg_in(a, 8);
    if (!q || !k_blk || !v_blk || !ctx_out || !gate_in || !rel_bias || !sink || !gate_bias || !out)
        return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(k_blk->dtype) || !bw::is_float_dt(v_blk->dtype) ||
        !bw::is_float_dt(ctx_out->dtype) || !bw::is_float_dt(gate_in->dtype) ||
        !bw::is_float_dt(rel_bias->dtype) || !bw::is_float_dt(sink->dtype) ||
        !bw::is_float_dt(gate_bias->dtype) || !bw::is_float_dt(out->dtype))
        return RAD_E_DTYPE;

    Dfly2BlockGatedCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.slot      = rad_args_geti_or(a, "slot", -1);
    cfg.max_slots = rad_args_geti_or(a, "max_slots", 0);
    cfg.n_head    = rad_args_geti_or(a, "n_head", 0);
    cfg.n_head_kv = rad_args_geti_or(a, "n_head_kv", 0);
    cfg.head_dim  = rad_args_geti_or(a, "head_dim", 0);
    if (cfg.max_slots < 1 || cfg.max_slots > 64 || cfg.slot < 0 || cfg.slot >= cfg.max_slots ||
        cfg.n_head <= 0 || cfg.n_head_kv <= 0 || (cfg.n_head % cfg.n_head_kv) != 0 ||
        cfg.head_dim <= 0 || cfg.head_dim > 2048 ||
        cfg.n_head > INT64_MAX / cfg.head_dim || cfg.n_head > INT64_MAX / cfg.max_slots)
        return RAD_E_SHAPE;
    const int64_t q_row_w  = cfg.n_head * cfg.head_dim;
    const int64_t kv_row_w = cfg.n_head_kv * cfg.head_dim;
    cfg.gqa = cfg.n_head / cfg.n_head_kv;
    cfg.S   = rad_tensor_numel(q) / q_row_w;
    if (cfg.S <= 0 || cfg.S > INT64_MAX / q_row_w ||
        rad_tensor_numel(q) != cfg.S * q_row_w ||
        cfg.S > INT64_MAX / (cfg.slot + 1))
        return RAD_E_SHAPE;
    const int64_t kv_rows = (cfg.slot + 1) * cfg.S;
    if (kv_rows > INT64_MAX / kv_row_w) return RAD_E_SHAPE;
    if (rad_tensor_numel(k_blk) < kv_rows * kv_row_w ||
        rad_tensor_numel(v_blk) < kv_rows * kv_row_w ||
        rad_tensor_numel(ctx_out) < cfg.S * q_row_w ||
        rad_tensor_numel(gate_in) < cfg.S * cfg.n_head ||
        rad_tensor_numel(rel_bias) < cfg.n_head * cfg.max_slots ||
        rad_tensor_numel(sink) < cfg.n_head ||
        rad_tensor_numel(gate_bias) < cfg.n_head * cfg.max_slots ||
        rad_tensor_numel(out) < cfg.S * q_row_w)
        return RAD_E_SHAPE;

    cfg.scale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(cfg.head_dim))));
    if (!std::isfinite(cfg.scale)) return RAD_E_INVAL;
    cfg.q_dt  = q->dtype;
    cfg.k_dt  = k_blk->dtype;
    cfg.v_dt  = v_blk->dtype;
    cfg.co_dt = ctx_out->dtype;
    cfg.gi_dt = gate_in->dtype;
    cfg.rb_dt = rel_bias->dtype;
    cfg.sk_dt = sink->dtype;
    cfg.gb_dt = gate_bias->dtype;
    cfg.o_dt  = out->dtype;
    cfg.qs    = bw_dfly2_head_strides(q, cfg.n_head, cfg.head_dim);
    cfg.ks    = bw_dfly2_head_strides(k_blk, cfg.n_head_kv, cfg.head_dim);
    cfg.vs    = bw_dfly2_head_strides(v_blk, cfg.n_head_kv, cfg.head_dim);
    cfg.cos   = bw_dfly2_head_strides(ctx_out, cfg.n_head, cfg.head_dim);
    cfg.os    = bw_dfly2_head_strides(out, cfg.n_head, cfg.head_dim);
    if (rel_bias->rank > 2 || gate_bias->rank > 2) return RAD_E_SHAPE;
    cfg.gi_rs = bw::row_stride(gate_in, cfg.n_head);
    cfg.gi_cs = (gate_in->rank >= 1) ? gate_in->stride[gate_in->rank - 1] : 1;
    cfg.rb_rs = (rel_bias->rank == 2) ? rel_bias->stride[0] : cfg.max_slots;
    cfg.rb_cs = (rel_bias->rank >= 1) ? rel_bias->stride[rel_bias->rank - 1] : 1;
    cfg.gb_rs = (gate_bias->rank == 2) ? gate_bias->stride[0] : cfg.max_slots;
    cfg.gb_cs = (gate_bias->rank >= 1) ? gate_bias->stride[gate_bias->rank - 1] : 1;
    cfg.sk_v  = bw::make_view(sink);
    if (!bw_dfly2_head_layout_ok(q, cfg.n_head, cfg.head_dim, cfg.qs.rs) ||
        !bw_dfly2_head_layout_ok(k_blk, cfg.n_head_kv, cfg.head_dim, cfg.ks.rs) ||
        !bw_dfly2_head_layout_ok(v_blk, cfg.n_head_kv, cfg.head_dim, cfg.vs.rs) ||
        !bw_dfly2_head_layout_ok(ctx_out, cfg.n_head, cfg.head_dim, cfg.cos.rs) ||
        !bw_dfly2_head_layout_ok(out, cfg.n_head, cfg.head_dim, cfg.os.rs) ||
        !bw_dfly2_leading_strides_ok(gate_in, cfg.n_head, cfg.gi_rs))
        return RAD_E_STRIDE;

    bw::drain_stale_error("bw_dfly2_block_gated_attn");
    if (cfg.S > INT64_MAX / cfg.n_head) return RAD_E_SHAPE;
    const int64_t n_warps  = cfg.S * cfg.n_head;
    const int64_t grid_i64 = (n_warps + 7) / 8;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    bw_dfly2_block_gated_attn_kernel<<<static_cast<unsigned>(grid_i64), 256, 0, bw::to_cuda_stream(s)>>>(
        q->data, k_blk->data, v_blk->data, ctx_out->data, gate_in->data,
        rel_bias->data, sink->data, gate_bias->data, out->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}
