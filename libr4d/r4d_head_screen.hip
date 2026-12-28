/* r4d_head_screen.hip -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * RDNA4 (gfx1201, wave32) HIP kernels for Track A1:
 *   - head_screen_pack_3bit_g128   (BF16 & INT8 lm_row -> 3-bit Lloyd-Max g=128 bit-planar rows)
 *   - head_screen_top256_3bit_g128 (high-bandwidth 32-lane coalesced 3-bit screen via v_perm_b32 +
 *                                   v_dot4_i32_iu8 + LDS-cached sub-block-transposed int8 x +
 *                                   zero-barrier burst-threshold Top-256 compaction, BM=1/4/8)
 *   - logits_gemm_indexed          (vectorized -inf fill + exact BF16 / INT8 lm_row rescoring of
 *                                   cand_idx + optional global extra_idx shifted by vocab_off)
 */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_launch.h"
#include "r4d_lm_row.h"
#include "r4d_plugin.h"
#include "rad_plugin.h"

#ifdef RAD_OMNI_ONLY
#include "omni_head_screen.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_head_screen.hip is written for wave32 (RDNA): build without -mwavefrontsize64"
#endif

namespace r4d_hs {

constexpr int     kTopKMax = 256;
constexpr int     kSortN   = 512;
constexpr int     kBlocks  = 128;  /* 2 blocks/CU across 64-CU R9700 */
constexpr int32_t kPadIdx  = rad_hs::kPadIdx;

/* 8-level Lloyd-Max centroids quantized to int8 (scale = 2.259514 / 127.0, max abs err 0.002):
 *   code 0..3: -127 (0x81), -78 (0xB2), -43 (0xD5), -14 (0xF2) -> kCentLo = 0xF2D5B281u
 *   code 4..7:  +14 (0x0E), +43 (0x2B), +77 (0x4D), +126 (0x7E) -> kCentHi = 0x7E4D2B0Eu */
constexpr uint32_t kCentLo    = 0xF2D5B281u;
constexpr uint32_t kCentHi    = 0x7E4D2B0Eu;
constexpr float    kCentScale = 2.259514f / 127.0f;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

/* Decode 4 consecutive 3-bit Lloyd-Max codes (bottom 4 bits of b0, b1, b2) into 4 packed
 * signed int8 centroids in 1x v_perm_b32 (zero carries in bit-spread multiplies). */
__device__ __forceinline__ int decode4_i8(uint32_t b0, uint32_t b1, uint32_t b2) {
    const uint32_t s0 = ((b0 & 0xfu) * 0x00204081u) & 0x01010101u;
    const uint32_t s1 = ((b1 & 0xfu) * 0x00408102u) & 0x02020202u;
    const uint32_t s2 = ((b2 & 0xfu) * 0x00810204u) & 0x04040404u;
    return (int)__builtin_amdgcn_perm(kCentHi, kCentLo, s0 | s1 | s2);
}

/* ================================================================== 1. Pack 3-bit Lloyd-Max g=128 */
/* 1 block of 128 threads (4 wave32s) per vocabulary row. Each warp IS one 32-element sub-block,
 * so __ballot packs 32 3-bit codes into 3 uint32 bit-planes in 3 instructions. */
template <bool IS_I8_LM>
__global__ __launch_bounds__(128)
void pack_3bit_g128_kernel(const uint8_t* __restrict__ w_raw, uint8_t* __restrict__ packed,
                           int64_t n_vocab, int64_t n_embd, int64_t w_row_bytes,
                           int64_t p_row_bytes) {
    const int64_t v = (int64_t)blockIdx.x;
    if (v >= n_vocab) return;

    const int tid  = (int)threadIdx.x;    /* 0..127 */
    const int s    = tid >> 5;            /* 0..3 sub-block */
    const int lane = tid & 31;            /* 0..31 */

    const int64_t n_groups = n_embd / 128;
    const int64_t cb = rad_hs::code_bytes(n_embd);
    const uint8_t* w_row = w_raw + v * w_row_bytes;
    uint8_t* p_row = packed + v * p_row_bytes;
    uint32_t* p_words = reinterpret_cast<uint32_t*>(p_row);
    uint16_t* p_scales = reinterpret_cast<uint16_t*>(p_row + cb);

    __shared__ float s_wsum[4];

    for (int64_t g = 0; g < n_groups; ++g) {
        float val = 0.0f;
        if constexpr (IS_I8_LM) {
            const int8_t code = reinterpret_cast<const int8_t*>(w_row)[g * 128 + tid];
            const uint16_t sc_bf16 = reinterpret_cast<const uint16_t*>(w_row + n_embd)[g];
            val = (float)code * bf16_to_f32(sc_bf16);
        } else {
            const uint16_t b = reinterpret_cast<const uint16_t*>(w_row)[g * 128 + tid];
            val = bf16_to_f32(b);
        }
        const float clean = (val == val) ? val : 0.0f;
        const float ws = wave_sum(clean * clean);
        if (lane == 0) s_wsum[s] = ws;
        __syncthreads();

        const float sum_sq = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
        const float rms = sqrtf(sum_sq * (1.0f / 128.0f));
        uint16_t sc_h = 0u;
        float inv_s = 0.0f;
        if (rms >= 1e-12f) {
            sc_h = rad_hs::f32_to_f16_finite(rms);
            const float sc_f = rad_hs::f16_to_f32(sc_h);
            if (sc_f > 0.0f) inv_s = 1.0f / sc_f;
            else sc_h = 0u;
        }
        if (tid == 0) p_scales[g] = sc_h;

        const uint32_t q = (inv_s > 0.0f) ? rad_hs::quant_code(clean * inv_s) : 3u;
        const uint32_t b0 = (uint32_t)__ballot((q & 1u) != 0u);
        const uint32_t b1 = (uint32_t)__ballot((q & 2u) != 0u);
        const uint32_t b2 = (uint32_t)__ballot((q & 4u) != 0u);
        if (lane == 0) {
            const int64_t woff = (g * 4 + s) * 3;
            p_words[woff + 0] = b0;
            p_words[woff + 1] = b1;
            p_words[woff + 2] = b2;
        }
        __syncthreads();
    }

    const int64_t used = cb + n_groups * 2;
    if (tid < (int)(p_row_bytes - used)) {
        p_row[used + tid] = 0u;
    }
}

/* ================================================================== 2. Pre-Quantize x -> int8 */
/* Quantizes each activation row m in [0, M) per 128-elem group into sub-block-transposed int32
 * packs: x_q4_t[(m * 8 + q) * n_sb + sb] holds the 4 int8 elements (sb*32 + q*4 + {0..3}).
 * This layout gives stride-1 (0-bank-conflict) LDS reads and unit-stride L0/L1 reads across all
 * 32 wave lanes! Sets x_nf[m] = 1 on any non-finite / tiny-subnormal group to trigger exact FP32. */
__global__ __launch_bounds__(128)
void quantize_x_i8_kernel(const uint16_t* __restrict__ x_bf16, int64_t x_ld,
                          int32_t* __restrict__ x_q4_t, float* __restrict__ x_sc,
                          uint32_t* __restrict__ x_nf, int64_t M, int64_t n_embd) {
    const int64_t m = (int64_t)blockIdx.x;
    if (m >= M) return;

    const int tid  = (int)threadIdx.x;   /* 0..127 */
    const int s    = tid >> 5;           /* 0..3 sub-block inside group */
    const int lane = tid & 31;           /* 0..31 */
    const int q    = lane >> 2;          /* 0..7 nibble */
    const int k    = lane & 3;           /* 0..3 byte within nibble */

    const int64_t n_groups = n_embd / 128;
    const int64_t n_sb     = n_embd / 32;
    const uint16_t* xr     = x_bf16 + m * x_ld;

    __shared__ float    s_wmax[4];
    __shared__ uint32_t s_nf;
    if (tid == 0) s_nf = 0u;
    __syncthreads();

    for (int64_t g = 0; g < n_groups; ++g) {
        const float v = bf16_to_f32(xr[g * 128 + tid]);
        const bool fin = isfinite(v);
        if (!fin) atomicOr(&s_nf, 1u);
        const float av = fin ? fabsf(v) : 0.0f;
        const float wm = wave_max(av);
        if (lane == 0) s_wmax[s] = wm;
        __syncthreads();

        const float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float inv = 0.0f;
        float sc  = 0.0f;
        if (amax >= 1e-25f && amax <= 1e30f) {
            sc  = (amax * (1.0f / 127.0f)) * kCentScale;
            inv = 127.0f / amax;
        } else if (amax > 0.0f) {
            if (tid == 0) atomicOr(&s_nf, 1u);
        }
        if (tid == 0) x_sc[m * n_groups + g] = sc;

        int qi = (inv > 0.0f && fin) ? __float2int_rn(v * inv) : 0;
        if (qi < -127) qi = -127;
        if (qi >  127) qi =  127;

        const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)qi;
        const uint32_t b1 = __shfl_down(b0, 1);
        const uint32_t b2 = __shfl_down(b0, 2);
        const uint32_t b3 = __shfl_down(b0, 3);
        if (k == 0) {
            const uint32_t pack4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const int64_t sb = g * 4 + s;
            x_q4_t[(m * 8 + q) * n_sb + sb] = (int32_t)pack4;
        }
        __syncthreads();
    }

    if (tid == 0) x_nf[m] = s_nf;
}

/* ================================================================== 3. Exact Bitonic Top-256 */
/* Sorts 512 (val, idx) entries in SMEM in descending rad_hs::better order using 256 threads. */
__device__ __forceinline__ void bitonic_sort_512(float* s_val, int32_t* s_idx, int tid) {
    for (int size = 2; size <= kSortN; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int blk = tid / stride;
            const int off = tid - blk * stride;
            const int i   = blk * (stride << 1) + off;
            const int j   = i + stride;
            const bool want_desc = ((i & size) == 0);
            const float vi = s_val[i], vj = s_val[j];
            const int32_t ii = s_idx[i], ij = s_idx[j];
            const bool i_better = rad_hs::better(vi, ii, vj, ij);
            if (want_desc ? !i_better : i_better) {
                s_val[i] = vj; s_idx[i] = ij;
                s_val[j] = vi; s_idx[j] = ii;
            }
            __syncthreads();
        }
    }
}

/* Per-BM LDS sizing strictly within gfx1201's 64 KiB CU LDS budget:
 *   BM=1: 23.5 KiB (2 WGs/CU = 16 waves/CU, x_q4_t LDS up to K=16384)
 *   BM=4: 37.1 KiB (1 WG/CU  =  8 waves/CU, x_q4_t LDS up to 4x5120)
 *   BM=8: 63.5 KiB (1 WG/CU  =  8 waves/CU, x_q4_t LDS up to 8x5120 -> 1 weight pass for dflash!) */
template <int BM> struct Stage1Cfg;
template <> struct Stage1Cfg<1> {
    static constexpr int kCap          = 384;
    static constexpr int kBurst        = 8;
    static constexpr int kCompThr      = 320;
    static constexpr int kLdsXqInts    = 4096;
    static constexpr int kLdsXscFloats = 128;
};
template <> struct Stage1Cfg<4> {
    static constexpr int kCap          = 384;
    static constexpr int kBurst        = 8;
    static constexpr int kCompThr      = 320;
    static constexpr int kLdsXqInts    = 5120;
    static constexpr int kLdsXscFloats = 256;
};
template <> struct Stage1Cfg<8> {
    static constexpr int kCap          = 288;
    static constexpr int kBurst        = 2;
    static constexpr int kCompThr      = 272;
    static constexpr int kLdsXqInts    = 10240;
    static constexpr int kLdsXscFloats = 352;
};

/* Stage 1a: scan packed 3-bit rows strided across g_blk blocks using 32-lane coalesced loads,
 * v_perm_b32 + v_dot4_i32_iu8, LDS-cached x_q4_t, and zero-barrier burst-threshold Top-256. */
template <int BM>
__global__ __launch_bounds__(256)
void screen_stage1_kernel(const uint16_t* __restrict__ x_bf16, int64_t x_ld,
                          const int32_t* __restrict__ x_q4_t,
                          const float* __restrict__ x_sc,
                          const uint32_t* __restrict__ x_nf,
                          const uint8_t* __restrict__ packed, int64_t p_row_bytes,
                          int32_t* __restrict__ direct_idx, float* __restrict__ direct_val,
                          int64_t out_ld,
                          float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                          int64_t M, int64_t n_vocab, int64_t n_embd,
                          int32_t topk, int32_t g_blk) {
    using Cfg = Stage1Cfg<BM>;
    static_assert(Cfg::kCompThr + 8 * Cfg::kBurst == Cfg::kCap, "burst overflow invariant");

    const int tid  = (int)threadIdx.x;  /* 0..255 */
    const int wid  = tid >> 5;          /* 0..7 */
    const int lane = tid & 31;          /* 0..31 */
    const int64_t m_base = (int64_t)blockIdx.y * BM;
    const int m_cnt = (int)min((int64_t)BM, M - m_base);
    if (m_cnt <= 0) return;

    const int64_t n_groups = n_embd / 128;
    const int64_t n_sb     = n_embd / 32;
    const int64_t cb       = rad_hs::code_bytes(n_embd);

    __shared__ float   s_val[BM][Cfg::kCap];
    __shared__ int32_t s_idx[BM][Cfg::kCap];
    __shared__ float   s_sort_v[kSortN];
    __shared__ int32_t s_sort_i[kSortN];
    __shared__ int32_t s_xq[Cfg::kLdsXqInts];
    __shared__ float   s_xsc[Cfg::kLdsXscFloats];
    __shared__ int32_t s_cnt[BM];
    __shared__ float   s_tau[BM];
    __shared__ int32_t s_tau_id[BM];
    __shared__ int32_t s_has_tau[BM];
    __shared__ uint32_t s_any_nf;

    if (tid < BM) {
        s_cnt[tid]     = 0;
        s_tau[tid]     = -INFINITY;
        s_tau_id[tid]  = kPadIdx;
        s_has_tau[tid] = 0;
    }
    if (tid == 0) {
        uint32_t nf = (x_q4_t && x_sc && x_nf) ? 0u : 1u;
        if (!nf) {
            for (int b = 0; b < m_cnt; ++b) nf |= x_nf[m_base + b];
        }
        s_any_nf = nf;
    }
    __syncthreads();

    const bool use_i8      = (s_any_nf == 0u);
    const bool use_lds_xq  = use_i8 && ((int64_t)m_cnt * n_embd <= (int64_t)Cfg::kLdsXqInts * 4);
    const bool use_lds_xsc = use_i8 && ((int64_t)m_cnt * n_groups <= (int64_t)Cfg::kLdsXscFloats);

    if (use_lds_xq) {
        const int64_t total_ints = (int64_t)m_cnt * 8 * n_sb;
        const int32_t* src = x_q4_t + m_base * 8 * n_sb;
        for (int64_t idx = tid; idx < total_ints; idx += 256) {
            s_xq[idx] = src[idx];
        }
    }
    if (use_lds_xsc) {
        const int64_t total_sc = (int64_t)m_cnt * n_groups;
        const float* src = x_sc + m_base * n_groups;
        for (int64_t idx = tid; idx < total_sc; idx += 256) {
            s_xsc[idx] = src[idx];
        }
    }
    __syncthreads();

    const int64_t burst_rows = (int64_t)g_blk * (8 * Cfg::kBurst);
    for (int64_t v_chunk = (int64_t)blockIdx.x * (8 * Cfg::kBurst);
         v_chunk < n_vocab; v_chunk += burst_rows) {

        /* Burst loop: ZERO __syncthreads(), ZERO sorting! >99% of rows drop out in 1 compare. */
        for (int bi = 0; bi < Cfg::kBurst; ++bi) {
            const int64_t v = v_chunk + (int64_t)bi * 8 + wid;
            if (v >= n_vocab) break;

            const uint8_t* row    = packed + v * p_row_bytes;
            const uint32_t* words = reinterpret_cast<const uint32_t*>(row);
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + cb);

            float acc[BM];
#pragma unroll
            for (int b = 0; b < BM; ++b) acc[b] = 0.0f;

            if (use_i8) {
                for (int64_t sb0 = 0; sb0 < n_sb; sb0 += 32) {
                    const int64_t sb = sb0 + lane;
                    if (sb < n_sb) {
                        const uint32_t* wp = words + sb * 3;
                        const uint32_t b0 = wp[0];
                        const uint32_t b1 = wp[1];
                        const uint32_t b2 = wp[2];
                        const int64_t g = sb >> 2;
                        const float w_sc = rad_hs::f16_to_f32(scales[g]);
                        if (w_sc != 0.0f) {
                            int32_t gacc[BM];
#pragma unroll
                            for (int b = 0; b < BM; ++b) gacc[b] = 0;

#pragma unroll
                            for (int q = 0; q < 8; ++q) {
                                const int q4 = decode4_i8(b0 >> (q * 4), b1 >> (q * 4), b2 >> (q * 4));
#pragma unroll
                                for (int b = 0; b < BM; ++b) {
                                    if (b < m_cnt) {
                                        const int32_t x4 = use_lds_xq
                                            ? s_xq[(b * 8 + q) * n_sb + sb]
                                            : x_q4_t[((m_base + b) * 8 + q) * n_sb + sb];
                                        gacc[b] = __builtin_amdgcn_sudot4(
                                            true, q4, true, x4, gacc[b], false);
                                    }
                                }
                            }
#pragma unroll
                            for (int b = 0; b < BM; ++b) {
                                if (b < m_cnt) {
                                    const float xs = use_lds_xsc
                                        ? s_xsc[b * n_groups + g]
                                        : x_sc[(m_base + b) * n_groups + g];
                                    acc[b] = fmaf((float)gacc[b], w_sc * xs, acc[b]);
                                }
                            }
                        }
                    }
                }
            } else {
                /* Exact FP32 fallback for non-finite / tiny-subnormal x or missing scratch. */
                for (int64_t g = 0; g < n_groups; ++g) {
                    const float sc = rad_hs::f16_to_f32(scales[g]);
                    if (sc == 0.0f) continue;
                    float gacc[BM];
#pragma unroll
                    for (int b = 0; b < BM; ++b) gacc[b] = 0.0f;
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t* wp = words + (g * 4 + s) * 3;
                        const uint32_t b0 = wp[0];
                        const uint32_t b1 = wp[1];
                        const uint32_t b2 = wp[2];
                        const float wv = rad_hs::centroid_from_bits(
                            (b0 >> lane) & 1u, (b1 >> lane) & 1u, (b2 >> lane) & 1u);
                        const int64_t col = g * 128 + s * 32 + lane;
#pragma unroll
                        for (int b = 0; b < BM; ++b) {
                            if (b < m_cnt) {
                                gacc[b] = fmaf(bf16_to_f32(x_bf16[(m_base + b) * x_ld + col]),
                                               wv, gacc[b]);
                            }
                        }
                    }
#pragma unroll
                    for (int b = 0; b < BM; ++b) {
                        if (b < m_cnt) acc[b] = fmaf(gacc[b], sc, acc[b]);
                    }
                }
            }

#pragma unroll
            for (int b = 0; b < BM; ++b) {
                if (b < m_cnt) acc[b] = wave_sum(acc[b]);
            }

            if (lane == 0) {
                const int32_t vid = (int32_t)v;
#pragma unroll
                for (int b = 0; b < BM; ++b) {
                    if (b < m_cnt) {
                        if (!s_has_tau[b] || rad_hs::better(acc[b], vid, s_tau[b], s_tau_id[b])) {
                            const int32_t pos = atomicAdd(&s_cnt[b], 1);
                            if (pos < Cfg::kCap) {
                                s_val[b][pos] = acc[b];
                                s_idx[b][pos] = vid;
                            }
                        }
                    }
                }
            }
        }

        __syncthreads();  /* burst writes to s_cnt/s_val/s_idx visible */

        /* Snapshot uniform compaction mask across all threads before any warp can enter
         * compaction or advance to the next v_chunk burst (prevents WAR race / divergence). */
        uint32_t comp_mask = 0u;
        for (int b = 0; b < m_cnt; ++b) {
            const int32_t cnt = s_cnt[b];
            if ((s_has_tau[b] == 0 && cnt >= kTopKMax) || cnt > Cfg::kCompThr) {
                comp_mask |= (1u << b);
            }
        }
        __syncthreads();

        if (comp_mask != 0u) {
            for (int b = 0; b < m_cnt; ++b) {
                if (((comp_mask >> b) & 1u) == 0u) continue;
                const int32_t cnt = min(s_cnt[b], Cfg::kCap);
                s_sort_v[tid]       = (tid < cnt) ? s_val[b][tid] : -INFINITY;
                s_sort_i[tid]       = (tid < cnt) ? s_idx[b][tid] : kPadIdx;
                s_sort_v[tid + 256] = (tid + 256 < cnt) ? s_val[b][tid + 256] : -INFINITY;
                s_sort_i[tid + 256] = (tid + 256 < cnt) ? s_idx[b][tid + 256] : kPadIdx;
                __syncthreads();
                bitonic_sort_512(s_sort_v, s_sort_i, tid);
                s_val[b][tid] = s_sort_v[tid];
                s_idx[b][tid] = s_sort_i[tid];
                if (tid == 0) {
                    s_cnt[b]     = kTopKMax;
                    s_tau[b]     = s_sort_v[kTopKMax - 1];
                    s_tau_id[b]  = s_sort_i[kTopKMax - 1];
                    s_has_tau[b] = 1;
                }
                __syncthreads();
            }
        }
    }

    /* Final exact Top-256 sort & writeout per active row. */
    for (int b = 0; b < m_cnt; ++b) {
        const int32_t cnt = min(s_cnt[b], Cfg::kCap);
        s_sort_v[tid]       = (tid < cnt) ? s_val[b][tid] : -INFINITY;
        s_sort_i[tid]       = (tid < cnt) ? s_idx[b][tid] : kPadIdx;
        s_sort_v[tid + 256] = (tid + 256 < cnt) ? s_val[b][tid + 256] : -INFINITY;
        s_sort_i[tid + 256] = (tid + 256 < cnt) ? s_idx[b][tid + 256] : kPadIdx;
        __syncthreads();
        bitonic_sort_512(s_sort_v, s_sort_i, tid);

        const int64_t m = m_base + b;
        if (g_blk == 1) {
            if (tid < topk) {
                const int32_t id = s_sort_i[tid];
                direct_idx[m * out_ld + tid] = (id == kPadIdx) ? -1 : id;
                if (direct_val) {
                    direct_val[m * out_ld + tid] = (id == kPadIdx) ? -INFINITY : s_sort_v[tid];
                }
            }
        } else {
            const int64_t poff = (m * g_blk + (int64_t)blockIdx.x) * kTopKMax + tid;
            part_val[poff] = s_sort_v[tid];
            part_idx[poff] = s_sort_i[tid];
        }
        __syncthreads();
    }
}

/* Stage 1b: exact merge of g_blk partial Top-256 lists per row m -> final sorted Top-K. */
__global__ __launch_bounds__(256)
void screen_merge_kernel(const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
                         int32_t* __restrict__ out_idx, float* __restrict__ out_val,
                         int64_t out_ld, int64_t M, int32_t topk, int32_t g_blk) {
    const int64_t m = (int64_t)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;

    __shared__ float   s_val[kSortN];
    __shared__ int32_t s_idx[kSortN];

    const int64_t row_base = m * (int64_t)g_blk * kTopKMax;
    s_val[tid] = part_val[row_base + tid];
    s_idx[tid] = part_idx[row_base + tid];
    s_val[tid + 256] = -INFINITY;
    s_idx[tid + 256] = kPadIdx;
    __syncthreads();

    for (int blk = 1; blk < g_blk; ++blk) {
        const int64_t off = row_base + (int64_t)blk * kTopKMax;
        /* Uniform across all 256 threads: skip entire block if its #1 cannot beat current #256. */
        const int32_t b0_id = part_idx[off];
        const float   b0_v  = part_val[off];
        if (b0_id == kPadIdx ||
            (s_idx[kTopKMax - 1] != kPadIdx &&
             !rad_hs::better(b0_v, b0_id, s_val[kTopKMax - 1], s_idx[kTopKMax - 1]))) {
            continue;
        }
        s_val[tid + 256] = part_val[off + tid];
        s_idx[tid + 256] = part_idx[off + tid];
        __syncthreads();
        bitonic_sort_512(s_val, s_idx, tid);
    }

    if (tid < topk) {
        const int32_t id = s_idx[tid];
        out_idx[m * out_ld + tid] = (id == kPadIdx) ? -1 : id;
        if (out_val) out_val[m * out_ld + tid] = (id == kPadIdx) ? -INFINITY : s_val[tid];
    }
}

/* ================================================================== 4. Indexed Exact Rescoring */
__global__ __launch_bounds__(256)
void fill_neginf_kernel(float* __restrict__ y, int64_t y_ld, int64_t M, int64_t n_vocab) {
    const int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int64_t m = (int64_t)blockIdx.y;
    if (m >= M || idx >= n_vocab) return;
    float* row = y + m * y_ld;
    if (idx + 4 <= n_vocab && (((uintptr_t)(row + idx)) & 15u) == 0u) {
        *reinterpret_cast<float4*>(row + idx) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    } else {
        for (int i = 0; i < 4 && idx + i < n_vocab; ++i) row[idx + i] = -INFINITY;
    }
}

/* 1 wave32 per candidate (8 candidates per block of 256 threads). Deduplicates duplicate IDs
 * across cand_idx and extra_idx in-warp so even hostile duplicate inputs have zero write races. */
template <bool IS_I8_LM>
__global__ __launch_bounds__(256)
void rescore_indexed_kernel(const uint16_t* __restrict__ x_bf16, int64_t x_ld,
                            const uint8_t* __restrict__ w_raw, int64_t w_row_bytes,
                            const int32_t* __restrict__ cand_idx, int64_t cand_ld,
                            const int32_t* __restrict__ extra_idx, int64_t extra_ld,
                            float* __restrict__ y, int64_t y_ld,
                            int64_t M, int64_t n_vocab, int64_t n_embd,
                            int32_t topk, int32_t n_extra, int64_t vocab_off) {
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int32_t slot = (int32_t)blockIdx.x * 8 + wid;
    const int64_t m = (int64_t)blockIdx.y;
    const int32_t total = topk + n_extra;
    if (m >= M || slot >= total) return;

    const int32_t* crow = cand_idx + m * cand_ld;
    const int32_t* erow = extra_idx ? (extra_idx + m * extra_ld) : nullptr;

    int64_t lid = -1;
    if (slot < topk) {
        lid = (int64_t)crow[slot];
    } else if (erow) {
        const int64_t gid = (int64_t)erow[slot - topk];
        if (gid >= 0) lid = gid - vocab_off;
    }
    if (lid < 0 || lid >= n_vocab) return;

    /* Race-free deduplication: skip if any earlier slot targets the same local vocab row. */
    bool dup = false;
    const int32_t lim_c = (slot < topk) ? slot : topk;
    for (int32_t j = lane; j < lim_c; j += 32) {
        if ((int64_t)crow[j] == lid) dup = true;
    }
    if (slot >= topk && erow) {
        const int32_t epos = slot - topk;
        for (int32_t j = lane; j < epos; j += 32) {
            const int64_t gid = (int64_t)erow[j];
            if (gid >= 0 && (gid - vocab_off) == lid) dup = true;
        }
    }
    if (__any(dup)) return;

    const uint16_t* xr = x_bf16 + m * x_ld;
    const uint8_t* wr  = w_raw + lid * w_row_bytes;
    float acc = 0.0f;

    if constexpr (IS_I8_LM) {
        const bool aligned4    = ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0u);
        const int8_t* codes    = reinterpret_cast<const int8_t*>(wr);
        const uint32_t* codes4 = aligned4 ? reinterpret_cast<const uint32_t*>(wr) : nullptr;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(wr + n_embd);
        const int64_t n_groups = n_embd / 128;
        for (int64_t g = 0; g < n_groups; ++g) {
            const float sc = bf16_to_f32(scales[g]);
            const int64_t col = g * 128 + lane * 4;
            int8_t c0, c1, c2, c3;
            if (aligned4) {
                const uint32_t c4 = codes4[g * 32 + lane];
                c0 = (int8_t)(c4 & 0xffu);
                c1 = (int8_t)((c4 >> 8) & 0xffu);
                c2 = (int8_t)((c4 >> 16) & 0xffu);
                c3 = (int8_t)((c4 >> 24) & 0xffu);
            } else {
                c0 = codes[col + 0];
                c1 = codes[col + 1];
                c2 = codes[col + 2];
                c3 = codes[col + 3];
            }
            float gsum = bf16_to_f32(xr[col + 0]) * (float)c0
                       + bf16_to_f32(xr[col + 1]) * (float)c1
                       + bf16_to_f32(xr[col + 2]) * (float)c2
                       + bf16_to_f32(xr[col + 3]) * (float)c3;
            acc = fmaf(gsum, sc, acc);
        }
    } else {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(wr);
        for (int64_t d = lane * 4; d < n_embd; d += 128) {
            acc = fmaf(bf16_to_f32(xr[d + 0]), bf16_to_f32(wb[d + 0]), acc);
            acc = fmaf(bf16_to_f32(xr[d + 1]), bf16_to_f32(wb[d + 1]), acc);
            acc = fmaf(bf16_to_f32(xr[d + 2]), bf16_to_f32(wb[d + 2]), acc);
            acc = fmaf(bf16_to_f32(xr[d + 3]), bf16_to_f32(wb[d + 3]), acc);
        }
    }

    acc = wave_sum(acc);
    if (lane == 0) {
        y[m * y_ld + lid] = acc;
    }
}

struct ScratchLayout {
    int64_t xq_off   = 0;
    int64_t xsc_off  = 0;
    int64_t xnf_off  = 0;
    int64_t x_total  = 0;
    int64_t pv_off   = 0;
    int64_t pi_off   = 0;
    int64_t total    = 0;
};

static inline int64_t align256(int64_t n) { return (n + 255) & ~(int64_t)255; }

static inline ScratchLayout scratch_layout(int64_t M, int64_t nv, int64_t ne) {
    ScratchLayout l{};
    if (M <= 0 || ne <= 0 || (ne % rad_hs::kGroupSize) != 0) return l;
    const int64_t xq_b  = align256(M * ne);
    const int64_t xsc_b = align256(M * (ne / rad_hs::kGroupSize) * 4);
    const int64_t xnf_b = align256(M * 4);
    l.xq_off  = 0;
    l.xsc_off = xq_b;
    l.xnf_off = xq_b + xsc_b;
    l.x_total = xq_b + xsc_b + xnf_b;
    l.total   = l.x_total;
    if (nv > 4096) {
        const int64_t pairs = M * (int64_t)kBlocks * kTopKMax;
        const int64_t pb    = align256(pairs * 4);
        l.pv_off = l.x_total;
        l.pi_off = l.x_total + pb;
        l.total  = l.x_total + 2 * pb;
    }
    return l;
}

}  /* namespace r4d_hs */

/* ================================================================== C ABI Entry Points */

extern "C" int r4d_rad_head_screen_pack_bf16(const RadArgs* a, RadStream s) {
    const RadTensor* w = r4d_opt(a, 0);
    const RadTensor* p = r4d_opt(a, 1);
    if (!w || !p) return R4D_NO(RAD_E_INVAL);
    if (w->dtype != RAD_BF16 || p->dtype != RAD_U8) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w) || !r4d_contig(p)) return R4D_NO(RAD_E_STRIDE);

    const int64_t nv = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const int64_t ne = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
    if (nv <= 0 || ne <= 0 || (ne % rad_hs::kGroupSize) != 0) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != nv || w->shape[1] != ne) return R4D_NO(RAD_E_SHAPE);
    const int64_t prb = rad_hs::row_bytes(ne);
    if (rad_tensor_numel(p) < nv * prb) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(w->data, 16) || !r4d_aligned(p->data, 16)) return R4D_NO(RAD_E_ALIGN);

    hipStream_t hs = reinterpret_cast<hipStream_t>(s);
    R4D_KLAUNCH(R4D_KNAME(r4d_hs::pack_3bit_g128_kernel<false>),
                dim3((unsigned)nv, 1u, 1u), dim3(128u, 1u, 1u), hs,
                static_cast<const uint8_t*>(w->data), static_cast<uint8_t*>(p->data),
                nv, ne, ne * 2, prb);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_head_screen_pack_i8(const RadArgs* a, RadStream s) {
    const RadTensor* w = r4d_opt(a, 0);
    const RadTensor* p = r4d_opt(a, 1);
    if (!w || !p) return R4D_NO(RAD_E_INVAL);
    if (w->dtype != RAD_I8 || p->dtype != RAD_U8) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w) || !r4d_contig(p)) return R4D_NO(RAD_E_STRIDE);

    const int64_t nv = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const int64_t ne = r4d_geti_or(a, "n_embd", 0);
    if (nv <= 0 || ne <= 0 || (ne % rad_hs::kGroupSize) != 0) return R4D_NO(RAD_E_SHAPE);
    const int64_t wrb = r4d_lm::lm_row_bytes(ne);
    if (w->rank != 2 || w->shape[0] != nv || (w->shape[1] != ne && w->shape[1] != wrb))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t prb = rad_hs::row_bytes(ne);
    if (rad_tensor_numel(p) < nv * prb) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(w->data, 16) || !r4d_aligned(p->data, 16)) return R4D_NO(RAD_E_ALIGN);

    hipStream_t hs = reinterpret_cast<hipStream_t>(s);
    R4D_KLAUNCH(R4D_KNAME(r4d_hs::pack_3bit_g128_kernel<true>),
                dim3((unsigned)nv, 1u, 1u), dim3(128u, 1u, 1u), hs,
                static_cast<const uint8_t*>(w->data), static_cast<uint8_t*>(p->data),
                nv, ne, wrb, prb);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int64_t r4d_rad_head_screen_top256_scratch(const RadArgs* a) {
    const int64_t M  = r4d_geti_or(a, "M", 1);
    const int64_t nv = r4d_geti_or(a, "n_vocab", 0);
    const int64_t ne = r4d_geti_or(a, "n_embd", 0);
    return r4d_hs::scratch_layout(M, nv, ne).total;
}

extern "C" int r4d_rad_head_screen_top256(const RadArgs* a, RadStream s) {
    const RadTensor* x   = r4d_opt(a, 0);
    const RadTensor* p   = r4d_opt(a, 1);
    const RadTensor* cid = r4d_opt(a, 2);
    const RadTensor* cv  = r4d_opt(a, 3);
    if (!x || !p || !cid) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || p->dtype != RAD_U8 || cid->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (cv && cv->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(p)) return R4D_NO(RAD_E_STRIDE);

    const int64_t nv   = r4d_geti_or(a, "n_vocab", 0);
    const int64_t ne   = r4d_geti_or(a, "n_embd", 0);
    const int64_t topk = r4d_geti_or(a, "k", rad_hs::kDefaultTopK);
    if (nv <= 0 || ne <= 0 || (ne % rad_hs::kGroupSize) != 0) return R4D_NO(RAD_E_SHAPE);
    if (topk <= 0 || topk > rad_hs::kMaxTopK) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Mc = 0, Mv = 0;
    const long long x_ld = r4d_rows_pitch(x, ne, &M);
    const long long c_ld = r4d_rows_pitch(cid, topk, &Mc);
    const long long v_ld = cv ? r4d_rows_pitch(cv, topk, &Mv) : c_ld;
    if (x_ld < 0 || c_ld < 0 || v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (cv && v_ld != c_ld) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mc < M || (cv && Mv < M)) return R4D_NO(RAD_E_SHAPE);
    const int64_t prb = rad_hs::row_bytes(ne);
    if (rad_tensor_numel(p) < nv * prb) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(p->data, 16)) return R4D_NO(RAD_E_ALIGN);

    const r4d_hs::ScratchLayout sl = r4d_hs::scratch_layout((int64_t)M, nv, ne);
    const bool aligned_scr = a->scratch && (((uintptr_t)a->scratch & 15u) == 0u);
    const bool i8_ok       = aligned_scr && sl.x_total > 0 && a->scratch_bytes >= sl.x_total;
    const bool merge_ok    = aligned_scr && sl.total > 0 && nv > 4096 && a->scratch_bytes >= sl.total;
    const int32_t g_blk    = merge_ok ? r4d_hs::kBlocks : 1;

    uint8_t* scr_base = static_cast<uint8_t*>(a->scratch);
    int32_t*  x_q4_t = i8_ok ? reinterpret_cast<int32_t*>(scr_base + sl.xq_off) : nullptr;
    float*    x_sc   = i8_ok ? reinterpret_cast<float*>(scr_base + sl.xsc_off) : nullptr;
    uint32_t* x_nf   = i8_ok ? reinterpret_cast<uint32_t*>(scr_base + sl.xnf_off) : nullptr;
    float*    part_val = merge_ok ? reinterpret_cast<float*>(scr_base + sl.pv_off) : nullptr;
    int32_t*  part_idx = merge_ok ? reinterpret_cast<int32_t*>(scr_base + sl.pi_off) : nullptr;

    hipStream_t hs = reinterpret_cast<hipStream_t>(s);
    if (i8_ok) {
        R4D_KLAUNCH(R4D_KNAME(r4d_hs::quantize_x_i8_kernel),
                    dim3((unsigned)M, 1u, 1u), dim3(128u, 1u, 1u), hs,
                    static_cast<const uint16_t*>(x->data), (int64_t)x_ld,
                    x_q4_t, x_sc, x_nf, (int64_t)M, ne);
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    }

    if (M == 1) {
        R4D_KLAUNCH(R4D_KNAME(r4d_hs::screen_stage1_kernel<1>),
                    dim3((unsigned)g_blk, 1u, 1u), dim3(256u, 1u, 1u), hs,
                    static_cast<const uint16_t*>(x->data), (int64_t)x_ld,
                    x_q4_t, x_sc, x_nf,
                    static_cast<const uint8_t*>(p->data), prb,
                    static_cast<int32_t*>(cid->data),
                    cv ? static_cast<float*>(cv->data) : nullptr, (int64_t)c_ld,
                    part_val, part_idx, (int64_t)M, nv, ne, (int32_t)topk, g_blk);
    } else if (M <= 4) {
        R4D_KLAUNCH(R4D_KNAME(r4d_hs::screen_stage1_kernel<4>),
                    dim3((unsigned)g_blk, 1u, 1u), dim3(256u, 1u, 1u), hs,
                    static_cast<const uint16_t*>(x->data), (int64_t)x_ld,
                    x_q4_t, x_sc, x_nf,
                    static_cast<const uint8_t*>(p->data), prb,
                    static_cast<int32_t*>(cid->data),
                    cv ? static_cast<float*>(cv->data) : nullptr, (int64_t)c_ld,
                    part_val, part_idx, (int64_t)M, nv, ne, (int32_t)topk, g_blk);
    } else {
        const unsigned gy = (unsigned)((M + 7) / 8);
        R4D_KLAUNCH(R4D_KNAME(r4d_hs::screen_stage1_kernel<8>),
                    dim3((unsigned)g_blk, gy, 1u), dim3(256u, 1u, 1u), hs,
                    static_cast<const uint16_t*>(x->data), (int64_t)x_ld,
                    x_q4_t, x_sc, x_nf,
                    static_cast<const uint8_t*>(p->data), prb,
                    static_cast<int32_t*>(cid->data),
                    cv ? static_cast<float*>(cv->data) : nullptr, (int64_t)c_ld,
                    part_val, part_idx, (int64_t)M, nv, ne, (int32_t)topk, g_blk);
    }
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;

    if (g_blk > 1) {
        R4D_KLAUNCH(R4D_KNAME(r4d_hs::screen_merge_kernel),
                    dim3((unsigned)M, 1u, 1u), dim3(256u, 1u, 1u), hs,
                    part_val, part_idx,
                    static_cast<int32_t*>(cid->data),
                    cv ? static_cast<float*>(cv->data) : nullptr, (int64_t)c_ld,
                    (int64_t)M, (int32_t)topk, g_blk);
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    }
    return RAD_OK;
}

template <bool IS_I8_LM>
static int r4d_launch_logits_gemm_indexed(const RadArgs* a, RadStream s) {
    const RadTensor* x   = r4d_opt(a, 0);
    const RadTensor* w   = r4d_opt(a, 1);
    const RadTensor* cid = r4d_opt(a, 2);
    const RadTensor* y   = r4d_opt(a, 3);
    const RadTensor* ex  = r4d_opt(a, 4);
    if (!x || !w || !cid || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || cid->dtype != RAD_I32 || y->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if constexpr (IS_I8_LM) {
        if (w->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    } else {
        if (w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    }
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    const int64_t nv      = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const int64_t ne      = r4d_geti_or(a, "n_embd", 0);
    const int64_t topk    = r4d_geti_or(a, "k", rad_hs::kDefaultTopK);
    const int64_t voff    = r4d_geti_or(a, "vocab_off", 0);
    const int64_t n_extra = ex ? r4d_geti_or(a, "n_extra", 0) : 0;
    if (nv <= 0 || ne <= 0 || (ne % 128) != 0 || topk <= 0 || topk > rad_hs::kMaxTopK ||
        n_extra < 0 || n_extra > 1024 || voff < 0)
        return R4D_NO(RAD_E_SHAPE);
    if (ex && n_extra > 0 && ex->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);

    const int64_t wrb = IS_I8_LM ? r4d_lm::lm_row_bytes(ne) : (ne * 2);
    if (w->rank != 2 || w->shape[0] != nv || (w->shape[1] != ne && (!IS_I8_LM || w->shape[1] != wrb)))
        return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Mc = 0, My = 0, Me = 0;
    const long long x_ld = r4d_rows_pitch(x, ne, &M);
    const long long c_ld = r4d_rows_pitch(cid, topk, &Mc);
    const long long y_ld = r4d_rows_pitch(y, nv, &My);
    const long long e_ld = (ex && n_extra > 0) ? r4d_rows_pitch(ex, n_extra, &Me) : 0;
    if (x_ld < 0 || c_ld < 0 || y_ld < 0 || e_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mc < M || My < M || (ex && n_extra > 0 && Me < M)) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);

    hipStream_t hs = reinterpret_cast<hipStream_t>(s);
    const unsigned fill_gx = (unsigned)((nv + 1023) / 1024);
    R4D_KLAUNCH(R4D_KNAME(r4d_hs::fill_neginf_kernel),
                dim3(fill_gx, (unsigned)M, 1u), dim3(256u, 1u, 1u), hs,
                static_cast<float*>(y->data), (int64_t)y_ld, (int64_t)M, nv);
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;

    const int32_t total = (int32_t)(topk + n_extra);
    const unsigned res_gx = (unsigned)((total + 7) / 8);
    R4D_KLAUNCH(R4D_KNAME(r4d_hs::rescore_indexed_kernel<IS_I8_LM>),
                dim3(res_gx, (unsigned)M, 1u), dim3(256u, 1u, 1u), hs,
                static_cast<const uint16_t*>(x->data), (int64_t)x_ld,
                static_cast<const uint8_t*>(w->data), wrb,
                static_cast<const int32_t*>(cid->data), (int64_t)c_ld,
                (ex && n_extra > 0) ? static_cast<const int32_t*>(ex->data) : nullptr,
                (int64_t)e_ld,
                static_cast<float*>(y->data), (int64_t)y_ld,
                (int64_t)M, nv, ne, (int32_t)topk, (int32_t)n_extra, voff);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_logits_gemm_indexed_bf16(const RadArgs* a, RadStream s) {
    return r4d_launch_logits_gemm_indexed<false>(a, s);
}

extern "C" int r4d_rad_logits_gemm_indexed_i8(const RadArgs* a, RadStream s) {
    return r4d_launch_logits_gemm_indexed<true>(a, s);
}
#endif  /* RAD_OMNI_ONLY */
