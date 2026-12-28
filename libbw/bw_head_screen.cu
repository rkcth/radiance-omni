/* bw_head_screen.cu -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * NVIDIA Ada Lovelace (sm_89) & Blackwell (sm_120) CUDA kernels for Track A1:
 *   - head_screen_pack_3bit_g128   (BF16 & INT8 lm_row -> 3-bit Lloyd-Max g=128 bit-planar rows)
 *   - head_screen_top256_3bit_g128 (high-bandwidth 32-lane coalesced 3-bit screen via __byte_perm +
 *                                   __dp4a + SMEM-cached sub-block-transposed int8 x +
 *                                   zero-barrier burst-threshold Top-256 compaction, BM=1/4/8)
 *   - logits_gemm_indexed          (vectorized -inf fill + exact BF16 / INT8 lm_row rescoring of
 *                                   cand_idx + optional global extra_idx shifted by vocab_off)
 *
 * Engineered for 0 B local-memory spills across sm_89 and sm_120 (scalar-unrolled accumulators,
 * __launch_bounds__, <= 44 KiB static SMEM, zero dynamic local arrays).
 */
#include "bw_common.cuh"
#include "bw_iqr.h"
#include "bw_plugin.h"

#ifdef RAD_OMNI_ONLY
#include "omni_head_screen.h"

#include <cmath>
#include <cstdint>

namespace bw_hs {

constexpr int     kTopKMax = 256;
constexpr int     kSortN   = 512;
constexpr int     kBlocks  = 128;
constexpr int32_t kPadIdx  = rad_hs::kPadIdx;

/* 8-level Lloyd-Max centroids quantized to int8 (scale = 2.259514 / 127.0, max abs err 0.002):
 *   code 0..3: -127 (0x81), -78 (0xB2), -43 (0xD5), -14 (0xF2) -> kCentLo = 0xF2D5B281u
 *   code 4..7:  +14 (0x0E), +43 (0x2B), +77 (0x4D), +126 (0x7E) -> kCentHi = 0x7E4D2B0Eu */
constexpr uint32_t kCentLo    = 0xF2D5B281u;
constexpr uint32_t kCentHi    = 0x7E4D2B0Eu;
constexpr float    kCentScale = 2.259514f / 127.0f;

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float ld_x_f32(uint32_t dt, const void* base, int64_t off) {
    if (dt == RAD_BF16) {
        return bw::bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(base) + off));
    }
    if (dt == RAD_F16) {
        return bw::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(base) + off));
    }
    return __ldg(reinterpret_cast<const float*>(base) + off);
}

/* Decode 4 consecutive 3-bit Lloyd-Max codes (bottom 4 bits of b0, b1, b2) into 4 packed
 * signed int8 centroids via PTX prmt (__byte_perm takes lo first, hi second, 4-bit nibbles). */
__device__ __forceinline__ int decode4_i8(uint32_t b0, uint32_t b1, uint32_t b2) {
    const uint32_t s0 = (b0 & 1u) | ((b0 & 2u) << 3) | ((b0 & 4u) << 6) | ((b0 & 8u) << 9);
    const uint32_t s1 = (b1 & 1u) | ((b1 & 2u) << 3) | ((b1 & 4u) << 6) | ((b1 & 8u) << 9);
    const uint32_t s2 = (b2 & 1u) | ((b2 & 2u) << 3) | ((b2 & 4u) << 6) | ((b2 & 8u) << 9);
    const uint32_t sel = s0 | (s1 << 1) | (s2 << 2);
    return static_cast<int>(__byte_perm(kCentLo, kCentHi, sel));
}

/* ================================================================== 1. Pack 3-bit Lloyd-Max g=128 */
template <bool IS_I8_LM>
__global__ __launch_bounds__(128, 4)
void bw_hs_pack_3bit_g128_kernel(const void* __restrict__ w_raw, uint32_t w_dt,
                                 uint8_t* __restrict__ packed,
                                 int64_t n_vocab, int64_t n_embd,
                                 int64_t w_row_bytes, int64_t p_row_bytes) {
    const int64_t v = static_cast<int64_t>(blockIdx.x);
    if (v >= n_vocab) return;

    const int tid  = static_cast<int>(threadIdx.x);  /* 0..127 */
    const int s    = tid >> 5;                       /* 0..3 sub-block */
    const int lane = tid & 31;                       /* 0..31 */

    const int64_t n_groups = n_embd / 128;
    const int64_t cb = rad_hs::code_bytes(n_embd);
    const uint8_t* w_row = static_cast<const uint8_t*>(w_raw) + v * w_row_bytes;
    uint8_t* p_row = packed + v * p_row_bytes;
    uint32_t* p_words = reinterpret_cast<uint32_t*>(p_row);
    uint16_t* p_scales = reinterpret_cast<uint16_t*>(p_row + cb);

    __shared__ float s_wsum[4];

    for (int64_t g = 0; g < n_groups; ++g) {
        float val = 0.0f;
        if constexpr (IS_I8_LM) {
            const int8_t code = __ldg(reinterpret_cast<const int8_t*>(w_row) + g * 128 + tid);
            const uint16_t sc_bf16 = __ldg(reinterpret_cast<const uint16_t*>(w_row + n_embd) + g);
            val = static_cast<float>(code) * bw::bf16_to_f32(sc_bf16);
        } else {
            val = ld_x_f32(w_dt, w_row, g * 128 + tid);
        }
        const float clean = (val == val) ? val : 0.0f;
        const float ws = warp_sum(clean * clean);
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
        const uint32_t b0 = __ballot_sync(0xffffffffu, (q & 1u) != 0u);
        const uint32_t b1 = __ballot_sync(0xffffffffu, (q & 2u) != 0u);
        const uint32_t b2 = __ballot_sync(0xffffffffu, (q & 4u) != 0u);
        if (lane == 0) {
            const int64_t woff = (g * 4 + s) * 3;
            p_words[woff + 0] = b0;
            p_words[woff + 1] = b1;
            p_words[woff + 2] = b2;
        }
        __syncthreads();
    }

    const int64_t used = cb + n_groups * 2;
    if (tid < static_cast<int>(p_row_bytes - used)) {
        p_row[used + tid] = 0u;
    }
}

/* ================================================================== 2. Pre-Quantize x -> int8 */
__global__ __launch_bounds__(128, 4)
void bw_hs_quantize_x_i8_kernel(const void* __restrict__ x_data, uint32_t x_dt, int64_t x_ld,
                                int32_t* __restrict__ x_q4_t, float* __restrict__ x_sc,
                                uint32_t* __restrict__ x_nf, int64_t M, int64_t n_embd) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int s    = tid >> 5;
    const int lane = tid & 31;
    const int q    = lane >> 2;
    const int k    = lane & 3;

    const int64_t n_groups = n_embd / 128;
    const int64_t n_sb     = n_embd / 32;
    const int64_t x_off    = m * x_ld;

    __shared__ float    s_wmax[4];
    __shared__ uint32_t s_nf;
    if (tid == 0) s_nf = 0u;
    __syncthreads();

    #pragma unroll 1
    for (int64_t g = 0; g < n_groups; ++g) {
        const float v = ld_x_f32(x_dt, x_data, x_off + g * 128 + tid);
        const bool fin = isfinite(v);
        if (!fin) atomicOr(&s_nf, 1u);
        const float av = fin ? fabsf(v) : 0.0f;
        const float wm = warp_max(av);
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

        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
        if (k == 0) {
            const uint32_t pack4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const int64_t sb = g * 4 + s;
            x_q4_t[(m * 8 + q) * n_sb + sb] = static_cast<int32_t>(pack4);
        }
        __syncthreads();
    }

    if (tid == 0) x_nf[m] = s_nf;
}

/* ================================================================== 3. Exact Bitonic Top-256 */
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

/* Static SMEM strictly <= 44 KiB (within CUDA's default 48 KiB static SMEM limit). */
template <int BM> struct Stage1Cfg;
template <> struct Stage1Cfg<1> {
    static constexpr int kCap          = 384;
    static constexpr int kBurst        = 8;
    static constexpr int kCompThr      = 320;
    static constexpr int kLdsXqInts    = 4096;  /* 16 KiB -> total ~23.5 KiB */
    static constexpr int kLdsXscFloats = 128;
};
template <> struct Stage1Cfg<4> {
    static constexpr int kCap          = 384;
    static constexpr int kBurst        = 8;
    static constexpr int kCompThr      = 320;
    static constexpr int kLdsXqInts    = 5120;  /* 20 KiB -> total ~37.1 KiB */
    static constexpr int kLdsXscFloats = 256;
};
template <> struct Stage1Cfg<8> {
    static constexpr int kCap          = 320;
    static constexpr int kBurst        = 4;
    static constexpr int kCompThr      = 288;
    static constexpr int kLdsXqInts    = 4096;  /* 16 KiB -> total ~41.5 KiB */
    static constexpr int kLdsXscFloats = 352;
};

template <int BM>
__global__ __launch_bounds__(256, 1)
void bw_hs_screen_stage1_kernel(const void* __restrict__ x_data, uint32_t x_dt, int64_t x_ld,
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

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * BM;
    const int m_cnt = static_cast<int>(min(static_cast<int64_t>(BM), M - m_base));
    if (m_cnt <= 0) return;

    const int64_t n_groups = n_embd / 128;
    const int64_t n_sb     = n_embd / 32;
    const int64_t cb       = rad_hs::code_bytes(n_embd);

    __shared__ float    s_val[BM][Cfg::kCap];
    __shared__ int32_t  s_idx[BM][Cfg::kCap];
    __shared__ float    s_sort_v[kSortN];
    __shared__ int32_t  s_sort_i[kSortN];
    __shared__ int32_t  s_xq[Cfg::kLdsXqInts];
    __shared__ float    s_xsc[Cfg::kLdsXscFloats];
    __shared__ int32_t  s_cnt[BM];
    __shared__ float    s_tau[BM];
    __shared__ int32_t  s_tau_id[BM];
    __shared__ int32_t  s_has_tau[BM];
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
    const bool use_lds_xq  = use_i8 && (static_cast<int64_t>(m_cnt) * n_embd <=
                                        static_cast<int64_t>(Cfg::kLdsXqInts) * 4);
    const bool use_lds_xsc = use_i8 && (static_cast<int64_t>(m_cnt) * n_groups <=
                                        static_cast<int64_t>(Cfg::kLdsXscFloats));

    if (use_lds_xq) {
        const int64_t total_ints = static_cast<int64_t>(m_cnt) * 8 * n_sb;
        const int32_t* src = x_q4_t + m_base * 8 * n_sb;
        for (int64_t idx = tid; idx < total_ints; idx += 256) {
            s_xq[idx] = __ldg(src + idx);
        }
    }
    if (use_lds_xsc) {
        const int64_t total_sc = static_cast<int64_t>(m_cnt) * n_groups;
        const float* src = x_sc + m_base * n_groups;
        for (int64_t idx = tid; idx < total_sc; idx += 256) {
            s_xsc[idx] = __ldg(src + idx);
        }
    }
    __syncthreads();

    const int64_t burst_rows = static_cast<int64_t>(g_blk) * (8 * Cfg::kBurst);
    for (int64_t v_chunk = static_cast<int64_t>(blockIdx.x) * (8 * Cfg::kBurst);
         v_chunk < n_vocab; v_chunk += burst_rows) {

        #pragma unroll 1
        for (int bi = 0; bi < Cfg::kBurst; ++bi) {
            const int64_t v = v_chunk + static_cast<int64_t>(bi) * 8 + wid;
            if (v >= n_vocab) break;

            const uint8_t* row    = packed + v * p_row_bytes;
            const uint32_t* words = reinterpret_cast<const uint32_t*>(row);
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + cb);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

            if (use_i8) {
                #pragma unroll 1
                for (int64_t sb0 = 0; sb0 < n_sb; sb0 += 32) {
                    const int64_t sb = sb0 + lane;
                    if (sb < n_sb) {
                        const uint32_t* wp = words + sb * 3;
                        const uint32_t b0 = __ldg(wp + 0);
                        const uint32_t b1 = __ldg(wp + 1);
                        const uint32_t b2 = __ldg(wp + 2);
                        const int64_t g = sb >> 2;
                        const float w_sc = rad_hs::f16_to_f32(__ldg(scales + g));
                        if (w_sc != 0.0f) {
                            int g0 = 0, g1 = 0, g2 = 0, g3 = 0;
                            int g4 = 0, g5 = 0, g6 = 0, g7 = 0;

                            #pragma unroll
                            for (int q = 0; q < 8; ++q) {
                                const int q4 = decode4_i8(b0 >> (q * 4), b1 >> (q * 4), b2 >> (q * 4));
                                auto rd_x = [&](int b) -> int {
                                    return use_lds_xq
                                        ? s_xq[(b * 8 + q) * n_sb + sb]
                                        : __ldg(x_q4_t + ((m_base + b) * 8 + q) * n_sb + sb);
                                };
                                g0 = __dp4a(q4, rd_x(0), g0);
                                if constexpr (BM >= 4) {
                                    if (1 < m_cnt) g1 = __dp4a(q4, rd_x(1), g1);
                                    if (2 < m_cnt) g2 = __dp4a(q4, rd_x(2), g2);
                                    if (3 < m_cnt) g3 = __dp4a(q4, rd_x(3), g3);
                                }
                                if constexpr (BM >= 8) {
                                    if (4 < m_cnt) g4 = __dp4a(q4, rd_x(4), g4);
                                    if (5 < m_cnt) g5 = __dp4a(q4, rd_x(5), g5);
                                    if (6 < m_cnt) g6 = __dp4a(q4, rd_x(6), g6);
                                    if (7 < m_cnt) g7 = __dp4a(q4, rd_x(7), g7);
                                }
                            }
                            auto rd_sc = [&](int b) -> float {
                                return use_lds_xsc
                                    ? s_xsc[b * n_groups + g]
                                    : __ldg(x_sc + (m_base + b) * n_groups + g);
                            };
                            a0 = fmaf(static_cast<float>(g0), w_sc * rd_sc(0), a0);
                            if constexpr (BM >= 4) {
                                if (1 < m_cnt) a1 = fmaf(static_cast<float>(g1), w_sc * rd_sc(1), a1);
                                if (2 < m_cnt) a2 = fmaf(static_cast<float>(g2), w_sc * rd_sc(2), a2);
                                if (3 < m_cnt) a3 = fmaf(static_cast<float>(g3), w_sc * rd_sc(3), a3);
                            }
                            if constexpr (BM >= 8) {
                                if (4 < m_cnt) a4 = fmaf(static_cast<float>(g4), w_sc * rd_sc(4), a4);
                                if (5 < m_cnt) a5 = fmaf(static_cast<float>(g5), w_sc * rd_sc(5), a5);
                                if (6 < m_cnt) a6 = fmaf(static_cast<float>(g6), w_sc * rd_sc(6), a6);
                                if (7 < m_cnt) a7 = fmaf(static_cast<float>(g7), w_sc * rd_sc(7), a7);
                            }
                        }
                    }
                }
            } else {
                #pragma unroll 1
                for (int64_t g = 0; g < n_groups; ++g) {
                    const float sc = rad_hs::f16_to_f32(__ldg(scales + g));
                    if (sc == 0.0f) continue;
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t* wp = words + (g * 4 + s) * 3;
                        const uint32_t b0 = __ldg(wp + 0);
                        const uint32_t b1 = __ldg(wp + 1);
                        const uint32_t b2 = __ldg(wp + 2);
                        const float wv = rad_hs::centroid_from_bits(
                            (b0 >> lane) & 1u, (b1 >> lane) & 1u, (b2 >> lane) & 1u);
                        const int64_t col = g * 128 + s * 32 + lane;
                        g0 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 0) * x_ld + col), wv, g0);
                        if constexpr (BM >= 4) {
                            if (1 < m_cnt) g1 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 1) * x_ld + col), wv, g1);
                            if (2 < m_cnt) g2 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 2) * x_ld + col), wv, g2);
                            if (3 < m_cnt) g3 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 3) * x_ld + col), wv, g3);
                        }
                        if constexpr (BM >= 8) {
                            if (4 < m_cnt) g4 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 4) * x_ld + col), wv, g4);
                            if (5 < m_cnt) g5 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 5) * x_ld + col), wv, g5);
                            if (6 < m_cnt) g6 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 6) * x_ld + col), wv, g6);
                            if (7 < m_cnt) g7 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 7) * x_ld + col), wv, g7);
                        }
                    }
                    a0 = fmaf(g0, sc, a0);
                    if constexpr (BM >= 4) {
                        if (1 < m_cnt) a1 = fmaf(g1, sc, a1);
                        if (2 < m_cnt) a2 = fmaf(g2, sc, a2);
                        if (3 < m_cnt) a3 = fmaf(g3, sc, a3);
                    }
                    if constexpr (BM >= 8) {
                        if (4 < m_cnt) a4 = fmaf(g4, sc, a4);
                        if (5 < m_cnt) a5 = fmaf(g5, sc, a5);
                        if (6 < m_cnt) a6 = fmaf(g6, sc, a6);
                        if (7 < m_cnt) a7 = fmaf(g7, sc, a7);
                    }
                }
            }

            a0 = warp_sum(a0);
            if constexpr (BM >= 4) {
                if (1 < m_cnt) a1 = warp_sum(a1);
                if (2 < m_cnt) a2 = warp_sum(a2);
                if (3 < m_cnt) a3 = warp_sum(a3);
            }
            if constexpr (BM >= 8) {
                if (4 < m_cnt) a4 = warp_sum(a4);
                if (5 < m_cnt) a5 = warp_sum(a5);
                if (6 < m_cnt) a6 = warp_sum(a6);
                if (7 < m_cnt) a7 = warp_sum(a7);
            }

            if (lane == 0) {
                const int32_t vid = static_cast<int32_t>(v);
                auto try_push = [&](int b, float val) {
                    if (!s_has_tau[b] || rad_hs::better(val, vid, s_tau[b], s_tau_id[b])) {
                        const int32_t pos = atomicAdd(&s_cnt[b], 1);
                        if (pos < Cfg::kCap) {
                            s_val[b][pos] = val;
                            s_idx[b][pos] = vid;
                        }
                    }
                };
                try_push(0, a0);
                if constexpr (BM >= 4) {
                    if (1 < m_cnt) try_push(1, a1);
                    if (2 < m_cnt) try_push(2, a2);
                    if (3 < m_cnt) try_push(3, a3);
                }
                if constexpr (BM >= 8) {
                    if (4 < m_cnt) try_push(4, a4);
                    if (5 < m_cnt) try_push(5, a5);
                    if (6 < m_cnt) try_push(6, a6);
                    if (7 < m_cnt) try_push(7, a7);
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
            const int64_t poff = (m * g_blk + static_cast<int64_t>(blockIdx.x)) * kTopKMax + tid;
            part_val[poff] = s_sort_v[tid];
            part_idx[poff] = s_sort_i[tid];
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void bw_hs_screen_merge_kernel(const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
                               int32_t* __restrict__ out_idx, float* __restrict__ out_val,
                               int64_t out_ld, int64_t M, int32_t topk, int32_t g_blk) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float   s_val[kSortN];
    __shared__ int32_t s_idx[kSortN];

    const int64_t row_base = m * static_cast<int64_t>(g_blk) * kTopKMax;
    s_val[tid] = part_val[row_base + tid];
    s_idx[tid] = part_idx[row_base + tid];
    s_val[tid + 256] = -INFINITY;
    s_idx[tid + 256] = kPadIdx;
    __syncthreads();

    for (int blk = 1; blk < g_blk; ++blk) {
        const int64_t off = row_base + static_cast<int64_t>(blk) * kTopKMax;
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
__global__ __launch_bounds__(256, 4)
void bw_hs_fill_neginf_kernel(float* __restrict__ y, int64_t y_ld, int64_t M, int64_t n_vocab) {
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    if (m >= M || idx >= n_vocab) return;
    float* row = y + m * y_ld;
    if (idx + 4 <= n_vocab && (reinterpret_cast<uintptr_t>(row + idx) & 15u) == 0u) {
        *reinterpret_cast<float4*>(row + idx) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    } else {
        for (int i = 0; i < 4 && idx + i < n_vocab; ++i) row[idx + i] = -INFINITY;
    }
}

template <bool IS_I8_LM>
__global__ __launch_bounds__(256, 4)
void bw_hs_rescore_indexed_kernel(const void* __restrict__ x_data, uint32_t x_dt, int64_t x_ld,
                                  const void* __restrict__ w_raw, uint32_t w_dt, int64_t w_row_bytes,
                                  const int32_t* __restrict__ cand_idx, int64_t cand_ld,
                                  const int32_t* __restrict__ extra_idx, int64_t extra_ld,
                                  float* __restrict__ y, int64_t y_ld,
                                  int64_t M, int64_t n_vocab, int64_t n_embd,
                                  int32_t topk, int32_t n_extra, int64_t vocab_off) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t slot = static_cast<int32_t>(blockIdx.x) * 8 + wid;
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    const int32_t total = topk + n_extra;
    if (m >= M || slot >= total) return;

    const int32_t* crow = cand_idx + m * cand_ld;
    const int32_t* erow = extra_idx ? (extra_idx + m * extra_ld) : nullptr;

    int64_t lid = -1;
    if (slot < topk) {
        lid = static_cast<int64_t>(crow[slot]);
    } else if (erow) {
        const int64_t gid = static_cast<int64_t>(erow[slot - topk]);
        if (gid >= 0) lid = gid - vocab_off;
    }
    if (lid < 0 || lid >= n_vocab) return;

    /* Race-free deduplication across cand_idx and extra_idx. */
    bool dup = false;
    const int32_t lim_c = (slot < topk) ? slot : topk;
    for (int32_t j = lane; j < lim_c; j += 32) {
        if (static_cast<int64_t>(crow[j]) == lid) dup = true;
    }
    if (slot >= topk && erow) {
        const int32_t epos = slot - topk;
        for (int32_t j = lane; j < epos; j += 32) {
            const int64_t gid = static_cast<int64_t>(erow[j]);
            if (gid >= 0 && (gid - vocab_off) == lid) dup = true;
        }
    }
    if (__any_sync(0xffffffffu, dup)) return;

    const int64_t x_off = m * x_ld;
    const uint8_t* wr = static_cast<const uint8_t*>(w_raw) + lid * w_row_bytes;
    float acc = 0.0f;

    if constexpr (IS_I8_LM) {
        const bool aligned4    = ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0u);
        const int8_t* codes    = reinterpret_cast<const int8_t*>(wr);
        const uint32_t* codes4 = aligned4 ? reinterpret_cast<const uint32_t*>(wr) : nullptr;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(wr + n_embd);
        const int64_t n_groups = n_embd / 128;
        #pragma unroll 1
        for (int64_t g = 0; g < n_groups; ++g) {
            const float sc = bw::bf16_to_f32(__ldg(scales + g));
            const int64_t col = g * 128 + lane * 4;
            int8_t c0, c1, c2, c3;
            if (aligned4) {
                const uint32_t c4 = __ldg(codes4 + g * 32 + lane);
                c0 = static_cast<int8_t>(c4 & 0xffu);
                c1 = static_cast<int8_t>((c4 >> 8) & 0xffu);
                c2 = static_cast<int8_t>((c4 >> 16) & 0xffu);
                c3 = static_cast<int8_t>((c4 >> 24) & 0xffu);
            } else {
                c0 = __ldg(codes + col + 0);
                c1 = __ldg(codes + col + 1);
                c2 = __ldg(codes + col + 2);
                c3 = __ldg(codes + col + 3);
            }
            float gsum = ld_x_f32(x_dt, x_data, x_off + col + 0) * static_cast<float>(c0)
                       + ld_x_f32(x_dt, x_data, x_off + col + 1) * static_cast<float>(c1)
                       + ld_x_f32(x_dt, x_data, x_off + col + 2) * static_cast<float>(c2)
                       + ld_x_f32(x_dt, x_data, x_off + col + 3) * static_cast<float>(c3);
            acc = fmaf(gsum, sc, acc);
        }
    } else {
        #pragma unroll 1
        for (int64_t d = lane * 4; d < n_embd; d += 128) {
            acc = fmaf(ld_x_f32(x_dt, x_data, x_off + d + 0), ld_x_f32(w_dt, wr, d + 0), acc);
            acc = fmaf(ld_x_f32(x_dt, x_data, x_off + d + 1), ld_x_f32(w_dt, wr, d + 1), acc);
            acc = fmaf(ld_x_f32(x_dt, x_data, x_off + d + 2), ld_x_f32(w_dt, wr, d + 2), acc);
            acc = fmaf(ld_x_f32(x_dt, x_data, x_off + d + 3), ld_x_f32(w_dt, wr, d + 3), acc);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y[m * y_ld + lid] = acc;
    }
}

struct ScratchLayout {
    int64_t xq_off  = 0;
    int64_t xsc_off = 0;
    int64_t xnf_off = 0;
    int64_t x_total = 0;
    int64_t pv_off  = 0;
    int64_t pi_off  = 0;
    int64_t total   = 0;
};

static inline int64_t align256(int64_t n) { return (n + 255) & ~static_cast<int64_t>(255); }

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
        const int64_t pairs = M * static_cast<int64_t>(kBlocks) * kTopKMax;
        const int64_t pb    = align256(pairs * 4);
        l.pv_off = l.x_total;
        l.pi_off = l.x_total + pb;
        l.total  = l.x_total + 2 * pb;
    }
    return l;
}

static inline bool is_contig(const RadTensor* t) {
    if (!t || t->rank == 0 || t->rank > RAD_MAX_RANK) return false;
    int64_t expect = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        if (t->shape[i] <= 0) return false;
        if (t->shape[i] > 1 && t->stride[i] != expect) return false;
        expect *= t->shape[i];
    }
    return true;
}

static inline bool is_elem_aligned(const void* p, uint32_t dt) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uintptr_t need = (dt == RAD_F32 || dt == RAD_I32) ? 4u :
                           (dt == RAD_BF16 || dt == RAD_F16) ? 2u : 1u;
    return (a & (need - 1u)) == 0u;
}

static inline int64_t row_pitch_2d(const RadTensor* t, int64_t cols, int64_t* out_rows) {
    if (!t || !t->data || cols <= 0) return -1;
    if (t->rank == 2) {
        if (t->shape[1] != cols || t->stride[1] != 1 || t->stride[0] < cols) return -1;
        *out_rows = t->shape[0];
        return t->stride[0];
    }
    if (!is_contig(t)) return -1;
    const int64_t n = rad_tensor_numel(t);
    if (n <= 0 || (n % cols) != 0) return -1;
    *out_rows = n / cols;
    return cols;
}

}  /* namespace bw_hs */

/* ================================================================== C ABI Entry Points */

extern "C" int bw_rad_head_screen_pack_bf16(const RadArgs* a, RadStream s) {
    const RadTensor* w = rad_arg_in(a, 0);
    const RadTensor* p = rad_arg_in(a, 1);
    if (!w || !p) return RAD_E_INVAL;
    if ((w->dtype != RAD_BF16 && w->dtype != RAD_F16 && w->dtype != RAD_F32) || p->dtype != RAD_U8)
        return RAD_E_DTYPE;
    if (!bw_hs::is_contig(w) || !bw_hs::is_contig(p)) return RAD_E_STRIDE;

    const int64_t nv = rad_args_geti_or(a, "n_vocab", w->rank >= 2 ? w->shape[0] : 0);
    const int64_t ne = rad_args_geti_or(a, "n_embd", w->rank >= 2 ? w->shape[1] : 0);
    if (nv <= 0 || ne <= 0 || (ne % rad_hs::kGroupSize) != 0) return RAD_E_SHAPE;
    if (w->rank != 2 || w->shape[0] != nv || w->shape[1] != ne) return RAD_E_SHAPE;
    const int64_t prb = rad_hs::row_bytes(ne);
    if (rad_tensor_numel(w) < nv * ne || rad_tensor_numel(p) < nv * prb) return RAD_E_SHAPE;
    if (!bw_hs::is_elem_aligned(w->data, w->dtype) || !bw::is_aligned16(p->data))
        return RAD_E_STRIDE;

    const int64_t elem_b = (w->dtype == RAD_F32) ? 4 : 2;
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_head_screen_pack_bf16");
    bw_hs::bw_hs_pack_3bit_g128_kernel<false><<<static_cast<unsigned>(nv), 128, 0, cs>>>(
        w->data, w->dtype, static_cast<uint8_t*>(p->data), nv, ne, ne * elem_b, prb);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_head_screen_pack_i8(const RadArgs* a, RadStream s) {
    const RadTensor* w = rad_arg_in(a, 0);
    const RadTensor* p = rad_arg_in(a, 1);
    if (!w || !p) return RAD_E_INVAL;
    if (w->dtype != bw_iqr::BW_DT_I8_LM || p->dtype != RAD_U8) return RAD_E_DTYPE;
    if (!bw_hs::is_contig(w) || !bw_hs::is_contig(p)) return RAD_E_STRIDE;

    const int64_t nv = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t ne = rad_args_geti_or(a, "n_embd", 0);
    if (nv <= 0 || ne <= 0 || (ne % rad_hs::kGroupSize) != 0) return RAD_E_SHAPE;
    const int64_t wrb = bw_iqr::lm_row_bytes(ne);
    if (w->rank != 2 || w->shape[0] != nv || (w->shape[1] != ne && w->shape[1] != wrb))
        return RAD_E_SHAPE;
    const int64_t prb = rad_hs::row_bytes(ne);
    if (rad_tensor_numel(p) < nv * prb) return RAD_E_SHAPE;
    if (!bw::is_aligned16(w->data) || !bw::is_aligned16(p->data)) return RAD_E_STRIDE;

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_head_screen_pack_i8");
    bw_hs::bw_hs_pack_3bit_g128_kernel<true><<<static_cast<unsigned>(nv), 128, 0, cs>>>(
        w->data, w->dtype, static_cast<uint8_t*>(p->data), nv, ne, wrb, prb);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int64_t bw_rad_head_screen_top256_scratch(const RadArgs* a) {
    const int64_t M  = rad_args_geti_or(a, "M", 1);
    const int64_t nv = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t ne = rad_args_geti_or(a, "n_embd", 0);
    return bw_hs::scratch_layout(M, nv, ne).total;
}

extern "C" int bw_rad_head_screen_top256(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* p   = rad_arg_in(a, 1);
    const RadTensor* cid = rad_arg_in(a, 2);
    const RadTensor* cv  = (a && a->n_t > 3 && a->t[3].data) ? &a->t[3] : nullptr;
    if (!x || !p || !cid) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) ||
        p->dtype != RAD_U8 || cid->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (cv && cv->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t nv   = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t ne   = rad_args_geti_or(a, "n_embd", 0);
    const int64_t topk = rad_args_geti_or(a, "k", rad_hs::kDefaultTopK);
    if (nv <= 0 || ne <= 0 || (ne % rad_hs::kGroupSize) != 0 ||
        topk <= 0 || topk > rad_hs::kMaxTopK)
        return RAD_E_SHAPE;

    int64_t M = 0, Mc = 0, Mv = 0;
    const int64_t x_ld = bw_hs::row_pitch_2d(x, ne, &M);
    const int64_t c_ld = bw_hs::row_pitch_2d(cid, topk, &Mc);
    const int64_t v_ld = cv ? bw_hs::row_pitch_2d(cv, topk, &Mv) : c_ld;
    if (x_ld < 0 || c_ld < 0 || v_ld < 0 || (cv && v_ld != c_ld)) return RAD_E_STRIDE;
    if (M <= 0 || Mc < M || (cv && Mv < M)) return RAD_E_SHAPE;
    const int64_t prb = rad_hs::row_bytes(ne);
    if (!bw_hs::is_contig(p)) return RAD_E_STRIDE;
    if (rad_tensor_numel(p) < nv * prb) return RAD_E_SHAPE;
    if (!bw::is_aligned16(p->data) || !bw_hs::is_elem_aligned(x->data, x->dtype) ||
        !bw_hs::is_elem_aligned(cid->data, RAD_I32) ||
        (cv && !bw_hs::is_elem_aligned(cv->data, RAD_F32)))
        return RAD_E_STRIDE;

    const bw_hs::ScratchLayout sl = bw_hs::scratch_layout(M, nv, ne);
    const bool aligned_scr = a->scratch && ((reinterpret_cast<uintptr_t>(a->scratch) & 15u) == 0u);
    const bool i8_ok       = aligned_scr && sl.x_total > 0 && a->scratch_bytes >= sl.x_total;
    const bool merge_ok    = aligned_scr && sl.total > 0 && nv > 4096 && a->scratch_bytes >= sl.total;
    const int32_t g_blk    = merge_ok ? bw_hs::kBlocks : 1;

    uint8_t* scr_base = static_cast<uint8_t*>(a->scratch);
    int32_t*  x_q4_t   = i8_ok ? reinterpret_cast<int32_t*>(scr_base + sl.xq_off) : nullptr;
    float*    x_sc     = i8_ok ? reinterpret_cast<float*>(scr_base + sl.xsc_off) : nullptr;
    uint32_t* x_nf     = i8_ok ? reinterpret_cast<uint32_t*>(scr_base + sl.xnf_off) : nullptr;
    float*    part_val = merge_ok ? reinterpret_cast<float*>(scr_base + sl.pv_off) : nullptr;
    int32_t*  part_idx = merge_ok ? reinterpret_cast<int32_t*>(scr_base + sl.pi_off) : nullptr;

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_head_screen_top256");

    if (i8_ok) {
        bw_hs::bw_hs_quantize_x_i8_kernel<<<static_cast<unsigned>(M), 128, 0, cs>>>(
            x->data, x->dtype, x_ld, x_q4_t, x_sc, x_nf, M, ne);
        const int rc0 = bw::check_cuda(cudaGetLastError());
        if (rc0 != RAD_OK) return rc0;
    }

    if (M == 1) {
        bw_hs::bw_hs_screen_stage1_kernel<1><<<dim3(static_cast<unsigned>(g_blk), 1u), 256, 0, cs>>>(
            x->data, x->dtype, x_ld, x_q4_t, x_sc, x_nf,
            static_cast<const uint8_t*>(p->data), prb,
            static_cast<int32_t*>(cid->data),
            cv ? static_cast<float*>(cv->data) : nullptr, c_ld,
            part_val, part_idx, M, nv, ne, static_cast<int32_t>(topk), g_blk);
    } else if (M <= 4) {
        bw_hs::bw_hs_screen_stage1_kernel<4><<<dim3(static_cast<unsigned>(g_blk), 1u), 256, 0, cs>>>(
            x->data, x->dtype, x_ld, x_q4_t, x_sc, x_nf,
            static_cast<const uint8_t*>(p->data), prb,
            static_cast<int32_t*>(cid->data),
            cv ? static_cast<float*>(cv->data) : nullptr, c_ld,
            part_val, part_idx, M, nv, ne, static_cast<int32_t>(topk), g_blk);
    } else {
        const unsigned gy = static_cast<unsigned>((M + 7) / 8);
        bw_hs::bw_hs_screen_stage1_kernel<8><<<dim3(static_cast<unsigned>(g_blk), gy), 256, 0, cs>>>(
            x->data, x->dtype, x_ld, x_q4_t, x_sc, x_nf,
            static_cast<const uint8_t*>(p->data), prb,
            static_cast<int32_t*>(cid->data),
            cv ? static_cast<float*>(cv->data) : nullptr, c_ld,
            part_val, part_idx, M, nv, ne, static_cast<int32_t>(topk), g_blk);
    }
    const int rc1 = bw::check_cuda(cudaGetLastError());
    if (rc1 != RAD_OK) return rc1;

    if (g_blk > 1) {
        bw_hs::bw_hs_screen_merge_kernel<<<static_cast<unsigned>(M), 256, 0, cs>>>(
            part_val, part_idx,
            static_cast<int32_t*>(cid->data),
            cv ? static_cast<float*>(cv->data) : nullptr, c_ld,
            M, static_cast<int32_t>(topk), g_blk);
        return bw::check_cuda(cudaGetLastError());
    }
    return RAD_OK;
}

template <bool IS_I8_LM>
static int bw_launch_logits_gemm_indexed(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* w   = rad_arg_in(a, 1);
    const RadTensor* cid = rad_arg_in(a, 2);
    const RadTensor* y   = rad_arg_in(a, 3);
    const RadTensor* ex  = (a && a->n_t > 4 && a->t[4].data) ? &a->t[4] : nullptr;
    if (!x || !w || !cid || !y) return RAD_E_INVAL;
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) ||
        cid->dtype != RAD_I32 || y->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if constexpr (IS_I8_LM) {
        if (w->dtype != bw_iqr::BW_DT_I8_LM) return RAD_E_DTYPE;
    } else {
        if (w->dtype != RAD_BF16 && w->dtype != RAD_F16 && w->dtype != RAD_F32)
            return RAD_E_DTYPE;
    }

    const int64_t nv      = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t ne      = rad_args_geti_or(a, "n_embd", 0);
    const int64_t topk    = rad_args_geti_or(a, "k", rad_hs::kDefaultTopK);
    const int64_t voff    = rad_args_geti_or(a, "vocab_off", 0);
    const int64_t n_extra = ex ? rad_args_geti_or(a, "n_extra", 0) : 0;
    if (nv <= 0 || ne <= 0 || (ne % 128) != 0 || topk <= 0 || topk > rad_hs::kMaxTopK ||
        n_extra < 0 || n_extra > 1024 || voff < 0)
        return RAD_E_SHAPE;
    if (ex && n_extra > 0 && ex->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!bw_hs::is_contig(w)) return RAD_E_STRIDE;

    int64_t M = 0, Mc = 0, My = 0, Me = 0;
    const int64_t x_ld = bw_hs::row_pitch_2d(x, ne, &M);
    const int64_t c_ld = bw_hs::row_pitch_2d(cid, topk, &Mc);
    const int64_t y_ld = bw_hs::row_pitch_2d(y, nv, &My);
    const int64_t e_ld = (ex && n_extra > 0) ? bw_hs::row_pitch_2d(ex, n_extra, &Me) : 0;
    if (x_ld < 0 || c_ld < 0 || y_ld < 0 || e_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mc < M || My < M || (ex && n_extra > 0 && Me < M)) return RAD_E_SHAPE;

    const int64_t elem_b = (w->dtype == RAD_F32) ? 4 : 2;
    const int64_t wrb = IS_I8_LM ? bw_iqr::lm_row_bytes(ne) : (ne * elem_b);
    if (w->rank != 2 || w->shape[0] != nv || (w->shape[1] != ne && (!IS_I8_LM || w->shape[1] != wrb)))
        return RAD_E_SHAPE;
    if (!bw_hs::is_elem_aligned(x->data, x->dtype) ||
        !bw_hs::is_elem_aligned(cid->data, RAD_I32) ||
        !bw_hs::is_elem_aligned(y->data, RAD_F32) ||
        (ex && n_extra > 0 && !bw_hs::is_elem_aligned(ex->data, RAD_I32)))
        return RAD_E_STRIDE;
    if constexpr (!IS_I8_LM) {
        if (rad_tensor_numel(w) < nv * ne) return RAD_E_SHAPE;
        if (!bw_hs::is_elem_aligned(w->data, w->dtype)) return RAD_E_STRIDE;
    } else {
        if (!bw::is_aligned16(w->data)) return RAD_E_STRIDE;
    }

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error(IS_I8_LM ? "bw_logits_gemm_indexed_i8" : "bw_logits_gemm_indexed_bf16");

    const unsigned fill_gx = static_cast<unsigned>((nv + 1023) / 1024);
    bw_hs::bw_hs_fill_neginf_kernel<<<dim3(fill_gx, static_cast<unsigned>(M)), 256, 0, cs>>>(
        static_cast<float*>(y->data), y_ld, M, nv);
    const int rc1 = bw::check_cuda(cudaGetLastError());
    if (rc1 != RAD_OK) return rc1;

    const int32_t total = static_cast<int32_t>(topk + n_extra);
    const unsigned res_gx = static_cast<unsigned>((total + 7) / 8);
    bw_hs::bw_hs_rescore_indexed_kernel<IS_I8_LM><<<dim3(res_gx, static_cast<unsigned>(M)), 256, 0, cs>>>(
        x->data, x->dtype, x_ld,
        w->data, w->dtype, wrb,
        static_cast<const int32_t*>(cid->data), c_ld,
        (ex && n_extra > 0) ? static_cast<const int32_t*>(ex->data) : nullptr, e_ld,
        static_cast<float*>(y->data), y_ld,
        M, nv, ne, static_cast<int32_t>(topk), static_cast<int32_t>(n_extra), voff);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_logits_gemm_indexed_bf16(const RadArgs* a, RadStream s) {
    return bw_launch_logits_gemm_indexed<false>(a, s);
}

extern "C" int bw_rad_logits_gemm_indexed_i8(const RadArgs* a, RadStream s) {
    return bw_launch_logits_gemm_indexed<true>(a, s);
}
#endif  /* RAD_OMNI_ONLY */
