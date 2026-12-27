/* bw_head_screen.cu -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * NVIDIA Ada Lovelace (sm_89) & Blackwell (sm_120) CUDA kernels for Track A1:
 *   - head_screen_pack_3bit_g128   (BF16 & INT8 lm_row -> 3-bit Lloyd-Max g=128 bit-planar rows)
 *   - head_screen_top256_3bit_g128 (3-bit screen all V rows -> exact Top-K, K <= 256, BM=1/4 reuse)
 *   - logits_gemm_indexed          (fast -inf fill + exact BF16 / INT8 lm_row rescoring of cand_idx
 *                                   + optional global extra_idx shifted by vocab_off)
 *
 * Engineered for 0 B local-memory spills across sm_89 and sm_120 (register-muxed centroids,
 * __launch_bounds__, zero dynamic local arrays).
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
constexpr int     kBlocks  = 64;
constexpr int32_t kPadIdx  = rad_hs::kPadIdx;

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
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

/* ================================================================== 2. Exact Bitonic Top-256 */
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

template <int BM>
__global__ __launch_bounds__(256, 2)
void bw_hs_screen_stage1_kernel(const void* __restrict__ x_data, uint32_t x_dt, int64_t x_ld,
                                const uint8_t* __restrict__ packed, int64_t p_row_bytes,
                                int32_t* __restrict__ direct_idx, float* __restrict__ direct_val,
                                int64_t out_ld,
                                float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                                int64_t M, int64_t n_vocab, int64_t n_embd,
                                int32_t topk, int32_t g_blk) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * BM;
    const int m_cnt = static_cast<int>(min(static_cast<int64_t>(BM), M - m_base));
    if (m_cnt <= 0) return;

    const int64_t n_groups = n_embd / 128;
    const int64_t cb = rad_hs::code_bytes(n_embd);

    __shared__ float   s_val[BM][kSortN];
    __shared__ int32_t s_idx[BM][kSortN];
    __shared__ float   s_wval[BM][8];
    __shared__ int32_t s_widx[BM][8];
    __shared__ int32_t s_cnt[BM];
    __shared__ float   s_tau[BM];
    __shared__ int32_t s_tau_id[BM];
    __shared__ int32_t s_has_tau[BM];

    for (int b = 0; b < BM; ++b) {
        s_val[b][tid]       = -INFINITY;
        s_idx[b][tid]       = kPadIdx;
        s_val[b][tid + 256] = -INFINITY;
        s_idx[b][tid + 256] = kPadIdx;
    }
    if (tid < BM) {
        s_cnt[tid]     = 0;
        s_tau[tid]     = -INFINITY;
        s_tau_id[tid]  = kPadIdx;
        s_has_tau[tid] = 0;
    }
    __syncthreads();

    const int64_t v_stride = static_cast<int64_t>(g_blk) * 8;
    for (int64_t v_base = static_cast<int64_t>(blockIdx.x) * 8; v_base < n_vocab; v_base += v_stride) {
        const int64_t v = v_base + wid;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (v < n_vocab) {
            const uint8_t* row = packed + v * p_row_bytes;
            const uint32_t* words = reinterpret_cast<const uint32_t*>(row);
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + cb);

            #pragma unroll 1
            for (int64_t g = 0; g < n_groups; ++g) {
                const uint32_t w_reg = (lane < 12) ? __ldg(words + g * 12 + lane) : 0u;
                const uint32_t sc_u  = (lane == 12) ? static_cast<uint32_t>(__ldg(scales + g)) : 0u;
                const float sc = rad_hs::f16_to_f32(
                    static_cast<uint16_t>(__shfl_sync(0xffffffffu, sc_u, 12)));
                if (sc == 0.0f) continue;

                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t b0 = __shfl_sync(0xffffffffu, w_reg, s * 3 + 0);
                    const uint32_t b1 = __shfl_sync(0xffffffffu, w_reg, s * 3 + 1);
                    const uint32_t b2 = __shfl_sync(0xffffffffu, w_reg, s * 3 + 2);
                    const float wv = rad_hs::centroid_from_bits(
                        (b0 >> lane) & 1u, (b1 >> lane) & 1u, (b2 >> lane) & 1u);
                    const int64_t col = g * 128 + s * 32 + lane;
                    g0 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 0) * x_ld + col), wv, g0);
                    if constexpr (BM > 1) {
                        if (1 < m_cnt) g1 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 1) * x_ld + col), wv, g1);
                        if (2 < m_cnt) g2 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 2) * x_ld + col), wv, g2);
                        if (3 < m_cnt) g3 = fmaf(ld_x_f32(x_dt, x_data, (m_base + 3) * x_ld + col), wv, g3);
                    }
                }
                acc0 = fmaf(g0, sc, acc0);
                if constexpr (BM > 1) {
                    if (1 < m_cnt) acc1 = fmaf(g1, sc, acc1);
                    if (2 < m_cnt) acc2 = fmaf(g2, sc, acc2);
                    if (3 < m_cnt) acc3 = fmaf(g3, sc, acc3);
                }
            }
            acc0 = warp_sum(acc0);
            if constexpr (BM > 1) {
                if (1 < m_cnt) acc1 = warp_sum(acc1);
                if (2 < m_cnt) acc2 = warp_sum(acc2);
                if (3 < m_cnt) acc3 = warp_sum(acc3);
            }
        }

        if (lane == 0) {
            const int32_t vid = (v < n_vocab) ? static_cast<int32_t>(v) : kPadIdx;
            s_wval[0][wid] = (v < n_vocab) ? acc0 : -INFINITY;
            s_widx[0][wid] = vid;
            if constexpr (BM > 1) {
                s_wval[1][wid] = (v < n_vocab && 1 < m_cnt) ? acc1 : -INFINITY;
                s_widx[1][wid] = (1 < m_cnt) ? vid : kPadIdx;
                s_wval[2][wid] = (v < n_vocab && 2 < m_cnt) ? acc2 : -INFINITY;
                s_widx[2][wid] = (2 < m_cnt) ? vid : kPadIdx;
                s_wval[3][wid] = (v < n_vocab && 3 < m_cnt) ? acc3 : -INFINITY;
                s_widx[3][wid] = (3 < m_cnt) ? vid : kPadIdx;
            }
        }
        __syncthreads();

        for (int b = 0; b < m_cnt; ++b) {
            if (tid == 0) {
                int32_t cnt = s_cnt[b];
                const bool has_t = s_has_tau[b] != 0;
                const float tau = s_tau[b];
                const int32_t tau_id = s_tau_id[b];
                for (int w = 0; w < 8; ++w) {
                    const int32_t id = s_widx[b][w];
                    if (id == kPadIdx) continue;
                    const float sc = s_wval[b][w];
                    if (!has_t || rad_hs::better(sc, id, tau, tau_id)) {
                        s_val[b][cnt] = sc;
                        s_idx[b][cnt] = id;
                        ++cnt;
                    }
                }
                s_cnt[b] = cnt;
            }
            __syncthreads();

            const int32_t cnt = s_cnt[b];
            const bool need_init = (s_has_tau[b] == 0 && cnt >= kTopKMax);
            const bool need_comp = (cnt >= kSortN - 8);
            if (need_init || need_comp) {
                if (tid + 256 >= cnt) {
                    s_val[b][tid + 256] = -INFINITY;
                    s_idx[b][tid + 256] = kPadIdx;
                }
                __syncthreads();
                bitonic_sort_512(s_val[b], s_idx[b], tid);
                if (tid == 0) {
                    s_cnt[b]     = kTopKMax;
                    s_tau[b]     = s_val[b][kTopKMax - 1];
                    s_tau_id[b]  = s_idx[b][kTopKMax - 1];
                    s_has_tau[b] = 1;
                }
                __syncthreads();
            }
        }
    }

    for (int b = 0; b < m_cnt; ++b) {
        const int32_t cnt = s_cnt[b];
        if (tid >= cnt) {
            s_val[b][tid] = -INFINITY;
            s_idx[b][tid] = kPadIdx;
        }
        if (tid + 256 >= cnt) {
            s_val[b][tid + 256] = -INFINITY;
            s_idx[b][tid + 256] = kPadIdx;
        }
        __syncthreads();
        bitonic_sort_512(s_val[b], s_idx[b], tid);

        const int64_t m = m_base + b;
        if (g_blk == 1) {
            if (tid < topk) {
                const int32_t id = s_idx[b][tid];
                direct_idx[m * out_ld + tid] = (id == kPadIdx) ? -1 : id;
                if (direct_val) direct_val[m * out_ld + tid] = (id == kPadIdx) ? -INFINITY : s_val[b][tid];
            }
        } else {
            const int64_t poff = (m * g_blk + static_cast<int64_t>(blockIdx.x)) * kTopKMax + tid;
            part_val[poff] = s_val[b][tid];
            part_idx[poff] = s_idx[b][tid];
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
        const int64_t off = row_base + static_cast<int64_t>(blk) * kTopKMax + tid;
        s_val[tid + 256] = part_val[off];
        s_idx[tid + 256] = part_idx[off];
        __syncthreads();
        bitonic_sort_512(s_val, s_idx, tid);
    }

    if (tid < topk) {
        const int32_t id = s_idx[tid];
        out_idx[m * out_ld + tid] = (id == kPadIdx) ? -1 : id;
        if (out_val) out_val[m * out_ld + tid] = (id == kPadIdx) ? -INFINITY : s_val[tid];
    }
}

/* ================================================================== 3. Indexed Exact Rescoring */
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
        const int8_t* codes = reinterpret_cast<const int8_t*>(wr);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(wr + n_embd);
        const int64_t n_groups = n_embd / 128;
        #pragma unroll 1
        for (int64_t g = 0; g < n_groups; ++g) {
            const float sc = bw::bf16_to_f32(__ldg(scales + g));
            const int64_t col = g * 128 + lane * 4;
            float gsum = ld_x_f32(x_dt, x_data, x_off + col + 0) * static_cast<float>(__ldg(codes + col + 0))
                       + ld_x_f32(x_dt, x_data, x_off + col + 1) * static_cast<float>(__ldg(codes + col + 1))
                       + ld_x_f32(x_dt, x_data, x_off + col + 2) * static_cast<float>(__ldg(codes + col + 2))
                       + ld_x_f32(x_dt, x_data, x_off + col + 3) * static_cast<float>(__ldg(codes + col + 3));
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
    if (M <= 0 || nv <= 4096) return 0;
    const int64_t pairs = M * static_cast<int64_t>(bw_hs::kBlocks) * bw_hs::kTopKMax;
    const int64_t vb = ((pairs * 4) + 255) & ~static_cast<int64_t>(255);
    const int64_t ib = ((pairs * 4) + 255) & ~static_cast<int64_t>(255);
    return vb + ib;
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

    const int64_t pairs = M * static_cast<int64_t>(bw_hs::kBlocks) * bw_hs::kTopKMax;
    const int64_t vb = ((pairs * 4) + 255) & ~static_cast<int64_t>(255);
    const int64_t need = vb + (((pairs * 4) + 255) & ~static_cast<int64_t>(255));
    const bool scratch_ok = a->scratch && a->scratch_bytes >= need &&
                            ((reinterpret_cast<uintptr_t>(a->scratch) & 3u) == 0u);
    const int32_t g_blk = (nv > 4096 && scratch_ok) ? bw_hs::kBlocks : 1;

    float* part_val = (g_blk > 1) ? static_cast<float*>(a->scratch) : nullptr;
    int32_t* part_idx = (g_blk > 1)
                            ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(a->scratch) + vb)
                            : nullptr;

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_head_screen_top256");
    if (M == 1) {
        bw_hs::bw_hs_screen_stage1_kernel<1><<<dim3(static_cast<unsigned>(g_blk), 1u), 256, 0, cs>>>(
            x->data, x->dtype, x_ld,
            static_cast<const uint8_t*>(p->data), prb,
            static_cast<int32_t*>(cid->data),
            cv ? static_cast<float*>(cv->data) : nullptr, c_ld,
            part_val, part_idx, M, nv, ne, static_cast<int32_t>(topk), g_blk);
    } else {
        const unsigned gy = static_cast<unsigned>((M + 3) / 4);
        bw_hs::bw_hs_screen_stage1_kernel<4><<<dim3(static_cast<unsigned>(g_blk), gy), 256, 0, cs>>>(
            x->data, x->dtype, x_ld,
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
