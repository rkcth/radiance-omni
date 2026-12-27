/* r4d_head_screen.hip -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * RDNA4 (gfx1201, wave32) HIP kernels for Track A1:
 *   - head_screen_pack_3bit_g128   (BF16 & INT8 lm_row -> 3-bit Lloyd-Max g=128 bit-planar rows)
 *   - head_screen_top256_3bit_g128 (3-bit screen all V rows -> exact Top-K, K <= 256, BM=1/4 reuse)
 *   - logits_gemm_indexed          (fast -inf fill + exact BF16 / INT8 lm_row rescoring of cand_idx
 *                                   + optional global extra_idx shifted by vocab_off)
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

constexpr int     kTopKMax  = 256;
constexpr int     kSortN    = 512;
constexpr int     kBlocks   = 64;
constexpr int32_t kPadIdx   = rad_hs::kPadIdx;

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

    const int tid = (int)threadIdx.x;     /* 0..127 */
    const int s   = tid >> 5;             /* 0..3 sub-block */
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

/* ================================================================== 2. Exact Bitonic Top-256 */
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

/* Stage 1a: scan packed 3-bit rows strided across G_blk blocks, maintaining exact Top-256 per
 * block using tau-thresholded 512-entry bitonic compaction. BM = 1 (M=1) or BM = 4 (M > 1)
 * shares every 3-bit weight load across up to 4 activation rows. */
template <int BM>
__global__ __launch_bounds__(256)
void screen_stage1_kernel(const uint16_t* __restrict__ x_bf16, int64_t x_ld,
                          const uint8_t* __restrict__ packed, int64_t p_row_bytes,
                          int32_t* __restrict__ direct_idx, float* __restrict__ direct_val,
                          int64_t out_ld,
                          float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                          int64_t M, int64_t n_vocab, int64_t n_embd, int32_t topk, int32_t g_blk) {
    const int tid  = (int)threadIdx.x;  /* 0..255 */
    const int wid  = tid >> 5;          /* 0..7 */
    const int lane = tid & 31;          /* 0..31 */
    const int64_t m_base = (int64_t)blockIdx.y * BM;
    const int m_cnt = (int)min((int64_t)BM, M - m_base);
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

    const int64_t v_stride = (int64_t)g_blk * 8;
    for (int64_t v_base = (int64_t)blockIdx.x * 8; v_base < n_vocab; v_base += v_stride) {
        const int64_t v = v_base + wid;
        float acc[BM];
#pragma unroll
        for (int b = 0; b < BM; ++b) acc[b] = 0.0f;

        if (v < n_vocab) {
            const uint8_t* row = packed + v * p_row_bytes;
            const uint32_t* words = reinterpret_cast<const uint32_t*>(row);
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + cb);

            for (int64_t g = 0; g < n_groups; ++g) {
                const uint32_t w_reg = (lane < 12) ? words[g * 12 + lane] : 0u;
                const uint32_t sc_u  = (lane == 12) ? (uint32_t)scales[g] : 0u;
                const float sc = rad_hs::f16_to_f32((uint16_t)__shfl(sc_u, 12));
                if (sc == 0.0f) continue;

                float gacc[BM];
#pragma unroll
                for (int b = 0; b < BM; ++b) gacc[b] = 0.0f;

#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t b0 = __shfl(w_reg, s * 3 + 0);
                    const uint32_t b1 = __shfl(w_reg, s * 3 + 1);
                    const uint32_t b2 = __shfl(w_reg, s * 3 + 2);
                    const float wv = rad_hs::centroid_from_bits(
                        (b0 >> lane) & 1u, (b1 >> lane) & 1u, (b2 >> lane) & 1u);
                    const int64_t col = g * 128 + s * 32 + lane;
#pragma unroll
                    for (int b = 0; b < BM; ++b) {
                        if (b < m_cnt) {
                            const float xv = bf16_to_f32(x_bf16[(m_base + b) * x_ld + col]);
                            gacc[b] = fmaf(xv, wv, gacc[b]);
                        }
                    }
                }
#pragma unroll
                for (int b = 0; b < BM; ++b) {
                    if (b < m_cnt) acc[b] = fmaf(gacc[b], sc, acc[b]);
                }
            }
#pragma unroll
            for (int b = 0; b < BM; ++b) {
                if (b < m_cnt) acc[b] = wave_sum(acc[b]);
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int b = 0; b < BM; ++b) {
                s_wval[b][wid] = (v < n_vocab && b < m_cnt) ? acc[b] : -INFINITY;
                s_widx[b][wid] = (v < n_vocab && b < m_cnt) ? (int32_t)v : kPadIdx;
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
            const int64_t poff = (m * g_blk + (int64_t)blockIdx.x) * kTopKMax + tid;
            part_val[poff] = s_val[b][tid];
            part_idx[poff] = s_idx[b][tid];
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
        const int64_t off = row_base + (int64_t)blk * kTopKMax + tid;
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
        const int8_t* codes = reinterpret_cast<const int8_t*>(wr);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(wr + n_embd);
        const int64_t n_groups = n_embd / 128;
        for (int64_t g = 0; g < n_groups; ++g) {
            const float sc = bf16_to_f32(scales[g]);
            const int64_t col = g * 128 + lane * 4;
            const int8_t c0 = codes[col + 0];
            const int8_t c1 = codes[col + 1];
            const int8_t c2 = codes[col + 2];
            const int8_t c3 = codes[col + 3];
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
    if (M <= 0 || nv <= 4096) return 0;
    const int64_t pairs = M * (int64_t)r4d_hs::kBlocks * r4d_hs::kTopKMax;
    /* float part_val[pairs] aligned to 256B + int32_t part_idx[pairs] */
    const int64_t vb = ((pairs * 4) + 255) & ~(int64_t)255;
    const int64_t ib = ((pairs * 4) + 255) & ~(int64_t)255;
    return vb + ib;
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

    const int64_t pairs = M * (int64_t)r4d_hs::kBlocks * r4d_hs::kTopKMax;
    const int64_t vb = ((pairs * 4) + 255) & ~(int64_t)255;
    const int64_t need = vb + (((pairs * 4) + 255) & ~(int64_t)255);
    const bool scratch_ok = a->scratch && a->scratch_bytes >= need &&
                            (((uintptr_t)a->scratch & 3u) == 0u);
    const int32_t g_blk = (nv > 4096 && scratch_ok) ? r4d_hs::kBlocks : 1;

    float* part_val = (g_blk > 1) ? static_cast<float*>(a->scratch) : nullptr;
    int32_t* part_idx = (g_blk > 1)
                            ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(a->scratch) + vb)
                            : nullptr;

    hipStream_t hs = reinterpret_cast<hipStream_t>(s);
    if (M == 1) {
        R4D_KLAUNCH(R4D_KNAME(r4d_hs::screen_stage1_kernel<1>),
                    dim3((unsigned)g_blk, 1u, 1u), dim3(256u, 1u, 1u), hs,
                    static_cast<const uint16_t*>(x->data), (int64_t)x_ld,
                    static_cast<const uint8_t*>(p->data), prb,
                    static_cast<int32_t*>(cid->data),
                    cv ? static_cast<float*>(cv->data) : nullptr, (int64_t)c_ld,
                    part_val, part_idx, (int64_t)M, nv, ne, (int32_t)topk, g_blk);
    } else {
        const unsigned gy = (unsigned)((M + 3) / 4);
        R4D_KLAUNCH(R4D_KNAME(r4d_hs::screen_stage1_kernel<4>),
                    dim3((unsigned)g_blk, gy, 1u), dim3(256u, 1u, 1u), hs,
                    static_cast<const uint16_t*>(x->data), (int64_t)x_ld,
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
