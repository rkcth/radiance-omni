/* bw_mla_qsa.cu -- MLA (mla_project, mla_attn, mla_attn_sparse) and QSA Sparse-KV
 * (qsa_block_key, qsa_score, qsa_select, qsa_tail_store, qsa_work) kernels for Blackwell sm_120.
 *
 * Wave B2B sm_120 Optimizations:
 *   - Batched cuBLASLt Tensor Core path for `bw_mla_project` (absorb & expand, 0-ws Graph-safe).
 *   - Split-KV FlashDecoding + declare-time scratch + 1-barrier double-buffered block dot for
 *     `bw_mla_attn` and `bw_mla_attn_sparse` (3x fewer barriers/key + saturates 188 SMs!).
 *   - SMEM-staged `bw_qsa_select` (single global memory pass for <= 4096 blocks vs 33 passes).
 */
#include "bw_common.cuh"
#include "rad_yarn.h"

#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

extern "C" void* bw_shared_lt_handle(int dev, int allow_create);

namespace {

constexpr int kMlaThreads = 256;
constexpr int kMlaMaxD    = 2048;
constexpr int kMlaMaxR    = 512;
constexpr int kMlaMaxSplits = 32;
constexpr int kQsaMaxN    = 256;
constexpr int kQsaSelectSmemMax = 4096;
constexpr size_t kMaxMlaAlgoCache = 2048;

struct MlaAlgoKey {
    int      dev;
    int      absorb;
    uint32_t alignA, alignB, alignC;
    int64_t  M, h, d, l;
    int64_t  lda, ldb, ldc;
    int64_t  bstrA, bstrB, bstrC;

    bool operator==(const MlaAlgoKey& o) const {
        return dev == o.dev && absorb == o.absorb &&
               alignA == o.alignA && alignB == o.alignB && alignC == o.alignC &&
               M == o.M && h == o.h && d == o.d && l == o.l &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
               bstrA == o.bstrA && bstrB == o.bstrB && bstrC == o.bstrC;
    }
};

struct MlaAlgoKeyHash {
    size_t operator()(const MlaAlgoKey& k) const noexcept {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        mix(static_cast<uint64_t>(k.dev) | (static_cast<uint64_t>(k.absorb) << 8) |
            (static_cast<uint64_t>(k.alignA) << 16) | (static_cast<uint64_t>(k.alignB) << 24) |
            (static_cast<uint64_t>(k.alignC) << 32));
        mix(static_cast<uint64_t>(k.M));   mix(static_cast<uint64_t>(k.h));
        mix(static_cast<uint64_t>(k.d));   mix(static_cast<uint64_t>(k.l));
        mix(static_cast<uint64_t>(k.lda)); mix(static_cast<uint64_t>(k.ldb)); mix(static_cast<uint64_t>(k.ldc));
        mix(static_cast<uint64_t>(k.bstrA)); mix(static_cast<uint64_t>(k.bstrB)); mix(static_cast<uint64_t>(k.bstrC));
        return static_cast<size_t>(h);
    }
};

struct MlaCachedAlgo {
    bool                 found = false;
    cublasLtMatmulAlgo_t algo {};
};

std::mutex g_mla_lt_mu;
std::unordered_map<MlaAlgoKey, MlaCachedAlgo, MlaAlgoKeyHash> g_mla_algo_cache;
std::atomic<uint64_t> g_mla_lt_hits{0};

static inline uint32_t mla_align16(uintptr_t a) {
    if ((a & 15u) == 0u) return 16u;
    if ((a & 7u)  == 0u) return 8u;
    if ((a & 3u)  == 0u) return 4u;
    if ((a & 1u)  == 0u) return 2u;
    return 1u;
}

static inline uint32_t mla_stride_align16(int64_t elems, uint32_t elem_bytes) {
    if (elems == 0) return 16u;
    const uint64_t u = static_cast<uint64_t>(elems < 0 ? -elems : elems) * elem_bytes;
    return mla_align16(static_cast<uintptr_t>(u));
}

/* 1-barrier double-buffered block sum across 256 threads (8 warps). Caller flips buf ^= 1 per step. */
__device__ __forceinline__ float bw_mla_block_sum_1bar(float v, float (&s_w)[2][8], int buf) {
    v = bw::warp_sum_f32(v);
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_w[buf][wid] = v;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[buf][w];
    return tot;
}

static inline int choose_mla_splits(int64_t jobs, int64_t max_len, int64_t dim, int64_t avail_sc) {
    if (avail_sc <= 0 || max_len < 128 || jobs <= 0 || dim <= 0) return 1;
    int64_t want = (384 + jobs - 1) / jobs;
    if (want > kMlaMaxSplits) want = kMlaMaxSplits;
    if (want > max_len / 32)  want = max_len / 32;
    if (want < 2) return 1;
    const int64_t per_split = jobs * (dim + 3) * static_cast<int64_t>(sizeof(float));
    if (per_split <= 0) return 1;
    const int64_t cap = avail_sc / per_split;
    if (cap < 2) return 1;
    return static_cast<int>(std::min<int64_t>(want, cap));
}

__device__ __forceinline__ float bw_round_dt(uint32_t dt, float v) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(bw::f32_to_bf16(v));
    if (dt == RAD_F16)  return bw::f16_to_f32(bw::f32_to_f16(v));
    return v;
}

__device__ __forceinline__ int64_t bw_col0(const bw::TensorView& tv, int64_t i) {
    return (tv.rank >= 2) ? (i * tv.stride[0]) : bw::offlin(tv, i);
}

__device__ __forceinline__ int64_t bw_seq_holding(const void* cu, const bw::TensorView& cuv,
                                                  int64_t n_seq, int64_t m, int64_t none) {
    for (int64_t s = 0; s < n_seq; ++s) {
        const int64_t b0 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s));
        const int64_t b1 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s + 1));
        if (m >= b0 && m < b1) return s;
    }
    return none;
}

static inline void bw_heads_view(RadTensor& t, int64_t h, int64_t width) {
    if (h > 0 && width > 0 && t.rank == 2 && t.shape[1] == h * width) {
        t.rank      = 3;
        t.shape[1]  = h;
        t.shape[2]  = width;
        t.stride[2] = t.stride[1];
        t.stride[1] *= width;
    }
}

static inline bool bw_parse_head_mat(const RadTensor* t, int64_t M, int64_t heads, int64_t dim,
                                     int64_t* rs, int64_t* hs) {
    if (!t || !t->data) return false;
    if (t->rank == 3) {
        if (t->shape[0] < M || t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1]) return false;
        *rs = t->stride[0];
        *hs = t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[0] < M || t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

static inline bool bw_rows_dense(const RadTensor* t) {
    int64_t acc = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return false;
        acc *= t->shape[i];
    }
    return true;
}

static inline int64_t bw_mat_row_stride_qsa(const RadTensor* t, int64_t cols) {
    if (!t || t->rank < 2) return cols;
    int64_t span = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span == cols) return (i > 0) ? t->stride[i - 1] : cols;
        if (span > cols) break;
    }
    return t->stride[t->rank - 2];
}

/* ================================================================== 1. mla_project */

__global__ void bw_mla_project_kernel(const uint16_t* __restrict__ x, int64_t xs0, int64_t xs1, int64_t xs2,
                                      const uint16_t* __restrict__ w, int64_t ws0, int64_t ws1,
                                      uint16_t* __restrict__ y, int64_t ys0, int64_t ys1, int64_t ys2,
                                      int64_t M, int64_t h, int64_t d, int64_t l,
                                      int64_t w_stride, int64_t w_offset, int absorb) {
    const int64_t out_cols = absorb ? l : d;
    const int64_t in_cols  = absorb ? d : l;
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * h * out_cols) return;

    const int64_t col  = widx % out_cols;
    const int64_t tmp  = widx / out_cols;
    const int64_t head = tmp % h;
    const int64_t r    = tmp / h;

    const int64_t xbase = r * xs0 + head * xs1;
    const int64_t wr0   = head * w_stride + w_offset;
    float sum = 0.0f;
    for (int64_t j = lane; j < in_cols; j += 32) {
        const int64_t wr = wr0 + (absorb ? j : col);
        const int64_t wc = absorb ? col : j;
        sum = fmaf(bw::bf16_to_f32(x[xbase + j * xs2]),
                   bw::bf16_to_f32(w[wr * ws0 + wc * ws1]), sum);
    }
    sum = bw::warp_sum_f32(sum);
    if (lane == 0) {
        y[r * ys0 + head * ys1 + col * ys2] = bw::f32_to_bf16(sum);
    }
}

/* ================================================================== 2. mla_attn (+ Split-KV) */

template <int D_ITERS>
__global__ void bw_mla_attn_kernel(const void* q, uint32_t qdt, int64_t qs0, int64_t qs1, int64_t qs2,
                                   const void* kv, uint32_t kvdt, int64_t kv_pages,
                                   int64_t kvs0, int64_t kvs2, int64_t kvs3,
                                   const int32_t* bt, int64_t bt_cols, int64_t bts0, int64_t bts1,
                                   const int32_t* len, int64_t lens0,
                                   void* out, uint32_t odt, int64_t os0, int64_t os1, int64_t os2,
                                   int64_t M, int64_t h, int64_t d, int64_t bs, float scale,
                                   float* partial, int n_splits) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t job = blk / n_splits;
    const int     sp  = static_cast<int>(blk % n_splits);
    if (job >= M * h) return;
    const int64_t r    = job / h;
    const int64_t head = job % h;
    const int     tid  = threadIdx.x;
    const bool    i8   = (kvdt == RAD_I8);

    int64_t live = static_cast<int64_t>(len[r * lens0]);
    const int64_t max_live = bt_cols * bs;
    if (live < 0) live = 0;
    if (live > max_live) live = max_live;

    const int64_t chunk = (live + n_splits - 1) / n_splits;
    const int64_t j_lo  = static_cast<int64_t>(sp) * chunk;
    const int64_t j_hi  = (j_lo + chunk < live) ? (j_lo + chunk) : live;

    float q_reg[D_ITERS];
    float acc[D_ITERS];
    const int64_t qbase = r * qs0 + head * qs1;
#pragma unroll
    for (int i = 0; i < D_ITERS; ++i) {
        const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
        q_reg[i] = (c < d) ? bw::ld_dt(qdt, q, qbase + c * qs2) : 0.0f;
        acc[i]   = 0.0f;
    }

    __shared__ float s_w[2][8];
    int buf = 0;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const int64_t half_d = d / 2;

    for (int64_t j = j_lo; j < j_hi; ++j) {
        const int64_t page = static_cast<int64_t>(bt[r * bts0 + (j / bs) * bts1]);
        if (page < 0 || page >= kv_pages) continue;
        const int64_t base = page * kvs0 + (j % bs) * kvs2;

        float s0 = 1.0f, s1 = 1.0f;
        if (i8) {
            const uint8_t* sp_p = static_cast<const uint8_t*>(kv) + base + d;
            const uint16_t b0 = static_cast<uint16_t>(sp_p[0]) | (static_cast<uint16_t>(sp_p[1]) << 8);
            const uint16_t b1 = static_cast<uint16_t>(sp_p[2]) | (static_cast<uint16_t>(sp_p[3]) << 8);
            s0 = bw::f16_to_f32(b0);
            s1 = bw::f16_to_f32(b1);
        }

        float dot = 0.0f;
        float k_reg[D_ITERS];
#pragma unroll
        for (int i = 0; i < D_ITERS; ++i) {
            const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
            if (c < d) {
                float kv_v;
                if (i8) {
                    kv_v = static_cast<float>(static_cast<const int8_t*>(kv)[base + c]) * (c >= half_d ? s1 : s0);
                } else {
                    kv_v = bw::ld_dt(kvdt, kv, base + c * kvs3);
                }
                k_reg[i] = kv_v;
                dot = fmaf(q_reg[i], kv_v, dot);
            } else {
                k_reg[i] = 0.0f;
            }
        }
        const float sc = bw_mla_block_sum_1bar(dot, s_w, buf) * scale;
        buf ^= 1;
        if (sc == -INFINITY) continue;

        const float m_new = (isnan(m_max) || isnan(sc)) ? NAN : fmaxf(m_max, sc);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(sc - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

#pragma unroll
        for (int i = 0; i < D_ITERS; ++i) {
            acc[i] = fmaf(p_val, k_reg[i], acc[i] * alpha);
        }
    }

    if (n_splits > 1) {
        const int64_t pbase = (job * n_splits + sp) * (d + 3);
#pragma unroll
        for (int i = 0; i < D_ITERS; ++i) {
            const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
            if (c < d) partial[pbase + c] = acc[i];
        }
        if (tid == 0) {
            partial[pbase + d]     = m_max;
            partial[pbase + d + 1] = l_sum;
            partial[pbase + d + 2] = (l_sum > 0.0f || isnan(m_max) || isnan(l_sum)) ? 1.0f : 0.0f;
        }
        return;
    }

    const bool bad = isnan(m_max) || isnan(l_sum);
    const float inv = bad ? NAN : ((l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
    const int64_t obase = r * os0 + head * os1;
#pragma unroll
    for (int i = 0; i < D_ITERS; ++i) {
        const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
        if (c < d) {
            bw::st_dt(odt, out, obase + c * os2, bad ? NAN : (acc[i] * inv));
        }
    }
}

__global__ void bw_mla_combine_kernel(const float* __restrict__ partial,
                                      const void* sinks, uint32_t sk_dt, int64_t sk_ds,
                                      void* out, uint32_t odt, int64_t os0, int64_t os1, int64_t os2,
                                      int64_t M, int64_t h, int64_t d, int n_splits) {
    const int64_t job = static_cast<int64_t>(blockIdx.x);
    if (job >= M * h) return;
    const int64_t r    = job / h;
    const int64_t head = job % h;
    const int     tid  = threadIdx.x;
    const int64_t stride = d + 3;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    bool  any_valid = false;
    bool  bad = false;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int64_t pbase = (job * n_splits + sp) * stride;
        const float ms = partial[pbase + d];
        const float ls = partial[pbase + d + 1];
        const float av = partial[pbase + d + 2];
        if (av > 0.0f) any_valid = true;
        if (isnan(ms) || isnan(ls)) { bad = true; continue; }
        if (ls <= 0.0f) continue;
        const float m_new = fmaxf(m_max, ms);
        const float a0 = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float a1 = expf(ms - m_new);
        l_sum = l_sum * a0 + ls * a1;
        m_max = m_new;
    }

    float sk_alpha = 1.0f;
    if (any_valid && sinks) {
        const float sk = bw::ld_dt(sk_dt, sinks, head * sk_ds);
        if (isnan(sk)) {
            bad = true;
        } else if (sk > -INFINITY && !bad) {
            const float m_new = fmaxf(m_max, sk);
            const float a0 = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            l_sum = l_sum * a0 + expf(sk - m_new);
            sk_alpha = a0;
            m_max = m_new;
        }
    }
    if (any_valid && (isnan(m_max) || isnan(l_sum))) bad = true;
    const float inv = bad ? NAN : ((any_valid && l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
    const int64_t obase = r * os0 + head * os1;

    for (int64_t c = tid; c < d; c += kMlaThreads) {
        float acc = 0.0f;
        if (any_valid && !bad && l_sum > 0.0f) {
            float m_cur = -INFINITY;
            for (int sp = 0; sp < n_splits; ++sp) {
                const int64_t pbase = (job * n_splits + sp) * stride;
                const float ms = partial[pbase + d];
                const float ls = partial[pbase + d + 1];
                if (ls <= 0.0f || isnan(ms) || isnan(ls)) continue;
                const float m_new = fmaxf(m_cur, ms);
                const float a0 = (m_cur == -INFINITY) ? 0.0f : expf(m_cur - m_new);
                const float a1 = expf(ms - m_new);
                acc = acc * a0 + partial[pbase + c] * a1;
                m_cur = m_new;
            }
            acc = (acc * sk_alpha) * inv;
        }
        bw::st_dt(odt, out, obase + c * os2, bad ? NAN : (any_valid ? acc : 0.0f));
    }
}

/* ================================================================== 3. mla_attn_sparse (+ Split-KV) */

template <int L_ITERS, int R_ITERS>
__global__ void bw_mla_attn_sparse_kernel(const void* q, uint32_t qdt, int64_t q_rs, int64_t q_hs,
                                          const void* qr, int64_t qr_rs, int64_t qr_hs,
                                          const void* kv, uint32_t kvdt, int64_t kv_ps, int64_t kv_ts,
                                          const int32_t* slots, int64_t sl_rs, int64_t sl_cs,
                                          const int32_t* len, int64_t ln_ds,
                                          const void* sinks, uint32_t sk_dt, int64_t sk_ds,
                                          void* out, int64_t o_rs, int64_t o_hs,
                                          int64_t M, int64_t heads, int64_t L, int64_t R,
                                          int64_t bs, int64_t max_slots, int64_t max_sel, float scale,
                                          float* partial, int n_splits) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t rh  = blk / n_splits;
    const int     sp  = static_cast<int>(blk % n_splits);
    if (rh >= M * heads) return;
    const int64_t r   = rh / heads;
    const int64_t h   = rh % heads;
    const int     tid = threadIdx.x;

    int64_t live = static_cast<int64_t>(len[r * ln_ds]);
    if (live < 0) live = 0;
    if (live > max_sel) live = max_sel;

    const int64_t chunk = (live + n_splits - 1) / n_splits;
    const int64_t k_lo  = static_cast<int64_t>(sp) * chunk;
    const int64_t k_hi  = (k_lo + chunk < live) ? (k_lo + chunk) : live;

    float q_reg[L_ITERS];
    float acc[L_ITERS];
    const int64_t qbase = r * q_rs + h * q_hs;
#pragma unroll
    for (int i = 0; i < L_ITERS; ++i) {
        const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
        q_reg[i] = (c < L) ? bw::ld_dt(qdt, q, qbase + c) : 0.0f;
        acc[i]   = 0.0f;
    }

    float qr_reg[R_ITERS > 0 ? R_ITERS : 1];
    const int64_t rbase = r * qr_rs + h * qr_hs;
    if constexpr (R_ITERS > 0) {
#pragma unroll
        for (int i = 0; i < R_ITERS; ++i) {
            const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
            qr_reg[i] = (c < R) ? bw::ld_dt(qdt, qr, rbase + c) : 0.0f;
        }
    }

    __shared__ float s_w[2][8];
    int buf = 0;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    int   any_valid = 0;

    for (int64_t k = k_lo; k < k_hi; ++k) {
        const int64_t sl = static_cast<int64_t>(slots[r * sl_rs + k * sl_cs]);
        if (sl < 0 || sl >= max_slots) continue;
        any_valid = 1;
        const int64_t kb = (sl / bs) * kv_ps + (sl % bs) * kv_ts;

        float dot = 0.0f;
        float k_reg[L_ITERS];
#pragma unroll
        for (int i = 0; i < L_ITERS; ++i) {
            const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
            if (c < L) {
                const float kv_v = bw::ld_dt(kvdt, kv, kb + c);
                k_reg[i] = kv_v;
                dot = fmaf(q_reg[i], kv_v, dot);
            } else {
                k_reg[i] = 0.0f;
            }
        }
        if constexpr (R_ITERS > 0) {
#pragma unroll
            for (int i = 0; i < R_ITERS; ++i) {
                const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
                if (c < R) {
                    dot = fmaf(qr_reg[i], bw::ld_dt(kvdt, kv, kb + L + c), dot);
                }
            }
        }
        const float sc = bw_mla_block_sum_1bar(dot, s_w, buf) * scale;
        buf ^= 1;
        if (sc == -INFINITY) continue;

        const float m_new = (isnan(m_max) || isnan(sc)) ? NAN : fmaxf(m_max, sc);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(sc - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;
#pragma unroll
        for (int i = 0; i < L_ITERS; ++i) {
            acc[i] = fmaf(p_val, k_reg[i], acc[i] * alpha);
        }
    }

    if (n_splits > 1) {
        const int64_t pbase = (rh * n_splits + sp) * (L + 3);
#pragma unroll
        for (int i = 0; i < L_ITERS; ++i) {
            const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
            if (c < L) partial[pbase + c] = acc[i];
        }
        if (tid == 0) {
            partial[pbase + L]     = m_max;
            partial[pbase + L + 1] = l_sum;
            partial[pbase + L + 2] = any_valid ? 1.0f : 0.0f;
        }
        return;
    }

    if (any_valid && sinks) {
        const float sk = bw::ld_dt(sk_dt, sinks, h * sk_ds);
        if (isnan(sk)) {
            m_max = NAN;
            l_sum = NAN;
        } else if (sk > -INFINITY) {
            const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            l_sum = l_sum * alpha + expf(sk - m_new);
            m_max = m_new;
#pragma unroll
            for (int i = 0; i < L_ITERS; ++i) acc[i] *= alpha;
        }
    }

    const bool bad = any_valid && (isnan(m_max) || isnan(l_sum));
    const float inv = bad ? NAN : ((any_valid && l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
    const int64_t obase = r * o_rs + h * o_hs;
#pragma unroll
    for (int i = 0; i < L_ITERS; ++i) {
        const int64_t c = static_cast<int64_t>(i) * kMlaThreads + tid;
        if (c < L) {
            bw::st_dt(qdt, out, obase + c, bad ? NAN : (any_valid ? (acc[i] * inv) : 0.0f));
        }
    }
}

template <int L_ITERS>
int launch_mla_sparse_l(unsigned grid, cudaStream_t cs,
                        const void* q, uint32_t qdt, int64_t q_rs, int64_t q_hs,
                        const void* qr, int64_t qr_rs, int64_t qr_hs,
                        const void* kv, uint32_t kvdt, int64_t kv_ps, int64_t kv_ts,
                        const int32_t* slots, int64_t sl_rs, int64_t sl_cs,
                        const int32_t* len, int64_t ln_ds,
                        const void* sinks, uint32_t sk_dt, int64_t sk_ds,
                        void* out, int64_t o_rs, int64_t o_hs,
                        int64_t M, int64_t heads, int64_t L, int64_t R,
                        int64_t bs, int64_t max_slots, int64_t max_sel, float scale,
                        float* partial, int n_splits) {
    if (R <= 0) {
        bw_mla_attn_sparse_kernel<L_ITERS, 0><<<grid, kMlaThreads, 0, cs>>>(
            q, qdt, q_rs, q_hs, qr, qr_rs, qr_hs, kv, kvdt, kv_ps, kv_ts,
            slots, sl_rs, sl_cs, len, ln_ds, sinks, sk_dt, sk_ds, out, o_rs, o_hs,
            M, heads, L, R, bs, max_slots, max_sel, scale, partial, n_splits);
    } else if (R <= 256) {
        bw_mla_attn_sparse_kernel<L_ITERS, 1><<<grid, kMlaThreads, 0, cs>>>(
            q, qdt, q_rs, q_hs, qr, qr_rs, qr_hs, kv, kvdt, kv_ps, kv_ts,
            slots, sl_rs, sl_cs, len, ln_ds, sinks, sk_dt, sk_ds, out, o_rs, o_hs,
            M, heads, L, R, bs, max_slots, max_sel, scale, partial, n_splits);
    } else {
        bw_mla_attn_sparse_kernel<L_ITERS, 2><<<grid, kMlaThreads, 0, cs>>>(
            q, qdt, q_rs, q_hs, qr, qr_rs, qr_hs, kv, kvdt, kv_ps, kv_ts,
            slots, sl_rs, sl_cs, len, ln_ds, sinks, sk_dt, sk_ds, out, o_rs, o_hs,
            M, heads, L, R, bs, max_slots, max_sel, scale, partial, n_splits);
    }
    const int rc = bw::check_cuda(cudaGetLastError());
    if (rc != RAD_OK || n_splits <= 1) return rc;
    bw_mla_combine_kernel<<<static_cast<unsigned>(M * heads), kMlaThreads, 0, cs>>>(
        partial, sinks, sk_dt, sk_ds, out, qdt, o_rs, o_hs, 1, M, heads, L, n_splits);
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== 4. qsa_block_key */

struct QsaRopeHost {
    float   inv[kQsaMaxN / 2];
    uint8_t comp[kQsaMaxN / 2];
    float   mag;
};

__global__ void bw_qsa_block_key_kernel(const void* k, bw::TensorView kv,
                                        const void* w, bw::TensorView wv,
                                        const void* page, bw::TensorView pgv,
                                        const void* pos, bw::TensorView pov,
                                        void* out, bw::TensorView ov,
                                        int64_t M, int64_t n, int64_t ratio,
                                        int64_t rot, int64_t pos0, int pos2, int64_t pos_cols,
                                        int mc, float eps, float wadd, float rscale,
                                        QsaRopeHost rf) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= M) return;
    const int tid = threadIdx.x;

    const int64_t orow = page ? bw::ld_int(pgv.dtype, page, bw::offlin(pgv, b)) : b;
    if (orow < 0 || orow >= ov.shape[0]) return;

    __shared__ float  s_y[kQsaMaxN];
    __shared__ double s_ss[4];

    double local_ss = 0.0;
    for (int64_t t = tid; t < n; t += 128) {
        float acc = 0.0f;
        for (int64_t j = 0; j < ratio; ++j) {
            acc += bw::ld_dt(kv.dtype, k, bw::offlin(kv, (b * ratio + j) * n + t));
        }
        const float xm = bw_round_dt(kv.dtype, acc / static_cast<float>(ratio));
        s_y[t] = xm;
        local_ss += static_cast<double>(xm) * static_cast<double>(xm);
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_ss += __shfl_xor_sync(0xFFFFFFFFu, local_ss, off);
    }
    if ((tid & 31) == 0) s_ss[tid >> 5] = local_ss;
    __syncthreads();
    if (tid == 0) {
        s_ss[0] = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
    }
    __syncthreads();

    const float inv_rms = 1.0f / sqrtf(static_cast<float>(s_ss[0] / static_cast<double>(n)) + eps);
    for (int64_t t = tid; t < n; t += 128) {
        s_y[t] = s_y[t] * inv_rms * (wadd + bw::ld_dt(wv.dtype, w, bw::offlin(wv, t)));
    }
    __syncthreads();

    const int64_t half = rot / 2;
    if (half > 0) {
        float p[3] = { 0.0f, 0.0f, 0.0f };
        const float rdiv = (rscale != 0.0f) ? rscale : 1.0f;
        for (int c = 0; c < (mc ? 3 : 1); ++c) {
            const int64_t bp = !pos ? (pos0 + b * ratio)
                : bw::ld_int(pov.dtype, pos, bw::offlin(pov, pos2 ? (b * pos_cols + c) : b));
            p[c] = static_cast<float>(bp) / rdiv;
        }
        for (int64_t i = tid; i < half; i += 128) {
            const float ang = p[rf.comp[i]] * rf.inv[i];
            const float cv  = cosf(ang) * rf.mag;
            const float sv  = sinf(ang) * rf.mag;
            const float x0  = s_y[i];
            const float x1  = s_y[half + i];
            s_y[i]        = x0 * cv - x1 * sv;
            s_y[half + i] = x0 * sv + x1 * cv;
        }
        __syncthreads();
    }

    for (int64_t t = tid; t < n; t += 128) {
        bw::st_dt(ov.dtype, out, bw::offlin(ov, orow * n + t), s_y[t]);
    }
}

/* ================================================================== 5. qsa_score */

__global__ void bw_qsa_score_kernel(const void* q, uint32_t qdt, int64_t q_rs, int64_t q_cs,
                                    const void* bk, uint32_t bkdt, int64_t pg_rs, int64_t pages,
                                    const void* bt, bw::TensorView btv,
                                    const void* cu, bw::TensorView cuv,
                                    const void* nc, bw::TensorView ncv,
                                    void* o, bw::TensorView ov,
                                    int64_t M, int64_t nb, int64_t n_seq,
                                    int64_t heads, int64_t n, float inv_rn) {
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * nb) return;
    const int64_t m = widx / nb;
    const int64_t b = widx % nb;

    const int64_t s = bw_seq_holding(cu, cuv, n_seq, m, -1);
    if (s < 0) return;
    int64_t nbs = bw::ld_int(ncv.dtype, nc, bw::offlin(ncv, s));
    if (nbs > nb) nbs = nb;
    if (b >= nbs) return;

    const int64_t pg = bw::ld_int(btv.dtype, bt, s * btv.stride[0] + b * btv.stride[1]);
    if (pg < 0 || pg >= pages) {
        if (lane == 0) bw::st_dt(ov.dtype, o, m * ov.stride[0] + b * ov.stride[1], -INFINITY);
        return;
    }

    float sum = 0.0f;
    for (int64_t h = 0; h < heads; ++h) {
        float d = 0.0f;
        for (int64_t i = lane; i < n; i += 32) {
            d = fmaf(bw::ld_dt(qdt, q, m * q_rs + (h * n + i) * q_cs),
                     bw::ld_dt(bkdt, bk, pg * pg_rs + i), d);
        }
        d = bw::warp_sum_f32(d);
        if (lane == 0) sum += fmaxf(d, 0.0f);
    }
    if (lane == 0) {
        bw::st_dt(ov.dtype, o, m * ov.stride[0] + b * ov.stride[1], sum * inv_rn);
    }
}

/* ================================================================== 6. qsa_select */

__device__ __forceinline__ uint32_t bw_f32_to_ord(float v) {
    if (v == 0.0f) v = 0.0f;  /* canonicalize -0.0f to +0.0f */
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float bw_ord_to_f32(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ int bw_block_sum_i32(int val) {
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    __shared__ int s_w[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_w[wid] = val;
    __syncthreads();
    if (wid == 0) {
        int v = (lane < 8) ? s_w[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_w[0] = v;
    }
    __syncthreads();
    const int res = s_w[0];
    __syncthreads();
    return res;
}

/* 1 block of 256 threads per row m: exact 32-bit radix binary search for topk-th largest live score,
 * zero dynamic allocation, exact ascending-block-order tie breaking matching ref_qsa_select. */
__global__ void bw_qsa_select_kernel(const void* sc, bw::TensorView scv,
                                     const void* bt, bw::TensorView btv,
                                     const void* nc, bw::TensorView ncv,
                                     const void* po, bw::TensorView pov,
                                     const void* cu, bw::TensorView cuv,
                                     void* se, bw::TensorView sev,
                                     void* ns, bw::TensorView nsv,
                                     void* su, bw::TensorView suv,
                                     int64_t M, int64_t nb, int64_t n_seq,
                                     int64_t topk, int64_t ratio, int sgn) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;

    const int64_t s = bw_seq_holding(cu, cuv, n_seq, m, 0);
    const int64_t p = bw::ld_int(pov.dtype, po, bw::offlin(pov, m));
    int64_t n = bw::ld_int(ncv.dtype, nc, bw::offlin(ncv, s));
    if (n > nb) n = nb;
    const int64_t pblk = (p + 1) / ratio;
    if (n > pblk) n = pblk;
    if (n < 0) n = 0;

    __shared__ float   s_sc[kQsaSelectSmemMax];
    __shared__ int32_t s_pg[kQsaSelectSmemMax];
    const bool use_smem = (n <= kQsaSelectSmemMax);

    auto load_global = [&](int64_t b, float& out_v, int32_t& out_pg) -> bool {
        const int64_t pg = bw::ld_int(btv.dtype, bt, s * btv.stride[0] + b * btv.stride[1]);
        if (pg < 0) return false;
        const float v = bw::ld_dt(scv.dtype, sc, m * scv.stride[0] + b * scv.stride[1]);
        if (sgn) {
            if (!isfinite(v)) return false;
            out_v = (v == 0.0f) ? 0.0f : v;
        } else {
            if (!(v > -1e30f)) return false;
            out_v = (v > 0.0f) ? v : 0.0f;
        }
        out_pg = static_cast<int32_t>(pg);
        return true;
    };

    /* Single coalesced global read into SMEM when n <= 4096 (eliminates 32 global passes!). */
    int l_cnt = 0;
    if (use_smem) {
        for (int64_t b = tid; b < n; b += 256) {
            float v = 0.0f;
            int32_t pg = -1;
            if (load_global(b, v, pg)) {
                s_sc[b] = v;
                s_pg[b] = pg;
                ++l_cnt;
            } else {
                s_pg[b] = -1;
            }
        }
        __syncthreads();
    } else {
        for (int64_t b = tid; b < n; b += 256) {
            float tmp = 0.0f;
            int32_t pg = -1;
            if (load_global(b, tmp, pg)) ++l_cnt;
        }
    }
    const int live_total = bw_block_sum_i32(l_cnt);

    auto is_live_val = [&](int64_t b, float& out_v, int32_t& out_pg) -> bool {
        if (use_smem) {
            const int32_t pg = s_pg[b];
            if (pg < 0) return false;
            out_pg = pg;
            out_v  = s_sc[b];
            return true;
        }
        return load_global(b, out_v, out_pg);
    };

    uint32_t thr_ord = 0u;
    if (live_total > static_cast<int>(topk)) {
        uint64_t lo = 0ull, hi = 0xFFFFFFFFull;
        for (int it = 0; it < 32; ++it) {
            const uint32_t mid = static_cast<uint32_t>((lo + hi + 1ull) >> 1);
            int ge = 0;
            for (int64_t b = tid; b < n; b += 256) {
                float v = 0.0f;
                int32_t pg = -1;
                if (is_live_val(b, v, pg) && bw_f32_to_ord(v) >= mid) ++ge;
            }
            const int ge_tot = bw_block_sum_i32(ge);
            if (ge_tot >= static_cast<int>(topk)) lo = mid;
            else                                  hi = static_cast<uint64_t>(mid) - 1ull;
        }
        thr_ord = static_cast<uint32_t>(lo);
    }

    if (tid == 0) {
        const int64_t o_rs = sev.stride[0], o_cs = sev.stride[1];
        int64_t out = 0;
        if (live_total <= static_cast<int>(topk)) {
            for (int64_t b = 0; b < n; ++b) {
                float v = 0.0f;
                int32_t pg = -1;
                if (!is_live_val(b, v, pg)) continue;
                bw::st_int(sev.dtype, se, m * o_rs + (out++) * o_cs, pg);
            }
        } else {
            const float thr = bw_ord_to_f32(thr_ord);
            for (int64_t b = 0; b < n && out < topk; ++b) {
                float v = 0.0f;
                int32_t pg = -1;
                if (is_live_val(b, v, pg) && v > thr) {
                    bw::st_int(sev.dtype, se, m * o_rs + (out++) * o_cs, pg);
                }
            }
            for (int64_t b = 0; b < n && out < topk; ++b) {
                float v = 0.0f;
                int32_t pg = -1;
                if (is_live_val(b, v, pg) && v == thr) {
                    bw::st_int(sev.dtype, se, m * o_rs + (out++) * o_cs, pg);
                }
            }
        }
        if (p >= 0 && n < nb && ((p + 1) % ratio) != 0) {
            const int64_t part = bw::ld_int(btv.dtype, bt, s * btv.stride[0] + n * btv.stride[1]);
            if (part >= 0) bw::st_int(sev.dtype, se, m * o_rs + (out++) * o_cs, part);
        }
        for (int64_t i = out; i <= topk; ++i) {
            bw::st_int(sev.dtype, se, m * o_rs + i * o_cs, -1);
        }
        bw::st_int(nsv.dtype, ns, bw::offlin(nsv, m), out);
        bw::st_int(suv.dtype, su, bw::offlin(suv, m),
                   (out == 0) ? 0 : ((out - 1) * ratio + (p % ratio) + 1));
    }
}

/* ================================================================== 7. qsa_tail_store */

/* 1 thread per (seq, dim): processes the last `ring` rows of seq in ascending order (race-free). */
__global__ void bw_qsa_tail_store_kernel(const void* k, bw::TensorView kv,
                                         const void* po, bw::TensorView pov,
                                         const void* cu, bw::TensorView cuv,
                                         void* st, bw::TensorView stv,
                                         const void* sx, bw::TensorView sxv,
                                         int64_t T, int64_t n_seq, int64_t slots,
                                         int64_t n, int64_t ring) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_seq * n) return;
    const int64_t s = idx / n;
    const int64_t d = idx % n;

    const int64_t si = bw::ld_int(sxv.dtype, sx, bw_col0(sxv, s));
    if (si < 0 || si >= slots) return;
    const int64_t t0 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s));
    const int64_t t1 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s + 1));
    if (t1 <= t0 || t0 < 0 || t1 > T) return;

    int64_t beg = t1 - ring;
    if (beg < t0) beg = t0;
    for (int64_t t = beg; t < t1; ++t) {
        const int64_t p = bw::ld_int(pov.dtype, po, bw::offlin(pov, t));
        if (p < 0) continue;
        const int64_t row = p % ring;
        const int64_t db  = si * stv.stride[0] + row * stv.stride[2];
        const float   val = bw::ld_dt(kv.dtype, k, t * kv.stride[0] + d * kv.stride[1]);
        bw::st_dt(stv.dtype, st, db + d * stv.stride[3], val);
    }
}

/* ================================================================== 8. qsa_work */

__global__ void bw_qsa_work_kernel(const void* k, bw::TensorView kv,
                                   const void* po, bw::TensorView pov,
                                   const void* cu, bw::TensorView cuv,
                                   const void* tl, bw::TensorView tlv,
                                   const void* sx, bw::TensorView sxv,
                                   const void* bt, bw::TensorView btv,
                                   const void* rp, bw::TensorView rpv,
                                   void* stg, bw::TensorView stgv,
                                   void* pg, bw::TensorView pgv,
                                   void* bp, bw::TensorView bpv,
                                   void* nc, bw::TensorView ncv,
                                   int64_t T, int64_t n_seq, int64_t slots,
                                   int64_t mw, int64_t n, int64_t ratio, int64_t ring,
                                   int64_t bstep) {
    const int64_t w   = static_cast<int64_t>(blockIdx.x);
    const int     tid = threadIdx.x;
    if (w >= mw) return;

    /* Block 0 writes nc[0..n_seq-1]. */
    if (w == 0) {
        for (int64_t s = tid; s < n_seq; s += blockDim.x) {
            const int64_t t0 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s));
            const int64_t t1 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s + 1));
            int64_t c = 0;
            if (t1 > t0 && t0 >= 0 && t1 <= T) {
                const int64_t lp = bw::ld_int(pov.dtype, po, bw::offlin(pov, t1 - 1));
                c = (lp >= 0) ? ((lp + 1) / ratio) : 0;
            }
            bw::st_int(ncv.dtype, nc, bw::offlin(ncv, s), c);
        }
    }

    /* Locate (s, b) for work item w. */
    int64_t found_s = -1, found_b = -1, found_t0 = 0, found_p0 = 0;
    int64_t acc_w = 0;
    for (int64_t s = 0; s < n_seq; ++s) {
        const int64_t t0 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s));
        const int64_t t1 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s + 1));
        if (t1 <= t0 || t0 < 0 || t1 > T) continue;
        const int64_t p0  = bw::ld_int(pov.dtype, po, bw::offlin(pov, t0));
        const int64_t p1  = bw::ld_int(pov.dtype, po, bw::offlin(pov, t1 - 1));
        if (p0 < 0 || p1 < 0) continue;
        const int64_t b0  = p0 / ratio;
        const int64_t b1  = (p1 + 1) / ratio - 1;
        const int64_t cnt = (b1 >= b0) ? (b1 - b0 + 1) : 0;
        if (w < acc_w + cnt) {
            found_s  = s;
            found_b  = b0 + (w - acc_w);
            found_t0 = t0;
            found_p0 = p0;
            break;
        }
        acc_w += cnt;
    }

    const int ncomp = rp ? 3 : 1;
    auto bpos_off = [&](int c) -> int64_t {
        return (bpv.rank == 2) ? (w * bstep + c) : bw::offlin(bpv, w);
    };

    if (found_s < 0) {
        if (tid == 0) {
            bw::st_int(pgv.dtype, pg, bw::offlin(pgv, w), -1);
            for (int c = 0; c < ncomp; ++c) bw::st_int(bpv.dtype, bp, bpos_off(c), 0);
        }
        return;
    }

    const int64_t si = bw::ld_int(sxv.dtype, sx, bw_col0(sxv, found_s));
    const int64_t f  = found_b * ratio;
    if (tid == 0) {
        const int64_t pval = (si < 0 || si >= slots || found_b < 0 || found_b >= btv.shape[1]) ? -1
            : bw::ld_int(btv.dtype, bt, found_s * btv.stride[0] + found_b * btv.stride[1]);
        bw::st_int(pgv.dtype, pg, bw::offlin(pgv, w), pval);
        if (!rp) {
            bw::st_int(bpv.dtype, bp, bpos_off(0), f);
        } else {
            const int64_t rs = rpv.stride[0], rc = rpv.stride[1];
            const int64_t rp0 = (found_t0 >= 0 && found_t0 < T)
                ? bw::ld_int(rpv.dtype, rp, found_t0 * rc) : 0;
            for (int c = 0; c < 3; ++c) {
                int64_t v = f + (rp0 - found_p0);
                if (f >= found_p0) {
                    const int64_t ridx = found_t0 + (f - found_p0);
                    v = (ridx >= 0 && ridx < T) ? bw::ld_int(rpv.dtype, rp, c * rs + ridx * rc) : 0;
                }
                bw::st_int(bpv.dtype, bp, bpos_off(c), v);
            }
        }
    }

    if (si < 0 || si >= slots) return;
    const int64_t total_el = ratio * n;
    for (int64_t idx = tid; idx < total_el; idx += blockDim.x) {
        const int64_t i = idx / n;
        const int64_t d = idx % n;
        const int64_t q = f + i;
        float val = 0.0f;
        if (q >= found_p0) {
            const int64_t row = found_t0 + (q - found_p0);
            if (row >= 0 && row < T) {
                val = bw::ld_dt(kv.dtype, k, row * kv.stride[0] + d * kv.stride[1]);
            }
        } else if (q >= 0) {
            val = bw::ld_dt(tlv.dtype, tl,
                            si * tlv.stride[0] + (q % ring) * tlv.stride[2] + d * tlv.stride[3]);
        }
        const int64_t db = (w * ratio + i) * stgv.stride[0];
        bw::st_dt(stgv.dtype, stg, db + d * stgv.stride[1], val);
    }
}

/* Parse space-separated positive integers (sections) for qsa_block_key. */
static int bw_parse_sections(const RadArgs* a, int64_t* out, int cap) {
    const char* s = rad_args_gets_or(a, "sections", nullptr);
    if (!s || !*s) return 0;
    int n = 0;
    const char* p = s;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') ++p;
        if (!*p) break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p || v <= 0 || n >= cap) return -1;
        out[n++] = static_cast<int64_t>(v);
        p = end;
    }
    return n;
}

}  /* namespace */

extern "C" uint64_t bw_mla_lt_hits(void) {
    return g_mla_lt_hits.load(std::memory_order_relaxed);
}

extern "C" void bw_mla_lt_cache_clear(void) {
    std::lock_guard<std::mutex> lk(g_mla_lt_mu);
    g_mla_algo_cache.clear();
}

extern "C" int bw_rad_mla_project(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    if (!rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 2)) return RAD_E_INVAL;
    RadTensor x = a->t[0], y = a->t[2];
    const RadTensor& w = a->t[1];
    const int64_t h = rad_args_geti_or(a, "heads", 0);
    const int64_t d = rad_args_geti_or(a, "head_dim", 0);
    const int64_t l = rad_args_geti_or(a, "latent_dim", 0);
    const char* mode = rad_args_gets_or(a, "mode", "");
    const bool absorb = (std::strcmp(mode, "absorb") == 0);
    const bool expand = (std::strcmp(mode, "expand") == 0);
    const int64_t ws = rad_args_geti_or(a, "w_stride", 2 * d);
    const int64_t wo = rad_args_geti_or(a, "w_offset", expand ? d : 0);
    bw_heads_view(x, h, absorb ? d : l);
    bw_heads_view(y, h, absorb ? l : d);
    if ((!absorb && !expand) || h < 1 || d < 1 || l < 1 || ws < d || wo < 0 || wo + d > ws ||
        x.rank != 3 || w.rank != 2 || y.rank != 3 || x.shape[0] < 1 || x.shape[1] != h ||
        x.shape[2] != (absorb ? d : l) || w.shape[0] != h * ws || w.shape[1] != l ||
        y.shape[0] != x.shape[0] || y.shape[1] != h || y.shape[2] != (absorb ? l : d))
        return RAD_E_SHAPE;
    if (x.dtype != RAD_BF16 || w.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;

    const int64_t M = x.shape[0];
    const int64_t out_cols = absorb ? l : d;
    const int64_t in_cols  = absorb ? d : l;
    bw::drain_stale_error("bw_mla_project");
    cudaStream_t cs = bw::to_cuda_stream(s);

    /* Fast path: single batched cuBLASLt Tensor Core BF16 GEMM across all h heads (0-ws Graph-safe). */
    if (x.stride[2] == 1 && w.stride[1] == 1 && y.stride[2] == 1) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(bw_shared_lt_handle(dev, !capturing));
        if (lt) {
            cublasLtMatmulDesc_t op = nullptr;
            cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
            const cublasOperation_t transA = absorb ? CUBLAS_OP_N : CUBLAS_OP_T;
            const cublasOperation_t transB = CUBLAS_OP_N;
            bool ok = (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS)
                   && (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)) == CUBLAS_STATUS_SUCCESS)
                   && (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)) == CUBLAS_STATUS_SUCCESS);
            /* Column-major mapping: C_col[out_cols, M] = op(W_col[l, d]) @ X_col[in_cols, M]. */
            ok = ok && (cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, static_cast<uint64_t>(l), static_cast<uint64_t>(d), w.stride[0]) == CUBLAS_STATUS_SUCCESS)
                    && (cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, static_cast<uint64_t>(in_cols), static_cast<uint64_t>(M), x.stride[0]) == CUBLAS_STATUS_SUCCESS)
                    && (cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, static_cast<uint64_t>(out_cols), static_cast<uint64_t>(M), y.stride[0]) == CUBLAS_STATUS_SUCCESS);
            const int32_t bcnt = static_cast<int32_t>(h);
            const int64_t bstrA = ws * w.stride[0];
            const int64_t bstrB = x.stride[1];
            const int64_t bstrC = y.stride[1];
            ok = ok && (cublasLtMatrixLayoutSetAttribute(layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)) == CUBLAS_STATUS_SUCCESS)
                    && (cublasLtMatrixLayoutSetAttribute(layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)) == CUBLAS_STATUS_SUCCESS)
                    && (cublasLtMatrixLayoutSetAttribute(layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)) == CUBLAS_STATUS_SUCCESS)
                    && (cublasLtMatrixLayoutSetAttribute(layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &bstrA, sizeof(bstrA)) == CUBLAS_STATUS_SUCCESS)
                    && (cublasLtMatrixLayoutSetAttribute(layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &bstrB, sizeof(bstrB)) == CUBLAS_STATUS_SUCCESS)
                    && (cublasLtMatrixLayoutSetAttribute(layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &bstrC, sizeof(bstrC)) == CUBLAS_STATUS_SUCCESS);
            if (ok) {
                const uint16_t* w_base = static_cast<const uint16_t*>(w.data) + wo * w.stride[0];
                const uint32_t alignA = std::min(mla_align16(reinterpret_cast<uintptr_t>(w_base)),
                                                 std::min(mla_stride_align16(w.stride[0], 2u), mla_stride_align16(bstrA, 2u)));
                const uint32_t alignB = std::min(mla_align16(reinterpret_cast<uintptr_t>(x.data)),
                                                 std::min(mla_stride_align16(x.stride[0], 2u), mla_stride_align16(bstrB, 2u)));
                const uint32_t alignC = std::min(mla_align16(reinterpret_cast<uintptr_t>(y.data)),
                                                 std::min(mla_stride_align16(y.stride[0], 2u), mla_stride_align16(bstrC, 2u)));
                const MlaAlgoKey key { dev, absorb ? 1 : 0, alignA, alignB, alignC,
                                       M, h, d, l, w.stride[0], x.stride[0], y.stride[0],
                                       bstrA, bstrB, bstrC };
                MlaCachedAlgo cached {};
                bool have_cache = false;
                {
                    std::lock_guard<std::mutex> lk(g_mla_lt_mu);
                    auto it = g_mla_algo_cache.find(key);
                    if (it != g_mla_algo_cache.end()) {
                        cached = it->second;
                        have_cache = true;
                    }
                }
                if (!have_cache) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    cublasLtMatmulHeuristicResult_t heur {};
                    int returned = 0;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        const size_t max_ws = 0;
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &alignA, sizeof(alignA));
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &alignB, sizeof(alignB));
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &alignC, sizeof(alignC));
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &alignC, sizeof(alignC));
                        if (cublasLtMatmulAlgoGetHeuristic(lt, op, layA, layB, layC, layC, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
                            returned > 0) {
                            cached.found = true;
                            cached.algo  = heur.algo;
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                    std::lock_guard<std::mutex> lk(g_mla_lt_mu);
                    if (g_mla_algo_cache.size() >= kMaxMlaAlgoCache) g_mla_algo_cache.clear();
                    g_mla_algo_cache.emplace(key, cached);
                }
                cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
                if (cached.found) {
                    const float alpha = 1.0f, beta = 0.0f;
                    st = cublasLtMatmul(lt, op, &alpha, w_base, layA, x.data, layB, &beta,
                                        y.data, layC, y.data, layC, &cached.algo, nullptr, 0, cs);
                }
                if (layC) cublasLtMatrixLayoutDestroy(layC);
                if (layB) cublasLtMatrixLayoutDestroy(layB);
                if (layA) cublasLtMatrixLayoutDestroy(layA);
                if (op)   cublasLtMatmulDescDestroy(op);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    g_mla_lt_hits.fetch_add(1, std::memory_order_relaxed);
                    return RAD_OK;
                }
                if (!capturing) (void)cudaGetLastError();
            } else {
                if (layC) cublasLtMatrixLayoutDestroy(layC);
                if (layB) cublasLtMatrixLayoutDestroy(layB);
                if (layA) cublasLtMatrixLayoutDestroy(layA);
                if (op)   cublasLtMatmulDescDestroy(op);
            }
        }
    }

    constexpr int kThreads = 256;
    const int64_t warps = M * h * out_cols;
    const unsigned grid = static_cast<unsigned>((warps * 32 + kThreads - 1) / kThreads);
    bw_mla_project_kernel<<<grid, kThreads, 0, cs>>>(
        static_cast<const uint16_t*>(x.data), x.stride[0], x.stride[1], x.stride[2],
        static_cast<const uint16_t*>(w.data), w.stride[0], w.stride[1],
        static_cast<uint16_t*>(y.data), y.stride[0], y.stride[1], y.stride[2],
        M, h, d, l, ws, wo, absorb ? 1 : 0);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int64_t bw_rad_mla_attn_scratch(const RadArgs* a) {
    if (!a) return 0;
    int64_t d = rad_args_geti_or(a, "latent_dim", 0);
    int64_t h = rad_args_geti_or(a, "heads", 0);
    int64_t M = rad_args_geti_or(a, "M", 0);
    if (a->t && a->n_t >= 4 && a->t[0].rank == 3) {
        if (M <= 0) M = a->t[0].shape[0];
        if (h <= 0) h = a->t[0].shape[1];
        if (d <= 0) d = a->t[0].shape[2];
    }
    if (d <= 0 || d > kMlaMaxD || h <= 0) return 0;
    const int64_t rows_cap = (M > 0) ? std::min<int64_t>(16, M) : 16;
    const int64_t per_split = rows_cap * h * (d + 3) * static_cast<int64_t>(sizeof(float));
    if (per_split <= 0) return 0;
    int64_t want = (384 + rows_cap * h - 1) / (rows_cap * h);
    if (want < 4) want = 4;
    if (want > kMlaMaxSplits) want = kMlaMaxSplits;
    constexpr int64_t kMaxScratch = 32LL * 1024LL * 1024LL;
    const int64_t splits = std::min<int64_t>(want, std::max<int64_t>(1, kMaxScratch / per_split));
    if (splits < 2) return 0;
    return (per_split * splits + 255) & ~static_cast<int64_t>(255);
}

extern "C" int64_t bw_rad_mla_attn_sparse_scratch(const RadArgs* a) {
    return bw_rad_mla_attn_scratch(a);
}

extern "C" int bw_rad_mla_attn(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* q   = rad_arg_in(a, 0);
    const RadTensor* kv  = rad_arg_in(a, 1);
    const RadTensor* bt  = rad_arg_in(a, 2);
    const RadTensor* len = rad_arg_in(a, 3);
    const RadTensor* out = rad_arg_in(a, 4);
    if (!q || !kv || !bt || !len || !out) return RAD_E_INVAL;

    const int64_t d     = rad_args_geti_or(a, "latent_dim", 0);
    const int64_t h     = rad_args_geti_or(a, "heads", 0);
    const int64_t bs    = rad_args_geti_or(a, "block_size", 0);
    const float   scale = static_cast<float>(rad_args_getf_or(a, "scale", 0.0));
    const bool    i8    = (kv->dtype == RAD_I8);
    /* Validate dtypes (incl. optional kv_dtype param) BEFORE shape so rotated KV
     * (i4r / i6r / i6-4r) always fails closed with RAD_E_DTYPE rather than RAD_E_SHAPE. */
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(out->dtype) ||
        (!i8 && !bw::is_float_dt(kv->dtype) && kv->dtype != RAD_F8E4M3) ||
        bt->dtype != RAD_I32 || len->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
        if (*kvd) {
            const uint32_t want = rad_dtype_parse(kvd);
            if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype)
                return RAD_E_DTYPE;
        }
    }
    if (d < 1 || d > kMlaMaxD || h < 1 || bs < 1 || !std::isfinite(scale) || scale <= 0.0f ||
        q->rank != 3 || q->shape[0] < 1 || q->shape[1] != h || q->shape[2] != d ||
        kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != bs || kv->shape[3] != d + (i8 ? 4 : 0) ||
        bt->rank != 2 || bt->shape[0] != q->shape[0] || len->rank != 1 || len->shape[0] != q->shape[0] ||
        out->rank != 3 || out->shape[0] != q->shape[0] || out->shape[1] != h || out->shape[2] != d)
        return RAD_E_SHAPE;
    if (i8 && (d % 2) != 0) return RAD_E_SHAPE;
    if (i8 && (kv->stride[3] != 1 || kv->stride[2] < d + 4 || kv->stride[0] / bs < kv->stride[2]))
        return RAD_E_STRIDE;

    const int64_t M = q->shape[0];
    const int64_t avail_sc = (a->scratch && a->scratch_bytes > 0) ? a->scratch_bytes : 0;
    const int n_splits = choose_mla_splits(M * h, bt->shape[1] * bs, d, avail_sc);
    float* partial = (n_splits > 1) ? static_cast<float*>(a->scratch) : nullptr;

    bw::drain_stale_error("bw_mla_attn");
    const unsigned grid = static_cast<unsigned>(M * h * n_splits);
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (d <= 256) {
        bw_mla_attn_kernel<1><<<grid, kMlaThreads, 0, cs>>>(
            q->data, q->dtype, q->stride[0], q->stride[1], q->stride[2],
            kv->data, kv->dtype, kv->shape[0], kv->stride[0], kv->stride[2], kv->stride[3],
            static_cast<const int32_t*>(bt->data), bt->shape[1], bt->stride[0], bt->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0],
            out->data, out->dtype, out->stride[0], out->stride[1], out->stride[2],
            M, h, d, bs, scale, partial, n_splits);
    } else if (d <= 512) {
        bw_mla_attn_kernel<2><<<grid, kMlaThreads, 0, cs>>>(
            q->data, q->dtype, q->stride[0], q->stride[1], q->stride[2],
            kv->data, kv->dtype, kv->shape[0], kv->stride[0], kv->stride[2], kv->stride[3],
            static_cast<const int32_t*>(bt->data), bt->shape[1], bt->stride[0], bt->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0],
            out->data, out->dtype, out->stride[0], out->stride[1], out->stride[2],
            M, h, d, bs, scale, partial, n_splits);
    } else if (d <= 1024) {
        bw_mla_attn_kernel<4><<<grid, kMlaThreads, 0, cs>>>(
            q->data, q->dtype, q->stride[0], q->stride[1], q->stride[2],
            kv->data, kv->dtype, kv->shape[0], kv->stride[0], kv->stride[2], kv->stride[3],
            static_cast<const int32_t*>(bt->data), bt->shape[1], bt->stride[0], bt->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0],
            out->data, out->dtype, out->stride[0], out->stride[1], out->stride[2],
            M, h, d, bs, scale, partial, n_splits);
    } else {
        bw_mla_attn_kernel<8><<<grid, kMlaThreads, 0, cs>>>(
            q->data, q->dtype, q->stride[0], q->stride[1], q->stride[2],
            kv->data, kv->dtype, kv->shape[0], kv->stride[0], kv->stride[2], kv->stride[3],
            static_cast<const int32_t*>(bt->data), bt->shape[1], bt->stride[0], bt->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0],
            out->data, out->dtype, out->stride[0], out->stride[1], out->stride[2],
            M, h, d, bs, scale, partial, n_splits);
    }
    const int rc = bw::check_cuda(cudaGetLastError());
    if (rc != RAD_OK || n_splits <= 1) return rc;
    bw_mla_combine_kernel<<<static_cast<unsigned>(M * h), kMlaThreads, 0, cs>>>(
        partial, nullptr, RAD_F32, 0, out->data, out->dtype,
        out->stride[0], out->stride[1], out->stride[2], M, h, d, n_splits);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mla_attn_sparse(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* q     = rad_arg_in(a, 0);
    const RadTensor* qr    = rad_arg_in(a, 1);
    const RadTensor* kv    = rad_arg_in(a, 2);
    const RadTensor* slots = rad_arg_in(a, 3);
    const RadTensor* len   = rad_arg_in(a, 4);
    const RadTensor* sinks = rad_arg_in(a, 5);
    const RadTensor* out   = rad_arg_in(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;

    const int64_t M_t   = (q->rank >= 2) ? q->shape[0] : 0;
    const int64_t M_b   = rad_args_geti_or(a, "M", M_t);
    const int64_t M     = std::min(M_t, M_b);
    const int64_t heads = rad_args_geti_or(a, "heads", 0);
    const int64_t L     = rad_args_geti_or(a, "latent_dim", 0);
    const int64_t R     = rad_args_geti_or(a, "rope_dim", 0);
    const int64_t bs    = rad_args_geti_or(a, "block_size", 0);
    const float   scale = static_cast<float>(rad_args_getf_or(a, "scale", 0.0));
    const char*   kvd   = rad_args_gets_or(a, "kv_dtype", nullptr);

    if (R > 0 && !qr) return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || out->dtype != q->dtype || (qr && R > 0 && qr->dtype != q->dtype))
        return RAD_E_DTYPE;
    if (sinks && !bw::is_float_dt(sinks->dtype)) return RAD_E_DTYPE;
    if (slots->dtype != RAD_I32 || len->dtype != RAD_I32) return RAD_E_DTYPE;
    if (kvd && *kvd) {
        if (std::strcmp(kvd, "fp8_e4m3") == 0) { if (kv->dtype != RAD_F8E4M3) return RAD_E_DTYPE; }
        else if (std::strcmp(kvd, "bf16") == 0) { if (kv->dtype != RAD_BF16) return RAD_E_DTYPE; }
        else if (std::strcmp(kvd, "f32") == 0 || std::strcmp(kvd, "fp32") == 0) { if (kv->dtype != RAD_F32) return RAD_E_DTYPE; }
        else if (std::strcmp(kvd, "f16") == 0 || std::strcmp(kvd, "fp16") == 0) { if (kv->dtype != RAD_F16) return RAD_E_DTYPE; }
        else return RAD_E_DTYPE;
    } else if (kv->dtype != q->dtype) {
        return RAD_E_DTYPE;
    }

    if (M_t < 1 || M_b < 1 || M < 1 || heads < 1 || L < 1 || L > kMlaMaxD ||
        R < 0 || R > kMlaMaxR || bs < 1)
        return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0f) return RAD_E_INVAL;

    int64_t q_rs = 0, q_hs = 0, qr_rs = 0, qr_hs = 0, o_rs = 0, o_hs = 0;
    if (!bw_parse_head_mat(q, M, heads, L, &q_rs, &q_hs)) return RAD_E_SHAPE;
    if (R > 0 && !bw_parse_head_mat(qr, M, heads, R, &qr_rs, &qr_hs)) return RAD_E_SHAPE;
    if (!bw_parse_head_mat(out, M, heads, L, &o_rs, &o_hs)) return RAD_E_SHAPE;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < L + R || kv->stride[3] != 1 || kv->stride[2] < L + R ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->stride[1] < 1 || slots->stride[0] < slots->shape[1] * slots->stride[1])
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;
    if (sinks && rad_tensor_numel(sinks) < heads) return RAD_E_SHAPE;

    const int64_t avail_sc = (a->scratch && a->scratch_bytes > 0) ? a->scratch_bytes : 0;
    const int n_splits = choose_mla_splits(M * heads, slots->shape[1], L, avail_sc);
    float* partial = (n_splits > 1) ? static_cast<float*>(a->scratch) : nullptr;

    bw::drain_stale_error("bw_mla_attn_sparse");
    const unsigned grid = static_cast<unsigned>(M * heads * n_splits);
    cudaStream_t cs = bw::to_cuda_stream(s);
    const void* qr_ptr = (R > 0 && qr) ? qr->data : nullptr;
    const void* sk_ptr = sinks ? sinks->data : nullptr;
    const uint32_t sk_dt = sinks ? sinks->dtype : static_cast<uint32_t>(RAD_F32);
    const int64_t sk_ds = sinks ? bw::laststride(bw::make_view(sinks)) : 0;
    if (L <= 256) {
        return launch_mla_sparse_l<1>(grid, cs, q->data, q->dtype, q_rs, q_hs, qr_ptr, qr_rs, qr_hs,
            kv->data, kv->dtype, kv->stride[0], kv->stride[2],
            static_cast<const int32_t*>(slots->data), slots->stride[0], slots->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0], sk_ptr, sk_dt, sk_ds,
            out->data, o_rs, o_hs, M, heads, L, R, bs, kv->shape[0] * bs, slots->shape[1], scale, partial, n_splits);
    } else if (L <= 512) {
        return launch_mla_sparse_l<2>(grid, cs, q->data, q->dtype, q_rs, q_hs, qr_ptr, qr_rs, qr_hs,
            kv->data, kv->dtype, kv->stride[0], kv->stride[2],
            static_cast<const int32_t*>(slots->data), slots->stride[0], slots->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0], sk_ptr, sk_dt, sk_ds,
            out->data, o_rs, o_hs, M, heads, L, R, bs, kv->shape[0] * bs, slots->shape[1], scale, partial, n_splits);
    } else if (L <= 1024) {
        return launch_mla_sparse_l<4>(grid, cs, q->data, q->dtype, q_rs, q_hs, qr_ptr, qr_rs, qr_hs,
            kv->data, kv->dtype, kv->stride[0], kv->stride[2],
            static_cast<const int32_t*>(slots->data), slots->stride[0], slots->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0], sk_ptr, sk_dt, sk_ds,
            out->data, o_rs, o_hs, M, heads, L, R, bs, kv->shape[0] * bs, slots->shape[1], scale, partial, n_splits);
    } else {
        return launch_mla_sparse_l<8>(grid, cs, q->data, q->dtype, q_rs, q_hs, qr_ptr, qr_rs, qr_hs,
            kv->data, kv->dtype, kv->stride[0], kv->stride[2],
            static_cast<const int32_t*>(slots->data), slots->stride[0], slots->stride[1],
            static_cast<const int32_t*>(len->data), len->stride[0], sk_ptr, sk_dt, sk_ds,
            out->data, o_rs, o_hs, M, heads, L, R, bs, kv->shape[0] * bs, slots->shape[1], scale, partial, n_splits);
    }
}

extern "C" int bw_rad_qsa_block_key(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* k    = rad_arg_in(a, 0);
    const RadTensor* w    = rad_arg_in(a, 1);
    const RadTensor* page = rad_arg_in(a, 2);  /* optional */
    const RadTensor* pos  = rad_arg_in(a, 3);  /* optional */
    const RadTensor* out  = rad_arg_in(a, 4);
    if (!k || !w || !out) return RAD_E_INVAL;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(w->dtype) || !bw::is_float_dt(out->dtype))
        return RAD_E_DTYPE;

    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    const int64_t rot   = rad_args_geti_or(a, "rotary_dim", 0);
    const int64_t pos0  = rad_args_geti_or(a, "pos0", -1);
    if (n <= 0 || n > kQsaMaxN || ratio <= 0 || (pos0 < 0 && !pos)) return RAD_E_INVAL;
    if (rot < 0 || rot > n || (rot & 1) != 0) return RAD_E_SHAPE;
    if (rad_args_geti_or(a, "block_size", ratio) != ratio) return RAD_E_SHAPE;
    if (k->rank != 2 || out->rank < 2 || out->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t M = page ? rad_tensor_numel(page) : out->shape[0];
    if (M < 1 || (rad_tensor_numel(out) / out->shape[0]) != n) return RAD_E_SHAPE;
    if (k->shape[0] != M * ratio || k->shape[1] != n || rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    const bool pos2 = pos && (pos->rank == 2);
    if (pos && (pos2 ? (pos->shape[0] < M) : (rad_tensor_numel(pos) < M))) return RAD_E_SHAPE;

    const float eps    = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd   = static_cast<float>(rad_args_getf_or(a, "wadd", 1.0));
    const float theta  = static_cast<float>(rad_args_getf_or(a, "theta", 10000.0));
    const float rscale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    const char* ms     = rad_args_gets_or(a, "mode", "neox");
    int mode = 0;  /* 0=neox, 1=mrope, 2=imrope */
    if (std::strcmp(ms, "neox") == 0)        mode = 0;
    else if (std::strcmp(ms, "mrope") == 0)  mode = 1;
    else if (std::strcmp(ms, "imrope") == 0) mode = 2;
    else return RAD_E_UNSUPPORTED;

    int64_t sec[8] = {};
    const int n_sec = bw_parse_sections(a, sec, 8);
    if (n_sec < 0 || n_sec > 3) return RAD_E_SHAPE;
    const bool mc = ((mode == 1 && n_sec > 0) || (mode == 2 && n_sec >= 3)) && pos2 && (pos->shape[1] >= 3);

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && (rot <= 0 || rscale != 1.0f)))
        return RAD_E_INVAL;

    QsaRopeHost rf{};
    rf.mag = yarn.magnitude;
    const int64_t half = rot / 2;
    if (half > 0) {
        /* Exact single-precision reciprocal matching ref_attn.cpp:1145 & bw_rope_kv.cu:799,822. */
        for (int64_t i = 0; i < half; ++i) {
            const float ratio_f  = static_cast<float>(2 * i) / static_cast<float>(rot);
            const float base_inv = 1.0f / static_cast<float>(std::pow(static_cast<double>(theta), static_cast<double>(ratio_f)));
            rf.inv[i]  = yarn.frequency(base_inv, static_cast<int>(i));
            rf.comp[i] = 0;
        }
        if (mc) {
            if (mode == 1) {
                int64_t sum = 0;
                for (int c = 0; c < n_sec; ++c) sum += sec[c];
                if (sum != half) return RAD_E_SHAPE;
                int64_t off = 0;
                for (int c = 0; c < n_sec; ++c) {
                    for (int64_t j = 0; j < sec[c]; ++j) rf.comp[off++] = static_cast<uint8_t>(c);
                }
            } else if (mode == 2 && n_sec >= 3) {
                /* Exact match with ref_attn.cpp:1152-1155. */
                for (int64_t i = 0; i < half; ++i) {
                    if ((i % 3) == 1 && i < 3 * sec[1])      rf.comp[i] = 1;
                    else if ((i % 3) == 2 && i < 3 * sec[2]) rf.comp[i] = 2;
                }
            }
        }
    }

    bw::drain_stale_error("bw_qsa_block_key");
    const unsigned grid = static_cast<unsigned>(M);
    bw_qsa_block_key_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        k->data, bw::make_view(k), w->data, bw::make_view(w),
        page ? page->data : nullptr, bw::make_view(page),
        pos ? pos->data : nullptr, bw::make_view(pos),
        out->data, bw::make_view(out),
        M, n, ratio, rot, pos0, pos2 ? 1 : 0, pos2 ? pos->shape[1] : 1,
        mc ? 1 : 0, eps, wadd, rscale, rf);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_qsa_score(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* q  = rad_arg_in(a, 0);
    const RadTensor* bk = rad_arg_in(a, 1);
    const RadTensor* bt = rad_arg_in(a, 2);
    const RadTensor* cu = rad_arg_in(a, 3);
    const RadTensor* nc = rad_arg_in(a, 4);
    const RadTensor* o  = rad_arg_in(a, 5);
    if (!q || !bk || !bt || !cu || !nc || !o) return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(bk->dtype) || !bw::is_float_dt(o->dtype))
        return RAD_E_DTYPE;

    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t heads = rad_args_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0 || bt->rank != 2 || o->rank != 2 || bk->rank < 2) return RAD_E_SHAPE;
    const int64_t M     = o->shape[0];
    const int64_t nb    = std::min(bt->shape[1], o->shape[1]);
    const int64_t n_seq = rad_tensor_numel(cu) - 1;
    const int64_t pages = bk->shape[0];
    if (M <= 0 || nb <= 0 || n_seq <= 0 || pages <= 0) return RAD_E_SHAPE;
    if (bt->shape[0] < n_seq || rad_tensor_numel(nc) < n_seq ||
        bw::tensor_rows_for(q, heads * n) < M || (rad_tensor_numel(bk) / pages) != n)
        return RAD_E_SHAPE;
    if (!bw_rows_dense(bk)) return RAD_E_STRIDE;

    const int64_t q_rs  = bw_mat_row_stride_qsa(q, heads * n);
    const int64_t q_cs  = (q->rank > 0) ? q->stride[q->rank - 1] : 1;
    const float   inv_rn = 1.0f / std::sqrt(static_cast<float>(n));

    bw::drain_stale_error("bw_qsa_score");
    constexpr int kThreads = 256;
    const int64_t warps = M * nb;
    const unsigned grid = static_cast<unsigned>((warps * 32 + kThreads - 1) / kThreads);
    bw_qsa_score_kernel<<<grid, kThreads, 0, bw::to_cuda_stream(s)>>>(
        q->data, q->dtype, q_rs, q_cs,
        bk->data, bk->dtype, bk->stride[0], pages,
        bt->data, bw::make_view(bt), cu->data, bw::make_view(cu),
        nc->data, bw::make_view(nc), o->data, bw::make_view(o),
        M, nb, n_seq, heads, n, inv_rn);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_qsa_select(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* sc = rad_arg_in(a, 0);
    const RadTensor* bt = rad_arg_in(a, 1);
    const RadTensor* nc = rad_arg_in(a, 2);
    const RadTensor* po = rad_arg_in(a, 3);
    const RadTensor* cu = rad_arg_in(a, 4);
    const RadTensor* se = rad_arg_in(a, 5);
    const RadTensor* ns = rad_arg_in(a, 6);
    const RadTensor* su = rad_arg_in(a, 7);
    if (!sc || !bt || !nc || !po || !cu || !se || !ns || !su) return RAD_E_INVAL;

    const int64_t topk  = rad_args_geti_or(a, "topk", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    const int64_t sgn   = rad_args_geti_or(a, "signed", 0);
    if (topk <= 0 || ratio <= 0) return RAD_E_SHAPE;
    if (sgn != 0 && sgn != 1) return RAD_E_INVAL;
    if (sc->rank != 2 || bt->rank != 2 || se->rank != 2) return RAD_E_SHAPE;
    const int64_t M     = sc->shape[0];
    const int64_t nb    = std::min(bt->shape[1], sc->shape[1]);
    const int64_t n_seq = rad_tensor_numel(cu) - 1;
    if (M <= 0 || nb <= 0 || n_seq <= 0 || bt->shape[0] < n_seq || rad_tensor_numel(nc) < n_seq ||
        se->shape[0] < M || se->shape[1] < topk + 1 || rad_tensor_numel(ns) < M ||
        rad_tensor_numel(po) < M || rad_tensor_numel(su) < M)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_qsa_select");
    const unsigned grid = static_cast<unsigned>(M);
    bw_qsa_select_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        sc->data, bw::make_view(sc), bt->data, bw::make_view(bt),
        nc->data, bw::make_view(nc), po->data, bw::make_view(po),
        cu->data, bw::make_view(cu), se->data, bw::make_view(se),
        ns->data, bw::make_view(ns), su->data, bw::make_view(su),
        M, nb, n_seq, topk, ratio, static_cast<int>(sgn));
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_qsa_tail_store(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* k  = rad_arg_in(a, 0);
    const RadTensor* po = rad_arg_in(a, 1);
    const RadTensor* cu = rad_arg_in(a, 2);
    const RadTensor* st = rad_arg_in(a, 3);
    const RadTensor* sx = rad_arg_in(a, 4);
    if (!k || !po || !cu || !st || !sx) return RAD_E_INVAL;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(st->dtype)) return RAD_E_DTYPE;

    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    const int64_t ring  = rad_args_geti_or(a, "ring", 0);
    if (n <= 0 || ratio <= 0 || ring < ratio) return RAD_E_INVAL;
    if (k->rank != 2 || st->rank != 4 || st->shape[1] != 1) return RAD_E_SHAPE;
    const int64_t T     = k->shape[0];
    const int64_t slots = st->shape[0];
    const int64_t n_seq = rad_tensor_numel(cu) - 1;
    if (T <= 0 || k->shape[1] != n || st->shape[2] < ring || st->shape[3] != n ||
        n_seq <= 0 || rad_tensor_numel(po) < T ||
        ((sx->rank >= 2) ? sx->shape[0] : rad_tensor_numel(sx)) < n_seq)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_qsa_tail_store");
    const unsigned grid = static_cast<unsigned>((n_seq * n + 255) / 256);
    bw_qsa_tail_store_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        k->data, bw::make_view(k), po->data, bw::make_view(po),
        cu->data, bw::make_view(cu), st->data, bw::make_view(st),
        sx->data, bw::make_view(sx), T, n_seq, slots, n, ring);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_qsa_work(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 11) return RAD_E_INVAL;
    const RadTensor* k   = rad_arg_in(a, 0);
    const RadTensor* po  = rad_arg_in(a, 1);
    const RadTensor* cu  = rad_arg_in(a, 2);
    const RadTensor* tl  = rad_arg_in(a, 3);
    const RadTensor* sx  = rad_arg_in(a, 4);
    const RadTensor* bt  = rad_arg_in(a, 5);
    const RadTensor* rp  = rad_arg_in(a, 6);  /* optional */
    const RadTensor* stg = rad_arg_in(a, 7);
    const RadTensor* pg  = rad_arg_in(a, 8);
    const RadTensor* bp  = rad_arg_in(a, 9);
    const RadTensor* nc  = rad_arg_in(a, 10);
    if (!k || !po || !cu || !tl || !sx || !bt || !stg || !pg || !bp || !nc) return RAD_E_INVAL;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(tl->dtype) || !bw::is_float_dt(stg->dtype))
        return RAD_E_DTYPE;

    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    const int64_t ring  = rad_args_geti_or(a, "ring", 0);
    if (n <= 0 || ratio <= 0 || ring < ratio) return RAD_E_INVAL;
    if (k->rank != 2 || bt->rank != 2 || stg->rank != 2 ||
        tl->rank != 4 || tl->shape[1] != 1 || tl->shape[2] < ring || tl->shape[3] != n)
        return RAD_E_SHAPE;
    const int64_t T     = k->shape[0];
    const int64_t n_seq = rad_tensor_numel(cu) - 1;
    const int64_t slots = tl->shape[0];
    const int64_t mw    = rad_tensor_numel(pg);
    if (T <= 0 || n_seq <= 0 || rad_tensor_numel(po) < T || k->shape[1] != n || stg->shape[1] != n ||
        bt->shape[0] < n_seq || ((sx->rank >= 2) ? sx->shape[0] : rad_tensor_numel(sx)) < n_seq ||
        mw < n_seq || stg->shape[0] < mw * ratio || rad_tensor_numel(nc) < n_seq)
        return RAD_E_SHAPE;

    int64_t bstep = 1;
    if (bp->rank == 2) {
        if (bp->shape[0] < mw || bp->stride[1] != 1 || bp->stride[0] < bp->shape[1] ||
            (rp && bp->shape[1] < 3))
            return RAD_E_SHAPE;
        bstep = bp->stride[0];
    } else if (rp || rad_tensor_numel(bp) < mw) {
        return RAD_E_SHAPE;
    }
    if (rp && (rp->rank != 2 || rp->shape[0] < 3 || rp->shape[1] < T)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_qsa_work");
    const unsigned grid = static_cast<unsigned>(mw);
    bw_qsa_work_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        k->data, bw::make_view(k), po->data, bw::make_view(po),
        cu->data, bw::make_view(cu), tl->data, bw::make_view(tl),
        sx->data, bw::make_view(sx), bt->data, bw::make_view(bt),
        rp ? rp->data : nullptr, bw::make_view(rp),
        stg->data, bw::make_view(stg), pg->data, bw::make_view(pg),
        bp->data, bw::make_view(bp), nc->data, bw::make_view(nc),
        T, n_seq, slots, mw, n, ratio, ring, bstep);
    return bw::check_cuda(cudaGetLastError());
}
