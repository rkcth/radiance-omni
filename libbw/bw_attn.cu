/* bw_attn.cu -- Paged FlashAttention (SM120 Tensor-Core FA2 tiled path + Split-KV FlashDecoding),
 * Speculative Tree Attention (`attn_paged_tree`), and Dense/Vision Attention (`attn_dense`) for
 * Blackwell sm_120.
 *
 * Highlights:
 *   - SM120 Tensor-Core FA2 tiled path (`bw_attn_paged_tc_kernel`): routed cleanly for
 *     prefill/mixed/verify rows (`q_len * gqa >= 16`) with BF16 queries and BF16 / I8 / F8E4M3
 *     paged KV caches (`head_dim <= 256`). Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`,
 *     GQA-packed BM=64 x BN=32 tiling, bank-conflict-free SMEM K/V gather through `block_table`,
 *     register-resident Q and online FP32 softmax, causal + sliding-window + tree verify masks
 *     (`tmask`), and per-head attention sinks.
 *   - Low-batch decode Split-KV FlashDecoding (`q_len * gqa < 16`): static declare-time split-KV
 *     envelope (`bw_attn::compute_split_kv_envelope`, CUDA-Graph safe), splitting KV positions
 *     across up to 64 warps per (row, q_head) with exact log-sum-exp combine + NaN propagation.
 *   - Explicit zero-padded by-value kernel argument structs verified with `static_assert` for
 *     CUDA Graph `tape_diff` byte-exactness.
 */
#include "bw_common.cuh"
#include "bw_attn_logic.h"
#include "bw_kv_i4r.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

using bw_attn::kMaxHd;
using bw_attn::kMaxKvSplits;

static_assert(sizeof(bw::TensorView) == 2 * sizeof(uint32_t) + 2 * RAD_MAX_RANK * sizeof(int64_t),
              "bw::TensorView must have no implicit padding");

struct AttnPagedCfg {
    int64_t rows;
    int64_t n_seq;
    int64_t fixed_q_len;
    int64_t q_heads;
    int64_t kv_heads;
    int64_t gqa;
    int64_t head_dim;
    int64_t block_size;
    int64_t max_blocks;
    int64_t bt_pitch;
    int64_t bt_cs;
    int64_t q_head_stride;
    int64_t q_ds;
    int64_t o_head_stride;
    int64_t o_ds;
    int64_t kv_blocks;
    int64_t kv_sb;
    int64_t kv_sh;
    int64_t kv_so;
    int64_t kv_sd;
    int     causal;
    int     pad_causal;
    int64_t window;
    float   scale;
    int     pad_scale;
    bw::TensorView q_v;
    bw::TensorView o_v;
    uint32_t kv_dt;
    int     has_kdes;
    int     has_vdes;
    int     pad_vdes;
    int64_t kdes_nel;
    int64_t vdes_nel;
    bw::TensorView kdes_v;
    bw::TensorView vdes_v;
    bw::TensorView su_v;
    bw::TensorView cu_v;
    bw::TensorView tpar_v;
    int     has_tpar;
    int     pad_tpar;
    bw::TensorView sk_v;
    int     has_sinks;
    int     n_splits;
    int     rot_mask;
    float   wht_norm;
    int     ahead;
    int     has_lse;
    int64_t lse_rs;
    int64_t lse_cs;
};
static_assert(sizeof(AttnPagedCfg) == 25 * sizeof(int64_t) + 16 * sizeof(int) + 8 * sizeof(bw::TensorView),
              "AttnPagedCfg must have no implicit padding");

__device__ __forceinline__ void bw_store_lse(void* lse_out, const AttnPagedCfg& cfg,
                                             int64_t row, int64_t qh,
                                             float m_max, float l_sum, bool bad) {
    if (!cfg.has_lse || !lse_out) return;
    const float val = bad ? NAN
                    : ((l_sum > 0.0f && m_max > -INFINITY) ? (m_max + logf(l_sum)) : -INFINITY);
    static_cast<float*>(lse_out)[row * cfg.lse_rs + qh * cfg.lse_cs] = val;
}

__device__ __forceinline__ float bw_scale_p_v(float pv, float vs, float tile_vmax,
                                              float inv_vmax, bool tile_v_nonfinite) {
    if (tile_v_nonfinite) return (pv != 0.0f) ? (pv * vs) : 0.0f;
    if (inv_vmax > 0.0f)  return pv * (vs * inv_vmax);
    if (tile_vmax > 0.0f && isfinite(tile_vmax)) return pv * (vs / tile_vmax);
    return 0.0f;
}

__device__ __forceinline__ float bw_nan_fmaxf(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ uint32_t bw_pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(bw::f32_to_bf16(lo)) |
           (static_cast<uint32_t>(bw::f32_to_bf16(hi)) << 16);
}

__device__ __forceinline__ uint16_t bw_e4m3_to_bf16(uint8_t b) {
    /* Every OCP FP8 E4M3 value (3 mantissa bits, exp 2^-9..2^8) is 100% bit-exact in BF16. */
    const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 8;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0xfu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 0u) return static_cast<uint16_t>(s | (__float_as_uint(static_cast<float>(m) * 0.001953125f) >> 16));
    if (e == 0xfu && m == 0x7u) return static_cast<uint16_t>(s | 0x7fc0u);
    return static_cast<uint16_t>(s | ((e + 120u) << 7) | (m << 4));
}

__device__ __forceinline__ uint16_t bw_i8_to_bf16(int8_t v) {
    /* Every int8 value in [-128, 127] has <= 8 significant bits, so BF16 representation is exact. */
    return static_cast<uint16_t>(__float_as_uint(static_cast<float>(v)) >> 16);
}

__device__ __forceinline__ void bw_mma_m16n8k16_bf16(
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
#error "bw_mma_m16n8k16_bf16 requires sm_80 or newer"
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float bw_load_descale(const void* ptr, const bw::TensorView& tv,
                                                 int64_t nel, int64_t seq, int64_t kv_heads,
                                                 int64_t kvh) {
    if (!ptr || nel <= 0) return 1.0f;
    int64_t idx = 0;
    if (nel >= (seq + 1) * kv_heads) idx = seq * kv_heads + kvh;
    else if (nel >= kv_heads)        idx = kvh;
    return bw::ld_dt(tv.dtype, ptr, bw::offlin(tv, idx));
}

__device__ __forceinline__ float bw_load_i8_slot_scale(const uint8_t* row_ptr, int64_t head_dim, int half) {
    const uint8_t* sp = row_ptr + 2 * head_dim + 2 * half;
    const uint16_t hs = static_cast<uint16_t>(sp[0]) | (static_cast<uint16_t>(sp[1]) << 8);
    return bw::f16_to_f32(hs);
}

__device__ __forceinline__ bool bw_row_in_cu(int64_t row, const void* cu_seqlens,
                                             const AttnPagedCfg& cfg,
                                             int64_t* seq_out, int64_t* q_start_out,
                                             int64_t* q_len_out) {
    const int64_t cu_beg   = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, 0));
    const int64_t total_cu = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, cfg.n_seq));
    if (row < cu_beg || row >= total_cu) return false;
    int64_t lo = 0, hi = cfg.n_seq;
    while (lo + 1 < hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t cm = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, mid));
        if (cm <= row) lo = mid;
        else           hi = mid;
    }
    const int64_t q_start = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, lo));
    const int64_t q_end   = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, lo + 1));
    if (q_end <= q_start) return false;
    if (seq_out)     *seq_out     = lo;
    if (q_start_out) *q_start_out = q_start;
    if (q_len_out)   *q_len_out   = q_end - q_start;
    return true;
}

struct QueryBounds {
    int64_t  seq;
    int64_t  k_lo;
    int64_t  k_hi;
    int64_t  base;
    uint64_t tmask;
    int      tree;
    int      valid;
};

__device__ __forceinline__ QueryBounds bw_compute_query_bounds(
    int64_t row, const void* seqused, const void* cu_seqlens, const void* tpar,
    const AttnPagedCfg& cfg) {
    QueryBounds qb{};
    qb.valid = 0;

    int64_t seq = 0, q_start = 0, q_len_s = cfg.fixed_q_len;
    if (cu_seqlens) {
        if (!bw_row_in_cu(row, cu_seqlens, cfg, &seq, &q_start, &q_len_s)) return qb;
    } else {
        seq     = row / cfg.fixed_q_len;
        q_start = seq * cfg.fixed_q_len;
        q_len_s = cfg.fixed_q_len;
    }

    const int64_t qi      = row - q_start;
    const int64_t ctx_len = bw::ld_int(cfg.su_v.dtype, seqused, bw::offlin(cfg.su_v, seq));
    const int64_t max_ctx = cfg.max_blocks * cfg.block_size;

    /* Compute base, q_pos, window, and tree mask from un-clamped ctx_len (matches libref). */
    const int64_t base  = ctx_len - q_len_s;
    const int64_t q_pos = base + qi;

    int      tree  = 0;
    uint64_t tmask = 0;
    int64_t  tdep  = 0;
    if (cfg.has_tpar && tpar) {
        const int64_t first = row - qi;
        int64_t pj = bw::ld_int(cfg.tpar_v.dtype, tpar, bw::offlin(cfg.tpar_v, row));
        if (pj != -2 && qi >= 0 && qi < 64) {
            tree  = 1;
            tmask = 1ull << qi;
            for (int64_t at = qi; pj >= 0 && pj < at; ) {
                tmask |= 1ull << pj;
                ++tdep;
                at = pj;
                pj = bw::ld_int(cfg.tpar_v.dtype, tpar, bw::offlin(cfg.tpar_v, first + pj));
            }
        }
    }
    const int64_t wpos = tree ? (base + tdep) : q_pos;

    int64_t k_lo = 0;
    int64_t k_hi = cfg.causal ? (q_pos + 1) : ctx_len;
    if (k_hi > ctx_len) k_hi = ctx_len;
    if (cfg.window > 0) {
        const int64_t w_lo = wpos - cfg.window + 1;
        if (w_lo > k_lo) k_lo = w_lo;
        if (!cfg.causal && !cfg.ahead) {
            const int64_t w_hi = wpos + cfg.window;
            if (w_hi < k_hi) k_hi = w_hi;
        }
    }
    if (k_lo < 0)       k_lo = 0;
    if (k_hi < 0)       k_hi = 0;
    if (k_hi > max_ctx) k_hi = max_ctx;
    if (k_lo > k_hi)    k_lo = k_hi;

    qb.seq   = seq;
    qb.k_lo  = (ctx_len > 0) ? k_lo : 0;
    qb.k_hi  = (ctx_len > 0) ? k_hi : 0;
    qb.base  = base;
    qb.tmask = tmask;
    qb.tree  = tree;
    qb.valid = 1;
    return qb;
}

template <int HD_ITERS, bool BS16>
__device__ __forceinline__ void bw_attn_kv_range(
    const float (&q_reg)[HD_ITERS], float (&acc)[HD_ITERS], float& m_max, float& l_sum,
    const void* kv, const int32_t* bt_row,
    int64_t kvh, int64_t k_lo, int64_t k_hi,
    int tree, int64_t base, uint64_t tmask,
    float kd, float vd, int lane, const AttnPagedCfg& cfg) {
    for (int64_t k_pos = k_lo; k_pos < k_hi; ++k_pos) {
        if (tree && k_pos >= base) {
            const int64_t rel = k_pos - base;
            if (rel >= 64 || !((tmask >> rel) & 1ull)) continue;
        }
        const int64_t blk_idx = BS16 ? (k_pos >> 4) : (k_pos / cfg.block_size);
        const int64_t blk_off = BS16 ? (k_pos & 15) : (k_pos % cfg.block_size);
        if (blk_idx < 0 || blk_idx >= cfg.max_blocks) break;
        const int32_t phys_blk = bt_row[blk_idx * cfg.bt_cs];
        if (phys_blk < 0 || phys_blk >= cfg.kv_blocks) continue;

        const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb
                             + kvh * cfg.kv_sh
                             + blk_off * cfg.kv_so;

        float partial = 0.0f;
        float v_sc = vd;
        if (cfg.kv_dt == RAD_I8) {
            const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
            const float k_sc = bw_load_i8_slot_scale(rp, cfg.head_dim, 0);
            v_sc = bw_load_i8_slot_scale(rp, cfg.head_dim, 1);
            const int8_t* kp = reinterpret_cast<const int8_t*>(rp);
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) partial = fmaf(q_reg[i], static_cast<float>(kp[d]) * k_sc, partial);
            }
        } else {
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) {
                    const float kv_val = bw::ld_dt(cfg.kv_dt, kv, kv_row + d * cfg.kv_sd) * kd;
                    partial = fmaf(q_reg[i], kv_val, partial);
                }
            }
        }

        const float score = bw::warp_sum_f32(partial) * cfg.scale;
        if (score == -INFINITY) continue;

        const float m_new = (isnan(m_max) || isnan(score)) ? NAN : fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        if (cfg.kv_dt == RAD_I8) {
            const int8_t* vp = reinterpret_cast<const int8_t*>(static_cast<const uint8_t*>(kv) + kv_row) + cfg.head_dim;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) {
                    acc[i] = fmaf(p_val, static_cast<float>(vp[d]) * v_sc, acc[i] * alpha);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) {
                    const float vv = bw::ld_dt(cfg.kv_dt, kv, kv_row + (cfg.head_dim + d) * cfg.kv_sd) * vd;
                    acc[i] = fmaf(p_val, vv, acc[i] * alpha);
                }
            }
        }
    }
}

/* Single-pass paged attention kernel (n_splits == 1). */
template <int HD_ITERS, bool BS16>
__global__ void bw_attn_paged_kernel(const void* q, const void* kv,
                                     const int32_t* block_table, const void* seqused,
                                     const void* k_descale, const void* v_descale,
                                     const void* cu_seqlens, const void* tpar,
                                     const void* sinks, void* out, void* lse_out,
                                     AttnPagedCfg cfg) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = cfg.rows * cfg.q_heads;
    if (warp_id >= total_warps) return;

    const int64_t qh  = warp_id % cfg.q_heads;
    const int64_t row = warp_id / cfg.q_heads;
    const int64_t kvh = qh / cfg.gqa;

    const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid) return;

    float q_reg[HD_ITERS];
    float acc[HD_ITERS];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        q_reg[i] = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_v.dtype, q, q_base + d * cfg.q_ds) : 0.0f;
        acc[i]   = 0.0f;
    }

    const float kd = cfg.has_kdes ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const float vd = cfg.has_vdes ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const int32_t* bt_row = block_table + qb.seq * cfg.bt_pitch;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    if (qb.k_lo < qb.k_hi) {
        bw_attn_kv_range<HD_ITERS, BS16>(q_reg, acc, m_max, l_sum, kv, bt_row, kvh,
                                         qb.k_lo, qb.k_hi, qb.tree, qb.base, qb.tmask,
                                         kd, vd, lane, cfg);
    }

    const bool has_keys = (l_sum > 0.0f) || isnan(m_max) || isnan(l_sum);
    if (cfg.has_sinks && has_keys) {
        const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
        if (isnan(sk)) {
            m_max = NAN; l_sum = NAN;
        } else if (sk > -INFINITY) {
            const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            l_sum = l_sum * alpha + expf(sk - m_new);
            m_max = m_new;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) acc[i] *= alpha;
        }
    }

    const bool bad = isnan(m_max) || isnan(l_sum);
    if (lane == 0) bw_store_lse(lse_out, cfg, row, qh, m_max, l_sum, bad);
    const float inv_l = bad ? NAN : ((l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, bad ? NAN : (acc[i] * inv_l));
        }
    }
}

/* GQA/MQA KV head-sharing paged attention kernel (gqa in [2..16] for HD <= 256, [2..12] for
 * HD in (256..512] so blockDim.x * aligned_regs <= 65,536 on sm_120 with 0 B spills):
 * 1 block of `gqa` warps (blockDim.x = gqa * 32) per (row, kv_head, split) loads each K & V
 * vector ONCE into bank-conflict-free SMEM (2x-16x KV cache HBM bandwidth reduction!), serving
 * both single-pass and Split-KV Pass 1 with mandatory dual __syncthreads(). */
template <int HD_ITERS, bool BS16>
__global__ __launch_bounds__((HD_ITERS == 16) ? 384 : 512, 1) void bw_attn_paged_gqa_kernel(const void* q, const void* kv,
                                         const int32_t* block_table, const void* seqused,
                                         const void* k_descale, const void* v_descale,
                                         const void* cu_seqlens, const void* tpar,
                                         const void* sinks, void* out, void* lse_out,
                                         float* __restrict__ scratch, AttnPagedCfg cfg) {
    constexpr int HD_CAP = HD_ITERS * 32;
    const int64_t blk  = static_cast<int64_t>(blockIdx.x);
    const int64_t sp   = blk % cfg.n_splits;
    const int64_t rkvh = blk / cfg.n_splits;
    const int64_t kvh  = rkvh % cfg.kv_heads;
    const int64_t row  = rkvh / cfg.kv_heads;
    if (row >= cfg.rows) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;     /* 0 .. gqa-1 */
    const int lane = tid & 31;
    const int bsz  = blockDim.x;
    const int64_t qh = kvh * cfg.gqa + wid;
    const int64_t head_idx = row * cfg.q_heads + qh;

    const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid) {
        if (cfg.n_splits > 1 && lane == 0) {
            const int64_t stride_f = cfg.head_dim + 2;
            float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;
            dst[cfg.head_dim]     = -INFINITY;
            dst[cfg.head_dim + 1] = 0.0f;
        }
        return;
    }

    int64_t s_lo = qb.k_lo;
    int64_t s_hi = qb.k_hi;
    if (cfg.n_splits > 1) {
        const int64_t span  = (qb.k_hi > qb.k_lo) ? (qb.k_hi - qb.k_lo) : 0;
        const int64_t chunk = (span + cfg.n_splits - 1) / cfg.n_splits;
        s_lo = qb.k_lo + sp * chunk;
        s_hi = (s_lo + chunk < qb.k_hi) ? (s_lo + chunk) : qb.k_hi;
        if (s_lo >= s_hi) {
            if (lane == 0) {
                const int64_t stride_f = cfg.head_dim + 2;
                float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;
                dst[cfg.head_dim]     = -INFINITY;
                dst[cfg.head_dim + 1] = 0.0f;
            }
            return;
        }
    }

    float q_reg[HD_ITERS];
    float acc[HD_ITERS];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        q_reg[i] = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_v.dtype, q, q_base + d * cfg.q_ds) : 0.0f;
        acc[i]   = 0.0f;
    }

    const float kd = cfg.has_kdes ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const float vd = cfg.has_vdes ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const int32_t* bt_row = block_table + qb.seq * cfg.bt_pitch;

    __shared__ float s_k[HD_CAP];
    __shared__ float s_v[HD_CAP];

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int64_t k_pos = s_lo; k_pos < s_hi; ++k_pos) {
        if (qb.tree && k_pos >= qb.base) {
            const int64_t rel = k_pos - qb.base;
            if (rel >= 64 || !((qb.tmask >> rel) & 1ull)) continue;
        }
        const int64_t blk_idx = BS16 ? (k_pos >> 4) : (k_pos / cfg.block_size);
        const int64_t blk_off = BS16 ? (k_pos & 15) : (k_pos % cfg.block_size);
        if (blk_idx < 0 || blk_idx >= cfg.max_blocks) break;
        const int32_t phys_blk = bt_row[blk_idx * cfg.bt_cs];
        if (phys_blk < 0 || phys_blk >= cfg.kv_blocks) continue;

        const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb
                             + kvh * cfg.kv_sh
                             + blk_off * cfg.kv_so;

        /* Cooperative single HBM load of K & V shared across all `gqa` query heads! */
        if (cfg.kv_dt == RAD_I8) {
            const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
            const float k_sc = bw_load_i8_slot_scale(rp, cfg.head_dim, 0);
            const float v_sc = bw_load_i8_slot_scale(rp, cfg.head_dim, 1);
            const int8_t* kp = reinterpret_cast<const int8_t*>(rp);
            const int8_t* vp = kp + cfg.head_dim;
            for (int64_t d = tid; d < cfg.head_dim; d += bsz) {
                s_k[d] = static_cast<float>(kp[d]) * k_sc;
                s_v[d] = static_cast<float>(vp[d]) * v_sc;
            }
        } else {
            for (int64_t d = tid; d < cfg.head_dim; d += bsz) {
                s_k[d] = bw::ld_dt(cfg.kv_dt, kv, kv_row + d * cfg.kv_sd) * kd;
                s_v[d] = bw::ld_dt(cfg.kv_dt, kv, kv_row + (cfg.head_dim + d) * cfg.kv_sd) * vd;
            }
        }
        __syncthreads();  /* Barrier 1: K & V visible to all gqa warps */

        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) partial = fmaf(q_reg[i], s_k[d], partial);
        }
        const float score = bw::warp_sum_f32(partial) * cfg.scale;
        if (score != -INFINITY) {
            const float m_new = (isnan(m_max) || isnan(score)) ? NAN : fmaxf(m_max, score);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
            l_sum = l_sum * alpha + p_val;
            m_max = m_new;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) acc[i] = fmaf(p_val, s_v[d], acc[i] * alpha);
            }
        }
        __syncthreads();  /* Barrier 2: prevent next k_pos overwriting s_k/s_v */
    }

    if (cfg.n_splits > 1) {
        const int64_t stride_f = cfg.head_dim + 2;
        float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) dst[d] = acc[i];
        }
        if (lane == 0) {
            dst[cfg.head_dim]     = m_max;
            dst[cfg.head_dim + 1] = l_sum;
        }
        return;
    }

    const bool has_keys = (l_sum > 0.0f) || isnan(m_max) || isnan(l_sum);
    if (cfg.has_sinks && has_keys) {
        const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
        if (isnan(sk)) {
            m_max = NAN; l_sum = NAN;
        } else if (sk > -INFINITY) {
            const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            l_sum = l_sum * alpha + expf(sk - m_new);
            m_max = m_new;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) acc[i] *= alpha;
        }
    }

    const bool bad = isnan(m_max) || isnan(l_sum);
    if (lane == 0) bw_store_lse(lse_out, cfg, row, qh, m_max, l_sum, bad);
    const float inv_l = bad ? NAN : ((l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, bad ? NAN : (acc[i] * inv_l));
        }
    }
}

/* Split-KV FlashDecoding Pass 1: 1 warp per (row, qh, split). Writes [partial_acc[hd], m, l] to scratch. */
template <int HD_ITERS, bool BS16>
__global__ void bw_attn_paged_splitk_kernel(const void* q, const void* kv,
                                            const int32_t* block_table, const void* seqused,
                                            const void* k_descale, const void* v_descale,
                                            const void* cu_seqlens, const void* tpar,
                                            float* __restrict__ scratch, AttnPagedCfg cfg) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = cfg.rows * cfg.q_heads * cfg.n_splits;
    if (warp_id >= total_warps) return;

    const int64_t sp       = warp_id % cfg.n_splits;
    const int64_t head_idx = warp_id / cfg.n_splits;
    const int64_t qh       = head_idx % cfg.q_heads;
    const int64_t row      = head_idx / cfg.q_heads;
    const int64_t kvh      = qh / cfg.gqa;

    const int64_t stride_f = cfg.head_dim + 2;
    float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;

    const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid || qb.k_lo >= qb.k_hi) {
        if (lane == 0) {
            dst[cfg.head_dim]     = -INFINITY;
            dst[cfg.head_dim + 1] = 0.0f;
        }
        return;
    }

    const int64_t span  = qb.k_hi - qb.k_lo;
    const int64_t chunk = (span + cfg.n_splits - 1) / cfg.n_splits;
    const int64_t s_lo  = qb.k_lo + sp * chunk;
    const int64_t s_hi  = (s_lo + chunk < qb.k_hi) ? (s_lo + chunk) : qb.k_hi;
    if (s_lo >= s_hi) {
        if (lane == 0) {
            dst[cfg.head_dim]     = -INFINITY;
            dst[cfg.head_dim + 1] = 0.0f;
        }
        return;
    }

    float q_reg[HD_ITERS];
    float acc[HD_ITERS];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        q_reg[i] = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_v.dtype, q, q_base + d * cfg.q_ds) : 0.0f;
        acc[i]   = 0.0f;
    }

    const float kd = cfg.has_kdes ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const float vd = cfg.has_vdes ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const int32_t* bt_row = block_table + qb.seq * cfg.bt_pitch;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    bw_attn_kv_range<HD_ITERS, BS16>(q_reg, acc, m_max, l_sum, kv, bt_row, kvh,
                                     s_lo, s_hi, qb.tree, qb.base, qb.tmask,
                                     kd, vd, lane, cfg);

#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) dst[d] = acc[i];
    }
    if (lane == 0) {
        dst[cfg.head_dim]     = m_max;
        dst[cfg.head_dim + 1] = l_sum;
    }
}

/* Split-KV FlashDecoding Pass 2: 1 warp per (row, qh), exact log-sum-exp combine + sinks + NaN propagation. */
template <int HD_ITERS>
__global__ void bw_attn_paged_combine_kernel(const float* __restrict__ scratch,
                                             const void* cu_seqlens,
                                             const void* sinks,
                                             void* out, void* lse_out,
                                             AttnPagedCfg cfg) {
    const int64_t head_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (head_idx >= cfg.rows * cfg.q_heads) return;

    const int64_t qh  = head_idx % cfg.q_heads;
    const int64_t row = head_idx / cfg.q_heads;
    if (cu_seqlens) {
        if (!bw_row_in_cu(row, cu_seqlens, cfg, nullptr, nullptr, nullptr)) return;
    }

    const int64_t stride_f = cfg.head_dim + 2;
    const float* base_p = scratch + head_idx * cfg.n_splits * stride_f;

    float m_glob = -INFINITY;
    bool any_nan = false;
    bool has_keys = false;
    for (int sp = 0; sp < cfg.n_splits; ++sp) {
        const float ms = base_p[sp * stride_f + cfg.head_dim];
        const float ls = base_p[sp * stride_f + cfg.head_dim + 1];
        if (isnan(ms) || isnan(ls)) { any_nan = true; has_keys = true; continue; }
        if (ls > 0.0f) {
            has_keys = true;
            if (ms > m_glob) m_glob = ms;
        }
    }

    float acc[HD_ITERS];
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) acc[i] = 0.0f;

    float l_glob = 0.0f;
    if (!any_nan && m_glob > -INFINITY) {
        for (int sp = 0; sp < cfg.n_splits; ++sp) {
            const float* src = base_p + sp * stride_f;
            const float ms   = src[cfg.head_dim];
            const float ls   = src[cfg.head_dim + 1];
            if (!(ls > 0.0f) || ms == -INFINITY) continue;
            const float w = expf(ms - m_glob);
            l_glob += ls * w;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) acc[i] = fmaf(src[d], w, acc[i]);
            }
        }
        if (isnan(l_glob)) any_nan = true;
    }

    if (cfg.has_sinks && has_keys && !any_nan) {
        const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
        if (isnan(sk)) {
            any_nan = true;
        } else if (sk > -INFINITY) {
            const float m_new = fmaxf(m_glob, sk);
            const float alpha = (m_glob == -INFINITY) ? 0.0f : expf(m_glob - m_new);
            l_glob = l_glob * alpha + expf(sk - m_new);
            m_glob = m_new;
            if (isnan(m_new) || isnan(l_glob)) any_nan = true;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) acc[i] *= alpha;
        }
    }

    if (lane == 0) bw_store_lse(lse_out, cfg, row, qh, m_glob, l_glob, any_nan);
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, any_nan ? NAN : (acc[i] * inv_l));
        }
    }
}

/* ================================================================== Hadamard-Rotated i4r/i6r/i6-4r Decode & Split-KV
 *
 * Lane l holds VPL = HD/32 contiguous elements d = lane*VPL + j in the rotated domain:
 *   - Query prologue applies bw_kvr::fwd<HD> ONCE per (row, q_head).
 *   - GQA decode (gqa in [2..16], HD in {32, 64, 128, 256, 512}): 1 warp per Q-head, warp 0
 *     unpacks K (K_BITS) and warp 1 unpacks V (V_BITS) in parallel into transposed SMEM
 *     [j * 32 + lane] (0 bank conflicts!) with mandatory dual __syncthreads().
 *   - Split-KV writes coalesced scratch[j * 32 + lane] in the rotated domain; combine_rot_kernel
 *     merges all splits and runs bw_kvr::inv<HD> ONCE (skipping WHT on NaN).
 */
template <int HD, int K_BITS, int V_BITS, bool BS16>
__device__ __forceinline__ void bw_attn_kv_range_rot(
    const float (&q_reg)[HD / 32], float (&acc)[HD / 32], float& m_max, float& l_sum,
    const uint8_t* kv, const int32_t* bt_row,
    int64_t kvh, int64_t k_lo, int64_t k_hi,
    int tree, int64_t base, uint64_t tmask,
    int lane, const AttnPagedCfg& cfg) {
    constexpr int VPL = HD / 32;
    for (int64_t k_pos = k_lo; k_pos < k_hi; ++k_pos) {
        if (tree && k_pos >= base) {
            const int64_t rel = k_pos - base;
            if (rel >= 64 || !((tmask >> rel) & 1ull)) continue;
        }
        const int64_t blk_idx = BS16 ? (k_pos >> 4) : (k_pos / cfg.block_size);
        const int64_t blk_off = BS16 ? (k_pos & 15) : (k_pos % cfg.block_size);
        if (blk_idx < 0 || blk_idx >= cfg.max_blocks) break;
        const int32_t phys_blk = bt_row[blk_idx * cfg.bt_cs];
        if (phys_blk < 0 || phys_blk >= cfg.kv_blocks) continue;

        const uint8_t* rp = kv + static_cast<int64_t>(phys_blk) * cfg.kv_sb
                          + kvh * cfg.kv_sh + blk_off * cfg.kv_so;
        float kv_v[VPL];
        bw_kvr::unpack_lane_kv<HD, K_BITS, V_BITS, 0>(rp, lane, kv_v);
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < VPL; ++j) partial = fmaf(q_reg[j], kv_v[j], partial);
        const float score = bw::warp_sum_f32(partial) * cfg.scale;
        if (score == -INFINITY) continue;

        const float m_new = (isnan(m_max) || isnan(score)) ? NAN : fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        bw_kvr::unpack_lane_kv<HD, K_BITS, V_BITS, 1>(rp, lane, kv_v);
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[j] = fmaf(p_val, kv_v[j], acc[j] * alpha);
    }
}

template <int HD, int K_BITS, int V_BITS, bool BS16>
__global__ void bw_attn_paged_rot_kernel(const void* q, const uint8_t* kv,
                                         const int32_t* block_table, const void* seqused,
                                         const void* cu_seqlens, const void* tpar,
                                         const void* sinks, void* out, void* lse_out,
                                         AttnPagedCfg cfg) {
    constexpr int VPL = HD / 32;
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= cfg.rows * cfg.q_heads) return;

    const int64_t qh  = warp_id % cfg.q_heads;
    const int64_t row = warp_id / cfg.q_heads;
    const int64_t kvh = qh / cfg.gqa;

    const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid) return;

    float q_reg[VPL];
    float acc[VPL];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        q_reg[j] = bw::ld_dt(cfg.q_v.dtype, q, q_base + d * cfg.q_ds);
        acc[j]   = 0.0f;
    }
    bw_kvr::fwd<HD>(q_reg, lane, cfg.wht_norm, cfg.rot_mask & 1);

    const int32_t* bt_row = block_table + qb.seq * cfg.bt_pitch;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    if (qb.k_lo < qb.k_hi) {
        bw_attn_kv_range_rot<HD, K_BITS, V_BITS, BS16>(q_reg, acc, m_max, l_sum, kv, bt_row, kvh,
                                                       qb.k_lo, qb.k_hi, qb.tree, qb.base, qb.tmask,
                                                       lane, cfg);
    }

    const bool has_keys = (l_sum > 0.0f) || isnan(m_max) || isnan(l_sum);
    if (cfg.has_sinks && has_keys) {
        const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
        if (isnan(sk)) {
            m_max = NAN; l_sum = NAN;
        } else if (sk > -INFINITY) {
            const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            l_sum = l_sum * alpha + expf(sk - m_new);
            m_max = m_new;
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[j] *= alpha;
        }
    }

    const bool bad = (__any_sync(0xffffffffu, isnan(m_max) || isnan(l_sum)) != 0);
    if (lane == 0) bw_store_lse(lse_out, cfg, row, qh, m_max, l_sum, bad);
    const bool has_out = !bad && (__all_sync(0xffffffffu, l_sum > 0.0f) != 0);
    if (has_out) {
        const float inv_l = 1.0f / l_sum;
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[j] *= inv_l;
        bw_kvr::inv<HD>(acc, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
    }
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, bad ? NAN : (has_out ? acc[j] : 0.0f));
    }
}

template <int HD, int K_BITS, int V_BITS, bool BS16>
__global__ __launch_bounds__(512, 1) void bw_attn_paged_gqa_rot_kernel(const void* q, const uint8_t* kv,
                                             const int32_t* block_table, const void* seqused,
                                             const void* cu_seqlens, const void* tpar,
                                             const void* sinks, void* out, void* lse_out,
                                             float* __restrict__ scratch, AttnPagedCfg cfg) {
    constexpr int VPL = HD / 32;
    const int64_t blk  = static_cast<int64_t>(blockIdx.x);
    const int64_t sp   = blk % cfg.n_splits;
    const int64_t rkvh = blk / cfg.n_splits;
    const int64_t kvh  = rkvh % cfg.kv_heads;
    const int64_t row  = rkvh / cfg.kv_heads;
    if (row >= cfg.rows) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int64_t qh = kvh * cfg.gqa + wid;
    const int64_t head_idx = row * cfg.q_heads + qh;

    const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid) {
        if (cfg.n_splits > 1 && lane == 0) {
            const int64_t stride_f = HD + 2;
            float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;
            dst[HD]     = -INFINITY;
            dst[HD + 1] = 0.0f;
        }
        return;
    }

    int64_t s_lo = qb.k_lo;
    int64_t s_hi = qb.k_hi;
    if (cfg.n_splits > 1) {
        const int64_t span  = (qb.k_hi > qb.k_lo) ? (qb.k_hi - qb.k_lo) : 0;
        const int64_t chunk = (span + cfg.n_splits - 1) / cfg.n_splits;
        s_lo = qb.k_lo + sp * chunk;
        s_hi = (s_lo + chunk < qb.k_hi) ? (s_lo + chunk) : qb.k_hi;
        if (s_lo >= s_hi) {
            if (lane == 0) {
                const int64_t stride_f = HD + 2;
                float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;
                dst[HD]     = -INFINITY;
                dst[HD + 1] = 0.0f;
            }
            return;
        }
    }

    float q_reg[VPL];
    float acc[VPL];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        q_reg[j] = bw::ld_dt(cfg.q_v.dtype, q, q_base + d * cfg.q_ds);
        acc[j]   = 0.0f;
    }
    bw_kvr::fwd<HD>(q_reg, lane, cfg.wht_norm, cfg.rot_mask & 1);

    const int32_t* bt_row = block_table + qb.seq * cfg.bt_pitch;
    /* Transposed SMEM [j * 32 + lane]: 0-way bank conflicts for ALL HD in {32..512}! */
    __shared__ float s_k[VPL * 32];
    __shared__ float s_v[VPL * 32];

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int64_t k_pos = s_lo; k_pos < s_hi; ++k_pos) {
        if (qb.tree && k_pos >= qb.base) {
            const int64_t rel = k_pos - qb.base;
            if (rel >= 64 || !((qb.tmask >> rel) & 1ull)) continue;
        }
        const int64_t blk_idx = BS16 ? (k_pos >> 4) : (k_pos / cfg.block_size);
        const int64_t blk_off = BS16 ? (k_pos & 15) : (k_pos % cfg.block_size);
        if (blk_idx < 0 || blk_idx >= cfg.max_blocks) break;
        const int32_t phys_blk = bt_row[blk_idx * cfg.bt_cs];
        if (phys_blk < 0 || phys_blk >= cfg.kv_blocks) continue;

        const uint8_t* rp = kv + static_cast<int64_t>(phys_blk) * cfg.kv_sb
                          + kvh * cfg.kv_sh + blk_off * cfg.kv_so;

        /* Parallel cooperative unpack: warp 0 -> K (K_BITS), warp 1 -> V (V_BITS) (gqa >= 2). */
        if (wid < 2) {
            float tmp[VPL];
            if (wid == 0) bw_kvr::unpack_lane_kv<HD, K_BITS, V_BITS, 0>(rp, lane, tmp);
            else          bw_kvr::unpack_lane_kv<HD, K_BITS, V_BITS, 1>(rp, lane, tmp);
            float* dst_s = (wid == 0) ? s_k : s_v;
#pragma unroll
            for (int j = 0; j < VPL; ++j) dst_s[j * 32 + lane] = tmp[j];
        }
        __syncthreads();  /* Barrier 1: s_k / s_v visible to all gqa warps */

        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < VPL; ++j) partial = fmaf(q_reg[j], s_k[j * 32 + lane], partial);
        const float score = bw::warp_sum_f32(partial) * cfg.scale;
        if (score != -INFINITY) {
            const float m_new = (isnan(m_max) || isnan(score)) ? NAN : fmaxf(m_max, score);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
            l_sum = l_sum * alpha + p_val;
            m_max = m_new;
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[j] = fmaf(p_val, s_v[j * 32 + lane], acc[j] * alpha);
        }
        __syncthreads();  /* Barrier 2 (MANDATORY): prevent next k_pos overwriting s_k/s_v */
    }

    if (cfg.n_splits > 1) {
        const int64_t stride_f = HD + 2;
        float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;
#pragma unroll
        for (int j = 0; j < VPL; ++j) dst[j * 32 + lane] = acc[j];
        if (lane == 0) {
            dst[HD]     = m_max;
            dst[HD + 1] = l_sum;
        }
        return;
    }

    const bool has_keys = (l_sum > 0.0f) || isnan(m_max) || isnan(l_sum);
    if (cfg.has_sinks && has_keys) {
        const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
        if (isnan(sk)) {
            m_max = NAN; l_sum = NAN;
        } else if (sk > -INFINITY) {
            const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            l_sum = l_sum * alpha + expf(sk - m_new);
            m_max = m_new;
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[j] *= alpha;
        }
    }

    const bool bad = (__any_sync(0xffffffffu, isnan(m_max) || isnan(l_sum)) != 0);
    if (lane == 0) bw_store_lse(lse_out, cfg, row, qh, m_max, l_sum, bad);
    const bool has_out = !bad && (__all_sync(0xffffffffu, l_sum > 0.0f) != 0);
    if (has_out) {
        const float inv_l = 1.0f / l_sum;
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[j] *= inv_l;
        bw_kvr::inv<HD>(acc, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
    }
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, bad ? NAN : (has_out ? acc[j] : 0.0f));
    }
}

template <int HD, int K_BITS, int V_BITS, bool BS16>
__global__ void bw_attn_paged_splitk_rot_kernel(const void* q, const uint8_t* kv,
                                                const int32_t* block_table, const void* seqused,
                                                const void* cu_seqlens, const void* tpar,
                                                float* __restrict__ scratch, AttnPagedCfg cfg) {
    constexpr int VPL = HD / 32;
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= cfg.rows * cfg.q_heads * cfg.n_splits) return;

    const int64_t sp       = warp_id % cfg.n_splits;
    const int64_t head_idx = warp_id / cfg.n_splits;
    const int64_t qh       = head_idx % cfg.q_heads;
    const int64_t row      = head_idx / cfg.q_heads;
    const int64_t kvh      = qh / cfg.gqa;

    const int64_t stride_f = HD + 2;
    float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;

    const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid || qb.k_lo >= qb.k_hi) {
        if (lane == 0) { dst[HD] = -INFINITY; dst[HD + 1] = 0.0f; }
        return;
    }

    const int64_t span  = qb.k_hi - qb.k_lo;
    const int64_t chunk = (span + cfg.n_splits - 1) / cfg.n_splits;
    const int64_t s_lo  = qb.k_lo + sp * chunk;
    const int64_t s_hi  = (s_lo + chunk < qb.k_hi) ? (s_lo + chunk) : qb.k_hi;
    if (s_lo >= s_hi) {
        if (lane == 0) { dst[HD] = -INFINITY; dst[HD + 1] = 0.0f; }
        return;
    }

    float q_reg[VPL];
    float acc[VPL];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        q_reg[j] = bw::ld_dt(cfg.q_v.dtype, q, q_base + d * cfg.q_ds);
        acc[j]   = 0.0f;
    }
    bw_kvr::fwd<HD>(q_reg, lane, cfg.wht_norm, cfg.rot_mask & 1);

    const int32_t* bt_row = block_table + qb.seq * cfg.bt_pitch;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    bw_attn_kv_range_rot<HD, K_BITS, V_BITS, BS16>(q_reg, acc, m_max, l_sum, kv, bt_row, kvh,
                                                   s_lo, s_hi, qb.tree, qb.base, qb.tmask, lane, cfg);

#pragma unroll
    for (int j = 0; j < VPL; ++j) dst[j * 32 + lane] = acc[j];
    if (lane == 0) { dst[HD] = m_max; dst[HD + 1] = l_sum; }
}

template <int HD>
__global__ void bw_attn_paged_combine_rot_kernel(const float* __restrict__ scratch,
                                                 const void* cu_seqlens,
                                                 const void* sinks,
                                                 void* out, void* lse_out,
                                                 AttnPagedCfg cfg) {
    constexpr int VPL = HD / 32;
    const int64_t head_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (head_idx >= cfg.rows * cfg.q_heads) return;

    const int64_t qh  = head_idx % cfg.q_heads;
    const int64_t row = head_idx / cfg.q_heads;
    if (cu_seqlens) {
        if (!bw_row_in_cu(row, cu_seqlens, cfg, nullptr, nullptr, nullptr)) return;
    }

    const int64_t stride_f = HD + 2;
    const float* base_p = scratch + head_idx * cfg.n_splits * stride_f;

    float m_glob = -INFINITY;
    bool any_nan = false;
    bool has_keys = false;
    for (int sp = 0; sp < cfg.n_splits; ++sp) {
        const float ms = base_p[sp * stride_f + HD];
        const float ls = base_p[sp * stride_f + HD + 1];
        if (isnan(ms) || isnan(ls)) { any_nan = true; has_keys = true; continue; }
        if (ls > 0.0f) {
            has_keys = true;
            if (ms > m_glob) m_glob = ms;
        }
    }

    float acc[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) acc[j] = 0.0f;

    float l_glob = 0.0f;
    if (!any_nan && m_glob > -INFINITY) {
        for (int sp = 0; sp < cfg.n_splits; ++sp) {
            const float* src = base_p + sp * stride_f;
            const float ms   = src[HD];
            const float ls   = src[HD + 1];
            if (!(ls > 0.0f) || ms == -INFINITY) continue;
            const float w = expf(ms - m_glob);
            l_glob += ls * w;
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[j] = fmaf(src[j * 32 + lane], w, acc[j]);
        }
        if (isnan(l_glob)) any_nan = true;
    }

    if (cfg.has_sinks && has_keys && !any_nan) {
        const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
        if (isnan(sk)) {
            any_nan = true;
        } else if (sk > -INFINITY) {
            const float m_new = fmaxf(m_glob, sk);
            const float alpha = (m_glob == -INFINITY) ? 0.0f : expf(m_glob - m_new);
            l_glob = l_glob * alpha + expf(sk - m_new);
            m_glob = m_new;
            if (isnan(m_new) || isnan(l_glob)) any_nan = true;
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[j] *= alpha;
        }
    }

    const bool bad = (__any_sync(0xffffffffu, any_nan) != 0);
    if (lane == 0) bw_store_lse(lse_out, cfg, row, qh, m_glob, l_glob, bad);
    const bool has_out = !bad && (__all_sync(0xffffffffu, l_glob > 0.0f) != 0);
    if (has_out) {
        const float inv_l = 1.0f / l_glob;
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[j] *= inv_l;
        bw_kvr::inv<HD>(acc, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
    }
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, bad ? NAN : (has_out ? acc[j] : 0.0f));
    }
}

/* ================================================================== SM120 Tensor-Core FA2 Paged Attention
 *
 * FA2-style tiled paged attention for prefill / mixed / tree-verify rows (q_len * gqa >= 16):
 *   - BM = 64 GQA-packed Q-items per CTA (4 warps x 16 rows), BN = 32 KV tokens per tile.
 *   - Q stays in MMA registers (`q_frag[HD_PAD/16][4]`); K (`sK`) and transposed V (`sV_T`) are
 *     gathered cooperatively through `block_table` into padded bank-conflict-free SMEM.
 *   - Supports BF16, I8 (per-slot f16 K/V scales), and F8E4M3 (exact E4M3->BF16 + k/v_descale).
 *   - Exact FP32 online softmax in registers (`m_max`, `l_sum`, `alpha`) with zero SMEM staging for
 *     P, causal + sliding-window + tree verify (`tmask`) masking, and per-head attention sinks.
 *   - Cross-sequence isolation in ragged/mixed batches (`cu_seqlens != nullptr`) via distinct-seq
 *     loop with masked accumulate on boundary warps.
 */
__device__ __forceinline__ uint32_t bw_ld_u32_pair(const uint16_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
}

/* Bank-conflict-free XOR column swizzle for sV_T[HD][BN+8]:
 * preserves even/odd (2p, 2p+1) pairing for 32-bit bw_ld_u32_pair reads (0-way conflict on read!)
 * while eliminating 32-way bank conflicts during V-unpack writes. */
__device__ __forceinline__ int bw_sv_swiz32(int d, int col) {
    return col ^ (((d >> 3) & 15) << 1);
}

__device__ __forceinline__ int bw_sv_swiz16(int d, int col) {
    return col ^ (((d >> 3) & 7) << 1);
}

template <int HD_PAD, int K_BITS, int V_BITS, bool BS16, bool SPLIT_KV = false>
__global__ __launch_bounds__(128, 2) void bw_attn_paged_tc_kernel(
    const void* q, const void* kv,
    const int32_t* block_table, const void* seqused,
    const void* k_descale, const void* v_descale,
    const void* cu_seqlens, const void* tpar,
    const void* sinks, void* out, void* lse_out,
    float* __restrict__ scratch, AttnPagedCfg cfg) {
    constexpr int ROT_BITS   = K_BITS;
    constexpr int BM         = bw_attn::kTcBlockM;   /* 64 */
    constexpr int BN         = bw_attn::kTcBlockN;   /* 32 */
    constexpr int K_TILES    = HD_PAD / 16;
    constexpr int D_BLKS     = HD_PAD / 8;
    constexpr int SK_HSTRIDE = HD_PAD + 8;           /* bf16 stride along d (+8 pad, 16B-aligned) */
    constexpr int SV_HSTRIDE = BN + 8;               /* 40 bf16 (= 80 B, 16B-aligned) along n */

    /* Keep sQ + sK + sV_T in SMEM (unioned with epilogue wht): 0 q_frag regs -> 0 B spills! */
    union SmemUnion {
        struct {
            alignas(16) uint16_t sQ[BM][SK_HSTRIDE];
            alignas(16) uint16_t sK[BN][SK_HSTRIDE];
            alignas(16) uint16_t sV_T[HD_PAD][SV_HSTRIDE];
        } kv;
        alignas(16) float wht[16][HD_PAD + 4];
    };
    __shared__ SmemUnion smem;
    __shared__ float    s_ksc[BN];
    __shared__ float    s_vsc[BN];
    __shared__ int      s_valid_k[BN];
    __shared__ int      s_v_nf[4];
    __shared__ int      s_bad_row[16];
    __shared__ float    s_eff_scale;

    __shared__ int64_t  s_row[BM];
    __shared__ int64_t  s_qh[BM];
    __shared__ int64_t  s_seq[BM];
    __shared__ int64_t  s_klo[BM];
    __shared__ int64_t  s_khi[BM];
    __shared__ int64_t  s_base[BM];
    __shared__ uint64_t s_tmask[BM];
    __shared__ int      s_tree[BM];
    __shared__ int      s_valid_q[BM];
    __shared__ int64_t  s_seq_list[BM];
    __shared__ int      s_n_seqs;
    __shared__ int64_t  s_tile_klo;
    __shared__ int64_t  s_tile_khi;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;       /* 0..3 */
    const int lane = tid & 31;
    const int grp  = lane >> 2;      /* 0..7 */
    const int tg   = lane & 3;       /* 0..3 */

    const int64_t raw_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t sp      = SPLIT_KV ? (raw_blk % cfg.n_splits) : 0;
    const int64_t blk     = SPLIT_KV ? (raw_blk / cfg.n_splits) : raw_blk;
    int64_t kvh = 0;
    int64_t item_base = 0;
    int64_t item_limit = 0;
    int64_t row_base = 0;

    if (!cu_seqlens) {
        const int64_t items_per_seq = cfg.fixed_q_len * cfg.gqa;
        const int64_t tiles_per_seq = (items_per_seq + BM - 1) / BM;
        const int64_t tile_in_seq   = blk % tiles_per_seq;
        const int64_t rem           = blk / tiles_per_seq;
        kvh                         = rem % cfg.kv_heads;
        const int64_t seq_fixed     = rem / cfg.kv_heads;
        if (seq_fixed >= cfg.n_seq) return;
        item_base  = tile_in_seq * BM;
        item_limit = items_per_seq;
        row_base   = seq_fixed * cfg.fixed_q_len;
    } else {
        const int64_t total_items = cfg.rows * cfg.gqa;
        const int64_t n_tiles     = (total_items + BM - 1) / BM;
        const int64_t tile_idx    = blk % n_tiles;
        kvh                       = blk / n_tiles;
        if (kvh >= cfg.kv_heads) return;
        item_base  = tile_idx * BM;
        item_limit = total_items;
        row_base   = 0;
    }

    /* 1. Compute per-item QueryBounds in parallel for the BM=64 tile. */
    if (tid < BM) {
        const int64_t q_item = item_base + tid;
        if (q_item < item_limit) {
            const int64_t row = row_base + (q_item / cfg.gqa);
            const int64_t qh  = kvh * cfg.gqa + (q_item % cfg.gqa);
            const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
            s_row[tid]     = row;
            s_qh[tid]      = qh;
            s_seq[tid]     = qb.seq;
            s_klo[tid]     = qb.k_lo;
            s_khi[tid]     = qb.k_hi;
            s_base[tid]    = qb.base;
            s_tmask[tid]   = qb.tmask;
            s_tree[tid]    = qb.tree;
            s_valid_q[tid] = qb.valid;
        } else {
            s_row[tid]     = 0;
            s_qh[tid]      = 0;
            s_seq[tid]     = -1;
            s_klo[tid]     = 0;
            s_khi[tid]     = 0;
            s_base[tid]    = 0;
            s_tmask[tid]   = 0;
            s_tree[tid]    = 0;
            s_valid_q[tid] = 0;
        }
    }
    __syncthreads();

    /* Collect distinct valid sequences present in this tile (1 sequence on uniform/prefill tiles). */
    if (tid == 0) {
        int ns = 0;
        for (int m = 0; m < BM; ++m) {
            if (!s_valid_q[m]) continue;
            const int64_t sq = s_seq[m];
            bool seen = false;
            for (int k = 0; k < ns; ++k) {
                if (s_seq_list[k] == sq) { seen = true; break; }
            }
            if (!seen) s_seq_list[ns++] = sq;
        }
        s_n_seqs = ns;
    }
    __syncthreads();

    const int n_seqs = s_n_seqs;
    if (n_seqs == 0) return;

    /* 2. Load Q into smem.kv.sQ[BM][SK_HSTRIDE] ONCE (warp-local WHT for ROT_BITS != 0!). */
    const int wm = wid * 16;
    const int r0 = wm + grp;
    const int r1 = wm + grp + 8;

    const bool valid0 = (s_valid_q[r0] != 0);
    const bool valid1 = (s_valid_q[r1] != 0);
    {
        const uint16_t* q_u16 = static_cast<const uint16_t*>(q);
        for (int r = wid; r < BM; r += 4) {
            if constexpr (ROT_BITS != 0) {
                constexpr int VPL = HD_PAD / 32;
                float qv[VPL];
                if (s_valid_q[r]) {
                    const int64_t qb_i = bw::rowoff(cfg.q_v, s_row[r], cfg.q_heads * cfg.head_dim)
                                       + s_qh[r] * cfg.q_head_stride;
#pragma unroll
                    for (int j = 0; j < VPL; ++j)
                        qv[j] = bw::bf16_to_f32(q_u16[qb_i + static_cast<int64_t>(lane * VPL + j) * cfg.q_ds]);
                    bw_kvr::fwd<HD_PAD>(qv, lane, cfg.wht_norm, cfg.rot_mask & 1);
                } else {
#pragma unroll
                    for (int j = 0; j < VPL; ++j) qv[j] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < VPL; ++j) smem.kv.sQ[r][lane * VPL + j] = bw::f32_to_bf16(qv[j]);
            } else {
                if (s_valid_q[r]) {
                    const int64_t qb_i = bw::rowoff(cfg.q_v, s_row[r], cfg.q_heads * cfg.head_dim)
                                       + s_qh[r] * cfg.q_head_stride;
                    for (int d = lane; d < HD_PAD; d += 32)
                        smem.kv.sQ[r][d] = (d < cfg.head_dim) ? q_u16[qb_i + static_cast<int64_t>(d) * cfg.q_ds] : 0u;
                } else {
                    for (int d = lane; d < HD_PAD; d += 32) smem.kv.sQ[r][d] = 0u;
                }
            }
        }
    }
    __syncthreads();

    /* Running FP32 online softmax state & output accumulators in registers. */
    float m_max0 = -INFINITY, l_sum0 = 0.0f;
    float m_max1 = -INFINITY, l_sum1 = 0.0f;
    float o_acc[D_BLKS][4];
#pragma unroll
    for (int db = 0; db < D_BLKS; ++db) {
        o_acc[db][0] = 0.0f; o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f; o_acc[db][3] = 0.0f;
    }

    /* 3. Iterate over each distinct sequence present in the tile. */
    for (int si = 0; si < n_seqs; ++si) {
        const int64_t cur_seq = s_seq_list[si];
        if (tid == 0) {
            int64_t klo = INT64_MAX;
            int64_t khi = 0;
            for (int m = 0; m < BM; ++m) {
                if (s_valid_q[m] && s_seq[m] == cur_seq && s_klo[m] < s_khi[m]) {
                    if (s_klo[m] < klo) klo = s_klo[m];
                    if (s_khi[m] > khi) khi = s_khi[m];
                }
            }
            int64_t t_klo = (klo == INT64_MAX) ? 0 : klo;
            int64_t t_khi = (klo == INT64_MAX) ? 0 : khi;
            if constexpr (SPLIT_KV) {
                if (t_klo < t_khi) {
                    const int64_t sp_loc   = static_cast<int64_t>(blockIdx.x) % cfg.n_splits;
                    const int64_t n_ktiles = (t_khi - t_klo + BN - 1) / BN;
                    const int64_t c_tiles  = (n_ktiles + cfg.n_splits - 1) / cfg.n_splits;
                    t_klo = t_klo + sp_loc * c_tiles * BN;
                    t_khi = (t_klo + c_tiles * BN < t_khi) ? (t_klo + c_tiles * BN) : t_khi;
                }
            }
            s_tile_klo = t_klo;
            s_tile_khi = t_khi;
            const float kd = (ROT_BITS == 0 && cfg.kv_dt != RAD_I8 && cfg.has_kdes)
                           ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, cur_seq, cfg.kv_heads, kvh)
                           : 1.0f;
            s_eff_scale = cfg.scale * kd;
        }
        __syncthreads();

        const int64_t tile_klo = s_tile_klo;
        const int64_t tile_khi = s_tile_khi;
        if (tile_klo >= tile_khi) {
            __syncthreads();
            continue;
        }

        const bool r0_active = valid0 && (s_seq[r0] == cur_seq);
        const bool r1_active = valid1 && (s_seq[r1] == cur_seq);
        const bool warp_active = (__ballot_sync(0xffffffffu, r0_active || r1_active) != 0u);
        const int32_t* bt_row = block_table + cur_seq * cfg.bt_pitch;
        const uint32_t bs_u32 = static_cast<uint32_t>(cfg.block_size);

        for (int64_t k_tile = tile_klo; k_tile < tile_khi; k_tile += BN) {
            bool warp_v_nf = false;
            for (int n = wid; n < BN; n += 4) {
                const int64_t k_pos = k_tile + n;
                int32_t phys_blk = -1;
                int64_t blk_off  = 0;
                if (k_pos < tile_khi) {
                    const uint32_t kp_u  = static_cast<uint32_t>(k_pos);
                    const int64_t blk_idx = BS16 ? (k_pos >> 4) : static_cast<int64_t>(kp_u / bs_u32);
                    blk_off               = BS16 ? (k_pos & 15) : static_cast<int64_t>(kp_u % bs_u32);
                    if (blk_idx >= 0 && blk_idx < cfg.max_blocks) {
                        phys_blk = bt_row[blk_idx * cfg.bt_cs];
                    }
                }
                const bool k_ok = (phys_blk >= 0 && phys_blk < cfg.kv_blocks);
                if (lane == 0) s_valid_k[n] = k_ok ? 1 : 0;

                if (k_ok) {
                    const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb
                                         + kvh * cfg.kv_sh
                                         + blk_off * cfg.kv_so;
                    if constexpr (ROT_BITS != 0) {
                        constexpr int VPL = HD_PAD / 32;
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        const float k_sc = bw_kvr::load_scale_kv<HD_PAD, K_BITS, V_BITS, 0>(rp);
                        const float v_sc = bw_kvr::load_scale_kv<HD_PAD, K_BITS, V_BITS, 1>(rp);
                        if (lane == 0) {
                            s_ksc[n] = k_sc;
                            s_vsc[n] = v_sc;
                            if (!isfinite(v_sc)) warp_v_nf = true;
                        }
                        uint16_t kb[VPL], vb[VPL];
                        bw_kvr::unpack_lane_bf16_unscaled_kv<HD_PAD, K_BITS, V_BITS, 0>(rp, lane, k_sc, kb);
                        bw_kvr::unpack_lane_bf16_unscaled_kv<HD_PAD, K_BITS, V_BITS, 1>(rp, lane, v_sc, vb);
#pragma unroll
                        for (int j = 0; j < VPL; ++j) {
                            const int d = lane * VPL + j;
                            smem.kv.sK[n][d] = kb[j];
                            smem.kv.sV_T[d][bw_sv_swiz32(d, n)] = vb[j];
                        }
                    } else if (cfg.kv_dt == RAD_BF16) {
                        if (lane == 0) { s_ksc[n] = 1.0f; s_vsc[n] = 1.0f; }
                        const uint16_t* kv16 = static_cast<const uint16_t*>(kv);
                        for (int d = lane; d < HD_PAD; d += 32) {
                            const uint16_t kv_b = (d < cfg.head_dim)
                                                ? kv16[kv_row + static_cast<int64_t>(d) * cfg.kv_sd] : 0u;
                            const uint16_t vv_b = (d < cfg.head_dim)
                                                ? kv16[kv_row + (cfg.head_dim + d) * cfg.kv_sd] : 0u;
                            if ((vv_b & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                            smem.kv.sK[n][d] = kv_b;
                            smem.kv.sV_T[d][bw_sv_swiz32(d, n)] = vv_b;
                        }
                    } else if (cfg.kv_dt == RAD_F8E4M3) {
                        if (lane == 0) { s_ksc[n] = 1.0f; s_vsc[n] = 1.0f; }
                        const uint8_t* kv8 = static_cast<const uint8_t*>(kv);
                        for (int d = lane; d < HD_PAD; d += 32) {
                            const uint16_t kv_b = (d < cfg.head_dim)
                                                ? bw_e4m3_to_bf16(kv8[kv_row + static_cast<int64_t>(d) * cfg.kv_sd]) : 0u;
                            const uint16_t vv_b = (d < cfg.head_dim)
                                                ? bw_e4m3_to_bf16(kv8[kv_row + (cfg.head_dim + d) * cfg.kv_sd]) : 0u;
                            if ((vv_b & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                            smem.kv.sK[n][d] = kv_b;
                            smem.kv.sV_T[d][bw_sv_swiz32(d, n)] = vv_b;
                        }
                    } else { /* RAD_I8 */
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        if (lane == 0) {
                            s_ksc[n] = bw_load_i8_slot_scale(rp, cfg.head_dim, 0);
                            const float vs = bw_load_i8_slot_scale(rp, cfg.head_dim, 1);
                            s_vsc[n] = vs;
                            if (!isfinite(vs)) warp_v_nf = true;
                        }
                        const int8_t* kp = reinterpret_cast<const int8_t*>(rp);
                        const int8_t* vp = kp + cfg.head_dim;
                        for (int d = lane; d < HD_PAD; d += 32) {
                            const uint16_t kv_b = (d < cfg.head_dim) ? bw_i8_to_bf16(kp[d]) : 0u;
                            const uint16_t vv_b = (d < cfg.head_dim) ? bw_i8_to_bf16(vp[d]) : 0u;
                            smem.kv.sK[n][d] = kv_b;
                            smem.kv.sV_T[d][bw_sv_swiz32(d, n)] = vv_b;
                        }
                    }
                } else {
                    if (lane == 0) { s_ksc[n] = 1.0f; s_vsc[n] = 0.0f; }
                    for (int d = lane; d < HD_PAD; d += 32) {
                        smem.kv.sK[n][d] = 0u;
                        smem.kv.sV_T[d][bw_sv_swiz32(d, n)] = 0u;
                    }
                }
            }
            const int any_v_nf = (__ballot_sync(0xffffffffu, warp_v_nf) != 0u) ? 1 : 0;
            if (lane == 0) s_v_nf[wid] = any_v_nf;
            __syncthreads();
            const bool tile_v_nonfinite = ((s_v_nf[0] | s_v_nf[1] | s_v_nf[2] | s_v_nf[3]) != 0);

            if (warp_active) {
                /* 3a. S = Q @ K^T streaming Q from smem.kv.sQ (4 regs instead of 32!). */
                float s_acc[4][4] = {
                    { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f },
                    { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f }
                };
#pragma unroll 1
                for (int kt = 0; kt < K_TILES; ++kt) {
                    const int koff = kt * 16;
                    const uint32_t a0 = bw_ld_u32_pair(&smem.kv.sQ[r0][koff + tg * 2]);
                    const uint32_t a1 = bw_ld_u32_pair(&smem.kv.sQ[r1][koff + tg * 2]);
                    const uint32_t a2 = bw_ld_u32_pair(&smem.kv.sQ[r0][koff + tg * 2 + 8]);
                    const uint32_t a3 = bw_ld_u32_pair(&smem.kv.sQ[r1][koff + tg * 2 + 8]);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const uint32_t b0 = bw_ld_u32_pair(&smem.kv.sK[nt * 8 + grp][koff + tg * 2]);
                        const uint32_t b1 = bw_ld_u32_pair(&smem.kv.sK[nt * 8 + grp][koff + tg * 2 + 8]);
                        bw_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                             a0, a1, a2, a3, b0, b1);
                    }
                }

                /* 3b. Apply scale, per-slot K scale, and exact causal/window/tree mask + tile_vmax. */
                float m_tile0 = -INFINITY, m_tile1 = -INFINITY;
                float tile_vmax0 = 0.0f, tile_vmax1 = 0.0f;
                uint32_t vis_mask0 = 0u, vis_mask1 = 0u;
                const float eff_scale = s_eff_scale;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int col = nt * 8 + tg * 2 + c;
                        const int bit = nt * 2 + c;
                        const int64_t k_pos = k_tile + col;
                        const bool k_ok = (s_valid_k[col] != 0);
                        const float sc_k = eff_scale * s_ksc[col];
                        const float avs  = fabsf(s_vsc[col]);

                        const bool vis0 = r0_active && k_ok &&
                                          bw_attn::key_visible(k_pos, s_klo[r0], s_khi[r0], s_tree[r0], s_base[r0], s_tmask[r0]);
                        const float sv0 = vis0 ? (s_acc[nt][c] * sc_k) : -INFINITY;
                        s_acc[nt][c] = sv0;
                        if (vis0 && (sv0 != -INFINITY || isnan(sv0))) {
                            vis_mask0 |= (1u << bit);
                            m_tile0 = bw_nan_fmaxf(m_tile0, sv0);
                            if (isfinite(avs)) tile_vmax0 = fmaxf(tile_vmax0, avs);
                        }

                        const bool vis1 = r1_active && k_ok &&
                                          bw_attn::key_visible(k_pos, s_klo[r1], s_khi[r1], s_tree[r1], s_base[r1], s_tmask[r1]);
                        const float sv1 = vis1 ? (s_acc[nt][2 + c] * sc_k) : -INFINITY;
                        s_acc[nt][2 + c] = sv1;
                        if (vis1 && (sv1 != -INFINITY || isnan(sv1))) {
                            vis_mask1 |= (1u << bit);
                            m_tile1 = bw_nan_fmaxf(m_tile1, sv1);
                            if (isfinite(avs)) tile_vmax1 = fmaxf(tile_vmax1, avs);
                        }
                    }
                }

                /* Reduce tile row-max & tile_vmax across the 4 lanes owning the same Q row (grp). */
                m_tile0 = bw_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
                m_tile0 = bw_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
                m_tile1 = bw_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
                m_tile1 = bw_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 1));
                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 2));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 1));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 2));

                /* 100% immune to 0/0, Inf*0, and subnormal-reciprocal overflow NaNs! */
                const float raw_inv0  = (!tile_v_nonfinite && tile_vmax0 > 0.0f && isfinite(tile_vmax0))
                                      ? (1.0f / tile_vmax0) : 0.0f;
                const float raw_inv1  = (!tile_v_nonfinite && tile_vmax1 > 0.0f && isfinite(tile_vmax1))
                                      ? (1.0f / tile_vmax1) : 0.0f;
                const float inv_vmax0 = isfinite(raw_inv0) ? raw_inv0 : 0.0f;
                const float inv_vmax1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;

                /* 3c. Online FP32 softmax update + O rescaling + in-place P * v_sc preparation. */
                const bool upd0 = r0_active && (m_tile0 != -INFINITY || isnan(m_tile0));
                const bool upd1 = r1_active && (m_tile1 != -INFINITY || isnan(m_tile1));

                float m_new0 = m_max0, alpha0 = 1.0f, l_tile0 = 0.0f;
                if (upd0) {
                    m_new0 = bw_nan_fmaxf(m_max0, m_tile0);
                    alpha0 = (m_max0 == -INFINITY) ? 0.0f : expf(m_max0 - m_new0);
#pragma unroll
                    for (int db = 0; db < D_BLKS; ++db) {
                        o_acc[db][0] *= alpha0;
                        o_acc[db][1] *= alpha0;
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if ((vis_mask0 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new0) ? NAN : expf(s_acc[nt][c] - m_new0);
                                l_tile0 += pv;
                                const float vs = s_vsc[nt * 8 + tg * 2 + c];
                                s_acc[nt][c] = bw_scale_p_v(pv, vs, tile_vmax0, inv_vmax0, tile_v_nonfinite);
                            } else {
                                s_acc[nt][c] = 0.0f;
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; }
                }

                float m_new1 = m_max1, alpha1 = 1.0f, l_tile1 = 0.0f;
                if (upd1) {
                    m_new1 = bw_nan_fmaxf(m_max1, m_tile1);
                    alpha1 = (m_max1 == -INFINITY) ? 0.0f : expf(m_max1 - m_new1);
#pragma unroll
                    for (int db = 0; db < D_BLKS; ++db) {
                        o_acc[db][2] *= alpha1;
                        o_acc[db][3] *= alpha1;
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if ((vis_mask1 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new1) ? NAN : expf(s_acc[nt][2 + c] - m_new1);
                                l_tile1 += pv;
                                const float vs = s_vsc[nt * 8 + tg * 2 + c];
                                s_acc[nt][2 + c] = bw_scale_p_v(pv, vs, tile_vmax1, inv_vmax1, tile_v_nonfinite);
                            } else {
                                s_acc[nt][2 + c] = 0.0f;
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) { s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
                }

                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
                if (upd0) {
                    l_sum0 = l_sum0 * alpha0 + l_tile0;
                    m_max0 = m_new0;
                }
                if (upd1) {
                    l_sum1 = l_sum1 * alpha1 + l_tile1;
                    m_max1 = m_new1;
                }

                /* 3d. O += P @ V via mma.sync.m16n8k16 (1 db at a time -> 0 extra o_tile regs!). */
                const bool any_upd = (__ballot_sync(0xffffffffu, upd0 || upd1) != 0u);
                if (any_upd) {
                    if (!tile_v_nonfinite) {
                        const bool need_mma = (__ballot_sync(0xffffffffu,
                            (upd0 && tile_vmax0 > 0.0f) || (upd1 && tile_vmax1 > 0.0f)) != 0u);
                        if (need_mma) {
                            uint32_t pa[2][4];
#pragma unroll
                            for (int ks = 0; ks < 2; ++ks) {
                                pa[ks][0] = bw_pack_bf16x2(s_acc[ks * 2 + 0][0], s_acc[ks * 2 + 0][1]);
                                pa[ks][1] = bw_pack_bf16x2(s_acc[ks * 2 + 0][2], s_acc[ks * 2 + 0][3]);
                                pa[ks][2] = bw_pack_bf16x2(s_acc[ks * 2 + 1][0], s_acc[ks * 2 + 1][1]);
                                pa[ks][3] = bw_pack_bf16x2(s_acc[ks * 2 + 1][2], s_acc[ks * 2 + 1][3]);
                            }
#pragma unroll
                            for (int db = 0; db < D_BLKS; ++db) {
                                const int d_row = db * 8 + grp;
                                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                                for (int ks = 0; ks < 2; ++ks) {
                                    const int v_koff = ks * 16;
                                    const uint32_t vb0 = bw_ld_u32_pair(&smem.kv.sV_T[d_row][bw_sv_swiz32(d_row, v_koff + tg * 2)]);
                                    const uint32_t vb1 = bw_ld_u32_pair(&smem.kv.sV_T[d_row][bw_sv_swiz32(d_row, v_koff + tg * 2 + 8)]);
                                    bw_mma_m16n8k16_bf16(t0, t1, t2, t3,
                                                         pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                                }
                                if (upd0 && tile_vmax0 > 0.0f) {
                                    o_acc[db][0] = fmaf(t0, tile_vmax0, o_acc[db][0]);
                                    o_acc[db][1] = fmaf(t1, tile_vmax0, o_acc[db][1]);
                                }
                                if (upd1 && tile_vmax1 > 0.0f) {
                                    o_acc[db][2] = fmaf(t2, tile_vmax1, o_acc[db][2]);
                                    o_acc[db][3] = fmaf(t3, tile_vmax1, o_acc[db][3]);
                                }
                                if ((db & 3) == 3) {
                                    asm volatile("" : "+r"(pa[0][0]) : "f"(o_acc[db][0]), "f"(o_acc[db][2]));
                                }
                            }
                        }
                    } else {
                        const int quad_base = grp * 4;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll 1
                            for (int src_tg = 0; src_tg < 4; ++src_tg) {
                                const int src_lane = quad_base + src_tg;
                                const uint32_t vm0 = __shfl_sync(0xffffffffu, vis_mask0, src_lane);
                                const uint32_t vm1 = __shfl_sync(0xffffffffu, vis_mask1, src_lane);
                                const float p00 = __shfl_sync(0xffffffffu, s_acc[nt][0], src_lane);
                                const float p01 = __shfl_sync(0xffffffffu, s_acc[nt][1], src_lane);
                                const float p10 = __shfl_sync(0xffffffffu, s_acc[nt][2], src_lane);
                                const float p11 = __shfl_sync(0xffffffffu, s_acc[nt][3], src_lane);
#pragma unroll 1
                                for (int c = 0; c < 2; ++c) {
                                    const int col = nt * 8 + src_tg * 2 + c;
                                    const float pv0 = (c == 0) ? p00 : p01;
                                    const float pv1 = (c == 0) ? p10 : p11;
                                    const bool act0 = upd0 && (((vm0 >> (nt * 2 + c)) & 1u) != 0u);
                                    const bool act1 = upd1 && (((vm1 >> (nt * 2 + c)) & 1u) != 0u);
                                    if (act0 || act1) {
#pragma unroll
                                        for (int db = 0; db < D_BLKS; ++db) {
                                            const int d0 = db * 8 + tg * 2;
                                            const int d1 = d0 + 1;
                                            const float v0 = bw::bf16_to_f32(smem.kv.sV_T[d0][bw_sv_swiz32(d0, col)]);
                                            const float v1 = bw::bf16_to_f32(smem.kv.sV_T[d1][bw_sv_swiz32(d1, col)]);
                                            if (act0) {
                                                o_acc[db][0] += pv0 * v0;
                                                o_acc[db][1] += pv0 * v1;
                                            }
                                            if (act1) {
                                                o_acc[db][2] += pv1 * v0;
                                                o_acc[db][3] += pv1 * v1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    /* 4. Epilogue: Split-KV partial scratch write OR full sinks/LSE/norm/WHT store. */
    if constexpr (SPLIT_KV) {
        auto store_split_row = [&](bool valid, int r_idx, float m_max, float l_sum, int half_idx) {
            if (!valid) return;
            const int64_t row      = s_row[r_idx];
            const int64_t qh       = s_qh[r_idx];
            const int64_t seq      = s_seq[r_idx];
            const int64_t head_idx = row * cfg.q_heads + qh;
            const int64_t stride_f = (ROT_BITS != 0) ? (HD_PAD + 2) : (cfg.head_dim + 2);
            float* dst = scratch + (head_idx * cfg.n_splits + sp) * stride_f;
            const float vd = (ROT_BITS == 0 && cfg.kv_dt != RAD_I8 && cfg.has_vdes)
                           ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, seq, cfg.kv_heads, kvh)
                           : 1.0f;
            if constexpr (ROT_BITS != 0) {
                constexpr int VPL = HD_PAD / 32;
#pragma unroll
                for (int db = 0; db < D_BLKS; ++db) {
                    const int d0 = db * 8 + tg * 2;
                    const int d1 = d0 + 1;
                    const float v0 = (half_idx == 0) ? o_acc[db][0] : o_acc[db][2];
                    const float v1 = (half_idx == 0) ? o_acc[db][1] : o_acc[db][3];
                    dst[(d0 & (VPL - 1)) * 32 + (d0 / VPL)] = v0;
                    dst[(d1 & (VPL - 1)) * 32 + (d1 / VPL)] = v1;
                }
                if (tg == 0) {
                    dst[HD_PAD]     = m_max;
                    dst[HD_PAD + 1] = l_sum;
                }
            } else {
#pragma unroll
                for (int db = 0; db < D_BLKS; ++db) {
                    const int d0 = db * 8 + tg * 2;
                    const float v0 = ((half_idx == 0) ? o_acc[db][0] : o_acc[db][2]) * vd;
                    const float v1 = ((half_idx == 0) ? o_acc[db][1] : o_acc[db][3]) * vd;
                    if (d0 < cfg.head_dim)     dst[d0]     = v0;
                    if (d0 + 1 < cfg.head_dim) dst[d0 + 1] = v1;
                }
                if (tg == 0) {
                    dst[cfg.head_dim]     = m_max;
                    dst[cfg.head_dim + 1] = l_sum;
                }
            }
        };
        store_split_row(valid0, r0, m_max0, l_sum0, 0);
        store_split_row(valid1, r1, m_max1, l_sum1, 1);
        return;
    }

    auto prep_row = [&](bool valid, int r_idx, float& m_max, float& l_sum, int half_idx, bool& bad_out) {
        bad_out = false;
        if (!valid) return;
        const int64_t row = s_row[r_idx];
        const int64_t qh  = s_qh[r_idx];
        const int64_t seq = s_seq[r_idx];

        const bool has_keys = (l_sum > 0.0f) || isnan(m_max) || isnan(l_sum);
        if (cfg.has_sinks && has_keys) {
            const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
            if (isnan(sk)) {
                m_max = NAN; l_sum = NAN;
            } else if (sk > -INFINITY) {
                const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                l_sum = l_sum * alpha + expf(sk - m_new);
                m_max = m_new;
#pragma unroll
                for (int db = 0; db < D_BLKS; ++db) {
                    if (half_idx == 0) { o_acc[db][0] *= alpha; o_acc[db][1] *= alpha; }
                    else               { o_acc[db][2] *= alpha; o_acc[db][3] *= alpha; }
                }
            }
        }

        const bool bad = isnan(m_max) || isnan(l_sum);
        bad_out = bad;
        if (tg == 0) bw_store_lse(lse_out, cfg, row, qh, m_max, l_sum, bad);

        const float vd = (ROT_BITS == 0 && cfg.kv_dt != RAD_I8 && cfg.has_vdes)
                       ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, seq, cfg.kv_heads, kvh)
                       : 1.0f;
        const float inv_l = bad ? NAN : ((l_sum > 0.0f) ? (vd / l_sum) : 0.0f);
#pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            if (half_idx == 0) {
                o_acc[db][0] = bad ? NAN : (o_acc[db][0] * inv_l);
                o_acc[db][1] = bad ? NAN : (o_acc[db][1] * inv_l);
            } else {
                o_acc[db][2] = bad ? NAN : (o_acc[db][2] * inv_l);
                o_acc[db][3] = bad ? NAN : (o_acc[db][3] * inv_l);
            }
        }
    };

    bool bad0 = false, bad1 = false;
    prep_row(valid0, r0, m_max0, l_sum0, 0, bad0);
    prep_row(valid1, r1, m_max1, l_sum1, 1, bad1);

    if constexpr (ROT_BITS != 0) {
        constexpr int VPL = HD_PAD / 32;
        __syncthreads();
        for (int wg = 0; wg < 4; ++wg) {
            if (wid == wg) {
                if (tg == 0) {
                    s_bad_row[grp]     = bad0 ? 1 : 0;
                    s_bad_row[grp + 8] = bad1 ? 1 : 0;
                }
#pragma unroll
                for (int db = 0; db < D_BLKS; ++db) {
                    const int d0 = db * 8 + tg * 2;
                    smem.wht[grp][d0]         = (valid0 && !bad0) ? o_acc[db][0] : 0.0f;
                    smem.wht[grp][d0 + 1]     = (valid0 && !bad0) ? o_acc[db][1] : 0.0f;
                    smem.wht[grp + 8][d0]     = (valid1 && !bad1) ? o_acc[db][2] : 0.0f;
                    smem.wht[grp + 8][d0 + 1] = (valid1 && !bad1) ? o_acc[db][3] : 0.0f;
                }
            }
            __syncthreads();
            for (int pass = 0; pass < 4; ++pass) {
                const int r_loc = wid + 4 * pass;
                const int r_idx = wg * 16 + r_loc;
                if (s_valid_q[r_idx]) {
                    const int64_t o_base = bw::rowoff(cfg.o_v, s_row[r_idx], cfg.q_heads * cfg.head_dim)
                                         + s_qh[r_idx] * cfg.o_head_stride;
                    if (s_bad_row[r_loc]) {
#pragma unroll
                        for (int j = 0; j < VPL; ++j) {
                            bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(lane * VPL + j) * cfg.o_ds, NAN);
                        }
                    } else {
                        float ov[VPL];
#pragma unroll
                        for (int j = 0; j < VPL; ++j) ov[j] = smem.wht[r_loc][lane * VPL + j];
                        bw_kvr::inv<HD_PAD>(ov, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
#pragma unroll
                        for (int j = 0; j < VPL; ++j) {
                            bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(lane * VPL + j) * cfg.o_ds, ov[j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        auto store_row = [&](bool valid, int r_idx, int half_idx) {
            if (!valid) return;
            const int64_t o_base = bw::rowoff(cfg.o_v, s_row[r_idx], cfg.q_heads * cfg.head_dim)
                                 + s_qh[r_idx] * cfg.o_head_stride;
#pragma unroll
            for (int db = 0; db < D_BLKS; ++db) {
                const int d0 = db * 8 + tg * 2;
                const float v0 = (half_idx == 0) ? o_acc[db][0] : o_acc[db][2];
                const float v1 = (half_idx == 0) ? o_acc[db][1] : o_acc[db][3];
                if (d0 < cfg.head_dim) {
                    bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(d0) * cfg.o_ds, v0);
                }
                if (d0 + 1 < cfg.head_dim) {
                    bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(d0 + 1) * cfg.o_ds, v1);
                }
            }
        };
        store_row(valid0, r0, 0);
        store_row(valid1, r1, 1);
    }
}

/* ================================================================== SM120 2-Warp Split-D TC256 Prefill
 *
 * Dedicated HD <= 256 (and HD == 256 rotated i4r/i6r) 2-warp split-D Tensor-Core FA2 kernel:
 *   - 4 warps = 128 threads/CTA, BM = 32 (2 Q-groups x 16 rows), BN = 32 KV tokens.
 *   - Warp-pair (2*qg, 2*qg+1) owns D-halves [0..127] and [128..255] -> 64 o_acc + 32 q_frag regs!
 *   - Sequential sK / sV_T / wht SMEM union <= 27 KiB static SMEM -> 0 B spills, 0 local-mem!
 */
template <int K_BITS, int V_BITS, bool BS16, bool SPLIT_KV = false>
__global__ __launch_bounds__(128, 2) void bw_attn_paged_tc256_kernel(
    const void* q, const void* kv,
    const int32_t* block_table, const void* seqused,
    const void* k_descale, const void* v_descale,
    const void* cu_seqlens, const void* tpar,
    const void* sinks, void* out, void* lse_out,
    float* __restrict__ scratch, AttnPagedCfg cfg) {
    constexpr int ROT_BITS   = K_BITS;
    constexpr int BM         = bw_attn::kTc256BlockM; /* 32 */
    constexpr int BN         = bw_attn::kTc256BlockN; /* 32 */
    constexpr int HALF_D     = 128;
    constexpr int K_TILES_H  = HALF_D / 16;           /* 8 */
    constexpr int D_BLKS_H   = HALF_D / 8;            /* 16 */
    constexpr int SK_HSTRIDE = 256 + 8;               /* 264 bf16 = 528 B */
    constexpr int SV_HSTRIDE = BN + 8;                /* 40 bf16 = 80 B */

    union Smem256 {
        struct {
            alignas(16) uint16_t sQ[BM][SK_HSTRIDE];        /* 16.50 KiB */
            union {
                alignas(16) uint16_t sK[BN][SK_HSTRIDE];    /* 16.50 KiB */
                alignas(16) uint16_t sV_T[256][SV_HSTRIDE]; /* 20.00 KiB */
            } kv;
        } run;                                              /* 36.50 KiB */
        alignas(16) float wht[16][256 + 4];                 /* 16.25 KiB */
    };
    __shared__ Smem256  smem;
    __shared__ float    s_partial[2][16][BN];         /* 4.00 KiB */
    __shared__ float    s_ksc[BN];
    __shared__ float    s_vsc[BN];
    __shared__ int      s_valid_k[BN];
    __shared__ int      s_v_nf[4];
    __shared__ int      s_bad_row[16];
    __shared__ float    s_eff_scale;

    __shared__ int64_t  s_row[BM];
    __shared__ int64_t  s_qh[BM];
    __shared__ int64_t  s_seq[BM];
    __shared__ int64_t  s_klo[BM];
    __shared__ int64_t  s_khi[BM];
    __shared__ int64_t  s_base[BM];
    __shared__ uint64_t s_tmask[BM];
    __shared__ int      s_tree[BM];
    __shared__ int      s_valid_q[BM];
    __shared__ int64_t  s_seq_list[BM];
    __shared__ int      s_n_seqs;
    __shared__ int64_t  s_tile_klo;
    __shared__ int64_t  s_tile_khi;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int qg     = wid >> 1;
    const int d_half = wid & 1;
    const int d_base = d_half * HALF_D;
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int tg     = lane & 3;

    const int64_t blk     = SPLIT_KV ? (static_cast<int64_t>(blockIdx.x) / cfg.n_splits)
                                     : static_cast<int64_t>(blockIdx.x);
    int64_t kvh = 0, item_base = 0, item_limit = 0, row_base = 0;
    if (!cu_seqlens) {
        const int64_t items_per_seq = cfg.fixed_q_len * cfg.gqa;
        const int64_t tiles_per_seq = (items_per_seq + BM - 1) / BM;
        const int64_t tile_in_seq   = blk % tiles_per_seq;
        const int64_t rem           = blk / tiles_per_seq;
        kvh                         = rem % cfg.kv_heads;
        const int64_t seq_fixed     = rem / cfg.kv_heads;
        if (seq_fixed >= cfg.n_seq) return;
        item_base  = tile_in_seq * BM;
        item_limit = items_per_seq;
        row_base   = seq_fixed * cfg.fixed_q_len;
    } else {
        const int64_t total_items = cfg.rows * cfg.gqa;
        const int64_t n_tiles     = (total_items + BM - 1) / BM;
        const int64_t tile_idx    = blk % n_tiles;
        kvh                       = blk / n_tiles;
        if (kvh >= cfg.kv_heads) return;
        item_base  = tile_idx * BM;
        item_limit = total_items;
        row_base   = 0;
    }

    if (tid < BM) {
        const int64_t q_item = item_base + tid;
        if (q_item < item_limit) {
            const int64_t row = row_base + (q_item / cfg.gqa);
            const int64_t qh  = kvh * cfg.gqa + (q_item % cfg.gqa);
            const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
            s_row[tid] = row; s_qh[tid] = qh; s_seq[tid] = qb.seq;
            s_klo[tid] = qb.k_lo; s_khi[tid] = qb.k_hi; s_base[tid] = qb.base;
            s_tmask[tid] = qb.tmask; s_tree[tid] = qb.tree; s_valid_q[tid] = qb.valid;
        } else {
            s_row[tid] = 0; s_qh[tid] = 0; s_seq[tid] = -1;
            s_klo[tid] = 0; s_khi[tid] = 0; s_base[tid] = 0;
            s_tmask[tid] = 0; s_tree[tid] = 0; s_valid_q[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int ns = 0;
        for (int m = 0; m < BM; ++m) {
            if (!s_valid_q[m]) continue;
            const int64_t sq = s_seq[m];
            bool seen = false;
            for (int k = 0; k < ns; ++k) if (s_seq_list[k] == sq) { seen = true; break; }
            if (!seen) s_seq_list[ns++] = sq;
        }
        s_n_seqs = ns;
    }
    __syncthreads();

    const int n_seqs = s_n_seqs;
    if (n_seqs == 0) return;

    const int wm = qg * 16;
    const int r0 = wm + grp;
    const int r1 = wm + grp + 8;
    const bool valid0 = (s_valid_q[r0] != 0);
    const bool valid1 = (s_valid_q[r1] != 0);

    {
        const uint16_t* q_u16 = static_cast<const uint16_t*>(q);
        for (int r = wid; r < BM; r += 4) {
            if constexpr (ROT_BITS != 0) {
                float qv[8];
                if (s_valid_q[r]) {
                    const int64_t qb_i = bw::rowoff(cfg.q_v, s_row[r], cfg.q_heads * cfg.head_dim)
                                       + s_qh[r] * cfg.q_head_stride;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        qv[j] = bw::bf16_to_f32(q_u16[qb_i + static_cast<int64_t>(lane * 8 + j) * cfg.q_ds]);
                    bw_kvr::fwd<256>(qv, lane, cfg.wht_norm, cfg.rot_mask & 1);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) qv[j] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) smem.run.sQ[r][lane * 8 + j] = bw::f32_to_bf16(qv[j]);
            } else {
                if (s_valid_q[r]) {
                    const int64_t qb_i = bw::rowoff(cfg.q_v, s_row[r], cfg.q_heads * cfg.head_dim)
                                       + s_qh[r] * cfg.q_head_stride;
                    for (int d = lane; d < 256; d += 32)
                        smem.run.sQ[r][d] = (d < cfg.head_dim) ? q_u16[qb_i + static_cast<int64_t>(d) * cfg.q_ds] : 0u;
                } else {
                    for (int d = lane; d < 256; d += 32) smem.run.sQ[r][d] = 0u;
                }
            }
        }
    }
    __syncthreads();

    float m_max0 = -INFINITY, l_sum0 = 0.0f;
    float m_max1 = -INFINITY, l_sum1 = 0.0f;
    float o_acc[D_BLKS_H][4];
#pragma unroll
    for (int db = 0; db < D_BLKS_H; ++db) {
        o_acc[db][0] = 0.0f; o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f; o_acc[db][3] = 0.0f;
    }

    for (int si = 0; si < n_seqs; ++si) {
        const int64_t cur_seq = s_seq_list[si];
        if (tid == 0) {
            int64_t klo = INT64_MAX, khi = 0;
            for (int m = 0; m < BM; ++m) {
                if (s_valid_q[m] && s_seq[m] == cur_seq && s_klo[m] < s_khi[m]) {
                    if (s_klo[m] < klo) klo = s_klo[m];
                    if (s_khi[m] > khi) khi = s_khi[m];
                }
            }
            int64_t t_klo = (klo == INT64_MAX) ? 0 : klo;
            int64_t t_khi = (klo == INT64_MAX) ? 0 : khi;
            if constexpr (SPLIT_KV) {
                if (t_klo < t_khi) {
                    const int64_t sp_loc   = static_cast<int64_t>(blockIdx.x) % cfg.n_splits;
                    const int64_t n_ktiles = (t_khi - t_klo + BN - 1) / BN;
                    const int64_t c_tiles  = (n_ktiles + cfg.n_splits - 1) / cfg.n_splits;
                    t_klo = t_klo + sp_loc * c_tiles * BN;
                    t_khi = (t_klo + c_tiles * BN < t_khi) ? (t_klo + c_tiles * BN) : t_khi;
                }
            }
            s_tile_klo = t_klo;
            s_tile_khi = t_khi;
            const float kd = (ROT_BITS == 0 && cfg.kv_dt != RAD_I8 && cfg.has_kdes)
                           ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, cur_seq, cfg.kv_heads, kvh) : 1.0f;
            s_eff_scale = cfg.scale * kd;
        }
        __syncthreads();

        const int64_t tile_klo = s_tile_klo, tile_khi = s_tile_khi;
        if (tile_klo >= tile_khi) { __syncthreads(); continue; }

        const bool r0_active = valid0 && (s_seq[r0] == cur_seq);
        const bool r1_active = valid1 && (s_seq[r1] == cur_seq);
        const bool warp_active = (__ballot_sync(0xffffffffu, r0_active || r1_active) != 0u);
        const int32_t* bt_row = block_table + cur_seq * cfg.bt_pitch;
        const uint32_t bs_u32 = static_cast<uint32_t>(cfg.block_size);

        for (int64_t k_tile = tile_klo; k_tile < tile_khi; k_tile += BN) {
            /* Phase A: Load K only into smem.run.kv.sK[32][264]. */
            for (int n = wid; n < BN; n += 4) {
                const int64_t k_pos = k_tile + n;
                int32_t phys_blk = -1; int64_t blk_off = 0;
                if (k_pos < tile_khi) {
                    const uint32_t kp_u = static_cast<uint32_t>(k_pos);
                    const int64_t blk_idx = BS16 ? (k_pos >> 4) : static_cast<int64_t>(kp_u / bs_u32);
                    blk_off = BS16 ? (k_pos & 15) : static_cast<int64_t>(kp_u % bs_u32);
                    if (blk_idx >= 0 && blk_idx < cfg.max_blocks) phys_blk = bt_row[blk_idx * cfg.bt_cs];
                }
                const bool k_ok = (phys_blk >= 0 && phys_blk < cfg.kv_blocks);
                if (lane == 0) s_valid_k[n] = k_ok ? 1 : 0;
                if (k_ok) {
                    const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb + kvh * cfg.kv_sh + blk_off * cfg.kv_so;
                    if constexpr (ROT_BITS != 0) {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        const float k_sc = bw_kvr::load_scale_kv<256, K_BITS, V_BITS, 0>(rp);
                        if (lane == 0) s_ksc[n] = k_sc;
                        uint16_t kb[8];
                        bw_kvr::unpack_lane_bf16_unscaled_kv<256, K_BITS, V_BITS, 0>(rp, lane, k_sc, kb);
#pragma unroll
                        for (int j = 0; j < 8; ++j) smem.run.kv.sK[n][lane * 8 + j] = kb[j];
                    } else if (cfg.kv_dt == RAD_BF16) {
                        if (lane == 0) s_ksc[n] = 1.0f;
                        const uint16_t* kv16 = static_cast<const uint16_t*>(kv);
                        for (int d = lane; d < 256; d += 32)
                            smem.run.kv.sK[n][d] = (d < cfg.head_dim) ? kv16[kv_row + static_cast<int64_t>(d) * cfg.kv_sd] : 0u;
                    } else if (cfg.kv_dt == RAD_F8E4M3) {
                        if (lane == 0) s_ksc[n] = 1.0f;
                        const uint8_t* kv8 = static_cast<const uint8_t*>(kv);
                        for (int d = lane; d < 256; d += 32)
                            smem.run.kv.sK[n][d] = (d < cfg.head_dim) ? bw_e4m3_to_bf16(kv8[kv_row + static_cast<int64_t>(d) * cfg.kv_sd]) : 0u;
                    } else {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        if (lane == 0) s_ksc[n] = bw_load_i8_slot_scale(rp, cfg.head_dim, 0);
                        const int8_t* kp = reinterpret_cast<const int8_t*>(rp);
                        for (int d = lane; d < 256; d += 32)
                            smem.run.kv.sK[n][d] = (d < cfg.head_dim) ? bw_i8_to_bf16(kp[d]) : 0u;
                    }
                } else {
                    if (lane == 0) s_ksc[n] = 1.0f;
                    for (int d = lane; d < 256; d += 32) smem.run.kv.sK[n][d] = 0u;
                }
            }
            __syncthreads();

            /* Phase B: Split-D QK-MMA streaming Q from smem.run.sQ (scoped so s_acc dies before Phase C!). */
            {
                float s_acc[4][4] = {
                    { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f },
                    { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f }
                };
                if (warp_active) {
#pragma unroll 1
                    for (int kt = 0; kt < K_TILES_H; ++kt) {
                        const int koff = d_base + kt * 16;
                        const uint32_t a0 = bw_ld_u32_pair(&smem.run.sQ[r0][koff + tg * 2]);
                        const uint32_t a1 = bw_ld_u32_pair(&smem.run.sQ[r1][koff + tg * 2]);
                        const uint32_t a2 = bw_ld_u32_pair(&smem.run.sQ[r0][koff + tg * 2 + 8]);
                        const uint32_t a3 = bw_ld_u32_pair(&smem.run.sQ[r1][koff + tg * 2 + 8]);
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const uint32_t b0 = bw_ld_u32_pair(&smem.run.kv.sK[nt * 8 + grp][koff + tg * 2]);
                            const uint32_t b1 = bw_ld_u32_pair(&smem.run.kv.sK[nt * 8 + grp][koff + tg * 2 + 8]);
                            bw_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                                 a0, a1, a2, a3, b0, b1);
                        }
                    }
                    if (d_half == 0) {
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int c0 = nt * 8 + tg * 2;
                            s_partial[qg][grp][c0]         = s_acc[nt][0];
                            s_partial[qg][grp][c0 + 1]     = s_acc[nt][1];
                            s_partial[qg][grp + 8][c0]     = s_acc[nt][2];
                            s_partial[qg][grp + 8][c0 + 1] = s_acc[nt][3];
                        }
                    }
                }
                __syncthreads();

                if (warp_active && d_half == 1) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int c0 = nt * 8 + tg * 2;
                        s_partial[qg][grp][c0]         += s_acc[nt][0];
                        s_partial[qg][grp][c0 + 1]     += s_acc[nt][1];
                        s_partial[qg][grp + 8][c0]     += s_acc[nt][2];
                        s_partial[qg][grp + 8][c0 + 1] += s_acc[nt][3];
                    }
                }
            }
            __syncthreads();

            /* Phase C: Load V only into smem.run.kv.sV_T[256][40]. */
            bool warp_v_nf = false;
            for (int n = wid; n < BN; n += 4) {
                const int64_t k_pos = k_tile + n;
                int32_t phys_blk = -1; int64_t blk_off = 0;
                if (k_pos < tile_khi) {
                    const uint32_t kp_u = static_cast<uint32_t>(k_pos);
                    const int64_t blk_idx = BS16 ? (k_pos >> 4) : static_cast<int64_t>(kp_u / bs_u32);
                    blk_off = BS16 ? (k_pos & 15) : static_cast<int64_t>(kp_u % bs_u32);
                    if (blk_idx >= 0 && blk_idx < cfg.max_blocks) phys_blk = bt_row[blk_idx * cfg.bt_cs];
                }
                const bool k_ok = (phys_blk >= 0 && phys_blk < cfg.kv_blocks);
                if (k_ok) {
                    const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb + kvh * cfg.kv_sh + blk_off * cfg.kv_so;
                    if constexpr (ROT_BITS != 0) {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        const float v_sc = bw_kvr::load_scale_kv<256, K_BITS, V_BITS, 1>(rp);
                        if (lane == 0) { s_vsc[n] = v_sc; if (!isfinite(v_sc)) warp_v_nf = true; }
                        uint16_t vb[8];
                        bw_kvr::unpack_lane_bf16_unscaled_kv<256, K_BITS, V_BITS, 1>(rp, lane, v_sc, vb);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int d = lane * 8 + j;
                            smem.run.kv.sV_T[d][bw_sv_swiz32(d, n)] = vb[j];
                        }
                    } else if (cfg.kv_dt == RAD_BF16) {
                        if (lane == 0) s_vsc[n] = 1.0f;
                        const uint16_t* kv16 = static_cast<const uint16_t*>(kv);
                        for (int d = lane; d < 256; d += 32) {
                            const uint16_t vv_b = (d < cfg.head_dim) ? kv16[kv_row + (cfg.head_dim + d) * cfg.kv_sd] : 0u;
                            if ((vv_b & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                            smem.run.kv.sV_T[d][bw_sv_swiz32(d, n)] = vv_b;
                        }
                    } else if (cfg.kv_dt == RAD_F8E4M3) {
                        if (lane == 0) s_vsc[n] = 1.0f;
                        const uint8_t* kv8 = static_cast<const uint8_t*>(kv);
                        for (int d = lane; d < 256; d += 32) {
                            const uint16_t vv_b = (d < cfg.head_dim) ? bw_e4m3_to_bf16(kv8[kv_row + (cfg.head_dim + d) * cfg.kv_sd]) : 0u;
                            if ((vv_b & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                            smem.run.kv.sV_T[d][bw_sv_swiz32(d, n)] = vv_b;
                        }
                    } else {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        if (lane == 0) {
                            const float vs = bw_load_i8_slot_scale(rp, cfg.head_dim, 1);
                            s_vsc[n] = vs; if (!isfinite(vs)) warp_v_nf = true;
                        }
                        const int8_t* vp = reinterpret_cast<const int8_t*>(rp) + cfg.head_dim;
                        for (int d = lane; d < 256; d += 32)
                            smem.run.kv.sV_T[d][bw_sv_swiz32(d, n)] = (d < cfg.head_dim) ? bw_i8_to_bf16(vp[d]) : 0u;
                    }
                } else {
                    if (lane == 0) s_vsc[n] = 0.0f;
                    for (int d = lane; d < 256; d += 32) smem.run.kv.sV_T[d][bw_sv_swiz32(d, n)] = 0u;
                }
            }
            const int any_v_nf = (__ballot_sync(0xffffffffu, warp_v_nf) != 0u) ? 1 : 0;
            if (lane == 0) s_v_nf[wid] = any_v_nf;
            __syncthreads();
            const bool tile_v_nonfinite = ((s_v_nf[0] | s_v_nf[1] | s_v_nf[2] | s_v_nf[3]) != 0);

            /* Phase D: Softmax + split-D PV-MMA (2 K-steps of 16 across own 128 D-cols). */
            if (warp_active) {
                float s_acc[4][4];
                float m_tile0 = -INFINITY, m_tile1 = -INFINITY;
                float tile_vmax0 = 0.0f, tile_vmax1 = 0.0f;
                uint32_t vis_mask0 = 0u, vis_mask1 = 0u;
                const float eff_scale = s_eff_scale;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int col = nt * 8 + tg * 2 + c;
                        const int bit = nt * 2 + c;
                        const int64_t k_pos = k_tile + col;
                        const bool k_ok = (s_valid_k[col] != 0);
                        const float sc_k = eff_scale * s_ksc[col];
                        const float avs  = fabsf(s_vsc[col]);

                        const bool vis0 = r0_active && k_ok && bw_attn::key_visible(k_pos, s_klo[r0], s_khi[r0], s_tree[r0], s_base[r0], s_tmask[r0]);
                        const float sv0 = vis0 ? (s_partial[qg][grp][col] * sc_k) : -INFINITY;
                        s_acc[nt][c] = sv0;
                        if (vis0 && (sv0 != -INFINITY || isnan(sv0))) {
                            vis_mask0 |= (1u << bit);
                            m_tile0 = bw_nan_fmaxf(m_tile0, sv0);
                            if (isfinite(avs)) tile_vmax0 = fmaxf(tile_vmax0, avs);
                        }

                        const bool vis1 = r1_active && k_ok && bw_attn::key_visible(k_pos, s_klo[r1], s_khi[r1], s_tree[r1], s_base[r1], s_tmask[r1]);
                        const float sv1 = vis1 ? (s_partial[qg][grp + 8][col] * sc_k) : -INFINITY;
                        s_acc[nt][2 + c] = sv1;
                        if (vis1 && (sv1 != -INFINITY || isnan(sv1))) {
                            vis_mask1 |= (1u << bit);
                            m_tile1 = bw_nan_fmaxf(m_tile1, sv1);
                            if (isfinite(avs)) tile_vmax1 = fmaxf(tile_vmax1, avs);
                        }
                    }
                }
                m_tile0 = bw_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
                m_tile0 = bw_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
                m_tile1 = bw_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
                m_tile1 = bw_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));
                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 1));
                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 2));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 1));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 2));

                const float raw_inv0  = (!tile_v_nonfinite && tile_vmax0 > 0.0f && isfinite(tile_vmax0)) ? (1.0f / tile_vmax0) : 0.0f;
                const float raw_inv1  = (!tile_v_nonfinite && tile_vmax1 > 0.0f && isfinite(tile_vmax1)) ? (1.0f / tile_vmax1) : 0.0f;
                const float inv_vmax0 = isfinite(raw_inv0) ? raw_inv0 : 0.0f;
                const float inv_vmax1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;
                const bool upd0 = r0_active && (m_tile0 != -INFINITY || isnan(m_tile0));
                const bool upd1 = r1_active && (m_tile1 != -INFINITY || isnan(m_tile1));

                float m_new0 = m_max0, alpha0 = 1.0f, l_tile0 = 0.0f;
                if (upd0) {
                    m_new0 = bw_nan_fmaxf(m_max0, m_tile0);
                    alpha0 = (m_max0 == -INFINITY) ? 0.0f : expf(m_max0 - m_new0);
#pragma unroll
                    for (int db = 0; db < D_BLKS_H; ++db) { o_acc[db][0] *= alpha0; o_acc[db][1] *= alpha0; }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if ((vis_mask0 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new0) ? NAN : expf(s_acc[nt][c] - m_new0);
                                l_tile0 += pv;
                                const float vs = s_vsc[nt * 8 + tg * 2 + c];
                                s_acc[nt][c] = bw_scale_p_v(pv, vs, tile_vmax0, inv_vmax0, tile_v_nonfinite);
                            } else { s_acc[nt][c] = 0.0f; }
                        }
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; }
                }

                float m_new1 = m_max1, alpha1 = 1.0f, l_tile1 = 0.0f;
                if (upd1) {
                    m_new1 = bw_nan_fmaxf(m_max1, m_tile1);
                    alpha1 = (m_max1 == -INFINITY) ? 0.0f : expf(m_max1 - m_new1);
#pragma unroll
                    for (int db = 0; db < D_BLKS_H; ++db) { o_acc[db][2] *= alpha1; o_acc[db][3] *= alpha1; }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if ((vis_mask1 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new1) ? NAN : expf(s_acc[nt][2 + c] - m_new1);
                                l_tile1 += pv;
                                const float vs = s_vsc[nt * 8 + tg * 2 + c];
                                s_acc[nt][2 + c] = bw_scale_p_v(pv, vs, tile_vmax1, inv_vmax1, tile_v_nonfinite);
                            } else { s_acc[nt][2 + c] = 0.0f; }
                        }
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) { s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
                }

                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
                if (upd0) { l_sum0 = l_sum0 * alpha0 + l_tile0; m_max0 = m_new0; }
                if (upd1) { l_sum1 = l_sum1 * alpha1 + l_tile1; m_max1 = m_new1; }

                const bool any_upd = (__ballot_sync(0xffffffffu, upd0 || upd1) != 0u);
                if (any_upd) {
                    if (!tile_v_nonfinite) {
                        const bool need_mma = (__ballot_sync(0xffffffffu,
                            (upd0 && tile_vmax0 > 0.0f) || (upd1 && tile_vmax1 > 0.0f)) != 0u);
                        if (need_mma) {
                            uint32_t pa[2][4];
#pragma unroll
                            for (int ks = 0; ks < 2; ++ks) {
                                pa[ks][0] = bw_pack_bf16x2(s_acc[ks * 2 + 0][0], s_acc[ks * 2 + 0][1]);
                                pa[ks][1] = bw_pack_bf16x2(s_acc[ks * 2 + 0][2], s_acc[ks * 2 + 0][3]);
                                pa[ks][2] = bw_pack_bf16x2(s_acc[ks * 2 + 1][0], s_acc[ks * 2 + 1][1]);
                                pa[ks][3] = bw_pack_bf16x2(s_acc[ks * 2 + 1][2], s_acc[ks * 2 + 1][3]);
                            }
#pragma unroll
                            for (int db = 0; db < D_BLKS_H; ++db) {
                                const int d_row = d_base + db * 8 + grp;
                                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                                for (int ks = 0; ks < 2; ++ks) {
                                    const int v_koff = ks * 16;
                                    const uint32_t vb0 = bw_ld_u32_pair(&smem.run.kv.sV_T[d_row][bw_sv_swiz32(d_row, v_koff + tg * 2)]);
                                    const uint32_t vb1 = bw_ld_u32_pair(&smem.run.kv.sV_T[d_row][bw_sv_swiz32(d_row, v_koff + tg * 2 + 8)]);
                                    bw_mma_m16n8k16_bf16(t0, t1, t2, t3, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                                }
                                if (upd0 && tile_vmax0 > 0.0f) {
                                    o_acc[db][0] = fmaf(t0, tile_vmax0, o_acc[db][0]);
                                    o_acc[db][1] = fmaf(t1, tile_vmax0, o_acc[db][1]);
                                }
                                if (upd1 && tile_vmax1 > 0.0f) {
                                    o_acc[db][2] = fmaf(t2, tile_vmax1, o_acc[db][2]);
                                    o_acc[db][3] = fmaf(t3, tile_vmax1, o_acc[db][3]);
                                }
                                if ((db & 3) == 3) {
                                    asm volatile("" : "+r"(pa[0][0]) : "f"(o_acc[db][0]), "f"(o_acc[db][2]));
                                }
                            }
                        }
                    } else {
                        const int quad_base = grp * 4;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll 1
                            for (int src_tg = 0; src_tg < 4; ++src_tg) {
                                const int src_lane = quad_base + src_tg;
                                const uint32_t vm0 = __shfl_sync(0xffffffffu, vis_mask0, src_lane);
                                const uint32_t vm1 = __shfl_sync(0xffffffffu, vis_mask1, src_lane);
                                const float p00 = __shfl_sync(0xffffffffu, s_acc[nt][0], src_lane);
                                const float p01 = __shfl_sync(0xffffffffu, s_acc[nt][1], src_lane);
                                const float p10 = __shfl_sync(0xffffffffu, s_acc[nt][2], src_lane);
                                const float p11 = __shfl_sync(0xffffffffu, s_acc[nt][3], src_lane);
#pragma unroll 1
                                for (int c = 0; c < 2; ++c) {
                                    const int col = nt * 8 + src_tg * 2 + c;
                                    const float pv0 = (c == 0) ? p00 : p01;
                                    const float pv1 = (c == 0) ? p10 : p11;
                                    const bool act0 = upd0 && (((vm0 >> (nt * 2 + c)) & 1u) != 0u);
                                    const bool act1 = upd1 && (((vm1 >> (nt * 2 + c)) & 1u) != 0u);
                                    if (act0 || act1) {
#pragma unroll
                                        for (int db = 0; db < D_BLKS_H; ++db) {
                                            const int d0 = d_base + db * 8 + tg * 2;
                                            const int d1 = d0 + 1;
                                            const float v0 = bw::bf16_to_f32(smem.run.kv.sV_T[d0][bw_sv_swiz32(d0, col)]);
                                            const float v1 = bw::bf16_to_f32(smem.run.kv.sV_T[d1][bw_sv_swiz32(d1, col)]);
                                            if (act0) { o_acc[db][0] += pv0 * v0; o_acc[db][1] += pv0 * v1; }
                                            if (act1) { o_acc[db][2] += pv1 * v0; o_acc[db][3] += pv1 * v1; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (SPLIT_KV) {
        if constexpr (ROT_BITS != 0) {
            constexpr int VPL = 8;
            __syncthreads();
#pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                if (qg == g) {
                    if (d_half == 0 && tg == 0) {
                        smem.wht[grp][256]     = m_max0;
                        smem.wht[grp][257]     = l_sum0;
                        smem.wht[grp + 8][256] = m_max1;
                        smem.wht[grp + 8][257] = l_sum1;
                    }
#pragma unroll
                    for (int db = 0; db < D_BLKS_H; ++db) {
                        const int d0 = d_base + db * 8 + tg * 2;
                        smem.wht[grp][d0]         = o_acc[db][0];
                        smem.wht[grp][d0 + 1]     = o_acc[db][1];
                        smem.wht[grp + 8][d0]     = o_acc[db][2];
                        smem.wht[grp + 8][d0 + 1] = o_acc[db][3];
                    }
                }
                __syncthreads();
                const int64_t sp_epi = static_cast<int64_t>(blockIdx.x) % cfg.n_splits;
#pragma unroll 1
                for (int pass = 0; pass < 4; ++pass) {
                    const int r_loc = wid + 4 * pass;
                    const int r_idx = g * 16 + r_loc;
                    if (s_valid_q[r_idx]) {
                        const int64_t head_idx = s_row[r_idx] * cfg.q_heads + s_qh[r_idx];
                        float* dst = scratch + (head_idx * cfg.n_splits + sp_epi) * (256 + 2);
#pragma unroll
                        for (int j = 0; j < VPL; ++j)
                            dst[j * 32 + lane] = smem.wht[r_loc][lane * VPL + j];
                        if (lane == 0) {
                            dst[256]     = smem.wht[r_loc][256];
                            dst[256 + 1] = smem.wht[r_loc][257];
                        }
                    }
                }
                __syncthreads();
            }
            return;
        }
        const int64_t sp_epi = static_cast<int64_t>(blockIdx.x) % cfg.n_splits;
        auto store_split_row = [&](bool valid, int r_idx, float m_max, float l_sum, int half_idx) {
            if (!valid) return;
            const int64_t row      = s_row[r_idx];
            const int64_t qh       = s_qh[r_idx];
            const int64_t seq      = s_seq[r_idx];
            const int64_t head_idx = row * cfg.q_heads + qh;
            const int64_t stride_f = cfg.head_dim + 2;
            float* dst = scratch + (head_idx * cfg.n_splits + sp_epi) * stride_f;
            const float vd = (cfg.kv_dt != RAD_I8 && cfg.has_vdes)
                           ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, seq, cfg.kv_heads, kvh)
                           : 1.0f;
#pragma unroll
            for (int db = 0; db < D_BLKS_H; ++db) {
                const int d0 = d_base + db * 8 + tg * 2;
                const float v0 = ((half_idx == 0) ? o_acc[db][0] : o_acc[db][2]) * vd;
                const float v1 = ((half_idx == 0) ? o_acc[db][1] : o_acc[db][3]) * vd;
                if (d0 < cfg.head_dim)     dst[d0]     = v0;
                if (d0 + 1 < cfg.head_dim) dst[d0 + 1] = v1;
            }
            if (d_half == 0 && tg == 0) {
                dst[cfg.head_dim]     = m_max;
                dst[cfg.head_dim + 1] = l_sum;
            }
        };
        store_split_row(valid0, r0, m_max0, l_sum0, 0);
        store_split_row(valid1, r1, m_max1, l_sum1, 1);
        return;
    }

    auto prep_row = [&](bool valid, int r_idx, float& m_max, float& l_sum, int half_idx, bool& bad_out) {
        bad_out = false;
        if (!valid) return;
        const int64_t row = s_row[r_idx], qh = s_qh[r_idx], seq = s_seq[r_idx];
        const bool has_keys = (l_sum > 0.0f) || isnan(m_max) || isnan(l_sum);
        if (cfg.has_sinks && has_keys) {
            const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
            if (isnan(sk)) { m_max = NAN; l_sum = NAN; }
            else if (sk > -INFINITY) {
                const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                l_sum = l_sum * alpha + expf(sk - m_new);
                m_max = m_new;
#pragma unroll
                for (int db = 0; db < D_BLKS_H; ++db) {
                    if (half_idx == 0) { o_acc[db][0] *= alpha; o_acc[db][1] *= alpha; }
                    else               { o_acc[db][2] *= alpha; o_acc[db][3] *= alpha; }
                }
            }
        }
        const bool bad = isnan(m_max) || isnan(l_sum);
        bad_out = bad;
        if (d_half == 0 && tg == 0) bw_store_lse(lse_out, cfg, row, qh, m_max, l_sum, bad);
        const float vd = (ROT_BITS == 0 && cfg.kv_dt != RAD_I8 && cfg.has_vdes)
                       ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, seq, cfg.kv_heads, kvh) : 1.0f;
        const float inv_l = bad ? NAN : ((l_sum > 0.0f) ? (vd / l_sum) : 0.0f);
#pragma unroll
        for (int db = 0; db < D_BLKS_H; ++db) {
            if (half_idx == 0) { o_acc[db][0] = bad ? NAN : (o_acc[db][0] * inv_l); o_acc[db][1] = bad ? NAN : (o_acc[db][1] * inv_l); }
            else               { o_acc[db][2] = bad ? NAN : (o_acc[db][2] * inv_l); o_acc[db][3] = bad ? NAN : (o_acc[db][3] * inv_l); }
        }
    };

    bool bad0 = false, bad1 = false;
    prep_row(valid0, r0, m_max0, l_sum0, 0, bad0);
    prep_row(valid1, r1, m_max1, l_sum1, 1, bad1);

    if constexpr (ROT_BITS != 0) {
        constexpr int VPL = 8;
        __syncthreads();
        for (int g = 0; g < 2; ++g) {
            if (qg == g) {
                if (d_half == 0 && tg == 0) { s_bad_row[grp] = bad0 ? 1 : 0; s_bad_row[grp + 8] = bad1 ? 1 : 0; }
#pragma unroll
                for (int db = 0; db < D_BLKS_H; ++db) {
                    const int d0 = d_base + db * 8 + tg * 2;
                    smem.wht[grp][d0]         = (valid0 && !bad0) ? o_acc[db][0] : 0.0f;
                    smem.wht[grp][d0 + 1]     = (valid0 && !bad0) ? o_acc[db][1] : 0.0f;
                    smem.wht[grp + 8][d0]     = (valid1 && !bad1) ? o_acc[db][2] : 0.0f;
                    smem.wht[grp + 8][d0 + 1] = (valid1 && !bad1) ? o_acc[db][3] : 0.0f;
                }
            }
            __syncthreads();
            for (int pass = 0; pass < 4; ++pass) {
                const int r_loc = wid + 4 * pass;
                const int r_idx = g * 16 + r_loc;
                if (s_valid_q[r_idx]) {
                    const int64_t o_base = bw::rowoff(cfg.o_v, s_row[r_idx], cfg.q_heads * cfg.head_dim)
                                         + s_qh[r_idx] * cfg.o_head_stride;
                    if (s_bad_row[r_loc]) {
#pragma unroll
                        for (int j = 0; j < VPL; ++j)
                            bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(lane * VPL + j) * cfg.o_ds, NAN);
                    } else {
                        float ov[VPL];
#pragma unroll
                        for (int j = 0; j < VPL; ++j) ov[j] = smem.wht[r_loc][lane * VPL + j];
                        bw_kvr::inv<256>(ov, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
#pragma unroll
                        for (int j = 0; j < VPL; ++j)
                            bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(lane * VPL + j) * cfg.o_ds, ov[j]);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        auto store_row = [&](bool valid, int r_idx, int half_idx) {
            if (!valid) return;
            const int64_t o_base = bw::rowoff(cfg.o_v, s_row[r_idx], cfg.q_heads * cfg.head_dim) + s_qh[r_idx] * cfg.o_head_stride;
#pragma unroll
            for (int db = 0; db < D_BLKS_H; ++db) {
                const int d0 = d_base + db * 8 + tg * 2;
                const float v0 = (half_idx == 0) ? o_acc[db][0] : o_acc[db][2];
                const float v1 = (half_idx == 0) ? o_acc[db][1] : o_acc[db][3];
                if (d0 < cfg.head_dim) bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(d0) * cfg.o_ds, v0);
                if (d0 + 1 < cfg.head_dim) bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(d0 + 1) * cfg.o_ds, v1);
            }
        };
        store_row(valid0, r0, 0);
        store_row(valid1, r1, 1);
    }
}

/* ================================================================== SM120 4-Warp Quarter-D TC512 Prefill
 *
 * Dedicated HD <= 512 (and HD == 512 rotated i4r/i6r) Tensor-Core FA2 kernel:
 *   - 4 warps = 128 threads/CTA, BM = 16, BN = 16 KV tokens.
 *   - Warp w in {0,1,2,3} owns D-quarter [w*128 .. w*128+127] (only 64 o_acc regs/lane!).
 *   - Q stays in sQ[16][520] SMEM (4 scalar MMA regs), s_partial[4][16][16] = 4 KiB.
 *   - Total static SMEM <= 46 KiB (zero cudaFuncSetAttribute, 100% CUDA-Graph safe, 0 B spills!).
 */
template <int K_BITS, int V_BITS, bool BS16>
__global__ __launch_bounds__(128, 2) void bw_attn_paged_tc512_kernel(
    const void* q, const void* kv,
    const int32_t* block_table, const void* seqused,
    const void* k_descale, const void* v_descale,
    const void* cu_seqlens, const void* tpar,
    const void* sinks, void* out, void* lse_out, AttnPagedCfg cfg) {
    constexpr int ROT_BITS   = K_BITS;
    constexpr int BM         = bw_attn::kTc512BlockM;  /* 16 */
    constexpr int BN         = bw_attn::kTc512BlockN;  /* 16 */
    constexpr int QUARTER_D  = 128;
    constexpr int K_TILES_Q  = QUARTER_D / 16;         /* 8 */
    constexpr int D_BLKS_Q   = QUARTER_D / 8;          /* 16 */
    constexpr int SK_HSTRIDE = 512 + 8;                /* 520 bf16 = 1040 B */
    constexpr int SV_HSTRIDE = BN + 8;                 /* 24 bf16 = 48 B */

    union Smem512 {
        struct {
            alignas(16) uint16_t sQ[BM][SK_HSTRIDE];        /* 16.25 KiB */
            union {
                alignas(16) uint16_t sK[BN][SK_HSTRIDE];    /* 16.25 KiB */
                alignas(16) uint16_t sV_T[512][SV_HSTRIDE]; /* 24.00 KiB */
            } kv;
        } run;                                              /* 40.25 KiB */
        alignas(16) float wht[BM][512 + 4];                 /* 32.25 KiB */
    };
    __shared__ Smem512  smem;
    __shared__ float    s_partial[4][16][16];          /* 4.00 KiB */
    __shared__ float    s_ksc[BN];
    __shared__ float    s_vsc[BN];
    __shared__ int      s_valid_k[BN];
    __shared__ int      s_v_nf[4];
    __shared__ int      s_bad_row[BM];
    __shared__ float    s_eff_scale;

    __shared__ int64_t  s_row[BM];
    __shared__ int64_t  s_qh[BM];
    __shared__ int64_t  s_seq[BM];
    __shared__ int64_t  s_klo[BM];
    __shared__ int64_t  s_khi[BM];
    __shared__ int64_t  s_base[BM];
    __shared__ uint64_t s_tmask[BM];
    __shared__ int      s_tree[BM];
    __shared__ int      s_valid_q[BM];
    __shared__ int64_t  s_seq_list[BM];
    __shared__ int      s_n_seqs;
    __shared__ int64_t  s_tile_klo;
    __shared__ int64_t  s_tile_khi;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;       /* 0..3 */
    const int d_base = wid * QUARTER_D;
    const int lane   = tid & 31;
    const int grp    = lane >> 2;      /* 0..7 */
    const int tg     = lane & 3;       /* 0..3 */

    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    int64_t kvh = 0, item_base = 0, item_limit = 0, row_base = 0;

    if (!cu_seqlens) {
        const int64_t items_per_seq = cfg.fixed_q_len * cfg.gqa;
        const int64_t tiles_per_seq = (items_per_seq + BM - 1) / BM;
        const int64_t tile_in_seq   = blk % tiles_per_seq;
        const int64_t rem           = blk / tiles_per_seq;
        kvh                         = rem % cfg.kv_heads;
        const int64_t seq_fixed     = rem / cfg.kv_heads;
        if (seq_fixed >= cfg.n_seq) return;
        item_base  = tile_in_seq * BM;
        item_limit = items_per_seq;
        row_base   = seq_fixed * cfg.fixed_q_len;
    } else {
        const int64_t total_items = cfg.rows * cfg.gqa;
        const int64_t n_tiles     = (total_items + BM - 1) / BM;
        const int64_t tile_idx    = blk % n_tiles;
        kvh                       = blk / n_tiles;
        if (kvh >= cfg.kv_heads) return;
        item_base  = tile_idx * BM;
        item_limit = total_items;
        row_base   = 0;
    }

    if (tid < BM) {
        const int64_t q_item = item_base + tid;
        if (q_item < item_limit) {
            const int64_t row = row_base + (q_item / cfg.gqa);
            const int64_t qh  = kvh * cfg.gqa + (q_item % cfg.gqa);
            const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
            s_row[tid] = row; s_qh[tid] = qh; s_seq[tid] = qb.seq;
            s_klo[tid] = qb.k_lo; s_khi[tid] = qb.k_hi; s_base[tid] = qb.base;
            s_tmask[tid] = qb.tmask; s_tree[tid] = qb.tree; s_valid_q[tid] = qb.valid;
        } else {
            s_row[tid] = 0; s_qh[tid] = 0; s_seq[tid] = -1;
            s_klo[tid] = 0; s_khi[tid] = 0; s_base[tid] = 0;
            s_tmask[tid] = 0; s_tree[tid] = 0; s_valid_q[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int ns = 0;
        for (int m = 0; m < BM; ++m) {
            if (!s_valid_q[m]) continue;
            const int64_t sq = s_seq[m];
            bool seen = false;
            for (int k = 0; k < ns; ++k) if (s_seq_list[k] == sq) { seen = true; break; }
            if (!seen) s_seq_list[ns++] = sq;
        }
        s_n_seqs = ns;
    }
    __syncthreads();

    const int n_seqs = s_n_seqs;
    if (n_seqs == 0) return;

    /* Load Q into smem.run.sQ[16][520] ONCE (4 warps x 4 rows, warp-local WHT-512 for ROT_BITS != 0!). */
    const uint16_t* q_u16 = static_cast<const uint16_t*>(q);
    for (int r = wid; r < BM; r += 4) {
        if constexpr (ROT_BITS != 0) {
            float qv[16];
            if (s_valid_q[r]) {
                const int64_t qb_i = bw::rowoff(cfg.q_v, s_row[r], cfg.q_heads * cfg.head_dim)
                                   + s_qh[r] * cfg.q_head_stride;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    qv[j] = bw::bf16_to_f32(q_u16[qb_i + static_cast<int64_t>(lane * 16 + j) * cfg.q_ds]);
                bw_kvr::fwd<512>(qv, lane, cfg.wht_norm, cfg.rot_mask & 1);
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) qv[j] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) smem.run.sQ[r][lane * 16 + j] = bw::f32_to_bf16(qv[j]);
        } else {
            if (s_valid_q[r]) {
                const int64_t qb_i = bw::rowoff(cfg.q_v, s_row[r], cfg.q_heads * cfg.head_dim)
                                   + s_qh[r] * cfg.q_head_stride;
                for (int d = lane; d < 512; d += 32)
                    smem.run.sQ[r][d] = (d < cfg.head_dim) ? q_u16[qb_i + static_cast<int64_t>(d) * cfg.q_ds] : 0u;
            } else {
                for (int d = lane; d < 512; d += 32) smem.run.sQ[r][d] = 0u;
            }
        }
    }
    __syncthreads();

    const int r0 = grp;
    const int r1 = grp + 8;
    const bool valid0 = (s_valid_q[r0] != 0);
    const bool valid1 = (s_valid_q[r1] != 0);

    float m_max0 = -INFINITY, l_sum0 = 0.0f;
    float m_max1 = -INFINITY, l_sum1 = 0.0f;
    float o_acc[D_BLKS_Q][4];
#pragma unroll
    for (int db = 0; db < D_BLKS_Q; ++db) {
        o_acc[db][0] = 0.0f; o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f; o_acc[db][3] = 0.0f;
    }

    for (int si = 0; si < n_seqs; ++si) {
        const int64_t cur_seq = s_seq_list[si];
        if (tid == 0) {
            int64_t klo = INT64_MAX, khi = 0;
            for (int m = 0; m < BM; ++m) {
                if (s_valid_q[m] && s_seq[m] == cur_seq && s_klo[m] < s_khi[m]) {
                    if (s_klo[m] < klo) klo = s_klo[m];
                    if (s_khi[m] > khi) khi = s_khi[m];
                }
            }
            s_tile_klo = (klo == INT64_MAX) ? 0 : klo;
            s_tile_khi = (klo == INT64_MAX) ? 0 : khi;
            const float kd = (ROT_BITS == 0 && cfg.kv_dt != RAD_I8 && cfg.has_kdes)
                           ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, cur_seq, cfg.kv_heads, kvh) : 1.0f;
            s_eff_scale = cfg.scale * kd;
        }
        __syncthreads();

        const int64_t tile_klo = s_tile_klo, tile_khi = s_tile_khi;
        if (tile_klo >= tile_khi) { __syncthreads(); continue; }

        const bool r0_active = valid0 && (s_seq[r0] == cur_seq);
        const bool r1_active = valid1 && (s_seq[r1] == cur_seq);
        const bool warp_active = (__ballot_sync(0xffffffffu, r0_active || r1_active) != 0u);
        const int32_t* bt_row = block_table + cur_seq * cfg.bt_pitch;
        const uint32_t bs_u32 = static_cast<uint32_t>(cfg.block_size);

        for (int64_t k_tile = tile_klo; k_tile < tile_khi; k_tile += BN) {
            /* Phase A: Load K only into smem.run.kv.sK[16][520] (4 warps x 4 slots). */
            for (int n = wid; n < BN; n += 4) {
                const int64_t k_pos = k_tile + n;
                int32_t phys_blk = -1; int64_t blk_off = 0;
                if (k_pos < tile_khi) {
                    const uint32_t kp_u = static_cast<uint32_t>(k_pos);
                    const int64_t blk_idx = BS16 ? (k_pos >> 4) : static_cast<int64_t>(kp_u / bs_u32);
                    blk_off = BS16 ? (k_pos & 15) : static_cast<int64_t>(kp_u % bs_u32);
                    if (blk_idx >= 0 && blk_idx < cfg.max_blocks) phys_blk = bt_row[blk_idx * cfg.bt_cs];
                }
                const bool k_ok = (phys_blk >= 0 && phys_blk < cfg.kv_blocks);
                if (lane == 0) s_valid_k[n] = k_ok ? 1 : 0;
                if (k_ok) {
                    const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb + kvh * cfg.kv_sh + blk_off * cfg.kv_so;
                    if constexpr (ROT_BITS != 0) {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        const float k_sc = bw_kvr::load_scale_kv<512, K_BITS, V_BITS, 0>(rp);
                        if (lane == 0) s_ksc[n] = k_sc;
                        uint16_t kb[16];
                        bw_kvr::unpack_lane_bf16_unscaled_kv<512, K_BITS, V_BITS, 0>(rp, lane, k_sc, kb);
#pragma unroll
                        for (int j = 0; j < 16; ++j) smem.run.kv.sK[n][lane * 16 + j] = kb[j];
                    } else if (cfg.kv_dt == RAD_BF16) {
                        if (lane == 0) s_ksc[n] = 1.0f;
                        const uint16_t* kv16 = static_cast<const uint16_t*>(kv);
                        for (int d = lane; d < 512; d += 32)
                            smem.run.kv.sK[n][d] = (d < cfg.head_dim) ? kv16[kv_row + static_cast<int64_t>(d) * cfg.kv_sd] : 0u;
                    } else if (cfg.kv_dt == RAD_F8E4M3) {
                        if (lane == 0) s_ksc[n] = 1.0f;
                        const uint8_t* kv8 = static_cast<const uint8_t*>(kv);
                        for (int d = lane; d < 512; d += 32)
                            smem.run.kv.sK[n][d] = (d < cfg.head_dim) ? bw_e4m3_to_bf16(kv8[kv_row + static_cast<int64_t>(d) * cfg.kv_sd]) : 0u;
                    } else {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        if (lane == 0) s_ksc[n] = bw_load_i8_slot_scale(rp, cfg.head_dim, 0);
                        const int8_t* kp = reinterpret_cast<const int8_t*>(rp);
                        for (int d = lane; d < 512; d += 32)
                            smem.run.kv.sK[n][d] = (d < cfg.head_dim) ? bw_i8_to_bf16(kp[d]) : 0u;
                    }
                } else {
                    if (lane == 0) s_ksc[n] = 1.0f;
                    for (int d = lane; d < 512; d += 32) smem.run.kv.sK[n][d] = 0u;
                }
            }
            __syncthreads();

            /* Phase B: 4-way Quarter-D QK-MMA (each warp computes its 128-col quarter in parallel!). */
            {
                float s_acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
                if (warp_active) {
#pragma unroll 1
                    for (int kt = 0; kt < K_TILES_Q; ++kt) {
                        const int koff = d_base + kt * 16;
                        const uint32_t a0 = bw_ld_u32_pair(&smem.run.sQ[grp][koff + tg * 2]);
                        const uint32_t a1 = bw_ld_u32_pair(&smem.run.sQ[grp + 8][koff + tg * 2]);
                        const uint32_t a2 = bw_ld_u32_pair(&smem.run.sQ[grp][koff + tg * 2 + 8]);
                        const uint32_t a3 = bw_ld_u32_pair(&smem.run.sQ[grp + 8][koff + tg * 2 + 8]);
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const uint32_t b0 = bw_ld_u32_pair(&smem.run.kv.sK[nt * 8 + grp][koff + tg * 2]);
                            const uint32_t b1 = bw_ld_u32_pair(&smem.run.kv.sK[nt * 8 + grp][koff + tg * 2 + 8]);
                            bw_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                                 a0, a1, a2, a3, b0, b1);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int c0 = nt * 8 + tg * 2;
                        s_partial[wid][grp][c0]         = s_acc[nt][0];
                        s_partial[wid][grp][c0 + 1]     = s_acc[nt][1];
                        s_partial[wid][grp + 8][c0]     = s_acc[nt][2];
                        s_partial[wid][grp + 8][c0 + 1] = s_acc[nt][3];
                    }
                }
            }
            __syncthreads();  /* All 4 warps finished reading sK AND wrote s_partial[wid]! */

            /* Phase C: Load V only into smem.run.kv.sV_T[512][24] (4 warps x 4 slots). */
            bool warp_v_nf = false;
            for (int n = wid; n < BN; n += 4) {
                const int64_t k_pos = k_tile + n;
                int32_t phys_blk = -1; int64_t blk_off = 0;
                if (k_pos < tile_khi) {
                    const uint32_t kp_u = static_cast<uint32_t>(k_pos);
                    const int64_t blk_idx = BS16 ? (k_pos >> 4) : static_cast<int64_t>(kp_u / bs_u32);
                    blk_off = BS16 ? (k_pos & 15) : static_cast<int64_t>(kp_u % bs_u32);
                    if (blk_idx >= 0 && blk_idx < cfg.max_blocks) phys_blk = bt_row[blk_idx * cfg.bt_cs];
                }
                const bool k_ok = (phys_blk >= 0 && phys_blk < cfg.kv_blocks);
                if (k_ok) {
                    const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb + kvh * cfg.kv_sh + blk_off * cfg.kv_so;
                    if constexpr (ROT_BITS != 0) {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        const float v_sc = bw_kvr::load_scale_kv<512, K_BITS, V_BITS, 1>(rp);
                        if (lane == 0) { s_vsc[n] = v_sc; if (!isfinite(v_sc)) warp_v_nf = true; }
                        uint16_t vb[16];
                        bw_kvr::unpack_lane_bf16_unscaled_kv<512, K_BITS, V_BITS, 1>(rp, lane, v_sc, vb);
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int d = lane * 16 + j;
                            smem.run.kv.sV_T[d][bw_sv_swiz16(d, n)] = vb[j];
                        }
                    } else if (cfg.kv_dt == RAD_BF16) {
                        if (lane == 0) s_vsc[n] = 1.0f;
                        const uint16_t* kv16 = static_cast<const uint16_t*>(kv);
                        for (int d = lane; d < 512; d += 32) {
                            const uint16_t vv_b = (d < cfg.head_dim) ? kv16[kv_row + (cfg.head_dim + d) * cfg.kv_sd] : 0u;
                            if ((vv_b & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                            smem.run.kv.sV_T[d][bw_sv_swiz16(d, n)] = vv_b;
                        }
                    } else if (cfg.kv_dt == RAD_F8E4M3) {
                        if (lane == 0) s_vsc[n] = 1.0f;
                        const uint8_t* kv8 = static_cast<const uint8_t*>(kv);
                        for (int d = lane; d < 512; d += 32) {
                            const uint16_t vv_b = (d < cfg.head_dim) ? bw_e4m3_to_bf16(kv8[kv_row + (cfg.head_dim + d) * cfg.kv_sd]) : 0u;
                            if ((vv_b & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                            smem.run.kv.sV_T[d][bw_sv_swiz16(d, n)] = vv_b;
                        }
                    } else {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        if (lane == 0) {
                            const float vs = bw_load_i8_slot_scale(rp, cfg.head_dim, 1);
                            s_vsc[n] = vs; if (!isfinite(vs)) warp_v_nf = true;
                        }
                        const int8_t* vp = reinterpret_cast<const int8_t*>(rp) + cfg.head_dim;
                        for (int d = lane; d < 512; d += 32)
                            smem.run.kv.sV_T[d][bw_sv_swiz16(d, n)] = (d < cfg.head_dim) ? bw_i8_to_bf16(vp[d]) : 0u;
                    }
                } else {
                    if (lane == 0) s_vsc[n] = 0.0f;
                    for (int d = lane; d < 512; d += 32) smem.run.kv.sV_T[d][bw_sv_swiz16(d, n)] = 0u;
                }
            }
            const int any_v_nf = (__ballot_sync(0xffffffffu, warp_v_nf) != 0u) ? 1 : 0;
            if (lane == 0) s_v_nf[wid] = any_v_nf;
            __syncthreads();
            const bool tile_v_nonfinite = ((s_v_nf[0] | s_v_nf[1] | s_v_nf[2] | s_v_nf[3]) != 0);

            /* Phase D: Deterministic 4-quarter sum + Softmax + independent quarter-D PV-MMA. */
            if (warp_active) {
                float s_acc[2][4];
                float m_tile0 = -INFINITY, m_tile1 = -INFINITY;
                float tile_vmax0 = 0.0f, tile_vmax1 = 0.0f;
                uint32_t vis_mask0 = 0u, vis_mask1 = 0u;
                const float eff_scale = s_eff_scale;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int col = nt * 8 + tg * 2 + c;
                        const int bit = nt * 2 + c;
                        const int64_t k_pos = k_tile + col;
                        const bool k_ok = (s_valid_k[col] != 0);
                        const float sc_k = eff_scale * s_ksc[col];
                        const float avs  = fabsf(s_vsc[col]);

                        const float raw0 = (s_partial[0][grp][col] + s_partial[1][grp][col])
                                         + (s_partial[2][grp][col] + s_partial[3][grp][col]);
                        const bool vis0 = r0_active && k_ok && bw_attn::key_visible(k_pos, s_klo[r0], s_khi[r0], s_tree[r0], s_base[r0], s_tmask[r0]);
                        const float sv0 = vis0 ? (raw0 * sc_k) : -INFINITY;
                        s_acc[nt][c] = sv0;
                        if (vis0 && (sv0 != -INFINITY || isnan(sv0))) {
                            vis_mask0 |= (1u << bit);
                            m_tile0 = bw_nan_fmaxf(m_tile0, sv0);
                            if (isfinite(avs)) tile_vmax0 = fmaxf(tile_vmax0, avs);
                        }

                        const float raw1 = (s_partial[0][grp + 8][col] + s_partial[1][grp + 8][col])
                                         + (s_partial[2][grp + 8][col] + s_partial[3][grp + 8][col]);
                        const bool vis1 = r1_active && k_ok && bw_attn::key_visible(k_pos, s_klo[r1], s_khi[r1], s_tree[r1], s_base[r1], s_tmask[r1]);
                        const float sv1 = vis1 ? (raw1 * sc_k) : -INFINITY;
                        s_acc[nt][2 + c] = sv1;
                        if (vis1 && (sv1 != -INFINITY || isnan(sv1))) {
                            vis_mask1 |= (1u << bit);
                            m_tile1 = bw_nan_fmaxf(m_tile1, sv1);
                            if (isfinite(avs)) tile_vmax1 = fmaxf(tile_vmax1, avs);
                        }
                    }
                }
                m_tile0 = bw_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
                m_tile0 = bw_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
                m_tile1 = bw_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
                m_tile1 = bw_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));
                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 1));
                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 2));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 1));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 2));

                const float raw_inv0  = (!tile_v_nonfinite && tile_vmax0 > 0.0f && isfinite(tile_vmax0)) ? (1.0f / tile_vmax0) : 0.0f;
                const float raw_inv1  = (!tile_v_nonfinite && tile_vmax1 > 0.0f && isfinite(tile_vmax1)) ? (1.0f / tile_vmax1) : 0.0f;
                const float inv_vmax0 = isfinite(raw_inv0) ? raw_inv0 : 0.0f;
                const float inv_vmax1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;
                const bool upd0 = r0_active && (m_tile0 != -INFINITY || isnan(m_tile0));
                const bool upd1 = r1_active && (m_tile1 != -INFINITY || isnan(m_tile1));

                float m_new0 = m_max0, alpha0 = 1.0f, l_tile0 = 0.0f;
                if (upd0) {
                    m_new0 = bw_nan_fmaxf(m_max0, m_tile0);
                    alpha0 = (m_max0 == -INFINITY) ? 0.0f : expf(m_max0 - m_new0);
#pragma unroll
                    for (int db = 0; db < D_BLKS_Q; ++db) { o_acc[db][0] *= alpha0; o_acc[db][1] *= alpha0; }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if ((vis_mask0 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new0) ? NAN : expf(s_acc[nt][c] - m_new0);
                                l_tile0 += pv;
                                const float vs = s_vsc[nt * 8 + tg * 2 + c];
                                s_acc[nt][c] = bw_scale_p_v(pv, vs, tile_vmax0, inv_vmax0, tile_v_nonfinite);
                            } else { s_acc[nt][c] = 0.0f; }
                        }
                    }
                } else {
                    s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f;
                }

                float m_new1 = m_max1, alpha1 = 1.0f, l_tile1 = 0.0f;
                if (upd1) {
                    m_new1 = bw_nan_fmaxf(m_max1, m_tile1);
                    alpha1 = (m_max1 == -INFINITY) ? 0.0f : expf(m_max1 - m_new1);
#pragma unroll
                    for (int db = 0; db < D_BLKS_Q; ++db) { o_acc[db][2] *= alpha1; o_acc[db][3] *= alpha1; }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if ((vis_mask1 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new1) ? NAN : expf(s_acc[nt][2 + c] - m_new1);
                                l_tile1 += pv;
                                const float vs = s_vsc[nt * 8 + tg * 2 + c];
                                s_acc[nt][2 + c] = bw_scale_p_v(pv, vs, tile_vmax1, inv_vmax1, tile_v_nonfinite);
                            } else { s_acc[nt][2 + c] = 0.0f; }
                        }
                    }
                } else {
                    s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;
                }

                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
                if (upd0) { l_sum0 = l_sum0 * alpha0 + l_tile0; m_max0 = m_new0; }
                if (upd1) { l_sum1 = l_sum1 * alpha1 + l_tile1; m_max1 = m_new1; }

                const bool any_upd = (__ballot_sync(0xffffffffu, upd0 || upd1) != 0u);
                if (any_upd) {
                    if (!tile_v_nonfinite) {
                        const bool need_mma = (__ballot_sync(0xffffffffu,
                            (upd0 && tile_vmax0 > 0.0f) || (upd1 && tile_vmax1 > 0.0f)) != 0u);
                        if (need_mma) {
                            uint32_t pa0 = bw_pack_bf16x2(s_acc[0][0], s_acc[0][1]);
                            const uint32_t pa1 = bw_pack_bf16x2(s_acc[0][2], s_acc[0][3]);
                            const uint32_t pa2 = bw_pack_bf16x2(s_acc[1][0], s_acc[1][1]);
                            const uint32_t pa3 = bw_pack_bf16x2(s_acc[1][2], s_acc[1][3]);
#pragma unroll
                            for (int db = 0; db < D_BLKS_Q; ++db) {
                                const int d_row = d_base + db * 8 + grp;
                                const uint32_t vb0 = bw_ld_u32_pair(&smem.run.kv.sV_T[d_row][bw_sv_swiz16(d_row, tg * 2)]);
                                const uint32_t vb1 = bw_ld_u32_pair(&smem.run.kv.sV_T[d_row][bw_sv_swiz16(d_row, tg * 2 + 8)]);
                                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                                bw_mma_m16n8k16_bf16(t0, t1, t2, t3, pa0, pa1, pa2, pa3, vb0, vb1);
                                if (upd0 && tile_vmax0 > 0.0f) {
                                    o_acc[db][0] = fmaf(t0, tile_vmax0, o_acc[db][0]);
                                    o_acc[db][1] = fmaf(t1, tile_vmax0, o_acc[db][1]);
                                }
                                if (upd1 && tile_vmax1 > 0.0f) {
                                    o_acc[db][2] = fmaf(t2, tile_vmax1, o_acc[db][2]);
                                    o_acc[db][3] = fmaf(t3, tile_vmax1, o_acc[db][3]);
                                }
                                if ((db & 3) == 3) {
                                    asm volatile("" : "+r"(pa0) : "f"(o_acc[db][0]), "f"(o_acc[db][2]));
                                }
                            }
                        }
                    } else {
                        const int quad_base = grp * 4;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll 1
                            for (int src_tg = 0; src_tg < 4; ++src_tg) {
                                const int src_lane = quad_base + src_tg;
                                const uint32_t vm0 = __shfl_sync(0xffffffffu, vis_mask0, src_lane);
                                const uint32_t vm1 = __shfl_sync(0xffffffffu, vis_mask1, src_lane);
                                const float p00 = __shfl_sync(0xffffffffu, s_acc[nt][0], src_lane);
                                const float p01 = __shfl_sync(0xffffffffu, s_acc[nt][1], src_lane);
                                const float p10 = __shfl_sync(0xffffffffu, s_acc[nt][2], src_lane);
                                const float p11 = __shfl_sync(0xffffffffu, s_acc[nt][3], src_lane);
#pragma unroll 1
                                for (int c = 0; c < 2; ++c) {
                                    const int col = nt * 8 + src_tg * 2 + c;
                                    const float pv0 = (c == 0) ? p00 : p01;
                                    const float pv1 = (c == 0) ? p10 : p11;
                                    const bool act0 = upd0 && (((vm0 >> (nt * 2 + c)) & 1u) != 0u);
                                    const bool act1 = upd1 && (((vm1 >> (nt * 2 + c)) & 1u) != 0u);
                                    if (act0 || act1) {
#pragma unroll
                                        for (int db = 0; db < D_BLKS_Q; ++db) {
                                            const int d0 = d_base + db * 8 + tg * 2;
                                            const int d1 = d0 + 1;
                                            const float v0 = bw::bf16_to_f32(smem.run.kv.sV_T[d0][bw_sv_swiz16(d0, col)]);
                                            const float v1 = bw::bf16_to_f32(smem.run.kv.sV_T[d1][bw_sv_swiz16(d1, col)]);
                                            if (act0) { o_acc[db][0] += pv0 * v0; o_acc[db][1] += pv0 * v1; }
                                            if (act1) { o_acc[db][2] += pv1 * v0; o_acc[db][3] += pv1 * v1; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    auto prep_row = [&](bool valid, int r_idx, float& m_max, float& l_sum, int half_idx, bool& bad_out) {
        bad_out = false;
        if (!valid) return;
        const int64_t row = s_row[r_idx], qh = s_qh[r_idx], seq = s_seq[r_idx];
        const bool has_keys = (l_sum > 0.0f) || isnan(m_max) || isnan(l_sum);
        if (cfg.has_sinks && has_keys) {
            const float sk = bw::ld_dt(cfg.sk_v.dtype, sinks, bw::offlin(cfg.sk_v, qh));
            if (isnan(sk)) { m_max = NAN; l_sum = NAN; }
            else if (sk > -INFINITY) {
                const float m_new = isnan(m_max) ? NAN : fmaxf(m_max, sk);
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                l_sum = l_sum * alpha + expf(sk - m_new);
                m_max = m_new;
#pragma unroll
                for (int db = 0; db < D_BLKS_Q; ++db) {
                    if (half_idx == 0) { o_acc[db][0] *= alpha; o_acc[db][1] *= alpha; }
                    else               { o_acc[db][2] *= alpha; o_acc[db][3] *= alpha; }
                }
            }
        }
        const bool bad = isnan(m_max) || isnan(l_sum);
        bad_out = bad;
        if (wid == 0 && tg == 0) bw_store_lse(lse_out, cfg, row, qh, m_max, l_sum, bad);
        const float vd = (ROT_BITS == 0 && cfg.kv_dt != RAD_I8 && cfg.has_vdes)
                       ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, seq, cfg.kv_heads, kvh) : 1.0f;
        const float inv_l = bad ? NAN : ((l_sum > 0.0f) ? (vd / l_sum) : 0.0f);
#pragma unroll
        for (int db = 0; db < D_BLKS_Q; ++db) {
            if (half_idx == 0) { o_acc[db][0] = bad ? NAN : (o_acc[db][0] * inv_l); o_acc[db][1] = bad ? NAN : (o_acc[db][1] * inv_l); }
            else               { o_acc[db][2] = bad ? NAN : (o_acc[db][2] * inv_l); o_acc[db][3] = bad ? NAN : (o_acc[db][3] * inv_l); }
        }
    };

    bool bad0 = false, bad1 = false;
    prep_row(valid0, r0, m_max0, l_sum0, 0, bad0);
    prep_row(valid1, r1, m_max1, l_sum1, 1, bad1);

    if constexpr (ROT_BITS != 0) {
        __syncthreads();  /* smem.run is now dead; repurpose smem.wht[16][516] for inverse WHT-512! */
        if (wid == 0 && tg == 0) {
            s_bad_row[grp]     = bad0 ? 1 : 0;
            s_bad_row[grp + 8] = bad1 ? 1 : 0;
        }
#pragma unroll
        for (int db = 0; db < D_BLKS_Q; ++db) {
            const int d0 = d_base + db * 8 + tg * 2;
            smem.wht[grp][d0]         = (valid0 && !bad0) ? o_acc[db][0] : 0.0f;
            smem.wht[grp][d0 + 1]     = (valid0 && !bad0) ? o_acc[db][1] : 0.0f;
            smem.wht[grp + 8][d0]     = (valid1 && !bad1) ? o_acc[db][2] : 0.0f;
            smem.wht[grp + 8][d0 + 1] = (valid1 && !bad1) ? o_acc[db][3] : 0.0f;
        }
        __syncthreads();
        for (int r = wid; r < BM; r += 4) {
            if (s_valid_q[r]) {
                const int64_t o_base = bw::rowoff(cfg.o_v, s_row[r], cfg.q_heads * cfg.head_dim)
                                     + s_qh[r] * cfg.o_head_stride;
                if (s_bad_row[r]) {
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(lane * 16 + j) * cfg.o_ds, NAN);
                } else {
                    float ov[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) ov[j] = smem.wht[r][lane * 16 + j];
                    bw_kvr::inv<512>(ov, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(lane * 16 + j) * cfg.o_ds, ov[j]);
                }
            }
        }
    } else {
        auto store_row = [&](bool valid, int r_idx, int half_idx) {
            if (!valid) return;
            const int64_t o_base = bw::rowoff(cfg.o_v, s_row[r_idx], cfg.q_heads * cfg.head_dim)
                                 + s_qh[r_idx] * cfg.o_head_stride;
#pragma unroll
            for (int db = 0; db < D_BLKS_Q; ++db) {
                const int d0 = d_base + db * 8 + tg * 2;
                const float v0 = (half_idx == 0) ? o_acc[db][0] : o_acc[db][2];
                const float v1 = (half_idx == 0) ? o_acc[db][1] : o_acc[db][3];
                if (d0 < cfg.head_dim) {
                    bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(d0) * cfg.o_ds, v0);
                }
                if (d0 + 1 < cfg.head_dim) {
                    bw::st_dt(cfg.o_v.dtype, out, o_base + static_cast<int64_t>(d0 + 1) * cfg.o_ds, v1);
                }
            }
        };
        store_row(valid0, r0, 0);
        store_row(valid1, r1, 1);
    }
}

template <int HD_PAD, int K_BITS, int V_BITS>
int launch_attn_paged_tc(const RadArgs* a, const RadTensor* q, const RadTensor* kv,
                         const RadTensor* bt, const RadTensor* su,
                         const RadTensor* kd, const RadTensor* vd,
                         const RadTensor* cus, const RadTensor* tpar,
                         const RadTensor* sinks, const RadTensor* out,
                         const RadTensor* lse,
                         const AttnPagedCfg& cfg, cudaStream_t cs) {
    constexpr int BM = (HD_PAD == 512) ? bw_attn::kTc512BlockM
                     : (HD_PAD == 256) ? bw_attn::kTc256BlockM
                                       : bw_attn::kTcBlockM;
    const bool bs16 = (cfg.block_size == 16);
    int64_t n_blocks = 0;
    if (!cus) {
        const int64_t items_per_seq = cfg.fixed_q_len * cfg.gqa;
        const int64_t tiles_per_seq = (items_per_seq + BM - 1) / BM;
        n_blocks = cfg.n_seq * cfg.kv_heads * tiles_per_seq;
    } else {
        const int64_t total_items = cfg.rows * cfg.gqa;
        const int64_t n_tiles     = (total_items + BM - 1) / BM;
        n_blocks = n_tiles * cfg.kv_heads;
    }
    if (n_blocks <= 0) return RAD_OK;
    const bool split_kv = (HD_PAD <= 256) && (cfg.n_splits > 1) && (a && a->scratch);
    const int64_t total_blocks = split_kv ? (n_blocks * cfg.n_splits) : n_blocks;
    if (!bw::grid_fits_1d(total_blocks)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(total_blocks);
    void* lse_p = lse ? lse->data : nullptr;
    float* sc_p = split_kv ? static_cast<float*>(a->scratch) : nullptr;
    if constexpr (HD_PAD == 512) {
        if (bs16) {
            bw_attn_paged_tc512_kernel<K_BITS, V_BITS, true><<<grid, 128, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
        } else {
            bw_attn_paged_tc512_kernel<K_BITS, V_BITS, false><<<grid, 128, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
        }
    } else if constexpr (HD_PAD == 256) {
        if (split_kv) {
            if (bs16) {
                bw_attn_paged_tc256_kernel<K_BITS, V_BITS, true, true><<<grid, 128, 0, cs>>>(
                    q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                    kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                    cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                    sinks ? sinks->data : nullptr, out->data, lse_p, sc_p, cfg);
            } else {
                bw_attn_paged_tc256_kernel<K_BITS, V_BITS, false, true><<<grid, 128, 0, cs>>>(
                    q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                    kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                    cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                    sinks ? sinks->data : nullptr, out->data, lse_p, sc_p, cfg);
            }
        } else if (bs16) {
            bw_attn_paged_tc256_kernel<K_BITS, V_BITS, true, false><<<grid, 128, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p, nullptr, cfg);
        } else {
            bw_attn_paged_tc256_kernel<K_BITS, V_BITS, false, false><<<grid, 128, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p, nullptr, cfg);
        }
    } else {
        if (split_kv) {
            if (bs16) {
                bw_attn_paged_tc_kernel<HD_PAD, K_BITS, V_BITS, true, true><<<grid, 128, 0, cs>>>(
                    q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                    kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                    cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                    sinks ? sinks->data : nullptr, out->data, lse_p, sc_p, cfg);
            } else {
                bw_attn_paged_tc_kernel<HD_PAD, K_BITS, V_BITS, false, true><<<grid, 128, 0, cs>>>(
                    q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                    kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                    cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                    sinks ? sinks->data : nullptr, out->data, lse_p, sc_p, cfg);
            }
        } else if (bs16) {
            bw_attn_paged_tc_kernel<HD_PAD, K_BITS, V_BITS, true, false><<<grid, 128, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p, nullptr, cfg);
        } else {
            bw_attn_paged_tc_kernel<HD_PAD, K_BITS, V_BITS, false, false><<<grid, 128, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p, nullptr, cfg);
        }
    }
    const int rc1 = bw::check_cuda(cudaGetLastError());
    if (rc1 != RAD_OK || !split_kv) return rc1;
    constexpr int kCombineThreads = 256;
    const int64_t n_warps2  = cfg.rows * cfg.q_heads;
    const int64_t grid2_i64 = (n_warps2 * 32 + kCombineThreads - 1) / kCombineThreads;
    if (!bw::grid_fits_1d(grid2_i64)) return RAD_E_SHAPE;
    const unsigned grid2 = static_cast<unsigned>(grid2_i64);
    if constexpr (K_BITS != 0) {
        bw_attn_paged_combine_rot_kernel<HD_PAD><<<grid2, kCombineThreads, 0, cs>>>(
            sc_p, cus ? cus->data : nullptr, sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
    } else {
        bw_attn_paged_combine_kernel<HD_PAD / 32><<<grid2, kCombineThreads, 0, cs>>>(
            sc_p, cus ? cus->data : nullptr, sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
    }
    return bw::check_cuda(cudaGetLastError());
}

template <int HD, int K_BITS, int V_BITS>
int launch_attn_paged_rot_hd(const RadArgs* a, const RadTensor* q, const RadTensor* kv,
                             const RadTensor* bt, const RadTensor* su,
                             const RadTensor* cus, const RadTensor* tpar,
                             const RadTensor* sinks, const RadTensor* out,
                             const RadTensor* lse,
                             const AttnPagedCfg& cfg, cudaStream_t cs) {
    constexpr int kThreads = 256;
    const bool bs16 = (cfg.block_size == 16);
    const uint8_t* kv_u8 = static_cast<const uint8_t*>(kv->data);
    void* lse_p = lse ? lse->data : nullptr;

    if (cfg.gqa >= 2 && cfg.gqa <= 16) {
        const int64_t gqa_grid_i64 = cfg.rows * cfg.kv_heads * cfg.n_splits;
        if (!bw::grid_fits_1d(gqa_grid_i64)) return RAD_E_SHAPE;
        const unsigned gqa_grid = static_cast<unsigned>(gqa_grid_i64);
        const unsigned gqa_blk  = static_cast<unsigned>(cfg.gqa * 32);
        if (bs16) {
            bw_attn_paged_gqa_rot_kernel<HD, K_BITS, V_BITS, true><<<gqa_grid, gqa_blk, 0, cs>>>(
                q->data, kv_u8, static_cast<const int32_t*>(bt->data), su->data,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p,
                (cfg.n_splits > 1) ? static_cast<float*>(a->scratch) : nullptr, cfg);
        } else {
            bw_attn_paged_gqa_rot_kernel<HD, K_BITS, V_BITS, false><<<gqa_grid, gqa_blk, 0, cs>>>(
                q->data, kv_u8, static_cast<const int32_t*>(bt->data), su->data,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p,
                (cfg.n_splits > 1) ? static_cast<float*>(a->scratch) : nullptr, cfg);
        }
        const int rc1 = bw::check_cuda(cudaGetLastError());
        if (rc1 != RAD_OK || cfg.n_splits <= 1) return rc1;
        const int64_t n_warps2 = cfg.rows * cfg.q_heads;
        const int64_t grid2_i64 = (n_warps2 * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(grid2_i64)) return RAD_E_SHAPE;
        const unsigned grid2   = static_cast<unsigned>(grid2_i64);
        bw_attn_paged_combine_rot_kernel<HD><<<grid2, kThreads, 0, cs>>>(
            static_cast<const float*>(a->scratch), cus ? cus->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
        return bw::check_cuda(cudaGetLastError());
    }

    if (cfg.n_splits > 1) {
        const int64_t n_warps1  = cfg.rows * cfg.q_heads * cfg.n_splits;
        const int64_t grid1_i64 = (n_warps1 * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(grid1_i64)) return RAD_E_SHAPE;
        const unsigned grid1    = static_cast<unsigned>(grid1_i64);
        if (bs16) {
            bw_attn_paged_splitk_rot_kernel<HD, K_BITS, V_BITS, true><<<grid1, kThreads, 0, cs>>>(
                q->data, kv_u8, static_cast<const int32_t*>(bt->data), su->data,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                static_cast<float*>(a->scratch), cfg);
        } else {
            bw_attn_paged_splitk_rot_kernel<HD, K_BITS, V_BITS, false><<<grid1, kThreads, 0, cs>>>(
                q->data, kv_u8, static_cast<const int32_t*>(bt->data), su->data,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                static_cast<float*>(a->scratch), cfg);
        }
        const int rc1 = bw::check_cuda(cudaGetLastError());
        if (rc1 != RAD_OK) return rc1;
        const int64_t n_warps2  = cfg.rows * cfg.q_heads;
        const int64_t grid2_i64 = (n_warps2 * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(grid2_i64)) return RAD_E_SHAPE;
        const unsigned grid2    = static_cast<unsigned>(grid2_i64);
        bw_attn_paged_combine_rot_kernel<HD><<<grid2, kThreads, 0, cs>>>(
            static_cast<const float*>(a->scratch), cus ? cus->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
        return bw::check_cuda(cudaGetLastError());
    }

    const int64_t n_warps  = cfg.rows * cfg.q_heads;
    const int64_t grid_i64 = (n_warps * 32 + kThreads - 1) / kThreads;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    const unsigned grid    = static_cast<unsigned>(grid_i64);
    if (bs16) {
        bw_attn_paged_rot_kernel<HD, K_BITS, V_BITS, true><<<grid, kThreads, 0, cs>>>(
            q->data, kv_u8, static_cast<const int32_t*>(bt->data), su->data,
            cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
    } else {
        bw_attn_paged_rot_kernel<HD, K_BITS, V_BITS, false><<<grid, kThreads, 0, cs>>>(
            q->data, kv_u8, static_cast<const int32_t*>(bt->data), su->data,
            cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
    }
    return bw::check_cuda(cudaGetLastError());
}

template <int HD_ITERS>
int launch_attn_paged_hd(const RadArgs* a, const RadTensor* q, const RadTensor* kv,
                         const RadTensor* bt, const RadTensor* su,
                         const RadTensor* kd, const RadTensor* vd,
                         const RadTensor* cus, const RadTensor* tpar,
                         const RadTensor* sinks, const RadTensor* out,
                         const RadTensor* lse,
                         const AttnPagedCfg& cfg, cudaStream_t cs) {
    constexpr int kThreads = 256;
    const bool bs16 = (cfg.block_size == 16);
    void* lse_p = lse ? lse->data : nullptr;

    constexpr int64_t kMaxGqa = (HD_ITERS == 16) ? 12 : 16;
    if (cfg.gqa >= 2 && cfg.gqa <= kMaxGqa) {
        const int64_t gqa_grid_i64 = cfg.rows * cfg.kv_heads * cfg.n_splits;
        if (!bw::grid_fits_1d(gqa_grid_i64)) return RAD_E_SHAPE;
        const unsigned gqa_grid = static_cast<unsigned>(gqa_grid_i64);
        const unsigned gqa_blk  = static_cast<unsigned>(cfg.gqa * 32);
        if (bs16) {
            bw_attn_paged_gqa_kernel<HD_ITERS, true><<<gqa_grid, gqa_blk, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p,
                (cfg.n_splits > 1) ? static_cast<float*>(a->scratch) : nullptr, cfg);
        } else {
            bw_attn_paged_gqa_kernel<HD_ITERS, false><<<gqa_grid, gqa_blk, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                sinks ? sinks->data : nullptr, out->data, lse_p,
                (cfg.n_splits > 1) ? static_cast<float*>(a->scratch) : nullptr, cfg);
        }
        const int rc1 = bw::check_cuda(cudaGetLastError());
        if (rc1 != RAD_OK || cfg.n_splits <= 1) return rc1;
        const int64_t n_warps2  = cfg.rows * cfg.q_heads;
        const int64_t grid2_i64 = (n_warps2 * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(grid2_i64)) return RAD_E_SHAPE;
        const unsigned grid2    = static_cast<unsigned>(grid2_i64);
        bw_attn_paged_combine_kernel<HD_ITERS><<<grid2, kThreads, 0, cs>>>(
            static_cast<const float*>(a->scratch), cus ? cus->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
        return bw::check_cuda(cudaGetLastError());
    }

    if (cfg.n_splits > 1) {
        const int64_t n_warps1  = cfg.rows * cfg.q_heads * cfg.n_splits;
        const int64_t grid1_i64 = (n_warps1 * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(grid1_i64)) return RAD_E_SHAPE;
        const unsigned grid1    = static_cast<unsigned>(grid1_i64);
        if (bs16) {
            bw_attn_paged_splitk_kernel<HD_ITERS, true><<<grid1, kThreads, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                static_cast<float*>(a->scratch), cfg);
        } else {
            bw_attn_paged_splitk_kernel<HD_ITERS, false><<<grid1, kThreads, 0, cs>>>(
                q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
                kd ? kd->data : nullptr, vd ? vd->data : nullptr,
                cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
                static_cast<float*>(a->scratch), cfg);
        }
        const int rc1 = bw::check_cuda(cudaGetLastError());
        if (rc1 != RAD_OK) return rc1;

        const int64_t n_warps2  = cfg.rows * cfg.q_heads;
        const int64_t grid2_i64 = (n_warps2 * 32 + kThreads - 1) / kThreads;
        if (!bw::grid_fits_1d(grid2_i64)) return RAD_E_SHAPE;
        const unsigned grid2    = static_cast<unsigned>(grid2_i64);
        bw_attn_paged_combine_kernel<HD_ITERS><<<grid2, kThreads, 0, cs>>>(
            static_cast<const float*>(a->scratch), cus ? cus->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
        return bw::check_cuda(cudaGetLastError());
    }

    const int64_t n_warps  = cfg.rows * cfg.q_heads;
    const int64_t grid_i64 = (n_warps * 32 + kThreads - 1) / kThreads;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    const unsigned grid    = static_cast<unsigned>(grid_i64);
    if (bs16) {
        bw_attn_paged_kernel<HD_ITERS, true><<<grid, kThreads, 0, cs>>>(
            q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
            kd ? kd->data : nullptr, vd ? vd->data : nullptr,
            cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
    } else {
        bw_attn_paged_kernel<HD_ITERS, false><<<grid, kThreads, 0, cs>>>(
            q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
            kd ? kd->data : nullptr, vd ? vd->data : nullptr,
            cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
            sinks ? sinks->data : nullptr, out->data, lse_p, cfg);
    }
    return bw::check_cuda(cudaGetLastError());
}

int bw_attn_paged_impl(const RadArgs* a, RadStream s, bool is_tree, bool has_sink,
                       bool is_ahead, bool has_lse) {
    const int min_t = (is_tree || has_sink || has_lse) ? 9 : 8;
    if (!a || a->n_t < min_t) return RAD_E_INVAL;
    const RadTensor* q     = rad_arg_in(a, 0);
    const RadTensor* kv    = rad_arg_in(a, 1);
    const RadTensor* bt    = rad_arg_in(a, 2);
    const RadTensor* su    = rad_arg_in(a, 3);
    const RadTensor* kd    = rad_arg_in(a, 4);  /* optional */
    const RadTensor* vd    = rad_arg_in(a, 5);  /* optional */
    const RadTensor* cus   = rad_arg_in(a, 6);  /* optional */
    const RadTensor* sinks = has_sink ? rad_arg_in(a, 7) : nullptr;
    const RadTensor* out   = rad_arg_in(a, has_sink ? 8 : 7);
    const RadTensor* tpar  = (is_tree && a->n_t > 8) ? rad_arg_in(a, 8) : nullptr;
    const RadTensor* lse   = (has_lse && a->n_t > 8) ? rad_arg_in(a, 8) : nullptr;
    if (!q || !kv || !bt || !su || !out) return RAD_E_INVAL;
    if (is_tree && !tpar) return RAD_E_INVAL;
    if (has_sink && !sinks) return RAD_E_INVAL;
    if (has_lse && !lse) return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(out->dtype)) return RAD_E_DTYPE;
    if (has_sink && !bw::is_float_dt(sinks->dtype)) return RAD_E_DTYPE;
    if (has_lse && lse->dtype != RAD_F32) return RAD_E_DTYPE;
    const int k_bits = rad_kvr_k_bits(kv->dtype);
    const int v_bits = rad_kvr_v_bits(kv->dtype);
    const bool is_rot = (k_bits != 0);
    const bool rot_ok = (k_bits == 4 && v_bits == 4) || (k_bits == 6 && v_bits == 6)
#ifdef RAD_OMNI_ONLY
                        /* OMNI-ONLY — DO NOT UPSTREAM: asymmetric 6-bit K / 4-bit V rotated KV (i6-4r). */
                        || (k_bits == 6 && v_bits == 4)
#endif
                        ;
    if (is_rot && !rot_ok) return RAD_E_DTYPE;
    if (kv->dtype != RAD_BF16 && kv->dtype != RAD_F16 && kv->dtype != RAD_F32 &&
        kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8 && !is_rot)
        return RAD_E_DTYPE;
    if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
        if (*kvd) {
            const uint32_t want = rad_dtype_parse(kvd);
            if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype) return RAD_E_DTYPE;
        }
    }
    if (bt->dtype != RAD_I32 || !bw::is_int_dt(su->dtype)) return RAD_E_DTYPE;
    if ((cus && !bw::is_int_dt(cus->dtype)) || (tpar && !bw::is_int_dt(tpar->dtype))) return RAD_E_DTYPE;
    if ((kd && !bw::is_float_dt(kd->dtype)) || (vd && !bw::is_float_dt(vd->dtype))) return RAD_E_DTYPE;

    AttnPagedCfg cfg{};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.head_dim   = rad_args_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    cfg.gqa        = rad_args_geti_or(a, "gqa", 1);
    cfg.block_size = rad_args_geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 16);
    cfg.causal     = static_cast<int>(rad_args_geti_or(a, "causal", 1));
    cfg.window     = rad_args_geti_or(a, "window", 0);
    cfg.ahead      = is_ahead ? 1 : 0;
    if (is_tree && cfg.causal != 1) return RAD_E_UNSUPPORTED;
    if (is_ahead && (cfg.causal != 0 || cfg.window <= 0)) return RAD_E_SHAPE;
    if (cfg.head_dim <= 0 || cfg.head_dim > kMaxHd || cfg.gqa <= 0 || cfg.block_size <= 0 || cfg.window < 0)
        return RAD_E_SHAPE;
    if (is_rot && !rad_kv_i4r_hd_ok(cfg.head_dim)) return RAD_E_SHAPE;

    if (kv->rank != 4 || kv->shape[0] <= 0 || kv->shape[1] <= 0 || kv->shape[2] != cfg.block_size)
        return RAD_E_SHAPE;
    const int64_t kv_min_dim3 = is_rot ? rad_kvr_row_bytes_kv(cfg.head_dim, k_bits, v_bits)
                              : ((kv->dtype == RAD_I8) ? (2 * cfg.head_dim + 4) : (2 * cfg.head_dim));
    if (kv->shape[3] < kv_min_dim3) return RAD_E_SHAPE;
    if ((kv->dtype == RAD_I8 || is_rot) && kv->stride[3] != 1) return RAD_E_SHAPE;
    cfg.kv_blocks = kv->shape[0];
    cfg.kv_heads  = kv->shape[1];
    cfg.q_heads = cfg.gqa * cfg.kv_heads;
    cfg.n_seq   = rad_tensor_numel(su);
    cfg.rows    = rad_tensor_numel(q) / (cfg.q_heads * cfg.head_dim);
    if (cfg.n_seq <= 0 || cfg.rows <= 0) return RAD_E_SHAPE;
    if (q->rank >= 3 && q->shape[q->rank - 2] != cfg.q_heads) return RAD_E_SHAPE;
    if (rad_tensor_numel(out) < cfg.rows * cfg.q_heads * cfg.head_dim) return RAD_E_SHAPE;
    if (!cus && (cfg.rows % cfg.n_seq) != 0) return RAD_E_SHAPE;
    if (cus && rad_tensor_numel(cus) != cfg.n_seq + 1) return RAD_E_SHAPE;
    if (tpar && rad_tensor_numel(tpar) < cfg.rows) return RAD_E_SHAPE;
    if (has_lse && rad_tensor_numel(lse) < cfg.rows * cfg.q_heads) return RAD_E_SHAPE;
    cfg.fixed_q_len = cus ? 0 : (cfg.rows / cfg.n_seq);
    if (is_tree && !cus && cfg.fixed_q_len > 64) return RAD_E_UNSUPPORTED;

    if (bt->rank >= 2 && bt->shape[bt->rank - 2] < cfg.n_seq) return RAD_E_SHAPE;
    cfg.max_blocks = (bt->rank >= 2) ? bt->shape[bt->rank - 1] : (rad_tensor_numel(bt) / cfg.n_seq);
    cfg.bt_pitch   = (bt->rank >= 2) ? bt->stride[bt->rank - 2] : cfg.max_blocks;
    cfg.bt_cs      = (bt->rank >= 2) ? bt->stride[bt->rank - 1] : 1;
    if (cfg.max_blocks <= 0 || cfg.max_blocks > INT32_MAX / cfg.block_size ||
        rad_tensor_numel(bt) < cfg.n_seq * cfg.max_blocks)
        return RAD_E_SHAPE;

    cfg.q_ds          = (q->rank > 0)  ? q->stride[q->rank - 1] : 1;
    cfg.q_head_stride = (q->rank >= 3) ? q->stride[q->rank - 2] : (cfg.head_dim * cfg.q_ds);
    cfg.o_ds          = (out->rank > 0)  ? out->stride[out->rank - 1] : 1;
    cfg.o_head_stride = (out->rank >= 3) ? out->stride[out->rank - 2] : (cfg.head_dim * cfg.o_ds);

    cfg.kv_sd = (kv->rank == 4) ? kv->stride[3] : 1;
    cfg.kv_so = (kv->rank == 4) ? kv->stride[2] : kv_min_dim3;
    cfg.kv_sh = (kv->rank == 4) ? kv->stride[1] : cfg.block_size * cfg.kv_so;
    cfg.kv_sb = (kv->rank == 4) ? kv->stride[0] : cfg.kv_heads * cfg.kv_sh;
    if (is_rot && ((cfg.kv_so & 3) != 0 || (cfg.kv_sh & 3) != 0 || (cfg.kv_sb & 3) != 0 ||
                   (reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u))
        return RAD_E_STRIDE;

    cfg.scale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(cfg.head_dim))));
    if (!std::isfinite(cfg.scale)) return RAD_E_INVAL;
    cfg.q_v       = bw::make_view(q);
    cfg.o_v       = bw::make_view(out);
    cfg.kv_dt     = kv->dtype;
    cfg.su_v      = bw::make_view(su);
    cfg.cu_v      = bw::make_view(cus);
    cfg.tpar_v    = bw::make_view(tpar);
    cfg.has_tpar  = tpar ? 1 : 0;
    cfg.sk_v      = bw::make_view(sinks);
    cfg.has_sinks = sinks ? 1 : 0;
    if (sinks && rad_tensor_numel(sinks) < cfg.q_heads) return RAD_E_SHAPE;

    cfg.rot_mask = is_rot ? rad_kv_i4r_rot_mask() : 0;
    cfg.wht_norm = is_rot ? rad_kv_i4r_norm(static_cast<int>(cfg.head_dim)) : 1.0f;

    cfg.has_lse = has_lse ? 1 : 0;
    cfg.lse_rs  = (has_lse && lse->rank >= 2) ? lse->stride[lse->rank - 2] : cfg.q_heads;
    cfg.lse_cs  = (has_lse && lse->rank >= 2) ? lse->stride[lse->rank - 1]
                : ((has_lse && lse->rank == 1) ? lse->stride[0] : 1);
    if (has_lse && (cfg.lse_cs != 1 || cfg.lse_rs < cfg.q_heads)) return RAD_E_STRIDE;

    cfg.has_kdes = kd ? 1 : 0;
    cfg.has_vdes = vd ? 1 : 0;
    cfg.kdes_nel = kd ? rad_tensor_numel(kd) : 0;
    cfg.vdes_nel = vd ? rad_tensor_numel(vd) : 0;
    cfg.kdes_v   = bw::make_view(kd);
    cfg.vdes_v   = bw::make_view(vd);

    const int64_t q_len_eff = bw_attn::effective_q_len(cfg.rows, cfg.n_seq, cus != nullptr);
    const int64_t max_ctx   = cfg.max_blocks * cfg.block_size;
    const int64_t avail_sc  = (a->scratch && a->scratch_bytes > 0) ? a->scratch_bytes : 0;

    /* use_tensor_core_path requires q_len_eff >= 2, so all single-token decode (q_len_eff == 1)
     * automatically routes to the warp / GQA / Split-KV FlashDecoding path. */
    const bool use_tc = bw_attn::use_tensor_core_path(q_len_eff, cfg.gqa, cfg.head_dim,
                                                      q->dtype, kv->dtype);

    cfg.n_splits = use_tc
        ? bw_attn::choose_tc_splits(cfg.rows, cfg.n_seq, cfg.kv_heads, cfg.q_heads, cfg.gqa,
                                    cfg.head_dim, max_ctx, avail_sc, cus != nullptr)
        : bw_attn::choose_launch_splits(cfg.rows, cfg.q_heads, max_ctx, cfg.head_dim,
                                        avail_sc, false, cfg.kv_heads);

    bw::drain_stale_error(has_lse ? "bw_attn_paged_lse"
                        : (is_ahead ? "bw_attn_paged_ahead"
                        : (has_sink ? "bw_attn_paged_sink"
                        : (is_tree ? "bw_attn_paged_tree" : "bw_attn_paged"))));
    cudaStream_t cs = bw::to_cuda_stream(s);

    if (use_tc) {
        const int hd_bkt = bw_attn::tc_hd_bucket(cfg.head_dim);
        /* Defensive belt-and-suspenders: rotated TC kernels require exact head_dim == hd_bkt
         * so HD=32 (hd_bkt=64) can never enter the 64-wide rotated WHT/unpack path. */
        if (!is_rot || cfg.head_dim == hd_bkt) {
            if (k_bits == 6 && v_bits == 6) {
                if (hd_bkt == 64)       return launch_attn_paged_tc<64, 6, 6>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 128) return launch_attn_paged_tc<128, 6, 6>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 256) return launch_attn_paged_tc<256, 6, 6>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 512) return launch_attn_paged_tc<512, 6, 6>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
#ifdef RAD_OMNI_ONLY
            } else if (k_bits == 6 && v_bits == 4) {
                if (hd_bkt == 64)       return launch_attn_paged_tc<64, 6, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 128) return launch_attn_paged_tc<128, 6, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 256) return launch_attn_paged_tc<256, 6, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 512) return launch_attn_paged_tc<512, 6, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
#endif
            } else if (k_bits == 4 && v_bits == 4) {
                if (hd_bkt == 64)       return launch_attn_paged_tc<64, 4, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 128) return launch_attn_paged_tc<128, 4, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 256) return launch_attn_paged_tc<256, 4, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 512) return launch_attn_paged_tc<512, 4, 4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
            } else {
                if (hd_bkt == 64)       return launch_attn_paged_tc<64, 0, 0>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 128) return launch_attn_paged_tc<128, 0, 0>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 256) return launch_attn_paged_tc<256, 0, 0>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
                else if (hd_bkt == 512) return launch_attn_paged_tc<512, 0, 0>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
            }
        }
    }

    if (is_rot) {
#ifdef RAD_OMNI_ONLY
#define BW_DISP_ROT_ATTN_OMNI(H) \
        else if (k_bits == 6 && v_bits == 4) return launch_attn_paged_rot_hd<H, 6, 4>(a, q, kv, bt, su, cus, tpar, sinks, out, lse, cfg, cs);
#else
#define BW_DISP_ROT_ATTN_OMNI(H)
#endif
#define BW_DISP_ROT_ATTN(H) \
        if (k_bits == 6 && v_bits == 6) return launch_attn_paged_rot_hd<H, 6, 6>(a, q, kv, bt, su, cus, tpar, sinks, out, lse, cfg, cs); \
        BW_DISP_ROT_ATTN_OMNI(H) \
        else return launch_attn_paged_rot_hd<H, 4, 4>(a, q, kv, bt, su, cus, tpar, sinks, out, lse, cfg, cs);
        switch (cfg.head_dim) {
            case 32:  BW_DISP_ROT_ATTN(32);
            case 64:  BW_DISP_ROT_ATTN(64);
            case 128: BW_DISP_ROT_ATTN(128);
            case 256: BW_DISP_ROT_ATTN(256);
            case 512: BW_DISP_ROT_ATTN(512);
            default:  return RAD_E_SHAPE;
        }
#undef BW_DISP_ROT_ATTN
#undef BW_DISP_ROT_ATTN_OMNI
    }

    if (cfg.head_dim <= 64)       return launch_attn_paged_hd<2>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
    else if (cfg.head_dim <= 128) return launch_attn_paged_hd<4>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
    else if (cfg.head_dim <= 256) return launch_attn_paged_hd<8>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
    else                          return launch_attn_paged_hd<16>(a, q, kv, bt, su, kd, vd, cus, tpar, sinks, out, lse, cfg, cs);
}

/* ================================================================== Dense / Vision Attention */

struct AttnDenseCfg {
    int64_t total_q;
    int64_t n_seq;
    int64_t q_heads;
    int64_t kv_heads;
    int64_t gqa;
    int64_t head_dim;
    int     causal;
    int     pad_causal;
    int64_t window;
    int64_t wright;
    int64_t block;
    int64_t cdiv;
    float   scale;
    int     pad_scale;
    int64_t q_rs, q_hs, q_ds;
    int64_t k_rs, k_hs, k_ds;
    int64_t v_rs, v_hs, v_ds;
    int64_t o_rs, o_hs, o_ds;
    uint32_t q_dt, k_dt, v_dt, o_dt;
    bw::TensorView cu_v;
};
static_assert(sizeof(AttnDenseCfg) == 22 * sizeof(int64_t) + 8 * sizeof(int) + sizeof(bw::TensorView),
              "AttnDenseCfg must have no implicit padding");

static inline int64_t bw_dense_row_stride(const RadTensor* t, int64_t cols) {
    if (!t || t->rank < 2) return cols;
    int64_t span = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span == cols) return (i > 0) ? t->stride[i - 1] : cols;
        if (span > cols) break;
    }
    return t->stride[t->rank - 2];
}

template <int HD_ITERS>
__global__ void bw_attn_dense_kernel(const void* q, const void* k, const void* v,
                                     const void* cu, void* out, AttnDenseCfg cfg) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = cfg.total_q * cfg.q_heads;
    if (warp_id >= total_warps) return;

    const int64_t h   = warp_id % cfg.q_heads;
    const int64_t row = warp_id / cfg.q_heads;
    const int64_t kh  = h / cfg.gqa;

    const int64_t cu_end = bw::ld_int(cfg.cu_v.dtype, cu, bw::offlin(cfg.cu_v, cfg.n_seq)) / cfg.cdiv;
    const int64_t cu_beg = bw::ld_int(cfg.cu_v.dtype, cu, bw::offlin(cfg.cu_v, 0)) / cfg.cdiv;
    if (row < cu_beg || row >= cu_end) return;

    int64_t lo = 0, hi = cfg.n_seq;
    while (lo + 1 < hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t cm = bw::ld_int(cfg.cu_v.dtype, cu, bw::offlin(cfg.cu_v, mid)) / cfg.cdiv;
        if (cm <= row) lo = mid;
        else           hi = mid;
    }
    const int64_t b0 = bw::ld_int(cfg.cu_v.dtype, cu, bw::offlin(cfg.cu_v, lo)) / cfg.cdiv;
    const int64_t b1 = bw::ld_int(cfg.cu_v.dtype, cu, bw::offlin(cfg.cu_v, lo + 1)) / cfg.cdiv;
    if (b1 <= b0) return;

    int64_t jbeg = b0;
    int64_t jend = cfg.causal ? (row + 1) : b1;
    if (cfg.window > 0) {
        const int64_t wl = row - cfg.window + 1;
        if (wl > jbeg) jbeg = wl;
        if (!cfg.causal) {
            const int64_t wr = row + (cfg.wright > 0 ? cfg.wright : cfg.window);
            if (wr < jend) jend = wr;
        }
    }
    if (cfg.block > 0) {
        const int64_t blk = b0 + ((row - b0) / cfg.block) * cfg.block;
        if (blk > jbeg) jbeg = blk;
        if (blk + cfg.block < jend) jend = blk + cfg.block;
    }

    float q_reg[HD_ITERS];
    float acc[HD_ITERS];
    const int64_t qb = row * cfg.q_rs + h * cfg.q_hs;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        q_reg[i] = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_dt, q, qb + d * cfg.q_ds) : 0.0f;
        acc[i]   = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int64_t j = jbeg; j < jend; ++j) {
        const int64_t kb = j * cfg.k_rs + kh * cfg.k_hs;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) dot = fmaf(q_reg[i], bw::ld_dt(cfg.k_dt, k, kb + d * cfg.k_ds), dot);
        }
        const float score = bw::warp_sum_f32(dot) * cfg.scale;
        if (score == -INFINITY) continue;

        const float m_new = (isnan(m_max) || isnan(score)) ? NAN : fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        const int64_t vb = j * cfg.v_rs + kh * cfg.v_hs;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) {
                acc[i] = fmaf(p_val, bw::ld_dt(cfg.v_dt, v, vb + d * cfg.v_ds), acc[i] * alpha);
            }
        }
    }

    const bool bad = isnan(m_max) || isnan(l_sum);
    const float inv_l = bad ? NAN : ((l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
    const int64_t ob = row * cfg.o_rs + h * cfg.o_hs;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_dt, out, ob + d * cfg.o_ds, bad ? NAN : (acc[i] * inv_l));
        }
    }
}

}  /* namespace */

extern "C" int64_t bw_rad_attn_paged_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool have_t = (a->t && a->n_t >= 8 &&
                         a->t[0].rank > 0 && a->t[1].rank > 0 &&
                         a->t[2].rank > 0 && a->t[3].rank > 0);
    int64_t hd       = rad_args_geti_or(a, "head_dim", 0);
    int64_t gqa      = rad_args_geti_or(a, "gqa", 1);
    int64_t bs       = rad_args_geti_or(a, "block_size", 0);
    int64_t qh       = rad_args_geti_or(a, "n_head", 0);
    int64_t max_seqs = rad_args_geti_or(a, "max_seqs", 0);
    int64_t q_len    = rad_args_geti_or(a, "q_len", 1);
    int64_t max_ctx  = rad_args_geti_or(a, "max_ctx", 0);

    if (have_t) {
        const RadTensor* q  = &a->t[0];
        const RadTensor* kv = &a->t[1];
        const RadTensor* bt = &a->t[2];
        const RadTensor* su = &a->t[3];
        if (hd <= 0 && q->rank >= 3) hd = q->shape[q->rank - 1];
        if (bs <= 0 && kv->rank == 4) bs = kv->shape[2];
        if (qh <= 0 && kv->rank == 4) qh = gqa * kv->shape[1];
        const int64_t nseq = rad_tensor_numel(su);
        if (max_seqs <= 0) max_seqs = nseq;
        if (hd > 0 && qh > 0 && nseq > 0) {
            const int64_t t_rows = rad_tensor_numel(q) / (qh * hd);
            if (t_rows > 0) { max_seqs = t_rows; q_len = 1; }
        }
        if (max_ctx <= 0 && nseq > 0 && bs > 0) {
            const int64_t maxb = (bt->rank >= 2) ? bt->shape[bt->rank - 1] : (rad_tensor_numel(bt) / nseq);
            max_ctx = maxb * bs;
        }
    }
    if (bs <= 0) bs = 16;
    if (hd <= 0 || hd > kMaxHd || bs <= 0) return 0;
    if (qh <= 0) qh = (gqa > 0) ? (gqa * 8) : 32;

    const bw_attn::SplitKvEnvelope env =
        bw_attn::compute_split_kv_envelope(max_seqs, q_len, qh, hd, max_ctx);
    return env.scratch_bytes;
}

extern "C" int bw_rad_attn_paged(const RadArgs* a, RadStream s) {
    return bw_attn_paged_impl(a, s, false, false, false, false);
}

extern "C" int bw_rad_attn_paged_tree(const RadArgs* a, RadStream s) {
    return bw_attn_paged_impl(a, s, true, false, false, false);
}

extern "C" int bw_rad_attn_paged_sink(const RadArgs* a, RadStream s) {
    return bw_attn_paged_impl(a, s, false, true, false, false);
}

extern "C" int bw_rad_attn_paged_lse(const RadArgs* a, RadStream s) {
    return bw_attn_paged_impl(a, s, false, false, false, true);
}

extern "C" int bw_rad_attn_paged_ahead(const RadArgs* a, RadStream s) {
    return bw_attn_paged_impl(a, s, false, false, true, false);
}

extern "C" int bw_rad_attn_dense(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* q  = rad_arg_in(a, 0);
    const RadTensor* k  = rad_arg_in(a, 1);
    const RadTensor* v  = rad_arg_in(a, 2);
    const RadTensor* cu = rad_arg_in(a, 3);
    const RadTensor* o  = rad_arg_in(a, 4);
    if (!q || !k || !v || !cu || !o) return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(k->dtype) ||
        !bw::is_float_dt(v->dtype) || !bw::is_float_dt(o->dtype) ||
        !bw::is_int_or_mask_dt(cu->dtype))
        return RAD_E_DTYPE;

    AttnDenseCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.head_dim = rad_args_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    cfg.gqa      = rad_args_geti_or(a, "gqa", 1);
    cfg.causal   = static_cast<int>(rad_args_geti_or(a, "causal", 0));
    cfg.window   = rad_args_geti_or(a, "window", 0);
    cfg.wright   = rad_args_geti_or(a, "window_right", 0);
    cfg.block    = rad_args_geti_or(a, "block", 0);
    cfg.cdiv     = rad_args_geti_or(a, "cu_div", 1);
    if (cfg.head_dim <= 0 || cfg.gqa <= 0 || cfg.window < 0 || cfg.block < 0 ||
        cfg.cdiv <= 0 || cfg.wright < 0 || (cfg.wright > 0 && (cfg.causal || cfg.window == 0)))
        return RAD_E_SHAPE;
    if (cfg.head_dim > kMaxHd) return RAD_E_UNSUPPORTED;

    cfg.q_heads  = (q->rank >= 3) ? q->shape[q->rank - 2]
                 : (q->rank == 2 ? (q->shape[1] / cfg.head_dim) : 1);
    cfg.kv_heads = cfg.q_heads / cfg.gqa;
    if (cfg.kv_heads <= 0 || (cfg.q_heads % cfg.gqa) != 0) return RAD_E_SHAPE;
    cfg.n_seq = rad_tensor_numel(cu) - 1;
    if (cfg.n_seq <= 0) return RAD_E_SHAPE;
    cfg.total_q = rad_tensor_numel(q) / (cfg.q_heads * cfg.head_dim);
    if (cfg.total_q <= 0 ||
        rad_tensor_numel(o) < cfg.total_q * cfg.q_heads * cfg.head_dim ||
        rad_tensor_numel(k) < cfg.total_q * cfg.kv_heads * cfg.head_dim ||
        rad_tensor_numel(v) < cfg.total_q * cfg.kv_heads * cfg.head_dim)
        return RAD_E_SHAPE;

    cfg.q_ds = (q->rank >= 2) ? q->stride[q->rank - 1] : 1;
    cfg.q_hs = (q->rank >= 3) ? q->stride[q->rank - 2] : cfg.head_dim * cfg.q_ds;
    cfg.q_rs = bw_dense_row_stride(q, cfg.q_heads * cfg.head_dim);
    cfg.k_ds = (k->rank >= 2) ? k->stride[k->rank - 1] : 1;
    cfg.k_hs = (k->rank >= 3) ? k->stride[k->rank - 2] : cfg.head_dim * cfg.k_ds;
    cfg.k_rs = bw_dense_row_stride(k, cfg.kv_heads * cfg.head_dim);
    cfg.v_ds = (v->rank >= 2) ? v->stride[v->rank - 1] : 1;
    cfg.v_hs = (v->rank >= 3) ? v->stride[v->rank - 2] : cfg.head_dim * cfg.v_ds;
    cfg.v_rs = bw_dense_row_stride(v, cfg.kv_heads * cfg.head_dim);
    cfg.o_ds = (o->rank >= 2) ? o->stride[o->rank - 1] : 1;
    cfg.o_hs = (o->rank >= 3) ? o->stride[o->rank - 2] : cfg.head_dim * cfg.o_ds;
    cfg.o_rs = bw_dense_row_stride(o, cfg.q_heads * cfg.head_dim);
    cfg.q_dt = q->dtype;
    cfg.k_dt = k->dtype;
    cfg.v_dt = v->dtype;
    cfg.o_dt = o->dtype;
    cfg.cu_v = bw::make_view(cu);
    cfg.scale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(cfg.head_dim))));
    if (!std::isfinite(cfg.scale)) return RAD_E_INVAL;

    bw::drain_stale_error("bw_attn_dense");
    constexpr int kThreads = 256;
    const int64_t n_warps = cfg.total_q * cfg.q_heads;
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + kThreads - 1) / kThreads);
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (cfg.head_dim <= 64)       bw_attn_dense_kernel<2><<<grid, kThreads, 0, cs>>>(q->data, k->data, v->data, cu->data, o->data, cfg);
    else if (cfg.head_dim <= 128) bw_attn_dense_kernel<4><<<grid, kThreads, 0, cs>>>(q->data, k->data, v->data, cu->data, o->data, cfg);
    else if (cfg.head_dim <= 256) bw_attn_dense_kernel<8><<<grid, kThreads, 0, cs>>>(q->data, k->data, v->data, cu->data, o->data, cfg);
    else                          bw_attn_dense_kernel<16><<<grid, kThreads, 0, cs>>>(q->data, k->data, v->data, cu->data, o->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}
