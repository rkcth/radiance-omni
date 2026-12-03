/* bw_attn.cu -- Paged FlashAttention + Split-KV FlashDecoding, Speculative Tree Attention
 * (`attn_paged_tree`), and Dense/Vision Attention (`attn_dense`) for Blackwell sm_120.
 *
 * Highlights:
 *   - Long-context Split-KV FlashDecoding in `bw_attn_paged` & `bw_attn_paged_tree`: for low-M
 *     decode/verify when `max_blocks * block_size >= 512` and arena scratch is available, splits
 *     KV positions across up to 32 CTAs per (row, q_head) and reduces in exact log-sum-exp space,
 *     saturating all 188 SMs (RTX PRO 6000) / 70 SMs (RTX 5070 Ti).
 *   - Full `attn_paged_tree` ancestor bitmask & tree-depth sliding window support (Gemma 4 / DFlash2).
 *   - Full `attn_dense` support (causal/non-causal, window, window_right, block, cu_div, GQA,
 *     head_dim up to 512) for Gemma 4 Vision, Qwen3-VL, and encoder towers.
 */
#include "bw_common.cuh"

#include <algorithm>
#include <cmath>

namespace {

constexpr int kMaxHd          = 256;
constexpr int kMaxPerLane     = kMaxHd / 32;      /* 8 */
constexpr int kMaxDenseHd     = 512;
constexpr int kMaxDensePerLn  = kMaxDenseHd / 32; /* 16 */
constexpr int kMaxKvSplits    = 32;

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
    int64_t kv_sb;
    int64_t kv_sh;
    int64_t kv_so;
    int64_t kv_sd;
    int     causal;
    int64_t window;
    float   scale;
    bw::TensorView q_v;
    bw::TensorView o_v;
    uint32_t kv_dt;
    int     has_kdes;
    int     has_vdes;
    int64_t kdes_nel;
    int64_t vdes_nel;
    bw::TensorView kdes_v;
    bw::TensorView vdes_v;
    bw::TensorView su_v;
    bw::TensorView cu_v;
    bw::TensorView tpar_v;
    int     has_tpar;
    int     n_splits;
};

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
        const int64_t total_cu = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, cfg.n_seq));
        if (row >= total_cu) return qb;
        int64_t lo = 0, hi = cfg.n_seq;
        while (lo + 1 < hi) {
            const int64_t mid = (lo + hi) >> 1;
            const int64_t cm = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, mid));
            if (cm <= row) lo = mid;
            else           hi = mid;
        }
        seq     = lo;
        q_start = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, seq));
        const int64_t q_end = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, seq + 1));
        q_len_s = q_end - q_start;
        if (q_len_s <= 0) return qb;
    } else {
        seq     = row / cfg.fixed_q_len;
        q_start = seq * cfg.fixed_q_len;
        q_len_s = cfg.fixed_q_len;
    }

    const int64_t qi = row - q_start;
    int64_t ctx_len  = bw::ld_int(cfg.su_v.dtype, seqused, bw::offlin(cfg.su_v, seq));
    const int64_t max_ctx = cfg.max_blocks * cfg.block_size;
    if (ctx_len > max_ctx) ctx_len = max_ctx;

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
        if (!cfg.causal) {
            const int64_t w_hi = wpos + cfg.window;
            if (w_hi < k_hi) k_hi = w_hi;
        }
    }
    if (k_lo < 0) k_lo = 0;

    qb.seq   = seq;
    qb.k_lo  = k_lo;
    qb.k_hi  = (ctx_len > 0) ? k_hi : 0;
    qb.base  = base;
    qb.tmask = tmask;
    qb.tree  = tree;
    qb.valid = 1;
    return qb;
}

__device__ __forceinline__ void bw_attn_kv_range(
    const float* q_reg, float* acc, float& m_max, float& l_sum,
    const void* kv, const int32_t* bt_row,
    int64_t kvh, int64_t k_lo, int64_t k_hi,
    int tree, int64_t base, uint64_t tmask,
    float kd, float vd, int n_iters, int lane, const AttnPagedCfg& cfg) {
    for (int64_t k_pos = k_lo; k_pos < k_hi; ++k_pos) {
        if (tree && k_pos >= base) {
            const int64_t rel = k_pos - base;
            if (rel >= 64 || !((tmask >> rel) & 1ull)) continue;
        }
        const int64_t blk_idx = k_pos / cfg.block_size;
        const int64_t blk_off = k_pos % cfg.block_size;
        if (blk_idx >= cfg.max_blocks) break;
        const int32_t phys_blk = bt_row[blk_idx * cfg.bt_cs];
        if (phys_blk < 0) continue;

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
            for (int i = 0; i < n_iters; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) partial = fmaf(q_reg[i], static_cast<float>(kp[d]) * k_sc, partial);
            }
        } else {
            for (int i = 0; i < n_iters; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) {
                    const float kv_val = bw::ld_dt(cfg.kv_dt, kv, kv_row + d * cfg.kv_sd) * kd;
                    partial = fmaf(q_reg[i], kv_val, partial);
                }
            }
        }

        const float score = bw::warp_sum_f32(partial) * cfg.scale;
        if (score == -INFINITY) continue;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        if (cfg.kv_dt == RAD_I8) {
            const int8_t* vp = reinterpret_cast<const int8_t*>(static_cast<const uint8_t*>(kv) + kv_row) + cfg.head_dim;
            for (int i = 0; i < n_iters; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) {
                    acc[i] = fmaf(p_val, static_cast<float>(vp[d]) * v_sc, acc[i] * alpha);
                }
            }
        } else {
            for (int i = 0; i < n_iters; ++i) {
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
__global__ void bw_attn_paged_kernel(const void* q, const void* kv,
                                     const int32_t* block_table, const void* seqused,
                                     const void* k_descale, const void* v_descale,
                                     const void* cu_seqlens, const void* tpar,
                                     void* out, AttnPagedCfg cfg) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = cfg.rows * cfg.q_heads;
    if (warp_id >= total_warps) return;

    const int64_t qh  = warp_id % cfg.q_heads;
    const int64_t row = warp_id / cfg.q_heads;
    const int64_t kvh = qh / cfg.gqa;

    const QueryBounds qb = bw_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid) return;

    float q_reg[kMaxPerLane];
    float acc[kMaxPerLane];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
    const int n_iters = static_cast<int>((cfg.head_dim + 31) / 32);
    for (int i = 0; i < n_iters; ++i) {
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
        bw_attn_kv_range(q_reg, acc, m_max, l_sum, kv, bt_row, kvh,
                         qb.k_lo, qb.k_hi, qb.tree, qb.base, qb.tmask,
                         kd, vd, n_iters, lane, cfg);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, acc[i] * inv_l);
        }
    }
}

/* Split-KV FlashDecoding Pass 1: 1 warp per (row, qh, split). Writes [partial_acc[hd], m, l] to scratch. */
__global__ void bw_attn_paged_splitk_kernel(const void* q, const void* kv,
                                            const int32_t* block_table, const void* seqused,
                                            const void* k_descale, const void* v_descale,
                                            const void* cu_seqlens, const void* tpar,
                                            float* __restrict__ scratch, AttnPagedCfg cfg) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = cfg.rows * cfg.q_heads * cfg.n_splits;
    if (warp_id >= total_warps) return;

    const int64_t sp   = warp_id % cfg.n_splits;
    const int64_t head_idx = warp_id / cfg.n_splits;
    const int64_t qh   = head_idx % cfg.q_heads;
    const int64_t row  = head_idx / cfg.q_heads;
    const int64_t kvh  = qh / cfg.gqa;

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

    float q_reg[kMaxPerLane];
    float acc[kMaxPerLane];
    const int64_t q_row_base = bw::rowoff(cfg.q_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t q_base     = q_row_base + qh * cfg.q_head_stride;
    const int n_iters = static_cast<int>((cfg.head_dim + 31) / 32);
    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        q_reg[i] = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_v.dtype, q, q_base + d * cfg.q_ds) : 0.0f;
        acc[i]   = 0.0f;
    }

    const float kd = cfg.has_kdes ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const float vd = cfg.has_vdes ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, qb.seq, cfg.kv_heads, kvh) : 1.0f;
    const int32_t* bt_row = block_table + qb.seq * cfg.bt_pitch;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    bw_attn_kv_range(q_reg, acc, m_max, l_sum, kv, bt_row, kvh,
                     s_lo, s_hi, qb.tree, qb.base, qb.tmask,
                     kd, vd, n_iters, lane, cfg);

    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) dst[d] = acc[i];
    }
    if (lane == 0) {
        dst[cfg.head_dim]     = m_max;
        dst[cfg.head_dim + 1] = l_sum;
    }
}

/* Split-KV FlashDecoding Pass 2: 1 warp per (row, qh), exact log-sum-exp combine. */
__global__ void bw_attn_paged_combine_kernel(const float* __restrict__ scratch,
                                             const void* cu_seqlens,
                                             void* out, AttnPagedCfg cfg) {
    const int64_t head_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (head_idx >= cfg.rows * cfg.q_heads) return;

    const int64_t qh  = head_idx % cfg.q_heads;
    const int64_t row = head_idx / cfg.q_heads;
    if (cu_seqlens) {
        const int64_t total_cu = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, cfg.n_seq));
        if (row >= total_cu) return;
    }

    const int64_t stride_f = cfg.head_dim + 2;
    const float* base_p = scratch + head_idx * cfg.n_splits * stride_f;

    float m_glob = -INFINITY;
    for (int sp = 0; sp < cfg.n_splits; ++sp) {
        const float ms = base_p[sp * stride_f + cfg.head_dim];
        const float ls = base_p[sp * stride_f + cfg.head_dim + 1];
        if (ls > 0.0f && ms > m_glob) m_glob = ms;
    }

    float acc[kMaxPerLane];
    const int n_iters = static_cast<int>((cfg.head_dim + 31) / 32);
    for (int i = 0; i < n_iters; ++i) acc[i] = 0.0f;

    float l_glob = 0.0f;
    if (m_glob > -INFINITY) {
        for (int sp = 0; sp < cfg.n_splits; ++sp) {
            const float* src = base_p + sp * stride_f;
            const float ms   = src[cfg.head_dim];
            const float ls   = src[cfg.head_dim + 1];
            if (!(ls > 0.0f) || ms == -INFINITY) continue;
            const float w = expf(ms - m_glob);
            l_glob += ls * w;
            for (int i = 0; i < n_iters; ++i) {
                const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                if (d < cfg.head_dim) acc[i] = fmaf(src[d], w, acc[i]);
            }
        }
    }

    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    const int64_t o_row_base = bw::rowoff(cfg.o_v, row, cfg.q_heads * cfg.head_dim);
    const int64_t o_base     = o_row_base + qh * cfg.o_head_stride;
    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_v.dtype, out, o_base + d * cfg.o_ds, acc[i] * inv_l);
        }
    }
}

int choose_kv_splits(int64_t rows, int64_t q_heads, int64_t max_ctx, int64_t head_dim,
                     int64_t scratch_bytes) {
    if (rows > 32 || max_ctx < 512 || scratch_bytes <= 0) return 1;
    const int64_t per_split_bytes = rows * q_heads * (head_dim + 2) * static_cast<int64_t>(sizeof(float));
    if (per_split_bytes <= 0) return 1;
    int64_t max_by_mem = scratch_bytes / per_split_bytes;
    int64_t max_by_ctx = max_ctx / 64;
    int64_t want = (256 + rows * q_heads - 1) / (rows * q_heads);
    if (want < 4) want = 4;
    int64_t sp = std::min({ want, static_cast<int64_t>(kMaxKvSplits), max_by_mem, max_by_ctx });
    return (sp >= 2) ? static_cast<int>(sp) : 1;
}

int bw_attn_paged_impl(const RadArgs* a, RadStream s, bool is_tree) {
    if (!a || a->n_t < (is_tree ? 9 : 8)) return RAD_E_INVAL;
    const RadTensor* q    = rad_arg_in(a, 0);
    const RadTensor* kv   = rad_arg_in(a, 1);
    const RadTensor* bt   = rad_arg_in(a, 2);
    const RadTensor* su   = rad_arg_in(a, 3);
    const RadTensor* kd   = rad_arg_in(a, 4);  /* optional */
    const RadTensor* vd   = rad_arg_in(a, 5);  /* optional */
    const RadTensor* cus  = rad_arg_in(a, 6);  /* optional */
    const RadTensor* out  = rad_arg_in(a, 7);
    const RadTensor* tpar = (a->n_t > 8) ? rad_arg_in(a, 8) : nullptr;
    if (!q || !kv || !bt || !su || !out) return RAD_E_INVAL;
    if (is_tree && !tpar) return RAD_E_INVAL;

    AttnPagedCfg cfg {};
    cfg.head_dim   = rad_args_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    cfg.gqa        = rad_args_geti_or(a, "gqa", 1);
    cfg.block_size = rad_args_geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 16);
    cfg.causal     = static_cast<int>(rad_args_geti_or(a, "causal", 1));
    cfg.window     = rad_args_geti_or(a, "window", 0);
    if (is_tree && cfg.causal != 1) return RAD_E_UNSUPPORTED;
    if (cfg.head_dim <= 0 || cfg.head_dim > kMaxHd || cfg.gqa <= 0 || cfg.block_size <= 0 || cfg.window < 0)
        return RAD_E_SHAPE;

    cfg.kv_heads = (kv->rank == 4) ? kv->shape[1] : 0;
    if (cfg.kv_heads <= 0) return RAD_E_SHAPE;
    cfg.q_heads = cfg.gqa * cfg.kv_heads;
    cfg.n_seq   = rad_tensor_numel(su);
    cfg.rows    = rad_tensor_numel(q) / (cfg.q_heads * cfg.head_dim);
    if (cfg.n_seq <= 0 || cfg.rows <= 0) return RAD_E_SHAPE;
    if (q->rank >= 3 && q->shape[q->rank - 2] != cfg.q_heads) return RAD_E_SHAPE;
    if (rad_tensor_numel(out) < cfg.rows * cfg.q_heads * cfg.head_dim) return RAD_E_SHAPE;
    if (!cus && (cfg.rows % cfg.n_seq) != 0) return RAD_E_SHAPE;
    if (cus && rad_tensor_numel(cus) != cfg.n_seq + 1) return RAD_E_SHAPE;
    if (tpar && rad_tensor_numel(tpar) < cfg.rows) return RAD_E_SHAPE;
    cfg.fixed_q_len = cus ? 0 : (cfg.rows / cfg.n_seq);

    cfg.max_blocks = (bt->rank >= 2) ? bt->shape[bt->rank - 1] : (rad_tensor_numel(bt) / cfg.n_seq);
    cfg.bt_pitch   = (bt->rank >= 2) ? bt->stride[bt->rank - 2] : cfg.max_blocks;
    cfg.bt_cs      = (bt->rank >= 2) ? bt->stride[bt->rank - 1] : 1;
    if (cfg.max_blocks <= 0) return RAD_E_SHAPE;
    if (bt->dtype != RAD_I32) return RAD_E_DTYPE;

    cfg.q_head_stride = (q->rank >= 3) ? q->stride[q->rank - 2] : cfg.head_dim;
    cfg.q_ds          = (q->rank > 0)  ? q->stride[q->rank - 1] : 1;
    cfg.o_head_stride = (out->rank >= 3) ? out->stride[out->rank - 2] : cfg.head_dim;
    cfg.o_ds          = (out->rank > 0)  ? out->stride[out->rank - 1] : 1;

    cfg.kv_sd = (kv->rank == 4) ? kv->stride[3] : 1;
    cfg.kv_so = (kv->rank == 4) ? kv->stride[2] : (kv->dtype == RAD_I8 ? (2 * cfg.head_dim + 4) : (2 * cfg.head_dim));
    cfg.kv_sh = (kv->rank == 4) ? kv->stride[1] : cfg.block_size * cfg.kv_so;
    cfg.kv_sb = (kv->rank == 4) ? kv->stride[0] : cfg.kv_heads * cfg.kv_sh;

    cfg.scale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(cfg.head_dim))));
    if (!std::isfinite(cfg.scale)) return RAD_E_INVAL;
    cfg.q_v      = bw::make_view(q);
    cfg.o_v      = bw::make_view(out);
    cfg.kv_dt    = kv->dtype;
    cfg.su_v     = bw::make_view(su);
    cfg.cu_v     = bw::make_view(cus);
    cfg.tpar_v   = bw::make_view(tpar);
    cfg.has_tpar = tpar ? 1 : 0;

    cfg.has_kdes = kd ? 1 : 0;
    cfg.has_vdes = vd ? 1 : 0;
    cfg.kdes_nel = kd ? rad_tensor_numel(kd) : 0;
    cfg.vdes_nel = vd ? rad_tensor_numel(vd) : 0;
    cfg.kdes_v   = bw::make_view(kd);
    cfg.vdes_v   = bw::make_view(vd);

    const int64_t max_ctx = cfg.max_blocks * cfg.block_size;
    const int64_t avail_sc = (a->scratch && a->scratch_bytes > 0) ? a->scratch_bytes : 0;
    cfg.n_splits = choose_kv_splits(cfg.rows, cfg.q_heads, max_ctx, cfg.head_dim, avail_sc);

    bw::drain_stale_error(is_tree ? "bw_attn_paged_tree" : "bw_attn_paged");
    cudaStream_t cs = bw::to_cuda_stream(s);
    constexpr int kThreads = 256;

    if (cfg.n_splits > 1) {
        const int64_t n_warps1 = cfg.rows * cfg.q_heads * cfg.n_splits;
        const unsigned grid1   = static_cast<unsigned>((n_warps1 * 32 + kThreads - 1) / kThreads);
        bw_attn_paged_splitk_kernel<<<grid1, kThreads, 0, cs>>>(
            q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
            kd ? kd->data : nullptr, vd ? vd->data : nullptr,
            cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
            static_cast<float*>(a->scratch), cfg);
        const int rc1 = bw::check_cuda(cudaGetLastError());
        if (rc1 != RAD_OK) return rc1;

        const int64_t n_warps2 = cfg.rows * cfg.q_heads;
        const unsigned grid2   = static_cast<unsigned>((n_warps2 * 32 + kThreads - 1) / kThreads);
        bw_attn_paged_combine_kernel<<<grid2, kThreads, 0, cs>>>(
            static_cast<const float*>(a->scratch), cus ? cus->data : nullptr, out->data, cfg);
        return bw::check_cuda(cudaGetLastError());
    }

    const int64_t n_warps = cfg.rows * cfg.q_heads;
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + kThreads - 1) / kThreads);
    bw_attn_paged_kernel<<<grid, kThreads, 0, cs>>>(
        q->data, kv->data, static_cast<const int32_t*>(bt->data), su->data,
        kd ? kd->data : nullptr, vd ? vd->data : nullptr,
        cus ? cus->data : nullptr, tpar ? tpar->data : nullptr,
        out->data, cfg);
    return bw::check_cuda(cudaGetLastError());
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
    int64_t window;
    int64_t wright;
    int64_t block;
    int64_t cdiv;
    float   scale;
    int64_t q_rs, q_hs, q_ds;
    int64_t k_rs, k_hs, k_ds;
    int64_t v_rs, v_hs, v_ds;
    int64_t o_rs, o_hs, o_ds;
    uint32_t q_dt, k_dt, v_dt, o_dt;
    bw::TensorView cu_v;
};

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

    float q_reg[kMaxDensePerLn];
    float acc[kMaxDensePerLn];
    const int64_t qb = row * cfg.q_rs + h * cfg.q_hs;
    const int n_iters = static_cast<int>((cfg.head_dim + 31) / 32);
    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        q_reg[i] = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_dt, q, qb + d * cfg.q_ds) : 0.0f;
        acc[i]   = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int64_t j = jbeg; j < jend; ++j) {
        const int64_t kb = j * cfg.k_rs + kh * cfg.k_hs;
        float dot = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) dot = fmaf(q_reg[i], bw::ld_dt(cfg.k_dt, k, kb + d * cfg.k_ds), dot);
        }
        const float score = bw::warp_sum_f32(dot) * cfg.scale;
        if (score == -INFINITY) continue;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        const int64_t vb = j * cfg.v_rs + kh * cfg.v_hs;
        for (int i = 0; i < n_iters; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) {
                acc[i] = fmaf(p_val, bw::ld_dt(cfg.v_dt, v, vb + d * cfg.v_ds), acc[i] * alpha);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const int64_t ob = row * cfg.o_rs + h * cfg.o_hs;
    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_dt, out, ob + d * cfg.o_ds, acc[i] * inv_l);
        }
    }
}

}  /* namespace */

extern "C" int64_t bw_rad_attn_paged_scratch(const RadArgs* a) {
    if (!a || a->n_t < 8 || !a->t) return 0;
    const RadTensor* q  = &a->t[0];
    const RadTensor* kv = &a->t[1];
    const RadTensor* bt = &a->t[2];
    const RadTensor* su = &a->t[3];
    if (q->rank <= 0 || kv->rank <= 0 || bt->rank <= 0 || su->rank <= 0) return 0;
    const int64_t hd   = rad_args_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa  = rad_args_geti_or(a, "gqa", 1);
    const int64_t bs   = rad_args_geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 16);
    const int64_t kvh  = (kv->rank == 4) ? kv->shape[1] : 0;
    const int64_t qh   = gqa * kvh;
    const int64_t nseq = rad_tensor_numel(su);
    if (hd <= 0 || qh <= 0 || bs <= 0 || nseq <= 0) return 0;
    const int64_t rows = rad_tensor_numel(q) / (qh * hd);
    const int64_t maxb = (bt->rank >= 2) ? bt->shape[bt->rank - 1] : (rad_tensor_numel(bt) / nseq);
    if (rows <= 0 || rows > 32 || maxb * bs < 512) return 0;
    const int64_t need = rows * qh * kMaxKvSplits * (hd + 2) * static_cast<int64_t>(sizeof(float));
    return (need + 255) & ~static_cast<int64_t>(255);
}

extern "C" int bw_rad_attn_paged(const RadArgs* a, RadStream s) {
    return bw_attn_paged_impl(a, s, false);
}

extern "C" int bw_rad_attn_paged_tree(const RadArgs* a, RadStream s) {
    return bw_attn_paged_impl(a, s, true);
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

    AttnDenseCfg cfg{};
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
    if (cfg.head_dim > kMaxDenseHd) return RAD_E_UNSUPPORTED;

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
    bw_attn_dense_kernel<<<grid, kThreads, 0, bw::to_cuda_stream(s)>>>(
        q->data, k->data, v->data, cu->data, o->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}
