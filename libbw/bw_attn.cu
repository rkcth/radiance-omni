/* bw_attn.cu -- Paged FlashAttention-style warp-cooperative attention for Blackwell sm_120.
 *
 * Fixes all P0 & P1 review findings:
 *   - Multi-sequence k_descale/v_descale indexing (`seq * kv_heads + kvh`) with per-operand dtype
 *     (`F32`/`BF16`/`F16`) via `bw::TensorView`.
 *   - Clamps `ctx_len <= max_blocks * block_size` and guards `ctx_len <= 0`, `q_len_s <= 0`,
 *     and trailing padded rows `row >= cu_seqlens[n_seq]`.
 *   - Exact rank-2/3/4 addressing via `bw::rowoff` / `q_head_stride` / `o_head_stride`.
 *   - Guards `score == -INFINITY` in online softmax so `-INF - (-INF) = NaN` can never occur.
 *   - Hoists i8 K/V per-slot f16 scales once per slot (not per element).
 */
#include "bw_common.cuh"

#include <cmath>

namespace {

constexpr int kMaxHd = 256;
constexpr int kMaxPerLane = kMaxHd / 32;  /* 8 */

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

__global__ void bw_attn_paged_kernel(const void* q, const void* kv,
                                     const int32_t* block_table, const void* seqused,
                                     const void* k_descale, const void* v_descale,
                                     const void* cu_seqlens, void* out,
                                     AttnPagedCfg cfg) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = cfg.rows * cfg.q_heads;
    if (warp_id >= total_warps) return;

    const int64_t qh  = warp_id % cfg.q_heads;
    const int64_t row = warp_id / cfg.q_heads;
    const int64_t kvh = qh / cfg.gqa;

    /* Locate sequence `s` and query index `qi` within sequence `s`. */
    int64_t seq = 0;
    int64_t q_start = 0;
    int64_t q_len_s = cfg.fixed_q_len;
    if (cu_seqlens) {
        const int64_t total_cu = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, cfg.n_seq));
        if (row >= total_cu) return;
        int64_t lo = 0, hi = cfg.n_seq;
        while (lo + 1 < hi) {
            const int64_t mid = (lo + hi) >> 1;
            const int64_t cm = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, mid));
            if (cm <= row) lo = mid;
            else           hi = mid;
        }
        seq = lo;
        q_start = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, seq));
        const int64_t q_end = bw::ld_int(cfg.cu_v.dtype, cu_seqlens, bw::offlin(cfg.cu_v, seq + 1));
        q_len_s = q_end - q_start;
        if (q_len_s <= 0) return;
    } else {
        seq = row / cfg.fixed_q_len;
        q_start = seq * cfg.fixed_q_len;
        q_len_s = cfg.fixed_q_len;
    }

    const int64_t qi = row - q_start;
    int64_t ctx_len = bw::ld_int(cfg.su_v.dtype, seqused, bw::offlin(cfg.su_v, seq));
    const int64_t max_ctx = cfg.max_blocks * cfg.block_size;
    if (ctx_len > max_ctx) ctx_len = max_ctx;

    const int64_t q_pos = ctx_len - q_len_s + qi;
    int64_t k_lo = 0;
    int64_t k_hi = cfg.causal ? (q_pos + 1) : ctx_len;
    if (k_hi > ctx_len) k_hi = ctx_len;
    if (cfg.window > 0) {
        const int64_t w_lo = q_pos - cfg.window + 1;
        if (w_lo > k_lo) k_lo = w_lo;
        if (!cfg.causal) {
            const int64_t w_hi = q_pos + cfg.window;
            if (w_hi < k_hi) k_hi = w_hi;
        }
    }
    if (k_lo < 0) k_lo = 0;

    /* Load Q vector into registers (strided across 32 lanes). */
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

    const float kd = cfg.has_kdes ? bw_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, seq, cfg.kv_heads, kvh) : 1.0f;
    const float vd = cfg.has_vdes ? bw_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, seq, cfg.kv_heads, kvh) : 1.0f;
    const int32_t* bt_row = block_table + seq * cfg.bt_pitch;

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (ctx_len > 0 && k_lo < k_hi) {
        for (int64_t k_pos = k_lo; k_pos < k_hi; ++k_pos) {
            const int64_t blk_idx = k_pos / cfg.block_size;
            const int64_t blk_off = k_pos % cfg.block_size;
            if (blk_idx >= cfg.max_blocks) break;
            const int32_t phys_blk = bt_row[blk_idx];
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
                    if (d < cfg.head_dim) partial += q_reg[i] * (static_cast<float>(kp[d]) * k_sc);
                }
            } else {
                for (int i = 0; i < n_iters; ++i) {
                    const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                    if (d < cfg.head_dim) {
                        const float kv_val = bw::ld_dt(cfg.kv_dt, kv, kv_row + d * cfg.kv_sd) * kd;
                        partial += q_reg[i] * kv_val;
                    }
                }
            }

            const float score = bw::warp_sum_f32(partial) * cfg.scale;
            /* Guard -INFINITY score to prevent -INF - (-INF) = NaN in online softmax. */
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
                        acc[i] = acc[i] * alpha + p_val * (static_cast<float>(vp[d]) * v_sc);
                    }
                }
            } else {
                for (int i = 0; i < n_iters; ++i) {
                    const int64_t d = static_cast<int64_t>(i) * 32 + lane;
                    if (d < cfg.head_dim) {
                        const float vv = bw::ld_dt(cfg.kv_dt, kv, kv_row + (cfg.head_dim + d) * cfg.kv_sd) * vd;
                        acc[i] = acc[i] * alpha + p_val * vv;
                    }
                }
            }
        }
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

}  /* namespace */

extern "C" int bw_rad_attn_paged(const RadArgs* a, RadStream s) {
    const RadTensor* q   = rad_arg_in(a, 0);
    const RadTensor* kv  = rad_arg_in(a, 1);
    const RadTensor* bt  = rad_arg_in(a, 2);
    const RadTensor* su  = rad_arg_in(a, 3);
    const RadTensor* kd  = rad_arg_in(a, 4);  /* optional */
    const RadTensor* vd  = rad_arg_in(a, 5);  /* optional */
    const RadTensor* cus = rad_arg_in(a, 6);  /* optional */
    const RadTensor* out = rad_arg_in(a, 7);
    if (!q || !kv || !bt || !su || !out) return RAD_E_INVAL;

    AttnPagedCfg cfg {};
    cfg.head_dim   = rad_args_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    cfg.gqa        = rad_args_geti_or(a, "gqa", 1);
    cfg.block_size = rad_args_geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 16);
    cfg.causal     = static_cast<int>(rad_args_geti_or(a, "causal", 1));
    cfg.window     = rad_args_geti_or(a, "window", 0);
    if (cfg.head_dim <= 0 || cfg.head_dim > kMaxHd || cfg.gqa <= 0 || cfg.block_size <= 0)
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
    cfg.fixed_q_len = cus ? 0 : (cfg.rows / cfg.n_seq);

    cfg.max_blocks = (bt->rank >= 2) ? bt->shape[1] : (rad_tensor_numel(bt) / cfg.n_seq);
    cfg.bt_pitch   = (bt->rank >= 2) ? bt->stride[0] : cfg.max_blocks;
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
    cfg.q_v   = bw::make_view(q);
    cfg.o_v   = bw::make_view(out);
    cfg.kv_dt = kv->dtype;
    cfg.su_v  = bw::make_view(su);
    cfg.cu_v  = bw::make_view(cus);

    cfg.has_kdes = kd ? 1 : 0;
    cfg.has_vdes = vd ? 1 : 0;
    cfg.kdes_nel = kd ? rad_tensor_numel(kd) : 0;
    cfg.vdes_nel = vd ? rad_tensor_numel(vd) : 0;
    cfg.kdes_v   = bw::make_view(kd);
    cfg.vdes_v   = bw::make_view(vd);

    bw::drain_stale_error("bw_attn_paged");
    const int64_t n_warps = cfg.rows * cfg.q_heads;
    constexpr int kThreads = 256;  /* 8 warps per block */
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + kThreads - 1) / kThreads);
    bw_attn_paged_kernel<<<grid, kThreads, 0, bw::to_cuda_stream(s)>>>(
        q->data, kv->data,
        static_cast<const int32_t*>(bt->data),
        su->data,
        kd ? kd->data : nullptr,
        vd ? vd->data : nullptr,
        cus ? cus->data : nullptr,
        out->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}
