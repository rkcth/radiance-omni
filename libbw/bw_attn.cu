/* bw_attn.cu -- Paged FlashAttention-style warp-cooperative attention for Blackwell sm_120.
 *
 * Supports:
 *   - q_dtype: bf16, f16, f32
 *   - kv_dtype: bf16, f16, fp8_e4m3 (with optional k_descale/v_descale), i8 (with f16 per-head scales)
 *   - head_dim: up to 256 (64, 128, 256 -- covers Qwen3.5, Gemma 4, Ripple-65B, Qwen4Exp)
 *   - gqa: 1..16 (including Ripple-65B h128_gqa10, Qwen3.5 h256_gqa6, Gemma 4 h256_gqa2)
 *   - block_size == 16, ragged batches via optional cu_seqlens, causal & non-causal, sliding window
 *
 * Online softmax in f32: one warp per (query_row, q_head) keeps Q in registers (head_dim <= 256 ->
 * at most 8 floats/lane), streams K/V slots from paged blocks, maintains running (m_i, l_i, o_i),
 * and writes RTNE-narrowed output.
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
    int64_t bt_pitch;
    int64_t q_row_pitch;
    int64_t q_head_stride;
    int64_t o_row_pitch;
    int64_t o_head_stride;
    int64_t kv_sb;
    int64_t kv_sh;
    int64_t kv_so;
    int     causal;
    int64_t window;
    float   scale;
    uint32_t q_dt;
    uint32_t kv_dt;
    uint32_t o_dt;
    int     has_kdes;
    int     has_vdes;
    int     kdes_per_head;
    int     vdes_per_head;
};

__device__ __forceinline__ float bw_load_kv_elem(const void* kv, uint32_t kv_dt,
                                                 int64_t row_off, int64_t head_dim,
                                                 int half, int64_t d, float descale) {
    if (kv_dt == RAD_I8) {
        const uint8_t* p = static_cast<const uint8_t*>(kv) + row_off;
        const int8_t c = reinterpret_cast<const int8_t*>(p)[half * head_dim + d];
        uint16_t hs;
        const uint8_t* sp = p + 2 * head_dim + 2 * half;
        hs = static_cast<uint16_t>(sp[0]) | (static_cast<uint16_t>(sp[1]) << 8);
        return static_cast<float>(c) * bw::f16_to_f32(hs);
    }
    return bw::ld_dt(kv_dt, kv, row_off + half * head_dim + d) * descale;
}

__global__ void bw_attn_paged_kernel(const void* q, const void* kv,
                                     const int32_t* block_table, const int32_t* seqused,
                                     const float* k_descale, const float* v_descale,
                                     const int32_t* cu_seqlens, void* out,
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
        int64_t lo = 0, hi = cfg.n_seq;
        while (lo + 1 < hi) {
            const int64_t mid = (lo + hi) >> 1;
            if (cu_seqlens[mid] <= row) lo = mid;
            else                        hi = mid;
        }
        seq = lo;
        q_start = cu_seqlens[seq];
        q_len_s = cu_seqlens[seq + 1] - q_start;
    } else {
        seq = row / cfg.fixed_q_len;
        q_start = seq * cfg.fixed_q_len;
        q_len_s = cfg.fixed_q_len;
    }

    const int64_t qi = row - q_start;
    const int64_t ctx_len = static_cast<int64_t>(seqused[seq]);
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

    /* Load Q vector into registers (strided across 32 lanes). */
    float q_reg[kMaxPerLane];
    float acc[kMaxPerLane];
    const int64_t q_base = row * cfg.q_row_pitch + qh * cfg.q_head_stride;
    const int n_iters = static_cast<int>((cfg.head_dim + 31) / 32);
    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        q_reg[i] = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_dt, q, q_base + d) : 0.0f;
        acc[i]   = 0.0f;
    }

    const float kd = (cfg.has_kdes && k_descale) ? k_descale[cfg.kdes_per_head ? kvh : 0] : 1.0f;
    const float vd = (cfg.has_vdes && v_descale) ? v_descale[cfg.vdes_per_head ? kvh : 0] : 1.0f;
    const int32_t* bt_row = block_table + seq * cfg.bt_pitch;

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int64_t k_pos = k_lo; k_pos < k_hi; ++k_pos) {
        const int64_t blk_idx = k_pos / cfg.block_size;
        const int64_t blk_off = k_pos % cfg.block_size;
        const int32_t phys_blk = bt_row[blk_idx];
        if (phys_blk < 0) continue;

        const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb
                             + kvh * cfg.kv_sh
                             + blk_off * cfg.kv_so;

        /* Dot(Q, K) across warp */
        float partial = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) {
                const float kv_val = bw_load_kv_elem(kv, cfg.kv_dt, kv_row, cfg.head_dim, 0, d, kd);
                partial += q_reg[i] * kv_val;
            }
        }
        const float score = bw::warp_sum_f32(partial) * cfg.scale;

        /* Online softmax update */
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = expf(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        for (int i = 0; i < n_iters; ++i) {
            const int64_t d = static_cast<int64_t>(i) * 32 + lane;
            if (d < cfg.head_dim) {
                const float vv = bw_load_kv_elem(kv, cfg.kv_dt, kv_row, cfg.head_dim, 1, d, vd);
                acc[i] = acc[i] * alpha + p_val * vv;
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const int64_t o_base = row * cfg.o_row_pitch + qh * cfg.o_head_stride;
    for (int i = 0; i < n_iters; ++i) {
        const int64_t d = static_cast<int64_t>(i) * 32 + lane;
        if (d < cfg.head_dim) {
            bw::st_dt(cfg.o_dt, out, o_base + d, acc[i] * inv_l);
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
    if (!cus && (cfg.rows % cfg.n_seq) != 0) return RAD_E_SHAPE;
    cfg.fixed_q_len = cus ? 0 : (cfg.rows / cfg.n_seq);

    cfg.bt_pitch = (bt->rank >= 2) ? bt->stride[0] : rad_tensor_numel(bt) / cfg.n_seq;
    cfg.q_head_stride = (q->rank >= 3) ? q->stride[q->rank - 2] : cfg.head_dim;
    cfg.q_row_pitch   = (q->rank >= 3) ? q->stride[0] : bw::row_pitch(q, cfg.q_heads * cfg.head_dim);
    cfg.o_head_stride = (out->rank >= 3) ? out->stride[out->rank - 2] : cfg.head_dim;
    cfg.o_row_pitch   = (out->rank >= 3) ? out->stride[0] : bw::row_pitch(out, cfg.q_heads * cfg.head_dim);

    cfg.kv_so = (kv->rank == 4) ? kv->stride[2] : (kv->dtype == RAD_I8 ? (2 * cfg.head_dim + 4) : (2 * cfg.head_dim));
    cfg.kv_sh = (kv->rank == 4) ? kv->stride[1] : cfg.block_size * cfg.kv_so;
    cfg.kv_sb = (kv->rank == 4) ? kv->stride[0] : cfg.kv_heads * cfg.kv_sh;

    cfg.scale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(cfg.head_dim))));
    cfg.q_dt  = q->dtype;
    cfg.kv_dt = kv->dtype;
    cfg.o_dt  = out->dtype;
    cfg.has_kdes = kd ? 1 : 0;
    cfg.has_vdes = vd ? 1 : 0;
    cfg.kdes_per_head = (kd && rad_tensor_numel(kd) >= cfg.kv_heads) ? 1 : 0;
    cfg.vdes_per_head = (vd && rad_tensor_numel(vd) >= cfg.kv_heads) ? 1 : 0;

    const int64_t n_warps = cfg.rows * cfg.q_heads;
    constexpr int kThreads = 256;  /* 8 warps per block */
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + kThreads - 1) / kThreads);
    bw_attn_paged_kernel<<<grid, kThreads, 0, bw::to_cuda_stream(s)>>>(
        q->data, kv->data,
        static_cast<const int32_t*>(bt->data),
        static_cast<const int32_t*>(su->data),
        kd ? static_cast<const float*>(kd->data) : nullptr,
        vd ? static_cast<const float*>(vd->data) : nullptr,
        cus ? static_cast<const int32_t*>(cus->data) : nullptr,
        out->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}
