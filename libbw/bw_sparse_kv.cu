/* bw_sparse_kv.cu -- Compressed-KV, Sparse Indexer, & Engram Kernels for Blackwell sm_120.
 *
 * Implements 8 canonical DeepSeek-V4.1 / sparse-KV ops:
 *   - bw_quant_roundtrip    (block-scaled FP8 E4M3 / FP4 E2M1 quantise-dequantise in place)
 *   - bw_softmax_pool       (channel-wise softmax pooling of `ratio` consecutive rows)
 *   - bw_attn_sparse_sink   (latent attention with sink over paged window + compressed caches)
 *   - bw_index_score        (paged multi-head ReLU index scoring, bf16 or rad_kv_fp8.h formats)
 *   - bw_index_candidates   (level-1 block-max top-k bitmask with newest-block pin)
 *   - bw_index_topk         (level-2 exact top-k passed positions emitted in ascending order)
 *   - bw_entry_store        (paged compressed/index entry store, bf16 or rad_kv_fp8.h block pack)
 *   - bw_token_map          (compressed-vocabulary token id remap table)
 */
#include "bw_common.cuh"
#include "rad_kv_fp8.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr int kSpThreads = 256;
constexpr int kSpAttnThreads = 128;

/* WAR-safe block sum of int32 across kSpThreads (trailing barrier prevents SMEM clobber). */
__device__ __forceinline__ int bw_sp_block_sum_i32(int v) {
    __shared__ int s_w[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int t = (lane < 8) ? s_w[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) s_w[0] = t;
    }
    __syncthreads();
    const int res = s_w[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float bw_sp_warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t bw_sp_f32_to_sortable_u32(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float bw_sp_round_dt(uint32_t dt, float v) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(bw::f32_to_bf16(v));
    if (dt == RAD_F16)  return bw::f16_to_f32(bw::f32_to_f16(v));
    return v;
}

__device__ __forceinline__ int64_t bw_sp_seq_of_row(const void* cu, const bw::TensorView& cuv,
                                                    int64_t n_seq, int64_t row) {
    int64_t lo = 0, hi = n_seq;
    while (hi - lo > 1) {
        const int64_t mid = (lo + hi) >> 1;
        if (bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, mid)) <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* ================================================================== 1. quant_roundtrip */

__device__ __forceinline__ int bw_ceil_log2_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return static_cast<int>((u >> 23) & 0xffu) - 127 + ((u & 0x7fffffu) ? 1 : 0);
}

__device__ __forceinline__ float bw_pow2_bits(int e) {
    return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

__device__ __forceinline__ unsigned bw_e2m1_code(float v) {
    const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    if (isnan(v)) return 0u;
    const unsigned sign = signbit(v) ? 8u : 0u;
    const float a = fabsf(v);
    unsigned best = 0u;
#pragma unroll
    for (unsigned c = 1u; c < 8u; ++c) {
        const float d  = fabsf(kMag[c] - a);
        const float db = fabsf(kMag[best] - a);
        if (d < db || (d == db && (c & 1u) == 0u)) best = c;
    }
    return sign | best;
}

__device__ __forceinline__ float bw_mxfp4_elem_to_f32(uint8_t nib) {
    const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const float v = kMag[nib & 0x7u];
    return (nib & 0x8u) ? -v : v;
}

__device__ __forceinline__ float bw_qr_block_scale(float amax, int fmt, int scl) {
    if (fmt == 0) { /* fp8_e4m3 */
        amax = fmaxf(amax, 1e-4f);
        const float inv = 1.0f / 448.0f;
        return (scl == 0) ? bw_pow2_bits(bw_ceil_log2_bits(amax * inv)) : (amax * inv);
    }
    if (scl == 1) { /* fp4_e2m1 + e4m3 */
        amax = fmaxf(amax, 6.0f * 0x1p-9f);
        return rad_kvf_e4m3(rad_kvf_to_e4m3(amax / 6.0f));
    }
    amax = fmaxf(amax, 6.0f * 0x1p-126f);
    const float inv = 1.0f / 6.0f;
    return (scl == 0) ? bw_pow2_bits(bw_ceil_log2_bits(amax * inv)) : (amax * inv);
}

__device__ __forceinline__ float bw_qr_roundtrip(float v, float sc, int fmt) {
    const float q = v / sc;
    if (isnan(q)) return (fmt == 0) ? q : 0.0f;
    if (fmt == 0) {
        const float c = (q < -448.0f) ? -448.0f : ((q > 448.0f) ? 448.0f : q);
        return rad_kvf_e4m3(rad_kvf_to_e4m3(c)) * sc;
    }
    const float c = (q < -6.0f) ? -6.0f : ((q > 6.0f) ? 6.0f : q);
    return bw_mxfp4_elem_to_f32(static_cast<uint8_t>(bw_e2m1_code(c))) * sc;
}

__global__ void bw_quant_roundtrip_warp_kernel(void* x, bw::TensorView xv,
                                               int64_t M, int64_t n, int64_t blk,
                                               int64_t nblk, int fmt, int scl) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (wid >= M * nblk) return;

    const int64_t m  = wid / nblk;
    const int64_t b  = wid % nblk;
    const int64_t b0 = b * blk;
    const int64_t xb = bw::rowoff(xv, m, n), xs = bw::laststride(xv);

    float reg[8];
    float am = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < blk) {
            const float v = bw::ld_dt(xv.dtype, x, xb + (b0 + i) * xs);
            reg[it] = v;
            am = fmaxf(am, fabsf(v));
        } else {
            reg[it] = 0.0f;
        }
    }
    const float sc = bw_qr_block_scale(bw_sp_warp_max_f32(am), fmt, scl);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < blk) {
            bw::st_dt(xv.dtype, x, xb + (b0 + i) * xs, bw_qr_roundtrip(reg[it], sc, fmt));
        }
    }
}

__global__ void bw_quant_roundtrip_block_kernel(void* x, bw::TensorView xv,
                                                int64_t M, int64_t n, int64_t blk,
                                                int64_t nblk, int fmt, int scl) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    if (bid >= M * nblk) return;
    const int64_t m  = bid / nblk;
    const int64_t b  = bid % nblk;
    const int64_t b0 = b * blk;
    const int64_t xb = bw::rowoff(xv, m, n), xs = bw::laststride(xv);

    float am = 0.0f;
    for (int64_t i = threadIdx.x; i < blk; i += kSpThreads) {
        am = fmaxf(am, fabsf(bw::ld_dt(xv.dtype, x, xb + (b0 + i) * xs)));
    }
    const float sc = bw_qr_block_scale(bw::block_max_f32<kSpThreads>(am), fmt, scl);
    for (int64_t i = threadIdx.x; i < blk; i += kSpThreads) {
        const int64_t o = xb + (b0 + i) * xs;
        bw::st_dt(xv.dtype, x, o, bw_qr_roundtrip(bw::ld_dt(xv.dtype, x, o), sc, fmt));
    }
}

/* ================================================================== 2. softmax_pool */

__global__ void bw_softmax_pool_kernel(const void* st, bw::TensorView stv,
                                       void* out, bw::TensorView ov,
                                       const void* page, bw::TensorView pgv,
                                       int64_t W, int64_t n, int64_t ratio) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= W * n) return;
    const int64_t w = idx / n;
    const int64_t c = idx % n;
    if (page && bw::ld_int(pgv.dtype, page, bw::offlin(pgv, w)) < 0) return;

    const int64_t ss = bw::laststride(stv);
    const int64_t ob = bw::rowoff(ov, w, n), os = bw::laststride(ov);
    float sc[64];
    float mx = -INFINITY;
    for (int64_t i = 0; i < ratio; ++i) {
        const float v = bw::ld_dt(stv.dtype, st, bw::rowoff(stv, w * ratio + i, 2 * n) + (n + c) * ss);
        sc[i] = v;
        if (v > mx) mx = v;
    }
    float den = 0.0f;
    for (int64_t i = 0; i < ratio; ++i) {
        sc[i] = expf(sc[i] - mx);
        den += sc[i];
    }
    float acc = 0.0f;
    for (int64_t i = 0; i < ratio; ++i) {
        const float val = bw::ld_dt(stv.dtype, st, bw::rowoff(stv, w * ratio + i, 2 * n) + c * ss);
        acc += (sc[i] / den) * val;
    }
    bw::st_dt(ov.dtype, out, ob + c * os, acc);
}

/* ================================================================== 3. attn_sparse_sink */

struct AttnSparseSinkCfg {
    int64_t M, S, H, D, win, ratio, topk;
    int64_t bs, wblocks, wbt_cols;
    int64_t cbs, cblocks, cbt_cols, cslots;
    int     comp, lf;
    float   scale;
    int     pad_scale;
    bw::TensorView qv, wcv, wbtv, wuv, ccv, cbtv, selv, posv, cuv, skv, ov;
};
static_assert(sizeof(AttnSparseSinkCfg) == 14 * sizeof(int64_t) + 4 * sizeof(int) + 11 * sizeof(bw::TensorView),
              "AttnSparseSinkCfg must have no implicit padding");

template <int D_ITERS>
__global__ void bw_attn_sparse_sink_kernel(const void* q, const void* wc, const void* wbt,
                                           const void* wused, const void* cc, const void* cbt,
                                           const void* sel, const void* pos, const void* cu,
                                           const void* sink, void* out, AttnSparseSinkCfg cfg) {
    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    if (bh >= cfg.M * cfg.H) return;
    const int64_t m = bh / cfg.H;
    const int64_t h = bh % cfg.H;
    const int tid = threadIdx.x;

    const int64_t s     = bw_sp_seq_of_row(cu, cfg.cuv, cfg.S, m);
    const int64_t cu_hi = bw::ld_int(cfg.cuv.dtype, cu, bw::offlin(cfg.cuv, s + 1));
    const int64_t p     = bw::ld_int(cfg.posv.dtype, pos, bw::offlin(cfg.posv, m));
    const int64_t last  = (cu_hi > 0 && cu_hi <= cfg.M)
                        ? bw::ld_int(cfg.posv.dtype, pos, bw::offlin(cfg.posv, cu_hi - 1)) : p;
    const int64_t first = last + 1 - bw::ld_int(cfg.wuv.dtype, wused, bw::offlin(cfg.wuv, s));

    const int64_t qb = bw::rowoff(cfg.qv, m, cfg.H * cfg.D) + h * cfg.D * bw::laststride(cfg.qv);
    const int64_t qs = bw::laststride(cfg.qv);

    float q_reg[D_ITERS];
    float acc[D_ITERS];
#pragma unroll
    for (int it = 0; it < D_ITERS; ++it) {
        const int64_t d = static_cast<int64_t>(it) * kSpAttnThreads + tid;
        q_reg[it] = (d < cfg.D) ? bw::ld_dt(cfg.qv.dtype, q, qb + d * qs) : 0.0f;
        acc[it]   = 0.0f;
    }

    float m_max = -1e30f;
    float den   = 0.0f;
    int   any_k = 0;

    const int64_t wbt_row = bw::rowoff(cfg.wbtv, s, cfg.wbt_cols);
    const int64_t wbt_cs  = bw::laststride(cfg.wbtv);
    for (int64_t i = 0; i < cfg.win; ++i) {
        const int64_t j = p - cfg.win + 1 + i;
        const int64_t r = j - first;
        if (j < 0 || r < 0 || r / cfg.bs >= cfg.wbt_cols) continue;
        const int64_t blk = bw::ld_int(cfg.wbtv.dtype, wbt, wbt_row + (r / cfg.bs) * wbt_cs);
        if (blk < 0 || blk >= cfg.wblocks) continue;
        const int64_t ko = (blk * cfg.bs + (r % cfg.bs)) * cfg.D;
        any_k = 1;

        float k_reg[D_ITERS];
        float dot = 0.0f;
#pragma unroll
        for (int it = 0; it < D_ITERS; ++it) {
            const int64_t d = static_cast<int64_t>(it) * kSpAttnThreads + tid;
            if (d < cfg.D) {
                const float kv = bw::ld_dt(cfg.wcv.dtype, wc, ko + d);
                k_reg[it] = kv;
                dot = fmaf(q_reg[it], kv, dot);
            } else {
                k_reg[it] = 0.0f;
            }
        }
        const float sc    = bw::block_sum_f32<kSpAttnThreads>(dot) * cfg.scale;
        const float m_new = fmaxf(m_max, sc);
        const float alpha = expf(m_max - m_new);
        const float pk    = expf(sc - m_new);
        den   = den * alpha + pk;
        m_max = m_new;
#pragma unroll
        for (int it = 0; it < D_ITERS; ++it) acc[it] = fmaf(pk, k_reg[it], acc[it] * alpha);
    }

    if (cfg.comp) {
        const int64_t sel_row = bw::rowoff(cfg.selv, m, cfg.topk);
        const int64_t sel_cs  = bw::laststride(cfg.selv);
        const int64_t cbt_row = bw::rowoff(cfg.cbtv, s, cfg.cbt_cols);
        const int64_t cbt_cs  = bw::laststride(cfg.cbtv);
        const int64_t cstep   = cfg.cslots / cfg.ratio;
        for (int64_t t = 0; t < cfg.topk; ++t) {
            const int64_t c = bw::ld_int(cfg.selv.dtype, sel, sel_row + t * sel_cs);
            if (c < 0 || (c * cfg.ratio) / cfg.cbs >= cfg.cbt_cols) continue;
            const int64_t blk = bw::ld_int(cfg.cbtv.dtype, cbt, cbt_row + ((c * cfg.ratio) / cfg.cbs) * cbt_cs);
            if (blk < 0 || blk >= cfg.cblocks) continue;
            const int64_t ko = (blk * cfg.cbs + (c * cfg.ratio) % cfg.cbs) * cstep;
            any_k = 1;

            float k_reg[D_ITERS];
            float dot = 0.0f;
#pragma unroll
            for (int it = 0; it < D_ITERS; ++it) {
                const int64_t d = static_cast<int64_t>(it) * kSpAttnThreads + tid;
                if (d < cfg.D) {
                    const float kv = cfg.lf
                        ? rad_kvf_value(cfg.lf, static_cast<const uint8_t*>(cc) + ko, cfg.D, d)
                        : bw::ld_dt(cfg.ccv.dtype, cc, ko + d);
                    k_reg[it] = kv;
                    dot = fmaf(q_reg[it], kv, dot);
                } else {
                    k_reg[it] = 0.0f;
                }
            }
            const float sc    = bw::block_sum_f32<kSpAttnThreads>(dot) * cfg.scale;
            const float m_new = fmaxf(m_max, sc);
            const float alpha = expf(m_max - m_new);
            const float pk    = expf(sc - m_new);
            den   = den * alpha + pk;
            m_max = m_new;
#pragma unroll
            for (int it = 0; it < D_ITERS; ++it) acc[it] = fmaf(pk, k_reg[it], acc[it] * alpha);
        }
    }

    const float sk      = bw::ld_dt(cfg.skv.dtype, sink, h * bw::laststride(cfg.skv));
    const bool  pre_nan = isnan(sk) || isnan(den) || isnan(m_max);
    const float m_fin   = fmaxf(m_max, sk);
    const float a_fin   = expf(m_max - m_fin);
    den = den * a_fin + expf(sk - m_fin);
    const bool  out_nan = pre_nan || isnan(den);
    const float inv     = (any_k && den > 0.0f) ? (a_fin / den) : 0.0f;

    const int64_t ob = bw::rowoff(cfg.ov, m, cfg.H * cfg.D) + h * cfg.D * bw::laststride(cfg.ov);
    const int64_t os = bw::laststride(cfg.ov);
#pragma unroll
    for (int it = 0; it < D_ITERS; ++it) {
        const int64_t d = static_cast<int64_t>(it) * kSpAttnThreads + tid;
        if (d < cfg.D) {
            bw::st_dt(cfg.ov.dtype, out, ob + d * os, out_nan ? NAN : (any_k ? (acc[it] * inv) : 0.0f));
        }
    }
}

/* ================================================================== 4. index_score */

__global__ void bw_index_score_kernel(const void* q, bw::TensorView qv,
                                      const void* w, bw::TensorView wv,
                                      const void* kc, bw::TensorView kcv,
                                      const void* bt, bw::TensorView btv,
                                      const void* pos, bw::TensorView posv,
                                      const void* cu, bw::TensorView cuv,
                                      void* sc_out, bw::TensorView scv,
                                      int64_t Mq, int64_t M, int64_t C, int64_t S,
                                      int64_t H, int64_t Dm, int64_t ratio, int64_t cbs,
                                      int64_t kblocks, int64_t bt_cols, int64_t kslots,
                                      int64_t row0, int kf, float wscale) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (wid >= M * C) return;

    const int64_t i = wid / C;
    const int64_t j = wid % C;
    const int64_t m = row0 + i;
    const int64_t sc_off = bw::rowoff(scv, i, C) + j * bw::laststride(scv);

    if (m >= Mq) {
        if (lane == 0) bw::st_dt(scv.dtype, sc_out, sc_off, -INFINITY);
        return;
    }

    const int64_t s     = bw_sp_seq_of_row(cu, cuv, S, m);
    const int64_t reach = (bw::ld_int(posv.dtype, pos, bw::offlin(posv, m)) + 1) / ratio;
    const int64_t col   = (j * ratio) / cbs;
    if (j >= reach || col >= bt_cols) {
        if (lane == 0) bw::st_dt(scv.dtype, sc_out, sc_off, -INFINITY);
        return;
    }
    const int64_t blk = bw::ld_int(btv.dtype, bt, bw::rowoff(btv, s, bt_cols) + col * bw::laststride(btv));
    if (blk < 0 || blk >= kblocks) {
        if (lane == 0) bw::st_dt(scv.dtype, sc_out, sc_off, -INFINITY);
        return;
    }

    const int64_t ko = (blk * cbs + (j * ratio) % cbs) * (kslots / ratio);
    const int64_t qb = bw::rowoff(qv, m, H * Dm), qs = bw::laststride(qv);
    const int64_t wb = bw::rowoff(wv, m, H),      ws = bw::laststride(wv);
    const uint32_t dt = qv.dtype;

    float acc = 0.0f;
    for (int64_t h = 0; h < H; ++h) {
        float partial = 0.0f;
        for (int64_t d = lane; d < Dm; d += 32) {
            const float qval = bw::ld_dt(dt, q, qb + (h * Dm + d) * qs);
            const float kval = kf
                ? rad_kvf_value(kf, static_cast<const uint8_t*>(kc) + ko, Dm, d)
                : bw::ld_dt(kcv.dtype, kc, ko + d);
            partial = fmaf(qval, kval, partial);
        }
        float dot = bw::warp_sum_f32(partial);
        if (lane == 0) {
            dot = bw_sp_round_dt(dt, dot);
            const float wh = bw_sp_round_dt(dt, bw::ld_dt(wv.dtype, w, wb + h * ws) * wscale);
            const float rdot = isnan(dot) ? dot : fmaxf(dot, 0.0f);
            acc += bw_sp_round_dt(dt, rdot * wh);
        }
    }
    if (lane == 0) {
        bw::st_dt(scv.dtype, sc_out, sc_off, bw_sp_round_dt(dt, acc));
    }
}

/* ================================================================== 5. index_candidates */

constexpr int kCandSmemMax = 4096;

__global__ void bw_index_candidates_kernel(const void* sc, bw::TensorView scv,
                                           const void* pos, bw::TensorView posv,
                                           void* keep, bw::TensorView kv,
                                           int64_t M, int64_t C, int64_t blk,
                                           int64_t nb, int64_t kb, int64_t ratio, int64_t KW) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    const int64_t scb = bw::rowoff(scv, m, C), scs = bw::laststride(scv);
    const int64_t reach = (bw::ld_int(posv.dtype, pos, bw::offlin(posv, m)) + 1) / ratio;
    const int64_t pin_b = (reach >= 1 && (reach - 1) / blk < nb) ? ((reach - 1) / blk) : -1;

    __shared__ float s_bs[kCandSmemMax];
    const bool use_smem = (nb <= kCandSmemMax);

    auto block_val = [&](int64_t b) -> float {
        if (b == pin_b) return INFINITY;
        const int64_t j0 = b * blk;
        const int64_t j1 = (j0 + blk < C) ? (j0 + blk) : C;
        float mx = -INFINITY;
        for (int64_t j = j0; j < j1; ++j) {
            const float v = bw::ld_dt(scv.dtype, sc, scb + j * scs);
            if (!isnan(v) && v > mx) mx = v;
        }
        return mx;
    };

    int live_local = 0;
    if (use_smem) {
        for (int64_t b = threadIdx.x; b < nb; b += kSpThreads) {
            const float v = block_val(b);
            s_bs[b] = v;
            if (v > -INFINITY) ++live_local;
        }
        __syncthreads();
    } else {
        for (int64_t b = threadIdx.x; b < nb; b += kSpThreads) {
            if (block_val(b) > -INFINITY) ++live_local;
        }
    }
    const int total_live = bw_sp_block_sum_i32(live_local);

    /* Clear output words first. */
    const int64_t kwb = bw::rowoff(kv, m, KW), kws = bw::laststride(kv);
    for (int64_t wd = threadIdx.x; wd < KW; wd += kSpThreads) {
        bw::st_int(kv.dtype, keep, kwb + wd * kws, 0);
    }
    __syncthreads();
    if (total_live == 0) return;

    auto read_b = [&](int64_t b) -> float { return use_smem ? s_bs[b] : block_val(b); };

    if (total_live <= kb) {
        for (int64_t wd = threadIdx.x; wd < KW; wd += kSpThreads) {
            uint32_t bits = 0u;
            const int64_t b0 = wd * 32;
            const int64_t b1 = (b0 + 32 < nb) ? (b0 + 32) : nb;
            for (int64_t b = b0; b < b1; ++b) {
                if (read_b(b) > -INFINITY) bits |= (1u << (b - b0));
            }
            bw::st_int(kv.dtype, keep, kwb + wd * kws, static_cast<int32_t>(bits));
        }
        return;
    }

    uint32_t lo = 0u, hi = 0xffffffffu;
    for (int iter = 0; iter < 32; ++iter) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        int cnt = 0;
        for (int64_t b = threadIdx.x; b < nb; b += kSpThreads) {
            const float v = read_b(b);
            if (v > -INFINITY && bw_sp_f32_to_sortable_u32(v) >= mid) ++cnt;
        }
        const int tot = bw_sp_block_sum_i32(cnt);
        if (tot >= kb) lo = mid;
        else           hi = mid;
    }
    const uint32_t thr = lo;

    int gt_local = 0;
    for (int64_t b = threadIdx.x; b < nb; b += kSpThreads) {
        const float v = read_b(b);
        if (v > -INFINITY && bw_sp_f32_to_sortable_u32(v) > thr) ++gt_local;
    }
    const int gt_tot = bw_sp_block_sum_i32(gt_local);
    const int need_eq = (kb > gt_tot) ? static_cast<int>(kb - gt_tot) : 0;

    if (threadIdx.x == 0) {
        int eq_left = need_eq;
        for (int64_t wd = 0; wd < KW; ++wd) {
            uint32_t bits = 0u;
            const int64_t b0 = wd * 32;
            const int64_t b1 = (b0 + 32 < nb) ? (b0 + 32) : nb;
            for (int64_t b = b0; b < b1; ++b) {
                const float v = read_b(b);
                if (v <= -INFINITY) continue;
                const uint32_t k = bw_sp_f32_to_sortable_u32(v);
                if (k > thr) {
                    bits |= (1u << (b - b0));
                } else if (k == thr && eq_left > 0) {
                    bits |= (1u << (b - b0));
                    --eq_left;
                }
            }
            bw::st_int(kv.dtype, keep, kwb + wd * kws, static_cast<int32_t>(bits));
        }
    }
}

/* ================================================================== 6. index_topk */

__global__ void bw_index_topk_kernel(const void* sc, bw::TensorView scv,
                                     const void* keep, bw::TensorView kv,
                                     const void* pos, bw::TensorView posv,
                                     void* sel, bw::TensorView selv,
                                     int64_t M, int64_t C, int64_t topk,
                                     int64_t ratio, int64_t blk, int64_t KW) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    int64_t reach = (bw::ld_int(posv.dtype, pos, bw::offlin(posv, m)) + 1) / ratio;
    if (reach < 0) reach = 0;
    if (reach > C) reach = C;

    const int64_t scb  = bw::rowoff(scv, m, C), scs = bw::laststride(scv);
    const int64_t kwb  = keep ? bw::rowoff(kv, m, KW) : 0;
    const int64_t kws  = keep ? bw::laststride(kv) : 1;
    const int64_t selb = bw::rowoff(selv, m, topk), sels = bw::laststride(selv);

    auto load_kept = [&](int64_t j) -> float {
        if (keep) {
            const int64_t b = j / blk;
            const uint32_t wd = static_cast<uint32_t>(bw::ld_int(kv.dtype, keep, kwb + (b / 32) * kws));
            if (!((wd >> (b % 32)) & 1u)) return -INFINITY;
        }
        const float v = bw::ld_dt(scv.dtype, sc, scb + j * scs);
        return isnan(v) ? -INFINITY : v;
    };

    int live_local = 0;
    for (int64_t j = threadIdx.x; j < reach; j += kSpThreads) {
        if (load_kept(j) > -INFINITY) ++live_local;
    }
    const int total_live = bw_sp_block_sum_i32(live_local);

    if (total_live == 0) {
        for (int64_t t = threadIdx.x; t < topk; t += kSpThreads) {
            bw::st_int(selv.dtype, sel, selb + t * sels, -1);
        }
        return;
    }

    if (total_live <= topk) {
        if (threadIdx.x == 0) {
            int64_t out = 0;
            for (int64_t j = 0; j < reach && out < topk; ++j) {
                if (load_kept(j) > -INFINITY) {
                    bw::st_int(selv.dtype, sel, selb + (out++) * sels, j);
                }
            }
            while (out < topk) bw::st_int(selv.dtype, sel, selb + (out++) * sels, -1);
        }
        return;
    }

    uint32_t lo = 0u, hi = 0xffffffffu;
    for (int iter = 0; iter < 32; ++iter) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        int cnt = 0;
        for (int64_t j = threadIdx.x; j < reach; j += kSpThreads) {
            const float v = load_kept(j);
            if (v > -INFINITY && bw_sp_f32_to_sortable_u32(v) >= mid) ++cnt;
        }
        const int tot = bw_sp_block_sum_i32(cnt);
        if (tot >= topk) lo = mid;
        else             hi = mid;
    }
    const uint32_t thr = lo;

    int gt_local = 0;
    for (int64_t j = threadIdx.x; j < reach; j += kSpThreads) {
        const float v = load_kept(j);
        if (v > -INFINITY && bw_sp_f32_to_sortable_u32(v) > thr) ++gt_local;
    }
    const int gt_tot = bw_sp_block_sum_i32(gt_local);
    const int need_eq = (topk > gt_tot) ? static_cast<int>(topk - gt_tot) : 0;

    /* Single ascending scan emits exact top-k (ties to lower j) already sorted in ascending j order! */
    if (threadIdx.x == 0) {
        int64_t out = 0;
        int eq_left = need_eq;
        for (int64_t j = 0; j < reach && out < topk; ++j) {
            const float v = load_kept(j);
            if (v <= -INFINITY) continue;
            const uint32_t k = bw_sp_f32_to_sortable_u32(v);
            if (k > thr) {
                bw::st_int(selv.dtype, sel, selb + (out++) * sels, j);
            } else if (k == thr && eq_left > 0) {
                bw::st_int(selv.dtype, sel, selb + (out++) * sels, j);
                --eq_left;
            }
        }
        while (out < topk) bw::st_int(selv.dtype, sel, selb + (out++) * sels, -1);
    }
}

/* ================================================================== 7. entry_store */

__global__ void bw_entry_store_plain_kernel(const void* x, bw::TensorView xv,
                                            const void* page, bw::TensorView pgv,
                                            void* cache, bw::TensorView cv,
                                            int64_t W, int64_t n, int64_t max_blocks) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= W * n) return;
    const int64_t w  = idx / n;
    const int64_t i  = idx % n;
    const int64_t pg = bw::ld_int(pgv.dtype, page, bw::offlin(pgv, w));
    if (pg < 0 || pg >= max_blocks) return;
    const float v = bw::ld_dt(xv.dtype, x, bw::rowoff(xv, w, n) + i * bw::laststride(xv));
    bw::st_dt(cv.dtype, cache, pg * n + i, v);
}

__global__ void bw_entry_store_kvf_kernel(const void* x, bw::TensorView xv,
                                          const void* page, bw::TensorView pgv,
                                          uint8_t* cache, int64_t W, int64_t n,
                                          int64_t ne, int64_t nblk, int64_t max_blocks, int f) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= W * nblk) return;
    const int64_t w  = bid / nblk;
    const int64_t b  = bid % nblk;
    const int64_t pg = bw::ld_int(pgv.dtype, page, bw::offlin(pgv, w));
    if (pg < 0 || pg >= max_blocks) return;

    const int nb = static_cast<int>(rad_kvf_block(f));
    const int64_t xb = bw::rowoff(xv, w, n), xs = bw::laststride(xv);
    float vals[32];
    for (int i = 0; i < nb; ++i) {
        vals[i] = bw::ld_dt(xv.dtype, x, xb + (b * nb + i) * xs);
    }
    uint8_t* dst = cache + pg * ne;
    dst[n + b] = rad_kvf_pack_block(f, vals, dst + b * nb);
    if (b == 0) {
        for (int64_t z = n + nblk; z < ne; ++z) dst[z] = 0u;
    }
}

/* ================================================================== 8. token_map */

__global__ void bw_token_map_kernel(const void* x, bw::TensorView xv,
                                    const void* tab, bw::TensorView tv,
                                    void* y, bw::TensorView yv,
                                    int64_t M, int64_t nv) {
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const int64_t id = bw::ld_int(xv.dtype, x, bw::offlin(xv, m));
    const int64_t v  = (id < 0 || id >= nv) ? -1 : bw::ld_int(tv.dtype, tab, bw::offlin(tv, id));
    bw::st_int(yv.dtype, y, bw::offlin(yv, m), v);
}

}  /* namespace */

extern "C" int bw_rad_quant_roundtrip(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 1) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, 0);
    if (!x) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype)) return RAD_E_DTYPE;

    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t block = rad_args_geti_or(a, "block", 0);
    const char* fs = rad_args_gets_or(a, "format", "");
    const char* ss = rad_args_gets_or(a, "scale", "");
    int fmt = -1, scl = -1;
    if (std::strcmp(fs, "fp8_e4m3") == 0)      fmt = 0;
    else if (std::strcmp(fs, "fp4_e2m1") == 0) fmt = 1;
    else return RAD_E_UNSUPPORTED;
    if (std::strcmp(ss, "ue8m0") == 0)                   scl = 0;
    else if (std::strcmp(ss, "e4m3") == 0 && fmt == 1)   scl = 1;
    else if (std::strcmp(ss, "f32") == 0 && fmt == 0)    scl = 2;
    else return RAD_E_UNSUPPORTED;

    if (n < 1 || block < 1 || (n % block) != 0 || x->rank != 2 || x->shape[0] < 1 || x->shape[1] != n)
        return RAD_E_SHAPE;

    const int64_t M    = x->shape[0];
    const int64_t nblk = n / block;
    bw::drain_stale_error("bw_quant_roundtrip");
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (block <= 256) {
        const unsigned grid = static_cast<unsigned>((M * nblk * 32 + kSpThreads - 1) / kSpThreads);
        bw_quant_roundtrip_warp_kernel<<<grid, kSpThreads, 0, cs>>>(
            x->data, bw::make_view(x), M, n, block, nblk, fmt, scl);
    } else {
        bw_quant_roundtrip_block_kernel<<<static_cast<unsigned>(M * nblk), kSpThreads, 0, cs>>>(
            x->data, bw::make_view(x), M, n, block, nblk, fmt, scl);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_softmax_pool(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* st   = rad_arg_in(a, 0);
    const RadTensor* out  = rad_arg_in(a, 1);
    const RadTensor* page = (a->n_t > 2) ? rad_arg_in(a, 2) : nullptr;
    if (!st || !out) return RAD_E_INVAL;
    if (!bw::is_float_dt(st->dtype) || !bw::is_float_dt(out->dtype)) return RAD_E_DTYPE;
    if (page && !bw::is_int_dt(page->dtype)) return RAD_E_DTYPE;

    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    if (n < 1 || ratio < 1 || ratio > 64 || st->rank != 2 || out->rank != 2 ||
        out->shape[0] < 1 || out->shape[1] != n ||
        st->shape[0] != out->shape[0] * ratio || st->shape[1] != 2 * n ||
        (page && rad_tensor_numel(page) < out->shape[0]))
        return RAD_E_SHAPE;

    const int64_t W = out->shape[0];
    bw::drain_stale_error("bw_softmax_pool");
    const unsigned grid = static_cast<unsigned>((W * n + kSpThreads - 1) / kSpThreads);
    bw_softmax_pool_kernel<<<grid, kSpThreads, 0, bw::to_cuda_stream(s)>>>(
        st->data, bw::make_view(st), out->data, bw::make_view(out),
        page ? page->data : nullptr, bw::make_view(page), W, n, ratio);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_attn_sparse_sink(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 11) return RAD_E_INVAL;
    const RadTensor* q     = rad_arg_in(a, 0);
    const RadTensor* wc    = rad_arg_in(a, 1);
    const RadTensor* wbt   = rad_arg_in(a, 2);
    const RadTensor* wused = rad_arg_in(a, 3);
    const RadTensor* cc    = rad_arg_in(a, 4);
    const RadTensor* cbt   = rad_arg_in(a, 5);
    const RadTensor* sel   = rad_arg_in(a, 6);
    const RadTensor* pos   = rad_arg_in(a, 7);
    const RadTensor* cu    = rad_arg_in(a, 8);
    const RadTensor* sink  = rad_arg_in(a, 9);
    const RadTensor* out   = rad_arg_in(a, 10);
    if (!q || !wc || !wbt || !wused || !pos || !cu || !sink || !out) return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(wc->dtype) || !bw::is_float_dt(out->dtype) ||
        sink->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (!bw::is_int_dt(wbt->dtype) || !bw::is_int_dt(wused->dtype) ||
        !bw::is_int_dt(pos->dtype) || !bw::is_int_dt(cu->dtype))
        return RAD_E_DTYPE;

    const int64_t H     = rad_args_geti_or(a, "heads", 0);
    const int64_t D     = rad_args_geti_or(a, "dim", 0);
    const int64_t win   = rad_args_geti_or(a, "window", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    const int64_t topk  = rad_args_geti_or(a, "topk", 0);
    const float   scale = static_cast<float>(rad_args_getf_or(a, "scale", 0.0));
    const bool    comp  = (ratio > 0);
    const int     lf    = rad_kvf_parse(rad_args_gets_or(a, "latent_format", "bf16"));
    if (lf < 0) return RAD_E_UNSUPPORTED;
    const int64_t cslots = lf ? rad_kvf_bytes(lf, D) : D;
    if (H < 1 || D < 2 || D > 4096 || win < 1 || ratio < 0 || topk < 0 ||
        !std::isfinite(scale) || scale <= 0.0f ||
        (comp && (!cc || !cbt || !sel || topk < 1 || (D % ratio) != 0 || cslots < 1 || (cslots % ratio) != 0)))
        return RAD_E_SHAPE;
    if (q->rank != 2 || q->shape[0] < 1 || q->shape[1] != H * D ||
        out->rank != 2 || out->shape[0] != q->shape[0] || out->shape[1] != H * D ||
        wc->rank != 4 || wc->shape[1] != 1 || wc->shape[3] != D ||
        wbt->rank != 2 || rad_tensor_numel(pos) != q->shape[0] || rad_tensor_numel(sink) != H ||
        rad_tensor_numel(cu) < 2 || rad_tensor_numel(wused) < rad_tensor_numel(cu) - 1)
        return RAD_E_SHAPE;
    const int64_t cbs = comp ? cc->shape[2] : 0;
    if (comp) {
        if (!bw::is_int_dt(cbt->dtype) || !bw::is_int_dt(sel->dtype)) return RAD_E_DTYPE;
        if (lf) {
            if (cc->dtype != RAD_F8E4M3 || !rad_tensor_is_contiguous(cc)) return RAD_E_SHAPE;
        } else if (!bw::is_float_dt(cc->dtype)) {
            return RAD_E_DTYPE;
        }
        if (cc->rank != 4 || cc->shape[1] != 1 || cc->shape[3] * ratio != cslots || (cbs % ratio) != 0 ||
            cbt->rank != 2 || sel->rank != 2 || sel->shape[0] != q->shape[0] ||
            sel->shape[1] != topk || cbt->shape[0] != wbt->shape[0])
            return RAD_E_SHAPE;
    }

    AttnSparseSinkCfg cfg {};
    cfg.M        = q->shape[0];
    cfg.S        = rad_tensor_numel(cu) - 1;
    cfg.H        = H;
    cfg.D        = D;
    cfg.win      = win;
    cfg.ratio    = ratio;
    cfg.topk     = topk;
    cfg.bs       = wc->shape[2];
    cfg.wblocks  = wc->shape[0];
    cfg.wbt_cols = wbt->shape[1];
    cfg.cbs      = cbs;
    cfg.cblocks  = comp ? cc->shape[0] : 0;
    cfg.cbt_cols = comp ? cbt->shape[1] : 0;
    cfg.cslots   = cslots;
    cfg.comp     = comp ? 1 : 0;
    cfg.lf       = lf;
    cfg.scale    = scale;
    cfg.qv       = bw::make_view(q);
    cfg.wcv      = bw::make_view(wc);
    cfg.wbtv     = bw::make_view(wbt);
    cfg.wuv      = bw::make_view(wused);
    cfg.ccv      = bw::make_view(cc);
    cfg.cbtv     = bw::make_view(cbt);
    cfg.selv     = bw::make_view(sel);
    cfg.posv     = bw::make_view(pos);
    cfg.cuv      = bw::make_view(cu);
    cfg.skv      = bw::make_view(sink);
    cfg.ov       = bw::make_view(out);

    bw::drain_stale_error("bw_attn_sparse_sink");
    const unsigned grid = static_cast<unsigned>(cfg.M * cfg.H);
    cudaStream_t cs = bw::to_cuda_stream(s);
    const void* ccd  = comp ? cc->data  : nullptr;
    const void* cbtd = comp ? cbt->data : nullptr;
    const void* seld = comp ? sel->data : nullptr;
    if (D <= 128) {
        bw_attn_sparse_sink_kernel<1><<<grid, kSpAttnThreads, 0, cs>>>(
            q->data, wc->data, wbt->data, wused->data, ccd, cbtd, seld, pos->data, cu->data, sink->data, out->data, cfg);
    } else if (D <= 256) {
        bw_attn_sparse_sink_kernel<2><<<grid, kSpAttnThreads, 0, cs>>>(
            q->data, wc->data, wbt->data, wused->data, ccd, cbtd, seld, pos->data, cu->data, sink->data, out->data, cfg);
    } else if (D <= 512) {
        bw_attn_sparse_sink_kernel<4><<<grid, kSpAttnThreads, 0, cs>>>(
            q->data, wc->data, wbt->data, wused->data, ccd, cbtd, seld, pos->data, cu->data, sink->data, out->data, cfg);
    } else if (D <= 1024) {
        bw_attn_sparse_sink_kernel<8><<<grid, kSpAttnThreads, 0, cs>>>(
            q->data, wc->data, wbt->data, wused->data, ccd, cbtd, seld, pos->data, cu->data, sink->data, out->data, cfg);
    } else if (D <= 2048) {
        bw_attn_sparse_sink_kernel<16><<<grid, kSpAttnThreads, 0, cs>>>(
            q->data, wc->data, wbt->data, wused->data, ccd, cbtd, seld, pos->data, cu->data, sink->data, out->data, cfg);
    } else {
        bw_attn_sparse_sink_kernel<32><<<grid, kSpAttnThreads, 0, cs>>>(
            q->data, wc->data, wbt->data, wused->data, ccd, cbtd, seld, pos->data, cu->data, sink->data, out->data, cfg);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_index_score(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* q   = rad_arg_in(a, 0);
    const RadTensor* w   = rad_arg_in(a, 1);
    const RadTensor* kc  = rad_arg_in(a, 2);
    const RadTensor* bt  = rad_arg_in(a, 3);
    const RadTensor* pos = rad_arg_in(a, 4);
    const RadTensor* cu  = rad_arg_in(a, 5);
    const RadTensor* sc  = rad_arg_in(a, 6);
    if (!q || !w || !kc || !bt || !pos || !cu || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(w->dtype) || sc->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (!bw::is_int_dt(bt->dtype) || !bw::is_int_dt(pos->dtype) || !bw::is_int_dt(cu->dtype))
        return RAD_E_DTYPE;

    const int64_t H      = rad_args_geti_or(a, "heads", 0);
    const int64_t Dm     = rad_args_geti_or(a, "dim", 0);
    const int64_t ratio  = rad_args_geti_or(a, "ratio", 0);
    const int64_t part   = rad_args_geti_or(a, "row_part", -1);
    const float   wscale = static_cast<float>(rad_args_getf_or(a, "wscale", 0.0));
    const int     kf     = rad_kvf_parse(rad_args_gets_or(a, "key_format", "bf16"));
    if (kf < 0) return RAD_E_UNSUPPORTED;
    const int64_t kslots = kf ? rad_kvf_bytes(kf, Dm) : Dm;
    if (H < 1 || Dm < 1 || ratio < 1 || (Dm % ratio) != 0 || kslots < 1 || (kslots % ratio) != 0 ||
        !std::isfinite(wscale) || q->rank != 2 || q->shape[0] < 1 || q->shape[1] != H * Dm ||
        w->rank != 2 || w->shape[0] != q->shape[0] || w->shape[1] != H ||
        kc->rank != 4 || kc->shape[1] != 1 || kc->shape[3] * ratio != kslots || (kc->shape[2] % ratio) != 0 ||
        bt->rank != 2 || rad_tensor_numel(pos) != q->shape[0] || rad_tensor_numel(cu) < 2 ||
        sc->rank != 2 || sc->shape[0] < 1 || (part < 0 && sc->shape[0] != q->shape[0]) || sc->shape[1] < 1)
        return RAD_E_SHAPE;
    if (kf) {
        if (kc->dtype != RAD_F8E4M3 || !rad_tensor_is_contiguous(kc)) return RAD_E_SHAPE;
    } else if (!bw::is_float_dt(kc->dtype)) {
        return RAD_E_DTYPE;
    }

    const int64_t Mq   = q->shape[0];
    const int64_t M    = sc->shape[0];
    const int64_t C    = sc->shape[1];
    const int64_t S    = rad_tensor_numel(cu) - 1;
    const int64_t cbs  = kc->shape[2];
    const int64_t row0 = (part > 0) ? (part * M) : 0;

    bw::drain_stale_error("bw_index_score");
    const unsigned grid = static_cast<unsigned>((M * C * 32 + kSpThreads - 1) / kSpThreads);
    bw_index_score_kernel<<<grid, kSpThreads, 0, bw::to_cuda_stream(s)>>>(
        q->data, bw::make_view(q), w->data, bw::make_view(w),
        kc->data, bw::make_view(kc), bt->data, bw::make_view(bt),
        pos->data, bw::make_view(pos), cu->data, bw::make_view(cu),
        sc->data, bw::make_view(sc),
        Mq, M, C, S, H, Dm, ratio, cbs, kc->shape[0], bt->shape[1], kslots, row0, kf, wscale);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_index_candidates(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* sc   = rad_arg_in(a, 0);
    const RadTensor* pos  = rad_arg_in(a, 1);
    const RadTensor* keep = rad_arg_in(a, 2);
    if (!sc || !pos || !keep) return RAD_E_INVAL;
    if (sc->dtype != RAD_F32 || keep->dtype != RAD_I32 || !bw::is_int_dt(pos->dtype)) return RAD_E_DTYPE;

    const int64_t blk   = rad_args_geti_or(a, "block", 0);
    const int64_t kb    = rad_args_geti_or(a, "topk_blocks", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    if (blk < 1 || kb < 1 || ratio < 1 || sc->rank != 2 || sc->shape[0] < 1 || sc->shape[1] < 1 ||
        rad_tensor_numel(pos) != sc->shape[0] || keep->rank != 2 || keep->shape[0] != sc->shape[0])
        return RAD_E_SHAPE;
    const int64_t M  = sc->shape[0];
    const int64_t C  = sc->shape[1];
    const int64_t nb = (C + blk - 1) / blk;
    const int64_t KW = (nb + 31) / 32;
    if (keep->shape[1] != KW) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_index_candidates");
    bw_index_candidates_kernel<<<static_cast<unsigned>(M), kSpThreads, 0, bw::to_cuda_stream(s)>>>(
        sc->data, bw::make_view(sc), pos->data, bw::make_view(pos),
        keep->data, bw::make_view(keep), M, C, blk, nb, kb, ratio, KW);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_index_topk(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* sc   = rad_arg_in(a, 0);
    const RadTensor* keep = rad_arg_in(a, 1);
    const RadTensor* pos  = rad_arg_in(a, 2);
    const RadTensor* sel  = rad_arg_in(a, 3);
    if (!sc || !pos || !sel) return RAD_E_INVAL;
    if (sc->dtype != RAD_F32 || !bw::is_int_dt(pos->dtype) || !bw::is_int_dt(sel->dtype))
        return RAD_E_DTYPE;
    if (keep && keep->dtype != RAD_I32) return RAD_E_DTYPE;

    const int64_t topk  = rad_args_geti_or(a, "topk", 0);
    const int64_t ratio = rad_args_geti_or(a, "ratio", 0);
    const int64_t blk   = rad_args_geti_or(a, "block", 0);
    if (topk < 1 || ratio < 1 || sc->rank != 2 || sc->shape[0] < 1 || sc->shape[1] < 1 ||
        rad_tensor_numel(pos) != sc->shape[0] || sel->rank != 2 ||
        sel->shape[0] != sc->shape[0] || sel->shape[1] != topk)
        return RAD_E_SHAPE;
    const int64_t M  = sc->shape[0];
    const int64_t C  = sc->shape[1];
    const int64_t KW = keep ? (((C + blk - 1) / blk + 31) / 32) : 0;
    if (keep && (blk < 1 || keep->rank != 2 || keep->shape[0] != M || keep->shape[1] != KW))
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_index_topk");
    bw_index_topk_kernel<<<static_cast<unsigned>(M), kSpThreads, 0, bw::to_cuda_stream(s)>>>(
        sc->data, bw::make_view(sc), keep ? keep->data : nullptr, bw::make_view(keep),
        pos->data, bw::make_view(pos), sel->data, bw::make_view(sel),
        M, C, topk, ratio, blk, KW);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_entry_store(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* x     = rad_arg_in(a, 0);
    const RadTensor* page  = rad_arg_in(a, 1);
    const RadTensor* cache = rad_arg_in(a, 2);
    if (!x || !page || !cache) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_int_dt(page->dtype)) return RAD_E_DTYPE;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t bs = rad_args_geti_or(a, "block_size", 0);
    const int     f  = rad_kvf_parse(rad_args_gets_or(a, "format", "bf16"));
    if (f < 0) return RAD_E_UNSUPPORTED;
    const int64_t ne = f ? rad_kvf_bytes(f, n) : n;
    if (n < 1 || ne < 1 || bs < 1 || x->rank != 2 || x->shape[0] < 1 || x->shape[1] != n ||
        rad_tensor_numel(page) < x->shape[0] || cache->rank != 4 || cache->shape[2] != bs ||
        cache->shape[1] * cache->shape[2] * cache->shape[3] != ne)
        return RAD_E_SHAPE;
    if (f) {
        if (cache->dtype != RAD_F8E4M3 || !rad_tensor_is_contiguous(cache)) return RAD_E_SHAPE;
    } else if (!bw::is_float_dt(cache->dtype)) {
        return RAD_E_DTYPE;
    }

    const int64_t W = x->shape[0];
    bw::drain_stale_error("bw_entry_store");
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (f) {
        const int64_t nb   = rad_kvf_block(f);
        const int64_t nblk = n / nb;
        const unsigned grid = static_cast<unsigned>((W * nblk + kSpThreads - 1) / kSpThreads);
        bw_entry_store_kvf_kernel<<<grid, kSpThreads, 0, cs>>>(
            x->data, bw::make_view(x), page->data, bw::make_view(page),
            static_cast<uint8_t*>(cache->data), W, n, ne, nblk, cache->shape[0], f);
    } else {
        const unsigned grid = static_cast<unsigned>((W * n + kSpThreads - 1) / kSpThreads);
        bw_entry_store_plain_kernel<<<grid, kSpThreads, 0, cs>>>(
            x->data, bw::make_view(x), page->data, bw::make_view(page),
            cache->data, bw::make_view(cache), W, n, cache->shape[0]);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_token_map(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* tab = rad_arg_in(a, 1);
    const RadTensor* y   = rad_arg_in(a, 2);
    if (!x || !tab || !y) return RAD_E_INVAL;
    if (!bw::is_int_dt(x->dtype) || !bw::is_int_dt(tab->dtype) || !bw::is_int_dt(y->dtype))
        return RAD_E_DTYPE;

    const int64_t nv = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t M  = rad_tensor_numel(x);
    if (nv < 1 || rad_tensor_numel(tab) != nv || M < 1 || rad_tensor_numel(y) != M)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_token_map");
    const unsigned grid = static_cast<unsigned>((M + kSpThreads - 1) / kSpThreads);
    bw_token_map_kernel<<<grid, kSpThreads, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), tab->data, bw::make_view(tab),
        y->data, bw::make_view(y), M, nv);
    return bw::check_cuda(cudaGetLastError());
}
