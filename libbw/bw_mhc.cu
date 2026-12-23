/* bw_mhc.cu -- Hyper-Connections (hc=4: hc_enter, hc_read, hc_write) and Manifold-Constrained
 * Hyper-Connections (mhc_pre, mhc_pre_partial, mhc_pre_finish, mhc_post, mhc_contract, mhc_mix,
 * mhc_collapse, mhc_head, stream_gate_add) for Blackwell sm_120.
 *
 * Parity verified against libref/ref_hc.cpp, libref/ref_mhc.cpp, and libref/ref_sparse_kv.cpp:
 *   - All intermediate roundings match libref verbatim (N rounded to h->dtype, d rounded to
 *     down->dtype, gate rounded to up->dtype, optional q/rq quantize stored x).
 *   - Zero host synchronizations, uniform __syncthreads(), explicit fmaf() under --fmad=false.
 */
#include "bw_common.cuh"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace {

__device__ __forceinline__ float bw_mhc_sigmoid(float x) {
    /* FP64 exp avoids CUDA expf's 2-ULP drift on scalar gate activations (lane-0 / thread-0 only). */
    return static_cast<float>(1.0 / (1.0 + exp(-static_cast<double>(x))));
}

__device__ __forceinline__ float bw_mhc_silu(float x) {
    return x * bw_mhc_sigmoid(x);
}

/* ================================================================== 1. hc_enter & hc_write */

__global__ void bw_hc_enter_kernel(const void* x, bw::TensorView xv,
                                   void* h, bw::TensorView hv,
                                   int64_t rows, int64_t n, int64_t hc) {
    const int64_t total = rows * hc * n;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t i = idx % n;
    const int64_t t = idx / n;
    const int64_t c = t % hc;
    const int64_t r = t / hc;
    const float v = bw::ld_dt(xv.dtype, x, bw::rowoff(xv, r, n) + i * bw::laststride(xv));
    bw::st_dt(hv.dtype, h, bw::rowoff(hv, r, hc * n) + (c * n + i) * bw::laststride(hv), v);
}

__global__ void bw_hc_write_kernel(const void* y, bw::TensorView yv,
                                   const void* inj, bw::TensorView iv,
                                   void* h, bw::TensorView hv,
                                   int64_t rows, int64_t n, int64_t hc) {
    const int64_t total = rows * hc * n;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t i = idx % n;
    const int64_t t = idx / n;
    const int64_t c = t % hc;
    const int64_t r = t / hc;
    const float gain = bw::ld_dt(iv.dtype, inj, bw::rowoff(iv, r, hc) + c * bw::laststride(iv));
    const float yval = bw::ld_dt(yv.dtype, y, bw::rowoff(yv, r, n) + i * bw::laststride(yv));
    const int64_t hoff = bw::rowoff(hv, r, hc * n) + (c * n + i) * bw::laststride(hv);
    const float hval = bw::ld_dt(hv.dtype, h, hoff);
    bw::st_dt(hv.dtype, h, hoff, fmaf(gain, yval, hval));
}

__global__ void bw_hc_write_bf16_u4_kernel(const uint16_t* __restrict__ y,
                                           const void* __restrict__ inj, bw::TensorView iv,
                                           uint16_t* __restrict__ h,
                                           int64_t rows, int64_t n, int64_t hc) {
    const int64_t n8 = n >> 3;
    const int64_t total8 = rows * hc * n8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total8) return;
    const int64_t i8 = idx % n8;
    const int64_t t  = idx / n8;
    const int64_t c  = t % hc;
    const int64_t r  = t / hc;

    const float gain = bw::ld_dt(iv.dtype, inj, bw::rowoff(iv, r, hc) + c * bw::laststride(iv));
    const uint4 yv = reinterpret_cast<const uint4*>(y + r * n)[i8];
    uint4* hp      = reinterpret_cast<uint4*>(h + (r * hc + c) * n);
    const uint4 hv = hp[i8];

    auto fma2 = [&](uint32_t hu, uint32_t yu) -> uint32_t {
        const float h0 = bw::bf16_to_f32(static_cast<uint16_t>(hu & 0xFFFFu));
        const float h1 = bw::bf16_to_f32(static_cast<uint16_t>(hu >> 16));
        const float y0 = bw::bf16_to_f32(static_cast<uint16_t>(yu & 0xFFFFu));
        const float y1 = bw::bf16_to_f32(static_cast<uint16_t>(yu >> 16));
        return static_cast<uint32_t>(bw::f32_to_bf16(fmaf(gain, y0, h0))) |
               (static_cast<uint32_t>(bw::f32_to_bf16(fmaf(gain, y1, h1))) << 16);
    };
    hp[i8] = make_uint4(fma2(hv.x, yv.x), fma2(hv.y, yv.y), fma2(hv.z, yv.z), fma2(hv.w, yv.w));
}

/* ================================================================== 2. hc_read */

/* In-SMEM UNNORMALIZED FWHT over a power-of-two group <= 256 (matching libref/ref_common.h:596). */
__device__ void bw_mhc_fwht_smem(float* buf, int g) {
    for (int len = 1; len < g; len <<= 1) {
        const int step = len << 1;
        for (int idx = threadIdx.x; idx < (g >> 1); idx += blockDim.x) {
            const int blk = idx / len;
            const int off = idx % len;
            const int a = blk * step + off;
            const int b = a + len;
            const float va = buf[a];
            const float vb = buf[b];
            buf[a] = va + vb;
            buf[b] = va - vb;
        }
        __syncthreads();
    }
}

template <int kThreads>
__device__ __forceinline__ float bw_q8_quant_store(const float* src_buf, int len,
                                                   float qmax, void* q_ptr, uint32_t q_dt,
                                                   int64_t qb, int64_t qs, int64_t k0,
                                                   float* s_red) {
    float am = 0.0f;
    for (int i = threadIdx.x; i < len; i += kThreads) {
        const float v = fabsf(src_buf[i]);
        if (v > am) am = v;
    }
    const float mx = bw::block_max_f32<kThreads>(am);
    if (threadIdx.x == 0) {
        const float sc = (mx > 0.0f) ? (mx * (1.0f / qmax)) : 1.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        s_red[0] = sc;
        s_red[1] = inv;
    }
    __syncthreads();
    const float sc  = s_red[0];
    const float inv = s_red[1];
    for (int i = threadIdx.x; i < len; i += kThreads) {
        const float v = src_buf[i];
        float c = v * inv;
        if (c > qmax)  c = qmax;
        if (c < -qmax) c = -qmax;
        if (q_dt == RAD_I8) {
            const float qv = isnan(c) ? 0.0f : rintf(c);
            static_cast<int8_t*>(q_ptr)[qb + (k0 + i) * qs] = static_cast<int8_t>(qv);
        } else {
            bw::st_dt(q_dt, q_ptr, qb + (k0 + i) * qs, c);
        }
    }
    __syncthreads();
    return sc;
}

/* 1 CTA (256 threads) per row r: supports arbitrary n, hc <= 16, lowrank <= 512, optional inj,
 * optional q/s (fp8_e4m3 or i8), and optional rotated rq/rs (group <= 256 power of 2).
 * Caches normalized N[0..hc*n-1] in dynamic SMEM (exact h->dtype representation) when it fits
 * within 32 KB so `down`, `injw`, and `up` never re-read global `h` and `w` `lowrank` times! */
template <int kThreads>
__global__ void bw_hc_read_kernel(const void* h, bw::TensorView hv,
                                  const void* w, bw::TensorView wv,
                                  const void* down, bw::TensorView dv,
                                  const void* up, bw::TensorView uv,
                                  const void* injw, bw::TensorView iwv,
                                  void* x, bw::TensorView xv,
                                  void* inj, bw::TensorView iv,
                                  void* q, bw::TensorView qv,
                                  void* sc_out, bw::TensorView sv,
                                  void* rq, bw::TensorView rqv,
                                  void* rsc_out, bw::TensorView rsv,
                                  int64_t rows, int64_t n, int64_t hc, int64_t lr,
                                  float eps, float wadd, int64_t g, int64_t rg,
                                  int cache_n_smem) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t hn = hc * n;
    const int64_t hb = bw::rowoff(hv, r, hn), hs = bw::laststride(hv);
    const int64_t xb = bw::rowoff(xv, r, n),  xs = bw::laststride(xv);
    const int64_t ws = bw::laststride(wv);
    const float inv_hc = 1.0f / static_cast<float>(hc);

    extern __shared__ __align__(16) uint8_t s_dyn[];
    __shared__ float s_sc[16];
    __shared__ float s_d[512];
    __shared__ float s_buf[256];
    __shared__ float s_qred[2];

    /* 1. Per-stream RMS inverse scale s_sc[0..hc-1]. */
    for (int64_t c = 0; c < hc; ++c) {
        double ss = 0.0;
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const double v = static_cast<double>(bw::ld_dt(hv.dtype, h, hb + (c * n + i) * hs));
            ss += v * v;
        }
        ss = bw::block_sum_f64<kThreads>(ss);
        if (threadIdx.x == 0)
            s_sc[c] = 1.0f / sqrtf(static_cast<float>(ss / static_cast<double>(n)) + eps);
        __syncthreads();
    }

    if (cache_n_smem) {
        for (int64_t idx = threadIdx.x; idx < hn; idx += kThreads) {
            const int64_t c = idx / n;
            const float hv_v = bw::ld_dt(hv.dtype, h, hb + idx * hs);
            const float wv_v = bw::ld_dt(wv.dtype, w, idx * ws) + wadd;
            bw::st_dt(hv.dtype, s_dyn, idx, hv_v * s_sc[c] * wv_v);
        }
        __syncthreads();
    }

    auto norm_at = [&](int64_t idx) -> float {
        if (cache_n_smem) return bw::ld_dt(hv.dtype, s_dyn, idx);
        const int64_t c = idx / n;
        const float hv_v = bw::ld_dt(hv.dtype, h, hb + idx * hs);
        const float wv_v = bw::ld_dt(wv.dtype, w, idx * ws) + wadd;
        return bw::round_dt(hv.dtype, hv_v * s_sc[c] * wv_v);
    };

    /* 2. Low-rank down projection: d[j] = round(ddt, silu(dot(N, down[j]) / hc)). */
    const int64_t ds = bw::laststride(dv);
    for (int64_t j = 0; j < lr; ++j) {
        const int64_t db = bw::rowoff(dv, j, hn);
        double acc = 0.0;
        for (int64_t i = threadIdx.x; i < hn; i += kThreads) {
            acc += static_cast<double>(norm_at(i)) *
                   static_cast<double>(bw::ld_dt(dv.dtype, down, db + i * ds));
        }
        const float tot = static_cast<float>(bw::block_sum_f64<kThreads>(acc));
        if (threadIdx.x == 0) {
            s_d[j] = bw::round_dt(dv.dtype, bw_mhc_silu(tot * inv_hc));
        }
        __syncthreads();
    }

    /* 3. Optional per-stream write gates: inj[r, c] = 2 * sigmoid(dot(N, injw[c]) / hc). */
    if (injw && inj) {
        const int64_t ib  = bw::rowoff(iv, r, hc), is = bw::laststride(iv);
        const int64_t iws = bw::laststride(iwv);
        for (int64_t c = 0; c < hc; ++c) {
            const int64_t iwb = bw::rowoff(iwv, c, hn);
            double acc = 0.0;
            for (int64_t i = threadIdx.x; i < hn; i += kThreads) {
                acc += static_cast<double>(norm_at(i)) *
                       static_cast<double>(bw::ld_dt(iwv.dtype, injw, iwb + i * iws));
            }
            const float tot = static_cast<float>(bw::block_sum_f64<kThreads>(acc));
            if (threadIdx.x == 0) {
                bw::st_dt(iv.dtype, inj, ib + c * is, 2.0f * bw_mhc_sigmoid(tot * inv_hc));
            }
            __syncthreads();
        }
    }

    /* 4. Up projection + gated mix over streams -> store x[r, 0..n-1]. */
    const int64_t us = bw::laststride(uv);
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        float acc = 0.0f;
        for (int64_t c = 0; c < hc; ++c) {
            const int64_t row = c * n + i;
            const int64_t ub  = bw::rowoff(uv, row, lr);
            double gv = 0.0;
            for (int64_t j = 0; j < lr; ++j) {
                gv += static_cast<double>(s_d[j]) *
                      static_cast<double>(bw::ld_dt(uv.dtype, up, ub + j * us));
            }
            const float g_r = bw::round_dt(uv.dtype, bw_mhc_sigmoid(static_cast<float>(gv)));
            acc = acc + g_r * norm_at(row);
        }
        bw::st_dt(xv.dtype, x, xb + i * xs, acc * inv_hc);
    }
    __syncthreads();

    /* 5. Optional unrotated quantised x -> (q, s), reading stored x. */
    if (q && sc_out && g > 0) {
        const int64_t ngrp = (n + g - 1) / g;
        const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
        const int64_t sb = bw::rowoff(sv, r, ngrp), ss = bw::laststride(sv);
        const float qmax = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t k0  = gi * g;
            const int64_t len = (k0 + g < n) ? g : (n - k0);
            if (len <= 256) {
                for (int i = threadIdx.x; i < static_cast<int>(len); i += kThreads)
                    s_buf[i] = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs);
                __syncthreads();
                const float sc = bw_q8_quant_store<kThreads>(s_buf, static_cast<int>(len), qmax,
                                                             q, qv.dtype, qb, qs, k0, s_qred);
                if (threadIdx.x == 0) bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
                __syncthreads();
            } else {
                float am = 0.0f;
                for (int64_t i = threadIdx.x; i < len; i += kThreads) {
                    const float v = fabsf(bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs));
                    if (v > am) am = v;
                }
                const float mx  = bw::block_max_f32<kThreads>(am);
                const float sc  = (mx > 0.0f) ? (mx * (1.0f / qmax)) : 1.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                if (!isfinite(inv)) inv = 0.0f;
                for (int64_t i = threadIdx.x; i < len; i += kThreads) {
                    const float v = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs);
                    float c = v * inv;
                    if (c > qmax)  c = qmax;
                    if (c < -qmax) c = -qmax;
                    if (qv.dtype == RAD_I8) {
                        const float qv_f = isnan(c) ? 0.0f : rintf(c);
                        static_cast<int8_t*>(q)[qb + (k0 + i) * qs] = static_cast<int8_t>(qv_f);
                    } else {
                        bw::st_dt(qv.dtype, q, qb + (k0 + i) * qs, c);
                    }
                }
                if (threadIdx.x == 0) bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
                __syncthreads();
            }
        }
    }

    /* 6. Optional Hadamard-rotated quantised x -> (rq, rs). */
    if (rq && rsc_out && rg > 0 && rg <= 256) {
        const int64_t rgrp = n / rg;
        const int64_t rqb = bw::rowoff(rqv, r, n), rqs = bw::laststride(rqv);
        const int64_t rsb = bw::rowoff(rsv, r, rgrp), rss = bw::laststride(rsv);
        const float qmax = (rqv.dtype == RAD_I8) ? 127.0f : 448.0f;
        for (int64_t gi = 0; gi < rgrp; ++gi) {
            const int64_t k0 = gi * rg;
            for (int i = threadIdx.x; i < static_cast<int>(rg); i += kThreads)
                s_buf[i] = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs);
            __syncthreads();
            bw_mhc_fwht_smem(s_buf, static_cast<int>(rg));
            const float sc = bw_q8_quant_store<kThreads>(s_buf, static_cast<int>(rg), qmax,
                                                         rq, rqv.dtype, rqb, rqs, k0, s_qred);
            if (threadIdx.x == 0) bw::st_dt(rsv.dtype, rsc_out, rsb + gi * rss, sc);
            __syncthreads();
        }
    }
}

/* ================================================================== 2b. Fast multi-CTA coalesced BF16 hc_read
 *
 * Eliminates the 1-CTA-at-M=1 bottleneck and 512B-strided uncoalesced `up` loads for Qwen4-35B-A3B
 * (`hc=4, n=2048, hn=8192, lr=256`):
 *   - Kernel 1 (norm): grid (hc, rows), 256 threads, coalesced uint4 BF16 -> N_buf[rows, hn]
 *   - Kernel 2 (down+inj): grid (lr + hc, rows), 128 threads/output, coalesced uint4 -> d_buf[rows, lr] + inj
 *   - Kernel 3 (up+mix): grid ((n+3)/4, rows), 4 warps/CTA (1 warp/element), 100% coalesced uint4 along lr -> x
 *   - Kernel 4 (optional quant/rot): grid (max(ngrp_q, ngrp_rq), rows), 256 threads/group -> (q,s,rq,rs)
 * 100% CUDA Graph safe via `RadArgs::scratch` (0 dynamic allocations).
 */
constexpr int64_t kHcReadMaxScratchBytes = 16LL * 1024 * 1024;  /* 16 MiB cap */

static inline int64_t hc_read_align256(int64_t b) {
    return (b + 255) & ~static_cast<int64_t>(255);
}

__device__ __forceinline__ double bw_dot8_bf16_u4_f64(uint4 a, uint4 b, double acc) {
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.x & 0xFFFFu))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.x & 0xFFFFu)));
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.x >> 16))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.x >> 16)));
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.y & 0xFFFFu))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.y & 0xFFFFu)));
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.y >> 16))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.y >> 16)));
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.z & 0xFFFFu))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.z & 0xFFFFu)));
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.z >> 16))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.z >> 16)));
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.w & 0xFFFFu))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.w & 0xFFFFu)));
    acc += static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(a.w >> 16))) *
           static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(b.w >> 16)));
    return acc;
}

__device__ __forceinline__ float bw_dot8_bf16_u4(uint4 a, uint4 b, float acc) {
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.x & 0xFFFFu)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.x & 0xFFFFu)), acc);
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.x >> 16)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.x >> 16)), acc);
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.y & 0xFFFFu)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.y & 0xFFFFu)), acc);
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.y >> 16)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.y >> 16)), acc);
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.z & 0xFFFFu)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.z & 0xFFFFu)), acc);
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.z >> 16)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.z >> 16)), acc);
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.w & 0xFFFFu)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.w & 0xFFFFu)), acc);
    acc = fmaf(bw::bf16_to_f32(static_cast<uint16_t>(a.w >> 16)),
               bw::bf16_to_f32(static_cast<uint16_t>(b.w >> 16)), acc);
    return acc;
}

__global__ void bw_hc_read_norm_bf16_kernel(const uint16_t* __restrict__ h,
                                            const void* __restrict__ w, uint32_t w_dt,
                                            uint16_t* __restrict__ n_buf,
                                            int64_t rows, int64_t n, int64_t hc,
                                            float eps, float wadd) {
    const int64_t c = static_cast<int64_t>(blockIdx.x);
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    if (c >= hc || r >= rows) return;

    const int64_t hn   = hc * n;
    const int64_t n8   = n >> 3;
    const uint4*  hp   = reinterpret_cast<const uint4*>(h + r * hn + c * n);
    uint4*        np   = reinterpret_cast<uint4*>(n_buf + r * hn + c * n);

    double ss = 0.0;
    for (int64_t i8 = threadIdx.x; i8 < n8; i8 += 256) {
        const uint4 v = hp[i8];
        const double f0 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)));
        const double f1 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.x >> 16)));
        const double f2 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)));
        const double f3 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.y >> 16)));
        const double f4 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu)));
        const double f5 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.z >> 16)));
        const double f6 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu)));
        const double f7 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(v.w >> 16)));
        ss += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3 + f4 * f4 + f5 * f5 + f6 * f6 + f7 * f7;
    }
    ss = bw::block_sum_f64<256>(ss);
    /* Exact IEEE 1/sqrtf (under --prec-div=true --prec-sqrt=true) matches libref/ref_hc.cpp:150
     * to 0 ULP, avoiding 1-ULP rsqrtf tie-flips across 8*8192 N_buf elements. */
    const float sc = 1.0f / sqrtf(static_cast<float>(ss / static_cast<double>(n)) + eps);

    if (w_dt == RAD_BF16) {
        const uint4* wp = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w) + c * n);
        auto norm2 = [&](uint32_t hu, uint32_t wu) -> uint32_t {
            const float h0 = bw::bf16_to_f32(static_cast<uint16_t>(hu & 0xFFFFu));
            const float h1 = bw::bf16_to_f32(static_cast<uint16_t>(hu >> 16));
            const float w0 = bw::bf16_to_f32(static_cast<uint16_t>(wu & 0xFFFFu)) + wadd;
            const float w1 = bw::bf16_to_f32(static_cast<uint16_t>(wu >> 16)) + wadd;
            return static_cast<uint32_t>(bw::f32_to_bf16(h0 * sc * w0)) |
                   (static_cast<uint32_t>(bw::f32_to_bf16(h1 * sc * w1)) << 16);
        };
        for (int64_t i8 = threadIdx.x; i8 < n8; i8 += 256) {
            const uint4 hv = hp[i8];
            const uint4 wv = wp[i8];
            np[i8] = make_uint4(norm2(hv.x, wv.x), norm2(hv.y, wv.y),
                                norm2(hv.z, wv.z), norm2(hv.w, wv.w));
        }
    } else {
        const float4* wp = reinterpret_cast<const float4*>(static_cast<const float*>(w) + c * n);
        auto norm2f = [&](uint32_t hu, float w0, float w1) -> uint32_t {
            const float h0 = bw::bf16_to_f32(static_cast<uint16_t>(hu & 0xFFFFu));
            const float h1 = bw::bf16_to_f32(static_cast<uint16_t>(hu >> 16));
            return static_cast<uint32_t>(bw::f32_to_bf16(h0 * sc * (w0 + wadd))) |
                   (static_cast<uint32_t>(bw::f32_to_bf16(h1 * sc * (w1 + wadd))) << 16);
        };
        for (int64_t i8 = threadIdx.x; i8 < n8; i8 += 256) {
            const uint4  hv  = hp[i8];
            const float4 wf0 = wp[i8 * 2 + 0];
            const float4 wf1 = wp[i8 * 2 + 1];
            np[i8] = make_uint4(norm2f(hv.x, wf0.x, wf0.y), norm2f(hv.y, wf0.z, wf0.w),
                                norm2f(hv.z, wf1.x, wf1.y), norm2f(hv.w, wf1.z, wf1.w));
        }
    }
}

/* Multi-row weight-reusing down+inj kernel: reads down[j] ONCE across up to BM rows! */
template <int BM>
__global__ __launch_bounds__(128, (BM >= 8 ? 3 : 6)) void bw_hc_read_down_inj_bf16_kernel(
    const uint16_t* __restrict__ n_buf,
    const uint16_t* __restrict__ down,
    const uint16_t* __restrict__ injw,
    float* __restrict__ d_buf,
    void* __restrict__ inj, bw::TensorView iv,
    int64_t rows, int64_t hn, int64_t hc, int64_t lr) {
    const int64_t j  = static_cast<int64_t>(blockIdx.x);
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t total_out = lr + ((injw && inj) ? hc : 0);
    if (j >= total_out || r0 >= rows) return;

    const int m_live = static_cast<int>((rows - r0 < BM) ? (rows - r0) : BM);
    const int64_t hn8 = hn >> 3;
    const uint4*  wp  = (j < lr)
                            ? reinterpret_cast<const uint4*>(down + j * hn)
                            : reinterpret_cast<const uint4*>(injw + (j - lr) * hn);

    double acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0;

    for (int64_t i8 = threadIdx.x; i8 < hn8; i8 += 128) {
        const uint4 wv = wp[i8];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const uint4 nv = reinterpret_cast<const uint4*>(n_buf + (r0 + m) * hn)[i8];
                acc[m] = bw_dot8_bf16_u4_f64(nv, wv, acc[m]);
            }
        }
    }

    const float inv_hc = 1.0f / static_cast<float>(hc);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = static_cast<float>(bw::block_sum_f64<128>(acc[m]));
            if (threadIdx.x == 0) {
                const int64_t r = r0 + m;
                if (j < lr) {
                    d_buf[r * lr + j] = bw::round_dt(RAD_BF16, bw_mhc_silu(tot * inv_hc));
                } else {
                    const int64_t c = j - lr;
                    bw::st_dt(iv.dtype, inj, bw::rowoff(iv, r, hc) + c * bw::laststride(iv),
                              2.0f * bw_mhc_sigmoid(tot * inv_hc));
                }
            }
        }
    }
}

__global__ void bw_hc_read_up_mix_bf16_kernel(const uint16_t* __restrict__ n_buf,
                                              const float* __restrict__ d_buf,
                                              const uint16_t* __restrict__ up,
                                              uint16_t* __restrict__ x,
                                              int64_t rows, int64_t n, int64_t hc, int64_t lr) {
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 4 + wid;
    if (r >= rows || i >= n) return;

    const int64_t hn  = hc * n;
    const int64_t lr8 = lr >> 3;  /* lr <= 512 => lr8 <= 64 => <= 2 chunks per lane! */
    const float4* dr4 = reinterpret_cast<const float4*>(d_buf + r * lr);

    /* Cache this lane's `d` elements directly in registers ONCE (0 SMEM, 0 bank conflicts, 0 syncs!). */
    const bool has0 = (lane < lr8);
    const bool has1 = (lane + 32 < lr8);
    float4 d0a { 0.0f, 0.0f, 0.0f, 0.0f }, d0b { 0.0f, 0.0f, 0.0f, 0.0f };
    float4 d1a { 0.0f, 0.0f, 0.0f, 0.0f }, d1b { 0.0f, 0.0f, 0.0f, 0.0f };
    if (has0) {
        d0a = dr4[lane * 2 + 0];
        d0b = dr4[lane * 2 + 1];
    }
    if (has1) {
        d1a = dr4[(lane + 32) * 2 + 0];
        d1b = dr4[(lane + 32) * 2 + 1];
    }

    auto dot8_reg = [](float4 da, float4 db, uint4 uv, double gv) -> double {
        gv += static_cast<double>(da.x) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.x & 0xFFFFu)));
        gv += static_cast<double>(da.y) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.x >> 16)));
        gv += static_cast<double>(da.z) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.y & 0xFFFFu)));
        gv += static_cast<double>(da.w) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.y >> 16)));
        gv += static_cast<double>(db.x) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.z & 0xFFFFu)));
        gv += static_cast<double>(db.y) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.z >> 16)));
        gv += static_cast<double>(db.z) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.w & 0xFFFFu)));
        gv += static_cast<double>(db.w) * static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.w >> 16)));
        return gv;
    };

    const float inv_hc = 1.0f / static_cast<float>(hc);
    float acc = 0.0f;

    for (int64_t c = 0; c < hc; ++c) {
        const int64_t row = c * n + i;
        const uint4* up_row = reinterpret_cast<const uint4*>(up + row * lr);
        double gv = 0.0;
        if (has0) gv = dot8_reg(d0a, d0b, up_row[lane], gv);
        if (has1) gv = dot8_reg(d1a, d1b, up_row[lane + 32], gv);
        gv = bw::warp_sum_f64(gv);
        if (lane == 0) {
            const float g_r = bw::round_dt(RAD_BF16, bw_mhc_sigmoid(static_cast<float>(gv)));
            acc = acc + g_r * bw::bf16_to_f32(n_buf[r * hn + row]);
        }
    }
    if (lane == 0) {
        x[r * n + i] = bw::f32_to_bf16(acc * inv_hc);
    }
}

/* 0-SMEM, 0-sync, register-cached batched up+mix for lr <= 256 (reads `up` ONCE across BM rows!). */
template <int BM>
__global__ __launch_bounds__(128, (BM >= 8 ? 3 : 6)) void bw_hc_read_up_mix_bf16_batch_kernel(
    const uint16_t* __restrict__ n_buf,
    const float* __restrict__ d_buf,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ x,
    int64_t rows, int64_t n, int64_t hc, int64_t lr) {
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int64_t i  = static_cast<int64_t>(blockIdx.x) * 4 + wid;
    if (r0 >= rows || i >= n) return;

    const int m_live  = static_cast<int>((rows - r0 < BM) ? (rows - r0) : BM);
    const int64_t hn  = hc * n;
    const int64_t lr8 = lr >> 3; /* <= 32 */
    const bool has0   = (lane < lr8);

    float4 da[BM], db[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live && has0) {
            const float4* dr4 = reinterpret_cast<const float4*>(d_buf + (r0 + m) * lr);
            da[m] = dr4[lane * 2 + 0];
            db[m] = dr4[lane * 2 + 1];
        } else {
            da[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            db[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const float inv_hc = 1.0f / static_cast<float>(hc);
    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int64_t c = 0; c < hc; ++c) {
        const int64_t row = c * n + i;
        double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
        double u4 = 0.0, u5 = 0.0, u6 = 0.0, u7 = 0.0;
        if (has0) {
            const uint4 uv = reinterpret_cast<const uint4*>(up + row * lr)[lane];
            u0 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.x & 0xFFFFu)));
            u1 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.x >> 16)));
            u2 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.y & 0xFFFFu)));
            u3 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.y >> 16)));
            u4 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.z & 0xFFFFu)));
            u5 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.z >> 16)));
            u6 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.w & 0xFFFFu)));
            u7 = static_cast<double>(bw::bf16_to_f32(static_cast<uint16_t>(uv.w >> 16)));
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                double gv = 0.0;
                if (has0) {
                    gv += static_cast<double>(da[m].x) * u0; gv += static_cast<double>(da[m].y) * u1;
                    gv += static_cast<double>(da[m].z) * u2; gv += static_cast<double>(da[m].w) * u3;
                    gv += static_cast<double>(db[m].x) * u4; gv += static_cast<double>(db[m].y) * u5;
                    gv += static_cast<double>(db[m].z) * u6; gv += static_cast<double>(db[m].w) * u7;
                }
                gv = bw::warp_sum_f64(gv);
                if (lane == 0) {
                    const float g_r = bw::round_dt(RAD_BF16, bw_mhc_sigmoid(static_cast<float>(gv)));
                    acc[m] = acc[m] + g_r * bw::bf16_to_f32(n_buf[(r0 + m) * hn + row]);
                }
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) x[(r0 + m) * n + i] = bw::f32_to_bf16(acc[m] * inv_hc);
        }
    }
}

/* ================================================================== 2c. mtp_enter (unlocks MTP=2/3/4/5!) */

__global__ void bw_mtp_enter_norm_bf16_kernel(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ e,
    const void* __restrict__ wh, uint32_t wh_dt,
    const void* __restrict__ we, uint32_t we_dt,
    uint16_t* __restrict__ nh_buf, uint16_t* __restrict__ ne_buf,
    int64_t rows, int64_t n, int64_t hc, int64_t ngroup, float eps, float wadd) {
    const int64_t part = static_cast<int64_t>(blockIdx.x); /* 0..hc-1 = h streams, hc = e */
    const int64_t r    = static_cast<int64_t>(blockIdx.y);
    if (part > hc || r >= rows) return;

    const int64_t hn = hc * n;
    const int64_t n8 = n >> 3;

    if (part == hc) {
        const uint4* ep = reinterpret_cast<const uint4*>(e + r * n);
        uint4*       op = reinterpret_cast<uint4*>(ne_buf + r * n);
        double ss = 0.0;
        for (int64_t i8 = threadIdx.x; i8 < n8; i8 += 256) {
            const uint4 v = ep[i8];
            const double f0 = bw::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
            const double f1 = bw::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
            const double f2 = bw::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
            const double f3 = bw::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
            const double f4 = bw::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
            const double f5 = bw::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
            const double f6 = bw::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
            const double f7 = bw::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
            ss += f0*f0 + f1*f1 + f2*f2 + f3*f3 + f4*f4 + f5*f5 + f6*f6 + f7*f7;
        }
        ss = bw::block_sum_f64<256>(ss);
        const float sc = rsqrtf(static_cast<float>(ss / static_cast<double>(n)) + eps);
        for (int64_t i8 = threadIdx.x; i8 < n8; i8 += 256) {
            const uint4 ev = ep[i8];
            uint16_t out8[8];
            const uint32_t words[4] = { ev.x, ev.y, ev.z, ev.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t i0 = i8 * 8 + k * 2;
                const float v0 = bw::bf16_to_f32(static_cast<uint16_t>(words[k] & 0xFFFFu));
                const float v1 = bw::bf16_to_f32(static_cast<uint16_t>(words[k] >> 16));
                const float w0 = bw::ld_dt(we_dt, we, i0 + 0) + wadd;
                const float w1 = bw::ld_dt(we_dt, we, i0 + 1) + wadd;
                out8[k * 2 + 0] = bw::f32_to_bf16(v0 * sc * w0);
                out8[k * 2 + 1] = bw::f32_to_bf16(v1 * sc * w1);
            }
            op[i8] = make_uint4(
                static_cast<uint32_t>(out8[0]) | (static_cast<uint32_t>(out8[1]) << 16),
                static_cast<uint32_t>(out8[2]) | (static_cast<uint32_t>(out8[3]) << 16),
                static_cast<uint32_t>(out8[4]) | (static_cast<uint32_t>(out8[5]) << 16),
                static_cast<uint32_t>(out8[6]) | (static_cast<uint32_t>(out8[7]) << 16));
        }
        return;
    }

    const int64_t c = part;
    double ss = 0.0;
    if (ngroup == 1) {
        const int64_t hn8 = hn >> 3;
        const uint4* hp = reinterpret_cast<const uint4*>(h + r * hn);
        for (int64_t i8 = threadIdx.x; i8 < hn8; i8 += 256) {
            const uint4 v = hp[i8];
            const double f0 = bw::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
            const double f1 = bw::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
            const double f2 = bw::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
            const double f3 = bw::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
            const double f4 = bw::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
            const double f5 = bw::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
            const double f6 = bw::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
            const double f7 = bw::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
            ss += f0*f0 + f1*f1 + f2*f2 + f3*f3 + f4*f4 + f5*f5 + f6*f6 + f7*f7;
        }
    } else {
        const uint4* hp = reinterpret_cast<const uint4*>(h + r * hn + c * n);
        for (int64_t i8 = threadIdx.x; i8 < n8; i8 += 256) {
            const uint4 v = hp[i8];
            const double f0 = bw::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
            const double f1 = bw::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
            const double f2 = bw::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
            const double f3 = bw::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
            const double f4 = bw::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
            const double f5 = bw::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
            const double f6 = bw::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
            const double f7 = bw::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
            ss += f0*f0 + f1*f1 + f2*f2 + f3*f3 + f4*f4 + f5*f5 + f6*f6 + f7*f7;
        }
    }
    ss = bw::block_sum_f64<256>(ss);
    const double denom = (ngroup == 1) ? static_cast<double>(hn) : static_cast<double>(n);
    const float sc = rsqrtf(static_cast<float>(ss / denom) + eps);

    const uint4* hp = reinterpret_cast<const uint4*>(h + r * hn + c * n);
    uint4*       op = reinterpret_cast<uint4*>(nh_buf + r * hn + c * n);
    for (int64_t i8 = threadIdx.x; i8 < n8; i8 += 256) {
        const uint4 hv = hp[i8];
        uint16_t out8[8];
        const uint32_t words[4] = { hv.x, hv.y, hv.z, hv.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t j0 = c * n + i8 * 8 + k * 2;
            const float v0 = bw::bf16_to_f32(static_cast<uint16_t>(words[k] & 0xFFFFu));
            const float v1 = bw::bf16_to_f32(static_cast<uint16_t>(words[k] >> 16));
            const float w0 = bw::ld_dt(wh_dt, wh, j0 + 0) + wadd;
            const float w1 = bw::ld_dt(wh_dt, wh, j0 + 1) + wadd;
            out8[k * 2 + 0] = bw::f32_to_bf16(v0 * sc * w0);
            out8[k * 2 + 1] = bw::f32_to_bf16(v1 * sc * w1);
        }
        op[i8] = make_uint4(
            static_cast<uint32_t>(out8[0]) | (static_cast<uint32_t>(out8[1]) << 16),
            static_cast<uint32_t>(out8[2]) | (static_cast<uint32_t>(out8[3]) << 16),
            static_cast<uint32_t>(out8[4]) | (static_cast<uint32_t>(out8[5]) << 16),
            static_cast<uint32_t>(out8[6]) | (static_cast<uint32_t>(out8[7]) << 16));
    }
}

/* 1x weight read of fc_e[i] across BM rows AND fc_h[i] across BM * hc streams! */
template <int BM>
__global__ __launch_bounds__(128, (BM >= 8 ? 4 : 6)) void bw_mtp_enter_fc_bf16_kernel(
    const uint16_t* __restrict__ nh_buf,
    const uint16_t* __restrict__ ne_buf,
    const uint16_t* __restrict__ fc_h,
    const uint16_t* __restrict__ fc_e,
    uint16_t* __restrict__ x,
    int64_t rows, int64_t n, int64_t hc) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t i  = static_cast<int64_t>(blockIdx.x) * 4 + wid;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (i >= n || r0 >= rows) return;

    const int m_live = static_cast<int>((rows - r0 < BM) ? (rows - r0) : BM);
    const int64_t hn = hc * n;
    const int64_t n8 = n >> 3;

    const uint4* fep = reinterpret_cast<const uint4*>(fc_e + i * n);
    float fe[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) fe[m] = 0.0f;
    for (int64_t k8 = lane; k8 < n8; k8 += 32) {
        const uint4 wv = fep[k8];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const uint4 ev = reinterpret_cast<const uint4*>(ne_buf + (r0 + m) * n)[k8];
                fe[m] = bw_dot8_bf16_u4(ev, wv, fe[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) fe[m] = bw::warp_sum_f32(fe[m]);
    }

    const uint4* fhp = reinterpret_cast<const uint4*>(fc_h + i * n);
    if (hc == 4) {
        float fh[BM][4];
#pragma unroll
        for (int m = 0; m < BM; ++m)
#pragma unroll
            for (int c = 0; c < 4; ++c) fh[m][c] = 0.0f;
        for (int64_t k8 = lane; k8 < n8; k8 += 32) {
            const uint4 wv = fhp[k8];
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const uint16_t* base = nh_buf + (r0 + m) * hn;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint4 hv = reinterpret_cast<const uint4*>(base + c * n)[k8];
                        fh[m][c] = bw_dot8_bf16_u4(hv, wv, fh[m][c]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float tot = bw::warp_sum_f32(fh[m][c]);
                    if (lane == 0) x[(r0 + m) * hn + c * n + i] = bw::f32_to_bf16(tot + fe[m]);
                }
            }
        }
    } else {
        for (int64_t c = 0; c < hc; ++c) {
            float fh[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) fh[m] = 0.0f;
            for (int64_t k8 = lane; k8 < n8; k8 += 32) {
                const uint4 wv = fhp[k8];
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_live) {
                        const uint4 hv = reinterpret_cast<const uint4*>(nh_buf + (r0 + m) * hn + c * n)[k8];
                        fh[m] = bw_dot8_bf16_u4(hv, wv, fh[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const float tot = bw::warp_sum_f32(fh[m]);
                    if (lane == 0) x[(r0 + m) * hn + c * n + i] = bw::f32_to_bf16(tot + fe[m]);
                }
            }
        }
    }
}

__global__ void bw_mtp_enter_generic_kernel(
    const void* h, bw::TensorView hv, const void* e, bw::TensorView ev,
    const void* wh, bw::TensorView whv, const void* we, bw::TensorView wev,
    const void* fch, bw::TensorView fchv, const void* fce, bw::TensorView fcev,
    void* x, bw::TensorView xv,
    int64_t rows, int64_t n, int64_t hc, int64_t ngroup, float eps, float wadd) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t hn  = hc * n;
    const int64_t hb  = bw::rowoff(hv, r, hn), hs  = bw::laststride(hv);
    const int64_t eb  = bw::rowoff(ev, r, n),  es  = bw::laststride(ev);
    const int64_t xb  = bw::rowoff(xv, r, hn), xs  = bw::laststride(xv);
    const int64_t whs = bw::laststride(whv),   wes = bw::laststride(wev);
    const int64_t fhs = bw::laststride(fchv),  fes = bw::laststride(fcev);

    double ss = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += 256) {
        const double v = static_cast<double>(bw::ld_dt(ev.dtype, e, eb + i * es));
        ss += v * v;
    }
    ss = bw::block_sum_f64<256>(ss);
    const float rse = rsqrtf(static_cast<float>(ss / static_cast<double>(n)) + eps);

    __shared__ float s_sc[16];
    if (ngroup == 1) {
        double sw = 0.0;
        for (int64_t j = threadIdx.x; j < hn; j += 256) {
            const double v = static_cast<double>(bw::ld_dt(hv.dtype, h, hb + j * hs));
            sw += v * v;
        }
        sw = bw::block_sum_f64<256>(sw);
        const float fl = rsqrtf(static_cast<float>(sw / static_cast<double>(hn)) + eps);
        if (threadIdx.x < hc) s_sc[threadIdx.x] = fl;
        __syncthreads();
    } else {
        for (int64_t c = 0; c < hc; ++c) {
            double sk = 0.0;
            for (int64_t i = threadIdx.x; i < n; i += 256) {
                const double v = static_cast<double>(bw::ld_dt(hv.dtype, h, hb + (c * n + i) * hs));
                sk += v * v;
            }
            sk = bw::block_sum_f64<256>(sk);
            if (threadIdx.x == 0) s_sc[c] = rsqrtf(static_cast<float>(sk / static_cast<double>(n)) + eps);
            __syncthreads();
        }
    }

    for (int64_t i = threadIdx.x; i < n; i += 256) {
        const int64_t feb = bw::rowoff(fcev, i, n);
        const int64_t fhb = bw::rowoff(fchv, i, n);
        float fe_v = 0.0f;
        for (int64_t j = 0; j < n; ++j) {
            const float ne_j = bw::round_dt(ev.dtype, bw::ld_dt(ev.dtype, e, eb + j * es) * rse *
                                            (bw::ld_dt(wev.dtype, we, j * wes) + wadd));
            fe_v = fmaf(ne_j, bw::ld_dt(fcev.dtype, fce, feb + j * fes), fe_v);
        }
        for (int64_t c = 0; c < hc; ++c) {
            float fh_v = 0.0f;
            const float sc = s_sc[c];
            for (int64_t j = 0; j < n; ++j) {
                const int64_t idx = c * n + j;
                const float nh_j = bw::round_dt(hv.dtype, bw::ld_dt(hv.dtype, h, hb + idx * hs) * sc *
                                                (bw::ld_dt(whv.dtype, wh, idx * whs) + wadd));
                fh_v = fmaf(nh_j, bw::ld_dt(fchv.dtype, fch, fhb + j * fhs), fh_v);
            }
            bw::st_dt(xv.dtype, x, xb + (c * n + i) * xs, fh_v + fe_v);
        }
    }
}

__global__ void bw_hc_read_quant_kernel(const void* x, bw::TensorView xv,
                                        void* q, bw::TensorView qv,
                                        void* sc_out, bw::TensorView sv,
                                        void* rq, bw::TensorView rqv,
                                        void* rsc_out, bw::TensorView rsv,
                                        int64_t rows, int64_t n, int64_t g, int64_t rg) {
    const int64_t gi = static_cast<int64_t>(blockIdx.x);
    const int64_t r  = static_cast<int64_t>(blockIdx.y);
    if (r >= rows) return;

    __shared__ float s_buf[256];
    __shared__ float s_qred[2];

    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);

    if (q && sc_out && g > 0) {
        const int64_t ngrp = (n + g - 1) / g;
        if (gi < ngrp) {
            const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
            const int64_t sb = bw::rowoff(sv, r, ngrp), ss = bw::laststride(sv);
            const float qmax = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;
            const int64_t k0  = gi * g;
            const int64_t len = (k0 + g < n) ? g : (n - k0);
            if (len <= 256) {
                for (int i = threadIdx.x; i < static_cast<int>(len); i += 256)
                    s_buf[i] = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs);
                __syncthreads();
                const float sc = bw_q8_quant_store<256>(s_buf, static_cast<int>(len), qmax,
                                                        q, qv.dtype, qb, qs, k0, s_qred);
                if (threadIdx.x == 0) bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
                __syncthreads();
            } else {
                float am = 0.0f;
                for (int64_t i = threadIdx.x; i < len; i += 256) {
                    const float v = fabsf(bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs));
                    if (v > am) am = v;
                }
                const float mx  = bw::block_max_f32<256>(am);
                const float sc  = (mx > 0.0f) ? (mx * (1.0f / qmax)) : 1.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                if (!isfinite(inv)) inv = 0.0f;
                for (int64_t i = threadIdx.x; i < len; i += 256) {
                    const float v = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs);
                    float c = v * inv;
                    if (c > qmax)  c = qmax;
                    if (c < -qmax) c = -qmax;
                    if (qv.dtype == RAD_I8) {
                        const float qv_f = isnan(c) ? 0.0f : rintf(c);
                        static_cast<int8_t*>(q)[qb + (k0 + i) * qs] = static_cast<int8_t>(qv_f);
                    } else {
                        bw::st_dt(qv.dtype, q, qb + (k0 + i) * qs, c);
                    }
                }
                if (threadIdx.x == 0) bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
                __syncthreads();
            }
        }
    }

    if (rq && rsc_out && rg > 0 && rg <= 256) {
        const int64_t rgrp = n / rg;
        if (gi < rgrp) {
            const int64_t rqb = bw::rowoff(rqv, r, n), rqs = bw::laststride(rqv);
            const int64_t rsb = bw::rowoff(rsv, r, rgrp), rss = bw::laststride(rsv);
            const float qmax = (rqv.dtype == RAD_I8) ? 127.0f : 448.0f;
            const int64_t k0 = gi * rg;
            for (int i = threadIdx.x; i < static_cast<int>(rg); i += 256)
                s_buf[i] = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs);
            __syncthreads();
            bw_mhc_fwht_smem(s_buf, static_cast<int>(rg));
            const float sc = bw_q8_quant_store<256>(s_buf, static_cast<int>(rg), qmax,
                                                    rq, rqv.dtype, rqb, rqs, k0, s_qred);
            if (threadIdx.x == 0) bw::st_dt(rsv.dtype, rsc_out, rsb + gi * rss, sc);
            __syncthreads();
        }
    }
}

/* ================================================================== 3. mHC kernels */

__device__ void bw_mhc_sinkhorn_finish(const float* coeff,
                                       const void* scale, bw::TensorView scv,
                                       const void* base, bw::TensorView bsv,
                                       void* post, bw::TensorView pv,
                                       void* comb, bw::TensorView cv,
                                       void* pre_out, bw::TensorView prv,
                                       float* s_pre, int64_t r, int64_t hc,
                                       int64_t iters, float heps) {
    if (threadIdx.x == 0) {
        float c[64];
        const int64_t scs = bw::laststride(scv);
        const int64_t bss = bw::laststride(bsv);
        const float sc0 = bw::ld_dt(scv.dtype, scale, 0);
        const float sc1 = bw::ld_dt(scv.dtype, scale, scs);
        const float sc2 = bw::ld_dt(scv.dtype, scale, 2 * scs);
        const int64_t pb = bw::rowoff(pv, r, hc), ps = bw::laststride(pv);
        for (int64_t j = 0; j < hc; ++j) {
            const float b0 = bw::ld_dt(bsv.dtype, base, j * bss);
            s_pre[j] = bw_mhc_sigmoid(fmaf(coeff[j], sc0, b0)) + heps;
            const float b1 = bw::ld_dt(bsv.dtype, base, (hc + j) * bss);
            bw::st_dt(pv.dtype, post, pb + j * ps, 2.0f * bw_mhc_sigmoid(fmaf(coeff[hc + j], sc1, b1)));
        }
        for (int64_t j = 0; j < hc; ++j) {
            float mx = -INFINITY;
            for (int64_t k = 0; k < hc; ++k) {
                const int64_t q = 2 * hc + j * hc + k;
                const float v = fmaf(coeff[q], sc2, bw::ld_dt(bsv.dtype, base, q * bss));
                c[j * hc + k] = v;
                if (v > mx) mx = v;
            }
            float sum = 0.0f;
            for (int64_t k = 0; k < hc; ++k) {
                c[j * hc + k] = expf(c[j * hc + k] - mx);
                sum += c[j * hc + k];
            }
            for (int64_t k = 0; k < hc; ++k) c[j * hc + k] = c[j * hc + k] / sum + heps;
        }
        for (int64_t it = 0; it < iters; ++it) {
            if (it > 0) {
                for (int64_t j = 0; j < hc; ++j) {
                    float sum = 0.0f;
                    for (int64_t k = 0; k < hc; ++k) sum += c[j * hc + k];
                    const float den = sum + heps;
                    for (int64_t k = 0; k < hc; ++k) c[j * hc + k] /= den;
                }
            }
            for (int64_t k = 0; k < hc; ++k) {
                float sum = 0.0f;
                for (int64_t j = 0; j < hc; ++j) sum += c[j * hc + k];
                const float den = sum + heps;
                for (int64_t j = 0; j < hc; ++j) c[j * hc + k] /= den;
            }
        }
        const int64_t cb = bw::rowoff(cv, r, hc * hc), cs = bw::laststride(cv);
        for (int64_t j = 0; j < hc * hc; ++j) bw::st_dt(cv.dtype, comb, cb + j * cs, c[j]);
        if (pre_out) {
            const int64_t prb = bw::rowoff(prv, r, hc), prs = bw::laststride(prv);
            for (int64_t j = 0; j < hc; ++j) bw::st_dt(prv.dtype, pre_out, prb + j * prs, s_pre[j]);
        }
    }
    __syncthreads();
}

template <int kThreads>
__global__ void bw_mhc_pre_or_mix_kernel(const void* h, bw::TensorView hv,
                                         const void* fn, bw::TensorView fv,
                                         const void* scale, bw::TensorView scv,
                                         const void* base, bw::TensorView bsv,
                                         void* x_or_pre, bw::TensorView xpv,
                                         void* post, bw::TensorView pv,
                                         void* comb, bw::TensorView cv,
                                         int64_t rows, int64_t n, int64_t hc,
                                         int64_t iters, float eps, float heps,
                                         int eps_outside, int is_mix) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t width = hc * n;
    const int64_t mix   = hc * (hc + 2);
    const int64_t hb = bw::rowoff(hv, r, width), hs = bw::laststride(hv);
    const int64_t fs = bw::laststride(fv);

    __shared__ float s_coeff[80];
    __shared__ float s_pre[8];

    float sq = 0.0f;
    for (int64_t i = threadIdx.x; i < width; i += kThreads) {
        const float v = bw::ld_dt(hv.dtype, h, hb + i * hs);
        sq = fmaf(v, v, sq);
    }
    sq = bw::block_sum_f32<kThreads>(sq);
    const float mean = sq / static_cast<float>(width);
    const float inv  = eps_outside ? (1.0f / (sqrtf(mean) + eps)) : rsqrtf(mean + eps);

    for (int64_t j = 0; j < mix; j += 4) {
        const int64_t fb0 = bw::rowoff(fv, j + 0, width);
        const int64_t fb1 = (j + 1 < mix) ? bw::rowoff(fv, j + 1, width) : 0;
        const int64_t fb2 = (j + 2 < mix) ? bw::rowoff(fv, j + 2, width) : 0;
        const int64_t fb3 = (j + 3 < mix) ? bw::rowoff(fv, j + 3, width) : 0;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int64_t i = threadIdx.x; i < width; i += kThreads) {
            const float hv_v = bw::ld_dt(hv.dtype, h, hb + i * hs);
            d0 = fmaf(hv_v, bw::ld_dt(fv.dtype, fn, fb0 + i * fs), d0);
            if (j + 1 < mix) d1 = fmaf(hv_v, bw::ld_dt(fv.dtype, fn, fb1 + i * fs), d1);
            if (j + 2 < mix) d2 = fmaf(hv_v, bw::ld_dt(fv.dtype, fn, fb2 + i * fs), d2);
            if (j + 3 < mix) d3 = fmaf(hv_v, bw::ld_dt(fv.dtype, fn, fb3 + i * fs), d3);
        }
        d0 = bw::block_sum_f32<kThreads>(d0);
        if (threadIdx.x == 0) s_coeff[j + 0] = d0 * inv;
        if (j + 1 < mix) { d1 = bw::block_sum_f32<kThreads>(d1); if (threadIdx.x == 0) s_coeff[j + 1] = d1 * inv; }
        if (j + 2 < mix) { d2 = bw::block_sum_f32<kThreads>(d2); if (threadIdx.x == 0) s_coeff[j + 2] = d2 * inv; }
        if (j + 3 < mix) { d3 = bw::block_sum_f32<kThreads>(d3); if (threadIdx.x == 0) s_coeff[j + 3] = d3 * inv; }
        __syncthreads();
    }

    bw_mhc_sinkhorn_finish(s_coeff, scale, scv, base, bsv, post, pv, comb, cv,
                           is_mix ? x_or_pre : nullptr, xpv, s_pre, r, hc, iters, heps);

    if (!is_mix) {
        const int64_t xb = bw::rowoff(xpv, r, n), xs = bw::laststride(xpv);
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            float v = 0.0f;
            for (int64_t j = 0; j < hc; ++j)
                v = fmaf(s_pre[j], bw::ld_dt(hv.dtype, h, hb + (j * n + i) * hs), v);
            bw::st_dt(xpv.dtype, x_or_pre, xb + i * xs, v);
        }
    }
}

template <int kThreads>
__global__ void bw_mhc_pre_partial_kernel(const void* h, bw::TensorView hv,
                                          const void* fn, bw::TensorView fv,
                                          void* part, bw::TensorView pv,
                                          int64_t rows, int64_t width, int64_t mix,
                                          int64_t S, int64_t chunk, int64_t first, int64_t count) {
    const int64_t rc = static_cast<int64_t>(blockIdx.x);
    if (rc >= rows * count) return;
    const int64_t r  = rc / count;
    const int64_t c  = rc % count;
    const int64_t lo = (first + c) * chunk;
    const int64_t hb = bw::rowoff(hv, r, width), hs = bw::laststride(hv);
    const int64_t pb = bw::rowoff(pv, r, count * S), ps = bw::laststride(pv);
    const int64_t fs = bw::laststride(fv);

    for (int64_t j = 0; j < S; ++j) {
        float sum = 0.0f;
        if (j < mix) {
            const int64_t fb = bw::rowoff(fv, j, width);
            for (int64_t i = lo + threadIdx.x; i < lo + chunk; i += kThreads) {
                sum = fmaf(bw::ld_dt(hv.dtype, h, hb + i * hs),
                           bw::ld_dt(fv.dtype, fn, fb + i * fs), sum);
            }
            sum = bw::block_sum_f32<kThreads>(sum);
        } else if (j == mix) {
            for (int64_t i = lo + threadIdx.x; i < lo + chunk; i += kThreads) {
                const float v = bw::ld_dt(hv.dtype, h, hb + i * hs);
                sum = fmaf(v, v, sum);
            }
            sum = bw::block_sum_f32<kThreads>(sum);
        }
        if (threadIdx.x == 0) bw::st_dt(pv.dtype, part, pb + (c * S + j) * ps, sum);
        __syncthreads();
    }
}

template <int kThreads>
__global__ void bw_mhc_pre_finish_kernel(const void* part, bw::TensorView ptv,
                                         const void* h, bw::TensorView hv,
                                         const void* scale, bw::TensorView scv,
                                         const void* base, bw::TensorView bsv,
                                         void* x, bw::TensorView xv,
                                         void* post, bw::TensorView pv,
                                         void* comb, bw::TensorView cv,
                                         int64_t rows, int64_t n, int64_t hc,
                                         int64_t chunks, int64_t S,
                                         int64_t iters, float eps, float heps, int eps_outside) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t width = hc * n;
    const int64_t mix   = hc * (hc + 2);
    __shared__ float s_coeff[80];
    __shared__ float s_pre[8];

    if (threadIdx.x == 0) {
        const int64_t ptb = bw::rowoff(ptv, r, chunks * S), pts = bw::laststride(ptv);
        float sq = 0.0f;
        for (int64_t c = 0; c < chunks; ++c) sq += bw::ld_dt(ptv.dtype, part, ptb + (c * S + mix) * pts);
        const float mean = sq / static_cast<float>(width);
        const float inv  = eps_outside ? (1.0f / (sqrtf(mean) + eps)) : rsqrtf(mean + eps);
        for (int64_t j = 0; j < mix; ++j) {
            float dot = 0.0f;
            for (int64_t c = 0; c < chunks; ++c) dot += bw::ld_dt(ptv.dtype, part, ptb + (c * S + j) * pts);
            s_coeff[j] = dot * inv;
        }
    }
    __syncthreads();

    bw_mhc_sinkhorn_finish(s_coeff, scale, scv, base, bsv, post, pv, comb, cv,
                           nullptr, bw::TensorView{}, s_pre, r, hc, iters, heps);

    const int64_t hb = bw::rowoff(hv, r, width), hs = bw::laststride(hv);
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        float v = 0.0f;
        for (int64_t j = 0; j < hc; ++j)
            v = fmaf(s_pre[j], bw::ld_dt(hv.dtype, h, hb + (j * n + i) * hs), v);
        bw::st_dt(xv.dtype, x, xb + i * xs, v);
    }
}

__global__ void bw_mhc_post_kernel(const void* x, bw::TensorView xv,
                                   const void* h, bw::TensorView hv,
                                   const void* post, bw::TensorView pv,
                                   const void* comb, bw::TensorView cv,
                                   void* out, bw::TensorView ov,
                                   int64_t rows, int64_t n, int64_t hc) {
    const int64_t total = rows * hc * n;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t i = idx % n;
    const int64_t t = idx / n;
    const int64_t k = t % hc;
    const int64_t r = t / hc;
    const int64_t hb = bw::rowoff(hv, r, hc * n), hs = bw::laststride(hv);
    const int64_t cb = bw::rowoff(cv, r, hc * hc), cs = bw::laststride(cv);
    const int64_t pb = bw::rowoff(pv, r, hc), ps = bw::laststride(pv);
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t ob = bw::rowoff(ov, r, hc * n), os = bw::laststride(ov);
    float v = 0.0f;
    for (int64_t j = 0; j < hc; ++j) {
        v = fmaf(bw::ld_dt(cv.dtype, comb, cb + (j * hc + k) * cs),
                 bw::ld_dt(hv.dtype, h, hb + (j * n + i) * hs), v);
    }
    v = fmaf(bw::ld_dt(pv.dtype, post, pb + k * ps), bw::ld_dt(xv.dtype, x, xb + i * xs), v);
    bw::st_dt(ov.dtype, out, ob + (k * n + i) * os, v);
}

__global__ void bw_mhc_contract_kernel(const void* h, bw::TensorView hv,
                                       void* x, bw::TensorView xv,
                                       int64_t rows, int64_t n, int64_t hc) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t i = idx % n;
    const int64_t hb = bw::rowoff(hv, r, hc * n), hs = bw::laststride(hv);
    float v = 0.0f;
    for (int64_t j = 0; j < hc; ++j) v += bw::ld_dt(hv.dtype, h, hb + (j * n + i) * hs);
    bw::st_dt(xv.dtype, x, bw::rowoff(xv, r, n) + i * bw::laststride(xv), v / static_cast<float>(hc));
}

__global__ void bw_mhc_collapse_kernel(const void* h, bw::TensorView hv,
                                       const void* pre, bw::TensorView prv,
                                       void* x, bw::TensorView xv,
                                       int64_t rows, int64_t n, int64_t hc) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t i = idx % n;
    const int64_t hb = bw::rowoff(hv, r, hc * n), hs = bw::laststride(hv);
    const int64_t prb = bw::rowoff(prv, r, hc), prs = bw::laststride(prv);
    float v = 0.0f;
    for (int64_t j = 0; j < hc; ++j)
        v = fmaf(bw::ld_dt(prv.dtype, pre, prb + j * prs),
                 bw::ld_dt(hv.dtype, h, hb + (j * n + i) * hs), v);
    bw::st_dt(xv.dtype, x, bw::rowoff(xv, r, n) + i * bw::laststride(xv), v);
}

template <int kThreads>
__global__ void bw_mhc_head_kernel(const void* h, bw::TensorView hv,
                                   const void* fn, bw::TensorView fv,
                                   const void* scale, bw::TensorView scv,
                                   const void* base, bw::TensorView bsv,
                                   void* x, bw::TensorView xv,
                                   int64_t rows, int64_t n, int64_t hc,
                                   float eps, float heps, int eps_outside) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t width = hc * n;
    const int64_t hb = bw::rowoff(hv, r, width), hs = bw::laststride(hv);
    const int64_t fs = bw::laststride(fv);
    __shared__ float s_p[8];

    float sq = 0.0f;
    for (int64_t i = threadIdx.x; i < width; i += kThreads) {
        const float v = bw::ld_dt(hv.dtype, h, hb + i * hs);
        sq = fmaf(v, v, sq);
    }
    sq = bw::block_sum_f32<kThreads>(sq);
    const float mean = sq / static_cast<float>(width);
    const float inv  = eps_outside ? (1.0f / (sqrtf(mean) + eps)) : rsqrtf(mean + eps);

    const int64_t scs = bw::laststride(scv), bss = bw::laststride(bsv);
    for (int64_t j = 0; j < hc; ++j) {
        const int64_t fb = bw::rowoff(fv, j, width);
        float dot = 0.0f;
        for (int64_t i = threadIdx.x; i < width; i += kThreads)
            dot = fmaf(bw::ld_dt(hv.dtype, h, hb + i * hs),
                       bw::ld_dt(fv.dtype, fn, fb + i * fs), dot);
        dot = bw::block_sum_f32<kThreads>(dot);
        if (threadIdx.x == 0) {
            const float sc = bw::ld_dt(scv.dtype, scale, j * scs);
            const float bs = bw::ld_dt(bsv.dtype, base, j * bss);
            s_p[j] = bw_mhc_sigmoid(fmaf(dot * inv, sc, bs)) + heps;
        }
        __syncthreads();
    }
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        float v = 0.0f;
        for (int64_t j = 0; j < hc; ++j)
            v = fmaf(s_p[j], bw::ld_dt(hv.dtype, h, hb + (j * n + i) * hs), v);
        bw::st_dt(xv.dtype, x, xb + i * xs, v);
    }
}

template <int kThreads>
__global__ void bw_stream_gate_add_kernel(const void* h, bw::TensorView hv,
                                          const void* k, bw::TensorView kv,
                                          const void* v, bw::TensorView vv,
                                          const void* w, bw::TensorView wv,
                                          void* out, bw::TensorView ov,
                                          const void* mask, bw::TensorView mv,
                                          int64_t rows, int64_t n, int64_t hc,
                                          float eps, float ge) {
    const int64_t ms = static_cast<int64_t>(blockIdx.x);
    if (ms >= rows * hc) return;
    const int64_t m = ms / hc;
    const int64_t s = ms % hc;
    const int64_t hb = bw::rowoff(hv, m, hc * n), hs = bw::laststride(hv);
    const int64_t ob = bw::rowoff(ov, m, hc * n), os = bw::laststride(ov);

    if (mask && bw::ld_int(mv.dtype, mask, bw::offlin(mv, m)) != 0) {
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const float hval = bw::ld_dt(hv.dtype, h, hb + (s * n + i) * hs);
            bw::st_dt(ov.dtype, out, ob + (s * n + i) * os, hval);
        }
        return;
    }

    const int64_t kb = bw::rowoff(kv, m, hc * n), ks = bw::laststride(kv);
    const int64_t vb = bw::rowoff(vv, m, n),      vs = bw::laststride(vv);
    const int64_t ws = bw::laststride(wv);

    float sh = 0.0f, sk = 0.0f, dot = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float hval = bw::ld_dt(hv.dtype, h, hb + (s * n + i) * hs);
        const float kval = bw::ld_dt(kv.dtype, k, kb + (s * n + i) * ks);
        const float wval = bw::ld_dt(wv.dtype, w, (s * n + i) * ws);
        sh  = fmaf(hval, hval, sh);
        sk  = fmaf(kval, kval, sk);
        dot = fmaf(hval * wval, kval, dot);
    }
    sh  = bw::block_sum_f32<kThreads>(sh);
    sk  = bw::block_sum_f32<kThreads>(sk);
    dot = bw::block_sum_f32<kThreads>(dot);

    const float fn = static_cast<float>(n);
    const float rstd = rsqrtf(sh / fn + eps) * rsqrtf(sk / fn + eps);
    const float ndot = dot * rstd * rsqrtf(fn);
    const float gate = bw_mhc_sigmoid(copysignf(sqrtf(fmaxf(fabsf(ndot), ge)), ndot));

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float hval = bw::ld_dt(hv.dtype, h, hb + (s * n + i) * hs);
        const float vval = bw::ld_dt(vv.dtype, v, vb + i * vs);
        bw::st_dt(ov.dtype, out, ob + (s * n + i) * os, fmaf(gate, vval, hval));
    }
}

static inline int64_t mhc_part_stride(int64_t hc) { return ((hc * (hc + 2) + 1) + 3) / 4 * 4; }

static inline bool mhc_is_mat(const RadTensor* t, int64_t r, int64_t c) {
    return t && t->data && t->rank == 2 && t->shape[0] == r && t->shape[1] == c;
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int bw_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* h = rad_arg_in(a, 1);
    if (!x || !h) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(h->dtype)) return RAD_E_DTYPE;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(x) / n;
    if (rows <= 0 || rad_tensor_numel(h) < rows * hc * n) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_hc_enter");
    const unsigned grid = static_cast<unsigned>((rows * hc * n + 255) / 256);
    bw_hc_enter_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), h->data, bw::make_view(h), rows, n, hc);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_hc_write(const RadArgs* a, RadStream s) {
    const RadTensor* y   = rad_arg_in(a, 0);
    const RadTensor* inj = rad_arg_in(a, 1);
    const RadTensor* h   = rad_arg_in(a, 2);
    if (!y || !inj || !h) return RAD_E_INVAL;
    if (!bw::is_float_dt(y->dtype) || !bw::is_float_dt(inj->dtype) || !bw::is_float_dt(h->dtype))
        return RAD_E_DTYPE;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(y) / n;
    if (rows <= 0 || rad_tensor_numel(h) < rows * hc * n || rad_tensor_numel(inj) < rows * hc)
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_hc_write");
    const bool fast_bf16_u4 =
        (y->dtype == RAD_BF16 && h->dtype == RAD_BF16 && (n & 7) == 0 &&
         bw::is_contig_tensor(y) && bw::is_contig_tensor(h) &&
         bw::is_aligned16(y->data) && bw::is_aligned16(h->data));
    if (fast_bf16_u4) {
        const unsigned grid = static_cast<unsigned>((rows * hc * (n >> 3) + 255) / 256);
        bw_hc_write_bf16_u4_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            static_cast<const uint16_t*>(y->data), inj->data, bw::make_view(inj),
            static_cast<uint16_t*>(h->data), rows, n, hc);
    } else {
        const unsigned grid = static_cast<unsigned>((rows * hc * n + 255) / 256);
        bw_hc_write_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            y->data, bw::make_view(y), inj->data, bw::make_view(inj),
            h->data, bw::make_view(h), rows, n, hc);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int64_t bw_rad_mtp_enter_scratch(const RadArgs* a) {
    if (!a) return 0;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    if (n <= 0 || hc <= 1 || hc > 16 || (n & 7) != 0) return 0;
    int64_t m_cap = rad_args_geti_or(a, "M", 128);
    if (m_cap <= 0) m_cap = 128;
    const int64_t per_row = (hc + 1) * n * 2;
    if (per_row <= 0) return 0;
    int64_t max_rows = (kHcReadMaxScratchBytes - 512) / per_row;
    if (max_rows > 65535) max_rows = 65535;
    if (max_rows < 1) return 0;
    const int64_t rows = (m_cap < max_rows) ? m_cap : max_rows;
    const int64_t need = hc_read_align256(rows * hc * n * 2) + hc_read_align256(rows * n * 2);
    return (need > 0 && need <= kHcReadMaxScratchBytes) ? need : 0;
}

extern "C" int bw_rad_mtp_enter(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* h    = rad_arg_in(a, 0);
    const RadTensor* e    = rad_arg_in(a, 1);
    const RadTensor* wh   = rad_arg_in(a, 2);
    const RadTensor* we   = rad_arg_in(a, 3);
    const RadTensor* fch  = rad_arg_in(a, 4);
    const RadTensor* fce  = rad_arg_in(a, 5);
    const RadTensor* x    = rad_arg_in(a, 6);
    if (!h || !e || !wh || !we || !fch || !fce || !x) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(e->dtype) ||
        !bw::is_float_dt(wh->dtype) || !bw::is_float_dt(we->dtype) ||
        !bw::is_float_dt(fch->dtype) || !bw::is_float_dt(fce->dtype) || !bw::is_float_dt(x->dtype))
        return RAD_E_DTYPE;

    const char* fc_s = rad_args_gets_or(a, "fc", "bf16");
    if (std::strcmp(fc_s, "bf16") != 0 && std::strcmp(fc_s, "f16") != 0 && std::strcmp(fc_s, "f32") != 0)
        return RAD_E_UNSUPPORTED;

    const int64_t n      = rad_args_geti_or(a, "n", 0);
    const int64_t hc     = rad_args_geti_or(a, "hc", 0);
    const float   eps    = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float   wadd   = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const int64_t ngroup = rad_args_geti_or(a, "ngroup", hc);
    if (n <= 0 || hc <= 1 || hc > 16 || (ngroup != 1 && ngroup != hc)) return RAD_E_SHAPE;
    const int64_t hn   = hc * n;
    const int64_t rows = rad_tensor_numel(h) / hn;
    if (rows <= 0 || rad_tensor_numel(e) < rows * n || rad_tensor_numel(x) < rows * hn ||
        rad_tensor_numel(wh) < hn || rad_tensor_numel(we) < n ||
        rad_tensor_numel(fch) < n * n || rad_tensor_numel(fce) < n * n)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_mtp_enter");
    cudaStream_t cs = bw::to_cuda_stream(s);

    const int64_t per_row = (hc + 1) * n * 2;
    int64_t chunk_cap = (a->scratch && a->scratch_bytes > 0 && per_row > 0)
                            ? (a->scratch_bytes / per_row)
                            : 0;
    if (chunk_cap > 65535) chunk_cap = 65535;
    if (chunk_cap > rows)  chunk_cap = rows;
    while (chunk_cap > 0 &&
           hc_read_align256(chunk_cap * hn * 2) + hc_read_align256(chunk_cap * n * 2) > a->scratch_bytes)
        --chunk_cap;
    const int64_t sc_nh_c = (chunk_cap > 0) ? hc_read_align256(chunk_cap * hn * 2) : 0;
    const int64_t sc_ne_c = (chunk_cap > 0) ? hc_read_align256(chunk_cap * n * 2) : 0;
    const int64_t sc_need = sc_nh_c + sc_ne_c;
    const bool fast_bf16_ok =
        chunk_cap >= 1 && sc_need > 0 && a->scratch && a->scratch_bytes >= sc_need &&
        bw::is_aligned16(a->scratch) && bw::grid_fits_1d((n + 3) / 4) &&
        h->dtype == RAD_BF16 && e->dtype == RAD_BF16 &&
        fch->dtype == RAD_BF16 && fce->dtype == RAD_BF16 && x->dtype == RAD_BF16 &&
        bw::is_contig_tensor(h) && bw::is_contig_tensor(e) &&
        bw::is_contig_tensor(wh) && bw::is_contig_tensor(we) &&
        bw::is_contig_tensor(fch) && bw::is_contig_tensor(fce) && bw::is_contig_tensor(x) &&
        bw::is_aligned16(h->data) && bw::is_aligned16(e->data) &&
        bw::is_aligned16(fch->data) && bw::is_aligned16(fce->data) &&
        (n & 7) == 0;

    if (fast_bf16_ok) {
        uint16_t* nh_buf = static_cast<uint16_t*>(a->scratch);
        uint16_t* ne_buf = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(a->scratch) + sc_nh_c);
        const uint16_t* h_base = static_cast<const uint16_t*>(h->data);
        const uint16_t* e_base = static_cast<const uint16_t*>(e->data);
        uint16_t*       x_base = static_cast<uint16_t*>(x->data);

        /* Stream-ordered chunk loop prevents falling off a cliff on long MTP prefills (rows > chunk_cap). */
        for (int64_t r_off = 0; r_off < rows; r_off += chunk_cap) {
            const int64_t r_cur = ((rows - r_off) < chunk_cap) ? (rows - r_off) : chunk_cap;
            const dim3 g_norm(static_cast<unsigned>(hc + 1), static_cast<unsigned>(r_cur));
            bw_mtp_enter_norm_bf16_kernel<<<g_norm, 256, 0, cs>>>(
                h_base + r_off * hn, e_base + r_off * n,
                wh->data, wh->dtype, we->data, we->dtype,
                nh_buf, ne_buf, r_cur, n, hc, ngroup, eps, wadd);
            const int rc1 = bw::check_cuda(cudaGetLastError());
            if (rc1 != RAD_OK) return rc1;

            auto launch_fc = [&](auto bm_tag) {
                constexpr int BM = decltype(bm_tag)::value;
                const dim3 g_fc(static_cast<unsigned>((n + 3) / 4), static_cast<unsigned>((r_cur + BM - 1) / BM));
                bw_mtp_enter_fc_bf16_kernel<BM><<<g_fc, 128, 0, cs>>>(
                    nh_buf, ne_buf,
                    static_cast<const uint16_t*>(fch->data), static_cast<const uint16_t*>(fce->data),
                    x_base + r_off * hn, r_cur, n, hc);
            };
            if (r_cur == 1)      launch_fc(std::integral_constant<int, 1>{});
            else if (r_cur <= 2) launch_fc(std::integral_constant<int, 2>{});
            else if (r_cur <= 4) launch_fc(std::integral_constant<int, 4>{});
            else                 launch_fc(std::integral_constant<int, 8>{});
            const int rc2 = bw::check_cuda(cudaGetLastError());
            if (rc2 != RAD_OK) return rc2;
        }
        return RAD_OK;
    }

    if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;
    bw_mtp_enter_generic_kernel<<<static_cast<unsigned>(rows), 256, 0, cs>>>(
        h->data, bw::make_view(h), e->data, bw::make_view(e),
        wh->data, bw::make_view(wh), we->data, bw::make_view(we),
        fch->data, bw::make_view(fch), fce->data, bw::make_view(fce),
        x->data, bw::make_view(x), rows, n, hc, ngroup, eps, wadd);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int64_t bw_rad_hc_read_scratch(const RadArgs* a) {
    if (!a) return 0;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    const int64_t lr = rad_args_geti_or(a, "lowrank", 0);
    if (n <= 0 || hc <= 1 || hc > 16 || lr <= 0 || lr > 512) return 0;
    if ((n & 7) != 0 || (lr & 7) != 0) return 0;

    int64_t m_cap = rad_args_geti_or(a, "M", 128);
    if (m_cap <= 0) m_cap = 128;
    const int64_t hn = hc * n;
    const int64_t per_row = hn * 2 + lr * 4;
    if (per_row <= 0) return 0;
    int64_t max_rows = (kHcReadMaxScratchBytes - 512) / per_row;
    if (max_rows < 1) return 0;
    const int64_t rows = (m_cap < max_rows) ? m_cap : max_rows;
    const int64_t need = hc_read_align256(rows * hn * 2) + hc_read_align256(rows * lr * 4);
    return (need <= kHcReadMaxScratchBytes) ? need : 0;
}

extern "C" int bw_rad_hc_read(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* h    = rad_arg_in(a, 0);
    const RadTensor* w    = rad_arg_in(a, 1);
    const RadTensor* down = rad_arg_in(a, 2);
    const RadTensor* up   = rad_arg_in(a, 3);
    const RadTensor* injw = rad_arg_in(a, 4);
    const RadTensor* x    = rad_arg_in(a, 5);
    const RadTensor* inj  = (a->n_t > 6) ? rad_arg_in(a, 6) : nullptr;
    const RadTensor* q    = (a->n_t > 7) ? rad_arg_in(a, 7) : nullptr;
    const RadTensor* sc   = (a->n_t > 8) ? rad_arg_in(a, 8) : nullptr;
    const RadTensor* rq   = (a->n_t > 9) ? rad_arg_in(a, 9) : nullptr;
    const RadTensor* rsc  = (a->n_t > 10) ? rad_arg_in(a, 10) : nullptr;
    if (!h || !w || !down || !up || !x) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(w->dtype) ||
        !bw::is_float_dt(down->dtype) || !bw::is_float_dt(up->dtype) || !bw::is_float_dt(x->dtype))
        return RAD_E_DTYPE;
    if (injw && !bw::is_float_dt(injw->dtype)) return RAD_E_DTYPE;
    if (inj && !bw::is_float_dt(inj->dtype))   return RAD_E_DTYPE;
    const char* mix_s = rad_args_gets_or(a, "mix", "bf16");
    if (std::strcmp(mix_s, "bf16") != 0 && std::strcmp(mix_s, "f16") != 0 &&
        std::strcmp(mix_s, "f32") != 0)
        return RAD_E_UNSUPPORTED;
    /* Fixed-order per-block FP64 reduction with zero atomics natively satisfies det=1. */
    const int64_t det = rad_args_geti_or(a, "det", 0);
    if (det != 0 && det != 1) return RAD_E_INVAL;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    const int64_t lr = rad_args_geti_or(a, "lowrank", 0);
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    if (n <= 0 || hc <= 1 || hc > 16 || lr <= 0 || lr > 512) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = rad_tensor_numel(h) / hn;
    if (rows <= 0 || rad_tensor_numel(x) < rows * n || rad_tensor_numel(w) < hn ||
        rad_tensor_numel(down) < lr * hn || rad_tensor_numel(up) < hn * lr)
        return RAD_E_SHAPE;
    if (injw && (rad_tensor_numel(injw) < hc * hn || !inj || rad_tensor_numel(inj) < rows * hc))
        return RAD_E_SHAPE;

    int64_t g = 0, rg = 0;
    if (q) {
        if (q->dtype != RAD_I8 && q->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
        if (!sc) return RAD_E_SHAPE;
        if (!bw::is_float_dt(sc->dtype)) return RAD_E_DTYPE;
        g = rad_args_geti_or(a, "group", 0);
        if (g <= 0 || g > n) g = n;
        const int64_t ngrp = (n + g - 1) / g;
        if (rad_tensor_numel(q) < rows * n || rad_tensor_numel(sc) < rows * ngrp)
            return RAD_E_SHAPE;
    }
    if (rq) {
        if (rq->dtype != RAD_I8 && rq->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
        if (!rsc) return RAD_E_SHAPE;
        if (!bw::is_float_dt(rsc->dtype)) return RAD_E_DTYPE;
        rg = rad_args_geti_or(a, "group", 0);
        if (rg <= 0 || rg > 256 || (rg & (rg - 1)) != 0 || (n % rg) != 0 ||
            rad_tensor_numel(rq) < rows * n || rad_tensor_numel(rsc) < rows * (n / rg))
            return RAD_E_SHAPE;
    }

    bw::drain_stale_error("bw_hc_read");
    cudaStream_t cs = bw::to_cuda_stream(s);

    const int64_t sc_n_bytes = hc_read_align256(rows * hn * 2);
    const int64_t sc_d_bytes = hc_read_align256(rows * lr * 4);
    const int64_t sc_need    = sc_n_bytes + sc_d_bytes;
    const bool fast_bf16_ok  =
        a->scratch && a->scratch_bytes >= sc_need && bw::is_aligned16(a->scratch) &&
        rows > 0 && rows <= 65535 && lr > 0 && lr <= 512 &&
        (!rq || (rg > 0 && rg <= 256 && (rg & (rg - 1)) == 0 && (n % rg) == 0)) &&
        h->dtype == RAD_BF16 && (w->dtype == RAD_BF16 || w->dtype == RAD_F32) &&
        down->dtype == RAD_BF16 && up->dtype == RAD_BF16 && x->dtype == RAD_BF16 &&
        (!injw || injw->dtype == RAD_BF16) &&
        bw::is_contig_tensor(h) && bw::is_contig_tensor(w) &&
        bw::is_contig_tensor(down) && bw::is_contig_tensor(up) && bw::is_contig_tensor(x) &&
        (!injw || bw::is_contig_tensor(injw)) &&
        bw::is_aligned16(h->data) && bw::is_aligned16(w->data) &&
        bw::is_aligned16(down->data) && bw::is_aligned16(up->data) &&
        (!injw || bw::is_aligned16(injw->data)) &&
        (n & 7) == 0 && (lr & 7) == 0;

    if (fast_bf16_ok) {
        uint16_t* n_buf = static_cast<uint16_t*>(a->scratch);
        float*    d_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(a->scratch) + sc_n_bytes);
        const dim3 g_norm(static_cast<unsigned>(hc), static_cast<unsigned>(rows));
        bw_hc_read_norm_bf16_kernel<<<g_norm, 256, 0, cs>>>(
            static_cast<const uint16_t*>(h->data), w->data, w->dtype,
            n_buf, rows, n, hc, eps, wadd);

        const int64_t out_cnt = lr + ((injw && inj) ? hc : 0);
        auto launch_down = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            const dim3 g_down(static_cast<unsigned>(out_cnt), static_cast<unsigned>((rows + BM - 1) / BM));
            bw_hc_read_down_inj_bf16_kernel<BM><<<g_down, 128, 0, cs>>>(
                n_buf, static_cast<const uint16_t*>(down->data),
                injw ? static_cast<const uint16_t*>(injw->data) : nullptr,
                d_buf, inj ? inj->data : nullptr, bw::make_view(inj),
                rows, hn, hc, lr);
        };
        if (rows == 1)      launch_down(std::integral_constant<int, 1>{});
        else if (rows <= 2) launch_down(std::integral_constant<int, 2>{});
        else if (rows <= 4) launch_down(std::integral_constant<int, 4>{});
        else                launch_down(std::integral_constant<int, 8>{});

        if (rows == 1 || lr > 256) {
            const dim3 g_up(static_cast<unsigned>((n + 3) / 4), static_cast<unsigned>(rows));
            bw_hc_read_up_mix_bf16_kernel<<<g_up, 128, 0, cs>>>(
                n_buf, d_buf, static_cast<const uint16_t*>(up->data),
                static_cast<uint16_t*>(x->data), rows, n, hc, lr);
        } else {
            auto launch_up = [&](auto bm_tag) {
                constexpr int BM = decltype(bm_tag)::value;
                const dim3 g_up(static_cast<unsigned>((n + 3) / 4), static_cast<unsigned>((rows + BM - 1) / BM));
                bw_hc_read_up_mix_bf16_batch_kernel<BM><<<g_up, 128, 0, cs>>>(
                    n_buf, d_buf, static_cast<const uint16_t*>(up->data),
                    static_cast<uint16_t*>(x->data), rows, n, hc, lr);
            };
            if (rows <= 2)      launch_up(std::integral_constant<int, 2>{});
            else if (rows <= 4) launch_up(std::integral_constant<int, 4>{});
            else                launch_up(std::integral_constant<int, 8>{});
        }

        const int64_t ngrp_q  = (q && sc && g > 0) ? ((n + g - 1) / g) : 0;
        const int64_t ngrp_rq = (rq && rsc && rg > 0) ? (n / rg) : 0;
        const int64_t ngrp_mx = (ngrp_q > ngrp_rq) ? ngrp_q : ngrp_rq;
        if (ngrp_mx > 0) {
            const dim3 g_q(static_cast<unsigned>(ngrp_mx), static_cast<unsigned>(rows));
            bw_hc_read_quant_kernel<<<g_q, 256, 0, cs>>>(
                x->data, bw::make_view(x),
                q ? q->data : nullptr, bw::make_view(q),
                sc ? sc->data : nullptr, bw::make_view(sc),
                rq ? rq->data : nullptr, bw::make_view(rq),
                rsc ? rsc->data : nullptr, bw::make_view(rsc),
                rows, n, g, rg);
        }
        return bw::check_cuda(cudaGetLastError());
    }

    const size_t elem_b = (h->dtype == RAD_F32) ? 4u : 2u;
    const size_t n_bytes = static_cast<size_t>(hn) * elem_b;
    const int cache_n_smem = (n_bytes <= 32768u) ? 1 : 0;
    const size_t dyn_smem  = cache_n_smem ? n_bytes : 0u;

    bw_hc_read_kernel<256><<<static_cast<unsigned>(rows), 256, dyn_smem, cs>>>(
        h->data, bw::make_view(h), w->data, bw::make_view(w),
        down->data, bw::make_view(down), up->data, bw::make_view(up),
        injw ? injw->data : nullptr, bw::make_view(injw),
        x->data, bw::make_view(x),
        inj ? inj->data : nullptr, bw::make_view(inj),
        q ? q->data : nullptr, bw::make_view(q),
        sc ? sc->data : nullptr, bw::make_view(sc),
        rq ? rq->data : nullptr, bw::make_view(rq),
        rsc ? rsc->data : nullptr, bw::make_view(rsc),
        rows, n, hc, lr, eps, wadd, g, rg, cache_n_smem);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_mhc_pre_or_mix(const RadArgs* a, RadStream s, int is_mix) {
    const RadTensor* h     = rad_arg_in(a, 0);
    const RadTensor* fn    = rad_arg_in(a, 1);
    const RadTensor* scale = rad_arg_in(a, 2);
    const RadTensor* base  = rad_arg_in(a, 3);
    const RadTensor* xp    = rad_arg_in(a, 4);
    const RadTensor* post  = rad_arg_in(a, 5);
    const RadTensor* comb  = rad_arg_in(a, 6);
    if (!h || !fn || !scale || !base || !xp || !post || !comb) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(xp->dtype)) return RAD_E_DTYPE;
    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t hc    = rad_args_geti_or(a, "hc", 0);
    const int64_t iters = rad_args_geti_or(a, "iterations", 0);
    const float   eps   = static_cast<float>(rad_args_getf_or(a, "eps", 0.0));
    const float   heps  = static_cast<float>(rad_args_getf_or(a, "hc_eps", 0.0));
    const int     eps_out = is_mix ? 0 : static_cast<int>(rad_args_geti_or(a, "eps_outside", 0));
    if (n <= 0 || hc < 2 || hc > 8 || iters < 1 || iters > 256 ||
        !std::isfinite(eps) || !std::isfinite(heps) || eps <= 0.0f || heps < 0.0f)
        return RAD_E_SHAPE;
    if (h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h->shape[0], width = hc * n, mix = hc * (hc + 2);
    if (!mhc_is_mat(h, rows, width) || !mhc_is_mat(fn, mix, width) || fn->dtype != RAD_F32 ||
        scale->rank != 1 || scale->dtype != RAD_F32 || rad_tensor_numel(scale) != 3 ||
        base->rank != 1 || base->dtype != RAD_F32 || rad_tensor_numel(base) != mix ||
        !mhc_is_mat(post, rows, hc) || post->dtype != RAD_F32 ||
        !mhc_is_mat(comb, rows, hc * hc) || comb->dtype != RAD_F32)
        return RAD_E_SHAPE;
    if (is_mix) {
        if (!mhc_is_mat(xp, rows, hc) || xp->dtype != RAD_F32) return RAD_E_SHAPE;
    } else {
        if (!mhc_is_mat(xp, rows, n)) return RAD_E_SHAPE;
    }
    bw::drain_stale_error(is_mix ? "bw_mhc_mix" : "bw_mhc_pre");
    bw_mhc_pre_or_mix_kernel<256><<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), fn->data, bw::make_view(fn),
        scale->data, bw::make_view(scale), base->data, bw::make_view(base),
        xp->data, bw::make_view(xp), post->data, bw::make_view(post),
        comb->data, bw::make_view(comb),
        rows, n, hc, iters, eps, heps, eps_out, is_mix);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mhc_pre(const RadArgs* a, RadStream s) { return bw_launch_mhc_pre_or_mix(a, s, 0); }
extern "C" int bw_rad_mhc_mix(const RadArgs* a, RadStream s) { return bw_launch_mhc_pre_or_mix(a, s, 1); }

extern "C" int bw_rad_mhc_pre_partial(const RadArgs* a, RadStream s) {
    const RadTensor* h    = rad_arg_in(a, 0);
    const RadTensor* fn   = rad_arg_in(a, 1);
    const RadTensor* part = rad_arg_in(a, 2);
    if (!h || !fn || !part) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype)) return RAD_E_DTYPE;
    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t hc    = rad_args_geti_or(a, "hc", 0);
    const int64_t chunk = rad_args_geti_or(a, "chunk", 0);
    const int64_t first = rad_args_geti_or(a, "first", -1);
    const int64_t count = rad_args_geti_or(a, "chunks", 0);
    if (n <= 0 || hc < 2 || hc > 8 || chunk <= 0 || (hc * n) % chunk != 0 ||
        first < 0 || count < 1 || count > (hc * n) / chunk || first > (hc * n) / chunk - count)
        return RAD_E_SHAPE;
    if (h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h->shape[0], width = hc * n, mix = hc * (hc + 2), S = mhc_part_stride(hc);
    if (!mhc_is_mat(h, rows, width) || !mhc_is_mat(fn, mix, width) || fn->dtype != RAD_F32 ||
        !mhc_is_mat(part, rows, count * S) || part->dtype != RAD_F32)
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mhc_pre_partial");
    bw_mhc_pre_partial_kernel<256><<<static_cast<unsigned>(rows * count), 256, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), fn->data, bw::make_view(fn),
        part->data, bw::make_view(part), rows, width, mix, S, chunk, first, count);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mhc_pre_finish(const RadArgs* a, RadStream s) {
    const RadTensor* part  = rad_arg_in(a, 0);
    const RadTensor* h     = rad_arg_in(a, 1);
    const RadTensor* scale = rad_arg_in(a, 2);
    const RadTensor* base  = rad_arg_in(a, 3);
    const RadTensor* x     = rad_arg_in(a, 4);
    const RadTensor* post  = rad_arg_in(a, 5);
    const RadTensor* comb  = rad_arg_in(a, 6);
    if (!part || !h || !scale || !base || !x || !post || !comb) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(x->dtype)) return RAD_E_DTYPE;
    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t hc    = rad_args_geti_or(a, "hc", 0);
    const int64_t iters = rad_args_geti_or(a, "iterations", 0);
    const int64_t chunk = rad_args_geti_or(a, "chunk", 0);
    const float   eps   = static_cast<float>(rad_args_getf_or(a, "eps", 0.0));
    const float   heps  = static_cast<float>(rad_args_getf_or(a, "hc_eps", 0.0));
    const int     eps_out = static_cast<int>(rad_args_geti_or(a, "eps_outside", 0));
    if (n <= 0 || hc < 2 || hc > 8 || iters < 1 || iters > 256 || chunk <= 0 || (hc * n) % chunk != 0 ||
        !std::isfinite(eps) || !std::isfinite(heps) || eps <= 0.0f || heps < 0.0f)
        return RAD_E_SHAPE;
    if (h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h->shape[0], width = hc * n, mix = hc * (hc + 2);
    const int64_t S = mhc_part_stride(hc), chunks = width / chunk;
    if (!mhc_is_mat(part, rows, chunks * S) || part->dtype != RAD_F32 ||
        !mhc_is_mat(h, rows, width) || !mhc_is_mat(x, rows, n) ||
        scale->rank != 1 || scale->dtype != RAD_F32 || rad_tensor_numel(scale) != 3 ||
        base->rank != 1 || base->dtype != RAD_F32 || rad_tensor_numel(base) != mix ||
        !mhc_is_mat(post, rows, hc) || post->dtype != RAD_F32 ||
        !mhc_is_mat(comb, rows, hc * hc) || comb->dtype != RAD_F32)
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mhc_pre_finish");
    bw_mhc_pre_finish_kernel<256><<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
        part->data, bw::make_view(part), h->data, bw::make_view(h),
        scale->data, bw::make_view(scale), base->data, bw::make_view(base),
        x->data, bw::make_view(x), post->data, bw::make_view(post),
        comb->data, bw::make_view(comb),
        rows, n, hc, chunks, S, iters, eps, heps, eps_out);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mhc_post(const RadArgs* a, RadStream s) {
    const RadTensor* x    = rad_arg_in(a, 0);
    const RadTensor* h    = rad_arg_in(a, 1);
    const RadTensor* post = rad_arg_in(a, 2);
    const RadTensor* comb = rad_arg_in(a, 3);
    const RadTensor* out  = rad_arg_in(a, 4);
    if (!x || !h || !post || !comb || !out) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(h->dtype) || !bw::is_float_dt(out->dtype))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", 0), hc = rad_args_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || x->rank != 2 || x->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = x->shape[0];
    if (!mhc_is_mat(x, rows, n) || !mhc_is_mat(h, rows, hc * n) || !mhc_is_mat(post, rows, hc) ||
        !mhc_is_mat(comb, rows, hc * hc) || !mhc_is_mat(out, rows, hc * n) ||
        out->data == h->data || out->data == x->data ||
        post->dtype != RAD_F32 || comb->dtype != RAD_F32)
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mhc_post");
    const unsigned grid = static_cast<unsigned>((rows * hc * n + 255) / 256);
    bw_mhc_post_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), h->data, bw::make_view(h),
        post->data, bw::make_view(post), comb->data, bw::make_view(comb),
        out->data, bw::make_view(out), rows, n, hc);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mhc_contract(const RadArgs* a, RadStream s) {
    const RadTensor* h = rad_arg_in(a, 0);
    const RadTensor* x = rad_arg_in(a, 1);
    if (!h || !x) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(x->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", 0), hc = rad_args_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h->shape[0];
    if (!mhc_is_mat(h, rows, hc * n) || !mhc_is_mat(x, rows, n)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mhc_contract");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_mhc_contract_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), x->data, bw::make_view(x), rows, n, hc);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mhc_collapse(const RadArgs* a, RadStream s) {
    const RadTensor* h   = rad_arg_in(a, 0);
    const RadTensor* pre = rad_arg_in(a, 1);
    const RadTensor* x   = rad_arg_in(a, 2);
    if (!h || !pre || !x) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(x->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", 0), hc = rad_args_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h->shape[0];
    if (!mhc_is_mat(h, rows, hc * n) || !mhc_is_mat(pre, rows, hc) || pre->dtype != RAD_F32 ||
        !mhc_is_mat(x, rows, n))
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mhc_collapse");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_mhc_collapse_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), pre->data, bw::make_view(pre),
        x->data, bw::make_view(x), rows, n, hc);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mhc_head(const RadArgs* a, RadStream s) {
    const RadTensor* h     = rad_arg_in(a, 0);
    const RadTensor* fn    = rad_arg_in(a, 1);
    const RadTensor* scale = rad_arg_in(a, 2);
    const RadTensor* base  = rad_arg_in(a, 3);
    const RadTensor* x     = rad_arg_in(a, 4);
    if (!h || !fn || !scale || !base || !x) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(x->dtype)) return RAD_E_DTYPE;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 0.0));
    const float heps = static_cast<float>(rad_args_getf_or(a, "hc_eps", 0.0));
    const int eps_out = static_cast<int>(rad_args_geti_or(a, "eps_outside", 1));
    if (n <= 0 || hc < 2 || hc > 8 || !std::isfinite(eps) || !std::isfinite(heps) ||
        eps <= 0.0f || heps < 0.0f || h->rank != 2 || h->shape[0] < 1)
        return RAD_E_SHAPE;
    const int64_t rows = h->shape[0], width = hc * n;
    if (!mhc_is_mat(h, rows, width) || !mhc_is_mat(fn, hc, width) || fn->dtype != RAD_F32 ||
        scale->rank != 1 || scale->dtype != RAD_F32 || rad_tensor_numel(scale) != hc ||
        base->rank != 1 || base->dtype != RAD_F32 || rad_tensor_numel(base) != hc ||
        !mhc_is_mat(x, rows, n))
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mhc_head");
    bw_mhc_head_kernel<256><<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), fn->data, bw::make_view(fn),
        scale->data, bw::make_view(scale), base->data, bw::make_view(base),
        x->data, bw::make_view(x), rows, n, hc, eps, heps, eps_out);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_stream_gate_add(const RadArgs* a, RadStream s) {
    const RadTensor* h    = rad_arg_in(a, 0);
    const RadTensor* k    = rad_arg_in(a, 1);
    const RadTensor* v    = rad_arg_in(a, 2);
    const RadTensor* w    = rad_arg_in(a, 3);
    const RadTensor* out  = rad_arg_in(a, 4);
    const RadTensor* mask = (a && a->n_t > 5) ? rad_arg_in(a, 5) : nullptr;
    if (!h || !k || !v || !w || !out) return RAD_E_INVAL;
    if (!bw::is_float_dt(h->dtype) || !bw::is_float_dt(k->dtype) ||
        !bw::is_float_dt(v->dtype) || !bw::is_float_dt(out->dtype))
        return RAD_E_DTYPE;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", -1.0));
    const float ge   = static_cast<float>(rad_args_getf_or(a, "gate_eps", -1.0));
    if (n < 1 || hc < 1 || hc > 16 || !(eps >= 0.0f) || !(ge >= 0.0f) ||
        h->rank != 2 || h->shape[0] < 1)
        return RAD_E_SHAPE;
    const int64_t rows = h->shape[0];
    if (!mhc_is_mat(h, rows, hc * n) || !mhc_is_mat(k, rows, hc * n) ||
        !mhc_is_mat(v, rows, n) || rad_tensor_numel(w) != hc * n || w->dtype != RAD_F32 ||
        !mhc_is_mat(out, rows, hc * n))
        return RAD_E_SHAPE;
    if (mask) {
        if (!bw::is_int_or_mask_dt(mask->dtype)) return RAD_E_DTYPE;
        if (rad_tensor_numel(mask) < rows) return RAD_E_SHAPE;
    }
    bw::drain_stale_error("bw_stream_gate_add");
    bw_stream_gate_add_kernel<256><<<static_cast<unsigned>(rows * hc), 256, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), k->data, bw::make_view(k),
        v->data, bw::make_view(v), w->data, bw::make_view(w),
        out->data, bw::make_view(out),
        mask ? mask->data : nullptr, bw::make_view(mask),
        rows, n, hc, eps, ge);
    return bw::check_cuda(cudaGetLastError());
}
