/* bw_norm.cu -- RMSNorm, fused RMSNorm+Add, and LayerNorm CUDA kernels for Blackwell sm_120.
 *
 * Numeric contract:
 *   - f32 accumulation across the row (WAR-safe warp + block reduction in f32).
 *   - Per-operand dtypes (`x->dtype`, `w->dtype`, `b->dtype`, `res->dtype`, `y->dtype`) so F32
 *     norm weights paired with BF16/F16 activations are read accurately.
 *   - Exact libref `rowoff` / `laststride` addressing supporting rank-2 per-head norms
 *     (`[T, H*d]` with `n = d`) and strided rank-3 QKV slices (`[T, H, d]`).
 *   - For `rmsnorm_add`: variance is taken from unrounded f32 sum `x + residual`, `residual_out`
 *     stores narrowed `x + residual`, and the normalized multiply reads the narrowed `residual_out`.
 */
#include "bw_common.cuh"

#include <cmath>
#include <type_traits>

namespace {

/* Explicitly zero-padded config struct for fused RMSNorm+INT8 kernels (CUDA Graph tape_diff). */
struct BwRmsQuantI8Cfg {
    int64_t  rows;
    int64_t  n;
    float    eps;
    float    wadd;
    uint32_t has_res;
    uint32_t has_wpost;
    uint32_t has_scalar;
    uint32_t has_ob;
};
static_assert(sizeof(BwRmsQuantI8Cfg) == 40,
              "BwRmsQuantI8Cfg must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwRmsQuantI8Cfg>::value,
              "BwRmsQuantI8Cfg must be trivially copyable");

__device__ __forceinline__ float bw_norm_warp_max_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ int8_t bw_f32_to_i8_clamp(float v, float lo, float hi) {
    const float r = isnan(v) ? 0.0f : rintf(v);
    float c = r;
    if (c > hi) c = hi;
    if (c < lo) c = lo;
    return static_cast<int8_t>(static_cast<int>(c));
}

__device__ __forceinline__ uint32_t bw_pack_i8x4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = static_cast<uint8_t>(bw_f32_to_i8_clamp(a * inv, -127.0f, 127.0f));
    const uint32_t b1 = static_cast<uint8_t>(bw_f32_to_i8_clamp(b * inv, -127.0f, 127.0f));
    const uint32_t b2 = static_cast<uint8_t>(bw_f32_to_i8_clamp(c * inv, -127.0f, 127.0f));
    const uint32_t b3 = static_cast<uint8_t>(bw_f32_to_i8_clamp(d * inv, -127.0f, 127.0f));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/* 1-warp-per-row RMSNorm fast path (4 warps / 128 threads = 4 rows/CTA, 0 SMEM, 0 barriers)
 * for per-head norms (n <= 256, e.g., head_dim = 64/128/256). */
__global__ void bw_rmsnorm_warp_kernel(const void* x, bw::TensorView xv,
                                       const void* w, bw::TensorView wv,
                                       void* y, bw::TensorView yv,
                                       int64_t rows, int64_t n,
                                       float eps, float wadd, float mult) {
    const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const int64_t xs = bw::laststride(xv);
    const int64_t ys = bw::laststride(yv);
    const int64_t ws = w ? bw::laststride(wv) : 1;

    float ss = 0.0f;
    for (int64_t i = lane; i < n; i += 32) {
        const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
        ss += v * v;
    }
    const float mean_sq = bw::warp_sum_f32(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (int64_t i = lane; i < n; i += 32) {
        const float xval = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = w ? (bw::ld_dt(wv.dtype, w, i * ws) + wadd) : 1.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, xval * inv_rms * gval * mult);
    }
}

template <int kThreads>
__global__ void bw_rmsnorm_kernel(const void* x, bw::TensorView xv,
                                  const void* w, bw::TensorView wv,
                                  void* y, bw::TensorView yv,
                                  int64_t rows, int64_t n,
                                  float eps, float wadd, float mult) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const int64_t xs = bw::laststride(xv);
    const int64_t ys = bw::laststride(yv);
    const int64_t ws = w ? bw::laststride(wv) : 1;

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
        ss += v * v;
    }
    const float mean_sq = bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float xval = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = w ? (bw::ld_dt(wv.dtype, w, i * ws) + wadd) : 1.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, xval * inv_rms * gval * mult);
    }
}

template <int kThreads>
__global__ void bw_rmsnorm_add_kernel(const void* x, bw::TensorView xv,
                                      const void* res, bw::TensorView rv,
                                      const void* w, bw::TensorView wv,
                                      void* y, bw::TensorView yv,
                                      void* res_out, bw::TensorView rov,
                                      int64_t rows, int64_t n,
                                      float eps, float wadd) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb  = bw::rowoff(xv, r, n);
    const int64_t rb  = bw::rowoff(rv, r, n);
    const int64_t yb  = bw::rowoff(yv, r, n);
    const int64_t rob = bw::rowoff(rov, r, n);
    const int64_t xs  = bw::laststride(xv);
    const int64_t rs  = bw::laststride(rv);
    const int64_t ys  = bw::laststride(yv);
    const int64_t ros = bw::laststride(rov);
    const int64_t ws  = bw::laststride(wv);

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float sum = bw::ld_dt(xv.dtype, x, xb + i * xs)
                        + bw::ld_dt(rv.dtype, res, rb + i * rs);
        ss += sum * sum;
        bw::st_dt(rov.dtype, res_out, rob + i * ros, sum);
    }
    const float mean_sq = bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float rval = bw::ld_dt(rov.dtype, res_out, rob + i * ros);
        const float gval = bw::ld_dt(wv.dtype, w, i * ws) + wadd;
        bw::st_dt(yv.dtype, y, yb + i * ys, rval * inv_rms * gval);
    }
}

template <int kThreads>
__global__ void bw_layernorm_kernel(const void* x, bw::TensorView xv,
                                    const void* w, bw::TensorView wv,
                                    const void* b, bw::TensorView bv,
                                    void* y, bw::TensorView yv,
                                    int64_t rows, int64_t n, float eps) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const int64_t xs = bw::laststride(xv);
    const int64_t ys = bw::laststride(yv);
    const int64_t ws = bw::laststride(wv);
    const int64_t bs = b ? bw::laststride(bv) : 1;

    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads)
        sum += bw::ld_dt(xv.dtype, x, xb + i * xs);
    const float mean = bw::block_sum_f32<kThreads>(sum) / static_cast<float>(n);

    float var_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float d = bw::ld_dt(xv.dtype, x, xb + i * xs) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(bw::block_sum_f32<kThreads>(var_sum) / static_cast<float>(n) + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float xval = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = bw::ld_dt(wv.dtype, w, i * ws);
        const float bval = b ? bw::ld_dt(bv.dtype, b, i * bs) : 0.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, (xval - mean) * inv_std * gval + bval);
    }
}

/* Fused [post-norm(x; w_post) -> residual add -> scalar ->] RMSNorm(w) -> per-row i8_step_pos INT8.
 * Matches libr4d/r4d_rmsnorm_quant_i8.hip rounding at every BF16 junction boundary. */
template <int kThreads>
__global__ void bw_rmsnorm_quant_i8_kernel(
    const void* x, bw::TensorView xv,
    void* res, bw::TensorView rv,
    const void* w, bw::TensorView wv,
    const void* wp, bw::TensorView wpv,
    const void* scl, bw::TensorView sclv,
    void* q, bw::TensorView qv,
    void* sc_out, bw::TensorView sv,
    void* ob, bw::TensorView obv,
    BwRmsQuantI8Cfg cfg, uint32_t use_smem) {
    extern __shared__ uint16_t ybuf[];
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= cfg.rows) return;

    const int64_t n   = cfg.n;
    const int64_t xb  = bw::rowoff(xv, r, n),  xs  = bw::laststride(xv);
    const int64_t rb  = cfg.has_res ? bw::rowoff(rv, r, n) : 0;
    const int64_t rs  = cfg.has_res ? bw::laststride(rv)   : 1;
    const int64_t ws  = bw::laststride(wv);
    const int64_t wps = cfg.has_wpost ? bw::laststride(wpv) : 1;
    const int64_t qb  = bw::rowoff(qv, r, n),  qs  = bw::laststride(qv);
    const int64_t obb = cfg.has_ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = cfg.has_ob ? bw::laststride(obv)   : 1;

    /* Optional post-norm over branch output x (before residual add). */
    float s1 = 1.0f;
    if (cfg.has_wpost) {
        float ss1 = 0.0f;
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const float xv_i = bw::ld_dt(xv.dtype, x, xb + i * xs);
            ss1 += xv_i * xv_i;
        }
        const float tot1 = bw::block_sum_f32<kThreads>(ss1);
        s1 = rsqrtf(tot1 / static_cast<float>(n) + cfg.eps);
    }

    const float scl_val = cfg.has_scalar ? bw::ld_dt(sclv.dtype, scl, 0) : 1.0f;

    /* Pass 1: optional post-norm + residual add + scalar (narrowed to bf16), plus norm variance. */
    float ss2 = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
        if (cfg.has_res) {
            if (cfg.has_wpost) {
                const float g1 = bw::ld_dt(wpv.dtype, wp, i * wps) + cfg.wadd;
                v = bw::bf16_to_f32(bw::f32_to_bf16(v * s1 * g1));
            }
            const float rv_i = bw::ld_dt(rv.dtype, res, rb + i * rs);
            v = bw::bf16_to_f32(bw::f32_to_bf16(rv_i + v));
            if (cfg.has_scalar) {
                v = bw::bf16_to_f32(bw::f32_to_bf16(v * scl_val));
            }
            bw::st_dt(rv.dtype, res, rb + i * rs, v);
            v = bw::ld_dt(rv.dtype, res, rb + i * rs);
        }
        ss2 += v * v;
    }
    const float tot2 = bw::block_sum_f32<kThreads>(ss2);
    const float s2   = rsqrtf(tot2 / static_cast<float>(n) + cfg.eps);

    /* Pass 2: RMSNorm -> bf16 + row absmax (stage in SMEM when n fits). */
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float src_v = cfg.has_res ? bw::ld_dt(rv.dtype, res, rb + i * rs)
                                        : bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float g2 = bw::ld_dt(wv.dtype, w, i * ws) + cfg.wadd;
        const uint16_t h = bw::f32_to_bf16(src_v * s2 * g2);
        const float yf = bw::bf16_to_f32(h);
        if (use_smem) ybuf[i] = h;
        const float av = fabsf(yf);
        if (av > amax) amax = av;
    }
    const float mx = bw::block_max_f32<kThreads>(amax);
    const float sc = fmaxf(mx, 1e-8f) / 127.0f;
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, 1), sc);
    }

    /* Pass 3: write i8_step_pos codes (and optional out_bf16 after barrier so aliasing is safe). */
    if (use_smem) {
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            if (cfg.has_ob) {
                bw::st_dt(obv.dtype, ob, obb + i * obs, bw::bf16_to_f32(ybuf[i]));
            }
            const int64_t src_idx = bw_math::i8_step_pos(i);
            const float yf = bw::bf16_to_f32(ybuf[src_idx]);
            static_cast<int8_t*>(q)[qb + i * qs] = bw_f32_to_i8_clamp(yf * inv, -128.0f, 127.0f);
        }
    } else {
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const int64_t src_idx = bw_math::i8_step_pos(i);
            const float src_v = cfg.has_res ? bw::ld_dt(rv.dtype, res, rb + src_idx * rs)
                                            : bw::ld_dt(xv.dtype, x, xb + src_idx * xs);
            const float g2 = bw::ld_dt(wv.dtype, w, src_idx * ws) + cfg.wadd;
            const float yf = bw::bf16_to_f32(bw::f32_to_bf16(src_v * s2 * g2));
            static_cast<int8_t*>(q)[qb + i * qs] = bw_f32_to_i8_clamp(yf * inv, -128.0f, 127.0f);
        }
        if (cfg.has_ob) {
            __syncthreads();
            for (int64_t i = threadIdx.x; i < n; i += kThreads) {
                const float src_v = cfg.has_res ? bw::ld_dt(rv.dtype, res, rb + i * rs)
                                                : bw::ld_dt(xv.dtype, x, xb + i * xs);
                const float g2 = bw::ld_dt(wv.dtype, w, i * ws) + cfg.wadd;
                const float yf = bw::bf16_to_f32(bw::f32_to_bf16(src_v * s2 * g2));
                bw::st_dt(obv.dtype, ob, obb + i * obs, yf);
            }
        }
    }
}

/* Fused [post-norm -> residual add -> scalar ->] RMSNorm -> per-128 group row-major INT8.
 * Zero shared memory in Pass 2: each warp owns disjoint 128-column groups (4 cols/lane), so
 * out_bf16 aliasing x or residual is 100% race-free with packed 4-byte INT8 stores. */
template <int kThreads>
__global__ void bw_rmsnorm_quant_i8g_kernel(
    const void* x, bw::TensorView xv,
    void* res, bw::TensorView rv,
    const void* w, bw::TensorView wv,
    const void* wp, bw::TensorView wpv,
    const void* scl, bw::TensorView sclv,
    void* q, bw::TensorView qv,
    void* sc_out, bw::TensorView sv,
    void* ob, bw::TensorView obv,
    BwRmsQuantI8Cfg cfg) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= cfg.rows) return;

    const int64_t n    = cfg.n;
    const int64_t ngrp = n / 128;
    const int64_t xb   = bw::rowoff(xv, r, n),     xs  = bw::laststride(xv);
    const int64_t rb   = cfg.has_res ? bw::rowoff(rv, r, n) : 0;
    const int64_t rs   = cfg.has_res ? bw::laststride(rv)   : 1;
    const int64_t ws   = bw::laststride(wv);
    const int64_t wps  = cfg.has_wpost ? bw::laststride(wpv) : 1;
    const int64_t qb   = bw::rowoff(qv, r, n),     qs  = bw::laststride(qv);
    const int64_t sb   = bw::rowoff(sv, r, ngrp),  ss  = bw::laststride(sv);
    const int64_t obb  = cfg.has_ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs  = cfg.has_ob ? bw::laststride(obv)   : 1;

    float s1 = 1.0f;
    if (cfg.has_wpost) {
        float ss1 = 0.0f;
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const float xv_i = bw::ld_dt(xv.dtype, x, xb + i * xs);
            ss1 += xv_i * xv_i;
        }
        const float tot1 = bw::block_sum_f32<kThreads>(ss1);
        s1 = rsqrtf(tot1 / static_cast<float>(n) + cfg.eps);
    }

    const float scl_val = cfg.has_scalar ? bw::ld_dt(sclv.dtype, scl, 0) : 1.0f;

    float ss2 = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
        if (cfg.has_res) {
            if (cfg.has_wpost) {
                const float g1 = bw::ld_dt(wpv.dtype, wp, i * wps) + cfg.wadd;
                v = bw::bf16_to_f32(bw::f32_to_bf16(v * s1 * g1));
            }
            const float rv_i = bw::ld_dt(rv.dtype, res, rb + i * rs);
            v = bw::bf16_to_f32(bw::f32_to_bf16(rv_i + v));
            if (cfg.has_scalar) {
                v = bw::bf16_to_f32(bw::f32_to_bf16(v * scl_val));
            }
            bw::st_dt(rv.dtype, res, rb + i * rs, v);
            v = bw::ld_dt(rv.dtype, res, rb + i * rs);
        }
        ss2 += v * v;
    }
    const float tot2 = bw::block_sum_f32<kThreads>(ss2);
    const float s2   = rsqrtf(tot2 / static_cast<float>(n) + cfg.eps);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool q_packed4 = (qs == 1) && (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb)) & 3u) == 0u);

    for (int64_t gi = wid; gi < ngrp; gi += (kThreads >> 5)) {
        const int64_t c0 = gi * 128 + lane * 4;
        float reg[4];
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t c = c0 + j;
            const float src_v = cfg.has_res ? bw::ld_dt(rv.dtype, res, rb + c * rs)
                                            : bw::ld_dt(xv.dtype, x, xb + c * xs);
            const float g2 = bw::ld_dt(wv.dtype, w, c * ws) + cfg.wadd;
            const float yf = bw::bf16_to_f32(bw::f32_to_bf16(src_v * s2 * g2));
            reg[j] = yf;
            const float av = fabsf(yf);
            if (av > am) am = av;
        }
        const float mx  = bw_norm_warp_max_f32(am);
        const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        if (cfg.has_ob) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
            }
        }
        if (q_packed4) {
            *reinterpret_cast<uint32_t*>(static_cast<int8_t*>(q) + qb + c0) =
                bw_pack_i8x4(reg[0], reg[1], reg[2], reg[3], inv);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                static_cast<int8_t*>(q)[qb + (c0 + j) * qs] =
                    bw_f32_to_i8_clamp(reg[j] * inv, -127.0f, 127.0f);
            }
        }
        if (lane == 0) {
            bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
        }
    }
}

}  /* namespace */

extern "C" int bw_rad_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);  /* optional */
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype) || (w && !bw::is_float_dt(w->dtype)))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n) return RAD_E_SHAPE;
    if (w && rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const float mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return RAD_E_INVAL;
    if (!w && wadd != 0.0f) return RAD_E_INVAL;
    bw::drain_stale_error("bw_rmsnorm");
    if (n <= 256) {
        const unsigned grid = static_cast<unsigned>((rows * 32 + 127) / 128);
        bw_rmsnorm_warp_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            w ? w->data : nullptr, bw::make_view(w),
            y->data, bw::make_view(y),
            rows, n, eps, wadd, mult);
    } else {
        constexpr int kT = 256;
        bw_rmsnorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            w ? w->data : nullptr, bw::make_view(w),
            y->data, bw::make_view(y),
            rows, n, eps, wadd, mult);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_add(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* res = rad_arg_in(a, 1);
    const RadTensor* w   = rad_arg_in(a, 2);
    const RadTensor* y   = rad_arg_in(a, 3);
    const RadTensor* ro  = rad_arg_in(a, 4);
    if (!x || !res || !w || !y || !ro) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(res->dtype) || !bw::is_float_dt(w->dtype) ||
        !bw::is_float_dt(y->dtype) || !bw::is_float_dt(ro->dtype))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n ||
        rad_tensor_numel(res) < rows * n || rad_tensor_numel(ro) < rows * n ||
        rad_tensor_numel(w) < n)
        return RAD_E_SHAPE;
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd)) return RAD_E_INVAL;
    bw::drain_stale_error("bw_rmsnorm_add");
    constexpr int kT = 256;
    bw_rmsnorm_add_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x),
        res->data, bw::make_view(res),
        w->data, bw::make_view(w),
        y->data, bw::make_view(y),
        ro->data, bw::make_view(ro),
        rows, n, eps, wadd);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_layernorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);
    const RadTensor* b = rad_arg_in(a, 2);  /* optional */
    const RadTensor* y = rad_arg_in(a, 3);
    if (!x || !w || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(w->dtype) || !bw::is_float_dt(y->dtype) ||
        (b && !bw::is_float_dt(b->dtype)))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n || rad_tensor_numel(w) < n)
        return RAD_E_SHAPE;
    if (b && rad_tensor_numel(b) < n) return RAD_E_SHAPE;
    const float eps = static_cast<float>(rad_args_getf_or(a, "eps", 1e-5));
    if (!std::isfinite(eps) || eps < 0.0f) return RAD_E_INVAL;
    bw::drain_stale_error("bw_layernorm");
    constexpr int kT = 256;
    bw_layernorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x),
        w->data, bw::make_view(w),
        b ? b->data : nullptr, bw::make_view(b),
        y->data, bw::make_view(y),
        rows, n, eps);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_p(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n) return RAD_E_SHAPE;
    const float eps = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    if (!std::isfinite(eps) || eps < 0.0f) return RAD_E_INVAL;
    bw::drain_stale_error("bw_rmsnorm_p");
    if (n <= 256) {
        const unsigned grid = static_cast<unsigned>((rows * 32 + 127) / 128);
        bw_rmsnorm_warp_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            nullptr, bw::TensorView{},
            y->data, bw::make_view(y),
            rows, n, eps, 0.0f, 1.0f);
    } else {
        constexpr int kT = 256;
        bw_rmsnorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            nullptr, bw::TensorView{},
            y->data, bw::make_view(y),
            rows, n, eps, 0.0f, 1.0f);
    }
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_rmsnorm_quant_i8(const RadArgs* a, RadStream s, bool grouped) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* res = rad_arg_in(a, 1);                          /* optional */
    const RadTensor* w   = rad_arg_in(a, 2);
    const RadTensor* q   = rad_arg_in(a, 3);
    const RadTensor* sc  = rad_arg_in(a, 4);
    const RadTensor* ob  = (a->n_t > 5) ? rad_arg_in(a, 5) : nullptr; /* optional */
    const RadTensor* wp  = (a->n_t > 6) ? rad_arg_in(a, 6) : nullptr; /* optional */
    const RadTensor* scl = (a->n_t > 7) ? rad_arg_in(a, 7) : nullptr; /* optional */
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if ((wp || scl) && !res) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(w->dtype) ||
        !bw::is_float_dt(sc->dtype) || q->dtype != RAD_I8)
        return RAD_E_DTYPE;
    if (res && !bw::is_float_dt(res->dtype)) return RAD_E_DTYPE;
    if (ob  && !bw::is_float_dt(ob->dtype))  return RAD_E_DTYPE;
    if (wp  && !bw::is_float_dt(wp->dtype))  return RAD_E_DTYPE;
    if (scl && !bw::is_float_dt(scl->dtype)) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(q));
    if (n <= 0 || (n % 16) != 0 || (grouped && (n % 128) != 0)) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(q, n);
    if (rows <= 0 || rad_tensor_numel(x) < rows * n || rad_tensor_numel(w) < n)
        return RAD_E_SHAPE;
    const int64_t ngrp = grouped ? (n / 128) : 1;
    if (rad_tensor_numel(sc) < rows * ngrp) return RAD_E_SHAPE;
    if (res && rad_tensor_numel(res) < rows * n) return RAD_E_SHAPE;
    if (ob  && rad_tensor_numel(ob)  < rows * n) return RAD_E_SHAPE;
    if (wp  && rad_tensor_numel(wp)  < n)        return RAD_E_SHAPE;
    if (scl && rad_tensor_numel(scl) < 1)        return RAD_E_SHAPE;

    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd)) return RAD_E_INVAL;

    BwRmsQuantI8Cfg cfg {};
    cfg.rows       = rows;
    cfg.n          = n;
    cfg.eps        = eps;
    cfg.wadd       = wadd;
    cfg.has_res    = res ? 1u : 0u;
    cfg.has_wpost  = wp  ? 1u : 0u;
    cfg.has_scalar = scl ? 1u : 0u;
    cfg.has_ob     = ob  ? 1u : 0u;

    bw::drain_stale_error(grouped ? "bw_rmsnorm_quant_i8g" : "bw_rmsnorm_quant_i8");
    if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;
    constexpr int kT = 256;
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (grouped) {
        bw_rmsnorm_quant_i8g_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, cs>>>(
            x->data, bw::make_view(x),
            res ? res->data : nullptr, bw::make_view(res),
            w->data, bw::make_view(w),
            wp ? wp->data : nullptr, bw::make_view(wp),
            scl ? scl->data : nullptr, bw::make_view(scl),
            q->data, bw::make_view(q),
            sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob),
            cfg);
    } else {
        /* Cap dynamic SMEM at 48,128 B (n <= 24064) so dynamic + 64 B static stays < 48 KiB default. */
        const uint32_t use_smem = (n <= 24064) ? 1u : 0u;
        const size_t smem = use_smem ? static_cast<size_t>(n) * sizeof(uint16_t) : 0u;
        bw_rmsnorm_quant_i8_kernel<kT><<<static_cast<unsigned>(rows), kT, smem, cs>>>(
            x->data, bw::make_view(x),
            res ? res->data : nullptr, bw::make_view(res),
            w->data, bw::make_view(w),
            wp ? wp->data : nullptr, bw::make_view(wp),
            scl ? scl->data : nullptr, bw::make_view(scl),
            q->data, bw::make_view(q),
            sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob),
            cfg, use_smem);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_quant_i8(const RadArgs* a, RadStream s) {
    return bw_launch_rmsnorm_quant_i8(a, s, false);
}

extern "C" int bw_rad_rmsnorm_quant_i8g(const RadArgs* a, RadStream s) {
    return bw_launch_rmsnorm_quant_i8(a, s, true);
}
