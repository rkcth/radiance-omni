/* bw_ml5.cu -- NemoChonk / MistralLarge5 Blackwell (sm_120) CUDA kernels:
 *   - sub_i32                      (int32 vector minus device scalar)
 *   - add_rmsnorm                  (fused in-place residual add + RMSNorm over rounded sum)
 *   - relu2_clamped                (tanh-clamped squared ReLU with optional pre-square rounding)
 *   - relu2_clamped_quant_fp8      (fused relu2_clamped + per-group E4M3/ue8m0/I8 quant + active_rows)
 *   - relu2_clamped_had_quant_i8g  (fused relu2_clamped + FWHT-128 + per-group int8 quant)
 *   - wres_read                    (NemoChonk wide-residual read port)
 *   - wres_write                   (NemoChonk wide-residual write port with retention + optional u2)
 *   - wres_read_had_quant_i8g      (fused wide-residual read + RMSNorm + FWHT-128 + int8 quant)
 *   - gdp_gate_norm_had_quant_i8g  (fused Mamba-2 SiLU gate + per-head RMSNorm + FWHT-128 + int8)
 *   - gdp_update                   (Gated DeltaProduct recurrent update: prefill/verify, per_candidate/anchor,
 *                                   optional fused conv + [a|b] proj + gated RMSNorm + FWHT-128 int8)
 *   - gdp_chunk                    (Gated DeltaProduct prefill recurrence)
 *
 * All kernels are 100% CUDA-Graph safe (zero device allocations or host syncs inside execute)
 * and structured for 0 B local stack / 0 B register spills on sm_120.
 */
#include "bw_common.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

constexpr int64_t kWresMaxStreams = 8;
constexpr int64_t kGdpMaxDim      = 128;
constexpr int64_t kGdpMaxN        = 4;
constexpr int     kGdpThreads     = 128;

__device__ __forceinline__ float ml5_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ml5_silu(float x) {
    return x * ml5_sigmoid(x);
}

__device__ __forceinline__ float ml5_softplus20(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float ml5_relu2_clamped_val(float v, float limit, int rnd, uint32_t ydt) {
    float t = limit * tanhf(v / limit);
    if (rnd) t = bw::round_dt(ydt, t);
    if (!(t >= 0.0f) && !isnan(t)) t = 0.0f;
    return t * t;
}

__device__ __forceinline__ void ml5_fwht128_warp(float v[4], int lane) {
    {
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[1] = a1 + a3;
        v[2] = a0 - a2; v[3] = a1 - a3;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
}

__device__ __forceinline__ void ml5_i8_scale_inv(float amax, float* out_sc, float* out_inv) {
    float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (!isfinite(sc) || !isfinite(inv)) {
        sc  = 1.0f;
        inv = 0.0f;
    }
    *out_sc  = sc;
    *out_inv = inv;
}

__device__ __forceinline__ int8_t ml5_quant_i8(float x, float inv) {
    const float c = x * inv;
    if (isnan(c)) return 0;
    if (c >= 127.0f)  return 127;
    if (c <= -127.0f) return -127;
    return static_cast<int8_t>(rintf(c));
}

__device__ __forceinline__ uint8_t ml5_q8_byte(uint32_t qdt, float c) {
    if (qdt == RAD_I8) {
        float cl = isnan(c) ? 0.0f : c;
        if (cl > 127.0f)  cl = 127.0f;
        if (cl < -127.0f) cl = -127.0f;
        return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rintf(cl))));
    }
    float cl = c;
    if (cl > 448.0f)  cl = 448.0f;
    if (cl < -448.0f) cl = -448.0f;
    return bw::f32_to_fp8e4m3(cl);
}

__device__ __forceinline__ void ml5_st_q8(uint32_t qdt, void* q, int64_t off, float c) {
    if (qdt == RAD_I8) {
        static_cast<int8_t*>(q)[off] = static_cast<int8_t>(ml5_q8_byte(RAD_I8, c));
    } else {
        static_cast<uint8_t*>(q)[off] = ml5_q8_byte(qdt, c);
    }
}

__device__ __forceinline__ float ml5_subwarp8_max_f32(float v) {
    const uint32_t mask = 0xFFu << (threadIdx.x & 24);
    for (int off = 4; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(mask, v, off);
        v = fmaxf(v, o);
    }
    return v;
}

__device__ __forceinline__ float ml5_subwarp16_sum_f32(float v, int lane) {
    const uint32_t mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

/* Zero-padded row descriptor for GDP [T, width] operands (matches libref/ref_gdp.cpp Rows). */
struct GdpRows {
    const void* p;
    int64_t     rs;
    int64_t     es;
    uint32_t    dt;
    uint32_t    pad;

    __device__ __forceinline__ float ld(int64_t row, int64_t col) const {
        return bw::ld_dt(dt, p, row * rs + col * es);
    }
    __device__ __forceinline__ void st(int64_t row, int64_t col, float v) const {
        bw::st_dt(dt, const_cast<void*>(p), row * rs + col * es, v);
    }
};
static_assert(sizeof(GdpRows) == 32, "GdpRows must have zero implicit padding");
static_assert(std::is_trivially_copyable<GdpRows>::value, "GdpRows must be trivially copyable");

static inline bool gdp_rows_of_width(const RadTensor& t, int64_t T, int64_t width, GdpRows* out) {
    if (!t.data || t.rank < 1 || t.rank > static_cast<uint32_t>(RAD_MAX_RANK) || t.shape[0] != T)
        return false;
    int64_t inner = 1;
    for (uint32_t i = 1; i < t.rank; ++i) {
        if (t.shape[i] <= 0 || inner > INT64_MAX / t.shape[i]) return false;
        inner *= t.shape[i];
    }
    if (t.rank == 1) inner = 1;
    if (inner != width) return false;
    const int64_t es = t.stride[t.rank - 1];
    if (es <= 0) return false;
    int64_t span = es;
    for (int i = static_cast<int>(t.rank) - 1; i >= 1; --i) {
        if (t.shape[i] != 1 && t.stride[i] != span) return false;
        if (span > INT64_MAX / t.shape[i]) return false;
        span *= t.shape[i];
    }
    out->p   = t.data;
    out->rs  = (t.rank >= 2) ? t.stride[0] : (width * es);
    out->es  = es;
    out->dt  = t.dtype;
    out->pad = 0;
    return true;
}

/* ================================================================== 1. sub_i32 */

__global__ void bw_sub_i32_kernel(const void* x, bw::TensorView xv,
                                  const void* s, bw::TensorView sv,
                                  void* y, bw::TensorView yv,
                                  int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t s0 = static_cast<uint32_t>(bw::ld_int(sv.dtype, s, bw::offlin(sv, 0)));
    const uint32_t xi = static_cast<uint32_t>(bw::ld_int(xv.dtype, x, bw::offlin(xv, i)));
    const int32_t diff = static_cast<int32_t>(xi - s0);
    bw::st_int(yv.dtype, y, bw::offlin(yv, i), static_cast<int64_t>(diff));
}

/* ================================================================== 2. add_rmsnorm */

/* 1 warp per row for n <= 256: matches bw_rmsnorm_warp_kernel reduction topology in bw_norm.cu. */
__global__ __launch_bounds__(128, 6) void bw_add_rmsnorm_warp_kernel(
    void* x, bw::TensorView xv,
    const void* a, bw::TensorView av,
    const void* w, bw::TensorView wv,
    void* y, bw::TensorView yv,
    int64_t rows, int64_t n,
    float eps, float wadd, float mult) {
    const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t ab = bw::rowoff(av, r, n), as = bw::laststride(av);
    const int64_t yb = bw::rowoff(yv, r, n), ys = bw::laststride(yv);
    const int64_t ws = w ? bw::laststride(wv) : 1;

    float ss = 0.0f;
    for (int64_t i = lane; i < n; i += 32) {
        const float sum = bw::ld_dt(xv.dtype, x, xb + i * xs)
                        + bw::ld_dt(av.dtype, a, ab + i * as);
        const float h = bw::round_dt(xv.dtype, sum);
        bw::st_dt(xv.dtype, x, xb + i * xs, h);
        ss += h * h;
    }
    const float inv_rms = rsqrtf(bw::warp_sum_f32(ss) / static_cast<float>(n) + eps);
    for (int64_t i = lane; i < n; i += 32) {
        const float xv_r = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = w ? (bw::ld_dt(wv.dtype, w, i * ws) + wadd) : 1.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, xv_r * inv_rms * gval * mult);
    }
}

template <int kThreads>
__global__ void bw_add_rmsnorm_kernel(void* x, bw::TensorView xv,
                                      const void* a, bw::TensorView av,
                                      const void* w, bw::TensorView wv,
                                      void* y, bw::TensorView yv,
                                      int64_t rows, int64_t n,
                                      float eps, float wadd, float mult) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t ab = bw::rowoff(av, r, n), as = bw::laststride(av);
    const int64_t yb = bw::rowoff(yv, r, n), ys = bw::laststride(yv);
    const int64_t ws = w ? bw::laststride(wv) : 1;

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float sum = bw::ld_dt(xv.dtype, x, xb + i * xs)
                        + bw::ld_dt(av.dtype, a, ab + i * as);
        const float h = bw::round_dt(xv.dtype, sum);
        bw::st_dt(xv.dtype, x, xb + i * xs, h);
        ss += h * h;
    }
    const float inv_rms = rsqrtf(bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n) + eps);
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float xv_r = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = w ? (bw::ld_dt(wv.dtype, w, i * ws) + wadd) : 1.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, xv_r * inv_rms * gval * mult);
    }
}

/* ================================================================== 3. relu2_clamped */

__global__ void bw_relu2_clamped_kernel(const void* x, bw::TensorView xv,
                                        void* y, bw::TensorView yv,
                                        int64_t rows, int64_t n,
                                        float limit, int rnd) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const float v = bw::ld_dt(xv.dtype, x, xb + c * bw::laststride(xv));
    const float out = ml5_relu2_clamped_val(v, limit, rnd, yv.dtype);
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), out);
}

/* ================================================================== 4. relu2_clamped_quant_fp8 */

/* Fast path for g == 32, n % 32 == 0: 8 lanes/group (4 elems/lane = 32), 16 groups/CTA (128 thr). */
__global__ __launch_bounds__(128, 6) void bw_relu2_clamped_qfp8_g32_kernel(
    const void* x, bw::TensorView xv,
    void* q, bw::TensorView qv,
    void* s, bw::TensorView sv,
    void* ob, bw::TensorView obv,
    const int32_t* active_rows,
    int64_t rows, int64_t n, float limit, int rnd, int ue8m0, float top) {
    const int64_t ngrp   = n >> 5;
    const int64_t gid    = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    const int     sub    = threadIdx.x & 7;
    if (gid >= rows * ngrp) return;
    const int64_t r  = gid / ngrp;
    const int64_t gi = gid % ngrp;
    if (active_rows) {
        const int64_t act = static_cast<int64_t>(active_rows[0]);
        if (act <= 0 || r >= act) return;
    }

    const int64_t xb  = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t sb  = bw::rowoff(sv, r, ngrp), ss = bw::laststride(sv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv) : 1;
    const int64_t c0  = (gi << 5) + (sub << 2);

    const float v0 = bw::bf16_to_f32(bw::f32_to_bf16(
        ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + (c0 + 0) * xs), limit, rnd, RAD_BF16)));
    const float v1 = bw::bf16_to_f32(bw::f32_to_bf16(
        ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + (c0 + 1) * xs), limit, rnd, RAD_BF16)));
    const float v2 = bw::bf16_to_f32(bw::f32_to_bf16(
        ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + (c0 + 2) * xs), limit, rnd, RAD_BF16)));
    const float v3 = bw::bf16_to_f32(bw::f32_to_bf16(
        ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + (c0 + 3) * xs), limit, rnd, RAD_BF16)));

    if (ob) {
        bw::st_dt(obv.dtype, ob, obb + (c0 + 0) * obs, v0);
        bw::st_dt(obv.dtype, ob, obb + (c0 + 1) * obs, v1);
        bw::st_dt(obv.dtype, ob, obb + (c0 + 2) * obs, v2);
        bw::st_dt(obv.dtype, ob, obb + (c0 + 3) * obs, v3);
    }

    /* fmaxf with 0.0f ignores NaN lanes, matching libref/ref_common.h:q8_group. */
    const float lm = fmaxf(0.0f, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float amax = ml5_subwarp8_max_f32(lm);
    float sc = (amax > 0.0f)
        ? (ue8m0 ? bw::ue8m0_ceil(amax * (1.0f / top)) : (amax * (1.0f / top)))
        : 1.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (!isfinite(sc) || !isfinite(inv)) { sc = 1.0f; inv = 0.0f; }

    if (sub == 0) bw::st_dt(sv.dtype, s, sb + gi * ss, sc);
    ml5_st_q8(qv.dtype, q, qb + (c0 + 0) * qs, v0 * inv);
    ml5_st_q8(qv.dtype, q, qb + (c0 + 1) * qs, v1 * inv);
    ml5_st_q8(qv.dtype, q, qb + (c0 + 2) * qs, v2 * inv);
    ml5_st_q8(qv.dtype, q, qb + (c0 + 3) * qs, v3 * inv);
}

/* General fallback for arbitrary group g (1 CTA of 128 threads per (row, group)). */
__global__ __launch_bounds__(128) void bw_relu2_clamped_qfp8_gen_kernel(
    const void* x, bw::TensorView xv,
    void* q, bw::TensorView qv,
    void* s, bw::TensorView sv,
    void* ob, bw::TensorView obv,
    const int32_t* active_rows,
    int64_t rows, int64_t n, int64_t g, int64_t ngrp,
    float limit, int rnd, int ue8m0, float top) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x);
    if (gid >= rows * ngrp) return;
    const int64_t r  = gid / ngrp;
    const int64_t gi = gid % ngrp;
    if (active_rows) {
        const int64_t act = static_cast<int64_t>(active_rows[0]);
        if (act <= 0 || r >= act) return;
    }

    const int64_t k0  = gi * g;
    const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
    const int64_t xb  = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t sb  = bw::rowoff(sv, r, ngrp), ss = bw::laststride(sv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv) : 1;

    float lm = 0.0f;
    for (int64_t c = k0 + threadIdx.x; c < k1; c += 128) {
        const float fv = bw::bf16_to_f32(bw::f32_to_bf16(
            ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + c * xs), limit, rnd, RAD_BF16)));
        lm = fmaxf(lm, fabsf(fv));
    }
    const float amax = bw::block_max_f32<128>(lm);
    float sc = (amax > 0.0f)
        ? (ue8m0 ? bw::ue8m0_ceil(amax * (1.0f / top)) : (amax * (1.0f / top)))
        : 1.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (!isfinite(sc) || !isfinite(inv)) { sc = 1.0f; inv = 0.0f; }

    if (threadIdx.x == 0) bw::st_dt(sv.dtype, s, sb + gi * ss, sc);
    for (int64_t c = k0 + threadIdx.x; c < k1; c += 128) {
        /* Read x before writing ob (safe when ob aliases x) and quantize exact BF16 value. */
        const float fv = bw::bf16_to_f32(bw::f32_to_bf16(
            ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + c * xs), limit, rnd, RAD_BF16)));
        if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, fv);
        ml5_st_q8(qv.dtype, q, qb + c * qs, fv * inv);
    }
}

/* ================================================================== 5. relu2_clamped_had_quant_i8g */

template <int kHalves>
__global__ __launch_bounds__(128, 6) void bw_relu2_clamped_had_i8g_kernel(
    const void* x, bw::TensorView xv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ s, bw::TensorView sv,
    void* ob, bw::TensorView obv,
    int64_t rows, int64_t n, float limit, int rnd) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp = n / kGroup;
    const int64_t gid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (gid >= rows * ngrp) return;

    const int64_t r  = gid / ngrp;
    const int64_t gi = gid % ngrp;
    const int64_t k0 = gi * kGroup;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t sb = bw::rowoff(sv, r, ngrp), ss = bw::laststride(sv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv) : 1;

    float v0[4];
    const int64_t c0 = k0 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float fv = bw::bf16_to_f32(bw::f32_to_bf16(
            ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + (c0 + j) * xs), limit, rnd, RAD_BF16)));
        v0[j] = fv;
        if (ob) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, fv);
    }
    ml5_fwht128_warp(v0, lane);
    float lm = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));

    float v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if constexpr (kHalves == 2) {
        const int64_t c1 = k0 + 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float fv = bw::bf16_to_f32(bw::f32_to_bf16(
                ml5_relu2_clamped_val(bw::ld_dt(xv.dtype, x, xb + (c1 + j) * xs), limit, rnd, RAD_BF16)));
            v1[j] = fv;
            if (ob) bw::st_dt(obv.dtype, ob, obb + (c1 + j) * obs, fv);
        }
        ml5_fwht128_warp(v1, lane);
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
    }

    const float amax = bw::warp_max_f32(lm);
    float sc = 1.0f, inv = 0.0f;
    ml5_i8_scale_inv(amax, &sc, &inv);
    if (lane == 0) bw::st_dt(sv.dtype, s, sb + gi * ss, sc);

#pragma unroll
    for (int j = 0; j < 4; ++j) q[qb + (c0 + j) * qs] = ml5_quant_i8(v0[j], inv);
    if constexpr (kHalves == 2) {
        const int64_t c1 = k0 + 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) q[qb + (c1 + j) * qs] = ml5_quant_i8(v1[j], inv);
    }
}

/* ================================================================== 6. wres_read & wres_write */

__global__ __launch_bounds__(256) void bw_wres_read_kernel(
    const void* __restrict__ s, bw::TensorView sv,
    const void* __restrict__ r, bw::TensorView rv,
    void* __restrict__ y, bw::TensorView yv,
    int64_t rows, int64_t n, int64_t ns) {
    __shared__ float sf[kWresMaxStreams];
    if (threadIdx.x < ns) {
        const float rv_k = bw::ld_dt(rv.dtype, r, static_cast<int64_t>(threadIdx.x) * bw::laststride(rv));
        sf[threadIdx.x] = bw::round_dt(sv.dtype, ml5_sigmoid(rv_k));
    }
    __syncthreads();

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t m  = idx / n;
    const int64_t i  = idx % n;
    const int64_t hn = ns * n;
    const int64_t sb = bw::rowoff(sv, m, hn), ss = bw::laststride(sv);
    const int64_t yb = bw::rowoff(yv, m, n),  ys = bw::laststride(yv);

    float acc = 0.0f;
    for (int64_t k = 0; k < ns; ++k) {
        acc = acc + sf[k] * bw::ld_dt(sv.dtype, s, sb + (k * n + i) * ss);
    }
    bw::st_dt(yv.dtype, y, yb + i * ys, acc);
}

__global__ __launch_bounds__(256) void bw_wres_write_kernel(
    const void* __restrict__ u, bw::TensorView uv,
    const void* __restrict__ u2, bw::TensorView u2v,
    const void* __restrict__ wl, bw::TensorView wlv,
    const void* __restrict__ rl, bw::TensorView rlv,
    void* __restrict__ s, bw::TensorView sv,
    int64_t rows, int64_t n, int64_t ns, float mf) {
    __shared__ float s_beta[kWresMaxStreams];
    __shared__ float s_gamma[kWresMaxStreams];
    if (threadIdx.x < ns) {
        const int64_t k = static_cast<int64_t>(threadIdx.x);
        const float wk = bw::ld_dt(wlv.dtype, wl, k * bw::laststride(wlv));
        const float rk = bw::ld_dt(rlv.dtype, rl, k * bw::laststride(rlv));
        s_beta[k]  = bw::round_dt(sv.dtype, 2.0f * ml5_sigmoid(wk));
        s_gamma[k] = bw::round_dt(sv.dtype, 1.0f - mf * ml5_sigmoid(-rk));
    }
    __syncthreads();

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t m  = idx / n;
    const int64_t i  = idx % n;
    const int64_t hn = ns * n;
    const int64_t ub = bw::rowoff(uv, m, n),  us = bw::laststride(uv);
    const int64_t sb = bw::rowoff(sv, m, hn), ss = bw::laststride(sv);

    float val = bw::ld_dt(uv.dtype, u, ub + i * us);
    if (u2) {
        const int64_t vb = bw::rowoff(u2v, m, n), vs = bw::laststride(u2v);
        val = bw::round_dt(uv.dtype, val + bw::ld_dt(u2v.dtype, u2, vb + i * vs));
    }
    for (int64_t k = 0; k < ns; ++k) {
        const int64_t o = sb + (k * n + i) * ss;
        const float kept = bw::round_dt(sv.dtype, bw::ld_dt(sv.dtype, s, o) * s_gamma[k]);
        const float addv = val * s_beta[k];
        bw::st_dt(sv.dtype, s, o, kept + addv);
    }
}

/* ================================================================== 7. wres_read_had_quant_i8g */

template <int kHalves>
__global__ __launch_bounds__(256) void bw_wres_read_had_i8g_kernel(
    const void* __restrict__ st, bw::TensorView stv,
    const void* __restrict__ rl, bw::TensorView rlv,
    const void* __restrict__ w, bw::TensorView wv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ sc_out, bw::TensorView scv,
    void* __restrict__ ob, bw::TensorView obv,
    int64_t rows, int64_t n, int64_t ns, float eps, float wadd) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    __shared__ float sf[kWresMaxStreams];
    if (threadIdx.x < ns) {
        const float rv_k = bw::ld_dt(rlv.dtype, rl, static_cast<int64_t>(threadIdx.x) * bw::laststride(rlv));
        sf[threadIdx.x] = bw::round_dt(stv.dtype, ml5_sigmoid(rv_k));
    }
    __syncthreads();

    const int64_t hn   = ns * n;
    const int64_t ngrp = n / kGroup;
    const int64_t sb   = bw::rowoff(stv, r, hn), ss = bw::laststride(stv);
    const int64_t ws   = bw::laststride(wv);
    const int64_t qb   = bw::rowoff(qv, r, n),   qs = bw::laststride(qv);
    const int64_t scb  = bw::rowoff(scv, r, ngrp), scs = bw::laststride(scv);
    const int64_t obb  = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs  = ob ? bw::laststride(obv) : 1;

    double ss2 = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += 256) {
        float acc = 0.0f;
        for (int64_t k = 0; k < ns; ++k)
            acc = acc + sf[k] * bw::ld_dt(stv.dtype, st, sb + (k * n + i) * ss);
        const float x = bw::round_dt(stv.dtype, acc);
        ss2 += static_cast<double>(x) * static_cast<double>(x);
    }
    const double sum_ss2 = bw::block_sum_f64<256>(ss2);
    const float  rs      = 1.0f / sqrtf(static_cast<float>(sum_ss2 / static_cast<double>(n)) + eps);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t gi = wid; gi < ngrp; gi += 8) {
        const int64_t k0 = gi * kGroup;
        float v0[4];
        const int64_t c0 = k0 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float acc = 0.0f;
            for (int64_t k = 0; k < ns; ++k)
                acc = acc + sf[k] * bw::ld_dt(stv.dtype, st, sb + (k * n + c0 + j) * ss);
            const float x = bw::round_dt(stv.dtype, acc);
            const float y = bw::bf16_to_f32(bw::f32_to_bf16(
                x * rs * (bw::ld_dt(wv.dtype, w, (c0 + j) * ws) + wadd)));
            if (ob) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, y);
            v0[j] = y;
        }
        ml5_fwht128_warp(v0, lane);
        float lm = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));

        float v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if constexpr (kHalves == 2) {
            const int64_t c1 = k0 + 128 + lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < ns; ++k)
                    acc = acc + sf[k] * bw::ld_dt(stv.dtype, st, sb + (k * n + c1 + j) * ss);
                const float x = bw::round_dt(stv.dtype, acc);
                const float y = bw::bf16_to_f32(bw::f32_to_bf16(
                    x * rs * (bw::ld_dt(wv.dtype, w, (c1 + j) * ws) + wadd)));
                if (ob) bw::st_dt(obv.dtype, ob, obb + (c1 + j) * obs, y);
                v1[j] = y;
            }
            ml5_fwht128_warp(v1, lane);
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
        }

        const float amax = bw::warp_max_f32(lm);
        float sc = 1.0f, inv = 0.0f;
        ml5_i8_scale_inv(amax, &sc, &inv);
        if (lane == 0) bw::st_dt(scv.dtype, sc_out, scb + gi * scs, sc);
#pragma unroll
        for (int j = 0; j < 4; ++j) q[qb + (c0 + j) * qs] = ml5_quant_i8(v0[j], inv);
        if constexpr (kHalves == 2) {
            const int64_t c1 = k0 + 128 + lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[qb + (c1 + j) * qs] = ml5_quant_i8(v1[j], inv);
        }
    }
}

/* ================================================================== 8. gdp_gate_norm_had_quant_i8g */

/* Fast register-resident path when head_dim is 64 or 128 (0 SMEM, 0 spills). */
template <int kHalves, int kHd>
__global__ __launch_bounds__(128, 6) void bw_gdp_gate_norm_had_fast_kernel(
    const void* z, bw::TensorView zv,
    const void* o, bw::TensorView ov,
    const void* __restrict__ w, bw::TensorView wv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ sc_out, bw::TensorView scv,
    void* ob, bw::TensorView obv,
    int64_t rows, int64_t n, float eps) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp = n / kGroup;
    const int64_t gid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (gid >= rows * ngrp) return;

    const int64_t r  = gid / ngrp;
    const int64_t gi = gid % ngrp;
    const int64_t k0 = gi * kGroup;
    const int64_t zb = bw::rowoff(zv, r, n), zs = bw::laststride(zv);
    const int64_t ob0 = bw::rowoff(ov, r, n), os0 = bw::laststride(ov);
    const int64_t ws = bw::laststride(wv);
    const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t scb = bw::rowoff(scv, r, ngrp), scs = bw::laststride(scv);
    const int64_t ybb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t ybs = ob ? bw::laststride(obv) : 1;

    auto run_half = [&](int64_t c0, float v[4]) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float zv_i = bw::ld_dt(zv.dtype, z, zb + (c0 + j) * zs);
            const float ov_i = bw::ld_dt(ov.dtype, o, ob0 + (c0 + j) * os0);
            const float uv   = ml5_silu(zv_i) * ov_i;
            v[j] = uv;
            ss += uv * uv;
        }
        const float sum_ss = (kHd == 64) ? ml5_subwarp16_sum_f32(ss, lane) : bw::warp_sum_f32(ss);
        const float rs = 1.0f / sqrtf(sum_ss / static_cast<float>(kHd) + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y = bw::bf16_to_f32(bw::f32_to_bf16(
                v[j] * rs * bw::ld_dt(wv.dtype, w, (c0 + j) * ws)));
            if (ob) bw::st_dt(obv.dtype, ob, ybb + (c0 + j) * ybs, y);
            v[j] = y;
        }
        ml5_fwht128_warp(v, lane);
    };

    float v0[4];
    const int64_t c0 = k0 + lane * 4;
    run_half(c0, v0);
    float lm = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));

    float v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if constexpr (kHalves == 2) {
        run_half(k0 + 128 + lane * 4, v1);
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
    }

    const float amax = bw::warp_max_f32(lm);
    float sc = 1.0f, inv = 0.0f;
    ml5_i8_scale_inv(amax, &sc, &inv);
    if (lane == 0) bw::st_dt(scv.dtype, sc_out, scb + gi * scs, sc);
#pragma unroll
    for (int j = 0; j < 4; ++j) q[qb + (c0 + j) * qs] = ml5_quant_i8(v0[j], inv);
    if constexpr (kHalves == 2) {
        const int64_t c1 = k0 + 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) q[qb + (c1 + j) * qs] = ml5_quant_i8(v1[j], inv);
    }
}

/* General fallback for any head_dim dividing n (0 SMEM, 0 spills). */
template <int kHalves>
__global__ __launch_bounds__(128, 2) void bw_gdp_gate_norm_had_gen_kernel(
    const void* z, bw::TensorView zv,
    const void* o, bw::TensorView ov,
    const void* __restrict__ w, bw::TensorView wv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ sc_out, bw::TensorView scv,
    void* ob, bw::TensorView obv,
    int64_t rows, int64_t n, int64_t hd, float eps) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp = n / kGroup;
    const int64_t gid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (gid >= rows * ngrp) return;

    const int64_t r  = gid / ngrp;
    const int64_t gi = gid % ngrp;
    const int64_t k0 = gi * kGroup;
    const int64_t zb = bw::rowoff(zv, r, n), zs = bw::laststride(zv);
    const int64_t ob0 = bw::rowoff(ov, r, n), os0 = bw::laststride(ov);
    const int64_t ws = bw::laststride(wv);
    const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t scb = bw::rowoff(scv, r, ngrp), scs = bw::laststride(scv);
    const int64_t ybb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t ybs = ob ? bw::laststride(obv) : 1;

    auto compute_elem = [&](int64_t c) -> float {
        const int64_t h0 = (c / hd) * hd;
        float ss = 0.0f;
        for (int64_t i = 0; i < hd; ++i) {
            const float zv_i = bw::ld_dt(zv.dtype, z, zb + (h0 + i) * zs);
            const float ov_i = bw::ld_dt(ov.dtype, o, ob0 + (h0 + i) * os0);
            const float uv   = ml5_silu(zv_i) * ov_i;
            ss += uv * uv;
        }
        const float rs   = 1.0f / sqrtf(ss / static_cast<float>(hd) + eps);
        const float zv_c = bw::ld_dt(zv.dtype, z, zb + c * zs);
        const float ov_c = bw::ld_dt(ov.dtype, o, ob0 + c * os0);
        const float y    = bw::bf16_to_f32(bw::f32_to_bf16(
            ml5_silu(zv_c) * ov_c * rs * bw::ld_dt(wv.dtype, w, c * ws)));
        if (ob) bw::st_dt(obv.dtype, ob, ybb + c * ybs, y);
        return y;
    };

    float v0[4];
    const int64_t c0 = k0 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) v0[j] = compute_elem(c0 + j);
    ml5_fwht128_warp(v0, lane);
    float lm = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));

    float v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if constexpr (kHalves == 2) {
        const int64_t c1 = k0 + 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) v1[j] = compute_elem(c1 + j);
        ml5_fwht128_warp(v1, lane);
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
    }

    const float amax = bw::warp_max_f32(lm);
    float sc = 1.0f, inv = 0.0f;
    ml5_i8_scale_inv(amax, &sc, &inv);
    if (lane == 0) bw::st_dt(scv.dtype, sc_out, scb + gi * scs, sc);
#pragma unroll
    for (int j = 0; j < 4; ++j) q[qb + (c0 + j) * qs] = ml5_quant_i8(v0[j], inv);
    if constexpr (kHalves == 2) {
        const int64_t c1 = k0 + 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) q[qb + (c1 + j) * qs] = ml5_quant_i8(v1[j], inv);
    }
}

/* ================================================================== 9. gdp_update & gdp_chunk */

/* Explicitly zero-padded config struct for CUDA Graph tape_diff safety. */
struct BwGdpParams {
    GdpRows q, k, v, a, b, o, z_gate;
    const void* alog;
    const void* dtb;
    float*      state;
    const void* idx;
    const void* cu;
    const void* accepted;
    const void* init;
    const void* o_norm_w;
    const void* cw;
    void*       cstate;
    const void* cidx;
    const void* in_x;
    const void* ab_w;

    int64_t H, K, V, n, T, N, width, slots;
    int64_t alog_ls, dtb_ls, onw_ls;
    int64_t st_s0, st_s1, st_s2, st_s3;
    int64_t idx_s0, idx_s1, cu_s0;
    int64_t cw_row, cw_col, cs_slot, cs_ch, cs_t, cslots, cslen;
    int64_t K_in, in_x_rs, in_x_cs, ab_w_rs, ab_w_cs;

    bw::TensorView acc_v, init_v, cidx_v;

    float    scale, eps, norm_eps, lower;
    uint32_t alog_dt, dtb_dt, onw_dt, cw_dt, cs_dt, in_x_dt, ab_w_dt;
    uint32_t verify, anchor, has_conv, has_ab, has_gate;
};
static_assert(sizeof(BwGdpParams) % 8 == 0, "BwGdpParams must have zero implicit padding");
static_assert(std::is_trivially_copyable<BwGdpParams>::value,
              "BwGdpParams must be trivially copyable");

__device__ __forceinline__ int64_t gdp_soff(const BwGdpParams& p, int64_t slot, int64_t h,
                                            int64_t e, int64_t d) {
    return slot * p.st_s0 + h * p.st_s1 + e * p.st_s2 + d * p.st_s3;
}

__device__ __forceinline__ float gdp_rec_get(const BwGdpParams& p, int64_t slot, int64_t h,
                                             int64_t pos) {
    return p.state[gdp_soff(p, slot, h, pos / p.K, pos % p.K)];
}

__device__ __forceinline__ void gdp_rec_put(const BwGdpParams& p, int64_t slot, int64_t h,
                                            int64_t pos, float x) {
    p.state[gdp_soff(p, slot, h, pos / p.K, pos % p.K)] = x;
}

__device__ __forceinline__ void gdp_store_o_block(const BwGdpParams& p, int64_t t, int64_t h,
                                                  const float* s_raw, float* s_u) {
    const int tid = threadIdx.x;
    const int64_t V = p.V;
    if (!p.has_gate) {
        if (tid < V) p.o.st(t, h * V + tid, s_raw[tid]);
        return;
    }
    float uv = 0.0f;
    if (tid < V) {
        const float ov = bw::round_dt(p.o.dt, s_raw[tid]);
        const float zv = p.z_gate.ld(t, h * V + tid);
        uv = ml5_silu(zv) * ov;
        s_u[tid] = uv;
    }
    const float ss2 = bw::block_sum_f32<kGdpThreads>(uv * uv);
    const float rs  = 1.0f / sqrtf(ss2 / static_cast<float>(V) + p.norm_eps);
    if (tid < V) {
        const float gw = bw::ld_dt(p.onw_dt, p.o_norm_w, (h * V + tid) * p.onw_ls);
        p.o.st(t, h * V + tid, s_u[tid] * rs * gw);
    }
}

/* Compute token t's decay and n betas into s_ab[0 .. n] (s_ab[0] = decay, s_ab[1+j] = beta_j). */
__device__ __forceinline__ void gdp_eval_ab_block(const BwGdpParams& p, int64_t t, int64_t h,
                                                  float* s_ab) {
    const int tid = threadIdx.x;
    const float alog_h = bw::ld_dt(p.alog_dt, p.alog, h * p.alog_ls);
    const float dtb_h  = bw::ld_dt(p.dtb_dt,  p.dtb,  h * p.dtb_ls);

    if (p.has_ab) {
        const int64_t xb = t * p.in_x_rs;
        /* Row h -> a; rows H + h*n + j -> b_j */
        float acc_a = 0.0f;
        for (int64_t d = tid; d < p.K_in; d += kGdpThreads) {
            acc_a += bw::ld_dt(p.in_x_dt, p.in_x, xb + d * p.in_x_cs)
                   * bw::ld_dt(p.ab_w_dt, p.ab_w, h * p.ab_w_rs + d * p.ab_w_cs);
        }
        const float av = bw::round_dt(p.in_x_dt, bw::block_sum_f32<kGdpThreads>(acc_a));
        if (tid == 0) s_ab[0] = -expf(alog_h) * ml5_softplus20(av + dtb_h);
        for (int64_t j = 0; j < p.n; ++j) {
            const int64_t wb = (p.H + h * p.n + j) * p.ab_w_rs;
            float acc_b = 0.0f;
            for (int64_t d = tid; d < p.K_in; d += kGdpThreads) {
                acc_b += bw::ld_dt(p.in_x_dt, p.in_x, xb + d * p.in_x_cs)
                       * bw::ld_dt(p.ab_w_dt, p.ab_w, wb + d * p.ab_w_cs);
            }
            const float bv = bw::round_dt(p.in_x_dt, bw::block_sum_f32<kGdpThreads>(acc_b));
            if (tid == 0) s_ab[1 + j] = ml5_sigmoid(bv);
        }
    } else {
        if (tid == 0) {
            const float av = p.a.ld(t, h);
            s_ab[0] = -expf(alog_h) * ml5_softplus20(av + dtb_h);
        }
        if (tid < p.n) {
            s_ab[1 + tid] = ml5_sigmoid(p.b.ld(t, h * p.n + tid));
        }
    }
    __syncthreads();
}

/* Step 1 channel of 4-tap causal conv + SiLU in-place over 3-float history [h0, h1, h2]. */
__device__ __forceinline__ float gdp_conv_step(const BwGdpParams& p, int64_t ch, float x3,
                                               uint32_t src_dt, float* hist3) {
    const float w0 = bw::ld_dt(p.cw_dt, p.cw, ch * p.cw_row + 0 * p.cw_col);
    const float w1 = bw::ld_dt(p.cw_dt, p.cw, ch * p.cw_row + 1 * p.cw_col);
    const float w2 = bw::ld_dt(p.cw_dt, p.cw, ch * p.cw_row + 2 * p.cw_col);
    const float w3 = bw::ld_dt(p.cw_dt, p.cw, ch * p.cw_row + 3 * p.cw_col);
    const float acc = hist3[0] * w0 + hist3[1] * w1 + hist3[2] * w2 + x3 * w3;
    hist3[0] = hist3[1];
    hist3[1] = hist3[2];
    hist3[2] = x3;
    return bw::round_dt(src_dt, ml5_silu(acc));
}

/* Rank-1 delta rule update: S += beta * (v - S * k^) * k^^T using 4 warps across V rows. */
__device__ __forceinline__ void gdp_rank1_update(float* S, const float* s_kn, const float* s_vv,
                                                 float bt, int64_t K, int64_t V) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t e = wid; e < V; e += (kGdpThreads >> 5)) {
        float* row = S + e * K;
        float pred = 0.0f;
        for (int64_t d = lane; d < K; d += 32) pred += row[d] * s_kn[d];
        pred = bw::warp_sum_f32(pred);
        const float u = bt * (s_vv[e] - pred);
        for (int64_t d = lane; d < K; d += 32) row[d] += u * s_kn[d];
    }
    __syncthreads();
}

__global__ __launch_bounds__(kGdpThreads) void bw_gdp_kernel(BwGdpParams p) {
    extern __shared__ float smem[];
    const int64_t sh  = static_cast<int64_t>(blockIdx.x);
    const int64_t s   = sh / p.H;
    const int64_t h   = sh % p.H;
    if (s >= p.N) return;

    const int     tid = threadIdx.x;
    const int     wid = tid >> 5;
    const int     lane = tid & 31;
    const int64_t K   = p.K, V = p.V, n = p.n;
    const int64_t VK  = V * K;

    const int64_t b0 = static_cast<int64_t>(static_cast<const int32_t*>(p.cu)[s * p.cu_s0]);
    const int64_t e0 = static_cast<int64_t>(static_cast<const int32_t*>(p.cu)[(s + 1) * p.cu_s0]);
    if (b0 < 0 || e0 <= b0 || e0 > p.T) return;

    const int64_t na = p.accepted
        ? bw::ld_int(p.acc_v.dtype, p.accepted, bw::offlin(p.acc_v, s))
        : 1;
    if (!p.anchor && (na < 1 || na > p.width)) return;
    if (p.verify && !p.anchor && (e0 - b0) > p.width) return;

    const bool warm = !p.init || (bw::ld_int(p.init_v.dtype, p.init, bw::offlin(p.init_v, s)) != 0);
    const int64_t cslot = p.has_conv
        ? (p.cidx ? bw::ld_int(p.cidx_v.dtype, p.cidx, bw::offlin(p.cidx_v, s)) : s)
        : 0;

    auto get_slot = [&](int64_t col) -> int64_t {
        return static_cast<int64_t>(
            static_cast<const int32_t*>(p.idx)[s * p.idx_s0 + col * p.idx_s1]);
    };

    const int64_t R = 1 + n * (K + V + 1);
    const int64_t rmax = VK / R;
    const int64_t fcopies = (p.width >= 7) ? 2 : 1;
    const int64_t total_max = fcopies * rmax;
    const int64_t slen = e0 - b0;
    const bool need_fac1 = p.anchor && (slen > rmax || (warm && na > rmax));

    const bool anchor_cap_bad = p.anchor &&
        (p.width < 4 || rmax < 1 || slen > total_max || na < 0 || na > total_max ||
         (need_fac1 && p.width < 7));

    const int64_t read_slot = p.anchor ? get_slot(0) : get_slot(p.verify ? (na - 1) : 0);
    const int64_t fac0_slot = (p.anchor && p.width >= 4) ? get_slot(3) : -1;
    const int64_t fac1_slot = (p.anchor && p.width >= 7) ? get_slot(6) : -1;
    const bool bad_slot = anchor_cap_bad
                       || (read_slot < 0 || read_slot >= p.slots)
                       || (p.anchor && (fac0_slot < 0 || fac0_slot >= p.slots))
                       || (need_fac1 && (fac1_slot < 0 || fac1_slot >= p.slots))
                       || (p.has_conv && (cslot < 0 || cslot >= p.cslots));
    if (bad_slot) {
        for (int64_t t = b0; t < e0; ++t) {
            if (tid < V) p.o.st(t, h * V + tid, 0.0f);
        }
        return;
    }

    /* Partition dynamic shared memory: S[V*K], s_qk[K], s_vv[V], s_raw[V], s_u[V], s_ab[8], [s_chist] */
    float* S      = smem;
    float* s_qk   = S + VK;
    float* s_vv   = s_qk + K;
    float* s_raw  = s_vv + V;
    float* s_u    = s_raw + V;
    float* s_ab   = s_u + V;
    float* s_ch   = p.has_conv ? (s_ab + 8) : nullptr; /* (K + n*K + n*V) * 3 floats */

    const int64_t ch_tot   = K + n * K + n * V;
    const int64_t conv_off = p.accepted ? (na - 1) : 0;

    /* Validate remaining conv invariants BEFORE any cstate/state mutation (no partial writes). */
    if (p.has_conv) {
        if (conv_off < 0 || conv_off + 3 > p.cslen) return;
        if (p.accepted && (2 + (e0 - b0)) > p.cslen) return;
        const int64_t qd_all = p.H * K;
        const int64_t kd_all = p.H * n * K;
        const int64_t ch_q0  = h * K;
        const int64_t ch_k0  = qd_all + h * n * K;
        const int64_t ch_v0  = qd_all + kd_all + h * n * V;
        for (int64_t i = tid; i < ch_tot; i += kGdpThreads) {
            const int64_t ch = (i < K) ? (ch_q0 + i)
                             : (i < K + n * K) ? (ch_k0 + (i - K))
                                               : (ch_v0 + (i - K - n * K));
            const int64_t base = cslot * p.cs_slot + ch * p.cs_ch;
            const float h0 = warm ? bw::ld_dt(p.cs_dt, p.cstate, base + (conv_off + 0) * p.cs_t) : 0.0f;
            const float h1 = warm ? bw::ld_dt(p.cs_dt, p.cstate, base + (conv_off + 1) * p.cs_t) : 0.0f;
            const float h2 = warm ? bw::ld_dt(p.cs_dt, p.cstate, base + (conv_off + 2) * p.cs_t) : 0.0f;
            s_ch[i * 3 + 0] = h0;
            s_ch[i * 3 + 1] = h1;
            s_ch[i * 3 + 2] = h2;
            if (p.accepted) {
                bw::st_dt(p.cs_dt, p.cstate, base + 0 * p.cs_t, h1);
                bw::st_dt(p.cs_dt, p.cstate, base + 1 * p.cs_t, h2);
            }
        }
    }

    /* Load entering state S[V, K]. */
    for (int64_t i = tid; i < VK; i += kGdpThreads) {
        const int64_t e = i / K, d = i % K;
        S[i] = warm ? p.state[gdp_soff(p, read_slot, h, e, d)] : 0.0f;
    }
    __syncthreads();

    const int64_t ch_q0 = h * K;
    const int64_t ch_k0 = p.H * K + h * n * K;
    const int64_t ch_v0 = p.H * K + p.H * n * K + h * n * V;

    /* Anchor mode: replay first `na` records (per-record fac0/fac1 routing), commit anchor. */
    if (p.anchor) {
        if (warm) {
            for (int64_t ri = 0; ri < na; ++ri) {
                const int64_t fslot = (ri < rmax) ? fac0_slot : fac1_slot;
                const int64_t loc   = (ri < rmax) ? ri : (ri - rmax);
                const int64_t base  = loc * R;
                const float alpha = expf(gdp_rec_get(p, fslot, h, base));
                for (int64_t i = tid; i < VK; i += kGdpThreads) S[i] *= alpha;
                __syncthreads();
                for (int64_t j = 0; j < n; ++j) {
                    const int64_t kb = base + 1 + j * (K + V + 1);
                    if (tid < K) s_qk[tid] = gdp_rec_get(p, fslot, h, kb + tid);
                    if (tid < V) s_vv[tid] = gdp_rec_get(p, fslot, h, kb + K + tid);
                    const float bt = gdp_rec_get(p, fslot, h, kb + K + V);
                    __syncthreads();
                    gdp_rank1_update(S, s_qk, s_vv, bt, K, V);
                }
            }
        }
        for (int64_t i = tid; i < VK; i += kGdpThreads) {
            const int64_t e = i / K, d = i % K;
            p.state[gdp_soff(p, read_slot, h, e, d)] = S[i];
        }
        __syncthreads();
    }

    /* Main token loop over [b0, e0). */
    for (int64_t t = b0; t < e0; ++t) {
        const int64_t ti = t - b0;
        const int64_t fslot = (ti < rmax) ? fac0_slot : fac1_slot;
        const int64_t loc   = (ti < rmax) ? ti : (ti - rmax);
        gdp_eval_ab_block(p, t, h, s_ab);
        const float decay = (s_ab[0] < p.lower) ? p.lower : s_ab[0];
        const float alpha = expf(decay);

        if (p.anchor && tid == 0) gdp_rec_put(p, fslot, h, loc * R, decay);
        for (int64_t i = tid; i < VK; i += kGdpThreads) S[i] *= alpha;
        __syncthreads();

        for (int64_t j = 0; j < n; ++j) {
            float kval = 0.0f;
            if (tid < K) {
                const float raw_k = p.k.ld(t, (h * n + j) * K + tid);
                if (p.has_conv) {
                    const int64_t li = K + j * K + tid;
                    const int64_t ch = ch_k0 + j * K + tid;
                    kval = gdp_conv_step(p, ch, raw_k, p.k.dt, s_ch + li * 3);
                    if (p.accepted) {
                        const int64_t base = cslot * p.cs_slot + ch * p.cs_ch;
                        bw::st_dt(p.cs_dt, p.cstate, base + (2 + ti) * p.cs_t, raw_k);
                    }
                } else {
                    kval = raw_k;
                }
            }
            const float kss = bw::block_sum_f32<kGdpThreads>(kval * kval);
            const float kr  = 1.0f / sqrtf(kss + p.eps);
            if (tid < K) s_qk[tid] = kval * kr;

            if (tid < V) {
                const float raw_v = p.v.ld(t, (h * n + j) * V + tid);
                if (p.has_conv) {
                    const int64_t li = K + n * K + j * V + tid;
                    const int64_t ch = ch_v0 + j * V + tid;
                    s_vv[tid] = gdp_conv_step(p, ch, raw_v, p.v.dt, s_ch + li * 3);
                    if (p.accepted) {
                        const int64_t base = cslot * p.cs_slot + ch * p.cs_ch;
                        bw::st_dt(p.cs_dt, p.cstate, base + (2 + ti) * p.cs_t, raw_v);
                    }
                } else {
                    s_vv[tid] = raw_v;
                }
            }
            const float bt = s_ab[1 + j];
            __syncthreads();

            if (p.anchor) {
                const int64_t kb = loc * R + 1 + j * (K + V + 1);
                if (tid < K) gdp_rec_put(p, fslot, h, kb + tid, s_qk[tid]);
                if (tid < V) gdp_rec_put(p, fslot, h, kb + K + tid, s_vv[tid]);
                if (tid == 0) gdp_rec_put(p, fslot, h, kb + K + V, bt);
            }
            gdp_rank1_update(S, s_qk, s_vv, bt, K, V);
        }

        /* Query load + L2 norm + scale. */
        float qval = 0.0f;
        if (tid < K) {
            const float raw_q = p.q.ld(t, h * K + tid);
            if (p.has_conv) {
                const int64_t ch = ch_q0 + tid;
                qval = gdp_conv_step(p, ch, raw_q, p.q.dt, s_ch + tid * 3);
                if (p.accepted) {
                    const int64_t base = cslot * p.cs_slot + ch * p.cs_ch;
                    bw::st_dt(p.cs_dt, p.cstate, base + (2 + ti) * p.cs_t, raw_q);
                }
            } else {
                qval = raw_q;
            }
        }
        const float qss = bw::block_sum_f32<kGdpThreads>(qval * qval);
        const float qr  = p.scale / sqrtf(qss + p.eps);
        if (tid < K) s_qk[tid] = qval * qr;
        __syncthreads();

        /* o = S * q^ */
        for (int64_t e = wid; e < V; e += (kGdpThreads >> 5)) {
            const float* row = S + e * K;
            float acc = 0.0f;
            for (int64_t d = lane; d < K; d += 32) acc += row[d] * s_qk[d];
            acc = bw::warp_sum_f32(acc);
            if (lane == 0) s_raw[e] = acc;
        }
        __syncthreads();

        gdp_store_o_block(p, t, h, s_raw, s_u);
        __syncthreads();

        /* Per-candidate / prefill state write-back. */
        if (!p.anchor && (p.verify || t + 1 == e0)) {
            const int64_t wslot = get_slot(p.verify ? ti : 0);
            if (wslot >= 0 && wslot < p.slots) {
                for (int64_t i = tid; i < VK; i += kGdpThreads) {
                    const int64_t e = i / K, d = i % K;
                    p.state[gdp_soff(p, wslot, h, e, d)] = S[i];
                }
            }
            __syncthreads();
        }
    }

    /* Non-verify conv state commit at end of sequence. */
    if (p.has_conv && !p.accepted) {
        for (int64_t i = tid; i < ch_tot; i += kGdpThreads) {
            const int64_t ch = (i < K) ? (ch_q0 + i)
                             : (i < K + n * K) ? (ch_k0 + (i - K))
                                               : (ch_v0 + (i - K - n * K));
            const int64_t base = cslot * p.cs_slot + ch * p.cs_ch;
            bw::st_dt(p.cs_dt, p.cstate, base + 0 * p.cs_t, s_ch[i * 3 + 0]);
            bw::st_dt(p.cs_dt, p.cstate, base + 1 * p.cs_t, s_ch[i * 3 + 1]);
            bw::st_dt(p.cs_dt, p.cstate, base + 2 * p.cs_t, s_ch[i * 3 + 2]);
        }
    }
}

/* Chained FWHT-128 + int8 quantizer for gdp_update's optional (o_q, o_scale) trailing operands. */
__global__ __launch_bounds__(128, 6) void bw_gdp_quant_o_had_i8g_kernel(
    GdpRows o, GdpRows o_q, GdpRows o_sc,
    const int32_t* __restrict__ cu, int64_t cu_s0, int64_t N, int64_t T, int64_t zd) {
    const int64_t ngrp = zd >> 7;
    const int64_t gid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (gid >= T * ngrp) return;

    const int64_t t  = gid / ngrp;
    const int64_t gi = gid % ngrp;

    /* Match libref/ref_gdp.cpp quant_o_had_i8g: only quantize rows covered by a valid [cu[s], cu[s+1]). */
    bool active = false;
    for (int64_t s = 0; s < N; ++s) {
        const int64_t b0 = static_cast<int64_t>(cu[s * cu_s0]);
        const int64_t e0 = static_cast<int64_t>(cu[(s + 1) * cu_s0]);
        if (b0 >= 0 && e0 > b0 && e0 <= T && t >= b0 && t < e0) { active = true; break; }
    }
    if (!active) return;

    const int64_t c0 = (gi << 7) + (lane << 2);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = o.ld(t, c0 + j);
    ml5_fwht128_warp(v, lane);
    const float lm   = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    const float amax = bw::warp_max_f32(lm);
    float sc = 1.0f, inv = 0.0f;
    ml5_i8_scale_inv(amax, &sc, &inv);
    if (lane == 0) o_sc.st(t, gi, sc);
    int8_t* qp = static_cast<int8_t*>(const_cast<void*>(o_q.p));
    const int64_t qb = t * o_q.rs;
#pragma unroll
    for (int j = 0; j < 4; ++j) qp[qb + (c0 + j) * o_q.es] = ml5_quant_i8(v[j], inv);
}

/* Monotonic per-device opt-in for bw_gdp_kernel dynamic SMEM (up to 81,440 B for K=128, V=128,
 * n=4, has_conv=1). Raised once to the device ceiling on the first non-capturing call so later
 * CUDA Graph captures never fail or observe a shrunk attribute, without creating a CUDA context
 * inside rad_plugin_open(). */
constexpr int kGdpMaxOptinSmem =
    static_cast<int>((kGdpMaxDim * kGdpMaxDim + kGdpMaxDim + 3 * kGdpMaxDim + 8 +
                      (kGdpMaxDim + kGdpMaxN * kGdpMaxDim + kGdpMaxN * kGdpMaxDim) * 3) *
                     sizeof(float));
static std::atomic<int> g_gdp_smem_hi[64];

static inline bool ml5_mul_ok(int64_t a, int64_t b, int64_t* out) {
    if (a <= 0 || b <= 0) return false;
    const __int128 prod = static_cast<__int128>(a) * static_cast<__int128>(b);
    if (prod > static_cast<__int128>(INT64_MAX)) return false;
    *out = static_cast<int64_t>(prod);
    return true;
}

static int gdp_launch_common(const RadArgs* a, RadStream s, int acc_at, bool verify, bool anchor) {
    const int n_opd = (acc_at < 0) ? 12 : 13;
    if (!a || a->n_t < n_opd) return RAD_E_INVAL;

    const RadTensor* in_x = (acc_at >= 0 && a->n_t > 16) ? rad_arg_in(a, 16) : nullptr;
    const RadTensor* ab_w = (acc_at >= 0 && a->n_t > 17) ? rad_arg_in(a, 17) : nullptr;
    if ((in_x != nullptr) != (ab_w != nullptr)) return RAD_E_INVAL;

    for (int i = 0; i < 10; ++i) {
        if (in_x && (i == 3 || i == 4)) continue;
        if (!rad_arg_in(a, i)) return RAD_E_INVAL;
    }
    const int init_at = (acc_at < 0) ? 10 : 11;
    const int out_at  = n_opd - 1;
    if (!a->t[out_at].data) return RAD_E_INVAL;

    BwGdpParams p{};
    p.H        = rad_args_geti_or(a, "heads", 0);
    p.K        = rad_args_geti_or(a, "head_k", 0);
    p.V        = rad_args_geti_or(a, "head_v", 0);
    p.n        = rad_args_geti_or(a, "householder", 0);
    p.scale    = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    p.eps      = static_cast<float>(rad_args_getf_or(a, "l2_eps", 1e-6));
    p.norm_eps = static_cast<float>(rad_args_getf_or(a, "norm_eps", 1e-5));
    p.lower    = static_cast<float>(rad_args_getf_or(a, "lower_bound", -INFINITY));
    p.verify   = verify ? 1u : 0u;
    p.anchor   = anchor ? 1u : 0u;

    if (p.H < 1 || p.K < 1 || p.K > kGdpMaxDim || p.V < 1 || p.V > kGdpMaxDim ||
        p.n < 1 || p.n > kGdpMaxN || !std::isfinite(p.scale) || !std::isfinite(p.eps) ||
        p.eps <= 0.0f || std::isnan(p.lower) || p.lower > 0.0f)
        return RAD_E_SHAPE;

    const RadTensor& cu = a->t[9];
    if (cu.rank != 1 || cu.dtype != RAD_I32 || cu.shape[0] < 2) return RAD_E_SHAPE;
    p.T = (a->t[0].rank >= 1) ? a->t[0].shape[0] : 0;
    p.N = cu.shape[0] - 1;
    if (p.T < 1 || p.N < 1) return RAD_E_SHAPE;

    if (!bw::is_float_dt(a->t[0].dtype) || !bw::is_float_dt(a->t[1].dtype) ||
        !bw::is_float_dt(a->t[2].dtype) || !bw::is_float_dt(a->t[out_at].dtype) ||
        !bw::is_float_dt(a->t[5].dtype) || !bw::is_float_dt(a->t[6].dtype))
        return RAD_E_DTYPE;
    if (!in_x && (!bw::is_float_dt(a->t[3].dtype) || !bw::is_float_dt(a->t[4].dtype)))
        return RAD_E_DTYPE;

    const int64_t H = p.H, K = p.K, V = p.V, n = p.n, T = p.T;
    int64_t HK = 0, Hn = 0, HnK = 0, HnV = 0, HV = 0;
    if (!ml5_mul_ok(H, K, &HK) || !ml5_mul_ok(H, n, &Hn) ||
        !ml5_mul_ok(Hn, K, &HnK) || !ml5_mul_ok(Hn, V, &HnV) || !ml5_mul_ok(H, V, &HV))
        return RAD_E_SHAPE;

    if (!gdp_rows_of_width(a->t[0], T, HK, &p.q) ||
        !gdp_rows_of_width(a->t[1], T, HnK, &p.k) ||
        !gdp_rows_of_width(a->t[2], T, HnV, &p.v) ||
        (!in_x && (!gdp_rows_of_width(a->t[3], T, H, &p.a) ||
                   !gdp_rows_of_width(a->t[4], T, Hn, &p.b))) ||
        !gdp_rows_of_width(a->t[out_at], T, HV, &p.o))
        return RAD_E_SHAPE;

    if (in_x) {
        if (!bw::is_float_dt(in_x->dtype) || !bw::is_float_dt(ab_w->dtype)) return RAD_E_DTYPE;
        if (in_x->rank != 2 || in_x->shape[0] != T || in_x->shape[1] < 1) return RAD_E_SHAPE;
        const int64_t K_in = in_x->shape[1];
        if (H > INT64_MAX - Hn || ab_w->rank != 2 || ab_w->shape[0] != H + Hn ||
            ab_w->shape[1] != K_in)
            return RAD_E_SHAPE;
        p.in_x    = in_x->data;
        p.ab_w    = ab_w->data;
        p.K_in    = K_in;
        p.in_x_rs = in_x->stride[0];
        p.in_x_cs = in_x->stride[1];
        p.ab_w_rs = ab_w->stride[0];
        p.ab_w_cs = ab_w->stride[1];
        p.in_x_dt = in_x->dtype;
        p.ab_w_dt = ab_w->dtype;
        p.has_ab  = 1u;
    }

    const RadTensor& alog  = a->t[5];
    const RadTensor& dtb   = a->t[6];
    const RadTensor& state = a->t[7];
    const RadTensor& idx   = a->t[8];
    const RadTensor* acc   = (acc_at < 0) ? nullptr : rad_arg_in(a, acc_at);
    const RadTensor* init  = rad_arg_in(a, init_at);

    if (rad_tensor_numel(&alog) != H || rad_tensor_numel(&dtb) != H) return RAD_E_SHAPE;
    if (state.rank != 4 || state.shape[1] != H || state.shape[2] != V || state.shape[3] != K)
        return RAD_E_SHAPE;
    if (state.dtype != RAD_F32) return RAD_E_UNSUPPORTED;
    if (idx.dtype != RAD_I32 || idx.rank != 2 || idx.shape[0] < p.N || idx.shape[1] < 1)
        return RAD_E_SHAPE;
    if (acc && (acc->dtype != RAD_I32 || rad_tensor_numel(acc) < p.N)) return RAD_E_SHAPE;
    if (init && (init->dtype != RAD_I32 || rad_tensor_numel(init) < p.N)) return RAD_E_SHAPE;

    p.width = idx.shape[1];
    p.slots = state.shape[0];
    if (anchor) {
        const int64_t R = 1 + n * (K + V + 1);
        const int64_t rmax = (V * K) / R;
        const int64_t fcopies = (p.width >= 7) ? 2 : 1;
        const int64_t total_max = fcopies * rmax;
        if (p.width < 4 || rmax < 1) return RAD_E_SHAPE;
        if (p.T > p.N * total_max) return RAD_E_SHAPE;
    }

    p.alog    = alog.data;
    p.dtb     = dtb.data;
    p.alog_dt = alog.dtype;
    p.dtb_dt  = dtb.dtype;
    p.alog_ls = alog.rank > 0 ? alog.stride[alog.rank - 1] : 1;
    p.dtb_ls  = dtb.rank > 0 ? dtb.stride[dtb.rank - 1] : 1;

    p.state  = static_cast<float*>(state.data);
    p.st_s0  = state.stride[0];
    p.st_s1  = state.stride[1];
    p.st_s2  = state.stride[2];
    p.st_s3  = state.stride[3];
    p.idx    = idx.data;
    p.idx_s0 = idx.stride[0];
    p.idx_s1 = idx.stride[1];
    p.cu     = cu.data;
    p.cu_s0  = cu.stride[0];
    if (acc)  { p.accepted = acc->data; p.acc_v  = bw::make_view(acc);  }
    if (init) { p.init     = init->data; p.init_v = bw::make_view(init); }

    const RadTensor* cw   = (acc_at >= 0 && a->n_t > 13) ? rad_arg_in(a, 13) : nullptr;
    const RadTensor* cs   = (acc_at >= 0 && a->n_t > 14) ? rad_arg_in(a, 14) : nullptr;
    const RadTensor* cidx = (acc_at >= 0 && a->n_t > 15) ? rad_arg_in(a, 15) : nullptr;
    if (cw || cs || cidx) {
        if (!cw || !cs) return RAD_E_INVAL;
        if (!bw::is_float_dt(cw->dtype) || !bw::is_float_dt(cs->dtype)) return RAD_E_DTYPE;
        if (HK > INT64_MAX - HnK || (HK + HnK) > INT64_MAX - HnV) return RAD_E_SHAPE;
        const int64_t conv_dim = HK + HnK + HnV;
        if (cw->rank != 2 || cw->shape[0] < conv_dim || cw->shape[1] != 4) return RAD_E_SHAPE;
        if (cs->rank != 3 || cs->shape[1] < conv_dim || cs->shape[2] < 3) return RAD_E_SHAPE;
        if (cidx && (cidx->dtype != RAD_I32 || rad_tensor_numel(cidx) < p.N)) return RAD_E_SHAPE;
        p.cw      = cw->data;
        p.cstate  = cs->data;
        p.cw_dt   = cw->dtype;
        p.cs_dt   = cs->dtype;
        p.cw_row  = cw->stride[0];
        p.cw_col  = cw->stride[1];
        p.cs_slot = cs->stride[0];
        p.cs_ch   = cs->stride[1];
        p.cs_t    = cs->stride[2];
        p.cslots  = cs->shape[0];
        p.cslen   = cs->shape[2];
        if (cidx) { p.cidx = cidx->data; p.cidx_v = bw::make_view(cidx); }
        p.has_conv = 1u;
    }

    const RadTensor* zg = (acc_at >= 0 && a->n_t > 18) ? rad_arg_in(a, 18) : nullptr;
    const RadTensor* gw = (acc_at >= 0 && a->n_t > 19) ? rad_arg_in(a, 19) : nullptr;
    const RadTensor* oq = (acc_at >= 0 && a->n_t > 20) ? rad_arg_in(a, 20) : nullptr;
    const RadTensor* os = (acc_at >= 0 && a->n_t > 21) ? rad_arg_in(a, 21) : nullptr;
    if (zg || gw) {
        if (!zg || !gw) return RAD_E_INVAL;
        if (!bw::is_float_dt(zg->dtype) || !bw::is_float_dt(gw->dtype)) return RAD_E_DTYPE;
        if (!std::isfinite(p.norm_eps) || p.norm_eps <= 0.0f) return RAD_E_SHAPE;
        if (!gdp_rows_of_width(*zg, T, HV, &p.z_gate) || rad_tensor_numel(gw) != HV)
            return RAD_E_SHAPE;
        p.o_norm_w = gw->data;
        p.onw_dt   = gw->dtype;
        p.onw_ls   = gw->rank > 0 ? gw->stride[gw->rank - 1] : 1;
        p.has_gate = 1u;
    }

    GdpRows o_q_rows{}, o_sc_rows{};
    int64_t qgrid = 0;
    if (oq || os) {
        if (!oq || !os || !p.has_gate) return RAD_E_INVAL;
        if (oq->dtype != RAD_I8 || !bw::is_float_dt(os->dtype)) return RAD_E_DTYPE;
        if ((HV % 128) != 0) return RAD_E_SHAPE;
        const int64_t ngrp = HV / 128;
        if (!gdp_rows_of_width(*oq, T, HV, &o_q_rows) ||
            !gdp_rows_of_width(*os, T, ngrp, &o_sc_rows))
            return RAD_E_SHAPE;
        int64_t t_ngrp = 0;
        if (!ml5_mul_ok(T, ngrp, &t_ngrp)) return RAD_E_SHAPE;
        qgrid = (t_ngrp + 3) / 4;
        if (!bw::grid_fits_1d(qgrid)) return RAD_E_SHAPE;
    }

    int64_t grid64 = 0;
    if (!ml5_mul_ok(p.N, H, &grid64) || !bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;

    const int64_t ch_tot = p.has_conv ? (K + n * K + n * V) : 0;
    const size_t smem_bytes = static_cast<size_t>(V * K + K + 3 * V + 8 + ch_tot * 3) * sizeof(float);

    bw::drain_stale_error(acc_at < 0 ? "bw_gdp_chunk" : "bw_gdp_update");

    /* Monotonic one-time per-device opt-in to kGdpMaxOptinSmem (capped by device opt-in limit)
     * on the first non-capturing call so CUDA Graph captures never fail or observe shrunk SMEM. */
    int dev = 0;
    const cudaError_t e_dev = cudaGetDevice(&dev);
    if (e_dev != cudaSuccess) return bw::check_cuda(e_dev);
    const bool track_dev = (dev >= 0 && dev < 64);
    int hi = track_dev ? g_gdp_smem_hi[dev].load(std::memory_order_acquire) : 0;
    if (hi < kGdpMaxOptinSmem) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const cudaError_t e_cap = cudaStreamIsCapturing(bw::to_cuda_stream(s), &cap_st);
        if (e_cap != cudaSuccess) return bw::check_cuda(e_cap);
        if (cap_st == cudaStreamCaptureStatusNone) {
            int max_optin = 48 * 1024;
            const cudaError_t e_attr = cudaDeviceGetAttribute(
                &max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            if (e_attr != cudaSuccess) return bw::check_cuda(e_attr);
            const int want = (kGdpMaxOptinSmem <= max_optin) ? kGdpMaxOptinSmem : max_optin;
            if (want > 48 * 1024) {
                const cudaError_t e_set = cudaFuncSetAttribute(
                    bw_gdp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
                if (e_set != cudaSuccess) return bw::check_cuda(e_set);
            }
            hi = want;
            if (track_dev) g_gdp_smem_hi[dev].store(hi, std::memory_order_release);
        } else if (smem_bytes > 48u * 1024u && static_cast<int>(smem_bytes) > hi) {
            return RAD_E_DEVICE;
        }
    }
    if (smem_bytes > 48u * 1024u && static_cast<int>(smem_bytes) > hi) return RAD_E_UNSUPPORTED;

    bw_gdp_kernel<<<static_cast<unsigned>(grid64), kGdpThreads, smem_bytes, bw::to_cuda_stream(s)>>>(p);
    const cudaError_t e1 = cudaGetLastError();
    if (e1 != cudaSuccess) return bw::check_cuda(e1);

    if (oq) {
        bw_gdp_quant_o_had_i8g_kernel<<<static_cast<unsigned>(qgrid), 128, 0, bw::to_cuda_stream(s)>>>(
            p.o, o_q_rows, o_sc_rows, static_cast<const int32_t*>(cu.data), cu.stride[0], p.N, T, HV);
        return bw::check_cuda(cudaGetLastError());
    }
    return RAD_OK;
}

}  /* namespace */

/* ================================================================== C launch shims */

extern "C" int bw_rad_sub_i32(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* sc = rad_arg_in(a, 1);
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !sc || !y) return RAD_E_INVAL;
    if (x->dtype != RAD_I32 || sc->dtype != RAD_I32 || y->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t n = rad_tensor_numel(y);
    if (n <= 0 || rad_tensor_numel(x) < n || rad_tensor_numel(sc) < 1) return RAD_E_SHAPE;
    if (y->data == sc->data && n > 1) return RAD_E_INVAL;
    const int64_t grid64 = (n + 255) / 256;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sub_i32");
    bw_sub_i32_kernel<<<static_cast<unsigned>(grid64), 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), sc->data, bw::make_view(sc), y->data, bw::make_view(y), n);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_add_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* ta = rad_arg_in(a, 1);
    const RadTensor* w  = rad_arg_in(a, 2);
    const RadTensor* y  = rad_arg_in(a, 3);
    if (!x || !ta || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(ta->dtype) || !bw::is_float_dt(y->dtype))
        return RAD_E_DTYPE;
    if (w && !bw::is_float_dt(w->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", w ? rad_tensor_lastdim(w) : rad_tensor_lastdim(x));
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const float mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    if (!w && wadd != 0.0f) return RAD_E_INVAL;
    if (n <= 0 || !std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(x, n);
    int64_t rn = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) ||
        rad_tensor_numel(ta) < rn || rad_tensor_numel(y) < rn ||
        (w && rad_tensor_numel(w) < n))
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_add_rmsnorm");
    if (n <= 256) {
        const int64_t grid64 = (rows + 3) / 4;
        if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
        bw_add_rmsnorm_warp_kernel<<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x), ta->data, bw::make_view(ta),
            w ? w->data : nullptr, bw::make_view(w), y->data, bw::make_view(y),
            rows, n, eps, wadd, mult);
    } else {
        if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;
        constexpr int kThr = 256;
        bw_add_rmsnorm_kernel<kThr><<<static_cast<unsigned>(rows), kThr, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x), ta->data, bw::make_view(ta),
            w ? w->data : nullptr, bw::make_view(w), y->data, bw::make_view(y),
            rows, n, eps, wadd, mult);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_relu2_clamped(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 0.0));
    const int rnd = (rad_args_geti_or(a, "round", 0) != 0) ? 1 : 0;
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f)) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(y, n);
    int64_t rn = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) || rad_tensor_numel(x) < rn) return RAD_E_SHAPE;
    const int64_t grid64 = (rn - 1) / 256 + 1;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_relu2_clamped");
    bw_relu2_clamped_kernel<<<static_cast<unsigned>(grid64), 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), y->data, bw::make_view(y), rows, n, limit, rnd);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_relu2_clamped_quant_fp8(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* q  = rad_arg_in(a, 1);
    const RadTensor* sc = rad_arg_in(a, 2);
    const RadTensor* ob = rad_arg_in(a, 3);
    const RadTensor* ar = rad_arg_in(a, 4);
    if (!x || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(sc->dtype)) return RAD_E_DTYPE;
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;
    if (ar && (ar->dtype != RAD_I32 || rad_tensor_numel(ar) < 1)) return RAD_E_SHAPE;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 0.0));
    const int rnd   = (rad_args_geti_or(a, "round", 0) != 0) ? 1 : 0;
    const int ue8m0 = (q->dtype != RAD_I8 && rad_args_geti_or(a, "ue8m0", 0) != 0) ? 1 : 0;
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f)) return RAD_E_SHAPE;
    int64_t g = rad_args_geti_or(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n - 1) / g + 1;
    const int64_t rows = bw::tensor_rows_for(x, n);
    int64_t rn = 0, rg = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) || !ml5_mul_ok(rows, ngrp, &rg) ||
        rad_tensor_numel(q) < rn || rad_tensor_numel(sc) < rg)
        return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < rn) return RAD_E_SHAPE;

    const float top = (q->dtype == RAD_I8) ? 127.0f : 448.0f;
    const int32_t* arp = ar ? static_cast<const int32_t*>(ar->data) : nullptr;
    bw::drain_stale_error("bw_relu2_clamped_quant_fp8");
    if (g == 32 && (n & 31) == 0) {
        const int64_t grid64 = (rg - 1) / 16 + 1;
        if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
        bw_relu2_clamped_qfp8_g32_kernel<<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x), q->data, bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), arp,
            rows, n, limit, rnd, ue8m0, top);
    } else {
        const int64_t grid64 = rg;
        if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
        bw_relu2_clamped_qfp8_gen_kernel<<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x), q->data, bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), arp,
            rows, n, g, ngrp, limit, rnd, ue8m0, top);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* q  = rad_arg_in(a, 1);
    const RadTensor* sc = rad_arg_in(a, 2);
    const RadTensor* ob = rad_arg_in(a, 3);
    if (!x || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || q->dtype != RAD_I8 || !bw::is_float_dt(sc->dtype))
        return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 0.0));
    const int rnd = (rad_args_geti_or(a, "round", 0) != 0) ? 1 : 0;
    const int64_t g = rad_args_geti_or(a, "group", 128);
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f)) return RAD_E_SHAPE;
    if ((g != 128 && g != 256) || (n % g) != 0) return RAD_E_SHAPE;
    const int64_t ngrp = n / g;
    const int64_t rows = bw::tensor_rows_for(x, n);
    int64_t rn = 0, rg = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) || !ml5_mul_ok(rows, ngrp, &rg) ||
        rad_tensor_numel(q) < rn || rad_tensor_numel(sc) < rg)
        return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < rn) return RAD_E_SHAPE;

    const int64_t grid64 = (rg - 1) / 4 + 1;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_relu2_clamped_had_quant_i8g");
    if (g == 128) {
        bw_relu2_clamped_had_i8g_kernel<1><<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x), static_cast<int8_t*>(q->data), bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, limit, rnd);
    } else {
        bw_relu2_clamped_had_i8g_kernel<2><<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x), static_cast<int8_t*>(q->data), bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, limit, rnd);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_wres_read(const RadArgs* a, RadStream s) {
    const RadTensor* st = rad_arg_in(a, 0);
    const RadTensor* rl = rad_arg_in(a, 1);
    const RadTensor* y  = rad_arg_in(a, 2);
    if (!st || !rl || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(st->dtype) || !bw::is_float_dt(rl->dtype) || !bw::is_float_dt(y->dtype))
        return RAD_E_DTYPE;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t ns = rad_args_geti_or(a, "streams", 0);
    int64_t hn = 0;
    if (n <= 0 || ns < 1 || ns > kWresMaxStreams || !ml5_mul_ok(ns, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(y, n);
    int64_t rn = 0, rhn = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) || !ml5_mul_ok(rows, hn, &rhn) ||
        rad_tensor_numel(st) < rhn || rad_tensor_numel(rl) < ns)
        return RAD_E_SHAPE;
    const int64_t grid64 = (rn - 1) / 256 + 1;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_wres_read");
    bw_wres_read_kernel<<<static_cast<unsigned>(grid64), 256, 0, bw::to_cuda_stream(s)>>>(
        st->data, bw::make_view(st), rl->data, bw::make_view(rl), y->data, bw::make_view(y),
        rows, n, ns);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_wres_write(const RadArgs* a, RadStream s) {
    const RadTensor* u  = rad_arg_in(a, 0);
    const RadTensor* u2 = rad_arg_in(a, 1);
    const RadTensor* wl = rad_arg_in(a, 2);
    const RadTensor* rl = rad_arg_in(a, 3);
    const RadTensor* st = rad_arg_in(a, 4);
    if (!u || !wl || !rl || !st) return RAD_E_INVAL;
    if (!bw::is_float_dt(u->dtype) || !bw::is_float_dt(wl->dtype) ||
        !bw::is_float_dt(rl->dtype) || !bw::is_float_dt(st->dtype))
        return RAD_E_DTYPE;
    if (u2 && !bw::is_float_dt(u2->dtype)) return RAD_E_DTYPE;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t ns = rad_args_geti_or(a, "streams", 0);
    const float   mf = static_cast<float>(rad_args_getf_or(a, "max_forget", -1.0));
    int64_t hn = 0;
    if (n <= 0 || ns < 1 || ns > kWresMaxStreams || !ml5_mul_ok(ns, n, &hn)) return RAD_E_SHAPE;
    if (!(mf >= 0.0f && mf <= 1.0f)) return RAD_E_INVAL;
    const int64_t rows = bw::tensor_rows_for(st, hn);
    int64_t rn = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) || rad_tensor_numel(u) < rn ||
        rad_tensor_numel(wl) < ns || rad_tensor_numel(rl) < ns)
        return RAD_E_SHAPE;
    if (u2 && rad_tensor_numel(u2) < rn) return RAD_E_SHAPE;
    const int64_t grid64 = (rn - 1) / 256 + 1;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_wres_write");
    bw_wres_write_kernel<<<static_cast<unsigned>(grid64), 256, 0, bw::to_cuda_stream(s)>>>(
        u->data, bw::make_view(u), u2 ? u2->data : nullptr, bw::make_view(u2),
        wl->data, bw::make_view(wl), rl->data, bw::make_view(rl),
        st->data, bw::make_view(st), rows, n, ns, mf);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_wres_read_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* st = rad_arg_in(a, 0);
    const RadTensor* rl = rad_arg_in(a, 1);
    const RadTensor* w  = rad_arg_in(a, 2);
    const RadTensor* q  = rad_arg_in(a, 3);
    const RadTensor* sc = rad_arg_in(a, 4);
    const RadTensor* ob = rad_arg_in(a, 5);
    if (!st || !rl || !w || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(st->dtype) || !bw::is_float_dt(rl->dtype) || !bw::is_float_dt(w->dtype) ||
        q->dtype != RAD_I8 || !bw::is_float_dt(sc->dtype))
        return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t ns = rad_args_geti_or(a, "streams", 0);
    const int64_t g  = rad_args_geti_or(a, "group", 128);
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    int64_t hn = 0;
    if (n <= 0 || ns < 1 || ns > kWresMaxStreams || (g != 128 && g != 256) || (n % g) != 0 ||
        !ml5_mul_ok(ns, n, &hn) || !std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd))
        return RAD_E_SHAPE;
    const int64_t ngrp = n / g;
    const int64_t rows = bw::tensor_rows_for(q, n);
    int64_t rn = 0, rhn = 0, rg = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) || !ml5_mul_ok(rows, hn, &rhn) ||
        !ml5_mul_ok(rows, ngrp, &rg) || rad_tensor_numel(st) < rhn ||
        rad_tensor_numel(rl) < ns || rad_tensor_numel(w) < n || rad_tensor_numel(sc) < rg)
        return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < rn) return RAD_E_SHAPE;
    if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_wres_read_had_quant_i8g");
    if (g == 128) {
        bw_wres_read_had_i8g_kernel<1><<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
            st->data, bw::make_view(st), rl->data, bw::make_view(rl), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, ns, eps, wadd);
    } else {
        bw_wres_read_had_i8g_kernel<2><<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
            st->data, bw::make_view(st), rl->data, bw::make_view(rl), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, ns, eps, wadd);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gdp_gate_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* z  = rad_arg_in(a, 0);
    const RadTensor* o  = rad_arg_in(a, 1);
    const RadTensor* w  = rad_arg_in(a, 2);
    const RadTensor* q  = rad_arg_in(a, 3);
    const RadTensor* sc = rad_arg_in(a, 4);
    const RadTensor* ob = rad_arg_in(a, 5);
    if (!z || !o || !w || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(z->dtype) || !bw::is_float_dt(o->dtype) || !bw::is_float_dt(w->dtype) ||
        q->dtype != RAD_I8 || !bw::is_float_dt(sc->dtype))
        return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;
    if (ob && (ob->data == z->data || ob->data == o->data)) return RAD_E_INVAL;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hd = rad_args_geti_or(a, "head_dim", 64);
    const int64_t g  = rad_args_geti_or(a, "group", 128);
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-5));
    if (n <= 0 || hd <= 0 || (n % hd) != 0 || (g != 128 && g != 256) || (n % g) != 0 ||
        !std::isfinite(eps) || eps <= 0.0f)
        return RAD_E_SHAPE;
    const int64_t ngrp = n / g;
    const int64_t rows = bw::tensor_rows_for(q, n);
    int64_t rn = 0, rg = 0;
    if (rows <= 0 || !ml5_mul_ok(rows, n, &rn) || !ml5_mul_ok(rows, ngrp, &rg) ||
        rad_tensor_numel(z) < rn || rad_tensor_numel(o) < rn ||
        rad_tensor_numel(w) < n || rad_tensor_numel(sc) < rg)
        return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < rn) return RAD_E_SHAPE;

    const int64_t grid64 = (rg - 1) / 4 + 1;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_gdp_gate_norm_had_quant_i8g");
    const unsigned grid = static_cast<unsigned>(grid64);
    if (hd == 64 && g == 128) {
        bw_gdp_gate_norm_had_fast_kernel<1, 64><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            z->data, bw::make_view(z), o->data, bw::make_view(o), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, eps);
    } else if (hd == 64 && g == 256) {
        bw_gdp_gate_norm_had_fast_kernel<2, 64><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            z->data, bw::make_view(z), o->data, bw::make_view(o), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, eps);
    } else if (hd == 128 && g == 128) {
        bw_gdp_gate_norm_had_fast_kernel<1, 128><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            z->data, bw::make_view(z), o->data, bw::make_view(o), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, eps);
    } else if (hd == 128 && g == 256) {
        bw_gdp_gate_norm_had_fast_kernel<2, 128><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            z->data, bw::make_view(z), o->data, bw::make_view(o), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, eps);
    } else if (g == 128) {
        bw_gdp_gate_norm_had_gen_kernel<1><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            z->data, bw::make_view(z), o->data, bw::make_view(o), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, hd, eps);
    } else {
        bw_gdp_gate_norm_had_gen_kernel<2><<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            z->data, bw::make_view(z), o->data, bw::make_view(o), w->data, bw::make_view(w),
            static_cast<int8_t*>(q->data), bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob), rows, n, hd, eps);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gdp_update(const RadArgs* a, RadStream s) {
    const char* mode = rad_args_gets_or(a, "mode", "");
    const bool verify = (std::strcmp(mode, "verify") == 0);
    if (!verify && std::strcmp(mode, "prefill") != 0) return RAD_E_INVAL;
    const char* form = rad_args_gets_or(a, "state_form", "per_candidate");
    const bool anchor = verify && (std::strcmp(form, "anchor") == 0);
    if (verify && !anchor && std::strcmp(form, "per_candidate") != 0) return RAD_E_INVAL;
    return gdp_launch_common(a, s, 10, verify, anchor);
}

extern "C" int bw_rad_gdp_chunk(const RadArgs* a, RadStream s) {
    const int64_t L = rad_args_geti_or(a, "chunk", 64);
    if (L < 1 || L > 1024) return RAD_E_SHAPE;
    return gdp_launch_common(a, s, -1, false, false);
}
