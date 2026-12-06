/* bw_quant_act.cu -- FWHT-128 & symmetric INT8 activation quantizers for Blackwell sm_120:
 *   - had_quant_act_i8g            (FWHT-128 + per-group int8, group=128 IQR-V4 & group=256 IQ8R)
 *   - rmsnorm_had_quant_i8g        (fused residual add + RMSNorm + FWHT-128 + int8, res==ob safe)
 *   - gated_had_quant_i8g          (fused packed [gate|up] + silu/sigmoid/none + FWHT-128 + int8)
 *   - swiglu_clamped_had_quant_i8g (fused Ripple-65B clamped SwiGLU + FWHT-128 + int8)
 *   - gate_had_quant_i8g           (fused separate gate * x + silu/sigmoid/none + FWHT-128 + int8)
 *   - quant_act_i8g                (unrotated per-group int8)
 *   - quant_act_i8                 (per-row int8 in i8_step_pos order + optional group-major asum)
 *
 * Optimizations:
 *   - Register-resident warp-shuffle FWHT-128 (zero smem, zero barriers).
 *   - Vectorized 64-bit `uint2` BF16 loads (4 BF16s/lane) & 32-bit packed `uint32_t` i8 stores.
 *   - NaN/subnormal-safe scale & quantize (zero `-128` overflow on subnormal groups).
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ================================================================== FWHT-128 & quant helpers */

__device__ __forceinline__ void bw_fwht128_warp(float v[4], int lane) {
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
            const float p = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
}

/* Subnormal / NaN-safe scale & inverse scale computation (P1-6). */
__device__ __forceinline__ void bw_i8_scale_inv(float amax, float* out_sc, float* out_inv) {
    float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (!isfinite(inv)) {
        sc  = 1.0f;
        inv = 0.0f;
    }
    *out_sc  = sc;
    *out_inv = inv;
}

__device__ __forceinline__ int8_t bw_quant_i8_val(float x, float inv) {
    const float c = x * inv;
    if (isnan(c)) return 0;
    if (c >= 127.0f)  return 127;
    if (c <= -127.0f) return -127;
    return static_cast<int8_t>(rintf(c));
}

__device__ __forceinline__ uint32_t bw_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ void bw_ld4_bf16_or_dt(const void* p, const bw::TensorView& tv,
                                                  int64_t row_off, int64_t ls, int64_t c0,
                                                  bool bf16_vec4, float out[4]) {
    if (bf16_vec4) {
        const uint2 v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(p) + row_off + c0);
        out[0] = bw::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        out[1] = bw::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
        out[2] = bw::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        out[3] = bw::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = bw::ld_dt(tv.dtype, p, row_off + (c0 + j) * ls);
    }
}

__device__ __forceinline__ void bw_st4_bf16_or_dt(void* p, const bw::TensorView& tv,
                                                  int64_t row_off, int64_t ls, int64_t c0,
                                                  bool bf16_vec4, const float in[4]) {
    if (bf16_vec4) {
        uint2 v;
        v.x = static_cast<uint32_t>(bw::f32_to_bf16(in[0])) |
              (static_cast<uint32_t>(bw::f32_to_bf16(in[1])) << 16);
        v.y = static_cast<uint32_t>(bw::f32_to_bf16(in[2])) |
              (static_cast<uint32_t>(bw::f32_to_bf16(in[3])) << 16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(p) + row_off + c0) = v;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            bw::st_dt(tv.dtype, p, row_off + (c0 + j) * ls, in[j]);
    }
}

__device__ __forceinline__ void bw_st4_i8(int8_t* q, int64_t qb, int64_t qs, int64_t c0,
                                          bool q_vec4, const float v[4], float inv) {
    const int8_t b0 = bw_quant_i8_val(v[0], inv);
    const int8_t b1 = bw_quant_i8_val(v[1], inv);
    const int8_t b2 = bw_quant_i8_val(v[2], inv);
    const int8_t b3 = bw_quant_i8_val(v[3], inv);
    if (q_vec4) {
        *reinterpret_cast<uint32_t*>(q + qb + c0) = bw_pack4_i8(b0, b1, b2, b3);
    } else {
        q[qb + (c0 + 0) * qs] = b0;
        q[qb + (c0 + 1) * qs] = b1;
        q[qb + (c0 + 2) * qs] = b2;
        q[qb + (c0 + 3) * qs] = b3;
    }
}

static inline bool is_bf16_vec4_ok(const RadTensor* t, int64_t cols) {
    if (!t || t->dtype != RAD_BF16) return false;
    if ((reinterpret_cast<uintptr_t>(t->data) & 7u) != 0u) return false;
    if (t->rank == 1) return t->stride[0] == 1 && (cols & 3) == 0;
    if (t->rank >= 2 && t->stride[t->rank - 1] == 1) {
        for (int i = 0; i < static_cast<int>(t->rank) - 1; ++i)
            if ((t->stride[i] & 3) != 0) return false;
        return (cols & 3) == 0;
    }
    return false;
}

static inline bool is_i8_vec4_ok(const RadTensor* t, int64_t cols) {
    if (!t || t->dtype != RAD_I8) return false;
    if ((reinterpret_cast<uintptr_t>(t->data) & 3u) != 0u) return false;
    if (t->rank >= 2 && t->stride[t->rank - 1] == 1) {
        for (int i = 0; i < static_cast<int>(t->rank) - 1; ++i)
            if ((t->stride[i] & 3) != 0) return false;
        return (cols & 3) == 0;
    }
    return false;
}

__device__ __forceinline__ float bw_silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float bw_sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ================================================================== 1. had_quant_act_i8g */

template <int kHalves>
__global__ __launch_bounds__(128, 6) void bw_had_quant_act_i8g_kernel(
    const void* __restrict__ x, bw::TensorView xv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ s, bw::TensorView sv,
    int64_t rows, int64_t n, bool x_vec4, bool q_vec4) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp = n / kGroup;
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane     = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r  = wid / ngrp;
    const int64_t gi = wid % ngrp;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);

    float v[kHalves][4];
    float amax = 0.0f;

#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
        bw_ld4_bf16_or_dt(x, xv, xb, xs, c0, x_vec4, v[h]);
        bw_fwht128_warp(v[h], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[h][j]));
    }

    amax = bw::warp_max_f32(amax);
    float sc, inv;
    bw_i8_scale_inv(amax, &sc, &inv);

#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
        bw_st4_i8(q, qb, qs, c0, q_vec4, v[h], inv);
    }

    if (lane == 0) {
        const int64_t sb = bw::rowoff(sv, r, ngrp);
        bw::st_dt(sv.dtype, s, sb + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 2. rmsnorm_had_quant_i8g
 *
 * NOTE: `x`, `res`, and `ob` are deliberately NOT `__restrict__` because callers legally alias
 * `res == ob` (or `x == ob` when `res == nullptr`). All 4 `src` elements are loaded into registers
 * BEFORE writing `ob` so aliasing is 100% race-free and UB-free (P1-3).
 */
template <int kHalves, int kThreads>
__global__ __launch_bounds__(256, 4) void bw_rmsnorm_had_quant_i8g_kernel(
    const void* x, bw::TensorView xv,
    void* res, bw::TensorView rv,
    const void* __restrict__ w, bw::TensorView wv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ s, bw::TensorView sv,
    void* ob, bw::TensorView obv,
    int64_t rows, int64_t n, float eps, float wadd, uint32_t act_dt,
    bool x_vec4, bool r_vec4, bool w_vec4, bool ob_vec4, bool q_vec4) {
    constexpr int64_t kGroup = 128 * kHalves;
    constexpr int kWarps     = kThreads / 32;
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t rb = res ? bw::rowoff(rv, r, n) : 0;
    const int64_t rs = res ? bw::laststride(rv) : 1;
    const int64_t ws = bw::laststride(wv);

    /* Pass 1: vectorized 4-element-per-thread sum of squares (and optional in-place residual add). */
    float ss = 0.0f;
    const int64_t n4 = n >> 2;
    for (int64_t i4 = threadIdx.x; i4 < n4; i4 += kThreads) {
        const int64_t c0 = i4 << 2;
        float xv4[4];
        bw_ld4_bf16_or_dt(x, xv, xb, xs, c0, x_vec4, xv4);
        if (res) {
            float rv4[4];
            bw_ld4_bf16_or_dt(res, rv, rb, rs, c0, r_vec4, rv4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sum = bw::round_dt(rv.dtype, xv4[j] + rv4[j]);
                rv4[j] = sum;
                ss = fmaf(sum, sum, ss);
            }
            bw_st4_bf16_or_dt(res, rv, rb, rs, c0, r_vec4, rv4);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) ss = fmaf(xv4[j], xv4[j], ss);
        }
    }
    const float total_ss = bw::block_sum_f32<kThreads>(ss);
    const float inv_rms  = rsqrtf(total_ss / static_cast<float>(n) + eps);

    /* Pass 2: per-group RMSNorm + narrow + optional out_bf16 + FWHT-128 + int8 quant. */
    const int64_t ngrp = n / kGroup;
    const int64_t qb   = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t obb  = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs  = ob ? bw::laststride(obv) : 1;

    for (int64_t gi = wid; gi < ngrp; gi += kWarps) {
        float v[kHalves][4];
        float amax = 0.0f;
#pragma unroll
        for (int h = 0; h < kHalves; ++h) {
            const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
            float src4[4], w4[4];
            if (res) bw_ld4_bf16_or_dt(res, rv, rb, rs, c0, r_vec4, src4);
            else     bw_ld4_bf16_or_dt(x,   xv, xb, xs, c0, x_vec4, src4);
            bw_ld4_bf16_or_dt(w, wv, 0, ws, c0, w_vec4, w4);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[h][j] = bw::round_dt(act_dt, src4[j] * inv_rms * (w4[j] + wadd));
            if (ob) bw_st4_bf16_or_dt(ob, obv, obb, obs, c0, ob_vec4, v[h]);
            bw_fwht128_warp(v[h], lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[h][j]));
        }

        amax = bw::warp_max_f32(amax);
        float sc, inv;
        bw_i8_scale_inv(amax, &sc, &inv);

#pragma unroll
        for (int h = 0; h < kHalves; ++h) {
            const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
            bw_st4_i8(q, qb, qs, c0, q_vec4, v[h], inv);
        }
        if (lane == 0)
            bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 3. gated_had_quant_i8g,
 *                                                                       swiglu_clamped_had_quant_i8g,
 *                                                                       & gate_had_quant_i8g */

/* Unified kernel for packed [gate|up] (`x_sep == nullptr`) and separate (`x_sep != nullptr`).
 * act: 0=silu, 1=sigmoid, 2=none, 3=swiglu_clamped(limit), 4=situ(gcap, ucap). */
template <int kHalves>
__global__ __launch_bounds__(128, 6) void bw_gate_had_quant_i8g_kernel(
    const void* __restrict__ ga, bw::TensorView gav,
    const void* __restrict__ x_sep, bw::TensorView xv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ s, bw::TensorView sv,
    void* __restrict__ ob, bw::TensorView obv,
    int64_t rows, int64_t n, int act, float limit, float gcap, float ucap, int64_t x_groups,
    uint32_t act_dt, bool ga_vec4, bool x_vec4, bool ob_vec4, bool q_vec4) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp = n / kGroup;
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane     = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r   = wid / ngrp;
    const int64_t gi  = wid % ngrp;
    const int64_t xk  = (x_groups > 1) ? (n / x_groups) : n;
    const int64_t gb  = bw::rowoff(gav, r, x_sep ? n : 2 * n), gs = bw::laststride(gav);
    const int64_t xb  = (x_sep && x_groups <= 1) ? bw::rowoff(xv, r, n) : 0;
    const int64_t xs  = x_sep ? bw::laststride(xv) : 1;
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0, obs = ob ? bw::laststride(obv) : 1;

    float v[kHalves][4];
    float amax = 0.0f;

#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
        float g4[4], u4[4];
        bw_ld4_bf16_or_dt(ga, gav, gb, gs, c0, ga_vec4, g4);
        if (x_sep) {
            if (x_groups > 1) {
                const int64_t xg  = c0 / xk;
                const int64_t xc0 = c0 - xg * xk;
                const int64_t xbg = bw::rowoff(xv, xg * rows + r, xk);
                bw_ld4_bf16_or_dt(x_sep, xv, xbg, xs, xc0, x_vec4, u4);
            } else {
                bw_ld4_bf16_or_dt(x_sep, xv, xb, xs, c0, x_vec4, u4);
            }
        } else {
            bw_ld4_bf16_or_dt(ga, gav, gb, gs, n + c0, ga_vec4, u4);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = g4[j], u = u4[j], prod;
            if (act == 0) {
                prod = bw_silu_f(g) * u;
            } else if (act == 1) {
                prod = bw_sigmoid_f(g) * u;
            } else if (act == 3) {
                if (g > limit)  g = limit;
                if (u > limit)  u = limit;
                if (u < -limit) u = -limit;
                prod = bw_silu_f(g) * u;
            } else if (act == 4) {
                const float ga_c = (gcap > 0.0f) ? (gcap * tanhf(g / gcap)) : g;
                const float up_c = (ucap > 0.0f) ? (ucap * tanhf(u / ucap)) : u;
                prod = (ga_c * bw_sigmoid_f(g)) * up_c;
            } else {
                prod = g * u;
            }
            v[h][j] = bw::round_dt(act_dt, prod);
        }
        if (ob) bw_st4_bf16_or_dt(ob, obv, obb, obs, c0, ob_vec4, v[h]);
        bw_fwht128_warp(v[h], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[h][j]));
    }

    amax = bw::warp_max_f32(amax);
    float sc, inv;
    bw_i8_scale_inv(amax, &sc, &inv);

#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
        bw_st4_i8(q, qb, qs, c0, q_vec4, v[h], inv);
    }
    if (lane == 0)
        bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
}

/* ================================================================== 4. quant_act_i8g */

__global__ __launch_bounds__(128, 6) void bw_quant_act_i8g_kernel(
    const void* __restrict__ x, bw::TensorView xv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ s, bw::TensorView sv,
    int64_t rows, int64_t n, int64_t group, bool x_vec4, bool q_vec4) {
    const int64_t ngrp = (n + group - 1) / group;
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane     = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r  = wid / ngrp;
    const int64_t gi = wid % ngrp;
    const int64_t k0 = gi * group;
    const int64_t k1 = (k0 + group < n) ? (k0 + group) : n;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);

    const bool fast128 = (k1 - k0 == 128) && x_vec4 && q_vec4;
    if (fast128) {
        float v[4];
        const int64_t c0 = k0 + lane * 4;
        bw_ld4_bf16_or_dt(x, xv, xb, xs, c0, true, v);
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = bw::warp_max_f32(amax);
        float sc, inv;
        bw_i8_scale_inv(amax, &sc, &inv);
        bw_st4_i8(q, qb, qs, c0, true, v, inv);
        if (lane == 0)
            bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
        return;
    }

    float amax = 0.0f;
    for (int64_t c = k0 + lane; c < k1; c += 32)
        amax = fmaxf(amax, fabsf(bw::ld_dt(xv.dtype, x, xb + c * xs)));
    amax = bw::warp_max_f32(amax);
    float sc, inv;
    bw_i8_scale_inv(amax, &sc, &inv);

    for (int64_t c = k0 + lane; c < k1; c += 32)
        q[qb + c * qs] = bw_quant_i8_val(bw::ld_dt(xv.dtype, x, xb + c * xs), inv);
    if (lane == 0)
        bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
}

/* ================================================================== 5. quant_act_i8
 *
 * Vectorized 4-element-per-thread loads & packed uint32_t stores in `i8_step_pos` order
 * (since `i8_step_pos(c)` only swaps 4-byte dwords 1 and 2 within every 16-byte chunk,
 * `i8_step_pos(4*t + j) == i8_step_pos(4*t) + j` for j=0..3!).
 */
template <int kThreads>
__global__ __launch_bounds__(256, 4) void bw_quant_act_i8_kernel(
    const void* __restrict__ x, bw::TensorView xv,
    int8_t* __restrict__ q, bw::TensorView qv,
    void* __restrict__ s, bw::TensorView sv,
    void* __restrict__ asum, bw::TensorView asv,
    int64_t rows, int64_t n, int64_t group, int64_t mpad,
    bool x_vec4, bool q_vec4) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb = bw::rowoff(qv, r, n);
    const int64_t n4 = n >> 2;

    float amax = 0.0f;
    for (int64_t i4 = threadIdx.x; i4 < n4; i4 += kThreads) {
        float v[4];
        bw_ld4_bf16_or_dt(x, xv, xb, xs, i4 << 2, x_vec4, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = bw::block_max_f32<kThreads>(amax);
    const float sc  = fmaxf(amax, 1.0e-8f) * (1.0f / 127.0f);
    const float inv = 1.0f / sc;

    if (threadIdx.x == 0) {
        bw::st_dt(sv.dtype, s, bw::offlin(sv, r), sc);
    }

    if (!asum) {
        for (int64_t i4 = threadIdx.x; i4 < n4; i4 += kThreads) {
            const int64_t c0 = i4 << 2;
            float v[4];
            bw_ld4_bf16_or_dt(x, xv, xb, xs, c0, x_vec4, v);
            const int64_t dst = bw_iqr::i8_step_pos(c0);
            bw_st4_i8(q, qb, 1, dst, q_vec4, v, inv);
        }
        return;
    }

    /* Group-parallel pass: 1 warp per group writes 4-byte packed i8 + accumulates exact asum. */
    constexpr int kWarps = kThreads / 32;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ngrp = n / group;
    const int64_t g4   = group >> 2;

    for (int64_t gi = wid; gi < ngrp; gi += kWarps) {
        const int64_t k0 = gi * group;
        int32_t sum = 0;
        for (int64_t t = lane; t < g4; t += 32) {
            const int64_t c0 = k0 + (t << 2);
            float v[4];
            bw_ld4_bf16_or_dt(x, xv, xb, xs, c0, x_vec4, v);
            const int8_t b0 = bw_quant_i8_val(v[0], inv);
            const int8_t b1 = bw_quant_i8_val(v[1], inv);
            const int8_t b2 = bw_quant_i8_val(v[2], inv);
            const int8_t b3 = bw_quant_i8_val(v[3], inv);
            const int64_t dst = bw_iqr::i8_step_pos(c0);
            if (q_vec4) {
                *reinterpret_cast<uint32_t*>(q + qb + dst) = bw_pack4_i8(b0, b1, b2, b3);
            } else {
                q[qb + dst + 0] = b0; q[qb + dst + 1] = b1;
                q[qb + dst + 2] = b2; q[qb + dst + 3] = b3;
            }
            sum += static_cast<int32_t>(b0) + static_cast<int32_t>(b1) +
                   static_cast<int32_t>(b2) + static_cast<int32_t>(b3);
        }
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if (lane == 0) {
            bw::st_dt(asv.dtype, asum, bw::offlin(asv, gi * mpad + r), static_cast<float>(sum));
        }
    }
}

uint32_t parse_act_dt(const char* d) {
    if (!d) return RAD_BF16;
    if (std::strcmp(d, "f16") == 0) return RAD_F16;
    if (std::strcmp(d, "f32") == 0) return RAD_F32;
    return RAD_BF16;
}

int parse_gate_act(const RadArgs* a, int dflt) {
    const char* act_s = rad_args_gets_or(a, "act", nullptr);
    if (!act_s) {
        const int mode = static_cast<int>(rad_args_geti_or(a, "mode", dflt));
        if (mode >= 0 && mode <= 2) return mode;
        return -1;
    }
    if (std::strcmp(act_s, "silu") == 0)    return 0;
    if (std::strcmp(act_s, "sigmoid") == 0) return 1;
    if (std::strcmp(act_s, "none") == 0)    return 2;
    if (std::strcmp(act_s, "situ") == 0)    return 4;
    return -1;
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int bw_rad_had_quant_act_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tx = rad_arg_in(a, 0);
    const RadTensor* tq = rad_arg_in(a, 1);
    const RadTensor* ts = rad_arg_in(a, 2);
    if (!tx || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tx));
    const int64_t g = rad_args_geti_or(a, "group", 128);
    if (n <= 0 || (g != 128 && g != 256) || (n % g) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tx, n);
    const int64_t ngrp = n / g;
    if (rows <= 0 || rad_tensor_numel(tq) < rows * n || rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;

    const bool x_vec4 = is_bf16_vec4_ok(tx, n);
    const bool q_vec4 = is_i8_vec4_ok(tq, n);
    const int64_t total_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((total_warps * 32 + 127) / 128);
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_had_quant_act_i8g");

    if (g == 256) {
        bw_had_quant_act_i8g_kernel<2><<<grid, 128, 0, cs>>>(
            tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts), rows, n, x_vec4, q_vec4);
    } else {
        bw_had_quant_act_i8g_kernel<1><<<grid, 128, 0, cs>>>(
            tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts), rows, n, x_vec4, q_vec4);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = rad_arg_in(a, 0);
    const RadTensor* tr  = rad_arg_in(a, 1);  /* optional residual (INOUT) */
    const RadTensor* tw  = rad_arg_in(a, 2);
    const RadTensor* tq  = rad_arg_in(a, 3);
    const RadTensor* ts  = rad_arg_in(a, 4);
    const RadTensor* tob = rad_arg_in(a, 5);  /* optional out_bf16 */
    if (!tx || !tw || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tx));
    const int64_t g = rad_args_geti_or(a, "group", 128);
    if (n <= 0 || (g != 128 && g != 256) || (n % g) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tx, n);
    const int64_t ngrp = n / g;
    if (rows <= 0 || rad_tensor_numel(tw) < n || rad_tensor_numel(tq) < rows * n ||
        rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;
    if (tr  && rad_tensor_numel(tr)  < rows * n) return RAD_E_SHAPE;
    if (tob && rad_tensor_numel(tob) < rows * n) return RAD_E_SHAPE;

    const float eps       = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd      = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const uint32_t act_dt = parse_act_dt(rad_args_gets_or(a, "dtype", "bf16"));

    const bool x_vec4  = is_bf16_vec4_ok(tx, n);
    const bool r_vec4  = tr  ? is_bf16_vec4_ok(tr, n) : false;
    const bool w_vec4  = is_bf16_vec4_ok(tw, n);
    const bool ob_vec4 = tob ? is_bf16_vec4_ok(tob, n) : false;
    const bool q_vec4  = is_i8_vec4_ok(tq, n);

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_rmsnorm_had_quant_i8g");
    constexpr int kT = 256;
    if (g == 256) {
        bw_rmsnorm_had_quant_i8g_kernel<2, kT><<<static_cast<unsigned>(rows), kT, 0, cs>>>(
            tx->data, bw::make_view(tx),
            tr ? tr->data : nullptr, bw::make_view(tr),
            tw->data, bw::make_view(tw),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, eps, wadd, act_dt, x_vec4, r_vec4, w_vec4, ob_vec4, q_vec4);
    } else {
        bw_rmsnorm_had_quant_i8g_kernel<1, kT><<<static_cast<unsigned>(rows), kT, 0, cs>>>(
            tx->data, bw::make_view(tx),
            tr ? tr->data : nullptr, bw::make_view(tr),
            tw->data, bw::make_view(tw),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, eps, wadd, act_dt, x_vec4, r_vec4, w_vec4, ob_vec4, q_vec4);
    }
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_gated_had_quant(const RadArgs* a, RadStream s, int act, float limit,
                                     float gcap, float ucap, const char* tag) {
    const RadTensor* tgu = rad_arg_in(a, 0);
    const RadTensor* tq  = rad_arg_in(a, 1);
    const RadTensor* ts  = rad_arg_in(a, 2);
    const RadTensor* tob = rad_arg_in(a, 3);  /* optional out_bf16 */
    if (!tgu || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    const int64_t g = rad_args_geti_or(a, "group", 128);
    if (n <= 0 || (g != 128 && g != 256) || (n % g) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tgu, 2 * n);
    const int64_t ngrp = n / g;
    if (rows <= 0 || rad_tensor_numel(tq) < rows * n || rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;
    if (tob && rad_tensor_numel(tob) < rows * n) return RAD_E_SHAPE;

    const uint32_t act_dt = parse_act_dt(rad_args_gets_or(a, "dtype", "bf16"));
    const bool ga_vec4 = is_bf16_vec4_ok(tgu, 2 * n);
    const bool ob_vec4 = tob ? is_bf16_vec4_ok(tob, n) : false;
    const bool q_vec4  = is_i8_vec4_ok(tq, n);

    const int64_t total_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((total_warps * 32 + 127) / 128);
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error(tag);

    if (g == 256) {
        bw_gate_had_quant_i8g_kernel<2><<<grid, 128, 0, cs>>>(
            tgu->data, bw::make_view(tgu), nullptr, bw::TensorView{},
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, limit, gcap, ucap, 1, act_dt, ga_vec4, false, ob_vec4, q_vec4);
    } else {
        bw_gate_had_quant_i8g_kernel<1><<<grid, 128, 0, cs>>>(
            tgu->data, bw::make_view(tgu), nullptr, bw::TensorView{},
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, limit, gcap, ucap, 1, act_dt, ga_vec4, false, ob_vec4, q_vec4);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gated_had_quant_i8g(const RadArgs* a, RadStream s) {
    const float gcap = static_cast<float>(rad_args_getf_or(a, "gate_cap", 0.0));
    const float ucap = static_cast<float>(rad_args_getf_or(a, "up_cap", 0.0));
    if (!(gcap >= 0.0f) || !(ucap >= 0.0f) || !std::isfinite(gcap) || !std::isfinite(ucap))
        return RAD_E_INVAL;
    const int act = parse_gate_act(a, 0);
    if (act < 0) return RAD_E_UNSUPPORTED;
    if (act != 4 && (gcap != 0.0f || ucap != 0.0f)) return RAD_E_UNSUPPORTED;
    return bw_launch_gated_had_quant(a, s, act, 0.0f, gcap, ucap, "bw_gated_had_quant_i8g");
}

extern "C" int bw_rad_swiglu_clamped_had_quant_i8g(const RadArgs* a, RadStream s) {
    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 7.0));
    if (!std::isfinite(limit) || limit <= 0.0f) return RAD_E_INVAL;
    return bw_launch_gated_had_quant(a, s, 3, limit, 0.0f, 0.0f, "bw_swiglu_clamped_had_quant_i8g");
}

extern "C" int bw_rad_gate_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tg  = rad_arg_in(a, 0);
    const RadTensor* tx  = rad_arg_in(a, 1);
    const RadTensor* tq  = rad_arg_in(a, 2);
    const RadTensor* ts  = rad_arg_in(a, 3);
    const RadTensor* tob = rad_arg_in(a, 4);  /* optional out_bf16 */
    if (!tg || !tx || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tx));
    const int64_t g = rad_args_geti_or(a, "group", 128);
    const int64_t x_groups = rad_args_geti_or(a, "x_groups", 1);
    if (n <= 0 || (g != 128 && g != 256) || (n % g) != 0 || x_groups < 1 || (n % x_groups) != 0)
        return RAD_E_SHAPE;
    const int64_t xk = n / x_groups;
    if (x_groups > 1 && (xk % g) != 0) return RAD_E_SHAPE;
    const int64_t x_nel = rad_tensor_numel(tx);
    if ((x_nel % n) != 0) return RAD_E_SHAPE;
    const int64_t rows = x_nel / n;
    const int64_t ngrp = n / g;
    if (rows <= 0 || rad_tensor_numel(tg) < rows * n || rad_tensor_numel(tq) < rows * n ||
        rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;
    if (x_groups > 1 && (tx->rank != 2 || tx->shape[0] != x_groups * rows || tx->shape[1] != xk))
        return RAD_E_SHAPE;
    if (tob && rad_tensor_numel(tob) < rows * n) return RAD_E_SHAPE;

    const int act = parse_gate_act(a, 0);
    if (act < 0 || act == 4) return RAD_E_UNSUPPORTED;
    const uint32_t act_dt = parse_act_dt(rad_args_gets_or(a, "dtype", "bf16"));

    const bool ga_vec4 = is_bf16_vec4_ok(tg, n);
    const bool x_vec4  = is_bf16_vec4_ok(tx, xk);
    const bool ob_vec4 = tob ? is_bf16_vec4_ok(tob, n) : false;
    const bool q_vec4  = is_i8_vec4_ok(tq, n);

    const int64_t total_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((total_warps * 32 + 127) / 128);
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gate_had_quant_i8g");

    if (g == 256) {
        bw_gate_had_quant_i8g_kernel<2><<<grid, 128, 0, cs>>>(
            tg->data, bw::make_view(tg), tx->data, bw::make_view(tx),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, 0.0f, 0.0f, 0.0f, x_groups, act_dt, ga_vec4, x_vec4, ob_vec4, q_vec4);
    } else {
        bw_gate_had_quant_i8g_kernel<1><<<grid, 128, 0, cs>>>(
            tg->data, bw::make_view(tg), tx->data, bw::make_view(tx),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, 0.0f, 0.0f, 0.0f, x_groups, act_dt, ga_vec4, x_vec4, ob_vec4, q_vec4);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_quant_act_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tx = rad_arg_in(a, 0);
    const RadTensor* tq = rad_arg_in(a, 1);
    const RadTensor* ts = rad_arg_in(a, 2);
    if (!tx || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tx));
    if (n <= 0) return RAD_E_SHAPE;
    int64_t g = rad_args_geti_or(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t rows = bw::tensor_rows_for(tx, n);
    const int64_t ngrp = (n + g - 1) / g;
    if (rows <= 0 || rad_tensor_numel(tq) < rows * n || rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;

    const bool x_vec4 = is_bf16_vec4_ok(tx, n);
    const bool q_vec4 = is_i8_vec4_ok(tq, n);
    const int64_t total_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((total_warps * 32 + 127) / 128);
    bw::drain_stale_error("bw_quant_act_i8g");
    bw_quant_act_i8g_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
        ts->data, bw::make_view(ts), rows, n, g, x_vec4, q_vec4);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_quant_act_i8(const RadArgs* a, RadStream s) {
    const RadTensor* tx = rad_arg_in(a, 0);
    const RadTensor* tq = rad_arg_in(a, 1);
    const RadTensor* ts = rad_arg_in(a, 2);
    const RadTensor* ta = rad_arg_in(a, 3);  /* optional group-major asum */
    if (!tx || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;
    if (tq->rank > 0 && tq->stride[tq->rank - 1] != 1) return RAD_E_STRIDE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tx));
    if (n <= 0 || (n % 16) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tx, n);
    if (rows <= 0 || rad_tensor_numel(tq) < rows * n || rad_tensor_numel(ts) < rows)
        return RAD_E_SHAPE;

    const int64_t g    = ta ? rad_args_geti_or(a, "group", 0) : 0;
    const int64_t mpad = (rows + 15) / 16 * 16;
    if (ta && (g <= 0 || (g % 4) != 0 || (n % g) != 0 || rad_tensor_numel(ta) < (n / g) * mpad))
        return RAD_E_SHAPE;

    const bool x_vec4 = is_bf16_vec4_ok(tx, n);
    const bool q_vec4 = is_i8_vec4_ok(tq, n);
    bw::drain_stale_error("bw_quant_act_i8");
    constexpr int kT = 256;
    bw_quant_act_i8_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
        ts->data, bw::make_view(ts),
        ta ? ta->data : nullptr, bw::make_view(ta),
        rows, n, g, mpad, x_vec4, q_vec4);
    return bw::check_cuda(cudaGetLastError());
}
