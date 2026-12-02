/* bw_quant_act.cu -- Register-resident warp-shuffle FWHT-128 and INT8 activation quantizers
 * for NVIDIA Blackwell sm_120:
 *   - `bw_rad_had_quant_act_i8g`     (FWHT-128 + per-group symmetric int8, group=128 or 256 IQ8R)
 *   - `bw_rad_rmsnorm_had_quant_i8g` (fused optional residual add + RMSNorm + FWHT-128 + int8 quant)
 *   - `bw_rad_gated_had_quant_i8g`   (fused [gate|up] silu/sigmoid + FWHT-128 + int8 quant)
 *   - `bw_rad_gate_had_quant_i8g`    (fused separate gate * x silu/sigmoid/none + FWHT-128 + int8)
 *   - `bw_rad_quant_act_i8g`         (unrotated per-group symmetric int8, row-major)
 *   - `bw_rad_quant_act_i8`          (per-row symmetric int8 in i8_step_pos order + optional asum)
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

#include <cmath>
#include <cstring>

namespace {

/* ================================================================== warp-shuffle FWHT-128 */

/* Unnormalised width-128 Walsh-Hadamard transform completely in registers (zero shared memory,
 * zero __syncthreads()): 32 lanes x 4 contiguous floats per lane = 128 elements.
 * Ascending butterfly strides 1, 2 (in-lane) and 4, 8, 16, 32, 64 (cross-lane __shfl_xor_sync),
 * bit-identical to libref/ref_quant.cpp::fwht(buf, 128) and libr4d/r4d_fwht.h. */
__device__ __forceinline__ void bw_fwht128_warp(float v[4], int lane) {
    /* Stride 1 (in-lane) */
    {
        const float a0 = v[0], b0 = v[1];
        v[0] = a0 + b0; v[1] = a0 - b0;
        const float a2 = v[2], b2 = v[3];
        v[2] = a2 + b2; v[3] = a2 - b2;
    }
    /* Stride 2 (in-lane) */
    {
        const float a0 = v[0], b0 = v[2];
        v[0] = a0 + b0; v[2] = a0 - b0;
        const float a1 = v[1], b1 = v[3];
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    /* Strides 4, 8, 16, 32, 64 (cross-lane masks 1, 2, 4, 8, 16) */
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const uint32_t sm = (lane & mask) ? 0x80000000u : 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = __uint_as_float(__float_as_uint(v[j]) ^ sm) + o;
        }
    }
}

__device__ __forceinline__ int8_t bw_quant_i8_val(float v, float inv) {
    float c = v * inv;
    if (c > 127.0f)  c = 127.0f;
    if (c < -127.0f) c = -127.0f;
    return static_cast<int8_t>(rintf(c));
}

__device__ __forceinline__ float bw_sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bw_silu_f(float x) {
    return x * bw_sigmoid_f(x);
}

/* ================================================================== 1. had_quant_act_i8g */

/* 1 warp per (row, group): handles group=128 (H=1) and group=256 IQ8R (H=2, two FWHT-128 halves
 * sharing one absmax scale). */
template <int kHalves>
__global__ void bw_had_quant_act_i8g_kernel(const void* __restrict__ x, bw::TensorView xv,
                                            int8_t* __restrict__ q, bw::TensorView qv,
                                            void* __restrict__ s, bw::TensorView sv,
                                            int64_t rows, int64_t n) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp = n / kGroup;
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane     = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r  = wid / ngrp;
    const int64_t gi = wid % ngrp;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t xs = bw::laststride(xv);
    const int64_t qb = bw::rowoff(qv, r, n);
    const int64_t qs = bw::laststride(qv);

    float v[kHalves][4];
    float amax = 0.0f;

#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[h][j] = bw::ld_dt(xv.dtype, x, xb + (c0 + j) * xs);
        bw_fwht128_warp(v[h], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[h][j]));
    }

    amax = bw::warp_max_f32(amax);
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;

    const bool fast_q = (qs == 1 && ((qb & 3) == 0) &&
                         (reinterpret_cast<uintptr_t>(q) & 3u) == 0);
#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
        if (fast_q) {
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(bw_quant_i8_val(v[h][0], inv))))
              | (static_cast<uint32_t>(static_cast<uint8_t>(bw_quant_i8_val(v[h][1], inv))) << 8)
              | (static_cast<uint32_t>(static_cast<uint8_t>(bw_quant_i8_val(v[h][2], inv))) << 16)
              | (static_cast<uint32_t>(static_cast<uint8_t>(bw_quant_i8_val(v[h][3], inv))) << 24);
            *reinterpret_cast<uint32_t*>(q + qb + c0) = packed;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                q[qb + (c0 + j) * qs] = bw_quant_i8_val(v[h][j], inv);
        }
    }

    if (lane == 0) {
        bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 2. rmsnorm_had_quant_i8g */

/* 1 block = 256 threads (8 warps) per row.
 * Pass 1: optional residual update `res = rd(x + res)` + sum-of-squares over narrowed source.
 * Pass 2: each warp handles one group (128 or 256) -> RMSNorm -> rd(dtype) -> optional out_bf16
 *         -> register FWHT-128 -> symmetric int8 quant -> q, scale. */
template <int kHalves>
__global__ void bw_rmsnorm_had_quant_i8g_kernel(const void* __restrict__ x, bw::TensorView xv,
                                                void* __restrict__ res, bw::TensorView rv,
                                                const void* __restrict__ w, bw::TensorView wv,
                                                int8_t* __restrict__ q, bw::TensorView qv,
                                                void* __restrict__ s, bw::TensorView sv,
                                                void* __restrict__ ob, bw::TensorView obv,
                                                int64_t rows, int64_t n,
                                                float eps, float wadd, uint32_t act_dt) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    constexpr int64_t kGroup = 128 * kHalves;

    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t rb = res ? bw::rowoff(rv, r, n) : 0;
    const int64_t rs = res ? bw::laststride(rv) : 1;
    const int64_t ws = bw::laststride(wv);

    /* Pass 1: residual add + sum of squares (over the narrowed residual sum, matching libref). */
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        float src = bw::ld_dt(xv.dtype, x, xb + i * xs);
        if (res) {
            const float sum = src + bw::ld_dt(rv.dtype, res, rb + i * rs);
            bw::st_dt(rv.dtype, res, rb + i * rs, sum);
            src = bw::round_dt(rv.dtype, sum);
        }
        ss += src * src;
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
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c0 + j;
                const float src = res ? bw::ld_dt(rv.dtype, res, rb + c * rs)
                                      : bw::ld_dt(xv.dtype, x, xb + c * xs);
                const float g   = bw::ld_dt(wv.dtype, w, c * ws) + wadd;
                const float nrm = bw::round_dt(act_dt, src * inv_rms * g);
                if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, nrm);
                v[h][j] = nrm;
            }
            bw_fwht128_warp(v[h], lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[h][j]));
        }

        amax = bw::warp_max_f32(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;

#pragma unroll
        for (int h = 0; h < kHalves; ++h) {
            const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                q[qb + (c0 + j) * qs] = bw_quant_i8_val(v[h][j], inv);
        }
        if (lane == 0) {
            bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
        }
    }
}

/* ================================================================== 3. gated_had_quant_i8g & gate_had_quant_i8g */

/* Unified kernel for both packed [gate|up] (`gated_had_quant_i8g`, x_sep == nullptr) and
 * separate (`gate_had_quant_i8g`, x_sep != nullptr). act: 0=silu, 1=sigmoid, 2=none. */
template <int kHalves>
__global__ void bw_gate_had_quant_i8g_kernel(const void* __restrict__ ga, bw::TensorView gav,
                                             const void* __restrict__ x_sep, bw::TensorView xv,
                                             int8_t* __restrict__ q, bw::TensorView qv,
                                             void* __restrict__ s, bw::TensorView sv,
                                             void* __restrict__ ob, bw::TensorView obv,
                                             int64_t rows, int64_t n, int act, uint32_t act_dt) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp = n / kGroup;
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane     = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r  = wid / ngrp;
    const int64_t gi = wid % ngrp;
    const int64_t gb = bw::rowoff(gav, r, x_sep ? n : 2 * n), gs = bw::laststride(gav);
    const int64_t xb = x_sep ? bw::rowoff(xv, r, n) : 0, xs = x_sep ? bw::laststride(xv) : 1;
    const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0, obs = ob ? bw::laststride(obv) : 1;

    float v[kHalves][4];
    float amax = 0.0f;

#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t c = c0 + j;
            const float g = bw::ld_dt(gav.dtype, ga, gb + c * gs);
            const float u = x_sep ? bw::ld_dt(xv.dtype, x_sep, xb + c * xs)
                                  : bw::ld_dt(gav.dtype, ga, gb + (n + c) * gs);
            float prod;
            if (act == 0)      prod = bw_silu_f(g) * u;
            else if (act == 1) prod = bw_sigmoid_f(g) * u;
            else               prod = g * u;
            const float rd = bw::round_dt(act_dt, prod);
            if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, rd);
            v[h][j] = rd;
        }
        bw_fwht128_warp(v[h], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[h][j]));
    }

    amax = bw::warp_max_f32(amax);
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;

#pragma unroll
    for (int h = 0; h < kHalves; ++h) {
        const int64_t c0 = gi * kGroup + h * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            q[qb + (c0 + j) * qs] = bw_quant_i8_val(v[h][j], inv);
    }
    if (lane == 0) {
        bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 4. quant_act_i8g */

__global__ void bw_quant_act_i8g_kernel(const void* __restrict__ x, bw::TensorView xv,
                                        int8_t* __restrict__ q, bw::TensorView qv,
                                        void* __restrict__ s, bw::TensorView sv,
                                        int64_t rows, int64_t n, int64_t group) {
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

    float amax = 0.0f;
    for (int64_t c = k0 + lane; c < k1; c += 32)
        amax = fmaxf(amax, fabsf(bw::ld_dt(xv.dtype, x, xb + c * xs)));
    amax = bw::warp_max_f32(amax);
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;

    for (int64_t c = k0 + lane; c < k1; c += 32)
        q[qb + c * qs] = bw_quant_i8_val(bw::ld_dt(xv.dtype, x, xb + c * xs), inv);
    if (lane == 0)
        bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
}

/* ================================================================== 5. quant_act_i8 */

/* 1 block = 256 threads (8 warps) per row.
 * Pass 1: row absmax -> scale = max(amax, 1e-8) / 127.
 * Pass 2: quantize to i8 in i8_step_pos order; if `asum` present, each warp computes per-group
 *         code sum and writes asum[gi * mpad + r]. */
__global__ void bw_quant_act_i8_kernel(const void* __restrict__ x, bw::TensorView xv,
                                       int8_t* __restrict__ q, bw::TensorView qv,
                                       void* __restrict__ s, bw::TensorView sv,
                                       void* __restrict__ asum, bw::TensorView asv,
                                       int64_t rows, int64_t n, int64_t group, int64_t mpad) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb = bw::rowoff(qv, r, n);

    float am = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads)
        am = fmaxf(am, fabsf(bw::ld_dt(xv.dtype, x, xb + i * xs)));
    am = bw::block_max_f32<kThreads>(am);

    const float sc  = fmaxf(am, 1e-8f) / 127.0f;
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) bw::st_dt(sv.dtype, s, bw::rowoff(sv, r, 1), sc);

    if (!asum) {
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
            q[qb + bw_iqr::i8_step_pos(i)] = bw_quant_i8_val(v, inv);
        }
        return;
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ngrp = n / group;
    for (int64_t gi = wid; gi < ngrp; gi += kWarps) {
        int32_t gsum = 0;
        const int64_t k0 = gi * group;
        for (int64_t j = lane; j < group; j += 32) {
            const int64_t c = k0 + j;
            const int8_t code = bw_quant_i8_val(bw::ld_dt(xv.dtype, x, xb + c * xs), inv);
            q[qb + bw_iqr::i8_step_pos(c)] = code;
            gsum += static_cast<int32_t>(code);
        }
        for (int off = 16; off > 0; off >>= 1)
            gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
        if (lane == 0) {
            bw::st_dt(asv.dtype, asum, bw::offlin(asv, gi * mpad + r), static_cast<float>(gsum));
        }
    }
}

uint32_t dtype_from_param(const RadArgs* a, uint32_t fallback) {
    const char* s = rad_args_gets_or(a, "dtype", nullptr);
    if (!s) return fallback;
    if (std::strcmp(s, "bf16") == 0) return RAD_BF16;
    if (std::strcmp(s, "f16")  == 0) return RAD_F16;
    if (std::strcmp(s, "f32")  == 0) return RAD_F32;
    return fallback;
}

}  /* namespace */

/* ================================================================== C ABI launch shims */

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

    bw::drain_stale_error("bw_had_quant_act_i8g");
    const int64_t n_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + 255) / 256);
    if (g == 128) {
        bw_had_quant_act_i8g_kernel<1><<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts), rows, n);
    } else {
        bw_had_quant_act_i8g_kernel<2><<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts), rows, n);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = rad_arg_in(a, 0);
    const RadTensor* res = rad_arg_in(a, 1);  /* optional INOUT */
    const RadTensor* tw  = rad_arg_in(a, 2);
    const RadTensor* tq  = rad_arg_in(a, 3);
    const RadTensor* ts  = rad_arg_in(a, 4);
    const RadTensor* tob = rad_arg_in(a, 5);  /* optional OUT */
    if (!tx || !tw || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tw));
    const int64_t g = rad_args_geti_or(a, "group", 128);
    if (n <= 0 || (g != 128 && g != 256) || (n % g) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tx, n);
    const int64_t ngrp = n / g;
    if (rows <= 0 || rad_tensor_numel(tw) < n || rad_tensor_numel(tq) < rows * n ||
        rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;
    if (res && rad_tensor_numel(res) < rows * n) return RAD_E_SHAPE;
    if (tob && rad_tensor_numel(tob) < rows * n) return RAD_E_SHAPE;

    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const uint32_t act_dt = dtype_from_param(a, tx->dtype);

    bw::drain_stale_error("bw_rmsnorm_had_quant_i8g");
    if (g == 128) {
        bw_rmsnorm_had_quant_i8g_kernel<1><<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
            tx->data, bw::make_view(tx),
            res ? res->data : nullptr, bw::make_view(res),
            tw->data, bw::make_view(tw),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, eps, wadd, act_dt);
    } else {
        bw_rmsnorm_had_quant_i8g_kernel<2><<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
            tx->data, bw::make_view(tx),
            res ? res->data : nullptr, bw::make_view(res),
            tw->data, bw::make_view(tw),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, eps, wadd, act_dt);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gated_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tgu = rad_arg_in(a, 0);
    const RadTensor* tq  = rad_arg_in(a, 1);
    const RadTensor* ts  = rad_arg_in(a, 2);
    const RadTensor* tob = rad_arg_in(a, 3);  /* optional */
    if (!tgu || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tq));
    const int64_t g = rad_args_geti_or(a, "group", 128);
    if (n <= 0 || (g != 128 && g != 256) || (n % g) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tgu, 2 * n);
    const int64_t ngrp = n / g;
    if (rows <= 0 || rad_tensor_numel(tq) < rows * n || rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;
    if (tob && rad_tensor_numel(tob) < rows * n) return RAD_E_SHAPE;

    const char* act_s = rad_args_gets_or(a, "act", "silu");
    int act = -1;
    if (std::strcmp(act_s, "silu") == 0)         act = 0;
    else if (std::strcmp(act_s, "sigmoid") == 0) act = 1;
    if (act < 0) return RAD_E_INVAL;

    const uint32_t act_dt = dtype_from_param(a, tgu->dtype);
    bw::drain_stale_error("bw_gated_had_quant_i8g");
    const int64_t n_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + 255) / 256);
    if (g == 128) {
        bw_gate_had_quant_i8g_kernel<1><<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            tgu->data, bw::make_view(tgu), nullptr, bw::TensorView{},
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, act_dt);
    } else {
        bw_gate_had_quant_i8g_kernel<2><<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            tgu->data, bw::make_view(tgu), nullptr, bw::TensorView{},
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, act_dt);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gate_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tg  = rad_arg_in(a, 0);
    const RadTensor* tx  = rad_arg_in(a, 1);
    const RadTensor* tq  = rad_arg_in(a, 2);
    const RadTensor* ts  = rad_arg_in(a, 3);
    const RadTensor* tob = rad_arg_in(a, 4);  /* optional */
    if (!tg || !tx || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tq));
    const int64_t g = rad_args_geti_or(a, "group", 128);
    if (n <= 0 || (g != 128 && g != 256) || (n % g) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tx, n);
    const int64_t ngrp = n / g;
    if (rows <= 0 || rad_tensor_numel(tg) < rows * n || rad_tensor_numel(tq) < rows * n ||
        rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;
    if (tob && rad_tensor_numel(tob) < rows * n) return RAD_E_SHAPE;

    const char* act_s = rad_args_gets_or(a, "act", "sigmoid");
    int act = -1;
    if (std::strcmp(act_s, "silu") == 0)         act = 0;
    else if (std::strcmp(act_s, "sigmoid") == 0) act = 1;
    else if (std::strcmp(act_s, "none") == 0)    act = 2;
    if (act < 0) return RAD_E_INVAL;

    const uint32_t act_dt = dtype_from_param(a, tx->dtype);
    bw::drain_stale_error("bw_gate_had_quant_i8g");
    const int64_t n_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + 255) / 256);
    if (g == 128) {
        bw_gate_had_quant_i8g_kernel<1><<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            tg->data, bw::make_view(tg), tx->data, bw::make_view(tx),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, act_dt);
    } else {
        bw_gate_had_quant_i8g_kernel<2><<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            tg->data, bw::make_view(tg), tx->data, bw::make_view(tx),
            static_cast<int8_t*>(tq->data), bw::make_view(tq),
            ts->data, bw::make_view(ts),
            tob ? tob->data : nullptr, bw::make_view(tob),
            rows, n, act, act_dt);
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
    const int64_t rows = bw::tensor_rows_for(tx, n);
    int64_t g = rad_args_geti_or(a, "group", 128);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    if (rows <= 0 || rad_tensor_numel(tq) < rows * n || rad_tensor_numel(ts) < rows * ngrp)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_quant_act_i8g");
    const int64_t n_warps = rows * ngrp;
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + 255) / 256);
    bw_quant_act_i8g_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
        ts->data, bw::make_view(ts), rows, n, g);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_quant_act_i8(const RadArgs* a, RadStream s) {
    const RadTensor* tx = rad_arg_in(a, 0);
    const RadTensor* tq = rad_arg_in(a, 1);
    const RadTensor* ts = rad_arg_in(a, 2);
    const RadTensor* as = rad_arg_in(a, 3);  /* optional asum */
    if (!tx || !tq || !ts) return RAD_E_INVAL;
    if (tq->dtype != RAD_I8) return RAD_E_DTYPE;
    if (tq->rank > 0 && tq->stride[tq->rank - 1] != 1) return RAD_E_STRIDE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(tx));
    if (n <= 0 || (n % 16) != 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(tx, n);
    if (rows <= 0 || rad_tensor_numel(tq) < rows * n || rad_tensor_numel(ts) < rows)
        return RAD_E_SHAPE;

    const int64_t g    = as ? rad_args_geti_or(a, "group", 128) : 0;
    const int64_t mpad = ((rows + 15) / 16) * 16;
    if (as && (g <= 0 || (n % g) != 0 || rad_tensor_numel(as) < (n / g) * mpad))
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_quant_act_i8");
    bw_quant_act_i8_kernel<<<static_cast<unsigned>(rows), 256, 0, bw::to_cuda_stream(s)>>>(
        tx->data, bw::make_view(tx), static_cast<int8_t*>(tq->data), bw::make_view(tq),
        ts->data, bw::make_view(ts),
        as ? as->data : nullptr, bw::make_view(as),
        rows, n, g, mpad);
    return bw::check_cuda(cudaGetLastError());
}
