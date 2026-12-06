// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42; vectorized dflash_conv_add_rmsnorm & Omni integration Copyright 2026 radiance contributors
// r4d_dflash_conv_fused.hip -- chained lossless DFlash2 fused convolution kernels on RDNA4 (gfx12xx).
//
// Two lossless BF16 fusions for DFlash2 query passes:
//   1. dflash_conv_had_quant_i8g:
//      Fuses prepare dflash_conv (BF16 rounded output in registers) directly into had_quant_act_i8g
//      (128-wide FWHT + symmetric int8 per-group quantization for group 128 or 256).
//   2. dflash_conv_add_rmsnorm:
//      Fuses finish dflash_conv (BF16 rounded output in registers) directly into in-place residual
//      addition (x = bf16(x + h2)) and RMSNorm (y = bf16(x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult)).
//      Defaults to vectorized uint2/float4 loads & stores (4x fewer memory ops & delta loads);
//      RADIANCE_DFLASH_CONV_VEC=0 selects scalar kR4dSumLanes path for A/B comparison.
//
// Both kernels export level-2 kernel chaining (r4dchain / R4dUnchained) with full s_dcache_inv
// hygiene (r4d_chain_wait()) and no early-return bypass of r4d_chain_done().

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kWave   = 32;
constexpr uint32_t kQThr   = 256;
constexpr uint32_t kQWaves = kQThr / kWave;
constexpr uint32_t kHadGrp = 128;

__device__ __forceinline__ uint32_t pack4_i8(float a, float b, float c, float d, float inv) {
    const int ia = (int)rintf(fminf(fmaxf(a * inv, -127.0f), 127.0f));
    const int ib = (int)rintf(fminf(fmaxf(b * inv, -127.0f), 127.0f));
    const int ic = (int)rintf(fminf(fmaxf(c * inv, -127.0f), 127.0f));
    const int id = (int)rintf(fminf(fmaxf(d * inv, -127.0f), 127.0f));
    return ((uint32_t)ia & 0xFFu) | (((uint32_t)ib & 0xFFu) << 8) |
           (((uint32_t)ic & 0xFFu) << 16) | (((uint32_t)id & 0xFFu) << 24);
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u), wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ void load4_bf16(const uint16_t* p, float (&dst)[4]) {
    const uint2 v = *(const uint2*)p;
    dst[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
    dst[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

__device__ __forceinline__ void store4_bf16(uint16_t* p, const uint16_t (&src)[4]) {
    uint2 v;
    v.x = (uint32_t)src[0] | ((uint32_t)src[1] << 16);
    v.y = (uint32_t)src[2] | ((uint32_t)src[3] << 16);
    *(uint2*)p = v;
}

// ============================================================ dflash_conv_had_quant_i8g

template <int TAPS, uint32_t SUB>
__device__ __forceinline__ void dflash_conv_had_quant_i8g_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint16_t* __restrict__ xrow = x + (size_t)t * x_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint8_t* __restrict__ qrow        = q + (size_t)t * q_ld;
    float* __restrict__ srow          = s + (size_t)t * s_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    for (uint32_t kb = wave; kb < nkb; kb += kQWaves) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            const uint32_t g  = c0 >> gshift;

            float x0[4], b0[4];
            load4_bf16(xrow + c0, x0);
            load4_bf16(base + c0, b0);
            const float d0 = bf16_to_f32(drow[g]);

            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * x0[j];

#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    float xs[4], bt[4];
                    load4_bf16(xrow - (size_t)tap * x_ld + c0, xs);
                    load4_bf16(base + (size_t)tap * H + c0, bt);
                    const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
                }
            }

            // Round each conv output element to BF16 before FWHT128 so output matches
            // standalone dflash_conv followed by had_quant_act_i8g bit for bit.
#pragma unroll
            for (int j = 0; j < 4; ++j) v[sub][j] = bf16_to_f32(f32_to_bf16(acc[j]));

            r4d_fwht_wave<(int)kHadGrp>(v[sub], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sub][j]));
        }

        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0) srow[kb] = sc;
        const float inv = 1.0f / sc;

#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            *(uint32_t*)(qrow + c0) =
                pack4_i8(v[sub][0], v[sub][1], v[sub][2], v[sub][3], inv);
        }
    }
}

#define R4D_DFCQ_PARAMS                                                                         \
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,                         \
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,          \
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,                         \
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld

template <int TAPS, uint32_t SUB, class CH>
__global__ __launch_bounds__(kQThr) void dflash_conv_had_quant_i8g_kernel(R4D_DFCQ_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    dflash_conv_had_quant_i8g_body<TAPS, SUB>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                              gshift, blockmask, x_ld, q_ld, s_ld);
    if constexpr (CH::on) r4d_chain_done();
}
#undef R4D_DFCQ_PARAMS

// ============================================================ dflash_conv_add_rmsnorm

template <int TAPS, bool WF32, uint32_t THR, bool VEC>
__device__ __forceinline__ void dflash_conv_add_rmsnorm_body(
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,
    const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,
    uint32_t blockmask, float eps, float wadd, float mult,
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[THR / kWave];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint16_t* __restrict__ srow = src + (size_t)t * s_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint16_t* __restrict__ xr         = x + (size_t)t * x_ld;
    uint16_t* __restrict__ yr         = y + (size_t)t * y_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    if constexpr (VEC) {
        // Vectorized 4-element BF16 loads/stores (uint2) and float4 weight loads: 4x fewer
        // global memory transactions and 4x fewer delta loads (cgrp >= 4 power of two).
        float ss = 0.0f;
        for (uint32_t i4 = threadIdx.x * 4u; i4 < H; i4 += THR * 4u) {
            const uint32_t g = i4 >> gshift;
            float s0[4], b0[4];
            load4_bf16(srow + i4, s0);
            load4_bf16(base + i4, b0);
            const float d0 = bf16_to_f32(drow[g]);

            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * s0[j];

#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    float xs[4], bt[4];
                    load4_bf16(srow - (size_t)tap * s_ld + i4, xs);
                    load4_bf16(base + (size_t)tap * H + i4, bt);
                    const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
                }
            }

            float xf[4];
            load4_bf16(xr + i4, xf);
            uint16_t xn[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float h2 = bf16_to_f32(f32_to_bf16(acc[j]));
                xn[j] = f32_to_bf16(xf[j] + h2);
                const float v = bf16_to_f32(xn[j]);
                ss += v * v;
            }
            store4_bf16(xr + i4, xn);
        }

        ss = block_sum<THR / kWave>(ss, lds);
        const float inv_rms = rsqrtf(ss / (float)H + eps);

        for (uint32_t i4 = threadIdx.x * 4u; i4 < H; i4 += THR * 4u) {
            float xv[4], wv[4];
            load4_bf16(xr + i4, xv);
            if constexpr (WF32) {
                const float4 wf = *(const float4*)((const float*)w + i4);
                wv[0] = wf.x; wv[1] = wf.y; wv[2] = wf.z; wv[3] = wf.w;
            } else {
                load4_bf16((const uint16_t*)w + i4, wv);
            }
            uint16_t yn[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                yn[j] = f32_to_bf16(xv[j] * inv_rms * (wv[j] + wadd) * mult);
            store4_bf16(yr + i4, yn);
        }
        return;
    }

    auto conv_bf16 = [&](uint32_t i) -> uint16_t {
        const uint32_t g = i >> gshift;
        float acc = (bf16_to_f32(base[i]) + bf16_to_f32(drow[g])) * bf16_to_f32(srow[i]);
#pragma unroll
        for (int tap = 1; tap < TAPS; ++tap) {
            if (pos_in_blk >= (uint32_t)tap) {
                const float bt = bf16_to_f32(base[(size_t)tap * H + i]);
                const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
                const float xs = bf16_to_f32((srow - (size_t)tap * s_ld)[i]);
                acc += (bt + dt) * xs;
            }
        }
        return f32_to_bf16(acc);
    };

    float ss = 0.0f;
    if constexpr (THR == kR4dSumLanes) {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            const uint16_t xn = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
            xr[i] = xn;
            const float v = bf16_to_f32(xn);
            ss += v * v;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
        }
        __syncthreads();
        ss = r4d_lanes_sumsq(xr, H, [](uint16_t h) { return bf16_to_f32(h); });
    }

    ss = block_sum<THR / kWave>(ss, lds);
    const float inv_rms = rsqrtf(ss / (float)H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += THR) {
        const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * (g + wadd) * mult);
    }
}

#define R4D_DFCAN_PARAMS                                                                        \
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,                       \
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,                                \
    const void* __restrict__ w, uint16_t* __restrict__ y,                                       \
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,                      \
    uint32_t blockmask, float eps, float wadd, float mult,                                      \
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld

template <int TAPS, bool WF32, uint32_t THR, bool VEC, class CH>
__global__ __launch_bounds__(THR) void dflash_conv_add_rmsnorm_kernel(R4D_DFCAN_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    dflash_conv_add_rmsnorm_body<TAPS, WF32, THR, VEC>(src, delta, base, x, w, y, T, H, dpitch, NG,
                                                       gshift, blockmask, eps, wadd, mult,
                                                       s_ld, x_ld, y_ld);
    if constexpr (CH::on) r4d_chain_done();
}
#undef R4D_DFCAN_PARAMS

}  // namespace

// ============================================================ ABI entry points

enum { DFCQ_X = 0, DFCQ_DELTA, DFCQ_BASE, DFCQ_Q, DFCQ_SCALE };

extern "C" int r4d_rad_dflash_conv_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* x  = r4d_opt(a, DFCQ_X);
    const RadTensor* d  = r4d_opt(a, DFCQ_DELTA);
    const RadTensor* bs = r4d_opt(a, DFCQ_BASE);
    const RadTensor* q  = r4d_opt(a, DFCQ_Q);
    const RadTensor* sc = r4d_opt(a, DFCQ_SCALE);
    if (!x || !d || !bs || !q || !sc) return R4D_NO(RAD_E_INVAL);

    if (x->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    if (x->rank != 2 || d->rank < 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs)) return R4D_NO(RAD_E_STRIDE);

    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || q->shape[0] != T || q->shape[1] != H) return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    const long long qgrp = r4d_geti_or(a, "group", 128);
    if ((taps != 2 && taps != 4) || cgrp < 4 || cgrp > 128 || (cgrp & (cgrp - 1)) != 0 ||
        NG <= 0 || bsz <= 0 || (bsz & (bsz - 1)) != 0)
        return R4D_NO(RAD_E_INVAL);
    if (qgrp != 128 && qgrp != 256) return R4D_NO(RAD_E_SHAPE);
    if ((H % qgrp) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return R4D_NO(RAD_E_SHAPE);

    const long long nkb = H / qgrp;
    if (sc->shape[0] != T || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long xp = r4d_row_pitch(x), dp = r4d_row_pitch(d);
    const long long qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < H || dp < taps * NG || qp < H || sp < nkb) return R4D_NO(RAD_E_STRIDE);
    if ((xp & 3) != 0 || (qp & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(x->data, 8) || !r4d_aligned(bs->data, 8) || !r4d_aligned(q->data, 4))
        return R4D_NO(RAD_E_ALIGN);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const uint32_t rows      = r4d_cliff_rows((uint32_t)T, 1u, kQWaves);
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(T);

#define R4D_DFCQ_EMIT(TAPS_, SUB_, CH_)                                                         \
    R4D_EMIT(stream, (dflash_conv_had_quant_i8g_kernel<TAPS_, SUB_, CH_>),                      \
             dim3(rows), dim3(kQThr), 0,                                                        \
             (const uint16_t*)r4d_p(x), (const uint16_t*)r4d_p(d),                              \
             (const uint16_t*)r4d_p(bs), (uint8_t*)r4d_wp(q), (float*)r4d_wp(sc),               \
             (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,               \
             gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp)
#define R4D_DFCQ_DISPATCH(TAPS_, SUB_)                                                          \
    (chain ? R4D_DFCQ_EMIT(TAPS_, SUB_, r4dchain) : R4D_DFCQ_EMIT(TAPS_, SUB_, R4dUnchained))

    if (taps == 2)
        return qgrp == 256 ? R4D_DFCQ_DISPATCH(2, 2u) : R4D_DFCQ_DISPATCH(2, 1u);
    return qgrp == 256 ? R4D_DFCQ_DISPATCH(4, 2u) : R4D_DFCQ_DISPATCH(4, 1u);
#undef R4D_DFCQ_DISPATCH
#undef R4D_DFCQ_EMIT
}

enum { DFCAN_SRC = 0, DFCAN_DELTA, DFCAN_BASE, DFCAN_X, DFCAN_W, DFCAN_Y };

extern "C" int r4d_rad_dflash_conv_add_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* src = r4d_opt(a, DFCAN_SRC);
    const RadTensor* d   = r4d_opt(a, DFCAN_DELTA);
    const RadTensor* bs  = r4d_opt(a, DFCAN_BASE);
    const RadTensor* x   = r4d_opt(a, DFCAN_X);
    const RadTensor* w   = r4d_opt(a, DFCAN_W);
    const RadTensor* y   = r4d_opt(a, DFCAN_Y);
    if (!src || !d || !bs || !x || !w || !y) return R4D_NO(RAD_E_INVAL);

    if (src->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        x->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    if (src->rank != 2 || d->rank < 2 || x->rank != 2 || y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs) || !r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    const long long T = src->shape[0];
    const long long H = src->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || x->shape[0] != T || x->shape[1] != H ||
        y->shape[0] != T || y->shape[1] != H || r4d_numel(w) < H)
        return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    if ((taps != 2 && taps != 4) || cgrp <= 0 || cgrp > 256 || (cgrp & (cgrp - 1)) != 0 ||
        NG <= 0 || bsz <= 0 || (bsz & (bsz - 1)) != 0)
        return R4D_NO(RAD_E_INVAL);
    if ((H % 32) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long sp = r4d_row_pitch(src), dp = r4d_row_pitch(d);
    const long long xp = r4d_row_pitch(x),   yp = r4d_row_pitch(y);
    if (sp < H || dp < taps * NG || xp < H || yp < H) return R4D_NO(RAD_E_STRIDE);

    /* src, x, and y must be byte-range disjoint because tap > 0 reads src[t - tap] across
     * concurrent workgroups while x and y are written in place. */
    auto ranges_overlap = [](const void* a_ptr, long long a_bytes,
                             const void* b_ptr, long long b_bytes) -> bool {
        const uintptr_t a0 = (uintptr_t)a_ptr, a1 = a0 + (uintptr_t)a_bytes;
        const uintptr_t b0 = (uintptr_t)b_ptr, b1 = b0 + (uintptr_t)b_bytes;
        return a0 < b1 && b0 < a1;
    };
    const long long s_bytes = ((T - 1) * sp + H) * 2LL;
    const long long x_bytes = ((T - 1) * xp + H) * 2LL;
    const long long y_bytes = ((T - 1) * yp + H) * 2LL;
    if (ranges_overlap(src->data, s_bytes, y->data, y_bytes) ||
        ranges_overlap(src->data, s_bytes, x->data, x_bytes) ||
        ranges_overlap(x->data,   x_bytes, y->data, y_bytes))
        return R4D_NO(RAD_E_INVAL);

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return R4D_NO(RAD_E_INVAL);

    static const bool vec_env = [] {
        const char* e = std::getenv("RADIANCE_DFLASH_CONV_VEC");
        return !(e && e[0] == '0' && !e[1]);
    }();
    const bool wf32 = w->dtype == RAD_F32;
    const bool use_vec = vec_env && cgrp >= 4 && (H % 4) == 0 &&
                         (sp & 3) == 0 && (xp & 3) == 0 && (yp & 3) == 0 &&
                         r4d_aligned(src->data, 8) && r4d_aligned(bs->data, 8) &&
                         r4d_aligned(x->data, 8) && r4d_aligned(y->data, 8) &&
                         (wf32 ? r4d_aligned(w->data, 16) : r4d_aligned(w->data, 8));

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    /* Fixed 256-thread block keeps the RMSNorm reduction order batch-size invariant (r4d_common.h). */
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(T);

#define R4D_DFCAN_EMIT(TAPS_, WF_, THR_, VEC_, CH_)                                             \
    R4D_EMIT(stream, (dflash_conv_add_rmsnorm_kernel<TAPS_, WF_, THR_, VEC_, CH_>),             \
             dim3(r4d_cliff_rows((uint32_t)T, 1u, (uint32_t)(THR_) / kWave)), dim3(THR_), 0,    \
             (const uint16_t*)r4d_p(src), (const uint16_t*)r4d_p(d),                            \
             (const uint16_t*)r4d_p(bs), (uint16_t*)r4d_wp(x), r4d_p(w), (uint16_t*)r4d_wp(y),  \
             (uint32_t)T, (uint32_t)H, (uint32_t)dp, (uint32_t)NG, gshift, blockmask,           \
             eps, wadd, mult, (uint32_t)sp, (uint32_t)xp, (uint32_t)yp)
#define R4D_DFCAN_CH(TAPS_, WF_, THR_, VEC_)                                                    \
    (chain ? R4D_DFCAN_EMIT(TAPS_, WF_, THR_, VEC_, r4dchain)                                   \
           : R4D_DFCAN_EMIT(TAPS_, WF_, THR_, VEC_, R4dUnchained))
#define R4D_DFCAN_VEC(TAPS_, WF_, THR_)                                                         \
    (use_vec ? R4D_DFCAN_CH(TAPS_, WF_, THR_, true) : R4D_DFCAN_CH(TAPS_, WF_, THR_, false))
#define R4D_DFCAN_THR(TAPS_, WF_) R4D_DFCAN_VEC(TAPS_, WF_, 256u)
#define R4D_DFCAN_WF(TAPS_)                                                                     \
    (wf32 ? R4D_DFCAN_THR(TAPS_, true) : R4D_DFCAN_THR(TAPS_, false))

    return taps == 2 ? R4D_DFCAN_WF(2) : R4D_DFCAN_WF(4);
#undef R4D_DFCAN_WF
#undef R4D_DFCAN_THR
#undef R4D_DFCAN_VEC
#undef R4D_DFCAN_CH
#undef R4D_DFCAN_EMIT
}
