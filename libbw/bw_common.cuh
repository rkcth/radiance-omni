/* bw_common.cuh -- shared CUDA device helpers for libbw (NVIDIA Blackwell sm_120).
 *
 * Numeric contract: matches libref's f32 accumulation and IEEE round-to-nearest-even (RTNE)
 * narrowing for BF16, FP16, and OCP FP8 E4M3 (saturated at +/-448). Keeps subnormals intact and
 * avoids fast-math reassociation where reproducibility matters.
 */
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdio>
#include <cmath>

#include "bw_plugin.h"

namespace bw {

/* CUDA error check helper for kernel launch shims. */
static inline int check_cuda(cudaError_t e) {
    if (e == cudaSuccess) return RAD_OK;
    if (e == cudaErrorMemoryAllocation) return RAD_E_NOMEM;
    if (e == cudaErrorInvalidValue || e == cudaErrorInvalidDevicePointer) return RAD_E_INVAL;
    return RAD_E_DEVICE;
}

static inline cudaStream_t to_cuda_stream(RadStream s) {
    return reinterpret_cast<cudaStream_t>(s);
}

/* ================================================================== exact RTNE conversions */

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float fp8e4m3_to_f32(uint8_t b) {
    uint32_t s = static_cast<uint32_t>(b >> 7) << 31;
    uint32_t e = static_cast<uint32_t>(b >> 3) & 0xfu;
    uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | (static_cast<uint32_t>(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return __uint_as_float(u);
}

__device__ __forceinline__ uint8_t f32_to_fp8e4m3(float f) {
    uint32_t u = __float_as_uint(f);
    uint8_t  s = static_cast<uint8_t>((u >> 24) & 0x80u);
    uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint8_t>(s | 0x7fu);
    if (a >= 0x43e00000u) return static_cast<uint8_t>(s | 0x7eu);
    int e = static_cast<int>(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        int sh = -6 - e + 20;
        m |= 0x800000u;
        uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q  = m >> sh;
        uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return static_cast<uint8_t>(s | q);
    }
    uint32_t q  = m >> 20;
    uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return static_cast<uint8_t>(s | 0x7eu);
    return static_cast<uint8_t>(s | (static_cast<uint32_t>(ee) << 3) | q);
}

/* ================================================================== generic dtype load / store */

__device__ __forceinline__ float ld_dt(uint32_t dt, const void* p, int64_t idx) {
    switch (dt) {
        case RAD_BF16:     return bf16_to_f32(static_cast<const uint16_t*>(p)[idx]);
        case RAD_F16:      return f16_to_f32(static_cast<const uint16_t*>(p)[idx]);
        case RAD_F32:      return static_cast<const float*>(p)[idx];
        case RAD_F8E4M3: return fp8e4m3_to_f32(static_cast<const uint8_t*>(p)[idx]);
        case RAD_I8:       return static_cast<float>(static_cast<const int8_t*>(p)[idx]);
        case RAD_I32:      return static_cast<float>(static_cast<const int32_t*>(p)[idx]);
        default:           return 0.0f;
    }
}

__device__ __forceinline__ void st_dt(uint32_t dt, void* p, int64_t idx, float v) {
    switch (dt) {
        case RAD_BF16:     static_cast<uint16_t*>(p)[idx] = f32_to_bf16(v); break;
        case RAD_F16:      static_cast<uint16_t*>(p)[idx] = f32_to_f16(v);  break;
        case RAD_F32:      static_cast<float*>(p)[idx]    = v;              break;
        case RAD_F8E4M3: static_cast<uint8_t*>(p)[idx]  = f32_to_fp8e4m3(v); break;
        default:           break;
    }
}

__device__ __forceinline__ float round_dt(uint32_t dt, float v) {
    switch (dt) {
        case RAD_BF16:     return bf16_to_f32(f32_to_bf16(v));
        case RAD_F16:      return f16_to_f32(f32_to_f16(v));
        case RAD_F8E4M3: return fp8e4m3_to_f32(f32_to_fp8e4m3(v));
        default:           return v;
    }
}

/* ================================================================== warp & block reductions */

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum_f32(float v) {
    static_assert(kThreads <= 1024 && (kThreads % 32) == 0, "kThreads must be a multiple of 32");
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum_f32(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        out = warp_sum_f32(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

template <int kThreads>
__device__ __forceinline__ double block_sum_f64(double v) {
    static_assert(kThreads <= 1024 && (kThreads % 32) == 0, "kThreads must be a multiple of 32");
    constexpr int kWarps = kThreads / 32;
    __shared__ double smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum_f64(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    double out = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0;
    if (wid == 0) {
        out = warp_sum_f64(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

/* ================================================================== host tensor shape helpers */

static inline int64_t tensor_rows_for(const RadTensor* t, int64_t width) {
    if (!t || width <= 0) return 0;
    const int64_t nel = rad_tensor_numel(t);
    return (nel > 0 && nel % width == 0) ? (nel / width) : 0;
}

static inline int64_t row_pitch(const RadTensor* t, int64_t width) {
    if (!t || t->rank == 0) return width;
    if (t->rank == 1) return width;
    return t->stride[t->rank - 2];
}

static inline int64_t elem_stride(const RadTensor* t) {
    return (t && t->rank > 0) ? t->stride[t->rank - 1] : 1;
}

}  /* namespace bw */
