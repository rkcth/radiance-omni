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

/* Drain any stale sticky cudart error before launching a kernel so an earlier recovered query
 * (e.g. cudaEventQuery -> cudaErrorNotReady) can never poison a healthy launch. */
static inline void drain_stale_error(const char* who = nullptr) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess && e != cudaErrorNotReady) {
        std::fprintf(stderr, "libbw: cleared stale CUDA error before %s: %s (%s)\n",
                     who ? who : "launch", cudaGetErrorString(e), cudaGetErrorName(e));
    }
}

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

__device__ __forceinline__ float mxfp4_to_f32(uint8_t nib) {
    constexpr float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const float v = kMag[nib & 0x7u];
    return (nib & 0x8u) ? -v : v;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0xffu) return __uint_as_float(0x7fc00000u);
    if (e == 0x00u) return __uint_as_float(0x00400000u);  /* 2^-127 */
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

/* ================================================================== generic dtype load / store */

__device__ __forceinline__ float ld_dt(uint32_t dt, const void* p, int64_t idx) {
    switch (dt) {
        case RAD_BF16:   return bf16_to_f32(static_cast<const uint16_t*>(p)[idx]);
        case RAD_F16:    return f16_to_f32(static_cast<const uint16_t*>(p)[idx]);
        case RAD_F32:    return static_cast<const float*>(p)[idx];
        case RAD_F8E4M3: return fp8e4m3_to_f32(static_cast<const uint8_t*>(p)[idx]);
        case RAD_E8M0:   return e8m0_to_f32(static_cast<const uint8_t*>(p)[idx]);
        case RAD_I8:     return static_cast<float>(static_cast<const int8_t*>(p)[idx]);
        case RAD_U8:     return static_cast<float>(static_cast<const uint8_t*>(p)[idx]);
        case RAD_I32:    return static_cast<float>(static_cast<const int32_t*>(p)[idx]);
        case RAD_U32:    return static_cast<float>(static_cast<const uint32_t*>(p)[idx]);
        case RAD_I64:    return static_cast<float>(static_cast<const int64_t*>(p)[idx]);
        default:         return 0.0f;
    }
}

static inline bool is_float_dt(uint32_t dt) {
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32;
}

__device__ __forceinline__ int64_t ld_int(uint32_t dt, const void* p, int64_t idx) {
    switch (dt) {
        case RAD_I32:  return static_cast<int64_t>(static_cast<const int32_t*>(p)[idx]);
        case RAD_U32:  return static_cast<int64_t>(static_cast<const uint32_t*>(p)[idx]);
        case RAD_I64:  return static_cast<const int64_t*>(p)[idx];
        case RAD_I16:  return static_cast<int64_t>(static_cast<const int16_t*>(p)[idx]);
        case RAD_I8:   return static_cast<int64_t>(static_cast<const int8_t*>(p)[idx]);
        case RAD_U8:   return static_cast<int64_t>(static_cast<const uint8_t*>(p)[idx]);
        case RAD_BOOL: return static_cast<int64_t>(static_cast<const uint8_t*>(p)[idx] != 0 ? 1 : 0);
        case RAD_F32:  return static_cast<int64_t>(static_cast<const float*>(p)[idx]);
        default:       return 0;
    }
}

static inline bool is_int_dt(uint32_t dt) {
    return dt == RAD_I32 || dt == RAD_U32 || dt == RAD_I64 || dt == RAD_I16 ||
           dt == RAD_I8 || dt == RAD_U8 || dt == RAD_BOOL;
}

static inline bool is_int_or_mask_dt(uint32_t dt) {
    return is_int_dt(dt) || dt == RAD_F32;
}

__device__ __forceinline__ void st_int(uint32_t dt, void* p, int64_t idx, int64_t v) {
    switch (dt) {
        case RAD_I32:  static_cast<int32_t*>(p)[idx]  = static_cast<int32_t>(v);  break;
        case RAD_U32:  static_cast<uint32_t*>(p)[idx] = static_cast<uint32_t>(v); break;
        case RAD_I64:  static_cast<int64_t*>(p)[idx]  = v;                        break;
        case RAD_I16:  static_cast<int16_t*>(p)[idx]  = static_cast<int16_t>(v);  break;
        case RAD_I8:   static_cast<int8_t*>(p)[idx]   = static_cast<int8_t>(v);   break;
        case RAD_U8:   static_cast<uint8_t*>(p)[idx]  = static_cast<uint8_t>(v);  break;
        case RAD_BOOL: static_cast<uint8_t*>(p)[idx]  = static_cast<uint8_t>(v != 0 ? 1 : 0); break;
        default:       break;
    }
}

__device__ __forceinline__ void st_dt(uint32_t dt, void* p, int64_t idx, float v) {
    switch (dt) {
        case RAD_BF16:   static_cast<uint16_t*>(p)[idx] = f32_to_bf16(v); break;
        case RAD_F16:    static_cast<uint16_t*>(p)[idx] = f32_to_f16(v);  break;
        case RAD_F32:    static_cast<float*>(p)[idx]    = v;              break;
        case RAD_F8E4M3: static_cast<uint8_t*>(p)[idx]  = f32_to_fp8e4m3(v); break;
        case RAD_I32: {
            int32_t iv = 0;
            if (!isnan(v)) {
                const float r = rintf(v);
                if (r >= 2147483648.0f)       iv = 2147483647;
                else if (r <= -2147483648.0f) iv = -2147483647 - 1;
                else                          iv = static_cast<int32_t>(r);
            }
            static_cast<int32_t*>(p)[idx] = iv;
            break;
        }
        default:         break;
    }
}

__device__ __forceinline__ float round_dt(uint32_t dt, float v) {
    switch (dt) {
        case RAD_BF16:   return bf16_to_f32(f32_to_bf16(v));
        case RAD_F16:    return f16_to_f32(f32_to_f16(v));
        case RAD_F8E4M3: return fp8e4m3_to_f32(f32_to_fp8e4m3(v));
        default:         return v;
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

/* WAR-safe block reductions: capture smem[0] into a register and synchronize before returning,
 * so back-to-back calls to the same template instantiation can never race on shared memory. */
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
    const float res = smem[0];
    __syncthreads();
    return res;
}

template <int kThreads>
__device__ __forceinline__ float block_max_f32(float v) {
    static_assert(kThreads <= 1024 && (kThreads % 32) == 0, "kThreads must be a multiple of 32");
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_max_f32(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < kWarps) ? smem[threadIdx.x] : -INFINITY;
    if (wid == 0) {
        out = warp_max_f32(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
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
    const double res = smem[0];
    __syncthreads();
    return res;
}

/* ================================================================== exact libref stride views
 *
 * Verbatim port of libref/ref_common.h:rowoff (L359-373), offlin (L338-355), and
 * libref/ref_gemm.h:row_stride (L26-36). Handles rank-2 per-head norms ([T, H*d] with cols=d),
 * rank-3 QKV slices ([T, H, d] with outer stride > H*d), and rank-3 flattened GEMMs ([T, H, D]
 * read as [T, H*D]) with exact parity to libref.
 */
struct TensorView {
    uint32_t dtype;
    uint32_t rank;
    int64_t  shape[RAD_MAX_RANK];
    int64_t  stride[RAD_MAX_RANK];
};
static_assert(sizeof(TensorView) == 2 * sizeof(uint32_t) + 2 * RAD_MAX_RANK * sizeof(int64_t),
              "TensorView must have no implicit padding");

static inline TensorView make_view(const RadTensor* t) {
    TensorView v {};
    if (!t) return v;
    v.dtype = t->dtype;
    v.rank  = t->rank > static_cast<uint32_t>(RAD_MAX_RANK) ? static_cast<uint32_t>(RAD_MAX_RANK) : t->rank;
    for (uint32_t i = 0; i < v.rank; ++i) {
        v.shape[i]  = t->shape[i];
        v.stride[i] = t->stride[i];
    }
    return v;
}

__host__ __device__ __forceinline__ int64_t laststride(const TensorView& t) {
    return t.rank > 0 ? t.stride[t.rank - 1] : 1;
}

/* Verbatim libref/ref_common.h:359-373 rowoff, plus strided rank-2 sub-row support when a
 * [T, H*cols] slice has stride[0] > H*cols. */
__host__ __device__ __forceinline__ int64_t rowoff(const TensorView& t, int64_t r, int64_t cols) {
    if (t.rank >= 2 && t.shape[t.rank - 1] == cols) {
        int64_t off = 0;
        for (int i = static_cast<int>(t.rank) - 2; i >= 0; --i) {
            const int64_t s = t.shape[i];
            if (s <= 0) return 0;
            off += (r % s) * t.stride[i];
            r /= s;
        }
        return off;
    }
    if (t.rank == 2 && t.shape[1] > cols && (t.shape[1] % cols) == 0) {
        const int64_t inner = t.shape[1] / cols;
        return (r / inner) * t.stride[0] + (r % inner) * cols * t.stride[1];
    }
    if (t.rank >= 2) {
        /* Fold trailing dims that span `cols` (e.g., [T, H, D] read as [T, H*D]). */
        int64_t span = 1;
        for (int i = static_cast<int>(t.rank) - 1; i >= 0; --i) {
            span *= t.shape[i];
            if (span == cols) {
                int64_t off = 0;
                for (int j = i - 1; j >= 0; --j) {
                    const int64_t s = t.shape[j];
                    if (s <= 0) return 0;
                    off += (r % s) * t.stride[j];
                    r /= s;
                }
                return off;
            }
            if (span > cols) break;
        }
    }
    if (t.rank == 1) return r * cols * t.stride[0];
    return r * cols;
}

static inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static inline bool is_contig_tensor(const RadTensor* t) {
    if (!t) return false;
    int64_t expected = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        if (t->shape[i] > 1 && t->stride[i] != expected) return false;
        expected *= (t->shape[i] > 0 ? t->shape[i] : 1);
    }
    return true;
}

__host__ __device__ __forceinline__ int64_t offlin(const TensorView& t, int64_t lin) {
    if (t.rank == 0) return lin;
    int64_t off = 0;
    for (int i = static_cast<int>(t.rank) - 1; i >= 0; --i) {
        const int64_t s = t.shape[i];
        if (s <= 0) return 0;
        off += (lin % s) * t.stride[i];
        lin /= s;
    }
    return off;
}

/* Verbatim libref/ref_gemm.h:26-36 row_stride for 2D matrix views [rows, cols]. */
static inline int64_t row_stride(const RadTensor* t, int64_t cols) {
    if (!t || t->rank < 2) return cols;
    int64_t span = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span == cols) return (i > 0) ? t->stride[i - 1] : cols;
        if (span > cols) break;
    }
    return t->stride[t->rank - 2];
}

/* Check that trailing dimensions forming `cols` are contiguous (stride 1 along columns) and
 * leading dimensions collapse cleanly to a uniform 2D row stride (required for cuBLASLt). */
static inline bool is_uniform_2d(const RadTensor* t, int64_t cols, int64_t* out_ld) {
    if (!t || t->rank == 0 || cols <= 0) return false;
    if (t->stride[t->rank - 1] != 1) return false;
    if (t->rank == 1) {
        *out_ld = cols;
        return t->shape[0] == cols;
    }
    int64_t span = 1;
    int split = -1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != span) return false;
        span *= t->shape[i];
        if (span == cols) { split = i; break; }
        if (span > cols) return false;
    }
    if (split < 0) return false;
    if (split == 0) {
        *out_ld = cols;
        return true;
    }
    const int64_t ld = t->stride[split - 1];
    if (ld < cols) return false;
    int64_t row_span = t->shape[split - 1];
    for (int i = split - 2; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != row_span * ld) return false;
        row_span *= t->shape[i];
    }
    *out_ld = ld;
    return true;
}

static inline int64_t tensor_rows_for(const RadTensor* t, int64_t width) {
    if (!t || width <= 0) return 0;
    const int64_t nel = rad_tensor_numel(t);
    return (nel > 0 && nel % width == 0) ? (nel / width) : 0;
}

/* Verbatim libref/ref_common.h:322-325: operand gives live row count; band parameter is a ceiling. */
static inline int64_t band_rows(int64_t from_operand, int64_t band) {
    if (from_operand <= 0) return 0;
    return (band > 0 && from_operand > band) ? 0 : from_operand;
}

}  /* namespace bw */
