/* halo_vec_helpers.h -- shared 256-thread bf16 vector/host helpers for halo_gen, halo_video, halo_audio. */
#pragma once

#include "halo_args.h"
#include "halo_common.h"

namespace {

constexpr int kT = 256;

__device__ __forceinline__ float bf2f(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float bfr(float v) { return bf16_to_f32(f32_to_bf16(v)); }

/* Eight bf16 at a 16-byte-aligned address, widened, and the reverse. */
__device__ __forceinline__ void ld8(const uint16_t* p, float* f) {
    const uint4 u = *(const uint4*)p;
    f[0] = bf16w_lo(u.x); f[1] = bf16w_hi(u.x); f[2] = bf16w_lo(u.y); f[3] = bf16w_hi(u.y);
    f[4] = bf16w_lo(u.z); f[5] = bf16w_hi(u.z); f[6] = bf16w_lo(u.w); f[7] = bf16w_hi(u.w);
}
__device__ __forceinline__ void st8(uint16_t* p, const float* f) {
    uint4 u;
    u.x = (uint32_t)f32_to_bf16(f[0]) | ((uint32_t)f32_to_bf16(f[1]) << 16);
    u.y = (uint32_t)f32_to_bf16(f[2]) | ((uint32_t)f32_to_bf16(f[3]) << 16);
    u.z = (uint32_t)f32_to_bf16(f[4]) | ((uint32_t)f32_to_bf16(f[5]) << 16);
    u.w = (uint32_t)f32_to_bf16(f[6]) | ((uint32_t)f32_to_bf16(f[7]) << 16);
    *(uint4*)p = u;
}

/* The entry that owns row r of a cu_seqlens partition. */
__device__ __forceinline__ int seq_of(const int* cu, int n_seq, int r) {
    int s = 0;
    while (s + 1 < n_seq && cu[s + 1] <= r) ++s;
    return s;
}

/* A sum over the 256 threads, every thread receiving it. `sh` is 8 floats of LDS. */
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = halo_wave_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < kT / 32; ++i) t += sh[i];
    return t;
}

inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : HALO_NO(RAD_E_DEVICE); }
inline unsigned blocks_for(int64_t n) { return (unsigned)((n + kT - 1) / kT); }
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_f32(const RadTensor* t)  { return t && t->dtype == RAD_F32; }
inline bool is_i32(const RadTensor* t)  { return t && t->dtype == RAD_I32; }

/* A row-major operand's row count and pitch, with the pitch a multiple of eight elements so a row
 * is read 16 bytes at a time. */
inline bool rows8(const RadTensor* t, long long n, long long* rows, long long* ld) {
    if (!t || n <= 0 || (n & 7)) return false;
    *ld = halo_rows_pitch(t, n, rows);
    return *ld >= 0 && !(*ld & 7) && !((uintptr_t)t->data & 15);
}

}  /* namespace */
