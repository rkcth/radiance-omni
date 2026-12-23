/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from StillDeadcode/radiance (mad/iqr), Dyluhn/radiance-exl3, and Hero422/rad-exl3-mix, modified for KTQ. */
// ktqr4d_common.hip.h -- the device code every kernel of this library shares: types, the trellis decode in
// registers, the 128-point rotations, WTAB addressing and run finding, the input rotation of one prep task, the LDS
// split-K reduction and the per-16-row-block epilogue. Included by the kernel files (ktqi_nt.hip.h, ktqi_a8_prep.hip,
// ktqi_rate.hip.h, ...). Device code only; nothing here launches. A change here moves every kernel's bits, so the
// device suite (tests/ktqi_gpu_test.hip) re-verifies it.
//
// Provenance: the wmma form of the MoE library's decode, and the libr4d skeleton (Dylan, tcclaviger).
// Everything is `static __device__ __forceinline__`: each kernel file gets its own copy, so one translation unit's
// code object is the same whether or not the other includes this.
#ifndef KTQR4D_COMMON_HIP_H
#define KTQR4D_COMMON_HIP_H

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "rad_types.h"
#include "ktqr4d_dev.h"
#include "ktqi_a8.h"

// The class count this translation unit is built for: 2 (one weight, two class records in the argument block; the dense
// op uses class 0). The four-class form, with its own kernel files, is not part of this tree.
#define KTQR4D_NCLS 2
#define KTQR4D_GD4 0
#define KTQR4D_BDIM blockDim.x

#define WAVE32 32
#define KTQ_BLOCK 16

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef _Float16 v4h __attribute__((ext_vector_type(4)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef unsigned v2u __attribute__((ext_vector_type(2)));
typedef unsigned long long v2ull __attribute__((ext_vector_type(2)));

// Cache-policy hints (KTQR4D_STH_XR / _H / _Y) of the routed ops' row stores, per buffer: XR the prep's rotated rows
// (dead after the GEMM), H gate_up's h (read by down), Y down's y (read by the gather). Each is the th field's code
// (llvm-mc, gfx1201: 0 RT (plain), 1 NT, 2 HT, 3 WB, 4 NT_RT, 5 RT_NT, 6 NT_HT, 7 NT_WB). Same bytes stored; only the
// cache policy changes. KTQR4D_STH sets all three.
#ifndef KTQR4D_STH
#define KTQR4D_STH 0
#endif
#ifndef KTQR4D_STH_XR
#define KTQR4D_STH_XR KTQR4D_STH
#endif
#ifndef KTQR4D_STH_H
#define KTQR4D_STH_H KTQR4D_STH
#endif
#ifndef KTQR4D_STH_Y
#define KTQR4D_STH_Y KTQR4D_STH
#endif
enum { kStXr = 0, kStH = 1, kStY = 2 };   // st_row's buffer
#define KTQR4D_ST_ASM(th)                                                                                    \
  do {                                                                                                     \
    if constexpr (sizeof(V) == 16)                                                                         \
      asm volatile("global_store_b128 %0, %1, off th:" th ::"v"(dst), "v"(v) : "memory");                  \
    else                                                                                                   \
      asm volatile("global_store_b64 %0, %1, off th:" th ::"v"(dst), "v"(v) : "memory");                   \
  } while (0)
// A row store with gfx12 store th code TH (the codes above).
template <int TH, class V>
static __device__ __forceinline__ void st_th(void* dst, V v) {
  static_assert(sizeof(V) == 8 || sizeof(V) == 16, "b64 / b128 row stores");
  static_assert(TH >= 0 && TH <= 7, "a gfx12 store th code");
  // No builtin carries th codes other than NT on a global store; the asm stores the same register pair / quad.
  if constexpr (TH == 0) *(V*)dst = v;
  else if constexpr (TH == 1) __builtin_nontemporal_store(v, (V*)dst);
  else if constexpr (TH == 2) KTQR4D_ST_ASM("TH_STORE_HT");
  else if constexpr (TH == 3) KTQR4D_ST_ASM("TH_STORE_WB");
  else if constexpr (TH == 4) KTQR4D_ST_ASM("TH_STORE_NT_RT");
  else if constexpr (TH == 5) KTQR4D_ST_ASM("TH_STORE_RT_NT");
  else if constexpr (TH == 6) KTQR4D_ST_ASM("TH_STORE_NT_HT");
  else KTQR4D_ST_ASM("TH_STORE_NT_WB");
}
template <int BUF, class V>
static __device__ __forceinline__ void st_row(void* dst, V v) {
  st_th<BUF == kStXr ? KTQR4D_STH_XR : BUF == kStH ? KTQR4D_STH_H : KTQR4D_STH_Y>(dst, v);
}

// Global-qualified so loads stay global_load (a flat load also bumps dscnt on gfx12).
typedef __attribute__((address_space(1))) const unsigned* gu32;
typedef __attribute__((address_space(1))) const unsigned long long* gu64;
typedef __attribute__((address_space(1))) const unsigned char* gu8;

static __device__ __forceinline__ void lds_barrier() {
  // Wait for LDS stores/loads to complete before the barrier without invalidating the vector cache.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  asm volatile("s_wait_dscnt 0" ::: "memory");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// lane ^ 16 for the epilogue's 16-point stage (v_permlanex16_b32: VALU op, zero LDS-crossbar traffic).
static __device__ __forceinline__ float swap16(float x) {
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, x), __builtin_bit_cast(int, x),
                                                                0x76543210, (int)0xFEDCBA98, false, false));
}

static __device__ __forceinline__ unsigned short f32_to_bf16(float f) {  // round to nearest even, preserve NaN
  const unsigned u = __builtin_bit_cast(unsigned, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x0040u);
  return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <int CTRL>
static __device__ __forceinline__ float dpp_f(float v) {  // row_xmask: lane ^ mask within each row of 16
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

static __device__ __forceinline__ float x16_f(float v) {  // lane ^ 16
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v),
                                                                0x76543210, (int)0xFEDCBA98, false, false));
}

// Wave-uniform (EXEC == 0xFFFFFFFF) f32 sum across all 32 lanes in xor 16, 8, 4, 2, 1 butterfly order.
static __device__ __forceinline__ float ktqi_wave_sum_f32(float v) {
  v += swap16(v);
  v += dpp_f<0x168>(v);
  v += dpp_f<0x164>(v);
  v += dpp_f<0x162>(v);
  v += dpp_f<0x161>(v);
  return v;
}

// Wave-uniform (EXEC == 0xFFFFFFFF) even/odd half-wave i32 sum (xor 2, 4, 8, 16) for MAD byte-sum biases.
static __device__ __forceinline__ int ktqi_mad_half_sum_i32(int s4) {
  uint32_t u = (uint32_t)s4;
  u += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)u, 0x162, 0xF, 0xF, true);
  u += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)u, 0x164, 0xF, 0xF, true);
  u += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)u, 0x168, 0xF, 0xF, true);
  u += (uint32_t)__builtin_amdgcn_permlanex16((int)u, (int)u, 0x76543210, (int)0xFEDCBA98, true, false);
  return (int)u;
}

// Wave-uniform (EXEC == 0xFFFFFFFF) inclusive i32 prefix sum across lanes 0..31 via row_shr + readlane(15).
static __device__ __forceinline__ int ktqi_wave_prefix_i32(int x, int lane) {
  uint32_t u = (uint32_t)x;
  u += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)u, 0x111, 0xF, 0xF, true);
  u += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)u, 0x112, 0xF, 0xF, true);
  u += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)u, 0x114, 0xF, 0xF, true);
  u += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)u, 0x118, 0xF, 0xF, true);
  const uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int)u, 15);
  return (int)(lane >= 16 ? u + lo : u);
}

// R9700 (gfx1201, 64 CUs, 2048 wave slots) full-card scheduling cliff: a grid whose wavefront count W
// lands in (2048*k - 32, 2048*k] (W % 2048 == 0 or W % 2048 > 2016: 253..256 8-wave WGs, 505..512 4-wave
// WGs) runs ~5.3x slower (27.6 us vs 5.2 us). Pad `rows` past that window when possible.
constexpr uint32_t kKtqiCliffWaves  = 2048;
constexpr uint32_t kKtqiCliffWindow = 32;
static __host__ __device__ __forceinline__ uint32_t ktqi_cliff_rows(uint32_t rows, uint32_t per_row,
                                                                    uint32_t waves) {
  if (rows == 0 || (uint64_t)per_row * waves % kKtqiCliffWaves == 0) return rows;
  uint32_t r = rows;
  for (int i = 0; i < 64; ++i, ++r) {
    const uint64_t w = (uint64_t)r * per_row * waves % kKtqiCliffWaves;
    if (w != 0 && w <= kKtqiCliffWaves - kKtqiCliffWindow) return r;
  }
  return rows;
}

template <int CTRL>
static __device__ __forceinline__ void fwht_lane_stage(float (&v)[4], float sgn) {
#pragma unroll
  for (int q = 0; q < 4; q++) v[q] = fmaf(v[q], sgn, dpp_f<CTRL>(v[q]));
}

// One 128-feature block of one row's input rotation, by one wave: had128(fp16(x * suh)) * 1/sqrt(128) as fp16,
// four consecutive features per lane (rounding points: x * suh rounded to fp16, the transform in fp32, the result
// rounded to fp16 -- ktq_abi.h's f16(had(f16(x * suh)))). The stage order is ktq_had128's (h = 1, 2, .. 64) and
// each stage is exact-sign a +- b. NOT bit-identical to the reference's prologue: the final x 1/sqrt(128) and fp32
// rounding inside the transform differ in the last place on ~4e-5 of elements (1 f16 ulp); every device path (prep
// kernel, in-GEMM rotation, gate_up's h_rot epilogue) uses this same function, so the device's h_rot pair is
// bit-identical to its h_rot = 0 pair. Feature bits 0, 1 in the lane, 2..5 through DPP row_xmask, 6 through
// v_permlanex16_b32.
// rotate128 in two halves for a pipelined caller (the staged K loop): the lane's loads, then the math on
// what they returned. rotate128 itself is the two back to back.
static __device__ __forceinline__ v2u rotate128_math(v2u xr, v2u sr, bool x_f16, int lane);
static __device__ __forceinline__ v2u rotate128(const unsigned short* x_blk, bool x_f16, const _Float16* suh_blk,
                                                int lane) {
  const v2u xr = *(const v2u*)(x_blk + 4 * lane);
  const v2u sr = *(const v2u*)(suh_blk + 4 * lane);
  return rotate128_math(xr, sr, x_f16, lane);
}
static __device__ __forceinline__ v2u rotate128_math(v2u xr, v2u sr, bool x_f16, int lane) {
  float v[4];
  const unsigned xs[2] = {xr[0], xr[1]}, ss[2] = {sr[0], sr[1]};
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const unsigned short xb = (unsigned short)(xs[q >> 1] >> (16 * (q & 1)));
    const unsigned short sb = (unsigned short)(ss[q >> 1] >> (16 * (q & 1)));
    const float xv = x_f16 ? (float)__builtin_bit_cast(_Float16, xb) : __builtin_bit_cast(float, (unsigned)xb << 16);
    v[q] = (float)(_Float16)(xv * (float)__builtin_bit_cast(_Float16, sb));
  }
  { const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
    const float e0 = v[0], e1 = v[1];
    v[0] = e0 + v[2]; v[1] = e1 + v[3]; v[2] = e0 - v[2]; v[3] = e1 - v[3]; }
  fwht_lane_stage<0x161>(v, (lane & 1) ? -1.f : 1.f);
  fwht_lane_stage<0x162>(v, (lane & 2) ? -1.f : 1.f);
  fwht_lane_stage<0x164>(v, (lane & 4) ? -1.f : 1.f);
  fwht_lane_stage<0x168>(v, (lane & 8) ? -1.f : 1.f);
  {
    const float sgn = (lane & 16) ? -1.f : 1.f;
#pragma unroll
    for (int q = 0; q < 4; q++) v[q] = fmaf(v[q], sgn, x16_f(v[q]));
  }
  constexpr float RS = 0.08838834764831845f;
  v4h oh;
#pragma unroll
  for (int q = 0; q < 4; q++) oh[q] = (_Float16)(v[q] * RS);
  return __builtin_bit_cast(v2u, oh);
}

// ----------------------------------------------------------------------------- trellis decode
// The lane plan (Plan<BITS>) and the byte sums; the codebook's hash lives in ktqi_rate.hip.h (mad).

static __device__ __forceinline__ unsigned sad_lo(unsigned x, unsigned acc) {  // acc + byte sum of x
  return __builtin_amdgcn_sad_u8(x, 0u, acc);
}

static __device__ __forceinline__ unsigned sad_hi(unsigned x, unsigned acc) {  // acc + (byte sum of x) << 16
  return __builtin_amdgcn_sad_hi_u8(x, 0u, acc);
}

template <int BITS>
struct Plan {
  static constexpr int WORDS = 8 * BITS;       // u32 per tile
  static constexpr int NW = BITS == 7 ? 3 : 2;  // words a run of four positions touches
  int woff[2][NW];                             // word index in the tile, per run
  unsigned shift[2];                           // funnel shift that ends the run's bits at bit 0

  __device__ __forceinline__ explicit Plan(int lane) {
    const int n = lane & 15, h = lane >> 4;
    const int base = 32 * (n & 7) + 4 * (n >> 3) + 16 * h;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int e3 = (base + 8 * r + 4) * BITS;  // end bit of the run's last state
      const int de = (e3 - 1) >> 5;              // word holding that bit
      shift[r] = (unsigned)(32 * (de + 1) - e3);
#pragma unroll
      for (int x = 0; x < NW; x++) {
        /* Wrap in VGPR math without an SGPR select, avoiding VALU-to-SALU wait hazards. */
        const int d = de - (NW - 1) + x;
        woff[r][x] = d + ((d >> 31) & WORDS);
      }
    }
  }
};

static __device__ __forceinline__ v8h frag_lds(const _Float16* p) {  // fragA from LDS (halfs 0..3 and 8..11)
  const v2ull x = {*(const unsigned long long*)p, *(const unsigned long long*)(p + 8)};
  return __builtin_bit_cast(v8h, x);
}

static __device__ __forceinline__ v8f mma(v8h wf, v8h af, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wf, af, c);
}

// ----------------------------------------------------------------------------- epilogue helpers

static __device__ __forceinline__ void had8(float (&v)[8]) {  // unnormalized natural-order 8-point Hadamard
#pragma unroll
  for (int s = 1; s < 8; s <<= 1)
#pragma unroll
    for (int e = 0; e < 8; e++)
      if (!(e & s)) {
        const float a = v[e], b = v[e + s];
        v[e] = a + b;
        v[e + s] = a - b;
      }
}

// In-lane over e, then over h: after this, v is the tile's 16-point transform (bits 0..3 of n). Over h the lane
// pair holds a (h = 0) and b (h = 1) and wants a + b and a - b: lane h = 0 computes a * 1 + b, lane h = 1
// computes b * -1 + a.
static __device__ __forceinline__ void had16_lane(float (&v)[8], float sgn_h) {
  had8(v);
#pragma unroll
  for (int e = 0; e < 8; e++) v[e] = fmaf(v[e], sgn_h, swap16(v[e]));
}

static __device__ __forceinline__ void lds_put(float* dst, const float (&v)[8]) {
  *(v4f*)dst = (v4f){v[0], v[1], v[2], v[3]};
  *(v4f*)(dst + 4) = (v4f){v[4], v[5], v[6], v[7]};
}

// The 8-point transform over t: out = sum over t2 of (-1)^popcount(t & t2) * tile t2 (this lane's 8 values).
static __device__ __forceinline__ void had_tiles(const float* xs, int t, int lane, float (&out)[8]) {
#pragma unroll
  for (int e = 0; e < 8; e++) out[e] = 0.f;
#pragma unroll
  for (int t2 = 0; t2 < 8; t2++) {
    const float sg = (__builtin_popcount(t & t2) & 1) ? -1.f : 1.f;
    const v4f a = *(const v4f*)(xs + t2 * 256 + lane * 8);
    const v4f b = *(const v4f*)(xs + t2 * 256 + lane * 8 + 4);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      out[e] = fmaf(sg, a[e], out[e]);
      out[4 + e] = fmaf(sg, b[e], out[4 + e]);
    }
  }
}

static __device__ __forceinline__ void load_h8(const _Float16* p, float (&v)[8]) {
  const v8h x = *(const v8h*)p;
#pragma unroll
  for (int e = 0; e < 8; e++) v[e] = (float)x[e];
}

// ----------------------------------------------------------------------------- a weight's planes

/* Force a wave-uniform pointer into SGPRs so a preceding agent-scope acquire / s_dcache_inv cannot
 * leave pointer-table loads in VGPRs and trigger AMDGPU waterfall loops around buffer loads. */
static __device__ __forceinline__ const void* ktqi_uniform_ptr(const void* p) {
  const uintptr_t u = (uintptr_t)p;
  const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)u);
  const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(u >> 32));
  return (const void*)(((uintptr_t)hi << 32) | lo);
}

static __device__ __forceinline__ const unsigned char* entry_at(const void* tab, long long s0, int j) {
  const void* r = (s0 == 0) ? ((const void* const*)tab)[j]
                            : (const unsigned char*)tab + (size_t)j * (size_t)s0;
  return (const unsigned char*)ktqi_uniform_ptr(r);
}

struct Planes {
  const unsigned* codes;
  const _Float16 *suh, *suh1, *svh;
  const _Float16* dn_suh;  // gate_up with h_rot (v3 EPI 1): down's suh of this expert; null otherwise
  int rows, cols;
};

#define KTQR4D_KARG_PREFETCH() ((void)0)

typedef const __attribute__((address_space(4))) Ktqr4dCls KargKtqr4dCls;
template <class G>
static __device__ __forceinline__ const KargKtqr4dCls& ktqi_karg_cls(int c) {
  static_assert(offsetof(G, cls) == 0, "cls must sit at byte offset 0 of the kernarg block");
  typedef const __attribute__((address_space(4))) char KargByte;
  return ((const KargKtqr4dCls*)((KargByte*)__builtin_amdgcn_kernarg_segment_ptr() + offsetof(G, cls)))[c];
}

template <class G>
static __device__ __forceinline__ Planes planes_of(const G& p, int e) {
  // Read class record straight from the constant kernarg segment (address_space(4)) at a uniform index so LLVM
  // never folds a 4-way select into a dynamic address on the by-value argument block (which would spill the entire
  // 496-B KtqiMoe struct into per-lane private scratch memory). Every kernel calling planes_of takes Ktqr4dDenseGemm,
  // Ktqr4dGemm, KtqiGemm, or KtqiMoe as its first parameter, with cls[] at byte offset 0 of the kernarg segment.
  Planes q;
  constexpr int kMaxCls = (int)(sizeof(p.cls) / sizeof(p.cls[0]));
  if constexpr (kMaxCls == 1) {
    const Ktqr4dCls& C = p.cls[0];
    q.codes = (const unsigned*)entry_at(C.codes, C.codes_s0, e);
    q.suh = (const _Float16*)entry_at(C.suh, C.suh_s0, e);
    q.suh1 = C.suh1 ? (const _Float16*)entry_at(C.suh1, C.suh1_s0, e) : q.suh;
    q.svh = (const _Float16*)entry_at(C.svh, C.svh_s0, e);
    q.dn_suh = p.h_rot && C.dn_suh ? (const _Float16*)entry_at(C.dn_suh, C.dn_suh_s0, e) : nullptr;
    q.rows = C.rows;
    q.cols = C.cols;
    return q;
  } else {
    const int nc = p.n_class;
    const int c = (nc == 4) ? (e & 3) : (nc == 2 ? (e & 1) : 0);
    const int j = __builtin_amdgcn_readfirstlane((nc == 4) ? (e >> 2) : (nc == 2 ? (e >> 1) : e));
    const KargKtqr4dCls& C = ktqi_karg_cls<G>(__builtin_amdgcn_readfirstlane(c));
    const uint32_t cs0 = (uint32_t)__builtin_amdgcn_readfirstlane((int)C.codes_s0);
    const uint32_t ss0 = (uint32_t)__builtin_amdgcn_readfirstlane((int)C.suh_s0);
    const uint32_t s10 = (uint32_t)__builtin_amdgcn_readfirstlane((int)C.suh1_s0);
    const uint32_t vs0 = (uint32_t)__builtin_amdgcn_readfirstlane((int)C.svh_s0);
    const uint32_t ds0 = (uint32_t)__builtin_amdgcn_readfirstlane((int)C.dn_suh_s0);
    q.codes = (const unsigned*)entry_at(ktqi_uniform_ptr(C.codes), cs0, j);
    q.suh = (const _Float16*)entry_at(ktqi_uniform_ptr(C.suh), ss0, j);
    const void* s1 = ktqi_uniform_ptr(C.suh1);
    q.suh1 = s1 ? (const _Float16*)entry_at(s1, s10, j) : q.suh;
    q.svh = (const _Float16*)entry_at(ktqi_uniform_ptr(C.svh), vs0, j);
    const void* dn = ktqi_uniform_ptr(C.dn_suh);
    q.dn_suh = p.h_rot && dn ? (const _Float16*)entry_at(dn, ds0, j) : nullptr;
    q.rows = __builtin_amdgcn_readfirstlane(C.rows);
    q.cols = __builtin_amdgcn_readfirstlane(C.cols);
    return q;
  }
}

// LDS split-K: the partials of waves ksplit > 0 through LDS into the ksplit-0 waves, summed in wave order
// (deterministic). Workgroup-wide (two barriers); every wave calls it. Needs (SK - 1) * NPW * 256 floats a column
// group of LDS at `lds`.
template <int NPW>
static __device__ __forceinline__ void splitk_reduce(v8f (&acc)[NPW], float* lds, int col_local, int ksplit, int SK,
                                                     int lane) {
  if (ksplit) {
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      float* dst = lds + ((col_local * NPW + j) * (SK - 1) + (ksplit - 1)) * 256 + lane * 8;
#pragma unroll
      for (int e = 0; e < 8; e++) dst[e] = acc[j][e];
    }
  }
  lds_barrier();
  if (!ksplit) {
#pragma unroll
    for (int j = 0; j < NPW; j++)
      for (int s = 0; s < SK - 1; s++) {
        const float* src = lds + ((col_local * NPW + j) * (SK - 1) + s) * 256 + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; e++) acc[j][e] += src[e];
      }
  }
  lds_barrier();
}

// The epilogue of one 16-row block (after the split-K reduction), the workgroup owning 128 output columns cb of every
// matrix: WV = 8 MATS / NPW waves of NPW tiles, wave = col_local * SK + ksplit; this lane's row `row` (in the run or
// not; live = sorted_tok >= 0). The 16-point transform in-lane and over the lane pair, the 8-point over tiles through
// LDS (8 MATS tiles of 256 floats at `lds`), x 1/sqrt(128), x svh, then
//   MATS 2 (EPI 1): h = f16(glu(gate) * up) with p.glu (0 silu, 1 gelu_tanh), both sides clipped to p.limit with p.limit > 0,
//   gate rows [0, width), up rows [width, 2 width), f16 [T][y_pitch];
//   MATS 1 (EPI 2): y = bf16(...), bf16 [T][y_pitch];
// a dropped row in the run is written as zeros, rows past the run are not written. Workgroup-wide (two barriers).
// (epilogue_block follows svh_early below.)
//
// Epilogue LDS footprint for gate_up (16 KiB: 2 matrices x 8 tiles x 256 floats). When p.h_rot != 0,
// epilogue_block reuses lds[0..4096) after a barrier to stage the 16 x 128 f16 rotated h block.
constexpr int kHrotStage = 16384;

// Output tiles t (0..7 of a 128-column block) a wave writes in the epilogue: 8 / WV, or one for the first 8 waves when
// WV = 8 MATS / NPW is 16.
template <int NPW, int MATS>
static __host__ __device__ constexpr int epi_opw() { return 8 * MATS / NPW >= 8 ? 1 : 8 / (8 * MATS / NPW); }

// KTQR4D_SVH_EARLY: the epilogue's svh loads issued in the prologue, before the K loop, and carried
// as raw f16 (svp[o][m]: output tile o of the wave, matrix m), instead of a global round trip after the reduction
// barrier on every workgroup's tail. A wave past the block's 8 tiles (WV 16) loads tile 7's: never used.
template <int NPW, int MATS>
static __device__ __forceinline__ void svh_early(const Planes& w, int col_local, int lane, int cb,
                                                 v8h (&svp)[epi_opw<NPW, MATS>()][MATS]) {
  typedef const __attribute__((address_space(1))) v8h* gv8h;
  constexpr int OPW = epi_opw<NPW, MATS>();
  const int width = MATS == 2 ? w.rows / 2 : w.rows, h = lane >> 4;
#pragma unroll
  for (int o = 0; o < OPW; o++) {
    const int t = min(col_local * OPW + o, 7), n0 = cb * 128 + 16 * t + 8 * h;
#pragma unroll
    for (int m = 0; m < MATS; m++) svp[o][m] = *(gv8h)(w.svh + m * width + n0);
  }
}

// EPIB (opt-in, `EPIB`; down's decode GEMM at NPW 2 / split-K 1, the caller's choice): the 8-point transform over
// the block's tiles as a BUTTERFLY instead of had_tiles' 8-term sums -- a wave holds tiles 2c and 2c + 1, so the
// first stage (tile bit 0) is in registers and the other two are one LDS exchange each with the partner wave c ^ 1,
// then c ^ 2 (write its own 16 floats a lane, barrier, read the partner's; the half with the bit set takes partner
// - mine). 48 adds and 2 x 32 floats of LDS a lane instead of 128 FMAs and 16 + 128; each wave stores its own tiles.
// The sums are in the butterfly order (exllamav3's, the transcription's), not had_tiles' sequential one: bits move
// inside the tolerance (a numerics decision). LDS: two [8][32][8] f32 exchange buffers, 16 KB.
// Callers that do not ask keep had_tiles.
// EPIC (opt-in, `EPIC`; down, two output tiles a wave): the wave's tiles 2c and 2c + 1 differ only in tile bit 0, so
// both come from ONE pass over the 8 staged tiles -- E = the even tiles' signed sum, O = the odd tiles', out(2c) =
// E + O, out(2c + 1) = E - O: 16 LDS loads and 64 FMAs + 16 adds a lane instead of had_tiles twice (32 and 128).
// The sum is paired (E, O) instead of sequential over all 8: bits move inside the tolerance (a numerics decision).
// yr16 (ktqi, EPI 2 without EPIB): the weight's rows are in R16 order -- output s = n0 + e is stored at column
// ((s >> 4) & 7) width / 8 + (s >> 7) 16 + (s & 15) = t width / 8 + cb 16 + 8 h + e (ktqi_encoding.h); svh stays
// indexed by s. 0: n0.
template <int NPW, int MATS, bool PRE = false, bool EPIB = false, bool EPIC = false, bool RELU2 = false,
          bool LAST_BAR = true, bool ACC_OUT = false, class G>
static __device__ __forceinline__ void epilogue_block(const G& p, const Planes& w, const v8f (&acc)[NPW],
                                                      int col_local, int ksplit, int lane, int cb, int row,
                                                      bool in_run, bool live, float* lds,
                                                      const v8h (*svp)[MATS] = nullptr, int yr16 = 0,
                                                      const void* ew = nullptr, int64_t ew_pitch = 0, int ew_f32 = 1,
                                                      int32_t* acc_i32 = nullptr, void* ovf = nullptr,
                                                      uint32_t inv_k = 0u, int M_tok = 0, int slot = -1) {
  constexpr int WV = 8 * MATS / NPW;
  constexpr float RS = 0.08838834764831845f;  // 1 / sqrt(128)
  constexpr int OPW = epi_opw<NPW, MATS>();
  static_assert(WV >= 1 && WV <= 16 && (8 % WV == 0 || WV == 16), "EPI 1 / 2: 8 * MATS / NPW waves");
  const int h = lane >> 4;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;  // this class's output columns
  const bool writer = col_local * OPW < 8;
  float* xs = lds;  // [8 MATS tiles][32 lanes][8]
  const float sgn_h = h ? -1.f : 1.f;
  if constexpr (EPIB && MATS == 1 && NPW == 2 && !PRE) {
    if (p.sk == 1) {  // workgroup-uniform: every wave holds two whole tiles
      float v[2][8];
#pragma unroll
      for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int e = 0; e < 8; e++) v[j][e] = acc[j][e];
        had16_lane(v[j], sgn_h);
      }
#pragma unroll
      for (int e = 0; e < 8; e++) {  // tile bit 0: this wave's own pair
        const float a = v[0][e], b = v[1][e];
        v[0][e] = a + b;
        v[1][e] = a - b;
      }
#pragma unroll
      for (int s = 0; s < 2; s++) {  // tile bits 1 and 2: the partner waves c ^ 1, c ^ 2
        float* xb = lds + s * 2048;
        const int pc = col_local ^ (1 << s);
        const bool hi = (col_local >> s) & 1;
#pragma unroll
        for (int j = 0; j < 2; j++) lds_put(xb + (col_local * 2 + j) * 256 + lane * 8, v[j]);
        lds_barrier();
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const v4f a = *(const v4f*)(xb + (pc * 2 + j) * 256 + lane * 8);
          const v4f b = *(const v4f*)(xb + (pc * 2 + j) * 256 + lane * 8 + 4);
#pragma unroll
          for (int e = 0; e < 4; e++) {
            v[j][e] = hi ? a[e] - v[j][e] : v[j][e] + a[e];
            v[j][4 + e] = hi ? b[e] - v[j][4 + e] : v[j][4 + e] + b[e];
          }
        }
      }
      if (in_run) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int n0 = cb * 128 + 16 * (col_local * 2 + j) + 8 * h;
          float sv[8];
          load_h8(w.svh + n0, sv);
          v4u out;
#pragma unroll
          for (int q = 0; q < 4; q++)
            out[q] = live ? (unsigned)f32_to_bf16((v[j][2 * q] * RS) * sv[2 * q]) |
                                ((unsigned)f32_to_bf16((v[j][2 * q + 1] * RS) * sv[2 * q + 1]) << 16)
                          : 0u;
          st_row<kStY>((unsigned short*)p.y + (size_t)row * p.y_pitch + n0, out);
        }
      }
      if constexpr (LAST_BAR) lds_barrier();  // the exchange buffers are rewritten next pass
      return;
    }
  }
  if (!ksplit) {
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; e++) v[e] = acc[j][e];
      had16_lane(v, sgn_h);
      lds_put(xs + (col_local * NPW + j) * 256 + lane * 8, v);
    }
  }
  lds_barrier();
  [[maybe_unused]] float epc_e[8], epc_o[8];  // EPIC: the even / odd tiles' sums
  [[maybe_unused]] v4u hrot_u[OPW];
  if (!ksplit && writer && in_run) {
#pragma unroll
    for (int o = 0; o < OPW; o++) {
      const int t = col_local * OPW + o;
      const int n0 = cb * 128 + 16 * t + 8 * h;
      if constexpr (MATS == 2) {  // EPI 1: h = f16(act(gate) * up), gate rows [0, width), up rows [width, 2 width)
        float g[8], u[8], sg[8], su[8];
        had_tiles(xs, t, lane, g);
        had_tiles(xs + 8 * 256, t, lane, u);
        if constexpr (PRE) {
#pragma unroll
          for (int e = 0; e < 8; e++) { sg[e] = (float)svp[o][0][e]; su[e] = (float)svp[o][1][e]; }
        } else {
          load_h8(w.svh + n0, sg);
          load_h8(w.svh + width + n0, su);
        }
        v8h out_hv;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          float gv = (g[e] * RS) * sg[e], uv = (u[e] * RS) * su[e];
          /* swiglu_clamped's clip, before the activation: the gate above only, the up side on both sides. A limit of
           * 0 skips it, so the bits version 1 and version 2 wrote stand. */
          if (p.limit > 0.0f) {
            gv = fminf(gv, p.limit);
            uv = fminf(fmaxf(uv, -p.limit), p.limit);
          }
          /* Keep version 1's silu bits; gelu_tanh matches libref's act_gelu_tanh and libr4d's encoder. */
          const float av = p.glu ? 0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)))
                                 : gv * (1.0f / (1.0f + expf(-gv)));
          out_hv[e] = live ? (_Float16)(av * uv) : (_Float16)0.f;
        }
        const v4u out_u = __builtin_bit_cast(v4u, out_hv);
        if (p.h_rot)  // v3 EPI 1: staged into lds[0..4096) after xs reads finish below
          hrot_u[o] = out_u;
        else
          st_row<kStH>((_Float16*)p.y + (size_t)row * p.y_pitch + n0, out_u);
      } else {  // EPI 2: y = bf16((had * 1/sqrt(128)) * svh)
        float r[8], sv[8];
        if constexpr (EPIC) {  // paired (even, odd) tile sums; even OPW reuses even o's pass for odd o
          if (OPW % 2 != 0 || o % 2 == 0) {
            const int t_even = (OPW % 2 == 0) ? t : (t & ~1);
#pragma unroll
            for (int e = 0; e < 8; e++) { epc_e[e] = 0.f; epc_o[e] = 0.f; }
#pragma unroll
            for (int t2 = 0; t2 < 8; t2++) {
              const float sg = (__builtin_popcount(t_even & t2) & 1) ? -1.f : 1.f;
              const v4f a = *(const v4f*)(xs + t2 * 256 + lane * 8);
              const v4f b = *(const v4f*)(xs + t2 * 256 + lane * 8 + 4);
              float* acc8 = (t2 & 1) ? epc_o : epc_e;
#pragma unroll
              for (int e = 0; e < 4; e++) {
                acc8[e] = fmaf(sg, a[e], acc8[e]);
                acc8[4 + e] = fmaf(sg, b[e], acc8[4 + e]);
              }
            }
          }
          const bool odd_t = (OPW % 2 == 0) ? (o % 2 != 0) : ((t & 1) != 0);
#pragma unroll
          for (int e = 0; e < 8; e++) r[e] = odd_t ? epc_e[e] - epc_o[e] : epc_e[e] + epc_o[e];
        } else {
          had_tiles(xs, t, lane, r);
        }
        if constexpr (PRE) {
#pragma unroll
          for (int e = 0; e < 8; e++) sv[e] = (float)svp[o][0][e];
        } else {
          load_h8(w.svh + n0, sv);
        }
        if constexpr (RELU2) {
          v8h out_hv;
          if (!live) {
#pragma unroll
            for (int e = 0; e < 8; e++) out_hv[e] = (_Float16)0.f;
          } else {
            const float lim = p.limit;
            const float inv_lim = lim > 0.f ? (1.f / lim) : 0.f;
#pragma unroll
            for (int e = 0; e < 8; e++) {
              const float v0 = (r[e] * RS) * sv[e];
              float rv = v0 > 0.f ? v0 : 0.f;
              if (lim > 0.f && rv > 0.f) {
                const float em2z = exp2f(-2.8853900817779268f * (rv * inv_lim));
                const float tv = lim * ((1.f - em2z) / (1.f + em2z));
                const uint32_t bits = __builtin_bit_cast(uint32_t, tv);
                const uint32_t rbits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
                rv = __builtin_bit_cast(float, rbits);
              }
              out_hv[e] = (_Float16)(rv * rv);
            }
          }
          const v4u out_u = __builtin_bit_cast(v4u, out_hv);
          if (p.h_rot)
            hrot_u[o] = out_u;
          else
            st_row<kStH>((_Float16*)p.y + (size_t)row * p.y_pitch + n0, out_u);
        } else if constexpr (ACC_OUT) {
          if (live && slot >= 0 && (uint32_t)slot < (uint32_t)M_tok * (uint32_t)p.top_k) {
            const uint32_t tok = inv_k
                ? (uint32_t)min((uint32_t)__umulhi((uint32_t)slot, inv_k), (uint32_t)(M_tok - 1))
                : (uint32_t)min((uint32_t)slot, (uint32_t)(M_tok - 1));
            const uint32_t kj = min((uint32_t)slot - tok * (uint32_t)p.top_k, (uint32_t)(p.top_k - 1));
            const float ew_v = ew_f32
                ? ((const float*)ktqi_uniform_ptr(ew))[(size_t)tok * (size_t)ew_pitch + kj]
                : __builtin_bit_cast(float, (unsigned)((const uint16_t*)ktqi_uniform_ptr(ew))[(size_t)tok * (size_t)ew_pitch + kj] << 16);
            int32_t* const dst = (int32_t*)ktqi_uniform_ptr(acc_i32) + (size_t)tok * (size_t)p.y_cols + n0;
            unsigned* const ovf_cnt = (unsigned*)ktqi_uniform_ptr(ovf);
            int32_t* const ovf_rec = (int32_t*)((unsigned char*)ovf_cnt + 256);
            const float w_rs = RS * ew_v;
            /* Keep top_k * |qv| <= INT32_MAX (qv = round(val * 32768)) across any top_k >= 9
             * (e.g. top_k = 9 on Nemotron-H 74B) while staying bit-identical at 8192.0f for top_k <= 8. */
            const float acc_lim = p.top_k > 8 ? (65535.0f / (float)p.top_k) : 8192.0f;
            float val[8];
            int qv[8];
            bool any_ovf = false;
#pragma unroll
            for (int e = 0; e < 8; e++) {
              val[e] = (r[e] * w_rs) * sv[e];
              const bool is_ovf = !(fabsf(val[e]) < acc_lim);
              any_ovf = any_ovf || is_ovf;
              qv[e] = is_ovf ? 0 : __float2int_rn(val[e] * 32768.0f);
            }
            if (__builtin_expect(!any_ovf, 1)) {
#pragma unroll
              for (int e = 0; e < 8; e++)
                if (qv[e] != 0) atomicAdd(dst + e, qv[e]);
            } else {
#pragma unroll
              for (int e = 0; e < 8; e++) {
                if (fabsf(val[e]) < acc_lim) {
                  if (qv[e] != 0) atomicAdd(dst + e, qv[e]);
                } else {
                  const unsigned idx = atomicAdd(ovf_cnt, 1u);
                  if (idx < 65536u) {
                    ovf_rec[3u * idx + 0u] = (int32_t)tok;
                    ovf_rec[3u * idx + 1u] = (int32_t)(n0 + e);
                    ovf_rec[3u * idx + 2u] = __builtin_bit_cast(int32_t, val[e]);
                  }
                }
              }
            }
          }
        } else if constexpr (__is_same(G, Ktqr4dGemm)) {
          /* MoE down output y is always BF16 (d->y_dt == 0, yr16 == 0); eliding dead f16/f32/yr16
           * branches trims 142K instructions across ktqi.so, and bitwise masking preserves +0x0000 on !live. */
          const unsigned live_m = live ? 0xFFFFFFFFu : 0u;
          v4u out;
#pragma unroll
          for (int q = 0; q < 4; q++)
            out[q] = (((unsigned)f32_to_bf16((r[2 * q] * RS) * sv[2 * q]) |
                       ((unsigned)f32_to_bf16((r[2 * q + 1] * RS) * sv[2 * q + 1]) << 16)) & live_m);
          st_row<kStY>((unsigned short*)p.y + (size_t)row * p.y_pitch + n0, out);
        } else {
        const int ny = yr16 ? t * (width / 8) + cb * 16 + 8 * h : n0;   // the store's column (R16: the vocabulary row)
        if (p.y_dt == 2) {  // the dense GEMM's f16 y
          v8h oh_hv;
#pragma unroll
          for (int e = 0; e < 8; e++) oh_hv[e] = live ? (_Float16)((r[e] * RS) * sv[e]) : (_Float16)0.f;
          *(v4u*)((_Float16*)p.y + (size_t)row * p.y_pitch + ny) = __builtin_bit_cast(v4u, oh_hv);
        } else if (p.y_dt == 1) {  // the dense GEMM's f32 y (the logits): the same values, unrounded
          v4f o0, o1;
#pragma unroll
          for (int e = 0; e < 4; e++) {
            o0[e] = live ? (r[e] * RS) * sv[e] : 0.f;
            o1[e] = live ? (r[4 + e] * RS) * sv[4 + e] : 0.f;
          }
          float* yf = (float*)p.y + (size_t)row * p.y_pitch + ny;
          *(v4f*)yf = o0;
          *(v4f*)(yf + 4) = o1;
        } else {
          v4u out;
#pragma unroll
          for (int q = 0; q < 4; q++)
            out[q] = live ? (unsigned)f32_to_bf16((r[2 * q] * RS) * sv[2 * q]) |
                                ((unsigned)f32_to_bf16((r[2 * q + 1] * RS) * sv[2 * q + 1]) << 16)
                          : 0u;
          st_row<kStY>((unsigned short*)p.y + (size_t)row * p.y_pitch + ny, out);
        }
        }
      }
    }
  }
  if constexpr (MATS == 2 || RELU2) {  // (template constant: down compiles none of this)
    if (p.h_rot) {
      // v3 EPI 1 (h_rot): the block's h rows, staged above, rotated with DOWN's suh -- exactly down's step 1
      // (prep_rotate for down: x = h f16, suh = down's, rotate128's rounding), so the pair is bit-identical to the
      // h_rot = 0 pair. With p.h_rot == 2 (opt-in fused h_a8), quantize each rotated 128-feature block directly to
      // compact a8g128 + MAD byte-sum biases (int8 aq[y_cols] + f32 sa[ncb] + i32 bs[2*ncb]) in-place in the row's
      // 2 * y_pitch bytes so down skips moe_prep in both AUTO (dot_run + i8 WMMA) and I8 modes.
      // One wave a row of the pass; a row not in the run is not written, a dropped row is zeros.
      lds_barrier();
      if (!ksplit && writer && in_run) {
#pragma unroll
        for (int o = 0; o < OPW; o++) {
          const int t = col_local * OPW + o;
          *(v4u*)((_Float16*)lds + (lane & 15) * 128 + 16 * t + 8 * h) = hrot_u[o];
        }
      }
      lds_barrier();
      typedef const __attribute__((address_space(1))) v2u* gv2;
      const _Float16* hst = (const _Float16*)lds;
      const int nwv = (MATS == 2) ? (int)(KTQR4D_BDIM / WAVE32) : WV;
      const int wv = (MATS == 2) ? __builtin_amdgcn_readfirstlane((int)(threadIdx.x / WAVE32)) : col_local;
      const int rc = row - (lane & 15);
      const v2u sr = *(gv2)((const unsigned char*)w.dn_suh + (size_t)(cb * 128 + 4 * lane) * 2);
      for (int i = wv; i < 16; i += nwv) {
        if (!__builtin_amdgcn_readlane((int)in_run, i)) continue;  // wave-uniform
        const bool li = __builtin_amdgcn_readlane((int)live, i);
        const v2u xr = *(const v2u*)(hst + i * 128 + 4 * lane);
        const v2u o = li ? rotate128_math(xr, sr, true, lane) : (v2u)(0u);
        if (p.h_rot >= 2) {
          const int h_w = MATS == 2 ? w.rows / 2 : w.rows;
          const int ncb_h = h_w / 128;
          unsigned char* const rb = (unsigned char*)p.y + (size_t)(rc + i) * (size_t)p.y_pitch * 2;
          if (li) {
            const unsigned w0 = o[0], w1 = o[1];
            const v2h ha = __builtin_bit_cast(v2h, w0), hb = __builtin_bit_cast(v2h, w1);
            float mx = fmaxf(fmaxf(fabsf((float)ha[0]), fabsf((float)ha[1])),
                             fmaxf(fabsf((float)hb[0]), fabsf((float)hb[1])));
            mx = fmaxf(mx, dpp_f<0x161>(mx));
            mx = fmaxf(mx, dpp_f<0x162>(mx));
            mx = fmaxf(mx, dpp_f<0x164>(mx));
            mx = fmaxf(mx, dpp_f<0x168>(mx));
            mx = fmaxf(mx, x16_f(mx));
            const float inv = ktqi_a8_inv(mx), sc = ktqi_a8_scale(mx);
            const unsigned q4 = (unsigned)(ktqi_a8_q((float)ha[0], inv) & 0xFF) |
                                ((unsigned)(ktqi_a8_q((float)ha[1], inv) & 0xFF) << 8) |
                                ((unsigned)(ktqi_a8_q((float)hb[0], inv) & 0xFF) << 16) |
                                ((unsigned)(ktqi_a8_q((float)hb[1], inv) & 0xFF) << 24);
            *(unsigned*)(rb + (size_t)(cb * 128 + 4 * lane)) = q4;
            if (lane == 0) ((float*)(rb + (size_t)h_w))[cb] = sc;
            if (p.h_rot == 2) {
              /* MAD byte-sum biases only needed when down may run dot_run (AUTO/DOT).
               * p.h_rot == 3 skips this reduction and store on pure I8 prefill. */
              const int s4 = ktqi_mad_half_sum_i32(
                  __builtin_amdgcn_sudot4(true, (int)q4, true, 0x01010101, 0, false));
              if (lane < 2) ((int*)(rb + (size_t)h_w + (size_t)4 * ncb_h))[2 * cb + lane] = 126 * s4;
            }
          } else {
            *(unsigned*)(rb + (size_t)(cb * 128 + 4 * lane)) = 0u;
            if (lane == 0) ((float*)(rb + (size_t)h_w))[cb] = 0.0f;
            if (p.h_rot == 2 && lane < 2)
              ((int*)(rb + (size_t)h_w + (size_t)4 * ncb_h))[2 * cb + lane] = 0;
          }
        } else {
          st_row<kStH>((_Float16*)p.y + (size_t)(rc + i) * p.y_pitch + cb * 128 + 4 * lane, o);
        }
      }
    }
  }
  if constexpr (LAST_BAR) lds_barrier();  // xs (and, next pass, the rotated rows) are rewritten
}

#endif  // KTQR4D_COMMON_HIP_H
