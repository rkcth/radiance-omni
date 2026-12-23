// r4d_ar_wres_write.hip -- NemoChonk wide-residual write fused with 2-rank exact all-reduce.
// Extracted cleanly from StillDeadcode/radiance v2.11.0 r4d_ar_oneshot_2rank_exact.hip so Omni's
// hardened r4d_ar_oneshot_2rank_exact.hip remains untouched.

#include "r4d.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_hc.h"      // the gather word and the hc write word, shared with the rotated wire
#include "r4d_ar_wres.h"    // NemoChonk wide-residual write fused with the two-rank exact all-reduce
#include "r4d_ar_arc.h"     // the lossless chunk codec of the coded pushes
#include "r4d_ar_arc2.h"    // two-rank coded slot layout and wave-coalesced pack/sum/unpack
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace {

#define R4D_AR_SPIN_MAX 4000000000ULL
#define R4D_AR_MAX_BLOCKS 512
#define R4D_ARC_STAGES_MAX 16
constexpr uint32_t kWave = 32u;

struct ArWresKargs {
  const int4*     u4;
  const int4*     u2_4;
  int4*           peer_base;
  const int4*     my_base;
  unsigned int*   peer_flags;
  unsigned int*   my_flags;
  unsigned int*   seq_ctrs;
  const void*     wl;
  const void*     rl;
  unsigned short* s_buf;
  long long*      gate;
  unsigned int*   gate_ctr;
  long            sld;
  long            wst;
  long            rst;
  long            stage;
  int             n16;
  int             n;
  int             ns;
  int             wbf16;
  int             rbf16;
  float           mf;
  int             slot_stride16;
  int             drain;
  int             acq;
  unsigned int    nbw;
  int             S;
};

typedef const __attribute__((address_space(4))) ArWresKargs ArWresKargsKarg;
using ArWresKarg = ArWresKargsKarg*;

__device__ __forceinline__ ArWresKarg ar_wres_karg() {
  ArWresKarg p = (ArWresKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(p));
#endif
  return p;
}

__device__ __forceinline__ void store_sys_rel(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ unsigned int ar_wave_sum_u32(unsigned int h) {
  h += r4d_xor_lane_u32<16>(h);
  h += r4d_xor_lane_u32<8>(h);
  h += r4d_xor_lane_u32<4>(h);
  h += r4d_xor_lane_u32<2>(h);
  h += r4d_xor_lane_u32<1>(h);
  return h;
}

__device__ __forceinline__ r4d_u32x4 ar_i4_to_u4(int4 v) {
  return r4d_u32x4{ (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
}

__device__ __forceinline__ int4 ar_u4_to_i4(r4d_u32x4 v) {
  return make_int4((int)v[0], (int)v[1], (int)v[2], (int)v[3]);
}

__device__ __forceinline__ unsigned int ar_archk_u4v(r4d_u32x4 v, unsigned int e) {
  return r4d_archk_mix(v[0], e) + r4d_archk_mix(v[1], e + 1u) +
         r4d_archk_mix(v[2], e + 2u) + r4d_archk_mix(v[3], e + 3u);
}

[[maybe_unused]] __device__ __forceinline__ float rd_to_f(const float& x) { return x; }
[[maybe_unused]] __device__ __forceinline__ float rd_to_f(const __half& x) { return __half2float(x); }
[[maybe_unused]] __device__ __forceinline__ float rd_to_f(const __hip_bfloat16& x) { return (float)x; }
[[maybe_unused]] __device__ __forceinline__ void rd_from_f(float v, float& o) { o = v; }
[[maybe_unused]] __device__ __forceinline__ void rd_from_f(float v, __half& o) { o = __float2half(v); }
[[maybe_unused]] __device__ __forceinline__ void rd_from_f(float v, __hip_bfloat16& o) { o = (__hip_bfloat16)v; }

/* Whole-32-bit exact bf16x8 add matching (__hip_bfloat16)((float)a + (float)b) bit-for-bit. */
__device__ __forceinline__ r4d_u32x4 ar_add_bf16x8_u4(const r4d_u32x4& a, const r4d_u32x4& b) {
  return r4d_u32x4{
    bf16x2_rne_nan(bf16w_lo(a[0]) + bf16w_lo(b[0]), bf16w_hi(a[0]) + bf16w_hi(b[0])),
    bf16x2_rne_nan(bf16w_lo(a[1]) + bf16w_lo(b[1]), bf16w_hi(a[1]) + bf16w_hi(b[1])),
    bf16x2_rne_nan(bf16w_lo(a[2]) + bf16w_lo(b[2]), bf16w_hi(a[2]) + bf16w_hi(b[2])),
    bf16x2_rne_nan(bf16w_lo(a[3]) + bf16w_lo(b[3]), bf16w_hi(a[3]) + bf16w_hi(b[3]))
  };
}

__device__ __forceinline__ r4d_u32x4 ar_wres_u_word_u4(const r4d_u32x4* __restrict__ u4,
                                                       const r4d_u32x4* __restrict__ u2_4, int k) {
  const r4d_u32x4 a = u4[k];
  return u2_4 ? ar_add_bf16x8_u4(a, u2_4[k]) : a;
}

/* Single-pass coded checksum + decode over wave chunks [k0, k0 + 32): reads the fine-grained
 * peer slot once instead of once for r4d_arc2_sum and again for r4d_arc2_get. Bit-identical to
 * r4d_arc2_sum + r4d_arc2_get in r4d_ar_arc2.h. */
__device__ __forceinline__ r4d_u32x4 ar_arc2_sum_get(
    const R4dArc2& s, int k0, unsigned int& hh) {
  const int lane = (int)(threadIdx.x & 31u);
  const unsigned bw = s.bases[k0 >> 5];
  if (lane == 0) hh += r4d_archk_mix(bw, R4D_ARC2_BASES + (unsigned)(k0 >> 5));
  unsigned ld[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const unsigned at = 3u * (unsigned)k0 + (unsigned)(32 * j + lane);
    ld[j] = s.packed[at];
    hh += r4d_archk_mix(ld[j], at);
  }
  const unsigned base = (bw >> ((lane >> 3) * 8)) & 0xffu;
  unsigned sp = 0u;
  if (base == 0xFFu) {
    sp = s.spill[k0 + lane];
    hh += r4d_archk_mix(sp, R4D_ARC2_SPILL + (unsigned)(k0 + lane));
  }
  unsigned w[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int q = 3 * lane + i, sl = q & 31, j = q >> 5;
    const unsigned a0 = r4d_arc_shfl(ld[0], sl);
    const unsigned a1 = r4d_arc_shfl(ld[1], sl);
    const unsigned a2 = r4d_arc_shfl(ld[2], sl);
    w[i] = (j == 0) ? a0 : (j == 1) ? a1 : a2;
  }
  if (base == 0xFFu) return r4d_u32x4{ w[0], w[1], w[2], sp };
  return ar_i4_to_u4(r4d_arc_dec(w, base));
}

/* LDS-only DPP publish of a block/stage push checksum and release flag. */
__device__ __forceinline__ void ar_archk_publish(
    unsigned int hck, unsigned int* peer_flags, unsigned int nbw,
    unsigned int slot, unsigned int v, unsigned int seq, int drain,
    bool late, unsigned int* s_ck_put, uint32_t nw) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
  hck = ar_wave_sum_u32(hck);
  if (lane == 0u) s_ck_put[wave] = hck;
  if (drain == 1 || late) __threadfence_system();
  else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
  r4d_lds_barrier();
  if (tid == 0u) {
    unsigned int t = 0u;
    for (uint32_t w = 0u; w < nw; ++w) t += s_ck_put[w];
    unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, v);
    if (late) {
      store_sys_rel(cw, t + seq * R4D_ARCHK_SALT);
    } else {
      __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      if (drain == 2) __threadfence_system();
      store_sys_rel(&peer_flags[v], seq);
    }
  }
}

/* LDS-only DPP push-check wait matching r4d_archk_wait (r4d_ar_seq.h). */
template <typename F>
__device__ __forceinline__ void ar_archk_wait(
    unsigned int* my_flags, unsigned int nbw, unsigned int slot,
    unsigned int v, unsigned int seq, unsigned int* s_ck_chk,
    unsigned int& s_ck_ok, uint32_t nw, const F& rehash) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
  const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
  for (;;) {
    const unsigned int want = (tid == 0u)
        ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, v),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0u;
    unsigned int h = 0u;
    rehash(h);
    h = ar_wave_sum_u32(h);
    if (lane == 0u) s_ck_chk[wave] = h;
    r4d_lds_barrier();
    if (tid == 0u) {
      unsigned int t = 0u;
      for (uint32_t w = 0u; w < nw; ++w) t += s_ck_chk[w];
      const bool ok = (t + seq * R4D_ARCHK_SALT == want);
      if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
      s_ck_ok = ok ? 1u : 0u;
    }
    r4d_lds_barrier();
    if (s_ck_ok) return;
    r4d_lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __builtin_amdgcn_s_sleep(2);
  }
}

/* Word handshake identical to r4d_ar_word_handshake, using DPP wave sums and invoking `prefetch`
 * after pushing and publishing peer_flags[b] and before spinning on my_flags[b]. */
template <typename P, typename PRE, typename F>
__device__ __forceinline__ void ar_word_handshake_prefetch(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain,
    uint32_t nw, const P& push, const PRE& prefetch, const F& rehash) {
  __shared__ unsigned int s_wput[32];
  __shared__ unsigned int s_wchk[32];
  __shared__ unsigned int s_wok;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
  const bool late = (drain == 4);
  if (late) {
    if (tid == 0u) store_sys_rel(&peer_flags[b], seq);
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
  }
  unsigned int hck = 0u;
  push(hck);
  hck = ar_wave_sum_u32(hck);
  if (lane == 0u) s_wput[wave] = hck;
  if (drain == 1 || late) __threadfence_system();
  else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
  r4d_lds_barrier();
  if (tid == 0u) {
    unsigned int t = 0u;
    for (uint32_t w = 0u; w < nw; ++w) t += s_wput[w];
    unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
    if (late) {
      store_sys_rel(cw, t + seq * R4D_ARCHK_SALT);
    } else {
      __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      if (drain == 2) __threadfence_system();
      store_sys_rel(&peer_flags[b], seq);
    }
  }
  prefetch();
  if (tid == 0u) {
    unsigned long long z = 0;
    while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_SYSTEM), seq)) {
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
    }
  }
  r4d_lds_barrier();
  const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
  for (;;) {
    const unsigned int want = (tid == 0u)
        ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0u;
    unsigned int h = 0u;
    rehash(h);
    h = ar_wave_sum_u32(h);
    if (lane == 0u) s_wchk[wave] = h;
    r4d_lds_barrier();
    if (tid == 0u) {
      unsigned int t = 0u;
      for (uint32_t w = 0u; w < nw; ++w) t += s_wchk[w];
      const bool ok = (t + seq * R4D_ARCHK_SALT == want);
      if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
      s_wok = ok ? 1u : 0u;
    }
    r4d_lds_barrier();
    if (s_wok) return;
    r4d_lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __builtin_amdgcn_s_sleep(2);
  }
}

/* Lane-indexed wide-residual write coefficients loaded into LDS once per workgroup: keeps
 * R4dArWresCoeff (16 SGPRs) out of live SGPRs and ensures vector-only loads (zero s_load) behind
 * r4d_chain_wait_vec(). s_cf[0][k] = beta_k, s_cf[1][k] = gamma_k. */
__device__ __forceinline__ void ar_wres_load_cf(
    ArWresKarg K, float s_cf[2][R4D_ARWRES_MAX]) {
  const uint32_t tid = threadIdx.x;
  if (tid < 2u * (uint32_t)R4D_ARWRES_MAX) {
    const int which = (int)(tid >> 3);
    const int k = (int)(tid & 7u);
    float v = 0.0f;
    if (k < K->ns) {
      if (which == 0) {
        v = arw_rnd(2.0f * arw_sigm(arw_coef_at(K->wl, K->wbf16, K->wst, k)));
      } else {
        const float fg = K->mf * arw_sigm(-arw_coef_at(K->rl, K->rbf16, K->rst, k));
        v = arw_rnd(1.0f - fg);
      }
    }
    s_cf[which][k] = v;
  }
}

/* Wave-1 variant (requires nt >= 64) so wave 0 does not stall on logit loads before polling. */
__device__ __forceinline__ void ar_wres_load_cf_w1(
    ArWresKarg K, float s_cf[2][R4D_ARWRES_MAX]) {
  const uint32_t ctid = threadIdx.x - kWave;
  if (ctid < 2u * (uint32_t)R4D_ARWRES_MAX) {
    const int which = (int)(ctid >> 3);
    const int k = (int)(ctid & 7u);
    float v = 0.0f;
    if (k < K->ns) {
      if (which == 0) {
        v = arw_rnd(2.0f * arw_sigm(arw_coef_at(K->wl, K->wbf16, K->wst, k)));
      } else {
        const float fg = K->mf * arw_sigm(-arw_coef_at(K->rl, K->rbf16, K->rst, k));
        v = arw_rnd(1.0f - fg);
      }
    }
    s_cf[which][k] = v;
  }
}

/* Whole-32-bit exact single-stream wide-residual update matching r4d_ar_wres.h bit-for-bit. */
__device__ __forceinline__ r4d_u32x4 ar_wres_update_stream(
    const float uv[8], const r4d_u32x4& in_s, float g, float b) {
  const float sb[8] = {
    bf16w_lo(in_s[0]), bf16w_hi(in_s[0]),
    bf16w_lo(in_s[1]), bf16w_hi(in_s[1]),
    bf16w_lo(in_s[2]), bf16w_hi(in_s[2]),
    bf16w_lo(in_s[3]), bf16w_hi(in_s[3])
  };
  uint32_t nhi[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const float kept = __uint_as_float(bf16_hi_rne_nan(sb[q] * g) & 0xFFFF0000u);
    const float add = uv[q] * b;
    nhi[q] = bf16_hi_rne_nan(kept + add);
  }
  return r4d_u32x4{
    bf16_pack_hi(nhi[0], nhi[1]), bf16_pack_hi(nhi[2], nhi[3]),
    bf16_pack_hi(nhi[4], nhi[5]), bf16_pack_hi(nhi[6], nhi[7])
  };
}

__device__ __forceinline__ void ar_wres_word_lds(
    unsigned short* __restrict__ s_buf, int row, int i0, int n, int ns, long sld,
    const r4d_u32x4& u_word, const float s_cf[2][R4D_ARWRES_MAX]) {
  const float uv[8] = {
    bf16w_lo(u_word[0]), bf16w_hi(u_word[0]),
    bf16w_lo(u_word[1]), bf16w_hi(u_word[1]),
    bf16w_lo(u_word[2]), bf16w_hi(u_word[2]),
    bf16w_lo(u_word[3]), bf16w_hi(u_word[3])
  };
  unsigned short* const srow = s_buf + (long)row * sld + i0;
  if (ns == 3) {
    r4d_u32x4* const p0 = reinterpret_cast<r4d_u32x4*>(srow);
    r4d_u32x4* const p1 = reinterpret_cast<r4d_u32x4*>(srow + (long)n);
    r4d_u32x4* const p2 = reinterpret_cast<r4d_u32x4*>(srow + 2L * (long)n);
    const r4d_u32x4 s0 = *p0, s1 = *p1, s2 = *p2;
    *p0 = ar_wres_update_stream(uv, s0, s_cf[1][0], s_cf[0][0]);
    *p1 = ar_wres_update_stream(uv, s1, s_cf[1][1], s_cf[0][1]);
    *p2 = ar_wres_update_stream(uv, s2, s_cf[1][2], s_cf[0][2]);
  } else {
    for (int k = 0; k < ns; ++k) {
      r4d_u32x4* const sp = reinterpret_cast<r4d_u32x4*>(srow + (long)k * n);
      *sp = ar_wres_update_stream(uv, *sp, s_cf[1][k], s_cf[0][k]);
    }
  }
}

// ========================================================================= ar_wres_write (2-rank)

// Register form of ar_wres_write (P2P decode / verify, <= 1 word/thread).
// Uses scalar-named sp0..sp2 for ns <= 3 (zero VGPR scratch), lane-indexed s_cf in LDS (zero
// non-karg scalar loads behind r4d_chain_wait_vec()), and defers coeff/gate/parity/S loads into
// the PCIe RTT.
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_wres_write_reg_kernel(ArWresKargs K_arg) {
  (void)K_arg;
  {
    const ArWresKarg Kw = ar_wres_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ float s_cf[2][R4D_ARWRES_MAX];
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int k, row, i0;
  bool live;
  r4d_u32x4 v;
  {
    const ArWresKarg K0 = ar_wres_karg();
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid == 0) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n16) end = n16;
    k = start + tid;
    live = (k < end);
    const int kk = live ? k : 0;
    const int wpr = K0->n >> 3;
    row = kk / wpr;
    i0 = (kk - row * wpr) * 8;
    const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(K0->u4);
    const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(K0->u2_4);
    v = ar_wres_u_word_u4(u4, u2_4, kk);
    if (tid == 0) s_seq = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    r4d_lds_barrier();
  }

  r4d_u32x4 sp0 = {}, sp1 = {}, sp2 = {};
  r4d_u32x4 m = { 0u, 0u, 0u, 0u };
  {
    const ArWresKarg Kh = ar_wres_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    ar_word_handshake_prefetch(
        Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw,
        [&](unsigned int& hh) {
          if (live) {
            ps[k] = v;
            hh = ar_archk_u4v(v, 4u * (unsigned)k);
          }
        },
        [&]() {
          const ArWresKarg Kp = ar_wres_karg();
          ar_wres_load_cf_w1(Kp, s_cf);
          if (tid == (int)kWave) {
            s_gate_word = Kp->gate
                ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                : 0LL;
          }
          if (tid >= (int)kWave) {
            unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
            const uint32_t ctid = (uint32_t)tid - kWave;
            const uint32_t nt_tail = (uint32_t)nt - kWave;
            for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                 j += nt_tail * (unsigned)nb)
              atomicAdd(&par[j], 1u);
          }
          if (live && Kp->ns <= 3) {
            const unsigned short* const srow = Kp->s_buf + (long)row * Kp->sld + i0;
            const long stride_n = (long)Kp->n;
            const int ns = Kp->ns;
            if (ns > 0) sp0 = *reinterpret_cast<const r4d_u32x4*>(srow);
            if (ns > 1) sp1 = *reinterpret_cast<const r4d_u32x4*>(srow + stride_n);
            if (ns > 2) sp2 = *reinterpret_cast<const r4d_u32x4*>(srow + 2L * stride_n);
          }
        },
        [&](unsigned int& hh) {
          if (live) {
            m = ms[k];
            hh += ar_archk_u4v(m, 4u * (unsigned)k);
          }
        });
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  if (live) {
    const ArWresKarg Ke = ar_wres_karg();
    const r4d_u32x4 r = ar_add_bf16x8_u4(v, m);
    const int ns = Ke->ns;
    if (ns <= 3) {
      const float uv[8] = {
        bf16w_lo(r[0]), bf16w_hi(r[0]),
        bf16w_lo(r[1]), bf16w_hi(r[1]),
        bf16w_lo(r[2]), bf16w_hi(r[2]),
        bf16w_lo(r[3]), bf16w_hi(r[3])
      };
      unsigned short* const srow = Ke->s_buf + (long)row * Ke->sld + i0;
      const long stride_n = (long)Ke->n;
      if (ns > 0)
        *reinterpret_cast<r4d_u32x4*>(srow) =
            ar_wres_update_stream(uv, sp0, s_cf[1][0], s_cf[0][0]);
      if (ns > 1)
        *reinterpret_cast<r4d_u32x4*>(srow + stride_n) =
            ar_wres_update_stream(uv, sp1, s_cf[1][1], s_cf[0][1]);
      if (ns > 2)
        *reinterpret_cast<r4d_u32x4*>(srow + 2L * stride_n) =
            ar_wres_update_stream(uv, sp2, s_cf[1][2], s_cf[0][2]);
    } else {
      ar_wres_word_lds(Ke->s_buf, row, i0, Ke->n, ns, Ke->sld, r, s_cf);
    }
  }
  if (CH::on) r4d_chain_done();
}

// Plain / host-mailbox fallback of ar_wres_write.
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_wres_write_kernel(ArWresKargs K_arg) {
  (void)K_arg;
  {
    const ArWresKarg Kw = ar_wres_karg();
    if (!Kw->stage) r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ unsigned int s_ck_put[32], s_ck_chk[32], s_ck_ok;
  __shared__ float s_cf[2][R4D_ARWRES_MAX];
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end;
  {
    const ArWresKarg K0 = ar_wres_karg();
    const long long gw = r4d_ar_link_word(K0->gate, (unsigned int)tid);
    if (tid == 0) s_gate_word = gw;
    ar_wres_load_cf(K0, s_cf);
    r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    start = b * w;
    end = start + w;
    if (end > n16) end = n16;
  }

  {
    const ArWresKarg Kh = ar_wres_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kh->u4);
    const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kh->u2_4);
    const long md = r4d_archk_md(Kh->stage, Kh->my_base);
    const int drain = Kh->drain;
    if (drain == 4) {
      if (tid == 0) store_sys_rel(&Kh->peer_flags[b], sq);
      const unsigned long long t0 = wall_clock64();
      while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    for (int k = start + tid; k < end; k += nt) {
      const r4d_u32x4 v = ar_wres_u_word_u4(u4, u2_4, k);
      ps[k] = v;
      hck += ar_archk_u4v(v, 4u * (unsigned)k);
    }
    ar_archk_publish(hck, Kh->peer_flags, Kh->nbw, slot, (unsigned)b, sq, drain,
                     drain == 4, s_ck_put, nw);
    if (tid == 0) {
      unsigned long long z = 0;
      while (r4d_ar_seq_behind(__hip_atomic_load(&Kh->my_flags[b], __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
      }
    }
    r4d_lds_barrier();
    if (Kh->acq) __threadfence_system();
    ar_archk_wait(Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok, nw,
                  [&](unsigned int& h) {
      for (int k = start + tid; k < end; k += nt)
        h += ar_archk_u4v(r4d_archk_keep(&ms[k], md), 4u * (unsigned)k);
    });
    if (md) __syncthreads();
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  {
    const ArWresKarg Ke = ar_wres_karg();
    const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Ke->u4);
    const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Ke->u2_4);
    const r4d_u32x4* const ms0 =
        reinterpret_cast<const r4d_u32x4*>(Ke->my_base + (size_t)s_slot * Ke->slot_stride16);
    const r4d_u32x4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Ke->stage, Ke->my_base));
    const int n = Ke->n;
    const int wpr = n >> 3;
    for (int k = start + tid; k < end; k += nt) {
      const r4d_u32x4 lv = ar_wres_u_word_u4(u4, u2_4, k);
      const r4d_u32x4 r = ar_add_bf16x8_u4(lv, ms[k]);
      const int row = k / wpr, i0 = (k - row * wpr) * 8;
      ar_wres_word_lds(Ke->s_buf, row, i0, n, Ke->ns, Ke->sld, r, s_cf);
    }
  }
  if (CH::on) r4d_chain_done();
}

// Staged lossless coded form of ar_wres_write (S = 1..16, single-loop pipeline with single-pass
// checksum+decode caching and LDS coefficients).
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_wres_write_coded_staged_kernel(ArWresKargs K_arg) {
  (void)K_arg;
  {
    const ArWresKarg Kw = ar_wres_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seqv[R4D_ARC_STAGES_MAX], s_slot;
  __shared__ unsigned int s_ck_put[2][32], s_ck_chk[32], s_ck_ok;
  __shared__ float s_cf[2][R4D_ARWRES_MAX];
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const int lane = tid & 31;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end, ws, S;
  {
    const ArWresKarg K0 = ar_wres_karg();
    S = K0->S;
    unsigned int* const seq_ctrs = K0->seq_ctrs;
    const unsigned int nbw = K0->nbw;
    unsigned int* const par = seq_ctrs + nbw;
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid < S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&par[b], 1u);
    const long long gw = r4d_ar_link_word(K0->gate, (unsigned int)tid);
    ar_wres_load_cf(K0, s_cf);
    const int n16 = K0->n16;
    const int w = ((n16 + nb - 1) / nb + 31) & ~31;
    start = b * w;
    if (start > n16) start = n16;
    end = start + w;
    if (end > n16) end = n16;
    ws = ((w + S - 1) / S + 31) & ~31;
    if (tid == 0) s_gate_word = gw;
    if (tid < S) s_seqv[tid] = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    for (unsigned int j = (unsigned)b + (unsigned)(tid + 1) * (unsigned)nb; j < nbw;
         j += (unsigned)nt * (unsigned)nb)
      atomicAdd(&par[j], 1u);
    r4d_lds_barrier();
  }

  auto lo_of = [&](int j) { const int x = start + j * ws; return x < end ? x : end; };

  if (S == 1) {
    const ArWresKarg Kl = ar_wres_karg();
    if (Kl->drain == 4) {
      if (tid == 0) store_sys_rel(&Kl->peer_flags[b], s_seqv[0]);
      const unsigned long long t0 = wall_clock64();
      while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
  }

#pragma nounroll
  for (int step = 0; step <= S; ++step) {
    if (step < S) {
      const int j = step;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      unsigned int hck = 0u;
      {
        const ArWresKarg Kp = ar_wres_karg();
        const R4dArc2 ps =
            r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, Kp->n16);
        const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kp->u4);
        const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kp->u2_4);
        for (int k = s0 + tid; k < e; k += nt) {
          const r4d_u32x4 v = ar_wres_u_word_u4(u4, u2_4, k);
          hck += r4d_arc2_put(ps, k - lane, ar_u4_to_i4(v));
        }
      }
      {
        const ArWresKarg Kpub = ar_wres_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const int drain = Kpub->drain;
        ar_archk_publish(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                         (S == 1 && drain == 4), s_ck_put[j & 1], nw);
      }
    }
    if (step > 0) {
      const int j = step - 1;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      constexpr int kCacheP = 4;
      r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {};
      {
        const ArWresKarg Kw = ar_wres_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const unsigned int sq = s_seqv[j];
        const unsigned int slot = s_slot;
        const R4dArc2 ms =
            r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, Kw->n16);
        if (tid == 0) {
          unsigned long long z = 0;
          while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
          }
        }
        r4d_lds_barrier();
        if (Kw->acq) __threadfence_system();
        ar_archk_wait(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok, nw,
                      [&](unsigned int& hh) {
          int pass = 0;
          for (int k = s0 + tid; k < e; k += nt, ++pass) {
            if (pass < kCacheP) {
              const r4d_u32x4 dec = ar_arc2_sum_get(ms, k - lane, hh);
              if (pass == 0)      pv0 = dec;
              else if (pass == 1) pv1 = dec;
              else if (pass == 2) pv2 = dec;
              else                pv3 = dec;
            } else {
              hh += r4d_arc2_sum(ms, k - lane);
            }
          }
        });
        if (j == S - 1) {
          r4d_ar_link_landed(Kw->gate, (tid == 0) ? s_gate_word : 0LL, Kw->gate_ctr,
                             (unsigned int)nb, (unsigned int)tid);
        }
      }
      {
        const ArWresKarg Kd = ar_wres_karg();
        const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kd->u4);
        const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kd->u2_4);
        const R4dArc2 ms =
            r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, Kd->n16);
        const int n = Kd->n;
        const int wpr = n >> 3;
        int pass = 0;
        for (int k = s0 + tid; k < e; k += nt, ++pass) {
          r4d_u32x4 pv;
          if (pass < kCacheP) {
            if (pass == 0)      pv = pv0;
            else if (pass == 1) pv = pv1;
            else if (pass == 2) pv = pv2;
            else                pv = pv3;
          } else {
            pv = ar_i4_to_u4(r4d_arc2_get(ms, k - lane));
          }
          const r4d_u32x4 lv = ar_wres_u_word_u4(u4, u2_4, k);
          const r4d_u32x4 r = ar_add_bf16x8_u4(lv, pv);
          const int row = k / wpr, i0 = (k - row * wpr) * 8;
          ar_wres_word_lds(Kd->s_buf, row, i0, n, Kd->ns, Kd->sld, r, s_cf);
        }
      }
    }
  }
  if (CH::on) r4d_chain_done();
}

static int g_ar_stages_pin = -1;
static int ar_coded_stages(int n16, int nb, unsigned nbw, bool gather = false) {
  constexpr int  kStages = 8, kStagesG = 6;
  constexpr long kMin16 = 4096L * 1024L / 16L, kMin16G = 6144L * 1024L / 16L;
  static_assert(kStages <= R4D_ARC_STAGES_MAX && kStagesG <= R4D_ARC_STAGES_MAX,
                "the staged form's parts fit its flag layout");
  int s;
  if (g_ar_stages_pin >= 0) {
    s = g_ar_stages_pin > R4D_ARC_STAGES_MAX ? R4D_ARC_STAGES_MAX : g_ar_stages_pin;
  } else if (gather) {
    s = n16 >= kMin16G ? kStagesG : 0;
  } else {
    s = n16 >= kMin16 ? kStages : 0;
  }
  int S = s;
  while (S > 1 && (long)nb * S > (long)nbw) --S;
  return S >= 2 ? S : 0;
}

static int g_ar_form = -1;
static int g_ar_late_push = 0;
static bool ar_reg_form(int n16, int nb, int nt, long hc, long stage) {
  return g_ar_form != 0 && (n16 + nb - 1) / nb <= nt && hc <= R4D_ARHC_MAX && !stage;
}

}  // namespace

void r4d_ar_wres_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                       long seq_ctrs, long slot_stride16, long u, long u2, long wl, long rl,
                       long s_buf, long M, long n, long ns, long sld, long wbf16, long wst,
                       long rbf16, long rst, double mf, long stream_i, long nblocks, long nthreads,
                       long drain, long acq, long gate, long gate_ctr, long stage, long chain,
                       long coded) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || n % 8)
    throw std::runtime_error("ar_wres_write: n must be a positive multiple of 8");
  if (ns < 1 || ns > R4D_ARWRES_MAX || sld % 8)
    throw std::runtime_error("ar_wres_write: bad streams or sld");
  if (M * n * 2 / 16 > slot_stride16)
    throw std::runtime_error("ar_wres_write: message larger than a slot");
  const int n16 = (int)(M * n * 2 / 16);
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_MAX_BLOCKS) nb = R4D_AR_MAX_BLOCKS;
  const unsigned nbw = (unsigned)r4d_ar_max_blocks();
  if ((unsigned)nb > nbw) nb = (int)nbw;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;

  ArWresKargs K;
  std::memset(&K, 0, sizeof(K));
  K.u4            = (const int4*)u;
  K.u2_4          = (const int4*)u2;
  K.peer_base     = (int4*)peer_scratch;
  K.my_base       = (const int4*)my_scratch;
  K.peer_flags    = (unsigned int*)peer_flags;
  K.my_flags      = (unsigned int*)my_flags;
  K.seq_ctrs      = (unsigned int*)seq_ctrs;
  K.wl            = (const void*)wl;
  K.rl            = (const void*)rl;
  K.s_buf         = (unsigned short*)s_buf;
  K.gate          = (long long*)gate;
  K.gate_ctr      = (unsigned int*)gate_ctr;
  K.sld           = sld;
  K.wst           = wst;
  K.rst           = rst;
  K.stage         = stage;
  K.n16           = n16;
  K.n             = (int)n;
  K.ns            = (int)ns;
  K.wbf16         = (int)wbf16;
  K.rbf16         = (int)rbf16;
  K.mf            = (float)mf;
  K.slot_stride16 = (int)slot_stride16;
  K.drain         = (int)drain;
  K.acq           = (int)acq;
  K.nbw           = nbw;
  K.S             = 1;

  if (coded && r4d_ar_coded2_ok(n16, slot_stride16, stage)) {
    if (nb > n16 / 32) nb = n16 / 32;
    if (g_ar_late_push) K.drain = 4;
    const int stg = (K.drain == 4) ? 0 : ar_coded_stages(n16, nb, nbw);
    K.S = stg ? stg : 1;
    if (chain) r4d_ar_wres_write_coded_staged_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
    else       r4d_ar_wres_write_coded_staged_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
    return;
  }
  if (ar_reg_form(n16, nb, nt, ns, stage)) {
    if (g_ar_late_push) K.drain = 4;
    if (chain) r4d_ar_wres_write_reg_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
    else       r4d_ar_wres_write_reg_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
    return;
  }
  if (chain) r4d_ar_wres_write_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
  else       r4d_ar_wres_write_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
}
