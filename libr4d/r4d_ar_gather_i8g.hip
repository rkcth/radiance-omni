// r4d_ar_gather_i8g.hip -- NemoChonk fused moe_gather + 2-rank exact all-reduce +
// RMSNorm + Hadamard + int8 group quantisation.
// Extracted cleanly from StillDeadcode/radiance v2.11.0 r4d_fused_quant.hip so Omni's
// hardened r4d_fused_quant.hip (including Ripple-65B lerp_sigmoid_had_quant_i8g) remains untouched.

#include "r4d.h"
#include "r4d_ar_seq.h"   // the all-reduce sequence step the fused all-reduce + norm takes
#include "r4d_ar_arc2.h"  // two-rank lossless coded push/sum/unpack (12.1 bits per bf16)
#include "r4d_ar_wide.h"  // the four-rank wide all-reduce transport (ar_rmsnorm_had_quant_iq8r_4rank)
#include "r4d_quant_args.h"
#include "r4d_emit.h"
#include "r4d_chain.h"    // the chained forms of the rotated int8 producers
#include "r4d_common.h"   // r4d_act_threads: the workgroup width, shared with the int8 path
#include "r4d_fwht.h"     // the in-register rotation the `_had_` forms put before the absmax
#include "r4d_q8.h"       // the 8-bit codes: E4M3, or int8 for an int8 trunk linear

#include <cstring>

#define R4D_ARQ_SPIN_MAX 4000000000ULL

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kGroup = 128;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Both reductions use DPP and permlanex16 (r4d_xor_lane, r4d_wave_sum) rather than `__shfl_xor`,
// which gfx1201 lowers to ds_bpermute_b32, an LDS round trip per stage. Same partners in the same
// order, so the same bits.
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ unsigned int fq_wave_sum_u32(unsigned int h) {
    h += r4d_xor_lane_u32<16>(h);
    h += r4d_xor_lane_u32<8>(h);
    h += r4d_xor_lane_u32<4>(h);
    h += r4d_xor_lane_u32<2>(h);
    h += r4d_xor_lane_u32<1>(h);
    return h;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    if (lane == 0u) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum_lds(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    if (lane == 0u) lds[wave] = v;
    r4d_lds_barrier();
    float s = 0.0f;
    if constexpr ((NW & 3u) == 0u) {
#pragma unroll
        for (uint32_t w = 0; w < NW; w += 4u) {
            const float4 q = *reinterpret_cast<const float4*>(lds + w);
            s += q.x; s += q.y; s += q.z; s += q.w;
        }
    } else {
#pragma unroll
        for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    }
    return s;
}

__device__ __forceinline__ int4 vadd_rne_bf16x8(const int4& a, const int4& b) {
    const uint32_t ax = (uint32_t)a.x, ay = (uint32_t)a.y, az = (uint32_t)a.z, aw = (uint32_t)a.w;
    const uint32_t bx = (uint32_t)b.x, by = (uint32_t)b.y, bz = (uint32_t)b.z, bw = (uint32_t)b.w;
    return make_int4(
        (int)bf16x2_rne(bf16w_lo(ax) + bf16w_lo(bx), bf16w_hi(ax) + bf16w_hi(bx)),
        (int)bf16x2_rne(bf16w_lo(ay) + bf16w_lo(by), bf16w_hi(ay) + bf16w_hi(by)),
        (int)bf16x2_rne(bf16w_lo(az) + bf16w_lo(bz), bf16w_hi(az) + bf16w_hi(bz)),
        (int)bf16x2_rne(bf16w_lo(aw) + bf16w_lo(bw), bf16w_hi(aw) + bf16w_hi(bw)));
}

__device__ __forceinline__ r4d_u32x4 fq_i4_to_u4(int4 v) {
    return r4d_u32x4{ (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
}

__device__ __forceinline__ int4 fq_u4_to_i4(r4d_u32x4 v) {
    return make_int4((int)v[0], (int)v[1], (int)v[2], (int)v[3]);
}

__device__ __forceinline__ unsigned int fq_archk_u4v(r4d_u32x4 v, unsigned int e) {
    return r4d_archk_mix(v[0], e) + r4d_archk_mix(v[1], e + 1u) +
           r4d_archk_mix(v[2], e + 2u) + r4d_archk_mix(v[3], e + 3u);
}

__device__ __forceinline__ r4d_u32x4 fq_add_bf16x8_u4(r4d_u32x4 a, r4d_u32x4 b) {
    return r4d_u32x4{
        bf16x2_rne(bf16w_lo(a[0]) + bf16w_lo(b[0]), bf16w_hi(a[0]) + bf16w_hi(b[0])),
        bf16x2_rne(bf16w_lo(a[1]) + bf16w_lo(b[1]), bf16w_hi(a[1]) + bf16w_hi(b[1])),
        bf16x2_rne(bf16w_lo(a[2]) + bf16w_lo(b[2]), bf16w_hi(a[2]) + bf16w_hi(b[2])),
        bf16x2_rne(bf16w_lo(a[3]) + bf16w_lo(b[3]), bf16w_hi(a[3]) + bf16w_hi(b[3]))
    };
}

// Single-pass coded checksum + decode over wave chunks [k0, k0 + 32): reads the fine-grained peer
// slot once instead of once for r4d_arc2_sum and again for r4d_arc2_get. Bit-identical to
// r4d_arc2_sum + r4d_arc2_get in r4d_ar_arc2.h.
__device__ __forceinline__ r4d_u32x4 fq_arc2_sum_get(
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
    return fq_i4_to_u4(r4d_arc_dec(w, base));
}

__device__ __forceinline__ int4 ar_add_res_word8(uint16_t* rr_col, const int4& a, bool vec_ok) {
    if (vec_ok) {
        const int4 rv = *reinterpret_cast<const int4*>(rr_col);
        const int4 h = vadd_rne_bf16x8(rv, a);
        *reinterpret_cast<int4*>(rr_col) = h;
        return h;
    }
    const uint32_t ad[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
    uint32_t od[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint16_t lo = f2bf(bf2f(rr_col[2 * q]) + bf16w_lo(ad[q]));
        const uint16_t hi = f2bf(bf2f(rr_col[2 * q + 1]) + bf16w_hi(ad[q]));
        rr_col[2 * q] = lo;
        rr_col[2 * q + 1] = hi;
        od[q] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    return make_int4((int)od[0], (int)od[1], (int)od[2], (int)od[3]);
}

// A row's sum of squares in the standalone norm's partition (kR4dSumLanes, r4d_common.h): lane
// v < 256 adds columns v, v + 256, ... of `row` in order and the lanes past it add nothing, so a
// row's bits do not depend on the block's width. Issues loads in 8-, 4-, 3-/2-, and 1-wide bursts
// while preserving strict ascending accumulation order.
__device__ __forceinline__ float lanes_sumsq_at(const uint16_t* row, uint32_t n, uint32_t ltid) {
    float ss = 0.0f;
    if (ltid >= kR4dSumLanes) return ss;
    uint32_t i = ltid;
    for (; i + 7u * kR4dSumLanes < n; i += 8u * kR4dSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = bf2f(row[i + (uint32_t)k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    if (i + 3u * kR4dSumLanes < n) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = bf2f(row[i + (uint32_t)k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 4; ++k) ss += v[k] * v[k];
        i += 4u * kR4dSumLanes;
    }
    if (i + 2u * kR4dSumLanes < n) {
        const float v0 = bf2f(row[i]);
        const float v1 = bf2f(row[i + kR4dSumLanes]);
        const float v2 = bf2f(row[i + 2u * kR4dSumLanes]);
        ss += v0 * v0;
        ss += v1 * v1;
        ss += v2 * v2;
        i += 3u * kR4dSumLanes;
    } else if (i + kR4dSumLanes < n) {
        const float v0 = bf2f(row[i]);
        const float v1 = bf2f(row[i + kR4dSumLanes]);
        ss += v0 * v0;
        ss += v1 * v1;
        i += 2u * kR4dSumLanes;
    }
    if (i < n) {
        const float v0 = bf2f(row[i]);
        ss += v0 * v0;
    }
    return ss;
}

__device__ __forceinline__ float lanes_sumsq(const uint16_t* row, uint32_t n) {
    return lanes_sumsq_at(row, n, threadIdx.x);
}

// Quantise one 128-column group from the four bf16-rounded values a lane owns. The clamp in
// q8_pack4 is required (see r4d_q8.h): v_cvt_pk_fp8_f32 returns NaN out of range, and
// `amax * (1/scale)` can land an ulp above 448.
//
// I8 writes int8 codes at amax / 127 instead (r4d_q8.h), the same codes quant_act_i8g produces.
template <bool I8 = false>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                            uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    // A ragged last group is written zero-padded, as in r4d_quant_act_fp8; the caller owns `n`
    // rounded up to 4 bytes of `q`.
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

// One scale group of SUB 128-column blocks (SUB 2: IQ8R's 256-wide group, int8 only): `v[h]` are
// the lane's four values of block h, already rotated where the form rotates (the rotation stays 128
// wide). One amax over the whole group, one scale, then each block's codes at its own `c0[h]`.
template <bool I8, uint32_t SUB>
__device__ __forceinline__ void quant_groups(const float (&v)[SUB][4], float* __restrict__ s,
                                             uint8_t* __restrict__ q, size_t s_at,
                                             const uint32_t (&c0)[SUB], uint32_t n, uint32_t lane) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if constexpr (SUB == 1) {
        quant_group<I8>(v[0], s, q, s_at, c0[0], n, lane);
    } else {
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3]))));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0) s[s_at] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t pk = q8_pack4<I8>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            if (c0[h] < n) *(uint32_t*)(q + c0[h]) = pk;
        }
    }
}

// Pass two of every norm kernel here: each wave takes a 128-column group and each lane four
// consecutive columns, so the group's amax is a wave reduction and the store a single dword. `nr`
// is the row the norm is taken of, already in memory (see the bit-identity note above). Shared so
// the fused all-reduce cannot drift from the standalone norm.
//
// HI8 is had_quant_act_i8g's form (the `_had_quant_i8g` ops): the width-128 Hadamard between the
// bf16-rounded norm output and the absmax, then int8 codes, as gated_quant_fp8_kernel's ROT and I8
// together. r4d_quant_act_fp8's kernel has the same mapping, rotation and rounding, so the codes
// are the norm + had_quant_act_i8g pair's bytes. `y` still receives the unrotated norm output.
// The launchers require n % 128 == 0, so no rotated group contains padding.
// SUB 2 (with HI8) is IQ8R's group: a wave takes both 128-column blocks of a 256-wide group and
// `nkb` counts groups.
//
// QZ false is the norm alone (ar_rmsnorm, for a block whose linears read bf16): the same `y`
// stores, no codes, and `qr` and `s` unused.
template <bool WF32, uint32_t THR, bool HI8 = false, uint32_t SUB = 1, bool QZ = true>
__device__ __forceinline__ void norm_quant_row(
    const uint16_t* __restrict__ nr, const void* __restrict__ w, uint16_t* __restrict__ yr,
    uint8_t* __restrict__ qr, float* __restrict__ s, size_t s_row, uint32_t n, uint32_t nkb,
    float rs, float wadd) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const uint32_t l4 = lane * 4u;
    const bool nr_al8 = (((uintptr_t)nr & 7u) == 0u);
    const bool yr_al8 = yr && (((uintptr_t)yr & 7u) == 0u);
    for (uint32_t kb = wave; kb < nkb; kb += THR / kWave) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            const uint32_t c_base = (kb * SUB + b) * kGroup;
            c0[b] = c_base + l4;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns: every launcher requires n % 4 == 0, so a lane's
            // columns are all in or all out. Per-column guards would serialise the loads.
            if (c0[b] < n) {
                float g[4];
                if constexpr (WF32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l4);
                    g[0] = gv[0]; g[1] = gv[1]; g[2] = gv[2]; g[3] = gv[3];
                } else {
                    const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                    g[0] = bf16w_lo(gv[0]); g[1] = bf16w_hi(gv[0]);
                    g[2] = bf16w_lo(gv[1]); g[3] = bf16w_hi(gv[1]);
                }
                float xf[4];
                if (nr_al8) {
                    const uint2 xv = *reinterpret_cast<const uint2*>((nr + c_base) + l4);
                    xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                    xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) xf[j] = bf2f(nr[c0[b] + j]);
                }
                uint32_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // The bf16 round trip is deliberate: the unfused quantiser reads these bytes.
                    const uint32_t hi = bf16_hi_rne(xf[j] * rs * (g[j] + wadd));
                    ho[j] = hi;
                    v[b][j] = __uint_as_float(hi & 0xFFFF0000u);
                }
                if (yr) {
                    if (yr_al8) {
                        *reinterpret_cast<uint2*>((yr + c_base) + l4) =
                            make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[b] + j] = (uint16_t)(ho[j] >> 16);
                    }
                }
            }
            if constexpr (HI8) r4d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        if constexpr (QZ) quant_groups<HI8, SUB>(v, s, qr, s_row + kb, c0, n, lane);
    }
}

// Pre-load the norm gain (plus wadd in f32) into registers for the single scale group owned by
// each wave when nkb <= THR / kWave. Reused across every row a block owns.
template <bool WF32, uint32_t SUB>
__device__ __forceinline__ void preload_norm_gain(
    const void* __restrict__ w, uint32_t n, uint32_t nkb, float wadd,
    uint32_t wave, uint32_t lane, float (&g_pre)[SUB][4]) {
    if (wave >= nkb) return;
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t l4 = lane * 4u;
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        const uint32_t c_base = (wave * SUB + sb) * kGroup;
        if (c_base + l4 < n) {
            if constexpr (WF32) {
                const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l4);
                g_pre[sb][0] = gv[0] + wadd; g_pre[sb][1] = gv[1] + wadd;
                g_pre[sb][2] = gv[2] + wadd; g_pre[sb][3] = gv[3] + wadd;
            } else {
                const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                g_pre[sb][0] = bf16w_lo(gv[0]) + wadd; g_pre[sb][1] = bf16w_hi(gv[0]) + wadd;
                g_pre[sb][2] = bf16w_lo(gv[1]) + wadd; g_pre[sb][3] = bf16w_hi(gv[1]) + wadd;
            }
        } else {
            g_pre[sb][0] = g_pre[sb][1] = g_pre[sb][2] = g_pre[sb][3] = 0.0f;
        }
    }
}

// Pass two for one pre-loaded scale group `kb`, bit-identical to
// norm_quant_row<WF32, THR, true, SUB, true>. Uses 8-byte vector loads/stores when aligned and
// whole 32-bit register bf16 packing.
template <uint32_t SUB, bool NR_ALIGNED8 = false>
__device__ __forceinline__ void norm_quant_group_prew(
    const uint16_t* __restrict__ nr, const float (&g_pre)[SUB][4],
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ s,
    size_t s_row, uint32_t n, uint32_t kb, uint32_t lane, float rs) {
    float v[SUB][4];
    uint32_t c0[SUB];
    const uint32_t l4 = lane * 4u;
    const bool nr_al8 = NR_ALIGNED8 || (((uintptr_t)nr & 7u) == 0u);
    const bool yr_al8 = yr && (((uintptr_t)yr & 7u) == 0u);
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        const uint32_t c_base = (kb * SUB + sb) * kGroup;
        c0[sb] = c_base + l4;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[sb][j] = 0.0f;
        if (c0[sb] < n) {
            float xf[4];
            if (nr_al8) {
                const uint2 xv = *reinterpret_cast<const uint2*>((nr + c_base) + l4);
                xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) xf[j] = bf2f(nr[c0[sb] + j]);
            }
            uint32_t ho[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t hi = bf16_hi_rne(xf[j] * rs * g_pre[sb][j]);
                ho[j] = hi;
                v[sb][j] = __uint_as_float(hi & 0xFFFF0000u);
            }
            if (yr) {
                if (yr_al8) {
                    *reinterpret_cast<uint2*>((yr + c_base) + l4) =
                        make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) yr[c0[sb] + j] = (uint16_t)(ho[j] >> 16);
                }
            }
        }
        r4d_fwht_wave<(int)kGroup>(v[sb], (int)lane);
    }
    quant_groups<true, SUB>(v, s, qr, s_row + kb, c0, n, lane);
}

// Unified HI8 pass two supporting both pre-loaded gains (`use_prew`, one group per wave) and
// runtime-loaded F32/BF16 gains (`!use_prew`, multi-group loop) in a single inlined FWHT128 +
// quantisation body, bit-identical to norm_quant_row<WF32, THR, true, SUB, true>.
template <uint32_t THR, uint32_t SUB, bool NR_ALIGNED8 = false>
__device__ __forceinline__ void norm_quant_row_hi8(
    const uint16_t* __restrict__ nr, const float (&g_pre)[SUB][4], bool use_prew,
    const void* __restrict__ w, bool w_f32, float wadd,
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ s,
    size_t s_row, uint32_t n, uint32_t nkb, uint32_t wave, uint32_t lane, float rs) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t l4 = lane * 4u;
    const bool nr_al8 = NR_ALIGNED8 || (((uintptr_t)nr & 7u) == 0u);
    const bool yr_al8 = yr && (((uintptr_t)yr & 7u) == 0u);
    for (uint32_t kb = wave; kb < nkb; kb += THR / kWave) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t sb = 0; sb < SUB; ++sb) {
            const uint32_t c_base = (kb * SUB + sb) * kGroup;
            c0[sb] = c_base + l4;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[sb][j] = 0.0f;
            if (c0[sb] < n) {
                float g[4];
                if (use_prew) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) g[j] = g_pre[sb][j];
                } else if (w_f32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l4);
                    g[0] = gv[0] + wadd; g[1] = gv[1] + wadd;
                    g[2] = gv[2] + wadd; g[3] = gv[3] + wadd;
                } else {
                    const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                    g[0] = bf16w_lo(gv[0]) + wadd; g[1] = bf16w_hi(gv[0]) + wadd;
                    g[2] = bf16w_lo(gv[1]) + wadd; g[3] = bf16w_hi(gv[1]) + wadd;
                }
                float xf[4];
                if (nr_al8) {
                    const uint2 xv = *reinterpret_cast<const uint2*>((nr + c_base) + l4);
                    xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                    xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) xf[j] = bf2f(nr[c0[sb] + j]);
                }
                uint32_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t hi = bf16_hi_rne(xf[j] * rs * g[j]);
                    ho[j] = hi;
                    v[sb][j] = __uint_as_float(hi & 0xFFFF0000u);
                }
                if (yr) {
                    if (yr_al8) {
                        *reinterpret_cast<uint2*>((yr + c_base) + l4) =
                            make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[sb] + j] = (uint16_t)(ho[j] >> 16);
                    }
                }
            }
            r4d_fwht_wave<(int)kGroup>(v[sb], (int)lane);
        }
        quant_groups<true, SUB>(v, s, qr, s_row + kb, c0, n, lane);
        if (use_prew) break;
    }
}

// 8-column-per-lane norm-gain preloaders and direct-in-register epilogue for n % 256 == 0.
// Each wave `lw` owns 256 contiguous columns (two 128-col FWHT blocks): lanes 0..15 hold block
// 2*lw and lanes 16..31 hold block 2*lw + 1. Matches r4d_arc2's 32-word wave layout directly,
// runs 16-lane DPP FWHT (r4d_fwht_part<8, 16>), and writes 8B q / 16B y stores directly from
// registers. Bit-identical to norm_quant_row<WF32, THR, true, SUB, QZ>.
__device__ __forceinline__ void fq_preload_gains8(
    const void* __restrict__ w, bool w_f32, float wadd,
    uint32_t lw, uint32_t lane, float g_pre[8]) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u4a2 __attribute__((ext_vector_type(4), aligned(2)));
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    if (w_f32) {
        const f4a4 g0 = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l8);
        const f4a4 g1 = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l8 + 4u);
        g_pre[0] = g0[0] + wadd; g_pre[1] = g0[1] + wadd;
        g_pre[2] = g0[2] + wadd; g_pre[3] = g0[3] + wadd;
        g_pre[4] = g1[0] + wadd; g_pre[5] = g1[1] + wadd;
        g_pre[6] = g1[2] + wadd; g_pre[7] = g1[3] + wadd;
    } else {
        const u4a2 gv = *reinterpret_cast<const u4a2*>(((const uint16_t*)w + c_base) + l8);
        g_pre[0] = bf16w_lo(gv[0]) + wadd; g_pre[1] = bf16w_hi(gv[0]) + wadd;
        g_pre[2] = bf16w_lo(gv[1]) + wadd; g_pre[3] = bf16w_hi(gv[1]) + wadd;
        g_pre[4] = bf16w_lo(gv[2]) + wadd; g_pre[5] = bf16w_hi(gv[2]) + wadd;
        g_pre[6] = bf16w_lo(gv[3]) + wadd; g_pre[7] = bf16w_hi(gv[3]) + wadd;
    }
}

__device__ __forceinline__ void fq_preload_gains8_raw(
    const void* __restrict__ w, bool w_f32, uint32_t lw, uint32_t lane, r4d_u32x4 g_raw[2]) {
    typedef uint32_t u4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u4a2 __attribute__((ext_vector_type(4), aligned(2)));
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    if (w_f32) {
        const u4a4 g0 = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l8);
        const u4a4 g1 = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l8 + 4u);
        g_raw[0] = r4d_u32x4{ g0[0], g0[1], g0[2], g0[3] };
        g_raw[1] = r4d_u32x4{ g1[0], g1[1], g1[2], g1[3] };
    } else {
        const u4a2 gv = *reinterpret_cast<const u4a2*>(((const uint16_t*)w + c_base) + l8);
        g_raw[0] = r4d_u32x4{ gv[0], gv[1], gv[2], gv[3] };
        g_raw[1] = r4d_u32x4{ 0u, 0u, 0u, 0u };
    }
}

template <uint32_t SUB, bool RAW_G, bool QZ = true>
__device__ __forceinline__ void fq_emit8(
    uint32_t lw, const r4d_u32x4& hx,
    const float* g_pre, const r4d_u32x4* g_raw, bool w_f32, float wadd,
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ sr,
    float rs, uint32_t lane) {
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    float gw[8];
    if constexpr (RAW_G) {
        if (w_f32) {
            gw[0] = __uint_as_float(g_raw[0][0]) + wadd;
            gw[1] = __uint_as_float(g_raw[0][1]) + wadd;
            gw[2] = __uint_as_float(g_raw[0][2]) + wadd;
            gw[3] = __uint_as_float(g_raw[0][3]) + wadd;
            gw[4] = __uint_as_float(g_raw[1][0]) + wadd;
            gw[5] = __uint_as_float(g_raw[1][1]) + wadd;
            gw[6] = __uint_as_float(g_raw[1][2]) + wadd;
            gw[7] = __uint_as_float(g_raw[1][3]) + wadd;
        } else {
            gw[0] = bf16w_lo(g_raw[0][0]) + wadd;
            gw[1] = bf16w_hi(g_raw[0][0]) + wadd;
            gw[2] = bf16w_lo(g_raw[0][1]) + wadd;
            gw[3] = bf16w_hi(g_raw[0][1]) + wadd;
            gw[4] = bf16w_lo(g_raw[0][2]) + wadd;
            gw[5] = bf16w_hi(g_raw[0][2]) + wadd;
            gw[6] = bf16w_lo(g_raw[0][3]) + wadd;
            gw[7] = bf16w_hi(g_raw[0][3]) + wadd;
        }
    } else {
        (void)g_raw; (void)w_f32; (void)wadd;
#pragma unroll
        for (int j = 0; j < 8; ++j) gw[j] = g_pre[j];
    }
    const float xh[8] = {
        bf16w_lo(hx[0]), bf16w_hi(hx[0]),
        bf16w_lo(hx[1]), bf16w_hi(hx[1]),
        bf16w_lo(hx[2]), bf16w_hi(hx[2]),
        bf16w_lo(hx[3]), bf16w_hi(hx[3])
    };
    float v[8];
    uint32_t ho[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t hi = bf16_hi_rne(xh[j] * rs * gw[j]);
        ho[j] = hi;
        v[j] = __uint_as_float(hi & 0xFFFF0000u);
    }
    if (yr) {
        uint16_t* const yb = yr + c_base;
        if ((((uintptr_t)yb) & 15u) == 0u) {
            *reinterpret_cast<r4d_u32x4*>(yb + l8) = r4d_u32x4{
                bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]),
                bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7])
            };
        } else if ((((uintptr_t)yb) & 7u) == 0u) {
            uint16_t* const yp = yb + l8;
            *reinterpret_cast<uint2*>(yp) =
                make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
            *reinterpret_cast<uint2*>(yp + 4u) =
                make_uint2(bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7]));
        } else {
            uint16_t* const yp = yb + l8;
#pragma unroll
            for (int j = 0; j < 8; ++j) yp[j] = (uint16_t)(ho[j] >> 16);
        }
    }
    if constexpr (QZ) {
        r4d_fwht_part<8, 16>(v, (int)lane);
        const float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        const float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
        float m = fmaxf(m0, m1);
        if constexpr (SUB == 1u) m = r4d_xor_max<16>(m);
        else                     m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if constexpr (SUB == 1u) {
            if ((lane & 15u) == 0u) sr[lw * 2u + (lane >> 4)] = sc;
        } else {
            if (lane == 0u) sr[lw] = sc;
        }
        const float isc = 1.0f / sc;
        const uint32_t q0 = q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        const uint32_t q1 = q8_pack4<true>(v[4], v[5], v[6], v[7], isc);
        uint8_t* const qb = qr + c_base;
        if ((((uintptr_t)qb) & 7u) == 0u) {
            *reinterpret_cast<uint2*>(qb + l8) = make_uint2(q0, q1);
        } else {
            *reinterpret_cast<uint32_t*>(qb + l8)      = q0;
            *reinterpret_cast<uint32_t*>(qb + l8 + 4u) = q1;
        }
    } else {
        (void)qr; (void)sr; (void)v;
    }
}

__device__ __forceinline__ void arq_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void fq_archk_publish_nw(
    unsigned int hck, unsigned int* peer_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain, bool late,
    unsigned int* s_ck, uint32_t nw) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_ck[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
        for (uint32_t w = 0u; w < nw; ++w) t += s_ck[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
}

template <uint32_t THR>
__device__ __forceinline__ void fq_archk_publish(
    unsigned int hck, unsigned int* peer_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain, bool late,
    unsigned int* s_ck) {
    constexpr uint32_t kNW = THR / kWave;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_ck[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
#pragma unroll
        for (uint32_t w = 0; w < kNW; ++w) t += s_ck[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
}

// Push-check verification loop using DPP wave reduction and LDS-only barriers on the common first
// pass, falling back to a full vector-cache acquire fence and retry when peer writes are in flight.
template <typename F>
__device__ __forceinline__ void fq_archk_wait_nw(
    unsigned int* my_flags, unsigned int nbw, unsigned int slot,
    unsigned int b, unsigned int seq, unsigned int* s_ck, unsigned int& s_ok,
    uint32_t nw, const F& rehash) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = fq_wave_sum_u32(h);
        if (lane == 0u) s_ck[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
            for (uint32_t w = 0u; w < nw; ++w) t += s_ck[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_ok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

template <uint32_t THR, typename F>
__device__ __forceinline__ void fq_archk_wait(
    unsigned int* my_flags, unsigned int nbw, unsigned int slot,
    unsigned int b, unsigned int seq, unsigned int* s_ck, unsigned int& s_ok,
    const F& rehash) {
    constexpr uint32_t kNW = THR / kWave;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = fq_wave_sum_u32(h);
        if (lane == 0u) s_ck[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
#pragma unroll
            for (uint32_t w = 0; w < kNW; ++w) t += s_ck[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_ok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

template <uint32_t MAX_NW, typename P, typename PRE, typename F>
__device__ __forceinline__ void fq_word_handshake_prefetch_nw(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain,
    uint32_t nw, const P& push, const PRE& prefetch, const F& rehash) {
    __shared__ unsigned int s_wput[MAX_NW];
    __shared__ unsigned int s_wchk[MAX_NW];
    __shared__ unsigned int s_wok;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool late = (drain == 4);
    if (late) {
        if (tid == 0u) arq_store_rel(&peer_flags[b], seq);
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    push(hck);
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_wput[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
        for (uint32_t w = 0u; w < nw; ++w) t += s_wput[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
    prefetch();
    if (tid == 0u) {
        unsigned long long z = 0;
        while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), seq)) {
            if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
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
        h = fq_wave_sum_u32(h);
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

template <uint32_t THR, typename P, typename PRE, typename F>
__device__ __forceinline__ void fq_word_handshake_prefetch(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain,
    const P& push, const PRE& prefetch, const F& rehash) {
    constexpr uint32_t kNW = THR / kWave;
    __shared__ unsigned int s_wput[kNW];
    __shared__ unsigned int s_wchk[kNW];
    __shared__ unsigned int s_wok;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool late = (drain == 4);
    if (late) {
        if (tid == 0u) arq_store_rel(&peer_flags[b], seq);
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    push(hck);
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_wput[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
#pragma unroll
        for (uint32_t w = 0; w < kNW; ++w) t += s_wput[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
    prefetch();
    if (tid == 0u) {
        unsigned long long z = 0;
        while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), seq)) {
            if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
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
        h = fq_wave_sum_u32(h);
        if (lane == 0u) s_wchk[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
#pragma unroll
            for (uint32_t w = 0; w < kNW; ++w) t += s_wchk[w];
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

// Pure raw load of one scale group's norm gains into registers (no dependent ALU so wave 0
// enters the my_flags poll without waiting on HBM latency).
template <uint32_t SUB>
__device__ __forceinline__ void preload_norm_gain_raw(
    const void* __restrict__ w, bool w_f32, uint32_t n, uint32_t nkb,
    uint32_t lw, uint32_t lane, uint4 (&g_raw)[SUB]) {
    if (lw >= nkb) return;
    typedef uint32_t u4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t l4 = lane * 4u;
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        const uint32_t c_base = (lw * SUB + sb) * kGroup;
        if (c_base + l4 < n) {
            if (w_f32) {
                const u4a4 gv = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l4);
                g_raw[sb] = make_uint4(gv[0], gv[1], gv[2], gv[3]);
            } else {
                const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                g_raw[sb] = make_uint4(gv[0], gv[1], 0u, 0u);
            }
        } else {
            g_raw[sb] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <uint32_t SUB, bool NR_ALIGNED8 = true>
__device__ __forceinline__ void norm_quant_group_prew_raw(
    const uint16_t* __restrict__ nr, const uint4 (&g_raw)[SUB], bool w_f32, float wadd,
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ s,
    size_t s_row, uint32_t n, uint32_t kb, uint32_t lane, float rs) {
    float g_pre[SUB][4];
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        if (w_f32) {
            g_pre[sb][0] = __uint_as_float(g_raw[sb].x) + wadd;
            g_pre[sb][1] = __uint_as_float(g_raw[sb].y) + wadd;
            g_pre[sb][2] = __uint_as_float(g_raw[sb].z) + wadd;
            g_pre[sb][3] = __uint_as_float(g_raw[sb].w) + wadd;
        } else {
            g_pre[sb][0] = bf16w_lo(g_raw[sb].x) + wadd;
            g_pre[sb][1] = bf16w_hi(g_raw[sb].x) + wadd;
            g_pre[sb][2] = bf16w_lo(g_raw[sb].y) + wadd;
            g_pre[sb][3] = bf16w_hi(g_raw[sb].y) + wadd;
        }
    }
    norm_quant_group_prew<SUB, NR_ALIGNED8>(nr, g_pre, yr, qr, s, s_row, n, kb, lane, rs);
}

// Shared RMSNorm + FWHT128 + int8 quantisation epilogue over LDS-staged rows `s_row[0..nrow)` for
// the register-preloaded decode kernels (THR = 128 or 256). Preserves kR4dSumLanes' exact 8-wave
// sum-of-squares partition at both widths and processes 2 rows concurrently when THR == 256,
// nkb <= 4, and nrow > 1.
template <uint32_t THR, uint32_t SUB>
__device__ __forceinline__ void fq_reg_norm_quant_rows(
    const uint16_t* s_row, float s_red[2][2][8], const uint4 (&g_raw)[SUB],
    bool w_f32, float wadd, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, int r0, int nrow, uint32_t n, uint32_t nkb, float eps,
    uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    if constexpr (THR == 128u) {
        for (int ro = 0; ro < nrow; ++ro) {
            const int row = r0 + ro;
            const uint16_t* const nr = s_row + (size_t)ro * n;
            float ss0 = 0.0f, ss1 = 0.0f;
            for (uint32_t i = tid; i < n; i += kR4dSumLanes) {
                const float vf = bf2f(nr[i]);
                ss0 += vf * vf;
            }
            for (uint32_t i = tid + 128u; i < n; i += kR4dSumLanes) {
                const float vf = bf2f(nr[i]);
                ss1 += vf * vf;
            }
            ss0 = r4d_wave_sum(ss0);
            ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) {
                s_red[ro & 1][0][wave]      = ss0;
                s_red[ro & 1][0][wave + 4u] = ss1;
            }
            r4d_lds_barrier();
            if (wave < nkb) {
                const float4 v0 = *reinterpret_cast<const float4*>(&s_red[ro & 1][0][0]);
                const float4 v1 = *reinterpret_cast<const float4*>(&s_red[ro & 1][0][4]);
                float tot = 0.0f;
                tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
                tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
                const float rs = rsqrtf(tot / (float)n + eps);
                norm_quant_group_prew_raw<SUB, true>(
                    nr, g_raw, w_f32, wadd, y ? y + (size_t)row * y_ld : nullptr,
                    q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, wave, lane, rs);
            }
        }
    } else {
        const bool par2 = (nkb <= 4u && nrow > 1);
        if (par2) {
            const uint32_t rb_id = wave >> 2;
            const uint32_t lw = wave & 3u;
            const uint32_t ltid = lw * kWave + lane;
            for (int ro0 = 0, bi = 0; ro0 < nrow; ro0 += 2, ++bi) {
                const int ro = ro0 + (int)rb_id;
                const bool live = (ro < nrow);
                const int row = r0 + ro;
                const uint16_t* const nr = live ? (s_row + (size_t)ro * n) : nullptr;
                float ss0 = 0.0f, ss1 = 0.0f;
                if (live) {
                    for (uint32_t i = ltid; i < n; i += kR4dSumLanes) {
                        const float vf = bf2f(nr[i]);
                        ss0 += vf * vf;
                    }
                    for (uint32_t i = ltid + 128u; i < n; i += kR4dSumLanes) {
                        const float vf = bf2f(nr[i]);
                        ss1 += vf * vf;
                    }
                }
                ss0 = r4d_wave_sum(ss0);
                ss1 = r4d_wave_sum(ss1);
                if (lane == 0u) {
                    s_red[bi & 1][rb_id][lw]      = ss0;
                    s_red[bi & 1][rb_id][lw + 4u] = ss1;
                }
                r4d_lds_barrier();
                if (live && lw < nkb) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&s_red[bi & 1][rb_id][0]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&s_red[bi & 1][rb_id][4]);
                    float tot = 0.0f;
                    tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
                    tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
                    const float rs = rsqrtf(tot / (float)n + eps);
                    norm_quant_group_prew_raw<SUB, true>(
                        nr, g_raw, w_f32, wadd, y ? y + (size_t)row * y_ld : nullptr,
                        q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, lw, lane, rs);
                }
            }
        } else {
            for (int ro = 0; ro < nrow; ++ro) {
                const int row = r0 + ro;
                const uint16_t* const nr = s_row + (size_t)ro * n;
                const float ss = lanes_sumsq(nr, n);
                const float rs = rsqrtf(block_sum_lds<8u>(ss, s_red[ro & 1][0]) / (float)n + eps);
                if (wave < nkb) {
                    norm_quant_group_prew_raw<SUB, true>(
                        nr, g_raw, w_f32, wadd, y ? y + (size_t)row * y_ld : nullptr,
                        q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, wave, lane, rs);
                }
            }
        }
    }
}

constexpr int kArGatherLds = 512;

// Single packed kernel-argument block placed at kernarg offset 0 for all three 2-rank fused MoE
// gather + all-reduce + RMSNorm + quantisation kernels (reg, coded_staged, plain). Accessing each
// sub-phase through fq_gather_karg() reloads only that phase's pointers and strides from scalar L1
// instead of holding all 34 parameters live in SGPRs across barriers and loops.
struct FqGatherArKargs {
    const uint16_t* ye;
    const void*     ew;
    const int*      sorted_or_inv;
    const void*     w;
    uint8_t*        q;
    float*          s;
    uint16_t*       y;
    uint16_t*       x_out;
    int4*           peer_base;
    const int4*     my_base;
    unsigned int*   peer_flags;
    unsigned int*   my_flags;
    unsigned int*   seq_ctrs;
    int4*           ring_buf;
    long long*      gate;
    unsigned int*   gate_ctr;
    long            ring_slot_words;
    long            stage;
    int             M;
    uint32_t        n;
    int             top_k;
    uint32_t        nkb;
    float           eps;
    float           wadd;
    int             w_f32;
    int             inv_given;
    uint32_t        ye_ld;
    uint32_t        ew_ld;
    uint32_t        y_ld;
    uint32_t        x_ld;
    uint32_t        q_ld;
    uint32_t        s_ld;
    int             slot_stride16;
    int             drain;
    int             acq;
    unsigned int    nbw;
    int             lds_rows;
};
static_assert(sizeof(FqGatherArKargs) <= RAD_CHAIN_KARG_OFF,
              "FqGatherArKargs overlaps chain record");

typedef const __attribute__((address_space(4))) FqGatherArKargs FqGatherArKargsKarg;
using FqGatherKarg = FqGatherArKargsKarg*;
__device__ __forceinline__ FqGatherKarg fq_gather_karg() {
    FqGatherKarg p = (FqGatherKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

template <bool EW_F32>
__device__ __forceinline__ float fq_gather_ew(const void* __restrict__ ew, size_t idx) {
    if constexpr (EW_F32) return reinterpret_cast<const float*>(ew)[idx];
    else return bf2f(reinterpret_cast<const uint16_t*>(ew)[idx]);
}

template <bool EW_F32>
__device__ __forceinline__ float fq_gather_mac(float wj, float x, float acc) {
    if constexpr (EW_F32) return fmaf(wj, x, acc);
    else return acc + wj * x;
}

// Per-lane MoE gather fallback when `row` is not wave-uniform (non-32-aligned wpr with >1 row per
// block). Batches 4 slots at a time for every TOPK to keep peak VGPRs bounded while accumulating
// in exact ascending slot order.
template <bool EW_F32, int TOPK, bool USE_LDS>
__device__ __forceinline__ int4 fq_gather_word8(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int* __restrict__ inv, const int* s_i, const float* s_w,
    int row, int r_loc, int top_k, uint32_t ye_ld, uint32_t ew_ld, int col_w) {
    const int K = TOPK ? TOPK : top_k;
    const uint32_t c = (uint32_t)col_w * 8u;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    constexpr int kU = 4;
#pragma nounroll
    for (int j0 = 0; j0 < K; j0 += kU) {
        int ii[kU];
        float wj[kU];
        r4d_u32x4 yv[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const int j = j0 + u;
            ii[u] = j < K ? (USE_LDS ? s_i[r_loc * K + j] : inv[(size_t)row * K + j]) : -1;
            wj[u] = j < K ? (USE_LDS ? s_w[r_loc * K + j]
                                     : fq_gather_ew<EW_F32>(ew, (size_t)row * ew_ld + j))
                          : 0.0f;
            yv[u] = r4d_u32x4{ 0u, 0u, 0u, 0u };
            if (ii[u] >= 0)
                yv[u] = *reinterpret_cast<const r4d_u32x4*>(ye + (size_t)ii[u] * ye_ld + c);
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            if (ii[u] < 0) continue;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[2 * q]     = fq_gather_mac<EW_F32>(wj[u], bf16w_lo(yv[u][q]), acc[2 * q]);
                acc[2 * q + 1] = fq_gather_mac<EW_F32>(wj[u], bf16w_hi(yv[u][q]), acc[2 * q + 1]);
            }
        }
    }
    return make_int4(
        (int)bf16x2_rne(acc[0], acc[1]),
        (int)bf16x2_rne(acc[2], acc[3]),
        (int)bf16x2_rne(acc[4], acc[5]),
        (int)bf16x2_rne(acc[6], acc[7]));
}

// Wave-uniform MoE gather (used whenever all active lanes in the wave share `row` and contiguous
// `c_base + lane * 8`, which holds unconditionally in coded_staged and for all wpr % 32 == 0 or
// 1-row blocks). Reads slot indices and routing weights in SGPRs (via constant-space scalar loads
// when !USE_LDS, or readfirstlane from LDS when USE_LDS), skips off-rank slots (`idx < 0`) via a
// scalar branch, and compacts active slots into BATCH-wide parallel `global_load_b128` bursts
// using scalar base addresses + 32-bit lane offsets while preserving exact ascending slot
// accumulation order.
template <bool EW_F32, int TOPK, int BATCH, bool USE_LDS>
__device__ __forceinline__ int4 fq_gather_word8_uniform(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int* __restrict__ inv, const int* s_i, const float* s_w,
    int row, int r_loc, int top_k, uint32_t ye_ld, uint32_t ew_ld,
    uint32_t c_base, uint32_t lane) {
    static_assert(BATCH == 4 || BATCH == 6, "BATCH must be 4 or 6");
    typedef const __attribute__((address_space(4))) int fq_ci32;
    typedef const __attribute__((address_space(4))) float fq_cf32;
    row = __builtin_amdgcn_readfirstlane(row);
    r_loc = __builtin_amdgcn_readfirstlane(r_loc);
    c_base = (uint32_t)__builtin_amdgcn_readfirstlane((int)c_base);

    const int K = TOPK ? TOPK : top_k;
    const uint32_t l8 = lane * 8u;
    const uint16_t* const ye_c = ye + c_base;
    fq_ci32* const inv_r = USE_LDS ? nullptr : (fq_ci32*)(inv + (size_t)row * K);
    fq_cf32* const ewf_r =
        (!USE_LDS && EW_F32)
            ? (fq_cf32*)(reinterpret_cast<const float*>(ew) + (size_t)row * ew_ld)
            : nullptr;
    const uint16_t* const ewh_r =
        (!USE_LDS && !EW_F32)
            ? (reinterpret_cast<const uint16_t*>(ew) + (size_t)row * ew_ld)
            : nullptr;
    const int base_lds = USE_LDS ? (r_loc * K) : 0;
    (void)inv_r; (void)ewf_r; (void)ewh_r; (void)base_lds;

    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;

    auto mac = [&](float wv, const r4d_u32x4& yv) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc[2 * q]     = fq_gather_mac<EW_F32>(wv, bf16w_lo(yv[q]), acc[2 * q]);
            acc[2 * q + 1] = fq_gather_mac<EW_F32>(wv, bf16w_hi(yv[q]), acc[2 * q + 1]);
        }
    };

    int j = 0;
#pragma nounroll
    while (j < K) {
        int cnt = 0;
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0, i5 = 0;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;
#pragma nounroll
        while (j < K && cnt < BATCH) {
            int idx;
            if constexpr (USE_LDS) idx = __builtin_amdgcn_readfirstlane(s_i[base_lds + j]);
            else                   idx = inv_r[j];
            if (idx >= 0) {
                float wv;
                if constexpr (USE_LDS) {
                    wv = __uint_as_float((uint32_t)__builtin_amdgcn_readfirstlane(
                        (int)__float_as_uint(s_w[base_lds + j])));
                } else if constexpr (EW_F32) {
                    wv = ewf_r[j];
                } else {
                    wv = __uint_as_float((uint32_t)__builtin_amdgcn_readfirstlane(
                        (int)__float_as_uint(bf2f(ewh_r[j]))));
                }
                if (cnt == 0)      { i0 = idx; w0 = wv; }
                else if (cnt == 1) { i1 = idx; w1 = wv; }
                else if (cnt == 2) { i2 = idx; w2 = wv; }
                else if (cnt == 3) { i3 = idx; w3 = wv; }
                else if constexpr (BATCH == 6) {
                    if (cnt == 4)  { i4 = idx; w4 = wv; }
                    else           { i5 = idx; w5 = wv; }
                }
                ++cnt;
            }
            ++j;
        }
        if (cnt > 0) {
            r4d_u32x4 y0 = { 0u, 0u, 0u, 0u }, y1 = { 0u, 0u, 0u, 0u };
            r4d_u32x4 y2 = { 0u, 0u, 0u, 0u }, y3 = { 0u, 0u, 0u, 0u };
            r4d_u32x4 y4 = { 0u, 0u, 0u, 0u }, y5 = { 0u, 0u, 0u, 0u };
            (void)y4; (void)y5;
            y0 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i0 * ye_ld) + l8);
            if (cnt > 1) y1 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i1 * ye_ld) + l8);
            if (cnt > 2) y2 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i2 * ye_ld) + l8);
            if (cnt > 3) y3 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i3 * ye_ld) + l8);
            if constexpr (BATCH == 6) {
                if (cnt > 4)
                    y4 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i4 * ye_ld) + l8);
                if (cnt > 5)
                    y5 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i5 * ye_ld) + l8);
            }
            mac(w0, y0);
            if (cnt > 1) mac(w1, y1);
            if (cnt > 2) mac(w2, y2);
            if (cnt > 3) mac(w3, y3);
            if constexpr (BATCH == 6) {
                if (cnt > 4) mac(w4, y4);
                if (cnt > 5) mac(w5, y5);
            }
        }
        (void)i4; (void)i5; (void)w4; (void)w5;
    }

    return make_int4(
        (int)bf16x2_rne(acc[0], acc[1]),
        (int)bf16x2_rne(acc[2], acc[3]),
        (int)bf16x2_rne(acc[4], acc[5]),
        (int)bf16x2_rne(acc[6], acc[7]));
}

// Specialized unrolled 10-slot wave-uniform MoE gather (TOPK == 10, !USE_LDS). Preloads all 10
// routing indices and weights into SGPRs in a burst (using scalar dword loads for 4-byte-aligned
// BF16 weights to avoid vector loads and readfirstlane), skips off-rank slots via scalar branches,
// and issues parallel global_load_b128 bursts (all 10 at once when BURST == 10 for decode latency,
// or two 5-slot bursts when BURST == 5 for prefill VGPR headroom) in exact ascending slot order.
template <bool EW_F32, int BURST>
__device__ __forceinline__ r4d_u32x4 fq_gather_word8_k10(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int* __restrict__ inv, int row, uint32_t ye_ld, uint32_t ew_ld,
    uint32_t c_base, uint32_t lane) {
    static_assert(BURST == 5 || BURST == 10, "BURST must be 5 or 10");
    typedef const __attribute__((address_space(4))) int fq_ci32;
    typedef const __attribute__((address_space(4))) float fq_cf32;
    typedef const __attribute__((address_space(4))) uint32_t fq_cu32;
    row = __builtin_amdgcn_readfirstlane(row);
    c_base = (uint32_t)__builtin_amdgcn_readfirstlane((int)c_base);

    const uint32_t l8 = lane * 8u;
    const uint16_t* const ye_c = ye + c_base;
    fq_ci32* const inv_r = (fq_ci32*)(inv + (size_t)row * 10u);

    int ii[10];
#pragma unroll
    for (int j = 0; j < 10; ++j) ii[j] = inv_r[j];

    float ww[10];
    if constexpr (EW_F32) {
        fq_cf32* const ewf_r =
            (fq_cf32*)(reinterpret_cast<const float*>(ew) + (size_t)row * ew_ld);
#pragma unroll
        for (int j = 0; j < 10; ++j) ww[j] = ewf_r[j];
    } else {
        const uint16_t* const ewh_r =
            reinterpret_cast<const uint16_t*>(ew) + (size_t)row * ew_ld;
        if ((((uintptr_t)ewh_r) & 3u) == 0u) {
            fq_cu32* const ewp = (fq_cu32*)ewh_r;
#pragma unroll
            for (int q = 0; q < 5; ++q) {
                const uint32_t pk = ewp[q];
                ww[2 * q]     = bf16w_lo(pk);
                ww[2 * q + 1] = bf16w_hi(pk);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 10; ++j)
                ww[j] = __uint_as_float((uint32_t)__builtin_amdgcn_readfirstlane(
                    (int)__float_as_uint(bf2f(ewh_r[j]))));
        }
    }

    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;

    auto mac = [&](float wv, const r4d_u32x4& yv) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc[2 * q]     = fq_gather_mac<EW_F32>(wv, bf16w_lo(yv[q]), acc[2 * q]);
            acc[2 * q + 1] = fq_gather_mac<EW_F32>(wv, bf16w_hi(yv[q]), acc[2 * q + 1]);
        }
    };

    const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
    if constexpr (BURST == 10) {
        r4d_u32x4 yv[10];
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            yv[j] = (ii[j] >= 0)
                ? *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)ii[j] * ye_ld) + l8)
                : z4;
        }
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            if (ii[j] >= 0) mac(ww[j], yv[j]);
        }
    } else {
#pragma unroll
        for (int base = 0; base < 10; base += 5) {
            r4d_u32x4 yv[5];
#pragma unroll
            for (int u = 0; u < 5; ++u) {
                const int idx = ii[base + u];
                yv[u] = (idx >= 0)
                    ? *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)idx * ye_ld) + l8)
                    : z4;
            }
#pragma unroll
            for (int u = 0; u < 5; ++u) {
                if (ii[base + u] >= 0) mac(ww[base + u], yv[u]);
            }
        }
    }

    return r4d_u32x4{
        bf16x2_rne(acc[0], acc[1]),
        bf16x2_rne(acc[2], acc[3]),
        bf16x2_rne(acc[4], acc[5]),
        bf16x2_rne(acc[6], acc[7])
    };
}

// Direct-in-register decode/verify MoE gather + two-rank exact all-reduce + RMS norm + width-128
// Hadamard + int8 group quantisation (P2P, inv_given, 512 <= n <= 4096, n % 256 == 0, <= 4
// passes/wave). Launches exact rpar * (n / 256) waves (<= 512 threads, 0% idle waves, 3 waves
// for n = 768 single-row decode), overlaps seq/parity atomics with scalar-preloaded unrolled
// gather loads, defers link-gate, tail parity updates, and raw norm-gain loads into the PCIe RTT,
// computes kR4dSumLanes' exact 8-wave sum of squares in rpar * n * 2 bytes of dynamic LDS
// (1.5 KiB for n = 768 single-row), and emits outputs directly from registers via fq_emit8.
template <bool EW_F32, int TOPK, uint32_t SUB, int WPT, class CH>
__global__ __launch_bounds__(768) void ar_gather_rmsnorm_quant_reg_direct_kernel(
    FqGatherArKargs K_arg) {
    (void)K_arg;
    {
        const FqGatherKarg Kw = fq_gather_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    extern __shared__ uint16_t d_ss[];
    r4d_u32x4* const d_ss4 = reinterpret_cast<r4d_u32x4*>(d_ss);
    __shared__ alignas(16) float s_red[2][4][8];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const uint32_t nw_blk = nt >> 5;

    int r0, r1, nrow, wpr;
    uint32_t nw_row, rpar, rb_id, lw;
    r4d_u32x4 v[WPT];
    {
        const FqGatherKarg K0 = fq_gather_karg();
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
        if (tid == kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);

        r0 = (int)(((long)b * K0->M) / nb);
        r1 = (int)(((long)(b + 1) * K0->M) / nb);
        nrow = r1 - r0;
        wpr = (int)(K0->n >> 3);
        nw_row = K0->n >> 8;
        rpar = nw_blk / nw_row;
        rb_id = wave / nw_row;
        lw = wave - rb_id * nw_row;
        const uint32_t c_base = lw * 256u;

        const uint16_t* const ye = K0->ye;
        const void* const ew = K0->ew;
        const int* const inv = K0->sorted_or_inv;
        const uint32_t ye_ld = K0->ye_ld, ew_ld = K0->ew_ld;
        const int K = TOPK ? TOPK : K0->top_k;
        (void)K;
        if constexpr (WPT == 1) {
            const int row_p = r0 + (int)rb_id;
            if (row_p < r1) {
                if constexpr (TOPK == 10) {
                    v[0] = fq_gather_word8_k10<EW_F32, 10>(
                        ye, ew, inv, row_p, ye_ld, ew_ld, c_base, lane);
                } else {
                    v[0] = fq_i4_to_u4(fq_gather_word8_uniform<EW_F32, TOPK, 6, false>(
                        ye, ew, inv, nullptr, nullptr, row_p, 0, K, ye_ld, ew_ld, c_base, lane));
                }
            } else {
                v[0] = r4d_u32x4{ 0u, 0u, 0u, 0u };
            }
        } else {
#pragma nounroll
            for (int p = 0; p < WPT; ++p) {
                const int row_p = r0 + p * (int)rpar + (int)rb_id;
                r4d_u32x4 gv = { 0u, 0u, 0u, 0u };
                if (row_p < r1) {
                    if constexpr (TOPK == 10) {
                        gv = fq_gather_word8_k10<EW_F32, 5>(
                            ye, ew, inv, row_p, ye_ld, ew_ld, c_base, lane);
                    } else {
                        gv = fq_i4_to_u4(fq_gather_word8_uniform<EW_F32, TOPK, 6, false>(
                            ye, ew, inv, nullptr, nullptr, row_p, 0, K, ye_ld, ew_ld, c_base,
                            lane));
                    }
                }
                if constexpr (WPT == 2) {
                    if (p == 0) v[0] = gv;
                    else        v[1] = gv;
                } else {
                    if (p == 0)      v[0] = gv;
                    else if (p == 1) v[1] = gv;
                    else if (p == 2) v[2] = gv;
                    else             v[3] = gv;
                }
            }
        }
        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        r4d_lds_barrier();
    }

    r4d_u32x4 g_raw[2];
    r4d_u32x4 m[WPT];
#pragma unroll
    for (int p = 0; p < WPT; ++p) m[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };

    {
        const FqGatherKarg Kh = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        r4d_u32x4* const ps =
            reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
        const r4d_u32x4* const ms =
            reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
        fq_word_handshake_prefetch_nw<24u>(
            Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw_blk,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        ps[k_p] = v[p];
                        hh += fq_archk_u4v(v[p], 4u * (unsigned)k_p);
                    }
                }
            },
            [&]() {
                const FqGatherKarg Kp = fq_gather_karg();
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = nt - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                fq_preload_gains8_raw(Kp->w, Kp->w_f32 != 0, lw, lane, g_raw);
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        m[p] = ms[k_p];
                        hh += fq_archk_u4v(m[p], 4u * (unsigned)k_p);
                    }
                }
            });
    }

    {
        const FqGatherKarg Kl = fq_gather_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
    }

    const uint32_t n = nw_row << 8;
    const uint16_t* const nr_row = d_ss + (size_t)rb_id * n;
#pragma nounroll
    for (int p = 0; p < WPT; ++p) {
        const int ro0 = p * (int)rpar;
        if (ro0 >= nrow) break;
        const int row = r0 + ro0 + (int)rb_id;
        const bool live = (row < r1);
        r4d_u32x4 a = { 0u, 0u, 0u, 0u };
        if (live) {
            r4d_u32x4 vp, mp;
            if constexpr (WPT == 1) {
                vp = v[0]; mp = m[0];
            } else if constexpr (WPT == 2) {
                vp = (p == 0) ? v[0] : v[1];
                mp = (p == 0) ? m[0] : m[1];
            } else {
                if (p == 0)      { vp = v[0]; mp = m[0]; }
                else if (p == 1) { vp = v[1]; mp = m[1]; }
                else if (p == 2) { vp = v[2]; mp = m[2]; }
                else             { vp = v[3]; mp = m[3]; }
            }
            a = fq_add_bf16x8_u4(vp, mp);
            const FqGatherKarg Kx = fq_gather_karg();
            if (r4d_u32x4* const x_out4 = reinterpret_cast<r4d_u32x4*>(Kx->x_out)) {
                const uint32_t x_wpr = Kx->x_ld >> 3;
                x_out4[(size_t)row * x_wpr + lw * 32u + lane] = a;
            }
            d_ss4[(size_t)rb_id * (uint32_t)wpr + lw * 32u + lane] = a;
        }
        r4d_lds_barrier();
        if (live) {
            for (uint32_t sw = lw; sw < 8u; sw += nw_row) {
                float ss = lanes_sumsq_at(nr_row, n, sw * 32u + lane);
                ss = r4d_wave_sum(ss);
                if (lane == 0u) s_red[p & 1][rb_id][sw] = ss;
            }
        }
        r4d_lds_barrier();
        if (live) {
            const float4 v0 = *reinterpret_cast<const float4*>(&s_red[p & 1][rb_id][0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_red[p & 1][rb_id][4]);
            float tot = 0.0f;
            tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
            tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
            const FqGatherKarg Kq = fq_gather_karg();
            const float rs = rsqrtf(tot / (float)n + Kq->eps);
            fq_emit8<SUB, true, true>(
                lw, a, nullptr, g_raw, Kq->w_f32 != 0, Kq->wadd,
                Kq->y ? (Kq->y + (size_t)row * Kq->y_ld) : nullptr,
                Kq->q + (size_t)row * Kq->q_ld,
                Kq->s + (size_t)row * Kq->s_ld,
                rs, lane);
        }
    }
    if (CH::on) r4d_chain_done();
}

// Decode/verify register-preloaded fallback (non-256-aligned n, n < 512, or !inv_given): gathers
// local MoE partial directly into registers (with seq_ctrs atomics overlapped behind the gather
// when `inv_given` and wave-uniform), pushes immediately and overlaps link-gate, tail parity, and
// raw norm-gain prefetch with the PCIe RTT via fq_word_handshake_prefetch, stages reduced rows in
// LDS, and runs RMSNorm + FWHT128 + int8 group quantisation in one launch.
template <bool EW_F32, int TOPK, uint32_t THR, uint32_t SUB, int WPT, class CH>
__global__ __launch_bounds__(THR) void ar_gather_rmsnorm_quant_reg_kernel(FqGatherArKargs K_arg) {
    (void)K_arg;
    static_assert(THR >= 128u, "reg kernel requires at least 4 waves");
    {
        const FqGatherKarg Kw = fq_gather_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    __shared__ alignas(16) float s_red[2][2][8];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;
    __shared__ int s_i[kArGatherLds];
    __shared__ float s_w[kArGatherLds];
    __shared__ alignas(16) uint16_t s_row[WPT * THR * 8];
    int4* const s_row4 = reinterpret_cast<int4*>(s_row);

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    int r0, nrow, wpr, k0, k1;
    uint32_t lw;
    bool defer_par = false;
    int4 v[WPT];
    {
        const FqGatherKarg K0 = fq_gather_karg();

        r0 = (int)(((long)b * K0->M) / nb);
        const int r1 = (int)(((long)(b + 1) * K0->M) / nb);
        nrow = r1 - r0;
        wpr = (int)(K0->n >> 3);
        k0 = r0 * wpr;
        k1 = r1 * wpr;
        const int K = TOPK ? TOPK : K0->top_k;
        const int inv_given = K0->inv_given;
        const bool par2 = (THR == 256u && K0->nkb <= 4u && nrow > 1);
        lw = par2 ? (wave & 3u) : wave;
        const bool row_uniform = (nrow == 1) || ((wpr & 31) == 0);
        defer_par = (inv_given != 0) && row_uniform;

        if (defer_par) {
            /* Issue returning seq/parity atomics before gathering so their L2 round-trip overlaps
             * the MoE expert loads, and read inv/ew directly from scalar K$ with zero LDS staging. */
            unsigned int* const seq_ctrs = K0->seq_ctrs;
            const unsigned int nbw = K0->nbw;
            unsigned int* const par = seq_ctrs + nbw;
            unsigned int seq_old = 0u, slot_old = 0u;
            if (tid == 0u) seq_old = atomicAdd(&seq_ctrs[b], 1u);
            if (tid == kWave) slot_old = atomicAdd(&par[b], 1u);

            const uint16_t* const ye = K0->ye;
            const void* const ew = K0->ew;
            const int* const inv = K0->sorted_or_inv;
            const uint32_t ye_ld = K0->ye_ld, ew_ld = K0->ew_ld;
#pragma unroll
            for (int p = 0; p < WPT; ++p) {
                const int loc_base = p * (int)THR + (int)(wave * 32u);
                const int loc = loc_base + (int)lane;
                const int k = k0 + loc;
                if (k < k1) {
                    int r_loc, col_w_base;
                    if (nrow == 1) {
                        r_loc = 0;
                        col_w_base = loc_base;
                    } else if (nrow == 2) {
                        r_loc = (loc_base >= wpr) ? 1 : 0;
                        col_w_base = loc_base - r_loc * wpr;
                    } else {
                        r_loc = loc_base / wpr;
                        col_w_base = loc_base - r_loc * wpr;
                    }
                    if constexpr (TOPK == 10) {
                        v[p] = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, (WPT == 1) ? 10 : 5>(
                            ye, ew, inv, r0 + r_loc, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane));
                    } else {
                        v[p] = fq_gather_word8_uniform<EW_F32, TOPK, 6, false>(
                            ye, ew, inv, nullptr, nullptr, r0 + r_loc, 0, K, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane);
                    }
                } else {
                    v[p] = make_int4(0, 0, 0, 0);
                }
            }

            if (tid == 0u) s_seq = seq_old + 1u;
            if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
            r4d_lds_barrier();
        } else {
            /* Populate slot table (or clear s_i) and weights on waves 2+ so waves 0 and 1 enter
             * r4d_ar_seq_take immediately without waiting on global loads. */
            const int n_idx = nrow * K;
            const void* const ew = K0->ew;
            const int* const sorted_or_inv = K0->sorted_or_inv;
            const uint32_t ew_ld = K0->ew_ld;
            if (tid >= 64u) {
                for (int idx = (int)(tid - 64u); idx < n_idx; idx += (int)(THR - 64u)) {
                    const int rr = (nrow == 1) ? 0 : (idx / K);
                    const int j = (nrow == 1) ? idx : (idx - rr * K);
                    s_i[idx] = inv_given ? sorted_or_inv[(size_t)(r0 + rr) * K + j] : -1;
                    s_w[idx] = fq_gather_ew<EW_F32>(ew, (size_t)(r0 + rr) * ew_ld + j);
                }
            }
            r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
            if (!inv_given) {
                const int lo = r0 * K, hi = r1 * K, T = K0->M * K;
                for (int i = (int)tid; i < T; i += (int)THR) {
                    const int f = sorted_or_inv[i];
                    if (f >= lo && f < hi) s_i[f - lo] = i;
                }
                r4d_lds_barrier();
            }
            const uint16_t* const ye = K0->ye;
            const uint32_t ye_ld = K0->ye_ld;
#pragma unroll
            for (int p = 0; p < WPT; ++p) {
                const int loc = p * (int)THR + (int)tid;
                const int k = k0 + loc;
                if (k < k1) {
                    if (row_uniform) {
                        const int loc_base = p * (int)THR + (int)(wave * 32u);
                        int r_loc, col_w_base;
                        if (nrow == 1) {
                            r_loc = 0;
                            col_w_base = loc_base;
                        } else if (nrow == 2) {
                            r_loc = (loc_base >= wpr) ? 1 : 0;
                            col_w_base = loc_base - r_loc * wpr;
                        } else {
                            r_loc = loc_base / wpr;
                            col_w_base = loc_base - r_loc * wpr;
                        }
                        v[p] = fq_gather_word8_uniform<EW_F32, TOPK, 6, true>(
                            ye, ew, nullptr, s_i, s_w, r0 + r_loc, r_loc, K, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane);
                    } else {
                        int r_loc, col_w;
                        if (nrow == 2) {
                            r_loc = (loc >= wpr) ? 1 : 0;
                            col_w = loc - r_loc * wpr;
                        } else {
                            r_loc = loc / wpr;
                            col_w = loc - r_loc * wpr;
                        }
                        v[p] = fq_gather_word8<EW_F32, TOPK, true>(
                            ye, ew, nullptr, s_i, s_w, r0 + r_loc, r_loc, K, ye_ld, ew_ld, col_w);
                    }
                } else {
                    v[p] = make_int4(0, 0, 0, 0);
                }
            }
        }
    }

    uint4 g_raw[SUB];
    int4 m[WPT];
#pragma unroll
    for (int p = 0; p < WPT; ++p) m[p] = make_int4(0, 0, 0, 0);

    {
        const FqGatherKarg Kh = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        int4* const ps = Kh->peer_base + (size_t)slot * Kh->slot_stride16;
        const int4* const ms = Kh->my_base + (size_t)slot * Kh->slot_stride16;
        fq_word_handshake_prefetch<THR>(Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b,
            sq, Kh->drain,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) { ps[k] = v[p]; hh += r4d_archk_u4(v[p], 4u * (unsigned)k); }
                }
            },
            [&]() {
                const FqGatherKarg Kp = fq_gather_karg();
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (defer_par && tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = THR - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                preload_norm_gain_raw<SUB>(Kp->w, Kp->w_f32 != 0, Kp->n, Kp->nkb, lw, lane, g_raw);
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) { m[p] = ms[k]; hh += r4d_archk_u4(m[p], 4u * (unsigned)k); }
                }
            });
    }

    {
        const FqGatherKarg Kl = fq_gather_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
        int4* const x_out4 = reinterpret_cast<int4*>(Kl->x_out);
        const int x_wpr = (int)(Kl->x_ld >> 3);
#pragma unroll
        for (int p = 0; p < WPT; ++p) {
            const int loc = p * (int)THR + (int)tid;
            const int k = k0 + loc;
            if (k < k1) {
                const int4 a = vadd_rne_bf16x8(v[p], m[p]);
                if (x_out4) {
                    int r_loc, col_w;
                    if (nrow == 1) {
                        r_loc = 0;
                        col_w = loc;
                    } else if (nrow == 2) {
                        r_loc = (loc >= wpr) ? 1 : 0;
                        col_w = loc - r_loc * wpr;
                    } else {
                        r_loc = loc / wpr;
                        col_w = loc - r_loc * wpr;
                    }
                    x_out4[(size_t)(r0 + r_loc) * x_wpr + col_w] = a;
                }
                s_row4[loc] = a;
            }
        }
        if (x_out4 && Kl->y && (void*)x_out4 == (void*)Kl->y) __syncthreads();
        else r4d_lds_barrier();
    }

    {
        const FqGatherKarg Kq = fq_gather_karg();
        fq_reg_norm_quant_rows<THR, SUB>(
            s_row, s_red, g_raw, Kq->w_f32 != 0, Kq->wadd, Kq->y, Kq->q, Kq->s, r0, nrow, Kq->n,
            Kq->nkb, Kq->eps, Kq->y_ld, Kq->q_ld, Kq->s_ld);
    }
    if (CH::on) r4d_chain_done();
}

// Prefill row-staged lossless coded form: gathers each stage j via division-free wave-uniform
// scalar-indexed loads into LDS (when S == 1 and the block's rows fit in dynamic LDS) or a
// 2-stage per-block ring buffer (or x_out / re-gather when ring_buf is null), encodes & pushes
// via r4d_arc2_put, pipelines push(j) -> publish(j) -> fold(j - 1) across up to S = 16 stages,
// and caches decoded peer scratch in registers via single-pass fq_arc2_sum_get. Always reads a
// pre-built inverse table.
template <bool EW_F32, int TOPK, uint32_t THR, uint32_t SUB, int S, class CH>
__global__ __launch_bounds__(THR) void ar_gather_rmsnorm_quant_coded_staged_kernel(
    FqGatherArKargs K_arg) {
    (void)K_arg;
    {
        const FqGatherKarg Kw = fq_gather_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    extern __shared__ uint16_t d_row[];
    int4* const d_row4 = reinterpret_cast<int4*>(d_row);
    __shared__ alignas(16) float lds[2][kNW];
    __shared__ unsigned int s_seqv[S], s_slot;
    __shared__ unsigned int s_ck_put[2][kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;
    __shared__ int s_r0, s_rb;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    float g_pre[SUB][4];
    bool use_prew, use_lds_lv;
    {
        const FqGatherKarg K0 = fq_gather_karg();
        const unsigned int pt = THR > 32u ? 32u : 0u;
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid < (uint32_t)S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
        if (tid == pt) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);

        use_prew = (K0->nkb <= kNW);
        if (use_prew) {
            if (K0->w_f32)
                preload_norm_gain<true, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
            else
                preload_norm_gain<false, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
        }

        const int r0_v = (int)(((long)b * K0->M) / nb);
        const int r1_v = (int)(((long)(b + 1) * K0->M) / nb);
        const int rb_v = r1_v - r0_v;
        use_lds_lv = (S == 1) && (rb_v > 0) && (rb_v <= K0->lds_rows);

        if (tid == 0u) {
            s_gate_word = gw;
            s_r0 = r0_v;
            s_rb = rb_v;
        }
        if (tid < (uint32_t)S) s_seqv[tid] = seq_old + 1u;
        if (tid == pt) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += THR * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    constexpr int kRingSlots = (S > 1) ? 2 : 1;
    auto rj_of = [&](int j) { return s_r0 + (int)(((long)j * s_rb) / S); };
    auto ring_of = [&](FqGatherKarg K, int j) -> int4* {
        if (!K->ring_buf) return nullptr;
        const int rs_idx = (S > 1) ? (j & 1) : 0;
        return K->ring_buf +
               ((size_t)b * kRingSlots + (size_t)rs_idx) * (size_t)K->ring_slot_words;
    };
    auto push = [&](int j) -> unsigned int {
        const FqGatherKarg Kp = fq_gather_karg();
        const int wpr = (int)(Kp->n >> 3);
        const int x_wpr = (int)(Kp->x_ld >> 3);
        const int n16 = Kp->M * wpr;
        const int K = TOPK ? TOPK : Kp->top_k;
        const R4dArc2 ps = r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, n16);
        int4* const rslot = use_lds_lv ? nullptr : ring_of(Kp, j);
        int4* const x_out4 = reinterpret_cast<int4*>(Kp->x_out);
        const uint16_t* const ye = Kp->ye;
        const void* const ew = Kp->ew;
        const int* const inv = Kp->sorted_or_inv;
        const uint32_t ye_ld = Kp->ye_ld, ew_ld = Kp->ew_ld;

        const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
        const int s0 = rj0 * wpr, e = rj1 * wpr;
        const int drow = (int)THR / wpr;
        const int dcol = (int)THR - drow * wpr;
        const int w_off = (int)(wave * 32u);
        const int r_init = w_off / wpr;
        int row = rj0 + r_init;
        int col_w_base = w_off - r_init * wpr;

        unsigned int hck = 0u;
        for (int k0 = s0 + w_off; k0 < e; k0 += (int)THR) {
            const int k = k0 + (int)lane;
            const int col_w = col_w_base + (int)lane;
            int4 v;
            if constexpr (TOPK == 10) {
                v = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                    ye, ew, inv, row, ye_ld, ew_ld, (uint32_t)col_w_base * 8u, lane));
            } else {
                v = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                    ye, ew, inv, nullptr, nullptr, row, 0, K, ye_ld, ew_ld,
                    (uint32_t)col_w_base * 8u, lane);
            }
            if (use_lds_lv) d_row4[k - s0] = v;
            else if (rslot) rslot[k - s0] = v;
            else if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = v;
            hck += r4d_arc2_put(ps, k0, v);
            row += drow;
            col_w_base += dcol;
            if (col_w_base >= wpr) { col_w_base -= wpr; ++row; }
        }
        return hck;
    };
    auto publish = [&](int j, unsigned int hck) {
        const FqGatherKarg Kpub = fq_gather_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const int drain = Kpub->drain;
        fq_archk_publish<THR>(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                              (S == 1 && drain == 4), s_ck_put[j & 1]);
    };
    auto fold = [&](int j) {
        const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
        constexpr int kCacheP = 8;
        r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {};
        r4d_u32x4 pv4 = {}, pv5 = {}, pv6 = {}, pv7 = {};
        {
            const FqGatherKarg Kw = fq_gather_karg();
            const unsigned int v = (unsigned)(b * S + j);
            const unsigned int sq = s_seqv[j];
            const unsigned int slot = s_slot;
            const int wpr = (int)(Kw->n >> 3);
            const int n16 = Kw->M * wpr;
            const R4dArc2 ms = r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, n16);
            const bool need_global_sync =
                !use_lds_lv && (Kw->ring_buf != nullptr || Kw->x_out != nullptr);
            if (tid == 0u) {
                unsigned long long z = 0;
                while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                    if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            if (need_global_sync) __syncthreads();
            else r4d_lds_barrier();
            if (Kw->acq) __threadfence_system();
            fq_archk_wait<THR>(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok,
                               [&](unsigned int& hh) {
                int pass = 0;
                for (int row = rj0; row < rj1; ++row) {
                    for (int col_w0 = (int)(wave * 32u); col_w0 < wpr; col_w0 += (int)THR, ++pass) {
                        const int k0 = row * wpr + col_w0;
                        if (pass < kCacheP) {
                            const r4d_u32x4 dec = fq_arc2_sum_get(ms, k0, hh);
                            if (pass == 0)      pv0 = dec;
                            else if (pass == 1) pv1 = dec;
                            else if (pass == 2) pv2 = dec;
                            else if (pass == 3) pv3 = dec;
                            else if (pass == 4) pv4 = dec;
                            else if (pass == 5) pv5 = dec;
                            else if (pass == 6) pv6 = dec;
                            else                pv7 = dec;
                        } else {
                            hh += r4d_arc2_sum(ms, k0);
                        }
                    }
                }
            });
            if (j == S - 1)
                r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                                   (unsigned int)nb, tid);
        }

        int pass = 0;
        for (int row = rj0; row < rj1; ++row) {
            const int ro = row - rj0;
            uint32_t n = 0u;
            bool alias_xy = false;
            int4* d_this4 = d_row4;
            const uint16_t* nr = d_row;
            {
                const FqGatherKarg Kd = fq_gather_karg();
                n = Kd->n;
                const int wpr = (int)(n >> 3);
                const int x_wpr = (int)(Kd->x_ld >> 3);
                const int n16 = Kd->M * wpr;
                const R4dArc2 ms = r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, n16);
                const int4* const rslot = use_lds_lv ? nullptr : ring_of(Kd, j);
                int4* const x_out4 = reinterpret_cast<int4*>(Kd->x_out);
                alias_xy = (x_out4 != nullptr) && (Kd->y != nullptr) &&
                           ((void*)x_out4 == (void*)Kd->y);
                if (use_lds_lv) {
                    d_this4 = d_row4 + (size_t)ro * wpr;
                    nr = d_row + (size_t)ro * n;
                }
                for (int col_w0 = (int)(wave * 32u); col_w0 < wpr; col_w0 += (int)THR, ++pass) {
                    const int col_w = col_w0 + (int)lane;
                    int4 lv;
                    if (use_lds_lv) {
                        lv = d_this4[col_w];
                    } else if (rslot) {
                        lv = rslot[ro * wpr + col_w];
                    } else if (x_out4) {
                        lv = x_out4[(size_t)row * x_wpr + col_w];
                    } else {
                        const FqGatherKarg Kg = fq_gather_karg();
                        const int K = TOPK ? TOPK : Kg->top_k;
                        (void)K;
                        if constexpr (TOPK == 10) {
                            lv = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                                Kg->ye, Kg->ew, Kg->sorted_or_inv, row, Kg->ye_ld, Kg->ew_ld,
                                (uint32_t)col_w0 * 8u, lane));
                        } else {
                            lv = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                                Kg->ye, Kg->ew, Kg->sorted_or_inv, nullptr, nullptr, row, 0, K,
                                Kg->ye_ld, Kg->ew_ld, (uint32_t)col_w0 * 8u, lane);
                        }
                    }
                    int4 peer_v;
                    if (pass < kCacheP) {
                        r4d_u32x4 pv;
                        if (pass == 0)      pv = pv0;
                        else if (pass == 1) pv = pv1;
                        else if (pass == 2) pv = pv2;
                        else if (pass == 3) pv = pv3;
                        else if (pass == 4) pv = pv4;
                        else if (pass == 5) pv = pv5;
                        else if (pass == 6) pv = pv6;
                        else                pv = pv7;
                        peer_v = fq_u4_to_i4(pv);
                    } else {
                        peer_v = r4d_arc2_get(ms, row * wpr + col_w0);
                    }
                    const int4 a = vadd_rne_bf16x8(lv, peer_v);
                    if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = a;
                    d_this4[col_w] = a;
                }
            }
            if (alias_xy) __syncthreads();
            else r4d_lds_barrier();
            const float ss = lanes_sumsq(nr, n);
            const float tot = block_sum_lds<kNW>(ss, lds[ro & 1]);
            {
                const FqGatherKarg Kq = fq_gather_karg();
                const float rs = rsqrtf(tot / (float)n + Kq->eps);
                norm_quant_row_hi8<THR, SUB, true>(
                    nr, g_pre, use_prew, Kq->w, Kq->w_f32 != 0, Kq->wadd,
                    Kq->y ? Kq->y + (size_t)row * Kq->y_ld : nullptr,
                    Kq->q + (size_t)row * Kq->q_ld, Kq->s, (size_t)row * Kq->s_ld,
                    n, Kq->nkb, wave, lane, rs);
            }
            if (!use_lds_lv && row + 1 < rj1) r4d_lds_barrier();
        }
    };

    if constexpr (S == 1) {
        const FqGatherKarg Kl = fq_gather_karg();
        if (Kl->drain == 4) {
            if (tid == 0u) arq_store_rel(&Kl->peer_flags[b], s_seqv[0]);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
    }
#pragma nounroll
    for (int step = 0; step <= S; ++step) {
        if (step < S) publish(step, push(step));
        if (step > 0) fold(step - 1);
    }
    if (CH::on) r4d_chain_done();
}

// Plain / host-mailbox fallback for ar_gather_rmsnorm_had_quant_i8g: serves stage != 0 (--p2p off),
// non-256-aligned n, or uncoded large M. Always reads a pre-built inverse table `inv`.
template <bool EW_F32, int TOPK, uint32_t THR, uint32_t SUB, class CH>
__global__ __launch_bounds__(THR) void ar_gather_rmsnorm_quant_plain_kernel(
    FqGatherArKargs K_arg) {
    (void)K_arg;
    {
        const FqGatherKarg Kw0 = fq_gather_karg();
        if (!Kw0->stage) r4d_ar_link_wake(Kw0->peer_flags, Kw0->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    extern __shared__ uint16_t d_row[];
    int4* const d_row4 = reinterpret_cast<int4*>(d_row);
    __shared__ alignas(16) float lds[2][kNW];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ unsigned int s_ck_put[kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    float g_pre[SUB][4];
    int r0, r1;
    bool use_prew, use_lds_lv;
    {
        const FqGatherKarg K0 = fq_gather_karg();
        const unsigned int pt = THR > 32u ? 32u : 0u;
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&seq_ctrs[b], 1u);
        if (tid == pt) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);

        use_prew = (K0->nkb <= kNW);
        if (use_prew) {
            if (K0->w_f32)
                preload_norm_gain<true, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
            else
                preload_norm_gain<false, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
        }

        r0 = (int)(((long)b * K0->M) / nb);
        r1 = (int)(((long)(b + 1) * K0->M) / nb);
        use_lds_lv = (r1 > r0) && ((r1 - r0) <= K0->lds_rows);

        if (tid == 0u) s_gate_word = gw;
        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == pt) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += THR * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    unsigned int hck = 0u;
    {
        const FqGatherKarg Kp = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        int4* const ps = Kp->peer_base + (size_t)slot * Kp->slot_stride16;
        const int wpr = (int)(Kp->n >> 3);
        const int x_wpr = (int)(Kp->x_ld >> 3);
        const int K = TOPK ? TOPK : Kp->top_k;
        int4* const loc_buf4 = use_lds_lv ? nullptr : Kp->ring_buf;
        int4* const x_out4 = reinterpret_cast<int4*>(Kp->x_out);
        const uint16_t* const ye = Kp->ye;
        const void* const ew = Kp->ew;
        const int* const inv = Kp->sorted_or_inv;
        const uint32_t ye_ld = Kp->ye_ld, ew_ld = Kp->ew_ld;
        const int rb = r1 - r0;
        const int s0 = r0 * wpr, e = r1 * wpr;

        if (Kp->drain == 4) {
            if (tid == 0u) arq_store_rel(&Kp->peer_flags[b], sq);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }

        const bool row_uniform = (rb == 1) || ((wpr & 31) == 0);
        const int drow = (int)THR / wpr;
        const int dcol = (int)THR - drow * wpr;
        if (row_uniform) {
            const int w_off = (int)(wave * 32u);
            const int r_init = (rb == 1) ? 0 : (w_off / wpr);
            int row = r0 + r_init;
            int col_w_base = (rb == 1) ? w_off : (w_off - r_init * wpr);
            for (int k0 = s0 + w_off; k0 < e; k0 += (int)THR) {
                const int k = k0 + (int)lane;
                if (k < e) {
                    const int col_w = col_w_base + (int)lane;
                    int4 v;
                    if constexpr (TOPK == 10) {
                        v = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                            ye, ew, inv, row, ye_ld, ew_ld, (uint32_t)col_w_base * 8u, lane));
                    } else {
                        v = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                            ye, ew, inv, nullptr, nullptr, row, 0, K, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane);
                    }
                    if (use_lds_lv) d_row4[k - s0] = v;
                    else if (loc_buf4) loc_buf4[k] = v;
                    else if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = v;
                    ps[k] = v;
                    hck += r4d_archk_u4(v, 4u * (unsigned)k);
                }
                row += drow;
                col_w_base += dcol;
                if (col_w_base >= wpr) { col_w_base -= wpr; ++row; }
            }
        } else {
            const int r_init = (int)tid / wpr;
            int row = r0 + r_init;
            int col_w = (int)tid - r_init * wpr;
            for (int k = s0 + (int)tid; k < e; k += (int)THR) {
                const int4 v = fq_gather_word8<EW_F32, TOPK, false>(
                    ye, ew, inv, nullptr, nullptr, row, 0, K, ye_ld, ew_ld, col_w);
                if (use_lds_lv) d_row4[k - s0] = v;
                else if (loc_buf4) loc_buf4[k] = v;
                else if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = v;
                ps[k] = v;
                hck += r4d_archk_u4(v, 4u * (unsigned)k);
                row += drow;
                col_w += dcol;
                if (col_w >= wpr) { col_w -= wpr; ++row; }
            }
        }
    }

    {
        const FqGatherKarg Kw = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        const int drain = Kw->drain;
        fq_archk_publish<THR>(hck, Kw->peer_flags, Kw->nbw, slot, (unsigned)b, sq, drain,
                              drain == 4, s_ck_put);
        if (tid == 0u) {
            unsigned long long z = 0;
            while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[b], __ATOMIC_RELAXED,
                                                       __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
                __builtin_amdgcn_s_sleep(1);
            }
        }
        const bool need_global_sync =
            !use_lds_lv && (Kw->ring_buf != nullptr || Kw->x_out != nullptr);
        if (need_global_sync) __syncthreads();
        else r4d_lds_barrier();
        if (Kw->acq) __threadfence_system();
        const int4* const ms0 = Kw->my_base + (size_t)slot * Kw->slot_stride16;
        const long md = r4d_archk_md(Kw->stage, Kw->my_base);
        const int wpr = (int)(Kw->n >> 3);
        fq_archk_wait<THR>(Kw->my_flags, Kw->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok,
                           [&](unsigned int& h) {
            for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR)
                h += r4d_archk_u4(r4d_archk_keep(&ms0[k], md), 4u * (unsigned)k);
        });
        if (md) __syncthreads();
        r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                           (unsigned int)nb, tid);
    }

    for (int row = r0; row < r1; ++row) {
        const int ro = row - r0;
        uint32_t n = 0u;
        bool alias_xy = false;
        int4* d_this4 = d_row4;
        const uint16_t* nr = d_row;
        {
            const FqGatherKarg Kd = fq_gather_karg();
            n = Kd->n;
            const int wpr = (int)(n >> 3);
            const int x_wpr = (int)(Kd->x_ld >> 3);
            const int4* const ms0 = Kd->my_base + (size_t)s_slot * Kd->slot_stride16;
            const int4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Kd->stage, Kd->my_base));
            const int4* const loc_buf4 = use_lds_lv ? nullptr : Kd->ring_buf;
            int4* const x_out4 = reinterpret_cast<int4*>(Kd->x_out);
            alias_xy = (x_out4 != nullptr) && (Kd->y != nullptr) &&
                       ((void*)x_out4 == (void*)Kd->y);
            if (use_lds_lv) {
                d_this4 = d_row4 + (size_t)ro * wpr;
                nr = d_row + (size_t)ro * n;
            }
            for (int col_w = (int)tid; col_w < wpr; col_w += (int)THR) {
                const int k = row * wpr + col_w;
                const int4 pv = ms[k];
                int4 lv;
                if (use_lds_lv) {
                    lv = d_this4[col_w];
                } else if (loc_buf4) {
                    lv = loc_buf4[k];
                } else if (x_out4) {
                    lv = x_out4[(size_t)row * x_wpr + col_w];
                } else {
                    const FqGatherKarg Kg = fq_gather_karg();
                    const int K = TOPK ? TOPK : Kg->top_k;
                    (void)K;
                    if constexpr (TOPK == 10) {
                        lv = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                            Kg->ye, Kg->ew, Kg->sorted_or_inv, row, Kg->ye_ld, Kg->ew_ld,
                            (uint32_t)(col_w - (int)lane) * 8u, lane));
                    } else {
                        lv = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                            Kg->ye, Kg->ew, Kg->sorted_or_inv, nullptr, nullptr, row, 0, K,
                            Kg->ye_ld, Kg->ew_ld, (uint32_t)(col_w - (int)lane) * 8u, lane);
                    }
                }
                const int4 a = vadd_rne_bf16x8(lv, pv);
                if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = a;
                d_this4[col_w] = a;
            }
        }
        if (alias_xy) __syncthreads();
        else r4d_lds_barrier();
        const float ss = lanes_sumsq(nr, n);
        const float tot = block_sum_lds<kNW>(ss, lds[ro & 1]);
        {
            const FqGatherKarg Kq = fq_gather_karg();
            const float rs = rsqrtf(tot / (float)n + Kq->eps);
            norm_quant_row_hi8<THR, SUB, true>(
                nr, g_pre, use_prew, Kq->w, Kq->w_f32 != 0, Kq->wadd,
                Kq->y ? Kq->y + (size_t)row * Kq->y_ld : nullptr,
                Kq->q + (size_t)row * Kq->q_ld, Kq->s, (size_t)row * Kq->s_ld,
                n, Kq->nkb, wave, lane, rs);
        }
        if (!use_lds_lv && row + 1 < r1) r4d_lds_barrier();
    }
    if (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_ar_gather_rmsnorm_had_quant_i8g(
    long peer_scratch, long my_scratch, long peer_flags, long my_flags,
    long seq_ctrs, long slot_stride16,
    long ye, long ew, long sorted_or_inv, long w, long q, long s, long y, long x_out,
    int M, int n, int top_k, float eps, float wadd, int w_f32, int ew_f32, int inv_given,
    int ye_ld, int ew_ld, int y_ld, int x_ld, int q_ld, int s_ld,
    long stream, int nblocks, int nthreads, int drain, int acq,
    long inv_scratch, long ring_scratch, long ring_bytes,
    long stage, int group, int chain, long gate, long gate_ctr, int coded) {
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (!ye || !ew || !sorted_or_inv || !w || !q || !s) return -1;
    if (gate && !gate_ctr) return -1;
    if (M <= 0 || n <= 0 || top_k < 1 || top_k > 64) return -2;
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -12;
    if (n % group) return -12;
    if (n > 24576) return -6;
    if (!ye_ld) ye_ld = n;
    if (!ew_ld) ew_ld = top_k;
    if (!y_ld) y_ld = n;
    if (!x_ld) x_ld = n;
    if (!q_ld) q_ld = n;
    if ((ye_ld % 8) || (((uintptr_t)ye & 15u) != 0u)) return -5;
    if (x_out && ((x_ld % 8) || (((uintptr_t)x_out & 15u) != 0u))) return -5;
    if (nthreads && nthreads != 256) return -6;

    const int wpr = n >> 3;
    const long n16 = (long)M * wpr;
    if (n16 > slot_stride16) return -7;
    const bool wide = (group == 2 * (int)kGroup);
    const int nkb = n / group;
    if (!s_ld) s_ld = nkb;

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int nbw = r4d_ar_max_blocks();
    if (nb > nbw) nb = nbw;
    const int max_rpb = (M + nb - 1) / nb;
    const bool k10 = (top_k == 10);

    FqGatherArKargs K;
    std::memset(&K, 0, sizeof(K));
    K.ye            = (const uint16_t*)ye;
    K.ew            = (const void*)ew;
    K.w             = (const void*)w;
    K.q             = (uint8_t*)q;
    K.s             = (float*)s;
    K.y             = (uint16_t*)y;
    K.x_out         = (uint16_t*)x_out;
    K.peer_base     = (int4*)peer_scratch;
    K.my_base       = (const int4*)my_scratch;
    K.peer_flags    = (unsigned int*)peer_flags;
    K.my_flags      = (unsigned int*)my_flags;
    K.seq_ctrs      = (unsigned int*)seq_ctrs;
    K.gate          = (long long*)gate;
    K.gate_ctr      = (unsigned int*)gate_ctr;
    K.stage         = stage;
    K.M             = M;
    K.n             = (uint32_t)n;
    K.top_k         = top_k;
    K.nkb           = (uint32_t)nkb;
    K.eps           = eps;
    K.wadd          = wadd;
    K.w_f32         = w_f32;
    K.inv_given     = inv_given;
    K.ye_ld         = (uint32_t)ye_ld;
    K.ew_ld         = (uint32_t)ew_ld;
    K.y_ld          = (uint32_t)y_ld;
    K.x_ld          = (uint32_t)x_ld;
    K.q_ld          = (uint32_t)q_ld;
    K.s_ld          = (uint32_t)s_ld;
    K.slot_stride16 = (int)slot_stride16;
    K.drain         = drain;
    K.acq           = acq;
    K.nbw           = (unsigned int)nbw;

    // 1. Row-staged lossless coded prefill path.
    if (coded && !stage && (wpr % 32 == 0) &&
        r4d_arc2_bytes(n16) <= (size_t)slot_stride16 * 16u) {
        if (!inv_given) {
            if (!inv_scratch) return -9;
            if (r4d_ar_gather_inv(inv_scratch, sorted_or_inv, (long)M * top_k, stream) != 0)
                return -4;
        }
        const int* inv_ptr = inv_given ? (const int*)sorted_or_inv : (const int*)inv_scratch;
        const bool ch_c = chain && inv_given;
        const int stg = (!ch_c && drain != 4 && n16 >= 262144L &&
                         nb * 16 <= nbw && M >= nb * 16) ? 16
                      : (!ch_c && drain != 4 && nb * 8 <= nbw && M >= nb * 8) ? 8
                      : (!ch_c && drain != 4 && nb * 4 <= nbw && M >= nb * 4) ? 4
                                                                              : 1;
        const int kRingSlots = (stg > 1) ? 2 : 1;
        const int max_stage_rows = (M + nb * stg - 1) / (nb * stg);
        const long slot_words = (long)max_stage_rows * wpr;
        const size_t need_ring = (size_t)nb * (size_t)kRingSlots * (size_t)slot_words * 16u;
        int4* rbuf = (ring_scratch && (((uintptr_t)ring_scratch & 15u) == 0u) &&
                      ring_bytes > 0 && (size_t)ring_bytes >= need_ring)
                         ? (int4*)ring_scratch
                         : nullptr;
        constexpr size_t kGatherS1LdsCap = 16384u;
        const size_t row_bytes = (size_t)n * sizeof(uint16_t);
        const bool fit_lds_lv = (stg == 1) &&
            (max_stage_rows == 1 || (size_t)max_stage_rows * row_bytes <= kGatherS1LdsCap);
        const int lds_rows = fit_lds_lv ? max_stage_rows : 0;
        K.sorted_or_inv   = inv_ptr;
        K.ring_buf        = rbuf;
        K.ring_slot_words = slot_words;
        K.lds_rows        = lds_rows;
        const size_t lds_bytes = (fit_lds_lv ? (size_t)max_stage_rows : 1u) * row_bytes;
        int emit_rc = RAD_OK;
#define R4D_AGQC_K(EF, TK, SUB, S_, CH_)                                                         \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_coded_staged_kernel<EF, TK, 256, SUB, S_, CH_>), \
                       dim3((uint32_t)nb), dim3(256), lds_bytes, K)
#define R4D_AGQC_S(EF, TK, SUB)                                                                  \
    do { if (stg == 16) R4D_AGQC_K(EF, TK, SUB, 16, R4dUnchained);                               \
         else if (stg == 8) R4D_AGQC_K(EF, TK, SUB, 8, R4dUnchained);                            \
         else if (stg == 4) R4D_AGQC_K(EF, TK, SUB, 4, R4dUnchained);                            \
         else if (ch_c) R4D_AGQC_K(EF, TK, SUB, 1, r4dchain);                                    \
         else R4D_AGQC_K(EF, TK, SUB, 1, R4dUnchained); } while (0)
#define R4D_AGQC_T(EF, TK)                                                                       \
    do { if (wide) R4D_AGQC_S(EF, TK, 2u); else R4D_AGQC_S(EF, TK, 1u); } while (0)
#define R4D_AGQC(EF)                                                                             \
    do { if (k10) R4D_AGQC_T(EF, 10); else R4D_AGQC_T(EF, 0); } while (0)
        if (ew_f32) R4D_AGQC(true);
        else        R4D_AGQC(false);
#undef R4D_AGQC
#undef R4D_AGQC_T
#undef R4D_AGQC_S
#undef R4D_AGQC_K
        if (emit_rc != RAD_OK) return -4;
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    // 2A. Direct-in-register decode/verify path (P2P, inv_given, 512 <= n <= 4096, n % 256 == 0).
    if (!stage && !nthreads && inv_given && n >= 512 && n <= 4096 && (wpr % 32 == 0)) {
        const int nw_row = n >> 8;
        int rpar_d = (nw_row > 12) ? 1
                   : (nw_row >= 8) ? ((max_rpb >= 2 && (!chain || nb * nw_row * 2 <= 384)) ? 2 : 1)
                                   : ((16 / nw_row) < 4 ? (16 / nw_row) : 4);
        if (rpar_d > max_rpb) rpar_d = max_rpb;
        if (chain && rpar_d > 1 && nb * rpar_d * nw_row > 384) {
            rpar_d = 384 / (nb * nw_row);
        }
        if (rpar_d < 1) rpar_d = 1;
        const int wpt_d = (max_rpb + rpar_d - 1) / rpar_d;
        if (wpt_d <= 4) {
            const uint32_t rd_thr = (uint32_t)(rpar_d * nw_row) * kWave;
            const size_t shmem = (size_t)rpar_d * (size_t)n * sizeof(uint16_t);
            K.sorted_or_inv = (const int*)sorted_or_inv;
            int emit_rc = RAD_OK;
#define R4D_AGQRD_K(EF, TK, SUB, WPT_, CH_)                                                      \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_reg_direct_kernel<EF, TK, SUB, WPT_, CH_>),      \
                       dim3((uint32_t)nb), dim3(rd_thr), shmem, K)
#define R4D_AGQRD_C(EF, TK, SUB, WPT_)                                                           \
    do { if (chain) R4D_AGQRD_K(EF, TK, SUB, WPT_, r4dchain);                                    \
         else R4D_AGQRD_K(EF, TK, SUB, WPT_, R4dUnchained); } while (0)
#define R4D_AGQRD_W(EF, TK, SUB)                                                                 \
    do { if (wpt_d == 1) R4D_AGQRD_C(EF, TK, SUB, 1);                                            \
         else if (wpt_d == 2) R4D_AGQRD_C(EF, TK, SUB, 2);                                       \
         else R4D_AGQRD_C(EF, TK, SUB, 4); } while (0)
#define R4D_AGQRD_T(EF, TK)                                                                      \
    do { if (wide) R4D_AGQRD_W(EF, TK, 2u); else R4D_AGQRD_W(EF, TK, 1u); } while (0)
#define R4D_AGQRD(EF)                                                                            \
    do { if (k10) R4D_AGQRD_T(EF, 10); else R4D_AGQRD_T(EF, 0); } while (0)
            if (ew_f32) R4D_AGQRD(true);
            else        R4D_AGQRD(false);
#undef R4D_AGQRD
#undef R4D_AGQRD_T
#undef R4D_AGQRD_W
#undef R4D_AGQRD_C
#undef R4D_AGQRD_K
            if (emit_rc != RAD_OK) return -4;
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
    }

    // 2B. Register-preloaded decode/verify fallback (n < 512, non-256-aligned n, or !inv_given).
    if (!stage && n <= 1024 && (max_rpb * wpr <= 2 * 256) && (max_rpb * top_k <= kArGatherLds)) {
        const bool use128 = (!nthreads && max_rpb == 1 && wpr <= 128 && nkb <= 4);
        const int wpt = use128 ? 1 : ((max_rpb * wpr <= 256) ? 1 : 2);
        K.sorted_or_inv = (const int*)sorted_or_inv;
        int emit_rc = RAD_OK;
#define R4D_AGQR_K(EF, TK, THR_, SUB, WPT_, CH_)                                                 \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_reg_kernel<EF, TK, THR_, SUB, WPT_, CH_>),       \
                       dim3((uint32_t)nb), dim3(THR_), 0, K)
#define R4D_AGQR_C(EF, TK, THR_, SUB, WPT_)                                                      \
    do { if (chain) R4D_AGQR_K(EF, TK, THR_, SUB, WPT_, r4dchain);                               \
         else R4D_AGQR_K(EF, TK, THR_, SUB, WPT_, R4dUnchained); } while (0)
#define R4D_AGQR_W(EF, TK, SUB)                                                                  \
    do { if (use128) R4D_AGQR_C(EF, TK, 128, SUB, 1);                                            \
         else if (wpt == 1) R4D_AGQR_C(EF, TK, 256, SUB, 1);                                     \
         else R4D_AGQR_C(EF, TK, 256, SUB, 2); } while (0)
#define R4D_AGQR_T(EF, TK)                                                                       \
    do { if (wide) R4D_AGQR_W(EF, TK, 2u); else R4D_AGQR_W(EF, TK, 1u); } while (0)
#define R4D_AGQR(EF)                                                                             \
    do { if (k10) R4D_AGQR_T(EF, 10); else R4D_AGQR_T(EF, 0); } while (0)
        if (ew_f32) R4D_AGQR(true);
        else        R4D_AGQR(false);
#undef R4D_AGQR
#undef R4D_AGQR_T
#undef R4D_AGQR_W
#undef R4D_AGQR_C
#undef R4D_AGQR_K
        if (emit_rc != RAD_OK) return -4;
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    // 3. Plain / host-mailbox fallback path.
    if (!inv_given) {
        if (!inv_scratch) return -9;
        if (r4d_ar_gather_inv(inv_scratch, sorted_or_inv, (long)M * top_k, stream) != 0)
            return -4;
    }
    const int* inv_ptr = inv_given ? (const int*)sorted_or_inv : (const int*)inv_scratch;
    const bool ch_p = chain && inv_given;
    int4* loc_buf = (ring_scratch && (((uintptr_t)ring_scratch & 15u) == 0u) &&
                     ring_bytes > 0 && (size_t)ring_bytes >= (size_t)n16 * 16u)
                        ? (int4*)ring_scratch
                        : nullptr;
    constexpr size_t kGatherPlainLdsCap = 16384u;
    const size_t row_bytes = (size_t)n * sizeof(uint16_t);
    const bool fit_lds_lv = (max_rpb == 1) || ((size_t)max_rpb * row_bytes <= kGatherPlainLdsCap);
    const int lds_rows = fit_lds_lv ? max_rpb : 0;
    K.sorted_or_inv = inv_ptr;
    K.ring_buf      = loc_buf;
    K.lds_rows      = lds_rows;
    const size_t lds_bytes = (fit_lds_lv ? (size_t)max_rpb : 1u) * row_bytes;
    int emit_rc = RAD_OK;
#define R4D_AGQP_K(EF, TK, SUB, CH_)                                                             \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_plain_kernel<EF, TK, 256, SUB, CH_>),            \
                       dim3((uint32_t)nb), dim3(256), lds_bytes, K)
#define R4D_AGQP_C(EF, TK, SUB)                                                                  \
    do { if (ch_p) R4D_AGQP_K(EF, TK, SUB, r4dchain);                                            \
         else R4D_AGQP_K(EF, TK, SUB, R4dUnchained); } while (0)
#define R4D_AGQP_T(EF, TK)                                                                       \
    do { if (wide) R4D_AGQP_C(EF, TK, 2u); else R4D_AGQP_C(EF, TK, 1u); } while (0)
#define R4D_AGQP(EF)                                                                             \
    do { if (k10) R4D_AGQP_T(EF, 10); else R4D_AGQP_T(EF, 0); } while (0)
    if (ew_f32) R4D_AGQP(true);
    else        R4D_AGQP(false);
#undef R4D_AGQP
#undef R4D_AGQP_T
#undef R4D_AGQP_C
#undef R4D_AGQP_K
    if (emit_rc != RAD_OK) return -4;
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
