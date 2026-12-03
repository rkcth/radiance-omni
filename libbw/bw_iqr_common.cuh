/* bw_iqr_common.cuh -- shared sm_120 PTX IMMA/DP4A primitives and IQR-V4 TrellisMad
 * lane bitstream decoder shared between dense `bw_iqr.cu` and grouped MoE `bw_moe.cu`.
 */
#pragma once

#include <cstdint>

namespace bw_iqr_dev {

/* Signed-byte x signed-byte 4-way dot product (`dp4a.s32.s32`). */
__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t acc) {
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(acc));
    return out;
}

/* Unsigned-byte x signed-byte 4-way dot product (`dp4a.u32.s32`). */
__device__ __forceinline__ int32_t dp4a_u32_s32(uint32_t u, int32_t s, int32_t acc) {
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u), "r"(s), "r"(acc));
    return out;
}

/* Tensor Core INT8 IMMA (`sm_80..sm_120`): D[16,8] += A[16,32] * B[32,8] (B col-major = W[8,32] row-major). */
__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Load a lane's TrellisMad bitstream + continuation words + precomputed mids into registers.
 * Exact column-major layout matching `bw_iqr_layout.cpp:walk_iqr_tile`:
 *   - 4 columns `e = 0..3` per lane (`k_col + e`)
 *   - 16 rows `q = 0..15` (`r = 15 - q`)
 *   - `rp` is the preceding row tile in the wrap-around run:
 *       `rp = ((rt % run_tiles) == 0) ? (rt + run_tiles - 1) : (rt - 1)`.
 */
template <int B, int L, int LRB>
struct MadLaneBits {
    static constexpr int kCB    = 16 * B;
    static constexpr int kLaneB = 4 * kCB;
    static constexpr int kND    = kLaneB / 32;
    static constexpr int kNW    = (kCB + L - B + 31) / 32;
    static constexpr int kLM    = L - B;
    static constexpr uint32_t kLMask = (1u << L) - 1u;

    uint32_t cw[4][kNW];
    uint32_t mw[4][kNW > 1 ? kNW - 1 : 1];

    __device__ __forceinline__ void load(const uint8_t* W, int64_t ub, int64_t nkb,
                                         int64_t rt, int64_t rp, int64_t kb, int lane) {
        const uint32_t* dp = reinterpret_cast<const uint32_t*>(
            W + (rt * nkb + kb) * ub + lane * (kLaneB / 8));
        uint32_t d[kND];
        if constexpr ((kND % 4) == 0) {
#pragma unroll
            for (int i = 0; i < kND; i += 4) {
                const uint4 v = *reinterpret_cast<const uint4*>(dp + i);
                d[i + 0] = v.x; d[i + 1] = v.y; d[i + 2] = v.z; d[i + 3] = v.w;
            }
        } else if constexpr ((kND % 2) == 0) {
#pragma unroll
            for (int i = 0; i < kND; i += 2) {
                const uint2 v = *reinterpret_cast<const uint2*>(dp + i);
                d[i + 0] = v.x; d[i + 1] = v.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < kND; ++i) d[i] = dp[i];
        }

        const uint32_t* pp = reinterpret_cast<const uint32_t*>(
            W + (rp * nkb + kb) * ub + lane * (kLaneB / 8));
        uint32_t cont[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int bit = e * kCB;
            const int w0  = bit >> 5;
            const int s   = bit & 31;
            const uint32_t lo = pp[w0];
            const uint32_t hi = (s > 0 && w0 + 1 < kND) ? pp[w0 + 1] : 0u;
            cont[e] = ((s == 0) ? lo : __funnelshift_r(lo, hi, s)) & ((1u << kLM) - 1u);
        }

#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int pbit = (e * kCB) & 31;
            const int pw0  = (e * kCB) >> 5;
            uint32_t seg[kNW];
#pragma unroll
            for (int i = 0; i < kNW; ++i) {
                const int wi = pw0 + i;
                const uint32_t lo = (wi < kND) ? d[wi] : 0u;
                const uint32_t hi = (pbit > 0 && wi + 1 < kND) ? d[wi + 1] : 0u;
                seg[i] = (pbit == 0) ? lo : __funnelshift_r(lo, hi, pbit);
            }
            constexpr int cb_w  = kCB >> 5;
            constexpr int cb_sh = kCB & 31;
            uint32_t carry = cont[e];
            if constexpr (cb_sh == 0) {
                if constexpr (cb_w < kNW) seg[cb_w] = carry;
            } else {
                constexpr uint32_t mask_lo = (1u << cb_sh) - 1u;
                seg[cb_w] = (seg[cb_w] & mask_lo) | (carry << cb_sh);
                if constexpr (cb_w + 1 < kNW) seg[cb_w + 1] = carry >> (32 - cb_sh);
            }
#pragma unroll
            for (int i = 0; i < kNW; ++i) cw[e][i] = seg[i];
            if constexpr (kNW > 1) {
#pragma unroll
                for (int i = 0; i < kNW - 1; ++i)
                    mw[e][i] = __funnelshift_r(seg[i], seg[i + 1], 16);
            }
        }
    }

    __device__ __forceinline__ uint32_t state_at(int e, int q) const {
        const int bit = q * B;
        const int wi  = bit >> 5;
        const int s   = bit & 31;
        uint32_t st;
        if (s + L <= 32) {
            st = cw[e][wi] >> s;
        } else if constexpr (kNW > 1) {
            st = (s >= 16) ? (mw[e][wi] >> (s - 16))
                           : __funnelshift_r(cw[e][wi], cw[e][wi + 1], s);
        } else {
            st = cw[e][wi] >> s;
        }
        return st & kLMask;
    }
};

}  /* namespace bw_iqr_dev */
