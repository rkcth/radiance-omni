/* bw_kv_i4r.cuh -- Clean-room NVIDIA Ada (sm_89) & Blackwell (sm_120) CUDA codec for
 * Hadamard-rotated low-bit KV caches (`i4r` = 4-bit, `i6r` = 6-bit, and OMNI-ONLY `i6-4r` =
 * asymmetric 6-bit K / 4-bit V) across HD in {32, 64, 128, 256, 512}.
 *
 * Bit-exact transcription of abi/rad_kv_i4r.h:
 *   - Normative forward transform:  y = (H_d (D_d x)) * wht_norm    (sign flip -> FWHT -> * nrm)
 *   - Normative inverse transform:  x = D_d ((H_d y) * wht_norm)    (FWHT -> * nrm -> sign flip)
 *   - wht_norm = rad_kv_i4r_norm(HD) is ALWAYS passed from host (never device rsqrtf).
 *   - 16-candidate midrise MSE scale search uses #pragma unroll 1, explicit __fmul_rn,
 *     __fdiv_rn(1.0f, s), fmaf(q + 0.5f, s, -v[j]), fmaf(d, d, e), and 5-step XOR warp
 *     reduction (1, 2, 4, 8, 16) for 0.000 byte-exact parity with rad_kvr_quant.
 *   - STRICT 4-BYTE ALIGNMENT (NO uint2!): rad_kvr_row_bytes_kv(HD, k_bits, v_bits) % 8 == 4
 *     for ALL HD >= 32 and (k_bits, v_bits) in {(4,4), (6,6), (6,4)}, so odd token slots sit
 *     at addr % 8 == 4. At VPL == 16 (HD == 512), low-nibble loads/stores ALWAYS use two 4-byte
 *     uint32_t accesses.
 *   - OMNI-ONLY — DO NOT UPSTREAM (`RAD_I6_4R`, K_BITS=6, V_BITS=4):
 *       [0, HD/2)            K lo4
 *       [HD/2, HD)           V lo4
 *       [HD, HD + HD/4)      K hi2 (NO V hi2 plane!)
 *       [5*HD/4, 5*HD/4 + 4) K f16 scale, V f16 scale  (row_bytes = 5*HD/4 + 4)
 *   - Zero-scale rows decode to exact 0.0f / bf16(0.0f) (never +0.5f * 0 or Inf * 0 NaN).
 */
#pragma once

#include "bw_common.cuh"
#include "rad_kv_i4r.h"

#include <cstdint>

namespace bw_kvr {

/* Exact copy of abi/rad_kv_i4r.h RAD_KV_I4R_SIGNS[16] in constant memory (0 B local mem). */
static __device__ __constant__ uint32_t kKvrSigns[16] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
    0xe092ee23u, 0xb5dffac3u, 0x9c27b8fbu, 0xe2aba263u,
    0x6623ebc2u, 0x97c09972u, 0x4c5032b8u, 0x830307c7u
};

constexpr int kCands = 16;

template <int BITS>
__device__ __forceinline__ float cand(int j) {
    if constexpr (BITS == 6) return __fdiv_rn(static_cast<float>(128 - j), 4032.0f);
    else                     return __fdiv_rn(static_cast<float>(32 - j), 240.0f);
}

template <int BITS> constexpr float kSmax = (BITS == 6) ? 2048.0f : 8192.0f;
template <int BITS> constexpr float kCmin = (BITS == 6) ? -32.0f : -8.0f;
template <int BITS> constexpr float kCmax = (BITS == 6) ? 31.0f : 7.0f;

__device__ __forceinline__ uint32_t sign_bits(int e0, int n) {
    const uint32_t w = kKvrSigns[e0 >> 5] >> (e0 & 31);
    return (n >= 32) ? w : (w & ((1u << n) - 1u));
}

template <int VPL>
__device__ __forceinline__ void flip(float (&v)[VPL], uint32_t bits) {
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        v[j] = __uint_as_float(__float_as_uint(v[j]) ^ (((bits >> j) & 1u) << 31));
    }
}

__device__ __forceinline__ constexpr int hi_bit(int e) {
    return 8 * ((e & 7) >> 1) + 4 * ((e >> 3) & 1) + 2 * (e & 1);
}

template <int VPL, int H>
__device__ __forceinline__ void fwht_stage(float (&v)[VPL]) {
#pragma unroll
    for (int i = 0; i < VPL; i += 2 * H) {
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float a = v[i + j];
            const float b = v[i + j + H];
            v[i + j]     = __fadd_rn(a, b);
            v[i + j + H] = __fsub_rn(a, b);
        }
    }
}

/* Unnormalized Sylvester Walsh-Hadamard transform over HD in {32, 64, 128, 256, 512},
 * lane l holding contiguous elements l*VPL .. l*VPL + VPL - 1 (VPL = HD / 32).
 * Stages execute strictly by ascending stride (matching rad_kv_i4r_wht).
 * Compile-time H stages ensure every v[idx] is a constant index (0 B stack frame on sm_89!). */
template <int HD>
__device__ __forceinline__ void fwht(float (&v)[HD / 32], int lane) {
    static_assert(HD == 32 || HD == 64 || HD == 128 || HD == 256 || HD == 512,
                  "HD must be a power of 2 in [32, 512]");
    constexpr int VPL = HD / 32;

    if constexpr (VPL >= 2)  fwht_stage<VPL, 1>(v);
    if constexpr (VPL >= 4)  fwht_stage<VPL, 2>(v);
    if constexpr (VPL >= 8)  fwht_stage<VPL, 4>(v);
    if constexpr (VPL >= 16) fwht_stage<VPL, 8>(v);

#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool is_hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = is_hi ? __fsub_rn(p, v[j]) : __fadd_rn(v[j], p);
        }
    }
}

/* Normative forward transform: y = R x = (H_d (D_d x)) * wht_norm. */
template <int HD>
__device__ __forceinline__ void fwd(float (&v)[HD / 32], int lane, float wht_norm, int rot) {
    constexpr int VPL = HD / 32;
    if (!rot) return;
    flip<VPL>(v, sign_bits(lane * VPL, VPL));
    fwht<HD>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = __fmul_rn(v[j], wht_norm);
}

/* Normative inverse transform: x = R^T y = D_d ((H_d y) * wht_norm). */
template <int HD>
__device__ __forceinline__ void inv(float (&v)[HD / 32], int lane, float wht_norm, int rot) {
    constexpr int VPL = HD / 32;
    if (!rot) return;
    fwht<HD>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = __fmul_rn(v[j], wht_norm);
    flip<VPL>(v, sign_bits(lane * VPL, VPL));
}

/* Bit-exact transcription of rad_kvr_quant (abi/rad_kv_i4r.h) over one warp.
 * Every lane in the warp must call this uniformly. */
template <int HD, int BITS>
__device__ __forceinline__ uint16_t quant(float (&v)[HD / 32], int lane, float wht_norm, int rot,
                                          uint32_t& lo0_out, uint32_t& lo1_out, uint32_t& hi_out) {
    static_assert(HD == 32 || HD == 64 || HD == 128 || HD == 256 || HD == 512,
                  "HD must be a power of 2 in [32, 512]");
    static_assert(BITS == 4 || BITS == 6, "BITS must be 4 or 6");
    constexpr int VPL = HD / 32;

    if (rot) fwd<HD>(v, lane, wht_norm, 1);

    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < VPL; ++j) am = fmaxf(am, fabsf(v[j]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));

    float best_s = 0.0f;
    float best_e = 0.0f;
    uint16_t best_h = 0u;

#pragma unroll 1
    for (int c = 0; c < kCands; ++c) {
        float sf = __fmul_rn(am, cand<BITS>(c));
        if (sf > kSmax<BITS>) sf = kSmax<BITS>;
        const uint16_t sh = bw::f32_to_f16(sf);
        const float s   = bw::f16_to_f32(sh);
        const float inv = (s > 0.0f) ? __fdiv_rn(1.0f, s) : 0.0f;
        float e = 0.0f;
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            float d = -v[j];
            if (s > 0.0f) {
                float qf = floorf(__fmul_rn(v[j], inv));
                if (!(qf == qf)) {
                    qf = 0.0f;
                } else {
                    if (qf < kCmin<BITS>) qf = kCmin<BITS>;
                    if (qf > kCmax<BITS>) qf = kCmax<BITS>;
                }
                d = fmaf(__fadd_rn(qf, 0.5f), s, -v[j]);
            }
            e = fmaf(d, d, e);
        }
        e = __fadd_rn(e, __shfl_xor_sync(0xffffffffu, e, 1));
        e = __fadd_rn(e, __shfl_xor_sync(0xffffffffu, e, 2));
        e = __fadd_rn(e, __shfl_xor_sync(0xffffffffu, e, 4));
        e = __fadd_rn(e, __shfl_xor_sync(0xffffffffu, e, 8));
        e = __fadd_rn(e, __shfl_xor_sync(0xffffffffu, e, 16));
        if (c == 0 || e < best_e) {
            best_e = e;
            best_s = s;
            best_h = sh;
        }
    }

    const float inv = (best_s > 0.0f) ? __fdiv_rn(1.0f, best_s) : 0.0f;
    uint32_t w0 = 0u, w1 = 0u, wh = 0u;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        int q = 0;
        if (best_s > 0.0f) {
            float qf = floorf(__fmul_rn(v[j], inv));
            if (qf == qf) {
                if (qf < kCmin<BITS>) qf = kCmin<BITS>;
                if (qf > kCmax<BITS>) qf = kCmax<BITS>;
                q = static_cast<int>(qf);
            }
        }
        if constexpr (VPL == 16) {
            if (j < 8) w0 |= (static_cast<uint32_t>(q) & 15u) << (4 * j);
            else       w1 |= (static_cast<uint32_t>(q) & 15u) << (4 * (j - 8));
        } else {
            w0 |= (static_cast<uint32_t>(q) & 15u) << (4 * j);
        }
        if constexpr (BITS == 6) {
            wh |= ((static_cast<uint32_t>(q) >> 4) & 3u) << hi_bit((lane * VPL + j) & 15);
        }
    }
    lo0_out = w0;
    lo1_out = w1;
    hi_out  = wh;
    return best_h;
}

/* Write pre-quantized packed nibbles, optional 6-bit high-pair words, and f16 scale into
 * a single 4-byte-aligned token row `row_ptr` (NEVER uint2!). All warp shuffles are completed
 * before calling this helper so dual-destination streamed stores stay 100% warp-uniform.
 * Supports both symmetric (K_BITS == V_BITS) and OMNI-ONLY asymmetric (K_BITS=6, V_BITS=4):
 * V in i6-4r has BITS == 4 so NO V high-pair plane is ever touched, and scales sit at
 * HD * (K_BITS + V_BITS) / 8 + 2 * HALF. */
template <int K_BITS, int V_BITS>
inline constexpr bool kValidLayout =
    (K_BITS == 4 && V_BITS == 4) || (K_BITS == 6 && V_BITS == 6)
#ifdef RAD_OMNI_ONLY
    || (K_BITS == 6 && V_BITS == 4)
#endif
    ;

template <int HD, int K_BITS, int V_BITS, int HALF>
__device__ __forceinline__ void write_packed_head_kv(uint32_t lo0, uint32_t lo1, uint32_t pair_b,
                                                     uint32_t wh, uint16_t sc, int lane,
                                                     uint8_t* row_ptr) {
    static_assert(HALF == 0 || HALF == 1, "HALF must be 0 (K) or 1 (V)");
    static_assert(kValidLayout<K_BITS, V_BITS>, "Unsupported (K_BITS, V_BITS) rotated KV layout");
    constexpr int VPL  = HD / 32;
    constexpr int BITS = (HALF == 0) ? K_BITS : V_BITS;
    uint8_t* lo_plane = row_ptr + static_cast<size_t>(HALF) * (HD / 2);
    if constexpr (VPL == 16) {
        /* STRICT 4-BYTE ALIGNMENT (NO uint2!): odd slots sit at addr % 8 == 4. */
        uint32_t* p32 = reinterpret_cast<uint32_t*>(lo_plane + static_cast<size_t>(lane) * 8);
        p32[0] = lo0;
        p32[1] = lo1;
    } else if constexpr (VPL == 8) {
        *reinterpret_cast<uint32_t*>(lo_plane + static_cast<size_t>(lane) * 4) = lo0;
    } else if constexpr (VPL == 4) {
        *reinterpret_cast<uint16_t*>(lo_plane + static_cast<size_t>(lane) * 2) = static_cast<uint16_t>(lo0);
    } else if constexpr (VPL == 2) {
        lo_plane[lane] = static_cast<uint8_t>(lo0);
    } else { /* VPL == 1 (HD == 32): even lane writes combined nibble pair */
        if ((lane & 1) == 0) {
            lo_plane[lane >> 1] = static_cast<uint8_t>(pair_b);
        }
    }

    if constexpr (BITS == 6) {
        constexpr int G = 16 / VPL;
        if ((lane & (G - 1)) == 0) {
            constexpr size_t HI_OFF = (HALF == 0)
                ? static_cast<size_t>(HD)
                : (static_cast<size_t>(HD) + (K_BITS == 6 ? static_cast<size_t>(HD) / 4 : 0));
            uint8_t* hi_plane = row_ptr + HI_OFF;
            *reinterpret_cast<uint32_t*>(hi_plane + static_cast<size_t>(lane / G) * 4) = wh;
        }
    }

    if (lane == 0) {
        constexpr size_t SOFF = static_cast<size_t>(HD) * (K_BITS + V_BITS) / 8;
        row_ptr[SOFF + 2 * HALF]     = static_cast<uint8_t>(sc & 0xFFu);
        row_ptr[SOFF + 2 * HALF + 1] = static_cast<uint8_t>(sc >> 8);
    }
}

/* Store one compile-time head half (HALF 0 = K, 1 = V) into token row `row_ptr` and optionally
 * a second destination `row_ptr2` (for streamed KV: host mirror always + resident ring slot).
 * Strictly 4-byte aligned (NEVER uint2!). */
template <int HD, int K_BITS, int V_BITS, int HALF>
__device__ __forceinline__ void store_head_kv(float (&v)[HD / 32], int lane,
                                              float wht_norm, int rot, uint8_t* row_ptr,
                                              uint8_t* row_ptr2 = nullptr) {
    static_assert(HALF == 0 || HALF == 1, "HALF must be 0 (K) or 1 (V)");
    constexpr int VPL  = HD / 32;
    constexpr int BITS = (HALF == 0) ? K_BITS : V_BITS;
    uint32_t lo0 = 0u, lo1 = 0u, wh = 0u;
    const uint16_t sc = quant<HD, BITS>(v, lane, wht_norm, rot, lo0, lo1, wh);

    uint32_t pair_b = 0u;
    if constexpr (VPL == 1) {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, lo0, 1);
        pair_b = (lo0 & 15u) | ((peer & 15u) << 4);
    }

    if constexpr (BITS == 6) {
        constexpr int G = 16 / VPL;
        if constexpr (G >= 2)  wh |= __shfl_xor_sync(0xffffffffu, wh, 1);
        if constexpr (G >= 4)  wh |= __shfl_xor_sync(0xffffffffu, wh, 2);
        if constexpr (G >= 8)  wh |= __shfl_xor_sync(0xffffffffu, wh, 4);
        if constexpr (G >= 16) wh |= __shfl_xor_sync(0xffffffffu, wh, 8);
    }

    write_packed_head_kv<HD, K_BITS, V_BITS, HALF>(lo0, lo1, pair_b, wh, sc, lane, row_ptr);
    if (row_ptr2) {
        write_packed_head_kv<HD, K_BITS, V_BITS, HALF>(lo0, lo1, pair_b, wh, sc, lane, row_ptr2);
    }
}

/* Symmetric convenience wrapper (runtime `half` for K_BITS == V_BITS). */
template <int HD, int BITS>
__device__ __forceinline__ void store_head(float (&v)[HD / 32], int lane, int half,
                                           float wht_norm, int rot, uint8_t* row_ptr,
                                           uint8_t* row_ptr2 = nullptr) {
    if (half == 0) store_head_kv<HD, BITS, BITS, 0>(v, lane, wht_norm, rot, row_ptr, row_ptr2);
    else           store_head_kv<HD, BITS, BITS, 1>(v, lane, wht_norm, rot, row_ptr, row_ptr2);
}

template <int HD, int K_BITS, int V_BITS, int HALF>
__device__ __forceinline__ float load_scale_kv(const uint8_t* row_ptr) {
    static_assert(HALF == 0 || HALF == 1, "HALF must be 0 (K) or 1 (V)");
    static_assert(kValidLayout<K_BITS, V_BITS>, "Unsupported (K_BITS, V_BITS) rotated KV layout");
    constexpr size_t SOFF = static_cast<size_t>(HD) * (K_BITS + V_BITS) / 8;
    const uint8_t* sp = row_ptr + SOFF + 2 * HALF;
    const uint16_t hs = static_cast<uint16_t>(sp[0]) | (static_cast<uint16_t>(sp[1]) << 8);
    return bw::f16_to_f32(hs);
}

template <int HD, int BITS>
__device__ __forceinline__ float load_scale(const uint8_t* row_ptr, int half) {
    return (half == 0) ? load_scale_kv<HD, BITS, BITS, 0>(row_ptr)
                       : load_scale_kv<HD, BITS, BITS, 1>(row_ptr);
}

/* Unpack lane's VPL contiguous elements in the rotated basis:
 *   - scale == 0.0f -> exact 0.0f for all VPL lanes
 *   - else          -> __fmul_rn(static_cast<float>(c) + 0.5f, scale) (1 FMUL!)
 * Supports symmetric (4,4)/(6,6) and OMNI-ONLY asymmetric (6,4): V in i6-4r has BITS==4 and
 * NEVER reads a high-pair plane; scale offset is HD * (K_BITS + V_BITS) / 8 + 2 * HALF.
 * STRICT 4-BYTE ALIGNMENT (NO uint2!). */
template <int HD, int K_BITS, int V_BITS, int HALF>
__device__ __forceinline__ void unpack_lane_kv(const uint8_t* row_ptr, int lane,
                                               float (&out)[HD / 32]) {
    static_assert(HALF == 0 || HALF == 1, "HALF must be 0 (K) or 1 (V)");
    static_assert(kValidLayout<K_BITS, V_BITS>, "Unsupported (K_BITS, V_BITS) rotated KV layout");
    constexpr int VPL  = HD / 32;
    constexpr int BITS = (HALF == 0) ? K_BITS : V_BITS;
    const float scale = load_scale_kv<HD, K_BITS, V_BITS, HALF>(row_ptr);
    if (scale == 0.0f) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) out[j] = 0.0f;
        return;
    }

    const uint8_t* lo_plane = row_ptr + static_cast<size_t>(HALF) * (HD / 2);
    uint32_t lo0 = 0u, lo1 = 0u;
    if constexpr (VPL == 16) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(lo_plane + static_cast<size_t>(lane) * 8);
        lo0 = p32[0];
        lo1 = p32[1];
    } else if constexpr (VPL == 8) {
        lo0 = *reinterpret_cast<const uint32_t*>(lo_plane + static_cast<size_t>(lane) * 4);
    } else if constexpr (VPL == 4) {
        lo0 = *reinterpret_cast<const uint16_t*>(lo_plane + static_cast<size_t>(lane) * 2);
    } else if constexpr (VPL == 2) {
        lo0 = lo_plane[lane];
    } else { /* VPL == 1 */
        lo0 = (lo_plane[lane >> 1] >> ((lane & 1) * 4)) & 15u;
    }

    uint32_t hb = 0u;
    if constexpr (BITS == 6) {
        constexpr size_t HI_OFF = (HALF == 0)
            ? static_cast<size_t>(HD)
            : (static_cast<size_t>(HD) + (K_BITS == 6 ? static_cast<size_t>(HD) / 4 : 0));
        const uint8_t* hi_plane = row_ptr + HI_OFF;
        const int chunk = (lane * VPL) >> 4;
        hb = *reinterpret_cast<const uint32_t*>(hi_plane + static_cast<size_t>(chunk) * 4);
    }

#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        uint32_t u = 0u;
        if constexpr (VPL == 16) {
            u = (j < 8) ? ((lo0 >> (4 * j)) & 15u) : ((lo1 >> (4 * (j - 8))) & 15u);
        } else {
            u = (lo0 >> (4 * j)) & 15u;
        }
        int c = 0;
        if constexpr (BITS == 6) {
            const int e = (lane * VPL + j) & 15;
            u |= ((hb >> hi_bit(e)) & 3u) << 4;
            c = (u >= 32u) ? (static_cast<int>(u) - 64) : static_cast<int>(u);
        } else {
            c = (u >= 8u) ? (static_cast<int>(u) - 16) : static_cast<int>(u);
        }
        out[j] = __fmul_rn(static_cast<float>(c) + 0.5f, scale);
    }
}

template <int HD, int BITS>
__device__ __forceinline__ void unpack_lane(const uint8_t* row_ptr, int half, int lane,
                                            float (&out)[HD / 32]) {
    if (half == 0) unpack_lane_kv<HD, BITS, BITS, 0>(row_ptr, lane, out);
    else           unpack_lane_kv<HD, BITS, BITS, 1>(row_ptr, lane, out);
}

/* Unpack lane's VPL unscaled BF16 midrise levels for Tensor-Core FA2 SMEM loading:
 *   - scale == 0.0f -> exact bf16(0.0f) (0u) for all VPL lanes
 *   - else          -> exact bf16(c + 0.5f) (100% lossless in BF16 for c in [-32, 31]!)
 * Supports symmetric (4,4)/(6,6) and OMNI-ONLY asymmetric (6,4): V in i6-4r reads ONLY V_lo.
 * STRICT 4-BYTE ALIGNMENT (NO uint2!). */
template <int HD, int K_BITS, int V_BITS, int HALF>
__device__ __forceinline__ void unpack_lane_bf16_unscaled_kv(const uint8_t* row_ptr, int lane,
                                                             float scale,
                                                             uint16_t (&out)[HD / 32]) {
    static_assert(HALF == 0 || HALF == 1, "HALF must be 0 (K) or 1 (V)");
    static_assert(kValidLayout<K_BITS, V_BITS>, "Unsupported (K_BITS, V_BITS) rotated KV layout");
    constexpr int VPL  = HD / 32;
    constexpr int BITS = (HALF == 0) ? K_BITS : V_BITS;
    if (scale == 0.0f) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) out[j] = 0u;
        return;
    }

    const uint8_t* lo_plane = row_ptr + static_cast<size_t>(HALF) * (HD / 2);
    uint32_t lo0 = 0u, lo1 = 0u;
    if constexpr (VPL == 16) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(lo_plane + static_cast<size_t>(lane) * 8);
        lo0 = p32[0];
        lo1 = p32[1];
    } else if constexpr (VPL == 8) {
        lo0 = *reinterpret_cast<const uint32_t*>(lo_plane + static_cast<size_t>(lane) * 4);
    } else if constexpr (VPL == 4) {
        lo0 = *reinterpret_cast<const uint16_t*>(lo_plane + static_cast<size_t>(lane) * 2);
    } else if constexpr (VPL == 2) {
        lo0 = lo_plane[lane];
    } else { /* VPL == 1 */
        lo0 = (lo_plane[lane >> 1] >> ((lane & 1) * 4)) & 15u;
    }

    uint32_t hb = 0u;
    if constexpr (BITS == 6) {
        constexpr size_t HI_OFF = (HALF == 0)
            ? static_cast<size_t>(HD)
            : (static_cast<size_t>(HD) + (K_BITS == 6 ? static_cast<size_t>(HD) / 4 : 0));
        const uint8_t* hi_plane = row_ptr + HI_OFF;
        const int chunk = (lane * VPL) >> 4;
        hb = *reinterpret_cast<const uint32_t*>(hi_plane + static_cast<size_t>(chunk) * 4);
    }

#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        uint32_t u = 0u;
        if constexpr (VPL == 16) {
            u = (j < 8) ? ((lo0 >> (4 * j)) & 15u) : ((lo1 >> (4 * (j - 8))) & 15u);
        } else {
            u = (lo0 >> (4 * j)) & 15u;
        }
        int c = 0;
        if constexpr (BITS == 6) {
            const int e = (lane * VPL + j) & 15;
            u |= ((hb >> hi_bit(e)) & 3u) << 4;
            c = (u >= 32u) ? (static_cast<int>(u) - 64) : static_cast<int>(u);
        } else {
            c = (u >= 8u) ? (static_cast<int>(u) - 16) : static_cast<int>(u);
        }
        out[j] = bw::f32_to_bf16(static_cast<float>(c) + 0.5f);
    }
}

template <int HD, int BITS>
__device__ __forceinline__ void unpack_lane_bf16_unscaled(const uint8_t* row_ptr, int half,
                                                          int lane, float scale,
                                                          uint16_t (&out)[HD / 32]) {
    if (half == 0) unpack_lane_bf16_unscaled_kv<HD, BITS, BITS, 0>(row_ptr, lane, scale, out);
    else           unpack_lane_bf16_unscaled_kv<HD, BITS, BITS, 1>(row_ptr, lane, scale, out);
}

}  /* namespace bw_kvr */
