// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from turboderp/exllamav3 specification (MIT, clean-room CUDA transcription).
/* bw_ktqi_moe.cu -- Clean-room NVIDIA Blackwell (sm_120) CUDA kernels for EXL3 / KTQ Phase 2
 * MoE & Quantized Embedding ops:
 *   1. Routed MoE (`moe_ktq_gate_up`, `moe_ktq_down`, `moe_ktq_up`,
 *                  `moe_ktq_gate_up_mod4`, `moe_ktq_down_mod4`, `moe_ktq_down_gather`):
 *        - bw_ktqi_moe_units_kernel       (builds unit table from expert_offset; zeroes trailing
 *                                          rows [off[n_expert], T) or acc_i32 + ovf_cnt for dng)
 *        - bw_ktqi_moe_prep_f16_kernel    (rotates sorted rows x * suh[/suh1] -> FWHT-128 -> f16)
 *        - bw_ktqi_moe_prep_a8_kernel     (opt-in BW_KTQI_MOE_MODE=i8: rotates + a8g128 quant)
 *        - bw_ktqi_moe_f16_gemv_kernel    (decode fast path nrows <= 4, 100% lossless FP16)
 *        - bw_ktqi_moe_f16_hmma_kernel    (verify/prefill FP16 Tensor Core m16n8k16 HMMA, lossless)
 *        - bw_ktqi_moe_i8_imma_kernel     (opt-in BW_KTQI_MOE_MODE=i8: m16n8k32 INT8 IMMA prefill)
 *        - bw_ktqi_moe_dng_finalize_kernel(deterministic fixed-point int32 + ovf gather + shared + HC)
 *   2. Quantized Token Embeddings (`embed_ktqi`, `embed_tq`):
 *        - bw_embed_ktqi_cols_kernel      (M <= 64, 1 CTA per (token, 128 cols), bit-exact oracle)
 *        - bw_embed_ktqi_rows_kernel      (M > 64, dedup first occurrence per unique token id)
 *        - bw_embed_ktqi_copy_kernel      (M > 64, copies repeated token rows from first occurrence)
 *        - bw_embed_tq_kernel             (1..8 bit affine fwht128 table gather, bit-exact oracle)
 *
 * 100% CUDA-Graph safe (zero dynamic allocations, zero host syncs, all scratch via RadArgs::scratch).
 */
#include "bw_common.cuh"
#include "bw_iqr_common.cuh"
#include "bw_ktqi_moe.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr float kKtqiRS  = 0.08838834764831845f; /* 1 / sqrt(128) */
constexpr float kKtqiHad = 0.08838834764831844055f;

inline bool mul_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a > 0 && b > INT64_MAX / a) return false;
    *out = a * b;
    return true;
}

/* Optional opt-in IMMA mode (No-Lossy-Defaults: default is lossless FP16 GEMV + FP16 HMMA;
 * set BW_KTQI_MOE_MODE=i8 to opt into a8g128 IMMA prefill).
 * Cached once in production (zero hot-path getenv overhead); dynamic re-read is enabled only
 * when BW_SELFTEST_DYNAMIC_ENV is set at process startup by bw_selftest. */
inline bool bw_ktqi_moe_want_i8() {
    static const bool s_dyn = (std::getenv("BW_SELFTEST_DYNAMIC_ENV") != nullptr);
    if (s_dyn) {
        const char* v = std::getenv("BW_KTQI_MOE_MODE");
        return v && std::strcmp(v, "i8") == 0;
    }
    static const int s_i8 = []() -> int {
        const char* v = std::getenv("BW_KTQI_MOE_MODE");
        return (v && std::strcmp(v, "i8") == 0) ? 1 : 0;
    }();
    return s_i8 != 0;
}

/* ================================================================== device primitives */

__device__ __forceinline__ void bw_mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t bw_ktqi_decode_pos_hash(const uint32_t* __restrict__ words,
                                                            int m, int pos) {
    const int ka  = m >> 4;
    const int nex = m & 15;
    const int nw  = m >> 1;
    const int R   = nw << 5;
    const int q   = pos >> 4;
    const int j   = pos & 15;
    const int ex0 = (j * nex) >> 4;
    const int ex1 = ((j + 1) * nex) >> 4;
    const int d   = ka + (ex1 - ex0);
    const int S   = q * m + (j + 1) * ka + ex1;
    const int start = (S >= 16) ? (S - 16) : (S - 16 + R);
    const int wi    = start >> 5;
    const int o     = start & 31;
    const int wi1   = (wi + 1 < nw) ? (wi + 1) : 0;
    const uint64_t w2 = (static_cast<uint64_t>(words[wi]) << 32) | static_cast<uint64_t>(words[wi1]);
    uint32_t st = static_cast<uint32_t>((w2 >> (48 - o)) & 0xFFFFu);
    if (d == 0) st ^= (0x9E37u * static_cast<uint32_t>(j + 1)) & 0xFFFFu;
    return (st * 0xD0474Bu + 0x2545F491u) & 0x3F3F3F3Fu;
}

__device__ __forceinline__ int32_t bw_ktqi_hash_to_q(uint32_t h) {
    return bw_iqr_dev::dp4a_u32_s32(h, 0x01010101, -126);
}

__device__ __forceinline__ uint32_t bw_ktqi_mad_bytesum(uint32_t state) {
    const uint32_t h = (state * 0xD0474Bu + 0x2545F491u) & 0x3F3F3F3Fu;
    return static_cast<uint32_t>(bw_iqr_dev::dp4a_u32_s32(h, 0x01010101, 0));
}

__device__ __forceinline__ int bw_ktqi_tile_pos(int r, int c) {
    const int lane = 4 * (c & 7) + ((r & 7) >> 1);
    const int j    = 4 * (c >> 3) + ((r & 1) | ((r >> 3) << 1));
    return 8 * lane + j;
}

__device__ __forceinline__ void bw_ktqi_fwht128_warp(float v[4], int lane) {
    {
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[1] = a1 + a3;
        v[2] = a0 - a2; v[3] = a1 - a3;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float p = __shfl_xor_sync(0xffffffffu, v[e], mask);
            v[e] = hi ? (p - v[e]) : (v[e] + p);
        }
    }
}

__device__ __forceinline__ void bw_ktqi_rotate128_warp(const uint16_t xraw[4], bool x_bf16,
                                                       const uint16_t sraw[4], int lane,
                                                       float out_f32[4], uint16_t out_f16[4]) {
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float xv = x_bf16 ? bw::bf16_to_f32(xraw[e]) : bw::f16_to_f32(xraw[e]);
        const float sv = bw::f16_to_f32(sraw[e]);
        v[e] = bw::f16_to_f32(bw::f32_to_f16(xv * sv));
    }
    bw_ktqi_fwht128_warp(v, lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint16_t h = __half_as_ushort(__double2half(static_cast<double>(v[e]) * static_cast<double>(kKtqiRS)));
        out_f16[e] = h;
        out_f32[e] = bw::f16_to_f32(h);
    }
}

__device__ __forceinline__ int8_t bw_ktqi_a8_q(float v, float inv) {
    const float s = v * inv;
    if (isnan(s)) return 0;
    const float r = rintf(s);
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(r);
}

__device__ __forceinline__ void bw_ktqi_a8_scale_inv(float amax, float* sc, float* inv) {
    if (!(amax > 0.0f)) {
        *sc  = 0.0f;
        *inv = 0.0f;
        return;
    }
    *sc  = amax / 127.0f;
    *inv = 127.0f / amax;
}

__device__ __forceinline__ void bw_ktqi_decode_strip_f16(
    const uint32_t* __restrict__ tiles, int64_t nt_stride, int64_t tn, int64_t kb, int m,
    uint32_t* __restrict__ w_smem, uint16_t (*dst_f16)[132], int lane) {
    const int nw     = m >> 1;
    const int col_lo = lane >> 2;
    const int r_grp  = lane & 3;
    const int r_off[4] = { 2 * r_grp, 2 * r_grp + 1, 2 * r_grp + 8, 2 * r_grp + 9 };
    const float step = bw::f16_to_f32(kKtqiMadStepF16);
    for (int u = 0; u < 8; ++u) {
        const int64_t tk = kb * 8 + u;
        const uint32_t* tptr = tiles + (tk * nt_stride + tn) * nw;
        for (int w = lane; w < nw; w += 32) w_smem[w] = tptr[w];
        __syncwarp();
        const int k0 = u * 16;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t h0 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + e);
            const uint32_t h1 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + 4 + e);
            dst_f16[col_lo][k0 + r_off[e]]     = bw::f32_to_f16(__fmul_rn(static_cast<float>(bw_ktqi_hash_to_q(h0)), step));
            dst_f16[col_lo + 8][k0 + r_off[e]] = bw::f32_to_f16(__fmul_rn(static_cast<float>(bw_ktqi_hash_to_q(h1)), step));
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void bw_ktqi_decode_strip_i8(
    const uint32_t* __restrict__ tiles, int64_t nt_stride, int64_t tn, int64_t kb, int m,
    uint32_t* __restrict__ w_smem, int8_t (*dst_i8)[136], int lane) {
    const int nw     = m >> 1;
    const int col_lo = lane >> 2;
    const int r_grp  = lane & 3;
    const int r_off[4] = { 2 * r_grp, 2 * r_grp + 1, 2 * r_grp + 8, 2 * r_grp + 9 };
    for (int u = 0; u < 8; ++u) {
        const int64_t tk = kb * 8 + u;
        const uint32_t* tptr = tiles + (tk * nt_stride + tn) * nw;
        for (int w = lane; w < nw; w += 32) w_smem[w] = tptr[w];
        __syncwarp();
        const int k0 = u * 16;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t h0 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + e);
            const uint32_t h1 = bw_ktqi_decode_pos_hash(w_smem, m, lane * 8 + 4 + e);
            dst_i8[col_lo][k0 + r_off[e]]     = static_cast<int8_t>(bw_ktqi_hash_to_q(h0));
            dst_i8[col_lo + 8][k0 + r_off[e]] = static_cast<int8_t>(bw_ktqi_hash_to_q(h1));
        }
        __syncwarp();
    }
}

__device__ __forceinline__ float bw_moe_silu(float g) {
    return g * (1.0f / (1.0f + expf(-g)));
}

__device__ __forceinline__ float bw_moe_gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

__device__ __forceinline__ float bw_moe_relu2_clamped(float v0, float limit) {
    float rv = v0 > 0.0f ? v0 : 0.0f;
    if (limit > 0.0f) {
        const float tv = limit * tanhf(rv / limit);
        rv = bw::bf16_to_f32(bw::f32_to_bf16(tv));
    }
    return rv * rv;
}

/* ================================================================== MoE device structs */

struct BwKtqiMoeCls {
    const void* rec;
    const void* suh;
    const void* suh1;
    const void* svh;
    const void* dn_suh;
    int64_t     rec_s0;    /* byte stride between experts (0 => pointer table) */
    int64_t     suh_s0;
    int64_t     suh1_s0;
    int64_t     svh_s0;
    int64_t     dn_suh_s0;
    int32_t     N;
    int32_t     K;
};
static_assert(sizeof(BwKtqiMoeCls) == 5 * sizeof(void*) + 5 * sizeof(int64_t) + 2 * sizeof(int32_t),
              "BwKtqiMoeCls must have zero implicit padding for CUDA Graph tape_diff");

struct BwKtqiMoeOvf {
    int32_t tok;
    int32_t col;
    float   val;
};
static_assert(sizeof(BwKtqiMoeOvf) == 12, "BwKtqiMoeOvf must be tightly packed 12 bytes");

struct BwKtqiMoeArgs {
    BwKtqiMoeCls cls[4];
    const void*     x;
    void*           y;
    void*           xr;          /* rotated f16 or a8g128 scratch (or h in-place when !rot) */
    const int32_t*  sorted;
    const int32_t*  off;
    int32_t*        units;
    const void*     ew;          /* down_gather: [M, top_k] f32/bf16 */
    int32_t*        acc_i32;     /* down_gather: [M, N] int32 */
    void*           ovf;         /* down_gather: 256-B header (u32 count) + BwKtqiMoeOvf[] */
    int64_t         x_pitch;
    int64_t         y_pitch;
    int64_t         xr_stride;   /* byte stride between rows of xr */
    int64_t         ew_pitch;
    int32_t         T;
    int32_t         M_tok;       /* down_gather token count M (or xrows for tok_in) */
    int32_t         n_expert;
    int32_t         top_k;
    int32_t         n_class;
    int32_t         y_cols;
    int32_t         K_max;
    int32_t         rw;
    int32_t         max_units;
    int32_t         m;           /* trellis rate m / 16 */
    float           limit;
    uint8_t         op_kind;     /* 0=gate_up, 1=down, 2=up, 3=down_gather */
    uint8_t         x_bf16;
    uint8_t         h_rot;
    uint8_t         rot;         /* 1 if prep kernel ran */
    uint8_t         glu;         /* 0=silu, 1=gelu_tanh */
    uint8_t         ew_f32;
    uint8_t         use_i8;      /* 1 if opt-in a8g128 IMMA mode */
    uint8_t         pad;
    int32_t         pad2;
};
static_assert(sizeof(BwKtqiMoeArgs) ==
                  4 * sizeof(BwKtqiMoeCls) + 9 * sizeof(void*) + 4 * sizeof(int64_t) +
                  11 * sizeof(int32_t) + sizeof(float) + 8,
              "BwKtqiMoeArgs must have zero implicit padding for CUDA Graph tape_diff");

struct BwKtqiMoeFinalizeArgs {
    const int32_t*  acc_i32;
    const void*     ovf;
    const uint16_t* sh;
    const uint16_t* sg;
    uint16_t*       y;
    const uint16_t* inj;
    uint16_t*       hc_h;
    int64_t         sh_pitch;
    int64_t         sg_pitch;
    int64_t         y_pitch;
    int64_t         inj_pitch;
    int64_t         hc_pitch;
    int32_t         M;
    int32_t         N;
    int32_t         hc;
    int32_t         sig;
};

struct BwExpertPlanes {
    const uint32_t* rec;
    const uint16_t* suh;
    const uint16_t* suh1;
    const uint16_t* svh;
    const uint16_t* dn_suh;
    int32_t         N;
    int32_t         K;
};

__device__ __forceinline__ const void* bw_wtab_at(const void* tab, int64_t stride0, int64_t idx) {
    if (!tab) return nullptr;
    if (stride0 == 0) return reinterpret_cast<const void* const*>(tab)[idx];
    return reinterpret_cast<const uint8_t*>(tab) + idx * stride0;
}

__device__ __forceinline__ BwExpertPlanes bw_planes_of(const BwKtqiMoeArgs& a, int32_t e) {
    const int c = (a.n_class == 1) ? 0 : (a.n_class == 2 ? (e & 1) : (e & 3));
    const int64_t j = (a.n_class == 1) ? e : (a.n_class == 2 ? (e >> 1) : (e >> 2));
    const BwKtqiMoeCls& cl = a.cls[c];
    BwExpertPlanes w;
    w.rec    = static_cast<const uint32_t*>(bw_wtab_at(cl.rec, cl.rec_s0, j));
    w.suh    = static_cast<const uint16_t*>(bw_wtab_at(cl.suh, cl.suh_s0, j));
    w.suh1   = static_cast<const uint16_t*>(bw_wtab_at(cl.suh1, cl.suh1_s0, j));
    w.svh    = static_cast<const uint16_t*>(bw_wtab_at(cl.svh, cl.svh_s0, j));
    w.dn_suh = static_cast<const uint16_t*>(bw_wtab_at(cl.dn_suh, cl.dn_suh_s0, j));
    w.N      = cl.N;
    w.K      = cl.K;
    return w;
}

/* ================================================================== 1. Units & zero-tail kernel */

/* Block 0 builds units[] from expert_offset[] (up to rw rows per unit).
 * Blocks 1..N either zero acc_i32 + ovf[0] (for down_gather) OR zero trailing rows [off[ne], T). */
__global__ __launch_bounds__(256, 4) void bw_ktqi_moe_units_kernel(BwKtqiMoeArgs a) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        if (tid == 0) {
            const int32_t ne = a.n_expert;
            const int32_t rw = a.rw;
            int32_t u = 0;
            for (int32_t e = 0; e < ne; ++e) {
                int32_t r0 = a.off[e];
                int32_t r1 = a.off[e + 1];
                if (r0 < 0) r0 = 0;
                if (r1 > a.T) r1 = a.T;
                if (r1 <= r0) continue;
                for (int32_t r = r0; r < r1 && u < a.max_units; r += rw) {
                    const int32_t re = (r + rw < r1) ? (r + rw) : r1;
                    int32_t* dst = a.units + BW_KTQI_MOE_UNIT_HEAD + 4 * u;
                    dst[0] = e;
                    dst[1] = r;
                    dst[2] = re;
                    dst[3] = 0;
                    ++u;
                }
            }
            a.units[0] = u;
            a.units[1] = 0;
            a.units[2] = 0;
            a.units[3] = 0;
            if (a.op_kind == 3 && a.ovf) {
                *reinterpret_cast<uint32_t*>(a.ovf) = 0u;
            }
        }
        return;
    }

    if (a.op_kind == 3) {
        const int64_t total  = static_cast<int64_t>(a.M_tok) * static_cast<int64_t>(a.y_cols);
        const int64_t stride = static_cast<int64_t>(gridDim.x - 1) * 256;
        for (int64_t idx = static_cast<int64_t>(blockIdx.x - 1) * 256 + tid; idx < total; idx += stride) {
            a.acc_i32[idx] = 0;
        }
        return;
    }

    const int32_t o0 = max(0, min(a.off[0], a.T));
    const int32_t o1 = max(o0, min(a.off[a.n_expert], a.T));
    if (o1 >= a.T) return;
    const int lane     = tid & 31;
    const int wid      = tid >> 5;
    const int row_step = static_cast<int>(gridDim.x - 1) * 8;
    for (int row = o1 + (static_cast<int>(blockIdx.x) - 1) * 8 + wid; row < a.T; row += row_step) {
        uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(row) * a.y_pitch;
        for (int c = lane * 4; c < a.y_cols; c += 128) {
            *reinterpret_cast<uint2*>(yr + c) = make_uint2(0u, 0u);
        }
    }
}

/* ================================================================== 2. Prep kernels (f16 & opt-in a8) */

/* Grid (K_max / 128, max_units), Block 256 (8 warps cooperatively rotate rows in unit [r0, r1)). */
__global__ __launch_bounds__(256, 4) void bw_ktqi_moe_prep_f16_kernel(BwKtqiMoeArgs a) {
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (u >= a.units[0]) return;
    const int32_t* un = a.units + BW_KTQI_MOE_UNIT_HEAD + 4 * u;
    const int32_t e   = un[0];
    const int32_t r0  = un[1];
    const int32_t r1  = un[2];
    const BwExpertPlanes w = bw_planes_of(a, e);
    const int64_t kb = static_cast<int64_t>(blockIdx.x);
    if (kb * 128 >= w.K) return;

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t c = kb * 128 + lane * 4;
    const bool tok_in = (a.op_kind == 0 || a.op_kind == 2);
    const bool stacked = (a.op_kind == 0);
    const bool x_bf16 = (a.x_bf16 != 0);

    const uint2 s0v = *reinterpret_cast<const uint2*>(w.suh + c);
    const uint16_t s0[4] = {
        static_cast<uint16_t>(s0v.x & 0xFFFFu), static_cast<uint16_t>(s0v.x >> 16),
        static_cast<uint16_t>(s0v.y & 0xFFFFu), static_cast<uint16_t>(s0v.y >> 16)
    };
    uint16_t s1[4] = { 0, 0, 0, 0 };
    if (stacked) {
        const uint2 s1v = *reinterpret_cast<const uint2*>(w.suh1 + c);
        s1[0] = static_cast<uint16_t>(s1v.x & 0xFFFFu); s1[1] = static_cast<uint16_t>(s1v.x >> 16);
        s1[2] = static_cast<uint16_t>(s1v.y & 0xFFFFu); s1[3] = static_cast<uint16_t>(s1v.y >> 16);
    }

    const int32_t max_src_r = tok_in ? a.M_tok : a.T;
    for (int32_t row = r0 + wid; row < r1; row += 8) {
        const int32_t slot = a.sorted[row];
        uint8_t* dst_row = static_cast<uint8_t*>(a.xr) + static_cast<int64_t>(row) * a.xr_stride;
        const int64_t src_r = tok_in ? ((slot >= 0 && a.top_k > 0) ? static_cast<int64_t>(slot / a.top_k) : -1)
                                     : static_cast<int64_t>(row);
        if (slot < 0 || src_r < 0 || src_r >= max_src_r) {
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dst_row) + c) = make_uint2(0u, 0u);
            if (stacked) {
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dst_row) + a.K_max + c) = make_uint2(0u, 0u);
            }
            continue;
        }
        const uint16_t* xrow = static_cast<const uint16_t*>(a.x) + src_r * a.x_pitch;
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + c);
        const uint16_t xraw[4] = {
            static_cast<uint16_t>(xv.x & 0xFFFFu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xFFFFu), static_cast<uint16_t>(xv.y >> 16)
        };
        float vf[4];
        uint16_t vh[4];
        bw_ktqi_rotate128_warp(xraw, x_bf16, s0, lane, vf, vh);
        uint2 ov;
        ov.x = static_cast<uint32_t>(vh[0]) | (static_cast<uint32_t>(vh[1]) << 16);
        ov.y = static_cast<uint32_t>(vh[2]) | (static_cast<uint32_t>(vh[3]) << 16);
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dst_row) + c) = ov;

        if (stacked) {
            bw_ktqi_rotate128_warp(xraw, x_bf16, s1, lane, vf, vh);
            ov.x = static_cast<uint32_t>(vh[0]) | (static_cast<uint32_t>(vh[1]) << 16);
            ov.y = static_cast<uint32_t>(vh[2]) | (static_cast<uint32_t>(vh[3]) << 16);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dst_row) + a.K_max + c) = ov;
        }
    }
}

/* Opt-in a8g128 prep kernel (BW_KTQI_MOE_MODE=i8): produces per-row [mats][a8_row_bytes] where
 * each plane stores int8[K_max] followed by float[K_max / 128]. */
__global__ __launch_bounds__(256, 4) void bw_ktqi_moe_prep_a8_kernel(BwKtqiMoeArgs a) {
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (u >= a.units[0]) return;
    const int32_t* un = a.units + BW_KTQI_MOE_UNIT_HEAD + 4 * u;
    const int32_t e   = un[0];
    const int32_t r0  = un[1];
    const int32_t r1  = un[2];
    const BwExpertPlanes w = bw_planes_of(a, e);
    const int64_t kb = static_cast<int64_t>(blockIdx.x);
    if (kb * 128 >= w.K) return;

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t c = kb * 128 + lane * 4;
    const bool tok_in  = (a.op_kind == 0 || a.op_kind == 2);
    const bool stacked = (a.op_kind == 0);
    const bool x_bf16  = (a.x_bf16 != 0);
    const bool do_rot  = (a.rot != 0);
    const int64_t plane_b = stacked ? (a.xr_stride >> 1) : a.xr_stride;

    uint16_t s0[4] = { 0, 0, 0, 0 }, s1[4] = { 0, 0, 0, 0 };
    if (do_rot) {
        const uint2 s0v = *reinterpret_cast<const uint2*>(w.suh + c);
        s0[0] = static_cast<uint16_t>(s0v.x & 0xFFFFu); s0[1] = static_cast<uint16_t>(s0v.x >> 16);
        s0[2] = static_cast<uint16_t>(s0v.y & 0xFFFFu); s0[3] = static_cast<uint16_t>(s0v.y >> 16);
        if (stacked) {
            const uint2 s1v = *reinterpret_cast<const uint2*>(w.suh1 + c);
            s1[0] = static_cast<uint16_t>(s1v.x & 0xFFFFu); s1[1] = static_cast<uint16_t>(s1v.x >> 16);
            s1[2] = static_cast<uint16_t>(s1v.y & 0xFFFFu); s1[3] = static_cast<uint16_t>(s1v.y >> 16);
        }
    }

    auto emit_i8 = [&](uint8_t* pb, const float vf[4]) {
        float amax = fmaxf(0.0f, fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))));
        amax = bw::warp_max_f32(amax);
        float sc = 0.0f, inv = 0.0f;
        bw_ktqi_a8_scale_inv(amax, &sc, &inv);
        const uint32_t q4 = static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[0], inv))) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[1], inv))) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[2], inv))) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(bw_ktqi_a8_q(vf[3], inv))) << 24);
        *reinterpret_cast<uint32_t*>(pb + c) = q4;
        if (lane == 0) reinterpret_cast<float*>(pb + a.K_max)[kb] = sc;
    };

    const int32_t max_src_r = tok_in ? a.M_tok : a.T;
    for (int32_t row = r0 + wid; row < r1; row += 8) {
        const int32_t slot = a.sorted[row];
        uint8_t* dst_row = static_cast<uint8_t*>(a.xr) + static_cast<int64_t>(row) * a.xr_stride;
        const int64_t src_r = tok_in ? ((slot >= 0 && a.top_k > 0) ? static_cast<int64_t>(slot / a.top_k) : -1)
                                     : static_cast<int64_t>(row);
        if (slot < 0 || src_r < 0 || src_r >= max_src_r) {
            *reinterpret_cast<uint32_t*>(dst_row + c) = 0u;
            if (lane == 0) reinterpret_cast<float*>(dst_row + a.K_max)[kb] = 0.0f;
            if (stacked) {
                *reinterpret_cast<uint32_t*>(dst_row + plane_b + c) = 0u;
                if (lane == 0) reinterpret_cast<float*>(dst_row + plane_b + a.K_max)[kb] = 0.0f;
            }
            continue;
        }
        const uint16_t* xrow = static_cast<const uint16_t*>(a.x) + src_r * a.x_pitch;
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + c);
        const uint16_t xraw[4] = {
            static_cast<uint16_t>(xv.x & 0xFFFFu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xFFFFu), static_cast<uint16_t>(xv.y >> 16)
        };
        float vf[4];
        uint16_t vh[4];
        if (do_rot) {
            bw_ktqi_rotate128_warp(xraw, x_bf16, s0, lane, vf, vh);
        } else {
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4)
                vf[e4] = x_bf16 ? bw::bf16_to_f32(xraw[e4]) : bw::f16_to_f32(xraw[e4]);
        }
        emit_i8(dst_row, vf);
        if (stacked) {
            bw_ktqi_rotate128_warp(xraw, x_bf16, s1, lane, vf, vh);
            emit_i8(dst_row + plane_b, vf);
        }
    }
}

/* ================================================================== 3. Shared MoE epilogue helper */

/* Warp-level epilogue for one sorted row `row` (slot `slot`) on 128 output columns `cb*128 + 4*lane..+3`:
 * - OP_KIND == 0 (gate_up): combines gate `vg` and up `vu` -> clip -> silu/gelu_tanh -> f16 -> optional h_rot -> y
 * - OP_KIND == 2 (up):      relu2 (+ optional tanh clamp) -> f16 -> optional h_rot -> y
 * - OP_KIND == 1 (down):    bf16(v * svh) -> y
 * - OP_KIND == 3 (dng):     weighted deterministic fixed-point int32 atomicAdd (+ overflow list)
 */
template <int OP_KIND>
__device__ __forceinline__ void bw_ktqi_moe_epilogue_row(
    const BwKtqiMoeArgs& a, const BwExpertPlanes& w,
    float v0[4], float v1[4], int lane, int64_t cb, int32_t row, int32_t slot) {
    const int64_t c0 = cb * 128 + lane * 4;
    if (slot < 0) {
        if constexpr (OP_KIND != 3) {
            uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(row) * a.y_pitch;
            *reinterpret_cast<uint2*>(yr + c0) = make_uint2(0u, 0u);
        }
        return;
    }

    const int64_t W = (OP_KIND == 0) ? (w.N >> 1) : w.N;
    bw_ktqi_fwht128_warp(v0, lane);
    const uint2 sv0_2 = *reinterpret_cast<const uint2*>(w.svh + c0);
    const uint16_t sv0[4] = {
        static_cast<uint16_t>(sv0_2.x & 0xFFFFu), static_cast<uint16_t>(sv0_2.x >> 16),
        static_cast<uint16_t>(sv0_2.y & 0xFFFFu), static_cast<uint16_t>(sv0_2.y >> 16)
    };

    if constexpr (OP_KIND == 0) {
        bw_ktqi_fwht128_warp(v1, lane);
        const uint2 sv1_2 = *reinterpret_cast<const uint2*>(w.svh + W + c0);
        const uint16_t sv1[4] = {
            static_cast<uint16_t>(sv1_2.x & 0xFFFFu), static_cast<uint16_t>(sv1_2.x >> 16),
            static_cast<uint16_t>(sv1_2.y & 0xFFFFu), static_cast<uint16_t>(sv1_2.y >> 16)
        };
        uint16_t h16[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float gv = (v0[e] * kKtqiRS) * bw::f16_to_f32(sv0[e]);
            float uv = (v1[e] * kKtqiRS) * bw::f16_to_f32(sv1[e]);
            if (a.limit > 0.0f) {
                gv = fminf(gv, a.limit);
                uv = fminf(fmaxf(uv, -a.limit), a.limit);
            }
            const float act = a.glu ? bw_moe_gelu_tanh(gv) : bw_moe_silu(gv);
            h16[e] = bw::f32_to_f16(act * uv);
        }
        if (a.h_rot) {
            const uint2 dn2 = *reinterpret_cast<const uint2*>(w.dn_suh + c0);
            const uint16_t dn[4] = {
                static_cast<uint16_t>(dn2.x & 0xFFFFu), static_cast<uint16_t>(dn2.x >> 16),
                static_cast<uint16_t>(dn2.y & 0xFFFFu), static_cast<uint16_t>(dn2.y >> 16)
            };
            float dummy[4];
            bw_ktqi_rotate128_warp(h16, false, dn, lane, dummy, h16);
        }
        uint2 ov;
        ov.x = static_cast<uint32_t>(h16[0]) | (static_cast<uint32_t>(h16[1]) << 16);
        ov.y = static_cast<uint32_t>(h16[2]) | (static_cast<uint32_t>(h16[3]) << 16);
        uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(row) * a.y_pitch;
        *reinterpret_cast<uint2*>(yr + c0) = ov;
    } else if constexpr (OP_KIND == 2) {
        uint16_t h16[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float val = (v0[e] * kKtqiRS) * bw::f16_to_f32(sv0[e]);
            h16[e] = bw::f32_to_f16(bw_moe_relu2_clamped(val, a.limit));
        }
        if (a.h_rot) {
            const uint2 dn2 = *reinterpret_cast<const uint2*>(w.dn_suh + c0);
            const uint16_t dn[4] = {
                static_cast<uint16_t>(dn2.x & 0xFFFFu), static_cast<uint16_t>(dn2.x >> 16),
                static_cast<uint16_t>(dn2.y & 0xFFFFu), static_cast<uint16_t>(dn2.y >> 16)
            };
            float dummy[4];
            bw_ktqi_rotate128_warp(h16, false, dn, lane, dummy, h16);
        }
        uint2 ov;
        ov.x = static_cast<uint32_t>(h16[0]) | (static_cast<uint32_t>(h16[1]) << 16);
        ov.y = static_cast<uint32_t>(h16[2]) | (static_cast<uint32_t>(h16[3]) << 16);
        uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(row) * a.y_pitch;
        *reinterpret_cast<uint2*>(yr + c0) = ov;
    } else if constexpr (OP_KIND == 1) {
        uint16_t b16[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            b16[e] = bw::f32_to_bf16((v0[e] * kKtqiRS) * bw::f16_to_f32(sv0[e]));
        }
        uint2 ov;
        ov.x = static_cast<uint32_t>(b16[0]) | (static_cast<uint32_t>(b16[1]) << 16);
        ov.y = static_cast<uint32_t>(b16[2]) | (static_cast<uint32_t>(b16[3]) << 16);
        uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(row) * a.y_pitch;
        *reinterpret_cast<uint2*>(yr + c0) = ov;
    } else { /* OP_KIND == 3: down_gather */
        const uint32_t max_slot = static_cast<uint32_t>(a.M_tok) * static_cast<uint32_t>(a.top_k);
        if (static_cast<uint32_t>(slot) >= max_slot) return;
        const int32_t tok = slot / a.top_k;
        const int32_t kj  = slot - tok * a.top_k;
        const float ew_v = a.ew_f32
            ? static_cast<const float*>(a.ew)[static_cast<int64_t>(tok) * a.ew_pitch + kj]
            : bw::bf16_to_f32(static_cast<const uint16_t*>(a.ew)[static_cast<int64_t>(tok) * a.ew_pitch + kj]);
        const float w_rs    = kKtqiRS * ew_v;
        const float acc_lim = (a.top_k > 8) ? (65535.0f / static_cast<float>(a.top_k)) : 8192.0f;
        int32_t* const dst  = a.acc_i32 + static_cast<int64_t>(tok) * a.y_cols + c0;
        uint32_t* const ovf_cnt = reinterpret_cast<uint32_t*>(a.ovf);
        BwKtqiMoeOvf* const ovf_buf = reinterpret_cast<BwKtqiMoeOvf*>(
            reinterpret_cast<uint8_t*>(a.ovf) + BW_KTQI_MOE_OVF_HDR_BYTES);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float val = (v0[e] * w_rs) * bw::f16_to_f32(sv0[e]);
            if (fabsf(val) < acc_lim) {
                const int32_t qv = __float2int_rn(val * BW_KTQI_MOE_ACC_SCALE);
                if (qv != 0) atomicAdd(dst + e, qv);
            } else {
                const uint32_t oi = atomicAdd(ovf_cnt, 1u);
                if (oi < BW_KTQI_MOE_OVF_MAX) {
                    ovf_buf[oi].tok = tok;
                    ovf_buf[oi].col = static_cast<int32_t>(c0 + e);
                    ovf_buf[oi].val = val;
                }
            }
        }
    }
}

/* ================================================================== 4. Decode FP16 GEMV kernel (nrows <= 4) */

/* Grid (y_cols / 128, max_units), Block (MATS * 128):
 * - For MATS=2 (gate_up): warps 0..3 own gate (128 cols), warps 4..7 own up (128 cols) in parallel!
 * - For MATS=1 (up / down / down_gather): warps 0..3 own the 128-col output block.
 * Runs ONLY on units with 1 <= nrows <= 4 (units with nrows > 4 exit cleanly for HMMA kernel). */
template <int OP_KIND>
__global__ __launch_bounds__((OP_KIND == 0 ? 256 : 128), (OP_KIND == 0 ? 2 : 4))
void bw_ktqi_moe_f16_gemv_kernel(BwKtqiMoeArgs a) {
    constexpr int MATS = (OP_KIND == 0) ? 2 : 1;
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (u >= a.units[0]) return;
    const int32_t* un = a.units + BW_KTQI_MOE_UNIT_HEAD + 4 * u;
    const int32_t e   = un[0];
    const int32_t r0  = un[1];
    const int32_t r1  = un[2];
    const int32_t nrows = r1 - r0;
    if (nrows <= 0 || nrows > 4) return;

    const BwExpertPlanes w = bw_planes_of(a, e);
    const int64_t cb = static_cast<int64_t>(blockIdx.x);
    const int64_t W  = (OP_KIND == 0) ? (w.N >> 1) : w.N;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int mat  = (MATS == 2) ? (wid >> 2) : 0;
    const int wloc = wid & 3;

    /* Out-of-width block for mod4 variable-width gate_up: zero columns [W, y_cols). */
    if (cb * 128 >= W) {
        if constexpr (OP_KIND != 3) {
            if (cb * 128 < a.y_cols) {
                for (int32_t r = r0 + wid; r < r1; r += MATS * 4) {
                    uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(r) * a.y_pitch;
                    *reinterpret_cast<uint2*>(yr + cb * 128 + lane * 4) = make_uint2(0u, 0u);
                }
            }
        }
        return;
    }

    const int nw     = a.m >> 1;
    const int col_lo = lane >> 2;
    const int r_grp  = lane & 3;
    const int r_off[4] = { 2 * r_grp, 2 * r_grp + 1, 2 * r_grp + 8, 2 * r_grp + 9 };
    const int64_t nt_stride = w.N >> 4;
    const int64_t tn_base   = mat * (W >> 4) + cb * 8 + wloc * 2;
    const int64_t nkt       = w.K >> 4;

    __shared__ uint32_t s_words[MATS * 4][64];
    __shared__ float    s_out[MATS][4][128];

    float acc[2][2][4];
#pragma unroll
    for (int tw = 0; tw < 2; ++tw)
#pragma unroll
        for (int ch = 0; ch < 2; ++ch)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[tw][ch][t] = 0.0f;

    const uint8_t* const xr_base = static_cast<const uint8_t*>(a.xr);
    const int64_t mat_off_bytes  = static_cast<int64_t>(mat) * static_cast<int64_t>(a.K_max) * 2;
    const float step             = bw::f16_to_f32(kKtqiMadStepF16);

    for (int64_t tk = 0; tk < nkt; ++tk) {
        const int64_t k_base = tk * 16;
        float xv[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int32_t gr = (t < nrows) ? (r0 + t) : r0;
            const uint16_t* xrow = reinterpret_cast<const uint16_t*>(xr_base + static_cast<int64_t>(gr) * a.xr_stride + mat_off_bytes);
#pragma unroll
            for (int f = 0; f < 4; ++f) xv[t][f] = bw::f16_to_f32(xrow[k_base + r_off[f]]);
        }
#pragma unroll
        for (int tw = 0; tw < 2; ++tw) {
            const uint32_t* tptr = w.rec + (tk * nt_stride + tn_base + tw) * nw;
            for (int wi = lane; wi < nw; wi += 32) s_words[wid][wi] = tptr[wi];
            __syncwarp();

            float w0[4], w1[4];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int32_t q0 = bw_ktqi_hash_to_q(bw_ktqi_decode_pos_hash(s_words[wid], a.m, lane * 8 + f));
                const int32_t q1 = bw_ktqi_hash_to_q(bw_ktqi_decode_pos_hash(s_words[wid], a.m, lane * 8 + 4 + f));
                w0[f] = bw::f16_to_f32(bw::f32_to_f16(__fmul_rn(static_cast<float>(q0), step)));
                w1[f] = bw::f16_to_f32(bw::f32_to_f16(__fmul_rn(static_cast<float>(q1), step)));
            }
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t >= nrows) break;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    acc[tw][0][t] = fmaf(w0[f], xv[t][f], acc[tw][0][t]);
                    acc[tw][1][t] = fmaf(w1[f], xv[t][f], acc[tw][1][t]);
                }
            }
        }
    }

#pragma unroll
    for (int tw = 0; tw < 2; ++tw) {
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const int local_n = (wloc * 2 + tw) * 16 + ch * 8 + col_lo;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t >= nrows) break;
                float d = acc[tw][ch][t];
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                if (r_grp == 0) s_out[mat][t][local_n] = d;
            }
        }
    }
    __syncthreads();

    if (wid < nrows) {
        const int32_t row  = r0 + wid;
        const int32_t slot = a.sorted[row];
        float v0[4], v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            v0[f] = s_out[0][wid][lane * 4 + f];
            if constexpr (MATS == 2) v1[f] = s_out[1][wid][lane * 4 + f];
        }
        bw_ktqi_moe_epilogue_row<OP_KIND>(a, w, v0, v1, lane, cb, row, slot);
    }
}

/* ================================================================== 5. Verify/Prefill FP16 HMMA kernel */

/* Grid (y_cols / 128, max_units), Block 256 (8 warps = 1 warp per 16 N-rows = full 128-col block).
 * Runs on units with nrows > 4 (up to rw = 16 rows per unit). 100% lossless FP16 Tensor Core HMMA! */
template <int OP_KIND>
__global__ __launch_bounds__(256, 1)
void bw_ktqi_moe_f16_hmma_kernel(BwKtqiMoeArgs a) {
    constexpr int MATS = (OP_KIND == 0) ? 2 : 1;
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (u >= a.units[0]) return;
    const int32_t* un = a.units + BW_KTQI_MOE_UNIT_HEAD + 4 * u;
    const int32_t e   = un[0];
    const int32_t r0  = un[1];
    const int32_t r1  = un[2];
    const int32_t nrows = r1 - r0;
    if (nrows <= 4) return;

    const BwExpertPlanes w = bw_planes_of(a, e);
    const int64_t cb = static_cast<int64_t>(blockIdx.x);
    const int64_t W  = (OP_KIND == 0) ? (w.N >> 1) : w.N;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wid     = tid >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;

    if (cb * 128 >= W) {
        if constexpr (OP_KIND != 3) {
            if (cb * 128 < a.y_cols) {
                for (int32_t r = r0 + wid; r < r1; r += 8) {
                    uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(r) * a.y_pitch;
                    *reinterpret_cast<uint2*>(yr + cb * 128 + lane * 4) = make_uint2(0u, 0u);
                }
            }
        }
        return;
    }

    union alignas(16) SmemTile {
        struct {
            alignas(16) uint16_t W[8][16][132];
            alignas(16) uint16_t A[16][132];
            alignas(16) uint32_t tw[8][64];
        } tile;
        alignas(16) float out[16][128];
    };
    __shared__ SmemTile sm;
    __shared__ float    s_gate[OP_KIND == 0 ? 16 : 1][OP_KIND == 0 ? 128 : 1];

    const int64_t nt_stride = w.N >> 4;
    const int64_t nkb       = w.K >> 7;
    const uint8_t* const xr_base = static_cast<const uint8_t*>(a.xr);

    for (int mat = 0; mat < MATS; ++mat) {
        const int64_t tn = mat * (W >> 4) + cb * 8 + wid;
        const int64_t mat_off_bytes = static_cast<int64_t>(mat) * static_cast<int64_t>(a.K_max) * 2;
        float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

        for (int64_t kb = 0; kb < nkb; ++kb) {
            bw_ktqi_decode_strip_f16(w.rec, nt_stride, tn, kb, a.m, sm.tile.tw[wid], sm.tile.W[wid], lane);

            for (int mr = wid; mr < 16; mr += 8) {
                uint2 v = make_uint2(0u, 0u);
                if (mr < nrows) {
                    const uint16_t* xrow = reinterpret_cast<const uint16_t*>(
                        xr_base + static_cast<int64_t>(r0 + mr) * a.xr_stride + mat_off_bytes);
                    v = *reinterpret_cast<const uint2*>(xrow + kb * 128 + lane * 4);
                }
                *reinterpret_cast<uint2*>(&sm.tile.A[mr][lane * 4]) = v;
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID][kk + tid4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID + 8][kk + tid4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID][kk + 8 + tid4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID + 8][kk + 8 + tid4 * 2]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 8 + tid4 * 2]);
                    bw_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                        a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        if constexpr (OP_KIND == 0) {
            if (mat == 0) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int ln0 = wid * 16 + nt * 8 + tid4 * 2;
                    s_gate[groupID][ln0 + 0]     = acc[nt][0];
                    s_gate[groupID][ln0 + 1]     = acc[nt][1];
                    s_gate[groupID + 8][ln0 + 0] = acc[nt][2];
                    s_gate[groupID + 8][ln0 + 1] = acc[nt][3];
                }
                __syncthreads();
                continue;
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ln0 = wid * 16 + nt * 8 + tid4 * 2;
            sm.out[groupID][ln0 + 0]     = acc[nt][0];
            sm.out[groupID][ln0 + 1]     = acc[nt][1];
            sm.out[groupID + 8][ln0 + 0] = acc[nt][2];
            sm.out[groupID + 8][ln0 + 1] = acc[nt][3];
        }
        __syncthreads();

        for (int mr = wid; mr < nrows; mr += 8) {
            const int32_t row  = r0 + mr;
            const int32_t slot = a.sorted[row];
            float v0[4], v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                if constexpr (OP_KIND == 0) {
                    v0[f] = s_gate[mr][lane * 4 + f];
                    v1[f] = sm.out[mr][lane * 4 + f];
                } else {
                    v0[f] = sm.out[mr][lane * 4 + f];
                }
            }
            bw_ktqi_moe_epilogue_row<OP_KIND>(a, w, v0, v1, lane, cb, row, slot);
        }
    }
}

/* ================================================================== 6. Opt-in a8g128 IMMA kernel */

/* Opt-in INT8 Tensor Core m16n8k32 IMMA MoE kernel (enabled explicitly via BW_KTQI_MOE_MODE=i8).
 * Grid (y_cols / 128, max_units), Block 256 (8 warps, rw = 16 rows per unit). */
template <int OP_KIND>
__global__ __launch_bounds__(256, 2)
void bw_ktqi_moe_i8_imma_kernel(BwKtqiMoeArgs a) {
    constexpr int MATS = (OP_KIND == 0) ? 2 : 1;
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (u >= a.units[0]) return;
    const int32_t* un = a.units + BW_KTQI_MOE_UNIT_HEAD + 4 * u;
    const int32_t e   = un[0];
    const int32_t r0  = un[1];
    const int32_t r1  = un[2];
    const int32_t nrows = r1 - r0;
    if (nrows <= 0) return;

    const BwExpertPlanes w = bw_planes_of(a, e);
    const int64_t cb = static_cast<int64_t>(blockIdx.x);
    const int64_t W  = (OP_KIND == 0) ? (w.N >> 1) : w.N;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wid     = tid >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;

    if (cb * 128 >= W) {
        if constexpr (OP_KIND != 3) {
            if (cb * 128 < a.y_cols) {
                for (int32_t r = r0 + wid; r < r1; r += 8) {
                    uint16_t* yr = static_cast<uint16_t*>(a.y) + static_cast<int64_t>(r) * a.y_pitch;
                    *reinterpret_cast<uint2*>(yr + cb * 128 + lane * 4) = make_uint2(0u, 0u);
                }
            }
        }
        return;
    }

    union alignas(16) SmemImma {
        struct {
            alignas(16) int8_t   W[8][16][136];
            alignas(16) int8_t   A[16][136];
            alignas(16) uint32_t tw[8][64];
        } tile;
        alignas(16) float out[16][128];
    };
    __shared__ SmemImma sm;
    __shared__ float    s_gate[OP_KIND == 0 ? 16 : 1][OP_KIND == 0 ? 128 : 1];

    const int64_t nt_stride = w.N >> 4;
    const int64_t nkb       = w.K >> 7;
    const int64_t plane_b   = (MATS == 2) ? (a.xr_stride >> 1) : a.xr_stride;
    const uint8_t* const xr_base = static_cast<const uint8_t*>(a.xr);
    const float step = bw::f16_to_f32(kKtqiMadStepF16);

    for (int mat = 0; mat < MATS; ++mat) {
        const int64_t tn = mat * (W >> 4) + cb * 8 + wid;
        const int64_t mat_off_bytes = static_cast<int64_t>(mat) * plane_b;
        float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

        for (int64_t kb = 0; kb < nkb; ++kb) {
            bw_ktqi_decode_strip_i8(w.rec, nt_stride, tn, kb, a.m, sm.tile.tw[wid], sm.tile.W[wid], lane);

            for (int mr = wid; mr < 16; mr += 8) {
                uint32_t a4 = 0u;
                if (mr < nrows) {
                    const uint8_t* pb = xr_base + static_cast<int64_t>(r0 + mr) * a.xr_stride + mat_off_bytes;
                    a4 = *reinterpret_cast<const uint32_t*>(pb + kb * 128 + lane * 4);
                }
                *reinterpret_cast<uint32_t*>(&sm.tile.A[mr][lane * 4]) = a4;
            }
            __syncthreads();

            const float sa0 = (groupID < nrows)
                ? reinterpret_cast<const float*>(xr_base + static_cast<int64_t>(r0 + groupID) * a.xr_stride + mat_off_bytes + a.K_max)[kb]
                : 0.0f;
            const float sa8 = ((groupID + 8) < nrows)
                ? reinterpret_cast<const float*>(xr_base + static_cast<int64_t>(r0 + groupID + 8) * a.xr_stride + mat_off_bytes + a.K_max)[kb]
                : 0.0f;

            int32_t c[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID + 8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[groupID + 8][kk + 16 + tid4 * 4]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 16 + tid4 * 4]);
                    bw_iqr_dev::mma_s8_m16n8k32(c[nt][0], c[nt][1], c[nt][2], c[nt][3],
                                                a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[nt][0] = fmaf(static_cast<float>(c[nt][0]), sa0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(c[nt][1]), sa0, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(c[nt][2]), sa8, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(c[nt][3]), sa8, acc[nt][3]);
            }
            __syncthreads();
        }

        if constexpr (OP_KIND == 0) {
            if (mat == 0) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int ln0 = wid * 16 + nt * 8 + tid4 * 2;
                    s_gate[groupID][ln0 + 0]     = acc[nt][0] * step;
                    s_gate[groupID][ln0 + 1]     = acc[nt][1] * step;
                    s_gate[groupID + 8][ln0 + 0] = acc[nt][2] * step;
                    s_gate[groupID + 8][ln0 + 1] = acc[nt][3] * step;
                }
                __syncthreads();
                continue;
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ln0 = wid * 16 + nt * 8 + tid4 * 2;
            sm.out[groupID][ln0 + 0]     = acc[nt][0] * step;
            sm.out[groupID][ln0 + 1]     = acc[nt][1] * step;
            sm.out[groupID + 8][ln0 + 0] = acc[nt][2] * step;
            sm.out[groupID + 8][ln0 + 1] = acc[nt][3] * step;
        }
        __syncthreads();

        for (int mr = wid; mr < nrows; mr += 8) {
            const int32_t row  = r0 + mr;
            const int32_t slot = a.sorted[row];
            float v0[4], v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                if constexpr (OP_KIND == 0) {
                    v0[f] = s_gate[mr][lane * 4 + f];
                    v1[f] = sm.out[mr][lane * 4 + f];
                } else {
                    v0[f] = sm.out[mr][lane * 4 + f];
                }
            }
            bw_ktqi_moe_epilogue_row<OP_KIND>(a, w, v0, v1, lane, cb, row, slot);
        }
    }
}

/* ================================================================== 7. down_gather finalize kernel */

__global__ __launch_bounds__(256, 4) void bw_ktqi_moe_dng_finalize_kernel(BwKtqiMoeFinalizeArgs f) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= f.M) return;
    const int tid = threadIdx.x;

    __shared__ float s_inj[8];
    if (f.hc > 0 && f.inj && tid < f.hc && tid < 8) {
        s_inj[tid] = bw::bf16_to_f32(f.inj[static_cast<int64_t>(tok) * f.inj_pitch + tid]);
    }
    if (f.hc > 0 && f.inj) __syncthreads();

    const uint32_t raw_ovf = *reinterpret_cast<const uint32_t*>(f.ovf);
    const uint32_t n_ovf   = raw_ovf < BW_KTQI_MOE_OVF_MAX ? raw_ovf : BW_KTQI_MOE_OVF_MAX;
    const BwKtqiMoeOvf* const ovf_buf = reinterpret_cast<const BwKtqiMoeOvf*>(
        reinterpret_cast<const uint8_t*>(f.ovf) + BW_KTQI_MOE_OVF_HDR_BYTES);

    float gate = 0.0f;
    const uint16_t* sh_row = nullptr;
    if (f.sh && f.sg) {
        sh_row = f.sh + static_cast<int64_t>(tok) * f.sh_pitch;
        const float g0 = bw::bf16_to_f32(f.sg[static_cast<int64_t>(tok) * f.sg_pitch]);
        gate = f.sig ? (1.0f / (1.0f + expf(-g0))) : g0;
    }

    const int32_t* const acc_row = f.acc_i32 + static_cast<int64_t>(tok) * f.N;
    uint16_t* const y_row  = f.y ? (f.y + static_cast<int64_t>(tok) * f.y_pitch) : nullptr;
    uint16_t* const hc_row = (f.hc > 0 && f.inj && f.hc_h)
                                 ? (f.hc_h + static_cast<int64_t>(tok) * f.hc_pitch) : nullptr;

    const int wpr = f.N >> 2; /* 4 elements per thread */
    for (int q = tid; q < wpr; q += 256) {
        const int c0 = q << 2;
        const int4 a0 = *reinterpret_cast<const int4*>(acc_row + c0);
        float yv[4] = {
            static_cast<float>(a0.x) * BW_KTQI_MOE_ACC_INV_SCALE,
            static_cast<float>(a0.y) * BW_KTQI_MOE_ACC_INV_SCALE,
            static_cast<float>(a0.z) * BW_KTQI_MOE_ACC_INV_SCALE,
            static_cast<float>(a0.w) * BW_KTQI_MOE_ACC_INV_SCALE,
        };
        if (n_ovf > 0u) {
            double o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
            for (uint32_t oi = 0u; oi < n_ovf; ++oi) {
                if (ovf_buf[oi].tok == tok) {
                    const int dc = ovf_buf[oi].col - c0;
                    const double ov = static_cast<double>(ovf_buf[oi].val);
                    if (dc == 0) o0 += ov;
                    else if (dc == 1) o1 += ov;
                    else if (dc == 2) o2 += ov;
                    else if (dc == 3) o3 += ov;
                }
            }
            constexpr double kInvScaleF64 = 1.0 / 32768.0;
            yv[0] = static_cast<float>(static_cast<double>(a0.x) * kInvScaleF64 + o0);
            yv[1] = static_cast<float>(static_cast<double>(a0.y) * kInvScaleF64 + o1);
            yv[2] = static_cast<float>(static_cast<double>(a0.z) * kInvScaleF64 + o2);
            yv[3] = static_cast<float>(static_cast<double>(a0.w) * kInvScaleF64 + o3);
        }

        uint16_t yb[4];
        if (sh_row) {
            const uint2 sp = *reinterpret_cast<const uint2*>(sh_row + c0);
            const uint16_t shv[4] = {
                static_cast<uint16_t>(sp.x & 0xFFFFu), static_cast<uint16_t>(sp.x >> 16),
                static_cast<uint16_t>(sp.y & 0xFFFFu), static_cast<uint16_t>(sp.y >> 16)
            };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t p0 = bw::f32_to_bf16(bw::bf16_to_f32(shv[e]) * gate);
                const uint16_t g0 = bw::f32_to_bf16(yv[e]);
                yb[e] = bw::f32_to_bf16(bw::bf16_to_f32(p0) + bw::bf16_to_f32(g0));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) yb[e] = bw::f32_to_bf16(yv[e]);
        }

        uint2 ypk;
        ypk.x = static_cast<uint32_t>(yb[0]) | (static_cast<uint32_t>(yb[1]) << 16);
        ypk.y = static_cast<uint32_t>(yb[2]) | (static_cast<uint32_t>(yb[3]) << 16);
        if (y_row) *reinterpret_cast<uint2*>(y_row + c0) = ypk;

        if (hc_row) {
            float yf[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) yf[e] = bw::bf16_to_f32(yb[e]);
            for (int s = 0; s < f.hc; ++s) {
                const float p_inj = s_inj[s];
                uint16_t* const hs = hc_row + static_cast<int64_t>(s) * f.N + c0;
                const uint2 hp = *reinterpret_cast<const uint2*>(hs);
                const uint16_t hv[4] = {
                    static_cast<uint16_t>(hp.x & 0xFFFFu), static_cast<uint16_t>(hp.x >> 16),
                    static_cast<uint16_t>(hp.y & 0xFFFFu), static_cast<uint16_t>(hp.y >> 16)
                };
                uint16_t ho[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) ho[e] = bw::f32_to_bf16(bw::bf16_to_f32(hv[e]) + p_inj * yf[e]);
                uint2 hop;
                hop.x = static_cast<uint32_t>(ho[0]) | (static_cast<uint32_t>(ho[1]) << 16);
                hop.y = static_cast<uint32_t>(ho[2]) | (static_cast<uint32_t>(ho[3]) << 16);
                *reinterpret_cast<uint2*>(hs) = hop;
            }
        }
    }
}

/* ================================================================== 8. embed_ktqi CUDA kernels */

struct BwEmbedKtqiCall {
    const int32_t*  tokens;
    const uint32_t* record;
    int64_t         row_words;
    const uint16_t* suh;
    const uint16_t* svh;
    uint16_t*       x;
    int64_t         x_pitch;
    int64_t         M, n_embd, n_vocab;
    int32_t         m;
    int32_t         r16;
};

struct BwEmbedKtqiSmem {
    uint32_t words[64 * 65]; /* 8 strips x 8 tiles, odd stride W+1 <= 65 */
    float    lut[256];       /* mad bytesum S in [0, 252] */
    float    R[32][129];     /* 32 rows after k-rotation and suh */
    int32_t  red;
};

constexpr int64_t kEmbedKtqiDedupM = 64;

__device__ __forceinline__ int64_t bw_embed_ktqi_row(int64_t v, int64_t n_vocab, int r16) {
    const int64_t e8 = n_vocab >> 3;
    return r16 ? ((v % e8) / 16 * 128 + (v / e8) * 16 + (v & 15)) : v;
}

__device__ __forceinline__ void bw_embed_ktqi_fill_lut(BwEmbedKtqiSmem& L, int t) {
    if (t <= 252) {
        const float s4 = bw::f16_to_f32(kKtqiMadStepF16);
        L.lut[t] = bw::f16_to_f32(bw::f32_to_f16(__fmul_rn(static_cast<float>(t - 126), s4)));
    }
}

__device__ __forceinline__ int64_t bw_embed_ktqi_first_of(
    const int32_t* tok, int64_t m, int t, int32_t* red) {
    const int32_t id = tok[m];
    int32_t f = static_cast<int32_t>(m);
    for (int64_t j = t; j < m; j += 256) {
        if (tok[j] == id) { f = static_cast<int32_t>(j); break; }
    }
    if (t == 0) *red = static_cast<int32_t>(m);
    __syncthreads();
    if (f < static_cast<int32_t>(m)) atomicMin(red, f);
    __syncthreads();
    return static_cast<int64_t>(*red);
}

__device__ __forceinline__ void bw_embed_ktqi_chunk(
    const BwEmbedKtqiCall& c, BwEmbedKtqiSmem& L, int64_t n, int g, uint16_t* xr, int t) {
    const int64_t b = n >> 7;
    const int j  = static_cast<int>(n & 127);
    const int W  = c.m >> 1;
    const int sw = 8 * W;
    const int TW = W + 1;

    for (int i = t; i < 8 * sw; i += 256) {
        const int st = i / sw;
        const int o  = i - st * sw;
        L.words[(8 * st + o / W) * TW + (o % W)] =
            c.record[(b * 8 + st) * c.row_words + static_cast<int64_t>(g) * sw + o];
    }

    const int lr = t >> 3;
    const int s  = t & 7;
    const int ct = lr & 15;
    const int ka = c.m >> 4;
    const int nb = c.m & 15;
    const int R  = 16 * c.m;

    uint16_t su_raw[16];
#pragma unroll
    for (int rt = 0; rt < 16; ++rt) su_raw[rt] = c.suh[static_cast<int64_t>(g) * 128 + s * 16 + rt];
    __syncthreads();

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int pass = 0; pass < 4; ++pass) {
        const int r = 32 * pass + lr;
        const uint32_t* tw = L.words + ((r >> 4) * 8 + s) * TW;
        float v[16];
#pragma unroll
        for (int rt = 0; rt < 16; ++rt) {
            const int p = bw_ktqi_tile_pos(rt, ct);
            const int q = p & 15;
            const int S = ka * (p + 1) + (p >> 4) * nb + (((q + 1) * nb) >> 4);
            const int start = (S >= 16) ? (S - 16) : (S - 16 + R);
            const int wa = start >> 5;
            const int wb = (wa + 1 == W) ? 0 : (wa + 1);
            const uint32_t sh = 48u - static_cast<uint32_t>(start & 31);
            const int d = ka + ((((q + 1) * nb) >> 4) - ((q * nb) >> 4));
            const uint32_t salt = d ? 0u : ((0x9E37u * static_cast<uint32_t>(q + 1)) & 0xFFFFu);
            const uint64_t w2 = (static_cast<uint64_t>(tw[wa]) << 32) | static_cast<uint64_t>(tw[wb]);
            const uint32_t state = (static_cast<uint32_t>(w2 >> sh) & 0xFFFFu) ^ salt;
            v[rt] = L.lut[bw_ktqi_mad_bytesum(state)];
        }
#pragma unroll
        for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (!(i & h)) {
                    const float x0 = v[i], x1 = v[i + h];
                    v[i]     = __fadd_rn(x0, x1);
                    v[i + h] = __fsub_rn(x0, x1);
                }
            }
        }
#pragma unroll
        for (int q = 1; q < 8; q <<= 1) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float o = __shfl_xor_sync(0xffffffffu, v[i], q, 8);
                v[i] = (s & q) ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            L.R[lr][16 * s + i] = __fmul_rn(__fmul_rn(v[i], kKtqiHad), bw::f16_to_f32(su_raw[i]));
        }
        __syncthreads();

        if (t < 128) {
            float u[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float x0 = L.R[2 * i][t], x1 = L.R[2 * i + 1][t];
                u[i] = (j & 1) ? __fsub_rn(x0, x1) : __fadd_rn(x0, x1);
            }
#pragma unroll
            for (int h = 2, w_cur = 8; h < 32; h <<= 1, w_cur >>= 1) {
#pragma unroll
                for (int i = 0; i < w_cur; ++i) {
                    u[i] = (j & h) ? __fsub_rn(u[2 * i], u[2 * i + 1]) : __fadd_rn(u[2 * i], u[2 * i + 1]);
                }
            }
            if (pass == 0) t0 = u[0];
            else if (pass == 1) t1 = u[0];
            else if (pass == 2) t2 = u[0];
            else t3 = u[0];
        }
        __syncthreads();
    }

    if (t < 128) {
        const float l = (j & 32) ? __fsub_rn(t0, t1) : __fadd_rn(t0, t1);
        const float h = (j & 32) ? __fsub_rn(t2, t3) : __fadd_rn(t2, t3);
        const float y = (j & 64) ? __fsub_rn(l, h) : __fadd_rn(l, h);
        xr[static_cast<int64_t>(g) * 128 + t] =
            bw::f32_to_bf16(__fmul_rn(__fmul_rn(y, kKtqiHad), bw::f16_to_f32(c.svh[n])));
    }
}

__global__ __launch_bounds__(256, 2) void bw_embed_ktqi_cols_kernel(BwEmbedKtqiCall c) {
    __shared__ BwEmbedKtqiSmem L;
    const int t = threadIdx.x;
    const int64_t mi = static_cast<int64_t>(blockIdx.x);
    const int g      = static_cast<int>(blockIdx.y);
    uint16_t* xr = c.x + mi * c.x_pitch;
    const int64_t id = static_cast<int64_t>(c.tokens[mi]);
    if (id < 0 || id >= c.n_vocab) {
        if (t < 128) xr[static_cast<int64_t>(g) * 128 + t] = 0;
        return;
    }
    bw_embed_ktqi_fill_lut(L, t);
    bw_embed_ktqi_chunk(c, L, bw_embed_ktqi_row(id, c.n_vocab, c.r16), g, xr, t);
}

__global__ __launch_bounds__(256, 2) void bw_embed_ktqi_rows_kernel(BwEmbedKtqiCall c) {
    __shared__ BwEmbedKtqiSmem L;
    const int t = threadIdx.x;
    const int64_t mi = static_cast<int64_t>(blockIdx.x);
    const int by     = static_cast<int>(blockIdx.y);
    uint16_t* xr = c.x + mi * c.x_pitch;
    const int64_t id = static_cast<int64_t>(c.tokens[mi]);
    if (id < 0 || id >= c.n_vocab) {
        if (by == 0) {
            for (int64_t k = t; k < c.n_embd; k += 256) xr[k] = 0;
        }
        return;
    }
    if (mi > 0 && bw_embed_ktqi_first_of(c.tokens, mi, t, &L.red) != mi) return;
    bw_embed_ktqi_fill_lut(L, t);
    const int64_t n = bw_embed_ktqi_row(id, c.n_vocab, c.r16);
    const int ng = static_cast<int>(c.n_embd >> 7);
    for (int g = by; g < ng; g += static_cast<int>(gridDim.y)) {
        bw_embed_ktqi_chunk(c, L, n, g, xr, t);
    }
}

__global__ __launch_bounds__(256, 4) void bw_embed_ktqi_copy_kernel(BwEmbedKtqiCall c) {
    __shared__ int32_t red;
    const int t = threadIdx.x;
    const int64_t mi = static_cast<int64_t>(blockIdx.x);
    const int64_t id = static_cast<int64_t>(c.tokens[mi]);
    if (mi == 0 || id < 0 || id >= c.n_vocab) return;
    const int64_t f = bw_embed_ktqi_first_of(c.tokens, mi, t, &red);
    if (f == mi) return;
    uint16_t* dst = c.x + mi * c.x_pitch;
    const uint16_t* src = c.x + f * c.x_pitch;
    for (int64_t k = t; k < c.n_embd; k += 256) dst[k] = src[k];
}

/* ================================================================== 9. embed_tq CUDA kernel */

struct BwEmbedTqCall {
    const int32_t*  tokens;
    const uint8_t*  codes;
    int64_t         codes_row_bytes;
    const uint16_t* scale;
    const float*    table;
    uint16_t*       x;
    int64_t         x_pitch;
    int64_t         M, n_embd, n_vocab;
    int32_t         bits;
    int32_t         pad;
};
static_assert(sizeof(BwEmbedTqCall) == 5 * sizeof(void*) + 5 * sizeof(int64_t) + 2 * sizeof(int32_t),
              "BwEmbedTqCall must have zero implicit padding for CUDA Graph tape_diff");

__global__ __launch_bounds__(128, 4) void bw_embed_tq_kernel(BwEmbedTqCall c) {
    __shared__ float v[128];
    const int t = threadIdx.x;
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    uint16_t* xr = c.x + m * c.x_pitch;
    const int64_t id = static_cast<int64_t>(c.tokens[m]);
    if (id < 0 || id >= c.n_vocab) {
        for (int64_t k = t; k < c.n_embd; k += 128) xr[k] = 0;
        return;
    }
    const uint8_t*  cr = c.codes + id * c.codes_row_bytes;
    const uint16_t* sr = c.scale + id * (c.n_embd >> 7);
    const uint32_t mask = (1u << c.bits) - 1u;

    for (int64_t g = 0; g < c.n_embd; g += 128) {
        const int64_t bit = (g + t) * c.bits;
        uint32_t w = cr[bit >> 3];
        if (((bit & 7) + c.bits) > 8) w |= static_cast<uint32_t>(cr[(bit >> 3) + 1]) << 8;
        v[t] = c.table[(w >> (bit & 7)) & mask] * bw::bf16_to_f32(sr[g >> 7]);
        __syncthreads();
        for (int h = 1; h < 128; h <<= 1) {
            float p = 0.0f, q = 0.0f;
            const bool lo = (t & h) == 0;
            if (lo) { p = v[t]; q = v[t + h]; }
            __syncthreads();
            if (lo) { v[t] = p + q; v[t + h] = p - q; }
            __syncthreads();
        }
        xr[g + t] = bw::f32_to_bf16(v[t]);
        __syncthreads();
    }
}

/* ================================================================== host validation & dispatch */

int check_wtab_device(const RadTensor* t, int plane, int64_t N, int64_t K, int64_t y_cols,
                      int m, int64_t need, int64_t* out_s0_bytes) {
    if (!t || !t->data || t->rank < 2 || t->rank > RAD_MAX_RANK || t->shape[0] < need) return RAD_E_SHAPE;
    int64_t numel = 1, acc = 1;
    for (uint32_t r = 1; r < t->rank; ++r) {
        if (t->shape[r] < 0 || !mul_ok(numel, t->shape[r], &numel)) return RAD_E_SHAPE;
    }
    int64_t elem_bytes = 2;
    if (plane == KTQI_MP_RECORD) {
        if (t->dtype != KTQI_DT_TILES) return RAD_E_DTYPE;
        if (t->rank != 3 || t->shape[1] != N / 16 || t->shape[2] != ktqi_row_words(K, m))
            return RAD_E_SHAPE;
        elem_bytes = 4;
    } else {
        if (t->dtype != RAD_F16) return RAD_E_DTYPE;
        const int64_t want = (plane == KTQI_MP_SVH) ? N : (plane == KTQI_MP_DN_SUH ? y_cols : K);
        if (numel != want) return RAD_E_SHAPE;
        elem_bytes = 2;
    }
    for (int r = static_cast<int>(t->rank) - 1; r >= 1; --r) {
        if (t->shape[r] != 1 && t->stride[r] != acc) return RAD_E_STRIDE;
        if (!mul_ok(acc, t->shape[r], &acc)) return RAD_E_SHAPE;
    }
    if (t->stride[0] == 0) {
        if (!rad_ptr_aligned(t->data, 8)) return RAD_E_ALIGN;
        *out_s0_bytes = 0;
        return RAD_OK;
    }
    if (t->stride[0] < numel) return RAD_E_STRIDE;
    int64_t s0b = 0;
    if (!mul_ok(t->stride[0], elem_bytes, &s0b)) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(t->data, 8) || (s0b % 8) != 0) return RAD_E_ALIGN;
    *out_s0_bytes = s0b;
    return RAD_OK;
}

int launch_moe_common(const RadArgs* a, RadStream stream, int op) {
    if (!a) return RAD_E_INVAL;
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    if (!at) return RAD_E_INVAL;
    int rc = ktqi_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (g.cb != KTQI_CB_MAD) return RAD_E_UNSUPPORTED;
    if (a->n_t < at->n_opd) return RAD_E_INVAL;

    const RadTensor* x  = rad_arg_in(a, at->x);
    const RadTensor* y  = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    if (!x || !y || !ts || !to || !x->data || !y->data || !ts->data || !to->data)
        return RAD_E_INVAL;

    const bool gate_up = (op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4);
    const bool is_up   = (op == KTQI_MOE_UP);
    const bool mod4    = (op == KTQI_MOE_GATE_UP4 || op == KTQI_MOE_DOWN4);
    const bool tok_in  = gate_up || is_up;

    static_assert(BW_KTQI_MOE_RW == 16, "HMMA/IMMA tile SMEM arrays assume rw == 16");
    if (g.n_expert < 1 || g.n_expert > 0x7FFFFFFF ||
        g.top_k < 1 || g.top_k > 0x7FFFFFFF ||
        g.m < 2 || g.m > 128 || (g.m & 1) != 0)
        return RAD_E_SHAPE;
    const int64_t ncb = g.y_cols >> 7;
    const int64_t nkb = g.K >> 7;
    if (ncb <= 0 || ncb > 65535 || nkb <= 0 || nkb > 65535) return RAD_E_SHAPE;

    const RadTensor* tab[4][KTQI_MP_N] = {};
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 4; ++c) {
        const int64_t cls_ent = mod4 ? ktqi_moe_class_entries(g.n_expert, 4, c) : 0;
        for (int p = 0; p < KTQI_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : nullptr;
            if (at->plane[c][p] < 0 || p == KTQI_MP_DN_SUH) continue;
            if (mod4) {
                if (cls_ent > 0 && !tab[c][p]) return RAD_E_INVAL;
            } else {
                if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
                if (c == 1) {
                    ++n_want;
                    if (tab[c][p]) ++n_odd;
                }
            }
        }
    }
    if (!mod4 && n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = mod4 ? 4 : (n_odd ? 2 : 1);
    if (tok_in && g.h_rot) {
        for (int c = 0; c < n_class; ++c) {
            if (ktqi_moe_class_entries(g.n_expert, n_class, c) > 0 && !tab[c][KTQI_MP_DN_SUH])
                return RAD_E_INVAL;
        }
    }

    if (tok_in ? (x->dtype != RAD_F16 && x->dtype != RAD_BF16) : (x->dtype != RAD_F16))
        return RAD_E_DTYPE;
    if (y->dtype != (tok_in ? static_cast<uint32_t>(RAD_F16) : static_cast<uint32_t>(RAD_BF16)))
        return RAD_E_DTYPE;
    if (ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (ts->rank > RAD_MAX_RANK || to->rank > RAD_MAX_RANK ||
        x->rank < 2 || x->rank > RAD_MAX_RANK || y->rank < 2 || y->rank > RAD_MAX_RANK)
        return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->stride[x->rank - 1] != 1 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;

    const int64_t T     = rad_tensor_rows(y);
    const int64_t xrows = rad_tensor_rows(x);
    const int64_t xp    = rad_tensor_row_pitch(x);
    const int64_t yp    = rad_tensor_row_pitch(y);
    if (T < 1 || T > 0x7FFFFFFF / 2 || xrows < 1 || xrows > 0x7FFFFFFF) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(y) != g.y_cols || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (xp < g.K || yp < g.y_cols) return RAD_E_STRIDE;
    int64_t chk_span = 0;
    if (!mul_ok(xrows, xp, &chk_span) || !mul_ok(chk_span, 2, &chk_span) ||
        !mul_ok(T, yp, &chk_span) || !mul_ok(chk_span, 2, &chk_span))
        return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!tok_in && xrows < T) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp % 4) != 0 ||
        !rad_ptr_aligned(y->data, 8) || (yp % 4) != 0 ||
        !rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4))
        return RAD_E_ALIGN;

    BwKtqiMoeArgs q{};
    for (int c = 0; c < n_class; ++c) {
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, c);
        const int64_t Nc = g.N_q[c], Kc = g.K_q[c], yc = gate_up ? Nc / 2 : Nc;
        if (Nc <= 0 || Nc > 0x7FFFFFFF || Kc <= 0 || Kc > 0x7FFFFFFF) return RAD_E_SHAPE;
        q.cls[c].N = static_cast<int32_t>(Nc);
        q.cls[c].K = static_cast<int32_t>(Kc);
        if (need == 0) continue;
        const void** ptrs[KTQI_MP_N] = { &q.cls[c].rec, &q.cls[c].suh, &q.cls[c].suh1,
                                         &q.cls[c].svh, &q.cls[c].dn_suh };
        int64_t* s0s[KTQI_MP_N]      = { &q.cls[c].rec_s0, &q.cls[c].suh_s0, &q.cls[c].suh1_s0,
                                         &q.cls[c].svh_s0, &q.cls[c].dn_suh_s0 };
        for (int p = 0; p < KTQI_MP_N; ++p) {
            const RadTensor* t = tab[c][p];
            if (!t || (p == KTQI_MP_DN_SUH && !g.h_rot)) continue;
            rc = check_wtab_device(t, p, Nc, Kc, yc, g.m, need, s0s[p]);
            if (rc != RAD_OK) return rc;
            *ptrs[p] = t->data;
        }
    }
    for (int c = n_class; c < 4; ++c) q.cls[c] = q.cls[0];

    const int rw = BW_KTQI_MOE_RW;
    const int64_t max_u = bw_ktqi_moe_max_units(T, g.n_expert, rw);
    const int64_t ub    = bw_ktqi_moe_unit_bytes(T, g.n_expert, rw);
    if (ub < 0 || max_u <= 0 || max_u > 65535) return RAD_E_SHAPE;

    const int mats = gate_up ? 2 : 1;
    const bool use_i8 = bw_ktqi_moe_want_i8();
    const bool rot = tok_in || !g.h_rot;
    int64_t xr_stride = 0;
    int64_t reg_b = 0;
    if (use_i8) {
        const int64_t rb = bw_ktqi_moe_a8_row_bytes(g.K);
        if (rb < 0 || !mul_ok(mats, rb, &xr_stride) || !mul_ok(T, xr_stride, &reg_b)) return RAD_E_SHAPE;
        reg_b = bw_ktqi_align256(reg_b);
    } else if (rot) {
        if (!mul_ok(mats, g.K * 2, &xr_stride) || !mul_ok(T, xr_stride, &reg_b)) return RAD_E_SHAPE;
        reg_b = bw_ktqi_align256(reg_b);
    } else {
        if (!mul_ok(xp, 2, &xr_stride)) return RAD_E_SHAPE;
        reg_b = 0;
    }
    if (reg_b < 0 || ub > INT64_MAX - reg_b) return RAD_E_SHAPE;
    const int64_t need_scratch = ub + reg_b;
    if (!a->scratch || a->scratch_bytes < need_scratch) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;

    q.x         = x->data;
    q.y         = y->data;
    q.xr        = (use_i8 || rot) ? static_cast<void*>(static_cast<uint8_t*>(a->scratch) + ub)
                                  : const_cast<void*>(x->data);
    q.sorted    = static_cast<const int32_t*>(ts->data);
    q.off       = static_cast<const int32_t*>(to->data);
    q.units     = static_cast<int32_t*>(a->scratch);
    q.x_pitch   = xp;
    q.y_pitch   = yp;
    q.xr_stride = xr_stride;
    q.T         = static_cast<int32_t>(T);
    q.M_tok     = static_cast<int32_t>(xrows);
    q.n_expert  = static_cast<int32_t>(g.n_expert);
    q.top_k     = static_cast<int32_t>(g.top_k);
    q.n_class   = n_class;
    q.y_cols    = static_cast<int32_t>(g.y_cols);
    q.K_max     = static_cast<int32_t>(g.K);
    q.rw        = rw;
    q.max_units = static_cast<int32_t>(max_u);
    q.m         = g.m;
    q.limit     = g.limit;
    q.op_kind   = gate_up ? 0u : (is_up ? 2u : 1u);
    q.x_bf16    = (x->dtype == RAD_BF16) ? 1u : 0u;
    q.h_rot     = static_cast<uint8_t>(g.h_rot);
    q.rot       = rot ? 1u : 0u;
    q.glu       = static_cast<uint8_t>(g.glu);
    q.use_i8    = use_i8 ? 1u : 0u;

    bw::drain_stale_error("bw_ktqi_moe");
    const cudaStream_t s = bw::to_cuda_stream(stream);

    /* 1. Build units[] and zero trailing rows [off[n_expert], T). */
    const unsigned zero_blocks = static_cast<unsigned>(std::min<int64_t>(64, (T + 7) / 8));
    bw_ktqi_moe_units_kernel<<<1u + zero_blocks, 256, 0, s>>>(q);
    rc = bw::check_cuda(cudaGetLastError());
    if (rc != RAD_OK) return rc;

    /* 2. Prepare rotated activations (f16 or opt-in a8g128). */
    const dim3 prep_grid(static_cast<unsigned>(nkb), static_cast<unsigned>(max_u));
    if (use_i8) {
        bw_ktqi_moe_prep_a8_kernel<<<prep_grid, 256, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
    } else if (rot) {
        bw_ktqi_moe_prep_f16_kernel<<<prep_grid, 256, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
    }

    /* 3. Execute grouped MoE GEMM + epilogue. */
    const dim3 gemm_grid(static_cast<unsigned>(ncb), static_cast<unsigned>(max_u));
    if (use_i8) {
        if (gate_up)    bw_ktqi_moe_i8_imma_kernel<0><<<gemm_grid, 256, 0, s>>>(q);
        else if (is_up) bw_ktqi_moe_i8_imma_kernel<2><<<gemm_grid, 256, 0, s>>>(q);
        else            bw_ktqi_moe_i8_imma_kernel<1><<<gemm_grid, 256, 0, s>>>(q);
        return bw::check_cuda(cudaGetLastError());
    }

    /* Lossless FP16 path: GEMV handles units with nrows <= 4; HMMA handles units with nrows > 4.
     * For small batches where T <= 4, no unit can exceed 4 rows so skip the HMMA launch entirely. */
    if (gate_up) {
        bw_ktqi_moe_f16_gemv_kernel<0><<<gemm_grid, 256, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
        if (T > 4) {
            bw_ktqi_moe_f16_hmma_kernel<0><<<gemm_grid, 256, 0, s>>>(q);
            rc = bw::check_cuda(cudaGetLastError());
        }
    } else if (is_up) {
        bw_ktqi_moe_f16_gemv_kernel<2><<<gemm_grid, 128, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
        if (T > 4) {
            bw_ktqi_moe_f16_hmma_kernel<2><<<gemm_grid, 256, 0, s>>>(q);
            rc = bw::check_cuda(cudaGetLastError());
        }
    } else {
        bw_ktqi_moe_f16_gemv_kernel<1><<<gemm_grid, 128, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
        if (T > 4) {
            bw_ktqi_moe_f16_hmma_kernel<1><<<gemm_grid, 256, 0, s>>>(q);
            rc = bw::check_cuda(cudaGetLastError());
        }
    }
    return rc;
}

}  /* namespace */

/* ================================================================== C launch shims */

extern "C" {

int bw_rad_ktqi_moe_gu (const RadArgs* a, RadStream s) { return launch_moe_common(a, s, KTQI_MOE_GATE_UP); }
int bw_rad_ktqi_moe_dn (const RadArgs* a, RadStream s) { return launch_moe_common(a, s, KTQI_MOE_DOWN); }
int bw_rad_ktqi_moe_up (const RadArgs* a, RadStream s) { return launch_moe_common(a, s, KTQI_MOE_UP); }
int bw_rad_ktqi_moe_gu4(const RadArgs* a, RadStream s) { return launch_moe_common(a, s, KTQI_MOE_GATE_UP4); }
int bw_rad_ktqi_moe_dn4(const RadArgs* a, RadStream s) { return launch_moe_common(a, s, KTQI_MOE_DOWN4); }

int bw_rad_ktqi_moe_dng(const RadArgs* a, RadStream stream) {
    if (!a) return RAD_E_INVAL;
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
    int rc = ktqi_moe_geom_parse(KTQI_MOE_DOWN_GATHER, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (g.cb != KTQI_CB_MAD) return RAD_E_UNSUPPORTED;
    if (a->n_t < KTQI_DNG_EW + 1) return RAD_E_INVAL;

    const RadTensor* x   = rad_arg_in(a, KTQI_DNG_H);
    const RadTensor* ts  = rad_arg_in(a, KTQI_DNG_SORTED);
    const RadTensor* to  = rad_arg_in(a, KTQI_DNG_OFFSET);
    const RadTensor* ew  = rad_arg_in(a, KTQI_DNG_EW);
    const RadTensor* y   = a->n_t > KTQI_DNG_Y    ? rad_arg_in(a, KTQI_DNG_Y)    : nullptr;
    const RadTensor* sh  = a->n_t > KTQI_DNG_SH   ? rad_arg_in(a, KTQI_DNG_SH)   : nullptr;
    const RadTensor* sg  = a->n_t > KTQI_DNG_SG   ? rad_arg_in(a, KTQI_DNG_SG)   : nullptr;
    const RadTensor* inj = a->n_t > KTQI_DNG_INJ  ? rad_arg_in(a, KTQI_DNG_INJ)  : nullptr;
    const RadTensor* hch = a->n_t > KTQI_DNG_HC_H ? rad_arg_in(a, KTQI_DNG_HC_H) : nullptr;
    if (!x || !ts || !to || !ew || !x->data || !ts->data || !to->data || !ew->data)
        return RAD_E_INVAL;
    if (!y && !(g.hc > 0 && inj && hch)) return RAD_E_INVAL;
    if (g.hc < 0 || g.hc > 8 || g.n_expert < 1 || g.n_expert > 0x7FFFFFFF ||
        g.top_k < 1 || g.top_k > 0x7FFFFFFF || g.m < 2 || g.m > 128 || (g.m & 1) != 0)
        return RAD_E_SHAPE;
    const int64_t ncb = g.y_cols >> 7;
    const int64_t nkb = g.K >> 7;
    if (ncb <= 0 || ncb > 65535 || nkb <= 0 || nkb > 65535) return RAD_E_SHAPE;
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    if (g.hc > 0 && (!inj || !hch)) return RAD_E_INVAL;
    if (g.hc == 0 && (inj || hch)) return RAD_E_INVAL;

    const RadTensor* tab[2][KTQI_MP_N] = {};
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < KTQI_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : nullptr;
            if (at->plane[c][p] < 0 || p == KTQI_MP_DN_SUH) continue;
            if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
            if (c == 1) {
                ++n_want;
                if (tab[c][p]) ++n_odd;
            }
        }
    }
    if (n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = n_odd ? 2 : 1;

    if (x->dtype != RAD_F16 || ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (ew->dtype != RAD_F32 && ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (y && (!y->data || y->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (sh && (!sh->data || !sg->data || sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (inj && (!inj->data || !hch->data || inj->dtype != RAD_BF16 || hch->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (ts->rank > RAD_MAX_RANK || to->rank > RAD_MAX_RANK ||
        x->rank < 2 || x->rank > RAD_MAX_RANK || ew->rank < 2 || ew->rank > RAD_MAX_RANK)
        return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->stride[x->rank - 1] != 1 || ew->stride[ew->rank - 1] != 1)
        return RAD_E_STRIDE;

    const int64_t M = rad_tensor_rows(ew);
    int64_t T = 0;
    if (M < 1 || M > 0x7FFFFFFF || !bw::grid_fits_1d(M) ||
        !mul_ok(M, g.top_k, &T) || T < 1 || T > 0x7FFFFFFF / 2)
        return RAD_E_SHAPE;
    const int64_t xrows = rad_tensor_rows(x);
    const int64_t xp    = rad_tensor_row_pitch(x);
    const int64_t ewp   = rad_tensor_row_pitch(ew);
    if (xrows < T || rad_tensor_lastdim(x) < g.K || rad_tensor_lastdim(ew) < g.top_k) return RAD_E_SHAPE;
    if (xp < g.K || ewp < g.top_k) return RAD_E_STRIDE;
    int64_t chk_span = 0;
    const int64_t ew_eb = (ew->dtype == RAD_F32) ? 4 : 2;
    if (!mul_ok(xrows, xp, &chk_span) || !mul_ok(chk_span, 2, &chk_span) ||
        !mul_ok(M, ewp, &chk_span) || !mul_ok(chk_span, ew_eb, &chk_span))
        return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp % 4) != 0 ||
        !rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4) ||
        !rad_ptr_aligned(ew->data, ew_eb))
        return RAD_E_ALIGN;

    int64_t yp = 0, shp = 0, sgp = 0, injp = 0, hcp = 0;
    if (y) {
        if (y->rank < 2 || y->rank > RAD_MAX_RANK) return RAD_E_SHAPE;
        if (y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
        if (rad_tensor_rows(y) < M || rad_tensor_lastdim(y) != g.y_cols) return RAD_E_SHAPE;
        yp = rad_tensor_row_pitch(y);
        if (yp < g.y_cols) return RAD_E_STRIDE;
        if (!mul_ok(M, yp, &chk_span) || !mul_ok(chk_span, 2, &chk_span)) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(y->data, 8) || (yp % 4) != 0) return RAD_E_ALIGN;
    }
    if (sh) {
        if (sh->rank < 2 || sh->rank > RAD_MAX_RANK || sg->rank < 1 || sg->rank > RAD_MAX_RANK)
            return RAD_E_SHAPE;
        if (sh->stride[sh->rank - 1] != 1 || sg->stride[sg->rank - 1] != 1)
            return RAD_E_STRIDE;
        const int64_t sg_rows = (sg->rank == 1) ? sg->shape[0]
                                                : (rad_tensor_lastdim(sg) > 0 ? rad_tensor_rows(sg) : 0);
        if (rad_tensor_rows(sh) < M || rad_tensor_lastdim(sh) != g.y_cols || sg_rows < M)
            return RAD_E_SHAPE;
        shp = rad_tensor_row_pitch(sh);
        sgp = sg->rank >= 2 ? rad_tensor_row_pitch(sg) : 1;
        if (shp < g.y_cols || sgp < 1) return RAD_E_STRIDE;
        if (!mul_ok(M, shp, &chk_span) || !mul_ok(chk_span, 2, &chk_span) ||
            !mul_ok(M, sgp, &chk_span) || !mul_ok(chk_span, 2, &chk_span))
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(sh->data, 8) || (shp % 4) != 0 || !rad_ptr_aligned(sg->data, 2))
            return RAD_E_ALIGN;
    }
    if (inj) {
        int64_t hc_cols = 0;
        if (!mul_ok(static_cast<int64_t>(g.hc), g.y_cols, &hc_cols)) return RAD_E_SHAPE;
        if (inj->rank < 2 || inj->rank > RAD_MAX_RANK || hch->rank < 2 || hch->rank > RAD_MAX_RANK)
            return RAD_E_SHAPE;
        if (inj->stride[inj->rank - 1] != 1 || hch->stride[hch->rank - 1] != 1)
            return RAD_E_STRIDE;
        if (rad_tensor_rows(inj) < M || rad_tensor_lastdim(inj) < g.hc ||
            rad_tensor_rows(hch) < M || rad_tensor_lastdim(hch) != hc_cols)
            return RAD_E_SHAPE;
        injp = rad_tensor_row_pitch(inj);
        hcp  = rad_tensor_row_pitch(hch);
        if (injp < g.hc || hcp < hc_cols) return RAD_E_STRIDE;
        if (!mul_ok(M, injp, &chk_span) || !mul_ok(chk_span, 2, &chk_span) ||
            !mul_ok(M, hcp, &chk_span) || !mul_ok(chk_span, 2, &chk_span))
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(inj->data, 2) || !rad_ptr_aligned(hch->data, 8) || (hcp % 4) != 0)
            return RAD_E_ALIGN;
    }

    BwKtqiMoeArgs q{};
    for (int c = 0; c < n_class; ++c) {
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, c);
        q.cls[c].N = static_cast<int32_t>(g.N);
        q.cls[c].K = static_cast<int32_t>(g.K);
        if (need == 0) continue;
        const void** ptrs[KTQI_MP_N] = { &q.cls[c].rec, &q.cls[c].suh, &q.cls[c].suh1,
                                         &q.cls[c].svh, &q.cls[c].dn_suh };
        int64_t* s0s[KTQI_MP_N]      = { &q.cls[c].rec_s0, &q.cls[c].suh_s0, &q.cls[c].suh1_s0,
                                         &q.cls[c].svh_s0, &q.cls[c].dn_suh_s0 };
        for (int p = 0; p < KTQI_MP_N; ++p) {
            const RadTensor* t = tab[c][p];
            if (!t || p == KTQI_MP_DN_SUH) continue;
            rc = check_wtab_device(t, p, g.N, g.K, g.y_cols, g.m, need, s0s[p]);
            if (rc != RAD_OK) return rc;
            *ptrs[p] = t->data;
        }
    }
    for (int c = n_class; c < 4; ++c) q.cls[c] = q.cls[0];

    const int rw = BW_KTQI_MOE_RW;
    const int64_t max_u = bw_ktqi_moe_max_units(T, g.n_expert, rw);
    const int64_t ub    = bw_ktqi_moe_unit_bytes(T, g.n_expert, rw);
    if (ub < 0 || max_u <= 0 || max_u > 65535) return RAD_E_SHAPE;

    const bool use_i8 = bw_ktqi_moe_want_i8();
    const bool rot = !g.h_rot;
    int64_t xr_stride = 0, reg_b = 0;
    if (use_i8) {
        xr_stride = bw_ktqi_moe_a8_row_bytes(g.K);
        if (xr_stride < 0 || !mul_ok(T, xr_stride, &reg_b)) return RAD_E_SHAPE;
        reg_b = bw_ktqi_align256(reg_b);
    } else if (rot) {
        xr_stride = g.K * 2;
        if (!mul_ok(T, xr_stride, &reg_b)) return RAD_E_SHAPE;
        reg_b = bw_ktqi_align256(reg_b);
    } else {
        if (!mul_ok(xp, 2, &xr_stride)) return RAD_E_SHAPE;
        reg_b = 0;
    }

    int64_t acc_b = 0;
    if (!mul_ok(M, g.y_cols, &acc_b) || !mul_ok(acc_b, 4, &acc_b)) return RAD_E_SHAPE;
    acc_b = bw_ktqi_align256(acc_b);
    const int64_t ovf_b = bw_ktqi_align256(bw_ktqi_moe_ovf_bytes());
    if (reg_b < 0 || acc_b < 0 || ovf_b < 0) return RAD_E_SHAPE;
    if (ub > INT64_MAX - reg_b || ub + reg_b > INT64_MAX - acc_b ||
        ub + reg_b + acc_b > INT64_MAX - ovf_b)
        return RAD_E_SHAPE;
    const int64_t need_scratch = ub + reg_b + acc_b + ovf_b;
    if (!a->scratch || a->scratch_bytes < need_scratch) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;

    uint8_t* const sc_base = static_cast<uint8_t*>(a->scratch);
    int32_t* const acc_i32 = reinterpret_cast<int32_t*>(sc_base + ub + reg_b);
    void*    const ovf_ptr = static_cast<void*>(sc_base + ub + reg_b + acc_b);

    q.x         = x->data;
    q.y         = y ? y->data : static_cast<void*>(acc_i32);
    q.xr        = (use_i8 || rot) ? static_cast<void*>(sc_base + ub) : const_cast<void*>(x->data);
    q.sorted    = static_cast<const int32_t*>(ts->data);
    q.off       = static_cast<const int32_t*>(to->data);
    q.units     = reinterpret_cast<int32_t*>(sc_base);
    q.ew        = ew->data;
    q.acc_i32   = acc_i32;
    q.ovf       = ovf_ptr;
    q.x_pitch   = xp;
    q.y_pitch   = y ? yp : g.y_cols;
    q.xr_stride = xr_stride;
    q.ew_pitch  = ewp;
    q.T         = static_cast<int32_t>(T);
    q.M_tok     = static_cast<int32_t>(M);
    q.n_expert  = static_cast<int32_t>(g.n_expert);
    q.top_k     = static_cast<int32_t>(g.top_k);
    q.n_class   = n_class;
    q.y_cols    = static_cast<int32_t>(g.y_cols);
    q.K_max     = static_cast<int32_t>(g.K);
    q.rw        = rw;
    q.max_units = static_cast<int32_t>(max_u);
    q.m         = g.m;
    q.op_kind   = 3u;
    q.x_bf16    = 0u;
    q.h_rot     = static_cast<uint8_t>(g.h_rot);
    q.rot       = rot ? 1u : 0u;
    q.ew_f32    = (ew->dtype == RAD_F32) ? 1u : 0u;
    q.use_i8    = use_i8 ? 1u : 0u;

    bw::drain_stale_error("bw_ktqi_moe_dng");
    const cudaStream_t s = bw::to_cuda_stream(stream);

    /* 1. Units + zero acc_i32 & ovf_cnt. */
    const unsigned zero_blocks = static_cast<unsigned>(
        std::min<int64_t>(256, std::max<int64_t>(1, (M * g.y_cols + 255) / 256)));
    bw_ktqi_moe_units_kernel<<<1u + zero_blocks, 256, 0, s>>>(q);
    rc = bw::check_cuda(cudaGetLastError());
    if (rc != RAD_OK) return rc;

    /* 2. Prep (if needed). */
    const dim3 prep_grid(static_cast<unsigned>(nkb), static_cast<unsigned>(max_u));
    if (use_i8) {
        bw_ktqi_moe_prep_a8_kernel<<<prep_grid, 256, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
    } else if (rot) {
        bw_ktqi_moe_prep_f16_kernel<<<prep_grid, 256, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
    }

    /* 3. Down GEMM + deterministic fixed-point int32 gather. */
    const dim3 gemm_grid(static_cast<unsigned>(ncb), static_cast<unsigned>(max_u));
    if (use_i8) {
        bw_ktqi_moe_i8_imma_kernel<3><<<gemm_grid, 256, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
    } else {
        bw_ktqi_moe_f16_gemv_kernel<3><<<gemm_grid, 128, 0, s>>>(q);
        rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
        if (T > 4) {
            bw_ktqi_moe_f16_hmma_kernel<3><<<gemm_grid, 256, 0, s>>>(q);
            rc = bw::check_cuda(cudaGetLastError());
            if (rc != RAD_OK) return rc;
        }
    }

    /* 4. Finalize: fixed-point -> f32 + ovf + optional shared + optional y + optional HC write. */
    BwKtqiMoeFinalizeArgs fin{};
    fin.acc_i32   = acc_i32;
    fin.ovf       = ovf_ptr;
    fin.sh        = sh ? static_cast<const uint16_t*>(sh->data) : nullptr;
    fin.sg        = sg ? static_cast<const uint16_t*>(sg->data) : nullptr;
    fin.y         = y ? static_cast<uint16_t*>(y->data) : nullptr;
    fin.inj       = inj ? static_cast<const uint16_t*>(inj->data) : nullptr;
    fin.hc_h      = hch ? static_cast<uint16_t*>(hch->data) : nullptr;
    fin.sh_pitch  = shp;
    fin.sg_pitch  = sgp;
    fin.y_pitch   = yp;
    fin.inj_pitch = injp;
    fin.hc_pitch  = hcp;
    fin.M         = static_cast<int32_t>(M);
    fin.N         = static_cast<int32_t>(g.y_cols);
    fin.hc        = g.hc;
    fin.sig       = g.sig;

    bw_ktqi_moe_dng_finalize_kernel<<<static_cast<unsigned>(M), 256, 0, s>>>(fin);
    return bw::check_cuda(cudaGetLastError());
}

int bw_rad_embed_ktqi(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t != 5) return RAD_E_INVAL;
    const int64_t ne = rad_param_geti(a->p, a->n_p, "n_embd", 0);
    const int64_t nv = rad_param_geti(a->p, a->n_p, "n_vocab", 0);
    const int32_t m  = static_cast<int32_t>(rad_param_geti(a->p, a->n_p, "m", 0));
    const int32_t cb = ktqi_codebook_from_name(rad_param_gets(a->p, a->n_p, "codebook", ""));
    const int32_t r16 = static_cast<int32_t>(rad_param_geti(a->p, a->n_p, "r16", 0));
    if (ne <= 0 || (ne % 128) != 0 || nv <= 0 || (nv % 128) != 0 ||
        !ktqi_rate_ok(m) || cb != KTQI_CB_MAD || (r16 != 0 && r16 != 1))
        return RAD_E_SHAPE;

    const RadTensor* tk = rad_arg_in(a, 0);
    const RadTensor* r  = rad_arg_in(a, 1);
    const RadTensor* su = rad_arg_in(a, 2);
    const RadTensor* sv = rad_arg_in(a, 3);
    const RadTensor* x  = rad_arg_in(a, 4);
    if (!tk || !r || !su || !sv || !x || !tk->data || !r->data || !su->data || !sv->data || !x->data)
        return RAD_E_INVAL;
    if (tk->dtype != RAD_I32 || r->dtype != RAD_U32 || su->dtype != RAD_F16 ||
        sv->dtype != RAD_F16 || x->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (tk->rank < 1 || tk->rank > RAD_MAX_RANK ||
        r->rank > RAD_MAX_RANK || su->rank > RAD_MAX_RANK || sv->rank > RAD_MAX_RANK)
        return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(tk) || !rad_tensor_is_contiguous(r) ||
        !rad_tensor_is_contiguous(su) || !rad_tensor_is_contiguous(sv))
        return RAD_E_STRIDE;

    if (!rad_ptr_aligned(tk->data, 4) || !rad_ptr_aligned(r->data, 4) ||
        !rad_ptr_aligned(su->data, 2) || !rad_ptr_aligned(sv->data, 2) || !rad_ptr_aligned(x->data, 2))
        return RAD_E_ALIGN;

    int64_t M = 1;
    for (uint32_t i = 0; i < tk->rank; ++i) {
        if (tk->shape[i] < 0 || !mul_ok(M, tk->shape[i], &M)) return RAD_E_SHAPE;
    }
    if (M <= 0) return RAD_OK;
    if (M > 0x7FFFFFFFLL || (ne >> 7) > 65535) return RAD_E_SHAPE;
    const int64_t rw = ktqi_row_words(ne, m);
    if (r->rank != 2 || r->shape[0] != nv / 16 || r->shape[1] != rw) return RAD_E_SHAPE;
    if (rad_tensor_numel(su) != ne || rad_tensor_numel(sv) != nv) return RAD_E_SHAPE;
    int64_t x_pitch = 0, chk_x = 0;
    if (x->rank == 2) {
        if (x->shape[0] < M || x->shape[1] != ne) return RAD_E_SHAPE;
        if (x->stride[1] != 1 || x->stride[0] < ne) return RAD_E_STRIDE;
        x_pitch = x->stride[0];
    } else if (x->rank == 3) {
        if (x->shape[0] < 0 || x->shape[1] <= 0 || x->shape[2] <= 0) return RAD_E_SHAPE;
        int64_t d12 = 0, d01 = 0;
        if (x->shape[0] >= M && mul_ok(x->shape[1], x->shape[2], &d12) && d12 == ne) {
            if (x->stride[2] != 1 || x->stride[1] != x->shape[2] || x->stride[0] < ne) return RAD_E_STRIDE;
            x_pitch = x->stride[0];
        } else if (x->shape[2] == ne && mul_ok(x->shape[0], x->shape[1], &d01) && d01 >= M &&
                   rad_tensor_is_contiguous(x)) {
            x_pitch = ne;
        } else {
            return RAD_E_SHAPE;
        }
    } else {
        return RAD_E_SHAPE;
    }
    if (!mul_ok(M, x_pitch, &chk_x)) return RAD_E_SHAPE;

    BwEmbedKtqiCall c{};
    c.tokens    = static_cast<const int32_t*>(tk->data);
    c.record    = static_cast<const uint32_t*>(r->data);
    c.row_words = rw;
    c.suh       = static_cast<const uint16_t*>(su->data);
    c.svh       = static_cast<const uint16_t*>(sv->data);
    c.x         = static_cast<uint16_t*>(x->data);
    c.x_pitch   = x_pitch;
    c.M         = M;
    c.n_embd    = ne;
    c.n_vocab   = nv;
    c.m         = m;
    c.r16       = r16;

    bw::drain_stale_error("bw_rad_embed_ktqi");
    const cudaStream_t s = bw::to_cuda_stream(stream);
    if (M <= kEmbedKtqiDedupM) {
        const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(ne >> 7));
        bw_embed_ktqi_cols_kernel<<<grid, 256, 0, s>>>(c);
        return bw::check_cuda(cudaGetLastError());
    }
    unsigned splits = 1u;
    const int ng = static_cast<int>(ne >> 7);
    while (M * static_cast<int64_t>(splits) < 256LL && ng >= static_cast<int>(splits * 2u)) splits <<= 1;
    const dim3 grid_rows(static_cast<unsigned>(M), splits);
    bw_embed_ktqi_rows_kernel<<<grid_rows, 256, 0, s>>>(c);
    const int rc = bw::check_cuda(cudaGetLastError());
    if (rc != RAD_OK) return rc;
    bw_embed_ktqi_copy_kernel<<<static_cast<unsigned>(M), 256, 0, s>>>(c);
    return bw::check_cuda(cudaGetLastError());
}

int bw_rad_embed_tq(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t != 5) return RAD_E_INVAL;
    static const uint32_t kCodeDt[9] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    const int64_t ne   = rad_param_geti(a->p, a->n_p, "n_embd", 0);
    const int64_t nv   = rad_param_geti(a->p, a->n_p, "n_vocab", 0);
    const int32_t bits = static_cast<int32_t>(rad_param_geti(a->p, a->n_p, "bits", 0));
    if (ne <= 0 || (ne % 128) != 0 || nv <= 0 || bits < 1 || bits > 8) return RAD_E_SHAPE;

    const RadTensor* tk = rad_arg_in(a, 0);
    const RadTensor* c  = rad_arg_in(a, 1);
    const RadTensor* s  = rad_arg_in(a, 2);
    const RadTensor* t  = rad_arg_in(a, 3);
    const RadTensor* x  = rad_arg_in(a, 4);
    if (!tk || !c || !s || !t || !x || !tk->data || !c->data || !s->data || !t->data || !x->data)
        return RAD_E_INVAL;
    if (tk->dtype != RAD_I32 || c->dtype != kCodeDt[bits] || s->dtype != RAD_BF16 ||
        t->dtype != RAD_F32 || x->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (tk->rank < 1 || tk->rank > RAD_MAX_RANK ||
        c->rank > RAD_MAX_RANK || s->rank > RAD_MAX_RANK || t->rank > RAD_MAX_RANK)
        return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(tk) || !rad_tensor_is_contiguous(c) ||
        !rad_tensor_is_contiguous(s) || !rad_tensor_is_contiguous(t))
        return RAD_E_STRIDE;

    if (!rad_ptr_aligned(tk->data, 4) || !rad_ptr_aligned(s->data, 2) ||
        !rad_ptr_aligned(t->data, 4) || !rad_ptr_aligned(x->data, 2))
        return RAD_E_ALIGN;

    int64_t M = 1;
    for (uint32_t i = 0; i < tk->rank; ++i) {
        if (tk->shape[i] < 0 || !mul_ok(M, tk->shape[i], &M)) return RAD_E_SHAPE;
    }
    if (M <= 0) return RAD_OK;
    if (M > 0x7FFFFFFFLL) return RAD_E_SHAPE;
    int64_t c_need = 0, s_need = 0, x_pitch = 0, chk_x = 0;
    if (!mul_ok(nv, ne, &c_need) || !mul_ok(nv, ne >> 7, &s_need)) return RAD_E_SHAPE;
    if (rad_tensor_numel(c) != c_need || rad_tensor_numel(s) != s_need) return RAD_E_SHAPE;
    if (rad_tensor_numel(t) != (static_cast<int64_t>(1) << bits)) return RAD_E_SHAPE;
    if (x->rank == 2) {
        if (x->shape[0] < M || x->shape[1] != ne) return RAD_E_SHAPE;
        if (x->stride[1] != 1 || x->stride[0] < ne) return RAD_E_STRIDE;
        x_pitch = x->stride[0];
    } else if (x->rank == 3) {
        if (x->shape[0] < 0 || x->shape[1] <= 0 || x->shape[2] <= 0) return RAD_E_SHAPE;
        int64_t d12 = 0, d01 = 0;
        if (x->shape[0] >= M && mul_ok(x->shape[1], x->shape[2], &d12) && d12 == ne) {
            if (x->stride[2] != 1 || x->stride[1] != x->shape[2] || x->stride[0] < ne) return RAD_E_STRIDE;
            x_pitch = x->stride[0];
        } else if (x->shape[2] == ne && mul_ok(x->shape[0], x->shape[1], &d01) && d01 >= M &&
                   rad_tensor_is_contiguous(x)) {
            x_pitch = ne;
        } else {
            return RAD_E_SHAPE;
        }
    } else {
        return RAD_E_SHAPE;
    }
    if (!mul_ok(M, x_pitch, &chk_x)) return RAD_E_SHAPE;

    BwEmbedTqCall q{};
    q.tokens          = static_cast<const int32_t*>(tk->data);
    q.codes           = static_cast<const uint8_t*>(c->data);
    q.codes_row_bytes = (ne >> 3) * bits;
    q.scale           = static_cast<const uint16_t*>(s->data);
    q.table           = static_cast<const float*>(t->data);
    q.x               = static_cast<uint16_t*>(x->data);
    q.x_pitch         = x_pitch;
    q.M               = M;
    q.n_embd          = ne;
    q.n_vocab         = nv;
    q.bits            = bits;

    bw::drain_stale_error("bw_rad_embed_tq");
    bw_embed_tq_kernel<<<static_cast<unsigned>(M), 128, 0, bw::to_cuda_stream(stream)>>>(q);
    return bw::check_cuda(cudaGetLastError());
}

}  /* extern "C" */
