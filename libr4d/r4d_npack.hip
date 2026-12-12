/* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni npack v1 Universal Ring Bus Kernels. */
// r4d_npack.hip -- Fused RDNA4 (gfx1201, Wave32) HIP kernels for npack v1 Universal Ring Bus.
//
// Implements the 3-kernel multi-WG RDNA4 pipeline + zero-sync CAST router gate (PassTape / HIP
// Graph safe, chained-safe via r4d_chain_wait/r4d_chain_done, 0 host syncs, 0 ABI-50 changes):
//   1. hc_npack_socket_q_bf16      : Multi-WG W_query_out + constrained hc_read pooling +
//                                    RMSNorm(h_bar) - mu_s centering (+ optional L2 norm).
//   2. hc_npack_bus_eval_bf16      : Bus-space multi-ring evaluation fusing open-addressed u64
//                                    Engram HT lookup + hard-zero silence gate, KVMem cosine +
//                                    NULL softmax + V-read early-exit, fp16 row_scales, and
//                                    optional bus-space norm pre-clamp (parallel across rings
//                                    when scratch is supplied).
//   3. hc_npack_socket_inject_bf16 : Multi-WG W_value_in * RMS(h_bar) + per-stream stream_scale
//                                    + exact post-broadcast per-stream residual norm cap
//                                    ||delta_{s,c}||_2 <= rho * ||h_{s,c}||_2 + BF16 residual add
//                                    (bit-exact 0.000000 no-op skip on silent/inactive rows).
//   4. hc_npack_cast_gate_bf16     : Zero-sync prefill-last CAST gate latching seq_active bits.

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"
#include "npack_wire.h"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

static constexpr uint32_t kWave32         = 32u;
static constexpr uint32_t kThreads        = 256u;
static constexpr uint32_t kWaves          = kThreads / kWave32; /* 8 waves */
static constexpr uint32_t kBusThreads     = 512u;
static constexpr uint32_t kBusWaves       = kBusThreads / kWave32; /* 16 waves for latency hiding in K2 */
static constexpr uint32_t kQRowsPerWave   = 2u;
static constexpr uint32_t kQRowsPerWG     = kWaves * kQRowsPerWave; /* 16 rows/WG -> 32 WGs at d_ring=512 */
static constexpr uint32_t kVRowsPerWave   = 4u;
static constexpr uint32_t kVRowsPerWG     = kWaves * kVRowsPerWave; /* 32 rows/WG -> 64 WGs at d_core=2048 */
static constexpr uint32_t kMaxGridY       = 65535u;
static constexpr uint32_t kMaxLdsCore     = 4096u; /* 16 KiB LDS -> covers Qwen4 (2048), Gemma4 (2816), Llama (4096) */
static constexpr uint32_t kMaxLdsRing     = 1024u; /* 4 KiB LDS -> covers d_ring=512 and 1024 */
static constexpr uint32_t kMaxLdsDe       = 512u;  /* 2 KiB LDS -> covers d_e=256 and 512 */
static constexpr uint32_t kMaxLdsKv       = 512u;  /* 2 KiB LDS -> covers M_kv=128..512 fast path */
static constexpr uint32_t kBusSplitMaxM   = 16u;   /* Multi-WG K2 split active for decode/verify M<=16 */
static constexpr uint32_t kMaxBusSplits   = 16u;   /* Up to 16 WGs/ring in K2a (16 WGs for 1R, 32 for 4R) */
static constexpr uint32_t kBusVSplits     = 8u;    /* 8 WGs/row in K2b (64 cols/WG at d_ring=512) */

static inline uint32_t npk_bus_splits_for(uint32_t n_rings) {
    if (n_rings <= 1u) return 16u;
    if (n_rings <= 4u) return 8u;
    return 4u;
}

static inline bool npk_chain(const RadArgs* a, long rows) {
    return r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(rows);
}

static inline int npk_rc(int rc) { return rc == RAD_OK ? RAD_OK : R4D_NO(RAD_E_DEVICE); }

static inline bool npk_u32_ok(long long v) {
    return v >= 0 && v <= (long long)UINT32_MAX;
}

static inline uint32_t npk_grid_y(uint32_t m) {
    return m < kMaxGridY ? m : kMaxGridY;
}

static inline int64_t npk_align64(int64_t x) {
    return (x + 63) & ~int64_t(63);
}

template <uint32_t NW = kWaves>
__device__ __forceinline__ float npk_block_sum(float v, float* s_red, uint32_t tid) {
    v = r4d_wave_sum(v);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
    __syncthreads();
    float out = (tid < NW) ? s_red[tid] : 0.0f;
    if (tid < kWave32) {
        out = r4d_wave_sum(out);
        if (tid == 0u) s_red[0] = out;
    }
    __syncthreads();
    return s_red[0];
}

template <uint32_t NW = kWaves>
__device__ __forceinline__ float npk_block_max(float v, float* s_red, uint32_t tid) {
    v = r4d_wave_max(v);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
    __syncthreads();
    float out = (tid < NW) ? s_red[tid] : -INFINITY;
    if (tid < kWave32) {
        out = r4d_wave_max(out);
        if (tid == 0u) s_red[0] = out;
    }
    __syncthreads();
    return s_red[0];
}

/* Dual-row BF16 x F32(LDS) dot product: reads s_x once per 8 elements, dots 2 rows in parallel. */
__device__ __forceinline__ void npk_dot2_bf16_lds(
    const uint16_t* __restrict__ w0, const uint16_t* __restrict__ w1,
    const float* __restrict__ s_x, uint32_t n, uint32_t lane,
    float& out0, float& out1) {
    float a0 = 0.0f, a1 = 0.0f;
    const bool aligned16 = ((((uintptr_t)w0) & 15u) == 0u) &&
                           ((((uintptr_t)w1) & 15u) == 0u) && ((n & 7u) == 0u);
    if (aligned16) {
        const uint32_t n8 = n >> 3;
        for (uint32_t i8 = lane; i8 < n8; i8 += kWave32) {
            const uint32_t c0 = i8 << 3;
            const uint4 v0 = *reinterpret_cast<const uint4*>(w0 + c0);
            const uint4 v1 = *reinterpret_cast<const uint4*>(w1 + c0);
            const float* xp = s_x + c0;
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            a0 += bf16w_lo(v0.x) * x0 + bf16w_hi(v0.x) * x1
                + bf16w_lo(v0.y) * x2 + bf16w_hi(v0.y) * x3
                + bf16w_lo(v0.z) * x4 + bf16w_hi(v0.z) * x5
                + bf16w_lo(v0.w) * x6 + bf16w_hi(v0.w) * x7;
            a1 += bf16w_lo(v1.x) * x0 + bf16w_hi(v1.x) * x1
                + bf16w_lo(v1.y) * x2 + bf16w_hi(v1.y) * x3
                + bf16w_lo(v1.z) * x4 + bf16w_hi(v1.z) * x5
                + bf16w_lo(v1.w) * x6 + bf16w_hi(v1.w) * x7;
        }
    } else {
        for (uint32_t i = lane; i < n; i += kWave32) {
            const float xv = s_x[i];
            a0 += rad_npack_bf16_to_f32(w0[i]) * xv;
            a1 += rad_npack_bf16_to_f32(w1[i]) * xv;
        }
    }
    out0 = r4d_wave_sum(a0);
    out1 = r4d_wave_sum(a1);
}

__device__ __forceinline__ void npk_dot2_norm_bf16_lds(
    const uint16_t* __restrict__ k0_row, const uint16_t* __restrict__ k1_row,
    const float* __restrict__ s_q, uint32_t n, uint32_t lane,
    float& dot0, float& ks0, float& dot1, float& ks1) {
    float d0 = 0.0f, s0 = 0.0f, d1 = 0.0f, s1 = 0.0f;
    const bool aligned16 = ((((uintptr_t)k0_row) & 15u) == 0u) &&
                           ((((uintptr_t)k1_row) & 15u) == 0u) && ((n & 7u) == 0u);
    if (aligned16) {
        const uint32_t n8 = n >> 3;
        for (uint32_t i8 = lane; i8 < n8; i8 += kWave32) {
            const uint32_t c0 = i8 << 3;
            const uint4 v0 = *reinterpret_cast<const uint4*>(k0_row + c0);
            const uint4 v1 = *reinterpret_cast<const uint4*>(k1_row + c0);
            const float* qp = s_q + c0;
            const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float q4 = qp[4], q5 = qp[5], q6 = qp[6], q7 = qp[7];
            const float a0 = bf16w_lo(v0.x), a1 = bf16w_hi(v0.x);
            const float a2 = bf16w_lo(v0.y), a3 = bf16w_hi(v0.y);
            const float a4 = bf16w_lo(v0.z), a5 = bf16w_hi(v0.z);
            const float a6 = bf16w_lo(v0.w), a7 = bf16w_hi(v0.w);
            d0 += a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3 + a4 * q4 + a5 * q5 + a6 * q6 + a7 * q7;
            s0 += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
            const float b0 = bf16w_lo(v1.x), b1 = bf16w_hi(v1.x);
            const float b2 = bf16w_lo(v1.y), b3 = bf16w_hi(v1.y);
            const float b4 = bf16w_lo(v1.z), b5 = bf16w_hi(v1.z);
            const float b6 = bf16w_lo(v1.w), b7 = bf16w_hi(v1.w);
            d1 += b0 * q0 + b1 * q1 + b2 * q2 + b3 * q3 + b4 * q4 + b5 * q5 + b6 * q6 + b7 * q7;
            s1 += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3 + b4 * b4 + b5 * b5 + b6 * b6 + b7 * b7;
        }
    } else {
        for (uint32_t i = lane; i < n; i += kWave32) {
            const float qv = s_q[i];
            const float a = rad_npack_bf16_to_f32(k0_row[i]);
            const float b = rad_npack_bf16_to_f32(k1_row[i]);
            d0 += a * qv; s0 += a * a;
            d1 += b * qv; s1 += b * b;
        }
    }
    dot0 = r4d_wave_sum(d0); ks0 = r4d_wave_sum(s0);
    dot1 = r4d_wave_sum(d1); ks1 = r4d_wave_sum(s1);
}

__device__ __forceinline__ float npk_dot_bf16_lds(
    const uint16_t* __restrict__ w_row, const float* __restrict__ s_x, uint32_t n, uint32_t lane) {
    float acc = 0.0f;
    const bool aligned16 = ((((uintptr_t)w_row) & 15u) == 0u) && ((n & 7u) == 0u);
    if (aligned16) {
        const uint32_t n8 = n >> 3;
        uint32_t i8 = lane;
        for (; i8 + kWave32 < n8; i8 += kWave32 * 2u) {
            const uint32_t c0 = i8 << 3;
            const uint32_t c1 = (i8 + kWave32) << 3;
            const uint4 v0 = *reinterpret_cast<const uint4*>(w_row + c0);
            const uint4 v1 = *reinterpret_cast<const uint4*>(w_row + c1);
            const float* x0 = s_x + c0;
            const float* x1 = s_x + c1;
            acc += bf16w_lo(v0.x) * x0[0] + bf16w_hi(v0.x) * x0[1]
                 + bf16w_lo(v0.y) * x0[2] + bf16w_hi(v0.y) * x0[3]
                 + bf16w_lo(v0.z) * x0[4] + bf16w_hi(v0.z) * x0[5]
                 + bf16w_lo(v0.w) * x0[6] + bf16w_hi(v0.w) * x0[7];
            acc += bf16w_lo(v1.x) * x1[0] + bf16w_hi(v1.x) * x1[1]
                 + bf16w_lo(v1.y) * x1[2] + bf16w_hi(v1.y) * x1[3]
                 + bf16w_lo(v1.z) * x1[4] + bf16w_hi(v1.z) * x1[5]
                 + bf16w_lo(v1.w) * x1[6] + bf16w_hi(v1.w) * x1[7];
        }
        for (; i8 < n8; i8 += kWave32) {
            const uint32_t c0 = i8 << 3;
            const uint4 v0 = *reinterpret_cast<const uint4*>(w_row + c0);
            const float* x0 = s_x + c0;
            acc += bf16w_lo(v0.x) * x0[0] + bf16w_hi(v0.x) * x0[1]
                 + bf16w_lo(v0.y) * x0[2] + bf16w_hi(v0.y) * x0[3]
                 + bf16w_lo(v0.z) * x0[4] + bf16w_hi(v0.z) * x0[5]
                 + bf16w_lo(v0.w) * x0[6] + bf16w_hi(v0.w) * x0[7];
        }
    } else {
        for (uint32_t i = lane; i < n; i += kWave32) {
            acc += rad_npack_bf16_to_f32(w_row[i]) * s_x[i];
        }
    }
    return r4d_wave_sum(acc);
}

__device__ __forceinline__ float npk_dot_f32_lds(
    const float* __restrict__ w_row, const float* __restrict__ s_x, uint32_t n, uint32_t lane) {
    float acc = 0.0f;
    for (uint32_t i = lane; i < n; i += kWave32) {
        acc += w_row[i] * s_x[i];
    }
    return r4d_wave_sum(acc);
}

__device__ __forceinline__ void npk_dot_norm_bf16_lds(
    const uint16_t* __restrict__ k_row, const float* __restrict__ s_q, uint32_t n, uint32_t lane,
    float& out_dot, float& out_ks) {
    float dot = 0.0f;
    float ks  = 0.0f;
    const bool aligned16 = ((((uintptr_t)k_row) & 15u) == 0u) && ((n & 7u) == 0u);
    if (aligned16) {
        const uint32_t n8 = n >> 3;
        for (uint32_t i8 = lane; i8 < n8; i8 += kWave32) {
            const uint32_t c0 = i8 << 3;
            const uint4 v = *reinterpret_cast<const uint4*>(k_row + c0);
            const float* q = s_q + c0;
            const float k0 = bf16w_lo(v.x), k1 = bf16w_hi(v.x);
            const float k2 = bf16w_lo(v.y), k3 = bf16w_hi(v.y);
            const float k4 = bf16w_lo(v.z), k5 = bf16w_hi(v.z);
            const float k6 = bf16w_lo(v.w), k7 = bf16w_hi(v.w);
            dot += k0 * q[0] + k1 * q[1] + k2 * q[2] + k3 * q[3]
                 + k4 * q[4] + k5 * q[5] + k6 * q[6] + k7 * q[7];
            ks  += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3
                 + k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7;
        }
    } else {
        for (uint32_t i = lane; i < n; i += kWave32) {
            const float kv = rad_npack_bf16_to_f32(k_row[i]);
            dot += kv * s_q[i];
            ks  += kv * kv;
        }
    }
    out_dot = r4d_wave_sum(dot);
    out_ks  = r4d_wave_sum(ks);
}

/* ================================================================== Kernel 1: hc_npack_socket_q */

__device__ __forceinline__ void r4d_npack_socket_q_gemv_run(
    const uint16_t* __restrict__ h, uint32_t h_ld,
    const float* __restrict__ hc_read,
    const float* __restrict__ mu_s,
    const uint16_t* __restrict__ w_query_out, uint32_t w_ld,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    float* __restrict__ q_bus, uint32_t q_ld,
    float* __restrict__ rms_hbar,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_ring) {
    __shared__ float s_hc[kMaxLdsCore];
    __shared__ float s_hcw[kRadNpackMaxHc];
    __shared__ float s_red[kWaves];

    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t row_base = blockIdx.x * kQRowsPerWG;
    const uint32_t j0       = row_base + wave * kQRowsPerWave;
    const uint32_t j1       = j0 + 1u;

    if (tid == 0u) {
        float abs_sum = 0.0f;
        for (uint32_t c = 0u; c < hc; ++c) abs_sum += fabsf(hc_read[c]);
        const float inv = 1.0f / (abs_sum > 1e-6f ? abs_sum : 1e-6f);
        for (uint32_t c = 0u; c < hc; ++c) s_hcw[c] = hc_read[c] * inv;
    }
    __syncthreads();

    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        const uint32_t eff_mask = rad_npack_row_active_mask(on_rows, m, seq_active, max_seqs);
        if (eff_mask == 0u) {
            if (blockIdx.x == 0u && tid == 0u) rms_hbar[m] = 0.0f;
            if (lane == 0u) {
                if (j0 < d_ring) q_bus[(size_t)m * q_ld + j0] = 0.0f;
                if (j1 < d_ring) q_bus[(size_t)m * q_ld + j1] = 0.0f;
            }
            continue;
        }

        const uint16_t* h_row = h + (size_t)m * h_ld;
        if (d_core <= kMaxLdsCore) {
            float local_ss = 0.0f;
            const bool h_vec8 = ((d_core & 7u) == 0u) && ((((uintptr_t)h_row) & 15u) == 0u);
            if (h_vec8) {
                const uint32_t n8 = d_core >> 3;
                for (uint32_t i8 = tid; i8 < n8; i8 += kThreads) {
                    const uint32_t i0 = i8 << 3;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    for (uint32_t c = 0u; c < hc; ++c) {
                        const float wc = s_hcw[c];
                        const uint4 hv = *reinterpret_cast<const uint4*>(h_row + (size_t)c * d_core + i0);
                        a0 += wc * bf16w_lo(hv.x); a1 += wc * bf16w_hi(hv.x);
                        a2 += wc * bf16w_lo(hv.y); a3 += wc * bf16w_hi(hv.y);
                        a4 += wc * bf16w_lo(hv.z); a5 += wc * bf16w_hi(hv.z);
                        a6 += wc * bf16w_lo(hv.w); a7 += wc * bf16w_hi(hv.w);
                    }
                    s_hc[i0 + 0u] = a0; s_hc[i0 + 1u] = a1; s_hc[i0 + 2u] = a2; s_hc[i0 + 3u] = a3;
                    s_hc[i0 + 4u] = a4; s_hc[i0 + 5u] = a5; s_hc[i0 + 6u] = a6; s_hc[i0 + 7u] = a7;
                    local_ss += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3
                              + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
                }
            } else {
                for (uint32_t i = tid; i < d_core; i += kThreads) {
                    float acc = 0.0f;
                    for (uint32_t c = 0u; c < hc; ++c) {
                        acc += s_hcw[c] * rad_npack_bf16_to_f32(h_row[(size_t)c * d_core + i]);
                    }
                    s_hc[i] = acc;
                    local_ss += acc * acc;
                }
            }
            const float ss = npk_block_sum(local_ss, s_red, tid);
            const float rms = sqrtf(ss / (float)d_core + 1e-6f);
            const float inv_rms = 1.0f / rms;
            if (blockIdx.x == 0u && tid == 0u) rms_hbar[m] = rms;

            for (uint32_t i = tid; i < d_core; i += kThreads) {
                s_hc[i] = s_hc[i] * inv_rms - mu_s[i];
            }
            __syncthreads();

            if (j1 < d_ring) {
                float d0 = 0.0f, d1 = 0.0f;
                npk_dot2_bf16_lds(w_query_out + (size_t)j0 * w_ld,
                                  w_query_out + (size_t)j1 * w_ld,
                                  s_hc, d_core, lane, d0, d1);
                if (lane == 0u) {
                    q_bus[(size_t)m * q_ld + j0] = d0;
                    q_bus[(size_t)m * q_ld + j1] = d1;
                }
            } else if (j0 < d_ring) {
                const float d0 = npk_dot_bf16_lds(w_query_out + (size_t)j0 * w_ld, s_hc, d_core, lane);
                if (lane == 0u) q_bus[(size_t)m * q_ld + j0] = d0;
            }
            __syncthreads();
        } else {
            /* Chunked streaming fallback for d_core > 4096. */
            float local_ss = 0.0f;
            for (uint32_t i = tid; i < d_core; i += kThreads) {
                float acc = 0.0f;
                for (uint32_t c = 0u; c < hc; ++c) {
                    acc += s_hcw[c] * rad_npack_bf16_to_f32(h_row[(size_t)c * d_core + i]);
                }
                local_ss += acc * acc;
            }
            const float ss = npk_block_sum(local_ss, s_red, tid);
            const float rms = sqrtf(ss / (float)d_core + 1e-6f);
            const float inv_rms = 1.0f / rms;
            if (blockIdx.x == 0u && tid == 0u) rms_hbar[m] = rms;

            float d0_tot = 0.0f, d1_tot = 0.0f;
            for (uint32_t base = 0u; base < d_core; base += kMaxLdsCore) {
                const uint32_t chunk = (d_core - base < kMaxLdsCore) ? (d_core - base) : kMaxLdsCore;
                for (uint32_t i = tid; i < chunk; i += kThreads) {
                    float acc = 0.0f;
                    for (uint32_t c = 0u; c < hc; ++c) {
                        acc += s_hcw[c] * rad_npack_bf16_to_f32(h_row[(size_t)c * d_core + base + i]);
                    }
                    s_hc[i] = acc * inv_rms - mu_s[base + i];
                }
                __syncthreads();
                if (j1 < d_ring) {
                    float c0 = 0.0f, c1 = 0.0f;
                    npk_dot2_bf16_lds(w_query_out + (size_t)j0 * w_ld + base,
                                      w_query_out + (size_t)j1 * w_ld + base,
                                      s_hc, chunk, lane, c0, c1);
                    d0_tot += c0;
                    d1_tot += c1;
                } else if (j0 < d_ring) {
                    d0_tot += npk_dot_bf16_lds(w_query_out + (size_t)j0 * w_ld + base, s_hc, chunk, lane);
                }
                __syncthreads();
            }
            if (lane == 0u) {
                if (j0 < d_ring) q_bus[(size_t)m * q_ld + j0] = d0_tot;
                if (j1 < d_ring) q_bus[(size_t)m * q_ld + j1] = d1_tot;
            }
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_socket_q_gemv_kernel(
    const uint16_t* __restrict__ h, uint32_t h_ld,
    const float* __restrict__ hc_read,
    const float* __restrict__ mu_s,
    const uint16_t* __restrict__ w_query_out, uint32_t w_ld,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    float* __restrict__ q_bus, uint32_t q_ld,
    float* __restrict__ rms_hbar,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_ring) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_socket_q_gemv_run(h, h_ld, hc_read, mu_s, w_query_out, w_ld,
                                on_rows, seq_active, max_seqs, q_bus, q_ld, rms_hbar,
                                M, d_core, hc, d_ring);
    if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void r4d_npack_l2norm_rows_run(
    float* __restrict__ q_bus, uint32_t q_ld,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    uint32_t M, uint32_t d_ring) {
    __shared__ float s_red[kWaves];
    const uint32_t tid = threadIdx.x;
    const uint32_t m   = blockIdx.x;
    if (m >= M) return;
    if (rad_npack_row_active_mask(on_rows, m, seq_active, max_seqs) == 0u) return;

    float* qr = q_bus + (size_t)m * q_ld;
    float local_ss = 0.0f;
    for (uint32_t j = tid; j < d_ring; j += kThreads) {
        const float v = qr[j];
        local_ss += v * v;
    }
    const float ss = npk_block_sum(local_ss, s_red, tid);
    const float qn = sqrtf(ss);
    const float inv_qn = 1.0f / (qn > 1e-6f ? qn : 1e-6f);
    for (uint32_t j = tid; j < d_ring; j += kThreads) {
        qr[j] *= inv_qn;
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_l2norm_rows_kernel(
    float* __restrict__ q_bus, uint32_t q_ld,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    uint32_t M, uint32_t d_ring) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_l2norm_rows_run(q_bus, q_ld, on_rows, seq_active, max_seqs, M, d_ring);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== Kernel 2: hc_npack_bus_eval */

/* Shared device helper evaluating ONE ring `ring` for normalized query `s_q[0..d_ring)`
 * and accumulating its delta into `s_v[0..d_ring)`. Returns true (uniform across WG) if fired.
 * Runs with kBusThreads (512 = 16 waves) for strong single-CU latency hiding. */
__device__ __forceinline__ bool r4d_npack_eval_single_ring(
    const float* __restrict__ s_q, uint32_t d_ring,
    const uint64_t* __restrict__ probe_row, uint32_t max_probes,
    const RadNpackRingSlotDesc& ring,
    float r_scale,
    float* __restrict__ s_v,
    float* __restrict__ s_et,
    float* __restrict__ s_logits,
    int32_t* __restrict__ s_probe_slots,
    int32_t* __restrict__ s_hits,
    uint32_t& s_n_hits,
    float* __restrict__ s_red,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool f32_w = (ring.flags & kRadNpackRingWeightsF32) != 0u;
    bool fired_any = false;

    /* ---- Pillar 2: Engram ---- */
    if ((ring.flags & kRadNpackRingHasEngram) != 0u &&
        probe_row != nullptr && max_probes > 0u &&
        ring.eng_d_e > 0u && ring.eng_d_e <= kMaxLdsDe &&
        ring.eng_n_active > 0u &&
        ring.eng_active_table != 0ull && ring.eng_w_k_bus != 0ull && ring.eng_w_v_bus != 0ull) {
        const uint32_t scan_p = (max_probes < kRadNpackMaxProbes) ? max_probes : kRadNpackMaxProbes;
        const bool direct_slots = (ring.flags & kRadNpackRingDirectSlots) != 0u;
        const auto* ht_keys  = reinterpret_cast<const uint64_t*>((uintptr_t)ring.eng_ht_keys);
        const auto* ht_slots = reinterpret_cast<const int32_t*>((uintptr_t)ring.eng_ht_slots);

        if (tid < scan_p) {
            const uint64_t key = probe_row[tid];
            int32_t sl = 0;
            if (key != 0ull) {
                if (direct_slots) {
                    if (key <= (uint64_t)ring.eng_n_active) sl = (int32_t)key;
                } else {
                    sl = rad_npack_ht_probe(ht_keys, ht_slots, ring.eng_ht_cap, ring.eng_n_active, key);
                }
            }
            s_probe_slots[tid] = sl;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t max_hits = ring.eng_max_hits;
            if (max_hits == 0u || max_hits > kRadNpackMaxHits) max_hits = kRadNpackMaxHits;
            uint32_t nh = 0u;
            for (uint32_t p = 0u; p < scan_p && nh < max_hits; ++p) {
                const int32_t sl = s_probe_slots[p];
                if (sl <= 0) continue;
                bool dup = false;
                for (uint32_t h = 0u; h < nh; ++h) {
                    if (s_hits[h] == sl) { dup = true; break; }
                }
                if (!dup) s_hits[nh++] = sl;
            }
            s_n_hits = nh;
        }
        __syncthreads();

        const uint32_t nh = s_n_hits;
        if (nh > 0u) {
            const uint32_t d_e = ring.eng_d_e;
            const float inv_nh = 1.0f / (float)nh;
            const float* idf   = reinterpret_cast<const float*>((uintptr_t)ring.eng_inv_freq);

            if (!f32_w) {
                const auto* act = reinterpret_cast<const uint16_t*>((uintptr_t)ring.eng_active_table);
                for (uint32_t k = tid; k < d_e; k += kBusThreads) {
                    float acc = 0.0f;
                    for (uint32_t h = 0u; h < nh; ++h) {
                        const uint32_t sl = (uint32_t)s_hits[h];
                        const float sw = idf ? idf[sl] : 1.0f;
                        acc += rad_npack_bf16_to_f32(act[(size_t)(sl - 1u) * d_e + k]) * sw;
                    }
                    s_et[k] = acc * inv_nh;
                }
            } else {
                const auto* act = reinterpret_cast<const float*>((uintptr_t)ring.eng_active_table);
                for (uint32_t k = tid; k < d_e; k += kBusThreads) {
                    float acc = 0.0f;
                    for (uint32_t h = 0u; h < nh; ++h) {
                        const uint32_t sl = (uint32_t)s_hits[h];
                        const float sw = idf ? idf[sl] : 1.0f;
                        acc += act[(size_t)(sl - 1u) * d_e + k] * sw;
                    }
                    s_et[k] = acc * inv_nh;
                }
            }
            __syncthreads();

            /* Compute k_raw = W_k_bus @ s_et, ||k_raw||^2, and dot(s_q, k_raw) (dual-row unrolled). */
            float local_kss = 0.0f;
            float local_qk  = 0.0f;
            if (!f32_w) {
                const auto* wk = reinterpret_cast<const uint16_t*>((uintptr_t)ring.eng_w_k_bus);
                uint32_t j = wave * 2u;
                for (; j + 1u < d_ring; j += kBusWaves * 2u) {
                    float kr0 = 0.0f, kr1 = 0.0f;
                    npk_dot2_bf16_lds(wk + (size_t)j * d_e, wk + (size_t)(j + 1u) * d_e,
                                      s_et, d_e, lane, kr0, kr1);
                    if (lane == 0u) {
                        local_kss += kr0 * kr0 + kr1 * kr1;
                        local_qk  += s_q[j] * kr0 + s_q[j + 1u] * kr1;
                    }
                }
                if (j < d_ring) {
                    const float kr = npk_dot_bf16_lds(wk + (size_t)j * d_e, s_et, d_e, lane);
                    if (lane == 0u) {
                        local_kss += kr * kr;
                        local_qk  += s_q[j] * kr;
                    }
                }
            } else {
                const auto* wk = reinterpret_cast<const float*>((uintptr_t)ring.eng_w_k_bus);
                for (uint32_t j = wave; j < d_ring; j += kBusWaves) {
                    const float kr = npk_dot_f32_lds(wk + (size_t)j * d_e, s_et, d_e, lane);
                    if (lane == 0u) {
                        local_kss += kr * kr;
                        local_qk  += s_q[j] * kr;
                    }
                }
            }
            const float k_ss   = npk_block_sum<kBusWaves>(local_kss, s_red, tid);
            const float qk_dot = npk_block_sum<kBusWaves>(local_qk, s_red, tid);
            const float k_norm = sqrtf(k_ss);
            const float cos_sim = qk_dot / (k_norm > 1e-6f ? k_norm : 1e-6f);

            float s_g = ring.eng_s_gate;
            if (s_g < 1.0f) s_g = 1.0f;
            if (s_g > 32.0f) s_g = 32.0f;
            const float logit = s_g * cos_sim + ring.eng_b_gate;
            const float alpha = 1.0f / (1.0f + expf(-logit));

            float alpha_eff = alpha;
            if (ring.eng_eps > 0.0f) {
                const float eps = (ring.eng_eps < (1.0f - 1e-6f)) ? ring.eng_eps : (1.0f - 1e-6f);
                alpha_eff = (alpha <= eps) ? 0.0f : ((alpha - eps) / (1.0f - eps));
            }

            if (alpha_eff > 0.0f && isfinite(alpha_eff)) {
                const float mult = r_scale * alpha_eff;
                if (!f32_w) {
                    const auto* wv = reinterpret_cast<const uint16_t*>((uintptr_t)ring.eng_w_v_bus);
                    uint32_t j = wave * 2u;
                    for (; j + 1u < d_ring; j += kBusWaves * 2u) {
                        float vr0 = 0.0f, vr1 = 0.0f;
                        npk_dot2_bf16_lds(wv + (size_t)j * d_e, wv + (size_t)(j + 1u) * d_e,
                                          s_et, d_e, lane, vr0, vr1);
                        if (lane == 0u) {
                            s_v[j]      += mult * vr0;
                            s_v[j + 1u] += mult * vr1;
                        }
                    }
                    if (j < d_ring) {
                        const float vr = npk_dot_bf16_lds(wv + (size_t)j * d_e, s_et, d_e, lane);
                        if (lane == 0u) s_v[j] += mult * vr;
                    }
                } else {
                    const auto* wv = reinterpret_cast<const float*>((uintptr_t)ring.eng_w_v_bus);
                    for (uint32_t j = wave; j < d_ring; j += kBusWaves) {
                        const float vr = npk_dot_f32_lds(wv + (size_t)j * d_e, s_et, d_e, lane);
                        if (lane == 0u) s_v[j] += mult * vr;
                    }
                }
                __syncthreads();
                fired_any = true;
            }
        }
    }

    /* ---- Pillar 3: KVMem ---- */
    if ((ring.flags & kRadNpackRingHasKvmem) != 0u &&
        ring.kv_num_slots > 0u && ring.kv_keys != 0ull && ring.kv_values != 0ull) {
        const uint32_t M_kv = ring.kv_num_slots;
        const float eff_null  = ring.kv_eff_null_logit;
        const float eff_scale = ring.kv_eff_scale;

        if (M_kv <= kMaxLdsKv) {
            /* Fast LDS softmax path (M_kv <= 512, e.g. M=128). */
            float local_max = (tid == 0u) ? eff_null : -INFINITY;
            if (!f32_w) {
                const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                uint32_t s = wave * 2u;
                for (; s + 1u < M_kv; s += kBusWaves * 2u) {
                    float d0 = 0.0f, ks0 = 0.0f, d1 = 0.0f, ks1 = 0.0f;
                    npk_dot2_norm_bf16_lds(keys + (size_t)s * d_ring,
                                           keys + (size_t)(s + 1u) * d_ring,
                                           s_q, d_ring, lane, d0, ks0, d1, ks1);
                    if (lane == 0u) {
                        const float kn0 = sqrtf(ks0);
                        const float kn1 = sqrtf(ks1);
                        const float lg0 = (d0 / (kn0 > 1e-6f ? kn0 : 1e-6f)) * eff_scale;
                        const float lg1 = (d1 / (kn1 > 1e-6f ? kn1 : 1e-6f)) * eff_scale;
                        s_logits[s]      = lg0;
                        s_logits[s + 1u] = lg1;
                        if (lg0 > local_max) local_max = lg0;
                        if (lg1 > local_max) local_max = lg1;
                    }
                }
                if (s < M_kv) {
                    float dot = 0.0f, ks = 0.0f;
                    npk_dot_norm_bf16_lds(keys + (size_t)s * d_ring, s_q, d_ring, lane, dot, ks);
                    if (lane == 0u) {
                        const float kn = sqrtf(ks);
                        const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                        s_logits[s] = lg;
                        if (lg > local_max) local_max = lg;
                    }
                }
            } else {
                const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                for (uint32_t s = wave; s < M_kv; s += kBusWaves) {
                    const float* kr = keys + (size_t)s * d_ring;
                    float dot = 0.0f, ks = 0.0f;
                    for (uint32_t j = lane; j < d_ring; j += kWave32) {
                        const float kv = kr[j];
                        dot += kv * s_q[j];
                        ks  += kv * kv;
                    }
                    dot = r4d_wave_sum(dot);
                    ks  = r4d_wave_sum(ks);
                    if (lane == 0u) {
                        const float kn = sqrtf(ks);
                        const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                        s_logits[s] = lg;
                        if (lg > local_max) local_max = lg;
                    }
                }
            }
            const float max_l = npk_block_max<kBusWaves>(local_max, s_red, tid);
            const float e_null = expf(eff_null - max_l);
            float local_sum = (tid == 0u) ? e_null : 0.0f;
            for (uint32_t s = tid; s < M_kv; s += kBusThreads) {
                const float e = expf(s_logits[s] - max_l);
                s_logits[s] = e;
                local_sum += e;
            }
            const float sum_e = npk_block_sum<kBusWaves>(local_sum, s_red, tid);
            if (sum_e > 0.0f && isfinite(sum_e)) {
                const float inv_sum  = 1.0f / sum_e;
                const float p_null   = e_null * inv_sum;
                const float non_null = 1.0f - p_null;
                float gate_mult = 1.0f;
                if (ring.kv_eps > 0.0f) {
                    const float eps = (ring.kv_eps < (1.0f - 1e-6f)) ? ring.kv_eps : (1.0f - 1e-6f);
                    if (non_null <= eps) {
                        gate_mult = 0.0f; /* Hard-zero early exit: skips V_bus read completely! */
                    } else {
                        const float eff_active = (non_null - eps) / (1.0f - eps);
                        gate_mult = eff_active / (non_null > 1e-8f ? non_null : 1e-8f);
                    }
                }
                if (gate_mult > 0.0f && isfinite(gate_mult)) {
                    const float w_scale = r_scale * gate_mult * inv_sum;
                    for (uint32_t s = tid; s < M_kv; s += kBusThreads) s_logits[s] *= w_scale;
                    __syncthreads();

                    if (!f32_w) {
                        const auto* vals = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_values);
                        const bool vec8_ok = ((d_ring & 7u) == 0u) && ((((uintptr_t)vals) & 15u) == 0u);
                        const bool pair_ok = ((d_ring & 1u) == 0u) && ((((uintptr_t)vals) & 3u) == 0u);
                        if (vec8_ok && d_ring >= 128u && d_ring <= 512u) {
                            /* 100%-utilized uint4 V_bus accumulation: split M_kv across up to 8 groups! */
                            const uint32_t n8      = d_ring >> 3;          /* 64 for d_ring=512 */
                            const uint32_t max_g   = kBusThreads / n8;     /* 8 for d_ring=512 */
                            const uint32_t groups  = (max_g > 8u) ? 8u : max_g;
                            const uint32_t grp     = tid / n8;
                            const uint32_t j8      = tid - grp * n8;
                            const auto* vals16     = reinterpret_cast<const uint4*>(vals);
                            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                            if (grp < groups) {
                                for (uint32_t s = grp; s < M_kv; s += groups) {
                                    const uint4 w = vals16[(size_t)s * n8 + j8];
                                    const float p = s_logits[s];
                                    a0 += p * bf16w_lo(w.x); a1 += p * bf16w_hi(w.x);
                                    a2 += p * bf16w_lo(w.y); a3 += p * bf16w_hi(w.y);
                                    a4 += p * bf16w_lo(w.z); a5 += p * bf16w_hi(w.z);
                                    a6 += p * bf16w_lo(w.w); a7 += p * bf16w_hi(w.w);
                                }
                            }
                            /* Deterministic sequential group merge into s_v via atomic-free phased write */
                            for (uint32_t g = 0u; g < groups; ++g) {
                                if (grp == g) {
                                    const uint32_t jb = j8 << 3;
                                    s_v[jb + 0u] += a0; s_v[jb + 1u] += a1;
                                    s_v[jb + 2u] += a2; s_v[jb + 3u] += a3;
                                    s_v[jb + 4u] += a4; s_v[jb + 5u] += a5;
                                    s_v[jb + 6u] += a6; s_v[jb + 7u] += a7;
                                }
                                __syncthreads();
                            }
                        } else if (pair_ok) {
                            const uint32_t half_d = d_ring >> 1;
                            const auto* vals32 = reinterpret_cast<const uint32_t*>(vals);
                            for (uint32_t j2 = tid; j2 < half_d; j2 += kBusThreads) {
                                float a0 = 0.0f, a1 = 0.0f;
                                uint32_t s = 0u;
                                for (; s + 4u <= M_kv; s += 4u) {
                                    const uint32_t w0 = vals32[(size_t)(s + 0u) * half_d + j2];
                                    const uint32_t w1 = vals32[(size_t)(s + 1u) * half_d + j2];
                                    const uint32_t w2 = vals32[(size_t)(s + 2u) * half_d + j2];
                                    const uint32_t w3 = vals32[(size_t)(s + 3u) * half_d + j2];
                                    const float p0 = s_logits[s + 0u];
                                    const float p1 = s_logits[s + 1u];
                                    const float p2 = s_logits[s + 2u];
                                    const float p3 = s_logits[s + 3u];
                                    a0 += p0 * bf16w_lo(w0) + p1 * bf16w_lo(w1)
                                        + p2 * bf16w_lo(w2) + p3 * bf16w_lo(w3);
                                    a1 += p0 * bf16w_hi(w0) + p1 * bf16w_hi(w1)
                                        + p2 * bf16w_hi(w2) + p3 * bf16w_hi(w3);
                                }
                                for (; s < M_kv; ++s) {
                                    const uint32_t w0 = vals32[(size_t)s * half_d + j2];
                                    const float p0 = s_logits[s];
                                    a0 += p0 * bf16w_lo(w0);
                                    a1 += p0 * bf16w_hi(w0);
                                }
                                s_v[j2 * 2u + 0u] += a0;
                                s_v[j2 * 2u + 1u] += a1;
                            }
                            __syncthreads();
                        } else {
                            for (uint32_t j = tid; j < d_ring; j += kBusThreads) {
                                float acc = 0.0f;
                                for (uint32_t s = 0u; s < M_kv; ++s) {
                                    acc += s_logits[s] * rad_npack_bf16_to_f32(vals[(size_t)s * d_ring + j]);
                                }
                                s_v[j] += acc;
                            }
                            __syncthreads();
                        }
                    } else {
                        const auto* vals = reinterpret_cast<const float*>((uintptr_t)ring.kv_values);
                        for (uint32_t j = tid; j < d_ring; j += kBusThreads) {
                            float acc = 0.0f;
                            for (uint32_t s = 0u; s < M_kv; ++s) {
                                acc += s_logits[s] * vals[(size_t)s * d_ring + j];
                            }
                            s_v[j] += acc;
                        }
                        __syncthreads();
                    }
                    fired_any = true;
                }
            }
        } else {
            /* Streaming 2-pass online softmax for arbitrarily large M_kv > 512. */
            float local_max = (tid == 0u) ? eff_null : -INFINITY;
            for (uint32_t s = wave; s < M_kv; s += kBusWaves) {
                float dot = 0.0f, ks = 0.0f;
                if (!f32_w) {
                    const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                    npk_dot_norm_bf16_lds(keys + (size_t)s * d_ring, s_q, d_ring, lane, dot, ks);
                } else {
                    const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                    const float* kr = keys + (size_t)s * d_ring;
                    for (uint32_t j = lane; j < d_ring; j += kWave32) {
                        const float kv = kr[j];
                        dot += kv * s_q[j];
                        ks  += kv * kv;
                    }
                    dot = r4d_wave_sum(dot);
                    ks  = r4d_wave_sum(ks);
                }
                if (lane == 0u) {
                    const float kn = sqrtf(ks);
                    const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                    if (lg > local_max) local_max = lg;
                }
            }
            const float max_l = npk_block_max<kBusWaves>(local_max, s_red, tid);
            const float e_null = expf(eff_null - max_l);
            float local_sum = (tid == 0u) ? e_null : 0.0f;
            for (uint32_t s = wave; s < M_kv; s += kBusWaves) {
                float dot = 0.0f, ks = 0.0f;
                if (!f32_w) {
                    const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                    npk_dot_norm_bf16_lds(keys + (size_t)s * d_ring, s_q, d_ring, lane, dot, ks);
                } else {
                    const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                    const float* kr = keys + (size_t)s * d_ring;
                    for (uint32_t j = lane; j < d_ring; j += kWave32) {
                        const float kv = kr[j];
                        dot += kv * s_q[j];
                        ks  += kv * kv;
                    }
                    dot = r4d_wave_sum(dot);
                    ks  = r4d_wave_sum(ks);
                }
                if (lane == 0u) {
                    const float kn = sqrtf(ks);
                    const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                    local_sum += expf(lg - max_l);
                }
            }
            const float sum_e = npk_block_sum<kBusWaves>(local_sum, s_red, tid);
            if (sum_e > 0.0f && isfinite(sum_e)) {
                const float inv_sum  = 1.0f / sum_e;
                const float p_null   = e_null * inv_sum;
                const float non_null = 1.0f - p_null;
                float gate_mult = 1.0f;
                if (ring.kv_eps > 0.0f) {
                    const float eps = (ring.kv_eps < (1.0f - 1e-6f)) ? ring.kv_eps : (1.0f - 1e-6f);
                    if (non_null <= eps) gate_mult = 0.0f;
                    else {
                        const float eff_active = (non_null - eps) / (1.0f - eps);
                        gate_mult = eff_active / (non_null > 1e-8f ? non_null : 1e-8f);
                    }
                }
                if (gate_mult > 0.0f && isfinite(gate_mult)) {
                    const float w_scale = r_scale * gate_mult * inv_sum;
                    for (uint32_t base = 0u; base < M_kv; base += kMaxLdsKv) {
                        const uint32_t chunk = (M_kv - base < kMaxLdsKv) ? (M_kv - base) : kMaxLdsKv;
                        for (uint32_t s = wave; s < chunk; s += kBusWaves) {
                            float dot = 0.0f, ks = 0.0f;
                            if (!f32_w) {
                                const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                                npk_dot_norm_bf16_lds(keys + (size_t)(base + s) * d_ring, s_q, d_ring, lane, dot, ks);
                            } else {
                                const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                                const float* kr = keys + (size_t)(base + s) * d_ring;
                                for (uint32_t j = lane; j < d_ring; j += kWave32) {
                                    const float kv = kr[j];
                                    dot += kv * s_q[j];
                                    ks  += kv * kv;
                                }
                                dot = r4d_wave_sum(dot);
                                ks  = r4d_wave_sum(ks);
                            }
                            if (lane == 0u) {
                                const float kn = sqrtf(ks);
                                const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                                s_logits[s] = expf(lg - max_l) * w_scale;
                            }
                        }
                        __syncthreads();
                        for (uint32_t j = tid; j < d_ring; j += kBusThreads) {
                            float acc = 0.0f;
                            if (!f32_w) {
                                const auto* vals = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_values);
                                for (uint32_t s = 0u; s < chunk; ++s)
                                    acc += s_logits[s] * rad_npack_bf16_to_f32(vals[(size_t)(base + s) * d_ring + j]);
                            } else {
                                const auto* vals = reinterpret_cast<const float*>((uintptr_t)ring.kv_values);
                                for (uint32_t s = 0u; s < chunk; ++s)
                                    acc += s_logits[s] * vals[(size_t)(base + s) * d_ring + j];
                            }
                            s_v[j] += acc;
                        }
                        __syncthreads();
                    }
                    fired_any = true;
                }
            }
        }
    }

    return fired_any;
}

/* Single-launch Kernel 2 (1 WG/row, 512 threads = 16 waves; used for n_rings == 1 or no scratch). */
__device__ __forceinline__ void r4d_npack_bus_eval_single_run(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint64_t* __restrict__ probe_keys, uint32_t p_ld, uint32_t max_probes,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    float* __restrict__ v_bus, uint32_t v_ld,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t d_ring, float bus_norm_cap) {
    __shared__ float    s_q[kMaxLdsRing];
    __shared__ float    s_v[kMaxLdsRing];
    __shared__ float    s_et[kMaxLdsDe];
    __shared__ float    s_logits[kMaxLdsKv];
    __shared__ int32_t  s_probe_slots[kRadNpackMaxProbes];
    __shared__ int32_t  s_hits[kRadNpackMaxHits];
    __shared__ uint32_t s_n_hits;
    __shared__ float    s_red[kBusWaves];
    __shared__ alignas(8) uint32_t s_desc_raw[kRadNpackRingDescWords];

    const uint32_t tid = threadIdx.x;
    const uint32_t m   = blockIdx.x;
    if (m >= M) return;

    float* v_row = v_bus + (size_t)m * v_ld;
    const uint32_t eff_mask = rad_npack_eff_mask(on_rows, m, seq_active, max_seqs, n_rings);
    if (eff_mask == 0u) {
        for (uint32_t j = tid; j < d_ring; j += kBusThreads) v_row[j] = 0.0f;
        if (tid == 0u) v_active[m] = 0u;
        return;
    }

    /* Load & L2-normalize q_bus[m] into LDS (handles both normalize=0 and normalize=1 from K1). */
    const float* qr = q_bus + (size_t)m * q_ld;
    float local_qs = 0.0f;
    for (uint32_t j = tid; j < d_ring; j += kBusThreads) {
        const float qv = qr[j];
        s_q[j] = qv;
        s_v[j] = 0.0f;
        local_qs += qv * qv;
    }
    const float q_ss = npk_block_sum<kBusWaves>(local_qs, s_red, tid);
    const float q_norm = sqrtf(q_ss);
    const float inv_qn = 1.0f / (q_norm > 1e-6f ? q_norm : 1e-6f);
    for (uint32_t j = tid; j < d_ring; j += kBusThreads) s_q[j] *= inv_qn;
    __syncthreads();

    const uint32_t seq_slot = rad_npack_on_seq_slot(on_rows[(size_t)m * 2u + 1u]);
    const uint64_t* pr = (probe_keys && max_probes > 0u)
                             ? (probe_keys + (size_t)m * p_ld) : nullptr;

    bool any_fired = false;
    for (uint32_t r = 0u; r < n_rings; ++r) {
        if (((eff_mask >> r) & 1u) == 0u) continue;
        if (tid < kRadNpackRingDescWords) {
            s_desc_raw[tid] = ring_descs_u32[(size_t)r * kRadNpackRingDescWords + tid];
        }
        __syncthreads();
        const RadNpackRingSlotDesc& ring =
            *reinterpret_cast<const RadNpackRingSlotDesc*>(s_desc_raw);

        float r_scale = ring.ring_weight;
        if (row_scales_f16 && seq_slot < max_seqs) {
            r_scale *= rad_npack_f16_to_f32(row_scales_f16[(size_t)seq_slot * kRadNpackMaxRings + r]);
        }
        if (!(r_scale > 0.0f) || !isfinite(r_scale)) continue;

        if (r4d_npack_eval_single_ring(s_q, d_ring, pr, max_probes, ring, r_scale,
                                       s_v, s_et, s_logits, s_probe_slots, s_hits, s_n_hits,
                                       s_red, tid)) {
            any_fired = true;
        }
    }

    if (!any_fired) {
        for (uint32_t j = tid; j < d_ring; j += kBusThreads) v_row[j] = 0.0f;
        if (tid == 0u) v_active[m] = 0u;
        return;
    }

    float local_vss = 0.0f;
    for (uint32_t j = tid; j < d_ring; j += kBusThreads) {
        const float vv = s_v[j];
        local_vss += vv * vv;
    }
    const float v_ss = npk_block_sum<kBusWaves>(local_vss, s_red, tid);
    if (!(v_ss > 0.0f) || !isfinite(v_ss)) {
        for (uint32_t j = tid; j < d_ring; j += kBusThreads) v_row[j] = 0.0f;
        if (tid == 0u) v_active[m] = 0u;
        return;
    }

    float sc = 1.0f;
    if (bus_norm_cap > 0.0f && isfinite(bus_norm_cap)) {
        const float vn = sqrtf(v_ss);
        if (vn > bus_norm_cap) sc = bus_norm_cap / vn;
    }
    for (uint32_t j = tid; j < d_ring; j += kBusThreads) v_row[j] = s_v[j] * sc;
    if (tid == 0u) v_active[m] = 1u;
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kBusThreads) void r4d_npack_bus_eval_single_kernel(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint64_t* __restrict__ probe_keys, uint32_t p_ld, uint32_t max_probes,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    float* __restrict__ v_bus, uint32_t v_ld,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t d_ring, float bus_norm_cap) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_bus_eval_single_run(q_bus, q_ld, probe_keys, p_ld, max_probes,
                                  ring_descs_u32, n_rings, on_rows, seq_active, max_seqs,
                                  row_scales_f16, v_bus, v_ld, v_active, M, d_ring, bus_norm_cap);
    if constexpr (CH::on) r4d_chain_done();
}

/* Parallel multi-ring Kernel 2a: 1 WG (512 threads) per (ring r, row m) -> all rings run in parallel! */
__device__ __forceinline__ void r4d_npack_bus_eval_ring_run(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint64_t* __restrict__ probe_keys, uint32_t p_ld, uint32_t max_probes,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    float* __restrict__ scratch_v,
    uint32_t* __restrict__ scratch_act,
    uint32_t M, uint32_t d_ring) {
    __shared__ float    s_q[kMaxLdsRing];
    __shared__ float    s_v[kMaxLdsRing];
    __shared__ float    s_et[kMaxLdsDe];
    __shared__ float    s_logits[kMaxLdsKv];
    __shared__ int32_t  s_probe_slots[kRadNpackMaxProbes];
    __shared__ int32_t  s_hits[kRadNpackMaxHits];
    __shared__ uint32_t s_n_hits;
    __shared__ float    s_red[kBusWaves];
    __shared__ alignas(8) uint32_t s_desc_raw[kRadNpackRingDescWords];

    const uint32_t tid = threadIdx.x;
    const uint32_t r   = blockIdx.x;
    if (r >= n_rings) return;

    if (tid < kRadNpackRingDescWords) {
        s_desc_raw[tid] = ring_descs_u32[(size_t)r * kRadNpackRingDescWords + tid];
    }
    __syncthreads();
    const RadNpackRingSlotDesc& ring =
        *reinterpret_cast<const RadNpackRingSlotDesc*>(s_desc_raw);

    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        const size_t slot_idx = (size_t)m * n_rings + r;
        const uint32_t eff_mask = rad_npack_eff_mask(on_rows, m, seq_active, max_seqs, n_rings);
        if (((eff_mask >> r) & 1u) == 0u) {
            if (tid == 0u) scratch_act[slot_idx] = 0u;
            continue;
        }
        const uint32_t seq_slot = rad_npack_on_seq_slot(on_rows[(size_t)m * 2u + 1u]);
        float r_scale = ring.ring_weight;
        if (row_scales_f16 && seq_slot < max_seqs) {
            r_scale *= rad_npack_f16_to_f32(row_scales_f16[(size_t)seq_slot * kRadNpackMaxRings + r]);
        }
        if (!(r_scale > 0.0f) || !isfinite(r_scale)) {
            if (tid == 0u) scratch_act[slot_idx] = 0u;
            continue;
        }

        const float* qr = q_bus + (size_t)m * q_ld;
        float local_qs = 0.0f;
        for (uint32_t j = tid; j < d_ring; j += kBusThreads) {
            const float qv = qr[j];
            s_q[j] = qv;
            s_v[j] = 0.0f;
            local_qs += qv * qv;
        }
        const float q_ss = npk_block_sum<kBusWaves>(local_qs, s_red, tid);
        const float q_norm = sqrtf(q_ss);
        const float inv_qn = 1.0f / (q_norm > 1e-6f ? q_norm : 1e-6f);
        for (uint32_t j = tid; j < d_ring; j += kBusThreads) s_q[j] *= inv_qn;
        __syncthreads();

        const uint64_t* pr = (probe_keys && max_probes > 0u)
                                 ? (probe_keys + (size_t)m * p_ld) : nullptr;
        const bool fired = r4d_npack_eval_single_ring(
            s_q, d_ring, pr, max_probes, ring, r_scale,
            s_v, s_et, s_logits, s_probe_slots, s_hits, s_n_hits, s_red, tid);
        if (fired) {
            float* dst = scratch_v + slot_idx * d_ring;
            for (uint32_t j = tid; j < d_ring; j += kBusThreads) dst[j] = s_v[j];
            if (tid == 0u) scratch_act[slot_idx] = 1u;
        } else {
            if (tid == 0u) scratch_act[slot_idx] = 0u;
        }
        __syncthreads();
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kBusThreads) void r4d_npack_bus_eval_ring_kernel(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint64_t* __restrict__ probe_keys, uint32_t p_ld, uint32_t max_probes,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    float* __restrict__ scratch_v,
    uint32_t* __restrict__ scratch_act,
    uint32_t M, uint32_t d_ring) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_bus_eval_ring_run(q_bus, q_ld, probe_keys, p_ld, max_probes,
                                ring_descs_u32, n_rings, on_rows, seq_active, max_seqs,
                                row_scales_f16, scratch_v, scratch_act, M, d_ring);
    if constexpr (CH::on) r4d_chain_done();
}

/* Parallel multi-ring Kernel 2b: deterministic in-order ring reduction + bus pre-clamp (~1 us). */
__device__ __forceinline__ void r4d_npack_bus_reduce_run(
    const float* __restrict__ scratch_v,
    const uint32_t* __restrict__ scratch_act,
    float* __restrict__ v_bus, uint32_t v_ld,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t n_rings, uint32_t d_ring, float bus_norm_cap) {
    __shared__ float    s_v[kMaxLdsRing];
    __shared__ float    s_red[kWaves];
    __shared__ uint32_t s_act[kRadNpackMaxRings];

    const uint32_t tid = threadIdx.x;
    const uint32_t m   = blockIdx.x;
    if (m >= M) return;

    if (tid < n_rings) s_act[tid] = scratch_act[(size_t)m * n_rings + tid];
    __syncthreads();

    uint32_t any = 0u;
    for (uint32_t r = 0u; r < n_rings; ++r) any |= s_act[r];

    float* v_row = v_bus + (size_t)m * v_ld;
    if (any == 0u) {
        for (uint32_t j = tid; j < d_ring; j += kThreads) v_row[j] = 0.0f;
        if (tid == 0u) v_active[m] = 0u;
        return;
    }

    float local_vss = 0.0f;
    for (uint32_t j = tid; j < d_ring; j += kThreads) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < n_rings; ++r) {
            if (s_act[r] != 0u) {
                acc += scratch_v[((size_t)m * n_rings + r) * d_ring + j];
            }
        }
        s_v[j] = acc;
        local_vss += acc * acc;
    }
    const float v_ss = npk_block_sum(local_vss, s_red, tid);
    if (!(v_ss > 0.0f) || !isfinite(v_ss)) {
        for (uint32_t j = tid; j < d_ring; j += kThreads) v_row[j] = 0.0f;
        if (tid == 0u) v_active[m] = 0u;
        return;
    }

    float sc = 1.0f;
    if (bus_norm_cap > 0.0f && isfinite(bus_norm_cap)) {
        const float vn = sqrtf(v_ss);
        if (vn > bus_norm_cap) sc = bus_norm_cap / vn;
    }
    for (uint32_t j = tid; j < d_ring; j += kThreads) v_row[j] = s_v[j] * sc;
    if (tid == 0u) v_active[m] = 1u;
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_bus_reduce_kernel(
    const float* __restrict__ scratch_v,
    const uint32_t* __restrict__ scratch_act,
    float* __restrict__ v_bus, uint32_t v_ld,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t n_rings, uint32_t d_ring, float bus_norm_cap) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_bus_reduce_run(scratch_v, scratch_act, v_bus, v_ld, v_active,
                             M, n_rings, d_ring, bus_norm_cap);
    if constexpr (CH::on) r4d_chain_done();
}

/* Multi-WG decode Kernel 2a: dim3(splits, n_rings, M) spreads W_k_bus, W_v_bus, and K_bus across
 * 16..32 CUs so B=1 decode never stalls on a single CU. Zero host sync, 100% HIP-Graph safe. */
__device__ __forceinline__ void r4d_npack_bus_split_s1_run(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint64_t* __restrict__ probe_keys, uint32_t p_ld, uint32_t max_probes,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    float* __restrict__ eng_v,
    float* __restrict__ kv_logits,
    float* __restrict__ eng_stats,
    uint32_t* __restrict__ ring_flags,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t d_ring, uint32_t splits) {
    __shared__ float    s_q[kMaxLdsRing];
    __shared__ float    s_et[kMaxLdsDe];
    __shared__ int32_t  s_probe_slots[kRadNpackMaxProbes];
    __shared__ int32_t  s_hits[kRadNpackMaxHits];
    __shared__ uint32_t s_n_hits;
    __shared__ float    s_red[kWaves];
    __shared__ alignas(8) uint32_t s_desc_raw[kRadNpackRingDescWords];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    if (tile >= splits || r >= n_rings || m >= M) return;

    if (tile == 0u && r == 0u && tid == 0u) v_active[m] = 0u;

    const size_t slot_idx = (size_t)m * n_rings + r;
    const uint32_t eff_mask = rad_npack_eff_mask(on_rows, m, seq_active, max_seqs, n_rings);
    if (((eff_mask >> r) & 1u) == 0u) {
        if (tile == 0u && tid == 0u) ring_flags[slot_idx] = 0u;
        return;
    }

    if (tid < kRadNpackRingDescWords) {
        s_desc_raw[tid] = ring_descs_u32[(size_t)r * kRadNpackRingDescWords + tid];
    }
    __syncthreads();
    const RadNpackRingSlotDesc& ring =
        *reinterpret_cast<const RadNpackRingSlotDesc*>(s_desc_raw);

    const uint32_t seq_slot = rad_npack_on_seq_slot(on_rows[(size_t)m * 2u + 1u]);
    float r_scale = ring.ring_weight;
    if (row_scales_f16 && seq_slot < max_seqs) {
        r_scale *= rad_npack_f16_to_f32(row_scales_f16[(size_t)seq_slot * kRadNpackMaxRings + r]);
    }
    if (!(r_scale > 0.0f) || !isfinite(r_scale)) {
        if (tile == 0u && tid == 0u) ring_flags[slot_idx] = 0u;
        return;
    }

    const float* qr = q_bus + (size_t)m * q_ld;
    float local_qs = 0.0f;
    for (uint32_t j = tid; j < d_ring; j += kThreads) {
        const float qv = qr[j];
        s_q[j] = qv;
        local_qs += qv * qv;
    }
    const float q_ss = npk_block_sum(local_qs, s_red, tid);
    const float q_norm = sqrtf(q_ss);
    const float inv_qn = 1.0f / (q_norm > 1e-6f ? q_norm : 1e-6f);
    for (uint32_t j = tid; j < d_ring; j += kThreads) s_q[j] *= inv_qn;
    __syncthreads();

    const bool f32_w = (ring.flags & kRadNpackRingWeightsF32) != 0u;
    uint32_t rflag = 0u;

    /* ---- Pillar 2: Engram split over d_ring ---- */
    const uint64_t* pr = (probe_keys && max_probes > 0u)
                             ? (probe_keys + (size_t)m * p_ld) : nullptr;
    if ((ring.flags & kRadNpackRingHasEngram) != 0u &&
        pr != nullptr && max_probes > 0u &&
        ring.eng_d_e > 0u && ring.eng_d_e <= kMaxLdsDe &&
        ring.eng_n_active > 0u &&
        ring.eng_active_table != 0ull && ring.eng_w_k_bus != 0ull && ring.eng_w_v_bus != 0ull) {
        const uint32_t scan_p = (max_probes < kRadNpackMaxProbes) ? max_probes : kRadNpackMaxProbes;
        const bool direct_slots = (ring.flags & kRadNpackRingDirectSlots) != 0u;
        const auto* ht_keys  = reinterpret_cast<const uint64_t*>((uintptr_t)ring.eng_ht_keys);
        const auto* ht_slots = reinterpret_cast<const int32_t*>((uintptr_t)ring.eng_ht_slots);

        if (tid < scan_p) {
            const uint64_t key = pr[tid];
            int32_t sl = 0;
            if (key != 0ull) {
                if (direct_slots) {
                    if (key <= (uint64_t)ring.eng_n_active) sl = (int32_t)key;
                } else {
                    sl = rad_npack_ht_probe(ht_keys, ht_slots, ring.eng_ht_cap, ring.eng_n_active, key);
                }
            }
            s_probe_slots[tid] = sl;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t max_hits = ring.eng_max_hits;
            if (max_hits == 0u || max_hits > kRadNpackMaxHits) max_hits = kRadNpackMaxHits;
            uint32_t nh = 0u;
            for (uint32_t p = 0u; p < scan_p && nh < max_hits; ++p) {
                const int32_t sl = s_probe_slots[p];
                if (sl <= 0) continue;
                bool dup = false;
                for (uint32_t h = 0u; h < nh; ++h) {
                    if (s_hits[h] == sl) { dup = true; break; }
                }
                if (!dup) s_hits[nh++] = sl;
            }
            s_n_hits = nh;
        }
        __syncthreads();

        const uint32_t nh = s_n_hits;
        if (nh > 0u) {
            rflag |= 1u;
            const uint32_t d_e = ring.eng_d_e;
            const float inv_nh = 1.0f / (float)nh;
            const float* idf   = reinterpret_cast<const float*>((uintptr_t)ring.eng_inv_freq);

            if (!f32_w) {
                const auto* act = reinterpret_cast<const uint16_t*>((uintptr_t)ring.eng_active_table);
                for (uint32_t k = tid; k < d_e; k += kThreads) {
                    float acc = 0.0f;
                    for (uint32_t h = 0u; h < nh; ++h) {
                        const uint32_t sl = (uint32_t)s_hits[h];
                        const float sw = idf ? idf[sl] : 1.0f;
                        acc += rad_npack_bf16_to_f32(act[(size_t)(sl - 1u) * d_e + k]) * sw;
                    }
                    s_et[k] = acc * inv_nh;
                }
            } else {
                const auto* act = reinterpret_cast<const float*>((uintptr_t)ring.eng_active_table);
                for (uint32_t k = tid; k < d_e; k += kThreads) {
                    float acc = 0.0f;
                    for (uint32_t h = 0u; h < nh; ++h) {
                        const uint32_t sl = (uint32_t)s_hits[h];
                        const float sw = idf ? idf[sl] : 1.0f;
                        acc += act[(size_t)(sl - 1u) * d_e + k] * sw;
                    }
                    s_et[k] = acc * inv_nh;
                }
            }
            __syncthreads();

            const uint32_t j_lo = (tile * d_ring) / splits;
            const uint32_t j_hi = ((tile + 1u) * d_ring) / splits;
            float* dst_ev = eng_v + slot_idx * d_ring;
            float local_kss = 0.0f, local_qk = 0.0f;

            if (!f32_w) {
                const auto* wk = reinterpret_cast<const uint16_t*>((uintptr_t)ring.eng_w_k_bus);
                const auto* wv = reinterpret_cast<const uint16_t*>((uintptr_t)ring.eng_w_v_bus);
                uint32_t j = j_lo + wave * 2u;
                for (; j + 1u < j_hi; j += kWaves * 2u) {
                    float kr0 = 0.0f, kr1 = 0.0f, vr0 = 0.0f, vr1 = 0.0f;
                    npk_dot2_bf16_lds(wk + (size_t)j * d_e, wk + (size_t)(j + 1u) * d_e,
                                      s_et, d_e, lane, kr0, kr1);
                    npk_dot2_bf16_lds(wv + (size_t)j * d_e, wv + (size_t)(j + 1u) * d_e,
                                      s_et, d_e, lane, vr0, vr1);
                    if (lane == 0u) {
                        local_kss += kr0 * kr0 + kr1 * kr1;
                        local_qk  += s_q[j] * kr0 + s_q[j + 1u] * kr1;
                        dst_ev[j]      = vr0;
                        dst_ev[j + 1u] = vr1;
                    }
                }
                if (j < j_hi) {
                    const float kr = npk_dot_bf16_lds(wk + (size_t)j * d_e, s_et, d_e, lane);
                    const float vr = npk_dot_bf16_lds(wv + (size_t)j * d_e, s_et, d_e, lane);
                    if (lane == 0u) {
                        local_kss += kr * kr;
                        local_qk  += s_q[j] * kr;
                        dst_ev[j]  = vr;
                    }
                }
            } else {
                const auto* wk = reinterpret_cast<const float*>((uintptr_t)ring.eng_w_k_bus);
                const auto* wv = reinterpret_cast<const float*>((uintptr_t)ring.eng_w_v_bus);
                for (uint32_t j = j_lo + wave; j < j_hi; j += kWaves) {
                    const float kr = npk_dot_f32_lds(wk + (size_t)j * d_e, s_et, d_e, lane);
                    const float vr = npk_dot_f32_lds(wv + (size_t)j * d_e, s_et, d_e, lane);
                    if (lane == 0u) {
                        local_kss += kr * kr;
                        local_qk  += s_q[j] * kr;
                        dst_ev[j]  = vr;
                    }
                }
            }
            const float k_ss_t   = npk_block_sum(local_kss, s_red, tid);
            const float qk_dot_t = npk_block_sum(local_qk, s_red, tid);
            if (tid == 0u) {
                const size_t st_off = (slot_idx * kMaxBusSplits + tile) * 2u;
                eng_stats[st_off + 0u] = k_ss_t;
                eng_stats[st_off + 1u] = qk_dot_t;
            }
        }
    }

    /* ---- Pillar 3: KVMem K_bus scoring split over M_kv ---- */
    if ((ring.flags & kRadNpackRingHasKvmem) != 0u &&
        ring.kv_num_slots > 0u && ring.kv_keys != 0ull && ring.kv_values != 0ull) {
        const uint32_t M_kv = ring.kv_num_slots;
        if (M_kv <= kMaxLdsKv) {
            rflag |= 2u;
            const float eff_scale = ring.kv_eff_scale;
            const uint32_t s_lo = (tile * M_kv) / splits;
            const uint32_t s_hi = ((tile + 1u) * M_kv) / splits;
            float* dst_lg = kv_logits + slot_idx * kMaxLdsKv;

            if (!f32_w) {
                const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                uint32_t s = s_lo + wave * 2u;
                for (; s + 1u < s_hi; s += kWaves * 2u) {
                    float d0 = 0.0f, ks0 = 0.0f, d1 = 0.0f, ks1 = 0.0f;
                    npk_dot2_norm_bf16_lds(keys + (size_t)s * d_ring,
                                           keys + (size_t)(s + 1u) * d_ring,
                                           s_q, d_ring, lane, d0, ks0, d1, ks1);
                    if (lane == 0u) {
                        const float kn0 = sqrtf(ks0);
                        const float kn1 = sqrtf(ks1);
                        dst_lg[s]      = (d0 / (kn0 > 1e-6f ? kn0 : 1e-6f)) * eff_scale;
                        dst_lg[s + 1u] = (d1 / (kn1 > 1e-6f ? kn1 : 1e-6f)) * eff_scale;
                    }
                }
                if (s < s_hi) {
                    float dot = 0.0f, ks = 0.0f;
                    npk_dot_norm_bf16_lds(keys + (size_t)s * d_ring, s_q, d_ring, lane, dot, ks);
                    if (lane == 0u) {
                        const float kn = sqrtf(ks);
                        dst_lg[s] = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                    }
                }
            } else {
                const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                for (uint32_t s = s_lo + wave; s < s_hi; s += kWaves) {
                    const float* kr = keys + (size_t)s * d_ring;
                    float dot = 0.0f, ks = 0.0f;
                    for (uint32_t j = lane; j < d_ring; j += kWave32) {
                        const float kv = kr[j];
                        dot += kv * s_q[j];
                        ks  += kv * kv;
                    }
                    dot = r4d_wave_sum(dot);
                    ks  = r4d_wave_sum(ks);
                    if (lane == 0u) {
                        const float kn = sqrtf(ks);
                        dst_lg[s] = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                    }
                }
            }
        } else {
            rflag |= 4u; /* M_kv > 512: stage 2 runs streaming 2-pass online KVMem on its columns */
        }
    }

    if (tile == 0u && tid == 0u) ring_flags[slot_idx] = rflag;
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_bus_split_s1_kernel(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint64_t* __restrict__ probe_keys, uint32_t p_ld, uint32_t max_probes,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    float* __restrict__ eng_v,
    float* __restrict__ kv_logits,
    float* __restrict__ eng_stats,
    uint32_t* __restrict__ ring_flags,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t d_ring, uint32_t splits) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_bus_split_s1_run(q_bus, q_ld, probe_keys, p_ld, max_probes,
                               ring_descs_u32, n_rings, on_rows, seq_active, max_seqs,
                               row_scales_f16, eng_v, kv_logits, eng_stats, ring_flags,
                               v_active, M, d_ring, splits);
    if constexpr (CH::on) r4d_chain_done();
}

/* Multi-WG decode Kernel 2b: dim3(v_splits, M) fuses Engram gate + KVMem softmax + V_bus tile
 * accumulation across 8 CUs (for d_ring=512: 64 cols/WG, 32 groups x 4 uint4 loads/thread!). */
__device__ __forceinline__ void r4d_npack_bus_split_s2_run(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    const float* __restrict__ eng_v,
    const float* __restrict__ kv_logits,
    const float* __restrict__ eng_stats,
    const uint32_t* __restrict__ ring_flags,
    float* __restrict__ v_bus, uint32_t v_ld,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t d_ring, uint32_t splits, uint32_t v_splits) {
    __shared__ float    s_v_tile[kMaxLdsRing];
    __shared__ float    s_logits[kMaxLdsKv];
    __shared__ float    s_red[kWaves];
    __shared__ alignas(8) uint32_t s_desc_raw[kRadNpackRingDescWords];
    __shared__ float    s_q_ovf[kMaxLdsRing]; /* Only populated if rare M_kv > 512 ring present */
    __shared__ float    s_grp_buf[32u * 64u]; /* 8 KiB LDS for 32-group uint4 V_bus fast reduction */

    const uint32_t tid      = threadIdx.x;
    const uint32_t tile     = blockIdx.x;
    const uint32_t m        = blockIdx.y;
    if (tile >= v_splits || m >= M) return;

    const uint32_t tile_cols = (v_splits > 1u) ? (d_ring / v_splits) : d_ring;
    const uint32_t j_lo      = tile * tile_cols;
    const uint32_t j_hi      = (tile + 1u == v_splits) ? d_ring : (j_lo + tile_cols);
    const uint32_t tile_len  = j_hi - j_lo;

    float* v_row = v_bus + (size_t)m * v_ld;
    const uint32_t eff_mask = rad_npack_eff_mask(on_rows, m, seq_active, max_seqs, n_rings);
    if (eff_mask == 0u) {
        for (uint32_t k = tid; k < tile_len; k += kThreads) v_row[j_lo + k] = 0.0f;
        return;
    }

    for (uint32_t k = tid; k < tile_len; k += kThreads) s_v_tile[k] = 0.0f;
    __syncthreads();

    const uint32_t seq_slot = rad_npack_on_seq_slot(on_rows[(size_t)m * 2u + 1u]);
    bool any_fired = false;
    bool q_ovf_loaded = false;

    for (uint32_t r = 0u; r < n_rings; ++r) {
        if (((eff_mask >> r) & 1u) == 0u) continue;
        const size_t slot_idx = (size_t)m * n_rings + r;
        const uint32_t rflag = ring_flags[slot_idx];
        if (rflag == 0u) continue;

        if (tid < kRadNpackRingDescWords) {
            s_desc_raw[tid] = ring_descs_u32[(size_t)r * kRadNpackRingDescWords + tid];
        }
        __syncthreads();
        const RadNpackRingSlotDesc& ring =
            *reinterpret_cast<const RadNpackRingSlotDesc*>(s_desc_raw);

        float r_scale = ring.ring_weight;
        if (row_scales_f16 && seq_slot < max_seqs) {
            r_scale *= rad_npack_f16_to_f32(row_scales_f16[(size_t)seq_slot * kRadNpackMaxRings + r]);
        }
        if (!(r_scale > 0.0f) || !isfinite(r_scale)) continue;

        /* ---- Pillar 2 Engram gate & scaled accumulate ---- */
        if ((rflag & 1u) != 0u) {
            float kss_p = 0.0f, qk_p = 0.0f;
            if (tid < splits) {
                const size_t st_off = (slot_idx * kMaxBusSplits + tid) * 2u;
                kss_p = eng_stats[st_off + 0u];
                qk_p  = eng_stats[st_off + 1u];
            }
            const float k_ss   = npk_block_sum(kss_p, s_red, tid);
            const float qk_dot = npk_block_sum(qk_p, s_red, tid);
            const float k_norm = sqrtf(k_ss);
            const float cos_sim = qk_dot / (k_norm > 1e-6f ? k_norm : 1e-6f);

            float s_g = ring.eng_s_gate;
            if (s_g < 1.0f) s_g = 1.0f;
            if (s_g > 32.0f) s_g = 32.0f;
            const float logit = s_g * cos_sim + ring.eng_b_gate;
            const float alpha = 1.0f / (1.0f + expf(-logit));

            float alpha_eff = alpha;
            if (ring.eng_eps > 0.0f) {
                const float eps = (ring.eng_eps < (1.0f - 1e-6f)) ? ring.eng_eps : (1.0f - 1e-6f);
                alpha_eff = (alpha <= eps) ? 0.0f : ((alpha - eps) / (1.0f - eps));
            }
            if (alpha_eff > 0.0f && isfinite(alpha_eff)) {
                const float mult = r_scale * alpha_eff;
                const float* src_ev = eng_v + slot_idx * d_ring + j_lo;
                for (uint32_t k = tid; k < tile_len; k += kThreads) {
                    s_v_tile[k] += mult * src_ev[k];
                }
                __syncthreads();
                any_fired = true;
            }
        }

        /* ---- Pillar 3 KVMem softmax + V_bus tile accumulation ---- */
        const bool f32_w = (ring.flags & kRadNpackRingWeightsF32) != 0u;
        if ((rflag & 2u) != 0u) {
            const uint32_t M_kv = ring.kv_num_slots;
            const float eff_null = ring.kv_eff_null_logit;
            const float* src_lg = kv_logits + slot_idx * kMaxLdsKv;

            float local_max = (tid == 0u) ? eff_null : -INFINITY;
            for (uint32_t s = tid; s < M_kv; s += kThreads) {
                const float lg = src_lg[s];
                s_logits[s] = lg;
                if (lg > local_max) local_max = lg;
            }
            const float max_l = npk_block_max(local_max, s_red, tid);
            const float e_null = expf(eff_null - max_l);
            float local_sum = (tid == 0u) ? e_null : 0.0f;
            for (uint32_t s = tid; s < M_kv; s += kThreads) {
                const float e = expf(s_logits[s] - max_l);
                s_logits[s] = e;
                local_sum += e;
            }
            const float sum_e = npk_block_sum(local_sum, s_red, tid);
            if (sum_e > 0.0f && isfinite(sum_e)) {
                const float inv_sum  = 1.0f / sum_e;
                const float p_null   = e_null * inv_sum;
                const float non_null = 1.0f - p_null;
                float gate_mult = 1.0f;
                if (ring.kv_eps > 0.0f) {
                    const float eps = (ring.kv_eps < (1.0f - 1e-6f)) ? ring.kv_eps : (1.0f - 1e-6f);
                    if (non_null <= eps) gate_mult = 0.0f;
                    else {
                        const float eff_active = (non_null - eps) / (1.0f - eps);
                        gate_mult = eff_active / (non_null > 1e-8f ? non_null : 1e-8f);
                    }
                }
                if (gate_mult > 0.0f && isfinite(gate_mult)) {
                    const float w_scale = r_scale * gate_mult * inv_sum;
                    for (uint32_t s = tid; s < M_kv; s += kThreads) s_logits[s] *= w_scale;
                    __syncthreads();

                    if (!f32_w) {
                        const auto* vals = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_values);
                        const bool fast_t64 = (tile_len == 64u) && ((d_ring & 7u) == 0u) &&
                                              ((j_lo & 7u) == 0u) && ((((uintptr_t)vals) & 15u) == 0u);
                        if (fast_t64) {
                            /* 32 groups x 8 threads (= 256 threads, 100% utilized, 4 uint4 loads/thr at M=128!) */
                            const uint32_t grp  = tid >> 3;        /* 0..31 */
                            const uint32_t col8 = tid & 7u;        /* 0..7 -> 64 cols */
                            const uint32_t n8   = d_ring >> 3;
                            const uint32_t j8   = (j_lo >> 3) + col8;
                            const auto* vals16  = reinterpret_cast<const uint4*>(vals);
                            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                            for (uint32_t s = grp; s < M_kv; s += 32u) {
                                const uint4 w = vals16[(size_t)s * n8 + j8];
                                const float p = s_logits[s];
                                a0 += p * bf16w_lo(w.x); a1 += p * bf16w_hi(w.x);
                                a2 += p * bf16w_lo(w.y); a3 += p * bf16w_hi(w.y);
                                a4 += p * bf16w_lo(w.z); a5 += p * bf16w_hi(w.z);
                                a6 += p * bf16w_lo(w.w); a7 += p * bf16w_hi(w.w);
                            }
                            float* gp = s_grp_buf + (size_t)grp * 64u + (col8 << 3);
                            gp[0] = a0; gp[1] = a1; gp[2] = a2; gp[3] = a3;
                            gp[4] = a4; gp[5] = a5; gp[6] = a6; gp[7] = a7;
                            __syncthreads();
                            if (tid < 64u) {
                                float sum = 0.0f;
#pragma unroll
                                for (uint32_t g = 0u; g < 32u; ++g) sum += s_grp_buf[g * 64u + tid];
                                s_v_tile[tid] += sum;
                            }
                            __syncthreads();
                        } else {
                            for (uint32_t k = tid; k < tile_len; k += kThreads) {
                                float acc = 0.0f;
                                for (uint32_t s = 0u; s < M_kv; ++s) {
                                    acc += s_logits[s] * rad_npack_bf16_to_f32(vals[(size_t)s * d_ring + j_lo + k]);
                                }
                                s_v_tile[k] += acc;
                            }
                            __syncthreads();
                        }
                    } else {
                        const auto* vals = reinterpret_cast<const float*>((uintptr_t)ring.kv_values);
                        for (uint32_t k = tid; k < tile_len; k += kThreads) {
                            float acc = 0.0f;
                            for (uint32_t s = 0u; s < M_kv; ++s) {
                                acc += s_logits[s] * vals[(size_t)s * d_ring + j_lo + k];
                            }
                            s_v_tile[k] += acc;
                        }
                        __syncthreads();
                    }
                    any_fired = true;
                }
            }
        } else if ((rflag & 4u) != 0u) {
            /* Rare M_kv > 512 fallback: streaming 2-pass online softmax on this tile's columns. */
            if (!q_ovf_loaded) {
                const float* qr = q_bus + (size_t)m * q_ld;
                float lqs = 0.0f;
                for (uint32_t j = tid; j < d_ring; j += kThreads) {
                    const float qv = qr[j];
                    s_q_ovf[j] = qv;
                    lqs += qv * qv;
                }
                const float qn = sqrtf(npk_block_sum(lqs, s_red, tid));
                const float iqn = 1.0f / (qn > 1e-6f ? qn : 1e-6f);
                for (uint32_t j = tid; j < d_ring; j += kThreads) s_q_ovf[j] *= iqn;
                __syncthreads();
                q_ovf_loaded = true;
            }
            const uint32_t wave = tid >> 5;
            const uint32_t lane = tid & 31u;
            const uint32_t M_kv = ring.kv_num_slots;
            const float eff_null  = ring.kv_eff_null_logit;
            const float eff_scale = ring.kv_eff_scale;
            float local_max = (tid == 0u) ? eff_null : -INFINITY;
            for (uint32_t s = wave; s < M_kv; s += kWaves) {
                float dot = 0.0f, ks = 0.0f;
                if (!f32_w) {
                    const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                    npk_dot_norm_bf16_lds(keys + (size_t)s * d_ring, s_q_ovf, d_ring, lane, dot, ks);
                } else {
                    const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                    for (uint32_t j = lane; j < d_ring; j += kWave32) {
                        const float kv = keys[(size_t)s * d_ring + j];
                        dot += kv * s_q_ovf[j]; ks += kv * kv;
                    }
                    dot = r4d_wave_sum(dot); ks = r4d_wave_sum(ks);
                }
                if (lane == 0u) {
                    const float kn = sqrtf(ks);
                    const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                    if (lg > local_max) local_max = lg;
                }
            }
            const float max_l = npk_block_max(local_max, s_red, tid);
            const float e_null = expf(eff_null - max_l);
            float local_sum = (tid == 0u) ? e_null : 0.0f;
            for (uint32_t s = wave; s < M_kv; s += kWaves) {
                float dot = 0.0f, ks = 0.0f;
                if (!f32_w) {
                    const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                    npk_dot_norm_bf16_lds(keys + (size_t)s * d_ring, s_q_ovf, d_ring, lane, dot, ks);
                } else {
                    const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                    for (uint32_t j = lane; j < d_ring; j += kWave32) {
                        const float kv = keys[(size_t)s * d_ring + j];
                        dot += kv * s_q_ovf[j]; ks += kv * kv;
                    }
                    dot = r4d_wave_sum(dot); ks = r4d_wave_sum(ks);
                }
                if (lane == 0u) {
                    const float kn = sqrtf(ks);
                    const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale;
                    local_sum += expf(lg - max_l);
                }
            }
            const float sum_e = npk_block_sum(local_sum, s_red, tid);
            if (sum_e > 0.0f && isfinite(sum_e)) {
                const float inv_sum  = 1.0f / sum_e;
                const float non_null = 1.0f - e_null * inv_sum;
                float gate_mult = 1.0f;
                if (ring.kv_eps > 0.0f) {
                    const float eps = (ring.kv_eps < (1.0f - 1e-6f)) ? ring.kv_eps : (1.0f - 1e-6f);
                    if (non_null <= eps) gate_mult = 0.0f;
                    else gate_mult = ((non_null - eps) / (1.0f - eps)) / (non_null > 1e-8f ? non_null : 1e-8f);
                }
                if (gate_mult > 0.0f && isfinite(gate_mult)) {
                    const float w_scale = r_scale * gate_mult * inv_sum;
                    for (uint32_t base = 0u; base < M_kv; base += kMaxLdsKv) {
                        const uint32_t chunk = (M_kv - base < kMaxLdsKv) ? (M_kv - base) : kMaxLdsKv;
                        for (uint32_t s = wave; s < chunk; s += kWaves) {
                            float dot = 0.0f, ks = 0.0f;
                            if (!f32_w) {
                                const auto* keys = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_keys);
                                npk_dot_norm_bf16_lds(keys + (size_t)(base + s) * d_ring, s_q_ovf, d_ring, lane, dot, ks);
                            } else {
                                const auto* keys = reinterpret_cast<const float*>((uintptr_t)ring.kv_keys);
                                for (uint32_t j = lane; j < d_ring; j += kWave32) {
                                    const float kv = keys[(size_t)(base + s) * d_ring + j];
                                    dot += kv * s_q_ovf[j]; ks += kv * kv;
                                }
                                dot = r4d_wave_sum(dot); ks = r4d_wave_sum(ks);
                            }
                            if (lane == 0u) {
                                const float kn = sqrtf(ks);
                                s_logits[s] = expf((dot / (kn > 1e-6f ? kn : 1e-6f)) * eff_scale - max_l) * w_scale;
                            }
                        }
                        __syncthreads();
                        for (uint32_t k = tid; k < tile_len; k += kThreads) {
                            float acc = 0.0f;
                            if (!f32_w) {
                                const auto* vals = reinterpret_cast<const uint16_t*>((uintptr_t)ring.kv_values);
                                for (uint32_t s = 0u; s < chunk; ++s)
                                    acc += s_logits[s] * rad_npack_bf16_to_f32(vals[(size_t)(base + s) * d_ring + j_lo + k]);
                            } else {
                                const auto* vals = reinterpret_cast<const float*>((uintptr_t)ring.kv_values);
                                for (uint32_t s = 0u; s < chunk; ++s)
                                    acc += s_logits[s] * vals[(size_t)(base + s) * d_ring + j_lo + k];
                            }
                            s_v_tile[k] += acc;
                        }
                        __syncthreads();
                    }
                    any_fired = true;
                }
            }
        }
    }

    if (!any_fired) {
        for (uint32_t k = tid; k < tile_len; k += kThreads) v_row[j_lo + k] = 0.0f;
        return;
    }

    float local_vss = 0.0f;
    for (uint32_t k = tid; k < tile_len; k += kThreads) {
        const float vv = s_v_tile[k];
        local_vss += vv * vv;
    }
    const float tile_vss = npk_block_sum(local_vss, s_red, tid);
    const bool tile_ok = (tile_vss > 0.0f) && isfinite(tile_vss);
    for (uint32_t k = tid; k < tile_len; k += kThreads) {
        v_row[j_lo + k] = tile_ok ? s_v_tile[k] : 0.0f;
    }
    if (tid == 0u && tile_ok) atomicOr(&v_active[m], 1u);
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_bus_split_s2_kernel(
    const float* __restrict__ q_bus, uint32_t q_ld,
    const uint32_t* __restrict__ ring_descs_u32, uint32_t n_rings,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const uint16_t* __restrict__ row_scales_f16,
    const float* __restrict__ eng_v,
    const float* __restrict__ kv_logits,
    const float* __restrict__ eng_stats,
    const uint32_t* __restrict__ ring_flags,
    float* __restrict__ v_bus, uint32_t v_ld,
    uint32_t* __restrict__ v_active,
    uint32_t M, uint32_t d_ring, uint32_t splits, uint32_t v_splits) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_bus_split_s2_run(q_bus, q_ld, ring_descs_u32, n_rings, on_rows, seq_active, max_seqs,
                               row_scales_f16, eng_v, kv_logits, eng_stats, ring_flags,
                               v_bus, v_ld, v_active, M, d_ring, splits, v_splits);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== Kernel 3: hc_npack_socket_inject */

/* Kernel 3a: multi-WG W_value_in @ v_bus * rms_hbar -> delta_core[M, d_core]. */
__device__ __forceinline__ void r4d_npack_vproj_gemv_run(
    const float* __restrict__ v_bus, uint32_t v_ld,
    const float* __restrict__ rms_hbar,
    const uint32_t* __restrict__ v_active,
    const uint16_t* __restrict__ w_value_in, uint32_t w_ld,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    float* __restrict__ delta_core,
    uint32_t M, uint32_t d_core, uint32_t d_ring) {
    __shared__ float s_v[kMaxLdsRing];
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t row_base = blockIdx.x * kVRowsPerWG;

    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        if (v_active[m] == 0u) continue;
        if (rad_npack_row_active_mask(on_rows, m, seq_active, max_seqs) == 0u) continue;
        const float rms = rms_hbar[m];
        if (!(rms > 0.0f) || !isfinite(rms)) continue;

        const float* vr = v_bus + (size_t)m * v_ld;
        for (uint32_t j = tid; j < d_ring; j += kThreads) s_v[j] = vr[j];
        __syncthreads();

        float* dc = delta_core + (size_t)m * d_core;
        const uint32_t i0 = row_base + wave * kVRowsPerWave;
        if (i0 + 3u < d_core) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            npk_dot2_bf16_lds(w_value_in + (size_t)(i0 + 0u) * w_ld,
                              w_value_in + (size_t)(i0 + 1u) * w_ld,
                              s_v, d_ring, lane, d0, d1);
            npk_dot2_bf16_lds(w_value_in + (size_t)(i0 + 2u) * w_ld,
                              w_value_in + (size_t)(i0 + 3u) * w_ld,
                              s_v, d_ring, lane, d2, d3);
            if (lane == 0u) {
                dc[i0 + 0u] = d0 * rms;
                dc[i0 + 1u] = d1 * rms;
                dc[i0 + 2u] = d2 * rms;
                dc[i0 + 3u] = d3 * rms;
            }
        } else {
            for (uint32_t k = 0u; k < kVRowsPerWave; ++k) {
                const uint32_t i = i0 + k;
                if (i < d_core) {
                    const float dot = npk_dot_bf16_lds(w_value_in + (size_t)i * w_ld, s_v, d_ring, lane);
                    if (lane == 0u) dc[i] = dot * rms;
                }
            }
        }
        __syncthreads();
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_vproj_gemv_kernel(
    const float* __restrict__ v_bus, uint32_t v_ld,
    const float* __restrict__ rms_hbar,
    const uint32_t* __restrict__ v_active,
    const uint16_t* __restrict__ w_value_in, uint32_t w_ld,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    float* __restrict__ delta_core,
    uint32_t M, uint32_t d_core, uint32_t d_ring) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_vproj_gemv_run(v_bus, v_ld, rms_hbar, v_active, w_value_in, w_ld,
                             on_rows, seq_active, max_seqs, delta_core, M, d_core, d_ring);
    if constexpr (CH::on) r4d_chain_done();
}

/* Kernel 3b: exact per-stream norm cap ||delta_{s,c}||_2 <= rho * ||h_{s,c}||_2 + BF16 add. */
__device__ __forceinline__ void r4d_npack_inject_cap_add_run(
    uint16_t* __restrict__ h, uint32_t h_ld,
    const float* __restrict__ delta_core,
    const float* __restrict__ rms_hbar,
    const uint32_t* __restrict__ v_active,
    const float* __restrict__ stream_scale,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    uint32_t M, uint32_t d_core, uint32_t hc, float norm_cap_rho) {
    __shared__ float s_red[kWaves];
    const uint32_t tid = threadIdx.x;
    const uint32_t c   = blockIdx.x;
    if (c >= hc) return;

    const float ss_c = stream_scale[c];
    if (ss_c == 0.0f || !isfinite(ss_c)) return;

    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        if (v_active[m] == 0u) continue;
        if (rad_npack_row_active_mask(on_rows, m, seq_active, max_seqs) == 0u) continue;
        const float rms = rms_hbar[m];
        if (!(rms > 0.0f) || !isfinite(rms)) continue;

        uint16_t* hs = h + (size_t)m * h_ld + (size_t)c * d_core;
        const float* dc = delta_core + (size_t)m * d_core;

        const bool vec8_fast = (d_core <= kThreads * 8u) && ((d_core & 7u) == 0u) &&
                               ((((uintptr_t)hs) & 15u) == 0u) && ((((uintptr_t)dc) & 15u) == 0u);
        if (vec8_fast) {
            /* Single-pass uint4/float4 register fast path (Qwen4 d_core=2048 -> 1 uint4 load + 1 uint4 store/thread!). */
            const uint32_t n8 = d_core >> 3;
            float hf[8], df[8];
            float lh2 = 0.0f, ld2 = 0.0f;
            if (tid < n8) {
                const uint32_t i0 = tid << 3;
                const uint4 hv = *reinterpret_cast<const uint4*>(hs + i0);
                const float4 dv0 = *reinterpret_cast<const float4*>(dc + i0);
                const float4 dv1 = *reinterpret_cast<const float4*>(dc + i0 + 4u);
                hf[0] = bf16w_lo(hv.x); hf[1] = bf16w_hi(hv.x);
                hf[2] = bf16w_lo(hv.y); hf[3] = bf16w_hi(hv.y);
                hf[4] = bf16w_lo(hv.z); hf[5] = bf16w_hi(hv.z);
                hf[6] = bf16w_lo(hv.w); hf[7] = bf16w_hi(hv.w);
                df[0] = dv0.x; df[1] = dv0.y; df[2] = dv0.z; df[3] = dv0.w;
                df[4] = dv1.x; df[5] = dv1.y; df[6] = dv1.z; df[7] = dv1.w;
                lh2 = hf[0]*hf[0] + hf[1]*hf[1] + hf[2]*hf[2] + hf[3]*hf[3]
                    + hf[4]*hf[4] + hf[5]*hf[5] + hf[6]*hf[6] + hf[7]*hf[7];
                ld2 = df[0]*df[0] + df[1]*df[1] + df[2]*df[2] + df[3]*df[3]
                    + df[4]*df[4] + df[5]*df[5] + df[6]*df[6] + df[7]*df[7];
            }
            const float h_ss = npk_block_sum(lh2, s_red, tid);
            const float d_ss = npk_block_sum(ld2, s_red, tid);
            if (!(d_ss > 0.0f) || !isfinite(d_ss) || !isfinite(h_ss)) continue;

            const float h_norm = sqrtf(h_ss);
            const float d_stream_norm = fabsf(ss_c) * sqrtf(d_ss);
            const float denom = d_stream_norm > 1e-6f ? d_stream_norm : 1e-6f;
            float cap_scale = (norm_cap_rho * h_norm) / denom;
            if (cap_scale > 1.0f) cap_scale = 1.0f;
            if (!(cap_scale > 0.0f) || !isfinite(cap_scale)) continue;

            const float eff_s = ss_c * cap_scale;
            if (tid < n8) {
                uint16_t ob[8];
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint16_t d_bf = rad_npack_f32_to_bf16(df[k] * eff_s);
                    ob[k] = rad_npack_f32_to_bf16(hf[k] + rad_npack_bf16_to_f32(d_bf));
                }
                uint4 outv;
                outv.x = (uint32_t)ob[0] | ((uint32_t)ob[1] << 16);
                outv.y = (uint32_t)ob[2] | ((uint32_t)ob[3] << 16);
                outv.z = (uint32_t)ob[4] | ((uint32_t)ob[5] << 16);
                outv.w = (uint32_t)ob[6] | ((uint32_t)ob[7] << 16);
                *reinterpret_cast<uint4*>(hs + (tid << 3)) = outv;
            }
        } else if (d_core <= kThreads * 8u) {
            /* Single-pass register fast path (covers Qwen4 d_core=2048 in 8 elems/thread!). */
            float hf[8], df[8];
            uint32_t cnt = 0u;
            float lh2 = 0.0f, ld2 = 0.0f;
            for (uint32_t i = tid; i < d_core; i += kThreads) {
                const float hv = rad_npack_bf16_to_f32(hs[i]);
                const float dv = dc[i];
                hf[cnt] = hv;
                df[cnt] = dv;
                ++cnt;
                lh2 += hv * hv;
                ld2 += dv * dv;
            }
            const float h_ss = npk_block_sum(lh2, s_red, tid);
            const float d_ss = npk_block_sum(ld2, s_red, tid);
            if (!(d_ss > 0.0f) || !isfinite(d_ss) || !isfinite(h_ss)) continue;

            const float h_norm = sqrtf(h_ss);
            const float d_stream_norm = fabsf(ss_c) * sqrtf(d_ss);
            const float denom = d_stream_norm > 1e-6f ? d_stream_norm : 1e-6f;
            float cap_scale = (norm_cap_rho * h_norm) / denom;
            if (cap_scale > 1.0f) cap_scale = 1.0f;
            if (!(cap_scale > 0.0f) || !isfinite(cap_scale)) continue;

            const float eff_s = ss_c * cap_scale;
            uint32_t k = 0u;
            for (uint32_t i = tid; i < d_core; i += kThreads) {
                const uint16_t d_bf = rad_npack_f32_to_bf16(df[k] * eff_s);
                const float sum = hf[k] + rad_npack_bf16_to_f32(d_bf);
                hs[i] = rad_npack_f32_to_bf16(sum);
                ++k;
            }
        } else {
            /* General 2-pass path for d_core > 2048 (e.g. Gemma 4 d_core=2816). */
            float lh2 = 0.0f, ld2 = 0.0f;
            for (uint32_t i = tid; i < d_core; i += kThreads) {
                const float hv = rad_npack_bf16_to_f32(hs[i]);
                const float dv = dc[i];
                lh2 += hv * hv;
                ld2 += dv * dv;
            }
            const float h_ss = npk_block_sum(lh2, s_red, tid);
            const float d_ss = npk_block_sum(ld2, s_red, tid);
            if (!(d_ss > 0.0f) || !isfinite(d_ss) || !isfinite(h_ss)) continue;

            const float h_norm = sqrtf(h_ss);
            const float d_stream_norm = fabsf(ss_c) * sqrtf(d_ss);
            const float denom = d_stream_norm > 1e-6f ? d_stream_norm : 1e-6f;
            float cap_scale = (norm_cap_rho * h_norm) / denom;
            if (cap_scale > 1.0f) cap_scale = 1.0f;
            if (!(cap_scale > 0.0f) || !isfinite(cap_scale)) continue;

            const float eff_s = ss_c * cap_scale;
            for (uint32_t i = tid; i < d_core; i += kThreads) {
                const uint16_t d_bf = rad_npack_f32_to_bf16(dc[i] * eff_s);
                const float sum = rad_npack_bf16_to_f32(hs[i]) + rad_npack_bf16_to_f32(d_bf);
                hs[i] = rad_npack_f32_to_bf16(sum);
            }
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_inject_cap_add_kernel(
    uint16_t* __restrict__ h, uint32_t h_ld,
    const float* __restrict__ delta_core,
    const float* __restrict__ rms_hbar,
    const uint32_t* __restrict__ v_active,
    const float* __restrict__ stream_scale,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    uint32_t M, uint32_t d_core, uint32_t hc, float norm_cap_rho) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_inject_cap_add_run(h, h_ld, delta_core, rms_hbar, v_active, stream_scale,
                                 on_rows, seq_active, max_seqs, M, d_core, hc, norm_cap_rho);
    if constexpr (CH::on) r4d_chain_done();
}

/* Single-launch no-scratch fallback for Kernel 3 (exact same math when a->scratch == nullptr). */
__device__ __forceinline__ void r4d_npack_inject_fallback_run(
    uint16_t* __restrict__ h, uint32_t h_ld,
    const float* __restrict__ v_bus, uint32_t v_ld,
    const float* __restrict__ rms_hbar,
    const uint32_t* __restrict__ v_active,
    const uint16_t* __restrict__ w_value_in, uint32_t w_ld,
    const float* __restrict__ stream_scale,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_ring, float norm_cap_rho) {
    __shared__ float s_v[kMaxLdsRing];
    __shared__ float s_dc[kMaxLdsCore];
    __shared__ float s_red[kWaves];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m    = blockIdx.x;
    if (m >= M) return;
    if (v_active[m] == 0u) return;
    if (rad_npack_row_active_mask(on_rows, m, seq_active, max_seqs) == 0u) return;
    const float rms = rms_hbar[m];
    if (!(rms > 0.0f) || !isfinite(rms)) return;

    const float* vr = v_bus + (size_t)m * v_ld;
    for (uint32_t j = tid; j < d_ring; j += kThreads) s_v[j] = vr[j];
    __syncthreads();

    float local_d2 = 0.0f;
    for (uint32_t i = wave; i < d_core; i += kWaves) {
        const float d = npk_dot_bf16_lds(w_value_in + (size_t)i * w_ld, s_v, d_ring, lane) * rms;
        if (lane == 0u) {
            s_dc[i] = d;
            local_d2 += d * d;
        }
    }
    const float d_ss = npk_block_sum(local_d2, s_red, tid);
    if (!(d_ss > 0.0f) || !isfinite(d_ss)) return;
    const float d_core_norm = sqrtf(d_ss);

    uint16_t* h_row = h + (size_t)m * h_ld;
    for (uint32_t c = 0u; c < hc; ++c) {
        const float ss_c = stream_scale[c];
        if (ss_c == 0.0f || !isfinite(ss_c)) continue;
        uint16_t* hs = h_row + (size_t)c * d_core;
        float lh2 = 0.0f;
        for (uint32_t i = tid; i < d_core; i += kThreads) {
            const float hv = rad_npack_bf16_to_f32(hs[i]);
            lh2 += hv * hv;
        }
        const float h_ss = npk_block_sum(lh2, s_red, tid);
        if (!isfinite(h_ss)) continue;
        const float h_norm = sqrtf(h_ss);
        const float d_stream_norm = fabsf(ss_c) * d_core_norm;
        const float denom = d_stream_norm > 1e-6f ? d_stream_norm : 1e-6f;
        float cap_scale = (norm_cap_rho * h_norm) / denom;
        if (cap_scale > 1.0f) cap_scale = 1.0f;
        if (!(cap_scale > 0.0f) || !isfinite(cap_scale)) continue;
        const float eff_s = ss_c * cap_scale;
        for (uint32_t i = tid; i < d_core; i += kThreads) {
            const uint16_t d_bf = rad_npack_f32_to_bf16(s_dc[i] * eff_s);
            const float sum = rad_npack_bf16_to_f32(hs[i]) + rad_npack_bf16_to_f32(d_bf);
            hs[i] = rad_npack_f32_to_bf16(sum);
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_inject_fallback_kernel(
    uint16_t* __restrict__ h, uint32_t h_ld,
    const float* __restrict__ v_bus, uint32_t v_ld,
    const float* __restrict__ rms_hbar,
    const uint32_t* __restrict__ v_active,
    const uint16_t* __restrict__ w_value_in, uint32_t w_ld,
    const float* __restrict__ stream_scale,
    const uint32_t* __restrict__ on_rows,
    const uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_ring, float norm_cap_rho) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_inject_fallback_run(h, h_ld, v_bus, v_ld, rms_hbar, v_active, w_value_in, w_ld,
                                  stream_scale, on_rows, seq_active, max_seqs,
                                  M, d_core, hc, d_ring, norm_cap_rho);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== Kernel 4: hc_npack_cast_gate */

__device__ __forceinline__ void r4d_npack_cast_gate_run(
    const void* __restrict__ h, uint32_t h_is_f32, uint32_t h_ld,
    const float* __restrict__ v_gate, uint32_t v_ld,
    const float* __restrict__ mu_gate, uint32_t mu_ld,
    const uint32_t* __restrict__ gate_params_u32, uint32_t n_gates,
    const uint32_t* __restrict__ on_rows,
    uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const float* __restrict__ hc_read_opt,
    float* __restrict__ scores_out, uint32_t sc_ld,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_gate) {
    __shared__ float s_red[kWaves];
    __shared__ float s_hcw[kRadNpackMaxHc];
    __shared__ uint32_t s_eval_bits;
    __shared__ uint32_t s_pass_bits;
    __shared__ uint32_t s_clear_other;

    const uint32_t tid = threadIdx.x;
    const uint32_t m   = blockIdx.x;
    if (m >= M) return;

    const uint32_t w1       = on_rows[(size_t)m * 2u + 1u];
    const uint32_t phase    = rad_npack_on_phase(w1);
    const uint32_t seq_slot = rad_npack_on_seq_slot(w1);

    if ((phase & kRadNpackPhasePrefillLast) == 0u || seq_slot >= max_seqs) {
        if (scores_out) {
            for (uint32_t g = tid; g < n_gates; g += kThreads) {
                scores_out[(size_t)m * sc_ld + g] = 0.0f;
            }
        }
        return;
    }

    const bool full_stream = (d_gate == hc * d_core);
    if (!full_stream && tid == 0u) {
        if (hc_read_opt) {
            float abs_sum = 0.0f;
            for (uint32_t c = 0u; c < hc; ++c) abs_sum += fabsf(hc_read_opt[c]);
            const float inv = 1.0f / (abs_sum > 1e-6f ? abs_sum : 1e-6f);
            for (uint32_t c = 0u; c < hc; ++c) s_hcw[c] = hc_read_opt[c] * inv;
        } else {
            const float inv = 1.0f / (float)hc;
            for (uint32_t c = 0u; c < hc; ++c) s_hcw[c] = inv;
        }
    }
    if (tid == 0u) {
        s_eval_bits   = 0u;
        s_pass_bits   = 0u;
        s_clear_other = 0u;
    }
    __syncthreads();

    const size_t h_base = (size_t)m * h_ld;
    const auto* h_bf16 = static_cast<const uint16_t*>(h);
    const auto* h_f32  = static_cast<const float*>(h);

    for (uint32_t g = 0u; g < n_gates; ++g) {
        const uint32_t* gpw = gate_params_u32 + (size_t)g * kRadNpackCastParamWords;
        const float    tau_gate = rad_npack_u32_to_f32(gpw[0]);
        const uint32_t ring_bit = gpw[1];
        const uint32_t gflags   = gpw[2];

        const float* vg = v_gate + (size_t)g * v_ld;
        const float* mg = mu_gate + (size_t)g * mu_ld;

        float ldot = 0.0f, lc2 = 0.0f, lv2 = 0.0f;
        if (full_stream) {
            for (uint32_t i = tid; i < d_gate; i += kThreads) {
                const float xv = h_is_f32 ? h_f32[h_base + i]
                                          : rad_npack_bf16_to_f32(h_bf16[h_base + i]);
                const float ci = xv - mg[i];
                const float vi = vg[i];
                ldot += ci * vi;
                lc2  += ci * ci;
                lv2  += vi * vi;
            }
        } else {
            for (uint32_t i = tid; i < d_core; i += kThreads) {
                float xv = 0.0f;
                for (uint32_t c = 0u; c < hc; ++c) {
                    const size_t idx = h_base + (size_t)c * d_core + i;
                    const float hv = h_is_f32 ? h_f32[idx] : rad_npack_bf16_to_f32(h_bf16[idx]);
                    xv += s_hcw[c] * hv;
                }
                const float ci = xv - mg[i];
                const float vi = vg[i];
                ldot += ci * vi;
                lc2  += ci * ci;
                lv2  += vi * vi;
            }
        }
        const float dot = npk_block_sum(ldot, s_red, tid);
        const float c2  = npk_block_sum(lc2, s_red, tid);
        const float v2  = npk_block_sum(lv2, s_red, tid);

        if (tid == 0u) {
            const float cn = sqrtf(c2);
            const float vn = sqrtf(v2);
            const float denom = (cn > 1e-8f ? cn : 1e-8f) * (vn > 1e-8f ? vn : 1e-8f);
            const float cos_val = dot / denom;
            if (scores_out) scores_out[(size_t)m * sc_ld + g] = cos_val;
            if ((gflags & kRadNpackCastFlagClearOther) != 0u) s_clear_other = 1u;
            if (ring_bit < kRadNpackMaxRings) {
                const uint32_t bit = 1u << ring_bit;
                s_eval_bits |= bit;
                if (isfinite(cos_val) && isfinite(tau_gate) && cos_val >= tau_gate) {
                    s_pass_bits |= bit;
                }
            }
        }
        __syncthreads();
    }

    /* Last-write-wins deduplication for duplicate seq_slot in the same batch (matches CPU). */
    if (tid == 0u) {
        bool superseded = false;
        for (uint32_t k = m + 1u; k < M; ++k) {
            const uint32_t kw1 = on_rows[(size_t)k * 2u + 1u];
            if ((rad_npack_on_phase(kw1) & kRadNpackPhasePrefillLast) != 0u &&
                rad_npack_on_seq_slot(kw1) == seq_slot) {
                superseded = true;
                break;
            }
        }
        if (!superseded) {
            if (s_clear_other != 0u) {
                seq_active[seq_slot] = s_pass_bits;
            } else {
                seq_active[seq_slot] = (seq_active[seq_slot] & ~s_eval_bits) | s_pass_bits;
            }
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void r4d_npack_cast_gate_kernel(
    const void* __restrict__ h, uint32_t h_is_f32, uint32_t h_ld,
    const float* __restrict__ v_gate, uint32_t v_ld,
    const float* __restrict__ mu_gate, uint32_t mu_ld,
    const uint32_t* __restrict__ gate_params_u32, uint32_t n_gates,
    const uint32_t* __restrict__ on_rows,
    uint32_t* __restrict__ seq_active, uint32_t max_seqs,
    const float* __restrict__ hc_read_opt,
    float* __restrict__ scores_out, uint32_t sc_ld,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_gate) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_npack_cast_gate_run(h, h_is_f32, h_ld, v_gate, v_ld, mu_gate, mu_ld,
                            gate_params_u32, n_gates, on_rows, seq_active, max_seqs,
                            hc_read_opt, scores_out, sc_ld, M, d_core, hc, d_gate);
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

/* ================================================================== C entry points */

extern "C" int r4d_rad_hc_npack_socket_q(const RadArgs* a, RadStream s) {
    const RadTensor* th   = r4d_opt(a, 0);
    const RadTensor* thcr = r4d_opt(a, 1);
    const RadTensor* tmu  = r4d_opt(a, 2);
    const RadTensor* twq  = r4d_opt(a, 3);
    const RadTensor* ton  = r4d_opt(a, 4);
    const RadTensor* tseq = r4d_opt(a, 5);
    const RadTensor* tq   = r4d_opt(a, 6);
    const RadTensor* trms = r4d_opt(a, 7);
    if (!th || !thcr || !tmu || !twq || !ton || !tseq || !tq || !trms)
        return R4D_NO(RAD_E_INVAL);

    if (th->dtype != RAD_BF16 || twq->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (thcr->dtype != RAD_F32 || tmu->dtype != RAD_F32 ||
        tq->dtype != RAD_F32 || trms->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if ((ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long long d_core   = r4d_geti_or(a, "d_core", 0);
    const long long hc       = r4d_geti_or(a, "hc", 0);
    const long long d_ring   = r4d_geti_or(a, "d_ring", 0);
    const long long max_seqs = r4d_geti_or(a, "max_seqs", 0);
    const long long norm_q   = r4d_geti_or(a, "normalize", 1);

    if (d_core <= 0 || hc <= 0 || hc > (long long)kRadNpackMaxHc ||
        d_ring <= 0 || max_seqs <= 0 || !npk_u32_ok(d_core) ||
        !npk_u32_ok(d_ring) || !npk_u32_ok(max_seqs))
        return R4D_NO(RAD_E_SHAPE);

    long long h_cols = 0;
    if (__builtin_mul_overflow(hc, d_core, &h_cols)) return R4D_NO(RAD_E_SHAPE);

    long long mh = 0, mw = 0, mq = 0;
    const long long h_ld = r4d_rows_pitch(th, h_cols, &mh);
    const long long w_ld = r4d_rows_pitch(twq, d_core, &mw);
    const long long q_ld = r4d_rows_pitch(tq, d_ring, &mq);
    if (h_ld < 0 || w_ld < 0 || q_ld < 0 ||
        (mh > 1 && h_ld < h_cols) || (mw > 1 && w_ld < d_core) || (mq > 1 && q_ld < d_ring))
        return R4D_NO(RAD_E_STRIDE);

    const long long Mband = r4d_geti_or(a, "M", mh);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mh)) return R4D_NO(RAD_E_SHAPE);
    if (Mband == 0 || mh == 0) return RAD_OK;
    if (mh > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long M = mh;

    if (mw < d_ring || mq < M ||
        !npk_u32_ok(h_ld) || !npk_u32_ok(w_ld) || !npk_u32_ok(q_ld))
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(thcr) || !r4d_contig(tmu) || !r4d_contig(ton) ||
        !r4d_contig(tseq) || !r4d_contig(trms))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(thcr) < hc || r4d_numel(tmu) < d_core ||
        r4d_numel(ton) < M * (long long)kRadNpackOnRowWords ||
        r4d_numel(tseq) < max_seqs || r4d_numel(trms) < M)
        return R4D_NO(RAD_E_SHAPE);

    const uint32_t gx = (uint32_t)((d_ring + kQRowsPerWG - 1) / kQRowsPerWG);
    const uint32_t gy = npk_grid_y((uint32_t)M);
    const bool ch = npk_chain(a, (long)M);

    const int rc = r4d_emit(
        s, ch ? r4d_npack_socket_q_gemv_kernel<r4dchain> : r4d_npack_socket_q_gemv_kernel<R4dUnchained>,
        dim3(gx, gy), dim3(kThreads), 0u,
        static_cast<const uint16_t*>(th->data), (uint32_t)h_ld,
        static_cast<const float*>(thcr->data),
        static_cast<const float*>(tmu->data),
        static_cast<const uint16_t*>(twq->data), (uint32_t)w_ld,
        static_cast<const uint32_t*>(ton->data),
        static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
        static_cast<float*>(tq->data), (uint32_t)q_ld,
        static_cast<float*>(trms->data),
        (uint32_t)M, (uint32_t)d_core, (uint32_t)hc, (uint32_t)d_ring);
    if (rc != RAD_OK) return npk_rc(rc);

    if (norm_q != 0) {
        return npk_rc(r4d_emit(
            s, ch ? r4d_npack_l2norm_rows_kernel<r4dchain> : r4d_npack_l2norm_rows_kernel<R4dUnchained>,
            dim3((uint32_t)M), dim3(kThreads), 0u,
            static_cast<float*>(tq->data), (uint32_t)q_ld,
            static_cast<const uint32_t*>(ton->data),
            static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
            (uint32_t)M, (uint32_t)d_ring));
    }
    return RAD_OK;
}

static int64_t npk_bus_split_scratch_bytes(int64_t M, int64_t d_ring, int64_t n_rings,
                                           int64_t* off_lg, int64_t* off_st, int64_t* off_fl) {
    int64_t mr = 0, ev_b = 0, lg_b = 0, st_b = 0, fl_b = 0;
    if (__builtin_mul_overflow(M, n_rings, &mr)) return 0;
    if (__builtin_mul_overflow(mr, d_ring * (int64_t)sizeof(float), &ev_b)) return 0;
    if (__builtin_mul_overflow(mr, (int64_t)kMaxLdsKv * (int64_t)sizeof(float), &lg_b)) return 0;
    if (__builtin_mul_overflow(mr, (int64_t)kMaxBusSplits * 2 * (int64_t)sizeof(float), &st_b)) return 0;
    if (__builtin_mul_overflow(mr, (int64_t)sizeof(uint32_t), &fl_b)) return 0;
    const int64_t o1 = npk_align64(ev_b);
    const int64_t o2 = o1 + npk_align64(lg_b);
    const int64_t o3 = o2 + npk_align64(st_b);
    if (off_lg) *off_lg = o1;
    if (off_st) *off_st = o2;
    if (off_fl) *off_fl = o3;
    return o3 + npk_align64(fl_b);
}

extern "C" int64_t r4d_rad_hc_npack_bus_eval_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long long M       = r4d_geti_or(a, "M", 0);
    const long long d_ring  = r4d_geti_or(a, "d_ring", 0);
    const long long n_rings = r4d_geti_or(a, "n_rings", 0);
    if (M <= 0 || d_ring <= 0 || n_rings <= 0 || n_rings > (long long)kRadNpackMaxRings) return 0;

    const long long split_m = (M < (long long)kBusSplitMaxM) ? M : (long long)kBusSplitMaxM;
    int64_t need = npk_bus_split_scratch_bytes((int64_t)split_m, (int64_t)d_ring, (int64_t)n_rings,
                                               nullptr, nullptr, nullptr);
    if (n_rings > 1) {
        int64_t v_elems = 0, v_bytes = 0, a_elems = 0, a_bytes = 0;
        if (!__builtin_mul_overflow((int64_t)M, (int64_t)n_rings, &a_elems) &&
            !__builtin_mul_overflow(a_elems, (int64_t)d_ring, &v_elems) &&
            !__builtin_mul_overflow(v_elems, (int64_t)sizeof(float), &v_bytes) &&
            !__builtin_mul_overflow(a_elems, (int64_t)sizeof(uint32_t), &a_bytes)) {
            const int64_t par_b = npk_align64(v_bytes) + npk_align64(a_bytes);
            if (par_b > need) need = par_b;
        }
    }
    return need;
}

extern "C" int r4d_rad_hc_npack_bus_eval(const RadArgs* a, RadStream s) {
    const RadTensor* tq     = r4d_opt(a, 0);
    const RadTensor* tpk    = r4d_opt(a, 1); /* optional */
    const RadTensor* tring  = r4d_opt(a, 2);
    const RadTensor* ton    = r4d_opt(a, 3);
    const RadTensor* tseq   = r4d_opt(a, 4);
    const RadTensor* tscale = r4d_opt(a, 5); /* optional */
    const RadTensor* tv     = r4d_opt(a, 6);
    const RadTensor* tvact  = r4d_opt(a, 7);
    if (!tq || !tring || !ton || !tseq || !tv || !tvact) return R4D_NO(RAD_E_INVAL);

    if (tq->dtype != RAD_F32 || tv->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if ((tring->dtype != RAD_U32 && tring->dtype != RAD_I32) ||
        (ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32) ||
        (tvact->dtype != RAD_U32 && tvact->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (tpk && tpk->dtype != RAD_I64) return R4D_NO(RAD_E_DTYPE);
    if (tscale && tscale->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);

    const long long d_ring     = r4d_geti_or(a, "d_ring", 0);
    const long long n_rings    = r4d_geti_or(a, "n_rings", 0);
    const long long max_probes = r4d_geti_or(a, "max_probes", 0);
    const long long max_seqs   = r4d_geti_or(a, "max_seqs", 0);
    const float     bus_cap    = (float)r4d_getf(a, "bus_norm_cap", 0.0);

    if (d_ring <= 0 || d_ring > (long long)kMaxLdsRing ||
        n_rings <= 0 || n_rings > (long long)kRadNpackMaxRings ||
        max_probes < 0 || max_probes > (long long)kRadNpackMaxProbes ||
        max_seqs <= 0 || !npk_u32_ok(max_seqs))
        return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(bus_cap) || bus_cap < 0.0f) return R4D_NO(RAD_E_INVAL);

    long long mq = 0, mv = 0;
    const long long q_ld = r4d_rows_pitch(tq, d_ring, &mq);
    const long long v_ld = r4d_rows_pitch(tv, d_ring, &mv);
    if (q_ld < 0 || v_ld < 0 || (mq > 1 && q_ld < d_ring) || (mv > 1 && v_ld < d_ring))
        return R4D_NO(RAD_E_STRIDE);

    const long long Mband = r4d_geti_or(a, "M", mq);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mq)) return R4D_NO(RAD_E_SHAPE);
    if (Mband == 0 || mq == 0) return RAD_OK;
    if (mq > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long M = mq;

    if (mv < M || !npk_u32_ok(q_ld) || !npk_u32_ok(v_ld))
        return R4D_NO(RAD_E_SHAPE);

    if (!r4d_contig(tring) || !r4d_contig(ton) || !r4d_contig(tseq) || !r4d_contig(tvact))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(tring) < n_rings * (long long)kRadNpackRingDescWords ||
        r4d_numel(ton) < M * (long long)kRadNpackOnRowWords ||
        r4d_numel(tseq) < max_seqs || r4d_numel(tvact) < M)
        return R4D_NO(RAD_E_SHAPE);

    long long p_ld = 0;
    const uint64_t* probe_ptr = nullptr;
    if (tpk && max_probes > 0) {
        long long mp = 0;
        p_ld = r4d_rows_pitch(tpk, max_probes, &mp);
        if (p_ld < 0 || (mp > 1 && p_ld < max_probes)) return R4D_NO(RAD_E_STRIDE);
        if (mp < M || !npk_u32_ok(p_ld)) return R4D_NO(RAD_E_SHAPE);
        probe_ptr = reinterpret_cast<const uint64_t*>(tpk->data);
    }

    const uint16_t* scale_ptr = nullptr;
    if (tscale) {
        if (!r4d_contig(tscale)) return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(tscale) < max_seqs * (long long)kRadNpackMaxRings) return R4D_NO(RAD_E_SHAPE);
        scale_ptr = static_cast<const uint16_t*>(tscale->data);
    }

    const bool ch = npk_chain(a, (long)M);

    /* Fast multi-WG decode/verify path (M <= 16, bus_norm_cap == 0): 16..32 WGs in K2a + 8 WGs in K2b! */
    if (M <= (long long)kBusSplitMaxM && bus_cap == 0.0f && a->scratch != nullptr) {
        int64_t off_lg = 0, off_st = 0, off_fl = 0;
        const int64_t split_scr = npk_bus_split_scratch_bytes(
            (int64_t)M, (int64_t)d_ring, (int64_t)n_rings, &off_lg, &off_st, &off_fl);
        if (split_scr > 0 && (int64_t)a->scratch_bytes >= split_scr) {
            auto* base = static_cast<uint8_t*>(a->scratch);
            auto* eng_v      = reinterpret_cast<float*>(base);
            auto* kv_logits  = reinterpret_cast<float*>(base + off_lg);
            auto* eng_stats  = reinterpret_cast<float*>(base + off_st);
            auto* ring_flags = reinterpret_cast<uint32_t*>(base + off_fl);
            const uint32_t splits   = npk_bus_splits_for((uint32_t)n_rings);
            const uint32_t v_splits = (d_ring >= 128 && (d_ring % (long long)kBusVSplits) == 0)
                                          ? kBusVSplits : 1u;

            const int rc = r4d_emit(
                s, ch ? r4d_npack_bus_split_s1_kernel<r4dchain> : r4d_npack_bus_split_s1_kernel<R4dUnchained>,
                dim3(splits, (uint32_t)n_rings, (uint32_t)M), dim3(kThreads), 0u,
                static_cast<const float*>(tq->data), (uint32_t)q_ld,
                probe_ptr, (uint32_t)p_ld, (uint32_t)max_probes,
                static_cast<const uint32_t*>(tring->data), (uint32_t)n_rings,
                static_cast<const uint32_t*>(ton->data),
                static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
                scale_ptr, eng_v, kv_logits, eng_stats, ring_flags,
                static_cast<uint32_t*>(tvact->data),
                (uint32_t)M, (uint32_t)d_ring, splits);
            if (rc != RAD_OK) return npk_rc(rc);

            return npk_rc(r4d_emit(
                s, ch ? r4d_npack_bus_split_s2_kernel<r4dchain> : r4d_npack_bus_split_s2_kernel<R4dUnchained>,
                dim3(v_splits, (uint32_t)M), dim3(kThreads), 0u,
                static_cast<const float*>(tq->data), (uint32_t)q_ld,
                static_cast<const uint32_t*>(tring->data), (uint32_t)n_rings,
                static_cast<const uint32_t*>(ton->data),
                static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
                scale_ptr, eng_v, kv_logits, eng_stats, ring_flags,
                static_cast<float*>(tv->data), (uint32_t)v_ld,
                static_cast<uint32_t*>(tvact->data),
                (uint32_t)M, (uint32_t)d_ring, splits, v_splits));
        }
    }

    int64_t par_scr = 0;
    if (n_rings > 1) {
        int64_t a_elems = 0, v_elems = 0, v_b = 0, a_b = 0;
        if (!__builtin_mul_overflow((int64_t)M, (int64_t)n_rings, &a_elems) &&
            !__builtin_mul_overflow(a_elems, (int64_t)d_ring, &v_elems) &&
            !__builtin_mul_overflow(v_elems, (int64_t)sizeof(float), &v_b) &&
            !__builtin_mul_overflow(a_elems, (int64_t)sizeof(uint32_t), &a_b)) {
            par_scr = npk_align64(v_b) + npk_align64(a_b);
        }
    }

    if (n_rings > 1 && par_scr > 0 && a->scratch != nullptr &&
        (int64_t)a->scratch_bytes >= par_scr) {
        const int64_t v_bytes = npk_align64((int64_t)M * (int64_t)n_rings * (int64_t)d_ring * (int64_t)sizeof(float));
        auto* scratch_v   = static_cast<float*>(a->scratch);
        auto* scratch_act = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(a->scratch) + v_bytes);
        const uint32_t gy = npk_grid_y((uint32_t)M);

        const int rc = r4d_emit(
            s, ch ? r4d_npack_bus_eval_ring_kernel<r4dchain> : r4d_npack_bus_eval_ring_kernel<R4dUnchained>,
            dim3((uint32_t)n_rings, gy), dim3(kBusThreads), 0u,
            static_cast<const float*>(tq->data), (uint32_t)q_ld,
            probe_ptr, (uint32_t)p_ld, (uint32_t)max_probes,
            static_cast<const uint32_t*>(tring->data), (uint32_t)n_rings,
            static_cast<const uint32_t*>(ton->data),
            static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
            scale_ptr, scratch_v, scratch_act,
            (uint32_t)M, (uint32_t)d_ring);
        if (rc != RAD_OK) return npk_rc(rc);

        return npk_rc(r4d_emit(
            s, ch ? r4d_npack_bus_reduce_kernel<r4dchain> : r4d_npack_bus_reduce_kernel<R4dUnchained>,
            dim3((uint32_t)M), dim3(kThreads), 0u,
            scratch_v, scratch_act,
            static_cast<float*>(tv->data), (uint32_t)v_ld,
            static_cast<uint32_t*>(tvact->data),
            (uint32_t)M, (uint32_t)n_rings, (uint32_t)d_ring, bus_cap));
    }

    return npk_rc(r4d_emit(
        s, ch ? r4d_npack_bus_eval_single_kernel<r4dchain> : r4d_npack_bus_eval_single_kernel<R4dUnchained>,
        dim3((uint32_t)M), dim3(kBusThreads), 0u,
        static_cast<const float*>(tq->data), (uint32_t)q_ld,
        probe_ptr, (uint32_t)p_ld, (uint32_t)max_probes,
        static_cast<const uint32_t*>(tring->data), (uint32_t)n_rings,
        static_cast<const uint32_t*>(ton->data),
        static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
        scale_ptr,
        static_cast<float*>(tv->data), (uint32_t)v_ld,
        static_cast<uint32_t*>(tvact->data),
        (uint32_t)M, (uint32_t)d_ring, bus_cap));
}

extern "C" int64_t r4d_rad_hc_npack_socket_inject_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long long M      = r4d_geti_or(a, "M", 0);
    const long long d_core = r4d_geti_or(a, "d_core", 0);
    if (M <= 0 || d_core <= 0) return 0;
    int64_t elems = 0, bytes = 0;
    if (__builtin_mul_overflow((int64_t)M, (int64_t)d_core, &elems)) return 0;
    if (__builtin_mul_overflow(elems, (int64_t)sizeof(float), &bytes)) return 0;
    return npk_align64(bytes);
}

extern "C" int r4d_rad_hc_npack_socket_inject(const RadArgs* a, RadStream s) {
    const RadTensor* th    = r4d_opt(a, 0);
    const RadTensor* tv    = r4d_opt(a, 1);
    const RadTensor* trms  = r4d_opt(a, 2);
    const RadTensor* tvact = r4d_opt(a, 3);
    const RadTensor* twv   = r4d_opt(a, 4);
    const RadTensor* tss   = r4d_opt(a, 5);
    const RadTensor* ton   = r4d_opt(a, 6);
    const RadTensor* tseq  = r4d_opt(a, 7);
    if (!th || !tv || !trms || !tvact || !twv || !tss || !ton || !tseq)
        return R4D_NO(RAD_E_INVAL);

    if (th->dtype != RAD_BF16 || twv->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (tv->dtype != RAD_F32 || trms->dtype != RAD_F32 || tss->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if ((tvact->dtype != RAD_U32 && tvact->dtype != RAD_I32) ||
        (ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long long d_core   = r4d_geti_or(a, "d_core", 0);
    const long long hc       = r4d_geti_or(a, "hc", 0);
    const long long d_ring   = r4d_geti_or(a, "d_ring", 0);
    const long long max_seqs = r4d_geti_or(a, "max_seqs", 0);
    const float     rho      = (float)r4d_getf(a, "norm_cap_rho", 0.35);

    if (d_core <= 0 || hc <= 0 || hc > (long long)kRadNpackMaxHc ||
        d_ring <= 0 || d_ring > (long long)kMaxLdsRing || max_seqs <= 0 ||
        !npk_u32_ok(d_core) || !npk_u32_ok(max_seqs))
        return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(rho) || rho <= 0.0f) return R4D_NO(RAD_E_INVAL);

    long long h_cols = 0;
    if (__builtin_mul_overflow(hc, d_core, &h_cols)) return R4D_NO(RAD_E_SHAPE);

    long long mh = 0, mv = 0, mw = 0;
    const long long h_ld = r4d_rows_pitch(th, h_cols, &mh);
    const long long v_ld = r4d_rows_pitch(tv, d_ring, &mv);
    const long long w_ld = r4d_rows_pitch(twv, d_ring, &mw);
    if (h_ld < 0 || v_ld < 0 || w_ld < 0 ||
        (mh > 1 && h_ld < h_cols) || (mv > 1 && v_ld < d_ring) || (mw > 1 && w_ld < d_ring))
        return R4D_NO(RAD_E_STRIDE);

    const long long Mband = r4d_geti_or(a, "M", mh);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mh)) return R4D_NO(RAD_E_SHAPE);
    if (Mband == 0 || mh == 0) return RAD_OK;
    if (mh > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long M = mh;

    if (mv < M || mw < d_core ||
        !npk_u32_ok(h_ld) || !npk_u32_ok(v_ld) || !npk_u32_ok(w_ld))
        return R4D_NO(RAD_E_SHAPE);

    if (!r4d_contig(trms) || !r4d_contig(tvact) || !r4d_contig(tss) ||
        !r4d_contig(ton) || !r4d_contig(tseq))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(trms) < M || r4d_numel(tvact) < M || r4d_numel(tss) < hc ||
        r4d_numel(ton) < M * (long long)kRadNpackOnRowWords || r4d_numel(tseq) < max_seqs)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = npk_chain(a, (long)M);
    int64_t need_scr = 0;
    {
        int64_t elems = 0, bytes = 0;
        if (!__builtin_mul_overflow((int64_t)M, (int64_t)d_core, &elems) &&
            !__builtin_mul_overflow(elems, (int64_t)sizeof(float), &bytes)) {
            need_scr = npk_align64(bytes);
        }
    }
    const uint32_t gy = npk_grid_y((uint32_t)M);

    if (need_scr > 0 && a->scratch != nullptr && (int64_t)a->scratch_bytes >= need_scr) {
        auto* delta_core = static_cast<float*>(a->scratch);
        const uint32_t gx = (uint32_t)((d_core + kVRowsPerWG - 1) / kVRowsPerWG);

        const int rc = r4d_emit(
            s, ch ? r4d_npack_vproj_gemv_kernel<r4dchain> : r4d_npack_vproj_gemv_kernel<R4dUnchained>,
            dim3(gx, gy), dim3(kThreads), 0u,
            static_cast<const float*>(tv->data), (uint32_t)v_ld,
            static_cast<const float*>(trms->data),
            static_cast<const uint32_t*>(tvact->data),
            static_cast<const uint16_t*>(twv->data), (uint32_t)w_ld,
            static_cast<const uint32_t*>(ton->data),
            static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
            delta_core, (uint32_t)M, (uint32_t)d_core, (uint32_t)d_ring);
        if (rc != RAD_OK) return npk_rc(rc);

        return npk_rc(r4d_emit(
            s, ch ? r4d_npack_inject_cap_add_kernel<r4dchain> : r4d_npack_inject_cap_add_kernel<R4dUnchained>,
            dim3((uint32_t)hc, gy), dim3(kThreads), 0u,
            static_cast<uint16_t*>(th->data), (uint32_t)h_ld,
            delta_core,
            static_cast<const float*>(trms->data),
            static_cast<const uint32_t*>(tvact->data),
            static_cast<const float*>(tss->data),
            static_cast<const uint32_t*>(ton->data),
            static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
            (uint32_t)M, (uint32_t)d_core, (uint32_t)hc, rho));
    }

    if (d_core > (long long)kMaxLdsCore) return R4D_NO(RAD_E_INVAL);
    return npk_rc(r4d_emit(
        s, ch ? r4d_npack_inject_fallback_kernel<r4dchain> : r4d_npack_inject_fallback_kernel<R4dUnchained>,
        dim3((uint32_t)M), dim3(kThreads), 0u,
        static_cast<uint16_t*>(th->data), (uint32_t)h_ld,
        static_cast<const float*>(tv->data), (uint32_t)v_ld,
        static_cast<const float*>(trms->data),
        static_cast<const uint32_t*>(tvact->data),
        static_cast<const uint16_t*>(twv->data), (uint32_t)w_ld,
        static_cast<const float*>(tss->data),
        static_cast<const uint32_t*>(ton->data),
        static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
        (uint32_t)M, (uint32_t)d_core, (uint32_t)hc, (uint32_t)d_ring, rho));
}

extern "C" int r4d_rad_hc_npack_cast_gate(const RadArgs* a, RadStream s) {
    const RadTensor* th     = r4d_opt(a, 0);
    const RadTensor* tv     = r4d_opt(a, 1);
    const RadTensor* tmu    = r4d_opt(a, 2);
    const RadTensor* tprm   = r4d_opt(a, 3);
    const RadTensor* ton    = r4d_opt(a, 4);
    const RadTensor* tseq   = r4d_opt(a, 5);
    const RadTensor* thcr   = r4d_opt(a, 6); /* optional */
    const RadTensor* tscore = r4d_opt(a, 7); /* optional */
    if (!th || !tv || !tmu || !tprm || !ton || !tseq) return R4D_NO(RAD_E_INVAL);

    uint32_t h_is_f32 = 0u;
    if (th->dtype == RAD_BF16) h_is_f32 = 0u;
    else if (th->dtype == RAD_F32) h_is_f32 = 1u;
    else return R4D_NO(RAD_E_DTYPE);

    if (tv->dtype != RAD_F32 || tmu->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if ((tprm->dtype != RAD_U32 && tprm->dtype != RAD_I32) ||
        (ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (thcr && thcr->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (tscore && tscore->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const long long d_core   = r4d_geti_or(a, "d_core", 0);
    const long long hc       = r4d_geti_or(a, "hc", 0);
    const long long d_gate   = r4d_geti_or(a, "d_gate", 0);
    const long long n_gates  = r4d_geti_or(a, "n_gates", 0);
    const long long max_seqs = r4d_geti_or(a, "max_seqs", 0);

    if (d_core <= 0 || hc <= 0 || hc > (long long)kRadNpackMaxHc ||
        d_gate <= 0 || n_gates <= 0 || n_gates > (long long)kRadNpackMaxCastGates ||
        max_seqs <= 0 || !npk_u32_ok(d_core) ||
        !npk_u32_ok(d_gate) || !npk_u32_ok(max_seqs))
        return R4D_NO(RAD_E_SHAPE);

    long long h_cols = 0;
    if (__builtin_mul_overflow(hc, d_core, &h_cols)) return R4D_NO(RAD_E_SHAPE);
    if (d_gate != h_cols && d_gate != d_core) return R4D_NO(RAD_E_SHAPE);

    long long mh = 0, mv = 0, mmu = 0;
    const long long h_ld  = r4d_rows_pitch(th, h_cols, &mh);
    const long long v_ld  = r4d_rows_pitch(tv, d_gate, &mv);
    const long long mu_ld = r4d_rows_pitch(tmu, d_gate, &mmu);
    if (h_ld < 0 || v_ld < 0 || mu_ld < 0 ||
        (mh > 1 && h_ld < h_cols) || (mv > 1 && v_ld < d_gate) || (mmu > 1 && mu_ld < d_gate))
        return R4D_NO(RAD_E_STRIDE);

    const long long Mband = r4d_geti_or(a, "M", mh);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mh)) return R4D_NO(RAD_E_SHAPE);
    if (Mband == 0 || mh == 0) return RAD_OK;
    if (mh > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long M = mh;

    if (mv < n_gates || mmu < n_gates ||
        !npk_u32_ok(h_ld) || !npk_u32_ok(v_ld) || !npk_u32_ok(mu_ld))
        return R4D_NO(RAD_E_SHAPE);

    if (!r4d_contig(tprm) || !r4d_contig(ton) || !r4d_contig(tseq))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(tprm) < n_gates * (long long)kRadNpackCastParamWords ||
        r4d_numel(ton) < M * (long long)kRadNpackOnRowWords ||
        r4d_numel(tseq) < max_seqs)
        return R4D_NO(RAD_E_SHAPE);

    const float* hc_ptr = nullptr;
    if (thcr) {
        if (!r4d_contig(thcr)) return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(thcr) < hc) return R4D_NO(RAD_E_SHAPE);
        hc_ptr = static_cast<const float*>(thcr->data);
    }

    float* sc_ptr = nullptr;
    long long sc_ld = 0;
    if (tscore) {
        long long msc = 0;
        sc_ld = r4d_rows_pitch(tscore, n_gates, &msc);
        if (sc_ld < 0 || (msc > 1 && sc_ld < n_gates)) return R4D_NO(RAD_E_STRIDE);
        if (msc < M || !npk_u32_ok(sc_ld)) return R4D_NO(RAD_E_SHAPE);
        sc_ptr = static_cast<float*>(tscore->data);
    }

    const bool ch = npk_chain(a, (long)M);
    return npk_rc(r4d_emit(
        s, ch ? r4d_npack_cast_gate_kernel<r4dchain> : r4d_npack_cast_gate_kernel<R4dUnchained>,
        dim3((uint32_t)M), dim3(kThreads), 0u,
        th->data, h_is_f32, (uint32_t)h_ld,
        static_cast<const float*>(tv->data), (uint32_t)v_ld,
        static_cast<const float*>(tmu->data), (uint32_t)mu_ld,
        static_cast<const uint32_t*>(tprm->data), (uint32_t)n_gates,
        static_cast<const uint32_t*>(ton->data),
        static_cast<uint32_t*>(tseq->data), (uint32_t)max_seqs,
        hc_ptr, sc_ptr, (uint32_t)sc_ld,
        (uint32_t)M, (uint32_t)d_core, (uint32_t)hc, (uint32_t)d_gate));
}
