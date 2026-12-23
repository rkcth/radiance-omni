/* bw_fp8_quant.cu -- Fused FP8/I8/block-scaled activation quantizers & gated GEMM epilogues
 * for Blackwell sm_120.
 *
 * Implements:
 *   - bw_quant_act_fp8      (quant_act_fp8: sub-warp g=32 + warp g<=256 + block fallback E4M3/ue8m0)
 *   - bw_rmsnorm_quant_fp8  (rmsnorm_quant_fp8: fused [residual add +] RMSNorm + bf16-round +
 *                            sub-warp g=32 / warp g<=256 FP8/I8 quant; safe on res/x == out_bf16)
 *   - bw_gated_quant_fp8    (gated_quant_fp8: packed gate_up silu/sigmoid + sub-warp/warp FP8/I8 quant)
 *   - bw_gate_quant_fp8     (gate_quant_fp8: separate gate & x silu/sigmoid/none + FP8/I8 quant)
 *   - bw_gelu_mul_quant_i8  (gelu_mul_quant_i8: GeGLU + per-row i8_step_pos INT8 quant)
 *   - bw_gelu_mul_quant_i8g (gelu_mul_quant_i8g: GeGLU + per-128 row-major INT8 quant)
 *   - bw_gemm_nt_q_gated    (gemm_nt_q_gated: fused FP8/MXFP4 gate_up GEMM + silu/sigmoid + quant,
 *                            eliminating [M, 2n] BF16 global-memory round-trips)
 *   - bw_embed_lookup_q / bw_embed_lookup_planes
 */
#include "bw_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace {

constexpr int kQuantThreads = 256;
constexpr int kWarpMaxGrp   = 256;  /* 8 floats/lane -> 0 SMEM, 0 barriers, single load pass */

/* Explicitly zero-padded scale descriptor for fused gated GEMM (48 B, CUDA Graph tape_diff). */
struct BwGatedScales {
    const void* p;
    int64_t     rs;
    int64_t     cs;
    int64_t     group;
    int64_t     rblk;
    uint32_t    dt;
    uint32_t    e8m0;

    __device__ __forceinline__ float grp(int64_t row, int64_t g) const {
        if (!p) return 1.0f;
        const int64_t idx = (rblk > 1 ? (row / rblk) : row) * rs + g * cs;
        if (e8m0) return bw::e8m0_to_f32(static_cast<const uint8_t*>(p)[idx]);
        return bw::ld_dt(dt, p, idx);
    }

    __device__ __forceinline__ float at(int64_t row, int64_t k) const {
        return grp(row, group > 0 ? (k / group) : 0);
    }
};
static_assert(sizeof(BwGatedScales) == 48,
              "BwGatedScales must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwGatedScales>::value,
              "BwGatedScales must be trivially copyable");

/* Explicitly zero-padded config struct for fused gemm_nt_q_gated (48 B, CUDA Graph tape_diff). */
struct BwGemmGatedCfg {
    int64_t  M;
    int64_t  n;      /* half-width = N / 2 */
    int64_t  K;
    int64_t  g;      /* output quantization group */
    int64_t  ngrp;
    float    limit;
    uint32_t act;    /* 0 = silu, 1 = sigmoid */
};
static_assert(sizeof(BwGemmGatedCfg) == 48,
              "BwGemmGatedCfg must have zero implicit padding for CUDA Graph tape_diff");
static_assert(std::is_trivially_copyable<BwGemmGatedCfg>::value,
              "BwGemmGatedCfg must be trivially copyable");

__device__ __forceinline__ float bw_sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bw_warp_max_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

/* 8-lane sub-warp max reduction (4 independent g=32 groups per 32-lane warp).
 * Uses the exact 8-lane active mask so partially-exited sibling sub-warps never cause ITS UB. */
__device__ __forceinline__ float bw_subwarp8_max_f32(float v) {
    const uint32_t mask = 0xFFu << (threadIdx.x & 24);
    for (int off = 4; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(mask, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint8_t bw_q8_code_byte(uint32_t qdt, float c) {
    if (qdt == RAD_I8) {
        float cl = isnan(c) ? 0.0f : c;
        if (cl > 127.0f)  cl = 127.0f;
        if (cl < -127.0f) cl = -127.0f;
        return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rintf(cl))));
    }
    float cl = c;
    if (cl > 448.0f)  cl = 448.0f;
    if (cl < -448.0f) cl = -448.0f;
    return bw::f32_to_fp8e4m3(cl);
}

__device__ __forceinline__ uint32_t bw_pack_q8x4(uint32_t qdt, float c0, float c1, float c2, float c3) {
    return static_cast<uint32_t>(bw_q8_code_byte(qdt, c0))
         | (static_cast<uint32_t>(bw_q8_code_byte(qdt, c1)) << 8)
         | (static_cast<uint32_t>(bw_q8_code_byte(qdt, c2)) << 16)
         | (static_cast<uint32_t>(bw_q8_code_byte(qdt, c3)) << 24);
}

__device__ __forceinline__ void bw_store_q8_code(uint32_t qdt, void* q, int64_t off, float c) {
    if (qdt == RAD_I8) {
        static_cast<int8_t*>(q)[off] = static_cast<int8_t>(bw_q8_code_byte(RAD_I8, c));
    } else {
        bw::st_dt(qdt, q, off, c);
    }
}

__device__ __forceinline__ void bw_q_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

static inline int64_t bw_gated_grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return ((ext + b - 1) / b == blocks) ? b : lo;
}

static inline BwGatedScales make_gated_scales(const RadTensor* s, int64_t rows, int64_t K, bool u8_is_e8m0) {
    BwGatedScales q {};
    q.rblk = 1;
    if (!s || !s->data || rows <= 0 || rad_tensor_numel(s) <= 0) {
        q.p     = nullptr;
        q.group = K;
        q.dt    = RAD_F32;
        q.e8m0  = 0u;
        return q;
    }
    q.p  = s->data;
    q.dt = s->dtype;
    int64_t groups = 0;
    if (s->rank >= 2) {
        const int64_t srows = s->shape[s->rank - 2];
        q.rblk = (srows >= rows) ? 1 : bw_gated_grid_block(rows, srows);
        groups = s->shape[s->rank - 1];
        q.rs   = s->stride[s->rank - 2];
        q.cs   = s->stride[s->rank - 1];
    } else {
        const int64_t nel = rad_tensor_numel(s);
        if (nel >= rows) {
            groups = nel / rows;
            q.rs   = groups;
        } else {
            groups = 1;
            q.rblk = bw_gated_grid_block(rows, nel);
            q.rs   = 1;
        }
        q.cs = 1;
    }
    q.group = bw_gated_grid_block(K, groups);
    q.e8m0  = ((s->dtype == RAD_E8M0) || (u8_is_e8m0 && s->dtype == RAD_U8)) ? 1u : 0u;
    return q;
}

static inline int64_t bw_gated_mat_row_stride(const RadTensor* t, int64_t cols) {
    if (!t || t->rank < 2) return cols;
    int64_t span = 1;
    for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span == cols) return (i > 0) ? t->stride[i - 1] : cols;
        if (span > cols) break;
    }
    return t->stride[t->rank - 2];
}

/* ================================================================== 1. quant_act_fp8 */

/* Sub-warp fast path for g == 32 (4 groups per 32-lane warp, 4 consecutive elements per lane,
 * packed 4-byte E4M3 stores -> 4x warp occupancy for MXFP4/MXFP8 activation quantization). */
__global__ void bw_quant_act_fp8_g32_kernel(const void* x, bw::TensorView xv,
                                            void* q, bw::TensorView qv,
                                            void* sc_out, bw::TensorView sv,
                                            int64_t rows, int64_t n, int64_t ngrp,
                                            int ue8m0) {
    const int64_t tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t sub   = tid_g >> 3;  /* 8 lanes per group */
    const int     sl    = static_cast<int>(tid_g & 7);
    if (sub >= rows * ngrp) return;

    const int64_t r  = sub / ngrp;
    const int64_t gi = sub % ngrp;
    const int64_t k0 = gi * 32;
    const int64_t c0 = k0 + static_cast<int64_t>(sl) * 4;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb = bw::rowoff(qv, r, n), qs = bw::laststride(qv);

    float reg[4];
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (c0 + j < n) {
            const float v = bw::ld_dt(xv.dtype, x, xb + (c0 + j) * xs);
            reg[j] = v;
            const float av = fabsf(v);
            if (av > am) am = av;
        } else {
            reg[j] = 0.0f;
        }
    }
    const float mx = bw_subwarp8_max_f32(am);
    constexpr float kTop = 448.0f;
    const float sc = (mx > 0.0f)
        ? (ue8m0 ? bw::ue8m0_ceil(mx * (1.0f / kTop)) : (mx * (1.0f / kTop)))
        : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    const bool full4 = (c0 + 4 <= n) && (qs == 1) &&
                       (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb + c0)) & 3u) == 0u);
    if (full4) {
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
            bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c0 + j < n) {
                float c = reg[j] * inv;
                if (c > kTop)  c = kTop;
                if (c < -kTop) c = -kTop;
                bw::st_dt(qv.dtype, q, qb + (c0 + j) * qs, c);
            }
        }
    }
    if (sl == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* Fast path: 1 warp per (row, group) for g <= 256 (single DRAM read, register-cached, 0 barriers). */
__global__ void bw_quant_act_fp8_warp_kernel(const void* x, bw::TensorView xv,
                                             void* q, bw::TensorView qv,
                                             void* sc_out, bw::TensorView sv,
                                             int64_t rows, int64_t n, int64_t g, int64_t ngrp,
                                             int ue8m0) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r   = wid / ngrp;
    const int64_t gi  = wid % ngrp;
    const int64_t k0  = gi * g;
    const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
    const int64_t len = k1 - k0;
    const int64_t xb  = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);

    /* Vectorized 4-consecutive-cols/lane layout for g == 128 -> coalesced packed 4-byte E4M3 store. */
    if (g == 128 && len == 128 && qs == 1 &&
        (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb + k0)) & 3u) == 0u)) {
        const int64_t c0 = k0 + static_cast<int64_t>(lane) * 4;
        float reg[4];
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = bw::ld_dt(xv.dtype, x, xb + (c0 + j) * xs);
            reg[j] = v;
            const float av = fabsf(v);
            if (av > am) am = av;
        }
        const float mx = bw_warp_max_f32(am);
        constexpr float kTop = 448.0f;
        const float sc = (mx > 0.0f)
            ? (ue8m0 ? bw::ue8m0_ceil(mx * (1.0f / kTop)) : (mx * (1.0f / kTop)))
            : 1.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
            bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
        if (lane == 0) {
            bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
        }
        return;
    }

    float reg[8];
    float am = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < len) {
            const float v = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs);
            reg[it] = v;
            const float av = fabsf(v);
            if (av > am) am = av;
        } else {
            reg[it] = 0.0f;
        }
    }
    const float mx = bw_warp_max_f32(am);
    constexpr float kTop = 448.0f;
    const float sc = (mx > 0.0f)
        ? (ue8m0 ? bw::ue8m0_ceil(mx * (1.0f / kTop)) : (mx * (1.0f / kTop)))
        : 1.0f;
    /* Keep inv = 1/sc (including inf on subnormals) to match ref_common.h:633 saturation. */
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < len) {
            float c = reg[it] * inv;
            if (c > kTop)  c = kTop;
            if (c < -kTop) c = -kTop;
            bw::st_dt(qv.dtype, q, qb + (k0 + i) * qs, c);
        }
    }
    if (lane == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* Generic fallback for g > 256 (1 block per (row, group)). */
__global__ void bw_quant_act_fp8_block_kernel(const void* x, bw::TensorView xv,
                                              void* q, bw::TensorView qv,
                                              void* sc_out, bw::TensorView sv,
                                              int64_t rows, int64_t n, int64_t g, int64_t ngrp,
                                              int ue8m0) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t r   = blk / ngrp;
    const int64_t gi  = blk % ngrp;
    if (r >= rows) return;

    const int64_t k0  = gi * g;
    const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
    const int64_t len = k1 - k0;
    const int64_t xb  = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);

    float am = 0.0f;
    for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
        const float v = fabsf(bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs));
        if (v > am) am = v;
    }
    const float mx = bw::block_max_f32<kQuantThreads>(am);
    constexpr float kTop = 448.0f;
    const float sc = (mx > 0.0f)
        ? (ue8m0 ? bw::ue8m0_ceil(mx * (1.0f / kTop)) : (mx * (1.0f / kTop)))
        : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
        float c = bw::ld_dt(xv.dtype, x, xb + (k0 + i) * xs) * inv;
        if (c > kTop)  c = kTop;
        if (c < -kTop) c = -kTop;
        bw::st_dt(qv.dtype, q, qb + (k0 + i) * qs, c);
    }
    if (threadIdx.x == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 2. rmsnorm_quant_fp8 */

/* 1 block (8 warps) per row:
 *   Pass 1: optional residual add + full-row variance -> rinv.
 *   Pass 2:
 *     - g == 32: 32 sub-warps (8 lanes/group) process 32 groups in parallel in registers with
 *       packed 4-byte E4M3/I8 stores (0 barriers, safe when res/x == out_bf16).
 *     - g <= 256: 8 warps process 8 groups in parallel in registers (packed 4-byte stores at g==128).
 *     - g > 256: defers out_bf16 store until Pass 2b so res/x is never clobbered mid-pass. */
__global__ void bw_rmsnorm_quant_fp8_kernel(const void* x, bw::TensorView xv,
                                            void* res, bw::TensorView rv,
                                            const void* w, bw::TensorView wv,
                                            void* q, bw::TensorView qv,
                                            void* sc_out, bw::TensorView sv,
                                            void* ob, bw::TensorView obv,
                                            int64_t rows, int64_t n, int64_t g, int64_t ngrp,
                                            float eps, float wadd) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t xb  = bw::rowoff(xv, r, n),  xs  = bw::laststride(xv);
    const int64_t rb  = res ? bw::rowoff(rv, r, n) : 0;
    const int64_t rs_ = res ? bw::laststride(rv)   : 1;
    const int64_t ws  = bw::laststride(wv);
    const int64_t qb  = bw::rowoff(qv, r, n),  qs  = bw::laststride(qv);
    const int64_t sb  = bw::rowoff(sv, r, ngrp), ss = bw::laststride(sv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;

    float ss_acc = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kQuantThreads) {
        float val = bw::ld_dt(xv.dtype, x, xb + i * xs);
        if (res) {
            const float sum = val + bw::ld_dt(rv.dtype, res, rb + i * rs_);
            bw::st_dt(rv.dtype, res, rb + i * rs_, sum);
            val = bw::ld_dt(rv.dtype, res, rb + i * rs_);
        }
        ss_acc = fmaf(val, val, ss_acc);
    }
    const float ss_tot = bw::block_sum_f32<kQuantThreads>(ss_acc);
    const float rinv   = 1.0f / sqrtf(ss_tot / static_cast<float>(n) + eps);
    const float top    = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;
    const bool q_pack4 = (qs == 1) &&
                         (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb)) & 3u) == 0u);

    if (g == 32) {
        const int sub = threadIdx.x >> 3;  /* 0..31 -> 32 groups/CTA in parallel */
        const int sl  = threadIdx.x & 7;
        for (int64_t gi = sub; gi < ngrp; gi += (kQuantThreads >> 3)) {
            const int64_t c0 = gi * 32 + static_cast<int64_t>(sl) * 4;
            float reg[4];
            float am = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c0 + j;
                if (c < n) {
                    const float src_v = res ? bw::ld_dt(rv.dtype, res, rb + c * rs_)
                                            : bw::ld_dt(xv.dtype, x, xb + c * xs);
                    const float wn = bw::ld_dt(wv.dtype, w, c * ws) + wadd;
                    const float nv = bw::bf16_to_f32(bw::f32_to_bf16(src_v * rinv * wn));
                    reg[j] = nv;
                    const float av = fabsf(nv);
                    if (av > am) am = av;
                } else {
                    reg[j] = 0.0f;
                }
            }
            const float mx  = bw_subwarp8_max_f32(am);
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

            if (ob) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c0 + j < n) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
                }
            }
            if (q_pack4 && (c0 + 4 <= n)) {
                *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
                    bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c0 + j < n) {
                        float cv = reg[j] * inv;
                        if (cv > top)  cv = top;
                        if (cv < -top) cv = -top;
                        bw_store_q8_code(qv.dtype, q, qb + (c0 + j) * qs, cv);
                    }
                }
            }
            if (sl == 0) {
                bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
            }
        }
        return;
    }

    if (g <= kWarpMaxGrp) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int64_t gi = wid; gi < ngrp; gi += (kQuantThreads >> 5)) {
            const int64_t k0  = gi * g;
            const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
            const int64_t len = k1 - k0;

            if (g == 128 && len == 128 && q_pack4) {
                const int64_t c0 = k0 + static_cast<int64_t>(lane) * 4;
                float reg[4];
                float am = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int64_t c = c0 + j;
                    const float src_v = res ? bw::ld_dt(rv.dtype, res, rb + c * rs_)
                                            : bw::ld_dt(xv.dtype, x, xb + c * xs);
                    const float wn = bw::ld_dt(wv.dtype, w, c * ws) + wadd;
                    const float nv = bw::bf16_to_f32(bw::f32_to_bf16(src_v * rinv * wn));
                    reg[j] = nv;
                    const float av = fabsf(nv);
                    if (av > am) am = av;
                }
                const float mx  = bw_warp_max_f32(am);
                const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                if (ob) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
                    }
                }
                *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
                    bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
                if (lane == 0) {
                    bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
                }
                continue;
            }

            float reg[8];
            float am = 0.0f;
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int64_t i = static_cast<int64_t>(it) * 32 + lane;
                if (i < len) {
                    const int64_t c = k0 + i;
                    const float src_v = res ? bw::ld_dt(rv.dtype, res, rb + c * rs_)
                                            : bw::ld_dt(xv.dtype, x, xb + c * xs);
                    const float wn = bw::ld_dt(wv.dtype, w, c * ws) + wadd;
                    const float nv = bw::bf16_to_f32(bw::f32_to_bf16(src_v * rinv * wn));
                    reg[it] = nv;
                    const float av = fabsf(nv);
                    if (av > am) am = av;
                } else {
                    reg[it] = 0.0f;
                }
            }
            const float mx  = bw_warp_max_f32(am);
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int64_t i = static_cast<int64_t>(it) * 32 + lane;
                if (i < len) {
                    const int64_t c = k0 + i;
                    if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, reg[it]);
                    float cv = reg[it] * inv;
                    if (cv > top)  cv = top;
                    if (cv < -top) cv = -top;
                    bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
                }
            }
            if (lane == 0) {
                bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
            }
        }
        return;
    }

    /* Large-group fallback (g > 256): defer ob store to Loop 2 so res/x == ob never aliases Loop 1->2! */
    for (int64_t gi = 0; gi < ngrp; ++gi) {
        const int64_t k0  = gi * g;
        const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
        const int64_t len = k1 - k0;

        float am = 0.0f;
        for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
            const int64_t c = k0 + i;
            const float src_v = res ? bw::ld_dt(rv.dtype, res, rb + c * rs_)
                                    : bw::ld_dt(xv.dtype, x, xb + c * xs);
            const float wn = bw::ld_dt(wv.dtype, w, c * ws) + wadd;
            const float nv = bw::bf16_to_f32(bw::f32_to_bf16(src_v * rinv * wn));
            const float av = fabsf(nv);
            if (av > am) am = av;
        }
        const float mx  = bw::block_max_f32<kQuantThreads>(am);
        const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
            const int64_t c = k0 + i;
            const float src_v = res ? bw::ld_dt(rv.dtype, res, rb + c * rs_)
                                    : bw::ld_dt(xv.dtype, x, xb + c * xs);
            const float wn = bw::ld_dt(wv.dtype, w, c * ws) + wadd;
            const float nv = bw::bf16_to_f32(bw::f32_to_bf16(src_v * rinv * wn));
            if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, nv);
            float cv = nv * inv;
            if (cv > top)  cv = top;
            if (cv < -top) cv = -top;
            bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
        }
        if (threadIdx.x == 0) {
            bw::st_dt(sv.dtype, sc_out, sb + gi * ss, sc);
        }
        __syncthreads();
    }
}

/* ================================================================== 3. gated_quant_fp8 */

/* Sub-warp fast path for g == 32 (4 groups per warp, packed 4-byte E4M3/I8 store). */
__global__ void bw_gated_quant_fp8_g32_kernel(const void* gu, bw::TensorView guv,
                                              void* q, bw::TensorView qv,
                                              void* sc_out, bw::TensorView sv,
                                              void* ob, bw::TensorView obv,
                                              int64_t rows, int64_t n, int64_t ngrp,
                                              int act) {
    const int64_t tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t sub   = tid_g >> 3;
    const int     sl    = static_cast<int>(tid_g & 7);
    if (sub >= rows * ngrp) return;

    const int64_t r   = sub / ngrp;
    const int64_t gi  = sub % ngrp;
    const int64_t c0  = gi * 32 + static_cast<int64_t>(sl) * 4;
    const int64_t gb  = bw::rowoff(guv, r, 2 * n), gs = bw::laststride(guv);
    const int64_t qb  = bw::rowoff(qv, r, n),      qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;
    const float   top = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;

    float reg[4];
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t c = c0 + j;
        if (c < n) {
            const float gt  = bw::ld_dt(guv.dtype, gu, gb + c * gs);
            const float up  = bw::ld_dt(guv.dtype, gu, gb + (n + c) * gs);
            const float sg  = bw_sigmoid_f(gt);
            const float val = bw::bf16_to_f32(bw::f32_to_bf16((act == 0 ? gt * sg : sg) * up));
            reg[j] = val;
            const float av = fabsf(val);
            if (av > am) am = av;
        } else {
            reg[j] = 0.0f;
        }
    }
    const float mx  = bw_subwarp8_max_f32(am);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    if (ob) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c0 + j < n) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
        }
    }
    const bool full4 = (c0 + 4 <= n) && (qs == 1) &&
                       (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb + c0)) & 3u) == 0u);
    if (full4) {
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
            bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c0 + j < n) {
                float cv = reg[j] * inv;
                if (cv > top)  cv = top;
                if (cv < -top) cv = -top;
                bw_store_q8_code(qv.dtype, q, qb + (c0 + j) * qs, cv);
            }
        }
    }
    if (sl == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* Fast path: 1 warp per (row, group) for g <= 256 (single expf pass, register-cached, safe for disjoint ob or same-row strided slice of gu). */
__global__ void bw_gated_quant_fp8_warp_kernel(const void* gu, bw::TensorView guv,
                                               void* q, bw::TensorView qv,
                                               void* sc_out, bw::TensorView sv,
                                               void* ob, bw::TensorView obv,
                                               int64_t rows, int64_t n, int64_t g, int64_t ngrp,
                                               int act) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r   = wid / ngrp;
    const int64_t gi  = wid % ngrp;
    const int64_t k0  = gi * g;
    const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
    const int64_t len = k1 - k0;
    const int64_t gb  = bw::rowoff(guv, r, 2 * n), gs = bw::laststride(guv);
    const int64_t qb  = bw::rowoff(qv, r, n),      qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;
    const float   top = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;

    if (g == 128 && len == 128 && qs == 1 &&
        (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb + k0)) & 3u) == 0u)) {
        const int64_t c0 = k0 + static_cast<int64_t>(lane) * 4;
        float reg[4];
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t c = c0 + j;
            const float gt  = bw::ld_dt(guv.dtype, gu, gb + c * gs);
            const float up  = bw::ld_dt(guv.dtype, gu, gb + (n + c) * gs);
            const float sg  = bw_sigmoid_f(gt);
            const float val = bw::bf16_to_f32(bw::f32_to_bf16((act == 0 ? gt * sg : sg) * up));
            reg[j] = val;
            const float av = fabsf(val);
            if (av > am) am = av;
        }
        const float mx  = bw_warp_max_f32(am);
        const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (ob) {
#pragma unroll
            for (int j = 0; j < 4; ++j) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
        }
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
            bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
        if (lane == 0) {
            bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
        }
        return;
    }

    float reg[8];
    float am = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < len) {
            const int64_t c = k0 + i;
            const float gt  = bw::ld_dt(guv.dtype, gu, gb + c * gs);
            const float up  = bw::ld_dt(guv.dtype, gu, gb + (n + c) * gs);
            const float sg  = bw_sigmoid_f(gt);
            const float val = bw::bf16_to_f32(bw::f32_to_bf16((act == 0 ? gt * sg : sg) * up));
            reg[it] = val;
            const float av = fabsf(val);
            if (av > am) am = av;
        } else {
            reg[it] = 0.0f;
        }
    }
    const float mx  = bw_warp_max_f32(am);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < len) {
            const int64_t c = k0 + i;
            if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, reg[it]);
            float cv = reg[it] * inv;
            if (cv > top)  cv = top;
            if (cv < -top) cv = -top;
            bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
        }
    }
    if (lane == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* Generic fallback for g > 256 (defers ob store to Pass 2; safe for disjoint ob or same-row strided slice of gu). */
__global__ void bw_gated_quant_fp8_block_kernel(const void* gu, bw::TensorView guv,
                                                void* q, bw::TensorView qv,
                                                void* sc_out, bw::TensorView sv,
                                                void* ob, bw::TensorView obv,
                                                int64_t rows, int64_t n, int64_t g, int64_t ngrp,
                                                int act) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t r   = blk / ngrp;
    const int64_t gi  = blk % ngrp;
    if (r >= rows) return;

    const int64_t k0  = gi * g;
    const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
    const int64_t len = k1 - k0;
    const int64_t gb  = bw::rowoff(guv, r, 2 * n), gs = bw::laststride(guv);
    const int64_t qb  = bw::rowoff(qv, r, n),      qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;
    const float   top = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;

    float am = 0.0f;
    for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
        const int64_t c = k0 + i;
        const float gt  = bw::ld_dt(guv.dtype, gu, gb + c * gs);
        const float up  = bw::ld_dt(guv.dtype, gu, gb + (n + c) * gs);
        const float sg  = bw_sigmoid_f(gt);
        const float val = bw::bf16_to_f32(bw::f32_to_bf16((act == 0 ? gt * sg : sg) * up));
        const float av  = fabsf(val);
        if (av > am) am = av;
    }
    const float mx  = bw::block_max_f32<kQuantThreads>(am);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
        const int64_t c = k0 + i;
        const float gt  = bw::ld_dt(guv.dtype, gu, gb + c * gs);
        const float up  = bw::ld_dt(guv.dtype, gu, gb + (n + c) * gs);
        const float sg  = bw_sigmoid_f(gt);
        const float val = bw::bf16_to_f32(bw::f32_to_bf16((act == 0 ? gt * sg : sg) * up));
        if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, val);
        float cv = val * inv;
        if (cv > top)  cv = top;
        if (cv < -top) cv = -top;
        bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
    }
    if (threadIdx.x == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 4. gate_quant_fp8 */

/* Match libr4d/r4d_fused_quant.hip:390: act==2 ("none") multiplies raw gate*x -> bf16;
 * act==0 ("silu") and act==1 ("sigmoid") narrow activation(gate) to bf16 before multiplying x. */
__device__ __forceinline__ float bw_gate_act_mul_bf16(float gt, float xv, int act) {
    if (act == 2) {
        return bw::bf16_to_f32(bw::f32_to_bf16(gt * xv));
    }
    const float denom = 1.0f + expf(-gt);
    const float ab = bw::bf16_to_f32(bw::f32_to_bf16(act == 0 ? (gt / denom) : (1.0f / denom)));
    return bw::bf16_to_f32(bw::f32_to_bf16(ab * xv));
}

__global__ void bw_gate_quant_fp8_g32_kernel(const void* gate, bw::TensorView gv,
                                             const void* x, bw::TensorView xv,
                                             void* q, bw::TensorView qv,
                                             void* sc_out, bw::TensorView sv,
                                             void* ob, bw::TensorView obv,
                                             int64_t rows, int64_t n, int64_t ngrp,
                                             int act, int64_t x_groups) {
    const int64_t tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t sub   = tid_g >> 3;
    const int     sl    = static_cast<int>(tid_g & 7);
    if (sub >= rows * ngrp) return;

    const int64_t r   = sub / ngrp;
    const int64_t gi  = sub % ngrp;
    const int64_t c0  = gi * 32 + static_cast<int64_t>(sl) * 4;
    const int64_t xk  = (x_groups > 1) ? (n / x_groups) : n;
    const int64_t gb  = bw::rowoff(gv, r, n), gs = bw::laststride(gv);
    const int64_t xb  = (x_groups > 1) ? 0 : bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;
    const float   top = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;

    float reg[4];
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t c = c0 + j;
        if (c < n) {
            const float gt  = bw::ld_dt(gv.dtype, gate, gb + c * gs);
            const int64_t xoff = (x_groups > 1)
                ? (bw::rowoff(xv, (c / xk) * rows + r, xk) + (c % xk) * xs)
                : (xb + c * xs);
            const float xv_ = bw::ld_dt(xv.dtype, x, xoff);
            const float val = bw_gate_act_mul_bf16(gt, xv_, act);
            reg[j] = val;
            const float av = fabsf(val);
            if (av > am) am = av;
        } else {
            reg[j] = 0.0f;
        }
    }
    const float mx  = bw_subwarp8_max_f32(am);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    if (ob) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c0 + j < n) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
        }
    }
    const bool full4 = (c0 + 4 <= n) && (qs == 1) &&
                       (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb + c0)) & 3u) == 0u);
    if (full4) {
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
            bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c0 + j < n) {
                float cv = reg[j] * inv;
                if (cv > top)  cv = top;
                if (cv < -top) cv = -top;
                bw_store_q8_code(qv.dtype, q, qb + (c0 + j) * qs, cv);
            }
        }
    }
    if (sl == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

__global__ void bw_gate_quant_fp8_warp_kernel(const void* gate, bw::TensorView gv,
                                              const void* x, bw::TensorView xv,
                                              void* q, bw::TensorView qv,
                                              void* sc_out, bw::TensorView sv,
                                              void* ob, bw::TensorView obv,
                                              int64_t rows, int64_t n, int64_t g, int64_t ngrp,
                                              int act, int64_t x_groups) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r   = wid / ngrp;
    const int64_t gi  = wid % ngrp;
    const int64_t k0  = gi * g;
    const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
    const int64_t len = k1 - k0;
    const int64_t xk  = (x_groups > 1) ? (n / x_groups) : n;
    const int64_t gb  = bw::rowoff(gv, r, n), gs = bw::laststride(gv);
    const int64_t xb  = (x_groups > 1) ? 0 : bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;
    const float   top = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;

    if (g == 128 && len == 128 && qs == 1 &&
        (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb + k0)) & 3u) == 0u)) {
        const int64_t c0 = k0 + static_cast<int64_t>(lane) * 4;
        float reg[4];
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t c = c0 + j;
            const float gt  = bw::ld_dt(gv.dtype, gate, gb + c * gs);
            const int64_t xoff = (x_groups > 1)
                ? (bw::rowoff(xv, (c / xk) * rows + r, xk) + (c % xk) * xs)
                : (xb + c * xs);
            const float xv_ = bw::ld_dt(xv.dtype, x, xoff);
            const float val = bw_gate_act_mul_bf16(gt, xv_, act);
            reg[j] = val;
            const float av = fabsf(val);
            if (av > am) am = av;
        }
        const float mx  = bw_warp_max_f32(am);
        const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (ob) {
#pragma unroll
            for (int j = 0; j < 4; ++j) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
        }
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
            bw_pack_q8x4(qv.dtype, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
        if (lane == 0) {
            bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
        }
        return;
    }

    float reg[8];
    float am = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < len) {
            const int64_t c = k0 + i;
            const float gt  = bw::ld_dt(gv.dtype, gate, gb + c * gs);
            const int64_t xoff = (x_groups > 1)
                ? (bw::rowoff(xv, (c / xk) * rows + r, xk) + (c % xk) * xs)
                : (xb + c * xs);
            const float xv_ = bw::ld_dt(xv.dtype, x, xoff);
            const float val = bw_gate_act_mul_bf16(gt, xv_, act);
            reg[it] = val;
            const float av = fabsf(val);
            if (av > am) am = av;
        } else {
            reg[it] = 0.0f;
        }
    }
    const float mx  = bw_warp_max_f32(am);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t i = static_cast<int64_t>(it) * 32 + lane;
        if (i < len) {
            const int64_t c = k0 + i;
            if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, reg[it]);
            float cv = reg[it] * inv;
            if (cv > top)  cv = top;
            if (cv < -top) cv = -top;
            bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
        }
    }
    if (lane == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

__global__ void bw_gate_quant_fp8_block_kernel(const void* gate, bw::TensorView gv,
                                               const void* x, bw::TensorView xv,
                                               void* q, bw::TensorView qv,
                                               void* sc_out, bw::TensorView sv,
                                               void* ob, bw::TensorView obv,
                                               int64_t rows, int64_t n, int64_t g, int64_t ngrp,
                                               int act, int64_t x_groups) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t r   = blk / ngrp;
    const int64_t gi  = blk % ngrp;
    if (r >= rows) return;

    const int64_t k0  = gi * g;
    const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
    const int64_t len = k1 - k0;
    const int64_t xk  = (x_groups > 1) ? (n / x_groups) : n;
    const int64_t gb  = bw::rowoff(gv, r, n), gs = bw::laststride(gv);
    const int64_t xb  = (x_groups > 1) ? 0 : bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t qb  = bw::rowoff(qv, r, n), qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;
    const float   top = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;

    float am = 0.0f;
    for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
        const int64_t c = k0 + i;
        const float gt  = bw::ld_dt(gv.dtype, gate, gb + c * gs);
        const int64_t xoff = (x_groups > 1)
            ? (bw::rowoff(xv, (c / xk) * rows + r, xk) + (c % xk) * xs)
            : (xb + c * xs);
        const float xv_ = bw::ld_dt(xv.dtype, x, xoff);
        const float val = bw_gate_act_mul_bf16(gt, xv_, act);
        const float av  = fabsf(val);
        if (av > am) am = av;
    }
    const float mx  = bw::block_max_f32<kQuantThreads>(am);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
        const int64_t c = k0 + i;
        const float gt  = bw::ld_dt(gv.dtype, gate, gb + c * gs);
        const int64_t xoff = (x_groups > 1)
            ? (bw::rowoff(xv, (c / xk) * rows + r, xk) + (c % xk) * xs)
            : (xb + c * xs);
        const float xv_ = bw::ld_dt(xv.dtype, x, xoff);
        const float val = bw_gate_act_mul_bf16(gt, xv_, act);
        if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, val);
        float cv = val * inv;
        if (cv > top)  cv = top;
        if (cv < -top) cv = -top;
        bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
    }
    if (threadIdx.x == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 5. gelu_mul_quant_i8{,g} */

__global__ void bw_gelu_mul_quant_i8_kernel(const void* gu, bw::TensorView guv,
                                            void* q, bw::TensorView qv,
                                            void* sc_out, bw::TensorView sv,
                                            void* ob, bw::TensorView obv,
                                            int64_t rows, int64_t n, uint32_t use_smem) {
    extern __shared__ uint16_t ybuf[];
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int64_t gb  = bw::rowoff(guv, r, 2 * n), gs = bw::laststride(guv);
    const int64_t qb  = bw::rowoff(qv, r, n),      qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;

    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kQuantThreads) {
        const float gt   = bw::ld_dt(guv.dtype, gu, gb + i * gs);
        const float up   = bw::ld_dt(guv.dtype, gu, gb + (n + i) * gs);
        const uint16_t h = bw::f32_to_bf16(bw_math::gelu_tanh_f32(gt) * up);
        const float yf   = bw::bf16_to_f32(h);
        if (use_smem) ybuf[i] = h;
        const float av = fabsf(yf);
        if (av > amax) amax = av;
    }
    const float mx  = bw::block_max_f32<kQuantThreads>(amax);
    const float sc  = fmaxf(mx, 1e-8f) / 127.0f;
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, 1), sc);
    }

    if (use_smem) {
        for (int64_t i = threadIdx.x; i < n; i += kQuantThreads) {
            if (ob) bw::st_dt(obv.dtype, ob, obb + i * obs, bw::bf16_to_f32(ybuf[i]));
            const int64_t src_idx = bw_math::i8_step_pos(i);
            const float yf = bw::bf16_to_f32(ybuf[src_idx]);
            float cl = isnan(yf * inv) ? 0.0f : (yf * inv);
            if (cl > 127.0f)  cl = 127.0f;
            if (cl < -128.0f) cl = -128.0f;
            static_cast<int8_t*>(q)[qb + i * qs] = static_cast<int8_t>(static_cast<int>(rintf(cl)));
        }
    } else {
        for (int64_t i = threadIdx.x; i < n; i += kQuantThreads) {
            const int64_t src_idx = bw_math::i8_step_pos(i);
            const float gt = bw::ld_dt(guv.dtype, gu, gb + src_idx * gs);
            const float up = bw::ld_dt(guv.dtype, gu, gb + (n + src_idx) * gs);
            const float yf = bw::bf16_to_f32(bw::f32_to_bf16(bw_math::gelu_tanh_f32(gt) * up));
            float cl = isnan(yf * inv) ? 0.0f : (yf * inv);
            if (cl > 127.0f)  cl = 127.0f;
            if (cl < -128.0f) cl = -128.0f;
            static_cast<int8_t*>(q)[qb + i * qs] = static_cast<int8_t>(static_cast<int>(rintf(cl)));
        }
        if (ob) {
            __syncthreads();
            for (int64_t i = threadIdx.x; i < n; i += kQuantThreads) {
                const float gt = bw::ld_dt(guv.dtype, gu, gb + i * gs);
                const float up = bw::ld_dt(guv.dtype, gu, gb + (n + i) * gs);
                const float yf = bw::bf16_to_f32(bw::f32_to_bf16(bw_math::gelu_tanh_f32(gt) * up));
                bw::st_dt(obv.dtype, ob, obb + i * obs, yf);
            }
        }
    }
}

/* 1 warp per (row, 128-wide group), 4 consecutive columns per lane, packed 4-byte INT8 store. */
__global__ void bw_gelu_mul_quant_i8g_kernel(const void* gu, bw::TensorView guv,
                                             void* q, bw::TensorView qv,
                                             void* sc_out, bw::TensorView sv,
                                             void* ob, bw::TensorView obv,
                                             int64_t rows, int64_t n, int64_t ngrp) {
    const int64_t wid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (wid >= rows * ngrp) return;

    const int64_t r   = wid / ngrp;
    const int64_t gi  = wid % ngrp;
    const int64_t c0  = gi * 128 + static_cast<int64_t>(lane) * 4;
    const int64_t gb  = bw::rowoff(guv, r, 2 * n), gs = bw::laststride(guv);
    const int64_t qb  = bw::rowoff(qv, r, n),      qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, r, n) : 0;
    const int64_t obs = ob ? bw::laststride(obv)   : 1;

    float reg[4];
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t c = c0 + j;
        const float gt  = bw::ld_dt(guv.dtype, gu, gb + c * gs);
        const float up  = bw::ld_dt(guv.dtype, gu, gb + (n + c) * gs);
        const float val = bw::bf16_to_f32(bw::f32_to_bf16(bw_math::gelu_tanh_f32(gt) * up));
        reg[j] = val;
        const float av = fabsf(val);
        if (av > am) am = av;
    }
    const float mx  = bw_warp_max_f32(am);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    if (ob) {
#pragma unroll
        for (int j = 0; j < 4; ++j) bw::st_dt(obv.dtype, ob, obb + (c0 + j) * obs, reg[j]);
    }
    const bool pack4 = (qs == 1) &&
                       (((reinterpret_cast<uintptr_t>(q) + static_cast<uintptr_t>(qb + c0)) & 3u) == 0u);
    if (pack4) {
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q) + qb + c0) =
            bw_pack_q8x4(RAD_I8, reg[0] * inv, reg[1] * inv, reg[2] * inv, reg[3] * inv);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bw_store_q8_code(RAD_I8, q, qb + (c0 + j) * qs, reg[j] * inv);
        }
    }
    if (lane == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, r, ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 6. gemm_nt_q_gated */

__device__ __forceinline__ float bw_gated_epilogue_val(float gt_raw, float up_raw,
                                                       uint32_t act, float limit) {
    float gt = bw::bf16_to_f32(bw::f32_to_bf16(gt_raw));
    float up = bw::bf16_to_f32(bw::f32_to_bf16(up_raw));
    if (limit > 0.0f) {
        if (gt > limit) gt = limit;
        if (up > limit) up = limit;
        else if (up < -limit) up = -limit;
    }
    const float sg = bw_sigmoid_f(gt);
    return bw::bf16_to_f32(bw::f32_to_bf16((act == 0u ? gt * sg : sg) * up));
}

__device__ __forceinline__ float bw_gated_dot_row(
    const void* A, uint32_t adt, int64_t ars, int64_t acs,
    const void* B, uint32_t bdt, int64_t brs, int64_t bcs,
    const BwGatedScales& SA, const BwGatedScales& SB,
    int64_t m, int64_t row_b, int64_t K, int lane) {
    float acc = 0.0f;
    if (bdt == RAD_FP4E2M1) {
        const uint8_t* brow = static_cast<const uint8_t*>(B) + row_b * (brs >> 1);
        const int64_t g = (SB.group > 0) ? SB.group : 32;
        const int64_t ng = (K + g - 1) / g;
        for (int64_t gi = 0; gi < ng; ++gi) {
            const int64_t k0 = gi * g;
            const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
            const float sb = SB.grp(row_b, gi);
            if (SA.group >= g && (SA.group % g) == 0) {
                float p = 0.0f;
                for (int64_t k = k0 + lane; k < k1; k += 32) {
                    const uint8_t byte = brow[k >> 1];
                    const uint8_t nib = (k & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xfu);
                    const float av = (adt == RAD_FP4E2M1)
                        ? bw::mxfp4_to_f32(((static_cast<const uint8_t*>(A)[m * (ars >> 1) + (k >> 1)]) >> ((k & 1) * 4)) & 0xfu)
                        : bw::ld_dt(adt, A, m * ars + k * acs);
                    p = fmaf(av, bw::mxfp4_to_f32(nib), p);
                }
                acc = fmaf(p * SA.at(m, k0), sb, acc);
            } else {
                for (int64_t k = k0 + lane; k < k1; k += 32) {
                    const uint8_t byte = brow[k >> 1];
                    const uint8_t nib = (k & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xfu);
                    const float av = (adt == RAD_FP4E2M1)
                        ? bw::mxfp4_to_f32(((static_cast<const uint8_t*>(A)[m * (ars >> 1) + (k >> 1)]) >> ((k & 1) * 4)) & 0xfu)
                        : bw::ld_dt(adt, A, m * ars + k * acs);
                    acc = fmaf(av * SA.at(m, k), bw::mxfp4_to_f32(nib) * sb, acc);
                }
            }
        }
    } else if (adt == RAD_F8E4M3 && bdt == RAD_F8E4M3 && acs == 1 && bcs == 1 && (K & 3) == 0 &&
               ((reinterpret_cast<uintptr_t>(A) & 3u) == 0u) &&
               ((reinterpret_cast<uintptr_t>(B) & 3u) == 0u) &&
               ((ars & 3) == 0) && ((brs & 3) == 0) &&
               SA.group > 0 && SB.group > 0 &&
               ((SA.group % 4) == 0) && ((SB.group % 4) == 0) &&
               (((SA.group >= SB.group) ? (SA.group % SB.group) : (SB.group % SA.group)) == 0)) {
        const uint8_t* arow = static_cast<const uint8_t*>(A) + m * ars;
        const uint8_t* brow = static_cast<const uint8_t*>(B) + row_b * brs;
        const int64_t g = (SA.group < SB.group) ? SA.group : SB.group;
        const int64_t ng = (K + g - 1) / g;
        for (int64_t gi = 0; gi < ng; ++gi) {
            const int64_t k0 = gi * g;
            const int64_t k1 = (k0 + g < K) ? (k0 + g) : K;
            float p = 0.0f;
            for (int64_t k = k0 + static_cast<int64_t>(lane) * 4; k < k1; k += 128) {
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(arow + k);
                const uint32_t b4 = *reinterpret_cast<const uint32_t*>(brow + k);
                p = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(a4)),       bw::fp8e4m3_to_f32(static_cast<uint8_t>(b4)),       p);
                p = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(a4 >> 8)),  bw::fp8e4m3_to_f32(static_cast<uint8_t>(b4 >> 8)),  p);
                p = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(a4 >> 16)), bw::fp8e4m3_to_f32(static_cast<uint8_t>(b4 >> 16)), p);
                p = fmaf(bw::fp8e4m3_to_f32(static_cast<uint8_t>(a4 >> 24)), bw::fp8e4m3_to_f32(static_cast<uint8_t>(b4 >> 24)), p);
            }
            acc = fmaf(p * SA.at(m, k0), SB.at(row_b, k0), acc);
        }
    } else {
        for (int64_t k = lane; k < K; k += 32) {
            const float a_el = (adt == RAD_FP4E2M1)
                ? bw::mxfp4_to_f32(((static_cast<const uint8_t*>(A)[m * (ars >> 1) + (k >> 1)]) >> ((k & 1) * 4)) & 0xfu)
                : bw::ld_dt(adt, A, m * ars + k * acs);
            const float av = a_el * SA.at(m, k);
            const float bv = bw::ld_dt(bdt, B, row_b * brs + k * bcs) * SB.at(row_b, k);
            acc = fmaf(av, bv, acc);
        }
    }
    return bw::warp_sum_f32(acc);
}

/* Prefill native SM120 FP8/MXFP4 Tensor Core fused gemm_nt_q_gated kernel:
 *   CTA = 128 threads (4 warps), owns 16 rows (m0..m0+15) x 1 output quant group (g <= 128).
 *   Computes BOTH gate (B[c0..]) and up (B[n+c0..]) via native m16n8k32.e4m3 MMA (unpacking
 *   MXFP4 E2M1 -> exact E4M3 on the fly when B == RAD_FP4E2M1), applies BF16 narrow + limit +
 *   silu/sigmoid in registers, stages 16 x g BF16 values in SMEM (<= 4 KB), reduces group absmax,
 *   and writes q, scale, and optional out_bf16 with ZERO [M, 2n] BF16 global round-trip! */
__global__ __launch_bounds__(128) void bw_gemm_nt_q_gated_mma_kernel(
    const uint8_t* __restrict__ A, int64_t ars,
    const uint8_t* __restrict__ B, uint32_t bdt, int64_t b_row_bytes,
    BwGatedScales SA, BwGatedScales SB,
    void* __restrict__ q, bw::TensorView qv,
    void* __restrict__ sc_out, bw::TensorView sv,
    void* __restrict__ ob, bw::TensorView obv,
    BwGemmGatedCfg cfg) {
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) * 16;
    const int64_t gi = static_cast<int64_t>(blockIdx.y);
    if (m0 >= cfg.M || gi >= cfg.ngrp) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;  /* 0..7 */
    const int tg   = lane & 3;   /* 0..3 */

    const int64_t k0_grp = gi * cfg.g;
    const int64_t k1_grp = (k0_grp + cfg.g < cfg.n) ? (k0_grp + cfg.g) : cfg.n;
    const int64_t len    = k1_grp - k0_grp;
    const int64_t n_sub  = (len + 15) / 16;  /* number of 16-col sub-tiles in this group (<= 8) */
    const int64_t n_kb   = cfg.K / 32;

    __shared__ uint32_t sA[16][12];           /* 16 rows x 32 E4M3 bytes (+ pad) */
    __shared__ uint32_t sBg[4][16][12];       /* 4 warps x 16 gate cols x 32 E4M3 bytes */
    __shared__ uint32_t sBu[4][16][12];       /* 4 warps x 16 up cols x 32 E4M3 bytes */
    __shared__ uint16_t sOut[16][128];        /* 16 rows x <=128 cols activated BF16 */

    /* Process 4 sub-tiles (64 cols) per pass across the 4 warps so all warps share sA. */
    for (int64_t st0 = 0; st0 < n_sub; st0 += 4) {
        const int64_t st = st0 + wid;
        const int64_t c0 = k0_grp + st * 16;
        const bool active_w = (st < n_sub);

        float acc_g[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
        float acc_u[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

        for (int64_t kb = 0; kb < n_kb; ++kb) {
            const int64_t kk = kb * 32;
            /* All 128 threads load 16 x 8 dwords of A into sA. */
            {
                const int row = tid >> 3;  /* 0..15 */
                const int dw  = tid & 7;   /* 0..7 -> 4 bytes */
                uint32_t va = 0u;
                if (m0 + row < cfg.M) {
                    const uint8_t* ap = A + (m0 + row) * ars + kk + dw * 4;
                    va = static_cast<uint32_t>(ap[0]) | (static_cast<uint32_t>(ap[1]) << 8)
                       | (static_cast<uint32_t>(ap[2]) << 16) | (static_cast<uint32_t>(ap[3]) << 24);
                }
                sA[row][dw] = va;
            }
            /* Each warp loads its 16 gate rows and 16 up rows of B (128 dwords = 4/lane). */
            if (active_w) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = lane + it * 32;
                    const int row = idx >> 3;
                    const int dw  = idx & 7;
                    uint32_t vg = 0u, vu = 0u;
                    if (c0 + row < k1_grp) {
                        if (bdt == RAD_FP4E2M1) {
                            const uint8_t* bg = B + (c0 + row) * b_row_bytes + (kk >> 1) + dw * 2;
                            const uint8_t* bu = B + (cfg.n + c0 + row) * b_row_bytes + (kk >> 1) + dw * 2;
                            vg = bw_math::mxfp4x4_to_e4m3x4(static_cast<uint16_t>(bg[0]) | (static_cast<uint16_t>(bg[1]) << 8));
                            vu = bw_math::mxfp4x4_to_e4m3x4(static_cast<uint16_t>(bu[0]) | (static_cast<uint16_t>(bu[1]) << 8));
                        } else {
                            const uint8_t* bg = B + (c0 + row) * b_row_bytes + kk + dw * 4;
                            const uint8_t* bu = B + (cfg.n + c0 + row) * b_row_bytes + kk + dw * 4;
                            vg = static_cast<uint32_t>(bg[0]) | (static_cast<uint32_t>(bg[1]) << 8)
                               | (static_cast<uint32_t>(bg[2]) << 16) | (static_cast<uint32_t>(bg[3]) << 24);
                            vu = static_cast<uint32_t>(bu[0]) | (static_cast<uint32_t>(bu[1]) << 8)
                               | (static_cast<uint32_t>(bu[2]) << 16) | (static_cast<uint32_t>(bu[3]) << 24);
                        }
                    }
                    sBg[wid][row][dw] = vg;
                    sBu[wid][row][dw] = vu;
                }
            }
            __syncthreads();

            if (active_w) {
                const uint32_t a0 = sA[grp][tg];
                const uint32_t a1 = sA[grp + 8][tg];
                const uint32_t a2 = sA[grp][tg + 4];
                const uint32_t a3 = sA[grp + 8][tg + 4];

                const int64_t rm0 = m0 + grp;
                const int64_t rm1 = rm0 + 8;
                const float sa0 = (rm0 < cfg.M) ? SA.at(rm0, kk) : 0.0f;
                const float sa1 = (rm1 < cfg.M) ? SA.at(rm1, kk) : 0.0f;

#pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
                    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
                    bw_q_mma_m16n8k32_e4m3(sg0, sg1, sg2, sg3, a0, a1, a2, a3,
                                           sBg[wid][nh * 8 + grp][tg], sBg[wid][nh * 8 + grp][tg + 4]);
                    bw_q_mma_m16n8k32_e4m3(su0, su1, su2, su3, a0, a1, a2, a3,
                                           sBu[wid][nh * 8 + grp][tg], sBu[wid][nh * 8 + grp][tg + 4]);

                    const int64_t cn0 = c0 + nh * 8 + tg * 2;
                    const int64_t cn1 = cn0 + 1;
                    const float sbg0 = (cn0 < k1_grp) ? SB.at(cn0, kk) : 0.0f;
                    const float sbg1 = (cn1 < k1_grp) ? SB.at(cn1, kk) : 0.0f;
                    const float sbu0 = (cn0 < k1_grp) ? SB.at(cfg.n + cn0, kk) : 0.0f;
                    const float sbu1 = (cn1 < k1_grp) ? SB.at(cfg.n + cn1, kk) : 0.0f;

                    acc_g[nh][0] = fmaf(sg0 * sa0, sbg0, acc_g[nh][0]);
                    acc_g[nh][1] = fmaf(sg1 * sa0, sbg1, acc_g[nh][1]);
                    acc_g[nh][2] = fmaf(sg2 * sa1, sbg0, acc_g[nh][2]);
                    acc_g[nh][3] = fmaf(sg3 * sa1, sbg1, acc_g[nh][3]);

                    acc_u[nh][0] = fmaf(su0 * sa0, sbu0, acc_u[nh][0]);
                    acc_u[nh][1] = fmaf(su1 * sa0, sbu1, acc_u[nh][1]);
                    acc_u[nh][2] = fmaf(su2 * sa1, sbu0, acc_u[nh][2]);
                    acc_u[nh][3] = fmaf(su3 * sa1, sbu1, acc_u[nh][3]);
                }
            }
            __syncthreads();
        }

        if (active_w) {
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const int lc0 = static_cast<int>(st * 16) + nh * 8 + tg * 2;
                const int lc1 = lc0 + 1;
                if (lc0 < len) {
                    sOut[grp][lc0]     = bw::f32_to_bf16(bw_gated_epilogue_val(acc_g[nh][0], acc_u[nh][0], cfg.act, cfg.limit));
                    sOut[grp + 8][lc0] = bw::f32_to_bf16(bw_gated_epilogue_val(acc_g[nh][2], acc_u[nh][2], cfg.act, cfg.limit));
                }
                if (lc1 < len) {
                    sOut[grp][lc1]     = bw::f32_to_bf16(bw_gated_epilogue_val(acc_g[nh][1], acc_u[nh][1], cfg.act, cfg.limit));
                    sOut[grp + 8][lc1] = bw::f32_to_bf16(bw_gated_epilogue_val(acc_g[nh][3], acc_u[nh][3], cfg.act, cfg.limit));
                }
            }
        }
        __syncthreads();
    }

    /* Quantize each of the 16 rows in sOut[r][0..len-1]: 4 warps handle 4 rows per step. */
    const float top  = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;
    const int64_t qs = bw::laststride(qv);
    const int64_t ss = bw::laststride(sv);
    const int64_t obs = ob ? bw::laststride(obv) : 1;

    for (int rr = wid; rr < 16; rr += 4) {
        const int64_t m = m0 + rr;
        if (m >= cfg.M) continue;
        float reg[4];
        float am = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int c = it * 32 + lane;
            if (c < len) {
                const float v = bw::bf16_to_f32(sOut[rr][c]);
                reg[it] = v;
                const float av = fabsf(v);
                if (av > am) am = av;
            } else {
                reg[it] = 0.0f;
            }
        }
        const float mx  = bw_warp_max_f32(am);
        const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        const int64_t qb  = bw::rowoff(qv, m, cfg.n);
        const int64_t obb = ob ? bw::rowoff(obv, m, cfg.n) : 0;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int c = it * 32 + lane;
            if (c < len) {
                const int64_t col = k0_grp + c;
                if (ob) bw::st_dt(obv.dtype, ob, obb + col * obs, reg[it]);
                float cv = reg[it] * inv;
                if (cv > top)  cv = top;
                if (cv < -top) cv = -top;
                bw_store_q8_code(qv.dtype, q, qb + col * qs, cv);
            }
        }
        if (lane == 0) {
            bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, m, cfg.ngrp) + gi * ss, sc);
        }
    }
}

/* Decode / generic fused gemm_nt_q_gated kernel: 1 CTA (8 warps = 256 threads) per (row m, group gi).
 * Each warp reduces K across 32 lanes for both gate & up of column c, stages BF16 in SMEM (when
 * len <= 16384), reduces group absmax across the CTA, and writes q, scale, and optional out_bf16. */
__global__ void bw_gemm_nt_q_gated_decode_kernel(
    const void* A, uint32_t adt, int64_t ars, int64_t acs,
    const void* B, uint32_t bdt, int64_t brs, int64_t bcs,
    BwGatedScales SA, BwGatedScales SB,
    void* q, bw::TensorView qv,
    void* sc_out, bw::TensorView sv,
    void* ob, bw::TensorView obv,
    BwGemmGatedCfg cfg, uint32_t use_smem) {
    extern __shared__ uint16_t sbuf[];
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t m   = blk / cfg.ngrp;
    const int64_t gi  = blk % cfg.ngrp;
    if (m >= cfg.M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t k0  = gi * cfg.g;
    const int64_t k1  = (k0 + cfg.g < cfg.n) ? (k0 + cfg.g) : cfg.n;
    const int64_t len = k1 - k0;

    float local_max = 0.0f;
    for (int64_t i = wid; i < len; i += (kQuantThreads >> 5)) {
        const int64_t c = k0 + i;
        const float gt_raw = bw_gated_dot_row(A, adt, ars, acs, B, bdt, brs, bcs, SA, SB, m, c, cfg.K, lane);
        const float up_raw = bw_gated_dot_row(A, adt, ars, acs, B, bdt, brs, bcs, SA, SB, m, cfg.n + c, cfg.K, lane);
        if (lane == 0) {
            const float val = bw_gated_epilogue_val(gt_raw, up_raw, cfg.act, cfg.limit);
            if (use_smem) sbuf[i] = bw::f32_to_bf16(val);
            const float av = fabsf(val);
            if (av > local_max) local_max = av;
        }
    }
    const float mx  = bw::block_max_f32<kQuantThreads>(local_max);
    const float top = (qv.dtype == RAD_I8) ? 127.0f : 448.0f;
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / top)) : 1.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    const int64_t qb  = bw::rowoff(qv, m, cfg.n), qs = bw::laststride(qv);
    const int64_t obb = ob ? bw::rowoff(obv, m, cfg.n) : 0;
    const int64_t obs = ob ? bw::laststride(obv) : 1;

    if (use_smem) {
        for (int64_t i = threadIdx.x; i < len; i += kQuantThreads) {
            const int64_t c = k0 + i;
            const float val = bw::bf16_to_f32(sbuf[i]);
            if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, val);
            float cv = val * inv;
            if (cv > top)  cv = top;
            if (cv < -top) cv = -top;
            bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
        }
    } else {
        for (int64_t i = wid; i < len; i += (kQuantThreads >> 5)) {
            const int64_t c = k0 + i;
            const float gt_raw = bw_gated_dot_row(A, adt, ars, acs, B, bdt, brs, bcs, SA, SB, m, c, cfg.K, lane);
            const float up_raw = bw_gated_dot_row(A, adt, ars, acs, B, bdt, brs, bcs, SA, SB, m, cfg.n + c, cfg.K, lane);
            if (lane == 0) {
                const float val = bw_gated_epilogue_val(gt_raw, up_raw, cfg.act, cfg.limit);
                if (ob) bw::st_dt(obv.dtype, ob, obb + c * obs, val);
                float cv = val * inv;
                if (cv > top)  cv = top;
                if (cv < -top) cv = -top;
                bw_store_q8_code(qv.dtype, q, qb + c * qs, cv);
            }
        }
    }
    if (threadIdx.x == 0) {
        bw::st_dt(sv.dtype, sc_out, bw::rowoff(sv, m, cfg.ngrp) + gi * bw::laststride(sv), sc);
    }
}

/* ================================================================== 7. embed_lookup_q */

__global__ void bw_embed_lookup_q_kernel(const void* tok, bw::TensorView tv,
                                         const void* wte, bw::TensorView wv,
                                         const void* sc_ptr, bw::TensorView scv,
                                         int sc_per_row,
                                         void* x, bw::TensorView xv,
                                         int64_t M, int64_t n_embd, int64_t n_vocab,
                                         int64_t voff) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * n_embd) return;
    const int64_t m = idx / n_embd;
    const int64_t i = idx % n_embd;

    const int64_t id = bw::ld_int(tv.dtype, tok, bw::offlin(tv, m)) - voff;
    const int64_t xb = bw::rowoff(xv, m, n_embd);
    const int64_t xs = bw::laststride(xv);
    float val = 0.0f;
    if (id >= 0 && id < n_vocab) {
        const int64_t ws = (wv.rank >= 2) ? wv.stride[wv.rank - 2] : n_embd;
        const int64_t wc = (wv.rank >= 2) ? wv.stride[wv.rank - 1] : 1;
        const float factor = sc_ptr
            ? bw::ld_dt(scv.dtype, sc_ptr, sc_per_row ? bw::offlin(scv, id) : 0)
            : 1.0f;
        val = bw::ld_dt(wv.dtype, wte, id * ws + i * wc) * factor;
    }
    bw::st_dt(xv.dtype, x, xb + i * xs, val);
}

__global__ void bw_embed_lookup_planes_kernel(const void* tok, bw::TensorView tv,
                                              const uint8_t* cd, uint32_t cdt, int64_t rb,
                                              const void* sc, bw::TensorView scv,
                                              const void* tb, uint32_t tb_dt,
                                              void* x, bw::TensorView xv,
                                              int64_t M, int64_t E, int64_t V, int64_t G,
                                              int64_t voff, float mult) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * E) return;
    const int64_t m  = idx / E;
    const int64_t i  = idx % E;
    const int64_t id = bw::ld_int(tv.dtype, tok, bw::offlin(tv, m)) - voff;
    const int64_t xb = bw::rowoff(xv, m, E), xs = bw::laststride(xv);
    float val = 0.0f;
    if (id >= 0 && id < V) {
        const uint8_t* row = cd + id * rb;
        int code = 0;
        if (cdt == RAD_I8) {
            code = static_cast<int>(static_cast<int8_t>(row[i]));
        } else if (cdt == RAD_U8) {
            code = static_cast<int>(row[i]);
        } else {
            const int u = (row[i >> 1] >> ((i & 1) * 4)) & 15;
            code = (cdt == RAD_I4) ? ((u ^ 8) - 8) : u;
        }
        const float v = tb ? bw::ld_dt(tb_dt, tb, code) : static_cast<float>(code);
        const int64_t sb = bw::rowoff(scv, id, E / G), ss = bw::laststride(scv);
        val = v * bw::ld_dt(scv.dtype, sc, sb + (i / G) * ss) * mult;
    }
    bw::st_dt(xv.dtype, x, xb + i * xs, val);
}

}  /* namespace */

extern "C" int bw_rad_quant_act_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* q  = rad_arg_in(a, 1);
    const RadTensor* sc = rad_arg_in(a, 2);
    if (!x || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(sc->dtype) || q->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(x) / n;
    if (rows <= 0 || rad_tensor_numel(q) < rows * n) return RAD_E_SHAPE;

    int64_t g = rad_args_geti_or(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    if (rad_tensor_numel(sc) < rows * ngrp) return RAD_E_SHAPE;
    const int ue8m0 = rad_args_geti_or(a, "ue8m0", 0) != 0 ? 1 : 0;

    bw::drain_stale_error("bw_quant_act_fp8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (g == 32) {
        const int64_t g1d = (rows * ngrp * 8 + kQuantThreads - 1) / kQuantThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_quant_act_fp8_g32_kernel<<<static_cast<unsigned>(g1d), kQuantThreads, 0, cs>>>(
            x->data, bw::make_view(x), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), rows, n, ngrp, ue8m0);
    } else if (g <= kWarpMaxGrp) {
        const int64_t g1d = (rows * ngrp * 32 + kQuantThreads - 1) / kQuantThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_quant_act_fp8_warp_kernel<<<static_cast<unsigned>(g1d), kQuantThreads, 0, cs>>>(
            x->data, bw::make_view(x), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), rows, n, g, ngrp, ue8m0);
    } else {
        if (!bw::grid_fits_1d(rows * ngrp)) return RAD_E_SHAPE;
        bw_quant_act_fp8_block_kernel<<<static_cast<unsigned>(rows * ngrp), kQuantThreads, 0, cs>>>(
            x->data, bw::make_view(x), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), rows, n, g, ngrp, ue8m0);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* res = rad_arg_in(a, 1);  /* optional */
    const RadTensor* w   = rad_arg_in(a, 2);
    const RadTensor* q   = rad_arg_in(a, 3);
    const RadTensor* sc  = rad_arg_in(a, 4);
    const RadTensor* ob  = (a->n_t > 5) ? rad_arg_in(a, 5) : nullptr;  /* optional */
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(w->dtype) || !bw::is_float_dt(sc->dtype) ||
        (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8))
        return RAD_E_DTYPE;
    if (res && !bw::is_float_dt(res->dtype)) return RAD_E_DTYPE;
    if (ob  && !bw::is_float_dt(ob->dtype))  return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(x) / n;
    if (rows <= 0 || rad_tensor_numel(w) < n || rad_tensor_numel(q) < rows * n)
        return RAD_E_SHAPE;
    if (res && rad_tensor_numel(res) < rows * n) return RAD_E_SHAPE;
    if (ob  && rad_tensor_numel(ob)  < rows * n) return RAD_E_SHAPE;

    int64_t g = rad_args_geti_or(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    if (rad_tensor_numel(sc) < rows * ngrp) return RAD_E_SHAPE;

    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));

    bw::drain_stale_error("bw_rmsnorm_quant_fp8");
    if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(rows);
    bw_rmsnorm_quant_fp8_kernel<<<grid, kQuantThreads, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x),
        res ? res->data : nullptr, bw::make_view(res),
        w->data, bw::make_view(w),
        q->data, bw::make_view(q),
        sc->data, bw::make_view(sc),
        ob ? ob->data : nullptr, bw::make_view(ob),
        rows, n, g, ngrp, eps, wadd);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gated_quant_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* gu = rad_arg_in(a, 0);
    const RadTensor* q  = rad_arg_in(a, 1);
    const RadTensor* sc = rad_arg_in(a, 2);
    const RadTensor* ob = (a->n_t > 3) ? rad_arg_in(a, 3) : nullptr;
    if (!gu || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(gu->dtype) || !bw::is_float_dt(sc->dtype) ||
        (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8))
        return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;
    if (rad_args_getf_or(a, "gate_cap", 0.0) != 0.0 ||
        rad_args_getf_or(a, "up_cap", 0.0) != 0.0 ||
        rad_args_geti_or(a, "ue8m0", 0) != 0)
        return RAD_E_UNSUPPORTED;

    const char* act_s = rad_args_gets_or(a, "act", "silu");
    int act = 0;
    if (std::strcmp(act_s, "silu") == 0)         act = 0;
    else if (std::strcmp(act_s, "sigmoid") == 0) act = 1;
    else return RAD_E_UNSUPPORTED;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(gu) / (2 * n);
    if (rows <= 0 || rad_tensor_numel(q) < rows * n) return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < rows * n) return RAD_E_SHAPE;

    if (ob) {
        auto span = [](const RadTensor* t, uintptr_t* lo, uintptr_t* hi) {
            int64_t last = 0;
            for (uint32_t i = 0; i < t->rank; ++i) {
                if (t->shape[i] > 0) last += (t->shape[i] - 1) * t->stride[i];
            }
            const int64_t eb = (rad_dtype_bits(t->dtype) + 7) / 8;
            *lo = reinterpret_cast<uintptr_t>(t->data);
            *hi = *lo + static_cast<uintptr_t>((last + 1) * eb);
        };
        uintptr_t glo = 0, ghi = 0, olo = 0, ohi = 0;
        span(gu, &glo, &ghi);
        span(ob, &olo, &ohi);
        if (glo < ohi && olo < ghi) {
            const int64_t os_last = (ob->rank >= 1) ? ob->stride[ob->rank - 1] : 1;
            const int64_t gs_last = (gu->rank >= 1) ? gu->stride[gu->rank - 1] : 1;
            const bool same_row_slice =
                (ob->data == gu->data) && (ob->dtype == gu->dtype) && (os_last == gs_last) &&
                (rows == 1 ||
                 (ob->rank >= 2 && gu->rank >= 2 &&
                  ob->stride[ob->rank - 2] == gu->stride[gu->rank - 2]));
            if (!same_row_slice) return RAD_E_INVAL;
        }
    }

    int64_t g = rad_args_geti_or(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    if (rad_tensor_numel(sc) < rows * ngrp) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_gated_quant_fp8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (g == 32) {
        const int64_t g1d = (rows * ngrp * 8 + kQuantThreads - 1) / kQuantThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gated_quant_fp8_g32_kernel<<<static_cast<unsigned>(g1d), kQuantThreads, 0, cs>>>(
            gu->data, bw::make_view(gu), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, ngrp, act);
    } else if (g <= kWarpMaxGrp) {
        const int64_t g1d = (rows * ngrp * 32 + kQuantThreads - 1) / kQuantThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gated_quant_fp8_warp_kernel<<<static_cast<unsigned>(g1d), kQuantThreads, 0, cs>>>(
            gu->data, bw::make_view(gu), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, g, ngrp, act);
    } else {
        if (!bw::grid_fits_1d(rows * ngrp)) return RAD_E_SHAPE;
        bw_gated_quant_fp8_block_kernel<<<static_cast<unsigned>(rows * ngrp), kQuantThreads, 0, cs>>>(
            gu->data, bw::make_view(gu), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, g, ngrp, act);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gate_quant_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* gate = rad_arg_in(a, 0);
    const RadTensor* x    = rad_arg_in(a, 1);
    const RadTensor* q    = rad_arg_in(a, 2);
    const RadTensor* sc   = rad_arg_in(a, 3);
    const RadTensor* ob   = (a->n_t > 4) ? rad_arg_in(a, 4) : nullptr;
    if (!gate || !x || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(gate->dtype) || !bw::is_float_dt(x->dtype) || !bw::is_float_dt(sc->dtype) ||
        (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8))
        return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;

    /* Default act is "sigmoid" for gated attention (matches libr4d/r4d_fused_quant.hip:1338). */
    const char* act_s = rad_args_gets_or(a, "act", "sigmoid");
    int act = 1;
    if (std::strcmp(act_s, "silu") == 0)         act = 0;
    else if (std::strcmp(act_s, "sigmoid") == 0) act = 1;
    else if (std::strcmp(act_s, "none") == 0)    act = 2;
    else return RAD_E_UNSUPPORTED;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    const int64_t x_groups = rad_args_geti_or(a, "x_groups", 1);
    if (n <= 0 || x_groups < 1 || (n % x_groups) != 0) return RAD_E_SHAPE;
    const int64_t xk = n / x_groups;
    const int64_t x_nel = rad_tensor_numel(x);
    if ((x_nel % n) != 0) return RAD_E_SHAPE;
    const int64_t rows = x_nel / n;
    if (rows <= 0 || rad_tensor_numel(gate) < rows * n || rad_tensor_numel(q) < rows * n)
        return RAD_E_SHAPE;
    if (x_groups > 1 && (x->rank != 2 || x->shape[0] != x_groups * rows || x->shape[1] != xk))
        return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < rows * n) return RAD_E_SHAPE;

    int64_t g = rad_args_geti_or(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    if (x_groups > 1 && (xk % g) != 0) return RAD_E_SHAPE;
    const int64_t ngrp = (n + g - 1) / g;
    if (rad_tensor_numel(sc) < rows * ngrp) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_gate_quant_fp8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (g == 32) {
        const int64_t g1d = (rows * ngrp * 8 + kQuantThreads - 1) / kQuantThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gate_quant_fp8_g32_kernel<<<static_cast<unsigned>(g1d), kQuantThreads, 0, cs>>>(
            gate->data, bw::make_view(gate), x->data, bw::make_view(x),
            q->data, bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, ngrp, act, x_groups);
    } else if (g <= kWarpMaxGrp) {
        const int64_t g1d = (rows * ngrp * 32 + kQuantThreads - 1) / kQuantThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gate_quant_fp8_warp_kernel<<<static_cast<unsigned>(g1d), kQuantThreads, 0, cs>>>(
            gate->data, bw::make_view(gate), x->data, bw::make_view(x),
            q->data, bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, g, ngrp, act, x_groups);
    } else {
        if (!bw::grid_fits_1d(rows * ngrp)) return RAD_E_SHAPE;
        bw_gate_quant_fp8_block_kernel<<<static_cast<unsigned>(rows * ngrp), kQuantThreads, 0, cs>>>(
            gate->data, bw::make_view(gate), x->data, bw::make_view(x),
            q->data, bw::make_view(q), sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, g, ngrp, act, x_groups);
    }
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_gelu_mul_quant_i8(const RadArgs* a, RadStream s, bool grouped) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* gu = rad_arg_in(a, 0);
    const RadTensor* q  = rad_arg_in(a, 1);
    const RadTensor* sc = rad_arg_in(a, 2);
    const RadTensor* ob = (a->n_t > 3) ? rad_arg_in(a, 3) : nullptr;
    if (!gu || !q || !sc) return RAD_E_INVAL;
    if (!bw::is_float_dt(gu->dtype) || !bw::is_float_dt(sc->dtype) || q->dtype != RAD_I8)
        return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(q));
    if (n <= 0 || (n % 16) != 0 || (grouped && (n % 128) != 0)) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(gu) / (2 * n);
    if (rows <= 0 || rad_tensor_numel(q) < rows * n) return RAD_E_SHAPE;
    const int64_t ngrp = grouped ? (n / 128) : 1;
    if (rad_tensor_numel(sc) < rows * ngrp) return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < rows * n) return RAD_E_SHAPE;

    bw::drain_stale_error(grouped ? "bw_gelu_mul_quant_i8g" : "bw_gelu_mul_quant_i8");
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (grouped) {
        const int64_t g1d = (rows * ngrp * 32 + kQuantThreads - 1) / kQuantThreads;
        if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;
        bw_gelu_mul_quant_i8g_kernel<<<static_cast<unsigned>(g1d), kQuantThreads, 0, cs>>>(
            gu->data, bw::make_view(gu), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, ngrp);
    } else {
        if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;
        /* Cap dynamic SMEM at 48,128 B (n <= 24064) so dynamic + 32 B static stays < 48 KiB default. */
        const uint32_t use_smem = (n <= 24064) ? 1u : 0u;
        const size_t smem = use_smem ? static_cast<size_t>(n) * sizeof(uint16_t) : 0u;
        bw_gelu_mul_quant_i8_kernel<<<static_cast<unsigned>(rows), kQuantThreads, smem, cs>>>(
            gu->data, bw::make_view(gu), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, use_smem);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gelu_mul_quant_i8(const RadArgs* a, RadStream s) {
    return bw_launch_gelu_mul_quant_i8(a, s, false);
}

extern "C" int bw_rad_gelu_mul_quant_i8g(const RadArgs* a, RadStream s) {
    return bw_launch_gelu_mul_quant_i8(a, s, true);
}

extern "C" int bw_rad_gemm_nt_q_gated(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* A   = rad_arg_in(a, 0);
    const RadTensor* as_ = rad_arg_in(a, 1);
    const RadTensor* B   = rad_arg_in(a, 2);
    const RadTensor* bs_ = rad_arg_in(a, 3);
    const RadTensor* q   = rad_arg_in(a, 4);
    const RadTensor* sc  = rad_arg_in(a, 5);
    const RadTensor* ob  = (a->n_t > 6) ? rad_arg_in(a, 6) : nullptr;
    if (!A || !B || !q || !sc) return RAD_E_INVAL;

    const bool b_mx = (B->dtype == RAD_FP4E2M1);
    if (!b_mx && B->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    if (A->dtype != RAD_F8E4M3 && A->dtype != RAD_FP4E2M1 && A->dtype != RAD_I8 &&
        !bw::is_float_dt(A->dtype))
        return RAD_E_DTYPE;
    if ((q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) || !bw::is_float_dt(sc->dtype))
        return RAD_E_DTYPE;
    if (ob && !bw::is_float_dt(ob->dtype)) return RAD_E_DTYPE;
    if (as_ && !bw::is_float_dt(as_->dtype) && as_->dtype != RAD_E8M0 &&
        as_->dtype != RAD_U8 && as_->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;
    if (bs_ && !bw::is_float_dt(bs_->dtype) && bs_->dtype != RAD_E8M0 &&
        bs_->dtype != RAD_U8 && bs_->dtype != RAD_F8E4M3)
        return RAD_E_DTYPE;

    const char* act_s = rad_args_gets_or(a, "act", "");
    uint32_t act = 0u;
    if (std::strcmp(act_s, "silu") == 0)         act = 0u;
    else if (std::strcmp(act_s, "sigmoid") == 0) act = 1u;
    else return RAD_E_INVAL;

    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 0.0));
    if (!std::isfinite(limit) || limit < 0.0f) return RAD_E_INVAL;

    const int64_t K = rad_args_geti_or(a, "K", B->rank >= 2 ? B->shape[B->rank - 1] : 0);
    const int64_t N = rad_args_geti_or(a, "N", B->rank >= 2 ? B->shape[B->rank - 2] : 0);
    if (K <= 0 || N <= 0 || (N & 1)) return RAD_E_SHAPE;
    if (b_mx && (K % 16) != 0) return RAD_E_SHAPE;
    if (b_mx && B->rank >= 2 && B->shape[B->rank - 1] != K) return RAD_E_SHAPE;
    if (b_mx && !rad_tensor_is_contiguous(B)) return RAD_E_STRIDE;
    if (A->dtype == RAD_FP4E2M1) {
        if ((K & 1) != 0) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(A)) return RAD_E_STRIDE;
    }

    const int64_t n = N / 2;
    const int64_t M = bw::tensor_rows_for(q, n);
    if (M <= 0 || rad_tensor_numel(A) < M * K || rad_tensor_numel(B) < N * K)
        return RAD_E_SHAPE;
    if (ob && rad_tensor_numel(ob) < M * n) return RAD_E_SHAPE;

    int64_t g = rad_args_geti_or(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    if (rad_tensor_numel(sc) < M * ngrp) return RAD_E_SHAPE;

    const BwGatedScales SA = make_gated_scales(as_, M, K, false);
    const BwGatedScales SB = make_gated_scales(bs_, N, K, b_mx);
    const int64_t ars = bw_gated_mat_row_stride(A, K);
    const int64_t acs = (A->rank >= 1) ? A->stride[A->rank - 1] : 1;
    const int64_t brs = bw_gated_mat_row_stride(B, K);
    const int64_t bcs = (B->rank >= 1) ? B->stride[B->rank - 1] : 1;
    if (A->dtype == RAD_FP4E2M1 && (ars & 1) != 0) return RAD_E_STRIDE;

    BwGemmGatedCfg cfg {};
    cfg.M     = M;
    cfg.n     = n;
    cfg.K     = K;
    cfg.g     = g;
    cfg.ngrp  = ngrp;
    cfg.limit = limit;
    cfg.act   = act;

    bw::drain_stale_error("bw_gemm_nt_q_gated");
    cudaStream_t cs = bw::to_cuda_stream(s);

    const int64_t m_tiles = (M + 15) / 16;
    const bool mma_ok = (M > 2) && (g <= 128) && ((K % 32) == 0) &&
                        (A->dtype == RAD_F8E4M3) && (acs == 1) && (b_mx || bcs == 1) &&
                        (SA.group >= 32 && (SA.group % 32) == 0) &&
                        (SB.group >= 32 && (SB.group % 32) == 0) &&
                        bw::grid_fits_1d(m_tiles) && (ngrp <= 65535);
    if (mma_ok) {
        const int64_t b_row_bytes = b_mx ? (K >> 1) : brs;
        const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(ngrp));
        bw_gemm_nt_q_gated_mma_kernel<<<grid, 128, 0, cs>>>(
            static_cast<const uint8_t*>(A->data), ars,
            static_cast<const uint8_t*>(B->data), B->dtype, b_row_bytes,
            SA, SB,
            q->data, bw::make_view(q),
            sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob),
            cfg);
    } else {
        if (!bw::grid_fits_1d(M * ngrp)) return RAD_E_SHAPE;
        const uint32_t use_smem = (g <= 16384) ? 1u : 0u;
        const size_t smem = use_smem ? static_cast<size_t>(g) * sizeof(uint16_t) : 0u;
        bw_gemm_nt_q_gated_decode_kernel<<<static_cast<unsigned>(M * ngrp), kQuantThreads, smem, cs>>>(
            A->data, A->dtype, ars, acs,
            B->data, B->dtype, brs, bcs,
            SA, SB,
            q->data, bw::make_view(q),
            sc->data, bw::make_view(sc),
            ob ? ob->data : nullptr, bw::make_view(ob),
            cfg, use_smem);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_embed_lookup_q(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* tok = rad_arg_in(a, 0);
    const RadTensor* wte = rad_arg_in(a, 1);
    const RadTensor* sc  = rad_arg_in(a, 2);  /* optional: scalar (1) or per-row (n_vocab) */
    const RadTensor* x   = rad_arg_in(a, 3);
    /* Optional operand 4 (`ahead`) is a host-only io_uring prefetch hint (ignored on GPU).
     * `wscale` is layout/quantizer metadata only (never multiplied; see libref/ref_gemm.cpp:723-739). */
    if (!tok || !wte || !x) return RAD_E_INVAL;
    if (!bw::is_int_or_mask_dt(tok->dtype) || !bw::is_float_dt(x->dtype)) return RAD_E_DTYPE;
    if (!bw::is_float_dt(wte->dtype) && wte->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    if (sc && !bw::is_float_dt(sc->dtype)) return RAD_E_DTYPE;

    const int64_t n_embd  = rad_args_geti_or(a, "n_embd", wte->rank >= 2 ? wte->shape[wte->rank - 1] : 0);
    const int64_t n_vocab = rad_args_geti_or(a, "n_vocab", wte->rank >= 2 ? wte->shape[wte->rank - 2] : 0);
    const int64_t voff    = rad_args_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(x) / n_embd;
    if (M <= 0 || rad_tensor_numel(tok) < M || rad_tensor_numel(wte) < n_vocab * n_embd)
        return RAD_E_SHAPE;

    const int64_t sc_numel = sc ? rad_tensor_numel(sc) : 0;
    const bool per_row = (sc != nullptr) && (n_vocab > 1) && (sc_numel == n_vocab);
    if (sc && sc_numel > 1 && !per_row) return RAD_E_SHAPE;
    const void* sc_ptr = (sc && sc_numel >= 1) ? sc->data : nullptr;

    const int64_t g1d = (M * n_embd + 255) / 256;
    if (!bw::grid_fits_1d(g1d)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_embed_lookup_q");
    bw_embed_lookup_q_kernel<<<static_cast<unsigned>(g1d), 256, 0, bw::to_cuda_stream(s)>>>(
        tok->data, bw::make_view(tok), wte->data, bw::make_view(wte),
        sc_ptr, bw::make_view(sc), per_row ? 1 : 0,
        x->data, bw::make_view(x), M, n_embd, n_vocab, voff);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_embed_lookup_planes(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* tok = rad_arg_in(a, 0);
    const RadTensor* cd  = rad_arg_in(a, 1);
    const RadTensor* sc  = rad_arg_in(a, 2);
    const RadTensor* tb  = rad_arg_in(a, 3);  /* optional */
    const RadTensor* x   = rad_arg_in(a, 4);
    if (!tok || !cd || !sc || !x) return RAD_E_INVAL;
    if (!bw::is_int_dt(tok->dtype) || !bw::is_float_dt(sc->dtype) || !bw::is_float_dt(x->dtype))
        return RAD_E_DTYPE;
    if (tb && !bw::is_float_dt(tb->dtype)) return RAD_E_DTYPE;

    const int64_t E    = rad_args_geti_or(a, "n_embd", 0);
    const int64_t V    = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t G    = rad_args_geti_or(a, "group", 0);
    const int64_t voff = rad_args_geti_or(a, "vocab_offset", 0);
    const float   mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    if (E <= 0 || V <= 0 || G <= 0 || (E % G) != 0 || voff < 0 ||
        cd->rank != 2 || cd->shape[0] < V || cd->shape[1] != E ||
        sc->rank != 2 || sc->shape[0] < V || sc->shape[1] != E / G)
        return RAD_E_SHAPE;

    const uint32_t cdt = cd->dtype;
    const int bits = (cdt == RAD_U4 || cdt == RAD_I4) ? 4 : ((cdt == RAD_U8 || cdt == RAD_I8) ? 8 : 0);
    if (!bits) return RAD_E_DTYPE;
    if (tb && (cdt == RAD_I4 || cdt == RAD_I8 || rad_tensor_numel(tb) < (static_cast<int64_t>(1) << bits)))
        return RAD_E_DTYPE;

    const int64_t rb = rad_dtype_bytes(cdt, E);
    const int64_t M  = rad_tensor_numel(x) / E;
    if (rb <= 0 || M <= 0 || rad_tensor_numel(tok) < M) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_embed_lookup_planes");
    const unsigned grid = static_cast<unsigned>((M * E + 255) / 256);
    bw_embed_lookup_planes_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        tok->data, bw::make_view(tok), static_cast<const uint8_t*>(cd->data), cdt, rb,
        sc->data, bw::make_view(sc),
        tb ? tb->data : nullptr, tb ? tb->dtype : static_cast<uint32_t>(RAD_F32),
        x->data, bw::make_view(x), M, E, V, G, voff, mult);
    return bw::check_cuda(cudaGetLastError());
}
