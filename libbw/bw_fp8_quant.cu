/* bw_fp8_quant.cu -- FP8 activation quantizers & scaled embedding lookup for Blackwell sm_120.
 *
 * Implements:
 *   - bw_quant_act_fp8      (quant_act_fp8: warp-per-group register-cached E4M3 + ue8m0)
 *   - bw_rmsnorm_quant_fp8  (rmsnorm_quant_fp8: fused [residual add +] RMSNorm + bf16-round +
 *                            warp-parallel single-pass FP8/I8 quant; 100% safe on res/x == out_bf16)
 *   - bw_gated_quant_fp8    (gated_quant_fp8: warp-per-group single-pass silu/sigmoid + FP8/I8 quant;
 *                            100% safe on out_bf16 aliasing gate_up)
 *   - bw_embed_lookup_q     (embed_lookup_q: table-scaled E4M3/BF16/F16/F32 embedding gather)
 */
#include "bw_common.cuh"

#include <cmath>
#include <cstring>

namespace {

constexpr int kQuantThreads = 256;
constexpr int kWarpMaxGrp   = 256;  /* 8 floats/lane -> 0 SMEM, 0 barriers, single load pass */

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

__device__ __forceinline__ void bw_store_q8_code(uint32_t qdt, void* q, int64_t off, float c) {
    if (qdt == RAD_I8) {
        const float r = isnan(c) ? 0.0f : rintf(c);
        int iv = static_cast<int>(r);
        if (iv > 127)  iv = 127;
        if (iv < -127) iv = -127;
        static_cast<int8_t*>(q)[off] = static_cast<int8_t>(iv);
    } else {
        bw::st_dt(qdt, q, off, c);
    }
}

/* ================================================================== 1. quant_act_fp8 */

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
 *   Pass 2: for g <= 256, 8 warps process 8 groups in parallel in registers (0 barriers, 1 read of
 *           res/x, 100% safe when res == out_bf16 or !res && x == out_bf16!).
 *           For g > 256, defers out_bf16 store until Pass 2b so res/x is never clobbered mid-pass. */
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

    if (g <= kWarpMaxGrp) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int64_t gi = wid; gi < ngrp; gi += (kQuantThreads >> 5)) {
            const int64_t k0  = gi * g;
            const int64_t k1  = (k0 + g < n) ? (k0 + g) : n;
            const int64_t len = k1 - k0;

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

/* ================================================================== 4. embed_lookup_q */

__global__ void bw_embed_lookup_q_kernel(const void* tok, bw::TensorView tv,
                                         const void* wte, bw::TensorView wv,
                                         const void* sc_ptr, uint32_t sc_dt,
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
        const float factor = sc_ptr ? bw::ld_dt(sc_dt, sc_ptr, 0) : 1.0f;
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
    if (g <= kWarpMaxGrp) {
        const int64_t warps = rows * ngrp;
        const unsigned grid = static_cast<unsigned>((warps * 32 + kQuantThreads - 1) / kQuantThreads);
        bw_quant_act_fp8_warp_kernel<<<grid, kQuantThreads, 0, cs>>>(
            x->data, bw::make_view(x), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), rows, n, g, ngrp, ue8m0);
    } else {
        const unsigned grid = static_cast<unsigned>(rows * ngrp);
        bw_quant_act_fp8_block_kernel<<<grid, kQuantThreads, 0, cs>>>(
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
    if (g <= kWarpMaxGrp) {
        const int64_t warps = rows * ngrp;
        const unsigned grid = static_cast<unsigned>((warps * 32 + kQuantThreads - 1) / kQuantThreads);
        bw_gated_quant_fp8_warp_kernel<<<grid, kQuantThreads, 0, cs>>>(
            gu->data, bw::make_view(gu), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, g, ngrp, act);
    } else {
        const unsigned grid = static_cast<unsigned>(rows * ngrp);
        bw_gated_quant_fp8_block_kernel<<<grid, kQuantThreads, 0, cs>>>(
            gu->data, bw::make_view(gu), q->data, bw::make_view(q),
            sc->data, bw::make_view(sc), ob ? ob->data : nullptr, bw::make_view(ob),
            rows, n, g, ngrp, act);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_embed_lookup_q(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* tok = rad_arg_in(a, 0);
    const RadTensor* wte = rad_arg_in(a, 1);
    const RadTensor* sc  = rad_arg_in(a, 2);  /* optional */
    const RadTensor* x   = rad_arg_in(a, 3);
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

    const void* sc_ptr = (sc && rad_tensor_numel(sc) >= 1) ? sc->data : nullptr;
    const uint32_t sc_dt = sc ? sc->dtype : static_cast<uint32_t>(RAD_F32);

    bw::drain_stale_error("bw_embed_lookup_q");
    const unsigned grid = static_cast<unsigned>((M * n_embd + 255) / 256);
    bw_embed_lookup_q_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        tok->data, bw::make_view(tok), wte->data, bw::make_view(wte),
        sc_ptr, sc_dt, x->data, bw::make_view(x), M, n_embd, n_vocab, voff);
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
