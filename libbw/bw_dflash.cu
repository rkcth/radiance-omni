/* bw_dflash.cu -- DFlash2 speculative decoding & selection kernels for NVIDIA Blackwell sm_120:
 *   - `bw_rad_dflash_conv`:       2-tap / 4-tap / general grouped dynamic causal depthwise conv
 *   - `bw_rad_row_topk`:          Exact per-row descending top-R (ties -> lower col, optional pairs)
 *   - `bw_rad_row_topk_merge`:    Exact multi-rank top-R merge over [M, world_size * R, 2] pairs
 *   - `bw_rad_logit_rerank_bf16`: Exact candidate rescore against plain BF16/F16/F32 LM head
 *   - `bw_rad_logit_rerank_i8`:   Exact candidate rescore against INT8 `lm_row` LM head
 *   - `bw_rad_dflash_select`:     Exact low-rank trilinear greedy candidate lattice walk
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

#include <cmath>
#include <cstring>

namespace {

/* ================================================================== 1. dflash_conv */

__global__ void bw_dflash_conv_kernel(const void* __restrict__ x, bw::TensorView xv,
                                      const void* __restrict__ dl, bw::TensorView dlv,
                                      const void* __restrict__ bs, bw::TensorView bsv,
                                      void* __restrict__ out, bw::TensorView ov,
                                      int64_t T, int64_t H, int64_t taps, int64_t group,
                                      int64_t NG, int64_t bsz,
                                      int64_t d_rs, int64_t d_ts, int64_t d_gs) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int64_t t = idx / H;
    const int64_t h = idx % H;
    const int64_t g = h / group;
    const int64_t pos_in_blk = t % bsz;

    const int64_t x_rs = xv.stride[0], x_cs = xv.stride[1];
    const int64_t o_rs = ov.stride[0], o_cs = ov.stride[1];
    const int64_t b_cs = bw::laststride(bsv);

    float acc = 0.0f;
    for (int64_t j = 0; j < taps; ++j) {
        if (j > 0 && pos_in_blk < j) continue;
        const float bval = bw::ld_dt(bsv.dtype, bs, bw::rowoff(bsv, j, H) + h * b_cs);
        const float dval = bw::ld_dt(dlv.dtype, dl, t * d_rs + j * d_ts + g * d_gs);
        const float xval = bw::ld_dt(xv.dtype,  x,  (t - j) * x_rs + h * x_cs);
        const float term = (bval + dval) * xval;
        acc = (j == 0) ? term : (acc + term);
    }
    bw::st_dt(ov.dtype, out, t * o_rs + h * o_cs, acc);
}

/* Vectorized BF16 fast path (8 channels per thread via uint4 loads/stores, matching libr4d). */
template <int kTaps>
__global__ void bw_dflash_conv_bf16_vec8_kernel(const uint16_t* __restrict__ x,
                                                const uint16_t* __restrict__ dl,
                                                const uint16_t* __restrict__ bs,
                                                uint16_t* __restrict__ out,
                                                int64_t T, int64_t H, int64_t group,
                                                int64_t NG, int64_t bsz,
                                                int64_t x_rs, int64_t d_rs, int64_t o_rs) {
    const int64_t vpr = H / 8;
    const int64_t hv  = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t t   = static_cast<int64_t>(blockIdx.y);
    if (hv >= vpr || t >= T) return;

    const int64_t off = hv * 8;
    const int64_t g   = off / group;
    const int64_t pos_in_blk = t % bsz;

    union V8 { uint4 v; uint16_t h[8]; };
    V8 x0, b0;
    x0.v = *reinterpret_cast<const uint4*>(x + t * x_rs + off);
    b0.v = *reinterpret_cast<const uint4*>(bs + off);
    const float d0 = bw::bf16_to_f32(dl[t * d_rs + g]);

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        acc[i] = (bw::bf16_to_f32(b0.h[i]) + d0) * bw::bf16_to_f32(x0.h[i]);

#pragma unroll
    for (int j = 1; j < kTaps; ++j) {
        if (pos_in_blk >= j) {
            V8 xj, bj;
            xj.v = *reinterpret_cast<const uint4*>(x + (t - j) * x_rs + off);
            bj.v = *reinterpret_cast<const uint4*>(bs + j * H + off);
            const float dj = bw::bf16_to_f32(dl[t * d_rs + j * NG + g]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] += (bw::bf16_to_f32(bj.h[i]) + dj) * bw::bf16_to_f32(xj.h[i]);
        }
    }

    V8 ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) ov.h[i] = bw::f32_to_bf16(acc[i]);
    *reinterpret_cast<uint4*>(out + t * o_rs + off) = ov.v;
}

/* ================================================================== 2. row_topk & row_topk_merge */

struct PairVI {
    float   val;
    int32_t idx;
};

__device__ __forceinline__ bool pair_better(const PairVI& a, const PairVI& b) {
    if (a.idx < 0) return false;
    if (b.idx < 0) return true;
    const bool an = isnan(a.val), bn = isnan(b.val);
    if (an != bn) return !an;
    if (a.val != b.val) return a.val > b.val;
    return a.idx < b.idx;
}

template <int kThreads>
__device__ __forceinline__ PairVI block_best_pair(PairVI v) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float   sv[kWarps];
    __shared__ int32_t si[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    for (int off = 16; off > 0; off >>= 1) {
        PairVI o { __shfl_xor_sync(0xffffffffu, v.val, off),
                   __shfl_xor_sync(0xffffffffu, v.idx, off) };
        if (pair_better(o, v)) v = o;
    }
    if (lane == 0) { sv[wid] = v.val; si[wid] = v.idx; }
    __syncthreads();

    PairVI out = (threadIdx.x < kWarps) ? PairVI{ sv[threadIdx.x], si[threadIdx.x] }
                                        : PairVI{ -INFINITY, -1 };
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            PairVI o { __shfl_xor_sync(0xffffffffu, out.val, off),
                       __shfl_xor_sync(0xffffffffu, out.idx, off) };
            if (pair_better(o, out)) out = o;
        }
        if (lane == 0) { sv[0] = out.val; si[0] = out.idx; }
    }
    __syncthreads();
    const PairVI res { sv[0], si[0] };
    __syncthreads();
    return res;
}

template <int kThreads>
__global__ void bw_row_topk_kernel(const void* __restrict__ x, bw::TensorView xv,
                                   void* __restrict__ idx_out, bw::TensorView iv,
                                   void* __restrict__ val_out, bw::TensorView vv,
                                   float* __restrict__ pairs,
                                   int64_t M, int64_t N, int64_t R, int64_t voff) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    const int64_t xb = bw::rowoff(xv, m, N), xs = bw::laststride(xv);
    const int64_t ib = bw::rowoff(iv, m, R), is = bw::laststride(iv);
    const int64_t vb = bw::rowoff(vv, m, R), vs = bw::laststride(vv);

    float   prev_val  = INFINITY;
    int32_t prev_idx  = -1;
    bool    exhausted = false;

    for (int64_t r = 0; r < R; ++r) {
        PairVI best { -INFINITY, -1 };
        if (!exhausted) {
            for (int64_t c = threadIdx.x; c < N; c += kThreads) {
                const float v = bw::ld_dt(xv.dtype, x, xb + c * xs);
                if (isnan(v)) continue;
                const int32_t ci = static_cast<int32_t>(c);
                if (prev_idx >= 0) {
                    if (v > prev_val) continue;
                    if (v == prev_val && ci <= prev_idx) continue;
                }
                PairVI cand { v, ci };
                if (pair_better(cand, best)) best = cand;
            }
            best = block_best_pair<kThreads>(best);
            if (best.idx < 0) exhausted = true;
        }
        const bool ok = !exhausted && best.idx >= 0;
        if (threadIdx.x == 0) {
            const int32_t gid = ok ? static_cast<int32_t>(best.idx + voff) : -1;
            const float   ov  = ok ? best.val : -INFINITY;
            bw::st_int(iv.dtype, idx_out, ib + r * is, gid);
            bw::st_dt(vv.dtype, val_out, vb + r * vs, ov);
            if (pairs) {
                float* q = pairs + (m * R + r) * 2;
                q[0] = __int_as_float(gid);
                q[1] = ov;
            }
        }
        if (ok) {
            prev_val = best.val;
            prev_idx = best.idx;
        }
        __syncthreads();
    }
}

__global__ void bw_row_topk_merge_kernel(const float* __restrict__ g,
                                         void* __restrict__ idx_out, bw::TensorView iv,
                                         void* __restrict__ val_out, bw::TensorView vv,
                                         int64_t M, int64_t R, int64_t W) {
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M) return;

    const int64_t n_in = W * R;
    const float*  row  = g + m * n_in * 2;
    const int64_t ib   = bw::rowoff(iv, m, R), is = bw::laststride(iv);
    const int64_t vb   = bw::rowoff(vv, m, R), vs = bw::laststride(vv);

    uint64_t used_lo = 0, used_hi = 0;  /* supports up to 128 pairs (W*R <= 128) */
    for (int64_t r = 0; r < R; ++r) {
        int64_t best = -1;
        int32_t bid  = -1;
        float   bv   = -INFINITY;
        for (int64_t c = 0; c < n_in; ++c) {
            const bool is_used = (c < 64) ? (((used_lo >> c) & 1ull) != 0)
                                          : (c < 128 ? (((used_hi >> (c - 64)) & 1ull) != 0) : false);
            if (is_used) continue;
            const int32_t cid = __float_as_int(row[c * 2]);
            if (cid < 0) continue;
            const float cv = row[c * 2 + 1];
            if (isnan(cv)) continue;
            if (best < 0 || cv > bv || (cv == bv && cid < bid)) {
                best = c;
                bid  = cid;
                bv   = cv;
            }
        }
        if (best >= 0) {
            if (best < 64)       used_lo |= (1ull << best);
            else if (best < 128) used_hi |= (1ull << (best - 64));
        }
        bw::st_int(iv.dtype, idx_out, ib + r * is, (best >= 0) ? bid : -1);
        bw::st_dt(vv.dtype, val_out, vb + r * vs, (best >= 0) ? bv : -INFINITY);
    }
}

/* ================================================================== 3. logit_rerank (BF16 & I8) */

/* 1 block = 256 threads (8 warps) per row m.
 * Step 1: 8 warps cooperatively score all R candidates (warp-level dot product in double for
 *         100% parity with ref_logit_rerank!).
 * Step 2: thread 0 selection-sorts R <= 64 candidates descending (ties -> lower global id),
 *         writes idx, val, and optional pairs. Note idx_out may alias idx_in safely because
 *         all candidates are read into shared memory before writing! */
template <bool kInt8Head>
__global__ void bw_logit_rerank_kernel(const void* __restrict__ x, bw::TensorView xv,
                                       const void* __restrict__ w, bw::TensorView wv,
                                       const void* __restrict__ idx_in, bw::TensorView iiv,
                                       void* __restrict__ idx_out, bw::TensorView iov,
                                       void* __restrict__ val_out, bw::TensorView vv,
                                       float* __restrict__ pairs,
                                       int64_t M, int64_t R, int64_t NV, int64_t K, int64_t voff) {
    constexpr int kMaxR  = 64;
    constexpr int kWarps = 8;
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    __shared__ int32_t s_id[kMaxR];
    __shared__ float   s_sc[kMaxR];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t xb  = bw::rowoff(xv, m, K),  xs  = bw::laststride(xv);
    const int64_t iib = bw::rowoff(iiv, m, R), iis = bw::laststride(iiv);

    for (int64_t r = wid; r < R; r += kWarps) {
        const int64_t g     = bw::ld_int(iiv.dtype, idx_in, iib + r * iis);
        const int64_t local = g - voff;
        if (g < 0 || local < 0 || local >= NV) {
            if (lane == 0) { s_id[r] = -1; s_sc[r] = -INFINITY; }
            continue;
        }
        double acc = 0.0;
        if constexpr (kInt8Head) {
            const int64_t stride = bw_iqr::lm_row_bytes(K);
            const uint8_t*  wrow = static_cast<const uint8_t*>(w) + local * stride;
            const int8_t*   wc   = reinterpret_cast<const int8_t*>(wrow);
            const uint16_t* ws   = reinterpret_cast<const uint16_t*>(wrow + K);
            const int64_t   nkb  = K / 128;
            for (int64_t kb = 0; kb < nkb; ++kb) {
                const float sc = bw::bf16_to_f32(ws[kb]);
                const int64_t k0 = kb * 128 + lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const double xv_d = static_cast<double>(bw::ld_dt(xv.dtype, x, xb + (k0 + j) * xs));
                    const double wv_d = static_cast<double>(static_cast<float>(wc[k0 + j]) * sc);
                    acc += xv_d * wv_d;
                }
            }
        } else {
            const int64_t wb = bw::rowoff(wv, local, K);
            const int64_t ws = bw::laststride(wv);
            for (int64_t k = lane; k < K; k += 32) {
                const double xv_d = static_cast<double>(bw::ld_dt(xv.dtype, x, xb + k * xs));
                const double wv_d = static_cast<double>(bw::ld_dt(wv.dtype, w, wb + k * ws));
                acc += xv_d * wv_d;
            }
        }
        acc = bw::warp_sum_f64(acc);
        if (lane == 0) {
            s_id[r] = static_cast<int32_t>(g);
            s_sc[r] = static_cast<float>(acc);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int64_t iob = bw::rowoff(iov, m, R), ios = bw::laststride(iov);
        const int64_t vb  = bw::rowoff(vv,  m, R), vs  = bw::laststride(vv);
        uint64_t used = 0;
        for (int64_t o = 0; o < R; ++o) {
            int64_t best = -1;
            int32_t bid  = -1;
            float   bv   = -INFINITY;
            for (int64_t c = 0; c < R; ++c) {
                if ((used >> c) & 1ull) continue;
                const int32_t cid = s_id[c];
                if (cid < 0) continue;
                const float cv = s_sc[c];
                if (isnan(cv)) continue;
                if (best < 0 || cv > bv || (cv == bv && cid < bid)) {
                    best = c;
                    bid  = cid;
                    bv   = cv;
                }
            }
            if (best >= 0) used |= (1ull << best);
            const int32_t oid = (best >= 0) ? bid : -1;
            const float   ov  = (best >= 0) ? bv  : -INFINITY;
            bw::st_int(iov.dtype, idx_out, iob + o * ios, oid);
            bw::st_dt(vv.dtype, val_out, vb + o * vs, ov);
            if (pairs) {
                float* p = pairs + (m * R + o) * 2;
                p[0] = __int_as_float(oid);
                p[1] = ov;
            }
        }
    }
}

/* ================================================================== 4. dflash_select */

/* 1 warp (32 lanes) per sequence m.
 * Serial across steps l = 0..steps-1; parallel across rank R (lanes) and candidates K. */
__global__ void bw_dflash_select_kernel(const void* __restrict__ cand, bw::TensorView cv,
                                        const void* __restrict__ un,   bw::TensorView uv,
                                        const void* __restrict__ hp,   bw::TensorView hpv,
                                        const void* __restrict__ anc,  bw::TensorView anv,
                                        const void* __restrict__ pred, bw::TensorView pv,
                                        const void* __restrict__ succ, bw::TensorView sv,
                                        void* __restrict__ out,        bw::TensorView ov,
                                        int64_t M, int64_t steps, int64_t K, int64_t R,
                                        int64_t nv, int64_t astr) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int lane = threadIdx.x & 31;

    const int64_t cs  = bw::laststride(cv), us  = bw::laststride(uv);
    const int64_t ps  = bw::laststride(pv), sxs = bw::laststride(sv);
    const int64_t hs  = hp ? bw::laststride(hpv) : 1;
    const int64_t os  = bw::laststride(ov);
    const int64_t ob  = bw::rowoff(ov, m, steps);

    constexpr int kMaxR = 256;
    __shared__ float s_ax[kMaxR];

    int64_t pid = bw::ld_int(anv.dtype, anc, bw::offlin(anv, m * astr));

    for (int64_t l = 0; l < steps; ++l) {
        const int64_t r  = m * steps + l;
        const int64_t cb = bw::rowoff(cv, r, K);
        const int64_t ub = bw::rowoff(uv, r, K);
        const int64_t hb = hp ? bw::rowoff(hpv, r, R) : 0;

        /* Precompute ax[i] = pred[pid][i] * hp[r][i] in shared memory (parallel over lanes). */
        const bool ok_pid = (pid >= 0 && pid < nv);
        const int64_t pb  = ok_pid ? bw::rowoff(pv, pid, R) : 0;
        for (int64_t i = lane; i < R; i += 32) {
            const float pr = ok_pid ? bw::ld_dt(pv.dtype, pred, pb + i * ps) : 0.0f;
            const float hv = hp ? bw::ld_dt(hpv.dtype, hp, hb + i * hs) : 1.0f;
            if (i < kMaxR) s_ax[i] = pr * hv;
        }
        __syncwarp();

        int64_t best_c = 0;
        float   best_s = -INFINITY;
        for (int64_t c = 0; c < K; ++c) {
            const int64_t tok = bw::ld_int(cv.dtype, cand, cb + c * cs);
            float partial = 0.0f;
            if (tok >= 0 && tok < nv) {
                const int64_t sb = bw::rowoff(sv, tok, R);
                for (int64_t i = lane; i < R; i += 32) {
                    const float ax_i = (i < kMaxR) ? s_ax[i]
                        : ((ok_pid ? bw::ld_dt(pv.dtype, pred, pb + i * ps) : 0.0f) *
                           (hp ? bw::ld_dt(hpv.dtype, hp, hb + i * hs) : 1.0f));
                    partial += ax_i * bw::ld_dt(sv.dtype, succ, sb + i * sxs);
                }
            }
            const float dot = bw::warp_sum_f32(partial);
            const float sc  = bw::ld_dt(uv.dtype, un, ub + c * us) + dot;
            if (sc > best_s) {
                best_s = sc;
                best_c = c;
            }
        }
        pid = bw::ld_int(cv.dtype, cand, cb + best_c * cs);
        if (lane == 0) {
            bw::st_int(ov.dtype, out, ob + l * os, pid);
        }
        __syncwarp();
    }
}

}  /* namespace */

/* ================================================================== C ABI launch shims */

extern "C" int bw_rad_dflash_conv(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = rad_arg_in(a, 0);
    const RadTensor* tdl = rad_arg_in(a, 1);
    const RadTensor* tbs = rad_arg_in(a, 2);
    const RadTensor* to  = rad_arg_in(a, 3);
    if (!tx || !tdl || !tbs || !to) return RAD_E_INVAL;
    if (tx->data == to->data) return RAD_E_INVAL;

    const int64_t taps  = rad_args_geti_or(a, "taps", 0);
    const int64_t group = rad_args_geti_or(a, "group_size", 0);
    const int64_t NG    = rad_args_geti_or(a, "NG", 0);
    const int64_t bsz   = rad_args_geti_or(a, "block_size", 0);
    if (taps <= 0 || group <= 0 || NG <= 0 || bsz <= 0) return RAD_E_INVAL;
    if (tx->rank != 2 || to->rank != 2) return RAD_E_SHAPE;

    const int64_t T = tx->shape[0], H = tx->shape[1];
    if (T <= 0 || to->shape[0] != T || to->shape[1] != H || H != NG * group) return RAD_E_SHAPE;
    if (rad_tensor_numel(tbs) < taps * H) return RAD_E_SHAPE;

    int64_t d_rs = 0, d_ts = 0, d_gs = 0;
    if (tdl->rank == 3) {
        if (tdl->shape[0] < T || tdl->shape[1] < taps || tdl->shape[2] < NG) return RAD_E_SHAPE;
        d_rs = tdl->stride[0]; d_ts = tdl->stride[1]; d_gs = tdl->stride[2];
    } else if (tdl->rank == 2) {
        if (tdl->shape[0] < T || tdl->shape[1] < taps * NG) return RAD_E_SHAPE;
        d_rs = tdl->stride[0]; d_gs = tdl->stride[1]; d_ts = NG * d_gs;
    } else {
        return RAD_E_SHAPE;
    }

    bw::drain_stale_error("bw_dflash_conv");
    cudaStream_t stream = bw::to_cuda_stream(s);

    const bool vec8_ok =
        (tx->dtype == RAD_BF16 && tdl->dtype == RAD_BF16 && tbs->dtype == RAD_BF16 && to->dtype == RAD_BF16) &&
        (taps == 2 || taps == 4) && (group % 8 == 0) && (H % 8 == 0) &&
        tx->stride[1] == 1 && to->stride[1] == 1 && d_gs == 1 && d_ts == NG &&
        (tx->stride[0] % 8 == 0) && (to->stride[0] % 8 == 0) &&
        (tbs->rank < 2 || (tbs->stride[tbs->rank - 1] == 1 && tbs->stride[tbs->rank - 2] == H)) &&
        ((reinterpret_cast<uintptr_t>(tx->data) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(tbs->data) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(to->data) & 15u) == 0);

    if (vec8_ok) {
        const int64_t vpr = H / 8;
        dim3 grid(static_cast<unsigned>((vpr + 255) / 256), static_cast<unsigned>(T));
        if (taps == 2) {
            bw_dflash_conv_bf16_vec8_kernel<2><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(tx->data), static_cast<const uint16_t*>(tdl->data),
                static_cast<const uint16_t*>(tbs->data), static_cast<uint16_t*>(to->data),
                T, H, group, NG, bsz, tx->stride[0], d_rs, to->stride[0]);
        } else {
            bw_dflash_conv_bf16_vec8_kernel<4><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(tx->data), static_cast<const uint16_t*>(tdl->data),
                static_cast<const uint16_t*>(tbs->data), static_cast<uint16_t*>(to->data),
                T, H, group, NG, bsz, tx->stride[0], d_rs, to->stride[0]);
        }
        return bw::check_cuda(cudaGetLastError());
    }

    const unsigned grid = static_cast<unsigned>((T * H + 255) / 256);
    bw_dflash_conv_kernel<<<grid, 256, 0, stream>>>(
        tx->data, bw::make_view(tx), tdl->data, bw::make_view(tdl),
        tbs->data, bw::make_view(tbs), to->data, bw::make_view(to),
        T, H, taps, group, NG, bsz, d_rs, d_ts, d_gs);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_row_topk(const RadArgs* a, RadStream s) {
    const RadTensor* tx    = rad_arg_in(a, 0);
    const RadTensor* tidx  = rad_arg_in(a, 1);
    const RadTensor* tval  = rad_arg_in(a, 2);
    const RadTensor* pairs = rad_arg_in(a, 3);  /* optional */
    if (!tx || !tidx || !tval) return RAD_E_INVAL;
    const int64_t N    = rad_args_geti_or(a, "N", rad_tensor_lastdim(tx));
    const int64_t R    = rad_args_geti_or(a, "R", 1);
    const int64_t voff = rad_args_geti_or(a, "vocab_off", 0);
    if (N <= 0 || R <= 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(tx, N);
    if (M <= 0 || rad_tensor_numel(tidx) < M * R || rad_tensor_numel(tval) < M * R)
        return RAD_E_SHAPE;
    if (pairs && (pairs->dtype != RAD_F32 || rad_tensor_numel(pairs) < M * R * 2))
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_row_topk");
    constexpr int kT = 256;
    bw_row_topk_kernel<kT><<<static_cast<unsigned>(M), kT, 0, bw::to_cuda_stream(s)>>>(
        tx->data, bw::make_view(tx),
        tidx->data, bw::make_view(tidx),
        tval->data, bw::make_view(tval),
        pairs ? static_cast<float*>(pairs->data) : nullptr,
        M, N, R, voff);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_row_topk_merge(const RadArgs* a, RadStream s) {
    const RadTensor* tg   = rad_arg_in(a, 0);
    const RadTensor* tidx = rad_arg_in(a, 1);
    const RadTensor* tval = rad_arg_in(a, 2);
    if (!tg || !tidx || !tval) return RAD_E_INVAL;
    if (tg->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t R = rad_args_geti_or(a, "R", 1);
    const int64_t W = rad_args_geti_or(a, "world_size", 1);
    if (R <= 0 || W <= 0 || W * R > 128) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(tg) / (W * R * 2);
    if (M <= 0 || rad_tensor_numel(tg) < M * W * R * 2 ||
        rad_tensor_numel(tidx) < M * R || rad_tensor_numel(tval) < M * R)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_row_topk_merge");
    const unsigned grid = static_cast<unsigned>((M + 63) / 64);
    bw_row_topk_merge_kernel<<<grid, 64, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(tg->data),
        tidx->data, bw::make_view(tidx),
        tval->data, bw::make_view(tval),
        M, R, W);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_logit_rerank(const RadArgs* a, RadStream s, bool int8_head) {
    const RadTensor* tx    = rad_arg_in(a, 0);
    const RadTensor* tw    = rad_arg_in(a, 1);
    const RadTensor* tin   = rad_arg_in(a, 2);
    const RadTensor* tidx  = rad_arg_in(a, 3);
    const RadTensor* tval  = rad_arg_in(a, 4);
    const RadTensor* pairs = rad_arg_in(a, 5);  /* optional */
    if (!tx || !tw || !tin || !tidx || !tval) return RAD_E_INVAL;
    if (int8_head && tw->dtype != bw_iqr::BW_DT_I8_LM) return RAD_E_DTYPE;

    const int64_t R    = rad_args_geti_or(a, "R", 1);
    const int64_t K    = rad_args_geti_or(a, "n_embd", 0);
    const int64_t NV   = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t voff = rad_args_geti_or(a, "vocab_off", 0);
    if (R <= 0 || R > 64 || K <= 0 || NV <= 0) return RAD_E_SHAPE;
    if (int8_head && (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(tx, K);
    if (M <= 0 || rad_tensor_numel(tin) < M * R || rad_tensor_numel(tidx) < M * R ||
        rad_tensor_numel(tval) < M * R)
        return RAD_E_SHAPE;
    if (!int8_head && rad_tensor_numel(tw) < NV * K) return RAD_E_SHAPE;
    if (pairs && (pairs->dtype != RAD_F32 || rad_tensor_numel(pairs) < M * R * 2))
        return RAD_E_SHAPE;

    bw::drain_stale_error(int8_head ? "bw_logit_rerank_i8" : "bw_logit_rerank_bf16");
    if (int8_head) {
        bw_logit_rerank_kernel<true><<<static_cast<unsigned>(M), 256, 0, bw::to_cuda_stream(s)>>>(
            tx->data, bw::make_view(tx), tw->data, bw::make_view(tw),
            tin->data, bw::make_view(tin), tidx->data, bw::make_view(tidx),
            tval->data, bw::make_view(tval),
            pairs ? static_cast<float*>(pairs->data) : nullptr,
            M, R, NV, K, voff);
    } else {
        bw_logit_rerank_kernel<false><<<static_cast<unsigned>(M), 256, 0, bw::to_cuda_stream(s)>>>(
            tx->data, bw::make_view(tx), tw->data, bw::make_view(tw),
            tin->data, bw::make_view(tin), tidx->data, bw::make_view(tidx),
            tval->data, bw::make_view(tval),
            pairs ? static_cast<float*>(pairs->data) : nullptr,
            M, R, NV, K, voff);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_logit_rerank_bf16(const RadArgs* a, RadStream s) {
    return bw_launch_logit_rerank(a, s, false);
}

extern "C" int bw_rad_logit_rerank_i8(const RadArgs* a, RadStream s) {
    return bw_launch_logit_rerank(a, s, true);
}

extern "C" int bw_rad_dflash_select(const RadArgs* a, RadStream s) {
    const RadTensor* cand = rad_arg_in(a, 0);
    const RadTensor* un   = rad_arg_in(a, 1);
    const RadTensor* hp   = rad_arg_in(a, 2);  /* optional */
    const RadTensor* anc  = rad_arg_in(a, 3);
    const RadTensor* pred = rad_arg_in(a, 4);
    const RadTensor* succ = rad_arg_in(a, 5);
    const RadTensor* out  = rad_arg_in(a, 6);
    if (!cand || !un || !anc || !pred || !succ || !out) return RAD_E_INVAL;

    const int64_t steps = rad_args_geti_or(a, "steps", 0);
    const int64_t K     = rad_args_geti_or(a, "top_k", 0);
    const int64_t M     = (steps > 0 && K > 0)
                        ? bw::band_rows(rad_tensor_numel(cand) / (steps * K),
                                        rad_args_geti_or(a, "M", 0)) : 0;
    const int64_t R     = rad_args_geti_or(a, "rank", pred->rank >= 2 ? pred->shape[pred->rank - 1] : 0);
    const int64_t nv    = rad_args_geti_or(a, "n_vocab", pred->rank >= 2 ? pred->shape[pred->rank - 2] : 0);
    const int64_t astr  = rad_args_geti_or(a, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || K <= 0 || R <= 0 || nv <= 0 || astr <= 0) return RAD_E_SHAPE;
    if (rad_tensor_numel(un) < M * steps * K) return RAD_E_SHAPE;
    if (rad_tensor_numel(anc) < (M - 1) * astr + 1 || rad_tensor_numel(out) < M * steps)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(pred) < nv * R || rad_tensor_numel(succ) < nv * R) return RAD_E_SHAPE;
    if (hp && rad_tensor_numel(hp) < M * steps * R) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dflash_select");
    bw_dflash_select_kernel<<<static_cast<unsigned>(M), 32, 0, bw::to_cuda_stream(s)>>>(
        cand->data, bw::make_view(cand),
        un->data,   bw::make_view(un),
        hp ? hp->data : nullptr, bw::make_view(hp),
        anc->data,  bw::make_view(anc),
        pred->data, bw::make_view(pred),
        succ->data, bw::make_view(succ),
        out->data,  bw::make_view(out),
        M, steps, K, R, nv, astr);
    return bw::check_cuda(cudaGetLastError());
}
