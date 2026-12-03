/* lq_tcq_gpu.cu -- GPTQ over a trellis grid on NVIDIA CUDA GPUs (Blackwell sm_120+). See lq_gpu.h.
 *
 * One CTA (thread block) is one run of tcq_rows rows, and takes a column range in order as the
 * host loop does (lq_gptq.cpp, gptq_quantise_tcq): for each column the seam window's free Viterbi,
 * the tail-biting search from and to its state, the codes, the decoded values, the errors and
 * their feedback into the block's later columns. A second kernel applies the block's errors to
 * the columns after it (gptq_tail's arithmetic). When u == nullptr (uncalibrated RTN), columns are
 * independent and a single 2D grid (runs x col_tiles) saturates all SMs.
 *
 * Zero-spill Viterbi formulation: instead of materializing float cost[E] (which exceeds sm_120's
 * 64 regs/thread ceiling at TH=1024, E=64 for L=16), each step fuses the prior row's
 * c = d*d + prev_bl[st >> KB] on the fly inside the min-reduction, holding only running scalar
 * (b, bt). For tcq_code=mad and mad16, state LUT values are computed on the fly with sm_120
 * __dp4a instructions (zero LUT register pressure and zero global LUT traffic).
 *
 * Compiled with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true to match libquant's
 * host -ffp-contract=off -fno-fast-math numerics bit for bit.
 */
#include "lq_gpu.h"
#include "lq_gptq.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace lq {

namespace {

std::vector<int>& devices() {
    static std::vector<int> d;
    return d;
}

inline void set_why(std::string* why, const std::string& msg) {
    if (why) *why = msg;
}

/* tcq_viterbi's cost of a state no path may start in. */
constexpr float kUnreached = 3.0e38f;
constexpr int   kWarpSize = 32;

/* Everything one block launch reads, for the device's rows [0, nl). */
struct TcqArgs {
    float*         w;          /* [nl, K] the weight as the loop has left it */
    uint8_t*       codes;      /* [nl, K] k-bit codes (k <= 7 fits in uint8_t) */
    float*         err;        /* [nl, 128] this block's errors, or null without a Hessian */
    const float*   u;          /* [K, K] the factor, or null */
    const float*   lut;        /* [2^L] the states' values (used when MAD == 0) */
    const float*   s;          /* [nl] or [nb, nl] the scale each row's values take */
    const float*   rt;         /* [nl] or [nb, nl] tcq_rb's ratio, or null */
    uint8_t*       back;       /* per CTA, [T, Q] each group's cheapest predecessor */
    int64_t        K, nl, b0, b1, col_step, s_stride;
    uint32_t       mad_a, mad_b;
    int            T;
};

/* Exact SMEM footprint (bytes) for a CTA running tcq_block. */
inline size_t tcq_smem_bytes(int nb_bufs, int Q, int T, bool hr, bool has_u) {
    const size_t floats = (size_t)nb_bufs * (size_t)Q +
                          (size_t)(3 + (hr ? 1 : 0) + (has_u ? 1 : 0)) * (size_t)T +
                          64u + (has_u ? 128u : 0u);
    return floats * sizeof(float);
}

/* (cost, state) a is cheaper than b: the lower cost, a NaN above every number, then the lower
 * state. A total order, so any reduction order finds tcq_viterbi's state. */
__device__ __forceinline__ bool cheaper(float ac, int ai, float bc, int bi) {
    const bool an = ac != ac, bn = bc != bc;
    if (an != bn) return bn;
    if (an) return ai < bi;
    return ac < bc || (ac == bc && ai < bi);
}

/* MAD == 0: arbitrary a.lut (non-fused rb_round when HR).
 * MAD == 1: tcq_code=mad via signed __dp4a (fused rb_round when HR, matching g.tcq_mad == true).
 * MAD == 2: tcq_code=mad16 via unsigned __dp4a (non-fused rb_round when HR, g.tcq_mad == false). */
template <int MAD>
__device__ __forceinline__ float lut_eval_hash(uint32_t h_acc, int st, const float* __restrict__ lut) {
    if constexpr (MAD == 1) {
        return (float)__dp4a((int)(h_acc & 0x3F3F3F3Fu), 0x01010101, -126);
    } else if constexpr (MAD == 2) {
        return (float)((int)__dp4a(h_acc, 0x01010101u, 0u) - 510);
    } else {
        return __ldg(&lut[st]);
    }
}

template <int MAD>
__device__ __forceinline__ float lut_eval_st(int st, uint32_t mad_a, uint32_t mad_b,
                                             const float* __restrict__ lut) {
    if constexpr (MAD == 1) {
        const uint32_t h = ((uint32_t)st * mad_a + mad_b) & 0x3F3F3F3Fu;
        return (float)__dp4a((int)h, 0x01010101, -126);
    } else if constexpr (MAD == 2) {
        const uint32_t h = (uint32_t)st * mad_a + mad_b;
        return (float)((int)__dp4a(h, 0x01010101u, 0u) - 510);
    } else {
        return __ldg(&lut[st]);
    }
}

/* One run's column range for 2^L states and KB-bit codes: M groups a thread, SH lanes a group,
 * MAD code mode, HR tcq_rb, NB cost buffers in SMEM (2: single barrier per step; 1: fallback for
 * GPUs with < 76 KB SMEM when Q = 8192). */
template <int L, int KB, int M, int SH, int MAD, bool HR, int NB = 2>
__global__ void __launch_bounds__((1 << (L - KB)) * SH / M) tcq_block(TcqArgs a) {
    constexpr int B = 1 << KB, Q = 1 << (L - KB), TH = Q * SH / M, BT = B / SH;
    constexpr int G = TH / SH;
    static_assert(SH >= 1 && SH <= kWarpSize && (SH & (SH - 1)) == 0,
                  "SH must be a power of 2 <= 32 so all sharing lanes stay in one warp");
    static_assert(TH >= kWarpSize && TH <= 1024 && TH % kWarpSize == 0,
                  "TH must be a positive multiple of warpSize (32) up to 1024");
    static_assert(TH / kWarpSize <= 32, "redc/redi hold at most 32 warp partials");
    static_assert(NB == 1 || NB == 2, "NB must be 1 or 2");
    constexpr bool split = G % B == 0 && Q % B == 0;

    extern __shared__ float smem[];
    const int j = (int)threadIdx.x, gj = j / SH, hj = j % SH;
    const int64_t K = a.K;
    const bool has_u = a.u != nullptr;

    float* bestl = smem;                          /* [NB][Q] */
    float* xs = bestl + NB * Q;                   /* [T] */
    float* ss = xs + a.T;                         /* [T] */
    int* path = (int*)(ss + a.T);                 /* [T] */
    float* redc = (float*)(path + a.T);           /* [32] */
    int* redi = (int*)(redc + 32);                /* [32] */
    float* tail_s = (float*)(redi + 32);
    float* rs = HR ? tail_s : nullptr;            /* [T] if HR */
    if constexpr (HR) tail_s += a.T;
    float* es = has_u ? tail_s : nullptr;         /* [T] if has_u */
    float* ur_s = has_u ? (tail_s + a.T) : nullptr; /* [128] if has_u */

    const int64_t n0 = (int64_t)blockIdx.x * a.T;
    const int n = (int)(a.nl - n0 < a.T ? a.nl - n0 : a.T);
    const size_t cta_idx = (size_t)blockIdx.y * (size_t)gridDim.x + (size_t)blockIdx.x;
    uint8_t* back = a.back + cta_idx * (size_t)a.T * (size_t)Q;
    constexpr int c = (L + KB - 1) / KB;
    const int h = 8 * c < n / 2 ? 8 * c : n / 2;

    const int64_t col_start = a.b0 + (int64_t)blockIdx.y * a.col_step;
    const int64_t col_end = col_start + a.col_step < a.b1 ? col_start + a.col_step : a.b1;
    if (col_start >= col_end) return;

    const uint32_t h_step = (uint32_t)Q * a.mad_a;
    const uint32_t h_base0 = (uint32_t)(gj + hj * BT * Q) * a.mad_a + a.mad_b;
    const uint32_t h_mstep = (uint32_t)G * a.mad_a;

    auto group_of = [&](int st, int m, int tt) {
        if constexpr (split)
            return (gj >> KB) + hj * BT * (Q / B) + (m * G + tt * Q) / B;
        else
            return st >> KB;
    };

    /* A state's value in row r: s * v, or under tcq_rb (when rt >= 0.0f, matching CPU
     * lq_grid.cpp:1061) s * rb_round(v, rt, MAD == 1). */
    auto scale_val = [&](float v, float s, float rt) {
        if constexpr (HR) {
            if (rt >= 0.0f) {
                if constexpr (MAD == 1)
                    return s * (__fmaf_rn(v, rt, 12582912.0f) - 12582912.0f);
                else
                    return s * rintf(v * rt);
            }
        }
        return s * v;
    };

    int buf = 0;

    /* Fused zero-spill step: reduces row `prev_row`'s costs across each group's 2^KB predecessors
     * directly on the fly (never storing float cost[E]) into SMEM `bestl` and global `from`. */
    auto step_fused = [&](bool is_first, int prev_row, int start, uint8_t* from) {
        const float x = xs[prev_row], s = ss[prev_row], rt = HR ? rs[prev_row] : 0.0f;
        const float* prev_bl = bestl + (NB == 2 ? (buf ^ 1) : 0) * Q;
        float* cur_bl = bestl + (NB == 2 ? buf : 0) * Q;
        const int start_q = start & (Q - 1);
        float b_save[NB == 1 ? M : 1];

        uint32_t h_m = h_base0;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int gq = gj + m * G;
            float b = (SH == 1 || hj == 0) ? 0.0f : __int_as_float(0x7f800000);
            int bt = (SH == 1 || hj == 0) ? 0 : -1;
            uint32_t h_acc = h_m;
            int st = gq + hj * BT * Q;
#pragma unroll
            for (int tt = 0; tt < BT; ++tt) {
                const float v = lut_eval_hash<MAD>(h_acc, st, a.lut);
                const float d = x - scale_val(v, s, rt);
                const int grp = group_of(st, m, tt);
                const float cval = is_first
                    ? ((start < 0 || grp == start_q) ? (d * d) : kUnreached)
                    : (d * d + prev_bl[grp]);
                if (tt == 0 && (SH == 1 || hj == 0)) {
                    b = cval;
                    bt = 0;
                } else {
                    const bool lt = cval < b;
                    b = lt ? cval : b;
                    bt = lt ? (hj * BT + tt) : bt;
                }
                h_acc += h_step;
                st += Q;
            }
            h_m += h_mstep;

            if constexpr (SH > 1) {
#pragma unroll
                for (int o = 1; o < SH; o <<= 1) {
                    const float ob = __shfl_xor_sync(0xffffffffu, b, o);
                    const int obt = __shfl_xor_sync(0xffffffffu, bt, o);
                    const bool hi = (j & o) != 0;
                    const float lb = hi ? ob : b, hb = hi ? b : ob;
                    const int lt = hi ? obt : bt, ht = hi ? bt : obt;
                    b = hb < lb ? hb : lb;
                    bt = hb < lb ? ht : lt;
                }
            }
            if (SH == 1 || hj == 0) {
                if constexpr (NB == 2) cur_bl[gq] = b;
                else b_save[m] = b;
                from[gq] = (uint8_t)bt;
            }
        }
        if constexpr (NB == 1) {
            __syncthreads();
            if (SH == 1 || hj == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) bestl[gj + m * G] = b_save[m];
            }
        }
        __syncthreads();
        if constexpr (NB == 2) buf ^= 1;
    };

    auto prev_st = [&](int st, int r) {
        const int q = st >> KB;
        return q + (int)back[(size_t)r * Q + q] * Q;
    };

    for (int64_t i = col_start; i < col_end; ++i) {
        const float* s_col = a.s + (i >> 7) * a.s_stride;
        const float* rt_col = HR ? (a.rt + (i >> 7) * a.s_stride) : nullptr;
        for (int r = j; r < n; r += TH) {
            xs[r] = a.w[(n0 + r) * K + i];
            ss[r] = s_col[n0 + r];
            if constexpr (HR) rs[r] = rt_col[n0 + r];
        }
        __syncthreads();

        /* The seam: best free path over the run's last h rows then its first h (grid_tcq_run). */
        buf = 0;
        for (int ii = 1; ii < 2 * h; ++ii) {
            const int prev_ii = ii - 1;
            const int prev_row = prev_ii < h ? (n - h + prev_ii) : (prev_ii - h);
            step_fused(ii == 1, prev_row, -1, back + (size_t)ii * Q);
        }
        /* Final row of seam window (ii = 2*h - 1 -> run row h - 1): evaluate costs on the fly
         * and reduce (cost, state) across the CTA with exact first-on-tie and nan0 semantics. */
        {
            const int last_row = h - 1;
            const float x = xs[last_row], s = ss[last_row], rt = HR ? rs[last_row] : 0.0f;
            const float* last_bl = bestl + (NB == 2 ? (buf ^ 1) : 0) * Q;
            float bc = 0.0f;
            int bi = 0;
            bool nan0 = false;
            uint32_t h_m = h_base0;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int gq = gj + m * G;
                uint32_t h_acc = h_m;
                int st = gq + hj * BT * Q;
#pragma unroll
                for (int tt = 0; tt < BT; ++tt) {
                    const float v = lut_eval_hash<MAD>(h_acc, st, a.lut);
                    const float d = x - scale_val(v, s, rt);
                    const float cval = d * d + last_bl[group_of(st, m, tt)];
                    if (m == 0 && tt == 0) {
                        bc = cval;
                        bi = st;
                        if (j == 0) nan0 = (cval != cval);
                    } else if (cheaper(cval, st, bc, bi)) {
                        bc = cval;
                        bi = st;
                    }
                    h_acc += h_step;
                    st += Q;
                }
                h_m += h_mstep;
            }
#pragma unroll
            for (int o = kWarpSize / 2; o > 0; o >>= 1) {
                const float oc = __shfl_xor_sync(0xffffffffu, bc, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (cheaper(oc, oi, bc, bi)) { bc = oc; bi = oi; }
            }
            if ((j & (kWarpSize - 1)) == 0) {
                redc[j / kWarpSize] = bc;
                redi[j / kWarpSize] = bi;
            }
            __syncthreads();
            if (j == 0) {
                for (int wv = 1; wv < TH / kWarpSize; ++wv)
                    if (cheaper(redc[wv], redi[wv], bc, bi)) { bc = redc[wv]; bi = redi[wv]; }
                int st = nan0 ? 0 : bi;
                for (int r = 2 * h - 1; r >= h; --r) st = prev_st(st, r);
                path[0] = st;
            }
            __syncthreads();
        }
        const int seam = path[0];
        __syncthreads();

        /* The run, from and to the seam's state. Row n-1's costs are unused since end == seam. */
        buf = 0;
        for (int r = 1; r < n; ++r) {
            step_fused(r == 1, r - 1, seam, back + (size_t)r * Q);
        }
        if (j == 0) {
            int st = seam;
            path[n - 1] = st;
            for (int r = n - 1; r > 0; --r) {
                st = prev_st(st, r);
                path[r - 1] = st;
            }
        }
        __syncthreads();

        for (int r = j; r < n; r += TH) {
            const int st = path[r];
            const float v = lut_eval_st<MAD>(st, a.mad_a, a.mad_b, a.lut);
            float qv = v;
            if constexpr (HR) {
                if constexpr (MAD == 1)
                    qv = __fmaf_rn(v, rs[r], 12582912.0f) - 12582912.0f;
                else
                    qv = rintf(v * rs[r]);
            }
            const float dq = qv * ss[r];
            a.codes[(n0 + r) * K + i] = (uint8_t)(st & (B - 1));
            a.w[(n0 + r) * K + i] = dq;
            if (has_u) {
                const float e = __fdiv_rn(xs[r] - dq, a.u[i * K + i]);
                a.err[(n0 + r) * 128 + (i - a.b0)] = e;
                es[r] = e;
            }
        }
        __syncthreads();
        if (has_u && i + 1 < col_end) {
            const int cols = (int)(col_end - i - 1);
            const float* ur_g = a.u + i * K + i + 1;
            for (int cc = j; cc < cols; cc += TH) ur_s[cc] = __ldg(&ur_g[cc]);
            __syncthreads();
            const int warp_id = j / kWarpSize;
            const int lane_id = j & (kWarpSize - 1);
            const int nwarps = TH / kWarpSize;
            for (int r = warp_id; r < n; r += nwarps) {
                const float er = es[r];
                float* wr = a.w + (n0 + r) * K + i + 1;
                for (int cc = lane_id; cc < cols; cc += kWarpSize) {
                    wr[cc] = wr[cc] - er * ur_s[cc];
                }
            }
            __syncthreads();
        }
    }
}

/* gptq_tail on the card: w[r][j] -= e[r][t] * u[b0 + t][j] for t < nb, j over [j0, j1), each
 * element's terms one at a time in ascending t, a product then a subtraction.
 * Rows map to blockIdx.x (up to 2^31-1 blocks) and columns map to blockIdx.y (up to 65535*256). */
constexpr int kTailRows = 32, kTailCols = 256;
__global__ void __launch_bounds__(kTailCols) tcq_tail(float* __restrict__ w,
                                                      const float* __restrict__ err,
                                                      const float* __restrict__ u,
                                                      int64_t K, int64_t nl, int64_t j0, int64_t j1,
                                                      int64_t b0, int nb) {
    __shared__ float e[kTailRows][128];
    const int64_t r0 = (int64_t)blockIdx.x * kTailRows;
    const int rows = (int)(nl - r0 < kTailRows ? nl - r0 : kTailRows);
    for (int x = (int)threadIdx.x; x < kTailRows * 128; x += kTailCols) {
        const int r = x / 128, t = x % 128;
        e[r][t] = r < rows && t < nb ? err[(r0 + r) * 128 + t] : 0.0f;
    }
    __syncthreads();
    const int64_t jj = j0 + (int64_t)blockIdx.y * kTailCols + threadIdx.x;
    if (jj >= j1) return;
    float acc[kTailRows];
#pragma unroll
    for (int r = 0; r < kTailRows; ++r) acc[r] = r < rows ? w[(r0 + r) * K + jj] : 0.0f;
    for (int t = 0; t < nb; ++t) {
        const float ut = __ldg(&u[(b0 + t) * K + jj]);
#pragma unroll
        for (int r = 0; r < kTailRows; ++r) acc[r] = acc[r] - e[r][t] * ut;
    }
#pragma unroll
    for (int r = 0; r < kTailRows; ++r)
        if (r < rows) w[(r0 + r) * K + jj] = acc[r];
}

/* Vectorized float4 tail for 4-aligned (j0, j1, K): 128-bit LDG/STG with identical ascending-t
 * subtraction order under --fmad=false. kTailVecRows=16 keeps register usage ~80 regs/thread. */
constexpr int kTailVecRows = 16, kTailVecCols = 256;
__global__ void __launch_bounds__(kTailVecCols) tcq_tail_vec4(float* __restrict__ w,
                                                              const float* __restrict__ err,
                                                              const float* __restrict__ u,
                                                              int64_t K, int64_t nl,
                                                              int64_t j0, int64_t j1,
                                                              int64_t b0, int nb) {
    __shared__ float e[kTailVecRows][128];
    const int64_t r0 = (int64_t)blockIdx.x * kTailVecRows;
    const int rows = (int)(nl - r0 < kTailVecRows ? nl - r0 : kTailVecRows);
    for (int x = (int)threadIdx.x; x < kTailVecRows * 128; x += kTailVecCols) {
        const int r = x / 128, t = x % 128;
        e[r][t] = r < rows && t < nb ? err[(r0 + r) * 128 + t] : 0.0f;
    }
    __syncthreads();
    const int64_t jj4 = (j0 >> 2) + (int64_t)blockIdx.y * kTailVecCols + threadIdx.x;
    if (jj4 >= (j1 >> 2)) return;
    const int64_t K4 = K >> 2;
    float4* w4 = reinterpret_cast<float4*>(w);
    const float4* u4 = reinterpret_cast<const float4*>(u);
    float4 acc[kTailVecRows];
#pragma unroll
    for (int r = 0; r < kTailVecRows; ++r)
        acc[r] = r < rows ? w4[(r0 + r) * K4 + jj4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = 0; t < nb; ++t) {
        const float4 ut = __ldg(&u4[(b0 + t) * K4 + jj4]);
#pragma unroll
        for (int r = 0; r < kTailVecRows; ++r) {
            const float er = e[r][t];
            acc[r].x = acc[r].x - er * ut.x;
            acc[r].y = acc[r].y - er * ut.y;
            acc[r].z = acc[r].z - er * ut.z;
            acc[r].w = acc[r].w - er * ut.w;
        }
    }
#pragma unroll
    for (int r = 0; r < kTailVecRows; ++r)
        if (r < rows) w4[(r0 + r) * K4 + jj4] = acc[r];
}

using BlockKernel = void (*)(TcqArgs);

/* The forms built for CUDA (all have TH a multiple of 32 and SH <= 32).
 * Each form supplies NB=2 (1 barrier/step; Q=8192 uses Blackwell's 99 KB opt-in SMEM) and for
 * Q=8192 also an NB=1 fallback for cards with < 76 KB SMEM.
 * mad_mode: 0 = arbitrary LUT (__ldg), 1 = tcq_code=mad (__dp4a), 2 = tcq_code=mad16 (u__dp4a). */
struct Form {
    int L, k, threads;
    BlockKernel nb2[3][2];
    BlockKernel nb1[3][2];
};

#define LQ_PAIR(l, kb, m, sh, mad, nb) \
    { tcq_block<l, kb, m, sh, mad, false, nb>, tcq_block<l, kb, m, sh, mad, true, nb> }
#define LQ_NULL_PAIR { nullptr, nullptr }

#define LQ_FORM(l, kb, m, sh)                                                                    \
    { l, kb, (1 << (l - kb)) * sh / m,                                                           \
      { LQ_PAIR(l, kb, m, sh, 0, 2), LQ_PAIR(l, kb, m, sh, 1, 2), LQ_NULL_PAIR },               \
      { LQ_NULL_PAIR, LQ_NULL_PAIR, LQ_NULL_PAIR } }

#define LQ_FORM_W(l, kb, m, sh)                                                                  \
    { l, kb, (1 << (l - kb)) * sh / m,                                                           \
      { LQ_PAIR(l, kb, m, sh, 0, 2), LQ_PAIR(l, kb, m, sh, 1, 2), LQ_PAIR(l, kb, m, sh, 2, 2) },\
      { LQ_NULL_PAIR, LQ_NULL_PAIR, LQ_NULL_PAIR } }

#define LQ_FORM_Q8K(l, kb, m, sh)                                                                \
    { l, kb, (1 << (l - kb)) * sh / m,                                                           \
      { LQ_PAIR(l, kb, m, sh, 0, 2), LQ_PAIR(l, kb, m, sh, 1, 2), LQ_PAIR(l, kb, m, sh, 2, 2) },\
      { LQ_PAIR(l, kb, m, sh, 0, 1), LQ_PAIR(l, kb, m, sh, 1, 1), LQ_PAIR(l, kb, m, sh, 2, 1) } }

const Form kForms[] = {
    LQ_FORM(10, 2, 1, 1), LQ_FORM(10, 3, 2, 1), LQ_FORM(10, 4, 1, 1), LQ_FORM(10, 5, 1, 1),
    LQ_FORM(12, 2, 4, 1), LQ_FORM(12, 3, 2, 1), LQ_FORM(12, 4, 1, 1), LQ_FORM(12, 5, 1, 1),
    LQ_FORM(12, 6, 1, 2), LQ_FORM(12, 7, 1, 8),
    LQ_FORM(14, 2, 8, 1), LQ_FORM(14, 3, 4, 1), LQ_FORM(14, 4, 2, 1), LQ_FORM(14, 5, 1, 1),
    LQ_FORM(14, 6, 1, 2), LQ_FORM(14, 7, 1, 2),
    /* 2^15 and 2^16 states: Q=8192 uses NB=2 on sm_120 (99 KB opt-in SMEM) with NB=1 fallback. */
    LQ_FORM_Q8K(15, 2, 8, 1), LQ_FORM_Q8K(16, 3, 8, 1),
    LQ_FORM_W(16, 4, 4, 1),   LQ_FORM_W(16, 5, 2, 1),
    LQ_FORM_W(16, 6, 1, 1),   LQ_FORM_W(16, 7, 1, 2),
};
#undef LQ_PAIR
#undef LQ_NULL_PAIR
#undef LQ_FORM
#undef LQ_FORM_W
#undef LQ_FORM_Q8K

const Form* pick_form(int L, int k) {
    for (const Form& f : kForms)
        if (f.L == L && f.k == k) return &f;
    return nullptr;
}

std::string cuda_fail(const char* what, cudaError_t e) {
    return std::string(what) + ": " + cudaGetErrorString(e);
}

#define LQ_CUDA(x)                                                                                \
    do {                                                                                          \
        const cudaError_t e_ = (x);                                                               \
        if (e_ != cudaSuccess) {                                                                  \
            (void)cudaGetLastError();                                                             \
            set_why(why, cuda_fail(#x, e_));                                                      \
            return RAD_E_DEVICE;                                                                  \
        }                                                                                         \
    } while (0)

/* RAII guard that restores the calling thread's CUDA device on scope exit. */
struct DeviceGuard {
    int prev = -1;
    bool restore = false;
    explicit DeviceGuard(int target) {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            restore = (prev != target);
        } else {
            (void)cudaGetLastError();
            prev = -1;
        }
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    ~DeviceGuard() {
        if (restore && prev >= 0) {
            if (cudaSetDevice(prev) != cudaSuccess) (void)cudaGetLastError();
        }
    }
};

/* A device allocation freed with its scope. */
template <typename T>
struct DevBuf {
    T* p = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p && cudaFree(p) != cudaSuccess) (void)cudaGetLastError();
    }
    cudaError_t alloc(size_t n) { return cudaMalloc((void**)&p, n * sizeof(T) + (n ? 0 : 1)); }
};

/* Page-locked host memory freed with its scope. */
template <typename T>
struct HostBuf {
    T* p = nullptr;
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    ~HostBuf() {
        if (p && cudaFreeHost(p) != cudaSuccess) (void)cudaGetLastError();
    }
    cudaError_t alloc(size_t n) {
        return cudaHostAlloc((void**)&p, n * sizeof(T) + (n ? 0 : 1), cudaHostAllocDefault);
    }
};

/* Streams and events: declared AFTER DevBuf/HostBuf so ~Streams() always drains all async GPU
 * work BEFORE any device or pinned host buffer is freed, even on early error exits. */
struct Streams {
    cudaStream_t s0 = nullptr, s1 = nullptr;
    cudaEvent_t  next = nullptr, down = nullptr, rest = nullptr;
    cudaEvent_t  b_ev[2] = { nullptr, nullptr };
    ~Streams() {
        if (s0 && cudaStreamSynchronize(s0) != cudaSuccess) (void)cudaGetLastError();
        if (s1 && cudaStreamSynchronize(s1) != cudaSuccess) (void)cudaGetLastError();
        for (cudaEvent_t e : { next, down, rest, b_ev[0], b_ev[1] })
            if (e && cudaEventDestroy(e) != cudaSuccess) (void)cudaGetLastError();
        for (cudaStream_t s : { s0, s1 })
            if (s && cudaStreamDestroy(s) != cudaSuccess) (void)cudaGetLastError();
    }
};

/* Double-buffered pinned bounce copy (2 x 16 MiB) overlapping PCIe DMA with host memcpy. */
constexpr size_t kBounceHalf = (size_t)16 << 20;
constexpr size_t kBounceTotal = kBounceHalf * 2;

cudaError_t bounce_upload(void* dst, const void* src, size_t bytes, uint8_t* bounce,
                          cudaStream_t s, cudaEvent_t ev[2]) {
    int slot = 0;
    bool used[2] = { false, false };
    for (size_t off = 0; off < bytes; off += kBounceHalf) {
        if (used[slot]) {
            cudaError_t e = cudaEventSynchronize(ev[slot]);
            if (e != cudaSuccess) return e;
        }
        const size_t n = std::min(kBounceHalf, bytes - off);
        uint8_t* buf = bounce + (size_t)slot * kBounceHalf;
        std::memcpy(buf, (const uint8_t*)src + off, n);
        cudaError_t e = cudaMemcpyAsync((uint8_t*)dst + off, buf, n, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaEventRecord(ev[slot], s);
        if (e != cudaSuccess) return e;
        used[slot] = true;
        slot ^= 1;
    }
    return cudaStreamSynchronize(s);
}

cudaError_t bounce_download(void* dst, const void* src, size_t bytes, uint8_t* bounce,
                            cudaStream_t s, cudaEvent_t ev[2]) {
    if (bytes == 0) return cudaSuccess;
    size_t prev_off = 0, prev_n = 0;
    int prev_slot = 0;
    bool has_prev = false;
    int slot = 0;
    for (size_t off = 0; off < bytes; off += kBounceHalf) {
        const size_t n = std::min(kBounceHalf, bytes - off);
        uint8_t* buf = bounce + (size_t)slot * kBounceHalf;
        cudaError_t e = cudaMemcpyAsync(buf, (const uint8_t*)src + off, n, cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaEventRecord(ev[slot], s);
        if (e != cudaSuccess) return e;
        if (has_prev) {
            e = cudaEventSynchronize(ev[prev_slot]);
            if (e != cudaSuccess) return e;
            std::memcpy((uint8_t*)dst + prev_off, bounce + (size_t)prev_slot * kBounceHalf, prev_n);
        }
        prev_off = off;
        prev_n = n;
        prev_slot = slot;
        has_prev = true;
        slot ^= 1;
    }
    if (has_prev) {
        cudaError_t e = cudaEventSynchronize(ev[prev_slot]);
        if (e != cudaSuccess) return e;
        std::memcpy((uint8_t*)dst + prev_off, bounce + (size_t)prev_slot * kBounceHalf, prev_n);
    }
    return cudaSuccess;
}

/* Download uint8_t device codes and widen to int32_t on the host while overlapping DMA. */
cudaError_t bounce_download_codes(int32_t* dst, const uint8_t* src, size_t count, uint8_t* bounce,
                                  cudaStream_t s, cudaEvent_t ev[2]) {
    if (count == 0) return cudaSuccess;
    auto widen = [](int32_t* out, const uint8_t* in, size_t n) {
        for (size_t i = 0; i < n; ++i) out[i] = (int32_t)in[i];
    };
    size_t prev_off = 0, prev_n = 0;
    int prev_slot = 0;
    bool has_prev = false;
    int slot = 0;
    for (size_t off = 0; off < count; off += kBounceHalf) {
        const size_t n = std::min(kBounceHalf, count - off);
        uint8_t* buf = bounce + (size_t)slot * kBounceHalf;
        cudaError_t e = cudaMemcpyAsync(buf, src + off, n, cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaEventRecord(ev[slot], s);
        if (e != cudaSuccess) return e;
        if (has_prev) {
            e = cudaEventSynchronize(ev[prev_slot]);
            if (e != cudaSuccess) return e;
            widen(dst + prev_off, bounce + (size_t)prev_slot * kBounceHalf, prev_n);
        }
        prev_off = off;
        prev_n = n;
        prev_slot = slot;
        has_prev = true;
        slot ^= 1;
    }
    if (has_prev) {
        cudaError_t e = cudaEventSynchronize(ev[prev_slot]);
        if (e != cudaSuccess) return e;
        widen(dst + prev_off, bounce + (size_t)prev_slot * kBounceHalf, prev_n);
    }
    return cudaSuccess;
}

/* Monotonically configure opt-in dynamic SMEM for (dev, fn), accounting for static SMEM.
 * Never shrinks the ceiling so concurrent host threads on the same card cannot TOCTOU-race. */
int configure_dynamic_smem(int dev, const void* fn, size_t req_smem, size_t* out_max_dyn,
                           std::string* why) {
    cudaFuncAttributes attr{};
    LQ_CUDA(cudaFuncGetAttributes(&attr, fn));
    int max_default = 0, max_optin = 0;
    LQ_CUDA(cudaDeviceGetAttribute(&max_default, cudaDevAttrMaxSharedMemoryPerBlock, dev));
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess ||
        max_optin < max_default) {
        (void)cudaGetLastError();
        max_optin = max_default;
    }
    const size_t static_smem = (size_t)attr.sharedSizeBytes;
    const size_t max_dyn_default = (size_t)max_default > static_smem ? (size_t)max_default - static_smem : 0;
    const size_t max_dyn_optin = (size_t)max_optin > static_smem ? (size_t)max_optin - static_smem : 0;
    if (out_max_dyn) *out_max_dyn = max_dyn_optin;
    if (req_smem > max_dyn_optin) return RAD_E_UNSUPPORTED;
    if (req_smem <= max_dyn_default) return RAD_OK;

    static std::mutex mu;
    static std::map<std::pair<int, const void*>, size_t> raised;
    std::lock_guard<std::mutex> lk(mu);
    auto& cur = raised[{ dev, fn }];
    if (cur < req_smem) {
        /* Raise once to max_dyn_optin so later calls with larger tcq_rows never race or re-set. */
        LQ_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)max_dyn_optin));
        cur = max_dyn_optin;
    }
    return RAD_OK;
}

/* Per-device concurrent VRAM budget tracker so simultaneous worker threads on the same card
 * (small trellis jobs or concurrent large weights) do not all size against the same freev and
 * over-commit VRAM into fatal cudaErrorMemoryAllocation. */
struct VramTracker {
    std::mutex mu;
    std::map<int, int64_t> reserved;
    static VramTracker& instance() {
        static VramTracker t;
        return t;
    }
};

struct VramGuard {
    int dev = -1;
    int64_t bytes = 0;
    VramGuard() = default;
    VramGuard(int d, int64_t b) : dev(d), bytes(b) {}
    VramGuard(const VramGuard&) = delete;
    VramGuard& operator=(const VramGuard&) = delete;
    ~VramGuard() { release(); }
    void release() {
        if (dev >= 0 && bytes > 0) {
            auto& vt = VramTracker::instance();
            std::lock_guard<std::mutex> lk(vt.mu);
            auto it = vt.reserved.find(dev);
            if (it != vt.reserved.end()) {
                it->second = std::max<int64_t>(0, it->second - bytes);
            }
            bytes = 0;
        }
    }
};

/* Launch tcq_tail or tcq_tail_vec4 via cudaLaunchKernel (avoids stale cudaGetLastError bleed). */
cudaError_t launch_tail(float* w, const float* err, const float* u, int64_t K, int64_t nl,
                        int64_t j0, int64_t j1, int64_t b0, int nb, cudaStream_t stream) {
    if (j0 >= j1 || nl <= 0 || nb <= 0) return cudaSuccess;
    const bool vec4 = ((j0 & 3) == 0) && ((j1 & 3) == 0) && ((K & 3) == 0);
    void* args[] = { &w, &err, &u, &K, &nl, &j0, &j1, &b0, &nb };
    if (vec4) {
        const int64_t cols4 = (j1 - j0) >> 2;
        const dim3 grid((unsigned)((nl + kTailVecRows - 1) / kTailVecRows),
                        (unsigned)((cols4 + kTailVecCols - 1) / kTailVecCols));
        return cudaLaunchKernel((const void*)tcq_tail_vec4, grid, dim3(kTailVecCols), args, 0,
                                stream);
    }
    const dim3 grid((unsigned)((nl + kTailRows - 1) / kTailRows),
                    (unsigned)((j1 - j0 + kTailCols - 1) / kTailCols));
    return cudaLaunchKernel((const void*)tcq_tail, grid, dim3(kTailCols), args, 0, stream);
}

/* Rows [ra, rb) of the weight on card `dev`: ra and rb are multiples of tcq_rows (rb may be N). */
int run_rows(const Grid& g, const Form& f, float* w, int32_t* codes, Scales& scales, int64_t ra,
             int64_t rb, int64_t K, const float* u, bool dynamic, int dev, std::string* why) {
    DeviceGuard dguard(dev);
    LQ_CUDA(cudaSetDevice(dev));
    const int T = (int)g.tcq_rows, L = g.tcq_L, k = g.tcq_k;
    const int Q = 1 << (L - k), TH = f.threads;
    int lanes = 0, sm_count = 0;
    LQ_CUDA(cudaDeviceGetAttribute(&lanes, cudaDevAttrWarpSize, dev));
    LQ_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    if (lanes != kWarpSize || TH % lanes) {
        set_why(why, "tcq=" + std::to_string(L) + " with " + std::to_string(k) +
                         "-bit codes is " + std::to_string(TH) +
                         " threads a run, not whole warps of " + std::to_string(lanes));
        return RAD_E_UNSUPPORTED;
    }
    const int64_t nl = rb - ra, runs = (nl + T - 1) / T, nb = (K + 127) / 128;
    if (nl <= 0 || runs <= 0) return RAD_OK;

    const int mad_mode = g.tcq_mad ? 1 : (g.tcq_wide ? 2 : 0);
    const int hr_idx = g.tcq_rb ? 1 : 0;
    const bool has_u = u != nullptr;

    /* Prefer NB=2 (1 barrier/step); fall back to NB=1 for Q=8192 if the card's SMEM < smem_nb2. */
    const void* kernel_fn = (const void*)f.nb2[mad_mode][hr_idx];
    if (!kernel_fn) {
        set_why(why, "the card has no trellis kernel for tcq=" + std::to_string(L) + " k=" +
                         std::to_string(k) + " mad_mode=" + std::to_string(mad_mode));
        return RAD_E_UNSUPPORTED;
    }
    int chosen_nb = 2;
    size_t smem = tcq_smem_bytes(2, Q, T, g.tcq_rb != 0, has_u);
    size_t max_dyn = 0;
    int sm_rc = configure_dynamic_smem(dev, kernel_fn, smem, &max_dyn, why);
    if (sm_rc == RAD_E_UNSUPPORTED && f.nb1[mad_mode][hr_idx]) {
        chosen_nb = 1;
        kernel_fn = (const void*)f.nb1[mad_mode][hr_idx];
        smem = tcq_smem_bytes(1, Q, T, g.tcq_rb != 0, has_u);
        sm_rc = configure_dynamic_smem(dev, kernel_fn, smem, &max_dyn, why);
    }
    if (sm_rc == RAD_E_UNSUPPORTED) {
        set_why(why, "a run's working set (" + std::to_string(smem) +
                         " bytes, nb=" + std::to_string(chosen_nb) +
                         ") exceeds the card's dynamic shared memory limit (" +
                         std::to_string(max_dyn) + " bytes, tcq_rows=" + std::to_string(T) + ")");
        return RAD_E_UNSUPPORTED;
    }
    if (sm_rc != RAD_OK) return sm_rc;

    /* For block=1x* (!dynamic && scales.bc >= K && scales.colf.empty()), every 128-col block has
     * identical scales: upload ds (and drt) once instead of nb times. */
    const bool single_scale = !dynamic && scales.bc >= K && scales.colf.empty();
    const int64_t scale_blocks = single_scale ? 1 : nb;

    /* For uncalibrated RTN (u == nullptr), columns are 100% independent: launch a 2D grid
     * (runs, gy) in one launch so all SMs stay saturated even when runs << sm_count. */
    int64_t gy = 1;
    if (!has_u && K > 1 && sm_count > 0) {
        const int64_t target_ctas = std::max<int64_t>(runs, (int64_t)sm_count * 4);
        int64_t want_gy = (target_ctas + runs - 1) / runs;
        want_gy = std::min<int64_t>(want_gy, std::min<int64_t>(K, 65535));
        /* Cap dback to 512 MiB (or 25% of free VRAM) so 2D RTN never causes OOM. */
        const int64_t dback_per_cta = (int64_t)T * (int64_t)Q;
        size_t freev = 0, totalv = 0;
        int64_t max_dback = (int64_t)512 << 20;
        if (cudaMemGetInfo(&freev, &totalv) == cudaSuccess) {
            max_dback = std::min<int64_t>(max_dback, (int64_t)(freev / 4));
        } else {
            (void)cudaGetLastError();
        }
        const int64_t max_ctas = std::max<int64_t>(runs, max_dback / std::max<int64_t>(dback_per_cta, 1));
        const int64_t cap_gy = std::max<int64_t>(1, max_ctas / runs);
        gy = std::max<int64_t>(1, std::min<int64_t>(want_gy, cap_gy));
    }

    /* Declare ALL device and pinned host buffers BEFORE `Streams st` so C++ reverse destruction
     * order ALWAYS drains `st.s0` and `st.s1` before freeing any device or pinned host memory. */
    DevBuf<float> dw, derr, du, dlut, ds, drt;
    DevBuf<uint8_t> dcodes, dback;
    HostBuf<uint8_t> bounce;
    HostBuf<float> hs, hrt, hblk;
    Streams st;

    LQ_CUDA(dw.alloc((size_t)(nl * K)));
    LQ_CUDA(dcodes.alloc((size_t)(nl * K)));
    if (mad_mode == 0) LQ_CUDA(dlut.alloc(g.tcq_lut.size()));
    LQ_CUDA(ds.alloc((size_t)(nl * scale_blocks)));
    if (g.tcq_rb) LQ_CUDA(drt.alloc((size_t)(nl * scale_blocks)));
    LQ_CUDA(dback.alloc((size_t)runs * (size_t)gy * (size_t)T * (size_t)Q));
    if (has_u) {
        LQ_CUDA(derr.alloc((size_t)(2 * nl * 128)));
        LQ_CUDA(du.alloc((size_t)(K * K)));
    }
    LQ_CUDA(bounce.alloc(kBounceTotal));
    LQ_CUDA(hs.alloc((size_t)(nl * scale_blocks)));
    if (g.tcq_rb) LQ_CUDA(hrt.alloc((size_t)(nl * scale_blocks)));
    if (dynamic && has_u) LQ_CUDA(hblk.alloc((size_t)nl * 128));

    LQ_CUDA(cudaStreamCreateWithFlags(&st.s0, cudaStreamNonBlocking));
    LQ_CUDA(cudaStreamCreateWithFlags(&st.s1, cudaStreamNonBlocking));
    LQ_CUDA(cudaEventCreateWithFlags(&st.next, cudaEventDisableTiming));
    LQ_CUDA(cudaEventCreateWithFlags(&st.down, cudaEventDisableTiming));
    LQ_CUDA(cudaEventCreateWithFlags(&st.rest, cudaEventDisableTiming));
    LQ_CUDA(cudaEventCreateWithFlags(&st.b_ev[0], cudaEventDisableTiming));
    LQ_CUDA(cudaEventCreateWithFlags(&st.b_ev[1], cudaEventDisableTiming));

    LQ_CUDA(bounce_upload(dw.p, w + ra * K, (size_t)(nl * K) * sizeof(float), bounce.p, st.s0,
                          st.b_ev));
    if (mad_mode == 0) {
        LQ_CUDA(bounce_upload(dlut.p, g.tcq_lut.data(), g.tcq_lut.size() * sizeof(float), bounce.p,
                              st.s0, st.b_ev));
    }
    if (has_u) {
        LQ_CUDA(bounce_upload(du.p, u, (size_t)(K * K) * sizeof(float), bounce.p, st.s0, st.b_ev));
    }

    std::vector<float> dummy(g.tcq_rb ? 0 : (size_t)T);
    const uint32_t mad_a = g.tcq_a & 0xFFFFFFu;
    const uint32_t mad_b = g.tcq_b;

    if (!has_u) {
        /* 2D RTN path: precompute all block scales (or the single block=1x* scale), upload once,
         * and launch ONE 2D grid (runs, gy) covering all K columns in parallel. */
        if (dynamic) {
            for (int64_t bi = 0; bi < nb; ++bi) {
                const int64_t b0 = bi * 128, b1 = std::min(K, b0 + 128);
                gptq_tcq_dyn_scales(g, w, K, scales, ra, rb, b0, b1);
            }
        }
        for (int64_t bi = 0; bi < scale_blocks; ++bi) {
            const int64_t b0 = bi * 128;
            float* hsb = hs.p + bi * nl;
            float* hrb = g.tcq_rb ? hrt.p + bi * nl : nullptr;
            for (int64_t r = ra; r < rb; r += T) {
                const int64_t n = std::min(rb, r + T) - r;
                gptq_tcq_col_scales(g, scales, r, n, b0, hsb + (r - ra),
                                    hrb ? hrb + (r - ra) : dummy.data());
            }
        }
        LQ_CUDA(cudaMemcpyAsync(ds.p, hs.p, (size_t)(nl * scale_blocks) * sizeof(float),
                                cudaMemcpyHostToDevice, st.s0));
        if (g.tcq_rb) {
            LQ_CUDA(cudaMemcpyAsync(drt.p, hrt.p, (size_t)(nl * scale_blocks) * sizeof(float),
                                    cudaMemcpyHostToDevice, st.s0));
        }

        TcqArgs a{};
        a.w = dw.p;
        a.codes = dcodes.p;
        a.err = nullptr;
        a.u = nullptr;
        a.lut = dlut.p;
        a.s = ds.p;
        a.rt = g.tcq_rb ? drt.p : nullptr;
        a.back = dback.p;
        a.K = K;
        a.nl = nl;
        a.b0 = 0;
        a.b1 = K;
        a.col_step = (K + gy - 1) / gy;
        a.s_stride = single_scale ? 0 : nl;
        a.mad_a = mad_a;
        a.mad_b = mad_b;
        a.T = T;
        void* args[] = { &a };
        LQ_CUDA(cudaLaunchKernel(kernel_fn, dim3((unsigned)runs, (unsigned)gy), dim3((unsigned)TH),
                                 args, smem, st.s0));
    } else {
        /* Calibrated GPTQ path: 128-column blocks in ascending order with overlapped tail. */
        if (single_scale) {
            for (int64_t r = ra; r < rb; r += T) {
                const int64_t n = std::min(rb, r + T) - r;
                gptq_tcq_col_scales(g, scales, r, n, 0, hs.p + (r - ra),
                                    g.tcq_rb ? hrt.p + (r - ra) : dummy.data());
            }
            LQ_CUDA(cudaMemcpyAsync(ds.p, hs.p, (size_t)nl * sizeof(float), cudaMemcpyHostToDevice,
                                    st.s0));
            if (g.tcq_rb) {
                LQ_CUDA(cudaMemcpyAsync(drt.p, hrt.p, (size_t)nl * sizeof(float),
                                        cudaMemcpyHostToDevice, st.s0));
            }
        }
        int64_t down_c0 = 0, down_c1 = 0;
        bool rest_pending = false;
        for (int64_t bi = 0; bi < nb; ++bi) {
            const int64_t b0 = bi * 128, b1 = std::min(K, b0 + 128);
            if (dynamic) {
                if (bi > 0) {
                    LQ_CUDA(cudaEventSynchronize(st.down));
                    const int64_t wc = down_c1 - down_c0;
                    for (int64_t r = 0; r < nl; ++r)
                        std::memcpy(w + (ra + r) * K + down_c0, hblk.p + r * 128,
                                    (size_t)wc * sizeof(float));
                }
                gptq_tcq_dyn_scales(g, w, K, scales, ra, rb, b0, b1);
            }
            if (!single_scale) {
                float* hsb = hs.p + bi * nl;
                float* hrb = g.tcq_rb ? hrt.p + bi * nl : nullptr;
                for (int64_t r = ra; r < rb; r += T) {
                    const int64_t n = std::min(rb, r + T) - r;
                    gptq_tcq_col_scales(g, scales, r, n, b0, hsb + (r - ra),
                                        hrb ? hrb + (r - ra) : dummy.data());
                }
                LQ_CUDA(cudaMemcpyAsync(ds.p + bi * nl, hsb, (size_t)nl * sizeof(float),
                                        cudaMemcpyHostToDevice, st.s0));
                if (hrb) {
                    LQ_CUDA(cudaMemcpyAsync(drt.p + bi * nl, hrb, (size_t)nl * sizeof(float),
                                            cudaMemcpyHostToDevice, st.s0));
                }
            }

            TcqArgs a{};
            a.w = dw.p;
            a.codes = dcodes.p;
            a.err = derr.p + (bi & 1) * nl * 128;
            a.u = du.p;
            a.lut = dlut.p;
            a.s = ds.p + (single_scale ? 0 : bi * nl);
            a.rt = g.tcq_rb ? (drt.p + (single_scale ? 0 : bi * nl)) : nullptr;
            a.back = dback.p;
            a.K = K;
            a.nl = nl;
            a.b0 = b0;
            a.b1 = b1;
            a.col_step = b1 - b0;
            a.s_stride = 0;
            a.mad_a = mad_a;
            a.mad_b = mad_b;
            a.T = T;
            void* args[] = { &a };
            LQ_CUDA(cudaLaunchKernel(kernel_fn, dim3((unsigned)runs), dim3((unsigned)TH), args,
                                     smem, st.s0));
            if (b1 >= K) continue;

            const int64_t c1 = std::min(K, b1 + 128);
            if (rest_pending) LQ_CUDA(cudaStreamWaitEvent(st.s0, st.rest, 0));
            LQ_CUDA(launch_tail(dw.p, a.err, du.p, K, nl, b1, c1, b0, (int)(b1 - b0), st.s0));
            LQ_CUDA(cudaEventRecord(st.next, st.s0));
            LQ_CUDA(cudaStreamWaitEvent(st.s1, st.next, 0));
            if (dynamic) {
                LQ_CUDA(cudaMemcpy2DAsync(hblk.p, 128 * sizeof(float), dw.p + b1,
                                          (size_t)K * sizeof(float),
                                          (size_t)(c1 - b1) * sizeof(float), (size_t)nl,
                                          cudaMemcpyDeviceToHost, st.s1));
                LQ_CUDA(cudaEventRecord(st.down, st.s1));
                down_c0 = b1;
                down_c1 = c1;
            }
            if (c1 < K) {
                LQ_CUDA(launch_tail(dw.p, a.err, du.p, K, nl, c1, K, b0, (int)(b1 - b0), st.s1));
            }
            LQ_CUDA(cudaEventRecord(st.rest, st.s1));
            rest_pending = true;
        }
    }

    LQ_CUDA(cudaStreamSynchronize(st.s1));
    LQ_CUDA(cudaStreamSynchronize(st.s0));
    LQ_CUDA(bounce_download(w + ra * K, dw.p, (size_t)(nl * K) * sizeof(float), bounce.p, st.s0,
                            st.b_ev));
    LQ_CUDA(bounce_download_codes(codes + ra * K, dcodes.p, (size_t)(nl * K), bounce.p, st.s0,
                                  st.b_ev));
    return RAD_OK;
}

}  /* namespace */

int gpu_set_devices(const int* ids, int n) {
    if (n > 0 && !ids) return RAD_E_INVAL;
    int count = 0;
    if (n > 0 && cudaGetDeviceCount(&count) != cudaSuccess) {
        (void)cudaGetLastError();
        count = 0;
    }
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= count) {
            std::fprintf(stderr, "libquant: card %d is not there (%d visible)\n", ids[i], count);
            return RAD_E_DEVICE;
        }
    devices().assign(ids, ids + (n > 0 ? n : 0));
    return RAD_OK;
}

bool gpu_enabled() { return !devices().empty(); }

int gpu_device_count() { return (int)devices().size(); }

int gpu_device(int index) {
    return index >= 0 && index < (int)devices().size() ? devices()[(size_t)index] : -1;
}

/* A row window of a call's scales, so a card can quantise a chunk of a large tensor with buffers
 * that fit its free VRAM. */
static Scales slice_scales(const Grid& g, const Scales& s, int64_t ra, int64_t nl) {
    Scales o;
    o.br = s.br;
    o.bc = s.bc;
    o.nc = s.nc;
    o.r0 = ra;
    const int64_t b0 = s.br > 0 ? ra / s.br : 0;
    const int64_t b1 = s.br > 0 ? (ra + nl + s.br - 1) / s.br : 1;
    o.nr = b1 - b0;
    o.b.assign(s.b.begin() + (size_t)(b0 * s.nc), s.b.begin() + (size_t)(b1 * s.nc));
    o.colf = s.colf;
    if (!s.s2.empty()) {
        const int64_t r2 = g.br2 > 0 ? ra / g.br2 : 0;
        o.r2_0 = r2;
        o.nc2 = s.nc2;
        if (g.br2 > 0) {
            const int64_t e2 = (ra + nl + g.br2 - 1) / g.br2;
            o.nr2 = e2 - r2;
            o.s2.assign(s.s2.begin() + (size_t)(r2 * s.nc2),
                        s.s2.begin() + (size_t)(e2 * s.nc2));
        } else {
            o.nr2 = s.nr2;
            o.s2 = s.s2;
        }
    }
    return o;
}

/* Copy a chunk's first-level scales back into the call's row window (dynamic mode only). */
static void merge_scales(Scales& full, const Scales& part, int64_t ra) {
    if (full.b.empty() || part.b.empty() || full.br <= 0) return;
    const int64_t b0 = ra / full.br;
    std::copy(part.b.begin(), part.b.end(), full.b.begin() + (size_t)(b0 * full.nc));
}

int gptq_tcq_gpu(const Grid& g, float* w, int32_t* codes, Scales& scales, int64_t N, int64_t K,
                 const float* u, bool dynamic, std::string* why) {
    if (N <= 0 || K <= 0) return RAD_OK;
    const Form* f = pick_form(g.tcq_L, g.tcq_k);
    const int64_t T = g.tcq_rows;
    const int mad_mode = g.tcq_mad ? 1 : (g.tcq_wide ? 2 : 0);
    if (!f || !f->nb2[mad_mode][g.tcq_rb ? 1 : 0]) {
        set_why(why, "the card has no trellis kernel for tcq=" + std::to_string(g.tcq_L) +
                         " with " + std::to_string(g.tcq_k) + "-bit codes");
        return RAD_E_UNSUPPORTED;
    }
    if (N % T == 1) {
        set_why(why, "a run of one row (rows " + std::to_string(N) + ", tcq_rows " +
                         std::to_string(T) + ") has no seam");
        return RAD_E_UNSUPPORTED;
    }
    if (!(scales.bc % 128 == 0 || scales.bc >= K)) {
        set_why(why, "the card takes scale groups of a multiple of 128 columns, not " +
                         std::to_string(scales.bc));
        return RAD_E_UNSUPPORTED;
    }
    /* Ensure row-chunk boundaries (multiples of T) align with scale block rows. */
    if ((scales.br > 1 && scales.br < N && T % scales.br != 0) ||
        (g.br2 > 1 && g.br2 < N && T % g.br2 != 0)) {
        set_why(why, "tcq_rows=" + std::to_string(T) + " must be a multiple of scale block rows");
        return RAD_E_UNSUPPORTED;
    }

    const std::vector<int>& dv = devices();
    if (dv.empty()) {
        set_why(why, "no CUDA devices selected");
        return RAD_E_DEVICE;
    }
    const int64_t runs = (N + T - 1) / T;
    std::vector<std::pair<int64_t, int64_t>> part;
    std::vector<int> on;
    if (dv.size() > 1 && runs >= 32) {
        for (size_t d = 0; d < dv.size(); ++d) {
            const int64_t a = runs * (int64_t)d / (int64_t)dv.size() * T;
            const int64_t b = std::min(N, runs * (int64_t)(d + 1) / (int64_t)dv.size() * T);
            if (b > a) { part.emplace_back(a, b); on.push_back(dv[d]); }
        }
    } else {
        static std::atomic<unsigned> turn{0};
        part.emplace_back(0, N);
        on.push_back(dv[turn.fetch_add(1, std::memory_order_relaxed) % dv.size()]);
    }
    std::vector<int> st(part.size(), RAD_OK);
    std::vector<std::string> wy(part.size());

    /* Per-row VRAM footprint: w (4B) + codes (1B uint8) + scales + back + err (1024B if u). */
    const int64_t Qbytes = (int64_t)(1 << (g.tcq_L - g.tcq_k));
    const int64_t nb = (K + 127) / 128;
    const bool single_scale = !dynamic && scales.bc >= K && scales.colf.empty();
    const int64_t s_blocks = single_scale ? 1 : nb;
    const int64_t per_row = K * 5 + s_blocks * 4 + (g.tcq_rb ? s_blocks * 4 : 0) + Qbytes +
                            (u ? 1024 : 0);
    const int64_t du_bytes = u ? K * K * (int64_t)sizeof(float) : 0;
    const int64_t kReserve = (int64_t)512 << 20;

    /* Optional test/diagnostic override to force multi-chunk execution on large-VRAM cards. */
    int64_t max_chunk_override = 0;
    if (const char* env = std::getenv("RAD_LQ_TCQ_MAX_CHUNK_ROWS")) {
        const long long v = std::atoll(env);
        if (v > 0) max_chunk_override = std::max<int64_t>(T, ((int64_t)v / T) * T);
    }

    auto acquire_chunk = [&](int dev, int64_t rows, VramGuard* guard) -> int64_t {
        DeviceGuard dg(dev);
        auto& vt = VramTracker::instance();
        std::lock_guard<std::mutex> lk(vt.mu);
        size_t freev = 0, totalv = 0;
        int64_t n = rows;
        if (cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(&freev, &totalv) == cudaSuccess) {
            const int64_t already = vt.reserved[dev];
            const int64_t avail = (int64_t)freev - kReserve - already - du_bytes;
            if (avail <= 0) {
                n = T;
            } else {
                int64_t fit = avail / std::max<int64_t>(per_row, 1);
                fit = std::max<int64_t>(fit / T * T, T);
                n = std::min<int64_t>(rows, fit);
            }
        } else {
            (void)cudaGetLastError();
            n = std::max<int64_t>(rows, T);
        }
        if (max_chunk_override > 0) n = std::min<int64_t>(n, max_chunk_override);
        n = std::min<int64_t>(rows, std::max<int64_t>(n, T));
        const int64_t reserve_bytes = du_bytes + n * per_row;
        vt.reserved[dev] += reserve_bytes;
        guard->dev = dev;
        guard->bytes = reserve_bytes;
        return n;
    };

    auto run_part = [&](size_t d) {
        for (int64_t a = part[d].first; a < part[d].second;) {
            VramGuard vguard;
            const int64_t rem = part[d].second - a;
            const int64_t chunk = acquire_chunk(on[d], rem, &vguard);
            if (a == part[d].first && chunk != T && max_chunk_override == 0) {
                static std::mutex m;
                static std::set<std::tuple<int, long long, int>> seen;
                std::lock_guard<std::mutex> lk(m);
                if (seen.emplace(on[d], (long long)K, u ? 1 : 0).second)
                    std::fprintf(stderr, "libquant: card %d chunk %lld rows (K=%lld, Hessian=%d)\n",
                                 on[d], (long long)chunk, (long long)K, u ? 1 : 0);
                std::fflush(stderr);
            }
            const int64_t b = std::min(part[d].second, a + chunk);
            Scales sc = slice_scales(g, scales, a, b - a);
            const int rc = run_rows(g, *f, w, codes, sc, a, b, K, u, dynamic, on[d], &wy[d]);
            vguard.release();
            if (rc != RAD_OK) { st[d] = rc; return; }
            if (dynamic) merge_scales(scales, sc, a);
            a = b;
        }
    };
    if (part.size() == 1) {
        run_part(0);
    } else {
        std::vector<std::thread> th;
        for (size_t d = 0; d < part.size(); ++d) th.emplace_back([&, d] { run_part(d); });
        for (std::thread& t : th) t.join();
    }
    for (size_t d = 0; d < part.size(); ++d)
        if (st[d] != RAD_OK) {
            set_why(why, "card " + std::to_string(on[d]) + ": " + wy[d]);
            return st[d];
        }
    return RAD_OK;
}

}  /* namespace lq */
