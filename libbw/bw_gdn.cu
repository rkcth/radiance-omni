/* bw_gdn.cu -- Gated Delta Net (GDN) linear-attention, causal conv1d, KKT triangular solve,
 * chunked scan, register-resident recurrent decode (per_candidate + anchor + tree), gated
 * RMSNorm, fused conv+recurrent update, and conv1d_dw for Blackwell sm_120.
 *
 * Parity verified against libref/ref_gdn.cpp and libref/ref_elementwise.cpp:
 *   - ZERO host synchronizations (cu_seqlens, num_accepted, state_idx, has_init read on device).
 *   - Register-resident state S[V, K] across tokens/chunks for K <= 128 on sm_120.
 *   - Exact decay invariance (all expf arguments <= 0), exact dtype roundings at conv/o seams.
 *   - Scratch hook supplies staging (q, k, v) and optional tree snapshots (zero cudaMalloc).
 */
#include "bw_common.cuh"
#include "rad_philox.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

static constexpr int kConvHistMax = 16;

struct BwV1 {
    int64_t  s0;
    uint32_t dtype;
    uint32_t pad;
};
struct BwV2 {
    int64_t  s0, s1;
    uint32_t dtype;
    uint32_t pad;
};
struct BwV3 {
    int64_t  s0, s1, s2;
    uint32_t dtype;
    uint32_t pad;
};
struct BwV4 {
    int64_t  s0, s1, s2, s3;
    uint32_t dtype;
    uint32_t pad;
};
static_assert(sizeof(BwV1) == sizeof(int64_t) + 2 * sizeof(uint32_t), "BwV1 must have no padding");
static_assert(sizeof(BwV2) == 2 * sizeof(int64_t) + 2 * sizeof(uint32_t), "BwV2 must have no padding");
static_assert(sizeof(BwV3) == 3 * sizeof(int64_t) + 2 * sizeof(uint32_t), "BwV3 must have no padding");
static_assert(sizeof(BwV4) == 4 * sizeof(int64_t) + 2 * sizeof(uint32_t), "BwV4 must have no padding");

static inline bool gdn_is_f3(uint32_t dt) {
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32;
}
static inline bool gdn_is_i2(uint32_t dt) {
    return dt == RAD_I32 || dt == RAD_I64;
}
static inline BwV1 mk_v1_last(const RadTensor* t) {
    if (!t) return BwV1{ 1, RAD_F32, 0u };
    return BwV1{ (t->rank > 0) ? t->stride[t->rank - 1] : 1, t->dtype, 0u };
}
static inline bool mk_v1_lin(const RadTensor* t, BwV1* out) {
    if (!t) { *out = BwV1{ 1, RAD_I32, 0u }; return true; }
    if (t->rank == 0) return false;
    if (t->rank == 1) { *out = BwV1{ t->stride[0], t->dtype, 0u }; return true; }
    if (bw::is_contig_tensor(t)) { *out = BwV1{ 1, t->dtype, 0u }; return true; }
    return false;
}
static inline bool mk_v2_rows(const RadTensor* t, int64_t cols, BwV2* out) {
    if (!t) { *out = BwV2{ 0, 1, RAD_I8, 0u }; return true; }
    if (t->rank == 2 && t->shape[1] == cols) {
        *out = BwV2{ t->stride[0], t->stride[1], t->dtype, 0u };
        return true;
    }
    int64_t ld = 0;
    if (bw::is_uniform_2d(t, cols, &ld)) {
        *out = BwV2{ ld, 1, t->dtype, 0u };
        return true;
    }
    return false;
}

__device__ __forceinline__ float gdn_ld_f3(uint32_t dt, const void* p, int64_t idx) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(static_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F32)  return static_cast<const float*>(p)[idx];
    return bw::f16_to_f32(static_cast<const uint16_t*>(p)[idx]);
}
__device__ __forceinline__ void gdn_st_f3(uint32_t dt, void* p, int64_t idx, float v) {
    if (dt == RAD_BF16)     static_cast<uint16_t*>(p)[idx] = bw::f32_to_bf16(v);
    else if (dt == RAD_F32) static_cast<float*>(p)[idx]    = v;
    else                    static_cast<uint16_t*>(p)[idx] = bw::f32_to_f16(v);
}
__device__ __forceinline__ float gdn_round_f3(uint32_t dt, float v) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(bw::f32_to_bf16(v));
    if (dt == RAD_F16)  return bw::f16_to_f32(bw::f32_to_f16(v));
    return v;
}
__device__ __forceinline__ int64_t gdn_ld_i2(uint32_t dt, const void* p, int64_t idx) {
    if (dt == RAD_I32) return static_cast<int64_t>(static_cast<const int32_t*>(p)[idx]);
    return static_cast<const int64_t*>(p)[idx];
}

static inline BwV2 mk_v2(const RadTensor* t, int64_t d1) {
    if (!t) return BwV2{ 0, 1, RAD_F32, 0u };
    BwV2 v{ d1, 1, t->dtype, 0u };
    if (t->rank >= 2) {
        v.s0 = t->stride[t->rank - 2];
        v.s1 = t->stride[t->rank - 1];
    }
    return v;
}

static inline BwV3 mk_v3(const RadTensor* t, int64_t d1, int64_t d2) {
    if (!t) return BwV3{ 0, 0, 1, RAD_F32, 0u };
    BwV3 v{ d1 * d2, d2, 1, t->dtype, 0u };
    if (t->rank >= 3) {
        v.s0 = t->stride[t->rank - 3];
        v.s1 = t->stride[t->rank - 2];
        v.s2 = t->stride[t->rank - 1];
    }
    return v;
}

static inline BwV3 mk_v3_rows(const RadTensor* t, int64_t d1, int64_t d2) {
    if (!t) return BwV3{ 0, 0, 1, RAD_F32, 0u };
    if (t->rank != 2) return mk_v3(t, d1, d2);
    return BwV3{ t->stride[0], d2 * t->stride[1], t->stride[1], t->dtype, 0u };
}

static inline BwV4 mk_v4(const RadTensor* t, int64_t d1, int64_t d2, int64_t d3) {
    if (!t) return BwV4{ 0, 0, 0, 1, RAD_F32, 0u };
    BwV4 v{ d1 * d2 * d3, d2 * d3, d3, 1, t->dtype, 0u };
    if (t->rank >= 4) {
        v.s0 = t->stride[t->rank - 4];
        v.s1 = t->stride[t->rank - 3];
        v.s2 = t->stride[t->rank - 2];
        v.s3 = t->stride[t->rank - 1];
    }
    return v;
}

__device__ __forceinline__ int64_t at2(const BwV2& v, int64_t i, int64_t j) {
    return i * v.s0 + j * v.s1;
}
__device__ __forceinline__ int64_t at3(const BwV3& v, int64_t i, int64_t j, int64_t k) {
    return i * v.s0 + j * v.s1 + k * v.s2;
}
__device__ __forceinline__ int64_t at4(const BwV4& v, int64_t i, int64_t j, int64_t k, int64_t l) {
    return i * v.s0 + j * v.s1 + k * v.s2 + l * v.s3;
}

__device__ __forceinline__ float bw_gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float bw_gdn_silu(float x) {
    return x * bw_gdn_sigmoid(x);
}
__device__ __forceinline__ float bw_gdn_softplus(float x, float thr) {
    if (x > thr) return x;
    return (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}

__device__ __forceinline__ int64_t bw_tree_parent(const void* par, const bw::TensorView& pv,
                                                  int64_t bos, int64_t t) {
    if (t <= 0) return -1;
    if (!par) return t - 1;
    const int64_t p = bw::ld_int(pv.dtype, par, bw::offlin(pv, bos + t));
    return (p < -1 || p >= t) ? (t - 1) : p;
}

struct BwAnchorLayout {
    static constexpr int64_t kTmax = 16;
    int64_t groups, fstr, vb, gb, tmax, mark;
    constexpr __host__ __device__ BwAnchorLayout(int64_t K, int64_t V)
        : groups((V + 31) / 32),
          fstr(((V + 31) / 32) * K + V + 2 * ((V + 31) / 32)),
          vb(((V + 31) / 32) * K),
          gb(((V + 31) / 32) * K + V),
          tmax((((V * K - 1) / (((V + 31) / 32) * K + V + 2 * ((V + 31) / 32))) < kTmax)
                   ? ((V * K - 1) / (((V + 31) / 32) * K + V + 2 * ((V + 31) / 32)))
                   : kTmax),
          mark((((((V * K - 1) / (((V + 31) / 32) * K + V + 2 * ((V + 31) / 32))) < kTmax)
                     ? ((V * K - 1) / (((V + 31) / 32) * K + V + 2 * ((V + 31) / 32)))
                     : kTmax)) *
               (((V + 31) / 32) * K + V + 2 * ((V + 31) / 32))) {}
};

/* ================================================================== 1. gdn_conv_prep */

__global__ void bw_gdn_conv_prep_conv_kernel(
    const void* x, uint32_t x_dt, int64_t xrow, int64_t xcol,
    const void* w, BwV2 wv,
    const void* bias, bw::TensorView bsv,
    void* cs, BwV3 csv, int has_cs,
    const void* cu, bw::TensorView cuv,
    const void* sidx, bw::TensorView siv,
    const void* hini, bw::TensorView hiv,
    void* q, BwV3 qv, void* k, BwV3 kv, void* v, BwV3 vv,
    int64_t N, int64_t Hg, int64_t H, int64_t K, int64_t V, int64_t width) {
    const int64_t conv_dim = 2 * Hg * K + H * V;
    const int64_t nc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (nc >= N * conv_dim) return;
    const int64_t n = nc / conv_dim;
    const int64_t c = nc % conv_dim;
    const int64_t bos  = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n));
    const int64_t slen = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n + 1)) - bos;
    if (slen <= 0) return;

    const int64_t slot = sidx ? bw::ld_int(siv.dtype, sidx, bw::offlin(siv, n)) : n;
    const bool warm = !hini || (bw::ld_int(hiv.dtype, hini, bw::offlin(hiv, n)) != 0);

    float hist[kConvHistMax];
    for (int64_t i = 0; i < width - 1; ++i)
        hist[i] = (warm && has_cs && slot >= 0) ? bw::ld_dt(csv.dtype, cs, at3(csv, slot, c, i)) : 0.0f;

    float wf[kConvHistMax + 1];
    for (int64_t j = 0; j < width; ++j) wf[j] = bw::ld_dt(wv.dtype, w, at2(wv, c, j));
    const float bval = bias ? bw::ld_dt(bsv.dtype, bias, c * bw::laststride(bsv)) : 0.0f;

    void* out_p;
    BwV3 ov;
    int64_t oh, od;
    if (c < Hg * K) {
        out_p = q; ov = qv; oh = c / K; od = c % K;
    } else if (c < 2 * Hg * K) {
        out_p = k; ov = kv; oh = (c - Hg * K) / K; od = (c - Hg * K) % K;
    } else {
        out_p = v; ov = vv; oh = (c - 2 * Hg * K) / V; od = (c - 2 * Hg * K) % V;
    }

    for (int64_t t = 0; t < slen; ++t) {
        float acc = bval;
        for (int64_t j = 0; j < width; ++j) {
            const int64_t src = t - (width - 1) + j;
            const float val = (src >= 0) ? bw::ld_dt(x_dt, x, (bos + src) * xrow + c * xcol)
                                         : hist[src + width - 1];
            acc = fmaf(val, wf[j], acc);
        }
        if (out_p) bw::st_dt(ov.dtype, out_p, at3(ov, bos + t, oh, od), bw_gdn_silu(acc));
    }

    /* Phase 4 fused: rewrite conv state from sequence's last width-1 tokens (uses local hist[]). */
    if (has_cs && width > 1 && slot >= 0) {
        const int64_t st = width - 1;
        for (int64_t i = 0; i < st; ++i) {
            const int64_t src = slen - st + i;
            const float kv_s = (src >= 0) ? bw::ld_dt(x_dt, x, (bos + src) * xrow + c * xcol)
                                          : hist[src + st];
            bw::st_dt(csv.dtype, cs, at3(csv, slot, c, i), kv_s);
        }
    }
}

__global__ void bw_gdn_l2norm_qk_kernel(void* q, BwV3 qv, void* k, BwV3 kv,
                                        const void* cu, bw::TensorView cuv, int64_t N,
                                        int64_t T_cap, int64_t Hg, int64_t K, float l2eps) {
    const int64_t wid   = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    const int64_t beg   = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, 0));
    const int64_t end   = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, N));
    const int64_t T_eff = (end < T_cap) ? end : T_cap;
    if (T_eff <= 0 || wid >= T_eff * Hg * 2) return;

    const int64_t which = wid / (T_eff * Hg);
    const int64_t rest  = wid % (T_eff * Hg);
    const int64_t t     = rest / Hg;
    const int64_t h     = rest % Hg;
    if (t < beg || t >= T_eff) return;
    void* zp   = which ? k : q;
    const BwV3& zv = which ? kv : qv;

    float ss = 0.0f;
    for (int64_t d = lane; d < K; d += 32) {
        const float u = bw::ld_dt(zv.dtype, zp, at3(zv, t, h, d));
        ss = fmaf(u, u, ss);
    }
    ss = bw::warp_sum_f32(ss);
    const float inv = rsqrtf(ss + l2eps);
    for (int64_t d = lane; d < K; d += 32) {
        const int64_t off = at3(zv, t, h, d);
        bw::st_dt(zv.dtype, zp, off, bw::ld_dt(zv.dtype, zp, off) * inv);
    }
}

__global__ void bw_gdn_gate_cumsum_kernel(
    const void* x, uint32_t x_dt, int64_t xrow, int64_t xcol, int64_t conv_dim,
    const void* ta, BwV2 av, const void* tb, BwV2 bgv,
    const void* A_log, bw::TensorView alv,
    const void* dt_bias, bw::TensorView dtv,
    const void* cu, bw::TensorView cuv,
    void* g, BwV2 gv, void* beta, BwV2 bv,
    int64_t N, int64_t H, int64_t chunk, float spthr) {
    const int64_t nh = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (nh >= N * H) return;
    const int64_t n = nh / H;
    const int64_t h = nh % H;
    const int64_t bos  = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n));
    const int64_t slen = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n + 1)) - bos;
    const float alog = A_log   ? bw::ld_dt(alv.dtype, A_log, h * bw::laststride(alv)) : 0.0f;
    const float dtb  = dt_bias ? bw::ld_dt(dtv.dtype, dt_bias, h * bw::laststride(dtv)) : 0.0f;
    const float neg_eA = -expf(alog);

    float run = 0.0f;
    for (int64_t t = 0; t < slen; ++t) {
        if ((t % chunk) == 0) run = 0.0f;
        const float aval = ta ? bw::ld_dt(av.dtype, ta, at2(av, bos + t, h))
                              : bw::ld_dt(x_dt, x, (bos + t) * xrow + (conv_dim + h) * xcol);
        const float bval = tb ? bw::ld_dt(bgv.dtype, tb, at2(bgv, bos + t, h))
                              : bw::ld_dt(x_dt, x, (bos + t) * xrow + (conv_dim + H + h) * xcol);
        run = fmaf(neg_eA, bw_gdn_softplus(aval + dtb, spthr), run);
        bw::st_dt(gv.dtype, g, at2(gv, bos + t, h), run);
        bw::st_dt(bv.dtype, beta, at2(bv, bos + t, h), bw_gdn_sigmoid(bval));
    }
}

/* ================================================================== 2. gdn_conv_update */

__global__ void bw_gdn_conv_update_kernel(
    const void* x, uint32_t x_dt, int64_t xrow, int64_t xcol,
    const void* w, BwV2 wv,
    const void* bias, bw::TensorView bsv,
    void* cs, BwV3 csv, int64_t state_len,
    const void* sidx, int64_t sidx_s0, uint32_t sidx_dt,
    const void* nacc, bw::TensorView nav,
    const void* cu, bw::TensorView cuv,
    const void* par, bw::TensorView pv,
    void* q, BwV3 qv, void* k, BwV3 kv, void* v, BwV3 vv,
    int64_t N, int64_t Hg, int64_t H, int64_t K, int64_t V, int64_t width,
    int shift_only) {
    const int64_t conv_dim = 2 * Hg * K + H * V;
    const int64_t nc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (nc >= N * conv_dim) return;
    const int64_t n = nc / conv_dim;
    const int64_t c = nc % conv_dim;
    const int64_t bos  = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n));
    const int64_t slen = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n + 1)) - bos;
    if (slen <= 0) return;

    const int64_t slot = sidx ? bw::ld_int(sidx_dt, sidx, n * sidx_s0) : n;
    if (slot < 0) return;
    const int64_t off = nacc ? (bw::ld_int(nav.dtype, nacc, bw::offlin(nav, n)) - 1) : 0;
    if (off < 0 || off + width - 1 > state_len) return;
    if (width > 1 && (width - 2) + slen > state_len) return;

    float hist[kConvHistMax];
    for (int64_t i = 0; i < width - 1; ++i)
        hist[i] = bw::ld_dt(csv.dtype, cs, at3(csv, slot, c, off + i));

    if (!shift_only) {
        float wf[kConvHistMax + 1];
        for (int64_t j = 0; j < width; ++j) wf[j] = bw::ld_dt(wv.dtype, w, at2(wv, c, j));
        const float bval = bias ? bw::ld_dt(bsv.dtype, bias, c * bw::laststride(bsv)) : 0.0f;

        void* out_p;
        BwV3 ov;
        int64_t oh, od;
        if (c < Hg * K) {
            out_p = q; ov = qv; oh = c / K; od = c % K;
        } else if (c < 2 * Hg * K) {
            out_p = k; ov = kv; oh = (c - Hg * K) / K; od = (c - Hg * K) % K;
        } else {
            out_p = v; ov = vv; oh = (c - 2 * Hg * K) / V; od = (c - 2 * Hg * K) % V;
        }

        for (int64_t t = 0; t < slen; ++t) {
            float acc = bval;
            if (par) {
                float tap[kConvHistMax + 1];
                tap[width - 1] = bw::ld_dt(x_dt, x, (bos + t) * xrow + c * xcol);
                int64_t anc = bw_tree_parent(par, pv, bos, t), used = 0;
                for (int64_t i = 1; i < width; ++i) {
                    if (anc >= 0) {
                        tap[width - 1 - i] = bw::ld_dt(x_dt, x, (bos + anc) * xrow + c * xcol);
                        anc = bw_tree_parent(par, pv, bos, anc);
                    } else {
                        tap[width - 1 - i] = hist[width - 2 - used++];
                    }
                }
                for (int64_t j = 0; j < width; ++j) acc = fmaf(tap[j], wf[j], acc);
            } else {
                for (int64_t j = 0; j < width; ++j) {
                    const int64_t src = t - (width - 1) + j;
                    const float val = (src >= 0) ? bw::ld_dt(x_dt, x, (bos + src) * xrow + c * xcol)
                                                 : hist[src + width - 1];
                    acc = fmaf(val, wf[j], acc);
                }
            }
            if (out_p) bw::st_dt(ov.dtype, out_p, at3(ov, bos + t, oh, od), bw_gdn_silu(acc));
        }
    }

    if (width > 1) {
        for (int64_t i = 0; i + 1 < width - 1; ++i)
            bw::st_dt(csv.dtype, cs, at3(csv, slot, c, i), hist[i + 1]);
        for (int64_t t = 0; t < slen; ++t)
            bw::st_dt(csv.dtype, cs, at3(csv, slot, c, t + width - 2),
                      bw::ld_dt(x_dt, x, (bos + t) * xrow + c * xcol));
    }
}

/* ================================================================== 3. gdn_kkt_solve */

/* 1 CTA (64 threads) per (n, h), 1D grid so arbitrary N never hits gridDim.y == 65535. */
__global__ void bw_gdn_kkt_solve_kernel(const void* k, BwV3 kv,
                                        const void* beta, BwV2 bv,
                                        const void* g, BwV2 gv,
                                        const void* cu, bw::TensorView cuv,
                                        void* A, BwV3 Av,
                                        int64_t N, int64_t H, int64_t grp,
                                        int64_t K, int64_t chunk) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t n   = bid / H;
    const int64_t h   = bid % H;
    if (h >= H || n >= N) return;
    const int64_t hk = h / grp;
    const int64_t bos  = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n));
    const int64_t slen = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n + 1)) - bos;
    if (slen <= 0) return;

    __shared__ float s_Am[64][65];
    __shared__ float s_gc[128];
    __shared__ float s_row[128];
    const bool use_smem = (chunk <= 64);

    for (int64_t c0 = 0; c0 < slen; c0 += chunk) {
        const int64_t L = (c0 + chunk < slen) ? chunk : (slen - c0);
        for (int64_t j = threadIdx.x; j < L && j < 128; j += blockDim.x)
            s_gc[j] = bw::ld_dt(gv.dtype, g, at2(gv, bos + c0 + j, h));
        __syncthreads();

        for (int64_t i = 0; i < L; ++i) {
            const int64_t ti = bos + c0 + i;
            const float bi = bw::ld_dt(bv.dtype, beta, at2(bv, ti, h));
            const float gi = (i < 128) ? s_gc[i] : bw::ld_dt(gv.dtype, g, at2(gv, ti, h));

            /* Compute M[i][j] = bi * dot(k[i], k[j]) * exp(gi - gj) for j < i in parallel. */
            for (int64_t j = threadIdx.x; j < i; j += blockDim.x) {
                const int64_t tj = bos + c0 + j;
                float dot = 0.0f;
                for (int64_t d = 0; d < K; ++d) {
                    dot = fmaf(bw::ld_dt(kv.dtype, k, at3(kv, ti, hk, d)),
                               bw::ld_dt(kv.dtype, k, at3(kv, tj, hk, d)), dot);
                }
                const float gj = (j < 128) ? s_gc[j] : bw::ld_dt(gv.dtype, g, at2(gv, tj, h));
                const float mv = bi * dot * expf(gi - gj);
                if (j < 128) s_row[j] = mv;
            }
            __syncthreads();

            /* Forward substitution: A[i][j] = delta_ij - sum_{j<=l<i} M[i][l] * A[l][j]. */
            for (int64_t j = threadIdx.x; j < chunk; j += blockDim.x) {
                float val = 0.0f;
                if (j <= i) {
                    val = (i == j) ? 1.0f : 0.0f;
                    for (int64_t l = j; l < i; ++l) {
                        const float ml = (l < 128) ? s_row[l] : 0.0f;
                        const float alj = use_smem ? s_Am[l][j]
                                                   : bw::ld_dt(Av.dtype, A, at3(Av, bos + c0 + l, h, j));
                        val = fmaf(-ml, alj, val);
                    }
                    if (use_smem) s_Am[i][j] = val;
                } else if (use_smem) {
                    s_Am[i][j] = 0.0f;
                }
                bw::st_dt(Av.dtype, A, at3(Av, ti, h, j), val);
            }
            __syncthreads();
        }
    }
}

/* ================================================================== 4. gdn_chunk_scan */

/* Register-resident sm_120 chunk scan for K <= 128, chunk <= 64:
 *   Templatized on K_FIXED (64, 128, or 0 for runtime K) so sr[] stays in registers with zero
 *   .local DRAM spills! 1D grid over (N * H * ceil(V/64)) eliminates gridDim.y == 65535 cap. */
template <int K_FIXED>
__global__ void bw_gdn_chunk_scan_fast_kernel(
    const void* q, BwV3 qv, const void* k, BwV3 kv,
    const void* v, BwV3 vv, const void* A, BwV3 Av,
    const void* g, BwV2 gv, const void* beta, BwV2 bv,
    const void* h0, BwV4 h0v, const void* cu, bw::TensorView cuv,
    void* o, BwV3 ov, void* ht, BwV4 htv,
    const void* sidx, int64_t sw, uint32_t si_dt,
    int64_t N, int64_t H, int64_t grp, int64_t K_rt, int64_t V,
    int64_t chunk, float scale, int sr_en, uint64_t sr_seed, uint32_t sr_hoff) {
    const int64_t K    = (K_FIXED > 0) ? K_FIXED : K_rt;
    const int64_t n_vt = (V + 63) / 64;
    const int64_t per_n = H * n_vt;
    const int64_t bid  = static_cast<int64_t>(blockIdx.x);
    const int64_t n    = bid / per_n;
    const int64_t hv   = bid % per_n;
    const int64_t h    = hv / n_vt;
    const int64_t e0   = (hv % n_vt) * 64;
    if (h >= H || n >= N) return;

    const int64_t sn = sidx ? bw::ld_int(si_dt, sidx, n * sw) : n;
    if (sn < 0) return;
    const int64_t bos  = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n));
    const int64_t slen = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n + 1)) - bos;
    const int64_t hk   = h / grp;
    const int tid      = threadIdx.x;
    const int64_t e    = e0 + tid;
    const bool e_ok    = (e < V);

    constexpr int kArr = (K_FIXED > 0) ? K_FIXED : 128;
    float sr[kArr];
    if constexpr (K_FIXED > 0) {
#pragma unroll
        for (int d = 0; d < K_FIXED; ++d)
            sr[d] = (e_ok && h0) ? bw::ld_dt(h0v.dtype, h0, at4(h0v, sn, h, e, d)) : 0.0f;
    } else {
        for (int d = 0; d < static_cast<int>(K); ++d)
            sr[d] = (e_ok && h0) ? bw::ld_dt(h0v.dtype, h0, at4(h0v, sn, h, e, d)) : 0.0f;
    }

    __shared__ float s_vp[64][65];
    __shared__ float s_vec[128];
    __shared__ float s_gc[64];
    __shared__ float s_bc[64];
    __shared__ float s_row[64];

    for (int64_t c0 = 0; c0 < slen; c0 += chunk) {
        const int64_t L = (c0 + chunk < slen) ? chunk : (slen - c0);
        if (tid < L) {
            s_gc[tid] = bw::ld_dt(gv.dtype, g, at2(gv, bos + c0 + tid, h));
            s_bc[tid] = bw::ld_dt(bv.dtype, beta, at2(bv, bos + c0 + tid, h));
        }
        __syncthreads();

        /* 1. W = beta * (V - exp(g_j) * (K S^T)) -> stored in s_vp[j][tid]. */
        for (int64_t j = 0; j < L; ++j) {
            const int64_t tj = bos + c0 + j;
            for (int64_t d = tid; d < K; d += 64)
                s_vec[d] = bw::ld_dt(kv.dtype, k, at3(kv, tj, hk, d));
            __syncthreads();
            if (e_ok) {
                float acc = 0.0f;
                if constexpr (K_FIXED > 0) {
#pragma unroll
                    for (int d = 0; d < K_FIXED; ++d) acc = fmaf(s_vec[d], sr[d], acc);
                } else {
                    for (int64_t d = 0; d < K; ++d) acc = fmaf(s_vec[d], sr[d], acc);
                }
                const float vj = bw::ld_dt(vv.dtype, v, at3(vv, tj, h, e));
                s_vp[j][tid] = s_bc[j] * (vj - expf(s_gc[j]) * acc);
            }
            __syncthreads();
        }

        /* 2. V' = A W in-place top-down (i = L-1 .. 0): each thread owns column tid exclusively! */
        if (e_ok) {
            for (int64_t i = L - 1; i >= 0; --i) {
                const int64_t ti = bos + c0 + i;
                float acc = 0.0f;
                for (int64_t j = 0; j <= i; ++j)
                    acc = fmaf(bw::ld_dt(Av.dtype, A, at3(Av, ti, h, j)), s_vp[j][tid], acc);
                s_vp[i][tid] = acc;
            }
        }
        __syncthreads();

        /* 3. O = scale * exp(g_i) * (Q S^T) + sA V'. */
        for (int64_t i = 0; i < L; ++i) {
            const int64_t ti = bos + c0 + i;
            for (int64_t d = tid; d < K; d += 64)
                s_vec[d] = bw::ld_dt(qv.dtype, q, at3(qv, ti, hk, d));
            __syncthreads();

            const float gi = s_gc[i];
            if (tid <= i) {
                const int64_t tj = bos + c0 + tid;
                float dot = 0.0f;
                for (int64_t d = 0; d < K; ++d)
                    dot = fmaf(s_vec[d], bw::ld_dt(kv.dtype, k, at3(kv, tj, hk, d)), dot);
                s_row[tid] = scale * expf(gi - s_gc[tid]) * dot;
            }
            __syncthreads();

            if (e_ok) {
                float inr = 0.0f;
                if constexpr (K_FIXED > 0) {
#pragma unroll
                    for (int d = 0; d < K_FIXED; ++d) inr = fmaf(s_vec[d], sr[d], inr);
                } else {
                    for (int64_t d = 0; d < K; ++d) inr = fmaf(s_vec[d], sr[d], inr);
                }
                float out_v = (scale * expf(gi)) * inr;
                for (int64_t j = 0; j <= i; ++j) out_v = fmaf(s_row[j], s_vp[j][tid], out_v);
                bw::st_dt(ov.dtype, o, at3(ov, ti, h, e), out_v);
            }
            __syncthreads();
        }

        /* 4. S = exp(g_last) * S + V'^T (exp(g_last - g_j) * K). */
        const float glast = s_gc[L - 1];
        const float el = expf(glast);
        if (e_ok) {
            if constexpr (K_FIXED > 0) {
#pragma unroll
                for (int d = 0; d < K_FIXED; ++d) sr[d] *= el;
            } else {
                for (int64_t d = 0; d < K; ++d) sr[d] *= el;
            }
        }
        for (int64_t j = 0; j < L; ++j) {
            const int64_t tj = bos + c0 + j;
            const float gs = expf(glast - s_gc[j]);
            for (int64_t d = tid; d < K; d += 64)
                s_vec[d] = gs * bw::ld_dt(kv.dtype, k, at3(kv, tj, hk, d));
            __syncthreads();
            if (e_ok) {
                const float vp_je = s_vp[j][tid];
                if constexpr (K_FIXED > 0) {
#pragma unroll
                    for (int d = 0; d < K_FIXED; ++d) sr[d] = fmaf(vp_je, s_vec[d], sr[d]);
                } else {
                    for (int64_t d = 0; d < K; ++d) sr[d] = fmaf(vp_je, s_vec[d], sr[d]);
                }
            }
            __syncthreads();
        }
    }

    if (e_ok && ht) {
        if (sr_en && htv.dtype == RAD_F16) {
            const uint32_t smix = (slen > 0)
                ? rad_gdn_sr_mix(bw::ld_dt(gv.dtype, g, at2(gv, bos + slen - 1, h)),
                                 bw::ld_dt(bv.dtype, beta, at2(bv, bos + slen - 1, h)),
                                 static_cast<uint32_t>(slen))
                : rad_gdn_sr_mix(0.0f, 0.0f, 0u);
            uint16_t* hp = static_cast<uint16_t*>(ht);
            const uint32_t gh = static_cast<uint32_t>(h) + sr_hoff;
            for (int64_t d0 = 0; d0 < K; d0 += 8) {
                uint16_t r16[8];
                rad_philox_u16x8(sr_seed, smix, gh, static_cast<uint32_t>(e),
                                 static_cast<uint32_t>(d0 >> 3), r16);
                const int64_t lim = (K - d0 < 8) ? (K - d0) : 8;
                for (int64_t j = 0; j < lim; ++j)
                    hp[at4(htv, sn, h, e, d0 + j)] = rad_f32_to_f16_sr(sr[d0 + j], r16[j]);
            }
        } else if constexpr (K_FIXED > 0) {
#pragma unroll
            for (int d = 0; d < K_FIXED; ++d)
                bw::st_dt(htv.dtype, ht, at4(htv, sn, h, e, d), sr[d]);
        } else {
            for (int64_t d = 0; d < K; ++d)
                bw::st_dt(htv.dtype, ht, at4(htv, sn, h, e, d), sr[d]);
        }
    }
}

/* ================================================================== 5. gdn_recurrent_update */

static constexpr int64_t kMaxTree = 32;

/* Inline causal depthwise conv evaluation for one channel `c` at sequence `n`, step `t`,
 * reading from UNMODIFIED `conv_state` (at `c_slot`, `c_off`) and `cx` (chain or tree).
 * Result is rounded to `cx_dt` to match standalone gdn_conv_update -> gdn_recurrent_update. */
__device__ __forceinline__ float bw_gdn_inline_conv(
    const void* cx, uint32_t cx_dt, int64_t cxrow, int64_t cxcol,
    const void* cw, const BwV2& cwv, const void* cb, const bw::TensorView& cbv,
    const void* cs, const BwV3& csv, int64_t c_slot, int64_t c_off,
    const void* par, const bw::TensorView& pv,
    int64_t bos, int64_t t, int64_t c, int64_t width) {
    float acc = cb ? bw::ld_dt(cbv.dtype, cb, c * bw::laststride(cbv)) : 0.0f;
    if (par) {
        float tap[kConvHistMax + 1];
        tap[width - 1] = bw::ld_dt(cx_dt, cx, (bos + t) * cxrow + c * cxcol);
        int64_t anc = bw_tree_parent(par, pv, bos, t), used = 0;
        for (int64_t i = 1; i < width; ++i) {
            if (anc >= 0) {
                tap[width - 1 - i] = bw::ld_dt(cx_dt, cx, (bos + anc) * cxrow + c * cxcol);
                anc = bw_tree_parent(par, pv, bos, anc);
            } else {
                const int64_t hi = (width - 2) - used++;
                tap[width - 1 - i] = (hi >= 0) ? bw::ld_dt(csv.dtype, cs, at3(csv, c_slot, c, c_off + hi)) : 0.0f;
            }
        }
        for (int64_t j = 0; j < width; ++j)
            acc = fmaf(tap[j], bw::ld_dt(cwv.dtype, cw, at2(cwv, c, j)), acc);
    } else {
        for (int64_t j = 0; j < width; ++j) {
            const int64_t src = t - (width - 1) + j;
            const float val = (src >= 0)
                ? bw::ld_dt(cx_dt, cx, (bos + src) * cxrow + c * cxcol)
                : bw::ld_dt(csv.dtype, cs, at3(csv, c_slot, c, c_off + src + width - 1));
            acc = fmaf(val, bw::ld_dt(cwv.dtype, cw, at2(cwv, c, j)), acc);
        }
    }
    return bw::round_dt(cx_dt, bw_gdn_silu(acc));
}

/* Chain-only inline causal depthwise conv (no tree, no stack tap[], no TensorView). */
__device__ __forceinline__ float bw_gdn_inline_conv_chain(
    const void* cx, uint32_t cx_dt, int64_t cxrow, int64_t cxcol,
    const void* cw, const BwV2& cwv, const void* cb, const BwV1& cb1,
    const void* cs, const BwV3& csv, int64_t c_slot, int64_t c_off,
    int64_t bos, int64_t t, int64_t c, int64_t width) {
    float acc = cb ? gdn_ld_f3(cb1.dtype, cb, c * cb1.s0) : 0.0f;
    for (int64_t j = 0; j < width; ++j) {
        const int64_t src = t - (width - 1) + j;
        const float val = (src >= 0)
            ? gdn_ld_f3(cx_dt, cx, (bos + src) * cxrow + c * cxcol)
            : gdn_ld_f3(csv.dtype, cs, at3(csv, c_slot, c, c_off + src + width - 1));
        acc = fmaf(val, gdn_ld_f3(cwv.dtype, cw, at2(cwv, c, j)), acc);
    }
    return gdn_round_f3(cx_dt, bw_gdn_silu(acc));
}

struct GdnHeadMeta {
    int64_t bos, q_len, na, c_slot, c_off, slot_in;
    int64_t col2, fbs[3];
    float   neg_eA, dtb;
    int     valid, dup_f;
};

/* Fast 100% coalesced, ZERO-spill sm_120 decode recurrence for K == 128, V == 128 (non-tree):
 *   - 512 threads (16 warps) = 128 v-rows x 4 consecutive lanes per v-row (e = tid >> 2, q4 = tid & 3).
 *   - Compile-time specialized on <SDT, ANCHOR, HAS_CONV> with compact BwV1/BwV2 views (no 136B
 *     TensorView params), uniform head metadata in SMEM, coalesced SMEM anchor-key staging, and
 *     fused warp/block reductions -> ZERO stack/local spills (STACK:0, LOCAL:0) at <= 128 regs!
 *   - SDT == 0 (FP32 state): 8 x float4 (16B) coalesced loads/stores along K -> 64B/row/iter.
 *   - SDT == 1 (FP16 state): 4 x uint4  (16B = 8xFP16) coalesced loads/stores along K -> 64B/row/iter.
 *   - `S k` and `S q` dots close in 2 warp shuffles (`xor 2, xor 1`) with ZERO SMEM and ZERO barriers! */
template <int SDT, int ANCHOR, int HAS_CONV>
__global__ __launch_bounds__(512, 1) void bw_gdn_recurrent_k128v128_coalesced_kernel(
    const void* q, BwV3 qv, const void* k, BwV3 kv, const void* v, BwV3 vv,
    const void* cx, uint32_t cx_dt, int64_t cxrow, int64_t cxcol,
    const void* cw, BwV2 cwv, const void* cb, BwV1 cb1,
    const void* cs, BwV3 csv, int64_t c_state_len,
    const void* cidx, int64_t cidx_s0, uint32_t cidx_dt, int64_t Hg, int64_t cwidth,
    const void* av, BwV2 a2, const void* bvt, BwV2 b2,
    const void* A_log, BwV1 al1, const void* dt_bias, BwV1 dt1,
    void* state, BwV4 stv,
    const void* sidx, BwV2 si, int64_t sw,
    const void* nacc, BwV1 na1,
    const void* cu, BwV1 cu1,
    const void* z, BwV3 zv, const void* nw, BwV1 nw1,
    void* o, BwV3 ov,
    void* oq, BwV2 oq2, void* osc, BwV2 osc2,
    int64_t n_seq, int64_t Hv, int64_t grp,
    float scale, float l2eps, float neps, float spthr, int nact,
    int sr_en, uint64_t sr_seed, uint32_t sr_hoff) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t n   = bid / Hv;
    const int64_t h   = bid % Hv;
    if (h >= Hv || n >= n_seq) return;

    const int tid = threadIdx.x;       /* 0..511 */
    const int e   = tid >> 2;          /* 0..127 v-row */
    const int q4  = tid & 3;           /* 0..3 lane within v-row */

    __shared__ GdnHeadMeta s_m;
    alignas(16) __shared__ float s_qn[128];
    alignas(16) __shared__ float s_kn[128];
    alignas(16) __shared__ float s_kgrp[ANCHOR ? 4 : 1][128];
    __shared__ float s_o[128];
    __shared__ float s_red[16];

    constexpr BwAnchorLayout kAl128(128, 128);
    static_assert(kAl128.groups == 4 && kAl128.fstr == 648 && kAl128.vb == 512 &&
                  kAl128.gb == 640 && kAl128.tmax == 16 && kAl128.mark == 16 * 648,
                  "BwAnchorLayout(128, 128) invariant");

    if (tid == 0) {
        GdnHeadMeta m {};
        m.valid = 0;
        /* Overlap A_log and dt_bias global loads with cu/nacc/sidx latency. */
        const float alog    = A_log   ? gdn_ld_f3(al1.dtype, A_log, h * al1.s0) : 0.0f;
        const float dtb     = dt_bias ? gdn_ld_f3(dt1.dtype, dt_bias, h * dt1.s0) : 0.0f;
        const int64_t bos   = gdn_ld_i2(cu1.dtype, cu, n * cu1.s0);
        const int64_t q_len = gdn_ld_i2(cu1.dtype, cu, (n + 1) * cu1.s0) - bos;
        const int64_t na    = nacc ? gdn_ld_i2(na1.dtype, nacc, n * na1.s0) : 1;
        const int64_t rd    = (na > 0) ? (na - 1) : 0;
        bool ok = (q_len > 0 || ANCHOR != 0);
        if constexpr (ANCHOR != 0) {
            if (q_len > kAl128.tmax || na > kAl128.tmax || na < 0) ok = false;
        }
        int64_t c_slot = n, c_off = 0;
        if constexpr (HAS_CONV != 0) {
            if (ok && q_len > 0) {
                c_slot = cidx ? gdn_ld_i2(cidx_dt, cidx, n * cidx_s0) : n;
                c_off  = nacc ? (na - 1) : 0;
                if (c_slot < 0 || c_off < 0 || c_off + cwidth - 1 > c_state_len) ok = false;
                if (cwidth > 1 && (cwidth - 2) + q_len > c_state_len) ok = false;
            }
        }
        int64_t slot_in = 0, col2 = 0, fb3 = 0, fb4 = 0, fb5 = 0;
        int dup_f = 0;
        if (ok) {
            if constexpr (ANCHOR != 0) {
                const int64_t c0 = gdn_ld_i2(si.dtype, sidx, at2(si, n, 0));
                const int64_t c1 = gdn_ld_i2(si.dtype, sidx, at2(si, n, 1));
                const int64_t c2 = gdn_ld_i2(si.dtype, sidx, at2(si, n, 2));
                const int64_t c3 = gdn_ld_i2(si.dtype, sidx, at2(si, n, 3));
                const int64_t c4 = gdn_ld_i2(si.dtype, sidx, at2(si, n, 4));
                const int64_t c5 = gdn_ld_i2(si.dtype, sidx, at2(si, n, 5));
                if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0 || c4 < 0 || c5 < 0) {
                    ok = false;
                } else {
                    fb3 = at4(stv, c3, h, 0, 0);
                    fb4 = at4(stv, c4, h, 0, 0);
                    fb5 = at4(stv, c5, h, 0, 0);
                    const float mkv = (SDT == 0)
                        ? static_cast<const float*>(state)[fb4 + kAl128.mark]
                        : bw::f16_to_f32(static_cast<const uint16_t*>(state)[fb4 + kAl128.mark]);
                    const int mk = static_cast<int>(mkv + 0.5f) - 1;
                    const int ac = 3 - ((mk >= 0 && mk <= 2) ? mk : 1);
                    slot_in = (ac == 1) ? c1 : ((ac == 2) ? c2 : c3);
                    col2 = c2;
                    dup_f = (c3 != c4 || c5 != c4) ? 1 : 0;
                }
            } else {
                slot_in = sidx ? gdn_ld_i2(si.dtype, sidx, at2(si, n, (rd < sw) ? rd : (sw - 1))) : n;
                if (slot_in < 0) ok = false;
            }
        }
        if (ok) {
            m.bos     = bos;
            m.q_len   = q_len;
            m.na      = na;
            m.c_slot  = c_slot;
            m.c_off   = c_off;
            m.slot_in = slot_in;
            m.col2    = col2;
            m.fbs[0]  = fb3;
            m.fbs[1]  = fb4;
            m.fbs[2]  = fb5;
            m.neg_eA  = -expf(alog);
            m.dtb     = dtb;
            m.dup_f   = dup_f;
            m.valid   = 1;
        }
        s_m = m;
    }
    __syncthreads();
    if (!s_m.valid) return;

    /* Coalesced 16-byte vector load of S[slot_in, h, e, 0..127] into 32 registers/thread. */
    float sr[32];
    {
        const int64_t row_in_off = at4(stv, s_m.slot_in, h, e, 0);
        if constexpr (SDT == 0) {
            const float* sp = static_cast<const float*>(state) + row_in_off;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const float4 v4 = *reinterpret_cast<const float4*>(sp + g * 16 + q4 * 4);
                sr[g * 4 + 0] = v4.x;
                sr[g * 4 + 1] = v4.y;
                sr[g * 4 + 2] = v4.z;
                sr[g * 4 + 3] = v4.w;
            }
        } else {
            const uint16_t* sp = static_cast<const uint16_t*>(state) + row_in_off;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 u4 = *reinterpret_cast<const uint4*>(sp + g * 32 + q4 * 8);
                sr[g * 8 + 0] = bw::f16_to_f32(static_cast<uint16_t>(u4.x & 0xFFFFu));
                sr[g * 8 + 1] = bw::f16_to_f32(static_cast<uint16_t>(u4.x >> 16));
                sr[g * 8 + 2] = bw::f16_to_f32(static_cast<uint16_t>(u4.y & 0xFFFFu));
                sr[g * 8 + 3] = bw::f16_to_f32(static_cast<uint16_t>(u4.y >> 16));
                sr[g * 8 + 4] = bw::f16_to_f32(static_cast<uint16_t>(u4.z & 0xFFFFu));
                sr[g * 8 + 5] = bw::f16_to_f32(static_cast<uint16_t>(u4.z >> 16));
                sr[g * 8 + 6] = bw::f16_to_f32(static_cast<uint16_t>(u4.w & 0xFFFFu));
                sr[g * 8 + 7] = bw::f16_to_f32(static_cast<uint16_t>(u4.w >> 16));
            }
        }
    }

    auto store_state_row = [&](int64_t dst_slot, bool do_sr, uint32_t smix) {
        const int64_t row_out_off = at4(stv, dst_slot, h, e, 0);
        if constexpr (SDT == 0) {
            (void)do_sr;
            (void)smix;
            float* sp = static_cast<float*>(state) + row_out_off;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                *reinterpret_cast<float4*>(sp + g * 16 + q4 * 4) =
                    make_float4(sr[g * 4 + 0], sr[g * 4 + 1], sr[g * 4 + 2], sr[g * 4 + 3]);
            }
        } else {
            uint16_t* sp = static_cast<uint16_t*>(state) + row_out_off;
            const uint32_t gh = static_cast<uint32_t>(h) + sr_hoff;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int k0 = g * 32 + q4 * 8;
                uint16_t h8[8];
                if (do_sr) {
                    uint16_t r16[8];
                    rad_philox_u16x8(sr_seed, smix, gh, static_cast<uint32_t>(e),
                                     static_cast<uint32_t>(k0 >> 3), r16);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        h8[j] = rad_f32_to_f16_sr(sr[g * 8 + j], r16[j]);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        h8[j] = bw::f32_to_f16(sr[g * 8 + j]);
                }
                const uint4 u4 = make_uint4(
                    static_cast<uint32_t>(h8[0]) | (static_cast<uint32_t>(h8[1]) << 16),
                    static_cast<uint32_t>(h8[2]) | (static_cast<uint32_t>(h8[3]) << 16),
                    static_cast<uint32_t>(h8[4]) | (static_cast<uint32_t>(h8[5]) << 16),
                    static_cast<uint32_t>(h8[6]) | (static_cast<uint32_t>(h8[7]) << 16));
                *reinterpret_cast<uint4*>(sp + k0) = u4;
            }
        }
    };

    /* Ensure all warps finish reading S[slot_in, ...] before any anchor mark/state write
     * (fixes WAR race when na == 0 and slot_in == c3 == fbs[0]). */
    __syncthreads();

    constexpr int64_t kFstr = kAl128.fstr;
    constexpr int64_t kVb   = kAl128.vb;
    constexpr int64_t kGb   = kAl128.gb;
    constexpr int64_t kMark = kAl128.mark;

    if constexpr (ANCHOR != 0) {
        const int64_t fb = s_m.fbs[1];
        const int64_t na = s_m.na;
        const int gi = e >> 5;
        for (int64_t t = 0; t < na; ++t) {
            const int64_t f = fb + t * kFstr;
            /* Coalesced load of all 4 groups x 128 K elements into SMEM (1 load/thread). */
            {
                const int g_ld = tid >> 7;
                const int d_ld = tid & 127;
                if constexpr (SDT == 0) {
                    s_kgrp[g_ld][d_ld] = static_cast<const float*>(state)[f + g_ld * 128 + d_ld];
                } else {
                    s_kgrp[g_ld][d_ld] = bw::f16_to_f32(static_cast<const uint16_t*>(state)[f + g_ld * 128 + d_ld]);
                }
            }
            __syncthreads();
            const float g_f = (SDT == 0)
                ? static_cast<const float*>(state)[f + kGb + 2 * gi]
                : bw::f16_to_f32(static_cast<const uint16_t*>(state)[f + kGb + 2 * gi]);
            const float b_f = (SDT == 0)
                ? static_cast<const float*>(state)[f + kGb + 2 * gi + 1]
                : bw::f16_to_f32(static_cast<const uint16_t*>(state)[f + kGb + 2 * gi + 1]);
            const float v_f = (SDT == 0)
                ? static_cast<const float*>(state)[f + kVb + e]
                : bw::f16_to_f32(static_cast<const uint16_t*>(state)[f + kVb + e]);
            const float dec = expf(g_f);
            float sk2 = 0.0f;
            if constexpr (SDT == 0) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int k0 = g * 16 + q4 * 4;
                    const float4 kn4 = *reinterpret_cast<const float4*>(&s_kgrp[gi][k0]);
                    sr[g * 4 + 0] *= dec; sk2 = fmaf(sr[g * 4 + 0], kn4.x, sk2);
                    sr[g * 4 + 1] *= dec; sk2 = fmaf(sr[g * 4 + 1], kn4.y, sk2);
                    sr[g * 4 + 2] *= dec; sk2 = fmaf(sr[g * 4 + 2], kn4.z, sk2);
                    sr[g * 4 + 3] *= dec; sk2 = fmaf(sr[g * 4 + 3], kn4.w, sk2);
                }
                sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 2);
                sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 1);
                const float uu = b_f * (v_f - sk2);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int k0 = g * 16 + q4 * 4;
                    const float4 kn4 = *reinterpret_cast<const float4*>(&s_kgrp[gi][k0]);
                    sr[g * 4 + 0] = fmaf(uu, kn4.x, sr[g * 4 + 0]);
                    sr[g * 4 + 1] = fmaf(uu, kn4.y, sr[g * 4 + 1]);
                    sr[g * 4 + 2] = fmaf(uu, kn4.z, sr[g * 4 + 2]);
                    sr[g * 4 + 3] = fmaf(uu, kn4.w, sr[g * 4 + 3]);
                }
            } else {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int k0 = g * 32 + q4 * 8;
                    const float4 kn0 = *reinterpret_cast<const float4*>(&s_kgrp[gi][k0 + 0]);
                    const float4 kn1 = *reinterpret_cast<const float4*>(&s_kgrp[gi][k0 + 4]);
                    sr[g * 8 + 0] *= dec; sk2 = fmaf(sr[g * 8 + 0], kn0.x, sk2);
                    sr[g * 8 + 1] *= dec; sk2 = fmaf(sr[g * 8 + 1], kn0.y, sk2);
                    sr[g * 8 + 2] *= dec; sk2 = fmaf(sr[g * 8 + 2], kn0.z, sk2);
                    sr[g * 8 + 3] *= dec; sk2 = fmaf(sr[g * 8 + 3], kn0.w, sk2);
                    sr[g * 8 + 4] *= dec; sk2 = fmaf(sr[g * 8 + 4], kn1.x, sk2);
                    sr[g * 8 + 5] *= dec; sk2 = fmaf(sr[g * 8 + 5], kn1.y, sk2);
                    sr[g * 8 + 6] *= dec; sk2 = fmaf(sr[g * 8 + 6], kn1.z, sk2);
                    sr[g * 8 + 7] *= dec; sk2 = fmaf(sr[g * 8 + 7], kn1.w, sk2);
                }
                sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 2);
                sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 1);
                const float uu = b_f * (v_f - sk2);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int k0 = g * 32 + q4 * 8;
                    const float4 kn0 = *reinterpret_cast<const float4*>(&s_kgrp[gi][k0 + 0]);
                    const float4 kn1 = *reinterpret_cast<const float4*>(&s_kgrp[gi][k0 + 4]);
                    sr[g * 8 + 0] = fmaf(uu, kn0.x, sr[g * 8 + 0]);
                    sr[g * 8 + 1] = fmaf(uu, kn0.y, sr[g * 8 + 1]);
                    sr[g * 8 + 2] = fmaf(uu, kn0.z, sr[g * 8 + 2]);
                    sr[g * 8 + 3] = fmaf(uu, kn0.w, sr[g * 8 + 3]);
                    sr[g * 8 + 4] = fmaf(uu, kn1.x, sr[g * 8 + 4]);
                    sr[g * 8 + 5] = fmaf(uu, kn1.y, sr[g * 8 + 5]);
                    sr[g * 8 + 6] = fmaf(uu, kn1.z, sr[g * 8 + 6]);
                    sr[g * 8 + 7] = fmaf(uu, kn1.w, sr[g * 8 + 7]);
                }
            }
            __syncthreads();
        }
        uint32_t smix = 0u;
        if constexpr (SDT == 1) {
            if (sr_en) {
                if (na > 0) {
                    const int64_t flast = fb + (na - 1) * kFstr;
                    const uint16_t* st16 = static_cast<const uint16_t*>(state);
                    smix = rad_gdn_sr_mix4(bw::f16_to_f32(st16[flast + kGb]),
                                           bw::f16_to_f32(st16[flast + kGb + 1]),
                                           bw::f16_to_f32(st16[flast]),
                                           bw::f16_to_f32(st16[flast + kVb]),
                                           static_cast<uint32_t>(na));
                } else {
                    smix = rad_gdn_sr_mix4(0.0f, 0.0f, 0.0f, 0.0f, 0u);
                }
            }
        }
        store_state_row(s_m.col2, (SDT == 1 && sr_en != 0), smix);
        if (tid == 0) {
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                if constexpr (SDT == 0)
                    static_cast<float*>(state)[s_m.fbs[c] + kMark] = static_cast<float>(c + 1);
                else
                    static_cast<uint16_t*>(state)[s_m.fbs[c] + kMark] = bw::f32_to_f16(static_cast<float>(c + 1));
            }
        }
        __syncthreads();
    }

    const int64_t hk    = h / grp;
    const int64_t bos   = s_m.bos;
    const int64_t q_len = s_m.q_len;
    const float neg_eA  = s_m.neg_eA;
    const float dtb     = s_m.dtb;

    for (int64_t t = 0; t < q_len; ++t) {
        const int64_t tok = bos + t;
        const float ra_raw = gdn_ld_f3(a2.dtype, av, at2(a2, tok, h));
        const float rb_raw = gdn_ld_f3(b2.dtype, bvt, at2(b2, tok, h));
        const float gv_t   = neg_eA * bw_gdn_softplus(ra_raw + dtb, spthr);
        const float bt_t   = bw_gdn_sigmoid(rb_raw);

        float qv_l = 0.0f, kv_l = 0.0f, ve = 0.0f;
        if constexpr (HAS_CONV != 0) {
            const int64_t c_slot = s_m.c_slot;
            const int64_t c_off  = s_m.c_off;
            if (tid < 128) {
                qv_l = bw_gdn_inline_conv_chain(cx, cx_dt, cxrow, cxcol, cw, cwv, cb, cb1,
                                                cs, csv, c_slot, c_off, bos, t,
                                                hk * 128 + tid, cwidth);
                kv_l = bw_gdn_inline_conv_chain(cx, cx_dt, cxrow, cxcol, cw, cwv, cb, cb1,
                                                cs, csv, c_slot, c_off, bos, t,
                                                Hg * 128 + hk * 128 + tid, cwidth);
            }
            if (q4 == 0) {
                ve = bw_gdn_inline_conv_chain(cx, cx_dt, cxrow, cxcol, cw, cwv, cb, cb1,
                                              cs, csv, c_slot, c_off, bos, t,
                                              2 * Hg * 128 + h * 128 + e, cwidth);
            }
        } else {
            if (tid < 128) {
                qv_l = gdn_ld_f3(qv.dtype, q, at3(qv, tok, hk, tid));
                kv_l = gdn_ld_f3(kv.dtype, k, at3(kv, tok, hk, tid));
            }
            if (q4 == 0) ve = gdn_ld_f3(vv.dtype, v, at3(vv, tok, h, e));
        }
        ve = __shfl_sync(0xFFFFFFFFu, ve, tid & 28);

        /* Fused 4-warp sq + sk L2 norm (only warps 0..3 hold q/k -> 2 barriers instead of 6). */
        if (tid < 128) {
            const float wsq = bw::warp_sum_f32(qv_l * qv_l);
            const float wsk = bw::warp_sum_f32(kv_l * kv_l);
            if ((tid & 31) == 0) {
                s_red[tid >> 5]       = wsq;
                s_red[4 + (tid >> 5)] = wsk;
            }
        }
        __syncthreads();
        if (tid < 128) {
            /* Match block_sum_f32<512> butterfly order ((p0+p2)+(p1+p3)) for bit-identical parity. */
            const float sq = (s_red[0] + s_red[2]) + (s_red[1] + s_red[3]);
            const float sk = (s_red[4] + s_red[6]) + (s_red[5] + s_red[7]);
            s_qn[tid] = qv_l * (rsqrtf(sq + l2eps) * scale);
            s_kn[tid] = kv_l * rsqrtf(sk + l2eps);
        }
        __syncthreads();

        if constexpr (ANCHOR != 0) {
            const int dup_f = s_m.dup_f;
            for (int c = 0; c < 3; ++c) {
                if (c != 1 && !dup_f) continue;
                const int64_t f = s_m.fbs[c] + t * kFstr;
                /* Write 4 groups x 128 K elements in parallel across all 512 threads! */
                {
                    const int g_st = tid >> 7;
                    const int d_st = tid & 127;
                    if constexpr (SDT == 0)
                        static_cast<float*>(state)[f + g_st * 128 + d_st] = s_kn[d_st];
                    else
                        static_cast<uint16_t*>(state)[f + g_st * 128 + d_st] = bw::f32_to_f16(s_kn[d_st]);
                }
                if (tid < 4) {
                    if constexpr (SDT == 0) {
                        static_cast<float*>(state)[f + kGb + 2 * tid]     = gv_t;
                        static_cast<float*>(state)[f + kGb + 2 * tid + 1] = bt_t;
                    } else {
                        static_cast<uint16_t*>(state)[f + kGb + 2 * tid]     = bw::f32_to_f16(gv_t);
                        static_cast<uint16_t*>(state)[f + kGb + 2 * tid + 1] = bw::f32_to_f16(bt_t);
                    }
                }
                if (q4 == 0) {
                    if constexpr (SDT == 0)
                        static_cast<float*>(state)[f + kVb + e] = ve;
                    else
                        static_cast<uint16_t*>(state)[f + kVb + e] = bw::f32_to_f16(ve);
                }
            }
            __syncthreads();
        }

        const float dec = expf(gv_t);
        float sk2 = 0.0f;
        float oe  = 0.0f;
        if constexpr (SDT == 0) {
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int k0 = g * 16 + q4 * 4;
                const float4 kn4 = *reinterpret_cast<const float4*>(&s_kn[k0]);
                sr[g * 4 + 0] *= dec; sk2 = fmaf(sr[g * 4 + 0], kn4.x, sk2);
                sr[g * 4 + 1] *= dec; sk2 = fmaf(sr[g * 4 + 1], kn4.y, sk2);
                sr[g * 4 + 2] *= dec; sk2 = fmaf(sr[g * 4 + 2], kn4.z, sk2);
                sr[g * 4 + 3] *= dec; sk2 = fmaf(sr[g * 4 + 3], kn4.w, sk2);
            }
            sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 2);
            sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 1);
            const float uu = bt_t * (ve - sk2);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int k0 = g * 16 + q4 * 4;
                const float4 kn4 = *reinterpret_cast<const float4*>(&s_kn[k0]);
                const float4 qn4 = *reinterpret_cast<const float4*>(&s_qn[k0]);
                sr[g * 4 + 0] = fmaf(uu, kn4.x, sr[g * 4 + 0]); oe = fmaf(sr[g * 4 + 0], qn4.x, oe);
                sr[g * 4 + 1] = fmaf(uu, kn4.y, sr[g * 4 + 1]); oe = fmaf(sr[g * 4 + 1], qn4.y, oe);
                sr[g * 4 + 2] = fmaf(uu, kn4.z, sr[g * 4 + 2]); oe = fmaf(sr[g * 4 + 2], qn4.z, oe);
                sr[g * 4 + 3] = fmaf(uu, kn4.w, sr[g * 4 + 3]); oe = fmaf(sr[g * 4 + 3], qn4.w, oe);
            }
        } else {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int k0 = g * 32 + q4 * 8;
                const float4 kn0 = *reinterpret_cast<const float4*>(&s_kn[k0 + 0]);
                const float4 kn1 = *reinterpret_cast<const float4*>(&s_kn[k0 + 4]);
                sr[g * 8 + 0] *= dec; sk2 = fmaf(sr[g * 8 + 0], kn0.x, sk2);
                sr[g * 8 + 1] *= dec; sk2 = fmaf(sr[g * 8 + 1], kn0.y, sk2);
                sr[g * 8 + 2] *= dec; sk2 = fmaf(sr[g * 8 + 2], kn0.z, sk2);
                sr[g * 8 + 3] *= dec; sk2 = fmaf(sr[g * 8 + 3], kn0.w, sk2);
                sr[g * 8 + 4] *= dec; sk2 = fmaf(sr[g * 8 + 4], kn1.x, sk2);
                sr[g * 8 + 5] *= dec; sk2 = fmaf(sr[g * 8 + 5], kn1.y, sk2);
                sr[g * 8 + 6] *= dec; sk2 = fmaf(sr[g * 8 + 6], kn1.z, sk2);
                sr[g * 8 + 7] *= dec; sk2 = fmaf(sr[g * 8 + 7], kn1.w, sk2);
            }
            sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 2);
            sk2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 1);
            const float uu = bt_t * (ve - sk2);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int k0 = g * 32 + q4 * 8;
                const float4 kn0 = *reinterpret_cast<const float4*>(&s_kn[k0 + 0]);
                const float4 kn1 = *reinterpret_cast<const float4*>(&s_kn[k0 + 4]);
                const float4 qn0 = *reinterpret_cast<const float4*>(&s_qn[k0 + 0]);
                const float4 qn1 = *reinterpret_cast<const float4*>(&s_qn[k0 + 4]);
                sr[g * 8 + 0] = fmaf(uu, kn0.x, sr[g * 8 + 0]); oe = fmaf(sr[g * 8 + 0], qn0.x, oe);
                sr[g * 8 + 1] = fmaf(uu, kn0.y, sr[g * 8 + 1]); oe = fmaf(sr[g * 8 + 1], qn0.y, oe);
                sr[g * 8 + 2] = fmaf(uu, kn0.z, sr[g * 8 + 2]); oe = fmaf(sr[g * 8 + 2], qn0.z, oe);
                sr[g * 8 + 3] = fmaf(uu, kn0.w, sr[g * 8 + 3]); oe = fmaf(sr[g * 8 + 3], qn0.w, oe);
                sr[g * 8 + 4] = fmaf(uu, kn1.x, sr[g * 8 + 4]); oe = fmaf(sr[g * 8 + 4], qn1.x, oe);
                sr[g * 8 + 5] = fmaf(uu, kn1.y, sr[g * 8 + 5]); oe = fmaf(sr[g * 8 + 5], qn1.y, oe);
                sr[g * 8 + 6] = fmaf(uu, kn1.z, sr[g * 8 + 6]); oe = fmaf(sr[g * 8 + 6], qn1.z, oe);
                sr[g * 8 + 7] = fmaf(uu, kn1.w, sr[g * 8 + 7]); oe = fmaf(sr[g * 8 + 7], qn1.w, oe);
            }
        }
        oe += __shfl_xor_sync(0xFFFFFFFFu, oe, 2);
        oe += __shfl_xor_sync(0xFFFFFFFFu, oe, 1);

        if constexpr (ANCHOR == 0) {
            const int64_t so = sidx ? gdn_ld_i2(si.dtype, sidx, at2(si, n, (t < sw) ? t : (sw - 1))) : n;
            if (so >= 0) {
                const uint32_t smix = (SDT == 1 && sr_en)
                    ? rad_gdn_sr_mix(ra_raw, rb_raw, static_cast<uint32_t>(t) + 1u)
                    : 0u;
                store_state_row(so, (SDT == 1 && sr_en != 0), smix);
            }
        }

        /* 1-barrier block RMSNorm across 16 warps (replaces 3-barrier block_sum_f32<512>). */
        {
            const float wsq2 = bw::warp_sum_f32((q4 == 0) ? (oe * oe) : 0.0f);
            if ((tid & 31) == 0) s_red[tid >> 5] = wsq2;
        }
        __syncthreads();
        if (q4 == 0) {
            /* Match block_sum_f32<512> fixed 16-warp butterfly order for bit-identical parity. */
            const float sq2 =
                (((s_red[0] + s_red[8])  + (s_red[4] + s_red[12])) +
                 ((s_red[2] + s_red[10]) + (s_red[6] + s_red[14]))) +
                (((s_red[1] + s_red[9])  + (s_red[5] + s_red[13])) +
                 ((s_red[3] + s_red[11]) + (s_red[7] + s_red[15])));
            const float sc = rsqrtf(sq2 * (1.0f / 128.0f) + neps);
            float rv = oe * sc;
            if (nw) rv *= gdn_ld_f3(nw1.dtype, nw, e * nw1.s0);
            if (z) {
                const float zz = gdn_ld_f3(zv.dtype, z, at3(zv, tok, h, e));
                rv *= (nact == 1 ? bw_gdn_sigmoid(zz) : bw_gdn_silu(zz));
            }
            const float o_stored = gdn_round_f3(ov.dtype, rv);
            gdn_st_f3(ov.dtype, o, at3(ov, tok, h, e), rv);
            s_o[e] = o_stored;
        }
        __syncthreads();

        if (oq && osc) {
            const float qmax = (oq2.dtype == RAD_I8) ? 127.0f : 448.0f;
            {
                const float wam = bw::warp_max_f32((q4 == 0) ? fabsf(s_o[e]) : 0.0f);
                if ((tid & 31) == 0) s_red[tid >> 5] = wam;
            }
            __syncthreads();
            if (q4 == 0) {
                float am = 0.0f;
#pragma unroll
                for (int w = 0; w < 16; ++w) am = fmaxf(am, s_red[w]);
                const float qsc  = (am > 0.0f) ? (am * (1.0f / qmax)) : 1.0f;
                float qinv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                if (!isfinite(qinv)) qinv = 0.0f;
                const int64_t qb = tok * oq2.s0;
                float c = s_o[e] * qinv;
                if (c > qmax)  c = qmax;
                if (c < -qmax) c = -qmax;
                if (oq2.dtype == RAD_I8) {
                    const float qv_f = isnan(c) ? 0.0f : rintf(c);
                    static_cast<int8_t*>(oq)[qb + (h * 128 + e) * oq2.s1] = static_cast<int8_t>(qv_f);
                } else {
                    static_cast<uint8_t*>(oq)[qb + (h * 128 + e) * oq2.s1] = bw::f32_to_fp8e4m3(c);
                }
                if (e == 0) {
                    gdn_st_f3(osc2.dtype, osc, tok * osc2.s0 + h * osc2.s1, qsc);
                }
            }
            __syncthreads();
        }
    }
}

/* Register-resident sm_120 decode recurrence for K <= 128, V <= 128 (ZERO SCRATCH!):
 *   Templatized on K_FIXED (64, 128, or 0 for runtime K) to eliminate .local DRAM spills!
 *   1D grid over (n_seq * Hv) eliminates gridDim.y == 65535 cap. */
template <int K_FIXED>
__global__ void bw_gdn_recurrent_update_fast_kernel(
    const void* q, BwV3 qv, const void* k, BwV3 kv, const void* v, BwV3 vv,
    const void* cx, uint32_t cx_dt, int64_t cxrow, int64_t cxcol,
    const void* cw, BwV2 cwv, const void* cb, bw::TensorView cbv,
    const void* cs, BwV3 csv, int64_t c_state_len,
    const void* cidx, int64_t cidx_s0, uint32_t cidx_dt, int64_t Hg, int64_t cwidth,
    const void* av, BwV2 a2, const void* bvt, BwV2 b2,
    const void* A_log, bw::TensorView alv, const void* dt_bias, bw::TensorView dtv,
    void* state, BwV4 stv,
    const void* sidx, BwV2 si, int64_t sw,
    const void* nacc, bw::TensorView nav,
    const void* cu, bw::TensorView cuv,
    const void* z, BwV3 zv, const void* nw, bw::TensorView nwv,
    void* o, BwV3 ov,
    void* oq, bw::TensorView oqv, void* osc, bw::TensorView oscv,
    const void* par, bw::TensorView pv,
    int64_t n_seq, int64_t Hv, int64_t grp, int64_t K_rt, int64_t V,
    float scale, float l2eps, float neps, float spthr, int nact, int anchor,
    int sr_en, uint64_t sr_seed, uint32_t sr_hoff) {
    const int64_t K   = (K_FIXED > 0) ? K_FIXED : K_rt;
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t n   = bid / Hv;
    const int64_t h   = bid % Hv;
    if (h >= Hv || n >= n_seq) return;

    const int64_t hk    = h / grp;
    const int64_t bos   = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n));
    const int64_t q_len = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, n + 1)) - bos;
    if (q_len <= 0 && !anchor) return;
    if (par != nullptr && q_len > kMaxTree) return;

    const int64_t na = nacc ? bw::ld_int(nav.dtype, nacc, bw::offlin(nav, n)) : 1;
    const int64_t rd = (na > 0) ? (na - 1) : 0;

    BwAnchorLayout al(K, V);
    if (anchor && (q_len > al.tmax || na > al.tmax || na < 0)) return;

    int64_t c_slot = n, c_off = 0;
    if (cx && q_len > 0) {
        c_slot = cidx ? bw::ld_int(cidx_dt, cidx, n * cidx_s0) : n;
        c_off  = nacc ? (na - 1) : 0;
        if (c_slot < 0 || c_off < 0 || c_off + cwidth - 1 > c_state_len) return;
        if (cwidth > 1 && (cwidth - 2) + q_len > c_state_len) return;
    }

    int64_t col[6] = { 0, 0, 0, 0, 0, 0 };
    int64_t slot_in = 0;
    if (anchor) {
        for (int c = 0; c < 6; ++c) col[c] = bw::ld_int(si.dtype, sidx, at2(si, n, c));
        for (int c = 0; c < 6; ++c) if (col[c] < 0) return;
        const int64_t fb0 = at4(stv, col[4], h, 0, 0);
        const int m = static_cast<int>(bw::ld_dt(stv.dtype, state, fb0 + al.mark) + 0.5f) - 1;
        const int ac = 3 - ((m >= 0 && m <= 2) ? m : 1);
        slot_in = col[ac];
    } else {
        slot_in = sidx ? bw::ld_int(si.dtype, sidx, at2(si, n, (rd < sw) ? rd : (sw - 1))) : n;
        if (slot_in < 0) return;
    }

    const int64_t fb = anchor ? at4(stv, col[4], h, 0, 0) : 0;
    const int64_t fbs[3] = {
        anchor ? at4(stv, col[3], h, 0, 0) : 0,
        fb,
        anchor ? at4(stv, col[5], h, 0, 0) : 0
    };
    const bool dup_f = anchor && (col[3] != col[4] || col[5] != col[4]);

    const int tid = threadIdx.x;
    const bool e_ok = (tid < V);
    const int64_t e = static_cast<int64_t>(tid);

    constexpr int kArr = (K_FIXED > 0) ? K_FIXED : 128;
    float sr[kArr];
    if (e_ok) {
        if constexpr (K_FIXED > 0) {
#pragma unroll
            for (int d = 0; d < K_FIXED; ++d) sr[d] = bw::ld_dt(stv.dtype, state, at4(stv, slot_in, h, e, d));
        } else {
            for (int64_t d = 0; d < K; ++d) sr[d] = bw::ld_dt(stv.dtype, state, at4(stv, slot_in, h, e, d));
        }
    }

    __shared__ float s_qn[128];
    __shared__ float s_kn[128];
    __shared__ float s_o[128];
    /* Low-rank tree storage in SMEM (16.5 KB total, zero global scratch!). */
    __shared__ float   s_kn_tree[kMaxTree][128];
    __shared__ float   s_g_tree[kMaxTree];
    __shared__ int32_t s_par_tree[kMaxTree];

    auto replay_tok = [&](int64_t f) {
        const int64_t gi = e >> 5;
        if (e_ok) {
            const float g_f = bw::ld_dt(stv.dtype, state, f + al.gb + 2 * gi);
            const float b_f = bw::ld_dt(stv.dtype, state, f + al.gb + 2 * gi + 1);
            const float v_f = bw::ld_dt(stv.dtype, state, f + al.vb + e);
            const float dec = expf(g_f);
            float sk2 = 0.0f;
            if constexpr (K_FIXED > 0) {
#pragma unroll
                for (int d = 0; d < K_FIXED; ++d) {
                    const float kd = bw::ld_dt(stv.dtype, state, f + gi * K + d);
                    sr[d] *= dec;
                    sk2 = fmaf(sr[d], kd, sk2);
                }
                const float uu = b_f * (v_f - sk2);
#pragma unroll
                for (int d = 0; d < K_FIXED; ++d) {
                    const float kd = bw::ld_dt(stv.dtype, state, f + gi * K + d);
                    sr[d] = fmaf(uu, kd, sr[d]);
                }
            } else {
                for (int64_t d = 0; d < K; ++d) {
                    const float kd = bw::ld_dt(stv.dtype, state, f + gi * K + d);
                    sr[d] *= dec;
                    sk2 = fmaf(sr[d], kd, sk2);
                }
                const float uu = b_f * (v_f - sk2);
                for (int64_t d = 0; d < K; ++d) {
                    const float kd = bw::ld_dt(stv.dtype, state, f + gi * K + d);
                    sr[d] = fmaf(uu, kd, sr[d]);
                }
            }
        }
        __syncthreads();
    };

    /* Ensure all lanes finish reading `state[fb0 + al.mark]` and `slot_in` before tid==0 writes
     * new marks (fixes na==0 intra-CTA WAR race). */
    __syncthreads();

    if (anchor) {
        for (int64_t t = 0; t < na; ++t) replay_tok(fb + t * al.fstr);
        if (e_ok) {
            if (sr_en && stv.dtype == RAD_F16) {
                const int64_t flast = fb + (na - 1) * al.fstr;
                const uint32_t smix = (na > 0)
                    ? rad_gdn_sr_mix4(bw::ld_dt(stv.dtype, state, flast + al.gb),
                                      bw::ld_dt(stv.dtype, state, flast + al.gb + 1),
                                      bw::ld_dt(stv.dtype, state, flast),
                                      bw::ld_dt(stv.dtype, state, flast + al.vb),
                                      static_cast<uint32_t>(na))
                    : rad_gdn_sr_mix4(0.0f, 0.0f, 0.0f, 0.0f, 0u);
                uint16_t* sp = static_cast<uint16_t*>(state);
                const uint32_t gh = static_cast<uint32_t>(h) + sr_hoff;
                for (int64_t d0 = 0; d0 < K; d0 += 8) {
                    uint16_t r16[8];
                    rad_philox_u16x8(sr_seed, smix, gh, static_cast<uint32_t>(e),
                                     static_cast<uint32_t>(d0 >> 3), r16);
                    const int64_t lim = (K - d0 < 8) ? (K - d0) : 8;
                    for (int64_t j = 0; j < lim; ++j)
                        sp[at4(stv, col[2], h, e, d0 + j)] =
                            rad_f32_to_f16_sr(sr[d0 + j], r16[j]);
                }
            } else if constexpr (K_FIXED > 0) {
#pragma unroll
                for (int d = 0; d < K_FIXED; ++d)
                    bw::st_dt(stv.dtype, state, at4(stv, col[2], h, e, d), sr[d]);
            } else {
                for (int64_t d = 0; d < K; ++d)
                    bw::st_dt(stv.dtype, state, at4(stv, col[2], h, e, d), sr[d]);
            }
        }
        if (tid == 0) {
            for (int c = 0; c < 3; ++c)
                bw::st_dt(stv.dtype, state, fbs[c] + al.mark, static_cast<float>(c + 1));
        }
        __syncthreads();
    }

    const bool tree = (par != nullptr && q_len > 0);
    if (tree && anchor && e_ok) {
        /* Reload rounded committed state matching ref_gdn.cpp:886-888. */
        if constexpr (K_FIXED > 0) {
#pragma unroll
            for (int d = 0; d < K_FIXED; ++d)
                sr[d] = bw::ld_dt(stv.dtype, state, at4(stv, col[2], h, e, d));
        } else {
            for (int64_t d = 0; d < K; ++d)
                sr[d] = bw::ld_dt(stv.dtype, state, at4(stv, col[2], h, e, d));
        }
    }
    __syncthreads();

    float u_tree[kMaxTree];

    const float alog = A_log   ? bw::ld_dt(alv.dtype, A_log, h * bw::laststride(alv)) : 0.0f;
    const float dtb  = dt_bias ? bw::ld_dt(dtv.dtype, dt_bias, h * bw::laststride(dtv)) : 0.0f;
    const float neg_eA = -expf(alog);
    const int64_t nws = nw ? bw::laststride(nwv) : 1;

    for (int64_t t = 0; t < q_len; ++t) {
        const int64_t tok = bos + t;
        const float ra_raw = bw::ld_dt(a2.dtype, av, at2(a2, tok, h));
        const float rb_raw = bw::ld_dt(b2.dtype, bvt, at2(b2, tok, h));
        const float gv_t = neg_eA * bw_gdn_softplus(ra_raw + dtb, spthr);
        const float bt_t = bw_gdn_sigmoid(rb_raw);

        /* Load or inline-convolve q, k, v for token `tok`. */
        float qv_l = 0.0f, kv_l = 0.0f, ve = 0.0f;
        if (cx) {
            if (tid < K) {
                qv_l = bw_gdn_inline_conv(cx, cx_dt, cxrow, cxcol, cw, cwv, cb, cbv,
                                          cs, csv, c_slot, c_off, par, pv, bos, t,
                                          hk * K + tid, cwidth);
                kv_l = bw_gdn_inline_conv(cx, cx_dt, cxrow, cxcol, cw, cwv, cb, cbv,
                                          cs, csv, c_slot, c_off, par, pv, bos, t,
                                          Hg * K + hk * K + tid, cwidth);
            }
            if (e_ok) {
                ve = bw_gdn_inline_conv(cx, cx_dt, cxrow, cxcol, cw, cwv, cb, cbv,
                                        cs, csv, c_slot, c_off, par, pv, bos, t,
                                        2 * Hg * K + h * V + e, cwidth);
            }
        } else {
            if (tid < K) {
                qv_l = bw::ld_dt(qv.dtype, q, at3(qv, tok, hk, tid));
                kv_l = bw::ld_dt(kv.dtype, k, at3(kv, tok, hk, tid));
            }
            if (e_ok) ve = bw::ld_dt(vv.dtype, v, at3(vv, tok, h, e));
        }

        /* L2-normalize q & k across 128 threads. */
        const float sq = bw::block_sum_f32<128>(qv_l * qv_l);
        const float sk = bw::block_sum_f32<128>(kv_l * kv_l);
        const float qs = rsqrtf(sq + l2eps) * scale;
        const float ks = rsqrtf(sk + l2eps);
        if (tid < K) {
            s_qn[tid] = qv_l * qs;
            s_kn[tid] = kv_l * ks;
        }
        __syncthreads();

        if (anchor) {
            for (int c = 0; c < 3; ++c) {
                if (c != 1 && !dup_f) continue;
                const int64_t f = fbs[c] + t * al.fstr;
                for (int64_t gi = 0; gi < al.groups; ++gi) {
                    if (tid < K) bw::st_dt(stv.dtype, state, f + gi * K + tid, s_kn[tid]);
                    if (tid == 0) {
                        bw::st_dt(stv.dtype, state, f + al.gb + 2 * gi,     gv_t);
                        bw::st_dt(stv.dtype, state, f + al.gb + 2 * gi + 1, bt_t);
                    }
                }
                if (e_ok) bw::st_dt(stv.dtype, state, f + al.vb + e, ve);
            }
            __syncthreads();
        }

        float oe = 0.0f;
        if (tree) {
            /* Low-rank tree recurrence: S_t = exp(G_t) S_0 + sum_{a in path(t)} exp(G_t - G_a) u_a k_a^T.
             * Under anchor mode, round (k_t, g_t, beta_t, v_t) through state->dtype to match replay(). */
            const float gt_use = anchor ? bw::round_dt(stv.dtype, gv_t) : gv_t;
            const float bt_use = anchor ? bw::round_dt(stv.dtype, bt_t) : bt_t;
            const float ve_use = anchor ? bw::round_dt(stv.dtype, ve)   : ve;
            const int32_t p = static_cast<int32_t>(bw_tree_parent(par, pv, bos, t));
            if (tid < K) {
                s_kn_tree[t][tid] = anchor ? bw::round_dt(stv.dtype, s_kn[tid]) : s_kn[tid];
            }
            if (tid == 0) {
                s_par_tree[t] = p;
                s_g_tree[t]   = gt_use;
            }
            __syncthreads();

            /* (1) Compute (e^{g_t} S_p k_t)_e = e^{G_t} (S_0 k_t)_e + sum_{a in path(p)} exp(sum_{u in (a..t]} g_u) u_{a,e} (k_a . k_t).
             * Accumulating per-node g_acc upward avoids (-inf)-(-inf) NaN and large-g subtraction absorption! */
            float sk0 = 0.0f;
            if (e_ok) {
                if constexpr (K_FIXED > 0) {
#pragma unroll
                    for (int d = 0; d < K_FIXED; ++d) sk0 = fmaf(sr[d], s_kn_tree[t][d], sk0);
                } else {
                    for (int64_t d = 0; d < K; ++d) sk0 = fmaf(sr[d], s_kn_tree[t][d], sk0);
                }
            }
            float sk_e = 0.0f;
            float g_acc = gt_use;
            for (int32_t a = p; a >= 0; a = s_par_tree[a]) {
                const float prod = (tid < K) ? (s_kn_tree[a][tid] * s_kn_tree[t][tid]) : 0.0f;
                const float dot_ak = bw::block_sum_f32<128>(prod);
                if (e_ok) sk_e = fmaf(expf(g_acc) * dot_ak, u_tree[a], sk_e);
                g_acc += s_g_tree[a];
            }
            const float dec_root = expf(g_acc);
            if (e_ok) {
                sk_e = fmaf(dec_root, sk0, sk_e);
                u_tree[t] = bt_use * (ve_use - sk_e);
            }

            /* (2) Compute output o_{t,e} = (S_t q_t)_e. */
            if (e_ok) {
                float sq0 = 0.0f;
                if constexpr (K_FIXED > 0) {
#pragma unroll
                    for (int d = 0; d < K_FIXED; ++d) sq0 = fmaf(sr[d], s_qn[d], sq0);
                } else {
                    for (int64_t d = 0; d < K; ++d) sq0 = fmaf(sr[d], s_qn[d], sq0);
                }
                oe = dec_root * sq0;
            }
            float g_acc_q = 0.0f;
            for (int32_t a = static_cast<int32_t>(t); a >= 0; a = s_par_tree[a]) {
                const float prod = (tid < K) ? (s_kn_tree[a][tid] * s_qn[tid]) : 0.0f;
                const float dot_aq = bw::block_sum_f32<128>(prod);
                if (e_ok) oe = fmaf(expf(g_acc_q) * dot_aq, u_tree[a], oe);
                g_acc_q += s_g_tree[a];
            }

            /* (3) If per_candidate mode on tree, materialize S_t[e, d] with hoisted expf(g_acc). */
            if (!anchor) {
                const int64_t so = sidx ? bw::ld_int(si.dtype, sidx, at2(si, n, (t < sw) ? t : (sw - 1))) : n;
                if (so >= 0 && e_ok) {
                    float coef[kMaxTree];
                    float g_acc_m = 0.0f;
                    for (int32_t a = static_cast<int32_t>(t); a >= 0; a = s_par_tree[a]) {
                        coef[a] = expf(g_acc_m) * u_tree[a];
                        g_acc_m += s_g_tree[a];
                    }
                    if (sr_en && stv.dtype == RAD_F16) {
                        const uint32_t smix = rad_gdn_sr_mix(ra_raw, rb_raw,
                                                             static_cast<uint32_t>(t) + 1u);
                        uint16_t* sp = static_cast<uint16_t*>(state);
                        const uint32_t gh = static_cast<uint32_t>(h) + sr_hoff;
                        for (int64_t d0 = 0; d0 < K; d0 += 8) {
                            uint16_t r16[8];
                            rad_philox_u16x8(sr_seed, smix, gh, static_cast<uint32_t>(e),
                                             static_cast<uint32_t>(d0 >> 3), r16);
                            const int64_t lim = (K - d0 < 8) ? (K - d0) : 8;
                            for (int64_t j = 0; j < lim; ++j) {
                                const int64_t d = d0 + j;
                                float sv = dec_root * sr[d];
                                for (int32_t a = static_cast<int32_t>(t); a >= 0; a = s_par_tree[a])
                                    sv = fmaf(coef[a], s_kn_tree[a][d], sv);
                                sp[at4(stv, so, h, e, d)] = rad_f32_to_f16_sr(sv, r16[j]);
                            }
                        }
                    } else if constexpr (K_FIXED > 0) {
#pragma unroll
                        for (int d = 0; d < K_FIXED; ++d) {
                            float sv = dec_root * sr[d];
                            for (int32_t a = static_cast<int32_t>(t); a >= 0; a = s_par_tree[a])
                                sv = fmaf(coef[a], s_kn_tree[a][d], sv);
                            bw::st_dt(stv.dtype, state, at4(stv, so, h, e, d), sv);
                        }
                    } else {
                        for (int64_t d = 0; d < K; ++d) {
                            float sv = dec_root * sr[d];
                            for (int32_t a = static_cast<int32_t>(t); a >= 0; a = s_par_tree[a])
                                sv = fmaf(coef[a], s_kn_tree[a][d], sv);
                            bw::st_dt(stv.dtype, state, at4(stv, so, h, e, d), sv);
                        }
                    }
                }
            }
        } else {
            if (e_ok) {
                const float dec = expf(gv_t);
                float sk2 = 0.0f;
                if constexpr (K_FIXED > 0) {
#pragma unroll
                    for (int d = 0; d < K_FIXED; ++d) {
                        sr[d] *= dec;
                        sk2 = fmaf(sr[d], s_kn[d], sk2);
                    }
                    const float uu = bt_t * (ve - sk2);
#pragma unroll
                    for (int d = 0; d < K_FIXED; ++d) {
                        sr[d] = fmaf(uu, s_kn[d], sr[d]);
                        oe    = fmaf(sr[d], s_qn[d], oe);
                    }
                } else {
                    for (int64_t d = 0; d < K; ++d) {
                        sr[d] *= dec;
                        sk2 = fmaf(sr[d], s_kn[d], sk2);
                    }
                    const float uu = bt_t * (ve - sk2);
                    for (int64_t d = 0; d < K; ++d) {
                        sr[d] = fmaf(uu, s_kn[d], sr[d]);
                        oe    = fmaf(sr[d], s_qn[d], oe);
                    }
                }
            }
            if (!anchor) {
                const int64_t so = sidx ? bw::ld_int(si.dtype, sidx, at2(si, n, (t < sw) ? t : (sw - 1))) : n;
                if (so >= 0 && e_ok) {
                    if (sr_en && stv.dtype == RAD_F16) {
                        const uint32_t smix = rad_gdn_sr_mix(ra_raw, rb_raw,
                                                             static_cast<uint32_t>(t) + 1u);
                        uint16_t* sp = static_cast<uint16_t*>(state);
                        const uint32_t gh = static_cast<uint32_t>(h) + sr_hoff;
                        for (int64_t d0 = 0; d0 < K; d0 += 8) {
                            uint16_t r16[8];
                            rad_philox_u16x8(sr_seed, smix, gh, static_cast<uint32_t>(e),
                                             static_cast<uint32_t>(d0 >> 3), r16);
                            const int64_t lim = (K - d0 < 8) ? (K - d0) : 8;
                            for (int64_t j = 0; j < lim; ++j)
                                sp[at4(stv, so, h, e, d0 + j)] =
                                    rad_f32_to_f16_sr(sr[d0 + j], r16[j]);
                        }
                    } else if constexpr (K_FIXED > 0) {
#pragma unroll
                        for (int d = 0; d < K_FIXED; ++d)
                            bw::st_dt(stv.dtype, state, at4(stv, so, h, e, d), sr[d]);
                    } else {
                        for (int64_t d = 0; d < K; ++d)
                            bw::st_dt(stv.dtype, state, at4(stv, so, h, e, d), sr[d]);
                    }
                }
            }
        }

        /* Folded gated RMSNorm over head's V channels. */
        const float sq2 = bw::block_sum_f32<128>(e_ok ? (oe * oe) : 0.0f);
        const float sc  = rsqrtf(sq2 / static_cast<float>(V) + neps);
        float o_stored = 0.0f;
        if (e_ok) {
            float rv = oe * sc;
            if (nw) rv *= bw::ld_dt(nwv.dtype, nw, e * nws);
            if (z) {
                const float zz = bw::ld_dt(zv.dtype, z, at3(zv, tok, h, e));
                rv *= (nact == 1 ? bw_gdn_sigmoid(zz) : bw_gdn_silu(zz));
            }
            o_stored = bw::round_dt(ov.dtype, rv);
            bw::st_dt(ov.dtype, o, at3(ov, tok, h, e), rv);
            s_o[tid] = o_stored;
        }
        __syncthreads();

        /* Optional block quantiser over stored `o` (RAD_I8 qmax=127 OR RAD_F8E4M3 qmax=448). */
        if (oq && osc) {
            const float qmax = (oqv.dtype == RAD_I8) ? 127.0f : 448.0f;
            const float am   = bw::block_max_f32<128>(e_ok ? fabsf(s_o[tid]) : 0.0f);
            const float qsc = (am > 0.0f) ? (am * (1.0f / qmax)) : 1.0f;
            float qinv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
            if (!isfinite(qinv)) qinv = 0.0f;
            if (e_ok) {
                const int64_t qb = bw::rowoff(oqv, tok, Hv * V), qs = bw::laststride(oqv);
                float c = s_o[tid] * qinv;
                if (c > qmax)  c = qmax;
                if (c < -qmax) c = -qmax;
                if (oqv.dtype == RAD_I8) {
                    const float qv_f = isnan(c) ? 0.0f : rintf(c);
                    static_cast<int8_t*>(oq)[qb + (h * V + e) * qs] = static_cast<int8_t>(qv_f);
                } else {
                    bw::st_dt(oqv.dtype, oq, qb + (h * V + e) * qs, c);
                }
            }
            if (tid == 0) {
                bw::st_dt(oscv.dtype, osc, bw::rowoff(oscv, tok, Hv) + h * bw::laststride(oscv), qsc);
            }
        }
        __syncthreads();
    }
}

/* ================================================================== 6. gdn_gated_rmsnorm */

__device__ __forceinline__ int64_t bw_gate_rowoff(const bw::TensorView& v, int64_t r, int64_t ch) {
    if (v.rank == 2 && ch > 0 && v.shape[1] != ch && (v.shape[1] % ch) == 0) {
        const int64_t heads = v.shape[1] / ch;
        return (r / heads) * v.stride[0] + (r % heads) * ch * v.stride[1];
    }
    return bw::rowoff(v, r, ch);
}

__global__ void bw_gdn_gated_rmsnorm_kernel(const void* x, bw::TensorView xv,
                                            const void* z, bw::TensorView zv,
                                            const void* w, bw::TensorView wv,
                                            void* o, bw::TensorView ov,
                                            int64_t rows, int64_t ch, float eps, int act) {
    const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (r >= rows) return;

    const int64_t xb = bw::rowoff(xv, r, ch), zb = bw_gate_rowoff(zv, r, ch), ob = bw::rowoff(ov, r, ch);
    const int64_t xs = bw::laststride(xv), zs = bw::laststride(zv), os = bw::laststride(ov);
    const int64_t ws = bw::laststride(wv);

    float ss = 0.0f;
    for (int64_t i = lane; i < ch; i += 32) {
        const float u = bw::ld_dt(xv.dtype, x, xb + i * xs);
        ss = fmaf(u, u, ss);
    }
    ss = bw::warp_sum_f32(ss);
    const float sc = rsqrtf(ss / static_cast<float>(ch) + eps);
    for (int64_t i = lane; i < ch; i += 32) {
        const float u  = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float zz = bw::ld_dt(zv.dtype, z, zb + i * zs);
        const float ww = bw::ld_dt(wv.dtype, w, i * ws);
        const float g  = (act == 1) ? bw_gdn_sigmoid(zz) : bw_gdn_silu(zz);
        bw::st_dt(ov.dtype, o, ob + i * os, u * sc * ww * g);
    }
}

/* ================================================================== 7. conv1d_dw */

__global__ void bw_conv1d_dw_kernel(const void* x, bw::TensorView xv,
                                    const void* wt, bw::TensorView wv,
                                    const void* cu, bw::TensorView cuv,
                                    const void* b, bw::TensorView bv,
                                    void* y, bw::TensorView yv,
                                    int64_t S, int64_t Mx, int64_t My, int64_t C, int64_t K, int64_t cdiv) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= My * C) return;
    const int64_t t = idx / C;
    const int64_t c = idx % C;

    /* Binary search cu_seqlens on device to find segment containing row t (zero host sync!). */
    const int64_t c_end = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, S));
    const int64_t c_beg = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, 0));
    if ((c_beg % cdiv) != 0 || (c_end % cdiv) != 0) return;
    const int64_t t_end = c_end / cdiv;
    const int64_t t_beg = c_beg / cdiv;
    if (t < t_beg || t >= t_end) return;

    int64_t lo = 0, hi = S - 1;
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) >> 1;
        if (bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, mid)) / cdiv <= t) lo = mid;
        else hi = mid - 1;
    }
    const int64_t cu0 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, lo));
    const int64_t cu1 = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, lo + 1));
    if ((cu0 % cdiv) != 0 || (cu1 % cdiv) != 0) return;
    const int64_t t0 = cu0 / cdiv;
    const int64_t t1 = cu1 / cdiv;
    if (t < t0 || t >= t1) return;

    const int64_t xs = bw::laststride(xv);
    const int64_t wb = bw::rowoff(wv, c, K), ws = bw::laststride(wv);
    float acc = 0.0f;
    for (int64_t j = 0; j < K; ++j) {
        const int64_t tt = t - (K - 1) + j;
        if (tt < t0 || tt >= Mx) continue;
        acc = fmaf(bw::ld_dt(xv.dtype, x, bw::rowoff(xv, tt, C) + c * xs),
                   bw::ld_dt(wv.dtype, wt, wb + j * ws), acc);
    }
    if (b) acc += bw::ld_dt(bv.dtype, b, c * bw::laststride(bv));
    bw::st_dt(yv.dtype, y, bw::rowoff(yv, t, C) + c * bw::laststride(yv), acc);
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int bw_rad_gdn_conv_prep(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 16) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *w = &a->t[1], *cs = &a->t[5], *cu = &a->t[6];
    const RadTensor *q = &a->t[11], *k = &a->t[12], *v = &a->t[13];
    const RadTensor *g = &a->t[14], *beta = &a->t[15];
    const RadTensor *bias    = rad_arg_in(a, 2);
    const RadTensor *A_log   = rad_arg_in(a, 3);
    const RadTensor *dt_bias = rad_arg_in(a, 4);
    const RadTensor *ta      = rad_arg_in(a, 7);
    const RadTensor *tb      = rad_arg_in(a, 8);
    const RadTensor *sidx    = rad_arg_in(a, 9);
    const RadTensor *hini    = rad_arg_in(a, 10);
    if (!x->data || !w->data || !cu->data || !q->data || !k->data || !v->data ||
        !g->data || !beta->data)
        return RAD_E_INVAL;
    if ((ta != nullptr) != (tb != nullptr)) return RAD_E_INVAL;

    const int64_t K     = rad_args_geti_or(a, "head_k", 0);
    const int64_t V     = rad_args_geti_or(a, "head_v", 0);
    const int64_t chunk = rad_args_geti_or(a, "chunk", 0);
    const int64_t width = rad_args_geti_or(a, "conv_width", 0);
    const float l2eps   = static_cast<float>(rad_args_getf_or(a, "l2_eps", 1e-6));
    const float spthr   = static_cast<float>(rad_args_getf_or(a, "softplus_thr", 20.0));
    if (K <= 0 || V <= 0 || chunk <= 0 || width <= 0 || width - 1 > kConvHistMax) return RAD_E_SHAPE;

    const int64_t N = rad_tensor_numel(cu) - 1;
    const int64_t T = (q->rank >= 3) ? q->shape[0] : (v->rank >= 3 ? v->shape[0] : g->shape[0]);
    if (N <= 0 || T <= 0) return RAD_E_SHAPE;
    const int64_t Hg = rad_tensor_numel(q) / (T * K);
    const int64_t H  = rad_tensor_numel(v) / (T * V);
    if (Hg <= 0 || H <= 0 || (H % Hg) != 0) return RAD_E_SHAPE;
    const int64_t conv_dim = 2 * Hg * K + H * V;
    if (rad_tensor_numel(w) < conv_dim * width || rad_tensor_numel(g) < T * H ||
        rad_tensor_numel(beta) < T * H)
        return RAD_E_SHAPE;

    const int64_t xrow = (x->rank >= 2) ? x->stride[x->rank - 2] : (conv_dim + (ta ? 0 : 2 * H));
    const int64_t xcol = (x->rank > 0) ? x->stride[x->rank - 1] : 1;
    const int64_t state_len = (cs->rank >= 3) ? cs->shape[cs->rank - 1] : ((width > 1) ? (width - 1) : 1);
    if (cs->data && state_len < width - 1) return RAD_E_SHAPE;

    cudaStream_t st = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gdn_conv_prep");

    const BwV3 qv = mk_v3(q, Hg, K), kv = mk_v3(k, Hg, K), vv = mk_v3(v, H, V);
    const BwV3 csv = mk_v3(cs, conv_dim, state_len);
    const BwV2 wv = mk_v2(w, width), gv = mk_v2(g, H), bv = mk_v2(beta, H);
    const BwV2 av = mk_v2(ta, H), bgv = mk_v2(tb, H);

    const unsigned g1 = static_cast<unsigned>((N * conv_dim + 255) / 256);
    bw_gdn_conv_prep_conv_kernel<<<g1, 256, 0, st>>>(
        x->data, x->dtype, xrow, xcol, w->data, wv,
        bias ? bias->data : nullptr, bw::make_view(bias),
        cs->data, csv, cs->data ? 1 : 0,
        cu->data, bw::make_view(cu),
        sidx ? sidx->data : nullptr, bw::make_view(sidx),
        hini ? hini->data : nullptr, bw::make_view(hini),
        q->data, qv, k->data, kv, v->data, vv,
        N, Hg, H, K, V, width);

    const unsigned g2 = static_cast<unsigned>((T * Hg * 2 * 32 + 127) / 128);
    bw_gdn_l2norm_qk_kernel<<<g2, 128, 0, st>>>(
        q->data, qv, k->data, kv, cu->data, bw::make_view(cu), N, T, Hg, K, l2eps);

    const unsigned g3 = static_cast<unsigned>((N * H + 255) / 256);
    bw_gdn_gate_cumsum_kernel<<<g3, 256, 0, st>>>(
        x->data, x->dtype, xrow, xcol, conv_dim,
        ta ? ta->data : nullptr, av, tb ? tb->data : nullptr, bgv,
        A_log ? A_log->data : nullptr, bw::make_view(A_log),
        dt_bias ? dt_bias->data : nullptr, bw::make_view(dt_bias),
        cu->data, bw::make_view(cu),
        g->data, gv, beta->data, bv, N, H, chunk, spthr);

    return bw::check_cuda(cudaGetLastError());
}

static int bw_gdn_conv_update_impl(const RadArgs* a, const RadTensor* par, RadStream s) {
    if (!a || a->n_t < 10) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *w = &a->t[1], *cs = &a->t[3], *cu = &a->t[6];
    const RadTensor *q = &a->t[7], *k = &a->t[8], *v = &a->t[9];
    const RadTensor *bias = rad_arg_in(a, 2);
    const RadTensor *sidx = rad_arg_in(a, 4);
    const RadTensor *nacc = rad_arg_in(a, 5);
    if (!x->data || !w->data || !cs->data || !cu->data || !q->data || !k->data || !v->data)
        return RAD_E_INVAL;

    const int64_t K = rad_args_geti_or(a, "head_k", 0);
    const int64_t V = rad_args_geti_or(a, "head_v", 0);
    const int64_t width = rad_args_geti_or(a, "conv_width", 0);
    if (K <= 0 || V <= 0 || width <= 0 || width - 1 > kConvHistMax) return RAD_E_SHAPE;

    const int64_t N = rad_tensor_numel(cu) - 1;
    const int64_t T = (q->rank >= 3) ? q->shape[0] : v->shape[0];
    if (N <= 0 || T <= 0) return RAD_E_SHAPE;
    const int64_t Hg = rad_tensor_numel(q) / (T * K);
    const int64_t H  = rad_tensor_numel(v) / (T * V);
    if (Hg <= 0 || H <= 0 || (H % Hg) != 0) return RAD_E_SHAPE;
    const int64_t conv_dim = 2 * Hg * K + H * V;
    if (rad_tensor_numel(w) < conv_dim * width) return RAD_E_SHAPE;
    if (par && rad_tensor_numel(par) < T) return RAD_E_SHAPE;

    const int64_t xrow = (x->rank >= 2) ? x->stride[x->rank - 2] : conv_dim;
    const int64_t xcol = (x->rank > 0) ? x->stride[x->rank - 1] : 1;
    const int64_t state_len = (cs->rank >= 3) ? cs->shape[cs->rank - 1] : ((width > 1) ? (width - 1) : 1);
    /* Do NOT compare ranged-band ceiling q_len_p against state_len; runtime cu[n+1]-cu[n] is checked on device! */
    if (width > 1 && state_len < width - 1) return RAD_E_SHAPE;
    const int64_t sidx_s0 = (sidx && sidx->rank >= 1) ? sidx->stride[0] : 1;

    bw::drain_stale_error("bw_gdn_conv_update");
    const unsigned grid = static_cast<unsigned>((N * conv_dim + 255) / 256);
    bw_gdn_conv_update_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, x->dtype, xrow, xcol, w->data, mk_v2(w, width),
        bias ? bias->data : nullptr, bw::make_view(bias),
        cs->data, mk_v3(cs, conv_dim, state_len), state_len,
        sidx ? sidx->data : nullptr, sidx_s0, sidx ? sidx->dtype : static_cast<uint32_t>(RAD_I32),
        nacc ? nacc->data : nullptr, bw::make_view(nacc),
        cu->data, bw::make_view(cu),
        par ? par->data : nullptr, bw::make_view(par),
        q->data, mk_v3(q, Hg, K), k->data, mk_v3(k, Hg, K), v->data, mk_v3(v, H, V),
        N, Hg, H, K, V, width, 0);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gdn_conv_update(const RadArgs* a, RadStream s) {
    return bw_gdn_conv_update_impl(a, nullptr, s);
}

extern "C" int bw_rad_gdn_conv_update_tree(const RadArgs* a, RadStream s) {
    const RadTensor* par = (a && a->n_t > 10) ? rad_arg_in(a, 10) : nullptr;
    if (!par) return RAD_E_INVAL;
    return bw_gdn_conv_update_impl(a, par, s);
}

extern "C" int bw_rad_gdn_kkt_solve(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *k = &a->t[0], *beta = &a->t[1], *g = &a->t[2], *cu = &a->t[3], *A = &a->t[4];
    if (!k->data || !beta->data || !g->data || !cu->data || !A->data) return RAD_E_INVAL;
    const int64_t K     = rad_args_geti_or(a, "head_k", 0);
    const int64_t chunk = rad_args_geti_or(a, "chunk", (A->rank >= 3) ? A->shape[A->rank - 1] : 0);
    const int64_t N     = rad_tensor_numel(cu) - 1;
    const int64_t T     = (A->rank >= 3) ? A->shape[0] : k->shape[0];
    if (K <= 0 || chunk <= 0 || chunk > 64 || N <= 0 || T <= 0) return RAD_E_SHAPE;
    const int64_t H  = rad_tensor_numel(beta) / T;
    const int64_t Hg = rad_tensor_numel(k) / (T * K);
    if (H <= 0 || Hg <= 0 || (H % Hg) != 0 || rad_tensor_numel(A) < T * H * chunk) return RAD_E_SHAPE;
    if (N * H > 0x7FFFFFFFLL) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_gdn_kkt_solve");
    bw_gdn_kkt_solve_kernel<<<static_cast<unsigned>(N * H), 64, 0, bw::to_cuda_stream(s)>>>(
        k->data, mk_v3(k, Hg, K), beta->data, mk_v2(beta, H), g->data, mk_v2(g, H),
        cu->data, bw::make_view(cu), A->data, mk_v3(A, H, chunk),
        N, H, H / Hg, K, chunk);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gdn_chunk_scan(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 10) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *A = &a->t[3];
    const RadTensor *g = &a->t[4], *beta = &a->t[5], *cu = &a->t[7];
    const RadTensor *o = &a->t[8], *ht = &a->t[9];
    const RadTensor *h0   = rad_arg_in(a, 6);
    const RadTensor *sidx = (a->n_t > 10) ? rad_arg_in(a, 10) : nullptr;
    if (!q->data || !k->data || !v->data || !A->data || !g->data || !beta->data ||
        !cu->data || !o->data)
        return RAD_E_INVAL;

    const int64_t K     = rad_args_geti_or(a, "head_k", 0);
    const int64_t V     = rad_args_geti_or(a, "head_v", 0);
    const int64_t chunk = rad_args_geti_or(a, "chunk", (A->rank >= 3) ? A->shape[A->rank - 1] : 0);
    const float scale   = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    const int64_t N     = rad_tensor_numel(cu) - 1;
    const int64_t T     = (o->rank >= 3) ? o->shape[0] : q->shape[0];
    if (K <= 0 || V <= 0 || K > 128 || chunk <= 0 || chunk > 64 || N <= 0 || T <= 0)
        return RAD_E_SHAPE;
    const int64_t H  = rad_tensor_numel(beta) / T;
    const int64_t Hg = rad_tensor_numel(q) / (T * K);
    if (H <= 0 || Hg <= 0 || (H % Hg) != 0 || rad_tensor_numel(o) < T * H * V ||
        rad_tensor_numel(A) < T * H * chunk)
        return RAD_E_SHAPE;

    const int64_t sw = (sidx && sidx->rank >= 1) ? sidx->stride[0] : 1;
    const int64_t n_vt = (V + 63) / 64;
    const int64_t n_blocks = N * H * n_vt;
    if (n_blocks <= 0 || n_blocks > 0x7FFFFFFFLL) return RAD_E_SHAPE;

    const int sr_en        = rad_args_geti_or(a, "stochastic_round", 0) != 0 ? 1 : 0;
    const uint64_t sr_seed = static_cast<uint64_t>(rad_args_geti_or(a, "sr_seed", 0));
    const uint32_t sr_hoff = static_cast<uint32_t>(rad_args_geti_or(a, "sr_head_offset", 0));

    bw::drain_stale_error("bw_gdn_chunk_scan");
#define BW_GDN_LAUNCH_SCAN(KF)                                                                     \
    bw_gdn_chunk_scan_fast_kernel<KF><<<static_cast<unsigned>(n_blocks), 64, 0,                    \
                                        bw::to_cuda_stream(s)>>>(                                  \
        q->data, mk_v3(q, Hg, K), k->data, mk_v3(k, Hg, K),                                        \
        v->data, mk_v3(v, H, V), A->data, mk_v3(A, H, chunk),                                      \
        g->data, mk_v2(g, H), beta->data, mk_v2(beta, H),                                          \
        h0 ? h0->data : nullptr, mk_v4(h0, H, V, K),                                               \
        cu->data, bw::make_view(cu),                                                               \
        o->data, mk_v3(o, H, V), ht->data, mk_v4(ht, H, V, K),                                     \
        sidx ? sidx->data : nullptr, sw, sidx ? sidx->dtype : static_cast<uint32_t>(RAD_I32),      \
        N, H, H / Hg, K, V, chunk, scale, sr_en, sr_seed, sr_hoff)
    if (K == 64)       { BW_GDN_LAUNCH_SCAN(64);  }
    else if (K == 128) { BW_GDN_LAUNCH_SCAN(128); }
    else               { BW_GDN_LAUNCH_SCAN(0);   }
#undef BW_GDN_LAUNCH_SCAN
    return bw::check_cuda(cudaGetLastError());
}

static int bw_gdn_recurrent_impl(const RadArgs* a, const RadTensor* par, RadStream s) {
    if (!a || a->n_t < 14) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *av = &a->t[3], *bvt = &a->t[4];
    const RadTensor *state = &a->t[7], *o = &a->t[13];
    const RadTensor *A_log   = rad_arg_in(a, 5);
    const RadTensor *dt_bias = rad_arg_in(a, 6);
    const RadTensor *sidx    = rad_arg_in(a, 8);
    const RadTensor *nacc    = rad_arg_in(a, 9);
    const RadTensor *cu      = rad_arg_in(a, 10);
    const RadTensor *z       = rad_arg_in(a, 11);
    const RadTensor *nw      = rad_arg_in(a, 12);
    const RadTensor *oq      = (a->n_t > 14 && a->t[14].data) ? &a->t[14] : nullptr;
    const RadTensor *osc     = (a->n_t > 15 && a->t[15].data) ? &a->t[15] : nullptr;
    if (!q->data || !k->data || !v->data || !av->data || !bvt->data || !state->data || !o->data || !cu)
        return RAD_E_INVAL;
    if ((oq != nullptr) != (osc != nullptr)) return RAD_E_INVAL;
    if (oq && ((oq->dtype != RAD_I8 && oq->dtype != RAD_F8E4M3) || !bw::is_float_dt(osc->dtype)))
        return RAD_E_DTYPE;

    const char* sf = rad_args_gets_or(a, "state_form", "per_candidate");
    const int anchor = (std::strcmp(sf, "anchor") == 0) ? 1 : 0;
    if (!anchor && std::strcmp(sf, "per_candidate") != 0) return RAD_E_UNSUPPORTED;

    const int64_t K   = rad_args_geti_or(a, "head_k", 0);
    const int64_t V   = rad_args_geti_or(a, "head_v", 0);
    const float scale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    const float l2eps = static_cast<float>(rad_args_getf_or(a, "l2_eps", 1e-6));
    const float neps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float spthr = static_cast<float>(rad_args_getf_or(a, "softplus_thr", 20.0));
    const char* acts  = rad_args_gets_or(a, "act", "silu");
    const int nact    = (std::strcmp(acts, "sigmoid") == 0) ? 1 : (std::strcmp(acts, "silu") == 0 ? 0 : -1);
    if (nact < 0) return RAD_E_INVAL;
    if (K <= 0 || V <= 0 || K > 128 || V > 128) return RAD_E_SHAPE;

    int64_t Hv = rad_args_geti_or(a, "n_head_v", 0);
    if (Hv <= 0) Hv = (v->rank >= 3) ? v->shape[v->rank - 2] : 0;
    if (Hv <= 0) return RAD_E_SHAPE;
    const int64_t Tk = rad_tensor_numel(v) / (Hv * V);
    const int64_t Hg = (Tk > 0) ? (rad_tensor_numel(q) / (Tk * K)) : 0;
    const int64_t n_seq = rad_tensor_numel(cu) - 1;
    if (Tk <= 0 || Hg <= 0 || (Hv % Hg) != 0 || n_seq <= 0) return RAD_E_SHAPE;
    if (n_seq * Hv > 0x7FFFFFFFLL) return RAD_E_SHAPE;

    const int64_t sw = sidx ? ((sidx->rank >= 2) ? sidx->shape[sidx->rank - 1]
                                                 : std::max<int64_t>(1, rad_tensor_numel(sidx) / n_seq))
                            : 1;
    const BwV4 stv = mk_v4(state, Hv, V, K);
    if (anchor) {
        BwAnchorLayout al(K, V);
        /* Do NOT compare ranged-band ceiling q_len_p against al.tmax; runtime cu[n+1]-cu[n] is checked on device! */
        if (!sidx || sw < 6 || al.tmax < 1) return RAD_E_SHAPE;
        if (stv.s3 != 1 || stv.s2 != K) return RAD_E_STRIDE;
    }

    const int sr_en        = rad_args_geti_or(a, "stochastic_round", 0) != 0 ? 1 : 0;
    const uint64_t sr_seed = static_cast<uint64_t>(rad_args_geti_or(a, "sr_seed", 0));
    const uint32_t sr_hoff = static_cast<uint32_t>(rad_args_geti_or(a, "sr_head_offset", 0));

    bw::drain_stale_error("bw_gdn_recurrent_update");
    BwV1 empty1 { 1, RAD_F32, 0u };
    BwV2 empty2 {};
    BwV3 empty3 {};
    bw::TensorView emptyv {};
    BwV1 cu1 {}, na1 {};
    BwV2 oq2 {}, osc2 {};
    const bool fast_k128_v128 =
        (par == nullptr && K == 128 && V == 128 && stv.s3 == 1 && stv.s2 == 128 &&
         ((reinterpret_cast<uintptr_t>(state->data) & 15u) == 0) &&
         ((stv.dtype == RAD_F32 && (stv.s0 & 3) == 0 && (stv.s1 & 3) == 0) ||
          (stv.dtype == RAD_F16 && (stv.s0 & 7) == 0 && (stv.s1 & 7) == 0)) &&
         gdn_is_f3(q->dtype) && gdn_is_f3(k->dtype) && gdn_is_f3(v->dtype) &&
         gdn_is_f3(av->dtype) && gdn_is_f3(bvt->dtype) && gdn_is_f3(o->dtype) &&
         (!A_log || gdn_is_f3(A_log->dtype)) && (!dt_bias || gdn_is_f3(dt_bias->dtype)) &&
         (!z || gdn_is_f3(z->dtype)) && (!nw || gdn_is_f3(nw->dtype)) &&
         (!oq || oq->dtype == RAD_I8 || oq->dtype == RAD_F8E4M3) &&
         (!osc || gdn_is_f3(osc->dtype)) &&
         gdn_is_i2(cu->dtype) && (!sidx || gdn_is_i2(sidx->dtype)) &&
         (!nacc || (gdn_is_i2(nacc->dtype) && rad_tensor_numel(nacc) >= n_seq)) &&
         (!oq || rad_tensor_numel(oq) >= Tk * Hv * 128) &&
         (!osc || rad_tensor_numel(osc) >= Tk * Hv) &&
         mk_v1_lin(cu, &cu1) && mk_v1_lin(nacc, &na1) &&
         mk_v2_rows(oq, Hv * 128, &oq2) && mk_v2_rows(osc, Hv, &osc2));
    if (fast_k128_v128) {
#define BW_GDN_LAUNCH_REC_COAL(SDT_, ANC_)                                                         \
        bw_gdn_recurrent_k128v128_coalesced_kernel<SDT_, ANC_, 0>                                  \
            <<<static_cast<unsigned>(n_seq * Hv), 512, 0, bw::to_cuda_stream(s)>>>(                \
            q->data, mk_v3(q, Hg, K), k->data, mk_v3(k, Hg, K), v->data, mk_v3(v, Hv, V),          \
            nullptr, RAD_F32, 0, 0, nullptr, empty2, nullptr, empty1,                              \
            nullptr, empty3, 0, nullptr, 1, static_cast<uint32_t>(RAD_I32), Hg, 0,                 \
            av->data, mk_v2(av, Hv), bvt->data, mk_v2(bvt, Hv),                                    \
            A_log ? A_log->data : nullptr, mk_v1_last(A_log),                                      \
            dt_bias ? dt_bias->data : nullptr, mk_v1_last(dt_bias),                                \
            state->data, stv,                                                                      \
            sidx ? sidx->data : nullptr, mk_v2(sidx, sw), sw,                                      \
            nacc ? nacc->data : nullptr, na1,                                                      \
            cu->data, cu1,                                                                         \
            z ? z->data : nullptr, mk_v3_rows(z, Hv, V),                                           \
            nw ? nw->data : nullptr, mk_v1_last(nw),                                               \
            o->data, mk_v3(o, Hv, V),                                                              \
            oq ? oq->data : nullptr, oq2,                                                          \
            osc ? osc->data : nullptr, osc2,                                                       \
            n_seq, Hv, Hv / Hg, scale, l2eps, neps, spthr, nact, sr_en, sr_seed, sr_hoff)
        if (stv.dtype == RAD_F32) {
            if (anchor) { BW_GDN_LAUNCH_REC_COAL(0, 1); }
            else        { BW_GDN_LAUNCH_REC_COAL(0, 0); }
        } else {
            if (anchor) { BW_GDN_LAUNCH_REC_COAL(1, 1); }
            else        { BW_GDN_LAUNCH_REC_COAL(1, 0); }
        }
#undef BW_GDN_LAUNCH_REC_COAL
        return bw::check_cuda(cudaGetLastError());
    }
#define BW_GDN_LAUNCH_REC(KF)                                                                      \
    bw_gdn_recurrent_update_fast_kernel<KF><<<static_cast<unsigned>(n_seq * Hv), 128, 0,           \
                                              bw::to_cuda_stream(s)>>>(                            \
        q->data, mk_v3(q, Hg, K), k->data, mk_v3(k, Hg, K), v->data, mk_v3(v, Hv, V),              \
        nullptr, RAD_F32, 0, 0, nullptr, empty2, nullptr, emptyv,                                  \
        nullptr, empty3, 0, nullptr, 1, static_cast<uint32_t>(RAD_I32), Hg, 0,                     \
        av->data, mk_v2(av, Hv), bvt->data, mk_v2(bvt, Hv),                                        \
        A_log ? A_log->data : nullptr, bw::make_view(A_log),                                       \
        dt_bias ? dt_bias->data : nullptr, bw::make_view(dt_bias),                                 \
        state->data, stv,                                                                          \
        sidx ? sidx->data : nullptr, mk_v2(sidx, sw), sw,                                          \
        nacc ? nacc->data : nullptr, bw::make_view(nacc),                                          \
        cu->data, bw::make_view(cu),                                                               \
        z ? z->data : nullptr, mk_v3_rows(z, Hv, V),                                               \
        nw ? nw->data : nullptr, bw::make_view(nw),                                                \
        o->data, mk_v3(o, Hv, V),                                                                  \
        oq ? oq->data : nullptr, bw::make_view(oq),                                                \
        osc ? osc->data : nullptr, bw::make_view(osc),                                             \
        par ? par->data : nullptr, bw::make_view(par),                                             \
        n_seq, Hv, Hv / Hg, K, V, scale, l2eps, neps, spthr, nact, anchor, sr_en, sr_seed, sr_hoff)
    if (K == 64)       { BW_GDN_LAUNCH_REC(64);  }
    else if (K == 128) { BW_GDN_LAUNCH_REC(128); }
    else               { BW_GDN_LAUNCH_REC(0);   }
#undef BW_GDN_LAUNCH_REC
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gdn_recurrent_update(const RadArgs* a, RadStream s) {
    return bw_gdn_recurrent_impl(a, nullptr, s);
}

extern "C" int bw_rad_gdn_recurrent_update_tree(const RadArgs* a, RadStream s) {
    const RadTensor* par = (a && a->n_t > 16) ? rad_arg_in(a, 16) : nullptr;
    if (!par) return RAD_E_INVAL;
    return bw_gdn_recurrent_impl(a, par, s);
}

/* Fused gdn_conv_recurrent_update[_tree] with ZERO SCRATCH:
 *   Launch 1: bw_gdn_recurrent_update_fast_kernel with inline conv prologue (reads unmodified conv_state).
 *   Launch 2: bw_gdn_conv_update_kernel with shift_only=1 (ONLY shifts conv_state, zero redundant conv!). */
static int bw_gdn_conv_rec_impl(const RadArgs* a, const RadTensor* par, RadStream s) {
    if (!a || a->n_t < 16) return RAD_E_INVAL;
    const RadTensor *cx = &a->t[0], *cw = &a->t[1], *cs = &a->t[3];
    const RadTensor *av = &a->t[5], *bvt = &a->t[6], *state = &a->t[9];
    const RadTensor *cu = &a->t[12], *o = &a->t[15];
    const RadTensor *cb      = rad_arg_in(a, 2);
    const RadTensor *cidx    = rad_arg_in(a, 4);
    const RadTensor *A_log   = rad_arg_in(a, 7);
    const RadTensor *dt_bias = rad_arg_in(a, 8);
    const RadTensor *sidx    = rad_arg_in(a, 10);
    const RadTensor *nacc    = rad_arg_in(a, 11);
    const RadTensor *z       = rad_arg_in(a, 13);
    const RadTensor *nw      = rad_arg_in(a, 14);
    const RadTensor *oq      = (a->n_t > 16 && a->t[16].data) ? &a->t[16] : nullptr;
    const RadTensor *osc     = (a->n_t > 17 && a->t[17].data) ? &a->t[17] : nullptr;
    if (!cx->data || !cw->data || !cs->data || !av->data || !bvt->data ||
        !state->data || !cu->data || !o->data)
        return RAD_E_INVAL;
    if ((oq != nullptr) != (osc != nullptr)) return RAD_E_INVAL;
    if (oq && ((oq->dtype != RAD_I8 && oq->dtype != RAD_F8E4M3) || !bw::is_float_dt(osc->dtype)))
        return RAD_E_DTYPE;

    const char* sf = rad_args_gets_or(a, "state_form", "per_candidate");
    const int anchor = (std::strcmp(sf, "anchor") == 0) ? 1 : 0;
    if (!anchor && std::strcmp(sf, "per_candidate") != 0) return RAD_E_UNSUPPORTED;

    const int64_t K     = rad_args_geti_or(a, "head_k", 0);
    const int64_t V     = rad_args_geti_or(a, "head_v", 0);
    const int64_t width = rad_args_geti_or(a, "conv_width", 0);
    const float scale   = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    const float l2eps   = static_cast<float>(rad_args_getf_or(a, "l2_eps", 1e-6));
    const float neps    = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float spthr   = static_cast<float>(rad_args_getf_or(a, "softplus_thr", 20.0));
    const char* acts    = rad_args_gets_or(a, "act", "silu");
    const int nact      = (std::strcmp(acts, "sigmoid") == 0) ? 1 : (std::strcmp(acts, "silu") == 0 ? 0 : -1);
    if (nact < 0) return RAD_E_INVAL;
    if (K <= 0 || V <= 0 || K > 128 || V > 128 || width <= 0 || width - 1 > kConvHistMax)
        return RAD_E_SHAPE;
    if (o->rank != 3 || cx->rank < 2) return RAD_E_SHAPE;

    const int64_t T  = o->shape[0];
    const int64_t Hv = o->shape[1];
    if (T <= 0 || Hv <= 0 || o->shape[2] != V) return RAD_E_SHAPE;
    const int64_t conv_dim = cx->shape[cx->rank - 1];
    if (conv_dim <= Hv * V || ((conv_dim - Hv * V) % (2 * K)) != 0) return RAD_E_SHAPE;
    const int64_t Hg = (conv_dim - Hv * V) / (2 * K);
    const int64_t n_seq = rad_tensor_numel(cu) - 1;
    if (Hg <= 0 || (Hv % Hg) != 0 || n_seq <= 0) return RAD_E_SHAPE;
    if (n_seq * Hv > 0x7FFFFFFFLL) return RAD_E_SHAPE;
    if (rad_tensor_numel(cw) < conv_dim * width) return RAD_E_SHAPE;
    if (par && rad_tensor_numel(par) < T) return RAD_E_SHAPE;

    const int64_t sw = sidx ? ((sidx->rank >= 2) ? sidx->shape[sidx->rank - 1]
                                                 : std::max<int64_t>(1, rad_tensor_numel(sidx) / n_seq))
                            : 1;
    const BwV4 stv = mk_v4(state, Hv, V, K);
    if (anchor) {
        BwAnchorLayout al(K, V);
        if (!sidx || sw < 6 || al.tmax < 1) return RAD_E_SHAPE;
        if (stv.s3 != 1 || stv.s2 != K) return RAD_E_STRIDE;
    }

    const int64_t cxrow = (cx->rank >= 2) ? cx->stride[cx->rank - 2] : conv_dim;
    const int64_t cxcol = (cx->rank > 0)  ? cx->stride[cx->rank - 1] : 1;
    const int64_t c_state_len = (cs->rank >= 3) ? cs->shape[cs->rank - 1] : ((width > 1) ? (width - 1) : 1);
    if (width > 1 && c_state_len < width - 1) return RAD_E_SHAPE;
    const int64_t cidx_s0 = (cidx && cidx->rank >= 1) ? cidx->stride[0] : 1;
    const uint32_t cidx_dt = cidx ? cidx->dtype : static_cast<uint32_t>(RAD_I32);
    const BwV2 cwv = mk_v2(cw, width);
    const BwV3 csv = mk_v3(cs, conv_dim, c_state_len);

    const int sr_en        = rad_args_geti_or(a, "stochastic_round", 0) != 0 ? 1 : 0;
    const uint64_t sr_seed = static_cast<uint64_t>(rad_args_geti_or(a, "sr_seed", 0));
    const uint32_t sr_hoff = static_cast<uint32_t>(rad_args_geti_or(a, "sr_head_offset", 0));

    bw::drain_stale_error("bw_gdn_conv_recurrent_update");
    BwV3 empty3 {};
    BwV1 cu1 {}, na1 {};
    BwV2 oq2 {}, osc2 {};
    const bool fast_k128_v128 =
        (par == nullptr && K == 128 && V == 128 && stv.s3 == 1 && stv.s2 == 128 &&
         ((reinterpret_cast<uintptr_t>(state->data) & 15u) == 0) &&
         ((stv.dtype == RAD_F32 && (stv.s0 & 3) == 0 && (stv.s1 & 3) == 0) ||
          (stv.dtype == RAD_F16 && (stv.s0 & 7) == 0 && (stv.s1 & 7) == 0)) &&
         gdn_is_f3(cx->dtype) && gdn_is_f3(cw->dtype) && gdn_is_f3(cs->dtype) &&
         (!cb || gdn_is_f3(cb->dtype)) &&
         gdn_is_f3(av->dtype) && gdn_is_f3(bvt->dtype) && gdn_is_f3(o->dtype) &&
         (!A_log || gdn_is_f3(A_log->dtype)) && (!dt_bias || gdn_is_f3(dt_bias->dtype)) &&
         (!z || gdn_is_f3(z->dtype)) && (!nw || gdn_is_f3(nw->dtype)) &&
         (!oq || oq->dtype == RAD_I8 || oq->dtype == RAD_F8E4M3) &&
         (!osc || gdn_is_f3(osc->dtype)) &&
         gdn_is_i2(cu->dtype) && (!sidx || gdn_is_i2(sidx->dtype)) &&
         (!nacc || (gdn_is_i2(nacc->dtype) && rad_tensor_numel(nacc) >= n_seq)) &&
         (!cidx || (gdn_is_i2(cidx->dtype) && rad_tensor_numel(cidx) >= n_seq)) &&
         (!oq || rad_tensor_numel(oq) >= T * Hv * 128) &&
         (!osc || rad_tensor_numel(osc) >= T * Hv) &&
         mk_v1_lin(cu, &cu1) && mk_v1_lin(nacc, &na1) &&
         mk_v2_rows(oq, Hv * 128, &oq2) && mk_v2_rows(osc, Hv, &osc2));
    if (fast_k128_v128) {
#define BW_GDN_LAUNCH_CREC_COAL(SDT_, ANC_)                                                        \
        bw_gdn_recurrent_k128v128_coalesced_kernel<SDT_, ANC_, 1>                                  \
            <<<static_cast<unsigned>(n_seq * Hv), 512, 0, bw::to_cuda_stream(s)>>>(                \
            nullptr, empty3, nullptr, empty3, nullptr, empty3,                                     \
            cx->data, cx->dtype, cxrow, cxcol,                                                     \
            cw->data, cwv, cb ? cb->data : nullptr, mk_v1_last(cb),                                \
            cs->data, csv, c_state_len,                                                            \
            cidx ? cidx->data : nullptr, cidx_s0, cidx_dt, Hg, width,                              \
            av->data, mk_v2(av, Hv), bvt->data, mk_v2(bvt, Hv),                                    \
            A_log ? A_log->data : nullptr, mk_v1_last(A_log),                                      \
            dt_bias ? dt_bias->data : nullptr, mk_v1_last(dt_bias),                                \
            state->data, stv,                                                                      \
            sidx ? sidx->data : nullptr, mk_v2(sidx, sw), sw,                                      \
            nacc ? nacc->data : nullptr, na1,                                                      \
            cu->data, cu1,                                                                         \
            z ? z->data : nullptr, mk_v3_rows(z, Hv, V),                                           \
            nw ? nw->data : nullptr, mk_v1_last(nw),                                               \
            o->data, mk_v3(o, Hv, V),                                                              \
            oq ? oq->data : nullptr, oq2,                                                          \
            osc ? osc->data : nullptr, osc2,                                                       \
            n_seq, Hv, Hv / Hg, scale, l2eps, neps, spthr, nact, sr_en, sr_seed, sr_hoff)
        if (stv.dtype == RAD_F32) {
            if (anchor) { BW_GDN_LAUNCH_CREC_COAL(0, 1); }
            else        { BW_GDN_LAUNCH_CREC_COAL(0, 0); }
        } else {
            if (anchor) { BW_GDN_LAUNCH_CREC_COAL(1, 1); }
            else        { BW_GDN_LAUNCH_CREC_COAL(1, 0); }
        }
#undef BW_GDN_LAUNCH_CREC_COAL
    } else {
#define BW_GDN_LAUNCH_CREC(KF)                                                                     \
    bw_gdn_recurrent_update_fast_kernel<KF><<<static_cast<unsigned>(n_seq * Hv), 128, 0,           \
                                              bw::to_cuda_stream(s)>>>(                            \
        nullptr, empty3, nullptr, empty3, nullptr, empty3,                                         \
        cx->data, cx->dtype, cxrow, cxcol,                                                         \
        cw->data, cwv, cb ? cb->data : nullptr, bw::make_view(cb),                                 \
        cs->data, csv, c_state_len,                                                                \
        cidx ? cidx->data : nullptr, cidx_s0, cidx_dt, Hg, width,                                  \
        av->data, mk_v2(av, Hv), bvt->data, mk_v2(bvt, Hv),                                        \
        A_log ? A_log->data : nullptr, bw::make_view(A_log),                                       \
        dt_bias ? dt_bias->data : nullptr, bw::make_view(dt_bias),                                 \
        state->data, stv,                                                                          \
        sidx ? sidx->data : nullptr, mk_v2(sidx, sw), sw,                                          \
        nacc ? nacc->data : nullptr, bw::make_view(nacc),                                          \
        cu->data, bw::make_view(cu),                                                               \
        z ? z->data : nullptr, mk_v3_rows(z, Hv, V),                                               \
        nw ? nw->data : nullptr, bw::make_view(nw),                                                \
        o->data, mk_v3(o, Hv, V),                                                                  \
        oq ? oq->data : nullptr, bw::make_view(oq),                                                \
        osc ? osc->data : nullptr, bw::make_view(osc),                                             \
        par ? par->data : nullptr, bw::make_view(par),                                             \
        n_seq, Hv, Hv / Hg, K, V, scale, l2eps, neps, spthr, nact, anchor, sr_en, sr_seed, sr_hoff)
    if (K == 64)       { BW_GDN_LAUNCH_CREC(64);  }
    else if (K == 128) { BW_GDN_LAUNCH_CREC(128); }
    else               { BW_GDN_LAUNCH_CREC(0);   }
#undef BW_GDN_LAUNCH_CREC
    }

    /* Shift conv_state cleanly after all heads finish reading (skip when width <= 1!). */
    if (width > 1) {
        const int rc_rec = bw::check_cuda(cudaGetLastError());
        if (rc_rec != RAD_OK) return rc_rec;
        const unsigned grid2 = static_cast<unsigned>((n_seq * conv_dim + 255) / 256);
        bw_gdn_conv_update_kernel<<<grid2, 256, 0, bw::to_cuda_stream(s)>>>(
            cx->data, cx->dtype, cxrow, cxcol, cw->data, cwv,
            cb ? cb->data : nullptr, bw::make_view(cb),
            cs->data, csv, c_state_len,
            cidx ? cidx->data : nullptr, cidx_s0, cidx_dt,
            nacc ? nacc->data : nullptr, bw::make_view(nacc),
            cu->data, bw::make_view(cu),
            par ? par->data : nullptr, bw::make_view(par),
            nullptr, empty3, nullptr, empty3, nullptr, empty3,
            n_seq, Hg, Hv, K, V, width, 1);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream s) {
    return bw_gdn_conv_rec_impl(a, nullptr, s);
}

extern "C" int bw_rad_gdn_conv_recurrent_update_tree(const RadArgs* a, RadStream s) {
    const RadTensor* par = (a && a->n_t > 18) ? rad_arg_in(a, 18) : nullptr;
    if (!par) return RAD_E_INVAL;
    return bw_gdn_conv_rec_impl(a, par, s);
}

extern "C" int bw_rad_gdn_gated_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* z = rad_arg_in(a, 1);
    const RadTensor* w = rad_arg_in(a, 2);
    const RadTensor* o = rad_arg_in(a, 3);
    if (!x || !z || !w || !o) return RAD_E_INVAL;
    const int64_t ch = rad_args_geti_or(a, "channels", w->rank ? w->shape[w->rank - 1] : 0);
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const char* acts = rad_args_gets_or(a, "act", "silu");
    const int act = (std::strcmp(acts, "sigmoid") == 0) ? 1 : (std::strcmp(acts, "silu") == 0 ? 0 : -1);
    if (act < 0) return RAD_E_INVAL;
    if (ch <= 0) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(x) / ch;
    if (rows <= 0 || rad_tensor_numel(o) < rows * ch || rad_tensor_numel(z) < rows * ch ||
        rad_tensor_numel(w) < ch)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_gdn_gated_rmsnorm");
    const unsigned grid = static_cast<unsigned>((rows * 32 + 127) / 128);
    bw_gdn_gated_rmsnorm_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), z->data, bw::make_view(z),
        w->data, bw::make_view(w), o->data, bw::make_view(o),
        rows, ch, eps, act);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_conv1d_dw(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* wt = rad_arg_in(a, 1);
    const RadTensor* cu = rad_arg_in(a, 2);
    const RadTensor* y  = rad_arg_in(a, 3);
    const RadTensor* b  = (a && a->n_t > 4) ? rad_arg_in(a, 4) : nullptr;
    if (!x || !wt || !cu || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(wt->dtype) || !bw::is_float_dt(y->dtype) ||
        (b && !bw::is_float_dt(b->dtype)))
        return RAD_E_DTYPE;
    const int64_t C    = rad_args_geti_or(a, "n", 0);
    const int64_t K    = rad_args_geti_or(a, "k", 0);
    const int64_t cdiv = rad_args_geti_or(a, "cu_div", 1);
    if (rad_args_geti_or(a, "dil", 1) != 1 || rad_args_geti_or(a, "causal", 1) != 1)
        return RAD_E_UNSUPPORTED;
    const int64_t S    = rad_tensor_numel(cu) - 1;
    const int64_t My   = (C > 0) ? bw::tensor_rows_for(y, C) : 0;
    const int64_t Mx   = (C > 0) ? bw::tensor_rows_for(x, C) : 0;
    if (C <= 0 || K <= 0 || cdiv <= 0 || S <= 0 || My <= 0 || Mx <= 0 ||
        rad_tensor_numel(wt) < C * K || (b && rad_tensor_numel(b) < C))
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_conv1d_dw");
    const unsigned grid = static_cast<unsigned>((My * C + 255) / 256);
    bw_conv1d_dw_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), wt->data, bw::make_view(wt),
        cu->data, bw::make_view(cu), b ? b->data : nullptr, bw::make_view(b),
        y->data, bw::make_view(y), S, Mx, My, C, K, cdiv);
    return bw::check_cuda(cudaGetLastError());
}

#ifdef RAD_OMNI_ONLY
/* ================================================================== recurrent_state_edit (OMNI-ONLY) */
/* OMNI-ONLY — DO NOT UPSTREAM: One-shot post-prefill LPTune-style recurrent-state edit:
 *   S_new[l, h, v, k] = S[l, h, v, k] + scale * (B[l, h, v, k] + G[l, h, k] * (S[l, h, v, k] / rms_v))
 * Coalesced along K (128 threads/block), zero shared memory, 0 B register spills on sm_89 & sm_120. */
namespace bw_state_edit {

enum StateFmt : int { kFmtF32 = 0, kFmtBF16 = 1, kFmtF16 = 2 };

template <int Fmt>
__device__ __forceinline__ float load_elem(const void* base, int64_t idx) {
    if constexpr (Fmt == kFmtF32) {
        return static_cast<const float*>(base)[idx];
    } else if constexpr (Fmt == kFmtBF16) {
        return bw::bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    } else {
        return bw::f16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    }
}

template <int Fmt>
__device__ __forceinline__ void store_elem(void* base, int64_t idx, float val) {
    if constexpr (Fmt == kFmtF32) {
        static_cast<float*>(base)[idx] = val;
    } else if constexpr (Fmt == kFmtBF16) {
        static_cast<uint16_t*>(base)[idx] = bw::f32_to_bf16(val);
    } else {
        static_cast<uint16_t*>(base)[idx] = bw::f32_to_f16(val);
    }
}

template <int Fmt>
__global__ void __launch_bounds__(128)
bw_recurrent_state_edit_kernel(void* __restrict__ state,
                               const float* __restrict__ bias,
                               const float* __restrict__ gain,
                               int64_t s_layer_stride,
                               int64_t H,
                               int64_t V,
                               int64_t K,
                               float scale,
                               float eps_eff) {
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t l = static_cast<int64_t>(blockIdx.y);
    const int64_t k = static_cast<int64_t>(blockIdx.z) * 128 + static_cast<int64_t>(threadIdx.x);
    if (k >= K) return;

    const int64_t head_elems = V * K;
    const int64_t s_base     = l * s_layer_stride + h * head_elems + k;
    const float*  b_col      = bias + (l * H + h) * head_elems + k;
    const float   gval       = gain[(l * H + h) * K + k];

    float sum = 0.0f;
#pragma unroll 8
    for (int64_t v = 0; v < V; ++v) {
        const float x = load_elem<Fmt>(state, s_base + v * K);
        sum += x * x;
    }
    const float inv_rms = 1.0f / sqrtf(sum * (1.0f / static_cast<float>(V)) + eps_eff);
#pragma unroll 8
    for (int64_t v = 0; v < V; ++v) {
        const int64_t idx   = s_base + v * K;
        const float   s_old = load_elem<Fmt>(state, idx);
        const float   s_new = s_old + scale * (b_col[v * K] + gval * (s_old * inv_rms));
        store_elem<Fmt>(state, idx, s_new);
    }
}

}  /* namespace bw_state_edit */

extern "C" int bw_rad_recurrent_state_edit(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* state = &a->t[0];
    const RadTensor* bias  = &a->t[1];
    const RadTensor* gain  = &a->t[2];
    if (!state->data || !bias->data || !gain->data) return RAD_E_INVAL;
    if (state->data == bias->data || state->data == gain->data) return RAD_E_INVAL;

    const int64_t L = rad_args_geti_or(a, "n_layers", 0);
    const int64_t H = rad_args_geti_or(a, "n_head", 0);
    const int64_t V = rad_args_geti_or(a, "head_v", 0);
    const int64_t K = rad_args_geti_or(a, "head_k", 0);
    const float scale = static_cast<float>(rad_args_getf_or(a, "scale", 0.0));
    const float eps   = static_cast<float>(rad_args_getf_or(a, "eps", 1e-12));
    if (L <= 0 || H <= 0 || V <= 0 || K <= 0) return RAD_E_SHAPE;
    if (!std::isfinite(scale) || !std::isfinite(eps) || eps < 0.0f) return RAD_E_INVAL;

    if (state->dtype != RAD_F32 && state->dtype != RAD_BF16 && state->dtype != RAD_F16)
        return RAD_E_UNSUPPORTED;
    if (bias->dtype != RAD_F32 || gain->dtype != RAD_F32) return RAD_E_UNSUPPORTED;

    if (state->rank != 4 || state->shape[0] != L || state->shape[1] != H ||
        state->shape[2] != V || state->shape[3] != K)
        return RAD_E_SHAPE;
    if (bias->rank != 4 || bias->shape[0] != L || bias->shape[1] != H ||
        bias->shape[2] != V || bias->shape[3] != K)
        return RAD_E_SHAPE;
    if (gain->rank != 3 || gain->shape[0] != L || gain->shape[1] != H ||
        gain->shape[2] != K)
        return RAD_E_SHAPE;

    int64_t head_elems = 0, layer_elems = 0, hk_elems = 0, total_b = 0;
    if (__builtin_mul_overflow(V, K, &head_elems) ||
        __builtin_mul_overflow(H, head_elems, &layer_elems) ||
        __builtin_mul_overflow(H, K, &hk_elems) ||
        __builtin_mul_overflow(L, layer_elems, &total_b))
        return RAD_E_SHAPE;
    if (state->stride[3] != 1 || state->stride[2] != K || state->stride[1] != head_elems ||
        (L > 1 && state->stride[0] < layer_elems))
        return RAD_E_STRIDE;
    if (L > 1) {
        int64_t span = 0, end_off = 0;
        if (__builtin_mul_overflow(L - 1, state->stride[0], &span) ||
            __builtin_add_overflow(span, layer_elems, &end_off))
            return RAD_E_STRIDE;
    }
    if (bias->stride[3] != 1 || bias->stride[2] != K || bias->stride[1] != head_elems ||
        (L > 1 && bias->stride[0] != layer_elems))
        return RAD_E_STRIDE;
    if (gain->stride[2] != 1 || gain->stride[1] != K || (L > 1 && gain->stride[0] != hk_elems))
        return RAD_E_STRIDE;

    if (scale == 0.0f) return RAD_OK;

    if (H > 65535 || L > 65535 || K > 65535LL * 128LL) return RAD_E_UNSUPPORTED;
    const int64_t k_blocks = (K - 1) / 128 + 1;

    const float eps_eff = eps >= 1e-30f ? eps : 1e-30f;
    const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(L),
                    static_cast<unsigned>(k_blocks));
    const dim3 block(128u);
    const cudaStream_t cs = bw::to_cuda_stream(s);

    bw::drain_stale_error("bw_recurrent_state_edit");
    if (state->dtype == RAD_F32) {
        bw_state_edit::bw_recurrent_state_edit_kernel<bw_state_edit::kFmtF32>
            <<<grid, block, 0, cs>>>(state->data, static_cast<const float*>(bias->data),
                                     static_cast<const float*>(gain->data), state->stride[0],
                                     H, V, K, scale, eps_eff);
    } else if (state->dtype == RAD_BF16) {
        bw_state_edit::bw_recurrent_state_edit_kernel<bw_state_edit::kFmtBF16>
            <<<grid, block, 0, cs>>>(state->data, static_cast<const float*>(bias->data),
                                     static_cast<const float*>(gain->data), state->stride[0],
                                     H, V, K, scale, eps_eff);
    } else {
        bw_state_edit::bw_recurrent_state_edit_kernel<bw_state_edit::kFmtF16>
            <<<grid, block, 0, cs>>>(state->data, static_cast<const float*>(bias->data),
                                     static_cast<const float*>(gain->data), state->stride[0],
                                     H, V, K, scale, eps_eff);
    }
    return bw::check_cuda(cudaGetLastError());
}
#endif /* RAD_OMNI_ONLY */
