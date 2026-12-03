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
static_assert(sizeof(BwV2) == 2 * sizeof(int64_t) + 2 * sizeof(uint32_t), "BwV2 must have no padding");
static_assert(sizeof(BwV3) == 3 * sizeof(int64_t) + 2 * sizeof(uint32_t), "BwV3 must have no padding");
static_assert(sizeof(BwV4) == 4 * sizeof(int64_t) + 2 * sizeof(uint32_t), "BwV4 must have no padding");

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
    __host__ __device__ BwAnchorLayout(int64_t K, int64_t V) {
        groups = (V + 31) / 32;
        fstr   = groups * K + V + 2 * groups;
        vb     = groups * K;
        gb     = groups * K + V;
        const int64_t cap = (V * K - 1) / fstr;
        tmax   = (cap < kTmax) ? cap : kTmax;
        mark   = tmax * fstr;
    }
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
    BwV2 empty2 {};
    BwV3 empty3 {};
    bw::TensorView emptyv {};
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

    /* Shift conv_state cleanly after all heads finish reading (skip when width <= 1!). */
    if (width > 1) {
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
