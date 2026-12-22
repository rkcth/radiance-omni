/* bw_ple_vision.cu -- PLE (ple_gate, ple_conv, ngram_ids), Vision (grid_embed, grid_embed_hw,
 * grid_embed_pad, pool_rows, pool_cols), and Elementwise/Index ops (relu, situ_mul, swiglu_step,
 * iota, scatter_add_rows) for Blackwell sm_120.
 */
#include "bw_common.cuh"

#include <cmath>
#include <cstring>

namespace {

constexpr int kPleThreads = 256;
constexpr int kPleHistMax = 64;

__device__ __forceinline__ float bw_round_dt(uint32_t dt, float v) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(bw::f32_to_bf16(v));
    if (dt == RAD_F16)  return bw::f16_to_f32(bw::f32_to_f16(v));
    return v;
}

__device__ __forceinline__ float bw_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bw_silu(float x) {
    return x * bw_sigmoid(x);
}

/* ================================================================== 1. ple_gate */

/* 1 block per (m, c): matches ref_ple_gate (libref/ref_ple.cpp:47-69) with FP64 RMS & dot. */
__global__ void bw_ple_gate_kernel(const void* k, bw::TensorView kv,
                                   const void* q, bw::TensorView qv,
                                   const void* v, bw::TensorView vv,
                                   const void* wk, bw::TensorView wkv,
                                   const void* wq, bw::TensorView wqv,
                                   const void* wc, bw::TensorView wcv,
                                   void* gv, bw::TensorView gvv,
                                   void* gvn, bw::TensorView gvnv,
                                   int64_t M, int64_t n, int64_t hc,
                                   float eps, float wadd, float geps) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t m   = blk / hc;
    const int64_t c   = blk % hc;
    if (m >= M) return;

    const int64_t hn   = hc * n;
    const int64_t kb   = bw::rowoff(kv, m, hn),   kls  = bw::laststride(kv);
    const int64_t qb   = bw::rowoff(qv, m, hn),   qls  = bw::laststride(qv);
    const int64_t vb   = bw::rowoff(vv, m, n),    vls  = bw::laststride(vv);
    const int64_t wks  = bw::laststride(wkv),     wqs  = bw::laststride(wqv), wcs = bw::laststride(wcv);
    const int64_t gb   = bw::rowoff(gvv, m, hn),  gls  = bw::laststride(gvv);
    const int64_t nb   = bw::rowoff(gvnv, m, hn), gnls = bw::laststride(gvnv);

    /* Pass 1: group RMS of k and q in FP64 (matches ref_ple.cpp:47-54, no F32 overflow) */
    double ssk = 0.0, ssq = 0.0;
    for (int64_t d = threadIdx.x; d < n; d += kPleThreads) {
        const int64_t j = c * n + d;
        const double kv_ = static_cast<double>(bw::ld_dt(kv.dtype, k, kb + j * kls));
        const double qv_ = static_cast<double>(bw::ld_dt(qv.dtype, q, qb + j * qls));
        ssk += kv_ * kv_;
        ssq += qv_ * qv_;
    }
    const float rk = static_cast<float>(1.0 / sqrt(bw::block_sum_f64<kPleThreads>(ssk) / static_cast<double>(n) + static_cast<double>(eps)));
    const float rq = static_cast<float>(1.0 / sqrt(bw::block_sum_f64<kPleThreads>(ssq) / static_cast<double>(n) + static_cast<double>(eps)));

    /* Pass 2: FP64 dot of dtype-rounded normed k and q */
    double dot = 0.0;
    for (int64_t d = threadIdx.x; d < n; d += kPleThreads) {
        const int64_t j = c * n + d;
        const float kk = bw_round_dt(kv.dtype, bw::ld_dt(kv.dtype, k, kb + j * kls) * rk *
                                     (bw::ld_dt(wkv.dtype, wk, j * wks) + wadd));
        const float qq = bw_round_dt(qv.dtype, bw::ld_dt(qv.dtype, q, qb + j * qls) * rq *
                                     (bw::ld_dt(wqv.dtype, wq, j * wqs) + wadd));
        dot += static_cast<double>(kk) * static_cast<double>(qq);
    }
    const double dot_tot = bw::block_sum_f64<kPleThreads>(dot);
    float s_val = static_cast<float>(dot_tot / sqrt(static_cast<double>(n)));
    const float mag = sqrtf(fabsf(s_val) < geps ? geps : fabsf(s_val));
    s_val = (s_val > 0.0f) ? mag : ((s_val < 0.0f) ? -mag : 0.0f);
    const float gate = bw_sigmoid(s_val);

    /* Pass 3: write gv (rounded) and compute FP64 RMS of narrowed gv */
    double ssg = 0.0;
    for (int64_t d = threadIdx.x; d < n; d += kPleThreads) {
        const int64_t j = c * n + d;
        const float gval = bw_round_dt(gvv.dtype, gate * bw::ld_dt(vv.dtype, v, vb + d * vls));
        bw::st_dt(gvv.dtype, gv, gb + j * gls, gval);
        ssg += static_cast<double>(gval) * static_cast<double>(gval);
    }
    const float rg = static_cast<float>(1.0 / sqrt(bw::block_sum_f64<kPleThreads>(ssg) / static_cast<double>(n) + static_cast<double>(eps)));

    /* Pass 4: write gvn */
    for (int64_t d = threadIdx.x; d < n; d += kPleThreads) {
        const int64_t j = c * n + d;
        const float gval = bw::ld_dt(gvv.dtype, gv, gb + j * gls);
        const float outv = bw_round_dt(gvnv.dtype, gval * rg * (bw::ld_dt(wcv.dtype, wc, j * wcs) + wadd));
        bw::st_dt(gvnv.dtype, gvn, nb + j * gnls, outv);
    }
}

/* ================================================================== 2. ple_conv */

__global__ void bw_ple_conv_kernel(const void* x, bw::TensorView xv,
                                   const void* w, bw::TensorView wv,
                                   void* cs, bw::TensorView csv,
                                   const void* cu, bw::TensorView cuv,
                                   const void* resid, bw::TensorView rv,
                                   const void* sidx, bw::TensorView siv,
                                   const void* hini, bw::TensorView hiv,
                                   const void* nacc, bw::TensorView nav,
                                   void* y, bw::TensorView yv,
                                   int64_t M, int64_t N, int64_t n, int64_t wid, int64_t dil,
                                   int64_t state_len, int64_t max_slots) {
    const int64_t sc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sc >= N * n) return;
    const int64_t s = sc / n;
    const int64_t c = sc % n;
    const int64_t hist_len = (wid - 1) * dil;

    const int64_t bos  = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s));
    const int64_t slen = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s + 1)) - bos;
    if (slen <= 0 || bos < 0 || bos + slen > M) return;
    const int64_t slot = sidx ? bw::ld_int(siv.dtype, sidx, bw::offlin(siv, s)) : s;
    if (slot < 0 || (cs && slot >= max_slots)) return;

    const bool warm = !hini || (bw::ld_int(hiv.dtype, hini, bw::offlin(hiv, s)) != 0);
    const int64_t off = nacc ? (bw::ld_int(nav.dtype, nacc, bw::offlin(nav, s)) - 1) : 0;
    if (off < 0 || off + hist_len > state_len) return;
    if (nacc && cs && hist_len > 0 && hist_len - 1 + slen > state_len) return;

    const int64_t xrow = bw::rowoff(xv, 1, n),   xcol = bw::laststride(xv);
    const int64_t yrow = bw::rowoff(yv, 1, n),   ycol = bw::laststride(yv);
    const int64_t rrow = resid ? bw::rowoff(rv, 1, n) : 0;
    const int64_t rcol = resid ? bw::laststride(rv)   : 0;
    const int64_t wrow = bw::rowoff(wv, 1, wid), wcol = bw::laststride(wv);

    const bool cs3 = (csv.rank >= 3);
    const int64_t cs_slot = cs3 ? csv.stride[csv.rank - 3] : (n * state_len);
    const int64_t cs_ch   = cs3 ? csv.stride[csv.rank - 2] : state_len;
    const int64_t cs_t    = cs3 ? csv.stride[csv.rank - 1] : 1;
    const int64_t base    = slot * cs_slot + c * cs_ch;

    float hist[kPleHistMax];
    for (int64_t i = 0; i < hist_len; ++i) {
        hist[i] = (warm && cs) ? bw::ld_dt(csv.dtype, cs, base + (off + i) * cs_t) : 0.0f;
    }

    for (int64_t t = 0; t < slen; ++t) {
        float acc = 0.0f;
        for (int64_t j = 0; j < wid; ++j) {
            const int64_t src = t - hist_len + j * dil;
            const float v = (src >= 0) ? bw::ld_dt(xv.dtype, x, (bos + src) * xrow + c * xcol)
                                       : hist[src + hist_len];
            acc = fmaf(v, bw::ld_dt(wv.dtype, w, c * wrow + j * wcol), acc);
        }
        const float r = resid ? bw::ld_dt(rv.dtype, resid, (bos + t) * rrow + c * rcol) : 0.0f;
        bw::st_dt(yv.dtype, y, (bos + t) * yrow + c * ycol, r + bw_silu(acc));
    }

    if (!cs || hist_len == 0) return;
    if (nacc) {
        for (int64_t i = 0; i + 1 < hist_len; ++i) {
            bw::st_dt(csv.dtype, cs, base + i * cs_t, hist[i + 1]);
        }
        for (int64_t t = 0; t < slen; ++t) {
            bw::st_dt(csv.dtype, cs, base + (hist_len - 1 + t) * cs_t,
                      bw::ld_dt(xv.dtype, x, (bos + t) * xrow + c * xcol));
        }
    } else {
        float keep[kPleHistMax];
        for (int64_t i = 0; i < hist_len; ++i) {
            const int64_t src = slen - hist_len + i;
            keep[i] = (src >= 0) ? bw::ld_dt(xv.dtype, x, (bos + src) * xrow + c * xcol)
                                 : hist[src + hist_len];
        }
        for (int64_t i = 0; i < hist_len; ++i) {
            bw::st_dt(csv.dtype, cs, base + i * cs_t, keep[i]);
        }
    }
}

/* ================================================================== 3. ngram_ids */

__device__ __forceinline__ int64_t bw_wrap_mul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

__device__ __forceinline__ int64_t bw_floor_mod(int64_t a, int64_t m) {
    int64_t r = a % m;
    if (r < 0) r += m;
    return r;
}

__global__ void bw_ngram_ids_kernel(const void* tok, bw::TensorView tokv,
                                    void* st, bw::TensorView stv,
                                    const void* cu, bw::TensorView cuv,
                                    const void* mult, bw::TensorView mv,
                                    const void* vsz, bw::TensorView vv,
                                    const void* off_, bw::TensorView ov,
                                    const void* sidx, bw::TensorView siv,
                                    const void* hini, bw::TensorView hiv,
                                    const void* nacc, bw::TensorView nav,
                                    void* ids, bw::TensorView idv,
                                    void* ahead, bw::TensorView ahv,
                                    int64_t M, int64_t A, int64_t n_seq,
                                    int64_t heads, int64_t ngram, int64_t eos, int64_t W,
                                    int64_t max_slots) {
    const int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= n_seq) return;

    const int64_t ctx = ngram - 1;
    const int64_t per = heads / ctx;
    const int64_t bos = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s));
    const int64_t eot = bw::ld_int(cuv.dtype, cu, bw::offlin(cuv, s + 1));
    const int64_t T   = eot - bos;
    if (T <= 0 || bos < 0 || eot > M) return;

    const int64_t slot = sidx ? bw::ld_int(siv.dtype, sidx, bw::offlin(siv, s)) : s;
    if (slot < 0 || slot >= max_slots) return;
    const bool warm = !hini || (bw::ld_int(hiv.dtype, hini, bw::offlin(hiv, s)) != 0);
    const int64_t o = nacc ? (bw::ld_int(nav.dtype, nacc, bw::offlin(nav, s)) - 1) : 0;
    if (o < 0 || o + ctx > W) return;
    if (nacc && ctx - 1 + T > W) return;

    const int64_t base = bw::rowoff(stv, slot, W);
    int64_t prev[8];
    for (int64_t i = 0; i < ctx; ++i) {
        prev[i] = warm ? bw::ld_int(stv.dtype, st, base + o + i) : eos;
    }

    auto hist = [&](int64_t p) -> int64_t {
        return (p < ctx) ? prev[p] : bw::ld_int(tokv.dtype, tok, bw::offlin(tokv, bos + p - ctx));
    };

    const int64_t ids_ld = bw::rowoff(idv, 1, heads);
    const int64_t ahd_ld = ahead ? bw::rowoff(ahv, 1, heads) : 0;
    const int64_t reach  = T + ((ahead && s + 1 == n_seq) ? A : 0);

    for (int64_t t = 0; t < reach; ++t) {
        const int64_t p = ctx + t;
        int64_t sh[8];
        sh[0] = hist(p);
        bool cut = false;
        for (int64_t k = 1; k < ngram; ++k) {
            if (cut || sh[k - 1] == eos) { cut = true; sh[k] = eos; continue; }
            sh[k] = hist(p - k);
        }
        int64_t mixed = 0;
        int64_t blk = -1;
        for (int64_t k = 0; k < ngram; ++k) {
            const int64_t term = bw_wrap_mul(sh[k], bw::ld_int(mv.dtype, mult, k));
            mixed = (k == 0) ? term : (mixed ^ term);
            if (k == 0) continue;
            ++blk;
            for (int64_t j = 0; j < per; ++j) {
                const int64_t h   = blk * per + j;
                const int64_t v   = bw::ld_int(vv.dtype, vsz, h);
                const int64_t ofh = bw::ld_int(ov.dtype, off_, h);
                if (v <= 0) continue;
                const int64_t res_id = bw_floor_mod(mixed, v) + ofh;
                if (t < T) bw::st_int(idv.dtype, ids, (bos + t) * ids_ld + h, res_id);
                else       bw::st_int(ahv.dtype, ahead, (t - T) * ahd_ld + h, res_id);
            }
        }
    }

    if (nacc) {
        for (int64_t i = 0; i + 1 < ctx; ++i) {
            bw::st_int(stv.dtype, st, base + i, prev[i + 1]);
        }
        for (int64_t t = 0; t < T; ++t) {
            bw::st_int(stv.dtype, st, base + ctx - 1 + t,
                       bw::ld_int(tokv.dtype, tok, bw::offlin(tokv, bos + t)));
        }
    } else {
        for (int64_t i = 0; i < ctx; ++i) {
            const int64_t src = T - ctx + i;
            const int64_t val = (src >= 0) ? bw::ld_int(tokv.dtype, tok, bw::offlin(tokv, bos + src))
                                           : prev[src + ctx];
            bw::st_int(stv.dtype, st, base + i, val);
        }
    }
}

/* ================================================================== 4. Vision: grid_embed* & pool_* */

/* mode: 0 = grid_embed (align_corners=True), 1 = grid_embed_hw (bilinear align_corners=False + prefix),
 *       2 = grid_embed_pad (align_corners=False + zero padding off table). */
__global__ void bw_grid_embed_kernel(void* x, bw::TensorView xv,
                                     const void* tab, bw::TensorView tabv,
                                     const void* crd, bw::TensorView crdv,
                                     const void* pre, bw::TensorView prev,
                                     int64_t rows, int64_t n, int64_t side, int64_t npre,
                                     int mode) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t i = idx % n;

    const int64_t cs = crdv.stride[0], ms = crdv.stride[1];
    const int64_t gr = bw::ld_int(crdv.dtype, crd, 0 * cs + r * ms);
    const int64_t gc = bw::ld_int(crdv.dtype, crd, 1 * cs + r * ms);
    const int64_t gh = bw::ld_int(crdv.dtype, crd, 2 * cs + r * ms);
    const int64_t gw = bw::ld_int(crdv.dtype, crd, 3 * cs + r * ms);
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    const int64_t ts = bw::laststride(tabv);

    if (mode == 1 && gr < 0) {
        if (npre > 0 && pre) {
            const int64_t k = (gc < 0) ? 0 : ((gc >= npre) ? (npre - 1) : gc);
            const float pe = bw_round_dt(xv.dtype,
                bw::ld_dt(prev.dtype, pre, bw::rowoff(prev, k, n) + i * bw::laststride(prev)));
            bw::st_dt(xv.dtype, x, xb + i * xs, bw::ld_dt(xv.dtype, x, xb + i * xs) + pe);
        }
        return;
    }

    int64_t th[2], tw[2];
    float   wh[2], ww[2];
    if (mode == 0) {
        auto axis0 = [&](int64_t ci, int64_t sz, int64_t* t, float* w) {
            const float denom = static_cast<float>((sz - 1 > 1) ? (sz - 1) : 1);
            const float src = static_cast<float>(ci) * static_cast<float>(side - 1) / denom;
            const float fl = floorf(src);
            for (int k = 0; k < 2; ++k) {
                const int64_t tap = static_cast<int64_t>(fl) + k;
                t[k] = (tap < 0) ? 0 : ((tap > side - 1) ? (side - 1) : tap);
                const float d = fabsf(src - fl - static_cast<float>(k));
                w[k] = (1.0f - d > 0.0f) ? (1.0f - d) : 0.0f;
            }
        };
        axis0(gr, gh, th, wh);
        axis0(gc, gw, tw, ww);
    } else if (mode == 1) {
        auto axis1 = [&](int64_t at, int64_t d, int64_t* t, float* w) {
            if (d < 1) d = 1;
            at = (at < 0) ? 0 : ((at >= d) ? (d - 1) : at);
            float src = static_cast<float>(side) / static_cast<float>(d) * (static_cast<float>(at) + 0.5f) - 0.5f;
            if (src < 0.0f) src = 0.0f;
            int64_t i0 = static_cast<int64_t>(src);
            if (i0 > side - 1) i0 = side - 1;
            t[0] = i0;
            t[1] = (i0 < side - 1) ? (i0 + 1) : i0;
            w[1] = src - static_cast<float>(i0);
            w[0] = 1.0f - w[1];
        };
        axis1(gr, gh, th, wh);
        axis1(gc, gw, tw, ww);
    } else {
        auto axis2 = [&](int64_t ci, int64_t sz, int64_t* t, float* w) {
            if (sz < 1) sz = 1;
            const float src = static_cast<float>(side) / static_cast<float>(sz) * (static_cast<float>(ci) + 0.5f) - 0.5f;
            const float fl = floorf(src);
            for (int k = 0; k < 2; ++k) {
                const int64_t raw = static_cast<int64_t>(fl) + k;
                t[k] = (raw < 0) ? 0 : ((raw > side - 1) ? (side - 1) : raw);
                const float d = fabsf(src - fl - static_cast<float>(k));
                const float u = (1.0f - d > 0.0f) ? (1.0f - d) : 0.0f;
                w[k] = (raw >= 0 && raw <= side - 1) ? u : 0.0f;
            }
        };
        axis2(gr, gh, th, wh);
        axis2(gc, gw, tw, ww);
    }

    auto at_tab = [&](int64_t y, int64_t c) -> float {
        return bw::ld_dt(tabv.dtype, tab, bw::rowoff(tabv, y * side + c, n) + i * ts);
    };

    float acc = 0.0f;
    if (mode == 1) {
        const float r0 = ww[0] * at_tab(th[0], tw[0]) + ww[1] * at_tab(th[0], tw[1]);
        const float r1 = ww[0] * at_tab(th[1], tw[0]) + ww[1] * at_tab(th[1], tw[1]);
        acc = wh[0] * r0 + wh[1] * r1;
    } else {
        acc += at_tab(th[0], tw[0]) * (wh[0] * ww[0]);
        acc += at_tab(th[0], tw[1]) * (wh[0] * ww[1]);
        acc += at_tab(th[1], tw[0]) * (wh[1] * ww[0]);
        acc += at_tab(th[1], tw[1]) * (wh[1] * ww[1]);
    }
    const float pe = bw_round_dt(xv.dtype, acc);
    bw::st_dt(xv.dtype, x, xb + i * xs, bw::ld_dt(xv.dtype, x, xb + i * xs) + pe);
}

__global__ void bw_pool_rows_kernel(const void* x, bw::TensorView xv,
                                    void* y, bw::TensorView yv,
                                    int64_t rows, int64_t n, int64_t k, float mult) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t i = idx % n;
    const int64_t xs = bw::laststride(xv);
    float acc = 0.0f;
    for (int64_t j = 0; j < k; ++j) {
        acc += bw::ld_dt(xv.dtype, x, bw::rowoff(xv, r * k + j, n) + i * xs);
    }
    const float mean = bw_round_dt(yv.dtype, acc * (1.0f / static_cast<float>(k)));
    bw::st_dt(yv.dtype, y, bw::rowoff(yv, r, n) + i * bw::laststride(yv), mean * mult);
}

__global__ void bw_pool_cols_kernel(const void* x, bw::TensorView xv,
                                    void* y, bw::TensorView yv,
                                    int64_t M, int64_t n, int64_t nw, int64_t k, float mult) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * nw) return;
    const int64_t r = idx / nw;
    const int64_t c = idx % nw;
    const int64_t xb = bw::rowoff(xv, r, n), xs = bw::laststride(xv);
    float acc = 0.0f;
    for (int64_t j = 0; j < k; ++j) {
        acc += bw::ld_dt(xv.dtype, x, xb + (c * k + j) * xs);
    }
    const float mean = bw_round_dt(yv.dtype, acc * (1.0f / static_cast<float>(k)));
    bw::st_dt(yv.dtype, y, bw::rowoff(yv, r, nw) + c * bw::laststride(yv), mean * mult);
}

/* ================================================================== 5. Elem & Index ops */

__global__ void bw_relu_kernel(const void* x, bw::TensorView xv,
                               void* y, bw::TensorView yv,
                               int64_t rows, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n, i = idx % n;
    const float v = bw::ld_dt(xv.dtype, x, bw::rowoff(xv, r, n) + i * bw::laststride(xv));
    bw::st_dt(yv.dtype, y, bw::rowoff(yv, r, n) + i * bw::laststride(yv), v > 0.0f ? v : 0.0f);
}

__global__ void bw_situ_mul_kernel(const void* gu, bw::TensorView guv,
                                   void* y, bw::TensorView yv,
                                   int64_t rows, int64_t n, float gcap, float ucap) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n, i = idx % n;
    const int64_t gb = bw::rowoff(guv, r, 2 * n), gs = bw::laststride(guv);
    const float g = bw::ld_dt(guv.dtype, gu, gb + i * gs);
    const float u = bw::ld_dt(guv.dtype, gu, gb + (n + i) * gs);
    const float ga = (gcap > 0.0f) ? (gcap * tanhf(g / gcap)) : g;
    const float ua = (ucap > 0.0f) ? (ucap * tanhf(u / ucap)) : u;
    bw::st_dt(yv.dtype, y, bw::rowoff(yv, r, n) + i * bw::laststride(yv), (ga * bw_sigmoid(g)) * ua);
}

__global__ void bw_swiglu_step_kernel(const void* gu, bw::TensorView guv,
                                      void* y, bw::TensorView yv,
                                      int64_t rows, int64_t n, float limit) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n, i = idx % n;
    const int64_t gb = bw::rowoff(guv, r, 2 * n), gs = bw::laststride(guv);
    /* Propagate NaN matching std::min / std::clamp in ref_elementwise.cpp. */
    const float sg = bw_silu(bw::ld_dt(guv.dtype, gu, gb + i * gs));
    const float g  = isnan(sg) ? sg : fminf(sg, limit);
    const float ur = bw::ld_dt(guv.dtype, gu, gb + (n + i) * gs);
    const float u  = isnan(ur) ? ur : fminf(fmaxf(ur, -limit), limit);
    bw::st_dt(yv.dtype, y, bw::rowoff(yv, r, n) + i * bw::laststride(yv), g * u);
}

__global__ void bw_iota_kernel(void* y, bw::TensorView yv, int64_t n,
                               int64_t start, int64_t step, int64_t period, int is_flt) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t v = start + (period ? (i % period) : i) * step;
    if (is_flt) bw::st_dt(yv.dtype, y, bw::offlin(yv, i), static_cast<float>(v));
    else        bw::st_int(yv.dtype, y, bw::offlin(yv, i), v);
}

/* Deterministic column-parallel scatter_add_rows: race-free even when idx contains duplicates. */
__global__ void bw_scatter_add_rows_kernel(const void* v, bw::TensorView vv,
                                           const void* idx, bw::TensorView iv,
                                           void* x, bw::TensorView xv,
                                           int64_t M, int64_t dst_rows, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t vs = bw::laststride(vv);
    const int64_t xs = bw::laststride(xv);
    for (int64_t m = 0; m < M; ++m) {
        const int64_t r = bw::ld_int(iv.dtype, idx, bw::offlin(iv, m));
        if (r < 0 || r >= dst_rows) continue;
        const int64_t xo = bw::rowoff(xv, r, n) + i * xs;
        const float cur  = bw::ld_dt(xv.dtype, x, xo);
        const float add  = bw::ld_dt(vv.dtype, v, bw::rowoff(vv, m, n) + i * vs);
        bw::st_dt(xv.dtype, x, xo, cur + add);
    }
}

int bw_grid_embed_dispatch(const RadArgs* a, RadStream s, int mode, const char* lbl) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* tab = rad_arg_in(a, 1);
    const RadTensor* crd = rad_arg_in(a, 2);
    if (!x || !tab || !crd) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(tab->dtype) || !bw::is_int_or_mask_dt(crd->dtype))
        return RAD_E_DTYPE;

    const int64_t n    = rad_args_geti_or(a, "n", tab->rank ? tab->shape[tab->rank - 1] : 0);
    const int64_t side = rad_args_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || rad_tensor_numel(tab) < side * side * n) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(x, n);
    if (rows <= 0 || crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < rows)
        return RAD_E_SHAPE;

    const int64_t npre = (mode == 1) ? rad_args_geti_or(a, "n_prefix", 0) : 0;
    const RadTensor* pre = (mode == 1 && npre > 0 && a->n_t > 3) ? rad_arg_in(a, 3) : nullptr;
    if (npre > 0) {
        if (!pre || rad_tensor_numel(pre) < npre * n) return RAD_E_SHAPE;
        if (!bw::is_float_dt(pre->dtype)) return RAD_E_DTYPE;
    }

    bw::drain_stale_error(lbl);
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_grid_embed_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), tab->data, bw::make_view(tab),
        crd->data, bw::make_view(crd),
        pre ? pre->data : nullptr, bw::make_view(pre),
        rows, n, side, npre, mode);
    return bw::check_cuda(cudaGetLastError());
}

}  /* namespace */

extern "C" int bw_rad_ple_gate(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* k   = rad_arg_in(a, 0);
    const RadTensor* q   = rad_arg_in(a, 1);
    const RadTensor* v   = rad_arg_in(a, 2);
    const RadTensor* wk  = rad_arg_in(a, 3);
    const RadTensor* wq  = rad_arg_in(a, 4);
    const RadTensor* wc  = rad_arg_in(a, 5);
    const RadTensor* gv  = rad_arg_in(a, 6);
    const RadTensor* gvn = rad_arg_in(a, 7);
    if (!k || !q || !v || !wk || !wq || !wc || !gv || !gvn) return RAD_E_INVAL;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(q->dtype) || !bw::is_float_dt(v->dtype) ||
        !bw::is_float_dt(wk->dtype) || !bw::is_float_dt(wq->dtype) || !bw::is_float_dt(wc->dtype) ||
        !bw::is_float_dt(gv->dtype) || !bw::is_float_dt(gvn->dtype))
        return RAD_E_DTYPE;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 0);
    if (n <= 0 || hc <= 0) return RAD_E_SHAPE;
    const int64_t M  = rad_tensor_numel(v) / n;
    const int64_t hn = hc * n;
    if (M <= 0 || rad_tensor_numel(k) < M * hn || rad_tensor_numel(q) < M * hn ||
        rad_tensor_numel(v) < M * n || rad_tensor_numel(wk) < hn || rad_tensor_numel(wq) < hn ||
        rad_tensor_numel(wc) < hn || rad_tensor_numel(gv) < M * hn || rad_tensor_numel(gvn) < M * hn)
        return RAD_E_SHAPE;

    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const float geps = static_cast<float>(rad_args_getf_or(a, "gate_eps", 1e-6));

    bw::drain_stale_error("bw_ple_gate");
    const unsigned grid = static_cast<unsigned>(M * hc);
    bw_ple_gate_kernel<<<grid, kPleThreads, 0, bw::to_cuda_stream(s)>>>(
        k->data, bw::make_view(k), q->data, bw::make_view(q), v->data, bw::make_view(v),
        wk->data, bw::make_view(wk), wq->data, bw::make_view(wq), wc->data, bw::make_view(wc),
        gv->data, bw::make_view(gv), gvn->data, bw::make_view(gvn),
        M, n, hc, eps, wadd, geps);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_ple_conv(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* x     = rad_arg_in(a, 0);
    const RadTensor* w     = rad_arg_in(a, 1);
    const RadTensor* cs    = rad_arg_in(a, 2);
    const RadTensor* cu    = rad_arg_in(a, 3);
    const RadTensor* resid = rad_arg_in(a, 4);  /* optional */
    const RadTensor* sidx  = rad_arg_in(a, 5);  /* optional */
    const RadTensor* hini  = rad_arg_in(a, 6);  /* optional */
    const RadTensor* nacc  = rad_arg_in(a, 7);  /* optional */
    const RadTensor* y     = rad_arg_in(a, 8);
    if (!x || !w || !cs || !cu || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(w->dtype) || !bw::is_float_dt(y->dtype) ||
        (cs->data && !bw::is_float_dt(cs->dtype)) || !bw::is_int_or_mask_dt(cu->dtype))
        return RAD_E_DTYPE;
    if (resid && !bw::is_float_dt(resid->dtype)) return RAD_E_DTYPE;
    if (sidx && !bw::is_int_or_mask_dt(sidx->dtype)) return RAD_E_DTYPE;
    if (hini && !bw::is_int_or_mask_dt(hini->dtype)) return RAD_E_DTYPE;
    if (nacc && !bw::is_int_or_mask_dt(nacc->dtype)) return RAD_E_DTYPE;

    const int64_t n   = rad_args_geti_or(a, "n", 0);
    const int64_t wid = rad_args_geti_or(a, "width", 0);
    const int64_t dil = rad_args_geti_or(a, "dilation", 1);
    if (n <= 0 || wid <= 0 || dil <= 0) return RAD_E_SHAPE;
    const int64_t hist_len = (wid - 1) * dil;
    if (hist_len > kPleHistMax) return RAD_E_UNSUPPORTED;

    const int64_t M = rad_tensor_numel(x) / n;
    const int64_t N = rad_tensor_numel(cu) - 1;
    if (M <= 0 || N <= 0 || rad_tensor_numel(x) < M * n || rad_tensor_numel(y) < M * n ||
        rad_tensor_numel(w) < n * wid)
        return RAD_E_SHAPE;
    if (resid && rad_tensor_numel(resid) < M * n) return RAD_E_SHAPE;
    if ((sidx && rad_tensor_numel(sidx) < N) || (hini && rad_tensor_numel(hini) < N) ||
        (nacc && rad_tensor_numel(nacc) < N))
        return RAD_E_SHAPE;

    int64_t state_len = hist_len;
    int64_t max_slots = 0;
    if (cs->data) {
        if (cs->rank >= 3) {
            state_len = cs->shape[cs->rank - 1];
            if (state_len < hist_len || cs->shape[cs->rank - 2] < n) return RAD_E_SHAPE;
            max_slots = cs->shape[cs->rank - 3];
        } else {
            if (state_len <= 0) return RAD_E_SHAPE;
            max_slots = rad_tensor_numel(cs) / (n * state_len);
        }
        if (max_slots <= 0) return RAD_E_SHAPE;
    }

    bw::drain_stale_error("bw_ple_conv");
    const unsigned grid = static_cast<unsigned>((N * n + 255) / 256);
    bw_ple_conv_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), w->data, bw::make_view(w),
        cs->data, bw::make_view(cs), cu->data, bw::make_view(cu),
        resid ? resid->data : nullptr, bw::make_view(resid),
        sidx ? sidx->data : nullptr, bw::make_view(sidx),
        hini ? hini->data : nullptr, bw::make_view(hini),
        nacc ? nacc->data : nullptr, bw::make_view(nacc),
        y->data, bw::make_view(y), M, N, n, wid, dil, state_len, max_slots);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_ngram_ids(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 10) return RAD_E_INVAL;
    const RadTensor* tok   = rad_arg_in(a, 0);
    const RadTensor* st    = rad_arg_in(a, 1);
    const RadTensor* cu    = rad_arg_in(a, 2);
    const RadTensor* mult  = rad_arg_in(a, 3);
    const RadTensor* vsz   = rad_arg_in(a, 4);
    const RadTensor* off_  = rad_arg_in(a, 5);
    const RadTensor* sidx  = rad_arg_in(a, 6);
    const RadTensor* hini  = rad_arg_in(a, 7);
    const RadTensor* nacc  = rad_arg_in(a, 8);
    const RadTensor* ids   = rad_arg_in(a, 9);
    const RadTensor* ahead = (a->n_t > 10) ? rad_arg_in(a, 10) : nullptr;
    if (!tok || !st || !cu || !mult || !vsz || !off_ || !ids) return RAD_E_INVAL;
    if (!bw::is_int_dt(tok->dtype) || !bw::is_int_dt(st->dtype) ||
        !bw::is_int_dt(cu->dtype) || !bw::is_int_dt(mult->dtype) ||
        !bw::is_int_dt(vsz->dtype) || !bw::is_int_dt(off_->dtype) ||
        !bw::is_int_dt(ids->dtype))
        return RAD_E_DTYPE;
    if ((sidx && !bw::is_int_dt(sidx->dtype)) ||
        (hini && !bw::is_int_dt(hini->dtype)) ||
        (nacc && !bw::is_int_dt(nacc->dtype)) ||
        (ahead && !bw::is_int_dt(ahead->dtype)))
        return RAD_E_DTYPE;

    const int64_t heads = rad_args_geti_or(a, "heads", 0);
    const int64_t ngram = rad_args_geti_or(a, "ngram", 0);
    const int64_t eos   = rad_args_geti_or(a, "eos", -1);
    if (heads <= 0 || ngram < 2 || eos < 0 || (heads % (ngram - 1)) != 0) return RAD_E_SHAPE;
    if (ngram > 8) return RAD_E_UNSUPPORTED;

    /* Derive M from `ids` (NOT tok - A), so ckpt_cut p==0 (tok=T+A, ahead=RAD_NONE, ids=T) works! */
    const int64_t A     = ahead ? (rad_tensor_numel(ahead) / heads) : 0;
    const int64_t M     = bw::tensor_rows_for(ids, heads);
    const int64_t ctx   = ngram - 1;
    const int64_t n_seq = rad_tensor_numel(cu) - 1;
    const int64_t W     = (st->rank >= 2) ? st->shape[st->rank - 1] : ctx;
    if (M <= 0 || n_seq <= 0 || W < ctx || rad_tensor_numel(tok) < M + A ||
        rad_tensor_numel(mult) < ngram || rad_tensor_numel(vsz) < heads ||
        rad_tensor_numel(off_) < heads || rad_tensor_numel(ids) < M * heads)
        return RAD_E_SHAPE;
    if ((sidx && rad_tensor_numel(sidx) < n_seq) || (hini && rad_tensor_numel(hini) < n_seq) ||
        (nacc && rad_tensor_numel(nacc) < n_seq))
        return RAD_E_SHAPE;
    const int64_t max_slots = bw::tensor_rows_for(st, W);
    if (max_slots <= 0) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_ngram_ids");
    const unsigned grid = static_cast<unsigned>((n_seq + 63) / 64);
    bw_ngram_ids_kernel<<<grid, 64, 0, bw::to_cuda_stream(s)>>>(
        tok->data, bw::make_view(tok), st->data, bw::make_view(st),
        cu->data, bw::make_view(cu), mult->data, bw::make_view(mult),
        vsz->data, bw::make_view(vsz), off_->data, bw::make_view(off_),
        sidx ? sidx->data : nullptr, bw::make_view(sidx),
        hini ? hini->data : nullptr, bw::make_view(hini),
        nacc ? nacc->data : nullptr, bw::make_view(nacc),
        ids->data, bw::make_view(ids),
        ahead ? ahead->data : nullptr, bw::make_view(ahead),
        M, A, n_seq, heads, ngram, eos, W, max_slots);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_grid_embed(const RadArgs* a, RadStream s) {
    return bw_grid_embed_dispatch(a, s, 0, "bw_grid_embed");
}
extern "C" int bw_rad_grid_embed_hw(const RadArgs* a, RadStream s) {
    return bw_grid_embed_dispatch(a, s, 1, "bw_grid_embed_hw");
}
extern "C" int bw_rad_grid_embed_pad(const RadArgs* a, RadStream s) {
    return bw_grid_embed_dispatch(a, s, 2, "bw_grid_embed_pad");
}

extern "C" int bw_rad_pool_rows(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const int64_t k = rad_args_geti_or(a, "k", 0);
    const float mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    if (n <= 0 || k <= 0) return RAD_E_SHAPE;
    const int64_t rows_in = bw::tensor_rows_for(x, n);
    if (rows_in <= 0 || (rows_in % k) != 0) return RAD_E_SHAPE;
    const int64_t rows = rows_in / k;
    if (rad_tensor_numel(y) < rows * n) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_pool_rows");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_pool_rows_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), y->data, bw::make_view(y), rows, n, k, mult);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_pool_cols(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const int64_t k = rad_args_geti_or(a, "k", 0);
    const float mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    if (n <= 0 || k <= 0 || (n % k) != 0) return RAD_E_SHAPE;
    const int64_t M  = bw::tensor_rows_for(x, n);
    const int64_t nw = n / k;
    if (M <= 0 || rad_tensor_numel(y) < M * nw) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_pool_cols");
    const unsigned grid = static_cast<unsigned>((M * nw + 255) / 256);
    bw_pool_cols_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), y->data, bw::make_view(y), M, n, nw, k, mult);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_relu(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_numel(y));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (rows <= 0 || rad_tensor_numel(x) < rows * n) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_relu");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_relu_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), y->data, bw::make_view(y), rows, n);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_situ_mul(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* gu = rad_arg_in(a, 0);
    const RadTensor* y  = rad_arg_in(a, 1);
    if (!gu || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(gu->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_numel(y));
    const float gcap = static_cast<float>(rad_args_getf_or(a, "gate_cap", 0.0));
    const float ucap = static_cast<float>(rad_args_getf_or(a, "up_cap", 0.0));
    if (n <= 0) return RAD_E_SHAPE;
    if (!(gcap >= 0.0f) || !(ucap >= 0.0f) || !std::isfinite(gcap) || !std::isfinite(ucap))
        return RAD_E_INVAL;
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (rows <= 0 || rad_tensor_numel(gu) < rows * 2 * n) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_situ_mul");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_situ_mul_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        gu->data, bw::make_view(gu), y->data, bw::make_view(y), rows, n, gcap, ucap);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_swiglu_step(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* gu = rad_arg_in(a, 0);
    const RadTensor* y  = rad_arg_in(a, 1);
    if (!gu || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(gu->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 0.0));
    if (n < 1 || !std::isfinite(limit) || limit <= 0.0f || gu->rank != 2 || y->rank != 2 ||
        y->shape[0] < 1 || gu->shape[0] != y->shape[0] || gu->shape[1] != 2 * n || y->shape[1] != n)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_swiglu_step");
    const int64_t rows = y->shape[0];
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_swiglu_step_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        gu->data, bw::make_view(gu), y->data, bw::make_view(y), rows, n, limit);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_iota(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 1) return RAD_E_INVAL;
    const RadTensor* y = rad_arg_in(a, 0);
    if (!y) return RAD_E_INVAL;
    if (!bw::is_int_or_mask_dt(y->dtype) && !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t start  = rad_args_geti_or(a, "start", 0);
    const int64_t step   = rad_args_geti_or(a, "step", 1);
    const int64_t period = rad_args_geti_or(a, "period", 0);
    const int64_t n      = rad_tensor_numel(y);
    if (n <= 0 || period < 0) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_iota");
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    const int is_flt = bw::is_float_dt(y->dtype) ? 1 : 0;
    bw_iota_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        y->data, bw::make_view(y), n, start, step, period, is_flt);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_scatter_add_rows(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* v   = rad_arg_in(a, 0);
    const RadTensor* idx = rad_arg_in(a, 1);
    const RadTensor* x   = rad_arg_in(a, 2);
    if (!v || !idx || !x) return RAD_E_INVAL;
    if (!bw::is_float_dt(v->dtype) || !bw::is_float_dt(x->dtype) || !bw::is_int_or_mask_dt(idx->dtype))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t M        = bw::tensor_rows_for(v, n);
    const int64_t dst_rows = bw::tensor_rows_for(x, n);
    if (M <= 0 || dst_rows <= 0 || rad_tensor_numel(idx) < M) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_scatter_add_rows");
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    bw_scatter_add_rows_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        v->data, bw::make_view(v), idx->data, bw::make_view(idx),
        x->data, bw::make_view(x), M, dst_rows, n);
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== 13. pixtral_merge */

namespace {

inline bool bw_ranges_overlap(const void* a, int64_t a_bytes, const void* b, int64_t b_bytes) {
    if (!a || !b || a_bytes <= 0 || b_bytes <= 0) return false;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    return (pa <= pb) ? (pb - pa < static_cast<uintptr_t>(a_bytes))
                      : (pa - pb < static_cast<uintptr_t>(b_bytes));
}

inline int bw_float_esize(uint32_t dt) {
    if (dt == RAD_BF16 || dt == RAD_F16) return 2;
    if (dt == RAD_F32) return 4;
    return 0;
}

struct BwRowMap {
    int64_t s0 = 0;
    int64_t d1 = 0;
    int64_t s1 = 0;
    int64_t d2 = 0;
    int64_t s2 = 0;
    int64_t cs = 1;

    __host__ __device__ __forceinline__ int64_t row_off(int64_t r) const {
        if (d1 <= 0) return r * s0;
        if (d2 <= 0) return (r / d1) * s0 + (r % d1) * s1;
        const int64_t d12 = d1 * d2;
        return (r / d12) * s0 + ((r / d2) % d1) * s1 + (r % d2) * s2;
    }
};

inline bool bw_row_map_eq(const BwRowMap& a, const BwRowMap& b) {
    return a.s0 == b.s0 && a.d1 == b.d1 && a.s1 == b.s1 &&
           a.d2 == b.d2 && a.s2 == b.s2 && a.cs == b.cs;
}

/* Build a register-only row offset map matching libref/ref_common.h:rowoff (ranks 1..RAD_MAX_RANK),
 * folding contiguous outer dimensions into at most 3 strided axes, rejecting non-positive strides,
 * non-contiguous folded inner dims, overlapping output rows (when require_disjoint), and overflow. */
inline int bw_build_row_map(const RadTensor* ten, int64_t rows, int64_t cols, int esize,
                            bool require_disjoint, BwRowMap* out, int64_t* span_bytes_out) {
    if (!ten || rows <= 0 || cols <= 0 || esize <= 0 || ten->rank == 0 || ten->rank > RAD_MAX_RANK)
        return RAD_E_SHAPE;
    for (uint32_t i = 0; i < ten->rank; ++i) {
        if (ten->shape[i] <= 0 || ten->stride[i] <= 0) return RAD_E_STRIDE;
    }
    const int64_t cs = ten->stride[ten->rank - 1];
    BwRowMap m{};
    m.cs = cs;

    int64_t odim[RAD_MAX_RANK] = {};
    int64_t ostr[RAD_MAX_RANK] = {};
    int n_outer = 0;

    if (ten->rank == 1) {
        if (ten->shape[0] < rows * cols) return RAD_E_SHAPE;
        if (cols > (INT64_MAX / esize) / cs) return RAD_E_SHAPE;
        odim[0] = rows;
        ostr[0] = cols * cs;
        n_outer = 1;
    } else if (ten->rank == 2 && ten->shape[1] > cols && (ten->shape[1] % cols) == 0) {
        const int64_t inner = ten->shape[1] / cols;
        if (cols > (INT64_MAX / esize) / cs) return RAD_E_SHAPE;
        odim[0] = ten->shape[0]; ostr[0] = ten->stride[0];
        odim[1] = inner;         ostr[1] = cols * cs;
        n_outer = 2;
    } else {
        int split = -1;
        int64_t span = 1;
        for (int i = static_cast<int>(ten->rank) - 1; i >= 0; --i) {
            if (span > cols / ten->shape[i]) { span = cols + 1; break; }
            span *= ten->shape[i];
            if (span == cols) {
                /* Verify dims i..rank-1 are contiguous at stride cs so linear c*cs is exact. */
                int64_t expect = cs;
                for (int k = static_cast<int>(ten->rank) - 1; k > i; --k) {
                    if (ten->shape[k] > 1 && ten->stride[k] != expect) return RAD_E_STRIDE;
                    if (ten->shape[k] > (INT64_MAX / esize) / expect) return RAD_E_SHAPE;
                    expect *= ten->shape[k];
                }
                if (ten->shape[i] > 1 && ten->stride[i] != expect) return RAD_E_STRIDE;
                split = i;
                break;
            }
        }
        if (split < 0) return RAD_E_STRIDE;
        if (split == 0) {
            if (rows != 1) return RAD_E_SHAPE;
            n_outer = 0;
        } else {
            /* Collect outer dims 0..split-1, dropping size-1 axes and folding contiguous pairs. */
            for (int k = 0; k < split; ++k) {
                const int64_t dk = ten->shape[k];
                const int64_t sk = ten->stride[k];
                if (dk == 1) continue;
                if (n_outer > 0 && sk <= INT64_MAX / dk && ostr[n_outer - 1] == dk * sk) {
                    if (odim[n_outer - 1] > INT64_MAX / dk) return RAD_E_SHAPE;
                    odim[n_outer - 1] *= dk;
                    ostr[n_outer - 1]  = sk;
                } else {
                    odim[n_outer] = dk;
                    ostr[n_outer] = sk;
                    ++n_outer;
                }
            }
        }
    }

    if (n_outer > 3) return RAD_E_STRIDE;
    if (n_outer == 0) {
        m.s0 = 0;
    } else if (n_outer == 1) {
        m.s0 = ostr[0];
    } else if (n_outer == 2) {
        m.d1 = odim[1];
        m.s0 = ostr[0];
        m.s1 = ostr[1];
    } else { /* n_outer == 3 */
        m.d1 = odim[1];
        m.d2 = odim[2];
        if (m.d1 > INT64_MAX / m.d2) return RAD_E_SHAPE;
        m.s0 = ostr[0];
        m.s1 = ostr[1];
        m.s2 = ostr[2];
    }

    /* Validate maximum accessed element offset fits in int64_t bytes without overflow, and
     * enforce strictly disjoint output rows when require_disjoint is set. */
    const int64_t max_elems = INT64_MAX / esize;
    if ((cols - 1) > (max_elems - 1) / cs) return RAD_E_SHAPE;
    const int64_t col_max = (cols - 1) * cs;
    int64_t row_max = 0;
    const int64_t rlast = rows - 1;
    if (m.d1 <= 0) {
        if (rlast > 0) {
            if (require_disjoint && m.s0 <= col_max) return RAD_E_STRIDE;
            if (m.s0 > (max_elems - 1 - col_max) / rlast) return RAD_E_SHAPE;
        }
        row_max = rlast * m.s0;
    } else if (m.d2 <= 0) {
        const int64_t q = rlast / m.d1;
        const int64_t rem = (q > 0) ? (m.d1 - 1) : rlast;
        if (rem > 0 && require_disjoint && m.s1 <= col_max) return RAD_E_STRIDE;
        if (q > 0 && m.s0 > (max_elems - 1 - col_max) / q) return RAD_E_SHAPE;
        const int64_t part0 = q * m.s0;
        if (rem > 0 && m.s1 > (max_elems - 1 - col_max - part0) / rem) return RAD_E_SHAPE;
        if (q > 0 && require_disjoint && m.s0 <= rem * m.s1 + col_max) return RAD_E_STRIDE;
        row_max = part0 + rem * m.s1;
    } else {
        const int64_t d12 = m.d1 * m.d2;
        const int64_t q0 = rlast / d12;
        const int64_t q1 = (q0 > 0) ? (m.d1 - 1) : ((rlast / m.d2) % m.d1);
        const int64_t q2 = (rlast >= m.d2) ? (m.d2 - 1) : rlast;
        if (q2 > 0 && require_disjoint && m.s2 <= col_max) return RAD_E_STRIDE;
        if (q0 > 0 && m.s0 > (max_elems - 1 - col_max) / q0) return RAD_E_SHAPE;
        int64_t acc = q0 * m.s0;
        if (q1 > 0 && m.s1 > (max_elems - 1 - col_max - acc) / q1) return RAD_E_SHAPE;
        acc += q1 * m.s1;
        if (q2 > 0 && m.s2 > (max_elems - 1 - col_max - acc) / q2) return RAD_E_SHAPE;
        if (q1 > 0 && require_disjoint && m.s1 <= q2 * m.s2 + col_max) return RAD_E_STRIDE;
        if (q0 > 0 && require_disjoint && m.s0 <= q1 * m.s1 + q2 * m.s2 + col_max)
            return RAD_E_STRIDE;
        row_max = acc + q2 * m.s2;
    }

    *out = m;
    *span_bytes_out = (row_max + col_max + 1) * esize;
    return RAD_OK;
}

}  /* namespace */

template <typename T>
__global__ __launch_bounds__(256) void bw_pixtral_merge_kernel(
    const T* __restrict__ x, int64_t x_ld, int64_t x_cs,
    const int32_t* __restrict__ crd, int64_t crd_rs, int64_t crd_ps,
    T* __restrict__ y, int64_t y_ld, int64_t y_cs,
    int64_t M, int64_t N, int64_t K) {
    const int64_t kk = K * K;
    const int64_t out_rows = M / kk;
    for (int64_t p = static_cast<int64_t>(blockIdx.y); p < M; p += static_cast<int64_t>(gridDim.y)) {
        const int64_t row = static_cast<int64_t>(crd[p * crd_ps]);
        const int64_t col = static_cast<int64_t>(crd[crd_rs + p * crd_ps]);
        const int64_t h   = static_cast<int64_t>(crd[2 * crd_rs + p * crd_ps]);
        const int64_t w   = static_cast<int64_t>(crd[3 * crd_rs + p * crd_ps]);
        if (row < 0 || col < 0 || h <= 0 || w <= 0 || row >= h || col >= w) continue;
        if ((row % K) != 0 || (col % K) != 0 || (h % K) != 0 || (w % K) != 0) continue;
        if (row > 0 && w > p / row) continue;
        const int64_t base = p - row * w - col;
        if (base < 0 || (base % kk) != 0) continue;
        if (K > 1 && (p + (K - 1) >= M || w > (M - 1 - p - (K - 1)) / (K - 1))) continue;
        const int64_t dst = base / kk + (row / K) * (w / K) + (col / K);
        if (dst < 0 || dst >= out_rows) continue;
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
             c < N; c += static_cast<int64_t>(gridDim.x) * 256) {
            const int64_t y_base = dst * y_ld + c * kk * y_cs;
            for (int64_t dy = 0; dy < K; ++dy) {
                const int64_t src_row = (p + dy * w) * x_ld + c * x_cs;
                for (int64_t dx = 0; dx < K; ++dx) {
                    y[y_base + (dy * K + dx) * y_cs] = x[src_row + dx * x_ld];
                }
            }
        }
    }
}

extern "C" int bw_rad_pixtral_merge(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* crd = rad_arg_in(a, 1);
    const RadTensor* y   = rad_arg_in(a, 2);
    if (!x || !crd || !y) return RAD_E_INVAL;
    if (crd->dtype != RAD_I32 || x->dtype != y->dtype ||
        (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const int64_t M_cap = rad_args_geti_or(a, "M", 0);
    const int64_t N     = rad_args_geti_or(a, "n", 0);
    const int64_t K     = rad_args_geti_or(a, "merge", 0);
    const int64_t M     = x->rank == 2 ? x->shape[0] : 0;
    if (M <= 0 || M > M_cap || N <= 0 || K <= 0 || K > M || M / K < K) return RAD_E_SHAPE;
    const int64_t kk = K * K;
    if ((M % kk) != 0 || N > INT64_MAX / kk) return RAD_E_SHAPE;
    const int64_t out_rows = M / kk;
    const int64_t out_cols = N * kk;
    const int esize = (x->dtype == RAD_BF16) ? 2 : 4;

    auto ok_mat = [esize](const RadTensor* t, int64_t r, int64_t c, int64_t* span_bytes) -> bool {
        if (t->rank != 2 || t->shape[0] != r || t->shape[1] != c) return false;
        if (t->stride[0] <= 0 || t->stride[1] <= 0) return false;
        const int64_t lim = INT64_MAX / esize;
        if (c - 1 > (lim - 1) / t->stride[1]) return false;
        const int64_t row_span = (c - 1) * t->stride[1];
        if (t->stride[0] <= row_span) return false;
        if (r - 1 > (lim - 1 - row_span) / t->stride[0]) return false;
        *span_bytes = ((r - 1) * t->stride[0] + row_span + 1) * esize;
        return true;
    };
    int64_t x_bytes = 0, y_bytes = 0;
    if (!ok_mat(x, M, N, &x_bytes) || !ok_mat(y, out_rows, out_cols, &y_bytes)) return RAD_E_SHAPE;
    if (crd->rank != 2 || crd->shape[0] != 4 || crd->shape[1] != M ||
        crd->stride[0] <= 0 || crd->stride[1] <= 0)
        return RAD_E_SHAPE;
    const int64_t crd_lim = INT64_MAX / 4;
    if (M - 1 > (crd_lim - 1) / crd->stride[1]) return RAD_E_SHAPE;
    const int64_t crd_row_span = (M - 1) * crd->stride[1];
    if (crd->stride[0] > (crd_lim - 1 - crd_row_span) / 3) return RAD_E_SHAPE;
    const int64_t crd_bytes = (3 * crd->stride[0] + crd_row_span + 1) * 4;

    if (bw_ranges_overlap(x->data, x_bytes, y->data, y_bytes) ||
        bw_ranges_overlap(crd->data, crd_bytes, y->data, y_bytes))
        return RAD_E_INVAL;

    bw::drain_stale_error("bw_pixtral_merge");
    const unsigned gx = static_cast<unsigned>(std::min<int64_t>((N + 255) / 256, 65535));
    const unsigned gy = static_cast<unsigned>(std::min<int64_t>(M, 65535));
    const dim3 grid(gx ? gx : 1u, gy ? gy : 1u);
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (x->dtype == RAD_BF16) {
        bw_pixtral_merge_kernel<uint16_t><<<grid, 256, 0, cs>>>(
            static_cast<const uint16_t*>(x->data), x->stride[0], x->stride[1],
            static_cast<const int32_t*>(crd->data), crd->stride[0], crd->stride[1],
            static_cast<uint16_t*>(y->data), y->stride[0], y->stride[1], M, N, K);
    } else {
        bw_pixtral_merge_kernel<uint32_t><<<grid, 256, 0, cs>>>(
            static_cast<const uint32_t*>(x->data), x->stride[0], x->stride[1],
            static_cast<const int32_t*>(crd->data), crd->stride[0], crd->stride[1],
            static_cast<uint32_t*>(y->data), y->stride[0], y->stride[1], M, N, K);
    }
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== 14. window_order */

__device__ __forceinline__ int64_t bw_imin64(int64_t a, int64_t b) { return a < b ? a : b; }

__global__ __launch_bounds__(256, 1) void bw_window_order_kernel(
    const int32_t* __restrict__ crd, const int32_t* __restrict__ cu,
    int32_t* __restrict__ idx, int32_t* __restrict__ inv,
    int32_t* __restrict__ pos, int32_t* __restrict__ cuw,
    int64_t P, int64_t M, int64_t cplane, int64_t pplane,
    int64_t cu_len, int64_t cuw_len, int64_t window) {
    /* Phase 1: identity over [0, P) and initial (col+1, row+1) rotary positions. */
    for (int64_t p = threadIdx.x; p < P; p += 256) {
        idx[p] = static_cast<int32_t>(p);
        inv[p] = static_cast<int32_t>(p);
        if (p < M) {
            pos[p]          = static_cast<int32_t>(static_cast<int64_t>(crd[cplane + p]) + 1);
            pos[pplane + p] = static_cast<int32_t>(static_cast<int64_t>(crd[p]) + 1);
        } else {
            pos[p]          = 1;
            pos[pplane + p] = 1;
        }
    }
    if (window <= 0) {
        if (threadIdx.x == 0) {
            if (cu && cu_len > 0) {
                const int64_t k = cu_len < cuw_len ? cu_len : cuw_len;
                for (int64_t i = 0; i < k; ++i) cuw[i] = cu[i];
                const int32_t last = k > 0 ? cuw[k - 1] : 0;
                for (int64_t i = k; i < cuw_len; ++i) cuw[i] = last;
            } else {
                if (cuw_len > 0) cuw[0] = 0;
                for (int64_t i = 1; i < cuw_len; ++i) cuw[i] = static_cast<int32_t>(M);
            }
        }
        return;
    }
    __syncthreads();

    auto cu_at = [&](int64_t i) -> int64_t {
        if (cu) return static_cast<int64_t>(cu[i]);
        return i == 0 ? 0 : M;
    };
    const int64_t eff_cu_len = cu ? cu_len : 2;

    /* Phase 2: thread 0 writes cumulative window boundaries into cuw[0..cuw_len-1],
     * terminating immediately once nwin reaches cuw_len to prevent TDR hangs on hostile inputs. */
    if (threadIdx.x == 0) {
        int64_t slot = 0;
        int64_t nwin = 0;
        for (int64_t s = 0; s + 1 < eff_cu_len && cu_at(s) < M && nwin < cuw_len; ++s) {
            const int64_t start = cu_at(s) < 0 ? 0 : cu_at(s);
            int64_t end = cu_at(s + 1);
            if (end > M) end = M;
            int64_t gh = start < end ? static_cast<int64_t>(crd[2 * cplane + start]) : 1;
            int64_t gw = start < end ? static_cast<int64_t>(crd[3 * cplane + start]) : 1;
            if (gh < 1) gh = 1;
            if (gw < 1) gw = 1;
            const int64_t nh = (gh + window - 1) / window;
            const int64_t nw = (gw + window - 1) / window;
            for (int64_t wr = 0; wr < nh && nwin < cuw_len; ++wr) {
                const int64_t rows_in = bw_imin64(window, gh - wr * window);
                for (int64_t wc = 0; wc < nw && nwin < cuw_len; ++wc) {
                    const int64_t cols_in = bw_imin64(window, gw - wc * window);
                    cuw[nwin] = static_cast<int32_t>(slot);
                    ++nwin;
                    slot += rows_in * cols_in;
                }
            }
        }
        if (nwin < cuw_len) {
            cuw[nwin] = static_cast<int32_t>(slot);
            for (int64_t i = nwin + 1; i < cuw_len; ++i) cuw[i] = static_cast<int32_t>(slot);
        }
    }
    __syncthreads();

    /* Phase 3: scatter idx, inv, and permuted rotary pos[2, pplane] with 64-bit bounds checks. */
    for (int64_t p = threadIdx.x; p < M; p += 256) {
        const int64_t r  = static_cast<int64_t>(crd[p]);
        const int64_t c  = static_cast<int64_t>(crd[cplane + p]);
        int64_t       gw = static_cast<int64_t>(crd[3 * cplane + p]);
        if (gw < 1) gw = 1;
        int64_t wr = r / window;
        int64_t wc = c / window;
        if (wr < 0) wr = 0;
        if (wc < 0) wc = 0;
        int64_t cols_in = bw_imin64(window, gw - wc * window);
        if (cols_in < 1) cols_in = 1;

        int64_t s = 0;
        int64_t wbefore = 0;
        bool overflow = false;
        for (; s + 1 < eff_cu_len && cu_at(s + 1) <= p; ++s) {
            const int64_t tstart = cu_at(s) < 0 ? 0 : cu_at(s);
            int64_t tend = cu_at(s + 1);
            if (tend > M) tend = M;
            int64_t th  = tstart < tend ? static_cast<int64_t>(crd[2 * cplane + tstart]) : 1;
            int64_t tw_ = tstart < tend ? static_cast<int64_t>(crd[3 * cplane + tstart]) : 1;
            if (th < 1) th = 1;
            if (tw_ < 1) tw_ = 1;
            const int64_t tnh = (th + window - 1) / window;
            const int64_t tnw = (tw_ + window - 1) / window;
            if (tnh > cuw_len || tnw > cuw_len || tnh * tnw > cuw_len - wbefore) {
                overflow = true;
                break;
            }
            wbefore += tnh * tnw;
        }
        if (overflow) continue;
        const int64_t start = (s < eff_cu_len && cu_at(s) > 0) ? cu_at(s) : 0;
        int64_t sgw = start < M ? static_cast<int64_t>(crd[3 * cplane + start]) : 1;
        if (sgw < 1) sgw = 1;
        const int64_t nw = (sgw + window - 1) / window;
        if (wr > cuw_len || wc >= cuw_len || (wr > 0 && nw > cuw_len / wr)) continue;
        const int64_t wid = wbefore + wr * nw + wc;
        if (wid < 0 || wid >= cuw_len) continue;
        const int64_t at = static_cast<int64_t>(cuw[wid]) +
                           (r - wr * window) * cols_in + (c - wc * window);
        if (at < 0 || at >= M) continue;
        idx[at]          = static_cast<int32_t>(p);
        inv[p]           = static_cast<int32_t>(at);
        pos[at]          = static_cast<int32_t>(c + 1);
        pos[pplane + at] = static_cast<int32_t>(r + 1);
    }
}

extern "C" int bw_rad_window_order(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* crd = rad_arg_in(a, 0);
    const RadTensor* cu  = rad_arg_in(a, 1); /* optional */
    const RadTensor* idx = rad_arg_in(a, 2);
    const RadTensor* inv = rad_arg_in(a, 3);
    const RadTensor* pos = rad_arg_in(a, 4);
    const RadTensor* cuw = rad_arg_in(a, 5);
    if (!crd || !idx || !inv || !pos || !cuw) return RAD_E_INVAL;
    if (crd->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32) ||
        idx->dtype != RAD_I32 || inv->dtype != RAD_I32 ||
        pos->dtype != RAD_I32 || cuw->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if ((cu && !rad_tensor_is_contiguous(cu)) || !rad_tensor_is_contiguous(idx) ||
        !rad_tensor_is_contiguous(inv) || !rad_tensor_is_contiguous(cuw))
        return RAD_E_STRIDE;

    const int64_t M_param = rad_args_geti_or(a, "M", 0);
    const int64_t window  = rad_args_geti_or(a, "window", 0);
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] <= 0 || crd->stride[1] != 1)
        return RAD_E_SHAPE;
    if (crd->stride[0] < crd->shape[1]) return RAD_E_STRIDE;
    const int64_t P = crd->shape[1];
    const int64_t M = (M_param > 0 && M_param < P) ? M_param : P;
    if (M <= 0 || P > INT32_MAX || (M_param > 0 && M > M_param)) return RAD_E_SHAPE;
    const int64_t cplane = crd->stride[0];
    if (cplane > (INT64_MAX / 4 - P) / 3) return RAD_E_SHAPE;

    int64_t pplane = 0;
    if (pos->rank == 1) {
        if (pos->stride[0] != 1 || rad_tensor_numel(pos) < 2 * P) return RAD_E_SHAPE;
        pplane = P;
    } else if (pos->rank == 2) {
        if (pos->shape[0] < 2 || pos->shape[1] < P || pos->stride[1] != 1) return RAD_E_SHAPE;
        if (pos->stride[0] < pos->shape[1]) return RAD_E_STRIDE;
        pplane = pos->stride[0];
    } else {
        return RAD_E_SHAPE;
    }
    if (pplane > INT64_MAX / 4 - P) return RAD_E_SHAPE;
    const int64_t cu_len      = cu ? rad_tensor_numel(cu) : 0;
    const int64_t raw_cuw_len = rad_tensor_numel(cuw);
    if ((cu && (cu_len < 2 || cu_len > INT64_MAX / 4)) ||
        rad_tensor_numel(idx) < P || rad_tensor_numel(inv) < P ||
        raw_cuw_len < 2 || raw_cuw_len > INT64_MAX / 4)
        return RAD_E_SHAPE;
    /* Match libref/ref_elementwise.cpp:ref_window_order, which writes at most M + 1 entries
     * into cuw[0..M] and leaves any tail cuw[M+1..] untouched. */
    const int64_t cuw_len = std::min<int64_t>(raw_cuw_len, M + 1);
    if (window > INT_MAX || window < INT_MIN) return RAD_E_INVAL;

    /* Reject aliasing between any output and any input or other output. */
    const int64_t crd_b = (3 * cplane + P) * 4;
    const int64_t cu_b  = cu ? cu_len * 4 : 0;
    const int64_t idx_b = P * 4;
    const int64_t inv_b = P * 4;
    const int64_t pos_b = (pplane + P) * 4;
    const int64_t cuw_b = cuw_len * 4;
    const void* outs[4]  = { idx->data, inv->data, pos->data, cuw->data };
    const int64_t ob[4]  = { idx_b,     inv_b,     pos_b,     cuw_b };
    for (int i = 0; i < 4; ++i) {
        if (bw_ranges_overlap(outs[i], ob[i], crd->data, crd_b)) return RAD_E_INVAL;
        if (cu && bw_ranges_overlap(outs[i], ob[i], cu->data, cu_b)) return RAD_E_INVAL;
        for (int j = i + 1; j < 4; ++j) {
            if (bw_ranges_overlap(outs[i], ob[i], outs[j], ob[j])) return RAD_E_INVAL;
        }
    }

    bw::drain_stale_error("bw_window_order");
    bw_window_order_kernel<<<1, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const int32_t*>(crd->data),
        cu ? static_cast<const int32_t*>(cu->data) : nullptr,
        static_cast<int32_t*>(idx->data), static_cast<int32_t*>(inv->data),
        static_cast<int32_t*>(pos->data), static_cast<int32_t*>(cuw->data),
        P, M, cplane, pplane, cu_len, cuw_len, window);
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== 15. table_add */

__global__ __launch_bounds__(256) void bw_table_add_kernel(
    const void* __restrict__ x, int x_dt, BwRowMap xm,
    const void* __restrict__ t, int t_dt, int64_t t_cs,
    void* __restrict__ y, int y_dt, BwRowMap ym,
    int64_t rows, int64_t L, int64_t n) {
    const int64_t Ln    = L * n;
    const int64_t total = rows * Ln;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total; idx += stride) {
        const int64_t r  = idx / Ln;
        const int64_t lc = idx % Ln;
        const int64_t c  = lc % n;
        const float xv = bw::ld_dt(x_dt, x, xm.row_off(r) + c * xm.cs);
        const float tv = bw::ld_dt(t_dt, t, lc * t_cs);
        bw::st_dt(y_dt, y, ym.row_off(r) + lc * ym.cs, xv + tv);
    }
}

/* Dedicated in-place L==1 kernel with no aliased __restrict__ pointers (used by Muse i8 vision). */
__global__ __launch_bounds__(256) void bw_table_add_inplace_kernel(
    void* __restrict__ xy, int xy_dt, BwRowMap xym,
    const void* __restrict__ t, int t_dt, int64_t t_cs,
    int64_t rows, int64_t n) {
    const int64_t total = rows * n;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total; idx += stride) {
        const int64_t r   = idx / n;
        const int64_t c   = idx % n;
        const int64_t off = xym.row_off(r) + c * xym.cs;
        const float xv = bw::ld_dt(xy_dt, xy, off);
        const float tv = bw::ld_dt(t_dt, t, c * t_cs);
        bw::st_dt(xy_dt, xy, off, xv + tv);
    }
}

extern "C" int bw_rad_table_add(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* t = rad_arg_in(a, 1);
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !t || !y) return RAD_E_INVAL;
    const int x_es = bw_float_esize(x->dtype);
    const int t_es = bw_float_esize(t->dtype);
    const int y_es = bw_float_esize(y->dtype);
    if (x_es <= 0 || t_es <= 0 || y_es <= 0) return RAD_E_DTYPE;

    auto valid_rank_shape = [](const RadTensor* ten) -> bool {
        if (ten->rank == 0 || ten->rank > RAD_MAX_RANK) return false;
        for (uint32_t i = 0; i < ten->rank; ++i) {
            if (ten->shape[i] <= 0 || ten->stride[i] <= 0) return false;
        }
        return true;
    };
    if (!valid_rank_shape(x) || !valid_rank_shape(t) || !valid_rank_shape(y))
        return RAD_E_SHAPE;

    const int64_t M_cap = rad_args_geti_or(a, "M", 0);
    const int64_t n     = rad_args_geti_or(a, "n", 0);
    const int64_t L     = rad_args_geti_or(a, "L", 0);
    if (n <= 0 || L <= 0 || n > INT64_MAX / L) return RAD_E_SHAPE;
    const int64_t Ln = L * n;
    if (rad_tensor_numel(t) < Ln) return RAD_E_SHAPE;
    const int64_t rows = bw::tensor_rows_for(y, Ln);
    if (rows <= 0 || bw::tensor_rows_for(x, n) < rows) return RAD_E_SHAPE;
    if (M_cap > 0 && rows > M_cap) return RAD_E_SHAPE;
    if (rows > INT64_MAX / Ln) return RAD_E_SHAPE;

    /* Match libref/ref_gen.cpp:ref_table_add linear table indexing (lc * laststride(T)). */
    const int64_t t_cs = t->stride[t->rank - 1];
    if (t->rank >= 2) {
        int64_t expect = t_cs;
        for (int i = static_cast<int>(t->rank) - 1; i >= 0; --i) {
            if (t->shape[i] > 1 && t->stride[i] != expect) return RAD_E_STRIDE;
            if (t->shape[i] > (INT64_MAX / t_es) / expect) return RAD_E_SHAPE;
            expect *= t->shape[i];
        }
    }
    if ((Ln - 1) > (INT64_MAX / t_es - 1) / t_cs) return RAD_E_SHAPE;
    const int64_t t_bytes = ((Ln - 1) * t_cs + 1) * t_es;

    BwRowMap xm{}, ym{};
    int64_t x_bytes = 0, y_bytes = 0;
    const int rc_x = bw_build_row_map(x, rows, n, x_es, /*require_disjoint=*/false, &xm, &x_bytes);
    if (rc_x != RAD_OK) return rc_x;
    const int rc_y = bw_build_row_map(y, rows, Ln, y_es, /*require_disjoint=*/true, &ym, &y_bytes);
    if (rc_y != RAD_OK) return rc_y;

    if (bw_ranges_overlap(y->data, y_bytes, t->data, t_bytes)) return RAD_E_INVAL;
    const bool xy_overlap = bw_ranges_overlap(y->data, y_bytes, x->data, x_bytes);
    const bool exact_inplace = (L == 1 && y->data == x->data && x->dtype == y->dtype &&
                                bw_row_map_eq(xm, ym));
    if (xy_overlap && !exact_inplace) return RAD_E_INVAL;

    bw::drain_stale_error("bw_table_add");
    const int64_t total = rows * Ln;
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 65535));
    if (exact_inplace) {
        bw_table_add_inplace_kernel<<<grid ? grid : 1u, 256, 0, bw::to_cuda_stream(s)>>>(
            y->data, static_cast<int>(y->dtype), ym,
            t->data, static_cast<int>(t->dtype), t_cs, rows, n);
    } else {
        bw_table_add_kernel<<<grid ? grid : 1u, 256, 0, bw::to_cuda_stream(s)>>>(
            x->data, static_cast<int>(x->dtype), xm,
            t->data, static_cast<int>(t->dtype), t_cs,
            y->data, static_cast<int>(y->dtype), ym, rows, L, n);
    }
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== Pixtral Vision: pixtral_rope & embed_attn */

namespace {

/* Zero-stack exact sincos for finite angles: Cody-Waite hi/lo quadrant reduction to [-pi/4, pi/4]
 * in FP64 + degree-15/14 Taylor in FP64 (0 ULP FP32 error for |angle| <= 1e8, 0 B local stack
 * frame on sm_120). */
__device__ __forceinline__ void bw_sincos_f32_nospill(float angle, float* out_s, float* out_c) {
    if (!isfinite(angle)) { *out_s = NAN; *out_c = NAN; return; }
    constexpr double kTwoOverPi = 0.636619772367581343075535053490057448;
    constexpr double kPiOver2Hi = 1.570796326734125614166259765625;
    constexpr double kPiOver2Lo = 6.0771005065061922493212587424748e-11;
    const double a  = static_cast<double>(angle);
    const double qd = rint(a * kTwoOverPi);
    if (!(fabs(qd) < 4.5e15)) { *out_s = 0.0f; *out_c = 1.0f; return; }
    const int64_t qi = static_cast<int64_t>(qd);
    const double r  = (a - qd * kPiOver2Hi) - qd * kPiOver2Lo;
    const double r2 = r * r;
    const double sr = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 +
                      r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0 +
                      r2 * (1.0 / 6227020800.0 - r2 * (1.0 / 1307674368000.0))))))));
    const double cr = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 +
                      r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0 +
                      r2 * (1.0 / 479001600.0 - r2 * (1.0 / 87178291200.0)))))));
    const int quad = static_cast<int>(qi & 3);
    double sv = sr, cv = cr;
    if (quad == 1)      { sv =  cr; cv = -sr; }
    else if (quad == 2) { sv = -sr; cv = -cr; }
    else if (quad == 3) { sv = -cr; cv =  sr; }
    *out_s = static_cast<float>(sv);
    *out_c = static_cast<float>(cv);
}

/* 1 thread per (patch p, pair i < D/2): rotates Q & K heads [0, 2*H) in-place, V untouched.
 * Exact BF16 narrowing of cos/sin and each product before add/sub (matches libref/ref_pixtral.cpp). */
__global__ __launch_bounds__(256) void bw_pixtral_rope_kernel(
    void* __restrict__ x, uint32_t x_dt, int64_t x_rs, int64_t x_ls,
    const int32_t* __restrict__ rc, int64_t rc_s0, int64_t rc_s1,
    int64_t M, int64_t D, int64_t H, double neg_log_theta) {
    const int64_t half_d = D >> 1;
    const int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * half_d) return;

    const int64_t p    = idx / half_d;
    const int64_t i    = idx % half_d;
    const int64_t quad = D >> 2;
    const int64_t axis = i / quad;
    const int64_t j    = i % quad;

    const int32_t pos_i = rc[axis * rc_s0 + p * rc_s1];
    if (pos_i < 0) return;
    const double pos  = static_cast<double>(pos_i);
    const double expo = static_cast<double>(4 * j + 2 * axis) / static_cast<double>(D);
    const float  inv  = static_cast<float>(exp(neg_log_theta * expo));
    const float  angle = static_cast<float>(pos) * inv;
    float sf = 0.0f, cf = 0.0f;
    bw_sincos_f32_nospill(angle, &sf, &cf);
    const float c     = bw::round_dt(x_dt, cf);
    const float s     = bw::round_dt(x_dt, sf);

    const int64_t base = p * x_rs;
    for (int64_t h = 0; h < 2 * H; ++h) {
        const int64_t u  = base + (h * D + i) * x_ls;
        const int64_t v  = u + half_d * x_ls;
        const float   a0 = bw::ld_dt(x_dt, x, u);
        const float   b0 = bw::ld_dt(x_dt, x, v);
        bw::st_dt(x_dt, x, u,
                  bw::round_dt(x_dt, a0 * c) - bw::round_dt(x_dt, b0 * s));
        bw::st_dt(x_dt, x, v,
                  bw::round_dt(x_dt, b0 * c) + bw::round_dt(x_dt, a0 * s));
    }
}

struct BwEmbedAttnParams {
    const void*    q;
    const void*    k;
    const void*    v;
    const int32_t* cu;
    void*          out;
    int64_t        q_rs, q_ls, k_rs, k_ls, v_rs, v_ls, o_rs, o_ls, cu_s0;
    int64_t        M, D, H, G, S;
    float          scale;
    uint32_t       dt;
};
static_assert(sizeof(BwEmbedAttnParams) % 8 == 0, "BwEmbedAttnParams must have zero implicit padding");
static_assert(std::is_trivially_copyable<BwEmbedAttnParams>::value,
              "BwEmbedAttnParams must be trivially copyable");

/* Fast Pixtral/vision embed_attn for D <= 256 and segment length <= 4096 (17 KB SMEM, 0 spills).
 * 1 CTA (128 threads = 4 warps) per (query i, head h). Exact double rounding on score & prob. */
__global__ __launch_bounds__(128, 2) void bw_embed_attn_fast_kernel(BwEmbedAttnParams p) {
    __shared__ float s_q[256];
    __shared__ float s_scores[4096];

    const int64_t i    = static_cast<int64_t>(blockIdx.x);
    const int64_t h    = static_cast<int64_t>(blockIdx.y);
    const int     tid  = threadIdx.x;
    const int     wid  = tid >> 5;
    const int     lane = tid & 31;
    if (i >= p.M || h >= p.H) return;

    int64_t lo = 0, hi = p.S - 1, seg = -1;
    while (lo <= hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t b   = static_cast<int64_t>(p.cu[mid * p.cu_s0]);
        const int64_t e   = static_cast<int64_t>(p.cu[(mid + 1) * p.cu_s0]);
        if (i < b) hi = mid - 1;
        else if (i >= e) lo = mid + 1;
        else { seg = mid; break; }
    }
    if (seg < 0) return;
    const int64_t begin = static_cast<int64_t>(p.cu[seg * p.cu_s0]);
    const int64_t end   = static_cast<int64_t>(p.cu[(seg + 1) * p.cu_s0]);
    if (begin < 0 || end <= begin || end > p.M) return;
    const int64_t slen  = end - begin;

    const int64_t kh = h / p.G;
    const int64_t qb = i * p.q_rs + h * p.D * p.q_ls;
    const int64_t ob = i * p.o_rs + h * p.D * p.o_ls;

    for (int64_t d = tid; d < p.D; d += 128) s_q[d] = bw::ld_dt(p.dt, p.q, qb + d * p.q_ls);
    __syncthreads();

    if (slen <= 4096) {
        float lm = -INFINITY;
        for (int64_t off = wid; off < slen; off += 4) {
            const int64_t kb = (begin + off) * p.k_rs + kh * p.D * p.k_ls;
            float dot = 0.0f;
            for (int64_t d = lane; d < p.D; d += 32)
                dot += s_q[d] * bw::ld_dt(p.dt, p.k, kb + d * p.k_ls);
            dot = bw::warp_sum_f32(dot);
            if (lane == 0) {
                const float sc = bw::round_dt(p.dt, bw::round_dt(p.dt, dot) * p.scale);
                s_scores[off] = sc;
                if (sc > lm) lm = sc;
            }
        }
        const float maximum = bw::block_max_f32<128>(lm);

        float lsum = 0.0f;
        for (int64_t off = tid; off < slen; off += 128) {
            const float e = expf(s_scores[off] - maximum);
            s_scores[off] = e;
            lsum += e;
        }
        const float sum     = bw::block_sum_f32<128>(lsum);
        const float inv_sum = 1.0f / sum;

        float acc0 = 0.0f, acc1 = 0.0f;
        const int64_t d0 = tid;
        const int64_t d1 = tid + 128;
        for (int64_t off = 0; off < slen; ++off) {
            const float prob = bw::round_dt(p.dt, s_scores[off] * inv_sum);
            const int64_t vb = (begin + off) * p.v_rs + kh * p.D * p.v_ls;
            if (d0 < p.D) acc0 += prob * bw::ld_dt(p.dt, p.v, vb + d0 * p.v_ls);
            if (d1 < p.D) acc1 += prob * bw::ld_dt(p.dt, p.v, vb + d1 * p.v_ls);
        }
        if (d0 < p.D) bw::st_dt(p.dt, p.out, ob + d0 * p.o_ls, acc0);
        if (d1 < p.D) bw::st_dt(p.dt, p.out, ob + d1 * p.o_ls, acc1);
    } else {
        /* Use identical 128-thread block_sum_f32 reduction across all 3 passes so sc is
         * bit-identical between max, sum, and weighted-V passes (no sc > maximum flip). */
        float maximum = -INFINITY;
        for (int64_t off = 0; off < slen; ++off) {
            const int64_t kb = (begin + off) * p.k_rs + kh * p.D * p.k_ls;
            float dot = 0.0f;
            for (int64_t d = tid; d < p.D; d += 128)
                dot += s_q[d] * bw::ld_dt(p.dt, p.k, kb + d * p.k_ls);
            const float sc = bw::round_dt(p.dt, bw::round_dt(p.dt, bw::block_sum_f32<128>(dot)) * p.scale);
            if (sc > maximum) maximum = sc;
        }

        float sum = 0.0f;
        for (int64_t off = 0; off < slen; ++off) {
            const int64_t kb = (begin + off) * p.k_rs + kh * p.D * p.k_ls;
            float dot = 0.0f;
            for (int64_t d = tid; d < p.D; d += 128)
                dot += s_q[d] * bw::ld_dt(p.dt, p.k, kb + d * p.k_ls);
            const float sc = bw::round_dt(p.dt, bw::round_dt(p.dt, bw::block_sum_f32<128>(dot)) * p.scale);
            sum += expf(sc - maximum);
        }
        const float inv_sum = 1.0f / sum;

        float acc0 = 0.0f, acc1 = 0.0f;
        const int64_t d0 = tid, d1 = tid + 128;
        for (int64_t off = 0; off < slen; ++off) {
            const int64_t kb = (begin + off) * p.k_rs + kh * p.D * p.k_ls;
            float dot = 0.0f;
            for (int64_t d = tid; d < p.D; d += 128)
                dot += s_q[d] * bw::ld_dt(p.dt, p.k, kb + d * p.k_ls);
            const float sc   = bw::round_dt(p.dt, bw::round_dt(p.dt, bw::block_sum_f32<128>(dot)) * p.scale);
            const float prob = bw::round_dt(p.dt, expf(sc - maximum) * inv_sum);
            const int64_t vb = (begin + off) * p.v_rs + kh * p.D * p.v_ls;
            if (d0 < p.D) acc0 += prob * bw::ld_dt(p.dt, p.v, vb + d0 * p.v_ls);
            if (d1 < p.D) acc1 += prob * bw::ld_dt(p.dt, p.v, vb + d1 * p.v_ls);
        }
        if (d0 < p.D) bw::st_dt(p.dt, p.out, ob + d0 * p.o_ls, acc0);
        if (d1 < p.D) bw::st_dt(p.dt, p.out, ob + d1 * p.o_ls, acc1);
    }
}

/* General fallback for D > 256 (up to 2048): tiled over D in 128-wide chunks, 0 spills. */
__global__ __launch_bounds__(128, 2) void bw_embed_attn_gen_kernel(BwEmbedAttnParams p) {
    const int64_t i   = static_cast<int64_t>(blockIdx.x);
    const int64_t h   = static_cast<int64_t>(blockIdx.y);
    const int     tid = threadIdx.x;
    if (i >= p.M || h >= p.H) return;

    int64_t lo = 0, hi = p.S - 1, seg = -1;
    while (lo <= hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t b   = static_cast<int64_t>(p.cu[mid * p.cu_s0]);
        const int64_t e   = static_cast<int64_t>(p.cu[(mid + 1) * p.cu_s0]);
        if (i < b) hi = mid - 1;
        else if (i >= e) lo = mid + 1;
        else { seg = mid; break; }
    }
    if (seg < 0) return;
    const int64_t begin = static_cast<int64_t>(p.cu[seg * p.cu_s0]);
    const int64_t end   = static_cast<int64_t>(p.cu[(seg + 1) * p.cu_s0]);
    if (begin < 0 || end <= begin || end > p.M) return;

    const int64_t kh = h / p.G;
    const int64_t qb = i * p.q_rs + h * p.D * p.q_ls;
    const int64_t ob = i * p.o_rs + h * p.D * p.o_ls;

    float maximum = -INFINITY;
    for (int64_t j = begin; j < end; ++j) {
        const int64_t kb = j * p.k_rs + kh * p.D * p.k_ls;
        float dot = 0.0f;
        for (int64_t d = tid; d < p.D; d += 128)
            dot += bw::ld_dt(p.dt, p.q, qb + d * p.q_ls) * bw::ld_dt(p.dt, p.k, kb + d * p.k_ls);
        const float sc = bw::round_dt(p.dt, bw::round_dt(p.dt, bw::block_sum_f32<128>(dot)) * p.scale);
        if (sc > maximum) maximum = sc;
    }

    float sum = 0.0f;
    for (int64_t j = begin; j < end; ++j) {
        const int64_t kb = j * p.k_rs + kh * p.D * p.k_ls;
        float dot = 0.0f;
        for (int64_t d = tid; d < p.D; d += 128)
            dot += bw::ld_dt(p.dt, p.q, qb + d * p.q_ls) * bw::ld_dt(p.dt, p.k, kb + d * p.k_ls);
        const float sc = bw::round_dt(p.dt, bw::round_dt(p.dt, bw::block_sum_f32<128>(dot)) * p.scale);
        sum += expf(sc - maximum);
    }
    const float inv_sum = 1.0f / sum;

    for (int64_t d0 = 0; d0 < p.D; d0 += 128) {
        const int64_t d_out = d0 + tid;
        float acc = 0.0f;
        for (int64_t j = begin; j < end; ++j) {
            const int64_t kb = j * p.k_rs + kh * p.D * p.k_ls;
            float dot = 0.0f;
            for (int64_t d = tid; d < p.D; d += 128)
                dot += bw::ld_dt(p.dt, p.q, qb + d * p.q_ls) * bw::ld_dt(p.dt, p.k, kb + d * p.k_ls);
            const float sc   = bw::round_dt(p.dt, bw::round_dt(p.dt, bw::block_sum_f32<128>(dot)) * p.scale);
            const float prob = bw::round_dt(p.dt, expf(sc - maximum) * inv_sum);
            if (d_out < p.D) {
                const int64_t vb = j * p.v_rs + kh * p.D * p.v_ls;
                acc += prob * bw::ld_dt(p.dt, p.v, vb + d_out * p.v_ls);
            }
        }
        if (d_out < p.D) bw::st_dt(p.dt, p.out, ob + d_out * p.o_ls, acc);
    }
}

}  /* namespace */

extern "C" int bw_rad_pixtral_rope(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* rc = rad_arg_in(a, 1);
    if (!x || !rc) return RAD_E_INVAL;
    const int64_t M     = (x->rank == 2) ? x->shape[0] : 0;
    const int64_t D     = rad_args_geti_or(a, "head_dim", 0);
    const int64_t H     = rad_args_geti_or(a, "n_head", 0);
    const float   theta = static_cast<float>(rad_args_getf_or(a, "theta", 0.0));
    const int64_t M_cap = rad_args_geti_or(a, "M", M);
    if (M <= 0 || M > M_cap || D <= 0 || (D % 4) != 0 || H <= 0 || !(theta > 0.0f) ||
        !std::isfinite(theta) || x->rank != 2 || x->shape[1] != 3 * H * D ||
        rc->rank != 2 || rc->shape[0] != 2 || rc->shape[1] != M)
        return RAD_E_SHAPE;
    if (rc->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;

    const int64_t total  = M * (D >> 1);
    const int64_t grid64 = (total + 255) / 256;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    const double neg_log_theta = -std::log(static_cast<double>(theta));
    bw::drain_stale_error("bw_pixtral_rope");
    bw_pixtral_rope_kernel<<<static_cast<unsigned>(grid64), 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, x->dtype, x->stride[0], x->stride[1], static_cast<const int32_t*>(rc->data),
        rc->stride[0], rc->stride[1], M, D, H, neg_log_theta);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_embed_attn(const RadArgs* a, RadStream s) {
    const RadTensor* q   = rad_arg_in(a, 0);
    const RadTensor* k   = rad_arg_in(a, 1);
    const RadTensor* v   = rad_arg_in(a, 2);
    const RadTensor* cu  = rad_arg_in(a, 3);
    const RadTensor* out = rad_arg_in(a, 4);
    if (!q || !k || !v || !cu || !out) return RAD_E_INVAL;

    const int64_t M     = (q->rank == 2) ? q->shape[0] : 0;
    const int64_t M_cap = rad_args_geti_or(a, "M", M);
    const int64_t D     = rad_args_geti_or(a, "head_dim", 0);
    const int64_t G     = rad_args_geti_or(a, "gqa", 1);
    if (M <= 0 || M > M_cap || D <= 0 || D > 2048 || G <= 0 || q->shape[1] <= 0 ||
        (q->shape[1] % D) != 0 || k->rank != 2 || v->rank != 2 || out->rank != 2 ||
        cu->rank != 1 || rad_tensor_numel(cu) < 2 || k->shape[0] != M || v->shape[0] != M ||
        out->shape[0] != M)
        return RAD_E_SHAPE;
    const int64_t H = q->shape[1] / D;
    const int64_t S = rad_tensor_numel(cu) - 1;
    if ((H % G) != 0 || k->shape[1] != (H / G) * D || v->shape[1] != (H / G) * D ||
        out->shape[1] != H * D)
        return RAD_E_SHAPE;
    if (rad_args_geti_or(a, "causal", 0) != 0) return RAD_E_UNSUPPORTED;
    if ((q->dtype != RAD_BF16 && q->dtype != RAD_F32) || k->dtype != q->dtype ||
        v->dtype != q->dtype || out->dtype != q->dtype || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const float scale = static_cast<float>(
        rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(D))));
    if (!std::isfinite(scale) || !(scale > 0.0f)) return RAD_E_INVAL;
    if (out->data == k->data || out->data == v->data || (D > 256 && out->data == q->data))
        return RAD_E_INVAL;
    if (!bw::grid_fits_1d(M) || H > 65535) return RAD_E_SHAPE;

    BwEmbedAttnParams p{};
    p.q     = q->data;
    p.k     = k->data;
    p.v     = v->data;
    p.cu    = static_cast<const int32_t*>(cu->data);
    p.out   = out->data;
    p.q_rs  = q->stride[0];   p.q_ls  = q->stride[1];
    p.k_rs  = k->stride[0];   p.k_ls  = k->stride[1];
    p.v_rs  = v->stride[0];   p.v_ls  = v->stride[1];
    p.o_rs  = out->stride[0]; p.o_ls  = out->stride[1];
    p.cu_s0 = cu->stride[0];
    p.M     = M;
    p.D     = D;
    p.H     = H;
    p.G     = G;
    p.S     = S;
    p.scale = scale;
    p.dt    = q->dtype;

    bw::drain_stale_error("bw_embed_attn");
    dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(H));
    if (D <= 256) {
        bw_embed_attn_fast_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(p);
    } else {
        bw_embed_attn_gen_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(p);
    }
    return bw::check_cuda(cudaGetLastError());
}
