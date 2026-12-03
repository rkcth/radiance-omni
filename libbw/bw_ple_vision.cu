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
