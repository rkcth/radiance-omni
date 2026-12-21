// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* bw_ktqi_layout.cpp -- Host weight layout / relayout / unrelayout, operand shape, and
 * deterministic scratch sizing hooks for EXL3 / KTQ Phase 1 Dense ops in libbw (sm_120).
 *
 * Pure host C++ (no CUDA headers) so both libbw.so and bw_schema_probe.so compile cleanly.
 */
#include "bw_ktqi.h"
#include "rad_encoding.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

inline bool mul_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a > 0 && b > INT64_MAX / a) return false;
    *out = a * b;
    return true;
}

template <typename Fn>
void par_for(int64_t total, int64_t chunk, Fn fn) {
    if (total <= 0) return;
    const int64_t hw   = static_cast<int64_t>(std::max(1u, std::thread::hardware_concurrency()));
    const int64_t nthr = std::min(hw, std::max<int64_t>(1, (total + chunk - 1) / chunk));
    if (nthr <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> ts;
    try {
        ts.reserve(static_cast<size_t>(nthr));
        for (int64_t t = 0; t < nthr; ++t) {
            const int64_t lo = t * total / nthr;
            const int64_t hi = (t + 1) * total / nthr;
            if (lo < hi) ts.emplace_back(fn, lo, hi);
        }
        for (auto& th : ts) th.join();
    } catch (...) {
        for (auto& th : ts) {
            if (th.joinable()) th.join();
        }
        fn(0, total);
    }
}

void desc_fill(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    std::memset(d, 0, sizeof(*d));
    d->dtype = dt;
    d->rank  = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill      = fill;
    d->idx_const = -1;
}

int64_t record_bytes_safe(int64_t rows, int64_t cols, int m) {
    if (rows <= 0 || cols <= 0 || rows % 16 != 0 || cols % 16 != 0 || !ktqi_rate_ok(m)) return -1;
    const int64_t rw = ktqi_row_words(cols, m);
    int64_t words = 0, bytes = 0;
    if (!mul_ok(rows / 16, rw, &words)) return -1;
    if (!mul_ok(words, 4, &bytes)) return -1;
    return bytes;
}

/* Matches ktqi nt.c check(): validates encoding + selected plane against op geometry. */
int check_dense_weight(int operand, const RadParam* p, int n_p, const RadEncoding* enc,
                       const int* sel, const RadTensor* planes, int n_planes,
                       int64_t* out_rows, int64_t* out_cols, int* out_m, int* out_r16) {
    KtqiGeom g;
    int em = 0, ecb = 0, stacked = 0, o16 = 0;
    int64_t er = 0, ec = 0, row0 = 0, rec = 0;
    if (operand != KTQI_OPD_RECORD && operand != KTQI_OPD_SUH && operand != KTQI_OPD_SVH &&
        operand != KTQI_OPD_SUH1)
        return RAD_E_UNSUPPORTED;
    if (ktqi_geom_parse(p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_span_parse(p, n_p, g.N, &row0, &rec) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    if (em != g.m || ecb != g.cb) return RAD_E_DTYPE;
    if (rec > er || g.K > ec || er % 128 != 0 || ec % 128 != 0) return RAD_E_SHAPE;
    if (operand == KTQI_OPD_SUH1 && !stacked) return RAD_E_SHAPE;
    if (stacked && (rec != g.N || row0 != 0)) return RAD_E_UNSUPPORTED;
    if (o16 && (stacked || g.N % 128 != 0)) return RAD_E_UNSUPPORTED;
    if (o16 && g.act.kind != KTQ_ACT_F16 &&
        !(g.cb == KTQI_CB_MAD && g.act.kind == KTQ_ACT_A8G && g.act.group == 128))
        return RAD_E_UNSUPPORTED;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= static_cast<int>(enc->n_planes))
        return RAD_E_SHAPE;

    const char* want_role =
        operand == KTQI_OPD_RECORD ? "record"
      : operand == KTQI_OPD_SUH    ? "suh"
      : operand == KTQI_OPD_SVH    ? "svh"
                                   : "suh.1";
    if (std::strcmp(enc->plane[sel[0]].role, want_role) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2) return RAD_E_SHAPE;

    if (operand == KTQI_OPD_RECORD) {
        if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
        if (planes[0].shape[0] != rec / 16 || planes[0].shape[1] != ktqi_row_words(g.K, g.m))
            return RAD_E_SHAPE;
        if (record_bytes_safe(rec, g.K, g.m) <= 0) return RAD_E_SHAPE;
    } else {
        if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
        const int64_t want_n = (operand == KTQI_OPD_SVH) ? rec : g.K;
        int64_t got_n = 0;
        if (!mul_ok(planes[0].shape[0], planes[0].shape[1], &got_n) || got_n != want_n)
            return RAD_E_SHAPE;
    }

    if (out_rows) *out_rows = rec;
    if (out_cols) *out_cols = g.K;
    if (out_m)    *out_m    = em;
    if (out_r16)  *out_r16  = o16;
    return RAD_OK;
}

int check_vec_weight(int operand, int first_s, int max_planes, int64_t K,
                     const RadEncoding* enc, const int* sel, const RadTensor* planes, int n_planes) {
    if (operand < first_s || operand >= first_s + max_planes) return RAD_E_UNSUPPORTED;
    int em = 0, ecb = 0, stacked = 0, o16 = 0;
    int64_t er = 0, ec = 0;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= static_cast<int>(enc->n_planes))
        return RAD_E_SHAPE;
    if (std::strcmp(enc->plane[sel[0]].role, "suh") != 0 &&
        std::strcmp(enc->plane[sel[0]].role, "suh.1") != 0)
        return RAD_E_SHAPE;
    if (planes[0].rank != 2 || planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
    int64_t got_n = 0;
    if (!mul_ok(planes[0].shape[0], planes[0].shape[1], &got_n) || got_n != K) return RAD_E_SHAPE;
    return RAD_OK;
}

void rows_to_tiles_par(const uint32_t* rec, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16;
    const int64_t kt = cols / 16;
    const int64_t W  = m / 2;
    par_for(nt, 16, [&](int64_t lo, int64_t hi) {
        for (int64_t tn = lo; tn < hi; ++tn) {
            for (int64_t tk = 0; tk < kt; ++tk) {
                std::memcpy(out + (tk * nt + tn) * W, rec + (tn * kt + tk) * W,
                            static_cast<size_t>(W) * sizeof(uint32_t));
            }
        }
    });
}

void tiles_to_rows_par(const uint32_t* tiles, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16;
    const int64_t kt = cols / 16;
    const int64_t W  = m / 2;
    par_for(nt, 16, [&](int64_t lo, int64_t hi) {
        for (int64_t tn = lo; tn < hi; ++tn) {
            for (int64_t tk = 0; tk < kt; ++tk) {
                std::memcpy(out + (tn * kt + tk) * W, tiles + (tk * nt + tn) * W,
                            static_cast<size_t>(W) * sizeof(uint32_t));
            }
        }
    });
}

}  /* namespace */

extern "C" {

/* ================================================================== ktqi_dense & ktqi_rerank layout */

int bw_rad_layout_ktqi_dense(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                             const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t rows = 0, cols = 0;
    int m = 0, r16 = 0;
    const int rc = check_dense_weight(operand, p, n_p, enc, sel, planes, n_planes, &rows, &cols, &m, &r16);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof(*out));
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align    = 256;
    if (operand != KTQI_OPD_RECORD) {
        out->tag   = "ktqi.f16.vec";
        out->dtype = RAD_F16;
        out->bytes = planes[0].shape[0] * planes[0].shape[1] * 2;
        return RAD_OK;
    }
    out->tag   = r16 ? "ktqi.tiles.kmajor.r16" : "ktqi.tiles.kmajor";
    out->dtype = r16 ? KTQI_DT_TILES_R16 : KTQI_DT_TILES;
    out->bytes = record_bytes_safe(rows, cols, m);
    return out->bytes > 0 ? RAD_OK : RAD_E_SHAPE;
}

int bw_rad_relayout_ktqi_dense(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* planes, int n_planes,
                               void* dst, int64_t dst_bytes) {
    int64_t rows = 0, cols = 0;
    int m = 0;
    const int rc = check_dense_weight(operand, p, n_p, enc, sel, planes, n_planes, &rows, &cols, &m, nullptr);
    if (rc != RAD_OK) return rc;
    if (operand != KTQI_OPD_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
        std::memcpy(dst, planes[0].data, static_cast<size_t>(b));
        return RAD_OK;
    }
    const int64_t b = record_bytes_safe(rows, cols, m);
    if (b <= 0 || !dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
    rows_to_tiles_par(static_cast<const uint32_t*>(planes[0].data), rows, cols, m,
                      static_cast<uint32_t*>(dst));
    return RAD_OK;
}

int bw_rad_unrelayout_ktqi_dense(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const void* src, int64_t src_bytes,
                                 const RadTensor* planes, int n_planes) {
    int64_t rows = 0, cols = 0;
    int m = 0;
    const int rc = check_dense_weight(operand, p, n_p, enc, sel, planes, n_planes, &rows, &cols, &m, nullptr);
    if (rc != RAD_OK) return rc;
    if (operand != KTQI_OPD_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
        std::memcpy(planes[0].data, src, static_cast<size_t>(b));
        return RAD_OK;
    }
    const int64_t b = record_bytes_safe(rows, cols, m);
    if (b <= 0 || !src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
    tiles_to_rows_par(static_cast<const uint32_t*>(src), rows, cols, m,
                      static_cast<uint32_t*>(planes[0].data));
    return RAD_OK;
}

/* ================================================================== ktqi_actq layout */

int bw_rad_layout_ktqi_actq(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                            const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t M = 0, K = 0;
    int np = 0, pre = 0;
    if (operand < KTQI_AQ_S0 || operand >= KTQI_AQ_S0 + KTQI_AQ_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_aq_parse(p, n_p, &M, &K, &np, &pre) != RAD_OK) return RAD_E_SHAPE;
    const int rc = check_vec_weight(operand, KTQI_AQ_S0, KTQI_AQ_MAX_PLANES, K, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof(*out));
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align    = 256;
    out->tag      = "ktqi.f16.vec";
    out->dtype    = RAD_F16;
    out->bytes    = planes[0].shape[0] * planes[0].shape[1] * 2;
    return RAD_OK;
}

int bw_rad_relayout_ktqi_actq(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                              const int* sel, const RadTensor* planes, int n_planes,
                              void* dst, int64_t dst_bytes) {
    int64_t M = 0, K = 0;
    int np = 0, pre = 0;
    if (operand < KTQI_AQ_S0 || operand >= KTQI_AQ_S0 + KTQI_AQ_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_aq_parse(p, n_p, &M, &K, &np, &pre) != RAD_OK) return RAD_E_SHAPE;
    const int rc = check_vec_weight(operand, KTQI_AQ_S0, KTQI_AQ_MAX_PLANES, K, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
    std::memcpy(dst, planes[0].data, static_cast<size_t>(b));
    return RAD_OK;
}

int bw_rad_unrelayout_ktqi_actq(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                const int* sel, const void* src, int64_t src_bytes,
                                const RadTensor* planes, int n_planes) {
    int64_t M = 0, K = 0;
    int np = 0, pre = 0;
    if (operand < KTQI_AQ_S0 || operand >= KTQI_AQ_S0 + KTQI_AQ_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_aq_parse(p, n_p, &M, &K, &np, &pre) != RAD_OK) return RAD_E_SHAPE;
    const int rc = check_vec_weight(operand, KTQI_AQ_S0, KTQI_AQ_MAX_PLANES, K, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
    std::memcpy(planes[0].data, src, static_cast<size_t>(b));
    return RAD_OK;
}

/* ================================================================== ktqi_nt_prep layout */

int bw_rad_layout_ktqi_nt_prep(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t M = 0, K = 0;
    int np = 0;
    if (operand < KTQI_PREP_S0 || operand >= KTQI_PREP_S0 + KTQI_PREP_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_prep_parse(p, n_p, &M, &K, &np) != RAD_OK) return RAD_E_SHAPE;
    const int rc = check_vec_weight(operand, KTQI_PREP_S0, KTQI_PREP_MAX_PLANES, K, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof(*out));
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align    = 256;
    out->tag      = "ktqi.f16.vec";
    out->dtype    = RAD_F16;
    out->bytes    = planes[0].shape[0] * planes[0].shape[1] * 2;
    return RAD_OK;
}

int bw_rad_relayout_ktqi_nt_prep(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const RadTensor* planes, int n_planes,
                                 void* dst, int64_t dst_bytes) {
    int64_t M = 0, K = 0;
    int np = 0;
    if (operand < KTQI_PREP_S0 || operand >= KTQI_PREP_S0 + KTQI_PREP_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_prep_parse(p, n_p, &M, &K, &np) != RAD_OK) return RAD_E_SHAPE;
    const int rc = check_vec_weight(operand, KTQI_PREP_S0, KTQI_PREP_MAX_PLANES, K, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
    std::memcpy(dst, planes[0].data, static_cast<size_t>(b));
    return RAD_OK;
}

int bw_rad_unrelayout_ktqi_nt_prep(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const void* src, int64_t src_bytes,
                                   const RadTensor* planes, int n_planes) {
    int64_t M = 0, K = 0;
    int np = 0;
    if (operand < KTQI_PREP_S0 || operand >= KTQI_PREP_S0 + KTQI_PREP_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_prep_parse(p, n_p, &M, &K, &np) != RAD_OK) return RAD_E_SHAPE;
    const int rc = check_vec_weight(operand, KTQI_PREP_S0, KTQI_PREP_MAX_PLANES, K, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
    std::memcpy(planes[0].data, src, static_cast<size_t>(b));
    return RAD_OK;
}

/* ================================================================== operand shape hooks */

int bw_shape_ktqi_dense(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiGeom g;
    int64_t row0 = 0, rec = 0;
    if (ktqi_geom_parse(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (ktqi_span_parse(p, n_p, g.N, &row0, &rec) != RAD_OK) return RAD_E_SHAPE;
    if (operand < 0 || operand >= KTQI_N_OPD || !out) return RAD_E_SHAPE;
    const int64_t s_a[2]   = { g.M, g.K };
    const int64_t s_rec[2] = { rec / 16, ktqi_row_words(g.K, g.m) };
    const int64_t s_suh[1] = { g.K };
    const int64_t s_svh[1] = { rec };
    const int64_t s_y[2]   = { g.M, g.N };
    const int64_t s_aq[2]  = { g.M, (ktqi_aq_row_bytes(g.K, 1) + 15) & ~15LL };
    switch (operand) {
        case KTQI_OPD_A:      desc_fill(out, RAD_F16, 2, s_a, RAD_FILL_NORMAL); break;
        case KTQI_OPD_RECORD: desc_fill(out, RAD_U32, 2, s_rec, RAD_FILL_INDEX);
                              out->idx_max = (int64_t)1 << 32; break;
        case KTQI_OPD_SUH:    desc_fill(out, RAD_F16, 1, s_suh, RAD_FILL_NORMAL); break;
        case KTQI_OPD_SVH:    desc_fill(out, RAD_F16, 1, s_svh, RAD_FILL_NORMAL); break;
        case KTQI_OPD_SUH1:   desc_fill(out, RAD_F16, 1, s_suh, RAD_FILL_NORMAL);
                              out->flags = RAD_OPD_F_ABSENT; break;
        case KTQI_OPD_Y:      desc_fill(out, RAD_F16, 2, s_y, RAD_FILL_NORMAL); break;
        case KTQI_OPD_AQ:     desc_fill(out, RAD_U8,  2, s_aq, RAD_FILL_INDEX);
                              out->idx_max = 256; out->flags = RAD_OPD_F_ABSENT; break;
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int bw_shape_ktqi_actq(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, K = 0;
    int planes = 0, pre = 0;
    if (ktqi_aq_parse(p, n_p, &M, &K, &planes, &pre) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_AQ_N_OPD || !out) return RAD_E_SHAPE;
    if (operand == KTQI_AQ_X) {
        const bool stacked = (pre == KTQI_AQ_PRE_SILU_MUL || pre == KTQI_AQ_PRE_GELU_MUL ||
                              pre == KTQI_AQ_PRE_SWIGLU_CLAMPED);
        const int64_t s[2] = { M, stacked ? 2 * K : K };
        desc_fill(out, pre ? RAD_BF16 : RAD_F16, 2, s, RAD_FILL_NORMAL);
    } else if (operand == KTQI_AQ_X2 || operand == KTQI_AQ_H) {
        const int64_t s[2] = { M, K };
        desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        const bool need_x2 = (pre == KTQI_AQ_PRE_MUL || pre == KTQI_AQ_PRE_SIGMOID_MUL);
        if ((operand == KTQI_AQ_X2 && !need_x2) || (operand == KTQI_AQ_H && !pre))
            out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_RES || operand == KTQI_AQ_XO) {
        const int64_t s[2] = { M, K };
        desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        if (!ktqi_aq_res(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_G) {
        const int64_t s[1] = { K };
        desc_fill(out, RAD_F32, 1, s, RAD_FILL_NORMAL);
        if (pre != KTQI_AQ_PRE_RMSNORM) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_WPOST) {
        const int64_t s[1] = { K };
        desc_fill(out, RAD_BF16, 1, s, RAD_FILL_NORMAL);
        if (!ktqi_aq_post(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_SCALAR) {
        const int64_t s[1] = { 1 };
        desc_fill(out, RAD_BF16, 1, s, RAD_FILL_NORMAL);
        if (!ktqi_aq_scale(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_OUT) {
        const int form = ktqi_aq_form_parse(rad_param_gets(p, n_p, "form", 0));
        const int64_t rb = (form == KTQI_AQ_FORM_XB)
                               ? ktqi_aq_xb_row_bytes(K, planes)
                               : ((ktqi_aq_row_bytes(K, planes) + 15) & ~15LL);
        const int64_t s[2] = { M, rb };
        desc_fill(out, RAD_U8, 2, s, RAD_FILL_NORMAL);
    } else {
        const int64_t s[1] = { K };
        desc_fill(out, RAD_F16, 1, s, RAD_FILL_NORMAL);
        if (operand - KTQI_AQ_S0 >= planes) out->flags = RAD_OPD_F_ABSENT;
    }
    return RAD_OK;
}

int bw_shape_ktqi_nt_prep(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, K = 0;
    int planes = 0;
    if (ktqi_prep_parse(p, n_p, &M, &K, &planes) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_PREP_N_OPD || !out) return RAD_E_SHAPE;
    if (operand == KTQI_PREP_X) {
        const int64_t s[2] = { M, K };
        desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
    } else if (operand == KTQI_PREP_OUT) {
        const int64_t s[2] = { M, ktqi_prep_row_elems(K, planes) };
        desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
    } else {
        const int64_t s[1] = { K };
        desc_fill(out, RAD_F16, 1, s, RAD_FILL_NORMAL);
        if (operand - KTQI_PREP_S0 >= planes) out->flags = RAD_OPD_F_ABSENT;
    }
    return RAD_OK;
}

int bw_shape_ktqi_rerank(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiGeom g;
    if (ktqi_geom_parse(p, n_p, &g) != RAD_OK || !rad_param_find(p, n_p, "R") || !out)
        return RAD_E_UNSUPPORTED;
    const int64_t M    = rad_param_getdim(p, n_p, "M", 0);
    const int64_t R    = rad_param_geti(p, n_p, "R", 0);
    const int64_t voff = rad_param_geti(p, n_p, "vocab_off", 0);
    if (M < 1 || R < 1 || R > KTQI_RERANK_MAX_R || voff < 0 ||
        voff > std::numeric_limits<int32_t>::max() || g.act.kind != KTQ_ACT_F16)
        return RAD_E_UNSUPPORTED;
    const int64_t s_x[2]   = { M, g.K };
    const int64_t s_rec[2] = { g.N / 16, ktqi_row_words(g.K, g.m) };
    const int64_t s_suh[1] = { g.K };
    const int64_t s_svh[1] = { g.N };
    const int64_t s_mr[2]  = { M, R };
    const int64_t s_pr[3]  = { M, R, 2 };
    switch (operand) {
        case KTQI_RR_X:      desc_fill(out, RAD_BF16, 2, s_x, RAD_FILL_NORMAL); break;
        case KTQI_RR_RECORD: desc_fill(out, RAD_U32,  2, s_rec, RAD_FILL_INDEX);
                             out->idx_max = (int64_t)1 << 32; break;
        case KTQI_RR_SUH:    desc_fill(out, RAD_F16,  1, s_suh, RAD_FILL_NORMAL); break;
        case KTQI_RR_SVH:    desc_fill(out, RAD_F16,  1, s_svh, RAD_FILL_NORMAL); break;
        case KTQI_RR_IDX_IN: desc_fill(out, RAD_I32,  2, s_mr, RAD_FILL_INDEX);
                             out->idx_max = voff + g.N; out->flags = RAD_OPD_F_IDX_UNIQUE; break;
        case KTQI_RR_IDX:    desc_fill(out, RAD_I32,  2, s_mr, RAD_FILL_INDEX);
                             out->idx_max = voff + g.N; break;
        case KTQI_RR_VAL:    desc_fill(out, RAD_F32,  2, s_mr, RAD_FILL_NORMAL); break;
        case KTQI_RR_PAIRS:  desc_fill(out, RAD_F32,  3, s_pr, RAD_FILL_NORMAL); break;
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

/* ================================================================== scratch & Split-K planning */

int64_t bw_ktqi_act_scratch_bytes(int64_t M, int64_t K, int mats, int act_kind) {
    if (M <= 0 || K <= 0 || K % 128 != 0 || (mats != 1 && mats != 2)) return -1;
    int64_t f16_bytes = 0;
    if (!mul_ok(M, mats * K, &f16_bytes) || !mul_ok(f16_bytes, 2, &f16_bytes)) return -1;
    f16_bytes = bw_ktqi_align256(f16_bytes);
    if (f16_bytes < 0) return -1;
    if (act_kind == KTQ_ACT_F16) return f16_bytes;

    /* For A8 modes: support either internal int8+f32 planes (for M >= 1) OR form xb (M <= 8) OR
     * f16 fallback (for R16 or non-int8_verify verify band). Reserve the max needed. */
    const int64_t row_i8 = bw_ktqi_align256(ktqi_aq_row_bytes(K, mats));
    int64_t i8_bytes = 0;
    if (row_i8 < 0 || !mul_ok(M, row_i8, &i8_bytes)) return -1;

    const int64_t m_xb   = M < KTQI_AQ_XB_MAX_ROWS ? M : KTQI_AQ_XB_MAX_ROWS;
    const int64_t row_xb = ktqi_aq_xb_row_bytes(K, mats);
    int64_t xb_bytes = 0;
    if (!mul_ok(m_xb, row_xb, &xb_bytes)) return -1;

    int64_t need = f16_bytes;
    if (i8_bytes > need) need = i8_bytes;
    if (xb_bytes > need) need = xb_bytes;
    return bw_ktqi_align256(need);
}

int bw_ktqi_choose_splitk(int64_t M, int64_t N, int64_t nkb, int64_t base_blocks,
                          int min_kb_per_split, int num_sms, int64_t avail_scratch) {
    if (avail_scratch <= 0 || M <= 0 || N <= 0 || base_blocks <= 0 || min_kb_per_split <= 0 ||
        nkb < static_cast<int64_t>(2 * min_kb_per_split))
        return 1;
    const int64_t target_blocks = static_cast<int64_t>(num_sms > 0 ? num_sms : 188) * 4;
    if (base_blocks >= target_blocks) return 1;
    if (N > avail_scratch / static_cast<int64_t>(sizeof(float))) return 1;
    const int64_t row_bytes = N * static_cast<int64_t>(sizeof(float));
    if (M > avail_scratch / row_bytes) return 1;
    const int64_t elem_bytes = M * row_bytes;
    const int64_t max_sk_mem = avail_scratch / elem_bytes;
    if (max_sk_mem < 2) return 1;
    const int64_t max_sk_k = nkb / min_kb_per_split;
    const int64_t want_sk  = (target_blocks + base_blocks - 1) / base_blocks;
    int64_t sk = want_sk;
    if (sk > BW_KTQI_MAX_SPLITK) sk = BW_KTQI_MAX_SPLITK;
    if (sk > max_sk_k)           sk = max_sk_k;
    if (sk > max_sk_mem)         sk = max_sk_mem;
    return (sk >= 2) ? static_cast<int>(sk) : 1;
}

int64_t bw_rad_ktqi_dense_scratch(const RadArgs* a) {
    if (!a) return -1;
    KtqiGeom g;
    if (ktqi_geom_parse(a->p, a->n_p, &g) != RAD_OK) return -1;
    int64_t row0 = 0, rec = 0;
    if (ktqi_span_parse(a->p, a->n_p, g.N, &row0, &rec) != RAD_OK) return -1;
    if (g.act.kind == KTQ_ACT_A8G && (g.act.group < 128 || g.act.group % 128 != 0 || g.K % g.act.group != 0))
        return -1;

    /* Scratch hook sees geometry only (not whether suh1 is present): size for mats=2 whenever N % 256 == 0. */
    const int mats = (g.N % 256 == 0) ? 2 : 1;
    const int64_t act_bytes = bw_ktqi_act_scratch_bytes(g.M, g.K, mats, g.act.kind);
    if (act_bytes < 0) return -1;

    /* Add deterministic Split-K partial-sum headroom (capped at 32 MiB) across decode/verify/intermediate M. */
    const int64_t nkb = g.K / 128;
    const int64_t cb  = g.N / 128;
    int64_t max_part = 0;
    const int64_t m_caps[] = { 8, 16, 32, 48, 64, 80, 96, 128, g.M };
    for (size_t i = 0; i < sizeof(m_caps) / sizeof(m_caps[0]); ++i) {
        const int64_t tm = g.M < m_caps[i] ? g.M : m_caps[i];
        if (tm <= 0) continue;
        const int64_t base_b = (tm <= 8) ? cb : cb * ((tm + 15) / 16);
        const int min_kb     = (tm <= 8) ? 2 : 4;
        const int sk = bw_ktqi_choose_splitk(tm, g.N, nkb, base_b, min_kb, 188, BW_KTQI_MAX_SPLITK_BYTES);
        if (sk > 1) {
            int64_t pb = 0;
            if (mul_ok(static_cast<int64_t>(sk) * tm, g.N, &pb) && mul_ok(pb, 4, &pb)) {
                pb = bw_ktqi_align256(pb);
                if (pb > max_part) max_part = pb;
            }
        }
    }
    if (act_bytes > INT64_MAX - max_part) return -1;
    return act_bytes + max_part;
}

int64_t bw_rad_ktqi_rerank_scratch(const RadArgs* a) {
    if (!a) return -1;
    KtqiGeom g;
    if (ktqi_geom_parse(a->p, a->n_p, &g) != RAD_OK) return -1;
    if (!rad_param_find(a->p, a->n_p, "R")) return -1;
    const int64_t M = rad_param_getdim(a->p, a->n_p, "M", 0);
    const int64_t R = rad_param_geti(a->p, a->n_p, "R", 0);
    if (M < 1 || R < 1 || R > KTQI_RERANK_MAX_R) return -1;
    /* Scratch holds rotated xr [M, K] f16 + candidate scores [M, R] f32. */
    int64_t xr_bytes = 0, sc_bytes = 0;
    if (!mul_ok(M, g.K, &xr_bytes) || !mul_ok(xr_bytes, 2, &xr_bytes)) return -1;
    xr_bytes = bw_ktqi_align256(xr_bytes);
    if (xr_bytes < 0) return -1;
    if (!mul_ok(M, R, &sc_bytes) || !mul_ok(sc_bytes, 4, &sc_bytes)) return -1;
    sc_bytes = bw_ktqi_align256(sc_bytes);
    if (sc_bytes < 0 || xr_bytes > INT64_MAX - sc_bytes) return -1;
    return xr_bytes + sc_bytes;
}

}  /* extern "C" */
