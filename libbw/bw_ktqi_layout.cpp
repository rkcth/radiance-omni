// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* bw_ktqi_layout.cpp -- Host weight layout / relayout / unrelayout, operand shape, and
 * deterministic scratch sizing hooks for EXL3 / KTQ Phase 1 Dense + Phase 2 MoE & Quantized
 * Embeddings in libbw (sm_120).
 *
 * Pure host C++ (no CUDA headers) so both libbw.so and bw_schema_probe.so compile cleanly.
 */
#include "bw_ktqi.h"
#include "bw_ktqi_moe.h"
#include "ktq_hpack.h"
#include "embed_ktqi.h"
#include "embed_tq.h"
#include "embed_packed.h"
#include "rad_encoding.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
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
    if (!rad_tensor_is_contiguous(&planes[0])) return RAD_E_STRIDE;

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

/* ================================================================== Phase 2: KTQ MoE layout/shape/scratch */

static int check_moe_weight(int op, int operand, const RadParam* p, int n_p,
                            const RadEncoding* enc, const int* sel,
                            const RadTensor* planes, int n_planes,
                            int* out_plane, int64_t* out_rows, int64_t* out_cols, int* out_m) {
    KtqiMoeGeom g;
    int em = 0, ecb = 0, stacked = 0, o16 = 0;
    int64_t er = 0, ec = 0;
    int cls = 0;
    const int pl = ktqi_moe_plane_of(op, operand, &cls);
    if (pl < 0) return RAD_E_UNSUPPORTED;
    if (ktqi_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    if (o16 || ecb != g.cb) return RAD_E_DTYPE;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= static_cast<int>(enc->n_planes))
        return RAD_E_SHAPE;
    if (std::strcmp(enc->plane[sel[0]].role, ktqi_moe_role(pl)) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2) return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(&planes[0])) return RAD_E_STRIDE;

    const int gate_up = (op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4) ? 1 : 0;
    const int64_t Nc = g.N_q[cls], Kc = g.K_q[cls], yc = gate_up ? Nc / 2 : Nc;
    if (pl == KTQI_MP_DN_SUH) {
        int64_t got_n = 0;
        if (yc > ec || ec % 128 != 0 || planes[0].dtype != RAD_F16 ||
            !mul_ok(planes[0].shape[0], planes[0].shape[1], &got_n) || got_n != yc)
            return RAD_E_SHAPE;
    } else {
        if (em != g.m) return RAD_E_DTYPE;
        if (Nc > er || Kc > ec || er % 128 != 0 || ec % 128 != 0 || stacked != gate_up)
            return RAD_E_SHAPE;
        if (pl == KTQI_MP_RECORD) {
            if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
            if (planes[0].shape[0] != Nc / 16 || planes[0].shape[1] != ktqi_row_words(Kc, em))
                return RAD_E_SHAPE;
            if (record_bytes_safe(Nc, Kc, em) <= 0) return RAD_E_SHAPE;
        } else {
            if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
            const int64_t want_n = (pl == KTQI_MP_SVH) ? Nc : Kc;
            int64_t got_n = 0;
            if (!mul_ok(planes[0].shape[0], planes[0].shape[1], &got_n) || got_n != want_n)
                return RAD_E_SHAPE;
        }
    }
    if (out_plane) *out_plane = pl;
    if (out_rows)  *out_rows  = Nc;
    if (out_cols)  *out_cols  = Kc;
    if (out_m)     *out_m     = em;
    return RAD_OK;
}

static int moe_op_layout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                         const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t rows = 0, cols = 0;
    int m = 0, pl = 0;
    const int rc = check_moe_weight(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof(*out));
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align    = 256;
    if (pl != KTQI_MP_RECORD) {
        int64_t numel = 0, bytes = 0;
        if (!mul_ok(planes[0].shape[0], planes[0].shape[1], &numel) || !mul_ok(numel, 2, &bytes))
            return RAD_E_SHAPE;
        out->tag   = "ktqi.f16.vec";
        out->dtype = RAD_F16;
        out->bytes = bytes;
        return RAD_OK;
    }
    out->tag   = "ktqi.tiles.kmajor";
    out->dtype = KTQI_DT_TILES;
    out->bytes = record_bytes_safe(rows, cols, m);
    return out->bytes > 0 ? RAD_OK : RAD_E_SHAPE;
}

static int moe_op_relayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const RadTensor* planes, int n_planes,
                           void* dst, int64_t dst_bytes) {
    int64_t rows = 0, cols = 0;
    int m = 0, pl = 0;
    const int rc = check_moe_weight(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (pl != KTQI_MP_RECORD) {
        int64_t numel = 0, b = 0;
        if (!mul_ok(planes[0].shape[0], planes[0].shape[1], &numel) || !mul_ok(numel, 2, &b))
            return RAD_E_SHAPE;
        if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
        std::memcpy(dst, planes[0].data, static_cast<size_t>(b));
        return RAD_OK;
    }
    const int64_t b = record_bytes_safe(rows, cols, m);
    if (b <= 0 || !dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
    if (!rad_ptr_aligned(planes[0].data, 4) || !rad_ptr_aligned(dst, 4)) return RAD_E_ALIGN;
    rows_to_tiles_par(static_cast<const uint32_t*>(planes[0].data), rows, cols, m,
                      static_cast<uint32_t*>(dst));
    return RAD_OK;
}

static int moe_op_unrelayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                             const int* sel, const void* src, int64_t src_bytes,
                             const RadTensor* planes, int n_planes) {
    int64_t rows = 0, cols = 0;
    int m = 0, pl = 0;
    const int rc = check_moe_weight(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (pl != KTQI_MP_RECORD) {
        int64_t numel = 0, b = 0;
        if (!mul_ok(planes[0].shape[0], planes[0].shape[1], &numel) || !mul_ok(numel, 2, &b))
            return RAD_E_SHAPE;
        if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
        std::memcpy(planes[0].data, src, static_cast<size_t>(b));
        return RAD_OK;
    }
    const int64_t b = record_bytes_safe(rows, cols, m);
    if (b <= 0 || !src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
    if (!rad_ptr_aligned(src, 4) || !rad_ptr_aligned(planes[0].data, 4)) return RAD_E_ALIGN;
    tiles_to_rows_par(static_cast<const uint32_t*>(src), rows, cols, m,
                      static_cast<uint32_t*>(planes[0].data));
    return RAD_OK;
}

static int moe_op_shape(int op, const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    if (ktqi_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= at->n_opd || !out) return RAD_E_SHAPE;
    int64_t T = 0;
    if (!mul_ok(g.M, g.top_k, &T)) return RAD_E_SHAPE;
    const int gate_up = (op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4) ? 1 : 0;
    const int tok_in  = (gate_up || op == KTQI_MOE_UP) ? 1 : 0;
    int cls = 0;
    const int pl = ktqi_moe_plane_of(op, operand, &cls);
    if (operand == at->x) {
        const int64_t s[2] = { tok_in ? g.M : T, g.K };
        desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
    } else if (operand == at->y) {
        const int64_t s[2] = { op == KTQI_MOE_DOWN_GATHER ? g.M : T, g.y_cols };
        desc_fill(out, tok_in ? RAD_F16 : RAD_BF16, 2, s, RAD_FILL_NORMAL);
    } else if (operand == at->sorted) {
        const int64_t s[1] = { T };
        desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX);
        out->idx_max = T;
        out->flags = RAD_OPD_F_IDX_UNIQUE;
    } else if (operand == at->offset) {
        const int64_t s[1] = { g.n_expert + 1 };
        desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX);
        out->idx_max = T + 1;
        out->flags = RAD_OPD_F_IDX_PREFIX;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_EW) {
        const int64_t s[2] = { g.M, g.top_k };
        desc_fill(out, RAD_F32, 2, s, RAD_FILL_NORMAL);
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_SH) {
        const int64_t s[2] = { g.M, g.y_cols };
        desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        out->flags = RAD_OPD_F_ABSENT;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_SG) {
        const int64_t s[2] = { g.M, 1 };
        desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        out->flags = RAD_OPD_F_ABSENT;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_INJ) {
        const int64_t s[2] = { g.M, g.hc > 0 ? g.hc : 1 };
        desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        if (g.hc <= 0) out->flags = RAD_OPD_F_ABSENT;
    } else if (op == KTQI_MOE_DOWN_GATHER && operand == KTQI_DNG_HC_H) {
        int64_t hc_cols = 0;
        if (!mul_ok(static_cast<int64_t>(g.hc > 0 ? g.hc : 1), g.y_cols, &hc_cols)) return RAD_E_SHAPE;
        const int64_t s[2] = { g.M, hc_cols };
        desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        if (g.hc <= 0) out->flags = RAD_OPD_F_ABSENT;
    } else if (pl >= 0) {
        if (cls >= g.n_class) {
            std::memset(out, 0, sizeof(*out));
            out->idx_const = -1;
            out->flags = RAD_OPD_F_ABSENT;
            return RAD_OK;
        }
        const int64_t ent = ktqi_moe_class_entries(g.n_expert, g.n_class, cls);
        if (ent <= 0) {
            std::memset(out, 0, sizeof(*out));
            out->idx_const = -1;
            out->flags = RAD_OPD_F_ABSENT;
            return RAD_OK;
        }
        const int64_t Nc = g.N_q[cls], Kc = g.K_q[cls], yc = gate_up ? Nc / 2 : Nc;
        if (pl == KTQI_MP_RECORD) {
            const int64_t s[3] = { ent, Nc / 16, ktqi_row_words(Kc, g.m) };
            desc_fill(out, RAD_U32, 3, s, RAD_FILL_INDEX);
            out->idx_max = (int64_t)1 << 32;
        } else {
            const int64_t s[2] = { ent, pl == KTQI_MP_SVH ? Nc : pl == KTQI_MP_DN_SUH ? yc : Kc };
            desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
            if (pl == KTQI_MP_DN_SUH && !g.h_rot) out->flags = RAD_OPD_F_ABSENT;
        }
    } else {
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}

static int64_t moe_op_scratch(const RadArgs* a, int op) {
    if (!a) return -1;
    KtqiMoeGeom g;
    if (ktqi_moe_geom_parse(op, a->p, a->n_p, &g) != RAD_OK) return -1;
    int64_t T = 0;
    if (!mul_ok(g.M, g.top_k, &T) || T <= 0) return -1;
    const int64_t ub = bw_ktqi_moe_unit_bytes(T, g.n_expert, BW_KTQI_MOE_RW);
    if (ub < 0) return -1;

    const int gate_up = (op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4) ? 1 : 0;
    const int is_dn   = (op == KTQI_MOE_DOWN || op == KTQI_MOE_DOWN4 || op == KTQI_MOE_DOWN_GATHER) ? 1 : 0;
    const int64_t mats = gate_up ? 2 : 1;

    /* Reserve max(f16_bytes, i8_bytes) so opt-in BW_KTQI_MOE_MODE=i8 never under-sizes scratch. */
    int64_t f16_b = 0;
    if (!(is_dn && g.h_rot)) {
        int64_t mk = 0;
        if (!mul_ok(mats, g.K, &mk) || !mul_ok(T, mk, &f16_b) || !mul_ok(f16_b, 2, &f16_b)) return -1;
        f16_b = bw_ktqi_align256(f16_b);
        if (f16_b < 0) return -1;
    }
    const int64_t a8_row = bw_ktqi_moe_a8_row_bytes(g.K);
    int64_t i8_b = 0, ma8 = 0;
    if (a8_row < 0 || !mul_ok(mats, a8_row, &ma8) || !mul_ok(T, ma8, &i8_b)) return -1;
    i8_b = bw_ktqi_align256(i8_b);
    if (i8_b < 0) return -1;
    const int64_t reg_b = f16_b > i8_b ? f16_b : i8_b;
    if (ub > INT64_MAX - reg_b) return -1;
    int64_t total = ub + reg_b;

    if (op == KTQI_MOE_DOWN_GATHER) {
        int64_t acc_b = 0;
        if (!mul_ok(g.M, g.y_cols, &acc_b) || !mul_ok(acc_b, 4, &acc_b)) return -1;
        acc_b = bw_ktqi_align256(acc_b);
        const int64_t ovf_b = bw_ktqi_align256(bw_ktqi_moe_ovf_bytes());
        if (acc_b < 0 || ovf_b < 0 || total > INT64_MAX - acc_b || total + acc_b > INT64_MAX - ovf_b)
            return -1;
        total += acc_b + ovf_b;
    }
    return total;
}

#define BW_KTQI_MOE_HOST_HOOKS(tag, OP)                                                                     \
    int bw_rad_layout_ktqi_moe_##tag(const RadParam* p, int n_p, int operand, const RadEncoding* enc,       \
                                     const int* sel, const RadTensor* planes, int n_planes, RadLayout* o) { \
        return moe_op_layout(OP, p, n_p, operand, enc, sel, planes, n_planes, o);                           \
    }                                                                                                       \
    int bw_rad_relayout_ktqi_moe_##tag(const RadParam* p, int n_p, int operand, const RadEncoding* enc,     \
                                       const int* sel, const RadTensor* planes, int n_planes,               \
                                       void* dst, int64_t dst_bytes) {                                      \
        return moe_op_relayout(OP, p, n_p, operand, enc, sel, planes, n_planes, dst, dst_bytes);            \
    }                                                                                                       \
    int bw_rad_unrelayout_ktqi_moe_##tag(const RadParam* p, int n_p, int operand, const RadEncoding* enc,   \
                                         const int* sel, const void* src, int64_t src_bytes,                \
                                         const RadTensor* planes, int n_planes) {                           \
        return moe_op_unrelayout(OP, p, n_p, operand, enc, sel, src, src_bytes, planes, n_planes);          \
    }                                                                                                       \
    int bw_shape_ktqi_moe_##tag(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {                 \
        return moe_op_shape(OP, p, n_p, operand, out);                                                      \
    }                                                                                                       \
    int64_t bw_rad_ktqi_moe_##tag##_scratch(const RadArgs* a) {                                             \
        return moe_op_scratch(a, OP);                                                                       \
    }

BW_KTQI_MOE_HOST_HOOKS(gu,  KTQI_MOE_GATE_UP)
BW_KTQI_MOE_HOST_HOOKS(dn,  KTQI_MOE_DOWN)
BW_KTQI_MOE_HOST_HOOKS(up,  KTQI_MOE_UP)
BW_KTQI_MOE_HOST_HOOKS(gu4, KTQI_MOE_GATE_UP4)
BW_KTQI_MOE_HOST_HOOKS(dn4, KTQI_MOE_DOWN4)
BW_KTQI_MOE_HOST_HOOKS(dng, KTQI_MOE_DOWN_GATHER)
#undef BW_KTQI_MOE_HOST_HOOKS

/* ================================================================== Phase 2: embed_tq / embed_ktqi / embed_lookup_packed */

static const RadParamSpec kBwEmbedTqParams[] = {
    { "M",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",  RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab", RAD_P_INT, RAD_REQUIRED, 0 },
    { "bits",    RAD_P_INT, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kBwEmbedTqOpds[] = {
    { "tokens", RAD_OPD_IN,     0 },
    { "codes",  RAD_OPD_WEIGHT, 0 },
    { "scale",  RAD_OPD_WEIGHT, 0 },
    { "table",  RAD_OPD_WEIGHT, 0 },
    { "x",      RAD_OPD_OUT,    0 },
};
static const RadOpSchema kBwEmbedTqSchema = {
    EMBED_TQ_OP, kBwEmbedTqParams, 4, kBwEmbedTqOpds, EMBED_TQ_N_OPD,
    "x[m] = bf16(H128 (table[codes[id]] * scale[id])) per 128 columns of row id = tokens[m]: the token "
    "embedding gathered from a codebook-quantised, fwht128-rotated table (rtn table= group=128 scale=bf16 "
    "transform=fwht128), decoded in the core's own order; an id outside [0, n_vocab) writes a zero row.",
};

static const RadParamSpec kBwEmbedKtqiParams[] = {
    { "M",        RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",   RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab",  RAD_P_INT, RAD_REQUIRED, 0 },
    { "m",        RAD_P_INT, RAD_REQUIRED, 0 },
    { "codebook", RAD_P_STR, RAD_REQUIRED, 0 },
    { "r16",      RAD_P_INT, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kBwEmbedKtqiOpds[] = {
    { "tokens", RAD_OPD_IN,     0 },
    { "record", RAD_OPD_WEIGHT, 0 },
    { "suh",    RAD_OPD_WEIGHT, 0 },
    { "svh",    RAD_OPD_WEIGHT, 0 },
    { "x",      RAD_OPD_OUT,    0 },
};
static const RadOpSchema kBwEmbedKtqiSchema = {
    EMBED_KTQI_OP, kBwEmbedKtqiParams, 6, kBwEmbedKtqiOpds, EMBED_KTQI_N_OPD,
    "x[m] = row tokens[m] of an ktqi (trellis) token table, decoded from the stored record, suh and svh: the 128 "
    "trellis rows of the token's output-Hadamard block folded with its signs, rotated over 128 columns, x 2^-7 x suh x "
    "svh, one bf16 rounding (embed_ktqi.h); an id outside [0, n_vocab) writes a zero row.",
};

static const RadParamSpec kBwEmbedPackedParams[] = {
    { "M",            RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab",      RAD_P_INT, RAD_REQUIRED, 0 },
    { "group",        RAD_P_INT, RAD_OPTIONAL, 0 },
    { "mult",         RAD_P_F64, RAD_OPTIONAL, 0 },
    { "dtype",        RAD_P_STR, RAD_OPTIONAL, 0 },
    { "vocab_offset", RAD_P_INT, RAD_OPTIONAL, 0 },
};
static const RadOperandSpec kBwEmbedPackedOpds[] = {
    { "tokens",  RAD_OPD_IN,     0 },
    { "header",  RAD_OPD_WEIGHT, 0 },
    { "offsets", RAD_OPD_WEIGHT, 0 },
    { "stream",  RAD_OPD_WEIGHT, 0 },
    { "scale",   RAD_OPD_WEIGHT, 1 },
    { "x",       RAD_OPD_OUT,    0 },
};
static const RadOpSchema kBwEmbedPackedSchema = {
    EMBED_PACKED_OP, kBwEmbedPackedParams, 7, kBwEmbedPackedOpds, EMBED_PACKED_N_OPD,
    "Host gather from a per-row lossless Huffman packed table (scheme ktq_hpack: header, uint64 "
    "offsets, packed bitstream, optional scale). Supports symmetric int8, FP8 E4M3, and bit-exact "
    "BF16 payloads; negative token id writes a zero row, id >= n_vocab fails with RAD_E_INVAL.",
};

const RadOpSchema* bw_embed_tq_schema(void)     { return &kBwEmbedTqSchema; }
const RadOpSchema* bw_embed_ktqi_schema(void)   { return &kBwEmbedKtqiSchema; }
const RadOpSchema* bw_embed_packed_schema(void) { return &kBwEmbedPackedSchema; }

int bw_shape_embed_ktqi(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out) return RAD_E_UNSUPPORTED;
    const int64_t ne = rad_param_geti(p, n_p, "n_embd", 0);
    const int64_t nv = rad_param_geti(p, n_p, "n_vocab", 0);
    const int m      = static_cast<int>(rad_param_geti(p, n_p, "m", 0));
    const int cb     = ktqi_codebook_from_name(rad_param_gets(p, n_p, "codebook", ""));
    const int r16    = static_cast<int>(rad_param_geti(p, n_p, "r16", 0));
    const int64_t M  = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0 || ne <= 0 || ne % 128 || nv <= 0 || nv % 128 ||
        !ktqi_rate_ok(m) || cb < 0 || (r16 != 0 && r16 != 1))
        return RAD_E_UNSUPPORTED;
    switch (operand) {
        case EMBED_KTQI_TOKENS: {
            const int64_t s[1] = { M };
            desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX);
            out->idx_max = nv;
            break;
        }
        case EMBED_KTQI_RECORD: {
            const int64_t s[2] = { nv / 16, ktqi_row_words(ne, m) };
            desc_fill(out, RAD_U32, 2, s, RAD_FILL_INDEX);
            break;
        }
        case EMBED_KTQI_SUH: {
            const int64_t s[2] = { 1, ne };
            desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
            break;
        }
        case EMBED_KTQI_SVH: {
            const int64_t s[2] = { nv, 1 };
            desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
            break;
        }
        case EMBED_KTQI_X: {
            const int64_t s[2] = { M, ne };
            desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
            break;
        }
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int bw_rad_layout_embed_ktqi(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                             const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    (void)planes; (void)n_planes; (void)out;
    const int64_t ne = rad_param_geti(p, n_p, "n_embd", 0);
    const int64_t nv = rad_param_geti(p, n_p, "n_vocab", 0);
    const int m      = static_cast<int>(rad_param_geti(p, n_p, "m", 0));
    const int cb     = ktqi_codebook_from_name(rad_param_gets(p, n_p, "codebook", ""));
    const int r16    = static_cast<int>(rad_param_geti(p, n_p, "r16", 0));
    if (ne <= 0 || ne % 128 || nv <= 0 || nv % 128 || !ktqi_rate_ok(m) || cb < 0 || (r16 != 0 && r16 != 1))
        return RAD_E_SHAPE;
    int em = 0, ecb = 0, stacked = 0, er16 = 0;
    int64_t rows = 0, cols = 0;
    if (!enc || !sel || ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &rows, &cols, &er16) != RAD_OK)
        return RAD_E_DTYPE;
    if (em != m || ecb != cb || er16 != r16 || stacked) return RAD_E_DTYPE;
    if (rows != nv || cols != ne) return RAD_E_SHAPE;
    const int want = operand == EMBED_KTQI_RECORD ? KTQI_PLANE_RECORD
                   : operand == EMBED_KTQI_SUH    ? KTQI_PLANE_SUH
                   : operand == EMBED_KTQI_SVH    ? KTQI_PLANE_SVH
                   : -1;
    if (want < 0 || sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;   /* read directly as stored */
}

int bw_shape_embed_tq(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    static const uint32_t kCodeDt[9] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    if (!out) return RAD_E_UNSUPPORTED;
    const int64_t ne = rad_param_geti(p, n_p, "n_embd", 0);
    const int64_t nv = rad_param_geti(p, n_p, "n_vocab", 0);
    const int bits   = static_cast<int>(rad_param_geti(p, n_p, "bits", 0));
    const int64_t M  = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0 || ne <= 0 || ne % 128 || nv <= 0 || bits < 1 || bits > 8)
        return RAD_E_UNSUPPORTED;
    switch (operand) {
        case EMBED_TQ_TOKENS: {
            const int64_t s[1] = { M };
            desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX);
            out->idx_max = nv;
            break;
        }
        case EMBED_TQ_CODES: {
            const int64_t s[2] = { nv, ne };
            desc_fill(out, kCodeDt[bits], 2, s, RAD_FILL_INDEX);
            out->idx_max = (int64_t)1 << bits;
            break;
        }
        case EMBED_TQ_SCALE: {
            const int64_t s[2] = { nv, ne / 128 };
            desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
            break;
        }
        case EMBED_TQ_TABLE: {
            const int64_t s[2] = { 1, (int64_t)1 << bits };
            desc_fill(out, RAD_F32, 2, s, RAD_FILL_NORMAL);
            break;
        }
        case EMBED_TQ_X: {
            const int64_t s[2] = { M, ne };
            desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
            break;
        }
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int bw_rad_layout_embed_tq(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    (void)planes; (void)n_planes; (void)out;
    static const uint32_t kCodeDt[9] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    const int64_t ne = rad_param_geti(p, n_p, "n_embd", 0);
    const int64_t nv = rad_param_geti(p, n_p, "n_vocab", 0);
    const int bits   = static_cast<int>(rad_param_geti(p, n_p, "bits", 0));
    if (ne <= 0 || ne % 128 || nv <= 0 || bits < 1 || bits > 8) return RAD_E_SHAPE;
    if (!enc || !sel || !rad_enc_is(enc, "affine") || enc->n_planes != 3 || rad_enc_fwht(enc) != 128)
        return RAD_E_DTYPE;
    const int ic = rad_enc_find(enc, "codes"), is = rad_enc_find(enc, "scale"), it = rad_enc_find(enc, "table");
    if (ic < 0 || is < 0 || it < 0) return RAD_E_DTYPE;
    const RadEncPlane &c = enc->plane[ic], &s = enc->plane[is], &t = enc->plane[it];
    if (c.dtype != kCodeDt[bits] || c.block[0] != 1 || c.block[1] != 1) return RAD_E_DTYPE;
    if (s.dtype != RAD_BF16 || s.block[0] != 1 || s.block[1] != 128) return RAD_E_DTYPE;
    if (t.dtype != RAD_F32 || t.kind != RAD_PLANE_TABLE ||
        t.extent[0] != 1 || t.extent[1] != ((int64_t)1 << bits))
        return RAD_E_DTYPE;
    const int want = operand == EMBED_TQ_CODES ? ic : operand == EMBED_TQ_SCALE ? is
                   : operand == EMBED_TQ_TABLE ? it : -1;
    if (want < 0 || sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;   /* read directly as stored */
}

struct BwPackedGeom {
    int64_t  ne, nv, group, voff;
    float    mult;
    uint32_t out_dt;
};

static int parse_packed_geom(const RadParam* p, int n_p, BwPackedGeom* g) {
    g->ne    = rad_param_geti(p, n_p, "n_embd", 0);
    g->nv    = rad_param_geti(p, n_p, "n_vocab", 0);
    g->group = rad_param_geti(p, n_p, "group", 0);
    g->voff  = rad_param_geti(p, n_p, "vocab_offset", 0);
    g->mult  = static_cast<float>(rad_param_getf(p, n_p, "mult", 1.0));
    const char* dt = rad_param_gets(p, n_p, "dtype", "bf16");
    if (!dt || std::strcmp(dt, "bf16") == 0) g->out_dt = RAD_BF16;
    else if (std::strcmp(dt, "f32") == 0)    g->out_dt = RAD_F32;
    else return RAD_E_DTYPE;
    if (g->ne <= 0 || g->nv <= 0 || g->voff < 0) return RAD_E_SHAPE;
    if (g->group > 0 && (g->ne % g->group) != 0) return RAD_E_SHAPE;
    return RAD_OK;
}

int bw_shape_embed_packed(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    BwPackedGeom g;
    if (!out || parse_packed_geom(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    switch (operand) {
        case EMBED_PACKED_TOKENS: {
            const int64_t s[1] = { M };
            desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX);
            out->idx_max = (g.voff <= INT64_MAX - g.nv) ? (g.voff + g.nv) : INT64_MAX;
            break;
        }
        case EMBED_PACKED_HEADER: {
            const int64_t s[2] = { 1, KTQ_HPACK_HEADER_BYTES };
            desc_fill(out, RAD_U8, 2, s, RAD_FILL_INDEX);
            break;
        }
        case EMBED_PACKED_OFFSETS: {
            const int64_t s[2] = { g.nv, 1 };
            desc_fill(out, RAD_I64, 2, s, RAD_FILL_INDEX);
            break;
        }
        case EMBED_PACKED_STREAM: {
            int64_t st_len = 0;
            if (!mul_ok(g.nv, g.ne, &st_len) || !mul_ok(st_len, 2, &st_len)) return RAD_E_SHAPE;
            const int64_t s[2] = { 1, st_len };
            desc_fill(out, RAD_U8, 2, s, RAD_FILL_INDEX);
            break;
        }
        case EMBED_PACKED_SCALE: {
            const int64_t ng = (g.group > 0) ? (g.ne / g.group) : 1;
            const int64_t s[2] = { g.nv, ng };
            desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
            break;
        }
        case EMBED_PACKED_X: {
            const int64_t s[2] = { M, g.ne };
            desc_fill(out, g.out_dt, 2, s, RAD_FILL_NORMAL);
            break;
        }
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int bw_rad_layout_embed_packed(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    (void)planes; (void)n_planes; (void)out;
    BwPackedGeom g;
    if (parse_packed_geom(p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    int64_t cols = 0, scap = 0, sbc = 0;
    int has_sc = 0, gsc = 0;
    uint32_t sdt = 0;
    if (!enc || !sel || ktq_hpack_encoding_read(enc, &cols, &scap, &has_sc, &sdt, &sbc, &gsc) != RAD_OK)
        return RAD_E_DTYPE;
    if (cols != g.ne) return RAD_E_SHAPE;
    const int want = operand == EMBED_PACKED_HEADER  ? KTQ_HPACK_PLANE_HEADER
                   : operand == EMBED_PACKED_OFFSETS ? KTQ_HPACK_PLANE_OFFSETS
                   : operand == EMBED_PACKED_STREAM  ? KTQ_HPACK_PLANE_STREAM
                   : operand == EMBED_PACKED_SCALE   ? KTQ_HPACK_PLANE_SCALE
                   : -1;
    if (want < 0) return RAD_E_SHAPE;
    if (want == KTQ_HPACK_PLANE_SCALE && !has_sc) return RAD_E_SHAPE;
    if (sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;   /* read directly as stored */
}

struct BwHpackLutEntry {
    const uint8_t* ptr  = nullptr;
    uint32_t       crc  = 0;
    uint8_t        hdr_copy[KTQ_HPACK_HEADER_BYTES] = {};
    std::shared_ptr<KtqHpackDecLut> lut;
};

static constexpr size_t kBwHpackLutCap = 32;
static std::mutex       g_bw_hpack_mu;
static BwHpackLutEntry  g_bw_hpack_cache[kBwHpackLutCap];
static size_t           g_bw_hpack_next = 0;

static int bw_get_hpack_lut(const uint8_t* hdr_bytes, std::shared_ptr<KtqHpackDecLut>* out) {
    const uint32_t crc = static_cast<uint32_t>(hdr_bytes[572]) |
                         (static_cast<uint32_t>(hdr_bytes[573]) << 8) |
                         (static_cast<uint32_t>(hdr_bytes[574]) << 16) |
                         (static_cast<uint32_t>(hdr_bytes[575]) << 24);
    {
        std::lock_guard<std::mutex> lk(g_bw_hpack_mu);
        for (size_t i = 0; i < kBwHpackLutCap; ++i) {
            const BwHpackLutEntry& e = g_bw_hpack_cache[i];
            if (e.ptr == hdr_bytes && e.crc == crc && e.lut &&
                std::memcmp(e.hdr_copy, hdr_bytes, KTQ_HPACK_HEADER_BYTES) == 0) {
                *out = e.lut;
                return RAD_OK;
            }
        }
    }
    KtqHpackHeader h{};
    int rc = ktq_hpack_header_read(hdr_bytes, &h);
    if (rc != RAD_OK) return rc;
    std::shared_ptr<KtqHpackDecLut> dec;
    try {
        dec = std::make_shared<KtqHpackDecLut>();
    } catch (const std::exception&) {
        return RAD_E_NOMEM;
    }
    rc = ktq_hpack_build_dec_lut(&h, dec.get());
    if (rc != RAD_OK) return rc;
    {
        std::lock_guard<std::mutex> lk(g_bw_hpack_mu);
        BwHpackLutEntry& slot = g_bw_hpack_cache[g_bw_hpack_next % kBwHpackLutCap];
        slot.ptr  = hdr_bytes;
        slot.crc  = h.crc32;
        std::memcpy(slot.hdr_copy, hdr_bytes, KTQ_HPACK_HEADER_BYTES);
        slot.lut  = dec;
        g_bw_hpack_next = (g_bw_hpack_next + 1) % kBwHpackLutCap;
    }
    *out = std::move(dec);
    return RAD_OK;
}

static inline int64_t bw_read_packed_tok(const RadTensor* tk, int64_t idx) {
    if (tk->dtype == RAD_I32) return static_cast<int64_t>(static_cast<const int32_t*>(tk->data)[idx]);
    if (tk->dtype == RAD_I64) return static_cast<const int64_t*>(tk->data)[idx];
    return -1;
}

int bw_rad_host_embed_lookup_packed(const RadArgs* a, RadStream s) {
    (void)s;
    if (!a || !a->t || a->n_t != EMBED_PACKED_N_OPD) return RAD_E_INVAL;
    BwPackedGeom g;
    const int grc = parse_packed_geom(a->p, a->n_p, &g);
    if (grc != RAD_OK) return grc;

    const RadTensor* tk  = rad_arg_in(a, EMBED_PACKED_TOKENS);
    const RadTensor* hdr = rad_arg_in(a, EMBED_PACKED_HEADER);
    const RadTensor* off = rad_arg_in(a, EMBED_PACKED_OFFSETS);
    const RadTensor* stm = rad_arg_in(a, EMBED_PACKED_STREAM);
    const RadTensor* sc  = &a->t[EMBED_PACKED_SCALE];
    const RadTensor* x   = rad_arg_in(a, EMBED_PACKED_X);
    if (!tk || !hdr || !off || !stm || !x) return RAD_E_INVAL;
    if (!tk->data || !hdr->data || !off->data || !stm->data || !x->data) return RAD_E_INVAL;

    if (tk->dtype != RAD_I32 && tk->dtype != RAD_I64) return RAD_E_DTYPE;
    if (hdr->dtype != RAD_U8 || off->dtype != RAD_I64 || stm->dtype != RAD_U8) return RAD_E_DTYPE;
    if (x->dtype != g.out_dt) return RAD_E_DTYPE;
    if (tk->rank > RAD_MAX_RANK || hdr->rank > RAD_MAX_RANK ||
        off->rank > RAD_MAX_RANK || stm->rank > RAD_MAX_RANK || x->rank > RAD_MAX_RANK)
        return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(tk) || !rad_tensor_is_contiguous(hdr) ||
        !rad_tensor_is_contiguous(off) || !rad_tensor_is_contiguous(stm))
        return RAD_E_STRIDE;
    if (!rad_ptr_aligned(tk->data, tk->dtype == RAD_I64 ? 8 : 4) ||
        !rad_ptr_aligned(off->data, 8) ||
        !rad_ptr_aligned(x->data, x->dtype == RAD_F32 ? 4 : 2))
        return RAD_E_ALIGN;

    auto checked_numel = [](const RadTensor* t, int64_t* out) -> bool {
        int64_t n = 1;
        for (uint32_t r = 0; r < t->rank; ++r) {
            if (t->shape[r] < 0 || !mul_ok(n, t->shape[r], &n)) return false;
        }
        *out = n;
        return true;
    };
    int64_t hdr_numel = 0, off_numel = 0, x_numel = 0, tk_numel = 0, stream_bytes = 0;
    if (!checked_numel(hdr, &hdr_numel) || !checked_numel(off, &off_numel) ||
        !checked_numel(x, &x_numel) || !checked_numel(tk, &tk_numel) ||
        !checked_numel(stm, &stream_bytes))
        return RAD_E_SHAPE;
    if (hdr_numel < KTQ_HPACK_HEADER_BYTES) return RAD_E_SHAPE;
    if (off_numel < g.nv) return RAD_E_SHAPE;

    if (x_numel <= 0 || (x_numel % g.ne) != 0) return RAD_E_SHAPE;
    const int64_t M = x_numel / g.ne;
    if (tk_numel < M) return RAD_E_SHAPE;

    const bool x_contig = rad_tensor_is_contiguous(x);
    const int64_t x_row_stride = (x->rank == 2 && x->shape[1] == g.ne && x->stride[1] == 1)
                                     ? x->stride[0]
                                     : (x_contig ? g.ne : -1);
    if (x_row_stride < g.ne) return RAD_E_STRIDE;

    std::shared_ptr<KtqHpackDecLut> dec;
    const int drc = bw_get_hpack_lut(static_cast<const uint8_t*>(hdr->data), &dec);
    if (drc != RAD_OK) return drc;
    if (static_cast<int64_t>(dec->rows) != g.nv || static_cast<int64_t>(dec->cols) != g.ne)
        return RAD_E_SHAPE;

    if (dec->stream_used_bytes > static_cast<uint64_t>(stream_bytes)) return RAD_E_FORMAT;

    const bool need_scale = (dec->payload != KTQ_HPACK_BF16);
    const bool global_sc  = (dec->flags & KTQ_HPACK_FLAG_GLOBAL_SCALE) != 0;
    int64_t sc_ng = 1;
    uint32_t sc_dt = RAD_BF16;
    int64_t sc_elem_bytes = 2;
    if (need_scale) {
        if (!sc->data) return RAD_E_INVAL;
        if (sc->dtype != RAD_BF16 && sc->dtype != RAD_F32) return RAD_E_DTYPE;
        if (sc->rank > RAD_MAX_RANK) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(sc)) return RAD_E_STRIDE;
        int64_t sc_numel = 0;
        if (!checked_numel(sc, &sc_numel)) return RAD_E_SHAPE;
        sc_dt = sc->dtype;
        sc_elem_bytes = (sc_dt == RAD_F32) ? 4 : 2;
        if (global_sc) {
            if (sc_numel < 1) return RAD_E_SHAPE;
            sc_ng = 1;
        } else {
            const int64_t grp = dec->group > 0 ? static_cast<int64_t>(dec->group) : g.ne;
            if (grp <= 0 || (g.ne % grp) != 0) return RAD_E_SHAPE;
            sc_ng = g.ne / grp;
            int64_t sc_need = 0;
            if (!mul_ok(g.nv, sc_ng, &sc_need) || sc_numel < sc_need) return RAD_E_SHAPE;
        }
    }

    const uint64_t* const offsets = static_cast<const uint64_t*>(off->data);
    const uint8_t*  const stream  = static_cast<const uint8_t*>(stm->data);
    const uint8_t*  const sc_base = need_scale ? static_cast<const uint8_t*>(sc->data) : nullptr;
    const int64_t x_elem_bytes = (x->dtype == RAD_F32) ? 4 : 2;
    int64_t x_row_bytes = 0, x_tot_bytes = 0, zero_bytes = 0, sc_row_bytes = 0, sc_tot_bytes = 0;
    if (!mul_ok(x_row_stride, x_elem_bytes, &x_row_bytes) ||
        !mul_ok(M, x_row_bytes, &x_tot_bytes) ||
        !mul_ok(g.ne, x_elem_bytes, &zero_bytes))
        return RAD_E_SHAPE;
    if (need_scale) {
        if (!rad_ptr_aligned(sc->data, sc_elem_bytes)) return RAD_E_ALIGN;
        if (!mul_ok(sc_ng, sc_elem_bytes, &sc_row_bytes) ||
            (!global_sc && !mul_ok(g.nv, sc_row_bytes, &sc_tot_bytes)))
            return RAD_E_SHAPE;
    }

    if (g.voff == 0 && a->world_size <= 1) {
        for (int64_t m = 0; m < M; ++m) {
            if (bw_read_packed_tok(tk, m) >= g.nv) return RAD_E_INVAL;
        }
    }

    auto work_range = [&](int64_t m0, int64_t m1, int* err_out) {
        int local_rc = RAD_OK;
        for (int64_t m = m0; m < m1; ++m) {
            const int64_t raw_id = bw_read_packed_tok(tk, m);
            uint8_t* dst_row = static_cast<uint8_t*>(x->data) + m * x_row_bytes;
            if (raw_id < g.voff) {
                std::memset(dst_row, 0, static_cast<size_t>(zero_bytes));
                continue;
            }
            const int64_t id = raw_id - g.voff;
            if (id >= g.nv) {
                std::memset(dst_row, 0, static_cast<size_t>(zero_bytes));
                continue;
            }
            const uint64_t raw0 = offsets[id];
            const uint64_t o0 = raw0 & KTQ_HPACK_ROW_OFF_MASK;
            const uint64_t o1 = (id + 1 < g.nv)
                                    ? (offsets[id + 1] & KTQ_HPACK_ROW_OFF_MASK)
                                    : dec->stream_used_bytes;
            const int is_raw = (raw0 & KTQ_HPACK_ROW_RAW_FLAG) != 0;
            if (o1 < o0 || o1 > dec->stream_used_bytes || o1 > static_cast<uint64_t>(stream_bytes)) {
                local_rc = RAD_E_FORMAT;
                break;
            }
            const void* row_sc = nullptr;
            if (need_scale) {
                row_sc = global_sc ? sc_base : (sc_base + id * sc_row_bytes);
            }
            const int rrc = (x->dtype == RAD_BF16)
                                ? ktq_hpack_decode_row_to_bf16(dec.get(), stream + o0,
                                                               static_cast<size_t>(o1 - o0), is_raw,
                                                               row_sc, sc_dt, g.mult,
                                                               reinterpret_cast<uint16_t*>(dst_row))
                                : ktq_hpack_decode_row_to_f32(dec.get(), stream + o0,
                                                              static_cast<size_t>(o1 - o0), is_raw,
                                                              row_sc, sc_dt, g.mult,
                                                              reinterpret_cast<float*>(dst_row));
            if (rrc != RAD_OK) {
                local_rc = rrc;
                break;
            }
        }
        *err_out = local_rc;
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const int ws = a->world_size > 1 ? a->world_size : 1;
    const unsigned max_thr = std::max(1u, std::min(8u, (hw ? hw : 4u) / static_cast<unsigned>(ws)));
    int64_t mn_elems = 0;
    if (M >= 192 && mul_ok(M, g.ne, &mn_elems) && mn_elems >= 30720 && max_thr > 1) {
        const unsigned nt = static_cast<unsigned>(
            std::min<int64_t>(static_cast<int64_t>(max_thr), std::max<int64_t>(1, M / 64)));
        std::vector<std::thread> pool;
        std::vector<int> errs(nt, RAD_OK);
        const int64_t chunk = (M + static_cast<int64_t>(nt) - 1) / static_cast<int64_t>(nt);
        try {
            pool.reserve(nt - 1);
            for (unsigned t = 1; t < nt; ++t) {
                const int64_t lo = static_cast<int64_t>(t) * chunk;
                const int64_t hi = std::min(M, lo + chunk);
                pool.emplace_back([&, lo, hi, t]() { work_range(lo, hi, &errs[t]); });
            }
            work_range(0, std::min(M, chunk), &errs[0]);
            for (auto& th : pool) th.join();
        } catch (...) {
            for (auto& th : pool) {
                if (th.joinable()) th.join();
            }
            int rc = RAD_OK;
            work_range(0, M, &rc);
            return rc;
        }
        for (int e : errs) {
            if (e != RAD_OK) return e;
        }
        return RAD_OK;
    }

    int rc = RAD_OK;
    work_range(0, M, &rc);
    return rc;
}

}  /* extern "C" */
