// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// Derived from turboderp/exllamav3 specification (MIT, clean-room C++ transcription).
/* ref_ktqi.cpp -- CPU reference implementations (libref) for Phase 1 Dense KTQ / EXL3 ops:
 *   - ktqi_dense   (f16, a8t, a8g<G>, aq f16/int8/xb, stacked suh1, row0/rec_rows, R16)
 *   - ktqi_actq    (1..6 planes, all 7 pre stages, res/xo, sandwich post/scale, int8 & xb forms)
 *   - ktqi_nt_prep (1..6 planes single-read multi-suh f16 rotation)
 *   - ktqi_rerank  (candidate-only 128-row Hadamard block decode + descending tie-breaking sort)
 *
 * Compiled with -ffp-contract=off alongside ktq_decode.c + ktqi_decode.c.
 */
#include "ref_common.h"
#include "ref_ops.h"

#ifdef REF_HAVE_KTQI
#include "ktqi_abi.h"
#include "ktqi_rerank.h"
#include "ktqi_decode.h"
#include "ktq_decode.h"
#include "ktqi.h"

#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace {

/* libref-private identity stored dtype for canonical n-major R16 records (preserves /r16 row
 * order through the engine's layout hook without interfering with GPU plugin layouts). */
constexpr uint32_t kRefKtqiDtRowsR16 = RAD_DT_PLUGIN_BASE + 0x40u;

constexpr float kRS = 0.08838834764831845f; /* 1 / sqrt(128) */

inline bool mul_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a > 0 && b > INT64_MAX / a) return false;
    *out = a * b;
    return true;
}

inline int ref_mad_gemv_rows(int m, int64_t N) {
    if (m > 32 && N < 65536) return 0;
    return m < 64 ? 2 : 1;
}

inline float ref_a8_scale(float amax) {
    /* Matches ktqi_a8.h: an all-zero (or NaN) group has scale 0 and q 0. */
    return (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
}
inline float ref_a8_inv(float amax) {
    return (amax > 0.0f) ? (127.0f / amax) : 0.0f;
}
inline int8_t ref_a8_q(float v, float inv) {
    const float s = v * inv;
    if (std::isnan(s)) return 0;
    const float r = std::rintf(s);
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(r);
}
inline float ref_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t ref_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float ref_act_f32(uint16_t raw, bool is_bf16) {
    return is_bf16 ? ref_bf16_to_f32(raw) : ktq_half_to_float(raw);
}
inline float ref_f16_round(float f) {
    return ktq_half_to_float(ktq_half_from_double(static_cast<double>(f)));
}

/* Matches ktqi rotate128_math / ktqi_ref_rotate128 bit-for-bit. */
void ref_rotate128(const uint16_t* x, bool x_bf16, const uint16_t* suh, uint16_t* out_f16) {
    float v[128];
    for (int f = 0; f < 128; ++f) {
        v[f] = ref_f16_round(ref_act_f32(x[f], x_bf16) * ktq_half_to_float(suh[f]));
    }
    for (int b = 1; b < 128; b <<= 1) {
        for (int f = 0; f < 128; ++f) {
            if (!(f & b)) {
                const float lo = v[f], hi = v[f | b];
                v[f]     = lo + hi;
                v[f | b] = lo - hi;
            }
        }
    }
    for (int f = 0; f < 128; ++f) {
        out_f16[f] = ktq_half_from_double(static_cast<double>(v[f]) * static_cast<double>(kRS));
    }
}

void ref_had128_f64(double* v) {
    for (int b = 1; b < 128; b <<= 1) {
        for (int i = 0; i < 128; ++i) {
            if (!(i & b)) {
                const double lo = v[i], hi = v[i | b];
                v[i]     = lo + hi;
                v[i | b] = lo - hi;
            }
        }
    }
}

void ref_tiles_to_rows(const uint32_t* tiles, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16, kt = cols / 16, W = m / 2;
    for (int64_t tn = 0; tn < nt; ++tn) {
        for (int64_t tk = 0; tk < kt; ++tk) {
            std::memcpy(out + (tn * kt + tk) * W, tiles + (tk * nt + tn) * W,
                        static_cast<size_t>(W) * sizeof(uint32_t));
        }
    }
}

int64_t flat_width(const RadTensor* t) {
    if (!t || t->rank < 2 || t->rank > 3) return -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->shape[0] < 0 || t->shape[1] <= 0) return -1;
    int64_t w = t->shape[1];
    if (t->rank == 3) {
        if (t->shape[2] <= 0 || t->stride[1] != t->shape[2]) return -1;
        if (!mul_ok(w, t->shape[2], &w)) return -1;
    }
    return t->stride[0] >= w ? w : -1;
}

int64_t pitch2(const RadTensor* t, int64_t rows, int64_t width) {
    if (!t || rows < 0 || width <= 0 || t->rank < 1 || t->rank > 3 || t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) {
        int64_t need = 0;
        return (mul_ok(rows, width, &need) && t->shape[0] >= need) ? width : -1;
    }
    if (t->shape[0] < rows || t->shape[1] <= 0) return -1;
    int64_t w = t->shape[1];
    if (t->rank == 3) {
        if (t->shape[2] <= 0 || t->stride[1] != t->shape[2]) return -1;
        if (!mul_ok(w, t->shape[2], &w)) return -1;
    }
    if (w != width || t->stride[0] < width) return -1;
    return t->stride[0];
}

void fill_desc(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    std::memset(d, 0, sizeof(*d));
    d->dtype     = dt;
    d->rank      = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill      = fill;
    d->idx_const = -1;
}

inline void store_y(uint32_t ydt, void* ybase, int64_t idx, float val) {
    if (ydt == RAD_F32) {
        static_cast<float*>(ybase)[idx] = val;
    } else if (ydt == RAD_F16) {
        static_cast<uint16_t*>(ybase)[idx] = ktq_half_from_double(static_cast<double>(val));
    } else {
        static_cast<uint16_t*>(ybase)[idx] = ref_f32_to_bf16(val);
    }
}

inline bool better_cand(float va, int32_t ia, int64_t ca, float vb, int32_t ib, int64_t cb) {
    if (std::isnan(va)) va = -INFINITY;
    if (std::isnan(vb)) vb = -INFINITY;
    return va > vb || (va == vb && (ia < ib || (ia == ib && ca < cb)));
}

}  /* namespace */

/* ================================================================== R16 host layout hooks */
/* When a container carries `/r16` on `record`, libref claims an identity-stored private dtype
 * (`kRefKtqiDtRowsR16`, tag `"ref.ktqi.rows.r16"`) so CPU-only execution preserves R16 row order.
 * Non-R16 records and scale vectors return RAD_E_UNSUPPORTED (plain container planes pass through). */
static int check_ref_r16_record(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                const int* sel, const RadTensor* planes, int n_planes,
                                int64_t* out_bytes) {
    if (operand != KTQI_OPD_RECORD) return RAD_E_UNSUPPORTED;
    KtqiGeom g;
    int em = 0, ecb = 0, stacked = 0, o16 = 0;
    int64_t er = 0, ec = 0, row0 = 0, rec = 0;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK)
        return RAD_E_UNSUPPORTED;
    if (!o16) return RAD_E_UNSUPPORTED;
    if (ktqi_geom_parse(p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_span_parse(p, n_p, g.N, &row0, &rec) != RAD_OK) return RAD_E_SHAPE;
    if (em != g.m || ecb != g.cb) return RAD_E_DTYPE;
    if (stacked || g.N % 128 != 0 || rec > er || g.K > ec || er % 128 != 0 || ec % 128 != 0)
        return RAD_E_UNSUPPORTED;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= static_cast<int>(enc->n_planes))
        return RAD_E_SHAPE;
    if (std::strcmp(enc->plane[sel[0]].role, "record") != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2 || planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(&planes[0])) return RAD_E_STRIDE;
    const int64_t rw = ktqi_row_words(g.K, g.m);
    if (planes[0].shape[0] != rec / 16 || planes[0].shape[1] != rw) return RAD_E_SHAPE;
    int64_t words = 0, bytes = 0;
    if (!mul_ok(rec / 16, rw, &words) || !mul_ok(words, 4, &bytes) || bytes <= 0) return RAD_E_SHAPE;
    if (out_bytes) *out_bytes = bytes;
    return RAD_OK;
}

extern "C" int ref_ktqi_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t bytes = 0;
    const int rc = check_ref_r16_record(p, n_p, operand, enc, sel, planes, n_planes, &bytes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof(*out));
    out->tag      = "ref.ktqi.rows.r16";
    out->dtype    = kRefKtqiDtRowsR16;
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->bytes    = bytes;
    out->align    = 64;
    return RAD_OK;
}

extern "C" int ref_ktqi_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const RadTensor* planes, int n_planes,
                                 void* dst, int64_t dst_bytes) {
    int64_t bytes = 0;
    const int rc = check_ref_r16_record(p, n_p, operand, enc, sel, planes, n_planes, &bytes);
    if (rc != RAD_OK) return rc;
    if (!dst || !planes[0].data || dst_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(dst, planes[0].data, static_cast<size_t>(bytes));
    return RAD_OK;
}

extern "C" int ref_ktqi_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const void* src, int64_t src_bytes,
                                   const RadTensor* planes, int n_planes) {
    int64_t bytes = 0;
    const int rc = check_ref_r16_record(p, n_p, operand, enc, sel, planes, n_planes, &bytes);
    if (rc != RAD_OK) return rc;
    if (!src || !planes[0].data || src_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(planes[0].data, src, static_cast<size_t>(bytes));
    return RAD_OK;
}

/* ================================================================== ktqi_dense */

extern "C" int ref_ktqi_dense_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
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
        case KTQI_OPD_A:      fill_desc(out, RAD_F16, 2, s_a, RAD_FILL_NORMAL); break;
        case KTQI_OPD_RECORD: fill_desc(out, RAD_U32, 2, s_rec, RAD_FILL_INDEX);
                              out->idx_max = (int64_t)1 << 32; break;
        case KTQI_OPD_SUH:    fill_desc(out, RAD_F16, 1, s_suh, RAD_FILL_NORMAL); break;
        case KTQI_OPD_SVH:    fill_desc(out, RAD_F16, 1, s_svh, RAD_FILL_NORMAL); break;
        case KTQI_OPD_SUH1:   fill_desc(out, RAD_F16, 1, s_suh, RAD_FILL_NORMAL);
                              out->flags = RAD_OPD_F_ABSENT; break;
        case KTQI_OPD_Y:      fill_desc(out, RAD_F16, 2, s_y, RAD_FILL_NORMAL); break;
        case KTQI_OPD_AQ:     fill_desc(out, RAD_U8,  2, s_aq, RAD_FILL_INDEX);
                              out->idx_max = 256; out->flags = RAD_OPD_F_ABSENT; break;
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

extern "C" int ref_ktqi_dense(const RadArgs* a, RadStream) {
    if (!a || a->n_t < KTQI_N_OPD_MIN) return RAD_E_INVAL;
    const RadTensor* tx  = rad_arg_in(a, KTQI_OPD_A);
    const RadTensor* tr  = rad_arg_in(a, KTQI_OPD_RECORD);
    const RadTensor* ts  = rad_arg_in(a, KTQI_OPD_SUH);
    const RadTensor* tv  = rad_arg_in(a, KTQI_OPD_SVH);
    const RadTensor* ts1 = rad_arg_in(a, KTQI_OPD_SUH1);
    const RadTensor* ty  = rad_arg_in(a, KTQI_OPD_Y);
    const RadTensor* taq = a->n_t > KTQI_OPD_AQ ? rad_arg_in(a, KTQI_OPD_AQ) : nullptr;
    if (!tx || !tr || !ts || !tv || !ty) return RAD_E_INVAL;
    if (!tx->data || !tr->data || !ts->data || !tv->data || !ty->data) return RAD_E_INVAL;

    KtqiGeom g;
    int rc = ktqi_geom_parse(a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    int64_t row0 = 0, rec_rows = 0;
    rc = ktqi_span_parse(a->p, a->n_p, g.N, &row0, &rec_rows);
    if (rc != RAD_OK) return rc;

    const bool stacked = (ts1 && ts1->data != nullptr);
    if (stacked && (g.N % 256 != 0)) return RAD_E_SHAPE;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (ty->dtype != RAD_BF16 && ty->dtype != RAD_F16 && ty->dtype != RAD_F32) return RAD_E_DTYPE;
    if (ts->dtype != RAD_F16 || tv->dtype != RAD_F16) return RAD_E_DTYPE;
    if (stacked && ts1->dtype != RAD_F16) return RAD_E_DTYPE;

    const int64_t xw = flat_width(tx), yw = flat_width(ty);
    if (xw < 0 || yw < 0) return RAD_E_STRIDE;
    const int64_t M = tx->shape[0];
    if (M < 1 || ty->shape[0] < M || xw < g.K || yw != g.N) return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(tr) || !rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(tv) ||
        (stacked && !rad_tensor_is_contiguous(ts1)))
        return RAD_E_STRIDE;
    if (rad_tensor_numel(ts) != g.K || rad_tensor_numel(tv) != rec_rows) return RAD_E_SHAPE;
    if (stacked && rad_tensor_numel(ts1) != g.K) return RAD_E_SHAPE;

    const bool rec_canonical = (tr->dtype == RAD_U32 || tr->dtype == kRefKtqiDtRowsR16);
    const bool rec_kmajor    = (tr->dtype == KTQI_DT_TILES || tr->dtype == KTQI_DT_TILES_R16);
    if (!rec_canonical && !rec_kmajor) return RAD_E_DTYPE;
    const int r16 = (tr->dtype == KTQI_DT_TILES_R16 || tr->dtype == kRefKtqiDtRowsR16) ? 1 : 0;
    const bool mad_a8g128 = (g.cb == KTQI_CB_MAD && g.act.kind == KTQ_ACT_A8G && g.act.group == 128);
    if (r16 && ((g.act.kind != KTQ_ACT_F16 && !mad_a8g128) || stacked || g.N % 128 != 0))
        return RAD_E_UNSUPPORTED;
    const int64_t rwords = ktqi_row_words(g.K, g.m);
    if (tr->rank != 2 || tr->shape[0] != rec_rows / 16 || tr->shape[1] != rwords) return RAD_E_SHAPE;

    const bool is_span = (rec_rows != g.N || row0 != 0);
    if (is_span && stacked) return RAD_E_UNSUPPORTED;
    if (is_span && M > KTQI_SPAN_MAX_ROWS) return RAD_E_SHAPE;

    int64_t a8_group = 0;
    if (g.act.kind == KTQ_ACT_A8T) {
        a8_group = g.K;
    } else if (g.act.kind == KTQ_ACT_A8G) {
        if (g.act.group < 128 || g.act.group % 128 != 0 || g.K % g.act.group != 0) return RAD_E_SHAPE;
        a8_group = g.act.group;
    }

    const int mats = stacked ? 2 : 1;
    const int64_t nkb = g.K / 128;
    const int64_t aq_planes = rad_param_geti(a->p, a->n_p, "aq_planes", 0);
    const int64_t aq_plane  = rad_param_geti(a->p, a->n_p, "aq_plane", -1);
    const bool int8_verify  = rad_param_geti(a->p, a->n_p, "int8_verify", 0) != 0;
    const bool aq_on = (taq && taq->data && aq_planes > 0);
    const bool i8v_band = int8_verify && mad_a8g128 && !r16 && !is_span &&
                          M >= KTQI_AQ_I8V_MIN_ROWS && M < KTQI_AQ_MIN_ROWS;
    const bool aq_f16 = aq_on && taq->dtype == RAD_F16 &&
                        (g.act.kind == KTQ_ACT_F16 || (M < KTQI_AQ_MIN_ROWS && !i8v_band));
    const bool aq_xb  = aq_on && !aq_f16 && mad_a8g128 && M <= KTQI_AQ_XB_MAX_ROWS;
    const bool aq_i8  = aq_on && !aq_f16 && !aq_xb && mad_a8g128 && !r16 && !is_span &&
                        (M >= KTQI_AQ_MIN_ROWS || i8v_band);
    if (aq_on && !aq_f16 && !aq_xb && !aq_i8) return RAD_E_SHAPE;

    if (aq_on) {
        if (aq_planes < 1 || aq_planes > KTQI_AQ_MAX_PLANES || aq_plane < 0 || aq_plane > aq_planes - mats)
            return RAD_E_SHAPE;
        if (taq->rank != 2 || taq->shape[0] < M || taq->stride[1] != 1) return RAD_E_SHAPE;
        if (aq_f16) {
            const int64_t need = ktqi_prep_row_elems(g.K, static_cast<int>(aq_planes));
            if (taq->shape[1] < need || taq->stride[0] < taq->shape[1]) return RAD_E_SHAPE;
        } else if (aq_xb) {
            const int64_t need = ktqi_aq_xb_row_bytes(g.K, static_cast<int>(aq_planes));
            if (rad_dtype_bytes(taq->dtype, 1) != 1 || taq->shape[1] < need || taq->stride[0] < taq->shape[1])
                return RAD_E_SHAPE;
        } else {
            const int64_t need = ktqi_aq_row_bytes(g.K, static_cast<int>(aq_planes));
            if (rad_dtype_bytes(taq->dtype, 1) != 1 || taq->shape[1] < need || taq->stride[0] < taq->shape[1])
                return RAD_E_SHAPE;
        }
    }

    int64_t rec_words_total = 0, blk_elems = 0, mats_m = 0, mm_k = 0, mm_nkb = 0;
    if (!mul_ok(rec_rows / 16, rwords, &rec_words_total) ||
        !mul_ok(128, g.K, &blk_elems) ||
        !mul_ok(mats, M, &mats_m) ||
        !mul_ok(mats_m, g.K, &mm_k) ||
        !mul_ok(mats_m, nkb, &mm_nkb))
        return RAD_E_SHAPE;

    try {
        /* Obtain canonical n-major record words. */
        std::vector<uint32_t> rec_canon;
        const uint32_t* rec_ptr = static_cast<const uint32_t*>(tr->data);
        if (rec_kmajor) {
            rec_canon.resize(static_cast<size_t>(rec_words_total));
            ref_tiles_to_rows(rec_ptr, rec_rows, g.K, g.m, rec_canon.data());
            rec_ptr = rec_canon.data();
        }

        KtqiView view{};
        view.rows   = rec_rows;
        view.cols   = g.K;
        view.m      = g.m;
        view.cb     = g.cb;
        view.record = rec_ptr;
        view.suh    = static_cast<const uint16_t*>(ts->data);
        view.suh1   = stacked ? static_cast<const uint16_t*>(ts1->data) : nullptr;
        view.svh    = static_cast<const uint16_t*>(tv->data);

        /* Match AMD nt.c & Blackwell bw_ktqi.cu exact non-lossy activation dispatch. */
        const bool use_a8 = aq_xb || aq_i8 ||
                            (!aq_on && g.act.kind != KTQ_ACT_F16 &&
                             ((mad_a8g128 && M <= ref_mad_gemv_rows(g.m, g.N)) ||
                              (!r16 && !is_span && (M >= KTQI_AQ_MIN_ROWS || i8v_band))));
        const float grid_step = 4.0f * ktq_half_to_float(0x1EEE);

        const uint16_t* x_ptr  = static_cast<const uint16_t*>(tx->data);
        const uint16_t* su0    = static_cast<const uint16_t*>(ts->data);
        const uint16_t* su1    = stacked ? static_cast<const uint16_t*>(ts1->data) : nullptr;
        const uint16_t* sv_ptr = static_cast<const uint16_t*>(tv->data) + row0;
        const bool x_bf16 = (tx->dtype == RAD_BF16);

        /* Prepare rotated activations (f16 or i8 + sa) per (mat, row). */
        std::vector<uint16_t> xr_f16;
        std::vector<int8_t>   xq_i8;
        std::vector<float>    xsa;
        if (!use_a8) {
            xr_f16.resize(static_cast<size_t>(mm_k));
            for (int mat = 0; mat < mats; ++mat) {
                const uint16_t* su = mat ? su1 : su0;
                for (int64_t mi = 0; mi < M; ++mi) {
                    uint16_t* dst = xr_f16.data() + (static_cast<int64_t>(mat) * M + mi) * g.K;
                    if (aq_f16) {
                        const uint16_t* src = static_cast<const uint16_t*>(taq->data) +
                                              mi * taq->stride[0] + (aq_plane + mat) * g.K;
                        std::memcpy(dst, src, static_cast<size_t>(g.K) * sizeof(uint16_t));
                    } else {
                        const uint16_t* src = x_ptr + mi * tx->stride[0];
                        for (int64_t kb = 0; kb < nkb; ++kb) {
                            ref_rotate128(src + kb * 128, x_bf16, su + kb * 128, dst + kb * 128);
                        }
                    }
                }
            }
        } else {
            xq_i8.resize(static_cast<size_t>(mm_k));
            xsa.resize(static_cast<size_t>(mm_nkb));
            const int64_t xbp = ktqi_aq_xb_plane_bytes(g.K);
            std::vector<uint16_t> rot(static_cast<size_t>(g.K));
            for (int mat = 0; mat < mats; ++mat) {
                const uint16_t* su = mat ? su1 : su0;
                for (int64_t mi = 0; mi < M; ++mi) {
                    int8_t* qdst = xq_i8.data() + (static_cast<int64_t>(mat) * M + mi) * g.K;
                    float*  sdst = xsa.data()   + (static_cast<int64_t>(mat) * M + mi) * nkb;
                    if (aq_xb) {
                        const uint8_t* pb = static_cast<const uint8_t*>(taq->data) +
                                            mi * taq->stride[0] + (aq_plane + mat) * xbp;
                        for (int64_t k = 0; k < g.K; ++k) qdst[k] = static_cast<int8_t>(pb[4 * k]);
                        std::memcpy(sdst, pb + 4 * g.K, static_cast<size_t>(nkb) * sizeof(float));
                    } else if (aq_i8) {
                        const uint8_t* rowb = static_cast<const uint8_t*>(taq->data) + mi * taq->stride[0];
                        std::memcpy(qdst, rowb + (aq_plane + mat) * g.K, static_cast<size_t>(g.K));
                        std::memcpy(sdst, rowb + aq_planes * g.K + (aq_plane + mat) * nkb * sizeof(float),
                                    static_cast<size_t>(nkb) * sizeof(float));
                    } else {
                        const uint16_t* src = x_ptr + mi * tx->stride[0];
                        for (int64_t kb = 0; kb < nkb; ++kb) {
                            ref_rotate128(src + kb * 128, x_bf16, su + kb * 128, rot.data() + kb * 128);
                        }
                        const int64_t nbg = a8_group / 128;
                        for (int64_t grp = 0; grp < g.K / a8_group; ++grp) {
                            float amax = 0.0f;
                            for (int64_t k = grp * a8_group; k < (grp + 1) * a8_group; ++k) {
                                amax = std::fmax(amax, std::fabs(ktq_half_to_float(rot[static_cast<size_t>(k)])));
                            }
                            const float inv = ref_a8_inv(amax);
                            const float sc  = ref_a8_scale(amax);
                            for (int64_t k = grp * a8_group; k < (grp + 1) * a8_group; ++k) {
                                qdst[k] = ref_a8_q(ktq_half_to_float(rot[static_cast<size_t>(k)]), inv);
                            }
                            for (int64_t b = grp * nbg; b < (grp + 1) * nbg; ++b) sdst[b] = sc;
                        }
                    }
                }
            }
        }

        /* Stream 128 weight rows at a time (bounded memory even for 262k-vocab heads). */
        std::vector<float>  what_blk(static_cast<size_t>(blk_elems));
        std::vector<int8_t> wq_blk(use_a8 ? static_cast<size_t>(blk_elems) : 0u);
        const int64_t nb_tot = g.N / 128;
        const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
        for (int64_t nb = 0; nb < nb_tot; ++nb) {
            if (ktqi_decode_what_rows(&view, row0 + nb * 128, 128, what_blk.data()) != 0)
                return RAD_E_INVAL;
            if (use_a8) {
                for (int64_t i = 0; i < blk_elems; ++i) {
                    wq_blk[static_cast<size_t>(i)] =
                        static_cast<int8_t>(std::rintf(what_blk[static_cast<size_t>(i)] / grid_step));
                }
            }
            const int mat = (stacked && nb * 128 >= g.N / 2) ? 1 : 0;
            for (int64_t mi = 0; mi < M; ++mi) {
                double z[128];
                if (!use_a8) {
                    const uint16_t* xr = xr_f16.data() + (static_cast<int64_t>(mat) * M + mi) * g.K;
                    for (int i = 0; i < 128; ++i) {
                        const float* wr = what_blk.data() + static_cast<int64_t>(i) * g.K;
                        double acc = 0.0;
                        for (int64_t k = 0; k < g.K; ++k) {
                            acc += static_cast<double>(ktq_half_to_float(xr[k])) * static_cast<double>(wr[k]);
                        }
                        z[i] = acc;
                    }
                } else {
                    const int8_t* aq_row = xq_i8.data() + (static_cast<int64_t>(mat) * M + mi) * g.K;
                    const float*  sa_row = xsa.data()   + (static_cast<int64_t>(mat) * M + mi) * nkb;
                    for (int i = 0; i < 128; ++i) {
                        const int8_t* wr = wq_blk.data() + static_cast<int64_t>(i) * g.K;
                        double acc = 0.0;
                        for (int64_t kb = 0; kb < nkb; ++kb) {
                            int64_t dot = 0;
                            for (int64_t k = kb * 128; k < (kb + 1) * 128; ++k) {
                                dot += static_cast<int64_t>(aq_row[k]) * static_cast<int64_t>(wr[k]);
                            }
                            acc += static_cast<double>(sa_row[kb]) * static_cast<double>(dot);
                        }
                        z[i] = acc * static_cast<double>(grid_step);
                    }
                }
                ref_had128_f64(z);
                for (int i = 0; i < 128; ++i) {
                    const int64_t s = nb * 128 + i;
                    const int64_t dst_col = r16 ? ktqi_r16_row(s, g.N) : s;
                    const float out_v =
                        static_cast<float>(z[i] * inv_sqrt128 * static_cast<double>(ktq_half_to_float(sv_ptr[s])));
                    store_y(ty->dtype, ty->data, mi * ty->stride[0] + dst_col, out_v);
                }
            }
        }
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

/* ================================================================== ktqi_actq */

extern "C" int ref_ktqi_actq_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, K = 0;
    int planes = 0, pre = 0;
    if (ktqi_aq_parse(p, n_p, &M, &K, &planes, &pre) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_AQ_N_OPD || !out) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof(*out));
    out->idx_const = -1;
    if (operand == KTQI_AQ_X) {
        const bool stacked = (pre == KTQI_AQ_PRE_SILU_MUL || pre == KTQI_AQ_PRE_GELU_MUL ||
                              pre == KTQI_AQ_PRE_SWIGLU_CLAMPED);
        const int64_t s[2] = { M, stacked ? 2 * K : K };
        fill_desc(out, pre ? RAD_BF16 : RAD_F16, 2, s, RAD_FILL_NORMAL);
    } else if (operand == KTQI_AQ_X2 || operand == KTQI_AQ_H) {
        const int64_t s[2] = { M, K };
        fill_desc(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        const bool need_x2 = (pre == KTQI_AQ_PRE_MUL || pre == KTQI_AQ_PRE_SIGMOID_MUL);
        if ((operand == KTQI_AQ_X2 && !need_x2) || (operand == KTQI_AQ_H && !pre))
            out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_RES || operand == KTQI_AQ_XO) {
        const int64_t s[2] = { M, K };
        fill_desc(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
        if (!ktqi_aq_res(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_G) {
        const int64_t s[1] = { K };
        fill_desc(out, RAD_F32, 1, s, RAD_FILL_NORMAL);
        if (pre != KTQI_AQ_PRE_RMSNORM) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_WPOST) {
        const int64_t s[1] = { K };
        fill_desc(out, RAD_BF16, 1, s, RAD_FILL_NORMAL);
        if (!ktqi_aq_post(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_SCALAR) {
        const int64_t s[1] = { 1 };
        fill_desc(out, RAD_BF16, 1, s, RAD_FILL_NORMAL);
        if (!ktqi_aq_scale(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    } else if (operand == KTQI_AQ_OUT) {
        const int form = ktqi_aq_form_parse(rad_param_gets(p, n_p, "form", 0));
        const int64_t rb = (form == KTQI_AQ_FORM_XB)
                               ? ktqi_aq_xb_row_bytes(K, planes)
                               : ((ktqi_aq_row_bytes(K, planes) + 15) & ~15LL);
        const int64_t s[2] = { M, rb };
        fill_desc(out, RAD_U8, 2, s, RAD_FILL_NORMAL);
    } else {
        const int64_t s[1] = { K };
        fill_desc(out, RAD_F16, 1, s, RAD_FILL_NORMAL);
        if (operand - KTQI_AQ_S0 >= planes) out->flags = RAD_OPD_F_ABSENT;
    }
    return RAD_OK;
}

extern "C" int ref_ktqi_actq(const RadArgs* a, RadStream) {
    if (!a || a->n_t < KTQI_AQ_N_OPD_MIN) return RAD_E_INVAL;
    int64_t M_param = 0, K = 0;
    int planes = 0, pre = 0;
    int rc = ktqi_aq_parse(a->p, a->n_p, &M_param, &K, &planes, &pre);
    if (rc != RAD_OK) return rc;
    const int form = ktqi_aq_form_parse(rad_param_gets(a->p, a->n_p, "form", 0));
    const int has_res   = ktqi_aq_res(a->p, a->n_p);
    const int has_post  = ktqi_aq_post(a->p, a->n_p);
    const int has_scale = ktqi_aq_scale(a->p, a->n_p);
    const int64_t rowb  = (form == KTQI_AQ_FORM_XB) ? ktqi_aq_xb_row_bytes(K, planes)
                                                    : ktqi_aq_row_bytes(K, planes);

    const RadTensor* tx  = rad_arg_in(a, KTQI_AQ_X);
    const RadTensor* to  = rad_arg_in(a, KTQI_AQ_OUT);
    const RadTensor* tx2 = a->n_t > KTQI_AQ_X2     ? rad_arg_in(a, KTQI_AQ_X2)     : nullptr;
    const RadTensor* tg  = a->n_t > KTQI_AQ_G      ? rad_arg_in(a, KTQI_AQ_G)      : nullptr;
    const RadTensor* th  = a->n_t > KTQI_AQ_H      ? rad_arg_in(a, KTQI_AQ_H)      : nullptr;
    const RadTensor* tr  = a->n_t > KTQI_AQ_RES    ? rad_arg_in(a, KTQI_AQ_RES)    : nullptr;
    const RadTensor* txo = a->n_t > KTQI_AQ_XO     ? rad_arg_in(a, KTQI_AQ_XO)     : nullptr;
    const RadTensor* twp = a->n_t > KTQI_AQ_WPOST  ? rad_arg_in(a, KTQI_AQ_WPOST)  : nullptr;
    const RadTensor* tsc = a->n_t > KTQI_AQ_SCALAR ? rad_arg_in(a, KTQI_AQ_SCALAR) : nullptr;
    if (!tx || !to || !tx->data || !to->data) return RAD_E_INVAL;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (pre != KTQI_AQ_PRE_NONE && tx->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rad_dtype_bytes(to->dtype, 1) != 1) return RAD_E_DTYPE;

    const int64_t xw = flat_width(tx), T = tx->shape[0];
    const bool stacked_pre = (pre == KTQI_AQ_PRE_SILU_MUL || pre == KTQI_AQ_PRE_GELU_MUL ||
                              pre == KTQI_AQ_PRE_SWIGLU_CLAMPED);
    const bool x2_pre      = (pre == KTQI_AQ_PRE_MUL || pre == KTQI_AQ_PRE_SIGMOID_MUL);
    if (xw < (stacked_pre ? 2 * K : K) || T < 1 || to->rank != 2 || to->shape[0] < T ||
        to->shape[1] < rowb || to->stride[1] != 1 || to->stride[0] < to->shape[1] ||
        to->stride[0] % (form == KTQI_AQ_FORM_XB ? 256 : 4) != 0 ||
        (form == KTQI_AQ_FORM_XB && T > KTQI_AQ_XB_MAX_ROWS))
        return RAD_E_SHAPE;

    const uint16_t* s_ptrs[KTQI_AQ_MAX_PLANES] = {};
    for (int i = 0; i < planes; ++i) {
        const RadTensor* sv = rad_arg_in(a, KTQI_AQ_S0 + i);
        if (!sv || !sv->data || sv->dtype != RAD_F16 || rad_tensor_numel(sv) != K) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(sv)) return RAD_E_STRIDE;
        s_ptrs[i] = static_cast<const uint16_t*>(sv->data);
    }

    if (x2_pre) {
        if (!tx2 || !tx2->data || tx2->dtype != RAD_BF16) return RAD_E_INVAL;
        if (flat_width(tx2) < K || tx2->shape[0] < T) return RAD_E_SHAPE;
    }

    float eps = 1e-6f, wadd = 0.0f, post_eps = 1e-6f, limit = 20.0f;
    if (pre == KTQI_AQ_PRE_RMSNORM) {
        if (!tg || !tg->data || (tg->dtype != RAD_F32 && tg->dtype != RAD_BF16)) return RAD_E_INVAL;
        if (rad_tensor_numel(tg) != K) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(tg)) return RAD_E_STRIDE;
        const double de = rad_param_getf(a->p, a->n_p, "eps", 1e-6);
        eps      = static_cast<float>(de);
        if (!std::isfinite(de) || !std::isfinite(eps) || eps < 0.0f) return RAD_E_SHAPE;
        wadd     = static_cast<float>(rad_param_getf(a->p, a->n_p, "wadd", 0.0));
        post_eps = eps;
    }
    if (pre == KTQI_AQ_PRE_SWIGLU_CLAMPED) {
        const double lim = rad_param_getf(a->p, a->n_p, "limit", 20.0);
        limit = static_cast<float>(lim);
        if (!std::isfinite(lim) || !std::isfinite(limit) || limit <= 0.0f) return RAD_E_SHAPE;
    }
    if (th && th->data) {
        if (pre == KTQI_AQ_PRE_NONE || th->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (th->data == tx->data && !has_res) return RAD_E_INVAL;
        if (flat_width(th) < K || th->shape[0] < T) return RAD_E_SHAPE;
    }
    if (has_res) {
        if (!tr || !tr->data || !txo || !txo->data) return RAD_E_INVAL;
        if (tr->dtype != RAD_BF16 || txo->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (flat_width(tr) < K || tr->shape[0] < T || flat_width(txo) < K || txo->shape[0] < T)
            return RAD_E_SHAPE;
        if (has_post) {
            if (!twp || !twp->data || (twp->dtype != RAD_F32 && twp->dtype != RAD_BF16)) return RAD_E_INVAL;
            if (rad_tensor_numel(twp) != K) return RAD_E_SHAPE;
            if (!rad_tensor_is_contiguous(twp)) return RAD_E_STRIDE;
            const double pe = rad_param_getf(a->p, a->n_p, "post_eps", static_cast<double>(eps));
            post_eps = static_cast<float>(pe);
            if (!std::isfinite(pe) || !std::isfinite(post_eps) || post_eps <= 0.0f) return RAD_E_SHAPE;
        }
        if (has_scale) {
            if (!tsc || !tsc->data || (tsc->dtype != RAD_F32 && tsc->dtype != RAD_BF16)) return RAD_E_INVAL;
            if (rad_tensor_numel(tsc) != 1) return RAD_E_SHAPE;
            if (!rad_tensor_is_contiguous(tsc)) return RAD_E_STRIDE;
        }
    }

    auto gain_at = [](const RadTensor* t, int64_t idx) -> float {
        return t->dtype == RAD_F32 ? static_cast<const float*>(t->data)[idx]
                                   : ref_bf16_to_f32(static_cast<const uint16_t*>(t->data)[idx]);
    };

    const int64_t nkb = K / 128;
    const int64_t xbp = ktqi_aq_xb_plane_bytes(K);
    try {
    std::vector<uint16_t> cur(static_cast<size_t>(K));
    std::vector<uint16_t> xo_row(static_cast<size_t>(K));
    std::vector<uint16_t> rot(128);

    for (int64_t row = 0; row < T; ++row) {
        const uint16_t* xr = static_cast<const uint16_t*>(tx->data) + row * tx->stride[0];
        bool cur_bf16 = (pre != KTQI_AQ_PRE_NONE) || (tx->dtype == RAD_BF16);

        if (pre == KTQI_AQ_PRE_NONE) {
            std::memcpy(cur.data(), xr, static_cast<size_t>(K) * sizeof(uint16_t));
        } else if (pre == KTQI_AQ_PRE_RMSNORM) {
            if (has_res) {
                const uint16_t* rr = static_cast<const uint16_t*>(tr->data) + row * tr->stride[0];
                float s1 = 1.0f;
                if (has_post) {
                    double ss1 = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        const float rv = ref_bf16_to_f32(rr[k]);
                        ss1 += static_cast<double>(rv) * static_cast<double>(rv);
                    }
                    s1 = 1.0f / std::sqrt(static_cast<float>(ss1 / static_cast<double>(K)) + post_eps);
                }
                const float scl_f = has_scale ? gain_at(tsc, 0) : 1.0f;
                double ss = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    uint16_t bh = rr[k];
                    if (has_post) {
                        bh = ref_f32_to_bf16(ref_bf16_to_f32(rr[k]) * s1 * (gain_at(twp, k) + wadd));
                    }
                    uint16_t v = ref_f32_to_bf16(ref_bf16_to_f32(xr[k]) + ref_bf16_to_f32(bh));
                    if (has_scale) {
                        v = ref_f32_to_bf16(ref_bf16_to_f32(v) * scl_f);
                    }
                    xo_row[static_cast<size_t>(k)] = v;
                    const float vf = ref_bf16_to_f32(v);
                    ss += static_cast<double>(vf) * static_cast<double>(vf);
                }
                const float sc = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(K)) + eps);
                for (int64_t k = 0; k < K; ++k) {
                    cur[static_cast<size_t>(k)] =
                        ref_f32_to_bf16(ref_bf16_to_f32(xo_row[static_cast<size_t>(k)]) * sc *
                                        (gain_at(tg, k) + wadd));
                }
                /* Write xo & h AFTER all reads of x and res complete (safe for xo == x and h == res). */
                uint16_t* xod = static_cast<uint16_t*>(txo->data) + row * txo->stride[0];
                std::memcpy(xod, xo_row.data(), static_cast<size_t>(K) * sizeof(uint16_t));
            } else {
                double ss = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const float xv = ref_bf16_to_f32(xr[k]);
                    ss += static_cast<double>(xv) * static_cast<double>(xv);
                }
                const float sc = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(K)) + eps);
                for (int64_t k = 0; k < K; ++k) {
                    cur[static_cast<size_t>(k)] =
                        ref_f32_to_bf16(ref_bf16_to_f32(xr[k]) * sc * (gain_at(tg, k) + wadd));
                }
            }
        } else {
            const uint16_t* u_ptr = stacked_pre
                                        ? (xr + K)
                                        : (static_cast<const uint16_t*>(tx2->data) + row * tx2->stride[0]);
            for (int64_t k = 0; k < K; ++k) {
                const float gf = ref_bf16_to_f32(xr[k]);
                const float uf = ref_bf16_to_f32(u_ptr[k]);
                uint16_t hv = 0;
                if (pre == KTQI_AQ_PRE_SILU_MUL) {
                    hv = ref_f32_to_bf16((gf / (1.0f + std::exp(-gf))) * uf);
                } else if (pre == KTQI_AQ_PRE_GELU_MUL) {
                    const float av = 0.5f * gf * (1.0f + std::tanh(0.7978845608028654f *
                                                                   (gf + 0.044715f * gf * gf * gf)));
                    hv = ref_f32_to_bf16(av * uf);
                } else if (pre == KTQI_AQ_PRE_SWIGLU_CLAMPED) {
                    const float gc = std::fmin(gf, limit);
                    const float uc = std::fmin(std::fmax(uf, -limit), limit);
                    hv = ref_f32_to_bf16((gc / (1.0f + std::exp(-gc))) * uc);
                } else if (pre == KTQI_AQ_PRE_SIGMOID_MUL) {
                    const uint16_t sb = ref_f32_to_bf16(1.0f / (1.0f + std::exp(-uf)));
                    hv = ref_f32_to_bf16(gf * ref_bf16_to_f32(sb));
                } else { /* KTQI_AQ_PRE_MUL */
                    hv = ref_f32_to_bf16(gf * uf);
                }
                cur[static_cast<size_t>(k)] = hv;
            }
        }

        if (th && th->data) {
            uint16_t* hd = static_cast<uint16_t*>(th->data) + row * th->stride[0];
            std::memcpy(hd, cur.data(), static_cast<size_t>(K) * sizeof(uint16_t));
        }

        uint8_t* out_row = static_cast<uint8_t*>(to->data) + row * to->stride[0];

        for (int p = 0; p < planes; ++p) {
            for (int64_t kb = 0; kb < nkb; ++kb) {
                ref_rotate128(cur.data() + kb * 128, cur_bf16, s_ptrs[p] + kb * 128, rot.data());
                float amax = 0.0f;
                for (int j = 0; j < 128; ++j) {
                    amax = std::fmax(amax, std::fabs(ktq_half_to_float(rot[static_cast<size_t>(j)])));
                }
                const float inv = ref_a8_inv(amax);
                const float sc  = ref_a8_scale(amax);
                if (form == KTQI_AQ_FORM_XB) {
                    uint8_t* pb = out_row + p * xbp;
                    int32_t sum_h[2] = { 0, 0 };
                    for (int j = 0; j < 128; ++j) {
                        const int8_t q = ref_a8_q(ktq_half_to_float(rot[static_cast<size_t>(j)]), inv);
                        const uint32_t rep = static_cast<uint32_t>(static_cast<uint8_t>(q)) * 0x01010101u;
                        std::memcpy(pb + (kb * 128 + j) * 4, &rep, 4);
                        sum_h[(j >> 2) & 1] += static_cast<int32_t>(q);
                    }
                    const int32_t b0 = 126 * sum_h[0], b1 = 126 * sum_h[1];
                    std::memcpy(pb + 4 * K + kb * 4, &sc, 4);
                    std::memcpy(pb + 4 * K + 4 * nkb + (2 * kb + 0) * 4, &b0, 4);
                    std::memcpy(pb + 4 * K + 4 * nkb + (2 * kb + 1) * 4, &b1, 4);
                } else {
                    uint8_t* qdst = out_row + p * K + kb * 128;
                    for (int j = 0; j < 128; ++j) {
                        qdst[j] = static_cast<uint8_t>(ref_a8_q(ktq_half_to_float(rot[static_cast<size_t>(j)]), inv));
                    }
                    std::memcpy(out_row + planes * K + (p * nkb + kb) * 4, &sc, 4);
                }
            }
        }
    }
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

/* ================================================================== ktqi_nt_prep */

extern "C" int ref_ktqi_nt_prep_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, K = 0;
    int planes = 0;
    if (ktqi_prep_parse(p, n_p, &M, &K, &planes) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_PREP_N_OPD || !out) return RAD_E_SHAPE;
    if (operand == KTQI_PREP_X) {
        const int64_t s[2] = { M, K };
        fill_desc(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
    } else if (operand == KTQI_PREP_OUT) {
        const int64_t s[2] = { M, ktqi_prep_row_elems(K, planes) };
        fill_desc(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
    } else {
        const int64_t s[1] = { K };
        fill_desc(out, RAD_F16, 1, s, RAD_FILL_NORMAL);
        if (operand - KTQI_PREP_S0 >= planes) out->flags = RAD_OPD_F_ABSENT;
    }
    return RAD_OK;
}

extern "C" int ref_ktqi_nt_prep(const RadArgs* a, RadStream) {
    if (!a || a->n_t < KTQI_PREP_N_OPD) return RAD_E_INVAL;
    int64_t M_param = 0, K = 0;
    int planes = 0;
    const int rc = ktqi_prep_parse(a->p, a->n_p, &M_param, &K, &planes);
    if (rc != RAD_OK) return rc;
    const RadTensor* tx = rad_arg_in(a, KTQI_PREP_X);
    const RadTensor* to = rad_arg_in(a, KTQI_PREP_OUT);
    if (!tx || !to || !tx->data || !to->data) return RAD_E_INVAL;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (to->dtype != RAD_F16) return RAD_E_DTYPE;
    const int64_t xw = flat_width(tx), T = tx->shape[0];
    const int64_t need_elems = ktqi_prep_row_elems(K, planes);
    if (xw < K || T < 1 || to->rank != 2 || to->shape[0] < T || to->shape[1] < need_elems ||
        to->stride[0] < to->shape[1] || to->stride[0] % 8 != 0 || to->stride[1] != 1)
        return RAD_E_SHAPE;

    const uint16_t* s_ptrs[KTQI_PREP_MAX_PLANES] = {};
    for (int p = 0; p < planes; ++p) {
        const RadTensor* sv = rad_arg_in(a, KTQI_PREP_S0 + p);
        if (!sv || !sv->data || sv->dtype != RAD_F16 || rad_tensor_numel(sv) != K) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(sv)) return RAD_E_STRIDE;
        s_ptrs[p] = static_cast<const uint16_t*>(sv->data);
    }

    const bool x_bf16 = (tx->dtype == RAD_BF16);
    const int64_t nkb = K / 128;
    for (int64_t row = 0; row < T; ++row) {
        const uint16_t* xr = static_cast<const uint16_t*>(tx->data) + row * tx->stride[0];
        uint16_t*       od = static_cast<uint16_t*>(to->data) + row * to->stride[0];
        for (int p = 0; p < planes; ++p) {
            for (int64_t kb = 0; kb < nkb; ++kb) {
                ref_rotate128(xr + kb * 128, x_bf16, s_ptrs[p] + kb * 128, od + p * K + kb * 128);
            }
        }
    }
    return RAD_OK;
}

/* ================================================================== ktqi_rerank */

extern "C" int ref_ktqi_rerank_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiGeom g;
    if (ktqi_geom_parse(p, n_p, &g) != RAD_OK || !rad_param_find(p, n_p, "R") || !out)
        return RAD_E_UNSUPPORTED;
    const int64_t M    = rad_param_getdim(p, n_p, "M", 0);
    const int64_t R    = rad_param_geti(p, n_p, "R", 0);
    const int64_t voff = rad_param_geti(p, n_p, "vocab_off", 0);
    if (M < 1 || R < 1 || R > KTQI_RERANK_MAX_R || voff < 0 || voff > INT32_MAX || g.act.kind != KTQ_ACT_F16)
        return RAD_E_UNSUPPORTED;
    const int64_t s_x[2]   = { M, g.K };
    const int64_t s_rec[2] = { g.N / 16, ktqi_row_words(g.K, g.m) };
    const int64_t s_suh[1] = { g.K };
    const int64_t s_svh[1] = { g.N };
    const int64_t s_mr[2]  = { M, R };
    const int64_t s_pr[3]  = { M, R, 2 };
    switch (operand) {
        case KTQI_RR_X:      fill_desc(out, RAD_BF16, 2, s_x, RAD_FILL_NORMAL); break;
        case KTQI_RR_RECORD: fill_desc(out, RAD_U32,  2, s_rec, RAD_FILL_INDEX);
                             out->idx_max = (int64_t)1 << 32; break;
        case KTQI_RR_SUH:    fill_desc(out, RAD_F16,  1, s_suh, RAD_FILL_NORMAL); break;
        case KTQI_RR_SVH:    fill_desc(out, RAD_F16,  1, s_svh, RAD_FILL_NORMAL); break;
        case KTQI_RR_IDX_IN: fill_desc(out, RAD_I32,  2, s_mr, RAD_FILL_INDEX);
                             out->idx_max = voff + g.N; out->flags = RAD_OPD_F_IDX_UNIQUE; break;
        case KTQI_RR_IDX:    fill_desc(out, RAD_I32,  2, s_mr, RAD_FILL_INDEX);
                             out->idx_max = voff + g.N; break;
        case KTQI_RR_VAL:    fill_desc(out, RAD_F32,  2, s_mr, RAD_FILL_NORMAL); break;
        case KTQI_RR_PAIRS:  fill_desc(out, RAD_F32,  3, s_pr, RAD_FILL_NORMAL); break;
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

extern "C" int ref_ktqi_rerank(const RadArgs* a, RadStream) {
    if (!a || a->n_t < KTQI_RR_PAIRS) return RAD_E_INVAL;
    KtqiGeom g;
    int rc = ktqi_geom_parse(a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (!rad_param_find(a->p, a->n_p, "R")) return RAD_E_SCHEMA;
    const int64_t Mx   = rad_param_getdim(a->p, a->n_p, "M", 0);
    const int64_t R    = rad_param_geti(a->p, a->n_p, "R", 0);
    const int64_t voff = rad_param_geti(a->p, a->n_p, "vocab_off", 0);
    if (Mx < 1 || R < 1 || R > KTQI_RERANK_MAX_R || voff < 0 || voff > INT32_MAX) return RAD_E_SHAPE;
    if (g.act.kind != KTQ_ACT_F16) return RAD_E_DTYPE;

    const RadTensor* tx  = rad_arg_in(a, KTQI_RR_X);
    const RadTensor* tr  = rad_arg_in(a, KTQI_RR_RECORD);
    const RadTensor* tsu = rad_arg_in(a, KTQI_RR_SUH);
    const RadTensor* tsv = rad_arg_in(a, KTQI_RR_SVH);
    const RadTensor* tin = rad_arg_in(a, KTQI_RR_IDX_IN);
    const RadTensor* tix = rad_arg_in(a, KTQI_RR_IDX);
    const RadTensor* tva = rad_arg_in(a, KTQI_RR_VAL);
    const RadTensor* tpr = a->n_t > KTQI_RR_PAIRS ? rad_arg_in(a, KTQI_RR_PAIRS) : nullptr;
    if (!tx || !tr || !tsu || !tsv || !tin || !tix || !tva) return RAD_E_INVAL;
    if (!tx->data || !tr->data || !tsu->data || !tsv->data || !tin->data || !tix->data || !tva->data)
        return RAD_E_INVAL;
    if (tx->dtype != RAD_BF16 && tx->dtype != RAD_F16) return RAD_E_DTYPE;
    if (tin->dtype != RAD_I32 || tix->dtype != RAD_I32 || tva->dtype != RAD_F32) return RAD_E_DTYPE;
    if (tsu->dtype != RAD_F16 || tsv->dtype != RAD_F16) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(tr) || !rad_tensor_is_contiguous(tsu) || !rad_tensor_is_contiguous(tsv))
        return RAD_E_STRIDE;
    if (rad_tensor_numel(tsu) != g.K || rad_tensor_numel(tsv) != g.N) return RAD_E_SHAPE;

    const bool rec_canonical = (tr->dtype == RAD_U32 || tr->dtype == kRefKtqiDtRowsR16);
    const bool rec_kmajor    = (tr->dtype == KTQI_DT_TILES || tr->dtype == KTQI_DT_TILES_R16);
    if (!rec_canonical && !rec_kmajor) return RAD_E_DTYPE;
    const int r16 = (tr->dtype == KTQI_DT_TILES_R16 || tr->dtype == kRefKtqiDtRowsR16) ? 1 : 0;
    const int64_t rwords = ktqi_row_words(g.K, g.m);
    if (tr->rank != 2 || tr->shape[0] != g.N / 16 || tr->shape[1] != rwords) return RAD_E_SHAPE;

    const int64_t M = tx->shape[0];
    if (M < 0 || M > Mx) return RAD_E_SHAPE;
    const int64_t xp = pitch2(tx, M, g.K);
    const int64_t ip = pitch2(tin, M, R);
    const int64_t dp = pitch2(tix, M, R);
    const int64_t vp = pitch2(tva, M, R);
    if (xp < 0 || ip < 0 || dp < 0 || vp < 0) return RAD_E_STRIDE;
    if (tix->data == tin->data && ip != dp) return RAD_E_STRIDE;
    if (tpr && tpr->data) {
        int64_t mr2 = 0;
        if (tpr->dtype != RAD_F32 || !mul_ok(M, R * 2, &mr2) || rad_tensor_numel(tpr) < mr2)
            return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(tpr)) return RAD_E_STRIDE;
    }
    if (M == 0) return RAD_OK;

    const int W = g.m / 2;
    const int64_t nt = g.N / 16;
    const int64_t kt = g.K / 16;
    const uint32_t* rec_ptr = static_cast<const uint32_t*>(tr->data);
    const float s4   = 4.0f * ktq_half_to_float(0x1EEE);
    const float step = ktq_half_to_float(0x26EE);
    const bool x_bf16 = (tx->dtype == RAD_BF16);
    const uint16_t* suh = static_cast<const uint16_t*>(tsu->data);
    const uint16_t* svh = static_cast<const uint16_t*>(tsv->data);

    int tr_pos[256], tc_pos[256];
    for (int p = 0; p < 256; ++p) ktq_pos_to_tile(p, &tr_pos[p], &tc_pos[p]);

    try {
    std::vector<uint16_t> xr(static_cast<size_t>(g.K));
    std::vector<float>    xf(static_cast<size_t>(g.K));
    std::vector<int32_t>  id(static_cast<size_t>(R));
    std::vector<float>    sc(static_cast<size_t>(R));
    std::vector<uint8_t>  ok(static_cast<size_t>(R));

    for (int64_t mi = 0; mi < M; ++mi) {
        const uint16_t* xrow = static_cast<const uint16_t*>(tx->data) + mi * xp;
        for (int64_t kb = 0; kb < g.K / 128; ++kb) {
            ref_rotate128(xrow + kb * 128, x_bf16, suh + kb * 128, xr.data() + kb * 128);
        }
        for (int64_t k = 0; k < g.K; ++k) xf[static_cast<size_t>(k)] = ktq_half_to_float(xr[static_cast<size_t>(k)]);

        const int32_t* in_row = static_cast<const int32_t*>(tin->data) + mi * ip;
        for (int64_t r = 0; r < R; ++r) {
            const int64_t gid = in_row[r];
            const bool valid  = (gid >= 0 && gid >= voff && (gid - voff) < g.N);
            const int64_t local = valid ? (gid - voff) : -1;
            id[static_cast<size_t>(r)] = static_cast<int32_t>(gid);
            ok[static_cast<size_t>(r)] = valid ? 1 : 0;
            sc[static_cast<size_t>(r)] = -INFINITY;
            if (!valid) continue;

            const int64_t s = ktqi_rerank_row(local, g.N, r16);
            const int64_t b = s / 128;
            const int     j = static_cast<int>(s % 128);
            float z[128];
            for (int st = 0; st < 8; ++st) {
                const int64_t tn = b * 8 + st;
                float A[2][16];
                for (int hf = 0; hf < 2; ++hf) {
                    for (int ct = 0; ct < 16; ++ct) A[hf][ct] = 0.0f;
                    for (int64_t cc = 0; cc < g.K / 128; ++cc) {
                        for (int tq = 0; tq < 4; ++tq) {
                            const int64_t tk = 8 * cc + 4 * hf + tq;
                            uint16_t v16[256];
                            float v[16][16];
                            const int64_t tile_idx = rec_kmajor ? (tk * nt + tn) : (tn * kt + tk);
                            ktqi_decode_tile(rec_ptr + tile_idx * W, g.m, g.cb, v16, nullptr);
                            for (int p = 0; p < 256; ++p) {
                                const float f = ktq_half_to_float(v16[p]);
                                v[tr_pos[p]][tc_pos[p]] = std::rintf(f / s4);
                            }
                            for (int ct = 0; ct < 16; ++ct) {
                                for (int rt = 0; rt < 16; ++rt) {
                                    A[hf][ct] = std::fmaf(v[rt][ct], xf[static_cast<size_t>(16 * tk + rt)], A[hf][ct]);
                                }
                            }
                        }
                    }
                }
                for (int ct = 0; ct < 16; ++ct) {
                    z[16 * st + ct] = (A[0][ct] + A[1][ct]) * step;
                }
            }
            for (int w = 64, h = 1; w >= 1; w >>= 1, h <<= 1) {
                for (int i = 0; i < w; ++i) {
                    z[i] = (j & h) ? (z[2 * i] - z[2 * i + 1]) : (z[2 * i] + z[2 * i + 1]);
                }
            }
            sc[static_cast<size_t>(r)] = (z[0] * kRS) * ktq_half_to_float(svh[s]);
        }

        /* Write sorted output (in-place idx == idx_in safe: id/ok/sc were already copied). */
        int32_t* idx_out = static_cast<int32_t*>(tix->data) + mi * dp;
        float*   val_out = static_cast<float*>(tva->data)   + mi * vp;
        float*   pr_out  = (tpr && tpr->data) ? (static_cast<float*>(tpr->data) + mi * R * 2) : nullptr;
        int64_t nv = 0;
        for (int64_t c = 0; c < R; ++c) nv += ok[static_cast<size_t>(c)];
        for (int64_t c = 0; c < R; ++c) {
            if (!ok[static_cast<size_t>(c)]) continue;
            int64_t rank = 0;
            for (int64_t d = 0; d < R; ++d) {
                if (d != c && ok[static_cast<size_t>(d)] &&
                    better_cand(sc[static_cast<size_t>(d)], id[static_cast<size_t>(d)], d,
                                sc[static_cast<size_t>(c)], id[static_cast<size_t>(c)], c)) {
                    ++rank;
                }
            }
            idx_out[rank] = id[static_cast<size_t>(c)];
            val_out[rank] = sc[static_cast<size_t>(c)];
            if (pr_out) {
                std::memcpy(&pr_out[rank * 2], &id[static_cast<size_t>(c)], 4);
                pr_out[rank * 2 + 1] = sc[static_cast<size_t>(c)];
            }
        }
        for (int64_t o = nv; o < R; ++o) {
            const int32_t pad = -1;
            idx_out[o] = pad;
            val_out[o] = -INFINITY;
            if (pr_out) {
                std::memcpy(&pr_out[o * 2], &pad, 4);
                pr_out[o * 2 + 1] = -INFINITY;
            }
        }
    }
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}
#endif /* REF_HAVE_KTQI */
