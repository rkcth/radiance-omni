// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// Derived from turboderp/exllamav3 specification (MIT) and Dyluhn/radiance-exl3 (Apache-2.0).
/* ref_ktqi_moe.cpp -- CPU reference implementations (libref) for Phase 2 KTQ / EXL3 MoE &
 * Quantized Embedding ops:
 *   - moe_ktq_gate_up       (stacked suh/suh1, silu/gelu_tanh, limit clip, h_rot + dn_suh)
 *   - moe_ktq_down          (h_rot=0/1, bf16 out)
 *   - moe_ktq_up            (act=relu2, optional tanh clamp limit, h_rot + dn_suh)
 *   - moe_ktq_gate_up_mod4  (4-class width-sharded ETP gate_up)
 *   - moe_ktq_down_mod4     (4-class width-sharded ETP down)
 *   - moe_ktq_down_gather   (down + weighted gather + optional shared expert + HyperConn write)
 *   - embed_ktqi            (trellis token-embedding gather, natural & r16)
 *   - embed_tq              (affine fwht128 table-quantised token-embedding gather, 1..8 bits)
 *   - embed_lookup_packed   (per-row lossless canonical Huffman ktq_hpack host lookup)
 *
 * Compiled with -ffp-contract=off alongside ktq_decode.c + ktqi_decode.c + ktq_hpack.c.
 */
#include "ref_common.h"
#include "ref_ops.h"

#ifdef REF_HAVE_KTQI
#include "ktqi_abi.h"
#include "ktqi_moe_abi.h"
#include "ktqi_decode.h"
#include "ktq_decode.h"
#include "ktq_hpack.h"
#include "ktqi.h"
#include "rad_encoding.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {

inline bool mul_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a > 0 && b > INT64_MAX / a) return false;
    *out = a * b;
    return true;
}

inline float h2f(uint16_t h) { return ktq_half_to_float(h); }
inline uint16_t f2h(float f) { return ktq_half_from_double(static_cast<double>(f)); }

inline float bf2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline void desc_fill(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    std::memset(d, 0, sizeof(*d));
    d->dtype     = dt;
    d->rank      = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill      = fill;
    d->idx_const = -1;
}

/* xr = f16(had(f16(x * s))) over cols values: matches moe_ref.c prologue() bit-for-bit. */
void moe_prologue(const float* x, const uint16_t* s, int64_t cols, float* xr) {
    for (int64_t k = 0; k < cols; ++k) xr[k] = h2f(f2h(x[k] * h2f(s[k])));
    ktq_had128(xr, cols);
    for (int64_t k = 0; k < cols; ++k) xr[k] = h2f(f2h(xr[k]));
}

void moe_gemv(const float* xr, const float* what, int64_t rows, int64_t cols, float* acc) {
    for (int64_t n = 0; n < rows; ++n) {
        const float* w = what + n * cols;
        float s = 0.0f;
        for (int64_t k = 0; k < cols; ++k) s = s + xr[k] * w[k];
        acc[n] = s;
    }
}

inline float act_silu(float g) { return g * (1.0f / (1.0f + std::exp(-g))); }
inline float act_gelu_tanh(float g) {
    return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}
inline float clip_gate(float g, float limit) { return limit > 0.0f ? std::fmin(g, limit) : g; }
inline float clip_up(float u, float limit) { return limit > 0.0f ? std::fmin(std::fmax(u, -limit), limit) : u; }

void ref_tiles_to_rows(const uint32_t* tiles, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16, kt = cols / 16, W = m / 2;
    for (int64_t tn = 0; tn < nt; ++tn) {
        for (int64_t tk = 0; tk < kt; ++tk) {
            std::memcpy(out + (tn * kt + tk) * W, tiles + (tk * nt + tn) * W,
                        static_cast<size_t>(W) * sizeof(uint32_t));
        }
    }
}

const void* wtab_entry(const RadTensor* t, int64_t j) {
    if (t->stride[0] == 0) return static_cast<const void* const*>(t->data)[j];
    const int64_t elem_bytes = (t->dtype == RAD_U32 || t->dtype == KTQI_DT_TILES) ? 4 : 2;
    return static_cast<const uint8_t*>(t->data) + j * t->stride[0] * elem_bytes;
}

int check_contig_numel(const RadTensor* t, int64_t* out_numel) {
    if (!t || !t->data || t->rank > RAD_MAX_RANK) return RAD_E_SHAPE;
    int64_t n = 1;
    for (uint32_t r = 0; r < t->rank; ++r) {
        if (t->shape[r] < 0 || !mul_ok(n, t->shape[r], &n)) return RAD_E_SHAPE;
    }
    if (!rad_tensor_is_contiguous(t)) return RAD_E_STRIDE;
    if (out_numel) *out_numel = n;
    return RAD_OK;
}

int check_row2d_tensor(const RadTensor* t, int64_t elem_bytes,
                       int64_t* out_rows, int64_t* out_cols, int64_t* out_pitch) {
    if (!t || !t->data || t->rank < 2 || t->rank > RAD_MAX_RANK) return RAD_E_SHAPE;
    for (uint32_t r = 0; r < t->rank; ++r) {
        if (t->shape[r] < 0) return RAD_E_SHAPE;
    }
    if (t->stride[t->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t cols  = t->shape[t->rank - 1];
    const int64_t pitch = t->stride[t->rank - 2];
    if (pitch < cols) return RAD_E_STRIDE;
    int64_t rows = t->shape[t->rank - 2];
    int64_t exp_stride = pitch;
    for (int r = static_cast<int>(t->rank) - 3; r >= 0; --r) {
        if (!mul_ok(exp_stride, t->shape[r + 1], &exp_stride)) return RAD_E_SHAPE;
        if (t->shape[r] != 1 && t->stride[r] != exp_stride) return RAD_E_STRIDE;
        if (!mul_ok(rows, t->shape[r], &rows)) return RAD_E_SHAPE;
    }
    int64_t span = 0;
    if (!mul_ok(rows, pitch, &span) || !mul_ok(span, elem_bytes, &span)) return RAD_E_SHAPE;
    *out_rows = rows;
    *out_cols = cols;
    *out_pitch = pitch;
    return RAD_OK;
}

int check_moe_table(const RadTensor* t, int p, int64_t N, int64_t K, int64_t y_cols, int m, int64_t need) {
    if (!t || !t->data || t->rank < 2 || t->rank > RAD_MAX_RANK || t->shape[0] < need) return RAD_E_SHAPE;
    int64_t numel = 1, acc = 1;
    for (uint32_t r = 1; r < t->rank; ++r) {
        if (t->shape[r] < 0 || !mul_ok(numel, t->shape[r], &numel)) return RAD_E_SHAPE;
    }
    if (p == KTQI_MP_RECORD) {
        if (t->dtype != RAD_U32 && t->dtype != KTQI_DT_TILES) return RAD_E_DTYPE;
        if (t->rank != 3 || t->shape[1] != N / 16 || t->shape[2] != ktqi_row_words(K, m))
            return RAD_E_SHAPE;
    } else {
        if (t->dtype != RAD_F16) return RAD_E_DTYPE;
        const int64_t want = (p == KTQI_MP_SVH) ? N : (p == KTQI_MP_DN_SUH ? y_cols : K);
        if (numel != want) return RAD_E_SHAPE;
    }
    for (int r = static_cast<int>(t->rank) - 1; r >= 1; --r) {
        if (t->shape[r] != 1 && t->stride[r] != acc) return RAD_E_STRIDE;
        if (!mul_ok(acc, t->shape[r], &acc)) return RAD_E_SHAPE;
    }
    if (t->stride[0] == 0) {
        if (!rad_ptr_aligned(t->data, alignof(void*))) return RAD_E_ALIGN;
    } else {
        if (t->stride[0] < numel) return RAD_E_STRIDE;
        const int64_t elem_bytes = (p == KTQI_MP_RECORD) ? 4 : 2;
        int64_t sb = 0, span = 0;
        if (!mul_ok(t->stride[0], elem_bytes, &sb) || !mul_ok(need, sb, &span))
            return RAD_E_SHAPE;
    }
    for (int64_t j = 0; j < need; ++j) {
        const void* ep = wtab_entry(t, j);
        if (!ep || !rad_ptr_aligned(ep, p == KTQI_MP_RECORD ? 4 : 2)) return RAD_E_ALIGN;
    }
    return RAD_OK;
}

int moe_shape_impl(int op, const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    if (!at || ktqi_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= at->n_opd || !out) return RAD_E_SHAPE;
    int64_t T = 0;
    if (!mul_ok(g.M, g.top_k, &T)) return RAD_E_SHAPE;
    const bool gate_up = (op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4);
    const bool tok_in  = gate_up || (op == KTQI_MOE_UP);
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
        const int64_t s[2] = { g.M, (g.hc > 0 ? g.hc : 1) * g.y_cols };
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
        const int64_t Nc  = g.N_q[cls], Kc = g.K_q[cls], yc = gate_up ? Nc / 2 : Nc;
        if (pl == KTQI_MP_RECORD) {
            const int64_t s[3] = { ent, Nc / 16, ktqi_row_words(Kc, g.m) };
            desc_fill(out, RAD_U32, 3, s, RAD_FILL_INDEX);
            out->idx_max = static_cast<int64_t>(1) << 32;
        } else {
            const int64_t s[2] = { ent, pl == KTQI_MP_SVH ? Nc : (pl == KTQI_MP_DN_SUH ? yc : Kc) };
            desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL);
            if (pl == KTQI_MP_DN_SUH && !g.h_rot) out->flags = RAD_OPD_F_ABSENT;
        }
    } else {
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int moe_launch_impl(const RadArgs* a, int op) {
    if (!a) return RAD_E_INVAL;
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    if (!at) return RAD_E_INVAL;
    int rc = ktqi_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < at->n_opd) return RAD_E_INVAL;

    const RadTensor* x  = rad_arg_in(a, at->x);
    const RadTensor* y  = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    if (!x || !y || !ts || !to || !x->data || !y->data || !ts->data || !to->data)
        return RAD_E_INVAL;

    const bool gate_up = (op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4);
    const bool is_up   = (op == KTQI_MOE_UP);
    const bool mod4    = (op == KTQI_MOE_GATE_UP4 || op == KTQI_MOE_DOWN4);
    const bool tok_in  = gate_up || is_up;

    const RadTensor* tab[4][KTQI_MP_N] = {};
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 4; ++c) {
        const int64_t cls_ent = mod4 ? ktqi_moe_class_entries(g.n_expert, 4, c) : 0;
        for (int p = 0; p < KTQI_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : nullptr;
            if (at->plane[c][p] < 0 || p == KTQI_MP_DN_SUH) continue;
            if (mod4) {
                if (cls_ent > 0 && !tab[c][p]) return RAD_E_INVAL;
            } else {
                if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
                if (c == 1) {
                    ++n_want;
                    if (tab[c][p]) ++n_odd;
                }
            }
        }
    }
    if (!mod4 && n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = mod4 ? 4 : (n_odd ? 2 : 1);
    if (tok_in && g.h_rot) {
        for (int c = 0; c < n_class; ++c) {
            if (ktqi_moe_class_entries(g.n_expert, n_class, c) > 0 && !tab[c][KTQI_MP_DN_SUH])
                return RAD_E_INVAL;
        }
    }

    if (tok_in ? (x->dtype != RAD_F16 && x->dtype != RAD_BF16) : (x->dtype != RAD_F16))
        return RAD_E_DTYPE;
    if (y->dtype != (tok_in ? static_cast<uint32_t>(RAD_F16) : static_cast<uint32_t>(RAD_BF16)))
        return RAD_E_DTYPE;
    if (ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    int64_t ts_numel = 0, to_numel = 0;
    rc = check_contig_numel(ts, &ts_numel);
    if (rc != RAD_OK) return rc;
    rc = check_contig_numel(to, &to_numel);
    if (rc != RAD_OK) return rc;

    int64_t T = 0, ycols = 0, yp = 0;
    int64_t xrows = 0, xcols = 0, xp = 0;
    rc = check_row2d_tensor(y, 2, &T, &ycols, &yp);
    if (rc != RAD_OK) return rc;
    rc = check_row2d_tensor(x, 2, &xrows, &xcols, &xp);
    if (rc != RAD_OK) return rc;
    if (T < 1 || xrows < 1 || ycols != g.y_cols || xcols < g.K || xp < g.K || yp < g.y_cols)
        return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 2) || !rad_ptr_aligned(y->data, 2) ||
        !rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4))
        return RAD_E_ALIGN;
    if (ts_numel < T || to_numel < g.n_expert + 1) return RAD_E_SHAPE;
    if (!tok_in && xrows < T) return RAD_E_SHAPE;

    for (int c = 0; c < n_class; ++c) {
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, c);
        if (need == 0) continue;
        const int64_t Nc = g.N_q[c], Kc = g.K_q[c], yc = gate_up ? Nc / 2 : Nc;
        for (int p = 0; p < KTQI_MP_N; ++p) {
            if (!tab[c][p] || (p == KTQI_MP_DN_SUH && !g.h_rot)) continue;
            rc = check_moe_table(tab[c][p], p, Nc, Kc, yc, g.m, need);
            if (rc != RAD_OK) return rc;
        }
    }

    const int32_t* tok = static_cast<const int32_t*>(ts->data);
    const int32_t* off = static_cast<const int32_t*>(to->data);
    if (off[0] < 0 || off[g.n_expert] > T) return RAD_E_SHAPE;
    for (int64_t e = 0; e < g.n_expert; ++e) {
        if (off[e + 1] < off[e]) return RAD_E_SHAPE;
    }
    if (tok_in) {
        for (int64_t i = off[0]; i < off[g.n_expert]; ++i) {
            if (tok[i] >= 0 && tok[i] / g.top_k >= xrows) return RAD_E_SHAPE;
        }
    }

    int64_t what_elems = 0;
    if (!mul_ok(g.N, g.K, &what_elems)) return RAD_E_SHAPE;

    try {
        std::vector<float>    what(static_cast<size_t>(what_elems));
        std::vector<float>    xf(static_cast<size_t>(g.K));
        std::vector<float>    xr(static_cast<size_t>(g.K));
        std::vector<float>    acc(static_cast<size_t>(g.N));
        std::vector<float>    hv(static_cast<size_t>(g.y_cols));
        std::vector<uint32_t> rec_canon;

        /* Zero rows >= off[n_expert] or dropped slots inside [off[0], off[n_expert]). */
        for (int64_t i = off[0]; i < T; ++i) {
            if (i >= off[g.n_expert] || tok[i] < 0) {
                std::memset(static_cast<uint16_t*>(y->data) + i * yp, 0,
                            static_cast<size_t>(g.y_cols) * sizeof(uint16_t));
            }
        }

        for (int64_t e = 0; e < g.n_expert; ++e) {
            if (off[e + 1] == off[e]) continue;
            const int c = static_cast<int>(e % n_class);
            const int64_t j = e / n_class;
            const int64_t N = g.N_q[c], K = g.K_q[c], W = gate_up ? N / 2 : N;
            const RadTensor* rec_tab = tab[c][KTQI_MP_RECORD];
            const uint32_t* rec_ptr = static_cast<const uint32_t*>(wtab_entry(rec_tab, j));
            if (rec_tab->dtype == KTQI_DT_TILES) {
                int64_t nwords = 0;
                if (!mul_ok(N / 16, ktqi_row_words(K, g.m), &nwords)) return RAD_E_SHAPE;
                rec_canon.resize(static_cast<size_t>(nwords));
                ref_tiles_to_rows(rec_ptr, N, K, g.m, rec_canon.data());
                rec_ptr = rec_canon.data();
            }
            KtqiView v{};
            v.rows   = N;
            v.cols   = K;
            v.m      = g.m;
            v.cb     = g.cb;
            v.record = rec_ptr;
            v.suh    = static_cast<const uint16_t*>(wtab_entry(tab[c][KTQI_MP_SUH], j));
            v.svh    = static_cast<const uint16_t*>(wtab_entry(tab[c][KTQI_MP_SVH], j));
            const uint16_t* suh1 = gate_up ? static_cast<const uint16_t*>(wtab_entry(tab[c][KTQI_MP_SUH1], j)) : nullptr;
            const uint16_t* dn   = (tok_in && g.h_rot)
                                       ? static_cast<const uint16_t*>(wtab_entry(tab[c][KTQI_MP_DN_SUH], j))
                                       : nullptr;
            if (ktqi_decode_what_rows(&v, 0, N, what.data()) != 0) return RAD_E_INVAL;

            for (int64_t i = off[e]; i < off[e + 1]; ++i) {
                if (tok[i] < 0) continue;
                const uint16_t* xrow = static_cast<const uint16_t*>(x->data) +
                                       (tok_in ? (tok[i] / g.top_k) : i) * xp;
                for (int64_t k = 0; k < K; ++k) {
                    xf[static_cast<size_t>(k)] = (x->dtype == RAD_BF16) ? bf2f(xrow[k]) : h2f(xrow[k]);
                }
                uint16_t* out = static_cast<uint16_t*>(y->data) + i * yp;
                if (gate_up) {
                    for (int p = 0; p < 2; ++p) {
                        moe_prologue(xf.data(), p ? suh1 : v.suh, K, xr.data());
                        moe_gemv(xr.data(), what.data() + static_cast<size_t>(p) * W * K, W, K,
                                 acc.data() + p * W);
                        ktq_had128(acc.data() + p * W, W);
                        for (int64_t n = 0; n < W; ++n) {
                            acc[static_cast<size_t>(p * W + n)] *= h2f(v.svh[p * W + n]);
                        }
                    }
                    for (int64_t n = 0; n < W; ++n) {
                        const float gc = clip_gate(acc[static_cast<size_t>(n)], g.limit);
                        const float uc = clip_up(acc[static_cast<size_t>(W + n)], g.limit);
                        hv[static_cast<size_t>(n)] = h2f(f2h((g.glu ? act_gelu_tanh(gc) : act_silu(gc)) * uc));
                    }
                    if (dn) {
                        moe_prologue(hv.data(), dn, W, acc.data());
                        for (int64_t n = 0; n < W; ++n) out[n] = f2h(acc[static_cast<size_t>(n)]);
                    } else {
                        for (int64_t n = 0; n < W; ++n) out[n] = f2h(hv[static_cast<size_t>(n)]);
                    }
                    for (int64_t n = W; n < g.y_cols; ++n) out[n] = 0;
                } else if (is_up) {
                    moe_prologue(xf.data(), v.suh, K, xr.data());
                    moe_gemv(xr.data(), what.data(), N, K, acc.data());
                    ktq_had128(acc.data(), N);
                    for (int64_t n = 0; n < W; ++n) {
                        const float v0 = acc[static_cast<size_t>(n)] * h2f(v.svh[n]);
                        float rv = v0 > 0.0f ? v0 : 0.0f;
                        if (g.limit > 0.0f) {
                            const float tv = g.limit * std::tanh(rv / g.limit);
                            rv = bf2f(f2bf(tv));
                        }
                        hv[static_cast<size_t>(n)] = h2f(f2h(rv * rv));
                    }
                    if (dn) {
                        moe_prologue(hv.data(), dn, W, acc.data());
                        for (int64_t n = 0; n < W; ++n) out[n] = f2h(acc[static_cast<size_t>(n)]);
                    } else {
                        for (int64_t n = 0; n < W; ++n) out[n] = f2h(hv[static_cast<size_t>(n)]);
                    }
                } else {
                    if (g.h_rot) std::memcpy(xr.data(), xf.data(), static_cast<size_t>(K) * sizeof(float));
                    else         moe_prologue(xf.data(), v.suh, K, xr.data());
                    moe_gemv(xr.data(), what.data(), N, K, acc.data());
                    ktq_had128(acc.data(), N);
                    for (int64_t n = 0; n < N; ++n) out[n] = f2bf(acc[static_cast<size_t>(n)] * h2f(v.svh[n]));
                }
            }
        }
    } catch (const std::exception&) {
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

/* ================================================================== embed_tq / embed_ktqi / embed_lookup_packed schemas */

const RadParamSpec kEmbedTqParams[] = {
    { "M",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",  RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab", RAD_P_INT, RAD_REQUIRED, 0 },
    { "bits",    RAD_P_INT, RAD_REQUIRED, 0 },
};
const RadOperandSpec kEmbedTqOperands[] = {
    { "tokens", RAD_OPD_IN,     0 },
    { "codes",  RAD_OPD_WEIGHT, 0 },
    { "scale",  RAD_OPD_WEIGHT, 0 },
    { "table",  RAD_OPD_WEIGHT, 0 },
    { "x",      RAD_OPD_OUT,    0 },
};
const RadOpSchema kEmbedTqSchema = {
    "embed_tq", kEmbedTqParams, 4, kEmbedTqOperands, 5,
    "x[m] = bf16(H128 (table[codes[id]] * scale[id])) per 128 columns of row id = tokens[m]: the token "
    "embedding gathered from a codebook-quantised, fwht128-rotated table (rtn table= group=128 scale=bf16 "
    "transform=fwht128), decoded in the core's own order; an id outside [0, n_vocab) writes a zero row.",
};

const RadParamSpec kEmbedKtqiParams[] = {
    { "M",        RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",   RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab",  RAD_P_INT, RAD_REQUIRED, 0 },
    { "m",        RAD_P_INT, RAD_REQUIRED, 0 },
    { "codebook", RAD_P_STR, RAD_REQUIRED, 0 },
    { "r16",      RAD_P_INT, RAD_REQUIRED, 0 },
};
const RadOperandSpec kEmbedKtqiOperands[] = {
    { "tokens", RAD_OPD_IN,     0 },
    { "record", RAD_OPD_WEIGHT, 0 },
    { "suh",    RAD_OPD_WEIGHT, 0 },
    { "svh",    RAD_OPD_WEIGHT, 0 },
    { "x",      RAD_OPD_OUT,    0 },
};
const RadOpSchema kEmbedKtqiSchema = {
    "embed_ktqi", kEmbedKtqiParams, 6, kEmbedKtqiOperands, 5,
    "x[m] = row tokens[m] of an ktqi (trellis) token table, decoded from the stored record, suh and svh: the 128 "
    "trellis rows of the token's output-Hadamard block folded with its signs, rotated over 128 columns, x 2^-7 x suh x "
    "svh, one bf16 rounding (embed_ktqi.h); an id outside [0, n_vocab) writes a zero row.",
};

const RadParamSpec kEmbedPackedParams[] = {
    { "M",            RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab",      RAD_P_INT, RAD_REQUIRED, 0 },
    { "group",        RAD_P_INT, RAD_OPTIONAL, 0 },
    { "mult",         RAD_P_F64, RAD_OPTIONAL, 0 },
    { "dtype",        RAD_P_STR, RAD_OPTIONAL, 0 },
    { "vocab_offset", RAD_P_INT, RAD_OPTIONAL, 0 },
};
const RadOperandSpec kEmbedPackedOperands[] = {
    { "tokens",  RAD_OPD_IN,     0 },
    { "header",  RAD_OPD_WEIGHT, 0 },
    { "offsets", RAD_OPD_WEIGHT, 0 },
    { "stream",  RAD_OPD_WEIGHT, 0 },
    { "scale",   RAD_OPD_WEIGHT, 1 },
    { "x",       RAD_OPD_OUT,    0 },
};
const RadOpSchema kEmbedPackedSchema = {
    "embed_lookup_packed", kEmbedPackedParams, 7, kEmbedPackedOperands, 6,
    "Host gather from a per-row lossless Huffman packed table (scheme ktq_hpack: header, uint64 "
    "offsets, packed bitstream, optional scale). Supports symmetric int8, FP8 E4M3, and bit-exact "
    "BF16 payloads; negative token id writes a zero row, id >= n_vocab fails with RAD_E_INVAL.",
};

const uint32_t kCodeDt[9] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };

struct RefLutCacheEntry {
    const uint8_t* ptr = nullptr;
    uint32_t       crc = 0;
    uint8_t        hdr_copy[KTQ_HPACK_HEADER_BYTES] = {};
    std::shared_ptr<KtqHpackDecLut> lut;
};
constexpr size_t kRefLutCap = 32;
std::mutex g_ref_lut_mu;
RefLutCacheEntry g_ref_lut_cache[kRefLutCap];
size_t g_ref_lut_next = 0;

int ref_get_hpack_lut(const uint8_t* hdr_bytes, std::shared_ptr<KtqHpackDecLut>* out) {
    const uint32_t crc = static_cast<uint32_t>(hdr_bytes[572]) |
                         (static_cast<uint32_t>(hdr_bytes[573]) << 8) |
                         (static_cast<uint32_t>(hdr_bytes[574]) << 16) |
                         (static_cast<uint32_t>(hdr_bytes[575]) << 24);
    {
        std::lock_guard<std::mutex> lk(g_ref_lut_mu);
        for (size_t i = 0; i < kRefLutCap; ++i) {
            if (g_ref_lut_cache[i].ptr == hdr_bytes && g_ref_lut_cache[i].crc == crc &&
                g_ref_lut_cache[i].lut &&
                std::memcmp(g_ref_lut_cache[i].hdr_copy, hdr_bytes, KTQ_HPACK_HEADER_BYTES) == 0) {
                *out = g_ref_lut_cache[i].lut;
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
        std::lock_guard<std::mutex> lk(g_ref_lut_mu);
        RefLutCacheEntry& slot = g_ref_lut_cache[g_ref_lut_next % kRefLutCap];
        slot.ptr = hdr_bytes;
        slot.crc = h.crc32;
        std::memcpy(slot.hdr_copy, hdr_bytes, KTQ_HPACK_HEADER_BYTES);
        slot.lut = dec;
        g_ref_lut_next = (g_ref_lut_next + 1) % kRefLutCap;
    }
    *out = std::move(dec);
    return RAD_OK;
}

inline int64_t read_tok_i32_i64(const RadTensor* tk, int64_t idx) {
    if (tk->dtype == RAD_I32) return static_cast<int64_t>(static_cast<const int32_t*>(tk->data)[idx]);
    if (tk->dtype == RAD_I64) return static_cast<const int64_t*>(tk->data)[idx];
    return -1;
}

}  /* namespace */

extern "C" {

const RadOpSchema* ref_embed_tq_schema(void)     { return &kEmbedTqSchema; }
const RadOpSchema* ref_embed_ktqi_schema(void)   { return &kEmbedKtqiSchema; }
const RadOpSchema* ref_embed_packed_schema(void) { return &kEmbedPackedSchema; }

/* ================================================================== MoE entry points */

int ref_moe_ktq_gate_up_shape(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    return moe_shape_impl(KTQI_MOE_GATE_UP, p, n_p, opd, out);
}
int ref_moe_ktq_down_shape(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    return moe_shape_impl(KTQI_MOE_DOWN, p, n_p, opd, out);
}
int ref_moe_ktq_up_shape(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    return moe_shape_impl(KTQI_MOE_UP, p, n_p, opd, out);
}
int ref_moe_ktq_gate_up_mod4_shape(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    return moe_shape_impl(KTQI_MOE_GATE_UP4, p, n_p, opd, out);
}
int ref_moe_ktq_down_mod4_shape(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    return moe_shape_impl(KTQI_MOE_DOWN4, p, n_p, opd, out);
}
int ref_moe_ktq_down_gather_shape(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    return moe_shape_impl(KTQI_MOE_DOWN_GATHER, p, n_p, opd, out);
}

int ref_moe_ktq_gate_up(const RadArgs* a, RadStream)      { return moe_launch_impl(a, KTQI_MOE_GATE_UP); }
int ref_moe_ktq_down(const RadArgs* a, RadStream)         { return moe_launch_impl(a, KTQI_MOE_DOWN); }
int ref_moe_ktq_up(const RadArgs* a, RadStream)           { return moe_launch_impl(a, KTQI_MOE_UP); }
int ref_moe_ktq_gate_up_mod4(const RadArgs* a, RadStream) { return moe_launch_impl(a, KTQI_MOE_GATE_UP4); }
int ref_moe_ktq_down_mod4(const RadArgs* a, RadStream)    { return moe_launch_impl(a, KTQI_MOE_DOWN4); }

int ref_moe_ktq_down_gather(const RadArgs* a, RadStream) {
    if (!a) return RAD_E_INVAL;
    KtqiMoeGeom g;
    const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
    int rc = ktqi_moe_geom_parse(KTQI_MOE_DOWN_GATHER, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < KTQI_DNG_EW + 1) return RAD_E_INVAL;

    const RadTensor* x   = rad_arg_in(a, KTQI_DNG_H);
    const RadTensor* ts  = rad_arg_in(a, KTQI_DNG_SORTED);
    const RadTensor* to  = rad_arg_in(a, KTQI_DNG_OFFSET);
    const RadTensor* ew  = rad_arg_in(a, KTQI_DNG_EW);
    const RadTensor* y   = a->n_t > KTQI_DNG_Y    ? rad_arg_in(a, KTQI_DNG_Y)    : nullptr;
    const RadTensor* sh  = a->n_t > KTQI_DNG_SH   ? rad_arg_in(a, KTQI_DNG_SH)   : nullptr;
    const RadTensor* sg  = a->n_t > KTQI_DNG_SG   ? rad_arg_in(a, KTQI_DNG_SG)   : nullptr;
    const RadTensor* inj = a->n_t > KTQI_DNG_INJ  ? rad_arg_in(a, KTQI_DNG_INJ)  : nullptr;
    const RadTensor* hch = a->n_t > KTQI_DNG_HC_H ? rad_arg_in(a, KTQI_DNG_HC_H) : nullptr;
    if (!x || !ts || !to || !ew || !x->data || !ts->data || !to->data || !ew->data)
        return RAD_E_INVAL;
    if (!y && !(g.hc > 0 && inj && hch)) return RAD_E_INVAL;
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    if (g.hc > 0 && (!inj || !hch)) return RAD_E_INVAL;
    if (g.hc == 0 && (inj || hch)) return RAD_E_INVAL;

    const RadTensor* tab[2][KTQI_MP_N] = {};
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < KTQI_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : nullptr;
            if (at->plane[c][p] < 0 || p == KTQI_MP_DN_SUH) continue;
            if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
            if (c == 1) {
                ++n_want;
                if (tab[c][p]) ++n_odd;
            }
        }
    }
    if (n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = n_odd ? 2 : 1;

    if (x->dtype != RAD_F16 || ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (ew->dtype != RAD_F32 && ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (y && (!y->data || y->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (sh && (!sh->data || !sg->data || sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (inj && (!inj->data || !hch->data || inj->dtype != RAD_BF16 || hch->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    int64_t ts_numel = 0, to_numel = 0;
    rc = check_contig_numel(ts, &ts_numel);
    if (rc != RAD_OK) return rc;
    rc = check_contig_numel(to, &to_numel);
    if (rc != RAD_OK) return rc;

    const int64_t ew_eb = (ew->dtype == RAD_F32) ? 4 : 2;
    int64_t M = 0, ew_cols = 0, ewp = 0;
    int64_t xrows = 0, xcols = 0, xp = 0;
    rc = check_row2d_tensor(ew, ew_eb, &M, &ew_cols, &ewp);
    if (rc != RAD_OK) return rc;
    rc = check_row2d_tensor(x, 2, &xrows, &xcols, &xp);
    if (rc != RAD_OK) return rc;
    int64_t T = 0;
    if (M < 1 || !mul_ok(M, g.top_k, &T)) return RAD_E_SHAPE;
    if (xrows < T || xcols < g.K || ew_cols < g.top_k) return RAD_E_SHAPE;
    if (xp < g.K || ewp < g.top_k) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(x->data, 2) || !rad_ptr_aligned(ts->data, 4) ||
        !rad_ptr_aligned(to->data, 4) || !rad_ptr_aligned(ew->data, ew_eb))
        return RAD_E_ALIGN;
    if (ts_numel < T || to_numel < g.n_expert + 1) return RAD_E_SHAPE;

    int64_t yp = 0, shp = 0, sgp = 0, injp = 0, hcp = 0;
    if (y) {
        int64_t yrows = 0, ycols = 0;
        rc = check_row2d_tensor(y, 2, &yrows, &ycols, &yp);
        if (rc != RAD_OK) return rc;
        if (yrows < M || ycols != g.y_cols) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(y->data, 2)) return RAD_E_ALIGN;
    }
    if (sh) {
        int64_t sh_rows = 0, sh_cols = 0;
        rc = check_row2d_tensor(sh, 2, &sh_rows, &sh_cols, &shp);
        if (rc != RAD_OK) return rc;
        if (sh_rows < M || sh_cols != g.y_cols) return RAD_E_SHAPE;
        int64_t sg_rows = 0, sg_cols = 0;
        if (sg->rank == 1) {
            if (sg->shape[0] < M) return RAD_E_SHAPE;
            if (sg->stride[0] != 1) return RAD_E_STRIDE;
            int64_t sg_span = 0;
            if (!mul_ok(sg->shape[0], 2, &sg_span)) return RAD_E_SHAPE;
            sg_rows = sg->shape[0];
            sgp = 1;
        } else {
            rc = check_row2d_tensor(sg, 2, &sg_rows, &sg_cols, &sgp);
            if (rc != RAD_OK) return rc;
            if (sg_rows < M || sg_cols < 1 || sgp < 1) return RAD_E_SHAPE;
        }
        if (!rad_ptr_aligned(sh->data, 2) || !rad_ptr_aligned(sg->data, 2)) return RAD_E_ALIGN;
    }
    if (inj) {
        if (g.hc > 8) return RAD_E_SHAPE;
        int64_t hc_cols = 0;
        if (!mul_ok(static_cast<int64_t>(g.hc), g.y_cols, &hc_cols)) return RAD_E_SHAPE;
        int64_t inj_rows = 0, inj_cols = 0, hc_rows = 0, hc_c = 0;
        rc = check_row2d_tensor(inj, 2, &inj_rows, &inj_cols, &injp);
        if (rc != RAD_OK) return rc;
        rc = check_row2d_tensor(hch, 2, &hc_rows, &hc_c, &hcp);
        if (rc != RAD_OK) return rc;
        if (inj_rows < M || inj_cols < g.hc || hc_rows < M || hc_c != hc_cols) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(inj->data, 2) || !rad_ptr_aligned(hch->data, 2)) return RAD_E_ALIGN;
    }

    for (int c = 0; c < n_class; ++c) {
        const int64_t need = ktqi_moe_class_entries(g.n_expert, n_class, c);
        if (need == 0) continue;
        for (int p = 0; p < KTQI_MP_N; ++p) {
            if (!tab[c][p] || p == KTQI_MP_DN_SUH) continue;
            rc = check_moe_table(tab[c][p], p, g.N, g.K, g.y_cols, g.m, need);
            if (rc != RAD_OK) return rc;
        }
    }

    const int32_t* tok = static_cast<const int32_t*>(ts->data);
    const int32_t* off = static_cast<const int32_t*>(to->data);
    if (off[0] < 0 || off[g.n_expert] > T) return RAD_E_SHAPE;
    for (int64_t e = 0; e < g.n_expert; ++e) {
        if (off[e + 1] < off[e]) return RAD_E_SHAPE;
    }
    for (int64_t i = off[0]; i < off[g.n_expert]; ++i) {
        if (tok[i] >= 0 && tok[i] >= T) return RAD_E_SHAPE;
    }

    int64_t what_elems = 0, out_elems = 0;
    if (!mul_ok(g.N, g.K, &what_elems) || !mul_ok(M, g.y_cols, &out_elems)) return RAD_E_SHAPE;

    try {
        std::vector<double>   sum_buf(static_cast<size_t>(out_elems), 0.0);
        std::vector<float>    what(static_cast<size_t>(what_elems));
        std::vector<float>    xf(static_cast<size_t>(g.K));
        std::vector<float>    xr(static_cast<size_t>(g.K));
        std::vector<float>    acc(static_cast<size_t>(g.N));
        std::vector<uint32_t> rec_canon;

        for (int64_t e = 0; e < g.n_expert; ++e) {
            if (off[e + 1] == off[e]) continue;
            const int c = static_cast<int>(e % n_class);
            const int64_t j = e / n_class;
            const RadTensor* rec_tab = tab[c][KTQI_MP_RECORD];
            const uint32_t* rec_ptr = static_cast<const uint32_t*>(wtab_entry(rec_tab, j));
            if (rec_tab->dtype == KTQI_DT_TILES) {
                int64_t nwords = 0;
                if (!mul_ok(g.N / 16, ktqi_row_words(g.K, g.m), &nwords)) return RAD_E_SHAPE;
                rec_canon.resize(static_cast<size_t>(nwords));
                ref_tiles_to_rows(rec_ptr, g.N, g.K, g.m, rec_canon.data());
                rec_ptr = rec_canon.data();
            }
            KtqiView v{};
            v.rows   = g.N;
            v.cols   = g.K;
            v.m      = g.m;
            v.cb     = g.cb;
            v.record = rec_ptr;
            v.suh    = static_cast<const uint16_t*>(wtab_entry(tab[c][KTQI_MP_SUH], j));
            v.svh    = static_cast<const uint16_t*>(wtab_entry(tab[c][KTQI_MP_SVH], j));
            if (ktqi_decode_what_rows(&v, 0, g.N, what.data()) != 0) return RAD_E_INVAL;

            for (int64_t i = off[e]; i < off[e + 1]; ++i) {
                const int32_t slot = tok[i];
                if (slot < 0) continue;
                const int64_t t_idx = slot / g.top_k;
                const int64_t k_idx = slot % g.top_k;
                const float w_ew = (ew->dtype == RAD_F32)
                                       ? static_cast<const float*>(ew->data)[t_idx * ewp + k_idx]
                                       : bf2f(static_cast<const uint16_t*>(ew->data)[t_idx * ewp + k_idx]);

                const uint16_t* xrow = static_cast<const uint16_t*>(x->data) + i * xp;
                for (int64_t k = 0; k < g.K; ++k) xf[static_cast<size_t>(k)] = h2f(xrow[k]);
                if (g.h_rot) std::memcpy(xr.data(), xf.data(), static_cast<size_t>(g.K) * sizeof(float));
                else         moe_prologue(xf.data(), v.suh, g.K, xr.data());
                moe_gemv(xr.data(), what.data(), g.N, g.K, acc.data());
                ktq_had128(acc.data(), g.N);

                double* dst = sum_buf.data() + t_idx * g.y_cols;
                for (int64_t n = 0; n < g.y_cols; ++n) {
                    const float val = (acc[static_cast<size_t>(n)] * w_ew) * h2f(v.svh[n]);
                    dst[n] += static_cast<double>(val);
                }
            }
        }

        for (int64_t m = 0; m < M; ++m) {
            float gate = 0.0f;
            const uint16_t* sh_row = nullptr;
            if (sh && sg) {
                sh_row = static_cast<const uint16_t*>(sh->data) + m * shp;
                const float g0 = bf2f(static_cast<const uint16_t*>(sg->data)[m * sgp]);
                gate = g.sig ? (1.0f / (1.0f + std::exp(-g0))) : g0;
            }
            uint16_t* y_row  = y ? (static_cast<uint16_t*>(y->data) + m * yp) : nullptr;
            uint16_t* hc_row = (g.hc > 0 && inj && hch) ? (static_cast<uint16_t*>(hch->data) + m * hcp) : nullptr;
            const double* src = sum_buf.data() + m * g.y_cols;

            for (int64_t n = 0; n < g.y_cols; ++n) {
                const float yv = static_cast<float>(src[n]);
                uint16_t yb;
                if (sh_row) {
                    const uint16_t p0 = f2bf(bf2f(sh_row[n]) * gate);
                    const uint16_t g0 = f2bf(yv);
                    yb = f2bf(bf2f(p0) + bf2f(g0));
                } else {
                    yb = f2bf(yv);
                }
                if (y_row) y_row[n] = yb;
                if (hc_row) {
                    const float yf = bf2f(yb);
                    const uint16_t* inj_row = static_cast<const uint16_t*>(inj->data) + m * injp;
                    for (int s = 0; s < g.hc; ++s) {
                        const float p_inj = bf2f(inj_row[s]);
                        uint16_t* hs = hc_row + static_cast<int64_t>(s) * g.y_cols + n;
                        *hs = f2bf(bf2f(*hs) + p_inj * yf);
                    }
                }
            }
        }
    } catch (const std::exception&) {
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

/* ================================================================== embed_ktqi */

static int parse_embed_ktqi_geom(const RadParam* p, int n_p, int64_t* ne, int64_t* nv,
                                 int* m, int* cb, int* r16) {
    *ne  = rad_param_geti(p, n_p, "n_embd", 0);
    *nv  = rad_param_geti(p, n_p, "n_vocab", 0);
    *m   = static_cast<int>(rad_param_geti(p, n_p, "m", 0));
    *cb  = ktqi_codebook_from_name(rad_param_gets(p, n_p, "codebook", ""));
    *r16 = static_cast<int>(rad_param_geti(p, n_p, "r16", 0));
    if (*ne <= 0 || (*ne % 128) != 0 || *nv <= 0 || (*nv % 128) != 0 ||
        !ktqi_rate_ok(*m) || *cb < 0 || (*r16 != 0 && *r16 != 1))
        return RAD_E_SHAPE;
    return RAD_OK;
}

int ref_embed_ktqi_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t ne = 0, nv = 0;
    int m = 0, cb = 0, r16 = 0;
    if (!out || parse_embed_ktqi_geom(p, n_p, &ne, &nv, &m, &cb, &r16) != RAD_OK)
        return RAD_E_UNSUPPORTED;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    switch (operand) {
        case 0: { const int64_t s[1] = { M }; desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX); out->idx_max = nv; break; }
        case 1: { const int64_t s[2] = { nv / 16, ktqi_row_words(ne, m) }; desc_fill(out, RAD_U32, 2, s, RAD_FILL_INDEX); break; }
        case 2: { const int64_t s[2] = { 1, ne }; desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL); break; }
        case 3: { const int64_t s[2] = { nv, 1 }; desc_fill(out, RAD_F16, 2, s, RAD_FILL_NORMAL); break; }
        case 4: { const int64_t s[2] = { M, ne }; desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL); break; }
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int ref_embed_ktqi_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                          const int* sel, const RadTensor*, int, RadLayout*) {
    int64_t ne = 0, nv = 0;
    int m = 0, cb = 0, r16 = 0;
    if (parse_embed_ktqi_geom(p, n_p, &ne, &nv, &m, &cb, &r16) != RAD_OK) return RAD_E_SHAPE;
    int em = 0, ecb = 0, stacked = 0, er16 = 0;
    int64_t rows = 0, cols = 0;
    if (!enc || !sel || ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &rows, &cols, &er16) != RAD_OK)
        return RAD_E_DTYPE;
    if (em != m || ecb != cb || er16 != r16 || stacked) return RAD_E_DTYPE;
    if (rows != nv || cols != ne) return RAD_E_SHAPE;
    const int want = (operand == 1) ? KTQI_PLANE_RECORD
                   : (operand == 2) ? KTQI_PLANE_SUH
                   : (operand == 3) ? KTQI_PLANE_SVH : -1;
    if (want < 0 || sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;  /* read directly in canonical container form */
}

int ref_embed_ktqi(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t != 5) return RAD_E_INVAL;
    int64_t ne = 0, nv = 0;
    int m = 0, cb = 0, r16 = 0;
    if (parse_embed_ktqi_geom(a->p, a->n_p, &ne, &nv, &m, &cb, &r16) != RAD_OK) return RAD_E_SHAPE;
    if (rad_param_find(a->p, a->n_p, "M") && rad_param_getdim(a->p, a->n_p, "M", 0) <= 0)
        return RAD_E_SHAPE;

    const RadTensor* tk = rad_arg_in(a, 0);
    const RadTensor* r  = rad_arg_in(a, 1);
    const RadTensor* su = rad_arg_in(a, 2);
    const RadTensor* sv = rad_arg_in(a, 3);
    const RadTensor* x  = rad_arg_in(a, 4);
    if (!tk || !r || !su || !sv || !x || !tk->data || !r->data || !su->data || !sv->data || !x->data)
        return RAD_E_INVAL;
    if (tk->dtype != RAD_I32 || r->dtype != RAD_U32 || su->dtype != RAD_F16 ||
        sv->dtype != RAD_F16 || x->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (tk->rank < 1 || r->rank != 2) return RAD_E_SHAPE;
    int64_t M = 0, r_numel = 0, su_numel = 0, sv_numel = 0;
    int ck = check_contig_numel(tk, &M);
    if (ck != RAD_OK) return ck;
    if (M <= 0) return RAD_E_SHAPE;
    ck = check_contig_numel(r, &r_numel);
    if (ck != RAD_OK) return ck;
    ck = check_contig_numel(su, &su_numel);
    if (ck != RAD_OK) return ck;
    ck = check_contig_numel(sv, &sv_numel);
    if (ck != RAD_OK) return ck;

    if (!rad_ptr_aligned(tk->data, 4) || !rad_ptr_aligned(r->data, 4) ||
        !rad_ptr_aligned(su->data, 2) || !rad_ptr_aligned(sv->data, 2) || !rad_ptr_aligned(x->data, 2))
        return RAD_E_ALIGN;
    int64_t rw = 0, r_bytes = 0;
    if (!mul_ok(ne / 16, m / 2, &rw) || !mul_ok(r_numel, 4, &r_bytes)) return RAD_E_SHAPE;
    if (r->shape[0] != nv / 16 || r->shape[1] != rw) return RAD_E_SHAPE;
    if (su_numel != ne || sv_numel != nv) return RAD_E_SHAPE;
    int64_t x_cols = 0;
    if (x->rank < 2 || x->rank > 3 || x->shape[0] < M) return RAD_E_SHAPE;
    if (x->rank == 3) {
        if (x->shape[1] <= 0 || x->shape[2] <= 0 || !mul_ok(x->shape[1], x->shape[2], &x_cols) || x_cols != ne)
            return RAD_E_SHAPE;
    } else if (x->shape[1] != ne) {
        return RAD_E_SHAPE;
    }
    int64_t chk_x = 0;
    if (x->stride[x->rank - 1] != 1 || (x->rank == 3 && x->stride[1] != x->shape[2]) ||
        x->stride[0] < ne || !mul_ok(M, x->stride[0], &chk_x) || !mul_ok(chk_x, 2, &chk_x))
        return RAD_E_STRIDE;

    const int32_t*  tokens = static_cast<const int32_t*>(tk->data);
    const uint32_t* record = static_cast<const uint32_t*>(r->data);
    const uint16_t* suh    = static_cast<const uint16_t*>(su->data);
    const uint16_t* svh    = static_cast<const uint16_t*>(sv->data);
    uint16_t*       xout   = static_cast<uint16_t*>(x->data);
    const int64_t   xp     = x->stride[0];
    const int W = m / 2;

    int tr[256], tcol[256];
    for (int p = 0; p < 256; ++p) ktq_pos_to_tile(p, &tr[p], &tcol[p]);
    static thread_local float blk[128][128];
    uint16_t val[256];
    float col[128];

    const int64_t e8 = nv / 8;
    for (int64_t mi = 0; mi < M; ++mi) {
        uint16_t* xr = xout + mi * xp;
        const int64_t id = tokens[mi];
        if (id < 0 || id >= nv) {
            std::memset(xr, 0, static_cast<size_t>(ne) * sizeof(uint16_t));
            continue;
        }
        const int64_t n = r16 ? ((id % e8) / 16 * 128 + (id / e8) * 16 + (id % 16)) : id;
        const int64_t b = n / 128;
        const int j = static_cast<int>(n % 128);
        const float sv_v = h2f(svh[n]);
        for (int64_t g = 0; g < ne; g += 128) {
            for (int st = 0; st < 8; ++st) {
                for (int t = 0; t < 8; ++t) {
                    const uint32_t* w = record + (b * 8 + st) * rw + (g / 16 + t) * W;
                    ktqi_decode_tile(w, m, cb, val, nullptr);
                    for (int p = 0; p < 256; ++p) blk[st * 16 + tcol[p]][t * 16 + tr[p]] = h2f(val[p]);
                }
            }
            for (int rr = 0; rr < 128; ++rr) {
                ktq_had128(blk[rr], 128);
                for (int k = 0; k < 128; ++k) blk[rr][k] *= h2f(suh[g + k]);
            }
            for (int k = 0; k < 128; ++k) {
                for (int rr = 0; rr < 128; ++rr) col[rr] = blk[rr][k];
                ktq_had128(col, 128);
                xr[g + k] = f2bf(col[j] * sv_v);
            }
        }
    }
    return RAD_OK;
}

/* ================================================================== embed_tq */

static int parse_embed_tq_geom(const RadParam* p, int n_p, int64_t* ne, int64_t* nv, int* bits) {
    *ne   = rad_param_geti(p, n_p, "n_embd", 0);
    *nv   = rad_param_geti(p, n_p, "n_vocab", 0);
    *bits = static_cast<int>(rad_param_geti(p, n_p, "bits", 0));
    if (*ne <= 0 || (*ne % 128) != 0 || *nv <= 0 || *bits < 1 || *bits > 8) return RAD_E_SHAPE;
    return RAD_OK;
}

int ref_embed_tq_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t ne = 0, nv = 0;
    int bits = 0;
    if (!out || parse_embed_tq_geom(p, n_p, &ne, &nv, &bits) != RAD_OK) return RAD_E_UNSUPPORTED;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    switch (operand) {
        case 0: { const int64_t s[1] = { M }; desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX); out->idx_max = nv; break; }
        case 1: { const int64_t s[2] = { nv, ne }; desc_fill(out, kCodeDt[bits], 2, s, RAD_FILL_INDEX); out->idx_max = static_cast<int64_t>(1) << bits; break; }
        case 2: { const int64_t s[2] = { nv, ne / 128 }; desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL); break; }
        case 3: { const int64_t s[2] = { 1, static_cast<int64_t>(1) << bits }; desc_fill(out, RAD_F32, 2, s, RAD_FILL_NORMAL); break; }
        case 4: { const int64_t s[2] = { M, ne }; desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL); break; }
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int ref_embed_tq_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                        const int* sel, const RadTensor*, int, RadLayout*) {
    int64_t ne = 0, nv = 0;
    int bits = 0;
    if (parse_embed_tq_geom(p, n_p, &ne, &nv, &bits) != RAD_OK) return RAD_E_SHAPE;
    if (!enc || !sel || !rad_enc_is(enc, "affine") || enc->n_planes != 3 || rad_enc_fwht(enc) != 128)
        return RAD_E_DTYPE;
    const int ic = rad_enc_find(enc, "codes"), is = rad_enc_find(enc, "scale"), it = rad_enc_find(enc, "table");
    if (ic < 0 || is < 0 || it < 0) return RAD_E_DTYPE;
    const RadEncPlane &c = enc->plane[ic], &s = enc->plane[is], &t = enc->plane[it];
    if (c.dtype != kCodeDt[bits] || c.block[0] != 1 || c.block[1] != 1) return RAD_E_DTYPE;
    if (s.dtype != RAD_BF16 || s.block[0] != 1 || s.block[1] != 128) return RAD_E_DTYPE;
    if (t.dtype != RAD_F32 || t.kind != RAD_PLANE_TABLE || t.extent[0] != 1 ||
        t.extent[1] != (static_cast<int64_t>(1) << bits))
        return RAD_E_DTYPE;
    const int want = (operand == 1) ? ic : (operand == 2) ? is : (operand == 3) ? it : -1;
    if (want < 0 || sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;  /* read directly as stored */
}

int ref_embed_tq(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t != 5) return RAD_E_INVAL;
    int64_t ne = 0, nv = 0;
    int bits = 0;
    if (parse_embed_tq_geom(a->p, a->n_p, &ne, &nv, &bits) != RAD_OK) return RAD_E_SHAPE;
    if (rad_param_find(a->p, a->n_p, "M") && rad_param_getdim(a->p, a->n_p, "M", 0) <= 0)
        return RAD_E_SHAPE;

    const RadTensor* tk = rad_arg_in(a, 0);
    const RadTensor* c  = rad_arg_in(a, 1);
    const RadTensor* s  = rad_arg_in(a, 2);
    const RadTensor* t  = rad_arg_in(a, 3);
    const RadTensor* x  = rad_arg_in(a, 4);
    if (!tk || !c || !s || !t || !x || !tk->data || !c->data || !s->data || !t->data || !x->data)
        return RAD_E_INVAL;
    if (tk->dtype != RAD_I32 || c->dtype != kCodeDt[bits] || s->dtype != RAD_BF16 ||
        t->dtype != RAD_F32 || x->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (tk->rank < 1) return RAD_E_SHAPE;
    int64_t M = 0, c_numel = 0, s_numel = 0, t_numel = 0;
    int ck = check_contig_numel(tk, &M);
    if (ck != RAD_OK) return ck;
    if (M <= 0) return RAD_E_SHAPE;
    ck = check_contig_numel(c, &c_numel);
    if (ck != RAD_OK) return ck;
    ck = check_contig_numel(s, &s_numel);
    if (ck != RAD_OK) return ck;
    ck = check_contig_numel(t, &t_numel);
    if (ck != RAD_OK) return ck;

    if (!rad_ptr_aligned(tk->data, 4) || !rad_ptr_aligned(s->data, 2) ||
        !rad_ptr_aligned(t->data, 4) || !rad_ptr_aligned(x->data, 2))
        return RAD_E_ALIGN;
    int64_t c_need = 0, s_need = 0, x_cols = 0, row_bits = 0, chk_x = 0;
    if (!mul_ok(nv, ne, &c_need) || !mul_ok(nv, ne / 128, &s_need) ||
        !mul_ok(ne, bits, &row_bits) || row_bits > INT64_MAX - 7)
        return RAD_E_SHAPE;
    if (c_numel != c_need || s_numel != s_need || t_numel != (static_cast<int64_t>(1) << bits))
        return RAD_E_SHAPE;
    if (x->rank < 2 || x->rank > 3 || x->shape[0] < M) return RAD_E_SHAPE;
    if (x->rank == 3) {
        if (x->shape[1] <= 0 || x->shape[2] <= 0 || !mul_ok(x->shape[1], x->shape[2], &x_cols) || x_cols != ne)
            return RAD_E_SHAPE;
    } else if (x->shape[1] != ne) {
        return RAD_E_SHAPE;
    }
    if (x->stride[x->rank - 1] != 1 || (x->rank == 3 && x->stride[1] != x->shape[2]) ||
        x->stride[0] < ne || !mul_ok(M, x->stride[0], &chk_x) || !mul_ok(chk_x, 2, &chk_x))
        return RAD_E_STRIDE;

    const int32_t*  tokens = static_cast<const int32_t*>(tk->data);
    const uint8_t*  codes  = static_cast<const uint8_t*>(c->data);
    const uint16_t* scale  = static_cast<const uint16_t*>(s->data);
    const float*    table  = static_cast<const float*>(t->data);
    uint16_t*       xout   = static_cast<uint16_t*>(x->data);
    const int64_t   xp     = x->stride[0];
    const int64_t   crb    = (row_bits + 7) / 8;
    const uint32_t  mask   = (1u << bits) - 1u;
    float v[128];

    for (int64_t mi = 0; mi < M; ++mi) {
        uint16_t* xr = xout + mi * xp;
        const int64_t id = tokens[mi];
        if (id < 0 || id >= nv) {
            std::memset(xr, 0, static_cast<size_t>(ne) * sizeof(uint16_t));
            continue;
        }
        const uint8_t*  cr = codes + id * crb;
        const uint16_t* sr = scale + id * (ne / 128);
        for (int64_t g = 0; g < ne; g += 128) {
            const float k = bf2f(sr[g / 128]);
            for (int j = 0; j < 128; ++j) {
                const int64_t bit = (g + j) * bits;
                uint32_t w = cr[bit >> 3];
                if (((bit & 7) + bits) > 8) w |= static_cast<uint32_t>(cr[(bit >> 3) + 1]) << 8;
                v[j] = table[(w >> (bit & 7)) & mask] * k;
            }
            for (int h = 1; h < 128; h <<= 1) {
                for (int i = 0; i < 128; i += h << 1) {
                    for (int j = i; j < i + h; ++j) {
                        const float p0 = v[j], q0 = v[j + h];
                        v[j]     = p0 + q0;
                        v[j + h] = p0 - q0;
                    }
                }
            }
            for (int j = 0; j < 128; ++j) xr[g + j] = f2bf(v[j]);
        }
    }
    return RAD_OK;
}

/* ================================================================== embed_lookup_packed */

static int parse_packed_geom(const RadParam* p, int n_p, int64_t* ne, int64_t* nv,
                             int64_t* grp, int64_t* voff, float* mult, uint32_t* out_dt) {
    *ne   = rad_param_geti(p, n_p, "n_embd", 0);
    *nv   = rad_param_geti(p, n_p, "n_vocab", 0);
    *grp  = rad_param_geti(p, n_p, "group", 0);
    *voff = rad_param_geti(p, n_p, "vocab_offset", 0);
    *mult = static_cast<float>(rad_param_getf(p, n_p, "mult", 1.0));
    const char* dt = rad_param_gets(p, n_p, "dtype", "bf16");
    if (!dt || std::strcmp(dt, "bf16") == 0) *out_dt = RAD_BF16;
    else if (std::strcmp(dt, "f32") == 0)    *out_dt = RAD_F32;
    else return RAD_E_DTYPE;
    if (*ne <= 0 || *nv <= 0 || *voff < 0) return RAD_E_SHAPE;
    if (*grp > 0 && (*ne % *grp) != 0) return RAD_E_SHAPE;
    return RAD_OK;
}

int ref_embed_lookup_packed_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t ne = 0, nv = 0, grp = 0, voff = 0;
    float mult = 1.0f;
    uint32_t out_dt = RAD_BF16;
    if (!out || parse_packed_geom(p, n_p, &ne, &nv, &grp, &voff, &mult, &out_dt) != RAD_OK)
        return RAD_E_UNSUPPORTED;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    switch (operand) {
        case 0: {
            const int64_t s[1] = { M };
            desc_fill(out, RAD_I32, 1, s, RAD_FILL_INDEX);
            out->idx_max = (voff <= INT64_MAX - nv) ? (voff + nv) : INT64_MAX;
            break;
        }
        case 1: { const int64_t s[2] = { 1, KTQ_HPACK_HEADER_BYTES }; desc_fill(out, RAD_U8, 2, s, RAD_FILL_INDEX); break; }
        case 2: { const int64_t s[2] = { nv, 1 }; desc_fill(out, RAD_I64, 2, s, RAD_FILL_INDEX); break; }
        case 3: {
            int64_t st_len = 0;
            if (!mul_ok(nv, ne, &st_len) || !mul_ok(st_len, 2, &st_len)) return RAD_E_SHAPE;
            const int64_t s[2] = { 1, st_len };
            desc_fill(out, RAD_U8, 2, s, RAD_FILL_INDEX);
            break;
        }
        case 4: {
            const int64_t ng = (grp > 0) ? (ne / grp) : 1;
            const int64_t s[2] = { nv, ng };
            desc_fill(out, RAD_BF16, 2, s, RAD_FILL_NORMAL);
            break;
        }
        case 5: { const int64_t s[2] = { M, ne }; desc_fill(out, out_dt, 2, s, RAD_FILL_NORMAL); break; }
        default: return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int ref_embed_lookup_packed_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const RadTensor*, int, RadLayout*) {
    int64_t ne = 0, nv = 0, grp = 0, voff = 0;
    float mult = 1.0f;
    uint32_t out_dt = RAD_BF16;
    if (parse_packed_geom(p, n_p, &ne, &nv, &grp, &voff, &mult, &out_dt) != RAD_OK) return RAD_E_SHAPE;
    int64_t cols = 0, scap = 0, sbc = 0;
    int has_sc = 0, gsc = 0;
    uint32_t sdt = 0;
    if (!enc || !sel || ktq_hpack_encoding_read(enc, &cols, &scap, &has_sc, &sdt, &sbc, &gsc) != RAD_OK)
        return RAD_E_DTYPE;
    if (cols != ne) return RAD_E_SHAPE;
    const int want = (operand == 1) ? KTQ_HPACK_PLANE_HEADER
                   : (operand == 2) ? KTQ_HPACK_PLANE_OFFSETS
                   : (operand == 3) ? KTQ_HPACK_PLANE_STREAM
                   : (operand == 4) ? KTQ_HPACK_PLANE_SCALE : -1;
    if (want < 0) return RAD_E_SHAPE;
    if (want == KTQ_HPACK_PLANE_SCALE && !has_sc) return RAD_E_SHAPE;
    if (sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;  /* direct file-backed read */
}

int ref_embed_lookup_packed(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t != 6) return RAD_E_INVAL;
    int64_t ne = 0, nv = 0, grp = 0, voff = 0;
    float mult = 1.0f;
    uint32_t out_dt = RAD_BF16;
    const int grc = parse_packed_geom(a->p, a->n_p, &ne, &nv, &grp, &voff, &mult, &out_dt);
    if (grc != RAD_OK) return grc;
    if (rad_param_find(a->p, a->n_p, "M") && rad_param_getdim(a->p, a->n_p, "M", 0) <= 0)
        return RAD_E_SHAPE;

    const RadTensor* tk  = rad_arg_in(a, 0);
    const RadTensor* hdr = rad_arg_in(a, 1);
    const RadTensor* off = rad_arg_in(a, 2);
    const RadTensor* stm = rad_arg_in(a, 3);
    const RadTensor* sc  = &a->t[4];
    const RadTensor* x   = rad_arg_in(a, 5);
    if (!tk || !hdr || !off || !stm || !x || !tk->data || !hdr->data || !off->data || !stm->data || !x->data)
        return RAD_E_INVAL;
    if (tk->dtype != RAD_I32 && tk->dtype != RAD_I64) return RAD_E_DTYPE;
    if (hdr->dtype != RAD_U8 || off->dtype != RAD_I64 || stm->dtype != RAD_U8) return RAD_E_DTYPE;
    if (x->dtype != out_dt) return RAD_E_DTYPE;
    if (x->rank > RAD_MAX_RANK) return RAD_E_SHAPE;
    int64_t tk_numel = 0, hdr_numel = 0, off_numel = 0, stream_bytes = 0;
    int ck = check_contig_numel(tk, &tk_numel);
    if (ck != RAD_OK) return ck;
    ck = check_contig_numel(hdr, &hdr_numel);
    if (ck != RAD_OK) return ck;
    ck = check_contig_numel(off, &off_numel);
    if (ck != RAD_OK) return ck;
    ck = check_contig_numel(stm, &stream_bytes);
    if (ck != RAD_OK) return ck;
    if (!rad_ptr_aligned(tk->data, tk->dtype == RAD_I64 ? 8 : 4) ||
        !rad_ptr_aligned(off->data, 8) ||
        !rad_ptr_aligned(x->data, x->dtype == RAD_F32 ? 4 : 2))
        return RAD_E_ALIGN;

    if (hdr_numel < KTQ_HPACK_HEADER_BYTES || off_numel < nv) return RAD_E_SHAPE;
    int64_t x_numel = 1;
    for (uint32_t r = 0; r < x->rank; ++r) {
        if (x->shape[r] < 0 || !mul_ok(x_numel, x->shape[r], &x_numel)) return RAD_E_SHAPE;
    }
    if (x_numel <= 0 || (x_numel % ne) != 0) return RAD_E_SHAPE;
    const int64_t M = x_numel / ne;
    if (tk_numel < M) return RAD_E_SHAPE;

    const bool x_contig = rad_tensor_is_contiguous(x);
    const int64_t x_row_stride = (x->rank == 2 && x->shape[1] == ne && x->stride[1] == 1)
                                     ? x->stride[0]
                                     : (x_contig ? ne : -1);
    if (x_row_stride < ne) return RAD_E_STRIDE;

    std::shared_ptr<KtqHpackDecLut> dec;
    const int drc = ref_get_hpack_lut(static_cast<const uint8_t*>(hdr->data), &dec);
    if (drc != RAD_OK) return drc;
    if (static_cast<int64_t>(dec->rows) != nv || static_cast<int64_t>(dec->cols) != ne) return RAD_E_SHAPE;

    if (dec->stream_used_bytes > static_cast<uint64_t>(stream_bytes)) return RAD_E_FORMAT;

    const bool need_scale = (dec->payload != KTQ_HPACK_BF16);
    const bool global_sc  = (dec->flags & KTQ_HPACK_FLAG_GLOBAL_SCALE) != 0;
    int64_t sc_ng = 1;
    uint32_t sc_dt = RAD_BF16;
    int64_t sc_elem_bytes = 2;
    if (need_scale) {
        if (!sc->data) return RAD_E_INVAL;
        if (sc->dtype != RAD_BF16 && sc->dtype != RAD_F32) return RAD_E_DTYPE;
        int64_t sc_numel = 0;
        ck = check_contig_numel(sc, &sc_numel);
        if (ck != RAD_OK) return ck;
        sc_dt = sc->dtype;
        sc_elem_bytes = (sc_dt == RAD_F32) ? 4 : 2;
        if (global_sc) {
            if (sc_numel < 1) return RAD_E_SHAPE;
            sc_ng = 1;
        } else {
            const int64_t eff_grp = dec->group > 0 ? static_cast<int64_t>(dec->group) : ne;
            if (eff_grp <= 0 || (ne % eff_grp) != 0) return RAD_E_SHAPE;
            sc_ng = ne / eff_grp;
            int64_t need_sc = 0;
            if (!mul_ok(nv, sc_ng, &need_sc) || sc_numel < need_sc) return RAD_E_SHAPE;
        }
    }

    const uint64_t* offsets = static_cast<const uint64_t*>(off->data);
    const uint8_t*  stream  = static_cast<const uint8_t*>(stm->data);
    const uint8_t*  sc_base = need_scale ? static_cast<const uint8_t*>(sc->data) : nullptr;
    const int64_t x_elem_bytes = (x->dtype == RAD_F32) ? 4 : 2;
    int64_t x_row_bytes = 0, x_tot_bytes = 0, zero_bytes = 0, sc_row_bytes = 0, sc_tot_bytes = 0;
    if (!mul_ok(x_row_stride, x_elem_bytes, &x_row_bytes) ||
        !mul_ok(M, x_row_bytes, &x_tot_bytes) ||
        !mul_ok(ne, x_elem_bytes, &zero_bytes))
        return RAD_E_SHAPE;
    if (need_scale) {
        if (!rad_ptr_aligned(sc->data, sc_elem_bytes)) return RAD_E_ALIGN;
        if (!mul_ok(sc_ng, sc_elem_bytes, &sc_row_bytes) ||
            (!global_sc && !mul_ok(nv, sc_row_bytes, &sc_tot_bytes)))
            return RAD_E_SHAPE;
    }

    if (voff == 0 && a->world_size <= 1) {
        for (int64_t m = 0; m < M; ++m) {
            if (read_tok_i32_i64(tk, m) >= nv) return RAD_E_INVAL;
        }
    }

    for (int64_t m = 0; m < M; ++m) {
        const int64_t raw_id = read_tok_i32_i64(tk, m);
        uint8_t* dst_row = static_cast<uint8_t*>(x->data) + m * x_row_bytes;
        if (raw_id < voff) {
            std::memset(dst_row, 0, static_cast<size_t>(zero_bytes));
            continue;
        }
        const int64_t id = raw_id - voff;
        if (id >= nv) {
            std::memset(dst_row, 0, static_cast<size_t>(zero_bytes));
            continue;
        }
        const uint64_t raw0 = offsets[id];
        const uint64_t o0 = raw0 & KTQ_HPACK_ROW_OFF_MASK;
        const uint64_t o1 = (id + 1 < nv)
                                ? (offsets[id + 1] & KTQ_HPACK_ROW_OFF_MASK)
                                : dec->stream_used_bytes;
        const int is_raw = (raw0 & KTQ_HPACK_ROW_RAW_FLAG) != 0;
        if (o1 < o0 || o1 > dec->stream_used_bytes || o1 > static_cast<uint64_t>(stream_bytes))
            return RAD_E_FORMAT;
        const void* row_sc = nullptr;
        if (need_scale) {
            row_sc = global_sc ? sc_base : (sc_base + id * sc_row_bytes);
        }
        const int rrc = (x->dtype == RAD_BF16)
                            ? ktq_hpack_decode_row_to_bf16(dec.get(), stream + o0,
                                                           static_cast<size_t>(o1 - o0), is_raw,
                                                           row_sc, sc_dt, mult,
                                                           reinterpret_cast<uint16_t*>(dst_row))
                            : ktq_hpack_decode_row_to_f32(dec.get(), stream + o0,
                                                          static_cast<size_t>(o1 - o0), is_raw,
                                                          row_sc, sc_dt, mult,
                                                          reinterpret_cast<float*>(dst_row));
        if (rrc != RAD_OK) return rrc;
    }
    return RAD_OK;
}

}  /* extern "C" */
#endif /* REF_HAVE_KTQI */
