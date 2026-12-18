/* bw_spechub.cu -- native Blackwell sm_120 CUDA kernels for maximal-coupling speculative
 * decoding (Track C1):
 *   - mtp_couple_propose
 *   - mtp_couple_verify  (row-wise, RRS tree, RheoSampling, and Block Verification)
 *   - dflash_couple_propose
 *   - mtp_trav_verify    (Traversal Verification, fixed-point integer masses + FP64 walk)
 *
 * Strict FP64 arithmetic (libbw builds with --fmad=false --ftz=false --prec-div=true
 * --prec-sqrt=true) and separate pointer kernel arguments so CUDA Graph capture/replay
 * works cleanly with 0 host op(s).
 */
/* Strict FP64 arithmetic (--fmad=false is required for bit-exact traversal and FP64 sums). */
#if defined(__FAST_MATH__) || defined(__USE_FAST_MATH__)
#error "bw_spechub requires strict FP64 arithmetic: build without --use_fast_math / -ffast-math"
#endif

#include "bw_common.cuh"
#include "rad_spechub.h"
#include "rad_mtp_rrs.h"
#include "rad_mtp_block.h"
#include "rad_mtp_traversal.h"

#include <climits>
#include <cmath>
#include <cstdint>

namespace {

/* ------------------------------------------------------------------ call structs & validation */

struct BwMtpCoupleProposeCall {
    int32_t*        idx;
    const float*    val;
    const int32_t*  card;
    const uint32_t* draw;
    uint32_t*       state;
    int64_t         M;
    int64_t         vocab;
    int64_t         ld_idx, ld_val, ld_draw, st_round, st_row;
    int             round;
    float           q_temp;
    int32_t*        tokens;
    int32_t*        prev;
    int64_t         ld_tok, ld_prev;
};

struct BwMtpCoupleVerifyCall {
    const int32_t*  idx;
    const float*    val;
    const uint32_t* params;
    const uint32_t* state;
    int32_t*        token;
    int64_t         M, n_cand, vocab, ld[5];
};

struct BwMtpTravCall {
    BwMtpCoupleVerifyCall v;
    const int32_t*        topo;
    int64_t               ld_topo;
};

struct BwDflashCoupleCall {
    const int32_t*  cand;
    const float*    unary;
    const uint16_t* hp;
    const int32_t*  anchor;
    const uint16_t* pred;
    const uint16_t* succ;
    const int32_t*  card;
    const uint32_t* draw;
    int32_t*        tokens;
    uint32_t*       state;
    int64_t         M, steps, K, R, vocab, anchor_stride;
    int64_t         ld_cand, ld_unary, ld_hp, ld_draw, ld_tok, st_round, st_row;
    float           q_temp;
};

static int bw_couple_geometry(const RadParam* p, int n, int op, int64_t* M, int64_t* vocab,
                              int64_t* n_cand) {
    if (!p) return RAD_E_INVAL;
    *M      = rad_param_geti(p, n, "M", 0);
    *vocab  = rad_param_geti(p, n, "n_vocab", 0);
    *n_cand = op ? rad_param_geti(p, n, "n_cand", 0) : 8;
    if (*M < 1 || *M > INT32_MAX || *vocab < 1 || *vocab > INT32_MAX) return RAD_E_UNSUPPORTED;
    if (*n_cand < 1 || *n_cand > INT32_MAX) return RAD_E_UNSUPPORTED;
    if (!op) {
        const int64_t round  = rad_param_geti(p, n, "round", 0);
        const int64_t rounds = rad_param_geti(p, n, "max_rounds", 0);
        if (rounds < 1 || rounds > RAD_MTP_COUPLE_MAX_ROUNDS || round < 1 || round > rounds)
            return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int bw_span4(const RadTensor& t, const RadOpdDesc& d, uint64_t* bytes) {
    if (!t.data || (reinterpret_cast<uintptr_t>(t.data) % 4u) != 0u) return RAD_E_INVAL;
    if (t.dtype != d.dtype) return RAD_E_DTYPE;
    if (t.rank != d.rank) return RAD_E_SHAPE;
    uint64_t words = 1;
    for (int j = static_cast<int>(d.rank) - 1; j >= 0; --j) {
        if (t.shape[j] < 1 || t.shape[j] > INT32_MAX || (d.shape[j] > 0 && t.shape[j] != d.shape[j]))
            return RAD_E_SHAPE;
        if (t.stride[j] < 1 || (j == static_cast<int>(d.rank) - 1 && t.stride[j] != 1) ||
            (j < static_cast<int>(d.rank) - 1 && static_cast<uint64_t>(t.stride[j]) < words))
            return RAD_E_STRIDE;
        const uint64_t extent = static_cast<uint64_t>(t.shape[j] - 1);
        if (extent && static_cast<uint64_t>(t.stride[j]) > (static_cast<uint64_t>(INT64_MAX / 4) - words) / extent)
            return RAD_E_SHAPE;
        words += extent * static_cast<uint64_t>(t.stride[j]);
    }
    *bytes = words * 4;
    if (reinterpret_cast<uintptr_t>(t.data) > UINTPTR_MAX - *bytes) return RAD_E_INVAL;
    return RAD_OK;
}

static int bw_couple_validate(const RadArgs* a, int op, int64_t* M, int64_t* vocab, int64_t* n_cand) {
    if (!a || !a->t || (op ? (a->n_t != 5) : (a->n_t < 5 || a->n_t > 7))) return RAD_E_INVAL;
    int rc = bw_couple_geometry(a->p, a->n_p, op, M, vocab, n_cand);
    if (rc != RAD_OK) return rc;
    const int64_t live = a->t[0].rank ? a->t[0].shape[0] : 0;
    if (live < 1 || live > *M) return RAD_E_SHAPE;
    *M = live;
    const int64_t rounds = op ? 1 : rad_param_geti(a->p, a->n_p, "max_rounds", 1);
    const int n_t = op ? 5 : a->n_t;
    uint64_t bytes[7] = {};
    for (int i = 0; i < n_t; ++i) {
        if (!op && i >= 5 && !a->t[i].data) continue;
        RadOpdDesc d {};
        rc = op ? bw_shape_mtp_couple_verify(a->p, a->n_p, i, &d)
                : bw_shape_mtp_couple_propose(a->p, a->n_p, i, &d);
        if (rc != RAD_OK) return rc;
        d.shape[0] = *M;
        if (!op && i == 2) d.shape[0] = 0;
        if (!op && i == 4) { d.shape[0] = rounds; d.shape[1] = 0; }
        /* Optional `tokens`/`prev` accept both flat [M] and strided column [M, 1]. */
        if (!op && i >= 5) {
            if (a->t[i].rank == 1) {
                d.rank = 1;
                d.shape[1] = 0;
            } else {
                d.rank = 2;
                d.shape[1] = 1;
            }
        }
        if (op && i == 4 && a->t[i].rank == 2) { d.rank = 2; d.shape[1] = 1; }
        if ((rc = bw_span4(a->t[i], d, &bytes[i])) != RAD_OK) return rc;
        if (!op && i == 2 && a->t[i].shape[0] < *M) return RAD_E_SHAPE;
        if (!op && i == 4 && a->t[i].shape[1] < *M) return RAD_E_SHAPE;
        const bool wire = op ? (i == 2 || i == 3) : (i == 3 || i == 4);
        if (wire && ((reinterpret_cast<uintptr_t>(a->t[i].data) % 8u) != 0u ||
                     (a->t[i].stride[0] % 2) != 0 ||
                     (a->t[i].rank == 3 && (a->t[i].stride[1] % 2) != 0)))
            return RAD_E_INVAL;
    }
    if (!op && (a->t[0].stride[0] % 2) != 0) return RAD_E_STRIDE;
    for (int i = 0; i < n_t; ++i) {
        if (!a->t[i].data) continue;
        for (int j = i + 1; j < n_t; ++j) {
            if (!a->t[j].data) continue;
            const uintptr_t x = reinterpret_cast<uintptr_t>(a->t[i].data);
            const uintptr_t y = reinterpret_cast<uintptr_t>(a->t[j].data);
            if (x < y + bytes[j] && y < x + bytes[i]) return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

static int bw_propose_args(const RadArgs* a, BwMtpCoupleProposeCall* out) {
    if (!out) return RAD_E_INVAL;
    int64_t M, v, nc;
    const int rc = bw_couple_validate(a, 0, &M, &v, &nc);
    if (rc != RAD_OK) return rc;
    BwMtpCoupleProposeCall c {};
    c.M        = M;
    c.vocab    = v;
    c.round    = static_cast<int>(rad_param_geti(a->p, a->n_p, "round", 0));
    c.q_temp   = static_cast<float>(rad_param_getf(a->p, a->n_p, "q_temp", 1.0));
    if (!(c.q_temp > 0.0f) || c.q_temp > 1e6f) return RAD_E_INVAL;
    c.idx      = static_cast<int32_t*>(a->t[0].data);
    c.val      = static_cast<const float*>(a->t[1].data);
    c.card     = static_cast<const int32_t*>(a->t[2].data);
    c.draw     = static_cast<const uint32_t*>(a->t[3].data);
    c.state    = static_cast<uint32_t*>(a->t[4].data);
    c.ld_idx   = a->t[0].stride[0];
    c.ld_val   = a->t[1].stride[0];
    c.ld_draw  = a->t[3].stride[0];
    c.st_round = a->t[4].stride[0];
    c.st_row   = a->t[4].stride[1];
    if (a->n_t > 5 && a->t[5].data) {
        c.tokens = static_cast<int32_t*>(a->t[5].data);
        c.ld_tok = a->t[5].stride[0];
    }
    if (a->n_t > 6 && a->t[6].data) {
        c.prev    = static_cast<int32_t*>(a->t[6].data);
        c.ld_prev = a->t[6].stride[0];
    }
    *out = c;
    return RAD_OK;
}

static int bw_verify_args(const RadArgs* a, BwMtpCoupleVerifyCall* out) {
    if (!out) return RAD_E_INVAL;
    int64_t M, v, nc;
    const int rc = bw_couple_validate(a, 1, &M, &v, &nc);
    if (rc != RAD_OK) return rc;
    BwMtpCoupleVerifyCall c {};
    c.M      = M;
    c.vocab  = v;
    c.n_cand = nc;
    c.idx    = static_cast<const int32_t*>(a->t[0].data);
    c.val    = static_cast<const float*>(a->t[1].data);
    c.params = static_cast<const uint32_t*>(a->t[2].data);
    c.state  = static_cast<const uint32_t*>(a->t[3].data);
    c.token  = static_cast<int32_t*>(a->t[4].data);
    for (int i = 0; i < 5; ++i) c.ld[i] = a->t[i].stride[0];
    *out = c;
    return RAD_OK;
}

static int bw_trav_args(const RadArgs* a, BwMtpTravCall* out) {
    if (!out || !a || !a->t || a->n_t != 6) return RAD_E_INVAL;
    RadArgs five = *a;
    five.n_t = 5;
    BwMtpTravCall c {};
    const int rc = bw_verify_args(&five, &c.v);
    if (rc != RAD_OK) return rc;
    const RadTensor& t = a->t[5];
    RadOpdDesc d_topo {};
    d_topo.idx_const = -1;
    d_topo.dtype     = RAD_I32;
    d_topo.rank      = 2;
    d_topo.shape[0]  = 0;   /* validated >= c.v.M below */
    d_topo.shape[1]  = 2;
    uint64_t topo_bytes = 0;
    const int rc_topo = bw_span4(t, d_topo, &topo_bytes);
    if (rc_topo != RAD_OK) return rc_topo;
    if (t.shape[0] < c.v.M) return RAD_E_SHAPE;
    /* Check topo against all 5 verify operands (especially token) for buffer aliasing. */
    const uintptr_t tx = reinterpret_cast<uintptr_t>(t.data);
    for (int i = 0; i < 5; ++i) {
        RadOpdDesc di {};
        if (bw_shape_mtp_couple_verify(a->p, a->n_p, i, &di) != RAD_OK) return RAD_E_INVAL;
        di.shape[0] = c.v.M;
        if (i == 4 && a->t[i].rank == 2) { di.rank = 2; di.shape[1] = 1; }
        uint64_t bi = 0;
        if (bw_span4(a->t[i], di, &bi) != RAD_OK) return RAD_E_INVAL;
        const uintptr_t ox = reinterpret_cast<uintptr_t>(a->t[i].data);
        if (tx < ox + bi && ox < tx + topo_bytes) return RAD_E_INVAL;
    }
    c.topo    = static_cast<const int32_t*>(t.data);
    c.ld_topo = t.stride[0];
    *out = c;
    return RAD_OK;
}

static bool bw_plane2_checked(const RadTensor& t, uint32_t dtype, int64_t rows, int64_t width,
                              uint64_t elem_bytes, int64_t* out_ld, uint64_t* out_bytes) {
    if (!t.data || t.dtype != dtype || t.rank != 2) return false;
    if ((reinterpret_cast<uintptr_t>(t.data) % elem_bytes) != 0u) return false;
    if (t.shape[0] < rows || t.shape[0] > INT32_MAX || t.shape[1] < width || t.shape[1] > INT32_MAX)
        return false;
    if (t.shape[1] > 1 && t.stride[1] != 1) return false;
    if (t.stride[0] < width || t.stride[0] > INT64_MAX / static_cast<int64_t>(elem_bytes))
        return false;
    const uint64_t extent = static_cast<uint64_t>(rows - 1);
    const uint64_t max_el = static_cast<uint64_t>(INT64_MAX) / elem_bytes;
    if (static_cast<uint64_t>(width) > max_el) return false;
    if (extent && static_cast<uint64_t>(t.stride[0]) > (max_el - static_cast<uint64_t>(width)) / extent)
        return false;
    const uint64_t bytes = (static_cast<uint64_t>(width) + extent * static_cast<uint64_t>(t.stride[0])) * elem_bytes;
    if (reinterpret_cast<uintptr_t>(t.data) > UINTPTR_MAX - bytes) return false;
    *out_ld    = t.stride[0];
    *out_bytes = bytes;
    return true;
}

static bool bw_dense_checked(const RadTensor& t, uint32_t dtype, int64_t numel,
                             uint64_t elem_bytes, uint64_t* out_bytes) {
    if (!t.data || t.dtype != dtype || t.rank < 1 || t.rank > RAD_MAX_RANK || numel < 1)
        return false;
    if ((reinterpret_cast<uintptr_t>(t.data) % elem_bytes) != 0u) return false;
    uint64_t prod = 1;
    const uint64_t max_el = static_cast<uint64_t>(INT64_MAX) / elem_bytes;
    for (int d = t.rank - 1; d >= 0; --d) {
        if (t.shape[d] < 1) return false;
        if (t.shape[d] > 1 && static_cast<uint64_t>(t.stride[d]) != prod) return false;
        const uint64_t dim = static_cast<uint64_t>(t.shape[d]);
        if (dim > max_el / prod) return false;
        prod *= dim;
    }
    if (prod < static_cast<uint64_t>(numel)) return false;
    const uint64_t bytes = static_cast<uint64_t>(numel) * elem_bytes;
    if (reinterpret_cast<uintptr_t>(t.data) > UINTPTR_MAX - bytes) return false;
    *out_bytes = bytes;
    return true;
}

static int bw_dflash_couple_args(const RadArgs* a, BwDflashCoupleCall* out) {
    if (!a || !a->t || !out || a->n_t != 10) return RAD_E_INVAL;
    if (!a->p) return RAD_E_INVAL;
    const int64_t M_band = rad_param_geti(a->p, a->n_p, "M", 0);
    const int64_t steps  = rad_param_geti(a->p, a->n_p, "steps", 0);
    const int64_t K      = rad_param_geti(a->p, a->n_p, "top_k", 0);
    const int64_t R      = rad_param_geti(a->p, a->n_p, "rank", 0);
    const int64_t v      = rad_param_geti(a->p, a->n_p, "n_vocab", 0);
    const int64_t astr   = rad_param_geti(a->p, a->n_p, "anchor_stride", 1);
    const int64_t rounds = rad_param_geti(a->p, a->n_p, "max_rounds", 0);
    if (M_band < 1 || M_band > INT32_MAX || v < 1 || v > INT32_MAX || astr < 1 || astr > INT32_MAX)
        return RAD_E_UNSUPPORTED;
    if (rounds < 1 || rounds > RAD_MTP_COUPLE_MAX_ROUNDS || steps < 1 || steps > rounds)
        return RAD_E_UNSUPPORTED;
    if (K < 1 || K > RAD_DFLASH_COUPLE_MAX_K) return RAD_E_UNSUPPORTED;
    if (R < RAD_DFLASH_EDGE_PARTS || R > RAD_DFLASH_COUPLE_MAX_R || (R % RAD_DFLASH_EDGE_PARTS) != 0)
        return RAD_E_UNSUPPORTED;
    if (M_band > INT32_MAX / steps || M_band > INT64_MAX / astr || v > INT64_MAX / R)
        return RAD_E_UNSUPPORTED;

    const RadTensor* t = a->t;
    const int64_t live = (t[8].rank == 2) ? t[8].shape[0] : 0;
    if (live < 1 || live > M_band) return RAD_E_SHAPE;
    const int64_t M = live;

    BwDflashCoupleCall c {};
    c.M = M; c.steps = steps; c.K = K; c.R = R; c.vocab = v; c.anchor_stride = astr;
    c.q_temp = static_cast<float>(rad_param_getf(a->p, a->n_p, "q_temp", 1.0));
    if (!(c.q_temp > 0.0f) || c.q_temp != c.q_temp || c.q_temp > 1e6f) return RAD_E_INVAL;

    uint64_t bytes[10] = {};
    if (!bw_plane2_checked(t[0], RAD_I32, M * steps, K, 4, &c.ld_cand,  &bytes[0])) return RAD_E_SHAPE;
    if (!bw_plane2_checked(t[1], RAD_F32, M * steps, K, 4, &c.ld_unary, &bytes[1])) return RAD_E_SHAPE;
    if (t[2].data && !bw_plane2_checked(t[2], RAD_BF16, M * steps, R, 2, &c.ld_hp, &bytes[2]))
        return RAD_E_SHAPE;
    if (!bw_dense_checked(t[3], RAD_I32,  (M - 1) * astr + 1, 4, &bytes[3])) return RAD_E_SHAPE;
    if (!bw_dense_checked(t[4], RAD_BF16, v * R,              2, &bytes[4])) return RAD_E_SHAPE;
    if (!bw_dense_checked(t[5], RAD_BF16, v * R,              2, &bytes[5])) return RAD_E_SHAPE;
    if (!bw_dense_checked(t[6], RAD_I32,  M,                  4, &bytes[6])) return RAD_E_SHAPE;
    if (!bw_plane2_checked(t[7], RAD_U32, M, RAD_MTP_COUPLE_DRAW_WORDS, 4, &c.ld_draw, &bytes[7]))
        return RAD_E_SHAPE;
    if (!bw_plane2_checked(t[8], RAD_I32, M, steps, 4, &c.ld_tok, &bytes[8])) return RAD_E_SHAPE;

    const RadTensor& st = t[9];
    const int64_t sw = static_cast<int64_t>(RAD_MTP_COUPLE_STATE_WORDS);
    if (!st.data || st.dtype != RAD_U32 || st.rank != 3 || st.shape[0] < steps ||
        st.shape[0] > INT32_MAX || st.shape[1] < M || st.shape[1] > INT32_MAX ||
        st.shape[2] != sw || st.stride[2] != 1 || st.stride[1] < sw ||
        st.stride[1] > INT64_MAX / M || st.stride[0] < st.stride[1] * M)
        return RAD_E_SHAPE;
    {
        const uint64_t max_w = static_cast<uint64_t>(INT64_MAX / 4);
        uint64_t w = static_cast<uint64_t>(sw);
        const uint64_t e1 = static_cast<uint64_t>(M - 1);
        if (e1 && static_cast<uint64_t>(st.stride[1]) > (max_w - w) / e1) return RAD_E_SHAPE;
        w += e1 * static_cast<uint64_t>(st.stride[1]);
        const uint64_t e0 = static_cast<uint64_t>(steps - 1);
        if (e0 && static_cast<uint64_t>(st.stride[0]) > (max_w - w) / e0) return RAD_E_SHAPE;
        w += e0 * static_cast<uint64_t>(st.stride[0]);
        bytes[9] = w * 4;
        if (reinterpret_cast<uintptr_t>(st.data) > UINTPTR_MAX - bytes[9]) return RAD_E_INVAL;
    }
    if ((reinterpret_cast<uintptr_t>(t[7].data) % 8u) != 0u || (c.ld_draw % 2) != 0 ||
        (reinterpret_cast<uintptr_t>(st.data) % 8u) != 0u || (st.stride[0] % 2) != 0 ||
        (st.stride[1] % 2) != 0)
        return RAD_E_INVAL;

    /* Reject aliasing between INOUT outputs (tokens=8, state=9) and any other operand. */
    for (int out_i = 8; out_i <= 9; ++out_i) {
        const uintptr_t ox = reinterpret_cast<uintptr_t>(t[out_i].data);
        for (int j = 0; j < 10; ++j) {
            if (j == out_i || !t[j].data || bytes[j] == 0) continue;
            const uintptr_t yx = reinterpret_cast<uintptr_t>(t[j].data);
            if (ox < yx + bytes[j] && yx < ox + bytes[out_i]) return RAD_E_INVAL;
        }
    }

    c.cand     = static_cast<const int32_t*>(t[0].data);
    c.unary    = static_cast<const float*>(t[1].data);
    c.hp       = static_cast<const uint16_t*>(t[2].data);
    c.anchor   = static_cast<const int32_t*>(t[3].data);
    c.pred     = static_cast<const uint16_t*>(t[4].data);
    c.succ     = static_cast<const uint16_t*>(t[5].data);
    c.card     = static_cast<const int32_t*>(t[6].data);
    c.draw     = static_cast<const uint32_t*>(t[7].data);
    c.tokens   = static_cast<int32_t*>(t[8].data);
    c.state    = static_cast<uint32_t*>(st.data);
    c.st_round = st.stride[0];
    c.st_row   = st.stride[1];
    *out = c;
    return RAD_OK;
}

/* ------------------------------------------------------------------ shared device row helpers */

__device__ __forceinline__ void bw_propose_row(const BwMtpCoupleProposeCall& c, int64_t row) {
    RadMtpCoupleState s {};
    s.draw = *reinterpret_cast<const RadMtpCoupleDraw*>(c.draw + row * c.ld_draw);
    int32_t* idx = c.idx + row * c.ld_idx;
    s.round = c.round;
    s.x = idx[0];
    for (int i = 0; i < 8; ++i) s.ids[i] = -1;
    if (s.draw.mode == 1) {
        s.status = -1;
        const float* val = c.val + row * c.ld_val;
        float kv[8];
        if (c.q_temp != 1.0f) {
            for (int i = 0; i < 8; ++i) kv[i] = val[i] / c.q_temp;
            val = kv;
        }
        if (s.draw.card == c.card[row] &&
            rad_mtp_couple_build_q(idx, val, c.vocab, &s)) {
            const double u = rad_spechub_uniform(s.draw.seed, s.draw.base,
                                                 RAD_MTP_COUPLE_KEY_DRAFT + static_cast<uint64_t>(c.round));
            s.x = s.ids[rad_mtp_couple_pick(s, u)];
            s.status = 1;
            idx[0] = s.x;
        } else {
            s.count = 0;
            for (int i = 0; i < 8; ++i) { s.ids[i] = -1; s.q[i] = 0; }
        }
    }
    *reinterpret_cast<RadMtpCoupleState*>(c.state + (c.round - 1) * c.st_round + row * c.st_row) = s;
    if (c.tokens) c.tokens[row * c.ld_tok] = s.x;
    if (c.prev)   c.prev[row * c.ld_prev]  = s.x;
}

__device__ __forceinline__ bool bw_block_row_ok(const RadMtpCoupleState& s0,
                                                const RadMtpCoupleState& s,
                                                const RadSampleParams& p0,
                                                const RadSampleParams& p,
                                                int i, int g, int64_t vocab) {
    return s.status == 1 && s.blk == g && s.round == i + 1 && s.nkids <= 1 &&
           !(p.flags & RAD_SP_GREEDY) && s.draw.seed == p.seed && p.seed == p0.seed &&
           s.draw.seq == s0.draw.seq && s.pos == p.pos && p.pos == p0.pos + static_cast<uint64_t>(i) &&
           s.pos == s0.pos + static_cast<uint64_t>(i) && rad_mtp_couple_state_valid(s, vocab);
}

__device__ __forceinline__ void bw_block_write(const BwMtpCoupleVerifyCall& c, int64_t row,
                                               const RadMtpCoupleState* st, int tau, int g,
                                               int32_t y) {
    for (int i = 0; i < tau; ++i) c.token[(row + i) * c.ld[4]] = st[i].x;
    if (tau < g) c.token[(row + tau) * c.ld[4]] = y;
}

/* Keep the 3 serial fallback verifiers __noinline__ so ptxas on sm_120 never fuses all 3 FP64
 * routines + bw_block_verify_cta into one giant register-starved kernel frame. */
__device__ __noinline__ void bw_verify_row_rheo(const BwMtpCoupleVerifyCall& c, int64_t row,
                                                const RadMtpCoupleState& s, uint64_t seed, uint64_t pos) {
    int32_t out = -1;
    if (rad_mtp_rrs_decide_rheo(s, c.idx + row * c.ld[0], c.val + row * c.ld[1], c.n_cand, c.vocab,
                                seed, pos, &out))
        c.token[row * c.ld[4]] = out;
}

__device__ __noinline__ void bw_verify_row_rrs(const BwMtpCoupleVerifyCall& c, int64_t row,
                                               const RadMtpCoupleState& s, uint64_t seed, uint64_t pos) {
    int32_t out = -1;
    if (rad_mtp_rrs_decide(s, c.idx + row * c.ld[0], c.val + row * c.ld[1], c.n_cand, c.vocab,
                           seed, pos, &out))
        c.token[row * c.ld[4]] = out;
}

__device__ __noinline__ void bw_verify_row_couple(const BwMtpCoupleVerifyCall& c, int64_t row,
                                                  const RadMtpCoupleState& s, uint64_t seed, uint64_t pos) {
    int32_t out = -1;
    const double u_acc = rad_spechub_uniform(seed, pos, RAD_SAMPLE_KEY_ACCEPT);
    const double u_res = rad_spechub_uniform(seed, pos, RAD_SAMPLE_KEY_RESID);
    if (rad_mtp_couple_decide(s, c.idx + row * c.ld[0], c.val + row * c.ld[1], c.n_cand, c.vocab,
                              u_acc, u_res, &out))
        c.token[row * c.ld[4]] = out;
}

__device__ __noinline__ void bw_couple_verify_row(const BwMtpCoupleVerifyCall& c, int64_t row) {
    const auto& s = *reinterpret_cast<const RadMtpCoupleState*>(c.state + row * c.ld[3]);
    if (s.status != 1) return;
    const auto& p = *reinterpret_cast<const RadSampleParams*>(c.params + row * c.ld[2]);
    if ((p.flags & RAD_SP_GREEDY) || s.draw.seed != p.seed || s.pos != p.pos ||
        !rad_mtp_couple_state_valid(s, c.vocab))
        return;
    if (s.blk >= 1) return;
    const uint64_t seed = p.seed;
    const uint64_t pos  = p.pos;
    if (s.scheme != 0) { bw_verify_row_rheo(c, row, s, seed, pos); return; }
    if (s.nkids >= 2)  { bw_verify_row_rrs(c, row, s, seed, pos);  return; }
    bw_verify_row_couple(c, row, s, seed, pos);
}

__device__ __forceinline__ bool bw_trav_eligible(const RadMtpCoupleState& s,
                                                 const RadSampleParams& p, int64_t vocab) {
    return s.status == 1 && !(p.flags & RAD_SP_GREEDY) && s.draw.seed == p.seed && s.pos == p.pos &&
           rad_mtp_couple_state_valid(s, vocab);
}

/* ------------------------------------------------------------------ 1. mtp_couple_propose */

__global__ void bw_spechub_propose_kernel(
    int32_t* idx, const float* val, const int32_t* card, const uint32_t* draw, uint32_t* state,
    int64_t M, int64_t vocab, int64_t ld_idx, int64_t ld_val, int64_t ld_draw,
    int64_t st_round, int64_t st_row, int round, float q_temp,
    int32_t* tokens, int32_t* prev, int64_t ld_tok, int64_t ld_prev) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= M) return;
    BwMtpCoupleProposeCall c { idx, val, card, draw, state, M, vocab,
                               ld_idx, ld_val, ld_draw, st_round, st_row, round,
                               q_temp, tokens, prev, ld_tok, ld_prev };
    bw_propose_row(c, row);
}

/* ------------------------------------------------------------------ 2. mtp_couple_verify */

constexpr int     kSpecThreads = 128;
constexpr int64_t kSpecMaxCand = 1024;
static_assert(kSpecThreads == RAD_MTP_BLOCK_LANES && RAD_MTP_BLOCK_WAVE == 32, "block tree shape");

__device__ void bw_couple_live(const int32_t* ids, const float* val, int64_t n, int64_t vocab,
                               short* lj, int* n_live, int* valid, float* top) {
    __shared__ int   wcnt[kSpecThreads / 32], wbad[kSpecThreads / 32], sbase;
    __shared__ float wmax[kSpecThreads / 32];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) sbase = 0;
    int bad = 0;
    float mx = -INFINITY;
    for (int64_t c0 = 0; c0 < n; c0 += kSpecThreads) {
        const int64_t j = c0 + tid;
        bool live = false;
        if (j < n) {
            const int32_t id = ids[j];
            const float   v  = val[j];
            if (id >= 0) {
                if (id >= vocab || v != v || v == INFINITY) bad = 1;
                else if (v > mx) mx = v;
                live = (v != -INFINITY);
            }
        }
        const uint32_t ball = __ballot_sync(0xFFFFFFFFu, live);
        const uint32_t mask_lo = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int below = __popc(ball & mask_lo);
        if (lane == 0) wcnt[wave] = __popc(ball);
        __syncthreads();
        int off = sbase, tot = 0;
        for (int w = 0; w < kSpecThreads / 32; ++w) {
            if (w < wave) off += wcnt[w];
            tot += wcnt[w];
        }
        if (live) lj[off + below] = static_cast<short>(j);
        __syncthreads();
        if (tid == 0) sbase += tot;
    }
    for (int d = 16; d > 0; d >>= 1) {
        bad |= __shfl_xor_sync(0xFFFFFFFFu, bad, d);
        mx   = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
    }
    if (lane == 0) { wbad[wave] = bad; wmax[wave] = mx; }
    __syncthreads();
    if (tid == 0) {
        int b = 0;
        float m = -INFINITY;
        for (int w = 0; w < kSpecThreads / 32; ++w) { b |= wbad[w]; m = fmaxf(m, wmax[w]); }
        *valid  = !b;
        *top    = m;
        *n_live = sbase;
    }
    __syncthreads();
}

struct BwLiveCands {
    const int32_t* ids; const short* lj; const double* w; const unsigned char* k; int L;
    template <class F> __host__ __device__ void each(F&& f) const {
        for (int i = 0; i < L; ++i)
            if (!f(ids[lj[i]], w[i], static_cast<int>(k[i]))) return;
    }
};

__device__ void bw_block_verify_cta(const BwMtpCoupleVerifyCall& c, int64_t row) {
    constexpr int kW = kSpecThreads / 32;
    __shared__ RadMtpCoupleState sst[RAD_MTP_BLOCK_MAX];
    __shared__ RadBlockStat      sstat[RAD_MTP_BLOCK_MAX];
    __shared__ RadBlockPlan      plan;
    __shared__ float             wmax[RAD_MTP_BLOCK_MAX][kW];
    __shared__ int               wbad[RAD_MTP_BLOCK_MAX][kW];
    __shared__ double            wacc[RAD_MTP_BLOCK_MAX][kW][10];
    __shared__ RadBlockLane      lanes[kSpecThreads];
    __shared__ int               g_s, ok_s, tau_s;
    __shared__ int32_t           y_s;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) {
        const auto& s0 = *reinterpret_cast<const RadMtpCoupleState*>(c.state + row * c.ld[3]);
        g_s  = s0.blk;
        ok_s = (s0.round == 1 && g_s >= 1 && g_s <= RAD_MTP_BLOCK_MAX && row + g_s <= c.M) ? 1 : 0;
        if (ok_s) {
            const auto& p0 = *reinterpret_cast<const RadSampleParams*>(c.params + row * c.ld[2]);
            for (int i = 0; i < g_s && ok_s; ++i) {
                sst[i] = *reinterpret_cast<const RadMtpCoupleState*>(c.state + (row + i) * c.ld[3]);
                const auto& p = *reinterpret_cast<const RadSampleParams*>(c.params + (row + i) * c.ld[2]);
                ok_s = bw_block_row_ok(sst[0], sst[i], p0, p, i, g_s, c.vocab) ? 1 : 0;
            }
        }
    }
    __syncthreads();
    if (!ok_s) return;
    const int g = g_s;
    const int64_t n = c.n_cand;
    for (int i = 0; i < g; ++i) {
        const int32_t* ids = c.idx + (row + i) * c.ld[0];
        const float*   val = c.val + (row + i) * c.ld[1];
        int bad = 0;
        float mx = -INFINITY;
        for (int64_t j = tid; j < n; j += kSpecThreads) {
            const int32_t id = ids[j];
            const float   v  = val[j];
            if (id >= 0) {
                if (id >= c.vocab || v != v || v == INFINITY) bad = 1;
                else if (v > mx) mx = v;
            }
        }
        for (int d = 16; d > 0; d >>= 1) {
            bad |= __shfl_xor_sync(0xFFFFFFFFu, bad, d);
            mx   = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
        }
        if (lane == 0) { wbad[i][wave] = bad; wmax[i][wave] = mx; }
    }
    __syncthreads();
    for (int i = 0; i < g; ++i) {
        const int32_t* ids = c.idx + (row + i) * c.ld[0];
        const float*   val = c.val + (row + i) * c.ld[1];
        float top = wmax[i][0];
        int   bad = wbad[i][0];
        for (int w = 1; w < kW; ++w) { top = fmaxf(top, wmax[i][w]); bad |= wbad[i][w]; }
        if (bad || top == -INFINITY) return;
        RadBlockAcc a;
        for (int k = 0; k < 10; ++k) a.v[k] = 0.0;
        for (int64_t j = tid; j < n; j += kSpecThreads)
            if (rad_mtp_block_live(ids[j], val[j])) rad_mtp_block_acc_add(&a, sst[i], ids[j], val[j], top);
        for (int d = 16; d > 0; d >>= 1)
            for (int k = 0; k < 10; ++k) a.v[k] = a.v[k] + __shfl_xor_sync(0xFFFFFFFFu, a.v[k], d);
        if (lane == 0)
            for (int k = 0; k < 10; ++k) wacc[i][wave][k] = a.v[k];
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 0; i < g && ok_s; ++i) {
            RadBlockAcc t;
            for (int k = 0; k < 10; ++k)
                t.v[k] = (wacc[i][0][k] + wacc[i][1][k]) + (wacc[i][2][k] + wacc[i][3][k]);
            float top = wmax[i][0];
            for (int w = 1; w < kW; ++w) top = fmaxf(top, wmax[i][w]);
            if (!rad_mtp_block_stat_from(t, 1, top, sst[i], &sstat[i])) ok_s = 0;
        }
        if (ok_s) {
            const auto& p0 = *reinterpret_cast<const RadSampleParams*>(c.params + row * c.ld[2]);
            rad_mtp_block_plan(sst, sstat, g, &plan);
            tau_s = rad_mtp_block_tau(plan, p0.seed, p0.pos);
        }
        y_s = -1;
    }
    __syncthreads();
    if (!ok_s) return;
    const int tau = tau_s;
    const auto& p0 = *reinterpret_cast<const RadSampleParams*>(c.params + row * c.ld[2]);
    if (tau < g) {
        const int32_t* ids = c.idx + (row + tau) * c.ld[0];
        const float*   val = c.val + (row + tau) * c.ld[1];
        float top = wmax[tau][0];
        for (int w = 1; w < kW; ++w) top = fmaxf(top, wmax[tau][w]);
        RadBlockLane a { 0.0, 0.0, -1, -1 };
        for (int64_t j = tid; j < n; j += kSpecThreads)
            if (rad_mtp_block_live(ids[j], val[j]))
                rad_mtp_block_lane_add(&a, sst[tau], sstat[tau], plan.p[tau], ids[j], val[j], top);
        lanes[tid] = a;
        __syncthreads();
        if (tid == 0) {
            const RadBlockRow r { ids, val, n, 1, top };
            if (!rad_mtp_block_resid_walk(r, sst[tau], sstat[tau], plan.p[tau],
                                          rad_spechub_uniform(p0.seed, p0.pos + static_cast<uint64_t>(tau),
                                                              RAD_SAMPLE_KEY_RESID),
                                          lanes, &y_s))
                ok_s = 0;
        }
        __syncthreads();
        if (!ok_s) return;
    }
    if (tid == 0) bw_block_write(c, row, sst, tau, g, y_s);
}

/* Above kSpecMaxCand, bw_block_verify_cta still works in parallel for ANY n_cand with ~7 KB shared
 * memory and 0 stack (avoiding rad_mtp_block_decide's 17.8 KB per-thread stack frame that exceeds
 * CUDA's default 1 KB stack limit). Non-block rows run on thread 0 with <256 B stack. */
__global__ __launch_bounds__(kSpecThreads) void bw_spechub_verify_wide_kernel(
    const int32_t* idx, const float* values, const uint32_t* params,
    const uint32_t* state, int32_t* token, int64_t M, int64_t n_cand, int64_t vocab,
    int64_t ld0, int64_t ld1, int64_t ld2, int64_t ld3, int64_t ld4) {
    BwMtpCoupleVerifyCall c { idx, values, params, state, token, M, n_cand, vocab,
                              { ld0, ld1, ld2, ld3, ld4 } };
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) return;
    __shared__ int eligible, is_blk;
    const auto& s = *reinterpret_cast<const RadMtpCoupleState*>(c.state + row * c.ld[3]);
    const auto& p = *reinterpret_cast<const RadSampleParams*>(c.params + row * c.ld[2]);
    if (threadIdx.x == 0) {
        eligible = (s.status == 1 && !(p.flags & RAD_SP_GREEDY) && s.draw.seed == p.seed &&
                    s.pos == p.pos && rad_mtp_couple_state_valid(s, c.vocab)) ? 1 : 0;
        is_blk   = (eligible && s.blk >= 1) ? 1 : 0;
    }
    __syncthreads();
    if (!eligible) return;
    if (is_blk) {
        bw_block_verify_cta(c, row);
        return;
    }
    if (threadIdx.x == 0) bw_couple_verify_row(c, row);
}

__global__ __launch_bounds__(kSpecThreads) void bw_spechub_verify_kernel(
    const int32_t* idx, const float* values, const uint32_t* params,
    const uint32_t* state, int32_t* token, int64_t M, int64_t n_cand, int64_t vocab,
    int64_t ld0, int64_t ld1, int64_t ld2, int64_t ld3, int64_t ld4) {
    BwMtpCoupleVerifyCall c { idx, values, params, state, token, M, n_cand, vocab,
                              { ld0, ld1, ld2, ld3, ld4 } };
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) return;

    __shared__ double weight[kSpecMaxCand], mass[kSpecMaxCand], pq[8], sum;
    __shared__ short  lj[kSpecMaxCand];
    __shared__ float  top;
    __shared__ int    eligible, nl, valid, first[8], ix, dominated;

    const auto& s = *reinterpret_cast<const RadMtpCoupleState*>(c.state + row * c.ld[3]);
    const auto& p = *reinterpret_cast<const RadSampleParams*>(c.params + row * c.ld[2]);
    const int32_t* ids = c.idx + row * c.ld[0];
    const float*   val = c.val + row * c.ld[1];

    if (threadIdx.x == 0)
        eligible = (s.status == 1 && !(p.flags & RAD_SP_GREEDY) && s.draw.seed == p.seed &&
                    s.pos == p.pos && rad_mtp_couple_state_valid(s, c.vocab)) ? 1 : 0;
    __syncthreads();
    if (!eligible) return;

    if (s.blk >= 1) {
        bw_block_verify_cta(c, row);
        return;
    }
    if (s.scheme != 0) {
        if (threadIdx.x == 0) bw_couple_verify_row(c, row);
        return;
    }

    bw_couple_live(ids, val, c.n_cand, c.vocab, lj, &nl, &valid, &top);
    if (!valid || top == -INFINITY) return;
    const int L = nl;
    for (int i = threadIdx.x; i < L; i += blockDim.x)
        weight[i] = ::exp(static_cast<double>(val[lj[i]]) - static_cast<double>(top));

    if (s.nkids >= 2) {
        __shared__ unsigned char kslot[kSpecMaxCand];
        __shared__ double        pq_x[8], sum_x;
        for (int i = threadIdx.x; i < L; i += blockDim.x) {
            const int32_t id = ids[lj[i]];
            int k = 0;
            while (k < s.count && id != s.ids[k]) ++k;
            kslot[i] = static_cast<unsigned char>(k);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int32_t out = -1;
            if (rad_mtp_rrs_decide_over(s, BwLiveCands { ids, lj, weight, kslot, L },
                                        p.seed, p.pos, &out, pq_x, &sum_x))
                c.token[row * c.ld[4]] = out;
        }
        return;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum = 0.0;
        for (int k = 0; k < s.count; ++k) { pq[k] = 0.0; first[k] = -1; }
        for (int i = 0; i < L; ++i) {
            const int32_t id = ids[lj[i]];
            const double  w  = weight[i];
            sum += w;
            for (int k = 0; k < s.count; ++k) {
                if (id == s.ids[k]) {
                    if (first[k] < 0) first[k] = i;
                    pq[k] += w;
                    break;
                }
            }
        }
        if (!(sum > 0.0) || !rad_spechub_finite(sum)) eligible = 0;
        if (eligible) {
            ix = -1;
            dominated = 1;
            for (int k = 0; k < s.count; ++k) {
                pq[k] /= sum;
                dominated = (dominated && pq[k] >= s.q[k]) ? 1 : 0;
                if (s.ids[k] == s.x) ix = k;
            }
            if (ix < 0) eligible = 0;
        }
    }
    __syncthreads();
    if (!eligible) return;

    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        const int32_t id = ids[lj[i]];
        double m = 0.0;
        bool in_q = false;
        for (int k = 0; k < s.count; ++k) {
            if (s.ids[k] == id) {
                in_q = true;
                if (first[k] == i) m = rad_spechub_positive(pq[k] - s.q[k]);
                break;
            }
        }
        if (!in_q) m = weight[i] / sum;
        mass[i] = m;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;

    double resid = 0.0;
    for (int i = 0; i < L; ++i) resid += mass[i];
    int32_t out = -1;
    const double u_resid = rad_spechub_uniform(p.seed, p.pos, RAD_SAMPLE_KEY_RESID);
    if (!dominated && !(resid > 0.0 && rad_spechub_finite(resid))) {
        double cdf = u_resid * sum;
        for (int i = 0; i < L; ++i) {
            const double w = weight[i];
            if (w > 0.0) { out = ids[lj[i]]; cdf -= w; if (cdf < 0.0) break; }
        }
    } else if (pq[ix] >= s.q[ix] ||
               rad_spechub_uniform(p.seed, p.pos, RAD_SAMPLE_KEY_ACCEPT) * s.q[ix] < pq[ix]) {
        out = s.x;
    } else {
        double cdf = u_resid * resid;
        for (int i = 0; i < L; ++i) {
            const int32_t id = ids[lj[i]];
            if (id == s.x) continue;
            const double m = mass[i];
            if (m > 0.0) { out = id; cdf -= m; if (cdf < 0.0) break; }
        }
    }
    c.token[row * c.ld[4]] = out;
}

/* ------------------------------------------------------------------ 3. dflash_couple_propose */

constexpr int kDfCoupleThreads = RAD_DFLASH_COUPLE_MAX_K * RAD_DFLASH_EDGE_PARTS;  /* 256 */

__global__ __launch_bounds__(kDfCoupleThreads) void bw_spechub_dflash_couple_kernel(
    const int32_t* cand, const float* unary, const uint16_t* hp, const int32_t* anchor,
    const uint16_t* pred, const uint16_t* succ, const int32_t* card, const uint32_t* draw,
    int32_t* tokens, uint32_t* state, int64_t steps, int64_t K, int64_t R, int64_t vocab,
    int64_t astr, int64_t ld_cand, int64_t ld_unary, int64_t ld_hp, int64_t ld_draw,
    int64_t ld_tok, int64_t st_round, int64_t st_row, float q_temp) {
    __shared__ float   sa[RAD_DFLASH_COUPLE_MAX_R];
    __shared__ float   part[kDfCoupleThreads];
    __shared__ float   sc[RAD_DFLASH_COUPLE_MAX_K];
    __shared__ int32_t sid[RAD_DFLASH_COUPLE_MAX_K];
    __shared__ int32_t spid;
    __shared__ int32_t lid[8], slot_id[8];
    __shared__ float   lv[8], slot_v[8];
    __shared__ int     sn;
    __shared__ float   stop;
    __shared__ double  w[8], wq[8], ssum;
    __shared__ RadMtpCoupleState sst;

    const int64_t s   = static_cast<int64_t>(blockIdx.x);
    const int     tid = threadIdx.x;
    const RadMtpCoupleDraw d = *reinterpret_cast<const RadMtpCoupleDraw*>(draw + s * ld_draw);
    int32_t*  tok = tokens + s * ld_tok;
    uint32_t* st0 = state + s * st_row;
    if (d.mode != 1) {
        if (tid == 0) {
            for (int64_t l = 0; l < steps; ++l)
                (void)rad_dflash_couple_step(sc, sid, static_cast<int>(K), q_temp, d, false,
                                             static_cast<int>(l) + 1, vocab, tok[l],
                                             reinterpret_cast<RadMtpCoupleState*>(st0 + l * st_round));
        }
        return;
    }

    const bool card_ok = (d.card == card[s]);
    if (tid == 0) spid = anchor[s * astr];
    __syncthreads();

    const int  c        = tid / RAD_DFLASH_EDGE_PARTS;
    const int  j        = tid % RAD_DFLASH_EDGE_PARTS;
    const bool wide_aln = (R == 32 * RAD_DFLASH_EDGE_PARTS) &&
                          ((reinterpret_cast<uintptr_t>(succ) & 15u) == 0u);

    for (int64_t l = 0; l < steps; ++l) {
        const int64_t row   = s * steps + l;
        const int32_t id    = (c < K) ? cand[row * ld_cand + c] : -1;
        const bool    id_ok = (id >= 0 && id < vocab);
        uint4 v[4] = {};
        if (id_ok && wide_aln) {
            const uint4* src = reinterpret_cast<const uint4*>(succ + static_cast<int64_t>(id) * R + j * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = src[i];
        }
        const float   un  = (tid < K) ? unary[row * ld_unary + tid] : 0.0f;
        const int32_t pid = spid;
        const bool    ok  = (pid >= 0 && pid < vocab);
        for (int64_t r = tid; r < R; r += kDfCoupleThreads)
            sa[r] = ok ? rad_dflash_bf2f(pred[static_cast<int64_t>(pid) * R + r]) *
                             (hp ? rad_dflash_bf2f(hp[row * ld_hp + r]) : 1.0f)
                       : 0.0f;
        __syncthreads();

        if (c < K) {
            float pv = 0.0f;
            if (id_ok) {
                if (wide_aln) {
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(v);
                    const float*    a = sa + j * 32;
#pragma unroll
                    for (int r = 0; r < 32; ++r) pv = fmaf(a[r], rad_dflash_bf2f(h[r]), pv);
                } else {
                    pv = rad_dflash_edge_part(sa, succ + static_cast<int64_t>(id) * R, R, j);
                }
            }
            part[tid] = pv;
            if (j == 0) sid[c] = id;
        }
        __syncthreads();

        if (tid < K) {
            float acc = 0.0f;
            if (sid[tid] >= 0 && sid[tid] < vocab) {
                for (int q = 0; q < RAD_DFLASH_EDGE_PARTS; ++q)
                    acc += part[tid * RAD_DFLASH_EDGE_PARTS + q];
            }
            sc[tid] = un + acc;
        }
        if (tid < 8) slot_id[tid] = -2;
        __syncthreads();

        RadMtpCoupleState* so = reinterpret_cast<RadMtpCoupleState*>(st0 + l * st_round);
        if (tid < K) {
            const int32_t cid = sid[tid];
            const float   cv  = sc[tid];
            if (cid >= 0 && cid < vocab && cv == cv) {
                int rank = 0;
                for (int k = 0; k < K; ++k) {
                    const int32_t ik = sid[k];
                    const float   vk = sc[k];
                    rank += (ik >= 0 && ik < vocab && vk == vk && (vk > cv || (vk == cv && k < tid))) ? 1 : 0;
                }
                if (rank < 8) { slot_id[rank] = cid; slot_v[rank] = cv / q_temp; }
            }
        }
        __syncthreads();

        if (tid == 0) {
            sn = -1;
            if (card_ok) {
                int  live = 0;
                bool bad  = false;
                for (int n = 0; n < 8 && slot_id[n] != -2; ++n) {
                    const float vv = slot_v[n];
                    if (vv == INFINITY) { bad = true; break; }
                    if (vv == -INFINITY) continue;
                    for (int i = 0; i < live; ++i) bad = bad || (lid[i] == slot_id[n]);
                    if (bad) break;
                    lid[live]  = slot_id[n];
                    lv[live++] = vv;
                }
                if (!bad && live > 0) {
                    float top_v = lv[0];
                    for (int i = 1; i < live; ++i)
                        if (lv[i] > top_v) top_v = lv[i];
                    stop = top_v;
                    sn   = live;
                }
            }
        }
        __syncthreads();

        if (tid < 8 && tid < sn)
            w[tid] = ::exp(static_cast<double>(lv[tid]) - static_cast<double>(stop));
        __syncthreads();

        if (tid == 0 && sn > 0) {
            double sum = 0.0;
            for (int i = 0; i < sn; ++i) sum += w[i];
            ssum = sum;
        }
        __syncthreads();

        if (tid < 8 && tid < sn) wq[tid] = w[tid] / ssum;
        __syncthreads();

        if (tid == 0) {
            RadMtpCoupleState& st = sst;
            st.draw   = d;
            st.pos    = 0;
            st.round  = static_cast<int>(l) + 1;
            st.status = -1;
            st.count  = 0;
            st.nkids  = 0;
            st.scheme = 0;
            st.blk    = 0;
            st.pad_   = 0;
            for (int i = 0; i < 8; ++i) { st.ids[i] = -1; st.q[i] = 0.0; }
            for (int i = 0; i < sn; ++i) {
                if (wq[i] > 0.0) { st.ids[st.count] = lid[i]; st.q[st.count++] = wq[i]; }
            }
            if (st.count > 0) {
                const double u = rad_spechub_uniform(d.seed, d.base,
                                                     RAD_MTP_COUPLE_KEY_DRAFT + static_cast<uint64_t>(l + 1));
                st.x      = st.ids[rad_mtp_couple_pick(st, u)];
                st.status = 1;
            } else {
                st.count = 0;
                for (int i = 0; i < 8; ++i) { st.ids[i] = -1; st.q[i] = 0.0; }
                int   best = 0;
                float bv   = -INFINITY;
                for (int k = 0; k < K; ++k)
                    if (sc[k] > bv) { bv = sc[k]; best = k; }
                st.x = sid[best];
            }
            tok[l] = st.x;
            spid   = st.x;
        }
        __syncthreads();

        if (tid < static_cast<int>(RAD_MTP_COUPLE_STATE_WORDS))
            reinterpret_cast<uint32_t*>(so)[tid] = reinterpret_cast<const uint32_t*>(&sst)[tid];
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ 4. mtp_trav_verify */

__device__ __forceinline__ uint64_t tv_xor_add(uint64_t v, int d) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), d);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), d);
    return v + ((static_cast<uint64_t>(hi) << 32) | lo);
}

__device__ __forceinline__ uint64_t tv_wave_sum(uint64_t v) {
    v = tv_xor_add(v, 16); v = tv_xor_add(v, 8); v = tv_xor_add(v, 4);
    v = tv_xor_add(v, 2);  v = tv_xor_add(v, 1);
    return v;
}

__device__ __forceinline__ uint32_t tv_wave_or(uint32_t v) {
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float tv_wave_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ int32_t tv_lane0(int32_t v) {
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ float tv_lane0f(float v) {
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ uint32_t tv_wave_prefix(uint32_t x, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, x, d);
        if (lane >= d) x += up;
    }
    return x;
}

constexpr int kTravRows  = RAD_MTP_TRAV_MAX_ROWS;
static_assert(kTravRows <= 64, "bw_trav_request bitmask assumes RAD_MTP_TRAV_MAX_ROWS <= 64");
constexpr int kTravWaves = kSpecThreads / 32;
constexpr int kTravPer   = 8;

struct BwTravArgs {
    const int32_t*  idx;
    const float*    val;
    const uint32_t* params;
    const uint32_t* state;
    int32_t*        token;
    const int32_t*  topo;
    uint32_t        M, n_cand, vocab, ld0, ld1, ld2, ld3, ld4, ld_topo;
};

struct BwTvBatch {
    int32_t id[kTravPer];
    float   v[kTravPer];
};

__device__ __forceinline__ bool bw_tv_load(const int32_t* ids, const float* val, int lane,
                                           uint32_t p0, uint32_t n, bool full, BwTvBatch* c) {
    const uint32_t j = static_cast<uint32_t>(lane) + 32u * p0;
    bool on = false;
    if (full) {
#pragma unroll
        for (int i = 0; i < kTravPer; ++i) {
            c->id[i] = ids[j + 32u * i];
            on = on || (c->id[i] >= 0);
        }
    } else {
#pragma unroll
        for (int i = 0; i < kTravPer; ++i) {
            c->id[i] = -1;
            if (j + 32u * i < n) c->id[i] = ids[j + 32u * i];
            on = on || (c->id[i] >= 0);
        }
    }
#pragma unroll
    for (int i = 0; i < kTravPer; ++i) c->v[i] = -INFINITY;
    if (!__ballot_sync(0xFFFFFFFFu, on)) return false;
    if (full) {
#pragma unroll
        for (int i = 0; i < kTravPer; ++i) c->v[i] = val[j + 32u * i];
    } else {
#pragma unroll
        for (int i = 0; i < kTravPer; ++i)
            if (j + 32u * i < n) c->v[i] = val[j + 32u * i];
    }
    return true;
}

__device__ __forceinline__ void bw_trav_request(const BwTravArgs& c, uint32_t row) {
    __shared__ RadTravTree T;
    __shared__ int32_t     s_tok[kTravRows];
    __shared__ int         s_path[RAD_MTP_TRAV_MAX_DEPTH + 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint32_t avail = (c.M - row < static_cast<uint32_t>(kTravRows))
                               ? (c.M - row)
                               : static_cast<uint32_t>(kTravRows);
    const uint32_t nc    = c.n_cand;
    const uint32_t npass = (nc + 31u) / 32u;
    const int      qb    = rad_mtp_trav_qbits(nc);

    uint64_t has = 1;
    for (uint32_t u0 = 0; u0 < avail; u0 += 32) {
        const uint32_t u = u0 + static_cast<uint32_t>(lane);
        bool in = false;
        if (u >= 1 && u < avail) in = (c.topo[static_cast<uint64_t>(row + u) * c.ld_topo] >= 0);
        has |= static_cast<uint64_t>(__ballot_sync(0xFFFFFFFFu, in)) << u0;
    }
    const int n = (~has) ? (__ffsll(static_cast<long long>(~has)) - 1) : 64;

    for (int v = wave; v < n; v += kTravWaves) {
        const uint64_t rr = static_cast<uint64_t>(row) + static_cast<uint32_t>(v);
        int elig = 0, nkv = 0;
        int32_t cid[8];
        for (int k = 0; k < 8; ++k) cid[k] = -1;
        if (lane == 0) {
            s_tok[v] = c.topo[rr * c.ld_topo + 1];
            const RadMtpCoupleState s = *reinterpret_cast<const RadMtpCoupleState*>(c.state + rr * c.ld3);
            const RadSampleParams   p = *reinterpret_cast<const RadSampleParams*>(c.params + rr * c.ld2);
            double q[8] = {};
            int nk = 0, nt = -1, tail = 0, swap = 0;
            elig = (bw_trav_eligible(s, p, c.vocab) &&
                    rad_mtp_trav_canon(s, 0, cid, q, &nk, &nt, &tail, &swap)) ? 1 : 0;
            for (int k = 0; k < 8; ++k) {
                if (!elig) cid[k] = -1;
                T.ids[v][k] = cid[k];
                T.qr[v][k]  = elig ? q[k] : 0.0;
            }
            nkv       = elig ? nk : 0;
            T.nk[v]   = nkv;
            T.nt[v]   = nt;
            T.tail[v] = tail;
            T.ci[v]   = 0;
        }
        elig = tv_lane0(elig);
        nkv  = tv_lane0(nkv);
        int32_t sid[8];
        for (int k = 0; k < 8; ++k) sid[k] = tv_lane0(cid[k]);

        int chrow[8];
        for (int k = 0; k < 8; ++k) chrow[k] = -1;
        if (nkv > 0) {
            for (int u0 = v + 1; u0 < n; u0 += 32) {
                const int u = u0 + lane;
                int32_t upar = -2, utok = -1;
                if (u < n) {
                    upar = c.topo[(static_cast<uint64_t>(row) + static_cast<uint32_t>(u)) * c.ld_topo];
                    utok = c.topo[(static_cast<uint64_t>(row) + static_cast<uint32_t>(u)) * c.ld_topo + 1];
                }
                const bool under = (u < n && upar == static_cast<int32_t>(row + static_cast<uint32_t>(v)));
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t mk = __ballot_sync(0xFFFFFFFFu, under && utok == sid[k]);
                    if (mk && chrow[k] < 0 && k < nkv) chrow[k] = u0 + (__ffs(static_cast<int>(mk)) - 1);
                }
            }
        }
        if (lane == 0)
            for (int k = 0; k < 8; ++k) T.child[v][k] = chrow[k];

        const int32_t* ids = c.idx + rr * c.ld0;
        const float*   val = c.val + rr * c.ld1;
        float    top = -INFINITY;
        uint32_t bad = 0;
        uint64_t sum = 0, pk[8];
        for (int k = 0; k < 8; ++k) pk[k] = 0;
        if (elig) {
            for (uint32_t p0 = 0; p0 < npass; p0 += kTravPer) {
                BwTvBatch x;
                if (!bw_tv_load(ids, val, lane, p0, nc, 32u * (p0 + kTravPer) <= nc, &x)) continue;
#pragma unroll
                for (int i = 0; i < kTravPer; ++i) {
                    const bool on    = (x.id[i] >= 0);
                    const bool inval = on && (static_cast<uint32_t>(x.id[i]) >= c.vocab ||
                                              x.v[i] != x.v[i] || x.v[i] == INFINITY);
                    bad |= inval ? 1u : 0u;
                    top  = (on && !inval && x.v[i] > top) ? x.v[i] : top;
                }
            }
            top = tv_wave_max(top);
            bad = tv_wave_or(bad);
            if (!bad && top != -INFINITY) {
                for (uint32_t p0 = 0; p0 < npass; p0 += kTravPer) {
                    BwTvBatch x;
                    if (!bw_tv_load(ids, val, lane, p0, nc, 32u * (p0 + kTravPer) <= nc, &x)) continue;
#pragma unroll
                    for (int i = 0; i < kTravPer; ++i) {
                        const bool live = (x.id[i] >= 0 && x.v[i] != -INFINITY);
                        if (!__ballot_sync(0xFFFFFFFFu, live)) continue;
                        const uint64_t m = live ? rad_mtp_trav_mass(x.v[i], top, qb) : 0;
                        sum += m;
                        bool eq[8], anyeq = false;
#pragma unroll
                        for (int k = 0; k < 8; ++k) { eq[k] = live && (x.id[i] == sid[k]); anyeq = anyeq || eq[k]; }
                        if (__ballot_sync(0xFFFFFFFFu, anyeq)) {
#pragma unroll
                            for (int k = 0; k < 8; ++k) pk[k] += eq[k] ? m : 0;
                        }
                    }
                }
            }
            sum = tv_wave_sum(sum);
#pragma unroll
            for (int k = 0; k < 8; ++k) pk[k] = tv_wave_sum(pk[k]);
        }

        if (lane < 8) {
            const bool valid_node = (elig && !bad && top != -INFINITY && sum > 0);
            uint64_t on = 0, mine = 0;
            for (int k = 0; k < 8; ++k) { on += pk[k]; mine = (k == lane) ? pk[k] : mine; }
            const double dsum = valid_node ? rad_mtp_trav_u2d(sum) : 1.0;
            const double rk   = valid_node ? rad_mtp_trav_u2d(mine) / dsum : 0.0;
            T.m[v][lane] = rk;
            if (lane == 0) {
                const uint64_t off = sum - on;
                T.moff[v] = valid_node ? rad_mtp_trav_u2d(off) / dsum : 0.0;
                T.off[v]  = valid_node ? off : 0;
                T.top[v]  = top;
                T.ok[v]   = valid_node;
            }
        }
    }
    __syncthreads();
    if (wave != 0) return;

    int      kind = 0, fnode = 0;
    uint32_t want_lo = 0, want_hi = 0;
    float    ftop = 0.0f;
    int32_t  fid[8];
    for (int k = 0; k < 8; ++k) fid[k] = -1;
    if (lane == 0) {
        const auto& p0 = *reinterpret_cast<const RadSampleParams*>(c.params + static_cast<uint64_t>(row) * c.ld2);
        const uint64_t seed = p0.seed, pos0 = p0.pos;
        int np = 0;
        if (rad_mtp_trav_walk_tree(T, seed, pos0, s_path, &np)) {
            const int f = s_path[np - 1];
            for (int i = 0; i + 1 < np; ++i)
                c.token[(static_cast<uint64_t>(row) + static_cast<uint32_t>(s_path[i])) * c.ld4] =
                    s_tok[s_path[i + 1]];
            if (T.ok[f]) {
                const RadTravPick pk = rad_mtp_trav_final_pick(
                    T, f, rad_spechub_uniform(seed, pos0 + static_cast<uint64_t>(np - 1), RAD_SAMPLE_KEY_RESID));
                if (pk.kind == 1)
                    c.token[(static_cast<uint64_t>(row) + static_cast<uint32_t>(f)) * c.ld4] = T.ids[f][pk.slot];
                if (pk.kind == 2) {
                    kind    = 2;
                    fnode   = f;
                    want_lo = static_cast<uint32_t>(pk.t);
                    want_hi = static_cast<uint32_t>(pk.t >> 32);
                    ftop    = T.top[f];
                    for (int k = 0; k < 8; ++k) fid[k] = T.ids[f][k];
                }
            }
        }
    }
    if (tv_lane0(kind) != 2) return;

    {
        const int      f    = tv_lane0(fnode);
        const uint64_t want = (static_cast<uint64_t>(static_cast<uint32_t>(tv_lane0(static_cast<int32_t>(want_hi)))) << 32) |
                              static_cast<uint32_t>(tv_lane0(static_cast<int32_t>(want_lo)));
        const float    top  = tv_lane0f(ftop);
        int32_t sid[8];
        for (int k = 0; k < 8; ++k) sid[k] = tv_lane0(fid[k]);
        const uint64_t rr  = static_cast<uint64_t>(row) + static_cast<uint32_t>(f);
        const int32_t* ids = c.idx + rr * c.ld0;
        const float*   val = c.val + rr * c.ld1;
        uint64_t before = 0;
        bool     done   = false;
        for (uint32_t p0 = 0; p0 < npass && !done; p0 += kTravPer) {
            BwTvBatch x;
            if (!bw_tv_load(ids, val, lane, p0, nc, 32u * (p0 + kTravPer) <= nc, &x)) continue;
#pragma unroll
            for (int i = 0; i < kTravPer; ++i) {
                bool off = (x.id[i] >= 0 && x.v[i] != -INFINITY);
#pragma unroll
                for (int k = 0; k < 8; ++k) off = off && (x.id[i] != sid[k]);
                if (done || !__ballot_sync(0xFFFFFFFFu, off)) continue;
                const uint64_t m    = off ? rad_mtp_trav_mass(x.v[i], top, qb) : 0;
                const uint32_t plo  = tv_wave_prefix(static_cast<uint32_t>(m) & 0xffffffu, lane);
                const uint32_t phi  = tv_wave_prefix(static_cast<uint32_t>(m >> 24), lane);
                const uint64_t incl = (static_cast<uint64_t>(phi) << 24) + plo;
                const uint64_t all  = (static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, phi, 31)) << 24) +
                                      __shfl_sync(0xFFFFFFFFu, plo, 31);
                const uint64_t base = before + incl - m;
                const bool     mine = (m > 0 && want >= base && want - base < m);
                if (mine) c.token[rr * c.ld4] = x.id[i];
                done = (__ballot_sync(0xFFFFFFFFu, mine) != 0u);
                before += all;
            }
        }
    }
}

__global__ __launch_bounds__(kSpecThreads) void bw_spechub_trav_verify_kernel(
    const int32_t* idx, const float* values, const uint32_t* params, const uint32_t* state,
    int32_t* token, const int32_t* topo, uint32_t M, uint32_t n_cand, uint32_t vocab,
    uint32_t ld0, uint32_t ld1, uint32_t ld2, uint32_t ld3, uint32_t ld4, uint32_t ld_topo) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    if (topo[static_cast<uint64_t>(row) * ld_topo] >= 0) return;
    const BwTravArgs c { idx, values, params, state, token, topo, M, n_cand, vocab,
                         ld0, ld1, ld2, ld3, ld4, ld_topo };
    bw_trav_request(c, row);
}

}  /* namespace */

/* ------------------------------------------------------------------ C launch entrypoints */

extern "C" int bw_rad_mtp_couple_propose(const RadArgs* a, RadStream s) {
    BwMtpCoupleProposeCall c {};
    const int rc = bw_propose_args(a, &c);
    if (rc != RAD_OK) return rc;
    const int64_t grid = (c.M + 63) / 64;
    if (!bw::grid_fits_1d(grid)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mtp_couple_propose");
    bw_spechub_propose_kernel<<<static_cast<unsigned>(grid), 64, 0, bw::to_cuda_stream(s)>>>(
        c.idx, c.val, c.card, c.draw, c.state,
        c.M, c.vocab, c.ld_idx, c.ld_val, c.ld_draw, c.st_round, c.st_row, c.round,
        c.q_temp, c.tokens, c.prev, c.ld_tok, c.ld_prev);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mtp_couple_verify(const RadArgs* a, RadStream s) {
    BwMtpCoupleVerifyCall c {};
    const int rc = bw_verify_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (!bw::grid_fits_1d(c.M)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mtp_couple_verify");
    if (c.n_cand > kSpecMaxCand) {
        bw_spechub_verify_wide_kernel<<<static_cast<unsigned>(c.M), kSpecThreads, 0, bw::to_cuda_stream(s)>>>(
            c.idx, c.val, c.params, c.state, c.token,
            c.M, c.n_cand, c.vocab, c.ld[0], c.ld[1], c.ld[2], c.ld[3], c.ld[4]);
    } else {
        bw_spechub_verify_kernel<<<static_cast<unsigned>(c.M), kSpecThreads, 0, bw::to_cuda_stream(s)>>>(
            c.idx, c.val, c.params, c.state, c.token,
            c.M, c.n_cand, c.vocab, c.ld[0], c.ld[1], c.ld[2], c.ld[3], c.ld[4]);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_dflash_couple_propose(const RadArgs* a, RadStream s) {
    BwDflashCoupleCall c {};
    const int rc = bw_dflash_couple_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (!bw::grid_fits_1d(c.M)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_dflash_couple_propose");
    bw_spechub_dflash_couple_kernel<<<static_cast<unsigned>(c.M), kDfCoupleThreads, 0, bw::to_cuda_stream(s)>>>(
        c.cand, c.unary, c.hp, c.anchor, c.pred, c.succ, c.card, c.draw, c.tokens, c.state,
        c.steps, c.K, c.R, c.vocab, c.anchor_stride, c.ld_cand, c.ld_unary, c.ld_hp,
        c.ld_draw, c.ld_tok, c.st_round, c.st_row, c.q_temp);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mtp_trav_verify(const RadArgs* a, RadStream s) {
    BwMtpTravCall c {};
    const int rc = bw_trav_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (!bw::grid_fits_1d(c.v.M)) return RAD_E_SHAPE;
    for (int i = 0; i < 5; ++i)
        if (c.v.ld[i] < 0 || c.v.ld[i] > INT32_MAX) return RAD_E_UNSUPPORTED;
    if (c.ld_topo < 0 || c.ld_topo > INT32_MAX) return RAD_E_UNSUPPORTED;
    bw::drain_stale_error("bw_mtp_trav_verify");
    bw_spechub_trav_verify_kernel<<<static_cast<unsigned>(c.v.M), kSpecThreads, 0, bw::to_cuda_stream(s)>>>(
        c.v.idx, c.v.val, c.v.params, c.v.state, c.v.token, c.topo,
        static_cast<uint32_t>(c.v.M), static_cast<uint32_t>(c.v.n_cand), static_cast<uint32_t>(c.v.vocab),
        static_cast<uint32_t>(c.v.ld[0]), static_cast<uint32_t>(c.v.ld[1]), static_cast<uint32_t>(c.v.ld[2]),
        static_cast<uint32_t>(c.v.ld[3]), static_cast<uint32_t>(c.v.ld[4]), static_cast<uint32_t>(c.ld_topo));
    return bw::check_cuda(cudaGetLastError());
}
