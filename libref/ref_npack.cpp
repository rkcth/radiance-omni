/* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni npack v1 Universal Ring Bus Kernels. */
/* ref_npack.cpp -- libref host implementations of npack v1 Universal Ring Bus ops:
 *   - hc_npack_socket_q
 *   - hc_npack_bus_eval
 *   - hc_npack_socket_inject
 *   - hc_npack_cast_gate
 *
 * Delegates math to kernelcommon/npack/npack_cpu_ref.h so standalone host tests, libref, and
 * libr4d GPU selftests share one exact FP32-accumulated reference oracle.
 */
#include "ref_common.h"
#include "ref_ops.h"
#include "npack_cpu_ref.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static inline bool npk_u32_ok(int64_t v) {
    return v >= 0 && v <= (int64_t)UINT32_MAX;
}

static inline bool npk_is_contig(const RadTensor* t) {
    if (!t || !t->data) return false;
    if (t->rank == 0) return true;
    int64_t expected = 1;
    for (int d = (int)t->rank - 1; d >= 0; --d) {
        if (t->shape[d] < 0) return false;
        if (t->shape[d] > 1 && t->stride[d] != expected) return false;
        if (__builtin_mul_overflow(expected, t->shape[d], &expected)) return false;
    }
    return true;
}

static inline int64_t npk_rows_pitch(const RadTensor* t, int64_t cols, int64_t* out_rows) {
    if (!t || !t->data || t->rank < 2 || cols <= 0) return -1;
    if (t->shape[t->rank - 1] != cols) return -1;
    if (cols > 1 && t->stride[t->rank - 1] != 1) return -1;
    int64_t rows = 1;
    for (uint32_t d = 0; d + 1 < t->rank; ++d) {
        if (t->shape[d] < 0) return -1;
        if (__builtin_mul_overflow(rows, t->shape[d], &rows)) return -1;
    }
    int64_t ld = cols;
    if (rows > 1) {
        ld = t->stride[t->rank - 2];
        if (ld < cols) return -1;
        for (int d = (int)t->rank - 3; d >= 0; --d) {
            int64_t exp_s = 0;
            if (__builtin_mul_overflow(t->stride[d + 1], t->shape[d + 1], &exp_s)) return -1;
            if (t->shape[d] > 1 && t->stride[d] != exp_s) return -1;
        }
    }
    if (out_rows) *out_rows = rows;
    return ld;
}

static inline bool npk_elem_dtype(uint32_t dt, rad::npack_ref::ElemDtype* out) {
    if (dt == RAD_BF16) { *out = rad::npack_ref::ElemDtype::BF16; return true; }
    if (dt == RAD_F16)  { *out = rad::npack_ref::ElemDtype::F16;  return true; }
    if (dt == RAD_F32)  { *out = rad::npack_ref::ElemDtype::F32;  return true; }
    return false;
}

static inline const RadTensor* npk_opd(const RadArgs* a, int i) {
    if (!a || i < 0 || i >= a->n_t || !a->t || !a->t[i].data) return nullptr;
    return &a->t[i];
}

}  /* namespace */

/* ================================================================== hc_npack_socket_q */
int ref_hc_npack_socket_q(const RadArgs* a, RadStream) {
    const RadTensor* th    = npk_opd(a, 0);
    const RadTensor* thcr  = npk_opd(a, 1);
    const RadTensor* tmu   = npk_opd(a, 2);
    const RadTensor* twq   = npk_opd(a, 3);
    const RadTensor* ton   = npk_opd(a, 4);
    const RadTensor* tseq  = npk_opd(a, 5);
    const RadTensor* tq    = npk_opd(a, 6);
    const RadTensor* trms  = npk_opd(a, 7);
    if (!th || !thcr || !tmu || !twq || !ton || !tseq || !tq || !trms) return RAD_E_INVAL;

    rad::npack_ref::ElemDtype h_dt{}, w_dt{};
    if (!npk_elem_dtype(th->dtype, &h_dt) || !npk_elem_dtype(twq->dtype, &w_dt))
        return RAD_E_DTYPE;
    if (thcr->dtype != RAD_F32 || tmu->dtype != RAD_F32 ||
        tq->dtype != RAD_F32 || trms->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if ((ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32))
        return RAD_E_DTYPE;

    const int64_t d_core   = ref::p_int(a, "d_core", 0);
    const int64_t hc       = ref::p_int(a, "hc", 0);
    const int64_t d_ring   = ref::p_int(a, "d_ring", 0);
    const int64_t max_seqs = ref::p_int(a, "max_seqs", 0);
    const int64_t norm_q   = ref::p_int(a, "normalize", 1);

    if (d_core <= 0 || hc <= 0 || hc > (int64_t)kRadNpackMaxHc ||
        d_ring <= 0 || max_seqs <= 0 || !npk_u32_ok(d_core) ||
        !npk_u32_ok(d_ring) || !npk_u32_ok(max_seqs))
        return RAD_E_SHAPE;

    int64_t h_cols = 0;
    if (__builtin_mul_overflow(hc, d_core, &h_cols)) return RAD_E_SHAPE;

    int64_t mh = 0, mw = 0, mq = 0;
    const int64_t h_ld = npk_rows_pitch(th, h_cols, &mh);
    const int64_t w_ld = npk_rows_pitch(twq, d_core, &mw);
    const int64_t q_ld = npk_rows_pitch(tq, d_ring, &mq);
    if (h_ld < 0 || w_ld < 0 || q_ld < 0) return RAD_E_STRIDE;

    const int64_t Mband = ref::p_int(a, "M", mh);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mh)) return RAD_E_SHAPE;
    if (Mband == 0 || mh == 0) return RAD_OK;
    if (mh > Mband) return RAD_E_SHAPE;
    const int64_t M = mh;

    if (mw < d_ring || mq < M) return RAD_E_SHAPE;

    if (!npk_is_contig(thcr) || !npk_is_contig(tmu) || !npk_is_contig(ton) ||
        !npk_is_contig(tseq) || !npk_is_contig(trms))
        return RAD_E_STRIDE;
    if (ref::numel(thcr) < hc || ref::numel(tmu) < d_core ||
        ref::numel(ton) < M * (int64_t)kRadNpackOnRowWords ||
        ref::numel(tseq) < max_seqs || ref::numel(trms) < M)
        return RAD_E_SHAPE;

    rad::npack_ref::npack_socket_project_q(
        th->data, h_dt, (size_t)h_ld,
        static_cast<const float*>(thcr->data),
        static_cast<const float*>(tmu->data),
        twq->data, w_dt, (size_t)w_ld,
        static_cast<const uint32_t*>(ton->data),
        static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
        static_cast<float*>(tq->data), (size_t)q_ld,
        static_cast<float*>(trms->data),
        (uint32_t)M, (uint32_t)d_core, (uint32_t)hc, (uint32_t)d_ring,
        norm_q != 0);
    return RAD_OK;
}

/* ================================================================== hc_npack_bus_eval */
int ref_hc_npack_bus_eval(const RadArgs* a, RadStream) {
    const RadTensor* tq     = npk_opd(a, 0);
    const RadTensor* tpk    = npk_opd(a, 1); /* optional */
    const RadTensor* tring  = npk_opd(a, 2);
    const RadTensor* ton    = npk_opd(a, 3);
    const RadTensor* tseq   = npk_opd(a, 4);
    const RadTensor* tscale = npk_opd(a, 5); /* optional */
    const RadTensor* tv     = npk_opd(a, 6);
    const RadTensor* tvact  = npk_opd(a, 7);
    if (!tq || !tring || !ton || !tseq || !tv || !tvact) return RAD_E_INVAL;

    if (tq->dtype != RAD_F32 || tv->dtype != RAD_F32) return RAD_E_DTYPE;
    if ((tring->dtype != RAD_U32 && tring->dtype != RAD_I32) ||
        (ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32) ||
        (tvact->dtype != RAD_U32 && tvact->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (tpk && tpk->dtype != RAD_I64) return RAD_E_DTYPE;
    if (tscale && tscale->dtype != RAD_F16) return RAD_E_DTYPE;

    const int64_t d_ring     = ref::p_int(a, "d_ring", 0);
    const int64_t n_rings    = ref::p_int(a, "n_rings", 0);
    const int64_t max_probes = ref::p_int(a, "max_probes", 0);
    const int64_t max_seqs   = ref::p_int(a, "max_seqs", 0);
    const float   bus_cap    = ref::p_f32(a, "bus_norm_cap", 0.0f);

    if (d_ring <= 0 || n_rings <= 0 || n_rings > (int64_t)kRadNpackMaxRings ||
        max_probes < 0 || max_probes > (int64_t)kRadNpackMaxProbes || max_seqs <= 0 ||
        !npk_u32_ok(d_ring) || !npk_u32_ok(max_seqs))
        return RAD_E_SHAPE;
    if (!std::isfinite(bus_cap) || bus_cap < 0.0f) return RAD_E_INVAL;

    int64_t mq = 0, mv = 0;
    const int64_t q_ld = npk_rows_pitch(tq, d_ring, &mq);
    const int64_t v_ld = npk_rows_pitch(tv, d_ring, &mv);
    if (q_ld < 0 || v_ld < 0) return RAD_E_STRIDE;

    const int64_t Mband = ref::p_int(a, "M", mq);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mq)) return RAD_E_SHAPE;
    if (Mband == 0 || mq == 0) return RAD_OK;
    if (mq > Mband) return RAD_E_SHAPE;
    const int64_t M = mq;

    if (mv < M) return RAD_E_SHAPE;

    if (!npk_is_contig(tring) || !npk_is_contig(ton) || !npk_is_contig(tseq) ||
        !npk_is_contig(tvact))
        return RAD_E_STRIDE;
    if (ref::numel(tring) < n_rings * (int64_t)kRadNpackRingDescWords ||
        ref::numel(ton) < M * (int64_t)kRadNpackOnRowWords ||
        ref::numel(tseq) < max_seqs || ref::numel(tvact) < M)
        return RAD_E_SHAPE;

    int64_t p_ld = 0;
    const uint64_t* probe_ptr = nullptr;
    if (tpk && max_probes > 0) {
        int64_t mp = 0;
        p_ld = npk_rows_pitch(tpk, max_probes, &mp);
        if (p_ld < 0) return RAD_E_STRIDE;
        if (mp < M) return RAD_E_SHAPE;
        probe_ptr = reinterpret_cast<const uint64_t*>(tpk->data);
    }

    const uint16_t* scale_ptr = nullptr;
    if (tscale) {
        if (!npk_is_contig(tscale)) return RAD_E_STRIDE;
        if (ref::numel(tscale) < max_seqs * (int64_t)kRadNpackMaxRings) return RAD_E_SHAPE;
        scale_ptr = static_cast<const uint16_t*>(tscale->data);
    }

    /* Copy descriptors into an aligned array so unaligned u32 buffers never cause UB. */
    std::vector<RadNpackRingSlotDesc> descs((size_t)n_rings);
    std::memcpy(descs.data(), tring->data, (size_t)n_rings * sizeof(RadNpackRingSlotDesc));

    rad::npack_ref::npack_bus_eval(
        static_cast<const float*>(tq->data), (size_t)q_ld,
        probe_ptr, (size_t)p_ld, (uint32_t)max_probes,
        descs.data(), (uint32_t)n_rings,
        static_cast<const uint32_t*>(ton->data),
        static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
        scale_ptr,
        static_cast<float*>(tv->data), (size_t)v_ld,
        static_cast<uint32_t*>(tvact->data),
        (uint32_t)M, (uint32_t)d_ring,
        bus_cap);
    return RAD_OK;
}

/* ================================================================== hc_npack_socket_inject */
int ref_hc_npack_socket_inject(const RadArgs* a, RadStream) {
    const RadTensor* th    = npk_opd(a, 0);
    const RadTensor* tv    = npk_opd(a, 1);
    const RadTensor* trms  = npk_opd(a, 2);
    const RadTensor* tvact = npk_opd(a, 3);
    const RadTensor* twv   = npk_opd(a, 4);
    const RadTensor* tss   = npk_opd(a, 5);
    const RadTensor* ton   = npk_opd(a, 6);
    const RadTensor* tseq  = npk_opd(a, 7);
    if (!th || !tv || !trms || !tvact || !twv || !tss || !ton || !tseq) return RAD_E_INVAL;

    if (th->dtype != RAD_BF16) return RAD_E_DTYPE;
    rad::npack_ref::ElemDtype w_dt{};
    if (!npk_elem_dtype(twv->dtype, &w_dt)) return RAD_E_DTYPE;
    if (tv->dtype != RAD_F32 || trms->dtype != RAD_F32 || tss->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if ((tvact->dtype != RAD_U32 && tvact->dtype != RAD_I32) ||
        (ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32))
        return RAD_E_DTYPE;

    const int64_t d_core   = ref::p_int(a, "d_core", 0);
    const int64_t hc       = ref::p_int(a, "hc", 0);
    const int64_t d_ring   = ref::p_int(a, "d_ring", 0);
    const int64_t max_seqs = ref::p_int(a, "max_seqs", 0);
    const float   rho      = ref::p_f32(a, "norm_cap_rho", 0.35f);

    if (d_core <= 0 || hc <= 0 || hc > (int64_t)kRadNpackMaxHc ||
        d_ring <= 0 || max_seqs <= 0 || !npk_u32_ok(d_core) ||
        !npk_u32_ok(d_ring) || !npk_u32_ok(max_seqs))
        return RAD_E_SHAPE;
    if (!std::isfinite(rho) || rho <= 0.0f) return RAD_E_INVAL;

    int64_t h_cols = 0;
    if (__builtin_mul_overflow(hc, d_core, &h_cols)) return RAD_E_SHAPE;

    int64_t mh = 0, mv = 0, mw = 0;
    const int64_t h_ld = npk_rows_pitch(th, h_cols, &mh);
    const int64_t v_ld = npk_rows_pitch(tv, d_ring, &mv);
    const int64_t w_ld = npk_rows_pitch(twv, d_ring, &mw);
    if (h_ld < 0 || v_ld < 0 || w_ld < 0) return RAD_E_STRIDE;

    const int64_t Mband = ref::p_int(a, "M", mh);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mh)) return RAD_E_SHAPE;
    if (Mband == 0 || mh == 0) return RAD_OK;
    if (mh > Mband) return RAD_E_SHAPE;
    const int64_t M = mh;

    if (mv < M || mw < d_core) return RAD_E_SHAPE;

    if (!npk_is_contig(trms) || !npk_is_contig(tvact) || !npk_is_contig(tss) ||
        !npk_is_contig(ton) || !npk_is_contig(tseq))
        return RAD_E_STRIDE;
    if (ref::numel(trms) < M || ref::numel(tvact) < M || ref::numel(tss) < hc ||
        ref::numel(ton) < M * (int64_t)kRadNpackOnRowWords || ref::numel(tseq) < max_seqs)
        return RAD_E_SHAPE;

    rad::npack_ref::npack_socket_inject_v(
        static_cast<uint16_t*>(th->data), (size_t)h_ld,
        static_cast<const float*>(tv->data), (size_t)v_ld,
        static_cast<const float*>(trms->data),
        static_cast<const uint32_t*>(tvact->data),
        twv->data, w_dt, (size_t)w_ld,
        static_cast<const float*>(tss->data),
        static_cast<const uint32_t*>(ton->data),
        static_cast<const uint32_t*>(tseq->data), (uint32_t)max_seqs,
        (uint32_t)M, (uint32_t)d_core, (uint32_t)hc, (uint32_t)d_ring,
        rho);
    return RAD_OK;
}

/* ================================================================== hc_npack_cast_gate */
int ref_hc_npack_cast_gate(const RadArgs* a, RadStream) {
    const RadTensor* th     = npk_opd(a, 0);
    const RadTensor* tv     = npk_opd(a, 1);
    const RadTensor* tmu    = npk_opd(a, 2);
    const RadTensor* tprm   = npk_opd(a, 3);
    const RadTensor* ton    = npk_opd(a, 4);
    const RadTensor* tseq   = npk_opd(a, 5);
    const RadTensor* thcr   = npk_opd(a, 6); /* optional */
    const RadTensor* tscore = npk_opd(a, 7); /* optional */
    if (!th || !tv || !tmu || !tprm || !ton || !tseq) return RAD_E_INVAL;

    rad::npack_ref::ElemDtype h_dt{};
    if (!npk_elem_dtype(th->dtype, &h_dt)) return RAD_E_DTYPE;
    if (tv->dtype != RAD_F32 || tmu->dtype != RAD_F32) return RAD_E_DTYPE;
    if ((tprm->dtype != RAD_U32 && tprm->dtype != RAD_I32) ||
        (ton->dtype != RAD_U32 && ton->dtype != RAD_I32) ||
        (tseq->dtype != RAD_U32 && tseq->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (thcr && thcr->dtype != RAD_F32) return RAD_E_DTYPE;
    if (tscore && tscore->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t d_core   = ref::p_int(a, "d_core", 0);
    const int64_t hc       = ref::p_int(a, "hc", 0);
    const int64_t d_gate   = ref::p_int(a, "d_gate", 0);
    const int64_t n_gates  = ref::p_int(a, "n_gates", 0);
    const int64_t max_seqs = ref::p_int(a, "max_seqs", 0);

    if (d_core <= 0 || hc <= 0 || hc > (int64_t)kRadNpackMaxHc ||
        d_gate <= 0 || n_gates <= 0 || n_gates > (int64_t)kRadNpackMaxCastGates ||
        max_seqs <= 0 || !npk_u32_ok(d_core) || !npk_u32_ok(d_gate) ||
        !npk_u32_ok(max_seqs))
        return RAD_E_SHAPE;

    int64_t h_cols = 0;
    if (__builtin_mul_overflow(hc, d_core, &h_cols)) return RAD_E_SHAPE;
    if (d_gate != h_cols && d_gate != d_core) return RAD_E_SHAPE;

    int64_t mh = 0, mv = 0, mmu = 0;
    const int64_t h_ld  = npk_rows_pitch(th, h_cols, &mh);
    const int64_t v_ld  = npk_rows_pitch(tv, d_gate, &mv);
    const int64_t mu_ld = npk_rows_pitch(tmu, d_gate, &mmu);
    if (h_ld < 0 || v_ld < 0 || mu_ld < 0) return RAD_E_STRIDE;

    const int64_t Mband = ref::p_int(a, "M", mh);
    if (Mband < 0 || !npk_u32_ok(Mband) || !npk_u32_ok(mh)) return RAD_E_SHAPE;
    if (Mband == 0 || mh == 0) return RAD_OK;
    if (mh > Mband) return RAD_E_SHAPE;
    const int64_t M = mh;

    if (mv < n_gates || mmu < n_gates) return RAD_E_SHAPE;

    if (!npk_is_contig(tprm) || !npk_is_contig(ton) || !npk_is_contig(tseq))
        return RAD_E_STRIDE;
    if (ref::numel(tprm) < n_gates * (int64_t)kRadNpackCastParamWords ||
        ref::numel(ton) < M * (int64_t)kRadNpackOnRowWords ||
        ref::numel(tseq) < max_seqs)
        return RAD_E_SHAPE;

    const float* hc_ptr = nullptr;
    if (thcr) {
        if (!npk_is_contig(thcr)) return RAD_E_STRIDE;
        if (ref::numel(thcr) < hc) return RAD_E_SHAPE;
        hc_ptr = static_cast<const float*>(thcr->data);
    }

    float* sc_ptr = nullptr;
    int64_t sc_ld = 0;
    if (tscore) {
        int64_t msc = 0;
        sc_ld = npk_rows_pitch(tscore, n_gates, &msc);
        if (sc_ld < 0) return RAD_E_STRIDE;
        if (msc < M) return RAD_E_SHAPE;
        sc_ptr = static_cast<float*>(tscore->data);
    }

    std::vector<RadNpackCastGateParam> gps((size_t)n_gates);
    std::memcpy(gps.data(), tprm->data, (size_t)n_gates * sizeof(RadNpackCastGateParam));

    rad::npack_ref::npack_cast_gate(
        th->data, h_dt, (size_t)h_ld,
        static_cast<const float*>(tv->data), (size_t)v_ld,
        static_cast<const float*>(tmu->data), (size_t)mu_ld,
        gps.data(), (uint32_t)n_gates,
        static_cast<const uint32_t*>(ton->data),
        static_cast<uint32_t*>(tseq->data), (uint32_t)max_seqs,
        hc_ptr,
        sc_ptr, (size_t)sc_ld,
        (uint32_t)M, (uint32_t)d_core, (uint32_t)hc, (uint32_t)d_gate);
    return RAD_OK;
}
