/* avx_hc.cpp -- the gated residual pair (hc_read / hc_write) and the MTP head's entry.
 *
 * Gated residual: Qwen4-Exp's replacement for pre-norm + residual add. The residual stream is `hc`
 * times the model width (hidden 2560 at hc 4 is a 10240-wide stream), entered as hc copies of the
 * embedding and collapsed once at the end. Each block reads a mix of the streams and writes its
 * output back into all of them; both the mix and the per-stream write gain are data-dependent.
 *
 *   hc_read    N       = grouped_rmsnorm(h)              one rsqrt per n-wide stream, one gain of
 *                                                        hc*n over all of them, `1 + w`
 *              g       = sigmoid(W_up @ silu(W_down @ N / hc))
 *              x       = mean_over_streams(g * N)
 *              inj[s]  = 2 * sigmoid(W_inj[s] . N / hc)
 *   hc_write   h[s]   += inj[s] * y
 *
 * Three independent facts any implementation must match (docs/OPS.md); each fails silently:
 *   - The write updates the unnormed `h`, not `N`. Writing into `N` re-normalises the residual at
 *     every connection and diverges within a few layers while still producing fluent text.
 *   - The mix is a mean over the hc dimension, not a sum.
 *   - Each gate argument has its own `/ hc` (before the silu and before the inject sigmoid).
 *
 * Rounding: the reference model's grouped norm returns `.type_as(x)`, so both matrix products and
 * the final multiply read a bf16 `N`. As in libref, N is rounded through h's dtype (per row here,
 * via the row converter); likewise the silu output, the sigmoid gate, and `x` before the optional
 * fp8 quantiser reads it back.
 *
 * hc_read runs as three parallel passes over the mixing matrices' rows, each row decoded in the
 * kernel (E4M3 codes times their scales, or a plain row widened) into the thread's own buffer and
 * met by every token row before the next: `down` [lowrank, hc*n] over its rows, then `up` [hc*n,
 * lowrank] over the n output columns (hc rows each). A decode step reads each matrix once, spread
 * over the team, and no widened copy of either is written. The token rows' norms, gates and mixes
 * live in one scratch_raw block between the passes, since a second scratch_raw call may
 * reallocate the first while workers read it.
 */
#include "avx_vec.h"
#include "avx_common.h"
#include "avx_planes.h"

#include <vector>

using namespace avx;

#include "avx_had.h"

/* Row r of a weight plane `cols` wide as f32, addressed as libref does (rowoff / laststride) so
 * strided or rank-3 weights work. A joined plane (codes and a scale, avx_planes.h) decodes; `jr`
 * is its view. */
static void plane_row(const RadTensor* t, const avxp::ScaledRows* jr, int64_t r, int64_t cols,
                      float* dst) {
    if (jr) {
        scaled_row(*jr, r, cols, dst);
        return;
    }
    const int64_t st = laststride(t), b = rowoff(t, r, cols);
    if (st == 1) row_to_f32(t->dtype, byte_at(t->data, t->dtype, b), dst, cols);
    else for (int64_t i = 0; i < cols; ++i) dst[i] = ldt(t, b + i * st);
}


/* Sum of squares in f64, unlike avx_norm.cpp's f32, matching libref's split: `rmsnorm` is checked
 * against fast kernels and accumulates in f32, while this norm is an internal step of a fused op.
 * Scalar: one reduction per stream, dominated by the two matrix products. */
static float rsqrt_meansq_f64(const float* v, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double)v[i] * (double)v[i];
    return 1.0f / std::sqrt((float)(ss / (double)n) + eps);
}

/* ------------------------------------------------------------------ hc_enter */
/* The wide stream's initial value: hc identical copies of the embedding, one launch per step. A
 * separate op because the embedding lookup's output width is n. The streams diverge at the first
 * connection, where each gets its own write gain. */
AVX_KERNEL(hc_enter) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* h = &a->t[1];
    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(h) < rows * hc * n) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * hc * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(x, r, n), hb = rowoff(h, r, hc * n);
        const int64_t hs = laststride(h);
        float* buf = scratch_f32((size_t)n);
        const float* v = in_row(x, xb, n, buf);
        /* One contiguous stream at a time (libref interleaves streams, writing at stride n). */
        if (hs == 1) for (int64_t c = 0; c < hc; ++c) out_row(h, hb + c * n, n, v);
        else for (int64_t c = 0; c < hc; ++c)
                 for (int64_t i = 0; i < n; ++i) stt(h, hb + (c * n + i) * hs, v[i]);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_read */
AVX_KERNEL(hc_read) {
    /* Not `rad_args_have(a, 6)`: operand 4 (the inject weight) is optional and absent on the
     * final mixer. Operands 0..3 and 5 are required. */
    if (a->n_t < 6) return RAD_E_INVAL;
    if (!rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 2) || !rad_arg_in(a, 3) ||
        !rad_arg_in(a, 5)) return RAD_E_INVAL;
    const RadTensor* h = &a->t[0];
    const RadTensor* w = &a->t[1];
    const RadTensor* down = &a->t[2];
    const RadTensor* up = &a->t[3];
    const RadTensor* injw = rad_arg_in(a, 4);      /* absent on the final mixer */
    const RadTensor* x = &a->t[5];
    const RadTensor* inj = rad_arg_in(a, 6);
    const RadTensor* q = rad_arg_in(a, 7);
    const RadTensor* s = rad_arg_in(a, 8);
    const RadTensor* rq = rad_arg_in(a, 9);     /* rotated form, for a w4a8h consumer */
    const RadTensor* rs = rad_arg_in(a, 10);

    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const int64_t lr = p_int(a, "lowrank", 0);
    const float eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    if (n <= 0 || hc <= 1 || lr <= 0) return RAD_E_SHAPE;
    const int64_t hn = hc * n;

    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(x) < rows * n || numel(w) < hn) return RAD_E_SHAPE;
    /* Plain mixing matrices, or codes and a scale joined (`mix` e4m3), libref's reading: a plain
     * matrix's dtype is what its gate is narrowed to, a joined one's gates are narrowed to h's. */
    avxp::ScaledRows jd, ju;
    const bool jdown = avxp::is_joined(down), jup = avxp::is_joined(up);
    if (jdown) {
        if (const int st = avxp::scaled_rows(down, lr, hn, &jd); st != RAD_OK) return st;
    } else if (numel(down) < lr * hn) {
        return RAD_E_SHAPE;
    }
    if (jup) {
        if (const int st = avxp::scaled_rows(up, hn, lr, &ju); st != RAD_OK) return st;
    } else if (numel(up) < hn * lr) {
        return RAD_E_SHAPE;
    }
    const uint32_t ddt = jdown ? h->dtype : down->dtype, udt = jup ? h->dtype : up->dtype;
    if (injw && numel(injw) < hc * hn) return RAD_E_SHAPE;
    /* An inject weight without an `inj` output (consumed by hc_write) is a caller error. */
    if (injw && (!inj || !inj->data || numel(inj) < rows * hc)) return RAD_E_SHAPE;

    int64_t g = 0, ngrp = 0;
    if (q && q->data) {
        g = p_int(a, "group", 0);
        if (g <= 0 || g > n) g = n;
        ngrp = (n + g - 1) / g;
        if (numel(q) < rows * n || !s || !s->data || numel(s) < rows * ngrp) return RAD_E_SHAPE;
    }
    /* The rotated form is had_quant_act_fp8 of the stored `x`, or had_quant_act_i8g into an int8
     * buffer: each scale group is rotated whole, so the group must be a power of two that tiles
     * the row. */
    int64_t rg = 0;
    if (rq && rq->data) {
        rg = p_int(a, "group", 0);
        if (!pow2(rg) || n % rg != 0 || !rs || !rs->data || numel(rq) < rows * n ||
            numel(rs) < rows * (n / rg))
            return RAD_E_SHAPE;
        if (rg > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    }

    /* The gain, the inject rows (hc of them, widened once), and the token rows' norms N [rows][hn],
     * gates D [rows][lr] and mixes X [rows][n], in one scratch_raw block (see header). */
    auto pad = [](size_t v) { return (v + 15) & ~(size_t)15; };
    const size_t o_gain = 0;
    const size_t o_inj  = pad(o_gain + (size_t)hn);
    const size_t o_N    = pad(o_inj + (injw ? (size_t)hc * (size_t)hn : 0));
    const size_t o_D    = pad(o_N + (size_t)rows * (size_t)hn);
    const size_t o_X    = pad(o_D + (size_t)rows * (size_t)lr);
    const size_t total  = o_X + (size_t)rows * (size_t)n + 16;
    float* blk = (float*)scratch_raw(total * sizeof(float));
    float* gain = blk + o_gain;
    float* iw = blk + o_inj;
    float* NP = blk + o_N;
    float* DP = blk + o_D;
    float* XP = blk + o_X;
    {
        const int64_t ws = laststride(w);
        if (ws == 1) row_to_f32(w->dtype, w->data, gain, hn);
        else for (int64_t i = 0; i < hn; ++i) gain[i] = ldt(w, i * ws);
        if (wadd != 0.0f) for (int64_t i = 0; i < hn; ++i) gain[i] += wadd;
    }
    if (injw)
        for (int64_t c = 0; c < hc; ++c) plane_row(injw, nullptr, c, hn, iw + c * hn);
    const avxp::ScaledRows* jdp = jdown ? &jd : nullptr;
    const avxp::ScaledRows* jup_p = jup ? &ju : nullptr;
    const float invhc = 1.0f / (float)hc;

    /* ---- grouped norm: one rsqrt per stream, the full-width gain, then one round trip through
     * h's dtype for the whole wide row. */
    AVX_PARALLEL_FOR_IF(rows >= 2)
    for (int64_t r = 0; r < rows; ++r) {
        float* N = NP + r * hn;
        float* tmp = scratch_f32((size_t)hn);
        const float* hv = in_row(h, rowoff(h, r, hn), hn, tmp);
        for (int64_t c = 0; c < hc; ++c) {
            const float sc = rsqrt_meansq_f64(hv + c * n, n, eps);
            const vf vs = vf_set1(sc);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(N + c * n + i,
                          vf_mul(vf_mul(vf_loadu(hv + c * n + i), vs), vf_loadu(gain + c * n + i)));
            for (; i < n; ++i) N[c * n + i] = hv[c * n + i] * sc * gain[c * n + i];
        }
        if (h->dtype != RAD_F32) {
            row_from_f32(h->dtype, N, tmp, hn);
            row_to_f32(h->dtype, tmp, N, hn);
        }
    }

    /* ---- the read gate's first product, hc*n -> lowrank, and the silu, one row of `down` at a
     * time against every token row. */
    AVX_PARALLEL_FOR_IF(rows * lr * hn >= 65536)
    for (int64_t j = 0; j < lr; ++j) {
        float* wr = scratch_f32((size_t)hn);
        plane_row(down, jdp, j, hn, wr);
        for (int64_t r = 0; r < rows; ++r) {
            const float t = dotf(NP + r * hn, wr, hn) / (float)hc;
            DP[r * lr + j] = narrow1(ddt, t / (1.0f + sc_exp(-t)));    /* silu */
        }
    }

    /* ---- the second product, lowrank -> hc*n, its sigmoid, and the mix: the mean over the
     * streams. Output column i reads `up` rows c*n + i of every stream c. */
    AVX_PARALLEL_FOR_IF(rows * lr * hn >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        float* ur = scratch_f32((size_t)(hc * lr));
        for (int64_t c = 0; c < hc; ++c) plane_row(up, jup_p, c * n + i, lr, ur + c * lr);
        for (int64_t r = 0; r < rows; ++r) {
            const float* N = NP + r * hn;
            float acc = 0.0f;
            for (int64_t c = 0; c < hc; ++c) {
                const float gv = dotf(DP + r * lr, ur + c * lr, lr);
                acc += narrow1(udt, 1.0f / (1.0f + sc_exp(-gv))) * N[c * n + i];
            }
            XP[r * n + i] = acc * invhc;
        }
    }

    AVX_PARALLEL_FOR_IF(rows >= 2)
    for (int64_t r = 0; r < rows; ++r) {
        float* N = NP + r * hn;
        float* xv = XP + r * n;
        float* tmp = scratch_f32((size_t)hn);
        out_row(x, rowoff(x, r, n), n, xv);

        /* ---- the per-branch write gates. */
        if (injw && inj) {
            const int64_t ib = rowoff(inj, r, hc), is = laststride(inj);
            for (int64_t c = 0; c < hc; ++c) {
                const float acc = dotf(N, iw + c * hn, hn) * invhc;
                stt(inj, ib + c * is, 2.0f / (1.0f + sc_exp(-acc)));
            }
        }

        /* ---- optional code form of x, taken from the stored (narrowed) value rather than the
         * accumulator, as a fused kernel must, so the two agree bit for bit. */
        if (((q && q->data) || rg) && x->dtype != RAD_F32) {
            row_from_f32(x->dtype, xv, tmp, n);
            row_to_f32(x->dtype, tmp, xv, n);
        }
        if (q && q->data) {
            float* qv = N;     /* the row's norm is dead here; its storage takes the codes. */
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                const int64_t k0 = gi * g, k1 = (k0 + g < n) ? k0 + g : n;
                float sc;
                fp8_group(xv, qv, k0, k1, &sc, q->dtype == RAD_I8 ? 127.0f : 448.0f);
                stt(s, rowoff(s, r, ngrp) + gi * laststride(s), sc);
            }
            out_row(q, rowoff(q, r, n), n, qv);
        }

        /* ---- optional rotated form of x, from the same stored values: E4M3 codes, or int8
         * (had_quant_act_i8g's) where the buffer is. */
        if (rg) {
            float* rv = N;     /* N and tmp are dead once the plain codes are stored. */
            float* rc = tmp;
            std::memcpy(rv, xv, (size_t)n * sizeof(float));
            fwht_row(rv, n, rg);
            const int64_t rgrp = n / rg;
            for (int64_t gi = 0; gi < rgrp; ++gi) {
                float sc;
                fp8_group(rv, rc, gi * rg, gi * rg + rg, &sc,
                          rq->dtype == RAD_I8 ? 127.0f : 448.0f);
                stt(rs, rowoff(rs, r, rgrp) + gi * laststride(rs), sc);
            }
            out_row(rq, rowoff(rq, r, n), n, rc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_write */
/* h[s] += inj[s] * y for each of the hc streams, in place, on the unnormed stream the paired read
 * received. */
AVX_KERNEL(hc_write) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* y = &a->t[0];
    const RadTensor* inj = &a->t[1];
    const RadTensor* h = &a->t[2];

    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(y) / n;
    if (rows <= 0 || numel(h) < rows * hn || numel(inj) < rows * hc) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t yb = rowoff(y, r, n), hb = rowoff(h, r, hn), ib = rowoff(inj, r, hc);
        const int64_t hs = laststride(h), is = laststride(inj);
        float* yv = scratch_f32((size_t)n);
        float* hv = scratch_f32_b((size_t)n);
        const float* yy = in_row(y, yb, n, yv);
        for (int64_t c = 0; c < hc; ++c) {
            const float gain = ldt(inj, ib + c * is);
            if (hs != 1) {
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t j = hb + (c * n + i) * hs;
                    stt(h, j, ldt(h, j) + gain * yy[i]);
                }
                continue;
            }
            const float* cur = in_row(h, hb + c * n, n, hv);
            if (cur != hv) std::memcpy(hv, cur, (size_t)n * sizeof(float));
            const vf vg = vf_set1(gain);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(hv + i, vf_fma(vg, vf_loadu(yy + i), vf_loadu(hv + i)));
            for (; i < n; ++i) hv[i] += gain * yy[i];
            out_row(h, hb + c * n, n, hv);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(hc_write_read) {
    if (!a || a->n_t < 12 || !rad_arg_in(a, 0) || !rad_arg_in(a, 5) || !rad_arg_in(a, 11))
        return RAD_E_INVAL;
    if (a->t[6].data && a->t[6].data == a->t[11].data) return RAD_E_INVAL;
    RadTensor wt[3] = { a->t[5], a->t[11], a->t[0] };
    RadArgs wa = *a;
    wa.t = wt;
    wa.n_t = 3;
    const int rc = AVX_FN(avx_hc_write)(&wa, stream);
    if (rc != RAD_OK) return rc;
    return AVX_FN(avx_hc_read)(a, stream);
}

/* ------------------------------------------------------------------ hc_project */
/* The control vector's projection (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the
 * hc streams of a row whose switch is on. v is f32, the stream may be bf16/f16/f32; a row with a
 * zero switch is skipped without a read, so an unprojected request is byte-identical to one on a
 * deployment with no vector. A nonzero switch also names the row's direction, the n elements at
 * v + (switch - 1): contiguous f32 is read in place, row by row; a v of another form is converted
 * once and takes only the switch 1. */
AVX_KERNEL(hc_project) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* h  = &a->t[0];
    const RadTensor* v  = &a->t[1];
    const RadTensor* on = &a->t[2];

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const float   sc = p_f32(a, "scale", 1.0f);
    /* hc 1 is legal: a plain residual stream (inkling2, qwen35, gemma4). */
    const int64_t v_nel = numel(v);
    if (n <= 0 || hc < 1 || v_nel < n) return RAD_E_SHAPE;
    const bool per_stream = (hc > 1 && v_nel == hc * n);
    if (v_nel != n && !per_stream) return RAD_E_SHAPE;
    const int64_t vstride = per_stream ? n : 0;
    const int64_t v_row_n = per_stream ? hc * n : n;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(on) < rows) return RAD_E_SHAPE;

    /* Optional conditional projection (Lee et al. 2024 CAST-style gating) + optional rank-2 / dual-probe. */
    const RadTensor* cond_on    = (a->n_t >= 4 && a->t[3].data) ? &a->t[3] : nullptr;
    const RadTensor* cond_tbl   = (a->n_t >= 5 && a->t[4].data) ? &a->t[4] : nullptr;
    const RadTensor* cond_state = (a->n_t >= 6 && a->t[5].data) ? &a->t[5] : nullptr;
    const int64_t layer_idx  = p_int(a, "layer_idx", 0);
    const int64_t cond_slots = p_int(a, "cond_slots", 0);
    const bool has_cond = (cond_on && cond_tbl && cond_state && cond_slots > 0);
    if (has_cond && (n > (INT64_MAX / 8) || cond_slots > 65535)) return RAD_E_SHAPE;
    const int64_t cond_stride = ((16 + 2 * n + 15) & ~15ll);
    int64_t       tbl_need = 0, p2_min = 0;
    const float*  ctbl_p = nullptr;
    int32_t*      cact_p = nullptr;
    float*        csc_p  = nullptr;
    auto f32_i32 = [](float f) { int32_t x = 0; std::memcpy(&x, &f, 4); return x; };
    if (has_cond) {
        if (__builtin_mul_overflow(cond_slots, cond_stride, &tbl_need) ||
            __builtin_add_overflow(tbl_need, 512ll * cond_slots, &p2_min))
            return RAD_E_SHAPE;
        if (numel(cond_on) < rows || numel(cond_tbl) < tbl_need ||
            numel(cond_state) < 2ll * 256 * cond_slots)
            return RAD_E_SHAPE;
        ctbl_p = (const float*) cond_tbl->data;
        cact_p = (int32_t*) cond_state->data;
        csc_p  = (float*) cond_state->data + (size_t)(256 * cond_slots);
        const float inv_hc = 1.0f / (float) hc;
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t cflag = (int32_t) ldi(cond_on, offlin(cond_on, r));
            if ((cflag & 0xF) != 2) continue;
            const int64_t slot = (cflag >> 16) & 0xFF;
            const int64_t card = (cflag >> 8) & 0xFF;
            if (slot < 0 || slot >= cond_slots || card < 0 || card >= 256) continue;
            const float* rec = ctbl_p + (size_t)(slot * cond_stride);
            const int32_t clayer = f32_i32(rec[0]);
            if (clayer < 1) continue;
            const uint32_t ext_word = (uint32_t) f32_i32(rec[4]);
            const bool  ext_ok     = ((ext_word & 0xFFFFFF00u) == 0x524B3200u);
            int64_t probe2_off = 0;
            if (ext_ok && ((ext_word & 0x2u) != 0u)) {
                const uint64_t p2lo = (uint32_t) f32_i32(rec[10]);
                const uint64_t p2hi = (uint32_t) f32_i32(rec[11]);
                probe2_off = (int64_t)((p2hi << 32) | p2lo);
            }
            const bool  has_probe2 = (probe2_off >= p2_min && (probe2_off & 15ll) == 0 &&
                                      probe2_off <= INT64_MAX - 2 * n);
            int32_t clayer2 = clayer;
            if (has_probe2) {
                const int32_t raw_l2 = f32_i32(rec[12]);
                if (raw_l2 >= 1) clayer2 = raw_l2;
            }
            const bool hit1 = ((int64_t) clayer == layer_idx);
            const bool hit2 = has_probe2 && ((int64_t) clayer2 == layer_idx);
            if (!hit1 && !hit2) continue;
            const float tau    = rec[1];
            const bool  invert = f32_i32(rec[2]) != 0;
            const bool  has_mu = f32_i32(rec[3]) != 0;
            const float* chat  = rec + 16;
            const float* mu    = rec + 16 + n;
            const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
            if (!(hit1 && hit2)) {
                const float* p_chat   = hit1 ? chat : (ctbl_p + probe2_off);
                const float* p_mu     = p_chat + n;
                const bool   p_has_mu = hit1 ? has_mu : ((ext_word & 0x8u) != 0u);
                const float  p_tau    = hit1 ? tau : rec[5];
                const bool   p_inv    = hit1 ? invert : ((ext_word & 0x4u) != 0u);
                const bool   is_late  = has_probe2 && (hit1 ? (clayer > clayer2) : (clayer2 > clayer));
                double dot = 0.0, ss = 0.0;
                for (int64_t j = 0; j < n; ++j) {
                    float hv = 0.0f;
                    for (int64_t s = 0; s < hc; ++s) hv += ldt(h, hb + (s * n + j) * hs);
                    const float d = hv * inv_hc - (p_has_mu ? p_mu[j] : 0.0f);
                    dot += (double) d * (double) p_chat[j];
                    ss  += (double) d * (double) d;
                }
                const float score = (float) (dot / std::sqrt(ss + 1e-12));
                const bool  act   = p_inv ? (score <= p_tau) : (score >= p_tau);
                const size_t idx  = (size_t)(card * cond_slots + slot);
                if (!is_late) {
                    cact_p[idx] = act ? 1 : 0;
                    csc_p[idx]  = score;
                } else {
                    const float   early_tau = hit1 ? rec[5] : tau;
                    const bool    early_inv = hit1 ? ((ext_word & 0x4u) != 0u) : invert;
                    const int32_t prev_act  = cact_p[idx];
                    const float   prev_sc   = csc_p[idx];
                    const float   m_early   = early_inv ? (early_tau - prev_sc) : (prev_sc - early_tau);
                    const float   m_late    = p_inv     ? (p_tau     - score)   : (score   - p_tau);
                    cact_p[idx] = (prev_act != 0 || act) ? 1 : 0;
                    csc_p[idx]  = (m_late > m_early || std::isnan(m_early)) ? score : prev_sc;
                }
            } else {
                const float tau2    = rec[5];
                const bool  invert2 = (ext_word & 0x4u) != 0u;
                const bool  has_mu2 = (ext_word & 0x8u) != 0u;
                const float* chat2  = ctbl_p + probe2_off;
                const float* mu2    = chat2 + n;
                const bool share_ss = (!has_mu && !has_mu2);
                double dot1 = 0.0, ss1 = 0.0, dot2 = 0.0, ss2 = 0.0;
                for (int64_t j = 0; j < n; ++j) {
                    float hv = 0.0f;
                    for (int64_t s = 0; s < hc; ++s) hv += ldt(h, hb + (s * n + j) * hs);
                    const float hbar = hv * inv_hc;
                    const float d1 = hbar - (has_mu ? mu[j] : 0.0f);
                    dot1 += (double) d1 * (double) chat[j];
                    ss1  += (double) d1 * (double) d1;
                    const float d2 = has_mu2 ? (hbar - mu2[j]) : hbar;
                    dot2 += (double) d2 * (double) chat2[j];
                    if (!share_ss) ss2 += (double) d2 * (double) d2;
                }
                if (share_ss) ss2 = ss1;
                const float score1 = (float) (dot1 / std::sqrt(ss1 + 1e-12));
                const float score2 = (float) (dot2 / std::sqrt(ss2 + 1e-12));
                const bool  act1   = invert  ? (score1 <= tau)  : (score1 >= tau);
                const bool  act2   = invert2 ? (score2 <= tau2) : (score2 >= tau2);
                const float m1     = invert  ? (tau - score1)   : (score1 - tau);
                const float m2     = invert2 ? (tau2 - score2)  : (score2 - tau2);
                const size_t idx   = (size_t)(card * cond_slots + slot);
                cact_p[idx] = (act1 || act2) ? 1 : 0;
                csc_p[idx]  = (m2 > m1) ? score2 : score1;
            }
        }
    }

    const int64_t vb = rowoff(v, 0, v_row_n);
    const float* table = nullptr;
    const bool v_direct = (v->dtype == RAD_F32 && laststride(v) == 1);
    if (v_direct) {
        table = (const float*) v->data + vb;
    } else {
        if (has_cond) {
            for (int64_t s = 0; s < cond_slots; ++s) {
                const uint32_t ew = (uint32_t) f32_i32(ctbl_p[(size_t)(s * cond_stride + 4)]);
                if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x1u) != 0u)
                    return RAD_E_UNSUPPORTED;
            }
        }
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t sw = ldi(on, offlin(on, r));
            if (sw != 0 && sw != 1 && sw != -1) return RAD_E_UNSUPPORTED;
        }
        table = in_row(v, vb, v_row_n, scratch_f32_c((size_t) v_row_n));
    }

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        const int64_t sw = ldi(on, offlin(on, r));
        if (sw == 0) continue;
        int64_t rslot = -1;
        if (has_cond) {
            const int32_t cflag = (int32_t) ldi(cond_on, offlin(cond_on, r));
            if (cflag != 0) {
                const int ph = cflag & 0xF;
                const int64_t slot = (cflag >> 16) & 0xFF;
                const int64_t card = (cflag >> 8) & 0xFF;
                if (slot < 0 || slot >= cond_slots || card < 0 || card >= 256 || ph == 1) continue;
                if (ph == 2) {
                    const float* rec = ctbl_p + (size_t)(slot * cond_stride);
                    const int32_t clayer = f32_i32(rec[0]);
                    if (clayer < 1) continue;
                    int32_t early_layer = clayer;
                    const uint32_t ew = (uint32_t) f32_i32(rec[4]);
                    if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x2u) != 0u) {
                        const uint64_t p2lo = (uint32_t) f32_i32(rec[10]);
                        const uint64_t p2hi = (uint32_t) f32_i32(rec[11]);
                        const int64_t p2off = (int64_t)((p2hi << 32) | p2lo);
                        if (p2off >= p2_min && (p2off & 15ll) == 0 && p2off <= INT64_MAX - 2 * n) {
                            const int32_t clayer2 = f32_i32(rec[12]);
                            if (clayer2 >= 1 && clayer2 < early_layer) early_layer = clayer2;
                        }
                    }
                    if (layer_idx < (int64_t) early_layer) continue;
                }
                if (cact_p[(size_t)(card * cond_slots + slot)] == 0) continue;
                rslot = slot;
            } else if (sw > 0) {
                const uint32_t ew0 = (uint32_t) f32_i32(ctbl_p[4]);
                if ((ew0 & 0xFFFFFF00u) == 0x524B3200u) {
                    if (cond_slots == 1) {
                        rslot = 0;
                    } else {
                        const uint64_t blo = (uint32_t) f32_i32(ctbl_p[8]);
                        const uint64_t bhi = (uint32_t) f32_i32(ctbl_p[9]);
                        const int64_t belems = (int64_t)((bhi << 32) | blo);
                        if (belems > 0 && ((sw - 1) % belems) == 0) rslot = (sw - 1) / belems;
                    }
                }
            }
        }
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        const int64_t base = hb + c * n * hs;
        float* hv = scratch_f32((size_t) n);
        const float* row = in_row(h, base, n, hv);
        if (sw < 0) {
            const float* vec = table + (-sw - 1) + c * vstride;   /* additive direction */
            if (hs != 1) {
                for (int64_t i = 0; i < n; ++i)
                    stt(h, base + i * hs, row[i] + sc * vec[i]);
                continue;
            }
            if (row != hv) std::memcpy(hv, row, (size_t) n * sizeof(float));
            const vf vs = vf_set1(sc);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(hv + i, vf_fma(vs, vf_loadu(vec + i), vf_loadu(hv + i)));
            for (; i < n; ++i) hv[i] += sc * vec[i];
            out_row(h, base, n, hv);
            continue;
        }
        int64_t dir2_off = 0;
        if (has_cond && v_direct && rslot >= 0 && rslot < cond_slots) {
            const float* rec = ctbl_p + (size_t)(rslot * cond_stride);
            const uint32_t ew = (uint32_t) f32_i32(rec[4]);
            if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x1u) != 0u) {
                const uint64_t lo = (uint32_t) f32_i32(rec[6]);
                const uint64_t hi = (uint32_t) f32_i32(rec[7]);
                dir2_off = (int64_t)((hi << 32) | lo);
            }
        }
        const float* vec = table + (sw - 1) + c * vstride;   /* this row's direction */
        if (dir2_off > 0) {
            const float* vec2 = vec + dir2_off;
            if (hs != 1) {
                float dot1 = 0.0f, dot2 = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    dot1 += row[i] * vec[i];
                    dot2 += row[i] * vec2[i];
                }
                const float g1 = dot1 * sc;
                const float g2 = dot2 * sc;
                for (int64_t i = 0; i < n; ++i)
                    stt(h, base + i * hs, row[i] - g1 * vec[i] - g2 * vec2[i]);
                continue;
            }
            if (row != hv) std::memcpy(hv, row, (size_t) n * sizeof(float));
            vf acc1 = vf_zero(), acc2 = vf_zero();
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N) {
                const vf vh = vf_loadu(hv + i);
                acc1 = vf_fma(vh, vf_loadu(vec  + i), acc1);
                acc2 = vf_fma(vh, vf_loadu(vec2 + i), acc2);
            }
            float dot1 = vf_hsum(acc1), dot2 = vf_hsum(acc2);
            for (; i < n; ++i) {
                dot1 += hv[i] * vec[i];
                dot2 += hv[i] * vec2[i];
            }
            const float g1 = dot1 * sc, g2 = dot2 * sc;
            const vf vg1 = vf_set1(g1), vg2 = vf_set1(g2);
            i = 0;
            for (; i + VF_N <= n; i += VF_N) {
                vf vh = vf_sub(vf_loadu(hv + i), vf_mul(vg1, vf_loadu(vec + i)));
                vh    = vf_sub(vh,               vf_mul(vg2, vf_loadu(vec2 + i)));
                vf_storeu(hv + i, vh);
            }
            for (; i < n; ++i) hv[i] = hv[i] - g1 * vec[i] - g2 * vec2[i];
            out_row(h, base, n, hv);
            continue;
        }
        if (hs != 1) {
            float dot = 0.0f;
            for (int64_t i = 0; i < n; ++i) dot += row[i] * vec[i];
            const float g = dot * sc;
            for (int64_t i = 0; i < n; ++i)
                stt(h, base + i * hs, row[i] - g * vec[i]);
            continue;
        }
        if (row != hv) std::memcpy(hv, row, (size_t) n * sizeof(float));
        /* The dot reads the row and the direction; the update then rewrites the same elements, so
         * the direction's own copy is not needed (it is never written). */
        vf acc = vf_zero();
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N)
            acc = vf_fma(vf_loadu(hv + i), vf_loadu(vec + i), acc);
        float dot = vf_hsum(acc);
        for (; i < n; ++i) dot += hv[i] * vec[i];
        const vf vg = vf_set1(dot * sc);
        i = 0;
        for (; i + VF_N <= n; i += VF_N)
            vf_storeu(hv + i, vf_sub(vf_loadu(hv + i), vf_mul(vg, vf_loadu(vec + i))));
        for (; i < n; ++i) hv[i] -= (dot * sc) * vec[i];
        out_row(h, base, n, hv);
    }
    return RAD_OK;
}

/* ================================================================== mtp_enter
 *
 * Entry of the multi-token-prediction head for a model with an `hc`-wide residual stream.
 *
 * A pre-norm MTP head usually joins the trunk's hidden state and the next token's embedding with
 * one `fc` over their concatenation. Qwen4-Exp's hidden state is the wide stream and the checkpoint
 * has two square matrices: `fc_h` is applied to each of the hc sub-streams, and one n-wide
 * embedding product is added into all of them.
 *
 *     ne[j]     = e[j] * rsqrt(mean(e^2) + eps) * (w_e[j] + wadd)
 *     fe[i]     = sum_j fc_e[i][j] * ne[j]
 *     nh[k][j]  = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)
 *     x[k*n+i]  = sum_j fc_h[i][j] * nh[k][j] + fe[i]
 *
 * `ngroup` is not determined by the checkpoint: a [hc*n] gain fits both a grouped norm (hc rsqrts)
 * and a flat one (one rsqrt over the wide row). No per-op oracle distinguishes them (the draft
 * acceptance rate does), so it is a parameter fixed at declare.
 *
 * Run as a GEMM. libref converts `fc_h` and `fc_e` inside the innermost loop, `rows * hc` times.
 * Here the norms are first materialised into panels ([rows*hc, n] hidden, [rows, n] embedding),
 * then each output column i widens row i of `fc_h` and `fc_e` once and contracts it against every
 * panel row. The whole [n, n] weight is never widened (26 MiB per matrix at n = 2560); each weight
 * element is still converted once.
 */
AVX_KERNEL(mtp_enter) {
    if (!rad_args_have(a, 7)) return RAD_E_INVAL;
    const RadTensor* h = &a->t[0];
    const RadTensor* e = &a->t[1];
    const RadTensor* w_h = &a->t[2];
    const RadTensor* w_e = &a->t[3];
    const RadTensor* fc_h = &a->t[4];
    const RadTensor* fc_e = &a->t[5];
    const RadTensor* x = &a->t[6];

    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const float eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    const int64_t ngroup = p_int(a, "ngroup", hc);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    if (ngroup != 1 && ngroup != hc) return RAD_E_SHAPE;
    const int64_t hn = hc * n;

    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(e) < rows * n || numel(x) < rows * hn) return RAD_E_SHAPE;
    if (numel(w_h) < hn || numel(w_e) < n) return RAD_E_SHAPE;
    /* Plain fc matrices, or codes and a scale joined (`fc` e4m3), as hc_read's. */
    avxp::ScaledRows jh, je;
    const bool jfh = avxp::is_joined(fc_h), jfe = avxp::is_joined(fc_e);
    if (jfh) {
        if (const int st = avxp::scaled_rows(fc_h, n, n, &jh); st != RAD_OK) return st;
    } else if (numel(fc_h) < n * n) {
        return RAD_E_SHAPE;
    }
    if (jfe) {
        if (const int st = avxp::scaled_rows(fc_e, n, n, &je); st != RAD_OK) return st;
    } else if (numel(fc_e) < n * n) {
        return RAD_E_SHAPE;
    }

    auto pad = [](size_t v) { return (v + 15) & ~(size_t)15; };
    const size_t o_gh = 0;
    const size_t o_ge = pad(o_gh + (size_t)hn);
    const size_t o_nh = pad(o_ge + (size_t)n);
    const size_t o_ne = pad(o_nh + (size_t)rows * (size_t)hn);
    const size_t total = o_ne + (size_t)rows * (size_t)n + 16;
    float* blk = (float*)scratch_raw(total * sizeof(float));
    float* gh = blk + o_gh;
    float* ge = blk + o_ge;
    float* nh = blk + o_nh;     /* [rows * hc, n] */
    float* ne = blk + o_ne;     /* [rows, n] */
    {
        const int64_t whs = laststride(w_h), wes = laststride(w_e);
        if (whs == 1) row_to_f32(w_h->dtype, w_h->data, gh, hn);
        else for (int64_t i = 0; i < hn; ++i) gh[i] = ldt(w_h, i * whs);
        if (wes == 1) row_to_f32(w_e->dtype, w_e->data, ge, n);
        else for (int64_t i = 0; i < n; ++i) ge[i] = ldt(w_e, i * wes);
        if (wadd != 0.0f) {
            for (int64_t i = 0; i < hn; ++i) gh[i] += wadd;
            for (int64_t i = 0; i < n; ++i) ge[i] += wadd;
        }
    }

    /* Phase one: both norms into the panels, rounded to their source tensor's dtype (the
     * reference model's `.type_as(x)`). */
    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)hn);
        float* tmp = scratch_f32_b((size_t)hn);
        const float* ev = in_row(e, rowoff(e, r, n), n, buf);
        const float rse = rsqrt_meansq_f64(ev, n, eps);
        float* dst_e = ne + r * n;
        for (int64_t i = 0; i < n; ++i) dst_e[i] = ev[i] * rse * ge[i];
        if (e->dtype != RAD_F32) {
            row_from_f32(e->dtype, dst_e, tmp, n);
            row_to_f32(e->dtype, tmp, dst_e, n);
        }

        const float* hv = in_row(h, rowoff(h, r, hn), hn, buf);
        const float flat = (ngroup == 1) ? rsqrt_meansq_f64(hv, hn, eps) : 0.0f;
        float* dst_h = nh + r * hn;
        for (int64_t c = 0; c < hc; ++c) {
            const float sc = (ngroup == 1) ? flat : rsqrt_meansq_f64(hv + c * n, n, eps);
            for (int64_t i = 0; i < n; ++i)
                dst_h[c * n + i] = hv[c * n + i] * sc * gh[c * n + i];
        }
        if (h->dtype != RAD_F32) {
            row_from_f32(h->dtype, dst_h, tmp, hn);
            row_to_f32(h->dtype, tmp, dst_h, hn);
        }
    }

    /* Phase two: one output column at a time, so each weight row is widened once. */
    const int64_t xs = laststride(x);
    AVX_PARALLEL_FOR_IF(rows * hc * n >= AVX_PAR_MIN)
    for (int64_t i = 0; i < n; ++i) {
        float* fh = scratch_f32((size_t)n);
        float* fe = scratch_f32_b((size_t)n);
        const int64_t fhb = jfh ? 0 : rowoff(fc_h, i, n), fhs = laststride(fc_h);
        const int64_t feb = jfe ? 0 : rowoff(fc_e, i, n), fes = laststride(fc_e);
        if (jfh) scaled_row(jh, i, n, fh);
        else if (fhs == 1) row_to_f32(fc_h->dtype, byte_at(fc_h->data, fc_h->dtype, fhb), fh, n);
        else for (int64_t j = 0; j < n; ++j) fh[j] = ldt(fc_h, fhb + j * fhs);
        if (jfe) scaled_row(je, i, n, fe);
        else if (fes == 1) row_to_f32(fc_e->dtype, byte_at(fc_e->data, fc_e->dtype, feb), fe, n);
        else for (int64_t j = 0; j < n; ++j) fe[j] = ldt(fc_e, feb + j * fes);

        for (int64_t r = 0; r < rows; ++r) {
            const float fev = dotf(fe, ne + r * n, n);
            const int64_t xb = rowoff(x, r, hn);
            for (int64_t c = 0; c < hc; ++c)
                stt(x, xb + (c * n + i) * xs, dotf(fh, nh + r * hn + c * n, n) + fev);
        }
    }
    return RAD_OK;
}

/* ================================================================== raon_mhc
 *
 * Raon-1's multi-stream residual (libref/ref_raon_mhc.cpp): one rsqrt over the whole packed
 * row scales the selector GEMM (rounded to the model dtype before the scale, training
 * parity), the sigmoid gates read the first 2*streams columns, and the Helmert chart over
 * the remaining (streams-1)^2 columns gives the row's mixing matrix.
 *
 * Scalar on purpose: libref's sequential f32 sums are the contract, so every accumulation
 * below keeps libref's order and splits each product and add into its own statement (no
 * contractable pattern), and the transcendentals are sc_exp -- the same double call libref
 * rounds once to float. All three ops agree with libref to the bit, which is what the
 * checker's zero rel_l2 reports.
 */
namespace {

/* libref's act_sigmoid, in libref's order: the double exp rounded once to float. */
inline float sig_raon(float x) { return 1.0f / (1.0f + sc_exp(-x)); }

/* The Helmert chart's constants (ref_raon_mhc.cpp's MhcChart), built in the same float
 * order: column k of q has k ones, then -k, over sqrt(k(k+1)); b is (I + 11^T/s)/2. */
struct RaonChart {
    int s;
    std::vector<float> q;    /* s * (s-1), row-major */
    std::vector<float> b;    /* s * s */
    explicit RaonChart(int s) : s(s), q((size_t)s * (s - 1), 0.0f), b((size_t)s * s) {
        for (int k = 1; k < s; ++k) {
            for (int i = 0; i < k; ++i) q[(size_t)i * (s - 1) + (k - 1)] = 1.0f;
            q[(size_t)k * (s - 1) + (k - 1)] = -(float)k;
            const float sc = 1.0f / std::sqrt((float)k * (float)(k + 1));
            for (int i = 0; i < s; ++i) q[(size_t)i * (s - 1) + (k - 1)] *= sc;
        }
        const float inv = 1.0f / (float)s;
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j)
                b[(size_t)i * s + j] = 0.5f * ((i == j) ? 1.0f + inv : inv);
    }
};
}

/* raon_mhc_route: the selector GEMM, the gates and the chart point of one packed row.
 * See libref/ref_raon_mhc.cpp for the contract. */
AVX_KERNEL(raon_mhc_route) {
    if (!rad_args_have(a, 7)) return RAD_E_INVAL;
    const RadTensor* stm = &a->t[0];
    const RadTensor* fn     = &a->t[1];
    const RadTensor* scale  = &a->t[2];
    const RadTensor* base   = &a->t[3];
    const RadTensor* h_pre  = &a->t[4];
    const RadTensor* h_post = &a->t[5];
    const RadTensor* h_res  = &a->t[6];

    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    const float eps = p_f32(a, "eps", 1e-5f);
    const float pf  = p_f32(a, "post_factor", 2.0f);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n, nm = s - 1, m = nm * nm, sel = 2 * s + m;
    const int64_t rows = rows_of(stm, hn);
    if (rows <= 0 || numel(fn) < sel * hn || numel(scale) < 4 || numel(base) < sel ||
        numel(h_pre) < rows * s || numel(h_post) < rows * s || numel(h_res) < rows * s * s)
        return RAD_E_SHAPE;

    const float gam = sig_raon(ldt(scale, 3));
    const RaonChart ch((int)s);

    AVX_PARALLEL_FOR_IF(rows * sel >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sb = rowoff(stm, r, hn);
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(stm, sb, hn, sbuf);
        float* fbuf = scratch_f32_b((size_t)hn);

        /* The RMS scale of the wide row, applied after the selector GEMM. */
        double sq = 0.0;
        for (int64_t i = 0; i < hn; ++i) {
            const double v = row[i];
            sq += v * v;
        }
        const float inv = 1.0f / std::sqrt((float)(sq / (double)hn) + eps);

        /* z: model-dtype GEMM against the fused selector matrix, scaled in f32. */
        std::vector<float> z((size_t)sel);
        for (int64_t k = 0; k < sel; ++k) {
            const float* wrow = in_row(fn, rowoff(fn, k, hn), hn, fbuf);
            float acc = 0.0f;
            for (int64_t i = 0; i < hn; ++i) {
                const float p = row[i] * wrow[i];
                acc = acc + p;
            }
            z[(size_t)k] = narrow1(stm->dtype, acc) * inv;
        }

        /* The read/write gates. */
        const float alp = ldt(scale, 0), app = ldt(scale, 1), az = ldt(scale, 2);
        std::vector<float> hp(s), ho(s);
        for (int64_t c = 0; c < s; ++c) {
            const float t = alp * z[(size_t)c];
            const float u = t + ldt(base, c);
            hp[(size_t)c] = sig_raon(u);
            const float v = app * z[(size_t)(s + c)];
            const float w = v + ldt(base, s + c);
            ho[(size_t)c] = pf * sig_raon(w);
        }
        out_row(h_pre, rowoff(h_pre, r, s), s, hp.data());
        out_row(h_post, rowoff(h_post, r, s), s, ho.data());

        /* t_z -> chart: E = Q t_z Q^T, then the rho correction onto B. */
        std::vector<float> tz((size_t)m);
        for (int64_t k = 0; k < nm; ++k)
            for (int64_t b = 0; b < nm; ++b) {
                const float t = az * z[(size_t)(2 * s + k * nm + b)];
                tz[(size_t)k * nm + b] = t + ldt(base, 2 * s + k * nm + b);
            }
        std::vector<float> mq((size_t)s * nm);
        for (int64_t i = 0; i < s; ++i)
            for (int64_t b = 0; b < nm; ++b) {
                float acc = 0.0f;
                for (int64_t k = 0; k < nm; ++k) {
                    const float p = ch.q[(size_t)i * nm + k] * tz[(size_t)k * nm + b];
                    acc = acc + p;
                }
                mq[(size_t)i * nm + b] = acc;
            }
        std::vector<float> e((size_t)s * s);
        for (int64_t i = 0; i < s; ++i)
            for (int64_t j = 0; j < s; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < nm; ++k) {
                    const float p = mq[(size_t)i * nm + k] * ch.q[(size_t)j * nm + k];
                    acc = acc + p;
                }
                e[(size_t)i * s + j] = acc;
            }
        float rho = 0.0f;
        for (int64_t k = 0; k < s * s; ++k) {
            const float v = -e[(size_t)k] / ch.b[(size_t)k];
            if (v > rho) rho = v;
        }
        const float esc = 1.0f / (1.0f + rho);
        std::vector<float> hrow((size_t)s * s);
        for (int64_t i = 0; i < s; ++i)
            for (int64_t j = 0; j < s; ++j) {
                const float phi = ch.b[(size_t)i * s + j] + esc * e[(size_t)i * s + j];
                const float t = (1.0f - gam) * (i == j ? 1.0f : 0.0f);
                const float u = gam * phi;
                hrow[(size_t)i * s + j] = t + u;
            }
        out_row(h_res, rowoff(h_res, r, s * s), s * s, hrow.data());
    }
    return RAD_OK;
}

/* raon_mhc_agg: x = sum_c h_pre[c] * stream[c], one rounding at the store. */
AVX_KERNEL(raon_mhc_agg) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* stm = &a->t[0];
    const RadTensor* h_pre  = &a->t[1];
    const RadTensor* y      = &a->t[2];
    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(stm) < rows * hn || numel(h_pre) < rows * s) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sb = rowoff(stm, r, hn);
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(stm, sb, hn, sbuf);
        const int64_t hb = rowoff(h_pre, r, s), hs = laststride(h_pre);
        float* yrow = scratch_f32_b((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t c = 0; c < s; ++c) {
                const float p = ldt(h_pre, hb + c * hs) * row[c * n + i];
                acc = acc + p;
            }
            yrow[i] = acc;
        }
        out_row(y, rowoff(y, r, n), n, yrow);
    }
    return RAD_OK;
}

/* raon_mhc_mix: stream' = h_res @ stream + h_post (*) branch, one rounding at the store. */
AVX_KERNEL(raon_mhc_mix) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor* stm = &a->t[0];
    const RadTensor* branch = &a->t[1];
    const RadTensor* h_post = &a->t[2];
    const RadTensor* h_res  = &a->t[3];
    const RadTensor* out    = &a->t[4];
    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n;
    const int64_t rows = rows_of(out, hn);
    if (rows <= 0 || numel(stm) < rows * hn || numel(branch) < rows * n ||
        numel(h_post) < rows * s || numel(h_res) < rows * s * s)
        return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sb = rowoff(stm, r, hn);
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(stm, sb, hn, sbuf);
        float* bbuf = scratch_f32_b((size_t)n);
        const float* br = in_row(branch, rowoff(branch, r, n), n, bbuf);
        const int64_t pb = rowoff(h_post, r, s), ps = laststride(h_post);
        const int64_t rb = rowoff(h_res, r, s * s), rs = laststride(h_res);
        float* orow = scratch_f32_c((size_t)hn);
        for (int64_t i = 0; i < s; ++i) {
            const float gain = ldt(h_post, pb + i * ps);
            for (int64_t k = 0; k < n; ++k) {
                const float p0 = gain * br[k];
                float acc = p0;
                for (int64_t j = 0; j < s; ++j) {
                    const float p = ldt(h_res, rb + ((size_t)i * s + j) * rs) * row[j * n + k];
                    acc = acc + p;
                }
                orow[i * n + k] = acc;
            }
        }
        out_row(out, rowoff(out, r, hn), hn, orow);
    }
    return RAD_OK;
}

static inline float avx_i32_bits_to_f32(int32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline int32_t avx_cast_select_route(const double* scores, int n_routes,
                                            const float* bias, bool has_meta,
                                            uint32_t head_mask, uint32_t ctx_bits,
                                            float min_margin, float soft_margin,
                                            float top2_min_score) {
    int best1_r = -1, best2_r = -1, n_elig = 0;
    double best1_s = -1e30, best2_s = -1e30, best3_s = -1e30;
    for (int c = 0; c < n_routes; ++c) {
        if (((head_mask >> c) & 1u) == 0u) continue;
        if (has_meta) {
            const uint32_t meta = (uint32_t)(int)bias[n_routes + c];
            const uint32_t req  = (meta >> 16) & 0xFu;
            const uint32_t forb = (meta >> 20) & 0xFu;
            if (((ctx_bits & req) != req) || ((ctx_bits & forb) != 0u)) continue;
        }
        ++n_elig;
        const double sc = scores[c];
        if (sc > best1_s) {
            best3_s = best2_s;
            best2_s = best1_s; best2_r = best1_r;
            best1_s = sc;      best1_r = c;
        } else if (sc > best2_s) {
            best3_s = best2_s;
            best2_s = sc;      best2_r = c;
        } else if (sc > best3_s) {
            best3_s = sc;
        }
    }
    if (n_elig <= 0 || best1_r < 0) return -1;
    bool top2_active = false;
    if (has_meta && top2_min_score > 0.0f && n_elig >= 2 && best2_r >= 0 &&
        best2_s >= (double)top2_min_score) {
        const uint32_t cmask = ((uint32_t)(int)bias[n_routes + best1_r]) & 0xFFFFu;
        top2_active = ((cmask >> best2_r) & 1u) != 0;
    }
    const double margin = (n_elig == 1)
        ? 1e9
        : (top2_active
            ? ((n_elig >= 3) ? (best1_s - best3_s) : (best1_s - 0.0))
            : (best1_s - best2_s));
    int best = best1_r;
    if (n_elig > 1 && margin < (double)min_margin) best = -1;
    if (best < 0) return -1;
    double w1 = 1.0;
    int cq = 0;
    if (soft_margin > 0.0f && n_routes > 1) {
        double conf = (n_elig == 1) ? 1.0 : (margin / (double)soft_margin);
        if (conf < 0.25) conf = 0.25;
        if (conf > 1.0)  conf = 1.0;
        cq = (int)std::llround(conf * 128.0);
        if (cq < 32)  cq = 32;
        if (cq > 128) cq = 128;
        w1 = (double)cq * (1.0 / 128.0);
    }
    int w2_q6 = 0;
    int r2_pack = 0;
    if (top2_active) {
        double denom = best1_s - (double)top2_min_score;
        if (denom < 0.25) denom = 0.25;
        double ratio = (best2_s - (double)top2_min_score) / denom;
        if (ratio < 0.0) ratio = 0.0;
        if (ratio > 1.0) ratio = 1.0;
        const double w2 = w1 * ratio;
        w2_q6 = (int)std::llround(w2 * 64.0);
        if (w2_q6 < 0)  w2_q6 = 0;
        if (w2_q6 > 64) w2_q6 = 64;
        if (w2_q6 > 0) r2_pack = best2_r & 0xF;
    }
    return (w2_q6 << 17) | (cq << 8) | (r2_pack << 4) | (best & 0xF);
}

/* ================================================================== hc_cast_route */
AVX_KERNEL(hc_cast_route) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor* h    = &a->t[0];
    const RadTensor* rtbl = &a->t[1];
    const RadTensor* on   = &a->t[2];
    const RadTensor* seq  = &a->t[3];
    const int64_t n              = p_int(a, "n", 0);
    const int64_t hc             = p_int(a, "hc", 1);
    const int64_t n_routes       = p_int(a, "n_routes", 1);
    const int64_t max_slots      = p_int(a, "max_slots", 256);
    const float   min_margin     = p_f32(a, "min_margin", 0.0f);
    const float   soft_margin    = p_f32(a, "soft_margin", 0.0f);
    const float   top2_min_score = p_f32(a, "top2_min_score", 0.0f);
    const int64_t ood_rank       = p_int(a, "ood_rank", 0);
    const int64_t ood_whiten     = p_int(a, "ood_whiten_mode", 0);
    const int64_t router_full    = p_int(a, "router_full_stream", 0);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || max_slots <= 0 ||
        ood_rank < 0 || ood_rank > 128 || ood_whiten < 0 || ood_whiten > 2)
        return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const bool full_stream = (router_full != 0) && (hc > 1);
    const int64_t rw = full_stream ? hn : n;
    const int64_t rows = numel(h) / hn;
    const int64_t ood_need = (ood_rank > 0 || ood_whiten > 0)
                                 ? (1 + ood_rank * rw + (ood_whiten > 0 ? rw : 0))
                                 : 0;
    const int64_t rtbl_need = (ood_rank > 0 || ood_whiten > 0)
        ? ((1 + n_routes) * rw + 2 * n_routes + ood_need)
        : (top2_min_score > 0.0f && n_routes >= 2)
            ? ((1 + n_routes) * rw + 2 * n_routes)
            : ((1 + n_routes) * rw + n_routes);
    if (rows <= 0 || numel(on) < rows || numel(seq) < max_slots || numel(rtbl) < rtbl_need)
        return RAD_E_SHAPE;
    const float* rt = (const float*)rtbl->data;
    const bool has_meta = (numel(rtbl) >= (1 + n_routes) * rw + 2 * n_routes);
    int32_t* sr = (int32_t*)seq->data;
    const RadTensor* tok = (a->n_t > 4 && a->t[4].data) ? &a->t[4] : nullptr;
    int32_t* tr = nullptr;
    int64_t tok_cap = 0;
    int64_t seq_slots = max_slots;
    if (tok) {
        tr = (int32_t*)tok->data;
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? tok->shape[0] : 0;
        if (seq_slots > 256) seq_slots = 256;
    } else if (max_slots > 256) {
        tr = sr + 256;
        tok_cap = std::min<int64_t>(4096, max_slots - 256);
        seq_slots = 256;
    }
    const int32_t* fmeta = (max_slots >= 16) ? (sr + (max_slots - 16)) : nullptr;
    const bool fact_hdr_ok = (fmeta != nullptr && fmeta[0] == 0x48415432);
    const int out_slots = fact_hdr_ok ? fmeta[4] : 0;
    int32_t* sr_out = (fact_hdr_ok && out_slots > 0 && out_slots <= max_slots - 16)
                          ? (sr + (max_slots - 16 - out_slots))
                          : nullptr;
    if (sr_out) {
        const int64_t non_out = max_slots - 16 - out_slots;
        if (seq_slots > non_out) seq_slots = non_out;
    }
    const uint32_t think_head_mask  = fact_hdr_ok ? ((uint32_t)fmeta[1] & 0xFFFFu) : 0xFFFFu;
    const uint32_t output_head_mask = fact_hdr_ok ? ((uint32_t)fmeta[2] & 0xFFFFu) : 0xFFFFu;
    const float    out_min_margin   = (fact_hdr_ok && fmeta[3] >= 0) ? avx_i32_bits_to_f32(fmeta[3]) : min_margin;
    const RadTensor* ood_t = (a->n_t > 5 && a->t[5].data) ? &a->t[5] : nullptr;
    float* ood_out = ood_t ? (float*)ood_t->data : nullptr;
    const int64_t ood_cap = ood_t ? numel(ood_t) : 0;

    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = (int32_t)ldi(on, offlin(on, r));
        const bool per_tok = (flag & 0x10) != 0;
        const bool fact_mode = (flag & 0x40) != 0 && sr_out != nullptr;
        const bool route_also_out = (flag & 0x80) != 0;
        const uint32_t turn_ctx = ((uint32_t)flag >> 16) & 0xFu;
        const int ph = flag & 0xF;
        const bool is_out_only = (ph == 7) && !per_tok && fact_mode;
        if (!per_tok && ph != 1 && ph != 5 && ph != 6 && !is_out_only) continue;
        if (per_tok && ph == 0) continue;
        const int slot = (flag >> 8) & 0xFF;
        const bool write_tok  = per_tok && tr != nullptr && r < tok_cap;
        const bool write_slot = !is_out_only && (!per_tok || ph == 1 || ph == 5) &&
                                slot >= 0 && slot < seq_slots && (!per_tok || slot < 256);
        const bool write_out  = fact_mode && slot >= 0 && slot < out_slots &&
                                (is_out_only || (route_also_out && (ph == 1 || ph == 5 || ph == 6)));
        if (!write_tok && !write_slot && !write_out) continue;

        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        float* mean_h = scratch_f32((size_t)rw);
        float* tmp    = scratch_f32_b((size_t)rw);
        double ss = 0.0;
        if (full_stream) {
            if (hs == 1) {
                const float* row = in_row(h, hb, rw, tmp);
                for (int64_t j = 0; j < rw; ++j) {
                    const float d = row[j] - rt[j];
                    mean_h[j] = d;
                    ss += (double)d * (double)d;
                }
            } else {
                for (int64_t j = 0; j < rw; ++j) {
                    const float d = ldt(h, hb + j * hs) - rt[j];
                    mean_h[j] = d;
                    ss += (double)d * (double)d;
                }
            }
        } else {
            std::memset(mean_h, 0, (size_t)n * sizeof(float));
            for (int64_t c = 0; c < hc; ++c) {
                if (hs == 1) {
                    const float* row = in_row(h, hb + c * n, n, tmp);
                    int64_t j = 0;
                    for (; j + VF_N <= n; j += VF_N)
                        vf_storeu(mean_h + j, vf_add(vf_loadu(mean_h + j), vf_loadu(row + j)));
                    for (; j < n; ++j) mean_h[j] += row[j];
                } else {
                    for (int64_t j = 0; j < n; ++j) mean_h[j] += ldt(h, hb + (c * n + j) * hs);
                }
            }
            const float inv_hc = 1.0f / (float)hc;
            for (int64_t j = 0; j < n; ++j) {
                const float d = mean_h[j] * inv_hc - rt[j];
                mean_h[j] = d;
                ss += (double)d * (double)d;
            }
        }
        const double inv_norm = 1.0 / std::sqrt(ss + 1e-12);
        if (ood_rank > 0 || ood_whiten > 0) {
            const float* ood_hdr = rt + (1 + n_routes) * rw + 2 * n_routes;
            const double tau_ood = (double)ood_hdr[0];
            const float* u_ood   = ood_hdr + 1;
            const float* ws      = (ood_whiten > 0) ? (u_ood + ood_rank * rw) : nullptr;
            double norm_sq = ss;
            if (ws) {
                double ss_w = 0.0;
                for (int64_t j = 0; j < rw; ++j) {
                    const float wd = mean_h[j] * ws[j];
                    tmp[j] = wd;
                    ss_w += (double)wd * (double)wd;
                }
                norm_sq = ss_w;
            }
            const bool ood_norm = (ood_whiten != 2);
            const double s_ood  = ood_norm ? (1.0 / std::sqrt(norm_sq + 1e-12)) : 1.0;
            const double z_sq   = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
            const float* ood_vec = ws ? tmp : mean_h;
            double proj_sq = 0.0;
            for (int64_t k = 0; k < ood_rank; ++k) {
                const double acc = (double)dotf(ood_vec, u_ood + k * rw, rw);
                const double pk = acc * s_ood;
                proj_sq += pk * pk;
            }
            const double rem = z_sq - proj_sq;
            const double d_ood = std::sqrt(rem > 0.0 ? rem : 0.0);
            if (write_slot && ood_out && slot < ood_cap) ood_out[slot] = (float)d_ood;
            if (tau_ood > 0.0 && d_ood > tau_ood) {
                if (write_tok)  tr[r]        = -1;
                if (write_slot) sr[slot]     = -1;
                if (write_out)  sr_out[slot] = -1;
                continue;
            }
        }
        const float* bias = rt + (1 + n_routes) * rw;
        double scores[16];
        for (int c = 0; c < n_routes; ++c) {
            const double acc = (double)dotf(mean_h, rt + (1 + c) * rw, rw);
            scores[c] = (double)bias[c] + acc * inv_norm;
        }
        if (write_tok || write_slot) {
            const int32_t out_val = avx_cast_select_route(
                scores, (int)n_routes, bias, has_meta,
                fact_mode ? think_head_mask : 0xFFFFu, turn_ctx,
                min_margin, soft_margin, top2_min_score);
            if (write_tok)  tr[r]    = out_val;
            if (write_slot) sr[slot] = out_val;
        }
        if (write_out) {
            sr_out[slot] = avx_cast_select_route(
                scores, (int)n_routes, bias, has_meta,
                output_head_mask, /*ctx_bits=*/0u,
                out_min_margin, soft_margin, top2_min_score);
        }
    }
    return RAD_OK;
}

static void avx_apply_stream_steer(const RadTensor* h, int64_t hb, int64_t hs,
                                   int64_t c, int64_t n,
                                   const float* d1, float s1, const float* d2, float s2,
                                   int mode, float target_proj) {
    const int64_t base = hb + c * n;
    if (mode == 0) {
        if (hs != 1) {
            for (int64_t j = 0; j < n; ++j) {
                const int64_t idx = hb + (c * n + j) * hs;
                float v = ldt(h, idx);
                if (d1) v += s1 * d1[j];
                if (d2) v += s2 * d2[j];
                stt(h, idx, v);
            }
            return;
        }
        float* hv = scratch_f32((size_t)n);
        const float* cur = in_row(h, base, n, hv);
        if (cur != hv) std::memcpy(hv, cur, (size_t)n * sizeof(float));
        if (d1 && d2) {
            const vf vs1 = vf_set1(s1), vs2 = vf_set1(s2);
            int64_t j = 0;
            for (; j + VF_N <= n; j += VF_N)
                vf_storeu(hv + j, vf_fma(vs2, vf_loadu(d2 + j),
                                         vf_fma(vs1, vf_loadu(d1 + j), vf_loadu(hv + j))));
            for (; j < n; ++j) hv[j] += s1 * d1[j] + s2 * d2[j];
        } else if (d1) {
            const vf vs1 = vf_set1(s1);
            int64_t j = 0;
            for (; j + VF_N <= n; j += VF_N)
                vf_storeu(hv + j, vf_fma(vs1, vf_loadu(d1 + j), vf_loadu(hv + j)));
            for (; j < n; ++j) hv[j] += s1 * d1[j];
        } else if (d2) {
            const vf vs2 = vf_set1(s2);
            int64_t j = 0;
            for (; j + VF_N <= n; j += VF_N)
                vf_storeu(hv + j, vf_fma(vs2, vf_loadu(d2 + j), vf_loadu(hv + j)));
            for (; j < n; ++j) hv[j] += s2 * d2[j];
        }
        out_row(h, base, n, hv);
        return;
    }

    float* hv = scratch_f32((size_t)n);
    float* vv = scratch_f32_b((size_t)n);
    if (hs == 1) {
        const float* cur = in_row(h, base, n, hv);
        if (cur != hv) std::memcpy(hv, cur, (size_t)n * sizeof(float));
    } else {
        for (int64_t j = 0; j < n; ++j) hv[j] = ldt(h, hb + (c * n + j) * hs);
    }
    if (d1 && d2) {
        const vf vs1 = vf_set1(s1), vs2 = vf_set1(s2);
        int64_t j = 0;
        for (; j + VF_N <= n; j += VF_N)
            vf_storeu(vv + j, vf_fma(vs2, vf_loadu(d2 + j), vf_mul(vs1, vf_loadu(d1 + j))));
        for (; j < n; ++j) vv[j] = s1 * d1[j] + s2 * d2[j];
    } else if (d1) {
        const vf vs1 = vf_set1(s1);
        int64_t j = 0;
        for (; j + VF_N <= n; j += VF_N) vf_storeu(vv + j, vf_mul(vs1, vf_loadu(d1 + j)));
        for (; j < n; ++j) vv[j] = s1 * d1[j];
    } else if (d2) {
        const vf vs2 = vf_set1(s2);
        int64_t j = 0;
        for (; j + VF_N <= n; j += VF_N) vf_storeu(vv + j, vf_mul(vs2, vf_loadu(d2 + j)));
        for (; j < n; ++j) vv[j] = s2 * d2[j];
    } else {
        return;
    }

    double h_sq = 0.0, v_sq = 0.0, hv_dot = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        const double hj = (double)hv[j], vj = (double)vv[j];
        h_sq += hj * hj;
        v_sq += vj * vj;
        hv_dot += hj * vj;
    }
    if (!std::isfinite(h_sq) || !std::isfinite(v_sq) || !std::isfinite(hv_dot) || h_sq <= 1e-24 || v_sq <= 1e-24) return;
    const double h_norm = std::sqrt(h_sq);
    const double v_norm = std::sqrt(v_sq);
    double coeff_h = 1.0, coeff_v = 1.0;
    if (mode == 4) {
        if (!std::isfinite(target_proj)) return;
        const double proj   = hv_dot / v_norm;
        const double c0     = std::max(-1.0, std::min(1.0, proj / h_norm));
        const double c_star = std::max(-1.0, std::min(1.0, (double)target_proj));
        if (c0 >= c_star) return;
        const double proj_scale = hv_dot / v_sq;
        double perp_sq = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double pj = (double)hv[j] - proj_scale * (double)vv[j];
            perp_sq += pj * pj;
        }
        if (!std::isfinite(perp_sq)) return;
        const double alpha = (v_norm < 1.0) ? v_norm : 1.0;
        double c_new = c_star;
        double s_new = std::sqrt(std::max(0.0, 1.0 - c_star * c_star));
        if (alpha < 1.0) {
            const double th0 = std::acos(c0);
            const double th1 = std::acos(c_star);
            const double th  = th0 - alpha * (th0 - th1);
            c_new = std::cos(th);
            s_new = std::sin(th);
        }
        double a_v = 0.0, a_p = 0.0;
        if (perp_sq <= 1e-12 * h_sq) {
            if (c_new < 1.0 - 1e-6) return;
            a_v = h_norm / v_norm;
            a_p = 0.0;
        } else {
            const double perp_norm = std::sqrt(perp_sq);
            a_v = (h_norm * c_new) / v_norm;
            a_p = (h_norm * s_new) / perp_norm;
        }
        if (hs == 1) {
            for (int64_t j = 0; j < n; ++j) {
                const double vj = (double)vv[j];
                const double pj = (double)hv[j] - proj_scale * vj;
                hv[j] = (float)(a_v * vj + a_p * pj);
            }
            out_row(h, base, n, hv);
        } else {
            for (int64_t j = 0; j < n; ++j) {
                const double vj = (double)vv[j];
                const double pj = (double)hv[j] - proj_scale * vj;
                stt(h, hb + (c * n + j) * hs, (float)(a_v * vj + a_p * pj));
            }
        }
        return;
    } else {
        double step = 1.0;
        double post_sq = h_sq + 2.0 * hv_dot + v_sq;
        if (mode == 2 || mode == 3) {
            if (!std::isfinite(target_proj)) return;
            const double proj = hv_dot / v_norm;
            const double t_star = (mode == 3) ? ((double)target_proj * h_norm) : (double)target_proj;
            double delta = t_star - proj;
            if (delta <= 0.0) return;  /* exact identity when <h_s, v_hat> >= t* */
            if (delta > v_norm) delta = v_norm;
            step = delta / v_norm;
            post_sq = h_sq + 2.0 * delta * proj + delta * delta;
        }
        const double renorm = h_norm / std::sqrt(post_sq > 1e-24 ? post_sq : 1e-24);
        coeff_h = renorm;
        coeff_v = step * renorm;
    }
    const float fch = (float)coeff_h;
    const float fcv = (float)coeff_v;
    if (hs == 1) {
        const vf vch = vf_set1(fch), vcv = vf_set1(fcv);
        int64_t j = 0;
        for (; j + VF_N <= n; j += VF_N)
            vf_storeu(hv + j, vf_fma(vcv, vf_loadu(vv + j), vf_mul(vch, vf_loadu(hv + j))));
        for (; j < n; ++j) hv[j] = fch * hv[j] + fcv * vv[j];
        out_row(h, base, n, hv);
    } else {
        for (int64_t j = 0; j < n; ++j)
            stt(h, hb + (c * n + j) * hs, fch * hv[j] + fcv * vv[j]);
    }
}

/* ================================================================== hc_cast_add */
AVX_KERNEL(hc_cast_add) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor* h    = &a->t[0];
    const RadTensor* dir  = &a->t[1];
    const RadTensor* rmap = &a->t[2];
    const RadTensor* seq  = &a->t[3];
    const RadTensor* on   = &a->t[4];
    const int64_t n           = p_int(a, "n", 0);
    const int64_t hc          = p_int(a, "hc", 1);
    const int64_t n_routes    = p_int(a, "n_routes", 1);
    const int64_t n_experts   = p_int(a, "n_experts", 1);
    const int64_t max_slots   = p_int(a, "max_slots", 256);
    const int64_t post_router = p_int(a, "post_router", 0);
    const int64_t inject_mode = p_int(a, "inject_mode", 0);
    const float   target_proj = p_f32(a, "target_proj", 0.0f);
    const int64_t layer_idx   = p_int(a, "layer_idx", 0);
    const int64_t n_gates     = p_int(a, "n_gates", 0);
    if (n <= 0 || hc < 1 || n_routes <= 0 || n_experts <= 0 || max_slots <= 0 || n_gates < 0)
        return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(on) < rows || numel(seq) < max_slots || numel(rmap) < n_routes * 3)
        return RAD_E_SHAPE;
    const int64_t dir_nel = numel(dir);
    const bool per_stream = (hc > 1 && dir_nel == n_experts * hc * n);
    if (!per_stream && dir_nel < n_experts * n) return RAD_E_SHAPE;
    const int64_t dir_e_stride = per_stream ? (hc * n) : n;
    const int64_t dir_s_stride = per_stream ? n : 0;
    const int64_t s_cnt = per_stream ? hc : 1;
    const float* dp = (const float*)dir->data;
    const int32_t* rm = (const int32_t*)rmap->data;
    const int64_t rm_nel = numel(rmap);
    const int32_t* sr = (const int32_t*)seq->data;
    const RadTensor* tok = (a->n_t > 5 && a->t[5].data) ? &a->t[5] : nullptr;
    const int32_t* tr = nullptr;
    int64_t tok_cap = 0;
    int64_t seq_slots = max_slots;
    if (tok) {
        tr = (const int32_t*)tok->data;
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? tok->shape[0] : 0;
        if (seq_slots > 256) seq_slots = 256;
    } else if (max_slots > 256) {
        tr = sr + 256;
        tok_cap = std::min<int64_t>(4096, max_slots - 256);
        seq_slots = 256;
    }
    const int32_t* fmeta = (max_slots >= 16) ? (sr + (max_slots - 16)) : nullptr;
    const bool fact_hdr_ok = (fmeta != nullptr && fmeta[0] == 0x48415432);
    const int out_slots = fact_hdr_ok ? fmeta[4] : 0;
    const int32_t* sr_out = (fact_hdr_ok && out_slots > 0 && out_slots <= max_slots - 16)
                                ? (sr + (max_slots - 16 - out_slots))
                                : nullptr;
    if (sr_out) {
        const int64_t non_out = max_slots - 16 - out_slots;
        if (seq_slots > non_out) seq_slots = non_out;
    }
    const RadTensor* gu_t = (a->n_t > 6 && a->t[6].data) ? &a->t[6] : nullptr;
    const RadTensor* gt_t = (a->n_t > 7 && a->t[7].data) ? &a->t[7] : nullptr;
    const float* gate_u   = (n_gates > 0 && gu_t && gt_t) ? (const float*)gu_t->data : nullptr;
    const float* gate_tbl = (n_gates > 0 && gu_t && gt_t) ? (const float*)gt_t->data : nullptr;
    const int active_gates = gate_tbl ? std::min<int>((int)n_gates, std::min<int>((int)gate_tbl[0], 4)) : 0;

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        const int32_t flag = (int32_t)ldi(on, offlin(on, r));
        const bool per_tok = (flag & 0x10) != 0;
        const int phase = flag & 0xF;
        const bool base_phase_ok =
            (!per_tok || post_router) &&
            ((phase >= 2 && phase <= 4) ||
             ((phase == 5 || phase == 6 || phase == 8 || phase == 9) && post_router));
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);

        if (base_phase_ok) {
            const int eff_phase = (phase == 5 || phase == 6 || phase == 8) ? 4 : (phase == 9 ? 2 : phase);
            const bool use_fact_out = (eff_phase == 4) && !per_tok && ((flag & 0x40) != 0) && sr_out != nullptr;
            int32_t sr_val = -1;
            if (per_tok) {
                if (tr && r < tok_cap) sr_val = tr[r];
            } else {
                const int slot = (flag >> 8) & 0xFF;
                if (use_fact_out) {
                    if (slot >= 0 && slot < out_slots) sr_val = sr_out[slot];
                } else {
                    if (slot >= 0 && slot < seq_slots) sr_val = sr[slot];
                }
            }
            if (sr_val >= 0) {
                const int r1 = sr_val & 0xF;
                const int r2 = (sr_val >> 4) & 0xF;
                if (r1 < n_routes) {
                    const int sq = (flag >> 20) & 0x3FF;
                    const float step_alpha = sq ? (float)sq * (1.0f / 128.0f) : 1.0f;
                    const int cq = (sr_val >> 8) & 0x1FF;
                    const float w1 = cq ? (float)cq * (1.0f / 128.0f) : 1.0f;
                    const int w2_q6 = (sr_val >> 17) & 0x7F;
                    const float w2 = (float)w2_q6 * (1.0f / 64.0f);
                    const int p_idx = eff_phase - 2;
                    const int e1_raw = rm[r1 * 3 + p_idx];
                    const int e1 = (e1_raw >= 0 && e1_raw < n_experts) ? e1_raw : -1;
                    int e2 = -1;
                    if (w2 > 0.0f && r2 < n_routes) {
                        const int e2_raw = rm[r2 * 3 + p_idx];
                        if (e2_raw >= 0 && e2_raw < n_experts && e2_raw != e1) e2 = e2_raw;
                    }
                    if (e1 >= 0 || e2 >= 0) {
                        const float eff_s1 = w1 * step_alpha;
                        const float eff_s2 = w2 * step_alpha;
                        int row_mode = (inject_mode == 5) ? 4 : ((inject_mode == 4) ? 3 : (int)inject_mode);
                        int mode_e = (e1 >= 0) ? e1 : e2;
                        if (inject_mode == 3) {
                            const int64_t mode_off = n_routes * 3;
                            const int m1 = (e1 >= 0 && mode_off + e1 < rm_nel) ? rm[mode_off + e1] : 0;
                            const int m2 = (e2 >= 0 && mode_off + e2 < rm_nel) ? rm[mode_off + e2] : 0;
                            row_mode = (m1 >= m2) ? m1 : m2;
                            if ((row_mode >= 2 && row_mode <= 4) && m1 != row_mode && m2 == row_mode) mode_e = e2;
                        }
                        float tp = target_proj;
                        if (inject_mode == 3 && (row_mode >= 2 && row_mode <= 4) && mode_e >= 0 && layer_idx >= 0) {
                            const int64_t tp_idx = n_routes * 3 + n_experts +
                                                   (layer_idx * n_experts + mode_e) * s_cnt +
                                                   (per_stream ? c : 0);
                            if (tp_idx >= 0 && tp_idx < rm_nel) tp = avx_i32_bits_to_f32(rm[tp_idx]);
                        }
                        const float* d1 = (e1 >= 0) ? (dp + (int64_t)e1 * dir_e_stride + c * dir_s_stride) : nullptr;
                        const float* d2 = (e2 >= 0) ? (dp + (int64_t)e2 * dir_e_stride + c * dir_s_stride) : nullptr;
                        avx_apply_stream_steer(h, hb, hs, c, n, d1, eff_s1, d2, eff_s2, row_mode, tp);
                    }
                }
            }
        }

        if (active_gates > 0 && phase != 0) {
            const int64_t tp_base = n_routes * 3 + n_experts;
            const bool per_gate_mu = ((int)gate_tbl[2] & 1) != 0;
            for (int g = 0; g < active_gates; ++g) {
                const float u = gate_u[r * n_gates + g];
                if (!(u > 0.0f)) continue;
                const float* cfg = gate_tbl + 16 + g * 16;
                const int ge = (int)cfg[9];
                if (ge < 0 || ge >= n_experts) continue;
                const int gm = (int)cfg[10];
                float gt = cfg[11];
                if (per_gate_mu && inject_mode == 3 && (gm >= 2 && gm <= 4) && layer_idx >= 0) {
                    const int64_t tp_idx = tp_base + (layer_idx * n_experts + ge) * s_cnt +
                                           (per_stream ? c : 0);
                    if (tp_idx >= 0 && tp_idx < rm_nel) gt = avx_i32_bits_to_f32(rm[tp_idx]);
                }
                const float* dg = dp + (int64_t)ge * dir_e_stride + c * dir_s_stride;
                avx_apply_stream_steer(h, hb, hs, c, n, dg, u, nullptr, 0.0f, gm, gt);
            }
        }
    }
    return RAD_OK;
}

/* ================================================================== hc_token_gate_eval */
AVX_KERNEL(hc_token_gate_eval) {
    if (!rad_args_have(a, 6)) return RAD_E_INVAL;
    const RadTensor* h       = &a->t[0];
    const RadTensor* gtbl    = &a->t[1];
    const RadTensor* on      = &a->t[2];
    const RadTensor* gstate  = &a->t[3];
    const RadTensor* rscores = &a->t[4];
    const RadTensor* ru      = &a->t[5];
    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 1);
    const int64_t n_gates   = p_int(a, "n_gates", 1);
    const int64_t max_slots = p_int(a, "max_slots", 256);
    if (n <= 0 || hc < 1 || n_gates < 1 || n_gates > 4 || max_slots < 1) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(on) < rows || numel(rscores) < rows * n_gates ||
        numel(ru) < rows * n_gates)
        return RAD_E_SHAPE;
    const float* tbl   = (const float*)gtbl->data;
    const float* st_in = (const float*)gstate->data;  /* STRICTLY READ-ONLY */
    float* sc_out = (float*)rscores->data;
    float* u_out  = (float*)ru->data;
    const int active_k = std::min<int>((int)n_gates, std::min<int>((int)tbl[0], 4));
    const int tbl_flags = (int)tbl[2];
    const bool per_gate_mu = (tbl_flags & 1) != 0;
    const bool gate_full   = ((tbl_flags & 2) != 0) && (hc > 1);
    const int64_t gw = gate_full ? hn : n;
    const float* mu_base = tbl + 80;
    const float* W_base  = tbl + 80 + (per_gate_mu ? (n_gates * gw) : gw);

    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = (int32_t)ldi(on, offlin(on, r));
        const int ph = flag & 0xF;
        const bool post_tool = (flag & 0x20) != 0;
        bool any_elig = false;
        bool elig[4] = { false, false, false, false };
        for (int k = 0; k < active_k; ++k) {
            const uint32_t pmask = (uint32_t)(int)tbl[16 + k * 16 + 8];
            const bool ok = (ph >= 1 && ph <= 6) && (((pmask >> ph) & 1u) != 0) &&
                            (((pmask & 0x80u) == 0u) || post_tool);
            elig[k] = ok;
            any_elig = any_elig || ok;
        }
        if (!any_elig) {
            for (int k = 0; k < n_gates; ++k) {
                sc_out[r * n_gates + k] = std::nanf("");
                u_out[r * n_gates + k]  = 0.0f;
            }
            continue;
        }
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        float* h_vec = scratch_f32((size_t)gw);
        float* tmp   = scratch_f32_b((size_t)gw);
        if (gate_full) {
            if (hs == 1) {
                const float* row = in_row(h, hb, gw, tmp);
                std::memcpy(h_vec, row, (size_t)gw * sizeof(float));
            } else {
                for (int64_t j = 0; j < gw; ++j) h_vec[j] = ldt(h, hb + j * hs);
            }
        } else {
            std::memset(h_vec, 0, (size_t)n * sizeof(float));
            for (int64_t c = 0; c < hc; ++c) {
                if (hs == 1) {
                    const float* row = in_row(h, hb + c * n, n, tmp);
                    int64_t j = 0;
                    for (; j + VF_N <= n; j += VF_N)
                        vf_storeu(h_vec + j, vf_add(vf_loadu(h_vec + j), vf_loadu(row + j)));
                    for (; j < n; ++j) h_vec[j] += row[j];
                } else {
                    for (int64_t j = 0; j < n; ++j) h_vec[j] += ldt(h, hb + (c * n + j) * hs);
                }
            }
            const float inv_hc = 1.0f / (float)hc;
            for (int64_t j = 0; j < n; ++j) h_vec[j] *= inv_hc;
        }
        if (!per_gate_mu) {
            double ss = 0.0;
            for (int64_t j = 0; j < gw; ++j) {
                const float d = h_vec[j] - mu_base[j];
                h_vec[j] = d;
                ss += (double)d * (double)d;
            }
            const double inv_norm = 1.0 / std::sqrt(ss + 1e-12);
            for (int k = 0; k < n_gates; ++k) {
                if (!elig[k]) {
                    sc_out[r * n_gates + k] = std::nanf("");
                    u_out[r * n_gates + k]  = 0.0f;
                    continue;
                }
                const float* cfg = tbl + 16 + k * 16;
                const double gsign = (cfg[12] != 0.0f) ? (double)cfg[14] : 1.0;
                const double acc = (double)dotf(h_vec, W_base + (int64_t)k * gw, gw);
                sc_out[r * n_gates + k] = (float)((double)cfg[7] + gsign * acc * inv_norm);
            }
        } else {
            for (int k = 0; k < n_gates; ++k) {
                if (!elig[k]) {
                    sc_out[r * n_gates + k] = std::nanf("");
                    u_out[r * n_gates + k]  = 0.0f;
                    continue;
                }
                const float* cfg  = tbl + 16 + k * 16;
                const float* mu_k = mu_base + (int64_t)k * gw;
                const float* wk   = W_base  + (int64_t)k * gw;
                double ss = 0.0;
                for (int64_t j = 0; j < gw; ++j) {
                    const float d = h_vec[j] - mu_k[j];
                    tmp[j] = d;
                    ss += (double)d * (double)d;
                }
                const double inv_norm = 1.0 / std::sqrt(ss + 1e-12);
                const double gsign = (cfg[12] != 0.0f) ? (double)cfg[14] : 1.0;
                const double acc = (double)dotf(tmp, wk, gw);
                sc_out[r * n_gates + k] = (float)((double)cfg[7] + gsign * acc * inv_norm);
            }
        }
    }

    const size_t st_elems = (size_t)(max_slots * n_gates * 2);
    float* local_st = scratch_f32(st_elems);
    std::memcpy(local_st, st_in, st_elems * sizeof(float));
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = (int32_t)ldi(on, offlin(on, r));
        const int slot = (flag >> 8) & 0xFF;
        for (int k = 0; k < n_gates; ++k) {
            const float sc = sc_out[r * n_gates + k];
            if (!std::isfinite(sc) || slot < 0 || slot >= max_slots || k >= active_k) {
                u_out[r * n_gates + k] = 0.0f;
                continue;
            }
            const float* cfg = tbl + 16 + k * 16;
            const float kp = cfg[0], ki = cfg[1], kd = cfg[2];
            const float gamma = cfg[3], i_max = cfg[4], u_max = cfg[5], thresh = cfg[6];
            float* st = local_st + (size_t)((slot * n_gates + k) * 2);
            if (cfg[12] != 0.0f) {
                const float tau_hi = cfg[13];
                const float gscale = cfg[15];
                float e_t = 0.0f;
                if (tau_hi > thresh) {
                    const float t = (sc - thresh) / (tau_hi - thresh);
                    e_t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
                } else {
                    e_t = (sc >= thresh) ? 1.0f : 0.0f;
                }
                const bool pid_on = (ki != 0.0f || kd != 0.0f || gamma != 0.0f);
                if (!pid_on) {
                    u_out[r * n_gates + k] = e_t * gscale;
                    st[0] = 0.0f;
                    st[1] = e_t;
                } else {
                    const float u_raw = kp * e_t + ki * st[0] + kd * (e_t - st[1]);
                    float I_next = gamma * st[0] + e_t;
                    if (I_next < 0.0f) I_next = 0.0f;
                    if (I_next > i_max) I_next = i_max;
                    float u_c = u_raw < 0.0f ? 0.0f : (u_raw > u_max ? u_max : u_raw);
                    u_out[r * n_gates + k] = u_c * gscale;
                    st[0] = I_next;
                    st[1] = e_t;
                }
                continue;
            }
            const float e = sc - thresh;
            float I_next = gamma * st[0] + e;
            if (I_next < 0.0f) I_next = 0.0f;
            if (I_next > i_max) I_next = i_max;
            const float p_term = kp * (e > 0.0f ? e : 0.0f);
            const float i_term = ki * I_next;
            const float d_err  = e - st[1];
            const float d_term = kd * (d_err > 0.0f ? d_err : 0.0f);
            float u = p_term + i_term + d_term;
            if (u < 0.0f) u = 0.0f;
            if (u > u_max) u = u_max;
            u_out[r * n_gates + k] = u;
            st[0] = I_next;
            st[1] = e;
        }
    }
    return RAD_OK;
}
