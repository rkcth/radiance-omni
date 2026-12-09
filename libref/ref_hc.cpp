/* ref_hc.cpp -- the gated residual, Qwen4-Exp's replacement for a pre-norm and a residual add.
 *
 * ============================== What it is ==============================
 *
 * The residual stream is `hc` times as wide as the model: hidden_size 2560 at hc_count 4 is a
 * 10240-wide stream through every layer, entered as four identical copies of the embedding and
 * collapsed once at the end. Each block reads a 2560 mix of the four and writes its output back
 * into all four; both the read's mix and the write's per-stream gain are data-dependent ("gated"),
 * so this is a pair of ops rather than a norm.
 *
 *   hc_read    N       = grouped_rmsnorm(h)              one rsqrt per 2560 stream, one gain of
 *                                                        10240 over all four, `1 + w`
 *              g       = sigmoid(W_up @ silu(W_down @ N / hc))
 *              x       = mean_over_streams(g * N)        the block's 2560 input
 *              inj[s]  = 2 * sigmoid(W_inj[s] . N / hc)  four scalars in (0, 2)
 *   hc_write   h[s]   += inj[s] * y                      for each stream s
 *
 * The write reads the unnormed `h`, not `N`: upstream computes `hyper_input + injection` with
 * `hyper_input` the read's argument, so the normalisation feeds only the block input and the gates.
 * Writing into `N` would re-normalise the residual at each of the 96 connections and diverge within
 * a few layers while still producing fluent text.
 *
 * The mix is a mean (`.mean(dim=-2)` over hc), and both gate arguments are separately divided by
 * hc (`/ self.hc_count` before the silu and before the inject sigmoid): three independent
 * divisions, all upstream's.
 *
 * ============================== Why the quantiser is in the read ==============================
 *
 * `q` and `s` are optional outputs. Present, the read also emits the fp8 block-scaled `x` the next
 * projection's GEMM wants, keeping the launch count equal to a pre-norm model's (each launch has a
 * fixed cost, and there are 96 connections). Absent, `x` is bf16 and the caller quantises it: the
 * final mixer feeds the bf16 lm_head.
 *
 * Codes are taken from `x` narrowed to its dtype, not from the f32 accumulator, as a fused kernel
 * must (the GDN out-projection quantiser follows the same rule, libref/ref_gdn.cpp).
 *
 * `rq` and `rs` extend this one consumer further: had_quant_act_fp8 of the stored `x`, for expert
 * planes stored with a 128-wide Hadamard.
 */
#include "ref_common.h"
#include "ref_ops.h"
#include "rad_host_planes.h"

#include <cmath>

using namespace ref;
using namespace rad_host_planes;

/* ------------------------------------------------------------------ hc_enter */
/* The wide stream's initial value: hc identical copies of the embedding. Separate from the
 * embedding lookup, whose output width is n. The streams diverge at the first connection, since
 * each block writes into them with different per-stream gains. */
int ref_hc_enter(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* h = &a->t[1];
    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(h) < rows * hc * n) return RAD_E_SHAPE;
    REF_PAR_FOR(rows * hc * n)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(x, r, n), hb = rowoff(h, r, hc * n);
        const int64_t xs = laststride(x), hs = laststride(h);
        for (int64_t i = 0; i < n; ++i) {
            const float v = ldt(x, xb + i * xs);
            for (int64_t c = 0; c < hc; ++c) stt(h, hb + (c * n + i) * hs, v);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_read */
int ref_hc_read(const RadArgs* a, RadStream) {
    /* Not `have(a, 6)`: operand 4, the inject weight, is optional (the final mixer has none).
     * Operands 0..3 and 5 are required. */
    if (a->n_t < 6) return RAD_E_INVAL;
    if (!rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 2) || !rad_arg_in(a, 3) ||
        !rad_arg_in(a, 5)) return RAD_E_INVAL;
    const RadTensor* h    = &a->t[0];
    const RadTensor* w    = &a->t[1];
    const RadTensor* down = &a->t[2];
    const RadTensor* up   = &a->t[3];
    const RadTensor* injw = t_in(a, 4);          /* absent on the final mixer */
    const RadTensor* x    = &a->t[5];
    const RadTensor* inj  = rad_arg_in(a, 6);    /* an OUT; same optional test */
    const RadTensor* q    = rad_arg_in(a, 7);
    const RadTensor* s    = rad_arg_in(a, 8);
    const RadTensor* rq   = rad_arg_in(a, 9);    /* the rotated fp8 form, for a w4a8h consumer */
    const RadTensor* rs   = rad_arg_in(a, 10);

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const int64_t lr = p_int(a, "lowrank", 0);
    const float  eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    if (n <= 0 || hc <= 1 || lr <= 0) return RAD_E_SHAPE;
    const int64_t hn = hc * n;

    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(x) < rows * n || numel(w) < hn) return RAD_E_SHAPE;
    /* The mixing matrices are plain, or codes and a scale plane joined (ref_planes.h; `mix`
     * e4m3), read element by element as the core's decoder gives them. A plain matrix's dtype is
     * what the gate it feeds is rounded to; a joined one's gates are rounded to h's. */
    ScaledRows jd, ju;
    const bool jdown = is_joined(down), jup = is_joined(up);
    if (jdown) RAD_REF_TRY(scaled_rows(down, lr, hn, &jd));
    else if (numel(down) < lr * hn) return RAD_E_SHAPE;
    if (jup) RAD_REF_TRY(scaled_rows(up, hn, lr, &ju));
    else if (numel(up) < hn * lr) return RAD_E_SHAPE;
    const uint32_t ddt = jdown ? h->dtype : down->dtype, udt = jup ? h->dtype : up->dtype;
    if (injw && numel(injw) < hc * hn) return RAD_E_SHAPE;
    /* An inject weight without an inject output would compute scalars nobody reads; refused. */
    if (injw && (!inj || !inj->data || numel(inj) < rows * hc)) return RAD_E_SHAPE;

    int64_t g = 0;
    int64_t ngrp = 0;
    if (q && q->data) {
        g = p_int(a, "group", 0);
        if (g <= 0 || g > n) g = n;
        ngrp = (n + g - 1) / g;
        if (numel(q) < rows * n || !s || !s->data || numel(s) < rows * ngrp) return RAD_E_SHAPE;
    }
    /* The rotated form rotates each scale group whole, so the group must be a power of two that
     * tiles the row; no weight block was rotated across padding. The result is the
     * rotated quantiser's (had_quant_act_i8g's at int8 codes) of the stored `x`. */
    int64_t rg = 0;
    if (rq) {
        rg = p_int(a, "group", 0);
        if (!pow2(rg) || n % rg != 0 || !rs || numel(rq) < rows * n || numel(rs) < rows * (n / rg))
            return RAD_E_SHAPE;
        if (rg > REF_HAD_MAX) return RAD_E_UNSUPPORTED;
    }

    REF_PAR_FOR(rows * hn * (2 * lr + hc))
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t hb = rowoff(h, r, hn), xb = rowoff(x, r, n);
        const int64_t hs = laststride(h), xs = laststride(x), ws = laststride(w);

        /* ---- grouped norm: one rsqrt per stream over its n, then the full-width gain. N is
         * rounded to h's dtype: upstream's norm returns `.type_as(x)`, so every product reads it
         * rounded. */
        std::vector<float> N((size_t)hn);
        for (int64_t c = 0; c < hc; ++c) {
            double ss = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const float v = ldt(h, hb + (c * n + i) * hs);
                ss += (double)v * (double)v;
            }
            const float sc = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = c * n + i;
                N[(size_t)j] = round_dt(h->dtype,
                                        ldt(h, hb + j * hs) * sc * (ldt(w, j * ws) + wadd));
            }
        }

        /* ---- read gate: hc*n -> lowrank -> hc*n, silu between and sigmoid after. */
        std::vector<float> d((size_t)lr);
        for (int64_t j = 0; j < lr; ++j) {
            float acc = 0.0f;
            const int64_t db = jdown ? 0 : rowoff(down, j, hn);
            const int64_t ds = laststride(down);
            for (int64_t i = 0; i < hn; ++i)
                acc += N[(size_t)i] * (jdown ? jd.at(j, i) : ldt(down, db + i * ds));
            d[(size_t)j] = round_dt(ddt, act_silu(acc / (float)hc));
        }

        /* ---- the gated mix, averaged over the streams. */
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t c = 0; c < hc; ++c) {
                const int64_t row = c * n + i;
                const int64_t ub = jup ? 0 : rowoff(up, row, lr);
                const int64_t us = laststride(up);
                float gv = 0.0f;
                for (int64_t j = 0; j < lr; ++j)
                    gv += d[(size_t)j] * (jup ? ju.at(row, j) : ldt(up, ub + j * us));
                acc += round_dt(udt, act_sigmoid(gv)) * N[(size_t)row];
            }
            stt(x, xb + i * xs, acc / (float)hc);
        }

        /* ---- per-stream write gates. */
        if (injw && inj) {
            const int64_t ib = rowoff(inj, r, hc), is = laststride(inj);
            for (int64_t c = 0; c < hc; ++c) {
                float acc = 0.0f;
                const int64_t jb = rowoff(injw, c, hn), js = laststride(injw);
                for (int64_t i = 0; i < hn; ++i) acc += N[(size_t)i] * ldt(injw, jb + i * js);
                stt(inj, ib + c * is, 2.0f * act_sigmoid(acc / (float)hc));
            }
        }

        /* ---- optional fp8 form of x, from the stored values. */
        if (q && q->data) {
            const int64_t qb = rowoff(q, r, n), qs = laststride(q);
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                const int64_t k0 = gi * g, k1 = (k0 + g < n) ? k0 + g : n;
                const float sc = q8_group([&](int64_t i) { return ldt(x, xb + (k0 + i) * xs); },
                                           k1 - k0, q->dtype == RAD_I8 ? 127.0f : 448.0f, q,
                                           qb + k0 * qs, qs);
                stt(s, rowoff(s, r, ngrp) + gi * laststride(s), sc);
            }
        }

        /* ---- optional rotated form of x, from the same stored values: E4M3 codes, or int8
         * (had_quant_act_i8g's) where the buffer is. */
        if (rq) {
            float buf[REF_HAD_MAX];
            const int64_t qb = rowoff(rq, r, n), qs = laststride(rq), rgrp = n / rg;
            for (int64_t gi = 0; gi < rgrp; ++gi) {
                const int64_t k0 = gi * rg;
                for (int64_t i = 0; i < rg; ++i) buf[i] = ldt(x, xb + (k0 + i) * xs);
                fwht(buf, rg);
                const float sc = q8_group([&](int64_t i) { return buf[i]; }, rg,
                                           rq->dtype == RAD_I8 ? 127.0f : 448.0f, rq,
                                           qb + k0 * qs, qs);
                stt(rs, rowoff(rs, r, rgrp) + gi * laststride(rs), sc);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_write */
/* h[s] += inj[s] * y for each of the hc streams, in place on the stream the paired read was given
 * (which the read left unchanged). */
int ref_hc_write(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor* y   = &a->t[0];
    const RadTensor* inj = &a->t[1];
    const RadTensor* h   = &a->t[2];

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t hn = hc * n;

    const int64_t rows = numel(y) / n;
    if (rows <= 0 || numel(h) < rows * hn || numel(inj) < rows * hc) return RAD_E_SHAPE;

    REF_PAR_FOR(rows * hn)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t yb = rowoff(y, r, n), hb = rowoff(h, r, hn), ib = rowoff(inj, r, hc);
        const int64_t ys = laststride(y), hs = laststride(h), is = laststride(inj);
        for (int64_t c = 0; c < hc; ++c) {
            const float gain = ldt(inj, ib + c * is);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) + gain * ldt(y, yb + i * ys));
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_write_read */
/* The previous connection's write fused in front of this read: h[s] += inj_prev[s] * x (x holding the
 * previous block's output on entry), then hc_read of the updated h. Operand 11 is inj_prev; the rest
 * are hc_read's. The oracle is the unfused pair, in order. */
int ref_hc_write_read(const RadArgs* a, RadStream s) {
    if (a->n_t < 12 || !rad_arg_in(a, 0) || !rad_arg_in(a, 5) || !rad_arg_in(a, 11)) return RAD_E_INVAL;
    const RadTensor* h   = &a->t[0];
    const RadTensor* y   = &a->t[5];
    const RadTensor* inj = &a->t[11];
    if (a->n_t > 6 && a->t[6].data && a->t[6].data == inj->data) return RAD_E_INVAL;

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(y) < rows * n || numel(inj) < rows * hc) return RAD_E_SHAPE;

    REF_PAR_FOR(rows * hn)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t yb = rowoff(y, r, n), hb = rowoff(h, r, hn), ib = rowoff(inj, r, hc);
        const int64_t ys = laststride(y), hs = laststride(h), is = laststride(inj);
        for (int64_t c = 0; c < hc; ++c) {
            const float gain = ldt(inj, ib + c * is);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) + gain * ldt(y, yb + i * ys));
            }
        }
    }
    return ref_hc_read(a, s);
}

/* ------------------------------------------------------------------ hc_project */
/* The control vector's projection: h[row, s*n + i] -= scale * (h . v) * v, for each of the hc
 * streams s, on the rows whose `on` flag is 1.
 *
 * `v` is one layer's unit direction (the engine normalises the file's rows when it uploads them)
 * and `scale` is the norm the file stored for that layer, so this is exactly llama.cpp's
 * `--cvec-mode project` with its `llama_adapter_cvec` (the package's 02-cvec-projection-mode
 * patch): the dot is taken per hyper-connection stream, as `mul_mat` over a [n, hc, tokens] view
 * gives it, and not on the stream mean.
 *
 * A row whose flag is 0 is not touched: no read, no write, so an unprojected request's activations
 * are the stock model's. (A deployment that merely *has* the table loaded is not bit-identical to
 * one without it -- the table's VRAM moves the expert/KV plan -- but that is placement, not this
 * op.)
 *
 * `on` is an int32 per row (core derive.cpp's `projection_on_rows`); the direction is f32. A
 * nonzero `on` also names the row's direction: the n elements at `v + (on - 1)`, so 1 is `v`
 * itself and, with control-vector slots, each row reads its own slot's block of the table `v`
 * points into (contiguous f32 then). */
int ref_hc_project(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor* h  = &a->t[0];
    const RadTensor* v  = &a->t[1];
    const RadTensor* on = &a->t[2];

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const float   sc = p_f32(a, "scale", 1.0f);
    if (n <= 0 || hc < 1) return RAD_E_SHAPE;   /* hc 1: a plain residual stream */
    const int64_t v_nel = numel(v);
    if (v_nel < n) return RAD_E_SHAPE;
    const bool per_stream = (hc > 1 && v_nel == hc * n);
    if (v_nel != n && !per_stream) return RAD_E_SHAPE;
    const int64_t vstride = per_stream ? n : 0;
    const int64_t hn = hc * n;

    const int64_t rows = rows_of(h, hn);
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
        if (cond_tbl->dtype != RAD_F32 ||
            (cond_state->dtype != RAD_F32 && cond_state->dtype != RAD_I32 && cond_state->dtype != RAD_U32))
            return RAD_E_DTYPE;
        if (__builtin_mul_overflow(cond_slots, cond_stride, &tbl_need) ||
            __builtin_add_overflow(tbl_need, 512ll * cond_slots, &p2_min))
            return RAD_E_SHAPE;
        if (numel(cond_on) < rows || numel(cond_tbl) < tbl_need ||
            numel(cond_state) < 2ll * 256 * cond_slots)
            return RAD_E_SHAPE;
        ctbl_p = (const float*) cond_tbl->data;
        cact_p = (int32_t*) cond_state->data;
        csc_p  = (float*) cond_state->data + (size_t)(256 * cond_slots);
        if (v->dtype != RAD_F32 || laststride(v) != 1) {
            for (int64_t s = 0; s < cond_slots; ++s) {
                const uint32_t ew = (uint32_t) f32_i32(ctbl_p[(size_t)(s * cond_stride + 4)]);
                if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x1u) != 0u)
                    return RAD_E_UNSUPPORTED;
            }
        }
        const float inv_hc = 1.0f / (float) hc;
        /* Pass 1: evaluate conditional probe on unmodified h for any prefill-last row at layer_idx. */
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t cflag = (int32_t) ld_int(cond_on->dtype, cond_on->data, offlin(cond_on, r));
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

    /* Rows are independent: each dot is over one row's own streams. The parallel index is the
     * (row, stream) pair, so one row's hc streams may run on different threads without sharing an
     * accumulator. Positive `sw` projects along `v + (sw - 1) + c * vstride`; negative `sw` adds
     * `scale * d` with `d` at `v + (-sw - 1) + c * vstride`. */
    REF_PAR_FOR(rows * hc)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        const int64_t sw = ld_int(on->dtype, on->data, offlin(on, r));
        if (sw == 0) continue;
        int64_t rslot = -1;
        if (has_cond) {
            const int32_t cflag = (int32_t) ld_int(cond_on->dtype, cond_on->data, offlin(cond_on, r));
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
        const int64_t vl = laststride(v);
        if (sw < 0) {
            const int64_t vb = rowoff(v, 0, per_stream ? hn : n) + (-sw - 1) + c * vstride;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) + sc * ldt(v, vb + i * vl));
            }
            continue;
        }
        int64_t dir2_off = 0;
        if (has_cond && rslot >= 0 && rslot < cond_slots) {
            const float* rec = ctbl_p + (size_t)(rslot * cond_stride);
            const uint32_t ew = (uint32_t) f32_i32(rec[4]);
            if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x1u) != 0u) {
                const uint64_t lo = (uint32_t) f32_i32(rec[6]);
                const uint64_t hi = (uint32_t) f32_i32(rec[7]);
                dir2_off = (int64_t)((hi << 32) | lo);
            }
        }
        const int64_t vb = rowoff(v, 0, per_stream ? hn : n) + (sw - 1) + c * vstride;
        if (dir2_off > 0) {
            const int64_t vb2 = vb + dir2_off;
            double acc1 = 0.0, acc2 = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const double hv = (double) ldt(h, hb + (c * n + i) * hs);
                acc1 += hv * (double) ldt(v, vb  + i * vl);
                acc2 += hv * (double) ldt(v, vb2 + i * vl);
            }
            const float g1 = (float) (acc1 * (double) sc);
            const float g2 = (float) (acc2 * (double) sc);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) - g1 * ldt(v, vb + i * vl) - g2 * ldt(v, vb2 + i * vl));
            }
            continue;
        }
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i)
            acc += (double) ldt(h, hb + (c * n + i) * hs) * (double) ldt(v, vb + i * vl);
        const float g = (float) (acc * (double) sc);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t j = hb + (c * n + i) * hs;
            stt(h, j, ldt(h, j) - g * ldt(v, vb + i * vl));
        }
    }
    return RAD_OK;
}

static inline float ref_i32_bits_to_f32(int32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline int32_t ref_cast_select_route(const double* scores, int n_routes,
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

int ref_hc_cast_route(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor* h    = &a->t[0];
    const RadTensor* rtbl = &a->t[1];
    const RadTensor* on   = &a->t[2];
    const RadTensor* seq  = &a->t[3];
    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 1);
    const int64_t n_routes  = p_int(a, "n_routes", 1);
    const int64_t max_slots = p_int(a, "max_slots", 256);
    const float min_margin     = p_f32(a, "min_margin", 0.0f);
    const float soft_margin    = p_f32(a, "soft_margin", 0.0f);
    const float top2_min_score = p_f32(a, "top2_min_score", 0.0f);
    const int64_t ood_rank     = p_int(a, "ood_rank", 0);
    const int64_t ood_whiten   = p_int(a, "ood_whiten_mode", 0);
    const int64_t router_full  = p_int(a, "router_full_stream", 0);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || max_slots <= 0 ||
        ood_rank < 0 || ood_rank > 128 || ood_whiten < 0 || ood_whiten > 2)
        return RAD_E_SHAPE;
    if (rtbl->dtype != RAD_F32 || seq->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t hn = hc * n;
    const bool full_stream = (router_full != 0) && (hc > 1);
    const int64_t rw = full_stream ? hn : n;
    const int64_t rows = rows_of(h, hn);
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
    if (tok && tok->dtype != RAD_I32) return RAD_E_DTYPE;
    int32_t* tr = nullptr;
    int64_t tok_cap = 0;
    int64_t seq_slots = max_slots;
    if (tok) {
        tr = (int32_t*)tok->data;
        tok_cap = numel(tok);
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
    const float    out_min_margin   = (fact_hdr_ok && fmeta[3] >= 0) ? ref_i32_bits_to_f32(fmeta[3]) : min_margin;
    const RadTensor* ood_t = (a->n_t > 5 && a->t[5].data) ? &a->t[5] : nullptr;
    if (ood_t && ood_t->dtype != RAD_F32) return RAD_E_DTYPE;
    float* ood_out = ood_t ? (float*)ood_t->data : nullptr;
    const int64_t ood_cap = ood_t ? numel(ood_t) : 0;
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = (int32_t)ld_int(on->dtype, on->data, offlin(on, r));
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
        std::vector<double> mean_h((size_t)rw, 0.0);
        double ss = 0.0;
        if (full_stream) {
            for (int64_t j = 0; j < rw; ++j) {
                const double d = (double)ldt(h, hb + j * hs) - (double)rt[j];
                mean_h[(size_t)j] = d;
                ss += d * d;
            }
        } else {
            const double inv_hc = 1.0 / (double)hc;
            for (int64_t j = 0; j < n; ++j) {
                double hv = 0.0;
                for (int64_t c = 0; c < hc; ++c) hv += (double)ldt(h, hb + (c * n + j) * hs);
                const double d = hv * inv_hc - (double)rt[j];
                mean_h[(size_t)j] = d;
                ss += d * d;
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
                    const double wd = mean_h[(size_t)j] * (double)ws[j];
                    ss_w += wd * wd;
                }
                norm_sq = ss_w;
            }
            const bool ood_norm = (ood_whiten != 2);
            const double s_ood  = ood_norm ? (1.0 / std::sqrt(norm_sq + 1e-12)) : 1.0;
            const double z_sq   = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
            double proj_sq = 0.0;
            for (int64_t k = 0; k < ood_rank; ++k) {
                const float* uk = u_ood + k * rw;
                double acc = 0.0;
                if (ws) {
                    for (int64_t j = 0; j < rw; ++j)
                        acc += (mean_h[(size_t)j] * (double)ws[j]) * (double)uk[j];
                } else {
                    for (int64_t j = 0; j < rw; ++j)
                        acc += mean_h[(size_t)j] * (double)uk[j];
                }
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
            const float* wc = rt + (1 + c) * rw;
            double acc = 0.0;
            for (int64_t j = 0; j < rw; ++j) acc += mean_h[(size_t)j] * (double)wc[j];
            scores[c] = (double)bias[c] + acc * inv_norm;
        }
        if (write_tok || write_slot) {
            const int32_t out_val = ref_cast_select_route(
                scores, (int)n_routes, bias, has_meta,
                fact_mode ? think_head_mask : 0xFFFFu, turn_ctx,
                min_margin, soft_margin, top2_min_score);
            if (write_tok)  tr[r]    = out_val;
            if (write_slot) sr[slot] = out_val;
        }
        if (write_out) {
            sr_out[slot] = ref_cast_select_route(
                scores, (int)n_routes, bias, has_meta,
                output_head_mask, /*ctx_bits=*/0u,
                out_min_margin, soft_margin, top2_min_score);
        }
    }
    return RAD_OK;
}

static void ref_apply_stream_steer(const RadTensor* h, int64_t hb, int64_t hs,
                                   int64_t c, int64_t n,
                                   const float* d1, float s1, const float* d2, float s2,
                                   int mode, float target_proj) {
    if (mode == 0) {
        for (int64_t j = 0; j < n; ++j) {
            const int64_t idx = hb + (c * n + j) * hs;
            float v = ldt(h, idx);
            if (d1) v += s1 * d1[j];
            if (d2) v += s2 * d2[j];
            stt(h, idx, v);
        }
        return;
    }
    double h_sq = 0.0, v_sq = 0.0, hv = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        const double hj = (double)ldt(h, hb + (c * n + j) * hs);
        double vj = 0.0;
        if (d1) vj += (double)s1 * (double)d1[j];
        if (d2) vj += (double)s2 * (double)d2[j];
        h_sq += hj * hj;
        v_sq += vj * vj;
        hv   += hj * vj;
    }
    if (!std::isfinite(h_sq) || !std::isfinite(v_sq) || !std::isfinite(hv) || h_sq <= 1e-24 || v_sq <= 1e-24) return;
    const double h_norm = std::sqrt(h_sq);
    const double v_norm = std::sqrt(v_sq);
    double coeff_h = 1.0, coeff_v = 1.0;
    if (mode == 4) {
        /* RAD_STEER_GEODESIC_COS: exact norm-preserving great-circle rotation in span(h, d_hat)
         * toward target cosine c_star (two-pass direct orthogonal residual — immune to
         * h_sq - proj^2 cancellation on antiparallel h = -k*v). */
        if (!std::isfinite(target_proj)) return;
        const double proj   = hv / v_norm;
        const double c0     = std::max(-1.0, std::min(1.0, proj / h_norm));
        const double c_star = std::max(-1.0, std::min(1.0, (double)target_proj));
        if (c0 >= c_star) return;
        const double proj_scale = hv / v_sq;
        double perp_sq = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double hj = (double)ldt(h, hb + (c * n + j) * hs);
            double vj = 0.0;
            if (d1) vj += (double)s1 * (double)d1[j];
            if (d2) vj += (double)s2 * (double)d2[j];
            const double pj = hj - proj_scale * vj;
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
        for (int64_t j = 0; j < n; ++j) {
            const int64_t idx = hb + (c * n + j) * hs;
            const double hj = (double)ldt(h, idx);
            double vj = 0.0;
            if (d1) vj += (double)s1 * (double)d1[j];
            if (d2) vj += (double)s2 * (double)d2[j];
            const double pj = hj - proj_scale * vj;
            stt(h, idx, (float)(a_v * vj + a_p * pj));
        }
        return;
    } else {
        double step = 1.0;
        double post_sq = h_sq + 2.0 * hv + v_sq;
        if (mode == 2 || mode == 3) {
            if (!std::isfinite(target_proj)) return;
            const double proj = hv / v_norm;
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
    for (int64_t j = 0; j < n; ++j) {
        const int64_t idx = hb + (c * n + j) * hs;
        const double hj = (double)ldt(h, idx);
        double vj = 0.0;
        if (d1) vj += (double)s1 * (double)d1[j];
        if (d2) vj += (double)s2 * (double)d2[j];
        stt(h, idx, (float)(coeff_h * hj + coeff_v * vj));
    }
}

int ref_hc_cast_add(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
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
    if (dir->dtype != RAD_F32 || rmap->dtype != RAD_I32 || seq->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t hn = hc * n;
    const int64_t rows = rows_of(h, hn);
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
    if (tok && tok->dtype != RAD_I32) return RAD_E_DTYPE;
    const int32_t* tr = nullptr;
    int64_t tok_cap = 0;
    int64_t seq_slots = max_slots;
    if (tok) {
        tr = (const int32_t*)tok->data;
        tok_cap = numel(tok);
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
    int64_t gu_cap = 0;
    if (n_gates > 0 && gu_t && gt_t) {
        if (gu_t->dtype != RAD_F32 || gt_t->dtype != RAD_F32) return RAD_E_DTYPE;
        if (numel(gt_t) < 80) return RAD_E_SHAPE;
        gu_cap = numel(gu_t) / n_gates;
    }
    const float* gate_u   = (n_gates > 0 && gu_t && gt_t && gu_cap > 0) ? (const float*)gu_t->data : nullptr;
    const float* gate_tbl = (n_gates > 0 && gu_t && gt_t && gu_cap > 0) ? (const float*)gt_t->data : nullptr;
    const int active_gates = gate_tbl ? std::min<int>((int)n_gates, std::min<int>((int)gate_tbl[0], 4)) : 0;

    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = (int32_t)ld_int(on->dtype, on->data, offlin(on, r));
        const bool per_tok = (flag & 0x10) != 0;
        int phase = flag & 0xF;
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
                        const int64_t tp_base = n_routes * 3 + n_experts;
                        for (int64_t c = 0; c < hc; ++c) {
                            const float* d1 = (e1 >= 0) ? (dp + (int64_t)e1 * dir_e_stride + c * dir_s_stride) : nullptr;
                            const float* d2 = (e2 >= 0) ? (dp + (int64_t)e2 * dir_e_stride + c * dir_s_stride) : nullptr;
                            float tp = target_proj;
                            if (inject_mode == 3 && (row_mode >= 2 && row_mode <= 4) && mode_e >= 0 && layer_idx >= 0) {
                                const int64_t tp_idx = tp_base + (layer_idx * n_experts + mode_e) * s_cnt + (per_stream ? c : 0);
                                if (tp_idx >= 0 && tp_idx < rm_nel) tp = ref_i32_bits_to_f32(rm[tp_idx]);
                            }
                            ref_apply_stream_steer(h, hb, hs, c, n, d1, eff_s1, d2, eff_s2, row_mode, tp);
                        }
                    }
                }
            }
        }

        if (active_gates > 0 && r < gu_cap && phase != 0) {
            const int64_t tp_base = n_routes * 3 + n_experts;
            const bool per_gate_mu = ((int)gate_tbl[2] & 1) != 0;
            for (int k = 0; k < active_gates; ++k) {
                const float u = gate_u[r * n_gates + k];
                if (!(u > 0.0f)) continue;
                const float* cfg = gate_tbl + 16 + k * 16;
                const int ge = (int)cfg[9];
                if (ge < 0 || ge >= n_experts) continue;
                const int gm = (int)cfg[10];
                for (int64_t c = 0; c < hc; ++c) {
                    float gt = cfg[11];
                    if (per_gate_mu && inject_mode == 3 && (gm >= 2 && gm <= 4) && layer_idx >= 0) {
                        const int64_t tp_idx = tp_base + (layer_idx * n_experts + ge) * s_cnt + (per_stream ? c : 0);
                        if (tp_idx >= 0 && tp_idx < rm_nel) gt = ref_i32_bits_to_f32(rm[tp_idx]);
                    }
                    const float* dg = dp + (int64_t)ge * dir_e_stride + c * dir_s_stride;
                    ref_apply_stream_steer(h, hb, hs, c, n, dg, u, nullptr, 0.0f, gm, gt);
                }
            }
        }
    }
    return RAD_OK;
}

int ref_hc_token_gate_eval(const RadArgs* a, RadStream) {
    if (!have(a, 6)) return RAD_E_INVAL;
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
    const int64_t rows = rows_of(h, hn);
    if (gtbl->dtype != RAD_F32 || gstate->dtype != RAD_F32 ||
        rscores->dtype != RAD_F32 || ru->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (rows <= 0 || numel(on) < rows || numel(rscores) < rows * n_gates ||
        numel(ru) < rows * n_gates || numel(gtbl) < 80 ||
        numel(gstate) < max_slots * n_gates * 2)
        return RAD_E_SHAPE;
    const float* tbl = (const float*)gtbl->data;
    const float* st_in = (const float*)gstate->data;  /* STRICTLY READ-ONLY! */
    float* sc_out = (float*)rscores->data;
    float* u_out  = (float*)ru->data;
    const int active_k = std::min<int>((int)n_gates, std::min<int>((int)tbl[0], 4));
    const int tbl_flags = (int)tbl[2];
    const bool per_gate_mu = (tbl_flags & 1) != 0;
    const bool gate_full   = ((tbl_flags & 2) != 0) && (hc > 1);
    const int64_t gw = gate_full ? hn : n;
    const int64_t gtbl_need = 80 + (per_gate_mu ? (n_gates * gw) : gw) + n_gates * gw;
    if (active_k > 0 && numel(gtbl) < gtbl_need) return RAD_E_SHAPE;
    const float* mu_base = tbl + 80;
    const float* W_base  = tbl + 80 + (per_gate_mu ? (n_gates * gw) : gw);

    /* Pass 1: raw per-row scores [rows, n_gates] (NaN for phase-ineligible rows). */
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = (int32_t)ld_int(on->dtype, on->data, offlin(on, r));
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
        const double inv_hc = 1.0 / (double)hc;
        if (!per_gate_mu) {
            std::vector<double> mean_h((size_t)gw, 0.0);
            double ss = 0.0;
            if (gate_full) {
                for (int64_t j = 0; j < gw; ++j) {
                    const double d = (double)ldt(h, hb + j * hs) - (double)mu_base[j];
                    mean_h[(size_t)j] = d;
                    ss += d * d;
                }
            } else {
                for (int64_t j = 0; j < n; ++j) {
                    double hv = 0.0;
                    for (int64_t c = 0; c < hc; ++c) hv += (double)ldt(h, hb + (c * n + j) * hs);
                    const double d = hv * inv_hc - (double)mu_base[j];
                    mean_h[(size_t)j] = d;
                    ss += d * d;
                }
            }
            const double inv_norm = 1.0 / std::sqrt(ss + 1e-12);
            for (int k = 0; k < n_gates; ++k) {
                if (!elig[k]) {
                    sc_out[r * n_gates + k] = std::nanf("");
                    u_out[r * n_gates + k]  = 0.0f;
                    continue;
                }
                const float* cfg = tbl + 16 + k * 16;
                const float* wk  = W_base + (int64_t)k * gw;
                const double gsign = (cfg[12] != 0.0f) ? (double)cfg[14] : 1.0;
                double acc = 0.0;
                for (int64_t j = 0; j < gw; ++j) acc += mean_h[(size_t)j] * (double)wk[j];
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
                double ss = 0.0, acc = 0.0;
                if (gate_full) {
                    for (int64_t j = 0; j < gw; ++j) {
                        const double d = (double)ldt(h, hb + j * hs) - (double)mu_k[j];
                        ss  += d * d;
                        acc += d * (double)wk[j];
                    }
                } else {
                    for (int64_t j = 0; j < n; ++j) {
                        double hv = 0.0;
                        for (int64_t c = 0; c < hc; ++c) hv += (double)ldt(h, hb + (c * n + j) * hs);
                        const double d = hv * inv_hc - (double)mu_k[j];
                        ss  += d * d;
                        acc += d * (double)wk[j];
                    }
                }
                const double inv_norm = 1.0 / std::sqrt(ss + 1e-12);
                const double gsign = (cfg[12] != 0.0f) ? (double)cfg[14] : 1.0;
                sc_out[r * n_gates + k] = (float)((double)cfg[7] + gsign * acc * inv_norm);
            }
        }
    }

    /* Pass 2: speculative-local Leaky-PID or soft-ramp preview chained per card slot strictly in
     * local registers (NEVER mutating `st_in`), matching non-speculative step-by-step bit-for-bit! */
    std::vector<float> local_st((size_t)(max_slots * n_gates * 2));
    std::memcpy(local_st.data(), st_in, local_st.size() * sizeof(float));
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = (int32_t)ld_int(on->dtype, on->data, offlin(on, r));
        const int slot = (flag >> 8) & 0xFF;
        for (int k = 0; k < n_gates; ++k) {
            const float sc = sc_out[r * n_gates + k];
            if (!std::isfinite(sc) || slot < 0 || slot >= max_slots || k >= active_k) {
                u_out[r * n_gates + k] = 0.0f;
                continue;
            }
            const float* cfg = tbl + 16 + k * 16;
            const float kp     = cfg[0];
            const float ki     = cfg[1];
            const float kd     = cfg[2];
            const float gamma  = cfg[3];
            const float i_max  = cfg[4];
            const float u_max  = cfg[5];
            const float thresh = cfg[6];
            float* st = local_st.data() + (size_t)((slot * n_gates + k) * 2);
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

/* ================================================================== mtp_enter
 *
 * The multi-token-prediction head's entry for a model whose residual stream is `hc` wide.
 *
 * A pre-norm MTP head (Qwen3.5, Qwen3-Next, DeepSeek-V3) joins the trunk's hidden state and the
 * next token's embedding with one `fc` over their concatenation (the architecture's MTP block:
 * two rmsnorms into one buffer, one gemm_nt). Qwen4-Exp's hidden state is the wide stream and the
 * checkpoint carries two square matrices,
 *
 *     mtp.fc_hidden.weight        [n, n]        mtp.pre_fc_norm_hidden.weight       [hc * n]
 *     mtp.fc_embedding.weight     [n, n]        mtp.pre_fc_norm_embedding.weight    [n]
 *
 * so the hidden half is `fc_h` applied to each of the hc sub-streams (upstream's
 * `.unflatten(-1, (hc_count, hidden_size))` idiom) and the embedding half is one n-wide product
 * added into all of them, the broadcast the trunk enters the stream with (`hidden_states.repeat`).
 *
 *     rs_e      = rsqrt(mean(e^2) + eps)
 *     ne[j]     = e[j] * rs_e * (w_e[j] + wadd)
 *     fe[i]     = sum_j fc_e[i][j] * ne[j]
 *     rs[k]     = rsqrt(mean(h[k*n .. k*n+n)^2) + eps)          -- `ngroup` == hc
 *     nh[k][j]  = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)
 *     x[k*n+i]  = sum_j fc_h[i][j] * nh[k][j] + fe[i]
 *
 * One op rather than six because the intermediates are different views of the same bytes and the
 * ABI has no reinterpreting view: `nh` is [M*hc, n] to the GEMM and [M, hc*n] to the norm, while
 * core/runtime/issue.cpp only narrows dim 0 or the last dimension with strides unchanged, so a
 * row-pitch change is inexpressible. It also saves launches in the latency-critical draft round.
 *
 * `ngroup` is the one thing the checkpoint does not say: a [hc * n] gain fits both a grouped norm
 * (hc rsqrts, one per sub-stream, as Qwen4ExpTextGatedResidual does) and a flat one (one rsqrt over
 * the wide row). No per-op oracle can tell them apart; the draft acceptance rate can. `ngroup`
 * makes it a declare-time choice.
 */
int ref_mtp_enter(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const RadTensor* h    = &a->t[0];
    const RadTensor* e    = &a->t[1];
    const RadTensor* w_h  = &a->t[2];
    const RadTensor* w_e  = &a->t[3];
    const RadTensor* fc_h = &a->t[4];
    const RadTensor* fc_e = &a->t[5];
    const RadTensor* x    = &a->t[6];

    const int64_t n   = p_int(a, "n", 0);
    const int64_t hc  = p_int(a, "hc", 0);
    const float  eps  = p_f32(a, "eps", 1e-6f);
    const float  wadd = p_f32(a, "wadd", 0.0f);
    int64_t ngroup    = p_int(a, "ngroup", hc);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    if (ngroup != 1 && ngroup != hc) return RAD_E_SHAPE;
    const int64_t hn = hc * n;

    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(e) < rows * n || numel(x) < rows * hn) return RAD_E_SHAPE;
    if (numel(w_h) < hn || numel(w_e) < n) return RAD_E_SHAPE;
    /* The fc matrices are plain, or codes and a scale plane joined (`fc` e4m3), as hc_read's. */
    ScaledRows jh, je;
    const bool jfh = is_joined(fc_h), jfe = is_joined(fc_e);
    if (jfh) RAD_REF_TRY(scaled_rows(fc_h, n, n, &jh));
    else if (numel(fc_h) < n * n) return RAD_E_SHAPE;
    if (jfe) RAD_REF_TRY(scaled_rows(fc_e, n, n, &je));
    else if (numel(fc_e) < n * n) return RAD_E_SHAPE;

    REF_PAR_FOR(rows * hn * n)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t hb = rowoff(h, r, hn), eb = rowoff(e, r, n), xb = rowoff(x, r, hn);
        const int64_t hs = laststride(h), es = laststride(e), xs = laststride(x);
        const int64_t whs = laststride(w_h), wes = laststride(w_e);

        /* ---- embedding half: one norm and one n-wide product, shared by every stream. */
        double ss = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const float v = ldt(e, eb + i * es);
            ss += (double)v * (double)v;
        }
        const float rse = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        std::vector<float> ne((size_t)n);
        for (int64_t i = 0; i < n; ++i)
            ne[(size_t)i] = round_dt(e->dtype,
                                     ldt(e, eb + i * es) * rse * (ldt(w_e, i * wes) + wadd));

        std::vector<float> fe((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            const int64_t fb = jfe ? 0 : rowoff(fc_e, i, n);
            const int64_t fs = laststride(fc_e);
            for (int64_t j = 0; j < n; ++j)
                acc += ne[(size_t)j] * (jfe ? je.at(i, j) : ldt(fc_e, fb + j * fs));
            fe[(size_t)i] = acc;
        }

        /* ---- hidden half: the norm (grouped, or flat per `ngroup`), then the same square matrix
         * over each stream. */
        float flat = 0.0f;
        if (ngroup == 1) {
            double sw = 0.0;
            for (int64_t j = 0; j < hn; ++j) {
                const float v = ldt(h, hb + j * hs);
                sw += (double)v * (double)v;
            }
            flat = 1.0f / std::sqrt((float)(sw / (double)hn) + eps);
        }

        std::vector<float> nh((size_t)n);
        for (int64_t c = 0; c < hc; ++c) {
            float sc = flat;
            if (ngroup != 1) {
                double sk = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    const float v = ldt(h, hb + (c * n + i) * hs);
                    sk += (double)v * (double)v;
                }
                sc = 1.0f / std::sqrt((float)(sk / (double)n) + eps);
            }
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = c * n + i;
                nh[(size_t)i] = round_dt(h->dtype,
                                         ldt(h, hb + j * hs) * sc * (ldt(w_h, j * whs) + wadd));
            }
            for (int64_t i = 0; i < n; ++i) {
                float acc = 0.0f;
                const int64_t fb = jfh ? 0 : rowoff(fc_h, i, n);
                const int64_t fs = laststride(fc_h);
                for (int64_t j = 0; j < n; ++j)
                    acc += nh[(size_t)j] * (jfh ? jh.at(i, j) : ldt(fc_h, fb + j * fs));
                stt(x, xb + (c * n + i) * xs, acc + fe[(size_t)i]);
            }
        }
    }
    return RAD_OK;
}
