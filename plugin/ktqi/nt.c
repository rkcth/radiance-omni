/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* nt.c -- ktqi_dense's host side: the operand checks, the argument block (the GEMM kernels'
 * layout, plus the rate), the GSCR region's scratch, the A8 path's dispatch and arena (ktqi_a8.h), and the weight's layout
 * hooks.
 *
 * THE PATHS. act f16 (row ktqi_gemm_nt): nt_pass, T2 from KTQR4D_T2_MIN rows. act a8t / a8g<G> (row
 * ktqi_gemm_nt_a8, codebook mad): at a launch of KTQI_A8_MIN_ROWS real rows or more the A8 path (actq,
 * then per column chunk wdec8 and the i8a8 GEMM); below, the f16 path's nt_pass (never T2: the A8 arena is sized
 * for the A8 path), the same stored weight.
 *
 * R16 (the encoding's /r16 row order): a weight whose rows are stored in R16 order (the head) gets the record dtype
 * KTQI_DT_TILES_R16 from the layout hook; the f16 row's launch then writes output s at row ktqi_r16_row(s, N)
 * (KtqiGemm.r16, the epilogue's store). The A8 row refuses it, but for a mad weight at a8g128: the
 * byte-sum GEMV at 1 .. 8 rows (its epilogue is nt_pass's), the f16 path above (the A8 tile has no R16 store).
 *
 * THE STORED RECORD. The container's record plane (include/ktqi_encoding.h) is a table of 16-row groups, each its
 * cols/16 tiles in k order: tile (tk, tn) at word (tn kt + tk) W, W = m / 2 (row-sliceable). The kernel reads
 * the kernels' k-major order: tile (tk, tn) at (tk nt + tn) W. The relayout moves whole tiles (W words each), nothing
 * inside a tile changes; unrelayout moves them back. */
#include "ktqi.h"
#include "ktqi_dev.h"
#include "ktqi_a8.h"
#include "ktqi_a8_dev.h"
#include "ktqi_pin.h"
#include "rad_types.h"
#include <stdlib.h>
#include <string.h>

#ifndef KTQI_NPW
#define KTQI_NPW 2   /* column tiles a wave (the shipped arm) */
#endif
#ifndef KTQI_MAD_NPW
#define KTQI_MAD_NPW 2   /* the byte-sum GEMV's (ktqi_mad.hip.h; the same macro there) */
#endif

static int64_t flat_width(const RadTensor* t) {
    if (t->rank < 2 || t->rank > 3) return -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 3 && t->stride[1] != t->shape[2]) return -1;
    const int64_t w = t->rank == 3 ? t->shape[1] * t->shape[2] : t->shape[1];
    return t->stride[0] >= w ? w : -1;
}

/* The geometry and the operands: the checks (K, N in 128s, N in 256s with suh.1, f16 / bf16 a, bf16 / f16 / f32
 * y, the alignments) plus the rate, the codebook and the act mode: f16; an A8 mode on mad (the int8 plane is
 * their grid) whose group divides K. */
static int geom(const RadArgs* a, KtqiGeom* g, const RadTensor** x, const RadTensor** y, const RadTensor** tr,
                const RadTensor** ts, const RadTensor** ts1, const RadTensor** tv) {
    if (a->n_t < KTQI_N_OPD_MIN) return RAD_E_INVAL;   /* aq (version 3) may be absent from an older launch */
    *x = rad_arg_in(a, KTQI_OPD_A);
    *y = rad_arg_in(a, KTQI_OPD_Y);
    *tr = rad_arg_in(a, KTQI_OPD_RECORD);
    *ts = rad_arg_in(a, KTQI_OPD_SUH);
    *ts1 = rad_arg_in(a, KTQI_OPD_SUH1);
    *tv = rad_arg_in(a, KTQI_OPD_SVH);
    if (!*x || !*y || !*tr || !*ts || !*tv) return RAD_E_INVAL;
    const int rc = ktqi_geom_parse(a->p, a->n_p, g);
    if (rc != RAD_OK) return rc;
    int64_t row0, rec;
    if (ktqi_span_parse(a->p, a->n_p, g->N, &row0, &rec) != RAD_OK) return RAD_E_SHAPE;
    if (g->act.kind != KTQ_ACT_F16) {
        if (g->cb != KTQI_CB_MAD) return RAD_E_UNSUPPORTED;
        if (!ktqi_a8_group(g->act.kind, g->act.group, g->K)) return RAD_E_SHAPE;
    }
    if (*ts1 && g->N % 256) return RAD_E_SHAPE;
    if ((*x)->dtype != RAD_BF16 && (*x)->dtype != RAD_F16) return RAD_E_DTYPE;
    if ((*y)->dtype != RAD_BF16 && (*y)->dtype != RAD_F32 && (*y)->dtype != RAD_F16) return RAD_E_DTYPE;
    const int64_t xw = flat_width(*x), yw = flat_width(*y);
    if (xw < 0 || yw < 0) return RAD_E_STRIDE;
    const int64_t M = (*x)->shape[0];
    if (M < 1 || (*y)->shape[0] < M) return RAD_E_SHAPE;
    if (yw != g->N || xw < g->K) return RAD_E_SHAPE;
    if (!rad_ptr_aligned((*x)->data, 8) || ((*x)->stride[0] * 2) % 8) return RAD_E_ALIGN;
    if (!rad_ptr_aligned((*y)->data, 16) || rad_dtype_bytes((*y)->dtype, (*y)->stride[0]) % 16) return RAD_E_ALIGN;
    /* The record, as the layout hook stored it. KTQI_DT_TILES_R16 (rows in R16 order) is the f16
     * row's; a mad R16 weight also takes a8g128 (the byte-sum GEMV's epilogue stores R16 rows; the
     * A8 tile does not, so its launches past 8 rows take the f16 path). */
    const int mad_a8g128 = g->cb == KTQI_CB_MAD && g->act.kind == KTQ_ACT_A8G &&
                           g->act.group == 128;
    if ((*tr)->dtype == KTQI_DT_TILES_R16 &&
        ((g->act.kind != KTQ_ACT_F16 && !mad_a8g128) || *ts1 || g->N % 128))
        return RAD_E_UNSUPPORTED;
    if (((*tr)->dtype != KTQI_DT_TILES && (*tr)->dtype != KTQI_DT_TILES_R16) ||
        (*tr)->rank != 2 || (*tr)->shape[0] != rec / 16 ||
        (*tr)->shape[1] != ktqi_row_words(g->K, g->m))
        return RAD_E_SHAPE;
    if ((rec / 16) * ktqi_row_words(g->K, g->m) * 4 >= ((int64_t)1 << 31))
        return RAD_E_UNSUPPORTED;   /* raw_buffer_rsrc num_records is 0x7fffffff */
    if (!rad_ptr_aligned((*tr)->data, 256)) return RAD_E_ALIGN;
    const RadTensor* v[3] = { *ts, *ts1, *tv };
    for (int i = 0; i < 3; ++i) {
        if (!v[i]) continue;
        const int64_t want = i == 2 ? rec : g->K;
        if (v[i]->dtype != RAD_F16) return RAD_E_DTYPE;
        if (rad_tensor_numel(v[i]) != want) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(v[i]->data, i == 2 ? 16 : 8)) return RAD_E_ALIGN;
    }
    return RAD_OK;
}

/* KS (ktqi_dev.h): K slices across workgroups for a launch of T <= KTQI_KS_MAX_ROWS rows, from the weight's shape and
 * T's band alone (so the scratch hook and the launch agree): enough slices that the grid has about KTQI_KS_WG
 * workgroups (N / 128 a slice; 0 = off), each slice at least KTQI_KS_DEC_BLOCKS 128-feature blocks at wide decode
 * shapes (KTQI_KS_NARROW_BLOCKS when a slice has at most KTQI_KS_NARROW_MAX_CBS workgroups, such as N = 128/256
 * attn_k / attn_v where the grid needs extra K slices to fill 64 CUs on gfx1201; 4 for medium decode shapes), at most
 * 32 slices (gfx1201, 1 / 8 rows, K2 / K4, Qwen3.8-27B's trunk shapes at TP1 and at TP2's rank extents: two blocks a
 * slice over-split out / o / z / qkv, x0.93-0.96 at TP2 with six, TP1's out / o x0.95-0.97; w293). Past 16 rows (the
 * staged-slab form, the speculative verify's rows) about KTQI_KS_WG_MT workgroups of at least KTQI_KS_MT_BLOCKS blocks
 * (gfx1201, T 24..64, K2, slices swept per shape: within 5 % of each shape's best; down 290 -> 164 us, attn_k / v
 * 75 -> 31, gate_up's two slices 302 -> 272). Cached env overrides (parsed once in rad_plugin_open):
 *   KTQI_NARROW_MIN_BLOCKS (1..16, default 2): min K blocks/slice when cbs <= 2 (4 restores legacy)
 *   KTQI_DEC_MIN_BLOCKS    (1..16, default 6): min K blocks/slice for wide decode N/128 >= 16 (4 lifts K=2048 o_proj 2 -> 4)
 *   KTQI_KS_OVERRIDE       (1..32, default 0): force global K-split slices (1 disables K-split)
 * The test pin KTQI_PIN_KSPLIT takes precedence over env overrides and forces n slices (1: off). The partial sums take
 * ksn T N f32 past the GSCR region. */
#define KTQI_KS_WG 512
#define KTQI_KS_WG_MT 320
#define KTQI_KS_MT_BLOCKS 5
#define KTQI_KS_DEC_BLOCKS 6
#define KTQI_KS_DEC_WIDE 16
#define KTQI_KS_NARROW_BLOCKS 2
#define KTQI_KS_NARROW_MAX_CBS 2

static int g_ks_env_ready = 0;
static int g_ks_narrow_min_blocks = KTQI_KS_NARROW_BLOCKS;
static int g_ks_dec_min_blocks = KTQI_KS_DEC_BLOCKS;
static int g_ks_override = 0;

static int ks_parse_env_int(const char* name, int lo, int hi, int def) {
    const char* s = getenv(name);
    if (!s || !*s) return def;
    char* end = NULL;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < lo || v > hi) return def;
    return (int)v;
}

static void ks_env_load(void) {
    __atomic_store_n(&g_ks_narrow_min_blocks,
                     ks_parse_env_int("KTQI_NARROW_MIN_BLOCKS", 1, 16, KTQI_KS_NARROW_BLOCKS),
                     __ATOMIC_RELAXED);
    __atomic_store_n(&g_ks_dec_min_blocks,
                     ks_parse_env_int("KTQI_DEC_MIN_BLOCKS", 1, 16, KTQI_KS_DEC_BLOCKS),
                     __ATOMIC_RELAXED);
    __atomic_store_n(&g_ks_override,
                     ks_parse_env_int("KTQI_KS_OVERRIDE", 1, 32, 0),
                     __ATOMIC_RELAXED);
    __atomic_store_n(&g_ks_env_ready, 1, __ATOMIC_RELEASE);
}

void ktqi_ks_env_init(void) {
    if (!__atomic_load_n(&g_ks_env_ready, __ATOMIC_ACQUIRE)) ks_env_load();
}

void ktqi_ks_env_reload_for_test(void) {
    ks_env_load();
}

static int ks_slices(int64_t T, int64_t N, int64_t K) {
    if (!__atomic_load_n(&g_ks_env_ready, __ATOMIC_ACQUIRE)) ks_env_load();
    if (T > KTQI_KS_MAX_ROWS || T < 1) return 1;
    const int64_t nkb = K / 128, cb = N / 128;
    const int64_t pin = ktqi_pins[KTQI_PIN_KSPLIT];
    const int64_t ov = pin > 0 ? pin : (int64_t)__atomic_load_n(&g_ks_override, __ATOMIC_RELAXED);
    if (ov > 0) {
        int64_t s = ov;
        if (s > nkb) s = nkb;
        if (s > 32) s = 32;
        return s < 2 ? 1 : (int)s;
    }
    const int64_t wg = T > 16 ? KTQI_KS_WG_MT : KTQI_KS_WG;
    /* the workgroups of one slice: the column blocks, x the slab form's workgroup rows */
    const int64_t cbs = cb * (T > 16 ? (T + KTQI_KS_SLAB_ROWS - 1) / KTQI_KS_SLAB_ROWS : 1);
    int64_t s = cbs > 0 ? (wg + cbs - 1) / cbs : 1;
    /* Avoid the RDNA 4 2048-wave scheduling cliff (505..512 WGs * 4 waves = 2020..2048 waves):
     * if ceil lands in the cliff window or slightly over 512 (e.g. 32 * 16 = 512 or 40 * 13 = 520),
     * step down to floor. */
    if (T <= 16 && s > 1 && cbs * s >= 505 && cbs * (s - 1) >= 384) --s;
    int64_t min_blocks;
    if (cbs <= KTQI_KS_NARROW_MAX_CBS) {
        min_blocks = __atomic_load_n(&g_ks_narrow_min_blocks, __ATOMIC_RELAXED);
    } else if (T > 16) {
        min_blocks = KTQI_KS_MT_BLOCKS;
    } else if (cb >= KTQI_KS_DEC_WIDE) {
        min_blocks = __atomic_load_n(&g_ks_dec_min_blocks, __ATOMIC_RELAXED);
    } else {
        min_blocks = 4;
    }
    if (s > nkb / min_blocks) s = nkb / min_blocks;
    if (s > 32) s = 32;
    return s < 2 ? 1 : (int)s;
}

int ktqi_ks_slices_for_test(int64_t T, int64_t N, int64_t K) {
    return ks_slices(T, N, K);
}
static int64_t region_bytes(int64_t T, int64_t K) { return (T * 2 * K * 2 + 255) / 256 * 256; }
/* The byte-sum GEMV (mad, a8g128, T <= KTQI_MAD_MAX_ROWS): its rows for both matrices of a stacked weight. It does a
 * sudot4 a weight a row, so past a row or two nt_pass's WMMA (DQ, f16 rows) is faster: with the producer's rows
 * (aq, form xb) it takes any T up to 8 (their bf16 rows are stale); by itself T 1, and T 2 below K4 (measured on gfx1201, gate_up T 2:
 * K2.5 126 vs 144 us, K4.125 164 vs 159; T 3: K2.5 232 vs 150), where the pre-pass pays (mad_gemv_rows). */
#define KTQI_MAD_MAX_ROWS 8
static int64_t mad_region_bytes(int64_t T, int64_t K) { return 2 * T * ktqi_mad_row_bytes(K); }
static int64_t ks_bytes(int64_t T, int64_t N, int64_t K) {
    const int s = ks_slices(T, N, K);
    return s > 1 ? (int64_t)s * T * N * 4 : 0;
}

/* Attach the K-split partial sums past the first `at` bytes of the arena when it holds them; else
 * leave the launch unsplit. */
static void ks_attach(KtqiGemm* q, const RadArgs* a, int64_t T, int64_t N, int64_t K, int64_t at) {
    const int64_t kb = ks_bytes(T, N, K);
    q->ksn = 1;
    q->part = 0;
    if (kb > 0 && a->scratch && a->scratch_bytes >= at + kb) {
        q->ksn = ks_slices(T, N, K);
        q->part = (float*)((char*)a->scratch + at);
    }
}

static int fill(const RadArgs* a, KtqiGemm* q, int* cb) {
    const RadTensor *x, *y, *tr, *ts, *ts1, *tv;
    KtqiGeom g;
    const int rc = geom(a, &g, &x, &y, &tr, &ts, &ts1, &tv);
    if (rc != RAD_OK) return rc;
    memset(q, 0, sizeof *q);
    int64_t row0, rec;
    ktqi_span_parse(a->p, a->n_p, g.N, &row0, &rec);   /* checked by geom */
    Ktqr4dDenseGemm* d = &q->g;
    /* a row span (version 9): tile (0, row0 / 16) of the k-major record (W = m / 2 words a tile), svh from row0 */
    d->cls[0].codes = (const char*)tr->data + row0 / 16 * (g.m / 2) * 4;
    d->cls[0].suh = ts->data;
    d->cls[0].suh1 = ts1 ? ts1->data : 0;
    d->cls[0].svh = (const char*)tv->data + row0 * 2;
    q->cnt = rec != g.N ? (int32_t)(rec / 16) : 0;
    d->cls[0].codes_s0 = 1;
    d->cls[0].suh_s0 = 1;
    d->cls[0].suh1_s0 = ts1 ? 1 : 0;
    d->cls[0].svh_s0 = 1;
    d->cls[0].rows = (int32_t)g.N;
    d->cls[0].cols = (int32_t)g.K;
    d->x = x->data;
    d->y = y->data;
    d->xr = a->scratch;
    {
        const int64_t xr_bytes = ((int64_t)x->shape[0] * 2 * g.K * 2 + 255) / 256 * 256;
        d->raw = x->shape[0] >= KTQR4D_T2_MIN && a->scratch_bytes >= xr_bytes + KTQR4D_T2_CHUNK_BYTES
                     ? (float*)((char*)a->scratch + xr_bytes) : 0;
    }
    ks_attach(q, a, x->shape[0], g.N, g.K, region_bytes(x->shape[0], g.K));
    d->xr_pitch = 2 * g.K;
    d->x_pitch = x->stride[0];
    d->y_pitch = y->stride[0];
    d->T = (int32_t)x->shape[0];
    d->n_tok = d->T;
    d->n_expert = 1;
    d->top_k = 1;
    d->n_class = 1;
    d->y_cols = (int32_t)g.N;
    d->x_bf16 = x->dtype == RAD_BF16;
    d->y_dt = y->dtype == RAD_F32 ? 1 : y->dtype == RAD_F16 ? 2 : 0;
    d->sk = 1;
    d->chunk = 16;
    d->nslot = 1;
    q->m = g.m;
    q->cb = g.cb;
    q->r16 = tr->dtype == KTQI_DT_TILES_R16;
    q->chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    *cb = g.cb;
    return RAD_OK;
}

/* The A8 threshold and chunk: KTQI_A8_MIN_ROWS and KTQI_A8_CHUNK_BYTES, or a test's pins (ktqi_pin.h). */
static int64_t a8_min_rows(void) {
    const int64_t p = ktqi_pins[KTQI_PIN_A8_MIN_ROWS];
    return p > 0 ? p : KTQI_A8_MIN_ROWS;
}
static int64_t a8_chunk_bytes(void) {
    const int64_t p = ktqi_pins[KTQI_PIN_A8_CHUNK_MB];
    return p > 0 ? p << 20 : KTQI_A8_CHUNK_BYTES;
}

/* The A8 path at a launch's real rows T (>= KTQI_A8_MIN_ROWS): the arena laid out at T (no larger than at the
 * declared M, which the scratch hook sized), the rows quantised once, then each column chunk decoded and multiplied. */
static int a8_launch(const RadArgs* a, RadStream s) {
    const RadTensor *x, *y, *tr, *ts, *ts1, *tv;
    KtqiGeom g;
    int rc = geom(a, &g, &x, &y, &tr, &ts, &ts1, &tv);
    if (rc != RAD_OK) return rc;
    int64_t row0, rec;
    ktqi_span_parse(a->p, a->n_p, g.N, &row0, &rec);   /* checked by geom */
    if (rec != g.N || row0 != 0) return RAD_E_SHAPE;
    const int64_t T = x->shape[0], group = ktqi_a8_group(g.act.kind, g.act.group, g.K);
    KtqiA8Plan pl;
    if (ktqi_a8_plan(T, g.N, g.K, ts1 != 0, group, a8_chunk_bytes(), a8_min_rows(), &pl) != 0) return RAD_E_SHAPE;
    if (!a->scratch || a->scratch_bytes < pl.total) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, KTQI_A8_ALIGN)) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(tv->data, 16)) return RAD_E_ALIGN;   /* the store reads svh 8 at a time */
    KtqiA8Args q;
    memset(&q, 0, sizeof q);
    q.x = x->data;
    q.codes = tr->data;
    q.suh = ts->data;
    q.suh1 = ts1 ? ts1->data : 0;
    q.svh = tv->data;
    q.y = y->data;
    q.aq = (int8_t*)((char*)a->scratch + pl.aq_off);
    q.sa = (float*)((char*)a->scratch + pl.sa_off);
    q.wq = (int8_t*)((char*)a->scratch + pl.w_off);
    q.x_pitch = x->stride[0];
    q.y_pitch = y->stride[0];
    q.M = (int32_t)T;
    q.N = (int32_t)g.N;
    q.K = (int32_t)g.K;
    q.m = g.m;
    q.group = (int32_t)group;
    q.mats = pl.mats;
    q.x_bf16 = x->dtype == RAD_BF16;
    q.y_dt = y->dtype == RAD_F32 ? 1 : y->dtype == RAD_F16 ? 2 : 0;
    q.cb = g.cb;
    /* AQ (version 3): the producer quantised the rows (ktqi_actq), this weight's planes at aq_plane of aq_planes */
    const RadTensor* aq = a->n_t > KTQI_OPD_AQ ? rad_arg_in(a, KTQI_OPD_AQ) : 0;
    const int64_t np = rad_param_geti(a->p, a->n_p, "aq_planes", 0), p0 = rad_param_geti(a->p, a->n_p, "aq_plane", -1);
    if (aq && aq->data && np > 0) {   /* without aq_planes (a tool's synthesised operand) aq is not read */
        const int64_t rb = ktqi_aq_row_bytes(g.K, (int)np), nkb = g.K / 128;
        if (T < a8_min_rows()) return RAD_E_SHAPE;   /* not reached: ktqi_nt_launch refuses it first */
        if (group != 128 || np < 1 || np > KTQI_AQ_MAX_PLANES || p0 < 0 || p0 + pl.mats > np) return RAD_E_SHAPE;
        /* aq's rows: the tile reads them 16 bytes at a time (ktqi_8a8.hip.h stage8_load), so the row pitch goes in 16s */
        if (aq->rank != 2 || aq->shape[0] < T || aq->stride[0] < rb || aq->stride[0] % 16 || rad_dtype_bytes(aq->dtype, 1) != 1)
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(aq->data, 16)) return RAD_E_ALIGN;
        q.aq = (int8_t*)aq->data + p0 * g.K;
        q.sa = (float*)((char*)aq->data + np * g.K) + p0 * nkb;
        q.a_ld = aq->stride[0];
        q.a_ms = g.K;
        q.sa_ld = aq->stride[0] / 4;
        q.sa_ms = nkb;
    } else {
        rc = ktqi_a8_actq(&q, s);
    }
    for (int64_t c0 = 0; rc == RAD_OK && c0 < g.N; c0 += pl.chunk) {
        q.c0 = (int32_t)c0;
        q.nc = (int32_t)(g.N - c0 < pl.chunk ? g.N - c0 : pl.chunk);
        rc = ktqi_a8_gemmd(&q, s);   /* FUSE: the GEMM decodes its own weight tiles (mad) */
        if (rc != RAD_E_UNSUPPORTED) continue;
        rc = ktqi_a8_wdec8(&q, s);
        if (rc == RAD_OK) rc = ktqi_a8_gemm(&q, s);
    }
    return rc;
}

/* The launch's act is a8g128. */
static int act_a8g128(const RadArgs* a) {
    const char* ac = rad_param_gets(a->p, a->n_p, "act", 0);
    KtqAct m;
    return ac && ktq_act_parse(ac, &m) == 0 && m.kind == KTQ_ACT_A8G && m.group == 128;
}
/* The byte-sum GEMV applies: a8g128 (its rows are the A8 path's a8g128 bytes). The test pin KTQI_PIN_MAD_GEMV_OFF
 * turns it off (nt_pass with DQ on the same weight). */
static int mad_gemv_on(const RadArgs* a) {
    return act_a8g128(a) && ktqi_pins[KTQI_PIN_MAD_GEMV_OFF] == 0;
}
/* INT8 VERIFY: a declaration with int8_verify = 1 (ktqi_abi.h version 8: the architecture's choice for the model) takes
 * a mad a8g128 launch of KTQI_AQ_I8V_MIN_ROWS .. KTQI_KS_MAX_ROWS rows (the speculative verify past 16 rows: nt_pass's
 * staged-slab form) onto the A8 path's int8 rows (ktqi_nt.hip.h nt_pass_i8) instead of nt_pass's f16 rows: int8
 * activations, so another output than with 0. At 2 .. 16 rows nt_pass's decode form stays (nt_pass_i8 at one tile was
 * no faster there: ktqi_nt.hip.h). The test pin KTQI_PIN_INT8_VERIFY overrides the parameter (1 on, 2 off). */
_Static_assert(KTQI_AQ_I8V_MIN_ROWS > KTQI_AQ_XB_MAX_ROWS, "INT8 VERIFY's rows start past the decode band's (form xb)");
static int int8_verify_on(const RadArgs* a) {
    const int64_t pin = ktqi_pins[KTQI_PIN_INT8_VERIFY];
    return pin == 1 ? 1 : pin == 2 ? 0 : rad_param_geti(a->p, a->n_p, "int8_verify", 0) != 0;
}
/* The most rows the GEMV takes by itself (no producer's rows: it quantises them in a pre-pass, a second launch) at rate
 * m / 16 on N output rows; 0: nt_pass. Past K2 a trunk shape's pre-pass costs more than the GEMV saves over nt_pass's DOT
 * form on mad (measured on gfx1201, T 1, layer: K2 248 vs 269 us, K2.5 298 vs 280, K4.125 397 vs 368); a head-sized N amortises it (the
 * head K2.5 747 vs 847, K4.125 1079 vs 1273). The test pin KTQI_PIN_MAD_GEMV_T: up to n rows at every rate and shape. */
static int mad_gemv_rows(int m, int64_t N) {
    const int64_t t = ktqi_pins[KTQI_PIN_MAD_GEMV_T];
    if (t > 0) return (int)(t < KTQI_MAD_MAX_ROWS ? t : KTQI_MAD_MAX_ROWS);
    if (m > 32 && N < 65536) return 0;
    return m < 64 ? 2 : 1;
}

/* The launch's act kind (KTQ_ACT_*), f16 when absent. */
static int act_kind(const RadArgs* a) {
    const char* ac = rad_param_gets(a->p, a->n_p, "act", 0);
    KtqAct m;
    return ac && ktq_act_parse(ac, &m) == 0 ? m.kind : KTQ_ACT_F16;
}

int ktqi_nt_launch(const RadArgs* a, RadStream s) {
    KtqiGemm q;
    int cb = 0;
    const int rc = fill(a, &q, &cb);
    if (rc != RAD_OK) return rc;
    const int kind = act_kind(a);
    if (q.cnt) {   /* a row span (version 9): the decode band's forms only (nt_pass's decode form, the byte-sum GEMV) */
        if (q.g.T > KTQI_SPAN_MAX_ROWS) return RAD_E_SHAPE;
        q.g.raw = 0;
    }
    /* AQ: a producer that wrote the planes may have left `a` stale (ktqi_abi.h), so aq is never passed over here */
    const RadTensor* aq = a->n_t > KTQI_OPD_AQ ? rad_arg_in(a, KTQI_OPD_AQ) : 0;
    const int aq_on = aq && aq->data && rad_param_geti(a->p, a->n_p, "aq_planes", 0) > 0;
    /* Pre-rotated f16 activation planes from ktqi_nt_prep (aq->dtype == RAD_F16): serves act f16 at any T >= 1
     * (decode, slab, and T2 prefill), and A8 modes in their f16 band below a8_min_rows when not in int8_verify. */
    const int i8v_band = int8_verify_on(a) && act_a8g128(a) && !q.r16 &&
                         q.g.T >= KTQI_AQ_I8V_MIN_ROWS && q.g.T <= KTQI_KS_MAX_ROWS && !q.cnt;
    const int aq_f16 = aq_on && aq->dtype == RAD_F16 && cb == KTQI_CB_MAD &&
                       (kind == KTQ_ACT_F16 || (q.g.T < a8_min_rows() && !i8v_band));
    /* version 4: a mad a8g128 launch of 1 .. KTQI_AQ_XB_MAX_ROWS rows reads aq in form xb (the GEMV's rows) */
    const int aq_xb = aq_on && !aq_f16 && cb == KTQI_CB_MAD && kind == KTQ_ACT_A8G && q.g.T <= KTQI_AQ_XB_MAX_ROWS;
    /* INT8 VERIFY: from KTQI_AQ_I8V_MIN_ROWS rows below the A8 threshold aq is the int8 form, read by nt_pass_i8 */
    const int aq_i8 = aq_on && !aq_f16 && !aq_xb && i8v_band && cb == KTQI_CB_MAD && q.g.T < a8_min_rows();
    if (aq_on && !aq_f16 && !aq_xb && !aq_i8 && (kind != KTQ_ACT_A8G || q.g.T < a8_min_rows() || q.r16))   /* R16: no A8 path to read it */
        return RAD_E_SHAPE;
    if (aq_f16) {
        const int64_t np = rad_param_geti(a->p, a->n_p, "aq_planes", 0), p0 = rad_param_geti(a->p, a->n_p, "aq_plane", -1);
        const int mats = q.g.cls[0].suh1 ? 2 : 1;
        const int64_t T = q.g.T, K = q.g.cls[0].cols;
        if (np < 1 || np > KTQI_PREP_MAX_PLANES || p0 < 0 || p0 + mats > np) return RAD_E_SHAPE;
        if (aq->rank != 2 || aq->shape[0] < T || aq->stride[0] < ktqi_prep_row_elems(K, (int)np) || aq->stride[0] % 8)
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(aq->data, 16)) return RAD_E_ALIGN;
        if (kind != KTQ_ACT_F16) q.g.raw = 0;   /* A8 arena does not hold T2's decoded weight chunk */
        q.g.xr = (char*)aq->data + p0 * K * 2;
        q.g.xr_pitch = aq->stride[0];
        q.xr_ext = 1;
        return ktqi_launch_nt_mad(&q, KTQI_NPW, s);
    }
    if (aq_i8) {   /* aq's planes as the A8 path reads them (a8_launch), into nt_pass_i8's row fields (ktqi_dev.h) */
        const int64_t np = rad_param_geti(a->p, a->n_p, "aq_planes", 0), p0 = rad_param_geti(a->p, a->n_p, "aq_plane", -1);
        const int mats = q.g.cls[0].suh1 ? 2 : 1;
        const int64_t T = q.g.T, K = q.g.cls[0].cols, nkb = K / 128;
        if (np < 1 || np > KTQI_AQ_MAX_PLANES || p0 < 0 || p0 + mats > np) return RAD_E_SHAPE;
        if (aq->rank != 2 || aq->shape[0] < T || aq->stride[0] < ktqi_aq_row_bytes(K, (int)np) || aq->stride[0] % 16 ||
            rad_dtype_bytes(aq->dtype, 1) != 1)
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(aq->data, 16) || !q.g.xr) return !q.g.xr ? RAD_E_INVAL : RAD_E_ALIGN;
        q.g.raw = 0;
        q.i8 = 1;
        q.i8x = (const unsigned char*)aq->data + p0 * K;
        q.i8_ld = aq->stride[0];
        q.i8_mx = K;
        q.i8_so = np * K - p0 * K + p0 * nkb * 4;
        q.i8_ms = nkb * 4;
        return ktqi_launch_nt_mad(&q, KTQI_NPW, s);
    }
    if (aq_xb) {
        const int64_t np = rad_param_geti(a->p, a->n_p, "aq_planes", 0), p0 = rad_param_geti(a->p, a->n_p, "aq_plane", -1);
        const int mats = q.g.cls[0].suh1 ? 2 : 1;
        const int64_t T = q.g.T, N = q.g.y_cols, K = q.g.cls[0].cols;
        KtqAct am;
        const char* ac = rad_param_gets(a->p, a->n_p, "act", 0);
        if (!ac || ktq_act_parse(ac, &am) != 0 || am.group != 128) return RAD_E_SHAPE;
        if (np < 1 || np > KTQI_AQ_MAX_PLANES || p0 < 0 || p0 + mats > np) return RAD_E_SHAPE;
        if (aq->rank != 2 || aq->shape[0] < T || rad_dtype_bytes(aq->dtype, 1) != 1 ||
            aq->stride[0] < ktqi_aq_xb_row_bytes(K, (int)np) || aq->stride[0] % 256)
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(aq->data, 256)) return RAD_E_ALIGN;
        q.xq = (const unsigned char*)aq->data;
        q.xq_ld = aq->stride[0];
        q.xq_plane = (int32_t)p0;
        ks_attach(&q, a, T, N, K, mad_region_bytes(T, K));
        return ktqi_launch_mad_gemv(&q, KTQI_MAD_NPW, s);
    }
    if (kind != KTQ_ACT_F16) {
        if (q.g.T >= a8_min_rows() && !q.r16 && !q.cnt) return a8_launch(a, s);
        if (q.r16 && a->scratch_bytes < region_bytes(q.g.T, q.g.cls[0].cols)) {
            /* R16 weights have no A8 tile store, so launches at or above a8_min_rows() take nt_pass.
             * Slice the rows to fit the scratch arena without inflating trunk scratch budgets. */
            const RadTensor* x = rad_arg_in(a, KTQI_OPD_A);
            const RadTensor* y = rad_arg_in(a, KTQI_OPD_Y);
            const int64_t K = q.g.cls[0].cols, N = q.g.y_cols, total_T = q.g.T;
            const int64_t x_row_bytes = x->stride[0] * 2;
            const int64_t y_row_bytes = rad_dtype_bytes(y->dtype, y->stride[0]);
            int64_t step = a8_min_rows() > 1 ? a8_min_rows() - 1 : 1;
            while (step > 1 && a->scratch_bytes < region_bytes(step, K)) step /= 2;
            if (!q.g.xr || a->scratch_bytes < region_bytes(step, K)) return RAD_E_SCRATCH;
            for (int64_t r0 = 0; r0 < total_T; r0 += step) {
                const int64_t tc = total_T - r0 < step ? total_T - r0 : step;
                KtqiGemm sq = q;
                sq.g.x = (const char*)q.g.x + r0 * x_row_bytes;
                sq.g.y = (char*)q.g.y + r0 * y_row_bytes;
                sq.g.T = (int32_t)tc;
                sq.g.n_tok = (int32_t)tc;
                sq.g.raw = 0;
                sq.i8 = 0;
                sq.chain = 0;
                sq.kctr_key = q.g.y;
                ks_attach(&sq, a, tc, N, K, region_bytes(tc, K));
                const int src = ktqi_launch_nt_mad(&sq, KTQI_NPW, s);
                if (src != RAD_OK) return src;
            }
            return RAD_OK;
        }
        q.g.raw = 0;   /* below the threshold: nt_pass (the arena holds the region, not T2's chunk) */
        if (cb == KTQI_CB_MAD && q.g.T <= mad_gemv_rows(q.m, q.g.y_cols) && mad_gemv_on(a)) {   /* the byte-sum GEMV */
            const int64_t T = q.g.T, N = q.g.y_cols, K = q.g.cls[0].cols;
            const int64_t at = mad_region_bytes(T, K);
            if (q.g.xr && a->scratch_bytes >= at) {
                ks_attach(&q, a, T, N, K, at);
                return ktqi_launch_mad_gemv(&q, KTQI_MAD_NPW, s);
            }
        }
    }
    if (!q.g.xr) return RAD_E_INVAL;
    q.i8 = kind == KTQ_ACT_A8G && act_a8g128(a) && int8_verify_on(a) && !q.r16 && q.g.T >= KTQI_AQ_I8V_MIN_ROWS &&
           q.g.T <= KTQI_KS_MAX_ROWS && !q.cnt;
    if (cb == KTQI_CB_MAD) return ktqi_launch_nt_mad(&q, KTQI_NPW, s);
    return RAD_E_UNSUPPORTED;   /* mad is the one codebook (rows.c's constraint refuses the rest at selection) */
}

/* Room for KS's partial sums past the region across every splittable band up to min(M, KTQI_KS_MAX_ROWS).
 * Taking the max over {16, 64, KTQI_KS_MAX_ROWS} keeps scratch monotonic when ks_slices drops at 16->17 and 64->65. */
static int64_t ks_scratch(const KtqiGeom* g, int64_t total) {
    const int64_t caps[3] = { 16, 64, KTQI_KS_MAX_ROWS };
    for (int i = 0; i < 3; ++i) {
        const int64_t T = g->M < caps[i] ? g->M : caps[i];
        const int64_t kb = ks_bytes(T, g->N, g->K), need = region_bytes(T, g->K) + kb;
        if (kb > 0 && need > total) total = need;
    }
    return total;
}

/* act f16: the region [T][2K] f16, 256-B aligned, and T2's decoded chunk from KTQR4D_T2_MIN rows.
 * An A8 mode: the A8 arena at M (ktqi_a8.h; the region alone below KTQI_A8_MIN_ROWS). -1: a geometry no path serves. */
int64_t ktqi_nt_scratch(const RadArgs* a) {
    KtqiGeom g;
    if (ktqi_geom_parse(a->p, a->n_p, &g) != RAD_OK) return -1;
    if (g.act.kind != KTQ_ACT_F16) {
        KtqiA8Plan pl;
        /* the hook sees no operands (rad_builder.cpp: a scratch hook depends only on geometry), so whether suh.1 is
         * there is unknown: a shape that could be stacked (N % 256) is sized for both halves' activation planes */
        const int stacked = g.N % 256 == 0;
        if (g.cb != KTQI_CB_MAD) return -1;
        if (ktqi_a8_plan(g.M, g.N, g.K, stacked, ktqi_a8_group(g.act.kind, g.act.group, g.K), a8_chunk_bytes(),
                          a8_min_rows(), &pl) != 0)
            return -1;
        if (g.cb == KTQI_CB_MAD && g.act.kind == KTQ_ACT_A8G && g.act.group == 128) {   /* the GEMV's rows + KS */
            const int64_t T = g.M < KTQI_MAD_MAX_ROWS ? g.M : KTQI_MAD_MAX_ROWS;
            const int64_t need = mad_region_bytes(T, g.K) + ks_bytes(T, g.N, g.K);
            if (need > pl.total) pl.total = need;
        }
        return ks_scratch(&g, pl.total);
    }
    return ks_scratch(&g, region_bytes(g.M, g.K) + (g.M >= KTQR4D_T2_MIN ? KTQR4D_T2_CHUNK_BYTES : 0));
}

/* ------------------------------------------------------------------ the layout hooks */

void ktqi_rows_to_tiles(const uint32_t* rec, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16, kt = cols / 16, W = m / 2;
    for (int64_t tn = 0; tn < nt; ++tn)
        for (int64_t tk = 0; tk < kt; ++tk)
            memcpy(out + (tk * nt + tn) * W, rec + (tn * kt + tk) * W, (size_t)W * 4);
}

void ktqi_tiles_to_rows(const uint32_t* tiles, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16, kt = cols / 16, W = m / 2;
    for (int64_t tn = 0; tn < nt; ++tn)
        for (int64_t tk = 0; tk < kt; ++tk)
            memcpy(out + (tn * kt + tk) * W, tiles + (tk * nt + tn) * W, (size_t)W * 4);
}

/* Operand -> its plane, checked against the encoding and the geometry: *q the operand, rows / cols / m the
 * weight's, in the op's (per rank) geometry. Under tensor parallelism the planes are this rank's slice of the
 * container's (the loader cuts a single-plane declaration in the plane's own elements, core/format/share.cpp):
 * a row shard's record is [N / 16, words(K)] of N the rank's rows, a column shard's words(K) of the rank's K, the
 * suh / suh.1 numel the rank's K, the svh numel the rank's N; the whole weight (world 1, a replicated R16 head)
 * has the container's extents. The op geometry is the slice, so the checks run against it. */
static int check(int operand, const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                 const RadTensor* planes, int n_planes, int64_t* rows, int64_t* cols, int* m, int* r16) {
    static const char* const role[KTQI_N_OPD] = { 0, "record", "suh", "svh", "suh.1", 0, 0 };
    if (operand < 0 || operand >= KTQI_N_OPD || !role[operand]) return RAD_E_UNSUPPORTED;
    int em, ecb, stacked, o16;
    int64_t er, ec;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    if (r16) *r16 = o16;
    KtqiGeom g;
    int64_t row0, rec;
    if (ktqi_geom_parse(p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_span_parse(p, n_p, g.N, &row0, &rec) != RAD_OK) return RAD_E_SHAPE;
    g.N = rec;   /* a row span's planes are the whole weight's (version 9) */
    if (g.m != em || g.cb != ecb) return RAD_E_DTYPE;
    if (g.N > er || g.K > ec || er % 128 || ec % 128) return RAD_E_SHAPE;
    if (operand == KTQI_OPD_SUH1 && !stacked) return RAD_E_SHAPE;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes) return RAD_E_SHAPE;
    if (strcmp(enc->plane[sel[0]].role, role[operand]) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2) return RAD_E_SHAPE;
    if (operand == KTQI_OPD_RECORD) {
        if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
        if (planes[0].shape[0] != g.N / 16 || planes[0].shape[1] != ktqi_row_words(g.K, em)) return RAD_E_SHAPE;
    } else {
        if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
        if (planes[0].shape[0] * planes[0].shape[1] != (operand == KTQI_OPD_SVH ? g.N : g.K)) return RAD_E_SHAPE;
    }
    *rows = g.N;
    *cols = g.K;
    *m = em;
    return RAD_OK;
}

static int64_t record_bytes(int64_t rows, int64_t cols, int m) { return rows / 16 * ktqi_row_words(cols, m) * 4; }

int ktqi_nt_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                    const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t rows, cols;
    int m, r16;
    const int rc = check(operand, p, n_p, enc, sel, planes, n_planes, &rows, &cols, &m, &r16);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    out->rank = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align = 256;
    if (operand != KTQI_OPD_RECORD) {
        out->tag = "ktqi.f16.vec";
        out->dtype = RAD_F16;
        out->bytes = planes[0].shape[0] * planes[0].shape[1] * 2;
        return RAD_OK;
    }
    out->tag = r16 ? "ktqi.tiles.kmajor.r16" : "ktqi.tiles.kmajor";
    out->dtype = r16 ? KTQI_DT_TILES_R16 : KTQI_DT_TILES;
    out->bytes = record_bytes(rows, cols, m);
    return RAD_OK;
}

int ktqi_nt_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                      const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {
    int64_t rows, cols;
    int m;
    const int rc = check(operand, p, n_p, enc, sel, planes, n_planes, &rows, &cols, &m, 0);
    if (rc != RAD_OK) return rc;
    if (operand != KTQI_OPD_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
        memcpy(dst, planes[0].data, (size_t)b);
        return RAD_OK;
    }
    if (!dst || !planes[0].data || dst_bytes < record_bytes(rows, cols, m)) return RAD_E_INVAL;
    ktqi_rows_to_tiles((const uint32_t*)planes[0].data, rows, cols, m, (uint32_t*)dst);
    return RAD_OK;
}

int ktqi_nt_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {
    int64_t rows, cols;
    int m;
    const int rc = check(operand, p, n_p, enc, sel, planes, n_planes, &rows, &cols, &m, 0);
    if (rc != RAD_OK) return rc;
    if (operand != KTQI_OPD_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
        memcpy(planes[0].data, src, (size_t)b);
        return RAD_OK;
    }
    if (!src || !planes[0].data || src_bytes < record_bytes(rows, cols, m)) return RAD_E_INVAL;
    ktqi_tiles_to_rows((const uint32_t*)src, rows, cols, m, (uint32_t*)planes[0].data);
    return RAD_OK;
}

/* ------------------------------------------------------------------ ktqi_actq (AQ, ktqi_abi.h version 3) */

/* x [M, K] f16 | bf16 ([M, 2K] bf16 for silu_mul / gelu_mul / swiglu_clamped), s0 .. s(planes - 1) f16 [K], out u8
 * [>= M, >= ktqi_aq_row_bytes(K, planes)], pitch % 4; pre rmsnorm: g f32 | bf16 [K]; pre mul / sigmoid_mul: x2 bf16
 * [M, K]; pre swiglu_clamped: limit > 0 (default 20.0); h (optional) bf16 [M, K]; res = 1 (pre rmsnorm, version 5):
 * res and xo bf16 [M, K]. */
int ktqi_aq_launch(const RadArgs* a, RadStream s) {
    int64_t M, K;
    int planes, pre;
    int rc = ktqi_aq_parse(a->p, a->n_p, &M, &K, &planes, &pre);
    if (rc != RAD_OK) return rc;
    const int form = ktqi_aq_form_parse(rad_param_gets(a->p, a->n_p, "form", 0));
    const int64_t rowb = form == KTQI_AQ_FORM_XB ? ktqi_aq_xb_row_bytes(K, planes) : ktqi_aq_row_bytes(K, planes);
    if (a->n_t < KTQI_AQ_N_OPD_MIN) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, KTQI_AQ_X);
    const RadTensor* o = rad_arg_in(a, KTQI_AQ_OUT);
    const RadTensor* x2 = a->n_t > KTQI_AQ_X2 ? rad_arg_in(a, KTQI_AQ_X2) : 0;
    const RadTensor* gn = a->n_t > KTQI_AQ_G ? rad_arg_in(a, KTQI_AQ_G) : 0;
    const RadTensor* h = a->n_t > KTQI_AQ_H ? rad_arg_in(a, KTQI_AQ_H) : 0;
    const RadTensor* res = a->n_t > KTQI_AQ_RES ? rad_arg_in(a, KTQI_AQ_RES) : 0;
    const RadTensor* xo = a->n_t > KTQI_AQ_XO ? rad_arg_in(a, KTQI_AQ_XO) : 0;
    const RadTensor* wp = a->n_t > KTQI_AQ_WPOST ? rad_arg_in(a, KTQI_AQ_WPOST) : 0;
    const RadTensor* sc = a->n_t > KTQI_AQ_SCALAR ? rad_arg_in(a, KTQI_AQ_SCALAR) : 0;
    if (!x || !o || !x->data || !o->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F16) return RAD_E_DTYPE;
    if (pre != KTQI_AQ_PRE_NONE && x->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rad_dtype_bytes(o->dtype, 1) != 1) return RAD_E_DTYPE;
    const int64_t xw = flat_width(x), T = x->shape[0];
    const int stacked_pre = (pre == KTQI_AQ_PRE_SILU_MUL || pre == KTQI_AQ_PRE_GELU_MUL ||
                             pre == KTQI_AQ_PRE_SWIGLU_CLAMPED);
    const int x2_pre = (pre == KTQI_AQ_PRE_MUL || pre == KTQI_AQ_PRE_SIGMOID_MUL);
    if (xw < (stacked_pre ? 2 * K : K) || T < 1 || o->rank != 2 || o->shape[0] < T ||
        o->stride[0] < rowb || o->stride[0] % (form == KTQI_AQ_FORM_XB ? 256 : 4) ||
        (form == KTQI_AQ_FORM_XB && T > KTQI_AQ_XB_MAX_ROWS))
        return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (x->stride[0] * 2) % 8 || !rad_ptr_aligned(o->data, form == KTQI_AQ_FORM_XB ? 256 : 16))
        return RAD_E_ALIGN;
    KtqiAqArgs q;
    memset(&q, 0, sizeof q);
    for (int i = 0; i < planes; ++i) {
        const RadTensor* v = rad_arg_in(a, KTQI_AQ_S0 + i);
        if (!v || !v->data || v->dtype != RAD_F16 || rad_tensor_numel(v) != K) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(v->data, 8)) return RAD_E_ALIGN;
        q.s[i] = v->data;
    }
    if (x2_pre) {
        if (!x2 || !x2->data || x2->dtype != RAD_BF16) return RAD_E_INVAL;
        if (flat_width(x2) < K || x2->shape[0] < T) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(x2->data, 8) || (x2->stride[0] * 2) % 8) return RAD_E_ALIGN;
        q.x2 = x2->data;
        q.x2_pitch = x2->stride[0];
    }
    if (pre == KTQI_AQ_PRE_RMSNORM) {
        if (!gn || !gn->data || (gn->dtype != RAD_F32 && gn->dtype != RAD_BF16)) return RAD_E_INVAL;
        if (rad_tensor_numel(gn) != K) return RAD_E_SHAPE;
        q.g = gn->data;
        q.g_f32 = gn->dtype == RAD_F32;
        q.eps = (float)rad_param_getf(a->p, a->n_p, "eps", 1e-6);
        q.wadd = (float)rad_param_getf(a->p, a->n_p, "wadd", 0.0);
        q.post_eps = q.eps;
    }
    if (pre == KTQI_AQ_PRE_SWIGLU_CLAMPED) {
        const double lim = rad_param_getf(a->p, a->n_p, "limit", 20.0);
        const float flim = (float)lim;
        if (!isfinite(lim) || !isfinite(flim) || flim <= 0.0f) return RAD_E_SHAPE;
        q.limit = flim;
    }
    if (h && h->data) {
        if (pre == KTQI_AQ_PRE_NONE || h->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (h->data == x->data && !ktqi_aq_res(a->p, a->n_p)) return RAD_E_INVAL;
        if (flat_width(h) < K || h->shape[0] < T) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(h->data, 8) || (h->stride[0] * 2) % 8) return RAD_E_ALIGN;
        q.h = h->data;
        q.h_pitch = h->stride[0];
    }
    if (ktqi_aq_res(a->p, a->n_p)) {   /* version 5: x + res into xo, then the norm */
        if (!res || !res->data || !xo || !xo->data) return RAD_E_INVAL;
        if (res->dtype != RAD_BF16 || xo->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (flat_width(res) < K || res->shape[0] < T || flat_width(xo) < K || xo->shape[0] < T) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(res->data, 8) || (res->stride[0] * 2) % 8 || !rad_ptr_aligned(xo->data, 8) ||
            (xo->stride[0] * 2) % 8)
            return RAD_E_ALIGN;
        q.res = res->data;
        q.res_pitch = res->stride[0];
        q.xo = xo->data;
        q.xo_pitch = xo->stride[0];
        if (ktqi_aq_post(a->p, a->n_p)) {
            if (!wp || !wp->data || (wp->dtype != RAD_F32 && wp->dtype != RAD_BF16)) return RAD_E_INVAL;
            if (rad_tensor_numel(wp) != K) return RAD_E_SHAPE;
            const double pe = rad_param_getf(a->p, a->n_p, "post_eps", (double)q.eps);
            const float fpe = (float)pe;
            if (!isfinite(pe) || !isfinite(fpe) || fpe <= 0.0f) return RAD_E_SHAPE;
            q.gp = wp->data;
            q.gp_f32 = wp->dtype == RAD_F32;
            q.post_eps = fpe;
        }
        if (ktqi_aq_scale(a->p, a->n_p)) {
            if (!sc || !sc->data || (sc->dtype != RAD_F32 && sc->dtype != RAD_BF16)) return RAD_E_INVAL;
            if (rad_tensor_numel(sc) != 1) return RAD_E_SHAPE;
            q.scl = sc->data;
            q.scl_f32 = sc->dtype == RAD_F32;
        }
    }
    q.x = x->data;
    q.out = (uint8_t*)o->data;
    q.x_pitch = x->stride[0];
    q.out_ld = o->stride[0];
    q.M = (int32_t)T;
    q.K = (int32_t)K;
    q.planes = planes;
    q.x_bf16 = x->dtype == RAD_BF16;
    q.pre = pre;
    q.form = form;
    q.chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    return ktqi_aq_actq(&q, s);
}

/* ktqi_actq's weights: s0 .. s5 are ktqi weights' suh / suh.1 planes, which ktqi_dense stores as "ktqi.f16.vec" (a
 * copy, 256-B aligned: ktqi_nt_layout); a weight is stored once, so this row asks for the same form. The rmsnorm gain g
 * is read as it is (the rmsnorm row reads it so too). */
static int aq_check(int operand, const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                    const RadTensor* planes, int n_planes) {
    int64_t M, K, er, ec;
    int planes_n, pre, em, ecb, stacked, o16;
    if (operand < KTQI_AQ_S0 || operand >= KTQI_AQ_S0 + KTQI_AQ_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_aq_parse(p, n_p, &M, &K, &planes_n, &pre) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    /* The producer's K is the consumer's K as the consumer's rank reads it (its suh's numel): a column-sharded
     * consumer's container has the full K, the plane holds the rank's slice, checked below. */
    (void) er; (void) ec;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes) return RAD_E_SHAPE;
    if (strcmp(enc->plane[sel[0]].role, "suh") != 0 && strcmp(enc->plane[sel[0]].role, "suh.1") != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2 || planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
    if (planes[0].shape[0] * planes[0].shape[1] != K) return RAD_E_SHAPE;
    return RAD_OK;
}

int ktqi_aq_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                    const RadTensor* planes, int n_planes, RadLayout* out) {
    const int rc = aq_check(operand, p, n_p, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    out->rank = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align = 256;
    out->tag = "ktqi.f16.vec";
    out->dtype = RAD_F16;
    out->bytes = planes[0].shape[0] * planes[0].shape[1] * 2;
    return RAD_OK;
}

int ktqi_aq_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                      const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {
    const int rc = aq_check(operand, p, n_p, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
    memcpy(dst, planes[0].data, (size_t)b);
    return RAD_OK;
}

int ktqi_aq_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {
    const int rc = aq_check(operand, p, n_p, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
    memcpy(planes[0].data, src, (size_t)b);
    return RAD_OK;
}

/* the actq op's operands as a tool synthesises them: x [M, K] f16, s_i [K], out u8 [M, row bytes] */
int ktqi_aq_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M, K;
    int planes;
    int pre;
    if (ktqi_aq_parse(p, n_p, &M, &K, &planes, &pre) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_AQ_N_OPD || !out) return RAD_E_SHAPE;
    memset(out, 0, sizeof *out);
    out->idx_const = -1;
    if (operand == KTQI_AQ_X) {
        out->dtype = pre ? RAD_BF16 : RAD_F16; out->rank = 2; out->shape[0] = M;
        out->shape[1] = (pre == KTQI_AQ_PRE_SILU_MUL || pre == KTQI_AQ_PRE_GELU_MUL ||
                         pre == KTQI_AQ_PRE_SWIGLU_CLAMPED) ? 2 * K : K;
        out->fill = RAD_FILL_NORMAL;
    }
    else if (operand == KTQI_AQ_X2 || operand == KTQI_AQ_H) {   /* absent unless the pre stage reads / writes it */
        const int need_x2 = (pre == KTQI_AQ_PRE_MUL || pre == KTQI_AQ_PRE_SIGMOID_MUL);
        out->dtype = RAD_BF16; out->rank = 2; out->shape[0] = M; out->shape[1] = K; out->fill = RAD_FILL_NORMAL;
        if ((operand == KTQI_AQ_X2 && !need_x2) || (operand == KTQI_AQ_H && !pre)) out->flags = RAD_OPD_F_ABSENT;
    }
    else if (operand == KTQI_AQ_RES || operand == KTQI_AQ_XO) {   /* version 5: with res = 1 only */
        out->dtype = RAD_BF16; out->rank = 2; out->shape[0] = M; out->shape[1] = K; out->fill = RAD_FILL_NORMAL;
        if (!ktqi_aq_res(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    }
    else if (operand == KTQI_AQ_G) {
        out->dtype = RAD_F32; out->rank = 1; out->shape[0] = K; out->fill = RAD_FILL_NORMAL;
        if (pre != KTQI_AQ_PRE_RMSNORM) out->flags = RAD_OPD_F_ABSENT;
    }
    else if (operand == KTQI_AQ_WPOST) {
        out->dtype = RAD_BF16; out->rank = 1; out->shape[0] = K; out->fill = RAD_FILL_NORMAL;
        if (!ktqi_aq_post(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    }
    else if (operand == KTQI_AQ_SCALAR) {
        out->dtype = RAD_BF16; out->rank = 1; out->shape[0] = 1; out->fill = RAD_FILL_NORMAL;
        if (!ktqi_aq_scale(p, n_p)) out->flags = RAD_OPD_F_ABSENT;
    }
    else if (operand == KTQI_AQ_OUT) {
        const int form = ktqi_aq_form_parse(rad_param_gets(p, n_p, "form", 0));
        const int64_t rb = form == KTQI_AQ_FORM_XB
                               ? ktqi_aq_xb_row_bytes(K, planes)
                               : ((ktqi_aq_row_bytes(K, planes) + 15) & ~15LL);
        out->dtype = RAD_U8; out->rank = 2; out->shape[0] = M;
        out->shape[1] = rb;
    }
    else {
        out->dtype = RAD_F16; out->rank = 1; out->shape[0] = K; out->fill = RAD_FILL_NORMAL;
        if (operand - KTQI_AQ_S0 >= planes) out->flags = RAD_OPD_F_ABSENT;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ ktqi_nt_prep (multi-suh single-read f16 rotation) */

int ktqi_prep_launch(const RadArgs* a, RadStream s) {
    int64_t M, K;
    int planes;
    int rc = ktqi_prep_parse(a->p, a->n_p, &M, &K, &planes);
    if (rc != RAD_OK) return rc;
    if (a->n_t < KTQI_PREP_N_OPD) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, KTQI_PREP_X);
    const RadTensor* o = rad_arg_in(a, KTQI_PREP_OUT);
    if (!x || !o || !x->data || !o->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F16) return RAD_E_DTYPE;
    if (o->dtype != RAD_F16) return RAD_E_DTYPE;
    const int64_t xw = flat_width(x), T = x->shape[0];
    const int64_t need_elems = ktqi_prep_row_elems(K, planes);
    if (xw < K || T < 1 || T > 0x7FFFFFFFLL || K > 0x7FFFFFFFLL || o->rank != 2 || o->shape[0] < T ||
        o->shape[1] < need_elems || o->stride[0] < o->shape[1] || o->stride[0] % 8 || o->stride[1] != 1)
        return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (x->stride[0] * 2) % 8 || !rad_ptr_aligned(o->data, 16))
        return RAD_E_ALIGN;
    KtqiPrepArgs q;
    memset(&q, 0, sizeof q);
    for (int i = 0; i < planes; ++i) {
        const RadTensor* v = rad_arg_in(a, KTQI_PREP_S0 + i);
        if (!v || !v->data || v->dtype != RAD_F16 || rad_tensor_numel(v) != K) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(v->data, 8)) return RAD_E_ALIGN;
        q.s[i] = v->data;
    }
    q.x = x->data;
    q.out = o->data;
    q.x_pitch = x->stride[0];
    q.out_pitch = o->stride[0];
    q.M = (int32_t)T;
    q.K = (int32_t)K;
    q.planes = planes;
    q.x_bf16 = x->dtype == RAD_BF16;
    q.chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    return ktqi_launch_nt_prep(&q, s);
}

static int prep_check(int operand, const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                      const RadTensor* planes, int n_planes) {
    int64_t M, K, er, ec;
    int planes_n, em, ecb, stacked, o16;
    if (operand < KTQI_PREP_S0 || operand >= KTQI_PREP_S0 + KTQI_PREP_MAX_PLANES) return RAD_E_UNSUPPORTED;
    if (ktqi_prep_parse(p, n_p, &M, &K, &planes_n) != RAD_OK) return RAD_E_SHAPE;
    if (ktqi_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    (void) er; (void) ec;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes) return RAD_E_SHAPE;
    if (strcmp(enc->plane[sel[0]].role, "suh") != 0 && strcmp(enc->plane[sel[0]].role, "suh.1") != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2 || planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
    if (planes[0].shape[0] * planes[0].shape[1] != K) return RAD_E_SHAPE;
    return RAD_OK;
}

int ktqi_prep_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                     const RadTensor* planes, int n_planes, RadLayout* out) {
    const int rc = prep_check(operand, p, n_p, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    out->rank = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align = 256;
    out->tag = "ktqi.f16.vec";
    out->dtype = RAD_F16;
    out->bytes = planes[0].shape[0] * planes[0].shape[1] * 2;
    return RAD_OK;
}

int ktqi_prep_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                       const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {
    const int rc = prep_check(operand, p, n_p, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
    memcpy(dst, planes[0].data, (size_t)b);
    return RAD_OK;
}

int ktqi_prep_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                         const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {
    const int rc = prep_check(operand, p, n_p, enc, sel, planes, n_planes);
    if (rc != RAD_OK) return rc;
    const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
    if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
    memcpy(planes[0].data, src, (size_t)b);
    return RAD_OK;
}

int ktqi_prep_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M, K;
    int planes;
    if (ktqi_prep_parse(p, n_p, &M, &K, &planes) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_PREP_N_OPD || !out) return RAD_E_SHAPE;
    memset(out, 0, sizeof *out);
    out->idx_const = -1;
    if (operand == KTQI_PREP_X) {
        out->dtype = RAD_F16; out->rank = 2; out->shape[0] = M; out->shape[1] = K; out->fill = RAD_FILL_NORMAL;
    } else if (operand == KTQI_PREP_OUT) {
        out->dtype = RAD_F16; out->rank = 2; out->shape[0] = M; out->shape[1] = ktqi_prep_row_elems(K, planes);
    } else {
        out->dtype = RAD_F16; out->rank = 1; out->shape[0] = K; out->fill = RAD_FILL_NORMAL;
        if (operand - KTQI_PREP_S0 >= planes) out->flags = RAD_OPD_F_ABSENT;
    }
    return RAD_OK;
}
