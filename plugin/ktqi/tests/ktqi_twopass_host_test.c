/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth
 * SPDX-FileCopyrightText: Copyright 2026 Nunze */
/* ktqi_twopass_host_test.c -- the two-pass prefill's host test: no device. The planes' layout byte for byte, the
 * device passes' index arithmetic emulated lane by lane, the arena plan at every trunk shape, the dispatch of the
 * real nt.c / rows.c (compiled in, the device launchers stubbed: they record their argument blocks), and the
 * refusals. Sections (each prints a line; the last line is PASS or FAIL with the count):
 *   A  codebook: mad's 65536 values on the int8 grid (q = value / WS exactly, fp16(q WS) = value);
 *      the device's closed forms (ktqi_rate.hip.h) emulated: int8 index and fp16 bits, every state
 *   B  the int8 plane: the reference (ktqi_ref_i8plane) against radiance's own fragment map (libr4d/r4d_fp8_frag.h
 *      frag_src, when built with it) and the oracle's W_hat, every rate; wdec8 emulated lane by lane (the fragment's
 *      element map, the lane ^ 16 exchange, the 32-byte store), byte for byte
 *   C  the f16 plane (T2's wdec): the reference against the oracle's W_hat and T2's wdec emulated lane by lane
 *   D  the activation side: rotate128's transcription against the oracle's ktq_had128; the quantiser's invariants
 *      (|q| <= 127, the group's max at +-127, the error within half a step, zero groups), a8t / a8g groups, both halves
 *   E  the A8 arithmetic: ktqi_ref_a8_gemm against x . W^T in double (the oracle's W), unstacked and stacked
 *   F  the arena at M = 1, 511, 512, 513, 2048, 4096 for every trunk shape (and the head's chunks): offsets aligned and
 *      disjoint, sizes, the threshold, the scratch hook's answer (params only, as the engine calls it)
 *   G  dispatch through rows.c's rows and nt.c's launch: f16 / T2 / A8 by act and real rows, the argument blocks,
 *      multi-chunk launches, the threshold knob
 *   H  refusals: act spellings, A8 on a codebook other than mad, a group that does not divide K, the rows' constraints, rows past the
 *      scratch, encodings */
#define _POSIX_C_SOURCE 200809L   /* posix_memalign */
#include "ktqi.h"
#include "ktqi_dev.h"
#include "ktqi_moe.h"
#include "ktqi_moe_dev.h"
#include "ktqi_rerank.h"
#include "ktqi_rerank_dev.h"
#include "ktqi_a8.h"
#include "ktqi_a8_dev.h"
#include "ktqi_pin.h"
#include "ktqi_decode.h"
#include "ktq_decode.h"
#include "ktqi_twopass_ref.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int FAILS = 0, CHECKS = 0;
static void check(int ok, const char* what) {
    ++CHECKS;
    if (!ok) { ++FAILS; fprintf(stderr, "FAIL: %s\n", what); }
}

static uint64_t RNG = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static float rndn(void) { float s = 0; int i; for (i = 0; i < 4; ++i) s += (rnd() & 0xFFFF) / 65536.0f; return (s - 2.0f) * 1.7320508f; }
static uint16_t f2h(float f) { return ktq_half_from_double((double)f); }
static float h2f(uint16_t h) { return ktq_half_to_float(h); }

/* ---------------------------------------------------------------- the device launchers, stubbed */
static int n_nt[4], n_actq, n_wdec, n_gemm, n_mad, n_prep;
static KtqiGemm last_nt, last_mad;
static KtqiA8Args last_actq, wdec_log[64], gemm_log[64];
static KtqiPrepArgs last_prep;
static void reset_calls(void) { n_nt[3] = n_actq = n_wdec = n_gemm = n_mad = n_prep = 0; }
int ktqi_launch_nt_mad(const KtqiGemm* a, int npw, void* s) { (void)npw; (void)s; ++n_nt[3]; last_nt = *a; return RAD_OK; }
int ktqi_launch_mad_gemv(const KtqiGemm* a, int npw, void* s) { (void)npw; (void)s; ++n_mad; last_mad = *a; return RAD_OK; }
int ktqi_launch_nt_prep(const KtqiPrepArgs* a, void* s) { (void)s; ++n_prep; last_prep = *a; return RAD_OK; }
/* the routed-expert rows' (rows.c lists them; moe.c is compiled in) */
static int n_moe;
static KtqiMoe last_moe;
int ktqi_launch_moe_mad(const KtqiMoe* a, void* s) { (void)s; ++n_moe; last_moe = *a; return RAD_OK; }
int ktqi_launch_moe_finalize(const KtqiMoeFinalize* f, void* s) { (void)f; (void)s; return RAD_OK; }
/* ktqi_rerank's (rows.c lists its row; rerank.c is compiled in) */
static int n_rr;
static KtqiRerankCall last_rr;
int ktqi_launch_rerank(const KtqiRerankCall* c, void* s) { (void)s; ++n_rr; last_rr = *c; return RAD_OK; }
/* the embedding gathers' device launchers (embed_ktqi.hip, embed_tq.hip; rows.c lists their rows) */
static int n_emb_ktqi, last_emb_ktqi_chain, n_emb_tq, last_emb_tq_chain;
int embed_ktqi_device_launch(const RadArgs* a, RadStream s) {
    (void)s;
    ++n_emb_ktqi;
    last_emb_ktqi_chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    return RAD_OK;
}
int embed_tq_device_launch(const RadArgs* a, RadStream s) {
    (void)s;
    ++n_emb_tq;
    last_emb_tq_chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    return RAD_OK;
}
int ktqi_a8_actq(const KtqiA8Args* a, void* s) { (void)s; ++n_actq; last_actq = *a; return RAD_OK; }
int ktqi_a8_wdec8(const KtqiA8Args* a, void* s) { (void)s; if (n_wdec < 64) wdec_log[n_wdec] = *a; ++n_wdec; return RAD_OK; }
int ktqi_a8_gemm(const KtqiA8Args* a, void* s) { (void)s; if (n_gemm < 64) gemm_log[n_gemm] = *a; ++n_gemm; return RAD_OK; }
/* AQ: the producer-side quantiser (ktqi_actq), recorded */
static int n_aq;
static KtqiAqArgs last_aq;
int ktqi_aq_actq(const KtqiAqArgs* a, void* s) { (void)s; ++n_aq; last_aq = *a; return RAD_OK; }
/* FUSE: one launch on the device; here its two passes' records (the dispatch checks count both) */
int ktqi_a8_gemmd(const KtqiA8Args* a, void* s) { int rc = ktqi_a8_wdec8(a, s); return rc == RAD_OK ? ktqi_a8_gemm(a, s) : rc; }
void ktqi_nt_freed(const void* base, int64_t bytes) { (void)base; (void)bytes; }
void ktqi_a8_freed(const void* base, int64_t bytes) { (void)base; (void)bytes; }
void ktqi_moe_ssuh_freed(const void* base, int64_t bytes) { (void)base; (void)bytes; }

/* Standalone OOT build has no access to upstream Radiance's private libr4d/r4d_fp8_frag.h;
 * section B verifies ktqi_i8plane_off and wdec8 lane arithmetic directly against ktqi_decode_what_rows. */

typedef struct { int m, cb; int64_t N, K; int stacked; uint32_t* rec; uint16_t *suh, *suh1, *svh; } Wt;

static Wt make_w(int m, int cb, int64_t N, int64_t K, int stacked) {
    Wt w;
    size_t n = (size_t)(N / 16) * (size_t)ktqi_row_words(K, m), i;
    w.m = m; w.cb = cb; w.N = N; w.K = K; w.stacked = stacked;
    w.rec = (uint32_t*)malloc(n * 4);
    for (i = 0; i < n; ++i) w.rec[i] = rnd() ^ (rnd() << 16);
    w.suh = (uint16_t*)malloc((size_t)K * 2); w.suh1 = (uint16_t*)malloc((size_t)K * 2); w.svh = (uint16_t*)malloc((size_t)N * 2);
    for (i = 0; i < (size_t)K; ++i) { w.suh[i] = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                                     w.suh1[i] = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f)); }
    for (i = 0; i < (size_t)N; ++i) w.svh[i] = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
    return w;
}
static void free_w(Wt* w) { free(w->rec); free(w->suh); free(w->suh1); free(w->svh); }
static KtqiView view_of(const Wt* w) {
    KtqiView v;
    v.rows = w->N; v.cols = w->K; v.m = w->m; v.cb = w->cb; v.record = w->rec; v.suh = w->suh;
    v.suh1 = w->stacked ? w->suh1 : 0; v.svh = w->svh;
    return v;
}

/* ================================================================ A: codebook */
static void test_codebook(void) {
    int bad = 0, s;
    const float ws = 4.0f * h2f(0x1EEE);
    check(ws == KTQI_A8_WS, "A: KTQI_A8_WS is 4 x fp16 0x1EEE");
    for (s = 0; s < 65536; ++s) {
        const uint16_t v = ktqi_codebook_value((uint32_t)s, KTQI_CB_MAD);
        const int q = ktqi_codebook_q((uint32_t)s, KTQI_CB_MAD);
        /* as values: the oracle's q = rint(-0.3) is -0, so v may be fp16 -0 where q ws is +0 */
        if (q < -127 || q > 127 || ktqi_a8_wq(h2f(v)) != q || h2f(ktq_half_from_double((double)((float)q * ws))) != h2f(v)) ++bad;
    }
    check(bad == 0, "A: mad values on the int8 grid");
    check(ktqi_codebook_value(0u, 1) == 0, "A: a codebook other than mad has no value");
    printf("A codebook: 65536 mad states on the grid, %d off\n", bad);
}

/* decode element e of lane `lane` in a tile = the ring position (the fragment's order; ktqi_gpu_test's k_dec map) */
static int lane_pos(int lane, int e) {
    const int n = lane & 15, h = lane >> 4, base = 32 * (n & 7) + 4 * (n >> 3) + 16 * h;
    return base + 8 * ((e >> 1) & 1) + (e & 1) + 2 * (e >> 2);
}

/* ================================================================ B: the int8 plane */
static void test_i8plane(void) {
    int m, bad_ref = 0, bad_emu = 0, bad_map = 0, rates = 0;
    const int64_t N = 256, K = 256, c0 = 128, nc = 128;   /* a chunk that does not start at 0 */
    {   /* the element map the emulation relies on: position of (lane, e) is W_hat[frag16_k(lane, e)][lane & 15] */
        int lane, e;
        for (lane = 0; lane < 32; ++lane)
            for (e = 0; e < 8; ++e) { int r, c; ktq_pos_to_tile(lane_pos(lane, e), &r, &c); bad_map += r != ktqi_frag16_k(lane, e) || c != (lane & 15); }
        check(bad_map == 0, "B: the fragment's element map = ktq_pos_to_tile");
    }
    for (m = 2; m <= 128; m += 2, ++rates) {
        Wt w = make_w(m, KTQI_CB_MAD, N, K, 0);
        KtqiView v = view_of(&w);
        int8_t* pl = (int8_t*)malloc((size_t)(nc * K));
        int8_t* emu = (int8_t*)calloc((size_t)(nc * K), 1);
        float* what = (float*)malloc((size_t)(N * K) * sizeof(float));
        int64_t n, k;
        ktqi_ref_i8plane(&v, c0, nc, pl);
        ktqi_decode_what_rows(&v, 0, N, what);
        for (n = 0; n < nc; ++n)   /* every byte where ktqi_i8plane_off puts W_hat[c0 + n][k] */
            for (k = 0; k < K; ++k) bad_ref += pl[ktqi_i8plane_off(n, k, K)] != ktqi_a8_wq(what[(c0 + n) * K + k]);
        {   /* wdec8, lane by lane: tile (4 ks + t, c0/16 + rt) decoded, int8, the exchange, the 32-byte store */
            int64_t rt, ks;
            const int64_t rw = ktqi_row_words(K, m);
            for (rt = 0; rt < nc / 16; ++rt)
                for (ks = 0; ks < K / 64; ++ks) {
                    uint32_t o[32][8];
                    int t, lane, e;
                    for (t = 0; t < 4; ++t) {
                        uint16_t val[256];
                        uint32_t d0[32], d1[32];
                        ktqi_decode_tile(w.rec + (c0 / 16 + rt) * rw + (4 * ks + t) * (m / 2), m, w.cb, val, 0);
                        for (lane = 0; lane < 32; ++lane) {
                            uint32_t b[2] = { 0, 0 };
                            for (e = 0; e < 8; ++e)
                                b[e >> 2] |= (uint32_t)(ktqi_a8_wq(h2f(val[lane_pos(lane, e)])) & 0xFF) << (8 * (e & 3));
                            d0[lane] = b[0]; d1[lane] = b[1];
                        }
                        for (lane = 0; lane < 32; ++lane) {
                            const int p = lane ^ 16;
                            const uint32_t recv = ktqi_wdec8_send(p, d0[p], d1[p]);
                            ktqi_wdec8_frag(lane, d0[lane], d1[lane], recv, &o[lane][2 * t], &o[lane][2 * t + 1]);
                        }
                    }
                    for (lane = 0; lane < 32; ++lane) memcpy(emu + (rt * (K / 64) + ks) * 1024 + lane * 32, o[lane], 32);
                }
            bad_emu += memcmp(emu, pl, (size_t)(nc * K)) != 0;
        }
        free(pl); free(emu); free(what); free_w(&w);
    }
    check(bad_ref == 0, "B: the int8 plane holds W_hat's int8 index where ktqi_i8plane_off says");
    check(bad_emu == 0, "B: wdec8's lane arithmetic gives the reference plane");
    printf("B int8 plane: %d rates, %d bytes off W_hat, %d rates' wdec8 emulation differ\n",
           rates, bad_ref, bad_emu);
}

/* ================================================================ C: the f16 plane (T2) */
static void test_f16plane(void) {
    int m, cb, bad_ref = 0, bad_emu = 0, n_cases = 0;
    const int64_t N = 256, K = 128, c0 = 0, nc = 256;
    for (cb = KTQI_CB_MAD; cb <= KTQI_CB_MAD; ++cb)   /* mad: the one codebook */
        for (m = 2; m <= 128; m += 6, ++n_cases) {
            Wt w = make_w(m, cb, N, K, 0);
            KtqiView v = view_of(&w);
            uint16_t* pl = (uint16_t*)malloc((size_t)(nc * K) * 2);
            uint16_t* emu = (uint16_t*)malloc((size_t)(nc * K) * 2);
            float* what = (float*)malloc((size_t)(N * K) * sizeof(float));
            const int64_t ntc = nc / 16, rw = ktqi_row_words(K, m);
            int64_t n, k, ks, nt;
            ktqi_ref_f16plane(&v, c0, nc, pl);
            ktqi_decode_what_rows(&v, 0, N, what);
            for (n = 0; n < nc; ++n)
                for (k = 0; k < K; ++k) bad_ref += h2f(pl[ktqi_f16plane_off(n, k, ntc)]) != what[(c0 + n) * K + k];
            /* T2's wdec: tile = ks * ntc + nt, ((v8h*)raw)[tile * 32 + lane] = decode(lane) */
            for (ks = 0; ks < K / 16; ++ks)
                for (nt = 0; nt < ntc; ++nt) {
                    uint16_t val[256];
                    int lane, e;
                    ktqi_decode_tile(w.rec + (c0 / 16 + nt) * rw + ks * (m / 2), m, cb, val, 0);
                    for (lane = 0; lane < 32; ++lane)
                        for (e = 0; e < 8; ++e) emu[((ks * ntc + nt) * 32 + lane) * 8 + e] = val[lane_pos(lane, e)];
                }
            bad_emu += memcmp(emu, pl, (size_t)(nc * K) * 2) != 0;
            free(pl); free(emu); free(what); free_w(&w);
        }
    check(bad_ref == 0, "C: the f16 plane holds W_hat where ktqi_f16plane_off says");
    check(bad_emu == 0, "C: T2's wdec lane order gives the reference plane");
    printf("C f16 plane (T2's wdec): %d cases (mad x 22 rates), %d values off W_hat, %d emulations differ\n", n_cases,
           bad_ref, bad_emu);
}

/* ================================================================ D: the activation side */
static void test_act(void) {
    int i, r, ulp1 = 0, worse = 0, n = 0, bad_q = 0, bad_max = 0, bad_err = 0, bad_rep = 0, bad_half = 0;
    for (r = 0; r < 64; ++r) {   /* the transcription is the transform: within 1 fp16 ulp of the oracle's */
        uint16_t x[128], su[128], o[128];
        float f[128];
        for (i = 0; i < 128; ++i) { x[i] = f2h(rndn() * (r % 7 + 1)); su[i] = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f)); }
        ktqi_ref_rotate128(x, 0, su, o);
        for (i = 0; i < 128; ++i) f[i] = h2f(f2h(h2f(x[i]) * h2f(su[i])));
        ktq_had128(f, 128);
        for (i = 0; i < 128; ++i, ++n) {
            const uint16_t want = f2h(f[i]);
            const int d = abs((int)(int16_t)o[i] - (int)(int16_t)want);
            if (o[i] != want) { if (d == 1) ++ulp1; else ++worse; }
        }
    }
    check(worse == 0 && ulp1 * 100 < n, "D: rotate128's transcription within 1 fp16 ulp of ktq_had128 (rarely)");
    {
        const int64_t M = 9, K = 1024;
        const int64_t groups[3] = { 128, 512, 1024 };   /* a8g128, a8g512, a8t at K = 1024 */
        uint16_t* x = (uint16_t*)malloc((size_t)(M * K) * 2);
        uint16_t* su = (uint16_t*)malloc((size_t)K * 2);
        uint16_t* su1 = (uint16_t*)malloc((size_t)K * 2);
        int8_t* aq = (int8_t*)malloc((size_t)(2 * M * K));
        float* sa = (float*)malloc((size_t)(2 * M * (K / 128)) * 4);
        uint16_t* rot = (uint16_t*)malloc((size_t)K * 2);
        int gi;
        for (i = 0; i < M * K; ++i) x[i] = f2h(rndn() * (1.0f + (float)(i % 5)));
        for (i = 0; i < 256; ++i) x[3 * K + i] = 0;   /* row 3: two zero blocks (a zero group at g128) */
        for (i = 0; i < K; ++i) { su[i] = f2h(0.75f + (rnd() & 255) / 1024.f); su1[i] = f2h(-1.25f + (rnd() & 255) / 1024.f); }
        for (gi = 0; gi < 3; ++gi) {
            const int64_t g = groups[gi];
            int mat;
            int64_t row, b, k;
            ktqi_ref_actq(x, K, 0, su, su1, 2, M, K, g, aq, sa);
            for (mat = 0; mat < 2; ++mat)
                for (row = 0; row < M; ++row) {
                    for (b = 0; b < K / 128; ++b) ktqi_ref_rotate128(x + row * K + b * 128, 0, (mat ? su1 : su) + b * 128, rot + b * 128);
                    for (b = 0; b < K / g; ++b) {
                        const float sc = sa[(mat * M + row) * (K / 128) + b * (g / 128)];
                        int qmax = 0;
                        int64_t bb;
                        for (bb = b * (g / 128); bb < (b + 1) * (g / 128); ++bb) bad_rep += sa[(mat * M + row) * (K / 128) + bb] != sc;
                        for (k = b * g; k < (b + 1) * g; ++k) {
                            const int q = aq[(mat * M + row) * K + k];
                            const float vv = h2f(rot[k]);
                            if (q < -127 || q > 127) ++bad_q;
                            if (abs(q) > qmax) qmax = abs(q);
                            if (fabsf((float)q * sc - vv) > 0.5001f * sc + 1e-30f) ++bad_err;
                        }
                        if (sc > 0 ? qmax != 127 : qmax != 0) ++bad_max;
                    }
                }
            /* the two halves differ (suh vs suh.1) */
            bad_half += memcmp(aq, aq + M * K, (size_t)(M * K)) == 0;
        }
        free(x); free(su); free(su1); free(aq); free(sa); free(rot);
    }
    check(bad_q == 0 && bad_max == 0 && bad_err == 0 && bad_rep == 0 && bad_half == 0, "D: the quantiser's invariants");
    printf("D activation: rotate128 transcription vs ktq_had128: %d of %d values 1 ulp off, %d worse; quantiser (g128 / "
           "g512 / a8t, 2 halves, zero groups): %d out of range, %d groups without +-127, %d over half a step, %d scales not "
           "repeated, %d halves equal\n", ulp1, n, worse, bad_q, bad_max, bad_err, bad_rep, bad_half);
}

/* ================================================================ E: the A8 arithmetic */
static void test_a8_math(void) {
    int st;
    for (st = 0; st < 2; ++st) {
        const int64_t M = 24, N = 256, K = 512;
        const int m = 64;   /* K4 */
        Wt w = make_w(m, KTQI_CB_MAD, N, K, st);
        KtqiView v = view_of(&w);
        float* W = (float*)malloc((size_t)(N * K) * sizeof(float));
        uint16_t* x = (uint16_t*)malloc((size_t)(M * K) * 2);
        int8_t* aq = (int8_t*)malloc((size_t)(2 * M * K));
        float* sa = (float*)malloc((size_t)(2 * M * (K / 128)) * 4);
        int8_t* w8 = (int8_t*)malloc((size_t)(N * K));
        double* y = (double*)malloc((size_t)(M * N) * sizeof(double));
        double se = 0, sr = 0;
        int64_t i, n, k;
        char msg[96];
        ktqi_decode_rows(&v, 0, N, W);
        for (i = 0; i < M * K; ++i) x[i] = f2h(rndn());
        ktqi_ref_actq(x, K, 0, w.suh, w.suh1, st ? 2 : 1, M, K, 128, aq, sa);
        ktqi_ref_i8plane(&v, 0, N, w8);
        ktqi_ref_a8_gemm(aq, sa, w8, w.svh, st ? 2 : 1, M, N, K, y);
        for (i = 0; i < M; ++i)
            for (n = 0; n < N; ++n) {
                double s = 0;
                for (k = 0; k < K; ++k) s += (double)h2f(x[i * K + k]) * W[n * K + k];
                sr += s * s;
                se += (y[i * N + n] - s) * (y[i * N + n] - s);
            }
        snprintf(msg, sizeof msg, "E: the A8 reference near x . W^T (%s): rel rms %.3g", st ? "stacked" : "plain", sqrt(se / sr));
        check(sqrt(se / sr) < 2e-2, msg);
        {   /* the device-arithmetic emulation (f32 y) against the exact fold of the same operands */
            float* yd = (float*)malloc((size_t)(M * N) * sizeof(float));
            double de = 0, dr = 0;
            ktqi_ref_a8_gemm_dev(aq, sa, w8, w.svh, st ? 2 : 1, M, N, K, 1, yd, N);
            for (i = 0; i < M * N; ++i) { de += ((double)yd[i] - y[i]) * ((double)yd[i] - y[i]); dr += y[i] * y[i]; }
            snprintf(msg, sizeof msg, "E: the device-arithmetic emulation near the exact fold (%s): rel rms %.3g",
                     st ? "stacked" : "plain", sqrt(de / dr));
            check(sqrt(de / dr) < 2e-3, msg);
            free(yd);
        }
        printf("E A8 arithmetic (%s, [%lld x %lld] K4, M %lld): rel rms err vs x . W^T %.4f (int8 g128 activations)\n",
               st ? "stacked gate_up" : "plain", (long long)N, (long long)K, (long long)M, sqrt(se / sr));
        free(W); free(x); free(aq); free(sa); free(w8); free(y); free_w(&w);
    }
}

/* ================================================================ F: the arena */
typedef struct { const char* name; int64_t N, K; int stacked; } Shape;
static const Shape TRUNK[] = {
    { "gate_up", 34816, 5120, 1 }, { "down", 5120, 17408, 0 }, { "gdn_qkv", 10240, 5120, 0 }, { "gdn_z", 6144, 5120, 0 },
    { "attn_qg", 12288, 5120, 0 }, { "attn_k", 1024, 5120, 0 }, { "attn_v", 1024, 5120, 0 }, { "attn_o", 5120, 6144, 0 },
    { "ssm_out", 5120, 6144, 0 },
};
#define N_TRUNK (int)(sizeof TRUNK / sizeof TRUNK[0])

static RadParam PBUF[6];
static char PRATE[16], PCB[16], PACT[16];
static const RadParam* params(int64_t M, int64_t N, int64_t K, const char* rate, const char* cb, const char* act) {
    snprintf(PRATE, sizeof PRATE, "%s", rate); snprintf(PCB, sizeof PCB, "%s", cb); snprintf(PACT, sizeof PACT, "%s", act);
    PBUF[0] = RAD_INT("M", M); PBUF[1] = RAD_INT("N", N); PBUF[2] = RAD_INT("K", K);
    PBUF[3] = RAD_STR("rate", PRATE); PBUF[4] = RAD_STR("codebook", PCB); PBUF[5] = RAD_STR("act", PACT);
    return PBUF;
}

static void test_plan(void) {
    const int64_t Ms[] = { 1, 16, 64, 65, 128, 129, 130, 511, 512, 2048, 4096 };
    const int n_ms = (int)(sizeof Ms / sizeof Ms[0]);
    int s, i, bad = 0;
    int64_t worst = 0;
    printf("F arena (a8g128, one prefill step; MB = 2^20 B):\n  %-8s %6s %5s  %9s %9s %9s %7s %9s\n", "shape", "M", "mats",
           "aq MB", "sa MB", "plane MB", "chunks", "total MB");
    for (s = 0; s < N_TRUNK; ++s) {
        int64_t prev_total = -1, prev_hook = -1;
        for (i = 0; i < n_ms; ++i) {
            const Shape* sh = &TRUNK[s];
            const int64_t M = Ms[i];
            KtqiA8Plan p;
            RadArgs a;
            int64_t hook;
            const int rc = ktqi_a8_plan(M, sh->N, sh->K, sh->stacked, 128, KTQI_A8_CHUNK_BYTES, KTQI_A8_MIN_ROWS, &p);
            char msg[128];
            snprintf(msg, sizeof msg, "F %s M %lld", sh->name, (long long)M);
            if (rc) { check(0, msg); continue; }
            if (M >= KTQI_A8_MIN_ROWS) {
                bad += p.aq_off % 256 || p.sa_off % 256 || p.w_off % 256;
                bad += p.aq_off + p.aq_bytes > p.sa_off || p.sa_off + p.sa_bytes > p.w_off || p.w_off + p.w_bytes > p.a8_bytes;
                bad += p.aq_bytes < p.mats * M * sh->K || p.sa_bytes < p.mats * M * (sh->K / 128) * 4 || p.w_bytes < p.chunk * sh->K;
                bad += p.chunk % 128 || p.chunk > sh->N || p.chunk * sh->K > KTQI_A8_CHUNK_BYTES || p.mats != (sh->stacked ? 2 : 1);
                bad += p.a8_bytes >= p.f16_bytes ? p.total != p.a8_bytes : p.total != p.f16_bytes;
                bad += p.f16_bytes != ktqi_a8_align((int64_t)(KTQI_A8_MIN_ROWS - 1) * 2 * sh->K * 2);
            } else {
                bad += p.a8_bytes != 0 || p.total != p.f16_bytes || p.f16_bytes != ktqi_a8_align(M * 2 * sh->K * 2);
            }
            if (prev_total > p.total) ++bad;   /* never shrinks with M */
            prev_total = p.total;
            /* the scratch hook, as the engine calls it: params only; covers both halves wherever N % 256 */
            memset(&a, 0, sizeof a);
            a.p = params(M, sh->N, sh->K, "4", "mad", "a8g128");
            a.n_p = 6;
            hook = ktqi_nt_scratch(&a);
            if (prev_hook > hook) ++bad;   /* ks_scratch stays monotonic across 16->17 and 64->65 */
            prev_hook = hook;
            {
                KtqiA8Plan q;
                ktqi_a8_plan(M, sh->N, sh->K, sh->N % 256 == 0, 128, KTQI_A8_CHUNK_BYTES, KTQI_A8_MIN_ROWS, &q);
                /* the K split (KS, up to KTQI_KS_MAX_ROWS rows) adds its partial sums past the rows' region at the band's
                 * splittable rows Tk = min(M, KTQI_KS_MAX_ROWS): at most 32 slices of Tk x N f32 */
                const int64_t Tk = M < KTQI_KS_MAX_ROWS ? M : KTQI_KS_MAX_ROWS;
                const int64_t ks_max = ktqi_a8_align(Tk * 2 * sh->K * 2) + 32LL * Tk * sh->N * 4;
                bad += hook < q.total || hook > (ks_max > q.total ? ks_max : q.total) || hook < p.total;
            }
            if (hook > worst) worst = hook;
            if (M == 129 || M == 2048 || M == 4096)
                printf("  %-8s %6lld %5d  %9.2f %9.2f %9.2f %7lld %9.2f%s\n", sh->name, (long long)M, p.mats,
                       p.aq_bytes / 1048576.0, p.sa_bytes / 1048576.0, p.w_bytes / 1048576.0,
                       (long long)((sh->N + p.chunk - 1) / p.chunk), p.total / 1048576.0,
                       hook != p.total ? "  (hook: both halves)" : "");
        }
    }
    {   /* the head's shape (f16 in serving; the plan still chunks it): 248320 x 5120 -> 208 MiB chunks */
        KtqiA8Plan p;
        ktqi_a8_plan(2048, 248320, 5120, 0, 128, KTQI_A8_CHUNK_BYTES, KTQI_A8_MIN_ROWS, &p);
        bad += p.chunk != 42496 || (248320 + p.chunk - 1) / p.chunk != 6;
        printf("  head-shaped [248320, 5120] at M 2048: chunk %lld columns, %lld chunks, plane %.1f MB\n", (long long)p.chunk,
               (long long)((248320 + p.chunk - 1) / p.chunk), p.w_bytes / 1048576.0);
        /* 200 MiB trunk weights (Ripple-65B TP2 gate_up 40960x5120 and TP1 down 5120x40960) fit in one 208 MiB chunk */
        ktqi_a8_plan(512, 40960, 5120, 1, 128, KTQI_A8_CHUNK_BYTES, KTQI_A8_MIN_ROWS, &p);
        bad += p.chunk != 40960;
        ktqi_a8_plan(512, 5120, 40960, 0, 128, KTQI_A8_CHUNK_BYTES, KTQI_A8_MIN_ROWS, &p);
        bad += p.chunk != 5120;
    }
    {   /* the f16 row's answer is unchanged (the region + T2's chunk) */
        RadArgs a;
        memset(&a, 0, sizeof a);
        a.p = params(2048, 5120, 17408, "4", "mad", "f16");
        a.n_p = 6;
        bad += ktqi_nt_scratch(&a) != (2048LL * 2 * 17408 * 2 + 255) / 256 * 256 + KTQR4D_T2_CHUNK_BYTES;
    }
    check(bad == 0, "F: the arena plan");
    printf("F arena: %d trunk shapes x %d M points (1..4096 incl. 64/65/128/129/130), %d wrong; max scratch %.1f MB\n",
           N_TRUNK, n_ms, bad, worst / 1048576.0);
}

/* ================================================================ G / H: dispatch and refusals through the rows */
/* 256-B aligned and left untouched: the stubs never read them, so a 570 MB y costs no memory */
static void* amalloc(size_t n) { void* p = 0; if (posix_memalign(&p, 256, n ? n : 256)) return 0; return p; }

typedef struct {
    RadTensor t[6];
    void *x, *rec, *suh, *suh1, *svh, *y, *scratch;
} Ops;

/* host buffers shaped as the row wants them (the stubs never read them) */
static void make_ops(Ops* o, int64_t T, int64_t N, int64_t K, int m, int stacked, uint32_t ydt) {
    int i;
    memset(o, 0, sizeof *o);
    o->x = amalloc((size_t)(T * K * 2));
    o->rec = amalloc((size_t)(N / 16 * ktqi_row_words(K, m) * 4));
    o->suh = amalloc((size_t)K * 2); o->suh1 = amalloc((size_t)K * 2); o->svh = amalloc((size_t)N * 2);
    o->y = amalloc((size_t)(T * N * 4));
    for (i = 0; i < 6; ++i) { o->t[i].rank = 2; o->t[i].stride[1] = 1; }
    o->t[0].data = o->x; o->t[0].dtype = RAD_BF16; o->t[0].shape[0] = T; o->t[0].shape[1] = K; o->t[0].stride[0] = K;
    o->t[1].data = o->rec; o->t[1].dtype = KTQI_DT_TILES; o->t[1].shape[0] = N / 16; o->t[1].shape[1] = ktqi_row_words(K, m);
    o->t[1].stride[0] = ktqi_row_words(K, m);
    o->t[2].data = o->suh; o->t[2].dtype = RAD_F16; o->t[2].shape[0] = 1; o->t[2].shape[1] = K; o->t[2].stride[0] = K;
    o->t[3].data = o->svh; o->t[3].dtype = RAD_F16; o->t[3].shape[0] = N; o->t[3].shape[1] = 1; o->t[3].stride[0] = 1;
    o->t[4] = o->t[2]; o->t[4].data = stacked ? o->suh1 : 0;
    o->t[5].data = o->y; o->t[5].dtype = ydt; o->t[5].shape[0] = T; o->t[5].shape[1] = N; o->t[5].stride[0] = N;
}
static void free_ops(Ops* o) { free(o->x); free(o->rec); free(o->suh); free(o->suh1); free(o->svh); free(o->y); free(o->scratch); }

/* One launch through row `row`: declared rows Md, real rows T. The scratch is the hook's answer at Md (or `sb`). */
static int run(const RadKernelInfo* row, int64_t Md, int64_t T, int64_t N, int64_t K, const char* rate, int m,
               const char* cb, const char* act, int stacked, uint32_t ydt, int64_t sb, Ops* o) {
    RadArgs a;
    int64_t need;
    make_ops(o, T, N, K, m, stacked, ydt);
    memset(&a, 0, sizeof a);
    a.p = params(Md, N, K, rate, cb, act);
    a.n_p = 6;
    need = row->scratch(&a);
    if (sb < 0) sb = need;
    if (sb < 0) return (int)RAD_E_SCRATCH - 1000;   /* the hook refused (declare-time) */
    o->scratch = amalloc((size_t)sb);
    a.t = o->t; a.n_t = 6; a.scratch = o->scratch; a.scratch_bytes = sb; a.world_size = 1;
    reset_calls();
    return row->launch(&a, 0);
}

static const RadKernelInfo* row_named(const char* name) {
    int i;
    for (i = 0; i < rad_kernel_count(); ++i) if (!strcmp(rad_kernel_at(i)->name, name)) return rad_kernel_at(i);
    return 0;
}

static void test_dispatch(void) {
    const RadKernelInfo* rf = row_named("ktqi_gemm_nt");
    const RadKernelInfo* ra = row_named("ktqi_gemm_nt_a8");
    Ops o;
    int rc, s, bad = 0, n = 0;
    char msg[160];
    check(rf && ra, "G: both rows present");
    if (!rf || !ra) return;
    check(rf->launch == ra->launch && rf->layout == ra->layout && rf->relayout == ra->relayout &&
          rf->unrelayout == ra->unrelayout, "G: one launch and one stored form for both rows");
    /* f16: T2 at 2048 rows (raw set), nt_pass at 511 */
    rc = run(rf, 2048, 2048, 5120, 17408, "4", 64, "mad", "f16", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_nt[3] == 1 && n_actq == 0 && last_nt.g.raw != 0, "G: f16 at 2048 rows: the f16 kernel with T2's chunk");
    free_ops(&o);
    rc = run(rf, 2048, 511, 5120, 17408, "4", 64, "mad", "f16", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_nt[3] == 1 && last_nt.g.raw == 0, "G: f16 at 511 rows: nt_pass");
    free_ops(&o);
    /* a8g128, every trunk shape, declared 4096: real rows 1 / 128 the f16 kernel, 129 / 130 / 255 / 512 / 2048 / 4096 the A8 path */
    for (s = 0; s < N_TRUNK; ++s) {
        const Shape* sh = &TRUNK[s];
        const int64_t Ts[] = { 1, 128, 129, 130, 255, 512, 2048, 4096 };
        const int n_ts = (int)(sizeof Ts / sizeof Ts[0]);
        int i;
        for (i = 0; i < n_ts; ++i, ++n) {
            const int64_t T = Ts[i];
            KtqiA8Plan p;
            int ok;
            rc = run(ra, 4096, T, sh->N, sh->K, "2.5", 40, "mad", "a8g128", sh->stacked, i % 3 == 0 ? RAD_F32 : i % 3 == 1 ? RAD_F16 : RAD_BF16, -1, &o);
            ktqi_a8_plan(T, sh->N, sh->K, sh->stacked, 128, KTQI_A8_CHUNK_BYTES, KTQI_A8_MIN_ROWS, &p);
            if (T < KTQI_A8_MIN_ROWS) {
                ok = rc == RAD_OK && n_nt[3] == 1 && n_actq == 0 && n_wdec == 0 && n_gemm == 0 && last_nt.g.raw == 0 &&
                     last_nt.g.T == T && last_nt.m == 40;
            } else {
                const KtqiA8Args* q = &last_actq;
                const char* base = (const char*)o.scratch;
                ok = rc == RAD_OK && n_nt[3] == 0 && n_actq == 1 && n_wdec == n_gemm &&
                     n_wdec == (int)((sh->N + p.chunk - 1) / p.chunk);
                ok = ok && q->M == T && q->N == sh->N && q->K == sh->K && q->m == 40 && q->group == 128 &&
                     q->mats == (sh->stacked ? 2 : 1) && (q->suh1 != 0) == sh->stacked && q->x_bf16 == 1 &&
                     q->y_dt == (i % 3 == 0 ? 1 : i % 3 == 1 ? 2 : 0) && q->x == o.x && q->y == o.y && q->codes == o.rec &&
                     q->svh == o.svh && (const char*)q->aq == base + p.aq_off && (const char*)q->sa == base + p.sa_off &&
                     (const char*)q->wq == base + p.w_off && q->x_pitch == sh->K && q->y_pitch == sh->N;
                if (ok) {
                    int c;
                    int64_t c0 = 0;
                    for (c = 0; c < n_wdec && c < 64; ++c) {
                        ok = ok && wdec_log[c].c0 == c0 && gemm_log[c].c0 == c0 && wdec_log[c].nc == gemm_log[c].nc &&
                             wdec_log[c].nc == (sh->N - c0 < p.chunk ? sh->N - c0 : p.chunk);
                        c0 += wdec_log[c].nc;
                    }
                    ok = ok && c0 == sh->N;
                }
            }
            if (!ok) {
                snprintf(msg, sizeof msg, "G a8g128 %s T %lld (declared 4096): rc %d nt %d actq %d wdec %d gemm %d", sh->name,
                         (long long)T, rc, n_nt[3], n_actq, n_wdec, n_gemm);
                check(0, msg);
                ++bad;
            }
            free_ops(&o);
        }
    }
    check(bad == 0, "G: a8g128 dispatch at every trunk shape");
    /* a8t: the group is K; a8g1024 on gate_up */
    rc = run(ra, 2048, 2048, 5120, 17408, "3", 48, "mad", "a8t", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_actq == 1 && last_actq.group == 17408, "G: a8t: one scale a row (group K)");
    free_ops(&o);
    rc = run(ra, 2048, 2048, 34816, 5120, "3", 48, "mad", "a8g1024", 1, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_actq == 1 && last_actq.group == 1024 && last_actq.mats == 2, "G: a8g1024 stacked");
    free_ops(&o);
    /* several chunks (the budget knob): down's plane in 4 MB chunks = 240 columns -> 128-column chunks... */
    ktqi_test_pin(KTQI_PIN_A8_CHUNK_MB, 3);   /* 3 MB / 5120 B a column = 614 -> 512 columns a chunk */
    rc = run(ra, 1024, 1024, 5120, 5120, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_wdec == 10 && n_gemm == 10 && wdec_log[9].c0 == 4608 && wdec_log[9].nc == 512,
          "G: a 3 MB chunk budget: 10 chunks of 512 columns");
    free_ops(&o);
    rc = run(ra, 1024, 1024, 5120 + 128 * 3, 5120, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_wdec == 11 && wdec_log[10].c0 == 5120 && wdec_log[10].nc == 384, "G: a ragged last chunk");
    free_ops(&o);
    ktqi_test_pin(KTQI_PIN_A8_CHUNK_MB, 0);
    /* the threshold knob: A8 from 16 rows (the bench's M 16-511 sweep) */
    ktqi_test_pin(KTQI_PIN_A8_MIN_ROWS, 16);
    rc = run(ra, 256, 16, 6144, 5120, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_actq == 1 && n_gemm == 1, "G: pin A8_MIN_ROWS 16: A8 at 16 rows");
    free_ops(&o);
    rc = run(ra, 256, 15, 6144, 5120, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_actq == 0 && n_nt[3] == 1, "G: pin A8_MIN_ROWS 16: f16 at 15 rows");
    free_ops(&o);
    ktqi_test_pin(KTQI_PIN_A8_MIN_ROWS, 0);
    /* R16 + a8g128 above KTQI_A8_MIN_ROWS: fits in 1 launch when scratch holds region_bytes(T, K),
     * and row-slices cleanly into <= (KTQI_A8_MIN_ROWS - 1) chunks when scratch is smaller. */
    {
        struct { int64_t T, N, K; int want_multi; } r16_cases[] = {
            { 129,  512,  5120, 0 },
            { 300,  512,  5120, 1 },
            { 3072, 5120, 17408, 1 },
        };
        for (int ti = 0; ti < 3; ++ti) {
            const int64_t T = r16_cases[ti].T, N = r16_cases[ti].N, K = r16_cases[ti].K;
            Ops or16;
            RadArgs a;
            make_ops(&or16, T, N, K, 64, 0, RAD_F32);
            or16.t[1].dtype = KTQI_DT_TILES_R16;
            memset(&a, 0, sizeof a);
            a.p = params(T, N, K, "4", "mad", "a8g128");
            a.n_p = 6;
            a.scratch_bytes = ra->scratch(&a);
            or16.scratch = amalloc((size_t)a.scratch_bytes);
            a.t = or16.t; a.n_t = 6; a.scratch = or16.scratch; a.world_size = 1;
            reset_calls();
            rc = ra->launch(&a, 0);
            const int64_t reg = (T * 2 * K * 2 + 255) / 256 * 256;
            const int expect_slices = a.scratch_bytes < reg
                ? (int)((T + (KTQI_A8_MIN_ROWS - 1) - 1) / (KTQI_A8_MIN_ROWS - 1))
                : 1;
            check(rc == RAD_OK && n_actq == 0 && n_nt[3] == expect_slices && last_nt.r16 == 1 &&
                  (!r16_cases[ti].want_multi || n_nt[3] > 1),
                  "G: R16 + a8g128 at T >= 129 row-slices nt_pass cleanly");
            free_ops(&or16);
        }
        /* Tight chunk budget (1 MB) on head-sized N at T = 256 forces slicing without RAD_E_SCRATCH */
        ktqi_test_pin(KTQI_PIN_A8_CHUNK_MB, 1);
        {
            const int64_t T = 256, N = 248320, K = 5120;
            Ops or16;
            RadArgs a;
            make_ops(&or16, T, N, K, 64, 0, RAD_F32);
            or16.t[1].dtype = KTQI_DT_TILES_R16;
            memset(&a, 0, sizeof a);
            a.p = params(T, N, K, "4", "mad", "a8g128");
            a.n_p = 6;
            a.scratch_bytes = ra->scratch(&a);
            or16.scratch = amalloc((size_t)a.scratch_bytes);
            a.t = or16.t; a.n_t = 6; a.scratch = or16.scratch; a.world_size = 1;
            reset_calls();
            rc = ra->launch(&a, 0);
            check(rc == RAD_OK && n_actq == 0 && n_nt[3] == 2 && last_nt.r16 == 1,
                  "G: R16 + a8g128 with 1 MB chunk pin at T = 256 row-slices cleanly");
            free_ops(&or16);
        }
        ktqi_test_pin(KTQI_PIN_A8_CHUNK_MB, 0);
    }
    printf("G dispatch: %d trunk launches (9 shapes x real rows 1 / 128 / 129 / 130 / 255 / 512 / 2048 / 4096, declared 4096), %d "
           "wrong; a8t, a8g1024, multi-chunk, threshold knob, R16 slicing\n", n, bad);
}

/* the engine's constraint match, for the rows' lists (RAD_C_IN: the value one of the space-separated words) */
static int in_set(const char* set, const char* v) {
    const size_t n = strlen(v);
    const char* p = set;
    while (*p) {
        const char* e = strchr(p, ' ');
        const size_t l = e ? (size_t)(e - p) : strlen(p);
        if (l == n && !strncmp(p, v, n)) return 1;
        p += l + (e ? 1 : 0);
    }
    return 0;
}
static int row_takes(const RadKernelInfo* r, const char* cb, const char* act) {
    int i;
    for (i = 0; i < r->n_constraints; ++i) {
        const RadConstraint* c = &r->constraints[i];
        if (c->op != RAD_C_IN) continue;
        if (!strcmp(c->key, "codebook") && !in_set(c->sval, cb)) return 0;
        if (!strcmp(c->key, "act") && !in_set(c->sval, act)) return 0;
    }
    return 1;
}

static void test_refusals(void) {
    const RadKernelInfo* rf = row_named("ktqi_gemm_nt");
    const RadKernelInfo* ra = row_named("ktqi_gemm_nt_a8");
    static const char* const bad_act[] = { "a8g0128", "A8T", "a8g64", "a8g100", "a8", "a8g", "a8t ", "a8g128x", "f32", "" };
    static const char* const good_act[] = { "f16", "a8t", "a8g128", "a8g256", "a8g512", "a8g1024" };
    const int n0 = CHECKS;
    Ops o;
    int i, rc;
    KtqAct am;
    if (!rf || !ra) return;
    for (i = 0; i < (int)(sizeof bad_act / sizeof bad_act[0]); ++i) {
        char msg[64];
        snprintf(msg, sizeof msg, "H: act '%s' refused by the parse", bad_act[i]);
        check(ktq_act_parse(bad_act[i], &am) != 0, msg);
    }
    for (i = 0; i < (int)(sizeof good_act / sizeof good_act[0]); ++i) {
        const int f = !strcmp(good_act[i], "f16");
        char msg[96];
        snprintf(msg, sizeof msg, "H: act %s: taken by %s (mad)", good_act[i], f ? "the f16 row" : "the A8 row");
        check(ktq_act_parse(good_act[i], &am) == 0 && row_takes(rf, "mad", good_act[i]) == f && row_takes(ra, "mad", good_act[i]) == !f, msg);
    }
    check(!row_takes(rf, "mad", "a8g2048") && !row_takes(ra, "mad", "a8g2048"), "H: a8g2048 (parses) has no row");
    /* a codebook other than mad: no dense or A8 row takes it */
    check(!row_takes(rf, "other", "f16") && !row_takes(ra, "other", "a8g128") && !row_takes(ra, "other", "a8t") &&
          row_takes(rf, "mad", "f16"),
          "H: no dense / A8 row takes a codebook other than mad");
    /* A8 on a codebook other than mad: refused by the scratch hook (declare) and at launch (the parse names no codebook) */
    rc = run(ra, 2048, 2048, 5120, 5120, "4", 64, "other", "a8g128", 0, RAD_BF16, 1 << 20, &o);
    check(rc == RAD_E_DTYPE && n_actq + n_nt[3] == 0, "H: A8 on a codebook other than mad refused at launch");
    free_ops(&o);
    {
        RadArgs a;
        memset(&a, 0, sizeof a);
        a.p = params(2048, 5120, 5120, "4", "other", "a8g128");
        a.n_p = 6;
        check(ra->scratch(&a) < 0, "H: A8 on a codebook other than mad refused by the scratch hook");
        a.p = params(2048, 5120, 1536, "4", "mad", "a8g1024");
        check(ra->scratch(&a) < 0, "H: a8g1024 with K 1536 refused by the scratch hook");
    }
    rc = run(ra, 2048, 600, 5120, 1536, "4", 64, "mad", "a8g1024", 0, RAD_BF16, 64 << 20, &o);
    check(rc == RAD_E_SHAPE && n_actq == 0, "H: a8g1024 with K 1536 refused at launch");
    free_ops(&o);
    /* more real rows than the scratch was sized for: refused, never a silent f16 (4096 rows in a band sized at 1024 for
     * both halves' planes) */
    rc = run(ra, 1024, 4096, 5120, 5120, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_E_SCRATCH && n_actq + n_nt[3] == 0, "H: rows past the scratch's refused");
    free_ops(&o);
    /* a declared band under the threshold has no A8 arena; a launch of the threshold's rows in it is refused */
    rc = run(ra, KTQI_A8_MIN_ROWS - 1, KTQI_A8_MIN_ROWS, 5120, 5120, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_E_SCRATCH, "H: the A8 threshold's rows in a band declared one row under it refused");
    free_ops(&o);
    /* the stacked seam with N % 256 */
    rc = run(ra, 2048, 2048, 384, 5120, "4", 64, "mad", "a8g128", 1, RAD_BF16, -1, &o);
    check(rc == RAD_E_SHAPE && n_actq == 0, "H: suh.1 with N % 256 refused");
    free_ops(&o);
    /* encodings the import must refuse (the layout hooks read them through ktqi_encoding_read) */
    {
        RadEncoding e;
        ktqi_encoding_make(40, KTQI_CB_MAD, 0, 256, 256, &e);
        check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_OK, "H: a good encoding reads");
        rad_enc_copy_str(e.transform, "mad/h128/k2.3");
        check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_E_FORMAT, "H: rate 2.3 refused");
        rad_enc_copy_str(e.transform, "mad/h64/k2.5");
        check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_E_FORMAT, "H: h64 refused");
        rad_enc_copy_str(e.transform, "other/h128/k2.5");
        check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_E_FORMAT, "H: a codebook other than mad refused");
        rad_enc_copy_str(e.transform, "other/h128/k4/r16");
        check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_E_FORMAT, "H: a codebook other than mad refused with the r16 suffix");
        rad_enc_copy_str(e.transform, "mad/h128/k2.5");
        check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_OK, "H: a mad encoding reads");
        rad_enc_copy_str(e.transform, "mad/h128/k2.25");
        check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_E_FORMAT, "H: a rate that disagrees with the record's width refused");
        {   /* version 3: the R16 row order */
            int r16 = -1, mm = 0;
            check(ktqi_encoding_make_r16(64, KTQI_CB_MAD, 0, 248320, 5120, &e) == RAD_OK &&
                  !strcmp(e.transform, "mad/h128/k4/r16"), "H: an R16 encoding is made (transform .../r16)");
            check(ktqi_encoding_read_r16(&e, &mm, 0, 0, 0, 0, &r16) == RAD_OK && r16 == 1 && mm == 64, "H: an R16 encoding reads, r16 1");
            check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_OK, "H: ktqi_encoding_read takes an R16 encoding too");
            check(ktqi_encoding_make_r16(64, KTQI_CB_MAD, 0, 248320 - 16, 5120, &e) == RAD_E_INVAL, "H: R16 with rows not in 128s refused");
            check(ktqi_encoding_make_r16(64, KTQI_CB_MAD, 1, 34816, 5120, &e) == RAD_E_INVAL, "H: R16 stacked refused");
            check(ktqi_encoding_make_r16(38, KTQI_CB_MAD, 0, 256, 256, &e) == RAD_OK && ktqi_encoding_read_r16(&e, 0, 0, 0, 0, 0, &r16) == RAD_OK &&
                  r16 == 1, "H: R16 at K2.375 (the longest transform) fits");
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, 256, 256, &e);
            check(ktqi_encoding_read_r16(&e, 0, 0, 0, 0, 0, &r16) == RAD_OK && r16 == 0, "H: a natural encoding reads r16 0");
            strcpy(e.transform, "mad/h128/k4/r8");
            check(ktqi_encoding_read(&e, 0, 0, 0, 0, 0) == RAD_E_FORMAT, "H: an unknown row order refused");
            {   /* the closed form is a permutation of 0 .. N - 1 */
                static unsigned char seen[248320];
                int okp = 1;
                memset(seen, 0, sizeof seen);
                for (int64_t s = 0; s < 248320; ++s) { const int64_t v = ktqi_r16_row(s, 248320); if (v < 0 || v >= 248320 || seen[v]++) okp = 0; }
                check(okp && ktqi_r16_row(16, 248320) == 31040 && ktqi_r16_row(128, 248320) == 16, "H: ktqi_r16_row is a permutation (16 -> 31040, 128 -> 16)");
            }
        }
    }
    printf("H refusals: %d checks\n", CHECKS - n0);
}

/* ================================================================ L: AQ (ktqi_abi.h version 3) */
/* The dense op given aq + aq_plane / aq_planes takes the A8 path without its own actq, the GEMM pointed at its planes in
 * the producer's packed rows; without aq_planes it is as before; below 512 rows or on another group with aq it refuses
 * (`a` may be stale). ktqi_actq checks its operands, its pre stages' too, and hands the device its rows. */
static void test_aq(void) {
    const RadKernelInfo* ra = row_named("ktqi_gemm_nt_a8");
    const RadKernelInfo* rq = row_named("ktqi_actq");
    int bad = 0, n = 0;
    check(ra && rq, "L: rows ktqi_gemm_nt_a8 and ktqi_actq");
    if (!ra || !rq) return;
    {   /* gate_up (stacked) on planes 1, 2 of 3, K 5120, 2048 rows */
        const int64_t T = 2048, N = 34816, K = 5120, np = 3, rb = ktqi_aq_row_bytes(K, (int)np);
        Ops o;
        RadParam pp[8];
        RadTensor t7[7];
        RadArgs a;
        void* aq = amalloc((size_t)(T * rb));
        make_ops(&o, T, N, K, 64, 1, RAD_BF16);
        memcpy(pp, params(2048, N, K, "4", "mad", "a8g128"), 6 * sizeof(RadParam));
        pp[6] = (RadParam)RAD_INT("aq_plane", 1);
        pp[7] = (RadParam)RAD_INT("aq_planes", np);
        memcpy(t7, o.t, 6 * sizeof(RadTensor));
        memset(&t7[6], 0, sizeof t7[6]);
        t7[6].data = aq; t7[6].dtype = RAD_U8; t7[6].rank = 2; t7[6].shape[0] = T; t7[6].shape[1] = rb; t7[6].stride[0] = rb;
        t7[6].stride[1] = 1;
        memset(&a, 0, sizeof a);
        a.p = pp; a.n_p = 8; a.t = t7; a.n_t = 7; a.world_size = 1;
        a.scratch_bytes = ra->scratch(&a);
        o.scratch = amalloc((size_t)a.scratch_bytes); a.scratch = o.scratch;
        reset_calls(); n_aq = 0;
        bad += ra->launch(&a, 0) != RAD_OK;
        bad += n_actq != 0 || n_gemm < 1;
        bad += (char*)gemm_log[0].aq != (char*)aq + 1 * K || (char*)gemm_log[0].sa != (char*)aq + np * K + 4 * (1 * (K / 128));
        bad += gemm_log[0].a_ld != rb || gemm_log[0].a_ms != K || gemm_log[0].sa_ld != rb / 4 || gemm_log[0].sa_ms != K / 128;
        ++n;
        /* the rows at a pitch outside 16 (8 mod 16): the tile's 16-byte loads cannot take them, refused, nothing launched */
        t7[6].stride[0] = rb + 8; reset_calls();
        bad += ra->launch(&a, 0) != RAD_E_SHAPE || n_actq != 0 || n_gemm != 0 || n_nt[3] != 0; ++n;
        t7[6].stride[0] = rb;
        /* aq_planes 2 cannot hold planes 1, 2: refused */
        pp[7] = (RadParam)RAD_INT("aq_planes", 2);
        bad += ra->launch(&a, 0) == RAD_OK; ++n;
        /* no aq_planes: aq is not read, the op quantises itself */
        a.n_p = 6; reset_calls();
        bad += ra->launch(&a, 0) != RAD_OK || n_actq != 1 || gemm_log[0].a_ld != 0; ++n;
        /* below the A8 threshold (128), aq given: refused; at threshold (129): accepted */
        a.n_p = 8; pp[7] = (RadParam)RAD_INT("aq_planes", np);
        t7[0].shape[0] = KTQI_A8_MIN_ROWS; t7[5].shape[0] = KTQI_A8_MIN_ROWS; t7[6].shape[0] = KTQI_A8_MIN_ROWS;
        reset_calls();
        bad += ra->launch(&a, 0) != RAD_OK || n_actq != 0 || n_gemm < 1; ++n;
        t7[0].shape[0] = KTQI_A8_MIN_ROWS - 1; t7[5].shape[0] = KTQI_A8_MIN_ROWS - 1; t7[6].shape[0] = KTQI_A8_MIN_ROWS - 1;
        reset_calls();
        bad += ra->launch(&a, 0) != RAD_E_SHAPE || n_actq != 0 || n_gemm != 0 || n_nt[3] != 0; ++n;
        /* ... and without aq there the f16 path as before */
        t7[6].data = 0; reset_calls();
        bad += ra->launch(&a, 0) != RAD_OK || n_actq != 0 || n_gemm != 0 || n_nt[3] != 1; ++n;
        free(aq); free_ops(&o);
    }
    {   /* a8g256 with aq: refused (AQ's planes are a8g128) */
        const int64_t T = 1024, N = 5120, K = 17408, rb = ktqi_aq_row_bytes(K, 1);
        Ops o;
        RadParam pp[8];
        RadTensor t7[7];
        RadArgs a;
        void* aq = amalloc((size_t)(T * rb));
        make_ops(&o, T, N, K, 64, 0, RAD_BF16);
        memcpy(pp, params(1024, N, K, "4", "mad", "a8g256"), 6 * sizeof(RadParam));
        pp[6] = (RadParam)RAD_INT("aq_plane", 0);
        pp[7] = (RadParam)RAD_INT("aq_planes", 1);
        memcpy(t7, o.t, 6 * sizeof(RadTensor));
        memset(&t7[6], 0, sizeof t7[6]);
        t7[6].data = aq; t7[6].dtype = RAD_U8; t7[6].rank = 2; t7[6].shape[0] = T; t7[6].shape[1] = rb; t7[6].stride[0] = rb;
        memset(&a, 0, sizeof a);
        a.p = pp; a.n_p = 8; a.t = t7; a.n_t = 7; a.world_size = 1;
        a.scratch_bytes = ra->scratch(&a);
        o.scratch = amalloc((size_t)a.scratch_bytes); a.scratch = o.scratch;
        bad += ra->launch(&a, 0) == RAD_OK; ++n;
        free(aq); free_ops(&o);
    }
    {   /* ktqi_actq: up to 6 planes of K 5120 over 2048 bf16 rows (KTQI_IFACE_VERSION 6) */
        const int64_t T = 2048, K = 5120, rb = ktqi_aq_row_bytes(K, 3), rb6 = ktqi_aq_row_bytes(K, 6);
        void* x = amalloc((size_t)(T * K * 2));
        void* sv[6];
        void* out = amalloc((size_t)(T * rb6));
        RadTensor t[KTQI_AQ_N_OPD];
        RadParam pq[7] = { RAD_INT("M", 2048), RAD_INT("K", K), RAD_INT("planes", 3), RAD_STR("pre", "none"),
                           { "eps", RAD_P_F64, 0, 0, 0, 1e-6 }, { "wadd", RAD_P_F64, 0, 0, 0, 1.0 }, RAD_INT("res", 1) };
        void* gain = amalloc((size_t)K * 4);
        void* hb = amalloc((size_t)(T * K * 2));
        void* gu = amalloc((size_t)(T * 2 * K * 2));
        RadArgs a;
        int i;
        for (i = 0; i < 6; ++i) sv[i] = amalloc((size_t)K * 2);
        memset(t, 0, sizeof t);
        t[KTQI_AQ_X].data = x; t[KTQI_AQ_X].dtype = RAD_BF16; t[KTQI_AQ_X].rank = 2;
        t[KTQI_AQ_X].shape[0] = T; t[KTQI_AQ_X].shape[1] = K; t[KTQI_AQ_X].stride[0] = K; t[KTQI_AQ_X].stride[1] = 1;
        for (i = 0; i < 3; ++i) {
            t[KTQI_AQ_S0 + i].data = sv[i]; t[KTQI_AQ_S0 + i].dtype = RAD_F16; t[KTQI_AQ_S0 + i].rank = 2;
            t[KTQI_AQ_S0 + i].shape[0] = 1; t[KTQI_AQ_S0 + i].shape[1] = K;
            t[KTQI_AQ_S0 + i].stride[0] = K; t[KTQI_AQ_S0 + i].stride[1] = 1;
        }
        t[KTQI_AQ_OUT].data = out; t[KTQI_AQ_OUT].dtype = RAD_U8; t[KTQI_AQ_OUT].rank = 2;
        t[KTQI_AQ_OUT].shape[0] = T; t[KTQI_AQ_OUT].shape[1] = rb; t[KTQI_AQ_OUT].stride[0] = rb; t[KTQI_AQ_OUT].stride[1] = 1;
        memset(&a, 0, sizeof a);
        a.p = pq; a.n_p = 3; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
        n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.planes != 3 || last_aq.out_ld != rb || last_aq.M != T ||
               last_aq.K != K || last_aq.s[2] != sv[2] || !last_aq.x_bf16; ++n;
        t[KTQI_AQ_S0 + 2].data = 0;   /* a missing third scale vector: refused */
        bad += rq->launch(&a, 0) == RAD_OK; ++n;
        t[KTQI_AQ_S0 + 2].data = sv[2]; t[KTQI_AQ_OUT].stride[0] = rb - 4;   /* rows too short: refused */
        bad += rq->launch(&a, 0) == RAD_OK; ++n;
        t[KTQI_AQ_OUT].stride[0] = rb;
        /* version 6: 6 consumer planes (s0..s5) through */
        for (i = 3; i < 6; ++i) {
            t[KTQI_AQ_S0 + i].data = sv[i]; t[KTQI_AQ_S0 + i].dtype = RAD_F16; t[KTQI_AQ_S0 + i].rank = 2;
            t[KTQI_AQ_S0 + i].shape[0] = 1; t[KTQI_AQ_S0 + i].shape[1] = K;
            t[KTQI_AQ_S0 + i].stride[0] = K; t[KTQI_AQ_S0 + i].stride[1] = 1;
        }
        pq[2] = (RadParam)RAD_INT("planes", 6);
        t[KTQI_AQ_OUT].shape[1] = rb6; t[KTQI_AQ_OUT].stride[0] = rb6;
        n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.planes != 6 || last_aq.s[5] != sv[5]; ++n;
        pq[2] = (RadParam)RAD_INT("planes", 3);
        t[KTQI_AQ_OUT].shape[1] = rb; t[KTQI_AQ_OUT].stride[0] = rb;
        /* pre rmsnorm: the gain (f32), eps, wadd and h through; without g refused; an f16 x refused */
        a.n_t = KTQI_AQ_N_OPD;
        pq[3] = (RadParam)RAD_STR("pre", "rmsnorm"); a.n_p = 6;
        t[KTQI_AQ_G].data = gain; t[KTQI_AQ_G].dtype = RAD_F32; t[KTQI_AQ_G].rank = 1;
        t[KTQI_AQ_G].shape[0] = K; t[KTQI_AQ_G].stride[0] = 1;
        t[KTQI_AQ_H] = t[KTQI_AQ_X]; t[KTQI_AQ_H].data = hb;
        n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.pre != KTQI_AQ_PRE_RMSNORM || last_aq.g != gain ||
               !last_aq.g_f32 || last_aq.h != hb || last_aq.eps != 1e-6f || last_aq.wadd != 1.0f || last_aq.h_pitch != K; ++n;
        t[KTQI_AQ_G].data = 0;
        bad += rq->launch(&a, 0) != RAD_E_INVAL; ++n;
        t[KTQI_AQ_G].data = gain; t[KTQI_AQ_X].dtype = RAD_F16;
        bad += rq->launch(&a, 0) != RAD_E_DTYPE; ++n;
        t[KTQI_AQ_X].dtype = RAD_BF16;
        /* pre silu_mul, gelu_mul, and swiglu_clamped: x [M, 2K] wanted; [M, K] refused */
        pq[3] = (RadParam)RAD_STR("pre", "silu_mul");
        bad += rq->launch(&a, 0) != RAD_E_SHAPE; ++n;
        pq[3] = (RadParam)RAD_STR("pre", "gelu_mul");
        bad += rq->launch(&a, 0) != RAD_E_SHAPE; ++n;
        pq[3] = (RadParam)RAD_STR("pre", "swiglu_clamped");
        bad += rq->launch(&a, 0) != RAD_E_SHAPE; ++n;
        t[KTQI_AQ_X].data = gu; t[KTQI_AQ_X].shape[1] = 2 * K; t[KTQI_AQ_X].stride[0] = 2 * K;
        pq[3] = (RadParam)RAD_STR("pre", "silu_mul"); n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.pre != KTQI_AQ_PRE_SILU_MUL || last_aq.x_pitch != 2 * K; ++n;
        pq[3] = (RadParam)RAD_STR("pre", "gelu_mul"); n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.pre != KTQI_AQ_PRE_GELU_MUL || last_aq.x_pitch != 2 * K; ++n;
        /* pre swiglu_clamped: default limit 20.0, explicit limit forwarded, non-positive/NaN refused, shape 2*K */
        pq[3] = (RadParam)RAD_STR("pre", "swiglu_clamped"); n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.pre != KTQI_AQ_PRE_SWIGLU_CLAMPED ||
               last_aq.x_pitch != 2 * K || last_aq.limit != 20.0f; ++n;
        {
            RadParam plim[5] = { RAD_INT("M", 2048), RAD_INT("K", K), RAD_INT("planes", 3),
                                 RAD_STR("pre", "swiglu_clamped"), { "limit", RAD_P_F64, 0, 0, 0, 7.5 } };
            RadArgs al = a;
            RadOpdDesc d;
            al.p = plim; al.n_p = 5;
            n_aq = 0;
            bad += rq->launch(&al, 0) != RAD_OK || n_aq != 1 || last_aq.pre != KTQI_AQ_PRE_SWIGLU_CLAMPED ||
                   last_aq.limit != 7.5f; ++n;
            plim[4].dval = 0.0;
            bad += rq->launch(&al, 0) != RAD_E_SHAPE; ++n;
            plim[4].dval = -4.0;
            bad += rq->launch(&al, 0) != RAD_E_SHAPE; ++n;
            plim[4].dval = NAN;
            bad += rq->launch(&al, 0) != RAD_E_SHAPE; ++n;
            plim[4].dval = 20.0;
            bad += rq->opd_shape(plim, 5, KTQI_AQ_X, &d) != RAD_OK || d.dtype != RAD_BF16 ||
                   d.shape[0] != 2048 || d.shape[1] != 2 * K; ++n;
            bad += rq->opd_shape(plim, 5, KTQI_AQ_X2, &d) != RAD_OK || !(d.flags & RAD_OPD_F_ABSENT); ++n;
            bad += rq->opd_shape(plim, 5, KTQI_AQ_G, &d) != RAD_OK || !(d.flags & RAD_OPD_F_ABSENT); ++n;
        }
        /* pre mul and sigmoid_mul: x2 wanted */
        t[KTQI_AQ_X].data = x; t[KTQI_AQ_X].shape[1] = K; t[KTQI_AQ_X].stride[0] = K;
        pq[3] = (RadParam)RAD_STR("pre", "mul");
        bad += rq->launch(&a, 0) != RAD_E_INVAL; ++n;
        pq[3] = (RadParam)RAD_STR("pre", "sigmoid_mul");
        bad += rq->launch(&a, 0) != RAD_E_INVAL; ++n;
        t[KTQI_AQ_X2] = t[KTQI_AQ_X]; t[KTQI_AQ_X2].data = hb; t[KTQI_AQ_H].data = 0;
        pq[3] = (RadParam)RAD_STR("pre", "mul"); n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.x2 != hb || last_aq.h != 0; ++n;
        pq[3] = (RadParam)RAD_STR("pre", "sigmoid_mul"); n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.pre != KTQI_AQ_PRE_SIGMOID_MUL || last_aq.x2 != hb; ++n;
        /* an unknown pre: refused at the schema */
        pq[3] = (RadParam)RAD_STR("pre", "gelu");
        bad += rq->launch(&a, 0) != RAD_E_SCHEMA; ++n;
        /* pre none with h: refused (nothing to store) */
        pq[3] = (RadParam)RAD_STR("pre", "none"); t[KTQI_AQ_H].data = hb;
        bad += rq->launch(&a, 0) != RAD_E_DTYPE; ++n;
        /* version 5, res = 1: pre rmsnorm with res and xo through (xo may be x, the residual stream in place; h may be
         * res); without xo, or at another pre, refused */
        pq[3] = (RadParam)RAD_STR("pre", "rmsnorm"); a.n_p = 7; t[KTQI_AQ_X2].data = 0;
        t[KTQI_AQ_RES] = t[KTQI_AQ_X]; t[KTQI_AQ_RES].data = hb; t[KTQI_AQ_XO] = t[KTQI_AQ_X];
        n_aq = 0;
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.res != hb || last_aq.xo != x || last_aq.h != hb ||
               last_aq.res_pitch != K || last_aq.xo_pitch != K || last_aq.pre != KTQI_AQ_PRE_RMSNORM; ++n;
        t[KTQI_AQ_XO].data = 0;
        bad += rq->launch(&a, 0) != RAD_E_INVAL; ++n;
        t[KTQI_AQ_XO] = t[KTQI_AQ_X]; pq[3] = (RadParam)RAD_STR("pre", "none"); t[KTQI_AQ_H].data = 0;
        bad += rq->launch(&a, 0) != RAD_E_SCHEMA; ++n;
        a.n_p = 6; n_aq = 0;   /* res absent: res / xo not read */
        bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.res != 0 || last_aq.xo != 0; ++n;
        /* version 9: sandwich norm post=1, scale=1 with w_post [K] and scalar [1] */
        {
            RadParam psw[10] = { RAD_INT("M", 2048), RAD_INT("K", K), RAD_INT("planes", 2),
                                 RAD_STR("pre", "rmsnorm"), RAD_F64("eps", 1e-5), RAD_F64("wadd", 1.0),
                                 RAD_INT("res", 1), RAD_INT("post", 1), RAD_INT("scale", 1),
                                 RAD_F64("post_eps", 1e-8) };
            uint16_t scl_v = 0x3f80;
            RadTensor tsw[KTQI_AQ_N_OPD];
            memcpy(tsw, t, sizeof tsw);
            tsw[KTQI_AQ_G].dtype = RAD_BF16; tsw[KTQI_AQ_G].data = gain;
            tsw[KTQI_AQ_RES] = tsw[KTQI_AQ_X]; tsw[KTQI_AQ_RES].data = hb;
            tsw[KTQI_AQ_XO] = tsw[KTQI_AQ_X];
            tsw[KTQI_AQ_H].data = 0;
            tsw[KTQI_AQ_WPOST] = tsw[KTQI_AQ_G]; tsw[KTQI_AQ_WPOST].data = gain;
            memset(&tsw[KTQI_AQ_SCALAR], 0, sizeof(RadTensor));
            tsw[KTQI_AQ_SCALAR].dtype = RAD_BF16; tsw[KTQI_AQ_SCALAR].rank = 1;
            tsw[KTQI_AQ_SCALAR].shape[0] = 1; tsw[KTQI_AQ_SCALAR].stride[0] = 1; tsw[KTQI_AQ_SCALAR].data = &scl_v;
            a.p = psw; a.n_p = 9; a.t = tsw; a.n_t = KTQI_AQ_N_OPD;
            n_aq = 0;
            bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.gp != gain || last_aq.scl != &scl_v ||
                   last_aq.gp_f32 != 0 || last_aq.scl_f32 != 0 || last_aq.post_eps != last_aq.eps; ++n;
            /* custom post_eps != eps (e.g. Muse Glimmer 1e-8 post-norm vs 1e-5 pre-norm) */
            a.n_p = 10; n_aq = 0;
            bad += rq->launch(&a, 0) != RAD_OK || n_aq != 1 || last_aq.eps != (float)1e-5 ||
                   last_aq.post_eps != (float)1e-8; ++n;
            /* invalid post_eps <= 0: refused */
            psw[9] = (RadParam)RAD_F64("post_eps", 0.0);
            bad += rq->launch(&a, 0) != RAD_E_SHAPE; ++n;
            psw[9] = (RadParam)RAD_F64("post_eps", 1e-8); a.n_p = 9;
            /* post=1 without w_post: refused */
            tsw[KTQI_AQ_WPOST].data = 0;
            bad += rq->launch(&a, 0) != RAD_E_INVAL; ++n;
            tsw[KTQI_AQ_WPOST].data = gain;
            /* post=1 without res=1: schema error */
            psw[6] = (RadParam)RAD_INT("res", 0);
            bad += rq->launch(&a, 0) != RAD_E_SCHEMA; ++n;
            a.p = pq; a.t = t;
        }
        free(x); free(out); free(gain); free(hb); free(gu); for (i = 0; i < 6; ++i) free(sv[i]);
    }
    {   /* layout: a suh plane through ktqi_actq's hook is stored as ktqi_dense stores it; g (operand 7) as it is */
        const int64_t N = 1024, K = 5120;
        RadEncoding e;
        RadParam pd[6], pq[3] = { RAD_INT("M", 2048), RAD_INT("K", K), RAD_INT("planes", 3) };
        RadTensor pl;
        RadLayout L0, L1;
        int sel, i;
        ktqi_encoding_make(64, KTQI_CB_MAD, 0, N, K, &e);
        memcpy(pd, params(2048, N, K, "4", "mad", "a8g128"), sizeof pd);
        sel = -1;
        for (i = 0; i < (int)e.n_planes; ++i) if (!strcmp(e.plane[i].role, "suh")) sel = i;
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_F16; pl.rank = 2; pl.shape[0] = 1; pl.shape[1] = K; pl.stride[0] = K; pl.stride[1] = 1;
        bad += ra->layout(pd, 6, KTQI_OPD_SUH, &e, &sel, &pl, 1, &L0) != RAD_OK;
        bad += rq->layout(pq, 3, KTQI_AQ_S0 + 2, &e, &sel, &pl, 1, &L1) != RAD_OK;
        bad += strcmp(L0.tag, L1.tag) != 0 || L0.dtype != L1.dtype || L0.bytes != L1.bytes || L0.align != L1.align; ++n;
        bad += rq->layout(pq, 3, KTQI_AQ_G, &e, &sel, &pl, 1, &L1) != RAD_E_UNSUPPORTED; ++n;
        pq[1] = (RadParam)RAD_INT("K", 4096);   /* a K not the weight's */
        bad += rq->layout(pq, 3, KTQI_AQ_S0, &e, &sel, &pl, 1, &L1) == RAD_OK; ++n;
    }
    check(bad == 0, "L: AQ dispatch and ktqi_actq");
    printf("L AQ: %d cases, %d wrong (the A8 path on the producer's planes, no own actq; the refusals; ktqi_actq's rows)\n", n, bad);
}

/* ================================================================ M: mad */
static void test_mad(void) {
    const RadKernelInfo* rf = row_named("ktqi_gemm_nt");
    const RadKernelInfo* ra = row_named("ktqi_gemm_nt_a8");
    const float ws = 4.0f * h2f(0x1EEE);
    const int n0 = CHECKS;
    int s, bq = 0, bv = 0, b16 = 0, b16q = 0, b8 = 0, smin = 999, smax = -1, i, rc;
    Ops o;
    char msg[160];
    check(ktqi_codebook_from_name("mad") == KTQI_CB_MAD && !strcmp(ktqi_codebook_name(KTQI_CB_MAD), "mad") &&
          ktqi_codebook_from_name("mad8") < 0 && ktqi_codebook_from_name("ma") < 0, "M: the name mad");
    for (s = 0; s < 65536; ++s) {
        /* the definition, spelled out: ((s A + B) mod 2^32) & 0x3F3F3F3F, byte sum, - 126 */
        const uint32_t h = ((uint32_t)s * 0xD0474Bu + 0x2545F491u) & 0x3F3F3F3Fu;
        const int S = (int)(h & 255) + (int)(h >> 8 & 255) + (int)(h >> 16 & 255) + (int)(h >> 24), q = S - 126;
        const uint16_t v = ktqi_codebook_value((uint32_t)s, KTQI_CB_MAD);
        if (S < smin) smin = S;
        if (S > smax) smax = S;
        bq += ktqi_codebook_q((uint32_t)s, KTQI_CB_MAD) != q || (int)ktqi_mad_sum((uint32_t)s) != S;
        bv += v != f2h((float)q * ws) || ktqi_a8_wq(h2f(v)) != q;
        /* the device's closed forms (ktqi_rate.hip.h): fp16(1024 + S) - 1150 (fin16q), x the step (fin16), S + 2 (fin8) */
        {
            const double a = h2f(f2h(1024.0f + (float)S)), qd = h2f(f2h((float)(a - 1150.0)));
            b16q += qd != (double)q;
            b16 += f2h((float)(qd * (double)h2f(0x26EE))) != v;
            b8 += (int)(int8_t)(uint8_t)((S + 2) ^ 0x80) != q;
        }
    }
    check(bq == 0 && bv == 0, "M: mad's q and value = the definition, every state (value on the int8 grid, step 4 K_INV)");
    check(b16q == 0 && b16 == 0 && b8 == 0, "M: mad's closed forms (fin16q, fin16, fin8) = the oracle, every state");
    check(smin >= 0 && smax <= 252, "M: S in [0, 252] (|q| <= 126)");
    printf("M codebook: 65536 states, q %d / value %d / closed forms %d %d %d differ; S in [%d, %d]\n", bq, bv, b16q, b16, b8,
           smin, smax);
    {   /* encodings: version 4 */
        RadEncoding e;
        int cb = -1, mm = 0;
        check(ktqi_encoding_make(42, KTQI_CB_MAD, 1, 34816, 5120, &e) == RAD_OK && !strcmp(e.transform, "mad/h128/k2.625") &&
              ktqi_encoding_read(&e, &mm, &cb, 0, 0, 0) == RAD_OK && cb == KTQI_CB_MAD && mm == 42, "M: a mad encoding is made and reads");
        check(ktqi_encoding_make_r16(66, KTQI_CB_MAD, 0, 248320, 5120, &e) == RAD_OK && !strcmp(e.transform, "mad/h128/k4.125/r16"),
              "M: a mad R16 encoding");
    }
    /* rows: mad takes the f16 row and the A8 row */
    for (i = 0; i < 6; ++i) {
        static const char* const acts[] = { "f16", "a8t", "a8g128", "a8g256", "a8g512", "a8g1024" };
        snprintf(msg, sizeof msg, "M: act %s with mad: exactly one row", acts[i]);
        check(row_takes(rf, "mad", acts[i]) + row_takes(ra, "mad", acts[i]) == 1, msg);
    }
    /* dispatch: a8g128 1 .. 8 rows the byte-sum GEMV (KS past its rows), 9 .. KTQI_A8_MIN_ROWS - 1 nt_pass (mad's), from
     * KTQI_A8_MIN_ROWS the A8 path */
    {
        int bad = 0, n = 0, si;
        for (si = 0; si < N_TRUNK; ++si) {
            const Shape* sh = &TRUNK[si];
            for (i = 1; i <= 10; ++i, ++n) {
                const int64_t T = i <= 8 ? i : i == 9 ? 9 : KTQI_A8_MIN_ROWS - 1;
                int ok;
                rc = run(ra, T <= 8 ? 8 : T, T, sh->N, sh->K, "2", 32, "mad", "a8g128", sh->stacked, RAD_BF16, -1, &o);
                if (T <= 2) {   /* the GEMV by itself: T 1, and T 2 below K4 (rate 2 here: past K2 only head-sized N) */
                    const int64_t at = 2 * T * ktqi_mad_row_bytes(sh->K);
                    ok = rc == RAD_OK && n_mad == 1 && n_nt[3] == 0 && n_actq == 0 && last_mad.g.T == T && last_mad.m == 32 &&
                         last_mad.cb == KTQI_CB_MAD && last_mad.g.xr == o.scratch &&
                         (last_mad.ksn == 1 ? last_mad.part == 0 : (const char*)last_mad.part == (const char*)o.scratch + at);
                } else {
                    ok = rc == RAD_OK && n_mad == 0 && n_nt[3] == 1 && n_actq == 0 && last_nt.g.T == T;
                }
                if (!ok) {
                    snprintf(msg, sizeof msg, "M dispatch %s T %lld: rc %d mad %d nt %d", sh->name, (long long)T, rc, n_mad, n_nt[3]);
                    check(0, msg);
                    ++bad;
                }
                free_ops(&o);
            }
        }
        check(bad == 0, "M: mad a8g128 dispatch (GEMV at 1 / 2 rows below K4, nt_pass at 3 .. A8_MIN_ROWS - 1) at every trunk shape");
        printf("M dispatch: %d launches, %d wrong\n", n, bad);
    }
    rc = run(ra, 4096, 2048, 34816, 5120, "2.625", 42, "mad", "a8g128", 1, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_actq == 1 && n_gemm == 1 && gemm_log[0].cb == KTQI_CB_MAD && n_mad == 0, "M: 2048 rows the A8 path, cb mad");
    free_ops(&o);
    rc = run(ra, 8, 1, 5120, 17408, "2.625", 42, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 0 && n_nt[3] == 1, "M: K2.625 trunk shape, 1 row, no producer's rows: nt_pass");
    free_ops(&o);
    rc = run(ra, 8, 2, 248320, 5120, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 0 && n_nt[3] == 1, "M: the head at K4, 2 rows: nt_pass (2 rows below K4 only)");
    free_ops(&o);
    rc = run(ra, 8, 1, 248320, 5120, "4.125", 66, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 1 && n_nt[3] == 0, "M: the head at K4.125, 1 row: the GEMV (a head-sized N)");
    free_ops(&o);
    ktqi_test_pin(KTQI_PIN_MAD_GEMV_T, 8);
    rc = run(ra, 8, 8, 5120, 17408, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 1 && n_nt[3] == 0, "M: pin MAD_GEMV_T 8: the GEMV at 8 rows");
    free_ops(&o);
    ktqi_test_pin(KTQI_PIN_MAD_GEMV_T, 0);
    rc = run(ra, 8, 1, 5120, 17408, "4", 64, "mad", "a8g256", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 0 && n_nt[3] == 1, "M: a8g256 at 1 row: nt_pass (the GEMV is a8g128's)");
    free_ops(&o);
    rc = run(rf, 8, 1, 5120, 17408, "4", 64, "mad", "f16", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 0 && n_nt[3] == 1, "M: f16 at 1 row: nt_pass");
    free_ops(&o);
    ktqi_test_pin(KTQI_PIN_MAD_GEMV_OFF, 1);
    rc = run(ra, 8, 1, 5120, 17408, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 0 && n_nt[3] == 1, "M: pin MAD_GEMV_OFF: nt_pass");
    free_ops(&o);
    ktqi_test_pin(KTQI_PIN_MAD_GEMV_OFF, 0);
    /* a scratch too small for the GEMV's rows: nt_pass (its region fits), never a write past the scratch */
    rc = run(ra, 1, 1, 5120, 17408, "4", 64, "mad", "a8g128", 0, RAD_BF16, 1 * 2 * 17408 * 2, &o);
    check(rc == RAD_OK && n_mad == 0 && n_nt[3] == 1, "M: no room for the GEMV's rows: nt_pass");
    free_ops(&o);
    rc = run(ra, 4096, 2048, 5120, 17408, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 0 && gemm_log[0].cb == KTQI_CB_MAD, "M: mad unchanged (A8 path, cb mad)");
    free_ops(&o);
    rc = run(ra, 8, 1, 5120, 17408, "4", 64, "mad", "a8g128", 0, RAD_BF16, -1, &o);
    check(rc == RAD_OK && n_mad == 0 && n_nt[3] == 1, "M: mad K4 at 1 row, trunk N: nt_pass (the GEMV is off past K2 at trunk N)");
    free_ops(&o);
    printf("M mad: %d checks\n", CHECKS - n0);
}

/* rows.c's row flags (the registration table is compiled in, row_named reads it too): the dense rows and the three
 * device MoE rows are concurrent while the token-table gathers and every host reference row
 * stay ordered. The MoE kernels' audit: writes only to operand ranges and the op's scratch, no atomics, no
 * __device__ state, nothing kept between launches (rows.c's rad_kernel_concurrent comment). */
extern int rad_kernel_concurrent(int i);   /* rows.c; the ABI holds only the table typedefs */
extern int rad_kernel_reference(int i);
extern int rad_kernel_chain(int i);
static void test_row_flags(void) {
    const int n0 = CHECKS;
    int i, u = -1, d = -1, up = -1, u4 = -1, d4 = -1, dg = -1;
    const int n = rad_kernel_count();
    check(n == 21, "rows.c: the table's count");
    for (i = 0; i < n; ++i) {
        const int ok = rad_kernel_concurrent(i);
        const int ch = rad_kernel_chain(i);
        const RadKernelInfo* ki = rad_kernel_at(i);
        const char* name = ki->name;
        if (i < 5) check(ok, "the dense rows are concurrent");
        if (!strncmp(name, "embed_", 6) || !strncmp(name, "ref_", 4) ||
            !strncmp(name, "host_embed_", 11))
            check(!ok, "the gathers and the host references stay ordered");
        check(!(ok && rad_kernel_reference(i)), "no row is both concurrent and a host reference");
        if (!strcmp(name, "ktqi_moe_down_gather")) check(ch == 0, "prefill-only down_gather reports chain level 0");
        else if (ki->domain == RAD_DOMAIN_DEVICE) check(ch == 2, "device row reports chain level 2");
        else check(ch == 0, "host reference row reports chain level 0");
        if (!strcmp(name, "ktqi_moe_gate_up")) u = i;
        if (!strcmp(name, "ktqi_moe_down")) d = i;
        if (!strcmp(name, "ktqi_moe_up")) up = i;
        if (!strcmp(name, "ktqi_moe_gate_up_mod4")) u4 = i;
        if (!strcmp(name, "ktqi_moe_down_mod4")) d4 = i;
        if (!strcmp(name, "ktqi_moe_down_gather")) dg = i;
    }
    check(rad_kernel_chain(-1) == 0 && rad_kernel_chain(n) == 0, "rad_kernel_chain bounds");
    {
        extern int rad_plugin_open(void);
        const int open_rc = rad_plugin_open();
        check(open_rc == RAD_OK || open_rc == RAD_E_UNSUPPORTED,
              "rad_plugin_open returns RAD_OK or RAD_E_UNSUPPORTED");
    }
    check(u == 9 && d == 10 && up == 11 && u4 == 12 && d4 == 13 && dg == 14,
          "the device MoE rows sit at table indices 9..14");
    check(rad_kernel_concurrent(u) && rad_kernel_concurrent(d) && rad_kernel_concurrent(up) &&
              rad_kernel_concurrent(u4) && rad_kernel_concurrent(d4) && rad_kernel_concurrent(dg),
          "the device MoE rows are concurrent");
    check(!rad_kernel_concurrent(15) && !rad_kernel_concurrent(16) && !rad_kernel_concurrent(17) &&
              !rad_kernel_concurrent(18) && !rad_kernel_concurrent(19),
          "the host MoE references stay ordered");
    check(rad_kernel_reference(15) && rad_kernel_reference(16) && rad_kernel_reference(17) &&
              rad_kernel_reference(18) && rad_kernel_reference(19),
          "the host MoE rows are marked as references");
    /* chain parameter forwarding on dense and mad GEMV launches */
    {
        const RadKernelInfo* rf = row_named("ktqi_gemm_nt");
        const RadKernelInfo* ra = row_named("ktqi_gemm_nt_a8");
        Ops o;
        RadArgs a;
        RadParam ps[7];
        const RadParam* base = params(1, 256, 256, "2", "mad", "f16");
        memcpy(ps, base, 6 * sizeof ps[0]);
        ps[6] = RAD_INT("chain", 1);
        make_ops(&o, 1, 256, 256, 32, 0, RAD_BF16);
        memset(&a, 0, sizeof a);
        a.p = ps; a.n_p = 7;
        o.scratch = amalloc((size_t)rf->scratch(&a));
        a.t = o.t; a.n_t = 6; a.scratch = o.scratch; a.scratch_bytes = rf->scratch(&a); a.world_size = 1;
        reset_calls();
        check(rf->launch(&a, 0) == RAD_OK && n_nt[3] == 1 && last_nt.chain == 1,
              "N: chain=1 forwarded to ktqi_launch_nt_mad");
        ps[6] = RAD_INT("chain", 0);
        reset_calls();
        check(rf->launch(&a, 0) == RAD_OK && n_nt[3] == 1 && last_nt.chain == 0,
              "N: chain=0 forwarded to ktqi_launch_nt_mad");
        free_ops(&o);

        base = params(1, 256, 256, "2", "mad", "a8g128");
        memcpy(ps, base, 6 * sizeof ps[0]);
        ps[6] = RAD_INT("chain", 1);
        make_ops(&o, 1, 256, 256, 32, 0, RAD_BF16);
        memset(&a, 0, sizeof a);
        a.p = ps; a.n_p = 7;
        o.scratch = amalloc((size_t)ra->scratch(&a));
        a.t = o.t; a.n_t = 6; a.scratch = o.scratch; a.scratch_bytes = ra->scratch(&a); a.world_size = 1;
        reset_calls();
        check(ra->launch(&a, 0) == RAD_OK && n_mad == 1 && last_mad.chain == 1,
              "N: chain=1 forwarded to ktqi_launch_mad_gemv");
        free_ops(&o);
    }
    /* chain parameter forwarding on ktqi_actq */
    {
        const RadKernelInfo* rq = row_named("ktqi_actq");
        const int64_t T = 4, K = 256, rb = ktqi_aq_row_bytes(K, 1);
        void* x = amalloc((size_t)(T * K * 2));
        void* sv = amalloc((size_t)(K * 2));
        void* out = amalloc((size_t)(T * rb));
        RadTensor t[KTQI_AQ_N_OPD];
        RadParam pq[4] = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", 1), RAD_INT("chain", 1) };
        RadArgs a;
        memset(t, 0, sizeof t);
        t[KTQI_AQ_X].data = x; t[KTQI_AQ_X].dtype = RAD_BF16; t[KTQI_AQ_X].rank = 2;
        t[KTQI_AQ_X].shape[0] = T; t[KTQI_AQ_X].shape[1] = K; t[KTQI_AQ_X].stride[0] = K; t[KTQI_AQ_X].stride[1] = 1;
        t[KTQI_AQ_S0].data = sv; t[KTQI_AQ_S0].dtype = RAD_F16; t[KTQI_AQ_S0].rank = 2;
        t[KTQI_AQ_S0].shape[0] = 1; t[KTQI_AQ_S0].shape[1] = K; t[KTQI_AQ_S0].stride[0] = K; t[KTQI_AQ_S0].stride[1] = 1;
        t[KTQI_AQ_OUT].data = out; t[KTQI_AQ_OUT].dtype = RAD_U8; t[KTQI_AQ_OUT].rank = 2;
        t[KTQI_AQ_OUT].shape[0] = T; t[KTQI_AQ_OUT].shape[1] = rb; t[KTQI_AQ_OUT].stride[0] = rb; t[KTQI_AQ_OUT].stride[1] = 1;
        memset(&a, 0, sizeof a);
        a.p = pq; a.n_p = 4; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
        n_aq = 0;
        check(rq->launch(&a, 0) == RAD_OK && n_aq == 1 && last_aq.chain == 1,
              "N: chain=1 forwarded to ktqi_aq_actq");
        pq[3] = RAD_INT("chain", 0);
        n_aq = 0;
        check(rq->launch(&a, 0) == RAD_OK && n_aq == 1 && last_aq.chain == 0,
              "N: chain=0 forwarded to ktqi_aq_actq");
        free(x); free(sv); free(out);
    }
    /* chain parameter forwarding on ktqi_rerank */
    {
        const RadKernelInfo* rr = row_named("ktqi_rerank");
        const int64_t M = 2, R = 4, N = 256, K = 256;
        const int m = 32;
        void* x = amalloc((size_t)(M * K * 2));
        void* rec = amalloc((size_t)(N / 16 * ktqi_row_words(K, m) * 4));
        void* suh = amalloc((size_t)(K * 2));
        void* svh = amalloc((size_t)(N * 2));
        void* idx_in = amalloc((size_t)(M * R * 4));
        void* idx = amalloc((size_t)(M * R * 4));
        void* val = amalloc((size_t)(M * R * 4));
        RadTensor t[KTQI_RR_PAIRS];
        RadParam pr[8] = {
            RAD_INT("M", M), RAD_INT("R", R), RAD_INT("N", N), RAD_INT("K", K),
            RAD_STR("rate", "2"), RAD_STR("codebook", "mad"), RAD_INT("vocab_off", 0), RAD_INT("chain", 1),
        };
        RadArgs a;
        memset(t, 0, sizeof t);
        t[KTQI_RR_X].data = x; t[KTQI_RR_X].dtype = RAD_BF16; t[KTQI_RR_X].rank = 2;
        t[KTQI_RR_X].shape[0] = M; t[KTQI_RR_X].shape[1] = K; t[KTQI_RR_X].stride[0] = K; t[KTQI_RR_X].stride[1] = 1;
        t[KTQI_RR_RECORD].data = rec; t[KTQI_RR_RECORD].dtype = KTQI_DT_TILES; t[KTQI_RR_RECORD].rank = 2;
        t[KTQI_RR_RECORD].shape[0] = N / 16; t[KTQI_RR_RECORD].shape[1] = ktqi_row_words(K, m);
        t[KTQI_RR_RECORD].stride[0] = ktqi_row_words(K, m); t[KTQI_RR_RECORD].stride[1] = 1;
        t[KTQI_RR_SUH].data = suh; t[KTQI_RR_SUH].dtype = RAD_F16; t[KTQI_RR_SUH].rank = 1;
        t[KTQI_RR_SUH].shape[0] = K; t[KTQI_RR_SUH].stride[0] = 1;
        t[KTQI_RR_SVH].data = svh; t[KTQI_RR_SVH].dtype = RAD_F16; t[KTQI_RR_SVH].rank = 1;
        t[KTQI_RR_SVH].shape[0] = N; t[KTQI_RR_SVH].stride[0] = 1;
        t[KTQI_RR_IDX_IN].data = idx_in; t[KTQI_RR_IDX_IN].dtype = RAD_I32; t[KTQI_RR_IDX_IN].rank = 2;
        t[KTQI_RR_IDX_IN].shape[0] = M; t[KTQI_RR_IDX_IN].shape[1] = R; t[KTQI_RR_IDX_IN].stride[0] = R; t[KTQI_RR_IDX_IN].stride[1] = 1;
        t[KTQI_RR_IDX].data = idx; t[KTQI_RR_IDX].dtype = RAD_I32; t[KTQI_RR_IDX].rank = 2;
        t[KTQI_RR_IDX].shape[0] = M; t[KTQI_RR_IDX].shape[1] = R; t[KTQI_RR_IDX].stride[0] = R; t[KTQI_RR_IDX].stride[1] = 1;
        t[KTQI_RR_VAL].data = val; t[KTQI_RR_VAL].dtype = RAD_F32; t[KTQI_RR_VAL].rank = 2;
        t[KTQI_RR_VAL].shape[0] = M; t[KTQI_RR_VAL].shape[1] = R; t[KTQI_RR_VAL].stride[0] = R; t[KTQI_RR_VAL].stride[1] = 1;
        memset(&a, 0, sizeof a);
        a.p = pr; a.n_p = 8; a.t = t; a.n_t = KTQI_RR_PAIRS; a.world_size = 1;
        n_rr = 0;
        check(rr->launch(&a, 0) == RAD_OK && n_rr == 1 && last_rr.chain == 1,
              "N: chain=1 forwarded to ktqi_launch_rerank");
        pr[7] = RAD_INT("chain", 0);
        n_rr = 0;
        check(rr->launch(&a, 0) == RAD_OK && n_rr == 1 && last_rr.chain == 0,
              "N: chain=0 forwarded to ktqi_launch_rerank");
        free(x); free(rec); free(suh); free(svh); free(idx_in); free(idx); free(val);
    }
    /* chain parameter forwarding on ktqi_moe_{gate_up,down,up} */
    {
        const int ops[3] = { KTQI_MOE_GATE_UP, KTQI_MOE_DOWN, KTQI_MOE_UP };
        const char* names[3] = { "ktqi_moe_gate_up", "ktqi_moe_down", "ktqi_moe_up" };
        int k;
        for (k = 0; k < 3; ++k) {
            const int op = ops[k];
            const RadKernelInfo* rm = row_named(names[k]);
            const KtqiMoePos* at = ktqi_moe_positions(op);
            const int64_t M = 2, top_k = 2, T = M * top_k, E = 2, K = 128;
            const int64_t N = op == KTQI_MOE_GATE_UP ? 256 : 128;
            const int64_t y_cols = op == KTQI_MOE_GATE_UP ? N / 2 : N;
            const int m = 32;
            const int64_t rw = ktqi_row_words(K, m);
            const int tok_in = op != KTQI_MOE_DOWN;
            void* x = amalloc((size_t)((tok_in ? M : T) * K * 2));
            void* y = amalloc((size_t)(T * y_cols * 2));
            void* sorted = amalloc((size_t)(T * 4));
            void* off = amalloc((size_t)((E + 1) * 4));
            void* rec = amalloc((size_t)(E * (N / 16) * rw * 4));
            void* suh = amalloc((size_t)(E * K * 2));
            void* suh1 = amalloc((size_t)(E * K * 2));
            void* svh = amalloc((size_t)(E * N * 2));
            RadTensor t[16];
            RadParam pm[12];
            int np = 0;
            RadArgs a;
            int64_t sb;
            void* sc;
            memset(t, 0, sizeof t);
            t[at->x].data = x; t[at->x].dtype = RAD_F16; t[at->x].rank = 2;
            t[at->x].shape[0] = tok_in ? M : T; t[at->x].shape[1] = K; t[at->x].stride[0] = K; t[at->x].stride[1] = 1;
            t[at->y].data = y; t[at->y].dtype = tok_in ? RAD_F16 : RAD_BF16; t[at->y].rank = 2;
            t[at->y].shape[0] = T; t[at->y].shape[1] = y_cols; t[at->y].stride[0] = y_cols; t[at->y].stride[1] = 1;
            t[at->sorted].data = sorted; t[at->sorted].dtype = RAD_I32; t[at->sorted].rank = 1;
            t[at->sorted].shape[0] = T; t[at->sorted].stride[0] = 1;
            t[at->offset].data = off; t[at->offset].dtype = RAD_I32; t[at->offset].rank = 1;
            t[at->offset].shape[0] = E + 1; t[at->offset].stride[0] = 1;
            t[at->plane[0][KTQI_MP_RECORD]].data = rec; t[at->plane[0][KTQI_MP_RECORD]].dtype = KTQI_DT_TILES;
            t[at->plane[0][KTQI_MP_RECORD]].rank = 3; t[at->plane[0][KTQI_MP_RECORD]].shape[0] = E;
            t[at->plane[0][KTQI_MP_RECORD]].shape[1] = N / 16; t[at->plane[0][KTQI_MP_RECORD]].shape[2] = rw;
            t[at->plane[0][KTQI_MP_RECORD]].stride[0] = (N / 16) * rw; t[at->plane[0][KTQI_MP_RECORD]].stride[1] = rw;
            t[at->plane[0][KTQI_MP_RECORD]].stride[2] = 1;
            t[at->plane[0][KTQI_MP_SUH]].data = suh; t[at->plane[0][KTQI_MP_SUH]].dtype = RAD_F16;
            t[at->plane[0][KTQI_MP_SUH]].rank = 2; t[at->plane[0][KTQI_MP_SUH]].shape[0] = E;
            t[at->plane[0][KTQI_MP_SUH]].shape[1] = K; t[at->plane[0][KTQI_MP_SUH]].stride[0] = K;
            t[at->plane[0][KTQI_MP_SUH]].stride[1] = 1;
            if (at->plane[0][KTQI_MP_SUH1] >= 0) {
                t[at->plane[0][KTQI_MP_SUH1]].data = suh1; t[at->plane[0][KTQI_MP_SUH1]].dtype = RAD_F16;
                t[at->plane[0][KTQI_MP_SUH1]].rank = 2; t[at->plane[0][KTQI_MP_SUH1]].shape[0] = E;
                t[at->plane[0][KTQI_MP_SUH1]].shape[1] = K; t[at->plane[0][KTQI_MP_SUH1]].stride[0] = K;
                t[at->plane[0][KTQI_MP_SUH1]].stride[1] = 1;
            }
            t[at->plane[0][KTQI_MP_SVH]].data = svh; t[at->plane[0][KTQI_MP_SVH]].dtype = RAD_F16;
            t[at->plane[0][KTQI_MP_SVH]].rank = 2; t[at->plane[0][KTQI_MP_SVH]].shape[0] = E;
            t[at->plane[0][KTQI_MP_SVH]].shape[1] = N; t[at->plane[0][KTQI_MP_SVH]].stride[0] = N;
            t[at->plane[0][KTQI_MP_SVH]].stride[1] = 1;
            pm[np++] = RAD_INT("M", M);
            pm[np++] = RAD_INT("N", N);
            pm[np++] = RAD_INT("K", K);
            pm[np++] = RAD_INT("n_expert", E);
            pm[np++] = RAD_INT("top_k", top_k);
            pm[np++] = RAD_STR("dtype", "2");
            pm[np++] = RAD_STR("codebook", "mad");
            pm[np++] = RAD_INT("h_rot", 0);
            if (op == KTQI_MOE_GATE_UP) pm[np++] = RAD_INT("a_rot", 0);
            if (op == KTQI_MOE_UP) pm[np++] = RAD_STR("act", "relu2");
            pm[np++] = RAD_INT("chain", 1);
            memset(&a, 0, sizeof a);
            a.p = pm; a.n_p = np; a.t = t; a.n_t = at->n_opd; a.world_size = 1;
            sb = rm->scratch(&a);
            sc = amalloc((size_t)(sb > 0 ? sb : 256));
            a.scratch = sc; a.scratch_bytes = sb;
            n_moe = 0;
            check(rm->launch(&a, 0) == RAD_OK && n_moe == 1 && last_moe.chain == 1,
                  "N: chain=1 forwarded to ktqi_launch_moe_mad");
            pm[np - 1] = RAD_INT("chain", 0);
            n_moe = 0;
            check(rm->launch(&a, 0) == RAD_OK && n_moe == 1 && last_moe.chain == 0,
                  "N: chain=0 forwarded to ktqi_launch_moe_mad");
            {
                /* Pointer-array SVH (stride[0] == 0) requires 8-byte alignment, not 16-byte. */
                void* svh_ptrs_buf[8];
                void** p8 = (void**)((uintptr_t)svh_ptrs_buf % 16 == 0 ? (char*)svh_ptrs_buf + 8 : (char*)svh_ptrs_buf);
                p8[0] = svh; p8[1] = svh;
                t[at->plane[0][KTQI_MP_SVH]].data = p8;
                t[at->plane[0][KTQI_MP_SVH]].stride[0] = 0;
                n_moe = 0;
                check(rm->launch(&a, 0) == RAD_OK && n_moe == 1,
                      "N: pointer-array KTQI_MP_SVH accepts 8-byte alignment");
                t[at->plane[0][KTQI_MP_SVH]].data = (char*)p8 + 4;
                check(rm->launch(&a, 0) == RAD_E_ALIGN,
                      "N: pointer-array KTQI_MP_SVH rejects 4-byte alignment");
            }
            free(x); free(y); free(sorted); free(off); free(rec); free(suh); free(suh1); free(svh); free(sc);
        }
    }
    /* chain parameter forwarding on embed_ktqi_gather and embed_tq_gather */
    {
        const RadKernelInfo* re = row_named("embed_ktqi_gather");
        const RadKernelInfo* rt = row_named("embed_tq_gather");
        RadParam pe[1] = { RAD_INT("chain", 1) };
        RadArgs a;
        memset(&a, 0, sizeof a);
        a.p = pe; a.n_p = 1;
        n_emb_ktqi = n_emb_tq = 0;
        check(re->launch(&a, 0) == RAD_OK && n_emb_ktqi == 1 && last_emb_ktqi_chain == 1,
              "N: chain=1 passed to embed_ktqi_gather");
        check(rt->launch(&a, 0) == RAD_OK && n_emb_tq == 1 && last_emb_tq_chain == 1,
              "N: chain=1 passed to embed_tq_gather");
        pe[0] = RAD_INT("chain", 0);
        n_emb_ktqi = n_emb_tq = 0;
        check(re->launch(&a, 0) == RAD_OK && n_emb_ktqi == 1 && last_emb_ktqi_chain == 0,
              "N: chain=0 passed to embed_ktqi_gather");
        check(rt->launch(&a, 0) == RAD_OK && n_emb_tq == 1 && last_emb_tq_chain == 0,
              "N: chain=0 passed to embed_tq_gather");
    }
    printf("N row flags: %d checks\n", CHECKS - n0);
}

static void test_nt_uneven_spans(void) {
    const int n0 = CHECKS;
    const RadKernelInfo* rf = row_named("ktqi_gemm_nt");
    RadEncoding e;
    RadLayout L;
    RadTensor pl;
    int sel = KTQI_PLANE_RECORD;
    ktqi_encoding_make(64, KTQI_CB_MAD, 0, 5376, 5376, &e);
    /* TP4 uneven row span (5376 -> 1408) and col span (5376 -> 1280) */
    {
        const RadParam* p = params(1, 1408, 5376, "4", "mad", "f16");
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_U32; pl.rank = 2;
        pl.shape[0] = 1408 / 16; pl.shape[1] = ktqi_row_words(5376, 64);
        check(rf->layout(p, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L) == RAD_OK,
              "O: uneven row span 1408 of 5376 accepted");
    }
    {
        const RadParam* p = params(1, 5376, 1280, "4", "mad", "f16");
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_U32; pl.rank = 2;
        pl.shape[0] = 5376 / 16; pl.shape[1] = ktqi_row_words(1280, 64);
        check(rf->layout(p, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L) == RAD_OK,
              "O: uneven col span 1280 of 5376 accepted");
    }
    {
        RadEncoding bad_e;
        const RadParam* p = params(1, 1408, 5312, "4", "mad", "f16");
        ktqi_encoding_make(64, KTQI_CB_MAD, 0, 5312, 5312, &bad_e);
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_U32; pl.rank = 2;
        pl.shape[0] = 1408 / 16; pl.shape[1] = ktqi_row_words(5312, 64);
        check(rf->layout(p, 6, KTQI_OPD_RECORD, &bad_e, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "O: unaligned container extent 5312 refused");
    }
    printf("O uneven spans: %d checks\n", CHECKS - n0);
}

static void test_moe_width_sharded(void) {
    const int n0 = CHECKS;
    const RadKernelInfo* rgu = row_named("ktqi_moe_gate_up");
    const RadKernelInfo* rdn = row_named("ktqi_moe_down");
    const RadKernelInfo* rup = row_named("ktqi_moe_up");
    const int64_t F_all = 1536, F_rank = 768, D = 512, E = 16, K_top = 4, M = 4;
    const int m_gu = 48, m_dn = 64;
    RadEncoding enc_gu, enc_up, enc_dn, enc_bad_r, enc_bad_c;
    RadLayout L;
    RadTensor pl, pl_bk;
    int sel;
    check(rgu && rdn && rup, "P: MoE rows present");
    if (!rgu || !rdn || !rup) return;

    check(ktqi_encoding_make(m_gu, KTQI_CB_MAD, 1, 2 * F_all, D, &enc_gu) == RAD_OK, "P: make enc_gu");
    check(ktqi_encoding_make(m_gu, KTQI_CB_MAD, 0, F_all, D, &enc_up) == RAD_OK, "P: make enc_up");
    check(ktqi_encoding_make(m_dn, KTQI_CB_MAD, 0, D, F_all, &enc_dn) == RAD_OK, "P: make enc_dn");
    check(ktqi_encoding_make(m_gu, KTQI_CB_MAD, 0, 1600, D, &enc_bad_r) == RAD_OK, "P: make enc_bad_r");
    check(ktqi_encoding_make(m_dn, KTQI_CB_MAD, 0, D, 1600, &enc_bad_c) == RAD_OK, "P: make enc_bad_c");

    const RadParam p_gu[] = {
        RAD_INT("M", M), RAD_INT("N", 2 * F_rank), RAD_INT("K", D),
        RAD_INT("n_expert", E), RAD_INT("top_k", K_top),
        RAD_STR("dtype", "3"), RAD_STR("codebook", "mad"),
        RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
    };
    const RadParam p_up[] = {
        RAD_INT("M", M), RAD_INT("N", F_rank), RAD_INT("K", D),
        RAD_INT("n_expert", E), RAD_INT("top_k", K_top),
        RAD_STR("dtype", "3"), RAD_STR("codebook", "mad"),
        RAD_INT("h_rot", 1), RAD_STR("act", "relu2"),
    };
    const RadParam p_dn[] = {
        RAD_INT("M", M), RAD_INT("N", D), RAD_INT("K", F_rank),
        RAD_INT("n_expert", E), RAD_INT("top_k", K_top),
        RAD_STR("dtype", "4"), RAD_STR("codebook", "mad"),
        RAD_INT("h_rot", 1),
    };
    const int np_gu = (int)(sizeof p_gu / sizeof p_gu[0]);
    const int np_up = (int)(sizeof p_up / sizeof p_up[0]);
    const int np_dn = (int)(sizeof p_dn / sizeof p_dn[0]);

    /* Round-trip layout / relayout / unrelayout for a single plane at per-rank shape. */
    const int64_t rec_max = (2 * F_rank / 16) * ktqi_row_words(D, m_gu) * 4;
    void* src_buf = amalloc((size_t)rec_max);
    void* dst_buf = amalloc((size_t)rec_max);
    void* bk_buf  = amalloc((size_t)rec_max);
    {
        size_t i;
        uint32_t* u = (uint32_t*)src_buf;
        for (i = 0; i < (size_t)(rec_max / 4); ++i) u[i] = rnd() ^ (rnd() << 16);
    }

    /* 1. gate_up width-sharded views (N_rank = 2 * F_rank, K = D, y_cols = F_rank). */
    {
        const struct { int opd, plane; uint32_t dt; int64_t r, c; const RadEncoding* e; const char* tag; } cases[] = {
            { KTQI_GU_RECORD, KTQI_PLANE_RECORD, RAD_U32, (2 * F_rank) / 16, ktqi_row_words(D, m_gu), &enc_gu, "gu record" },
            { KTQI_GU_SUH,    KTQI_PLANE_SUH,    RAD_F16, 1,                 D,                        &enc_gu, "gu suh" },
            { KTQI_GU_SUH1,   KTQI_PLANE_SUH1,   RAD_F16, 1,                 D,                        &enc_gu, "gu suh.1" },
            { KTQI_GU_SVH,    KTQI_PLANE_SVH,    RAD_F16, 2 * F_rank,        1,                        &enc_gu, "gu svh" },
            { KTQI_GU_DN_SUH, KTQI_PLANE_SUH,    RAD_F16, 1,                 F_rank,                   &enc_dn, "gu dn_suh" },
        };
        int ci;
        for (ci = 0; ci < (int)(sizeof cases / sizeof cases[0]); ++ci) {
            const size_t pb = (size_t)(cases[ci].r * cases[ci].c * (cases[ci].dt == RAD_U32 ? 4 : 2));
            memset(&pl, 0, sizeof pl);
            pl.data = src_buf; pl.dtype = cases[ci].dt; pl.rank = 2;
            pl.shape[0] = cases[ci].r; pl.shape[1] = cases[ci].c;
            pl.stride[0] = cases[ci].c; pl.stride[1] = 1;
            sel = cases[ci].plane;
            check(rgu->layout(p_gu, np_gu, cases[ci].opd, cases[ci].e, &sel, &pl, 1, &L) == RAD_OK &&
                  L.bytes == (int64_t)pb, cases[ci].tag);
            check(rgu->relayout(p_gu, np_gu, cases[ci].opd, cases[ci].e, &sel, &pl, 1, dst_buf, L.bytes) == RAD_OK,
                  cases[ci].tag);
            pl_bk = pl;
            pl_bk.data = bk_buf;
            memset(bk_buf, 0, pb);
            check(rgu->unrelayout(p_gu, np_gu, cases[ci].opd, cases[ci].e, &sel, dst_buf, L.bytes, &pl_bk, 1) == RAD_OK &&
                  memcmp(bk_buf, src_buf, pb) == 0, cases[ci].tag);
        }
    }

    /* 2. up width-sharded views (N_rank = F_rank, K = D, y_cols = F_rank). */
    {
        const struct { int opd, plane; uint32_t dt; int64_t r, c; const RadEncoding* e; const char* tag; } cases[] = {
            { KTQI_UP_RECORD, KTQI_PLANE_RECORD, RAD_U32, F_rank / 16, ktqi_row_words(D, m_gu), &enc_up, "up record" },
            { KTQI_UP_SUH,    KTQI_PLANE_SUH,    RAD_F16, 1,           D,                        &enc_up, "up suh" },
            { KTQI_UP_SVH,    KTQI_PLANE_SVH,    RAD_F16, F_rank,      1,                        &enc_up, "up svh" },
            { KTQI_UP_DN_SUH, KTQI_PLANE_SUH,    RAD_F16, 1,           F_rank,                   &enc_dn, "up dn_suh" },
        };
        int ci;
        for (ci = 0; ci < (int)(sizeof cases / sizeof cases[0]); ++ci) {
            const size_t pb = (size_t)(cases[ci].r * cases[ci].c * (cases[ci].dt == RAD_U32 ? 4 : 2));
            memset(&pl, 0, sizeof pl);
            pl.data = src_buf; pl.dtype = cases[ci].dt; pl.rank = 2;
            pl.shape[0] = cases[ci].r; pl.shape[1] = cases[ci].c;
            pl.stride[0] = cases[ci].c; pl.stride[1] = 1;
            sel = cases[ci].plane;
            check(rup->layout(p_up, np_up, cases[ci].opd, cases[ci].e, &sel, &pl, 1, &L) == RAD_OK &&
                  L.bytes == (int64_t)pb, cases[ci].tag);
            check(rup->relayout(p_up, np_up, cases[ci].opd, cases[ci].e, &sel, &pl, 1, dst_buf, L.bytes) == RAD_OK,
                  cases[ci].tag);
            pl_bk = pl;
            pl_bk.data = bk_buf;
            memset(bk_buf, 0, pb);
            check(rup->unrelayout(p_up, np_up, cases[ci].opd, cases[ci].e, &sel, dst_buf, L.bytes, &pl_bk, 1) == RAD_OK &&
                  memcmp(bk_buf, src_buf, pb) == 0, cases[ci].tag);
        }
    }

    /* 3. down width-sharded views (N = D, K_rank = F_rank). */
    {
        const struct { int opd, plane; uint32_t dt; int64_t r, c; const char* tag; } cases[] = {
            { KTQI_DN_RECORD, KTQI_PLANE_RECORD, RAD_U32, D / 16, ktqi_row_words(F_rank, m_dn), "dn record" },
            { KTQI_DN_SUH,    KTQI_PLANE_SUH,    RAD_F16, 1,      F_rank,                        "dn suh" },
            { KTQI_DN_SVH,    KTQI_PLANE_SVH,    RAD_F16, D,      1,                             "dn svh" },
        };
        int ci;
        for (ci = 0; ci < (int)(sizeof cases / sizeof cases[0]); ++ci) {
            const size_t pb = (size_t)(cases[ci].r * cases[ci].c * (cases[ci].dt == RAD_U32 ? 4 : 2));
            memset(&pl, 0, sizeof pl);
            pl.data = src_buf; pl.dtype = cases[ci].dt; pl.rank = 2;
            pl.shape[0] = cases[ci].r; pl.shape[1] = cases[ci].c;
            pl.stride[0] = cases[ci].c; pl.stride[1] = 1;
            sel = cases[ci].plane;
            check(rdn->layout(p_dn, np_dn, cases[ci].opd, &enc_dn, &sel, &pl, 1, &L) == RAD_OK &&
                  L.bytes == (int64_t)pb, cases[ci].tag);
            check(rdn->relayout(p_dn, np_dn, cases[ci].opd, &enc_dn, &sel, &pl, 1, dst_buf, L.bytes) == RAD_OK,
                  cases[ci].tag);
            pl_bk = pl;
            pl_bk.data = bk_buf;
            memset(bk_buf, 0, pb);
            check(rdn->unrelayout(p_dn, np_dn, cases[ci].opd, &enc_dn, &sel, dst_buf, L.bytes, &pl_bk, 1) == RAD_OK &&
                  memcmp(bk_buf, src_buf, pb) == 0, cases[ci].tag);
        }
    }

    /* 4. Refusals: unaligned container extents, g.N > er, g.K > ec, g.y_cols > ec, wrong plane shapes, stacked mismatch. */
    {
        /* er % 128 != 0 */
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_U32; pl.rank = 2;
        pl.shape[0] = F_rank / 16; pl.shape[1] = ktqi_row_words(D, m_gu);
        sel = KTQI_PLANE_RECORD;
        check(rup->layout(p_up, np_up, KTQI_UP_RECORD, &enc_bad_r, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: er % 128 != 0 refused");

        /* ec % 128 != 0 on down and dn_suh */
        pl.shape[0] = D / 16; pl.shape[1] = ktqi_row_words(F_rank, m_dn);
        check(rdn->layout(p_dn, np_dn, KTQI_DN_RECORD, &enc_bad_c, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: ec % 128 != 0 on down refused");
        pl.dtype = RAD_F16; pl.shape[0] = 1; pl.shape[1] = F_rank;
        sel = KTQI_PLANE_SUH;
        check(rgu->layout(p_gu, np_gu, KTQI_GU_DN_SUH, &enc_bad_c, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: ec % 128 != 0 on dn_suh refused");

        /* g.N > er */
        {
            const RadParam p_big_n[] = {
                RAD_INT("M", M), RAD_INT("N", F_all + 128), RAD_INT("K", D),
                RAD_INT("n_expert", E), RAD_INT("top_k", K_top),
                RAD_STR("dtype", "3"), RAD_STR("codebook", "mad"),
                RAD_INT("h_rot", 1), RAD_STR("act", "relu2"),
            };
            pl.dtype = RAD_U32; pl.shape[0] = (F_all + 128) / 16; pl.shape[1] = ktqi_row_words(D, m_gu);
            sel = KTQI_PLANE_RECORD;
            check(rup->layout(p_big_n, (int)(sizeof p_big_n / sizeof p_big_n[0]), KTQI_UP_RECORD,
                              &enc_up, &sel, &pl, 1, &L) == RAD_E_SHAPE, "P: g.N > er refused");
        }

        /* g.K > ec */
        {
            const RadParam p_big_k[] = {
                RAD_INT("M", M), RAD_INT("N", D), RAD_INT("K", F_all + 128),
                RAD_INT("n_expert", E), RAD_INT("top_k", K_top),
                RAD_STR("dtype", "4"), RAD_STR("codebook", "mad"),
                RAD_INT("h_rot", 1),
            };
            pl.dtype = RAD_U32; pl.shape[0] = D / 16; pl.shape[1] = ktqi_row_words(F_all + 128, m_dn);
            sel = KTQI_PLANE_RECORD;
            check(rdn->layout(p_big_k, (int)(sizeof p_big_k / sizeof p_big_k[0]), KTQI_DN_RECORD,
                              &enc_dn, &sel, &pl, 1, &L) == RAD_E_SHAPE, "P: g.K > ec refused");
        }

        /* g.y_cols > ec */
        {
            const RadParam p_big_y[] = {
                RAD_INT("M", M), RAD_INT("N", 2 * (F_all + 128)), RAD_INT("K", D),
                RAD_INT("n_expert", E), RAD_INT("top_k", K_top),
                RAD_STR("dtype", "3"), RAD_STR("codebook", "mad"),
                RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
            };
            pl.dtype = RAD_F16; pl.shape[0] = 1; pl.shape[1] = F_all + 128;
            sel = KTQI_PLANE_SUH;
            check(rgu->layout(p_big_y, (int)(sizeof p_big_y / sizeof p_big_y[0]), KTQI_GU_DN_SUH,
                              &enc_dn, &sel, &pl, 1, &L) == RAD_E_SHAPE, "P: g.y_cols > ec refused");
        }

        /* Wrong planes[0].shape (unsharded container shape passed for a sharded view) */
        pl.dtype = RAD_U32; pl.shape[0] = (2 * F_all) / 16; pl.shape[1] = ktqi_row_words(D, m_gu);
        sel = KTQI_PLANE_RECORD;
        check(rgu->layout(p_gu, np_gu, KTQI_GU_RECORD, &enc_gu, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: wrong gate_up record shape refused");

        pl.dtype = RAD_U32; pl.shape[0] = D / 16; pl.shape[1] = ktqi_row_words(F_all, m_dn);
        check(rdn->layout(p_dn, np_dn, KTQI_DN_RECORD, &enc_dn, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: wrong down record shape refused");

        pl.dtype = RAD_F16; pl.shape[0] = 1; pl.shape[1] = F_all;
        sel = KTQI_PLANE_SUH;
        check(rgu->layout(p_gu, np_gu, KTQI_GU_DN_SUH, &enc_dn, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: wrong dn_suh shape refused");
        check(rdn->layout(p_dn, np_dn, KTQI_DN_SUH, &enc_dn, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: wrong down suh shape refused");

        pl.dtype = RAD_F16; pl.shape[0] = 2 * F_all; pl.shape[1] = 1;
        sel = KTQI_PLANE_SVH;
        check(rgu->layout(p_gu, np_gu, KTQI_GU_SVH, &enc_gu, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: wrong gate_up svh shape refused");

        /* Stacked mismatch: stacked=0 encoding passed to gate_up */
        pl.dtype = RAD_U32; pl.shape[0] = F_rank / 16; pl.shape[1] = ktqi_row_words(D, m_gu);
        sel = KTQI_PLANE_RECORD;
        check(rup->layout(p_up, np_up, KTQI_UP_RECORD, &enc_gu, &sel, &pl, 1, &L) == RAD_E_SHAPE,
              "P: stacked mismatch on up refused");
    }

    free(src_buf);
    free(dst_buf);
    free(bk_buf);
    printf("P MoE width-sharded layout: %d checks\n", CHECKS - n0);
}

static void test_dual_read_compat(void) {
    const int n0 = CHECKS;
    const RadKernelInfo* rnt = row_named("ktqi_gemm_nt");
    const RadKernelInfo* rgu = row_named("ktqi_moe_gate_up");
    check(rnt && rgu, "Q: dense and moe rows present");
    if (!rnt || !rgu) return;

    /* 1. Legacy "exl3i" scheme accepted by ktqi_nt_layout identically to "ktqi" */
    {
        RadEncoding e_ktq, e_leg;
        check(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 256, 256, &e_ktq) == RAD_OK, "Q: make ktqi enc");
        e_leg = e_ktq;
        rad_enc_copy_str(e_leg.scheme, KTQI_LEGACY_SCHEME);
        RadParam p[] = {
            RAD_RANGE("M", 1, 16), RAD_INT("N", 256), RAD_INT("K", 256),
            RAD_STR("rate", "3"), RAD_STR("codebook", "mad"), RAD_STR("act", "f16"),
        };
        RadTensor pl;
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_U32; pl.rank = 2; pl.shape[0] = 16; pl.shape[1] = ktqi_row_words(256, 48);
        int sel = KTQI_PLANE_RECORD;
        RadLayout l_ktq, l_leg;
        memset(&l_ktq, 0, sizeof l_ktq);
        memset(&l_leg, 0, sizeof l_leg);
        check(rnt->layout(p, 6, KTQI_OPD_RECORD, &e_ktq, &sel, &pl, 1, &l_ktq) == RAD_OK, "Q: dense ktqi layout");
        check(rnt->layout(p, 6, KTQI_OPD_RECORD, &e_leg, &sel, &pl, 1, &l_leg) == RAD_OK, "Q: dense legacy exl3i layout");
        check(l_ktq.dtype == l_leg.dtype && l_ktq.bytes == l_leg.bytes, "Q: dense layout matches");
    }

    /* 2. Legacy "exl3i" scheme accepted by ktqi_moe_gu_layout identically to "ktqi" */
    {
        RadEncoding e_ktq, e_leg;
        check(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 512, 256, &e_ktq) == RAD_OK, "Q: make moe ktqi enc");
        e_leg = e_ktq;
        rad_enc_copy_str(e_leg.scheme, KTQI_LEGACY_SCHEME);
        RadParam p[] = {
            RAD_RANGE("M", 1, 8), RAD_INT("N", 512), RAD_INT("K", 256),
            RAD_INT("n_expert", 4), RAD_INT("top_k", 2), RAD_STR("dtype", "3"),
            RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
        };
        RadTensor pl;
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_U32; pl.rank = 2; pl.shape[0] = 32; pl.shape[1] = ktqi_row_words(256, 48);
        int sel = KTQI_PLANE_RECORD;
        RadLayout l_ktq, l_leg;
        memset(&l_ktq, 0, sizeof l_ktq);
        memset(&l_leg, 0, sizeof l_leg);
        check(rgu->layout(p, 9, KTQI_GU_RECORD, &e_ktq, &sel, &pl, 1, &l_ktq) == RAD_OK, "Q: moe ktqi layout");
        check(rgu->layout(p, 9, KTQI_GU_RECORD, &e_leg, &sel, &pl, 1, &l_leg) == RAD_OK, "Q: moe legacy exl3i layout");
        check(l_ktq.dtype == l_leg.dtype && l_ktq.bytes == l_leg.bytes, "Q: moe layout matches");
    }

    /* 3. Legacy EXL3I_MOE_MODE fallback and KTQI_MOE_MODE precedence via scratch */
    {
        const char* prev_k = getenv("KTQI_MOE_MODE");
        const char* prev_e = getenv("EXL3I_MOE_MODE");
        char sv_k[64] = "", sv_e[64] = "";
        int had_k = prev_k != NULL, had_e = prev_e != NULL;
        if (had_k) snprintf(sv_k, sizeof sv_k, "%s", prev_k);
        if (had_e) snprintf(sv_e, sizeof sv_e, "%s", prev_e);

        RadParam p[] = {
            RAD_RANGE("M", 1, 16), RAD_INT("N", 512), RAD_INT("K", 512),
            RAD_INT("n_expert", 4), RAD_INT("top_k", 2), RAD_STR("dtype", "4"),
            RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
        };
        RadArgs a;
        memset(&a, 0, sizeof a);
        a.p = p; a.n_p = 9;

        unsetenv("KTQI_MOE_MODE");
        setenv("EXL3I_MOE_MODE", "f16", 1);
        ktqi_moe_env_reload();
        const int64_t sc_leg_f16 = rgu->scratch(&a);
        setenv("EXL3I_MOE_MODE", "dot", 1);
        ktqi_moe_env_reload();
        const int64_t sc_leg_dot = rgu->scratch(&a);
        check(sc_leg_dot > sc_leg_f16, "Q: legacy EXL3I_MOE_MODE fallback selects dot vs f16 scratch");

        setenv("KTQI_MOE_MODE", "f16", 1);
        ktqi_moe_env_reload();
        const int64_t sc_override = rgu->scratch(&a);
        check(sc_override == sc_leg_f16, "Q: KTQI_MOE_MODE overrides EXL3I_MOE_MODE");

        if (had_k) setenv("KTQI_MOE_MODE", sv_k, 1); else unsetenv("KTQI_MOE_MODE");
        if (had_e) setenv("EXL3I_MOE_MODE", sv_e, 1); else unsetenv("EXL3I_MOE_MODE");
        ktqi_moe_env_reload();
    }

    /* 4. Legacy EXL3I_MOE_FORM fallback and KTQI_MOE_FORM precedence */
    {
        extern int ktqi_moe_form_rw_for_test(int64_t T, int64_t top_k, int gate_up);
        const char* prev_k = getenv("KTQI_MOE_FORM");
        const char* prev_e = getenv("EXL3I_MOE_FORM");
        char sv_k[64] = "", sv_e[64] = "";
        int had_k = prev_k != NULL, had_e = prev_e != NULL;
        if (had_k) snprintf(sv_k, sizeof sv_k, "%s", prev_k);
        if (had_e) snprintf(sv_e, sizeof sv_e, "%s", prev_e);

        unsetenv("KTQI_MOE_FORM");
        setenv("EXL3I_MOE_FORM", "decode", 1);
        ktqi_moe_env_reload();
        check(ktqi_moe_form_rw_for_test(64, 4, 1) == 16, "Q: legacy EXL3I_MOE_FORM=decode selects rw=16");
        setenv("EXL3I_MOE_FORM", "prefill", 1);
        ktqi_moe_env_reload();
        check(ktqi_moe_form_rw_for_test(1, 4, 1) > 16, "Q: legacy EXL3I_MOE_FORM=prefill selects prefill rw");
        setenv("KTQI_MOE_FORM", "decode", 1);
        ktqi_moe_env_reload();
        check(ktqi_moe_form_rw_for_test(1, 4, 1) == 16, "Q: KTQI_MOE_FORM overrides EXL3I_MOE_FORM");

        if (had_k) setenv("KTQI_MOE_FORM", sv_k, 1); else unsetenv("KTQI_MOE_FORM");
        if (had_e) setenv("EXL3I_MOE_FORM", sv_e, 1); else unsetenv("EXL3I_MOE_FORM");
        ktqi_moe_env_reload();
    }

    printf("Q Dual-read compat: %d checks\n", CHECKS - n0);
}

/* R: Qwen4 / 256-expert MoE host dispatch heuristics (moe_auto_pick, form_rw, moe_ks_slices, scratch). */
static void test_moe_qwen4_dispatch(void) {
    extern int ktqi_moe_form_rw_exp_for_test(int64_t T, int64_t top_k, int64_t n_expert, int gate_up);
    extern int ktqi_moe_auto_pick_for_test(int64_t W_moe, int64_t T, int64_t n_expert);
    extern int ktqi_moe_auto_pick_form_for_test(int64_t W_moe, int64_t T, int64_t n_expert, int is_prefill);
    extern int ktqi_moe_auto_pick_hidden_for_test(int64_t W_moe, int64_t hidden, int64_t T, int64_t n_expert,
                                                  int is_prefill);
    extern int ktqi_moe_ks_slices_for_test(int64_t ncb, int64_t max_units, int64_t K);
    extern int ktqi_moe_ks_slices_dn_for_test(int64_t ncb, int64_t max_units, int64_t K);
    extern int ktqi_moe_ks_slices_dn_ep_for_test(int64_t ncb, int64_t max_units, int64_t K);
    const int n0 = CHECKS;

    /* Save and clear env overrides that affect dispatch. */
    const char* prev_form = getenv("KTQI_MOE_FORM");
    const char* prev_eform = getenv("EXL3I_MOE_FORM");
    const char* prev_mode = getenv("KTQI_MOE_MODE");
    const char* prev_emode = getenv("EXL3I_MOE_MODE");
    const char* prev_ksn = getenv("KTQI_MOE_KSN");
    char sv_form[64] = "", sv_eform[64] = "", sv_mode[64] = "", sv_emode[64] = "", sv_ksn[64] = "";
    int h_form = prev_form != NULL, h_eform = prev_eform != NULL, h_mode = prev_mode != NULL,
        h_emode = prev_emode != NULL, h_ksn = prev_ksn != NULL;
    if (h_form) snprintf(sv_form, sizeof sv_form, "%s", prev_form);
    if (h_eform) snprintf(sv_eform, sizeof sv_eform, "%s", prev_eform);
    if (h_mode) snprintf(sv_mode, sizeof sv_mode, "%s", prev_mode);
    if (h_emode) snprintf(sv_emode, sizeof sv_emode, "%s", prev_emode);
    if (h_ksn) snprintf(sv_ksn, sizeof sv_ksn, "%s", prev_ksn);
    unsetenv("KTQI_MOE_FORM");
    unsetenv("EXL3I_MOE_FORM");
    unsetenv("KTQI_MOE_MODE");
    unsetenv("EXL3I_MOE_MODE");
    unsetenv("KTQI_MOE_KSN");
    ktqi_moe_env_reload();

    /* 1. moe_auto_pick: low per-expert density (T <= 2 * n_expert) routes to F16 WMMA for W_moe <= 512 when
     * hidden < 2560 (Qwen4 / Hy4); large hidden >= 2560 (Ling / DeepSeek-V4.1) switches to I8 from T >= 96. */
    const int64_t q4_ws[] = { 512, 256, 128 };
    for (int wi = 0; wi < 3; ++wi) {
        check(ktqi_moe_auto_pick_for_test(q4_ws[wi], 8, 256) == KTQI_MOE_MODE_F16,
              "R: Qwen4 M=1 (T=8, ne=256) picks F16");
        check(ktqi_moe_auto_pick_for_test(q4_ws[wi], 64, 256) == KTQI_MOE_MODE_F16,
              "R: Qwen4 M=8 (T=64, ne=256) picks F16");
        check(ktqi_moe_auto_pick_for_test(q4_ws[wi], 192, 256) == KTQI_MOE_MODE_F16,
              "R: Qwen4 M=24 (T=192, ne=256, hidden=2048) stays F16");
        check(ktqi_moe_auto_pick_for_test(q4_ws[wi], 512, 256) == KTQI_MOE_MODE_F16,
              "R: Qwen4 M=64 (T=512, ne=256, hidden=2048) stays F16");
        check(ktqi_moe_auto_pick_for_test(q4_ws[wi], 1024, 256) == KTQI_MOE_MODE_I8,
              "R: Qwen4 M=128 (T=1024, ne=256) picks I8");
        check(ktqi_moe_auto_pick_hidden_for_test(q4_ws[wi], 4096, 64, 256, 0) == KTQI_MOE_MODE_F16,
              "R: hidden=4096 W<=512 T=64 (< 96) stays F16");
        check(ktqi_moe_auto_pick_hidden_for_test(q4_ws[wi], 4096, 96, 256, 0) == KTQI_MOE_MODE_I8,
              "R: hidden=4096 W<=512 T=96 (>= 96) picks I8");
    }
    /* High density small-expert at T >= 128 picks I8; T < 128 stays F16. */
    check(ktqi_moe_auto_pick_for_test(256, 32, 8) == KTQI_MOE_MODE_F16,
          "R: small-expert dense T=32 (< 128) picks F16");
    check(ktqi_moe_auto_pick_for_test(256, 128, 8) == KTQI_MOE_MODE_I8,
          "R: small-expert dense T=128 picks I8");
    check(ktqi_moe_auto_pick_for_test(1536, 256, 256) == KTQI_MOE_MODE_AUTO,
          "R: W=1536 sparse T=256 (<= 2*256, W_moe > 512) keeps AUTO");
    check(ktqi_moe_auto_pick_for_test(768, 64, 256) == KTQI_MOE_MODE_AUTO,
          "R: W=768 sparse T=64 (<= 2*256, W_moe > 512) keeps AUTO");
    check(ktqi_moe_auto_pick_for_test(1536, 1024, 256) == KTQI_MOE_MODE_I8,
          "R: W=1536 dense T=1024 picks I8");
    check(ktqi_moe_auto_pick_for_test(1536, 256, 32) == KTQI_MOE_MODE_F16,
          "R: W=1536 mid-T dense (T=256, ne=32) stays F16");
    /* 1b. 512-expert MoE: Ling (hidden=2560) switches at T >= 96; hidden=2048 stays F16 on decode, I8 on prefill. */
    check(ktqi_moe_auto_pick_hidden_for_test(384, 2560, 64, 512, 0) == KTQI_MOE_MODE_F16,
          "R: Ling 512-expert decode T=64 (< 96, W=384, hidden=2560) keeps F16");
    check(ktqi_moe_auto_pick_hidden_for_test(384, 2560, 96, 512, 0) == KTQI_MOE_MODE_I8,
          "R: Ling 512-expert decode T=96 (>= 96, W=384, hidden=2560) picks I8");
    check(ktqi_moe_auto_pick_form_for_test(384, 64 * 8, 512, 0) == KTQI_MOE_MODE_F16,
          "R: 512-expert decode M=64 (T=512, W=384, hidden=2048, is_prefill=0) keeps F16");
    check(ktqi_moe_auto_pick_form_for_test(768, 64 * 8, 512, 0) == KTQI_MOE_MODE_AUTO,
          "R: 512-expert decode M=64 (T=512, W=768, is_prefill=0) keeps AUTO");
    check(ktqi_moe_auto_pick_form_for_test(384, 65 * 8, 512, 1) == KTQI_MOE_MODE_I8,
          "R: 512-expert prefill M=65 (T=520, W=384, is_prefill=1) picks I8");
    check(ktqi_moe_auto_pick_form_for_test(384, 96 * 8, 512, 1) == KTQI_MOE_MODE_I8,
          "R: 512-expert prefill M=96 (T=768, W=384, is_prefill=1) picks I8");
    check(ktqi_moe_auto_pick_form_for_test(384, 128 * 8, 512, 1) == KTQI_MOE_MODE_I8,
          "R: 512-expert prefill M=128 (T=1024, W=384, is_prefill=1) picks I8");
    check(ktqi_moe_auto_pick_form_for_test(768, 96 * 8, 512, 1) == KTQI_MOE_MODE_I8,
          "R: 512-expert prefill M=96 (T=768, W=768, is_prefill=1) picks I8");
    check(ktqi_moe_auto_pick_form_for_test(384, 64, 512, 1) == KTQI_MOE_MODE_F16,
          "R: 512-expert forced prefill T=64 (< 128) keeps F16");
    check(ktqi_moe_auto_pick_form_for_test(1536, 256, 512, 1) == KTQI_MOE_MODE_F16,
          "R: W=1536 forced prefill T=256 (< 512) keeps F16");
    check(ktqi_moe_auto_pick_form_for_test(1536, 512, 512, 1) == KTQI_MOE_MODE_I8,
          "R: W=1536 prefill T=512 picks I8");
    check(ktqi_moe_form_rw_exp_for_test(64 * 8, 8, 512, 1) == 16,
          "R: ne=512 rows=64 -> decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(128 * 8, 8, 512, 1) == 16,
          "R: ne=512 rows=128 (avg 2.0 rows/exp) -> density-aware decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(129 * 8, 8, 512, 1) == 16 * KTQI_MOE_GU_MT,
          "R: ne=512 rows=129 -> prefill gu rw");
    check(ktqi_moe_form_rw_exp_for_test(129 * 8, 8, 512, 0) == 16 * KTQI_MOE_MT,
          "R: ne=512 rows=129 -> prefill down rw");

    /* 2. Decode-to-prefill threshold: n_expert >= 128 stays rw=16 up to rows=64; < 128 switches at 17. */
    check(ktqi_moe_form_rw_exp_for_test(16 * 8, 8, 256, 1) == 16, "R: ne=256 rows=16 -> decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(24 * 8, 8, 256, 1) == 16, "R: ne=256 rows=24 -> decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(64 * 8, 8, 256, 1) == 16, "R: ne=256 rows=64 -> decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(64 * 8, 8, 256, 0) == 16, "R: ne=256 down rows=64 -> decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(65 * 8, 8, 256, 1) == 16 * KTQI_MOE_GU_MT,
          "R: ne=256 rows=65 -> prefill gu rw");
    check(ktqi_moe_form_rw_exp_for_test(65 * 8, 8, 256, 0) == 16 * KTQI_MOE_MT,
          "R: ne=256 rows=65 -> prefill down rw");
    check(ktqi_moe_form_rw_exp_for_test(64 * 8, 8, 128, 1) == 16, "R: ne=128 rows=64 -> decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(16 * 8, 8, 64, 1) == 16, "R: ne=64 rows=16 -> decode rw=16");
    check(ktqi_moe_form_rw_exp_for_test(17 * 8, 8, 64, 1) == 16 * KTQI_MOE_GU_MT,
          "R: ne=64 rows=17 -> prefill gu rw");

    /* 3. Decode K-split slice selection: MATS=2 gate_up caps at 256 WGs (single-wave 16 KiB LDS & 2048-wave limit),
     * Qwen4 (K=2048, nkb=16) gets ksn=4 (<=32 wgs) and ksn=2 (<=96 wgs), and MATS=1 down caps at 512 WGs. */
    check(ktqi_moe_ks_slices_for_test(1, 8, 2048) == 4, "R: Qwen4 TP4 b=1 -> ksn=4");
    check(ktqi_moe_ks_slices_for_test(1, 16, 2048) == 4, "R: Qwen4 TP4 b=2 -> ksn=4");
    check(ktqi_moe_ks_slices_for_test(1, 32, 2048) == 4, "R: Qwen4 TP4 b=4 (32 wgs) -> ksn=4 (128 wgs)");
    check(ktqi_moe_ks_slices_for_test(1, 64, 2048) == 2, "R: Qwen4 TP4 b=8 (64 wgs) -> ksn=2 (128 wgs)");
    check(ktqi_moe_ks_slices_for_test(2, 8, 2048) == 4, "R: Qwen4 TP2 b=1 -> ksn=4");
    check(ktqi_moe_ks_slices_for_test(2, 16, 2048) == 4, "R: Qwen4 TP2 b=2 (32 wgs) -> ksn=4 (128 wgs)");
    check(ktqi_moe_ks_slices_for_test(2, 32, 2048) == 2, "R: Qwen4 TP2 b=4 (64 wgs) -> ksn=2 (128 wgs)");
    check(ktqi_moe_ks_slices_for_test(2, 48, 2048) == 2, "R: Qwen4 TP2 b=6 (96 wgs) -> ksn=2 (192 wgs)");
    check(ktqi_moe_ks_slices_for_test(2, 64, 2048) == 1, "R: Qwen4 TP2 b=8 (128 wgs) -> ksn=1");
    check(ktqi_moe_ks_slices_for_test(4, 8, 2048) == 4, "R: Qwen4 TP1 b=1 (32 wgs) -> ksn=4 (128 wgs)");
    check(ktqi_moe_ks_slices_for_test(4, 16, 2048) == 2, "R: Qwen4 TP1 b=2 (64 wgs) -> ksn=2 (128 wgs)");
    check(ktqi_moe_ks_slices_for_test(4, 32, 2048) == 1, "R: Qwen4 TP1 b=4 (128 wgs) -> ksn=1");
    check(ktqi_moe_ks_slices_for_test(6, 8, 2560) == 4, "R: Gemma4/Ling W768 b=1 (48 wgs <= 256/4) -> ksn=4 (192 wgs)");
    check(ktqi_moe_ks_slices_for_test(3, 8, 2560) == 8, "R: Gemma4/Ling W384 TP2 b=1 (24 wgs <= 256/8) -> ksn=8 (192 wgs)");
    check(ktqi_moe_ks_slices_for_test(3, 16, 2560) == 4, "R: Gemma4/Ling W384 TP2 b=2 (48 wgs <= 256/4) -> ksn=4 (192 wgs)");
    check(ktqi_moe_ks_slices_for_test(6, 16, 2560) == 2, "R: Gemma4/Ling W768 b=2 (96 wgs <= 256/2) -> ksn=2 (192 wgs)");
    check(ktqi_moe_ks_slices_for_test(8, 16, 2560) == 2, "R: K=2560 128 wgs (<= 256/2) -> ksn=2 (256 wgs)");
    check(ktqi_moe_ks_slices_for_test(10, 16, 2560) == 1, "R: K=2560 160 wgs (> 256/2) -> ksn=1");
    check(ktqi_moe_ks_slices_dn_for_test(8, 9, 1536) == 2, "R: Nemotron-H narrow down 72 wgs K=1536 -> ksn=2");
    check(ktqi_moe_ks_slices_dn_for_test(8, 9, 2560) == 4, "R: Nemotron-H narrow down 72 wgs K=2560 -> ksn=4 (288 <= 512)");
    check(ktqi_moe_ks_slices_dn_for_test(6, 40, 4096) == 2, "R: NemoChonk narrow down 240 wgs K=4096 -> ksn=2 (480 <= 512)");
    check(ktqi_moe_ks_slices_dn_ep_for_test(22, 8, 768) == 2, "R: Gemma4 EP4 down 176 wgs K=768 -> ksn=2 (352 <= 512)");
    check(ktqi_moe_ks_slices_dn_ep_for_test(22, 16, 768) == 1, "R: Gemma4 EP4 down 352 wgs K=768 -> ksn=1");
    check(ktqi_moe_ks_slices_for_test(2, 8, 256) == 1, "R: K=256 (< 512) -> ksn=1");
    setenv("KTQI_MOE_KSN", "1", 1);
    ktqi_moe_env_reload();
    check(ktqi_moe_ks_slices_for_test(2, 8, 2048) == 1, "R: KTQI_MOE_KSN=1 disables K-split");
    setenv("KTQI_MOE_KSN", "2", 1);
    ktqi_moe_env_reload();
    check(ktqi_moe_ks_slices_for_test(2, 8, 2048) == 2, "R: KTQI_MOE_KSN=2 forces ksn=2");
    unsetenv("KTQI_MOE_KSN");
    ktqi_moe_env_reload();

    /* 4. Scratch includes K-split partials for gate_up in auto mode, not for down. */
    {
        const RadKernelInfo* rgu = NULL;
        const RadKernelInfo* rdn = NULL;
        for (int i = 0; i < rad_kernel_count(); ++i) {
            const RadKernelInfo* k = rad_kernel_at(i);
            if (k && k->domain == RAD_DOMAIN_DEVICE && strcmp(k->op, KTQI_OP_MOE_GU) == 0) rgu = k;
            if (k && k->domain == RAD_DOMAIN_DEVICE && strcmp(k->op, KTQI_OP_MOE_DN) == 0) rdn = k;
        }
        check(rgu != NULL && rdn != NULL, "R: found moe_ktq_gate_up and moe_ktq_down rows");
        if (rgu && rdn) {
            RadParam pgu[] = {
                RAD_RANGE("M", 1, 1), RAD_INT("N", 512), RAD_INT("K", 2048),
                RAD_INT("n_expert", 256), RAD_INT("top_k", 8), RAD_STR("dtype", "4.5"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
            };
            RadParam pdn[] = {
                RAD_RANGE("M", 1, 1), RAD_INT("N", 2048), RAD_INT("K", 256),
                RAD_INT("n_expert", 256), RAD_INT("top_k", 8), RAD_STR("dtype", "5.25"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1),
            };
            RadArgs agu, adn;
            memset(&agu, 0, sizeof agu);
            memset(&adn, 0, sizeof adn);
            agu.p = pgu; agu.n_p = 9;
            adn.p = pdn; adn.n_p = 8;
            const int64_t s_gu = rgu->scratch(&agu);
            const int64_t gu_f16 = (8 * 2 * 2048 * 2 + 255) / 256 * 256;
            const int64_t gu_i8 = (8 * 2 * KTQI_A8_ROW_BYTES(2048) + 255) / 256 * 256;
            const int64_t want_gu = ktqi_moe_unit_bytes(8, 256, 16) +
                                    (gu_f16 > gu_i8 ? gu_f16 : gu_i8) +
                                    KTQI_MOE_F16_KS_PART_BYTES(2, KTQI_MOE_KS_MAX_WGS_GU);
            check(s_gu == want_gu, "R: Qwen4 TP2 gate_up scratch includes KS partials");
            const int64_t s_dn = rdn->scratch(&adn);
            const int64_t want_dn = ktqi_moe_unit_bytes(8, 256, 16) +
                                    (8 * KTQI_A8_ROW_BYTES(256) + 255) / 256 * 256;
            check(s_dn == want_dn, "R: Qwen4 TP2 down scratch excludes KS partials");

            /* Regression: AUTO mode with n_expert < 64 and 2*n_expert < T < 128 resolves to F16;
             * scratch_bytes() must reserve at least T_f16 = 127 rows of F16 region. */
            RadParam pgu_small_e[] = {
                RAD_RANGE("M", 1, 15), RAD_INT("N", 1024), RAD_INT("K", 2048),
                RAD_INT("n_expert", 16), RAD_INT("top_k", 8), RAD_STR("dtype", "4"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
            };
            RadArgs agu_se;
            memset(&agu_se, 0, sizeof agu_se);
            agu_se.p = pgu_small_e;
            agu_se.n_p = 9;
            const int64_t s_gu_se = rgu->scratch(&agu_se);
            const int64_t need_f16_120 = ktqi_moe_unit_bytes(120, 16, 16) +
                                         (120 * 2 * 2048 * 2 + 255) / 256 * 256;
            check(s_gu_se >= need_f16_120,
                  "R: AUTO n_expert=16 M=15 (T=120) gate_up scratch covers F16 region");

            /* Regression: down_gather with KTQI_MOE_H_A8=1 in AUTO mode still reserves I8 prep
             * region because producer gate_up/up may pick F16 at lower T. */
            const RadKernelInfo* rdng = NULL;
            for (int i = 0; i < rad_kernel_count(); ++i) {
                const RadKernelInfo* k = rad_kernel_at(i);
                if (k && k->domain == RAD_DOMAIN_DEVICE && strcmp(k->op, KTQI_OP_MOE_DNG) == 0) rdng = k;
            }
            if (rdng) {
                RadParam pdng[] = {
                    RAD_RANGE("M", 1, 8), RAD_INT("N", 2048), RAD_INT("K", 512),
                    RAD_INT("n_expert", 32), RAD_INT("top_k", 8), RAD_STR("dtype", "4"),
                    RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1),
                    RAD_INT("hc", 0), RAD_STR("act", "none"),
                };
                RadArgs adng;
                memset(&adng, 0, sizeof adng);
                adng.p = pdng;
                adng.n_p = 10;
                setenv("KTQI_MOE_H_A8", "1", 1);
                unsetenv("KTQI_MOE_MODE");
                ktqi_moe_env_reload();
                const int64_t s_dng_auto = rdng->scratch(&adng);
                setenv("KTQI_MOE_MODE", "i8", 1);
                ktqi_moe_env_reload();
                const int64_t s_dng_i8 = rdng->scratch(&adng);
                unsetenv("KTQI_MOE_H_A8");
                unsetenv("KTQI_MOE_MODE");
                ktqi_moe_env_reload();
                const int64_t reg_i8 = (64 * KTQI_A8_ROW_BYTES(512) + 255) / 256 * 256;
                check(s_dng_auto >= s_dng_i8 + reg_i8,
                      "R: down_gather H_A8=1 AUTO reserves I8 prep region for F16 producer fallback");
            }
        }
    }

    if (h_form) setenv("KTQI_MOE_FORM", sv_form, 1); else unsetenv("KTQI_MOE_FORM");
    if (h_eform) setenv("EXL3I_MOE_FORM", sv_eform, 1); else unsetenv("EXL3I_MOE_FORM");
    if (h_mode) setenv("KTQI_MOE_MODE", sv_mode, 1); else unsetenv("KTQI_MOE_MODE");
    if (h_emode) setenv("EXL3I_MOE_MODE", sv_emode, 1); else unsetenv("EXL3I_MOE_MODE");
    if (h_ksn) setenv("KTQI_MOE_KSN", sv_ksn, 1); else unsetenv("KTQI_MOE_KSN");
    ktqi_moe_env_reload();

    printf("R Qwen4 MoE dispatch: %d checks\n", CHECKS - n0);
}

/* S: KFD sysfs load-guard unit tests (mkdtemp fixtures) and cached MoE env consistency. */
static void write_kfd_node(const char* root, const char* node, const char* content) {
    char dpath[512], ppath[512];
    snprintf(dpath, sizeof dpath, "%s/%s", root, node);
    mkdir(dpath, 0700);
    snprintf(ppath, sizeof ppath, "%s/%s/properties", root, node);
    FILE* f = fopen(ppath, "w");
    if (f) {
        fputs(content, f);
        fclose(f);
    }
}

static void rm_kfd_node(const char* root, const char* node) {
    char dpath[512], ppath[512];
    snprintf(ppath, sizeof ppath, "%s/%s/properties", root, node);
    unlink(ppath);
    snprintf(dpath, sizeof dpath, "%s/%s", root, node);
    rmdir(dpath);
}

static void test_kfd_guard_and_env_cache(void) {
    const int n0 = CHECKS;

    /* 1. Missing KFD root stays loaded (RAD_OK). */
    check(ktqi_check_kfd_topology("/nonexistent/ktqi_kfd_test_path") == RAD_OK,
          "S: missing KFD directory returns RAD_OK");

    /* 2. CPU-only nodes with non-numeric lines (proves fgets+sscanf does not desync). */
    {
        char tmpl[] = "/tmp/ktqi_kfd_cpu_XXXXXX";
        char* dir = mkdtemp(tmpl);
        check(dir != NULL, "S: mkdtemp CPU-only fixture");
        if (dir) {
            write_kfd_node(dir, "0", "cpu_cores_count 16\nname host_cpu\ngfx_target_version 0\n");
            check(ktqi_check_kfd_topology(dir) == RAD_OK,
                  "S: CPU-only KFD nodes return RAD_OK");
            rm_kfd_node(dir, "0");
            rmdir(dir);
        }
    }

    /* 3. Mixed GPUs (CPU + non-gfx12 + gfx12) stays loaded (RAD_OK). */
    {
        char tmpl[] = "/tmp/ktqi_kfd_mix_XXXXXX";
        char* dir = mkdtemp(tmpl);
        check(dir != NULL, "S: mkdtemp mixed-GPU fixture");
        if (dir) {
            write_kfd_node(dir, "0", "name host_cpu\ngfx_target_version 0\n");
            write_kfd_node(dir, "1", "name rdna3\ngfx_target_version 110000\n");
            write_kfd_node(dir, "2", "name rdna4\ngfx_target_version 120100\n");
            check(ktqi_check_kfd_topology(dir) == RAD_OK,
                  "S: mixed GPUs with at least one gfx12 return RAD_OK");
            rm_kfd_node(dir, "0");
            rm_kfd_node(dir, "1");
            rm_kfd_node(dir, "2");
            rmdir(dir);
        }
    }

    /* 4. Non-gfx12-only GPUs (CPU + RDNA3 + CDNA) refuses cleanly (RAD_E_UNSUPPORTED). */
    {
        char tmpl[] = "/tmp/ktqi_kfd_old_XXXXXX";
        char* dir = mkdtemp(tmpl);
        check(dir != NULL, "S: mkdtemp non-gfx12 fixture");
        if (dir) {
            write_kfd_node(dir, "0", "name host_cpu\ngfx_target_version 0\n");
            write_kfd_node(dir, "1", "name rdna3\ngfx_target_version 110000\n");
            write_kfd_node(dir, "2", "name cdna3\ngfx_target_version 90402\n");
            check(ktqi_check_kfd_topology(dir) == RAD_E_UNSUPPORTED,
                  "S: non-gfx12-only GPUs return RAD_E_UNSUPPORTED");
            rm_kfd_node(dir, "0");
            rm_kfd_node(dir, "1");
            rm_kfd_node(dir, "2");
            rmdir(dir);
        }
    }

    /* 5. Cached MoE env stays stable across late setenv() until ktqi_moe_env_reload(). */
    {
        const RadKernelInfo* rgu = NULL;
        for (int i = 0; i < rad_kernel_count(); ++i) {
            const RadKernelInfo* k = rad_kernel_at(i);
            if (k && k->domain == RAD_DOMAIN_DEVICE && strcmp(k->op, KTQI_OP_MOE_GU) == 0) rgu = k;
        }
        check(rgu != NULL, "S: found moe_ktq_gate_up row for env-cache test");
        if (rgu) {
            const char* prev_k = getenv("KTQI_MOE_MODE");
            const char* prev_e = getenv("EXL3I_MOE_MODE");
            char sv_k[64] = "", sv_e[64] = "";
            int had_k = prev_k != NULL, had_e = prev_e != NULL;
            if (had_k) snprintf(sv_k, sizeof sv_k, "%s", prev_k);
            if (had_e) snprintf(sv_e, sizeof sv_e, "%s", prev_e);

            RadParam p[] = {
                RAD_RANGE("M", 1, 16), RAD_INT("N", 512), RAD_INT("K", 512),
                RAD_INT("n_expert", 4), RAD_INT("top_k", 2), RAD_STR("dtype", "4"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
            };
            RadArgs a;
            memset(&a, 0, sizeof a);
            a.p = p; a.n_p = 9;

            unsetenv("EXL3I_MOE_MODE");
            setenv("KTQI_MOE_MODE", "f16", 1);
            ktqi_moe_env_reload();
            const int64_t sc_f16 = rgu->scratch(&a);

            /* Mutate env without reload: cached snapshot keeps scratch consistent. */
            setenv("KTQI_MOE_MODE", "dot", 1);
            const int64_t sc_cached = rgu->scratch(&a);
            check(sc_cached == sc_f16, "S: cached KTQI_MOE_MODE ignores late setenv without reload");

            /* Explicit reload picks up the updated env var. */
            ktqi_moe_env_reload();
            const int64_t sc_dot = rgu->scratch(&a);
            check(sc_dot > sc_f16, "S: ktqi_moe_env_reload refreshes cached KTQI_MOE_MODE");

            if (had_k) setenv("KTQI_MOE_MODE", sv_k, 1); else unsetenv("KTQI_MOE_MODE");
            if (had_e) setenv("EXL3I_MOE_MODE", sv_e, 1); else unsetenv("EXL3I_MOE_MODE");
            ktqi_moe_env_reload();
        }
    }

    printf("S KFD guard & env cache: %d checks\n", CHECKS - n0);
}

static void test_issue_257_opts_ksplit_validation(void) {
    extern int rad_plugin_option_count(void);
    extern const RadOptionSpec* rad_plugin_option_at(int i);
    const int n0 = CHECKS;

    /* 1. ABI 52 plugin options exported and valid. */
    check(rad_plugin_option_count() == 5, "T: rad_plugin_option_count == 5");
    check(rad_plugin_option_at(-1) == NULL && rad_plugin_option_at(5) == NULL,
          "T: rad_plugin_option_at out-of-range returns NULL");
    const RadOptionSpec* o0 = rad_plugin_option_at(0);
    const RadOptionSpec* o1 = rad_plugin_option_at(1);
    const RadOptionSpec* o2 = rad_plugin_option_at(2);
    const RadOptionSpec* o3 = rad_plugin_option_at(3);
    const RadOptionSpec* o4 = rad_plugin_option_at(4);
    check(o0 && strcmp(o0->key, "moe-h-a8") == 0 && o0->type == RAD_OPT_ENUM && strcmp(o0->deflt, "auto") == 0,
          "T: option 0 is moe-h-a8 enum default auto");
    check(o1 && strcmp(o1->key, "moe-mode") == 0 && o1->type == RAD_OPT_ENUM && strcmp(o1->deflt, "auto") == 0,
          "T: option 1 is moe-mode enum default auto");
    check(o2 && strcmp(o2->key, "moe-i8-wide-mult") == 0 && o2->type == RAD_OPT_INT && strcmp(o2->deflt, "16") == 0,
          "T: option 2 is moe-i8-wide-mult int default 16");
    check(o3 && strcmp(o3->key, "moe-ksn") == 0 && o3->type == RAD_OPT_ENUM && strcmp(o3->deflt, "auto") == 0,
          "T: option 3 is moe-ksn enum default auto");
    check(o4 && strcmp(o4->key, "moe-shared-suh") == 0 && o4->type == RAD_OPT_ENUM && strcmp(o4->deflt, "auto") == 0,
          "T: option 4 is moe-shared-suh enum default auto");

    /* 2. ktqi_moe_init / fini parse valid options and reject invalid ones. */
    {
        RadParam ok_p[] = {
            RAD_STR(RAD_OPTION_PARAM_PREFIX "moe-h-a8", "on"),
            RAD_STR(RAD_OPTION_PARAM_PREFIX "moe-mode", "i8"),
            RAD_INT(RAD_OPTION_PARAM_PREFIX "moe-i8-wide-mult", 16),
            RAD_STR(RAD_OPTION_PARAM_PREFIX "moe-ksn", "4"),
            RAD_STR(RAD_OPTION_PARAM_PREFIX "moe-shared-suh", "on"),
        };
        void* inst = NULL;
        check(ktqi_moe_init(ok_p, 5, 0, 1, &inst) == RAD_OK && inst != NULL, "T: ktqi_moe_init accepts valid options");
        ktqi_moe_fini(inst);

        RadParam bad_p[] = { RAD_STR(RAD_OPTION_PARAM_PREFIX "moe-h-a8", "bogus") };
        inst = NULL;
        check(ktqi_moe_init(bad_p, 1, 0, 1, &inst) == RAD_E_INVAL && inst == NULL,
              "T: ktqi_moe_init refuses invalid moe-h-a8");

        RadParam bad_ss[] = { RAD_STR(RAD_OPTION_PARAM_PREFIX "moe-shared-suh", "bogus") };
        inst = NULL;
        check(ktqi_moe_init(bad_ss, 1, 0, 1, &inst) == RAD_E_INVAL && inst == NULL,
              "T: ktqi_moe_init refuses invalid moe-shared-suh");

        RadParam bad_m[] = { RAD_INT(RAD_OPTION_PARAM_PREFIX "moe-i8-wide-mult", -1) };
        inst = NULL;
        check(ktqi_moe_init(bad_m, 1, 0, 1, &inst) == RAD_E_INVAL && inst == NULL,
              "T: ktqi_moe_init refuses negative moe-i8-wide-mult");
    }

    /* 3. Narrow-N down (N <= 1024, K >= 1024) reserves K-split scratch; wide-N down (N = 2048) does not. */
    {
        const RadKernelInfo* rdn = NULL;
        for (int i = 0; i < rad_kernel_count(); ++i) {
            const RadKernelInfo* k = rad_kernel_at(i);
            if (k && k->domain == RAD_DOMAIN_DEVICE && strcmp(k->op, KTQI_OP_MOE_DN) == 0) rdn = k;
        }
        check(rdn != NULL && rdn->init == ktqi_moe_init && rdn->fini == ktqi_moe_fini,
              "T: moe_ktq_down wires ktqi_moe_init / fini");
        if (rdn) {
            RadParam p_narrow[] = {
                RAD_RANGE("M", 1, 1), RAD_INT("N", 1024), RAD_INT("K", 1536),
                RAD_INT("n_expert", 512), RAD_INT("top_k", 8), RAD_STR("dtype", "4"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1),
            };
            RadArgs an;
            memset(&an, 0, sizeof an);
            an.p = p_narrow; an.n_p = 8;
            const int64_t s_narrow = rdn->scratch(&an);
            const int64_t min_dot = KTQI_MOE_KS_PART_BYTES(1, KTQI_MOE_KS_MAX_WGS);
            const int64_t min_f16 = KTQI_MOE_F16_KS_PART_BYTES(1, KTQI_MOE_KS_MAX_WGS);
            check(s_narrow >= min_dot && s_narrow < min_f16,
                  "T: narrow-N down (N=1024, K=1536, n_expert=512) reserves DOT K-split scratch without F16 over-reservation");
            RadParam p_narrow_f16[] = {
                RAD_RANGE("M", 1, 1), RAD_INT("N", 1024), RAD_INT("K", 1536),
                RAD_INT("n_expert", 128), RAD_INT("top_k", 8), RAD_STR("dtype", "4"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1),
            };
            RadArgs an_f16;
            memset(&an_f16, 0, sizeof an_f16);
            an_f16.p = p_narrow_f16; an_f16.n_p = 8;
            check(rdn->scratch(&an_f16) >= min_f16,
                  "T: narrow-N down (N=1024, K=1536, n_expert=128) reserves F16 K-split scratch");
        }
    }

    /* 4. ktqi_aq_shape pads non-XB output width to 16-byte alignment for K = 2816/2688/768 odd planes. */
    {
        const int64_t ks[] = { 768, 2688, 2816 };
        const int pls[] = { 1, 3 };
        for (int ki = 0; ki < 3; ++ki) {
            for (int pi = 0; pi < 2; ++pi) {
                RadParam p[] = {
                    RAD_INT("M", 16), RAD_INT("K", ks[ki]), RAD_INT("planes", pls[pi]),
                };
                RadOpdDesc d;
                check(ktqi_aq_shape(p, 3, KTQI_AQ_OUT, &d) == RAD_OK &&
                      d.shape[1] >= ktqi_aq_row_bytes(ks[ki], pls[pi]) &&
                      (d.shape[1] % 16) == 0,
                      "T: ktqi_aq_shape pads row bytes to 16-byte alignment");
            }
        }
    }

    /* 5. rows.c enforces K >= 128 and N >= 128 (N >= 256 on gate_up). */
    {
        const RadKernelInfo* rnt = rad_kernel_at(0);
        int has_k_ge = 0, has_n_ge = 0;
        for (int i = 0; rnt && i < rnt->n_constraints; ++i) {
            if (rnt->constraints[i].op == RAD_C_GE && strcmp(rnt->constraints[i].key, "K") == 0 &&
                rnt->constraints[i].ival == 128)
                has_k_ge = 1;
            if (rnt->constraints[i].op == RAD_C_GE && strcmp(rnt->constraints[i].key, "N") == 0 &&
                rnt->constraints[i].ival == 128)
                has_n_ge = 1;
        }
        check(has_k_ge && has_n_ge, "T: ktqi_gemm_nt constraints include K >= 128 and N >= 128");
    }

    printf("T issue #257 opts, ksplit & validation: %d checks\n", CHECKS - n0);
}

static void test_issue_306_audit_fixes(void) {
    extern void ktqi_moe_env_reload(void);
    const int n0 = CHECKS;

    /* 1. Exact pigeonhole ktqi_moe_max_units supremum. */
    check(ktqi_moe_max_units(8, 256, 16) == 8, "U: max_units(8, 256, 16) == 8");
    check(ktqi_moe_max_units(256, 256, 16) == 256, "U: max_units(256, 256, 16) == 256");
    check(ktqi_moe_max_units(512, 256, 16) == 256 + (512 - 256) / 16,
          "U: max_units(512, 256, 16) == 272 (eliminates 16 dead WGs)");
    check(ktqi_moe_max_units(512, 128, 16) == 128 + (512 - 128) / 16,
          "U: max_units(512, 128, 16) == 152 (eliminates 9 dead WGs)");
    check(ktqi_moe_max_units(16384, 256, 64) == 256 + (16384 - 256) / 64,
          "U: max_units(16384, 256, 64) == 508");

    /* 2. ABI 52 plugin-options: explicit moe-i8-wide-mult=16 overrides KTQI_MOE_I8_WIDE=0,
     * and explicit moe-mode=dot/f16 + moe-ksn=4 gracefully step down on AUTO-sized scratch. */
    {
        const RadKernelInfo* rgu = row_named("ktqi_moe_gate_up");
        const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_GATE_UP);
        check(rgu != NULL && at != NULL, "U: found ktqi_moe_gate_up row and positions");
        if (rgu && at) {
            const int64_t M = 256, top_k = 2, T = M * top_k, E = 2, N = 256, K = 2048;
            const int64_t y_cols = N / 2;
            const int m = 64;
            const int64_t rw_w = ktqi_row_words(K, m);
            void* x = amalloc((size_t)(M * K * 2));
            void* y = amalloc((size_t)(T * y_cols * 2));
            void* sorted = amalloc((size_t)(T * 4));
            void* off = amalloc((size_t)((E + 1) * 4));
            void* rec = amalloc((size_t)(E * (N / 16) * rw_w * 4));
            void* suh = amalloc((size_t)(E * K * 2));
            void* suh1 = amalloc((size_t)(E * K * 2));
            void* svh = amalloc((size_t)(E * N * 2));
            RadTensor t[16];
            memset(t, 0, sizeof t);
            t[at->x].data = x; t[at->x].dtype = RAD_BF16; t[at->x].rank = 2;
            t[at->x].shape[0] = M; t[at->x].shape[1] = K; t[at->x].stride[0] = K; t[at->x].stride[1] = 1;
            t[at->y].data = y; t[at->y].dtype = RAD_F16; t[at->y].rank = 2;
            t[at->y].shape[0] = T; t[at->y].shape[1] = y_cols; t[at->y].stride[0] = y_cols; t[at->y].stride[1] = 1;
            t[at->sorted].data = sorted; t[at->sorted].dtype = RAD_I32; t[at->sorted].rank = 1;
            t[at->sorted].shape[0] = T; t[at->sorted].stride[0] = 1;
            t[at->offset].data = off; t[at->offset].dtype = RAD_I32; t[at->offset].rank = 1;
            t[at->offset].shape[0] = E + 1; t[at->offset].stride[0] = 1;
            t[at->plane[0][KTQI_MP_RECORD]].data = rec; t[at->plane[0][KTQI_MP_RECORD]].dtype = KTQI_DT_TILES;
            t[at->plane[0][KTQI_MP_RECORD]].rank = 3; t[at->plane[0][KTQI_MP_RECORD]].shape[0] = E;
            t[at->plane[0][KTQI_MP_RECORD]].shape[1] = N / 16; t[at->plane[0][KTQI_MP_RECORD]].shape[2] = rw_w;
            t[at->plane[0][KTQI_MP_RECORD]].stride[0] = (N / 16) * rw_w; t[at->plane[0][KTQI_MP_RECORD]].stride[1] = rw_w;
            t[at->plane[0][KTQI_MP_RECORD]].stride[2] = 1;
            t[at->plane[0][KTQI_MP_SUH]].data = suh; t[at->plane[0][KTQI_MP_SUH]].dtype = RAD_F16;
            t[at->plane[0][KTQI_MP_SUH]].rank = 2; t[at->plane[0][KTQI_MP_SUH]].shape[0] = E;
            t[at->plane[0][KTQI_MP_SUH]].shape[1] = K; t[at->plane[0][KTQI_MP_SUH]].stride[0] = K;
            t[at->plane[0][KTQI_MP_SUH]].stride[1] = 1;
            t[at->plane[0][KTQI_MP_SUH1]].data = suh1; t[at->plane[0][KTQI_MP_SUH1]].dtype = RAD_F16;
            t[at->plane[0][KTQI_MP_SUH1]].rank = 2; t[at->plane[0][KTQI_MP_SUH1]].shape[0] = E;
            t[at->plane[0][KTQI_MP_SUH1]].shape[1] = K; t[at->plane[0][KTQI_MP_SUH1]].stride[0] = K;
            t[at->plane[0][KTQI_MP_SUH1]].stride[1] = 1;
            t[at->plane[0][KTQI_MP_SVH]].data = svh; t[at->plane[0][KTQI_MP_SVH]].dtype = RAD_F16;
            t[at->plane[0][KTQI_MP_SVH]].rank = 2; t[at->plane[0][KTQI_MP_SVH]].shape[0] = E;
            t[at->plane[0][KTQI_MP_SVH]].shape[1] = N; t[at->plane[0][KTQI_MP_SVH]].stride[0] = N;
            t[at->plane[0][KTQI_MP_SVH]].stride[1] = 1;

            RadParam pgu[] = {
                RAD_RANGE("M", 1, M), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("n_expert", E), RAD_INT("top_k", top_k), RAD_STR("dtype", "4"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 0), RAD_INT("a_rot", 0),
            };
            RadArgs as;
            memset(&as, 0, sizeof as);
            as.p = pgu; as.n_p = 9; as.t = t; as.n_t = at->n_opd; as.world_size = 1;

            setenv("KTQI_MOE_I8_WIDE", "0", 1);
            ktqi_moe_env_reload();
            const int64_t sc_auto = rgu->scratch(&as);
            void* sc_buf = amalloc((size_t)(sc_auto > 0 ? sc_auto : 256));
            as.scratch = sc_buf;
            as.scratch_bytes = sc_auto;

            RadParam opt_w[] = { RAD_INT(RAD_OPTION_PARAM_PREFIX "moe-i8-wide-mult", 16) };
            void* inst_w = NULL;
            check(ktqi_moe_init(opt_w, 1, 0, 1, &inst_w) == RAD_OK && inst_w != NULL,
                  "U: ktqi_moe_init moe-i8-wide-mult=16");
            as.instance = inst_w;
            n_moe = 0;
            check(rgu->launch(&as, NULL) == RAD_OK && n_moe == 1, "U: launch with moe-i8-wide-mult=16 succeeds");
            check(last_moe.rw == ktqi_moe_rw_i8(1), "U: YAML moe-i8-wide-mult=16 overrides KTQI_MOE_I8_WIDE=0");
            check(last_moe.inv_k == 0x80000000u, "U: power-of-two top_k=2 uses exact ceiling inv_k=0x80000000");
            ktqi_moe_fini(inst_w);
            unsetenv("KTQI_MOE_I8_WIDE");
            ktqi_moe_env_reload();

            /* Explicit moe-mode=dot via YAML plugin-options on an AUTO-sized prefill arena falls back to I8 instead of RAD_E_SCRATCH. */
            RadParam opt_dot[] = { RAD_STR(RAD_OPTION_PARAM_PREFIX "moe-mode", "dot") };
            void* inst_dot = NULL;
            check(ktqi_moe_init(opt_dot, 1, 0, 1, &inst_dot) == RAD_OK && inst_dot != NULL, "U: init moe-mode=dot");
            as.instance = inst_dot;
            n_moe = 0;
            check(rgu->launch(&as, NULL) == RAD_OK && last_moe.moe_mode == KTQI_MOE_MODE_I8,
                  "U: YAML moe-mode=dot clamps to I8 when AUTO arena cannot hold DOT prefill region");
            ktqi_moe_fini(inst_dot);

            free(x); free(y); free(sorted); free(off);
            free(rec); free(suh); free(suh1); free(svh); free(sc_buf);
        }
    }

    /* 3. R16 sequential row-slicing (total_T > a8_min_rows with 1 MB chunk pin) forces chain=0 and kctr_key=base_y. */
    {
        const RadKernelInfo* ra = row_named("ktqi_gemm_nt_a8");
        const int64_t T = 160, N = 248320, K = 5120;
        Ops or16;
        RadArgs a;
        RadParam p[7];
        ktqi_test_pin(KTQI_PIN_A8_CHUNK_MB, 1);
        make_ops(&or16, T, N, K, 64, 0, RAD_F32);
        or16.t[1].dtype = KTQI_DT_TILES_R16;
        memcpy(p, params(T, N, K, "4", "mad", "a8g128"), 6 * sizeof(RadParam));
        p[6] = (RadParam)RAD_INT("chain", 1);
        memset(&a, 0, sizeof a);
        a.p = p; a.n_p = 7;
        a.scratch_bytes = ra->scratch(&a);
        or16.scratch = amalloc((size_t)a.scratch_bytes);
        a.t = or16.t; a.n_t = 6; a.scratch = or16.scratch; a.world_size = 1;
        reset_calls();
        check(ra->launch(&a, NULL) == RAD_OK && n_nt[3] == 2, "U: R16 total_T=160 launches 2 slices");
        check(last_nt.g.T == 32 && last_nt.chain == 0 && last_nt.kctr_key == or16.t[5].data,
              "U: R16 tail slice tc=32 forces chain=0 and shares base kctr_key");
        free_ops(&or16);
        ktqi_test_pin(KTQI_PIN_A8_CHUNK_MB, 0);
    }

    printf("U issue #306 audit fixes: %d checks\n", CHECKS - n0);
}

/* V: narrow-N ks_slices tuning, env overrides, multi-suh ktqi_nt_prep, and ktqi_dense aq_f16 dispatch. */
static void test_narrow_ks_and_nt_prep(void) {
    extern int rad_kernel_schema_count(void);
    extern const RadOpSchema* rad_kernel_schema_at(int i);
    const int n0 = CHECKS;

    /* 1. Narrow-N ks_slices default heuristic and env overrides. */
    {
        const char* p_nar = getenv("KTQI_NARROW_MIN_BLOCKS");
        const char* p_dec = getenv("KTQI_DEC_MIN_BLOCKS");
        const char* p_ov  = getenv("KTQI_KS_OVERRIDE");
        char sv_nar[64] = "", sv_dec[64] = "", sv_ov[64] = "";
        const int h_nar = p_nar != NULL, h_dec = p_dec != NULL, h_ov = p_ov != NULL;
        if (h_nar) snprintf(sv_nar, sizeof sv_nar, "%s", p_nar);
        if (h_dec) snprintf(sv_dec, sizeof sv_dec, "%s", p_dec);
        if (h_ov)  snprintf(sv_ov, sizeof sv_ov, "%s", p_ov);

        unsetenv("KTQI_NARROW_MIN_BLOCKS");
        unsetenv("KTQI_DEC_MIN_BLOCKS");
        unsetenv("KTQI_KS_OVERRIDE");
        ktqi_ks_env_reload_for_test();

        /* Muse-Glimmer narrow attn_k/v: TP1 (256x6656) and TP2/TP4 (128x6656) lift 13 -> 26 slices. */
        check(ktqi_ks_slices_for_test(1, 256, 6656) == 26, "V: Muse TP1 attn_k/v T=1 -> ks=26 (52 WGs)");
        check(ktqi_ks_slices_for_test(16, 256, 6656) == 26, "V: Muse TP1 attn_k/v T=16 -> ks=26");
        check(ktqi_ks_slices_for_test(17, 256, 6656) == 26, "V: Muse TP1 attn_k/v T=17 -> ks=26");
        check(ktqi_ks_slices_for_test(64, 256, 6656) == 26, "V: Muse TP1 attn_k/v T=64 -> ks=26");
        check(ktqi_ks_slices_for_test(65, 256, 6656) == 10, "V: Muse TP1 attn_k/v T=65 (cbs=4) -> ks=10");
        check(ktqi_ks_slices_for_test(1, 128, 6656) == 26, "V: Muse TP2/TP4 attn_k/v T=1 -> ks=26 (26 WGs)");
        check(ktqi_ks_slices_for_test(16, 128, 6656) == 26, "V: Muse TP2/TP4 attn_k/v T=16 -> ks=26");
        check(ktqi_ks_slices_for_test(128, 128, 6656) == 26, "V: Muse TP2/TP4 attn_k/v T=128 (cbs=2) -> ks=26");
        check(ktqi_ks_slices_for_test(129, 128, 6656) == 1, "V: T > 128 -> ks=1");

        /* Cross-model narrow k/v shapes benefit; medium/wide shapes stay unchanged. */
        check(ktqi_ks_slices_for_test(1, 256, 2048) == 8, "V: Qwen4 TP2 attn_k/v (256x2048) -> ks=8");
        check(ktqi_ks_slices_for_test(1, 256, 5376) == 21, "V: Gemma4-31B TP4 attn_k/v (256x5376) -> ks=21");
        check(ktqi_ks_slices_for_test(1, 256, 4096) == 16, "V: Ling TP2 attn_k/v (256x4096) -> ks=16");
        check(ktqi_ks_slices_for_test(1, 1024, 5120) == 10, "V: Qwen3.8 attn_k (1024x5120, cb=8) unchanged ks=10");
        check(ktqi_ks_slices_for_test(1, 5120, 6144) == 8, "V: Qwen3.8 attn_o (5120x6144, cb=40) unchanged ks=8");
        check(ktqi_ks_slices_for_test(1, 34816, 5120) == 2, "V: Qwen3.8 gate_up unchanged ks=2");
        check(ktqi_ks_slices_for_test(1, 6656, 2048) == 2, "V: Muse TP2 o_proj (6656x2048) default ks=2");
        check(ktqi_ks_slices_for_test(1, 128, 128) == 1, "V: tiny K=128 (nkb=1) -> ks=1");

        /* Env overrides: KTQI_NARROW_MIN_BLOCKS, KTQI_DEC_MIN_BLOCKS, KTQI_KS_OVERRIDE, KTQI_PIN_KSPLIT. */
        setenv("KTQI_NARROW_MIN_BLOCKS", "4", 1);
        ktqi_ks_env_reload_for_test();
        check(ktqi_ks_slices_for_test(1, 128, 6656) == 13, "V: KTQI_NARROW_MIN_BLOCKS=4 restores legacy ks=13");
        unsetenv("KTQI_NARROW_MIN_BLOCKS");

        setenv("KTQI_DEC_MIN_BLOCKS", "4", 1);
        ktqi_ks_env_reload_for_test();
        check(ktqi_ks_slices_for_test(1, 6656, 2048) == 4, "V: KTQI_DEC_MIN_BLOCKS=4 lifts Muse TP2 o_proj ks 2 -> 4");
        check(ktqi_ks_slices_for_test(16, 6656, 2048) == 4, "V: KTQI_DEC_MIN_BLOCKS=4 applies through T=16");
        check(ktqi_ks_slices_for_test(17, 6656, 2048) == 3, "V: T=17 slab keeps KTQI_KS_MT_BLOCKS=5 (ks=3)");
        unsetenv("KTQI_DEC_MIN_BLOCKS");

        setenv("KTQI_KS_OVERRIDE", "4", 1);
        ktqi_ks_env_reload_for_test();
        check(ktqi_ks_slices_for_test(1, 6656, 2048) == 4, "V: KTQI_KS_OVERRIDE=4 forces ks=4 on o_proj");
        check(ktqi_ks_slices_for_test(1, 256, 256) == 2, "V: KTQI_KS_OVERRIDE=4 clamps to nkb=2");
        setenv("KTQI_KS_OVERRIDE", "1", 1);
        ktqi_ks_env_reload_for_test();
        check(ktqi_ks_slices_for_test(1, 128, 6656) == 1, "V: KTQI_KS_OVERRIDE=1 disables K-split");

        ktqi_test_pin(KTQI_PIN_KSPLIT, 8);
        check(ktqi_ks_slices_for_test(1, 128, 6656) == 8, "V: KTQI_PIN_KSPLIT overrides KTQI_KS_OVERRIDE");
        ktqi_test_pin(KTQI_PIN_KSPLIT, 0);

        /* Monotonicity of ktqi_nt_scratch on Muse shapes across default and DEC_MIN_BLOCKS=4. */
        unsetenv("KTQI_KS_OVERRIDE");
        const RadKernelInfo* rf = row_named("ktqi_gemm_nt");
        const int64_t ms[] = { 1, 16, 17, 64, 65, 128, 129, 512, 2048 };
        const struct { int64_t N, K; } mshapes[] = { { 128, 6656 }, { 256, 6656 }, { 6656, 2048 } };
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) setenv("KTQI_DEC_MIN_BLOCKS", "4", 1);
            else unsetenv("KTQI_DEC_MIN_BLOCKS");
            ktqi_ks_env_reload_for_test();
            for (int si = 0; si < 3; ++si) {
                int64_t prev = -1;
                int mono = 1;
                for (int mi = 0; mi < (int)(sizeof ms / sizeof ms[0]); ++mi) {
                    RadArgs a;
                    memset(&a, 0, sizeof a);
                    a.p = params(ms[mi], mshapes[si].N, mshapes[si].K, "4", "mad", "f16");
                    a.n_p = 6;
                    const int64_t sb = rf->scratch(&a);
                    if (sb < prev) mono = 0;
                    prev = sb;
                }
                check(mono, "V: ktqi_nt_scratch monotonic on Muse shapes");
            }
        }

        if (h_nar) setenv("KTQI_NARROW_MIN_BLOCKS", sv_nar, 1); else unsetenv("KTQI_NARROW_MIN_BLOCKS");
        if (h_dec) setenv("KTQI_DEC_MIN_BLOCKS", sv_dec, 1); else unsetenv("KTQI_DEC_MIN_BLOCKS");
        if (h_ov)  setenv("KTQI_KS_OVERRIDE", sv_ov, 1); else unsetenv("KTQI_KS_OVERRIDE");
        ktqi_ks_env_reload_for_test();
    }

    /* 2. ktqi_nt_prep schema, layout parity, dispatch, chain forwarding, and refusals. */
    {
        const RadKernelInfo* rp = row_named("ktqi_nt_prep");
        const RadKernelInfo* rf = row_named("ktqi_gemm_nt");
        const RadKernelInfo* ra = row_named("ktqi_gemm_nt_a8");
        check(rp != NULL && strcmp(rp->op, KTQI_OP_PREP) == 0, "V: ktqi_nt_prep row registered");
        int found_schema = 0;
        for (int i = 0; i < rad_kernel_schema_count(); ++i) {
            const RadOpSchema* sc = rad_kernel_schema_at(i);
            if (sc && strcmp(sc->op, KTQI_OP_PREP) == 0 && sc->n_params == 3 && sc->n_operands == KTQI_PREP_N_OPD)
                found_schema = 1;
        }
        check(found_schema, "V: ktqi_nt_prep schema exported");

        /* Layout parity with ktqi_dense KTQI_OPD_SUH ("ktqi.f16.vec") */
        const int64_t K = 6656, N = 2048;
        RadEncoding enc;
        ktqi_encoding_make(48, KTQI_CB_MAD, 0, N, K, &enc);
        int sel = KTQI_PLANE_SUH;
        RadTensor pl;
        memset(&pl, 0, sizeof pl);
        pl.dtype = RAD_F16; pl.rank = 2; pl.shape[0] = 1; pl.shape[1] = K; pl.stride[0] = K; pl.stride[1] = 1;
        uint16_t* suh_src = (uint16_t*)amalloc((size_t)K * 2);
        uint16_t* suh_dst = (uint16_t*)amalloc((size_t)K * 2);
        uint16_t* suh_bk  = (uint16_t*)amalloc((size_t)K * 2);
        for (int64_t k = 0; k < K; ++k) suh_src[k] = (uint16_t)(k ^ 0x5A5A);
        pl.data = suh_src;
        RadLayout L0, L1;
        RadParam pp_lay[3] = { RAD_INT("M", 16), RAD_INT("K", K), RAD_INT("planes", 4) };
        check(rf->layout(params(16, N, K, "3", "mad", "f16"), 6, KTQI_OPD_SUH, &enc, &sel, &pl, 1, &L0) == RAD_OK,
              "V: ktqi_dense suh layout");
        check(rp->layout(pp_lay, 3, KTQI_PREP_S0 + 3, &enc, &sel, &pl, 1, &L1) == RAD_OK,
              "V: ktqi_nt_prep s3 layout");
        check(strcmp(L0.tag, L1.tag) == 0 && L0.dtype == L1.dtype && L0.bytes == L1.bytes && L0.align == L1.align,
              "V: ktqi_nt_prep layout matches ktqi_dense ktqi.f16.vec");
        check(rp->relayout(pp_lay, 3, KTQI_PREP_S0 + 3, &enc, &sel, &pl, 1, suh_dst, L1.bytes) == RAD_OK &&
              memcmp(suh_src, suh_dst, (size_t)K * 2) == 0, "V: ktqi_nt_prep relayout round-trip");
        pl.data = suh_bk;
        check(rp->unrelayout(pp_lay, 3, KTQI_PREP_S0 + 3, &enc, &sel, suh_dst, L1.bytes, &pl, 1) == RAD_OK &&
              memcmp(suh_src, suh_bk, (size_t)K * 2) == 0, "V: ktqi_nt_prep unrelayout round-trip");
        check(rp->layout(pp_lay, 3, KTQI_PREP_X, &enc, &sel, &pl, 1, &L1) == RAD_E_UNSUPPORTED,
              "V: ktqi_nt_prep layout refuses non-weight operand");
        free(suh_src); free(suh_dst); free(suh_bk);

        /* opd_shape check */
        RadOpdDesc d;
        check(rp->opd_shape(pp_lay, 3, KTQI_PREP_OUT, &d) == RAD_OK && d.dtype == RAD_F16 &&
              d.shape[0] == 16 && d.shape[1] == 4 * K, "V: ktqi_nt_prep opd_shape out");
        check(rp->opd_shape(pp_lay, 3, KTQI_PREP_S0 + 3, &d) == RAD_OK && !(d.flags & RAD_OPD_F_ABSENT),
              "V: ktqi_nt_prep opd_shape s3 present");
        check(rp->opd_shape(pp_lay, 3, KTQI_PREP_S0 + 4, &d) == RAD_OK && (d.flags & RAD_OPD_F_ABSENT),
              "V: ktqi_nt_prep opd_shape s4 absent when planes=4");

        /* ktqi_nt_prep launch dispatch, chain forwarding, and refusals */
        const int64_t T = 16;
        void* x   = amalloc((size_t)(T * K * 2));
        void* out = amalloc((size_t)(T * 6 * K * 2));
        void* sv[6];
        for (int i = 0; i < 6; ++i) sv[i] = amalloc((size_t)K * 2);
        RadTensor tp[KTQI_PREP_N_OPD];
        memset(tp, 0, sizeof tp);
        tp[KTQI_PREP_X].data = x; tp[KTQI_PREP_X].dtype = RAD_BF16; tp[KTQI_PREP_X].rank = 2;
        tp[KTQI_PREP_X].shape[0] = T; tp[KTQI_PREP_X].shape[1] = K; tp[KTQI_PREP_X].stride[0] = K; tp[KTQI_PREP_X].stride[1] = 1;
        for (int i = 0; i < 6; ++i) {
            tp[KTQI_PREP_S0 + i].data = sv[i]; tp[KTQI_PREP_S0 + i].dtype = RAD_F16; tp[KTQI_PREP_S0 + i].rank = 2;
            tp[KTQI_PREP_S0 + i].shape[0] = 1; tp[KTQI_PREP_S0 + i].shape[1] = K;
            tp[KTQI_PREP_S0 + i].stride[0] = K; tp[KTQI_PREP_S0 + i].stride[1] = 1;
        }
        tp[KTQI_PREP_OUT].data = out; tp[KTQI_PREP_OUT].dtype = RAD_F16; tp[KTQI_PREP_OUT].rank = 2;
        tp[KTQI_PREP_OUT].shape[0] = T; tp[KTQI_PREP_OUT].shape[1] = 6 * K;
        tp[KTQI_PREP_OUT].stride[0] = 6 * K; tp[KTQI_PREP_OUT].stride[1] = 1;
        RadParam pq[4] = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", 4), RAD_INT("chain", 1) };
        RadArgs ap;
        memset(&ap, 0, sizeof ap);
        ap.p = pq; ap.n_p = 4; ap.t = tp; ap.n_t = KTQI_PREP_N_OPD; ap.world_size = 1;

        reset_calls();
        check(rp->launch(&ap, 0) == RAD_OK && n_prep == 1 && last_prep.M == T && last_prep.K == K &&
              last_prep.planes == 4 && last_prep.out_pitch == 6 * K && last_prep.x_bf16 == 1 &&
              last_prep.chain == 1 && last_prep.s[3] == sv[3] && last_prep.s[4] == NULL,
              "V: ktqi_nt_prep 4 planes bf16 chain=1 dispatches cleanly");
        pq[3] = (RadParam)RAD_INT("chain", 0);
        tp[KTQI_PREP_X].dtype = RAD_F16;
        pq[2] = (RadParam)RAD_INT("planes", 6);
        reset_calls();
        check(rp->launch(&ap, 0) == RAD_OK && n_prep == 1 && last_prep.planes == 6 &&
              last_prep.x_bf16 == 0 && last_prep.chain == 0 && last_prep.s[5] == sv[5],
              "V: ktqi_nt_prep 6 planes f16 chain=0 dispatches cleanly");

        /* Refusals */
        tp[KTQI_PREP_S0 + 5].data = NULL;
        check(rp->launch(&ap, 0) == RAD_E_SHAPE, "V: ktqi_nt_prep missing scale vector refused");
        tp[KTQI_PREP_S0 + 5].data = sv[5];
        tp[KTQI_PREP_OUT].dtype = RAD_BF16;
        check(rp->launch(&ap, 0) == RAD_E_DTYPE, "V: ktqi_nt_prep non-f16 out refused");
        tp[KTQI_PREP_OUT].dtype = RAD_F16;
        tp[KTQI_PREP_OUT].stride[0] = 6 * K + 4;
        check(rp->launch(&ap, 0) == RAD_E_SHAPE, "V: ktqi_nt_prep unaligned out stride refused");
        tp[KTQI_PREP_OUT].stride[0] = 6 * K;
        tp[KTQI_PREP_OUT].data = (char*)out + 8;
        check(rp->launch(&ap, 0) == RAD_E_ALIGN, "V: ktqi_nt_prep 8-B aligned out ptr refused");
        tp[KTQI_PREP_OUT].data = out;

        /* 3. ktqi_dense consumer aq_f16 dispatch across act=f16 (T=1..2048), stacked, and act=a8g128. */
        {
            const int64_t Ts[] = { 1, 16, 17, 64, 129, 512, 2048 };
            for (int ti = 0; ti < (int)(sizeof Ts / sizeof Ts[0]); ++ti) {
                const int64_t curT = Ts[ti];
                Ops o;
                RadParam dp[8];
                RadTensor t7[7];
                RadArgs ad;
                const int64_t ld = 4 * K;
                void* pbuf = amalloc((size_t)(curT * ld * 2));
                make_ops(&o, curT, N, K, 48, 0, RAD_BF16);
                memcpy(dp, params(2048, N, K, "3", "mad", "f16"), 6 * sizeof(RadParam));
                dp[6] = (RadParam)RAD_INT("aq_plane", 2);
                dp[7] = (RadParam)RAD_INT("aq_planes", 4);
                memcpy(t7, o.t, 6 * sizeof(RadTensor));
                memset(&t7[6], 0, sizeof t7[6]);
                t7[6].data = pbuf; t7[6].dtype = RAD_F16; t7[6].rank = 2;
                t7[6].shape[0] = curT; t7[6].shape[1] = ld; t7[6].stride[0] = ld; t7[6].stride[1] = 1;
                memset(&ad, 0, sizeof ad);
                ad.p = dp; ad.n_p = 8; ad.t = t7; ad.n_t = 7; ad.world_size = 1;
                ad.scratch_bytes = rf->scratch(&ad);
                o.scratch = amalloc((size_t)ad.scratch_bytes);
                ad.scratch = o.scratch;
                reset_calls();
                const int rc = rf->launch(&ad, 0);
                check(rc == RAD_OK && n_nt[3] == 1 && last_nt.xr_ext == 1 &&
                      last_nt.g.xr == (char*)pbuf + 2 * K * 2 && last_nt.g.xr_pitch == ld &&
                      (curT >= KTQR4D_T2_MIN ? last_nt.g.raw != NULL : last_nt.g.raw == NULL),
                      "V: ktqi_dense f16 aq_f16 dispatches with xr_ext=1 and exact plane offset");
                free(pbuf);
                free_ops(&o);
            }

            /* Stacked weight (suh1) consuming planes 1..2 of 3, and out-of-bounds plane 2..3 refused. */
            {
                Ops o;
                RadParam dp[8];
                RadTensor t7[7];
                RadArgs ad;
                const int64_t ld = 3 * K;
                void* pbuf = amalloc((size_t)(16 * ld * 2));
                make_ops(&o, 16, N, K, 48, 1, RAD_BF16);
                memcpy(dp, params(16, N, K, "3", "mad", "f16"), 6 * sizeof(RadParam));
                dp[6] = (RadParam)RAD_INT("aq_plane", 1);
                dp[7] = (RadParam)RAD_INT("aq_planes", 3);
                memcpy(t7, o.t, 6 * sizeof(RadTensor));
                memset(&t7[6], 0, sizeof t7[6]);
                t7[6].data = pbuf; t7[6].dtype = RAD_F16; t7[6].rank = 2;
                t7[6].shape[0] = 16; t7[6].shape[1] = ld; t7[6].stride[0] = ld; t7[6].stride[1] = 1;
                memset(&ad, 0, sizeof ad);
                ad.p = dp; ad.n_p = 8; ad.t = t7; ad.n_t = 7; ad.world_size = 1;
                ad.scratch_bytes = rf->scratch(&ad);
                o.scratch = amalloc((size_t)ad.scratch_bytes);
                ad.scratch = o.scratch;
                reset_calls();
                check(rf->launch(&ad, 0) == RAD_OK && n_nt[3] == 1 && last_nt.xr_ext == 1 &&
                      last_nt.g.xr == (char*)pbuf + K * 2,
                      "V: stacked ktqi_dense accepts aq_f16 planes 1..2 of 3");
                dp[6] = (RadParam)RAD_INT("aq_plane", 2);
                reset_calls();
                check(rf->launch(&ad, 0) == RAD_E_SHAPE && n_nt[3] == 0,
                      "V: stacked ktqi_dense refuses aq_f16 plane 2 of 3");
                free(pbuf);
                free_ops(&o);
            }

            /* act=a8g128: aq_f16 accepted at T=2,16 (and T=32 when int8_verify=0), refused at T=32 int8_verify=1 and T=129. */
            {
                const int64_t ld = 4 * K;
                const int64_t cases[][3] = {
                    { 2,   0, 1 },
                    { 16,  1, 1 },
                    { 32,  0, 1 },
                    { 32,  1, 0 },
                    { 129, 0, 0 },
                    { 129, 1, 0 },
                };
                for (int ci = 0; ci < 6; ++ci) {
                    const int64_t curT = cases[ci][0];
                    const int i8v = (int)cases[ci][1];
                    const int want_ok = (int)cases[ci][2];
                    Ops o;
                    RadParam dp[9];
                    RadTensor t7[7];
                    RadArgs ad;
                    void* pbuf = amalloc((size_t)(curT * ld * 2));
                    make_ops(&o, curT, N, K, 48, 0, RAD_BF16);
                    memcpy(dp, params(256, N, K, "3", "mad", "a8g128"), 6 * sizeof(RadParam));
                    dp[6] = (RadParam)RAD_INT("int8_verify", i8v);
                    dp[7] = (RadParam)RAD_INT("aq_plane", 0);
                    dp[8] = (RadParam)RAD_INT("aq_planes", 4);
                    memcpy(t7, o.t, 6 * sizeof(RadTensor));
                    memset(&t7[6], 0, sizeof t7[6]);
                    t7[6].data = pbuf; t7[6].dtype = RAD_F16; t7[6].rank = 2;
                    t7[6].shape[0] = curT; t7[6].shape[1] = ld; t7[6].stride[0] = ld; t7[6].stride[1] = 1;
                    memset(&ad, 0, sizeof ad);
                    ad.p = dp; ad.n_p = 9; ad.t = t7; ad.n_t = 7; ad.world_size = 1;
                    ad.scratch_bytes = ra->scratch(&ad);
                    o.scratch = amalloc((size_t)ad.scratch_bytes);
                    ad.scratch = o.scratch;
                    reset_calls();
                    const int rc = ra->launch(&ad, 0);
                    if (want_ok) {
                        check(rc == RAD_OK && n_nt[3] == 1 && n_mad == 0 && n_actq == 0 &&
                              last_nt.xr_ext == 1 && last_nt.g.raw == NULL,
                              "V: a8g128 accepts aq_f16 in f16 band with raw=0");
                    } else {
                        check(rc == RAD_E_SHAPE && n_nt[3] == 0 && n_actq == 0,
                              "V: a8g128 refuses aq_f16 in int8_verify / A8 prefill bands");
                    }
                    free(pbuf);
                    free_ops(&o);
                }
            }
        }

        free(x); free(out);
        for (int i = 0; i < 6; ++i) free(sv[i]);
    }

    printf("V narrow ks & ktqi_nt_prep: %d checks\n", CHECKS - n0);
}

int main(void) {
    test_codebook();
    test_i8plane();
    test_f16plane();
    test_act();
    test_a8_math();
    test_plan();
    test_dispatch();
    test_aq();
    test_refusals();
    test_mad();
    test_row_flags();
    test_nt_uneven_spans();
    test_moe_width_sharded();
    test_dual_read_compat();
    test_moe_qwen4_dispatch();
    test_kfd_guard_and_env_cache();
    test_issue_257_opts_ksplit_validation();
    test_issue_306_audit_fixes();
    test_narrow_ks_and_nt_prep();
    if (CHECKS == 0) { printf("KTQI TWOPASS HOST TEST FAIL (0 checks)\n"); return 1; }
    printf("KTQI TWOPASS HOST TEST %s (%d checks", FAILS ? "FAIL" : "PASS", CHECKS);
    if (FAILS) printf(", %d failed", FAILS);
    printf(")\n");
    return FAILS != 0;
}
