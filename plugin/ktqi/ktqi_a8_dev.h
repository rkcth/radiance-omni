/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi_a8_dev.h -- what ktqi's host side (nt.c) hands the two-pass paths' device side: the A8 path (ktqi_a8_prep.hip,
 * ktqi_a8_gemm.hip; ktqi_a8.h): one plain argument block, passed by value (< 768 B), and their launches. No radiance
 * types cross this line. */
#ifndef KTQI_A8_DEV_H
#define KTQI_A8_DEV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtqiA8Args {
    const void*  x;         /* a [M][x_pitch] f16 | bf16 */
    const void*  codes;     /* the record in tile order (k-major, nt.c's relayout) */
    const void*  suh;       /* f16 [K] */
    const void*  suh1;      /* f16 [K], the up half's (stacked gate_up), or null */
    const void*  svh;       /* f16 [N] */
    void*        y;         /* [M][y_pitch] of y_dt */
    int8_t*      aq;        /* the arena (ktqi_a8.h KtqiA8Plan at M): int8 [mats][M][K] */
    float*       sa;        /* f32 [mats][M][K / 128] */
    int8_t*      wq;        /* the chunk's int8 plane [nc / 16][K / 64][1024] */
    int64_t      x_pitch, y_pitch;   /* elements */
    int32_t      M, N, K;   /* real rows; the weight [N, K] */
    int32_t      m;         /* rate m / 16 */
    int32_t      group;     /* inputs an activation scale (128 .. K, dividing K) */
    int32_t      mats;      /* 2 with suh1, else 1 */
    int32_t      x_bf16;    /* a is bf16 (else f16) */
    int32_t      y_dt;      /* 0 bf16, 1 f32, 2 f16 */
    int32_t      c0, nc;    /* the current column chunk [c0, c0 + nc), both multiples of 128 */
    int32_t      cb;        /* KTQI_CB_*: mad (the int8 plane's index and step) */
    /* A8: where the GEMM reads the activation planes -- row pitches (int8 elements of aq, floats of sa) and the second
     * plane's offset (a stacked gate_up's suh.1). 0: the arena's own [mats][M][K] / [mats][M][K / 128] (actq's). AQ
     * (ktqi_abi.h version 3): the producer's packed rows, aq / sa at this weight's first plane. a_ld set: a multiple
     * of 16 -- the tile reads the rows 16 bytes at a time (stage8_load); other pitches are refused. */
    int64_t      a_ld, a_ms, sa_ld, sa_ms;
} KtqiA8Args;

/* ktqi_actq (AQ): x [M, K] for up to six consumers' input scales s[i] -> out, packed per row as [planes][K] int8 then
 * [planes][K / 128] f32 (out_ld bytes a row) -- each plane the A8 path's own a8g128 quantisation (ktqi_a8_actq) of x,
 * or of the producer stage `pre` (KTQI_AQ_PRE_*, ktqi_abi.h) applied to x: rmsnorm (gain g, eps, wadd), silu_mul /
 * gelu_mul / swiglu_clamped (x [M, 2K], gate first; swiglu_clamped uses limit), mul / sigmoid_mul (x and x2); its
 * bf16 value also to h when h is set. */
typedef struct KtqiAqArgs {
    const void*  x;          /* [M][x_pitch] f16 | bf16 (bf16 for every pre but none) */
    const void*  s[6];       /* f16 [K] each, up to KTQI_AQ_MAX_PLANES (6) planes */
    uint8_t*     out;
    const void*  x2;         /* pre mul / sigmoid_mul: bf16 [M][x2_pitch] */
    const void*  g;          /* pre rmsnorm: the gain, f32 (g_f32) | bf16 [K] */
    void*        h;          /* optional: bf16 [M][h_pitch], the pre stage's value */
    int64_t      x_pitch, out_ld, x2_pitch, h_pitch;
    float        eps, wadd, limit, post_eps;
    int32_t      M, K, planes, x_bf16, pre, g_f32;
    int32_t      form;       /* KTQI_AQ_FORM_* (ktqi_abi.h): int8 planes, or xb (the mad GEMV's rows; version 4) */
    int32_t      chain;      /* kernel chaining (1: emit r4dchain forms at decode/verify heights) */
    /* version 5, pre rmsnorm: x + res (bf16 [M][res_pitch]) is written to xo ([M][xo_pitch]) and normalised; null: none.
     * rctr: the decode band's arrival counters (a row over several workgroups), set by ktqi_aq_actq */
    const void*  res;
    void*        xo;
    int64_t      res_pitch, xo_pitch;
    unsigned*    rctr;
    int32_t      psplit;     /* pre rmsnorm: a wave a (block, plane) instead of a block's every plane (set by ktqi_aq_actq) */
    /* version 10, pre rmsnorm + res = 1: optional post-norm gain gp ([K] bf16 | f32) applied to res before adding
     * to x, and optional layer scalar scl ([1] bf16 | f32) applied to the residual sum before storing xo and norming. */
    const void*  gp;
    const void*  scl;
    int32_t      gp_f32;
    int32_t      scl_f32;
} KtqiAqArgs;
int ktqi_aq_actq(const KtqiAqArgs* a, void* stream);

/* RAD_OK or a negative RAD_E_* (RAD_E_DEVICE a failed launch, RAD_E_SHAPE a geometry the kernels do not take); stream-
 * ordered, never allocate or synchronise. actq: the rows into aq / sa. wdec8: chunk [c0, c0 + nc) into wq (mad only:
 * the codebook the int8 plane exists for). gemm: the chunk's output columns. */
int ktqi_a8_actq(const KtqiA8Args* a, void* stream);
int ktqi_a8_wdec8(const KtqiA8Args* a, void* stream);
int ktqi_a8_gemm(const KtqiA8Args* a, void* stream);
/* FUSE (mad): wdec8 + gemm of the chunk as one launch, the GEMM's blocks decoding their weight tiles first
 * (ktqi_a8_prep.hip).
 * RAD_E_UNSUPPORTED: not applicable (another codebook, see ktqi_a8_prep.hip) or pinned off by a test -- run the two
 * passes. */
int ktqi_a8_gemmd(const KtqiA8Args* a, void* stream);
void ktqi_a8_freed(const void* base, int64_t bytes);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_A8_DEV_H */
