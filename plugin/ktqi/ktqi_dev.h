/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi_dev.h -- what ktqi's host side (nt.c) hands its device side (ktqi_nt_cb*.hip): the dense GEMM's argument
 * block (ktqr4d_dev.h: the dense op's fields) and the rate. Passed by value (< 768 B). */
#ifndef KTQI_DEV_H
#define KTQI_DEV_H

#include "ktqr4d_dev.h"

#ifdef __cplusplus
extern "C" {
#endif

/* KS's rows: the decode form's (T <= 16, one 16-row tile a workgroup) and the staged-slab form's past it (workgroup rows
 * of KTQR4D_NT_MT tiles: the speculative verify's rows, up to the A8 path's threshold) */
#define KTQI_KS_MAX_ROWS 128
#define KTQI_KS_SLAB_ROWS 64   /* the staged-slab form's rows a workgroup (16 KTQR4D_NT_MT, ktqi_nt.hip.h) */

typedef struct KtqiGemm {
    Ktqr4dDenseGemm g; /* cls[0] the weight: codes = the record in tile order (k-major, nt.c's relayout) */
    int32_t     m;   /* rate m / 16 */
    int32_t     cb;  /* KTQI_CB_* */
    /* KS (T <= KTQI_KS_MAX_ROWS): the K split across workgroups. ksn slices (1: off), grid.z the slice; each workgroup
     * writes its raw f32 sums [ksn][T][N] to part (scratch past the GSCR region), the last of a column block's ksn to
     * arrive (ctr, the launch's stream's counter block, zero at entry and reset by that workgroup) sums them in slice
     * order and runs the epilogue. nt.c sets ksn and part (ktqi_ks_slices), the device side's launch kctr. */
    int32_t     ksn;
    float*      part;
    unsigned*   kctr;
    int32_t     r16;   /* the weight's rows in R16 order: output s is stored at row ktqi_r16_row(s, N) (nt.c, the layout dtype) */
    /* the mad GEMV's rows from the producer (AQ form xb, ktqi_abi.h version 4), or null (the GEMV quantises them):
     * row t at xq + t xq_ld bytes, this weight's first plane xq_plane (ktqi_aq_xb_plane_bytes(K) each) */
    const unsigned char* xq;
    int64_t     xq_ld;
    int32_t     xq_plane;
    int32_t     chain; /* kernel chaining (1: emit r4dchain forms at decode/verify heights) */
    int32_t     i8;    /* INT8 VERIFY (opt-in, nt.c): nt_pass_i8 on the A8 path's int8 rows (a8g128 mad, KTQI_AQ_I8V_MIN_ROWS .. KTQI_KS_MAX_ROWS rows) */
    /* ... its rows: matrix 0's int8 row t at i8x + t i8_ld, matrix 1's (a stacked weight's second half) i8_mx on, the f32
     * scales of matrix i at i8_so + i i8_ms from matrix 0's int8 row. A producer's (AQ, the int8 form: nt.c) or, i8x null,
     * the launch's own (ktqi_nt_prep8_kernel into the region; ktqi_launch_t sets them). */
    const unsigned char* i8x;
    int64_t     i8_ld, i8_mx, i8_so, i8_ms;
    /* a row span (ktqi_abi.h version 9): the record's 16-row tiles a k step (the whole weight's), codes and svh already at
     * the span's first row; 0: N / 16 (the launch is the whole weight) */
    int32_t     cnt;
    int32_t     xr_ext;   /* 1: g.xr already holds pre-rotated f16 plane(s) from ktqi_nt_prep (skip internal prep/GSCR) */
    const void* kctr_key; /* optional base output key for sequential row-sliced launches (0: use g.y) */
} KtqiGemm;

/* Single-read multi-suh f16 input rotation (ktqi_nt_prep): reads x [M, K] (bf16/f16) once per (row, 128-K block)
 * and writes up to 6 rotated f16 planes [M, planes * K] for shared-input ktqi_dense consumers. */
typedef struct KtqiPrepArgs {
    const void* x;
    const void* s[6];
    void*       out;
    int64_t     x_pitch;   /* elements */
    int64_t     out_pitch; /* f16 elements */
    int32_t     M;
    int32_t     K;
    int32_t     planes;
    int32_t     x_bf16;
    int32_t     chain;
    int32_t     pad_;
} KtqiPrepArgs;

int ktqi_launch_nt_prep(const KtqiPrepArgs* a, void* stream);

/* Dense launch (codebook mad; ktqi_nt_mad_int.hip and ktqi_nt_mad_frac.hip). Returns RAD_OK or a
 * negative RAD_E_*; never allocates or synchronizes. npw: column tiles per wave (1, 2, 4). */
int ktqi_launch_nt_mad(const KtqiGemm* a, int npw, void* stream);

/* The byte-sum GEMV (ktqi_mad.hip.h; mad, act a8g128, 1 .. 8 rows): the rows quantised into g.xr, per matrix (2 for a
 * stacked gate_up) and row ktqi_mad_row_bytes(K): xb int32 [K], sa f32 [K / 128], bias int32 [K / 128][2] (256-B
 * aligned rows). KS as the decode form's (ksn, part past the rows). npw: KTQI_MAD_NPW of the build. */
#define KTQI_MAD_ROW_BYTES(K) ((4 * (int64_t)(K) + 12 * ((int64_t)(K) / 128) + 255) / 256 * 256)   /* device side too */
static inline int64_t ktqi_mad_row_bytes(int64_t K) { return KTQI_MAD_ROW_BYTES(K); }
int ktqi_launch_mad_gemv(const KtqiGemm* a, int npw, void* stream);
void ktqi_nt_freed(const void* base, int64_t bytes);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_DEV_H */
