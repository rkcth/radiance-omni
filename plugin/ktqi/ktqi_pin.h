/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi_pin.h -- test pins: the forms a served engine does not select by itself at a given shape, reachable from the
 * device tests and benches, which compare each fast form with the form it replaces on the same weight.
 *
 * A served engine never calls ktqi_test_pin, so every pin reads 0 and every launch follows the dispatch rules of nt.c,
 * ktqi_nt.hip.h and ktqi_a8_prep.hip. The pins are process-wide and not synchronised: a test sets them between
 * launches, from one thread. A test that loads ktqi.so reaches the setter by dlsym(h, "ktqi_test_pin"); a test that
 * compiles the sources links pin.c. */
#ifndef KTQI_PIN_H
#define KTQI_PIN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    KTQI_PIN_A8_MIN_ROWS = 0,  /* n > 0: the A8 path from n real rows instead of KTQI_A8_MIN_ROWS */
    KTQI_PIN_A8_CHUNK_MB,      /* n > 0: the A8 int8 plane in column chunks of at most n MiB instead of KTQI_A8_CHUNK_BYTES */
    KTQI_PIN_KSPLIT,           /* n > 0: the decode form's K split into n slices (1: unsplit) instead of ks_slices' rule */
    KTQI_PIN_MAD_GEMV_OFF,     /* 1: no byte-sum GEMV (nt_pass's DOT / WMMA forms on the same weight) */
    KTQI_PIN_MAD_GEMV_T,       /* n > 0: the byte-sum GEMV up to n rows (at most 8) at every rate and shape */
    KTQI_PIN_DEC_DOT_OFF,      /* 1: the one-row decode on the WMMA form instead of the v_dot2 form */
    KTQI_PIN_T2_OFF,           /* 1: nt_pass at every row count (no two-pass prefill form) */
    KTQI_PIN_AQ_RES_SPLIT_OFF, /* 1: ktqi_actq's residual rmsnorm one workgroup a row (no arrival counters) */
    KTQI_PIN_A8_FUSE_OFF,      /* 1: the A8 path's two passes (wdec8, then the GEMM) instead of the fused GEMM */
    KTQI_PIN_DEC_PREP,         /* 1: the decode form rotates in each workgroup (GSCR) always, 2: over the rows rotated once always */
    KTQI_PIN_INT8_VERIFY,      /* 1: INT8 VERIFY on (nt.c: int8 rows at KTQI_AQ_I8V_MIN_ROWS .. KTQI_KS_MAX_ROWS rows), 2: off, whatever the declaration's int8_verify says */
    KTQI_PIN_N
};

extern int64_t ktqi_pins[KTQI_PIN_N];

/* Sets one pin (0 restores the served rule). An unknown pin is ignored. */
void ktqi_test_pin(int pin, int64_t value);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_PIN_H */
