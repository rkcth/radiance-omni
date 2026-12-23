/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi_moe_dev.h -- what the routed-expert ops' host side (moe.c) hands their device side (ktqi_moe.hip.h): the GEMM's
 * argument block (ktqi_dev.h: the class records are the expert TABLES here) and the unit table. By value (< 512 B). */
#ifndef KTQI_MOE_DEV_H
#define KTQI_MOE_DEV_H

#include "ktqi_dev.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A UNIT is one workgroup row of the GEMM grid: up to `rw` consecutive sorted rows of one expert's run. The units kernel
 * writes the table from expert_offset at the start of every launch: units[0] the count, unit u at units[4 + 4 u] =
 * { expert, first row, end row, 0 }. */
#define KTQI_MOE_UNIT_HEAD 4
static inline int64_t ktqi_moe_max_units(int64_t T, int64_t n_expert, int64_t rw) {
    if (T <= 0 || rw <= 0) return 0;
    if (n_expert <= 0) return (T + rw - 1) / rw;
    return T <= n_expert ? T : n_expert + (T - n_expert) / rw;
}
static inline int64_t ktqi_moe_unit_bytes(int64_t T, int64_t n_expert, int64_t rw) {
    return ((KTQI_MOE_UNIT_HEAD + 4 * ktqi_moe_max_units(T, n_expert, rw)) * 4 + 255) / 256 * 256;
}
/* rows a unit: the decode form (one 16-row tile a workgroup, direct LDS run resolution without a units launch) up to
 * KTQI_MOE_DEC_TOK tokens a pass (or KTQI_MOE_DEC_TOK_SPARSE for high-expert-count MoEs with n_expert >=
 * KTQI_MOE_SPARSE_EXPERTS where average rows per expert stays low across verify batches), the prefill form past it.
 * gate_up uses KTQI_MOE_GU_MT = 2 tiles to stay inside the gfx1201 VGPR budget with 0 spills and <= 64 KiB LDS;
 * down keeps KTQI_MOE_MT = 4. */
#define KTQI_MOE_DEC_TOK 16
#define KTQI_MOE_DEC_TOK_SPARSE 64
#define KTQI_MOE_SPARSE_EXPERTS 128
#define KTQI_MOE_MT 4
#define KTQI_MOE_GU_MT 2
#ifndef KTQI_MOE_DOT_ROWS
#define KTQI_MOE_DOT_ROWS 2
#endif
#define KTQI_MOE_KS_MAX_WGS 512
#define KTQI_MOE_KS_MAX_WGS_GU 256
#define KTQI_MOE_KS_PART_BYTES(mats, wgs) \
    ((((int64_t)(wgs) * (int64_t)(mats) * KTQI_MOE_DOT_ROWS * 128 * 4) + 255) / 256 * 256)
#define KTQI_MOE_F16_KS_PART_BYTES(mats, wgs) \
    ((((int64_t)(wgs) * (int64_t)(mats) * 16 * 128 * 4) + 255) / 256 * 256)
static inline int ktqi_moe_rw_for_exp(int64_t T, int64_t top_k, int64_t n_expert, int gate_up) {
    const int64_t rows = (T + top_k - 1) / top_k;
    const int64_t dec_tok = n_expert >= KTQI_MOE_SPARSE_EXPERTS ? KTQI_MOE_DEC_TOK_SPARSE : KTQI_MOE_DEC_TOK;
    if (rows <= dec_tok) return 16;
    /* Density-aware guard for 128/256/512-expert MoEs: when average rows per expert stays <= 2
     * (T <= 2 * n_expert, capped at 256 tokens), keep the rw=16 direct form instead of jumping
     * prematurely to MT=4 prefill tiles with mostly empty rows. */
    if (n_expert >= KTQI_MOE_SPARSE_EXPERTS && rows <= 256 && T <= 2 * n_expert) return 16;
    return 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
}
/* The prefill form on the int8 tile alone (KTQI_MOE_MODE_I8: moe_auto_pick's choice for long passes, no dot_run beside it):
 * more 16-row tiles a unit -- moe_i8_pass decodes a 128-feature block of the expert's weight once a unit and feeds every tile
 * of the unit from it, and a row's sums do not depend on the unit it lands in (the same bits). A 2048-token pass routes
 * ~128 rows to an expert at top_k 8 of 128: at 2 tiles gate_up decoded each expert's weight four times over. moe.c takes
 * them from a pass that routes ktqi_moe_rw_for_exp's rows to an expert on average (shorter runs fill one or two tiles, and the
 * wider kernel ran those 1-2 % slower: R9700, 256 tokens over 128 experts). R9700, gate_up at 2048 tokens: x0.77-0.85 at
 * Gemma-4-26B-A4B's, Hy4-flash's expert-parallel and Ling's shapes, x0.87-0.93 at Qwen3.5-MoE's and the width-sharded ones. */
#ifndef KTQI_MOE_I8_MT
#define KTQI_MOE_I8_MT KTQI_MOE_MT   /* down / up: 8 tiles ran x1.03-1.55 slower (9070 XT, Gemma-4 26B-A4B shapes; 7 spills at 6 waves an EU) */
#endif
#ifndef KTQI_MOE_I8_GU_MT
#define KTQI_MOE_I8_GU_MT 4
#endif
#ifndef KTQI_MOE_I8_UP_MT6
#define KTQI_MOE_I8_UP_MT6 6
#endif
#ifndef KTQI_MOE_I8_BM128_MT
#define KTQI_MOE_I8_BM128_MT 8
#endif
#ifndef KTQI_MOE_BM128_MULT_DEFAULT
#define KTQI_MOE_BM128_MULT_DEFAULT 64
#endif
#ifndef KTQI_MOE_UP_RW_DEFAULT_MIN_T
#define KTQI_MOE_UP_RW_DEFAULT_MIN_T 32768
#endif
static inline int ktqi_moe_rw_i8(int gate_up) { return 16 * (gate_up ? KTQI_MOE_I8_GU_MT : KTQI_MOE_I8_MT); }
static inline int ktqi_moe_rw_i8_up_mt6(void) { return 16 * KTQI_MOE_I8_UP_MT6; }
static inline int ktqi_moe_rw_i8_bm128(void) { return 16 * KTQI_MOE_I8_BM128_MT; }
/* LDS bytes of the int8 prefill tile at rw rows a unit:
 *   gate_up (mats == 2, rw == 64, !SSUH): single-buffered [2][64][136] B + [2][64] f32 = 17,920 B (17.5 KiB).
 *   down / up (mats == 1, rw == 64): double-buffered [2][1][64][136] B + [2][1][64] f32 = 17,920 B (17.5 KiB).
 *   up (mats == 1, rw == 96, NPW=1, MT=6): double-buffered [2][1][96][136] B + [2][1][96] f32 = 26,880 B (26.25 KiB).
 *   down / up (mats == 1, rw == 128, NPW=1, MT=8): single-buffered [1][1][128][136] B + [1][1][128] f32 = 17,920 B (17.5 KiB). */
#define KTQI_MOE_I8_LDS(mats, rw) \
    ((size_t)(((mats) == 2 || (rw) >= 128) ? 1 : 2) * (size_t)((rw) >= 128 ? 1 : (mats)) * (size_t)(rw) * (136 + 4))

#define KTQI_A8_ROW_BYTES(K) (((int64_t)(K) + 4 * ((int64_t)(K) / 128) + 255) / 256 * 256)

enum {
    KTQI_MOE_MODE_AUTO = 0,
    KTQI_MOE_MODE_F16  = 1,
    KTQI_MOE_MODE_DOT  = 2,
    KTQI_MOE_MODE_I8   = 3
};

typedef struct KtqiMoeBase {
    Ktqr4dGemm g;        /* g.cls[c]: class c's tables (codes = the records, tiles k-major); g.xr the rotated rows */
    int32_t    m;        /* rate m / 16 */
    int32_t    cb;       /* KTQI_CB_* */
    int32_t    ksn;      /* K-split slices */
    float*     part;     /* K-split partial sums (aliased as ovf for down_gather) */
    unsigned*  kctr;     /* K-split arrival counters (aliased as acc_i32 for down_gather) */
} KtqiMoeBase;

#define KTQI_MOE_ACC_SCALE 32768.0f
#define KTQI_MOE_ACC_INV_SCALE (1.0f / 32768.0f)
#define KTQI_MOE_ACC_LIMIT 8192.0f
#define KTQI_MOE_OVF_MAX 65536u
#define KTQI_MOE_OVF_HDR_BYTES 256u

typedef struct KtqiMoeOvf {
    int32_t tok;
    int32_t col;
    float   val;
} KtqiMoeOvf;

static inline int64_t ktqi_moe_acc_bytes(int64_t M, int64_t N) {
    return (M * N * 4 + 255) / 256 * 256;
}
static inline int64_t ktqi_moe_ovf_bytes(void) {
    return (int64_t)KTQI_MOE_OVF_HDR_BYTES + (int64_t)KTQI_MOE_OVF_MAX * (int64_t)sizeof(KtqiMoeOvf);
}

typedef struct KtqiMoeFinalize {
    const int32_t*  acc_i32;
    const void*     ovf;
    const uint16_t* sh;
    const uint16_t* sg;
    uint16_t*       y;
    const uint16_t* inj;
    uint16_t*       hc_h;
    int64_t         sh_pitch;
    int64_t         sg_pitch;
    int64_t         y_pitch;
    int64_t         inj_pitch;
    int64_t         hc_pitch;
    int32_t         M;
    int32_t         N;
    int32_t         hc;
    int32_t         sig;
} KtqiMoeFinalize;

typedef struct KtqiMoe {
    KtqiMoeBase q;
    int32_t*    units;      /* the unit table (prefill scratch) */
    int32_t     rw;         /* rows a unit: 16 (decode form) or 16 KTQI_MOE_MT (prefill form) */
    int32_t     max_units;  /* grid.y */
    uint32_t    inv_k;      /* precomputed reciprocal for slot / top_k via __umulhi (0 when top_k == 1) */
    uint32_t    xr_stride;  /* per-row byte stride in p.xr */
    uint8_t     gate_up;    /* 1 gate_up (two matrices a workgroup, h out), 0 otherwise */
    uint8_t     up;         /* 1 moe_ktq_up (one matrix, relu2, f16 h out), 0 otherwise */
    uint8_t     rot;        /* the op rotates its input (0: down with h_rot = 1, xr is h itself) */
    uint8_t     chain;      /* kernel chaining (1: emit r4dchain forms at decode/verify heights) */
    uint8_t     moe_mode;   /* KTQI_MOE_MODE_* (from KTQI_MOE_MODE env var) */
    uint8_t     h_a8;       /* 1: down reads fused a8g128 (aq + sa + mad bs) directly from h and skips moe_prep */
    uint8_t     acc_gather; /* 1: moe_ktq_down_gather deterministic int32 fixed-point gather mode */
    uint8_t     ew_f32;     /* down_gather: 1=f32 ew, 0=bf16; gate_up/up prefill: 1=allow shared-suh fast path */
    const void* ew;         /* down_gather: routing weights [M, top_k]; gate_up/up prefill: ssuh_flag device slot */
    int32_t     ew_pitch;   /* down_gather: row pitch of ew; gate_up/up prefill: ssuh_gen generation counter */
    int32_t     M_tok;      /* token count M for down_gather */
} KtqiMoe;

/* moe_ktq_down_gather aliases kctr/part (ksn == 1 on down_gather) and keeps sizeof(KtqiMoe) <= 512 B
 * so explicit + 256 B ROCm implicit kernargs fit inside the 768-byte AQL HSA kernarg limit. */
#if defined(__HIP__) || defined(__HIPCC__)
#define KTQI_MOE_HD __host__ __device__
#else
#define KTQI_MOE_HD
#endif
static KTQI_MOE_HD inline int ktqi_moe_acc_gather(const KtqiMoe* a) { return a->acc_gather != 0; }
static KTQI_MOE_HD inline int ktqi_moe_acc_zero(const KtqiMoe* a) { return a->acc_gather == 1; }
static KTQI_MOE_HD inline const void* ktqi_moe_ew(const KtqiMoe* a) { return a->ew; }
static KTQI_MOE_HD inline int64_t ktqi_moe_ew_pitch(const KtqiMoe* a) { return (int64_t)a->ew_pitch; }
static KTQI_MOE_HD inline int ktqi_moe_ew_f32(const KtqiMoe* a) { return a->ew_f32 != 0; }
static KTQI_MOE_HD inline int32_t* ktqi_moe_acc_i32(const KtqiMoe* a) { return (int32_t*)a->q.kctr; }
static KTQI_MOE_HD inline void* ktqi_moe_ovf(const KtqiMoe* a) { return (void*)a->q.part; }
static KTQI_MOE_HD inline int32_t ktqi_moe_M_tok(const KtqiMoe* a) { return a->M_tok; }
static KTQI_MOE_HD inline int ktqi_moe_shared_suh(const KtqiMoe* a) {
    return a->acc_gather ? 0 : (a->ew_f32 != 0);
}
static KTQI_MOE_HD inline unsigned* ktqi_moe_ssuh_flag(const KtqiMoe* a) {
    return a->acc_gather ? (unsigned*)0 : (unsigned*)a->ew;
}
static KTQI_MOE_HD inline uint32_t ktqi_moe_ssuh_gen(const KtqiMoe* a) {
    return a->acc_gather ? 0u : (uint32_t)a->ew_pitch;
}
#undef KTQI_MOE_HD

/* The launch (mad, the one codebook; ktqi_moe_mad_*.hip): decode runs prep (when rot != 0 or a8) + GEMM with
 * direct LDS run resolution; prefill runs units + prep + GEMM. RAD_OK or a negative RAD_E_*; never allocates or
 * synchronises. */
int ktqi_launch_moe_mad(const KtqiMoe* a, void* stream);
int ktqi_launch_moe_finalize(const KtqiMoeFinalize* f, void* stream);
void ktqi_moe_ssuh_freed(const void* base, int64_t bytes);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_MOE_DEV_H */
