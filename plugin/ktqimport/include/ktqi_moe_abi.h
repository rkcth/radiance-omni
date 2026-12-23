/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from Dyluhn/radiance-exl3, modified for KTQ. */
/* ktqi_moe_abi.h -- the interface of KTQ's routed-expert ops, `moe_ktq_gate_up`, `moe_ktq_down`, and `moe_ktq_up`:
 * the gate/up, ungated up, and down projections of a routed mixture of experts whose weights are ktqi records
 * (include/ktqi_encoding.h: the trellis at any rate m / 16 in the format's codebook). Header-only C.
 *
 * LINEAGE. The routing contract, weight tables, and h_rot flag derive from radiance-exl3
 * (Dylan Johnston, Apache-2.0). For KTQ: the weight is the ktqi record (plane `record`, not a uK `codes` plane),
 * so the `dtype` slot carries the format's rate name (ktqi_rate_parse) beside `codebook` "mad", every rate of the
 * format is served (fractional and sub-1 too), and the decode is the format's ONE codebook hook
 * (common/ktqi_decode.h on the host, the rate policy of ktqi_rate.hip.h on the device).
 *
 * ROUTING (radiance's moe_scatter contract, as moe_gemm_q): sorted_tok i32 [>= T] is `token * top_k + slot` grouped by
 * expert, -1 for a dropped slot; expert_offset i32 [n_expert + 1], expert e owns the sorted rows [off[e], off[e + 1]).
 * T is the output's row count (the block issues T = M * top_k).
 *
 * WEIGHT TABLES (RAD_OPD_WTAB): one table a plane a parity class -- the even experts' record, suh, [suh.1,] svh,
 * [gate_up/up: dn_suh,] then after the routing operands the odd experts' (expert e at entry e / 2 of class e % 2). With
 * the odd tables absent (all of them; a null RadTensor.data), one class: expert e at entry e. Every expert of an op has
 * one geometry [N, K], one rate and one codebook (a table takes one encoding).
 *
 * moe_ktq_gate_up: N = 2 W (gate rows [0, W), then up rows), K = hidden. Per sorted row i of expert e, token t =
 *   sorted_tok[i] / top_k:
 *     1. for each half p (gate: suh, up: suh.1): x_p = f16(had(f16(a[t] * s_p)))        (had: ktq_had128)
 *     2. acc_p[n] = sum_k x_p[k] * What_e[p W + n][k]                                   (What: the ktqi decode)
 *     3. o_p = had(acc_p) * svh_e[p W + n]                                              (f32)
 *     4. with `limit` > 0 both sides are clipped first, as the stock block's `swiglu_clamped` clips: o_0 =
 *        min(o_0, limit) (the gate has no lower clip), o_1 = clamp(o_1, -limit, limit); `limit` 0 or absent is no clip
 *     5. h[i][n] = f16(glu(o_0[n]) * o_1[n]), with glu = silu (`g * (1 / (1 + exp(-g)))`, default) or gelu_tanh
 *        (`0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))`)
 *     6. with h_rot = 1: h[i] = f16(had(f16(h[i] * dn_suh_e)))   -- down's step 1, with down's suh of the same expert
 * moe_ktq_up: N = W (ungated up projection), K = hidden. Per sorted row i of expert e, token t = sorted_tok[i] /
 *   top_k:
 *     1. x = f16(had(f16(a[t] * suh_e)))
 *     2. acc[n] = sum_k x[k] * What_e[n][k]
 *     3. o[n] = had(acc)[n] * svh_e[n]
 *     4. h[i][n] = f16(max(0, o[n])^2)                                                  (act = "relu2")
 *     5. with h_rot = 1: h[i] = f16(had(f16(h[i] * dn_suh_e)))
 * moe_ktq_down: N = hidden, K = W. Per sorted row i of expert e:
 *     1. x = f16(had(f16(h[i] * suh_e)))    -- skipped with h_rot = 1 (x = h[i] as given; suh is not read)
 *     2. acc[n] = sum_k x[k] * What_e[n][k]
 *     3. y[i][n] = bf16(had(acc)[n] * svh_e[n])
 * A row i is ZERO in every column when i < off[0], i >= off[n_expert] or sorted_tok[i] < 0. expert_w is not applied (the
 * gather does it). gate_up's and up's `a` is f16 or bf16, one row a TOKEN; down's h is f16, one row a sorted row;
 * gate_up writes f16 [T, N / 2], up writes f16 [T, N], down writes bf16 [T, N].
 *
 * EXPERIMENTAL OFF-CONTRACT MODE (KTQI_MOE_H_A8=1, default 0): When KTQI_MOE_H_A8=1 is set in the environment and
 * ktqi runs in KTQI_MOE_MODE_AUTO or KTQI_MOE_MODE_I8 with h_rot = 1, ktqi_moe_gate_up and ktqi_moe_up write compact
 * quantized a8g128 + MAD byte-sum bias data (int8 aq, f32 sa scales, and i32 MAD biases) in-place into h instead of
 * f16 so ktqi_moe_down skips moe_prep in both dot_run and i8 WMMA paths. This mode is process-coupled between
 * ktqi_moe_gate_up/up and ktqi_moe_down in the same process (both must observe the same env var and mode). Other h
 * readers (such as host references ref_moe_ktqi_* or f16 dumps) are incompatible with KTQI_MOE_H_A8=1.
 *
 * Both sides check KTQI_MOE_IFACE_VERSION; bump it on any change below. */
#ifndef KTQI_MOE_ABI_H
#define KTQI_MOE_ABI_H

#include "rad_abi.h"
#include "rad_plugin.h"
#include "ktqi_encoding.h"

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQI_MOE_IFACE_VERSION 7

#define KTQI_OP_MOE_GU  "moe_ktq_gate_up"
#define KTQI_OP_MOE_DN  "moe_ktq_down"
#define KTQI_OP_MOE_UP  "moe_ktq_up"
#define KTQI_OP_MOE_GU4 "moe_ktq_gate_up_mod4"
#define KTQI_OP_MOE_DN4 "moe_ktq_down_mod4"
#define KTQI_OP_MOE_DNG "moe_ktq_down_gather"
enum {
    KTQI_MOE_GATE_UP = 0,
    KTQI_MOE_DOWN = 1,
    KTQI_MOE_UP = 2,
    KTQI_MOE_GATE_UP4 = 3,
    KTQI_MOE_DOWN4 = 4,
    KTQI_MOE_DOWN_GATHER = 5
};

/* the planes of a class's tables (gate_up reads all five, up drops suh.1, down record / suh / svh) */
enum { KTQI_MP_RECORD = 0, KTQI_MP_SUH = 1, KTQI_MP_SUH1 = 2, KTQI_MP_SVH = 3, KTQI_MP_DN_SUH = 4, KTQI_MP_N = 5 };

/* operand positions */
enum { KTQI_GU_A = 0, KTQI_GU_RECORD = 1, KTQI_GU_SUH = 2, KTQI_GU_SUH1 = 3, KTQI_GU_SVH = 4, KTQI_GU_DN_SUH = 5,
       KTQI_GU_SORTED = 6, KTQI_GU_OFFSET = 7, KTQI_GU_RECORD_ODD = 8, KTQI_GU_SUH_ODD = 9, KTQI_GU_SUH1_ODD = 10,
       KTQI_GU_SVH_ODD = 11, KTQI_GU_DN_SUH_ODD = 12, KTQI_GU_H = 13, KTQI_GU_N_OPD = 14 };
enum { KTQI_DN_H = 0, KTQI_DN_RECORD = 1, KTQI_DN_SUH = 2, KTQI_DN_SVH = 3, KTQI_DN_SORTED = 4, KTQI_DN_OFFSET = 5,
       KTQI_DN_RECORD_ODD = 6, KTQI_DN_SUH_ODD = 7, KTQI_DN_SVH_ODD = 8, KTQI_DN_Y = 9, KTQI_DN_N_OPD = 10 };
enum { KTQI_UP_A = 0, KTQI_UP_RECORD = 1, KTQI_UP_SUH = 2, KTQI_UP_SVH = 3, KTQI_UP_DN_SUH = 4,
       KTQI_UP_SORTED = 5, KTQI_UP_OFFSET = 6, KTQI_UP_RECORD_ODD = 7, KTQI_UP_SUH_ODD = 8,
       KTQI_UP_SVH_ODD = 9, KTQI_UP_DN_SUH_ODD = 10, KTQI_UP_H = 11, KTQI_UP_N_OPD = 12 };
enum { KTQI_GU4_A = 0,
       KTQI_GU4_R0 = 1, KTQI_GU4_S0 = 2, KTQI_GU4_S10 = 3, KTQI_GU4_V0 = 4, KTQI_GU4_D0 = 5,
       KTQI_GU4_SORTED = 6, KTQI_GU4_OFFSET = 7,
       KTQI_GU4_R1 = 8, KTQI_GU4_S1 = 9, KTQI_GU4_S11 = 10, KTQI_GU4_V1 = 11, KTQI_GU4_D1 = 12,
       KTQI_GU4_R2 = 13, KTQI_GU4_S2 = 14, KTQI_GU4_S12 = 15, KTQI_GU4_V2 = 16, KTQI_GU4_D2 = 17,
       KTQI_GU4_R3 = 18, KTQI_GU4_S3 = 19, KTQI_GU4_S13 = 20, KTQI_GU4_V3 = 21, KTQI_GU4_D3 = 22,
       KTQI_GU4_H = 23, KTQI_GU4_N_OPD = 24 };
enum { KTQI_DN4_H = 0,
       KTQI_DN4_R0 = 1, KTQI_DN4_S0 = 2, KTQI_DN4_V0 = 3,
       KTQI_DN4_SORTED = 4, KTQI_DN4_OFFSET = 5,
       KTQI_DN4_R1 = 6, KTQI_DN4_S1 = 7, KTQI_DN4_V1 = 8,
       KTQI_DN4_R2 = 9, KTQI_DN4_S2 = 10, KTQI_DN4_V2 = 11,
       KTQI_DN4_R3 = 12, KTQI_DN4_S3 = 13, KTQI_DN4_V3 = 14,
       KTQI_DN4_Y = 15, KTQI_DN4_N_OPD = 16 };
enum { KTQI_DNG_H = 0, KTQI_DNG_RECORD = 1, KTQI_DNG_SUH = 2, KTQI_DNG_SVH = 3, KTQI_DNG_SORTED = 4,
       KTQI_DNG_OFFSET = 5, KTQI_DNG_RECORD_ODD = 6, KTQI_DNG_SUH_ODD = 7, KTQI_DNG_SVH_ODD = 8,
       KTQI_DNG_EW = 9, KTQI_DNG_Y = 10, KTQI_DNG_SH = 11, KTQI_DNG_SG = 12, KTQI_DNG_INJ = 13,
       KTQI_DNG_HC_H = 14, KTQI_DNG_N_OPD = 15 };

typedef struct KtqiMoePos {
    int x, sorted, offset, y, n_opd;
    int plane[4][KTQI_MP_N];   /* [class][plane] -> operand, -1 for a plane the op has not */
} KtqiMoePos;

static inline const KtqiMoePos* ktqi_moe_positions(int op) {
    static const KtqiMoePos gu = { KTQI_GU_A, KTQI_GU_SORTED, KTQI_GU_OFFSET, KTQI_GU_H, KTQI_GU_N_OPD,
        { { KTQI_GU_RECORD, KTQI_GU_SUH, KTQI_GU_SUH1, KTQI_GU_SVH, KTQI_GU_DN_SUH },
          { KTQI_GU_RECORD_ODD, KTQI_GU_SUH_ODD, KTQI_GU_SUH1_ODD, KTQI_GU_SVH_ODD, KTQI_GU_DN_SUH_ODD },
          { -1, -1, -1, -1, -1 }, { -1, -1, -1, -1, -1 } } };
    static const KtqiMoePos dn = { KTQI_DN_H, KTQI_DN_SORTED, KTQI_DN_OFFSET, KTQI_DN_Y, KTQI_DN_N_OPD,
        { { KTQI_DN_RECORD, KTQI_DN_SUH, -1, KTQI_DN_SVH, -1 },
          { KTQI_DN_RECORD_ODD, KTQI_DN_SUH_ODD, -1, KTQI_DN_SVH_ODD, -1 },
          { -1, -1, -1, -1, -1 }, { -1, -1, -1, -1, -1 } } };
    static const KtqiMoePos up = { KTQI_UP_A, KTQI_UP_SORTED, KTQI_UP_OFFSET, KTQI_UP_H, KTQI_UP_N_OPD,
        { { KTQI_UP_RECORD, KTQI_UP_SUH, -1, KTQI_UP_SVH, KTQI_UP_DN_SUH },
          { KTQI_UP_RECORD_ODD, KTQI_UP_SUH_ODD, -1, KTQI_UP_SVH_ODD, KTQI_UP_DN_SUH_ODD },
          { -1, -1, -1, -1, -1 }, { -1, -1, -1, -1, -1 } } };
    static const KtqiMoePos gu4 = { KTQI_GU4_A, KTQI_GU4_SORTED, KTQI_GU4_OFFSET, KTQI_GU4_H, KTQI_GU4_N_OPD,
        { { KTQI_GU4_R0, KTQI_GU4_S0, KTQI_GU4_S10, KTQI_GU4_V0, KTQI_GU4_D0 },
          { KTQI_GU4_R1, KTQI_GU4_S1, KTQI_GU4_S11, KTQI_GU4_V1, KTQI_GU4_D1 },
          { KTQI_GU4_R2, KTQI_GU4_S2, KTQI_GU4_S12, KTQI_GU4_V2, KTQI_GU4_D2 },
          { KTQI_GU4_R3, KTQI_GU4_S3, KTQI_GU4_S13, KTQI_GU4_V3, KTQI_GU4_D3 } } };
    static const KtqiMoePos dn4 = { KTQI_DN4_H, KTQI_DN4_SORTED, KTQI_DN4_OFFSET, KTQI_DN4_Y, KTQI_DN4_N_OPD,
        { { KTQI_DN4_R0, KTQI_DN4_S0, -1, KTQI_DN4_V0, -1 },
          { KTQI_DN4_R1, KTQI_DN4_S1, -1, KTQI_DN4_V1, -1 },
          { KTQI_DN4_R2, KTQI_DN4_S2, -1, KTQI_DN4_V2, -1 },
          { KTQI_DN4_R3, KTQI_DN4_S3, -1, KTQI_DN4_V3, -1 } } };
    static const KtqiMoePos dng = { KTQI_DNG_H, KTQI_DNG_SORTED, KTQI_DNG_OFFSET, KTQI_DNG_Y, KTQI_DNG_N_OPD,
        { { KTQI_DNG_RECORD, KTQI_DNG_SUH, -1, KTQI_DNG_SVH, -1 },
          { KTQI_DNG_RECORD_ODD, KTQI_DNG_SUH_ODD, -1, KTQI_DNG_SVH_ODD, -1 },
          { -1, -1, -1, -1, -1 }, { -1, -1, -1, -1, -1 } } };
    return op == KTQI_MOE_GATE_UP ? &gu : op == KTQI_MOE_DOWN ? &dn : op == KTQI_MOE_UP ? &up
         : op == KTQI_MOE_GATE_UP4 ? &gu4 : op == KTQI_MOE_DOWN4 ? &dn4
         : op == KTQI_MOE_DOWN_GATHER ? &dng : 0;
}

/* The plane (KTQI_MP_*) and class of operand `operand` of op, or -1 when it is not a table. */
static inline int ktqi_moe_plane_of(int op, int operand, int* cls) {
    const KtqiMoePos* at = ktqi_moe_positions(op);
    int c, p;
    if (!at) return -1;
    for (c = 0; c < 4; ++c)
        for (p = 0; p < KTQI_MP_N; ++p)
            if (at->plane[c][p] == operand) {
                if (cls) *cls = c;
                return p;
            }
    return -1;
}
/* The encoding role a plane's table entries carry (dn_suh: DOWN's suh, a view of the down weight). */
static inline const char* ktqi_moe_role(int plane) {
    static const char* const r[KTQI_MP_N] = { "record", "suh", "suh.1", "svh", "suh" };
    return plane >= 0 && plane < KTQI_MP_N ? r[plane] : 0;
}

static inline int ktqi_moe_schema_count(void) { return 6; }

static inline const RadOpSchema* ktqi_moe_schema_at(int i) {
    static const RadParamSpec p_gu[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_expert", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "dtype",    RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "K_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "h_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "a_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "limit",    RAD_P_F64, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "bi",       RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "xring",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "glu",      RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },
    };
    static const RadParamSpec p_dn[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_expert", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "dtype",    RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "K_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "h_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
    };
    static const RadParamSpec p_up[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_expert", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "dtype",    RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "K_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "h_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "act",      RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "limit",    RAD_P_F64, RAD_OPTIONAL, RAD_PROLE_NONE },
    };
    static const RadParamSpec p_dng[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_expert", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "dtype",    RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "K_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "h_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "hc",       RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "act",      RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },
    };
    static const RadOperandSpec gu_opd[KTQI_GU_N_OPD] = {
        { "a",             RAD_OPD_IN,   0 },
        { "record",        RAD_OPD_WTAB, 0 },
        { "suh",           RAD_OPD_WTAB, 0 },
        { "suh1",          RAD_OPD_WTAB, 0 },
        { "svh",           RAD_OPD_WTAB, 0 },
        { "dn_suh",        RAD_OPD_WTAB, 1 },
        { "sorted_tok",    RAD_OPD_IN,   0 },
        { "expert_offset", RAD_OPD_IN,   0 },
        { "record_odd",    RAD_OPD_WTAB, 1 },
        { "suh_odd",       RAD_OPD_WTAB, 1 },
        { "suh1_odd",      RAD_OPD_WTAB, 1 },
        { "svh_odd",       RAD_OPD_WTAB, 1 },
        { "dn_suh_odd",    RAD_OPD_WTAB, 1 },
        { "h",             RAD_OPD_OUT,  0 },
    };
    static const RadOperandSpec dn_opd[KTQI_DN_N_OPD] = {
        { "h",             RAD_OPD_IN,   0 },
        { "record",        RAD_OPD_WTAB, 0 },
        { "suh",           RAD_OPD_WTAB, 0 },
        { "svh",           RAD_OPD_WTAB, 0 },
        { "sorted_tok",    RAD_OPD_IN,   0 },
        { "expert_offset", RAD_OPD_IN,   0 },
        { "record_odd",    RAD_OPD_WTAB, 1 },
        { "suh_odd",       RAD_OPD_WTAB, 1 },
        { "svh_odd",       RAD_OPD_WTAB, 1 },
        { "y",             RAD_OPD_OUT,  0 },
    };
    static const RadOperandSpec up_opd[KTQI_UP_N_OPD] = {
        { "a",             RAD_OPD_IN,   0 },
        { "record",        RAD_OPD_WTAB, 0 },
        { "suh",           RAD_OPD_WTAB, 0 },
        { "svh",           RAD_OPD_WTAB, 0 },
        { "dn_suh",        RAD_OPD_WTAB, 1 },
        { "sorted_tok",    RAD_OPD_IN,   0 },
        { "expert_offset", RAD_OPD_IN,   0 },
        { "record_odd",    RAD_OPD_WTAB, 1 },
        { "suh_odd",       RAD_OPD_WTAB, 1 },
        { "svh_odd",       RAD_OPD_WTAB, 1 },
        { "dn_suh_odd",    RAD_OPD_WTAB, 1 },
        { "h",             RAD_OPD_OUT,  0 },
    };
    static const RadParamSpec p_gu4[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_expert", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "dtype",    RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_1",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K_1",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_2",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K_2",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_3",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K_3",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "h_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "a_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "limit",    RAD_P_F64, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "bi",       RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "xring",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "glu",      RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },
    };
    static const RadParamSpec p_dn4[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_expert", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "dtype",    RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_1",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K_1",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_2",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K_2",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N_3",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K_3",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "h_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
    };
    static const RadOperandSpec gu4_opd[KTQI_GU4_N_OPD] = {
        { "a",             RAD_OPD_IN,   0 },
        { "record",        RAD_OPD_WTAB, 0 }, { "suh",   RAD_OPD_WTAB, 0 }, { "suh1",   RAD_OPD_WTAB, 0 }, { "svh",   RAD_OPD_WTAB, 0 }, { "dn_suh",   RAD_OPD_WTAB, 1 },
        { "sorted_tok",    RAD_OPD_IN,   0 }, { "expert_offset", RAD_OPD_IN, 0 },
        { "record_1",      RAD_OPD_WTAB, 0 }, { "suh_1", RAD_OPD_WTAB, 0 }, { "suh1_1", RAD_OPD_WTAB, 0 }, { "svh_1", RAD_OPD_WTAB, 0 }, { "dn_suh_1", RAD_OPD_WTAB, 1 },
        { "record_2",      RAD_OPD_WTAB, 0 }, { "suh_2", RAD_OPD_WTAB, 0 }, { "suh1_2", RAD_OPD_WTAB, 0 }, { "svh_2", RAD_OPD_WTAB, 0 }, { "dn_suh_2", RAD_OPD_WTAB, 1 },
        { "record_3",      RAD_OPD_WTAB, 0 }, { "suh_3", RAD_OPD_WTAB, 0 }, { "suh1_3", RAD_OPD_WTAB, 0 }, { "svh_3", RAD_OPD_WTAB, 0 }, { "dn_suh_3", RAD_OPD_WTAB, 1 },
        { "h",             RAD_OPD_OUT,  0 },
    };
    static const RadOperandSpec dn4_opd[KTQI_DN4_N_OPD] = {
        { "h",             RAD_OPD_IN,   0 },
        { "record",        RAD_OPD_WTAB, 0 }, { "suh",   RAD_OPD_WTAB, 0 }, { "svh",   RAD_OPD_WTAB, 0 },
        { "sorted_tok",    RAD_OPD_IN,   0 }, { "expert_offset", RAD_OPD_IN, 0 },
        { "record_1",      RAD_OPD_WTAB, 0 }, { "suh_1", RAD_OPD_WTAB, 0 }, { "svh_1", RAD_OPD_WTAB, 0 },
        { "record_2",      RAD_OPD_WTAB, 0 }, { "suh_2", RAD_OPD_WTAB, 0 }, { "svh_2", RAD_OPD_WTAB, 0 },
        { "record_3",      RAD_OPD_WTAB, 0 }, { "suh_3", RAD_OPD_WTAB, 0 }, { "svh_3", RAD_OPD_WTAB, 0 },
        { "y",             RAD_OPD_OUT,  0 },
    };
    static const RadOperandSpec dng_opd[KTQI_DNG_N_OPD] = {
        { "h",             RAD_OPD_IN,    0 },
        { "record",        RAD_OPD_WTAB,  0 },
        { "suh",           RAD_OPD_WTAB,  0 },
        { "svh",           RAD_OPD_WTAB,  0 },
        { "sorted_tok",    RAD_OPD_IN,    0 },
        { "expert_offset", RAD_OPD_IN,    0 },
        { "record_odd",    RAD_OPD_WTAB,  1 },
        { "suh_odd",       RAD_OPD_WTAB,  1 },
        { "svh_odd",       RAD_OPD_WTAB,  1 },
        { "ew",            RAD_OPD_IN,    0 },
        { "y",             RAD_OPD_OUT,   1 },
        { "sh",            RAD_OPD_IN,    1 },
        { "sg",            RAD_OPD_IN,    1 },
        { "inj",           RAD_OPD_IN,    1 },
        { "hc_h",          RAD_OPD_INOUT, 1 },
    };
    static const RadOpSchema s[6] = {
        { KTQI_OP_MOE_GU, p_gu, (int)(sizeof p_gu / sizeof p_gu[0]), gu_opd, KTQI_GU_N_OPD,
          "KTQ routed experts, gate/up: over ktqi records (the format's rate in the dtype slot, codebook mad): "
          "per sorted row of expert e (token sorted_tok / top_k), a x suh_e / suh.1_e rotated, times the expert's "
          "stacked ktqi weight (any rate), rotated back x svh_e, h = f16(glu(gate) * up) where glu is silu (default) "
          "or gelu_tanh, both sides clipped to limit with limit > 0; with h_rot = 1 rotated again by down's suh "
          "(dn_suh). a_rot = 0, bi and xring 0 only. Rows no expert owns and dropped slots are zero. "
          "include/ktqi_moe_abi.h." },
        { KTQI_OP_MOE_DN, p_dn, (int)(sizeof p_dn / sizeof p_dn[0]), dn_opd, KTQI_DN_N_OPD,
          "KTQ routed experts, down: over ktqi records (the format's rate in the dtype slot, codebook mad): "
          "per sorted row of expert e, h x suh_e rotated (as given with h_rot = 1), times the expert's ktqi weight "
          "(any rate), rotated back x svh_e, bf16. Rows no expert owns and dropped slots are zero. "
          "include/ktqi_moe_abi.h." },
        { KTQI_OP_MOE_UP, p_up, (int)(sizeof p_up / sizeof p_up[0]), up_opd, KTQI_UP_N_OPD,
          "KTQ routed experts, up: ungated up projection over ktqi records (rate in dtype, codebook mad): "
          "per sorted row of expert e (token sorted_tok / top_k), a x suh_e rotated, times the expert's ktqi "
          "weight, rotated back x svh_e, h = f16(relu(x)^2) (act = relu2); with h_rot = 1 rotated again by "
          "down's suh (dn_suh). Rows no expert owns and dropped slots are zero. include/ktqi_moe_abi.h." },
        { KTQI_OP_MOE_GU4, p_gu4, (int)(sizeof p_gu4 / sizeof p_gu4[0]), gu4_opd, KTQI_GU4_N_OPD,
          "KTQ routed experts, four-class gate/up (e mod 4) for width-sharded ETP." },
        { KTQI_OP_MOE_DN4, p_dn4, (int)(sizeof p_dn4 / sizeof p_dn4[0]), dn4_opd, KTQI_DN4_N_OPD,
          "KTQ routed experts, four-class down (e mod 4) for width-sharded ETP." },
        { KTQI_OP_MOE_DNG, p_dng, (int)(sizeof p_dng / sizeof p_dng[0]), dng_opd, KTQI_DNG_N_OPD,
          "KTQ routed experts, down + deterministic fixed-point gather + optional shared expert and HyperConn "
          "write: eliminates the [T, N] intermediate expert output buffer. include/ktqi_moe_abi.h." },
    };
    return i >= 0 && i < 6 ? &s[i] : 0;
}

typedef struct KtqiMoeGeom {
    int     op;                 /* KTQI_MOE_GATE_UP / _DOWN / _UP / _GATE_UP4 / _DOWN4 / _DOWN_GATHER */
    int64_t M, N, K;            /* max [rows, cols] across classes (gate_up: N = 2 * max_W) */
    int64_t N_q[4], K_q[4];     /* per-class [rows, cols] */
    int     n_class;            /* 2 (parity) or 4 (mod4) */
    int     var_width;          /* 1 when classes differ in N_q or K_q */
    int64_t n_expert, top_k;
    int64_t y_cols;             /* the output's width: gate_up N / 2, up / down N */
    int     m, cb, h_rot;
    float   limit;              /* gate_up's clip of the gated product (step 4): 0 none, else as swiglu_clamped */
    int     glu;                /* gate_up's activation: 0 silu, 1 gelu_tanh */
    int     hc;                 /* down_gather HyperConn stream count (0 = none, 1..8) */
    int     sig;                /* down_gather shared gate activation: 0 none, 1 sigmoid */
} KtqiMoeGeom;

/* Validate and parse KTQ MoE op parameters. Returns RAD_OK, or:
 * - RAD_E_SCHEMA: required parameter missing or non-string `glu` / `act`.
 * - RAD_E_DTYPE: unsupported rate, codebook, `glu`, or `act` value.
 * - RAD_E_INVAL: invalid h_rot/a_rot/hc, `limit` outside gate_up/up or [0, 65504],
 *   `glu` outside gate_up, `act` outside up/down_gather, or `hc` outside down_gather.
 * - RAD_E_UNSUPPORTED: N_odd / K_odd differing from N / K, or nonzero bi / xring.
 * - RAD_E_SHAPE: invalid dimensions, non-128 alignment, or int32 overflow. */
static inline int ktqi_moe_geom_parse(int op, const RadParam* p, int n_p, KtqiMoeGeom* g) {
    static const char* const req[] = { "M", "N", "K", "n_expert", "top_k", "dtype", "codebook", "h_rot" };
    const char* dt = rad_param_gets(p, n_p, "dtype", 0);
    const char* cb = rad_param_gets(p, n_p, "codebook", 0);
    const double lm = rad_param_getf(p, n_p, "limit", 0.0);
    const int mod4 = op == KTQI_MOE_GATE_UP4 || op == KTQI_MOE_DOWN4;
    const int gate_up = op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4;
    const int is_up = op == KTQI_MOE_UP;
    const int is_dng = op == KTQI_MOE_DOWN_GATHER;
    int c;
    memset(g, 0, sizeof *g);
    if (op != KTQI_MOE_GATE_UP && op != KTQI_MOE_DOWN && op != KTQI_MOE_UP &&
        op != KTQI_MOE_GATE_UP4 && op != KTQI_MOE_DOWN4 && op != KTQI_MOE_DOWN_GATHER)
        return RAD_E_INVAL;
    for (c = 0; c < (int)(sizeof req / sizeof req[0]); ++c)
        if (!rad_param_find(p, n_p, req[c])) return RAD_E_SCHEMA;
    if (gate_up && !rad_param_find(p, n_p, "a_rot")) return RAD_E_SCHEMA;
    if (!dt || !cb) return RAD_E_SCHEMA;
    g->op = op;
    g->m = ktqi_rate_parse(dt);
    g->cb = ktqi_codebook_from_name(cb);
    if (g->m < 0 || g->cb < 0) return RAD_E_DTYPE;
    if (lm != 0.0 && !gate_up && !is_up) return RAD_E_INVAL;
    if (!(lm >= 0.0) || lm > 65504.0) return RAD_E_INVAL;
    g->limit = (gate_up || is_up) ? (float)lm : 0.0f;
    if (gate_up) {
        if (rad_param_geti(p, n_p, "bi", 0) != 0 || rad_param_geti(p, n_p, "xring", 0) != 0) return RAD_E_UNSUPPORTED;
        if (rad_param_geti(p, n_p, "a_rot", -1) != 0) return RAD_E_INVAL;
    }
    {
        const RadParam* gp = rad_param_find(p, n_p, "glu");
        if (gp) {
            if (!gate_up) return RAD_E_INVAL;
            if (gp->kind != RAD_P_STR || !gp->sval) return RAD_E_SCHEMA;
            if (strcmp(gp->sval, "gelu_tanh") == 0) g->glu = 1;
            else if (strcmp(gp->sval, "silu") != 0) return RAD_E_DTYPE;
        }
    }
    {
        const RadParam* ap = rad_param_find(p, n_p, "act");
        if (is_up) {
            if (!ap || ap->kind != RAD_P_STR || !ap->sval) return RAD_E_SCHEMA;
            if (strcmp(ap->sval, "relu2") != 0) return RAD_E_DTYPE;
        } else if (is_dng) {
            if (ap) {
                if (ap->kind != RAD_P_STR || !ap->sval) return RAD_E_SCHEMA;
                if (strcmp(ap->sval, "sigmoid") == 0) g->sig = 1;
                else if (strcmp(ap->sval, "none") != 0) return RAD_E_DTYPE;
            }
        } else if (ap) {
            return RAD_E_INVAL;
        }
    }
    if (is_dng) {
        g->hc = (int)rad_param_geti(p, n_p, "hc", 0);
        if (g->hc < 0 || g->hc > 8) return RAD_E_INVAL;
    } else if (rad_param_find(p, n_p, "hc")) {
        return RAD_E_INVAL;
    }
    g->n_expert = rad_param_geti(p, n_p, "n_expert", 0);
    g->top_k = rad_param_geti(p, n_p, "top_k", 0);
    g->h_rot = (int)rad_param_geti(p, n_p, "h_rot", -1);
    if (g->h_rot != 0 && g->h_rot != 1) return RAD_E_INVAL;
    if (mod4) {
        static const char* const nq[4] = { "N", "N_1", "N_2", "N_3" };
        static const char* const kq[4] = { "K", "K_1", "K_2", "K_3" };
        g->n_class = 4;
        g->N = 0; g->K = 0;
        for (c = 0; c < 4; ++c) {
            if (!rad_param_find(p, n_p, nq[c]) || !rad_param_find(p, n_p, kq[c])) return RAD_E_SCHEMA;
            g->N_q[c] = rad_param_geti(p, n_p, nq[c], 0);
            g->K_q[c] = rad_param_geti(p, n_p, kq[c], 0);
            const int64_t yc = gate_up ? g->N_q[c] / 2 : g->N_q[c];
            if (g->K_q[c] < 128 || g->K_q[c] % 128 || g->N_q[c] < 128 || yc < 128 || yc % 128 ||
                (gate_up && g->N_q[c] != 2 * yc)) return RAD_E_SHAPE;
            if (gate_up && g->K_q[c] != g->K_q[0]) return RAD_E_SHAPE;
            if (!gate_up && g->N_q[c] != g->N_q[0]) return RAD_E_SHAPE;
            if (g->N_q[c] > g->N) g->N = g->N_q[c];
            if (g->K_q[c] > g->K) g->K = g->K_q[c];
            if (g->N_q[c] != g->N_q[0] || g->K_q[c] != g->K_q[0]) g->var_width = 1;
        }
        g->y_cols = gate_up ? g->N / 2 : g->N;
    } else {
        g->n_class = 2;
        g->N = rad_param_geti(p, n_p, "N", 0);
        g->K = rad_param_geti(p, n_p, "K", 0);
        g->y_cols = gate_up ? g->N / 2 : g->N;
        if (g->K < 128 || g->K % 128 || g->N < 128 || g->y_cols < 128 || g->y_cols % 128 ||
            (gate_up && g->N != 2 * g->y_cols)) return RAD_E_SHAPE;
        if (rad_param_geti(p, n_p, "N_odd", g->N) != g->N || rad_param_geti(p, n_p, "K_odd", g->K) != g->K)
            return RAD_E_UNSUPPORTED;
        for (c = 0; c < 4; ++c) { g->N_q[c] = g->N; g->K_q[c] = g->K; }
    }
    if (g->n_expert < 1 || g->top_k < 1) return RAD_E_SHAPE;
    if (g->N > 0x7FFFFFFF || g->K > 0x7FFFFFFF || g->n_expert > 0x7FFFFFFF || g->top_k > 0x7FFFFFFF ||
        g->y_cols > 0x7FFFFFFF) return RAD_E_SHAPE;
    g->M = rad_param_getdim(p, n_p, "M", 0);
    if (g->M < 1) return RAD_E_SHAPE;
    return RAD_OK;
}

/* Entries class c's tables hold with n_class classes. */
static inline int64_t ktqi_moe_class_entries(int64_t n_expert, int n_class, int c) {
    return (n_expert - c + n_class - 1) / n_class;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* KTQI_MOE_ABI_H */
