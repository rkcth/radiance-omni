/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi.h -- what ktqi's host files share. The ktqi kernel library serves `ktqi_dense` (include/ktqi_abi.h):
 * KTQ's weights at any rate in 1/8 steps, mad, on gfx1201 (the dense GEMM kernel with the decode a rate
 * policy, ktqi_nt.hip.h). Containers of the older `ktq` format have no importer in this tree, so they never reach
 * it. */
#ifndef KTQI_H
#define KTQI_H

#include "ktqi_abi.h"

#if KTQI_IFACE_VERSION != 10
#error "ktqi is written against KTQI_IFACE_VERSION 10 (include/ktqi_abi.h: sandwich norm post/scale, row spans, int8_verify, 129-row AQ threshold, 6-plane ktqi_actq, codebook mad)"
#endif
#if KTQI_DECODE_API_VERSION != 4 || KTQI_ENCODING_VERSION != 4
#error "ktqi is written against KTQI_DECODE_API_VERSION 4 and KTQI_ENCODING_VERSION 4"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The stored record: tiles k-major (nt.c), [rows/16, row words] as the container's plane. Plugin-private dtypes:
 * KTQI_DT_TILES_R16 the same bytes of a weight whose rows are in R16 order (the encoding's /r16 row order), so the
 * launch writes output s at row ktqi_r16_row(s, N). */
enum { KTQI_DT_TILES = RAD_DT_PLUGIN_BASE + 0, KTQI_DT_TILES_R16 = RAD_DT_PLUGIN_BASE + 1 };

/* ktqi_nt_prep: single-read multi-suh f16 input rotation for up to 6 dense consumers sharing one x.
 * Output layout per row: [planes][K] f16 (out->stride[0] >= planes * K, stride[0] % 8 == 0). Consumers
 * pass this RAD_F16 tensor in ktqi_dense operand KTQI_OPD_AQ with aq_plane / aq_planes. */
#define KTQI_OP_PREP "ktqi_nt_prep"
enum {
    KTQI_PREP_X = 0,
    KTQI_PREP_S0 = 1,
    KTQI_PREP_OUT = 7,
    KTQI_PREP_N_OPD = 8,
    KTQI_PREP_MAX_PLANES = 6
};

static inline int64_t ktqi_prep_row_elems(int64_t K, int planes) { return (int64_t)planes * K; }

static inline int ktqi_prep_parse(const RadParam* p, int n_p, int64_t* M, int64_t* K, int* planes) {
    if (!rad_param_find(p, n_p, "M") || !rad_param_find(p, n_p, "K") || !rad_param_find(p, n_p, "planes"))
        return RAD_E_SCHEMA;
    *M = rad_param_getdim(p, n_p, "M", 0);
    *K = rad_param_geti(p, n_p, "K", 0);
    *planes = (int)rad_param_geti(p, n_p, "planes", 0);
    if (*M < 1 || *K < 128 || *K % 128 || *planes < 1 || *planes > KTQI_PREP_MAX_PLANES) return RAD_E_SHAPE;
    return RAD_OK;
}

static inline const RadOpSchema* ktqi_prep_schema(void) {
    static const RadParamSpec p_prep[] = {
        { "M",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",      RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "planes", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
    };
    static const RadOperandSpec prep_opd[KTQI_PREP_N_OPD] = {
        { "x",   RAD_OPD_IN,     0 },
        { "s0",  RAD_OPD_WEIGHT, 0 },
        { "s1",  RAD_OPD_WEIGHT, 1 },
        { "s2",  RAD_OPD_WEIGHT, 1 },
        { "s3",  RAD_OPD_WEIGHT, 1 },
        { "s4",  RAD_OPD_WEIGHT, 1 },
        { "s5",  RAD_OPD_WEIGHT, 1 },
        { "out", RAD_OPD_OUT,    0 },
    };
    static const RadOpSchema s = {
        KTQI_OP_PREP, p_prep, (int)(sizeof p_prep / sizeof p_prep[0]), prep_opd, KTQI_PREP_N_OPD,
        "KTQ single-read multi-suh f16 input rotation for up to six dense consumers sharing one x: "
        "per row and plane i, f16(had128(f16(x * s_i)) / sqrt(128)) packed as [planes][K] f16."
    };
    return &s;
}

int     ktqi_nt_launch(const RadArgs* a, RadStream s);
int     ktqi_aq_launch(const RadArgs* a, RadStream s);                    /* ktqi_actq (AQ) */
int     ktqi_aq_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_aq_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const RadTensor* planes, int n_planes, RadLayout* out);
int     ktqi_aq_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                          const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);
int     ktqi_aq_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                            const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
int     ktqi_prep_launch(const RadArgs* a, RadStream s);                  /* ktqi_nt_prep */
int     ktqi_prep_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_prep_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                          const RadTensor* planes, int n_planes, RadLayout* out);
int     ktqi_prep_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                            const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);
int     ktqi_prep_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                              const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
int64_t ktqi_nt_scratch(const RadArgs* a);
int     ktqi_nt_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const RadTensor* planes, int n_planes, RadLayout* out);
int     ktqi_nt_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                          const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);
int     ktqi_nt_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                            const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
int     ktqi_rerank_launch(const RadArgs* a, RadStream s);                 /* ktqi_rerank (rerank.c) */
int     ktqi_rerank_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
void    ktqi_rows_to_tiles(const uint32_t* rec, int64_t rows, int64_t cols, int m, uint32_t* out);
void    ktqi_tiles_to_rows(const uint32_t* tiles, int64_t rows, int64_t cols, int m, uint32_t* out);
int     ktqi_check_kfd_topology(const char* root);
void    ktqi_ks_env_init(void);
void    ktqi_ks_env_reload_for_test(void);
int     ktqi_ks_slices_for_test(int64_t T, int64_t N, int64_t K);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_H */
