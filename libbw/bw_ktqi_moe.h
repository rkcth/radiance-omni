// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// SPDX-FileCopyrightText: Copyright 2026 Dylan Johnston
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Clean-room Blackwell (sm_120) host/device contract for EXL3 / KTQ Phase 2 MoE & Quantized Embeddings:
//   - moe_ktq_gate_up, moe_ktq_down, moe_ktq_up
//   - moe_ktq_gate_up_mod4, moe_ktq_down_mod4, moe_ktq_down_gather
//   - embed_ktqi, embed_tq, embed_lookup_packed
// Matches KTQI_MOE_IFACE_VERSION 7 and AMD plugin/ktqi/rows.c schemas byte-for-byte.
#ifndef RAD_BW_KTQI_MOE_H
#define RAD_BW_KTQI_MOE_H

#include "bw_ktqi.h"
#include "ktqi_moe_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Deterministic fixed-point accumulation constants for moe_ktq_down_gather (matches AMD ktqi). */
#define BW_KTQI_MOE_UNIT_HEAD     4
#define BW_KTQI_MOE_ACC_SCALE     32768.0f
#define BW_KTQI_MOE_ACC_INV_SCALE (1.0f / 32768.0f)
#define BW_KTQI_MOE_OVF_MAX       65536u
#define BW_KTQI_MOE_OVF_HDR_BYTES 256u
#define BW_KTQI_MOE_RW            16

/* Shared MAD codebook grid step: 4 * K_INV where K_INV = fp16 0x1EEE (887 * 2^-17).
 * Adding 2 to the normal FP16 exponent multiplies by 4 exactly: fp16 0x26EE (887 * 2^-15). */
#define BW_KTQI_MAD_K_INV_F16     0x1EEEu
#define BW_KTQI_MAD_STEP_F16      ((uint16_t)(BW_KTQI_MAD_K_INV_F16 + (2u << 10)))

/* Overflow-safe unit table sizing (4 int32 header + 4 int32 per unit, aligned to 256 B). */
static inline int64_t bw_ktqi_moe_max_units(int64_t T, int64_t n_expert, int64_t rw) {
    if (T <= 0 || rw <= 0) return 0;
    if (n_expert <= 0) return 1 + (T - 1) / rw;
    return T <= n_expert ? T : n_expert + (T - n_expert) / rw;
}

static inline int64_t bw_ktqi_moe_unit_bytes(int64_t T, int64_t n_expert, int64_t rw) {
    const int64_t mu = bw_ktqi_moe_max_units(T, n_expert, rw);
    if (mu < 0 || mu > (INT64_MAX - BW_KTQI_MOE_UNIT_HEAD) / 4) return -1;
    const int64_t ints = BW_KTQI_MOE_UNIT_HEAD + 4 * mu;
    if (ints > (INT64_MAX - 255) / 4) return -1;
    return bw_ktqi_align256(ints * 4);
}

static inline int64_t bw_ktqi_moe_a8_row_bytes(int64_t K) {
    if (K <= 0 || (K % 128) != 0) return -1;
    const int64_t nkb = K / 128;
    if (nkb > (INT64_MAX - 255 - K) / 4) return -1;
    return bw_ktqi_align256(K + 4 * nkb);
}

static inline int64_t bw_ktqi_moe_ovf_bytes(void) {
    return (int64_t)BW_KTQI_MOE_OVF_HDR_BYTES + (int64_t)BW_KTQI_MOE_OVF_MAX * 12LL;
}

/* Host schemas for embed_tq, embed_ktqi, embed_lookup_packed (100% synced with plugin/ktqi). */
const RadOpSchema* bw_embed_tq_schema(void);
const RadOpSchema* bw_embed_ktqi_schema(void);
const RadOpSchema* bw_embed_packed_schema(void);

/* Host weight layout / relayout / unrelayout hooks (bw_ktqi_layout.cpp). */
#define BW_KTQI_MOE_LAYOUT_DECLS(tag)                                                               \
    int bw_rad_layout_ktqi_moe_##tag    (const RadParam*, int, int, const RadEncoding*, const int*, \
                                         const RadTensor*, int, RadLayout*);                        \
    int bw_rad_relayout_ktqi_moe_##tag  (const RadParam*, int, int, const RadEncoding*, const int*, \
                                         const RadTensor*, int, void*, int64_t);                    \
    int bw_rad_unrelayout_ktqi_moe_##tag(const RadParam*, int, int, const RadEncoding*, const int*, \
                                         const void*, int64_t, const RadTensor*, int);              \
    int bw_shape_ktqi_moe_##tag         (const RadParam*, int, int, RadOpdDesc*);                   \
    int64_t bw_rad_ktqi_moe_##tag##_scratch(const RadArgs*);                                        \
    int bw_rad_ktqi_moe_##tag           (const RadArgs*, RadStream);

BW_KTQI_MOE_LAYOUT_DECLS(gu)
BW_KTQI_MOE_LAYOUT_DECLS(dn)
BW_KTQI_MOE_LAYOUT_DECLS(up)
BW_KTQI_MOE_LAYOUT_DECLS(gu4)
BW_KTQI_MOE_LAYOUT_DECLS(dn4)
BW_KTQI_MOE_LAYOUT_DECLS(dng)
#undef BW_KTQI_MOE_LAYOUT_DECLS

/* Quantized embedding layout, shape, and launch hooks. */
int bw_rad_layout_embed_ktqi   (const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int bw_shape_embed_ktqi        (const RadParam*, int, int, RadOpdDesc*);
int bw_rad_embed_ktqi          (const RadArgs*, RadStream);

int bw_rad_layout_embed_tq     (const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int bw_shape_embed_tq          (const RadParam*, int, int, RadOpdDesc*);
int bw_rad_embed_tq            (const RadArgs*, RadStream);

int bw_rad_layout_embed_packed (const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int bw_shape_embed_packed      (const RadParam*, int, int, RadOpdDesc*);
int bw_rad_host_embed_lookup_packed(const RadArgs*, RadStream);

#ifdef __cplusplus
}  /* extern "C" */

inline constexpr uint16_t kKtqiMadKInvF16 = BW_KTQI_MAD_K_INV_F16;
inline constexpr uint16_t kKtqiMadStepF16 = BW_KTQI_MAD_STEP_F16;
static_assert(kKtqiMadStepF16 == 0x26EEu, "4 * fp16(0x1EEE) must equal fp16(0x26EE)");
#endif

#endif /* RAD_BW_KTQI_MOE_H */
