/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 Nunze
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
/* ktqi_moe.h -- what the routed-expert ops' host files share (moe.c: the device rows' host side; moe_ref.c: the host
 * reference). The ops: include/ktqi_moe_abi.h. */
#ifndef KTQI_MOE_H
#define KTQI_MOE_H

#include "ktqi.h"
#include "ktqi_moe_abi.h"

#if KTQI_MOE_IFACE_VERSION != 7
#error "ktqi's routed-expert rows are written against KTQI_MOE_IFACE_VERSION 7 (include/ktqi_moe_abi.h)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* the host reference (moe_ref.c): op = KTQI_MOE_GATE_UP / _DOWN / _UP; tables in the container's form */
int ktqi_moe_ref_launch(const RadArgs* a, int op);
int ktqi_moe_ref_gate_up(const RadArgs* a, RadStream s);
int ktqi_moe_ref_down(const RadArgs* a, RadStream s);
int ktqi_moe_ref_up(const RadArgs* a, RadStream s);
int ktqi_moe_ref_gate_up4(const RadArgs* a, RadStream s);
int ktqi_moe_ref_down4(const RadArgs* a, RadStream s);

/* the device rows (moe.c) */
void    ktqi_moe_env_init(void);
void    ktqi_moe_env_reload(void);
void    ktqi_moe_ssuh_bump_gen(void);
void    ktqi_moe_ssuh_freed(const void* base, int64_t bytes);
int     ktqi_moe_init(const RadParam* p, int n_p, int rank, int world_size, void** out);
void    ktqi_moe_fini(void* inst);
int     ktqi_moe_gu_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dn_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_up_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_gu4_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dn4_launch(const RadArgs* a, RadStream s);
int     ktqi_moe_dng_launch(const RadArgs* a, RadStream s);
int64_t ktqi_moe_gu_scratch(const RadArgs* a);
int64_t ktqi_moe_dn_scratch(const RadArgs* a);
int64_t ktqi_moe_up_scratch(const RadArgs* a);
int64_t ktqi_moe_gu4_scratch(const RadArgs* a);
int64_t ktqi_moe_dn4_scratch(const RadArgs* a);
int64_t ktqi_moe_dng_scratch(const RadArgs* a);
int     ktqi_moe_gu_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_up_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_gu4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dn4_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     ktqi_moe_dng_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
#define KTQI_MOE_HOOKS(tag)                                                                                            \
    int ktqi_moe_##tag##_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,       \
                                 const RadTensor* planes, int n_planes, RadLayout* out);                               \
    int ktqi_moe_##tag##_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,     \
                                   const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);               \
    int ktqi_moe_##tag##_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,   \
                                     const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
KTQI_MOE_HOOKS(gu)
KTQI_MOE_HOOKS(dn)
KTQI_MOE_HOOKS(up)
KTQI_MOE_HOOKS(gu4)
KTQI_MOE_HOOKS(dn4)
KTQI_MOE_HOOKS(dng)
#undef KTQI_MOE_HOOKS

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_MOE_H */
