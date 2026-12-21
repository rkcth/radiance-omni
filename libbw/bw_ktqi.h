// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Clean-room Blackwell (sm_120) host/device contract for EXL3 / KTQ Phase 1 Dense MVP
// (`ktqi_dense`, `ktqi_actq`, `ktqi_nt_prep`, `ktqi_rerank`), matching KTQI_IFACE_VERSION 10.
#ifndef RAD_BW_KTQI_H
#define RAD_BW_KTQI_H

#include "rad_abi.h"
#include "rad_plugin.h"
#include "ktqi_abi.h"
#include "ktqi_rerank.h"
#include "ktqi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum Split-K slices & FP32 partial-sum scratch cap (32 MiB, CUDA-Graph safe). */
#define BW_KTQI_MAX_SPLITK       16
#define BW_KTQI_MAX_SPLITK_BYTES (32LL * 1024 * 1024)

/* Host weight layout / relayout / unrelayout hooks (bw_ktqi_layout.cpp).
 * Uses the exact same k-major tile layout (`ktqi.tiles.kmajor` / `ktqi.tiles.kmajor.r16`
 * with `KTQI_DT_TILES` / `KTQI_DT_TILES_R16`, and `ktqi.f16.vec`) as AMD `ktqi.so`, so
 * `gemma4_ktq.so` and `.rad`/`.omni` containers run identically across AMD & Blackwell. */
int bw_rad_layout_ktqi_dense     (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, RadLayout*);
int bw_rad_relayout_ktqi_dense   (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_ktqi_dense (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const void*, int64_t, const RadTensor*, int);

int bw_rad_layout_ktqi_actq      (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, RadLayout*);
int bw_rad_relayout_ktqi_actq    (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_ktqi_actq  (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const void*, int64_t, const RadTensor*, int);

int bw_rad_layout_ktqi_nt_prep     (const RadParam*, int, int, const RadEncoding*, const int*,
                                    const RadTensor*, int, RadLayout*);
int bw_rad_relayout_ktqi_nt_prep   (const RadParam*, int, int, const RadEncoding*, const int*,
                                    const RadTensor*, int, void*, int64_t);
int bw_rad_unrelayout_ktqi_nt_prep (const RadParam*, int, int, const RadEncoding*, const int*,
                                    const void*, int64_t, const RadTensor*, int);

/* Operand shape hooks (bw_ktqi_layout.cpp). */
int bw_shape_ktqi_dense   (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ktqi_actq    (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ktqi_nt_prep (const RadParam*, int, int, RadOpdDesc*);
int bw_shape_ktqi_rerank  (const RadParam*, int, int, RadOpdDesc*);

/* Scratch sizing hooks (bw_ktqi_layout.cpp). */
int64_t bw_rad_ktqi_dense_scratch  (const RadArgs*);
int64_t bw_rad_ktqi_rerank_scratch (const RadArgs*);

/* Device launch shims (bw_ktqi.cu, weak stubs in bw_stubs.cpp). */
int bw_rad_ktqi_dense   (const RadArgs*, RadStream);
int bw_rad_ktqi_actq    (const RadArgs*, RadStream);
int bw_rad_ktqi_nt_prep (const RadArgs*, RadStream);
int bw_rad_ktqi_rerank  (const RadArgs*, RadStream);

/* Shared helper: align up to 256 bytes (overflow-safe). */
static inline int64_t bw_ktqi_align256(int64_t n) {
    if (n <= 0) return 0;
    if (n > INT64_MAX - 255) return -1;
    return (n + 255) & ~255LL;
}

/* Activation scratch bytes for internal quantization/rotation in bw_ktqi_dense. */
int64_t bw_ktqi_act_scratch_bytes(int64_t M, int64_t K, int mats, int act_kind);

/* Deterministic Split-K slice selection (pure host math, zero GPU queries required if num_sms given). */
int bw_ktqi_choose_splitk(int64_t M, int64_t N, int64_t nkb, int64_t base_blocks,
                          int min_kb_per_split, int num_sms, int64_t avail_scratch);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* RAD_BW_KTQI_H */
