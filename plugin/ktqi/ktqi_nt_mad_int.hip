// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
// ktqi_nt_mad_int.hip -- integer-rate dense KTQ kernels (codebook mad) plus shared prep, T2,
// mad_rows, and counter table; delegates fractional rates to ktqi_nt_mad_frac.hip.
#define KTQI_NT_SHARED_IMPL 1
#include "ktqi_mad.hip.h"

extern "C" int ktqi_launch_nt_mad_frac(const KtqiGemm* a, int npw, void* stream);
extern "C" int ktqi_launch_mad_gemv_frac(const KtqiGemm* a, int npw, void* stream);

extern "C" int ktqi_launch_nt_mad(const KtqiGemm* a, int npw, void* stream) {
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) return ktqi_launch_cb_int<KTQI_DEV_CB_MAD>(a, npw, stream);
  return ktqi_launch_nt_mad_frac(a, npw, stream);
}

extern "C" int ktqi_launch_mad_gemv(const KtqiGemm* a, int npw, void* stream) {
  (void)npw;
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) return ktqi_mad_launch_int(a, KTQI_MAD_NPW, stream);
  return ktqi_launch_mad_gemv_frac(a, KTQI_MAD_NPW, stream);
}
