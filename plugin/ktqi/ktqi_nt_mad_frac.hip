// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
// ktqi_nt_mad_frac.hip -- fractional-rate dense KTQ kernels (codebook mad).
#include "ktqi_mad.hip.h"

extern "C" int ktqi_launch_nt_mad_frac(const KtqiGemm* a, int npw, void* stream) {
  return ktqi_launch_cb_frac<KTQI_DEV_CB_MAD>(a, npw, stream);
}

extern "C" int ktqi_launch_mad_gemv_frac(const KtqiGemm* a, int npw, void* stream) {
  return ktqi_mad_launch_frac(a, npw, stream);
}
