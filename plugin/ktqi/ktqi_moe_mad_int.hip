// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
// ktqi_moe_mad_int.hip -- integer-rate routed-expert KTQ kernels (codebook mad) plus shared
// units/prep kernels; delegates fractional rates to ktqi_moe_mad_frac.hip.
#define KTQI_MOE_SHARED_IMPL 1
#include "ktqi_moe.hip.h"

extern "C" int ktqi_launch_moe_mad_frac(const KtqiMoe* a, void* stream);

extern "C" int ktqi_launch_moe_mad(const KtqiMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) return ktqi_moe_launch_cb_int<KTQI_DEV_CB_MAD>(a, stream);
  return ktqi_launch_moe_mad_frac(a, stream);
}
