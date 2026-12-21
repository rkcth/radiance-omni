/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * ktqi_schema_probe.c -- host-only test module exporting ktqi ABI 52 schemas for rad-schemas CI.
 */
#include "ktqi.h"
#include "ktqi_rerank.h"
#include "embed_ktqi.h"
#include "embed_tq.h"
#include "embed_packed.h"
#include "ktqi_moe.h"
#include "rad_abi_layout.h"

static const RadPluginInfo k_info = {
    RAD_PLUGIN_KERNEL,
    "ktqi",
    "0.4.0",
    "host schema probe for ktqi (CI only)",
    "host",
};

uint32_t             rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
const RadPluginInfo* rad_plugin_info(void) { return &k_info; }

int rad_kernel_schema_count(void) {
    return ktqi_schema_count() + 5 + ktqi_moe_schema_count();
}

const RadOpSchema* rad_kernel_schema_at(int i) {
    const int n = ktqi_schema_count();
    if (i < 0 || i >= rad_kernel_schema_count()) return 0;
    if (i < n) return ktqi_schema_at(i);
    if (i == n) return ktqi_rerank_schema();
    if (i == n + 1) return ktqi_prep_schema();
    if (i == n + 2) return embed_tq_schema();
    if (i == n + 3) return embed_ktqi_schema();
    if (i == n + 4) return embed_packed_schema();
    return ktqi_moe_schema_at(i - n - 5);
}
