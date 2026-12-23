// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* qwen35_ktq_plugin.cpp -- multi-claim ABI 52 architecture plugin for Qwen 3.5 / 3.6 / 3.8
 * dense (`qwen35`) and routed MoE (`qwen35moe`, e.g. Ornith-1.5-35B-A3B) KTQ containers.
 *
 * One .so exports both `(arch_id, "ktq")` claims via RAD_ARCH_PLUGIN_CLAIMS_NAMED with
 * RAD_ARCH_CLAIM_NO_IMPORTS and dispatches per instance slot to the dense or routed
 * implementation compiled from qwen35_ktq.cpp.
 */
#include "qwen35_ktq.cpp"

#undef QWEN35_KTQ_MOE
#undef QWEN35_KTQ_NS
#define QWEN35_KTQ_MOE 1
#define QWEN35_KTQ_NS qwen35moe_ktq
#include "qwen35_ktq.cpp"

namespace qwen35_dispatch {

enum Variant : int {
    kDense = 0,
    kMoe   = 1,
};

static int g_variant[rad::arch::MAX_SLOTS] = {};

static int pick(const RadModelMeta* meta) {
    if (!meta) return -1;
    if (meta->arch_id && meta->arch_id[0]) {
        if (std::strcmp(meta->arch_id, "qwen35") == 0)    return kDense;
        if (std::strcmp(meta->arch_id, "qwen35moe") == 0) return kMoe;
        return -1;
    }
    return meta->n_expert > 0 ? kMoe : kDense;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    const int v = pick(meta);
    if (v == kDense) return qwen35_ktq::probe(meta, out);
    if (v == kMoe)   return qwen35moe_ktq::probe(meta, out);
    return RAD_E_UNSUPPORTED;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (meta->quant && std::strcmp(meta->quant, "exl3") == 0) {
        rad_note(b, "deprecated legacy quant='exl3' container claim; migrate to quant='ktq' (exl3 compat removed in r0.9.0)");
    }
    const int v = pick(meta);
    if (v < 0) return RAD_E_UNSUPPORTED;
    const int slot = rad_build_slot(ctx);
    if (!ctx->shape_probe && (slot < 0 || slot >= rad::arch::MAX_SLOTS))
        return RAD_E_INVAL;
    const int rc = (v == kMoe)
        ? qwen35moe_ktq::declare(b, meta, ctx)
        : qwen35_ktq::declare(b, meta, ctx);
    if (rc == RAD_OK && !ctx->shape_probe)
        g_variant[slot] = v;
    return rc;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) {
        rad_step_fail(c, "qwen35_ktq: invalid instance slot");
        return;
    }
    if (g_variant[slot] == kMoe) qwen35moe_ktq::step(c, batch);
    else                         qwen35_ktq::step(c, batch);
}

}  /* namespace qwen35_dispatch */

RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    qwen35_dispatch,
    "qwen35_ktq",
    "1.13.0",
    "Qwen3.5 / 3.6 / 3.8 dense and routed MoE (Ornith) architecture plugin with KTQ block code",
    {"qwen35",    "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen35moe", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen35",    "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen35moe", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(qwen35_dispatch)
RAD_ARCH_MULTI_INSTANCE()
