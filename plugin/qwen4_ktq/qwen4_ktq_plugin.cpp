// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* qwen4_ktq_plugin.cpp -- multi-claim ABI 52 architecture plugin for Qwen4-Exp (`qwen4exp`),
 * Qwen4-MoE (`qwen4moe`), and Qwen4 dense (`qwen4`) KTQ containers.
 *
 * One .so exports all three `(arch_id, "ktq")` claims via RAD_ARCH_PLUGIN_CLAIMS_NAMED with
 * RAD_ARCH_CLAIM_NO_IMPORTS and dispatches per instance slot to the matching variant compiled
 * from qwen4_ktq.cpp.
 */
#define RAD_ARCH_NO_EXPORTS 1
#include "qwen4_ktq.cpp"

#undef QWEN4_KTQ_NS
#undef QWEN4_KTQ_PLUGIN_NAME
#undef QWEN4_KTQ_ARCH_ID
#undef QWEN4_KTQ_META_PREFIX
#undef QWEN4_KTQ_DESC
#define QWEN4_KTQ_NS qwen4moe_ktq
#define QWEN4_KTQ_PLUGIN_NAME "qwen4_ktq"
#define QWEN4_KTQ_ARCH_ID "qwen4moe"
#define QWEN4_KTQ_META_PREFIX "qwen4moe"
#define QWEN4_KTQ_DESC "Qwen4-MoE (qwen4moe) KTQ architecture variant"
#include "qwen4_ktq.cpp"

#undef QWEN4_KTQ_DENSE
#undef QWEN4_KTQ_NS
#undef QWEN4_KTQ_PLUGIN_NAME
#undef QWEN4_KTQ_ARCH_ID
#undef QWEN4_KTQ_META_PREFIX
#undef QWEN4_KTQ_DESC
#define QWEN4_KTQ_DENSE 1
#define QWEN4_KTQ_NS qwen4_ktq
#define QWEN4_KTQ_PLUGIN_NAME "qwen4_ktq"
#define QWEN4_KTQ_ARCH_ID "qwen4"
#define QWEN4_KTQ_META_PREFIX "qwen4"
#define QWEN4_KTQ_DESC "Qwen4 dense (qwen4) KTQ architecture variant"
#include "qwen4_ktq.cpp"

namespace qwen4_dispatch {

enum Variant : int {
    kExp   = 0,
    kMoe   = 1,
    kDense = 2,
};

static int g_variant[rad::arch::MAX_SLOTS] = {};

static int pick(const RadModelMeta* meta) {
    if (!meta || !meta->arch_id || !meta->arch_id[0]) return -1;
    if (std::strcmp(meta->arch_id, "qwen4exp") == 0) return kExp;
    if (std::strcmp(meta->arch_id, "qwen4moe") == 0) return kMoe;
    if (std::strcmp(meta->arch_id, "qwen4") == 0)    return kDense;
    return -1;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    switch (pick(meta)) {
        case kExp:   return qwen4exp_ktq::probe(meta, out);
        case kMoe:   return qwen4moe_ktq::probe(meta, out);
        case kDense: return qwen4_ktq::probe(meta, out);
        default:     return RAD_E_UNSUPPORTED;
    }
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
    int rc = RAD_E_UNSUPPORTED;
    switch (v) {
        case kExp:   rc = qwen4exp_ktq::declare(b, meta, ctx); break;
        case kMoe:   rc = qwen4moe_ktq::declare(b, meta, ctx); break;
        case kDense: rc = qwen4_ktq::declare(b, meta, ctx);    break;
    }
    if (rc == RAD_OK && !ctx->shape_probe)
        g_variant[slot] = v;
    return rc;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) {
        rad_step_fail(c, "qwen4_ktq: invalid instance slot");
        return;
    }
    switch (g_variant[slot]) {
        case kExp:   qwen4exp_ktq::step(c, batch); break;
        case kMoe:   qwen4moe_ktq::step(c, batch); break;
        case kDense: qwen4_ktq::step(c, batch);    break;
    }
}

static uint64_t pass_key(RadCtx* c, const RadBatch* batch, const int32_t* used_max_h) {
    if (!c || !batch) return 0;
    const int slot = rad_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) return 0;
    switch (g_variant[slot]) {
        case kExp:   return qwen4exp_ktq::pass_key(c, batch, used_max_h);
        case kMoe:   return qwen4moe_ktq::pass_key(c, batch, used_max_h);
        case kDense: return qwen4_ktq::pass_key(c, batch, used_max_h);
        default:     return 0;
    }
}

}  /* namespace qwen4_dispatch */

static const char* const kOptAutoOnOffVals[] = { "auto", "on", "off" };

static const RadOptionSpec kOptions[] = {
    { "f32-router", RAD_OPT_ENUM, "auto", kOptAutoOnOffVals, 3,
      "keep MoE router logits in f32 through top-k (auto follows RADIANCE_Q4_F32_ROUTER, default off)" },
    { "f32-residual", RAD_OPT_ENUM, "auto", kOptAutoOnOffVals, 3,
      "keep HyperConn residual stream in f32 (auto follows RADIANCE_Q4_F32_RESID, default off)" },
    { "mtp-draft-head-q2", RAD_OPT_ENUM, "on", kOptAutoOnOffVals, 3,
      "2-bit MTP draft head: on uses it when present, auto skips it when unreranked "
      "(world > 1 without vocab sharding), off always uses lm_head" },
};

extern "C" int rad_plugin_option_count(void) {
    return (int)(sizeof(kOptions) / sizeof(kOptions[0]));
}

extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return (i < 0 || i >= rad_plugin_option_count()) ? nullptr : &kOptions[i];
}

RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    qwen4_dispatch,
    "qwen4_ktq",
    "0.3.0",
    "Qwen4 (qwen4exp, qwen4moe, qwen4) KTQ architecture plugin: hybrid Gated DeltaNet / QSA, HyperConn, PLE, and KTQ MoE/MLP",
    {"qwen4exp", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen4moe", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen4",    "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen4exp", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen4moe", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen4",    "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(qwen4_dispatch)
RAD_ARCH_MULTI_INSTANCE()

extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch,
                                      const int32_t* used_max_h) {
    return qwen4_dispatch::pass_key(c, batch, used_max_h);
}
