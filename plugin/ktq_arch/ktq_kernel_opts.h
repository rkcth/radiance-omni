// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// ktq_kernel_opts.h -- the kernel options a KTQ architecture plugin serves one model with.
//
// Some kernel settings want a value by file rather than one constant for every container: which
// launches take int8 rows, how K is split, how many tiles a slab or a routed unit holds. This is the
// one place such a value is chosen. A plugin builds a KtqKernelOpts once at the top of its declare
// (ktq_kernel_opts_build: the survey of the container's weights, then the rules of its row in the
// defaults table below), holds it for the declare with KtqKernelOptsScope, and the shared helpers
// (ktq_dense_op.h) read ktq_kernel_opts() where they declare ops -- each choice reaches the kernel
// as a parameter of the op's declaration, so the two sides of an interface (a producer site and the
// ops that read it) cannot disagree and no kernel reads the environment to decide.
//
//   field        what it sets                                value
//   int8_verify  ktqi_dense: mad a8g128 launches of 17..128  the plugin row's int8_verify default, or, where the row
//                rows on int8 rows (ktqi_abi.h INT8 VERIFY)  has a rule (int8_verify_max_bpw > 0), on when the
//                                                            surveyed weights' mean rate is at most that
//
// Nothing is stored in the container: the survey reads each entry's encoding rate. A
// plugin that builds no options uses the "*" row (int8_verify off). No environment variable
// sets an option; per-model values from Radiance plugin-options configuration
// can layer on top of ktq_kernel_opts_from after the rules.
#ifndef KTQ_KERNEL_OPTS_H
#define KTQ_KERNEL_OPTS_H

#include "ktqi_encoding.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <rad_abi.h>
#include <rad_builder.h>

namespace rad::ktq {

/* Where a field's value came from (the load note says it). */
enum KtqKoptSrc { KTQ_KOPT_DEFAULT = 0, KTQ_KOPT_AUTO = 1 };

/* The survey: the element-weighted mean rate of the ktqi weights it was shown, in bits a weight. */
struct KtqKoptSurvey {
    int64_t weights = 0;      /* ktqi entries seen */
    double  elems = 0.0;      /* their elements */
    double  bit_elems = 0.0;  /* sum of rate x elements */
    void add(int m, int64_t rows, int64_t cols) {   /* m: the rate in 1/16 bit (ktqi_encoding.h) */
        const double e = (double)rows * (double)cols;
        ++weights;
        elems += e;
        bit_elems += e * (double)m / 16.0;
    }
    double bpw() const { return elems > 0.0 ? bit_elems / elems : 0.0; }
};

struct KtqKernelOpts {
    int int8_verify = 0;
    KtqKoptSrc int8_verify_src = KTQ_KOPT_DEFAULT;
    KtqKoptSurvey survey;    /* what the automatic rules read */
};

/* The defaults table: one row a plugin (the tag its declare passes), "*" for every other. */
struct KtqKoptDefaults {
    const char* arch;
    int    int8_verify;           /* the value without a rule (or with nothing surveyed) */
    double int8_verify_max_bpw;   /* > 0: the rule, on when 0 < surveyed bpw <= this, off above */
};
inline const KtqKoptDefaults& ktq_kopt_defaults(const char* arch) {
    static const KtqKoptDefaults table[] = {
        /* Qwen3.8-27B KTQ-v1: int8 verify costs <= +1% KL up to 4.00 bpw and ~1e-4 absolute at 5.00 bpw
         * for 6-15% faster verify steps, but +13-15% relative at 6.00 bpw. */
        { "qwen35_ktq", 0, 5.1 },
        /* Gemma 4 dense/MoE KTQ: automatic int8_verify up to 5.10 bpw (off at 6 bpw). */
        { "gemma4_ktq", 0, 5.1 },
        /* Qwen4 (qwen4exp / qwen4moe / qwen4): enabled for DFlash2 verify steps. */
        { "qwen4_ktq", 1, 0.0 },
        /* Ripple-65B (RicursiveForCausalLM): automatic int8_verify on dense KTQ tiers up to 5.1 bpw */
        { "ricursive_ktq", 0, 5.1 },
        /* Ling-3.0 / LingSante (bailing_ktq): on for multi-sequence MTP verify and short prefill chunks (17..128 rows) */
        { "bailing_ktq", 1, 0.0 },
        /* Nemotron-H 74B (nemotronh_ktq): automatic int8_verify up to 5.10 bpw (off at K6) */
        { "nemotronh_ktq", 0, 5.1 },
        /* Nemotron-3.5-Embed/Rerank/Decision (Ministral-3): automatic int8_verify to 5.10 bpw (off at 6 bpw) */
        { "nemotron35_embed_ktq", 0, 5.1 },
        { "nemotron35_decision_ktq", 0, 5.1 },
        /* Muse Glimmer 1.0 / 1.5 dense KTQ: automatic int8_verify to 5.10 bpw (off at 6 bpw) */
        { "museglimmer_ktq", 0, 5.1 },
        /* nemochonk_ktq (IQ8R trunk) and deepseek41_ktq (BF16/GGUF/IQ8R/MXFP4 trunk) do not
         * declare ktqi_dense a8g128 trunk linears and intentionally stay on the "*" default. */
        { "*", 0, 0.0 },
    };
    const KtqKoptDefaults* any = nullptr;
    for (const KtqKoptDefaults& d : table) {
        if (arch && std::strcmp(d.arch, arch) == 0) return d;
        if (std::strcmp(d.arch, "*") == 0) any = &d;
    }
    return *any;
}

/* The rules, apart from the builder (the host test calls this): options from a survey and a plugin tag. */
inline KtqKernelOpts ktq_kernel_opts_from(const KtqKoptSurvey& sv, const char* arch) {
    KtqKernelOpts o;
    o.survey = sv;
    const KtqKoptDefaults& d = ktq_kopt_defaults(arch);
    o.int8_verify = d.int8_verify;
    if (sv.weights > 0 && d.int8_verify_max_bpw > 0.0) {
        o.int8_verify = sv.bpw() <= d.int8_verify_max_bpw ? 1 : 0;
        o.int8_verify_src = KTQ_KOPT_AUTO;
    }
    return o;
}

/* The model's options for the length of one declare (KtqKernelOptsScope); outside one, or in a plugin that builds
 * none, the "*" row's. */
inline const KtqKernelOpts*& ktq_kernel_opts_ptr() { static thread_local const KtqKernelOpts* p = nullptr; return p; }
inline const KtqKernelOpts& ktq_kernel_opts() {
    static const KtqKernelOpts none = ktq_kernel_opts_from(KtqKoptSurvey{}, nullptr);
    const KtqKernelOpts* p = ktq_kernel_opts_ptr();
    return p ? *p : none;
}
struct KtqKernelOptsScope {
    const KtqKernelOpts* prev;
    explicit KtqKernelOptsScope(const KtqKernelOpts* o) : prev(ktq_kernel_opts_ptr()) { ktq_kernel_opts_ptr() = o; }
    ~KtqKernelOptsScope() { ktq_kernel_opts_ptr() = prev; }
    KtqKernelOptsScope(const KtqKernelOptsScope&) = delete;
    KtqKernelOptsScope& operator=(const KtqKernelOptsScope&) = delete;
};

/* Show the survey one container entry by its name in the container: counted when it is a ktqi (or legacy exl3i)
 * weight, skipped otherwise (absent, bf16, another scheme, an encoding that does not read). */
inline void ktq_kopt_survey_weight(RadBuilder* b, const char* name, KtqKoptSurvey* sv) {
    RadEncoding enc{};
    int64_t shape[RAD_MAX_RANK] = { 0 };
    uint32_t rank = 0;
    if (!b || !name || !sv || rad_weight_encoding(b, name, &enc, shape, &rank) != RAD_OK) return;
    if (!ktqi_encoding_is(&enc)) return;
    int m = 0, cb = 0, stacked = 0, r16 = 0;
    int64_t er = 0, ec = 0;
    if (ktqi_encoding_read_r16(&enc, &m, &cb, &stacked, &er, &ec, &r16) != RAD_OK) return;
    sv->add(m, er, ec);
}

/* Build the model's options: survey the entries `name_of(pattern, layer)` names for every layer and pattern (a pattern
 * holds one %d, the layer; name_of applies the plugin's scope), apply the rules, and note the outcome on stderr (the
 * plugins' "radiance: <tag>: note:" lines). `note`: false for a shape probe and the ranks past 0 (one line a model). */
template <class NameOf>
inline KtqKernelOpts ktq_kernel_opts_build(RadBuilder* b, const char* arch, int n_layer,
                                           std::initializer_list<const char*> patterns, NameOf&& name_of,
                                           bool note = true) {
    KtqKoptSurvey sv;
    for (int l = 0; l < n_layer; ++l)
        for (const char* p : patterns) ktq_kopt_survey_weight(b, name_of(p, l), &sv);
    const KtqKernelOpts o = ktq_kernel_opts_from(sv, arch);
    if (note) {
        const double cap = ktq_kopt_defaults(arch).int8_verify_max_bpw;
        if (cap > 0.0)
            std::fprintf(stderr, "radiance: %s: note: kernel options: %.3f bpw over %lld surveyed weight(s); int8_verify %s "
                                 "(%s; on to %.2f bpw)\n",
                         arch, sv.bpw(), (long long)sv.weights, o.int8_verify ? "on" : "off",
                         o.int8_verify_src == KTQ_KOPT_AUTO ? "automatic" : "default", cap);
        else
            std::fprintf(stderr, "radiance: %s: note: kernel options: int8_verify %s (default)\n", arch,
                         o.int8_verify ? "on" : "off");
    }
    return o;
}

/* The options of a plugin that surveys nothing: its row's defaults, noted once at load. */
inline KtqKernelOpts ktq_kernel_opts_build(RadBuilder* b, const char* arch, bool note = true) {
    return ktq_kernel_opts_build(b, arch, 0, {}, [](const char*, int) -> const char* { return nullptr; }, note);
}

}  // namespace rad::ktq

#endif  // KTQ_KERNEL_OPTS_H
