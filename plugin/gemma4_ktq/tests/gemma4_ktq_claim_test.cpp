// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* gemma4_ktq_claim_test.cpp -- verify ABI 52 claim exports and rad_arch_probe for gemma4_ktq.so via dlopen. */
#include <rad_abi.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct MetaPack {
    RadModelMeta m{};
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    const RadModelMeta* build() {
        kp.clear();
        vp.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kp.push_back(keys[i].c_str());
            vp.push_back(vals[i].c_str());
        }
        m.n_kv = (int)keys.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

void check_probe(void* h) {
    using ProbeFn = int (*)(const RadModelMeta*, RadArchProbe*);
    const auto probe_fn = reinterpret_cast<ProbeFn>(dlsym(h, "rad_arch_probe"));
    if (!probe_fn) return;

    MetaPack text_meta;
    text_meta.m.arch_id = "gemma4";
    text_meta.m.name = "gemma4-unit";
    text_meta.m.quant = "ktq";
    text_meta.build();
    RadArchProbe p_text{};
    check(probe_fn(&text_meta.m, &p_text) == RAD_OK && p_text.shape_probe_ok == 0 &&
          p_text.control_vector_ok == 1 && p_text.chain_pays == RAD_CHAIN_ALWAYS &&
          p_text.draft_depth == 0 && p_text.draft_depth_fixed == 0 &&
          p_text.tree_pays == 0 && p_text.enc_merge == 0,
          "rad_arch_probe text-only fields");

    MetaPack head_meta = text_meta;
    head_meta.kv("draft.architectures", "Gemma4AssistantForCausalLM");
    head_meta.build();
    RadArchProbe p_head{};
    check(probe_fn(&head_meta.m, &p_head) == RAD_OK && p_head.shape_probe_ok == 0 &&
          p_head.control_vector_ok == 1 && p_head.chain_pays == RAD_CHAIN_ALWAYS &&
          p_head.draft_depth == 3 && p_head.draft_depth_fixed == 0 && p_head.tree_pays == 0,
          "rad_arch_probe assistant head fields");

    MetaPack moe_head_meta = head_meta;
    moe_head_meta.m.n_expert = 128;
    moe_head_meta.build();
    RadArchProbe p_moe{};
    check(probe_fn(&moe_head_meta.m, &p_moe) == RAD_OK && p_moe.draft_depth == 0 &&
          p_moe.draft_depth_fixed == 0 && p_moe.control_vector_ok == 1 &&
          p_moe.chain_pays == RAD_CHAIN_ALWAYS,
          "rad_arch_probe MoE suppresses assistant draft_depth");

    MetaPack df1_meta = text_meta;
    df1_meta.kv("draft.architectures", "DFlashDraftModel");
    df1_meta.kv("draft.block_size", "16");
    df1_meta.build();
    RadArchProbe p_df1{};
    check(probe_fn(&df1_meta.m, &p_df1) == RAD_OK && p_df1.draft_depth == 15 &&
          p_df1.draft_depth_fixed == 1 && p_df1.tree_pays == 0 &&
          p_df1.chain_pays == RAD_CHAIN_ALWAYS,
          "rad_arch_probe DFlash1 fields");

    MetaPack df2_meta = text_meta;
    df2_meta.kv("draft.architectures", "DFlash2DraftModel");
    df2_meta.kv("draft.block_size", "8");
    df2_meta.kv("vision_config.model_type", "gemma4_vision");
    df2_meta.kv("vision_config.num_hidden_layers", "27");
    df2_meta.kv("vision_config.pooling_kernel_size", "3");
    df2_meta.build();
    RadArchProbe p_df2{};
    check(probe_fn(&df2_meta.m, &p_df2) == RAD_OK && p_df2.draft_depth == 7 &&
          p_df2.draft_depth_fixed == 1 && p_df2.tree_pays == 1 &&
          p_df2.chain_pays == RAD_CHAIN_ALWAYS && p_df2.enc_merge == 9 &&
          p_df2.shape_probe_ok == 0 && p_df2.control_vector_ok == 1,
          "rad_arch_probe DFlash2 + vision fields");
}

void claims(const std::string& so, const char* want_id, const char* want_quant) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(dlsym(h, "rad_arch_claims"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(claims_fn != nullptr, "rad_arch_claims");
    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2 (ktq + legacy exl3)");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == want_id &&
                  cl[0].quant && std::string(cl[0].quant) == want_quant &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (gemma4, ktq, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == want_id &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (gemma4, exl3, NO_IMPORTS)");
        }
    }
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check(dlsym(h, "rad_arch_probe") != nullptr, "rad_arch_probe");
    check(dlsym(h, "rad_arch_chat_format") != nullptr, "rad_arch_chat_format");
    check_probe(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s gemma4_ktq.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "gemma4", "ktq");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
