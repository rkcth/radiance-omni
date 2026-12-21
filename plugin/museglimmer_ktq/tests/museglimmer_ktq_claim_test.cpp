// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* museglimmer_ktq_claim_test.cpp -- verify ABI 52 claim exports, chat format, and rad_arch_probe
 * for museglimmer_ktq.so via dlopen. */
#include <rad_abi.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    check(probe_fn != nullptr, "rad_arch_probe symbol present");
    if (!probe_fn) return;

    MetaPack text_meta;
    text_meta.m.arch_id = "museglimmer";
    text_meta.m.name = "museglimmer-unit";
    text_meta.m.quant = "ktq";
    text_meta.build();
    RadArchProbe p_text{};
    check(probe_fn(&text_meta.m, &p_text) == RAD_OK && p_text.shape_probe_ok == 0 &&
          p_text.chain_pays == RAD_CHAIN_ALWAYS && p_text.draft_depth == 0 &&
          p_text.draft_depth_fixed == 0 && p_text.enc_merge == 0 &&
          p_text.control_vector_ok == 1,
          "rad_arch_probe text-only fields + control_vector_ok");

    MetaPack v10_meta = text_meta;
    v10_meta.kv("vision_config.num_hidden_layers", "50");
    v10_meta.build();
    RadArchProbe p_v10{};
    check(probe_fn(&v10_meta.m, &p_v10) == RAD_OK && p_v10.enc_merge == 4 &&
          p_v10.chain_pays == RAD_CHAIN_ALWAYS && p_v10.shape_probe_ok == 0,
          "rad_arch_probe Muse 1.0 vision enc_merge == 4");

    MetaPack v15_meta = v10_meta;
    v15_meta.kv("vision_config.video_compression_ratio", "4");
    v15_meta.kv("draft.architectures", "DFlash2DraftModel");
    v15_meta.kv("draft.dflash_config.block_size", "16");
    v15_meta.build();
    unsetenv("RADIANCE_MUSE_DRAFT_TREE");
    RadArchProbe p_v15{};
    check(probe_fn(&v15_meta.m, &p_v15) == RAD_OK && p_v15.enc_merge == 16 &&
          p_v15.draft_depth == 15 && p_v15.draft_depth_fixed == 1 &&
          p_v15.tree_pays == 0 && p_v15.chain_pays == RAD_CHAIN_ALWAYS &&
          p_v15.shape_probe_ok == 0 && p_v15.control_vector_ok == 1,
          "rad_arch_probe Muse 1.5 vision vcr=4 (enc_merge=16) + DFlash2 + control_vector_ok");

    setenv("RADIANCE_MUSE_DRAFT_TREE", "1", 1);
    RadArchProbe p_v15_tree{};
    check(probe_fn(&v15_meta.m, &p_v15_tree) == RAD_OK && p_v15_tree.tree_pays == 1 &&
          p_v15_tree.draft_depth == 15 && p_v15_tree.draft_depth_fixed == 1,
          "rad_arch_probe Muse 1.5 DFlash2 tree_pays=1 under RADIANCE_MUSE_DRAFT_TREE=1");

    MetaPack df1_meta = text_meta;
    df1_meta.kv("draft.architectures", "DFlashDraftModel");
    df1_meta.kv("draft.block_size", "16");
    df1_meta.build();
    RadArchProbe p_df1{};
    check(probe_fn(&df1_meta.m, &p_df1) == RAD_OK && p_df1.draft_depth == 15 &&
          p_df1.draft_depth_fixed == 1 && p_df1.tree_pays == 0 &&
          p_df1.chain_pays == RAD_CHAIN_ALWAYS,
          "rad_arch_probe Muse 1.0 DFlash1 fields");
    unsetenv("RADIANCE_MUSE_DRAFT_TREE");
}

void check_chat_format(void* h) {
    using ChatFn = const RadChatFormat* (*)(const RadModelMeta*);
    const auto chat_fn = reinterpret_cast<ChatFn>(dlsym(h, "rad_arch_chat_format"));
    check(chat_fn != nullptr, "rad_arch_chat_format symbol present");
    if (!chat_fn) return;
    RadModelMeta m{};
    m.arch_id = "museglimmer";
    const RadChatFormat* f = chat_fn(&m);
    check(f != nullptr && f->struct_size == sizeof(RadChatFormat), "chat format struct_size");
    if (!f) return;
    check(f->reasoning_open && std::strcmp(f->reasoning_open, "to=self<|message|>") == 0,
          "chat format reasoning_open");
    check(f->content_open && std::strcmp(f->content_open, "to=user<|message|>") == 0,
          "chat format content_open");
    check(f->section_open && std::strcmp(f->section_open, "<atem:function_calls>") == 0,
          "chat format ATEM section_open");
    check(f->reasoning_in_prompt == RAD_CHAT_THINK_NEVER, "chat format reasoning_in_prompt");
    check(f->args_form == RAD_CHAT_ARGS_MUSE, "chat format args_form == RAD_CHAT_ARGS_MUSE");
    check(f->n_reasoning_breaks == 0, "chat format n_reasoning_breaks == 0");
}

void claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto info_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(dlsym(h, "rad_arch_claims"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION,
          "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(info_fn != nullptr && info_fn()->name &&
          std::string(info_fn()->name) == "museglimmer_ktq",
          "rad_plugin_info name == museglimmer_ktq");
    check(claims_fn != nullptr, "rad_arch_claims present");
    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2 (ktq + legacy exl3)");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == "museglimmer" &&
                  cl[0].quant && std::string(cl[0].quant) == "ktq" &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (museglimmer, ktq, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == "museglimmer" &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (museglimmer, exl3, NO_IMPORTS)");
        }
    }
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check_probe(h);
    check_chat_format(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s museglimmer_ktq.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
