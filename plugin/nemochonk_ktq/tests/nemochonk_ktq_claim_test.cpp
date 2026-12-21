// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemochonk_ktq_claim_test.cpp: Verify ABI 52 exports, probe, and chat format via dlopen. */
#include <rad_abi.h>
#include <rad_abi_layout.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void check_probe(void* h) {
    using ProbeFn = int (*)(const RadModelMeta*, RadArchProbe*);
    const auto probe_fn = reinterpret_cast<ProbeFn>(dlsym(h, "rad_arch_probe"));
    check(probe_fn != nullptr, "rad_arch_probe");
    if (!probe_fn) return;

    RadModelMeta base{};
    base.arch_id = "mistrallarge5";
    base.quant = "ktq";
    base.n_layers = 72;
    base.n_embd = 3072;
    base.n_vocab = 131072;

    RadArchProbe p_null{};
    check(probe_fn(nullptr, &p_null) == RAD_E_INVAL && probe_fn(&base, nullptr) == RAD_E_INVAL,
          "rad_arch_probe rejects nullptr");

    const char* keys[] = { "mtp.n_layers", "mtp.depth" };
    const char* vals[] = { "1", "3" };
    base.n_kv = 2;
    base.kv_key = keys;
    base.kv_val = vals;

    RadArchProbe p{};
    check(probe_fn(&base, &p) == RAD_OK && p.shape_probe_ok == 1 &&
          p.chain_pays == RAD_CHAIN_ALWAYS && p.kv_fp8_ok == 1 && p.draft_depth == 3,
          "rad_arch_probe succeeds with chain_pays=RAD_CHAIN_ALWAYS, kv_fp8_ok=1, draft_depth=3");
}

void verify_so(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto info_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(dlsym(h, "rad_arch_claims"));
    const auto chat_fn = reinterpret_cast<const RadChatFormat* (*)()>(dlsym(h, "rad_arch_chat_format"));

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    check(info_fn != nullptr, "rad_plugin_info");
    if (info_fn) {
        const RadPluginInfo* info = info_fn();
        check(info != nullptr && info->kind == RAD_PLUGIN_ARCH && info->name &&
              std::string(info->name) == "nemochonk_ktq",
              "rad_plugin_info matches nemochonk_ktq arch");
    }
    check(claims_fn != nullptr, "rad_arch_claims");
    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2 (ktq + legacy exl3)");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == "mistrallarge5" &&
                  cl[0].quant && std::string(cl[0].quant) == "ktq" &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (mistrallarge5, ktq, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == "mistrallarge5" &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (mistrallarge5, exl3, NO_IMPORTS)");
        }
    }
    const RadChatFormat* cf = chat_fn ? chat_fn() : nullptr;
    check(cf != nullptr && cf->name && std::strcmp(cf->name, "plugin:mistrallarge5") == 0 &&
          cf->reasoning_open && std::strcmp(cf->reasoning_open, "[THINK]") == 0 &&
          cf->name_prefix && std::strcmp(cf->name_prefix, "[TOOL_CALLS]") == 0,
          "rad_arch_chat_format matches Tekken v15 grammar");
    const auto multi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    check(multi_fn != nullptr && multi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check_probe(h);
    dlclose(h);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s nemochonk_ktq.so\n", argv[0]);
        return 2;
    }
    verify_so(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    std::printf("nemochonk_ktq_claim_test: ALL PASS\n");
    return 0;
}
