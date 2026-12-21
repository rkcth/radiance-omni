// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* qwen4_ktq_claim_test.cpp -- verify ABI 52 multi-claim exports for qwen4_ktq.so via dlopen. */
#include <rad_abi.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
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

void probe_arch(int (*probe_fn)(const RadModelMeta*, RadArchProbe*), const char* arch_id) {
    RadModelMeta meta{};
    meta.arch_id = arch_id;
    meta.quant   = "ktq";
    RadArchProbe p{};
    check(probe_fn(&meta, &p) == RAD_OK, "probe(bare) == RAD_OK");
    check(p.shape_probe_ok == 1, "probe: shape_probe_ok == 1");
    check(p.kv_stream_ok == 1, "probe: kv_stream_ok == 1");
    check(p.chain_pays == RAD_CHAIN_ALWAYS, "probe: chain_pays == RAD_CHAIN_ALWAYS");
    check(p.control_vector_ok == 1, "probe: control_vector_ok == 1");
    check(p.state_f16_ok == 1, "probe: state_f16_ok == 1");
    check(p.ckpt_snap_ok == 1, "probe: ckpt_snap_ok == 1");
    check(p.draft_depth == 0 && p.enc_merge == 0, "probe(bare): draft_depth == 0, enc_merge == 0");

    const char* vk[] = { "vision_config.depth", "vision_config.spatial_merge_size" };
    const char* vv[] = { "27", "2" };
    meta.n_kv = 2;
    meta.kv_key = vk;
    meta.kv_val = vv;
    RadArchProbe pv{};
    check(probe_fn(&meta, &pv) == RAD_OK && pv.enc_merge == 4 && pv.draft_depth == 0,
          "probe(vision): enc_merge == 4");

    const char* mk[] = { "mtp_num_hidden_layers" };
    const char* mv[] = { "1" };
    meta.n_kv = 1;
    meta.kv_key = mk;
    meta.kv_val = mv;
    RadArchProbe pm{};
    check(probe_fn(&meta, &pm) == RAD_OK && pm.draft_depth == 3 && pm.enc_merge == 0,
          "probe(mtp): draft_depth == 3");

    const char* dk[] = {
        "draft.architectures", "draft.dflash_config.block_size",
        "vision_config.depth", "vision_config.spatial_merge_size"
    };
    const char* dv[] = { "DFlash2DraftModel", "8", "27", "2" };
    meta.n_kv = 4;
    meta.kv_key = dk;
    meta.kv_val = dv;
    RadArchProbe pd{};
    check(probe_fn(&meta, &pd) == RAD_OK && pd.draft_depth == 7 && pd.draft_depth_fixed == 1 &&
          pd.enc_merge == 4,
          "probe(dflash2+vision): draft_depth == 7, fixed, enc_merge == 4");
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s qwen4_ktq.so\n", argv[0]);
        return 2;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", argv[1], dlerror());
        return 2;
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto inf_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(
        dlsym(h, "rad_arch_claims"));
    const auto mi_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    const auto probe_fn = reinterpret_cast<int (*)(const RadModelMeta*, RadArchProbe*)>(
        dlsym(h, "rad_arch_probe"));
    const auto opt_cnt_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_option_count"));
    const auto opt_at_fn  = reinterpret_cast<const RadOptionSpec* (*)(int)>(
        dlsym(h, "rad_plugin_option_at"));

    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(dlsym(h, "rad_plugin_abi_layout") != nullptr, "rad_plugin_abi_layout");
    check(info != nullptr && info->name != nullptr && std::string(info->name) == "qwen4_ktq",
          "rad_plugin_info->name == qwen4_ktq");
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check(dlsym(h, "rad_arch_pass_key") != nullptr, "rad_arch_pass_key");
    check(claims_fn != nullptr, "rad_arch_claims");
    check(opt_cnt_fn != nullptr && opt_at_fn != nullptr, "ABI 52 plugin-options exports present");
    if (opt_cnt_fn && opt_at_fn) {
        check(opt_cnt_fn() == 3, "rad_plugin_option_count == 3");
        const RadOptionSpec* o0 = opt_at_fn(0);
        check(o0 != nullptr && o0->key && std::string(o0->key) == "f32-router",
              "option 0 key == f32-router");
        check(o0 != nullptr && o0->type == RAD_OPT_ENUM, "f32-router type == RAD_OPT_ENUM");
        check(o0 != nullptr && o0->deflt && std::string(o0->deflt) == "auto",
              "f32-router default == auto");
        check(o0 != nullptr && o0->n_values == 3 && o0->values &&
              std::string(o0->values[0]) == "auto" &&
              std::string(o0->values[1]) == "on" &&
              std::string(o0->values[2]) == "off",
              "f32-router enum values == {auto, on, off}");
        const RadOptionSpec* o1 = opt_at_fn(1);
        check(o1 != nullptr && o1->key && std::string(o1->key) == "f32-residual",
              "option 1 key == f32-residual");
        check(o1 != nullptr && o1->type == RAD_OPT_ENUM, "f32-residual type == RAD_OPT_ENUM");
        check(o1 != nullptr && o1->deflt && std::string(o1->deflt) == "auto",
              "f32-residual default == auto");
        check(o1 != nullptr && o1->n_values == 3 && o1->values &&
              std::string(o1->values[0]) == "auto" &&
              std::string(o1->values[1]) == "on" &&
              std::string(o1->values[2]) == "off",
              "f32-residual enum values == {auto, on, off}");
        const RadOptionSpec* o2 = opt_at_fn(2);
        check(o2 != nullptr && o2->key && std::string(o2->key) == "mtp-draft-head-q2",
              "option 2 key == mtp-draft-head-q2");
        check(o2 != nullptr && o2->type == RAD_OPT_ENUM, "mtp-draft-head-q2 type == RAD_OPT_ENUM");
        check(o2 != nullptr && o2->deflt && std::string(o2->deflt) == "on",
              "mtp-draft-head-q2 default == on");
        check(o2 != nullptr && o2->n_values == 3 && o2->values &&
              std::string(o2->values[0]) == "auto" &&
              std::string(o2->values[1]) == "on" &&
              std::string(o2->values[2]) == "off",
              "mtp-draft-head-q2 enum values == {auto, on, off}");
        check(opt_at_fn(-1) == nullptr && opt_at_fn(3) == nullptr,
              "rad_plugin_option_at out-of-range == nullptr");
    }

    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 6, "rad_arch_claims count == 6 (ktq + legacy exl3)");
        if (cl && n == 6) {
            const char* want_id[6] = { "qwen4exp", "qwen4moe", "qwen4", "qwen4exp", "qwen4moe", "qwen4" };
            const char* want_q[6]  = { "ktq",      "ktq",      "ktq",   "exl3",     "exl3",     "exl3"  };
            for (int i = 0; i < 6; ++i) {
                check(cl[i].arch_id && std::string(cl[i].arch_id) == want_id[i] &&
                      cl[i].quant && std::string(cl[i].quant) == want_q[i] &&
                      (cl[i].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                      "claim matches expected (arch_id, ktq|exl3, NO_IMPORTS)");
            }
        }
    }

    check(probe_fn != nullptr, "rad_arch_probe");
    if (probe_fn) {
        probe_arch(probe_fn, "qwen4exp");
        probe_arch(probe_fn, "qwen4moe");
        probe_arch(probe_fn, "qwen4");
        RadModelMeta bad{};
        bad.arch_id = "unknown_arch";
        bad.quant   = "ktq";
        RadArchProbe pb{};
        check(probe_fn(&bad, &pb) == RAD_E_UNSUPPORTED, "probe(unknown) == RAD_E_UNSUPPORTED");
    }

    dlclose(h);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
