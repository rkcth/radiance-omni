/* hats_turn_context_test.cpp -- Unit tests for HATS Phase 2 minimal C++ runtime primitives:
 *   1. 4-bit deterministic CastTurnContext + bounded O(min(len, 64 KiB)) tool-error detector,
 *   2. Per-route required/forbidden turn-context eligibility masks (100% single-turn immunity),
 *   3. Factorized dual-slot routing (THINK_ROUTE + persisted OUTPUT_ROUTE across role:tool turns),
 *   4. Turn-adaptive Stage-2 zero-KV force_close budgets (diag vs routine vs default),
 *   5. 100% bit-exact backward compatibility on legacy v1/v2 .hats manifests & hostile validation.
 */
#include "rad_test.h"

#include "cvec.h"
#include "format/hats.h"
#include "plugin_loader.h"
#include "rad_core.h"
#include "sched/derive.h"
#include "server/oai.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace rad;
using rad::server::cast_compute_turn_context;
using rad::server::json;

namespace {

const RadKernelInfo* host_kernel(const char* libname, const char* op) {
    static std::vector<std::pair<std::string, std::unique_ptr<KernelPlugin>>> cache;
    KernelPlugin* plug = nullptr;
    for (auto& kv : cache) {
        if (kv.first == libname) { plug = kv.second.get(); break; }
    }
    if (!plug) {
        auto p = std::make_unique<KernelPlugin>();
        const std::string h = ::home();
        for (const std::string& cand : { h + "/kernels/" + libname,
                                         std::string("build/radiance_home/kernels/") + libname,
                                         std::string("./") + libname }) {
            if (p->open(cand.c_str(), false)) break;
        }
        if (!p->handle) return nullptr;
        plug = p.get();
        cache.emplace_back(libname, std::move(p));
    }
    return plug->find_if([op](const RadKernelInfo* k) {
        return k->op && std::strcmp(k->op, op) == 0;
    });
}

RadTensor mk_tensor(void* p, uint32_t dt, int64_t a, int64_t b = 0) {
    RadTensor t{};
    t.data  = p;
    t.dtype = dt;
    if (b > 0) {
        t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1;
    } else {
        t.rank = 1; t.shape[0] = a; t.stride[0] = 1;
    }
    return t;
}

int write_phase2_synth_hats(const std::string& path, int64_t D, int64_t R, int64_t E,
                            const Json& extra_cast_fields, const Json* think_exit_obj,
                            std::string* err) {
    Json man = Json::object();
    man["mode"]        = "cast";
    man["scale"]       = 1.0;
    man["model_hint"]  = "gemma4";
    man["hc_streams"]  = 1;
    man["per_stream"]  = false;
    man["layer_range"] = Json::array({ 4, 6 });

    Json cj = Json::object();
    cj["router_layer"] = 3;
    cj["n_routes"]     = R;
    cj["n_experts"]    = E;
    Json rnames = Json::array(), enames = Json::array(), rbias = Json::array(), rmap = Json::array();
    for (int64_t r = 0; r < R; ++r) {
        rnames.push_back(r == 0 ? "reason" : (r == 1 ? "prose_de" : (r == 2 ? "error_recovery" : "route_" + std::to_string(r))));
        rbias.push_back(0.0);
        if (r == 0)      rmap.push_back(Json::array({ -1, 0, -1 }));
        else if (r == 1) rmap.push_back(Json::array({ -1, -1, 1 < E ? 1 : 0 }));
        else             rmap.push_back(Json::array({ 2 < E ? 2 : 0, 0, -1 }));
    }
    for (int64_t e = 0; e < E; ++e) enames.push_back("exp_" + std::to_string(e));
    cj["route_names"]  = rnames;
    cj["expert_names"] = enames;
    cj["router_bias"]  = rbias;
    cj["route_map"]    = rmap;
    cj["think_after"]  = 16;
    cj["min_margin"]   = 0.05;
    if (extra_cast_fields.is_object()) {
        for (auto it = extra_cast_fields.begin(); it != extra_cast_fields.end(); ++it)
            cj[it.key()] = it.value();
    }
    if (think_exit_obj) cj["think_exit"] = *think_exit_obj;
    man["cast"] = cj;

    std::vector<float> r_mu((size_t) D, 0.0f);
    std::vector<float> r_w((size_t)(R * D), 0.0f);
    for (int64_t r = 0; r < R; ++r) r_w[(size_t)(r * D + (r % D))] = 1.0f;
    std::vector<std::vector<float>> dir_bufs;
    std::vector<HatsTensorWrite> tensors;
    tensors.push_back({ "router.mu", HATS_DTYPE_F32, { (uint64_t) D },
                        r_mu.data(), r_mu.size() * sizeof(float) });
    tensors.push_back({ "router.w", HATS_DTYPE_F32, { (uint64_t) R, (uint64_t) D },
                        r_w.data(), r_w.size() * sizeof(float) });
    for (int l = 4; l <= 6; ++l) {
        std::vector<float> d((size_t)(E * D), 0.0f);
        for (int64_t e = 0; e < E; ++e) d[(size_t)(e * D + ((l + e) % D))] = 1.0f;
        dir_bufs.push_back(std::move(d));
        tensors.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                            { (uint64_t) E, (uint64_t) D },
                            dir_bufs.back().data(), dir_bufs.back().size() * sizeof(float) });
    }
    return hats_write_file(path, man, tensors, 1u, "1.0.0", err);
}

}  /* namespace */

/* ------------------------------------------------------------------ 1. CastTurnContext & Error Detector */

TEST(turn_context_all_four_bits_and_error_detector) {
    /* Positive tool-error cases. */
    CHECK(cast_tool_output_has_error("Exit code: 1\n"));
    CHECK(cast_tool_output_has_error("Command exited with status 2"));
    CHECK(cast_tool_output_has_error("Process exited with -1"));
    CHECK(cast_tool_output_has_error("returned non-zero exit status 127"));
    CHECK(cast_tool_output_has_error("Traceback (most recent call last):\n  File \"a.py\", line 3\nZeroDivisionError: division by zero"));
    CHECK(cast_tool_output_has_error("FAILED tests/test_foo.py::test_bar - assert 1 == 2"));
    CHECK(cast_tool_output_has_error("========== 2 failed, 14 passed in 0.42s =========="));
    CHECK(cast_tool_output_has_error("E   AssertionError: expected 42, got 0"));
    CHECK(cast_tool_output_has_error("ValueError: invalid literal for int()"));
    CHECK(cast_tool_output_has_error("Error: file not found"));
    CHECK(cast_tool_output_has_error("src/main.cpp:42:10: error: 'foo' was not declared"));
    CHECK(cast_tool_output_has_error("edit mismatch: old_string not found in file"));
    CHECK(cast_tool_output_has_error("Hunk #2 FAILED at 88."));
    CHECK(cast_tool_output_has_error("{\"is_error\": true, \"output\": \"boom\"}"));
    CHECK(cast_tool_output_has_error("{\"exit_code\": 1, \"stdout\": \"\"}"));
    CHECK(cast_tool_output_has_error("==1234==ERROR: AddressSanitizer: heap-buffer-overflow"));

    /* Negative (clean / non-error) cases — MUST NOT false-positive on read_file or passing runs! */
    CHECK(!cast_tool_output_has_error(""));
    CHECK(!cast_tool_output_has_error("Exit code: 0\nAll 42 tests passed."));
    CHECK(!cast_tool_output_has_error("========== 0 failed, 18 passed in 0.12s =========="));
    CHECK(!cast_tool_output_has_error("Edit applied successfully to core/cvec.cpp."));
    CHECK(!cast_tool_output_has_error("  12: class CustomError(Exception):\n  13:     pass\n  14: raise ValueError('msg')"));
    CHECK(!cast_tool_output_has_error("{\"is_error\": false, \"exit_code\": 0, \"status\": \"ok\"}"));

    /* Bounded scan: huge 200 KiB payload with error at head or tail still detected in O(64 KiB). */
    std::string big_tail(200000, 'a');
    big_tail += "\nExit code: 1\n";
    CHECK(cast_tool_output_has_error(big_tail));
    std::string big_head = "Traceback (most recent call last):\n" + std::string(200000, 'b');
    CHECK(cast_tool_output_has_error(big_head));
    std::string big_clean(200000, 'c');
    CHECK(!cast_tool_output_has_error(big_clean));

    /* Single-turn prompts -> 0x0. */
    uint64_t h1 = 0, h6 = 0, h7 = 0;
    int u1 = -1, u6 = -1, u7 = -1;
    const json single = json::array({
        { { "role", "system" }, { "content", "You are helpful." } },
        { { "role", "user" },   { "content", "Bitte fixe den Bug in foo.py" } }
    });
    CHECK_EQ((int) cast_compute_turn_context(single, false, &h1, &u1), 0x0);
    CHECK(h1 != 0);
    CHECK_EQ(u1, 1);

    /* Single-turn continue_final_message -> still 0x0 (trailing partial assistant is current turn). */
    json single_cont = single;
    single_cont.push_back({ { "role", "assistant" }, { "content", "Sure, " } });
    CHECK_EQ((int) cast_compute_turn_context(single_cont, /*continue_final=*/true), 0x0);
    CHECK_EQ((int) cast_compute_turn_context(single_cont, /*continue_final=*/false), 0x1);

    /* Multi-turn user follow-up -> 0x1 (is_multi_turn only). */
    const json mt_user = json::array({
        { { "role", "user" },      { "content", "Hi" } },
        { { "role", "assistant" }, { "content", "Hello" } },
        { { "role", "user" },      { "content", "Follow up" } }
    });
    CHECK_EQ((int) cast_compute_turn_context(mt_user), 0x1);

    /* Multi-turn routine tool OK -> 0x3 (is_multi_turn | last_role_is_tool). */
    const json mt_tool_ok = json::array({
        { { "role", "system" },    { "content", "You are helpful." } },
        { { "role", "user" },      { "content", "Bitte fixe den Bug in foo.py" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "Exit code: 0\n12 passed" } }
    });
    CHECK_EQ((int) cast_compute_turn_context(mt_tool_ok, false, &h6, &u6), 0x3);
    CHECK_EQ(h6, h1); /* Exact same user-turn prefix hash across Turn 1 -> Turn 2! */
    CHECK_EQ(u6, 1);

    /* Multi-turn tool error (single turn, even with 2 parallel failing tool results) -> 0x7 (bit 3 == 0!). */
    const json mt_parallel_err = json::array({
        { { "role", "system" },    { "content", "You are helpful." } },
        { { "role", "user" },      { "content", "Bitte fixe den Bug in foo.py" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "OK" } },
        { { "role", "tool" },      { "content", "FAILED tests/test_foo.py::test_x" } }
    });
    CHECK_EQ((int) cast_compute_turn_context(mt_parallel_err, false, &h6, &u6), 0x7);
    CHECK_EQ(h6, h1);

    /* Two consecutive failing tool turns -> 0xF (all 4 bits set!). */
    const json mt_consec_err = json::array({
        { { "role", "user" },      { "content", "Fix foo" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "Exit code: 1\nAssertionError" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "edit mismatch: old_string not found" } }
    });
    CHECK_EQ((int) cast_compute_turn_context(mt_consec_err), 0xF);

    /* Non-consecutive failing tool turns (err -> ok -> err) -> 0x7 (bit 3 == 0!). */
    const json mt_nonconsec = json::array({
        { { "role", "user" },      { "content", "Fix foo" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "Exit code: 1" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "Exit code: 0\nOK" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "FAILED tests/a.py" } }
    });
    CHECK_EQ((int) cast_compute_turn_context(mt_nonconsec), 0x7);

    /* User intervention between two failing tool turns breaks consecutive streak -> 0x7! */
    const json mt_user_breaks = json::array({
        { { "role", "system" },    { "content", "You are helpful." } },
        { { "role", "user" },      { "content", "Bitte fixe den Bug in foo.py" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "Exit code: 1" } },
        { { "role", "user" },      { "content", "Now write the answer in English." } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "Exit code: 1" } }
    });
    CHECK_EQ((int) cast_compute_turn_context(mt_user_breaks, false, &h7, &u7), 0x7);
    CHECK(h7 != h1); /* New user turn MUST produce a new hash! */
    CHECK_EQ(u7, 4);

    /* Structured tool-message error fields (`is_error`, `exit_code`, `status`). */
    const json mt_struct_err = json::array({
        { { "role", "user" },      { "content", "Run" } },
        { { "role", "assistant" }, { "content", "" } },
        { { "role", "tool" },      { "content", "opaque" }, { "is_error", true } }
    });
    CHECK_EQ((int) cast_compute_turn_context(mt_struct_err), 0x7);
}

/* ------------------------------------------------------------------ 2. Manifest Roundtrip & Hostile Validation */

TEST(hats_manifest_phase2_roundtrip_and_hostile_validation) {
    const std::string dir = radtest::tmpdir() + "/hats_p2_man";
    std::filesystem::create_directories(dir);
    std::string err;

    /* A. Legacy manifest (no Phase 2 fields) -> 100% legacy defaults & bit-exact compat slot. */
    const std::string p_leg = dir + "/legacy.hats";
    CHECK_EQ(write_phase2_synth_hats(p_leg, 16, 3, 3, Json::object(), nullptr, &err), RAD_OK);
    ControlVector cv_leg;
    CHECK_EQ(control_vector_load(p_leg, "gemma4", 16, 8, &cv_leg, &err), RAD_OK);
    CHECK(!cv_leg.cast_has_route_ctx_masks);
    CHECK(!cv_leg.cast_factorized_output_route);
    CHECK(!cv_leg.cast_think_exit.has_turn_adaptive());
    /* All compat_dst entries are exact 0.0f on legacy manifest. */
    for (int r = 0; r < 3; ++r) {
        CHECK_EQ(cv_leg.cast_router_data[(size_t)((1 + 3) * 16 + 3 + r)], 0.0f);
    }

    /* B. Full Phase 2 manifest round-trip. */
    Json extra = Json::object();
    extra["required_ctx_bits"]       = Json::array({ 0, 0, 5 });
    extra["forbidden_ctx_bits"]      = Json::array({ 0, 0, 0 });
    extra["factorized_output_route"] = true;
    extra["output_routes"]           = Json::array({ "reason", "prose_de" });
    extra["think_routes"]            = Json::array({ "reason", "error_recovery" });
    extra["output_min_margin"]       = 0.12;
    Json te = Json::object();
    te["enabled"]                       = true;
    te["min_think_tokens"]              = 512;
    te["pid_gate_index"]                = -1;
    te["max_think_tokens"]              = 2048;
    te["diag_max_think_tokens"]         = 3584;
    te["routine_max_think_tokens"]      = 1536;
    te["reserve_output_tokens"]         = 2048;
    te["diag_reserve_output_tokens"]    = 1024;
    te["routine_reserve_output_tokens"] = 2560;
    te["ramp_tokens"]                   = 256;
    const std::string p_p2 = dir + "/phase2.hats";
    CHECK_EQ(write_phase2_synth_hats(p_p2, 16, 3, 3, extra, &te, &err), RAD_OK);
    ControlVector cv_p2;
    CHECK_EQ(control_vector_load(p_p2, "gemma4", 16, 8, &cv_p2, &err), RAD_OK);
    CHECK(cv_p2.cast_has_route_ctx_masks);
    CHECK_EQ(cv_p2.cast_route_ctx_required.size(), 3u);
    CHECK_EQ((int) cv_p2.cast_route_ctx_required[2], 5);
    CHECK(cv_p2.cast_factorized_output_route);
    CHECK_EQ((unsigned) cv_p2.cast_think_route_mask,  (1u << 0) | (1u << 2));
    CHECK_EQ((unsigned) cv_p2.cast_output_route_mask, (1u << 0) | (1u << 1));
    CHECK_NEAR(cv_p2.cast_output_min_margin, 0.12f, 1e-6);
    CHECK(cv_p2.cast_salt != cv_leg.cast_salt);
    /* Verify packed 24-bit integer in compat_dst[2] == (5 << 16). */
    CHECK_EQ((uint32_t)(int) cv_p2.cast_router_data[(size_t)((1 + 3) * 16 + 3 + 2)], (5u << 16));
    CHECK(cv_p2.cast_think_exit.has_turn_adaptive());
    CHECK_EQ(cv_p2.cast_think_exit.diag_max_think_tokens, 3584);
    CHECK_EQ(cv_p2.cast_think_exit.routine_max_think_tokens, 1536);
    CHECK_EQ(cv_p2.cast_think_exit.diag_reserve_output_tokens, 1024);
    CHECK_EQ(cv_p2.cast_think_exit.routine_reserve_output_tokens, 2560);

    /* C. Hostile / malformed manifest inputs -> ALL rejected cleanly with RAD_E_INVAL. */
    auto expect_bad = [&](const std::string& tag, const Json& bad_extra, const Json* bad_te = nullptr) {
        const std::string bp = dir + "/bad_" + tag + ".hats";
        CHECK_EQ(write_phase2_synth_hats(bp, 16, 3, 3, bad_extra, bad_te, &err), RAD_OK);
        ControlVector bad_cv;
        const int rc = control_vector_load(bp, "gemma4", 16, 8, &bad_cv, &err);
        CHECK_EQ(rc, (int) RAD_E_INVAL);
    };
    expect_bad("len",      Json{ { "required_ctx_bits", Json::array({ 0, 1 }) } });
    expect_bad("oob_hi",   Json{ { "required_ctx_bits", Json::array({ 0, 0, 16 }) } });
    expect_bad("oob_lo",   Json{ { "forbidden_ctx_bits", Json::array({ -1, 0, 0 }) } });
    expect_bad("overlap",  Json{ { "required_ctx_bits", Json::array({ 0, 0, 5 }) },
                                 { "forbidden_ctx_bits", Json::array({ 0, 0, 4 }) } });
    expect_bad("dual_key", Json{ { "required_ctx_bits", Json::array({ 0, 0, 1 }) },
                                 { "route_ctx_required", Json::array({ 0, 0, 1 }) } });
    expect_bad("bad_bool", Json{ { "factorized_output_route", "yes" } });
    expect_bad("bad_or",   Json{ { "factorized_output_route", true },
                                 { "output_routes", Json::array({ "nonexistent" }) } });
    expect_bad("empty_tr", Json{ { "factorized_output_route", true },
                                 { "think_routes", Json::array() } });
    expect_bad("bad_omm",  Json{ { "output_min_margin", -0.5 } });
    Json bad_te = Json{ { "enabled", true }, { "diag_max_think_tokens", -5 } };
    expect_bad("bad_te",   Json::object(), &bad_te);
}

/* ------------------------------------------------------------------ 3. Route Eligibility Masks (libref + libavx) */

TEST(route_eligibility_masks_single_turn_bit_exact_ref_and_avx) {
    const RadKernelInfo* kr_ref = host_kernel("libref.so", "hc_cast_route");
    const RadKernelInfo* kr_avx = host_kernel("libavx.so", "hc_cast_route");
    if (!kr_ref) ARTIFACT_MISSING("libref.so with hc_cast_route");

    auto run_for_backend = [&](const RadKernelInfo* kr) {
        if (!kr) return;
        for (const int64_t hc : { (int64_t) 1, (int64_t) 4 }) {
            const int64_t n = 8, hn = hc * n, R = 4, S = 8;
            /* Routes:
             *   0: axis 0, req=0, forb=0 (base)
             *   1: axis 1, req=0, forb=0 (base)
             *   2: axis 2, req=0x5 (is_multi_turn | tool_had_error), forb=0
             *   3: axis 3, req=0, forb=0x1 (single-turn only!) */
            std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R), 0.0f);
            for (int r = 0; r < R; ++r) rtbl[(size_t)((1 + r) * n + r)] = 1.0f;
            float* compat = rtbl.data() + (1 + R) * n + R;
            compat[2] = (float)(5u << 16);  /* req = 0x5 */
            compat[3] = (float)(1u << 20);  /* forb = 0x1 */

            /* Build a 2-route baseline table (ONLY routes 0 & 1) to prove 100% single-turn immunity. */
            std::vector<float> rtbl_base((size_t)((1 + 2) * n + 2 * 2), 0.0f);
            rtbl_base[(size_t)(1 * n + 0)] = 1.0f;
            rtbl_base[(size_t)(2 * n + 1)] = 1.0f;

            /* 4 test rows:
             *   row 0 (slot 0, ctx=0x0 single-turn): h strongly aligns with route 2 (masked!) + slight route 0 -> MUST pick 0!
             *   row 1 (slot 1, ctx=0x7 tool_had_error): same h -> route 2 is ELIGIBLE -> MUST pick 2!
             *   row 2 (slot 2, ctx=0x3 tool_ok): same h -> route 2 (needs 0x4) still MASKED -> MUST pick 0!
             *   row 3 (slot 3, ctx=0x1 multi_turn): h aligns with route 3 (forb=0x1!) + slight route 1 -> MUST pick 1! */
            const int64_t M = 4;
            std::vector<float> h((size_t)(M * hn), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                for (int r = 0; r < 3; ++r) {
                    h[(size_t)((r * hc + s) * n + 2)] = 10.0f;
                    h[(size_t)((r * hc + s) * n + 0)] =  1.0f;
                }
                h[(size_t)((3 * hc + s) * n + 3)] = 10.0f;
                h[(size_t)((3 * hc + s) * n + 1)] =  1.0f;
            }
            std::vector<int32_t> on = {
                (0x0 << 16) | (0 << 8) | 1,
                (0x7 << 16) | (1 << 8) | 1,
                (0x3 << 16) | (2 << 8) | 1,
                (0x1 << 16) | (3 << 8) | 1,
            };
            std::vector<int32_t> sr((size_t) S, -1);
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S),
                RAD_F64("min_margin", 0.05), RAD_F64("soft_margin", 0.5), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[4] = {
                mk_tensor(h.data(), RAD_F32, M, hn),
                mk_tensor(rtbl.data(), RAD_F32, (int64_t) rtbl.size()),
                mk_tensor(on.data(), RAD_I32, M),
                mk_tensor(sr.data(), RAD_I32, S),
            };
            RadArgs aa{ ts, 4, ps, 8, nullptr, 0 };
            CHECK_OK(kr->launch(&aa, nullptr));
            CHECK_EQ(sr[0] & 0xF, 0);
            CHECK_EQ(sr[1] & 0xF, 2);
            CHECK_EQ(sr[2] & 0xF, 0);
            CHECK_EQ(sr[3] & 0xF, 1);

            /* Verify bit-exact packed route value (route + confidence cq) for row 0 vs 2-route baseline! */
            std::vector<int32_t> on_b = { (0 << 8) | 1 };
            std::vector<int32_t> sr_b((size_t) S, -1);
            const RadParam ps_b[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", 2), RAD_INT("max_slots", S),
                RAD_F64("min_margin", 0.05), RAD_F64("soft_margin", 0.5), RAD_STR("dtype", "f32"),
            };
            RadTensor ts_b[4] = {
                mk_tensor(h.data(), RAD_F32, 1, hn),
                mk_tensor(rtbl_base.data(), RAD_F32, (int64_t) rtbl_base.size()),
                mk_tensor(on_b.data(), RAD_I32, 1),
                mk_tensor(sr_b.data(), RAD_I32, S),
            };
            RadArgs ab{ ts_b, 4, ps_b, 8, nullptr, 0 };
            CHECK_OK(kr->launch(&ab, nullptr));
            /* Note: row 0 had route 3 also eligible (score 0 vs route 1 score 0), so margin & cq match! */
            CHECK_EQ(sr[0], sr_b[0]);

            /* Edge case: n_eligible == 0 (all routes require 0x8, ctx=0x0) -> clean -1 abstain! */
            std::vector<float> rtbl_none = rtbl;
            float* c_none = rtbl_none.data() + (1 + R) * n + R;
            for (int r = 0; r < R; ++r) c_none[r] = (float)(8u << 16);
            std::vector<int32_t> sr_none((size_t) S, 7);
            std::vector<int32_t> on_none = { (0x0 << 16) | (0 << 8) | 1 };
            const RadParam ps_1[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S),
                RAD_F64("min_margin", 0.5), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts_none[4] = {
                mk_tensor(h.data(), RAD_F32, 1, hn),
                mk_tensor(rtbl_none.data(), RAD_F32, (int64_t) rtbl_none.size()),
                mk_tensor(on_none.data(), RAD_I32, 1),
                mk_tensor(sr_none.data(), RAD_I32, S),
            };
            RadArgs an{ ts_none, 4, ps_1, 8, nullptr, 0 };
            CHECK_OK(kr->launch(&an, nullptr));
            CHECK_EQ(sr_none[0], -1);

            /* Edge case: n_eligible == 1 (only route 2 eligible for ctx=0x8) -> wins even with min_margin=0.5! */
            c_none[2] = (float)(8u << 16);
            for (int r = 0; r < R; ++r) if (r != 2) c_none[r] = (float)(8u << 20); /* forb=0x8 */
            on_none[0] = (0x8 << 16) | (0 << 8) | 1;
            sr_none[0] = -1;
            CHECK_OK(kr->launch(&an, nullptr));
            CHECK_EQ(sr_none[0] & 0xF, 2);

            /* Edge case: minimal rtbl WITHOUT compat tail -> must succeed cleanly under ASan! */
            std::vector<float> rtbl_min((size_t)((1 + 2) * n + 2), 0.0f);
            rtbl_min[(size_t)(1 * n + 0)] = 1.0f;
            rtbl_min[(size_t)(2 * n + 1)] = 1.0f;
            sr_b[0] = -1;
            ts_b[1] = mk_tensor(rtbl_min.data(), RAD_F32, (int64_t) rtbl_min.size());
            CHECK_OK(kr->launch(&ab, nullptr));
            CHECK_EQ(sr_b[0] & 0xF, 0);
        }
    };
    run_for_backend(kr_ref);
    run_for_backend(kr_avx);
}

/* ------------------------------------------------------------------ 4. Factorized OUTPUT_ROUTE Persistence & Guards */

TEST(factorized_output_route_multiturn_persistence_and_guards) {
    const RadKernelInfo* kr_ref = host_kernel("libref.so", "hc_cast_route");
    const RadKernelInfo* ka_ref = host_kernel("libref.so", "hc_cast_add");
    const RadKernelInfo* kr_avx = host_kernel("libavx.so", "hc_cast_route");
    const RadKernelInfo* ka_avx = host_kernel("libavx.so", "hc_cast_add");
    if (!kr_ref || !ka_ref) ARTIFACT_MISSING("libref.so with hc_cast_route and hc_cast_add");

    const int d_idx = derive_index("cast_on_rows");
    CHECK(d_idx >= 0);

    /* A. End-to-end d_cast_on_rows + CastOutRouteCache + Guard 2 + Soft-Shield verification. */
    CastOutRouteCache cache(4);
    std::array<uint64_t, kCastMaxSeqSlots> valid_seq{};
    std::vector<CastOutRouteSeed> seeds;
    std::vector<CastRouteEvent> events;

    /* Minimal vocab with newline (tok 10), triple-backtick fence (tok 20), and plain text (tok 30). */
    auto fvocab = CastFenceVocab::build(
        64,
        [](int32_t id) -> std::string {
            if (id == 10) return "\n";
            if (id == 20) return "```";
            if (id == 30) return "hello";
            return "";
        },
        {}, {});
    CHECK(fvocab != nullptr);

    CastRuntimeConfig cfg{};
    cfg.has_route_ctx_masks     = true;
    cfg.factorized_output_route = true;
    cfg.suspend_in_code_fences  = true;
    cfg.fence_vocab             = fvocab;
    cfg.out_route_cache         = &cache;
    cfg.out_route_valid_seq     = valid_seq.data();
    cfg.out_route_seeds         = &seeds;

    auto run_derive = [&](const Request& req, const StepEntry& se,
                          const std::vector<int32_t>& positions,
                          std::vector<int32_t>* out) {
        StepPlan plan;
        plan.e.push_back(se);
        plan.e[0].req = &req;
        plan.n_tok = (int64_t) positions.size();
        int32_t cu[2] = { 0, (int32_t) positions.size() };
        DeriveInput di{};
        di.plan = &plan;
        di.cu_seqlens = cu;
        di.positions = positions.data();
        di.n_tok = plan.n_tok;
        di.n_seq = 1;
        di.cast_cfg = &cfg;
        events.clear();
        di.cast_route_events = &events;
        out->assign(positions.size(), 0);
        int64_t n_out = 0;
        CHECK_OK(derive_row(d_idx)->fn(di, out->data(), (int64_t) out->size(), &n_out));
    };

    const uint64_t user_de_hash = 0xDE1234567890ABCDull;
    const int32_t card = 2;

    /* Turn 1: user(DE), single-turn (ctx=0x0), thinking ON (prompt ends with <think>=50). */
    Request r1{};
    r1.id = 101;
    r1.use_cast = true;
    r1.cast_turn_ctx = 0x0;
    r1.cast_last_user_hash = user_de_hash;
    r1.cast_last_role_is_user = true;
    r1.sp.reasoning.open = 50; r1.sp.reasoning.close = 51; r1.sp.reasoning.starts_open = true;
    r1.prompt = { 1, 2, 3, 50 };
    StepEntry e1{};
    e1.seq = 101; e1.card = card; e1.is_prefill = true; e1.ctx_len = 0; e1.n_tokens = 4;
    std::vector<int32_t> m1;
    run_derive(r1, e1, { 0, 1, 2, 3 }, &m1);
    CHECK_EQ(m1[0], 0);
    CHECK_EQ(m1[3] & 0xF, 1);        /* ROUTE_PREFILL_LAST */
    CHECK((m1[3] & 0x40) != 0);      /* fact_bit */
    CHECK((m1[3] & 0x80) != 0);      /* route_also_out (Turn 1 ends on user!) */
    CHECK_EQ((m1[3] >> 16) & 0xF, 0);/* ctx=0x0 */
    CHECK(seeds.empty());
    CHECK_EQ(events.size(), 1u);
    CHECK(events[0].cache_output_route);
    CHECK_EQ(events[0].last_user_hash, user_de_hash);

    /* Engine finishes Turn 1 readback and caches OUTPUT_ROUTE = 1 (prose_de) under user_de_hash. */
    cache.put(user_de_hash, 1);

    /* Turn 6 WARM: user(DE) -> ... -> tool(EN pytest FAILED), ctx=0x7, prefix-cached past user turn! */
    Request r6{};
    r6.id = 106;
    r6.use_cast = true;
    r6.cast_turn_ctx = 0x7;
    r6.cast_last_user_hash = user_de_hash;
    r6.cast_last_user_end_tok = 2;
    r6.sp.reasoning.open = 50; r6.sp.reasoning.close = 51; r6.sp.reasoning.starts_open = true;
    r6.prompt = { 1, 2, 3, 4, 5, 6, 7, 50 };
    StepEntry e6{};
    e6.seq = 106; e6.card = card; e6.is_prefill = true; e6.ctx_len = 4; e6.n_tokens = 4;
    std::vector<int32_t> m6;
    run_derive(r6, e6, { 4, 5, 6, 7 }, &m6);
    CHECK_EQ(seeds.size(), 1u);
    CHECK_EQ(seeds[0].card, card);
    CHECK_EQ(seeds[0].out_route, 1); /* Persisted prose_de! */
    CHECK_EQ(m6[3] & 0xF, 1);
    CHECK((m6[3] & 0x40) != 0);      /* fact_bit */
    CHECK((m6[3] & 0x80) == 0);      /* KEEP_OUTPUT_ROUTE — do NOT clobber prose_de! */
    CHECK_EQ((m6[3] >> 16) & 0xF, 7);/* ctx=0x7 */

    /* Turn 6 COLD (cache empty, full prefill from pos 0): emits phase=7 at pos 2, bit7=0 at pos 7! */
    cache.clear();
    valid_seq.fill(0);
    e6.seq = 107; e6.ctx_len = 0; e6.n_tokens = 8;
    run_derive(r6, e6, { 0, 1, 2, 3, 4, 5, 6, 7 }, &m6);
    CHECK(seeds.empty());
    CHECK_EQ(m6[2] & 0xF, 7);        /* ROUTE_OUTPUT_ONLY at last_user_end_tok! */
    CHECK((m6[2] & 0x40) != 0);
    CHECK_EQ(m6[7] & 0xF, 1);
    CHECK((m6[7] & 0x80) == 0);      /* KEEP_OUTPUT_ROUTE */
    CHECK_EQ(events.size(), 1u);
    CHECK(events[0].cache_output_route);

    /* Turn 6 STALE-SLOT PROTECTION: cold miss where last_user_end_tok was skipped (ctx_len=4) ->
     * MUST set bit 7 = 1 so stale sr_out[card] from an old request can NEVER leak! */
    cache.clear();
    valid_seq.fill(0);
    e6.seq = 108; e6.ctx_len = 4; e6.n_tokens = 4;
    run_derive(r6, e6, { 4, 5, 6, 7 }, &m6);
    CHECK_EQ(m6[3] & 0xF, 1);
    CHECK((m6[3] & 0x80) != 0);      /* Safe fallback overwrites sr_out[card]! */

    /* Guard 2 (code fence) & Soft-Shield MUST still suppress OUTPUT to 0% in factorized mode! */
    r6.output = { 30, 51, 30 }; /* closed </think>, now in OUTPUT prose -> phase 4 active */
    StepEntry ed{};
    ed.seq = 108; ed.card = card; ed.is_prefill = false; ed.n_tokens = 1;
    std::vector<int32_t> md;
    run_derive(r6, ed, { (int32_t)(r6.prompt.size() + r6.output.size() - 1) }, &md);
    CHECK_EQ(md[0] & 0xF, 4);
    CHECK((md[0] & 0x40) != 0);
    /* Enter code fence (`\n``` `) -> Guard 2 suspends OUTPUT to exact 0! */
    r6.output = { 30, 51, 10, 20, 30 };
    run_derive(r6, ed, { (int32_t)(r6.prompt.size() + r6.output.size() - 1) }, &md);
    CHECK_EQ(md[0], 0);
    /* Outside fence, L26 Soft-Shield factor=1.0 -> suppresses OUTPUT to exact 0! */
    r6.output = { 30, 51, 30 };
    std::array<float, kCastMaxSeqSlots> ss_fac{};
    std::array<uint64_t, kCastMaxSeqSlots> ss_seq{};
    ss_fac[card] = 1.0f;
    ss_seq[card] = 108;
    cfg.softshield_by_card  = ss_fac.data();
    cfg.softshield_card_seq = ss_seq.data();
    run_derive(r6, ed, { (int32_t)(r6.prompt.size() + r6.output.size() - 1) }, &md);
    CHECK_EQ(md[0], 0);
    cfg.softshield_by_card = nullptr;
    cfg.softshield_card_seq = nullptr;

    /* B. Kernel-level factorized routing + steering across BOTH libref and libavx (hc=1 and hc=4)! */
    auto run_kernel_e2e = [&](const RadKernelInfo* kr, const RadKernelInfo* ka) {
        if (!kr || !ka) return;
        for (const int64_t hc : { (int64_t) 1, (int64_t) 4 }) {
            const int64_t n = 8, hn = hc * n, R = 3, E = 3;
            /* Layout for tiny factorized seq buffer: [sr(8) | sr_out(8) | fmeta(16)] = 32 ints. */
            const int64_t S_total = 32;
            /* Routes:
             *   0: reason         rmap=[-1, 0, -1], axis 0 (THINK head)
             *   1: prose_de       rmap=[-1, -1, 1], axis 1 (OUTPUT head)
             *   2: error_recovery rmap=[ 2, 0, -1], axis 2 (THINK head, req=0x5) */
            std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R), 0.0f);
            rtbl[(size_t)(1 * n + 0)] = 1.0f;
            rtbl[(size_t)(2 * n + 1)] = 1.0f;
            rtbl[(size_t)(3 * n + 2)] = 1.0f;
            rtbl[(size_t)((1 + R) * n + R + 2)] = (float)(5u << 16); /* req = 0x5 */
            std::vector<int32_t> rmap = { -1, 0, -1,  -1, -1, 1,  2, 0, -1 };
            std::vector<float> dir((size_t)(E * hc * n), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                dir[(size_t)((0 * hc + s) * n + 5)] =  1.5f; /* exp 0: think_efficient (THINK_LATE) */
                dir[(size_t)((1 * hc + s) * n + 6)] =  2.5f; /* exp 1: prose_de (OUTPUT) */
                dir[(size_t)((2 * hc + s) * n + 7)] = -3.5f; /* exp 2: error_recovery (THINK_EARLY) */
            }
            std::vector<int32_t> sr((size_t) S_total, -1);
            int32_t* fmeta = sr.data() + (S_total - 16);
            fmeta[0] = kCastFactMetaMagic;
            fmeta[1] = (1 << 0) | (1 << 2); /* think_head_mask: {reason, error_recovery} */
            fmeta[2] = (1 << 0) | (1 << 1); /* output_head_mask: {reason, prose_de} */
            fmeta[3] = -1;                  /* inherit min_margin */
            fmeta[4] = 8;                   /* out_slots = 8 -> sr_out = sr + 8 */
            int32_t* sr_out = sr.data() + 8;

            /* 1) Turn 1: h aligns strongly with prose_de (10.0) AND moderately with reason (2.0).
             *    THINK head MUST pick 0 (reason), OUTPUT head MUST pick 1 (prose_de)! */
            std::vector<float> h1_v((size_t) hn, 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                h1_v[(size_t)(s * n + 0)] =  2.0f;
                h1_v[(size_t)(s * n + 1)] = 10.0f;
            }
            std::vector<int32_t> on1 = { (0x0 << 16) | (2 << 8) | 0x80 | 0x40 | 1 };
            const RadParam pr1[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S_total),
                RAD_F64("min_margin", 0.05), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
            };
            RadTensor tr1[4] = {
                mk_tensor(h1_v.data(), RAD_F32, 1, hn),
                mk_tensor(rtbl.data(), RAD_F32, (int64_t) rtbl.size()),
                mk_tensor(on1.data(), RAD_I32, 1),
                mk_tensor(sr.data(), RAD_I32, S_total),
            };
            RadArgs ar1{ tr1, 4, pr1, 8, nullptr, 0 };
            CHECK_OK(kr->launch(&ar1, nullptr));
            CHECK_EQ(sr[2], 0);     /* THINK_ROUTE = reason */
            CHECK_EQ(sr_out[2], 1); /* OUTPUT_ROUTE = prose_de */

            /* 2) Turn 6 COLD: 2 rows on slot 3:
             *    row 0 (phase 7, last_user_end_tok): DE user -> latches sr_out[3] = 1 (prose_de) ONLY!
             *    row 1 (phase 1, bit7=0, ctx=0x7, prompt_len-1): EN pytest -> latches sr[3] = 2 (error_recovery) ONLY! */
            std::vector<float> h6_v((size_t)(2 * hn), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                h6_v[(size_t)((0 * hc + s) * n + 1)] = 10.0f; /* DE user */
                h6_v[(size_t)((1 * hc + s) * n + 2)] = 10.0f; /* EN pytest error */
            }
            std::vector<int32_t> on6 = {
                (0x7 << 16) | (3 << 8) | 0x40 | 7, /* ROUTE_OUTPUT_ONLY */
                (0x7 << 16) | (3 << 8) | 0x40 | 1, /* ROUTE_PREFILL_LAST, KEEP_OUTPUT_ROUTE */
            };
            const RadParam pr2[] = {
                RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S_total),
                RAD_F64("min_margin", 0.05), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
            };
            RadTensor tr2[4] = {
                mk_tensor(h6_v.data(), RAD_F32, 2, hn),
                mk_tensor(rtbl.data(), RAD_F32, (int64_t) rtbl.size()),
                mk_tensor(on6.data(), RAD_I32, 2),
                mk_tensor(sr.data(), RAD_I32, S_total),
            };
            RadArgs ar2{ tr2, 4, pr2, 8, nullptr, 0 };
            CHECK_OK(kr->launch(&ar2, nullptr));
            CHECK_EQ(sr[3], 2);     /* THINK_ROUTE = error_recovery */
            CHECK_EQ(sr_out[3], 1); /* OUTPUT_ROUTE = prose_de */

            /* 3) hc_cast_add across 4 rows on slot 3:
             *    row 0: phase 7 (ROUTE_OUTPUT_ONLY) -> MUST remain 0.0 (never steer prompt token!)
             *    row 1: phase 2 (THINK_EARLY)       -> MUST add exp 2 (-3.5 at ch 7) from sr[3]=2!
             *    row 2: phase 3 (THINK_LATE)        -> MUST add exp 0 (+1.5 at ch 5) from sr[3]=2!
             *    row 3: phase 4 (OUTPUT)            -> MUST add exp 1 (+2.5 at ch 6) from sr_out[3]=1! */
            std::vector<float> hd((size_t)(4 * hn), 0.0f);
            std::vector<int32_t> ond = {
                (3 << 8) | 0x40 | 7,
                (3 << 8) | 0x40 | 2,
                (3 << 8) | 0x40 | 3,
                (3 << 8) | 0x40 | 4,
            };
            const RadParam pa[] = {
                RAD_INT("M", 4), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S_total), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor ta[5] = {
                mk_tensor(hd.data(), RAD_F32, 4, hn),
                mk_tensor(dir.data(), RAD_F32, E * hc * n),
                mk_tensor(rmap.data(), RAD_I32, R * 3),
                mk_tensor(sr.data(), RAD_I32, S_total),
                mk_tensor(ond.data(), RAD_I32, 4),
            };
            RadArgs aa{ ta, 5, pa, 8, nullptr, 0 };
            CHECK_OK(ka->launch(&aa, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                for (int64_t j = 0; j < n; ++j)
                    CHECK_EQ(hd[(size_t)((0 * hc + s) * n + j)], 0.0f);
                CHECK_NEAR(hd[(size_t)((1 * hc + s) * n + 7)], -3.5f, 1e-6);
                CHECK_EQ(  hd[(size_t)((1 * hc + s) * n + 6)],  0.0f);
                CHECK_NEAR(hd[(size_t)((2 * hc + s) * n + 5)],  1.5f, 1e-6);
                CHECK_EQ(  hd[(size_t)((2 * hc + s) * n + 6)],  0.0f);
                CHECK_NEAR(hd[(size_t)((3 * hc + s) * n + 6)],  2.5f, 1e-6);
                CHECK_EQ(  hd[(size_t)((3 * hc + s) * n + 7)],  0.0f);
            }

            /* 4) Disjoint abstain: THINK_ROUTE == -1 while OUTPUT_ROUTE == 1 (prose_de) ->
             *    THINK untouched, OUTPUT still steered cleanly by prose_de! */
            sr[4] = -1;
            sr_out[4] = 1;
            std::vector<float> hdis((size_t)(2 * hn), 0.0f);
            std::vector<int32_t> ondis = { (4 << 8) | 0x40 | 2, (4 << 8) | 0x40 | 4 };
            const RadParam pad[] = {
                RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S_total), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor tad[5] = {
                mk_tensor(hdis.data(), RAD_F32, 2, hn),
                mk_tensor(dir.data(), RAD_F32, E * hc * n),
                mk_tensor(rmap.data(), RAD_I32, R * 3),
                mk_tensor(sr.data(), RAD_I32, S_total),
                mk_tensor(ondis.data(), RAD_I32, 2),
            };
            RadArgs aad{ tad, 5, pad, 8, nullptr, 0 };
            CHECK_OK(ka->launch(&aad, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                for (int64_t j = 0; j < n; ++j)
                    CHECK_EQ(hdis[(size_t)((0 * hc + s) * n + j)], 0.0f);
                CHECK_NEAR(hdis[(size_t)((1 * hc + s) * n + 6)], 2.5f, 1e-6);
            }
        }
    };
    run_kernel_e2e(kr_ref, ka_ref);
    run_kernel_e2e(kr_avx, ka_avx);
}

/* ------------------------------------------------------------------ 5. Turn-Adaptive force_close & LRU Cache */

TEST(turn_adaptive_force_close_budgets_and_lru) {
    CastThinkExitConfig base{};
    base.enabled                  = true;
    base.think_open_token         = 50;
    base.think_close_token        = 51;
    base.min_think_tokens         = 512;
    base.pid_gate_index           = -1;
    base.max_think_tokens         = 2048;
    base.diag_max_think_tokens    = 3584;
    base.routine_max_think_tokens = 1536;
    base.ramp_tokens              = 256;
    base.bias_start               = 2.0f;
    base.bias_max                 = 15.0f;
    base.sanitize();
    CHECK(base.has_turn_adaptive());

    const char* b_def = nullptr;
    const char* b_rt  = nullptr;
    const char* b_dg  = nullptr;
    const CastThinkExitConfig c_def = base.resolved_for_turn_ctx(0x0, &b_def);
    const CastThinkExitConfig c_rt  = base.resolved_for_turn_ctx(0x3, &b_rt);
    const CastThinkExitConfig c_dg  = base.resolved_for_turn_ctx(0x7, &b_dg);
    CHECK(std::string(b_def) == "default");
    CHECK(std::string(b_rt)  == "routine");
    CHECK(std::string(b_dg)  == "diag");
    CHECK_EQ(c_def.max_think_tokens, 2048);
    CHECK_EQ(c_rt.max_think_tokens,  1536);
    CHECK_EQ(c_dg.max_think_tokens,  3584);

    float p = 0.0f;
    /* At t_think = 1792 (1536 + 256): routine reaches full force, default & diag stay 0! */
    CHECK(cast_think_exit_boost(c_rt,  true, 1792, 0.0f, 1.0f, 1792, 8192, &p) > 0.0f);
    CHECK_NEAR(p, 1.0f, 1e-6);
    CHECK_EQ(cast_think_exit_boost(c_def, true, 1792, 0.0f, 1.0f, 1792, 8192, &p), 0.0f);
    CHECK_EQ(cast_think_exit_boost(c_dg,  true, 1792, 0.0f, 1.0f, 1792, 8192, &p), 0.0f);

    /* At t_think = 2304 (2048 + 256): default reaches full force, diag STILL 0! */
    CHECK(cast_think_exit_boost(c_def, true, 2304, 0.0f, 1.0f, 2304, 8192, &p) > 0.0f);
    CHECK_NEAR(p, 1.0f, 1e-6);
    CHECK_EQ(cast_think_exit_boost(c_dg,  true, 2304, 0.0f, 1.0f, 2304, 8192, &p), 0.0f);

    /* At t_think = 3840 (3584 + 256): diag reaches full force! */
    CHECK(cast_think_exit_boost(c_dg,  true, 3840, 0.0f, 1.0f, 3840, 8192, &p) > 0.0f);
    CHECK_NEAR(p, 1.0f, 1e-6);

    /* Unset (-1) overrides preserve 100% bit-exact legacy flat budget across all turn contexts. */
    CastThinkExitConfig flat{};
    flat.enabled = true;
    flat.min_think_tokens = 1024;
    flat.pid_gate_index = -1;
    flat.reserve_output_tokens = 2048;
    flat.sanitize();
    CHECK(!flat.has_turn_adaptive());
    for (uint8_t ctx : { (uint8_t) 0x0, (uint8_t) 0x1, (uint8_t) 0x3, (uint8_t) 0x7, (uint8_t) 0xF }) {
        const CastThinkExitConfig eff = flat.resolved_for_turn_ctx(ctx);
        CHECK_EQ(eff.max_think_tokens,      flat.max_think_tokens);
        CHECK_EQ(eff.reserve_output_tokens, flat.reserve_output_tokens);
        CHECK_EQ(eff.min_think_tokens,      flat.min_think_tokens);
    }

    /* CastOutRouteCache bounded LRU eviction check. */
    CastOutRouteCache lru(2);
    lru.put(10, 1);
    lru.put(20, 2);
    int32_t v = -1;
    CHECK(lru.get(10, &v) && v == 1); /* touches 10 -> 20 is now LRU */
    lru.put(30, 3);                   /* evicts 20 */
    CHECK(!lru.get(20, &v));
    CHECK(lru.get(10, &v) && v == 1);
    CHECK(lru.get(30, &v) && v == 3);
    CHECK(!lru.get(0, &v));           /* key 0 always ignored */
}

TEST(hats_phase2_audit_r1_regressions) {
    /* 1. Drafter passes (draft_pass != 0) must NEVER emit CastRouteEvents, clear seeds, or mutate
     *    out_route_valid_seq (prevents phantom event leak & cross-request CastOutRouteCache corruption). */
    const int d_idx = derive_index("cast_on_rows");
    CHECK(d_idx >= 0);
    const DeriveRow* drow = derive_row(d_idx);
    CHECK(drow && drow->fn);

    Request req{};
    req.id = 42;
    req.use_cast = true;
    req.prompt = { 10, 20, 30, 40 };
    req.cast_last_user_hash = 0xCAFEBABE12345678ull;
    req.cast_last_role_is_user = true;

    StepPlan plan{};
    StepEntry se{};
    se.req = &req;
    se.seq = 42;
    se.card = 3;
    se.is_prefill = true;
    se.ctx_len = 0;
    plan.e.push_back(se);

    CastOutRouteCache cache(16);
    std::array<uint64_t, kCastMaxSeqSlots> valid_seq{};
    valid_seq[3] = 999;
    std::vector<CastOutRouteSeed> seeds = { CastOutRouteSeed{ 3, 999, 1 } };
    std::vector<CastRouteEvent> events;

    CastRuntimeConfig rcfg{};
    rcfg.factorized_output_route = true;
    rcfg.out_route_cache = &cache;
    rcfg.out_route_valid_seq = valid_seq.data();
    rcfg.out_route_seeds = &seeds;

    const int32_t cu[2] = { 0, 4 };
    const int32_t pos[4] = { 0, 1, 2, 3 };
    int32_t out_flags[4] = { -1, -1, -1, -1 };
    int64_t n_out = 0;

    DeriveInput din{};
    din.plan = &plan;
    din.cu_seqlens = cu;
    din.positions = pos;
    din.n_tok = 4;
    din.n_seq = 1;
    din.cast_cfg = &rcfg;
    din.cast_route_events = &events;

    for (int dp : { -1, 1 }) {
        plan.draft_pass = dp;
        CHECK_EQ(drow->fn(din, out_flags, 4, &n_out), RAD_OK);
        CHECK_EQ(n_out, 4);
        for (int k = 0; k < 4; ++k) CHECK_EQ(out_flags[k], 0);
        CHECK(events.empty());
        CHECK_EQ(valid_seq[3], 999ull);
        CHECK_EQ((int) seeds.size(), 1);
    }

    /* Trunk pass (draft_pass == 0) on assistant-continued prefill (!cast_last_role_is_user) with
     * warm cache must seed persisted OUTPUT_ROUTE and must NOT overwrite cache (cache_output_route=false). */
    plan.draft_pass = 0;
    cache.put(req.cast_last_user_hash, 2);
    req.cast_last_role_is_user = false;
    req.cast_turn_ctx = kCastTurnCtxMultiTurn; /* e.g. [user, assistant("```json\n")] */
    seeds.clear();
    events.clear();
    CHECK_EQ(drow->fn(din, out_flags, 4, &n_out), RAD_OK);
    CHECK_EQ((int) seeds.size(), 1);
    CHECK_EQ(seeds[0].card, 3);
    CHECK_EQ(seeds[0].out_route, 2);
    CHECK_EQ(out_flags[3] & 0x80, 0); /* preserved persisted OUTPUT_ROUTE, not overwritten */
    CHECK(events.empty() || !events.back().cache_output_route);

    /* Cold assistant-continued prefill (cache miss) falls back safely without poisoning cache. */
    cache.clear();
    valid_seq.fill(0);
    seeds.clear();
    events.clear();
    CHECK_EQ(drow->fn(din, out_flags, 4, &n_out), RAD_OK);
    CHECK(seeds.empty());
    CHECK_EQ(out_flags[3] & 0x80, 0x80); /* safe card-reuse fallback */
    CHECK(events.empty() || !events.back().cache_output_route);

    /* 2. continue_final_message on trailing tool-error turn preserves tool context & last_role_is_user=false. */
    {
        json msgs = json::array({
            json{ { "role", "user" }, { "content", "Antworte auf Deutsch." } },
            json{ { "role", "assistant" }, { "content", "" },
                  { "tool_calls", json::array({ json{ { "id", "c1" } } }) } },
            json{ { "role", "tool" }, { "content", "Exit code: 1\nAssertionError: boom" } },
            json{ { "role", "assistant" }, { "content", "<think>\n" } }
        });
        uint64_t h = 0;
        int lu = -1;
        bool last_u = true;
        const uint8_t c = cast_compute_turn_context(msgs, /*continue_final=*/true, &h, &lu, &last_u);
        CHECK_EQ(c, (uint8_t)(kCastTurnCtxMultiTurn | kCastTurnCtxLastRoleTool | kCastTurnCtxToolHadError));
        CHECK(!last_u);
        CHECK_EQ(lu, 0);
        CHECK(h != 0);

        /* Clean user turn sets last_role_is_user=true; assistant-continued single turn sets false. */
        json u_only = json::array({
            json{ { "role", "system" }, { "content", "sys" } },
            json{ { "role", "user" }, { "content", "Antworte auf Deutsch." } }
        });
        CHECK_EQ(cast_compute_turn_context(u_only, false, &h, &lu, &last_u), 0u);
        CHECK(last_u);

        json u_prefill = json::array({
            json{ { "role", "user" }, { "content", "Antworte auf Deutsch." } },
            json{ { "role", "assistant" }, { "content", "```json\n" } }
        });
        CHECK_EQ(cast_compute_turn_context(u_prefill, true, &h, &lu, &last_u), 0u);
        CHECK(!last_u);

        /* Split assistant messages between two consecutive failing tool turns still set bit 3. */
        json split_asst = json::array({
            json{ { "role", "user" }, { "content", "Fix tests" } },
            json{ { "role", "assistant" }, { "content", "Trying step 1" } },
            json{ { "role", "tool" }, { "content", "exit code 1" } },
            json{ { "role", "assistant" }, { "content", "Let me inspect" } },
            json{ { "role", "assistant" }, { "content", "Calling tool 2" } },
            json{ { "role", "tool" }, { "content", "FAILED test_a.py::test_x" } }
        });
        const uint8_t cs = cast_compute_turn_context(split_asst, false, &h, &lu, &last_u);
        CHECK_EQ(cs, (uint8_t)(kCastTurnCtxMultiTurn | kCastTurnCtxLastRoleTool |
                               kCastTurnCtxToolHadError | kCastTurnCtxConsecToolErrsGe2));
        CHECK(!last_u);
    }

    /* 3. Anthropic /v1/messages lowering preserves tool_result.is_error: true on opaque text. */
    {
        const std::string abody = R"({
            "model": "qwen",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "Run the check"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "run", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "is_error": true,
                     "content": "opaque custom sentinel xyz"}
                ]}
            ]
        })";
        rad::server::OaiLimits lim{};
        std::string chat_body, label;
        rad::server::ApiError aerr{};
        CHECK_EQ(rad::server::anthropic_to_chat(abody, lim, &chat_body, &label, &aerr), RAD_OK);
        const json cj = json::parse(chat_body);
        bool last_u = true;
        const uint8_t ac = cast_compute_turn_context(cj.at("messages"), false, nullptr, nullptr, &last_u);
        CHECK_EQ(ac, (uint8_t)(kCastTurnCtxMultiTurn | kCastTurnCtxLastRoleTool | kCastTurnCtxToolHadError));
        CHECK(!last_u);
    }

    /* 4. cast_tool_output_has_error precision: multi-occurrence JSON, word boundary, docstring FP, new signatures. */
    CHECK(cast_tool_output_has_error("{\"exit_code\": 0, \"sub\": {\"exit_code\": 1}}"));
    CHECK(!cast_tool_output_has_error("{\"is_error\": true_flag, \"exit_code\": 0}"));
    CHECK(!cast_tool_output_has_error("    ValueError: If x is negative, raises."));
    CHECK(cast_tool_output_has_error("ValueError: invalid literal for int()"));
    CHECK(cast_tool_output_has_error("npm ERR! code ELIFECYCLE"));
    CHECK(cast_tool_output_has_error("Exception in thread \"main\" java.lang.NullPointerException"));
    CHECK(cast_tool_output_has_error("make: *** [Makefile:12: all] Error 2"));
    CHECK(cast_tool_output_has_error("terminate called after throwing an instance of 'std::runtime_error'"));

    /* 5. Hostile manifest validation: per_token+factorized, 64-bit wrap, negative/empty route,
     *    ctx-gated output_routes, -0.0 output_min_margin normalization, null factorized_output_route. */
    {
        const std::string dir = radtest::tmpdir() + "/hats_p2_r1_reg";
        std::filesystem::create_directories(dir);
        std::string err;
        auto load_case = [&](const char* name, const Json& ex, ControlVector* cv_out) -> int {
            const std::string p = dir + "/" + std::string(name) + ".hats";
            CHECK_EQ(write_phase2_synth_hats(p, 16, 3, 3, ex, nullptr, &err), RAD_OK);
            return control_vector_load(p, "gemma4", 16, 8, cv_out, &err);
        };

        ControlVector cv{};
        {
            Json ex = Json::object();
            ex["per_token_route"] = true;
            ex["factorized_output_route"] = true;
            CHECK_EQ(load_case("bad_pt_fact", ex, &cv), RAD_E_INVAL);
        }
        {
            Json ex = Json::object();
            ex["factorized_output_route"] = true;
            ex["think_routes"] = Json::array({ int64_t{4294967296LL} });
            CHECK_EQ(load_case("bad_wrap", ex, &cv), RAD_E_INVAL);
        }
        {
            Json ex = Json::object();
            ex["factorized_output_route"] = true;
            ex["output_routes"] = Json::array({ -1 });
            CHECK_EQ(load_case("bad_neg", ex, &cv), RAD_E_INVAL);
        }
        {
            Json ex = Json::object();
            ex["factorized_output_route"] = true;
            ex["output_routes"] = Json::array({ "" });
            CHECK_EQ(load_case("bad_empty", ex, &cv), RAD_E_INVAL);
        }
        {
            Json ex = Json::object();
            ex["required_ctx_bits"] = Json::array({ 0, 0, 5 });
            ex["factorized_output_route"] = true;
            ex["output_routes"] = Json::array({ "error_recovery" });
            CHECK_EQ(load_case("bad_out_ctx", ex, &cv), RAD_E_INVAL);
        }
        {
            Json ex = Json::object();
            ex["factorized_output_route"] = true;
            ex["output_min_margin"] = -0.0;
            CHECK_EQ(load_case("neg_zero_mm", ex, &cv), RAD_OK);
            CHECK_EQ(cv.cast_output_min_margin, 0.0f);
            CHECK(!std::signbit(cv.cast_output_min_margin));
        }
        {
            Json ex = Json::object();
            ex["factorized_output_route"] = nullptr;
            CHECK_EQ(load_case("null_fact", ex, &cv), RAD_OK);
            CHECK(!cv.cast_factorized_output_route);
        }
    }

    /* 6. Turn-adaptive force_close clamps inherited min_think_tokens when routine_max < base.min. */
    {
        CastThinkExitConfig base{};
        base.enabled = true;
        base.min_think_tokens = 2048;
        base.pid_gate_index = -1;
        base.max_think_tokens = 2048;
        base.routine_max_think_tokens = 1536;
        base.ramp_tokens = 256;
        base.sanitize();
        const CastThinkExitConfig c_rt = base.resolved_for_turn_ctx(0x3);
        CHECK_EQ(c_rt.max_think_tokens, 1536);
        CHECK_EQ(c_rt.min_think_tokens, 1536);
        float prog = 0.0f;
        CHECK(cast_think_exit_boost(c_rt, true, 1664, 0.0f, 1.0f, 1664, 8192, &prog) > 0.0f);
        CHECK(prog > 0.4f && prog < 0.6f);
    }

    /* 7. libref + libavx reject short seq buffers (numel(seq) < max_slots) cleanly without OOB. */
    for (const char* lib : { "libref.so", "libavx.so" }) {
        const RadKernelInfo* k_route = host_kernel(lib, "hc_cast_route");
        const RadKernelInfo* k_add   = host_kernel(lib, "hc_cast_add");
        CHECK(k_route && k_add);

        std::vector<float> h(8, 0.0f);
        std::vector<float> rtbl((1 + 2) * 8 + 2 * 2, 0.0f);
        std::vector<int32_t> on(1, 0);
        std::vector<int32_t> short_seq(8, -1); /* smaller than max_slots=256 */
        RadTensor rt[4] = {
            mk_tensor(h.data(), RAD_F32, 1, 8),
            mk_tensor(rtbl.data(), RAD_F32, (int64_t) rtbl.size()),
            mk_tensor(on.data(), RAD_I32, 1),
            mk_tensor(short_seq.data(), RAD_I32, (int64_t) short_seq.size()),
        };
        const RadParam rp[] = {
            RAD_INT("M", 1), RAD_INT("n", 8), RAD_INT("hc", 1),
            RAD_INT("n_routes", 2), RAD_INT("max_slots", 256), RAD_STR("dtype", "f32"),
        };
        RadArgs ra{ rt, 4, rp, 6, nullptr, 0 };
        CHECK_EQ(k_route->launch(&ra, nullptr), RAD_E_SHAPE);

        std::vector<float> dir(2 * 8, 0.0f);
        std::vector<int32_t> rmap(2 * 3, 0);
        RadTensor at[5] = {
            mk_tensor(h.data(), RAD_F32, 1, 8),
            mk_tensor(dir.data(), RAD_F32, 2, 8),
            mk_tensor(rmap.data(), RAD_I32, 6),
            mk_tensor(short_seq.data(), RAD_I32, (int64_t) short_seq.size()),
            mk_tensor(on.data(), RAD_I32, 1),
        };
        const RadParam ap[] = {
            RAD_INT("M", 1), RAD_INT("n", 8), RAD_INT("hc", 1),
            RAD_INT("n_routes", 2), RAD_INT("n_experts", 2),
            RAD_INT("max_slots", 256), RAD_STR("dtype", "f32"),
        };
        RadArgs aa{ at, 5, ap, 7, nullptr, 0 };
        CHECK_EQ(k_add->launch(&aa, nullptr), RAD_E_SHAPE);
    }
}

RAD_TEST_MAIN()
