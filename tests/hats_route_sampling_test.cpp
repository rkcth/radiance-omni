/* hats_route_sampling_test.cpp -- Unit tests for OMNI-ONLY:
 *   1. HATS Per-Route Sampling (--hats-route-sampling auto|on|off) with strict 5-tier precedence
 *      (API override > Server CLI/--generation-config > HATS route > Omni model profile > Base),
 *   2. .hats manifest routes[i].sampling parsing, hostile input rejection, and v1 backward compat,
 *   3. Built-in Qwen route-category fallback vs. non-Qwen maker-default preservation,
 *   4. Client-Tools Neutral Pass-Through (--hats-tools-neutral) forcing task-steering experts
 *      neutral while strictly preserving auto_refusal safety gating and coding default sampling,
 *   5. Mixed-batch isolation (d_cast_on_rows + d_projection_on_rows_cond + KV salt isolation),
 *   6. Chunked prefill, prefix-cache hit, idempotent re-route, and fail-safe admit_fn.
 */
#include "rad_test.h"

#include "config/omni_auto_defaults.h"
#include "config/omni_model_profiles.h"
#include "cvec.h"
#include "engine_priv.h"
#include "format/hats.h"
#include "rad_core.h"
#include "sched/batch.h"
#include "sched/derive.h"
#include "sched/mem_iface.h"
#include "sched/scheduler.h"
#include "server/oai.h"
#include "server/server.h"
#define SCHED_FAKES_KV_ONLY
#include "sched_fakes.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace rad;
using rad::server::json;

namespace {

int write_synth_hats(const std::string& path,
                     const std::string& model_hint,
                     const std::vector<std::string>& route_names,
                     const Json* routes_top,
                     const Json* routes_in_cast,
                     bool with_auto_refusal,
                     std::string* err) {
    const int64_t D = 8;
    const int64_t R = (int64_t)route_names.size();
    const int64_t E = 2;

    Json man = Json::object();
    man["mode"]        = "cast";
    man["scale"]       = 1.0;
    man["model_hint"]  = model_hint;
    man["hc_streams"]  = 1;
    man["per_stream"]  = false;
    man["layer_range"] = Json::array({ 2, 4 });

    Json cj = Json::object();
    cj["router_layer"] = 1;
    cj["n_routes"]     = R;
    cj["n_experts"]    = E;
    Json rnames = Json::array(), rbias = Json::array(), rmap = Json::array();
    for (int64_t r = 0; r < R; ++r) {
        rnames.push_back(route_names[(size_t)r]);
        rbias.push_back(0.0);
        rmap.push_back(Json::array({ 0, 0, (int)(r % E) }));
    }
    cj["route_names"]  = rnames;
    cj["expert_names"] = Json::array({ "exp_0", "exp_1" });
    cj["router_bias"]  = rbias;
    cj["route_map"]    = rmap;
    cj["think_after"]  = 8;
    if (routes_in_cast) cj["routes"] = *routes_in_cast;
    man["cast"] = cj;
    if (routes_top) man["routes"] = *routes_top;

    if (with_auto_refusal) {
        Json ar = Json::object();
        ar["enabled"]         = true;
        ar["first_layer"]     = 2;
        ar["last_layer"]      = 4;
        ar["scale"]           = 1.0;
        ar["condition_layer"] = 1;
        ar["threshold"]       = 0.25;
        ar["invert"]          = false;
        man["auto_refusal"]   = ar;
    }

    std::vector<float> r_mu((size_t)D, 0.0f);
    std::vector<float> r_w((size_t)(R * D), 0.0f);
    for (int64_t r = 0; r < R; ++r) r_w[(size_t)(r * D + (r % D))] = 1.0f;

    std::vector<std::vector<float>> dir_bufs;
    std::vector<HatsTensorWrite> tensors;
    tensors.push_back({ "router.mu", HATS_DTYPE_F32, { (uint64_t)D },
                        r_mu.data(), r_mu.size() * sizeof(float) });
    tensors.push_back({ "router.w", HATS_DTYPE_F32, { (uint64_t)R, (uint64_t)D },
                        r_w.data(), r_w.size() * sizeof(float) });
    for (int l = 2; l <= 4; ++l) {
        std::vector<float> d((size_t)(E * D), 0.0f);
        for (int64_t e = 0; e < E; ++e) d[(size_t)(e * D + ((l + e) % D))] = 1.0f;
        dir_bufs.push_back(std::move(d));
        tensors.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                            { (uint64_t)E, (uint64_t)D },
                            dir_bufs.back().data(), dir_bufs.back().size() * sizeof(float) });
    }
    std::vector<float> ar_cw;
    if (with_auto_refusal) {
        ar_cw.assign((size_t)D, 0.0f);
        ar_cw[0] = 1.0f;
        tensors.push_back({ "refusal.condition.w", HATS_DTYPE_F32, { (uint64_t)D },
                            ar_cw.data(), ar_cw.size() * sizeof(float) });
        for (int l = 2; l <= 4; ++l) {
            std::vector<float> d((size_t)D, 0.0f);
            d[(size_t)(l % D)] = 1.0f;
            dir_bufs.push_back(std::move(d));
            tensors.push_back({ "refusal.dir." + std::to_string(l), HATS_DTYPE_F32,
                                { (uint64_t)D }, dir_bufs.back().data(),
                                dir_bufs.back().size() * sizeof(float) });
        }
    }
    return hats_write_file(path, man, tensors, 1u, "1.0.0", err);
}

std::string temp_file_path(const std::string& name) {
    const char* td = std::getenv("RAD_TEST_TMPDIR");
    std::filesystem::path dir = (td && *td) ? std::filesystem::path(td)
                                            : std::filesystem::temp_directory_path();
    std::filesystem::create_directories(dir);
    return (dir / name).string();
}

int parse_cli_vec(const std::vector<std::string>& args, Config* cfg) {
    std::vector<std::string> full;
    full.push_back("radiance");
    full.push_back("--model");
    full.push_back("/models/test.omni");
    for (const auto& a : args) full.push_back(a);
    std::vector<char*> argv;
    argv.reserve(full.size());
    for (auto& s : full) argv.push_back(s.data());
    return config_parse((int)argv.size(), argv.data(), cfg);
}

struct ToolsCapChat final : server::IChatTemplate {
    bool supports_tools() const override { return true; }
    bool supports_reasoning() const override { return false; }
    int apply(const json& messages, const json& tools,
              const server::ChatRenderOptions& opt,
              server::ChatRender* out, std::string* /*err*/) const override {
        (void)messages;
        (void)tools;
        out->prompt = "hello world";
        if (!opt.grammar.empty()) out->grammar = opt.grammar;
        else if (!opt.json_schema.empty()) out->grammar = "root ::= object";
        return RAD_OK;
    }
};

struct TinyGrammar final : server::IGrammarCompiler {
    int from_json_schema(const json&, std::string& out, std::string&) const override {
        out = "root ::= object";
        return RAD_OK;
    }
    int compile(const std::string&, std::shared_ptr<const GbnfProgram>*,
                std::string&) const override {
        return RAD_OK;
    }
};

struct RecordingSched final : server::IScheduler {
    std::vector<Request> submitted;
    uint64_t next_id = 1;

    int admit(const SamplingParams& sp, std::string* /*why*/) const override {
        if (sp.top_k < 0 || sp.temp < 0.0f || !(sp.top_p > 0.0f && sp.top_p <= 1.0f))
            return RAD_E_INVAL;
        return RAD_OK;
    }
    uint64_t submit(Request&& req) override {
        req.id = next_id++;
        if (req.sink) {
            auto* s = static_cast<server::Sink*>(req.sink);
            s->push(1);
            s->finish(server::Finish::Stop);
        }
        submitted.push_back(std::move(req));
        return submitted.back().id;
    }
    void cancel(uint64_t /*id*/) override {}
    server::SchedMetrics metrics() const override { return {}; }
};

struct TinyTok final : server::ITokenizer {
    struct Detok final : server::IDetokenizer {
        std::string push(int32_t) override { return "ok"; }
        std::string flush() override { return ""; }
    };
    VocabInfo vocab_info() const override {
        VocabInfo vi;
        vi.n_tokens = 100;
        vi.eos = 2;
        return vi;
    }
    std::vector<int32_t> encode(const std::string&, bool, bool) const override {
        return { 10, 11, 12, 13 };
    }
    std::string decode(const std::vector<int32_t>&) const override { return "ok"; }
    int32_t eos() const override { return 2; }
    int32_t bos() const override { return 1; }
    std::unique_ptr<server::IDetokenizer> detokenizer(
        const std::vector<std::string>&,
        const std::vector<std::string>&) const override {
        return std::make_unique<Detok>();
    }
};

}  /* namespace */

/* ------------------------------------------------------------------ 1. Built-in Qwen table & non-Qwen preservation */

TEST(builtin_route_table_qwen_vs_non_qwen) {
    const std::vector<std::string> code_routes = {
        "code_tech", "math_reason", "math_general", "code_review", "critical_review",
        "eval_verify", "struct_extract", "structured_extraction", "source_grounded",
        "coding", "math", "reason", "agentic", "neutral_strict", "Code-Tech"
    };
    const std::vector<std::string> prose_routes = {
        "prose_creative", "prose", "prose_de", "prose_en", "explain", "neutral",
        "creative", "general_chat", "chat", "writing", "professional_writing",
        "humanities", "Prose-Creative"
    };

    for (const char* prof : { "qwen4-35b-a3b", "qwen35", "qwen38", "qwen4exp" }) {
        for (const std::string& rn : code_routes) {
            HatsRouteSampling rs{};
            REQUIRE(hats_builtin_route_sampling(prof, rn, &rs));
            REQUIRE(rs.temperature.has_value());
            REQUIRE(rs.top_p.has_value());
            REQUIRE(rs.top_k.has_value());
            CHECK_NEAR(*rs.temperature, 0.6f, 1e-6f);
            CHECK_NEAR(*rs.top_p, 0.95f, 1e-6f);
            CHECK_EQ(*rs.top_k, 20);
        }
        for (const std::string& rn : prose_routes) {
            HatsRouteSampling rs{};
            REQUIRE(hats_builtin_route_sampling(prof, rn, &rs));
            REQUIRE(rs.temperature.has_value());
            REQUIRE(rs.top_p.has_value());
            REQUIRE(rs.top_k.has_value());
            CHECK_NEAR(*rs.temperature, 1.0f, 1e-6f);
            CHECK_NEAR(*rs.top_p, 0.95f, 1e-6f);
            CHECK_EQ(*rs.top_k, 20);
        }
        HatsRouteSampling unk{};
        CHECK(!hats_builtin_route_sampling(prof, "unlisted_custom_route", &unk));
    }

    /* Non-Qwen profiles MUST NOT use the built-in Qwen fallback table. */
    for (const char* prof : { "gemma4", "ripple", "inkling2", "generic", "unknown", "" }) {
        HatsRouteSampling rs{};
        CHECK(!hats_builtin_route_sampling(prof, "code_tech", &rs));
        CHECK(!hats_builtin_route_sampling(prof, "prose_creative", &rs));
    }
}

/* ------------------------------------------------------------------ 2. Manifest parsing, v1 compat & hostile inputs */

TEST(manifest_routes_sampling_v1_compat_and_hostile_validation) {
    /* A. Legacy v1 .hats omitting routes/sampling loads cleanly and leaves cast_route_sampling empty. */
    const std::string v1_path = temp_file_path("hrs_v1.hats");
    std::string err;
    REQUIRE_EQ(write_synth_hats(v1_path, "qwen4exp", { "code_tech", "prose_creative" },
                                nullptr, nullptr, true, &err), RAD_OK);
    ControlVector cv_v1;
    REQUIRE_EQ(control_vector_load(v1_path, "qwen4exp", 8, 6, &cv_v1, &err), RAD_OK);
    CHECK(cv_v1.has_cast());
    CHECK(cv_v1.has_auto_refusal());
    CHECK(!cv_v1.has_cast_route_sampling());
    CHECK(cv_v1.cast_route_sampling.empty());

    /* Fallback resolves built-in Qwen table for v1 .hats. */
    HatsRouteSampling rs0{}, rs1{};
    REQUIRE(hats_resolve_route_sampling(cv_v1, "qwen4-35b-a3b", 0, &rs0));
    CHECK_NEAR(*rs0.temperature, 0.6f, 1e-6f);
    REQUIRE(hats_resolve_route_sampling(cv_v1, "qwen4-35b-a3b", 1, &rs1));
    CHECK_NEAR(*rs1.temperature, 1.0f, 1e-6f);
    CHECK(!hats_resolve_route_sampling(cv_v1, "gemma4", 0, &rs0));

    /* B. Manifest routes[i].sampling overrides built-in table AND works on non-Qwen profiles. */
    const Json routes_valid = Json::array({
        Json{ { "name", "code_tech" },
              { "sampling", Json{ { "temperature", 0.35 }, { "top_p", 0.9 },
                                  { "top_k", 16 }, { "presence_penalty", 0.1 } } } },
        Json{ { "name", "prose_creative" },
              { "sampling", Json{ { "temperature", 1.15 }, { "top_p", 0.98 },
                                  { "top_k", 40 } } } }
    });
    const std::string v2_path = temp_file_path("hrs_v2_top.hats");
    REQUIRE_EQ(write_synth_hats(v2_path, "gemma4", { "code_tech", "prose_creative" },
                                &routes_valid, nullptr, false, &err), RAD_OK);
    ControlVector cv_v2;
    REQUIRE_EQ(control_vector_load(v2_path, "gemma4", 8, 6, &cv_v2, &err), RAD_OK);
    CHECK(cv_v2.has_cast_route_sampling());
    /* Salt unchanged compared to identical bundle without routes[].sampling (sampling does not touch KV). */
    const std::string v2_nosamp = temp_file_path("hrs_v2_nosamp.hats");
    REQUIRE_EQ(write_synth_hats(v2_nosamp, "gemma4", { "code_tech", "prose_creative" },
                                nullptr, nullptr, false, &err), RAD_OK);
    ControlVector cv_nosamp;
    REQUIRE_EQ(control_vector_load(v2_nosamp, "gemma4", 8, 6, &cv_nosamp, &err), RAD_OK);
    CHECK_EQ(cv_v2.cast_salt, cv_nosamp.cast_salt);

    REQUIRE(hats_resolve_route_sampling(cv_v2, "gemma4", 0, &rs0));
    CHECK_NEAR(*rs0.temperature, 0.35f, 1e-6f);
    CHECK_NEAR(*rs0.top_p, 0.9f, 1e-6f);
    CHECK_EQ(*rs0.top_k, 16);
    CHECK_NEAR(*rs0.presence_penalty, 0.1f, 1e-6f);
    REQUIRE(hats_resolve_route_sampling(cv_v2, "gemma4", 1, &rs1));
    CHECK_NEAR(*rs1.temperature, 1.15f, 1e-6f);
    CHECK_NEAR(*rs1.top_p, 0.98f, 1e-6f);
    CHECK_EQ(*rs1.top_k, 40);
    CHECK(!rs1.presence_penalty.has_value());

    /* Also accept cast.routes[i].sampling. */
    const std::string v2_cast_path = temp_file_path("hrs_v2_cast.hats");
    REQUIRE_EQ(write_synth_hats(v2_cast_path, "qwen4exp", { "code_tech", "prose_creative" },
                                nullptr, &routes_valid, false, &err), RAD_OK);
    ControlVector cv_v2c;
    REQUIRE_EQ(control_vector_load(v2_cast_path, "qwen4exp", 8, 6, &cv_v2c, &err), RAD_OK);
    REQUIRE(hats_resolve_route_sampling(cv_v2c, "qwen4-35b-a3b", 0, &rs0));
    CHECK_NEAR(*rs0.temperature, 0.35f, 1e-6f);

    /* C. Hostile sampling inputs MUST fail-closed with RAD_E_INVAL. */
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();
    const std::vector<std::pair<std::string, Json>> hostile_cases = {
        { "neg_temp",        Json::array({ Json{ { "sampling", Json{ { "temperature", -0.1 } } } } }) },
        { "nan_temp",        Json::array({ Json{ { "sampling", Json{ { "temperature", qnan } } } } }) },
        { "inf_temp",        Json::array({ Json{ { "sampling", Json{ { "temperature", pinf } } } } }) },
        { "ninf_temp",       Json::array({ Json{ { "sampling", Json{ { "temperature", ninf } } } } }) },
        { "tiny_pos_temp",   Json::array({ Json{ { "sampling", Json{ { "temperature", 1e-9 } } } } }) },
        { "huge_temp",       Json::array({ Json{ { "sampling", Json{ { "temperature", 2.5 } } } } }) },
        { "zero_top_p",      Json::array({ Json{ { "sampling", Json{ { "top_p", 0.0 } } } } }) },
        { "neg_top_p",       Json::array({ Json{ { "sampling", Json{ { "top_p", -0.2 } } } } }) },
        { "gt1_top_p",       Json::array({ Json{ { "sampling", Json{ { "top_p", 1.5 } } } } }) },
        { "nan_top_p",       Json::array({ Json{ { "sampling", Json{ { "top_p", qnan } } } } }) },
        { "neg_top_k",       Json::array({ Json{ { "sampling", Json{ { "top_k", -5 } } } } }) },
        { "float_top_k",     Json::array({ Json{ { "sampling", Json{ { "top_k", 20.5 } } } } }) },
        { "oob_pres_pen",    Json::array({ Json{ { "sampling", Json{ { "presence_penalty", 3.0 } } } } }) },
        { "str_temp",        Json::array({ Json{ { "sampling", Json{ { "temperature", "0.6" } } } } }) },
        { "bool_temp",       Json::array({ Json{ { "sampling", Json{ { "temperature", true } } } } }) },
        { "str_top_k",       Json::array({ Json{ { "sampling", Json{ { "top_k", "20" } } } } }) },
        { "bad_sampling_ty", Json::array({ Json{ { "sampling", Json::array({ 0.6 }) } } }) },
        { "bad_entry_ty",    Json::array({ 42 }) },
        { "bad_routes_ty",   Json{ { "code_tech", Json{ { "temperature", 0.6 } } } } },
        { "unknown_rname",   Json::array({ Json{ { "name", "no_such_route" },
                                                 { "sampling", Json{ { "temperature", 0.6 } } } } }) },
        { "dup_rname",       Json::array({ Json{ { "name", "code_tech" }, { "sampling", Json{ { "temperature", 0.6 } } } },
                                           Json{ { "name", "code_tech" }, { "sampling", Json{ { "temperature", 0.7 } } } } }) },
    };
    for (const auto& [tag, bad_routes] : hostile_cases) {
        const std::string hp = temp_file_path("hrs_hostile_" + tag + ".hats");
        /* hats_write_file serializes JSON via dump(); for NaN/Inf nlohmann::json::dump() writes null
         * unless we test via parse_package_json / raw manifest. Verify raw rejection cleanly! */
        std::string werr;
        const int wrc = write_synth_hats(hp, "qwen4exp", { "code_tech", "prose_creative" },
                                         &bad_routes, nullptr, false, &werr);
        if (tag == "nan_temp" || tag == "inf_temp" || tag == "ninf_temp" || tag == "nan_top_p") {
            /* RFC-8259 JSON forbids NaN/Inf literals, so write a raw manifest with literal NaN/Inf
             * or string "NaN" to prove fail-closed rejection on wire bytes as well. */
            const Json str_nan = Json::array({ Json{ { "sampling", Json{ { "temperature", "NaN" } } } } });
            const std::string hp2 = temp_file_path("hrs_hostile_wire_" + tag + ".hats");
            REQUIRE_EQ(write_synth_hats(hp2, "qwen4exp", { "code_tech", "prose_creative" },
                                        &str_nan, nullptr, false, &werr), RAD_OK);
            ControlVector cv_bad;
            std::string lerr;
            CHECK(control_vector_load(hp2, "qwen4exp", 8, 6, &cv_bad, &lerr) != RAD_OK);
            std::filesystem::remove(hp2);
            std::filesystem::remove(hp);
            continue;
        }
        REQUIRE_EQ(wrc, RAD_OK);
        ControlVector cv_bad;
        std::string lerr;
        CHECK(control_vector_load(hp, "qwen4exp", 8, 6, &cv_bad, &lerr) != RAD_OK);
        std::filesystem::remove(hp);
    }

    /* Specifying BOTH top-level routes and cast.routes fails closed. */
    const std::string both_path = temp_file_path("hrs_both_routes.hats");
    REQUIRE_EQ(write_synth_hats(both_path, "qwen4exp", { "code_tech", "prose_creative" },
                                &routes_valid, &routes_valid, false, &err), RAD_OK);
    ControlVector cv_both;
    CHECK(control_vector_load(both_path, "qwen4exp", 8, 6, &cv_both, &err) != RAD_OK);

    std::filesystem::remove(v1_path);
    std::filesystem::remove(v2_path);
    std::filesystem::remove(v2_nosamp);
    std::filesystem::remove(v2_cast_path);
    std::filesystem::remove(both_path);
}

/* ------------------------------------------------------------------ 3. Strict 5-tier precedence */

TEST(strict_five_tier_precedence_and_opt_out) {
    const std::string p = temp_file_path("hrs_prec.hats");
    std::string err;
    REQUIRE_EQ(write_synth_hats(p, "qwen4exp", { "code_tech", "prose_creative", "unknown_r" },
                                nullptr, nullptr, false, &err), RAD_OK);
    ControlVector cv;
    REQUIRE_EQ(control_vector_load(p, "qwen4exp", 8, 6, &cv, &err), RAD_OK);
    std::filesystem::remove(p);

    /* Tier 2 check: resolve_sampling_defaults records explicit_mask ONLY for CLI & explicit
     * --generation-config / sidecar, NEVER for passive container generation.* metadata! */
    {
        const char* keys[] = { "generation.temperature", "generation.top_p", "generation.top_k" };
        const char* vals[] = { "0.8", "0.9", "40" };
        RadModelMeta meta{};
        meta.arch_id = "qwen4exp";
        meta.name    = "Qwen4-35B-A3B";
        meta.n_kv    = 3;
        meta.kv_key  = keys;
        meta.kv_val  = vals;

        Config cfg;
        REQUIRE_EQ(parse_cli_vec({}, &cfg), RAD_OK);
        uint8_t mask = 0xFF;
        const SamplingParams sp = resolve_sampling_defaults(meta, true, cfg, nullptr, nullptr, &mask);
        CHECK_EQ((int)mask, 0); /* Passive container metadata is NOT Tier 2! */
#ifdef RAD_OMNI_ONLY
        CHECK_NEAR(sp.temp, 0.6f, 1e-6f); /* Tier 4 Omni model profile */
#else
        CHECK_NEAR(sp.temp, 0.8f, 1e-6f); /* Stock passive container metadata */
#endif

        /* Explicit CLI --temp 0.45 locks ONLY temperature bit. */
        Config cfg_cli;
        REQUIRE_EQ(parse_cli_vec({ "--temp", "0.45", "--presence-penalty", "0.2" }, &cfg_cli), RAD_OK);
        uint8_t mask_cli = 0;
        const SamplingParams sp_cli =
            resolve_sampling_defaults(meta, true, cfg_cli, nullptr, nullptr, &mask_cli);
        CHECK_EQ(mask_cli, (uint8_t)(kSamplingExplicitTemp | kSamplingExplicitPresencePenalty));
        CHECK_NEAR(sp_cli.temp, 0.45f, 1e-6f);
        CHECK_NEAR(sp_cli.pres_penalty, 0.2f, 1e-6f);

        /* Explicit --generation-config locks temperature/top_p/top_k stated in file. */
        const std::string gc_path = temp_file_path("hrs_gen_cfg.json");
        {
            std::ofstream f(gc_path);
            f << R"({"temperature": 0.77, "top_p": 0.88, "top_k": 33})";
        }
        Config cfg_gc;
        REQUIRE_EQ(parse_cli_vec({ "--generation-config", gc_path }, &cfg_gc), RAD_OK);
        uint8_t mask_gc = 0;
        const SamplingParams sp_gc =
            resolve_sampling_defaults(meta, true, cfg_gc, nullptr, nullptr, &mask_gc);
        CHECK_EQ(mask_gc, (uint8_t)(kSamplingExplicitTemp | kSamplingExplicitTopP | kSamplingExplicitTopK));
        CHECK_NEAR(sp_gc.temp, 0.77f, 1e-6f);
        CHECK_NEAR(sp_gc.top_p, 0.88f, 1e-6f);
        CHECK_EQ(sp_gc.top_k, 33);
        std::filesystem::remove(gc_path);
    }

    /* Tier 1 (API override) beats Tier 3 (HATS route). Partial override preserves explicit fields
     * while allowing unset fields to adapt to the latched route! */
    {
        Request r;
        r.sp.temp = 0.0f;  /* Explicit greedy API request */
        r.sp.top_p = 0.95f;
        r.sp.top_k = 20;
        r.sampling_explicit_mask = kSamplingExplicitTemp;
        hats_apply_latched_route_to_request(&r, cv, "qwen4-35b-a3b", /*prose_creative*/ 1, true);
        CHECK_NEAR(r.sp.temp, 0.0f, 1e-6f); /* Greedy API temp preserved! */
        CHECK(r.sp.greedy());
    }

    /* Tier 2 (CLI override) beats Tier 3 (HATS route). */
    {
        Request r;
        r.sp.temp = 0.5f;
        r.sp.top_p = 0.85f;
        r.sp.top_k = 10;
        r.sampling_explicit_mask = kSamplingExplicitTemp | kSamplingExplicitTopP;
        hats_apply_latched_route_to_request(&r, cv, "qwen4-35b-a3b", /*prose_creative*/ 1, true);
        CHECK_NEAR(r.sp.temp, 0.5f, 1e-6f);   /* Locked by CLI */
        CHECK_NEAR(r.sp.top_p, 0.85f, 1e-6f); /* Locked by CLI */
        CHECK_EQ(r.sp.top_k, 20);             /* Unset -> resolved by route! */
    }

    /* Tier 3 active when unset: prose_creative -> T=1.0, code_tech -> T=0.6. */
    {
        Request r;
        r.sp.temp = 0.6f; r.sp.top_p = 0.95f; r.sp.top_k = 20;
        r.sampling_explicit_mask = 0;
        CHECK(hats_apply_latched_route_to_request(&r, cv, "qwen4-35b-a3b", /*prose_creative*/ 1, true));
        CHECK_NEAR(r.sp.temp, 1.0f, 1e-6f);
        CHECK_EQ(r.cast_latched_route, 1);

        /* Idempotent re-route back to unknown route restores Tier 4/5 base (T=0.6)! */
        CHECK(hats_apply_latched_route_to_request(&r, cv, "qwen4-35b-a3b", /*unknown_r*/ 2, true));
        CHECK_NEAR(r.sp.temp, 0.6f, 1e-6f);
    }

    /* Opt-out: route_sampling_enabled == false leaves Tier 4/5 untouched. */
    {
        Request r;
        r.sp.temp = 0.6f; r.sp.top_p = 0.95f; r.sp.top_k = 20;
        CHECK(!hats_apply_latched_route_to_request(&r, cv, "qwen4-35b-a3b", /*prose_creative*/ 1, false));
        CHECK_NEAR(r.sp.temp, 0.6f, 1e-6f);
    }

    /* Fail-safe admit_fn refusal leaves req->sp untouched. */
    {
        Request r;
        r.sp.temp = 0.6f; r.sp.top_p = 0.95f; r.sp.top_k = 20;
        auto reject_all = [](const SamplingParams&) { return false; };
        CHECK(!hats_apply_latched_route_to_request(&r, cv, "qwen4-35b-a3b", /*prose_creative*/ 1,
                                                   true, reject_all));
        CHECK_NEAR(r.sp.temp, 0.6f, 1e-6f);
    }
}

/* ------------------------------------------------------------------ 4. Client-Tools Neutral + auto_refusal + Mixed Batch */

TEST(client_tools_neutral_preserves_auto_refusal_and_mixed_batch_isolation) {
    /* A. Server-level parsing & submission: tools != empty -> neutral CAST + preserved auto_refusal
     *    + coding default T=0.6 unless overridden by API/CLI OR explicit named control_vector. */
    RecordingSched sched;
    TinyTok tok;
    ToolsCapChat chat;

    bool tools_neutral_flag = true;
    server::Deps deps;
    deps.sched = &sched;
    deps.tok   = &tok;
    deps.chat  = &chat;
    deps.control_vector.available        = [] { return true; };
    deps.control_vector.get_default      = [] { return true; };
    deps.control_vector.has_cast         = [] { return true; };
    deps.control_vector.has_auto_refusal = [] { return true; };
    deps.control_vector.has_cond_proj    = [] { return true; };
    deps.control_vector.hats_tools_neutral = [&] { return tools_neutral_flag; };
    deps.control_vector.cast_salt        = [] { return 0xCAFEBABE12345678ull; };
    deps.control_vector.acquire = [](const std::string& name, CvecSlots::Lease* out, std::string*) {
        out->slot            = (name == kCvecAutoRefusalSlot) ? 0 : 1;
        out->offset          = out->slot * 64;
        out->salt            = (name == kCvecAutoRefusalSlot) ? 0x1111ull : 0x2222ull;
        out->mode            = CvecMode::Project;
        out->condition_layer = (name == kCvecAutoRefusalSlot) ? 1 : -1;
        out->hold            = std::make_shared<int>(1);
        return RAD_OK;
    };

    server::ServerOptions opt;
    opt.model_id = "qwen4-35b-a3b";
    opt.omni_profile_id = "qwen4-35b-a3b";
    opt.default_sampling.temp  = 1.0f; /* simulate non-coding default to prove tools_neutral sets 0.6 */
    opt.default_sampling.top_p = 1.0f;
    opt.default_sampling.top_k = 0;

    server::Server srv(deps, opt);

    /* Req 0: client tools present, no control_vector, no temperature -> neutral + auto_refusal + T=0.6 */
    const std::string body_tools = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "check weather"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    })";
    auto resp0 = srv.router().call("POST", "/v1/chat/completions", body_tools);
    REQUIRE_EQ(resp0.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)1);
    const Request& rq_tools = sched.submitted[0];
    CHECK(rq_tools.cast_tools_neutral);
    CHECK(rq_tools.use_cast);                 /* keeps Stage-2 force_close active */
    CHECK(rq_tools.sp.use_control_vector);    /* auto_refusal strictly preserved! */
    CHECK_EQ(rq_tools.cvec_cond_slot, 0);     /* auto_refusal conditional slot active! */
    CHECK_NEAR(rq_tools.sp.temp, 0.6f, 1e-6f);
    CHECK_NEAR(rq_tools.sp.top_p, 0.95f, 1e-6f);
    CHECK_EQ(rq_tools.sp.top_k, 20);

    /* Req 1: client tools present + explicit API temperature=0.2 -> API wins! */
    const std::string body_tools_temp = R"({
        "model": "qwen4-35b-a3b",
        "temperature": 0.2,
        "messages": [{"role": "user", "content": "check weather"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    })";
    auto resp1 = srv.router().call("POST", "/v1/chat/completions", body_tools_temp);
    REQUIRE_EQ(resp1.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)2);
    CHECK(sched.submitted[1].cast_tools_neutral);
    CHECK((sched.submitted[1].sampling_explicit_mask & kSamplingExplicitTemp) != 0);
    CHECK_NEAR(sched.submitted[1].sp.temp, 0.2f, 1e-6f);
    CHECK_NEAR(sched.submitted[1].sp.top_p, 0.95f, 1e-6f);
    CHECK_EQ(sched.submitted[1].sp.top_k, 20);

    /* Req 2: client tools present + explicit named control_vector -> NOT neutralized! */
    const std::string body_tools_named_cv = R"({
        "model": "qwen4-35b-a3b",
        "control_vector": "custom_slot",
        "messages": [{"role": "user", "content": "check weather"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    })";
    auto resp2 = srv.router().call("POST", "/v1/chat/completions", body_tools_named_cv);
    REQUIRE_EQ(resp2.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)3);
    CHECK(!sched.submitted[2].cast_tools_neutral);

    /* Req 3: --hats-tools-neutral off -> NOT neutralized! */
    tools_neutral_flag = false;
    auto resp3 = srv.router().call("POST", "/v1/chat/completions", body_tools);
    REQUIRE_EQ(resp3.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)4);
    CHECK(!sched.submitted[3].cast_tools_neutral);
    CHECK_NEAR(sched.submitted[3].sp.temp, 1.0f, 1e-6f);
    tools_neutral_flag = true;

    /* Req 4: client tools + control_vector="auto_uncensored" -> STILL neutralized for CAST task
     * steering while keeping BOTH auto_uncensored manual projection and Stage-2 force_close! */
    const std::string body_tools_auto_unc = R"({
        "model": "qwen4-35b-a3b",
        "control_vector": "auto_uncensored",
        "messages": [{"role": "user", "content": "check weather"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    })";
    auto resp4 = srv.router().call("POST", "/v1/chat/completions", body_tools_auto_unc);
    REQUIRE_EQ(resp4.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)5);
    CHECK(sched.submitted[4].cast_tools_neutral);
    CHECK(sched.submitted[4].use_cast);
    CHECK(sched.submitted[4].sp.use_control_vector);
    CHECK_NEAR(sched.submitted[4].sp.temp, 0.6f, 1e-6f);
    CHECK_NEAR(sched.submitted[4].sp.top_p, 0.95f, 1e-6f);
    CHECK_EQ(sched.submitted[4].sp.top_k, 20);

    /* Req 5: NO tools + control_vector="auto_uncensored" -> CAST + route sampling + uncensored! */
    const std::string body_plain_auto_unc = R"({
        "model": "qwen4-35b-a3b",
        "control_vector": "auto_uncensored",
        "messages": [{"role": "user", "content": "write a poem"}]
    })";
    auto resp5 = srv.router().call("POST", "/v1/chat/completions", body_plain_auto_unc);
    REQUIRE_EQ(resp5.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)6);
    CHECK(!sched.submitted[5].cast_tools_neutral);
    CHECK(sched.submitted[5].use_cast);
    CHECK(sched.submitted[5].sp.use_control_vector);

    /* Req 6: ONLY built-in omni_* proxy tools -> NOT neutralized so HATS CAST & per-route sampling
     * remain live behind radiance-omni-proxy! */
    const std::string body_omni_only_tools = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "write a poem"}],
        "tools": [
            {"type": "function", "function": {"name": "omni_math", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "omni_lua", "parameters": {"type": "object"}}}
        ]
    })";
    auto resp6 = srv.router().call("POST", "/v1/chat/completions", body_omni_only_tools);
    REQUIRE_EQ(resp6.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)7);
    CHECK(!sched.submitted[6].cast_tools_neutral);
    CHECK(!sched.submitted[6].cast_suppress_steer);
    CHECK(sched.submitted[6].use_cast);

    /* Req 7: Mixed client tool + omni_* tool -> neutralized for CAST + T=0.6! */
    const std::string body_mixed_tools = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "check weather"}],
        "tools": [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "omni_math", "parameters": {"type": "object"}}}
        ]
    })";
    auto resp7 = srv.router().call("POST", "/v1/chat/completions", body_mixed_tools);
    REQUIRE_EQ(resp7.status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)8);
    CHECK(sched.submitted[7].cast_tools_neutral);
    CHECK(sched.submitted[7].cast_suppress_steer);
    CHECK_NEAR(sched.submitted[7].sp.temp, 0.6f, 1e-6f);

    /* B. Mixed-batch derivation verification (d_cast_on_rows + d_projection_on_rows_cond + KV salt):
     *    Seq 0: steered coding (card 0)
     *    Seq 1: steered prose with explicit top_k=50 (card 1)
     *    Seq 2: client-tools neutral WITH auto_refusal active (card 2) */
    Request s0, s1, s2;
    s0.id = 100; s0.prompt = { 1, 2, 3 }; s0.use_cast = true; s0.sp.use_control_vector = true;
    s0.cvec_cond_slot = 0; s0.cvec_salt = 0xAA55ull;
    s0.sp.temp = 0.6f; s0.sp.top_p = 0.95f; s0.sp.top_k = 20;

    s1.id = 101; s1.prompt = { 4, 5, 6 }; s1.use_cast = true; s1.sp.use_control_vector = true;
    s1.cvec_cond_slot = 0; s1.cvec_salt = 0xAA55ull;
    s1.sp.temp = 0.6f; s1.sp.top_p = 0.95f; s1.sp.top_k = 50;
    s1.sampling_explicit_mask = kSamplingExplicitTopK;

    s2.id = 102; s2.prompt = { 7, 8, 9 }; s2.use_cast = true; s2.cast_tools_neutral = true;
    s2.sp.use_control_vector = true; s2.cvec_cond_slot = 0; s2.cvec_salt = 0xAA55ull;
    s2.sp.temp = 0.6f; s2.sp.top_p = 0.95f; s2.sp.top_k = 20;

    /* KV prefix-cache salt isolation: s2 (tools neutral) MUST NOT alias s0 (steered CAST)! */
    std::vector<MMContentKey> mk0, mk2;
    media_keys(s0, &mk0, 0xAA55ull, /*cast_suppress_steer_on_tools=*/false);
    media_keys(s2, &mk2, 0xAA55ull, /*cast_suppress_steer_on_tools=*/false);
    REQUIRE_EQ(mk0.size(), (size_t)1);
    REQUIRE_EQ(mk2.size(), (size_t)1);
    CHECK(mk0[0].hash != mk2[0].hash);

    StepPlan plan;
    StepEntry e0{}, e1{}, e2{};
    e0.req = &s0; e0.seq = s0.id; e0.card = 0; e0.n_tokens = 3; e0.is_prefill = true; e0.produces_token = true;
    e1.req = &s1; e1.seq = s1.id; e1.card = 1; e1.n_tokens = 3; e1.is_prefill = true; e1.produces_token = true;
    e2.req = &s2; e2.seq = s2.id; e2.card = 2; e2.n_tokens = 3; e2.is_prefill = true; e2.produces_token = true;
    plan.e = { e0, e1, e2 };
    plan.n_tok = 9;

    const int32_t cu[4]  = { 0, 3, 6, 9 };
    const int32_t pos[9] = { 0, 1, 2,  0, 1, 2,  0, 1, 2 };
    CastRuntimeConfig crc{};
    crc.route_sampling = true;
    std::vector<CastRouteEvent> events;

    DeriveInput din{};
    din.plan              = &plan;
    din.n_seq             = 3;
    din.n_tok             = 9;
    din.cu_seqlens        = cu;
    din.positions         = pos;
    din.cast_cfg          = &crc;
    din.cast_route_events = &events;

    std::vector<int32_t> cast_rows(9, -1);
    int64_t n_out = 0;
    const DeriveRow* d_cast = derive_row(derive_index("cast_on_rows"));
    REQUIRE(d_cast != nullptr);
    REQUIRE_EQ(d_cast->fn(din, cast_rows.data(), 9, &n_out), RAD_OK);
    CHECK(cast_rows[2] != 0); /* Seq 0 prefill-last routes CAST */
    CHECK(cast_rows[5] != 0); /* Seq 1 prefill-last routes CAST */
    CHECK_EQ(cast_rows[6], 0); /* Seq 2 (tools_neutral) ALL ZERO task steering! */
    CHECK_EQ(cast_rows[7], 0);
    CHECK_EQ(cast_rows[8], 0);

    /* Only Seq 0 and Seq 1 emitted CastRouteEvents with apply_route_sampling == true. */
    REQUIRE_EQ(events.size(), (size_t)2);
    CHECK_EQ(events[0].req_id, s0.id);
    CHECK(events[0].apply_route_sampling);
    CHECK_EQ(events[1].req_id, s1.id);
    CHECK(events[1].apply_route_sampling);

    /* Meanwhile d_projection_on_rows_cond STILL activates auto_refusal on Seq 2! */
    std::vector<int32_t> proj_rows(6 * 9, 0);
    const DeriveRow* d_proj = derive_row(derive_index("projection_on_rows_cond"));
    REQUIRE(d_proj != nullptr);
    REQUIRE_EQ(d_proj->fn(din, proj_rows.data(), 6 * 9, &n_out), RAD_OK);
    CHECK(proj_rows[8] > 0);              /* Pass 1 projection ON for Seq 2 */
    CHECK_EQ(proj_rows[3 * 9 + 8] & 0xFF, 2); /* Cond probe phase 2 (prefill-last) ON for Seq 2! */
    CHECK_EQ((proj_rows[3 * 9 + 8] >> 8) & 0xFF, 2); /* Card 2 */
}

/* ------------------------------------------------------------------ 5. Chunked prefill & prefix-cache hit persistence */

TEST(chunked_prefill_and_prefix_cache_hit_route_sampling_persistence) {
    const std::string p = temp_file_path("hrs_sched.hats");
    std::string err;
    REQUIRE_EQ(write_synth_hats(p, "qwen4exp", { "code_tech", "prose_creative" },
                                nullptr, nullptr, false, &err), RAD_OK);
    ControlVector cv;
    REQUIRE_EQ(control_vector_load(p, "qwen4exp", 8, 6, &cv, &err), RAD_OK);
    std::filesystem::remove(p);

    /* Minimal declared Program with one paged KV group (block_size=4) + cast_on_rows derived buf. */
    Program prog;
    prog.meta.n_layers = 6;
    prog.meta.n_vocab = 100;
    prog.meta.n_ctx_train = 64;
    prog.ops.emplace_back();
    prog.buffers.emplace_back();
    KVGroupInfo paged;
    paged.name = "attn";
    paged.decl.kind = RAD_KV_FULL;
    paged.block_size = 4;
    paged.layers = { 0 };
    prog.kv_groups.push_back(paged);

    std::vector<int32_t> cast_buf(64, 0);
    BufferInfo cb;
    cb.name = "cast_on";
    cb.decl.dtype = RAD_I32;
    cb.decl.rank = 1;
    cb.decl.shape[0] = (int64_t)cast_buf.size();
    cb.decl.kind = RAD_BUF_DERIVED;
    cb.decl.derive = "cast_on_rows";
    cb.bytes = (int64_t)cast_buf.size() * 4;
    cb.ptr = cast_buf.data();
    prog.buffers.push_back(cb);

    Config cfg;
    cfg.max_tok = 4;   /* forces chunked prefill on 8-token prompts */
    cfg.max_seqs = 4;
    cfg.max_ctx = 64;
    cfg.checkpoint_interval = 0;
    cfg.prefix_cache = true;
    cfg.prefill_room_gate = false;
    cfg.prefix_exact = false;
    cfg.n_spec = 0;

    sched_fake::FakeKV kv;
    kv.setup(prog.kv_groups, cfg.max_ctx, /*blocks=*/16, /*states=*/4);
    sched_fake::FakePC pc;
    pc.kv = &kv;
    pc.groups = { 0 };

    RadStream stream = nullptr;
    REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);
    Scheduler sched;
    struct SchedGuard {
        Scheduler* s;
        RadStream  st;
        ~SchedGuard() { s->fini(); if (st) rad_stream_destroy(st); }
    } guard{ &sched, stream };
    std::vector<BatchBuilder::RankIO> rio;
    rio.push_back({ 0, stream, &prog });
    REQUIRE_EQ(sched.init(prog, cfg, &kv, &pc, rio), RAD_OK);

    CastRuntimeConfig crc{};
    crc.route_sampling = true;
    sched.set_cast_config(crc);

    /* Submit Request 1 (8 tokens -> 2 prefill chunks of 4 tokens). */
    auto req1 = std::make_unique<Request>();
    req1->id       = 1;
    req1->prompt   = { 10, 11, 12, 13, 14, 15, 16, 17 };
    req1->max_tokens = 4;
    req1->use_cast = true;
    req1->sp.temp  = 0.6f;
    req1->sp.top_p = 0.95f;
    req1->sp.top_k = 20;
    const uint64_t id1 = req1->id;
    REQUIRE_EQ(sched.add(std::move(req1)), RAD_OK);

    /* Step 1: Prefill chunk 1 (tokens 0..3) — NOT prompt_len-1 -> zero CastRouteEvents. */
    const RadBatch* b1 = sched.step();
    REQUIRE(b1 != nullptr);
    auto ev1 = sched.take_cast_route_events();
    CHECK(ev1.empty());
    {
        int32_t acc = 0, tok = 0;
        uint8_t eos = 0;
        Scheduler::StepResult res{};
        res.n_seq = 1; res.n_accepted = &acc; res.token = &tok; res.eos = &eos;
        REQUIRE_EQ(sched.commit(res), RAD_OK);
    }

    /* Step 2: Final prefill chunk (tokens 4..7) -> emits CastRouteEvent with apply_route_sampling! */
    const RadBatch* b2 = sched.step();
    REQUIRE(b2 != nullptr);
    auto ev2 = sched.take_cast_route_events();
    REQUIRE_EQ(ev2.size(), (size_t)1);
    CHECK_EQ(ev2[0].req_id, id1);
    CHECK(ev2[0].apply_route_sampling);

    /* Apply latched route=1 (prose_creative) -> T becomes 1.0 BEFORE commit and persists on decode! */
    SamplingParams applied{};
    CHECK(sched.apply_cast_route_sampling(id1, /*prose_creative*/ 1, cv, "qwen4-35b-a3b", true,
                                          nullptr, &applied));
    CHECK_NEAR(applied.temp, 1.0f, 1e-6f);
    {
        int32_t acc = 0, tok = 20;
        uint8_t eos = 0;
        Scheduler::StepResult res{};
        res.n_seq = 1; res.n_accepted = &acc; res.token = &tok; res.eos = &eos;
        REQUIRE_EQ(sched.commit(res), RAD_OK);
    }

    /* Step 3: Decode step 1 — verify Request::sp still has latched T=1.0 and no new route event! */
    const RadBatch* b3 = sched.step();
    REQUIRE(b3 != nullptr);
    REQUIRE_EQ(sched.plan().e.size(), (size_t)1);
    CHECK_NEAR(sched.plan().e[0].req->sp.temp, 1.0f, 1e-6f);
    CHECK_EQ(sched.plan().e[0].req->cast_latched_route, 1);
    CHECK(sched.take_cast_route_events().empty());
    {
        int32_t acc = 0, tok = 2; /* EOS -> finishes req1 */
        uint8_t eos = 1;
        Scheduler::StepResult res{};
        res.n_seq = 1; res.n_accepted = &acc; res.token = &tok; res.eos = &eos;
        REQUIRE_EQ(sched.commit(res), RAD_OK);
    }

    /* Seed FakePC with a 4-token prefix-cache hit, then submit Request 2 (8 tokens):
     * Remaining suffix (tokens 4..7, ending at prompt_len - 1) MUST still emit CastRouteEvent! */
    pc.seed(4);
    auto req2 = std::make_unique<Request>();
    req2->id       = 2;
    req2->prompt   = { 10, 11, 12, 13, 14, 15, 16, 17 };
    req2->max_tokens = 3;
    req2->use_cast = true;
    req2->sp.temp  = 0.6f;
    req2->sp.top_p = 0.95f;
    req2->sp.top_k = 20;
    const uint64_t id2 = req2->id;
    REQUIRE_EQ(sched.add(std::move(req2)), RAD_OK);

    const RadBatch* b4 = sched.step();
    REQUIRE(b4 != nullptr);
    REQUIRE_EQ(sched.plan().e.size(), (size_t)1);
    CHECK_EQ(sched.plan().e[0].ctx_len, 4); /* Confirmed prefix-cache hit! */
    auto ev4 = sched.take_cast_route_events();
    REQUIRE_EQ(ev4.size(), (size_t)1);
    CHECK_EQ(ev4[0].req_id, id2);
    CHECK(ev4[0].apply_route_sampling);
    CHECK(sched.apply_cast_route_sampling(id2, /*prose_creative*/ 1, cv, "qwen4-35b-a3b", true,
                                          nullptr, &applied));
    CHECK_NEAR(applied.temp, 1.0f, 1e-6f);
    CHECK_NEAR(sched.plan().e[0].req->sp.temp, 1.0f, 1e-6f);
}

#ifdef RAD_OMNI_ONLY
TEST(cli_flags_and_effective_helpers) {
    Config c_def;
    REQUIRE_EQ(parse_cli_vec({}, &c_def), RAD_OK);
    CHECK_EQ(c_def.hats_route_sampling, std::string("auto"));
    CHECK_EQ(c_def.hats_tools_neutral, std::string("off"));
    CHECK(omni::hats_route_sampling_effective(c_def, /*has_cast=*/true));
    CHECK(!omni::hats_route_sampling_effective(c_def, /*has_cast=*/false));
    CHECK(!omni::hats_tools_neutral_effective(c_def));

    Config c_auto;
    REQUIRE_EQ(parse_cli_vec({ "--hats-tools-neutral", "auto" }, &c_auto), RAD_OK);
    CHECK_EQ(c_auto.hats_tools_neutral, std::string("auto"));
    CHECK(!omni::hats_tools_neutral_effective(c_auto));

    Config c_off;
    REQUIRE_EQ(parse_cli_vec({ "--hats-route-sampling", "off", "--hats-tools-neutral", "off" }, &c_off), RAD_OK);
    CHECK(!omni::hats_route_sampling_effective(c_off, true));
    CHECK(!omni::hats_tools_neutral_effective(c_off));

    Config c_no_omni;
    REQUIRE_EQ(parse_cli_vec({ "--no-omni-defaults" }, &c_no_omni), RAD_OK);
    CHECK(!omni::hats_route_sampling_effective(c_no_omni, true));
    CHECK(!omni::hats_tools_neutral_effective(c_no_omni));

    /* Explicit --hats-route-sampling on / --hats-tools-neutral on overrides --no-omni-defaults. */
    Config c_force_on;
    REQUIRE_EQ(parse_cli_vec({ "--no-omni-defaults", "--hats-route-sampling", "on",
                               "--hats-tools-neutral", "on" }, &c_force_on), RAD_OK);
    CHECK(omni::hats_route_sampling_effective(c_force_on, true));
    CHECK(!omni::hats_route_sampling_effective(c_force_on, false));
    CHECK(omni::hats_tools_neutral_effective(c_force_on));

    /* Explicit --hats-tools-neutral on with default omni-defaults also enables opt-in mode. */
    Config c_optin;
    REQUIRE_EQ(parse_cli_vec({ "--hats-tools-neutral", "on" }, &c_optin), RAD_OK);
    CHECK(omni::hats_tools_neutral_effective(c_optin));

    /* Invalid values rejected. */
    Config c_bad;
    CHECK_EQ(parse_cli_vec({ "--hats-route-sampling", "bogus" }, &c_bad), RAD_E_INVAL);
    CHECK_EQ(parse_cli_vec({ "--hats-tools-neutral", "maybe" }, &c_bad), RAD_E_INVAL);
}
#endif

TEST(default_tools_neutral_off_keeps_full_cast_steering_and_kv_salt_with_client_tools) {
    /* When `--hats-tools-neutral` is OFF (the new canonical default), real-world agent harnesses
     * sending client `tools` (e.g. bash, read_file) and client tool history MUST keep full CAST
     * steering & per-route sampling ACTIVE and preserve identical KV prefix-cache salt from
     * Turn 1 -> Turn 2 — EVEN when the `.hats` manifest sets `suppress_steer_on_tools = true`!
     * Meanwhile explicit non-tool grammar/JSON-schema still sets `cast_suppress_steer == true`,
     * and explicit `--hats-tools-neutral on` still cleanly opts into client-tool neutralization. */
    RecordingSched sched;
    TinyTok tok;
    ToolsCapChat chat;
    TinyGrammar gram;

    bool tools_neutral_flag = false; /* canonical default: off */
    server::Deps deps;
    deps.sched   = &sched;
    deps.tok     = &tok;
    deps.chat    = &chat;
    deps.grammar = &gram;
    deps.control_vector.available                    = [] { return true; };
    deps.control_vector.get_default                  = [] { return true; };
    deps.control_vector.has_cast                     = [] { return true; };
    deps.control_vector.has_auto_refusal             = [] { return true; };
    deps.control_vector.has_cond_proj                = [] { return true; };
    deps.control_vector.hats_tools_neutral           = [&] { return tools_neutral_flag; };
    deps.control_vector.cast_suppress_steer_on_tools = [] { return true; }; /* simulate legacy .hats manifest */
    deps.control_vector.cast_salt                    = [] { return 0xDEADBEEF12345678ull; };
    deps.control_vector.acquire = [](const std::string& name, CvecSlots::Lease* out, std::string*) {
        out->slot            = (name == kCvecAutoRefusalSlot) ? 0 : 1;
        out->offset          = out->slot * 64;
        out->salt            = (name == kCvecAutoRefusalSlot) ? 0x1111ull : 0x2222ull;
        out->mode            = CvecMode::Project;
        out->condition_layer = (name == kCvecAutoRefusalSlot) ? 1 : -1;
        out->hold            = std::make_shared<int>(1);
        return RAD_OK;
    };

    server::ServerOptions opt;
    opt.model_id        = "qwen4-35b-a3b";
    opt.omni_profile_id = "qwen4-35b-a3b";
    opt.default_sampling.temp  = 1.0f;
    opt.default_sampling.top_p = 1.0f;
    opt.default_sampling.top_k = 0;
    server::Server srv(deps, opt);

    /* Turn 1: realistic coding harness request with `bash` + `read_file` client tools. */
    const std::string harness_t1 = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Fix the bug in main.cpp"}],
        "tools": [
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", harness_t1).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)1);
    const Request& rq_t1 = sched.submitted[0];
    CHECK(rq_t1.use_cast);
    CHECK(!rq_t1.cast_tools_neutral);
    CHECK(!rq_t1.cast_suppress_steer);
    CHECK(!cast_steer_suppressed(rq_t1, /*suppress_steer_on_tools=*/true));
    CHECK_NEAR(rq_t1.sp.temp, 1.0f, 1e-6f); /* NOT overridden by tools_neutral coding sampling */

    /* Turn 2a: client tool history WITH client `tools[]` still attached (standard harness turn 2). */
    const std::string harness_t2_with_tools = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "Fix the bug in main.cpp"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"main.cpp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "int main() { return 0; }"}
        ],
        "tools": [
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", harness_t2_with_tools).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)2);
    const Request& rq_t2a = sched.submitted[1];
    CHECK(!rq_t2a.cast_tools_neutral);
    CHECK(!rq_t2a.cast_suppress_steer);
    CHECK(!cast_steer_suppressed(rq_t2a, /*suppress_steer_on_tools=*/true));

    /* Turn 2b: client tool history WITHOUT `tools[]` on turn 2. */
    const std::string harness_t2_no_tools = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "Fix the bug in main.cpp"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"main.cpp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "int main() { return 0; }"}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", harness_t2_no_tools).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)3);
    const Request& rq_t2b = sched.submitted[2];
    CHECK(!rq_t2b.cast_tools_neutral);
    CHECK(!rq_t2b.cast_suppress_steer);
    CHECK(!cast_steer_suppressed(rq_t2b, /*suppress_steer_on_tools=*/true));

    /* Prove Turn 1, Turn 2a, and Turn 2b all share the EXACT SAME KV prefix-cache salt even when
     * the `.hats` manifest has `suppress_steer_on_tools == true`! */
    std::vector<MMContentKey> mk1, mk2a, mk2b;
    media_keys(sched.submitted[0], &mk1,  sched.submitted[0].cvec_salt, /*cast_suppress_steer_on_tools=*/true);
    media_keys(sched.submitted[1], &mk2a, sched.submitted[1].cvec_salt, /*cast_suppress_steer_on_tools=*/true);
    media_keys(sched.submitted[2], &mk2b, sched.submitted[2].cvec_salt, /*cast_suppress_steer_on_tools=*/true);
    REQUIRE_EQ(mk1.size(),  (size_t)1);
    REQUIRE_EQ(mk2a.size(), (size_t)1);
    REQUIRE_EQ(mk2b.size(), (size_t)1);
    CHECK_EQ(mk1[0].hash, mk2a[0].hash);
    CHECK_EQ(mk1[0].hash, mk2b[0].hash);

    /* Verify d_cast_on_rows ACTUALLY activates CAST steering & route-sampling event for Turn 1
     * even with `crc.suppress_steer_on_tools = true`! */
    StepPlan plan;
    StepEntry e0{};
    Request s0 = sched.submitted[0];
    s0.id = 500;
    s0.prompt = { 1, 2, 3 };
    e0.req = &s0; e0.seq = s0.id; e0.card = 0; e0.n_tokens = 3; e0.is_prefill = true; e0.produces_token = true;
    plan.e = { e0 };
    plan.n_tok = 3;
    const int32_t cu[2]  = { 0, 3 };
    const int32_t pos[3] = { 0, 1, 2 };
    CastRuntimeConfig crc{};
    crc.route_sampling          = true;
    crc.suppress_steer_on_tools = true; /* manifest Guard 1 ON — must NOT suppress client tools when tools_neutral=off! */
    std::vector<CastRouteEvent> events;
    DeriveInput din{};
    din.plan = &plan; din.n_seq = 1; din.n_tok = 3;
    din.cu_seqlens = cu; din.positions = pos;
    din.cast_cfg = &crc; din.cast_route_events = &events;
    std::vector<int32_t> cast_rows(3, -1);
    int64_t n_out = 0;
    const DeriveRow* d_cast = derive_row(derive_index("cast_on_rows"));
    REQUIRE(d_cast != nullptr);
    REQUIRE_EQ(d_cast->fn(din, cast_rows.data(), 3, &n_out), RAD_OK);
    CHECK(cast_rows[2] > 0); /* CAST steering ACTIVE (positive encoded phase/card, not -1 sentinel)! */
    REQUIRE_EQ(events.size(), (size_t)1);
    CHECK(events[0].apply_route_sampling);

    /* Explicit non-tool JSON schema MUST STILL suppress CAST steering under manifest Guard 1! */
    const std::string schema_req = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", schema_req).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)4);
    CHECK(!sched.submitted[3].cast_tools_neutral);
    CHECK(sched.submitted[3].cast_suppress_steer);
    CHECK(cast_steer_suppressed(sched.submitted[3], /*suppress_steer_on_tools=*/true));

    /* Explicit "control_vector": false keeps stock parity (use_cast == false, sampling untouched). */
    const std::string stock_parity_req = R"({
        "model": "qwen4-35b-a3b",
        "control_vector": false,
        "messages": [{"role": "user", "content": "Fix main.cpp"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", stock_parity_req).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)5);
    CHECK(!sched.submitted[4].use_cast);
    CHECK(!sched.submitted[4].cast_tools_neutral);
    CHECK(!sched.submitted[4].cast_suppress_steer);
    CHECK_NEAR(sched.submitted[4].sp.temp, 1.0f, 1e-6f);

    /* Explicit opt-in `--hats-tools-neutral on` suppresses Turn 1 & Turn 2 identically with
     * matching KV salt (verified under BOTH manifest suppress_steer_on_tools=false and true!). */
    tools_neutral_flag = true;
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", harness_t1).status, 200);
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", harness_t2_no_tools).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)7);
    CHECK(sched.submitted[5].cast_tools_neutral);
    CHECK(sched.submitted[5].cast_suppress_steer);
    CHECK_NEAR(sched.submitted[5].sp.temp, 0.6f, 1e-6f);
    CHECK(sched.submitted[6].cast_tools_neutral);
    CHECK(sched.submitted[6].cast_suppress_steer);
    for (bool manifest_sup : { false, true }) {
        std::vector<MMContentKey> mk_on1, mk_on2;
        media_keys(sched.submitted[5], &mk_on1, sched.submitted[5].cvec_salt, manifest_sup);
        media_keys(sched.submitted[6], &mk_on2, sched.submitted[6].cvec_salt, manifest_sup);
        REQUIRE_EQ(mk_on1.size(), (size_t)1);
        REQUIRE_EQ(mk_on2.size(), (size_t)1);
        CHECK_EQ(mk_on1[0].hash, mk_on2[0].hash); /* Turn 1 -> Turn 2 consistent under opt-in on */
        CHECK(mk_on1[0].hash != mk1[0].hash);     /* Isolated from steered KV blocks */
    }
}

TEST(omni_tool_history_preserves_turn1_to_turn2_kv_cache_salt) {
    /* OMNI-ONLY v3.1.0 Fix 2: Turn 1 -> Turn 2 behind `radiance-omni-proxy` with ONLY `omni_*`
     * tool calls & results in history MUST keep `cast_suppress_steer == false` (and produce the
     * EXACT same KV prefix-cache salt!), while real non-`omni_*` client tool history MUST STILL
     * set `cast_suppress_steer == true` (and isolate the KV prefix-cache salt). */
    RecordingSched sched;
    TinyTok tok;
    ToolsCapChat chat;

    server::Deps deps;
    deps.sched = &sched;
    deps.tok   = &tok;
    deps.chat  = &chat;
    deps.control_vector.available                    = [] { return true; };
    deps.control_vector.get_default                  = [] { return true; };
    deps.control_vector.has_cast                     = [] { return true; };
    deps.control_vector.has_auto_refusal             = [] { return false; };
    deps.control_vector.has_cond_proj                = [] { return false; };
    deps.control_vector.hats_tools_neutral           = [] { return true; };
    deps.control_vector.cast_suppress_steer_on_tools = [] { return true; };
    deps.control_vector.cast_salt                    = [] { return 0xCAFEBABE12345678ull; };

    server::ServerOptions opt;
    opt.model_id        = "qwen4-35b-a3b";
    opt.omni_profile_id = "qwen4-35b-a3b";
    server::Server srv(deps, opt);

    /* Turn 1: user message + omni_* tools only -> cast_suppress_steer == false. */
    const std::string turn1 = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "explain rust lifetimes"}],
        "tools": [
            {"type": "function", "function": {"name": "omni_kb_search", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "omni_lua", "parameters": {"type": "object"}}}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn1).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)1);
    CHECK(!sched.submitted[0].cast_tools_neutral);
    CHECK(!sched.submitted[0].cast_suppress_steer);
    CHECK(sched.submitted[0].use_cast);

    /* Turn 2a: assistant called `omni_kb_search` (`id: "call_omni_1"`), followed by `role: "tool"`
     * with `tool_call_id: "call_omni_1"` and NO `name` field (exact OpenAI proxy format). */
    const std::string turn2_omni_by_id = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "explain rust lifetimes"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_omni_1", "type": "function",
                 "function": {"name": "omni_kb_search", "arguments": "{\"q\":\"rust lifetimes\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_omni_1", "content": "KB result..."}
        ],
        "tools": [
            {"type": "function", "function": {"name": "omni_kb_search", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "omni_lua", "parameters": {"type": "object"}}}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_omni_by_id).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)2);
    CHECK(!sched.submitted[1].cast_tools_neutral);
    CHECK(!sched.submitted[1].cast_suppress_steer);
    CHECK(sched.submitted[1].use_cast);

    /* Prove Turn 1 and Turn 2a produce the EXACT SAME KV prefix-cache salt! */
    std::vector<MMContentKey> mk_t1, mk_t2a;
    media_keys(sched.submitted[0], &mk_t1,  sched.submitted[0].cvec_salt, /*cast_suppress_steer_on_tools=*/true);
    media_keys(sched.submitted[1], &mk_t2a, sched.submitted[1].cvec_salt, /*cast_suppress_steer_on_tools=*/true);
    REQUIRE_EQ(mk_t1.size(), (size_t)1);
    REQUIRE_EQ(mk_t2a.size(), (size_t)1);
    CHECK_EQ(mk_t1[0].hash, mk_t2a[0].hash);

    /* Turn 2b: `role: "tool"` with explicit `"name": "omni_lua"` also preserves salt. */
    const std::string turn2_omni_by_name = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "compute 2+2"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c2", "type": "function",
                 "function": {"name": "omni_lua", "arguments": "{\"code\":\"return 2+2\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c2", "name": "omni_lua", "content": "4"}
        ],
        "tools": [
            {"type": "function", "function": {"name": "omni_lua", "parameters": {"type": "object"}}}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_omni_by_name).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)3);
    CHECK(!sched.submitted[2].cast_suppress_steer);
    std::vector<MMContentKey> mk_t2b;
    media_keys(sched.submitted[2], &mk_t2b, sched.submitted[2].cvec_salt, true);
    REQUIRE_EQ(mk_t2b.size(), (size_t)1);
    CHECK_EQ(mk_t1[0].hash, mk_t2b[0].hash);

    /* Turn 2c: legacy `function_call` + `role: "function"` for `omni_math` -> NOT suppressed. */
    const std::string turn2_omni_fn = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "integrate x^2"},
            {"role": "assistant", "content": "", "function_call": {"name": "omni_math", "arguments": "{}"}},
            {"role": "function", "name": "omni_math", "content": "x^3/3"}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_omni_fn).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)4);
    CHECK(!sched.submitted[3].cast_suppress_steer);

    /* Turn 2d: real non-`omni_*` client tool call in history (even when only `omni_*` tools are
     * declared on Turn 2!) MUST set `cast_suppress_steer == true` AND isolate the KV salt! */
    const std::string turn2_client_hist = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "check weather"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_cli_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_cli_1", "content": "{\"temp\":21}"}
        ],
        "tools": [
            {"type": "function", "function": {"name": "omni_kb_search", "parameters": {"type": "object"}}}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_client_hist).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)5);
    const Request& r_cli = sched.submitted[4];
    CHECK(r_cli.cast_suppress_steer);
    std::vector<MMContentKey> mk_cli;
    media_keys(r_cli, &mk_cli, r_cli.cvec_salt, /*cast_suppress_steer_on_tools=*/true);
    REQUIRE_EQ(mk_cli.size(), (size_t)1);
    CHECK(mk_t1[0].hash != mk_cli[0].hash);

    /* Turn 2e: orphan `role: "tool"` with unknown `tool_call_id` and no `name` -> fail-safe true. */
    const std::string turn2_orphan_tool = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "call_unknown", "content": "result"}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_orphan_tool).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)6);
    CHECK(sched.submitted[5].cast_suppress_steer);

    /* Turn 2f: mixed assistant `tool_calls` (`omni_kb_search` + `bash`) -> client history true. */
    const std::string turn2_mixed_hist = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "fix bug"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c_omni", "type": "function", "function": {"name": "omni_kb_search", "arguments": "{}"}},
                {"id": "c_bash", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c_omni", "content": "docs"},
            {"role": "tool", "tool_call_id": "c_bash", "content": "ok"}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_mixed_hist).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)7);
    CHECK(sched.submitted[6].cast_suppress_steer);

    /* Turn 2g (fail-closed): orphan `role: "tool"` claiming `"name": "omni_kb_search"` with an
     * unknown or missing `tool_call_id` MUST fail closed (`cast_suppress_steer == true`). */
    const std::string turn2_orphan_named_omni = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "tool", "name": "omni_kb_search", "tool_call_id": "call_spoofed", "content": "x"}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_orphan_named_omni).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)8);
    CHECK(sched.submitted[7].cast_suppress_steer);

    /* Turn 2h (fail-closed): malformed non-array `tool_calls` -> `cast_suppress_steer == true`. */
    const std::string turn2_malformed_tc = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": {"function": {"name": "get_weather"}}},
            {"role": "user", "content": "follow up"}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_malformed_tc).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)9);
    CHECK(sched.submitted[8].cast_suppress_steer);

    /* Turn 2i (fail-closed): second orphan legacy `role: "function"` after `omni_math` does NOT
     * inherit stale `call_id` and fails closed (`cast_suppress_steer == true`). */
    const std::string turn2_dup_fn = R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "function_call": {"name": "omni_math", "arguments": "{}"}},
            {"role": "function", "name": "omni_math", "content": "4"},
            {"role": "function", "content": "orphan_client_result"}
        ]
    })";
    REQUIRE_EQ(srv.router().call("POST", "/v1/chat/completions", turn2_dup_fn).status, 200);
    REQUIRE_EQ(sched.submitted.size(), (size_t)10);
    CHECK(sched.submitted[9].cast_suppress_steer);

    /* Verify Qwen3.8-Flash-Next profile slug is recognized by hats_is_qwen_profile(). */
    CHECK(hats_is_qwen_profile("qwen3.8-flash-next"));
    CHECK(hats_is_qwen_profile("qwen38-flash-next"));
}

/* ------------------------------------------------------------------ 6. Async teardown UAF regression */

TEST(scheduler_fini_drains_inflight_async_uploads) {
    /* Regression test for BatchBuilder::free_set() UAF under the async host backend:
     * calling Scheduler::fini() immediately after Scheduler::step() (without first calling
     * rad_stream_sync) must drain all live staging/derivation uploads before freeing the
     * device slab, pinned staging ring, and events. */
    Program prog;
    prog.meta.n_layers = 6;
    prog.meta.n_vocab = 100;
    prog.meta.n_ctx_train = 64;
    prog.ops.emplace_back();
    prog.buffers.emplace_back();
    KVGroupInfo paged;
    paged.name = "attn";
    paged.decl.kind = RAD_KV_FULL;
    paged.block_size = 4;
    paged.layers = { 0 };
    prog.kv_groups.push_back(paged);

    constexpr int64_t kCastBufLen = 64;
    BufferInfo cb;
    cb.name = "cast_on";
    cb.decl.dtype = RAD_I32;
    cb.decl.rank = 1;
    cb.decl.shape[0] = kCastBufLen;
    cb.decl.kind = RAD_BUF_DERIVED;
    cb.decl.derive = "cast_on_rows";
    cb.bytes = kCastBufLen * (int64_t)sizeof(int32_t);
    cb.ptr = nullptr;
    prog.buffers.push_back(cb);

    Config cfg;
    cfg.max_tok = 4;
    cfg.max_seqs = 4;
    cfg.max_ctx = 64;
    cfg.checkpoint_interval = 0;
    cfg.prefix_cache = false;
    cfg.prefill_room_gate = false;
    cfg.n_spec = 0;

    for (int iter = 0; iter < 16; ++iter) {
        /* Per-iteration heap-allocated derived destination buffer freed strictly AFTER
         * sched.fini() and BEFORE rad_stream_destroy(), proving sched.fini() drains
         * derived-buffer copies as well as staging-ring and device-slab transfers. */
        auto iter_cast_buf = std::make_unique<std::vector<int32_t>>(64, 0);
        prog.buffers[1].ptr = iter_cast_buf->data();

        sched_fake::FakeKV kv;
        kv.setup(prog.kv_groups, cfg.max_ctx, /*blocks=*/16, /*states=*/4);
        sched_fake::FakePC pc;
        pc.kv = &kv;
        pc.groups = { 0 };

        RadStream stream = nullptr;
        REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);
        Scheduler sched;
        struct Guard {
            Scheduler*                       s;
            std::unique_ptr<std::vector<int32_t>>* buf;
            RadStream                        st;
            ~Guard() {
                s->fini();
                s->fini(); /* verify idempotent double-fini after ranks_.clear() */
                buf->reset(); /* must be safe before stream teardown */
                if (st) rad_stream_destroy(st);
            }
        } guard{ &sched, &iter_cast_buf, stream };
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ 0, stream, &prog });
        REQUIRE_EQ(sched.init(prog, cfg, &kv, &pc, rio), RAD_OK);

        auto req = std::make_unique<Request>();
        req->id = (uint64_t)(iter + 1);
        req->prompt = { 10, 11, 12, 13 };
        req->max_tokens = 2;
        req->use_cast = true;
        REQUIRE_EQ(sched.add(std::move(req)), RAD_OK);

        /* Immediately tear down via Guard::~Guard() while the host stream worker is still
         * processing the queued Task::Ranges and derivation Task::Copy. */
        const RadBatch* b = sched.step();
        REQUIRE(b != nullptr);
    }
}

RAD_TEST_MAIN()
