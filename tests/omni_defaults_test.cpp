/* omni_defaults_test.cpp -- Unit tests for Radiance Omni Wave-1 Smart Auto-Defaults.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Pure CPU tests (zero GPU touch) covering:
 *   - 4-tier precedence (opt-out / user-override > legacy-optin-ignored > auto-policy > base-default)
 *   - Global kill-switches (--no-omni-defaults, --omni-defaults false, YAML omni-defaults: false,
 *     RADIANCE_OMNI_DEFAULTS=0) & conflicting CLI flag rejection
 *   - YAML defaults: vs models.<id>: merge precedence, kReplaced refusal, and yaml_from_args()
 *   - <think>-deferred reasoner grammar opt-out, bare legacy flag, & parse_chat_request wiring
 *   - Qwen4 serial MTP auto-policy (--num-speculative-tokens auto, strict user-override protection,
 *     DFlash2, deterministic/KLD/calib/tree_pays/cvec-capture)
 *   - Exact consumer-matched env reflection (DF2_ACT_Q, SPECHUB_CHAIN, HC_TA24, HC_WREAD+WRITE_READ,
 *     DF2_REPL, AQL_CHAIN, TIER_THROTTLE, HC_QUANT_E4M3) & backend/model gating
 *   - HyperConn .rad/.omni probe weight name coverage (blk.0.attn_hc_down.weight) & HcDtype tri-state
 *   - .omni embedded HATS with --control-vector-slots interaction
 *   - Strict No-Lossy-Defaults verification (T1..T8 stay strictly safe/opt-in)
 *   - Post-VRAM-budget read-only KV advisory threshold (< 32K AND < max_ctx, non-mutating)
 *   - Startup log block [omni-defaults] and /server_info["resolved_defaults"] JSON + zero path leak
 *   - Clean stock behavior when compiled with -DRAD_OMNI_ONLY=OFF
 */
#include "rad_test.h"

#include "rad_core.h"
#include "fleet/config.h"
#include "server/oai.h"
#include "server/server.h"
#include "util/json.h"

#ifdef RAD_OMNI_ONLY
#include "config/omni_auto_defaults.h"
#include "mem/kv.h"
#include "mem/vram_budget.h"
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace rad;
using json = rad::Json;

namespace {

int parse_cli(const std::vector<const char*>& flags, Config* c) {
    std::vector<std::string> args{ "--model", "/srv/secret/models/qwen4-test.rad" };
    args.insert(args.end(), flags.begin(), flags.end());
    Argv a(std::move(args));
    return config_parse(a.argc(), a.argv.data(), c);
}

int parse_cli(std::initializer_list<const char*> flags, Config* c) {
    return parse_cli(std::vector<const char*>(flags.begin(), flags.end()), c);
}

struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old_val;

    explicit EnvGuard(const char* k) : name(k) {
        if (const char* v = std::getenv(k)) {
            had = true;
            old_val = v;
        }
    }
    void set(const char* v) { setenv(name.c_str(), v, 1); }
    void unset() { unsetenv(name.c_str()); }
    ~EnvGuard() {
        if (had) setenv(name.c_str(), old_val.c_str(), 1);
        else     unsetenv(name.c_str());
    }
};

struct StubDetok : server::IDetokenizer {
    std::string push(int32_t) override { return "x"; }
    std::string flush() override { return ""; }
};

struct StubTok : server::ITokenizer {
    std::vector<int32_t> encode(const std::string& text, bool, bool) const override {
        return text.empty() ? std::vector<int32_t>{} : std::vector<int32_t>{ 3, 4 };
    }
    std::string decode(const std::vector<int32_t>&) const override { return "x"; }
    int32_t     eos() const override { return 2; }
    int32_t     bos() const override { return 1; }
    std::unique_ptr<server::IDetokenizer> detokenizer(
        const std::vector<std::string>&,
        const std::vector<std::string>&) const override {
        return std::make_unique<StubDetok>();
    }
};

struct RecordingChat : server::IChatTemplate {
    mutable bool saw_allow_defer_think = false;
    mutable int  apply_calls = 0;
    int apply(const json&, const json&, const server::ChatRenderOptions& opt,
              server::ChatRender* out, std::string*) const override {
        ++apply_calls;
        saw_allow_defer_think = opt.allow_defer_think;
        out->prompt = "<|user|>hi<|assistant|><think>\n";
        out->generation_prompt = "<think>\n";
        out->grammar = "root ::= \"ok\"";
        out->grammar_defer_think = opt.allow_defer_think;
        out->think_starts_open = true;
        out->think_close = "</think>";
        return RAD_OK;
    }
    bool supports_tools() const override { return false; }
    bool supports_reasoning() const override { return true; }
};

struct StubSched : server::IScheduler {
    uint64_t             submit(Request&&) override { return 1; }
    void                 cancel(uint64_t) override {}
    server::SchedMetrics metrics() const override { return {}; }
};

}  /* namespace */

#ifdef RAD_OMNI_ONLY

namespace {

omni::EnvLookup map_env(const std::map<std::string, std::string>& m) {
    return [m](const char* k) -> const char* {
        if (!k) return nullptr;
        auto it = m.find(k);
        return it == m.end() ? nullptr : it->second.c_str();
    };
}

omni::AutoPolicyContext make_qwen4_mtp_ctx() {
    omni::AutoPolicyContext ctx;
    ctx.gpu_arch             = "gfx1201";
    ctx.device_backend       = "aql";
    ctx.n_cards              = 2;
    ctx.min_card_vram_bytes  = 32LL * 1024 * 1024 * 1024;
    ctx.host_mem_avail_bytes = 112LL * 1024 * 1024 * 1024;
    ctx.tp                   = 2;
    ctx.p2p_ok               = true;
    ctx.model_arch           = "qwen4exp";
    ctx.container_kind       = "rad";
    ctx.has_dflash2          = false;
    ctx.has_hc               = true;
    ctx.hc_dtype             = omni::HcDtype::Bf16;
    ctx.has_hc_wread_kernel  = true;
    ctx.has_spechub_device   = true;
    ctx.has_moe_iqr_kernel   = true;
    ctx.probe.draft_depth       = 3;
    ctx.probe.draft_depth_fixed = 0;
    ctx.probe.chain_pays        = RAD_CHAIN_ALWAYS;
    ctx.probe.control_vector_ok = 1;
    return ctx;
}

omni::AutoPolicyContext make_qwen4_df2_ctx() {
    omni::AutoPolicyContext ctx = make_qwen4_mtp_ctx();
    ctx.has_dflash2             = true;
    ctx.has_dflash2_act_i8      = true;
    ctx.has_dflash_couple_ops   = true;
    ctx.dflash2_kv_heads        = 2;
    ctx.probe.draft_depth       = 7;
    ctx.probe.draft_depth_fixed = 1;
    return ctx;
}

}  /* namespace */

/* 1. CLI, YAML, rad-yaml (yaml_from_args), and ENV global kill-switch & defer-think flags. */
TEST(cli_yaml_rad_yaml_and_env_kill_switches) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();

    /* Default ON */
    {
        Config c;
        CHECK_EQ(parse_cli({}, &c), RAD_OK);
        CHECK(c.omni_defaults);
        CHECK(c.defer_think_grammar);
    }
    /* --no-omni-defaults & --omni-defaults false */
    {
        Config c1, c2;
        CHECK_EQ(parse_cli({ "--no-omni-defaults" }, &c1), RAD_OK);
        CHECK(!c1.omni_defaults);
        CHECK_EQ(parse_cli({ "--omni-defaults", "false" }, &c2), RAD_OK);
        CHECK(!c2.omni_defaults);
    }
    /* Contradictory CLI flag pairs refused */
    {
        Config c1, c2;
        CHECK_EQ(parse_cli({ "--omni-defaults", "true", "--no-omni-defaults" }, &c1), RAD_E_INVAL);
        CHECK_EQ(parse_cli({ "--defer-think-grammar", "true", "--no-defer-think-grammar" }, &c2), RAD_E_INVAL);
    }
    /* RADIANCE_OMNI_DEFAULTS=0 and explicit CLI override */
    {
        eg.set("0");
        Config c;
        CHECK_EQ(parse_cli({}, &c), RAD_OK);
        CHECK(!c.omni_defaults);
        CHECK_EQ(c.given["--omni-defaults"], std::string("environment (RADIANCE_OMNI_DEFAULTS)"));

        Config c2;
        CHECK_EQ(parse_cli({ "--omni-defaults", "true" }, &c2), RAD_OK);
        CHECK(c2.omni_defaults);
        CHECK_EQ(c2.given["--omni-defaults"], std::string("command line"));
    }
    /* Invalid RADIANCE_OMNI_DEFAULTS refused */
    {
        eg.set("maybe");
        Config c;
        CHECK_EQ(parse_cli({}, &c), RAD_E_INVAL);
        eg.unset();
    }
    /* --no-defer-think-grammar, --defer-think-grammar false, and bare --defer-think-grammar */
    {
        Config c1, c2, c3, c4, c5;
        CHECK_EQ(parse_cli({ "--no-defer-think-grammar" }, &c1), RAD_OK);
        CHECK(!c1.defer_think_grammar);

        CHECK_EQ(parse_cli({ "--defer-think-grammar", "false" }, &c2), RAD_OK);
        CHECK(!c2.defer_think_grammar);

        /* Bare legacy opt-in at end of argv */
        CHECK_EQ(parse_cli({ "--defer-think-grammar" }, &c3), RAD_OK);
        CHECK(c3.defer_think_grammar);

        /* Bare legacy opt-in followed by another flag */
        CHECK_EQ(parse_cli({ "--defer-think-grammar", "--tp", "2" }, &c4), RAD_OK);
        CHECK(c4.defer_think_grammar);
        CHECK_EQ(c4.tp, 2);

        /* Invalid value refused */
        CHECK_EQ(parse_cli({ "--defer-think-grammar", "bogus" }, &c5), RAD_E_INVAL);
    }
    /* fleet::yaml_from_args (rad-yaml) with bare --defer-think-grammar & --no-* aliases */
    {
        Argv a1({ "rad-yaml", "--model", "/m/q4.rad", "--defer-think-grammar" });
        const std::string y1 = fleet::yaml_from_args(a1.argc(), a1.argv.data());
        CHECK(y1.find("defer-think-grammar: \"true\"") != std::string::npos);
        fleet::FleetConfig fc1;
        REQUIRE_EQ(fleet::parse(y1, "y1.yaml", &fc1), RAD_OK);
        REQUIRE_EQ(fc1.models.size(), (size_t)1);
        CHECK(fc1.models[0].cfg.defer_think_grammar);

        Argv a2({ "rad-yaml", "--model", "/m/q4.rad", "--defer-think-grammar", "--tp", "2" });
        const std::string y2 = fleet::yaml_from_args(a2.argc(), a2.argv.data());
        CHECK(y2.find("defer-think-grammar: \"true\"") != std::string::npos);
        CHECK(y2.find("tp: 2") != std::string::npos);
        fleet::FleetConfig fc2;
        REQUIRE_EQ(fleet::parse(y2, "y2.yaml", &fc2), RAD_OK);
        REQUIRE_EQ(fc2.models.size(), (size_t)1);
        CHECK(fc2.models[0].cfg.defer_think_grammar);
        CHECK_EQ(fc2.models[0].cfg.tp, 2);

        Argv a3({ "rad-yaml", "--model", "/m/q4.rad", "--no-omni-defaults", "--no-defer-think-grammar" });
        const std::string y3 = fleet::yaml_from_args(a3.argc(), a3.argv.data());
        fleet::FleetConfig fc3;
        REQUIRE_EQ(fleet::parse(y3, "y3.yaml", &fc3), RAD_OK);
        REQUIRE_EQ(fc3.models.size(), (size_t)1);
        CHECK(!fc3.models[0].cfg.omni_defaults);
        CHECK(!fc3.models[0].cfg.defer_think_grammar);

        /* Repeated --no-omni-defaults / --no-defer-think-grammar deduplicate cleanly (no YAML list) */
        Argv a4({ "rad-yaml", "--model", "/m/q4.rad", "--no-omni-defaults", "--no-omni-defaults",
                  "--no-defer-think-grammar", "--no-defer-think-grammar" });
        const std::string y4 = fleet::yaml_from_args(a4.argc(), a4.argv.data());
        fleet::FleetConfig fc4;
        REQUIRE_EQ(fleet::parse(y4, "y4.yaml", &fc4), RAD_OK);
        REQUIRE_EQ(fc4.models.size(), (size_t)1);
        CHECK(!fc4.models[0].cfg.omni_defaults);
        CHECK(!fc4.models[0].cfg.defer_think_grammar);

        /* Symmetric contradictory flags in yaml_from_args() BOTH fail fleet::parse() */
        Argv a5({ "rad-yaml", "--model", "/m/q4.rad", "--omni-defaults", "true", "--no-omni-defaults" });
        fleet::FleetConfig fc5;
        CHECK_EQ(fleet::parse(fleet::yaml_from_args(a5.argc(), a5.argv.data()), "y5.yaml", &fc5), RAD_E_INVAL);

        Argv a6({ "rad-yaml", "--model", "/m/q4.rad", "--no-omni-defaults", "--omni-defaults", "true" });
        fleet::FleetConfig fc6;
        CHECK_EQ(fleet::parse(fleet::yaml_from_args(a6.argc(), a6.argv.data()), "y6.yaml", &fc6), RAD_E_INVAL);
    }
    /* YAML defaults: vs models.<id>: override precedence + refusal of no-* aliases in YAML */
    {
        const std::string y =
            "defaults:\n"
            "  omni-defaults: true\n"
            "  defer-think-grammar: false\n"
            "models:\n"
            "  stock:\n"
            "    model: /srv/secret/models/q4.rad\n"
            "    omni-defaults: false\n"
            "    defer-think-grammar: true\n";
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::parse(y, "test.yaml", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), (size_t)1);
        CHECK(!fc.models[0].cfg.omni_defaults);
        CHECK(fc.models[0].cfg.defer_think_grammar);

        /* no-omni-defaults & no-defer-think-grammar are refused in YAML (kReplaced) */
        const std::string y_bad1 =
            "models:\n"
            "  q4:\n"
            "    model: /m/q4.rad\n"
            "    no-omni-defaults: true\n";
        fleet::FleetConfig fc_bad1;
        CHECK_EQ(fleet::parse(y_bad1, "bad1.yaml", &fc_bad1), RAD_E_INVAL);

        const std::string y_bad2 =
            "models:\n"
            "  q4:\n"
            "    model: /m/q4.rad\n"
            "    no-defer-think-grammar: true\n";
        fleet::FleetConfig fc_bad2;
        CHECK_EQ(fleet::parse(y_bad2, "bad2.yaml", &fc_bad2), RAD_E_INVAL);
    }
}

/* 2. defer-think-grammar precedence & end-to-end wiring into parse_chat_request (oai.cpp). */
TEST(defer_think_grammar_precedence_and_oai_wiring) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto ctx = make_qwen4_df2_ctx();
    const auto empty_env = map_env({});

    /* Default ON -> default-on */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(c.defer_think_grammar);
        const auto* e = rd.find("defer-think-grammar");
        REQUIRE(e != nullptr);
        CHECK_EQ(e->value, std::string("on"));
        CHECK_EQ(e->base_value, std::string("on"));
        CHECK_EQ(e->source, omni::DefaultSource::DefaultOn);
    }
    /* Explicit --no-defer-think-grammar -> opt-out */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--no-defer-think-grammar" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(!c.defer_think_grammar);
        const auto* e = rd.find("defer-think-grammar");
        REQUIRE(e != nullptr);
        CHECK_EQ(e->value, std::string("off"));
        CHECK_EQ(e->source, omni::DefaultSource::OptOut);
    }
    /* Bare --defer-think-grammar -> legacy-optin-ignored */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--defer-think-grammar" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(c.defer_think_grammar);
        const auto* e = rd.find("defer-think-grammar");
        REQUIRE(e != nullptr);
        CHECK_EQ(e->value, std::string("on"));
        CHECK_EQ(e->source, omni::DefaultSource::LegacyOptinIgnored);
    }
    /* --no-omni-defaults keeps defer-think-grammar at base-default ON (consistent with RAD_OMNI_ONLY=OFF) */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(rd.master_disabled);
        CHECK(c.defer_think_grammar);
        const auto* e = rd.find("defer-think-grammar");
        REQUIRE(e != nullptr);
        CHECK_EQ(e->value, std::string("on"));
        CHECK_EQ(e->source, omni::DefaultSource::BaseDefault);

        /* Master disabled JSON check */
        const json rj = json::parse(rd.to_json());
        CHECK_EQ(rj.value("omni_policy_active", true), false);

        /* Explicit --no-defer-think-grammar still opts out when --no-omni-defaults is set */
        Config c2;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults", "--no-defer-think-grammar" }, &c2), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ctx, &c2, &rd2, empty_env);
        CHECK(!c2.defer_think_grammar);
        const auto* e2 = rd2.find("defer-think-grammar");
        REQUIRE(e2 != nullptr);
        CHECK_EQ(e2->value, std::string("off"));
        CHECK_EQ(e2->source, omni::DefaultSource::OptOut);
    }
    /* End-to-end parse_chat_request check: OaiLimits::defer_think_grammar controls allow_defer_think */
    {
        StubTok tok;
        RecordingChat chat;
        server::OaiDeps d;
        d.tok = &tok;
        d.chat = &chat;

        const std::string body =
            R"({"model":"q4","messages":[{"role":"user","content":"hi"}],)"
            R"("response_format":{"type":"json_object"}})";

        server::OaiLimits lim_on;
        lim_on.model_id = "q4";
        lim_on.max_ctx = 4096;
        lim_on.defer_think_grammar = true;
        server::OaiRequest req_on;
        server::ApiError err;
        REQUIRE_EQ(server::parse_chat_request(body, d, lim_on, &req_on, &err), RAD_OK);
        CHECK(chat.saw_allow_defer_think);
        CHECK(req_on.sp.grammar_defer_think);

        server::OaiLimits lim_off = lim_on;
        lim_off.defer_think_grammar = false;
        server::OaiRequest req_off;
        REQUIRE_EQ(server::parse_chat_request(body, d, lim_off, &req_off, &err), RAD_OK);
        CHECK(!chat.saw_allow_defer_think);
        CHECK(!req_off.sp.grammar_defer_think);
    }
}

/* 3. Qwen4 Serial MTP auto-policy (strict user-override protection, auto, DFlash2, modes). */
TEST(qwen4_serial_mtp_auto_policy_and_overrides) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto mtp_ctx = make_qwen4_mtp_ctx();
    const auto df2_ctx = make_qwen4_df2_ctx();
    const auto empty_env = map_env({});

    /* Default Qwen4 serial MTP -> auto d=2, draft-suffix=on, draft-suffix-max=6 */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, 2);
        CHECK(c.draft_suffix);
        CHECK_EQ(c.draft_suffix_max, 6);
        CHECK_EQ(rd.effective_n_spec, 2);
        REQUIRE(rd.find("num-speculative-tokens") != nullptr);
        REQUIRE(rd.find("draft-suffix") != nullptr);
        REQUIRE(rd.find("draft-suffix-max") != nullptr);
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(rd.find("draft-suffix")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(rd.find("draft-suffix-max")->source, omni::DefaultSource::AutoModel);
        /* Startup model line reflects effective depth d=2 (not stale probe d=3) */
        CHECK(rd.format_startup_block().find("drafter=serial-MTP d=2") != std::string::npos);
    }
    /* Explicit --num-speculative-tokens auto MUST still let Qwen4 serial MTP auto-policy fire */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "auto" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, 2);
        CHECK(c.draft_suffix);
        CHECK_EQ(c.draft_suffix_max, 6);
        REQUIRE(rd.find("num-speculative-tokens") != nullptr);
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);
    }
    /* --no-omni-defaults suppresses Qwen4 serial MTP auto-policy */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, -1);
        CHECK(!c.draft_suffix);
        CHECK_EQ(c.draft_suffix_max, 7);
        REQUIRE(rd.find("num-speculative-tokens") != nullptr);
        REQUIRE(rd.find("draft-suffix") != nullptr);
        REQUIRE(rd.find("draft-suffix-max") != nullptr);
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("draft-suffix")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("draft-suffix-max")->source, omni::DefaultSource::OptOut);
    }
    /* Strict user-override protection: ANY explicit drafting knob prevents mutating other fields */
    {
        /* --num-speculative-tokens 3 alone */
        Config c1;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "3" }, &c1), RAD_OK);
        omni::ResolvedDefaults rd1;
        omni::resolve_auto_defaults(mtp_ctx, &c1, &rd1, empty_env);
        CHECK_EQ(c1.n_spec, 3);
        CHECK(!c1.draft_suffix);
        CHECK_EQ(c1.draft_suffix_max, 7);
        REQUIRE(rd1.find("num-speculative-tokens") != nullptr);
        REQUIRE(rd1.find("draft-suffix") != nullptr);
        CHECK_EQ(rd1.find("num-speculative-tokens")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd1.find("draft-suffix")->source, omni::DefaultSource::BaseDefault);

        /* --draft-suffix on alone MUST NOT silently change depth from 3 to 2 or max from 7 to 6 */
        Config c2;
        REQUIRE_EQ(parse_cli({ "--draft-suffix", "on" }, &c2), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(mtp_ctx, &c2, &rd2, empty_env);
        CHECK_EQ(c2.n_spec, -1);
        CHECK(c2.draft_suffix);
        CHECK_EQ(c2.draft_suffix_max, 7);
        REQUIRE(rd2.find("draft-suffix") != nullptr);
        CHECK_EQ(rd2.find("draft-suffix")->source, omni::DefaultSource::UserOverride);

        /* --num-speculative-tokens 3 --draft-suffix on MUST NOT silently change max from 7 to 6 */
        Config c3;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "3", "--draft-suffix", "on" }, &c3), RAD_OK);
        omni::ResolvedDefaults rd3;
        omni::resolve_auto_defaults(mtp_ctx, &c3, &rd3, empty_env);
        CHECK_EQ(c3.n_spec, 3);
        CHECK(c3.draft_suffix);
        CHECK_EQ(c3.draft_suffix_max, 7);

        /* --draft-suffix-max 8 alone MUST NOT silently enable draft-suffix */
        Config c4;
        REQUIRE_EQ(parse_cli({ "--draft-suffix-max", "8" }, &c4), RAD_OK);
        omni::ResolvedDefaults rd4;
        omni::resolve_auto_defaults(mtp_ctx, &c4, &rd4, empty_env);
        CHECK_EQ(c4.n_spec, -1);
        CHECK(!c4.draft_suffix);
        CHECK_EQ(c4.draft_suffix_max, 8);

        /* Other drafting/speculation knobs MUST ALSO block Qwen4 serial MTP auto-mutation */
        for (const auto& [k, v] : std::vector<std::pair<const char*, const char*>>{
                 { "--spec-online-estimator", "on" },
                 { "--draft-hybrid", "on" },
                 { "--spec-verify-budget", "32" },
                 { "--draft-depth-max", "4" },
                 { "--dspark-walk", "on" },
             }) {
            Config cx;
            REQUIRE_EQ(parse_cli({ k, v }, &cx), RAD_OK);
            omni::ResolvedDefaults rdx;
            omni::resolve_auto_defaults(mtp_ctx, &cx, &rdx, empty_env);
            CHECK_EQ(cx.n_spec, -1);
            CHECK(!cx.draft_suffix);
            CHECK_EQ(cx.draft_suffix_max, 7);
        }

        /* Placement-only --draft-expert-placement host DOES still allow Qwen4 serial MTP auto-policy */
        Config c_place;
        REQUIRE_EQ(parse_cli({ "--draft-expert-placement", "host" }, &c_place), RAD_OK);
        omni::ResolvedDefaults rd_place;
        omni::resolve_auto_defaults(mtp_ctx, &c_place, &rd_place, empty_env);
        CHECK_EQ(c_place.n_spec, 2);
        CHECK(c_place.draft_suffix);
        CHECK_EQ(c_place.draft_suffix_max, 6);
    }
    /* Explicit --num-speculative-tokens 0 and --draft-suffix off -> opt-out */
    {
        Config c0;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "0" }, &c0), RAD_OK);
        omni::ResolvedDefaults rd0;
        omni::resolve_auto_defaults(mtp_ctx, &c0, &rd0, empty_env);
        CHECK_EQ(c0.n_spec, 0);
        CHECK(!c0.draft_suffix);
        REQUIRE(rd0.find("num-speculative-tokens") != nullptr);
        CHECK_EQ(rd0.find("num-speculative-tokens")->source, omni::DefaultSource::OptOut);

        Config cs;
        REQUIRE_EQ(parse_cli({ "--draft-suffix", "off" }, &cs), RAD_OK);
        omni::ResolvedDefaults rds;
        omni::resolve_auto_defaults(mtp_ctx, &cs, &rds, empty_env);
        CHECK_EQ(cs.n_spec, -1);
        CHECK(!cs.draft_suffix);
        REQUIRE(rds.find("draft-suffix") != nullptr);
        CHECK_EQ(rds.find("draft-suffix")->source, omni::DefaultSource::OptOut);
    }
    /* Exact legacy bundle --num-speculative-tokens 2 --draft-suffix on --draft-suffix-max 6 -> legacy-optin-ignored */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "2", "--draft-suffix", "on",
                               "--draft-suffix-max", "6" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, 2);
        CHECK(c.draft_suffix);
        CHECK_EQ(c.draft_suffix_max, 6);
        REQUIRE(rd.find("num-speculative-tokens") != nullptr);
        REQUIRE(rd.find("draft-suffix") != nullptr);
        REQUIRE(rd.find("draft-suffix-max") != nullptr);
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd.find("draft-suffix")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd.find("draft-suffix-max")->source, omni::DefaultSource::LegacyOptinIgnored);
    }
    /* With DFlash2: Qwen4 serial MTP rule (draft-suffix) MUST NOT fire; Wave-2 DFlash2 rule
     * promotes d=7 adaptive + draft-coupling=on + draft-depth-load=off + kv-cache-dtype=i8! */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(df2_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, 7);
        CHECK(!c.draft_suffix);
        CHECK(c.draft_depth_adaptive);
        CHECK(c.draft_coupling);
        CHECK(!c.draft_depth_load);
        CHECK_EQ(c.kv_cache_dtype, std::string("i8"));
        CHECK(rd.find("draft-suffix") == nullptr);
        REQUIRE(rd.find("num-speculative-tokens") != nullptr);
        CHECK_EQ(rd.find("num-speculative-tokens")->value, std::string("7"));
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);
        REQUIRE(rd.find("draft-depth") != nullptr);
        CHECK_EQ(rd.find("draft-depth")->value, std::string("adaptive"));
        CHECK_EQ(rd.find("draft-depth")->source, omni::DefaultSource::AutoModel);
        REQUIRE(rd.find("draft-depth-load") != nullptr);
        CHECK_EQ(rd.find("draft-depth-load")->value, std::string("off"));
        REQUIRE(rd.find("spec-verify-budget") != nullptr);
        CHECK_EQ(rd.find("spec-verify-budget")->value, std::string("0"));
    }
    /* Deterministic, KLD, calib, tree_pays, and cvec-capture (n_spec == 0) MUST NOT fire */
    {
        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(mtp_ctx, &c_det, &rd_det, empty_env);
        CHECK_EQ(c_det.n_spec, -1);
        CHECK(!c_det.draft_suffix);

        Config c_kld;
        REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl",
                               "--num-speculative-tokens", "auto" }, &c_kld), RAD_OK);
        omni::ResolvedDefaults rd_kld;
        omni::resolve_auto_defaults(mtp_ctx, &c_kld, &rd_kld, empty_env);
        CHECK(!c_kld.draft_suffix);
        CHECK_EQ(rd_kld.effective_n_spec, 0);
        REQUIRE(rd_kld.find("num-speculative-tokens") != nullptr);
        CHECK_EQ(rd_kld.find("num-speculative-tokens")->value, std::string("0"));
        CHECK_EQ(rd_kld.find("num-speculative-tokens")->source, omni::DefaultSource::BaseDefault);

        /* --no-omni-defaults --deterministic reports BaseDefault (not OptOut) for draft-suffix */
        Config c_nodet;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults", "--deterministic" }, &c_nodet), RAD_OK);
        omni::ResolvedDefaults rd_nodet;
        omni::resolve_auto_defaults(mtp_ctx, &c_nodet, &rd_nodet, empty_env);
        REQUIRE(rd_nodet.find("draft-suffix") != nullptr);
        CHECK_EQ(rd_nodet.find("draft-suffix")->source, omni::DefaultSource::BaseDefault);

        Config c_cal;
        REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
        omni::ResolvedDefaults rd_cal;
        omni::resolve_auto_defaults(mtp_ctx, &c_cal, &rd_cal, empty_env);
        CHECK(!c_cal.draft_suffix);

        auto tree_ctx = mtp_ctx;
        tree_ctx.probe.tree_pays = 1;
        Config c_tree;
        REQUIRE_EQ(parse_cli({}, &c_tree), RAD_OK);
        omni::ResolvedDefaults rd_tree;
        omni::resolve_auto_defaults(tree_ctx, &c_tree, &rd_tree, empty_env);
        CHECK_EQ(c_tree.n_spec, -1);
        CHECK(!c_tree.draft_suffix);

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        c_cap.n_spec = 0;  /* simulates cvec capture / generator pre-pass forcing n_spec=0 */
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(mtp_ctx, &c_cap, &rd_cap, empty_env);
        CHECK_EQ(c_cap.n_spec, 0);
        CHECK(!c_cap.draft_suffix);
    }
}

/* 4. Exact consumer-matched env reflection, HC probe names, backend gating, & No-Lossy-Defaults. */
TEST(lossless_env_reflection_hw_gates_and_no_lossy_defaults) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto df2_ctx = make_qwen4_df2_ctx();

    /* Verify .rad/.omni canonical HC weight probe name is first */
    {
        const auto& names = omni::hc_probe_weight_names();
        REQUIRE(!names.empty());
        CHECK_EQ(std::string(names[0]), std::string("blk.0.attn_hc_down.weight"));
    }

    /* Default unset env on BF16-HC RDNA4 qwen4exp DFlash2: Wave-2 promotes verified-i8 KV
     * and d=7 adaptive (which enables draft_coupling -> spechub-chain=on on AQL). All unverified
     * lossy guardrails remain strictly OFF! On --draft-depth fixed, spechub-chain stays absent. */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(df2_ctx, &c, &rd, map_env({}));

        REQUIRE(rd.find("df2-act-q") != nullptr);
        CHECK_EQ(rd.find("df2-act-q")->value, std::string("on"));
        CHECK_EQ(rd.find("df2-act-q")->source, omni::DefaultSource::DefaultOn);
        /* Wave-2 Qwen4 DFlash2 auto-enables draft-coupling -> spechub-chain is active on AQL */
        REQUIRE(rd.find("spechub-chain") != nullptr);
        CHECK_EQ(rd.find("spechub-chain")->value, std::string("on"));
        CHECK_EQ(rd.find("spechub-chain")->source, omni::DefaultSource::DefaultOn);
        REQUIRE(rd.find("aql-chain") != nullptr);
        CHECK_EQ(rd.find("aql-chain")->value, std::string("on"));
        CHECK_EQ(rd.find("aql-chain")->source, omni::DefaultSource::AutoHw);
        REQUIRE(rd.find("hc-ta24") != nullptr);
        CHECK_EQ(rd.find("hc-ta24")->value, std::string("off"));
        CHECK_EQ(rd.find("hc-ta24")->source, omni::DefaultSource::AutoModel);
        /* hc-wread does NOT run on BF16 HC without RADIANCE_HC_QUANT_E4M3=1 */
        CHECK(rd.find("hc-wread") == nullptr);
        REQUIRE(rd.find("df2-repl") != nullptr);
        CHECK_EQ(rd.find("df2-repl")->value, std::string("off"));
        CHECK_EQ(rd.find("df2-repl")->source, omni::DefaultSource::AutoHw);

        /* Verified-i8 KV promoted on qwen4exp; unverified lossy guardrails remain strictly OFF */
        REQUIRE(rd.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("kv-cache-dtype")->value, std::string("i8"));
        CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::AutoModel);
        REQUIRE(rd.find("state-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("state-cache-dtype")->value, std::string("f32"));
        REQUIRE(rd.find("hc-quant-e4m3") != nullptr);
        CHECK_EQ(rd.find("hc-quant-e4m3")->value, std::string("off"));
        REQUIRE(rd.find("tp-wire") != nullptr);
        CHECK_EQ(rd.find("tp-wire")->value, std::string("exact"));
        REQUIRE(rd.find("multilingual-guard") != nullptr);
        CHECK_EQ(rd.find("multilingual-guard")->value, std::string("off"));
        REQUIRE(rd.find("spec-online-estimator") != nullptr);
        CHECK_EQ(rd.find("spec-online-estimator")->value, std::string("off"));
        REQUIRE(rd.find("draft-depth-load") != nullptr);
        CHECK_EQ(rd.find("draft-depth-load")->value, std::string("off"));

        /* With --draft-depth fixed, draft-coupling stays off so spechub-chain stays absent */
        Config c_fix;
        REQUIRE_EQ(parse_cli({ "--draft-depth", "fixed" }, &c_fix), RAD_OK);
        omni::ResolvedDefaults rd_fix;
        omni::resolve_auto_defaults(df2_ctx, &c_fix, &rd_fix, map_env({}));
        CHECK(!c_fix.draft_coupling);
        CHECK(rd_fix.find("spechub-chain") == nullptr);
    }

    /* spechub-chain active ONLY with --draft-coupling on + active speculation + AQL chaining */
    {
        Config c_coup;
        REQUIRE_EQ(parse_cli({ "--draft-coupling", "on" }, &c_coup), RAD_OK);
        omni::ResolvedDefaults rd_coup;
        omni::resolve_auto_defaults(df2_ctx, &c_coup, &rd_coup, map_env({}));
        REQUIRE(rd_coup.find("spechub-chain") != nullptr);
        CHECK_EQ(rd_coup.find("spechub-chain")->value, std::string("on"));
        CHECK_EQ(rd_coup.find("spechub-chain")->source, omni::DefaultSource::DefaultOn);

        /* Inactive when AQL chaining is disabled */
        omni::ResolvedDefaults rd_nochain;
        omni::resolve_auto_defaults(df2_ctx, &c_coup, &rd_nochain, map_env({
            { "RADIANCE_AQL_CHAIN", "0" },
        }));
        CHECK(rd_nochain.find("spechub-chain") == nullptr);

        /* Inactive when speculation is disabled (--num-speculative-tokens 0) or ngram overrides */
        Config c_nospec;
        REQUIRE_EQ(parse_cli({ "--draft-coupling", "on", "--num-speculative-tokens", "0" }, &c_nospec), RAD_OK);
        omni::ResolvedDefaults rd_nospec;
        omni::resolve_auto_defaults(df2_ctx, &c_nospec, &rd_nospec, map_env({}));
        CHECK(rd_nospec.find("spechub-chain") == nullptr);
        CHECK(rd_nospec.find("df2-act-q") == nullptr);
        CHECK(rd_nospec.find("df2-repl") == nullptr);

        Config c_ngram;
        REQUIRE_EQ(parse_cli({ "--spec-ngram", "4" }, &c_ngram), RAD_OK);
        omni::ResolvedDefaults rd_ngram;
        omni::resolve_auto_defaults(df2_ctx, &c_ngram, &rd_ngram, map_env({}));
        CHECK(rd_ngram.find("df2-act-q") == nullptr);
        CHECK(rd_ngram.find("df2-repl") == nullptr);

        /* Inactive on a drafterless model even if --draft-coupling on --num-speculative-tokens 2 */
        auto nodraft_ctx = df2_ctx;
        nodraft_ctx.has_dflash2       = false;
        nodraft_ctx.probe.draft_depth = 0;
        Config c_nodraft;
        REQUIRE_EQ(parse_cli({ "--draft-coupling", "on", "--num-speculative-tokens", "2" }, &c_nodraft), RAD_OK);
        omni::ResolvedDefaults rd_nodraft;
        omni::resolve_auto_defaults(nodraft_ctx, &c_nodraft, &rd_nodraft, map_env({}));
        CHECK(rd_nodraft.find("spechub-chain") == nullptr);
    }

    /* Exact kernel env parsing parity for non-"0"/"1" values & logical-AND WREAD+WRITE_READ */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--draft-coupling", "on" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        const auto env = map_env({
            { "RADIANCE_DF2_ACT_Q", "off" },       /* kernel checks exact "0" -> stays ON */
            { "RADIANCE_SPECHUB_CHAIN", "false" }, /* kernel checks exact "0" -> stays ON */
            { "RADIANCE_TIER_THROTTLE", "on" },    /* atoi("on") == 0 -> OFF! */
            { "RADIANCE_HC_TA24", "off" },         /* non-"0" non-empty forces ON! */
            { "RADIANCE_HC_QUANT_E4M3", "true" },  /* kernel checks exact "1" -> stays OFF */
            { "RADIANCE_DF2_REPL", "true" },       /* kernel checks exact "1" -> stays OFF */
        });
        omni::resolve_auto_defaults(df2_ctx, &c, &rd, env);

        REQUIRE(rd.find("df2-act-q") != nullptr);
        CHECK_EQ(rd.find("df2-act-q")->value, std::string("on"));
        REQUIRE(rd.find("spechub-chain") != nullptr);
        CHECK_EQ(rd.find("spechub-chain")->value, std::string("on"));
        REQUIRE(rd.find("tier-throttle") != nullptr);
        CHECK_EQ(rd.find("tier-throttle")->value, std::string("off"));
        CHECK_EQ(rd.find("tier-throttle")->source, omni::DefaultSource::OptOut);
        REQUIRE(rd.find("hc-ta24") != nullptr);
        CHECK_EQ(rd.find("hc-ta24")->value, std::string("on"));
        CHECK_EQ(rd.find("hc-ta24")->source, omni::DefaultSource::UserOverride);
        REQUIRE(rd.find("hc-quant-e4m3") != nullptr);
        CHECK_EQ(rd.find("hc-quant-e4m3")->value, std::string("off"));
        REQUIRE(rd.find("df2-repl") != nullptr);
        CHECK_EQ(rd.find("df2-repl")->value, std::string("off"));

        /* Empty string "" on RADIANCE_TIER_THROTTLE -> atoi("") == 0 -> OFF */
        omni::ResolvedDefaults rd_empty;
        omni::resolve_auto_defaults(df2_ctx, &c, &rd_empty, map_env({ { "RADIANCE_TIER_THROTTLE", "" } }));
        REQUIRE(rd_empty.find("tier-throttle") != nullptr);
        CHECK_EQ(rd_empty.find("tier-throttle")->value, std::string("off"));

        /* E4M3 HC: hc-wread IS active on TP=1 (non-AR path), and RADIANCE_HC_WREAD=1 +
         * RADIANCE_HC_WRITE_READ=0 disables it; PREEMPTED by ar_hc_write at TP=2 and exact TP=4! */
        auto e4m3_tp1 = df2_ctx;
        e4m3_tp1.tp       = 1;
        e4m3_tp1.hc_dtype = omni::HcDtype::E4m3;
        omni::ResolvedDefaults rd_e4m3_on;
        omni::resolve_auto_defaults(e4m3_tp1, &c, &rd_e4m3_on, map_env({}));
        REQUIRE(rd_e4m3_on.find("hc-wread") != nullptr);
        CHECK_EQ(rd_e4m3_on.find("hc-wread")->value, std::string("on"));
        CHECK_EQ(rd_e4m3_on.find("hc-wread")->source, omni::DefaultSource::DefaultOn);

        omni::ResolvedDefaults rd_e4m3_off;
        omni::resolve_auto_defaults(e4m3_tp1, &c, &rd_e4m3_off, map_env({
            { "RADIANCE_HC_WREAD", "1" },
            { "RADIANCE_HC_WRITE_READ", "0" },
        }));
        REQUIRE(rd_e4m3_off.find("hc-wread") != nullptr);
        CHECK_EQ(rd_e4m3_off.find("hc-wread")->value, std::string("off"));
        CHECK_EQ(rd_e4m3_off.find("hc-wread")->source, omni::DefaultSource::OptOut);

        /* TP=2: ar_hc_write unconditionally preempts hc_write_read (absent unset, off if env set) */
        auto e4m3_tp2 = e4m3_tp1;
        e4m3_tp2.tp = 2;
        omni::ResolvedDefaults rd_tp2_unset, rd_tp2_env;
        omni::resolve_auto_defaults(e4m3_tp2, &c, &rd_tp2_unset, map_env({}));
        CHECK(rd_tp2_unset.find("hc-wread") == nullptr);
        omni::resolve_auto_defaults(e4m3_tp2, &c, &rd_tp2_env, map_env({ { "RADIANCE_HC_WREAD", "1" } }));
        REQUIRE(rd_tp2_env.find("hc-wread") != nullptr);
        CHECK_EQ(rd_tp2_env.find("hc-wread")->value, std::string("off"));
        CHECK_EQ(rd_tp2_env.find("hc-wread")->base_value, std::string("off"));

        /* TP=4 exact: ar_hc_write_4rank preempts hc_write_read; TP=4 wht6 does NOT preempt */
        auto e4m3_tp4 = e4m3_tp1;
        e4m3_tp4.tp = 4;
        omni::ResolvedDefaults rd_tp4_exact;
        omni::resolve_auto_defaults(e4m3_tp4, &c, &rd_tp4_exact, map_env({}));
        CHECK(rd_tp4_exact.find("hc-wread") == nullptr);
        Config c_wht6;
        REQUIRE_EQ(parse_cli({ "--tp-wire", "wht6" }, &c_wht6), RAD_OK);
        omni::ResolvedDefaults rd_tp4_wht6;
        omni::resolve_auto_defaults(e4m3_tp4, &c_wht6, &rd_tp4_wht6, map_env({}));
        REQUIRE(rd_tp4_wht6.find("hc-wread") != nullptr);
        CHECK_EQ(rd_tp4_wht6.find("hc-wread")->value, std::string("on"));

        /* Calibration mode disables wfuse even on TP=1 E4M3 HC */
        Config c_cal;
        REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
        omni::ResolvedDefaults rd_tp1_cal;
        omni::resolve_auto_defaults(e4m3_tp1, &c_cal, &rd_tp1_cal, map_env({}));
        CHECK(rd_tp1_cal.find("hc-wread") == nullptr);

        /* HcDtype::Unknown -> never falsely classified as E4M3 or BF16 */
        auto unk_ctx = df2_ctx;
        unk_ctx.hc_dtype = omni::HcDtype::Unknown;
        omni::ResolvedDefaults rd_unk;
        omni::resolve_auto_defaults(unk_ctx, &c, &rd_unk, map_env({}));
        CHECK(rd_unk.find("hc-ta24") == nullptr);
        CHECK(rd_unk.find("hc-wread") == nullptr);
        CHECK(rd_unk.format_startup_block().find("e4m3-hc") == std::string::npos);
    }

    /* Non-AQL backend ("hip" or "cuda") does NOT falsely claim AQL/RDNA4/spechub features ON */
    {
        auto cuda_ctx = make_qwen4_df2_ctx();
        cuda_ctx.gpu_arch           = "sm_120";
        cuda_ctx.device_backend     = "cuda";
        cuda_ctx.has_dflash2_act_i8 = false;
        cuda_ctx.has_hc_wread_kernel = false;
        cuda_ctx.has_spechub_device = false;
        cuda_ctx.has_moe_iqr_kernel = false;

        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(cuda_ctx, &c, &rd, map_env({}));
        REQUIRE(rd.find("aql-chain") != nullptr);
        CHECK_EQ(rd.find("aql-chain")->value, std::string("off"));
        CHECK(rd.find("aql-host-epoch") == nullptr);
        CHECK(rd.find("spechub-chain") == nullptr);
        CHECK(rd.find("moe-iqr-rtb2") == nullptr);
        CHECK(rd.find("df2-act-q") == nullptr);
        CHECK(rd.find("hc-ta24") == nullptr);
        CHECK(rd.find("hc-wread") == nullptr);

        /* Exported env vars on ineligible hardware/backend/model MUST NEVER report "on"! */
        auto inelig = cuda_ctx;
        inelig.tp                  = 1;
        inelig.p2p_ok              = true;  /* TP=1 MUST force p2p_ok=false! */
        inelig.has_dflash2         = false;
        inelig.has_hc              = false;
        inelig.hc_dtype            = omni::HcDtype::Unknown;
        omni::ResolvedDefaults rd_env;
        omni::resolve_auto_defaults(inelig, &c, &rd_env, map_env({
            { "RADIANCE_AQL_HOST_EPOCH", "1" },
            { "RADIANCE_SPECHUB_CHAIN", "1" },
            { "RADIANCE_MOE_IQR_RTB2", "1" },
            { "RADIANCE_DF2_ACT_Q", "1" },
            { "RADIANCE_DF2_REPL", "1" },
            { "RADIANCE_HC_TA24", "1" },
            { "RADIANCE_HC_QUANT_E4M3", "1" },
        }));
        CHECK(!rd_env.ctx.p2p_ok);
        CHECK(rd_env.format_startup_block().find("P2P=off") != std::string::npos);
        for (const char* k : { "aql-host-epoch", "spechub-chain", "moe-iqr-rtb2",
                               "df2-act-q", "df2-repl", "hc-ta24", "hc-quant-e4m3" }) {
            REQUIRE(rd_env.find(k) != nullptr);
            CHECK_EQ(rd_env.find(k)->value, std::string("off"));
            CHECK_EQ(rd_env.find(k)->base_value, std::string("off"));
        }

        /* Dense / non-IQR MoE on RDNA4+AQL: moe-iqr-rtb2 stays absent (or off if env set) */
        auto non_iqr = df2_ctx;
        non_iqr.has_moe_iqr_kernel = false;
        omni::ResolvedDefaults rd_noiqr;
        omni::resolve_auto_defaults(non_iqr, &c, &rd_noiqr, map_env({}));
        CHECK(rd_noiqr.find("moe-iqr-rtb2") == nullptr);
    }

    /* .omni container with embedded default HATS & --control-vector-slots interaction */
    {
        auto omni_ctx = make_qwen4_df2_ctx();
        omni_ctx.is_omni_container     = true;
        omni_ctx.container_kind        = "omni";
        omni_ctx.omni_has_default_hats = true;

        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(omni_ctx, &c, &rd, map_env({}));
        REQUIRE(rd.find("control-vector") != nullptr);
        CHECK_EQ(rd.find("control-vector")->value, std::string("on"));
        CHECK_EQ(rd.find("control-vector")->source, omni::DefaultSource::AutoModel);

        /* --control-vector-slots 4 sets control_vector="off" without control_vector_given:
         * resolver must agree with engine_bringup and report off [user-override]! */
        Config c_slots;
        REQUIRE_EQ(parse_cli({ "--control-vector-slots", "4" }, &c_slots), RAD_OK);
        omni::ResolvedDefaults rd_slots;
        omni::resolve_auto_defaults(omni_ctx, &c_slots, &rd_slots, map_env({}));
        REQUIRE(rd_slots.find("control-vector") != nullptr);
        CHECK_EQ(rd_slots.find("control-vector")->value, std::string("off"));
        CHECK_EQ(rd_slots.find("control-vector")->source, omni::DefaultSource::UserOverride);
        CHECK(!rd_slots.find("control-vector")->changed_from_base);

        Config c_off;
        REQUIRE_EQ(parse_cli({ "--control-vector", "disabled" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(omni_ctx, &c_off, &rd_off, map_env({}));
        REQUIRE(rd_off.find("control-vector") != nullptr);
        CHECK_EQ(rd_off.find("control-vector")->value, std::string("disabled"));
        CHECK_EQ(rd_off.find("control-vector")->source, omni::DefaultSource::OptOut);
    }
}

/* 5. Post-vram_budget_resolve read-only VRAM advisory threshold (< 32K AND < max_ctx). */
TEST(vram_advisory_threshold_and_readonly_non_mutation) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    /* Use an untested model (gemma4 -> safe bf16) for bf16 VRAM advisory tests. */
    auto ctx = make_qwen4_df2_ctx();
    ctx.model_arch  = "gemma4";
    ctx.has_dflash2 = false;

    /* Shortfall: 16384 < 32768 AND < 131072 -> advisory emitted, kv_cache_dtype stays bf16 */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, map_env({}));
        CHECK(omni::evaluate_kv_vram_advisory(c, 16384, 131072, &rd));
        CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));  /* strictly non-mutating! */
        REQUIRE_EQ(rd.advisories.size(), (size_t)1);
        CHECK_EQ(rd.advisories[0].key, std::string("kv-cache-dtype"));
        CHECK(rd.advisories[0].message.find("--kv-cache-dtype i8") != std::string::npos);

        /* Second call is idempotent (no duplicate advisory) */
        CHECK(!omni::evaluate_kv_vram_advisory(c, 16384, 131072, &rd));
        CHECK_EQ(rd.advisories.size(), (size_t)1);

        const std::string block = rd.format_startup_block();
        CHECK(block.find("[omni-defaults]   ADVISORY : kv-cache-dtype:") != std::string::npos);
    }
    /* No shortfall: full max_ctx already fits (e.g. max-model-len 8192 or 16384) -> NO advisory! */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, map_env({}));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 8192, 8192, &rd));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 16384, 8192, &rd));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 16384, 16384, &rd));
        CHECK(rd.advisories.empty());
    }
    /* Boundary: 32767 < 131072 fires; 32768 does NOT fire */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd1, rd2;
        omni::resolve_auto_defaults(ctx, &c, &rd1, map_env({}));
        omni::resolve_auto_defaults(ctx, &c, &rd2, map_env({}));
        CHECK(omni::evaluate_kv_vram_advisory(c, 32767, 131072, &rd1));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 32768, 131072, &rd2));
        CHECK(rd2.advisories.empty());
    }
    /* Verified-i8 model (qwen4exp already promoted to i8), KV-sensitive Inkling-2 (pinned bf16),
     * explicit i8, or --no-omni-defaults -> NO redundant/unsafe i8 advisory! */
    {
        const auto q4_ctx = make_qwen4_df2_ctx();
        Config c_q4;
        REQUIRE_EQ(parse_cli({}, &c_q4), RAD_OK);
        omni::ResolvedDefaults rd_q4;
        omni::resolve_auto_defaults(q4_ctx, &c_q4, &rd_q4, map_env({}));
        CHECK_EQ(c_q4.kv_cache_dtype, std::string("i8"));
        CHECK(!omni::evaluate_kv_vram_advisory(c_q4, 16384, 131072, &rd_q4));
        CHECK(rd_q4.advisories.empty());

        auto ink_ctx = ctx;
        ink_ctx.model_arch = "inkling2";
        Config c_ink;
        REQUIRE_EQ(parse_cli({}, &c_ink), RAD_OK);
        omni::ResolvedDefaults rd_ink;
        omni::resolve_auto_defaults(ink_ctx, &c_ink, &rd_ink, map_env({}));
        CHECK_EQ(c_ink.kv_cache_dtype, std::string("bf16"));
        CHECK(!omni::evaluate_kv_vram_advisory(c_ink, 16384, 131072, &rd_ink));
        CHECK(rd_ink.advisories.empty());

        /* Verified-i8 explicit bf16 opt-out AND deterministic/KLD/calib/capture modes -> NO advisory! */
        Config c_q4_optout;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "bf16" }, &c_q4_optout), RAD_OK);
        omni::ResolvedDefaults rd_q4_optout;
        omni::resolve_auto_defaults(q4_ctx, &c_q4_optout, &rd_q4_optout, map_env({}));
        CHECK(!omni::evaluate_kv_vram_advisory(c_q4_optout, 16384, 131072, &rd_q4_optout));
        CHECK(rd_q4_optout.advisories.empty());

        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(ctx, &c_det, &rd_det, map_env({}));
        CHECK(!omni::evaluate_kv_vram_advisory(c_det, 16384, 131072, &rd_det));
        CHECK(rd_det.advisories.empty());

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(ctx, &c_cap, &rd_cap,
                                    map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/c.bin" } }));
        CHECK(!omni::evaluate_kv_vram_advisory(c_cap, 16384, 131072, &rd_cap));
        CHECK(rd_cap.advisories.empty());

        Config c;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i8" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, map_env({}));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 16384, 131072, &rd));
        CHECK(rd.advisories.empty());

        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx, &c_off, &rd_off, map_env({}));
        CHECK(!omni::evaluate_kv_vram_advisory(c_off, 16384, 131072, &rd_off));
        CHECK(rd_off.advisories.empty());
    }
}

/* 6. /server_info["resolved_defaults"] JSON schema & zero host filesystem path leak. */
TEST(server_info_resolved_defaults_json_and_zero_path_leak) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();

    Config c;
    REQUIRE_EQ(parse_cli({
        "--multilingual-guard", "/srv/secret/guards/qwen4_guard.bin",
        "--checkpoint-dir", "/srv/secret/ckpts",
        "--expert-stats", "/srv/secret/xstats.json",
    }, &c), RAD_OK);

    auto ctx = make_qwen4_mtp_ctx();
    ctx.container_kind       = "/srv/secret/models/qwen4-test.rad";
    ctx.model_name           = "/srv/secret/models/qwen4-test.rad";
    ctx.file_sampling_origin = "/srv/secret/models/qwen4.generation.json";

    omni::ResolvedDefaults rd;
    omni::resolve_auto_defaults(ctx, &c, &rd, map_env({}));
    /* qwen4exp promotes i8 KV -> no redundant i8 advisory! */
    CHECK_EQ(c.kv_cache_dtype, std::string("i8"));
    CHECK(!omni::evaluate_kv_vram_advisory(c, 20480, 131072, &rd));

    const std::string rd_json_str = rd.to_json();
    for (const char* forbidden : { "/srv/", "/secret/", "/guards/", "/ckpts", "xstats.json",
                                   "qwen4_guard.bin", "qwen4-test.rad", "qwen4.generation.json" }) {
        CHECK(rd_json_str.find(forbidden) == std::string::npos);
        CHECK(rd.format_startup_block().find(forbidden) == std::string::npos);
    }

    StubSched sched;
    StubTok tok;
    server::Deps d;
    d.sched = &sched;
    d.tok   = &tok;

    server::ServerOptions o;
    o.model_id                  = "qwen4-mtp";
    o.model_path                = "/srv/secret/models/qwen4-test.rad";
    o.dashboard_readonly_remote = true;
    o.engine_info               = R"({"container":"/srv/secret/models/qwen4-test.rad","checkpoint_dir":"/srv/secret/ckpts"})";
    o.resolved_defaults_json    = rd_json_str;

    server::Server srv(d, o);
    server::HttpRequest q;
    q.method   = "GET";
    q.path     = "/server_info";
    q.raw_peer = "192.168.1.50:51234";
    q.peer     = "192.168.1.50:51234";
    q.headers["Host"] = "192.168.1.10:8000";

    const server::HttpResponse resp = srv.router().dispatch(q);
    REQUIRE_EQ(resp.status, 200);
    CHECK(resp.body.find("/srv/secret") == std::string::npos);

    const json body = json::parse(resp.body);
    REQUIRE(body.contains("resolved_defaults"));
    const json& rj = body["resolved_defaults"];
    CHECK_EQ(rj.value("omni_policy_active", false), true);
    CHECK_EQ(rj.value("master_opt_out", ""), std::string("--no-omni-defaults"));
    REQUIRE(rj.contains("context"));
    CHECK_EQ(rj["context"].value("gpu_arch", ""), std::string("gfx1201"));
    CHECK_EQ(rj["context"].value("model_arch", ""), std::string("qwen4exp"));
    CHECK_EQ(rj["context"].value("container_kind", ""), std::string("unknown"));

    REQUIRE(rj.contains("model_profile"));
    const json& mp = rj["model_profile"];
    CHECK_EQ(mp.value("matched", false), true);
    CHECK_EQ(mp.value("id", ""), std::string("qwen4-35b-a3b"));
    CHECK_EQ(mp.value("kv_test_status", ""), std::string("verified-i8"));
    CHECK_EQ(mp.value("kv_cache_dtype", ""), std::string("i8"));
    REQUIRE(mp.contains("sampling_defaults"));
    CHECK_NEAR(mp["sampling_defaults"].value("temperature", -1.0), 0.6, 1e-6);
    CHECK_NEAR(mp["sampling_defaults"].value("top_p", -1.0), 0.95, 1e-5);
    CHECK_EQ(mp["sampling_defaults"].value("top_k", -1), 20);

    REQUIRE(rj.contains("settings"));
    const json& s = rj["settings"];
    REQUIRE(s.contains("defer-think-grammar"));
    CHECK_EQ(s["defer-think-grammar"].value("value", ""), std::string("on"));
    CHECK_EQ(s["defer-think-grammar"].value("source", ""), std::string("default-on"));
    CHECK_EQ(s["defer-think-grammar"].value("opt_out", ""), std::string("--no-defer-think-grammar"));

    REQUIRE(s.contains("kv-cache-dtype"));
    CHECK_EQ(s["kv-cache-dtype"].value("value", ""), std::string("i8"));
    CHECK_EQ(s["kv-cache-dtype"].value("source", ""), std::string("auto-model"));
    CHECK_EQ(s["kv-cache-dtype"].value("opt_out", ""), std::string("--kv-cache-dtype bf16"));

    REQUIRE(s.contains("draft-suffix"));
    CHECK_EQ(s["draft-suffix"].value("value", ""), std::string("on"));
    CHECK_EQ(s["draft-suffix"].value("source", ""), std::string("auto-model"));

    REQUIRE(s.contains("multilingual-guard"));
    CHECK_EQ(s["multilingual-guard"].value("value", ""), std::string("on"));
    CHECK_EQ(s["multilingual-guard"].value("source", ""), std::string("user-override"));

    REQUIRE(rj.contains("advisories"));
    CHECK(rj["advisories"].empty());
}

TEST(phase4e_lossless_and_bucket_d_optin_reflection) {
    /* 1. RDNA4 + AQL + qwen4exp + BF16-HC + DFlash2 at TP=1: all 6 Phase 4e defaults ON,
     *    bf16-hc-wread = "rows>8", and all 3 Bucket D opt-ins strictly OFF by default. */
    {
        Config cfg;
        CHECK_EQ(parse_cli({}, &cfg), RAD_OK);
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.tp                    = 1;
        ctx.n_cards               = 1;
        ctx.p2p_ok                = false;
        ctx.hc_dtype              = omni::HcDtype::Bf16;
        ctx.has_hc_wread_kernel   = true;
        ctx.has_gemm_multi_kernel = true;
        ctx.has_dflash_conv_fused = true;
        ctx.has_qsa_fused_tail    = true;
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &cfg, &rd, map_env({}));

        REQUIRE(rd.find("bf16-hc-mode") != nullptr);
        CHECK_EQ(rd.find("bf16-hc-mode")->value, std::string("wmma"));
        CHECK_EQ(rd.find("bf16-hc-mode")->source, omni::DefaultSource::DefaultOn);

        REQUIRE(rd.find("bf16-hc-wread") != nullptr);
        CHECK_EQ(rd.find("bf16-hc-wread")->value, std::string("rows>8"));
        CHECK_EQ(rd.find("bf16-hc-wread")->source, omni::DefaultSource::DefaultOn);

        REQUIRE(rd.find("gemm-multi") != nullptr);
        CHECK_EQ(rd.find("gemm-multi")->value, std::string("on"));
        REQUIRE(rd.find("dflash-conv-fused") != nullptr);
        CHECK_EQ(rd.find("dflash-conv-fused")->value, std::string("on"));
        REQUIRE(rd.find("tail-identity") != nullptr);
        CHECK_EQ(rd.find("tail-identity")->value, std::string("on"));
        REQUIRE(rd.find("qsa-fused-tail") != nullptr);
        CHECK_EQ(rd.find("qsa-fused-tail")->value, std::string("on"));

        /* Bucket D opt-ins stay strictly OFF by default */
        REQUIRE(rd.find("cognitive-softshield") != nullptr);
        CHECK_EQ(rd.find("cognitive-softshield")->value, std::string("off"));
        CHECK_EQ(rd.find("cognitive-softshield")->source, omni::DefaultSource::BaseDefault);
        REQUIRE(rd.find("loop-breaker") != nullptr);
        CHECK_EQ(rd.find("loop-breaker")->value, std::string("off"));
        CHECK_EQ(rd.find("loop-breaker")->source, omni::DefaultSource::BaseDefault);
        REQUIRE(rd.find("grammar-jump-forward") != nullptr);
        CHECK_EQ(rd.find("grammar-jump-forward")->value, std::string("off"));
        CHECK_EQ(rd.find("grammar-jump-forward")->source, omni::DefaultSource::BaseDefault);
    }

    /* 2. TP=2 preempts bf16-hc-wread via ar_hc_write; opt-outs and Bucket D opt-ins reflect cleanly
     *    with ZERO filesystem path leakage for --cognitive-softshield! */
    {
        Config cfg;
        CHECK_EQ(parse_cli({
            "--cognitive-softshield", "/srv/secret/probes/qwen4_softshield.bin",
            "--loop-breaker", "c1",
            "--grammar-jump-forward", "on",
        }, &cfg), RAD_OK);
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.tp                    = 2;
        ctx.hc_dtype              = omni::HcDtype::Bf16;
        ctx.has_hc_wread_kernel   = true;
        ctx.has_gemm_multi_kernel = true;
        ctx.has_dflash_conv_fused = true;
        ctx.has_qsa_fused_tail    = true;
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &cfg, &rd, map_env({
            { "RADIANCE_BF16_HC_MODE", "scalar" },
            { "RADIANCE_GEMM_MULTI", "0" },
            { "RADIANCE_DFLASH_CONV_FUSED", "0" },
            { "RADIANCE_TAIL_IDENTITY", "0" },
            { "RADIANCE_QSA_FUSED_TAIL", "0" },
        }));

        REQUIRE(rd.find("bf16-hc-mode") != nullptr);
        CHECK_EQ(rd.find("bf16-hc-mode")->value, std::string("scalar"));
        CHECK_EQ(rd.find("bf16-hc-mode")->source, omni::DefaultSource::UserOverride);
        CHECK(rd.find("bf16-hc-wread") == nullptr);
        REQUIRE(rd.find("gemm-multi") != nullptr);
        CHECK_EQ(rd.find("gemm-multi")->value, std::string("off"));
        CHECK_EQ(rd.find("gemm-multi")->source, omni::DefaultSource::OptOut);
        REQUIRE(rd.find("dflash-conv-fused") != nullptr);
        CHECK_EQ(rd.find("dflash-conv-fused")->value, std::string("off"));
        REQUIRE(rd.find("tail-identity") != nullptr);
        CHECK_EQ(rd.find("tail-identity")->value, std::string("off"));
        REQUIRE(rd.find("qsa-fused-tail") != nullptr);
        CHECK_EQ(rd.find("qsa-fused-tail")->value, std::string("off"));

        REQUIRE(rd.find("cognitive-softshield") != nullptr);
        CHECK_EQ(rd.find("cognitive-softshield")->value, std::string("on"));
        CHECK_EQ(rd.find("cognitive-softshield")->source, omni::DefaultSource::UserOverride);
        REQUIRE(rd.find("loop-breaker") != nullptr);
        CHECK_EQ(rd.find("loop-breaker")->value, std::string("c1"));
        CHECK_EQ(rd.find("loop-breaker")->source, omni::DefaultSource::UserOverride);
        REQUIRE(rd.find("grammar-jump-forward") != nullptr);
        CHECK_EQ(rd.find("grammar-jump-forward")->value, std::string("on"));
        CHECK_EQ(rd.find("grammar-jump-forward")->source, omni::DefaultSource::UserOverride);
        CHECK(!rd.find("grammar-jump-forward")->is_lossy_guard);

        /* grammar-jump-forward is lossless: never printed on the startup "lossy :" line */
        for (const std::string& line : rd.format_startup_lines()) {
            if (line.find("lossy    :") != std::string::npos)
                CHECK(line.find("grammar-jump-forward") == std::string::npos);
        }

        const std::string j = rd.to_json();
        CHECK(j.find("/srv/secret") == std::string::npos);
        CHECK(j.find("qwen4_softshield.bin") == std::string::npos);
    }

    /* 3. TP=1 BF16-HC: exact consumer reflection of RADIANCE_HC_WREAD_FORMG=0|1,
     *    RADIANCE_BF16_HC_MODE=scalar, and RADIANCE_HC_G=0. */
    {
        Config cfg;
        CHECK_EQ(parse_cli({}, &cfg), RAD_OK);
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.tp = 1; ctx.n_cards = 1; ctx.p2p_ok = false;
        ctx.hc_dtype = omni::HcDtype::Bf16;
        ctx.has_hc_wread_kernel = true;

        omni::ResolvedDefaults rd_fg1;
        omni::resolve_auto_defaults(ctx, &cfg, &rd_fg1, map_env({ { "RADIANCE_HC_WREAD_FORMG", "1" } }));
        REQUIRE(rd_fg1.find("bf16-hc-wread") != nullptr);
        CHECK_EQ(rd_fg1.find("bf16-hc-wread")->value, std::string("rows 1..16"));
        CHECK_EQ(rd_fg1.find("bf16-hc-wread")->source, omni::DefaultSource::UserOverride);

        omni::ResolvedDefaults rd_fg0;
        omni::resolve_auto_defaults(ctx, &cfg, &rd_fg0, map_env({ { "RADIANCE_HC_WREAD_FORMG", "0" } }));
        REQUIRE(rd_fg0.find("bf16-hc-wread") != nullptr);
        CHECK_EQ(rd_fg0.find("bf16-hc-wread")->value, std::string("scalar-rows<=8"));
        CHECK_EQ(rd_fg0.find("bf16-hc-wread")->source, omni::DefaultSource::UserOverride);

        omni::ResolvedDefaults rd_sc;
        omni::resolve_auto_defaults(ctx, &cfg, &rd_sc, map_env({ { "RADIANCE_BF16_HC_MODE", "scalar" } }));
        REQUIRE(rd_sc.find("bf16-hc-wread") != nullptr);
        CHECK_EQ(rd_sc.find("bf16-hc-wread")->value, std::string("scalar-rows<=8"));
        CHECK_EQ(rd_sc.find("bf16-hc-wread")->source, omni::DefaultSource::UserOverride);

        omni::ResolvedDefaults rd_nog;
        omni::resolve_auto_defaults(ctx, &cfg, &rd_nog, map_env({ { "RADIANCE_HC_G", "0" } }));
        REQUIRE(rd_nog.find("bf16-hc-mode") != nullptr);
        CHECK_EQ(rd_nog.find("bf16-hc-mode")->value, std::string("scalar"));
        REQUIRE(rd_nog.find("bf16-hc-wread") != nullptr);
        CHECK_EQ(rd_nog.find("bf16-hc-wread")->value, std::string("scalar-rows<=8"));
    }

    /* 4. Post-declare refresh synchronizes .hats softshield activation and bringup fallbacks. */
    {
        Config cfg;
        CHECK_EQ(parse_cli({ "--grammar-jump-forward", "on", "--loop-breaker", "on" }, &cfg), RAD_OK);
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &cfg, &rd, map_env({}));
        REQUIRE(rd.find("cognitive-softshield") != nullptr);
        CHECK_EQ(rd.find("cognitive-softshield")->value, std::string("off"));

        /* Simulate live bringup mutating cfg.grammar_jump_forward = false while .hats manifest
         * activates softshield and bringup disables loop-breaker. */
        cfg.grammar_jump_forward = false;
        omni::refresh_post_declare_defaults(cfg, /*softshield_active=*/true,
                                            /*softshield_from_hats=*/true,
                                            /*loop_breaker_mode=*/"off",
                                            /*grammar_jump_active=*/false, &rd);
        CHECK_EQ(rd.find("cognitive-softshield")->value, std::string("on"));
        CHECK_EQ(rd.find("cognitive-softshield")->source, omni::DefaultSource::AutoModel);
        REQUIRE(rd.find("loop-breaker") != nullptr);
        CHECK_EQ(rd.find("loop-breaker")->value, std::string("off"));
        CHECK_EQ(rd.find("loop-breaker")->source, omni::DefaultSource::BaseDefault);
        REQUIRE(rd.find("grammar-jump-forward") != nullptr);
        CHECK_EQ(rd.find("grammar-jump-forward")->value, std::string("off"));
        CHECK_EQ(rd.find("grammar-jump-forward")->source, omni::DefaultSource::BaseDefault);
        CHECK(rd.find("grammar-jump-forward")->reason.find("inactive after declare") != std::string::npos);
    }
}

/* 8. Wave-2 per-model verified profile registry: KV cache policy, Qwen4 DFlash2 adaptive depth,
 *    Inkling-2 sensitive bf16 pin, untested models, deterministic/KLD/calib/capture safety,
 *    strict opt-outs, and --no-omni-defaults / RADIANCE_OMNI_DEFAULTS=0 global kill-switch. */
TEST(wave2_per_model_profiles_kv_and_dflash2_policy) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto df2_ctx = make_qwen4_df2_ctx();
    const auto mtp_ctx = make_qwen4_mtp_ctx();
    const auto empty_env = map_env({});

    /* 1. qwen4exp + DFlash2 default -> i8 KV, d=7 adaptive, draft-coupling=on, draft-depth-load=off,
     *    no draft-suffix, official coding sampling defaults (T=0.6, top_p=0.95, top_k=20, pres_pen=0). */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(df2_ctx, &c, &rd, empty_env);

        CHECK_EQ(c.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(c.n_spec, 7);
        CHECK(c.draft_depth_adaptive);
        CHECK(c.draft_coupling);
        CHECK(!c.draft_depth_load);
        CHECK(!c.draft_suffix);
        CHECK_EQ(rd.model_profile.profile_id, std::string("qwen4-35b-a3b"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
        CHECK_NEAR(rd.model_profile.effective_sampling.temp, 0.6f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 0.95f, 1e-6);
        CHECK_EQ(rd.model_profile.effective_sampling.top_k, 20);
        CHECK_NEAR(rd.model_profile.effective_sampling.pres_penalty, 0.0f, 1e-6);

        REQUIRE(rd.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("kv-cache-dtype")->value, std::string("i8"));
        CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::AutoModel);
        CHECK(!rd.find("kv-cache-dtype")->is_lossy_guard);

        /* Verified i8 KV appears in startup active/profile lines, NOT on the lossy guardrail line */
        const std::string block = rd.format_startup_block();
        CHECK(block.find("[omni-defaults]   profile  : qwen4-35b-a3b (kv=i8 [verified-i8]") != std::string::npos);
        for (const std::string& line : rd.format_startup_lines()) {
            if (line.find("lossy    :") != std::string::npos)
                CHECK(line.find("kv-cache-dtype") == std::string::npos);
        }
    }

    /* 2. qwen4exp + serial MTP -> i8 KV + Wave-1 d=2 + draft-suffix=on + draft-suffix-max=6. */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(c.n_spec, 2);
        CHECK(c.draft_suffix);
        CHECK_EQ(c.draft_suffix_max, 6);
        CHECK(!c.draft_depth_adaptive);
        REQUIRE(rd.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::AutoModel);
    }

    /* 3. qwen4exp explicit KV opt-out (--kv-cache-dtype bf16) & legacy opt-in (--kv-cache-dtype i8). */
    {
        Config c_bf16;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "bf16" }, &c_bf16), RAD_OK);
        omni::ResolvedDefaults rd_bf16;
        omni::resolve_auto_defaults(df2_ctx, &c_bf16, &rd_bf16, empty_env);
        CHECK_EQ(c_bf16.kv_cache_dtype, std::string("bf16"));
        REQUIRE(rd_bf16.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd_bf16.find("kv-cache-dtype")->value, std::string("bf16"));
        CHECK_EQ(rd_bf16.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);

        Config c_i8;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i8" }, &c_i8), RAD_OK);
        omni::ResolvedDefaults rd_i8;
        omni::resolve_auto_defaults(df2_ctx, &c_i8, &rd_i8, empty_env);
        CHECK_EQ(c_i8.kv_cache_dtype, std::string("i8"));
        REQUIRE(rd_i8.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd_i8.find("kv-cache-dtype")->value, std::string("i8"));
        CHECK_EQ(rd_i8.find("kv-cache-dtype")->source, omni::DefaultSource::LegacyOptinIgnored);
    }

    /* 4. qwen4exp DFlash2 opt-outs & overrides (--draft-depth fixed, --num-speculative-tokens 3/0,
     *    --draft-coupling off, and legacy opt-in --draft-depth adaptive). */
    {
        Config c_fix;
        REQUIRE_EQ(parse_cli({ "--draft-depth", "fixed" }, &c_fix), RAD_OK);
        omni::ResolvedDefaults rd_fix;
        omni::resolve_auto_defaults(df2_ctx, &c_fix, &rd_fix, empty_env);
        CHECK(!c_fix.draft_depth_adaptive);
        CHECK(!c_fix.draft_coupling);
        CHECK_EQ(c_fix.n_spec, -1);
        REQUIRE(rd_fix.find("draft-depth") != nullptr);
        CHECK_EQ(rd_fix.find("draft-depth")->value, std::string("fixed"));
        CHECK_EQ(rd_fix.find("draft-depth")->source, omni::DefaultSource::OptOut);

        Config c_d3;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "3" }, &c_d3), RAD_OK);
        omni::ResolvedDefaults rd_d3;
        omni::resolve_auto_defaults(df2_ctx, &c_d3, &rd_d3, empty_env);
        CHECK_EQ(c_d3.n_spec, 3);
        CHECK(!c_d3.draft_depth_adaptive);
        CHECK(!c_d3.draft_coupling);
        REQUIRE(rd_d3.find("num-speculative-tokens") != nullptr);
        CHECK_EQ(rd_d3.find("num-speculative-tokens")->source, omni::DefaultSource::UserOverride);
        REQUIRE(rd_d3.find("draft-depth") != nullptr);
        CHECK_EQ(rd_d3.find("draft-depth")->source, omni::DefaultSource::BaseDefault);

        Config c_leg;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "7", "--draft-depth", "adaptive" }, &c_leg), RAD_OK);
        omni::ResolvedDefaults rd_leg;
        omni::resolve_auto_defaults(df2_ctx, &c_leg, &rd_leg, empty_env);
        CHECK_EQ(c_leg.n_spec, 7);
        CHECK(c_leg.draft_depth_adaptive);
        CHECK(c_leg.draft_coupling);
        REQUIRE(rd_leg.find("num-speculative-tokens") != nullptr);
        CHECK_EQ(rd_leg.find("num-speculative-tokens")->source, omni::DefaultSource::LegacyOptinIgnored);
        REQUIRE(rd_leg.find("draft-depth") != nullptr);
        CHECK_EQ(rd_leg.find("draft-depth")->source, omni::DefaultSource::LegacyOptinIgnored);
        REQUIRE(rd_leg.find("draft-coupling") != nullptr);
        CHECK_EQ(rd_leg.find("draft-coupling")->source, omni::DefaultSource::LegacyOptinIgnored);

        /* Explicit --draft-depth adaptive on a larger block_size=16 (draft_depth=15) container
         * MUST NOT shrink cfg.n_spec to 7! */
        auto d15_ctx = df2_ctx;
        d15_ctx.probe.draft_depth = 15;
        Config c_d15;
        REQUIRE_EQ(parse_cli({ "--draft-depth", "adaptive" }, &c_d15), RAD_OK);
        omni::ResolvedDefaults rd_d15;
        omni::resolve_auto_defaults(d15_ctx, &c_d15, &rd_d15, empty_env);
        CHECK_EQ(c_d15.n_spec, -1);  /* kept at probe's 15, never shrunk to 7 */

        /* Missing coupled DFlash2 ops (even when serial has_spechub_device=true) -> stays fixed! */
        auto no_ops_ctx = df2_ctx;
        no_ops_ctx.has_spechub_device    = true;
        no_ops_ctx.has_dflash_couple_ops = false;
        Config c_noops;
        REQUIRE_EQ(parse_cli({}, &c_noops), RAD_OK);
        omni::ResolvedDefaults rd_noops;
        omni::resolve_auto_defaults(no_ops_ctx, &c_noops, &rd_noops, empty_env);
        CHECK(!c_noops.draft_depth_adaptive);
        CHECK(!c_noops.draft_coupling);
        REQUIRE(rd_noops.find("draft-depth") != nullptr);
        CHECK_EQ(rd_noops.find("draft-depth")->value, std::string("fixed"));
        CHECK_EQ(rd_noops.find("draft-depth")->source, omni::DefaultSource::BaseDefault);

        /* Broken metadata (has_dflash2=true but probe.draft_depth==0) -> stays fixed, n_spec untouched */
        auto zero_depth_ctx = df2_ctx;
        zero_depth_ctx.probe.draft_depth = 0;
        Config c_zd;
        REQUIRE_EQ(parse_cli({}, &c_zd), RAD_OK);
        omni::ResolvedDefaults rd_zd;
        omni::resolve_auto_defaults(zero_depth_ctx, &c_zd, &rd_zd, empty_env);
        CHECK_EQ(c_zd.n_spec, -1);
        CHECK(!c_zd.draft_depth_adaptive);
        CHECK(!c_zd.draft_coupling);
    }

    /* 5. Deterministic / KLD / calibration / cvec-capture safety: NEVER auto-i8 OR auto-draft! */
    {
        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(df2_ctx, &c_det, &rd_det, empty_env);
        CHECK_EQ(c_det.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_det.draft_depth_adaptive);
        CHECK(!c_det.draft_coupling);
        CHECK_EQ(c_det.n_spec, -1);

        Config c_kld;
        REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl" }, &c_kld), RAD_OK);
        omni::ResolvedDefaults rd_kld;
        omni::resolve_auto_defaults(df2_ctx, &c_kld, &rd_kld, empty_env);
        CHECK_EQ(c_kld.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_kld.draft_depth_adaptive);
        CHECK_EQ(rd_kld.effective_n_spec, 0);

        Config c_cal;
        REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
        omni::ResolvedDefaults rd_cal;
        omni::resolve_auto_defaults(df2_ctx, &c_cal, &rd_cal, empty_env);
        CHECK_EQ(c_cal.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_cal.draft_depth_adaptive);
        CHECK_EQ(rd_cal.effective_n_spec, 0);

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(df2_ctx, &c_cap, &rd_cap,
                                    map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
        CHECK_EQ(c_cap.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_cap.draft_depth_adaptive);
        CHECK_EQ(rd_cap.effective_n_spec, 0);
    }

    /* 6. Inkling-2 pinned lossless bf16 (arch match & non-path model_name fallback). */
    {
        auto ink_ctx = df2_ctx;
        ink_ctx.model_arch  = "inkling2";
        ink_ctx.has_dflash2 = true;
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ink_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
        CHECK(!c.draft_depth_adaptive);
        CHECK_EQ(rd.model_profile.profile_id, std::string("inkling2"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::PinnedBf16Sensitive);
        CHECK(!omni::evaluate_kv_vram_advisory(c, 8192, 131072, &rd));

        /* Non-path HuggingFace model_name fallback (ONLY when arch_id is absent/unknown)
         * recognizes safe profiles like Inkling-2 & Gemma-4 via normalized adjacent tokens! */
        auto ink_tok = ink_ctx;
        ink_tok.model_arch = "";
        ink_tok.model_name = "IncoAI/Inkling-2-Mini";
        Config c2;
        REQUIRE_EQ(parse_cli({}, &c2), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ink_tok, &c2, &rd2, empty_env);
        CHECK_EQ(c2.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd2.model_profile.profile_id, std::string("inkling2"));
        CHECK_EQ(rd2.model_profile.kv_test_status, omni::KvTestStatus::PinnedBf16Sensitive);

        auto g4_tok = ink_ctx;
        g4_tok.model_arch = "unknown";
        g4_tok.model_name = "google/gemma-4-31b-it";
        Config c3;
        REQUIRE_EQ(parse_cli({}, &c3), RAD_OK);
        omni::ResolvedDefaults rd3;
        omni::resolve_auto_defaults(g4_tok, &c3, &rd3, empty_env);
        CHECK_EQ(c3.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd3.model_profile.profile_id, std::string("gemma4"));
        CHECK_EQ(rd3.model_profile.effective_sampling.top_k, 64);
    }

    /* 7. Untested / unknown models stay lossless bf16; unrelated known arches, whitespace-padded
     *    paths, and token fallback MUST NEVER promote VerifiedI8/VerifiedI6r or Qwen4Auto! */
    {
        for (const char* arch : { "gemma4", "ricursive",
                                  "deepseek41", "glm5next", "unknown_future_arch" }) {
            auto uctx = mtp_ctx;
            uctx.model_arch  = arch;
            uctx.has_dflash2 = false;
            Config c;
            REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
            omni::ResolvedDefaults rd;
            omni::resolve_auto_defaults(uctx, &c, &rd, empty_env);
            CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
            CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::UntestedSafeBf16);
            if (std::string(arch) == "gemma4") {
                CHECK_NEAR(rd.model_profile.effective_sampling.temp, 1.0f, 1e-6);
                CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 0.95f, 1e-6);
                CHECK_EQ(rd.model_profile.effective_sampling.top_k, 64);
            } else if (std::string(arch) == "ricursive") {
                CHECK_NEAR(rd.model_profile.effective_sampling.temp, 1.0f, 1e-6);
                CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 0.95f, 1e-6);
            }
        }

        /* Unknown arch with Qwen3.8 name MUST NOT promote VerifiedI6r/i8 via token fallback! */
        {
            auto q38_tok = mtp_ctx;
            q38_tok.model_arch  = "unknown";
            q38_tok.model_name  = "Qwen/Qwen3.8-27B";
            q38_tok.has_dflash2 = false;
            Config c_q38;
            REQUIRE_EQ(parse_cli({}, &c_q38), RAD_OK);
            omni::ResolvedDefaults rd_q38;
            omni::resolve_auto_defaults(q38_tok, &c_q38, &rd_q38, empty_env);
            CHECK(!rd_q38.model_profile.matched);
            CHECK_EQ(c_q38.kv_cache_dtype, std::string("bf16"));
        }

        /* Known unrelated architecture (e.g. llama) named "...-Qwen4-..." MUST NOT match qwen4! */
        auto llama_q4 = df2_ctx;
        llama_q4.model_arch = "llama";
        llama_q4.model_name = "MyOrg/Llama3-8B-Qwen4-Distill";
        Config c_lq4;
        REQUIRE_EQ(parse_cli({}, &c_lq4), RAD_OK);
        omni::ResolvedDefaults rd_lq4;
        omni::resolve_auto_defaults(llama_q4, &c_lq4, &rd_lq4, empty_env);
        CHECK_EQ(c_lq4.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_lq4.draft_depth_adaptive);
        CHECK(!c_lq4.draft_coupling);
        CHECK(!rd_lq4.model_profile.matched);

        /* Unknown arch with Qwen4 name MUST NOT promote VerifiedI8 or Qwen4Auto via token fallback! */
        auto unk_q4 = df2_ctx;
        unk_q4.model_arch = "";
        unk_q4.model_name = "Qwen/Qwen4-35B-A3B";
        Config c_uq4;
        REQUIRE_EQ(parse_cli({}, &c_uq4), RAD_OK);
        omni::ResolvedDefaults rd_uq4;
        omni::resolve_auto_defaults(unk_q4, &c_uq4, &rd_uq4, empty_env);
        CHECK_EQ(c_uq4.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_uq4.draft_depth_adaptive);
        CHECK(!rd_uq4.model_profile.matched);

        /* Path-looking model_name (including leading whitespace) MUST NEVER match any profile */
        for (const char* bad_name : { "/srv/ai/models/qwen4-35b-a3b.rad",
                                      " /inkling-2", " ./gemma-4" }) {
            auto path_ctx = mtp_ctx;
            path_ctx.model_arch = "";
            path_ctx.model_name = bad_name;
            Config c_path;
            REQUIRE_EQ(parse_cli({}, &c_path), RAD_OK);
            omni::ResolvedDefaults rd_path;
            omni::resolve_auto_defaults(path_ctx, &c_path, &rd_path, empty_env);
            CHECK_EQ(c_path.kv_cache_dtype, std::string("bf16"));
            CHECK(!rd_path.model_profile.matched);
            CHECK_EQ(rd_path.model_profile.profile_id, std::string("generic"));
        }
    }

    /* 8. Global kill-switch (--no-omni-defaults AND RADIANCE_OMNI_DEFAULTS=0) disables ALL
     *    Wave-1 + Wave-2 mutations (KV -> bf16, drafting -> base, sampling -> base). */
    {
        Config c1;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c1), RAD_OK);
        omni::ResolvedDefaults rd1;
        omni::resolve_auto_defaults(df2_ctx, &c1, &rd1, empty_env);
        CHECK(rd1.master_disabled);
        CHECK_EQ(c1.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(c1.n_spec, -1);
        CHECK(!c1.draft_depth_adaptive);
        CHECK(!c1.draft_coupling);
        CHECK_NEAR(rd1.model_profile.effective_sampling.temp, 1.0f, 1e-6);
        CHECK_NEAR(rd1.model_profile.effective_sampling.top_p, 1.0f, 1e-6);
        CHECK_EQ(rd1.model_profile.effective_sampling.top_k, 0);
        REQUIRE(rd1.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd1.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);
        REQUIRE(rd1.find("draft-depth") != nullptr);
        CHECK_EQ(rd1.find("draft-depth")->source, omni::DefaultSource::OptOut);

        eg.set("0");
        Config c2;
        REQUIRE_EQ(parse_cli({}, &c2), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(df2_ctx, &c2, &rd2, empty_env);
        CHECK(rd2.master_disabled);
        CHECK_EQ(c2.kv_cache_dtype, std::string("bf16"));
        CHECK(!c2.draft_depth_adaptive);
        CHECK_EQ(rd2.model_profile.effective_sampling.top_k, 0);
        eg.unset();
    }
}

/* 9. Wave-2 4-tier per-request sampling precedence (API JSON incl. temperature=0.0 > Server Config
 *    > Omni Per-Model Profile > Engine Base Default) on /v1/chat/completions & /v1/completions. */
TEST(wave2_sampling_4tier_precedence_and_oai_request_overrides) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto empty_env = map_env({});

    StubTok tok;
    RecordingChat chat;
    server::OaiDeps d;
    d.tok  = &tok;
    d.chat = &chat;

    /* Helper: run parse_chat_request + parse_completion_request with resolved effective_sampling. */
    auto make_lim = [](const SamplingParams& sp) {
        server::OaiLimits lim;
        lim.model_id         = "q4";
        lim.max_ctx          = 4096;
        lim.default_sampling = sp;
        return lim;
    };

    /* Tier 3 (Omni Model Profile: Gemma 4 -> T=1.0, top_p=0.95, top_k=64) vs Tier 1 (API JSON) */
    {
        auto g4_ctx = make_qwen4_mtp_ctx();
        g4_ctx.model_arch = "gemma4";
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(g4_ctx, &c, &rd, empty_env);

        const auto lim = make_lim(rd.model_profile.effective_sampling);
        server::ApiError err;

        /* Omitted sampling params in chat request -> inherits Gemma 4 profile defaults */
        server::OaiRequest req_default;
        REQUIRE_EQ(server::parse_chat_request(
            R"({"model":"q4","messages":[{"role":"user","content":"hi"}]})",
            d, lim, &req_default, &err), RAD_OK);
        CHECK_NEAR(req_default.sp.temp, 1.0f, 1e-6);
        CHECK_NEAR(req_default.sp.top_p, 0.95f, 1e-6);
        CHECK_EQ(req_default.sp.top_k, 64);

        /* CRITICAL: Explicit JSON "temperature": 0.0 ALWAYS overrides model profile (greedy)! */
        server::OaiRequest req_greedy;
        REQUIRE_EQ(server::parse_chat_request(
            R"({"model":"q4","messages":[{"role":"user","content":"hi"}],"temperature":0.0})",
            d, lim, &req_greedy, &err), RAD_OK);
        CHECK_NEAR(req_greedy.sp.temp, 0.0f, 1e-6);
        CHECK(req_greedy.sp.greedy());
        CHECK_NEAR(req_greedy.sp.top_p, 0.95f, 1e-6);
        CHECK_EQ(req_greedy.sp.top_k, 64);

        /* Same on /v1/completions with explicit temperature=0.0, top_p, top_k, presence_penalty */
        server::OaiRequest comp_req;
        REQUIRE_EQ(server::parse_completion_request(
            R"({"model":"q4","prompt":"hello","temperature":0.0,"top_p":0.5,"top_k":5,"presence_penalty":1.2})",
            d, lim, &comp_req, &err), RAD_OK);
        CHECK_NEAR(comp_req.sp.temp, 0.0f, 1e-6);
        CHECK(comp_req.sp.greedy());
        CHECK_NEAR(comp_req.sp.top_p, 0.5f, 1e-6);
        CHECK_EQ(comp_req.sp.top_k, 5);
        CHECK_NEAR(comp_req.sp.pres_penalty, 1.2f, 1e-6);
    }

    /* Tier 2 (Explicit server CLI/YAML config) > Tier 3 (Qwen4 profile: T=0.6) > Tier 4 (Base) */
    {
        const auto q4_ctx = make_qwen4_df2_ctx();
        Config c;
        REQUIRE_EQ(parse_cli({ "--temp", "0.8", "--top-k", "40", "--presence-penalty", "0.25" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(q4_ctx, &c, &rd, empty_env);

        CHECK_NEAR(rd.model_profile.effective_sampling.temp, 0.8f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 0.95f, 1e-6); /* from profile */
        CHECK_EQ(rd.model_profile.effective_sampling.top_k, 40);
        CHECK_NEAR(rd.model_profile.effective_sampling.pres_penalty, 0.25f, 1e-6);
        REQUIRE(rd.find("default-temperature") != nullptr);
        CHECK_EQ(rd.find("default-temperature")->source, omni::DefaultSource::UserOverride);
        REQUIRE(rd.find("default-top-p") != nullptr);
        CHECK_EQ(rd.find("default-top-p")->source, omni::DefaultSource::AutoModel);
        REQUIRE(rd.find("default-top-k") != nullptr);
        CHECK_EQ(rd.find("default-top-k")->source, omni::DefaultSource::UserOverride);
        REQUIRE(rd.find("default-presence-penalty") != nullptr);
        CHECK_EQ(rd.find("default-presence-penalty")->source, omni::DefaultSource::UserOverride);

        /* Matching profile default (--temp 0.6) -> LegacyOptinIgnored; resetting to base (--temp 1.0) -> OptOut */
        Config c_leg;
        REQUIRE_EQ(parse_cli({ "--temp", "0.6" }, &c_leg), RAD_OK);
        omni::ResolvedDefaults rd_leg;
        omni::resolve_auto_defaults(q4_ctx, &c_leg, &rd_leg, empty_env);
        REQUIRE(rd_leg.find("default-temperature") != nullptr);
        CHECK_EQ(rd_leg.find("default-temperature")->source, omni::DefaultSource::LegacyOptinIgnored);

        Config c_opt;
        REQUIRE_EQ(parse_cli({ "--temp", "1.0" }, &c_opt), RAD_OK);
        omni::ResolvedDefaults rd_opt;
        omni::resolve_auto_defaults(q4_ctx, &c_opt, &rd_opt, empty_env);
        REQUIRE(rd_opt.find("default-temperature") != nullptr);
        CHECK_EQ(rd_opt.find("default-temperature")->source, omni::DefaultSource::OptOut);

        /* Per-request JSON "temperature": 0.0 STILL overrides Tier-2 server config! */
        const auto lim = make_lim(rd.model_profile.effective_sampling);
        server::OaiRequest req_zero;
        server::ApiError err;
        REQUIRE_EQ(server::parse_chat_request(
            R"({"model":"q4","messages":[{"role":"user","content":"hi"}],"temperature":0.0})",
            d, lim, &req_zero, &err), RAD_OK);
        CHECK_NEAR(req_zero.sp.temp, 0.0f, 1e-6);
        CHECK(req_zero.sp.greedy());
    }

    /* Tier 2b (Explicit file generation_config with do_sample: false) MUST NOT blend profile
     * top_k/top_p/presence_penalty; overriding all CLI GenSampling fields sets used_gen_fields=false */
    {
        auto q4_ctx = make_qwen4_df2_ctx();
        q4_ctx.file_sampling.temp    = 0.0f; /* do_sample: false -> greedy only */
        q4_ctx.file_sampling_origin  = "generation-config";
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(q4_ctx, &c, &rd, empty_env);
        CHECK_NEAR(rd.model_profile.effective_sampling.temp, 0.0f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 1.0f, 1e-6);
        CHECK_EQ(rd.model_profile.effective_sampling.top_k, 0);
        CHECK(rd.find("default-presence-penalty") == nullptr);

        /* Passive container generation.* metadata (T=1.0 baked from HF generation_config.json)
         * yields to Omni verified profile (T=0.6 coding default) when omni-defaults=true, and
         * reverts cleanly to container's T=1.0 under --no-omni-defaults! */
        auto q4_cont = make_qwen4_df2_ctx();
        q4_cont.file_sampling.temp  = 1.0f;
        q4_cont.file_sampling.top_p = 0.95f;
        q4_cont.file_sampling.top_k = 20;
        q4_cont.file_sampling_origin = "container";
        Config c_cont_on;
        REQUIRE_EQ(parse_cli({}, &c_cont_on), RAD_OK);
        omni::ResolvedDefaults rd_cont_on;
        omni::resolve_auto_defaults(q4_cont, &c_cont_on, &rd_cont_on, empty_env);
        CHECK_NEAR(rd_cont_on.model_profile.effective_sampling.temp, 0.6f, 1e-6);
        CHECK_NEAR(rd_cont_on.model_profile.effective_sampling.top_p, 0.95f, 1e-6);
        CHECK_EQ(rd_cont_on.model_profile.effective_sampling.top_k, 20);
        REQUIRE(rd_cont_on.find("default-temperature") != nullptr);
        CHECK_EQ(rd_cont_on.find("default-temperature")->value, std::string("0.6"));
        CHECK_EQ(rd_cont_on.find("default-temperature")->source, omni::DefaultSource::AutoModel);

        Config c_cont_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_cont_off), RAD_OK);
        omni::ResolvedDefaults rd_cont_off;
        omni::resolve_auto_defaults(q4_cont, &c_cont_off, &rd_cont_off, empty_env);
        CHECK_NEAR(rd_cont_off.model_profile.effective_sampling.temp, 1.0f, 1e-6);
        CHECK_NEAR(rd_cont_off.model_profile.effective_sampling.top_p, 0.95f, 1e-6);
        CHECK_EQ(rd_cont_off.model_profile.effective_sampling.top_k, 20);

        /* CLI overriding temp/top-p/top-k/min-p: used_gen_fields_out must be false and min_p reflected */
        Config c_all;
        REQUIRE_EQ(parse_cli({ "--temp", "0.5", "--top-p", "0.9", "--top-k", "10", "--min-p", "0.05" },
                             &c_all), RAD_OK);
        const auto* prof = omni::match_model_profile("qwen4exp");
        REQUIRE(prof != nullptr);
        bool used_gen = true;
        const SamplingParams sp_all =
            omni::resolve_profile_sampling(prof, true, GenSampling{}, c_all, &used_gen);
        CHECK(!used_gen);
        CHECK_NEAR(sp_all.min_p, 0.05f, 1e-6);

        omni::ResolvedDefaults rd_minp;
        omni::resolve_auto_defaults(make_qwen4_df2_ctx(), &c_all, &rd_minp, empty_env);
        REQUIRE(rd_minp.find("default-min-p") != nullptr);
        CHECK_EQ(rd_minp.find("default-min-p")->value, std::string("0.05"));
        CHECK(rd_minp.format_startup_block().find("min_p=0.05") != std::string::npos);
    }

    /* Tier 4 (--no-omni-defaults reverts sampling cleanly to Engine Base Default) */
    {
        const auto q4_ctx = make_qwen4_df2_ctx();
        Config c;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(q4_ctx, &c, &rd, empty_env);
        const auto lim = make_lim(rd.model_profile.effective_sampling);
        server::OaiRequest req;
        server::ApiError err;
        REQUIRE_EQ(server::parse_chat_request(
            R"({"model":"q4","messages":[{"role":"user","content":"hi"}]})",
            d, lim, &req, &err), RAD_OK);
        CHECK_NEAR(req.sp.temp, 1.0f, 1e-6);
        CHECK_NEAR(req.sp.top_p, 1.0f, 1e-6);
        CHECK_EQ(req.sp.top_k, 0);
        CHECK_NEAR(req.sp.pres_penalty, 0.0f, 1e-6);
    }
}

/* 10. Wave-2 Blackwell sm_90+ (bw-pdl, bw-kv-raw8) & GPU-MLGuard (mlguard-gpu) introspection. */
TEST(wave2_blackwell_pdl_raw8_and_mlguard_gpu_reflection) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();

    auto bw_ctx = make_qwen4_df2_ctx();
    bw_ctx.gpu_arch              = "sm_120";
    bw_ctx.device_backend        = "cuda";
    bw_ctx.has_dflash2_act_i8    = false;
    bw_ctx.has_hc_wread_kernel   = false;
    bw_ctx.has_moe_iqr_kernel    = false;
    bw_ctx.has_dflash_couple_ops = true;
    bw_ctx.has_mlguard_gpu_ops   = true;
    bw_ctx.has_bw_pdl_kernel     = true;
    bw_ctx.has_bw_kv_raw8_kernel = true;

    /* 0. Without PDL/raw8-capable libbw loaded, bw-pdl & bw-kv-raw8 MUST NOT falsely report "on"! */
    {
        auto no_bw = bw_ctx;
        no_bw.has_bw_pdl_kernel     = false;
        no_bw.has_bw_kv_raw8_kernel = false;
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd_unset, rd_env;
        omni::resolve_auto_defaults(no_bw, &c, &rd_unset, map_env({}));
        CHECK(rd_unset.find("bw-pdl") == nullptr);
        CHECK(rd_unset.find("bw-kv-raw8") == nullptr);
        omni::resolve_auto_defaults(no_bw, &c, &rd_env, map_env({
            { "RADIANCE_BW_PDL", "1" },
            { "RADIANCE_BW_KV_RAW8", "1" },
        }));
        REQUIRE(rd_env.find("bw-pdl") != nullptr);
        CHECK_EQ(rd_env.find("bw-pdl")->value, std::string("off"));
        REQUIRE(rd_env.find("bw-kv-raw8") != nullptr);
        CHECK_EQ(rd_env.find("bw-kv-raw8")->value, std::string("off"));
    }

    /* 1. Default CUDA sm_120 with PDL/raw8 libbw on qwen4exp (i8 KV): bw-pdl=on, bw-kv-raw8=off */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(bw_ctx, &c, &rd, map_env({}));
        REQUIRE(rd.find("bw-pdl") != nullptr);
        CHECK_EQ(rd.find("bw-pdl")->value, std::string("on"));
        CHECK_EQ(rd.find("bw-pdl")->source, omni::DefaultSource::DefaultOn);
        REQUIRE(rd.find("bw-kv-raw8") != nullptr);
        CHECK_EQ(rd.find("bw-kv-raw8")->value, std::string("off"));
        CHECK_EQ(rd.find("bw-kv-raw8")->source, omni::DefaultSource::BaseDefault);
        /* mlguard-gpu absent when --multilingual-guard is off */
        CHECK(rd.find("mlguard-gpu") == nullptr);
    }

    /* 2. Case-insensitive RADIANCE_BW_PDL=off & RADIANCE_BW_KV_RAW8=yes on sm_120 + i8 KV */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(bw_ctx, &c, &rd, map_env({
            { "RADIANCE_BW_PDL", "OFF" },
            { "RADIANCE_BW_KV_RAW8", "yes" },
        }));
        REQUIRE(rd.find("bw-pdl") != nullptr);
        CHECK_EQ(rd.find("bw-pdl")->value, std::string("off"));
        CHECK_EQ(rd.find("bw-pdl")->source, omni::DefaultSource::OptOut);
        REQUIRE(rd.find("bw-kv-raw8") != nullptr);
        CHECK_EQ(rd.find("bw-kv-raw8")->value, std::string("on"));
        CHECK_EQ(rd.find("bw-kv-raw8")->source, omni::DefaultSource::UserOverride);

        /* Under bf16 KV (explicit opt-out), RADIANCE_BW_KV_RAW8=1 stays off! */
        Config c_bf16;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "bf16" }, &c_bf16), RAD_OK);
        omni::ResolvedDefaults rd_bf16;
        omni::resolve_auto_defaults(bw_ctx, &c_bf16, &rd_bf16, map_env({
            { "RADIANCE_BW_KV_RAW8", "1" },
        }));
        REQUIRE(rd_bf16.find("bw-kv-raw8") != nullptr);
        CHECK_EQ(rd_bf16.find("bw-kv-raw8")->value, std::string("off"));
    }

    /* 3. Pre-Hopper sm_89 or RDNA4 gfx1201 MUST NEVER report bw-pdl or bw-kv-raw8 as "on"! */
    {
        auto sm89 = bw_ctx;
        sm89.gpu_arch = "sm_89";
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(sm89, &c, &rd, map_env({
            { "RADIANCE_BW_PDL", "1" },
            { "RADIANCE_BW_KV_RAW8", "1" },
        }));
        REQUIRE(rd.find("bw-pdl") != nullptr);
        CHECK_EQ(rd.find("bw-pdl")->value, std::string("off"));
        REQUIRE(rd.find("bw-kv-raw8") != nullptr);
        CHECK_EQ(rd.find("bw-kv-raw8")->value, std::string("off"));
    }

    /* 4. mlguard-gpu reflects zero-sync GPU guard when --multilingual-guard is active, with ZERO path leak! */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--multilingual-guard", "/srv/secret/guards/q4.bin" }, &c), RAD_OK);
        omni::ResolvedDefaults rd_on;
        omni::resolve_auto_defaults(bw_ctx, &c, &rd_on, map_env({}));
        REQUIRE(rd_on.find("mlguard-gpu") != nullptr);
        CHECK_EQ(rd_on.find("mlguard-gpu")->value, std::string("on"));
        CHECK_EQ(rd_on.find("mlguard-gpu")->source, omni::DefaultSource::DefaultOn);
        REQUIRE(rd_on.find("multilingual-guard") != nullptr);
        CHECK(rd_on.find("multilingual-guard")->reason.find("zero-sync GPU") != std::string::npos);
        CHECK(rd_on.to_json().find("/srv/secret") == std::string::npos);

        /* Post-declare fallback sync turns mlguard-gpu off and updates multilingual-guard reason */
        omni::refresh_post_declare_defaults(c, false, false, "off", false, &rd_on, /*mlguard_gpu_live_state=*/0);
        CHECK_EQ(rd_on.find("mlguard-gpu")->value, std::string("off"));
        CHECK(rd_on.find("multilingual-guard")->reason.find("CPU fallback") != std::string::npos);

        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(bw_ctx, &c, &rd_off, map_env({ { "RADIANCE_MLGUARD_GPU", "0" } }));
        REQUIRE(rd_off.find("mlguard-gpu") != nullptr);
        CHECK_EQ(rd_off.find("mlguard-gpu")->value, std::string("off"));
        CHECK_EQ(rd_off.find("mlguard-gpu")->source, omni::DefaultSource::OptOut);

        auto no_gpu_op = bw_ctx;
        no_gpu_op.has_mlguard_gpu_ops = false;
        omni::ResolvedDefaults rd_cpu;
        omni::resolve_auto_defaults(no_gpu_op, &c, &rd_cpu, map_env({}));
        REQUIRE(rd_cpu.find("mlguard-gpu") != nullptr);
        CHECK_EQ(rd_cpu.find("mlguard-gpu")->value, std::string("off"));
        CHECK_EQ(rd_cpu.find("mlguard-gpu")->source, omni::DefaultSource::BaseDefault);
    }
}

TEST(wave3_kv_prefix_cache_and_hw_ngram_auto_defaults) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto empty_env = map_env({});
    /* 1. Multi-turn KV prefix-cache defaults activate cleanly on ample host RAM + DFlash2
     *    (96 GiB host leaves 96 - 40 = 56 GiB >= 48 GiB even with RAM-resident qwen4exp PLE -> 4096 MiB) */
    {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.host_mem_avail_bytes = 96ll << 30;
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);

        CHECK_EQ(c.checkpoint_interval, 2048);
        CHECK(!c.prefix_exact);
        CHECK(c.msg_boundary_ckpt);
        CHECK(c.checkpoint_draft_window);
        CHECK_EQ(c.prefix_cache_mib, 4096);

        REQUIRE(rd.find("checkpoint-interval") != nullptr);
        CHECK_EQ(rd.find("checkpoint-interval")->value, std::string("2048"));
        CHECK_EQ(rd.find("checkpoint-interval")->source, omni::DefaultSource::BaseDefault);
        CHECK(!rd.find("checkpoint-interval")->changed_from_base);
        CHECK_EQ(c.given.count("--checkpoint-interval"), (size_t)0);

        /* Double-resolve idempotency on the same Config (no mutation or phantom provenance). */
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ctx, &c, &rd2, empty_env);
        CHECK_EQ(c.checkpoint_interval, 2048);
        CHECK_EQ(c.given.count("--checkpoint-interval"), (size_t)0);
        CHECK_EQ(rd2.entries.size(), rd.entries.size());
        CHECK_EQ(rd2.find("checkpoint-interval")->source, omni::DefaultSource::BaseDefault);

        REQUIRE(rd.find("prefix-resume") != nullptr);
        CHECK_EQ(rd.find("prefix-resume")->value, std::string("nearest"));
        CHECK_EQ(rd.find("prefix-resume")->source, omni::DefaultSource::DefaultOn);

        REQUIRE(rd.find("msg-boundary-ckpt") != nullptr);
        CHECK_EQ(rd.find("msg-boundary-ckpt")->value, std::string("on"));
        CHECK_EQ(rd.find("msg-boundary-ckpt")->source, omni::DefaultSource::DefaultOn);

        REQUIRE(rd.find("checkpoint-draft-window") != nullptr);
        CHECK_EQ(rd.find("checkpoint-draft-window")->value, std::string("on"));
        CHECK_EQ(rd.find("checkpoint-draft-window")->source, omni::DefaultSource::AutoModel);

        REQUIRE(rd.find("prefix-cache-mib") != nullptr);
        CHECK_EQ(rd.find("prefix-cache-mib")->value, std::string("4096"));
        CHECK_EQ(rd.find("prefix-cache-mib")->source, omni::DefaultSource::AutoHw);
    }

    /* 2. Hardware-aware solo prefix-cache-mib tiering: 48G -> 4096, 24G -> 2048, 16G -> 1024, 12G -> 512, 8G -> 0 */
    for (const auto& [ram_gib, want_mib] : std::vector<std::pair<int64_t, int64_t>>{
             { 64, 4096 }, { 48, 4096 }, { 32, 2048 }, { 24, 2048 }, { 16, 1024 }, { 12, 512 }, { 8, 0 } }) {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.model_arch = "qwen35"; /* pure host-RAM tier table without qwen4exp PLE RAM pin */
        ctx.host_mem_avail_bytes = ram_gib << 30;
        ctx.host_mem_usable_bytes = ram_gib << 30;
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.prefix_cache_mib, want_mib);
    }
    /* On qwen4exp with unprobed PLE (40 GiB fallback), 64 GiB RAM keeps PLE in RAM and deducts
     * 40 GiB -> 24 GiB usable -> 2048 MiB prefix cache; 96 GiB RAM -> 56 GiB usable -> 4096 MiB. */
    for (const auto& [ram_gib, want_mib] : std::vector<std::pair<int64_t, int64_t>>{
             { 96, 4096 }, { 64, 2048 }, { 48, 4096 } }) {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.host_mem_avail_bytes = ram_gib << 30;
        ctx.host_mem_usable_bytes = ram_gib << 30;
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.prefix_cache_mib, want_mib);
    }

    /* 3. Explicit user opt-outs & overrides ALWAYS win (including YAML checkpoint-draft-window: false) */
    {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.host_mem_avail_bytes = 64ll << 30;
        Config c;
        REQUIRE_EQ(parse_cli({
            "--checkpoint-interval", "2048",
            "--prefix-resume", "exact",
            "--msg-boundary-ckpt", "off",
            "--checkpoint-draft-window", "false",
            "--prefix-cache-mib", "0",
        }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);

        CHECK_EQ(c.checkpoint_interval, 2048);
        CHECK(c.prefix_exact);
        CHECK(!c.msg_boundary_ckpt);
        CHECK(!c.checkpoint_draft_window);
        CHECK_EQ(c.prefix_cache_mib, 0);
        CHECK_EQ(rd.find("checkpoint-interval")->source, omni::DefaultSource::UserOverride);
        CHECK(!rd.find("checkpoint-interval")->changed_from_base);
        CHECK_EQ(rd.find("prefix-resume")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("msg-boundary-ckpt")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("checkpoint-draft-window")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("prefix-cache-mib")->source, omni::DefaultSource::OptOut);

        /* Explicit non-default --checkpoint-interval 512 still honored as UserOverride. */
        Config c_ovr;
        REQUIRE_EQ(parse_cli({ "--checkpoint-interval", "512" }, &c_ovr), RAD_OK);
        omni::ResolvedDefaults rd_ovr;
        omni::resolve_auto_defaults(ctx, &c_ovr, &rd_ovr, empty_env);
        CHECK_EQ(c_ovr.checkpoint_interval, 512);
        REQUIRE(rd_ovr.find("checkpoint-interval") != nullptr);
        CHECK_EQ(rd_ovr.find("checkpoint-interval")->value, std::string("512"));
        CHECK_EQ(rd_ovr.find("checkpoint-interval")->source, omni::DefaultSource::UserOverride);
        CHECK(rd_ovr.find("checkpoint-interval")->changed_from_base);

        /* Explicit --checkpoint-interval 0 disables periodic checkpoints & checkpoint-draft-window. */
        Config c_zero;
        REQUIRE_EQ(parse_cli({ "--checkpoint-interval", "0" }, &c_zero), RAD_OK);
        omni::ResolvedDefaults rd_zero;
        omni::resolve_auto_defaults(ctx, &c_zero, &rd_zero, empty_env);
        CHECK_EQ(c_zero.checkpoint_interval, 0);
        CHECK(!c_zero.checkpoint_draft_window);
        CHECK_EQ(rd_zero.find("checkpoint-interval")->source, omni::DefaultSource::UserOverride);
        CHECK(rd_zero.find("checkpoint-interval")->changed_from_base);
    }

    /* 4. --no-omni-defaults & --deterministic revert all Wave-3 KV prefix defaults cleanly */
    for (const char* flag : { "--no-omni-defaults", "--deterministic", "--no-prefix-cache" }) {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.host_mem_avail_bytes = 64ll << 30;
        Config c;
        REQUIRE_EQ(parse_cli({ flag }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);

        CHECK_EQ(c.checkpoint_interval, 2048);
        REQUIRE(rd.find("checkpoint-interval") != nullptr);
        CHECK_EQ(rd.find("checkpoint-interval")->source, omni::DefaultSource::BaseDefault);
        CHECK(!rd.find("checkpoint-interval")->changed_from_base);
        CHECK(c.prefix_exact);
        CHECK(!c.msg_boundary_ckpt);
        CHECK(!c.checkpoint_draft_window);
        CHECK_EQ(c.prefix_cache_mib, 0);
    }

    /* 5. Qwen4 RAM-aware PLE auto ngram-placement:
     *    - Tight host RAM (< ple_ngram_bytes + 24 GiB headroom; conservative 40 GiB fallback when
     *      ple_ngram_bytes == 0): sets TablePlacement::Disk (0 B VRAM, 0 B pinned RAM).
     *    - Ample host RAM (>= ple_ngram_bytes + 24 GiB headroom, e.g. 19.1 GiB FP8 PLE on 64 GB
     *      RAM or 38.1 GiB BF16 PLE on 96 GB+ RAM): keeps TablePlacement::Auto (RAM placement for
     *      full 12,000+ tok/s prefill!). */
    {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.tp = 1;
        ctx.n_cards = 1;
        ctx.min_card_vram_bytes = 32ll << 30;
        ctx.host_mem_avail_bytes = 48ll << 30; /* 48 GiB < 40 GiB default PLE + 24 GiB headroom -> disk */

        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(c.ngram_placement == TablePlacement::Disk);
        REQUIRE(c.given.count("--ngram-placement") == 1u);
        CHECK_EQ(c.given.at("--ngram-placement"), std::string("omni-auto (ple-disk)"));
        REQUIRE(rd.find("ngram-placement") != nullptr);
        CHECK_EQ(rd.find("ngram-placement")->value, std::string("disk"));
        CHECK_EQ(rd.find("ngram-placement")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(rd.find("ngram-placement")->opt_out_hint, std::string("--ngram-placement auto"));

        /* Ample RAM branch (a): 19.1 GiB FP8 PLE on 64 GB host (~56 GiB usable >= 43.1 GiB) -> Auto (RAM) */
        {
            omni::AutoPolicyContext ctx_fp8 = ctx;
            ctx_fp8.host_mem_avail_bytes  = 60ll << 30;
            ctx_fp8.host_mem_usable_bytes = 56ll << 30;
            ctx_fp8.ple_ngram_bytes       = (int64_t)(19.1 * (double)(1ll << 30));
            Config c_fp8;
            REQUIRE_EQ(parse_cli({}, &c_fp8), RAD_OK);
            omni::ResolvedDefaults rd_fp8;
            omni::resolve_auto_defaults(ctx_fp8, &c_fp8, &rd_fp8, empty_env);
            CHECK(c_fp8.ngram_placement == TablePlacement::Auto);
            CHECK_EQ(c_fp8.given.count("--ngram-placement"), (size_t)0);
            REQUIRE(rd_fp8.find("ngram-placement") != nullptr);
            CHECK_EQ(rd_fp8.find("ngram-placement")->value, std::string("auto"));
            CHECK_EQ(rd_fp8.find("ngram-placement")->source, omni::DefaultSource::AutoHw);
            CHECK(!rd_fp8.find("ngram-placement")->changed_from_base);
            CHECK_EQ(rd_fp8.find("ngram-placement")->opt_out_hint, std::string("--ngram-placement disk"));

            /* Explicit --ngram-placement disk ALWAYS wins even on generous RAM hosts, AND frees
             * the 19.1 GiB PLE RAM pin so prefix_cache_mib can scale higher than RAM-resident PLE! */
            Config c_fp8_d;
            REQUIRE_EQ(parse_cli({ "--ngram-placement", "disk" }, &c_fp8_d), RAD_OK);
            omni::ResolvedDefaults rd_fp8_d;
            omni::resolve_auto_defaults(ctx_fp8, &c_fp8_d, &rd_fp8_d, empty_env);
            CHECK(c_fp8_d.ngram_placement == TablePlacement::Disk);
            CHECK_EQ(rd_fp8_d.find("ngram-placement")->source, omni::DefaultSource::UserOverride);
            CHECK(c_fp8.prefix_cache_mib <= c_fp8_d.prefix_cache_mib);

            /* Unprobed PLE (ple_ngram_bytes == 0) on a 72 GiB host (>= 40 + 24 GiB) keeps Auto
             * (RAM) and MUST deduct the conservative 40 GiB PLE fallback from prefix_cache_mib
             * so prefix cache never overcommits host RAM, AND double-resolve is idempotent! */
            omni::AutoPolicyContext ctx_unprobed = ctx;
            ctx_unprobed.host_mem_avail_bytes  = 80ll << 30;
            ctx_unprobed.host_mem_usable_bytes = 72ll << 30;
            ctx_unprobed.ple_ngram_bytes       = 0;
            Config c_up_ram, c_up_disk;
            REQUIRE_EQ(parse_cli({}, &c_up_ram), RAD_OK);
            REQUIRE_EQ(parse_cli({ "--ngram-placement", "disk" }, &c_up_disk), RAD_OK);
            omni::ResolvedDefaults rd_up_ram, rd_up_ram2, rd_up_disk;
            omni::resolve_auto_defaults(ctx_unprobed, &c_up_ram, &rd_up_ram, empty_env);
            omni::resolve_auto_defaults(ctx_unprobed, &c_up_disk, &rd_up_disk, empty_env);
            CHECK(c_up_ram.ngram_placement == TablePlacement::Auto);
            CHECK(c_up_disk.ngram_placement == TablePlacement::Disk);
            /* 72 GiB - 40 GiB = 32 GiB usable (RAM PLE) vs 72 GiB usable (Disk PLE) -> strictly smaller prefix cache! */
            CHECK(c_up_ram.prefix_cache_mib < c_up_disk.prefix_cache_mib);
            /* Double-resolve idempotency on RAM branch + tight-RAM Disk -> ample-RAM Auto rollback! */
            const int64_t pfx_first = c_up_ram.prefix_cache_mib;
            omni::resolve_auto_defaults(ctx_unprobed, &c_up_ram, &rd_up_ram2, empty_env);
            CHECK(c_up_ram.ngram_placement == TablePlacement::Auto);
            CHECK_EQ(c_up_ram.prefix_cache_mib, pfx_first);
            CHECK_EQ(rd_up_ram.entries.size(), rd_up_ram2.entries.size());

            Config c_toggle;
            REQUIRE_EQ(parse_cli({}, &c_toggle), RAD_OK);
            omni::ResolvedDefaults rd_t1, rd_t2, rd_t3;
            omni::resolve_auto_defaults(ctx, &c_toggle, &rd_t1, empty_env);
            CHECK(c_toggle.ngram_placement == TablePlacement::Disk);
            CHECK_EQ(c_toggle.given.count("--ngram-placement"), (size_t)1);
            omni::resolve_auto_defaults(ctx, &c_toggle, &rd_t2, empty_env);
            CHECK(c_toggle.ngram_placement == TablePlacement::Disk);
            omni::resolve_auto_defaults(ctx_unprobed, &c_toggle, &rd_t3, empty_env);
            CHECK(c_toggle.ngram_placement == TablePlacement::Auto);
            CHECK_EQ(c_toggle.given.count("--ngram-placement"), (size_t)0);
        }

        /* Ample RAM branch (b): 38.1 GiB BF16 PLE on 96 GB host (~88 GiB usable >= 62.1 GiB) -> Auto (RAM),
         * while on 64 GB host (~58 GiB usable < 62.1 GiB) -> Disk! */
        {
            omni::AutoPolicyContext ctx_bf16 = ctx;
            ctx_bf16.ple_ngram_bytes       = (int64_t)(38.1 * (double)(1ll << 30));
            ctx_bf16.host_mem_usable_bytes = 88ll << 30;
            Config c_hi;
            REQUIRE_EQ(parse_cli({}, &c_hi), RAD_OK);
            omni::ResolvedDefaults rd_hi;
            omni::resolve_auto_defaults(ctx_bf16, &c_hi, &rd_hi, empty_env);
            CHECK(c_hi.ngram_placement == TablePlacement::Auto);
            CHECK_EQ(rd_hi.find("ngram-placement")->source, omni::DefaultSource::AutoHw);

            ctx_bf16.host_mem_usable_bytes = 58ll << 30; /* 58 < 38.1 + 24 = 62.1 GiB -> Disk */
            Config c_lo;
            REQUIRE_EQ(parse_cli({}, &c_lo), RAD_OK);
            omni::ResolvedDefaults rd_lo;
            omni::resolve_auto_defaults(ctx_bf16, &c_lo, &rd_lo, empty_env);
            CHECK(c_lo.ngram_placement == TablePlacement::Disk);
            CHECK_EQ(rd_lo.find("ngram-placement")->source, omni::DefaultSource::AutoModel);
        }

        /* Tight RAM branch with FP8 PLE: 32 GB host (~28 GiB usable < 19.1 + 24 = 43.1 GiB) -> Disk! */
        {
            omni::AutoPolicyContext ctx_32g = ctx;
            ctx_32g.host_mem_usable_bytes = 28ll << 30;
            ctx_32g.ple_ngram_bytes       = (int64_t)(19.1 * (double)(1ll << 30));
            Config c_32g;
            REQUIRE_EQ(parse_cli({}, &c_32g), RAD_OK);
            omni::ResolvedDefaults rd_32g;
            omni::resolve_auto_defaults(ctx_32g, &c_32g, &rd_32g, empty_env);
            CHECK(c_32g.ngram_placement == TablePlacement::Disk);
            CHECK_EQ(rd_32g.find("ngram-placement")->source, omni::DefaultSource::AutoModel);
        }

        /* Explicit --ngram-placement disk -> LegacyOptinIgnored (user provenance preserved, not omni-auto) */
        Config c_disk;
        REQUIRE_EQ(parse_cli({ "--ngram-placement", "disk" }, &c_disk), RAD_OK);
        omni::ResolvedDefaults rd_disk;
        omni::resolve_auto_defaults(ctx, &c_disk, &rd_disk, empty_env);
        CHECK(c_disk.ngram_placement == TablePlacement::Disk);
        CHECK(c_disk.given.at("--ngram-placement").rfind("omni-auto", 0) != 0);
        REQUIRE(rd_disk.find("ngram-placement") != nullptr);
        CHECK_EQ(rd_disk.find("ngram-placement")->value, std::string("disk"));
        CHECK_EQ(rd_disk.find("ngram-placement")->source, omni::DefaultSource::LegacyOptinIgnored);

        /* Explicit --ngram-placement disk=DIR -> UserOverride, never leaks DIR into /server_info */
        Config c_diskdir;
        REQUIRE_EQ(parse_cli({ "--ngram-placement", "disk=/mnt/secret-nvme" }, &c_diskdir), RAD_OK);
        omni::ResolvedDefaults rd_diskdir;
        omni::resolve_auto_defaults(ctx, &c_diskdir, &rd_diskdir, empty_env);
        CHECK(c_diskdir.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_diskdir.ngram_disk_dir, std::string("/mnt/secret-nvme"));
        REQUIRE(rd_diskdir.find("ngram-placement") != nullptr);
        CHECK_EQ(rd_diskdir.find("ngram-placement")->value, std::string("disk"));
        CHECK_EQ(rd_diskdir.find("ngram-placement")->source, omni::DefaultSource::UserOverride);
        CHECK(rd_diskdir.to_json().find("secret-nvme") == std::string::npos);

        /* Explicit user overrides (ram / vram) win */
        Config c_ram;
        REQUIRE_EQ(parse_cli({ "--ngram-placement", "ram" }, &c_ram), RAD_OK);
        omni::ResolvedDefaults rd_ram;
        omni::resolve_auto_defaults(ctx, &c_ram, &rd_ram, empty_env);
        CHECK(c_ram.ngram_placement == TablePlacement::Ram);
        CHECK_EQ(rd_ram.find("ngram-placement")->value, std::string("ram"));
        CHECK_EQ(rd_ram.find("ngram-placement")->source, omni::DefaultSource::UserOverride);

        Config c_ovr;
        REQUIRE_EQ(parse_cli({ "--ngram-placement", "vram" }, &c_ovr), RAD_OK);
        omni::ResolvedDefaults rd_ovr;
        omni::resolve_auto_defaults(ctx, &c_ovr, &rd_ovr, empty_env);
        CHECK(c_ovr.ngram_placement == TablePlacement::Vram);
        CHECK_EQ(rd_ovr.find("ngram-placement")->value, std::string("vram"));
        CHECK_EQ(rd_ovr.find("ngram-placement")->source, omni::DefaultSource::UserOverride);

        /* Explicit --ngram-placement auto opts out cleanly */
        Config c_auto;
        REQUIRE_EQ(parse_cli({ "--ngram-placement", "auto" }, &c_auto), RAD_OK);
        omni::ResolvedDefaults rd_auto;
        omni::resolve_auto_defaults(ctx, &c_auto, &rd_auto, empty_env);
        CHECK(c_auto.ngram_placement == TablePlacement::Auto);
        CHECK_EQ(rd_auto.find("ngram-placement")->value, std::string("auto"));
        CHECK_EQ(rd_auto.find("ngram-placement")->source, omni::DefaultSource::OptOut);

        /* --no-omni-defaults keeps Auto */
        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx, &c_off, &rd_off, empty_env);
        CHECK(c_off.ngram_placement == TablePlacement::Auto);
        CHECK_EQ(c_off.given.count("--ngram-placement"), (size_t)0);
        REQUIRE(rd_off.find("ngram-placement") != nullptr);
        CHECK_EQ(rd_off.find("ngram-placement")->source, omni::DefaultSource::OptOut);

        /* Non-qwen4exp arch leaves ngram-placement untouched (Auto, no entry) */
        omni::AutoPolicyContext non_q4 = ctx;
        non_q4.model_arch = "gemma4";
        non_q4.model_name = "Gemma-4-31B-it";
        Config c_non_q4;
        REQUIRE_EQ(parse_cli({}, &c_non_q4), RAD_OK);
        omni::ResolvedDefaults rd_non_q4;
        omni::resolve_auto_defaults(non_q4, &c_non_q4, &rd_non_q4, empty_env);
        CHECK(c_non_q4.ngram_placement == TablePlacement::Auto);
        CHECK(rd_non_q4.find("ngram-placement") == nullptr);

        /* Solo Dual-GPU (TP=2, 2x24 GB or 2x32 GB) also defaults to Disk (0 B VRAM, 0 B pinned RAM) */
        omni::AutoPolicyContext tp2 = ctx;
        tp2.tp = 2;
        tp2.n_cards = 2;
        tp2.min_card_vram_bytes = 24ll << 30;
        tp2.min_card_free_vram_bytes = 21ll << 30;
        tp2.vram_co_resident = 0;
        Config c_tp2;
        REQUIRE_EQ(parse_cli({}, &c_tp2), RAD_OK);
        omni::ResolvedDefaults rd_tp2;
        omni::resolve_auto_defaults(tp2, &c_tp2, &rd_tp2, empty_env);
        CHECK(c_tp2.ngram_placement == TablePlacement::Disk);

        /* Solo 64 GiB / 96 GiB single-GPU also defaults to Disk (preserves VRAM for KV & co-residency) */
        omni::AutoPolicyContext solo64 = ctx;
        solo64.min_card_vram_bytes = 96ll << 30;
        solo64.min_card_free_vram_bytes = 92ll << 30;
        solo64.vram_co_resident = 0;
        solo64.host_mem_usable_bytes = 48ll << 30;
        Config c_solo64;
        REQUIRE_EQ(parse_cli({}, &c_solo64), RAD_OK);
        omni::ResolvedDefaults rd_solo64;
        omni::resolve_auto_defaults(solo64, &c_solo64, &rd_solo64, empty_env);
        CHECK(c_solo64.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_solo64.prefix_cache_mib, 4096);

        /* Solo 16 GiB desktop GPU with 11.5 GiB post-headroom claimable (raw free >= 75%,
         * vram_co_resident=0) keeps full solo prefix_cache_mib (no false co-resident halving) */
        omni::AutoPolicyContext solo16 = ctx;
        solo16.min_card_vram_bytes = 16ll << 30;
        solo16.min_card_free_vram_bytes = (11ll << 30) + (512ll << 20);
        solo16.vram_co_resident = 0;
        solo16.host_mem_usable_bytes = 32ll << 30;
        Config c_solo16;
        REQUIRE_EQ(parse_cli({}, &c_solo16), RAD_OK);
        omni::ResolvedDefaults rd_solo16;
        omni::resolve_auto_defaults(solo16, &c_solo16, &rd_solo16, empty_env);
        CHECK(c_solo16.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_solo16.prefix_cache_mib, 2048); /* full solo tier, not halved */

        /* Heterogeneous multi-GPU (32G w/ 16G free + 16G w/ 15G free -> vram_co_resident=1) */
        omni::AutoPolicyContext hetero = tp2;
        hetero.min_card_vram_bytes = 16ll << 30;
        hetero.min_card_free_vram_bytes = 15ll << 30;
        hetero.vram_co_resident = 1;
        hetero.host_mem_usable_bytes = 32ll << 30;
        Config c_hetero;
        REQUIRE_EQ(parse_cli({}, &c_hetero), RAD_OK);
        omni::ResolvedDefaults rd_hetero;
        omni::resolve_auto_defaults(hetero, &c_hetero, &rd_hetero, empty_env);
        CHECK(c_hetero.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_hetero.prefix_cache_mib, 1024); /* halved from 2048 */

        /* Co-resident Dual-GPU (TP=2, only 18 GiB/card claimable < 20 GiB) keeps disk & halves prefix-cache-mib */
        omni::AutoPolicyContext tp2_shared = tp2;
        tp2_shared.min_card_vram_bytes = 32ll << 30;
        tp2_shared.min_card_free_vram_bytes = 18ll << 30;
        tp2_shared.vram_co_resident = 1;
        tp2_shared.host_mem_usable_bytes = 48ll << 30;
        Config c_tp2_shared;
        REQUIRE_EQ(parse_cli({}, &c_tp2_shared), RAD_OK);
        omni::ResolvedDefaults rd_tp2_shared;
        omni::resolve_auto_defaults(tp2_shared, &c_tp2_shared, &rd_tp2_shared, empty_env);
        CHECK(c_tp2_shared.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_tp2_shared.prefix_cache_mib, 2048);

        /* Co-resident 16 GB .omni sharing a 32 GB GPU (16 GiB free VRAM, 32 GiB usable RAM) */
        omni::AutoPolicyContext shared_32g = ctx;
        shared_32g.min_card_vram_bytes = 32ll << 30;
        shared_32g.min_card_free_vram_bytes = 16ll << 30;
        shared_32g.host_mem_avail_bytes = 64ll << 30;
        shared_32g.host_mem_usable_bytes = 32ll << 30;
        Config c_sh;
        REQUIRE_EQ(parse_cli({}, &c_sh), RAD_OK);
        omni::ResolvedDefaults rd_sh;
        omni::resolve_auto_defaults(shared_32g, &c_sh, &rd_sh, empty_env);
        CHECK(c_sh.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_sh.prefix_cache_mib, 1024); /* halved from 2048 for co-residency */
        CHECK(c_sh.checkpoint_draft_window);

        /* Co-resident GPU 0 on 2x 32 GB Fleet box (fleet_managed=true, 48 GiB usable RAM) */
        omni::AutoPolicyContext fleet_gpu0 = ctx;
        fleet_gpu0.fleet_managed = true;
        fleet_gpu0.min_card_vram_bytes = 32ll << 30;
        fleet_gpu0.min_card_free_vram_bytes = 30ll << 30;
        fleet_gpu0.host_mem_usable_bytes = 48ll << 30;
        Config c_fl;
        REQUIRE_EQ(parse_cli({}, &c_fl), RAD_OK);
        omni::ResolvedDefaults rd_fl;
        omni::resolve_auto_defaults(fleet_gpu0, &c_fl, &rd_fl, empty_env);
        CHECK(c_fl.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_fl.prefix_cache_mib, 2048);
        const json j_fl = json::parse(rd_fl.to_json());
        CHECK_EQ(j_fl["context"].value("fleet_managed", false), true);
        CHECK_EQ(j_fl["context"].value("min_card_free_vram_mib", 0ll), 30720ll);
        CHECK_EQ(j_fl["context"].value("host_mem_usable_mib", 0ll), 49152ll);

        /* Tight usable RAM (6 GiB usable despite 64 GiB raw MemAvailable) backs off host prefix cache
         * cleanly while keeping ngram-placement: disk (0 B pinned RAM!) */
        omni::AutoPolicyContext tight = ctx;
        tight.host_mem_avail_bytes = 64ll << 30;
        tight.host_mem_usable_bytes = 6ll << 30;
        Config c_tight;
        REQUIRE_EQ(parse_cli({}, &c_tight), RAD_OK);
        omni::ResolvedDefaults rd_tight;
        omni::resolve_auto_defaults(tight, &c_tight, &rd_tight, empty_env);
        CHECK_EQ(c_tight.prefix_cache_mib, 0);
        CHECK(!c_tight.checkpoint_draft_window);
        CHECK(c_tight.ngram_placement == TablePlacement::Disk);

        /* Measured zero usable RAM / zero free VRAM is NOT treated as unset fallback;
         * ngram-placement stays disk because disk uses 0 B VRAM and 0 B pinned RAM */
        omni::AutoPolicyContext zero_ram = ctx;
        zero_ram.host_mem_avail_bytes = 64ll << 30;
        zero_ram.host_mem_usable_bytes = 0;
        Config c_zero_ram;
        REQUIRE_EQ(parse_cli({}, &c_zero_ram), RAD_OK);
        omni::ResolvedDefaults rd_zero_ram;
        omni::resolve_auto_defaults(zero_ram, &c_zero_ram, &rd_zero_ram, empty_env);
        CHECK_EQ(c_zero_ram.prefix_cache_mib, 0);
        CHECK(!c_zero_ram.checkpoint_draft_window);
        CHECK(c_zero_ram.ngram_placement == TablePlacement::Disk);

        omni::AutoPolicyContext zero_vram = ctx;
        zero_vram.min_card_vram_bytes = 64ll << 30;
        zero_vram.min_card_free_vram_bytes = 0;
        zero_vram.host_mem_usable_bytes = 48ll << 30;
        Config c_zero_vram;
        REQUIRE_EQ(parse_cli({}, &c_zero_vram), RAD_OK);
        omni::ResolvedDefaults rd_zero_vram;
        omni::resolve_auto_defaults(zero_vram, &c_zero_vram, &rd_zero_vram, empty_env);
        CHECK(c_zero_vram.ngram_placement == TablePlacement::Disk);
        CHECK_EQ(c_zero_vram.prefix_cache_mib, 2048); /* co-resident halved */
    }

    /* 6. YAML checkpoint-draft-window: false disables auto checkpoint-draft-window */
    {
        const std::string yaml =
            "models:\n"
            "  q4:\n"
            "    model: /m/q4.rad\n"
            "    checkpoint-draft-window: false\n";
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::parse(yaml, "test.yaml", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), (size_t)1);
        CHECK(!fc.models[0].cfg.checkpoint_draft_window);
        CHECK_EQ(fc.models[0].cfg.given.count("--checkpoint-draft-window"), (size_t)1);

        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.host_mem_avail_bytes = 64ll << 30;
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &fc.models[0].cfg, &rd, empty_env);
        CHECK(!fc.models[0].cfg.checkpoint_draft_window);
        CHECK_EQ(rd.find("checkpoint-draft-window")->source, omni::DefaultSource::OptOut);
    }
}

TEST(hats_route_sampling_and_tools_neutral_auto_defaults) {
    auto empty_env = [](const char*) -> const char* { return nullptr; };
    /* 1. Active omni-defaults on .omni container with embedded default HATS:
     *    hats-route-sampling defaults ON, while hats-tools-neutral defaults strictly OFF
     *    so real-world agent harnesses keep full HATS steering alongside client tools. */
    {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.container_kind        = "omni";
        ctx.is_omni_container     = true;
        ctx.omni_has_default_hats = true;
        ctx.probe.control_vector_ok = true;
        Config cfg;
        REQUIRE_EQ(parse_cli({}, &cfg), RAD_OK);
        CHECK_EQ(cfg.hats_tools_neutral, std::string("off"));
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &cfg, &rd, empty_env);

        const auto* hrs = rd.find("hats-route-sampling");
        const auto* htn = rd.find("hats-tools-neutral");
        REQUIRE(hrs != nullptr);
        REQUIRE(htn != nullptr);
        CHECK_EQ(hrs->value, std::string("on"));
        CHECK_EQ(hrs->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(hrs->opt_out_hint, std::string("--hats-route-sampling off"));
        CHECK_EQ(htn->value, std::string("off"));
        CHECK_EQ(htn->source, omni::DefaultSource::BaseDefault);
        CHECK(!htn->changed_from_base);
        CHECK_EQ(htn->opt_out_hint, std::string("--hats-tools-neutral off"));

        const std::string blk = rd.format_startup_block();
        CHECK(blk.find("hats-route-sampling=on") != std::string::npos);
        CHECK(blk.find("--hats-route-sampling off") != std::string::npos);
        CHECK(blk.find("hats-tools-neutral=on") == std::string::npos);

        const json j = json::parse(rd.to_json());
        CHECK_EQ(j["settings"]["hats-route-sampling"]["value"], "on");
        CHECK_EQ(j["settings"]["hats-route-sampling"]["opt_out"], "--hats-route-sampling off");
        CHECK_EQ(j["settings"]["hats-tools-neutral"]["value"], "off");
        CHECK_EQ(j["settings"]["hats-tools-neutral"]["source"], "base-default");
        CHECK_EQ(j["settings"]["hats-tools-neutral"]["opt_out"], "--hats-tools-neutral off");

        /* Post-declare reflection when no CAST vector actually loaded flips hats-route-sampling off. */
        omni::refresh_post_declare_defaults(cfg, false, false, "off", false, &rd, -1, /*hats_cast_loaded=*/0);
        CHECK_EQ(rd.find("hats-route-sampling")->value, std::string("off"));
        CHECK_EQ(rd.find("hats-route-sampling")->source, omni::DefaultSource::BaseDefault);
        CHECK_EQ(rd.find("hats-tools-neutral")->value, std::string("off"));
    }

    /* 2. Explicit opt-outs (--hats-route-sampling off / --hats-tools-neutral off|auto),
     *    --no-omni-defaults, and explicit opt-in (--hats-tools-neutral on). */
    {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.container_kind        = "omni";
        ctx.is_omni_container     = true;
        ctx.omni_has_default_hats = true;
        ctx.probe.control_vector_ok = true;

        Config cfg_optout;
        REQUIRE_EQ(parse_cli({ "--hats-route-sampling", "off", "--hats-tools-neutral", "off" }, &cfg_optout), RAD_OK);
        omni::ResolvedDefaults rd_optout;
        omni::resolve_auto_defaults(ctx, &cfg_optout, &rd_optout, empty_env);
        CHECK_EQ(rd_optout.find("hats-route-sampling")->value, std::string("off"));
        CHECK_EQ(rd_optout.find("hats-route-sampling")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_optout.find("hats-tools-neutral")->value, std::string("off"));
        CHECK_EQ(rd_optout.find("hats-tools-neutral")->source, omni::DefaultSource::LegacyOptinIgnored);

        /* `--hats-tools-neutral auto` resolves strictly to off as well. */
        Config cfg_auto;
        REQUIRE_EQ(parse_cli({ "--hats-tools-neutral", "auto" }, &cfg_auto), RAD_OK);
        omni::ResolvedDefaults rd_auto;
        omni::resolve_auto_defaults(ctx, &cfg_auto, &rd_auto, empty_env);
        CHECK_EQ(rd_auto.find("hats-tools-neutral")->value, std::string("off"));
        CHECK_EQ(rd_auto.find("hats-tools-neutral")->source, omni::DefaultSource::LegacyOptinIgnored);

        Config cfg_no_omni;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &cfg_no_omni), RAD_OK);
        omni::ResolvedDefaults rd_no_omni;
        omni::resolve_auto_defaults(ctx, &cfg_no_omni, &rd_no_omni, empty_env);
        CHECK_EQ(rd_no_omni.find("hats-route-sampling")->value, std::string("off"));
        CHECK_EQ(rd_no_omni.find("hats-route-sampling")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_no_omni.find("hats-tools-neutral")->value, std::string("off"));
        CHECK_EQ(rd_no_omni.find("hats-tools-neutral")->source, omni::DefaultSource::BaseDefault);

        /* Explicit opt-in `--hats-tools-neutral on` enables pass-through as UserOverride. */
        Config cfg_optin;
        REQUIRE_EQ(parse_cli({ "--hats-tools-neutral", "on" }, &cfg_optin), RAD_OK);
        omni::ResolvedDefaults rd_optin;
        omni::resolve_auto_defaults(ctx, &cfg_optin, &rd_optin, empty_env);
        CHECK_EQ(rd_optin.find("hats-tools-neutral")->value, std::string("on"));
        CHECK_EQ(rd_optin.find("hats-tools-neutral")->source, omni::DefaultSource::UserOverride);
        CHECK(rd_optin.find("hats-tools-neutral")->changed_from_base);
    }
}

/* 12. v3.1.0 empirically-verified model profiles: Muse Glimmer 1.5 (VerifiedI8 + DFlash2
 *     lossless draft-coupling=on + draft-verify=block + T=1.0/top_p=1.0/min_p=0.005) and
 *     NemoChonk (VerifiedFp8 + T=1.0/top_p=1.0/min_p=0.005), opt-outs, & mode safety. */
TEST(v310_museglimmer_and_nemochonk_verified_profiles) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto empty_env = map_env({});

    auto make_muse_ctx = [](const char* arch = "museglimmer", bool with_df2 = true) {
        omni::AutoPolicyContext ctx;
        ctx.gpu_arch                = "gfx1201";
        ctx.device_backend          = "aql";
        ctx.n_cards                 = 2;
        ctx.min_card_vram_bytes     = 32LL << 30;
        ctx.host_mem_avail_bytes    = 64LL << 30;
        ctx.tp                      = 2;
        ctx.p2p_ok                  = true;
        ctx.model_arch              = arch;
        ctx.container_kind          = "omni";
        ctx.has_dflash2             = with_df2;
        ctx.has_dflash2_act_i8      = with_df2;
        ctx.has_dflash_couple_ops   = with_df2;
        ctx.has_spechub_device      = true;
        ctx.probe.draft_depth       = with_df2 ? 15 : 0;
        ctx.probe.draft_depth_fixed = with_df2 ? 1 : 0;
        ctx.probe.chain_pays        = RAD_CHAIN_ALWAYS;
        ctx.probe.control_vector_ok = 1;
        return ctx;
    };

    auto make_nemochonk_ctx = [](const char* arch = "mistrallarge5") {
        omni::AutoPolicyContext ctx;
        ctx.gpu_arch                = "gfx1201";
        ctx.device_backend          = "aql";
        ctx.n_cards                 = 2;
        ctx.min_card_vram_bytes     = 32LL << 30;
        ctx.host_mem_avail_bytes    = 64LL << 30;
        ctx.tp                      = 2;
        ctx.p2p_ok                  = true;
        ctx.model_arch              = arch;
        ctx.container_kind          = "omni";
        ctx.has_dflash2             = false;
        ctx.probe.kv_fp8_ok         = 1;
        ctx.probe.draft_depth       = 3;
        ctx.probe.draft_depth_fixed = 0;
        ctx.probe.chain_pays        = RAD_CHAIN_ALWAYS;
        ctx.probe.control_vector_ok = 1;
        return ctx;
    };

    /* 1. Muse Glimmer 1.5 (`museglimmer` & `museglimmer_ktq`): VerifiedI8 + DFlash2
     *    lossless draft-coupling=on + draft-verify=block + official sampling (min_p=0.005). */
    for (const char* arch : { "museglimmer", "museglimmer_ktq" }) {
        const auto ctx = make_muse_ctx(arch, /*with_df2=*/true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);

        CHECK_EQ(c.kv_cache_dtype, std::string("i8"));
        CHECK(c.draft_coupling);
        CHECK(c.draft_verify_block);
        CHECK(!c.draft_depth_adaptive);
        CHECK(!c.draft_suffix);
        CHECK_EQ(c.n_spec, -1);  /* never mutates Muse DFlash2 depth (stays probe's 15) */
        CHECK_EQ(rd.effective_n_spec, 15);
        CHECK_EQ(rd.model_profile.profile_id, std::string("museglimmer-1.5"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
        CHECK_EQ(rd.model_profile.kv_cache_dtype, std::string("i8"));
        CHECK_NEAR(rd.model_profile.effective_sampling.temp, 1.0f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 1.0f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.min_p, 0.005f, 1e-6);

        REQUIRE(rd.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("kv-cache-dtype")->value, std::string("i8"));
        CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::AutoModel);
        CHECK(!rd.find("kv-cache-dtype")->is_lossy_guard);

        REQUIRE(rd.find("draft-coupling") != nullptr);
        CHECK_EQ(rd.find("draft-coupling")->value, std::string("on"));
        CHECK_EQ(rd.find("draft-coupling")->source, omni::DefaultSource::AutoModel);

        REQUIRE(rd.find("draft-verify") != nullptr);
        CHECK_EQ(rd.find("draft-verify")->value, std::string("block"));
        CHECK_EQ(rd.find("draft-verify")->source, omni::DefaultSource::AutoModel);

        REQUIRE(rd.find("default-min-p") != nullptr);
        CHECK_EQ(rd.find("default-min-p")->value, std::string("0.005"));
        CHECK_EQ(rd.find("default-min-p")->source, omni::DefaultSource::AutoModel);

        /* Auto-enabled draft-coupling activates spechub-chain on AQL! */
        REQUIRE(rd.find("spechub-chain") != nullptr);
        CHECK_EQ(rd.find("spechub-chain")->value, std::string("on"));

        const std::string blk = rd.format_startup_block();
        CHECK(blk.find("profile  : museglimmer-1.5 (kv=i8 [verified-i8]") != std::string::npos);
        CHECK(blk.find("min_p=0.005") != std::string::npos);
        CHECK(blk.find("draft-verify=block [auto-model]") != std::string::npos);

        const json j = json::parse(rd.to_json());
        CHECK_EQ(j["model_profile"].value("id", ""), std::string("museglimmer-1.5"));
        CHECK_EQ(j["model_profile"].value("kv_test_status", ""), std::string("verified-i8"));
        CHECK_NEAR(j["model_profile"]["sampling_defaults"].value("min_p", -1.0), 0.005, 1e-6);
        CHECK_EQ(j["settings"]["draft-verify"].value("value", ""), std::string("block"));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 8192, 131072, &rd));
    }

    /* 2. Muse Glimmer 1.5 opt-outs, overrides, legacy opt-ins, and incompatible flags. */
    {
        const auto ctx = make_muse_ctx("museglimmer", /*with_df2=*/true);

        /* Explicit --kv-cache-dtype bf16 opts out cleanly (no redundant i8 advisory) */
        Config c_kv;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "bf16" }, &c_kv), RAD_OK);
        omni::ResolvedDefaults rd_kv;
        omni::resolve_auto_defaults(ctx, &c_kv, &rd_kv, empty_env);
        CHECK_EQ(c_kv.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd_kv.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);
        CHECK(c_kv.draft_coupling);
        CHECK(c_kv.draft_verify_block);
        CHECK(!omni::evaluate_kv_vram_advisory(c_kv, 8192, 131072, &rd_kv));

        /* Explicit --draft-coupling off prevents both draft-coupling and draft-verify=block */
        Config c_nocoup;
        REQUIRE_EQ(parse_cli({ "--draft-coupling", "off" }, &c_nocoup), RAD_OK);
        omni::ResolvedDefaults rd_nocoup;
        omni::resolve_auto_defaults(ctx, &c_nocoup, &rd_nocoup, empty_env);
        CHECK(!c_nocoup.draft_coupling);
        CHECK(!c_nocoup.draft_verify_block);
        CHECK_EQ(rd_nocoup.find("draft-coupling")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_nocoup.find("draft-verify")->value, std::string("token"));
        CHECK_EQ(rd_nocoup.find("draft-verify")->source, omni::DefaultSource::BaseDefault);

        /* Explicit --draft-verify token opts out cleanly without enabling draft-coupling */
        Config c_tok;
        REQUIRE_EQ(parse_cli({ "--draft-verify", "token" }, &c_tok), RAD_OK);
        omni::ResolvedDefaults rd_tok;
        omni::resolve_auto_defaults(ctx, &c_tok, &rd_tok, empty_env);
        CHECK(!c_tok.draft_coupling);
        CHECK(!c_tok.draft_verify_block);
        CHECK_EQ(rd_tok.find("draft-verify")->value, std::string("token"));
        CHECK_EQ(rd_tok.find("draft-verify")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_tok.find("draft-coupling")->value, std::string("off"));
        CHECK_EQ(rd_tok.find("draft-coupling")->source, omni::DefaultSource::BaseDefault);

        /* Explicit --draft-coupling on alone keeps token verify (does NOT silently force block) */
        Config c_conly;
        REQUIRE_EQ(parse_cli({ "--draft-coupling", "on" }, &c_conly), RAD_OK);
        omni::ResolvedDefaults rd_conly;
        omni::resolve_auto_defaults(ctx, &c_conly, &rd_conly, empty_env);
        CHECK(c_conly.draft_coupling);
        CHECK(!c_conly.draft_verify_block);
        CHECK_EQ(rd_conly.find("draft-coupling")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd_conly.find("draft-verify")->value, std::string("token"));

        /* Explicit --draft-verify block (with or without --draft-coupling on) -> LegacyOptinIgnored */
        Config c_leg;
        REQUIRE_EQ(parse_cli({ "--draft-verify", "block" }, &c_leg), RAD_OK);
        omni::ResolvedDefaults rd_leg;
        omni::resolve_auto_defaults(ctx, &c_leg, &rd_leg, empty_env);
        CHECK(c_leg.draft_coupling);
        CHECK(c_leg.draft_verify_block);
        CHECK_EQ(rd_leg.find("draft-coupling")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd_leg.find("draft-verify")->source, omni::DefaultSource::LegacyOptinIgnored);

        /* Explicit --draft-verify traversal --draft-coupling on -> UserOverride */
        Config c_trav;
        REQUIRE_EQ(parse_cli({ "--draft-coupling", "on", "--draft-verify", "traversal" }, &c_trav), RAD_OK);
        omni::ResolvedDefaults rd_trav;
        omni::resolve_auto_defaults(ctx, &c_trav, &rd_trav, empty_env);
        CHECK(c_trav.draft_coupling);
        CHECK(c_trav.draft_verify_traversal);
        CHECK(!c_trav.draft_verify_block);
        CHECK_EQ(rd_trav.find("draft-verify")->value, std::string("traversal"));
        CHECK_EQ(rd_trav.find("draft-verify")->source, omni::DefaultSource::UserOverride);

        /* Incompatible flags (--draft-depth adaptive, --grammar-jump-forward on, --draft-suffix on,
         * --num-speculative-tokens 0, and --num-speculative-tokens 31 > RAD_MTP_COUPLE_MAX_ROUNDS)
         * MUST NOT auto-enable draft-coupling / draft-verify=block! */
        for (const auto& flags : std::vector<std::vector<const char*>>{
                 { "--draft-depth", "adaptive" },
                 { "--grammar-jump-forward", "on" },
                 { "--draft-suffix", "on" },
                 { "--num-speculative-tokens", "0" },
                 { "--num-speculative-tokens", "31" },
             }) {
            Config cx;
            REQUIRE_EQ(parse_cli(flags, &cx), RAD_OK);
            omni::ResolvedDefaults rdx;
            omni::resolve_auto_defaults(ctx, &cx, &rdx, empty_env);
            CHECK(!cx.draft_verify_block);
        }

        /* Probe depth > RAD_MTP_COUPLE_MAX_ROUNDS (15), e.g. block_size=32 (draft_depth=31),
         * MUST NOT auto-enable draft-coupling or draft-verify=block (would fail RAD_E_UNSUPPORTED). */
        auto deep_ctx = ctx;
        deep_ctx.probe.draft_depth = 31;
        Config c_deep;
        REQUIRE_EQ(parse_cli({}, &c_deep), RAD_OK);
        omni::ResolvedDefaults rd_deep;
        omni::resolve_auto_defaults(deep_ctx, &c_deep, &rd_deep, empty_env);
        CHECK(!c_deep.draft_coupling);
        CHECK(!c_deep.draft_verify_block);
        CHECK_EQ(rd_deep.find("draft-verify")->value, std::string("token"));
        CHECK_EQ(rd_deep.find("draft-verify")->source, omni::DefaultSource::BaseDefault);

        /* Missing coupled DFlash2 ops or tree_pays=1 -> keeps coupling/block off */
        auto no_ops = ctx;
        no_ops.has_dflash_couple_ops = false;
        Config c_noops;
        REQUIRE_EQ(parse_cli({}, &c_noops), RAD_OK);
        omni::ResolvedDefaults rd_noops;
        omni::resolve_auto_defaults(no_ops, &c_noops, &rd_noops, empty_env);
        CHECK(!c_noops.draft_coupling);
        CHECK(!c_noops.draft_verify_block);

        auto tree_ctx = ctx;
        tree_ctx.probe.tree_pays = 1;
        Config c_tree;
        REQUIRE_EQ(parse_cli({}, &c_tree), RAD_OK);
        omni::ResolvedDefaults rd_tree;
        omni::resolve_auto_defaults(tree_ctx, &c_tree, &rd_tree, empty_env);
        CHECK(!c_tree.draft_coupling);
        CHECK(!c_tree.draft_verify_block);

        /* Standalone Muse trunk without DFlash2: promotes i8 KV, leaves drafting untouched */
        const auto trunk_ctx = make_muse_ctx("museglimmer", /*with_df2=*/false);
        Config c_trunk;
        REQUIRE_EQ(parse_cli({}, &c_trunk), RAD_OK);
        omni::ResolvedDefaults rd_trunk;
        omni::resolve_auto_defaults(trunk_ctx, &c_trunk, &rd_trunk, empty_env);
        CHECK_EQ(c_trunk.kv_cache_dtype, std::string("i8"));
        CHECK(!c_trunk.draft_coupling);
        CHECK(!c_trunk.draft_verify_block);
        CHECK(rd_trunk.find("draft-verify") == nullptr);
    }

    /* 3. Muse Glimmer 1.5 deterministic / KLD / calib / capture / --no-omni-defaults safety. */
    {
        const auto ctx = make_muse_ctx("museglimmer", /*with_df2=*/true);

        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx, &c_off, &rd_off, empty_env);
        CHECK_EQ(c_off.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_off.draft_coupling);
        CHECK(!c_off.draft_verify_block);
        CHECK_NEAR(rd_off.model_profile.effective_sampling.min_p, 0.0f, 1e-6);
        CHECK_EQ(rd_off.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_off.find("draft-coupling")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_off.find("draft-verify")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_off.find("default-min-p")->source, omni::DefaultSource::OptOut);

        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(ctx, &c_det, &rd_det, empty_env);
        CHECK_EQ(c_det.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_det.draft_coupling);
        CHECK(!c_det.draft_verify_block);

        Config c_kld;
        REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl" }, &c_kld), RAD_OK);
        omni::ResolvedDefaults rd_kld;
        omni::resolve_auto_defaults(ctx, &c_kld, &rd_kld, empty_env);
        CHECK_EQ(c_kld.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_kld.draft_coupling);
        CHECK(!c_kld.draft_verify_block);

        Config c_cal;
        REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
        omni::ResolvedDefaults rd_cal;
        omni::resolve_auto_defaults(ctx, &c_cal, &rd_cal, empty_env);
        CHECK_EQ(c_cal.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_cal.draft_coupling);
        CHECK(!c_cal.draft_verify_block);

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(ctx, &c_cap, &rd_cap,
                                    map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
        CHECK_EQ(c_cap.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_cap.draft_coupling);
        CHECK(!c_cap.draft_verify_block);
    }

    /* 4. NemoChonk (`mistrallarge5` & `nemochonk_ktq`): VerifiedFp8 + official sampling. */
    for (const char* arch : { "mistrallarge5", "nemochonk_ktq" }) {
        const auto ctx = make_nemochonk_ctx(arch);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);

        CHECK_EQ(c.kv_cache_dtype, std::string("fp8"));
        CHECK_EQ(rd.model_profile.profile_id, std::string("nemochonk"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedFp8);
        CHECK_EQ(rd.model_profile.kv_cache_dtype, std::string("fp8"));
        CHECK_NEAR(rd.model_profile.effective_sampling.temp, 1.0f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 1.0f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.min_p, 0.005f, 1e-6);

        REQUIRE(rd.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("kv-cache-dtype")->value, std::string("fp8"));
        CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(rd.find("kv-cache-dtype")->opt_out_hint, std::string("--kv-cache-dtype bf16"));
        CHECK(!rd.find("kv-cache-dtype")->is_lossy_guard);

        REQUIRE(rd.find("default-min-p") != nullptr);
        CHECK_EQ(rd.find("default-min-p")->value, std::string("0.005"));
        CHECK_EQ(rd.find("default-min-p")->source, omni::DefaultSource::AutoModel);

        const std::string blk = rd.format_startup_block();
        CHECK(blk.find("profile  : nemochonk (kv=fp8 [verified-fp8]") != std::string::npos);
        CHECK(blk.find("min_p=0.005") != std::string::npos);
        for (const std::string& line : rd.format_startup_lines()) {
            if (line.find("lossy    :") != std::string::npos)
                CHECK(line.find("kv-cache-dtype") == std::string::npos);
        }

        const json j = json::parse(rd.to_json());
        CHECK_EQ(j["model_profile"].value("id", ""), std::string("nemochonk"));
        CHECK_EQ(j["model_profile"].value("kv_test_status", ""), std::string("verified-fp8"));
        CHECK_EQ(j["model_profile"].value("kv_cache_dtype", ""), std::string("fp8"));
        CHECK_NEAR(j["model_profile"]["sampling_defaults"].value("min_p", -1.0), 0.005, 1e-6);
        CHECK(!omni::evaluate_kv_vram_advisory(c, 8192, 131072, &rd));
    }

    /* 5. NemoChonk opt-outs, legacy opt-in, kv_fp8_ok guard, and deterministic/kill-switch revert. */
    {
        const auto ctx = make_nemochonk_ctx("mistrallarge5");

        /* Explicit --kv-cache-dtype bf16 opts out cleanly (no bogus i8 advisory) */
        Config c_bf16;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "bf16" }, &c_bf16), RAD_OK);
        omni::ResolvedDefaults rd_bf16;
        omni::resolve_auto_defaults(ctx, &c_bf16, &rd_bf16, empty_env);
        CHECK_EQ(c_bf16.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd_bf16.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);
        CHECK(!omni::evaluate_kv_vram_advisory(c_bf16, 8192, 131072, &rd_bf16));

        /* Explicit --kv-cache-dtype fp8 -> LegacyOptinIgnored */
        Config c_fp8;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "fp8" }, &c_fp8), RAD_OK);
        omni::ResolvedDefaults rd_fp8;
        omni::resolve_auto_defaults(ctx, &c_fp8, &rd_fp8, empty_env);
        CHECK_EQ(c_fp8.kv_cache_dtype, std::string("fp8"));
        CHECK_EQ(rd_fp8.find("kv-cache-dtype")->source, omni::DefaultSource::LegacyOptinIgnored);

        /* Plugin without kv_fp8_ok == 1 safely stays lossless bf16, does NOT advertise unsupported
         * --kv-cache-dtype fp8 opt-in or lossy-guard, and never emits a KV VRAM advisory. */
        auto no_fp8_ctx = ctx;
        no_fp8_ctx.probe.kv_fp8_ok = 0;
        Config c_nofp8;
        REQUIRE_EQ(parse_cli({}, &c_nofp8), RAD_OK);
        omni::ResolvedDefaults rd_nofp8;
        omni::resolve_auto_defaults(no_fp8_ctx, &c_nofp8, &rd_nofp8, empty_env);
        CHECK_EQ(c_nofp8.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd_nofp8.find("kv-cache-dtype")->source, omni::DefaultSource::BaseDefault);
        CHECK_EQ(rd_nofp8.find("kv-cache-dtype")->opt_out_hint, std::string("--kv-cache-dtype bf16"));
        CHECK(!rd_nofp8.find("kv-cache-dtype")->is_lossy_guard);
        CHECK(!omni::evaluate_kv_vram_advisory(c_nofp8, 8192, 131072, &rd_nofp8));

        /* Same with --no-omni-defaults on kv_fp8_ok == 0: stays BaseDefault (never falsely OptOut
         * from an unsupported fp8 mode) and never advertises fp8. */
        Config c_nofp8_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_nofp8_off), RAD_OK);
        omni::ResolvedDefaults rd_nofp8_off;
        omni::resolve_auto_defaults(no_fp8_ctx, &c_nofp8_off, &rd_nofp8_off, empty_env);
        CHECK_EQ(c_nofp8_off.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd_nofp8_off.find("kv-cache-dtype")->source, omni::DefaultSource::BaseDefault);
        CHECK_EQ(rd_nofp8_off.find("kv-cache-dtype")->opt_out_hint, std::string("--kv-cache-dtype bf16"));
        CHECK(!rd_nofp8_off.find("kv-cache-dtype")->is_lossy_guard);

        /* --no-omni-defaults reverts fp8 -> bf16 and min_p -> 0 */
        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx, &c_off, &rd_off, empty_env);
        CHECK_EQ(c_off.kv_cache_dtype, std::string("bf16"));
        CHECK_NEAR(rd_off.model_profile.effective_sampling.min_p, 0.0f, 1e-6);
        CHECK_EQ(rd_off.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);

        /* --deterministic, KLD, calib, and cvec capture revert fp8 -> bf16 */
        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(ctx, &c_det, &rd_det, empty_env);
        CHECK_EQ(c_det.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd_det.find("kv-cache-dtype")->source, omni::DefaultSource::BaseDefault);

        Config c_kld;
        REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl" }, &c_kld), RAD_OK);
        omni::ResolvedDefaults rd_kld;
        omni::resolve_auto_defaults(ctx, &c_kld, &rd_kld, empty_env);
        CHECK_EQ(c_kld.kv_cache_dtype, std::string("bf16"));

        Config c_cal;
        REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
        omni::ResolvedDefaults rd_cal;
        omni::resolve_auto_defaults(ctx, &c_cal, &rd_cal, empty_env);
        CHECK_EQ(c_cal.kv_cache_dtype, std::string("bf16"));

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(ctx, &c_cap, &rd_cap,
                                    map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
        CHECK_EQ(c_cap.kv_cache_dtype, std::string("bf16"));

        /* 5b. NemoChonk DFlash2 vs MTP-3 draft defaults (v3.4.0 fix):
         *     - MTP-3 (has_dflash2 == false) keeps draft-coupling=off, draft-verify=token.
         *     - Non-causal DFlash2 (dflash2_is_causal == false, e.g. TensorFold / sh0wie grafts)
         *       declares NO coupled MTP planes in arch/mistrallarge5 and MUST keep
         *       draft-coupling=off, draft-verify=token, and trained depth (15) so zero-flag boot
         *       never crashes with "architecture declared no coupled MTP planes".
         *     - Causal DFlash2 (dflash2_is_causal == true, tlwu) resolves num-speculative-tokens
         *       to d=3 (block=4) or EWMA d=7 + draft-coupling=on + draft-verify=block, while
         *       explicit --num-speculative-tokens 7|15|0, --draft-verify token, and
         *       --no-omni-defaults all behave cleanly. */
        CHECK(!c_fp8.draft_coupling);
        CHECK(!c_fp8.draft_verify_block);

        auto df2_ctx = make_nemochonk_ctx("mistrallarge5");
        df2_ctx.has_dflash2 = true;
        df2_ctx.dflash2_is_causal = false;
        df2_ctx.dflash2_arch_allows_couple = false;
        df2_ctx.has_dflash_couple_ops = true;
        df2_ctx.probe.draft_depth = 15;
        df2_ctx.probe.draft_depth_fixed = 1;
        df2_ctx.probe.tree_pays = 0;

        Config c_df2;
        REQUIRE_EQ(parse_cli({}, &c_df2), RAD_OK);
        omni::ResolvedDefaults rd_df2;
        omni::resolve_auto_defaults(df2_ctx, &c_df2, &rd_df2, empty_env);
        CHECK_EQ(c_df2.n_spec, -1);  /* non-causal stays at trained probe.draft_depth (15) */
        CHECK_EQ(rd_df2.effective_n_spec, 15);
        CHECK(rd_df2.find("num-speculative-tokens") == nullptr);
        CHECK(!c_df2.draft_coupling);
        CHECK(!c_df2.draft_verify_block);
        REQUIRE(rd_df2.find("draft-coupling") != nullptr);
        CHECK_EQ(rd_df2.find("draft-coupling")->value, std::string("off"));
        CHECK_EQ(rd_df2.find("draft-coupling")->source, omni::DefaultSource::BaseDefault);
        REQUIRE(rd_df2.find("draft-verify") != nullptr);
        CHECK_EQ(rd_df2.find("draft-verify")->value, std::string("token"));
        CHECK_EQ(rd_df2.find("draft-verify")->source, omni::DefaultSource::BaseDefault);

        /* Even if dflash2_arch_allows_couple is left at default true, profile
         * dflash2_couple_requires_causal=true still prevents non-causal NemoChonk coupling! */
        auto df2_ctx_def = df2_ctx;
        df2_ctx_def.dflash2_arch_allows_couple = true;
        Config c_df2_def;
        REQUIRE_EQ(parse_cli({}, &c_df2_def), RAD_OK);
        omni::ResolvedDefaults rd_df2_def;
        omni::resolve_auto_defaults(df2_ctx_def, &c_df2_def, &rd_df2_def, empty_env);
        CHECK(!c_df2_def.draft_coupling);
        CHECK(!c_df2_def.draft_verify_block);

        /* Causal flag with dflash2_arch_allows_couple=false (e.g. block_readout/mixed-KV graft)
         * also stays safely uncoupled! */
        auto df2_ctx_nc_arch = df2_ctx;
        df2_ctx_nc_arch.dflash2_is_causal = true;
        df2_ctx_nc_arch.dflash2_arch_allows_couple = false;
        Config c_df2_nca;
        REQUIRE_EQ(parse_cli({}, &c_df2_nca), RAD_OK);
        omni::ResolvedDefaults rd_df2_nca;
        omni::resolve_auto_defaults(df2_ctx_nc_arch, &c_df2_nca, &rd_df2_nca, empty_env);
        CHECK(!c_df2_nca.draft_coupling);
        CHECK(!c_df2_nca.draft_verify_block);
        CHECK(!c_df2_nca.draft_depth_adaptive);
        CHECK_EQ(c_df2_nca.n_spec, 3); /* causal depth still applies, while coupling stays off */
        REQUIRE(rd_df2_nca.find("draft-coupling") != nullptr);
        CHECK_EQ(rd_df2_nca.find("draft-coupling")->value, std::string("off"));
        CHECK(rd_df2_nca.find("draft-coupling")->reason.find("DFlash2 variant declares no coupled MTP planes") != std::string::npos);

        /* Explicit user --draft-verify token stays token / coupling off. */
        Config c_df2_tok;
        REQUIRE_EQ(parse_cli({ "--draft-verify", "token" }, &c_df2_tok), RAD_OK);
        omni::ResolvedDefaults rd_df2_tok;
        omni::resolve_auto_defaults(df2_ctx, &c_df2_tok, &rd_df2_tok, empty_env);
        CHECK(!c_df2_tok.draft_verify_block);
        CHECK(!c_df2_tok.draft_coupling);

        /* 5c. Causal tlwu NemoChonk DFlash2 (mistrallarge5 & nemochonk_ktq):
         *     - All-VRAM (e.g. TP=2 2x32GB): auto-enables CausalDflashEwma (draft-depth=adaptive,
         *       d in {3,5,7}), caps num-speculative-tokens=7 (halving staging rings & keeping GDP
         *       state_copies=2), AND enables lossless draft-coupling=on + draft-verify=block!
         *     - ExpertTiered (e.g. TP=1 32GB / 16GB or --placement expert_tiered): stays fixed
         *       d=3 (block=4) + lossless draft-coupling=on + draft-verify=block (0% regression!). */
        for (const char* arch : { "mistrallarge5", "nemochonk_ktq" }) {
            auto cdf2 = make_nemochonk_ctx(arch);
            cdf2.has_dflash2 = true;
            cdf2.dflash2_is_causal = true;
            cdf2.has_dflash_couple_ops = true;
            cdf2.probe.draft_depth = 15;
            cdf2.probe.draft_depth_fixed = 1;
            cdf2.probe.tree_pays = 0;
            cdf2.static_weight_bytes_per_card = 4LL << 30;
            cdf2.expert_weight_bytes_per_card = 21LL << 30;  /* 25 GiB/card <= 30 GiB -> All-VRAM */

            Config c_ew;
            REQUIRE_EQ(parse_cli({}, &c_ew), RAD_OK);
            omni::ResolvedDefaults rd_ew;
            omni::resolve_auto_defaults(cdf2, &c_ew, &rd_ew, empty_env);
            CHECK(c_ew.draft_depth_adaptive);
            CHECK_EQ(c_ew.n_spec, 7);
            CHECK_EQ(rd_ew.effective_n_spec, 7);
            CHECK(c_ew.draft_coupling);
            CHECK(c_ew.draft_verify_block);
            REQUIRE(rd_ew.find("draft-depth") != nullptr);
            CHECK_EQ(rd_ew.find("draft-depth")->value, std::string("adaptive"));
            CHECK_EQ(rd_ew.find("draft-depth")->source, omni::DefaultSource::AutoModel);
            REQUIRE(rd_ew.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rd_ew.find("num-speculative-tokens")->value, std::string("7"));
            CHECK_EQ(rd_ew.find("num-speculative-tokens")->base_value, std::string("15"));
            CHECK_EQ(rd_ew.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);
            REQUIRE(rd_ew.find("draft-verify") != nullptr);
            CHECK_EQ(rd_ew.find("draft-verify")->value, std::string("block"));
            CHECK_EQ(rd_ew.find("draft-verify")->source, omni::DefaultSource::AutoModel);
            const std::string blk = rd_ew.format_startup_block();
            CHECK(blk.find("DFlash2 d=7") != std::string::npos);
            CHECK(blk.find("num-speculative-tokens=7 [auto-model]") != std::string::npos);
            const json j = json::parse(rd_ew.to_json());
            CHECK_EQ(j["settings"]["draft-depth"].value("value", ""), std::string("adaptive"));
            CHECK_EQ(j["settings"]["num-speculative-tokens"].value("value", ""), std::string("7"));
            CHECK_EQ(j["settings"]["num-speculative-tokens"].value("base", ""), std::string("15"));
            CHECK_EQ(j["settings"]["num-speculative-tokens"].value("source", ""), std::string("auto-model"));

            /* Idempotency: re-resolving the same Config keeps adaptive d=7 + block verify. */
            omni::ResolvedDefaults rd_ew_again;
            omni::resolve_auto_defaults(cdf2, &c_ew, &rd_ew_again, empty_env);
            CHECK(c_ew.draft_depth_adaptive);
            CHECK_EQ(c_ew.n_spec, 7);
            CHECK(c_ew.draft_verify_block);
            CHECK_EQ(rd_ew_again.effective_n_spec, 7);
            REQUIRE(rd_ew_again.find("draft-depth") != nullptr);
            CHECK_EQ(rd_ew_again.find("draft-depth")->source, omni::DefaultSource::AutoModel);
            REQUIRE(rd_ew_again.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rd_ew_again.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);

            /* ExpertTiered (1x32GB with 51 GiB weights): zero-flag stays fixed d=3 + block verify! */
            auto cdf2_tiered = cdf2;
            cdf2_tiered.n_cards = 1;
            cdf2_tiered.tp = 1;
            cdf2_tiered.static_weight_bytes_per_card = 8LL << 30;
            cdf2_tiered.expert_weight_bytes_per_card = 43LL << 30;  /* 51 GiB > 30 GiB -> ExpertTiered */
            Config c_t3;
            REQUIRE_EQ(parse_cli({}, &c_t3), RAD_OK);
            omni::ResolvedDefaults rd_t3;
            omni::resolve_auto_defaults(cdf2_tiered, &c_t3, &rd_t3, empty_env);
            CHECK(!c_t3.draft_depth_adaptive);
            CHECK_EQ(c_t3.n_spec, 3);
            CHECK_EQ(rd_t3.effective_n_spec, 3);
            CHECK(c_t3.draft_coupling);
            CHECK(c_t3.draft_verify_block);
            REQUIRE(rd_t3.find("draft-depth") != nullptr);
            CHECK_EQ(rd_t3.find("draft-depth")->value, std::string("fixed"));
            CHECK_EQ(rd_t3.find("draft-depth")->source, omni::DefaultSource::BaseDefault);
            REQUIRE(rd_t3.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rd_t3.find("num-speculative-tokens")->value, std::string("3"));
            CHECK_EQ(rd_t3.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);

            /* Explicit --draft-depth adaptive on ExpertTiered STILL keeps lossless block verify
             * and caps n_spec=7 (eliminating the -11.2% token-verify regression on 1x32GB)! */
            Config c_t_adapt;
            REQUIRE_EQ(parse_cli({ "--draft-depth", "adaptive" }, &c_t_adapt), RAD_OK);
            omni::ResolvedDefaults rd_t_adapt;
            omni::resolve_auto_defaults(cdf2_tiered, &c_t_adapt, &rd_t_adapt, empty_env);
            CHECK(c_t_adapt.draft_depth_adaptive);
            CHECK_EQ(c_t_adapt.n_spec, 7);
            CHECK(c_t_adapt.draft_coupling);
            CHECK(c_t_adapt.draft_verify_block);
        }

        /* Explicit user overrides on causal tlwu NemoChonk DFlash2:
         * --num-speculative-tokens 7|15|3|0, --draft-depth 3|fixed|adaptive, --draft-verify token,
         * --placement expert_tiered, and --no-omni-defaults / --deterministic all behave cleanly. */
        auto cdf2 = make_nemochonk_ctx("mistrallarge5");
        cdf2.has_dflash2 = true;
        cdf2.dflash2_is_causal = true;
        cdf2.has_dflash_couple_ops = true;
        cdf2.probe.draft_depth = 15;
        cdf2.probe.draft_depth_fixed = 1;
        cdf2.probe.tree_pays = 0;

        {
            /* Explicit --num-speculative-tokens 7 locks fixed depth 7 + block verify. */
            Config c7;
            REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "7" }, &c7), RAD_OK);
            omni::ResolvedDefaults rd7;
            omni::resolve_auto_defaults(cdf2, &c7, &rd7, empty_env);
            CHECK(!c7.draft_depth_adaptive);
            CHECK_EQ(c7.n_spec, 7);
            CHECK_EQ(rd7.effective_n_spec, 7);
            CHECK(c7.draft_coupling);
            CHECK(c7.draft_verify_block);
            REQUIRE(rd7.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rd7.find("num-speculative-tokens")->value, std::string("7"));
            CHECK_EQ(rd7.find("num-speculative-tokens")->source, omni::DefaultSource::UserOverride);
        }
        {
            Config c15;
            REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "15" }, &c15), RAD_OK);
            omni::ResolvedDefaults rd15;
            omni::resolve_auto_defaults(cdf2, &c15, &rd15, empty_env);
            CHECK(!c15.draft_depth_adaptive);
            CHECK_EQ(c15.n_spec, 15);
            CHECK_EQ(rd15.effective_n_spec, 15);
            CHECK(c15.draft_coupling);
            CHECK(c15.draft_verify_block);
            REQUIRE(rd15.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rd15.find("num-speculative-tokens")->value, std::string("15"));
            CHECK_EQ(rd15.find("num-speculative-tokens")->source, omni::DefaultSource::OptOut);
        }
        {
            /* Explicit --num-speculative-tokens 3 locks fixed d=3 + block verify. */
            Config c3_exp;
            REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "3" }, &c3_exp), RAD_OK);
            omni::ResolvedDefaults rd3_exp;
            omni::resolve_auto_defaults(cdf2, &c3_exp, &rd3_exp, empty_env);
            CHECK(!c3_exp.draft_depth_adaptive);
            CHECK_EQ(c3_exp.n_spec, 3);
            CHECK_EQ(rd3_exp.effective_n_spec, 3);
            CHECK(c3_exp.draft_verify_block);
            REQUIRE(rd3_exp.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rd3_exp.find("num-speculative-tokens")->source,
                     omni::DefaultSource::LegacyOptinIgnored);
        }
        {
            /* Explicit numeric --draft-depth 3 locks fixed d=3 + block verify (disables EWMA). */
            Config cd3;
            REQUIRE_EQ(parse_cli({ "--draft-depth", "3" }, &cd3), RAD_OK);
            omni::ResolvedDefaults rdd3;
            omni::resolve_auto_defaults(cdf2, &cd3, &rdd3, empty_env);
            CHECK(!cd3.draft_depth_adaptive);
            CHECK_EQ(cd3.n_spec, 3);
            CHECK(cd3.draft_coupling);
            CHECK(cd3.draft_verify_block);
            REQUIRE(rdd3.find("draft-depth") != nullptr);
            CHECK_EQ(rdd3.find("draft-depth")->source, omni::DefaultSource::OptOut);
        }
        {
            /* Explicit --draft-depth fixed reverts to fixed causal d=3 + block verify. */
            Config cdfix;
            REQUIRE_EQ(parse_cli({ "--draft-depth", "fixed" }, &cdfix), RAD_OK);
            omni::ResolvedDefaults rddfix;
            omni::resolve_auto_defaults(cdf2, &cdfix, &rddfix, empty_env);
            CHECK(!cdfix.draft_depth_adaptive);
            CHECK_EQ(cdfix.n_spec, 3);
            CHECK(cdfix.draft_coupling);
            CHECK(cdfix.draft_verify_block);
            REQUIRE(rddfix.find("draft-depth") != nullptr);
            CHECK_EQ(rddfix.find("draft-depth")->source, omni::DefaultSource::OptOut);
        }
        {
            /* Explicit --placement expert_tiered keeps fixed d=3 + block verify. */
            Config cpl;
            REQUIRE_EQ(parse_cli({ "--placement", "expert_tiered" }, &cpl), RAD_OK);
            omni::ResolvedDefaults rdpl;
            omni::resolve_auto_defaults(cdf2, &cpl, &rdpl, empty_env);
            CHECK(!cpl.draft_depth_adaptive);
            CHECK_EQ(cpl.n_spec, 3);
            CHECK(cpl.draft_coupling);
            CHECK(cpl.draft_verify_block);
        }
        {
            /* Explicit --num-speculative-tokens 0 disables speculation and block-verify. */
            Config c0;
            REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "0" }, &c0), RAD_OK);
            omni::ResolvedDefaults rd0;
            omni::resolve_auto_defaults(cdf2, &c0, &rd0, empty_env);
            CHECK(!c0.draft_depth_adaptive);
            CHECK_EQ(c0.n_spec, 0);
            CHECK_EQ(rd0.effective_n_spec, 0);
            CHECK(!c0.draft_coupling);
            CHECK(!c0.draft_verify_block);
            REQUIRE(rd0.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rd0.find("num-speculative-tokens")->source, omni::DefaultSource::OptOut);
        }
        {
            /* --num-speculative-tokens auto on all-VRAM resolves to adaptive d=7 + block verify. */
            Config cauto;
            REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "auto" }, &cauto), RAD_OK);
            omni::ResolvedDefaults rdauto;
            omni::resolve_auto_defaults(cdf2, &cauto, &rdauto, empty_env);
            CHECK(cauto.draft_depth_adaptive);
            CHECK_EQ(cauto.n_spec, 7);
            CHECK_EQ(rdauto.effective_n_spec, 7);
            CHECK(cauto.draft_verify_block);
            REQUIRE(rdauto.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rdauto.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);
        }
        {
            /* Opting out of block verify (--draft-verify token) keeps fixed causal d=3 + token! */
            Config ctok;
            REQUIRE_EQ(parse_cli({ "--draft-verify", "token" }, &ctok), RAD_OK);
            omni::ResolvedDefaults rdtok;
            omni::resolve_auto_defaults(cdf2, &ctok, &rdtok, empty_env);
            CHECK(!ctok.draft_depth_adaptive);
            CHECK_EQ(ctok.n_spec, 3);
            CHECK_EQ(rdtok.effective_n_spec, 3);
            CHECK(!ctok.draft_verify_block);
            CHECK(!ctok.draft_coupling);
        }
        {
            /* --no-omni-defaults reverts causal depth back to stock trained 15 + fixed + token verify. */
            Config coff;
            REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &coff), RAD_OK);
            omni::ResolvedDefaults rdoff;
            omni::resolve_auto_defaults(cdf2, &coff, &rdoff, empty_env);
            CHECK(!coff.draft_depth_adaptive);
            CHECK_EQ(coff.n_spec, -1);
            CHECK_EQ(rdoff.effective_n_spec, 15);
            CHECK(!coff.draft_coupling);
            CHECK(!coff.draft_verify_block);
            REQUIRE(rdoff.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rdoff.find("num-speculative-tokens")->value, std::string("15"));
            CHECK_EQ(rdoff.find("num-speculative-tokens")->source, omni::DefaultSource::OptOut);
        }
        {
            /* --deterministic keeps stock trained depth (15) + fixed + token verify. */
            Config cdet;
            REQUIRE_EQ(parse_cli({ "--deterministic" }, &cdet), RAD_OK);
            omni::ResolvedDefaults rddet;
            omni::resolve_auto_defaults(cdf2, &cdet, &rddet, empty_env);
            CHECK(!cdet.draft_depth_adaptive);
            CHECK_EQ(cdet.n_spec, -1);
            CHECK_EQ(rddet.effective_n_spec, 15);
            CHECK(!cdet.draft_coupling);
            CHECK(!cdet.draft_verify_block);
        }
        {
            /* KLD / calib / cvec-capture force effective_n_spec=0 and disable adaptive & block verify. */
            Config ckld;
            REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl" }, &ckld), RAD_OK);
            omni::ResolvedDefaults rdkld;
            omni::resolve_auto_defaults(cdf2, &ckld, &rdkld, empty_env);
            CHECK(!ckld.draft_depth_adaptive);
            CHECK_EQ(rdkld.effective_n_spec, 0);
            REQUIRE(rdkld.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rdkld.find("num-speculative-tokens")->value, std::string("0"));
            CHECK(!ckld.draft_coupling);
            CHECK(!ckld.draft_verify_block);

            Config ccap;
            REQUIRE_EQ(parse_cli({}, &ccap), RAD_OK);
            omni::ResolvedDefaults rdcap;
            omni::resolve_auto_defaults(cdf2, &ccap, &rdcap,
                                        map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
            CHECK(!ccap.draft_depth_adaptive);
            CHECK_EQ(rdcap.effective_n_spec, 0);
            REQUIRE(rdcap.find("num-speculative-tokens") != nullptr);
            CHECK_EQ(rdcap.find("num-speculative-tokens")->value, std::string("0"));
            CHECK(!ccap.draft_coupling);
            CHECK(!ccap.draft_verify_block);
        }
        {
            /* --draft-coupling off and missing couple ops still get causal d=3 while keeping
             * draft-depth=fixed, draft-coupling=off, and draft-verify=token. */
            Config ccoff;
            REQUIRE_EQ(parse_cli({ "--draft-coupling", "off" }, &ccoff), RAD_OK);
            omni::ResolvedDefaults rdcoff;
            omni::resolve_auto_defaults(cdf2, &ccoff, &rdcoff, empty_env);
            CHECK(!ccoff.draft_depth_adaptive);
            CHECK_EQ(ccoff.n_spec, 3);
            CHECK_EQ(rdcoff.effective_n_spec, 3);
            CHECK(!ccoff.draft_coupling);
            CHECK(!ccoff.draft_verify_block);

            auto nocouple = cdf2;
            nocouple.has_dflash_couple_ops = false;
            Config cnc;
            REQUIRE_EQ(parse_cli({}, &cnc), RAD_OK);
            omni::ResolvedDefaults rdnc;
            omni::resolve_auto_defaults(nocouple, &cnc, &rdnc, empty_env);
            CHECK(!cnc.draft_depth_adaptive);
            CHECK_EQ(cnc.n_spec, 3);
            CHECK_EQ(rdnc.effective_n_spec, 3);
            CHECK(!cnc.draft_coupling);
            CHECK(!cnc.draft_verify_block);
        }
        {
            /* --grammar-jump-forward on keeps fixed causal d=3 and does not enable incompatible
             * block-verify; explicit --draft-depth adaptive caps n_spec=7 + enables block verify;
             * explicit --draft-depth adaptive --num-speculative-tokens 15 respects 15 + block verify! */
            Config cgjf;
            REQUIRE_EQ(parse_cli({ "--grammar-jump-forward", "on" }, &cgjf), RAD_OK);
            omni::ResolvedDefaults rdgjf;
            omni::resolve_auto_defaults(cdf2, &cgjf, &rdgjf, empty_env);
            CHECK(!cgjf.draft_depth_adaptive);
            CHECK_EQ(cgjf.n_spec, 3);
            CHECK_EQ(rdgjf.effective_n_spec, 3);
            CHECK(!cgjf.draft_verify_block);

            Config cadapt;
            REQUIRE_EQ(parse_cli({ "--draft-depth", "adaptive" }, &cadapt), RAD_OK);
            omni::ResolvedDefaults rdadapt;
            omni::resolve_auto_defaults(cdf2, &cadapt, &rdadapt, empty_env);
            CHECK(cadapt.draft_depth_adaptive);
            CHECK_EQ(cadapt.n_spec, 7);
            CHECK_EQ(rdadapt.effective_n_spec, 7);
            CHECK(cadapt.draft_coupling);
            CHECK(cadapt.draft_verify_block);

            Config cadapt15;
            REQUIRE_EQ(parse_cli({ "--draft-depth", "adaptive", "--num-speculative-tokens", "15" }, &cadapt15), RAD_OK);
            omni::ResolvedDefaults rdadapt15;
            omni::resolve_auto_defaults(cdf2, &cadapt15, &rdadapt15, empty_env);
            CHECK(cadapt15.draft_depth_adaptive);
            CHECK_EQ(cadapt15.n_spec, 15);
            CHECK_EQ(rdadapt15.effective_n_spec, 15);
            CHECK(cadapt15.draft_coupling);
            CHECK(cadapt15.draft_verify_block);
        }
        {
            /* MTP-3 NemoChonk (has_dflash2 == false, probe.draft_depth == 3, unfixed) stays
             * 100% unchanged: no num-speculative-tokens mutation, no draft-coupling/block-verify. */
            auto mtp_ctx = make_nemochonk_ctx("mistrallarge5");
            mtp_ctx.has_dflash2 = false;
            mtp_ctx.dflash2_is_causal = false;
            mtp_ctx.probe.draft_depth = 3;
            mtp_ctx.probe.draft_depth_fixed = 0;
            Config cmtp;
            REQUIRE_EQ(parse_cli({}, &cmtp), RAD_OK);
            omni::ResolvedDefaults rdmtp;
            omni::resolve_auto_defaults(mtp_ctx, &cmtp, &rdmtp, empty_env);
            CHECK_EQ(cmtp.n_spec, -1);
            CHECK_EQ(rdmtp.effective_n_spec, 3);
            CHECK(!cmtp.draft_coupling);
            CHECK(!cmtp.draft_verify_block);
            CHECK(rdmtp.find("num-speculative-tokens") == nullptr);
            CHECK(rdmtp.find("draft-coupling") == nullptr);
            CHECK(rdmtp.find("draft-verify") == nullptr);
        }
    }

    /* 6. Token-fallback safety: unknown arch_id MUST NEVER match VerifiedI8/VerifiedFp8/MuseBlockVerify! */
    {
        auto unk_muse = make_muse_ctx("", /*with_df2=*/true);
        unk_muse.model_name = "Meta/Muse-Glimmer-1.5-30B";
        Config c_um;
        REQUIRE_EQ(parse_cli({}, &c_um), RAD_OK);
        omni::ResolvedDefaults rd_um;
        omni::resolve_auto_defaults(unk_muse, &c_um, &rd_um, empty_env);
        CHECK(!rd_um.model_profile.matched);
        CHECK_EQ(c_um.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_um.draft_coupling);
        CHECK(!c_um.draft_verify_block);

        auto unk_nc = make_nemochonk_ctx("");
        unk_nc.model_name = "mistralai/NemoChonk-Nano-95B";
        Config c_un;
        REQUIRE_EQ(parse_cli({}, &c_un), RAD_OK);
        omni::ResolvedDefaults rd_un;
        omni::resolve_auto_defaults(unk_nc, &c_un, &rd_un, empty_env);
        CHECK(!rd_un.model_profile.matched);
        CHECK_EQ(c_un.kv_cache_dtype, std::string("bf16"));
    }
}

TEST(v310_vram_tiered_i6r_i4r_and_16gb_arena_guard) {
    const auto empty_env = map_env({});

    auto make_qwen38_27b_ctx = [](int64_t card_vram, int64_t free_vram, int tp,
                                  int64_t static_w, bool i6r_ok, bool i4r_ok, bool i8_ok,
                                  int i64r_ok = -1) {
        omni::AutoPolicyContext ctx;
        ctx.gpu_arch                     = i6r_ok ? "gfx1201" : "sm_120";
        ctx.device_backend               = i6r_ok ? "aql" : "cuda";
        ctx.n_cards                      = tp;
        ctx.tp                           = tp;
        ctx.min_card_vram_bytes          = card_vram;
        ctx.min_card_free_vram_bytes     = free_vram;
        ctx.host_mem_avail_bytes         = 64LL << 30;
        ctx.model_arch                   = "qwen35";
        ctx.model_head_dim               = 256;
        ctx.model_gqa                    = 6;
        ctx.static_weight_bytes_per_card = static_w;
        ctx.has_kv_i8_ops                = i8_ok;
        ctx.has_kv_i6r_ops               = i6r_ok;
        ctx.has_kv_i64r_ops              = (i64r_ok < 0) ? i6r_ok : (i64r_ok != 0);
        ctx.has_kv_i4r_ops               = i4r_ok;
        ctx.container_kind               = "omni";
        return ctx;
    };

    /* 1. Qwen3.8-27B on 32 GB RDNA4 (plenty of post-weight headroom: 30 - 13 = 17 GiB >= 6 GiB):
     *    promotes VerifiedI6_4r ("i6-4r") and keeps max_tok = 2048. */
    {
        const auto ctx = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 1, 13LL << 30, true, true, true, true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(c.max_tok, 2048);
        CHECK_EQ(rd.model_profile.profile_id, std::string("qwen3.8-27b"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK_EQ(rd.model_profile.kv_cache_dtype, std::string("i6-4r"));
        CHECK_NEAR(rd.model_profile.effective_sampling.temp, 0.6f, 1e-6);
        CHECK_NEAR(rd.model_profile.effective_sampling.top_p, 0.95f, 1e-6);
        CHECK_EQ(rd.model_profile.effective_sampling.top_k, 20);
        REQUIRE(rd.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("kv-cache-dtype")->value, std::string("i6-4r"));
        CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::AutoModel);
        CHECK(rd.find("max-num-batched-tokens") == nullptr);
        const std::string blk = rd.format_startup_block();
        CHECK(blk.find("profile  : qwen3.8-27b (kv=i6-4r [verified-i6-4r]") != std::string::npos);
        CHECK(!omni::evaluate_kv_vram_advisory(c, 8192, 131072, &rd));
    }

    /* 2. Qwen3.8-27B on 16 GB card (e.g. --gpu-memory-mib 15360 -> 15 GiB <= 18 GiB, static=12 GiB >= 10 GiB):
     *    promotes tight-VRAM VerifiedI4rTight ("i4r") AND tight-static 16 GB guard caps max_tok = 256! */
    {
        const auto ctx = make_qwen38_27b_ctx(16LL << 30, 15LL << 30, 1, 12LL << 30, true, true, true, true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i4r"));
        CHECK_EQ(c.max_tok, 256);
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI4rTight);
        REQUIRE(rd.find("kv-cache-dtype") != nullptr);
        CHECK_EQ(rd.find("kv-cache-dtype")->value, std::string("i4r"));
        CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::AutoHw);
        REQUIRE(rd.find("max-num-batched-tokens") != nullptr);
        CHECK_EQ(rd.find("max-num-batched-tokens")->value, std::string("256"));
        CHECK_EQ(rd.find("max-num-batched-tokens")->source, omni::DefaultSource::AutoHw);
        CHECK_EQ(rd.find("max-num-batched-tokens")->opt_out_hint, std::string("--max-num-batched-tokens 2048"));
        const std::string blk = rd.format_startup_block();
        CHECK(blk.find("profile  : qwen3.8-27b (kv=i4r [verified-i4r-tight]") != std::string::npos);
        CHECK(blk.find("max-num-batched-tokens=256 [auto-hw] (--max-num-batched-tokens 2048)") != std::string::npos);
    }

    /* 3. Qwen3.8-27B on 32 GB tp=1 with heavy weights leaving < 6 GiB headroom (30 - 25 = 5 GiB):
     *    promotes tight-VRAM "i4r", while max_tok stays 2048 (> 18 GiB card).
     *    On tp=2 with identical per-card numbers, stays "i6-4r" (32 GB tight rule is tp=1 only). */
    {
        const auto ctx_tp1 = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 1, 25LL << 30, true, true, true, true);
        Config c1;
        REQUIRE_EQ(parse_cli({}, &c1), RAD_OK);
        omni::ResolvedDefaults rd1;
        omni::resolve_auto_defaults(ctx_tp1, &c1, &rd1, empty_env);
        CHECK_EQ(c1.kv_cache_dtype, std::string("i4r"));
        CHECK_EQ(rd1.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI4rTight);
        CHECK_EQ(c1.max_tok, 2048);

        const auto ctx_tp2 = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 2, 25LL << 30, true, true, true, true);
        Config c2;
        REQUIRE_EQ(parse_cli({}, &c2), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ctx_tp2, &c2, &rd2, empty_env);
        CHECK_EQ(c2.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(rd2.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK_EQ(c2.max_tok, 2048);
    }

    /* 4. Fallback ladders:
     *    (a) 16 GB lacking i4r & i6-4r but having i6r -> falls back to "i6r" (still caps max_tok = 256)
     *    (b) Backend lacking i4r, i6-4r, & i6r, having i8 -> falls back to "i8" (16 GB still caps 256)
     *    (c) Backend lacking i4r, i6-4r, i6r, AND i8 -> falls back cleanly to lossless "bf16"
     *    (d) Other qwen35 geometries (qwen35moe gqa=8, or head_dim=128) -> falls back to "i8" */
    {
        const auto ctx_noi4r = make_qwen38_27b_ctx(16LL << 30, 15LL << 30, 1, 12LL << 30, true, false, true, false);
        Config c_noi4r;
        REQUIRE_EQ(parse_cli({}, &c_noi4r), RAD_OK);
        omni::ResolvedDefaults rd_noi4r;
        omni::resolve_auto_defaults(ctx_noi4r, &c_noi4r, &rd_noi4r, empty_env);
        CHECK_EQ(c_noi4r.kv_cache_dtype, std::string("i6r"));
        CHECK_EQ(rd_noi4r.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6r);
        CHECK_EQ(c_noi4r.max_tok, 256);

        const auto ctx_bw32 = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 1, 13LL << 30, false, false, true, false);
        Config c_bw32;
        REQUIRE_EQ(parse_cli({}, &c_bw32), RAD_OK);
        omni::ResolvedDefaults rd_bw32;
        omni::resolve_auto_defaults(ctx_bw32, &c_bw32, &rd_bw32, empty_env);
        CHECK_EQ(c_bw32.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(rd_bw32.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
        CHECK_EQ(c_bw32.max_tok, 2048);

        const auto ctx_bw16 = make_qwen38_27b_ctx(16LL << 30, 15LL << 30, 1, 12LL << 30, false, false, true, false);
        Config c_bw16;
        REQUIRE_EQ(parse_cli({}, &c_bw16), RAD_OK);
        omni::ResolvedDefaults rd_bw16;
        omni::resolve_auto_defaults(ctx_bw16, &c_bw16, &rd_bw16, empty_env);
        CHECK_EQ(c_bw16.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(c_bw16.max_tok, 256);

        const auto ctx_none = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 1, 13LL << 30, false, false, false, false);
        Config c_none;
        REQUIRE_EQ(parse_cli({}, &c_none), RAD_OK);
        omni::ResolvedDefaults rd_none;
        omni::resolve_auto_defaults(ctx_none, &c_none, &rd_none, empty_env);
        CHECK_EQ(c_none.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd_none.find("kv-cache-dtype")->source, omni::DefaultSource::BaseDefault);
        CHECK(!omni::evaluate_kv_vram_advisory(c_none, 8192, 131072, &rd_none));

        /* Untested qwen35moe (e.g. Qwen3.5-35B-A3B, gqa=8) stays safe lossless bf16! */
        auto ctx_moe = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 1, 13LL << 30, true, true, true);
        ctx_moe.model_arch = "qwen35moe";
        ctx_moe.model_gqa  = 8;
        Config c_moe;
        REQUIRE_EQ(parse_cli({}, &c_moe), RAD_OK);
        omni::ResolvedDefaults rd_moe;
        omni::resolve_auto_defaults(ctx_moe, &c_moe, &rd_moe, empty_env);
        CHECK_EQ(rd_moe.model_profile.profile_id, std::string("qwen35moe"));
        CHECK_EQ(c_moe.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rd_moe.model_profile.kv_test_status, omni::KvTestStatus::UntestedSafeBf16);
        CHECK_NEAR(rd_moe.model_profile.effective_sampling.temp, 0.6f, 1e-6);

        /* Non-h256/gqa{6,12} qwen35 geometry (e.g. head_dim=128 or gqa=8) falls back cleanly to i8. */
        auto ctx_q35_other = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 1, 13LL << 30, true, true, true);
        ctx_q35_other.model_gqa = 8;
        Config c_q35_o;
        REQUIRE_EQ(parse_cli({}, &c_q35_o), RAD_OK);
        omni::ResolvedDefaults rd_q35_o;
        omni::resolve_auto_defaults(ctx_q35_other, &c_q35_o, &rd_q35_o, empty_env);
        CHECK_EQ(rd_q35_o.model_profile.profile_id, std::string("qwen35"));
        CHECK_EQ(c_q35_o.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(rd_q35_o.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
    }

    /* 5. Qwen3.8-Flash-Next (`qwen4exp`, gqa in {6, 12}) vs Qwen4-35B-A3B (`qwen4exp`, gqa in {8, 4}):
     *    - Flash-Next promotes VerifiedI6r ("i6r") on RDNA4 (never upgrades to i4r even on 16 GB),
     *      falls back to "i8" on Blackwell libbw.
     *    - Qwen4-35B-A3B stays on VerifiedI8 ("i8") as before. */
    {
        for (int64_t gqa : { (int64_t)12, (int64_t)6 }) {
            auto qfn = make_qwen4_df2_ctx();
            qfn.model_head_dim = 256;
            qfn.model_gqa      = gqa;
            qfn.has_kv_i8_ops  = true;
            qfn.has_kv_i6r_ops = true;
            qfn.has_kv_i4r_ops = true;

            Config c;
            REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
            omni::ResolvedDefaults rd;
            omni::resolve_auto_defaults(qfn, &c, &rd, empty_env);
            CHECK_EQ(rd.model_profile.profile_id, std::string("qwen3.8-flash-next"));
            CHECK_EQ(c.kv_cache_dtype, std::string("i6r"));
            CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6r);

            /* Even on 16 GB card, QFN has allow_tight_vram_i4r=false -> stays "i6r" (not i4r),
             * while Fix 4 still caps max_tok = 512! */
            auto qfn16 = qfn;
            qfn16.min_card_vram_bytes      = 16LL << 30;
            qfn16.min_card_free_vram_bytes = 15LL << 30;
            Config c16;
            REQUIRE_EQ(parse_cli({}, &c16), RAD_OK);
            omni::ResolvedDefaults rd16;
            omni::resolve_auto_defaults(qfn16, &c16, &rd16, empty_env);
            CHECK_EQ(c16.kv_cache_dtype, std::string("i6r"));
            CHECK_EQ(c16.max_tok, 512);

            /* Blackwell fallback: lacks i6r -> falls back to "i8". */
            auto qfn_bw = qfn;
            qfn_bw.gpu_arch       = "sm_120";
            qfn_bw.device_backend = "cuda";
            qfn_bw.has_kv_i6r_ops = false;
            qfn_bw.has_kv_i4r_ops = false;
            Config c_bw;
            REQUIRE_EQ(parse_cli({}, &c_bw), RAD_OK);
            omni::ResolvedDefaults rd_bw;
            omni::resolve_auto_defaults(qfn_bw, &c_bw, &rd_bw, empty_env);
            CHECK_EQ(rd_bw.model_profile.profile_id, std::string("qwen3.8-flash-next"));
            CHECK_EQ(c_bw.kv_cache_dtype, std::string("i8"));
            CHECK_EQ(rd_bw.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
        }

        /* Flash-Next at TP=8 (gqa=3) retains qwen3.8-flash-next identity while demoting to i8! */
        {
            auto qfn_tp8 = make_qwen4_df2_ctx();
            qfn_tp8.tp             = 8;
            qfn_tp8.model_head_dim = 256;
            qfn_tp8.model_gqa      = omni::effective_model_gqa(24, 2, 8);
            CHECK_EQ(qfn_tp8.model_gqa, 3);
            qfn_tp8.has_kv_i8_ops  = true;
            qfn_tp8.has_kv_i6r_ops = false;
            Config c8;
            REQUIRE_EQ(parse_cli({}, &c8), RAD_OK);
            omni::ResolvedDefaults rd8;
            omni::resolve_auto_defaults(qfn_tp8, &c8, &rd8, empty_env);
            CHECK_EQ(rd8.model_profile.profile_id, std::string("qwen3.8-flash-next"));
            CHECK_EQ(c8.kv_cache_dtype, std::string("i8"));
            CHECK_EQ(rd8.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
            CHECK(!rd8.model_profile.kv_fallback_reason.empty());
        }

        /* Qwen3.8-27B on 16 GiB with unknown weight size (total_gpu_w < 0) conservatively picks i4r. */
        {
            auto ctx16_unk = make_qwen38_27b_ctx(16LL << 30, 15LL << 30, 1, -1, true, true, true);
            Config c_unk;
            REQUIRE_EQ(parse_cli({}, &c_unk), RAD_OK);
            omni::ResolvedDefaults rd_unk;
            omni::resolve_auto_defaults(ctx16_unk, &c_unk, &rd_unk, empty_env);
            CHECK_EQ(rd_unk.model_profile.profile_id, std::string("qwen3.8-27b"));
            CHECK_EQ(c_unk.kv_cache_dtype, std::string("i4r"));
            CHECK_EQ(rd_unk.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI4rTight);
        }

        /* Qwen4-35B-A3B (gqa=8 at TP=1/2, gqa=4 at TP=4, head_dim=256):
         *   - On certified RDNA4 (`kBackendR4d`) with ample VRAM: promotes to VerifiedI6_4r ("i6-4r").
         *   - On certified RDNA4/Blackwell/Ada (`r4d,bw,bw_ada`) with tight VRAM (<=18 GiB or
         *     32 GB tp=1 <6 GiB headroom): promotes to VerifiedI4rTight ("i4r").
         *   - On uncertified backend (`sm_90`, `kBackendNone`): stays safely on VerifiedI8 ("i8")
         *     even if ops report i6-4r/i6r/i4r support!
         *   - On non-256 head_dim: falls back cleanly to VerifiedI8 ("i8"). */
        for (int64_t gqa : { (int64_t)8, (int64_t)4 }) {
            auto q4 = make_qwen4_df2_ctx();
            q4.model_head_dim               = 256;
            q4.model_gqa                    = gqa;
            q4.has_kv_i8_ops                = true;
            q4.has_kv_i6r_ops               = true;
            q4.has_kv_i64r_ops              = true;
            q4.has_kv_i4r_ops               = true;
            q4.static_weight_bytes_per_card = 12LL << 30;
            q4.expert_weight_bytes_per_card = 4LL << 30;
            Config c;
            REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
            omni::ResolvedDefaults rd;
            omni::resolve_auto_defaults(q4, &c, &rd, empty_env);
            CHECK_EQ(rd.model_profile.profile_id, std::string("qwen4-35b-a3b"));
            CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
            CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
            CHECK_EQ(rd.model_profile.verified_i64r_backends, std::string("r4d,bw,bw_ada"));
            CHECK_EQ(rd.model_profile.verified_i6r_backends, std::string("r4d,bw,bw_ada"));
            CHECK_EQ(rd.model_profile.verified_i4r_backends, std::string("r4d,bw,bw_ada"));
            CHECK(rd.model_profile.kv_fallback_reason.empty());

            /* Tight VRAM (32 GB tp=1 with <6 GiB headroom) -> VerifiedI4rTight ("i4r") on RDNA4. */
            auto q4_tight = q4;
            q4_tight.tp                           = 1;
            q4_tight.n_cards                      = 1;
            q4_tight.min_card_vram_bytes          = 32LL << 30;
            q4_tight.min_card_free_vram_bytes     = 30LL << 30;
            q4_tight.static_weight_bytes_per_card = 20LL << 30;
            q4_tight.expert_weight_bytes_per_card = 8LL << 30;
            Config c_t;
            REQUIRE_EQ(parse_cli({}, &c_t), RAD_OK);
            omni::ResolvedDefaults rd_t;
            omni::resolve_auto_defaults(q4_tight, &c_t, &rd_t, empty_env);
            CHECK_EQ(rd_t.model_profile.profile_id, std::string("qwen4-35b-a3b"));
            CHECK_EQ(c_t.kv_cache_dtype, std::string("i4r"));
            CHECK_EQ(rd_t.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI4rTight);

            /* Certified Blackwell (`sm_120`, `kBackendBw`) & Ada (`sm_89`, `kBackendBwAda`) ->
             * roomy promotes to i6-4r (VerifiedI6_4r) and tight promotes to i4r (VerifiedI4rTight). */
            for (const char* nv_arch : { "sm_120", "sm_89" }) {
                auto q4_bw = q4;
                q4_bw.gpu_arch       = nv_arch;
                q4_bw.device_backend = "cuda";
                Config c_bw;
                REQUIRE_EQ(parse_cli({}, &c_bw), RAD_OK);
                omni::ResolvedDefaults rd_bw;
                omni::resolve_auto_defaults(q4_bw, &c_bw, &rd_bw, empty_env);
                CHECK_EQ(rd_bw.model_profile.profile_id, std::string("qwen4-35b-a3b"));
                CHECK_EQ(c_bw.kv_cache_dtype, std::string("i6-4r"));
                CHECK_EQ(rd_bw.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
                CHECK(rd_bw.model_profile.kv_fallback_reason.empty());

                auto q4_bwt = q4_tight;
                q4_bwt.gpu_arch       = nv_arch;
                q4_bwt.device_backend = "cuda";
                Config c_bwt;
                REQUIRE_EQ(parse_cli({}, &c_bwt), RAD_OK);
                omni::ResolvedDefaults rd_bwt;
                omni::resolve_auto_defaults(q4_bwt, &c_bwt, &rd_bwt, empty_env);
                CHECK_EQ(c_bwt.kv_cache_dtype, std::string("i4r"));
                CHECK_EQ(rd_bwt.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI4rTight);
            }

            /* Uncertified Hopper (`sm_90`, `kBackendNone`) -> falls back to VerifiedI8 ("i8")
             * under both ample VRAM (i6-4r gate) and tight VRAM (i4r gate). */
            for (const auto& base_ctx : { q4, q4_tight }) {
                auto q4_unc = base_ctx;
                q4_unc.gpu_arch       = "sm_90";
                q4_unc.device_backend = "cuda";
                Config c_unc;
                REQUIRE_EQ(parse_cli({}, &c_unc), RAD_OK);
                omni::ResolvedDefaults rd_unc;
                omni::resolve_auto_defaults(q4_unc, &c_unc, &rd_unc, empty_env);
                CHECK_EQ(rd_unc.model_profile.profile_id, std::string("qwen4-35b-a3b"));
                CHECK_EQ(c_unc.kv_cache_dtype, std::string("i8"));
                CHECK_EQ(rd_unc.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
                CHECK(rd_unc.model_profile.kv_fallback_reason.find("not yet certified") != std::string::npos);
            }

            /* Non-256 head_dim -> falls back to VerifiedI8 ("i8") under both ample and tight VRAM. */
            for (const auto& base_ctx : { q4, q4_tight }) {
                auto q4_hd = base_ctx;
                q4_hd.model_head_dim = 128;
                Config c_hd;
                REQUIRE_EQ(parse_cli({}, &c_hd), RAD_OK);
                omni::ResolvedDefaults rd_hd;
                omni::resolve_auto_defaults(q4_hd, &c_hd, &rd_hd, empty_env);
                CHECK_EQ(rd_hd.model_profile.profile_id, std::string("qwen4-35b-a3b"));
                CHECK_EQ(c_hd.kv_cache_dtype, std::string("i8"));
                CHECK_EQ(rd_hd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
            }
        }
    }

    /* 6. Strict user overrides, --no-omni-defaults, --deterministic, KLD/calib/capture, and
     *    media generator safety (probe.gen_rows > 0 never capped to 512). */
    {
        const auto ctx16 = make_qwen38_27b_ctx(16LL << 30, 15LL << 30, 1, 12LL << 30, true, true, true);

        /* Explicit user overrides win over both Fix 3 and Fix 4. */
        Config c_ov;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "bf16", "--max-num-batched-tokens", "2048" }, &c_ov), RAD_OK);
        omni::ResolvedDefaults rd_ov;
        omni::resolve_auto_defaults(ctx16, &c_ov, &rd_ov, empty_env);
        CHECK_EQ(c_ov.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(c_ov.max_tok, 2048);
        CHECK_EQ(rd_ov.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_ov.find("max-num-batched-tokens")->source, omni::DefaultSource::OptOut);

        Config c_ov2;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i6r", "--max-num-batched-tokens", "1024" }, &c_ov2), RAD_OK);
        omni::ResolvedDefaults rd_ov2;
        omni::resolve_auto_defaults(ctx16, &c_ov2, &rd_ov2, empty_env);
        CHECK_EQ(c_ov2.kv_cache_dtype, std::string("i6r"));
        CHECK_EQ(c_ov2.max_tok, 1024);
        CHECK_EQ(rd_ov2.find("kv-cache-dtype")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd_ov2.find("max-num-batched-tokens")->source, omni::DefaultSource::UserOverride);

        Config c_leg;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i4r", "--max-num-batched-tokens", "256" }, &c_leg), RAD_OK);
        omni::ResolvedDefaults rd_leg;
        omni::resolve_auto_defaults(ctx16, &c_leg, &rd_leg, empty_env);
        CHECK_EQ(rd_leg.find("kv-cache-dtype")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd_leg.find("max-num-batched-tokens")->source, omni::DefaultSource::LegacyOptinIgnored);

        /* --no-omni-defaults reverts BOTH kv_cache_dtype -> bf16 and max_tok -> 2048. */
        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx16, &c_off, &rd_off, empty_env);
        CHECK_EQ(c_off.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(c_off.max_tok, 2048);
        CHECK_EQ(rd_off.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_off.find("max-num-batched-tokens")->source, omni::DefaultSource::OptOut);

        /* --deterministic, KLD, calib, and cvec capture keep bf16 AND stock 2048. */
        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(ctx16, &c_det, &rd_det, empty_env);
        CHECK_EQ(c_det.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(c_det.max_tok, 2048);
        CHECK_EQ(rd_det.find("kv-cache-dtype")->source, omni::DefaultSource::BaseDefault);
        CHECK_EQ(rd_det.find("max-num-batched-tokens")->source, omni::DefaultSource::BaseDefault);

        Config c_kld;
        REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl" }, &c_kld), RAD_OK);
        omni::ResolvedDefaults rd_kld;
        omni::resolve_auto_defaults(ctx16, &c_kld, &rd_kld, empty_env);
        CHECK_EQ(c_kld.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(c_kld.max_tok, 2048);

        Config c_cal;
        REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
        omni::ResolvedDefaults rd_cal;
        omni::resolve_auto_defaults(ctx16, &c_cal, &rd_cal, empty_env);
        CHECK_EQ(c_cal.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(c_cal.max_tok, 2048);

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(ctx16, &c_cap, &rd_cap,
                                    map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
        CHECK_EQ(c_cap.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(c_cap.max_tok, 2048);

        /* Media generator (probe.gen_rows > 0) on 16 GB card is NEVER capped to 512. */
        auto gen16 = ctx16;
        gen16.probe.gen_rows = 4096;
        Config c_gen;
        REQUIRE_EQ(parse_cli({}, &c_gen), RAD_OK);
        c_gen.max_tok = 4096;
        omni::ResolvedDefaults rd_gen;
        omni::resolve_auto_defaults(gen16, &c_gen, &rd_gen, empty_env);
        CHECK_EQ(c_gen.max_tok, 4096);
        CHECK(rd_gen.find("max-num-batched-tokens") == nullptr);

        /* Embedding / reranker / classifier model on 16 GB card is NEVER capped to 512! */
        auto emb16 = ctx16;
        emb16.is_embedding_model = true;
        Config c_emb;
        REQUIRE_EQ(parse_cli({}, &c_emb), RAD_OK);
        omni::ResolvedDefaults rd_emb;
        omni::resolve_auto_defaults(emb16, &c_emb, &rd_emb, empty_env);
        CHECK_EQ(c_emb.max_tok, 2048);
        CHECK(rd_emb.find("max-num-batched-tokens") == nullptr);

        /* Idempotent re-resolve of Fix 4 on 16 GB + clean restoration on --no-omni-defaults! */
        Config c_idem;
        REQUIRE_EQ(parse_cli({}, &c_idem), RAD_OK);
        omni::ResolvedDefaults rd_idem1, rd_idem2, rd_idem3;
        omni::resolve_auto_defaults(ctx16, &c_idem, &rd_idem1, empty_env);
        CHECK_EQ(c_idem.max_tok, 256);
        omni::resolve_auto_defaults(ctx16, &c_idem, &rd_idem2, empty_env);
        CHECK_EQ(c_idem.max_tok, 256);
        REQUIRE(rd_idem2.find("max-num-batched-tokens") != nullptr);
        CHECK_EQ(rd_idem2.find("max-num-batched-tokens")->source, omni::DefaultSource::AutoHw);
        c_idem.omni_defaults = false;
        omni::resolve_auto_defaults(ctx16, &c_idem, &rd_idem3, empty_env);
        CHECK_EQ(c_idem.max_tok, 2048);
        CHECK_EQ(rd_idem3.find("max-num-batched-tokens")->source, omni::DefaultSource::OptOut);

        /* Re-resolving onto a 32 GB context after a 16 GB auto-cap also restores 2048 cleanly! */
        Config c_idem32;
        REQUIRE_EQ(parse_cli({}, &c_idem32), RAD_OK);
        omni::ResolvedDefaults rd_i16, rd_i32;
        omni::resolve_auto_defaults(ctx16, &c_idem32, &rd_i16, empty_env);
        CHECK_EQ(c_idem32.max_tok, 256);
        const auto ctx32 = make_qwen38_27b_ctx(32LL << 30, 30LL << 30, 1, 13LL << 30, true, true, true);
        omni::resolve_auto_defaults(ctx32, &c_idem32, &rd_i32, empty_env);
        CHECK_EQ(c_idem32.max_tok, 2048);
        CHECK(rd_i32.find("max-num-batched-tokens") == nullptr);
    }
}

TEST(v310_zeroyaml_vram_aware_ctx_seqs_and_vision_offload) {
    const auto empty_env = map_env({});
    constexpr int64_t kMiB = 1LL << 20;
    constexpr int64_t kGiB = 1LL << 30;

    auto make_qwen4_omni_ctx = [&](int64_t card_vram, int64_t free_vram, int tp = 1) {
        omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();
        ctx.n_cards                      = tp;
        ctx.tp                           = tp;
        ctx.p2p_ok                       = (tp > 1);
        ctx.min_card_vram_bytes          = card_vram;
        ctx.min_card_free_vram_bytes     = free_vram;
        ctx.host_mem_avail_bytes         = 148LL * kGiB;
        ctx.host_mem_usable_bytes        = 146LL * kGiB;
        ctx.model_n_ctx_train            = 1048576;
        ctx.model_head_dim               = 256;
        ctx.model_gqa                    = 8;
        ctx.static_weight_bytes_per_card = (int64_t)(4.03 * kGiB);
        ctx.expert_weight_bytes_per_card = (int64_t)(16.28 * kGiB) / tp;
        ctx.vision_tower_bytes_per_card  = 852LL * kMiB;
        ctx.kv_bytes_per_tok_bf16        = 21760;          /* ~10.9 KiB/tok at i8 */
        ctx.kv_fixed_bytes_per_seq       = 134LL * kMiB;   /* GDN state + conv + draft */
        ctx.container_kind               = "omni";
        ctx.is_omni_container            = true;
        ctx.omni_has_default_hats        = true;
        return ctx;
    };

    /* 1. qwen4.omni across 32 GB / 24 GB / 16 GB / 96 GB VRAM tiers with ZERO flags. */
    {
        /* 32 GB R9700 on 146 GiB usable RAM: max_seqs=8, max_ctx=131072, kv=i8, ngram=auto (RAM),
         * vision=vram, omni_tools=auto (resolved -> omni_5). */
        const auto ctx32 = make_qwen4_omni_ctx(32LL * kGiB, (int64_t)(31.29 * kGiB));
        Config c32;
        REQUIRE_EQ(parse_cli({}, &c32), RAD_OK);
        omni::ResolvedDefaults rd32;
        omni::resolve_auto_defaults(ctx32, &c32, &rd32, empty_env);
        CHECK_EQ(c32.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(c32.ngram_placement, TablePlacement::Auto);
        CHECK_EQ(c32.omni_tools_mode, std::string("auto"));
        REQUIRE(rd32.find("omni-tools") != nullptr);
        CHECK_EQ(rd32.find("omni-tools")->value, std::string("omni_5"));
        CHECK_EQ(rd32.find("omni-tools")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(c32.embedding_placement, TablePlacement::Ram);
        CHECK_EQ(c32.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c32.max_seqs, 8);
        CHECK_EQ(c32.max_ctx, 131072);
        CHECK_EQ(c32.max_tok, 2048);
        REQUIRE(rd32.find("max-num-seqs") != nullptr);
        CHECK_EQ(rd32.find("max-num-seqs")->source, omni::DefaultSource::AutoHw);
        CHECK_EQ(rd32.find("max-num-seqs")->opt_out_hint, std::string("--max-num-seqs 256"));
        REQUIRE(rd32.find("max-model-len") != nullptr);
        CHECK_EQ(rd32.find("max-model-len")->source, omni::DefaultSource::AutoHw);
        CHECK_EQ(rd32.find("max-model-len")->value, std::string("131072"));
        CHECK_EQ(rd32.find("max-model-len")->opt_out_hint, std::string("--max-model-len 1048576"));
        const std::string blk = rd32.format_startup_block();
        CHECK(blk.find("max-num-seqs=8 [auto-hw] (--max-num-seqs 256)") != std::string::npos);
        CHECK(blk.find("max-model-len=131072 [auto-hw] (--max-model-len 1048576)") != std::string::npos);
        const json rj = json::parse(rd32.to_json());
        CHECK_EQ(rj["settings"]["max-num-seqs"]["value"], std::string("8"));
        CHECK_EQ(rj["settings"]["max-model-len"]["value"], std::string("131072"));

        /* 24 GB card: max_seqs=4; headroom-gated vision-tower-placement offloads the 0.85 GiB
         * tower to RAM so all 16.28 GiB experts + full 65536 context fit cleanly! */
        const auto ctx24 = make_qwen4_omni_ctx(24LL * kGiB, 23LL * kGiB);
        Config c24;
        REQUIRE_EQ(parse_cli({}, &c24), RAD_OK);
        omni::ResolvedDefaults rd24;
        omni::resolve_auto_defaults(ctx24, &c24, &rd24, empty_env);
        CHECK_EQ(c24.max_seqs, 4);
        CHECK_EQ(c24.tower_placement, TablePlacement::Ram);
        CHECK_EQ(c24.max_ctx, 65536);

        /* 24 GB with explicit --vision-tower-placement vram override: steps down max_ctx to 8192! */
        Config c24_vram_ov;
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "vram" }, &c24_vram_ov), RAD_OK);
        omni::ResolvedDefaults rd24_vram_ov;
        omni::resolve_auto_defaults(ctx24, &c24_vram_ov, &rd24_vram_ov, empty_env);
        CHECK_EQ(c24_vram_ov.max_seqs, 4);
        CHECK_EQ(c24_vram_ov.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c24_vram_ov.max_ctx, 8192);
        REQUIRE(rd24_vram_ov.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd24_vram_ov.find("vision-tower-placement")->source, omni::DefaultSource::OptOut);

        /* 24 GB with vision already offloaded to RAM: 65536 fits beside all 16.28 GiB experts! */
        auto ctx24_vram = ctx24;
        ctx24_vram.static_weight_bytes_per_card = (int64_t)(3.20 * kGiB);
        ctx24_vram.vision_tower_bytes_per_card  = 0;
        Config c24v;
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "ram" }, &c24v), RAD_OK);
        omni::ResolvedDefaults rd24v;
        omni::resolve_auto_defaults(ctx24_vram, &c24v, &rd24v, empty_env);
        CHECK_EQ(c24v.max_seqs, 4);
        CHECK_EQ(c24v.max_ctx, 65536);

        /* 16 GB card: max_tok=512, max_seqs=2, vision=ram, auto host-pool-mib for expert spill,
         * max_ctx=32768 (never starves experts!). */
        const auto ctx16 = make_qwen4_omni_ctx(16LL * kGiB, (int64_t)(14.93 * kGiB));
        Config c16;
        REQUIRE_EQ(parse_cli({}, &c16), RAD_OK);
        omni::ResolvedDefaults rd16;
        omni::resolve_auto_defaults(ctx16, &c16, &rd16, empty_env);
        CHECK_EQ(c16.max_tok, 512);
        CHECK_EQ(c16.max_seqs, 2);
        CHECK_EQ(c16.tower_placement, TablePlacement::Ram);
        CHECK(c16.host_pool_mib >= 8192); /* spills ~9 GiB of 16.28 GiB experts to pinned host RAM */
        CHECK_EQ(c16.max_ctx, 32768);
        REQUIRE(rd16.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd16.find("vision-tower-placement")->source, omni::DefaultSource::AutoHw);
        CHECK_EQ(rd16.find("vision-tower-placement")->opt_out_hint,
                 std::string("--vision-tower-placement vram"));
        REQUIRE(rd16.find("host-pool-mib") != nullptr);
        CHECK_EQ(rd16.find("host-pool-mib")->source, omni::DefaultSource::AutoHw);
        CHECK_EQ(rd16.find("host-pool-mib")->opt_out_hint, std::string("--host-pool-mib 0"));
        /* 32 GB card fits all 16.28 GiB experts in VRAM -> host_pool_mib stays 0! */
        CHECK_EQ(c32.host_pool_mib, 0);
        CHECK(rd32.find("host-pool-mib") == nullptr);

        /* 96 GB RTX PRO 6000 (>= 80 GiB): max_seqs=8, max_ctx=262144! */
        const auto ctx96 = make_qwen4_omni_ctx(96LL * kGiB, 92LL * kGiB);
        Config c96;
        REQUIRE_EQ(parse_cli({}, &c96), RAD_OK);
        omni::ResolvedDefaults rd96;
        omni::resolve_auto_defaults(ctx96, &c96, &rd96, empty_env);
        CHECK_EQ(c96.max_seqs, 8);
        CHECK_EQ(c96.max_ctx, 262144);
        CHECK_EQ(c96.tower_placement, TablePlacement::Vram);
    }

    /* 2. Dense Qwen3.8-27B 3.50 bpw (16 GB & 32 GB) + Muse Glimmer 1.5 (32 GB). */
    {
        omni::AutoPolicyContext q38;
        q38.gpu_arch                     = "gfx1201";
        q38.device_backend               = "aql";
        q38.n_cards                      = 1;
        q38.tp                           = 1;
        q38.min_card_vram_bytes          = 32LL * kGiB;
        q38.min_card_free_vram_bytes     = (int64_t)(14.93 * kGiB); /* --gpu-memory-mib 15360 */
        q38.host_mem_avail_bytes         = 157LL * kGiB;
        q38.host_mem_usable_bytes        = 155LL * kGiB;
        q38.model_arch                   = "qwen35";
        q38.model_head_dim               = 256;
        q38.model_gqa                    = 6;
        q38.model_n_ctx_train            = 262144;
        q38.static_weight_bytes_per_card = (int64_t)(12.93 * kGiB); /* 12.07 dense+df2 + 0.86 vision */
        q38.vision_tower_bytes_per_card  = 879LL * kMiB;
        q38.kv_bytes_per_tok_bf16        = 65536;
        q38.kv_fixed_bytes_per_seq       = 322LL * kMiB;
        q38.has_kv_i8_ops                = true;
        q38.has_kv_i6r_ops               = true;
        q38.has_kv_i4r_ops               = true;
        q38.container_kind               = "omni";

        /* 16 GB emulation (tight-static 12.07 GiB >= 10 GiB): vision=ram frees 879 MiB,
         * i4r + max_tok=256 + mm_max_patches=2048 + seqs=2 + ctx=32768! */
        Config c16;
        REQUIRE_EQ(parse_cli({}, &c16), RAD_OK);
        omni::ResolvedDefaults rd16;
        omni::resolve_auto_defaults(q38, &c16, &rd16, empty_env);
        CHECK_EQ(c16.kv_cache_dtype, std::string("i4r"));
        CHECK_EQ(c16.max_tok, 256);
        CHECK_EQ(c16.mm_max_patches, 2048);
        CHECK_EQ(c16.embedding_placement, TablePlacement::Ram);
        CHECK_EQ(c16.tower_placement, TablePlacement::Ram);
        CHECK_EQ(c16.max_seqs, 2);
        CHECK_EQ(c16.max_ctx, 32768);

        /* Same-tier double-resolve idempotency: second call on identical ctx MUST keep 32768,
         * and a fresh Engine::declare() rebuild with static_weights_include_vision=false MUST too! */
        omni::ResolvedDefaults rd16_2;
        omni::resolve_auto_defaults(q38, &c16, &rd16_2, empty_env);
        CHECK_EQ(c16.tower_placement, TablePlacement::Ram);
        CHECK_EQ(c16.max_ctx, 32768);
        CHECK_EQ(c16.max_seqs, 2);

        auto q38_redeclared = q38;
        q38_redeclared.static_weight_bytes_per_card -= q38.vision_tower_bytes_per_card;
        q38_redeclared.static_weights_include_vision = false;
        omni::ResolvedDefaults rd16_3;
        omni::resolve_auto_defaults(q38_redeclared, &c16, &rd16_3, empty_env);
        CHECK_EQ(c16.tower_placement, TablePlacement::Ram);
        CHECK_EQ(c16.max_ctx, 32768);
        CHECK_EQ(c16.max_seqs, 2);

        /* Re-declare with static_weights_include_vision=false where vision reverts to VRAM (low RAM):
         * vision_static_delta adds the tower back so Zero-OOM Step 3 steps max_seqs 2 -> 1
         * (704 MiB KV budget minus 322 MiB fixed -> 382 MiB -> 16384 ctx without OOM), while an
         * explicit --max-num-seqs 2 lock still steps max_ctx down to 8192! */
        auto q38_revert = q38_redeclared;
        q38_revert.host_mem_avail_bytes  = 2LL * kGiB;
        q38_revert.host_mem_usable_bytes = 2LL * kGiB;
        Config c16_rev = c16;
        omni::ResolvedDefaults rd16_rev;
        omni::resolve_auto_defaults(q38_revert, &c16_rev, &rd16_rev, empty_env);
        CHECK_EQ(c16_rev.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c16_rev.max_seqs, 1);
        CHECK_EQ(c16_rev.max_ctx, 16384);

        Config c16_rev_s2;
        REQUIRE_EQ(parse_cli({ "--max-num-seqs", "2" }, &c16_rev_s2), RAD_OK);
        omni::ResolvedDefaults rd16_rev_s2;
        omni::resolve_auto_defaults(q38_revert, &c16_rev_s2, &rd16_rev_s2, empty_env);
        CHECK_EQ(c16_rev_s2.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c16_rev_s2.max_seqs, 2);
        CHECK_EQ(c16_rev_s2.max_ctx, 8192);

        /* 32 GB full R9700: i6r + max_tok=2048 + vision=vram + seqs=8 + ctx=131072! */
        auto q38_32 = q38;
        q38_32.min_card_free_vram_bytes = (int64_t)(31.29 * kGiB);
        Config c32;
        REQUIRE_EQ(parse_cli({}, &c32), RAD_OK);
        omni::ResolvedDefaults rd32;
        omni::resolve_auto_defaults(q38_32, &c32, &rd32, empty_env);
        CHECK_EQ(c32.kv_cache_dtype, std::string("i6r"));
        CHECK_EQ(c32.max_tok, 2048);
        CHECK_EQ(c32.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c32.max_seqs, 8);
        CHECK_EQ(c32.max_ctx, 131072);

        /* Muse Glimmer 1.5 (30B dense, 262K ctx) on 32 GB: kv=i8, seqs=8, ctx=131072! */
        omni::AutoPolicyContext muse;
        muse.gpu_arch                     = "gfx1201";
        muse.device_backend               = "aql";
        muse.n_cards                      = 1;
        muse.tp                           = 1;
        muse.min_card_vram_bytes          = 32LL * kGiB;
        muse.min_card_free_vram_bytes     = (int64_t)(31.29 * kGiB);
        muse.host_mem_avail_bytes         = 128LL * kGiB;
        muse.model_arch                   = "museglimmer";
        muse.model_n_ctx_train            = 262144;
        muse.static_weight_bytes_per_card = (int64_t)(18.5 * kGiB);
        muse.kv_bytes_per_tok_bf16        = 13107;
        muse.has_kv_i8_ops                = true;
        muse.container_kind               = "omni";
        Config cm;
        REQUIRE_EQ(parse_cli({}, &cm), RAD_OK);
        omni::ResolvedDefaults rdm;
        omni::resolve_auto_defaults(muse, &cm, &rdm, empty_env);
        CHECK_EQ(cm.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(cm.max_seqs, 8);
        CHECK_EQ(cm.max_ctx, 131072);
    }

    /* 3. NemoChonk (`mistrallarge5`, 1M ctx, 3.11 GiB Pixtral vision, 46.22 GiB experts). */
    {
        auto make_nc = [&](int tp, int64_t free_vram, bool vision_already_ram) {
            omni::AutoPolicyContext nc;
            nc.gpu_arch                     = "gfx1201";
            nc.device_backend               = "aql";
            nc.n_cards                      = tp;
            nc.tp                           = tp;
            nc.p2p_ok                       = (tp > 1);
            nc.min_card_vram_bytes          = 32LL * kGiB;
            nc.min_card_free_vram_bytes     = free_vram;
            nc.host_mem_avail_bytes         = 151LL * kGiB;
            nc.host_mem_usable_bytes        = 148LL * kGiB;
            nc.model_arch                   = "mistrallarge5";
            nc.model_n_ctx_train            = 1048576;
            nc.probe.kv_fp8_ok              = 1;
            const int64_t vis = vision_already_ram ? 0 : (int64_t)(3.11 * kGiB);
            nc.static_weight_bytes_per_card = ((int64_t)(4.31 * kGiB) / tp) + vis;
            nc.expert_weight_bytes_per_card = (int64_t)(46.22 * kGiB) / tp;
            nc.vision_tower_bytes_per_card  = vis;
            nc.kv_bytes_per_tok_bf16        = 12288;
            nc.kv_fixed_bytes_per_seq       = (54LL * kMiB) / tp;
            nc.container_kind               = "omni";
            return nc;
        };

        /* TP=2 on 2x 32 GB: headroom-gated vision placement offloads the 3.11 GiB Pixtral tower
         * to RAM (shared from rank 0) so all 23.11 GiB experts + full 131072 context fit! */
        Config c_tp2;
        REQUIRE_EQ(parse_cli({ "--tp", "2" }, &c_tp2), RAD_OK);
        omni::ResolvedDefaults rd_tp2;
        omni::resolve_auto_defaults(make_nc(2, (int64_t)(31.19 * kGiB), false), &c_tp2, &rd_tp2, empty_env);
        CHECK_EQ(c_tp2.kv_cache_dtype, std::string("fp8"));
        CHECK_EQ(c_tp2.max_seqs, 8);
        CHECK_EQ(c_tp2.tower_placement, TablePlacement::Ram);
        CHECK_EQ(c_tp2.max_ctx, 131072);

        /* TP=2 with explicit --vision-tower-placement vram: steps 131072 -> 65536 so all 23.11 GiB experts fit! */
        Config c_tp2_vram;
        REQUIRE_EQ(parse_cli({ "--tp", "2", "--vision-tower-placement", "vram" }, &c_tp2_vram), RAD_OK);
        omni::ResolvedDefaults rd_tp2_vram;
        omni::resolve_auto_defaults(make_nc(2, (int64_t)(31.19 * kGiB), false), &c_tp2_vram, &rd_tp2_vram, empty_env);
        CHECK_EQ(c_tp2_vram.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c_tp2_vram.max_seqs, 8);
        CHECK_EQ(c_tp2_vram.max_ctx, 65536);

        /* TP=2 with --vision-tower-placement ram: 131072 fits comfortably beside all experts! */
        Config c_tp2v;
        REQUIRE_EQ(parse_cli({ "--tp", "2", "--vision-tower-placement", "ram" }, &c_tp2v), RAD_OK);
        omni::ResolvedDefaults rd_tp2v;
        omni::resolve_auto_defaults(make_nc(2, (int64_t)(31.19 * kGiB), true), &c_tp2v, &rd_tp2v, empty_env);
        CHECK_EQ(c_tp2v.max_seqs, 8);
        CHECK_EQ(c_tp2v.max_ctx, 131072);

        /* 1x 32 GB: experts exceed card (46.22 GiB), auto-sizes host_pool_mib (~30 GiB) & max_ctx=131072. */
        Config c_1x32;
        REQUIRE_EQ(parse_cli({}, &c_1x32), RAD_OK);
        omni::ResolvedDefaults rd_1x32;
        omni::resolve_auto_defaults(make_nc(1, (int64_t)(31.29 * kGiB), false), &c_1x32, &rd_1x32, empty_env);
        CHECK_EQ(c_1x32.kv_cache_dtype, std::string("fp8"));
        CHECK_EQ(c_1x32.max_seqs, 8);
        CHECK(c_1x32.host_pool_mib >= 28000);
        CHECK_EQ(c_1x32.max_ctx, 131072);
        /* TP=2 fits all 23.11 GiB experts on card -> host_pool_mib stays 0! */
        CHECK_EQ(c_tp2.host_pool_mib, 0);

        /* 1x 16 GB: auto vision=ram (frees 3.11 GiB!), host_pool_mib (~40 GiB), max_tok=512, max_seqs=2, max_ctx=32768! */
        Config c_1x16;
        REQUIRE_EQ(parse_cli({}, &c_1x16), RAD_OK);
        omni::ResolvedDefaults rd_1x16;
        omni::resolve_auto_defaults(make_nc(1, (int64_t)(14.93 * kGiB), false), &c_1x16, &rd_1x16, empty_env);
        CHECK_EQ(c_1x16.kv_cache_dtype, std::string("fp8"));
        CHECK_EQ(c_1x16.max_tok, 512);
        CHECK_EQ(c_1x16.tower_placement, TablePlacement::Ram);
        CHECK(c_1x16.host_pool_mib >= 36000);
        CHECK_EQ(c_1x16.max_seqs, 2);
        CHECK_EQ(c_1x16.max_ctx, 32768);
    }

    /* 4. Step-down ladder, native context preservation, vision RAM guards, & UBSan boundary safety. */
    {
        /* Small 4B VLM on 16 GB (3 GiB total weights) keeps vision in VRAM & respects 8K native ctx. */
        omni::AutoPolicyContext small;
        small.gpu_arch                     = "gfx1201";
        small.device_backend               = "aql";
        small.min_card_vram_bytes          = 16LL * kGiB;
        small.min_card_free_vram_bytes     = 15LL * kGiB;
        small.host_mem_avail_bytes         = 64LL * kGiB;
        small.model_arch                   = "llama";
        small.model_n_ctx_train            = 8192;
        small.static_weight_bytes_per_card = 3LL * kGiB;
        small.vision_tower_bytes_per_card  = 400LL * kMiB;
        small.kv_bytes_per_tok_bf16        = 65536;
        Config cs;
        REQUIRE_EQ(parse_cli({}, &cs), RAD_OK);
        omni::ResolvedDefaults rds;
        omni::resolve_auto_defaults(small, &cs, &rds, empty_env);
        CHECK_EQ(cs.tower_placement, TablePlacement::Vram);
        CHECK(rds.find("vision-tower-placement") == nullptr);
        CHECK_EQ(cs.max_seqs, 2);
        CHECK_EQ(cs.max_ctx, 0); /* 8192 native ctx already fits <= 32768 -> never exceeds native ctx */
        CHECK(rds.find("max-model-len") == nullptr);

        /* Tight 16 GB dense bf16 model steps down 32768 -> 16384 -> 8192 (and never below 8192). */
        omni::AutoPolicyContext tight = small;
        tight.model_n_ctx_train            = 131072;
        tight.static_weight_bytes_per_card = (int64_t)(12.4 * kGiB);
        tight.vision_tower_bytes_per_card  = 0;
        tight.kv_bytes_per_tok_bf16        = 65536; /* 64 KiB/tok: 16K = 1 GiB, 32K = 2 GiB */
        Config ct16;
        REQUIRE_EQ(parse_cli({}, &ct16), RAD_OK);
        omni::ResolvedDefaults rdt16;
        omni::resolve_auto_defaults(tight, &ct16, &rdt16, empty_env);
        CHECK_EQ(ct16.max_ctx, 16384);

        tight.static_weight_bytes_per_card = (int64_t)(13.5 * kGiB); /* only ~0.25 GiB elastic */
        Config ct8;
        REQUIRE_EQ(parse_cli({}, &ct8), RAD_OK);
        omni::ResolvedDefaults rdt8;
        omni::resolve_auto_defaults(tight, &ct8, &rdt8, empty_env);
        CHECK_EQ(ct8.max_ctx, 8192); /* floors cleanly at 8192 */

        /* Low-RAM host (2 GiB usable) refuses vision RAM offload on 16 GB. */
        auto lowram = make_qwen4_omni_ctx(16LL * kGiB, 15LL * kGiB);
        lowram.host_mem_avail_bytes  = 2LL * kGiB;
        lowram.host_mem_usable_bytes = 2LL * kGiB;
        Config clr;
        REQUIRE_EQ(parse_cli({}, &clr), RAD_OK);
        omni::ResolvedDefaults rdlr;
        omni::resolve_auto_defaults(lowram, &clr, &rdlr, empty_env);
        CHECK_EQ(clr.tower_placement, TablePlacement::Vram);

        /* Hostile huge KV/weight/VRAM values must not trigger signed overflow under UBSan. */
        auto hostile = make_qwen4_omni_ctx(INT64_MAX, INT64_MAX);
        hostile.kv_bytes_per_tok_bf16        = INT64_MAX / 4;
        hostile.kv_fixed_bytes_per_seq       = INT64_MAX / 4;
        hostile.expert_weight_bytes_per_card = INT64_MAX - 1024;
        Config ch;
        REQUIRE_EQ(parse_cli({}, &ch), RAD_OK);
        omni::ResolvedDefaults rdh;
        omni::resolve_auto_defaults(hostile, &ch, &rdh, empty_env);
        CHECK_EQ(ch.max_ctx, 8192);

        /* Unified-memory APU (dp.unified), host backend, and placement=all_vram NEVER auto-set host_pool_mib! */
        auto ctx16_uni = make_qwen4_omni_ctx(16LL * kGiB, (int64_t)(14.93 * kGiB));
        ctx16_uni.is_unified_memory = true;
        Config c_uni;
        REQUIRE_EQ(parse_cli({}, &c_uni), RAD_OK);
        omni::ResolvedDefaults rd_uni;
        omni::resolve_auto_defaults(ctx16_uni, &c_uni, &rd_uni, empty_env);
        CHECK_EQ(c_uni.host_pool_mib, 0);
        CHECK(rd_uni.find("host-pool-mib") == nullptr);

        auto ctx16_host = make_qwen4_omni_ctx(16LL * kGiB, (int64_t)(14.93 * kGiB));
        ctx16_host.device_backend = "host";
        Config c_host;
        REQUIRE_EQ(parse_cli({}, &c_host), RAD_OK);
        omni::ResolvedDefaults rd_host;
        omni::resolve_auto_defaults(ctx16_host, &c_host, &rd_host, empty_env);
        CHECK_EQ(c_host.host_pool_mib, 0);

        Config c_allv;
        REQUIRE_EQ(parse_cli({ "--placement", "all_vram" }, &c_allv), RAD_OK);
        omni::ResolvedDefaults rd_allv;
        omni::resolve_auto_defaults(make_qwen4_omni_ctx(16LL * kGiB, (int64_t)(14.93 * kGiB)),
                                    &c_allv, &rd_allv, empty_env);
        CHECK_EQ(c_allv.host_pool_mib, 0);

        /* TP=2 spilling MoE reports total host-pool-mib (per_rank * tp) in ResolvedDefault! */
        auto nc_tp2_16 = make_qwen4_omni_ctx(16LL * kGiB, (int64_t)(14.93 * kGiB), /*tp=*/2);
        nc_tp2_16.expert_weight_bytes_per_card = (int64_t)(23.11 * kGiB);
        Config c_tp2s;
        REQUIRE_EQ(parse_cli({ "--tp", "2" }, &c_tp2s), RAD_OK);
        omni::ResolvedDefaults rd_tp2s;
        omni::resolve_auto_defaults(nc_tp2_16, &c_tp2s, &rd_tp2s, empty_env);
        CHECK(c_tp2s.host_pool_mib > 0);
        REQUIRE(rd_tp2s.find("host-pool-mib") != nullptr);
        CHECK_EQ(rd_tp2s.find("host-pool-mib")->value, std::to_string(c_tp2s.host_pool_mib * 2));
    }

    /* 5. Explicit user overrides, exclusions, and idempotent re-resolution. */
    {
        const auto ctx16 = make_qwen4_omni_ctx(16LL * kGiB, (int64_t)(14.93 * kGiB));

        /* Explicit user overrides win completely (including --max-model-len 0 opt-out!). */
        Config c_ov;
        REQUIRE_EQ(parse_cli({ "--max-model-len", "65536", "--max-num-seqs", "16",
                               "--vision-tower-placement", "vram" }, &c_ov), RAD_OK);
        omni::ResolvedDefaults rd_ov;
        omni::resolve_auto_defaults(ctx16, &c_ov, &rd_ov, empty_env);
        CHECK_EQ(c_ov.max_ctx, 65536);
        CHECK_EQ(c_ov.max_seqs, 16);
        CHECK_EQ(c_ov.tower_placement, TablePlacement::Vram);
        CHECK_EQ(rd_ov.find("max-model-len")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd_ov.find("max-num-seqs")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd_ov.find("vision-tower-placement")->source, omni::DefaultSource::OptOut);

        Config c_opt0;
        REQUIRE_EQ(parse_cli({ "--max-model-len", "0", "--max-num-seqs", "256" }, &c_opt0), RAD_OK);
        omni::ResolvedDefaults rd_opt0;
        omni::resolve_auto_defaults(ctx16, &c_opt0, &rd_opt0, empty_env);
        CHECK_EQ(c_opt0.max_ctx, 0);
        CHECK_EQ(c_opt0.max_seqs, 256);
        CHECK_EQ(rd_opt0.find("max-model-len")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_opt0.find("max-num-seqs")->source, omni::DefaultSource::OptOut);

        /* Match Engine::declare()'s exact actx when --vision-tower-placement ram is passed
         * (static_weight_bytes_per_card already excludes vision, static_weights_include_vision=false). */
        auto ctx16_ram_actx = ctx16;
        ctx16_ram_actx.static_weight_bytes_per_card -= ctx16.vision_tower_bytes_per_card;
        ctx16_ram_actx.static_weights_include_vision = false;
        Config c_leg;
        REQUIRE_EQ(parse_cli({ "--max-model-len", "32768", "--max-num-seqs", "2",
                               "--vision-tower-placement", "ram", "--host-pool-mib", "0" }, &c_leg), RAD_OK);
        omni::ResolvedDefaults rd_leg;
        omni::resolve_auto_defaults(ctx16_ram_actx, &c_leg, &rd_leg, empty_env);
        CHECK_EQ(rd_leg.find("max-model-len")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd_leg.find("max-num-seqs")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd_leg.find("vision-tower-placement")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(c_leg.host_pool_mib, 0);
        CHECK_EQ(rd_leg.find("host-pool-mib")->source, omni::DefaultSource::OptOut);

        /* --no-omni-defaults reverts max_seqs, max_ctx, vision_tower_placement, and host_pool_mib. */
        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx16, &c_off, &rd_off, empty_env);
        CHECK_EQ(c_off.max_seqs, 256);
        CHECK_EQ(c_off.max_ctx, 0);
        CHECK_EQ(c_off.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c_off.host_pool_mib, 0);
        CHECK_EQ(rd_off.find("max-num-seqs")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_off.find("max-model-len")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_off.find("vision-tower-placement")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_off.find("host-pool-mib")->source, omni::DefaultSource::OptOut);

        /* --deterministic, KLD, calib, and cvec capture keep stock defaults untouched. */
        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(ctx16, &c_det, &rd_det, empty_env);
        CHECK_EQ(c_det.max_seqs, 256);
        CHECK_EQ(c_det.max_ctx, 0);
        CHECK_EQ(c_det.tower_placement, TablePlacement::Vram);

        Config c_kld;
        REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl" }, &c_kld), RAD_OK);
        omni::ResolvedDefaults rd_kld;
        omni::resolve_auto_defaults(ctx16, &c_kld, &rd_kld, empty_env);
        CHECK_EQ(c_kld.max_seqs, 256);
        CHECK_EQ(c_kld.max_ctx, 0);
        CHECK_EQ(c_kld.tower_placement, TablePlacement::Vram);

        Config c_cal;
        REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
        omni::ResolvedDefaults rd_cal;
        omni::resolve_auto_defaults(ctx16, &c_cal, &rd_cal, empty_env);
        CHECK_EQ(c_cal.max_seqs, 256);
        CHECK_EQ(c_cal.max_ctx, 0);
        CHECK_EQ(c_cal.tower_placement, TablePlacement::Vram);

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(ctx16, &c_cap, &rd_cap,
                                    map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
        CHECK_EQ(c_cap.max_seqs, 256);
        CHECK_EQ(c_cap.max_ctx, 0);
        CHECK_EQ(c_cap.tower_placement, TablePlacement::Vram);

        /* Media generator (probe.gen_rows > 0) and embedding/reranker are NEVER capped. */
        auto gen16 = ctx16;
        gen16.probe.gen_rows = 4096;
        Config c_gen;
        REQUIRE_EQ(parse_cli({}, &c_gen), RAD_OK);
        omni::ResolvedDefaults rd_gen;
        omni::resolve_auto_defaults(gen16, &c_gen, &rd_gen, empty_env);
        CHECK_EQ(c_gen.max_seqs, 256);
        CHECK_EQ(c_gen.max_ctx, 0);
        CHECK_EQ(c_gen.tower_placement, TablePlacement::Vram);
        CHECK(rd_gen.find("max-num-seqs") == nullptr);
        CHECK(rd_gen.find("max-model-len") == nullptr);

        auto emb16 = ctx16;
        emb16.is_embedding_model = true;
        Config c_emb;
        REQUIRE_EQ(parse_cli({}, &c_emb), RAD_OK);
        omni::ResolvedDefaults rd_emb;
        omni::resolve_auto_defaults(emb16, &c_emb, &rd_emb, empty_env);
        CHECK_EQ(c_emb.max_seqs, 256);
        CHECK_EQ(c_emb.max_ctx, 0);
        CHECK_EQ(c_emb.tower_placement, TablePlacement::Vram);
        CHECK(rd_emb.find("max-num-seqs") == nullptr);
        CHECK(rd_emb.find("max-model-len") == nullptr);

        /* Idempotent re-resolve across tiers + clean restoration when disabling omni_defaults. */
        Config c_id;
        REQUIRE_EQ(parse_cli({}, &c_id), RAD_OK);
        omni::ResolvedDefaults r1, r2, r3;
        omni::resolve_auto_defaults(ctx16, &c_id, &r1, empty_env);
        CHECK_EQ(c_id.max_seqs, 2);
        CHECK_EQ(c_id.max_ctx, 32768);
        CHECK_EQ(c_id.tower_placement, TablePlacement::Ram);
        CHECK(c_id.host_pool_mib > 0);
        const auto ctx32 = make_qwen4_omni_ctx(32LL * kGiB, (int64_t)(31.29 * kGiB));
        omni::resolve_auto_defaults(ctx32, &c_id, &r2, empty_env);
        CHECK_EQ(c_id.max_seqs, 8);
        CHECK_EQ(c_id.max_ctx, 131072);
        CHECK_EQ(c_id.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c_id.host_pool_mib, 0);
        c_id.omni_defaults = false;
        omni::resolve_auto_defaults(ctx32, &c_id, &r3, empty_env);
        CHECK_EQ(c_id.max_seqs, 256);
        CHECK_EQ(c_id.max_ctx, 0);
        CHECK_EQ(c_id.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c_id.host_pool_mib, 0);
    }

    /* 6. End-to-end Direct .omni CLI -> resolve_auto_defaults() -> vram_budget_resolve()
     *    + refresh_post_plan_defaults() fallback honesty check. */
    {
        /* (a) Zero-YAML qwen4.omni on 32 GB R9700: 100% of 16.28 GiB experts fit in VRAM! */
        const char* argv32[] = { "radiance", "/nonexistent_e2e_test/qwen4.omni", "--port", "18040" };
        const fleet::CliRequest cli32 = fleet::parse_cli(4, argv32);
        REQUIRE(cli32.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc32;
        REQUIRE_EQ(fleet::load_direct_omni(cli32, &fc32), RAD_OK);
        Config cfg32 = fc32.models[0].cfg;
        omni::ResolvedDefaults rd32;
        omni::resolve_auto_defaults(make_qwen4_omni_ctx(32LL * kGiB, (int64_t)(31.29 * kGiB)),
                                    &cfg32, &rd32, empty_env);
        CHECK_EQ(cfg32.max_seqs, 8);
        CHECK_EQ(cfg32.max_ctx, 131072);
        VramFacts f32{};
        f32.capacity    = (int64_t)(31.86 * kGiB);
        f32.free        = (int64_t)(31.50 * kGiB);
        f32.arena       = 650LL * kMiB;
        f32.staging     = 120LL * kMiB;
        f32.n_queues    = 4;
        f32.queue_bytes = 36LL * kMiB;
        f32.prefetch    = 16LL * kMiB;
        f32.statics     = (int64_t)(4.03 * kGiB);
        f32.experts     = (int64_t)(16.28 * kGiB);
        f32.expert_floor = (int64_t)(16.58 * kGiB);
        f32.kv_fixed    = 1050LL * kMiB;
        f32.kv_one      = f32.kv_fixed + cfg32.max_ctx * 11200LL;
        f32.kv_ceiling  = f32.kv_fixed + cfg32.max_seqs * cfg32.max_ctx * 11200LL;
        f32.lends       = true;
        VramBudget vb32{};
        REQUIRE_EQ(vram_budget_resolve(cfg32, { f32 }, &vb32), RAD_OK);
        CHECK(vb32.experts >= f32.expert_floor);
        CHECK(vb32.kv >= f32.kv_one);

        /* (b) Direct .omni with --gpu-memory-mib 15360 on qwen4.omni: auto host_pool_mib +
         *     vision=ram + max_tok=512 + max_seqs=2 + max_ctx=32768 fits vram_budget_resolve()! */
        const char* argv16[] = { "radiance", "/nonexistent_e2e_test/qwen4.omni",
                                 "--gpu-memory-mib", "15360" };
        const fleet::CliRequest cli16 = fleet::parse_cli(4, argv16);
        REQUIRE(cli16.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc16;
        REQUIRE_EQ(fleet::load_direct_omni(cli16, &fc16), RAD_OK);
        Config cfg16 = fc16.models[0].cfg;
        omni::ResolvedDefaults rd16;
        omni::resolve_auto_defaults(make_qwen4_omni_ctx(32LL * kGiB, (int64_t)(14.93 * kGiB)),
                                    &cfg16, &rd16, empty_env);
        CHECK_EQ(cfg16.tower_placement, TablePlacement::Ram);
        CHECK(cfg16.host_pool_mib >= 8192);
        VramFacts f16{};
        f16.capacity     = (int64_t)(31.86 * kGiB);
        f16.free         = (int64_t)(31.50 * kGiB);
        f16.arena        = 535LL * kMiB;
        f16.staging      = 80LL * kMiB;
        f16.n_queues     = 4;
        f16.queue_bytes  = 36LL * kMiB;
        f16.prefetch     = 16LL * kMiB;
        f16.statics      = (int64_t)(3.20 * kGiB); /* vision offloaded to RAM */
        f16.experts      = (int64_t)(16.28 * kGiB);
        f16.expert_floor = std::max<int64_t>(0, f16.experts - (cfg16.host_pool_mib << 20) + 320LL * kMiB);
        f16.kv_fixed     = 265LL * kMiB;
        f16.kv_one       = f16.kv_fixed + cfg16.max_ctx * 11200LL;
        f16.kv_ceiling   = f16.kv_fixed + cfg16.max_seqs * cfg16.max_ctx * 11200LL;
        f16.lends        = true;
        VramBudget vb16{};
        REQUIRE_EQ(vram_budget_resolve(cfg16, { f16 }, &vb16), RAD_OK);
        CHECK(vb16.experts >= f16.expert_floor);
        CHECK(vb16.kv >= f16.kv_one);

        /* (c) refresh_post_plan_defaults() truthfully syncs vision fallback, host-pool revert, & re-stepped max_ctx. */
        omni::refresh_post_plan_defaults(cfg16, /*vision_fell_back_to_vram=*/true,
                                         /*final_max_ctx=*/16384, &rd16, /*host_pool_reverted=*/true);
        REQUIRE(rd16.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd16.find("vision-tower-placement")->value, std::string("vram"));
        CHECK_EQ(rd16.find("vision-tower-placement")->source, omni::DefaultSource::BaseDefault);
        CHECK(!rd16.find("vision-tower-placement")->changed_from_base);
        REQUIRE(rd16.find("host-pool-mib") != nullptr);
        CHECK_EQ(rd16.find("host-pool-mib")->value, std::string("0"));
        CHECK_EQ(rd16.find("host-pool-mib")->source, omni::DefaultSource::BaseDefault);
        REQUIRE(rd16.find("max-model-len") != nullptr);
        CHECK_EQ(rd16.find("max-model-len")->value, std::string("16384"));
        const json j16 = json::parse(rd16.to_json());
        CHECK_EQ(j16["settings"]["vision-tower-placement"]["value"], std::string("vram"));
        CHECK_EQ(j16["settings"]["host-pool-mib"]["value"], std::string("0"));
        CHECK_EQ(j16["settings"]["max-model-len"]["value"], std::string("16384"));
        CHECK(rd16.find("max-model-len")->reason.find("plan fallback") != std::string::npos);
    }
}

TEST(v310_blackwell_16gb_i8_kv_plan_restep_without_vision_fallback) {
    /* Regression test for P0 Blackwell 16 GB OOM:
     * Qwen3.8-27B 3.50 bpw on NVIDIA Blackwell (libbw: i8 KV instead of AMD i4r, plus DFlash2
     * kv_draft + real CUDA context/queues/arena) under --gpu-memory-mib 15360.
     * Engine::declare()'s 1280 MiB overhead estimate keeps max-model-len=32768, which slightly
     * overflows exact VramFacts in Engine::plan() even when vision_fell_back==false and
     * hp_reverted==false. plan_restep_max_ctx() MUST step 32768 -> 16384 (or 8192) cleanly in
     * BOTH Fleet mode (before broker_->grant()) and standalone mode (before vram_budget_resolve()). */
    constexpr int64_t kMiB = 1ll << 20;
    constexpr int64_t kGiB = 1ll << 30;
    auto empty_env = [](const char*) -> const char* { return nullptr; };

    /* 1. Resolve defaults for Qwen3.8-27B 3.50 bpw on Blackwell sm_120 under --gpu-memory-mib 15360. */
    omni::AutoPolicyContext bw16{};
    bw16.gpu_arch                       = "sm_120";
    bw16.device_backend                 = "cuda";
    bw16.model_arch                     = "qwen35";
    bw16.model_name                     = "Qwen3.8-27B-EXL3-3.50bpw";
    bw16.model_n_ctx_train              = 262144;
    bw16.model_head_dim                 = 256;
    bw16.model_gqa                      = 6;
    bw16.tp                             = 1;
    bw16.n_cards                        = 1;
    bw16.min_card_vram_bytes            = 96LL * kGiB; /* RTX PRO 6000 emulating 16 GB */
    bw16.min_card_free_vram_bytes       = 15360LL * kMiB;
    bw16.vram_co_resident               = 0;
    bw16.host_mem_avail_bytes           = 64LL * kGiB;
    bw16.host_mem_usable_bytes          = 56LL * kGiB;
    bw16.has_kv_i8_ops                  = true;
    bw16.has_kv_i6r_ops                 = false;
    bw16.has_kv_i4r_ops                 = false;
    bw16.static_weight_bytes_per_card   = (int64_t)(12.40 * kGiB);
    bw16.vision_tower_bytes_per_card    = (int64_t)(0.85 * kGiB);
    bw16.static_weights_include_vision  = false;
    bw16.embed_bytes_per_card           = (int64_t)(0.65 * kGiB);
    bw16.has_dflash2                    = true;

    Config cfg;
    cfg.gpu_memory_mib                  = 15360;
    cfg.given["--gpu-memory-mib"]       = "yaml";
    cfg.max_seqs                        = 2;
    cfg.given["--max-num-seqs"]         = "yaml";
    cfg.embedding_placement             = TablePlacement::Ram;
    cfg.embedding_placement_given       = true;
    cfg.tower_placement                 = TablePlacement::Ram;
    cfg.given["--vision-tower-placement"] = "yaml";

    omni::ResolvedDefaults rd;
    omni::resolve_auto_defaults(bw16, &cfg, &rd, empty_env);
    CHECK_EQ(cfg.kv_cache_dtype, std::string("i8"));
    CHECK_EQ(cfg.max_tok, 256);
    CHECK_EQ(cfg.mm_max_patches, 2048);
    CHECK_EQ(cfg.max_ctx, 32768);

    /* Helper: synthetic KV bytes for Blackwell i8 KV + DFlash2 kv_draft + GDN fixed state.
     * At 32768 tokens: kv_fixed (384 MiB) + 32768 * 48 KiB (1536 MiB) = 1920 MiB -> overflows 15360 MiB.
     * At 16384 tokens: kv_fixed (384 MiB) + 16384 * 48 KiB (768 MiB)  = 1152 MiB -> fits 15360 MiB! */
    constexpr int64_t kKvFixed      = 384LL * kMiB;
    constexpr int64_t kKvBytesPerTok = 48LL * 1024LL;
    auto fill_kv_for_ctx = [&](int64_t ctx, int64_t seqs, VramFacts* f) {
        f->kv_fixed   = kKvFixed;
        f->kv_one     = kKvFixed + ctx * kKvBytesPerTok;
        f->kv_ceiling = kKvFixed + seqs * ctx * kKvBytesPerTok;
    };

    VramFacts base_f{};
    base_f.capacity     = 96LL * kGiB;
    base_f.free         = 96LL * kGiB - 384LL * kMiB; /* realistic CUDA context + code objects */
    base_f.arena        = 536LL * kMiB;
    base_f.staging      = 96LL * kMiB;
    base_f.n_queues     = 3;
    base_f.queue_bytes  = 48LL * kMiB;
    base_f.statics      = 12900LL * kMiB; /* dense static weights after RAM emb + vision */
    base_f.experts      = 0;
    base_f.expert_floor = 0;
    base_f.lends        = false;
    fill_kv_for_ctx(cfg.max_ctx, cfg.max_seqs, &base_f);

    int probe_calls = 0;
    auto make_probe = [&]() -> omni::PlanCandProbeFn {
        return [&](int64_t cand, Config* trial_cfg, std::vector<VramFacts>* trial_facts,
                   int64_t* cand_kv_floor, bool* cand_kv_streams) -> bool {
            ++probe_calls;
            fill_kv_for_ctx(cand, trial_cfg->max_seqs, &(*trial_facts)[0]);
            *cand_kv_floor   = (*trial_facts)[0].kv_one;
            *cand_kv_streams = false;
            return true;
        };
    };

    /* 2. Fleet mode (pre-broker_->grant()): ask.need at 32768 exceeds 15360 MiB -> steps to 16384! */
    {
        Config broker_trial_cfg = cfg;
        broker_trial_cfg.vram_claim = cfg.gpu_memory_mib * kMiB;
        std::vector<VramFacts> on_card = { base_f };
        int64_t need_before = 0, want_before = 0;
        vram_budget_need(on_card, &need_before, &want_before);
        CHECK(need_before > broker_trial_cfg.vram_claim);

        probe_calls = 0;
        const omni::PlanRestepResult r = omni::plan_restep_max_ctx(
            cfg, bw16.model_n_ctx_train, /*model_eligible=*/true, /*cvec_cap=*/false,
            broker_trial_cfg, on_card, on_card[0].kv_one,
            /*check_fleet_need=*/true, make_probe());
        REQUIRE(r.stepped);
        CHECK_EQ(r.old_ctx, 32768);
        CHECK_EQ(r.new_ctx, 16384);
        CHECK_EQ(r.new_kv_floor, kKvFixed + 16384LL * kKvBytesPerTok);
        REQUIRE_EQ(r.new_facts.size(), 1u);

        int64_t need_after = 0, want_after = 0;
        vram_budget_need(r.new_facts, &need_after, &want_after);
        CHECK(need_after <= broker_trial_cfg.vram_claim);

        Config after_cfg = broker_trial_cfg;
        after_cfg.max_ctx = r.new_ctx;
        VramBudget vb{};
        REQUIRE_EQ(vram_budget_resolve(after_cfg, r.new_facts, &vb), RAD_OK);
        CHECK(vb.kv >= r.new_kv_floor);

        /* Verify refresh_post_plan_defaults() uses exact-VRAM-budget wording when !vision && !hp. */
        omni::ResolvedDefaults rd_copy = rd;
        omni::refresh_post_plan_defaults(after_cfg, /*vision_fell_back_to_vram=*/false,
                                         r.new_ctx, &rd_copy, /*host_pool_reverted=*/false);
        REQUIRE(rd_copy.find("max-model-len") != nullptr);
        CHECK_EQ(rd_copy.find("max-model-len")->value, std::string("16384"));
        CHECK(rd_copy.find("max-model-len")->reason.find("exact device VRAM budget") != std::string::npos);

        /* Calling again after stepping MUST be an immediate O(1) no-op (0 probe calls)! */
        probe_calls = 0;
        const omni::PlanRestepResult r2 = omni::plan_restep_max_ctx(
            after_cfg, bw16.model_n_ctx_train, /*model_eligible=*/true, /*cvec_cap=*/false,
            after_cfg, r.new_facts, r.new_kv_floor,
            /*check_fleet_need=*/true, make_probe());
        CHECK(!r2.stepped);
        CHECK_EQ(probe_calls, 0);
    }

    /* 3. Standalone mode (pre-vram_budget_resolve()): tighter card where 16384 still overflows -> steps to 8192! */
    {
        VramFacts tighter = base_f;
        tighter.statics = 13200LL * kMiB; /* leaves ~984 MiB elastic -> 16384 (1152 MiB) overflows, 8192 (768 MiB) fits */
        fill_kv_for_ctx(cfg.max_ctx, cfg.max_seqs, &tighter);

        probe_calls = 0;
        const omni::PlanRestepResult r = omni::plan_restep_max_ctx(
            cfg, bw16.model_n_ctx_train, /*model_eligible=*/true, /*cvec_cap=*/false,
            cfg, { tighter }, tighter.kv_one,
            /*check_fleet_need=*/false, make_probe());
        REQUIRE(r.stepped);
        CHECK_EQ(r.old_ctx, 32768);
        CHECK_EQ(r.new_ctx, 8192);
        CHECK_EQ(probe_calls, 2); /* probed 16384 (still short), then 8192 (fits) */

        Config after_cfg = cfg;
        after_cfg.max_ctx = r.new_ctx;
        VramBudget vb{};
        REQUIRE_EQ(vram_budget_resolve(after_cfg, r.new_facts, &vb), RAD_OK);
        CHECK(vb.kv >= r.new_kv_floor);
    }

    /* 4. Fleet 2-MiB rounding boundary guard: vram_budget_trial fits by 1 MiB, but vram_budget_need (+2 MiB)
     *    exceeds vram_claim by 1 MiB -> check_fleet_need=true MUST step down so Fleet::grant() succeeds! */
    {
        VramFacts edge = base_f;
        edge.statics = 0;
        int64_t zero_need = 0, zero_want = 0;
        vram_budget_need({ edge }, &zero_need, &zero_want);
        /* Set statics so fixed + statics + kv_one == 15359 MiB (trial fits by 1 MiB, need == 15361 MiB > 15360 MiB). */
        edge.statics = (15360LL * kMiB - zero_need) + 1LL * kMiB;
        int64_t edge_need = 0, edge_want = 0;
        vram_budget_need({ edge }, &edge_need, &edge_want);
        REQUIRE_EQ(edge_need, 15361LL * kMiB);

        Config claim_cfg = cfg;
        claim_cfg.vram_claim = 15360LL * kMiB;
        VramBudget trial_b{};
        REQUIRE_EQ(vram_budget_trial(claim_cfg, { edge }, &trial_b), RAD_OK);
        CHECK(trial_b.kv >= edge.kv_one); /* raw trial barely passes, but Fleet::grant() would fail! */

        const omni::PlanRestepResult r = omni::plan_restep_max_ctx(
            cfg, bw16.model_n_ctx_train, /*model_eligible=*/true, /*cvec_cap=*/false,
            claim_cfg, { edge }, edge.kv_one,
            /*check_fleet_need=*/true, make_probe());
        REQUIRE(r.stepped);
        CHECK_EQ(r.new_ctx, 16384);
        int64_t post_need = 0, post_want = 0;
        vram_budget_need(r.new_facts, &post_need, &post_want);
        CHECK(post_need <= claim_cfg.vram_claim);
    }

    /* 5. O(1) no-op guards: media generators/embeddings (!model_eligible), unknown n_ctx_train,
     *    explicit user --max-model-len, --no-omni-defaults, --kv-resident > 0, deterministic,
     *    cvec capture, floor (8192), and invalid --gpu-memory-mib (> capacity) MUST NOT step! */
    {
        auto expect_noop = [&](const Config& c, bool cvec_cap,
                               bool model_eligible = true, int64_t n_ctx_train = 262144) {
            probe_calls = 0;
            const omni::PlanRestepResult r = omni::plan_restep_max_ctx(
                c, n_ctx_train, model_eligible, cvec_cap, c, { base_f }, base_f.kv_one,
                /*check_fleet_need=*/false, make_probe());
            CHECK(!r.stepped);
            CHECK_EQ(probe_calls, 0);
        };

        /* Media generators (gen_rows > 0) and embedding models are NEVER re-stepped. */
        expect_noop(cfg, false, /*model_eligible=*/false, 33600);
        expect_noop(cfg, false, /*model_eligible=*/true,  /*n_ctx_train=*/0);

        Config c_user = cfg;
        c_user.given["--max-model-len"] = "cli";
        expect_noop(c_user, false);

        Config c_off = cfg;
        c_off.omni_defaults = false;
        expect_noop(c_off, false);

        /* --kv-resident > 0 bakes kv_resolve blocks at declare() time; never shrink post-declare. */
        Config c_kvres = cfg;
        c_kvres.kv_resident = 4096;
        expect_noop(c_kvres, false);

        Config c_det = cfg;
        c_det.deterministic = true;
        expect_noop(c_det, false);

        expect_noop(cfg, /*cvec_cap=*/true);

        Config c_floor = cfg;
        c_floor.max_ctx = omni::kMaxCtxStepFloor;
        expect_noop(c_floor, false);

        Config c_bad_mem = cfg;
        c_bad_mem.gpu_memory_mib = 200000; /* > 96 GiB capacity -> RAD_E_INVAL */
        expect_noop(c_bad_mem, false);
    }

    /* 6. Regression: --max-num-seqs 1 with non-MiB-aligned kv_ceiling (e.g. +4 KiB RAD_ALIGN_UNIT
     *    so MiB-rounded kv_one > kv_ceiling by up to 1 MiB - 1 B):
     *    - On a spacious card (96 GiB), MUST be an immediate O(1) no-op (0 probe calls, never crush to 8192!).
     *    - On a tight card (elastic < kv_ceiling), MUST still step down cleanly! */
    {
        Config c1 = cfg;
        c1.max_seqs = 1;
        c1.max_ctx  = 131072;
        c1.gpu_memory_mib = 0;
        c1.given.erase("--gpu-memory-mib");

        auto fill_1seq_unaligned = [&](int64_t ctx, VramFacts* f) {
            f->kv_fixed   = 4096; /* RAD_ALIGN_UNIT -> non-MiB-aligned ceiling */
            f->kv_ceiling = f->kv_fixed + ctx * kKvBytesPerTok;
            f->kv_one     = ((f->kv_ceiling + kMiB - 1) / kMiB) * kMiB; /* strictly > kv_ceiling! */
        };

        VramFacts spacious = base_f;
        fill_1seq_unaligned(c1.max_ctx, &spacious);
        REQUIRE(spacious.kv_one > spacious.kv_ceiling);

        probe_calls = 0;
        const omni::PlanRestepResult r_ok = omni::plan_restep_max_ctx(
            c1, bw16.model_n_ctx_train, /*model_eligible=*/true, /*cvec_cap=*/false,
            c1, { spacious }, spacious.kv_one, /*check_fleet_need=*/false,
            [&](int64_t cand, Config*, std::vector<VramFacts>* tf,
                int64_t* floor_out, bool* streams_out) -> bool {
                ++probe_calls;
                fill_1seq_unaligned(cand, &(*tf)[0]);
                *floor_out   = (*tf)[0].kv_one;
                *streams_out = false;
                return true;
            });
        CHECK(!r_ok.stepped);
        CHECK_EQ(probe_calls, 0);

        /* Now constrain VRAM to 15360 MiB where 131072 (6 GiB KV) overflows, 16384 (768 MiB KV) fits! */
        Config c1_tight = c1;
        c1_tight.gpu_memory_mib = 15360;
        c1_tight.given["--gpu-memory-mib"] = "cli";
        probe_calls = 0;
        const omni::PlanRestepResult r_step = omni::plan_restep_max_ctx(
            c1_tight, bw16.model_n_ctx_train, /*model_eligible=*/true, /*cvec_cap=*/false,
            c1_tight, { spacious }, spacious.kv_one, /*check_fleet_need=*/false,
            [&](int64_t cand, Config*, std::vector<VramFacts>* tf,
                int64_t* floor_out, bool* streams_out) -> bool {
                ++probe_calls;
                fill_1seq_unaligned(cand, &(*tf)[0]);
                *floor_out   = (*tf)[0].kv_one;
                *streams_out = false;
                return true;
            });
        REQUIRE(r_step.stepped);
        CHECK_EQ(r_step.new_ctx, 16384);
        Config c1_after = c1_tight;
        c1_after.max_ctx = r_step.new_ctx;
        VramBudget vb1{};
        REQUIRE_EQ(vram_budget_resolve(c1_after, r_step.new_facts, &vb1), RAD_OK);
        CHECK(c1_after.vram_kv_mib * kMiB >= r_step.new_kv_floor);
    }
}

TEST(v320_tight_static_16gb_mm_max_patches_and_max_tok_guard) {
    /* Phase 0B: On <= 18 GiB/card with >= 10 GiB effective static weights (e.g. Qwen3.8-27B
     * 3.50 bpw at 12.12 GiB), auto-cap unset --mm-max-patches -> 2048 (aligned to enc_merge)
     * and tighten unset --max-num-batched-tokens 512 -> 256, transparently reported in
     * /server_info["resolved_defaults"] and strictly user-overridable. */
    constexpr int64_t kMiB = 1ll << 20;
    constexpr int64_t kGiB = 1ll << 30;
    const auto empty_env = map_env({});

    auto make_ctx = [&](int64_t free_vram, int64_t static_w, int64_t vis_w,
                        bool has_vis, bool include_vis, int enc_merge = 4) {
        omni::AutoPolicyContext ctx{};
        ctx.gpu_arch                      = "sm_120";
        ctx.device_backend                = "cuda";
        ctx.n_cards                       = 1;
        ctx.tp                            = 1;
        ctx.min_card_vram_bytes           = std::max<int64_t>(free_vram, 16 * kGiB);
        ctx.min_card_free_vram_bytes      = free_vram;
        ctx.host_mem_avail_bytes          = 64LL * kGiB;
        ctx.host_mem_usable_bytes         = 56LL * kGiB;
        ctx.model_arch                    = "qwen35";
        ctx.model_head_dim                = 256;
        ctx.model_gqa                     = 6;
        ctx.model_n_ctx_train             = 262144;
        ctx.static_weight_bytes_per_card  = static_w;
        ctx.vision_tower_bytes_per_card   = vis_w;
        ctx.vision_tower_present          = has_vis ? 1 : 0;
        ctx.static_weights_include_vision = include_vis;
        ctx.has_kv_i8_ops                 = true;
        ctx.container_kind                = "omni";
        ctx.probe.enc_merge               = enc_merge;
        return ctx;
    };

    /* 1. Tight-static 16 GB (12.12 GiB static + vision tower): mm_max_patches=2048, max_tok=256,
     *    and both entries appear transparently in /server_info["resolved_defaults"] JSON. */
    {
        const auto ctx = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 879LL * kMiB, true, false);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 2048);
        CHECK_EQ(c.max_tok, 256);
        REQUIRE(rd.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd.find("mm-max-patches")->value, std::string("2048"));
        CHECK_EQ(rd.find("mm-max-patches")->base_value, std::string("16384"));
        CHECK_EQ(rd.find("mm-max-patches")->source, omni::DefaultSource::AutoHw);
        CHECK_EQ(rd.find("mm-max-patches")->opt_out_hint, std::string("--mm-max-patches 16384"));
        REQUIRE(rd.find("max-num-batched-tokens") != nullptr);
        CHECK_EQ(rd.find("max-num-batched-tokens")->value, std::string("256"));
        CHECK_EQ(rd.find("max-num-batched-tokens")->source, omni::DefaultSource::AutoHw);

        /* Verify JSON serialization for /server_info["resolved_defaults"]. */
        const json j = json::parse(rd.to_json());
        const json& settings = j.at("settings");
        REQUIRE(settings.contains("mm-max-patches"));
        CHECK_EQ(settings.at("mm-max-patches").at("value").get<std::string>(), std::string("2048"));
        CHECK_EQ(settings.at("mm-max-patches").at("source").get<std::string>(), std::string("auto-hw"));
        REQUIRE(settings.contains("max-num-batched-tokens"));
        CHECK_EQ(settings.at("max-num-batched-tokens").at("value").get<std::string>(), std::string("256"));
        CHECK_EQ(settings.at("max-num-batched-tokens").at("source").get<std::string>(), std::string("auto-hw"));
    }

    /* 2. enc_merge alignment (e.g. enc_merge = 9 -> 2048 aligns down to 2043) while keeping
     *    stock base_value/opt_out_hint = 16384 and classifying explicit 16384 as OptOut! */
    {
        const auto ctx = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 879LL * kMiB, true, false, 9);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 2043);
        CHECK_EQ(c.mm_max_patches % 9, 0);
        CHECK_EQ(c.max_tok, 256);
        REQUIRE(rd.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd.find("mm-max-patches")->base_value, std::string("16384"));
        CHECK_EQ(rd.find("mm-max-patches")->opt_out_hint, std::string("--mm-max-patches 16384"));

        Config c_opt;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "16384" }, &c_opt), RAD_OK);
        omni::ResolvedDefaults rd_opt;
        omni::resolve_auto_defaults(ctx, &c_opt, &rd_opt, empty_env);
        CHECK_EQ(c_opt.mm_max_patches, 16384);
        REQUIRE(rd_opt.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd_opt.find("mm-max-patches")->source, omni::DefaultSource::OptOut);
    }

    /* 3. Tight-static 16 GB text-only & audio-only / no-decoder (vision_tower_present == 0 even
     *    if audio encoder tower bytes > 0): max_tok=256, mm_max_patches stays -1! */
    {
        const auto ctx = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 0, false, false);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.max_tok, 256);
        CHECK_EQ(c.mm_max_patches, -1);
        CHECK(rd.find("mm-max-patches") == nullptr);

        /* Audio-only or !mm::decoder_available(): vision_tower_present == 0 overrides vis_w > 0. */
        const auto ctx_audio_only = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 879LL * kMiB, false, false);
        Config ca;
        REQUIRE_EQ(parse_cli({}, &ca), RAD_OK);
        omni::ResolvedDefaults rda;
        omni::resolve_auto_defaults(ctx_audio_only, &ca, &rda, empty_env);
        CHECK_EQ(ca.max_tok, 256);
        CHECK_EQ(ca.mm_max_patches, -1);
        CHECK(rda.find("mm-max-patches") == nullptr);
    }

    /* 4. Roomy 16 GB (< 10 GiB static weights, e.g. 6 GiB): keeps max_tok=512 & mm_max_patches=-1. */
    {
        const auto ctx = make_ctx(15360LL * kMiB, 6LL * kGiB, 879LL * kMiB, true, false);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.max_tok, 512);
        CHECK_EQ(c.mm_max_patches, -1);
        CHECK(rd.find("mm-max-patches") == nullptr);
        REQUIRE(rd.find("max-num-batched-tokens") != nullptr);
        CHECK_EQ(rd.find("max-num-batched-tokens")->value, std::string("512"));
    }

    /* 5. 32 GB card (13 GiB static + vision tower, max_seqs=8 >= 4): keeps max_tok=2048 and
     *    applies the v3.3.0 multi-agent mm-max-patches=4096 guardrail (while max_seqs=2 keeps -1). */
    {
        const auto ctx = make_ctx(31LL * kGiB, 13LL * kGiB, 879LL * kMiB, true, false);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.max_tok, 2048);
        CHECK_EQ(c.mm_max_patches, 4096);
        REQUIRE(rd.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd.find("mm-max-patches")->source, omni::DefaultSource::AutoHw);
        CHECK(rd.find("max-num-batched-tokens") == nullptr);
    }

    /* 6. Explicit user overrides (--mm-max-patches 16384 / 4096 / 2048 / 0 & --max-num-batched-tokens 512)
     *    are strictly preserved with accurate DefaultSource provenance. */
    {
        const auto ctx = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 879LL * kMiB, true, false);

        Config c_optout;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "16384", "--max-num-batched-tokens", "2048" }, &c_optout), RAD_OK);
        omni::ResolvedDefaults rd_optout;
        omni::resolve_auto_defaults(ctx, &c_optout, &rd_optout, empty_env);
        CHECK_EQ(c_optout.mm_max_patches, 16384);
        CHECK_EQ(c_optout.max_tok, 2048);
        CHECK_EQ(rd_optout.find("mm-max-patches")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd_optout.find("max-num-batched-tokens")->source, omni::DefaultSource::OptOut);

        Config c_custom;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "4096", "--max-num-batched-tokens", "512" }, &c_custom), RAD_OK);
        omni::ResolvedDefaults rd_custom;
        omni::resolve_auto_defaults(ctx, &c_custom, &rd_custom, empty_env);
        CHECK_EQ(c_custom.mm_max_patches, 4096);
        CHECK_EQ(c_custom.max_tok, 512);
        CHECK_EQ(rd_custom.find("mm-max-patches")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd_custom.find("max-num-batched-tokens")->source, omni::DefaultSource::UserOverride);

        Config c_leg;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "2048", "--max-num-batched-tokens", "256" }, &c_leg), RAD_OK);
        omni::ResolvedDefaults rd_leg;
        omni::resolve_auto_defaults(ctx, &c_leg, &rd_leg, empty_env);
        CHECK_EQ(rd_leg.find("mm-max-patches")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd_leg.find("max-num-batched-tokens")->source, omni::DefaultSource::LegacyOptinIgnored);

        /* Explicit --mm-max-patches 0 mirrors real Engine::declare() where vision_tower_present==0
         * and vision_tower_bytes_per_card==0, yet provenance MUST still appear in resolved_defaults! */
        const auto ctx_no_vis = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 0, false, false);
        Config c_text;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "0" }, &c_text), RAD_OK);
        omni::ResolvedDefaults rd_text;
        omni::resolve_auto_defaults(ctx_no_vis, &c_text, &rd_text, empty_env);
        CHECK_EQ(c_text.mm_max_patches, 0);
        REQUIRE(rd_text.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd_text.find("mm-max-patches")->value, std::string("0"));
        CHECK_EQ(rd_text.find("mm-max-patches")->source, omni::DefaultSource::UserOverride);

        /* "--mm-max-patches auto" keeps mm_max_patches = -1 so auto-policy applies 2048. */
        Config c_auto;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "auto" }, &c_auto), RAD_OK);
        omni::ResolvedDefaults rd_auto;
        omni::resolve_auto_defaults(ctx, &c_auto, &rd_auto, empty_env);
        CHECK_EQ(c_auto.mm_max_patches, 2048);
        CHECK_EQ(rd_auto.find("mm-max-patches")->source, omni::DefaultSource::AutoHw);
    }

    /* 7. --no-omni-defaults, --deterministic, and tier-switch idempotency (tight -> roomy -> 32 GB). */
    {
        const auto tight = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 879LL * kMiB, true, false);
        const auto roomy = make_ctx(15360LL * kMiB, 6LL * kGiB, 879LL * kMiB, true, false);
        const auto card32 = make_ctx(31LL * kGiB, 13LL * kGiB, 879LL * kMiB, true, false);

        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults r1, r2, r3, r4;
        omni::resolve_auto_defaults(tight, &c, &r1, empty_env);
        CHECK_EQ(c.mm_max_patches, 2048);
        CHECK_EQ(c.max_tok, 256);
        omni::resolve_auto_defaults(roomy, &c, &r2, empty_env);
        CHECK_EQ(c.mm_max_patches, -1);
        CHECK_EQ(c.max_tok, 512);
        /* On 32 GB (max_seqs=8 >= 4), multi-agent guardrail caps unset mm-max-patches to 4096. */
        omni::resolve_auto_defaults(card32, &c, &r3, empty_env);
        CHECK_EQ(c.mm_max_patches, 4096);
        CHECK_EQ(c.max_tok, 2048);

        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::resolve_auto_defaults(tight, &c_off, &r4, empty_env);
        CHECK_EQ(c_off.mm_max_patches, -1);
        CHECK_EQ(c_off.max_tok, 2048);
        CHECK_EQ(r4.find("mm-max-patches")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(r4.find("max-num-batched-tokens")->source, omni::DefaultSource::OptOut);

        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults r_det;
        omni::resolve_auto_defaults(tight, &c_det, &r_det, empty_env);
        CHECK_EQ(c_det.mm_max_patches, -1);
        CHECK_EQ(c_det.max_tok, 2048);
        CHECK_EQ(r_det.find("mm-max-patches")->source, omni::DefaultSource::BaseDefault);

        /* Internal Engine::declare() pre-sets (KLD, calib, media generators) set mm_max_patches >= 0
         * without inserting "--mm-max-patches" into given -- must NOT be overwritten or falsely
         * reported as UserOverride! */
        for (int64_t internal_val : { (int64_t)0, (int64_t)4096 }) {
            Config c_int;
            REQUIRE_EQ(parse_cli({}, &c_int), RAD_OK);
            c_int.mm_max_patches = internal_val;
            omni::ResolvedDefaults r_int;
            omni::resolve_auto_defaults(tight, &c_int, &r_int, empty_env);
            CHECK_EQ(c_int.mm_max_patches, internal_val);
            CHECK(r_int.find("mm-max-patches") == nullptr);
        }

        /* Multi-pass no-decoder transition: auto 2048 -> vision_tower_present=0 reverts to -1
         * cleanly and never turns into a synthetic UserOverride on a third resolve! */
        const auto no_dec = make_ctx(15360LL * kMiB, (int64_t)(12.12 * kGiB), 879LL * kMiB, false, false);
        Config c_mp;
        REQUIRE_EQ(parse_cli({}, &c_mp), RAD_OK);
        omni::ResolvedDefaults rm1, rm2, rm3;
        omni::resolve_auto_defaults(tight, &c_mp, &rm1, empty_env);
        CHECK_EQ(c_mp.mm_max_patches, 2048);
        omni::resolve_auto_defaults(no_dec, &c_mp, &rm2, empty_env);
        CHECK_EQ(c_mp.mm_max_patches, -1);
        CHECK(rm2.find("mm-max-patches") == nullptr);
        omni::resolve_auto_defaults(no_dec, &c_mp, &rm3, empty_env);
        CHECK_EQ(c_mp.mm_max_patches, -1);
        CHECK(rm3.find("mm-max-patches") == nullptr);
    }
}

TEST(v320_sm89_ada_headroom_guard_and_sm120_parity) {
    /* Blueprint B:
     * 1. Live free-VRAM headroom guard ((free_vram - static_weights) < 4.5 GiB) protects 24 GB
     *    RTX 4090 on 21.9 GiB models (Gemma-4-31B) just like 16 GB RTX 4080/5070 Ti on 13.37 GiB.
     * 2. Static overflow guard (static_weights > free_vram - 1.5 GiB) engages layer_offload,
     *    auto --gpu-memory-mib = floor(free_vram_mib - 1536), and auto host_pool_mib on 8/12 GB
     *    sm_89 cards and desktop RTX 4090 with display overhead.
     * 3. Exact feature-flag parity between sm_89 and sm_120 at equal VRAM across models. */
    constexpr int64_t kMiB = 1ll << 20;
    constexpr int64_t kGiB = 1ll << 30;
    const auto empty_env = map_env({});

    auto make_cuda_ctx = [&](const char* arch, int64_t total_vram, int64_t free_vram,
                             const char* model_arch, int64_t static_w, int64_t expert_w,
                             int64_t vis_w, bool has_vis) {
        omni::AutoPolicyContext ctx{};
        ctx.gpu_arch                      = arch;
        ctx.device_backend                = "cuda";
        ctx.n_cards                       = 1;
        ctx.tp                            = 1;
        ctx.min_card_vram_bytes           = total_vram;
        ctx.min_card_free_vram_bytes      = free_vram;
        ctx.host_mem_avail_bytes          = 64LL * kGiB;
        ctx.host_mem_usable_bytes         = 56LL * kGiB;
        ctx.model_arch                    = model_arch;
        ctx.model_head_dim                = 256;
        ctx.model_gqa                     = 6;
        ctx.model_n_ctx_train             = 262144;
        ctx.static_weight_bytes_per_card  = static_w;
        ctx.expert_weight_bytes_per_card  = expert_w;
        ctx.vision_tower_bytes_per_card   = vis_w;
        ctx.vision_tower_present          = has_vis ? 1 : 0;
        ctx.static_weights_include_vision = true;
        ctx.kv_bytes_per_tok_bf16         = 65536;
        ctx.kv_fixed_bytes_per_seq        = 128LL * kMiB;
        ctx.has_kv_i8_ops                 = true;
        ctx.has_kv_i6r_ops                = true;
        ctx.has_kv_i4r_ops                = true;
        ctx.has_dflash2                   = true;
        ctx.has_dflash_couple_ops         = true;
        ctx.has_bw_pdl_kernel             = false;
        ctx.has_bw_kv_raw8_kernel         = false;
        ctx.container_kind                = "omni";
        ctx.probe.draft_depth             = 7;
        ctx.probe.enc_merge               = 4;
        return ctx;
    };

    /* 1. Exact sm_89 vs sm_120 feature-flag parity at equal VRAM (16 GB, 24 GB, 32 GB). */
    struct ParityCase {
        int64_t total_gib, free_mib;
        const char* arch;
        int64_t static_mib, expert_mib, vis_mib;
    };
    const ParityCase cases[] = {
        { 16, 15360, "qwen35",   13240,     0,  879 },
        { 24, 24000, "gemma4",   22425,     0,  879 },
        { 24, 23500, "qwen4exp",  4100, 16670,  879 },
        { 32, 31200, "qwen35",   13240,     0,  879 },
    };
    for (const auto& tc : cases) {
        const auto c89  = make_cuda_ctx("sm_89",  tc.total_gib * kGiB, tc.free_mib * kMiB,
                                        tc.arch, tc.static_mib * kMiB, tc.expert_mib * kMiB,
                                        tc.vis_mib * kMiB, tc.vis_mib > 0);
        const auto c120 = make_cuda_ctx("sm_120", tc.total_gib * kGiB, tc.free_mib * kMiB,
                                        tc.arch, tc.static_mib * kMiB, tc.expert_mib * kMiB,
                                        tc.vis_mib * kMiB, tc.vis_mib > 0);
        Config cfg89, cfg120;
        REQUIRE_EQ(parse_cli({}, &cfg89), RAD_OK);
        REQUIRE_EQ(parse_cli({}, &cfg120), RAD_OK);
        omni::ResolvedDefaults rd89, rd120;
        omni::resolve_auto_defaults(c89, &cfg89, &rd89, empty_env);
        omni::resolve_auto_defaults(c120, &cfg120, &rd120, empty_env);

        CHECK_EQ(cfg89.kv_cache_dtype,       cfg120.kv_cache_dtype);
        CHECK_EQ(cfg89.max_tok,              cfg120.max_tok);
        CHECK_EQ(cfg89.mm_max_patches,       cfg120.mm_max_patches);
        CHECK_EQ(cfg89.max_seqs,             cfg120.max_seqs);
        CHECK_EQ(cfg89.max_ctx,              cfg120.max_ctx);
        CHECK_EQ(cfg89.tower_placement,      cfg120.tower_placement);
        CHECK_EQ(cfg89.placement,            cfg120.placement);
        CHECK_EQ(cfg89.gpu_headroom_mib,     cfg120.gpu_headroom_mib);
        CHECK_EQ(cfg89.gpu_memory_mib,       cfg120.gpu_memory_mib);
        CHECK_EQ(cfg89.host_pool_mib,        cfg120.host_pool_mib);
        CHECK_EQ(cfg89.n_spec,               cfg120.n_spec);
        CHECK_EQ(cfg89.draft_depth_adaptive, cfg120.draft_depth_adaptive);
        CHECK_EQ(cfg89.draft_coupling,       cfg120.draft_coupling);
        CHECK_EQ(cfg89.checkpoint_interval,  cfg120.checkpoint_interval);
        CHECK_EQ(cfg89.prefix_exact,         cfg120.prefix_exact);
        CHECK_EQ(cfg89.prefix_cache_mib,     cfg120.prefix_cache_mib);
        CHECK_EQ(rd89.entries.size(),        rd120.entries.size());
        for (const auto& e89 : rd89.entries) {
            const auto* e120 = rd120.find(e89.key);
            REQUIRE(e120 != nullptr);
            CHECK_EQ(e89.value, e120->value);
            CHECK_EQ(e89.source, e120->source);
        }
    }

    /* 2. Headless 24 GB RTX 4090 (24.0 GiB free) + 21.9 GiB Gemma-4-31B (incl. 879 MiB vision):
     *    vision offloads to RAM (reason must NOT mislabel as "16 GB VRAM tier") ->
     *    on-card static=21.04 GiB, headroom = 2.96 GiB (< 4.5 GiB, >= 1.5 GiB):
     *    triggers max_tok=256 & mm_max_patches=2048 WITHOUT engaging layer_offload! */
    {
        const auto ctx = make_cuda_ctx("sm_89", 24LL * kGiB, 24000LL * kMiB,
                                       "gemma4", (int64_t)(21.9 * kGiB), 0, 879LL * kMiB, true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.tower_placement, TablePlacement::Ram);
        REQUIRE(rd.find("vision-tower-placement") != nullptr);
        CHECK(rd.find("vision-tower-placement")->reason.find("16 GB VRAM tier") == std::string::npos);
        CHECK_EQ(c.max_tok, 256);
        CHECK_EQ(c.mm_max_patches, 2048);
        CHECK_EQ(c.placement, std::string("auto"));
        CHECK_EQ(c.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK_EQ(c.gpu_memory_mib, 0);
        CHECK_EQ(c.host_pool_mib, 0);
    }

    /* 3. Desktop 24 GB RTX 4090 (22.0 GiB free, 2.0 GiB display overhead) + 21.9 GiB Gemma-4-31B
     *    text-only (static > free - 1.5 GiB): engages layer_offload + gpu_headroom_mib = 1536
     *    + host_pool_mib > 0 + max_tok=256, AND passes vram_budget_resolve() end-to-end with
     *    zero already_held double-subtraction and sufficient host_pool_mib for the full spill! */
    {
        const int64_t free_mib = 22528; /* 22.0 GiB */
        const int64_t sw_bytes = (int64_t)(21.9 * kGiB);
        const auto ctx = make_cuda_ctx("sm_89", 24LL * kGiB, free_mib * kMiB,
                                       "gemma4", sw_bytes, 0, 0, false);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.placement, std::string("layer_offload"));
        CHECK_EQ(c.gpu_headroom_mib, omni::kLiveLayerOffloadReserveMiB);
        CHECK_EQ(c.gpu_memory_mib, 0);
        CHECK(c.host_pool_mib >= 512);
        CHECK_EQ(c.max_tok, 256);
        REQUIRE(rd.find("placement") != nullptr);
        CHECK_EQ(rd.find("placement")->source, omni::DefaultSource::AutoHw);
        REQUIRE(rd.find("gpu-headroom-mib") != nullptr);
        CHECK_EQ(rd.find("gpu-headroom-mib")->value, std::to_string(omni::kLiveLayerOffloadReserveMiB));

        /* End-to-end vram_budget_resolve(): exact 1536 MiB headroom, zero double-subtraction,
         * and auto host_pool_mib covers 100% of static weights spilled off the card! */
        VramFacts f{};
        f.capacity    = 24LL * kGiB;
        f.free        = free_mib * kMiB;
        f.arena       = 420LL * kMiB;
        f.staging     = 128LL * kMiB;
        f.n_queues    = 4;
        f.queue_bytes = 36LL * kMiB;
        f.statics     = sw_bytes;
        f.kv_fixed    = 128LL * kMiB;
        f.kv_one      = f.kv_fixed + c.max_ctx * 65536LL;
        f.kv_ceiling  = f.kv_fixed + c.max_seqs * c.max_ctx * 65536LL;
        f.lends       = true;
        VramBudget vb{};
        REQUIRE_EQ(vram_budget_resolve(c, { f }, &vb), RAD_OK);
        CHECK_EQ(vb.headroom, omni::kLiveLayerOffloadReserveMiB * kMiB);
        CHECK(vb.claimable > 0);
        CHECK(vb.kv >= f.kv_one);
        const int64_t spilled = f.statics - vb.statics;
        CHECK(spilled > 0);
        CHECK((c.host_pool_mib * kMiB) >= spilled);
    }

    /* 4. 8 GB RTX 4060 & 12 GB RTX 4070 sm_89 cards (plus heavily occupied 8 GB desktop with
     *    3.5 GiB already held!) running 13.37 GiB Qwen3.8-27B: cleanly engage layer_offload,
     *    gpu_headroom_mib=1536, host_pool_mib >= spilled, max_tok=256, mm_max_patches=2048,
     *    and succeed end-to-end in vram_budget_resolve()! */
    const std::pair<int64_t, int64_t> small_cards[] = {
        { 8,  8 * 1024 - 512 },   /* 8 GB RTX 4060, 7.5 GiB free */
        { 8,  4608           },   /* 8 GB RTX 4060 desktop, 4.5 GiB free (3.5 GiB already held!) */
        { 12, 12 * 1024 - 512 },  /* 12 GB RTX 4070, 11.5 GiB free */
    };
    for (const auto& [total_gib, free_mib] : small_cards) {
        const int64_t sw_total = (int64_t)(13.37 * kGiB);
        const auto ctx = make_cuda_ctx("sm_89", total_gib * kGiB, free_mib * kMiB,
                                       "qwen35", sw_total, 0, 879LL * kMiB, true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.placement, std::string("layer_offload"));
        CHECK_EQ(c.gpu_headroom_mib, omni::kLiveLayerOffloadReserveMiB);
        CHECK_EQ(c.gpu_memory_mib, 0);
        CHECK(c.host_pool_mib >= 512);
        CHECK_EQ(c.max_tok, 256);
        CHECK_EQ(c.mm_max_patches, 2048);

        VramFacts f{};
        f.capacity    = total_gib * kGiB;
        f.free        = free_mib * kMiB;
        f.arena       = 420LL * kMiB;
        f.staging     = 128LL * kMiB;
        f.n_queues    = 4;
        f.queue_bytes = 36LL * kMiB;
        f.statics     = sw_total - 879LL * kMiB; /* vision offloaded to RAM */
        f.kv_fixed    = 128LL * kMiB;
        f.kv_one      = f.kv_fixed + c.max_ctx * (65536LL * 27 / 100);
        f.kv_ceiling  = f.kv_fixed + c.max_seqs * c.max_ctx * (65536LL * 27 / 100);
        f.lends       = true;
        VramBudget vb{};
        REQUIRE_EQ(vram_budget_resolve(c, { f }, &vb), RAD_OK);
        CHECK_EQ(vb.headroom, omni::kLiveLayerOffloadReserveMiB * kMiB);
        CHECK(vb.claimable > 0);
        CHECK((c.host_pool_mib * kMiB) >= (f.statics - vb.statics));

        /* Explicit --placement all_vram and --no-omni-defaults cleanly opt out. */
        Config c_opt;
        REQUIRE_EQ(parse_cli({ "--placement", "all_vram" }, &c_opt), RAD_OK);
        omni::ResolvedDefaults rd_opt;
        omni::resolve_auto_defaults(ctx, &c_opt, &rd_opt, empty_env);
        CHECK_EQ(c_opt.placement, std::string("all_vram"));
        CHECK_EQ(c_opt.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK_EQ(c_opt.host_pool_mib, 0);

        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx, &c_off, &rd_off, empty_env);
        CHECK_EQ(c_off.placement, std::string("auto"));
        CHECK_EQ(c_off.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK_EQ(c_off.host_pool_mib, 0);
    }

    /* 5. MoE on 8 GB (Qwen4-35B-A3B: 4100 MiB non-expert static + 16670 MiB routed experts on
     *    5500 MiB free VRAM): MUST NOT raise gpu_headroom_mib or set layer_offload (would starve
     *    non-offloadable static weights), while still auto-sizing host_pool_mib for experts! */
    {
        const auto ctx = make_cuda_ctx("sm_89", 8LL * kGiB, 5500LL * kMiB,
                                       "qwen4exp", 4100LL * kMiB, 16670LL * kMiB, 0, false);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.placement, std::string("auto"));
        CHECK_EQ(c.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK_EQ(c.gpu_memory_mib, 0);
        CHECK(c.host_pool_mib >= 1024);
    }

    /* 6. Forced --vision-tower-placement vram keeps tower in on-card static bytes and triggers
     *    layer_offload + headroom=1536 when host RAM can pin a spill pool; when host RAM is too
     *    low (2 GiB usable) and no spill destination exists, MUST NOT force layer_offload or
     *    headroom=1536 (so the 13.37 GiB model still fits cleanly in 14.7 GiB VRAM!). */
    {
        /* 13.37 GiB static incl. 879 MiB vision, 14.7 GiB free -> if tower stayed in VRAM,
         * headroom = 1.33 GiB < 1.5 GiB -> MUST trigger layer_offload + headroom=1536! */
        const auto ctx = make_cuda_ctx("sm_89", 16LL * kGiB, (int64_t)(14.7 * kGiB),
                                       "qwen35", (int64_t)(13.37 * kGiB), 0, 879LL * kMiB, true);
        Config c_vram;
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "vram" }, &c_vram), RAD_OK);
        omni::ResolvedDefaults rd_vram;
        omni::resolve_auto_defaults(ctx, &c_vram, &rd_vram, empty_env);
        CHECK_EQ(c_vram.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c_vram.placement, std::string("layer_offload"));
        CHECK_EQ(c_vram.gpu_headroom_mib, omni::kLiveLayerOffloadReserveMiB);
        CHECK(c_vram.host_pool_mib >= 512);

        /* Low usable host RAM (2 GiB): auto-pin fails AND no spill destination exists ->
         * MUST keep placement=auto & stock headroom=96 so vram_budget_resolve() fits in VRAM! */
        auto ctx_lowram = ctx;
        ctx_lowram.host_mem_avail_bytes  = 4LL * kGiB;
        ctx_lowram.host_mem_usable_bytes = 2LL * kGiB;
        Config c_lr;
        REQUIRE_EQ(parse_cli({}, &c_lr), RAD_OK);
        omni::ResolvedDefaults rd_lr;
        omni::resolve_auto_defaults(ctx_lowram, &c_lr, &rd_lr, empty_env);
        CHECK_EQ(c_lr.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c_lr.placement, std::string("auto"));
        CHECK_EQ(c_lr.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK_EQ(c_lr.host_pool_mib, 0);
        VramFacts flr{};
        flr.capacity    = 16LL * kGiB;
        flr.free        = (int64_t)(14.7 * kGiB);
        flr.arena       = 420LL * kMiB;
        flr.staging     = 128LL * kMiB;
        flr.n_queues    = 4;
        flr.queue_bytes = 36LL * kMiB;
        flr.statics     = (int64_t)(13.37 * kGiB);
        flr.kv_fixed    = 128LL * kMiB;
        flr.kv_one      = flr.kv_fixed + c_lr.max_ctx * (65536LL * 27 / 100);
        flr.kv_ceiling  = flr.kv_fixed + c_lr.max_seqs * c_lr.max_ctx * (65536LL * 27 / 100);
        flr.lends       = true;
        VramBudget vblr{};
        REQUIRE_EQ(vram_budget_resolve(c_lr, { flr }, &vblr), RAD_OK);
        CHECK_EQ(vblr.statics, flr.statics);
        CHECK(vblr.kv >= flr.kv_one);
    }

    /* 6b. Overhead + KV floor before raising --gpu-headroom-mib 1536: on a 4 GB card with only
     *     2150 MiB free (OR 4.5 GiB free with user --max-num-batched-tokens 2048), keeping stock
     *     96 MiB headroom prevents RAD_E_NOMEM in vram_budget_resolve()! */
    {
        const auto ctx_2150 = make_cuda_ctx("sm_89", 4LL * kGiB, 2150LL * kMiB,
                                            "qwen35", (int64_t)(13.37 * kGiB), 0, 0, false);
        Config c2150;
        REQUIRE_EQ(parse_cli({}, &c2150), RAD_OK);
        omni::ResolvedDefaults rd2150;
        omni::resolve_auto_defaults(ctx_2150, &c2150, &rd2150, empty_env);
        CHECK_EQ(c2150.placement, std::string("layer_offload"));
        CHECK_EQ(c2150.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK(!rd2150.advisories.empty());
        VramFacts f2150{};
        f2150.capacity    = 4LL * kGiB;
        f2150.free        = 2150LL * kMiB;
        f2150.arena       = 420LL * kMiB;
        f2150.staging     = 128LL * kMiB;
        f2150.n_queues    = 4;
        f2150.queue_bytes = 36LL * kMiB;
        f2150.statics     = (int64_t)(13.37 * kGiB);
        f2150.kv_fixed    = 128LL * kMiB;
        f2150.kv_one      = f2150.kv_fixed + c2150.max_ctx * (65536LL * 27 / 100);
        f2150.kv_ceiling  = f2150.kv_fixed + c2150.max_seqs * c2150.max_ctx * (65536LL * 27 / 100);
        f2150.lends       = true;
        VramBudget vb2150{};
        REQUIRE_EQ(vram_budget_resolve(c2150, { f2150 }, &vb2150), RAD_OK);
        CHECK(vb2150.claimable > 0);
        CHECK((c2150.host_pool_mib * kMiB) >= (f2150.statics - vb2150.statics));

        const auto ctx_2048 = make_cuda_ctx("sm_89", 8LL * kGiB, 4608LL * kMiB,
                                            "qwen35", (int64_t)(13.37 * kGiB), 0, 0, false);
        Config c2048;
        REQUIRE_EQ(parse_cli({ "--max-num-batched-tokens", "2048" }, &c2048), RAD_OK);
        omni::ResolvedDefaults rd2048;
        omni::resolve_auto_defaults(ctx_2048, &c2048, &rd2048, empty_env);
        CHECK_EQ(c2048.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
    }

    /* 6c. Explicit --gpu-memory-mib 8192 on a 24 GB card is visible to ALL live-headroom guards,
     *     explicit --placement expert_tiered suppresses auto headroom, and explicit
     *     --gpu-headroom-mib 4096 does NOT double-subtract into an inflated host_pool_mib! */
    {
        const auto ctx24 = make_cuda_ctx("sm_89", 24LL * kGiB, 23500LL * kMiB,
                                         "qwen35", (int64_t)(13.37 * kGiB), 0, 879LL * kMiB, true);
        Config cg;
        REQUIRE_EQ(parse_cli({ "--gpu-memory-mib", "8192" }, &cg), RAD_OK);
        omni::ResolvedDefaults rdg;
        omni::resolve_auto_defaults(ctx24, &cg, &rdg, empty_env);
        CHECK_EQ(cg.tower_placement, TablePlacement::Ram);
        CHECK_EQ(cg.max_tok, 256);
        CHECK_EQ(cg.mm_max_patches, 2048);
        CHECK_EQ(cg.placement, std::string("layer_offload"));
        CHECK_EQ(cg.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK(cg.host_pool_mib >= 4096);

        const auto ctx12 = make_cuda_ctx("sm_89", 12LL * kGiB, 11500LL * kMiB,
                                         "qwen35", (int64_t)(13.37 * kGiB), 0, 0, false);
        Config ce;
        REQUIRE_EQ(parse_cli({ "--placement", "expert_tiered" }, &ce), RAD_OK);
        omni::ResolvedDefaults rde;
        omni::resolve_auto_defaults(ctx12, &ce, &rde, empty_env);
        CHECK_EQ(ce.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);

        /* Simulated Engine::declare() with user --gpu-headroom-mib 4096 (already subtracted from
         * min_card_free_vram_bytes: 16384 - 4096 = 12288 MiB): host_pool_mib must NOT subtract
         * 4096 MiB a second time! */
        const auto ctx_uh = make_cuda_ctx("sm_89", 16LL * kGiB, 12288LL * kMiB,
                                          "qwen35", (int64_t)(13.37 * kGiB), 0, 0, false);
        Config cuh;
        REQUIRE_EQ(parse_cli({ "--gpu-headroom-mib", "4096" }, &cuh), RAD_OK);
        omni::ResolvedDefaults rduh;
        omni::resolve_auto_defaults(ctx_uh, &cuh, &rduh, empty_env);
        CHECK_EQ(cuh.gpu_headroom_mib, 4096);
        CHECK(cuh.host_pool_mib >= 2048);
        CHECK(cuh.host_pool_mib < 6144); /* would be ~7680+ MiB if 4096 MiB were double-subtracted! */

        /* Explicit --host-pool-mib 0 opts out of RAM spilling -> MUST suppress layer_offload &
         * 1536 MiB headroom reserve (and emit advisory when static > free); combining with
         * --weights-disk-tier provides a spill destination so layer_offload + 1536 MiB engage! */
        const auto ctx_hp0_fit = make_cuda_ctx("sm_89", 24LL * kGiB, 22528LL * kMiB,
                                               "gemma4", (int64_t)(20.8 * kGiB), 0, 0, false);
        Config chp0;
        REQUIRE_EQ(parse_cli({ "--host-pool-mib", "0" }, &chp0), RAD_OK);
        omni::ResolvedDefaults rdhp0;
        omni::resolve_auto_defaults(ctx_hp0_fit, &chp0, &rdhp0, empty_env);
        CHECK_EQ(chp0.placement, std::string("auto"));
        CHECK_EQ(chp0.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK_EQ(chp0.host_pool_mib, 0);

        const auto ctx_hp0_over = make_cuda_ctx("sm_89", 12LL * kGiB, 11500LL * kMiB,
                                                "qwen35", (int64_t)(13.37 * kGiB), 0, 0, false);
        Config chp0_over;
        REQUIRE_EQ(parse_cli({ "--host-pool-mib", "0" }, &chp0_over), RAD_OK);
        omni::ResolvedDefaults rdhp0_over;
        omni::resolve_auto_defaults(ctx_hp0_over, &chp0_over, &rdhp0_over, empty_env);
        CHECK_EQ(chp0_over.placement, std::string("auto"));
        CHECK_EQ(chp0_over.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK(!rdhp0_over.advisories.empty());

        Config chp0_disk;
        REQUIRE_EQ(parse_cli({ "--host-pool-mib", "0", "--weights-disk-tier" }, &chp0_disk), RAD_OK);
        omni::ResolvedDefaults rdhp0_disk;
        omni::resolve_auto_defaults(ctx_hp0_over, &chp0_disk, &rdhp0_disk, empty_env);
        CHECK_EQ(chp0_disk.placement, std::string("layer_offload"));
        CHECK_EQ(chp0_disk.gpu_headroom_mib, omni::kLiveLayerOffloadReserveMiB);
    }

    /* 7. Double-resolve & tight -> roomy -> tight tier-switch idempotency:
     *    zero ratcheting and zero stale placement / gpu_headroom_mib / host_pool_mib! */
    {
        const auto ctx_tight = make_cuda_ctx("sm_89", 12LL * kGiB, 11500LL * kMiB,
                                             "qwen35", (int64_t)(13.37 * kGiB), 0, 879LL * kMiB, true);
        const auto ctx_roomy = make_cuda_ctx("sm_89", 32LL * kGiB, 31200LL * kMiB,
                                             "qwen35", (int64_t)(13.37 * kGiB), 0, 879LL * kMiB, true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd1, rd2, rd_roomy, rd3;
        omni::resolve_auto_defaults(ctx_tight, &c, &rd1, empty_env);
        const int64_t hp1 = c.host_pool_mib;
        const int64_t hd1 = c.gpu_headroom_mib;
        omni::resolve_auto_defaults(ctx_tight, &c, &rd2, empty_env);
        CHECK_EQ(c.placement,        std::string("layer_offload"));
        CHECK_EQ(c.gpu_headroom_mib, hd1);
        CHECK_EQ(c.host_pool_mib,    hp1);
        CHECK_EQ(rd1.entries.size(), rd2.entries.size());

        /* Switch to roomy 32 GB card: reverts placement, gpu_headroom_mib, host_pool_mib, vision! */
        omni::resolve_auto_defaults(ctx_roomy, &c, &rd_roomy, empty_env);
        CHECK_EQ(c.placement,        std::string("auto"));
        CHECK_EQ(c.gpu_headroom_mib, omni::kBaseGpuHeadroomMiB);
        CHECK_EQ(c.host_pool_mib,    0);
        CHECK_EQ(c.tower_placement,  TablePlacement::Vram);

        /* Switch back to tight 12 GB card: matches rd1 identically! */
        omni::resolve_auto_defaults(ctx_tight, &c, &rd3, empty_env);
        CHECK_EQ(c.placement,        std::string("layer_offload"));
        CHECK_EQ(c.gpu_headroom_mib, hd1);
        CHECK_EQ(c.host_pool_mib,    hp1);
        CHECK_EQ(c.tower_placement,  TablePlacement::Ram);
    }

    /* 8. Low-VRAM advisory stays silent under --no-omni-defaults & --deterministic. */
    {
        const auto ctx_tiny = make_cuda_ctx("sm_89", 4LL * kGiB, 1800LL * kMiB,
                                            "qwen35", (int64_t)(13.37 * kGiB), 0, 0, false);
        Config c_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx_tiny, &c_off, &rd_off, empty_env);
        CHECK(rd_off.advisories.empty());

        Config c_det;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(ctx_tiny, &c_det, &rd_det, empty_env);
        CHECK(rd_det.advisories.empty());
    }
}

TEST(v320_phase5_per_backend_kv_cert_narrowed_profiles_and_telemetry) {
    constexpr int64_t kGiB = 1ll << 30;
    const auto empty_env = map_env({});

    /* 1. Per-backend certification gate:
     *    - Qwen3.8-27B IS certified on Blackwell (`sm_120`) & Ada (`sm_89`) for i6r (roomy) & i4r
     *      (tight 16 GB), so tight 16 GB sm_120/sm_89 promotes to i4r and roomy 32 GB promotes to i6r!
     *    - On uncertified backends (e.g. Hopper `sm_90`, `kBackendNone`), Qwen3.8-27B MUST NOT
     *      auto-promote to i6r/i4r; it falls back cleanly to i8 with explicit /server_info telemetry! */
    {
        omni::AutoPolicyContext bw{};
        bw.gpu_arch                     = "sm_120";
        bw.device_backend               = "cuda";
        bw.n_cards                      = 1;
        bw.tp                           = 1;
        bw.min_card_vram_bytes          = 16LL * kGiB;
        bw.min_card_free_vram_bytes     = 15LL * kGiB;
        bw.host_mem_avail_bytes         = 64LL * kGiB;
        bw.model_arch                   = "qwen35";
        bw.model_head_dim               = 256;
        bw.model_gqa                    = 6;
        bw.static_weight_bytes_per_card = 12LL * kGiB;
        bw.has_kv_i8_ops                = true;
        bw.has_kv_i6r_ops               = true;
        bw.has_kv_i64r_ops              = true;
        bw.has_kv_i4r_ops               = true;
        bw.container_kind               = "omni";

        for (const char* nv_arch : { "sm_120", "sm_89" }) {
            auto nv_tight = bw;
            nv_tight.gpu_arch = nv_arch;
            Config c;
            REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
            omni::ResolvedDefaults rd;
            omni::resolve_auto_defaults(nv_tight, &c, &rd, empty_env);
            CHECK_EQ(rd.model_profile.profile_id, std::string("qwen3.8-27b"));
            CHECK_EQ(c.kv_cache_dtype, std::string("i4r"));
            CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI4rTight);
            CHECK_EQ(rd.model_profile.verified_i64r_backends, std::string("r4d,bw,bw_ada"));
            CHECK_EQ(rd.model_profile.verified_i6r_backends, std::string("r4d,bw,bw_ada"));
            CHECK_EQ(rd.model_profile.verified_i4r_backends, std::string("r4d,bw,bw_ada"));
            CHECK(rd.model_profile.kv_fallback_reason.empty());

            auto nv_roomy = nv_tight;
            nv_roomy.min_card_vram_bytes      = 32LL * kGiB;
            nv_roomy.min_card_free_vram_bytes = 30LL * kGiB;
            Config cr;
            REQUIRE_EQ(parse_cli({}, &cr), RAD_OK);
            omni::ResolvedDefaults rdr;
            omni::resolve_auto_defaults(nv_roomy, &cr, &rdr, empty_env);
            CHECK_EQ(cr.kv_cache_dtype, std::string("i6-4r"));
            CHECK_EQ(rdr.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
            CHECK(rdr.model_profile.kv_fallback_reason.empty());
        }

        /* Uncertified backend (`sm_90`, `kBackendNone`) falls back cleanly to i8! */
        auto unc = bw;
        unc.gpu_arch = "sm_90";
        Config c_unc;
        REQUIRE_EQ(parse_cli({}, &c_unc), RAD_OK);
        omni::ResolvedDefaults rd_unc;
        omni::resolve_auto_defaults(unc, &c_unc, &rd_unc, empty_env);
        CHECK_EQ(rd_unc.model_profile.profile_id, std::string("qwen3.8-27b"));
        CHECK_EQ(c_unc.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(rd_unc.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
        CHECK_EQ(rd_unc.model_profile.active_backend, std::string("none"));
        CHECK_EQ(rd_unc.model_profile.verified_i64r_backends, std::string("r4d,bw,bw_ada"));
        CHECK_EQ(rd_unc.model_profile.verified_i6r_backends, std::string("r4d,bw,bw_ada"));
        CHECK_EQ(rd_unc.model_profile.verified_i4r_backends, std::string("r4d,bw,bw_ada"));
        CHECK(rd_unc.model_profile.kv_fallback_reason.find("not yet certified") != std::string::npos);

        const json j = json::parse(rd_unc.to_json());
        const json& mp = j.at("model_profile");
        CHECK_EQ(mp.at("kv_cache_dtype").get<std::string>(), std::string("i8"));
        CHECK_EQ(mp.at("active_backend").get<std::string>(), std::string("none"));
        CHECK_EQ(mp.at("verified_i64r_backends").get<std::string>(), std::string("r4d,bw,bw_ada"));
        CHECK_EQ(mp.at("verified_i6r_backends").get<std::string>(), std::string("r4d,bw,bw_ada"));
        CHECK_EQ(mp.at("verified_i4r_backends").get<std::string>(), std::string("r4d,bw,bw_ada"));
        REQUIRE(mp.contains("kv_fallback_reason"));
        CHECK(mp.at("kv_fallback_reason").get<std::string>().find("not yet certified") !=
              std::string::npos);
    }

    /* 2. Headroom check on BOTH 16 GB and 32 GB tiers: Qwen3.8-27B on a 16 GB RDNA4 card with
     *    ample post-weight headroom (>= 6 GiB free, e.g. 15 - 8 = 7 GiB) MUST stay on i6-4r and
     *    NEVER downgrade to 4-bit i4r! */
    {
        omni::AutoPolicyContext r16{};
        r16.gpu_arch                     = "gfx1201";
        r16.device_backend               = "aql";
        r16.n_cards                      = 1;
        r16.tp                           = 1;
        r16.min_card_vram_bytes          = 16LL * kGiB;
        r16.min_card_free_vram_bytes     = 15LL * kGiB;
        r16.host_mem_avail_bytes         = 64LL * kGiB;
        r16.model_arch                   = "qwen35";
        r16.model_head_dim               = 256;
        r16.model_gqa                    = 6;
        r16.static_weight_bytes_per_card = 8LL * kGiB;  /* 7 GiB headroom >= 6 GiB */
        r16.has_kv_i8_ops                = true;
        r16.has_kv_i6r_ops               = true;
        r16.has_kv_i64r_ops              = true;
        r16.has_kv_i4r_ops               = true;
        r16.container_kind               = "omni";

        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(r16, &c, &rd, empty_env);
        CHECK_EQ(rd.model_profile.profile_id, std::string("qwen3.8-27b"));
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK(rd.model_profile.kv_fallback_reason.empty());
    }

    /* 3. Split generic "qwen35" (e.g. Qwen3.5-4B/9B gqa=4 on 16 GB tight card): MUST stay on
     *    VerifiedI8 and NEVER auto-promote to i6r or i4r! */
    {
        omni::AutoPolicyContext q9b{};
        q9b.gpu_arch                     = "gfx1201";
        q9b.device_backend               = "aql";
        q9b.n_cards                      = 1;
        q9b.tp                           = 1;
        q9b.min_card_vram_bytes          = 16LL * kGiB;
        q9b.min_card_free_vram_bytes     = 15LL * kGiB;
        q9b.host_mem_avail_bytes         = 64LL * kGiB;
        q9b.model_arch                   = "qwen35";
        q9b.model_head_dim               = 256;
        q9b.model_gqa                    = 4;
        q9b.static_weight_bytes_per_card = 11LL * kGiB;
        q9b.has_kv_i8_ops                = true;
        q9b.has_kv_i6r_ops               = true;
        q9b.has_kv_i4r_ops               = true;
        q9b.container_kind               = "omni";

        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(q9b, &c, &rd, empty_env);
        CHECK_EQ(rd.model_profile.profile_id, std::string("qwen35"));
        CHECK_EQ(c.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
    }

    /* 4. No lossy defaults (AGENTS.md):
     *    - Muse Glimmer 1.5 (Option A VerifiedI6_4r on RDNA4; VerifiedI6r fallback on RDNA4/BW/Ada;
     *      NEVER drops to i4r!): when has_kv_i64r_ops=false and has_kv_i6r_ops=true it falls back
     *      cleanly to certified i6r, when has_kv_i6r_ops=false it falls back to i8, and when
     *      has_kv_i64r_ops=true on RDNA4 it promotes to i6-4r!
     *    - Gemma-4-31B-it (UntestedSafeBf16) stays lossless bf16 even when all rotated ops exist! */
    {
        omni::AutoPolicyContext muse{};
        muse.gpu_arch                 = "gfx1201";
        muse.device_backend           = "aql";
        muse.min_card_vram_bytes      = 32LL * kGiB;
        muse.min_card_free_vram_bytes = 30LL * kGiB;
        muse.model_arch               = "museglimmer";
        muse.model_head_dim           = 128;
        muse.model_gqa                = 16;
        muse.has_kv_i8_ops            = true;
        muse.has_kv_i6r_ops           = true;
        muse.has_kv_i4r_ops           = true;
        muse.has_kv_i64r_ops          = false;
        Config cm;
        REQUIRE_EQ(parse_cli({}, &cm), RAD_OK);
        omni::ResolvedDefaults rdm;
        omni::resolve_auto_defaults(muse, &cm, &rdm, empty_env);
        CHECK_EQ(cm.kv_cache_dtype, std::string("i6r"));
        CHECK_EQ(rdm.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6r);
        CHECK(rdm.model_profile.kv_fallback_reason.find("i6-4r -> i6r") != std::string::npos);

        muse.has_kv_i6r_ops = false;
        Config cm8;
        REQUIRE_EQ(parse_cli({}, &cm8), RAD_OK);
        omni::ResolvedDefaults rdm8;
        omni::resolve_auto_defaults(muse, &cm8, &rdm8, empty_env);
        CHECK_EQ(cm8.kv_cache_dtype, std::string("i8"));
        CHECK_EQ(rdm8.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
        CHECK(rdm8.model_profile.kv_fallback_reason.find("i6-4r -> i8") != std::string::npos);

        muse.has_kv_i6r_ops  = true;
        muse.has_kv_i64r_ops = true;
        Config cm64;
        REQUIRE_EQ(parse_cli({}, &cm64), RAD_OK);
        omni::ResolvedDefaults rdm64;
        omni::resolve_auto_defaults(muse, &cm64, &rdm64, empty_env);
        CHECK_EQ(cm64.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(rdm64.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK(rdm64.model_profile.kv_fallback_reason.empty());

        omni::AutoPolicyContext g4 = muse;
        g4.model_arch     = "gemma4";
        g4.model_head_dim = 256;
        g4.model_gqa      = 2;
        Config cg;
        REQUIRE_EQ(parse_cli({}, &cg), RAD_OK);
        omni::ResolvedDefaults rdg;
        omni::resolve_auto_defaults(g4, &cg, &rdg, empty_env);
        CHECK_EQ(cg.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rdg.model_profile.kv_test_status, omni::KvTestStatus::UntestedSafeBf16);
    }

    /* 5. Exact capability-probe fallback reason propagation into /server_info JSON:
     *    (a) i6r -> i8 fallback carries exact missing op/group detail
     *    (b) tight-VRAM i4r -> i6r fallback is clearly distinguished from i6r -> i8! */
    {
        omni::AutoPolicyContext pfail{};
        pfail.gpu_arch                     = "gfx1201";
        pfail.device_backend               = "aql";
        pfail.n_cards                      = 1;
        pfail.tp                           = 1;
        pfail.min_card_vram_bytes          = 32LL * kGiB;
        pfail.min_card_free_vram_bytes     = 30LL * kGiB;
        pfail.model_arch                   = "qwen35";
        pfail.model_head_dim               = 256;
        pfail.model_gqa                    = 6;
        pfail.static_weight_bytes_per_card = 13LL * kGiB;
        pfail.has_kv_i8_ops                = true;
        pfail.has_kv_i64r_ops              = false;
        pfail.has_kv_i6r_ops               = false;
        pfail.kv_i64r_probe_fail_reason    = "missing op 'kv_store_streamed' (group=kv_full, hd=256, gqa=6, bs=4, kv=i6-4r)";

        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(pfail, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i8"));
        const json j = json::parse(rd.to_json());
        const std::string fb = j.at("model_profile").at("kv_fallback_reason").get<std::string>();
        CHECK(fb.find("i6-4r -> i8") != std::string::npos);
        CHECK(fb.find("kv_store_streamed") != std::string::npos);

        omni::AutoPolicyContext tfail = pfail;
        tfail.min_card_vram_bytes          = 16LL * kGiB;
        tfail.min_card_free_vram_bytes     = 15LL * kGiB;
        tfail.static_weight_bytes_per_card = 12LL * kGiB;
        tfail.has_kv_i64r_ops              = true;
        tfail.kv_i64r_probe_fail_reason.clear();
        tfail.has_kv_i6r_ops               = true;
        tfail.has_kv_i4r_ops               = false;
        tfail.kv_i4r_probe_fail_reason     = "missing op 'attn_paged' (group=kv_full, hd=256, gqa=6, bs=4, q_len=128, kv=i4r)";
        Config c2;
        REQUIRE_EQ(parse_cli({}, &c2), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(tfail, &c2, &rd2, empty_env);
        CHECK_EQ(c2.kv_cache_dtype, std::string("i6-4r"));
        const json j2 = json::parse(rd2.to_json());
        const std::string fb2 = j2.at("model_profile").at("kv_fallback_reason").get<std::string>();
        CHECK(fb2.find("tight-VRAM i4r -> i6-4r") != std::string::npos);
        CHECK(fb2.find("q_len=128") != std::string::npos);
    }
}

TEST(v320_option_a_verified_i64r_auto_defaults) {
    /* User-Approved Option A VerifiedI6_4r Auto-Defaults (OMNI-ONLY — DO NOT UPSTREAM):
     *   - Qwen4-35B-A3B: VerifiedI6_4r (r4d), allow_tight_vram_i4r=true (r4d), fallback i6r -> i8 -> bf16
     *   - Muse Glimmer 1.5 (16 GB & 32 GB): VerifiedI6_4r (r4d), allow_tight_vram_i4r=false (NEVER
     *     drops to i4r on 16 GB!), fallback i8 -> bf16 on uncertified backends (e.g. libbw)
     *   - Gemma-4-31B-it: UntestedSafeBf16 (stays bf16, verified_i64r_backends="none")
     *   - Qwen3.8-27B / Qwen3.8-Flash-Next / generic qwen35 / NemoChonk: untouched! */
    constexpr int64_t kGiB = 1ll << 30;
    const auto empty_env = map_env({});

    /* 1. Qwen4-35B-A3B on RDNA4: roomy -> i6-4r, tight-VRAM -> i4r, missing i4r -> i6-4r,
     *    missing i6-4r -> i6r, uncertified Blackwell/Ada -> i8 (NOT bf16!). */
    {
        omni::AutoPolicyContext q4{};
        q4.gpu_arch                     = "gfx1201";
        q4.device_backend               = "aql";
        q4.n_cards                      = 2;
        q4.tp                           = 2;
        q4.min_card_vram_bytes          = 32LL * kGiB;
        q4.min_card_free_vram_bytes     = 30LL * kGiB;
        q4.host_mem_avail_bytes         = 112LL * kGiB;
        q4.model_arch                   = "qwen4exp";
        q4.model_head_dim               = 256;
        q4.model_gqa                    = 8;
        q4.static_weight_bytes_per_card = 4LL * kGiB;
        q4.expert_weight_bytes_per_card = 8LL * kGiB;
        q4.has_kv_i8_ops                = true;
        q4.has_kv_i6r_ops               = true;
        q4.has_kv_i64r_ops              = true;
        q4.has_kv_i4r_ops               = true;
        q4.container_kind               = "omni";

        /* 1a. Roomy 32 GB RDNA4 -> i6-4r */
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(q4, &c, &rd, empty_env);
        CHECK_EQ(rd.model_profile.profile_id, std::string("qwen4-35b-a3b"));
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK_EQ(rd.model_profile.verified_i64r_backends, std::string("r4d,bw,bw_ada"));
        CHECK_EQ(rd.model_profile.verified_i6r_backends, std::string("r4d,bw,bw_ada"));
        CHECK_EQ(rd.model_profile.verified_i4r_backends, std::string("r4d,bw,bw_ada"));
        CHECK(rd.model_profile.kv_fallback_reason.empty());
        const json j = json::parse(rd.to_json());
        const json& mp = j.at("model_profile");
        CHECK_EQ(mp.at("kv_test_status").get<std::string>(), std::string("verified-i6-4r"));
        CHECK_EQ(mp.at("kv_cache_dtype").get<std::string>(), std::string("i6-4r"));
        CHECK_EQ(mp.at("verified_i64r_backends").get<std::string>(), std::string("r4d,bw,bw_ada"));
        CHECK_EQ(mp.at("verified_i6r_backends").get<std::string>(), std::string("r4d,bw,bw_ada"));
        CHECK_EQ(mp.at("verified_i4r_backends").get<std::string>(), std::string("r4d,bw,bw_ada"));

        /* 1b. Tight-VRAM 32 GB tp=1 (< 6 GiB post-weight headroom) -> i4r */
        auto q4_tight = q4;
        q4_tight.n_cards = 1;
        q4_tight.tp = 1;
        q4_tight.static_weight_bytes_per_card = 6LL * kGiB;
        q4_tight.expert_weight_bytes_per_card = 20LL * kGiB; /* 4 GiB headroom < 6 GiB */
        Config ct;
        REQUIRE_EQ(parse_cli({}, &ct), RAD_OK);
        omni::ResolvedDefaults rdt;
        omni::resolve_auto_defaults(q4_tight, &ct, &rdt, empty_env);
        CHECK_EQ(ct.kv_cache_dtype, std::string("i4r"));
        CHECK_EQ(rdt.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI4rTight);

        /* 1c. Tight-VRAM when i4r ops missing -> falls back to i6-4r with explicit reason */
        auto q4_noi4r = q4_tight;
        q4_noi4r.has_kv_i4r_ops = false;
        q4_noi4r.kv_i4r_probe_fail_reason = "missing op 'attn_paged' (kv=i4r)";
        Config c_noi4r;
        REQUIRE_EQ(parse_cli({}, &c_noi4r), RAD_OK);
        omni::ResolvedDefaults rd_noi4r;
        omni::resolve_auto_defaults(q4_noi4r, &c_noi4r, &rd_noi4r, empty_env);
        CHECK_EQ(c_noi4r.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(rd_noi4r.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK(rd_noi4r.model_profile.kv_fallback_reason.find("tight-VRAM i4r -> i6-4r") != std::string::npos);

        /* 1d. Missing i6-4r ops on RDNA4 -> falls back cleanly to i6r */
        auto q4_noi64r = q4;
        q4_noi64r.has_kv_i64r_ops = false;
        q4_noi64r.kv_i64r_probe_fail_reason = "missing op 'kv_store' (kv=i6-4r)";
        Config c_noi64r;
        REQUIRE_EQ(parse_cli({}, &c_noi64r), RAD_OK);
        omni::ResolvedDefaults rd_noi64r;
        omni::resolve_auto_defaults(q4_noi64r, &c_noi64r, &rd_noi64r, empty_env);
        CHECK_EQ(c_noi64r.kv_cache_dtype, std::string("i6r"));
        CHECK_EQ(rd_noi64r.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6r);
        CHECK(rd_noi64r.model_profile.kv_fallback_reason.find("i6-4r -> i6r") != std::string::npos);

        /* 1e. Certified NVIDIA libbw (sm_120 & sm_89) -> roomy promotes to i6-4r, tight to i4r;
         *     uncertified backend (sm_90) -> conservative fallback to i8 (NOT bf16!). */
        for (const char* nv_arch : { "sm_120", "sm_89" }) {
            auto q4_nv = q4;
            q4_nv.gpu_arch = nv_arch;
            q4_nv.device_backend = "cuda";
            Config cnv;
            REQUIRE_EQ(parse_cli({}, &cnv), RAD_OK);
            omni::ResolvedDefaults rdnv;
            omni::resolve_auto_defaults(q4_nv, &cnv, &rdnv, empty_env);
            CHECK_EQ(cnv.kv_cache_dtype, std::string("i6-4r"));
            CHECK_EQ(rdnv.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
            CHECK(rdnv.model_profile.kv_fallback_reason.empty());
        }
        {
            auto q4_unc = q4;
            q4_unc.gpu_arch = "sm_90";
            q4_unc.device_backend = "cuda";
            Config cunc;
            REQUIRE_EQ(parse_cli({}, &cunc), RAD_OK);
            omni::ResolvedDefaults rdunc;
            omni::resolve_auto_defaults(q4_unc, &cunc, &rdunc, empty_env);
            CHECK_EQ(cunc.kv_cache_dtype, std::string("i8"));
            CHECK_EQ(rdunc.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
            CHECK(rdunc.model_profile.kv_fallback_reason.find("i6-4r -> i8") != std::string::npos);
        }
    }

    /* 2. Muse Glimmer 1.5 (museglimmer & museglimmer_ktq):
     *    - RDNA4 32 GB AND tight 16 GB -> STAYS on i6-4r (allow_tight_vram_i4r=false; NEVER drops to i4r!)
     *    - NVIDIA libbw (sm_120 & sm_89) -> certified i6r via i6-4r -> i6r fallback (NEVER i4r!)
     *    - Uncertified backend (sm_90) -> falls back to i8 (NOT bf16!) */
    for (const char* march : { "museglimmer", "museglimmer_ktq" }) {
        omni::AutoPolicyContext m16{};
        m16.gpu_arch                     = "gfx1201";
        m16.device_backend               = "aql";
        m16.n_cards                      = 1;
        m16.tp                           = 1;
        m16.min_card_vram_bytes          = 16LL * kGiB;
        m16.min_card_free_vram_bytes     = 15LL * kGiB;
        m16.host_mem_avail_bytes         = 64LL * kGiB;
        m16.model_arch                   = march;
        m16.model_head_dim               = 128;
        m16.model_gqa                    = 16;
        m16.static_weight_bytes_per_card = 12LL * kGiB; /* 3 GiB headroom < 6 GiB -> STILL i6-4r! */
        m16.has_kv_i8_ops                = true;
        m16.has_kv_i6r_ops               = true;
        m16.has_kv_i64r_ops              = true;
        m16.has_kv_i4r_ops               = true;
        m16.container_kind               = "omni";

        Config c16;
        REQUIRE_EQ(parse_cli({}, &c16), RAD_OK);
        omni::ResolvedDefaults rd16;
        omni::resolve_auto_defaults(m16, &c16, &rd16, empty_env);
        CHECK_EQ(rd16.model_profile.profile_id, std::string("museglimmer-1.5"));
        CHECK_EQ(c16.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(rd16.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK_EQ(rd16.model_profile.verified_i64r_backends, std::string("r4d"));
        CHECK_EQ(rd16.model_profile.verified_i6r_backends, std::string("r4d,bw,bw_ada"));
        CHECK_EQ(rd16.model_profile.verified_i4r_backends, std::string("none"));
        CHECK(rd16.model_profile.kv_fallback_reason.empty());

        auto m32 = m16;
        m32.min_card_vram_bytes      = 32LL * kGiB;
        m32.min_card_free_vram_bytes = 30LL * kGiB;
        Config c32;
        REQUIRE_EQ(parse_cli({}, &c32), RAD_OK);
        omni::ResolvedDefaults rd32;
        omni::resolve_auto_defaults(m32, &c32, &rd32, empty_env);
        CHECK_EQ(c32.kv_cache_dtype, std::string("i6-4r"));
        CHECK_EQ(rd32.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);

        /* NVIDIA libbw (sm_120 & sm_89): i6r certified (i6-4r held pending post-fix re-check) ->
         * automatically selects i6r via i6-4r -> i6r fallback, NEVER i4r! */
        for (const char* nv_arch : { "sm_120", "sm_89" }) {
            auto mnv = m16;
            mnv.gpu_arch = nv_arch;
            mnv.device_backend = "cuda";
            Config cnv;
            REQUIRE_EQ(parse_cli({}, &cnv), RAD_OK);
            omni::ResolvedDefaults rdnv;
            omni::resolve_auto_defaults(mnv, &cnv, &rdnv, empty_env);
            CHECK_EQ(cnv.kv_cache_dtype, std::string("i6r"));
            CHECK_EQ(rdnv.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6r);
            CHECK(rdnv.model_profile.kv_fallback_reason.find("i6-4r -> i6r") != std::string::npos);
        }
        /* Uncertified backend (sm_90) -> falls back to i8 (NOT bf16!) */
        {
            auto munc = m16;
            munc.gpu_arch = "sm_90";
            munc.device_backend = "cuda";
            Config cunc;
            REQUIRE_EQ(parse_cli({}, &cunc), RAD_OK);
            omni::ResolvedDefaults rdunc;
            omni::resolve_auto_defaults(munc, &cunc, &rdunc, empty_env);
            CHECK_EQ(cunc.kv_cache_dtype, std::string("i8"));
            CHECK_EQ(rdunc.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI8);
            CHECK(rdunc.model_profile.kv_fallback_reason.find("i6-4r -> i8") != std::string::npos);
        }

        /* Explicit overrides, --no-omni-defaults, --deterministic, KLD, calib, cvec-capture */
        for (const char* dt : { "bf16", "i8", "i6r", "i6-4r", "i64r", "i4r" }) {
            Config co;
            REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", dt }, &co), RAD_OK);
            omni::ResolvedDefaults rdo;
            omni::resolve_auto_defaults(m16, &co, &rdo, empty_env);
            const std::string want = (std::string(dt) == "i64r") ? "i6-4r" : std::string(dt);
            CHECK_EQ(co.kv_cache_dtype, want);
        }
        {
            Config c_off, c_det, c_kld, c_cal, c_cap;
            REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
            REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
            REQUIRE_EQ(parse_cli({ "--kld-record", "/tmp/ref", "--kld-corpus", "/tmp/c.jsonl" }, &c_kld), RAD_OK);
            REQUIRE_EQ(parse_cli({ "--calib-corpus", "/tmp/c.jsonl", "--calib-dir", "/tmp/d" }, &c_cal), RAD_OK);
            REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
            omni::ResolvedDefaults r1, r2, r3, r4, r5;
            omni::resolve_auto_defaults(m16, &c_off, &r1, empty_env);
            omni::resolve_auto_defaults(m16, &c_det, &r2, empty_env);
            omni::resolve_auto_defaults(m16, &c_kld, &r3, empty_env);
            omni::resolve_auto_defaults(m16, &c_cal, &r4, empty_env);
            omni::resolve_auto_defaults(m16, &c_cap, &r5, map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
            CHECK_EQ(c_off.kv_cache_dtype, std::string("bf16"));
            CHECK_EQ(c_det.kv_cache_dtype, std::string("bf16"));
            CHECK_EQ(c_kld.kv_cache_dtype, std::string("bf16"));
            CHECK_EQ(c_cal.kv_cache_dtype, std::string("bf16"));
            CHECK_EQ(c_cap.kv_cache_dtype, std::string("bf16"));
        }
    }

    /* 3. Gemma-4-31B-it stays UntestedSafeBf16 (opt-in only), and Qwen3.8-27B / Flash-Next /
     *    NemoChonk keep their existing verified defaults untouched! */
    {
        omni::AutoPolicyContext g4{};
        g4.gpu_arch                 = "gfx1201";
        g4.device_backend           = "aql";
        g4.min_card_vram_bytes      = 32LL * kGiB;
        g4.min_card_free_vram_bytes = 30LL * kGiB;
        g4.model_arch               = "gemma4";
        g4.model_head_dim           = 256;
        g4.model_gqa                = 2;
        g4.has_kv_i8_ops            = true;
        g4.has_kv_i6r_ops           = true;
        g4.has_kv_i64r_ops          = true;
        g4.has_kv_i4r_ops           = true;
        Config cg;
        REQUIRE_EQ(parse_cli({}, &cg), RAD_OK);
        omni::ResolvedDefaults rdg;
        omni::resolve_auto_defaults(g4, &cg, &rdg, empty_env);
        CHECK_EQ(cg.kv_cache_dtype, std::string("bf16"));
        CHECK_EQ(rdg.model_profile.kv_test_status, omni::KvTestStatus::UntestedSafeBf16);
        CHECK_EQ(rdg.model_profile.verified_i64r_backends, std::string("none"));

        /* Qwen3.8-27B promotes to VerifiedI6_4r across RDNA4 + Blackwell + Ada! */
        for (const char* arch : { "gfx1201", "sm_120", "sm_89" }) {
            auto q27 = g4;
            q27.gpu_arch       = arch;
            q27.device_backend = (arch[0] == 'g') ? "aql" : "cuda";
            q27.model_arch     = "qwen35";
            q27.model_head_dim = 256;
            q27.model_gqa      = 6;
            Config c27;
            REQUIRE_EQ(parse_cli({}, &c27), RAD_OK);
            omni::ResolvedDefaults rd27;
            omni::resolve_auto_defaults(q27, &c27, &rd27, empty_env);
            CHECK_EQ(c27.kv_cache_dtype, std::string("i6-4r"));
            CHECK_EQ(rd27.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
            CHECK_EQ(rd27.model_profile.verified_i64r_backends, std::string("r4d,bw,bw_ada"));
            CHECK(rd27.model_profile.kv_fallback_reason.empty());
        }

        /* Qwen3.8-Flash-Next stays i6r on 32 GB RDNA4 even when has_kv_i64r_ops=true. */
        auto qfn = g4;
        qfn.model_arch     = "qwen4exp";
        qfn.model_head_dim = 256;
        qfn.model_gqa      = 12;
        Config cfn;
        REQUIRE_EQ(parse_cli({}, &cfn), RAD_OK);
        omni::ResolvedDefaults rdfn;
        omni::resolve_auto_defaults(qfn, &cfn, &rdfn, empty_env);
        CHECK_EQ(cfn.kv_cache_dtype, std::string("i6r"));
        CHECK_EQ(rdfn.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6r);

        /* NemoChonk stays VerifiedFp8 untouched across both canonical arches even when has_kv_i64r_ops=true. */
        for (const char* nc_arch : { "mistrallarge5", "nemochonk_ktq" }) {
            auto nc = g4;
            nc.model_arch      = nc_arch;
            nc.model_head_dim  = 128;
            nc.model_gqa       = 8;
            nc.probe.kv_fp8_ok = 1;
            Config cnc;
            REQUIRE_EQ(parse_cli({}, &cnc), RAD_OK);
            omni::ResolvedDefaults rdnc;
            omni::resolve_auto_defaults(nc, &cnc, &rdnc, empty_env);
            CHECK_EQ(cnc.kv_cache_dtype, std::string("fp8"));
            CHECK_EQ(rdnc.model_profile.kv_test_status, omni::KvTestStatus::VerifiedFp8);
        }

        /* Helper for Option A regression cases below (all KV ops enabled by default). */
        auto make_ctx = [&](const char* arch_gpu, const char* dev_be, const char* model_arch,
                            int64_t hd, int64_t gqa, int64_t vram_b, int64_t static_w_b) {
            omni::AutoPolicyContext c{};
            c.gpu_arch                     = arch_gpu;
            c.device_backend               = dev_be;
            c.n_cards                      = 1;
            c.tp                           = 1;
            c.min_card_vram_bytes          = vram_b;
            c.min_card_free_vram_bytes     = vram_b - (1LL * kGiB);
            c.host_mem_avail_bytes         = 64LL * kGiB;
            c.model_arch                   = model_arch;
            c.model_head_dim               = hd;
            c.model_gqa                    = gqa;
            c.static_weight_bytes_per_card = static_w_b;
            c.has_kv_i8_ops                = true;
            c.has_kv_i6r_ops               = true;
            c.has_kv_i64r_ops              = true;
            c.has_kv_i4r_ops               = true;
            c.container_kind               = "omni";
            return c;
        };

        /* NVIDIA Ada sm_89 reports active_backend="bw_ada" (never "none") and promotes to certified
         * i6r via i6-4r -> i6r fallback (until NVIDIA i6-4r re-certification completes)! */
        auto ada = make_ctx("sm_89", "cuda", "museglimmer", 128, 16, 24LL * kGiB, 10LL * kGiB);
        Config cada;
        REQUIRE_EQ(parse_cli({}, &cada), RAD_OK);
        omni::ResolvedDefaults rdada;
        omni::resolve_auto_defaults(ada, &cada, &rdada, empty_env);
        CHECK_EQ(cada.kv_cache_dtype, std::string("i6r"));
        CHECK_EQ(rdada.model_profile.active_backend, std::string("bw_ada"));
        CHECK_EQ(rdada.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6r);
        CHECK(rdada.model_profile.kv_fallback_reason.find("bw_ada") != std::string::npos);
        CHECK(rdada.model_profile.kv_fallback_reason.find("i6-4r -> i6r") != std::string::npos);

        /* Explicit --kv-cache-dtype i6-4r on uncertified libbw, --no-omni-defaults, and
         * --deterministic MUST clear kv_fallback_reason (no contradictory fallback message)! */
        auto bw_ctx = make_ctx("sm_120", "cuda", "museglimmer", 128, 16, 32LL * kGiB, 10LL * kGiB);
        {
            Config c_exp;
            REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i6-4r" }, &c_exp), RAD_OK);
            omni::ResolvedDefaults rd_exp;
            omni::resolve_auto_defaults(bw_ctx, &c_exp, &rd_exp, empty_env);
            CHECK_EQ(c_exp.kv_cache_dtype, std::string("i6-4r"));
            CHECK(rd_exp.model_profile.kv_fallback_reason.empty());
        }
        {
            Config c_off;
            REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c_off), RAD_OK);
            omni::ResolvedDefaults rd_off;
            omni::resolve_auto_defaults(bw_ctx, &c_off, &rd_off, empty_env);
            CHECK_EQ(c_off.kv_cache_dtype, std::string("bf16"));
            CHECK(rd_off.model_profile.kv_fallback_reason.empty());
        }
        {
            Config c_det;
            REQUIRE_EQ(parse_cli({ "--deterministic" }, &c_det), RAD_OK);
            omni::ResolvedDefaults rd_det;
            omni::resolve_auto_defaults(bw_ctx, &c_det, &rd_det, empty_env);
            CHECK_EQ(c_det.kv_cache_dtype, std::string("bf16"));
            CHECK(rd_det.model_profile.kv_fallback_reason.empty());
        }

        /* i6-4r -> bf16 fallback when backend lacks i8 AND rotated ops resets kv_test_status
         * to UntestedSafeBf16 so /server_info never pairs verified-i6-4r with bf16! */
        {
            auto no_ops = make_ctx("gfx1201", "aql", "museglimmer", 128, 16, 32LL * kGiB, 10LL * kGiB);
            no_ops.has_kv_i64r_ops = false;
            no_ops.has_kv_i6r_ops  = false;
            no_ops.has_kv_i4r_ops  = false;
            no_ops.has_kv_i8_ops   = false;
            Config c_fb;
            REQUIRE_EQ(parse_cli({}, &c_fb), RAD_OK);
            omni::ResolvedDefaults rd_fb;
            omni::resolve_auto_defaults(no_ops, &c_fb, &rd_fb, empty_env);
            CHECK_EQ(c_fb.kv_cache_dtype, std::string("bf16"));
            CHECK_EQ(rd_fb.model_profile.kv_test_status, omni::KvTestStatus::UntestedSafeBf16);
            CHECK(rd_fb.model_profile.kv_fallback_reason.find("i6-4r -> bf16") != std::string::npos);
            /* Must NEVER advise --kv-cache-dtype i8 on a verified-profile fallback / no-i8 backend! */
            CHECK(!omni::evaluate_kv_vram_advisory(c_fb, 8192, 131072, &rd_fb));
        }

        /* Double-resolve idempotency & mode-switch rollback (i6-4r -> deterministic bf16 -> i6-4r)! */
        {
            auto r4d_q4 = make_ctx("gfx1201", "aql", "qwen4exp", 256, 8, 32LL * kGiB, 22LL * kGiB);
            Config c_idem;
            REQUIRE_EQ(parse_cli({}, &c_idem), RAD_OK);
            omni::ResolvedDefaults r1, r2, r3, r4;
            omni::resolve_auto_defaults(r4d_q4, &c_idem, &r1, empty_env);
            CHECK_EQ(c_idem.kv_cache_dtype, std::string("i6-4r"));
            omni::resolve_auto_defaults(r4d_q4, &c_idem, &r2, empty_env);
            CHECK_EQ(c_idem.kv_cache_dtype, std::string("i6-4r"));
            CHECK_EQ(r1.entries.size(), r2.entries.size());
            c_idem.deterministic = true;
            omni::resolve_auto_defaults(r4d_q4, &c_idem, &r3, empty_env);
            CHECK_EQ(c_idem.kv_cache_dtype, std::string("bf16"));
            CHECK(r3.model_profile.kv_fallback_reason.empty());
            c_idem.deterministic = false;
            omni::resolve_auto_defaults(r4d_q4, &c_idem, &r4, empty_env);
            CHECK_EQ(c_idem.kv_cache_dtype, std::string("i6-4r"));
        }

        /* Token fallback with unknown arch MUST NEVER match VerifiedI6_4r! */
        CHECK(omni::match_model_profile("unknown", "Muse-Glimmer-1.5") == nullptr);
        CHECK(omni::match_model_profile("", "Qwen/Qwen4-35B-A3B") == nullptr);
    }
}

TEST(v330_think_loop_guard_omni_defaults_and_server_info) {
    const omni::EnvLookup empty_env = [](const char*) -> const char* { return nullptr; };
    omni::AutoPolicyContext ctx = make_qwen4_df2_ctx();

    /* 1. Default omni-defaults ON -> think-loop-breaker=on [default-on],
     *    think-safety-net=on [default-on], think-soft-ceiling=0 [base-default]. */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(c.think_loop_breaker);
        CHECK(c.think_safety_net);
        CHECK_EQ(c.think_soft_ceiling, 0);

        const auto* e_lb = rd.find("think-loop-breaker");
        const auto* e_sn = rd.find("think-safety-net");
        const auto* e_sc = rd.find("think-soft-ceiling");
        REQUIRE(e_lb != nullptr && e_sn != nullptr && e_sc != nullptr);
        CHECK_EQ(e_lb->value, std::string("on"));
        CHECK_EQ(e_lb->source, omni::DefaultSource::DefaultOn);
        CHECK_EQ(e_sn->value, std::string("on"));
        CHECK_EQ(e_sn->source, omni::DefaultSource::DefaultOn);
        CHECK_EQ(e_sc->value, std::string("0"));
        CHECK_EQ(e_sc->source, omni::DefaultSource::BaseDefault);

        /* Verify /server_info["resolved_defaults"] JSON contains all 3 keys cleanly. */
        const json rj = json::parse(rd.to_json());
        REQUIRE(rj.contains("settings") && rj["settings"].is_object());
        const json& st = rj["settings"];
        REQUIRE(st.contains("think-loop-breaker"));
        REQUIRE(st.contains("think-safety-net"));
        REQUIRE(st.contains("think-soft-ceiling"));
        CHECK_EQ(st["think-loop-breaker"].value("value", ""),  std::string("on"));
        CHECK_EQ(st["think-loop-breaker"].value("source", ""), std::string("default-on"));
        CHECK_EQ(st["think-safety-net"].value("value", ""),    std::string("on"));
        CHECK_EQ(st["think-safety-net"].value("source", ""),   std::string("default-on"));
        CHECK_EQ(st["think-soft-ceiling"].value("value", ""),  std::string("0"));
        CHECK_EQ(st["think-soft-ceiling"].value("source", ""), std::string("base-default"));
    }

    /* 2. --no-omni-defaults disables both think-loop-breaker and think-safety-net. */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(!c.think_loop_breaker);
        CHECK(!c.think_safety_net);
        CHECK(!omni::think_loop_breaker_effective(c));
        CHECK(!omni::think_safety_net_effective(c));
        CHECK_EQ(rd.find("think-loop-breaker")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("think-safety-net")->source,   omni::DefaultSource::OptOut);
    }

    /* 3. --deterministic, --kld-ref, --calib, and RADIANCE_CVEC_CAPTURE_FILE disable defaults. */
    {
        Config cd;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &cd), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &cd, &rd, empty_env);
        CHECK(!cd.think_loop_breaker);
        CHECK(!cd.think_safety_net);
        CHECK_EQ(rd.find("think-loop-breaker")->source, omni::DefaultSource::BaseDefault);
        CHECK_EQ(rd.find("think-safety-net")->source,   omni::DefaultSource::BaseDefault);

        Config cc;
        REQUIRE_EQ(parse_cli({}, &cc), RAD_OK);
        omni::ResolvedDefaults rcap;
        const omni::EnvLookup cap_env = [](const char* k) -> const char* {
            return (std::strcmp(k, "RADIANCE_CVEC_CAPTURE_FILE") == 0) ? "/tmp/cap.bin" : nullptr;
        };
        omni::resolve_auto_defaults(ctx, &cc, &rcap, cap_env);
        CHECK(!cc.think_loop_breaker);
        CHECK(!cc.think_safety_net);
        CHECK_EQ(rcap.find("think-loop-breaker")->source, omni::DefaultSource::BaseDefault);
    }

    /* 4. Explicit CLI overrides win cleanly (including opt-out under omni-defaults AND opt-in
     *    under --no-omni-defaults + opt-in --think-soft-ceiling 10240). */
    {
        Config c_off;
        REQUIRE_EQ(parse_cli({ "--think-loop-breaker", "off", "--think-safety-net", "off",
                               "--think-soft-ceiling", "10240" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c_off, &rd, empty_env);
        CHECK(!c_off.think_loop_breaker);
        CHECK(!c_off.think_safety_net);
        CHECK_EQ(c_off.think_soft_ceiling, 10240);
        CHECK_EQ(rd.find("think-loop-breaker")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("think-safety-net")->source,   omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("think-soft-ceiling")->value,  std::string("10240"));
        CHECK_EQ(rd.find("think-soft-ceiling")->source, omni::DefaultSource::UserOverride);

        Config c_ov;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults", "--think-loop-breaker", "on",
                               "--think-safety-net", "on" }, &c_ov), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ctx, &c_ov, &rd2, empty_env);
        CHECK(c_ov.think_loop_breaker);
        CHECK(c_ov.think_safety_net);
        CHECK_EQ(rd2.find("think-loop-breaker")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd2.find("think-safety-net")->source,   omni::DefaultSource::UserOverride);
    }

    /* 5. /server_info["loop_breaker"] exposes open_tokens, close_tokens, starts_open under RAD_OMNI_ONLY. */
    {
        StubSched sched;
        StubTok tok;
        server::Deps d;
        d.sched = &sched;
        d.tok   = &tok;
        d.loop_breaker_stats = []() {
            server::LoopBreakerCounters lb{};
            lb.think_loop_breaker_on    = true;
            lb.think_safety_net_on      = true;
            lb.think_guard_open_tokens  = { 248068 };
            lb.think_guard_close_tokens = { 248069 };
            lb.think_guard_starts_open  = false;
            return lb;
        };
        server::ServerOptions o;
        o.model_id = "qwen4";
        server::Server srv(d, o);
        const server::HttpResponse resp = srv.router().call("GET", "/server_info");
        REQUIRE_EQ(resp.status, 200);
        const json body = json::parse(resp.body);
        REQUIRE(body.contains("loop_breaker") && body["loop_breaker"].is_object());
        const json& lbj = body["loop_breaker"];
        REQUIRE(lbj.contains("open_tokens") && lbj["open_tokens"].is_array());
        REQUIRE(lbj.contains("close_tokens") && lbj["close_tokens"].is_array());
        REQUIRE(lbj.contains("starts_open") && lbj["starts_open"].is_boolean());
        CHECK_EQ(lbj["open_tokens"].size(), 1u);
        CHECK_EQ(lbj["open_tokens"][0].get<int32_t>(), 248068);
        CHECK_EQ(lbj["close_tokens"].size(), 1u);
        CHECK_EQ(lbj["close_tokens"][0].get<int32_t>(), 248069);
        CHECK(!lbj["starts_open"].get<bool>());
    }
}

TEST(v330_headroom_gated_vision_placement_and_multiagent_patches_guardrail) {
    constexpr int64_t kMiB = 1ll << 20;
    constexpr int64_t kGiB = 1ll << 30;
    const auto empty_env = map_env({});

    /* 1. Muse-Glimmer-1.5-30B (3.24 GiB ViT):
     *    - 32 GB TP=1 & TP=2 have ample headroom above KV floor + 1.5 GiB margin -> vram + 4096 patches.
     *    - 16 GB (--gpu-memory-mib 15360) cannot fit ViT + KV floor + margin -> ram + 2048 patches. */
    {
        omni::AutoPolicyContext muse32{};
        muse32.gpu_arch                     = "gfx1201";
        muse32.device_backend               = "aql";
        muse32.n_cards                      = 1;
        muse32.tp                           = 1;
        muse32.min_card_vram_bytes          = 32LL * kGiB;
        muse32.min_card_free_vram_bytes     = (int64_t)(31.86 * kGiB);
        muse32.host_mem_avail_bytes         = 128LL * kGiB;
        muse32.host_mem_usable_bytes        = 120LL * kGiB;
        muse32.model_arch                   = "museglimmer";
        muse32.model_n_ctx_train            = 262144;
        muse32.static_weight_bytes_per_card = (int64_t)(22.24 * kGiB); /* 19.0 trunk + 3.24 ViT */
        muse32.vision_tower_bytes_per_card  = (int64_t)(3.24 * kGiB);
        muse32.vision_tower_present         = 1;
        muse32.kv_bytes_per_tok_bf16        = 13312;
        muse32.has_kv_i8_ops                = true;
        muse32.has_kv_i6r_ops               = true;
        muse32.has_kv_i64r_ops              = true;
        muse32.container_kind               = "omni";
        muse32.probe.enc_merge              = 4;

        Config c32;
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "auto" }, &c32), RAD_OK);
        omni::ResolvedDefaults rd32;
        omni::resolve_auto_defaults(muse32, &c32, &rd32, empty_env);
        /* Preserves TablePlacement::Auto (Engine resolves Auto -> Vram) for idempotency & provenance. */
        CHECK_EQ(c32.tower_placement, TablePlacement::Auto);
        CHECK_EQ(c32.max_seqs, 8);
        CHECK_EQ(c32.mm_max_patches, 4096);
        REQUIRE(rd32.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd32.find("vision-tower-placement")->value, std::string("vram"));
        CHECK_EQ(rd32.find("vision-tower-placement")->source, omni::DefaultSource::AutoHw);
        REQUIRE(rd32.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd32.find("mm-max-patches")->value, std::string("4096"));
        CHECK_EQ(rd32.find("mm-max-patches")->source, omni::DefaultSource::AutoHw);

        /* P1-3 double-resolve idempotency: roomy -> roomy keeps entry & AutoHw source. */
        omni::ResolvedDefaults rd32_2;
        omni::resolve_auto_defaults(muse32, &c32, &rd32_2, empty_env);
        CHECK_EQ(c32.tower_placement, TablePlacement::Auto);
        REQUIRE(rd32_2.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd32_2.find("vision-tower-placement")->value, std::string("vram"));
        CHECK_EQ(rd32_2.find("vision-tower-placement")->source, omni::DefaultSource::AutoHw);

        /* Explicit --mm-max-patches 16384 opts out cleanly on 32 GB multi-agent! */
        Config c32_optout;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "16384" }, &c32_optout), RAD_OK);
        omni::ResolvedDefaults rd32_optout;
        omni::resolve_auto_defaults(muse32, &c32_optout, &rd32_optout, empty_env);
        CHECK_EQ(c32_optout.mm_max_patches, 16384);
        REQUIRE(rd32_optout.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd32_optout.find("mm-max-patches")->source, omni::DefaultSource::OptOut);

        /* Explicit --max-num-seqs 2 (< 4) on roomy 32 GB leaves unset mm-max-patches at stock (-1). */
        Config c32_lowc;
        REQUIRE_EQ(parse_cli({ "--max-num-seqs", "2" }, &c32_lowc), RAD_OK);
        omni::ResolvedDefaults rd32_lowc;
        omni::resolve_auto_defaults(muse32, &c32_lowc, &rd32_lowc, empty_env);
        CHECK_EQ(c32_lowc.mm_max_patches, -1);
        CHECK(rd32_lowc.find("mm-max-patches") == nullptr);

        /* Muse 16 GB (--gpu-memory-mib 15360): auto resolves to ram + 2048 patches (0 OOM). */
        omni::AutoPolicyContext muse16 = muse32;
        muse16.min_card_free_vram_bytes     = 15360LL * kMiB;
        muse16.static_weight_bytes_per_card = (int64_t)(13.45 * kGiB); /* 11.8 trunk + 1.65 ViT */
        muse16.vision_tower_bytes_per_card  = 1690LL * kMiB;
        Config c16;
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "auto" }, &c16), RAD_OK);
        omni::ResolvedDefaults rd16;
        omni::resolve_auto_defaults(muse16, &c16, &rd16, empty_env);
        CHECK_EQ(c16.tower_placement, TablePlacement::Ram);
        CHECK_EQ(c16.mm_max_patches, 2048);
        CHECK_EQ(c16.max_seqs, 2);

        /* P1-3 double-resolve idempotency: tight -> roomy transitions Ram -> Auto (vram) cleanly. */
        omni::ResolvedDefaults rd16_to_32;
        omni::resolve_auto_defaults(muse32, &c16, &rd16_to_32, empty_env);
        CHECK_EQ(c16.tower_placement, TablePlacement::Auto);
        REQUIRE(rd16_to_32.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd16_to_32.find("vision-tower-placement")->value, std::string("vram"));
        CHECK_EQ(rd16_to_32.find("vision-tower-placement")->source, omni::DefaultSource::AutoHw);

        /* Deterministic / --no-omni-defaults / text-only models keep stock vram and -1 patches;
         * explicit --vision-tower-placement auto preserves TablePlacement::Auto across re-resolves
         * (never misclassified as explicit --vision-tower-placement vram!). */
        Config c16_off, c16_det;
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "auto", "--no-omni-defaults" }, &c16_off), RAD_OK);
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "auto", "--deterministic" }, &c16_det), RAD_OK);
        omni::ResolvedDefaults rd16_off, rd16_det, rd16_off2, rd16_det2;
        omni::resolve_auto_defaults(muse16, &c16_off, &rd16_off, empty_env);
        omni::resolve_auto_defaults(muse16, &c16_det, &rd16_det, empty_env);
        CHECK_EQ(c16_off.tower_placement, TablePlacement::Auto);
        CHECK_EQ(c16_off.mm_max_patches, -1);
        CHECK_EQ(c16_det.tower_placement, TablePlacement::Auto);
        CHECK_EQ(c16_det.mm_max_patches, -1);
        REQUIRE(rd16_off.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd16_off.find("vision-tower-placement")->source, omni::DefaultSource::OptOut);
        REQUIRE(rd16_det.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd16_det.find("vision-tower-placement")->source, omni::DefaultSource::BaseDefault);
        /* Second resolve must NOT flip source to UserOverride! */
        omni::resolve_auto_defaults(muse16, &c16_off, &rd16_off2, empty_env);
        omni::resolve_auto_defaults(muse16, &c16_det, &rd16_det2, empty_env);
        REQUIRE(rd16_off2.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd16_off2.find("vision-tower-placement")->source, omni::DefaultSource::OptOut);
        REQUIRE(rd16_det2.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd16_det2.find("vision-tower-placement")->source, omni::DefaultSource::BaseDefault);

        /* P1-4: Unset flags under --no-omni-defaults / --deterministic must NOT emit false
         * OptOut/BaseDefault entries from uncapped stock max_seqs == 256! */
        Config c32_off, c32_det;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c32_off), RAD_OK);
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c32_det), RAD_OK);
        omni::ResolvedDefaults rd32_off, rd32_det;
        omni::resolve_auto_defaults(muse32, &c32_off, &rd32_off, empty_env);
        omni::resolve_auto_defaults(muse32, &c32_det, &rd32_det, empty_env);
        CHECK(rd32_off.find("vision-tower-placement") == nullptr);
        CHECK(rd32_det.find("vision-tower-placement") == nullptr);

        /* Roomy 16 GB card (small 4 GiB model -> max_seqs tier cap = 2 < 4) under
         * --no-omni-defaults must NOT emit a false mm-max-patches OptOut! */
        omni::AutoPolicyContext roomy16 = muse16;
        roomy16.static_weight_bytes_per_card = 4LL * kGiB;
        roomy16.vision_tower_bytes_per_card  = 512LL * kMiB;
        Config cr16_off;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &cr16_off), RAD_OK);
        omni::ResolvedDefaults rdr16_off;
        omni::resolve_auto_defaults(roomy16, &cr16_off, &rdr16_off, empty_env);
        CHECK(rdr16_off.find("mm-max-patches") == nullptr);
        CHECK(rdr16_off.find("vision-tower-placement") == nullptr);

        /* P1-5 & sharded-tower host pin accounting on TP=2:
         * 8 GiB usable RAM with 3.24 GiB tower + 4 GiB cushion:
         *   - Replicated tower (sharded=0): needs 1 * 3.24 + 4 = 7.24 GiB <= 8 GiB -> ram!
         *   - Sharded tower (sharded=3.24): needs 2 * 3.24 + 4 = 10.48 GiB > 8 GiB -> vram! */
        omni::AutoPolicyContext tp2_tight = muse16;
        tp2_tight.tp                          = 2;
        tp2_tight.n_cards                     = 2;
        tp2_tight.vision_tower_bytes_per_card = (int64_t)(3.24 * kGiB);
        tp2_tight.host_mem_avail_bytes        = 12LL * kGiB;
        tp2_tight.host_mem_usable_bytes       = 8LL * kGiB;
        Config c_tp2_rep, c_tp2_sh;
        REQUIRE_EQ(parse_cli({}, &c_tp2_rep), RAD_OK);
        REQUIRE_EQ(parse_cli({}, &c_tp2_sh), RAD_OK);
        omni::ResolvedDefaults rd_tp2_rep, rd_tp2_sh;
        omni::resolve_auto_defaults(tp2_tight, &c_tp2_rep, &rd_tp2_rep, empty_env);
        CHECK_EQ(c_tp2_rep.tower_placement, TablePlacement::Ram);
        tp2_tight.vision_tower_sharded_bytes_per_card = tp2_tight.vision_tower_bytes_per_card;
        omni::resolve_auto_defaults(tp2_tight, &c_tp2_sh, &rd_tp2_sh, empty_env);
        CHECK_EQ(c_tp2_sh.tower_placement, TablePlacement::Vram);

        auto text_only = muse32;
        text_only.vision_tower_bytes_per_card = 0;
        text_only.vision_tower_present        = 0;
        Config c_text;
        REQUIRE_EQ(parse_cli({}, &c_text), RAD_OK);
        omni::ResolvedDefaults rd_text;
        omni::resolve_auto_defaults(text_only, &c_text, &rd_text, empty_env);
        CHECK_EQ(c_text.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c_text.mm_max_patches, -1);
        CHECK(rd_text.find("mm-max-patches") == nullptr);
    }

    /* 2. Tight 32 GB card where static+experts+KV_floor+1.5GiB exceeds VRAM: offloads ViT to RAM
     *    even though static-only headroom is >= 4.5 GiB! */
    {
        omni::AutoPolicyContext tight32{};
        tight32.gpu_arch                     = "gfx1201";
        tight32.device_backend               = "aql";
        tight32.n_cards                      = 1;
        tight32.tp                           = 1;
        tight32.min_card_vram_bytes          = 32LL * kGiB;
        tight32.min_card_free_vram_bytes     = 31LL * kGiB;
        tight32.host_mem_avail_bytes         = 128LL * kGiB;
        tight32.host_mem_usable_bytes        = 120LL * kGiB;
        tight32.model_arch                   = "qwen35";
        tight32.model_n_ctx_train            = 262144;
        tight32.static_weight_bytes_per_card = 25LL * kGiB; /* 23.0 trunk + 2.0 ViT -> 6 GiB static headroom >= 4.5 GiB */
        tight32.vision_tower_bytes_per_card  = 2LL * kGiB;
        tight32.vision_tower_present         = 1;
        tight32.kv_bytes_per_tok_bf16        = 65536;       /* 65536 tok @ bf16 = 4 GiB KV floor */
        tight32.has_kv_i8_ops                = false;       /* stays bf16 -> needs 4 GiB + 1.75 + 1.5 > 6 GiB */
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(tight32, &c, &rd, empty_env);
        CHECK_EQ(c.tower_placement, TablePlacement::Ram);
        REQUIRE(rd.find("vision-tower-placement") != nullptr);
        CHECK_EQ(rd.find("vision-tower-placement")->source, omni::DefaultSource::AutoHw);
    }

    /* 3 (Bug 2 — live R9700 Gate 4B): Gemma-4-31B-it TP=2 (50L SWA w=1024 + 10L global h512 +
     *    5L full DFlash draft) with explicit --max-num-seqs 256 and NO --max-model-len:
     *    - omni-defaults MUST NOT clamp max-model-len down to 8192 via 256 * kv_win_seq (102 GiB)!
     *    - max-model-len stays 131072, and feeding the resolved Config straight into KVManager
     *      yields kv_global >= 250,000 tokens (not 42K!).
     *    - Zero-flag default (auto max_seqs=8) stays 131072 with full un-shrunk window_pool_cap
     *      and kv_global >= 300,000 tokens. */
    {
        omni::AutoPolicyContext g4_tp2{};
        g4_tp2.gpu_arch                     = "gfx1201";
        g4_tp2.device_backend               = "aql";
        g4_tp2.n_cards                      = 2;
        g4_tp2.tp                           = 2;
        g4_tp2.min_card_vram_bytes          = 32LL * kGiB;
        g4_tp2.min_card_free_vram_bytes     = (int64_t)(31.8 * kGiB);
        g4_tp2.host_mem_avail_bytes         = 128LL * kGiB;
        g4_tp2.host_mem_usable_bytes        = 120LL * kGiB;
        g4_tp2.model_arch                   = "gemma4";
        g4_tp2.model_n_ctx_train            = 262144;
        g4_tp2.static_weight_bytes_per_card = (int64_t)(11.7 * kGiB); /* ~10.65 trunk + 1.05 ViT */
        g4_tp2.vision_tower_bytes_per_card  = 1053LL * kMiB;
        g4_tp2.vision_tower_present         = 1;
        g4_tp2.kv_bytes_per_tok_bf16        = 40960;                 /* 10L global h512 TP=2 */
        g4_tp2.kv_window_bytes_per_seq_bf16 = 50LL * 8 * 2 * 256 * 2 * (1024 + 32);
        g4_tp2.kv_window_tokens             = 1024;
        g4_tp2.has_kv_i8_ops                = true;
        g4_tp2.container_kind               = "omni";

        auto build_g4_groups = []() {
            std::vector<KVGroupInfo> g;
            g.push_back(KVGroupInfo{});
            std::vector<int> swa_l, glob_l;
            for (int l = 0; l < 60; ++l) {
                if ((l + 1) % 6 == 0) glob_l.push_back(l);
                else                  swa_l.push_back(l);
            }
            KVGroupInfo swa{};
            swa.name = "kv_sliding";
            swa.decl.kind = RAD_KV_WINDOW;
            swa.decl.n_head_kv = 8;
            swa.decl.head_dim = 256;
            swa.decl.dtype = RAD_BF16;
            swa.decl.window = 1024;
            swa.block_size = 16;
            swa.layers = swa_l;
            g.push_back(std::move(swa));

            KVGroupInfo glob{};
            glob.name = "kv_global";
            glob.decl.kind = RAD_KV_FULL;
            glob.decl.n_head_kv = 2;
            glob.decl.head_dim = 512;
            glob.decl.dtype = RAD_BF16;
            glob.block_size = 16;
            glob.layers = glob_l;
            g.push_back(std::move(glob));

            KVGroupInfo dr{};
            dr.name = "kv_draft";
            dr.decl.kind = RAD_KV_FULL;
            dr.decl.n_head_kv = 2;
            dr.decl.head_dim = 256;
            dr.decl.dtype = RAD_BF16;
            dr.block_size = 16;
            dr.layers = { 60, 61, 62, 63, 64 };
            dr.drafter = true;
            g.push_back(std::move(dr));
            return g;
        };

        /* Case A: --max-num-seqs 256 without explicit --max-model-len */
        Config c256;
        REQUIRE_EQ(parse_cli({ "--max-num-seqs", "256" }, &c256), RAD_OK);
        omni::ResolvedDefaults rd256;
        omni::resolve_auto_defaults(g4_tp2, &c256, &rd256, empty_env);
        CHECK_EQ(c256.max_seqs, 256);
        CHECK_EQ(c256.max_ctx, 131072); /* MUST NOT collapse to 8192! */

        c256.checkpoint_slots = 0;
        KVManager kv256;
        CHECK_OK(kv256.plan_groups(build_g4_groups(), c256));
        const int64_t tok256 = kv256.paged_tokens((int64_t)(18.0 * (double)kGiB));
        CHECK(tok256 >= 250000);

        /* Case B: Zero-flag default (auto max_seqs=8, auto max_ctx=131072) */
        Config cdef;
        REQUIRE_EQ(parse_cli({}, &cdef), RAD_OK);
        omni::ResolvedDefaults rddef;
        omni::resolve_auto_defaults(g4_tp2, &cdef, &rddef, empty_env);
        CHECK_EQ(cdef.max_seqs, 8);
        CHECK_EQ(cdef.max_ctx, 131072);
        CHECK_EQ(cdef.tower_placement, TablePlacement::Vram);

        cdef.checkpoint_slots = 0;
        KVManager kvdef;
        CHECK_OK(kvdef.plan_groups(build_g4_groups(), cdef));
        const int64_t tokdef = kvdef.paged_tokens((int64_t)(18.5 * (double)kGiB));
        CHECK(tokdef >= 300000);

        /* Case C: Intermediate contexts (8K, 32K, 64K, 131K) with --max-num-seqs 32:
         *         kv_floor_tok = 32 * 8192 = 262,144 (10.0 GiB global); available KV headroom
         *         above static+overhead+margin is ~16.85 GiB.
         *         - 8K (k=1) / 32K (k=7) -> win_seqs = 32 (~12.8 GiB SWA) -> RAM
         *         - 64K (k=15)           -> win_seqs = 20 (~8.0 GiB SWA)  -> RAM (18.0 > 16.85)
         *         - 131K (k=31)          -> win_seqs = 11 (~4.4 GiB SWA)  -> VRAM (14.4 <= 16.85) */
        {
            Config c8k;
            REQUIRE_EQ(parse_cli({ "--max-num-seqs", "32", "--max-model-len", "8192" }, &c8k), RAD_OK);
            omni::ResolvedDefaults rd8k;
            omni::resolve_auto_defaults(g4_tp2, &c8k, &rd8k, empty_env);
            CHECK_EQ(c8k.max_ctx, 8192);
            CHECK_EQ(c8k.tower_placement, TablePlacement::Ram);

            Config c32k;
            REQUIRE_EQ(parse_cli({ "--max-num-seqs", "32", "--max-model-len", "32768" }, &c32k), RAD_OK);
            omni::ResolvedDefaults rd32k;
            omni::resolve_auto_defaults(g4_tp2, &c32k, &rd32k, empty_env);
            CHECK_EQ(c32k.max_ctx, 32768);
            CHECK_EQ(c32k.tower_placement, TablePlacement::Ram);

            Config c64k;
            REQUIRE_EQ(parse_cli({ "--max-num-seqs", "32", "--max-model-len", "65536" }, &c64k), RAD_OK);
            omni::ResolvedDefaults rd64k;
            omni::resolve_auto_defaults(g4_tp2, &c64k, &rd64k, empty_env);
            CHECK_EQ(c64k.max_ctx, 65536);
            CHECK_EQ(c64k.tower_placement, TablePlacement::Ram);

            Config c131k;
            REQUIRE_EQ(parse_cli({ "--max-num-seqs", "32", "--max-model-len", "131072" }, &c131k), RAD_OK);
            omni::ResolvedDefaults rd131k;
            omni::resolve_auto_defaults(g4_tp2, &c131k, &rd131k, empty_env);
            CHECK_EQ(c131k.max_ctx, 131072);
            CHECK_EQ(c131k.tower_placement, TablePlacement::Vram);
        }

        /* Case D: Tight-budget auto max-model-len ladder with --max-num-seqs 256 on 32 GB tier:
         *         Keep eff_vram >= 28 GiB (32 GB tier starts target at 131072) and raise static
         *         trunk weights so elastic VRAM is ~6.1 GiB: the ladder genuinely steps down
         *         131072 -> 65536 (NOT 8192!), and real KVManager::paged_tokens(6.0 GiB) backs
         *         >= 65536 tokens (exact 1:1 agreement between fits_one(cand) and paged_split()). */
        {
            omni::AutoPolicyContext tight_g4 = g4_tp2;
            tight_g4.static_weight_bytes_per_card = (int64_t)(25.0 * kGiB); /* 23.95 GiB trunk + 1.05 GiB ViT -> ~6.1 GiB elastic w/ ViT in RAM */
            Config ct;
            REQUIRE_EQ(parse_cli({ "--max-num-seqs", "256" }, &ct), RAD_OK);
            omni::ResolvedDefaults rdt;
            omni::resolve_auto_defaults(tight_g4, &ct, &rdt, empty_env);
            CHECK_EQ(ct.tower_placement, TablePlacement::Ram);
            CHECK_EQ(ct.max_ctx, 65536);

            ct.checkpoint_slots = 0;
            KVManager kvt;
            CHECK_OK(kvt.plan_groups(build_g4_groups(), ct));
            const int64_t tok_t = kvt.paged_tokens((int64_t)(6.0 * (double)kGiB));
            CHECK(tok_t >= ct.max_ctx);
        }

        /* Case E: Non-hybrid pure-sliding-window model (kv_bytes_per_tok_bf16 == 0) NEVER scales
         *         down SWA bytes even at max_seqs > 8 (non-vacuous discrimination against a
         *         paired hybrid control with identical VRAM/seq geometry):
         *         At --max-num-seqs 48 (32 GB tier -> vis_ctx_ref = 131072, k = 31):
         *           - pure_swa (kv_bpt == 0): unscaled 48 * 412.5 MiB = 19.34 GiB -> total 34.29 > 31.8 GiB -> Ram
         *           - hybrid   (kv_bpt == 1024): scaled 15 * 412.5 MiB = 6.04 GiB + 0.38 GiB -> total 21.37 <= 31.8 GiB -> Vram. */
        {
            omni::AutoPolicyContext pure_swa = g4_tp2;
            pure_swa.kv_bytes_per_tok_bf16 = 0;
            Config c_pure;
            REQUIRE_EQ(parse_cli({ "--max-num-seqs", "48" }, &c_pure), RAD_OK);
            omni::ResolvedDefaults rd_pure;
            omni::resolve_auto_defaults(pure_swa, &c_pure, &rd_pure, empty_env);
            CHECK_EQ(c_pure.tower_placement, TablePlacement::Ram);

            omni::AutoPolicyContext hyb_ctrl = g4_tp2;
            hyb_ctrl.kv_bytes_per_tok_bf16 = 1024;
            Config c_hyb;
            REQUIRE_EQ(parse_cli({ "--max-num-seqs", "48" }, &c_hyb), RAD_OK);
            omni::ResolvedDefaults rd_hyb;
            omni::resolve_auto_defaults(hyb_ctrl, &c_hyb, &rd_hyb, empty_env);
            CHECK_EQ(c_hyb.tower_placement, TablePlacement::Vram);
        }
    }
}

/* v3.4.0 Smart Gemma-4 PRO-KV (RDNA4 libr4d only) + 1x 32 GB SWA max-num-seqs Auto-Defaults */
TEST(v340_gemma4_prokv_and_1x32gb_swa_max_num_seqs_defaults) {
    constexpr int64_t kMiB = 1LL << 20;
    constexpr int64_t kGiB = 1LL << 30;
    const auto empty_env = map_env({});

    auto make_g4_31b = [&](const char* gpu_arch, const char* backend, int tp,
                           int64_t static_gib_x10, bool has_prokv_ops) {
        omni::AutoPolicyContext ctx{};
        ctx.gpu_arch                     = gpu_arch;
        ctx.device_backend               = backend;
        ctx.n_cards                      = tp;
        ctx.tp                           = tp;
        ctx.min_card_vram_bytes          = (int64_t)(31.86 * kGiB);
        ctx.min_card_free_vram_bytes     = (int64_t)(31.70 * kGiB);
        ctx.host_mem_avail_bytes         = 128LL * kGiB;
        ctx.host_mem_usable_bytes        = 120LL * kGiB;
        ctx.model_arch                   = "gemma4";
        ctx.model_head_dim               = 256;
        ctx.model_gqa                    = 2;
        ctx.model_n_ctx_train            = 262144;
        ctx.static_weight_bytes_per_card = (static_gib_x10 * kGiB) / 10;
        ctx.vision_tower_bytes_per_card  = 1053LL * kMiB;
        ctx.vision_tower_present         = 1;
        ctx.has_dflash2                  = true;
        ctx.kv_bytes_per_tok_bf16        = (tp == 1) ? 81920 : 40960;
        ctx.kv_window_bytes_per_seq_bf16 =
            50LL * (16 / tp) * 2 * 256 * 2 * (1024 + 32);
        ctx.kv_window_tokens             = 1024;
        ctx.has_kv_i8_ops                = true;
        ctx.has_kv_i6r_ops               = true;
        ctx.has_kv_i64r_ops              = true;
        ctx.has_gemma4_prokv_ops         = has_prokv_ops;
        ctx.container_kind               = "omni";
        ctx.is_omni_container            = true;
        return ctx;
    };

    /* 1. 1x 32 GB R9700 (bundled DFlash2, ~20.0 GiB static) with PRO-KV ops:
     *    auto-enables PRO-KV i6-4r bundle AND steps max-num-seqs down from 8 -> 4 so
     *    kv_sliding BF16 does NOT starve kv_global -> max_model_len resolves to 131072! */
    {
        const auto ctx = make_g4_31b("gfx1201", "aql", 1, 200, /*has_prokv_ops=*/true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK(c.kv_prokv);
        CHECK(c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 4);
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::VerifiedI6_4r);
        CHECK_EQ(rd.model_profile.verified_i64r_backends, std::string("r4d"));
        CHECK_EQ(c.max_seqs, 4);
        CHECK_EQ(c.max_ctx, 131072);
        REQUIRE(rd.find("kv-prokv") != nullptr);
        CHECK_EQ(rd.find("kv-prokv")->value, std::string("on"));
        CHECK_EQ(rd.find("kv-prokv")->source, omni::DefaultSource::AutoModel);
        REQUIRE(rd.find("kv-sliding-bf16") != nullptr);
        CHECK_EQ(rd.find("kv-sliding-bf16")->value, std::string("on"));
        REQUIRE(rd.find("kv-sink-tokens") != nullptr);
        CHECK_EQ(rd.find("kv-sink-tokens")->value, std::string("4"));
        REQUIRE(rd.find("max-num-seqs") != nullptr);
        CHECK_EQ(rd.find("max-num-seqs")->source, omni::DefaultSource::AutoHw);

        /* Double-resolve idempotency on the same Config (values AND provenance sources)! */
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ctx, &c, &rd2, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK(c.kv_prokv);
        CHECK(c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 4);
        CHECK_EQ(c.max_seqs, 4);
        CHECK_EQ(c.max_ctx, 131072);
        REQUIRE(rd2.find("max-num-seqs") != nullptr);
        CHECK_EQ(rd2.find("max-num-seqs")->source, omni::DefaultSource::AutoHw);

        /* Mode-change rollback idempotency: re-resolving with deterministic=true reverts all 4 PRO-KV flags and max-num-seqs! */
        c.deterministic = true;
        omni::ResolvedDefaults rd_det;
        omni::resolve_auto_defaults(ctx, &c, &rd_det, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
        CHECK(!c.kv_prokv);
        CHECK(!c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 0);
        CHECK_EQ(c.max_seqs, omni::kBaseMaxNumSeqs);
    }

    /* 1b. Separate unscaled kv_draft_bytes_per_tok accounting (DFlash1 +10.16 KiB/tok on 1x 32 GB):
     *     even when static weights are 18.6 GiB (no ViT), unbounded kv_draft steps max-num-seqs
     *     from 8 -> 4 and unlocks full 131072 max_model_len! */
    {
        auto ctx = make_g4_31b("gfx1201", "aql", 1, 186, /*has_prokv_ops=*/true);
        ctx.has_dflash2            = false;
        ctx.kv_draft_bytes_per_tok = 5LL * 8 * (2 * 128 + 4); /* exact 10,400 B/tok DFlash1 i8 */
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK(c.kv_prokv);
        CHECK_EQ(c.max_seqs, 4);
        CHECK_EQ(c.max_ctx, 131072);
    }

    /* 2. 1x 32 GB R9700 + heavier RedHatAI DFlash2 (~22.0 GiB static, ~7.35 GiB vram_kv):
     *    steps max-num-seqs all the way to 2 -> still unlocks full 131072 max_model_len! */
    {
        const auto ctx = make_g4_31b("gfx1201", "aql", 1, 220, /*has_prokv_ops=*/true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK(c.kv_prokv);
        CHECK(c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 4);
        CHECK_EQ(c.max_seqs, 2);
        CHECK_EQ(c.max_ctx, 131072);
    }

    /* 3. 2x 32 GB R9700 (TP=2): ample per-card VRAM -> enables PRO-KV i6-4r AND keeps
     *    full max-num-seqs=8 and max_model_len=131072! */
    {
        const auto ctx = make_g4_31b("gfx1201", "aql", 2, 117, /*has_prokv_ops=*/true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK(c.kv_prokv);
        CHECK(c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 4);
        CHECK_EQ(c.max_seqs, 8);
        CHECK_EQ(c.max_ctx, 131072);
    }

    /* 4. NVIDIA Blackwell (sm_120) / Ada (sm_89): NEVER auto-enables PRO-KV or quantized KV
     *    (even if has_gemma4_prokv_ops were true!) -> stays strictly lossless bf16, while
     *    1x 32 GB still steps max-num-seqs down from 8 -> 2 so BF16 sliding doesn't crush ctx! */
    for (const char* nv_arch : { "sm_120", "sm_89" }) {
        const auto ctx = make_g4_31b(nv_arch, "cuda", 1, 200, /*has_prokv_ops=*/true);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
        CHECK(!c.kv_prokv);
        CHECK(!c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 0);
        CHECK_EQ(rd.model_profile.kv_test_status, omni::KvTestStatus::UntestedSafeBf16);
        CHECK_EQ(c.max_seqs, 2);
    }

    /* 5. Explicit user --kv-cache-dtype i6r on RDNA4 Gemma-4: preserves i6r AND auto-enables
     *    PRO-KV companions (kv-prokv=on, kv-sliding-bf16=on, kv-sink-tokens=4)! */
    {
        const auto ctx = make_g4_31b("gfx1201", "aql", 1, 200, /*has_prokv_ops=*/true);
        Config c;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i6r" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.kv_cache_dtype, std::string("i6r"));
        CHECK(c.kv_prokv);
        CHECK(c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 4);
    }

    /* 6. Opt-outs & blocking modes: --kv-cache-dtype bf16, --kv-prokv off, --kv-sliding-bf16 off,
     *    --kv-sink-tokens 0, --no-omni-defaults, --deterministic, and cvec capture all revert
     *    cleanly to lossless bf16 with PRO-KV off; explicit --max-num-seqs 8 is honored! */
    {
        const auto ctx = make_g4_31b("gfx1201", "aql", 1, 200, /*has_prokv_ops=*/true);

        for (const std::vector<const char*>& args : {
                 std::vector<const char*>{ "--kv-cache-dtype", "bf16" },
                 std::vector<const char*>{ "--kv-prokv", "off" },
                 std::vector<const char*>{ "--kv-sliding-bf16", "off" },
                 std::vector<const char*>{ "--kv-sink-tokens", "0" },
                 std::vector<const char*>{ "--no-omni-defaults" },
                 std::vector<const char*>{ "--deterministic" },
             }) {
            Config c;
            REQUIRE_EQ(parse_cli(args, &c), RAD_OK);
            omni::ResolvedDefaults rd;
            omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
            CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
            CHECK(!c.kv_prokv);
            CHECK(!c.kv_sliding_bf16);
            CHECK_EQ(c.kv_sink_tokens, 0);
            REQUIRE(rd.find("kv-cache-dtype") != nullptr);
            if (std::string(args[0]) != "--deterministic") {
                CHECK_EQ(rd.find("kv-cache-dtype")->source, omni::DefaultSource::OptOut);
            }
        }

        /* Explicit --kv-cache-dtype i6-4r + --kv-sink-tokens 0 must NOT leak auto kv-prokv / kv-sliding-bf16! */
        {
            Config c_s0;
            REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i6-4r", "--kv-sink-tokens", "0" }, &c_s0), RAD_OK);
            omni::ResolvedDefaults rd_s0;
            omni::resolve_auto_defaults(ctx, &c_s0, &rd_s0, empty_env);
            CHECK_EQ(c_s0.kv_cache_dtype, std::string("i6-4r"));
            CHECK(!c_s0.kv_prokv);
            CHECK(!c_s0.kv_sliding_bf16);
            CHECK_EQ(c_s0.kv_sink_tokens, 0);
        }

        /* KLD & calibration modes block PRO-KV auto-promotion cleanly. */
        for (const std::vector<const char*>& mode_args : {
                 std::vector<const char*>{ "--kld-ref", "/tmp/kld" },
                 std::vector<const char*>{ "--kld-record", "/tmp/kld", "--kld-corpus", "/tmp/kld.jsonl" },
                 std::vector<const char*>{ "--calib-corpus", "/tmp/calib.jsonl", "--calib-dir", "/tmp/calib" },
             }) {
            Config cm;
            REQUIRE_EQ(parse_cli(mode_args, &cm), RAD_OK);
            omni::ResolvedDefaults rdm;
            omni::resolve_auto_defaults(ctx, &cm, &rdm, empty_env);
            CHECK_EQ(cm.kv_cache_dtype, std::string("bf16"));
            CHECK(!cm.kv_prokv);
            CHECK(!cm.kv_sliding_bf16);
            CHECK_EQ(cm.kv_sink_tokens, 0);
        }

        /* RDNA4 Gemma-4 with has_gemma4_prokv_ops=false (e.g. MoE 26B-A4B / E4B / YaRN):
         * stays lossless bf16 AND surfaces gemma4_prokv_probe_fail_reason cleanly. */
        {
            auto moe_ctx = make_g4_31b("gfx1201", "aql", 1, 50, /*has_prokv_ops=*/false);
            moe_ctx.expert_weight_bytes_per_card = 30LL * kGiB; /* tiered MoE */
            moe_ctx.kv_window_bytes_per_seq_bf16 = 30LL * 8 * 2 * 256 * 2 * (1024 + 32);
            moe_ctx.gemma4_prokv_probe_fail_reason = "Gemma-4 MoE plugin does not implement PRO-KV";
            Config c_moe;
            REQUIRE_EQ(parse_cli({}, &c_moe), RAD_OK);
            omni::ResolvedDefaults rd_moe;
            omni::resolve_auto_defaults(moe_ctx, &c_moe, &rd_moe, empty_env);
            CHECK_EQ(c_moe.kv_cache_dtype, std::string("bf16"));
            CHECK(!c_moe.kv_prokv);
            REQUIRE(rd_moe.find("kv-cache-dtype") != nullptr);
            CHECK(rd_moe.find("kv-cache-dtype")->reason.find("Gemma-4 MoE plugin does not implement PRO-KV") != std::string::npos);
        }

        Config c_cap;
        REQUIRE_EQ(parse_cli({}, &c_cap), RAD_OK);
        omni::ResolvedDefaults rd_cap;
        omni::resolve_auto_defaults(ctx, &c_cap, &rd_cap,
                                    map_env({ { "RADIANCE_CVEC_CAPTURE_FILE", "/tmp/cap.bin" } }));
        CHECK_EQ(c_cap.kv_cache_dtype, std::string("bf16"));
        CHECK(!c_cap.kv_prokv);
        CHECK(!c_cap.kv_sliding_bf16);
        CHECK_EQ(c_cap.kv_sink_tokens, 0);

        Config c_s8;
        REQUIRE_EQ(parse_cli({ "--max-num-seqs", "8" }, &c_s8), RAD_OK);
        omni::ResolvedDefaults rd_s8;
        omni::resolve_auto_defaults(ctx, &c_s8, &rd_s8, empty_env);
        CHECK_EQ(c_s8.max_seqs, 8);
    }
}

TEST(v340_vision_hw_policy_and_zero_oom_desktop_autofit) {
    constexpr int64_t kMiB = 1ll << 20;
    constexpr int64_t kGiB = 1ll << 30;
    const auto empty_env = map_env({});

    auto make_desktop_vlm = [&](int64_t vram_b, int64_t free_vram_b,
                                int64_t total_ram_b, int64_t avail_ram_b, int64_t usable_ram_b) {
        omni::AutoPolicyContext ctx{};
        ctx.gpu_arch                      = "sm_120";
        ctx.device_backend                = "cuda";
        ctx.n_cards                       = 1;
        ctx.tp                            = 1;
        ctx.min_card_vram_bytes           = vram_b;
        ctx.min_card_free_vram_bytes      = free_vram_b;
        ctx.host_mem_total_bytes          = total_ram_b;
        ctx.host_mem_avail_bytes          = avail_ram_b;
        ctx.host_mem_usable_bytes         = usable_ram_b;
        ctx.model_arch                    = "museglimmer";
        ctx.model_head_dim                = 256;
        ctx.model_gqa                     = 8;
        ctx.model_n_ctx_train             = 262144;
        ctx.static_weight_bytes_per_card  = (int64_t)(13.45 * kGiB); /* 11.80 trunk + 1.65 ViT */
        ctx.vision_tower_bytes_per_card   = (int64_t)(1.65 * kGiB);
        ctx.vision_tower_present          = 1;
        ctx.static_weights_include_vision = true;
        ctx.embed_bytes_per_card          = (int64_t)(1.50 * kGiB);
        ctx.kv_bytes_per_tok_bf16         = 13312;
        ctx.kv_fixed_bytes_per_seq        = 320LL * kMiB;
        ctx.has_kv_i8_ops                 = true;
        ctx.has_kv_i6r_ops                = true;
        ctx.has_dflash2                   = true;
        ctx.probe.draft_depth             = 7;
        ctx.probe.draft_depth_fixed       = 1;
        ctx.probe.enc_merge               = 4;
        ctx.container_kind                = "omni";
        ctx.is_omni_container             = true;
        return ctx;
    };

    /* 1. <= 18 GiB VRAM & < 56 GiB total RAM (16 GB VRAM + 32 GB RAM desktop PC reporting 31.1 GiB):
     *    Auto-disables vision tower (mm-max-patches=0) & suppresses tower_placement=Ram! */
    {
        const auto ctx = make_desktop_vlm(16LL * kGiB, (int64_t)(15.0 * kGiB),
                                          (int64_t)(31.1 * kGiB), 20LL * kGiB, 16LL * kGiB);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 0);
        CHECK_EQ(c.tower_placement, TablePlacement::Vram);
        CHECK_EQ(c.given.count("--vision-tower-placement"), (size_t)0);
        REQUIRE(rd.find("mm-max-patches") != nullptr);
        CHECK_EQ(rd.find("mm-max-patches")->value, std::string("0"));
        CHECK_EQ(rd.find("mm-max-patches")->source, omni::DefaultSource::AutoHw);

        /* Double-resolve idempotency & clean rollback under --no-omni-defaults. */
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ctx, &c, &rd2, empty_env);
        CHECK_EQ(c.mm_max_patches, 0);
        CHECK_EQ(c.tower_placement, TablePlacement::Vram);

        c.omni_defaults = false;
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx, &c, &rd_off, empty_env);
        CHECK_EQ(c.mm_max_patches, -1);

        /* Explicit --mm-max-patches 2048 OR --vision-tower-placement ram overrides auto-disable! */
        Config c_mm_ov;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "2048" }, &c_mm_ov), RAD_OK);
        omni::ResolvedDefaults rd_mm_ov;
        omni::resolve_auto_defaults(ctx, &c_mm_ov, &rd_mm_ov, empty_env);
        CHECK_EQ(c_mm_ov.mm_max_patches, 2048);
        CHECK_EQ(c_mm_ov.tower_placement, TablePlacement::Ram);

        /* Explicit --mm-max-patches 2048 on <= 18 GiB VRAM auto-places tower in RAM even for
         * non-tight static weights and on tighter 32 GB RAM hosts (1 GiB margin). */
        auto ctx_small_tight_ram = ctx;
        ctx_small_tight_ram.static_weight_bytes_per_card = (int64_t)(8.0 * kGiB);
        ctx_small_tight_ram.host_mem_avail_bytes         = (int64_t)(8.0 * kGiB);
        ctx_small_tight_ram.host_mem_usable_bytes        = (int64_t)(5.0 * kGiB);
        Config c_mm_small;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "2048" }, &c_mm_small), RAD_OK);
        omni::ResolvedDefaults rd_mm_small;
        omni::resolve_auto_defaults(ctx_small_tight_ram, &c_mm_small, &rd_mm_small, empty_env);
        CHECK_EQ(c_mm_small.mm_max_patches, 2048);
        CHECK_EQ(c_mm_small.tower_placement, TablePlacement::Ram);

        /* Explicit --mm-max-patches 2048 --vision-tower-placement vram still honors user VRAM! */
        Config c_mm_vram;
        REQUIRE_EQ(parse_cli({ "--mm-max-patches", "2048", "--vision-tower-placement", "vram" },
                             &c_mm_vram), RAD_OK);
        omni::ResolvedDefaults rd_mm_vram;
        omni::resolve_auto_defaults(ctx, &c_mm_vram, &rd_mm_vram, empty_env);
        CHECK_EQ(c_mm_vram.mm_max_patches, 2048);
        CHECK_EQ(c_mm_vram.tower_placement, TablePlacement::Vram);

        Config c_tp_ov;
        REQUIRE_EQ(parse_cli({ "--vision-tower-placement", "ram" }, &c_tp_ov), RAD_OK);
        omni::ResolvedDefaults rd_tp_ov;
        omni::resolve_auto_defaults(ctx, &c_tp_ov, &rd_tp_ov, empty_env);
        CHECK(c_tp_ov.mm_max_patches != 0);
        CHECK_EQ(c_tp_ov.tower_placement, TablePlacement::Ram);
    }

    /* 2. <= 18 GiB VRAM & >= 56 GiB total RAM (16 GB VRAM + 64 GB RAM PC reporting 62.5 GiB):
     *    Enables vision tower in RAM (vision-tower-placement=ram) & caps patches cleanly. */
    {
        const auto ctx = make_desktop_vlm(16LL * kGiB, (int64_t)(15.0 * kGiB),
                                          (int64_t)(62.5 * kGiB), 48LL * kGiB, 44LL * kGiB);
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.tower_placement, TablePlacement::Ram);
        CHECK_EQ(c.mm_max_patches, 2048);
        CHECK_EQ(c.host_headroom_mib, omni::kBaseHostHeadroomMiB); /* > 36 GiB RAM untouched */
    }

    /* 3. >= 22 GiB VRAM (24 GB RTX 4090 + 32 GB RAM desktop PC):
     *    Keeps vision enabled in VRAM (vision-tower-placement=vram)! */
    {
        auto ctx24 = make_desktop_vlm(24LL * kGiB, (int64_t)(22.5 * kGiB),
                                      (int64_t)(31.1 * kGiB), 20LL * kGiB, 16LL * kGiB);
        Config c24;
        REQUIRE_EQ(parse_cli({}, &c24), RAD_OK);
        omni::ResolvedDefaults rd24;
        omni::resolve_auto_defaults(ctx24, &c24, &rd24, empty_env);
        CHECK(c24.mm_max_patches != 0);
        CHECK_EQ(c24.tower_placement, TablePlacement::Vram);
    }

    /* 4. Zero-OOM Fit Ladder Step 2: <= 36 GiB desktop host with tight available RAM clamps
     *    auto host-headroom-mib cleanly toward safe 512 MiB floor (respecting explicit overrides). */
    {
        auto ctx_tight_ram = make_desktop_vlm(16LL * kGiB, (int64_t)(15.0 * kGiB),
                                              (int64_t)(31.1 * kGiB), (int64_t)(5.0 * kGiB),
                                              (int64_t)(1.0 * kGiB));
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx_tight_ram, &c, &rd, empty_env);
        CHECK(c.host_headroom_mib >= omni::kHostHeadroomFloorMiB);
        CHECK(c.host_headroom_mib < omni::kBaseHostHeadroomMiB);
        REQUIRE(rd.find("host-headroom-mib") != nullptr);
        CHECK_EQ(rd.find("host-headroom-mib")->source, omni::DefaultSource::AutoHw);
        /* Adjusted usable host RAM reflects reclaimed headroom! */
        CHECK(rd.ctx.host_mem_usable_bytes > ctx_tight_ram.host_mem_usable_bytes);

        /* Explicit --host-headroom-mib 3072 is strictly preserved. */
        Config c_ov;
        REQUIRE_EQ(parse_cli({ "--host-headroom-mib", "3072" }, &c_ov), RAD_OK);
        omni::ResolvedDefaults rd_ov;
        omni::resolve_auto_defaults(ctx_tight_ram, &c_ov, &rd_ov, empty_env);
        CHECK_EQ(c_ov.host_headroom_mib, 3072);
        CHECK_EQ(rd_ov.find("host-headroom-mib")->source, omni::DefaultSource::UserOverride);
    }

    /* 5. Zero-OOM Fit Ladder Step 3: Tight VRAM / tight checkpoint RAM steps max-num-seqs 2 -> 1
     *    and max-model-len 32K -> 16K -> 8K cleanly (respecting explicit user flags). */
    {
        auto ctx_tight = make_desktop_vlm(16LL * kGiB, (int64_t)(13.8 * kGiB),
                                          (int64_t)(31.1 * kGiB), (int64_t)(5.0 * kGiB),
                                          (int64_t)(1.0 * kGiB));
        ctx_tight.kv_fixed_bytes_per_seq = 500LL * kMiB;
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx_tight, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 0);
        CHECK_EQ(c.max_seqs, 1);
        CHECK(c.max_ctx <= 16384 && c.max_ctx >= 8192);
    }

    /* 6. Zero-OOM Fit Ladder Step 4: Last resort before OOM when VRAM is still short of static
     *    weights + min KV (and no layer_offload spill pool): auto-disables speculative drafter
     *    (n_spec = 0) while strictly respecting explicit --num-speculative-tokens N! */
    {
        auto ctx_oom = make_desktop_vlm(16LL * kGiB, (int64_t)(13.0 * kGiB),
                                        (int64_t)(31.1 * kGiB), (int64_t)(4.0 * kGiB),
                                        (int64_t)(2.0 * kGiB));
        ctx_oom.static_weight_bytes_per_card = (int64_t)(13.8 * kGiB); /* 12.15 trunk+df2 + 1.65 ViT */
        ctx_oom.draft_weight_bytes_per_card  = (int64_t)(1.10 * kGiB);
        ctx_oom.embed_bytes_per_card         = (int64_t)(3.0 * kGiB);  /* leaves no RAM spill pool */
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx_oom, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 0);
        CHECK_EQ(c.max_seqs, 1);
        CHECK_EQ(c.max_ctx, 8192);
        CHECK_EQ(c.n_spec, 0);
        CHECK_EQ(rd.effective_n_spec, 0);
        REQUIRE(rd.find("num-speculative-tokens") != nullptr);
        CHECK_EQ(rd.find("num-speculative-tokens")->value, std::string("0"));
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::AutoHw);

        /* Explicit user lock --num-speculative-tokens 5 is strictly preserved! */
        Config c_lock;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "5" }, &c_lock), RAD_OK);
        omni::ResolvedDefaults rd_lock;
        omni::resolve_auto_defaults(ctx_oom, &c_lock, &rd_lock, empty_env);
        CHECK_EQ(c_lock.n_spec, 5);

        /* Clean idempotent rollback when re-resolving on a roomy 32 GB GPU. */
        auto ctx_roomy = ctx_oom;
        ctx_roomy.min_card_vram_bytes      = 32LL * kGiB;
        ctx_roomy.min_card_free_vram_bytes = 30LL * kGiB;
        omni::ResolvedDefaults rd_roomy;
        omni::resolve_auto_defaults(ctx_roomy, &c, &rd_roomy, empty_env);
        CHECK_EQ(c.n_spec, -1);
        CHECK_EQ(rd_roomy.effective_n_spec, 7);
    }
}

#else  /* !RAD_OMNI_ONLY: verify 100% stock upstream build cleanliness */

TEST(stock_build_without_rad_omni_only_keeps_upstream_defaults) {
    Config c;
    CHECK_EQ(parse_cli({}, &c), RAD_OK);
    CHECK_EQ(c.n_spec, -1);
    CHECK(!c.draft_suffix);
    CHECK_EQ(c.draft_suffix_max, 7);
    CHECK_EQ(c.mm_max_patches, -1);
    CHECK_EQ(c.max_tok, 2048);
    CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
    CHECK_EQ(c.state_cache_dtype, std::string("f32"));

    /* All Omni-only flags & dtypes are absent when compiled with -DRAD_OMNI_ONLY=OFF */
    Config c2, c3, c4, c5, c6, c7, c8, c9;
    CHECK_EQ(parse_cli({ "--no-omni-defaults" }, &c2), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--omni-defaults", "false" }, &c3), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--no-defer-think-grammar" }, &c4), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--defer-think-grammar", "false" }, &c5), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--kv-cache-dtype", "i6-4r" }, &c6), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--think-loop-breaker", "off" }, &c7), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--think-safety-net", "off" }, &c8), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--think-soft-ceiling", "10240" }, &c9), RAD_E_INVAL);

    /* /server_info omits resolved_defaults and Omni-only loop_breaker keys in stock build */
    StubSched sched;
    StubTok tok;
    server::Deps d;
    d.sched = &sched;
    d.tok   = &tok;
    d.loop_breaker_stats = []() {
        server::LoopBreakerCounters lb{};
        return lb;
    };
    server::ServerOptions o;
    o.model_id = "stock";
    server::Server srv(d, o);
    const server::HttpResponse resp = srv.router().call("GET", "/server_info");
    REQUIRE_EQ(resp.status, 200);
    const json body = json::parse(resp.body);
    CHECK(!body.contains("resolved_defaults"));
    REQUIRE(body.contains("loop_breaker") && body["loop_breaker"].is_object());
    CHECK(!body["loop_breaker"].contains("think_loop_breaker_enabled"));
    CHECK(!body["loop_breaker"].contains("think_safety_net_enabled"));
    CHECK(!body["loop_breaker"].contains("think_soft_ceiling"));
    CHECK(!body["loop_breaker"].contains("think_loop_breaks"));
    CHECK(!body["loop_breaker"].contains("think_safety_net_closes"));
    CHECK(!body["loop_breaker"].contains("think_ceiling_closes"));
    CHECK(!body["loop_breaker"].contains("open_tokens"));
    CHECK(!body["loop_breaker"].contains("close_tokens"));
    CHECK(!body["loop_breaker"].contains("starts_open"));

    /* Stock pre-commit deferral behavior matches --no-omni-defaults (base ON) */
    RecordingChat chat;
    server::OaiDeps od;
    od.tok  = &tok;
    od.chat = &chat;
    server::OaiLimits lim;
    lim.model_id = "stock";
    lim.max_ctx  = 4096;
    server::OaiRequest req;
    server::ApiError err;
    const std::string rbody =
        R"({"model":"stock","messages":[{"role":"user","content":"hi"}],)"
        R"("response_format":{"type":"json_object"}})";
    REQUIRE_EQ(server::parse_chat_request(rbody, od, lim, &req, &err), RAD_OK);
    CHECK(chat.saw_allow_defer_think);
    CHECK(req.sp.grammar_defer_think);
}

#endif  /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
