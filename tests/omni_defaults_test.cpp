/* omni_defaults_test.cpp -- Unit tests for Radiance Omni Wave-1 Smart Auto-Defaults.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Pure CPU tests (zero GPU touch) covering:
 *   - 4-tier precedence (opt-out / user-override > legacy-optin-ignored > auto-policy > base-default)
 *   - Global kill-switches (--no-omni-defaults, --omni-defaults false, YAML omni-defaults: false,
 *     RADIANCE_OMNI_DEFAULTS=0)
 *   - <think>-deferred reasoner grammar opt-out & legacy opt-in + OaiLimits/parse_chat_request wiring
 *   - Qwen4 serial MTP auto-policy (with/without user overrides, with/without DFlash2, deterministic)
 *   - Proven lossless kernel/runtime env reflection (DF2_ACT_Q, SPECHUB_CHAIN, HC_TA24, DF2_REPL, etc.)
 *   - Strict No-Lossy-Defaults verification (T1..T8 stay strictly safe/opt-in)
 *   - Post-VRAM-budget read-only KV advisory threshold (< 32K tokens, non-mutating)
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
#endif

#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace rad;
using json = rad::Json;

namespace {

int parse_cli(std::initializer_list<const char*> flags, Config* c) {
    std::vector<std::string> args{ "--model", "/srv/secret/models/qwen4-test.rad" };
    args.insert(args.end(), flags.begin(), flags.end());
    Argv a(std::move(args));
    return config_parse(a.argc(), a.argv.data(), c);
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
    ctx.min_card_vram_bytes  = 32LL * 1024 * 1024 * 1024;
    ctx.host_mem_avail_bytes = 112LL * 1024 * 1024 * 1024;
    ctx.tp                   = 2;
    ctx.p2p_ok               = true;
    ctx.model_arch           = "qwen4exp";
    ctx.container_kind       = "rad";
    ctx.has_dflash2          = false;
    ctx.has_hc               = true;
    ctx.has_bf16_hc          = true;
    ctx.probe.draft_depth       = 3;
    ctx.probe.draft_depth_fixed = 0;
    ctx.probe.chain_pays        = RAD_CHAIN_ALWAYS;
    ctx.probe.control_vector_ok = 1;
    return ctx;
}

omni::AutoPolicyContext make_qwen4_df2_ctx() {
    omni::AutoPolicyContext ctx = make_qwen4_mtp_ctx();
    ctx.has_dflash2             = true;
    ctx.dflash2_kv_heads        = 2;
    ctx.probe.draft_depth       = 7;
    ctx.probe.draft_depth_fixed = 1;
    return ctx;
}

/* Minimal chat template & tokenizer stubs to verify parse_chat_request forwards
 * OaiLimits::defer_think_grammar into ChatRenderOptions::allow_defer_think. */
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
    uint64_t            submit(Request&&) override { return 1; }
    void                cancel(uint64_t) override {}
    server::SchedMetrics metrics() const override { return {}; }
};

}  /* namespace */

/* 1. CLI, YAML, and ENV global kill-switch & defer-think-grammar flag parsing. */
TEST(cli_yaml_and_env_kill_switches_and_defer_think_flags) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();

    /* Default ON */
    {
        Config c;
        CHECK_EQ(parse_cli({}, &c), RAD_OK);
        CHECK(c.omni_defaults);
        CHECK(c.defer_think_grammar);
        CHECK(c.opt_outs.empty());
    }
    /* --no-omni-defaults */
    {
        Config c;
        CHECK_EQ(parse_cli({ "--no-omni-defaults" }, &c), RAD_OK);
        CHECK(!c.omni_defaults);
        CHECK(c.opt_outs.count("omni-defaults") == 1);
    }
    /* --omni-defaults false / true */
    {
        Config c;
        CHECK_EQ(parse_cli({ "--omni-defaults", "false" }, &c), RAD_OK);
        CHECK(!c.omni_defaults);
        CHECK(c.opt_outs.count("omni-defaults") == 1);
    }
    /* RADIANCE_OMNI_DEFAULTS=0 */
    {
        eg.set("0");
        Config c;
        CHECK_EQ(parse_cli({}, &c), RAD_OK);
        CHECK(!c.omni_defaults);
        CHECK_EQ(c.given["--omni-defaults"], std::string("environment (RADIANCE_OMNI_DEFAULTS)"));

        /* Explicit CLI --omni-defaults true overrides RADIANCE_OMNI_DEFAULTS=0 */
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
    /* --no-defer-think-grammar, --defer-think-grammar false, and bare legacy --defer-think-grammar */
    {
        Config c1, c2, c3, c4, c5;
        CHECK_EQ(parse_cli({ "--no-defer-think-grammar" }, &c1), RAD_OK);
        CHECK(!c1.defer_think_grammar);
        CHECK(c1.opt_outs.count("defer-think-grammar") == 1);

        CHECK_EQ(parse_cli({ "--defer-think-grammar", "false" }, &c2), RAD_OK);
        CHECK(!c2.defer_think_grammar);
        CHECK(c2.opt_outs.count("defer-think-grammar") == 1);

        /* Bare legacy opt-in at end of argv */
        CHECK_EQ(parse_cli({ "--defer-think-grammar" }, &c3), RAD_OK);
        CHECK(c3.defer_think_grammar);
        CHECK(c3.legacy_optins.count("defer-think-grammar") == 1);

        /* Bare legacy opt-in followed by another flag */
        CHECK_EQ(parse_cli({ "--defer-think-grammar", "--tp", "2" }, &c4), RAD_OK);
        CHECK(c4.defer_think_grammar);
        CHECK_EQ(c4.tp, 2);

        /* Invalid value refused */
        CHECK_EQ(parse_cli({ "--defer-think-grammar", "bogus" }, &c5), RAD_E_INVAL);
    }
    /* YAML omni-defaults: false & defer-think-grammar: false via fleet::parse */
    {
        const std::string y =
            "models:\n"
            "  q4:\n"
            "    model: /srv/secret/models/q4.rad\n"
            "    omni-defaults: false\n"
            "    defer-think-grammar: false\n";
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::parse(y, "test.yaml", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), (size_t)1);
        Config mc;
        Argv a(fc.models[0].args);
        CHECK_EQ(config_parse(a.argc(), a.argv.data(), &mc), RAD_OK);
        CHECK(!mc.omni_defaults);
        CHECK(!mc.defer_think_grammar);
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
    /* Bare legacy --defer-think-grammar -> legacy-optin-ignored */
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
    /* --no-omni-defaults reverts defer-think-grammar to off unless explicitly overridden */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK(rd.master_disabled);
        CHECK(!c.defer_think_grammar);
        const auto* e = rd.find("defer-think-grammar");
        REQUIRE(e != nullptr);
        CHECK_EQ(e->value, std::string("off"));
        CHECK_EQ(e->source, omni::DefaultSource::OptOut);

        Config c2;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults", "--defer-think-grammar", "true" }, &c2), RAD_OK);
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(ctx, &c2, &rd2, empty_env);
        CHECK(c2.defer_think_grammar);
        const auto* e2 = rd2.find("defer-think-grammar");
        REQUIRE(e2 != nullptr);
        CHECK_EQ(e2->source, omni::DefaultSource::UserOverride);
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

/* 3. Qwen4 Serial MTP auto-policy (with/without overrides, with/without DFlash2, kill-switch). */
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
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(rd.find("draft-suffix")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(rd.find("draft-suffix-max")->source, omni::DefaultSource::AutoModel);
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
    }
    /* Explicit user --num-speculative-tokens 3 -> respected, does NOT force draft-suffix */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "3" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, 3);
        CHECK(!c.draft_suffix);
        CHECK_EQ(c.draft_suffix_max, 7);
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd.find("draft-suffix")->source, omni::DefaultSource::BaseDefault);
    }
    /* Explicit user --num-speculative-tokens 0 -> opt-out */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "0" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, 0);
        CHECK(!c.draft_suffix);
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::OptOut);
    }
    /* Explicit user --draft-suffix off -> opt-out, n_spec left stock auto (-1) */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--draft-suffix", "off" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, -1);
        CHECK(!c.draft_suffix);
        CHECK_EQ(rd.find("draft-suffix")->source, omni::DefaultSource::OptOut);
    }
    /* Legacy opt-in matching exact Qwen4 MTP policy -> legacy-optin-ignored */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--num-speculative-tokens", "2", "--draft-suffix", "on",
                               "--draft-suffix-max", "6" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, 2);
        CHECK(c.draft_suffix);
        CHECK_EQ(c.draft_suffix_max, 6);
        CHECK_EQ(rd.find("num-speculative-tokens")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd.find("draft-suffix")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd.find("draft-suffix-max")->source, omni::DefaultSource::LegacyOptinIgnored);
    }
    /* With DFlash2: Qwen4 serial MTP rule MUST NOT fire; Wave-2 DFlash2 rules stay base-default */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(df2_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, -1);
        CHECK(!c.draft_suffix);
        CHECK(!c.draft_depth_adaptive);
        CHECK_EQ(c.spec_verify_budget, 0);
        CHECK(rd.find("draft-suffix") == nullptr);
        CHECK_EQ(rd.find("draft-depth")->value, std::string("fixed"));
        CHECK_EQ(rd.find("draft-depth")->source, omni::DefaultSource::BaseDefault);
        CHECK_EQ(rd.find("spec-verify-budget")->value, std::string("0"));
    }
    /* Deterministic / cvec-capture (n_spec already forced 0) -> MUST NOT fire */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--deterministic" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(mtp_ctx, &c, &rd, empty_env);
        CHECK_EQ(c.n_spec, -1);
        CHECK(!c.draft_suffix);

        Config c2;
        REQUIRE_EQ(parse_cli({}, &c2), RAD_OK);
        c2.n_spec = 0;  /* simulates cvec capture / generator pre-pass forcing n_spec=0 */
        omni::ResolvedDefaults rd2;
        omni::resolve_auto_defaults(mtp_ctx, &c2, &rd2, empty_env);
        CHECK_EQ(c2.n_spec, 0);
        CHECK(!c2.draft_suffix);
    }
}

/* 4. Proven lossless env defaults, HC_TA24 & DF2_REPL gates, and strict No-Lossy-Defaults. */
TEST(lossless_env_reflection_hw_gates_and_no_lossy_defaults) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto df2_ctx = make_qwen4_df2_ctx();

    /* Default unset env: lossless wins ON, HC_TA24=off on BF16 HC, DF2_REPL=off on TP=2, lossy OFF */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(df2_ctx, &c, &rd, map_env({}));

        CHECK_EQ(rd.find("df2-act-q")->value, std::string("on"));
        CHECK_EQ(rd.find("df2-act-q")->source, omni::DefaultSource::DefaultOn);
        CHECK_EQ(rd.find("spechub-chain")->value, std::string("on"));
        CHECK_EQ(rd.find("spechub-chain")->source, omni::DefaultSource::DefaultOn);
        CHECK_EQ(rd.find("aql-chain")->value, std::string("on"));
        CHECK_EQ(rd.find("aql-chain")->source, omni::DefaultSource::AutoHw);
        CHECK_EQ(rd.find("hc-ta24")->value, std::string("off"));
        CHECK_EQ(rd.find("hc-ta24")->source, omni::DefaultSource::AutoModel);
        CHECK_EQ(rd.find("df2-repl")->value, std::string("off"));
        CHECK_EQ(rd.find("df2-repl")->source, omni::DefaultSource::AutoHw);

        /* Strict No-Lossy-Defaults guardrails */
        CHECK_EQ(rd.find("kv-cache-dtype")->value, std::string("bf16"));
        CHECK_EQ(rd.find("state-cache-dtype")->value, std::string("f32"));
        CHECK_EQ(rd.find("hc-quant-e4m3")->value, std::string("off"));
        CHECK_EQ(rd.find("tp-wire")->value, std::string("exact"));
        CHECK_EQ(rd.find("multilingual-guard")->value, std::string("off"));
        CHECK_EQ(rd.find("spec-online-estimator")->value, std::string("off"));
        CHECK_EQ(rd.find("draft-depth-load")->value, std::string("off"));
    }

    /* Explicit user env opt-outs & legacy opt-ins are respected without ever overriding them */
    {
        Config c;
        REQUIRE_EQ(parse_cli({}, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        const auto env = map_env({
            { "RADIANCE_DF2_ACT_Q", "0" },
            { "RADIANCE_SPECHUB_CHAIN", "1" },
            { "RADIANCE_HC_TA24", "1" },
            { "RADIANCE_DF2_REPL", "1" },
            { "RADIANCE_HC_QUANT_E4M3", "1" },
        });
        omni::resolve_auto_defaults(df2_ctx, &c, &rd, env);

        CHECK_EQ(rd.find("df2-act-q")->value, std::string("off"));
        CHECK_EQ(rd.find("df2-act-q")->source, omni::DefaultSource::OptOut);
        CHECK_EQ(rd.find("spechub-chain")->value, std::string("on"));
        CHECK_EQ(rd.find("spechub-chain")->source, omni::DefaultSource::LegacyOptinIgnored);
        CHECK_EQ(rd.find("hc-ta24")->value, std::string("on"));
        CHECK_EQ(rd.find("hc-ta24")->source, omni::DefaultSource::LegacyOptinIgnored);  /* E4M3 HC -> auto ta24=on */
        CHECK_EQ(rd.find("df2-repl")->value, std::string("on"));
        CHECK_EQ(rd.find("df2-repl")->source, omni::DefaultSource::UserOverride);
        CHECK_EQ(rd.find("hc-quant-e4m3")->value, std::string("on"));
        CHECK_EQ(rd.find("hc-quant-e4m3")->source, omni::DefaultSource::UserOverride);
    }

    /* .omni container with embedded default HATS */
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

        Config c_off;
        REQUIRE_EQ(parse_cli({ "--control-vector", "disabled" }, &c_off), RAD_OK);
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(omni_ctx, &c_off, &rd_off, map_env({}));
        CHECK_EQ(rd_off.find("control-vector")->value, std::string("disabled"));
        CHECK_EQ(rd_off.find("control-vector")->source, omni::DefaultSource::OptOut);
    }
}

/* 5. Post-vram_budget_resolve read-only VRAM advisory threshold (< 32K tokens, non-mutating). */
TEST(vram_advisory_threshold_and_readonly_non_mutation) {
    EnvGuard eg("RADIANCE_OMNI_DEFAULTS");
    eg.unset();
    const auto ctx = make_qwen4_df2_ctx();

    /* < 32768 with bf16 -> advisory emitted, kv_cache_dtype stays bf16 */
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

        /* Startup log block includes ADVISORY line */
        const std::string block = rd.format_startup_block();
        CHECK(block.find("[omni-defaults]   ADVISORY : kv-cache-dtype:") != std::string::npos);
    }
    /* Boundary: 32767 fires, 32768 does NOT fire */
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
    /* Already on i8 KV -> no advisory */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--kv-cache-dtype", "i8" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, map_env({}));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 16384, 131072, &rd));
        CHECK(rd.advisories.empty());
    }
    /* Global kill-switch --no-omni-defaults -> no advisory */
    {
        Config c;
        REQUIRE_EQ(parse_cli({ "--no-omni-defaults" }, &c), RAD_OK);
        omni::ResolvedDefaults rd;
        omni::resolve_auto_defaults(ctx, &c, &rd, map_env({}));
        CHECK(!omni::evaluate_kv_vram_advisory(c, 16384, 131072, &rd));
        CHECK(rd.advisories.empty());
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
    /* Even if a caller accidentally passes path-like strings in context labels, sanitize them! */
    ctx.container_kind = "/srv/secret/models/qwen4-test.rad";

    omni::ResolvedDefaults rd;
    omni::resolve_auto_defaults(ctx, &c, &rd, map_env({}));
    CHECK(omni::evaluate_kv_vram_advisory(c, 20480, 131072, &rd));

    const std::string rd_json_str = rd.to_json();
    /* Verify zero host filesystem paths in resolved_defaults JSON & startup block */
    for (const char* forbidden : { "/srv/", "/secret/", "/guards/", "/ckpts", "xstats.json",
                                   "qwen4_guard.bin", "qwen4-test.rad" }) {
        CHECK(rd_json_str.find(forbidden) == std::string::npos);
        CHECK(rd.format_startup_block().find(forbidden) == std::string::npos);
    }

    /* Serve through real Server::handle_server_info() to an unauthenticated read-only LAN peer */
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

    REQUIRE(rj.contains("settings"));
    const json& s = rj["settings"];
    REQUIRE(s.contains("defer-think-grammar"));
    CHECK_EQ(s["defer-think-grammar"].value("value", ""), std::string("on"));
    CHECK_EQ(s["defer-think-grammar"].value("source", ""), std::string("default-on"));
    CHECK_EQ(s["defer-think-grammar"].value("opt_out", ""), std::string("--no-defer-think-grammar"));

    REQUIRE(s.contains("draft-suffix"));
    CHECK_EQ(s["draft-suffix"].value("value", ""), std::string("on"));
    CHECK_EQ(s["draft-suffix"].value("source", ""), std::string("auto-model"));

    REQUIRE(s.contains("multilingual-guard"));
    CHECK_EQ(s["multilingual-guard"].value("value", ""), std::string("on"));
    CHECK_EQ(s["multilingual-guard"].value("source", ""), std::string("user-override"));

    REQUIRE(rj.contains("advisories"));
    REQUIRE_EQ(rj["advisories"].size(), (size_t)1);
    CHECK_EQ(rj["advisories"][0].value("key", ""), std::string("kv-cache-dtype"));
}

#else  /* !RAD_OMNI_ONLY: verify 100% stock upstream build cleanliness */

TEST(stock_build_without_rad_omni_only_keeps_upstream_defaults) {
    Config c;
    CHECK_EQ(parse_cli({}, &c), RAD_OK);
    CHECK_EQ(c.n_spec, -1);
    CHECK(!c.draft_suffix);
    CHECK_EQ(c.draft_suffix_max, 7);
    CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
    CHECK_EQ(c.state_cache_dtype, std::string("f32"));

    /* Omni-only flags are absent when compiled with -DRAD_OMNI_ONLY=OFF */
    Config c2;
    CHECK_EQ(parse_cli({ "--no-omni-defaults" }, &c2), RAD_E_INVAL);
    Config c3;
    CHECK_EQ(parse_cli({ "--no-defer-think-grammar" }, &c3), RAD_E_INVAL);
}

#endif  /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
