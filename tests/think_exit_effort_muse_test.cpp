/* think_exit_effort_muse_test.cpp -- Unit tests for v3.0.1:
 *   1. Default reasoning_effort-mapped thinking cap (clamped to max_model_len / 2), zero drift on
 *      max_tokens=16384 benchmarks, standalone & .hats integration, CLI/YAML escape hatch, and
 *      OaiRequest -> Request propagation.
 *   2. Muse Glimmer 1.5 channel-aware `to=self` -> `<|eom|>` Stage-2 think_exit tracking,
 *      multi-turn / multi-channel / speculative safety, real Vocab builder, and non-regression of
 *      Qwen `</think>`, Gemma 4, and NemoChonk `think_exit`.
 */
#include "rad_test.h"

#include "cvec.h"
#include "fleet/config.h"
#include "rad_core.h"
#include "server_fakes.h"
#include "text/tokenizer.h"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

namespace {

/* Helper to build a synthetic CastMuseChannelInfo using the real Muse Glimmer 1.5 token IDs
 * verified from Muse-Glimmer-1.5-30B-IQ8R.rad. */
struct MuseIds {
    static constexpr int32_t kEom       = 200007; /* <|eom|> */
    static constexpr int32_t kEot       = 200008; /* <|eot|> */
    static constexpr int32_t kStart     = 200022; /* <|start|> */
    static constexpr int32_t kMsg       = 200023; /* <|message|> */
    static constexpr int32_t kEq        = 41;     /* "=" */
    static constexpr int32_t kSpTo      = 328;    /* " to" */
    static constexpr int32_t kTo        = 661;    /* "to" */
    static constexpr int32_t kUser      = 1556;   /* "user" */
    static constexpr int32_t kSelf      = 2540;   /* "self" */
    static constexpr int32_t kEqSelf    = 19669;  /* "=self" */
    static constexpr int32_t kEqUser    = 76976;  /* "=user" */
    static constexpr int32_t kSpAsst    = 43910;  /* " assistant" */
    static constexpr int32_t kAsst      = 140680; /* "assistant" */
    static constexpr int32_t kSpace     = 220;    /* " " */
    static constexpr int32_t kNl        = 198;    /* "\n" */
    /* Chunked single-letter tokens + non-self tokens for adversarial framing tests */
    static constexpr int32_t kChT       = 84;
    static constexpr int32_t kChO       = 79;
    static constexpr int32_t kChS       = 83;
    static constexpr int32_t kChE       = 69;
    static constexpr int32_t kChL       = 76;
    static constexpr int32_t kChF       = 70;
    static constexpr int32_t kChI       = 73;
    static constexpr int32_t kCommentary = 50001;
    static constexpr int32_t kToolName   = 50002; /* "calculate_area" */
    static constexpr int32_t kSelfTool   = 50003; /* "_helper" */
    static constexpr int32_t kBodyTok    = 60001; /* ordinary reasoning/answer token */
};

CastMuseChannelInfo make_muse15_info() {
    CastMuseChannelInfo info;
    info.eom_tok   = MuseIds::kEom;
    info.eot_tok   = MuseIds::kEot;
    info.start_tok = MuseIds::kStart;
    info.msg_tok   = MuseIds::kMsg;
    info.header_pieces = {
        { MuseIds::kEq,     "=" },
        { MuseIds::kSpTo,   " to" },
        { MuseIds::kTo,     "to" },
        { MuseIds::kSelf,   "self" },
        { MuseIds::kEqSelf, "=self" },
        { MuseIds::kSpAsst, " assistant" },
        { MuseIds::kAsst,   "assistant" },
        { MuseIds::kSpace,  " " },
        { MuseIds::kNl,     "\n" },
        { MuseIds::kChT,    "t" },
        { MuseIds::kChO,    "o" },
        { MuseIds::kChS,    "s" },
        { MuseIds::kChE,    "e" },
        { MuseIds::kChL,    "l" },
        { MuseIds::kChF,    "f" },
        { MuseIds::kChI,    "i" },
    };
    return info;
}

#ifdef RAD_OMNI_ONLY
int parse_cli(const std::vector<std::string>& args, Config* out) {
    *out = Config{};
    std::vector<std::string> full;
    full.push_back("radiance");
    full.push_back("--model");
    full.push_back("/tmp/dummy.rad");
    full.insert(full.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (auto& s : full) argv.push_back(s.data());
    return config_parse((int) argv.size(), argv.data(), out);
}
#endif

}  /* namespace */

/* ================================================================== Feature 1 */

TEST(effort_ladder_and_half_context_clamping) {
    /* Exact ladder on large context (131072 -> half = 65536, above max 32768). */
    CHECK_EQ(cast_resolve_effort_think_cap("minimal", true,  true,  131072), 1024);
    CHECK_EQ(cast_resolve_effort_think_cap("low",     true,  true,  131072), 2048);
    CHECK_EQ(cast_resolve_effort_think_cap("medium",  true,  true,  131072), 8192);
    CHECK_EQ(cast_resolve_effort_think_cap("high",    true,  true,  131072), 16384);
    CHECK_EQ(cast_resolve_effort_think_cap("xhigh",   true,  true,  131072), 32768);
    CHECK_EQ(cast_resolve_effort_think_cap("max",     true,  true,  131072), 32768);
    CHECK_EQ(cast_resolve_effort_think_cap("none",    true,  false, 131072), 0);
    CHECK_EQ(cast_resolve_effort_think_cap("off",     true,  false, 131072), 0);
    /* Case-insensitive matching. */
    CHECK_EQ(cast_resolve_effort_think_cap("MEDIUM",  true,  true,  131072), 8192);
    CHECK_EQ(cast_resolve_effort_think_cap("XHigh",   true,  true,  131072), 32768);
    CHECK_EQ(cast_resolve_effort_think_cap("NONE",    true,  false, 131072), 0);

    /* Strict half-context clamping: 8K -> 4096, 32K -> 16384, 131K -> 32768. */
    CHECK_EQ(cast_resolve_effort_think_cap("minimal", true,  true,  8192), 1024);
    CHECK_EQ(cast_resolve_effort_think_cap("low",     true,  true,  8192), 2048);
    CHECK_EQ(cast_resolve_effort_think_cap("medium",  true,  true,  8192), 4096);
    CHECK_EQ(cast_resolve_effort_think_cap("high",    true,  true,  8192), 4096);
    CHECK_EQ(cast_resolve_effort_think_cap("xhigh",   true,  true,  8192), 4096);

    CHECK_EQ(cast_resolve_effort_think_cap("high",    true,  true,  32768), 16384);
    CHECK_EQ(cast_resolve_effort_think_cap("xhigh",   true,  true,  32768), 16384);
    CHECK_EQ(cast_resolve_effort_think_cap("max",     true,  true,  32768), 16384);

    /* Tiny context guards: never underflows or breaks tiny unit-test contexts. */
    CHECK_EQ(cast_resolve_effort_think_cap("high",    true,  true,  64), 32);
    CHECK_EQ(cast_resolve_effort_think_cap("minimal", true,  true,  16), 8);
    CHECK_EQ(cast_resolve_effort_think_cap("high",    true,  true,  2),  1);
    CHECK_EQ(cast_resolve_effort_think_cap("high",    true,  true,  1),  0);
    /* Unknown context (max_model_len == 0): unclamped ladder value. */
    CHECK_EQ(cast_resolve_effort_think_cap("medium",  true,  true,  0),  8192);

    /* Omitted max_tokens -> activates default "high" (16384) or deployment effort, clamped to ctx/2. */
    CHECK_EQ(cast_resolve_effort_think_cap("",        false, false, 32768), 16384);
    CHECK_EQ(cast_resolve_effort_think_cap("",        false, false, 8192),  4096);
    CHECK_EQ(cast_resolve_effort_think_cap("",        false, false, 131072), 16384);
    CHECK_EQ(cast_resolve_effort_think_cap("medium",  false, false, 32768), 8192);
    CHECK_EQ(cast_resolve_effort_think_cap("none",    false, false, 32768), 0);

    /* Explicit max_tokens + omitted reasoning_effort -> 0 (no cap, preserves benchmark parity). */
    CHECK_EQ(cast_resolve_effort_think_cap("",        false, true,  32768), 0);
    CHECK_EQ(cast_resolve_effort_think_cap("high",    false, true,  32768), 0);
    CHECK_EQ(cast_resolve_effort_think_cap("medium",  false, true,  8192),  0);

    /* Escape hatch disabled (cap_enabled == false) -> always 0. */
    CHECK_EQ(cast_resolve_effort_think_cap("low",     true,  false, 32768, false), 0);
    CHECK_EQ(cast_resolve_effort_think_cap("",        false, false, 32768, false), 0);

    /* Custom unknown effort word: no invented cap if max_tokens explicit; high safety cap if omitted. */
    CHECK_EQ(cast_resolve_effort_think_cap("turbo",   true,  true,  32768), 0);
    CHECK_EQ(cast_resolve_effort_think_cap("turbo",   true,  false, 32768), 16384);
}

TEST(zero_benchmark_drift_16384_32768_reserve_2048) {
    /* Standard benchmark setup: max_tokens=16384, max_model_len=32768, reserve_output_tokens=2048,
     * ramp_tokens=256, min_think_tokens=2048, max_think_tokens=0.
     * Existing reserve ceiling closes at 14336 < eff_cap=16384 -> 100% bit-identical! */
    CastThinkExitConfig base{};
    base.enabled               = true;
    base.min_think_tokens      = 2048;
    base.pid_gate_index        = -1;
    base.max_think_tokens      = 0;
    base.reserve_output_tokens = 2048;
    base.ramp_tokens           = 256;
    base.bias_start            = 2.0f;
    base.bias_max              = 15.0f;
    base.sanitize();

    const int32_t cap_omitted = cast_resolve_effort_think_cap("",      false, true, 32768);
    const int32_t cap_high    = cast_resolve_effort_think_cap("high",  true,  true, 32768);
    const int32_t cap_xhigh   = cast_resolve_effort_think_cap("xhigh", true,  true, 32768);
    CHECK_EQ(cap_omitted, 0);
    CHECK_EQ(cap_high,    16384);
    CHECK_EQ(cap_xhigh,   16384);

    const CastThinkExitConfig cfg_omitted = cast_think_exit_apply_effort_cap(base, cap_omitted);
    const CastThinkExitConfig cfg_high    = cast_think_exit_apply_effort_cap(base, cap_high);
    const CastThinkExitConfig cfg_xhigh   = cast_think_exit_apply_effort_cap(base, cap_xhigh);

    for (int64_t t = 0; t <= 14500; ++t) {
        float p0 = -1.0f, p1 = -1.0f, p2 = -1.0f, p3 = -1.0f;
        const float b0 = cast_think_exit_boost(base,        true, t, 0.0f, 1.0f, t, 16384, &p0);
        const float b1 = cast_think_exit_boost(cfg_omitted, true, t, 0.0f, 1.0f, t, 16384, &p1);
        const float b2 = cast_think_exit_boost(cfg_high,    true, t, 0.0f, 1.0f, t, 16384, &p2);
        const float b3 = cast_think_exit_boost(cfg_xhigh,   true, t, 0.0f, 1.0f, t, 16384, &p3);
        CHECK_EQ(b1, b0);
        CHECK_EQ(p1, p0);
        CHECK_EQ(b2, b0);
        CHECK_EQ(p2, p0);
        CHECK_EQ(b3, b0);
        CHECK_EQ(p3, p0);
    }
    /* Verify force_close hits right at 14336 (16384 - 2048). */
    float p_at_14079 = 0.0f, p_at_14080 = 0.0f, p_at_14336 = 0.0f;
    CHECK_EQ(cast_think_exit_boost(cfg_high, true, 14079, 0.0f, 1.0f, 14079, 16384, &p_at_14079), 0.0f);
    CHECK(cast_think_exit_boost(cfg_high, true, 14080, 0.0f, 1.0f, 14080, 16384, &p_at_14080) > 0.0f);
    CHECK(p_at_14080 < 0.01f);
    CHECK(cast_think_exit_boost(cfg_high, true, 14336, 0.0f, 1.0f, 14336, 16384, &p_at_14336) >= 14.99f);
    CHECK(p_at_14336 >= 1.0f - 1e-6f);
}

TEST(effort_cap_ramp_with_and_without_hats) {
    /* 1. .hats with min_think_tokens=2048, max_think_tokens=0, reserve=2048:
     *    explicit reasoning_effort="minimal" (1024) must clamp min_think_tokens to 1024 so
     *    the smooth ramp triggers at t=1024 and force-closes at t=1280. */
    CastThinkExitConfig hats_cfg{};
    hats_cfg.enabled               = true;
    hats_cfg.min_think_tokens      = 2048;
    hats_cfg.pid_gate_index        = -1;
    hats_cfg.max_think_tokens      = 0;
    hats_cfg.reserve_output_tokens = 2048;
    hats_cfg.ramp_tokens           = 256;
    hats_cfg.bias_start            = 2.0f;
    hats_cfg.bias_max              = 15.0f;
    hats_cfg.sanitize();

    const CastThinkExitConfig eff_min = cast_think_exit_apply_effort_cap(hats_cfg, 1024);
    CHECK_EQ(eff_min.max_think_tokens, 1024);
    CHECK_EQ(eff_min.min_think_tokens, 1024);
    CHECK_EQ(eff_min.ramp_tokens, 256);
    float prog = 0.0f;
    CHECK_EQ(cast_think_exit_boost(eff_min, true, 1023, 0.0f, 1.0f, 1023, 32768, &prog), 0.0f);
    CHECK_EQ(cast_think_exit_boost(eff_min, true, 1024, 0.0f, 1.0f, 1024, 32768, &prog), 2.0f);
    CHECK(prog < 0.01f);
    CHECK(std::fabs(cast_think_exit_boost(eff_min, true, 1152, 0.0f, 1.0f, 1152, 32768, &prog) - 8.5f) < 1e-4f);
    CHECK_EQ(cast_think_exit_boost(eff_min, true, 1280, 0.0f, 1.0f, 1280, 32768, &prog), 15.0f);
    CHECK(prog >= 1.0f - 1e-6f);

    /* Tighter .hats ceiling (e.g. routine_max_think_tokens=1536) is preserved under looser cap 2048. */
    CastThinkExitConfig tight_hats = hats_cfg;
    tight_hats.max_think_tokens = 1536;
    tight_hats.min_think_tokens = 1536;
    const CastThinkExitConfig kept = cast_think_exit_apply_effort_cap(tight_hats, 2048);
    CHECK_EQ(kept.max_think_tokens, 1536);

    /* 2. Standalone (no .hats loaded): cast_think_exit_make_effort_only_config. */
    const CastThinkExitConfig solo = cast_think_exit_make_effort_only_config(8192);
    CHECK(solo.enabled);
    CHECK_EQ(solo.pid_gate_index, -1);
    CHECK_EQ(solo.max_think_tokens, 8192);
    CHECK_EQ(solo.ramp_tokens, 256);
    CHECK_EQ(cast_think_exit_boost(solo, true, 8191, 0.0f, 1.0f, 8191, 65536, &prog), 0.0f);
    CHECK_EQ(cast_think_exit_boost(solo, true, 8192, 0.0f, 1.0f, 8192, 65536, &prog), 2.0f);
    CHECK_EQ(cast_think_exit_boost(solo, true, 8448, 0.0f, 1.0f, 8448, 65536, &prog), 15.0f);
    CHECK(prog >= 1.0f - 1e-6f);

    /* 3. Tiny context (max_model_len=32 -> eff_cap=16): ramp scales cleanly so exit completes < 32. */
    const int32_t tiny_cap = cast_resolve_effort_think_cap("high", true, true, 32);
    CHECK_EQ(tiny_cap, 16);
    const CastThinkExitConfig tiny = cast_think_exit_make_effort_only_config(tiny_cap);
    CHECK_EQ(tiny.max_think_tokens, 16);
    CHECK_EQ(tiny.ramp_tokens, 4);
    CHECK_EQ(cast_think_exit_boost(tiny, true, 15, 0.0f, 1.0f, 15, 32, &prog), 0.0f);
    CHECK_EQ(cast_think_exit_boost(tiny, true, 16, 0.0f, 1.0f, 16, 32, &prog), 2.0f);
    CHECK_EQ(cast_think_exit_boost(tiny, true, 20, 0.0f, 1.0f, 20, 32, &prog), 15.0f);
    CHECK(prog >= 1.0f - 1e-6f);
}

#ifdef RAD_OMNI_ONLY
TEST(cli_and_yaml_escape_hatch_hats_effort_think_cap) {
    Config c{};
    CHECK_EQ(parse_cli({}, &c), RAD_OK);
    CHECK(c.hats_effort_think_cap);

    for (const char* off_val : { "off", "0", "false", "no", "OFF" }) {
        Config co{};
        CHECK_EQ(parse_cli({ "--hats-effort-think-cap", off_val }, &co), RAD_OK);
        CHECK(!co.hats_effort_think_cap);
        CHECK(co.given.count("--hats-effort-think-cap") == 1u);
    }
    for (const char* on_val : { "on", "1", "true", "yes", "ON" }) {
        Config cn{};
        CHECK_EQ(parse_cli({ "--hats-effort-think-cap", on_val }, &cn), RAD_OK);
        CHECK(cn.hats_effort_think_cap);
    }
    Config bad{};
    CHECK_EQ(parse_cli({ "--hats-effort-think-cap", "bogus" }, &bad), RAD_E_INVAL);

    /* YAML round-trip via fleet::parse. */
    const std::string yaml =
        "models:\n"
        "  m:\n"
        "    model: /tmp/dummy.rad\n"
        "    hats-effort-think-cap: false\n";
    fleet::FleetConfig fc{};
    CHECK_EQ(fleet::parse(yaml, "<test>", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 1u);
    CHECK(!fc.models[0].cfg.hats_effort_think_cap);
}
#endif

TEST(oai_parse_and_server_propagate_explicit_max_tokens_and_effort) {
    Fixture f;
    OaiLimits lim;
    lim.max_ctx = 32768;

    auto parse_ok = [&](const std::string& extra) -> OaiRequest {
        std::string body = R"({"messages":[{"role":"user","content":"hi"}])";
        if (!extra.empty()) body += "," + extra;
        body += "}";
        OaiRequest r;
        ApiError e;
        const int st = parse_chat_request(body, f.odeps(), lim, &r, &e);
        CHECK_EQ(st, RAD_OK);
        return r;
    };

    /* Omitted max_tokens & omitted reasoning_effort */
    {
        const OaiRequest r = parse_ok("");
        CHECK(!r.max_tokens_explicit);
        CHECK(!r.reasoning_effort_explicit);
        CHECK(r.reasoning_effort.empty());
    }
    /* Explicit max_tokens / max_completion_tokens vs n_predict: -1 */
    {
        const OaiRequest r1 = parse_ok(R"("max_tokens":16384)");
        CHECK(r1.max_tokens_explicit);
        CHECK_EQ(r1.max_tokens, 16384);
        CHECK(!r1.reasoning_effort_explicit);

        const OaiRequest r2 = parse_ok(R"("max_completion_tokens":4096)");
        CHECK(r2.max_tokens_explicit);
        CHECK_EQ(r2.max_tokens, 4096);

        const OaiRequest r3 = parse_ok(R"("n_predict":-1)");
        CHECK(!r3.max_tokens_explicit);
    }
    /* Explicit reasoning_effort via all 3 spellings */
    {
        const OaiRequest r1 = parse_ok(R"("reasoning_effort":"medium","max_tokens":16384)");
        CHECK(r1.max_tokens_explicit);
        CHECK(r1.reasoning_effort_explicit);
        CHECK_EQ(r1.reasoning_effort, std::string("medium"));

        const OaiRequest r2 = parse_ok(R"("reasoning":{"effort":"low"})");
        CHECK(!r2.max_tokens_explicit);
        CHECK(r2.reasoning_effort_explicit);
        CHECK_EQ(r2.reasoning_effort, std::string("low"));

        const OaiRequest r3 = parse_ok(R"("chat_template_kwargs":{"reasoning_effort":"xhigh"})");
        CHECK(r3.reasoning_effort_explicit);
        CHECK_EQ(r3.reasoning_effort, std::string("xhigh"));
    }
    /* "minimal", "none", "off" preserve template_kwargs contract while reporting exact effort */
    {
        const OaiRequest rm = parse_ok(R"("reasoning_effort":"minimal")");
        CHECK(rm.reasoning_effort_explicit);
        CHECK_EQ(rm.reasoning_effort, std::string("minimal"));
        CHECK(!f.tmpl.last_opt.template_kwargs.count("reasoning_effort"));

        const OaiRequest rn = parse_ok(R"("reasoning_effort":"none")");
        CHECK(rn.reasoning_effort_explicit);
        CHECK_EQ(rn.reasoning_effort, std::string("none"));

        const OaiRequest ro = parse_ok(R"("reasoning_effort":"off")");
        CHECK(ro.reasoning_effort_explicit);
        CHECK_EQ(ro.reasoning_effort, std::string("none"));
    }
    /* reasoning_effort_map mapping BOTH kwarg AND top-level to off-word ("none") propagates cleanly */
    {
        OaiLimits mlim = lim;
        mlim.reasoning_effort_map = { { "max", "none" } };
        OaiRequest r1, r2;
        ApiError e;
        CHECK_EQ(parse_chat_request(
                     R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"max"}})",
                     f.odeps(), mlim, &r1, &e),
                 RAD_OK);
        CHECK(r1.reasoning_effort_explicit);
        CHECK_EQ(r1.reasoning_effort, std::string("none"));
        CHECK_EQ(cast_resolve_effort_think_cap(r1.reasoning_effort, r1.reasoning_effort_explicit,
                                               r1.max_tokens_explicit, 32768), 0);

        CHECK_EQ(parse_chat_request(
                     R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"max"})",
                     f.odeps(), mlim, &r2, &e),
                 RAD_OK);
        CHECK(r2.reasoning_effort_explicit);
        CHECK_EQ(r2.reasoning_effort, std::string("none"));
        CHECK_EQ(cast_resolve_effort_think_cap(r2.reasoning_effort, r2.reasoning_effort_explicit,
                                               r2.max_tokens_explicit, 32768), 0);
    }
    /* Case-insensitive "OFF" normalization and raw chat_template_kwargs off-words with empty map */
    {
        const OaiRequest ro = parse_ok(R"("reasoning_effort":"OFF")");
        CHECK(ro.reasoning_effort_explicit);
        CHECK_EQ(ro.reasoning_effort, std::string("none"));

        const OaiRequest rkn = parse_ok(R"("chat_template_kwargs":{"reasoning_effort":"none"})");
        CHECK(rkn.reasoning_effort_explicit);
        CHECK_EQ(rkn.reasoning_effort, std::string("none"));

        const OaiRequest rkm = parse_ok(R"("chat_template_kwargs":{"reasoning_effort":"minimal"})");
        CHECK(rkm.reasoning_effort_explicit);
        CHECK_EQ(rkm.reasoning_effort, std::string("minimal"));
    }
    /* Deployment default_reasoning_effort does NOT flip reasoning_effort_explicit on,
     * and preserves "none" / "minimal" when max_tokens is omitted. */
    {
        OaiLimits dlim = lim;
        dlim.default_reasoning_effort = "medium";
        OaiRequest r;
        ApiError e;
        CHECK_EQ(parse_chat_request(
                     R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":16384})",
                     f.odeps(), dlim, &r, &e),
                 RAD_OK);
        CHECK(r.max_tokens_explicit);
        CHECK(!r.reasoning_effort_explicit);
        CHECK_EQ(r.reasoning_effort, std::string("medium"));

        OaiLimits nlim = lim;
        nlim.default_reasoning_effort = "none";
        OaiRequest rn;
        CHECK_EQ(parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}]})",
                                    f.odeps(), nlim, &rn, &e),
                 RAD_OK);
        CHECK(!rn.max_tokens_explicit);
        CHECK(!rn.reasoning_effort_explicit);
        CHECK_EQ(rn.reasoning_effort, std::string("none"));
        CHECK_EQ(cast_resolve_effort_think_cap(rn.reasoning_effort, rn.reasoning_effort_explicit,
                                               rn.max_tokens_explicit, 32768), 0);

        OaiLimits mlim = lim;
        mlim.default_reasoning_effort = "minimal";
        OaiRequest rm;
        CHECK_EQ(parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}]})",
                                    f.odeps(), mlim, &rm, &e),
                 RAD_OK);
        CHECK(!rm.max_tokens_explicit);
        CHECK(!rm.reasoning_effort_explicit);
        CHECK_EQ(rm.reasoning_effort, std::string("minimal"));
        CHECK_EQ(cast_resolve_effort_think_cap(rm.reasoning_effort, rm.reasoning_effort_explicit,
                                               rm.max_tokens_explicit, 32768), 1024);
    }

    /* End-to-end Server -> Request propagation across Chat, Responses, and Anthropic endpoints. */
    {
        Fixture sf(Fixture::Tweak{ [](ServerOptions&, Deps& d) {
            d.control_vector.available   = [] { return true; };
            d.control_vector.get_default = [] { return true; };
            d.control_vector.has_cast    = [] { return true; };
        } });
        sf.sched.reply = "ok";
        const HttpResponse resp = sf.post(
            "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","control_vector":false})");
        CHECK_EQ(resp.status, 200);
        REQUIRE(!sf.sched.seen.empty());
        const Request& rq = sf.sched.seen.back();
        CHECK(!rq.max_tokens_explicit);
        CHECK(rq.reasoning_effort_explicit);
        CHECK_EQ(rq.reasoning_effort, std::string("low"));
        CHECK(rq.cvec_explicit_off);

        /* /v1/responses with max_output_tokens + reasoning.effort */
        const HttpResponse rresp = sf.post(
            "/v1/responses",
            R"({"input":"hi","max_output_tokens":4096,"reasoning":{"effort":"medium"}})");
        CHECK_EQ(rresp.status, 200);
        const Request& rrq = sf.sched.seen.back();
        CHECK(rrq.max_tokens_explicit);
        CHECK(rrq.reasoning_effort_explicit);
        CHECK_EQ(rrq.reasoning_effort, std::string("medium"));
        CHECK(!rrq.cvec_explicit_off);

        /* /v1/messages (Anthropic) with explicit max_tokens + omitted reasoning_effort */
        const HttpResponse aresp = sf.post(
            "/v1/messages",
            R"({"model":"test-model","max_tokens":1024,"messages":[{"role":"user","content":"hi"}]})");
        CHECK_EQ(aresp.status, 200);
        const Request& arq = sf.sched.seen.back();
        CHECK(arq.max_tokens_explicit);
        CHECK(!arq.reasoning_effort_explicit);
    }
}

/* ================================================================== Feature 2 (Muse 1.5) */

TEST(muse15_channel_state_and_think_exit_eom) {
    const CastMuseChannelInfo info = make_muse15_info();
    REQUIRE(info.valid());

    /* Prompt ends at `<|start|>assistant` (Muse generation prompt). */
    const std::vector<int32_t> prompt = {
        MuseIds::kStart, MuseIds::kUser, MuseIds::kMsg, MuseIds::kBodyTok, MuseIds::kEot,
        MuseIds::kStart, MuseIds::kAsst,
    };

    CastThinkExitConfig cfg{};
    cfg.enabled          = true;
    cfg.min_think_tokens = 4;
    cfg.pid_gate_index   = -1;
    cfg.max_think_tokens = 10;
    cfg.ramp_tokens      = 4;
    cfg.bias_start       = 2.0f;
    cfg.bias_max         = 14.0f;
    cfg.sanitize();

    /* 1. All legal `to=self<|message|>` tokenizations enter InSelf cleanly:
     *    (a) ` to` + `=self` + `<|message|>` (real Muse BPE merge),
     *    (b) ` to` + `=` + `self` + `<|message|>`,
     *    (c) `to` + `=` + `self` + `<|message|>`,
     *    (d) chunked char-by-char `t` + `o` + `=` + `s` + `e` + `l` + `f` + `<|message|>`,
     *    (e) repeated `<|start|>assistant to=self<|message|>`. */
    const std::vector<std::vector<int32_t>> self_headers = {
        { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg },
        { MuseIds::kSpTo, MuseIds::kEq, MuseIds::kSelf, MuseIds::kMsg },
        { MuseIds::kTo,   MuseIds::kEq, MuseIds::kSelf, MuseIds::kMsg },
        { MuseIds::kSpace, MuseIds::kChT, MuseIds::kChO, MuseIds::kEq,
          MuseIds::kChS, MuseIds::kChE, MuseIds::kChL, MuseIds::kChF, MuseIds::kMsg },
        { MuseIds::kStart, MuseIds::kAsst, MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg },
    };
    for (const auto& hdr : self_headers) {
        std::vector<int32_t> out = hdr;
        /* Below ceiling (9 body tokens < 10): no action. */
        out.insert(out.end(), 9, MuseIds::kBodyTok);
        std::vector<CastThinkExitRowAction> acts;
        bool in_self = false;
        int64_t body = -1;
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, prompt, out, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self, &body));
        CHECK(in_self);
        CHECK_EQ(body, 9);
        CHECK(acts.empty());

        /* At ceiling (10 body tokens): soft boost on exact `<|eom|>` (200007). */
        out.push_back(MuseIds::kBodyTok);
        acts.clear();
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, prompt, out, 0.0f, 1.0f, 1024,
                                             7, 1, nullptr, 0, nullptr, false,
                                             &acts, &in_self, &body));
        CHECK(in_self);
        CHECK_EQ(body, 10);
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].row, 7);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);
        CHECK(!acts[0].force);
        CHECK(std::fabs(acts[0].boost - 2.0f) < 1e-4f);

        /* Mid-ramp (12 body tokens -> progress=0.5 -> boost=8.0). */
        out.insert(out.end(), 2, MuseIds::kBodyTok);
        acts.clear();
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, prompt, out, 0.0f, 1.0f, 1024,
                                             0, 1, nullptr, 0, nullptr, false,
                                             &acts, &in_self, &body));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);
        CHECK(!acts[0].force);
        CHECK(std::fabs(acts[0].boost - 8.0f) < 1e-4f);

        /* Full progress (14 body tokens -> deterministic force_close on `<|eom|>`). */
        out.insert(out.end(), 2, MuseIds::kBodyTok);
        acts.clear();
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, prompt, out, 0.0f, 1.0f, 1024,
                                             0, 1, nullptr, 0, nullptr, false,
                                             &acts, &in_self, &body));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);
        CHECK(acts[0].force);
        CHECK_EQ(acts[0].boost, 0.0f);

        /* Immediately upon emitting `<|eom|>`, `in_self` flips false and NEVER biases `<|eom|>`
         * during `<|start|>assistant to=user<|message|>...` or ATEM tool calls! */
        out.push_back(MuseIds::kEom);
        acts.clear();
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, prompt, out, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self, &body));
        CHECK(!in_self);
        CHECK(acts.empty());

        /* Transition into `to=user<|message|>` + 50 answer tokens: ZERO bias, ZERO force! */
        out.push_back(MuseIds::kStart);
        out.push_back(MuseIds::kAsst);
        out.push_back(MuseIds::kSpTo);
        out.push_back(MuseIds::kEqUser);
        out.push_back(MuseIds::kMsg);
        out.insert(out.end(), 50, MuseIds::kBodyTok);
        /* Even a stray `<|message|>` inside `to=user` body MUST NOT flip `in_self` on! */
        out.push_back(MuseIds::kMsg);
        out.insert(out.end(), 10, MuseIds::kBodyTok);
        acts.clear();
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, prompt, out, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self, &body));
        CHECK(!in_self);
        CHECK(acts.empty());
    }

    /* 2. Non-self channels NEVER enter InSelf and NEVER bias `<|eom|>`:
     *    to=user, to=commentary, to=<tool>, to=self_helper, to=selfie, `to=self <extra>`. */
    const std::vector<std::vector<int32_t>> non_self_headers = {
        { MuseIds::kSpTo, MuseIds::kEqUser, MuseIds::kMsg },
        { MuseIds::kSpTo, MuseIds::kEq, MuseIds::kUser, MuseIds::kMsg },
        { MuseIds::kSpTo, MuseIds::kEq, MuseIds::kCommentary, MuseIds::kMsg },
        { MuseIds::kSpTo, MuseIds::kEq, MuseIds::kToolName, MuseIds::kMsg },
        { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kSelfTool, MuseIds::kMsg },
        { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kChI, MuseIds::kChE, MuseIds::kMsg },
        { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kSpace, MuseIds::kMsg },
    };
    for (const auto& nh : non_self_headers) {
        std::vector<int32_t> out = nh;
        out.insert(out.end(), 30, MuseIds::kBodyTok);
        std::vector<CastThinkExitRowAction> acts;
        bool in_self = true;
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, prompt, out, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self));
        CHECK(!in_self);
        CHECK(acts.empty());
    }
}

TEST(muse15_multiturn_multichannel_continuation_and_speculative) {
    const CastMuseChannelInfo info = make_muse15_info();
    CastThinkExitConfig cfg{};
    cfg.enabled          = true;
    cfg.min_think_tokens = 0;
    cfg.pid_gate_index   = -1;
    cfg.max_think_tokens = 8;
    cfg.ramp_tokens      = 4;
    cfg.bias_start       = 2.0f;
    cfg.bias_max         = 14.0f;
    cfg.sanitize();

    /* 1. Multi-turn prompt carrying a completed Turn-1 `to=self<|message|>...<|eom|>` followed by
     *    Turn-2 `<|start|>assistant` resets cleanly to Header with self_body == 0. */
    std::vector<int32_t> mt_prompt = {
        MuseIds::kStart, MuseIds::kUser, MuseIds::kMsg, MuseIds::kBodyTok, MuseIds::kEot,
        MuseIds::kStart, MuseIds::kAsst, MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg,
    };
    mt_prompt.insert(mt_prompt.end(), 50, MuseIds::kBodyTok);
    mt_prompt.push_back(MuseIds::kEom);
    mt_prompt.push_back(MuseIds::kStart);
    mt_prompt.push_back(MuseIds::kAsst);
    mt_prompt.push_back(MuseIds::kSpTo);
    mt_prompt.push_back(MuseIds::kEqUser);
    mt_prompt.push_back(MuseIds::kMsg);
    mt_prompt.push_back(MuseIds::kBodyTok);
    mt_prompt.push_back(MuseIds::kEot);
    mt_prompt.push_back(MuseIds::kStart);
    mt_prompt.push_back(MuseIds::kUser);
    mt_prompt.push_back(MuseIds::kMsg);
    mt_prompt.push_back(MuseIds::kBodyTok);
    mt_prompt.push_back(MuseIds::kEot);
    mt_prompt.push_back(MuseIds::kStart);
    mt_prompt.push_back(MuseIds::kAsst);

    {
        std::vector<int32_t> out = { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg,
                                     MuseIds::kBodyTok, MuseIds::kBodyTok };
        std::vector<CastThinkExitRowAction> acts;
        bool in_self = false;
        int64_t body = -1;
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, mt_prompt, out, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self, &body));
        CHECK(in_self);
        CHECK_EQ(body, 2); /* Turn-1's 50 tokens did NOT leak into Turn-2! */
    }

    /* 2. Prompt ending in `to=user<|message|>` (`enable_thinking=false && !tools`): stays InOther! */
    std::vector<int32_t> no_think_prompt = mt_prompt;
    no_think_prompt.push_back(MuseIds::kSpTo);
    no_think_prompt.push_back(MuseIds::kEqUser);
    no_think_prompt.push_back(MuseIds::kMsg);
    {
        std::vector<int32_t> out(20, MuseIds::kBodyTok);
        std::vector<CastThinkExitRowAction> acts;
        bool in_self = true;
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, no_think_prompt, out, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self));
        CHECK(!in_self);
        CHECK(acts.empty());
    }

    /* 3. Continuation prompt inside `to=self<|message|>...`: starts directly in InSelf! */
    std::vector<int32_t> cont_self_prompt = mt_prompt;
    cont_self_prompt.push_back(MuseIds::kSpTo);
    cont_self_prompt.push_back(MuseIds::kEqSelf);
    cont_self_prompt.push_back(MuseIds::kMsg);
    cont_self_prompt.push_back(MuseIds::kBodyTok);
    {
        std::vector<int32_t> out(8, MuseIds::kBodyTok);
        std::vector<CastThinkExitRowAction> acts;
        bool in_self = false;
        int64_t body = -1;
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, cont_self_prompt, out, 0.0f, 1.0f, 1024,
                                             0, 1, nullptr, 0, nullptr, false,
                                             &acts, &in_self, &body));
        CHECK(in_self);
        CHECK_EQ(body, 8);
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);
    }

    /* 4. Same-turn multi-channel: to=self (5 tok) -> <|eom|> -> to=commentary -> <|eom|> -> to=self (3 tok):
     *    re-enters InSelf with cumulative 8 tokens (loop-proof!), never fires during commentary or tool. */
    {
        std::vector<int32_t> out = { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg };
        out.insert(out.end(), 5, MuseIds::kBodyTok);
        out.push_back(MuseIds::kEom);
        out.push_back(MuseIds::kStart);
        out.push_back(MuseIds::kAsst);
        out.push_back(MuseIds::kSpTo);
        out.push_back(MuseIds::kEq);
        out.push_back(MuseIds::kCommentary);
        out.push_back(MuseIds::kMsg);
        out.insert(out.end(), 20, MuseIds::kBodyTok);
        /* Inside commentary: must NOT fire. */
        std::vector<CastThinkExitRowAction> acts;
        bool in_self = true;
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, mt_prompt, out, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self));
        CHECK(!in_self);
        /* Re-enter to=self: 5 + 3 == 8 -> triggers cleanly! */
        out.push_back(MuseIds::kEom);
        out.push_back(MuseIds::kStart);
        out.push_back(MuseIds::kAsst);
        out.push_back(MuseIds::kSpTo);
        out.push_back(MuseIds::kEqSelf);
        out.push_back(MuseIds::kMsg);
        out.insert(out.end(), 3, MuseIds::kBodyTok);
        acts.clear();
        int64_t body = 0;
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, mt_prompt, out, 0.0f, 1.0f, 1024,
                                             0, 1, nullptr, 0, nullptr, false,
                                             &acts, &in_self, &body));
        CHECK(in_self);
        CHECK_EQ(body, 8);
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);
    }

    /* 5. Speculative chain crossing `<|eom|>` into `to=user`:
     *    base at self_body=8; draft = [body, <|eom|>, <|start|>, assistant, to, =user, <|message|>].
     *    Rows 0 (self_body=8) and 1 (self_body=9) get boost on `<|eom|>`; rows 2..7 (post-`<|eom|>`) get NONE! */
    {
        std::vector<int32_t> out = { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg };
        out.insert(out.end(), 8, MuseIds::kBodyTok);
        const int32_t draft[6] = {
            MuseIds::kBodyTok, MuseIds::kEom, MuseIds::kStart,
            MuseIds::kAsst, MuseIds::kSpTo, MuseIds::kEqUser,
        };
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, mt_prompt, out, 0.0f, 1.0f, 1024,
                                             10, 7, draft, 6, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 2u);
        CHECK_EQ(acts[0].row, 10);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);
        CHECK_EQ(acts[1].row, 11);
        CHECK_EQ(acts[1].tok, MuseIds::kEom);
        CHECK(acts[1].boost > acts[0].boost);
    }

    /* 6. Speculative tree with two branches from base (self_body=11):
     *    node 1 (parent 0): body (self_body=12 -> force_close!)
     *    node 2 (parent 0): <|eom|> (exits InSelf -> NO action!)
     *    node 3 (parent 2): <|start|> (Header -> NO action!) */
    {
        std::vector<int32_t> out = { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg };
        out.insert(out.end(), 11, MuseIds::kBodyTok);
        const int32_t draft[3]  = { MuseIds::kBodyTok, MuseIds::kEom, MuseIds::kStart };
        const int32_t parent[3] = { 0, 0, 2 };
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, mt_prompt, out, 0.0f, 1.0f, 1024,
                                             0, 4, draft, 3, parent, true, &acts));
        REQUIRE_EQ(acts.size(), 2u);
        CHECK_EQ(acts[0].row, 0);
        CHECK(!acts[0].force);
        CHECK_EQ(acts[1].row, 1);
        CHECK(acts[1].force);
        CHECK_EQ(acts[1].tok, MuseIds::kEom);
    }

    /* 7. Partial channel headers across prompt/output boundary (P1-4):
     *    - `...<|start|>assistant to=self` + output `<|message|>` -> enters InSelf!
     *    - `...<|start|>assistant to=` + output `self<|message|>` -> enters InSelf!
     *    - `...<|start|>user` + output ` to=self<|message|>` -> stays InOther!
     *    - `...<|start|>assistant to=tool` + output `<|message|>` -> stays InOther! */
    {
        std::vector<int32_t> p_self_hdr = mt_prompt;
        p_self_hdr.push_back(MuseIds::kSpTo);
        p_self_hdr.push_back(MuseIds::kEqSelf);
        std::vector<int32_t> out = { MuseIds::kMsg };
        out.insert(out.end(), 8, MuseIds::kBodyTok);
        std::vector<CastThinkExitRowAction> acts;
        bool in_self = false;
        int64_t body = -1;
        CastMuseChannelState::State base_st = CastMuseChannelState::Header;
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, p_self_hdr, out, 0.0f, 1.0f, 1024,
                                             0, 1, nullptr, 0, nullptr, false,
                                             &acts, &in_self, &body, &base_st));
        CHECK(in_self);
        CHECK_EQ(body, 8);
        CHECK_EQ((int) base_st, (int) CastMuseChannelState::InSelf);
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);

        std::vector<int32_t> p_to_eq = mt_prompt;
        p_to_eq.push_back(MuseIds::kSpTo);
        p_to_eq.push_back(MuseIds::kEq);
        std::vector<int32_t> out2 = { MuseIds::kSelf, MuseIds::kMsg };
        out2.insert(out2.end(), 8, MuseIds::kBodyTok);
        acts.clear();
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, p_to_eq, out2, 0.0f, 1.0f, 1024,
                                             0, 1, nullptr, 0, nullptr, false,
                                             &acts, &in_self, &body, &base_st));
        CHECK(in_self);
        CHECK_EQ(body, 8);

        std::vector<int32_t> p_user_hdr = { MuseIds::kStart, MuseIds::kUser };
        std::vector<int32_t> out3 = { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg };
        out3.insert(out3.end(), 20, MuseIds::kBodyTok);
        acts.clear();
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, p_user_hdr, out3, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self, &body, &base_st));
        CHECK(!in_self);
        CHECK_EQ((int) base_st, (int) CastMuseChannelState::InOther);
        CHECK(acts.empty());

        std::vector<int32_t> p_tool_hdr = mt_prompt;
        p_tool_hdr.push_back(MuseIds::kSpTo);
        p_tool_hdr.push_back(MuseIds::kEq);
        p_tool_hdr.push_back(MuseIds::kToolName);
        std::vector<int32_t> out4 = { MuseIds::kMsg };
        out4.insert(out4.end(), 20, MuseIds::kBodyTok);
        acts.clear();
        CHECK(!cast_think_exit_plan_rows_muse(cfg, info, p_tool_hdr, out4, 0.0f, 1.0f, 1024,
                                              0, 1, nullptr, 0, nullptr, false,
                                              &acts, &in_self, &body, &base_st));
        CHECK(!in_self);
        CHECK_EQ((int) base_st, (int) CastMuseChannelState::InOther);
        CHECK(acts.empty());
    }

    /* 8. Deep speculative tree (>64 nodes) preserves root `<|eom|>` transition without truncation. */
    {
        std::vector<int32_t> out = { MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg };
        out.insert(out.end(), 12, MuseIds::kBodyTok);
        constexpr int kDeep = 70;
        std::vector<int32_t> draft(kDeep, MuseIds::kBodyTok);
        std::vector<int32_t> parent(kDeep);
        draft[0] = MuseIds::kEom; /* root draft token exits InSelf! */
        for (int i = 0; i < kDeep; ++i) parent[i] = i;
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows_muse(cfg, info, mt_prompt, out, 0.0f, 1.0f, 1024,
                                             0, kDeep + 1, draft.data(), kDeep, parent.data(),
                                             true, &acts));
        /* Only row 0 (pre-`<|eom|>`) should act; leaf row 70 must still see root `<|eom|>`! */
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].row, 0);
        CHECK(acts[0].force);
    }
}

TEST(muse15_vocab_builder_resolves_bytelevel_header_pieces) {
    /* Build a minimal ByteLevel BPE Vocab mimicking Muse Glimmer 1.5 tokens. */
    VocabBuild b;
    b.kind = RAD_TOK_BPE;
    b.tokens = {
        "<|eom|>",        /* 0 */
        "<|eot|>",        /* 1 */
        "<|start|>",      /* 2 */
        "<|message|>",    /* 3 */
        "\xC4\xA0to",     /* 4: ByteLevel " to" (Ġto) */
        "to",             /* 5 */
        "=",              /* 6 */
        "self",           /* 7 */
        "=self",          /* 8 */
        "user",           /* 9 */
        "=user",          /* 10 */
        "assistant",      /* 11 */
        "\xC4\xA0""assistant", /* 12: " assistant" */
        "commentary",     /* 13 */
        "hello",          /* 14 */
        "\xC4\xA0",       /* 15: " " */
    };
    b.types = {
        RAD_TT_CONTROL, RAD_TT_CONTROL, RAD_TT_CONTROL, RAD_TT_CONTROL,
        RAD_TT_NORMAL,  RAD_TT_NORMAL,  RAD_TT_NORMAL,  RAD_TT_NORMAL,
        RAD_TT_NORMAL,  RAD_TT_NORMAL,  RAD_TT_NORMAL,  RAD_TT_NORMAL,
        RAD_TT_NORMAL,  RAD_TT_NORMAL,  RAD_TT_NORMAL,  RAD_TT_NORMAL,
    };
    b.eos = 1;
    b.eot = 1;
    VocabStep dec{};
    dec.kind = RAD_DEC_BYTELEVEL;
    b.steps.push_back(dec);

    auto vocab = std::make_shared<Vocab>();
    REQUIRE_EQ(vocab->load(std::move(b)), RAD_OK);

    CastMuseChannelInfo info;
    REQUIRE(cast_build_muse_channel_info(vocab, &info));
    CHECK_EQ(info.eom_tok, 0);
    CHECK_EQ(info.eot_tok, 1);
    CHECK_EQ(info.start_tok, 2);
    CHECK_EQ(info.msg_tok, 3);
    CHECK(info.header_pieces.count(4) == 1u);
    CHECK_EQ(info.header_pieces.at(4), std::string(" to"));
    CHECK(info.header_pieces.count(8) == 1u);
    CHECK_EQ(info.header_pieces.at(8), std::string("=self"));
    CHECK(info.header_pieces.count(11) == 1u);
    CHECK(info.header_pieces.count(12) == 1u);
    CHECK(info.header_pieces.count(15) == 1u);
    /* Non-self / ordinary tokens must NOT be in header_pieces. */
    CHECK(info.header_pieces.count(9) == 0u);
    CHECK(info.header_pieces.count(10) == 0u);
    CHECK(info.header_pieces.count(13) == 0u);
    CHECK(info.header_pieces.count(14) == 0u);

    /* Verify end-to-end state transition using vocab-built info. */
    CastMuseChannelState st;
    st.start_from_prompt(info, { 2, 11 }); /* <|start|>assistant */
    st.push(info, 4);  /* " to" */
    st.push(info, 8);  /* "=self" */
    st.push(info, 3);  /* <|message|> */
    CHECK(st.in_self());
    st.push(info, 14); /* "hello" */
    CHECK_EQ(st.self_body, 1);
    st.push(info, 0);  /* <|eom|> */
    CHECK(!st.in_self());
    st.push(info, 2);  /* <|start|> */
    st.push(info, 11); /* "assistant" */
    st.push(info, 4);  /* " to" */
    st.push(info, 10); /* "=user" */
    st.push(info, 3);  /* <|message|> */
    CHECK(!st.in_self());
}

/* ================================================================== Non-Regression */

TEST(non_regression_qwen_gemma4_nemochonk_think_exit) {
    CastThinkExitConfig cfg = cast_think_exit_make_effort_only_config(16);
    CHECK_EQ(cfg.max_think_tokens, 16);
    CHECK_EQ(cfg.ramp_tokens, 4);

    /* 1. Qwen (`starts_open = true`, close = 248069 `</think>`). */
    {
        ReasoningSpan qwen{};
        qwen.open        = 248068;
        qwen.close       = 248069;
        qwen.starts_open = true;
        qwen.set_open_seq(&qwen.open, 1);
        qwen.set_close_seq(&qwen.close, 1);

        std::vector<int32_t> prompt = { 10, 20, 248068 };
        std::vector<int32_t> out(20, 42);
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows(cfg, qwen, prompt, out, 0, 0.0f, 1.0f, 1024,
                                        0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 248069);
        CHECK(acts[0].force);

        /* After `</think>` (248069): no action. */
        out.push_back(248069);
        out.push_back(42);
        acts.clear();
        CHECK(!cast_think_exit_plan_rows(cfg, qwen, prompt, out, 0, 0.0f, 1.0f, 1024,
                                         0, 1, nullptr, 0, nullptr, false, &acts));
        CHECK(acts.empty());
    }

    /* 2. Gemma 4 (`starts_open = false`, open = 105 `<|channel>`, close = 106 `<channel|>`). */
    {
        ReasoningSpan gemma{};
        gemma.open        = 105;
        gemma.close       = 106;
        gemma.starts_open = false;
        gemma.set_open_seq(&gemma.open, 1);
        gemma.set_close_seq(&gemma.close, 1);

        std::vector<int32_t> prompt = { 1, 2, 3 };
        std::vector<int32_t> out = { 105 };
        out.insert(out.end(), 16, 42);
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows(cfg, gemma, prompt, out, 0, 0.0f, 1.0f, 1024,
                                        0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 106);
        CHECK(!acts[0].force);
        CHECK(acts[0].boost > 0.0f);

        /* Direct answer without opening `<|channel>`: never triggers. */
        std::vector<int32_t> direct(30, 42);
        acts.clear();
        CHECK(!cast_think_exit_plan_rows(cfg, gemma, prompt, direct, 0, 0.0f, 1.0f, 1024,
                                         0, 1, nullptr, 0, nullptr, false, &acts));
        CHECK(acts.empty());
    }

    /* 3. NemoChonk (`starts_open = false`, open = 34 `[THINK]`, close = 35 `[/THINK]`). */
    {
        ReasoningSpan nemo{};
        nemo.open        = 34;
        nemo.close       = 35;
        nemo.starts_open = false;
        nemo.set_open_seq(&nemo.open, 1);
        nemo.set_close_seq(&nemo.close, 1);

        std::vector<int32_t> prompt = { 1, 2, 3 };
        std::vector<int32_t> out = { 34 };
        out.insert(out.end(), 20, 42);
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows(cfg, nemo, prompt, out, 0, 0.0f, 1.0f, 1024,
                                        0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 35);
        CHECK(acts[0].force);

        out.push_back(35);
        out.push_back(42);
        acts.clear();
        CHECK(!cast_think_exit_plan_rows(cfg, nemo, prompt, out, 0, 0.0f, 1.0f, 1024,
                                         0, 1, nullptr, 0, nullptr, false, &acts));
        CHECK(acts.empty());
    }
}

TEST(nemochonk_tekken_v15_vocab_resolve_and_multiturn_think_exit) {
    /* Build a Tekken v15 Vocab matching Mistral Large 5 (NemoChonk-Nano):
     *   1 = <s>, 2 = </s>, 3 = [INST], 4 = [/INST], 9 = [TOOL_CALLS], 32 = [ARGS],
     *   34 = [THINK], 35 = [/THINK] (all RAD_TT_CONTROL), followed by ordinary BPE tokens. */
    VocabBuild b;
    b.kind = RAD_TOK_BPE;
    b.tokens.resize(45);
    b.types.assign(45, RAD_TT_CONTROL);
    for (int i = 0; i < 38; ++i) b.tokens[(size_t)i] = "<SPECIAL_" + std::to_string(i) + ">";
    b.tokens[0]  = "<unk>"; b.types[0] = RAD_TT_UNKNOWN;
    b.tokens[1]  = "<s>";
    b.tokens[2]  = "</s>";
    b.tokens[3]  = "[INST]";
    b.tokens[4]  = "[/INST]";
    b.tokens[9]  = "[TOOL_CALLS]";
    b.tokens[32] = "[ARGS]";
    b.tokens[34] = "[THINK]";
    b.tokens[35] = "[/THINK]";
    b.tokens[38] = "Hello"; b.types[38] = RAD_TT_NORMAL;
    b.tokens[39] = "world"; b.types[39] = RAD_TT_NORMAL;
    b.tokens[40] = "OK";    b.types[40] = RAD_TT_NORMAL;
    b.tokens[41] = "Why";   b.types[41] = RAD_TT_NORMAL;
    b.tokens[42] = "step";  b.types[42] = RAD_TT_NORMAL;
    b.tokens[43] = "ans";   b.types[43] = RAD_TT_NORMAL;
    b.tokens[44] = ".";     b.types[44] = RAD_TT_NORMAL;
    b.unk = 0;
    b.bos = 1;
    b.eos = 2;
    b.eot = 2;

    auto vocab = std::make_shared<Vocab>();
    REQUIRE_EQ(vocab->load(std::move(b)), RAD_OK);

    /* 1. cast_resolve_think_sequences resolves exact Tekken v15 IDs [THINK]=34, [/THINK]=35. */
    ReasoningSpan span{};
    REQUIRE(cast_resolve_think_sequences(vocab, "[THINK]", "[/THINK]", &span));
    CHECK_EQ(span.open, 34);
    CHECK_EQ(span.close, 35);
    CHECK_EQ(span.effective_open_len(), 1);
    CHECK_EQ(span.effective_close_len(), 1);
    CHECK_EQ(span.effective_open_tok(0), 34);
    CHECK_EQ(span.effective_close_tok(0), 35);
    CHECK(!span.starts_open);

    /* 2. Effort half-context cap (low = 2048 on 32768 context -> ramp 256, force at 2304). */
    const int32_t eff_cap = cast_resolve_effort_think_cap("low", true, false, 32768);
    CHECK_EQ(eff_cap, 2048);
    const CastThinkExitConfig cfg = cast_think_exit_make_effort_only_config(eff_cap);
    CHECK_EQ(cfg.max_think_tokens, 2048);
    CHECK_EQ(cfg.ramp_tokens, 256);

    /* Single-turn prompt ending in [/INST] (starts outside [THINK]). */
    const std::vector<int32_t> prompt = { 1, 3, 38, 39, 4 };
    std::vector<CastThinkExitRowAction> acts;

    /* Without opening [THINK] (34), think_exit NEVER activates even after 3000 tokens. */
    std::vector<int32_t> direct(3000, 43);
    CHECK(!cast_think_exit_plan_rows(cfg, span, prompt, direct, 0, 0.0f, 1.0f, 8192,
                                     0, 1, nullptr, 0, nullptr, false, &acts));
    CHECK(acts.empty());

    /* Inside [THINK] (34): quiet before cap (2047), soft ramp at 2048, deterministic force(35)
     * at 2304, then silent after 35 so post-[/THINK] answer tokens are never truncated. */
    std::vector<int32_t> think_out = { 34 };
    think_out.insert(think_out.end(), 2047, 42);
    CHECK(!cast_think_exit_plan_rows(cfg, span, prompt, think_out, 0, 0.0f, 1.0f, 8192,
                                     0, 1, nullptr, 0, nullptr, false, &acts));
    CHECK(acts.empty());

    think_out.push_back(42); /* t_think == 2048: ramp start */
    CHECK(cast_think_exit_plan_rows(cfg, span, prompt, think_out, 0, 0.0f, 1.0f, 8192,
                                    0, 1, nullptr, 0, nullptr, false, &acts));
    REQUIRE_EQ(acts.size(), 1u);
    CHECK_EQ(acts[0].tok, 35);
    CHECK(!acts[0].force);
    CHECK(acts[0].boost > 0.0f);

    think_out.insert(think_out.end(), 256, 42); /* t_think == 2304: full progress */
    acts.clear();
    uint64_t ff_mask = 0;
    CHECK(cast_think_exit_plan_rows(cfg, span, prompt, think_out, 0, 0.0f, 1.0f, 8192,
                                    0, 1, nullptr, 0, nullptr, false, &acts,
                                    nullptr, &ff_mask));
    REQUIRE_EQ(acts.size(), 1u);
    CHECK_EQ(acts[0].tok, 35);
    CHECK(acts[0].force);
    CHECK_EQ(ff_mask, 1ull);

    /* Post-[/THINK] answer tokens are untouched and out_base_rc accurately reports Done. */
    think_out.push_back(35);
    think_out.insert(think_out.end(), 500, 43);
    acts.clear();
    ReasoningCount done_rc{};
    CHECK(!cast_think_exit_plan_rows(cfg, span, prompt, think_out, 0, 0.0f, 1.0f, 8192,
                                     0, 1, nullptr, 0, nullptr, false, &acts,
                                     nullptr, nullptr, &done_rc));
    CHECK(acts.empty());
    CHECK_EQ((int)done_rc.st, (int)ReasoningCount::Done);

    /* 3. Multi-turn short follow-up where prior turn's [/THINK] (35) sits within the last 6
     *    prompt tokens (`... [/THINK] OK </s> [INST] Why [/INST]`): once the model emits a new
     *    [THINK] (34) in output, think_exit MUST STILL activate and force 35! */
    const std::vector<int32_t> short_mt_prompt = {
        1, 3, 38, 4, 34, 42, 35, 40, 2, 3, 41, 4
    };
    CHECK(reasoning_prompt_closed_think(short_mt_prompt, span));
    std::vector<int32_t> mt_out = { 34 };
    mt_out.insert(mt_out.end(), 2304, 42);
    acts.clear();
    ff_mask = 0;
    CHECK(cast_think_exit_plan_rows(cfg, span, short_mt_prompt, mt_out, 0, 0.0f, 1.0f, 8192,
                                    0, 1, nullptr, 0, nullptr, false, &acts,
                                    nullptr, &ff_mask));
    REQUIRE_EQ(acts.size(), 1u);
    CHECK_EQ(acts[0].tok, 35);
    CHECK(acts[0].force);
    CHECK_EQ(ff_mask, 1ull);

    /* Prompt-final-open multi-turn (`... [/THINK] OK </s> [INST] Why [/INST] [THINK]`):
     * prior [/THINK] is superseded by the prompt-final [THINK], so starts_open becomes true
     * and think_exit activates without requiring a second [THINK] in output. */
    std::vector<int32_t> mt_reopen_prompt = short_mt_prompt;
    mt_reopen_prompt.push_back(34);
    CHECK(!reasoning_prompt_closed_think(mt_reopen_prompt, span));
    CHECK(reasoning_prompt_starts_open(mt_reopen_prompt, span));
    std::vector<int32_t> mt_reopen_out(2304, 42);
    acts.clear();
    ff_mask = 0;
    CHECK(cast_think_exit_plan_rows(cfg, span, mt_reopen_prompt, mt_reopen_out, 0, 0.0f, 1.0f, 8192,
                                    0, 1, nullptr, 0, nullptr, false, &acts,
                                    nullptr, &ff_mask));
    REQUIRE_EQ(acts.size(), 1u);
    CHECK_EQ(acts[0].tok, 35);
    CHECK(acts[0].force);
    CHECK_EQ(ff_mask, 1ull);

    /* Direct answer on the same short multi-turn prompt (no [THINK]): must NOT fire. */
    acts.clear();
    CHECK(!cast_think_exit_plan_rows(cfg, span, short_mt_prompt, direct, 0, 0.0f, 1.0f, 8192,
                                     0, 1, nullptr, 0, nullptr, false, &acts));
    CHECK(acts.empty());
}

TEST(short_budget_think_exit_scaling_across_qwen_tekken_and_muse) {
    /* OMNI-ONLY v3.1.0 Fix 1: when 256 <= req_max_tokens <= reserve_output_tokens (e.g. multi-round
     * proxy turn 4+ or short caller request), scale eff_reserve = req_max_tokens / 2,
     * eff_min_think = min(cfg.min_think_tokens, req_max_tokens / 4), and
     * eff_ramp = min(cfg.ramp_tokens, max(1, (req_max_tokens - eff_reserve - eff_min_think) / 2))
     * across <think>, [THINK], and Muse <|eom|>, while keeping req_max_tokens > reserve bit-exact
     * and keeping req_max_tokens < 256 (e.g. 128) inactive. */
    CastThinkExitConfig cfg{};
    cfg.enabled               = true;
    cfg.min_think_tokens      = 256;
    cfg.pid_gate_index        = -1;
    cfg.max_think_tokens      = 0;
    cfg.reserve_output_tokens = 2048;
    cfg.ramp_tokens           = 256;
    cfg.bias_start            = 2.0f;
    cfg.bias_max              = 15.0f;
    cfg.sanitize();

    /* 1. Unscaled path (req_max_tokens = 4096 > 2048): 100% bit-identical to stock formula. */
    {
        const CastThinkExitBudget b = cast_think_exit_resolve_budget(cfg, 4096);
        CHECK(b.active);
        CHECK_EQ(b.eff_reserve, 2048);
        CHECK_EQ(b.eff_min_think, 256);
        CHECK_EQ(b.eff_ramp, 256);
        CHECK_EQ(b.rstart, 1792);
        float prog = -1.0f;
        CHECK_NEAR(cast_think_exit_boost(cfg, true, 1791, 0.0f, 1.0f, 1791, 4096, &prog), 0.0f, 1e-6f);
        CHECK_NEAR(cast_think_exit_boost(cfg, true, 1792, 0.0f, 1.0f, 1792, 4096, &prog), 2.0f, 1e-6f);
        CHECK_NEAR(prog, 0.0f, 1e-6f);
        CHECK_NEAR(cast_think_exit_boost(cfg, true, 2048, 0.0f, 1.0f, 2048, 4096, &prog), 15.0f, 1e-6f);
        CHECK_NEAR(prog, 1.0f, 1e-6f);
    }

    /* 2. Scaled budgets: req_max_tokens in {2048, 1500, 1024, 512, 256} and sub-threshold 128. */
    struct Case {
        int64_t req_max;
        bool    active;
        int64_t exp_reserve;
        int64_t exp_min_think;
        int64_t exp_ramp;
        int64_t exp_rstart;
    };
    const Case cases[] = {
        { 2048, true,  1024, 256, 256, 768 },
        { 1500, true,   750, 256, 247, 503 },
        { 1024, true,   512, 256, 128, 384 },
        {  512, true,   256, 128,  64, 192 },
        {  256, true,   128,  64,  32,  96 },
        {  128, false,    0, 256, 256,   0 },
    };

    /* Three reasoning formats: Qwen <think>/<\/think>, Tekken [THINK]/[/THINK], Muse to=self/<|eom|>. */
    ReasoningSpan qwen_span{};
    qwen_span.open        = 151667;
    qwen_span.close       = 151668;
    qwen_span.starts_open = true;
    const std::vector<int32_t> qwen_prompt = { 10, 11, 151667 };

    ReasoningSpan tekken_span{};
    tekken_span.open        = 34;
    tekken_span.close       = 35;
    tekken_span.starts_open = false;
    const std::vector<int32_t> tekken_prompt = { 1, 3, 38, 39, 4 };

    const CastMuseChannelInfo muse_info = make_muse15_info();
    const std::vector<int32_t> muse_prompt = {
        MuseIds::kStart, MuseIds::kAsst, MuseIds::kSpTo, MuseIds::kEqSelf, MuseIds::kMsg
    };

    for (const Case& tc : cases) {
        const CastThinkExitBudget b = cast_think_exit_resolve_budget(cfg, tc.req_max);
        CHECK_EQ(b.active, tc.active);
        CHECK_EQ(b.eff_reserve, tc.exp_reserve);
        CHECK_EQ(b.eff_min_think, tc.exp_min_think);
        CHECK_EQ(b.eff_ramp, tc.exp_ramp);
        CHECK_EQ(b.rstart, tc.exp_rstart);

        std::vector<CastThinkExitRowAction> acts;
        if (!tc.active) {
            /* req_max_tokens = 128 (< 256): reserve scaling stays inactive across all 3 formats. */
            float prog = -1.0f;
            CHECK_NEAR(cast_think_exit_boost(cfg, true, 120, 0.0f, 1.0f, 120, tc.req_max, &prog),
                       0.0f, 1e-6f);
            std::vector<int32_t> qout(120, 42);
            CHECK(!cast_think_exit_plan_rows(cfg, qwen_span, qwen_prompt, qout, 0, 0.0f, 1.0f,
                                             tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            std::vector<int32_t> tout = { 34 };
            tout.insert(tout.end(), 120, 42);
            CHECK(!cast_think_exit_plan_rows(cfg, tekken_span, tekken_prompt, tout, 0, 0.0f, 1.0f,
                                             tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            std::vector<int32_t> mout(120, MuseIds::kBodyTok);
            CHECK(!cast_think_exit_plan_rows_muse(cfg, muse_info, muse_prompt, mout, 0.0f, 1.0f,
                                                  tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            continue;
        }

        const int64_t force_gen = tc.req_max - tc.exp_reserve;
        CHECK_EQ(tc.exp_rstart + tc.exp_ramp, force_gen);

        /* Direct scalar boost checks: quiet at rstart-1, soft at rstart, full force at force_gen. */
        {
            float prog = -1.0f;
            CHECK_NEAR(cast_think_exit_boost(cfg, true, tc.exp_rstart - 1, 0.0f, 1.0f,
                                             tc.exp_rstart - 1, tc.req_max, &prog),
                       0.0f, 1e-6f);
            CHECK_NEAR(cast_think_exit_boost(cfg, true, tc.exp_rstart, 0.0f, 1.0f,
                                             tc.exp_rstart, tc.req_max, &prog),
                       cfg.bias_start, 1e-5f);
            CHECK_NEAR(prog, 0.0f, 1e-6f);
            CHECK_NEAR(cast_think_exit_boost(cfg, true, force_gen, 0.0f, 1.0f,
                                             force_gen, tc.req_max, &prog),
                       cfg.bias_max, 1e-5f);
            CHECK_NEAR(prog, 1.0f, 1e-6f);
        }

        /* A. Qwen <think> / </think> (151668) */
        {
            std::vector<int32_t> out_pre((size_t)(tc.exp_rstart - 1), 42);
            acts.clear();
            CHECK(!cast_think_exit_plan_rows(cfg, qwen_span, qwen_prompt, out_pre, 0, 0.0f, 1.0f,
                                             tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            CHECK(acts.empty());

            std::vector<int32_t> out_start((size_t)tc.exp_rstart, 42);
            acts.clear();
            CHECK(cast_think_exit_plan_rows(cfg, qwen_span, qwen_prompt, out_start, 0, 0.0f, 1.0f,
                                            tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            REQUIRE_EQ(acts.size(), 1u);
            CHECK_EQ(acts[0].tok, 151668);
            CHECK(!acts[0].force);
            CHECK(acts[0].boost > 0.0f);

            std::vector<int32_t> out_force((size_t)force_gen, 42);
            acts.clear();
            uint64_t ff_mask = 0;
            CHECK(cast_think_exit_plan_rows(cfg, qwen_span, qwen_prompt, out_force, 0, 0.0f, 1.0f,
                                            tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts,
                                            nullptr, &ff_mask));
            REQUIRE_EQ(acts.size(), 1u);
            CHECK_EQ(acts[0].tok, 151668);
            CHECK(acts[0].force);
            CHECK_EQ(ff_mask, 1ull);
        }

        /* B. Tekken [THINK] (34) / [/THINK] (35) — note 1 leading [THINK] token in output so
         *    t_gen = output.size() = 1 + t_think. */
        {
            std::vector<int32_t> out_pre = { 34 };
            out_pre.insert(out_pre.end(), (size_t)(tc.exp_rstart - 2), 42);
            acts.clear();
            CHECK(!cast_think_exit_plan_rows(cfg, tekken_span, tekken_prompt, out_pre, 0, 0.0f, 1.0f,
                                             tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));

            std::vector<int32_t> out_start = { 34 };
            out_start.insert(out_start.end(), (size_t)(tc.exp_rstart - 1), 42);
            acts.clear();
            CHECK(cast_think_exit_plan_rows(cfg, tekken_span, tekken_prompt, out_start, 0, 0.0f, 1.0f,
                                            tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            REQUIRE_EQ(acts.size(), 1u);
            CHECK_EQ(acts[0].tok, 35);
            CHECK(!acts[0].force);
            CHECK(acts[0].boost > 0.0f);

            std::vector<int32_t> out_force = { 34 };
            out_force.insert(out_force.end(), (size_t)(force_gen - 1), 42);
            acts.clear();
            uint64_t ff_mask = 0;
            CHECK(cast_think_exit_plan_rows(cfg, tekken_span, tekken_prompt, out_force, 0, 0.0f, 1.0f,
                                            tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts,
                                            nullptr, &ff_mask));
            REQUIRE_EQ(acts.size(), 1u);
            CHECK_EQ(acts[0].tok, 35);
            CHECK(acts[0].force);
            CHECK_EQ(ff_mask, 1ull);
        }

        /* C. Muse Glimmer 1.5 `to=self<|message|>` -> `<|eom|>` (200007) */
        {
            std::vector<int32_t> out_pre((size_t)(tc.exp_rstart - 1), MuseIds::kBodyTok);
            acts.clear();
            CHECK(!cast_think_exit_plan_rows_muse(cfg, muse_info, muse_prompt, out_pre, 0.0f, 1.0f,
                                                  tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));

            std::vector<int32_t> out_start((size_t)tc.exp_rstart, MuseIds::kBodyTok);
            acts.clear();
            CHECK(cast_think_exit_plan_rows_muse(cfg, muse_info, muse_prompt, out_start, 0.0f, 1.0f,
                                                 tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            REQUIRE_EQ(acts.size(), 1u);
            CHECK_EQ(acts[0].tok, MuseIds::kEom);
            CHECK(!acts[0].force);
            CHECK(acts[0].boost > 0.0f);

            std::vector<int32_t> out_force((size_t)force_gen, MuseIds::kBodyTok);
            acts.clear();
            CHECK(cast_think_exit_plan_rows_muse(cfg, muse_info, muse_prompt, out_force, 0.0f, 1.0f,
                                                 tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            REQUIRE_EQ(acts.size(), 1u);
            CHECK_EQ(acts[0].tok, MuseIds::kEom);
            CHECK(acts[0].force);

            /* Once <|eom|> closes to=self and to=user begins, Muse answer tokens are NEVER forced. */
            out_force.push_back(MuseIds::kEom);
            out_force.push_back(MuseIds::kTo);
            out_force.push_back(MuseIds::kEqUser);
            out_force.push_back(MuseIds::kMsg);
            out_force.insert(out_force.end(), 10, MuseIds::kBodyTok);
            acts.clear();
            CHECK(!cast_think_exit_plan_rows_muse(cfg, muse_info, muse_prompt, out_force, 0.0f, 1.0f,
                                                  tc.req_max, 0, 1, nullptr, 0, nullptr, false, &acts));
            CHECK(acts.empty());
        }
    }

    /* 3. Preamble / late-opening reasoning (`t_generated > t_think`) on short budget MUST STILL
     *    deterministically force close at `gen == req_max - eff_reserve` even when `t_think < eff_min_think`
     *    (e.g., 200 preamble tokens on `req_max_tokens=256`, entering `to=self` / `[THINK]` late). */
    {
        float prog = -1.0f;
        /* req_max=256: eff_reserve=128, eff_min_think=64, rstart=96, force_gen=128.
         * Suppose 120 tokens were generated before entering reasoning (`t_think=8, t_gen=128`). */
        CHECK_NEAR(cast_think_exit_boost(cfg, true, /*t_think=*/8, 0.0f, 1.0f,
                                         /*t_generated=*/128, /*req_max=*/256, &prog),
                   cfg.bias_max, 1e-5f);
        CHECK_NEAR(prog, 1.0f, 1e-6f);

        /* Muse late-opening `to=self` after 120 `to=commentary` tokens on req_max=256: */
        std::vector<int32_t> muse_late = {
            MuseIds::kStart, MuseIds::kAsst, MuseIds::kSpTo, MuseIds::kEq, MuseIds::kCommentary,
            MuseIds::kMsg
        };
        muse_late.insert(muse_late.end(), 110, MuseIds::kBodyTok);
        muse_late.push_back(MuseIds::kEom);
        muse_late.push_back(MuseIds::kTo);
        muse_late.push_back(MuseIds::kEqSelf);
        muse_late.push_back(MuseIds::kMsg);
        muse_late.insert(muse_late.end(), 10, MuseIds::kBodyTok); /* t_think=10 < 64, t_gen=130 >= 128 */
        std::vector<CastThinkExitRowAction> acts;
        const std::vector<int32_t> bare_prompt = { MuseIds::kStart, MuseIds::kAsst };
        CHECK(cast_think_exit_plan_rows_muse(cfg, muse_info, bare_prompt, muse_late, 0.0f, 1.0f,
                                             256, 0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, MuseIds::kEom);
        CHECK(acts[0].force);
    }

    /* 4. PID gate floor is NOT lowered below `cfg.min_think_tokens` on short budgets:
     *    at `req_max=256`, `t_think=70 < cfg.min_think_tokens=256` and `t_gen=70 < rstart=96`,
     *    even a strong PID signal (`pid_u=1.0`) MUST NOT fire prematurely! */
    {
        CastThinkExitConfig pid_cfg = cfg;
        pid_cfg.pid_gate_index = 0;
        pid_cfg.pid_threshold  = 0.15f;
        pid_cfg.pid_full       = 1.0f;
        float prog = -1.0f;
        CHECK_NEAR(cast_think_exit_boost(pid_cfg, true, /*t_think=*/70, /*pid_u=*/1.0f, 1.0f,
                                         /*t_generated=*/70, /*req_max=*/256, &prog),
                   0.0f, 1e-6f);
    }
}
