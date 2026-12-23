/* think_loop_breaker_test.cpp -- OMNI-ONLY (DO NOT UPSTREAM):
 * Comprehensive CPU-only unit tests for the Zero-Score-Loss Thinking-Only Soft Loop Breaker
 * (`core/think_loop_breaker.h`, `CastThinkExitConfig`, `.hats`/`.omni` round-trip, CLI/YAML
 * `--hats-think-loop-exit`, Prometheus telemetry, and `<think>` / `[THINK]` / Muse `to=self`
 * smooth Stage-1 -> Stage-2 soft exit).
 */
#include "rad_test.h"

#include "cvec.h"
#include "fleet/config.h"
#include "format/hats.h"
#include "format/omni.h"
#include "format/radfile.h"
#include "rad_core.h"
#include "sched/derive.h"
#include "server/metrics.h"
#include "think_loop_breaker.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace rad;

namespace {

/* Helper to build a synthetic Muse Glimmer 1.5 CastMuseChannelInfo. */
CastMuseChannelInfo make_muse_info() {
    CastMuseChannelInfo info;
    info.eom_tok   = 200007; /* <|eom|> */
    info.eot_tok   = 200008; /* <|eot|> */
    info.start_tok = 200022; /* <|start|> */
    info.msg_tok   = 200023; /* <|message|> */
    info.header_pieces[10] = "assistant";
    info.header_pieces[11] = " ";
    info.header_pieces[12] = "to=";
    info.header_pieces[13] = "self";
    info.header_pieces[14] = "user";
    info.header_pieces[15] = "commentary";
    info.header_pieces[16] = "\n";
    return info;
}

/* Generate `count` realistic non-looping mathematical/coding reasoning tokens with recurring
 * common variable/operator tokens (`=`, `+`, `x`, `y`, `i`, `dp`, `\n`, etc.) mixed with
 * advancing distinct step/intermediate tokens (mimicking a 2,000+ token productive derivation). */
void append_productive_math_tokens(std::vector<int32_t>* out, int count, int seed_offset = 0) {
    /* Recurring common symbols (indices 100..115) */
    static constexpr int32_t kCommon[16] = {
        100, 101, 102, 103, 104, 105, 106, 107,
        108, 109, 110, 111, 112, 113, 114, 115
    };
    uint64_t rng = 0x517CC1B727220A95ull ^ static_cast<uint64_t>(seed_offset + 1) * 0x9E3779B97F4A7C15ull;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    };
    for (int i = 0; i < count; ++i) {
        if ((i % 3) == 0) {
            /* Frequent recurring operator / variable token */
            out->push_back(kCommon[next_u32() & 15u]);
        } else {
            /* Advancing / diverse reasoning content token in [1000, 60000) */
            const int32_t tok = 1000 + static_cast<int32_t>((next_u32() % 40000u) + (uint32_t)((i / 8) % 500));
            out->push_back(tok);
        }
    }
}

/* Write a synthetic CAST .hats bundle with configurable `cast.think_exit` JSON. */
void write_synth_hats(const std::string& path, int64_t D, int64_t R, int64_t E,
                      const Json& think_exit_obj, const Json* by_effort_obj = nullptr) {
    Json man = Json::object();
    man["mode"]        = "cast";
    man["scale"]       = 1.0;
    man["model_hint"]  = "qwen4exp";
    man["hc_streams"]  = 1;
    man["per_stream"]  = false;
    man["layer_range"] = Json::array({ 2, 4 });

    Json cj = Json::object();
    cj["router_layer"] = 2;
    cj["n_routes"]     = R;
    cj["n_experts"]    = E;
    Json rnames = Json::array(), enames = Json::array(), rbias = Json::array(), rmap = Json::array();
    for (int64_t r = 0; r < R; ++r) {
        rnames.push_back("route_" + std::to_string(r));
        rbias.push_back(0.0);
        const int64_t ex = (r < E) ? r : -1;
        rmap.push_back(Json::array({ ex, ex, ex }));
    }
    for (int64_t e = 0; e < E; ++e) enames.push_back("expert_" + std::to_string(e));
    cj["route_names"]  = rnames;
    cj["expert_names"] = enames;
    cj["router_bias"]  = rbias;
    cj["route_map"]    = rmap;
    cj["think_after"]  = 16;
    cj["think_exit"]   = think_exit_obj;
    if (by_effort_obj) cj["think_exit_by_effort"] = *by_effort_obj;
    man["cast"] = cj;

    std::vector<float> r_mu((size_t)D, 0.1f);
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

    std::string err;
    REQUIRE_EQ(hats_write_file(path, man, tensors, /*art_ver=*/1u, "3.1.0", &err), RAD_OK);
}

/* Write a minimal valid .rad file so we can pack a real .omni container and verify it. */
void write_minimal_rad(const std::string& path) {
    RadWriter w;
    REQUIRE_EQ(w.begin(path.c_str()), RAD_OK);
    w.set_arch("qwen4exp");
    w.set_model_name("synth-think-loop");
    w.set_quant("bf16");
    w.set_created_by("think_loop_breaker_test");
    w.meta_i("n_layers", 8);
    w.meta_i("n_embd", 16);
    w.meta_i("n_head", 2);
    w.meta_i("n_head_kv", 2);
    w.meta_i("head_dim", 8);
    w.meta_i("n_ff", 32);
    w.meta_i("n_vocab", 64);
    w.meta_i("n_ctx_train", 1024);

    std::vector<float> t(16 * 16, 1.0f);
    RadWriter::Weight wt{};
    wt.name = "tok_embeddings.weight";
    wt.rank = 2;
    wt.shape[0] = 16;
    wt.shape[1] = 16;
    wt.enc = rad_enc_plain(RAD_F32);
    const void* planes[1] = { t.data() };
    CHECK(w.add_weight(wt, planes) >= 0);
    REQUIRE_EQ(w.finish(), RAD_OK);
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
    argv.reserve(full.size());
    for (auto& s : full) argv.push_back(s.data());
    return config_parse((int)argv.size(), argv.data(), out);
}
#endif

} /* namespace */

/* 1. Verbatim 48-token loop inside <think> (Qwen/Gemma), [THINK] (NemoChonk Tekken v15),
 *    and Muse to=self<|message|> -> triggers smoothly and arms think_exit (</think>, [/THINK], <|eom|>). */
TEST(verbatim_48tok_loop_triggers_smooth_think_exit_across_all_three_formats) {
    CastThinkExitConfig cfg{};
    cfg.enabled               = false; /* even standalone loop-only arms smooth think_exit */
    cfg.loop_detect           = true;
    cfg.loop_min_think_tokens = 1024;
    cfg.loop_window           = 512;
    cfg.loop_min_span         = 32;
    cfg.loop_min_repeats      = 3;
    cfg.loop_novelty_threshold = 0.28f;
    cfg.loop_grace_tokens     = 512;
    cfg.loop_steer_expert     = -1;
    cfg.ramp_tokens           = 128;
    cfg.bias_start            = 2.0f;
    cfg.bias_max              = 15.0f;
    cfg.sanitize();

    /* Build a 48-token verbatim block (distinct tokens 5000..5047). */
    std::vector<int32_t> block48;
    for (int i = 0; i < 48; ++i) block48.push_back(5000 + i);

    /* ---- 1a. Qwen/Gemma <think> (151667) -> </think> (151668) ---- */
    {
        ReasoningSpan qwen_span{};
        qwen_span.open  = 151667;
        qwen_span.close = 151668;
        qwen_span.set_open_seq(&qwen_span.open, 1);
        qwen_span.set_close_seq(&qwen_span.close, 1);

        const std::vector<int32_t> prompt = { 10, 20, 30, 151667 }; /* ends with <think> */
        std::vector<int32_t> output;
        append_productive_math_tokens(&output, 1024, 1);

        ThinkLoopStreamTracker tr;
        tr.init_span(qwen_span, prompt, 32u);

        int triggers = 0, exits = 0;
        ThinkLoopStepEvent last_ev{};
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
            if (ev.triggered) ++triggers;
            if (ev.stage2_entered) ++exits;
            last_ev = ev;
        });
        CHECK_EQ(triggers, 0);
        CHECK_EQ(exits, 0);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Idle);

        /* Append 2 repeats of block48 -> still < 3 repeats, must NOT trigger. */
        for (int r = 0; r < 2; ++r)
            output.insert(output.end(), block48.begin(), block48.end());
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
            if (ev.triggered) ++triggers;
            if (ev.stage2_entered) ++exits;
            last_ev = ev;
        });
        CHECK_EQ(triggers, 0);
        CHECK_EQ(exits, 0);

        /* Append 3rd repeat of block48 -> triggers VerbatimCycle as soon as the first 32 tokens
         * of the 3rd repeat complete (catching the 48-token loop 16 tokens early!) and arms Stage 2. */
        output.insert(output.end(), block48.begin(), block48.end());
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
            if (ev.triggered) ++triggers;
            if (ev.stage2_entered) ++exits;
            last_ev = ev;
        });
        CHECK_EQ(triggers, 1);
        CHECK_EQ(exits, 1);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage2Exit);
        CHECK_EQ((int)last_ev.reason, (int)ThinkLoopReason::VerbatimCycle);
        CHECK_EQ(last_ev.matched_span, 32u);
        CHECK_EQ(last_ev.matched_repeats, 3u);
        CHECK(tr.exit_trigger_think() >= 1024);
        /* Verify full 48-token span measurement at the end of the 3rd repeat. */
        {
            uint32_t full_span = 0u, full_reps = 0u;
            CHECK(tr.state.det.check_verbatim(cfg, &full_span, &full_reps));
            CHECK_EQ(full_span, 48u);
            CHECK_EQ(full_reps, 3u);
        }

        /* Smooth ramp starts immediately at trigger point (`boost == bias_start`, not hard abort!). */
        const CastThinkExitConfig eff = tr.effective_think_exit(cfg);
        CHECK(eff.enabled);
        CHECK_EQ(eff.max_think_tokens, (int32_t)tr.exit_trigger_think());

        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows(eff, qwen_span, prompt, output, 0, 0.0f, 1.0f, 8192,
                                        0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 151668); /* </think> */
        CHECK(!acts[0].force);
        CHECK(acts[0].boost >= 1.99f);

        /* Advance through ramp_tokens (128) -> reaches deterministic force_close on </think>. */
        for (int k = 0; k < 128; ++k) output.push_back(9000 + k);
        acts.clear();
        CHECK(cast_think_exit_plan_rows(eff, qwen_span, prompt, output, 0, 0.0f, 1.0f, 8192,
                                        0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 151668);
        CHECK(acts[0].force);

        /* Emit </think> -> tracker cleanly leaves thinking and clears all armed state inline. */
        output.push_back(151668);
        bool left = false;
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
            if (ev.left_think) left = true;
        });
        CHECK(left);
        CHECK(!tr.is_armed());
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Idle);
    }

    /* ---- 1b. NemoChonk Tekken v15 [THINK] (34) -> [/THINK] (35) ---- */
    {
        ReasoningSpan tekken_span{};
        tekken_span.open  = 34;
        tekken_span.close = 35;
        tekken_span.set_open_seq(&tekken_span.open, 1);
        tekken_span.set_close_seq(&tekken_span.close, 1);

        const std::vector<int32_t> prompt = { 1, 2, 3, 34 };
        std::vector<int32_t> output;
        append_productive_math_tokens(&output, 1024, 2);
        for (int r = 0; r < 3; ++r)
            output.insert(output.end(), block48.begin(), block48.end());

        ThinkLoopStreamTracker tr;
        tr.init_span(tekken_span, prompt, 32u);
        int exits = 0;
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
            if (ev.stage2_entered) ++exits;
        });
        CHECK_EQ(exits, 1);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage2Exit);

        const CastThinkExitConfig eff = tr.effective_think_exit(cfg);
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows(eff, tekken_span, prompt, output, 0, 0.0f, 1.0f, 8192,
                                        0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 35); /* [/THINK] */
        CHECK(!acts[0].force);
        CHECK(acts[0].boost >= 1.99f);
    }

    /* ---- 1c. Muse Glimmer 1.5 ATEM `to=self<|message|>` -> `<|eom|>` (200007) ---- */
    {
        const CastMuseChannelInfo minfo = make_muse_info();
        /* Prompt ends with `<|start|>assistant` */
        const std::vector<int32_t> prompt = { 1, 2, minfo.start_tok, 10 };
        /* Output opens ` to=self<|message|>`, emits 1024 productive tokens + 3x block48. */
        std::vector<int32_t> output = { 11, 12, 13, minfo.msg_tok };
        append_productive_math_tokens(&output, 1024, 3);
        for (int r = 0; r < 3; ++r)
            output.insert(output.end(), block48.begin(), block48.end());

        ThinkLoopStreamTracker tr;
        tr.init_muse(minfo, prompt, 32u);
        int exits = 0;
        tr.sync_committed(prompt, output, cfg, &minfo, [&](const ThinkLoopStepEvent& ev) {
            if (ev.stage2_entered) ++exits;
        });
        CHECK_EQ(exits, 1);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage2Exit);

        const CastThinkExitConfig eff = tr.effective_think_exit(cfg);
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows_muse(eff, minfo, prompt, output, 0.0f, 1.0f, 8192,
                                             0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, minfo.eom_tok); /* <|eom|> */
        CHECK(!acts[0].force);
        CHECK(acts[0].boost >= 1.99f);

        /* Emit `<|eom|>`, then `to=user<|message|>` -> MUST clear armed state inline and NEVER bias `<|eom|>`. */
        output.push_back(minfo.eom_tok);
        output.push_back(12); /* to= */
        output.push_back(14); /* user */
        output.push_back(minfo.msg_tok);
        bool left = false;
        tr.sync_committed(prompt, output, cfg, &minfo, [&](const ThinkLoopStepEvent& ev) {
            if (ev.left_think) left = true;
        });
        CHECK(left);
        CHECK(!tr.is_armed());

        acts.clear();
        CHECK(!cast_think_exit_plan_rows_muse(tr.effective_think_exit(cfg), minfo, prompt, output,
                                              0.0f, 1.0f, 8192, 0, 1, nullptr, 0, nullptr, false,
                                              &acts));
        CHECK(acts.empty());
    }
}

/* 2. Synthetic circular paraphrase / low-novelty 512-token loop (>72% recycled 4-grams)
 *    with NO 32-token verbatim repeat -> Detector 2 (`LowNovelty`) fires cleanly! */
TEST(circular_paraphrase_low_novelty_512tok_triggers_detector2) {
    CastThinkExitConfig cfg{};
    cfg.loop_detect            = true;
    cfg.loop_min_think_tokens  = 1024;
    cfg.loop_window            = 512;
    cfg.loop_min_span          = 32;
    cfg.loop_min_repeats       = 3;
    cfg.loop_novelty_threshold = 0.28f;
    cfg.loop_steer_expert      = -1;
    cfg.sanitize();

    ReasoningSpan span{};
    span.open = 151667; span.close = 151668;
    span.set_open_seq(&span.open, 1);
    span.set_close_seq(&span.close, 1);

    const std::vector<int32_t> prompt = { 1, 151667 };
    std::vector<int32_t> output;
    append_productive_math_tokens(&output, 1024, 11);

    /* Build 512 tokens by cycling 4 short 10-token paraphrase clauses in an aperiodic Thue-Morse
     * order (guarantees < 90 unique 4-grams out of 509, i.e. < 0.18 < 0.28, while avoiding any
     * identical 32-token block repeating 3 times in a row — or even better, insert 1 unique
     * connector token every 24 tokens so verbatim 32-token repeats are strictly impossible!). */
    const int32_t clauses[4][10] = {
        { 700, 701, 702, 703, 704, 705, 706, 707, 708, 709 },
        { 710, 711, 712, 713, 714, 715, 716, 717, 718, 719 },
        { 720, 721, 722, 723, 724, 725, 726, 727, 728, 729 },
        { 730, 731, 732, 733, 734, 735, 736, 737, 738, 739 },
    };
    int32_t connector = 80000;
    for (int step = 0; step < 52; ++step) {
        const int c = (step * 3 + (step / 4)) & 3;
        for (int j = 0; j < 10; ++j) output.push_back(clauses[c][j]);
        if ((step % 3) == 2) output.push_back(connector++); /* breaks any >=31-tok verbatim repeat */
    }

    ThinkLoopStreamTracker tr;
    tr.init_span(span, prompt, 32u);
    int triggers = 0, exits = 0;
    ThinkLoopStepEvent fired_ev{};
    tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
        if (ev.triggered) ++triggers;
        if (ev.stage2_entered) { ++exits; fired_ev = ev; }
    });

    CHECK_EQ(triggers, 1);
    CHECK_EQ(exits, 1);
    CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage2Exit);
    CHECK_EQ((int)fired_ev.reason, (int)ThinkLoopReason::LowNovelty);
    CHECK_EQ(fired_ev.novelty_window, 512u);
    CHECK(fired_ev.unique_4grams < static_cast<uint32_t>(0.28f * 512.0f));
}

/* 3. ZERO false positives:
 *    - 20x identical 64-token visible code/JSON/table lines OUTSIDE thinking (Qwen, NemoChonk, Muse)
 *    - 2,400+ tokens of productive mathematical/coding thinking with recurring variable names
 *    - Short thinking blocks (< min_think_tokens) even with heavy repetition */
TEST(zero_false_positives_visible_output_productive_derivation_and_short_think) {
    CastThinkExitConfig cfg{};
    cfg.loop_detect            = true;
    cfg.loop_min_think_tokens  = 1024;
    cfg.loop_window            = 512;
    cfg.loop_min_span          = 32;
    cfg.loop_min_repeats       = 3;
    cfg.loop_novelty_threshold = 0.28f;
    cfg.loop_steer_expert      = -1;
    cfg.sanitize();

    std::vector<int32_t> code_line64;
    for (int i = 0; i < 64; ++i) code_line64.push_back(2000 + i);

    /* 3a. Visible code/JSON/table output OUTSIDE <think> (20x identical 64-tok lines = 1,280 toks). */
    {
        ReasoningSpan span{};
        span.open = 151667; span.close = 151668;
        span.set_open_seq(&span.open, 1);
        span.set_close_seq(&span.close, 1);

        const std::vector<int32_t> prompt = { 1, 151667 };
        std::vector<int32_t> output = { 101, 102, 103, 151668 }; /* short think, then </think> */
        for (int rep = 0; rep < 20; ++rep)
            output.insert(output.end(), code_line64.begin(), code_line64.end());

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        int triggers = 0, left = 0;
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
            if (ev.left_think) ++left;
            if (ev.triggered || ev.stage1_entered || ev.stage2_entered) ++triggers;
        });
        CHECK_EQ(left, 1);
        CHECK_EQ(triggers, 0);
        CHECK(!tr.is_armed());
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Idle);
    }

    /* 3b. Visible output OUTSIDE NemoChonk `[THINK]`/`[/THINK]` AND Muse `to=self`
     *     (`to=user` AND `to=commentary`, 20x identical lines each). */
    {
        ReasoningSpan tekken_span{};
        tekken_span.open = 34; tekken_span.close = 35;
        tekken_span.set_open_seq(&tekken_span.open, 1);
        tekken_span.set_close_seq(&tekken_span.close, 1);

        const std::vector<int32_t> prompt = { 1, 34 };
        std::vector<int32_t> output = { 201, 202, 35 }; /* short [THINK], then [/THINK] */
        for (int rep = 0; rep < 20; ++rep)
            output.insert(output.end(), code_line64.begin(), code_line64.end());

        ThinkLoopStreamTracker tr;
        tr.init_span(tekken_span, prompt, 32u);
        int triggers = 0, left = 0;
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent& ev) {
            if (ev.left_think) ++left;
            if (ev.triggered || ev.stage1_entered || ev.stage2_entered) ++triggers;
        });
        CHECK_EQ(left, 1);
        CHECK_EQ(triggers, 0);
        CHECK(!tr.is_armed());
    }
    {
        const CastMuseChannelInfo minfo = make_muse_info();
        const std::vector<int32_t> prompt = { 1, minfo.start_tok, 10 };
        std::vector<int32_t> output = {
            11, 12, 13, minfo.msg_tok, 501, 502, minfo.eom_tok, /* short to=self */
            12, 15, minfo.msg_tok /* to=commentary<|message|> */
        };
        for (int rep = 0; rep < 20; ++rep)
            output.insert(output.end(), code_line64.begin(), code_line64.end());
        output.push_back(minfo.eom_tok);
        output.push_back(12); output.push_back(14); output.push_back(minfo.msg_tok); /* to=user<|message|> */
        for (int rep = 0; rep < 20; ++rep)
            output.insert(output.end(), code_line64.begin(), code_line64.end());

        ThinkLoopStreamTracker tr;
        tr.init_muse(minfo, prompt, 32u);
        int triggers = 0, left = 0;
        tr.sync_committed(prompt, output, cfg, &minfo, [&](const ThinkLoopStepEvent& ev) {
            if (ev.left_think) ++left;
            if (ev.triggered || ev.stage1_entered || ev.stage2_entered) ++triggers;
        });
        CHECK_EQ(left, 1);
        CHECK_EQ(triggers, 0);
        CHECK(!tr.is_armed());
    }

    /* 3c. Productive 2,400-token mathematical/coding derivation inside <think> -> 0 false positives. */
    {
        ReasoningSpan span{};
        span.open = 151667; span.close = 151668;
        span.set_open_seq(&span.open, 1);
        span.set_close_seq(&span.close, 1);

        const std::vector<int32_t> prompt = { 1, 151667 };
        std::vector<int32_t> output;
        append_productive_math_tokens(&output, 2400, 42);

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        int events = 0;
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent&) { ++events; });
        CHECK_EQ(events, 0);
        CHECK(!tr.is_armed());
        CHECK_EQ(tr.state.det.total_think(), 2400u);
    }

    /* 3d. Short thinking blocks (< min_think_tokens = 1024) -> MUST NEVER trigger even on 10x repeats. */
    {
        ReasoningSpan span{};
        span.open = 151667; span.close = 151668;
        span.set_open_seq(&span.open, 1);
        span.set_close_seq(&span.close, 1);

        const std::vector<int32_t> prompt = { 1, 151667 };
        std::vector<int32_t> output;
        /* 10 * 64 = 640 tokens (< 1024) of pure identical repetition */
        for (int rep = 0; rep < 10; ++rep)
            output.insert(output.end(), code_line64.begin(), code_line64.end());

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        int events = 0;
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent&) { ++events; });
        CHECK_EQ(events, 0);
        CHECK(!tr.is_armed());
        CHECK_EQ(tr.state.det.total_think(), 640u);
    }
}

/* 4. Two-stage escalation test (`loop_steer_expert >= 0`):
 *    - Stage 1 activates `loop_steer_expert` for `loop_grace_tokens`,
 *    - Recovers cleanly without forcing exit if novelty returns,
 *    - Escalates to Stage 2 smooth `think_exit` if the loop persists! */
TEST(two_stage_escalation_recovery_and_persistence) {
    CastThinkExitConfig cfg{};
    cfg.loop_detect            = true;
    cfg.loop_min_think_tokens  = 1024;
    cfg.loop_window            = 512;
    cfg.loop_min_span          = 32;
    cfg.loop_min_repeats       = 3;
    cfg.loop_novelty_threshold = 0.28f;
    cfg.loop_grace_tokens      = 512;
    cfg.loop_steer_expert      = 2;
    cfg.sanitize();

    ReasoningSpan span{};
    span.open = 151667; span.close = 151668;
    span.set_open_seq(&span.open, 1);
    span.set_close_seq(&span.close, 1);

    const std::vector<int32_t> prompt = { 1, 151667 };
    std::vector<int32_t> block48;
    for (int i = 0; i < 48; ++i) block48.push_back(6000 + i);

    /* 4a. Recovery case: Stage 1 fires -> 512 novel tokens -> recovers without Stage 2 exit! */
    {
        std::vector<int32_t> output;
        append_productive_math_tokens(&output, 1024, 7);
        for (int r = 0; r < 3; ++r)
            output.insert(output.end(), block48.begin(), block48.end());

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        int triggers = 0, s1_enter = 0, s1_rec = 0, s2_enter = 0;
        auto cb = [&](const ThinkLoopStepEvent& ev) {
            if (ev.triggered) ++triggers;
            if (ev.stage1_entered) ++s1_enter;
            if (ev.stage1_recovered) ++s1_rec;
            if (ev.stage2_entered) ++s2_enter;
        };
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ(triggers, 1);
        CHECK_EQ(s1_enter, 1);
        CHECK_EQ(s1_rec, 0);
        CHECK_EQ(s2_enter, 0);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage1Steer);
        CHECK_EQ(tr.active_steer_expert(), 2);
        CHECK_EQ(tr.exit_trigger_think(), -1);
        CHECK(!tr.effective_think_exit(cfg).enabled);

        /* Mid-grace (256 tokens): Stage 1 still active! */
        append_productive_math_tokens(&output, 256, 8);
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage1Steer);
        CHECK_EQ(tr.active_steer_expert(), 2);
        CHECK_EQ(s2_enter, 0);

        /* Finish grace (total 512 novel tokens): recovers cleanly to Idle without forcing exit! */
        append_productive_math_tokens(&output, 256, 9);
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ(s1_rec, 1);
        CHECK_EQ(s2_enter, 0);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Idle);
        CHECK_EQ(tr.active_steer_expert(), -1);
        CHECK_EQ(tr.exit_trigger_think(), -1);
        CHECK(!tr.effective_think_exit(cfg).enabled);

        /* If the sequence later relapses into a loop, it escalates straight to Stage 2. */
        for (int r = 0; r < 3; ++r)
            output.insert(output.end(), block48.begin(), block48.end());
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ(triggers, 2);
        CHECK_EQ(s2_enter, 1);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage2Exit);
        CHECK(tr.effective_think_exit(cfg).enabled);
    }

    /* 4b. Persistent loop case: Stage 1 fires -> loop persists across 512 grace tokens -> Stage 2 arms! */
    {
        std::vector<int32_t> output;
        append_productive_math_tokens(&output, 1024, 15);
        for (int r = 0; r < 3; ++r)
            output.insert(output.end(), block48.begin(), block48.end());

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        int triggers = 0, s1_enter = 0, s1_rec = 0, s2_enter = 0;
        auto cb = [&](const ThinkLoopStepEvent& ev) {
            if (ev.triggered) ++triggers;
            if (ev.stage1_entered) ++s1_enter;
            if (ev.stage1_recovered) ++s1_rec;
            if (ev.stage2_entered) ++s2_enter;
        };
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ(triggers, 1);
        CHECK_EQ(s1_enter, 1);
        CHECK_EQ(s2_enter, 0);
        CHECK_EQ(tr.active_steer_expert(), 2);

        /* Continue emitting the exact same 48-token loop for 512 grace tokens. */
        for (int k = 0; k < 512; ++k) output.push_back(block48[(size_t)(k % 48)]);
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ(s1_rec, 0);
        CHECK_EQ(s2_enter, 1);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage2Exit);
        CHECK_EQ(tr.active_steer_expert(), -1);
        CHECK(tr.exit_trigger_think() >= 1024 + 144 + 512 - 48);

        const CastThinkExitConfig eff = tr.effective_think_exit(cfg);
        CHECK(eff.enabled);
        std::vector<CastThinkExitRowAction> acts;
        CHECK(cast_think_exit_plan_rows(eff, span, prompt, output, 0, 0.0f, 1.0f, 8192,
                                        0, 1, nullptr, 0, nullptr, false, &acts));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 151668);
        CHECK(!acts[0].force);
        CHECK(acts[0].boost >= 1.99f);
    }
}

/* 5. Multi-turn reset, `control_vector: false` bypass parity, CLI/YAML `--hats-think-loop-exit`,
 *    and Prometheus telemetry counters (`think_loop_triggers_total`, `think_loop_exits_total`). */
TEST(multiturn_reset_cli_yaml_and_prometheus_metrics) {
    /* 5a. Multi-turn reset: Turn 1 triggers Stage 2; Turn 2 (with prior </think> in prompt + new <think>)
     *     starts completely clean and does NOT inherit Turn 1's armed state. */
    {
        CastThinkExitConfig cfg{};
        cfg.loop_detect            = true;
        cfg.loop_min_think_tokens  = 1024;
        cfg.loop_steer_expert      = -1;
        cfg.sanitize();

        ReasoningSpan span{};
        span.open = 34; span.close = 35; /* Tekken [THINK] / [/THINK] */
        span.set_open_seq(&span.open, 1);
        span.set_close_seq(&span.close, 1);

        std::vector<int32_t> block48;
        for (int i = 0; i < 48; ++i) block48.push_back(4000 + i);

        const std::vector<int32_t> p1 = { 1, 2, 34 };
        std::vector<int32_t> out1;
        append_productive_math_tokens(&out1, 1024, 21);
        for (int r = 0; r < 3; ++r) out1.insert(out1.end(), block48.begin(), block48.end());

        ThinkLoopStreamTracker tr;
        tr.init_span(span, p1, 32u);
        tr.sync_committed(p1, out1, cfg, nullptr, [&](const ThinkLoopStepEvent&) {});
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage2Exit);

        /* Turn 2 prompt includes Turn 1's `[/THINK]` inside the last 6 tokens followed by new `[THINK]`. */
        const std::vector<int32_t> p2 = { 1, 2, 34, 99, 35, 88, 77, 34 };
        std::vector<int32_t> out2;
        append_productive_math_tokens(&out2, 400, 22);
        tr.init_span(span, p2, 32u);
        int t2_events = 0;
        tr.sync_committed(p2, out2, cfg, nullptr, [&](const ThinkLoopStepEvent&) { ++t2_events; });
        CHECK_EQ(t2_events, 0);
        CHECK(!tr.is_armed());
        CHECK_EQ(tr.state.det.total_think(), 400u);
    }

    /* 5b. CLI & YAML `--hats-think-loop-exit on|off` escape hatch (default off globally). */
#ifdef RAD_OMNI_ONLY
    {
        Config c{};
        CHECK_EQ(parse_cli({}, &c), RAD_OK);
        CHECK(!c.hats_think_loop_exit); /* default OFF globally for v3.0.0 bit-identical parity */
        CHECK_EQ(c.given.count("--hats-think-loop-exit"), 0u);

        for (const char* on_val : { "on", "1", "true", "yes", "ON" }) {
            Config cn{};
            CHECK_EQ(parse_cli({ "--hats-think-loop-exit", on_val }, &cn), RAD_OK);
            CHECK(cn.hats_think_loop_exit);
            CHECK_EQ(cn.given.count("--hats-think-loop-exit"), 1u);
        }
        for (const char* off_val : { "off", "0", "false", "no", "OFF" }) {
            Config co{};
            CHECK_EQ(parse_cli({ "--hats-think-loop-exit", off_val }, &co), RAD_OK);
            CHECK(!co.hats_think_loop_exit);
            CHECK_EQ(co.given.count("--hats-think-loop-exit"), 1u);
        }
        Config bad{};
        CHECK_EQ(parse_cli({ "--hats-think-loop-exit", "maybe" }, &bad), RAD_E_INVAL);

        const std::string yaml =
            "models:\n"
            "  m:\n"
            "    model: /tmp/dummy.rad\n"
            "    hats-think-loop-exit: true\n";
        fleet::FleetConfig fc{};
        CHECK_EQ(fleet::parse(yaml, "<test>", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK(fc.models[0].cfg.hats_think_loop_exit);
        CHECK_EQ(fc.models[0].cfg.given.count("--hats-think-loop-exit"), 1u);
    }
#endif

    /* 5c. Non-hollow `control_vector: false` (`cvec_explicit_off`) & `-DRAD_OMNI_ONLY=OFF` bypass. */
    {
        ControlVector cv{};
        cv.cast_loaded   = true;
        cv.cast_n_routes = 2;
        cv.cast_n_experts = 2;
        cv.cast_rmap     = { 0, 0, 0, 1, 1, 1 };
        cv.cast_think_exit.enabled     = true;
        cv.cast_think_exit.loop_detect = true;
        cv.cast_think_exit.loop_steer_expert = 1;
        cv.cast_think_exit.sanitize();

        /* Explicit `"control_vector": false` bypasses BOTH effort cap AND loop detection. */
        const ThinkLoopResolvedConfig r_off = think_loop_resolve_step_config(
            cv, /*use_cast=*/true, /*cvec_explicit_off=*/true, /*guard1_suppressed=*/false,
            /*is_muse=*/false, "high", 0u, /*eff_cap=*/4096, /*think_loop_enabled=*/true,
            /*cli_loop_flag_given=*/true, /*cli_loop_flag_val=*/true);
        CHECK(r_off.bypassed);
        CHECK(!r_off.cfg.enabled);
        CHECK(!r_off.cfg.loop_detect);

        /* When `think_loop_enabled == false` (e.g. `-DRAD_OMNI_ONLY=OFF` or CLI off),
         * `cfg.loop_detect` is forced false even if `.hats` has `enabled: true, loop_detect: true`. */
        const ThinkLoopResolvedConfig r_no_omni = think_loop_resolve_step_config(
            cv, /*use_cast=*/true, /*cvec_explicit_off=*/false, /*guard1_suppressed=*/false,
            /*is_muse=*/false, "high", 0u, /*eff_cap=*/0, /*think_loop_enabled=*/false,
            /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(!r_no_omni.bypassed);
        CHECK(r_no_omni.cfg.enabled);
        CHECK(!r_no_omni.cfg.loop_detect);

        /* Muse & `cast_per_token_route` bypass Stage 1 (`loop_steer_expert = -1` -> direct Stage 2). */
        const ThinkLoopResolvedConfig r_muse = think_loop_resolve_step_config(
            cv, /*use_cast=*/true, /*cvec_explicit_off=*/false, /*guard1_suppressed=*/false,
            /*is_muse=*/true, "high", 0u, /*eff_cap=*/0, /*think_loop_enabled=*/true,
            /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(r_muse.cfg.loop_detect);
        CHECK_EQ(r_muse.cfg.loop_steer_expert, -1);

        ControlVector cv_pt = cv;
        cv_pt.cast_per_token_route = true;
        const ThinkLoopResolvedConfig r_pt = think_loop_resolve_step_config(
            cv_pt, /*use_cast=*/true, /*cvec_explicit_off=*/false, /*guard1_suppressed=*/false,
            /*is_muse=*/false, "high", 0u, /*eff_cap=*/0, /*think_loop_enabled=*/true,
            /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(r_pt.cfg.loop_detect);
        CHECK_EQ(r_pt.cfg.loop_steer_expert, -1);

        /* `eff_cap > 0` on `.hats` `enabled: false, loop_detect: true` preserves custom close token & ramp/bias! */
        ControlVector cv_lo = cv;
        cv_lo.cast_think_exit.enabled           = false;
        cv_lo.cast_think_exit.loop_detect       = true;
        cv_lo.cast_think_exit.think_close_token = 151668;
        cv_lo.cast_think_exit.ramp_tokens       = 96;
        cv_lo.cast_think_exit.bias_start        = 3.5f;
        cv_lo.cast_think_exit.bias_max          = 12.0f;
        cv_lo.cast_think_exit.sanitize();
        const ThinkLoopResolvedConfig r_eff = think_loop_resolve_step_config(
            cv_lo, /*use_cast=*/true, /*cvec_explicit_off=*/false, /*guard1_suppressed=*/false,
            /*is_muse=*/false, "high", 0u, /*eff_cap=*/4096, /*think_loop_enabled=*/true,
            /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(r_eff.cfg.enabled);
        CHECK(r_eff.cfg.loop_detect);
        CHECK_EQ(r_eff.cfg.max_think_tokens, 4096);
        CHECK_EQ(r_eff.cfg.think_close_token, 151668);
        CHECK_EQ(r_eff.cfg.ramp_tokens, 96);
        CHECK(std::fabs(r_eff.cfg.bias_start - 3.5f) < 1e-6f);
        CHECK(std::fabs(r_eff.cfg.bias_max - 12.0f) < 1e-6f);

        /* Full CLI/YAML runtime override matrix (`--hats-think-loop-exit on|off` vs `.hats`):
         *   1. `.hats loop_detect=false` + CLI `on` -> enabled
         *   2. `.hats loop_detect=true`  + CLI `off` -> disabled (`think_loop_enabled == false`)
         *   3. Flag NOT given -> `.hats` controls (`false` -> off, `true` -> on)
         *   4. Stock model (no `.hats`, `use_cast=false`) + CLI `on` -> enabled
         *   5. `reasoning_effort == "none"/"off"` -> disabled on BOTH Muse and non-Muse! */
        ControlVector cv_h_off = cv;
        cv_h_off.cast_think_exit.loop_detect = false;
        const ThinkLoopResolvedConfig m1 = think_loop_resolve_step_config(
            cv_h_off, true, false, false, false, "high", 0u, 0,
            /*think_loop_enabled=*/true, /*cli_loop_flag_given=*/true, /*cli_loop_flag_val=*/true);
        CHECK(m1.cfg.loop_detect);

        const ThinkLoopResolvedConfig m2 = think_loop_resolve_step_config(
            cv, true, false, false, false, "high", 0u, 0,
            /*think_loop_enabled=*/false, /*cli_loop_flag_given=*/true, /*cli_loop_flag_val=*/false);
        CHECK(!m2.cfg.loop_detect);

        const ThinkLoopResolvedConfig m3_off = think_loop_resolve_step_config(
            cv_h_off, true, false, false, false, "high", 0u, 0,
            /*think_loop_enabled=*/false, /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(!m3_off.cfg.loop_detect);

        const ThinkLoopResolvedConfig m3_on = think_loop_resolve_step_config(
            cv, true, false, false, false, "high", 0u, 0,
            /*think_loop_enabled=*/true, /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(m3_on.cfg.loop_detect);

        ControlVector cv_empty{};
        const ThinkLoopResolvedConfig m4_stock_on = think_loop_resolve_step_config(
            cv_empty, false, false, false, false, "high", 0u, 0,
            /*think_loop_enabled=*/true, /*cli_loop_flag_given=*/true, /*cli_loop_flag_val=*/true);
        CHECK(m4_stock_on.cfg.loop_detect);
        CHECK_EQ(m4_stock_on.cfg.loop_steer_expert, -1);

        const ThinkLoopResolvedConfig m5_muse_off = think_loop_resolve_step_config(
            cv, true, false, false, /*is_muse=*/true, "NONE", 0u, 0,
            /*think_loop_enabled=*/true, /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(!m5_muse_off.cfg.loop_detect);

        const ThinkLoopResolvedConfig m5_qwen_off = think_loop_resolve_step_config(
            cv, true, false, false, /*is_muse=*/false, "Off", 0u, 0,
            /*think_loop_enabled=*/true, /*cli_loop_flag_given=*/false, /*cli_loop_flag_val=*/false);
        CHECK(!m5_qwen_off.cfg.loop_detect);
    }

    /* 5d. Prometheus metrics exposition (`radiance:think_loop_triggers_total`, `radiance:think_loop_exits_total`). */
    {
        server::Metrics m("test-model", 32768);
        server::LoopBreakerCounters lb_off{};
        m.sample_loop_breaker(lb_off);
        const std::string r0 = m.render();
        CHECK(r0.find("think_loop_triggers_total") == std::string::npos);
        CHECK(r0.find("think_loop_exits_total") == std::string::npos);

        server::LoopBreakerCounters lb_on{};
        lb_on.think_loop_on       = true;
        lb_on.think_loop_triggers = 7;
        lb_on.think_loop_exits    = 4;
        m.sample_loop_breaker(lb_on);
        const std::string r1 = m.render();
        CHECK(r1.find("radiance:think_loop_triggers_total{model_name=\"test-model\",engine=\"0\"} 7") != std::string::npos);
        CHECK(r1.find("radiance:think_loop_exits_total{model_name=\"test-model\",engine=\"0\"} 4") != std::string::npos);
    }
}

/* 6. `.hats` JSON parsing, fail-closed validation, and `.omni` (`omni-cvec verify`) round-trip. */
TEST(hats_json_parsing_validation_and_omni_verify_roundtrip) {
    const std::string dir = "/tmp/rad_think_loop_test_" + std::to_string(::getpid());
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::string d;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(d, ec); }
    } guard{ dir };

    const std::string rad_path  = dir + "/base.rad";
    const std::string hats_path = dir + "/loop.hats";
    const std::string omni_path = dir + "/bundle.omni";
    write_minimal_rad(rad_path);

    Json te = Json::object();
    te["enabled"]                = true;
    te["max_think_tokens"]       = 8192;
    te["loop_detect"]            = true;
    te["loop_min_think_tokens"]  = 1024;
    te["loop_window"]            = 512;
    te["loop_min_span"]          = 36;
    te["loop_min_repeats"]       = 3;
    te["loop_novelty_threshold"] = 0.25;
    te["loop_grace_tokens"]      = 384;
    te["loop_steer_expert"]      = 1;

    Json by_eff = Json::object();
    Json te_low = Json::object();
    te_low["loop_min_think_tokens"] = 512;
    te_low["loop_steer_expert"]     = -1;
    by_eff["low"] = te_low;

    write_synth_hats(hats_path, /*D=*/16, /*R=*/3, /*E=*/3, te, &by_eff);

    /* Pack into .omni and verify via OmniFile::open(..., verify_all_sections=true) (same as omni-cvec verify --full). */
    OmniPackOptions opts{};
    opts.out_path         = omni_path;
    opts.weights_path     = rad_path;
    opts.artifact_version = 1u;
    opts.artifact_semver  = "3.1.0";
    opts.arch_id          = "qwen4exp";
    opts.model_name       = "synth-think-loop";
    opts.quant            = "bf16";
    opts.hats.push_back({ "default", hats_path, true });

    std::string err;
    REQUIRE_EQ(omni_pack(opts, &err), RAD_OK);

    OmniFile of;
    REQUIRE_EQ(of.open(omni_path, /*verify_all_sections=*/true, &err), RAD_OK);
    const OmniSectionInfo* sec = of.default_hats_section();
    REQUIRE(sec != nullptr);
    std::vector<uint8_t> sec_bytes;
    REQUIRE_EQ(of.read_section_bytes(*sec, &sec_bytes, true, &err), RAD_OK);

    HatsFile hf;
    REQUIRE_EQ(hf.open_memory(sec_bytes.data(), sec_bytes.size(), omni_path + "#hats:default",
                              true, true, &err), RAD_OK);
    CHECK((hf.header().flags & HATS_FLAG_HAS_THINK_EXIT) != 0u);

    ControlVector cv;
    REQUIRE_EQ(control_vector_load_memory(sec_bytes.data(), sec_bytes.size(),
                                          omni_path + "#hats:default",
                                          "qwen4exp", /*n_embd=*/16, /*n_layers=*/8,
                                          &cv, &err), RAD_OK);
    CHECK(cv.has_think_exit());
#ifdef RAD_OMNI_ONLY
    CHECK(cv.has_think_loop_detect());
    CHECK(cv.cast_think_exit.loop_detect);
    CHECK_EQ(cv.cast_think_exit.loop_min_think_tokens, 1024);
    CHECK_EQ(cv.cast_think_exit.loop_window, 512);
    CHECK_EQ(cv.cast_think_exit.loop_min_span, 36);
    CHECK_EQ(cv.cast_think_exit.loop_min_repeats, 3);
    CHECK(std::fabs(cv.cast_think_exit.loop_novelty_threshold - 0.25f) < 1e-6f);
    CHECK_EQ(cv.cast_think_exit.loop_grace_tokens, 384);
    CHECK_EQ(cv.cast_think_exit.loop_steer_expert, 1);

    const CastThinkExitConfig& low_cfg = cv.think_exit_for_effort("low");
    CHECK(low_cfg.loop_detect);
    CHECK_EQ(low_cfg.loop_min_think_tokens, 512);
    CHECK_EQ(low_cfg.loop_steer_expert, -1);
    CHECK_EQ(low_cfg.loop_window, 512); /* inherited from base */

    /* Fail-closed validation: out-of-range `loop_steer_expert >= n_experts` MUST be rejected. */
    Json te_bad_exp = te;
    te_bad_exp["loop_steer_expert"] = 5; /* E == 3 -> invalid */
    const std::string bad_exp_path = dir + "/bad_exp.hats";
    write_synth_hats(bad_exp_path, 16, 3, 3, te_bad_exp);
    ControlVector cv_bad;
    CHECK_EQ(control_vector_load(bad_exp_path, "qwen4exp", 16, 8, &cv_bad, &err), RAD_E_INVAL);

    /* Fail-closed validation: `loop_novelty_threshold > 1.0` MUST be rejected. */
    Json te_bad_nov = te;
    te_bad_nov["loop_novelty_threshold"] = 1.5;
    const std::string bad_nov_path = dir + "/bad_nov.hats";
    write_synth_hats(bad_nov_path, 16, 3, 3, te_bad_nov);
    CHECK_EQ(control_vector_load(bad_nov_path, "qwen4exp", 16, 8, &cv_bad, &err), RAD_E_INVAL);

    /* Fail-closed validation: unreachable `loop_min_span * loop_min_repeats > 1024` MUST be rejected. */
    Json te_bad_prod = te;
    te_bad_prod["loop_min_span"]    = 256;
    te_bad_prod["loop_min_repeats"] = 5; /* 1280 > 1024 ring cap */
    const std::string bad_prod_path = dir + "/bad_prod.hats";
    write_synth_hats(bad_prod_path, 16, 3, 3, te_bad_prod);
    CHECK_EQ(control_vector_load(bad_prod_path, "qwen4exp", 16, 8, &cv_bad, &err), RAD_E_INVAL);
#endif

    /* Also verify CastThinkExitConfig::sanitize() clamps unreachable span*repeats <= 1024. */
    CastThinkExitConfig san{};
    san.loop_min_span    = 256;
    san.loop_min_repeats = 6;
    san.sanitize();
    CHECK(san.loop_min_span * san.loop_min_repeats <= 1024);
}

/* 7. Regression tests for Round-1 review findings:
 *    - Thinking-OFF prompt (`<think>\n\n</think>\n\n`) whose visible answer begins with `<think>`
 *      MUST NEVER enter thinking or trigger!
 *    - Inline `ev.left_think` ordering within a single multi-token commit.
 *    - Small `loop_grace_tokens` (4, 16, 64) recovery on novel tokens (0 false Stage-2 escalations).
 *    - `sync_committed` rollback (`output_seen > output.size()`).
 *    - `think_loop_resolve_steer_route` priority & `d_cast_on_rows` Stage-1 phase override. */
TEST(review_regressions_closed_think_small_grace_rollback_and_dcast_override) {
    /* 7a. Thinking-OFF prompt `<think>\n\n</think>\n\n` + visible answer starting with `<think>`. */
    {
        CastThinkExitConfig cfg{};
        cfg.loop_detect           = true;
        cfg.loop_min_think_tokens = 128;
        cfg.loop_steer_expert     = -1;
        cfg.sanitize();

        ReasoningSpan span{};
        span.open = 151667; span.close = 151668;
        span.set_open_seq(&span.open, 1);
        span.set_close_seq(&span.close, 1);

        /* Prompt already closed `<think> ... </think>` before generation! */
        const std::vector<int32_t> prompt = { 1, 2, 151667, 198, 151668, 198 };
        /* Visible answer starts with literal `<think>` followed by 20x 48-token repeats. */
        std::vector<int32_t> output = { 151667 };
        for (int rep = 0; rep < 20; ++rep)
            for (int k = 0; k < 48; ++k) output.push_back(7000 + k);

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        CHECK(!tr.has_think);
        int events = 0;
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent&) { ++events; });
        CHECK_EQ(events, 0);
        CHECK(!tr.is_armed());
        CHECK(think_loop_effort_is_off("NONE"));
        CHECK(think_loop_effort_is_off("Off"));
        CHECK(!think_loop_effort_is_off("high"));
    }

    /* 7b. Inline `ev.left_think` ordering: leaving thinking and re-entering Stage 1 in one batch. */
    {
        CastThinkExitConfig cfg{};
        cfg.loop_detect           = true;
        cfg.loop_min_think_tokens = 64;
        cfg.loop_min_span         = 16;
        cfg.loop_min_repeats      = 3;
        cfg.loop_grace_tokens     = 64;
        cfg.loop_steer_expert     = 1;
        cfg.sanitize();

        const CastMuseChannelInfo minfo = make_muse_info();
        const std::vector<int32_t> prompt = { 1, minfo.start_tok, 10 };
        /* Open first to=self block */
        std::vector<int32_t> output = { 11, 12, 13, minfo.msg_tok, 500, 501 };
        ThinkLoopStreamTracker tr;
        tr.init_muse(minfo, prompt, 16u);
        tr.sync_committed(prompt, output, cfg, &minfo, [&](const ThinkLoopStepEvent&) {});
        CHECK(tr.was_in_think);

        /* Single commit closes first block (`<|eom|>`) AND opens second `to=self` with 16-tok loop! */
        output.push_back(minfo.eom_tok);
        output.push_back(12); output.push_back(13); output.push_back(minfo.msg_tok);
        append_productive_math_tokens(&output, 64, 99);
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 16; ++k) output.push_back(3100 + k);

        std::vector<std::string> order;
        tr.sync_committed(prompt, output, cfg, &minfo, [&](const ThinkLoopStepEvent& ev) {
            if (ev.left_think)     order.push_back("left_think");
            if (ev.stage1_entered) order.push_back("stage1_entered");
        });
        REQUIRE_EQ(order.size(), 2u);
        CHECK_EQ(order[0], std::string("left_think"));
        CHECK_EQ(order[1], std::string("stage1_entered"));
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage1Steer);
    }

    /* 7c. Small `loop_grace_tokens` (4, 16, 64) recovery on 100%-distinct tokens -> 0 false Stage 2. */
    for (int32_t small_grace : { 4, 16, 64 }) {
        CastThinkExitConfig cfg{};
        cfg.loop_detect            = true;
        cfg.loop_min_think_tokens  = 128;
        cfg.loop_window            = 128;
        cfg.loop_min_span          = 32;
        cfg.loop_min_repeats       = 3;
        cfg.loop_novelty_threshold = 0.28f;
        cfg.loop_grace_tokens      = small_grace;
        cfg.loop_steer_expert      = 1;
        cfg.sanitize();

        ReasoningSpan span{};
        span.open = 151667; span.close = 151668;
        span.set_open_seq(&span.open, 1);
        span.set_close_seq(&span.close, 1);

        const std::vector<int32_t> prompt = { 1, 151667 };
        std::vector<int32_t> output;
        append_productive_math_tokens(&output, 128, small_grace);
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 32; ++k) output.push_back(4200 + k);

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        int s1_enter = 0, s1_rec = 0, s2_enter = 0;
        auto cb = [&](const ThinkLoopStepEvent& ev) {
            if (ev.stage1_entered) ++s1_enter;
            if (ev.stage1_recovered) ++s1_rec;
            if (ev.stage2_entered) ++s2_enter;
        };
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ(s1_enter, 1);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Stage1Steer);

        /* Emit `small_grace` completely distinct tokens -> MUST recover cleanly, NEVER Stage 2! */
        for (int k = 0; k < small_grace; ++k) output.push_back(90000 + k);
        tr.sync_committed(prompt, output, cfg, nullptr, cb);
        CHECK_EQ(s1_rec, 1);
        CHECK_EQ(s2_enter, 0);
        CHECK_EQ((int)tr.stage(), (int)ThinkLoopStage::Idle);
    }

    /* 7d. `sync_committed` rollback (`output_seen > output.size()`). */
    {
        CastThinkExitConfig cfg{};
        cfg.loop_detect           = true;
        cfg.loop_min_think_tokens = 128;
        cfg.sanitize();

        ReasoningSpan span{};
        span.open = 151667; span.close = 151668;
        span.set_open_seq(&span.open, 1);
        span.set_close_seq(&span.close, 1);
        const std::vector<int32_t> prompt = { 1, 151667 };
        std::vector<int32_t> output;
        append_productive_math_tokens(&output, 200, 55);

        ThinkLoopStreamTracker tr;
        tr.init_span(span, prompt, 32u);
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent&) {});
        CHECK_EQ(tr.output_seen, 200u);

        output.resize(50);
        tr.sync_committed(prompt, output, cfg, nullptr, [&](const ThinkLoopStepEvent&) {});
        CHECK_EQ(tr.output_seen, 50u);
        CHECK_EQ(tr.state.det.total_think(), 50u);
        CHECK(!tr.is_armed());
    }

    /* 7e. `think_loop_resolve_steer_route` priority (`THINK_LATE` > `THINK_EARLY` > unmapped)
     *     and real `d_cast_on_rows` Stage-1 phase override verification. */
    {
        ControlVector cv{};
        cv.cast_loaded    = true;
        cv.cast_n_routes  = 3;
        cv.cast_n_experts = 4;
        /* Route 0: [e0, e1, e2], Route 1: [e2, e0, e3], Route 2: [e3, -1, e0] */
        cv.cast_rmap = { 0, 1, 2,  2, 0, 3,  3, -1, 0 };

        int32_t rt = -1, ph = 0;
        /* Expert 0 is in Route 0 THINK_EARLY and Route 1 THINK_LATE -> THINK_LATE wins! */
        CHECK(think_loop_resolve_steer_route(cv, 0, &rt, &ph));
        CHECK_EQ(rt, 1);
        CHECK_EQ(ph, 3);
        /* Expert 3 is only in Route 2 THINK_EARLY -> falls back to THINK_EARLY (phase 2). */
        CHECK(think_loop_resolve_steer_route(cv, 3, &rt, &ph));
        CHECK_EQ(rt, 2);
        CHECK_EQ(ph, 2);
        /* Unmapped expert returns false. */
        CHECK(!think_loop_resolve_steer_route(cv, 9, &rt, &ph));

        /* Real `d_cast_on_rows` Stage-1 phase override check! */
        Request req{};
        req.id       = 77;
        req.use_cast = true;
        req.prompt   = { 1, 2, 151667 };
        req.output   = { 50, 51, 52 }; /* 3 thinking tokens (< think_after = 24 -> normally phase 2) */
        req.sp.reasoning.open  = 151667;
        req.sp.reasoning.close = 151668;
        req.sp.reasoning.set_open_seq(&req.sp.reasoning.open, 1);
        req.sp.reasoning.set_close_seq(&req.sp.reasoning.close, 1);

        StepPlan plan{};
        StepEntry e{};
        e.req        = &req;
        e.seq        = req.id;
        e.card       = 4;
        e.is_prefill = false;
        e.n_tokens   = 1;
        plan.e.push_back(e);

        std::array<int32_t, 256>  steer_phase{};
        std::array<uint64_t, 256> steer_seq{};
        CastRuntimeConfig rcfg{};
        rcfg.think_after = 24;
        rcfg.think_ramp_start = 24;
        rcfg.think_ramp_end   = 24;
        rcfg.think_loop_steer_phase_by_card = steer_phase.data();
        rcfg.think_loop_steer_seq_by_card   = steer_seq.data();

        int32_t positions[1] = { 5 }; /* committed_last = 3 + 3 - 1 = 5 */
        int32_t cu_seqlens[2] = { 0, 1 };
        DeriveInput din{};
        din.plan       = &plan;
        din.n_seq      = 1;
        din.n_tok      = 1;
        din.positions  = positions;
        din.cu_seqlens = cu_seqlens;
        din.cast_cfg   = &rcfg;

        const DeriveRow* d_cast = derive_row(derive_index("cast_on_rows"));
        REQUIRE(d_cast != nullptr);
        int32_t out_row[1] = { 0 };
        int64_t n_out = 0;

        /* Idle: normal THINK_EARLY (phase 2). */
        REQUIRE_EQ(d_cast->fn(din, out_row, 1, &n_out), RAD_OK);
        CHECK_EQ(out_row[0] & 0xF, 2);

        /* Stage 1 armed on card 4 for seq 77 -> forces THINK_LATE (phase 3, scale_q8 == 0). */
        steer_phase[4] = 3;
        steer_seq[4]   = 77;
        REQUIRE_EQ(d_cast->fn(din, out_row, 1, &n_out), RAD_OK);
        CHECK_EQ(out_row[0] & 0xF, 3);
        CHECK_EQ((out_row[0] >> 20) & 0x3FF, 0);

        /* Wrong seq on card 4 (e.g. reused card after preemption) -> ignored, normal phase 2! */
        steer_seq[4] = 999;
        REQUIRE_EQ(d_cast->fn(din, out_row, 1, &n_out), RAD_OK);
        CHECK_EQ(out_row[0] & 0xF, 2);
    }

    /* 7f. Round-2 regressions:
     *     - Stale inherited `max_think_tokens` on a disabled `think_exit` block MUST NOT bypass
     *       the smooth ramp in `cast_think_exit_apply_loop_trigger()` (nor leave `max==0` on trig=0).
     *     - `enable_thinking: false` chat prompt with `req_had_span && !starts_open` and literal
     *       `[THINK]` in the prompt tail MUST NOT flip `starts_open = true` when `probe_prompt_open=false`. */
    {
        CastThinkExitConfig dis{};
        dis.enabled          = false;
        dis.max_think_tokens = 1024; /* stale inherited value from base think_exit */
        dis.min_think_tokens = 2048;
        dis.ramp_tokens      = 256;
        dis.bias_start       = 2.0f;
        dis.bias_max         = 15.0f;
        dis.sanitize();

        const CastThinkExitConfig armed = cast_think_exit_apply_loop_trigger(dis, 1500);
        CHECK(armed.enabled);
        CHECK_EQ(armed.max_think_tokens, 1500);
        CHECK_EQ(armed.min_think_tokens, 0);
        float prog = -1.0f;
        const float b0 = cast_think_exit_boost(armed, true, 1500, 0.0f, 1.0f, 1500, 8192, &prog);
        CHECK(std::fabs(b0 - 2.0f) < 1e-5f);
        CHECK(prog < 0.01f); /* smooth ramp starts at 0.0, NOT hard-forced 1.0! */

        const CastThinkExitConfig armed0 = cast_think_exit_apply_loop_trigger(dis, 0);
        CHECK(armed0.enabled);
        CHECK_EQ(armed0.max_think_tokens, 1); /* clamped >= 1 so boost is never disabled */

        /* Authoritative chat-template span (`starts_open == false`, `probe_prompt_open == false`)
         * with literal `[THINK]` in the user's question tail -> MUST stay out of thinking! */
        ReasoningSpan tekken{};
        tekken.open        = 34;
        tekken.close       = 35;
        tekken.starts_open = false;
        tekken.set_open_seq(&tekken.open, 1);
        tekken.set_close_seq(&tekken.close, 1);

        const std::vector<int32_t> prompt_literal_open = { 1, 2, 34, 4, 5 }; /* "What does [THINK] mean?" */
        std::vector<int32_t> vis_out;
        for (int rep = 0; rep < 20; ++rep)
            for (int k = 0; k < 48; ++k) vis_out.push_back(8100 + k);

        CastThinkExitConfig lcfg{};
        lcfg.loop_detect           = true;
        lcfg.loop_min_think_tokens = 128;
        lcfg.sanitize();

        ThinkLoopStreamTracker tr;
        tr.init_span(tekken, prompt_literal_open, 32u, /*probe_prompt_open=*/false);
        CHECK(!tr.was_in_think);
        int events = 0;
        tr.sync_committed(prompt_literal_open, vis_out, lcfg, nullptr,
                          [&](const ThinkLoopStepEvent&) { ++events; });
        CHECK_EQ(events, 0);
        CHECK(!tr.is_armed());
    }
}
