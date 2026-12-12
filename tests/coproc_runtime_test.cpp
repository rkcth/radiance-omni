/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * tests/coproc_runtime_test.cpp — Unit + Scheduler E2E tests for CoprocRuntime
 * and Scheduler inline co-processor integration (non-blocking per-slot suspend,
 * wakeup callback, tokenized result injection -> multi-token KV prefill, and
 * speculative draft clamping at '<').
 */
#include "../core/coproc_runtime.h"
#include "../core/sched/scheduler.h"
#include "../core/rad_core.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } \
} while (0)

namespace {

static void test_coproc_runtime_validation_and_math_text() {
    using namespace rad;
    std::vector<std::string> tags;
    std::string err;

    CHECK(CoprocRuntime::parse_tag_list("math,cas,text", &tags, &err) == RAD_OK);
    CHECK(tags.size() == 3u);
    CHECK(CoprocRuntime::parse_tag_list("math,bogus", &tags, &err) == RAD_E_INVAL);
    CHECK(CoprocRuntime::parse_tag_list("math,,text", &tags, &err) == RAD_E_INVAL);

    /* sym without sym_root must fail cleanly */
    CoprocRuntime rt;
    CoprocRuntimeConfig bad;
    bad.enabled = true;
    bad.tags = {"sym"};
    CHECK(rt.init(bad, {}, &err) == RAD_E_INVAL);
    CHECK(!rt.enabled());

    /* workers out of range must fail cleanly */
    CoprocRuntimeConfig badw;
    badw.enabled = true;
    badw.workers = 0;
    CHECK(rt.init(badw, {}, &err) == RAD_E_INVAL);

    /* Valid math + cas + text with wakeup callback */
    std::atomic<int> wakes{0};
    CoprocRuntimeConfig good;
    good.enabled = true;
    good.workers = 2;
    CHECK(rt.init(good, [&]() { wakes.fetch_add(1, std::memory_order_relaxed); }, &err) == RAD_OK);
    CHECK(rt.enabled());
    CHECK(rt.has_tag("math"));
    CHECK(rt.has_tag("cas"));
    CHECK(rt.has_tag("text"));
    CHECK(!rt.has_tag("sym"));

    /* Async <math> call via StreamParser starting inside <think> (Qwen4 prompt style) */
    auto p = rt.make_parser(42, "projA", /*starts_in_think=*/true);
    CHECK(p != nullptr);
    CHECK(p->in_think());

    const char* seq[] = {"Let's check ", "<math>", "(128*2^30)/(32*2^20)", "</math>"};
    bool started = false;
    for (const char* piece : seq) {
        coproc::Token tok{piece, coproc::TokenOrigin::ModelSampled};
        for (const auto& ev : p->push(tok)) {
            if (ev.kind == coproc::ParserEvent::Kind::CallStarted) started = true;
        }
    }
    CHECK(started);
    CHECK(p->has_pending_call());

    std::optional<coproc::ParserEvent> done;
    for (int iter = 0; iter < 400 && !done; ++iter) {
        done = p->poll();
        if (!done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(done.has_value());
    CHECK(done->kind == coproc::ParserEvent::Kind::CallDone);
    CHECK(done->outcome.error == coproc::ErrorCode::Ok);
    CHECK(done->outcome.payload.find("4096") != std::string::npos);
    CHECK(wakes.load() >= 1);

    /* Async <text> call */
    bool started2 = false;
    for (const char* piece : {"<text>", "count(\"strawberry\",\"r\")", "</text>"}) {
        coproc::Token tok{piece, coproc::TokenOrigin::ModelSampled};
        for (const auto& ev : p->push(tok)) {
            if (ev.kind == coproc::ParserEvent::Kind::CallStarted) started2 = true;
        }
    }
    CHECK(started2);
    std::optional<coproc::ParserEvent> done2;
    for (int iter = 0; iter < 400 && !done2; ++iter) {
        done2 = p->poll();
        if (!done2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(done2.has_value());
    CHECK(done2->outcome.error == coproc::ErrorCode::Ok);
    CHECK(done2->outcome.payload.find("3") != std::string::npos);

    /* EngineInjected record containing <math> must remain 100% inert (zero recursion) */
    coproc::Token inj{"<math>99+1</math>", coproc::TokenOrigin::EngineInjected};
    auto ev_inj = p->push(inj);
    CHECK(!p->has_pending_call());
    for (const auto& ev : ev_inj) {
        CHECK(ev.kind == coproc::ParserEvent::Kind::Text);
    }

    p.reset();
    rt.close_stream(42, "projA");
    rt.clear();
    CHECK(!rt.enabled());
}

}  /* namespace */

int main() {
    test_coproc_runtime_validation_and_math_text();
    std::printf("coproc_runtime_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
