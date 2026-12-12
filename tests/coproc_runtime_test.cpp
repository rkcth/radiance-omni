/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * tests/coproc_runtime_test.cpp — Unit tests for CoprocRuntime validation,
 * async math/text execution, wakeup callback synchronization, recursion
 * immunity, and synchronous worker teardown.
 */
#include "../core/coproc_runtime.h"
#include "../core/rad_core.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#ifdef RAD_OMNI_ONLY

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
    CHECK(rt.init(good, [&]() { wakes.fetch_add(1, std::memory_order_release); }, &err) == RAD_OK);
    CHECK(rt.enabled());
    CHECK(rt.has_tag("math"));
    CHECK(rt.has_tag("cas"));
    CHECK(rt.has_tag("text"));
    CHECK(!rt.has_tag("sym"));

    /* Async <math> call via StreamParser starting inside <think> (Qwen4 prompt style) */
    auto p = rt.make_parser(42, "projA", /*starts_in_think=*/true);
    CHECK(p != nullptr);
    if (!p) return;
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
    for (int iter = 0; iter < 500 && !done; ++iter) {
        done = p->poll();
        if (!done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(done.has_value());
    if (done) {
        CHECK(done->kind == coproc::ParserEvent::Kind::CallDone);
        CHECK(done->outcome.error == coproc::ErrorCode::Ok);
        CHECK(done->outcome.payload.find("4096") != std::string::npos);
    }
    /* Synchronize with worker completion callback (runs right after task->terminal). */
    for (int iter = 0; iter < 200 && wakes.load(std::memory_order_acquire) < 1; ++iter) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(wakes.load(std::memory_order_acquire) >= 1);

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
    for (int iter = 0; iter < 500 && !done2; ++iter) {
        done2 = p->poll();
        if (!done2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(done2.has_value());
    if (done2) {
        CHECK(done2->kind == coproc::ParserEvent::Kind::CallDone);
        CHECK(done2->outcome.error == coproc::ErrorCode::Ok);
        CHECK(done2->outcome.payload.find("3") != std::string::npos);
    }

    /* EngineInjected record containing <math> must remain 100% inert (zero recursion) */
    coproc::Token inj{"<math>99+1</math>", coproc::TokenOrigin::EngineInjected};
    auto ev_inj = p->push(inj);
    CHECK(!p->has_pending_call());
    for (const auto& ev : ev_inj) {
        CHECK(ev.kind == coproc::ParserEvent::Kind::Text);
    }

    /* Teardown while a parser still holds a shared_ptr to workers must join safely */
    rt.clear();
    CHECK(!rt.enabled());
    p.reset();
}

}  /* namespace */

int main() {
    test_coproc_runtime_validation_and_math_text();
    std::printf("coproc_runtime_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

#else

int main() {
    std::printf("coproc_runtime_test: skipped (RAD_OMNI_ONLY=OFF)\n");
    return 0;
}

#endif
