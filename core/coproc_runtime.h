/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * core/coproc_runtime.h — Radiance Omni Inline Co-Processor Runtime.
 *
 * Owns the engine-scoped CoprocBus, RegisterStore, bounded CPU WorkerPool, and
 * registered offline deterministic / read-only co-processors (<math>/<cas>, <text>,
 * optional <sym>), plus per-sequence StreamParser factory and lightweight atomic
 * telemetry counters. Zero external dependencies, zero GPU interaction.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#ifdef RAD_OMNI_ONLY
#include <coproc/bus.hpp>
#include <coproc/math_coproc.hpp>
#include <coproc/register_store.hpp>
#include <coproc/stream_parser.hpp>
#include <coproc/sym_coproc.hpp>
#include <coproc/text_coproc.hpp>
#include <coproc/worker_pool.hpp>
#endif

namespace rad {

struct CoprocRuntimeConfig {
    bool                     enabled = false;
    std::vector<std::string> tags;          /* empty => default {"math","cas","text"} (+ "sym" if sym_root set) */
    std::string              sym_root;      /* optional local read-only project root for <sym> */
    int                      workers = 2;   /* bounded 1..16 */
    size_t                   max_calls_per_turn = 16;
    size_t                   max_injected_bytes_per_turn = 16384;
};

struct CoprocTelemetry {
    uint64_t calls_started   = 0;
    uint64_t calls_ok        = 0;
    uint64_t calls_err       = 0;
    uint64_t injected_tokens = 0;
};

class CoprocRuntime {
public:
    CoprocRuntime() = default;
    ~CoprocRuntime();

    CoprocRuntime(const CoprocRuntime&) = delete;
    CoprocRuntime& operator=(const CoprocRuntime&) = delete;

    /* Parses comma-separated tag list into out. Rejects empty/invalid tokens. */
    static int parse_tag_list(std::string_view csv, std::vector<std::string>* out,
                              std::string* err = nullptr);

    /* Validates and starts the co-processor runtime. Returns RAD_OK (0) or negative RAD_E_*. */
    int init(const CoprocRuntimeConfig& cfg, std::function<void()> wake_fn = {},
             std::string* err = nullptr);

    /* Stops worker pool cleanly and releases all co-processors. Safe to call repeatedly. */
    void clear();

    bool enabled() const noexcept { return enabled_; }
    const std::vector<std::string>& enabled_tags() const noexcept { return enabled_tags_; }
    bool has_tag(std::string_view tag) const noexcept;

#ifdef RAD_OMNI_ONLY
    /* Creates a per-request StreamParser bound to this runtime's Bus/RegisterStore/WorkerPool.
     * Returns nullptr if runtime is disabled or the intersected tag set is empty. */
    std::unique_ptr<coproc::StreamParser> make_parser(
        uint64_t req_id,
        const std::string& tenant,
        bool starts_in_think,
        const std::vector<std::string>& req_tags_override = {}) const;

    /* Releases per-stream budget/cooldown tracking in CoprocBus on request close. */
    void close_stream(uint64_t req_id, const std::string& tenant = {}) const;

    /* Formats the engine-injected record string (with surrounding newlines) from a CallOutcome. */
    static std::string format_injection_record(const coproc::CallOutcome& outcome);
#endif

    void note_call_started() const noexcept { calls_started_.fetch_add(1, std::memory_order_relaxed); }
    void note_call_done(bool ok, uint64_t inj_toks) const noexcept {
        if (ok) calls_ok_.fetch_add(1, std::memory_order_relaxed);
        else    calls_err_.fetch_add(1, std::memory_order_relaxed);
        injected_tokens_.fetch_add(inj_toks, std::memory_order_relaxed);
    }
    CoprocTelemetry telemetry() const noexcept {
        CoprocTelemetry t;
        t.calls_started   = calls_started_.load(std::memory_order_relaxed);
        t.calls_ok        = calls_ok_.load(std::memory_order_relaxed);
        t.calls_err       = calls_err_.load(std::memory_order_relaxed);
        t.injected_tokens = injected_tokens_.load(std::memory_order_relaxed);
        return t;
    }

private:
    bool                     enabled_ = false;
    std::vector<std::string> enabled_tags_;
    uint64_t                 sym_snapshot_gen_ = 0;

#ifdef RAD_OMNI_ONLY
    std::unique_ptr<coproc::CoprocBus>      bus_;
    std::unique_ptr<coproc::RegisterStore>  regs_;
    std::shared_ptr<coproc::WorkerPool>     workers_;
    std::shared_ptr<coproc::SymCoprocessor> sym_coproc_;
#endif

    mutable std::atomic<uint64_t> calls_started_{0};
    mutable std::atomic<uint64_t> calls_ok_{0};
    mutable std::atomic<uint64_t> calls_err_{0};
    mutable std::atomic<uint64_t> injected_tokens_{0};
};

}  /* namespace rad */
