/* core/server/omni_lua_pool.h -- Process-isolated worker pool for native `omni_lua`.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Threat-model scope:
 *   Hard crash, OOM, C-backtracking hang, FD-leak, and environment-secret isolation around
 *   untrusted model-generated Lua 5.4 scripts so Lua VM failures can never crash, hang, or
 *   corrupt the GPU-owning `radiance` process.
 *
 * Concurrency & Linux lifetime invariants:
 *   - One dedicated long-lived manager thread performs ALL `posix_spawn()` calls so
 *     `PR_SET_PDEATHSIG(SIGKILL)` never triggers when an ephemeral HTTP worker thread exits.
 *   - Every worker slot is protected by a single-owner mutex for `kill(-pid, SIGKILL)` +
 *     `waitpid(pid, ...)` + pipe FD closure, eliminating PID-reuse races.
 *   - Parent-side pipe ends are `O_NONBLOCK` and driven by a single `poll()` loop alongside an
 *     optional cancellation `eventfd` for <1 ms abort wakeup.
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace rad {
namespace server {

struct OmniLuaConfig {
    std::string cos_exec_cli_path;          /* absolute path to cos_exec_cli (or auto-discovered) */
    int         max_workers       = 2;      /* bounded in [1, 16] */
    int         timeout_ms        = 10000;  /* default per-call timeout [100, 30000] */
    size_t      max_input_bytes   = 32768;  /* 32 KiB script cap */
    size_t      max_wire_bytes    = 262144; /* 256 KiB wire-line cap */
    size_t      max_output_bytes  = 4096;   /* 4 KiB UTF-8-safe head+tail output cap */
    /* Optional custom argv override for adversarial unit tests (replaces default
     * `--no-kb --sandbox-worker --exec-timeout-ms <N>` when non-empty). */
    std::vector<std::string> extra_args_override;
};

struct OmniLuaResult {
    bool        ok               = false;
    bool        is_error         = true;
    bool        transient_error  = false;   /* true on timeout/cancel/worker-crash (never memoize!) */
    bool        truncated        = false;
    size_t      truncated_bytes  = 0;
    bool        binary_sanitized = false;
    std::string hex_preview;
    std::string status           = "ERR";
    std::string code             = "INTERNAL";
    std::string text;
    double      latency_ms       = 0.0;
};

/* Exe-anchored auto-discovery for `cos_exec_cli` (ZERO CWD `build/` fallback!).
 * Search order:
 *   1. `explicit_path` (CLI `--omni-cos-cli`),
 *   2. `RADIANCE_COS_EXEC_CLI` env var,
 *   3. `<exe_dir>/cos_exec_cli` (via `readlink("/proc/self/exe")`),
 *   4. `$RADIANCE_HOME/bin/cos_exec_cli`,
 *   5. `/opt/radiance/bin/cos_exec_cli`, `/usr/local/bin/cos_exec_cli`. */
std::string discover_cos_exec_cli(const std::string& explicit_path = "");

/* UTF-8-safe head+tail truncation helper shared across omni_lua and omni_kb. */
std::string utf8_safe_head_tail_cap(std::string_view s, size_t max_bytes,
                                    size_t* out_truncated_bytes = nullptr);

/* Adjust Lua error line numbers by subtracting `prelude_lines` and append sandbox hints. */
std::string adjust_omni_lua_error(std::string_view text, int prelude_lines);

/* Exact hermetic Lua 5.4 prelude/postlude & line count (exposed for tests). */
std::string_view omni_lua_prelude();
std::string_view omni_lua_postlude();
int              omni_lua_prelude_lines();

class OmniLuaPool {
public:
    explicit OmniLuaPool(OmniLuaConfig cfg);
    ~OmniLuaPool();

    OmniLuaPool(const OmniLuaPool&) = delete;
    OmniLuaPool& operator=(const OmniLuaPool&) = delete;

    bool available() const noexcept { return !cfg_.cos_exec_cli_path.empty(); }
    const OmniLuaConfig& config() const noexcept { return cfg_; }
    int max_workers() const noexcept { return cfg_.max_workers; }

    /* Execute a Lua 5.4 script (with prelude/postlude + REPL fallback + line-shift + cap).
     * Thread-safe; respects `cancel` flag, `wake_eventfd` (>= 0), and `timeout_ms` (<= 0 uses default). */
    OmniLuaResult execute(std::string_view code,
                          std::atomic<bool>* cancel = nullptr,
                          int wake_eventfd = -1,
                          int timeout_ms = 0);

    /* Execute raw command line (e.g. `EXEC lua\t...`) directly for adversarial unit tests. */
    OmniLuaResult execute_raw_lua(std::string_view raw_lua_code,
                                  std::atomic<bool>* cancel = nullptr,
                                  int wake_eventfd = -1,
                                  int timeout_ms = 0);

    /* Kill and reap all live worker children cleanly (called automatically by ~OmniLuaPool). */
    void shutdown();

    /* Test/observability helper: returns PID of slot `idx` (<= 0 if not spawned). */
    int64_t worker_pid_for_test(size_t idx) const;

private:
    struct WorkerSlot {
        mutable std::mutex mu;
        int64_t            pid    = -1;
        int                pidfd  = -1; /* Linux pidfd when available (PID-reuse proof) */
        int                in_fd  = -1; /* parent write end (O_NONBLOCK | O_CLOEXEC) */
        int                out_fd = -1; /* parent read end  (O_NONBLOCK | O_CLOEXEC) */
        std::string        read_buf;
    };

    struct SpawnReq {
        int         exec_timeout_ms = 12000;
        bool        done            = false;
        bool        abandoned       = false; /* caller timed out / cancelled before spawn finished */
        int64_t     pid             = -1;
        int         pidfd           = -1;
        int         in_fd           = -1;
        int         out_fd          = -1;
        std::string err;
        std::mutex              mu;
        std::condition_variable cv;
    };

    void manager_loop();
    bool spawn_child_on_manager(int exec_timeout_ms, int64_t* out_pid, int* out_pidfd,
                                int* out_in_fd, int* out_out_fd, std::string* out_err);
    bool request_spawn(int exec_timeout_ms,
                       std::atomic<bool>* cancel,
                       std::chrono::steady_clock::time_point deadline,
                       int64_t* out_pid, int* out_pidfd,
                       int* out_in_fd, int* out_out_fd, std::string* out_err);
    static void kill_and_reap_locked(WorkerSlot& slot);

    int  acquire_slot(std::atomic<bool>* cancel, int wake_eventfd,
                      std::chrono::steady_clock::time_point deadline);
    void release_slot(int idx);

    enum class IoStatus { Ok, EofBeforeWrite, EofAfterWrite, Timeout, Cancelled, WireLimit, Error };
    IoStatus roundtrip_locked(WorkerSlot& slot, const std::string& wire_line,
                              std::atomic<bool>* cancel, int wake_eventfd,
                              std::chrono::steady_clock::time_point deadline,
                              std::string* out_line, std::string* out_err);

    OmniLuaResult exec_once(std::string_view lua_source,
                            std::atomic<bool>* cancel, int wake_eventfd,
                            std::chrono::steady_clock::time_point deadline,
                            int timeout_ms);

    OmniLuaConfig cfg_;
    std::vector<std::unique_ptr<WorkerSlot>> slots_;

    /* Pool checkout & active-call drain state */
    std::mutex              pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable active_cv_;
    std::deque<int>         free_slots_;
    size_t                  active_calls_ = 0;
    bool                    stopping_ = false;
    bool                    shutdown_done_ = false;

    /* Dedicated spawn manager thread state (Linux PR_SET_PDEATHSIG safety) */
    std::mutex                         mgr_mu_;
    std::condition_variable            mgr_cv_;
    std::deque<std::shared_ptr<SpawnReq>> spawn_queue_;
    bool                               mgr_stop_ = false;
    std::thread                        manager_thread_;
};

}  /* namespace server */
}  /* namespace rad */

#endif /* RAD_OMNI_ONLY */
