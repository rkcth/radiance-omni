// coproc_proto — bounded async non-blocking CPU worker pool.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_WORKER_POOL_HPP
#define COPROC_WORKER_POOL_HPP

#include <coproc/types.hpp>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

namespace coproc {

using WorkFn = std::function<CoResult(CancelFlag&)>;

struct WorkerPoolOptions {
  size_t worker_count = 2;
  size_t max_queue = 64;        // bounded: submit() never blocks
  size_t max_tracked_tasks = 4096; // hard cap; terminal entries are reaped first
  std::function<void()> on_complete; // optional non-blocking wakeup callback (invoked unlocked)
};

struct TaskView {
  uint64_t id = 0;
  bool done = false;
  bool timed_out = false;
  ErrorCode error = ErrorCode::Ok;
  std::string payload;
};

/// Non-blocking API contract:
///   * submit() returns 0 immediately if the bounded queue is full.
///   * poll() never blocks; it returns nullopt until the task is terminal.
///   * cancel() is idempotent and never blocks.
/// A task that exceeds its hard deadline is reported TIMEOUT exactly once;
/// late worker results are discarded and never leak partial output.
class WorkerPool {
public:
  explicit WorkerPool(WorkerPoolOptions opts = {});
  ~WorkerPool();

  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;

  /// Returns task id, or 0 if the queue is full / pool stopped.
  uint64_t submit(WorkFn fn, std::chrono::milliseconds timeout);

  /// Returns nullopt while pending. Once terminal, the same view is returned
  /// repeatedly until release() is called.
  std::optional<TaskView> poll(uint64_t id) const;

  /// Requests cooperative cancellation. If still pending, marks terminal
  /// CANCELLED immediately so poll() can never hang.
  bool cancel(uint64_t id);

  void release(uint64_t id);

  size_t pending() const;
  size_t workers() const { return workers_.size(); }

  /// Synchronously cancels all pending work, joins all worker threads, and
  /// clears the completion callback. Idempotent.
  void stop();

private:
  struct Task {
    uint64_t id = 0;
    WorkFn fn;
    Clock::time_point deadline{};
    mutable std::mutex mu;
    bool started = false;
    bool terminal = false;
    bool polled = false;
    bool timed_out = false;
    ErrorCode error = ErrorCode::Ok;
    std::string payload;
    CancelFlag cancel{false};
  };

  void run();
  void finish(const std::shared_ptr<Task>& t, CoResult r);
  void reap_locked(); // caller holds mu_

  WorkerPoolOptions opts_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Task>> queue_;
  std::unordered_map<uint64_t, std::shared_ptr<Task>> tasks_;
  std::vector<std::thread> workers_;
  uint64_t next_id_ = 1;
  bool stop_ = false;
};

} // namespace coproc

#endif // COPROC_WORKER_POOL_HPP
