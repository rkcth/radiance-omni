// coproc_proto — bounded async worker pool implementation.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/worker_pool.hpp>

namespace coproc {

WorkerPool::WorkerPool(WorkerPoolOptions opts) : opts_(opts) {
  if (opts_.worker_count == 0) opts_.worker_count = 1;
  if (opts_.max_queue == 0) opts_.max_queue = 1;
  if (opts_.max_tracked_tasks == 0) opts_.max_tracked_tasks = 1;
  workers_.reserve(opts_.worker_count);
  for (size_t i = 0; i < opts_.worker_count; ++i) {
    workers_.emplace_back([this] { run(); });
  }
}

WorkerPool::~WorkerPool() {
  stop();
}

void WorkerPool::stop() {
  std::vector<std::shared_ptr<Task>> tasks;
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
    queue_.clear(); // workers observe stop_ and never drain queued work
    tasks.reserve(tasks_.size());
    for (auto& [id, task] : tasks_) {
      (void)id;
      task->cancel.store(true, std::memory_order_release);
      tasks.push_back(task);
    }
  }
  // Do not hold mu_ while taking task locks (a task fn may call back into the
  // pool). Queued tasks are failed immediately; running tasks are cancelled
  // cooperatively and joined below.
  for (auto& task : tasks) {
    std::lock_guard<std::mutex> task_lk(task->mu);
    if (!task->started && !task->terminal) {
      task->terminal = true;
      task->error = ErrorCode::Cancelled;
      task->payload.clear();
    }
  }
  cv_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) t.join();
  }
  opts_.on_complete = nullptr;
}

uint64_t WorkerPool::submit(WorkFn fn, std::chrono::milliseconds timeout) {
  if (!fn) return 0;
  constexpr auto kMaxTimeout = std::chrono::hours(24);
  if (timeout < std::chrono::milliseconds(0)) timeout = std::chrono::milliseconds(0);
  if (timeout > kMaxTimeout) timeout = kMaxTimeout;
  auto task = std::make_shared<Task>();
  task->fn = std::move(fn);
  task->deadline = Clock::now() + timeout;
  std::lock_guard<std::mutex> lk(mu_);
  if (stop_) return 0;
  if (queue_.size() >= opts_.max_queue) return 0;
  if (tasks_.size() >= opts_.max_tracked_tasks) {
    reap_locked();
  }
  if (tasks_.size() >= opts_.max_tracked_tasks) return 0;
  task->id = next_id_++;
  if (task->id == 0) task->id = next_id_++;
  queue_.push_back(task);
  tasks_.emplace(task->id, task);
  cv_.notify_one();
  return task->id;
}

std::optional<TaskView> WorkerPool::poll(uint64_t id) const {
  std::shared_ptr<Task> task;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tasks_.find(id);
    if (it == tasks_.end()) return std::nullopt;
    task = it->second;
  }
  std::lock_guard<std::mutex> lk(task->mu);
  if (!task->terminal && Clock::now() >= task->deadline) {
    // Hard deadline: mark TIMEOUT now. Worker's late result is discarded.
    task->terminal = true;
    task->timed_out = true;
    task->error = ErrorCode::Timeout;
    task->payload.clear();
    task->cancel.store(true, std::memory_order_release);
  }
  if (!task->terminal) return std::nullopt;
  task->polled = true;
  TaskView v;
  v.id = task->id;
  v.done = true;
  v.timed_out = task->timed_out;
  v.error = task->error;
  v.payload = task->payload;
  return v;
}

bool WorkerPool::cancel(uint64_t id) {
  std::shared_ptr<Task> task;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tasks_.find(id);
    if (it == tasks_.end()) return false;
    task = it->second;
  }
  std::lock_guard<std::mutex> lk(task->mu);
  task->cancel.store(true, std::memory_order_release);
  if (!task->terminal) {
    task->terminal = true;
    task->error = ErrorCode::Cancelled;
    task->payload.clear();
  }
  return true;
}

void WorkerPool::release(uint64_t id) {
  std::lock_guard<std::mutex> lk(mu_);
  tasks_.erase(id);
}

size_t WorkerPool::pending() const {
  std::lock_guard<std::mutex> lk(mu_);
  return tasks_.size();
}

void WorkerPool::finish(const std::shared_ptr<Task>& t, CoResult r) {
  bool transitioned = false;
  {
    std::lock_guard<std::mutex> lk(t->mu);
    if (t->terminal) return; // timed out / cancelled: discard late result
    if (Clock::now() >= t->deadline) {
      t->terminal = true;
      t->timed_out = true;
      t->error = ErrorCode::Timeout;
      t->payload.clear();
      transitioned = true;
    } else {
      t->terminal = true;
      t->error = r.error;
      t->payload = (r.error == ErrorCode::Ok) ? std::move(r.payload) : std::string();
      transitioned = true;
    }
  }
  if (transitioned && opts_.on_complete) {
    try { opts_.on_complete(); } catch (...) {}
  }
}

void WorkerPool::reap_locked() {
  // Evict ONLY terminal tasks already observed by poll() whose callers forgot
  // to call release(). Never evict unpolled terminal tasks, because doing so
  // would make poll(id) return nullopt indefinitely; if unpolled tasks fill
  // max_tracked_tasks, submit() fails closed with 0 (backpressure).
  // try_lock avoids lock-order inversion.
  for (auto it = tasks_.begin(); it != tasks_.end();) {
    const auto& task = it->second;
    if (!task->mu.try_lock()) {
      ++it;
      continue;
    }
    const bool evict = task->terminal && task->polled;
    task->mu.unlock();
    if (evict) {
      it = tasks_.erase(it);
    } else {
      ++it;
    }
  }
}

void WorkerPool::run() {
  for (;;) {
    std::shared_ptr<Task> task;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (stop_) return; // destructor already failed all queued tasks
      if (queue_.empty()) continue;
      task = std::move(queue_.front());
      queue_.pop_front();
    }
    if (!task) continue;
    WorkFn fn;
    {
      std::lock_guard<std::mutex> lk(task->mu);
      if (task->terminal) {
        task->fn = nullptr;
        continue; // cancelled/expired while queued
      }
      if (task->cancel.load(std::memory_order_acquire)) {
        task->terminal = true;
        task->error = ErrorCode::Cancelled;
        task->payload.clear();
        task->fn = nullptr;
        continue;
      }
      bool expired_in_queue = false;
      if (Clock::now() >= task->deadline) {
        task->terminal = true;
        task->timed_out = true;
        task->error = ErrorCode::Timeout;
        task->payload.clear();
        task->cancel.store(true, std::memory_order_release);
        task->fn = nullptr;
        expired_in_queue = true;
      }
      if (!expired_in_queue) {
        task->started = true;
        fn = std::move(task->fn);
        task->fn = nullptr;
      }
    }
    if (!fn) {
      if (opts_.on_complete) {
        try { opts_.on_complete(); } catch (...) {}
      }
      continue;
    }
    CoResult r;
    try {
      r = fn(task->cancel);
    } catch (...) {
      r = CoResult::fail(ErrorCode::Internal);
    }
    fn = nullptr; // release captured shared_ptrs immediately after run
    finish(task, std::move(r));
  }
}

} // namespace coproc
