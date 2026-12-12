#include "test_common.hpp"

#include <coproc/worker_pool.hpp>

#include <atomic>
#include <thread>

using namespace coproc;

TEST(worker_pool_is_non_blocking_and_bounded) {
  WorkerPoolOptions opts;
  opts.worker_count = 1;
  opts.max_queue = 1;
  WorkerPool pool(opts);

  std::atomic<bool> release{false};
  std::atomic<bool> entered{false};
  auto slow = [&](CancelFlag& cancel) {
    entered.store(true);
    while (!release.load(std::memory_order_acquire) &&
           !cancel.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return CoResult::ok("done");
  };
  const uint64_t a = pool.submit(slow, std::chrono::milliseconds(1000));
  CHECK(a != 0);
  for (int i = 0; i < 200 && !entered.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(entered.load());
  const uint64_t b = pool.submit(slow, std::chrono::milliseconds(1000));
  CHECK(b != 0);
  const auto before = std::chrono::steady_clock::now();
  const uint64_t c = pool.submit(slow, std::chrono::milliseconds(1000));
  const auto elapsed = std::chrono::steady_clock::now() - before;
  CHECK_EQ(c, 0u); // bounded queue -> immediate refusal
  CHECK(elapsed < std::chrono::milliseconds(50));
  CHECK(!pool.poll(a).has_value());
  release.store(true);
  for (int i = 0; i < 200 && !pool.poll(a); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  auto va = pool.poll(a);
  CHECK(va.has_value());
  CHECK_EQ(va->error, ErrorCode::Ok);
  CHECK_EQ(va->payload, std::string("done"));
  for (int i = 0; i < 200 && !pool.poll(b); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(pool.poll(b).has_value());
  pool.release(a);
  pool.release(b);
  CHECK(!pool.poll(a).has_value());
}

TEST(worker_pool_enforces_hard_timeout) {
  WorkerPoolOptions opts;
  opts.worker_count = 1;
  WorkerPool pool(opts);
  auto slow = [&](CancelFlag& cancel) {
    for (int i = 0; i < 1000; ++i) {
      if (cancel.load(std::memory_order_acquire)) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return CoResult::ok("late");
  };
  const uint64_t id = pool.submit(slow, std::chrono::milliseconds(10));
  CHECK(id != 0);
  std::optional<TaskView> v;
  for (int i = 0; i < 200 && !v; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    v = pool.poll(id);
  }
  CHECK(v.has_value());
  CHECK_EQ(v->error, ErrorCode::Timeout);
  CHECK(v->timed_out);
  CHECK(v->payload.empty());
  // Late completion must not change the terminal view.
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  auto again = pool.poll(id);
  CHECK(again.has_value());
  CHECK_EQ(again->error, ErrorCode::Timeout);
  CHECK(again->payload.empty());
  pool.release(id);
}

TEST(worker_pool_cancel_is_terminal_and_immediate) {
  WorkerPoolOptions opts;
  opts.worker_count = 1;
  WorkerPool pool(opts);
  std::atomic<bool> entered{false};
  auto slow = [&](CancelFlag& cancel) {
    entered.store(true);
    while (!cancel.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return CoResult::ok("should-not-appear");
  };
  const uint64_t id = pool.submit(slow, std::chrono::milliseconds(5000));
  CHECK(id != 0);
  for (int i = 0; i < 200 && !entered.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(entered.load());
  CHECK(pool.cancel(id));
  auto v = pool.poll(id);
  CHECK(v.has_value());
  CHECK_EQ(v->error, ErrorCode::Cancelled);
  CHECK(v->payload.empty());
  CHECK(pool.cancel(id)); // idempotent
  pool.release(id);
}

TEST(worker_pool_converts_exceptions_to_internal_error) {
  WorkerPool pool;
  const uint64_t id = pool.submit(
      [](CancelFlag&) -> CoResult { throw std::runtime_error("boom"); },
      std::chrono::milliseconds(500));
  CHECK(id != 0);
  std::optional<TaskView> v;
  for (int i = 0; i < 200 && !v; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    v = pool.poll(id);
  }
  CHECK(v.has_value());
  CHECK_EQ(v->error, ErrorCode::Internal);
  CHECK(v->payload.empty());
  pool.release(id);
}

TEST(worker_pool_destruction_cancels_queued_work_without_draining) {
  std::atomic<int> executed{0};
  std::atomic<bool> block{true};
  std::atomic<bool> running_started{false};
  const auto before = std::chrono::steady_clock::now();
  {
    WorkerPoolOptions opts;
    opts.worker_count = 1;
    opts.max_queue = 16;
    WorkerPool pool(opts);
    auto running = pool.submit(
        [&](CancelFlag& cancel) {
          running_started.store(true);
          ++executed;
          while (block.load(std::memory_order_acquire) &&
                 !cancel.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
          return CoResult::ok("running");
        },
        std::chrono::milliseconds(5000));
    CHECK(running != 0);
    for (int i = 0; i < 200 && !running_started.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(running_started.load());
    for (int i = 0; i < 8; ++i) {
      CHECK(pool.submit([&](CancelFlag&) {
                        ++executed;
                        return CoResult::ok("queued");
                      }, std::chrono::milliseconds(5000)) != 0);
    }
    block.store(false);
    // Pool destructor runs here. It must not execute the eight queued items.
  }
  const auto elapsed = std::chrono::steady_clock::now() - before;
  CHECK_EQ(executed.load(), 1);
  CHECK(elapsed < std::chrono::milliseconds(1000));
}

TEST(worker_pool_skips_expired_queued_work) {
  WorkerPoolOptions opts;
  opts.worker_count = 1;
  opts.max_queue = 4;
  WorkerPool pool(opts);
  std::atomic<bool> release{false};
  std::atomic<bool> entered{false};
  auto blocker = pool.submit(
      [&](CancelFlag&) {
        entered.store(true);
        while (!release.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return CoResult::ok("blocker");
      },
      std::chrono::milliseconds(5000));
  CHECK(blocker != 0);
  for (int i = 0; i < 200 && !entered.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::atomic<bool> ran{false};
  const uint64_t expired = pool.submit(
      [&](CancelFlag&) {
        ran.store(true);
        return CoResult::ok("should-not-run");
      },
      std::chrono::milliseconds(5));
  CHECK(expired != 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(25));
  release.store(true);
  std::optional<TaskView> v;
  for (int i = 0; i < 500 && !v; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    v = pool.poll(expired);
  }
  CHECK(v.has_value());
  CHECK_EQ(v->error, ErrorCode::Timeout);
  CHECK(v->timed_out);
  CHECK(!ran.load());
  CHECK(pool.poll(blocker).has_value());
  pool.release(blocker);
  pool.release(expired);
}

TEST(worker_pool_reaps_terminal_tasks_and_bounds_tracking) {
  WorkerPoolOptions opts;
  opts.worker_count = 1;
  opts.max_queue = 2;
  opts.max_tracked_tasks = 2;
  WorkerPool pool(opts);
  for (int round = 0; round < 3; ++round) {
    const uint64_t id = pool.submit([](CancelFlag&) { return CoResult::ok("x"); },
                                    std::chrono::milliseconds(1000));
    CHECK(id != 0);
    for (int i = 0; i < 200 && !pool.poll(id); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(pool.poll(id).has_value());
    // Deliberately skip release(): the next submit must reap terminal entries.
  }
  CHECK(pool.pending() <= 2u);
}

TEST(worker_pool_submit_does_not_reap_unpolled_task_below_cap) {
  WorkerPoolOptions opts;
  opts.worker_count = 2;
  opts.max_queue = 8;
  opts.max_tracked_tasks = 64;
  WorkerPool pool(opts);

  const uint64_t a = pool.submit([](CancelFlag&) { return CoResult::ok("A"); },
                                 std::chrono::milliseconds(1000));
  CHECK(a != 0);
  // Let task A complete before polling it, then submit another task B.
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  const uint64_t b = pool.submit([](CancelFlag&) { return CoResult::ok("B"); },
                                 std::chrono::milliseconds(1000));
  CHECK(b != 0);
  std::optional<TaskView> va;
  for (int i = 0; i < 200 && !va; ++i) {
    va = pool.poll(a);
    if (!va) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(va.has_value());
  CHECK_EQ(va->error, ErrorCode::Ok);
  CHECK_EQ(va->payload, std::string("A"));
  std::optional<TaskView> vb;
  for (int i = 0; i < 200 && !vb; ++i) {
    vb = pool.poll(b);
    if (!vb) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(vb.has_value());
  CHECK_EQ(vb->payload, std::string("B"));
  pool.release(a);
  pool.release(b);
}

TEST(worker_pool_never_evicts_unpolled_terminal_tasks_at_cap) {
  WorkerPoolOptions opts;
  opts.worker_count = 1;
  opts.max_queue = 4;
  opts.max_tracked_tasks = 1;
  WorkerPool pool(opts);

  const uint64_t a = pool.submit([](CancelFlag&) { return CoResult::ok("A"); },
                                 std::chrono::milliseconds(1000));
  CHECK(a != 0);
  // Let A finish, but do NOT poll it yet.
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  // Cap is 1 and A is unpolled: submit() must fail closed (0) instead of
  // silently dropping A and hanging A's caller forever.
  CHECK_EQ(pool.submit([](CancelFlag&) { return CoResult::ok("B"); },
                       std::chrono::milliseconds(1000)),
           0u);
  // A is still intact and pollable!
  auto va = pool.poll(a);
  CHECK(va.has_value());
  CHECK_EQ(va->payload, std::string("A"));
  // Now that A has been polled, submit() reaps A and succeeds.
  const uint64_t c = pool.submit([](CancelFlag&) { return CoResult::ok("C"); },
                                 std::chrono::milliseconds(1000));
  CHECK(c != 0);
  std::optional<TaskView> vc;
  for (int i = 0; i < 200 && !vc; ++i) {
    vc = pool.poll(c);
    if (!vc) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(vc.has_value());
  CHECK_EQ(vc->payload, std::string("C"));
  pool.release(c);
}
