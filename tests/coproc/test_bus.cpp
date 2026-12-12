#include "test_common.hpp"

#include <coproc/bus.hpp>

#include <memory>
#include <thread>

using namespace coproc;

namespace {

class FakeCoproc : public ICoprocessor {
public:
  std::string tag() const override { return "sym"; }
  PermissionClass permission() const override {
    return PermissionClass::LocalReadOnlyIndex;
  }
  CoProcessorLimits limits() const override {
    CoProcessorLimits l;
    l.max_input_bytes = 16;
    l.max_output_bytes = 32;
    l.timeout = std::chrono::milliseconds(5);
    return l;
  }
  CoResult execute(const CoRequest& req, CancelFlag&) override {
    return CoResult::ok("echo:" + req.query);
  }
};

struct Hooks : ICheckpointHooks {
  int starts = 0;
  int rollbacks = 0;
  std::string last_handle;
  void on_call_start(const CallInfo&) override { ++starts; }
  void on_trigger_rollback_and_inject(const CallInfo&,
                                      const CallOutcome& out) override {
    ++rollbacks;
    last_handle = out.handle;
  }
};

} // namespace

TEST(permission_classes_are_only_two) {
  CHECK_EQ(to_string(PermissionClass::PureOfflineDeterministic),
           std::string_view("PureOfflineDeterministic"));
  CHECK_EQ(to_string(PermissionClass::LocalReadOnlyIndex),
           std::string_view("LocalReadOnlyIndex"));
  CHECK_EQ(to_string(ErrorCode::LimitExceeded), std::string_view("LIMIT_EXCEEDED"));
  CHECK_EQ(to_string(ErrorCode::BudgetExhausted), std::string_view("BUDGET_EXHAUSTED"));
}

TEST(grammar_rejects_bad_tags_and_bodies) {
  CHECK(is_valid_tag_name("sym"));
  CHECK(is_valid_tag_name("my-coproc_2"));
  CHECK(!is_valid_tag_name(""));
  CHECK(!is_valid_tag_name("Sym"));
  CHECK(!is_valid_tag_name("a b"));
  CHECK(!is_valid_tag_name(std::string(33, 'a')));
  CHECK(is_valid_query_body("sig:foo", 16));
  CHECK(!is_valid_query_body("", 16));
  CHECK(!is_valid_query_body("a<b", 16));
  CHECK(!is_valid_query_body("a>b", 16));
  CHECK(!is_valid_query_body("abcdef", 5));
}

TEST(bus_enforces_single_outstanding) {
  CoprocBus bus;
  CHECK(bus.register_coprocessor(std::make_shared<FakeCoproc>()));
  CHECK(!bus.register_coprocessor(std::make_shared<FakeCoproc>()));
  CHECK(bus.begin_turn("s1"));
  CallInfo a;
  a.stream_id = "s1";
  a.tag = "sym";
  a.canonical_query = "sig:a";
  a.call_id = bus.allocate_call_id();
  ErrorCode why = ErrorCode::Ok;
  CHECK(bus.try_begin_call("s1", a, why));
  CHECK(bus.has_outstanding("s1"));
  CallInfo b = a;
  b.call_id = bus.allocate_call_id();
  b.canonical_query = "sig:b";
  CHECK(!bus.try_begin_call("s1", b, why));
  CHECK_EQ(why, ErrorCode::Denied);
  bus.abort_call("s1", a.call_id);
  CHECK(!bus.has_outstanding("s1"));
  CHECK(bus.try_begin_call("s1", b, why));
}

TEST(bus_enforces_call_budget_and_duplicate_cooldown) {
  CoprocBus bus;
  SchedulerConfig cfg;
  cfg.max_calls_per_turn = 2;
  cfg.max_injected_bytes_per_turn = 100;
  CoprocBus bus2(cfg);
  CHECK(bus2.register_coprocessor(std::make_shared<FakeCoproc>()));
  TagPolicy pol;
  pol.max_calls_per_turn = 2;
  pol.duplicate_cooldown_calls = 2;
  pol.max_injected_bytes_per_turn = 100;
  CHECK(bus2.set_tag_policy("sym", pol));
  CHECK(bus2.begin_turn("s"));

  CallInfo a;
  a.tag = "sym";
  a.canonical_query = "sig:a";
  a.call_id = bus2.allocate_call_id();
  ErrorCode why;
  CHECK(bus2.try_begin_call("s", a, why));
  CallOutcome o = bus2.complete_call("s", a, CoResult::ok("12345"));
  CHECK_EQ(o.error, ErrorCode::Ok);
  CHECK_EQ(bus2.injected_bytes_this_turn("s"), 5u);

  CallInfo dup = a;
  dup.call_id = bus2.allocate_call_id();
  CHECK(!bus2.try_begin_call("s", dup, why));
  CHECK_EQ(why, ErrorCode::BudgetExhausted);

  CallInfo b = a;
  b.canonical_query = "sig:b";
  b.call_id = bus2.allocate_call_id();
  CHECK(bus2.try_begin_call("s", b, why));
  CHECK(bus2.complete_call("s", b, CoResult::ok("12345")).error == ErrorCode::Ok);
  CHECK_EQ(bus2.calls_this_turn("s"), 2u);

  CallInfo c = a;
  c.canonical_query = "sig:c";
  c.call_id = bus2.allocate_call_id();
  CHECK(!bus2.try_begin_call("s", c, why));
  CHECK_EQ(why, ErrorCode::BudgetExhausted);
}

TEST(injected_byte_cap_never_injects_partial) {
  SchedulerConfig cfg;
  cfg.max_injected_bytes_per_turn = 10;
  CoprocBus bus(cfg);
  TagPolicy pol;
  pol.max_injected_bytes_per_turn = 10;
  pol.duplicate_cooldown_calls = 0;
  CHECK(bus.set_tag_policy("sym", pol));
  CHECK(bus.begin_turn("s"));
  CallInfo a;
  a.tag = "sym";
  a.canonical_query = "sig:a";
  a.call_id = bus.allocate_call_id();
  ErrorCode why;
  CHECK(bus.try_begin_call("s", a, why));
  CallOutcome out = bus.complete_call("s", a, CoResult::ok(std::string(11, 'x')));
  CHECK_EQ(out.error, ErrorCode::BudgetExhausted);
  CHECK(out.payload.empty());
  CHECK_EQ(bus.injected_bytes_this_turn("s"), 0u);
}

TEST(hooks_receive_start_and_rollback) {
  CoprocBus bus;
  Hooks h;
  bus.set_checkpoint_hooks(&h);
  CHECK(bus.begin_turn("s"));
  CallInfo a;
  a.tag = "sym";
  a.canonical_query = "sig:a";
  a.call_id = bus.allocate_call_id();
  ErrorCode why;
  CHECK(bus.try_begin_call("s", a, why));
  bus.notify_call_start(a);
  CHECK_EQ(h.starts, 1);
  CallOutcome out = bus.complete_call("s", a, CoResult::ok("payload"));
  CHECK_EQ(h.rollbacks, 1);
  CHECK_EQ(out.error, ErrorCode::Ok);
}

TEST(tag_policy_disable_is_enforced) {
  CoprocBus bus;
  TagPolicy pol;
  pol.enabled = false;
  CHECK(bus.set_tag_policy("sym", pol));
  CHECK(bus.begin_turn("s"));
  CallInfo a;
  a.tag = "sym";
  a.canonical_query = "sig:a";
  a.call_id = bus.allocate_call_id();
  ErrorCode why;
  CHECK(!bus.try_begin_call("s", a, why));
  CHECK_EQ(why, ErrorCode::Denied);
}

TEST(canonical_record_is_engine_injectable) {
  CallInfo info;
  info.tag = "sym";
  info.call_id = 7;
  CallOutcome out;
  out.error = ErrorCode::Ok;
  out.payload = "sig:x";
  out.handle = "#r1";
  const std::string rec = canonical_result_record(info, out);
  CHECK(rec.find("tag=\"sym\"") != std::string::npos);
  CHECK(rec.find("handle=\"#r1\"") != std::string::npos);
  CHECK(rec.find("sig:x") != std::string::npos);
}

namespace {
struct StressHooks : ICheckpointHooks {
  std::mutex mu;
  int starts = 0;
  int rollbacks = 0;
  int aborts = 0;
  int emits = 0;
  void on_call_start(const CallInfo&) override {
    std::lock_guard<std::mutex> lk(mu);
    ++starts;
  }
  void on_trigger_rollback_and_inject(const CallInfo&,
                                      const CallOutcome&) override {
    std::lock_guard<std::mutex> lk(mu);
    ++rollbacks;
  }
  void on_call_abort(const std::string&, const std::string&) override {
    std::lock_guard<std::mutex> lk(mu);
    ++aborts;
  }
  void on_emit_rollback_and_inject(const std::string&, const std::string&,
                                   const std::string&) override {
    std::lock_guard<std::mutex> lk(mu);
    ++emits;
  }
};
}

TEST(tag_policy_returns_safe_value_snapshot) {
  CoprocBus bus;
  TagPolicy p;
  p.max_calls_per_turn = 3;
  CHECK(bus.set_tag_policy("sym", p));
  auto snapshot = bus.tag_policy("sym");
  CHECK(snapshot.has_value());
  CHECK_EQ(snapshot->max_calls_per_turn, 3u);
  p.max_calls_per_turn = 99;
  CHECK(bus.set_tag_policy("sym", p));
  CHECK_EQ(snapshot->max_calls_per_turn, 3u); // old value remains immutable
  CHECK(!bus.tag_policy("missing").has_value());
}

TEST(per_stream_and_per_tag_budgets_are_independent) {
  SchedulerConfig cfg;
  cfg.max_calls_per_turn = 10;
  cfg.max_injected_bytes_per_turn = 1000;
  CoprocBus bus(cfg);
  TagPolicy sym;
  sym.max_calls_per_turn = 1;
  sym.max_injected_bytes_per_turn = 5;
  sym.duplicate_cooldown_calls = 0;
  TagPolicy other = sym;
  CHECK(bus.set_tag_policy("sym", sym));
  CHECK(bus.set_tag_policy("other", other));
  CHECK(bus.begin_turn("s"));
  CallInfo a;
  a.tag = "sym";
  a.canonical_query = "a";
  a.call_id = bus.allocate_call_id();
  ErrorCode why;
  CHECK(bus.try_begin_call("s", a, why));
  CHECK_EQ(bus.complete_call("s", a, CoResult::ok("12345")).error, ErrorCode::Ok);
  CHECK_EQ(bus.calls_this_turn("s"), 1u);
  CHECK_EQ(bus.tag_calls_this_turn("s", "sym"), 1u);
  CHECK_EQ(bus.injected_bytes_this_turn("s"), 5u);
  CHECK_EQ(bus.tag_injected_bytes_this_turn("s", "sym"), 5u);

  CallInfo b = a;
  b.tag = "other";
  b.canonical_query = "b";
  b.call_id = bus.allocate_call_id();
  CHECK(bus.try_begin_call("s", b, why)); // unaffected by sym's exhausted tag budget
  CHECK_EQ(bus.complete_call("s", b, CoResult::ok("abcde")).error, ErrorCode::Ok);
  CHECK_EQ(bus.calls_this_turn("s"), 2u);
  CHECK_EQ(bus.tag_calls_this_turn("s", "sym"), 1u);
  CHECK_EQ(bus.tag_calls_this_turn("s", "other"), 1u);
  CHECK_EQ(bus.injected_bytes_this_turn("s"), 10u);
}

TEST(stream_table_close_and_eviction_are_bounded) {
  SchedulerConfig cfg;
  cfg.max_streams = 2;
  CoprocBus bus(cfg);
  CHECK(bus.begin_turn("a"));
  CHECK(bus.begin_turn("b"));
  CHECK_EQ(bus.stream_count(), 2u);
  CHECK(bus.begin_turn("c")); // evicts an idle LRU stream
  CHECK_EQ(bus.stream_count(), 2u);
  CHECK(bus.close_stream("c"));
  CHECK_EQ(bus.stream_count(), 1u);
  CHECK(!bus.close_stream("missing"));

  CallInfo info;
  info.tag = "sym";
  info.canonical_query = "x";
  info.call_id = bus.allocate_call_id();
  ErrorCode why;
  CHECK(bus.try_begin_call("a", info, why));
  CHECK(!bus.close_stream("a")); // outstanding is not evicted/closed
  bus.abort_call("a", info.call_id);
  CHECK(bus.close_stream("a"));
}

TEST(concurrent_bus_policy_hooks_stream_stress) {
  CoprocBus bus;
  StressHooks hooks;
  bus.set_checkpoint_hooks(&hooks);
  CHECK(bus.register_coprocessor(std::make_shared<FakeCoproc>()));
  std::atomic<bool> start{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t] {
      while (!start.load(std::memory_order_acquire)) {
      }
      const std::string tag = (t % 2 == 0) ? "sym" : "other";
      for (int i = 0; i < 1000; ++i) {
        TagPolicy p;
        p.max_calls_per_turn = 10000;
        p.max_injected_bytes_per_turn = 100000;
        p.duplicate_cooldown_calls = (i % 7 == 0) ? 0 : 2;
        bus.set_tag_policy(tag, p);
        auto snapshot = bus.tag_policy(tag);
        CHECK(snapshot.has_value());
        const std::string stream = "s" + std::to_string(t);
        bus.begin_turn(stream);
        CallInfo info;
        info.stream_id = stream;
        info.tag = tag;
        info.canonical_query = "q" + std::to_string(i);
        info.call_id = bus.allocate_call_id();
        ErrorCode why;
        if (bus.try_begin_call(stream, info, why)) {
          bus.notify_call_start(info);
          bus.complete_call(stream, info,
                            CoResult::ok(std::string(i % 11, 'x')));
        } else {
          bus.notify_call_abort(stream, tag);
        }
        if (i % 97 == 0) bus.notify_call_abort(stream, tag);
        if (i % 101 == 0) bus.close_stream(stream);
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (auto& t : threads) t.join();
  bus.set_checkpoint_hooks(nullptr);
  CHECK(hooks.starts > 0);
  CHECK(hooks.rollbacks > 0);
  CHECK(hooks.aborts > 0);
  CHECK(bus.stream_count() <= 1024u); // default hard cap
}

TEST(bus_rejects_mismatched_complete_call_without_disturbing_active) {
  CoprocBus bus;
  Hooks h;
  bus.set_checkpoint_hooks(&h);
  CHECK(bus.begin_turn("s1"));
  CallInfo a;
  a.stream_id = "s1";
  a.tag = "sym";
  a.canonical_query = "sig:a";
  a.call_id = bus.allocate_call_id();
  ErrorCode why = ErrorCode::Ok;
  CHECK(bus.try_begin_call("s1", a, why));

  CallInfo wrong = a;
  wrong.call_id = a.call_id + 999;
  CallOutcome denied = bus.complete_call("s1", wrong, CoResult::ok("spoof"));
  CHECK_EQ(denied.error, ErrorCode::Denied);
  CHECK(denied.payload.empty());
  CHECK_EQ(h.rollbacks, 0); // unmatched completion must NEVER trigger rollback hook
  CHECK(bus.has_outstanding("s1")); // active call still intact

  CallOutcome ok = bus.complete_call("s1", a, CoResult::ok("real"));
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK_EQ(ok.payload, std::string("real"));
  CHECK_EQ(h.rollbacks, 1);
  CHECK(!bus.has_outstanding("s1"));
  bus.set_checkpoint_hooks(nullptr);
}

TEST(bus_enforces_tenant_ownership_on_stream_id) {
  CoprocBus bus;
  CHECK(bus.begin_turn("shared-id", "tenant-a"));
  // Tenant B AND empty-tenant wildcard cannot reset, close, abort, or submit
  // calls on Tenant A's bound stream.
  CHECK(!bus.begin_turn("shared-id", "tenant-b"));
  CHECK(!bus.begin_turn("shared-id", ""));
  CHECK(!bus.close_stream("shared-id", "tenant-b"));
  CHECK(!bus.close_stream("shared-id", ""));

  CallInfo b_call;
  b_call.stream_id = "shared-id";
  b_call.tenant = "tenant-b";
  b_call.tag = "sym";
  b_call.canonical_query = "sig:x";
  b_call.call_id = bus.allocate_call_id();
  ErrorCode why = ErrorCode::Ok;
  CHECK(!bus.try_begin_call("shared-id", b_call, why));
  CHECK_EQ(why, ErrorCode::Denied);

  // Tenant A opens an outstanding call; Tenant B and empty-tenant cannot abort it.
  CallInfo a_call = b_call;
  a_call.tenant = "tenant-a";
  CHECK(bus.try_begin_call("shared-id", a_call, why));
  bus.abort_call("shared-id", a_call.call_id, "tenant-b");
  bus.abort_call("shared-id", a_call.call_id, "");
  CHECK(bus.has_outstanding("shared-id"));
  CHECK_EQ(bus.complete_call("shared-id", a_call, CoResult::ok("ok")).error,
           ErrorCode::Ok);
  CHECK(bus.close_stream("shared-id", "tenant-a"));
}
