#include "test_common.hpp"

#include <coproc/cos_bus_abi_v1.h>
#include <coproc/math_coproc.hpp>
#include <coproc/register_store.hpp>
#include <coproc/stream_parser.hpp>
#include <coproc/worker_pool.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace coproc;

namespace {

CoResult run_query(MathCoprocessor& cp, const std::string& query,
                   CancelFlag& cancel) {
  CoRequest req;
  req.tag = "math";
  req.query = query;
  return cp.execute(req, cancel);
}

const ParserEvent* find_event(const std::vector<ParserEvent>& events,
                              ParserEvent::Kind kind) {
  for (const auto& e : events) {
    if (e.kind == kind) return &e;
  }
  return nullptr;
}

std::string all_text(const std::vector<ParserEvent>& events) {
  std::string out;
  for (const auto& e : events) {
    if (e.kind == ParserEvent::Kind::Text) out += e.text;
  }
  return out;
}

} // namespace

TEST(math_bigint_bigrat_exact_arithmetic) {
  MathCoprocessor cp;
  CancelFlag cancel{false};
  auto r = run_query(cp, "2+3*4", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("14"));

  r = run_query(cp, "1/3 + 1/6", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("0.5"));

  r = run_query(cp, "2^100", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("1267650600228229401496703205376"));

  r = run_query(cp, "fact(20)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("2432902008176640000"));

  r = run_query(cp, "ncr(100,50)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("100891344545564193334812497256"));

  r = run_query(cp, "gcd(48,18) + lcm(4,6) + powmod(2,10,1000)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("42"));

  r = run_query(cp, "7/2", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("3.5"));
}

TEST(math_units_and_dimension_mismatch) {
  MathCoprocessor cp;
  CancelFlag cancel{false};
  auto r = run_query(cp, "5 kg to g", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("5000 g"));

  r = run_query(cp, "1 km to m", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("1000 m"));

  r = run_query(cp, "18.5 N*m / 12 mm to kN", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("37/24 kN"));

  r = run_query(cp, "1 m to s", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());

  r = run_query(cp, "1 MiB to B", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("1048576 B"));

  r = run_query(cp, "1 B to m", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());
}

TEST(math_diff_integrate_and_exact_values) {
  MathCoprocessor cp;
  CancelFlag cancel{false};
  auto r = run_query(cp, "diff(x^2*sin(x), x)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("cos(x)*x^(2)+2*sin(x)*x"));

  r = run_query(cp, "integrate(x^2 + sin(x), x)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("-1*cos(x)+1/3*x^(3)"));

  r = run_query(cp, "integrate(x^2, x, 0, 1)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("1/3"));

  r = run_query(cp, "integrate(x^2, x, 0, 2)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("8/3"));

  r = run_query(cp, "expand((x+1)^3)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("3*x+3*x^(2)+x^(3)+1"));
}

TEST(math_solve_cubic_and_systems) {
  MathCoprocessor cp;
  CancelFlag cancel{false};
  auto r = run_query(cp, "solve(x^3-6*x^2+11*x-6=0, x)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("{1, 2, 3}"));

  r = run_query(cp, "solve_sys(x+y=3, x-y=1, x, y)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("[x=2, y=1]"));

  r = run_query(cp, "solve_sys([x+y=3; x-y=1], [x, y])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("[x=2, y=1]"));
}

TEST(math_matrices_and_3d_vectors) {
  MathCoprocessor cp;
  CancelFlag cancel{false};
  auto r = run_query(cp, "det([[1,2],[3,4]])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("-2"));

  r = run_query(cp, "inv([[1,2],[3,4]])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("[-2, 1; 3/2, -1/2]"));

  r = run_query(cp, "matmul([[1,2],[3,4]], [[5,6],[7,8]])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("[19, 22; 43, 50]"));

  r = run_query(cp, "dot([1,2,3], [1,2,3])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("14"));

  r = run_query(cp, "dot([1,2,3], [4,5,6])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("32"));

  r = run_query(cp, "cross([1,2,3], [4,5,6])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("[-3, 6, -3]"));

  r = run_query(cp, "norm([3,4])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("5"));

  r = run_query(cp, "transpose([[1,2],[3,4]])", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("[1, 3; 2, 4]"));
}

TEST(math_multi_statement_never_partial_on_error) {
  MathCoprocessor cp;
  CancelFlag cancel{false};
  auto r = run_query(cp, "2+2; 3*3; 8/2", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("4\n9\n4"));

  r = run_query(cp, "2+2; 1/0; 3+3", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());

  r = run_query(cp, "1/0", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());

  r = run_query(cp, "0/0", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());
}

TEST(math_dos_caps_are_typed_and_bounded) {
  MathCoprocessor cp;
  CancelFlag cancel{false};

  auto r = run_query(cp, "(x+1)^100000", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  r = run_query(cp, "fact(100000)", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  r = run_query(cp, "2^(2^30)", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  std::string deep;
  for (int i = 0; i < 200; ++i) deep.push_back('(');
  deep += "1";
  for (int i = 0; i < 200; ++i) deep.push_back(')');
  r = run_query(cp, deep, cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  r = run_query(cp, "expand((x+1)^100000)", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());
}

TEST(math_limits_cancellation_and_output_cap) {
  MathConfig small_cfg;
  small_cfg.max_input_bytes = 8;
  small_cfg.max_output_bytes = 3;
  MathCoprocessor input_limited(small_cfg);
  CancelFlag cancel{false};
  auto r = run_query(input_limited, "123456789", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  MathConfig cfg;
  cfg.max_output_bytes = 3;
  cfg.max_ast_depth = 8;
  cfg.deterministic_budget = 1'000'000;
  MathCoprocessor cp(cfg);
  r = run_query(cp, "2000+2", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  r = run_query(cp, "((((((((((1))))))))))", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  CoRequest req;
  req.tag = "math";
  req.query = "2+2";
  req.deterministic_budget = 1;
  r = cp.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Timeout);
  CHECK(r.payload.empty());

  req = CoRequest{};
  req.tag = "bogus";
  req.query = "2+2";
  r = cp.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Denied);
  CHECK(r.payload.empty());

  CancelFlag stop{true};
  req.tag = "math";
  r = cp.execute(req, stop);
  CHECK_EQ(r.error, ErrorCode::Cancelled);
  CHECK(r.payload.empty());
}

TEST(math_concurrent_worker_pool_stress) {
  WorkerPoolOptions opts;
  opts.worker_count = 4;
  opts.max_queue = 64;
  WorkerPool pool(opts);
  auto cp = std::make_shared<MathCoprocessor>();

  constexpr int kThreads = 4;
  constexpr int kPerThread = 40;
  std::vector<std::thread> threads;
  std::atomic<int> failures{0};
  std::atomic<int> ok{0};
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kPerThread; ++i) {
        const int which = (t + i) % 5;
        CoRequest req;
        req.tag = "math";
        if (which == 0) req.query = "2^100";
        else if (which == 1) req.query = "diff(x^2*sin(x), x)";
        else if (which == 2) req.query = "solve(x^3-6*x^2+11*x-6=0, x)";
        else if (which == 3) req.query = "5 kg to g";
        else req.query = "matmul([[1,2],[3,4]],[[5,6],[7,8]])";
        const uint64_t id = pool.submit(
            [cp, req](CancelFlag& cancel) { return cp->execute(req, cancel); },
            std::chrono::milliseconds(2000));
        if (id == 0) {
          ++failures;
          continue;
        }
        std::optional<TaskView> view;
        for (int spin = 0; spin < 200000 && !view; ++spin) {
          view = pool.poll(id);
          if (!view) std::this_thread::yield();
        }
        if (!view || view->error != ErrorCode::Ok || view->payload.empty()) {
          ++failures;
        } else {
          ++ok;
        }
        pool.release(id);
      }
    });
  }
  for (auto& th : threads) th.join();
  CHECK_EQ(ok.load(), kThreads * kPerThread);
  CHECK_EQ(failures.load(), 0);
}

TEST(math_stream_parser_and_emit_end_to_end) {
  CoprocBus bus;
  RegisterStore regs;
  CHECK(bus.register_coprocessor(std::make_shared<MathCoprocessor>()));
  ParserConfig cfg;
  cfg.enabled_tags = {"math"};
  StreamParser parser(bus, regs, nullptr, cfg);
  parser.set_stream("stream-math", "tenant-math");

  auto events = parser.push(
      Token{"<think>answer <math>2+3*4</math></think>", TokenOrigin::ModelSampled});
  const auto* done = find_event(events, ParserEvent::Kind::CallDone);
  CHECK(done != nullptr);
  CHECK_EQ(done->error, ErrorCode::Ok);
  CHECK_EQ(done->outcome.payload, std::string("14"));
  CHECK_EQ(done->outcome.handle, std::string("#r1"));
  CHECK_EQ(all_text(events), std::string("answer "));

  auto emit = parser.push(Token{"<think><emit #r1/></think>", TokenOrigin::ModelSampled});
  const auto* resolved = find_event(emit, ParserEvent::Kind::EmitResolved);
  CHECK(resolved != nullptr);
  CHECK_EQ(resolved->text, std::string("14"));
}

TEST(math_cas_alias_and_tag_capabilities) {
  MathCoprocessor cp;
  CHECK_EQ(cp.tag(), std::string("math"));
  CHECK(cp.permission() == PermissionClass::PureOfflineDeterministic);
  CHECK(MathCoprocessor::is_supported_tag("math", true));
  CHECK(MathCoprocessor::is_supported_tag("cas", true));
  CHECK(!MathCoprocessor::is_supported_tag("cas", false));
  CHECK(!MathCoprocessor::is_supported_tag("sym", true));

  CoRequest req;
  req.tag = "cas";
  req.query = "sqrt(4)";
  CancelFlag cancel{false};
  const auto r = cp.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("2"));

  MathConfig no_alias;
  no_alias.allow_cas_alias = false;
  MathCoprocessor strict(no_alias);
  CHECK_EQ(strict.execute(req, cancel).error, ErrorCode::Denied);
}

TEST(math_python_double_star_exponentiation) {
  MathCoprocessor cp;
  CancelFlag cancel{false};

  // Numeric exact BigInt exponentiation via ** (including right-associativity).
  auto r = run_query(cp, "10**22 - 134", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("9999999999999999999866"));

  r = run_query(cp, "2**3**2", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("512"));

  r = run_query(cp, "2**-2", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, run_query(cp, "2^-2", cancel).payload);

  // Symbolic CAS expressions using Python ** syntax.
  r = run_query(cp, "integrate(55*x**4, x)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("11*x^(5)"));

  r = run_query(cp, "diff(x**3, x)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("3*x^(2)"));

  // Hostile malformed triple-star must fail closed.
  r = run_query(cp, "2***3", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());
}

TEST(math_latency_micros_per_query) {
  MathCoprocessor cp;
  CancelFlag cancel{false};
  const std::vector<std::string> queries = {
      "2+3*4", "2^100", "diff(x^2*sin(x), x)",
      "solve(x^3-6*x^2+11*x-6=0, x)", "5 kg to g",
      "matmul([[1,2],[3,4]],[[5,6],[7,8]])"};

  // Warm up instruction/data paths, then measure a fixed batch so the reported
  // figure is stable across debug and sanitizer builds.
  for (const auto& q : queries) {
    auto warm = run_query(cp, q, cancel);
    CHECK_EQ(warm.error, ErrorCode::Ok);
  }
  constexpr int kIters = 200;
  const auto begin = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) {
    for (const auto& q : queries) {
      auto r = run_query(cp, q, cancel);
      CHECK_EQ(r.error, ErrorCode::Ok);
    }
  }
  const auto elapsed = std::chrono::steady_clock::now() - begin;
  const double micros = std::chrono::duration<double, std::micro>(elapsed).count();
  const double per_query = micros / (kIters * queries.size());
  std::printf("  LATENCY %.3f us/query (%d queries)\n",
              per_query, kIters * static_cast<int>(queries.size()));
  CHECK(per_query >= 0.0);
}

TEST(math_g40_workbench_mvp_env_recurrence_nt_linalg_stats_and_abi) {
  MathCoprocessor cp;
  CancelFlag cancel{false};

  auto run_sess = [&](const std::string& sid, const std::string& q) {
    CoRequest req;
    req.tag = "math";
    req.session_id = sid;
    req.query = q;
    return cp.execute(req, cancel);
  };

  // Persistent per-turn env + isolation across sessions
  auto r1 = run_sess("turn-A", "x := 17; y := 25; x*y + 1");
  CHECK_EQ(r1.error, ErrorCode::Ok);
  CHECK_EQ(r1.payload, std::string("17\n25\n426"));
  CHECK(r1.has_cos_meta);
  CHECK_EQ(r1.cos_code, static_cast<uint32_t>(COS_CODE_EXACT));

  auto r2 = run_sess("turn-A", "x + y");
  CHECK_EQ(r2.error, ErrorCode::Ok);
  CHECK_EQ(r2.payload, std::string("42"));

  // Different session must NOT see turn-A's x
  auto r_iso = run_sess("turn-B", "x + 1");
  CHECK_EQ(r_iso.error, ErrorCode::Ok);
  CHECK(r_iso.payload.find("x") != std::string::npos);

  // User functions + memoized recurrences with lazy if()
  auto r_fib = run_sess("turn-A", "f(n) := if(n <= 1, n, f(n-1) + f(n-2)); f(50)");
  CHECK_EQ(r_fib.error, ErrorCode::Ok);
  CHECK(r_fib.payload.find("12586269025") != std::string::npos);
  CHECK_EQ(r_fib.cos_code, static_cast<uint32_t>(COS_CODE_EXACT));

  // evalf marks COS_CODE_APPROX
  auto r_approx = run_query(cp, "evalf(22/7, 10)", cancel);
  CHECK_EQ(r_approx.error, ErrorCode::Ok);
  CHECK(r_approx.payload.rfind("3.142857142", 0) == 0);
  CHECK(r_approx.has_cos_meta);
  CHECK_EQ(r_approx.cos_code, static_cast<uint32_t>(COS_CODE_APPROX));

  // Bounded sum / prod / count
  CHECK_EQ(run_query(cp, "sum(k^2, k, 1, 100)", cancel).payload, std::string("338350"));
  CHECK_EQ(run_query(cp, "prod(k, k, 1, 10)", cancel).payload, std::string("3628800"));
  CHECK_EQ(run_query(cp, "count(k % 3 == 0, k, 1, 30)", cancel).payload, std::string("10"));

  // Number theory & combinatorics
  CHECK_EQ(run_query(cp, "extgcd(240, 46)", cancel).payload, std::string("(2, -9, 47)"));
  CHECK_EQ(run_query(cp, "modpow(2, 100, 1000000007)", cancel).payload, std::string("976371285"));
  CHECK_EQ(run_query(cp, "modinv(3, 11)", cancel).payload, std::string("4"));
  CHECK_EQ(run_query(cp, "isprime(1000000007)", cancel).payload, std::string("true"));
  CHECK_EQ(run_query(cp, "isprime(1000000008)", cancel).payload, std::string("false"));
  CHECK_EQ(run_query(cp, "factor(360)", cancel).payload, std::string("2^3 * 3^2 * 5"));
  CHECK_EQ(run_query(cp, "comb(20, 10)", cancel).payload, std::string("184756"));
  CHECK_EQ(run_query(cp, "perm(10, 4)", cancel).payload, std::string("5040"));

  // Exact rational linear algebra: rref & solve_lin
  auto r_rref = run_query(cp, "rref([[1, 2, 3], [4, 5, 6]])", cancel);
  CHECK_EQ(r_rref.error, ErrorCode::Ok);
  CHECK_EQ(r_rref.payload, std::string("[[1, 0, -1], [0, 1, 2]]"));
  auto r_lin = run_query(cp, "solve_lin([[2, 1], [1, -1]], [5, 1])", cancel);
  CHECK_EQ(r_lin.error, ErrorCode::Ok);
  CHECK_EQ(r_lin.payload, std::string("[2, 1]"));

  // Basic stats
  CHECK_EQ(run_query(cp, "mean([1, 2, 3, 4, 5])", cancel).payload, std::string("3"));
  CHECK_EQ(run_query(cp, "median([1, 2, 3, 4])", cancel).payload, run_query(cp, "5/2", cancel).payload);
  CHECK_EQ(run_query(cp, "var([2, 4, 4, 4, 5, 5, 7, 9])", cancel).payload, std::string("4"));
  auto r_std = run_query(cp, "std([2, 4, 4, 4, 5, 5, 7, 9])", cancel);
  CHECK_EQ(r_std.error, ErrorCode::Ok);
  CHECK(r_std.payload.rfind("2", 0) == 0);
}