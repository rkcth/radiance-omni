// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — unit tests for Co-Processor #7 (<lua>) air-gapped Lua 5.4.7 VM.
// SPDX-License-Identifier: Apache-2.0
#include "test_common.hpp"

#include <coproc/bus.hpp>
#include <coproc/lua_coproc.hpp>
#include <coproc/register_store.hpp>
#include <coproc/stream_parser.hpp>

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

using namespace coproc;

namespace {

CoResult run_lua(const std::string& code, LuaConfig cfg = {},
                 uint64_t budget = 0, bool precancel = false) {
  LuaCoprocessor vm(cfg);
  CoRequest req;
  req.tag = "lua";
  req.query = code;
  req.deterministic_budget = budget;
  CancelFlag cancel{precancel};
  return vm.execute(req, cancel);
}

} // namespace

TEST(lua_expressions_scripts_and_hypothesis_testing) {
  auto r1 = run_lua("(1 << 20) + 42");
  CHECK_EQ(r1.error, ErrorCode::Ok);
  CHECK_EQ(r1.payload, std::string("1048618"));

  // Micro-testing an algorithm / math recurrence (sum of primes < 100 = 1060)
  auto r2 = run_lua(
      "local sum = 0\n"
      "for n = 2, 99 do\n"
      "  local ok = true\n"
      "  for d = 2, math.floor(math.sqrt(n)) do\n"
      "    if n % d == 0 then ok = false; break end\n"
      "  end\n"
      "  if ok then sum = sum + n end\n"
      "end\n"
      "return sum\n");
  CHECK_EQ(r2.error, ErrorCode::Ok);
  CHECK_EQ(r2.payload, std::string("1060"));

  // Print + table return formatting
  auto r3 = run_lua(
      "local t = {3, 1, 4, 1, 5}\n"
      "table.sort(t)\n"
      "print('n=' .. #t)\n"
      "return t\n");
  CHECK_EQ(r3.error, ErrorCode::Ok);
  CHECK_EQ(r3.payload, std::string("n=5\n{1, 1, 3, 4, 5}"));

  // Deterministic PRNG across calls
  auto p1 = run_lua("return math.random(1, 1000000), math.random(1, 1000000)");
  auto p2 = run_lua("return math.random(1, 1000000), math.random(1, 1000000)");
  CHECK_EQ(p1.error, ErrorCode::Ok);
  CHECK_EQ(p1.payload, p2.payload);

  // Syntax error returns typed ERR lua: payload (so model can self-correct)
  auto syn = run_lua("if true then");
  CHECK_EQ(syn.error, ErrorCode::Ok);
  CHECK(syn.payload.rfind("ERR lua:", 0) == 0);
}

TEST(lua_airgapped_sandbox_security_and_resource_caps) {
  // All dangerous globals & libraries MUST be nil
  auto sec = run_lua(
      "local bad = {io, os, package, require, debug, dofile, loadfile, load, collectgarbage, string.dump}\n"
      "local cnt = 0\n"
      "for i = 1, 10 do if bad[i] ~= nil then cnt = cnt + 1 end end\n"
      "return cnt\n");
  CHECK_EQ(sec.error, ErrorCode::Ok);
  CHECK_EQ(sec.payload, std::string("0"));

  // Binary bytecode injection strictly refused
  auto bc = run_lua("\x1bLuaT\x00\x19\x93\r\n\x1a\n");
  CHECK_EQ(bc.error, ErrorCode::InvalidQuery);

  // Infinite loop killed by instruction budget
  auto inf = run_lua("while true do end", {}, 50'000);
  CHECK_EQ(inf.error, ErrorCode::Timeout);

  // pcall-wrapped infinite loop CANNOT escape sandbox timeout!
  auto pcall_inf = run_lua(
      "while true do pcall(function() while true do end end) end", {}, 50'000);
  CHECK_EQ(pcall_inf.error, ErrorCode::Timeout);

  // Memory bomb killed cleanly by custom 4 MiB lua_Alloc cap
  LuaConfig small_mem;
  small_mem.max_memory_bytes = 512 * 1024;
  auto oom = run_lua("local s = 'aaaaaaaa'; while true do s = s .. s end", small_mem);
  CHECK_EQ(oom.error, ErrorCode::LimitExceeded);

  // Output flood killed cleanly
  LuaConfig small_out;
  small_out.max_output_bytes = 256;
  auto flood = run_lua("for i = 1, 1000 do print('line_' .. i) end", small_out);
  CHECK_EQ(flood.error, ErrorCode::LimitExceeded);

  // Pre-cancellation
  CHECK_EQ(run_lua("return 1", {}, 0, true).error, ErrorCode::Cancelled);
}

TEST(lua_raw_body_through_stream_parser_and_latency) {
  CoprocBus bus;
  RegisterStore regs;
  CHECK(bus.register_coprocessor(std::make_shared<LuaCoprocessor>()));
  ParserConfig pcfg;
  pcfg.enabled_tags = {"lua"};
  StreamParser parser(bus, regs, nullptr, pcfg);
  parser.set_stream("s_lua", "t1");

  std::string body =
      "<think>Testing hypothesis: <lua>local c = 0; for i = 1, 20 do if i < 10 and i >= 3 then c = c + 1 end end; return c</lua></think>";
  bool done = false;
  for (const auto& ev : parser.push(Token{body, TokenOrigin::ModelSampled})) {
    if (ev.kind == ParserEvent::Kind::CallDone) {
      done = true;
      CHECK_EQ(ev.tag, std::string("lua"));
      CHECK_EQ(ev.error, ErrorCode::Ok);
      CHECK_EQ(ev.outcome.payload, std::string("7"));
    }
  }
  CHECK(done);

  // Measure latency over 200 sandboxed calls
  LuaCoprocessor vm;
  CancelFlag cancel{false};
  CoRequest req;
  req.tag = "lua";
  req.query = "local s=0; for i=1,100 do s=s+i end; return s";
  auto t0 = Clock::now();
  for (int i = 0; i < 200; ++i) {
    auto r = vm.execute(req, cancel);
    CHECK_EQ(r.error, ErrorCode::Ok);
    CHECK_EQ(r.payload, std::string("5050"));
  }
  auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count();
  std::printf("  measured <lua> sandbox call: %.1f us/call (200 calls)\n", static_cast<double>(us) / 200.0);
}

TEST(lua_exact_integer_math_helpers) {
  CHECK_EQ(run_lua("return (pow(2, 100, 13) + modpow(3, 100, 13)) % 13").payload, std::string("6"));
  CHECK_EQ(run_lua("return math.pow(3, 35)").payload, std::string("50031545098999707"));
  CHECK_EQ(run_lua("return gcd(48120, 31944), lcm(12, 18)").payload, std::string("24\t36"));
  CHECK_EQ(run_lua("return choose(50, 25), comb(10, 3)").payload, std::string("126410606437752\t120"));
  CHECK_EQ(run_lua("return factorial(20)").payload, std::string("2432902008176640000"));
  CHECK_EQ(run_lua("return isprime(1000000007), isprime(1000000009), isprime(561)").payload,
           std::string("true\ttrue\tfalse"));
}

TEST(lua_g40_zero_footgun_prelude_helpers) {
  // i128 exact 128-bit integer arithmetic (> 64-bit)
  CHECK_EQ(run_lua("local a = i128('100000000000000000000'); local b = i128('23456789012345678901'); return tostring(a + b)").payload,
           std::string("123456789012345678901"));
  CHECK_EQ(run_lua("return tostring(i128(2):modpow(100, 1000000007))").payload,
           std::string("976371285"));
  CHECK_EQ(run_lua("return tostring(i128.gcd(i128(48120), i128(31944)))").payload,
           std::string("24"));

  // vec0: 0-based arrays
  CHECK_EQ(run_lua("local v = vec0({10, 20, 30}); v:push(40); return v[0], v[3], #v, v:pop(), #v").payload,
           std::string("10\t40\t4\t40\t3"));

  // set
  CHECK_EQ(run_lua("local s = set({1, 2, 2, 3}); s:add(4); s:del(2); return s:has(1), s:has(2), s:len()").payload,
           std::string("true\tfalse\t3"));

  // deque
  CHECK_EQ(run_lua("local d = deque(); d:push_back(2); d:push_front(1); d:push_back(3); return d:pop_front(), d:pop_back(), d:len()").payload,
           std::string("1\t3\t1"));

  // heap (min-heap & custom max-heap)
  CHECK_EQ(run_lua("local h = heap(); for _,x in ipairs({5,1,4,2,3}) do h:push(x) end; return h:pop(), h:pop(), h:peek()").payload,
           std::string("1\t2\t3"));
  CHECK_EQ(run_lua("local h = heap(function(a,b) return a > b end); for _,x in ipairs({5,1,4,2,3}) do h:push(x) end; return h:pop(), h:pop()").payload,
           std::string("5\t4"));

  // bit helpers
  CHECK_EQ(run_lua("return bit.band(0xff, 0x0f), bit.popcount(0x5555), bit.lshift(1, 10)").payload,
           std::string("15\t8\t1024"));

  // memo helper (recursive fib(40))
  CHECK_EQ(run_lua("local fib; fib = memo(function(n) if n <= 1 then return n end; return fib(n-1) + fib(n-2) end); return fib(40)").payload,
           std::string("102334155"));

  // fmt helpers
  CHECK_EQ(run_lua("return fmt.join({1, 2, 3}, ','), fmt.kv({b=2, a=1})").payload,
           std::string("1,2,3\ta=1, b=2"));
}
