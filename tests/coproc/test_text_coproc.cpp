#include "test_common.hpp"

#include <coproc/register_store.hpp>
#include <coproc/stream_parser.hpp>
#include <coproc/text_coproc.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace coproc;

namespace {

CoResult run_query(TextCoprocessor& cp, const std::string& query,
                   CancelFlag& cancel) {
  CoRequest req;
  req.tag = "text";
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

TEST(text_config_limits_and_permissions) {
  TextCoprocessor cp;
  CHECK_EQ(cp.tag(), std::string("text"));
  CHECK(cp.permission() == PermissionClass::PureOfflineDeterministic);
  const CoProcessorLimits lim = cp.limits();
  CHECK_EQ(lim.max_input_bytes, 65536u);
  CHECK_EQ(lim.max_output_bytes, 8192u);
  CHECK_EQ(lim.deterministic_budget, 2000000u);
  CHECK_EQ(lim.timeout.count(), 500);

  CHECK_EQ(cp.config().max_json_depth, 64u);
  CHECK_EQ(cp.config().max_regex_states, 512u);

  TextConfig custom;
  custom.tag = "other";
  custom.max_output_bytes = 17;
  TextCoprocessor renamed(custom);
  CHECK_EQ(renamed.tag(), std::string("other"));

  CoRequest req;
  req.tag = "bogus";
  req.query = "stats";
  CancelFlag cancel{false};
  CHECK_EQ(cp.execute(req, cancel).error, ErrorCode::Denied);
  req.tag = "text";
  req.query = "";
  CHECK_EQ(cp.execute(req, cancel).error, ErrorCode::InvalidQuery);
}

TEST(text_stats_utf8_and_metrics) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  auto r = run_query(cp, "stats\n---\nHello, WORLD! hello.\n\nNext line.",
                    cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload,
           std::string("chars=32 bytes=32 words=5 sentences=3 paragraphs=2 "
                       "lines=3 upper_words=1 lower_words=2 commas=1"));

  // chars must count real Unicode code points, bytes are UTF-8 bytes.
  r = run_query(cp, "stats\n---\nh\xC3\xA9llo \xF0\x9F\x98\x80", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("chars=7 ") == 0);
  CHECK(r.payload.find("bytes=11 ") != std::string::npos);

  // One-line sugar: no payload at all.
  r = run_query(cp, "stats", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload,
           std::string("chars=0 bytes=0 words=0 sentences=0 paragraphs=0 "
                       "lines=0 upper_words=0 lower_words=0 commas=0"));
}

TEST(text_count_variants_and_inline_sugar) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  auto r = run_query(cp, "count(\"strawberry\",\"r\")", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("3"));

  r = run_query(cp, "count_ci(\"ABC abc ABC\",\"abc\")", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("3"));

  r = run_query(cp, "count_word(\"the cat there the\",\"the\")", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("2"));

  r = run_query(cp, "count_word_ci(\"The cat THE\",\"the\")", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("2"));

  // Canonical op + --- payload forms.
  r = run_query(cp, "count r\n---\nstrawberry", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("3"));

  r = run_query(cp, "count aa\n---\naaaa", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("2")); // non-overlapping

  r = run_query(cp, "count the\n---\nthe cat there the", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("3")); // substring semantics for count

  r = run_query(cp, "count_word the\n---\nthe cat there the", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("2")); // whole-word semantics

  r = run_query(cp, "count(\"unterminated\",\"x\") trailing", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
}

TEST(text_check_pass_and_fail_constraints) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  const std::string pass_query =
      "check min_words=3,max_words=3,exact_sentences=1,no_commas=1,"
      "min_chars=10,json=0,starts_with=alpha,ends_with=.,"
      "must_include=BETA|gamma,forbid=delta,min_paragraphs=1,"
      "exact_paragraphs=1,exact_bullets=0,min_bullets=0"
      "\n---\nalpha beta gamma.";
  auto r = run_query(cp, pass_query, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("PASS"));

  auto fail = run_query(cp, "check exact_words=2,no_commas=1\n---\na,b c",
                        cancel);
  CHECK_EQ(fail.error, ErrorCode::Ok);
  CHECK_EQ(fail.payload,
           std::string("FAIL: exact_words (got 3, want 2); "
                       "no_commas (got 1, want 0)"));

  auto capped = run_query(
      cp, "check min_words=1,max_words=2,min_sentences=1,max_sentences=1,"
          "min_chars=1,max_chars=5,all_lower=1,all_caps=1,json=1"
          "\n---\nhello", cancel);
  CHECK_EQ(capped.error, ErrorCode::Ok);
  CHECK_EQ(capped.payload,
           std::string("FAIL: all_caps (got not all caps, want all caps); "
                       "json (got invalid, want valid)"));

  auto bullet = run_query(
      cp, "check min_bullets=4,exact_bullets=2\n---\n- one\n- two\n* three",
      cancel);
  CHECK_EQ(bullet.error, ErrorCode::Ok);
  CHECK_EQ(bullet.payload,
           std::string("FAIL: min_bullets (got 3, want 4); "
                       "exact_bullets (got 3, want 2)"));

  auto bad = run_query(cp, "check unknown_key=1\n---\ntext", cancel);
  CHECK_EQ(bad.error, ErrorCode::InvalidQuery);
  CHECK(bad.payload.empty());
}

TEST(text_json_validate_strict_rfc8259) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  auto r = run_query(
      cp, "json_validate\n---\n{\"a\":[1,true,null,\"x\"],\"b\":{\"c\":-2.5e+2}}",
      cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("VALID"));

  r = run_query(cp, "json_validate\n---\n{\"a\":1} trailing", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("INVALID at byte 8: trailing garbage"));

  r = run_query(cp, "json_validate\n---\n[01]", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("INVALID at byte 2: leading zero in number"));

  r = run_query(cp, "json_validate\n---\n{\"a\":\"\\q\"}", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("INVALID at byte ") == 0);
  CHECK(r.payload.find("invalid escape") != std::string::npos);

  r = run_query(cp, "json_validate\n---\n\"\\uD800\"", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("INVALID at byte ") == 0);
  CHECK(r.payload.find("surrogate") != std::string::npos);

  // 64 container levels are allowed, 65 are rejected.
  std::string deep64;
  std::string deep65;
  for (int i = 0; i < 64; ++i) deep64.push_back('[');
  deep64.push_back('0');
  for (int i = 0; i < 64; ++i) deep64.push_back(']');
  for (int i = 0; i < 65; ++i) deep65.push_back('[');
  deep65.push_back('0');
  for (int i = 0; i < 65; ++i) deep65.push_back(']');
  r = run_query(cp, "json_validate\n---\n" + deep64, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("VALID"));
  r = run_query(cp, "json_validate\n---\n" + deep65, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("INVALID at byte 64: maximum depth exceeded"));
}

TEST(text_json_keys_and_json_get) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  auto r = run_query(cp, "json_keys\n---\n{\"b\":1,\"a\":2}", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("b,a"));

  r = run_query(cp, "json_keys\n---\n[1,2]", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());

  r = run_query(cp, "json_get a.b.0.c\n---\n"
                    "{\"a\":{\"b\":[{\"c\":42}]}}",
                cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("42"));

  r = run_query(cp, "json_get a\n---\n{\"a\":\"hi\\nthere\"}", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("\"hi\\nthere\""));

  r = run_query(cp, "json_get a.missing\n---\n{\"a\":1}", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);

  r = run_query(cp, "json_get a.1\n---\n{\"a\":[1]}", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
}

TEST(text_regex_linear_nfa_and_redos_immunity) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  auto r = run_query(cp, "regex_match ^a+b$\n---\naaab", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("MATCH"));

  r = run_query(cp, "regex_match ^a+b$\n---\naaac", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("NO_MATCH"));

  r = run_query(cp, "regex_find [0-9]+\n---\nabc 123 def", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("123"));

  r = run_query(cp, "regex_find \\w+@\\w+\\.com\n---\nmail: a_b@example.com!",
                cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("a_b@example.com"));

  r = run_query(cp, "regex_find colou?r|colour\n---\nthe colour is color",
                cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("colour"));

  r = run_query(cp, "regex_find ^-?[0-9]+\n---\n  -42 rest", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("NO_MATCH"));

  // Backreferences are intentionally unsupported.
  r = run_query(cp, "regex_match (a)\\1\n---\naa", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);

  // Instruction budget is bounded by max_regex_states.
  std::string huge_pattern;
  for (int i = 0; i < 600; ++i) huge_pattern.push_back('a');
  r = run_query(cp, "regex_match " + huge_pattern + "\n---\na", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  // Classic ReDoS input: must remain linear and finish well under 10 ms.
  const std::string redos_input(1000, 'a');
  const auto begin = std::chrono::steady_clock::now();
  r = run_query(cp, "regex_match (a+)+b\n---\n" + redos_input, cancel);
  const auto elapsed = std::chrono::steady_clock::now() - begin;
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("NO_MATCH"));
  const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
  std::printf("  measured ReDoS (a+)+b x1000: %.3f ms\n", ms);
  CHECK(ms < 10.0);
}

TEST(text_transform_encoding_commands) {
  TextCoprocessor cp;
  CancelFlag cancel{false};
  auto check = [&](const std::string& query, const std::string& expected) {
    const auto r = run_query(cp, query, cancel);
    CHECK_EQ(r.error, ErrorCode::Ok);
    CHECK_EQ(r.payload, expected);
  };

  check("sort_lines\n---\nb\na\nc", "a\nb\nc");
  check("unique_lines\n---\nb\na\nb", "b\na");
  check("reverse\n---\nab\xF0\x9F\x98\x80", "\xF0\x9F\x98\x80" "ba");
  check("upper\n---\nHello, world!", "HELLO, WORLD!");
  check("lower\n---\nHello, WORLD!", "hello, world!");
  check("trim\n---\n \t hello \r\n", "hello");
  check("b64_encode\n---\nhello", "aGVsbG8=");
  check("b64_decode\n---\naGVsbG8=", "hello");
  check("hex_encode\n---\nABC", "414243");
  check("hex_decode\n---\n414243", "ABC");
  check("escape_json\n---\na\"b\n", "\"a\\\"b\\n\"");

  CHECK_EQ(run_query(cp, "b64_decode\n---\n!!!=", cancel).error,
           ErrorCode::InvalidQuery);
  CHECK_EQ(run_query(cp, "hex_decode\n---\n0", cancel).error,
           ErrorCode::InvalidQuery);
  CHECK_EQ(run_query(cp, "upper\n---\n\xFF", cancel).error,
           ErrorCode::InvalidQuery);
}

TEST(text_utf8_truncation_invalid_and_no_partial_output) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  // Two-byte lead at the very end (truncated) must not read out of bounds.
  auto r = run_query(cp, "stats\n---\nabc\xC3", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());

  r = run_query(cp, "reverse\n---\n\xE2\x82", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  CHECK(r.payload.empty());

  // Overlong encoding / invalid continuation / stray continuation.
  r = run_query(cp, "upper\n---\n\xC0\xAF", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  r = run_query(cp, "upper\n---\n\xE2\x28\xA1", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
  r = run_query(cp, "upper\n---\n\x80", cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
}

TEST(text_cancellation_budget_and_output_caps) {
  TextConfig cfg;
  cfg.max_input_bytes = 64;
  cfg.max_output_bytes = 16;
  TextCoprocessor cp(cfg);
  CancelFlag cancel{false};

  auto r = run_query(cp, "stats\n---\nabcdefghijklmnopqrstuvwxyz", cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  r = run_query(
      cp, "stats\n---\nthis query is far longer than sixty-four bytes overall",
      cancel);
  CHECK_EQ(r.error, ErrorCode::LimitExceeded);
  CHECK(r.payload.empty());

  TextCoprocessor normal;
  CancelFlag stop{true};
  r = run_query(normal, "stats\n---\ntext", stop);
  CHECK_EQ(r.error, ErrorCode::Cancelled);
  CHECK(r.payload.empty());

  CoRequest req;
  req.tag = "text";
  req.query = "stats\n---\nabcdefghijklmnopqrstuvwxyz";
  req.deterministic_budget = 1;
  r = normal.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Timeout);
  CHECK(r.payload.empty());

  req.deterministic_budget = 0;
  req.query = "upper\n---\nhello";
  r = normal.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("HELLO"));
}

TEST(text_coprocbus_registration_and_end_to_end) {
  CoprocBus bus;
  RegisterStore regs;
  CHECK(bus.register_coprocessor(std::make_shared<TextCoprocessor>()));
  CHECK(bus.get("text") != nullptr);
  CHECK_EQ(bus.get("text")->tag(), std::string("text"));

  ParserConfig cfg;
  cfg.enabled_tags = {"text"};
  StreamParser parser(bus, regs, nullptr, cfg);
  parser.set_stream("stream-text", "tenant-text");

  auto events = parser.push(Token{
      "<think>answer <text>count(\"strawberry\",\"r\")</text></think>",
      TokenOrigin::ModelSampled});
  const auto* done = find_event(events, ParserEvent::Kind::CallDone);
  CHECK(done != nullptr);
  CHECK_EQ(done->error, ErrorCode::Ok);
  CHECK_EQ(done->outcome.payload, std::string("3"));
  CHECK_EQ(done->outcome.handle, std::string("#r1"));
  CHECK_EQ(all_text(events), std::string("answer "));

  auto emit = parser.push(
      Token{"<think><emit #r1/></think>", TokenOrigin::ModelSampled});
  const auto* resolved = find_event(emit, ParserEvent::Kind::EmitResolved);
  CHECK(resolved != nullptr);
  CHECK_EQ(resolved->text, std::string("3"));

  // Multi-line canonical form through the bus, with strict validation.
  StreamParser parser2(bus, regs, nullptr, cfg);
  parser2.set_stream("stream-text-2", "tenant-text");
  auto stats = parser2.push(Token{
      "<think><text>check min_words=2,max_words=2\n---\nhello world</text></think>",
      TokenOrigin::ModelSampled});
  const auto* stats_done = find_event(stats, ParserEvent::Kind::CallDone);
  CHECK(stats_done != nullptr);
  CHECK_EQ(stats_done->error, ErrorCode::Ok);
  CHECK_EQ(stats_done->outcome.payload, std::string("PASS"));
}
TEST(text_concurrent_execution_is_thread_safe) {
  auto cp = std::make_shared<TextCoprocessor>();
  std::atomic<int> failures{0};
  std::atomic<int> ok{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      CancelFlag cancel{false};
      for (int i = 0; i < 100; ++i) {
        CoRequest req;
        req.tag = "text";
        switch ((t + i) % 6) {
          case 0: req.query = "stats\n---\nHello, world! Hello."; break;
          case 1: req.query = "count(\"strawberry\",\"r\")"; break;
          case 2: req.query = "json_get a.0\n---\n{\"a\":[1,2]}"; break;
          case 3:
            req.query = "regex_match (a+)+b\n---\naaaaaaaab";
            break;
          case 4: req.query = "b64_encode\n---\nhello"; break;
          default:
            req.query = "check min_words=2,must_include=hello|world"
                        "\n---\nhello world";
            break;
        }
        const CoResult r = cp->execute(req, cancel);
        if (r.error != ErrorCode::Ok || r.payload.empty()) {
          ++failures;
        } else {
          ++ok;
        }
      }
    });
  }
  for (auto& th : threads) th.join();
  CHECK_EQ(ok.load(), 400);
  CHECK_EQ(failures.load(), 0);
}

TEST(text_count_words_count_char_and_direct_multiline_check) {
  TextCoprocessor cp;
  CancelFlag cancel{false};

  auto r = run_query(cp, "count_words one two (three) four", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("4"));

  r = run_query(cp, "count_char r | strawberry (berry)", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("5"));

  r = run_query(cp, "check exact_words=3,no_commas=1,all_lower=1\nalpha beta gamma", cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("PASS"));
}
