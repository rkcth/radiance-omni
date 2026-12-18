// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — unit tests for Co-Processor #4 (<verify>) and raw-body StreamParser support.
// SPDX-License-Identifier: Apache-2.0
#include "test_common.hpp"

#include <coproc/bus.hpp>
#include <coproc/cos_bus_abi_v1.h>
#include <coproc/register_store.hpp>
#include <coproc/stream_parser.hpp>
#include <coproc/verify_coproc.hpp>
#include <coproc/worker_pool.hpp>

#include <memory>
#include <string>

using namespace coproc;

namespace {

CoResult run_verify(const std::string& query, VerifyConfig cfg = {},
                    uint64_t budget = 0, bool precancel = false) {
  VerifyCoprocessor v(cfg);
  CoRequest req;
  req.tag = "verify";
  req.query = query;
  req.deterministic_budget = budget;
  CancelFlag cancel{precancel};
  return v.execute(req, cancel);
}

} // namespace

TEST(verify_python_valid_and_errors) {
  auto ok = run_verify(
      "py\n"
      "import math\n"
      "def hyp(a, b):\n"
      "    if a < 0 or b < 0:\n"
      "        return 0.0\n"
      "    return math.sqrt(a * a + b * b)\n");
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(ok.payload.find("\"semantic_tests_run\": false") != std::string::npos);
  CHECK(ok.payload.find("\"lang\": \"py\"") != std::string::npos);
  CHECK(ok.payload.find("defs=1") != std::string::npos);
  CHECK(ok.payload.find("\"warnings\"") == std::string::npos);

  auto undef = run_verify(
      "py\n"
      "def solve(n):\n"
      "    total = n + 1\n"
      "    return totl * 2\n");
  CHECK_EQ(undef.error, ErrorCode::Ok);
  CHECK(undef.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(undef.payload.find("\"semantic_tests_run\": false") != std::string::npos);
  CHECK(undef.payload.find("possibly undefined name 'totl'") != std::string::npos);

  auto mutdef = run_verify("py\ndef f(x=[]):\n    return x\n");
  CHECK_EQ(mutdef.error, ErrorCode::Ok);
  CHECK(mutdef.payload.find("mutable default argument") != std::string::npos);

  auto bad_syntax = run_verify(
      "python\n"
      "def f(a, a):\n"
      "    if a = 1\n"
      "        return [1, 2)\n");
  CHECK_EQ(bad_syntax.error, ErrorCode::Ok);
  CHECK(bad_syntax.payload.rfind("ERR py", 0) == 0);
  CHECK(bad_syntax.payload.find("mismatched") != std::string::npos);
  CHECK(bad_syntax.payload.find("duplicate argument") != std::string::npos);

  auto ret_out = run_verify("py\nreturn 42\n");
  CHECK_EQ(ret_out.error, ErrorCode::Ok);
  CHECK(ret_out.payload.find("'return' outside function") != std::string::npos);

  auto bad_indent = run_verify("py\nif True:\n    x = 1\n  y = 2\n");
  CHECK_EQ(bad_indent.error, ErrorCode::Ok);
  CHECK(bad_indent.payload.find("unindent") != std::string::npos);
}

TEST(verify_cpp_valid_and_errors) {
  auto ok = run_verify(
      "cpp\n"
      "#ifdef FOO\n"
      "#include <vector>\n"
      "int f(int x) {\n"
      "  const char* raw = R\"tag(a < b && (unclosed)tag\";\n"
      "  if (x < 10 && x >= 0) return x;\n"
      "  switch (x) { case 1: return 2; case 2: return 3; }\n"
      "  return 0;\n"
      "}\n"
      "#endif\n");
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(ok.payload.find("\"lang\": \"cpp\"") != std::string::npos);

  auto bad = run_verify(
      "cpp\n"
      "#ifdef A\n"
      "void g(int x) {\n"
      "  if (x = 5) {}\n"
      "  switch (x) { case 1: break; case 1: break; }\n"
      "}\n");
  CHECK_EQ(bad.error, ErrorCode::Ok);
  CHECK(bad.payload.rfind("ERR cpp", 0) == 0);
  CHECK(bad.payload.find("duplicate switch case '1'") != std::string::npos);
  CHECK(bad.payload.find("unclosed preprocessor #if") != std::string::npos);
}

TEST(verify_js_ts_valid_and_errors) {
  auto ok = run_verify(
      "ts\n"
      "function greet(name: string): string {\n"
      "  const msg = `Hello ${name.length > 0 ? name : 'world'}!`;\n"
      "  for (const ch of msg) { if (ch === '!') break; }\n"
      "  return msg;\n"
      "}\n");
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(ok.payload.find("\"lang\": \"ts\"") != std::string::npos);

  auto bad = run_verify(
      "js\n"
      "function f() {\n"
      "  const x;\n"
      "  const x = 2;\n"
      "  const s = `unterminated ${1 + 2`;\n"
      "}\n");
  CHECK_EQ(bad.error, ErrorCode::Ok);
  CHECK(bad.payload.rfind("ERR js", 0) == 0);
  CHECK(bad.payload.find("missing initializer") != std::string::npos);
  CHECK(bad.payload.find("duplicate 'const' declaration") != std::string::npos);
}

TEST(verify_json_and_schema) {
  auto jok = run_verify("json {\"a\": [1, true, null]}");
  CHECK_EQ(jok.error, ErrorCode::Ok);
  CHECK(jok.payload == "OK json (type=object)");

  auto jbad = run_verify("json {\"a\": [1, ]}");
  CHECK_EQ(jbad.error, ErrorCode::Ok);
  CHECK(jbad.payload.rfind("ERR json:", 0) == 0);

  auto sok = run_verify(
      "schema\n"
      "{\"type\":\"object\",\"required\":[\"action\",\"limit\"],\"additionalProperties\":false,"
      "\"properties\":{\"action\":{\"enum\":[\"read\",\"search\"]},\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":100}}}\n"
      "---\n"
      "{\"action\":\"read\",\"limit\":25}\n");
  CHECK_EQ(sok.error, ErrorCode::Ok);
  CHECK_EQ(sok.payload, std::string("OK schema"));

  auto sbad = run_verify(
      "schema\n"
      "{\"type\":\"object\",\"required\":[\"action\",\"limit\"],\"additionalProperties\":false,"
      "\"properties\":{\"action\":{\"enum\":[\"read\",\"search\"]},\"limit\":{\"type\":\"integer\",\"minimum\":1}}}\n"
      "---\n"
      "{\"action\":\"delete\",\"limit\":0,\"extra\":true}\n");
  CHECK_EQ(sbad.error, ErrorCode::Ok);
  CHECK(sbad.payload.rfind("ERR schema (3 errors):", 0) == 0);
  CHECK(sbad.payload.find("/action: value not in enum") != std::string::npos);
  CHECK(sbad.payload.find("/limit: value 0 < minimum 1") != std::string::npos);
  CHECK(sbad.payload.find("additional property 'extra'") != std::string::npos);
}

TEST(verify_logic_sat_valid_equiv) {
  auto sat = run_verify("logic sat (A | B) & (~A | C) & ~B");
  CHECK_EQ(sat.error, ErrorCode::Ok);
  CHECK(sat.payload.rfind("SAT ", 0) == 0);

  auto unsat = run_verify("logic sat (A | B) & (~A | B) & ~B");
  CHECK_EQ(unsat.error, ErrorCode::Ok);
  CHECK_EQ(unsat.payload, std::string("UNSAT"));

  auto taut = run_verify("logic valid (A -> B) -> ((B -> C) -> (A -> C))");
  CHECK_EQ(taut.error, ErrorCode::Ok);
  CHECK_EQ(taut.payload, std::string("TAUTOLOGY"));

  auto eq = run_verify("logic equiv (A -> B) == (~B -> ~A)");
  CHECK_EQ(eq.error, ErrorCode::Ok);
  CHECK_EQ(eq.payload, std::string("EQUIV"));

  auto neq = run_verify("logic equiv (A -> B) == (B -> A)");
  CHECK_EQ(neq.error, ErrorCode::Ok);
  CHECK(neq.payload.rfind("COUNTEREXAMPLE ", 0) == 0);

  // >16 vars must hit LimitExceeded
  auto toomany = run_verify(
      "logic sat v0&v1&v2&v3&v4&v5&v6&v7&v8&v9&v10&v11&v12&v13&v14&v15&v16");
  CHECK_EQ(toomany.error, ErrorCode::LimitExceeded);
}

TEST(verify_diff_hunks) {
  auto ok = run_verify(
      "diff\n"
      "--- a/foo.py\n"
      "+++ b/foo.py\n"
      "@@ -1,3 +1,4 @@\n"
      " def f():\n"
      "-    return 1\n"
      "+    x = 2\n"
      "+    return x\n"
      " # end\n");
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(ok.payload.find("\"lang\": \"diff\"") != std::string::npos);
  CHECK(ok.payload.find("hunks=1, +2 -1") != std::string::npos);

  auto bad = run_verify(
      "diff\n"
      "@@ -1,5 +1,4 @@\n"
      " a\n"
      "-b\n"
      "+c\n");
  CHECK_EQ(bad.error, ErrorCode::Ok);
  CHECK(bad.payload.find("hunk count mismatch") != std::string::npos);
}

TEST(verify_raw_body_through_stream_parser_and_limits) {
  CoprocBus bus;
  RegisterStore regs;
  auto vp = std::make_shared<VerifyCoprocessor>();
  CHECK(bus.register_coprocessor(vp));
  ParserConfig pcfg;
  pcfg.enabled_tags = {"verify"};
  StreamParser parser(bus, regs, nullptr, pcfg);
  parser.set_stream("s_verify", "t1");

  // Feed split tokens containing '<', '>', '<=', '->' inside <verify>...</verify>
  std::vector<std::string> chunks = {
      "<think>let me check ",
      "<ver", "ify>py\n",
      "def cmp(a: int, b: int) -> bool:\n",
      "    return a < b and b >= 0 and a <= 10\n",
      "</ver", "ify>",
      "</think>"
  };
  bool saw_done = false;
  for (const auto& ch : chunks) {
    auto evs = parser.push(Token{ch, TokenOrigin::ModelSampled});
    for (const auto& e : evs) {
      if (e.kind == ParserEvent::Kind::CallDone) {
        saw_done = true;
        CHECK_EQ(e.tag, std::string("verify"));
        CHECK_EQ(e.error, ErrorCode::Ok);
        CHECK(e.outcome.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
        CHECK(e.outcome.payload.find("\"semantic_tests_run\": false") != std::string::npos);
        CHECK(e.outcome.payload.find("defs=1") != std::string::npos);
      }
    }
  }
  CHECK(saw_done);

  // Cancellation & budget & invalid query
  CHECK_EQ(run_verify("py\nx = 1", {}, 0, true).error, ErrorCode::Cancelled);
  CHECK_EQ(run_verify("py\nx = 1\ny = 2\nz = 3\n", {}, 2, false).error, ErrorCode::Timeout);
  CHECK_EQ(run_verify("unknown_lang foo").error, ErrorCode::InvalidQuery);
  CHECK_EQ(run_verify("").error, ErrorCode::InvalidQuery);

  // Python `for` loop targets on the header line must not warn as undefined.
  auto py_loop = run_verify("py\ndef f(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\n");
  CHECK_EQ(py_loop.error, ErrorCode::Ok);
  CHECK(py_loop.payload.find("\"warnings\"") == std::string::npos);
}

TEST(verify_g40_polyglot_treesitter_all_11_languages) {
  struct LangCase {
    const char* lang;
    const char* good;
    const char* bad;
  };
  const LangCase cases[] = {
      {"rust", "fn add(a: i32, b: i32) -> i32 { a + b }\n", "fn add(a: i32, -> i32 { a + }\n"},
      {"c", "int add(int a, int b) { return a + b; }\n", "int add(int a, int b) { return a + ; }\n"},
      {"cpp", "template<typename T> T add(T a, T b) { return a + b; }\n", "template<typename T> T add( { return; }\n"},
      {"ts", "export function add(a: number, b: number): number { return a + b; }\n", "export function add(a: number,,): { return; }\n"},
      {"tsx", "export const Btn = () => <button>Hi</button>;\n", "export const Btn = () => <button>Hi</div;\n"},
      {"js", "function add(a, b) { return a + b; }\n", "function add(a, ) { return + ; }\n"},
      {"go", "package main\nfunc add(a int, b int) int { return a + b }\n", "package main\nfunc add(a int { return }\n"},
      {"py", "def add(a, b):\n    return a + b\n", "def add(a, b)\n    return a +\n"},
      {"java", "class Calc { int add(int a, int b) { return a + b; } }\n", "class Calc { int add(int a, ) { return ; } }\n"},
      {"cs", "class Calc { int Add(int a, int b) => a + b; }\n", "class Calc { int Add(int a, => ; }\n"},
      {"lua", "local function add(a, b) return a + b end\n", "local function add(a, b) return a + end\n"},
  };
  for (const auto& c : cases) {
    auto ok = run_verify(std::string(c.lang) + "\n" + c.good);
    CHECK_EQ(ok.error, ErrorCode::Ok);
    CHECK(ok.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
    CHECK(ok.payload.find("\"semantic_tests_run\": false") != std::string::npos);
    CHECK(ok.has_cos_meta);
    CHECK_EQ(ok.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    CHECK_EQ(ok.cos_code, static_cast<uint32_t>(COS_CODE_SYNTAX_DIAG));

    auto err = run_verify(std::string(c.lang) + "\n" + c.bad);
    CHECK_EQ(err.error, ErrorCode::Ok);
    CHECK(err.payload.rfind("ERR ", 0) == 0);
    CHECK(err.payload.find("L") != std::string::npos);
    CHECK(err.has_cos_meta);
    CHECK_EQ(err.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
    CHECK_EQ(err.cos_code, static_cast<uint32_t>(COS_CODE_SYNTAX_DIAG));
  }
}

TEST(verify_g40_sqlite_memory_and_authorizer_sandbox) {
  auto ok = run_verify(
      "sql\n"
      "CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT NOT NULL, qty INT);\n"
      "INSERT INTO items(name, qty) VALUES ('bolt', 12), ('nut', 30);\n"
      "SELECT name, qty FROM items ORDER BY id;\n");
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.rfind("OK sql", 0) == 0);
  CHECK(ok.payload.find("bolt,12") != std::string::npos);
  CHECK(ok.payload.find("nut,30") != std::string::npos);
  CHECK_EQ(ok.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  CHECK_EQ(ok.cos_code, static_cast<uint32_t>(COS_CODE_EXACT));

  // SQL syntax error -> ERR + SYNTAX_DIAG
  auto syn = run_verify("sql\nSELEC * FORM items;");
  CHECK_EQ(syn.error, ErrorCode::Ok);
  CHECK(syn.payload.rfind("ERR sql", 0) == 0);
  CHECK_EQ(syn.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
  CHECK_EQ(syn.cos_code, static_cast<uint32_t>(COS_CODE_SYNTAX_DIAG));

  // Authorizer blocks ATTACH, load_extension, and unsafe PRAGMA
  auto att = run_verify("sql\nATTACH DATABASE '/tmp/pwn.db' AS x;");
  CHECK_EQ(att.error, ErrorCode::Ok);
  CHECK(att.payload.rfind("ERR sql", 0) == 0);
  CHECK_EQ(att.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
  CHECK_EQ(att.cos_code, static_cast<uint32_t>(COS_CODE_INVALID_QUERY));

  auto prag = run_verify("sql\nPRAGMA journal_mode=WAL;");
  CHECK_EQ(prag.error, ErrorCode::Ok);
  CHECK(prag.payload.rfind("ERR sql", 0) == 0);
  CHECK_EQ(prag.cos_code, static_cast<uint32_t>(COS_CODE_INVALID_QUERY));
}

TEST(verify_g40_musicxml40_order_and_beat_sums) {
  const std::string valid_mxml =
      "musicxml\n"
      "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      "<score-partwise version=\"4.0\">\n"
      "  <part-list><score-part id=\"P1\"><part-name>Piano</part-name></score-part></part-list>\n"
      "  <part id=\"P1\">\n"
      "    <measure number=\"1\">\n"
      "      <attributes><divisions>2</divisions><key><fifths>0</fifths></key>"
      "<time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>\n"
      "      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>\n"
      "      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>\n"
      "    </measure>\n"
      "  </part>\n"
      "</score-partwise>\n";
  auto ok = run_verify(valid_mxml);
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(ok.payload.find("\"lang\": \"musicxml\"") != std::string::npos);
  CHECK_EQ(ok.cos_status, static_cast<uint32_t>(COS_STATUS_OK));

  // Element order violation in <attributes> (<time> before <divisions>)
  const std::string bad_order =
      "musicxml\n"
      "<score-partwise version=\"4.0\">\n"
      "  <part-list><score-part id=\"P1\"><part-name>P</part-name></score-part></part-list>\n"
      "  <part id=\"P1\"><measure number=\"1\">\n"
      "    <attributes><time><beats>4</beats><beat-type>4</beat-type></time><divisions>2</divisions></attributes>\n"
      "  </measure></part>\n"
      "</score-partwise>\n";
  auto err_ord = run_verify(bad_order);
  CHECK_EQ(err_ord.error, ErrorCode::Ok);
  CHECK(err_ord.payload.find("order violation") != std::string::npos);
  CHECK_EQ(err_ord.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));

  // Beat-sum mismatch (only 6 divisions instead of 8 in 4/4 with divisions=2)
  const std::string bad_beats =
      "musicxml\n"
      "<score-partwise version=\"4.0\">\n"
      "  <part-list><score-part id=\"P1\"><part-name>P</part-name></score-part></part-list>\n"
      "  <part id=\"P1\"><measure number=\"1\">\n"
      "    <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>\n"
      "    <note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration></note>\n"
      "  </measure></part>\n"
      "</score-partwise>\n";
  auto err_beats = run_verify(bad_beats);
  CHECK_EQ(err_beats.error, ErrorCode::Ok);
  CHECK(err_beats.payload.find("beat-sum mismatch") != std::string::npos);
  CHECK_EQ(err_beats.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
}

TEST(verify_g40_atomic_diff_apply_reparse_and_insufficient_context) {
  VerifyCoprocessor v;
  CancelFlag cancel{false};

  // Missing base snapshot on explicit `lang="diff"` -> COS_CODE_INSUFFICIENT_CONTEXT
  CoRequest req_miss;
  req_miss.tag = "verify";
  req_miss.query =
      "lang=\"diff\"\n"
      "--- a/lib.rs\n"
      "+++ b/lib.rs\n"
      "@@ -1,3 +1,3 @@\n"
      " fn add(a: i32, b: i32) -> i32 {\n"
      "-    a - b\n"
      "+    a + b\n"
      " }\n";
  auto r_miss = v.execute(req_miss, cancel);
  CHECK_EQ(r_miss.error, ErrorCode::Ok);
  CHECK(r_miss.has_cos_meta);
  CHECK_EQ(r_miss.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
  CHECK_EQ(r_miss.cos_code, static_cast<uint32_t>(COS_CODE_INSUFFICIENT_CONTEXT));

  // With base snapshot in req.inline_files -> atomic patch apply + Rust tree-sitter re-parse OK!
  CoRequest req_ok = req_miss;
  req_ok.inline_files.push_back(InlineFile{
      "src/lib.rs", "rust", "fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n"});
  auto r_ok = v.execute(req_ok, cancel);
  CHECK_EQ(r_ok.error, ErrorCode::Ok);
  CHECK(r_ok.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(r_ok.payload.find("\"lang\": \"diff\"") != std::string::npos);
  CHECK(r_ok.payload.find("reparse=rust OK") != std::string::npos);
  CHECK_EQ(r_ok.cos_status, static_cast<uint32_t>(COS_STATUS_OK));

  // Patch introducing a Rust syntax error -> caught by tree-sitter re-parse!
  CoRequest req_bad = req_ok;
  req_bad.query =
      "lang=\"diff\"\n"
      "--- a/lib.rs\n"
      "+++ b/lib.rs\n"
      "@@ -1,3 +1,3 @@\n"
      " fn add(a: i32, b: i32) -> i32 {\n"
      "-    a - b\n"
      "+    a + )\n"
      " }\n";
  auto r_bad = v.execute(req_bad, cancel);
  CHECK_EQ(r_bad.error, ErrorCode::Ok);
  CHECK(r_bad.payload.rfind("ERR diff", 0) == 0);
  CHECK(r_bad.payload.find("patched rust") != std::string::npos);
  CHECK_EQ(r_bad.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
}

TEST(verify_g43_musicxml_forward_polyphonic_zero_fp) {
  // G42-BUG-2: Polyphonic two-voice measure with `<backup>` + `<forward><voice>2</voice>`
  // must credit `<forward>` duration to voice 2 and pass with 0 errors.
  const std::string poly_voiced =
      "musicxml\n"
      "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      "<score-partwise version=\"4.0\">\n"
      "  <part-list><score-part id=\"P1\"><part-name>Oboe</part-name></score-part></part-list>\n"
      "  <part id=\"P1\">\n"
      "    <measure number=\"1\">\n"
      "      <attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
      "<time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>\n"
      "      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>\n"
      "      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>\n"
      "      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>\n"
      "      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>\n"
      "      <backup><duration>16</duration></backup>\n"
      "      <forward><duration>8</duration><voice>2</voice></forward>\n"
      "      <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice><type>half</type></note>\n"
      "    </measure>\n"
      "  </part>\n"
      "</score-partwise>\n";
  auto ok1 = run_verify(poly_voiced);
  CHECK_EQ(ok1.error, ErrorCode::Ok);
  CHECK(ok1.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(ok1.payload.find("\"lang\": \"musicxml\"") != std::string::npos);
  CHECK_EQ(ok1.cos_status, static_cast<uint32_t>(COS_STATUS_OK));

  // Unvoiced `<forward><duration>8</duration></forward>` before voice 2 note must also pass.
  const std::string poly_unvoiced =
      "musicxml\n"
      "<score-partwise version=\"4.0\">\n"
      "  <part-list><score-part id=\"P1\"><part-name>Oboe</part-name></score-part></part-list>\n"
      "  <part id=\"P1\"><measure number=\"1\">\n"
      "    <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>\n"
      "    <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice></note>\n"
      "    <backup><duration>16</duration></backup>\n"
      "    <forward><duration>8</duration></forward>\n"
      "    <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice></note>\n"
      "  </measure></part>\n"
      "</score-partwise>\n";
  auto ok2 = run_verify(poly_unvoiced);
  CHECK_EQ(ok2.error, ErrorCode::Ok);
  CHECK(ok2.payload.find("\"status\": \"syntax_ok\"") != std::string::npos);
  CHECK(ok2.payload.find("\"lang\": \"musicxml\"") != std::string::npos);
  CHECK_EQ(ok2.cos_status, static_cast<uint32_t>(COS_STATUS_OK));

  // Real beat-sum mismatch (forward 4 + note 8 = 12 != 16) must STILL fail!
  const std::string bad_forward =
      "musicxml\n"
      "<score-partwise version=\"4.0\">\n"
      "  <part-list><score-part id=\"P1\"><part-name>Oboe</part-name></score-part></part-list>\n"
      "  <part id=\"P1\"><measure number=\"1\">\n"
      "    <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>\n"
      "    <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice></note>\n"
      "    <backup><duration>16</duration></backup>\n"
      "    <forward><duration>4</duration><voice>2</voice></forward>\n"
      "    <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice></note>\n"
      "  </measure></part>\n"
      "</score-partwise>\n";
  auto bad = run_verify(bad_forward);
  CHECK_EQ(bad.error, ErrorCode::Ok);
  CHECK(bad.payload.find("beat-sum mismatch") != std::string::npos);
  CHECK_EQ(bad.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
}

TEST(verify_g43_sqlite_fts5_and_pragma_foreign_keys) {
  // G42-BUG-3a: FTS5 virtual table + bm25() ranking must work in :memory: sandbox.
  auto fts = run_verify(
      "sql\n"
      "CREATE VIRTUAL TABLE docs USING fts5(title, body);\n"
      "INSERT INTO docs(title, body) VALUES ('rust', 'ownership and borrow checker'), "
      "('cpp', 'std expected and spans');\n"
      "SELECT title FROM docs WHERE docs MATCH 'ownership' ORDER BY bm25(docs) ASC;\n");
  CHECK_EQ(fts.error, ErrorCode::Ok);
  CHECK(fts.payload.rfind("OK sql", 0) == 0);
  CHECK(fts.payload.find("rust") != std::string::npos);
  CHECK_EQ(fts.cos_status, static_cast<uint32_t>(COS_STATUS_OK));

  // G42-BUG-3b: Harmless `PRAGMA foreign_keys = ON` allowed; unsafe PRAGMAs STILL blocked!
  auto fk = run_verify(
      "sql\n"
      "PRAGMA foreign_keys = ON;\n"
      "CREATE TABLE p(id INTEGER PRIMARY KEY);\n"
      "CREATE TABLE c(pid INTEGER REFERENCES p(id));\n"
      "INSERT INTO p VALUES (1); INSERT INTO c VALUES (1);\n"
      "SELECT count(*) FROM c;\n");
  CHECK_EQ(fk.error, ErrorCode::Ok);
  CHECK(fk.payload.rfind("OK sql", 0) == 0);
  CHECK_EQ(fk.cos_status, static_cast<uint32_t>(COS_STATUS_OK));

  auto bad_prag = run_verify("sql\nPRAGMA temp_store = FILE;");
  CHECK_EQ(bad_prag.error, ErrorCode::Ok);
  CHECK(bad_prag.payload.rfind("ERR sql", 0) == 0);
  CHECK_EQ(bad_prag.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
  CHECK_EQ(bad_prag.cos_code, static_cast<uint32_t>(COS_CODE_INVALID_QUERY));
}

TEST(verify_g43_cpp_pragma_once_warning_zero_fp) {
  auto warn_res = run_verify(
      "cpp23\n"
      "#pragma once\n"
      "#include <cstdint>\n"
      "int add(int a, int b) { return a + b; }\n");
  CHECK_EQ(warn_res.error, ErrorCode::Ok);
  CHECK(warn_res.has_cos_meta);
  CHECK_EQ(warn_res.cos_code, static_cast<uint32_t>(COS_CODE_SYNTAX_DIAG));
  CHECK_EQ(warn_res.cos_severity, static_cast<uint32_t>(COS_SEVERITY_WARN));
  CHECK(warn_res.payload.find("pragma-once-outside-header") != std::string::npos);

  // Clean .cpp translation unit without `#pragma once` has severity INFO and 0 warnings.
  auto clean_res = run_verify(
      "cpp23\n"
      "#include <cstdint>\n"
      "int add(int a, int b) { return a + b; }\n");
  CHECK_EQ(clean_res.error, ErrorCode::Ok);
  CHECK_EQ(clean_res.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  CHECK_EQ(clean_res.cos_severity, static_cast<uint32_t>(COS_SEVERITY_INFO));
  CHECK(clean_res.payload.find("\"warnings\"") == std::string::npos);

  // C++14+ digit separators (`0x8000'0000u`) and C++23 deducing `this` must pass with 0 FPs!
  auto cpp23_modern = run_verify(
      "cpp23\n"
      "template <typename T> struct Box {\n"
      "  T v;\n"
      "  template <typename Self> constexpr auto&& get(this Self&& self) noexcept { return self.v; }\n"
      "};\n"
      "constexpr unsigned mask(unsigned x) { return x ^ 0x8000'0000u; }\n");
  CHECK_EQ(cpp23_modern.error, ErrorCode::Ok);
  CHECK_EQ(cpp23_modern.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  CHECK_EQ(cpp23_modern.cos_severity, static_cast<uint32_t>(COS_SEVERITY_INFO));

  // Schema-less standalone SQL SELECT query passes syntax check with INSUFFICIENT_CONTEXT (0 FP),
  // whereas a query WITH CREATE TABLE referencing a nonexistent table still fails!
  auto schemaless = run_verify(
      "sql\n"
      "SELECT u.id FROM users u WHERE u.active = 1 ORDER BY u.id ASC;\n");
  CHECK_EQ(schemaless.error, ErrorCode::Ok);
  CHECK_EQ(schemaless.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  CHECK_EQ(schemaless.cos_code, static_cast<uint32_t>(COS_CODE_INSUFFICIENT_CONTEXT));

  auto bad_with_ddl = run_verify(
      "sql\n"
      "CREATE TABLE users(id INT);\n"
      "SELECT id FROM nonexistent_table;\n");
  CHECK_EQ(bad_with_ddl.error, ErrorCode::Ok);
  CHECK_EQ(bad_with_ddl.cos_status, static_cast<uint32_t>(COS_STATUS_ERR));
}

TEST(verify_q1a_treesitter_syntax_only_silent_pass_helper) {
  std::string err;
  // Clean Python / Rust / C++ -> returns false and empty err (0 tokens injected!)
  CHECK(!verify_treesitter_syntax_only("py", "def add(a, b):\n    return a + b\n", &err));
  CHECK(err.empty());
  CHECK(!verify_treesitter_syntax_only("rust", "fn add(a: i32, b: i32) -> i32 { a + b }\n", &err));
  CHECK(err.empty());
  CHECK(!verify_treesitter_syntax_only("cpp", "int main() { return 0; }\n", &err));
  CHECK(err.empty());
  // Unsupported language -> silent pass (returns false)
  CHECK(!verify_treesitter_syntax_only("markdown", "# hello\n", &err));
  CHECK(err.empty());
  // Syntax errors -> returns true with exact diagnostic!
  CHECK(verify_treesitter_syntax_only("py", "def add(a, b)\n    return a +\n", &err));
  CHECK(err.rfind("ERR py", 0) == 0);
  CHECK(verify_treesitter_syntax_only("rust", "fn main( { let x = ; }\n", &err));
  CHECK(err.rfind("ERR rust", 0) == 0);
}
