#include "test_common.hpp"

#include <coproc/cos_bus_abi_v1.h>
#include <coproc/inline_extract.hpp>
#include <coproc/sym_coproc.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

using namespace coproc;
namespace fs = std::filesystem;

namespace {

struct Fixture {
  fs::path root;
  explicit Fixture(const std::string& name) {
    root = fs::temp_directory_path() / ("coproc_fixture_" + name);
    fs::remove_all(root);
    fs::create_directories(root);
  }
  ~Fixture() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
  void write(const std::string& rel, const std::string& content) {
    const fs::path p = root / rel;
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out << content;
  }
  void remove(const std::string& rel) {
    std::error_code ec;
    fs::remove(root / rel, ec);
  }
};

const SymSymbol* find_symbol(const std::vector<SymSymbol>& syms,
                             const std::string& name) {
  for (const auto& s : syms) {
    if (s.name == name) return &s;
  }
  return nullptr;
}

bool has_test(const std::vector<SymTestTitle>& tests, const std::string& title) {
  for (const auto& t : tests) {
    if (t.title == title) return true;
  }
  return false;
}

size_t count_lines(const std::string& s) {
  if (s.empty()) return 0;
  size_t n = 1;
  for (char c : s) {
    if (c == '\n') ++n;
  }
  return n;
}

} // namespace

TEST(ts_scanner_extracts_signatures_and_exports) {
  const std::string src = R"(import { x } from "y";
export function add(a: number, b: number): number { return a + b; }
export const multiply = (a: number, b: number) => a * b;
export class Calculator {
  private hidden() {}
}
export interface Options { value: number }
export type Result = number;
export function* genSeq() { yield 1; }
function helper() {}
const local = 1;
)";
  auto syms = SymCoprocessor::scan_source("src/math.ts", src);
  auto* add = find_symbol(syms, "add");
  CHECK(add != nullptr);
  CHECK_EQ(add->path, std::string("src/math.ts"));
  CHECK_EQ(add->line, 2u);
  CHECK(add->signature.find("export function add(a: number, b: number): number") !=
        std::string::npos);
  CHECK(find_symbol(syms, "multiply") != nullptr);
  CHECK(find_symbol(syms, "Calculator") != nullptr);
  CHECK(find_symbol(syms, "Options") != nullptr);
  CHECK(find_symbol(syms, "Result") != nullptr);
  CHECK(find_symbol(syms, "genSeq") != nullptr);
  CHECK(find_symbol(syms, "helper") != nullptr);
  CHECK(find_symbol(syms, "local") != nullptr);
}

TEST(cpp_scanner_extracts_top_level_only) {
  const std::string src = R"(#include <cstdio>
namespace ns {
class Widget {
 public:
  void method();
};
}
struct Point { int x; int y; };
enum class Color { Red };
static int helper(int a) { return a; }
int main() {
  int local = 0;
  if (local) {}
  return 0;
}
)";
  auto syms = SymCoprocessor::scan_source("src/main.cpp", src);
  CHECK(find_symbol(syms, "Widget") != nullptr);
  CHECK(find_symbol(syms, "Point") != nullptr);
  CHECK(find_symbol(syms, "Color") != nullptr);
  CHECK(find_symbol(syms, "helper") != nullptr);
  CHECK(find_symbol(syms, "main") != nullptr);
  CHECK(find_symbol(syms, "local") == nullptr);
  CHECK(find_symbol(syms, "if") == nullptr);
  CHECK(find_symbol(syms, "method") == nullptr); // indented member
}

TEST(python_scanner_extracts_top_level_only) {
  const std::string src = R"(import os

def top_level(a, b):
    def nested():
        pass
    return a + b

class Thing:
    def method(self):
        pass

async def async_fn():
    pass
)";
  auto syms = SymCoprocessor::scan_source("pkg/mod.py", src);
  CHECK(find_symbol(syms, "top_level") != nullptr);
  CHECK(find_symbol(syms, "Thing") != nullptr);
  CHECK(find_symbol(syms, "async_fn") != nullptr);
  CHECK(find_symbol(syms, "nested") == nullptr);
  CHECK(find_symbol(syms, "method") == nullptr);
}

TEST(comment_stripper_preserves_strings_and_cpp_digit_separators) {
  const std::string ts_src = R"(// /* not a real block comment
export const url = "https://example.com/*still-string*/";
export function afterString(): number { return 42; }
/* block comment */ export function afterBlock(): void {}
)";
  auto ts_syms = SymCoprocessor::scan_source("src/comments.ts", ts_src);
  CHECK(find_symbol(ts_syms, "url") != nullptr);
  CHECK(find_symbol(ts_syms, "afterString") != nullptr);
  CHECK(find_symbol(ts_syms, "afterBlock") != nullptr);

  const std::string cpp_src = R"(constexpr uint64_t kCap = 1'000'000;
const char* kUrl = "http://a/*b*/";
// /* fake block open
int realFunc(int x) { return x; }
)";
  auto cpp_syms = SymCoprocessor::scan_source("src/digits.cpp", cpp_src);
  CHECK(find_symbol(cpp_syms, "realFunc") != nullptr);

  const std::string py_src = R"(# def commented_out(): pass
S = "/* not a comment in python */"
def real_py():
    return S
)";
  auto py_syms = SymCoprocessor::scan_source("src/mod.py", py_src);
  CHECK(find_symbol(py_syms, "commented_out") == nullptr);
  CHECK(find_symbol(py_syms, "real_py") != nullptr);
}

TEST(test_scanner_matches_top_level_titles_only) {
  const std::string src = R"(import { test } from "node:test";
test("top level one", () => {
  t.test("nested subtest", () => {});
});
test("top level two", () => {});
test.skip("skipped", () => {});
test.todo("todo", () => {});
describe("suite name", () => {
  it("inner it", () => {});
});
suite("suite two", () => {});
// test("commented out", () => {});
/* test("block commented", () => {}); */
/* prefix */ test("after block comment", () => {});
test("escaped \"quote\" title", () => {});
)";
  auto tests = SymCoprocessor::scan_tests("src/clause.test.ts", src);
  CHECK(has_test(tests, "top level one"));
  CHECK(has_test(tests, "top level two"));
  CHECK(has_test(tests, "suite name"));
  CHECK(has_test(tests, "inner it"));
  CHECK(has_test(tests, "suite two"));
  CHECK(has_test(tests, "after block comment"));
  CHECK(has_test(tests, "escaped \"quote\" title"));
  CHECK(!has_test(tests, "nested subtest"));
  CHECK(!has_test(tests, "skipped"));
  CHECK(!has_test(tests, "todo"));
  CHECK(!has_test(tests, "commented out"));
  CHECK(!has_test(tests, "block commented"));
}

TEST(secret_paths_are_excluded_without_overexcluding_benign_sources) {
  // Directory-level and basename-level secrets MUST be excluded (case-insensitive).
  CHECK(SymCoprocessor::is_secret_path(".env"));
  CHECK(SymCoprocessor::is_secret_path("config/.env.production"));
  CHECK(SymCoprocessor::is_secret_path("secrets/api.ts"));
  CHECK(SymCoprocessor::is_secret_path("app/my_secrets/a.ts"));
  CHECK(SymCoprocessor::is_secret_path("app/Secrets/Nested/handler.cpp"));
  CHECK(SymCoprocessor::is_secret_path("secrets/api-secret.txt"));
  CHECK(SymCoprocessor::is_secret_path(".ssh/id_rsa"));
  CHECK(SymCoprocessor::is_secret_path(".ssh/config"));
  CHECK(SymCoprocessor::is_secret_path("credentials.json"));
  CHECK(SymCoprocessor::is_secret_path("config/credentials/db.ts"));
  CHECK(SymCoprocessor::is_secret_path("certs/server.pem"));
  CHECK(SymCoprocessor::is_secret_path("certs/server.key"));
  CHECK(SymCoprocessor::is_secret_path("config/api_token.json"));
  CHECK(SymCoprocessor::is_secret_path("config/auth_token.txt"));
  CHECK(SymCoprocessor::is_secret_path("src/secret_helper.ts"));
  CHECK(SymCoprocessor::is_secret_path(".git/config"));
  CHECK(SymCoprocessor::is_secret_path("node_modules/pkg/index.js"));
  CHECK(SymCoprocessor::is_secret_path("dist/bundle.js"));
  CHECK(SymCoprocessor::is_secret_path("build/out.js"));
  CHECK(SymCoprocessor::is_secret_path(".rings/local/objects/x"));

  // Benign source files MUST NOT be over-excluded!
  CHECK(!SymCoprocessor::is_secret_path("src/tokenizer.cpp"));
  CHECK(!SymCoprocessor::is_secret_path("src/tokenizer.ts"));
  CHECK(!SymCoprocessor::is_secret_path("include/tokenizer.hpp"));
  CHECK(!SymCoprocessor::is_secret_path("src/keyboard.cpp"));
  CHECK(!SymCoprocessor::is_secret_path("src/math.ts"));
  CHECK(!SymCoprocessor::is_secret_path("src/main.cpp"));
}

TEST(sym_index_queries_and_snapshot_pinning) {
  Fixture f("index");
  f.write("src/math.ts", R"(export function add(a: number, b: number): number {
  return a + b;
}
export const sub = (a: number, b: number) => a - b;
)");
  f.write("src/math.test.ts", R"(import { test } from "node:test";
test("adds numbers", () => {});
test("subtracts numbers", () => {});
)");
  f.write("src/util.py", "def helper(x):\n    return x\n");
  f.write("src/tokenizer.cpp", "int tokenize(const char* s) { return 0; }\n");
  f.write("secrets/api.ts", "export function leaked_from_dir() {}\n");
  f.write("src/secret_helper.ts", "export function leaked() {}\n");
  f.write("src/ok.ts", "export function visible() {}\n");
  f.write(".env", "SECRET=1\n");
  f.write("node_modules/pkg/index.js", "export function dep() {}\n");

  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  auto snap = sym.snapshot();
  CHECK_EQ(snap->generation, 1u);
  CHECK_EQ(snap->file_by_path.count("src/math.ts"), 1u);
  CHECK_EQ(snap->file_by_path.count("src/tokenizer.cpp"), 1u);
  CHECK_EQ(snap->file_by_path.count("secrets/api.ts"), 0u);
  CHECK_EQ(snap->file_by_path.count("src/secret_helper.ts"), 0u);
  CHECK_EQ(snap->file_by_path.count(".env"), 0u);
  CHECK_EQ(snap->file_by_path.count("node_modules/pkg/index.js"), 0u);

  CoRequest req;
  req.tenant = "t";
  req.engine_version = "sym-1";
  req.snapshot_gen = snap->generation;
  req.query = "sig:add";
  CancelFlag cancel{false};
  CoResult r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("sig:add -> export function add") != std::string::npos);
  CHECK(r.payload.find("src/math.ts:1") != std::string::npos);

  req.query = "sig:tokenize";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("src/tokenizer.cpp:1") != std::string::npos);

  req.query = "sig:leaked_from_dir";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("(no match)"));

  req.query = "file:src/math.ts";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("add (function) src/math.ts:1") != std::string::npos);
  CHECK(r.payload.find("sub (const) src/math.ts:4") != std::string::npos);

  req.query = "tests:math.test";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("test:adds numbers src/math.test.ts:2") != std::string::npos);
  CHECK(r.payload.find("test:subtracts numbers src/math.test.ts:3") != std::string::npos);

  req.query = "find:add";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("add") != std::string::npos);

  req.query = "find:no_such_symbol";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(r.payload, std::string("(no match)"));

  req.query = "bogus:query";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);

  req.snapshot_gen = 999;
  req.query = "sig:add";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::InvalidQuery);
}

TEST(sym_snapshot_swap_is_atomic_and_immutable_for_readers) {
  Fixture f("swap");
  f.write("a.ts", "export function one() {}\n");
  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  auto before = sym.snapshot();
  CHECK_EQ(before->generation, 1u);

  f.write("b.ts", "export function two() {}\n");
  CHECK(sym.reindex());
  auto after = sym.snapshot();
  CHECK_EQ(after->generation, 2u);
  CHECK_EQ(before->file_by_path.count("b.ts"), 0u); // old snapshot immutable
  CHECK_EQ(after->file_by_path.count("b.ts"), 1u);

  CoRequest req;
  req.snapshot_gen = before->generation;
  req.query = "sig:one";
  CancelFlag cancel{false};
  CHECK_EQ(sym.execute(req, cancel).error, ErrorCode::InvalidQuery);
}

TEST(path_traversal_symlink_oversized_and_hardlink_protection) {
  Fixture f("escape");
  f.write("src/inside.ts", "export function inside() {}\n");
  // Oversized file beyond opts.max_file_bytes
  f.write("src/huge.ts", "export function tooBig() {}\n" + std::string(4096, ' '));

  const fs::path outside = fs::temp_directory_path() / "coproc_outside_secret";
  fs::remove_all(outside);
  fs::create_directories(outside);
  {
    std::ofstream out(outside / "leak.ts", std::ios::binary);
    out << "export function leaked() {}\n";
  }
  std::error_code ec;
  fs::create_symlink(outside, f.root / "src" / "escape_dir", ec);
  fs::create_symlink(outside / "leak.ts", f.root / "src" / "escape_file.ts", ec);
  // In-repo file symlink must also be rejected (O_NOFOLLOW, zero duplicates)
  fs::create_symlink(f.root / "src" / "inside.ts",
                     f.root / "src" / "alias_sym.ts", ec);
  // Hardlink inside repo must be deduplicated by (dev, ino)
  fs::create_hard_link(f.root / "src" / "inside.ts",
                       f.root / "src" / "z_hardlink.ts", ec);

  SymIndexOptions opts;
  opts.max_file_bytes = 2048;
  SymCoprocessor sym(f.root.string(), opts);
  CHECK(sym.reindex());
  auto snap = sym.snapshot();
  CHECK_EQ(snap->file_by_path.count("src/inside.ts"), 1u);
  CHECK_EQ(snap->file_by_path.count("src/huge.ts"), 0u);
  CHECK_EQ(snap->file_by_path.count("src/escape_dir/leak.ts"), 0u);
  CHECK_EQ(snap->file_by_path.count("src/escape_file.ts"), 0u);
  CHECK_EQ(snap->file_by_path.count("src/alias_sym.ts"), 0u);
  CHECK_EQ(snap->file_by_path.count("src/z_hardlink.ts"), 0u);

  // reindex_file() must also reject symlinks, oversized files, and traversal.
  const uint64_t gen = sym.snapshot_gen();
  CHECK(!sym.reindex_file("../coproc_outside_secret/leak.ts"));
  CHECK(!sym.reindex_file("/etc/passwd"));
  CHECK(!sym.reindex_file("src/escape_file.ts"));
  CHECK(!sym.reindex_file("src/alias_sym.ts"));
  CHECK(!sym.reindex_file("src/huge.ts"));
  CHECK_EQ(sym.snapshot_gen(), gen);

  fs::remove_all(outside, ec);
}

TEST(find_is_bounded_to_top_k_and_enforces_deterministic_budget) {
  Fixture f("topk");
  std::string src;
  for (int i = 0; i < 40; ++i) {
    src += "export function common_" + std::to_string(i) + "() {}\n";
  }
  f.write("src/many.ts", src);
  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  CoRequest req;
  req.snapshot_gen = sym.snapshot_gen();
  req.query = "find:common_";
  CancelFlag cancel{false};
  CoResult r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(count_lines(r.payload) <= 8u);

  // Exhausting deterministic_budget must fail closed with Timeout.
  req.deterministic_budget = 3;
  CoResult budgeted = sym.execute(req, cancel);
  CHECK_EQ(budgeted.error, ErrorCode::Timeout);
  CHECK(budgeted.payload.empty());
}

TEST(sym_callers_and_refs_queries) {
  Fixture f("callers");
  f.write("src/core.ts", R"(export function computeScore(x: number): number {
  return x * 2;
}
export function onEvent(v: number): void {
  // computeScore(999) inside comment must not match
  const msg = "computeScore(123) inside string must not match";
}
)");
  f.write("src/app.ts", R"(import { computeScore, onEvent } from "./core.js";
export function runAll(items: number[]) {
  const a = computeScore(10);
  const mapped = items.map(computeScore);
  registerHandler(onEvent);
  return a + mapped.length;
}
)");
  f.write("src/native.cpp", R"(int helper(int v) { return v + 1; }
int caller() {
  return helper(42);
}
)");

  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  CancelFlag cancel{false};

  CoRequest req;
  req.snapshot_gen = sym.snapshot_gen();
  req.query = "callers:computeScore";
  CoResult r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  // Direct call (line 3) and callback pass (line 4), NOT definition/import/comment/string.
  CHECK(r.payload.find("ref:computeScore src/app.ts:3") != std::string::npos);
  CHECK(r.payload.find("ref:computeScore src/app.ts:4") != std::string::npos);
  CHECK(r.payload.find("src/core.ts") == std::string::npos);
  CHECK_EQ(count_lines(r.payload), 2u);

  // Alias refs:<name> returns identical output.
  req.query = "refs:computeScore";
  CoResult r_alias = sym.execute(req, cancel);
  CHECK_EQ(r_alias.error, ErrorCode::Ok);
  CHECK_EQ(r_alias.payload, r.payload);

  // Callback-only reference lookup.
  req.query = "callers:onEvent";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("ref:onEvent src/app.ts:5") != std::string::npos);

  // C++ caller lookup.
  req.query = "callers:helper";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("ref:helper src/native.cpp:3") != std::string::npos);
  CHECK(r.payload.find("src/native.cpp:1") == std::string::npos);

  // Bounded top-16 check when > 20 call sites exist.
  std::string many = "export function hot() {}\nexport function run() {\n";
  for (int i = 0; i < 24; ++i) many += "  hot();\n";
  many += "}\n";
  f.write("src/hot.ts", many);
  CHECK(sym.reindex());
  req.snapshot_gen = sym.snapshot_gen();
  req.query = "callers:hot";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK_EQ(count_lines(r.payload), 16u);
}

TEST(sym_fields_queries_cpp_and_ts) {
  Fixture f("fields");
  f.write("include/state.hpp", R"(namespace demo {
struct Config {
  size_t max_calls = 16;
  std::chrono::milliseconds timeout{250};
  std::function<void(int)> callback;
  int buckets[8];
  bool is_valid() const { return max_calls > 0; }
};
struct Point { int x; int y; };
class Engine {
 public:
  void run();
 private:
  int threads_ = 4;
  std::string name_;
};
}
)");
  f.write("src/types.ts", R"(export interface UserProfile {
  readonly id: string;
  email?: string;
  onUpdate: (n: number) => void;
  greet(name: string): string;
}
export type Vec2 = { x: number; y: number };
export class Session {
  private readonly tokenCount: number = 0;
  public active: boolean = true;
  close(): void {}
}
)");

  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  CancelFlag cancel{false};
  CoRequest req;
  req.snapshot_gen = sym.snapshot_gen();

  req.query = "fields:Config";
  CoResult r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("fields:Config (struct) include/state.hpp:2") != std::string::npos);
  CHECK(r.payload.find("max_calls: size_t") != std::string::npos);
  CHECK(r.payload.find("timeout: std::chrono::milliseconds") != std::string::npos);
  CHECK(r.payload.find("callback: std::function<void(int)>") != std::string::npos);
  CHECK(r.payload.find("buckets: int[8]") != std::string::npos);
  CHECK(r.payload.find("is_valid") == std::string::npos);

  req.query = "fields:Point";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("{x: int, y: int}") != std::string::npos);

  req.query = "fields:Engine";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("threads_: int") != std::string::npos);
  CHECK(r.payload.find("name_: std::string") != std::string::npos);
  CHECK(r.payload.find("run") == std::string::npos);

  req.query = "fields:UserProfile";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("id: string") != std::string::npos);
  CHECK(r.payload.find("email?: string") != std::string::npos);
  CHECK(r.payload.find("onUpdate: (n: number) => void") != std::string::npos);
  CHECK(r.payload.find("greet") == std::string::npos);

  req.query = "fields:Vec2";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("{x: number, y: number}") != std::string::npos);

  req.query = "fields:Session";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("tokenCount: number") != std::string::npos);
  CHECK(r.payload.find("active: boolean") != std::string::npos);
  CHECK(r.payload.find("close") == std::string::npos);
}

TEST(sym_imports_exports_and_importers_queries) {
  Fixture f("imports");
  f.write("src/core/math.ts", R"(export function add(a: number, b: number) { return a + b; }
export { add as sum };
)");
  f.write("src/ui/app.ts", R"(import { add } from "../core/math.js";
export function render() { return add(1, 2); }
)");
  f.write("src/cli.ts", R"(import { render } from "./ui/app";
import { add } from "./core/math";
export const version = "1.0";
)");
  f.write("include/coproc/foo.hpp", "struct Foo { int x; };\n");
  f.write("src/foo.cpp", "#include <coproc/foo.hpp>\nint makeFoo() { return 1; }\n");
  f.write("pkg/util.py", "def helper():\n    return 1\n");
  f.write("pkg/app.py", "from pkg.util import helper\ndef run():\n    return helper()\n");

  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  CancelFlag cancel{false};
  CoRequest req;
  req.snapshot_gen = sym.snapshot_gen();

  req.query = "imports:src/core/math.ts";
  CoResult r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("exports: [add, sum]") != std::string::npos);
  CHECK(r.payload.find("importers: [src/cli.ts, src/ui/app.ts]") != std::string::npos);

  req.query = "imports:src/ui/app.ts";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("imports: [../core/math.js]") != std::string::npos);
  CHECK(r.payload.find("exports: [render]") != std::string::npos);
  CHECK(r.payload.find("importers: [src/cli.ts]") != std::string::npos);

  req.query = "imports:include/coproc/foo.hpp";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("importers: [src/foo.cpp]") != std::string::npos);

  req.query = "imports:pkg/util.py";
  r = sym.execute(req, cancel);
  CHECK_EQ(r.error, ErrorCode::Ok);
  CHECK(r.payload.find("importers: [pkg/app.py]") != std::string::npos);
}

TEST(sym_incremental_reindex_file_modify_add_delete) {
  Fixture f("incremental");
  f.write("src/a.ts", "export function alpha() { return 1; }\n");
  f.write("src/b.ts",
          "import { alpha } from './a';\nexport function beta() { return alpha(); }\n");

  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  auto snap1 = sym.snapshot();
  CHECK_EQ(snap1->generation, 1u);

  CancelFlag cancel{false};
  CoRequest req;

  // 1. Modify src/a.ts: rename alpha -> alphaV2 + add interface Info
  f.write("src/a.ts",
          "export interface Info { count: number; }\nexport function alphaV2() { return 2; }\n");
  CHECK(sym.reindex_file("src/a.ts"));
  auto snap2 = sym.snapshot();
  CHECK_EQ(snap2->generation, 2u);
  // Old snapshot remains untouched!
  CHECK_EQ(snap1->generation, 1u);

  req.snapshot_gen = snap2->generation;
  req.query = "sig:alpha";
  CHECK_EQ(sym.execute(req, cancel).payload, std::string("(no match)"));
  req.query = "sig:alphaV2";
  CHECK(sym.execute(req, cancel).payload.find("src/a.ts:2") != std::string::npos);
  req.query = "fields:Info";
  CHECK(sym.execute(req, cancel).payload.find("count: number") != std::string::npos);

  // 2. Add new file src/c.ts importing ./a and calling alphaV2
  f.write("src/c.ts",
          "import { alphaV2 } from './a';\nexport function gamma() { return alphaV2(); }\n");
  CHECK(sym.reindex_file("src/c.ts"));
  auto snap3 = sym.snapshot();
  CHECK_EQ(snap3->generation, 3u);
  CHECK_EQ(snap3->file_by_path.count("src/c.ts"), 1u);

  req.snapshot_gen = snap3->generation;
  req.query = "callers:alphaV2";
  CHECK(sym.execute(req, cancel).payload.find("src/c.ts:2") != std::string::npos);
  req.query = "imports:src/a.ts";
  CHECK(sym.execute(req, cancel).payload.find("src/c.ts") != std::string::npos);

  // 3. Delete src/b.ts and incrementally reindex it
  f.remove("src/b.ts");
  CHECK(sym.reindex_file("src/b.ts"));
  auto snap4 = sym.snapshot();
  CHECK_EQ(snap4->generation, 4u);
  CHECK_EQ(snap4->file_by_path.count("src/b.ts"), 0u);

  req.snapshot_gen = snap4->generation;
  req.query = "sig:beta";
  CHECK_EQ(sym.execute(req, cancel).payload, std::string("(no match)"));
  req.query = "imports:src/a.ts";
  CoResult imp = sym.execute(req, cancel);
  CHECK(imp.payload.find("src/b.ts") == std::string::npos);
  CHECK(imp.payload.find("src/c.ts") != std::string::npos);

  // Secret path rejected by reindex_file()
  f.write("secrets/api.ts", "export function nope() {}\n");
  CHECK(!sym.reindex_file("secrets/api.ts"));
  CHECK_EQ(sym.snapshot_gen(), 4u);
}

TEST(sym_concurrent_reindex_and_reader_stress) {
  Fixture f("concurrent");
  for (int i = 0; i < 20; ++i) {
    f.write("src/m" + std::to_string(i) + ".ts",
            "export interface S" + std::to_string(i) + " { v: number; }\n"
            "export function fn" + std::to_string(i) + "() { return " +
                std::to_string(i) + "; }\n");
  }
  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());

  std::atomic<bool> stop{false};
  std::vector<std::thread> threads;

  // 4 concurrent readers exercising all query types
  for (int r = 0; r < 4; ++r) {
    threads.emplace_back([&, r] {
      CancelFlag cancel{false};
      int iter = 0;
      while (!stop.load(std::memory_order_acquire)) {
        CoRequest req;
        req.snapshot_gen = 0; // latest immutable snapshot
        const int k = (iter + r) % 20;
        switch (iter % 5) {
          case 0: req.query = "sig:fn" + std::to_string(k); break;
          case 1: req.query = "fields:S" + std::to_string(k); break;
          case 2: req.query = "imports:src/m" + std::to_string(k) + ".ts"; break;
          case 3: req.query = "callers:fn" + std::to_string(k); break;
          case 4: req.query = "find:fn"; break;
        }
        CoResult res = sym.execute(req, cancel);
        CHECK_EQ(res.error, ErrorCode::Ok);
        ++iter;
      }
    });
  }

  // 2 concurrent writers running full reindex() and incremental reindex_file()
  std::atomic<uint64_t> max_seen_gen{sym.snapshot_gen()};
  for (int w = 0; w < 2; ++w) {
    threads.emplace_back([&, w] {
      for (int i = 0; i < 25; ++i) {
        if ((i + w) % 2 == 0) {
          CHECK(sym.reindex());
        } else {
          CHECK(sym.reindex_file("src/m" + std::to_string(i % 20) + ".ts"));
        }
        const uint64_t g = sym.snapshot_gen();
        uint64_t prev = max_seen_gen.load(std::memory_order_acquire);
        while (g > prev && !max_seen_gen.compare_exchange_weak(prev, g)) {
        }
      }
    });
  }

  // Wait for writers, then stop readers
  threads[4].join();
  threads[5].join();
  stop.store(true, std::memory_order_release);
  for (int r = 0; r < 4; ++r) threads[r].join();
  CHECK(sym.snapshot_gen() >= 51u); // 1 initial + 50 serialized writer updates
}

TEST(sym_lookup_and_reindex_file_latency_under_1ms) {
  Fixture f("latency");
  // Synthetic corpus: 400 files, 20,000+ symbols, interfaces, imports, callers, tests.
  for (int i = 0; i < 400; ++i) {
    std::string src;
    if (i > 0) {
      src += "import { fn_" + std::to_string(i - 1) + "_0 } from \"./f" +
             std::to_string(i - 1) + "\";\n";
    }
    src += "export interface Model_" + std::to_string(i) +
           " { id: number; label: string; }\n";
    for (int j = 0; j < 50; ++j) {
      src += "export function fn_" + std::to_string(i) + "_" +
             std::to_string(j) + "(a: number): number { return ";
      if (i > 0 && j == 0) {
        src += "fn_" + std::to_string(i - 1) + "_0(a)";
      } else {
        src += "a";
      }
      src += "; }\n";
    }
    f.write("src/f" + std::to_string(i) + ".ts", src);
  }
  f.write("src/f250.test.ts",
          "import { test } from \"node:test\";\n"
          "test(\"bench test one\", () => {});\n"
          "test(\"bench test two\", () => {});\n");

  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  CancelFlag cancel{false};

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
  double max_query_us = 10000.0;
  double max_reindex_us = 15000.0;
#else
  double max_query_us = 1000.0;
  double max_reindex_us = 1000.0;
#endif
  if (const char* sc = std::getenv("RAD_TEST_CPU_BUDGET_SCALE"); sc && *sc) {
    const double mult = std::atof(sc);
    if (mult > 1.0) {
      max_query_us *= mult;
      max_reindex_us *= mult;
    }
  }
  const double kMaxQueryUs = max_query_us;
  const double kMaxReindexUs = max_reindex_us;

  auto bench = [&](const std::string& label, const std::string& query,
                   int iters) {
    CoRequest req;
    req.snapshot_gen = sym.snapshot_gen();
    req.query = query;
    for (int i = 0; i < 10; ++i) {
      CHECK_EQ(sym.execute(req, cancel).error, ErrorCode::Ok);
    }
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      CoResult r = sym.execute(req, cancel);
      CHECK_EQ(r.error, ErrorCode::Ok);
      CHECK(!r.payload.empty());
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double us =
        std::chrono::duration<double, std::micro>(elapsed).count() / iters;
    std::printf("  measured <sym> %-12s: %.3f us/query (%zu symbols)\n",
                label.c_str(), us, sym.snapshot()->total_symbols);
    CHECK(us < kMaxQueryUs);
  };

  bench("sig:", "sig:fn_250_25", 2000);
  bench("callers:", "callers:fn_249_0", 2000);
  bench("fields:", "fields:Model_250", 2000);
  bench("imports:", "imports:src/f250.ts", 2000);
  bench("tests:", "tests:f250.test", 500);

  // Benchmark incremental reindex_file() on the 400-file / 20,400-symbol repo.
  for (int i = 0; i < 5; ++i) CHECK(sym.reindex_file("src/f250.ts"));
  constexpr int kReindexIters = 100;
  const auto rstart = std::chrono::steady_clock::now();
  for (int i = 0; i < kReindexIters; ++i) {
    CHECK(sym.reindex_file("src/f250.ts"));
  }
  const auto relapsed = std::chrono::steady_clock::now() - rstart;
  const double reindex_us =
      std::chrono::duration<double, std::micro>(relapsed).count() / kReindexIters;
  std::printf("  measured <sym> reindex_file: %.3f us/update (400 files, %zu symbols)\n",
              reindex_us, sym.snapshot()->total_symbols);
  CHECK(reindex_us < kMaxReindexUs);
}

TEST(sym_g40_treesitter_multilang_sigs_and_inline_fenced_blocks) {
  // 1. Multi-language workspace indexing (Rust, Go, Java, Lua) via vendored tree-sitter
  Fixture f("g40_polyglot");
  f.write("src/lib.rs",
          "use std::collections::HashMap;\n"
          "pub struct Cache { size: usize }\n"
          "pub fn compute_hash(x: u64) -> u64 { x.wrapping_mul(31) }\n"
          "pub fn lookup(k: u64) -> u64 { compute_hash(k) }\n");
  f.write("cmd/main.go",
          "package main\n"
          "import \"fmt\"\n"
          "func Greet(name string) { fmt.Println(name) }\n");
  f.write("symbols.sig",
          "rust|custom_exact|pub fn custom_exact(a: u32) -> u32\n"
          "c|custom_var|int custom_var(const char *fmt, ...)\n");

  SymCoprocessor sym(f.root.string());
  CHECK(sym.reindex());
  CancelFlag cancel{false};

  CoRequest req;
  req.query = "sig:compute_hash";
  auto r_rs = sym.execute(req, cancel);
  CHECK_EQ(r_rs.error, ErrorCode::Ok);
  CHECK(r_rs.payload.find("compute_hash") != std::string::npos);
  CHECK(r_rs.payload.find("src/lib.rs") != std::string::npos);
  CHECK_EQ(r_rs.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  CHECK_EQ(r_rs.cos_severity, static_cast<uint32_t>(COS_SEVERITY_INFO));

  req.query = "callers:compute_hash";
  auto r_call = sym.execute(req, cancel);
  CHECK_EQ(r_call.error, ErrorCode::Ok);
  CHECK(r_call.payload.find("lookup() -> compute_hash()") != std::string::npos);

  req.query = "imports:src/lib.rs";
  auto r_imp = sym.execute(req, cancel);
  CHECK_EQ(r_imp.error, ErrorCode::Ok);
  CHECK(r_imp.payload.find("HashMap") != std::string::npos);

  req.query = "sig:Greet";
  auto r_go = sym.execute(req, cancel);
  CHECK_EQ(r_go.error, ErrorCode::Ok);
  CHECK(r_go.payload.find("cmd/main.go") != std::string::npos);

  // 2. Curated symbols.sig: exact vs variadic/overloaded WARN vs UNKNOWN
  req.query = "sig:custom_exact";
  auto r_exact = sym.execute(req, cancel);
  CHECK_EQ(r_exact.error, ErrorCode::Ok);
  CHECK(r_exact.payload.find("pub fn custom_exact") != std::string::npos);
  CHECK_EQ(r_exact.cos_severity, static_cast<uint32_t>(COS_SEVERITY_INFO));

  req.query = "sig:custom_var";
  auto r_var = sym.execute(req, cancel);
  CHECK_EQ(r_var.error, ErrorCode::Ok);
  CHECK_EQ(r_var.cos_severity, static_cast<uint32_t>(COS_SEVERITY_WARN));

  req.query = "sig:std::stoi"; // built-in overloaded
  auto r_ovl = sym.execute(req, cancel);
  CHECK_EQ(r_ovl.error, ErrorCode::Ok);
  CHECK_EQ(r_ovl.cos_severity, static_cast<uint32_t>(COS_SEVERITY_WARN));

  req.query = "sig:completely_nonexistent_api_xyz";
  auto r_unk = sym.execute(req, cancel);
  CHECK_EQ(r_unk.error, ErrorCode::Ok);
  CHECK_EQ(r_unk.cos_status, static_cast<uint32_t>(COS_STATUS_EMPTY));
  CHECK_EQ(r_unk.cos_code, static_cast<uint32_t>(COS_CODE_UNKNOWN));

  // 3. Zero-TTFT fenced code-block auto-indexing into workspace-less <sym> + PARTIAL cap
  const std::string prompt =
      "Please inspect this Rust file:\n"
      "```rust:src/engine.rs\n"
      "pub fn step_token(id: u32) -> u32 { helper(id) }\n"
      "fn helper(x: u32) -> u32 { x + 1 }\n"
      "```\n";
  InlineExtractResult ext;
  extract_fenced_blocks_into(prompt, ext);
  CHECK_EQ(ext.files.size(), 1u);
  CHECK(!ext.truncated);
  CHECK_EQ(ext.files[0].path, std::string("src/engine.rs"));
  CHECK_EQ(ext.files[0].lang, std::string("rust"));

  SymCoprocessor inline_sym(""); // no workspace root!
  CoRequest ireq;
  ireq.inline_files = ext.files;
  ireq.query = "sig step_token";
  auto r_in = inline_sym.execute(ireq, cancel);
  CHECK_EQ(r_in.error, ErrorCode::Ok);
  CHECK(r_in.payload.find("src/engine.rs") != std::string::npos);
  CHECK_EQ(r_in.cos_status, static_cast<uint32_t>(COS_STATUS_OK));

  // Truncation cap -> status="PARTIAL", severity="WARN"
  InlineExtractLimits tight;
  tight.max_files = 1;
  InlineExtractResult ext_cap;
  extract_fenced_blocks_into(
      "```py:a.py\ndef f(): return 1\n```\n```py:b.py\ndef g(): return 2\n```\n",
      ext_cap, tight);
  CHECK(ext_cap.truncated);
  CHECK_EQ(ext_cap.files.size(), 1u);

  CoRequest ireq_part;
  ireq_part.inline_files = ext_cap.files;
  ireq_part.inline_files_truncated = ext_cap.truncated;
  ireq_part.query = "sig:f";
  auto r_part = inline_sym.execute(ireq_part, cancel);
  CHECK_EQ(r_part.error, ErrorCode::Ok);
  CHECK_EQ(r_part.cos_status, static_cast<uint32_t>(COS_STATUS_PARTIAL));
  CHECK_EQ(r_part.cos_severity, static_cast<uint32_t>(COS_SEVERITY_WARN));
}
