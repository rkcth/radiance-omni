// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — unit tests for Co-Processor #6 (<kb>) offline real-time local knowledge index.
// SPDX-License-Identifier: Apache-2.0
#include "test_common.hpp"

#include <coproc/cos_bus_abi_v1.h>
#include <coproc/kb_coproc.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace coproc;

TEST(kb_exact_title_bm25_and_domain_filter) {
  KbCoprocessor kb;
  kb.load_docs({
      {"py#1", "Python dict insertion order", "python",
       "Since Python 3.7, built-in dict is guaranteed by the language specification to preserve insertion order."},
      {"posix#1", "posix_spawn_file_actions_adddup2", "linux",
       "int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t *file_actions, int fildes, int newfildes);"},
      {"chem#1", "Ethanol boiling point", "science",
       "Pure ethanol boils at 78.37 degrees Celsius (351.52 K) at standard atmospheric pressure (101.325 kPa)."},
      {"py#2", "Python asyncio.gather", "python",
       "Run awaitable objects in the aws sequence concurrently and return a list of aggregated results."},
  });
  CHECK_EQ(kb.doc_count(), size_t{4});
  CHECK(kb.permission() == PermissionClass::LocalReadOnlyIndex);

  CancelFlag cancel{false};
  auto ask = [&](const std::string& q) {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    return kb.execute(req, cancel);
  };

  // Exact title fast-path
  auto r1 = ask("posix_spawn_file_actions_adddup2");
  CHECK_EQ(r1.error, ErrorCode::Ok);
  CHECK(r1.payload.find("int fildes, int newfildes") != std::string::npos);

  // BM25 ranked search
  auto r2 = ask("what version python dict preserves insertion order");
  CHECK_EQ(r2.error, ErrorCode::Ok);
  CHECK(r2.payload.find("Python 3.7") != std::string::npos);

  // Domain filter
  auto r3 = ask("domain:science ethanol boiling");
  CHECK_EQ(r3.error, ErrorCode::Ok);
  CHECK(r3.payload.find("78.37") != std::string::npos);

  auto r4 = ask("domain:python ethanol boiling");
  CHECK_EQ(r4.error, ErrorCode::Ok);
  CHECK_EQ(r4.payload, std::string("NO_MATCH"));

  // Exact get by id
  auto r5 = ask("get chem#1");
  CHECK_EQ(r5.error, ErrorCode::Ok);
  CHECK(r5.payload.find("351.52 K") != std::string::npos);
}

TEST(kb_directory_reindex_jsonl_and_markdown_and_latency) {
  namespace fs = std::filesystem;
  fs::path dir = fs::temp_directory_path() / "rad_coproc_kb_test_dir";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  // Write a JSONL pack + Markdown doc
  {
    std::ofstream ofs(dir / "stdlib.jsonl");
    for (int i = 0; i < 1500; ++i) {
      ofs << "{\"id\":\"doc" << i << "\",\"title\":\"Entry " << i
          << "\",\"domain\":\"bench\",\"body\":\"Synthetic knowledge entry number "
          << i << " describing algorithm variant alpha_" << i << ".\"}\n";
    }
    ofs << "{\"id\":\"ep1\",\"title\":\"epoll EPOLLET edge triggered\",\"domain\":\"linux\","
           "\"body\":\"EPOLLET requests edge-triggered notification for the associated file descriptor.\"}\n";
  }
  {
    std::ofstream ofs(dir / "notes.md");
    ofs << "# Fermat Last Theorem\nAndrew Wiles completed the proof of Fermat's Last Theorem in 1994.\n";
  }

  KbConfig cfg;
  cfg.root_path = dir.string();
  KbCoprocessor kb(cfg);
  std::string err;
  CHECK(kb.reindex(&err));
  CHECK_EQ(kb.doc_count(), size_t{1502});

  CancelFlag cancel{false};
  CoRequest req;
  req.tag = "kb";
  req.query = "EPOLLET edge triggered notification";
  auto t0 = Clock::now();
  auto res = kb.execute(req, cancel);
  auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count();
  std::printf("  measured <kb> BM25 (1502 docs): %lld us\n", static_cast<long long>(us));
  CHECK_EQ(res.error, ErrorCode::Ok);
  CHECK(res.payload.find("edge-triggered notification") != std::string::npos);

  req.query = "title Fermat Last Theorem";
  auto md_res = kb.execute(req, cancel);
  CHECK_EQ(md_res.error, ErrorCode::Ok);
  CHECK(md_res.payload.find("Andrew Wiles") != std::string::npos);

  fs::remove_all(dir, ec);
}

TEST(kb_hyperlinks_overlay_pruning_and_disambiguation) {
  namespace fs = std::filesystem;
  fs::path dir = fs::temp_directory_path() / "rad_coproc_kb_links_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  // Two independent packs + one separate offline linker-pass overlay (*.links.jsonl)
  {
    std::ofstream ofs(dir / "history.jsonl");
    ofs << "{\"id\":\"hist:versailles\",\"title\":\"Treaty of Versailles\",\"domain\":\"history\","
           "\"aliases\":[\"Versailles Treaty\"],\"body\":\"Signed June 28, 1919 ending WWI.\","
           "\"links\":[{\"target\":\"hist:weimar\",\"rel\":\"see_also\"},\"unmounted:ghost_node\"]}\n";
    ofs << "{\"id\":\"hist:weimar\",\"title\":\"Weimar Republic\",\"domain\":\"history\","
           "\"body\":\"German republic from 1918 to 1933.\"}\n";
    ofs << "{\"id\":\"hist:mercury\",\"title\":\"Mercury\",\"domain\":\"history\","
           "\"body\":\"Roman god of commerce and travel.\"}\n";
  }
  {
    std::ofstream ofs(dir / "science.jsonl");
    ofs << "{\"id\":\"chem:mercury\",\"title\":\"Mercury\",\"domain\":\"chemistry\","
           "\"aliases\":[\"Hg\"],\"body\":\"Element Hg, atomic number 80, liquid metal at room temperature.\"}\n";
    ofs << "{\"id\":\"phys:c\",\"title\":\"Speed of light\",\"domain\":\"physics\","
           "\"body\":\"c = 299792458 m/s (exact).\"}\n";
  }
  {
    std::ofstream ofs(dir / "crosspack.links.jsonl");
    ofs << "{\"src\":\"hist:weimar\",\"dst\":\"hist:versailles\",\"rel\":\"prerequisite\"}\n";
    ofs << "{\"src\":\"chem:mercury\",\"dst\":\"phys:c\",\"rel\":\"see_also\"}\n";
    ofs << "{\"src\":\"chem:mercury\",\"dst\":\"missing:node\",\"rel\":\"see_also\"}\n";
  }

  KbConfig cfg;
  cfg.root_path = dir.string();
  KbCoprocessor kb(cfg);
  std::string err;
  CHECK(kb.reindex(&err));
  CHECK_EQ(kb.doc_count(), size_t{5});

  CancelFlag cancel{false};
  auto ask = [&](const std::string& q) {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    return kb.execute(req, cancel);
  };

  // Alias lookup resolves Treaty of Versailles, includes mounted Weimar link, PRUNES unmounted:ghost_node!
  auto r1 = ask("Versailles Treaty");
  CHECK_EQ(r1.error, ErrorCode::Ok);
  CHECK(r1.payload.find("Signed June 28, 1919") != std::string::npos);
  CHECK(r1.payload.find("LINKS: [related: hist:weimar \"Weimar Republic\"]") != std::string::npos);
  CHECK(r1.payload.find("ghost_node") == std::string::npos);

  // Clicking the hyperlink via `get hist:weimar` shows the typed link from crosspack.links.jsonl
  auto r2 = ask("get hist:weimar");
  CHECK_EQ(r2.error, ErrorCode::Ok);
  CHECK(r2.payload.find("1918 to 1933") != std::string::npos);
  CHECK(r2.payload.find("LINKS: [prerequisite: hist:versailles \"Treaty of Versailles\"]") != std::string::npos);

  // Ambiguous title `Mercury` returns explicit DISAMBIGUATE with both stable IDs
  auto r3 = ask("Mercury");
  CHECK_EQ(r3.error, ErrorCode::Ok);
  CHECK(r3.payload.find("DISAMBIGUATE") != std::string::npos);
  CHECK(r3.payload.find("hist:mercury") != std::string::npos);
  CHECK(r3.payload.find("chem:mercury") != std::string::npos);

  // Domain filter resolves ambiguity cleanly + shows cross-pack link to physics:c
  auto r4 = ask("domain:chemistry Mercury");
  CHECK_EQ(r4.error, ErrorCode::Ok);
  CHECK(r4.payload.find("atomic number 80") != std::string::npos);
  CHECK(r4.payload.find("LINKS: [related: phys:c \"Speed of light\"]") != std::string::npos);
  CHECK(r4.payload.find("missing:node") == std::string::npos);

  // On-demand `links` command returns both outgoing edges and reverse backlinks
  auto r5 = ask("links hist:versailles");
  CHECK_EQ(r5.error, ErrorCode::Ok);
  CHECK(r5.payload.find("Out:") != std::string::npos);
  CHECK(r5.payload.find("In:") != std::string::npos);
  CHECK(r5.payload.find("hist:weimar") != std::string::npos);

  fs::remove_all(dir, ec);
}

TEST(kb_multilingual_utf8_diacritics_lang_filter_and_crosslang_links) {
  namespace fs = std::filesystem;
  fs::path dir = fs::temp_directory_path() / "rad_coproc_kb_multilang_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir / "en", ec);
  fs::create_directories(dir / "de", ec);

  {
    std::ofstream ofs(dir / "en" / "history.jsonl");
    ofs << "{\"id\":\"en:hist:westphalia\",\"title\":\"Peace of Westphalia\",\"domain\":\"history\","
           "\"body\":\"Signed October 24, 1648 in Munster and Osnabruck ending the Thirty Years War.\"}\n";
  }
  {
    std::ofstream ofs(dir / "de" / "history.jsonl");
    ofs << "{\"id\":\"de:hist:westfalen\",\"title\":\"Westfälischer Friede\",\"domain\":\"history\","
           "\"aliases\":[\"Frieden von Münster und Osnabrück\"],"
           "\"body\":\"Am 24. Oktober 1648 in Münster und Osnabrück geschlossener Friedensvertrag, der den Dreißigjährigen Krieg beendete.\"}\n";
    ofs << "{\"id\":\"de:phys:waerme\",\"title\":\"Wärmelehre\",\"domain\":\"physics\","
           "\"body\":\"Die Thermodynamik (Wärmelehre) beschreibt Energie, Entropie und Größe von Zustandsänderungen.\"}\n";
  }
  {
    std::ofstream ofs(dir / "crosslang.links.jsonl");
    ofs << "{\"src\":\"de:hist:westfalen\",\"dst\":\"en:hist:westphalia\",\"rel\":\"same_as\"}\n";
    ofs << "{\"src\":\"en:hist:westphalia\",\"dst\":\"de:hist:westfalen\",\"rel\":\"same_as\"}\n";
  }

  KbConfig cfg;
  cfg.root_path = dir.string();
  KbCoprocessor kb(cfg);
  std::string err;
  CHECK(kb.reindex(&err));
  CHECK_EQ(kb.doc_count(), size_t{3});

  CancelFlag cancel{false};
  auto ask = [&](const std::string& q) {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    return kb.execute(req, cancel);
  };

  // UTF-8 exact title with umlaut + cross-language `same_as` link!
  auto r1 = ask("Westfälischer Friede");
  CHECK_EQ(r1.error, ErrorCode::Ok);
  CHECK(r1.payload.find("24. Oktober 1648") != std::string::npos);
  CHECK(r1.payload.find("LINKS: [same_as: en:hist:westphalia \"Peace of Westphalia\"]") != std::string::npos);

  // ASCII-folded query finds German umlaut & ß words cleanly (`Warmelehre`, `Munster`, `Grosse`)
  auto r2 = ask("lang:de Munster Osnabruck Dreissigjahrigen");
  CHECK_EQ(r2.error, ErrorCode::Ok);
  CHECK(r2.payload.find("de:hist:westfalen") != std::string::npos);

  auto r3 = ask("lang:de Warmelehre Grosse");
  CHECK_EQ(r3.error, ErrorCode::Ok);
  CHECK(r3.payload.find("de:phys:waerme") != std::string::npos);

  // Language filter cleanly excludes German doc when querying `lang:en`
  auto r4 = ask("lang:en Wärmelehre");
  CHECK_EQ(r4.error, ErrorCode::Ok);
  CHECK_EQ(r4.payload, std::string("NO_MATCH"));

  // Morphological stemming: inflected English query ("ending treaties") matches "ended" / "treaty"
  auto r5 = ask("lang:en treaties ending");
  CHECK_EQ(r5.error, ErrorCode::Ok);
  CHECK(r5.payload.find("en:hist:westphalia") != std::string::npos);

  fs::remove_all(dir, ec);
}

TEST(kb_idf_coverage_rejects_unrelated_single_word_hits) {
  KbCoprocessor kb;
  kb.load_docs({
      {"bio#1", "Circulatory System Architecture", "science",
       "The vertebrate circulatory system architecture transports blood through arteries and veins."},
      {"hist#1", "The Late Bronze Age World", "history",
       "During the Late Bronze Age, Egypt and the Hittites traded tin and copper across the Mediterranean."},
      {"math#1", "Corollaries of the Mean Value Theorem", "math",
       "The Mean Value Theorem implies several corollaries for monotonic differentiable functions."},
      {"py#1", "python functools", "python",
       "The functools module provides lru_cache memoization and higher-order callable helpers."},
  });
  CancelFlag cancel{false};
  auto ask = [&](const std::string& q) {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    return kb.execute(req, cancel);
  };

  // Unrelated multi-word queries sharing only one generic word must return NO_MATCH
  CHECK_EQ(ask("Romanesque vs Gothic cathedral architecture").payload, std::string("NO_MATCH"));
  CHECK_EQ(ask("acoustic guitar strings phosphor bronze brightness").payload, std::string("NO_MATCH"));
  CHECK_EQ(ask("CAP theorem distributed systems").payload, std::string("NO_MATCH"));

  // Legitimate multi-word query with strong coverage still matches cleanly
  auto ok = ask("python functools lru_cache memoization");
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.find("py#1") != std::string::npos);
}

TEST(kb_pack_prefix_filter_and_project_stack_boost) {
  namespace fs = std::filesystem;
  fs::path dir = fs::temp_directory_path() / "rad_coproc_kb_stack_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  {
    std::ofstream ofs(dir / "rust.jsonl");
    ofs << "{\"id\":\"rust:E0382\",\"title\":\"Rust E0382 borrow of moved value\",\"domain\":\"code\","
           "\"pack\":\"rust_compiler\",\"tags\":[\"rust\",\"borrow\"],"
           "\"body\":\"Error E0382 occurs when using a moved value in Rust ownership checking.\"}\n";
    ofs << "{\"id\":\"rust:pool\",\"title\":\"Connection pool tuning\",\"domain\":\"code\","
           "\"pack\":\"rust_sqlx\",\"tags\":[\"rust\",\"sqlx\"],"
           "\"body\":\"Configure connection pool max_connections and idle timeout for async database queries.\"}\n";
  }
  {
    std::ofstream ofs(dir / "python_fastapi.jsonl");
    ofs << "{\"id\":\"py:pool\",\"title\":\"Connection pool tuning\",\"domain\":\"code\","
           "\"pack\":\"python_fastapi\",\"tags\":[\"python\",\"fastapi\",\"postgres\"],"
           "\"body\":\"Configure connection pool max_connections and idle timeout for async database queries.\"}\n";
    ofs << "{\"id\":\"py:E0382\",\"title\":\"Custom E0382 code\",\"domain\":\"code\","
           "\"pack\":\"python_misc\",\"tags\":[\"python\"],"
           "\"body\":\"Unrelated python error code E0382 placeholder entry.\"}\n";
  }
  {
    std::ofstream ofs(dir / "science.jsonl");
    ofs << "{\"id\":\"chem:argon\",\"title\":\"Argon noble gas\",\"domain\":\"science\","
           "\"pack\":\"chemistry\",\"tags\":[\"chemistry\"],"
           "\"body\":\"Argon is atomic number 18, a colorless inert noble gas.\"}\n";
  }

  KbConfig cfg;
  cfg.root_path = dir.string();
  KbCoprocessor kb(cfg);
  std::string err;
  CHECK(kb.reindex(&err));
  CHECK_EQ(kb.doc_count(), size_t{5});

  CancelFlag cancel{false};
  auto ask = [&](const std::string& q, const std::string& tenant = "") {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    req.tenant = tenant;
    return kb.execute(req, cancel);
  };

  // 1. Explicit `pack:<prefix>` filter isolates rust pack cleanly
  auto r_pack = ask("pack:rust E0382");
  CHECK_EQ(r_pack.error, ErrorCode::Ok);
  CHECK(r_pack.payload.find("rust:E0382") != std::string::npos);
  CHECK(r_pack.payload.find("py:E0382") == std::string::npos);

  // 2. X-Radiance-Project comma-separated stack boosts python/fastapi/postgres doc to #1!
  auto r_py = ask("top:1 connection pool max_connections async database queries",
                  "python,fastapi,postgres");
  CHECK_EQ(r_py.error, ErrorCode::Ok);
  CHECK(r_py.payload.find("py:pool") != std::string::npos);

  // 3. Switching X-Radiance-Project to rust (including API-key `k_<hex>:<project>` prefix) boosts rust:pool to #1!
  auto r_rs = ask("top:1 connection pool max_connections async database queries",
                  "k_0123456789abcdef:rust,sqlx");
  CHECK_EQ(r_rs.error, ErrorCode::Ok);
  CHECK(r_rs.payload.find("rust:pool") != std::string::npos);

  // 4. Project stack NEVER hides exact title/alias hits from other packs!
  auto r_exact = ask("Argon noble gas", "python,fastapi,postgres");
  CHECK_EQ(r_exact.error, ErrorCode::Ok);
  CHECK(r_exact.payload.find("atomic number 18") != std::string::npos);

  // 5. Ambiguous exact title keeps BOTH packs visible in DISAMBIGUATE, ordering stack match first
  auto r_dis = ask("Connection pool tuning", "python,fastapi");
  CHECK_EQ(r_dis.error, ErrorCode::Ok);
  CHECK(r_dis.payload.find("DISAMBIGUATE") != std::string::npos);
  size_t pos_py = r_dis.payload.find("py:pool");
  size_t pos_rs = r_dis.payload.find("rust:pool");
  CHECK(pos_py != std::string::npos);
  CHECK(pos_rs != std::string::npos);
  CHECK(pos_py < pos_rs);

  fs::remove_all(dir, ec);
}

TEST(kb_v2_identifier_exact_zero_collisions_and_pack_version_scoping) {
  KbCoprocessor kb;
  kb.load_docs({
      {"pyapi:sqlite3.Connection.load_extension",
       "sqlite3.Connection.load_extension",
       "sqlite",
       "Connection.load_extension(self, name, entrypoint=None) loads a SQLite extension module after enable_load_extension(True).",
       {}, {}, "en", 0, "sqlite", {"sqlite", "python"}, "3.46.0"},
      {"p1:ai:pytorch26-torch-load",
       "PyTorch 2.6 torch.load weights_only=True",
       "pytorch",
       "PyTorch torch.load() defaults to weights_only=True in 2.6; load checkpoints safely with torch.load(path, weights_only=True) and load state_dict.",
       {}, {}, "en", 0, "pytorch", {"pytorch", "python"}, "2.6.0"},
      {"rust:tokio-select-185",
       "Rust Tokio tokio::select! cancellation safety",
       "rust",
       "In Rust 1.85, tokio::select! polls multiple futures concurrently; rust::sync and std::pin::pin! avoid partial-read pitfalls.",
       {}, {}, "en", 0, "rust", {"rust", "tokio"}, "1.85.1"},
      {"rust:tokio-select-175",
       "Rust 1.75 legacy tokio::select notes",
       "rust",
       "Legacy Rust 1.75 notes for tokio::select macro usage.",
       {}, {}, "en", 0, "rust", {"rust", "tokio"}, "1.75.0"},
      {"cpp:std-expected",
       "C++23 std::expected and ptr->value",
       "cpp",
       "Use std::expected<T, E> monadic and_then/or_else and inspect ptr->value safely without exceptions.",
       {}, {}, "en", 0, "cpp", {"cpp23"}, "23"},
      {"gpu:hip-memcpy-async",
       "ROCm HIP hipMemcpyAsync and hip::launch",
       "hip",
       "Call hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream) with pinned memory; hip::stream_guard manages stream scope.",
       {}, {}, "en", 0, "hip", {"rocm", "hip"}, "6.3.0"},
      {"node:fs-promises",
       "Node.js fs/promises readFile",
       "node",
       "Import { readFile } from 'node:fs/promises' for async file reads.",
       {}, {}, "en", 0, "node", {"node"}, "22.0"},
      {"sql:select-generic",
       "SQL SELECT clause basics",
       "sql",
       "Standard SQL SELECT retrieves rows from tables.",
       {}, {}, "en", 0, "sql", {"sql"}, "2023"},
  });

  CancelFlag cancel{false};
  auto ask = [&](const std::string& q) {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    return kb.execute(req, cancel);
  };

  // 1. ZERO lexical collision: `sqlite load_extension` MUST rank sqlite #1 and NEVER pytorch torch.load!
  auto r_sql = ask("top:1 sqlite load_extension");
  CHECK_EQ(r_sql.error, ErrorCode::Ok);
  CHECK(r_sql.payload.find("pyapi:sqlite3.Connection.load_extension") != std::string::npos);
  CHECK(r_sql.payload.find("pytorch") == std::string::npos);

  // Reverse direction: `pytorch torch.load` MUST rank pytorch #1!
  auto r_pt = ask("top:1 pytorch torch.load");
  CHECK_EQ(r_pt.error, ErrorCode::Ok);
  CHECK(r_pt.payload.find("p1:ai:pytorch26-torch-load") != std::string::npos);
  CHECK(r_pt.payload.find("sqlite3") == std::string::npos);

  // 2. Exact `::`, `->`, `/`, CamelCase, and trailing namespace prefix queries (`rust::`, `hip::`).
  auto r_tokio = ask("top:1 tokio::select");
  CHECK_EQ(r_tokio.error, ErrorCode::Ok);
  CHECK(r_tokio.payload.find("rust:tokio-select") != std::string::npos);
  CHECK(r_tokio.payload.find("sql:select-generic") == std::string::npos);

  auto r_rust_ns = ask("top:1 rust::");
  CHECK_EQ(r_rust_ns.error, ErrorCode::Ok);
  CHECK(r_rust_ns.payload.find("rust:tokio-select-185") != std::string::npos);

  auto r_hip_ns = ask("top:1 hip::");
  CHECK_EQ(r_hip_ns.error, ErrorCode::Ok);
  CHECK(r_hip_ns.payload.find("gpu:hip-memcpy-async") != std::string::npos);

  auto r_hip_camel = ask("top:1 hipMemcpyAsync");
  CHECK_EQ(r_hip_camel.error, ErrorCode::Ok);
  CHECK(r_hip_camel.payload.find("gpu:hip-memcpy-async") != std::string::npos);

  auto r_cpp = ask("top:1 std::expected ptr->value");
  CHECK_EQ(r_cpp.error, ErrorCode::Ok);
  CHECK(r_cpp.payload.find("cpp:std-expected") != std::string::npos);

  auto r_slash = ask("top:1 fs/promises");
  CHECK_EQ(r_slash.error, ErrorCode::Ok);
  CHECK(r_slash.payload.find("node:fs-promises") != std::string::npos);

  // 3. Pack-scoped queries `search pack:<id>[@ver] <query>` with zero cross-domain pollution!
  auto r_pver = ask("search pack:rust@1.85 tokio::select");
  CHECK_EQ(r_pver.error, ErrorCode::Ok);
  CHECK(r_pver.payload.find("rust:tokio-select-185") != std::string::npos);
  CHECK(r_pver.payload.find("rust:tokio-select-175") == std::string::npos);
  CHECK(r_pver.has_cos_meta);
  CHECK_EQ(r_pver.cos_pack, std::string("rust@1.85"));

  auto r_pempty = ask("search pack:sqlite torch.load");
  CHECK_EQ(r_pempty.error, ErrorCode::Ok);
  CHECK_EQ(r_pempty.payload, std::string("NO_MATCH"));
  CHECK(r_pempty.has_cos_meta);
  CHECK_EQ(r_pempty.cos_status, static_cast<uint32_t>(COS_STATUS_EMPTY));

  auto r_ver_miss = ask("search pack:rust@2.0 tokio::select");
  CHECK_EQ(r_ver_miss.error, ErrorCode::Ok);
  CHECK_EQ(r_ver_miss.payload, std::string("NO_MATCH"));
  CHECK_EQ(r_ver_miss.cos_status, static_cast<uint32_t>(COS_STATUS_EMPTY));
}

TEST(kb_v2_section_slicing_typed_links_and_skill_primer) {
  namespace fs = std::filesystem;
  fs::path root = fs::temp_directory_path() / "rad_coproc_kb_v2_skill_test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "kb", ec);
  fs::create_directories(root / "skillpacks" / "sqlite", ec);
  fs::create_directories(root / "skillpacks" / "rust", ec);

  {
    std::ofstream ofs(root / "skillpacks" / "sqlite" / "primer.md");
    ofs << "# SQLite Skill Primer\nAlways enable WAL mode and call enable_load_extension(True) before load_extension().\n";
  }
  {
    std::ofstream ofs(root / "skillpacks" / "rust" / "primer.md");
    ofs << "# Rust Skill Primer\nPrefer borrowing over cloning; check tokio::select! cancellation safety.\n";
  }
  {
    std::ofstream ofs(root / "kb" / "guides.jsonl");
    ofs << "{\"id\":\"rust:async-guide\",\"title\":\"Rust Async Guide\",\"domain\":\"rust\",\"pack\":\"rust@1.85\","
           "\"body\":\"Intro text.\\n\\n## Cancellation Safety\\nUse tokio::pin! for stateful futures.\\n\\n### Stream Pitfall\\nDo not drop partially read buffers.\\n\\n## Error Handling\\nReturn Result<T, E> with ? operator.\","
           "\"links\":[{\"target\":\"rust:pin\",\"rel\":\"requires\"},{\"target\":\"rust:mutex-pitfall\",\"rel\":\"pitfall\"},{\"target\":\"rust:msrv-185\",\"rel\":\"compat\"},\"rust:notes\"]}\n";
    ofs << "{\"id\":\"rust:pin\",\"title\":\"Pinning and Unpin\",\"domain\":\"rust\",\"pack\":\"rust@1.85\",\"body\":\"Pin<P> guarantees stable memory address.\"}\n";
    ofs << "{\"id\":\"rust:mutex-pitfall\",\"title\":\"MutexGuard Across Await\",\"domain\":\"rust\",\"pack\":\"rust@1.85\",\"body\":\"Never hold std::sync::MutexGuard across .await.\"}\n";
    ofs << "{\"id\":\"rust:msrv-185\",\"title\":\"Rust 1.85 Compatibility\",\"domain\":\"rust\",\"pack\":\"rust@1.85\",\"body\":\"Rust 2024 edition MSRV 1.85.\"}\n";
    ofs << "{\"id\":\"rust:notes\",\"title\":\"Async General Notes\",\"domain\":\"rust\",\"pack\":\"rust@1.85\",\"body\":\"General async notes.\"}\n";
  }

  KbConfig cfg;
  cfg.root_path = (root / "kb").string();
  // Deliberately leave cfg.skillpacks_dir empty to verify sibling `skillpacks/` auto-discovery!
  KbCoprocessor kb(cfg);
  std::string err;
  CHECK(kb.reindex(&err));

  CancelFlag cancel{false};
  auto ask = [&](const std::string& q) {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    return kb.execute(req, cancel);
  };

  // 1. Frozen inline typed link previews on `get`: requires | pitfall | compat | related fallback.
  auto r_get = ask("get rust:async-guide");
  CHECK_EQ(r_get.error, ErrorCode::Ok);
  CHECK(r_get.payload.find("LINKS: [requires: rust:pin \"Pinning and Unpin\"]") != std::string::npos);
  CHECK(r_get.payload.find("| [pitfall: rust:mutex-pitfall \"MutexGuard Across Await\"]") != std::string::npos);
  CHECK(r_get.payload.find("| [compat: rust:msrv-185 \"Rust 1.85 Compatibility\"]") != std::string::npos);
  CHECK(r_get.payload.find("| [related: rust:notes \"Async General Notes\"]") != std::string::npos);

  // 2. Section slicing `get <id>#<section>` matches `##` and `###` slugs, omits sibling sections, keeps LINKS.
  auto r_sec1 = ask("get rust:async-guide#cancellation-safety");
  CHECK_EQ(r_sec1.error, ErrorCode::Ok);
  CHECK_EQ(r_sec1.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  CHECK(r_sec1.payload.find("Use tokio::pin! for stateful futures.") != std::string::npos);
  CHECK(r_sec1.payload.find("Stream Pitfall") != std::string::npos); // nested ### stays inside ##
  CHECK(r_sec1.payload.find("Return Result<T, E>") == std::string::npos); // sibling ## excluded!
  CHECK(r_sec1.payload.find("LINKS: [requires: rust:pin") != std::string::npos);

  auto r_sec2 = ask("get rust:async-guide#error_handling");
  CHECK_EQ(r_sec2.error, ErrorCode::Ok);
  CHECK(r_sec2.payload.find("Return Result<T, E>") != std::string::npos);
  CHECK(r_sec2.payload.find("Use tokio::pin!") == std::string::npos);

  // Missing section -> PARTIAL / UNKNOWN fallback listing available sections.
  auto r_sec_miss = ask("get rust:async-guide#nonexistent-section");
  CHECK_EQ(r_sec_miss.error, ErrorCode::Ok);
  CHECK_EQ(r_sec_miss.cos_status, static_cast<uint32_t>(COS_STATUS_PARTIAL));
  CHECK_EQ(r_sec_miss.cos_code, static_cast<uint32_t>(COS_CODE_UNKNOWN));
  CHECK(r_sec_miss.payload.find("SECTION_NOT_FOUND") != std::string::npos);
  CHECK(r_sec_miss.payload.find("#cancellation-safety") != std::string::npos);
  CHECK(r_sec_miss.payload.find("#error-handling") != std::string::npos);

  // 3. Single-source-of-truth `<kb>skill <domain>` + strict path-traversal rejection!
  auto r_sk_sql = ask("skill sqlite");
  CHECK_EQ(r_sk_sql.error, ErrorCode::Ok);
  CHECK_EQ(r_sk_sql.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  CHECK(r_sk_sql.payload.find("enable_load_extension(True)") != std::string::npos);

  auto r_sk_rs = ask("skill rust");
  CHECK_EQ(r_sk_rs.error, ErrorCode::Ok);
  CHECK(r_sk_rs.payload.find("tokio::select! cancellation safety") != std::string::npos);

  auto r_sk_miss = ask("skill nonexistent_pack");
  CHECK_EQ(r_sk_miss.error, ErrorCode::Ok);
  CHECK_EQ(r_sk_miss.cos_status, static_cast<uint32_t>(COS_STATUS_EMPTY));
  CHECK(r_sk_miss.payload.find("NOT_FOUND") != std::string::npos);

  // Path traversal attempts MUST fail closed with InvalidQuery!
  CHECK_EQ(ask("skill ../etc/passwd").error, ErrorCode::InvalidQuery);
  CHECK_EQ(ask("skill ../../etc/shadow").error, ErrorCode::InvalidQuery);
  CHECK_EQ(ask("skill sqlite/primer.md").error, ErrorCode::InvalidQuery);
  CHECK_EQ(ask("skill .hidden").error, ErrorCode::InvalidQuery);
  CHECK_EQ(ask("skill ").error, ErrorCode::InvalidQuery);

  fs::remove_all(root, ec);
}

TEST(kb_g33c_compact_search_and_clean_get_preserve_links) {
  KbCoprocessor kb;
  std::string long_body =
      "fn tokio_select_demo(rx: &mut Receiver<u64>) -> Result<u64, Error>\n"
      "Detailed reference line 1 covering cancellation safety and pinned futures.\n";
  for (int i = 0; i < 40; ++i) {
    long_body += "Extra paragraph " + std::to_string(i) +
                 " describing runtime polling invariants and buffer ownership.\n";
  }
  kb.load_docs({
      {"rust:demo-1", "Tokio Select Demo 1", "rust", long_body, {},
       {{"rust:demo-2", "requires"}}, "en", 0, "rust", {"rust", "tokio"}, "1.85"},
      {"rust:demo-2", "Tokio Select Demo 2", "rust", long_body, {}, {}, "en", 0, "rust", {"rust"}, "1.85"},
      {"rust:demo-3", "Tokio Select Demo 3", "rust", long_body, {}, {}, "en", 0, "rust", {"rust"}, "1.85"},
      {"rust:demo-4", "Tokio Select Demo 4", "rust", long_body, {}, {}, "en", 0, "rust", {"rust"}, "1.85"},
  });
  CancelFlag cancel{false};
  auto ask = [&](const std::string& q) {
    CoRequest req;
    req.tag = "kb";
    req.query = q;
    return kb.execute(req, cancel);
  };

  // Default search returns compact top:3 with widened 1200B lead excerpt (< 2200 bytes total),
  // preserving hop-1 facts, signature, and LINKS on hit #0!
  auto r_s = ask("search tokio_select_demo cancellation safety");
  CHECK_EQ(r_s.error, ErrorCode::Ok);
  CHECK(r_s.payload.size() > 1000u);
  CHECK(r_s.payload.size() < 2200u);
  CHECK(r_s.payload.find("fn tokio_select_demo(rx: &mut Receiver<u64>)") != std::string::npos);
  CHECK(r_s.payload.find("LINKS: [requires: rust:demo-2 \"Tokio Select Demo 2\"]") != std::string::npos);

  // `get` returns up to 4096B (zero-truncation across full corpus) preserving full signature and LINKS!
  auto r_g = ask("get rust:demo-1");
  CHECK_EQ(r_g.error, ErrorCode::Ok);
  CHECK(r_g.payload.size() > r_s.payload.size());
  CHECK(r_g.payload.size() <= 4096u);
  CHECK(r_g.payload.find("fn tokio_select_demo(rx: &mut Receiver<u64>)") != std::string::npos);
  CHECK(r_g.payload.find("LINKS: [requires: rust:demo-2 \"Tokio Select Demo 2\"]") != std::string::npos);
}

TEST(kb_g43_manifest_prefix_expansion_and_mounted_primer) {
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "rad_kb_g43_skillpacks_test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "ts-react", ec);
  fs::create_directories(root / "code-review", ec);
  {
    std::ofstream mf(root / "ts-react" / "manifest.json", std::ios::binary);
    mf << R"({"abi_version":"1.0","id":"ts-react","semver":"1.2.3","content_hash":"aabbccdd11223344","kb_doc_prefixes":["ts:","react:19:","node:"]})";
    std::ofstream pr(root / "ts-react" / "primer.md", std::ios::binary);
    pr << "# TypeScript & React 19 Primer\nUse AbortSignal.any and React 19 ref cleanup.\n";
  }
  {
    std::ofstream mf(root / "code-review" / "manifest.json", std::ios::binary);
    mf << R"({"abi_version":"1.0","id":"code-review","semver":"1.0.0","content_hash":"deadbeef55667788","kb_doc_prefixes":["p1:sec:","err:rust:"]})";
    std::ofstream pr(root / "code-review" / "primer.md", std::ios::binary);
    pr << "# Code Review Primer\nCheck integer overflow and clean-diff abstention.\n";
  }

  KbConfig cfg;
  cfg.skillpacks_dir = root.string();
  KbCoprocessor kb(cfg);
  kb.load_docs({
      {"ts:5.8:using-disposal", "TS Explicit Resource Disposal", "typescript",
       "TypeScript using keyword calls Symbol.dispose on scope exit.", {}, {}, "en", 0, "p0_ts", {}, "5.8"},
      {"react:19:ref-cleanup", "React 19 Ref Cleanup", "react",
       "React 19 ref callbacks can return a cleanup function.", {}, {}, "en", 0, "p0_react", {}, "19"},
      {"p1:sec:timing-safe", "Constant-Time Comparison", "security",
       "Use crypto.timingSafeEqual to prevent timing side channels.", {}, {}, "en", 0, "p1_sec", {}, "1.0"},
      {"culinary:pie", "Pie Crust Ratio", "culinary",
       "3 flour : 2 fat : 1 water for flaky pastry.", {}, {}, "en", 0, "culinary", {}, "1.0"},
  });

  CancelFlag cancel{false};
  // G42-BUG-4: Bare `ts-react` in req.skillpacks expands manifest kb_doc_prefixes (`ts:`, `react:19:`, `node:`)!
  {
    CoRequest req;
    req.tag = "kb";
    req.query = "search Symbol.dispose using";
    req.skillpacks = {"ts-react"};
    auto r = kb.execute(req, cancel);
    CHECK_EQ(r.error, ErrorCode::Ok);
    CHECK_EQ(r.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    CHECK(r.payload.find("ts:5.8:using-disposal") != std::string::npos);

    // Out-of-pack culinary query is strictly excluded when only `ts-react` is mounted!
    CoRequest req_oos;
    req_oos.tag = "kb";
    req_oos.query = "search flaky pastry pie crust";
    req_oos.skillpacks = {"ts-react"};
    auto r_oos = kb.execute(req_oos, cancel);
    CHECK_EQ(r_oos.error, ErrorCode::Ok);
    CHECK_EQ(r_oos.cos_status, static_cast<uint32_t>(COS_STATUS_EMPTY));
  }

  // Explicit `pack:code-review` filter also expands manifest kb_doc_prefixes!
  {
    CoRequest req;
    req.tag = "kb";
    req.query = "search pack:code-review timingSafeEqual";
    auto r = kb.execute(req, cancel);
    CHECK_EQ(r.error, ErrorCode::Ok);
    CHECK_EQ(r.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    CHECK(r.payload.find("p1:sec:timing-safe") != std::string::npos);
  }

  // Option (ii): Unmounted returns literally 0 bytes!
  CHECK(kb.format_mounted_primer({}).empty());

  // Option (ii): Mounted returns deterministic [MOUNTED SKILLPACK: ...] + primer + [KB TOC: ...] <= 1400B/pack.
  const std::string p1 = kb.format_mounted_primer({"ts-react"});
  CHECK(!p1.empty());
  CHECK(p1.size() <= 1400u);
  CHECK(p1.find("[MOUNTED SKILLPACK: ts-react@1.2.3]") == 0u);
  CHECK(p1.find("AbortSignal.any") != std::string::npos);
  CHECK(p1.find("[KB TOC: ") != std::string::npos);
  CHECK(p1.find("ts:5.8:using-disposal") != std::string::npos);
  CHECK(p1.find("react:19:ref-cleanup") != std::string::npos);
  CHECK(p1.find("culinary:pie") == std::string::npos);

  // KV prefix-cache order invariance: {ts-react, code-review} == {code-review, ts-react}!
  const std::string m_ab = kb.format_mounted_primer({"ts-react", "code-review"});
  const std::string m_ba = kb.format_mounted_primer({"code-review", "ts-react"});
  CHECK(!m_ab.empty());
  CHECK_EQ(m_ab, m_ba);
  CHECK(m_ab.size() <= 2800u);

  // Path traversal attempts MUST be rejected (return literally 0 bytes)!
  CHECK(kb.format_mounted_primer({"../etc/passwd"}).empty());
  CHECK(kb.format_mounted_primer({"../../etc/shadow"}).empty());
  CHECK(kb.format_mounted_primer({"ts-react/primer.md"}).empty());
  CHECK(kb.format_mounted_primer({".."}).empty());

  fs::remove_all(root, ec);
}

TEST(kb_bundle_enable_disable_and_region_filters) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path root = fs::temp_directory_path() / "coproc_kb_bundle_filter_test";
  fs::remove_all(root, ec);
  fs::create_directories(root / "coproc_kb" / "en");
  fs::create_directories(root / "skillpacks" / "culinary");
  fs::create_directories(root / "skillpacks" / "medicine-pathology-pharmacology-imaging-primary");
  fs::create_directories(root / "skillpacks" / "rust");

  {
    std::ofstream(root / "skillpacks" / "culinary" / "manifest.json")
        << R"({"id":"culinary","semver":"1.0.0","bundle":"world_ref","kb_doc_prefixes":["culinary:"]})";
    std::ofstream(root / "skillpacks" / "culinary" / "primer.md") << "Culinary primer.\n";
    std::ofstream(root / "skillpacks" / "medicine-pathology-pharmacology-imaging-primary" / "manifest.json")
        << R"({"id":"medicine-pathology-pharmacology-imaging-primary","semver":"1.0.0","bundle":"science_med","kb_doc_prefixes":["pharmtox:"]})";
    std::ofstream(root / "skillpacks" / "medicine-pathology-pharmacology-imaging-primary" / "primer.md")
        << "Medicine primer.\n";
    std::ofstream(root / "skillpacks" / "rust" / "manifest.json")
        << R"({"id":"rust","semver":"1.0.0","bundle":"code","kb_doc_prefixes":["rustref:"]})";
    std::ofstream(root / "skillpacks" / "rust" / "primer.md") << "Rust primer.\n";
  }

  {
    std::ofstream(root / "coproc_kb" / "en" / "code.jsonl")
        << R"({"id":"rustref:ownership","title":"Rust Ownership","pack":"p1a_languages_stdlibs_primary","domain":"rust","bundle":"code","lang":"en","region":"global","body":"Ownership and borrowing rules in Rust."})" << "\n";
    std::ofstream(root / "coproc_kb" / "en" / "science_med.jsonl")
        << R"({"id":"pharmtox:half_life","title":"Drug Half Life","pack":"s2b_medicine_pathology_pharmacology_imaging","domain":"s2b_medicine_pathology_pharmacology_imaging","bundle":"science_med","lang":"en","region":"global","body":"Pharmacokinetic elimination half-life."})" << "\n"
        << R"({"id":"pdgpart:boson","title":"Higgs Boson","pack":"s1a_physics_advanced_condensed_nuclear_plasma","domain":"s1a_physics_advanced_condensed_nuclear_plasma","bundle":"science_med","lang":"en","region":"global","body":"Scalar boson mass 125 GeV."})" << "\n";
    std::ofstream(root / "coproc_kb" / "en" / "world_ref.jsonl")
        << R"({"id":"culinary:pie","title":"Pie Crust","pack":"culinary","domain":"culinary","bundle":"world_ref","lang":"en","region":"global","body":"Flaky butter pie crust ratio."})" << "\n"
        << R"({"id":"hist:code_of_hammurabi","title":"Code of Hammurabi","pack":"history_world","domain":"history","bundle":"world_ref","lang":"en","region":"global","body":"Ancient Babylonian legal code."})" << "\n"
        << R"({"id":"publaw:hipaa:160","title":"HIPAA Definitions","pack":"p7b_gov_law_blockchain_education_primary","domain":"p7b_gov_law_blockchain_education_primary","bundle":"world_ref","lang":"en","region":"US","body":"US healthcare privacy definitions."})" << "\n"
        << R"({"id":"finstd:gdpr:art6","title":"GDPR Article 6","pack":"p3b_business_finance_legal_primary","domain":"p3b_business_finance_legal_primary","bundle":"world_ref","lang":"en","region":"EU","body":"EU lawful basis for processing."})" << "\n";
    // Drop-in custom pack alongside the 5 bundles
    std::ofstream(root / "coproc_kb" / "my_custom_pack.jsonl")
        << R"({"id":"custom:alpha","title":"Acme Widget Protocol","body":"Custom internal widget handshake v42."})" << "\n";
    // Cross-bundle link from rustref:ownership -> culinary:pie + pdgpart:boson
    std::ofstream(root / "coproc_kb" / "en" / "global_crosspack.links.jsonl")
        << R"({"src":"rustref:ownership","dst":"culinary:pie","rel":"related"})" << "\n"
        << R"({"src":"rustref:ownership","dst":"pdgpart:boson","rel":"related"})" << "\n";
  }

  CancelFlag cancel{false};

  // 1. --disable-packs world_ref hides world_ref docs, blocks get, strips LINKS:, blocks skill/primer
  {
    KbConfig cfg;
    cfg.root_path = (root / "coproc_kb").string();
    cfg.skillpacks_dir = (root / "skillpacks").string();
    cfg.disable_packs = {"world_ref"};
    KbCoprocessor kb(cfg);
    std::string err;
    CHECK(kb.reindex(&err));

    CoRequest req;
    req.tag = "kb";
    req.query = "get culinary:pie";
    auto r_get = kb.execute(req, cancel);
    CHECK(r_get.payload.find("NOT_FOUND") != std::string::npos);

    req.query = "get rustref:ownership";
    auto r_code = kb.execute(req, cancel);
    CHECK_EQ(r_code.cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    CHECK(r_code.payload.find("culinary:pie") == std::string::npos);
    CHECK(r_code.payload.find("pdgpart:boson") != std::string::npos);

    req.query = "skill culinary";
    auto r_skill = kb.execute(req, cancel);
    CHECK(r_skill.payload.find("NOT_FOUND") != std::string::npos);
    CHECK(kb.format_mounted_primer({"culinary"}).empty());
    CHECK(!kb.format_mounted_primer({"rust"}).empty());
  }

  // 2. --disable-packs medicine hides ONLY medicine while keeping physics
  {
    KbConfig cfg;
    cfg.root_path = (root / "coproc_kb").string();
    cfg.skillpacks_dir = (root / "skillpacks").string();
    cfg.disable_packs = {"medicine"};
    KbCoprocessor kb(cfg);
    CHECK(kb.reindex());

    CoRequest req;
    req.tag = "kb";
    req.query = "get pharmtox:half_life";
    CHECK(kb.execute(req, cancel).payload.find("NOT_FOUND") != std::string::npos);

    req.query = "get pdgpart:boson";
    CHECK_EQ(kb.execute(req, cancel).cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    CHECK(kb.format_mounted_primer({"medicine-pathology-pharmacology-imaging-primary"}).empty());
  }

  // 3. --disable-packs region:US hides US docs while keeping EU and global docs
  {
    KbConfig cfg;
    cfg.root_path = (root / "coproc_kb").string();
    cfg.skillpacks_dir = (root / "skillpacks").string();
    cfg.disable_packs = {"region:US"};
    KbCoprocessor kb(cfg);
    CHECK(kb.reindex());

    CoRequest req;
    req.tag = "kb";
    req.query = "get publaw:hipaa:160";
    CHECK(kb.execute(req, cancel).payload.find("NOT_FOUND") != std::string::npos);

    req.query = "get finstd:gdpr:art6";
    CHECK_EQ(kb.execute(req, cancel).cos_status, static_cast<uint32_t>(COS_STATUS_OK));
  }

  // 4. --enable-packs code,my_custom_pack serves ONLY code + custom pack (NO hist:code_of_hammurabi leak!)
  {
    KbConfig cfg;
    cfg.root_path = (root / "coproc_kb").string();
    cfg.skillpacks_dir = (root / "skillpacks").string();
    cfg.enable_packs = {"code", "my_custom_pack"};
    KbCoprocessor kb(cfg);
    CHECK(kb.reindex());
    CHECK_EQ(kb.doc_count(), 2u);

    CoRequest req;
    req.tag = "kb";
    req.query = "get rustref:ownership";
    CHECK_EQ(kb.execute(req, cancel).cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    req.query = "get custom:alpha";
    CHECK_EQ(kb.execute(req, cancel).cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    req.query = "get hist:code_of_hammurabi";
    CHECK(kb.execute(req, cancel).payload.find("NOT_FOUND") != std::string::npos);
  }

  // 5. Allowlist + denylist composition: enable science_med minus medicine -> keeps ONLY physics
  {
    KbConfig cfg;
    cfg.root_path = (root / "coproc_kb").string();
    cfg.skillpacks_dir = (root / "skillpacks").string();
    cfg.enable_packs = {"science_med"};
    cfg.disable_packs = {"medicine"};
    KbCoprocessor kb(cfg);
    CHECK(kb.reindex());
    CHECK_EQ(kb.doc_count(), 1u);

    CoRequest req;
    req.tag = "kb";
    req.query = "get pdgpart:boson";
    CHECK_EQ(kb.execute(req, cancel).cos_status, static_cast<uint32_t>(COS_STATUS_OK));
    req.query = "get pharmtox:half_life";
    CHECK(kb.execute(req, cancel).payload.find("NOT_FOUND") != std::string::npos);
  }

  fs::remove_all(root, ec);
}
