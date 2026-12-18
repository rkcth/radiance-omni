/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * ts_workbench.hpp — Shared MIT tree-sitter v0.27.3 Polyglot CST engine for
 * <verify> syntax diagnostics (`line:col`, `<0.5 ms`, `code="SYNTAX_DIAG"`) and
 * <sym> multi-language symbol / caller / import extraction across 11 languages:
 *   Rust, C, C++23, TypeScript, TSX, JavaScript, Go, Python, Java, C#, Lua.
 */
#ifndef COPROC_TS_WORKBENCH_HPP
#define COPROC_TS_WORKBENCH_HPP

#include <coproc/types.hpp>
#include "text_internal.hpp"
#include "verify_internal.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace coproc {
namespace ts_wb {

enum class TsLang : uint8_t {
  Unknown = 0,
  Rust,
  C,
  Cpp,
  TypeScript,
  Tsx,
  JavaScript,
  Go,
  Python,
  Java,
  CSharp,
  Lua,
};

TsLang lang_from_name(std::string_view name) noexcept;
TsLang lang_from_path(std::string_view path) noexcept;
std::string_view lang_canonical(TsLang lang) noexcept;

/// Fast tree-sitter syntax diagnostics (`L<line>:C<col>`), cooperatively
/// cancelled via `exec.cancel` / `exec.deadline`.
verify_detail::VerifyReport verify_syntax(TsLang lang,
                                          std::string_view src,
                                          size_t max_diags,
                                          text_detail::Exec& exec);

struct ExtractedSymbol {
  std::string kind;      // fn, method, class, struct, enum, trait, interface, type, impl, const
  std::string name;
  std::string signature; // compact single-line declaration header
  uint32_t line = 1;
  uint32_t end_line = 1;
  std::vector<std::string> calls; // unique callee identifiers inside body
};

struct FileAnalysis {
  bool ok = false;
  bool timed_out = false;
  std::vector<ExtractedSymbol> symbols;
  std::vector<std::string> imports;
};

/// Extracts top-level & member symbols, call edges, and imports via tree-sitter CST.
FileAnalysis analyze_source(TsLang lang,
                            std::string_view src,
                            uint32_t max_symbols,
                            Clock::time_point deadline,
                            bool has_deadline,
                            CancelFlag* cancel);

} // namespace ts_wb
} // namespace coproc

#endif // COPROC_TS_WORKBENCH_HPP
