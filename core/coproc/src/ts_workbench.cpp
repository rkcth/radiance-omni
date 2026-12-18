/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * ts_workbench.cpp — Tree-sitter v0.27.3 polyglot syntax verifier and CST
 * symbol / caller / import extractor across 11 vendored official MIT grammars.
 */
#include "ts_workbench.hpp"

#include <tree_sitter/api.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <unordered_set>

extern "C" {
const TSLanguage* tree_sitter_rust(void);
const TSLanguage* tree_sitter_c(void);
const TSLanguage* tree_sitter_cpp(void);
const TSLanguage* tree_sitter_typescript(void);
const TSLanguage* tree_sitter_tsx(void);
const TSLanguage* tree_sitter_javascript(void);
const TSLanguage* tree_sitter_go(void);
const TSLanguage* tree_sitter_python(void);
const TSLanguage* tree_sitter_java(void);
const TSLanguage* tree_sitter_c_sharp(void);
const TSLanguage* tree_sitter_lua(void);
}

namespace coproc::ts_wb {
namespace {

struct ParserDeleter {
  void operator()(TSParser* p) const noexcept {
    if (p) ts_parser_delete(p);
  }
};
struct TreeDeleter {
  void operator()(TSTree* t) const noexcept {
    if (t) ts_tree_delete(t);
  }
};
using UniqueParser = std::unique_ptr<TSParser, ParserDeleter>;
using UniqueTree = std::unique_ptr<TSTree, TreeDeleter>;

std::string to_lower_copy(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

const TSLanguage* language_for(TsLang lang) noexcept {
  switch (lang) {
    case TsLang::Rust: return tree_sitter_rust();
    case TsLang::C: return tree_sitter_c();
    case TsLang::Cpp: return tree_sitter_cpp();
    case TsLang::TypeScript: return tree_sitter_typescript();
    case TsLang::Tsx: return tree_sitter_tsx();
    case TsLang::JavaScript: return tree_sitter_javascript();
    case TsLang::Go: return tree_sitter_go();
    case TsLang::Python: return tree_sitter_python();
    case TsLang::Java: return tree_sitter_java();
    case TsLang::CSharp: return tree_sitter_c_sharp();
    case TsLang::Lua: return tree_sitter_lua();
    case TsLang::Unknown: break;
  }
  return nullptr;
}

struct StrInputPayload {
  const char* data = nullptr;
  uint32_t size = 0;
};

const char* str_input_read(void* payload,
                           uint32_t byte_index,
                           TSPoint /*position*/,
                           uint32_t* bytes_read) {
  auto* p = static_cast<StrInputPayload*>(payload);
  if (!p || byte_index >= p->size) {
    *bytes_read = 0;
    return "";
  }
  *bytes_read = p->size - byte_index;
  return p->data + byte_index;
}

struct ParseGuard {
  CancelFlag* cancel = nullptr;
  Clock::time_point deadline{};
  bool has_deadline = false;
  bool cancelled = false;
  bool timed_out = false;
  uint32_t ticks = 0;
};

bool parse_progress_cb(TSParseState* st) {
  auto* g = static_cast<ParseGuard*>(st->payload);
  if (!g) return false;
  ++g->ticks;
  if (g->cancel && g->cancel->load(std::memory_order_acquire)) {
    g->cancelled = true;
    return true;
  }
  if (g->has_deadline && (g->ticks & 15u) == 0u && Clock::now() >= g->deadline) {
    g->timed_out = true;
    return true;
  }
  return false;
}

// Same-length normalization for C++23 explicit object parameters (`(this Self&& self)`,
// `(this auto&& self, int k)`), which tree-sitter-cpp v0.23.4 predates. Replaces only
// the 4-byte `this` keyword inside `(<ws>this<ws><ident>)` outside strings/comments with
// 4 spaces so byte offsets, line numbers, and columns stay 100% identical.
std::string normalize_cpp23_deducing_this(std::string_view src) {
  std::string out(src);
  size_t i = 0;
  const size_t n = out.size();
  auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  auto is_id = [](unsigned char c) { return std::isalnum(c) || c == '_'; };
  while (i < n) {
    if (out[i] == '/' && i + 1 < n && out[i + 1] == '/') {
      i += 2;
      while (i < n && out[i] != '\n') ++i;
      continue;
    }
    if (out[i] == '/' && i + 1 < n && out[i + 1] == '*') {
      i += 2;
      while (i + 1 < n && !(out[i] == '*' && out[i + 1] == '/')) ++i;
      if (i + 1 < n) i += 2;
      continue;
    }
    if (out[i] == '"' || out[i] == '\'') {
      char q = out[i++];
      while (i < n) {
        if (out[i] == '\\' && i + 1 < n) { i += 2; continue; }
        if (out[i] == q) { ++i; break; }
        ++i;
      }
      continue;
    }
    if (out[i] == '(') {
      size_t p = i + 1;
      while (p < n && is_ws(out[p])) ++p;
      if (p + 4 < n && out.compare(p, 4, "this") == 0 && is_ws(out[p + 4])) {
        size_t q = p + 4;
        while (q < n && is_ws(out[q])) ++q;
        if (q < n && (is_id(static_cast<unsigned char>(out[q])) || out[q] == ':')) {
          out[p] = ' ';
          out[p + 1] = ' ';
          out[p + 2] = ' ';
          out[p + 3] = ' ';
        }
      }
    }
    ++i;
  }
  return out;
}

UniqueTree parse_bounded(TsLang lang,
                         std::string_view src,
                         ParseGuard& guard) {
  const TSLanguage* tslang = language_for(lang);
  if (!tslang) return nullptr;
  UniqueParser parser(ts_parser_new());
  if (!parser) return nullptr;
  if (!ts_parser_set_language(parser.get(), tslang)) return nullptr;

  StrInputPayload input_payload{src.data(), static_cast<uint32_t>(src.size())};
  TSInput input{};
  input.payload = &input_payload;
  input.read = &str_input_read;
  input.encoding = TSInputEncodingUTF8;
  input.decode = nullptr;

  TSParseOptions opts{};
  opts.payload = &guard;
  opts.progress_callback = &parse_progress_cb;

  return UniqueTree(ts_parser_parse_with_options(parser.get(), nullptr, input, opts));
}

std::string compact_snippet(std::string_view src, uint32_t start_byte, uint32_t end_byte,
                            size_t max_len = 48) {
  if (start_byte >= src.size()) return {};
  if (end_byte > src.size()) end_byte = static_cast<uint32_t>(src.size());
  if (end_byte <= start_byte) return {};
  std::string out;
  out.reserve(std::min<size_t>(max_len, end_byte - start_byte));
  bool prev_ws = false;
  for (uint32_t i = start_byte; i < end_byte && out.size() < max_len; ++i) {
    unsigned char c = static_cast<unsigned char>(src[i]);
    if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
      if (!prev_ws && !out.empty()) out.push_back(' ');
      prev_ws = true;
    } else if (c >= 0x20 && c < 0x7f) {
      out.push_back(static_cast<char>(c));
      prev_ws = false;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

std::string node_text(std::string_view src, TSNode n) {
  if (ts_node_is_null(n)) return {};
  uint32_t s = ts_node_start_byte(n);
  uint32_t e = ts_node_end_byte(n);
  if (s >= src.size() || e <= s) return {};
  if (e > src.size()) e = static_cast<uint32_t>(src.size());
  return std::string(src.substr(s, e - s));
}

std::string first_line_header(std::string_view src, TSNode n, size_t max_len = 140) {
  uint32_t s = ts_node_start_byte(n);
  uint32_t e = ts_node_end_byte(n);
  if (s >= src.size()) return {};
  if (e > src.size()) e = static_cast<uint32_t>(src.size());
  // Stop at first `{` or newline (whichever produces a clean signature header)
  uint32_t limit = std::min<uint32_t>(e, s + static_cast<uint32_t>(max_len * 2));
  uint32_t cut = limit;
  for (uint32_t i = s; i < limit; ++i) {
    if (src[i] == '{' || src[i] == '\n' || src[i] == '\r') {
      cut = i;
      break;
    }
  }
  return compact_snippet(src, s, cut, max_len);
}

std::string extract_identifier_from_declarator(std::string_view src, TSNode n, int depth = 0) {
  if (ts_node_is_null(n) || depth > 12) return {};
  std::string_view ty(ts_node_type(n));
  if (ty == "identifier" || ty == "field_identifier" || ty == "type_identifier" ||
      ty == "qualified_identifier" || ty == "scoped_identifier" ||
      ty == "property_identifier" || ty == "destructor_name" ||
      ty == "operator_name" || ty == "dot_index_expression" ||
      ty == "method_index_expression") {
    return compact_snippet(src, ts_node_start_byte(n), ts_node_end_byte(n), 96);
  }
  TSNode inner = ts_node_child_by_field_name(n, "declarator", 10);
  if (!ts_node_is_null(inner)) {
    std::string r = extract_identifier_from_declarator(src, inner, depth + 1);
    if (!r.empty()) return r;
  }
  TSNode nm = ts_node_child_by_field_name(n, "name", 4);
  if (!ts_node_is_null(nm)) {
    std::string r = extract_identifier_from_declarator(src, nm, depth + 1);
    if (!r.empty()) return r;
  }
  uint32_t nc = ts_node_named_child_count(n);
  for (uint32_t i = 0; i < nc; ++i) {
    std::string r = extract_identifier_from_declarator(src, ts_node_named_child(n, i), depth + 1);
    if (!r.empty()) return r;
  }
  return {};
}

std::string last_ident_component(std::string_view raw) {
  // For `foo.bar` or `obj->baz` or `a::b`, return trailing identifier when indexing calls.
  size_t pos = raw.find_last_of(".:->");
  std::string_view tail = (pos == std::string_view::npos) ? raw : raw.substr(pos + 1);
  while (!tail.empty() && std::isspace(static_cast<unsigned char>(tail.front()))) tail.remove_prefix(1);
  while (!tail.empty() && std::isspace(static_cast<unsigned char>(tail.back()))) tail.remove_suffix(1);
  // Keep valid identifier tokens only.
  if (tail.empty()) return {};
  for (unsigned char c : tail) {
    if (!std::isalnum(c) && c != '_') return {};
  }
  return std::string(tail);
}

void collect_calls_in_subtree(std::string_view src, TSNode root,
                              std::vector<std::string>& calls_out,
                              size_t max_calls = 64) {
  if (ts_node_is_null(root)) return;
  std::unordered_set<std::string> seen;
  TSTreeCursor cur = ts_tree_cursor_new(root);
  bool done = false;
  while (!done && calls_out.size() < max_calls) {
    TSNode n = ts_tree_cursor_current_node(&cur);
    std::string_view ty(ts_node_type(n));
    if (ty == "call_expression" || ty == "call" || ty == "method_invocation" ||
        ty == "invocation_expression" || ty == "function_call" || ty == "macro_invocation") {
      TSNode fn = ts_node_child_by_field_name(n, "function", 8);
      if (ts_node_is_null(fn)) fn = ts_node_child_by_field_name(n, "name", 4);
      if (ts_node_is_null(fn)) fn = ts_node_child_by_field_name(n, "macro", 5);
      if (ts_node_is_null(fn) && ts_node_named_child_count(n) > 0) {
        fn = ts_node_named_child(n, 0);
      }
      if (!ts_node_is_null(fn)) {
        std::string raw = compact_snippet(src, ts_node_start_byte(fn), ts_node_end_byte(fn), 96);
        std::string leaf = last_ident_component(raw);
        if (!leaf.empty() && seen.insert(leaf).second) {
          calls_out.push_back(std::move(leaf));
        }
      }
    }

    if (ts_tree_cursor_goto_first_child(&cur)) continue;
    while (!ts_tree_cursor_goto_next_sibling(&cur)) {
      if (!ts_tree_cursor_goto_parent(&cur)) {
        done = true;
        break;
      }
    }
  }
  ts_tree_cursor_delete(&cur);
}

bool classify_decl_node(std::string_view ty, std::string& kind_out) {
  if (ty == "function_item" || ty == "function_definition" ||
      ty == "function_declaration" || ty == "generator_function_declaration" ||
      ty == "local_function_statement") {
    kind_out = "fn";
    return true;
  }
  if (ty == "method_definition" || ty == "method_declaration" ||
      ty == "constructor_declaration") {
    kind_out = "method";
    return true;
  }
  if (ty == "struct_item" || ty == "struct_specifier" || ty == "struct_declaration") {
    kind_out = "struct";
    return true;
  }
  if (ty == "class_definition" || ty == "class_declaration" ||
      ty == "class_specifier" || ty == "record_declaration") {
    kind_out = "class";
    return true;
  }
  if (ty == "enum_item" || ty == "enum_specifier" || ty == "enum_declaration") {
    kind_out = "enum";
    return true;
  }
  if (ty == "trait_item") {
    kind_out = "trait";
    return true;
  }
  if (ty == "interface_declaration") {
    kind_out = "interface";
    return true;
  }
  if (ty == "type_item" || ty == "type_alias_declaration" || ty == "type_spec") {
    kind_out = "type";
    return true;
  }
  if (ty == "impl_item") {
    kind_out = "impl";
    return true;
  }
  if (ty == "const_item" || ty == "static_item") {
    kind_out = "const";
    return true;
  }
  return false;
}

bool is_import_node(std::string_view ty) {
  return ty == "use_declaration" || ty == "preproc_include" ||
         ty == "import_statement" || ty == "import_from_statement" ||
         ty == "import_declaration" || ty == "import_spec" ||
         ty == "using_directive";
}

} // namespace

TsLang lang_from_name(std::string_view name) noexcept {
  const std::string s = to_lower_copy(name);
  if (s == "rust" || s == "rs") return TsLang::Rust;
  if (s == "c") return TsLang::C;
  if (s == "cpp" || s == "c++" || s == "cc" || s == "cxx" || s == "hpp" || s == "hh" ||
      s == "cpp20" || s == "cpp23" || s == "c++20" || s == "c++23") return TsLang::Cpp;
  if (s == "ts" || s == "typescript") return TsLang::TypeScript;
  if (s == "tsx") return TsLang::Tsx;
  if (s == "js" || s == "javascript" || s == "jsx" || s == "mjs" || s == "cjs") {
    return TsLang::JavaScript;
  }
  if (s == "go" || s == "golang") return TsLang::Go;
  if (s == "py" || s == "python" || s == "python3") return TsLang::Python;
  if (s == "java") return TsLang::Java;
  if (s == "cs" || s == "csharp" || s == "c#" || s == "c_sharp") return TsLang::CSharp;
  if (s == "lua") return TsLang::Lua;
  return TsLang::Unknown;
}

TsLang lang_from_path(std::string_view path) noexcept {
  const size_t dot = path.rfind('.');
  if (dot == std::string_view::npos || dot + 1 >= path.size()) return TsLang::Unknown;
  const std::string ext = to_lower_copy(path.substr(dot + 1));
  if (ext == "rs") return TsLang::Rust;
  if (ext == "c") return TsLang::C;
  if (ext == "h" || ext == "hh" || ext == "hpp" || ext == "hxx" ||
      ext == "cc" || ext == "cpp" || ext == "cxx" || ext == "hip" || ext == "cu") {
    return TsLang::Cpp;
  }
  if (ext == "ts" || ext == "mts" || ext == "cts") return TsLang::TypeScript;
  if (ext == "tsx") return TsLang::Tsx;
  if (ext == "js" || ext == "jsx" || ext == "mjs" || ext == "cjs") return TsLang::JavaScript;
  if (ext == "go") return TsLang::Go;
  if (ext == "py" || ext == "pyi") return TsLang::Python;
  if (ext == "java") return TsLang::Java;
  if (ext == "cs") return TsLang::CSharp;
  if (ext == "lua") return TsLang::Lua;
  return TsLang::Unknown;
}

std::string_view lang_canonical(TsLang lang) noexcept {
  switch (lang) {
    case TsLang::Rust: return "rust";
    case TsLang::C: return "c";
    case TsLang::Cpp: return "cpp";
    case TsLang::TypeScript: return "ts";
    case TsLang::Tsx: return "tsx";
    case TsLang::JavaScript: return "js";
    case TsLang::Go: return "go";
    case TsLang::Python: return "py";
    case TsLang::Java: return "java";
    case TsLang::CSharp: return "cs";
    case TsLang::Lua: return "lua";
    case TsLang::Unknown: break;
  }
  return "unknown";
}

verify_detail::VerifyReport verify_syntax(TsLang lang,
                                          std::string_view src,
                                          size_t max_diags,
                                          text_detail::Exec& exec) {
  verify_detail::VerifyReport rep;
  if (lang == TsLang::Unknown) {
    rep.abort_code = ErrorCode::InvalidQuery;
    return rep;
  }

  ParseGuard guard;
  guard.cancel = exec.cancel;
  guard.deadline = exec.deadline;
  guard.has_deadline = exec.has_deadline;

  std::string cpp23_norm;
  std::string_view parse_src = src;
  if (lang == TsLang::Cpp && src.find("this") != std::string_view::npos) {
    cpp23_norm = normalize_cpp23_deducing_this(src);
    parse_src = cpp23_norm;
  }

  UniqueTree tree = parse_bounded(lang, parse_src, guard);
  if (guard.cancelled) {
    rep.abort_code = ErrorCode::Cancelled;
    return rep;
  }
  if (guard.timed_out) {
    rep.abort_code = ErrorCode::Timeout;
    return rep;
  }
  if (!tree) {
    rep.abort_code = ErrorCode::Internal;
    return rep;
  }

  size_t lines = 1;
  for (char c : src) {
    if (c == '\n') ++lines;
  }
  size_t decl_count = 0;

  TSNode root = ts_tree_root_node(tree.get());
  if (!ts_node_is_null(root)) {
    TSTreeCursor cur = ts_tree_cursor_new(root);
    bool done = false;
    while (!done) {
      ErrorCode ec = text_detail::checkpoint(exec, 1);
      if (ec != ErrorCode::Ok) {
        ts_tree_cursor_delete(&cur);
        rep.abort_code = ec;
        return rep;
      }

      TSNode n = ts_tree_cursor_current_node(&cur);
      bool skip_children = false;

      if (ts_node_is_missing(n)) {
        TSPoint pt = ts_node_start_point(n);
        verify_detail::add_diag(
            rep.errors, max_diags,
            static_cast<size_t>(pt.row) + 1u,
            static_cast<size_t>(pt.column) + 1u,
            std::string("missing '") + ts_node_type(n) + "'");
        skip_children = true;
      } else if (ts_node_is_error(n)) {
        TSPoint pt = ts_node_start_point(n);
        std::string snip = compact_snippet(src, ts_node_start_byte(n), ts_node_end_byte(n), 36);
        std::string msg = snip.empty()
                              ? "syntax error"
                              : ("syntax error near '" + snip + "'");
        verify_detail::add_diag(
            rep.errors, max_diags,
            static_cast<size_t>(pt.row) + 1u,
            static_cast<size_t>(pt.column) + 1u,
            std::move(msg));
        skip_children = true;
      } else {
        std::string dummy;
        if (classify_decl_node(ts_node_type(n), dummy)) {
          ++decl_count;
        }
      }

      if (!skip_children && ts_tree_cursor_goto_first_child(&cur)) continue;
      while (!ts_tree_cursor_goto_next_sibling(&cur)) {
        if (!ts_tree_cursor_goto_parent(&cur)) {
          done = true;
          break;
        }
      }
    }
    ts_tree_cursor_delete(&cur);
  }

  rep.summary = "defs=" + std::to_string(decl_count) +
                ", lines=" + std::to_string(lines) +
                ", parser=tree-sitter";
  return rep;
}

FileAnalysis analyze_source(TsLang lang,
                            std::string_view src,
                            uint32_t max_symbols,
                            Clock::time_point deadline,
                            bool has_deadline,
                            CancelFlag* cancel) {
  FileAnalysis out;
  if (lang == TsLang::Unknown || src.empty()) return out;

  ParseGuard guard;
  guard.cancel = cancel;
  guard.deadline = deadline;
  guard.has_deadline = has_deadline;

  UniqueTree tree = parse_bounded(lang, src, guard);
  if (guard.timed_out) {
    out.timed_out = true;
    return out;
  }
  if (guard.cancelled || !tree) return out;
  out.ok = true;

  TSNode root = ts_tree_root_node(tree.get());
  if (ts_node_is_null(root)) return out;

  std::unordered_set<std::string> seen_imports;
  TSTreeCursor cur = ts_tree_cursor_new(root);
  bool done = false;
  uint32_t steps = 0;

  while (!done) {
    ++steps;
    if ((steps & 255u) == 0u) {
      if (cancel && cancel->load(std::memory_order_acquire)) break;
      if (has_deadline && Clock::now() >= deadline) {
        out.timed_out = true;
        break;
      }
    }

    TSNode n = ts_tree_cursor_current_node(&cur);
    std::string_view ty(ts_node_type(n));

    if (is_import_node(ty)) {
      std::string imp = compact_snippet(src, ts_node_start_byte(n), ts_node_end_byte(n), 120);
      if (!imp.empty() && seen_imports.insert(imp).second && out.imports.size() < 64) {
        out.imports.push_back(std::move(imp));
      }
    }

    std::string kind;
    if (out.symbols.size() < max_symbols && classify_decl_node(ty, kind)) {
      // Skip forward declarations without body for struct/class/enum if just a type reference
      std::string name;
      if (ty == "impl_item") {
        TSNode type_n = ts_node_child_by_field_name(n, "type", 4);
        TSNode trait_n = ts_node_child_by_field_name(n, "trait", 5);
        std::string tname = compact_snippet(src, ts_node_start_byte(type_n), ts_node_end_byte(type_n), 48);
        std::string trname = compact_snippet(src, ts_node_start_byte(trait_n), ts_node_end_byte(trait_n), 48);
        name = trname.empty() ? tname : (trname + " for " + tname);
      } else if (ty == "function_definition" || ty == "function_declaration") {
        TSNode decl = ts_node_child_by_field_name(n, "declarator", 10);
        if (!ts_node_is_null(decl)) {
          name = extract_identifier_from_declarator(src, decl);
        }
        if (name.empty()) {
          TSNode nm = ts_node_child_by_field_name(n, "name", 4);
          if (!ts_node_is_null(nm)) name = extract_identifier_from_declarator(src, nm);
        }
      } else {
        TSNode nm = ts_node_child_by_field_name(n, "name", 4);
        if (!ts_node_is_null(nm)) {
          name = extract_identifier_from_declarator(src, nm);
        } else if (ty == "struct_specifier" || ty == "class_specifier" || ty == "enum_specifier") {
          // Only record if it has a body (not just `struct Foo *p;` parameter type)
          TSNode body = ts_node_child_by_field_name(n, "body", 4);
          if (ts_node_is_null(body)) name.clear();
        }
      }

      if ((ty == "struct_specifier" || ty == "class_specifier" || ty == "enum_specifier") &&
          ts_node_is_null(ts_node_child_by_field_name(n, "body", 4))) {
        name.clear();
      }

      if (!name.empty()) {
        ExtractedSymbol sym;
        sym.kind = std::move(kind);
        sym.name = std::move(name);
        sym.signature = first_line_header(src, n, 140);
        sym.line = ts_node_start_point(n).row + 1u;
        sym.end_line = ts_node_end_point(n).row + 1u;
        if (sym.kind == "fn" || sym.kind == "method") {
          TSNode body = ts_node_child_by_field_name(n, "body", 4);
          if (!ts_node_is_null(body)) {
            collect_calls_in_subtree(src, body, sym.calls);
          }
        }
        out.symbols.push_back(std::move(sym));
      }
    }

    if (ts_tree_cursor_goto_first_child(&cur)) continue;
    while (!ts_tree_cursor_goto_next_sibling(&cur)) {
      if (!ts_tree_cursor_goto_parent(&cur)) {
        done = true;
        break;
      }
    }
  }
  ts_tree_cursor_delete(&cur);
  return out;
}

} // namespace coproc::ts_wb
