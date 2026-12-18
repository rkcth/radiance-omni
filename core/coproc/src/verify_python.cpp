// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Offline deterministic static Python 3 verifier for <verify py>.
// Checks lexical integrity, string/triple-quote/bracket balance, indentation,
// block colons, '=' in if/while conditions, return/break/continue context,
// duplicate/misordered params, mutable default args, and undefined names.
// SPDX-License-Identifier: Apache-2.0
#include "verify_internal.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace coproc {
namespace verify_detail {
namespace {

using text_detail::Exec;
using text_detail::checkpoint;
using text_detail::is_ascii_alpha;
using text_detail::is_ascii_digit;

enum class PyTokKind : uint8_t { Ident, Number, String, Op, Delim, Newline };

struct PyTok {
  PyTokKind kind = PyTokKind::Ident;
  std::string text;
  size_t line = 1;
  size_t col = 1;
};

const std::unordered_set<std::string_view>& py_keywords() {
  static const std::unordered_set<std::string_view> kw = {
      "False", "None", "True", "and", "as", "assert", "async", "await",
      "break", "class", "continue", "def", "del", "elif", "else", "except",
      "finally", "for", "from", "global", "if", "import", "in", "is",
      "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
      "while", "with", "yield", "match", "case", "type",
  };
  return kw;
}

const std::unordered_set<std::string_view>& py_builtins() {
  static const std::unordered_set<std::string_view> bi = {
      "abs", "aiter", "all", "anext", "any", "ascii", "bin", "bool",
      "breakpoint", "bytearray", "bytes", "callable", "chr", "classmethod",
      "compile", "complex", "delattr", "dict", "dir", "divmod", "enumerate",
      "eval", "exec", "filter", "float", "format", "frozenset", "getattr",
      "globals", "hasattr", "hash", "help", "hex", "id", "input", "int",
      "isinstance", "issubclass", "iter", "len", "list", "locals", "map",
      "max", "memoryview", "min", "next", "object", "oct", "open", "ord",
      "pow", "print", "property", "range", "repr", "reversed", "round", "set",
      "setattr", "slice", "sorted", "staticmethod", "str", "sum", "super",
      "tuple", "type", "vars", "zip", "__import__", "__name__", "__file__",
      "__doc__", "__package__", "__spec__", "__build_class__", "__debug__",
      "Ellipsis", "NotImplemented",
      "BaseException", "Exception", "ArithmeticError", "AssertionError",
      "AttributeError", "EOFError", "FileExistsError", "FileNotFoundError",
      "FloatingPointError", "GeneratorExit", "ImportError", "ModuleNotFoundError",
      "IndexError", "KeyError", "KeyboardInterrupt", "LookupError",
      "MemoryError", "NameError", "NotImplementedError", "OSError",
      "OverflowError", "PermissionError", "RecursionError", "RuntimeError",
      "StopIteration", "StopAsyncIteration", "SyntaxError", "IndentationError",
      "SystemError", "SystemExit", "TimeoutError", "TypeError",
      "UnboundLocalError", "UnicodeError", "ValueError", "ZeroDivisionError",
      "Warning", "DeprecationWarning", "RuntimeWarning", "UserWarning",
      "self", "cls", "_",
      // Common typing annotations often used without explicit import in snippets
      "Any", "Optional", "Union", "List", "Dict", "Set", "Tuple", "Callable",
      "Sequence", "Iterable", "Iterator", "Mapping", "MutableMapping",
  };
  return bi;
}

bool is_ident_start(unsigned char c) noexcept {
  return is_ascii_alpha(c) || c == '_' || c >= 0x80;
}

bool is_ident_cont(unsigned char c) noexcept {
  return is_ident_start(c) || is_ascii_digit(c);
}

bool is_str_prefix(std::string_view s) noexcept {
  if (s.empty() || s.size() > 2) return false;
  for (char c : s) {
    char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lc != 'r' && lc != 'u' && lc != 'b' && lc != 'f') return false;
  }
  return true;
}

struct BracketEntry {
  char ch;
  size_t line;
  size_t col;
};

char matching_close(char open) noexcept {
  if (open == '(') return ')';
  if (open == '[') return ']';
  if (open == '{') return '}';
  return '\0';
}

struct ScopeFrame {
  size_t indent = 0;
  bool is_func = false;
  bool is_loop = false;
  bool is_class = false;
  std::unordered_set<std::string> defs;
};

bool is_defined_in_scopes(const std::vector<ScopeFrame>& scopes, const std::string& name) {
  if (py_keywords().count(name) || py_builtins().count(name)) return true;
  for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
    if (it->defs.count(name)) return true;
  }
  return false;
}

} // namespace

VerifyReport verify_python(std::string_view src, size_t max_diags, Exec& exec) {
  VerifyReport rep;

  // Phase 1: Lexical scan + bracket balance + logical lines (indent-aware).
  struct LogicalLine {
    size_t line = 1;
    size_t indent = 0;
    std::vector<PyTok> toks;
  };

  std::vector<LogicalLine> llines;
  std::vector<BracketEntry> brk_stack;
  LogicalLine cur;
  bool at_line_start = true;
  bool seen_spaces_indent = false;
  bool seen_tabs_indent = false;
  size_t line = 1, col = 1;
  size_t total_lines = 1;

  auto flush_line = [&]() {
    if (!cur.toks.empty()) {
      llines.push_back(std::move(cur));
      cur = LogicalLine{};
    }
  };

  size_t i = 0;
  while (i < src.size()) {
    ErrorCode ec = checkpoint(exec, 1);
    if (ec != ErrorCode::Ok) { rep.abort_code = ec; return rep; }

    char c = src[i];
    if (at_line_start && brk_stack.empty()) {
      size_t ind = 0;
      bool line_sp = false, line_tb = false;
      size_t j = i;
      while (j < src.size() && (src[j] == ' ' || src[j] == '\t')) {
        if (src[j] == ' ') { ++ind; line_sp = true; }
        else { ind += 4; line_tb = true; }
        ++j;
      }
      // Blank or comment-only line does not establish indentation
      if (j >= src.size() || src[j] == '\n' || src[j] == '\r' || src[j] == '#') {
        if (j < src.size() && src[j] == '#') {
          while (j < src.size() && src[j] != '\n') ++j;
        }
        if (j < src.size() && src[j] == '\r') ++j;
        if (j < src.size() && src[j] == '\n') { ++j; ++line; ++total_lines; }
        col = 1;
        i = j;
        continue;
      }
      if (line_sp && line_tb) {
        add_diag(rep.errors, max_diags, line, 1, "mixed tabs and spaces in indentation");
      } else {
        if (line_sp) seen_spaces_indent = true;
        if (line_tb) seen_tabs_indent = true;
        if (seen_spaces_indent && seen_tabs_indent) {
          add_diag(rep.errors, max_diags, line, 1, "inconsistent use of tabs and spaces in indentation");
        }
      }
      cur.line = line;
      cur.indent = ind;
      col += (j - i);
      i = j;
      at_line_start = false;
      continue;
    }

    if (c == ' ' || c == '\t' || c == '\r') {
      ++i; ++col;
      continue;
    }
    if (c == '\\' && i + 1 < src.size() && (src[i + 1] == '\n' || (src[i + 1] == '\r' && i + 2 < src.size() && src[i + 2] == '\n'))) {
      i += (src[i + 1] == '\r') ? 3 : 2;
      ++line; ++total_lines; col = 1;
      continue;
    }
    if (c == '#') {
      while (i < src.size() && src[i] != '\n') ++i;
      continue;
    }
    if (c == '\n') {
      ++i; ++line; ++total_lines; col = 1;
      if (brk_stack.empty()) {
        flush_line();
        at_line_start = true;
      }
      continue;
    }

    // String literal (including raw/f-string/triple-quoted)
    auto scan_string = [&](size_t qpos, size_t start_line, size_t start_col, bool is_raw) {
      char q = src[qpos];
      bool triple = (qpos + 2 < src.size() && src[qpos + 1] == q && src[qpos + 2] == q);
      size_t p = qpos + (triple ? 3 : 1);
      size_t sline = line, scol = col + (p - i);
      bool closed = false;
      while (p < src.size()) {
        ErrorCode sec = checkpoint(exec, 1);
        if (sec != ErrorCode::Ok) { rep.abort_code = sec; return p; }
        char sc = src[p];
        if (sc == '\\' && p + 1 < src.size()) {
          if (src[p + 1] == '\n') { ++sline; ++total_lines; scol = 1; }
          else scol += 2;
          p += 2;
          continue;
        }
        if (sc == '\n') {
          if (!triple) {
            add_diag(rep.errors, max_diags, start_line, start_col, "unterminated string literal");
            line = sline; col = scol;
            return p;
          }
          ++sline; ++total_lines; scol = 1; ++p;
          continue;
        }
        if (triple) {
          if (sc == q && p + 2 < src.size() && src[p + 1] == q && src[p + 2] == q) {
            p += 3; scol += 3; closed = true; break;
          }
        } else if (sc == q) {
          ++p; ++scol; closed = true; break;
        }
        ++p; ++scol;
      }
      (void)is_raw;
      if (!closed) {
        add_diag(rep.errors, max_diags, start_line, start_col, "unterminated string literal");
      }
      line = sline; col = scol;
      return p;
    };

    if (c == '\'' || c == '"') {
      size_t sl = line, sc = col;
      size_t np = scan_string(i, sl, sc, false);
      if (rep.abort_code != ErrorCode::Ok) return rep;
      cur.toks.push_back(PyTok{PyTokKind::String, "\"\"", sl, sc});
      i = np;
      continue;
    }

    if (is_ident_start(static_cast<unsigned char>(c))) {
      size_t start = i, sl = line, sc = col;
      while (i < src.size() && is_ident_cont(static_cast<unsigned char>(src[i]))) { ++i; ++col; }
      std::string_view word = src.substr(start, i - start);
      if (i < src.size() && (src[i] == '\'' || src[i] == '"') && is_str_prefix(word)) {
        bool raw = (word.find('r') != std::string_view::npos || word.find('R') != std::string_view::npos);
        size_t np = scan_string(i, sl, sc, raw);
        if (rep.abort_code != ErrorCode::Ok) return rep;
        cur.toks.push_back(PyTok{PyTokKind::String, "\"\"", sl, sc});
        i = np;
        continue;
      }
      cur.toks.push_back(PyTok{PyTokKind::Ident, std::string(word), sl, sc});
      continue;
    }

    if (is_ascii_digit(static_cast<unsigned char>(c))) {
      size_t start = i, sl = line, sc = col;
      while (i < src.size() && (is_ascii_digit(static_cast<unsigned char>(src[i])) ||
                                is_ascii_alpha(static_cast<unsigned char>(src[i])) ||
                                src[i] == '_' || src[i] == '.')) {
        ++i; ++col;
      }
      cur.toks.push_back(PyTok{PyTokKind::Number, std::string(src.substr(start, i - start)), sl, sc});
      continue;
    }

    if (c == '(' || c == '[' || c == '{') {
      brk_stack.push_back(BracketEntry{c, line, col});
      cur.toks.push_back(PyTok{PyTokKind::Delim, std::string(1, c), line, col});
      ++i; ++col;
      continue;
    }
    if (c == ')' || c == ']' || c == '}') {
      if (brk_stack.empty()) {
        add_diag(rep.errors, max_diags, line, col, std::string("unmatched closing '") + c + "'");
      } else if (matching_close(brk_stack.back().ch) != c) {
        add_diag(rep.errors, max_diags, line, col,
                 std::string("mismatched '") + c + "' closing '" + brk_stack.back().ch +
                 "' from L" + std::to_string(brk_stack.back().line));
        brk_stack.pop_back();
      } else {
        brk_stack.pop_back();
      }
      cur.toks.push_back(PyTok{PyTokKind::Delim, std::string(1, c), line, col});
      ++i; ++col;
      continue;
    }

    // Multi-char operators
    size_t sl = line, sc = col;
    std::string op(1, c);
    if (i + 2 < src.size()) {
      std::string_view tri = src.substr(i, 3);
      if (tri == "**=" || tri == "//=" || tri == "<<=" || tri == ">>=" || tri == "...") {
        op.assign(tri); i += 3; col += 3;
        cur.toks.push_back(PyTok{PyTokKind::Op, std::move(op), sl, sc});
        continue;
      }
    }
    if (i + 1 < src.size()) {
      std::string_view bi = src.substr(i, 2);
      if (bi == "==" || bi == "!=" || bi == "<=" || bi == ">=" || bi == ":=" ||
          bi == "->" || bi == "**" || bi == "//" || bi == "<<" || bi == ">>" ||
          bi == "+=" || bi == "-=" || bi == "*=" || bi == "/=" || bi == "%=" ||
          bi == "&=" || bi == "|=" || bi == "^=" || bi == "@=") {
        op.assign(bi); i += 2; col += 2;
        cur.toks.push_back(PyTok{PyTokKind::Op, std::move(op), sl, sc});
        continue;
      }
    }
    ++i; ++col;
    cur.toks.push_back(PyTok{PyTokKind::Op, std::move(op), sl, sc});
  }
  flush_line();

  for (const auto& b : brk_stack) {
    add_diag(rep.errors, max_diags, b.line, b.col, std::string("unclosed '") + b.ch + "'");
  }

  // Phase 2: Indentation, block headers, control flow, params, and scope/undefined-name checks.
  std::vector<size_t> indent_stack = {0};
  std::vector<ScopeFrame> scopes;
  scopes.push_back(ScopeFrame{0, false, false, false, {}});

  // Pre-collect top-level & nested def/class/import names so forward references inside functions work.
  auto collect_header_defs = [&](const std::vector<PyTok>& toks, ScopeFrame& frame) {
    if (toks.empty()) return;
    size_t idx = 0;
    if (toks[0].kind == PyTokKind::Ident && toks[0].text == "async" && toks.size() > 1) idx = 1;
    const std::string& head = toks[idx].text;
    if ((head == "def" || head == "class") && idx + 1 < toks.size() && toks[idx + 1].kind == PyTokKind::Ident) {
      frame.defs.insert(toks[idx + 1].text);
    } else if (head == "import") {
      size_t k = idx + 1;
      while (k < toks.size()) {
        if (toks[k].kind == PyTokKind::Ident) {
          std::string bound = toks[k].text;
          while (k + 2 < toks.size() && toks[k + 1].text == ".") k += 2;
          if (k + 2 < toks.size() && toks[k + 1].text == "as" && toks[k + 2].kind == PyTokKind::Ident) {
            bound = toks[k + 2].text;
            k += 2;
          }
          frame.defs.insert(bound);
        }
        ++k;
      }
    } else if (head == "from") {
      size_t k = idx + 1;
      while (k < toks.size() && toks[k].text != "import") ++k;
      if (k < toks.size()) ++k;
      while (k < toks.size()) {
        if (toks[k].kind == PyTokKind::Ident && toks[k].text != "as") {
          std::string bound = toks[k].text;
          if (k + 2 < toks.size() && toks[k + 1].text == "as" && toks[k + 2].kind == PyTokKind::Ident) {
            bound = toks[k + 2].text;
            k += 2;
          }
          frame.defs.insert(bound);
        }
        ++k;
      }
    }
  };

  for (const auto& ll : llines) {
    if (ll.indent == 0) collect_header_defs(ll.toks, scopes[0]);
  }

  bool expect_indent = false;
  size_t expect_indent_line = 1;
  bool next_is_func = false, next_is_loop = false, next_is_class = false;
  std::unordered_set<std::string> next_scope_defs;
  size_t def_count = 0;

  static const std::unordered_set<std::string_view> block_starters = {
      "def", "class", "if", "elif", "else", "for", "while", "try", "except", "finally", "with", "match", "case"
  };

  for (const auto& ll : llines) {
    ErrorCode ec = checkpoint(exec, 2);
    if (ec != ErrorCode::Ok) { rep.abort_code = ec; return rep; }
    const auto& toks = ll.toks;
    if (toks.empty()) continue;

    // Indentation transition check
    if (expect_indent) {
      if (ll.indent <= indent_stack.back()) {
        add_diag(rep.errors, max_diags, ll.line, 1,
                 "expected indented block after L" + std::to_string(expect_indent_line));
      } else {
        indent_stack.push_back(ll.indent);
        ScopeFrame sf;
        sf.indent = ll.indent;
        sf.is_func = next_is_func;
        sf.is_loop = next_is_loop;
        sf.is_class = next_is_class;
        sf.defs = std::move(next_scope_defs);
        scopes.push_back(std::move(sf));
      }
      expect_indent = false;
      next_is_func = next_is_loop = next_is_class = false;
      next_scope_defs.clear();
    } else if (ll.indent > indent_stack.back()) {
      add_diag(rep.errors, max_diags, ll.line, 1, "unexpected indent");
      indent_stack.push_back(ll.indent);
      scopes.push_back(ScopeFrame{ll.indent, false, false, false, {}});
    } else {
      while (indent_stack.size() > 1 && ll.indent < indent_stack.back()) {
        indent_stack.pop_back();
        if (scopes.size() > 1) scopes.pop_back();
      }
      if (ll.indent != indent_stack.back()) {
        add_diag(rep.errors, max_diags, ll.line, 1, "unindent does not match any outer indentation level");
      }
    }

    // Collect defs/imports for current scope
    collect_header_defs(toks, scopes.back());

    size_t idx = 0;
    if (toks[0].kind == PyTokKind::Ident && toks[0].text == "async" && toks.size() > 1) idx = 1;
    const std::string& head = toks[idx].text;
    const bool is_kw_head = (toks[idx].kind == PyTokKind::Ident && block_starters.count(head));

    // Context checks: return/yield/break/continue
    if (toks[0].kind == PyTokKind::Ident) {
      if (head == "return" || head == "yield") {
        bool in_fn = std::any_of(scopes.begin(), scopes.end(), [](const ScopeFrame& f) { return f.is_func; });
        if (!in_fn) add_diag(rep.errors, max_diags, ll.line, toks[0].col, "'" + head + "' outside function");
      } else if (head == "break" || head == "continue") {
        bool in_lp = false;
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
          if (it->is_loop) { in_lp = true; break; }
          if (it->is_func || it->is_class) break;
        }
        if (!in_lp) add_diag(rep.errors, max_diags, ll.line, toks[0].col, "'" + head + "' not properly in loop");
      }
    }

    // Check top-level colon on block headers (unless one-liner like `if x: return 1`)
    int top_colon_idx = -1;
    {
      int d = 0;
      for (size_t k = idx; k < toks.size(); ++k) {
        if (toks[k].kind == PyTokKind::Delim) {
          if (toks[k].text == "(" || toks[k].text == "[" || toks[k].text == "{") ++d;
          else if (d > 0) --d;
        } else if (d == 0 && toks[k].text == ":") {
          top_colon_idx = static_cast<int>(k);
          break;
        }
      }
    }

    if (is_kw_head) {
      if (top_colon_idx < 0) {
        add_diag(rep.errors, max_diags, ll.line, toks.back().col,
                 "expected ':' at end of '" + head + "' header");
      } else {
        // Check `=` inside if/elif/while condition (outside parens/brackets, excluding :=)
        if (head == "if" || head == "elif" || head == "while") {
          int d = 0;
          for (size_t k = idx + 1; k < static_cast<size_t>(top_colon_idx); ++k) {
            if (toks[k].text == "(" || toks[k].text == "[" || toks[k].text == "{") ++d;
            else if ((toks[k].text == ")" || toks[k].text == "]" || toks[k].text == "}") && d > 0) --d;
            else if (d == 0 && toks[k].text == "=") {
              add_diag(rep.errors, max_diags, toks[k].line, toks[k].col,
                       "assignment '=' in '" + head + "' condition (did you mean '==' or ':='?)");
            }
          }
        }
        // Parse `def` parameters (duplicates, default order, mutable defaults)
        if (head == "def") {
          ++def_count;
          size_t lp = idx + 2;
          while (lp < static_cast<size_t>(top_colon_idx) && toks[lp].text != "(") ++lp;
          if (lp < static_cast<size_t>(top_colon_idx)) {
            int d = 1;
            size_t rp = lp + 1;
            while (rp < static_cast<size_t>(top_colon_idx) && d > 0) {
              if (toks[rp].text == "(") ++d;
              else if (toks[rp].text == ")") --d;
              if (d > 0) ++rp;
            }
            // Split parameters at depth 0 commas
            std::unordered_set<std::string> seen_params;
            bool seen_default = false;
            bool after_star = false;
            size_t ps = lp + 1;
            while (ps < rp) {
              int pd = 0;
              size_t pe = ps;
              while (pe < rp && !(pd == 0 && toks[pe].text == ",")) {
                if (toks[pe].text == "(" || toks[pe].text == "[" || toks[pe].text == "{") ++pd;
                else if ((toks[pe].text == ")" || toks[pe].text == "]" || toks[pe].text == "}") && pd > 0) --pd;
                ++pe;
              }
              if (ps < pe) {
                size_t pcur = ps;
                bool is_star = false;
                if (toks[pcur].text == "*" || toks[pcur].text == "**") {
                  is_star = true;
                  after_star = true;
                  ++pcur;
                } else if (toks[pcur].text == "/") {
                  ++pcur;
                }
                if (pcur < pe && toks[pcur].kind == PyTokKind::Ident) {
                  const std::string& pname = toks[pcur].text;
                  if (!seen_params.insert(pname).second) {
                    add_diag(rep.errors, max_diags, toks[pcur].line, toks[pcur].col,
                             "duplicate argument '" + pname + "' in function definition");
                  }
                  next_scope_defs.insert(pname);
                  // Find '=' at depth 0 for default value
                  int ed = 0;
                  size_t eq_pos = pe;
                  for (size_t t = pcur + 1; t < pe; ++t) {
                    if (toks[t].text == "(" || toks[t].text == "[" || toks[t].text == "{") ++ed;
                    else if ((toks[t].text == ")" || toks[t].text == "]" || toks[t].text == "}") && ed > 0) --ed;
                    else if (ed == 0 && toks[t].text == "=") { eq_pos = t; break; }
                  }
                  if (eq_pos < pe) {
                    if (!after_star) seen_default = true;
                    if (eq_pos + 1 < pe && (toks[eq_pos + 1].text == "[" || toks[eq_pos + 1].text == "{")) {
                      add_diag(rep.warnings, max_diags, toks[eq_pos + 1].line, toks[eq_pos + 1].col,
                               "mutable default argument for '" + pname + "'");
                    }
                  } else if (seen_default && !is_star && !after_star) {
                    add_diag(rep.errors, max_diags, toks[pcur].line, toks[pcur].col,
                             "non-default argument '" + pname + "' follows default argument");
                  }
                }
              }
              ps = (pe < rp) ? pe + 1 : rp;
            }
          }
        }
        // Collect `for x, y in ...` targets, `with ... as x`, `except E as e`
        if (head == "for") {
          for (size_t k = idx + 1; k < static_cast<size_t>(top_colon_idx) && toks[k].text != "in"; ++k) {
            if (toks[k].kind == PyTokKind::Ident) next_scope_defs.insert(toks[k].text);
          }
        } else if (head == "with" || head == "except") {
          for (size_t k = idx + 1; k + 1 < static_cast<size_t>(top_colon_idx); ++k) {
            if (toks[k].text == "as" && toks[k + 1].kind == PyTokKind::Ident) {
              next_scope_defs.insert(toks[k + 1].text);
            }
          }
        }

        const bool one_liner = (static_cast<size_t>(top_colon_idx) + 1 < toks.size());
        if (!one_liner) {
          expect_indent = true;
          expect_indent_line = ll.line;
          next_is_func = (head == "def");
          next_is_loop = (head == "for" || head == "while");
          next_is_class = (head == "class");
        } else {
          for (const auto& dname : next_scope_defs) scopes.back().defs.insert(dname);
          next_scope_defs.clear();
        }
      }
    }

    // Collect local bindings: assignment targets (`x = ...`, `x, y = ...`, `x: T = ...`), `:=`, `global`/`nonlocal`, comprehension `for v in`
    if (head == "global" || head == "nonlocal") {
      for (size_t k = idx + 1; k < toks.size(); ++k) {
        if (toks[k].kind == PyTokKind::Ident) scopes.back().defs.insert(toks[k].text);
      }
    }
    // Assignment LHS before top-level '=' (not inside def/if/for/while)
    if (!is_kw_head) {
      int d = 0;
      size_t eq_idx = toks.size();
      for (size_t k = 0; k < toks.size(); ++k) {
        if (toks[k].text == "(" || toks[k].text == "[" || toks[k].text == "{") ++d;
        else if ((toks[k].text == ")" || toks[k].text == "]" || toks[k].text == "}") && d > 0) --d;
        else if (d == 0 && (toks[k].text == "=" || toks[k].text == ":")) {
          if (toks[k].text == "=" || (toks[k].text == ":" && k == 1 && toks[0].kind == PyTokKind::Ident)) {
            eq_idx = k;
            break;
          }
        }
      }
      if (eq_idx < toks.size()) {
        for (size_t k = 0; k < eq_idx; ++k) {
          if (toks[k].kind == PyTokKind::Ident) {
            const bool is_attr = (k > 0 && toks[k - 1].text == ".");
            const bool is_sub = (k + 1 < eq_idx && (toks[k + 1].text == "." || toks[k + 1].text == "["));
            if (!is_attr && !is_sub) scopes.back().defs.insert(toks[k].text);
          }
        }
      }
    }
    // Inline walrus `x :=`, lambda args, comprehension `for x, y in`
    std::unordered_set<std::string> line_local_defs;
    for (size_t k = 0; k < toks.size(); ++k) {
      if (toks[k].text == ":=" && k > 0 && toks[k - 1].kind == PyTokKind::Ident) {
        scopes.back().defs.insert(toks[k - 1].text);
      }
      if (toks[k].text == "lambda") {
        for (size_t m = k + 1; m < toks.size() && toks[m].text != ":"; ++m) {
          if (toks[m].kind == PyTokKind::Ident) line_local_defs.insert(toks[m].text);
        }
      }
      if (toks[k].text == "for") {
        for (size_t m = k + 1; m < toks.size() && toks[m].text != "in"; ++m) {
          if (toks[m].kind == PyTokKind::Ident) line_local_defs.insert(toks[m].text);
        }
      }
    }

    // Undefined identifier check (skip imports, decorators, keyword-args `f(key=val)`, attributes `obj.attr`, def/class names, type hints after `->`)
    if (head != "import" && head != "from" && toks[0].text != "@") {
      bool in_def_sig = (head == "def" || head == "class");
      int pdepth = 0;
      for (size_t k = 0; k < toks.size(); ++k) {
        if (toks[k].text == "(" || toks[k].text == "[" || toks[k].text == "{") ++pdepth;
        else if ((toks[k].text == ")" || toks[k].text == "]" || toks[k].text == "}") && pdepth > 0) --pdepth;
        if (toks[k].kind != PyTokKind::Ident) continue;
        if (in_def_sig && top_colon_idx >= 0 && k <= static_cast<size_t>(top_colon_idx)) continue;
        if (k > 0 && toks[k - 1].text == ".") continue;                         // attribute
        if (pdepth > 0 && k + 1 < toks.size() && toks[k + 1].text == "=") continue; // keyword arg
        if (k + 1 < toks.size() && toks[k + 1].text == ":" && pdepth > 0) continue; // dict / slice
        if (k > 0 && (toks[k - 1].text == "->" || toks[k - 1].text == ":")) continue; // type annotation
        const std::string& nm = toks[k].text;
        if (!is_defined_in_scopes(scopes, nm) && !line_local_defs.count(nm)) {
          add_diag(rep.warnings, max_diags, toks[k].line, toks[k].col,
                   "possibly undefined name '" + nm + "'");
        }
      }
    }
  }

  if (expect_indent) {
    add_diag(rep.errors, max_diags, expect_indent_line, 1, "expected indented block at end of file");
  }

  rep.summary = "defs=" + std::to_string(def_count) + ", lines=" + std::to_string(total_lines);
  return rep;
}

} // namespace verify_detail
} // namespace coproc
