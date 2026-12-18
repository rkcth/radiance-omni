// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Offline deterministic static C/C++ and JS/TS verifiers for <verify>.
// SPDX-License-Identifier: Apache-2.0
#include "verify_internal.hpp"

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
using text_detail::is_ascii_space;

struct Brk {
  char ch;
  size_t line;
  size_t col;
};

char match_close(char open) noexcept {
  if (open == '(') return ')';
  if (open == '[') return ']';
  if (open == '{') return '}';
  return '\0';
}

bool is_id_start(unsigned char c) noexcept {
  return is_ascii_alpha(c) || c == '_' || c == '$';
}
bool is_id_cont(unsigned char c) noexcept {
  return is_id_start(c) || is_ascii_digit(c);
}

} // namespace

// ===================================================================== C / C++

VerifyReport verify_cpp(std::string_view src, size_t max_diags, Exec& exec) {
  VerifyReport rep;
  std::vector<Brk> brks;
  std::vector<size_t> pp_if_lines;
  size_t line = 1, col = 1;
  bool at_line_start = true;
  bool in_switch_pending = false;
  struct SwitchFrame {
    size_t brace_depth = 0;
    std::unordered_set<std::string> cases;
  };
  std::vector<SwitchFrame> switches;

  auto advance = [&](size_t& idx) {
    if (src[idx] == '\n') {
      ++line;
      col = 1;
      at_line_start = true;
    } else {
      ++col;
      if (src[idx] != ' ' && src[idx] != '\t' && src[idx] != '\r') at_line_start = false;
    }
    ++idx;
  };

  // Track recent identifier for `if (...)` assignment check & `switch`/`case`.
  std::string last_ident;
  size_t i = 0;
  while (i < src.size()) {
    ErrorCode ec = checkpoint(exec, 1);
    if (ec != ErrorCode::Ok) { rep.abort_code = ec; return rep; }

    char c = src[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      advance(i);
      continue;
    }

    // Line comment
    if (c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
      while (i < src.size() && src[i] != '\n') advance(i);
      continue;
    }
    // Block comment
    if (c == '/' && i + 1 < src.size() && src[i + 1] == '*') {
      size_t sl = line, sc = col;
      advance(i); advance(i);
      bool closed = false;
      while (i + 1 < src.size()) {
        ErrorCode cec = checkpoint(exec, 1);
        if (cec != ErrorCode::Ok) { rep.abort_code = cec; return rep; }
        if (src[i] == '*' && src[i + 1] == '/') {
          advance(i); advance(i);
          closed = true;
          break;
        }
        advance(i);
      }
      if (!closed) {
        add_diag(rep.errors, max_diags, sl, sc, "unterminated block comment /*");
        break;
      }
      continue;
    }

    // Preprocessor directives at start of line
    if (at_line_start && c == '#') {
      size_t sl = line, sc = col;
      advance(i);
      while (i < src.size() && (src[i] == ' ' || src[i] == '\t')) advance(i);
      size_t ds = i;
      while (i < src.size() && is_ascii_alpha(static_cast<unsigned char>(src[i]))) advance(i);
      std::string_view dir = src.substr(ds, i - ds);
      if (dir == "if" || dir == "ifdef" || dir == "ifndef") {
        pp_if_lines.push_back(sl);
      } else if (dir == "elif" || dir == "else") {
        if (pp_if_lines.empty()) {
          add_diag(rep.errors, max_diags, sl, sc, "#" + std::string(dir) + " without matching #if");
        }
      } else if (dir == "endif") {
        if (pp_if_lines.empty()) {
          add_diag(rep.errors, max_diags, sl, sc, "#endif without matching #if");
        } else {
          pp_if_lines.pop_back();
        }
      } else if (dir == "pragma") {
        /* OMNI-ONLY (G4.3): Flag `#pragma once` in a .cpp translation unit
         * (`-Werror=pragma-once-outside-header`) as a WARN diagnostic with 0% FP on valid .cpp. */
        size_t p = i;
        while (p < src.size() && (src[p] == ' ' || src[p] == '\t')) ++p;
        size_t ps = p;
        while (p < src.size() && is_ascii_alpha(static_cast<unsigned char>(src[p]))) ++p;
        std::string_view pword = src.substr(ps, p - ps);
        if (pword == "once" &&
            (p >= src.size() || src[p] == ' ' || src[p] == '\t' || src[p] == '\r' ||
             src[p] == '\n' || src[p] == '/')) {
          add_diag(rep.warnings, max_diags, sl, sc,
                   "#pragma once in main source file (-Werror=pragma-once-outside-header); remove for .cpp translation units");
        }
      }
      // Consume rest of logical preprocessor line (handling backslash continuation)
      while (i < src.size() && src[i] != '\n') {
        if (src[i] == '\\' && i + 1 < src.size() && src[i + 1] == '\n') {
          advance(i); advance(i);
        } else if (src[i] == '\\' && i + 2 < src.size() && src[i + 1] == '\r' && src[i + 2] == '\n') {
          advance(i); advance(i); advance(i);
        } else {
          advance(i);
        }
      }
      continue;
    }

    // C++ raw string literal R"delim(...)delim"
    if (c == 'R' && i + 1 < src.size() && src[i + 1] == '"') {
      size_t sl = line, sc = col;
      advance(i); advance(i);
      std::string delim;
      bool delim_ok = false;
      while (i < src.size() && delim.size() <= 16) {
        if (src[i] == '(') { advance(i); delim_ok = true; break; }
        if (src[i] == '\n' || src[i] == ' ' || src[i] == ')' || src[i] == '\\') break;
        delim.push_back(src[i]);
        advance(i);
      }
      if (!delim_ok) {
        add_diag(rep.errors, max_diags, sl, sc, "malformed C++ raw string delimiter");
        continue;
      }
      std::string end_seq = ")" + delim + "\"";
      size_t found = src.find(end_seq, i);
      if (found == std::string_view::npos) {
        add_diag(rep.errors, max_diags, sl, sc, "unterminated C++ raw string literal");
        break;
      }
      while (i < found + end_seq.size()) advance(i);
      last_ident.clear();
      continue;
    }

    // Numeric literal (including C++14+ digit separators like `0x8000'0000u`, `1'000'000`, `3.14e-5f`)
    if (is_ascii_digit(static_cast<unsigned char>(c))) {
      while (i < src.size()) {
        unsigned char nc = static_cast<unsigned char>(src[i]);
        if (is_ascii_alpha(nc) || is_ascii_digit(nc) || nc == '_' || nc == '.') {
          if ((nc == 'e' || nc == 'E' || nc == 'p' || nc == 'P') && i + 1 < src.size() &&
              (src[i + 1] == '+' || src[i + 1] == '-')) {
            advance(i);
          }
          advance(i);
        } else if (nc == '\'' && i + 1 < src.size() &&
                   (is_ascii_digit(static_cast<unsigned char>(src[i + 1])) ||
                    is_ascii_alpha(static_cast<unsigned char>(src[i + 1])))) {
          advance(i);
        } else {
          break;
        }
      }
      last_ident.clear();
      continue;
    }

    // String or char literal
    if (c == '"' || c == '\'') {
      size_t sl = line, sc = col;
      char q = c;
      advance(i);
      bool closed = false;
      while (i < src.size()) {
        ErrorCode sec = checkpoint(exec, 1);
        if (sec != ErrorCode::Ok) { rep.abort_code = sec; return rep; }
        if (src[i] == '\\' && i + 1 < src.size()) {
          advance(i); advance(i);
          continue;
        }
        if (src[i] == '\n') {
          add_diag(rep.errors, max_diags, sl, sc,
                   q == '"' ? "unterminated string literal" : "unterminated char literal");
          break;
        }
        if (src[i] == q) {
          advance(i);
          closed = true;
          break;
        }
        advance(i);
      }
      if (!closed && i >= src.size()) {
        add_diag(rep.errors, max_diags, sl, sc,
                 q == '"' ? "unterminated string literal" : "unterminated char literal");
      }
      last_ident.clear();
      continue;
    }

    // Identifier / keyword
    if (is_ascii_alpha(static_cast<unsigned char>(c)) || c == '_') {
      size_t s = i;
      while (i < src.size() && (is_ascii_alpha(static_cast<unsigned char>(src[i])) ||
                                is_ascii_digit(static_cast<unsigned char>(src[i])) ||
                                src[i] == '_')) {
        advance(i);
      }
      std::string word(src.substr(s, i - s));
      if (word == "switch") {
        in_switch_pending = true;
      } else if (word == "case" && !switches.empty()) {
        // Capture simple constant label up to ':'
        size_t p = i;
        while (p < src.size() && (src[p] == ' ' || src[p] == '\t')) ++p;
        size_t ls = p;
        while (p < src.size() && src[p] != ':' && src[p] != '\n' && src[p] != ';') ++p;
        if (p < src.size() && src[p] == ':' && p > ls) {
          std::string lbl(src.substr(ls, p - ls));
          while (!lbl.empty() && (lbl.back() == ' ' || lbl.back() == '\t')) lbl.pop_back();
          if (!lbl.empty() && !switches.back().cases.insert(lbl).second) {
            add_diag(rep.errors, max_diags, line, col, "duplicate switch case '" + lbl + "'");
          }
        }
      }
      last_ident = std::move(word);
      continue;
    }

    // Check `if (a = b)` assignment warning (single `=` at paren depth 1 inside `if (...)`)
    if (c == '(' && (last_ident == "if" || last_ident == "while")) {
      const bool double_paren = (i + 1 < src.size() && src[i + 1] == '(');
      if (!double_paren) {
        // Lightweight lookahead within balanced parens for bare `=`
        int d = 1;
        size_t p = i + 1;
        size_t pl = line, pc = col + 1;
        bool in_s = false;
        char sq = 0;
        while (p < src.size() && d > 0) {
          char ch = src[p];
          if (in_s) {
            if (ch == '\\' && p + 1 < src.size()) { p += 2; pc += 2; continue; }
            if (ch == sq) in_s = false;
          } else {
            if (ch == '"' || ch == '\'') { in_s = true; sq = ch; }
            else if (ch == '(') ++d;
            else if (ch == ')') --d;
            else if (d == 1 && ch == '=') {
              char prev = (p > 0) ? src[p - 1] : '\0';
              char next = (p + 1 < src.size()) ? src[p + 1] : '\0';
              if (prev != '=' && prev != '!' && prev != '<' && prev != '>' &&
                  prev != '+' && prev != '-' && prev != '*' && prev != '/' &&
                  prev != '%' && prev != '&' && prev != '|' && prev != '^' &&
                  next != '=') {
                // Skip C++17 `if (auto x = ...; cond)`
                size_t scan = p + 1;
                int sd = 1;
                bool has_semi = false;
                while (scan < src.size() && sd > 0) {
                  if (src[scan] == '(') ++sd;
                  else if (src[scan] == ')') --sd;
                  else if (sd == 1 && src[scan] == ';') { has_semi = true; break; }
                  ++scan;
                }
                if (!has_semi) {
                  add_diag(rep.warnings, max_diags, pl, pc,
                           "assignment '=' in '" + last_ident + "' condition (wrap in ((...)) if intentional)");
                }
              }
            }
          }
          if (ch == '\n') { ++pl; pc = 1; } else ++pc;
          ++p;
        }
      }
    }

    if (c == '(' || c == '[' || c == '{') {
      brks.push_back(Brk{c, line, col});
      if (c == '{' && in_switch_pending) {
        switches.push_back(SwitchFrame{brks.size(), {}});
        in_switch_pending = false;
      }
      last_ident.clear();
      advance(i);
      continue;
    }
    if (c == ')' || c == ']' || c == '}') {
      if (c == '}' && !switches.empty() && brks.size() == switches.back().brace_depth) {
        switches.pop_back();
      }
      if (brks.empty()) {
        add_diag(rep.errors, max_diags, line, col, std::string("unmatched closing '") + c + "'");
      } else if (match_close(brks.back().ch) != c) {
        add_diag(rep.errors, max_diags, line, col,
                 std::string("mismatched '") + c + "' closing '" + brks.back().ch +
                 "' from L" + std::to_string(brks.back().line));
        brks.pop_back();
      } else {
        brks.pop_back();
      }
      last_ident.clear();
      advance(i);
      continue;
    }

    last_ident.clear();
    advance(i);
  }

  for (const auto& b : brks) {
    add_diag(rep.errors, max_diags, b.line, b.col, std::string("unclosed '") + b.ch + "'");
  }
  for (size_t pl : pp_if_lines) {
    add_diag(rep.errors, max_diags, pl, 1, "unclosed preprocessor #if/#ifdef/#ifndef");
  }
  rep.summary = "lines=" + std::to_string(line);
  return rep;
}

// ===================================================================== JS / TS

VerifyReport verify_js_ts(std::string_view src, bool is_ts, size_t max_diags, Exec& exec) {
  (void)is_ts;
  VerifyReport rep;
  std::vector<Brk> brks;
  // Track template-literal expression nesting: each entry is the brace depth
  // at which `${` opened so its matching `}` resumes scanning the template literal.
  std::vector<size_t> tmpl_brace_depths;
  std::vector<std::unordered_set<std::string>> block_decls(1);
  size_t line = 1, col = 1;

  auto advance = [&](size_t& idx) {
    if (src[idx] == '\n') { ++line; col = 1; }
    else { ++col; }
    ++idx;
  };

  auto scan_template = [&](size_t& idx, size_t start_l, size_t start_c) -> bool {
    // Returns true if paused inside `${...}`, false if closed or EOF.
    while (idx < src.size()) {
      ErrorCode tec = checkpoint(exec, 1);
      if (tec != ErrorCode::Ok) { rep.abort_code = tec; return false; }
      if (src[idx] == '\\' && idx + 1 < src.size()) {
        advance(idx); advance(idx);
        continue;
      }
      if (src[idx] == '`') {
        advance(idx);
        return false;
      }
      if (src[idx] == '$' && idx + 1 < src.size() && src[idx + 1] == '{') {
        advance(idx);
        brks.push_back(Brk{'{', line, col});
        tmpl_brace_depths.push_back(brks.size());
        block_decls.emplace_back();
        advance(idx);
        return true;
      }
      advance(idx);
    }
    add_diag(rep.errors, max_diags, start_l, start_c, "unterminated template literal");
    return false;
  };

  // Track `const`/`let` declarations inside current block
  std::string pending_decl; // "const" or "let"
  size_t pending_decl_line = 1, pending_decl_col = 1;
  bool in_for_paren = false;
  size_t for_paren_depth = 0;

  size_t i = 0;
  while (i < src.size()) {
    ErrorCode ec = checkpoint(exec, 1);
    if (ec != ErrorCode::Ok) { rep.abort_code = ec; return rep; }

    char c = src[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      advance(i);
      continue;
    }

    if (c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
      while (i < src.size() && src[i] != '\n') advance(i);
      continue;
    }
    if (c == '/' && i + 1 < src.size() && src[i + 1] == '*') {
      size_t sl = line, sc = col;
      advance(i); advance(i);
      bool closed = false;
      while (i + 1 < src.size()) {
        ErrorCode cec = checkpoint(exec, 1);
        if (cec != ErrorCode::Ok) { rep.abort_code = cec; return rep; }
        if (src[i] == '*' && src[i + 1] == '/') {
          advance(i); advance(i); closed = true; break;
        }
        advance(i);
      }
      if (!closed) {
        add_diag(rep.errors, max_diags, sl, sc, "unterminated block comment /*");
        break;
      }
      continue;
    }

    if (c == '"' || c == '\'') {
      size_t sl = line, sc = col;
      char q = c;
      advance(i);
      bool closed = false;
      while (i < src.size()) {
        ErrorCode sec = checkpoint(exec, 1);
        if (sec != ErrorCode::Ok) { rep.abort_code = sec; return rep; }
        if (src[i] == '\\' && i + 1 < src.size()) { advance(i); advance(i); continue; }
        if (src[i] == '\n') {
          add_diag(rep.errors, max_diags, sl, sc, "unterminated string literal");
          break;
        }
        if (src[i] == q) { advance(i); closed = true; break; }
        advance(i);
      }
      if (!closed && i >= src.size()) {
        add_diag(rep.errors, max_diags, sl, sc, "unterminated string literal");
      }
      continue;
    }

    if (c == '`') {
      size_t sl = line, sc = col;
      advance(i);
      scan_template(i, sl, sc);
      if (rep.abort_code != ErrorCode::Ok) return rep;
      continue;
    }

    if (is_id_start(static_cast<unsigned char>(c))) {
      size_t sl = line, sc = col, s = i;
      while (i < src.size() && is_id_cont(static_cast<unsigned char>(src[i]))) advance(i);
      std::string word(src.substr(s, i - s));
      if (word == "for") {
        in_for_paren = true;
      } else if (word == "const" || word == "let") {
        pending_decl = word;
        pending_decl_line = sl;
        pending_decl_col = sc;
      } else if (!pending_decl.empty()) {
        // Simple identifier binding: `const x = ...` or `const x: T = ...`
        if (!in_for_paren && !block_decls.back().insert(word).second) {
          add_diag(rep.errors, max_diags, sl, sc,
                   "duplicate '" + pending_decl + "' declaration of '" + word + "' in same scope");
        }
        if (pending_decl == "const" && !in_for_paren) {
          // Verify `=` appears before `;` or newline (skipping optional TS `: Type`)
          size_t p = i;
          bool found_eq = false;
          int td = 0;
          while (p < src.size()) {
            char ch = src[p];
            if (ch == '(' || ch == '[' || ch == '{' || ch == '<') ++td;
            else if ((ch == ')' || ch == ']' || ch == '}' || ch == '>') && td > 0) --td;
            else if (td == 0 && ch == '=' && (p + 1 >= src.size() || src[p + 1] != '>')) {
              found_eq = true; break;
            } else if (td == 0 && (ch == ';' || ch == '\n')) {
              break;
            }
            ++p;
          }
          if (!found_eq) {
            add_diag(rep.errors, max_diags, pending_decl_line, pending_decl_col,
                     "'const " + word + "' declaration missing initializer");
          }
        }
        pending_decl.clear();
      }
      continue;
    }

    if (c == '(' || c == '[' || c == '{') {
      brks.push_back(Brk{c, line, col});
      if (c == '(' && in_for_paren && for_paren_depth == 0) {
        for_paren_depth = brks.size();
      }
      if (c == '{') {
        block_decls.emplace_back();
      }
      pending_decl.clear();
      advance(i);
      continue;
    }

    if (c == ')' || c == ']' || c == '}') {
      if (c == ')' && in_for_paren && brks.size() == for_paren_depth) {
        in_for_paren = false;
        for_paren_depth = 0;
      }
      if (c == '}' && !tmpl_brace_depths.empty() && brks.size() == tmpl_brace_depths.back()) {
        tmpl_brace_depths.pop_back();
        brks.pop_back();
        if (block_decls.size() > 1) block_decls.pop_back();
        size_t tl = line, tc = col;
        advance(i);
        scan_template(i, tl, tc);
        if (rep.abort_code != ErrorCode::Ok) return rep;
        continue;
      }
      if (c == '}' && block_decls.size() > 1) {
        block_decls.pop_back();
      }
      if (brks.empty()) {
        add_diag(rep.errors, max_diags, line, col, std::string("unmatched closing '") + c + "'");
      } else if (match_close(brks.back().ch) != c) {
        add_diag(rep.errors, max_diags, line, col,
                 std::string("mismatched '") + c + "' closing '" + brks.back().ch +
                 "' from L" + std::to_string(brks.back().line));
        brks.pop_back();
      } else {
        brks.pop_back();
      }
      pending_decl.clear();
      advance(i);
      continue;
    }

    if (c == ';') pending_decl.clear();
    advance(i);
  }

  for (const auto& b : brks) {
    add_diag(rep.errors, max_diags, b.line, b.col, std::string("unclosed '") + b.ch + "'");
  }
  rep.summary = "lines=" + std::to_string(line);
  return rep;
}

} // namespace verify_detail
} // namespace coproc
