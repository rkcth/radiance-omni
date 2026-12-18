/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * inline_extract.cpp — Zero-TTFT linear O(N) Markdown fenced code block extractor.
 */
#include <coproc/inline_extract.hpp>

#include "ts_workbench.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace coproc {
namespace {

std::string_view trim_sv(std::string_view s) noexcept {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string default_ext_for_lang(std::string_view lang) {
  ts_wb::TsLang tl = ts_wb::lang_from_name(lang);
  switch (tl) {
    case ts_wb::TsLang::Rust: return "rs";
    case ts_wb::TsLang::C: return "c";
    case ts_wb::TsLang::Cpp: return "cpp";
    case ts_wb::TsLang::TypeScript: return "ts";
    case ts_wb::TsLang::Tsx: return "tsx";
    case ts_wb::TsLang::JavaScript: return "js";
    case ts_wb::TsLang::Go: return "go";
    case ts_wb::TsLang::Python: return "py";
    case ts_wb::TsLang::Java: return "java";
    case ts_wb::TsLang::CSharp: return "cs";
    case ts_wb::TsLang::Lua: return "lua";
    case ts_wb::TsLang::Unknown: break;
  }
  if (lang == "sql" || lang == "sqlite" || lang == "sqlite3") return "sql";
  if (lang == "xml" || lang == "musicxml" || lang == "mxml") return "xml";
  if (lang == "json") return "json";
  return "txt";
}

bool is_safe_inline_path(std::string_view p) noexcept {
  if (p.empty() || p.size() > 200) return false;
  if (p.find('\0') != std::string_view::npos || p.find("..") != std::string_view::npos) {
    return false;
  }
  for (unsigned char c : p) {
    if (c < 0x20 || c >= 0x7f || c == '"' || c == '\'' || c == '<' || c == '>') return false;
  }
  return true;
}

std::string sanitize_path(std::string_view raw) {
  raw = trim_sv(raw);
  if (raw.size() >= 2 &&
      ((raw.front() == '"' && raw.back() == '"') ||
       (raw.front() == '\'' && raw.back() == '\'') ||
       (raw.front() == '`' && raw.back() == '`'))) {
    raw = raw.substr(1, raw.size() - 2);
  }
  while (!raw.empty() && (raw.front() == '/' || raw.front() == '\\')) raw.remove_prefix(1);
  if (!is_safe_inline_path(raw)) return {};
  return std::string(raw);
}

void parse_fence_info(std::string_view info, std::string& lang_out, std::string& path_out) {
  info = trim_sv(info);
  lang_out.clear();
  path_out.clear();
  if (info.empty()) return;

  // Tokenize first token vs rest
  size_t sp = 0;
  while (sp < info.size() && !std::isspace(static_cast<unsigned char>(info[sp]))) ++sp;
  std::string_view first = info.substr(0, sp);
  std::string_view rest = trim_sv(info.substr(sp));

  // Form 1: `lang:path/to/file.rs`
  size_t colon = first.find(':');
  if (colon != std::string_view::npos && colon > 0 && colon + 1 < first.size()) {
    lang_out = std::string(first.substr(0, colon));
    path_out = sanitize_path(first.substr(colon + 1));
    return;
  }

  lang_out = std::string(first);
  if (!rest.empty()) {
    // Form 2: `lang title="foo.py"` or `lang file=foo.py` or `lang path/to/foo.rs`
    if (rest.rfind("title=", 0) == 0) {
      path_out = sanitize_path(rest.substr(6));
    } else if (rest.rfind("file=", 0) == 0) {
      path_out = sanitize_path(rest.substr(5));
    } else if (rest.rfind("path=", 0) == 0) {
      path_out = sanitize_path(rest.substr(5));
    } else {
      size_t r_sp = 0;
      while (r_sp < rest.size() && !std::isspace(static_cast<unsigned char>(rest[r_sp]))) ++r_sp;
      std::string_view tok = rest.substr(0, r_sp);
      if (tok.find('.') != std::string_view::npos || tok.find('/') != std::string_view::npos) {
        path_out = sanitize_path(tok);
      }
    }
  }
}

std::string path_hint_from_prev_line(std::string_view line) {
  line = trim_sv(line);
  if (line.empty() || line.size() > 240) return {};
  // Patterns: `File: `src/foo.rs``, `// file: src/foo.rs`, `# file: foo.py`, `` `src/foo.rs`: ``
  auto check_prefix = [&](std::string_view pfx) -> std::string {
    if (line.size() <= pfx.size()) return {};
    for (size_t i = 0; i < pfx.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(line[i])) !=
          std::tolower(static_cast<unsigned char>(pfx[i]))) {
        return {};
      }
    }
    std::string_view rest = trim_sv(line.substr(pfx.size()));
    if (!rest.empty() && rest.back() == ':') rest.remove_suffix(1);
    return sanitize_path(rest);
  };
  for (std::string_view pfx : {"file:", "// file:", "# file:", "path:"}) {
    std::string p = check_prefix(pfx);
    if (!p.empty() && (p.find('.') != std::string::npos || p.find('/') != std::string::npos)) {
      return p;
    }
  }
  return {};
}

} // namespace

void extract_fenced_blocks_into(std::string_view text,
                                InlineExtractResult& acc,
                                const InlineExtractLimits& lim) {
  size_t total_bytes = 0;
  for (const auto& f : acc.files) total_bytes += f.content.size();

  size_t pos = 0;
  std::string_view prev_line;
  while (pos < text.size()) {
    size_t nl = text.find('\n', pos);
    size_t line_end = (nl == std::string_view::npos) ? text.size() : nl;
    std::string_view line = text.substr(pos, line_end - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    size_t next_pos = (nl == std::string_view::npos) ? text.size() : (nl + 1);

    std::string_view trimmed = trim_sv(line);
    if (trimmed.size() >= 3 && (trimmed.substr(0, 3) == "```" || trimmed.substr(0, 3) == "~~~")) {
      const char fence_ch = trimmed[0];
      size_t fence_len = 0;
      while (fence_len < trimmed.size() && trimmed[fence_len] == fence_ch) ++fence_len;
      std::string_view info = trimmed.substr(fence_len);

      // Scan forward to matching closing fence.
      size_t body_start = next_pos;
      size_t scan = body_start;
      size_t body_end = text.size();
      bool found_close = false;
      while (scan < text.size()) {
        size_t cnl = text.find('\n', scan);
        size_t cl_end = (cnl == std::string_view::npos) ? text.size() : cnl;
        std::string_view cline = text.substr(scan, cl_end - scan);
        if (!cline.empty() && cline.back() == '\r') cline.remove_suffix(1);
        std::string_view ctrim = trim_sv(cline);
        size_t c_cnt = 0;
        while (c_cnt < ctrim.size() && ctrim[c_cnt] == fence_ch) ++c_cnt;
        if (c_cnt >= fence_len && trim_sv(ctrim.substr(c_cnt)).empty()) {
          body_end = scan;
          next_pos = (cnl == std::string_view::npos) ? text.size() : (cnl + 1);
          found_close = true;
          break;
        }
        scan = (cnl == std::string_view::npos) ? text.size() : (cnl + 1);
      }

      if (found_close && body_end > body_start) {
        std::string lang, path;
        parse_fence_info(info, lang, path);
        if (path.empty()) path = path_hint_from_prev_line(prev_line);

        // Normalize language if inferred from path.
        ts_wb::TsLang tl = ts_wb::lang_from_name(lang);
        if (tl == ts_wb::TsLang::Unknown && !path.empty()) {
          tl = ts_wb::lang_from_path(path);
          if (tl != ts_wb::TsLang::Unknown) {
            lang = std::string(ts_wb::lang_canonical(tl));
          }
        } else if (tl != ts_wb::TsLang::Unknown) {
          lang = std::string(ts_wb::lang_canonical(tl));
        }

        // Only index code-like blocks (known tree-sitter language, explicit path, or sql/xml/json).
        const bool code_like =
            (tl != ts_wb::TsLang::Unknown) || !path.empty() ||
            lang == "sql" || lang == "sqlite" || lang == "xml" || lang == "musicxml" || lang == "json";
        if (code_like) {
          std::string_view body = text.substr(body_start, body_end - body_start);
          if (acc.files.size() >= lim.max_files) {
            acc.truncated = true;
          } else {
            size_t avail_total =
                (total_bytes < lim.max_total_bytes) ? (lim.max_total_bytes - total_bytes) : 0u;
            if (avail_total == 0) {
              acc.truncated = true;
            } else {
              size_t take = std::min({body.size(), lim.max_file_bytes, avail_total});
              if (take < body.size()) acc.truncated = true;
              if (path.empty()) {
                path = "inline_" + std::to_string(acc.files.size() + 1) + "." +
                       default_ext_for_lang(lang);
              }
              InlineFile f;
              f.path = std::move(path);
              f.lang = std::move(lang);
              f.content.assign(body.data(), take);
              total_bytes += f.content.size();
              acc.files.push_back(std::move(f));
            }
          }
        }
      }
      prev_line = {};
      pos = next_pos;
      continue;
    }

    if (!trimmed.empty()) prev_line = trimmed;
    pos = next_pos;
  }
}

} // namespace coproc
