// coproc_proto — Co-Processor #1: <sym> local read-only codebase index.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/sym_coproc.hpp>
#include <coproc/cos_bus_abi_v1.h>

#include "sym_sigs.hpp"
#include "ts_workbench.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <filesystem>
#include <set>
#include <sstream>
#include <system_error>
#include <unordered_set>

namespace coproc {
namespace {
namespace fs = std::filesystem;

constexpr size_t kFindTopK = 8;
constexpr size_t kCallersTopK = 16;
constexpr size_t kImportsListCap = 32;
constexpr size_t kSnippetMaxChars = 96;

struct ScopedFd {
  int fd = -1;
  ScopedFd() = default;
  explicit ScopedFd(int f) : fd(f) {}
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ScopedFd(ScopedFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
  ScopedFd& operator=(ScopedFd&& o) noexcept {
    if (this != &o) {
      if (fd >= 0) ::close(fd);
      fd = o.fd;
      o.fd = -1;
    }
    return *this;
  }
  bool valid() const { return fd >= 0; }
};

bool is_source_extension(std::string_view ext) {
  static constexpr std::string_view kExts[] = {
      ".ts", ".tsx", ".js", ".jsx", ".py", ".h", ".hh", ".hpp", ".hxx",
      ".c", ".cc", ".cpp", ".cxx", ".hip", ".rs", ".go", ".java", ".cs", ".lua"};
  for (auto e : kExts) {
    if (ext == e) return true;
  }
  return false;
}

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() &&
         s.substr(s.size() - suffix.size()) == suffix;
}

std::string trim(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

bool is_ident_start(char c) {
  return std::isalpha(static_cast<unsigned char>(c)) || c == '_' || c == '$';
}

bool is_ident_char(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$';
}

std::string take_ident(std::string_view s, size_t& pos) {
  if (pos >= s.size() || !is_ident_start(s[pos])) return {};
  const size_t b = pos;
  while (pos < s.size() && is_ident_char(s[pos])) ++pos;
  return std::string(s.substr(b, pos - b));
}

std::string signature_line(std::string_view line) {
  std::string s = trim(line);
  while (!s.empty() && (s.back() == '{' || s.back() == ' ' || s.back() == '\t')) {
    s.pop_back();
  }
  return s;
}

std::string normalize_rel_path(std::string_view raw) {
  if (raw.empty() || raw.find('\0') != std::string_view::npos) return {};
  std::string p(raw);
  for (char& c : p) {
    if (c == '\\') c = '/';
  }
  if (!p.empty() && p.front() == '/') return {};
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= p.size()) {
    const size_t slash = p.find('/', start);
    const std::string_view seg =
        (slash == std::string_view::npos)
            ? std::string_view(p).substr(start)
            : std::string_view(p).substr(start, slash - start);
    if (!seg.empty()) {
      if (seg == "." || seg == "..") return {};
      parts.emplace_back(seg);
    }
    if (slash == std::string_view::npos) break;
    start = slash + 1;
  }
  if (parts.empty()) return {};
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out.push_back('/');
    out.append(parts[i]);
  }
  return out;
}

// Opens a relative path strictly beneath root_fd using O_NOFOLLOW on every
// component, verifies S_ISREG, checks st_size <= max_bytes, and performs a
// strictly bounded read() loop so TOCTOU symlink swaps, FIFOs, and concurrent
// file growth past max_bytes can never escape or OOM.
bool read_confined_file(int root_fd, std::string_view rel_path,
                        size_t max_bytes, std::string& out, dev_t& dev_out,
                        ino_t& ino_out, bool& not_found) {
  out.clear();
  not_found = false;
  if (root_fd < 0 || rel_path.empty() ||
      rel_path.find('\0') != std::string_view::npos) {
    return false;
  }
  std::vector<std::string> segs;
  size_t start = 0;
  while (start <= rel_path.size()) {
    const size_t slash = rel_path.find('/', start);
    const std::string_view seg =
        (slash == std::string_view::npos)
            ? rel_path.substr(start)
            : rel_path.substr(start, slash - start);
    if (seg.empty() || seg == "." || seg == "..") return false;
    segs.emplace_back(seg);
    if (slash == std::string_view::npos) break;
    start = slash + 1;
  }
  if (segs.empty()) return false;

  int cur_fd = root_fd;
  ScopedFd owned_dir;
  for (size_t i = 0; i + 1 < segs.size(); ++i) {
    const int next_fd =
        ::openat(cur_fd, segs[i].c_str(),
                 O_RDONLY | O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC);
    if (next_fd < 0) {
      if (errno == ENOENT || errno == ENOTDIR) not_found = true;
      return false;
    }
    owned_dir = ScopedFd(next_fd);
    cur_fd = owned_dir.fd;
  }

  ScopedFd file_fd(::openat(cur_fd, segs.back().c_str(),
                            O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
  if (!file_fd.valid()) {
    if (errno == ENOENT) not_found = true;
    return false;
  }

  struct stat st {};
  if (::fstat(file_fd.fd, &st) != 0) return false;
  if (!S_ISREG(st.st_mode)) return false;
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > max_bytes) {
    return false;
  }
  dev_out = st.st_dev;
  ino_out = st.st_ino;

  out.reserve(static_cast<size_t>(st.st_size));
  char buf[16384];
  for (;;) {
    const ssize_t n = ::read(file_fd.fd, buf, sizeof(buf));
    if (n > 0) {
      const size_t un = static_cast<size_t>(n);
      if (un > max_bytes || out.size() > max_bytes - un) {
        out.clear();
        return false;
      }
      out.append(buf, un);
    } else if (n == 0) {
      break;
    } else {
      if (errno == EINTR) continue;
      out.clear();
      return false;
    }
  }
  return true;
}

// Language-aware, string-aware comment stripper that preserves exact line
// numbers ('\n' is never removed). When blank_strings is true, string literal
// contents are replaced with spaces (preserving quotes/newlines) so call-site
// and field scanners never match tokens or braces inside string literals.
std::string strip_comments(std::string_view content, bool is_py, bool is_cpp,
                           bool blank_strings) {
  std::string out(content);
  const size_t n = out.size();

  if (is_py) {
    size_t i = 0;
    while (i < n) {
      const char c = out[i];
      if (c == '#') {
        while (i < n && out[i] != '\n') {
          out[i] = ' ';
          ++i;
        }
        continue;
      }
      if (c == '"' || c == '\'') {
        const bool triple =
            (i + 2 < n && out[i + 1] == c && out[i + 2] == c);
        if (triple) {
          i += 3;
          while (i < n) {
            if (out[i] == '\\' && i + 1 < n) {
              if (blank_strings) {
                out[i] = ' ';
                if (out[i + 1] != '\n') out[i + 1] = ' ';
              }
              i += 2;
              continue;
            }
            if (i + 2 < n && out[i] == c && out[i + 1] == c && out[i + 2] == c) {
              i += 3;
              break;
            }
            if (blank_strings && out[i] != '\n') out[i] = ' ';
            ++i;
          }
        } else {
          ++i;
          while (i < n && out[i] != '\n') {
            if (out[i] == '\\' && i + 1 < n) {
              if (blank_strings) {
                out[i] = ' ';
                if (out[i + 1] != '\n') out[i + 1] = ' ';
              }
              i += 2;
              continue;
            }
            if (out[i] == c) {
              ++i;
              break;
            }
            if (blank_strings) out[i] = ' ';
            ++i;
          }
        }
        continue;
      }
      ++i;
    }
    return out;
  }

  // C / C++ / HIP / TS / JS
  size_t i = 0;
  while (i < n) {
    const char c = out[i];
    if (c == '/' && i + 1 < n && out[i + 1] == '/') {
      out[i] = ' ';
      out[i + 1] = ' ';
      i += 2;
      while (i < n && out[i] != '\n') {
        out[i] = ' ';
        ++i;
      }
      continue;
    }
    if (c == '/' && i + 1 < n && out[i + 1] == '*') {
      out[i] = ' ';
      out[i + 1] = ' ';
      i += 2;
      while (i < n) {
        if (i + 1 < n && out[i] == '*' && out[i + 1] == '/') {
          out[i] = ' ';
          out[i + 1] = ' ';
          i += 2;
          break;
        }
        if (out[i] != '\n') out[i] = ' ';
        ++i;
      }
      continue;
    }
    if (c == '"' || (!is_cpp && c == '`') ||
        (c == '\'' &&
         (!is_cpp || i == 0 ||
          (!std::isalnum(static_cast<unsigned char>(out[i - 1])) &&
           out[i - 1] != '_')))) {
      const char quote = c;
      ++i;
      while (i < n) {
        if (out[i] == '\\' && i + 1 < n) {
          if (blank_strings) {
            out[i] = ' ';
            if (out[i + 1] != '\n') out[i + 1] = ' ';
          }
          i += 2;
          continue;
        }
        if (out[i] == quote) {
          ++i;
          break;
        }
        if (quote != '`' && out[i] == '\n') break;
        if (blank_strings && out[i] != '\n') out[i] = ' ';
        ++i;
      }
      continue;
    }
    ++i;
  }
  return out;
}

bool is_keyword(std::string_view w) {
  static const std::unordered_set<std::string_view> kWords = {
      "if",        "else",      "elif",      "for",       "while",
      "do",        "switch",    "case",      "default",   "break",
      "continue",  "return",    "try",       "catch",     "except",
      "finally",   "throw",     "raise",     "sizeof",    "alignof",
      "decltype",  "typeof",    "static_assert", "function", "class",
      "struct",    "enum",      "union",     "interface", "type",
      "namespace", "using",     "typedef",   "const",     "constexpr",
      "consteval", "let",       "var",       "auto",      "void",
      "bool",      "char",      "short",     "int",       "long",
      "float",     "double",    "signed",    "unsigned",  "size_t",
      "uint8_t",   "uint16_t",  "uint32_t",  "uint64_t",  "int8_t",
      "int16_t",   "int32_t",   "int64_t",   "string",    "number",
      "boolean",   "any",       "unknown",   "never",     "object",
      "public",    "private",   "protected", "virtual",   "override",
      "final",     "static",    "inline",    "extern",    "mutable",
      "explicit",  "friend",    "template",  "typename",  "operator",
      "new",       "delete",    "this",      "self",      "super",
      "true",      "false",     "True",      "False",     "None",
      "null",      "nullptr",   "undefined", "import",    "export",
      "from",      "as",        "async",     "await",     "def",
      "with",      "pass",      "yield",     "lambda",    "and",
      "or",        "not",       "in",        "is",        "include",
      "define",    "ifdef",     "ifndef",    "endif",     "pragma",
      "readonly",  "declare",   "implements","extends",   "std",
  };
  return kWords.count(w) > 0;
}

std::string truncate_snippet(std::string_view line) {
  std::string t = trim(line);
  if (t.size() > kSnippetMaxChars) {
    t.resize(kSnippetMaxChars - 3);
    t.append("...");
  }
  return t;
}

bool is_import_or_include_line(std::string_view t) {
  return starts_with(t, "import ") || starts_with(t, "import{") ||
         starts_with(t, "import\"") || starts_with(t, "import'") ||
         starts_with(t, "#include") || starts_with(t, "from ");
}

std::string parent_dir(std::string_view rel_path) {
  const size_t slash = rel_path.find_last_of('/');
  return (slash == std::string_view::npos)
             ? std::string()
             : std::string(rel_path.substr(0, slash));
}

// Lexically resolves a relative spec like "../core/math.js" against base_dir.
std::string resolve_relative_spec(std::string_view base_dir,
                                  std::string_view spec) {
  std::vector<std::string> parts;
  auto push_parts = [&](std::string_view s) {
    size_t pos = 0;
    while (pos <= s.size()) {
      const size_t slash = s.find('/', pos);
      const std::string_view seg =
          (slash == std::string_view::npos) ? s.substr(pos)
                                            : s.substr(pos, slash - pos);
      if (seg == "..") {
        if (parts.empty()) return false;
        parts.pop_back();
      } else if (!seg.empty() && seg != ".") {
        parts.emplace_back(seg);
      }
      if (slash == std::string_view::npos) break;
      pos = slash + 1;
    }
    return true;
  };
  if (!base_dir.empty() && !push_parts(base_dir)) return {};
  if (!push_parts(spec)) return {};
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out.push_back('/');
    out.append(parts[i]);
  }
  return out;
}

std::string strip_known_ext(std::string_view p) {
  static constexpr std::string_view kStrip[] = {".tsx", ".ts", ".js", ".py"};
  for (auto ext : kStrip) {
    if (ends_with(p, ext)) {
      return std::string(p.substr(0, p.size() - ext.size()));
    }
  }
  return std::string(p);
}

// Canonical lookup keys that a target file `rel_path` matches against
// importers_by_key.
std::vector<std::string> target_import_keys(std::string_view rel_path) {
  std::vector<std::string> keys;
  auto add = [&](std::string k) {
    if (!k.empty()) keys.push_back(std::move(k));
  };
  add("path:" + std::string(rel_path));
  const std::string stem = strip_known_ext(rel_path);
  if (stem != rel_path) add("stem:" + stem);
  if (ends_with(stem, "/index")) {
    add("stem:" + stem.substr(0, stem.size() - 6));
  } else if (ends_with(stem, "/__init__")) {
    add("stem:" + stem.substr(0, stem.size() - 9));
  }
  // C/C++ header suffix keys (e.g. include/coproc/bus.hpp -> coproc/bus.hpp, bus.hpp)
  if (ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp")) {
    add("hdr:" + std::string(rel_path));
    size_t pos = 0;
    while ((pos = rel_path.find('/', pos)) != std::string_view::npos) {
      ++pos;
      if (pos < rel_path.size()) {
        add("hdr:" + std::string(rel_path.substr(pos)));
      }
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  return keys;
}

std::vector<std::string> compute_import_keys(const std::string& rel_path,
                                             const std::vector<std::string>& imports) {
  const bool py = ends_with(rel_path, ".py");
  const bool cpp = ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp") ||
                   ends_with(rel_path, ".cpp") || ends_with(rel_path, ".hip");
  const std::string dir = parent_dir(rel_path);
  std::vector<std::string> keys;
  auto add = [&](std::string k) {
    if (!k.empty()) keys.push_back(std::move(k));
  };

  for (const std::string& spec : imports) {
    if (cpp) {
      std::string hdr = spec;
      bool quoted = false;
      if (hdr.size() >= 2 && hdr.front() == '"' && hdr.back() == '"') {
        quoted = true;
        hdr = hdr.substr(1, hdr.size() - 2);
      } else if (hdr.size() >= 2 && hdr.front() == '<' && hdr.back() == '>') {
        hdr = hdr.substr(1, hdr.size() - 2);
      }
      if (quoted) {
        const std::string resolved = resolve_relative_spec(dir, hdr);
        if (!resolved.empty()) add("path:" + resolved);
      }
      add("hdr:" + hdr);
    } else if (py) {
      std::string mod = spec;
      // Relative Python imports like ".util" or "..pkg.mod"
      size_t dots = 0;
      while (dots < mod.size() && mod[dots] == '.') ++dots;
      if (dots > 0) {
        std::string cur = dir;
        for (size_t d = 1; d < dots; ++d) cur = parent_dir(cur);
        std::string rest = mod.substr(dots);
        for (char& c : rest) {
          if (c == '.') c = '/';
        }
        const std::string resolved =
            rest.empty() ? cur : resolve_relative_spec(cur, rest);
        if (!resolved.empty()) add("stem:" + resolved);
      } else {
        for (char& c : mod) {
          if (c == '.') c = '/';
        }
        add("stem:" + mod);
      }
    } else {
      // TS/JS
      if (starts_with(spec, "./") || starts_with(spec, "../")) {
        const std::string resolved = resolve_relative_spec(dir, spec);
        if (!resolved.empty()) {
          add("path:" + resolved);
          add("stem:" + strip_known_ext(resolved));
        }
      } else {
        add("path:" + spec);
        add("stem:" + strip_known_ext(spec));
      }
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  return keys;
}

std::string strip_cpp_initializers(std::string_view decl) {
  // Strip trailing `;`, `= ...`, or `{...}` initializer at angle-bracket depth 0.
  int angle = 0;
  size_t cut = decl.size();
  for (size_t i = 0; i < decl.size(); ++i) {
    const char c = decl[i];
    if (c == '<') {
      ++angle;
    } else if (c == '>' && angle > 0) {
      --angle;
    } else if (angle == 0 && (c == '=' || c == '{' || c == ';')) {
      cut = i;
      break;
    }
  }
  return trim(decl.substr(0, cut));
}

void parse_cpp_field_decl(std::string_view raw_decl,
                          std::vector<std::pair<std::string, std::string>>& out,
                          size_t max_fields) {
  if (out.size() >= max_fields) return;
  const std::string t = trim(raw_decl);
  if (t.empty() || t[0] == '#') return;
  if (t == "public:" || t == "private:" || t == "protected:") return;
  if (starts_with(t, "public:") || starts_with(t, "private:") ||
      starts_with(t, "protected:")) {
    return;
  }
  if (starts_with(t, "using ") || starts_with(t, "typedef ") ||
      starts_with(t, "friend ") || starts_with(t, "static_assert") ||
      starts_with(t, "enum ") || starts_with(t, "struct ") ||
      starts_with(t, "class ") || starts_with(t, "template")) {
    return;
  }
  // Skip member functions: '(' at angle-bracket depth 0 before '=', '{', ';'.
  {
    int angle = 0;
    for (char c : t) {
      if (c == '<') ++angle;
      else if (c == '>' && angle > 0) --angle;
      else if (angle == 0 && (c == '=' || c == '{' || c == ';')) break;
      else if (angle == 0 && c == '(') return;
    }
  }

  std::string head = strip_cpp_initializers(t);
  if (head.empty()) return;

  // Handle array suffix e.g. `int arr[16]`.
  std::string array_suffix;
  if (head.back() == ']') {
    const size_t lb = head.find('[');
    if (lb != std::string::npos) {
      array_suffix = trim(head.substr(lb));
      head = trim(head.substr(0, lb));
    }
  }
  if (head.empty()) return;

  // Extract trailing identifier as field name.
  size_t e = head.size();
  while (e > 0 && is_ident_char(head[e - 1])) --e;
  const std::string field_name = head.substr(e);
  if (field_name.empty() || !is_ident_start(field_name[0]) ||
      is_keyword(field_name)) {
    return;
  }
  std::string type_str = trim(head.substr(0, e));
  if (type_str.empty()) return;
  if (!array_suffix.empty()) type_str.append(array_suffix);
  out.emplace_back(std::move(field_name), std::move(type_str));
}

void parse_ts_field_decl(std::string_view raw_decl,
                         std::vector<std::pair<std::string, std::string>>& out,
                         size_t max_fields) {
  if (out.size() >= max_fields) return;
  std::string s = trim(raw_decl);
  if (s.empty()) return;
  while (!s.empty() && (s.back() == ';' || s.back() == ',')) {
    s.pop_back();
    s = trim(s);
  }
  if (s.empty()) return;
  std::string_view v(s);
  for (;;) {
    if (starts_with(v, "readonly ")) v.remove_prefix(9);
    else if (starts_with(v, "public ")) v.remove_prefix(7);
    else if (starts_with(v, "private ")) v.remove_prefix(8);
    else if (starts_with(v, "protected ")) v.remove_prefix(10);
    else if (starts_with(v, "static ")) v.remove_prefix(7);
    else if (starts_with(v, "override ")) v.remove_prefix(9);
    else break;
    while (!v.empty() && std::isspace(static_cast<unsigned char>(v.front()))) {
      v.remove_prefix(1);
    }
  }
  size_t pos = 0;
  const std::string name = take_ident(v, pos);
  if (name.empty() || is_keyword(name)) return;
  while (pos < v.size() && std::isspace(static_cast<unsigned char>(v[pos]))) ++pos;
  bool optional = false;
  if (pos < v.size() && v[pos] == '?') {
    optional = true;
    ++pos;
  }
  while (pos < v.size() && std::isspace(static_cast<unsigned char>(v[pos]))) ++pos;
  if (pos >= v.size() || v[pos] != ':') return; // method `foo(...)` or bare expr
  ++pos;
  std::string_view rest = v.substr(pos);
  // Strip default initializer `= ...` outside `<...>` / `(...)` / `{...}`
  // while preserving arrow function types `=>`.
  int depth = 0;
  size_t cut = rest.size();
  for (size_t i = 0; i < rest.size(); ++i) {
    const char c = rest[i];
    if (c == '<' || c == '(' || c == '{' || c == '[') ++depth;
    else if ((c == '>' || c == ')' || c == '}' || c == ']') && depth > 0) --depth;
    else if (depth == 0 && c == '=') {
      if (i + 1 < rest.size() && rest[i + 1] == '>') {
        ++i; // arrow type `=>`
        continue;
      }
      cut = i;
      break;
    }
  }
  std::string type_str = trim(rest.substr(0, cut));
  if (type_str.empty()) return;
  std::string field_label = optional ? (name + "?") : name;
  out.emplace_back(std::move(field_label), std::move(type_str));
}

std::vector<SymRef> scan_refs_impl(const std::string& rel_path,
                                   std::string_view content,
                                   const std::vector<SymSymbol>& decls);
SymImportsExports scan_imports_impl(const std::string& rel_path,
                                    std::string_view content,
                                    const std::vector<SymSymbol>& decls);

bool is_legacy_regex_ext(std::string_view rel_path) {
  return ends_with(rel_path, ".ts") || ends_with(rel_path, ".tsx") ||
         ends_with(rel_path, ".js") || ends_with(rel_path, ".py") ||
         ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp") ||
         ends_with(rel_path, ".cpp") || ends_with(rel_path, ".hip");
}

std::shared_ptr<SymFileData> scan_file_data_ts(const std::string& rel_path,
                                               std::string_view content,
                                               ts_wb::TsLang tlang,
                                               const SymIndexOptions& opts,
                                               Clock::time_point deadline,
                                               bool has_deadline,
                                               CancelFlag* cancel,
                                               bool& timed_out_out) {
  auto fd = std::make_shared<SymFileData>();
  fd->path = rel_path;
  ts_wb::FileAnalysis fa = ts_wb::analyze_source(
      tlang, content, static_cast<uint32_t>(std::min<size_t>(opts.max_symbols, 2048u)),
      deadline, has_deadline, cancel);
  timed_out_out = fa.timed_out;
  if (!fa.ok) return fd;

  fd->imports = std::move(fa.imports);
  for (auto& s : fa.symbols) {
    SymSymbol sym;
    sym.name = s.name;
    sym.signature = !s.signature.empty() ? s.signature : (s.kind + " " + s.name);
    sym.path = rel_path;
    sym.line = s.line;
    sym.kind = s.kind;
    fd->symbols.push_back(std::move(sym));
    for (const auto& callee : s.calls) {
      if (fd->refs.size() >= opts.max_refs_per_file) break;
      SymRef r;
      r.name = callee;
      r.path = rel_path;
      r.line = s.line;
      r.snippet = s.name + "() -> " + callee + "()";
      fd->refs.push_back(std::move(r));
    }
  }
  fd->import_keys = compute_import_keys(rel_path, fd->imports);
  return fd;
}

std::shared_ptr<SymFileData> scan_file_data(const std::string& rel_path,
                                            std::string_view content,
                                            const SymIndexOptions& opts) {
  if (!is_legacy_regex_ext(rel_path)) {
    const ts_wb::TsLang tlang = ts_wb::lang_from_path(rel_path);
    if (tlang != ts_wb::TsLang::Unknown) {
      bool dummy_to = false;
      return scan_file_data_ts(rel_path, content, tlang, opts, {}, false, nullptr, dummy_to);
    }
  }
  auto fd = std::make_shared<SymFileData>();
  fd->path = rel_path;
  fd->symbols = SymCoprocessor::scan_source(rel_path, content);
  fd->tests = SymCoprocessor::scan_tests(rel_path, content);
  if (fd->tests.size() > opts.max_tests_per_file) {
    fd->tests.resize(opts.max_tests_per_file);
  }
  fd->refs = scan_refs_impl(rel_path, content, fd->symbols);
  if (fd->refs.size() > opts.max_refs_per_file) {
    fd->refs.resize(opts.max_refs_per_file);
  }
  fd->type_fields = SymCoprocessor::scan_fields(rel_path, content);
  for (auto& tf : fd->type_fields) {
    if (tf.fields.size() > opts.max_fields_per_type) {
      tf.fields.resize(opts.max_fields_per_type);
    }
  }
  SymImportsExports ie = scan_imports_impl(rel_path, content, fd->symbols);
  fd->imports = std::move(ie.imports);
  fd->exports = std::move(ie.exports);
  fd->import_keys = compute_import_keys(rel_path, fd->imports);
  return fd;
}

void rebuild_overlay_indices(SymSnapshot& snap) {
  snap.overlay_symbols_by_name.clear();
  snap.overlay_refs_by_name.clear();
  snap.overlay_fields_by_type.clear();
  snap.overlay_importers_by_key.clear();

  // Sort overridden paths so overlay vectors stay deterministically ordered.
  std::vector<std::string> paths;
  paths.reserve(snap.overrides.size());
  for (const auto& [p, data] : snap.overrides) {
    if (data) paths.push_back(p);
  }
  std::sort(paths.begin(), paths.end());

  for (const std::string& p : paths) {
    const auto& data = snap.overrides.at(p);
    for (const auto& s : data->symbols) {
      snap.overlay_symbols_by_name[s.name].push_back(s);
    }
    for (const auto& r : data->refs) {
      snap.overlay_refs_by_name[r.name].push_back(r);
    }
    for (const auto& tf : data->type_fields) {
      snap.overlay_fields_by_type[tf.type_name].push_back(tf);
    }
    for (const auto& key : data->import_keys) {
      snap.overlay_importers_by_key[key].push_back(p);
    }
  }
}

std::string format_list(const std::vector<std::string>& items) {
  std::string s = "[";
  const size_t n = std::min(items.size(), kImportsListCap);
  for (size_t i = 0; i < n; ++i) {
    if (i > 0) s.append(", ");
    s.append(items[i]);
  }
  if (items.size() > kImportsListCap) {
    s.append(", ... (+");
    s.append(std::to_string(items.size() - kImportsListCap));
    s.append(" more)");
  }
  s.push_back(']');
  return s;
}

std::string sym_line(const SymSymbol& s) {
  return "sig:" + s.name + " -> " + s.signature + " " + s.path + ":" +
         std::to_string(s.line);
}

std::string test_line(const SymTestTitle& t) {
  return "test:" + t.title + " " + t.path + ":" + std::to_string(t.line);
}

std::string ref_line(const SymRef& r) {
  return "ref:" + r.name + " " + r.path + ":" + std::to_string(r.line) +
         " | " + r.snippet;
}

std::string fields_line(const SymTypeFields& tf) {
  std::string out = "fields:" + tf.type_name + " (" + tf.kind + ") " +
                    tf.path + ":" + std::to_string(tf.line) + " -> {";
  for (size_t i = 0; i < tf.fields.size(); ++i) {
    if (i > 0) out.append(", ");
    out.append(tf.fields[i].first);
    out.append(": ");
    out.append(tf.fields[i].second);
  }
  out.push_back('}');
  return out;
}

} // namespace

bool SymCoprocessor::is_secret_path(std::string_view path) {
  std::string p = lower(path);
  for (char& c : p) {
    if (c == '\\') c = '/';
  }

  std::vector<std::string_view> comps;
  size_t start = 0;
  while (start <= p.size()) {
    const size_t slash = p.find('/', start);
    const std::string_view part =
        (slash == std::string_view::npos)
            ? std::string_view(p).substr(start)
            : std::string_view(p).substr(start, slash - start);
    if (!part.empty()) comps.push_back(part);
    if (slash == std::string_view::npos) break;
    start = slash + 1;
  }
  if (comps.empty()) return false;

  // Component-level checks (catches nested dirs like `app/secrets/api.ts`,
  // `.ssh/config`, `foo/.rings/local/bar`, etc., case-insensitively).
  for (size_t i = 0; i < comps.size(); ++i) {
    const std::string_view c = comps[i];
    if (c == ".git" || c == "node_modules" || c == "dist" || c == "build" ||
        c == ".ssh" || c == ".gnupg" || c == ".aws" || c == ".kube" ||
        c == "secret" || c == "secrets" || c == ".secrets" ||
        c == "credentials" || c == ".credentials" ||
        c.find("secret") != std::string_view::npos ||
        c.find("credential") != std::string_view::npos) {
      return true;
    }
    if (c == ".env" || starts_with(c, ".env.")) return true;
    if (c == ".rings" && i + 1 < comps.size() && comps[i + 1] == "local") {
      return true;
    }
  }

  // Basename checks (do not over-exclude benign source files like tokenizer.cpp).
  const std::string_view base = comps.back();
  if (ends_with(base, ".pem") || ends_with(base, ".key") ||
      ends_with(base, ".p12") || ends_with(base, ".pfx") ||
      ends_with(base, ".jks") || ends_with(base, ".keystore")) {
    return true;
  }
  if (base == ".npmrc" || base == ".netrc" || base == ".pypirc" ||
      base == "id_rsa" || base == "id_ed25519" || base == "id_ecdsa" ||
      base == "id_dsa") {
    return true;
  }
  if (base.find("secret") != std::string_view::npos) return true;
  if (base.find("credential") != std::string_view::npos) return true;

  // Specific secret token files/patterns (never match "tokenizer.*").
  if (ends_with(base, ".token") || ends_with(base, ".tokens") ||
      base == "token.json" || base == "token.txt" || base == "token.yaml" ||
      base == "token.yml" || base == "tokens.json" || base == "tokens.txt" ||
      base == "tokens.yaml" || base == "tokens.yml" ||
      starts_with(base, "access_token") || starts_with(base, "api_token") ||
      starts_with(base, "auth_token") || starts_with(base, "bearer_token") ||
      starts_with(base, "refresh_token") ||
      base.find("_token.") != std::string_view::npos ||
      base.find("-token.") != std::string_view::npos) {
    return true;
  }
  return false;
}

std::vector<SymSymbol> SymCoprocessor::scan_source(const std::string& rel_path,
                                                   std::string_view content) {
  std::vector<SymSymbol> out;
  const bool py = ends_with(rel_path, ".py");
  const bool cpp = ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp") ||
                   ends_with(rel_path, ".cpp") || ends_with(rel_path, ".hip");

  const std::string clean = strip_comments(content, py, cpp, false);
  std::istringstream in(clean);
  std::string line;
  uint32_t lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const std::string t = trim(line);
    if (t.empty() || t[0] == '#' || starts_with(t, "//")) continue;

    auto add = [&](std::string name, std::string kind) {
      if (name.empty()) return;
      SymSymbol s;
      s.name = std::move(name);
      s.signature = signature_line(line);
      s.path = rel_path;
      s.line = lineno;
      s.kind = std::move(kind);
      out.push_back(std::move(s));
    };

    if (py) {
      if (!line.empty() && (line[0] == ' ' || line[0] == '\t')) continue;
      size_t p = 0;
      if (starts_with(t, "async def ")) p = 10;
      else if (starts_with(t, "def ")) p = 4;
      else if (starts_with(t, "class ")) p = 6;
      else continue;
      add(take_ident(t, p), starts_with(t, "class ") ? "class" : "def");
      continue;
    }

    if (cpp) {
      if (!line.empty() && (line[0] == ' ' || line[0] == '\t')) continue;
      if (starts_with(t, "class ") || starts_with(t, "struct ") ||
          starts_with(t, "enum class ") || starts_with(t, "enum ")) {
        size_t p = 0;
        std::string kind;
        if (starts_with(t, "enum class ")) { p = 11; kind = "enum"; }
        else if (starts_with(t, "class ")) { p = 6; kind = "class"; }
        else if (starts_with(t, "struct ")) { p = 7; kind = "struct"; }
        else { p = 5; kind = "enum"; }
        add(take_ident(t, p), kind);
        continue;
      }
      const size_t paren = t.find('(');
      if (paren != std::string::npos && t.find('=') > paren) {
        size_t p = 0;
        const std::string first = take_ident(t, p);
        if (!first.empty() && first != "if" && first != "for" &&
            first != "while" && first != "switch" && first != "return" &&
            first != "catch" && first != "sizeof" && first != "static_assert" &&
            first != "namespace") {
          size_t e = paren;
          while (e > 0 && std::isspace(static_cast<unsigned char>(t[e - 1]))) {
            --e;
          }
          size_t b = e;
          while (b > 0 && is_ident_char(t[b - 1])) --b;
          // Require a return-type or Class:: qualifier before the function name
          // so bare top-level macro invocations like CHECK(x) are excluded.
          if (b > 0) {
            const std::string name = t.substr(b, e - b);
            if (!name.empty() && name != "operator" && !is_keyword(name)) {
              add(name, "function");
            }
          }
        }
      }
      continue;
    }

    // TypeScript / JavaScript.
    std::string_view v(t);
    if (starts_with(v, "export ")) v.remove_prefix(7);
    if (starts_with(v, "declare ")) v.remove_prefix(8);
    if (starts_with(v, "default ")) v.remove_prefix(8);
    if (starts_with(v, "async ")) v.remove_prefix(6);

    if (starts_with(v, "function ") || starts_with(v, "function*")) {
      size_t p = starts_with(v, "function*") ? 9 : 9;
      while (p < v.size() && std::isspace(static_cast<unsigned char>(v[p]))) ++p;
      add(take_ident(v, p), "function");
    } else if (starts_with(v, "class ")) {
      size_t p = 6;
      add(take_ident(v, p), "class");
    } else if (starts_with(v, "interface ")) {
      size_t p = 10;
      add(take_ident(v, p), "interface");
    } else if (starts_with(v, "type ")) {
      size_t p = 5;
      add(take_ident(v, p), "type");
    } else if (starts_with(v, "enum ")) {
      size_t p = 5;
      add(take_ident(v, p), "enum");
    } else if (starts_with(v, "const ") || starts_with(v, "let ") ||
               starts_with(v, "var ")) {
      size_t p = v.find(' ') + 1;
      while (p < v.size() && std::isspace(static_cast<unsigned char>(v[p]))) ++p;
      const std::string name = take_ident(v, p);
      if (!name.empty()) add(name, "const");
    }
  }
  return out;
}

std::vector<SymTestTitle> SymCoprocessor::scan_tests(const std::string& rel_path,
                                                     std::string_view content) {
  std::vector<SymTestTitle> out;
  const bool js = ends_with(rel_path, ".ts") || ends_with(rel_path, ".tsx") ||
                  ends_with(rel_path, ".js");
  if (!js) return out;

  const std::string clean = strip_comments(content, false, false, false);
  std::istringstream in(clean);
  std::string line;
  uint32_t lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const std::string t = trim(line);
    if (t.empty()) continue;
    static constexpr std::string_view kKinds[] = {"test", "it", "describe",
                                                  "suite"};
    for (std::string_view kind : kKinds) {
      if (!starts_with(t, kind)) continue;
      size_t p = kind.size();
      if (p < t.size() && t[p] == '.') {
        const std::string_view mod = std::string_view(t).substr(p + 1);
        if (starts_with(mod, "skip") || starts_with(mod, "todo")) break;
        if (!starts_with(mod, "only")) break;
        p += 5; // ".only"
      }
      if (p >= t.size() || t[p] != '(') break;
      ++p;
      while (p < t.size() && std::isspace(static_cast<unsigned char>(t[p]))) ++p;
      if (p >= t.size()) break;
      const char quote = t[p];
      if (quote != '\'' && quote != '"' && quote != '`') break;
      ++p;
      std::string title;
      bool closed = false;
      for (; p < t.size(); ++p) {
        if (t[p] == '\\' && p + 1 < t.size()) {
          title.push_back(t[p + 1]);
          ++p;
          continue;
        }
        if (t[p] == quote) {
          closed = true;
          break;
        }
        title.push_back(t[p]);
      }
      if (!closed) break;
      SymTestTitle tt;
      tt.title = std::move(title);
      tt.path = rel_path;
      tt.line = lineno;
      tt.kind = std::string(kind);
      out.push_back(std::move(tt));
      break;
    }
  }
  return out;
}

namespace {
std::vector<SymRef> scan_refs_impl(const std::string& rel_path,
                                   std::string_view content,
                                   const std::vector<SymSymbol>& decls) {
  std::vector<SymRef> out;
  const bool py = ends_with(rel_path, ".py");
  const bool cpp = ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp") ||
                   ends_with(rel_path, ".cpp") || ends_with(rel_path, ".hip");

  // Record declared (line, name) pairs so definitions aren't reported as callers.
  std::unordered_set<std::string> decl_keys;
  decl_keys.reserve(decls.size());
  for (const auto& d : decls) {
    decl_keys.insert(std::to_string(d.line) + ":" + d.name);
  }

  const std::string blanked = strip_comments(content, py, cpp, true);
  std::istringstream orig_in{std::string(content)};
  std::istringstream clean_in(blanked);
  std::string orig_line;
  std::string clean_line;
  uint32_t lineno = 0;

  while (std::getline(clean_in, clean_line)) {
    std::getline(orig_in, orig_line);
    ++lineno;
    const std::string t = trim(clean_line);
    if (t.empty() || is_import_or_include_line(t)) continue;

    std::unordered_set<std::string> seen_on_line;
    const size_t len = clean_line.size();
    size_t i = 0;
    while (i < len) {
      if (!is_ident_start(clean_line[i])) {
        ++i;
        continue;
      }
      const size_t start = i;
      const std::string name = take_ident(clean_line, i);
      const size_t end = i;
      if (name.empty() || is_keyword(name)) continue;
      if (decl_keys.count(std::to_string(lineno) + ":" + name)) continue;

      // Inspect next non-space char.
      size_t after = end;
      while (after < len &&
             std::isspace(static_cast<unsigned char>(clean_line[after]))) {
        ++after;
      }
      bool is_call = false;
      if (after < len && clean_line[after] == '(') {
        is_call = true;
      } else if (after < len && clean_line[after] == '<') {
        // Template call: foo<T>(...)
        int angle = 0;
        for (size_t k = after; k < len; ++k) {
          if (clean_line[k] == '<') ++angle;
          else if (clean_line[k] == '>') {
            --angle;
            if (angle == 0) {
              size_t m = k + 1;
              while (m < len &&
                     std::isspace(static_cast<unsigned char>(clean_line[m]))) {
                ++m;
              }
              if (m < len && clean_line[m] == '(') is_call = true;
              break;
            }
          }
        }
      }

      // Inspect callback / function-reference context (e.g. map(fn), &fn,
      // onClick={fn}, cb = fn;). Require >= 2 chars to avoid noisy single-letter vars.
      bool is_callback_ref = false;
      if (!is_call && name.size() >= 2) {
        size_t before = start;
        while (before > 0 &&
               std::isspace(static_cast<unsigned char>(clean_line[before - 1]))) {
          --before;
        }
        const char prev = (before > 0) ? clean_line[before - 1] : '\0';
        const char next = (after < len) ? clean_line[after] : '\0';
        const bool good_prev =
            (prev == '(' || prev == ',' || prev == '=' || prev == '&' ||
             prev == '[' || prev == '{' || prev == ':' || prev == '>');
        const bool good_next =
            (next == ',' || next == ')' || next == ']' || next == '}' ||
             next == ';' || next == '\0');
        // Exclude `const x = ...` LHS and `field: Type` type annotations
        // (where prev == ':' in TS type positions is typically a type, not callback,
        // unless inside an object literal `{ onClick: handler }`).
        if (good_prev && good_next) {
          // If preceded by `:` only allow when line doesn't start with a type/interface decl.
          if (prev != ':' ||
              (!starts_with(t, "interface ") && !starts_with(t, "type "))) {
            is_callback_ref = true;
          }
        }
      }

      if (!is_call && !is_callback_ref) continue;
      if (!seen_on_line.insert(name).second) continue;

      SymRef r;
      r.name = name;
      r.path = rel_path;
      r.line = lineno;
      r.snippet = truncate_snippet(orig_line);
      out.push_back(std::move(r));
    }
  }
  return out;
}
} // namespace

std::vector<SymRef> SymCoprocessor::scan_refs(const std::string& rel_path,
                                              std::string_view content) {
  return scan_refs_impl(rel_path, content, scan_source(rel_path, content));
}

std::vector<SymTypeFields> SymCoprocessor::scan_fields(
    const std::string& rel_path, std::string_view content) {
  std::vector<SymTypeFields> out;
  const bool cpp = ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp") ||
                   ends_with(rel_path, ".cpp") || ends_with(rel_path, ".hip");
  const bool ts = ends_with(rel_path, ".ts") || ends_with(rel_path, ".tsx") ||
                  ends_with(rel_path, ".js");
  if (!cpp && !ts) return out;

  const std::string clean = strip_comments(content, false, cpp, true);
  std::istringstream in(clean);
  std::string line;
  uint32_t lineno = 0;

  bool in_type = false;
  bool waiting_open_brace = false;
  int brace_depth = 0;
  SymTypeFields current;
  constexpr size_t kMaxFields = 64;

  auto finish_type = [&] {
    if (in_type) {
      out.push_back(std::move(current));
      current = SymTypeFields{};
      in_type = false;
      waiting_open_brace = false;
      brace_depth = 0;
    }
  };

  auto parse_inline_body = [&](std::string_view body) {
    size_t pos = 0;
    while (pos < body.size()) {
      size_t end = body.find_first_of(";,", pos);
      const std::string_view item =
          (end == std::string_view::npos)
              ? body.substr(pos)
              : body.substr(pos, end - pos);
      if (cpp) {
        parse_cpp_field_decl(item, current.fields, kMaxFields);
      } else {
        parse_ts_field_decl(item, current.fields, kMaxFields);
      }
      if (end == std::string_view::npos) break;
      pos = end + 1;
    }
  };

  while (std::getline(in, line)) {
    ++lineno;
    const std::string t = trim(line);

    if (waiting_open_brace) {
      if (t.empty()) continue;
      const size_t lb = t.find('{');
      if (lb == std::string::npos) {
        // Forward declaration or non-brace body; abandon pending type.
        current = SymTypeFields{};
        in_type = false;
        waiting_open_brace = false;
        brace_depth = 0;
      } else {
        waiting_open_brace = false;
        const size_t rb = t.find('}', lb + 1);
        if (rb != std::string::npos) {
          parse_inline_body(std::string_view(t).substr(lb + 1, rb - lb - 1));
          finish_type();
        } else {
          brace_depth = 1;
        }
        continue;
      }
    }

    if (in_type) {
      const int start_depth = brace_depth;
      int delta = 0;
      for (char c : t) {
        if (c == '{') ++delta;
        else if (c == '}') --delta;
      }
      if (start_depth == 1 && !t.empty() && t[0] != '}') {
        if (cpp) {
          parse_cpp_field_decl(t, current.fields, kMaxFields);
        } else {
          parse_ts_field_decl(t, current.fields, kMaxFields);
        }
      }
      brace_depth += delta;
      if (brace_depth <= 0) {
        finish_type();
      }
      continue;
    }

    if (t.empty() || t[0] == '#') continue;

    // Detect start of a type definition.
    std::string type_name;
    std::string kind;
    bool matched = false;

    if (cpp) {
      std::string_view v(t);
      if (starts_with(v, "struct ")) {
        size_t p = 7;
        type_name = take_ident(v, p);
        kind = "struct";
        matched = !type_name.empty();
      } else if (starts_with(v, "class ")) {
        size_t p = 6;
        type_name = take_ident(v, p);
        kind = "class";
        matched = !type_name.empty();
      }
      // Skip forward declarations like `struct Foo;`.
      if (matched && t.find('{') == std::string::npos &&
          t.find(';') != std::string::npos) {
        matched = false;
      }
    } else if (ts) {
      std::string_view v(t);
      if (starts_with(v, "export ")) v.remove_prefix(7);
      if (starts_with(v, "declare ")) v.remove_prefix(8);
      if (starts_with(v, "default ")) v.remove_prefix(8);
      if (starts_with(v, "abstract ")) v.remove_prefix(9);
      if (starts_with(v, "interface ")) {
        size_t p = 10;
        type_name = take_ident(v, p);
        kind = "interface";
        matched = !type_name.empty();
      } else if (starts_with(v, "class ")) {
        size_t p = 6;
        type_name = take_ident(v, p);
        kind = "class";
        matched = !type_name.empty();
      } else if (starts_with(v, "type ")) {
        size_t p = 5;
        type_name = take_ident(v, p);
        // Only object-literal type aliases: `type Foo = { ... }`
        if (!type_name.empty() && v.find('=') != std::string_view::npos &&
            v.find('{') != std::string_view::npos) {
          kind = "type";
          matched = true;
        }
      }
    }

    if (!matched) continue;

    current = SymTypeFields{};
    current.type_name = std::move(type_name);
    current.kind = std::move(kind);
    current.path = rel_path;
    current.line = lineno;
    in_type = true;

    const size_t lb = t.find('{');
    if (lb == std::string::npos) {
      waiting_open_brace = true;
      brace_depth = 0;
    } else {
      int depth = 0;
      size_t close_pos = std::string::npos;
      for (size_t i = lb; i < t.size(); ++i) {
        if (t[i] == '{') ++depth;
        else if (t[i] == '}') {
          --depth;
          if (depth == 0) {
            close_pos = i;
            break;
          }
        }
      }
      if (close_pos != std::string::npos) {
        parse_inline_body(
            std::string_view(t).substr(lb + 1, close_pos - lb - 1));
        finish_type();
      } else {
        brace_depth = depth;
      }
    }
  }
  return out;
}

namespace {
SymImportsExports scan_imports_impl(const std::string& rel_path,
                                    std::string_view content,
                                    const std::vector<SymSymbol>& decls) {
  SymImportsExports res;
  const bool py = ends_with(rel_path, ".py");
  const bool cpp = ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp") ||
                   ends_with(rel_path, ".cpp") || ends_with(rel_path, ".hip");

  const std::string clean = strip_comments(content, py, cpp, false);
  std::istringstream in(clean);
  std::string line;

  auto extract_quoted = [](std::string_view s, size_t from_pos) -> std::string {
    for (size_t i = from_pos; i < s.size(); ++i) {
      if (s[i] == '"' || s[i] == '\'') {
        const char q = s[i];
        const size_t b = i + 1;
        const size_t e = s.find(q, b);
        if (e != std::string_view::npos && e > b) {
          return std::string(s.substr(b, e - b));
        }
        break;
      }
    }
    return {};
  };

  while (std::getline(in, line)) {
    const std::string t = trim(line);
    if (t.empty()) continue;

    if (cpp) {
      if (starts_with(t, "#include")) {
        size_t p = 8;
        while (p < t.size() && std::isspace(static_cast<unsigned char>(t[p]))) {
          ++p;
        }
        if (p < t.size() && (t[p] == '<' || t[p] == '"')) {
          const char close_ch = (t[p] == '<') ? '>' : '"';
          const size_t e = t.find(close_ch, p + 1);
          if (e != std::string::npos && e > p + 1) {
            res.imports.push_back(t.substr(p, e - p + 1));
          }
        }
      }
      continue;
    }

    if (py) {
      if (!line.empty() && (line[0] == ' ' || line[0] == '\t')) continue;
      if (starts_with(t, "import ")) {
        std::string_view rest = std::string_view(t).substr(7);
        size_t pos = 0;
        while (pos < rest.size()) {
          const size_t comma = rest.find(',', pos);
          std::string item = trim(comma == std::string_view::npos
                                      ? rest.substr(pos)
                                      : rest.substr(pos, comma - pos));
          const size_t as_pos = item.find(" as ");
          if (as_pos != std::string::npos) item = trim(item.substr(0, as_pos));
          if (!item.empty()) res.imports.push_back(std::move(item));
          if (comma == std::string_view::npos) break;
          pos = comma + 1;
        }
      } else if (starts_with(t, "from ")) {
        const size_t imp = t.find(" import ");
        if (imp != std::string::npos && imp > 5) {
          std::string mod = trim(std::string_view(t).substr(5, imp - 5));
          if (!mod.empty()) res.imports.push_back(std::move(mod));
        }
      }
      continue;
    }

    // TypeScript / JavaScript
    if (starts_with(t, "import ") || starts_with(t, "import{") ||
        starts_with(t, "import\"") || starts_with(t, "import'")) {
      const size_t from_pos = t.find(" from ");
      std::string spec = (from_pos != std::string::npos)
                             ? extract_quoted(t, from_pos + 6)
                             : extract_quoted(t, 6);
      if (!spec.empty()) res.imports.push_back(std::move(spec));
      continue;
    }
    if (starts_with(t, "export ")) {
      const size_t from_pos = t.find(" from ");
      if (from_pos != std::string::npos) {
        std::string spec = extract_quoted(t, from_pos + 6);
        if (!spec.empty()) res.imports.push_back(std::move(spec));
      }
      std::string_view v = std::string_view(t).substr(7);
      if (starts_with(v, "declare ")) v.remove_prefix(8);
      if (starts_with(v, "default ")) v.remove_prefix(8);
      if (starts_with(v, "async ")) v.remove_prefix(6);
      if (starts_with(v, "{")) {
        const size_t rb = v.find('}');
        if (rb != std::string_view::npos) {
          std::string_view body = v.substr(1, rb - 1);
          size_t pos = 0;
          while (pos < body.size()) {
            const size_t comma = body.find(',', pos);
            std::string item = trim(comma == std::string_view::npos
                                        ? body.substr(pos)
                                        : body.substr(pos, comma - pos));
            const size_t as_pos = item.find(" as ");
            if (as_pos != std::string::npos) {
              item = trim(item.substr(as_pos + 4));
            }
            if (!item.empty() && is_ident_start(item[0])) {
              res.exports.push_back(std::move(item));
            }
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
          }
        }
      } else {
        size_t p = 0;
        if (starts_with(v, "function*")) p = 9;
        else if (starts_with(v, "function ")) p = 9;
        else if (starts_with(v, "class ")) p = 6;
        else if (starts_with(v, "interface ")) p = 10;
        else if (starts_with(v, "type ")) p = 5;
        else if (starts_with(v, "enum ")) p = 5;
        else if (starts_with(v, "const ") || starts_with(v, "let ") ||
                 starts_with(v, "var ")) {
          p = v.find(' ') + 1;
        }
        if (p > 0) {
          while (p < v.size() && std::isspace(static_cast<unsigned char>(v[p]))) {
            ++p;
          }
          std::string name = take_ident(v, p);
          if (!name.empty()) res.exports.push_back(std::move(name));
        }
      }
      continue;
    }
    // CommonJS require("...")
    const size_t req_pos = t.find("require(");
    if (req_pos != std::string::npos) {
      std::string spec = extract_quoted(t, req_pos + 8);
      if (!spec.empty()) res.imports.push_back(std::move(spec));
    }
  }

  if (cpp || py) {
    for (const auto& s : decls) {
      if (py && !s.name.empty() && s.name[0] == '_') continue;
      res.exports.push_back(s.name);
    }
  }

  std::sort(res.imports.begin(), res.imports.end());
  res.imports.erase(std::unique(res.imports.begin(), res.imports.end()),
                    res.imports.end());
  std::sort(res.exports.begin(), res.exports.end());
  res.exports.erase(std::unique(res.exports.begin(), res.exports.end()),
                    res.exports.end());
  return res;
}
} // namespace

SymImportsExports SymCoprocessor::scan_imports(const std::string& rel_path,
                                               std::string_view content) {
  const bool py = ends_with(rel_path, ".py");
  const bool cpp = ends_with(rel_path, ".h") || ends_with(rel_path, ".hpp") ||
                   ends_with(rel_path, ".cpp") || ends_with(rel_path, ".hip");
  std::vector<SymSymbol> decls;
  if (cpp || py) decls = scan_source(rel_path, content);
  return scan_imports_impl(rel_path, content, decls);
}

SymCoprocessor::SymCoprocessor(std::string workspace_root, SymIndexOptions opts)
    : root_(std::move(workspace_root)),
      opts_(opts),
      sigs_(std::make_unique<sym_detail::CuratedSigTable>()) {
  if (!root_.empty()) {
    std::error_code ec;
    fs::path r(root_);
    const fs::path canon = fs::weakly_canonical(r, ec);
    if (!ec) root_ = canon.string();
    const fs::path sig_path = fs::path(root_) / "symbols.sig";
    if (fs::is_regular_file(sig_path, ec) && !ec) {
      sigs_->load_file(sig_path.string());
    }
  }
  auto empty = std::make_shared<SymSnapshot>();
  empty->generation = root_.empty() ? 1u : 0u;
  empty->root = root_;
  empty->bulk = std::make_shared<SymBulkIndex>();
  snapshot_ = std::move(empty);
}

SymCoprocessor::~SymCoprocessor() = default;

size_t SymCoprocessor::load_sig_file(const std::string& path) {
  std::lock_guard<std::mutex> wlk(writer_mu_);
  return sigs_ ? sigs_->load_file(path) : 0;
}

bool SymCoprocessor::reindex() {
  std::lock_guard<std::mutex> wlk(writer_mu_);
  std::error_code ec;
  const fs::path root(root_);
  if (!fs::is_directory(root, ec) || ec) return false;
  const fs::path real_root = fs::weakly_canonical(root, ec);
  if (ec) return false;

  ScopedFd root_fd(::open(real_root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!root_fd.valid()) return false;

  // Phase 1: collect candidate workspace-relative paths without following
  // directory or file symlinks, then sort for 100% deterministic output order.
  std::vector<std::string> candidates;
  std::error_code it_ec;
  fs::recursive_directory_iterator it(
      real_root, fs::directory_options::skip_permission_denied, it_ec);
  const fs::recursive_directory_iterator end;
  for (; it != end; it.increment(it_ec)) {
    if (it_ec) {
      it_ec.clear();
      continue;
    }
    const fs::directory_entry& entry = *it;
    std::error_code sec;
    const fs::file_status lst = entry.symlink_status(sec);
    if (sec) continue;
    if (fs::is_symlink(lst)) {
      it.disable_recursion_pending();
      continue; // reject all symlinks (zero escape, zero duplicate alias)
    }
    const std::string rel =
        entry.path().lexically_relative(real_root).generic_string();
    const std::string norm = normalize_rel_path(rel);
    if (norm.empty()) continue;

    if (fs::is_directory(lst)) {
      if (is_secret_path(norm + "/")) {
        it.disable_recursion_pending();
      }
      continue;
    }
    if (!fs::is_regular_file(lst)) continue;
    if (is_secret_path(norm)) continue;
    const std::string ext = entry.path().extension().string();
    if (!is_source_extension(ext)) continue;
    candidates.push_back(norm);
    if (candidates.size() >= opts_.max_files * 2) break;
  }

  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());

  auto bulk = std::make_shared<SymBulkIndex>();
  auto snap = std::make_shared<SymSnapshot>();
  snap->root = real_root.string();

  std::set<std::pair<dev_t, ino_t>> seen_inodes;
  size_t total_refs = 0;

  for (const std::string& rel : candidates) {
    if (bulk->files.size() >= opts_.max_files) break;
    std::string data;
    dev_t dev = 0;
    ino_t ino = 0;
    bool not_found = false;
    if (!read_confined_file(root_fd.fd, rel, opts_.max_file_bytes, data, dev,
                            ino, not_found)) {
      continue;
    }
    // Deduplicate hardlinks / inode aliases.
    if (!seen_inodes.emplace(dev, ino).second) continue;

    auto fdata = scan_file_data(rel, data, opts_);
    const uint32_t file_idx = static_cast<uint32_t>(bulk->files.size());

    SymFile legacy_file;
    legacy_file.path = rel;
    legacy_file.tests = fdata->tests;
    legacy_file.imports = fdata->imports;
    legacy_file.exports = fdata->exports;

    if (fdata->symbols.size() > opts_.max_symbols ||
        bulk->symbols.size() > opts_.max_symbols - fdata->symbols.size()) {
      const size_t avail = opts_.max_symbols > bulk->symbols.size()
                               ? opts_.max_symbols - bulk->symbols.size()
                               : 0;
      fdata->symbols.resize(avail);
    }
    for (const auto& s : fdata->symbols) {
      const uint32_t idx = static_cast<uint32_t>(bulk->symbols.size());
      bulk->symbols_by_name[s.name].push_back(idx);
      legacy_file.symbol_indices.push_back(idx);
      bulk->symbols.push_back(s);
    }
    if (fdata->refs.size() > opts_.max_total_refs ||
        total_refs > opts_.max_total_refs - fdata->refs.size()) {
      const size_t avail = opts_.max_total_refs > total_refs
                               ? opts_.max_total_refs - total_refs
                               : 0;
      fdata->refs.resize(avail);
    }
    for (const auto& r : fdata->refs) {
      const uint32_t idx = static_cast<uint32_t>(bulk->refs.size());
      bulk->refs_by_name[r.name].push_back(idx);
      bulk->refs.push_back(r);
      ++total_refs;
    }
    for (const auto& tf : fdata->type_fields) {
      const uint32_t idx = static_cast<uint32_t>(bulk->type_fields.size());
      bulk->fields_by_type[tf.type_name].push_back(idx);
      bulk->type_fields.push_back(tf);
    }
    for (const auto& key : fdata->import_keys) {
      bulk->importers_by_key[key].push_back(rel);
    }

    bulk->file_by_path[rel] = file_idx;
    bulk->files.push_back(std::move(fdata));
    snap->file_by_path[rel] = file_idx;
    snap->files.push_back(std::move(legacy_file));
  }

  snap->symbols = bulk->symbols;
  snap->symbols_by_name = bulk->symbols_by_name;
  snap->total_symbols = bulk->symbols.size();
  snap->total_refs = bulk->refs.size();
  snap->bulk = std::move(bulk);
  snap->generation = next_gen_++;

  {
    std::lock_guard<std::mutex> slk(snap_mu_);
    snapshot_ = std::move(snap);
  }
  return true;
}

bool SymCoprocessor::reindex_file(std::string_view rel_path) {
  std::lock_guard<std::mutex> wlk(writer_mu_);
  const std::string norm = normalize_rel_path(rel_path);
  if (norm.empty()) return false;

  std::error_code ec;
  const fs::path root(root_);
  if (!fs::is_directory(root, ec) || ec) return false;
  const fs::path real_root = fs::weakly_canonical(root, ec);
  if (ec) return false;

  ScopedFd root_fd(::open(real_root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!root_fd.valid()) return false;

  std::shared_ptr<const SymSnapshot> cur;
  {
    std::lock_guard<std::mutex> slk(snap_mu_);
    cur = snapshot_;
  }
  const bool was_indexed = cur && cur->file_by_path.count(norm) > 0;

  if (is_secret_path(norm)) {
    // Reject secret paths cleanly; if somehow previously indexed, evict it.
    if (!was_indexed) return false;
    auto next = std::make_shared<SymSnapshot>();
    next->root = real_root.string();
    next->bulk = cur->bulk;
    next->file_by_path = cur->file_by_path;
    next->overrides = cur->overrides;
    next->total_symbols = cur->total_symbols;
    next->total_refs = cur->total_refs;
    if (auto oit = cur->overrides.find(norm); oit != cur->overrides.end()) {
      if (oit->second) {
        next->total_symbols -=
            std::min(next->total_symbols, oit->second->symbols.size());
        next->total_refs -=
            std::min(next->total_refs, oit->second->refs.size());
      }
    } else if (cur->bulk) {
      auto bit = cur->bulk->file_by_path.find(norm);
      if (bit != cur->bulk->file_by_path.end()) {
        next->total_symbols -= std::min(
            next->total_symbols, cur->bulk->files[bit->second]->symbols.size());
        next->total_refs -= std::min(
            next->total_refs, cur->bulk->files[bit->second]->refs.size());
      }
    }
    next->file_by_path.erase(norm);
    if (cur->bulk && cur->bulk->file_by_path.count(norm) > 0) {
      next->overrides[norm] = nullptr;
    } else {
      next->overrides.erase(norm);
    }
    rebuild_overlay_indices(*next);
    next->generation = next_gen_++;
    std::lock_guard<std::mutex> slk(snap_mu_);
    snapshot_ = std::move(next);
    return true;
  }

  const std::string ext = fs::path(norm).extension().string();
  if (!is_source_extension(ext)) {
    return false;
  }

  std::string data;
  dev_t dev = 0;
  ino_t ino = 0;
  bool not_found = false;
  const bool ok = read_confined_file(root_fd.fd, norm, opts_.max_file_bytes,
                                     data, dev, ino, not_found);
  if (!ok && !not_found) {
    // Symlink, oversized file, non-regular file, or permission error -> fail closed.
    return false;
  }
  if (!ok && not_found && !was_indexed) {
    return false; // file never existed in index or on disk
  }

  auto next = std::make_shared<SymSnapshot>();
  next->root = real_root.string();
  next->bulk = cur && cur->bulk ? cur->bulk : std::make_shared<SymBulkIndex>();
  if (cur) {
    next->file_by_path = cur->file_by_path;
    next->overrides = cur->overrides;
    next->total_symbols = cur->total_symbols;
    next->total_refs = cur->total_refs;
  }

  // Subtract previous symbol/ref contribution for `norm` if it existed.
  if (was_indexed) {
    if (auto oit = next->overrides.find(norm); oit != next->overrides.end()) {
      if (oit->second) {
        next->total_symbols -=
            std::min(next->total_symbols, oit->second->symbols.size());
        next->total_refs -=
            std::min(next->total_refs, oit->second->refs.size());
      }
    } else {
      auto bit = next->bulk->file_by_path.find(norm);
      if (bit != next->bulk->file_by_path.end()) {
        next->total_symbols -= std::min(
            next->total_symbols, next->bulk->files[bit->second]->symbols.size());
        next->total_refs -= std::min(
            next->total_refs, next->bulk->files[bit->second]->refs.size());
      }
    }
  }

  if (not_found) {
    // File was deleted on disk: remove from snapshot.
    next->file_by_path.erase(norm);
    if (next->bulk->file_by_path.count(norm) > 0) {
      next->overrides[norm] = nullptr;
    } else {
      next->overrides.erase(norm);
    }
  } else {
    if (!was_indexed && next->file_by_path.size() >= opts_.max_files) {
      return false;
    }
    auto fdata = scan_file_data(norm, data, opts_);
    if (fdata->symbols.size() > opts_.max_symbols ||
        next->total_symbols > opts_.max_symbols - fdata->symbols.size()) {
      const size_t avail = opts_.max_symbols > next->total_symbols
                               ? opts_.max_symbols - next->total_symbols
                               : 0;
      fdata->symbols.resize(avail);
    }
    if (fdata->refs.size() > opts_.max_total_refs ||
        next->total_refs > opts_.max_total_refs - fdata->refs.size()) {
      const size_t avail = opts_.max_total_refs > next->total_refs
                               ? opts_.max_total_refs - next->total_refs
                               : 0;
      fdata->refs.resize(avail);
    }
    next->total_symbols += fdata->symbols.size();
    next->total_refs += fdata->refs.size();
    next->overrides[norm] = std::move(fdata);
    next->file_by_path[norm] = static_cast<uint32_t>(next->file_by_path.size());
  }

  rebuild_overlay_indices(*next);
  next->generation = next_gen_++;
  {
    std::lock_guard<std::mutex> slk(snap_mu_);
    snapshot_ = std::move(next);
  }
  return true;
}

CoResult SymCoprocessor::execute(const CoRequest& req, CancelFlag& cancel_flag) {
  auto snap = snapshot();
  if (!snap || (snap->generation == 0 && req.inline_files.empty())) {
    return CoResult::fail(ErrorCode::InvalidQuery);
  }
  if (req.snapshot_gen != 0 && req.snapshot_gen != snap->generation) {
    return CoResult::fail(ErrorCode::InvalidQuery);
  }
  // Normalize space-separated forms (`sig foo`, `find foo`, `callers foo`, `imports foo`, `file foo`)
  // into canonical colon-separated commands while preserving existing `cmd:arg` queries.
  std::string q = trim(req.query);
  if (q.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
  {
    static constexpr std::string_view kCmds[] = {
        "sig", "file", "tests", "find", "callers", "refs", "fields", "imports"};
    for (std::string_view cmd : kCmds) {
      if (q.size() > cmd.size() + 1 && starts_with(q, cmd) &&
          std::isspace(static_cast<unsigned char>(q[cmd.size()]))) {
        q = std::string(cmd) + ":" + trim(std::string_view(q).substr(cmd.size() + 1));
        break;
      }
    }
  }

  auto cancelled = [&] {
    return cancel_flag.load(std::memory_order_acquire);
  };

  // OMNI-ONLY (Gate G4.0): Request-scoped fenced code block auto-indexing with
  // strict 5 ms parse budget (zero TTFT stall; marks status="PARTIAL" if capped).
  bool inline_partial = req.inline_files_truncated;
  if (!req.inline_files.empty()) {
    auto merged = std::make_shared<SymSnapshot>(*snap);
    const Clock::time_point inline_deadline = Clock::now() + std::chrono::milliseconds(5);
    for (const auto& inf : req.inline_files) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (Clock::now() >= inline_deadline) {
        inline_partial = true;
        break;
      }
      if (inf.path.empty() || inf.content.empty()) continue;
      ts_wb::TsLang tlang = ts_wb::lang_from_name(inf.lang);
      if (tlang == ts_wb::TsLang::Unknown) tlang = ts_wb::lang_from_path(inf.path);
      if (tlang != ts_wb::TsLang::Unknown) {
        bool to = false;
        auto fdata = scan_file_data_ts(inf.path, inf.content, tlang, opts_,
                                       inline_deadline, true, &cancel_flag, to);
        if (to) {
          inline_partial = true;
          if (!fdata->symbols.empty() || !fdata->imports.empty()) {
            merged->overrides[inf.path] = std::move(fdata);
          }
          break;
        }
        merged->overrides[inf.path] = std::move(fdata);
      } else if (is_legacy_regex_ext(inf.path)) {
        merged->overrides[inf.path] = scan_file_data(inf.path, inf.content, opts_);
      }
    }
    rebuild_overlay_indices(*merged);
    snap = std::move(merged);
  }

  auto finish_ok = [&](std::string payload, bool empty_hit = false,
                       bool warn_sig = false) -> CoResult {
    CoResult res = CoResult::ok(std::move(payload));
    res.has_cos_meta = true;
    if (empty_hit) {
      res.cos_status = COS_STATUS_EMPTY;
      res.cos_code = COS_CODE_UNKNOWN;
      res.cos_severity = inline_partial ? COS_SEVERITY_WARN : COS_SEVERITY_INFO;
    } else {
      res.cos_status = inline_partial ? COS_STATUS_PARTIAL : COS_STATUS_OK;
      res.cos_code = COS_CODE_EXACT;
      res.cos_severity = (warn_sig || inline_partial) ? COS_SEVERITY_WARN : COS_SEVERITY_INFO;
    }
    return res;
  };

  const CoProcessorLimits lim = limits();
  const uint64_t budget =
      (req.deterministic_budget > 0)
          ? std::min(req.deterministic_budget, lim.deterministic_budget)
          : lim.deterministic_budget;
  uint64_t ops = 0;
  auto step_budget = [&](uint64_t cost = 1) -> bool {
    if (cost > budget || ops > budget - cost) return false;
    ops += cost;
    return true;
  };

  const size_t out_cap = lim.max_output_bytes;
  std::string out;

  auto append_line = [&](const std::string& line) -> bool {
    const size_t extra = out.empty() ? line.size() : line.size() + 1;
    if (extra > out_cap || out.size() > out_cap - extra) return false;
    if (!out.empty()) out.push_back('\n');
    out.append(line);
    return true;
  };

  const auto& bulk = snap->bulk;
  auto is_overridden = [&](const std::string& path) -> bool {
    return snap->overrides.count(path) > 0;
  };

  auto lookup_file_data =
      [&](const std::string& path) -> std::shared_ptr<const SymFileData> {
    auto oit = snap->overrides.find(path);
    if (oit != snap->overrides.end()) return oit->second; // nullptr if deleted
    if (!bulk) return nullptr;
    auto bit = bulk->file_by_path.find(path);
    if (bit == bulk->file_by_path.end()) return nullptr;
    return bulk->files[bit->second];
  };

  // 1. sig:<name>
  if (starts_with(q, "sig:")) {
    const std::string name = q.substr(4);
    if (name.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    std::vector<const SymSymbol*> hits;
    if (bulk) {
      auto it = bulk->symbols_by_name.find(name);
      if (it != bulk->symbols_by_name.end()) {
        for (uint32_t idx : it->second) {
          if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
          if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
          if (idx >= bulk->symbols.size()) continue;
          const SymSymbol& s = bulk->symbols[idx];
          if (!is_overridden(s.path)) hits.push_back(&s);
        }
      }
    }
    auto oit = snap->overlay_symbols_by_name.find(name);
    if (oit != snap->overlay_symbols_by_name.end()) {
      for (const SymSymbol& s : oit->second) {
        if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
        if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
        hits.push_back(&s);
      }
    }
    if (hits.empty()) {
      // Fallback to curated `symbols.sig` + built-in stdlib signature table.
      const auto sig_hits = sigs_ ? sigs_->lookup(name) : std::vector<sym_detail::SigRecord>{};
      if (sig_hits.empty()) return finish_ok("(no match)", /*empty_hit=*/true);
      bool warn_sig = sig_hits.size() > 1;
      for (const auto& rec : sig_hits) {
        if (rec.variadic) warn_sig = true;
        if (!append_line("sig:" + rec.name + " -> " + rec.signature + " (" + rec.source + ")")) {
          return CoResult::fail(ErrorCode::LimitExceeded);
        }
      }
      return finish_ok(std::move(out), /*empty_hit=*/false, warn_sig);
    }
    std::sort(hits.begin(), hits.end(),
              [](const SymSymbol* a, const SymSymbol* b) {
                return a->path != b->path ? a->path < b->path : a->line < b->line;
              });
    bool warn_sig = hits.size() > 1;
    for (const SymSymbol* s : hits) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      if (sym_detail::CuratedSigTable::signature_is_variadic(s->signature)) warn_sig = true;
      if (!append_line(sym_line(*s))) {
        return CoResult::fail(ErrorCode::LimitExceeded);
      }
    }
    return finish_ok(std::move(out), /*empty_hit=*/false, warn_sig);
  }

  // 2. file:<rel_path>
  if (starts_with(q, "file:")) {
    const std::string path = q.substr(5);
    if (path.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
    auto f = lookup_file_data(path);
    if (!f) return finish_ok("(no match)", /*empty_hit=*/true);
    for (const SymSymbol& s : f->symbols) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      if (!append_line(s.name + " (" + s.kind + ") " + s.path + ":" +
                       std::to_string(s.line))) {
        return CoResult::fail(ErrorCode::LimitExceeded);
      }
    }
    if (out.empty()) return finish_ok("(no symbols)", /*empty_hit=*/true);
    return finish_ok(std::move(out));
  }

  // 3. tests:<rel_path_or_substr>
  if (starts_with(q, "tests:")) {
    const std::string needle = q.substr(6);
    if (needle.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    std::vector<const SymTestTitle*> hits;
    if (bulk) {
      for (const auto& f : bulk->files) {
        if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
        if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
        if (is_overridden(f->path)) continue;
        if (f->path.find(needle) == std::string::npos) continue;
        for (const auto& t : f->tests) {
          if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
          hits.push_back(&t);
        }
      }
    }
    for (const auto& [p, f] : snap->overrides) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      if (!f || p.find(needle) == std::string::npos) continue;
      for (const auto& t : f->tests) {
        if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
        hits.push_back(&t);
      }
    }
    if (hits.empty()) return finish_ok("(no match)", /*empty_hit=*/true);
    std::sort(hits.begin(), hits.end(),
              [](const SymTestTitle* a, const SymTestTitle* b) {
                return a->path != b->path ? a->path < b->path : a->line < b->line;
              });
    for (const SymTestTitle* t : hits) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      if (!append_line(test_line(*t))) {
        return CoResult::fail(ErrorCode::LimitExceeded);
      }
    }
    return finish_ok(std::move(out));
  }

  // 4. find:<substr> (bounded top-8, deterministic sorted)
  if (starts_with(q, "find:")) {
    const std::string needle = q.substr(5);
    if (needle.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    std::vector<std::string> names;
    if (bulk) {
      for (const auto& [name, indices] : bulk->symbols_by_name) {
        if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
        if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
        (void)indices;
        if (name.find(needle) != std::string::npos) names.push_back(name);
      }
    }
    for (const auto& [name, syms] : snap->overlay_symbols_by_name) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      (void)syms;
      if (name.find(needle) != std::string::npos) names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());

    size_t count = 0;
    for (const std::string& name : names) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      std::vector<const SymSymbol*> hits;
      if (bulk) {
        auto bit = bulk->symbols_by_name.find(name);
        if (bit != bulk->symbols_by_name.end()) {
          for (uint32_t idx : bit->second) {
            if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
            if (idx < bulk->symbols.size() &&
                !is_overridden(bulk->symbols[idx].path)) {
              hits.push_back(&bulk->symbols[idx]);
            }
          }
        }
      }
      auto oit = snap->overlay_symbols_by_name.find(name);
      if (oit != snap->overlay_symbols_by_name.end()) {
        for (const auto& s : oit->second) {
          if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
          hits.push_back(&s);
        }
      }
      std::sort(hits.begin(), hits.end(),
                [](const SymSymbol* a, const SymSymbol* b) {
                  return a->path != b->path ? a->path < b->path
                                            : a->line < b->line;
                });
      for (const SymSymbol* s : hits) {
        if (!append_line(sym_line(*s))) {
          return CoResult::fail(ErrorCode::LimitExceeded);
        }
        if (++count >= kFindTopK) return finish_ok(std::move(out));
      }
    }
    if (out.empty()) {
      // Fallback search in curated `symbols.sig` table.
      const auto sig_hits = sigs_ ? sigs_->search(needle, kFindTopK) : std::vector<sym_detail::SigRecord>{};
      if (sig_hits.empty()) return finish_ok("(no match)", /*empty_hit=*/true);
      bool warn_sig = sig_hits.size() > 1;
      for (const auto& rec : sig_hits) {
        if (rec.variadic) warn_sig = true;
        if (!append_line("sig:" + rec.name + " -> " + rec.signature + " (" + rec.source + ")")) {
          return CoResult::fail(ErrorCode::LimitExceeded);
        }
      }
      return finish_ok(std::move(out), /*empty_hit=*/false, warn_sig);
    }
    return finish_ok(std::move(out));
  }

  // 5. callers:<name> (alias refs:<name>) — bounded top-K call-sites/refs
  if (starts_with(q, "callers:") || starts_with(q, "refs:")) {
    const std::string name = starts_with(q, "callers:") ? q.substr(8) : q.substr(5);
    if (name.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    std::vector<const SymRef*> hits;
    if (bulk) {
      auto bit = bulk->refs_by_name.find(name);
      if (bit != bulk->refs_by_name.end()) {
        for (uint32_t idx : bit->second) {
          if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
          if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
          if (idx >= bulk->refs.size()) continue;
          const SymRef& r = bulk->refs[idx];
          if (!is_overridden(r.path)) hits.push_back(&r);
        }
      }
    }
    auto oit = snap->overlay_refs_by_name.find(name);
    if (oit != snap->overlay_refs_by_name.end()) {
      for (const SymRef& r : oit->second) {
        if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
        if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
        hits.push_back(&r);
      }
    }
    if (hits.empty()) return finish_ok("(no match)", /*empty_hit=*/true);
    std::sort(hits.begin(), hits.end(), [](const SymRef* a, const SymRef* b) {
      return a->path != b->path ? a->path < b->path : a->line < b->line;
    });
    size_t count = 0;
    for (const SymRef* r : hits) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      if (!append_line(ref_line(*r))) {
        return CoResult::fail(ErrorCode::LimitExceeded);
      }
      if (++count >= kCallersTopK) break;
    }
    return finish_ok(std::move(out));
  }

  // 6. fields:<TypeName> — compact {field: type} summary
  if (starts_with(q, "fields:")) {
    const std::string type_name = q.substr(7);
    if (type_name.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    std::vector<const SymTypeFields*> hits;
    if (bulk) {
      auto bit = bulk->fields_by_type.find(type_name);
      if (bit != bulk->fields_by_type.end()) {
        for (uint32_t idx : bit->second) {
          if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
          if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
          if (idx >= bulk->type_fields.size()) continue;
          const SymTypeFields& tf = bulk->type_fields[idx];
          if (!is_overridden(tf.path)) hits.push_back(&tf);
        }
      }
    }
    auto oit = snap->overlay_fields_by_type.find(type_name);
    if (oit != snap->overlay_fields_by_type.end()) {
      for (const SymTypeFields& tf : oit->second) {
        if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
        if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
        hits.push_back(&tf);
      }
    }
    if (hits.empty()) return finish_ok("(no match)", /*empty_hit=*/true);
    std::sort(hits.begin(), hits.end(),
              [](const SymTypeFields* a, const SymTypeFields* b) {
                return a->path != b->path ? a->path < b->path : a->line < b->line;
              });
    for (const SymTypeFields* tf : hits) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      if (!append_line(fields_line(*tf))) {
        return CoResult::fail(ErrorCode::LimitExceeded);
      }
    }
    return finish_ok(std::move(out));
  }

  // 7. imports:<rel_path> — compact imports + exports + importers summary
  if (starts_with(q, "imports:")) {
    const std::string path = q.substr(8);
    if (path.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
    auto f = lookup_file_data(path);
    if (!f) return finish_ok("(no match)", /*empty_hit=*/true);

    std::vector<std::string> importers;
    const auto keys = target_import_keys(path);
    for (const std::string& k : keys) {
      if (cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
      if (bulk) {
        auto bit = bulk->importers_by_key.find(k);
        if (bit != bulk->importers_by_key.end()) {
          for (const std::string& imp : bit->second) {
            if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
            if (imp != path && !is_overridden(imp)) {
              importers.push_back(imp);
            }
          }
        }
      }
      auto oit = snap->overlay_importers_by_key.find(k);
      if (oit != snap->overlay_importers_by_key.end()) {
        for (const std::string& imp : oit->second) {
          if (!step_budget()) return CoResult::fail(ErrorCode::Timeout);
          if (imp != path) importers.push_back(imp);
        }
      }
    }
    std::sort(importers.begin(), importers.end());
    importers.erase(std::unique(importers.begin(), importers.end()),
                    importers.end());

    if (!append_line("imports:" + path) ||
        !append_line("imports: " + format_list(f->imports)) ||
        !append_line("exports: " + format_list(f->exports)) ||
        !append_line("importers: " + format_list(importers))) {
      return CoResult::fail(ErrorCode::LimitExceeded);
    }
    return finish_ok(std::move(out));
  }

  return CoResult::fail(ErrorCode::InvalidQuery);
}

} // namespace coproc
