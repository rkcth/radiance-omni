/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * sym_sigs.cpp — Curated `symbols.sig` loader + compact built-in polyglot API
 * signatures for <sym> (`code="UNKNOWN"` when missing, `severity="WARN"` on
 * variadics/overloads).
 */
#include "sym_sigs.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>

namespace coproc::sym_detail {
namespace {

std::string trim_copy(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

std::string_view leaf_name(std::string_view name) {
  size_t pos = name.rfind("::");
  if (pos != std::string_view::npos) return name.substr(pos + 2);
  pos = name.rfind('.');
  if (pos != std::string_view::npos) return name.substr(pos + 1);
  return name;
}

} // namespace

bool CuratedSigTable::signature_is_variadic(std::string_view sig) noexcept {
  if (sig.find("...") != std::string_view::npos) return true;
  if (sig.find("*args") != std::string_view::npos) return true;
  if (sig.find("**kwargs") != std::string_view::npos) return true;
  if (sig.find("params ") != std::string_view::npos) return true;
  return false;
}

void CuratedSigTable::add_builtin(std::string lang, std::string name, std::string sig) {
  SigRecord rec;
  rec.variadic = signature_is_variadic(sig);
  rec.source = "builtin:" + lang;
  rec.lang = std::move(lang);
  rec.name = std::move(name);
  rec.signature = std::move(sig);
  records_.push_back(std::move(rec));
}

CuratedSigTable::CuratedSigTable() {
  // C / POSIX
  add_builtin("c", "printf", "int printf(const char *restrict format, ...)");
  add_builtin("c", "snprintf", "int snprintf(char *restrict s, size_t n, const char *restrict format, ...)");
  add_builtin("c", "memcpy", "void *memcpy(void *restrict dst, const void *restrict src, size_t n)");
  add_builtin("c", "memmove", "void *memmove(void *dst, const void *src, size_t n)");
  add_builtin("c", "qsort", "void qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *))");
  add_builtin("c", "openat", "int openat(int dirfd, const char *pathname, int flags, ...)");
  // C++23
  add_builtin("cpp", "std::bit_cast", "template<class To, class From> constexpr To std::bit_cast(const From& from) noexcept");
  add_builtin("cpp", "std::stoi", "int std::stoi(const std::string& str, std::size_t* pos = nullptr, int base = 10)");
  add_builtin("cpp", "std::stoi", "int std::stoi(const std::wstring& str, std::size_t* pos = nullptr, int base = 10)");
  add_builtin("cpp", "std::expected", "template<class T, class E> class std::expected");
  add_builtin("cpp", "std::span", "template<class T, std::size_t Extent = std::dynamic_extent> class std::span");
  add_builtin("cpp", "std::format", "template<class... Args> std::string std::format(std::format_string<Args...> fmt, Args&&... args)");
  // Rust
  add_builtin("rust", "std::mem::transmute", "pub const unsafe fn transmute<Src, Dst>(src: Src) -> Dst");
  add_builtin("rust", "std::slice::from_raw_parts", "pub const unsafe fn from_raw_parts<'a, T>(data: *const T, len: usize) -> &'a [T]");
  add_builtin("rust", "tokio::select", "macro_rules! tokio::select { ... }");
  // Python
  add_builtin("py", "scipy.stats.ttest_ind", "ttest_ind(a, b, *, axis=0, equal_var=True, nan_policy='propagate', permutations=None, random_state=None, alternative='two-sided', trim=0)");
  add_builtin("py", "sorted", "sorted(iterable, /, *, key=None, reverse=False)");
  add_builtin("py", "print", "print(*args, sep=' ', end='\\n', file=None, flush=False)");
  add_builtin("py", "subprocess.run", "subprocess.run(args, *, stdin=None, input=None, stdout=None, stderr=None, capture_output=False, shell=False, cwd=None, timeout=None, check=False, text=None)");
  // Go
  add_builtin("go", "fmt.Printf", "func Printf(format string, a ...any) (n int, err error)");
  add_builtin("go", "context.WithTimeout", "func WithTimeout(parent Context, timeout time.Duration) (Context, CancelFunc)");
  add_builtin("go", "slices.SortFunc", "func SortFunc[S ~[]E, E any](x S, cmp func(a, b E) int)");
  // TypeScript / JavaScript
  add_builtin("ts", "Array.prototype.slice", "slice(start?: number, end?: number): T[]");
  add_builtin("ts", "Promise.allSettled", "allSettled<T>(values: Iterable<T | PromiseLike<T>>): Promise<PromiseSettledResult<Awaited<T>>[]>");
  // Java
  add_builtin("java", "String.format", "public static String format(String format, Object... args)");
  add_builtin("java", "String.format", "public static String format(Locale l, String format, Object... args)");
  // C#
  add_builtin("cs", "string.Format", "public static string Format(string format, params object?[] args)");
  add_builtin("cs", "string.Format", "public static string Format(IFormatProvider? provider, string format, params object?[] args)");
  // SQLite
  add_builtin("sql", "sqlite3_prepare_v2", "int sqlite3_prepare_v2(sqlite3 *db, const char *zSql, int nByte, sqlite3_stmt **ppStmt, const char **pzTail)");
  // Lua
  add_builtin("lua", "string.format", "string.format(formatstring, ...)");
}

size_t CuratedSigTable::load_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) return 0;
  size_t loaded = 0;
  size_t bytes = 0;
  constexpr size_t kMaxBytes = 512u * 1024u;
  constexpr size_t kMaxEntries = 4096u;
  std::string line;
  while (loaded < kMaxEntries && bytes < kMaxBytes && std::getline(in, line)) {
    bytes += line.size() + 1;
    std::string t = trim_copy(line);
    if (t.empty() || t[0] == '#') continue;
    const size_t p1 = t.find('|');
    if (p1 == std::string::npos) continue;
    const size_t p2 = t.find('|', p1 + 1);
    SigRecord rec;
    if (p2 == std::string::npos) {
      rec.lang = "any";
      rec.name = trim_copy(std::string_view(t).substr(0, p1));
      rec.signature = trim_copy(std::string_view(t).substr(p1 + 1));
    } else {
      rec.lang = trim_copy(std::string_view(t).substr(0, p1));
      rec.name = trim_copy(std::string_view(t).substr(p1 + 1, p2 - p1 - 1));
      rec.signature = trim_copy(std::string_view(t).substr(p2 + 1));
    }
    if (rec.name.empty() || rec.signature.empty()) continue;
    rec.variadic = signature_is_variadic(rec.signature);
    rec.source = "symbols.sig";
    records_.push_back(std::move(rec));
    ++loaded;
  }
  return loaded;
}

std::vector<SigRecord> CuratedSigTable::lookup(std::string_view name) const {
  std::vector<SigRecord> exact;
  std::vector<SigRecord> suffix;
  for (const auto& r : records_) {
    if (r.name == name) {
      exact.push_back(r);
    } else if (leaf_name(r.name) == name) {
      suffix.push_back(r);
    }
  }
  return !exact.empty() ? exact : suffix;
}

std::vector<SigRecord> CuratedSigTable::search(std::string_view needle, size_t limit) const {
  std::vector<SigRecord> out;
  if (needle.empty()) return out;
  for (const auto& r : records_) {
    if (r.name.find(needle) != std::string::npos ||
        r.signature.find(needle) != std::string::npos) {
      out.push_back(r);
      if (out.size() >= limit) break;
    }
  }
  return out;
}

} // namespace coproc::sym_detail
