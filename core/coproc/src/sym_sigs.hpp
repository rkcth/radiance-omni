/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * sym_sigs.hpp — Curated `symbols.sig` loader + built-in polyglot stdlib/API
 * signature table for <sym> (returns UNKNOWN when missing, WARN on variadics
 * and overloaded signatures).
 */
#ifndef COPROC_SYM_SIGS_HPP
#define COPROC_SYM_SIGS_HPP

#include <string>
#include <string_view>
#include <vector>

namespace coproc::sym_detail {

struct SigRecord {
  std::string lang;
  std::string name;      // exact or qualified symbol name
  std::string signature; // canonical declaration
  std::string source;    // e.g. "symbols.sig" or "builtin:c"
  bool variadic = false;
};

class CuratedSigTable {
public:
  CuratedSigTable();

  /// Loads additional `lang|name|signature` lines from a workspace `symbols.sig` file.
  /// Returns number of valid entries loaded. Bounded to <= 4096 entries / 512 KiB.
  size_t load_file(const std::string& path);

  /// Exact lookup by symbol name (or suffix after `.` / `::` if unambiguous).
  std::vector<SigRecord> lookup(std::string_view name) const;

  /// Substring search across curated signatures (bounded to `limit`).
  std::vector<SigRecord> search(std::string_view needle, size_t limit = 8) const;

  /// True if a signature string contains variadic syntax (`...`, `*args`, `**kwargs`, `params `).
  static bool signature_is_variadic(std::string_view sig) noexcept;

private:
  void add_builtin(std::string lang, std::string name, std::string sig);
  std::vector<SigRecord> records_;
};

} // namespace coproc::sym_detail

#endif // COPROC_SYM_SIGS_HPP
