// coproc_proto — Co-Processor #1: <sym> local read-only codebase index.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_SYM_COPROC_HPP
#define COPROC_SYM_COPROC_HPP

#include <coproc/bus.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace coproc {

namespace sym_detail {
class CuratedSigTable;
}

struct SymSymbol {
  std::string name;
  std::string signature; // exact line, trimmed
  std::string path;      // workspace-relative generic path
  uint32_t line = 0;
  std::string kind;      // function|class|struct|interface|type|const|enum|def
};

struct SymTestTitle {
  std::string title;
  std::string path;
  uint32_t line = 0;
  std::string kind; // test|it|describe|suite
};

struct SymRef {
  std::string name;
  std::string path;
  uint32_t line = 0;
  std::string snippet; // bounded trimmed line context
};

struct SymTypeFields {
  std::string type_name;
  std::string kind; // struct|class|interface|type
  std::string path;
  uint32_t line = 0;
  std::vector<std::pair<std::string, std::string>> fields; // (field_name, type_str)
};

struct SymImportsExports {
  std::vector<std::string> imports;
  std::vector<std::string> exports;
};

struct SymFile {
  std::string path;
  std::vector<uint32_t> symbol_indices;
  std::vector<SymTestTitle> tests;
  std::vector<std::string> imports;
  std::vector<std::string> exports;
};

/// Immutable parsed data for a single source file. Shared across incremental
/// snapshots via shared_ptr without copying unchanged files.
struct SymFileData {
  std::string path;
  std::vector<SymSymbol> symbols;
  std::vector<SymTestTitle> tests;
  std::vector<SymRef> refs;
  std::vector<SymTypeFields> type_fields;
  std::vector<std::string> imports;
  std::vector<std::string> exports;
  std::vector<std::string> import_keys; // canonical lookup keys for reverse edges
};

/// Immutable bulk index built by reindex() and shared across incremental
/// reindex_file() snapshots.
struct SymBulkIndex {
  std::vector<std::shared_ptr<const SymFileData>> files; // sorted by path
  std::unordered_map<std::string, uint32_t> file_by_path;
  std::vector<SymSymbol> symbols; // sorted by (path, line)
  std::unordered_map<std::string, std::vector<uint32_t>> symbols_by_name;
  std::vector<SymRef> refs; // sorted by (path, line, name)
  std::unordered_map<std::string, std::vector<uint32_t>> refs_by_name;
  std::vector<SymTypeFields> type_fields; // sorted by (path, line, type_name)
  std::unordered_map<std::string, std::vector<uint32_t>> fields_by_type;
  std::unordered_map<std::string, std::vector<std::string>> importers_by_key;
};

/// Immutable snapshot published via mutex-guarded shared_ptr swap.
/// Readers acquire a shared_ptr copy under a brief lock and execute the entire
/// query without holding any lock against the immutable snapshot.
struct SymSnapshot {
  uint64_t generation = 0;
  std::string root;
  size_t total_symbols = 0;
  size_t total_refs = 0;

  // Populated on full reindex() for direct inspection; file_by_path is always
  // kept current across both reindex() and incremental reindex_file().
  std::vector<SymSymbol> symbols;
  std::vector<SymFile> files;
  std::unordered_map<std::string, uint32_t> file_by_path;
  std::unordered_map<std::string, std::vector<uint32_t>> symbols_by_name;

  // Two-layer immutable COW backing for <1 ms incremental reindex_file().
  std::shared_ptr<const SymBulkIndex> bulk;
  // Path -> parsed file data (nullptr marks a file deleted from bulk).
  std::unordered_map<std::string, std::shared_ptr<const SymFileData>> overrides;
  std::unordered_map<std::string, std::vector<SymSymbol>> overlay_symbols_by_name;
  std::unordered_map<std::string, std::vector<SymRef>> overlay_refs_by_name;
  std::unordered_map<std::string, std::vector<SymTypeFields>> overlay_fields_by_type;
  std::unordered_map<std::string, std::vector<std::string>> overlay_importers_by_key;
};

struct SymIndexOptions {
  size_t max_files = 200'000;
  size_t max_file_bytes = 4u * 1024u * 1024u;
  size_t max_symbols = 1'000'000;
  size_t max_tests_per_file = 100'000;
  size_t max_refs_per_file = 50'000;
  size_t max_total_refs = 2'000'000;
  size_t max_fields_per_type = 64;
};

class SymCoprocessor final : public ICoprocessor {
public:
  explicit SymCoprocessor(std::string workspace_root,
                          SymIndexOptions opts = {});
  ~SymCoprocessor() override;

  /// OMNI-ONLY (Gate G4.0): Load additional curated signatures from a `symbols.sig` file.
  size_t load_sig_file(const std::string& path);

  std::string tag() const override { return "sym"; }
  PermissionClass permission() const override {
    return PermissionClass::LocalReadOnlyIndex;
  }
  CoProcessorLimits limits() const override {
    CoProcessorLimits l;
    l.max_input_bytes = 1024;
    l.max_output_bytes = 4096;
    l.deterministic_budget = 2'000'000;
    l.timeout = std::chrono::milliseconds(250);
    return l;
  }

  CoResult execute(const CoRequest& req, CancelFlag& cancel_flag) override;

  /// Builds a complete immutable snapshot and publishes it atomically under a
  /// writer lock with strictly monotonic generation. Returns false on root
  /// confinement failure.
  bool reindex();

  /// Incrementally re-scans a single modified, added, or deleted workspace-
  /// relative file and publishes a new immutable snapshot with generation + 1.
  /// Rejects traversal, absolute paths, symlinks, non-regular files, oversized
  /// files, and secret paths (returns false without mutating the snapshot).
  bool reindex_file(std::string_view rel_path);

  std::shared_ptr<const SymSnapshot> snapshot() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return snapshot_;
  }
  uint64_t snapshot_gen() const {
    auto s = snapshot();
    return s ? s->generation : 0;
  }

  const std::string& workspace_root() const { return root_; }

  // Exposed for direct unit testing of the scanners.
  static std::vector<SymSymbol> scan_source(const std::string& rel_path,
                                            std::string_view content);
  static std::vector<SymTestTitle> scan_tests(const std::string& rel_path,
                                              std::string_view content);
  static std::vector<SymRef> scan_refs(const std::string& rel_path,
                                       std::string_view content);
  static std::vector<SymTypeFields> scan_fields(const std::string& rel_path,
                                                std::string_view content);
  static SymImportsExports scan_imports(const std::string& rel_path,
                                        std::string_view content);

  static bool is_secret_path(std::string_view path);

private:
  std::string root_;
  SymIndexOptions opts_;
  mutable std::mutex writer_mu_; // serializes reindex() and reindex_file()
  mutable std::mutex snap_mu_;   // brief lock for shared_ptr publication/copy
  uint64_t next_gen_ = 1;        // guarded by writer_mu_
  std::shared_ptr<const SymSnapshot> snapshot_; // guarded by snap_mu_
  std::unique_ptr<sym_detail::CuratedSigTable> sigs_;
};

} // namespace coproc

#endif // COPROC_SYM_COPROC_HPP
