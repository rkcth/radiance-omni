// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Co-Processor #6: <kb> offline real-time read-only local knowledge
// index (exact title + BM25 ranked search over swappable local .jsonl/.md/.txt packs).
// Zero network, zero write-locks, atomic immutable snapshot swap.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_KB_COPROC_HPP
#define COPROC_KB_COPROC_HPP

#include <coproc/bus.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace coproc {

struct KbConfig {
  std::string root_path;      // file (.jsonl/.rkb/.md/.txt) or directory of read-only knowledge files
  std::string skillpacks_dir; // optional single-source-of-truth skillpacks/ dir for `<kb>skill <domain>`
  size_t max_input_bytes = 2048;
  size_t max_output_bytes = 4096;
  size_t max_docs = 200'000;
  size_t max_file_bytes = 64 * 1024 * 1024;
  size_t max_total_bytes = 256 * 1024 * 1024;
  size_t default_top_k = 3;
  size_t max_top_k = 8;
  /* OMNI-ONLY (Gate G4.3): Raise <kb>get cap to 4096B (zero-truncation across all 22,207 docs,
   * bounded inside the per-turn 4,096 obs-token ledger) and widen search lead excerpt to 1200B
   * so multi-hop hub docs (e.g. Vulkan/Metal 1067B) return unclipped on hop-1 search. */
  size_t max_excerpt_bytes = 1200;
  size_t search_lead_excerpt_bytes = 1200;
  size_t search_rest_excerpt_bytes = 140;
  size_t get_body_bytes = 4096;
  size_t max_links_stored = 32;
  size_t max_links_display = 6;
  uint64_t deterministic_budget = 2'000'000;
  std::chrono::milliseconds timeout{500};
  std::string tag = "kb";
  std::vector<std::string> enable_packs;  // optional load-time allowlist (bundles, packs, skillpacks, region:<CODE>, lang:<CODE>)
  std::vector<std::string> disable_packs; // optional load-time denylist (applied after enable_packs)
};

struct KbLink {
  std::string target; // target doc id or canonical title
  std::string rel;    // optional typed edge (default: "see_also")
};

struct KbResolvedLink {
  uint32_t target_idx = 0;
  std::string rel;
};

struct KbDoc {
  std::string id;
  std::string title;
  std::string domain;
  std::string body;
  std::vector<std::string> aliases;
  std::vector<KbLink> links;
  std::string lang; // optional ISO-639-1 language code ("en", "de", "fr", "es", "pt", "it", "nl", ...)
  uint32_t token_count = 0;
  std::string pack;              // optional pack/source identifier (JSON "pack" or file stem)
  std::vector<std::string> tags; // optional stack/topic tags (JSON "tags" array)
  std::string version;           // optional pack version (JSON "version" or "pack@ver")
  std::string bundle;            // optional domain bundle identifier (JSON "bundle", e.g. "code", "world_ref")
  std::string region;            // optional region/jurisdiction code (JSON "region", e.g. "US", "EU", "global")
};

struct KbPosting {
  uint32_t doc_idx = 0;
  uint32_t tf = 0;
};

struct KbSkillpackInfo {
  std::string id;
  std::string semver;
  std::string content_hash;
  std::vector<std::string> kb_doc_prefixes;
  std::string bundle;
};

struct KbSnapshot {
  uint64_t gen = 0;
  std::vector<KbDoc> docs;
  double avg_doc_len = 1.0;
  std::unordered_map<std::string, std::vector<uint32_t>> title_exact; // lowercased title/alias -> doc_idx list
  std::unordered_map<std::string, uint32_t> id_exact;                 // exact id -> doc_idx
  std::unordered_map<std::string, std::vector<KbPosting>> postings;   // term -> postings
  std::vector<std::vector<KbResolvedLink>> edges;                     // pruned, deduped outgoing edges per doc
  std::vector<std::vector<uint32_t>> backlinks;                       // reverse adjacency (on-demand only)
  std::unordered_map<std::string, KbSkillpackInfo> skillpacks;        // pack id -> manifest metadata + kb_doc_prefixes
};

class KbCoprocessor final : public ICoprocessor {
public:
  explicit KbCoprocessor(KbConfig cfg = {});
  ~KbCoprocessor() override = default;

  /// Indexes `cfg_.root_path` into a fresh immutable snapshot and swaps it atomically.
  bool reindex(std::string* err = nullptr);

  /// Loads docs directly in memory (for unit tests and programmatic packs).
  void load_docs(std::vector<KbDoc> docs);

  uint64_t snapshot_gen() const noexcept { return gen_.load(std::memory_order_acquire); }
  size_t doc_count() const;

  std::string tag() const override { return cfg_.tag; }
  PermissionClass permission() const override { return PermissionClass::LocalReadOnlyIndex; }
  CoProcessorLimits limits() const override {
    CoProcessorLimits l;
    l.max_input_bytes = cfg_.max_input_bytes;
    l.max_output_bytes = cfg_.max_output_bytes;
    l.deterministic_budget = cfg_.deterministic_budget;
    l.timeout = cfg_.timeout;
    return l;
  }

  CoResult execute(const CoRequest& req, CancelFlag& cancel_flag) override;

  /* OMNI-ONLY (Gate G4.3 Option ii): Deterministically render a canonical, size-capped
   * `[MOUNTED SKILLPACK: <id>@<semver>]\n<primer.md>\n[KB TOC: <top card slugs>]`
   * system-prefix block for KV prefix-cache reuse (cached by snapshot gen + content hash).
   * Returns empty string (0 bytes) when `packs` is empty or no valid pack resolves. */
  std::string format_mounted_primer(const std::vector<std::string>& packs,
                                    size_t max_bytes_per_pack = 1400,
                                    size_t max_total_bytes = 4200) const;

  const KbConfig& config() const noexcept { return cfg_; }

private:
  std::shared_ptr<const KbSnapshot> load_snapshot() const;
  void publish_snapshot(std::shared_ptr<const KbSnapshot> snap);
  static std::shared_ptr<KbSnapshot> build_snapshot(
      std::vector<KbDoc> docs, uint64_t gen,
      size_t max_links_stored = 32,
      std::unordered_map<std::string, KbSkillpackInfo> skillpacks = {});

  KbConfig cfg_;
  mutable std::mutex snap_mu_;
  std::shared_ptr<const KbSnapshot> snap_;
  mutable std::mutex primer_cache_mu_;
  mutable std::unordered_map<std::string, std::string> primer_cache_;
  std::atomic<uint64_t> gen_{0};
};

/* Standalone Option (ii) mounted primer renderer (usable with or without a loaded KbSnapshot). */
std::string format_mounted_primer_from_dir(const std::string& skillpacks_dir,
                                           const KbSnapshot* snap,
                                           const std::vector<std::string>& packs,
                                           size_t max_bytes_per_pack = 1400,
                                           size_t max_total_bytes = 4200);

} // namespace coproc

#endif // COPROC_KB_COPROC_HPP
