/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * cos_bus_abi_v1.hpp — C++20 interface for frozen cos_bus_abi_v1:
 *  - Deterministic 1-line canonical observation envelope formatter & injection-safe escaping
 *  - Per-turn resource ledger (`CosTurnLedger`) with duplicate-call loop breaker
 *    and monotonic cancellation-safe `request_gen_id` atomic commit guard
 *  - Cloneable `CoprocSession` interface (`create_session`, `exec`, `clone_session`,
 *    `reset_turn`, `commit_if_gen`) backed by versioned C ABI structs
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef COPROC_COS_BUS_ABI_V1_HPP
#define COPROC_COS_BUS_ABI_V1_HPP

#include <coproc/bus.hpp>
#include <coproc/cos_bus_abi_v1.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>

namespace coproc {

struct CosEnvelopeOptions {
  size_t max_payload_bytes = COS_ENVELOPE_DEFAULT_MAX_BYTES;
  size_t max_payload_tokens = COS_ENVELOPE_DEFAULT_MAX_TOKENS;
  bool mark_truncated_partial = true;

  static CosEnvelopeOptions from_c(const CosEnvelopeOptionsC* c) noexcept;
};

struct CosEnvelopeMeta {
  uint64_t call_id = 0;
  std::string tag; // e.g. "kb", "math", ...
  CosStatus status = COS_STATUS_OK;
  CosCode code = COS_CODE_EXACT;
  CosSeverity severity = COS_SEVERITY_INFO;
  int32_t hits = -1;     // >= 0 emits hits="N"
  std::string pack;      // non-empty emits pack="..."
  bool truncated = false;
};

struct CosFormattedEnvelope {
  std::string text;      // Full `<tag_out ...>...</tag_out>`
  std::string body;      // Escaped & capped body inside the envelope
  CosStatus status = COS_STATUS_OK;
  CosCode code = COS_CODE_EXACT;
  CosSeverity severity = COS_SEVERITY_INFO;
  bool truncated = false;
  uint32_t est_tokens = 0;
};

struct CosLedgerConfig {
  uint32_t max_calls = COS_LEDGER_DEFAULT_MAX_CALLS;
  uint32_t max_obs_tokens = COS_LEDGER_DEFAULT_MAX_OBS_TOKENS;
  uint64_t max_exec_ms = COS_LEDGER_DEFAULT_MAX_EXEC_MS;
  uint32_t reserved_final_ctx = COS_LEDGER_DEFAULT_RESERVED_FINAL_CTX;
  bool duplicate_breaker = true;

  static CosLedgerConfig from_c(const CosLedgerConfigC* c) noexcept;
};

struct CosAdmitResult {
  bool admitted = false;
  uint64_t call_id = 0;
  uint64_t gen_id = 0;
  CosStatus status = COS_STATUS_OK;
  CosCode code = COS_CODE_EXACT;
  CosSeverity severity = COS_SEVERITY_INFO;
};

struct CosCommitResult {
  bool committed = false;
  CosStatus status = COS_STATUS_OK;
  CosCode code = COS_CODE_EXACT;
  CosSeverity severity = COS_SEVERITY_INFO;
};

/// Deterministic token estimator (conservative 4 bytes/token ceiling, >= 1 for non-empty).
uint32_t cos_estimate_tokens(std::string_view s) noexcept;

/// Maps an internal ErrorCode to canonical (CosStatus, CosCode, CosSeverity).
void cos_status_from_error(ErrorCode err,
                           CosStatus& out_status,
                           CosCode& out_code,
                           CosSeverity& out_severity) noexcept;

/// Extracts canonical metadata from a CallOutcome (honoring explicit has_cos_meta if present).
CosEnvelopeMeta cos_meta_from_outcome(std::string_view tag, const CallOutcome& out);

/// Escapes any payload text so it can NEVER break out of `<*_out>...</*_out>`,
/// legacy `[COPROC_RESULT]...[/COPROC_RESULT]`, or inject executable tool/think tags,
/// while keeping normal code syntax (`Vec<T>`, `a < b`, `ptr->x`) readable.
std::string cos_escape_payload(std::string_view raw);

/// Sanitizes an attribute value to a single-line, quote/angle-bracket-free string.
std::string cos_escape_attr(std::string_view raw);

/// Formats a deterministic 1-line canonical observation envelope:
///   `<kb_out call_id="1" status="OK" code="EXACT" severity="INFO" ...>...</kb_out>`
/// Applies injection-safe escaping and per-call byte/token truncation caps cleanly.
CosFormattedEnvelope cos_format_observation_envelope(
    const CosEnvelopeMeta& meta,
    std::string_view raw_payload,
    const CosEnvelopeOptions& opts = {});

/// Thread-safe per-turn resource ledger with duplicate-call loop breaker and
/// monotonic cancellation-safe generation IDs (`request_gen_id`).
class CosTurnLedger {
public:
  explicit CosTurnLedger(CosLedgerConfig cfg = {});
  CosTurnLedger(const CosTurnLedger& other);
  CosTurnLedger& operator=(const CosTurnLedger& other);

  const CosLedgerConfig& config() const noexcept { return cfg_; }

  uint64_t current_gen() const noexcept;
  uint64_t next_call_id() const noexcept;

  /// Increments monotonic `request_gen_id` and resets per-turn counters + duplicate set.
  /// Any late async worker holding an older `gen_id` is rejected with `COS_CODE_STALE_GEN`.
  uint64_t reset_turn();

  /// Invalidates the current generation without clearing turn history? No — increments
  /// `request_gen_id` immediately so in-flight async calls cannot commit.
  uint64_t invalidate_generation();

  /// Computes remaining observation token headroom given caller's remaining context.
  uint32_t available_obs_tokens(uint32_t remaining_ctx_tokens) const noexcept;

  /// Admits a call into the current turn, enforcing call/token/time/reserved-ctx caps
  /// and the duplicate-identical-call loop breaker.
  CosAdmitResult try_admit(std::string_view tag,
                           std::string_view canonical_query,
                           uint32_t remaining_ctx_tokens,
                           uint64_t expected_gen_id = 0);

  /// Atomically commits resource usage iff `gen_id == current_gen_id`.
  /// If `gen_id != current_gen_id`, performs ZERO state mutations and returns `COS_CODE_STALE_GEN`.
  CosCommitResult commit_if_gen(uint64_t gen_id,
                                uint32_t obs_tokens,
                                uint64_t exec_ms,
                                uint32_t remaining_ctx_tokens);

  /// Releases an admitted in-flight slot without charging calls/tokens (e.g. on cancellation
  /// within the same generation). No-op if `gen_id != current_gen_id`.
  void release_inflight_if_gen(uint64_t gen_id);

  CosLedgerStatsC stats() const noexcept;

private:
  CosLedgerConfig cfg_;
  mutable std::mutex mu_;
  uint64_t current_gen_id_ = 1;
  uint64_t next_call_id_ = 1;
  uint32_t calls_used_ = 0;
  uint32_t in_flight_ = 0;
  uint32_t obs_tokens_used_ = 0;
  uint64_t exec_ms_used_ = 0;
  std::unordered_set<std::string> seen_calls_;
};

struct CosExecRequest {
  std::string tag;
  std::string query;
  uint32_t remaining_ctx_tokens = 8192;
  uint64_t expected_gen_id = 0; // 0 = use current gen; >0 requires exact gen match
  uint64_t snapshot_gen = 0;
};

struct CosExecResult {
  uint64_t call_id = 0;
  uint64_t gen_id = 0;
  CosTagId tag_id = COS_TAG_UNKNOWN;
  CosStatus status = COS_STATUS_OK;
  CosCode code = COS_CODE_EXACT;
  CosSeverity severity = COS_SEVERITY_INFO;
  uint32_t obs_tokens = 0;
  uint64_t exec_ms = 0;
  int32_t hits = -1;
  std::string pack;
  bool truncated = false;
  bool committed = false;
  std::string envelope; // Canonical `<*_out ...>...</*_out>`
  std::string payload;  // Raw payload (empty on error)
};

/// Cloneable session over a shared read-only/thread-safe CoprocBus.
/// Cloning deep-copies the turn ledger, duplicate set, and config so speculative forks
/// never mutate parent session state.
class CoprocSession {
public:
  static std::unique_ptr<CoprocSession> create_session(
      CoprocBus& bus,
      std::string tenant = "default",
      CosLedgerConfig ledger_cfg = {},
      CosEnvelopeOptions env_opts = {},
      std::vector<std::string> skillpacks = {});

  std::unique_ptr<CoprocSession> clone_session() const;

  uint64_t reset_turn();
  uint64_t invalidate_generation();
  uint64_t current_gen() const noexcept;

  CosCommitResult commit_if_gen(uint64_t gen_id,
                                uint32_t obs_tokens,
                                uint64_t exec_ms,
                                uint32_t remaining_ctx_tokens);

  CosExecResult exec(const CosExecRequest& req, CancelFlag* external_cancel = nullptr);

  CosLedgerStatsC stats() const noexcept { return ledger_.stats(); }
  const std::string& tenant() const noexcept { return tenant_; }
  const std::vector<std::string>& mounted_skillpacks() const noexcept { return mounted_skillpacks_; }
  void set_mounted_skillpacks(std::vector<std::string> packs) { mounted_skillpacks_ = std::move(packs); }
  const std::vector<InlineFile>& inline_files() const noexcept { return inline_files_; }
  bool inline_files_truncated() const noexcept { return inline_files_truncated_; }
  void set_inline_files(std::vector<InlineFile> files, bool truncated = false) {
    inline_files_ = std::move(files);
    inline_files_truncated_ = truncated;
  }
  const CosLedgerConfig& ledger_config() const noexcept { return ledger_.config(); }
  const CosEnvelopeOptions& envelope_options() const noexcept { return env_opts_; }

private:
  CoprocSession(CoprocBus& bus,
                std::string tenant,
                CosTurnLedger ledger,
                CosEnvelopeOptions env_opts,
                std::vector<std::string> skillpacks = {},
                std::vector<InlineFile> inline_files = {},
                bool inline_files_truncated = false);

  CoprocBus& bus_;
  uint64_t session_uid_ = 0;
  std::string tenant_;
  CosTurnLedger ledger_;
  CosEnvelopeOptions env_opts_;
  std::vector<std::string> mounted_skillpacks_;
  std::vector<InlineFile> inline_files_;
  bool inline_files_truncated_ = false;
};

} // namespace coproc

#endif // COPROC_COS_BUS_ABI_V1_HPP
