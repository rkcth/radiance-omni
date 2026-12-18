// coproc_proto — clean C++20 co-processor bus primitives.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_TYPES_HPP
#define COPROC_TYPES_HPP

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace coproc {

/// Typed terminal errors. Co-processor calls NEVER return partial output.
enum class ErrorCode : uint8_t {
  Ok = 0,
  LimitExceeded,   // per-call input/output cap, worker hard cap
  Timeout,         // deterministic budget/wall deadline exceeded
  InvalidQuery,    // malformed/unparseable/forbidden query
  BudgetExhausted, // per-turn call count / injected byte budget exhausted
  Cancelled,       // caller cancellation or superseded speculative branch
  Denied,          // tag disabled, origin forbidden, out-of-scope handle
  Internal,
};

constexpr std::string_view to_string(ErrorCode c) noexcept {
  switch (c) {
    case ErrorCode::Ok: return "OK";
    case ErrorCode::LimitExceeded: return "LIMIT_EXCEEDED";
    case ErrorCode::Timeout: return "TIMEOUT";
    case ErrorCode::InvalidQuery: return "INVALID_QUERY";
    case ErrorCode::BudgetExhausted: return "BUDGET_EXHAUSTED";
    case ErrorCode::Cancelled: return "CANCELLED";
    case ErrorCode::Denied: return "DENIED";
    case ErrorCode::Internal: return "INTERNAL";
  }
  return "INTERNAL";
}

/// Scheduler-level trust boundary. Delimiters are NOT a trust boundary.
enum class TokenOrigin : uint8_t {
  ModelSampled = 0, // only origin allowed to open/close a call
  UserPrompt,       // permanently inert
  ToolOutput,       // permanently inert
  EngineInjected,   // permanently inert (incl. co-processor result records)
};

struct Token {
  std::string text;
  TokenOrigin origin = TokenOrigin::ModelSampled;
};

/// OMNI-ONLY (Gate G4.0): Request-scoped fenced code block extracted from incoming
/// `/v1/chat/completions` user messages for zero-TTFT `<sym>` / `<verify lang="diff">`.
struct InlineFile {
  std::string path;    // e.g. "src/foo.rs" or "inline_1.py"
  std::string lang;    // normalized language tag (e.g. "rust", "cpp", "py")
  std::string content; // raw source text (capped per-file & per-request)
};

/// Immutable input passed to a co-processor. The query is the canonical,
/// already-trimmed body of the tag.
struct CoRequest {
  std::string tag;           // "sym"
  std::string query;         // canonical body
  std::string tenant;        // tenant/project namespace (isolation boundary)
  std::string engine_version;
  uint64_t snapshot_gen = 0; // pinned index generation for index-backed engines
  uint64_t deterministic_budget = 0; // engine-specific operation budget
  std::vector<std::string> skillpacks; // OMNI-ONLY: optional mounted skillpack IDs (e.g. {"rust","cpp23"})
  std::string session_id;    // OMNI-ONLY: per-turn session key (for persistent <math> env)
  std::vector<InlineFile> inline_files; // OMNI-ONLY: request-scoped fenced code blocks
  bool inline_files_truncated = false;  // OMNI-ONLY: true if extraction hit file/byte cap
};

struct CoResult {
  ErrorCode error = ErrorCode::Ok;
  std::string payload; // canonical visible payload; valid iff error == Ok
  bool deterministic = true;

  // Optional structured cos_bus_abi_v1 metadata (defaults derive from `error`).
  bool has_cos_meta = false;
  uint32_t cos_status = 0;   // CosStatus
  uint32_t cos_code = 0;     // CosCode
  uint32_t cos_severity = 0; // CosSeverity
  int32_t cos_hits = -1;     // >= 0 emits hits="N"
  std::string cos_pack;      // non-empty emits pack="..."

  static CoResult ok(std::string p) {
    CoResult r;
    r.error = ErrorCode::Ok;
    r.payload = std::move(p);
    return r;
  }
  static CoResult fail(ErrorCode e) {
    CoResult r;
    r.error = e;
    return r;
  }
};

using CancelFlag = std::atomic<bool>;
using Clock = std::chrono::steady_clock;

} // namespace coproc

#endif // COPROC_TYPES_HPP
