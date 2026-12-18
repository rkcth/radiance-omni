// coproc_proto — CoprocBus infrastructure + ICoprocessor plug-in interface.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_BUS_HPP
#define COPROC_BUS_HPP

#include <coproc/types.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace coproc {

/// The ONLY permission classes permitted by the hardened design.
/// There is deliberately no network-capable class.
enum class PermissionClass : uint8_t {
  PureOfflineDeterministic = 0,
  LocalReadOnlyIndex = 1,
  LocalBoundedState = 2,
};

constexpr std::string_view to_string(PermissionClass p) noexcept {
  switch (p) {
    case PermissionClass::PureOfflineDeterministic: return "PureOfflineDeterministic";
    case PermissionClass::LocalReadOnlyIndex: return "LocalReadOnlyIndex";
    case PermissionClass::LocalBoundedState: return "LocalBoundedState";
  }
  return "PureOfflineDeterministic";
}

struct CoProcessorLimits {
  size_t max_input_bytes = 4096;
  size_t max_output_bytes = 8192;
  uint64_t deterministic_budget = 1'000'000; // engine op/rlimit budget
  std::chrono::milliseconds timeout{2000};   // hard wall deadline
};

/// Clean plug-in interface. Implementations MUST honour cancel_flag and
/// deterministic_budget, and MUST NOT emit partial payloads on failure.
class ICoprocessor {
public:
  virtual ~ICoprocessor() = default;

  virtual std::string tag() const = 0;
  virtual PermissionClass permission() const = 0;
  virtual CoProcessorLimits limits() const = 0;
  /// When true, StreamParser permits '<' and '>' inside the tag body (scanning
  /// only for the exact matching close tag or </think>). Used by <verify>.
  virtual bool allows_raw_body() const noexcept { return false; }

  virtual CoResult execute(const CoRequest& req, CancelFlag& cancel_flag) = 0;
};

/// Registration and per-tag enablement policy. The scheduler (never a ring /
/// prompt pack) is the control plane.
struct TagPolicy {
  bool enabled = true;
  size_t max_calls_per_turn = 8;
  size_t max_injected_bytes_per_turn = 64 * 1024;
  size_t duplicate_cooldown_calls = 2; // identical query within N calls => BUDGET_EXHAUSTED
};

struct SchedulerConfig {
  size_t max_calls_per_turn = 16;          // per-stream aggregate budget
  size_t max_injected_bytes_per_turn = 128 * 1024; // per-stream aggregate budget
  size_t max_outstanding_per_stream = 1;   // hard architectural invariant
  size_t max_streams = 1024;               // idle stream table hard cap
  size_t max_recent_queries_per_tag = 256; // bounded duplicate history
  bool allow_nested_triggers = false;      // hard architectural invariant (zero recursion)
};

struct CallInfo {
  uint64_t call_id = 0;
  std::string stream_id;
  std::string tag;
  std::string canonical_query;
  std::string tenant;
  uint64_t snapshot_gen = 0;
};

struct CallOutcome {
  ErrorCode error = ErrorCode::Ok;
  std::string payload;     // canonical injection record, empty on failure
  std::string handle;      // scoped opaque handle, e.g. "#r1" (empty on failure)
  uint64_t call_id = 0;
  // Optional structured cos_bus_abi_v1 metadata carried from CoResult.
  bool has_cos_meta = false;
  uint32_t cos_status = 0;
  uint32_t cos_code = 0;
  uint32_t cos_severity = 0;
  int32_t cos_hits = -1;
  std::string cos_pack;
};

/// Checkpoint/rollback hook sink. Radiance Omni implements this against its
/// KV/GDN + speculative drafter state. The bus only signals; it never assumes
/// append-only injection semantics.
class ICheckpointHooks {
public:
  virtual ~ICheckpointHooks() = default;

  /// Called immediately after a complete model-originated call has parsed,
  /// before execution. Radiance checkpoints target + drafter state here.
  virtual void on_call_start(const CallInfo& info) = 0;

  /// Called exactly once when a terminal result must replace speculative
  /// drafts: discard post-trigger drafts, restore checkpoint, prefill the
  /// canonical record, then resume decode.
  virtual void on_trigger_rollback_and_inject(const CallInfo& info,
                                              const CallOutcome& outcome) = 0;

  /// Called when an in-flight call is aborted/cancelled before a result can
  /// replace speculative state. `tag` is empty when unknown.
  virtual void on_call_abort(const std::string& stream_id,
                             const std::string& tag) {
    (void)stream_id;
    (void)tag;
  }

  /// Called after a terminal <emit #rN/> resolves. The payload is the exact
  /// bytes that must replace the control span in the final user answer.
  virtual void on_emit_rollback_and_inject(const std::string& stream_id,
                                           const std::string& handle,
                                           const std::string& payload) {
    (void)stream_id;
    (void)handle;
    (void)payload;
  }
};

/// CoprocBus: registry + scheduler control plane. Thread-safe for concurrent
/// independent streams; each stream's parser state is caller-confined or
/// externally serialized.
class CoprocBus {
public:
  /// Shared lifetime guard for asynchronous execution state. Workers hold
  /// this guard across bus access; the bus destructor marks it dead before
  /// any members are destroyed.
  struct Lifetime {
    std::mutex mu;
    bool alive = true;
  };

  explicit CoprocBus(SchedulerConfig cfg = {});
  ~CoprocBus();

  CoprocBus(const CoprocBus&) = delete;
  CoprocBus& operator=(const CoprocBus&) = delete;

  std::shared_ptr<Lifetime> lifetime_guard() const { return lifetime_; }

  bool register_coprocessor(std::shared_ptr<ICoprocessor> cp);
  bool set_tag_policy(const std::string& tag, TagPolicy policy);
  std::optional<TagPolicy> tag_policy(const std::string& tag) const;

  void set_checkpoint_hooks(ICheckpointHooks* hooks);

  /// Releases all per-stream budget/duplicate state. Returns false if the
  /// stream has an outstanding call, does not exist, or is owned by a
  /// different tenant.
  bool close_stream(const std::string& stream_id,
                    const std::string& tenant = {});
  size_t stream_count() const;

  /// Begins a new model turn for `stream_id` (resets per-turn budgets and
  /// duplicate history). If `tenant` is non-empty, binds ownership to `tenant`
  /// and fails closed if another tenant already owns `stream_id`.
  bool begin_turn(const std::string& stream_id,
                  const std::string& tenant = {});

  /// Allocates a process-unique call id for hook correlation.
  uint64_t allocate_call_id();

  /// Hook signaling. Callers that attach scoped handles to outcomes should
  /// call complete_call(..., false), attach the handle, then fire_rollback().
  void notify_call_start(const CallInfo& info);
  void fire_rollback(const CallInfo& info, const CallOutcome& outcome);
  void notify_call_abort(const std::string& stream_id, const std::string& tag);
  void fire_emit_rollback(const std::string& stream_id,
                          const std::string& handle,
                          const std::string& payload);

  /// Marks a call outstanding. Fails closed if another call is outstanding.
  bool try_begin_call(const std::string& stream_id, const CallInfo& info,
                      ErrorCode& why);

  /// Completes the outstanding call. `injected_bytes` is the exact size of
  /// the canonical record that would enter the model context (0 = use
  /// result.payload.size()). On success the injected byte count is charged
  /// against per-turn caps; if that would exceed a cap the outcome becomes
  /// BUDGET_EXHAUSTED with no payload and nothing is injected/charged.
  CallOutcome complete_call(const std::string& stream_id, const CallInfo& info,
                            CoResult result,
                            size_t injected_bytes = static_cast<size_t>(-1),
                            bool fire_hook = true);

  /// Abandons an outstanding call (e.g. cancellation) without charging bytes.
  /// If the stream is bound to a tenant, `tenant` must match exactly.
  void abort_call(const std::string& stream_id, uint64_t call_id,
                  const std::string& tenant = {});

  bool has_outstanding(const std::string& stream_id) const;
  size_t calls_this_turn(const std::string& stream_id) const;
  size_t injected_bytes_this_turn(const std::string& stream_id) const;
  size_t tag_calls_this_turn(const std::string& stream_id,
                             const std::string& tag) const;
  size_t tag_injected_bytes_this_turn(const std::string& stream_id,
                                      const std::string& tag) const;

  std::shared_ptr<ICoprocessor> get(const std::string& tag) const;

private:
  struct TagBudget {
    size_t calls = 0;
    size_t injected_bytes = 0;
    std::vector<std::string> recent_queries; // canonical query only (tag-scoped)
  };
  struct StreamState {
    std::string tenant;        // owning tenant once bound (prevents cross-tenant stream hijack)
    size_t calls = 0;          // aggregate per-stream budget
    size_t injected_bytes = 0; // aggregate per-stream budget
    bool outstanding = false;
    uint64_t outstanding_id = 0;
    std::string outstanding_tag;
    std::unordered_map<std::string, TagBudget> tags; // per-tag budgets
    std::list<std::string>::iterator lru_it;
  };

  mutable std::mutex mu_;
  mutable std::mutex hooks_mu_;
  std::shared_ptr<Lifetime> lifetime_ = std::make_shared<Lifetime>();
  SchedulerConfig cfg_;
  std::unordered_map<std::string, std::shared_ptr<ICoprocessor>> cops_;
  std::unordered_map<std::string, TagPolicy> policies_;
  std::unordered_map<std::string, StreamState> streams_;
  std::list<std::string> stream_lru_; // front = most recently used
  ICheckpointHooks* hooks_ = nullptr; // protected by hooks_mu_
  uint64_t next_call_id_ = 1;

  const TagPolicy& policy_for_locked(const std::string& tag) const;
  StreamState* ensure_stream_locked(const std::string& stream_id);
  void touch_stream_locked(std::unordered_map<std::string, StreamState>::iterator it);
  bool evict_idle_stream_locked();
};

/// Strict canonical ASCII grammar for tag bodies. No whitespace-trimming
/// tricks, no nested '<', no control bytes.
bool is_valid_tag_name(std::string_view name);
bool is_valid_query_body(std::string_view body, size_t max_bytes);
bool is_valid_query_body_raw(std::string_view body, size_t max_bytes);

/// Canonical engine result record (engine-injected text; permanently inert).
std::string canonical_result_record(const CallInfo& info, const CallOutcome& out);

} // namespace coproc

#endif // COPROC_BUS_HPP
