// coproc_proto — origin-tagged streaming parser + scheduler control plane.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_STREAM_PARSER_HPP
#define COPROC_STREAM_PARSER_HPP

#include <coproc/bus.hpp>
#include <coproc/register_store.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace coproc {

class WorkerPool;

struct ParserConfig {
  size_t max_tag_body_bytes = 4096;   // per-call input cap
  size_t max_output_bytes = 8192;     // per-call output cap
  std::vector<std::string> enabled_tags{"sym"};
};

struct ParserEvent {
  enum class Kind : uint8_t {
    Text,        // ordinary visible model text (always safe to append)
    CallStarted, // model-originated call parsed; rollback hook fired
    CallDone,    // outcome ready (payload or typed error)
    EmitResolved,// terminal <emit #rN/> -> exact payload
    EmitDenied,  // undefined/out-of-scope handle; tag stripped, empty payload
  };

  Kind kind = Kind::Text;
  std::string text;         // visible text, or resolved emit payload
  std::string tag;
  std::string query;
  CallOutcome outcome;
  ErrorCode error = ErrorCode::Ok;
};

/// Streaming parser for one sequence/stream. Caller must feed tokens in order
/// and serialize calls; the parser itself is not internally locked.
///
/// Trust rules (hardened v2):
///  * A tag may open/close ONLY on ModelSampled tokens while the parser is in
///    a valid <think> state entered by ModelSampled tokens.
///  * UserPrompt, ToolOutput and EngineInjected tokens are permanently inert:
///    their bytes are emitted as ordinary text and can never open a tag,
///    close a tag, satisfy an emit, or produce a result.
///  * Result records are EngineInjected and therefore cannot recursively
///    trigger calls.
///  * <emit #rN/> is terminal-only; it is recognized only as a complete
///    self-closing tag assembled from ModelSampled tokens.
class StreamParser {
public:
  enum class Mode : uint8_t { Text, Think, OpenName, Body, CloseName, Emit };

  StreamParser(CoprocBus& bus, RegisterStore& regs,
               std::shared_ptr<WorkerPool> workers = nullptr,
               ParserConfig cfg = {});
  ~StreamParser();

  StreamParser(const StreamParser&) = delete;
  StreamParser& operator=(const StreamParser&) = delete;

  void set_stream(std::string stream_id, std::string tenant);
  void set_skillpacks(std::vector<std::string> packs) { skillpacks_ = std::move(packs); }
  void set_inline_files(std::vector<InlineFile> files, bool truncated = false) {
    inline_files_ = std::move(files);
    inline_files_truncated_ = truncated;
  }
  void reset_turn();
  /// Seeds initial <think> state when the chat prompt already opened <think>.
  void set_initial_think(bool open) noexcept {
    think_depth_ = open ? 1 : 0;
    mode_ = open ? Mode::Think : Mode::Text;
    buf_.clear();
  }

  /// Feeds one token. Returns zero or more events (text may be coalesced).
  std::vector<ParserEvent> push(const Token& tok);

  /// Flushes end-of-turn: closes nothing implicitly, returns any pending text.
  std::vector<ParserEvent> finish();

  /// Completes asynchronous pending call. Returns nullopt if no call pending.
  std::optional<ParserEvent> poll();

  struct Snapshot {
    uint64_t snapshot_gen = 0;
    std::string stream_id;
    std::string tenant;
    Mode mode = Mode::Text;
    int think_depth = 0;
    std::string buf;
    std::string tag_name;
    std::string tag_body;
    std::string emit_body;
    std::string close_name;
  };

  /// Captures/restores the complete parsing FSM for speculative decoding.
  /// Pending async calls are deliberately not replayed or resumed.
  Snapshot checkpoint() const;
  void restore(const Snapshot& snap);

  bool in_think() const { return think_depth_ > 0; }
  bool is_buffering_or_open() const noexcept {
    return (mode_ != Mode::Text && mode_ != Mode::Think) || !buf_.empty();
  }
  bool has_pending_call() const { return pending_.has_value(); }
  uint64_t snapshot_gen() const { return snapshot_gen_; }
  void set_snapshot_gen(uint64_t gen) { snapshot_gen_ = gen; }

  // Executor used for calls. Thread-safe handoff to future async work.
  using Executor = std::function<CoResult(const CoRequest&, CancelFlag&)>;
  void set_executor(Executor exec);
  void clear_executor();

private:
  struct Pending {
    CallInfo info;
    uint64_t task_id = 0;
    CoRequest req;
  };

  // Immutable-lifetime execution state captured by WorkerPool instead of the
  // owning StreamParser. The shared_ptr owns the executor snapshot and a
  // cancel flag that teardown sets before workers finish.
  struct AsyncExecState {
    Executor executor; // immutable after publication
    CoprocBus* bus = nullptr; // guarded by bus_lifetime; never dereferenced alone
    std::weak_ptr<CoprocBus::Lifetime> bus_lifetime;
    std::shared_ptr<CancelFlag> cancel = std::make_shared<CancelFlag>(false);
  };

  void finish_emit(const std::string& body, std::vector<ParserEvent>& ev);
  void dispatch_call(std::vector<ParserEvent>& ev);
  static CoResult run_request(const AsyncExecState& state,
                              const CoRequest& req, CancelFlag& cancel);
  std::shared_ptr<AsyncExecState> make_async_state(Executor exec);
  void emit_text(std::string_view s, std::vector<ParserEvent>& ev);
  void append_literal_construct(std::vector<ParserEvent>& ev);
  void reset_tag();
  void abort_open_tag(std::string_view literal, std::vector<ParserEvent>& ev);
  void cancel_pending();
  void reset_fsm_state();

  CoprocBus& bus_;
  RegisterStore& regs_;
  std::shared_ptr<WorkerPool> workers_;
  ParserConfig cfg_;
  Executor executor_;

  std::string stream_id_;
  std::string tenant_;
  std::vector<std::string> skillpacks_;
  std::vector<InlineFile> inline_files_;
  bool inline_files_truncated_ = false;
  uint64_t snapshot_gen_ = 0;

  Mode mode_ = Mode::Text;
  int think_depth_ = 0;
  std::string buf_;       // partial tag/open construct buffer
  std::string tag_name_;
  std::string tag_body_;
  std::string emit_body_;
  std::string close_name_;

  std::optional<Pending> pending_;
  std::shared_ptr<AsyncExecState> async_state_;
  mutable std::mutex executor_mu_;
};

} // namespace coproc

#endif // COPROC_STREAM_PARSER_HPP
