/* core/server/omni_tools.h -- Native C++ in-runtime `omni_5` tool loop & runtime.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Provides:
 *   - `OmniToolRuntime`: shared immutable in-process `KbCoprocessor`, `thread_local`
 *     `MathCoprocessor` (`omni_math` + `omni_sym`), and process-isolated `OmniLuaPool` (`omni_lua`).
 *   - Routing, client-tool clash & fail-open capability yielding, `X-Omni-Tools` narrowing,
 *     and zero-overhead bypass gate (`AGENTS.md` Rule #4 compliant: never disables `omni_*`
 *     just because caller tools are present).
 *   - Fence-aware `O(N)` 3-state (`NORMAL` / `IN_MD_FENCE` / `IN_TOOL_BLOCK`) protocol scanner
 *     covering Qwen, NemoChonk/Mistral, Gemma 4, Harmony, and Muse 1.5 `<atem:...>` templates.
 *   - Single-owner `OmniStreamControl`, `OmniLoopState`, mandatory `sanitize_final_choice()`,
 *     and `emit_parsed_choice_sse()` across OpenAI / Anthropic / Responses API wire shapes.
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include "server/iface.h"
#include "server/oai.h"
#include "server/omni_lua_pool.h"

#include <coproc/kb_coproc.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rad {
namespace server {

enum class OmniToolsMode : uint8_t {
    Off        = 0,
    Auto       = 1,
    Omni4NoLua = 2,
    Omni5      = 3,
};

enum class DropPriorThinkMode : uint8_t {
    Auto   = 0,
    Always = 1,
    Never  = 2,
};

bool        parse_omni_tools_mode(std::string_view s, OmniToolsMode* out);
const char* omni_tools_mode_name(OmniToolsMode m);
bool        parse_drop_prior_think_mode(std::string_view s, DropPriorThinkMode* out);
const char* drop_prior_think_mode_name(DropPriorThinkMode m);

struct OmniToolsConfig {
    OmniToolsMode            mode             = OmniToolsMode::Off;
    std::string              kb_path;
    std::string              skillpacks_dir;
    bool                     no_kb            = false;
    std::vector<std::string> enable_packs;
    std::vector<std::string> disable_packs;
    std::vector<std::string> disable_tools;
    DropPriorThinkMode       drop_prior_think = DropPriorThinkMode::Auto;
    int                      max_tool_rounds  = 8;
    int                      lua_timeout_ms   = 10000;
    int                      lua_workers      = 0; /* 0 = auto: clamp(max_seqs/2, 2, 4) */
    std::string              cos_exec_cli_path;
};

/* Exe-anchored auto-discovery for `coproc_kb/` and `skillpacks/` (ZERO CWD `build/` fallback). */
std::string discover_omni_kb_path(const std::string& explicit_path = "");
std::string discover_omni_skillpacks_dir(const std::string& explicit_path = "");

/* Async KB loader helper for overlapping KbSnapshot indexing with GPU weight load at startup. */
std::future<std::shared_ptr<coproc::KbCoprocessor>> start_async_kb_load(const OmniToolsConfig& cfg);

struct OmniToolCallResult {
    bool        ok              = false;
    bool        is_error        = true;
    bool        transient_error = false; /* never memoize timeout / worker-EOF / cancel */
    bool        truncated       = false;
    size_t      truncated_bytes = 0;
    std::string status          = "ERR";
    std::string code            = "INTERNAL";
    std::string text;
    double      latency_ms      = 0.0;
};

class OmniToolRuntime {
public:
    OmniToolRuntime() = default;
    ~OmniToolRuntime();

    OmniToolRuntime(const OmniToolRuntime&) = delete;
    OmniToolRuntime& operator=(const OmniToolRuntime&) = delete;

    /* Initialize runtime (blocking if `preloaded_kb` is null and KB is enabled).
     * Resolves `Auto` using `profile_default_mode` and degrades `Omni5 -> Omni4NoLua` if
     * `cos_exec_cli` is missing. Returns true if active (`effective_mode() != Off`). */
    bool init(const OmniToolsConfig& cfg,
              int64_t max_seqs = 8,
              OmniToolsMode profile_default_mode = OmniToolsMode::Off,
              std::shared_ptr<coproc::KbCoprocessor> preloaded_kb = nullptr);

    void shutdown();

    OmniToolsMode            effective_mode() const noexcept { return effective_mode_; }
    const OmniToolsConfig&   config() const noexcept { return cfg_; }
    bool                     kb_available() const noexcept { return kb_ != nullptr && kb_->doc_count() > 0; }
    bool                     lua_available() const noexcept { return lua_pool_ != nullptr && lua_pool_->available(); }
    size_t                   kb_doc_count() const noexcept { return kb_ ? kb_->doc_count() : 0; }
    int                      lua_worker_count() const noexcept { return lua_pool_ ? lua_pool_->max_workers() : 0; }
    std::vector<std::string> active_tool_names() const;
    json                     server_info_json() const;

    OmniToolCallResult execute(std::string_view tool_name,
                               std::string_view arguments_json,
                               std::atomic<bool>* cancel = nullptr,
                               int wake_eventfd = -1,
                               int timeout_ms = 0,
                               const std::unordered_set<std::string>* active_filter = nullptr) const;

    /* Test helpers (inject in-memory KB or custom Lua pool). */
    void set_kb_for_test(std::shared_ptr<coproc::KbCoprocessor> kb);
    void set_lua_pool_for_test(std::unique_ptr<OmniLuaPool> pool);
    void set_mode_for_test(OmniToolsMode m);
    OmniLuaPool* lua_pool() const noexcept { return lua_pool_.get(); }

private:
    OmniToolCallResult exec_kb_search(const json& args, std::atomic<bool>* cancel,
                                      int timeout_ms) const;
    OmniToolCallResult exec_kb_get(const json& args, std::atomic<bool>* cancel,
                                   int timeout_ms) const;
    OmniToolCallResult exec_kb_get_single(std::string_view raw_doc_id, std::atomic<bool>* cancel,
                                          int timeout_ms, size_t cap_bytes) const;
    OmniToolCallResult exec_math_or_sym(std::string_view tool_name, const json& args,
                                        std::atomic<bool>* cancel, int timeout_ms) const;

    OmniToolsConfig                        cfg_;
    OmniToolsMode                          effective_mode_ = OmniToolsMode::Off;
    std::shared_ptr<coproc::KbCoprocessor> kb_;
    std::unique_ptr<OmniLuaPool>           lua_pool_;
};

/* ================================================================== routing & contract */

std::string_view omni_core5_system_contract();
json             omni_core5_tool_definitions(bool kb_enabled, bool lua_enabled);

struct OmniRouting {
    json                             merged_tools = json::array();
    json                             client_tools = json::array();
    std::vector<std::string>         active_omni_order;
    std::unordered_set<std::string>  active_omni_names;
    std::unordered_set<std::string>  client_tool_names;
    std::unordered_set<std::string>  client_tool_names_lower;
    std::unordered_set<std::string>  overridden_omni_names;

    bool has_client_tools() const noexcept { return !client_tool_names.empty(); }
};

/* Validate `X-Omni-Tools` per-request header (narrowing ONLY; escalation -> HTTP 400). */
int resolve_omni_header_mode(OmniToolsMode server_mode, std::string_view header_val,
                             OmniToolsMode* out_mode, ApiError* err);

OmniRouting resolve_omni_tool_routing(const json& client_tools,
                                      OmniToolsMode effective_mode,
                                      bool kb_available,
                                      bool lua_available,
                                      const std::vector<std::string>& disable_tools = {});

/* Inject `CORE5_SCOPED_V3_SYSTEM_CONTRACT` into leading `system` or `developer` message
 * ONLY when `!routing.active_omni_names.empty() && !routing.has_client_tools()`. */
void inject_omni_system_contract(json& messages, const OmniRouting& routing);

struct OmniBypassDecision {
    bool        bypass           = true;
    std::string forced_omni_tool; /* non-empty when caller forced an active omni_* tool on Round 0 */
    std::string reason;
};

/* Evaluate Blueprint §2.1 bypass gate + forced tool_choice validation.
 * Returns RAD_OK (with `out->bypass` set) or negative RAD_E_INVAL + HTTP 400 `err` on invalid
 * unknown/disabled forced tool_choice. */
int evaluate_omni_bypass(const json& chat_body,
                         bool has_non_function_tools,
                         bool ttc_multi_sample_active,
                         const OmniRouting& routing,
                         const IChatTemplate* chat,
                         OmniBypassDecision* out,
                         ApiError* err);

/* ================================================================== protocol hygiene */

/* Strict O(N) 3-state (`NORMAL` / `IN_MD_FENCE` / `IN_TOOL_BLOCK`) protocol scanner.
 * Strips dangling unclosed tool blocks at EOF across Qwen, NemoChonk, Gemma 4, Harmony, and
 * Muse 1.5 (`<atem:function_calls>`, `<atem:invoke`, `to=commentary<|message|>`). */
std::string strip_unclosed_tool_protocol_tail(std::string_view text,
                                              bool* out_changed = nullptr,
                                              std::string* out_stripped_tail = nullptr);

/* Strips both closed and unclosed tool protocol blocks emitted after tools were disarmed. */
std::string strip_disarmed_tool_protocol_blocks(std::string_view text,
                                                bool* out_changed = nullptr);

/* True when a stripped unclosed tool tail names an `omni_*` function (used on Finish::Length
 * with caller tools so truncated client Write/Edit calls are never treated as omni calls). */
bool stripped_tail_is_omni_tool(std::string_view tail);

/* Strip inline `<think>`, `[THINK]`, `<|thought|>`, `<|channel>thought` blocks in O(N). */
std::string strip_inline_think(std::string_view text);

/* True when visible content is empty (or only inline think tags) while reasoning is non-empty. */
bool has_empty_visible_with_reasoning(std::string_view content, std::string_view reasoning);

/* Prior assistant message indices eligible for monotonic `--omni-drop-prior-think`. */
std::vector<size_t> eligible_prior_think_indices(const json& messages,
                                                 bool include_non_tool_assistants,
                                                 size_t internal_start_idx);

/* Strip reasoning fields & inline think tags from specified prior assistant turns.
 * Handles BOTH string and array `msg["content"]` without throwing. */
json strip_prior_think_messages(const json& messages,
                                const std::set<size_t>& strip_indices,
                                size_t* out_chars_stripped = nullptr);

/* Replace any accidental `RAD_MEDIA_MARKER` occurrence in assistant/tool text. */
std::string scrub_media_marker(std::string s);

/* Count exact lowered `{"type":"media_marker","text":RAD_MEDIA_MARKER}` parts in `messages`. */
size_t count_media_markers_in_messages(const json& messages);

/* Resolve exact single-token IDs (including non-special added tokens, excluding EOG/shared
 * markers) for KV-preserving terminal tool-opener suppression. */
std::vector<int32_t> resolve_terminal_tool_suppress_tokens(const ITokenizer* tok);

/* Compute synthesis reserve floor for explicit caller max_tokens M. */
int64_t compute_omni_reserve_floor(int64_t total_max_tokens);

/* Clamp Anthropic/reasoning thinking_budget to fit remaining `cur_max_tokens` on Round 1+.
 * Returns std::nullopt when cur_max_tokens <= 512 (caller should omit separate budget cap). */
std::optional<int64_t> clamp_omni_thinking_budget(int64_t orig_budget, int64_t cur_max_tokens);

/* Build collision-free canonical memoization key: `tool_name + '\0' + sorted_compact_json`. */
std::string canonical_tool_memo_key(std::string_view tool_name, std::string_view raw_args);

/* ================================================================== loop state & concurrency */

/* Single-owner cancellation & wakeup coordinator shared by HTTP on_close and the loop thread.
 * `on_close` calls ONLY `signal_cancel()` — never touches gens, retire(), or release(). */
struct OmniStreamControl {
    std::atomic<bool>     peer_closed{false};
    std::atomic<bool>     coproc_cancel{false};
    int                   wake_eventfd = -1;
    std::mutex            sched_mu;
    IScheduler*           sched = nullptr;
    std::vector<uint64_t> active_seq_ids;

    OmniStreamControl();
    ~OmniStreamControl();

    OmniStreamControl(const OmniStreamControl&) = delete;
    OmniStreamControl& operator=(const OmniStreamControl&) = delete;

    void register_active_ids(IScheduler* s, const std::vector<uint64_t>& ids);
    void clear_active_ids();
    void signal_cancel() noexcept;
};

struct CachedToolOut {
    std::string text;
    bool        is_error = false;
    std::string status;
    std::string code;
};

constexpr int     kOmniMaxCallsPerRound  = 8;
constexpr int64_t kOmniMaxCumToolWallMs  = 30000;
constexpr size_t  kOmniMaxMemoEntries    = 64;

struct OmniLoopState {
    ApiShape                         shape = ApiShape::OpenAI;
    json                             base_req_json;          /* stripped of max_completion_tokens */
    json                             transcript;             /* grows with assistant + tool rounds */
    size_t                           initial_transcript_len = 0;
    OmniRouting                      routing;
    std::optional<int64_t>           total_max_tokens;       /* std::nullopt when caller omitted or -1 */
    bool                             unlimited_max_tokens = false; /* true when caller passed explicit negative sentinel (-1) */
    std::optional<int64_t>           orig_thinking_budget;   /* clamped per round on Round 1+ */
    int64_t                          reserve_floor = 0;      /* 0 when total_max_tokens is nullopt */
    /* Pinned Round-0 CAST route/hash so synthetic rescue/tool rounds never clobber domain route */
    uint8_t                          pinned_cast_turn_ctx  = 0;
    uint64_t                         pinned_cast_user_hash = 0;
    /* Pre-decoded multimodal parts from Round 0 (shared immutable buffer; verified marker-count invariant) */
    std::shared_ptr<const std::vector<std::pair<MediaKind, std::vector<uint8_t>>>> media_cache;
    size_t                           expected_media_markers = 0;
    /* Usage accounting: standard usage reports final-round prompt/cached; header reports cum */
    int64_t                          last_prompt_tokens    = 0;
    int64_t                          last_cached_tokens    = 0;
    int64_t                          cum_prompt_tokens     = 0;
    int64_t                          cum_cached_tokens     = 0;
    int64_t                          cum_completion_tokens = 0;
    int64_t                          cum_reasoning_tokens  = -1;
    /* Loop progress & guards */
    int                              rounds               = 0;
    int                              tool_rounds          = 0;
    int                              max_tool_rounds      = 8;
    int                              length_rescue_turns  = 0;
    int                              eos_think_recoveries = 0;
    int                              synthetic_rejects    = 0;
    bool                             synthesis_mode       = false;
    bool                             synthesis_force_no_tools = false;
    bool                             relaxed_forced_choice    = false;
    bool                             protocol_tail_stripped   = false;
    bool                             prior_think_strip_all    = false;
    bool                             content_mutated          = false;
    std::string                      forced_omni_tool;
    std::set<size_t>                 dropped_think_indices;  /* strictly monotonic */
    /* Bounded collision-free memoization & consecutive-error tracking */
    std::unordered_map<std::string, CachedToolOut> call_memo;
    std::unordered_map<std::string, int>           consec_err_by_tool;
    int64_t                                        cum_tool_wall_ms = 0;
    /* Preserved API-shape & header metadata across Round 1+ */
    std::string                      req_id;
    int64_t                          created_ts = 0;
    std::string                      session_label;
    bool                             legacy_functions    = false;
    bool                             parallel_tool_calls = true;
    int                              control_vector_flag = -1;
    std::string                      control_vector_name;
    std::string                      control_vector_name2;
    std::string                      control_vector_name3;
    bool                             context_management = false;
    std::string                      echo_json;
    std::map<std::string, std::pair<std::string, std::string>> tool_namespace;
    std::shared_ptr<OmniStreamControl> ctrl;
};

/* Mandatory single final-choice sanitizer invoked on EVERY blocking and streaming exit path.
 * Filters tool_calls strictly to declared caller tools (clearing if not yielding), scrubs
 * dangling protocol tails across ALL finish reasons, and normalizes `choice->finish`. */
void sanitize_final_choice(OmniLoopState& st, ChoiceOut* choice, bool yielding_caller_tools);

/* Build Jinja-valid recovery transcript update (verified across Qwen4, Qwen3.8, Muse 1.5,
 * NemoChonk/Mistral, and Gemma 4 templates — zero bare empty-assistant + user sequences). */
void append_jinja_safe_recovery(json& transcript, const std::string& directive,
                                const std::string& partial_visible = "");

/* Emit a sanitized final `ChoiceOut` as API-shape-exact SSE wire bytes across OpenAI, Anthropic,
 * and OpenAI Responses APIs. */
std::string emit_parsed_choice_sse(ApiShape shape,
                                   const OaiRequest& r,
                                   const ChoiceOut& c,
                                   const UsageOut& u,
                                   const TimingsOut& t,
                                   bool responses_opened_early = false,
                                   bool content_mutated = false);

/* Emit an API-shape-exact SSE error sequence after HTTP 200 headers were already committed. */
std::string emit_stream_error_sse(ApiShape shape,
                                  const OaiRequest& r,
                                  const ApiError& err,
                                  const UsageOut& u,
                                  const TimingsOut& t,
                                  bool responses_opened_early = false);

}  /* namespace server */
}  /* namespace rad */

#endif /* RAD_OMNI_ONLY */
