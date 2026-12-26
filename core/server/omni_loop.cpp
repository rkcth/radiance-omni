/* core/server/omni_loop.cpp -- Unified chat entry point & native `omni_5` tool loop.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Implements:
 *   - `Server::serve_chat_json`: unified entry across `/v1/chat/completions`, `/v1/messages`,
 *     and `/v1/responses` with zero-overhead bypass gate, deterministic `X-Omni-Tools` 400
 *     escalation check, pre-stream synchronous Round-0 validation + `admit(1)` before HTTP 200.
 *   - `Server::serve_omni_tool_loop`: blocking & streaming multi-round tool loop with:
 *       * single-owner `OmniStreamControl` (zero data races / double-retire / double-release),
 *       * `std::optional<int64_t> total_max_tokens`, `max_completion_tokens` priority,
 *         Anthropic/reasoning thinking-budget clamp,
 *       * dynamic in-process `pump()` reserve-floor guard (never truncates client Write/Edit
 *         tool calls or prose!),
 *       * pinned Round-0 CAST turn context & hash across rounds `1..N`,
 *       * exact-token monotonic `--omni-drop-prior-think` + Stage-4 post-header overflow net,
 *       * KV-preserving first synthesis attempt (`suppress_tokens`) + hard disarm fallback,
 *       * collision-free bounded `call_memo` (<= 64), per-round cap (8), cumulative 30s wall cap,
 *       * mandatory `sanitize_final_choice()` on EVERY exit path,
 *       * final-round prompt/cached usage reporting + `X-Omni-Cum-Prompt-Tokens` header,
 *       * live streaming on guaranteed terminal rounds + API-exact SSE emission on all 3 shapes.
 */
#ifdef RAD_OMNI_ONLY

#include "server/server_priv.h"
#include "server/omni_tools.h"
#include "rad_internal.h"
#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace rad {
namespace server {

namespace {

std::string ascii_lower_local(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back((c >= 'A' && c <= 'Z') ? (char)(c + 32) : c);
    return out;
}

/* Extract client tools from canonical chat JSON (supporting OpenAI nested, Responses flat, and
 * deprecated `functions`). Returns false if `tools` is malformed (let normal parser report 400). */
bool extract_client_tools_array(const json& b, json* out_tools) {
    *out_tools = json::array();
    if (b.contains("tools") && !b["tools"].is_null()) {
        if (!b["tools"].is_array()) return false;
        for (const json& t : b["tools"]) {
            if (!t.is_object()) return false;
            if (str_or(t, "type") == "function" && !t.contains("function") &&
                t.contains("name") && t["name"].is_string()) {
                json fn = json::object();
                for (auto it = t.begin(); it != t.end(); ++it)
                    if (it.key() != "type") fn[it.key()] = it.value();
                out_tools->push_back(json{ { "type", "function" }, { "function", std::move(fn) } });
            } else {
                out_tools->push_back(t);
            }
        }
        return true;
    }
    if (b.contains("functions") && !b["functions"].is_null()) {
        if (!b["functions"].is_array()) return false;
        for (const json& f : b["functions"]) {
            out_tools->push_back(json{ { "type", "function" }, { "function", f } });
        }
    }
    return true;
}

/* Detect whether generated text is still inside an unclosed thinking block (via parser state,
 * never matching literal `<think>` text inside prose/code) or has opened an `omni_*` tool call
 * (never true for visible prose/code or client tool calls). */
bool should_soft_cutoff_text(bool think_inside, std::string_view text) {
    if (think_inside) return true;
    bool changed = false;
    std::string tail;
    (void)strip_unclosed_tool_protocol_tail(text, &changed, &tail);
    if (changed && stripped_tail_is_omni_tool(tail)) return true;
    return false;
}

std::vector<LogprobEntry> kept_logprobs_local(const std::vector<LogprobEntry>& lp, size_t cut) {
    if (cut == std::string::npos) return lp;
    size_t start = 0, n = 0;
    for (size_t k = 0; k < lp.size() && start < cut; ++k, ++n) start = lp[k].end;
    return std::vector<LogprobEntry>(lp.begin(), lp.begin() + (long)n);
}

/* Apply thinking budget clamp onto a round JSON object (updating whichever spelling the caller used). */
void apply_thinking_budget_to_json(json& req_j, std::optional<int64_t> clamped) {
    auto update_or_erase = [&](json& obj, const char* key) {
        if (!obj.is_object() || !obj.contains(key)) return;
        if (clamped.has_value()) obj[key] = *clamped;
        else obj.erase(key);
    };
    update_or_erase(req_j, "thinking_token_budget");
    if (req_j.contains("thinking") && req_j["thinking"].is_object()) {
        if (clamped.has_value()) {
            req_j["thinking"]["budget_tokens"] = *clamped;
        } else {
            req_j["thinking"].erase("budget_tokens");
            if (req_j["thinking"].contains("type") && req_j["thinking"]["type"] == "enabled") {
                req_j.erase("thinking");
            }
        }
    }
    if (req_j.contains("reasoning") && req_j["reasoning"].is_object()) {
        update_or_erase(req_j["reasoning"], "max_tokens");
    }
}

/* Stage-4 post-header Round 1+ overflow safety net: truncate newly appended `role: "tool"`
 * outputs head+tail to reclaim context tokens so a committed 200 OK stream never crashes. */
bool shrink_recent_tool_outputs(json& transcript, size_t initial_len, size_t target_cap_bytes) {
    bool shrunk = false;
    for (size_t i = initial_len; i < transcript.size(); ++i) {
        json& m = transcript[i];
        if (!m.is_object() || str_or(m, "role") != "tool") continue;
        auto cit = m.find("content");
        if (cit == m.end() || !cit->is_string()) continue;
        const std::string& s = cit->get_ref<const std::string&>();
        if (s.size() > target_cap_bytes) {
            *cit = utf8_safe_head_tail_cap(s, target_cap_bytes);
            shrunk = true;
        }
    }
    return shrunk;
}

/* Apply X-Control-Vector (incl. comma-separated 1..3 multi-slot stacking) & X-Radiance-Project
 * headers identically to Server::serve(). */
int apply_request_headers_to_oai(const HttpRequest& req, const OaiLimits& lim,
                                 OaiRequest* r, ApiError* err) {
    if (r->control_vector < 0) {
        const auto it = req.headers.find("X-Control-Vector");
        if (it != req.headers.end()) {
            auto trim = [](std::string_view sv) -> std::string_view {
                const size_t a = sv.find_first_not_of(" \t\r\n");
                if (a == std::string_view::npos) return {};
                const size_t b = sv.find_last_not_of(" \t\r\n");
                return sv.substr(a, b - a + 1);
            };
            const std::string_view raw = trim(it->second);
            if (raw.empty()) {
                *err = err_bad("control_vector",
                               "X-Control-Vector header is empty; send true, false or a name");
                return RAD_E_INVAL;
            }
            std::vector<std::string> items;
            size_t pos = 0;
            while (true) {
                const size_t comma = raw.find(',', pos);
                const std::string_view tok =
                    trim(comma == std::string_view::npos ? raw.substr(pos) : raw.substr(pos, comma - pos));
                items.emplace_back(tok);
                if (comma == std::string_view::npos) break;
                pos = comma + 1;
            }
            if (items.size() == 1) {
                const std::string lo = ascii_lower_local(items[0]);
                if (lo == "true" || lo == "1" || lo == "on") {
                    r->control_vector = 1;
                } else if (lo == "false" || lo == "0" || lo == "off") {
                    r->control_vector = 0;
                } else if (!lim.control_vector_names) {
                    *err = err_bad("control_vector", "X-Control-Vector expected true or false");
                    return RAD_E_INVAL;
                } else {
                    r->control_vector_name = items[0];
                    r->control_vector = 1;
                }
            } else {
                if (!lim.control_vector_names) {
                    *err = err_bad("control_vector", "X-Control-Vector expected true or false");
                    return RAD_E_INVAL;
                }
                if (items.size() > 3) {
                    *err = err_bad("control_vector",
                                   "X-Control-Vector expected 1 to 3 slot names, got " +
                                       std::to_string(items.size()));
                    return RAD_E_INVAL;
                }
                for (const std::string& nm : items) {
                    if (nm.empty()) {
                        *err = err_bad("control_vector",
                                       "X-Control-Vector: each entry must be a non-empty slot name");
                        return RAD_E_INVAL;
                    }
                }
                r->control_vector_name = items[0];
                r->control_vector_name2 = items[1];
                if (items.size() >= 3) r->control_vector_name3 = items[2];
                r->control_vector = 1;
            }
        }
    }
    if (r->npack_project.empty()) {
        std::string proj = req.header("X-Radiance-Project");
        size_t s0 = 0, s1 = proj.size();
        while (s0 < s1 && (proj[s0] == ' ' || proj[s0] == '\t')) ++s0;
        while (s1 > s0 && (proj[s1 - 1] == ' ' || proj[s1 - 1] == '\t')) --s1;
        std::string clean;
        for (size_t i = s0; i < s1 && clean.size() < 128u; ++i) {
            const unsigned char c = (unsigned char)proj[i];
            if (c >= 0x20u && c != 0x7fu) clean.push_back((char)c);
        }
        if (!clean.empty()) r->npack_project = std::move(clean);
    }
    return RAD_OK;
}

}  /* namespace */

/* ================================================================== unified chat entry */

HttpResponse Server::serve_chat_json(
    const HttpRequest& req, ApiShape shape, const std::string& chat_body,
    bool has_non_function_tools, const char* id_prefix,
    const std::string& session_label, bool context_management,
    const std::string& echo_json,
    const std::map<std::string, std::pair<std::string, std::string>>& tool_namespace) {

    auto fallback_stock = [&]() -> HttpResponse {
        OaiRequest r;
        ApiError err;
        if (parse_chat_request(chat_body, odeps_, lim_, &r, &err) < 0)
            return error_response(err, req.peer, shape);
        r.shape = shape;
        if (shape != ApiShape::OpenAI) r.id = random_id(id_prefix);
        if (r.session_label.empty()) r.session_label = session_label;
        r.context_management = context_management;
        r.echo_json = echo_json;
        r.tool_namespace = tool_namespace;
        return serve(req, r);
    };

    /* Step 1: Validate X-Omni-Tools header BEFORE any bypass (escalation MUST return 400!). */
    const OmniToolsMode server_mode =
        deps_.omni_tools ? deps_.omni_tools->effective_mode() : OmniToolsMode::Off;
    OmniToolsMode eff_mode = server_mode;
    if (req.has_header("X-Omni-Tools")) {
        ApiError herr;
        if (resolve_omni_header_mode(server_mode, req.header("X-Omni-Tools"), &eff_mode, &herr) < 0) {
            return error_response(herr, req.peer, shape);
        }
    }
    if (eff_mode == OmniToolsMode::Off || !deps_.omni_tools) {
        return fallback_stock();
    }

    /* Step 2: Parse canonical JSON object & run zero-overhead bypass gate + routing. */
    json b;
    ApiError perr;
    if (parse_request_object(chat_body, lim_, &b, &perr) < 0) {
        return error_response(perr, req.peer, shape);
    }

    /* If both `tools` and `functions`, OR both `tool_choice` and `function_call`, are supplied,
     * delegate to stock parser for exact HTTP 400 collision refusal. */
    if ((b.contains("tools") && !b["tools"].is_null() &&
         b.contains("functions") && !b["functions"].is_null()) ||
        (b.contains("tool_choice") && !b["tool_choice"].is_null() &&
         b.contains("function_call") && !b["function_call"].is_null())) {
        return fallback_stock();
    }
    const bool used_legacy_functions = b.contains("functions") && !b["functions"].is_null();

    json client_tools;
    if (!extract_client_tools_array(b, &client_tools)) {
        return fallback_stock();
    }

    /* Validate TTC JSON/headers (propagating HTTP 400 errors!) and check multi-sample TTC. */
    bool ttc_active = false;
    {
        TtcRequestOptions ttc_req;
        ApiError terr;
        if (ttc_parse_json(b, &ttc_req, &terr) != RAD_OK ||
            ttc_apply_headers(req, &ttc_req, &terr) != RAD_OK) {
            return error_response(terr, req.peer, shape);
        }
        const bool ttc_mentioned =
            ttc_req.n.has_value() || ttc_req.mode.has_value() ||
            opt_.ttc.mode != TtcMode::Off || opt_.ttc.max_n > 1 ||
            ttc_has_route_expansion(opt_.ttc.route_n);
        if (ttc_mentioned && client_tools.empty()) {
            const int64_t eff_max_ttc = opt_.max_ttc_seqs > 0 ? opt_.max_ttc_seqs : opt_.max_seqs;
            const SchedMetrics sm = deps_.sched ? deps_.sched->metrics() : SchedMetrics{};
            const TtcResolved tr = ttc_resolve(
                opt_.ttc, eff_max_ttc, ttc_req, /*tools_present=*/false,
                /*multi_n=*/false, /*is_chat=*/true, "", sm,
                in_flight_.load(std::memory_order_relaxed));
            if (tr.active()) ttc_active = true;
        }
    }

    const OmniRouting routing = resolve_omni_tool_routing(
        client_tools, eff_mode,
        deps_.omni_tools->kb_available(),
        deps_.omni_tools->lua_available(),
        deps_.omni_tools->config().disable_tools);

    OmniBypassDecision bypass_dec;
    ApiError berr;
    if (evaluate_omni_bypass(b, has_non_function_tools, ttc_active, routing, deps_.chat,
                             &bypass_dec, &berr) < 0) {
        return error_response(berr, req.peer, shape);
    }
    if (bypass_dec.bypass) {
        return fallback_stock();
    }

    /* Validate ALL five stock oai.cpp token-budget aliases without early break: reject non-int,
     * out-of-int32-range (incl. uint64 > INT32_MAX), and 0 with HTTP 400. Preserve explicit
     * `max_completion_tokens > max_tokens > max_output_tokens > max_new_tokens > n_predict`
     * precedence (OpenAI callers send both `max_completion_tokens` and legacy `max_tokens`), and
     * preserve an explicit negative sentinel (-1) so `--default-max-tokens` does not override it. */
    std::optional<int64_t> parsed_total_max_tokens;
    bool parsed_unlimited_sentinel = false;
    bool budget_decided = false;
    for (const char* mt_key : { "max_completion_tokens", "max_tokens", "max_output_tokens",
                                "max_new_tokens", "n_predict" }) {
        if (!b.contains(mt_key) || b[mt_key].is_null()) continue;
        const json& jv = b[mt_key];
        if (!jv.is_number_integer()) {
            return error_response(
                err_bad(mt_key, std::string(mt_key) + " must be a positive integer or -1"),
                req.peer, shape);
        }
        int64_t v = 0;
        if (jv.is_number_unsigned()) {
            const uint64_t u = jv.get<uint64_t>();
            if (u == 0 || u > (uint64_t)INT32_MAX) {
                return error_response(
                    err_bad(mt_key, std::string(mt_key) + " must be a 32-bit positive integer or -1"),
                    req.peer, shape);
            }
            v = (int64_t)u;
        } else {
            v = jv.get<int64_t>();
            if (v == 0 || v < (int64_t)INT32_MIN || v > (int64_t)INT32_MAX) {
                return error_response(
                    err_bad(mt_key, std::string(mt_key) + " must be a 32-bit positive integer or -1"),
                    req.peer, shape);
            }
        }
        if (!budget_decided) {
            budget_decided = true;
            if (v > 0) {
                parsed_total_max_tokens = v;
            } else {
                parsed_unlimited_sentinel = true;
            }
        }
    }

    /* Step 3: Build OmniLoopState and run SYNCHRONOUS Round-0 parse BEFORE HTTP 200 OK! */
    auto st = std::make_shared<OmniLoopState>();
    st->shape = shape;
    st->routing = routing;
    st->forced_omni_tool = bypass_dec.forced_omni_tool;
    st->max_tool_rounds = std::clamp(deps_.omni_tools->config().max_tool_rounds, 1, 32);
    st->ctrl = std::make_shared<OmniStreamControl>();
    st->session_label = session_label;
    st->context_management = context_management;
    st->echo_json = echo_json;
    st->tool_namespace = tool_namespace;
    st->total_max_tokens = parsed_total_max_tokens;
    st->unlimited_max_tokens = parsed_unlimited_sentinel;
    if (st->total_max_tokens.has_value()) {
        st->reserve_floor = compute_omni_reserve_floor(*st->total_max_tokens);
    }

    /* Extract optional thinking budget for per-round clamping on Round 1+. */
    if (b.contains("thinking_token_budget") && b["thinking_token_budget"].is_number_integer()) {
        const int64_t tb = b["thinking_token_budget"].get<int64_t>();
        if (tb >= 0) st->orig_thinking_budget = tb;
    } else if (b.contains("thinking") && b["thinking"].is_object() &&
               b["thinking"].contains("budget_tokens") &&
               b["thinking"]["budget_tokens"].is_number_integer()) {
        const int64_t tb = b["thinking"]["budget_tokens"].get<int64_t>();
        if (tb >= 0) st->orig_thinking_budget = tb;
    } else if (b.contains("reasoning") && b["reasoning"].is_object() &&
               b["reasoning"].contains("max_tokens") &&
               b["reasoning"]["max_tokens"].is_number_integer()) {
        const int64_t tb = b["reasoning"]["max_tokens"].get<int64_t>();
        if (tb >= 0) st->orig_thinking_budget = tb;
    }

    st->base_req_json = b;
    /* Translate legacy `function_call` into `tool_choice` before erasing `functions`/`function_call`. */
    if ((!st->base_req_json.contains("tool_choice") || st->base_req_json["tool_choice"].is_null()) &&
        st->base_req_json.contains("function_call") && !st->base_req_json["function_call"].is_null()) {
        const json& fc = st->base_req_json["function_call"];
        if (fc.is_string()) {
            st->base_req_json["tool_choice"] = fc;
        } else if (fc.is_object() && fc.contains("name") && fc["name"].is_string()) {
            st->base_req_json["tool_choice"] = json{
                { "type", "function" },
                { "function", { { "name", fc["name"] } } }
            };
        }
    }
    st->base_req_json.erase("max_completion_tokens");
    st->base_req_json.erase("max_output_tokens");
    st->base_req_json.erase("max_new_tokens");
    st->base_req_json.erase("n_predict");
    st->base_req_json.erase("functions");
    st->base_req_json.erase("function_call");
    if (used_legacy_functions) {
        st->legacy_functions = true;
        st->base_req_json["parallel_tool_calls"] = false;
    }
    if (st->total_max_tokens.has_value()) {
        st->base_req_json["max_tokens"] = *st->total_max_tokens;
    } else if (parsed_unlimited_sentinel) {
        /* Preserve explicit negative sentinel (-1) so parse_chat_request treats it as unlimited
         * rather than substituting --default-max-tokens. */
        st->base_req_json["max_tokens"] = -1;
    } else {
        st->base_req_json.erase("max_tokens");
    }

    json r0_messages = b.contains("messages") ? b["messages"] : json::array();
    inject_omni_system_contract(r0_messages, st->routing);

    json r0_json = st->base_req_json;
    r0_json["messages"] = r0_messages;
    r0_json["tools"] = st->routing.merged_tools;
    if (!st->forced_omni_tool.empty()) {
        r0_json["tool_choice"] = json{
            { "type", "function" },
            { "function", { { "name", st->forced_omni_tool } } }
        };
    } else if (!r0_json.contains("tool_choice") || r0_json["tool_choice"].is_null()) {
        r0_json["tool_choice"] = "auto";
    }

    OaiRequest round0_req;
    ApiError r0_err;
    OmniParseMediaBridge media_bridge;
    media_bridge.capture = true;

    int rc0 = parse_chat_request(r0_json.dump(-1, ' ', false, json::error_handler_t::replace),
                                 odeps_, lim_, &round0_req, &r0_err, &media_bridge);
    /* If Round 0 overflowed context and prior-think drop is allowed, try Stage 1-3 before 400! */
    if (rc0 < 0 && r0_err.code == "context_length_exceeded" &&
        deps_.omni_tools->config().drop_prior_think != DropPriorThinkMode::Never) {
        const auto elig = eligible_prior_think_indices(r0_messages, true, r0_messages.size());
        if (!elig.empty()) {
            for (size_t idx : elig) st->dropped_think_indices.insert(idx);
            st->prior_think_strip_all = true;
            r0_json["messages"] = strip_prior_think_messages(r0_messages, st->dropped_think_indices);
            media_bridge = OmniParseMediaBridge{};
            media_bridge.capture = true;
            r0_err = ApiError{};
            rc0 = parse_chat_request(r0_json.dump(-1, ' ', false, json::error_handler_t::replace),
                                     odeps_, lim_, &round0_req, &r0_err, &media_bridge);
        }
    }
    if (rc0 < 0) {
        return error_response(r0_err, req.peer, shape);
    }

    if (apply_request_headers_to_oai(req, lim_, &round0_req, &r0_err) < 0) {
        return error_response(r0_err, req.peer, shape);
    }

    round0_req.shape = shape;
    if (shape != ApiShape::OpenAI) round0_req.id = random_id(id_prefix);
    st->req_id = round0_req.id;
    st->created_ts = round0_req.created;
    if (round0_req.session_label.empty()) round0_req.session_label = session_label;
    st->session_label = round0_req.session_label;
    if (used_legacy_functions) round0_req.legacy_functions = true;
    st->legacy_functions = round0_req.legacy_functions;
    st->control_vector_flag  = round0_req.control_vector;
    st->control_vector_name  = round0_req.control_vector_name;
    st->control_vector_name2 = round0_req.control_vector_name2;
    st->control_vector_name3 = round0_req.control_vector_name3;
    round0_req.context_management = context_management;
    round0_req.echo_json = echo_json;
    round0_req.tool_namespace = tool_namespace;
    round0_req.peer = req.peer;
    round0_req.t_received_ns = req.t_received_ns;

    /* Capture Round-0 lowered messages (with RAD_MEDIA_MARKER) & shared decoded media bytes. */
    st->transcript = media_bridge.lowered_messages.is_array()
                         ? std::move(media_bridge.lowered_messages)
                         : std::move(r0_messages);
    st->initial_transcript_len = st->transcript.size();
    st->media_cache = std::move(media_bridge.media_cache);
    st->expected_media_markers = count_media_markers_in_messages(st->transcript);

    /* Pin Round-0 CAST turn context & user hash so synthetic tool/rescue turns never clobber route. */
    st->pinned_cast_turn_ctx = round0_req.cast_turn_ctx;
    st->pinned_cast_user_hash = round0_req.cast_last_user_hash;

    /* Step 4: Synchronous admission control BEFORE committing 200 OK (429/503 returned cleanly!). */
    if (auto no = admit(1, req.peer, shape, "n")) {
        return *no;
    }
    log_admitted(round0_req);

    return serve_omni_tool_loop(req, std::move(st), std::move(round0_req), eff_mode);
}

/* ================================================================== multi-round loop */

HttpResponse Server::serve_omni_tool_loop(const HttpRequest& req,
                                          std::shared_ptr<OmniLoopState> st,
                                          OaiRequest round0_req,
                                          OmniToolsMode eff_mode) {
    const bool is_streaming = round0_req.stream;
    const std::string saved_npack_project = round0_req.npack_project;
    const std::string saved_peer = req.peer;
    const int64_t saved_t_received = req.t_received_ns;
    /* NEVER capture stack-bound req.closed (`&hreq`) into a streaming background thread:
     * streaming disconnect cancellation comes strictly from `res.on_close` -> `st->ctrl->peer_closed`. */
    const std::function<bool()> req_closed = is_streaming ? std::function<bool()>{} : req.closed;

    /* Helper: parse Round R >= 1 with exact-token monotonic prior-think drop + Stage 4 overflow net.
     * Captures ONLY by value (`this`, `st`, copied strings/timestamps) so it never dangles on
     * streaming background worker threads. */
    auto prepare_next_round = [this, st, saved_npack_project, saved_peer, saved_t_received](
                                  int64_t cur_max_tokens, OaiRequest* out_req,
                                  ApiError* out_err) -> int {
        const DropPriorThinkMode dpt = deps_.omni_tools->config().drop_prior_think;
        if (dpt == DropPriorThinkMode::Always) {
            for (size_t idx : eligible_prior_think_indices(
                     st->transcript, st->prior_think_strip_all, st->initial_transcript_len)) {
                st->dropped_think_indices.insert(idx);
            }
        }

        auto try_parse = [&](const json& msgs, OaiRequest* dst, ApiError* perr) -> int {
            if (count_media_markers_in_messages(msgs) != st->expected_media_markers) {
                *perr = err_internal("media marker invariant violated across tool round");
                return RAD_E_STATE;
            }
            json rj = st->base_req_json;
            rj["messages"] = msgs;
            if (st->synthesis_force_no_tools) {
                if (st->routing.has_client_tools()) {
                    rj["tools"] = st->routing.client_tools;
                    rj["tool_choice"] = "auto";
                } else {
                    rj.erase("tools");
                    rj["tool_choice"] = "none";
                }
            } else {
                rj["tools"] = st->routing.merged_tools;
                if (st->synthesis_mode || st->relaxed_forced_choice) {
                    rj["tool_choice"] = "auto";
                } else if (!st->forced_omni_tool.empty()) {
                    rj["tool_choice"] = json{
                        { "type", "function" },
                        { "function", { { "name", st->forced_omni_tool } } }
                    };
                } else if (!rj.contains("tool_choice") || rj["tool_choice"].is_null()) {
                    rj["tool_choice"] = "auto";
                }
            }

            if (cur_max_tokens > 0) {
                rj["max_tokens"] = cur_max_tokens;
                if (st->orig_thinking_budget.has_value()) {
                    apply_thinking_budget_to_json(
                        rj, clamp_omni_thinking_budget(*st->orig_thinking_budget, cur_max_tokens));
                }
                /* Decrement/clamp min_tokens so Round 1+ never fails with min_tokens > max_tokens. */
                if (rj.contains("min_tokens") && rj["min_tokens"].is_number_integer()) {
                    const int64_t orig_min = rj["min_tokens"].get<int64_t>();
                    const int64_t rem_min = std::min(std::max<int64_t>(0, orig_min - st->cum_completion_tokens),
                                                     cur_max_tokens);
                    if (rem_min > 0) rj["min_tokens"] = rem_min;
                    else rj.erase("min_tokens");
                }
            } else {
                if (st->unlimited_max_tokens) rj["max_tokens"] = -1;
                else rj.erase("max_tokens");
                if (rj.contains("min_tokens") && rj["min_tokens"].is_number_integer()) {
                    const int64_t orig_min = rj["min_tokens"].get<int64_t>();
                    const int64_t rem_min = std::max<int64_t>(0, orig_min - st->cum_completion_tokens);
                    if (rem_min > 0) rj["min_tokens"] = rem_min;
                    else rj.erase("min_tokens");
                }
            }

            OmniParseMediaBridge mb;
            mb.reuse = st->media_cache && !st->media_cache->empty();
            mb.media_cache = st->media_cache;
            *dst = OaiRequest{};
            *perr = ApiError{};
            return parse_chat_request(rj.dump(-1, ' ', false, json::error_handler_t::replace),
                                      odeps_, lim_, dst, perr, &mb);
        };

        json send_msgs = st->dropped_think_indices.empty()
                             ? st->transcript
                             : strip_prior_think_messages(st->transcript, st->dropped_think_indices);
        int rc = try_parse(send_msgs, out_req, out_err);

        /* Exact-token monotonic Auto prior-think drop (Stages 1, 2, 3).
         * When caller omitted max_tokens (cur_max_tokens <= 0), avoid comparing against
         * clamp_max_tokens()'s context-filling `max_ctx - np` (which would always be >= 0.85*max_ctx!). */
        auto needs_drop = [&]() -> bool {
            if (rc < 0 && out_err->code == "context_length_exceeded") return true;
            if (rc >= 0 && opt_.max_ctx > 0 && !out_req->prompts.empty()) {
                const int64_t np = (int64_t)out_req->prompts[0].tokens.size();
                const int64_t want = (cur_max_tokens > 0)
                                         ? cur_max_tokens
                                         : ((!st->unlimited_max_tokens && lim_.default_max_tokens > 0)
                                                ? lim_.default_max_tokens
                                                : std::min<int64_t>(out_req->max_tokens, 4096));
                if (np + want >= (int64_t)(0.85 * (double)opt_.max_ctx)) return true;
            }
            return false;
        };

        if (dpt == DropPriorThinkMode::Auto && needs_drop()) {
            const auto elig = eligible_prior_think_indices(
                st->transcript, st->prior_think_strip_all, st->initial_transcript_len);
            /* Stage 1: drop all eligible except the most recent one */
            if (elig.size() >= 2) {
                bool added = false;
                for (size_t i = 0; i + 1 < elig.size(); ++i)
                    added |= st->dropped_think_indices.insert(elig[i]).second;
                if (added) {
                    send_msgs = strip_prior_think_messages(st->transcript, st->dropped_think_indices);
                    rc = try_parse(send_msgs, out_req, out_err);
                }
            }
            /* Stage 2: drop all eligible including most recent */
            if (needs_drop() && !elig.empty()) {
                bool added = false;
                for (size_t idx : elig) added |= st->dropped_think_indices.insert(idx).second;
                if (added) {
                    send_msgs = strip_prior_think_messages(st->transcript, st->dropped_think_indices);
                    rc = try_parse(send_msgs, out_req, out_err);
                }
            }
            /* Stage 3: hard overflow -> include non-tool prior assistants */
            if (rc < 0 && out_err->code == "context_length_exceeded") {
                st->prior_think_strip_all = true;
                const auto all_elig = eligible_prior_think_indices(
                    st->transcript, true, st->initial_transcript_len);
                for (size_t idx : all_elig) st->dropped_think_indices.insert(idx);
                send_msgs = strip_prior_think_messages(st->transcript, st->dropped_think_indices);
                rc = try_parse(send_msgs, out_req, out_err);
            }
        }

        /* Stage 4: Post-header Round >= 1 overflow safety net — truncate tool outputs head+tail
         * and force synthesis so a committed 200 OK stream never crashes mid-flight! */
        auto still_overflow = [&]() -> bool {
            if (rc < 0 && out_err->code == "context_length_exceeded") return true;
            if (rc >= 0 && opt_.max_ctx > 1024 && !out_req->prompts.empty() &&
                (int64_t)out_req->prompts[0].tokens.size() > opt_.max_ctx - 512) {
                return true;
            }
            return false;
        };
        if (still_overflow()) {
            st->synthesis_mode = true;
            st->synthesis_force_no_tools = true;
            for (size_t cap : { size_t(1024), size_t(384), size_t(128) }) {
                if (shrink_recent_tool_outputs(st->transcript, st->initial_transcript_len, cap)) {
                    send_msgs = st->dropped_think_indices.empty()
                                    ? st->transcript
                                    : strip_prior_think_messages(st->transcript, st->dropped_think_indices);
                    rc = try_parse(send_msgs, out_req, out_err);
                    if (!still_overflow()) break;
                }
            }
        }
        if (rc < 0 && out_err->param == "min_tokens" && st->base_req_json.contains("min_tokens")) {
            /* If Round 1+ context room shrank below remaining min_tokens, drop min_tokens cleanly. */
            st->base_req_json.erase("min_tokens");
            rc = try_parse(send_msgs, out_req, out_err);
        }
        if (rc < 0) return rc;
        /* If prompt still sits close to max_ctx after Stage 4 shrink, clamp max_tokens (and
         * parsed sp.min_tokens) cleanly or fail with context_length_exceeded. */
        if (opt_.max_ctx > 0 && !out_req->prompts.empty()) {
            const int64_t np = (int64_t)out_req->prompts[0].tokens.size();
            if (np >= opt_.max_ctx) {
                *out_err = ApiError{
                    400, "invalid_request_error", "context_length_exceeded", "messages",
                    "prompt exceeds max context length (" + std::to_string(np) +
                        " >= " + std::to_string(opt_.max_ctx) + ")"
                };
                return RAD_E_INVAL;
            }
            const int64_t avail = opt_.max_ctx - np;
            if (out_req->max_tokens > avail) {
                out_req->max_tokens = (int32_t)std::max<int64_t>(1, avail);
            }
            if (out_req->sp.min_tokens > out_req->max_tokens) {
                out_req->sp.min_tokens = out_req->max_tokens;
            }
        }

        /* Re-apply pinned Round-0 CAST route/hash and request identity/shape/header metadata. */
        out_req->cast_turn_ctx = st->pinned_cast_turn_ctx;
        out_req->cast_last_user_hash = st->pinned_cast_user_hash;
        out_req->shape = st->shape;
        out_req->id = st->req_id;
        out_req->created = st->created_ts;
        out_req->session_label = st->session_label;
        out_req->legacy_functions = st->legacy_functions;
        out_req->control_vector = st->control_vector_flag;
        out_req->control_vector_name = st->control_vector_name;
        out_req->control_vector_name2 = st->control_vector_name2;
        out_req->control_vector_name3 = st->control_vector_name3;
        out_req->context_management = st->context_management;
        out_req->echo_json = st->echo_json;
        out_req->tool_namespace = st->tool_namespace;
        out_req->npack_project = saved_npack_project;
        out_req->peer = saved_peer;
        out_req->t_received_ns = saved_t_received;

        /* KV-preserving terminal tool-opener suppression (soft hint) on first synthesis attempt. */
        if (st->synthesis_mode && !st->synthesis_force_no_tools && !st->routing.has_client_tools()) {
            const auto sup = resolve_terminal_tool_suppress_tokens(deps_.tok);
            for (int32_t tid : sup) {
                if (std::find(out_req->sp.suppress_tokens.begin(),
                              out_req->sp.suppress_tokens.end(), tid) ==
                    out_req->sp.suppress_tokens.end()) {
                    out_req->sp.suppress_tokens.push_back(tid);
                }
            }
        }
        return RAD_OK;
    };

    /* Outcome of running the full multi-round loop (invoked either synchronously for blocking
     * or inside a pull-driven streaming runner). */
    struct LoopOutcome {
        bool        aborted      = false;
        bool        stopping     = false;
        bool        has_error    = false;
        ApiError    err;
        OaiRequest  final_req;
        ChoiceOut   final_choice;
        UsageOut    usage;
        TimingsOut  timings;
    };

    /* Shared multi-round execution engine; `emit_chunk` is optional (used for SSE keepalives).
     * Exclusive owner of `gens` and `retire()`. Accepts optional pre-submitted Round-0 `pre_gens`
     * so streaming requests validate & submit Round 0 synchronously BEFORE committing HTTP 200 OK. */
    auto run_loop = [this, st, prepare_next_round, is_streaming, saved_t_received, req_closed](
                        OaiRequest initial_req,
                        std::vector<Generation> pre_gens,
                        const std::function<void(std::string)>& emit_chunk) -> LoopOutcome {
        /* RAII guard guaranteeing any unretired generations (pre-submitted Round 0 OR current
         * round `gens`) are ALWAYS cancelled & retired on EVERY early return or exception unwind
         * (prevents Sink heap-UAF & unreaped scheduler sequences). */
        struct GensGuard {
            Server*                        srv;
            std::shared_ptr<OmniStreamControl> ctrl;
            std::vector<Generation>*       vec;
            ~GensGuard() {
                if (!vec || vec->empty()) return;
                bool any_unretired = false;
                for (const auto& g : *vec) {
                    if (!g.retired) { any_unretired = true; break; }
                }
                if (any_unretired) {
                    const bool peer = ctrl && ctrl->peer_closed.load(std::memory_order_acquire);
                    srv->cancel_all(*vec, /*count_disconnect=*/peer);
                    if (ctrl) ctrl->clear_active_ids();
                    srv->retire(*vec);
                }
            }
        };
        GensGuard pre_gens_guard{ this, st->ctrl, &pre_gens };

        LoopOutcome out;
        OaiRequest cur_req = std::move(initial_req);
        auto last_ka = std::chrono::steady_clock::now();
        bool has_last_choice = false;
        ChoiceOut last_choice;
        TimingsOut last_timings;

        auto maybe_keepalive = [&]() {
            if (!is_streaming || !emit_chunk) return;
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_ka).count() >= 250) {
                emit_chunk(": omni-tool round=" + std::to_string(st->rounds) + "\n\n");
                last_ka = now;
            }
        };

        auto is_cancelled = [&]() -> bool {
            if (st->ctrl->peer_closed.load(std::memory_order_acquire)) return true;
            if (req_closed && req_closed()) {
                st->ctrl->signal_cancel();
                return true;
            }
            return false;
        };

        auto make_usage = [&]() -> UsageOut {
            UsageOut u;
            u.prompt     = st->last_prompt_tokens;
            u.cached     = st->last_cached_tokens;
            u.completion = st->cum_completion_tokens;
            u.reasoning  = st->cum_reasoning_tokens;
            return u;
        };

        for (;;) {
            if (is_cancelled()) {
                out.aborted = true;
                return out;
            }
            if (stopping_.load(std::memory_order_acquire)) {
                out.aborted = true;
                out.stopping = true;
                out.final_req = cur_req;
                out.usage = make_usage();
                out.timings = last_timings;
                return out;
            }

            /* Budget check before this round */
            int64_t cur_max_tokens = 0;
            if (st->total_max_tokens.has_value()) {
                const int64_t rem = *st->total_max_tokens - st->cum_completion_tokens;
                if (rem <= 0) {
                    out.final_req = cur_req;
                    if (has_last_choice) {
                        out.final_choice = std::move(last_choice);
                        out.timings = last_timings;
                    }
                    out.final_choice.finish = Finish::Length;
                    sanitize_final_choice(*st, &out.final_choice, false);
                    out.usage = make_usage();
                    return out;
                }
                if (!st->synthesis_mode && st->reserve_floor > 0 && rem <= st->reserve_floor) {
                    st->synthesis_mode = true;
                }
                cur_max_tokens = rem;
            }

            if (st->rounds > 0) {
                maybe_keepalive();
                ApiError perr;
                if (prepare_next_round(cur_max_tokens, &cur_req, &perr) < 0) {
                    out.has_error = true;
                    out.err = perr;
                    out.final_req = cur_req;
                    out.usage = make_usage();
                    return out;
                }
            } else {
                /* Round 0: pin CAST context & preserve clamp_max_tokens() (never exceed max_tokens_cap or max_ctx - n_prompt) */
                if (cur_max_tokens > 0) {
                    const int64_t capped = (cur_req.max_tokens > 0)
                        ? std::min<int64_t>(cur_req.max_tokens, cur_max_tokens)
                        : cur_max_tokens;
                    cur_req.max_tokens = (int32_t)std::min<int64_t>(capped, INT32_MAX);
                }
                cur_req.cast_turn_ctx = st->pinned_cast_turn_ctx;
                cur_req.cast_last_user_hash = st->pinned_cast_user_hash;
            }

            /* Dynamic reserve cutoff for pump(): active ONLY when caller set max_tokens, not yet
             * in synthesis mode, and effective round cap > reserve_floor. Fires ONLY on unclosed
             * <think> or in-progress `omni_*` calls — NEVER on visible prose/code or client tools! */
            const int64_t eff_round_cap =
                (cur_req.max_tokens > 0 && cur_max_tokens > 0)
                    ? std::min<int64_t>(cur_max_tokens, cur_req.max_tokens)
                    : (cur_max_tokens > 0 ? cur_max_tokens : (int64_t)cur_req.max_tokens);
            const int64_t soft_cutoff =
                (st->total_max_tokens.has_value() && !st->synthesis_mode &&
                 st->reserve_floor > 0 && eff_round_cap > st->reserve_floor)
                    ? (eff_round_cap - st->reserve_floor)
                    : 0;

            std::vector<Generation> gens;
            GensGuard gens_guard{ this, st->ctrl, &gens };
            if (st->rounds == 0 && !pre_gens.empty()) {
                gens = std::move(pre_gens);
                pre_gens.clear();
            } else {
                ApiError serr;
                const std::function<bool()> gone_fn = [&]() {
                    return is_cancelled() || stopping_.load(std::memory_order_acquire);
                };
                const int sub = submit_all(cur_req, &gens, &serr, nullptr, &gone_fn);
                if (sub < 0) {
                    retire(gens);
                    /* Check stopping_ BEFORE RAD_E_CANCELLED so server stop emits 503/error SSE,
                     * never silent client_closed EOF. */
                    if (stopping_.load(std::memory_order_acquire) && !is_cancelled()) {
                        out.aborted = true;
                        out.stopping = true;
                        out.final_req = cur_req;
                        out.usage = make_usage();
                        return out;
                    }
                    if (sub == RAD_E_CANCELLED || is_cancelled()) {
                        out.aborted = true;
                        return out;
                    }
                    out.has_error = true;
                    out.err = serr;
                    out.final_req = cur_req;
                    out.usage = make_usage();
                    return out;
                }
            }

            std::vector<uint64_t> active_ids;
            active_ids.reserve(gens.size());
            for (const auto& g : gens) active_ids.push_back(g.id);
            st->ctrl->register_active_ids(deps_.sched, active_ids);

            bool soft_cut_fired = false;
            for (;;) {
                pump(gens, cur_req);

                /* Dynamic in-process reserve_floor guard (Blueprint §4.3 Carbon P0-5):
                 * Uses cancel_all(gens, false) (do not increment disconnect metric) so retire(gens)
                 * cleanly moves any in-flight sink into the graveyard until the scheduler completes. */
                if (soft_cutoff > 0 && !gens.empty() && !gens[0].closed &&
                    gens[0].n_tokens_seen >= soft_cutoff &&
                    should_soft_cutoff_text(gens[0].think.inside(), gens[0].text)) {
                    soft_cut_fired = true;
                    cancel_all(gens, /*count_disconnect=*/false);
                    gens[0].finish = Finish::Length;
                    break;
                }

                if (all_done(gens)) break;

                if (is_cancelled()) {
                    cancel_all(gens, true);
                    record(cur_req, gens, Finish::Cancelled);
                    st->ctrl->clear_active_ids();
                    retire(gens);
                    out.aborted = true;
                    return out;
                }
                if (stopping_.load(std::memory_order_acquire)) {
                    cancel_all(gens, false);
                    record(cur_req, gens, Finish::Cancelled);
                    st->ctrl->clear_active_ids();
                    retire(gens);
                    out.aborted = true;
                    out.stopping = true;
                    out.final_req = cur_req;
                    out.usage = make_usage();
                    out.timings = last_timings;
                    return out;
                }

                maybe_keepalive();

                for (auto& g : gens) if (!g.closed) { g.sink->wait(50); break; }
            }

            st->ctrl->clear_active_ids();

            /* Check for engine failure (unless we intentionally triggered soft_cut_fired) */
            if (!soft_cut_fired) {
                for (auto& g : gens) {
                    if (g.finish == Finish::Error) {
                        const std::string why = engine_failure(*g.sink);
                        record(cur_req, gens, Finish::Error);
                        retire(gens);
                        out.has_error = true;
                        out.err = err_internal(why);
                        out.final_req = cur_req;
                        out.usage = make_usage();
                        return out;
                    }
                }
            }

            /* Usage accounting: standard usage reports final-round prompt/cached; header sums cum. */
            const UsageOut ru = usage_of(cur_req, gens);
            st->last_prompt_tokens = ru.prompt;
            st->last_cached_tokens = ru.cached;
            st->cum_prompt_tokens += ru.prompt;
            st->cum_cached_tokens += ru.cached;
            st->cum_completion_tokens += ru.completion;
            if (ru.reasoning >= 0) {
                st->cum_reasoning_tokens = std::max<int64_t>(0, st->cum_reasoning_tokens) + ru.reasoning;
            }
            const TimingsOut rtimings = timings_of(gens, saved_t_received);

            ChoiceOut choice;
            choice.index = gens[0].index;
            choice.finish = soft_cut_fired ? Finish::Length : gens[0].finish;
            choice.stop_word = gens[0].stop_word;
            if (cur_req.want_logprobs)
                choice.logprobs = kept_logprobs_local(gens[0].logprobs, gens[0].stop_cut);
            if (cur_req.return_tokens) choice.tokens = gens[0].tokens;
            parse_reply_into_choice_helper(
                cur_req, gens[0].text, &choice, gens[0].think_close_gated,
                gens[0].think_close_ends, gens[0].think_close_forced_indices,
                gens[0].think_close_forced_ungated);
            if (soft_cut_fired) choice.finish = Finish::Length;

            /* Save last sanitized snapshot in case a subsequent round exits on rem <= 0. */
            last_choice = choice;
            last_timings = rtimings;
            has_last_choice = true;

            /* Partition tool calls into caller_calls, omni_calls, invalid_calls. */
            std::vector<ToolCall> caller_calls;
            std::vector<ToolCall> omni_calls;
            for (const ToolCall& tc : choice.msg.tool_calls) {
                const std::string lo = ascii_lower_local(tc.name);
                if (st->routing.client_tool_names_lower.count(lo) > 0) {
                    caller_calls.push_back(tc);
                } else if (st->routing.active_omni_names.count(tc.name) > 0) {
                    omni_calls.push_back(tc);
                }
            }

            /* Helper: record metrics with final sanitized finish reason and retire gens cleanly. */
            auto finalize_and_retire = [&](Finish rec_finish) {
                record(cur_req, gens, rec_finish);
                retire(gens);
                st->rounds++;
            };

            /* Case 1: Any caller tool call -> yield ONLY caller calls & ONLY this round's reasoning! */
            if (!caller_calls.empty()) {
                sanitize_final_choice(*st, &choice, /*yielding_caller_tools=*/true);
                finalize_and_retire(choice.finish);
                out.final_req = cur_req;
                out.final_choice = std::move(choice);
                out.usage = make_usage();
                out.timings = rtimings;
                return out;
            }

            /* Case 2: Internal `omni_*` tool calls */
            if (!omni_calls.empty()) {
                const bool closed_phase =
                    st->synthesis_mode || st->synthesis_force_no_tools ||
                    st->tool_rounds >= st->max_tool_rounds ||
                    st->cum_tool_wall_ms >= kOmniMaxCumToolWallMs;

                if (closed_phase) {
                    if (st->synthetic_rejects < 1) {
                        finalize_and_retire(choice.finish);
                        st->synthetic_rejects++;
                        st->synthesis_mode = true;
                        st->synthesis_force_no_tools = true;
                        /* Append assistant call turn + TOOL_EXECUTION_CLOSED rejections so model synthesizes */
                        json tc_arr = json::array();
                        for (const ToolCall& tc : omni_calls) {
                            tc_arr.push_back(json{
                                { "id", tc.id }, { "type", "function" },
                                { "function", { { "name", tc.name }, { "arguments", scrub_media_marker(tc.arguments) } } }
                            });
                        }
                        json asst = { { "role", "assistant" },
                                      { "content", scrub_media_marker(choice.msg.content) },
                                      { "tool_calls", std::move(tc_arr) } };
                        if (!choice.msg.reasoning.empty())
                            asst["reasoning_content"] = scrub_media_marker(choice.msg.reasoning);
                        st->transcript.push_back(std::move(asst));
                        for (const ToolCall& tc : omni_calls) {
                            st->transcript.push_back(json{
                                { "role", "tool" },
                                { "tool_call_id", tc.id },
                                { "name", tc.name },
                                { "content", "TOOL_EXECUTION_CLOSED: internal omni tool phase closed; "
                                             "output your complete final answer directly without calling tools." }
                            });
                        }
                        continue;
                    }
                    /* Already rejected once -> mandatory final sanitizer strips calls and returns! */
                    sanitize_final_choice(*st, &choice, /*yielding_caller_tools=*/false);
                    finalize_and_retire(choice.finish);
                    out.final_req = cur_req;
                    out.final_choice = std::move(choice);
                    out.usage = make_usage();
                    out.timings = rtimings;
                    return out;
                }

                finalize_and_retire(choice.finish);

                /* Append assistant message with omni_calls (scrubbing any accidental RAD_MEDIA_MARKER). */
                json tc_arr = json::array();
                for (const ToolCall& tc : omni_calls) {
                    tc_arr.push_back(json{
                        { "id", tc.id }, { "type", "function" },
                        { "function", { { "name", tc.name }, { "arguments", scrub_media_marker(tc.arguments) } } }
                    });
                }
                json asst = { { "role", "assistant" },
                              { "content", scrub_media_marker(choice.msg.content) },
                              { "tool_calls", std::move(tc_arr) } };
                if (!choice.msg.reasoning.empty())
                    asst["reasoning_content"] = scrub_media_marker(choice.msg.reasoning);
                st->transcript.push_back(std::move(asst));

                /* Execute up to kOmniMaxCallsPerRound = 8 calls within cumulative 30s wall budget. */
                for (size_t i = 0; i < omni_calls.size(); ++i) {
                    if (is_cancelled()) {
                        out.aborted = true;
                        return out;
                    }
                    maybe_keepalive();
                    const ToolCall& tc = omni_calls[i];
                    std::string result_text;

                    if ((int)i >= kOmniMaxCallsPerRound) {
                        result_text = "ERROR: per-round tool call cap (8) reached; "
                                      "synthesize using results above.";
                    } else if (st->cum_tool_wall_ms >= kOmniMaxCumToolWallMs) {
                        result_text = "ERROR: cumulative tool wall-clock budget (30s) reached; "
                                      "synthesize using results above.";
                    } else {
                        const std::string mkey = canonical_tool_memo_key(tc.name, tc.arguments);
                        auto mit = st->call_memo.find(mkey);
                        if (mit != st->call_memo.end()) {
                            result_text = mit->second.text;
                        } else {
                            const int rem_wall = (int)std::max<int64_t>(
                                100, kOmniMaxCumToolWallMs - st->cum_tool_wall_ms);
                            const int call_to = std::min(deps_.omni_tools->config().lua_timeout_ms, rem_wall);
                            const OmniToolCallResult tr = deps_.omni_tools->execute(
                                tc.name, tc.arguments,
                                &st->ctrl->coproc_cancel, st->ctrl->wake_eventfd, call_to,
                                &st->routing.active_omni_names);
                            st->cum_tool_wall_ms += (int64_t)std::max(0.0, tr.latency_ms);
                            result_text = tr.text;
                            if (tr.is_error) st->consec_err_by_tool[tc.name]++;
                            else st->consec_err_by_tool[tc.name] = 0;

                            if (!tr.transient_error && st->call_memo.size() < kOmniMaxMemoEntries) {
                                st->call_memo.emplace(
                                    mkey, CachedToolOut{ tr.text, tr.is_error, tr.status, tr.code });
                            }
                        }
                    }

                    st->transcript.push_back(json{
                        { "role", "tool" },
                        { "tool_call_id", tc.id },
                        { "name", tc.name },
                        { "content", scrub_media_marker(result_text) }
                    });
                }

                st->tool_rounds++;
                st->relaxed_forced_choice = true; /* Relax forced/required tool_choice after 1st execution! */
                if (st->tool_rounds >= st->max_tool_rounds) {
                    st->synthesis_mode = true;
                }
                continue;
            }

            /* Case 3: No valid tool calls — check truncated protocol tails & empty-visible recovery. */
            bool tail_hit = false;
            std::string stripped_tail;
            const std::string stripped_vis = strip_unclosed_tool_protocol_tail(
                choice.msg.content, &tail_hit, &stripped_tail);

            if (choice.finish == Finish::Length && tail_hit) {
                /* If client tools exist and the truncated tail does NOT name an omni_* tool,
                 * it's a truncated client Write/Edit call — return Finish::Length directly! */
                if (st->routing.has_client_tools() && !stripped_tail_is_omni_tool(stripped_tail)) {
                    sanitize_final_choice(*st, &choice, false);
                    finalize_and_retire(choice.finish);
                    out.final_req = cur_req;
                    out.final_choice = std::move(choice);
                    out.usage = make_usage();
                    out.timings = rtimings;
                    return out;
                }
                if (st->length_rescue_turns < 1) {
                    finalize_and_retire(choice.finish);
                    st->length_rescue_turns++;
                    st->synthesis_mode = true;
                    st->synthesis_force_no_tools = true;
                    st->protocol_tail_stripped = true;
                    append_jinja_safe_recovery(
                        st->transcript,
                        "TOOL_EXECUTION_CLOSED: tool phase complete; output your complete final "
                        "answer directly without calling tools.",
                        stripped_vis);
                    continue;
                }
            }

            if (has_empty_visible_with_reasoning(choice.msg.content, choice.msg.reasoning)) {
                if (choice.finish == Finish::Length && st->length_rescue_turns < 1) {
                    finalize_and_retire(choice.finish);
                    st->length_rescue_turns++;
                    st->synthesis_mode = true;
                    st->synthesis_force_no_tools = true;
                    append_jinja_safe_recovery(
                        st->transcript,
                        "Output your complete final answer concisely now.",
                        "");
                    continue;
                }
                if ((choice.finish == Finish::Stop || choice.finish == Finish::StopString) &&
                    st->eos_think_recoveries < 1) {
                    finalize_and_retire(choice.finish);
                    st->eos_think_recoveries++;
                    st->synthesis_mode = true;
                    append_jinja_safe_recovery(
                        st->transcript,
                        "Output your final visible answer now.",
                        "");
                    continue;
                }
            }

            /* Final exit: MANDATORY single final-choice sanitizer on ALL paths! */
            sanitize_final_choice(*st, &choice, /*yielding_caller_tools=*/false);
            finalize_and_retire(choice.finish);
            out.final_req = cur_req;
            out.final_choice = std::move(choice);
            out.usage = make_usage();
            out.timings = rtimings;
            return out;
        }
    };

    /* ------------------------------------------------------------------ blocking mode */
    if (!is_streaming) {
        AdmissionGuard slot_guard(this, 1);
        LoopOutcome out = run_loop(std::move(round0_req), {}, nullptr);
        if (out.aborted) {
            return out.stopping ? error_response(err_overloaded("this model is stopping"), req.peer, st->shape)
                                : client_closed();
        }
        if (out.has_error) {
            return error_response(out.err, req.peer, st->shape);
        }

        std::string body;
        if (st->shape == ApiShape::Anthropic) {
            body = anthropic_message_body(out.final_req, out.final_choice, out.usage);
        } else if (st->shape == ApiShape::Responses) {
            body = responses_body(out.final_req, out.final_choice, out.usage);
        } else {
            std::vector<ChoiceOut> choices;
            choices.push_back(std::move(out.final_choice));
            body = chat_completion_body(out.final_req, choices, out.usage, out.timings);
        }
        metrics_.observe_http(200);
        HttpResponse res = HttpResponse::json_body(200, std::move(body));
        res.set_header("X-Omni-Tools-Mode", omni_tools_mode_name(eff_mode));
        res.set_header("X-Omni-Tool-Rounds", std::to_string(st->tool_rounds));
        res.set_header("X-Omni-Cum-Prompt-Tokens", std::to_string(st->cum_prompt_tokens));
        if (!out.final_req.ignored_fields.empty()) {
            res.set_header("X-Radiance-Ignored-Fields",
                           format_ignored_fields_header(out.final_req.ignored_fields));
        }
        return res;
    }

    /* ------------------------------------------------------------------ streaming mode */
    /* Pre-stream synchronous Round-0 submit_all() BEFORE committing HTTP 200 OK!
     * Preserves exact HTTP 400/404/503 status parity with stock streaming_completion() for unknown
     * LoRA/control_vector/npack, stopping_, KV full, or unsupported sampling parameters. */
    auto pre_slot = std::make_unique<AdmissionGuard>(this, 1);
    if (st->total_max_tokens.has_value()) {
        const int64_t capped = (round0_req.max_tokens > 0)
            ? std::min<int64_t>(round0_req.max_tokens, *st->total_max_tokens)
            : *st->total_max_tokens;
        round0_req.max_tokens = (int32_t)std::min<int64_t>(capped, INT32_MAX);
    }
    round0_req.cast_turn_ctx = st->pinned_cast_turn_ctx;
    round0_req.cast_last_user_hash = st->pinned_cast_user_hash;

    std::vector<Generation> pre_r0_gens;
    {
        ApiError serr;
        const int sub = submit_all(round0_req, &pre_r0_gens, &serr, &req);
        if (sub < 0) {
            retire(pre_r0_gens);
            pre_slot.reset();
            /* Preserve HTTP 503 when stopping_ triggered RAD_E_CANCELLED (unless peer closed). */
            if (stopping_.load(std::memory_order_acquire) && !(req.closed && req.closed())) {
                return error_response(err_overloaded("this model is stopping"), req.peer, st->shape);
            }
            if (sub == RAD_E_CANCELLED) return client_closed();
            return error_response(serr, req.peer, st->shape);
        }
        /* Register active IDs immediately so an early res.on_close(false) cancels pre-submitted Round 0. */
        std::vector<uint64_t> r0_ids;
        r0_ids.reserve(pre_r0_gens.size());
        for (const auto& g : pre_r0_gens) r0_ids.push_back(g.id);
        st->ctrl->register_active_ids(deps_.sched, r0_ids);
    }

    /* Pre-stream validation + Round-0 parse + admit(1) + Round-0 submit_all() have ALL succeeded!
     * Now commit HTTP 200 SSE headers cleanly with single-owner heap state, bounded channel
     * backpressure, 250ms keepalive/disconnect polling, and exception-safe worker lifecycle. */
    constexpr size_t kMaxStreamBufferedBytes = 16u * 1024u * 1024u;
    struct OmniStreamRunner {
        Server* srv = nullptr;
        std::shared_ptr<OmniLoopState> st;
        std::unique_ptr<AdmissionGuard> slot_guard;
        std::function<LoopOutcome(OaiRequest, std::vector<Generation>,
                                  const std::function<void(std::string)>&)> run_fn;
        OaiRequest initial_req_full;
        OaiRequest initial_req_meta;
        std::vector<Generation> initial_r0_gens;
        bool opened_responses = false;
        bool started_worker = false;

        std::mutex              ch_mu;
        std::condition_variable ch_cv;
        std::deque<std::string> chunks;
        size_t                  buffered_bytes = 0;
        bool                    producer_done  = false;
        bool                    consumer_done  = false;
        std::thread             worker;

        void push(std::string s) {
            if (s.empty()) return;
            std::unique_lock<std::mutex> lk(ch_mu);
            /* Backpressure: bound buffered SSE memory on slow/stalled clients. */
            ch_cv.wait(lk, [&] {
                return buffered_bytes < kMaxStreamBufferedBytes || consumer_done ||
                       (st && st->ctrl && st->ctrl->peer_closed.load(std::memory_order_acquire));
            });
            if (consumer_done || (st && st->ctrl && st->ctrl->peer_closed.load(std::memory_order_acquire))) {
                return;
            }
            buffered_bytes += s.size();
            chunks.push_back(std::move(s));
            lk.unlock();
            ch_cv.notify_all();
        }

        void finish_and_join() {
            {
                std::lock_guard<std::mutex> lk(ch_mu);
                consumer_done = true;
            }
            if (st && st->ctrl) st->ctrl->signal_cancel();
            ch_cv.notify_all();
            if (worker.joinable()) worker.join();
            /* If client closed before worker ever started, cleanly cancel & retire pre-submitted Round 0. */
            if (!initial_r0_gens.empty() && srv) {
                srv->cancel_all(initial_r0_gens, true);
                if (st && st->ctrl) st->ctrl->clear_active_ids();
                srv->retire(initial_r0_gens);
                initial_r0_gens.clear();
            }
            slot_guard.reset();
        }

        ~OmniStreamRunner() {
            finish_and_join();
        }
    };

    auto runner = std::make_shared<OmniStreamRunner>();
    runner->srv = this;
    runner->st = st;
    runner->slot_guard = std::move(pre_slot);
    runner->initial_req_meta = round0_req;
    runner->initial_req_meta.prompts.clear();
    runner->initial_req_full = std::move(round0_req);
    runner->initial_r0_gens = std::move(pre_r0_gens);
    runner->run_fn = std::move(run_loop);

    HttpResponse res;
    res.status = 200;
    res.content_type = "text/event-stream; charset=utf-8";
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");
    res.set_header("X-Omni-Tools-Mode", omni_tools_mode_name(eff_mode));
    if (!runner->initial_req_meta.ignored_fields.empty()) {
        res.set_header("X-Radiance-Ignored-Fields",
                       format_ignored_fields_header(runner->initial_req_meta.ignored_fields));
    }

    /* on_close ONLY sets atomics + wakes eventfd + cancels active_seq_ids under sched_mu
     * and wakes the channel CV under ch_mu (eliminating CV lost-wakeup race!).
     * NEVER touches gens, retire(), or release(1)! */
    std::shared_ptr<OmniStreamControl> ctrl = st->ctrl;
    std::weak_ptr<OmniStreamRunner> weak_runner = runner;
    res.on_close = [ctrl, weak_runner](bool ok) {
        if (!ok) {
            ctrl->signal_cancel();
            if (auto r = weak_runner.lock()) {
                {
                    std::lock_guard<std::mutex> lk(r->ch_mu);
                }
                r->ch_cv.notify_all();
            }
        }
    };

    res.next = [runner](std::string& chunk) -> bool {
        /* Step A: For Responses API, immediately emit response.created + response.in_progress. */
        if (runner->st->shape == ApiShape::Responses && !runner->opened_responses) {
            runner->opened_responses = true;
            ResponsesStream rs(runner->initial_req_meta, 0, nullptr);
            chunk = rs.first_chunk();
            return true;
        }

        /* Step B: Launch single exclusive-owner loop thread on first pull.
         * Captures raw `OmniStreamRunner* r` (guaranteed alive until ~OmniStreamRunner joins worker). */
        if (!runner->started_worker) {
            runner->started_worker = true;
            const bool opened_resp = runner->opened_responses;
            OmniStreamRunner* r = runner.get();
            runner->worker = std::thread([r, opened_resp]() {
                /* Scope-exit guarantee: ALWAYS release slot_guard and publish producer_done so
                 * an unexpected exception can never call std::terminate() or deadlock consumer. */
                struct ProducerExit {
                    OmniStreamRunner* r;
                    ~ProducerExit() {
                        r->slot_guard.reset();
                        {
                            std::lock_guard<std::mutex> lk(r->ch_mu);
                            r->producer_done = true;
                        }
                        r->ch_cv.notify_all();
                    }
                } exit_guard{ r };

                try {
                    auto emit_cb = [r](std::string s) { r->push(std::move(s)); };
                    LoopOutcome out = r->run_fn(std::move(r->initial_req_full),
                                                std::move(r->initial_r0_gens), emit_cb);
                    /* Release admitted slot immediately upon loop exit. */
                    r->slot_guard.reset();

                    const bool peer_gone = r->st->ctrl->peer_closed.load(std::memory_order_acquire);
                    if (out.aborted) {
                        if (out.stopping && !peer_gone) {
                            const OaiRequest& ereq = out.final_req.id.empty()
                                                         ? r->initial_req_meta
                                                         : out.final_req;
                            r->push(emit_stream_error_sse(
                                r->st->shape, ereq, err_overloaded("this model is stopping"),
                                out.usage, out.timings, opened_resp));
                        }
                    } else if (out.has_error) {
                        r->push(emit_stream_error_sse(
                            r->st->shape, out.final_req, out.err, out.usage, out.timings,
                            opened_resp));
                    } else {
                        r->push(emit_parsed_choice_sse(
                            r->st->shape, out.final_req, out.final_choice, out.usage,
                            out.timings, opened_resp, r->st->content_mutated));
                    }
                } catch (const std::exception& e) {
                    RAD_ERR("omni-tools: streaming worker exception: %s", e.what());
                    if (!r->st->ctrl->peer_closed.load(std::memory_order_acquire)) {
                        try {
                            r->push(emit_stream_error_sse(
                                r->st->shape, r->initial_req_meta,
                                err_internal("internal error during omni tool loop"),
                                UsageOut{}, TimingsOut{}, opened_resp));
                        } catch (...) {}
                    }
                } catch (...) {
                    RAD_ERR("omni-tools: streaming worker unknown exception");
                    if (!r->st->ctrl->peer_closed.load(std::memory_order_acquire)) {
                        try {
                            r->push(emit_stream_error_sse(
                                r->st->shape, r->initial_req_meta,
                                err_internal("internal error during omni tool loop"),
                                UsageOut{}, TimingsOut{}, opened_resp));
                        } catch (...) {}
                    }
                }
            });
        }

        std::unique_lock<std::mutex> lk(runner->ch_mu);
        /* Bounded 250ms wait keeps SSE proxies alive and ensures httplib detects peer disconnect
         * within <= 250ms even while worker is blocked inside a 10-30s omni_lua execution! */
        const bool woke = runner->ch_cv.wait_for(lk, std::chrono::milliseconds(250), [&] {
            return !runner->chunks.empty() || runner->producer_done ||
                   runner->st->ctrl->peer_closed.load(std::memory_order_acquire);
        });
        if (!runner->chunks.empty() && !runner->st->ctrl->peer_closed.load(std::memory_order_acquire)) {
            chunk = std::move(runner->chunks.front());
            runner->chunks.pop_front();
            if (runner->buffered_bytes >= chunk.size()) runner->buffered_bytes -= chunk.size();
            else runner->buffered_bytes = 0;
            lk.unlock();
            runner->ch_cv.notify_all();
            return true;
        }
        if (!woke && !runner->producer_done &&
            !runner->st->ctrl->peer_closed.load(std::memory_order_acquire)) {
            chunk = ": omni-tool\n\n";
            return true;
        }
        lk.unlock();
        runner->finish_and_join();
        return false;
    };

    metrics_.observe_http(200);
    return res;
}

}  /* namespace server */
}  /* namespace rad */

#endif /* RAD_OMNI_ONLY */
