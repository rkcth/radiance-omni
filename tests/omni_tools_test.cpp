/* tests/omni_tools_test.cpp -- Comprehensive unit, adversarial & mock-scheduler E2E suite
 * for Radiance Omni v3.2.0 Native C++ In-Runtime `omni_5` Tool Loop.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 */
#ifdef RAD_OMNI_ONLY

#include "rad_test.h"
#include "server_fakes.h"

#include "config/omni_auto_defaults.h"
#include "config/omni_model_profiles.h"
#include "fleet/config.h"
#include "sample/multilingual_guard.h"
#include "server/omni_lua_pool.h"
#include "server/omni_tools.h"
#include "text/chat.h"

#include <coproc/kb_coproc.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::string test_cos_cli_path() {
#ifdef RAD_COS_EXEC_CLI
    return std::string(RAD_COS_EXEC_CLI);
#else
    return discover_cos_exec_cli();
#endif
}

std::shared_ptr<coproc::KbCoprocessor> make_test_kb() {
    auto kb = std::make_shared<coproc::KbCoprocessor>(coproc::KbConfig{});
    std::vector<coproc::KbDoc> docs;
    {
        coproc::KbDoc d;
        d.id = "vulkan:vkcreateinstance";
        d.title = "vkCreateInstance Reference";
        d.pack = "vulkan";
        d.domain = "graphics";
        d.body = "vkCreateInstance creates a new Vulkan instance and returns VK_SUCCESS (0).";
        d.links.push_back({ "vulkan:vkphysicaldevice", "see_also" });
        docs.push_back(std::move(d));
    }
    {
        coproc::KbDoc d;
        d.id = "vulkan:vkphysicaldevice";
        d.title = "VkPhysicalDevice Enumeration";
        d.pack = "vulkan";
        d.domain = "graphics";
        d.body = "vkEnumeratePhysicalDevices enumerates available Vulkan physical devices.";
        docs.push_back(std::move(d));
    }
    {
        coproc::KbDoc d;
        d.id = "rfc9110:status_codes";
        d.title = "HTTP Status Codes RFC 9110";
        d.pack = "http";
        d.domain = "network";
        d.body = "400 Bad Request, 429 Too Many Requests, 503 Service Unavailable.";
        docs.push_back(std::move(d));
    }
    kb->load_docs(std::move(docs));
    return kb;
}

std::shared_ptr<OmniToolRuntime> make_test_runtime(bool with_lua = true, int lua_workers = 2) {
    auto rt = std::make_shared<OmniToolRuntime>();
    OmniToolsConfig cfg;
    cfg.mode = with_lua ? OmniToolsMode::Omni5 : OmniToolsMode::Omni4NoLua;
    cfg.no_kb = true; /* we inject deterministic in-memory KB below */
    cfg.lua_workers = lua_workers;
    cfg.lua_timeout_ms = 5000;
    if (with_lua) cfg.cos_exec_cli_path = test_cos_cli_path();
    rt->init(cfg, 4, OmniToolsMode::Off, make_test_kb());
    rt->set_kb_for_test(make_test_kb());
    return rt;
}

#if defined(__linux__)
int count_open_fds() {
    DIR* dir = ::opendir("/proc/self/fd");
    if (!dir) return -1;
    int count = 0;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] >= '0' && ent->d_name[0] <= '9') ++count;
    }
    ::closedir(dir);
    return count;
}
#endif

/* Multi-call & <think> test parser for mock-scheduler E2E tests.
 * Syntax:
 *   Optional leading `<think>...</think>` -> `msg.reasoning`.
 *   Remaining body: if it contains `MCALL:` lines (`MCALL:<name>|<json>`), parses all calls;
 *   otherwise plain content! */
struct OmniMockReplyReader final : IReplyReader {
    void feed(std::string_view t, std::vector<ReplyDelta>* out) override {
        raw_.append(t);
        (void)out;
    }
    void finish(std::vector<ReplyDelta>* out) override {
        (void)out;
        msg_ = ParsedMessage{};
        std::string_view body(raw_);
        if (body.rfind("<think>", 0) == 0) {
            const size_t end = body.find("</think>");
            if (end != std::string_view::npos) {
                msg_.reasoning = std::string(body.substr(7, end - 7));
                body = body.substr(end + 8);
                while (!body.empty() && (body.front() == '\n' || body.front() == ' '))
                    body.remove_prefix(1);
            } else {
                msg_.reasoning = std::string(body.substr(7));
                body = {};
            }
        }
        size_t pos = 0;
        std::string content;
        while (pos < body.size()) {
            const size_t nl = body.find('\n', pos);
            const std::string_view line = (nl == std::string_view::npos)
                                              ? body.substr(pos)
                                              : body.substr(pos, nl - pos);
            if (line.rfind("MCALL:", 0) == 0) {
                const std::string_view rest = line.substr(6);
                const size_t bar = rest.find('|');
                if (bar != std::string_view::npos) {
                    ToolCall tc;
                    tc.id = random_id("call_");
                    tc.name = std::string(rest.substr(0, bar));
                    tc.arguments = std::string(rest.substr(bar + 1));
                    msg_.tool_calls.push_back(std::move(tc));
                }
            } else {
                if (!content.empty()) content.push_back('\n');
                content.append(line);
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
        msg_.content = std::move(content);
    }
    ParsedMessage message() const override { return msg_; }
    std::string content_with_open_call(std::string_view raw) const override { return std::string(raw); }

    std::string   raw_;
    ParsedMessage msg_;
};

struct OmniMockReplyParser final : IReplyParser {
    std::unique_ptr<IReplyReader> open() const override {
        return std::make_unique<OmniMockReplyReader>();
    }
};

struct OmniMockChatTemplate final : IChatTemplate {
    mutable std::vector<json> seen_messages;
    mutable std::vector<json> seen_tools;
    mutable std::vector<ChatRenderOptions> seen_opts;

    bool supports_tools() const override { return true; }
    bool supports_reasoning() const override { return true; }
    int apply(const json& messages, const json& tools, const ChatRenderOptions& opt,
              ChatRender* out, std::string*) const override {
        seen_messages.push_back(messages);
        seen_tools.push_back(tools);
        seen_opts.push_back(opt);
        std::string s;
        if (!tools.empty()) s += "[tools:" + std::to_string(tools.size()) + "]";
        for (const auto& m : messages) {
            s += "<" + str_or(m, "role") + ">";
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                s += "<think>" + m["reasoning_content"].get<std::string>() + "</think>";
            }
            if (m.contains("content") && m["content"].is_string()) {
                s += m["content"].get<std::string>();
            } else if (m.contains("content") && m["content"].is_array()) {
                for (const auto& p : m["content"]) {
                    if (p.is_object() && p.contains("text") && p["text"].is_string())
                        s += p["text"].get<std::string>();
                }
            }
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) s += tc.dump();
            }
            s += "</>";
        }
        s += "<assistant>";
        out->prompt = std::move(s);
        out->generation_prompt = "<assistant>";
        out->think_open = "<think>";
        out->think_close = "</think>";
        out->parser = std::make_shared<OmniMockReplyParser>();
        return RAD_OK;
    }
};

/* FakeTokenizer subclass that maps <think> and </think> to single special token IDs so
 * Anthropic `thinking.budget_tokens` mid-loop clamping runs end-to-end cleanly. */
struct OmniMockTokenizer final : FakeTokenizer {
    std::vector<int32_t> encode(const std::string& s, bool add_special,
                                bool parse_special) const override {
        if (parse_special) {
            if (s == "<think>") return { 1010 };
            if (s == "</think>") return { 1011 };
            if (s == "<tool_call>") return { 1012 };
        }
        return FakeTokenizer::encode(s, add_special, parse_special);
    }
    std::string token_bytes(int32_t id) const override {
        if (id == 1010) return "<think>";
        if (id == 1011) return "</think>";
        if (id == 1012) return "<tool_call>";
        return FakeTokenizer::token_bytes(id);
    }
    VocabInfo vocab_info() const override {
        VocabInfo i = FakeTokenizer::vocab_info();
        i.n_tokens = 1016;
        return i;
    }
};

/* Multi-turn scripted FakeScheduler for E2E native omni_5 testing. */
struct ScriptedScheduler final : IScheduler {
    std::mutex mu;
    std::vector<std::string> scripted_replies;
    std::vector<Finish>      scripted_finishes;
    std::vector<Request>     submitted_reqs;
    std::vector<uint64_t>    submitted_ids;
    std::vector<uint64_t>    reaped_ids;
    std::vector<uint64_t>    cancelled_ids;
    std::vector<std::string> reap_errors;
    std::atomic<uint64_t>    next_id{1};
    std::atomic<int>         delay_ms_per_token{0};
    std::atomic<bool>        block_until_cancel{false};
    std::vector<std::thread> workers;

    ~ScriptedScheduler() override { join_all(); }

    void join_all() {
        std::vector<std::thread> ws;
        {
            std::lock_guard<std::mutex> lk(mu);
            ws.swap(workers);
        }
        for (auto& t : ws) if (t.joinable()) t.join();
    }

    uint64_t submit(Request&& r) override {
        const uint64_t id = next_id.fetch_add(1);
        std::string reply;
        Finish fin = Finish::Stop;
        Sink* sink = static_cast<Sink*>(r.sink);
        const int32_t n_prompt = (int32_t)r.prompt.size();
        const int32_t max_tok = r.max_tokens;
        {
            std::lock_guard<std::mutex> lk(mu);
            const size_t idx = submitted_reqs.size();
            submitted_reqs.push_back(std::move(r));
            submitted_ids.push_back(id);
            if (idx < scripted_replies.size()) reply = scripted_replies[idx];
            if (idx < scripted_finishes.size()) fin = scripted_finishes[idx];
        }
        const bool block_cancel = block_until_cancel.load();
        const int dms = delay_ms_per_token.load();

        std::lock_guard<std::mutex> lk(mu);
        workers.emplace_back([sink, reply, fin, n_prompt, max_tok, block_cancel, dms]() {
            sink->set_prompt_stats(n_prompt, 0);
            sink->mark_admitted();
            if (block_cancel) {
                while (!sink->cancel_requested()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                sink->finish(Finish::Cancelled);
                return;
            }
            int pushed = 0;
            for (unsigned char c : reply) {
                if (sink->cancel_requested()) {
                    sink->finish(Finish::Cancelled);
                    return;
                }
                if (max_tok > 0 && pushed >= max_tok) {
                    sink->finish(Finish::Length);
                    return;
                }
                TokenLogprobs lp;
                lp.token = (int32_t)c;
                lp.logprob = -0.25f;
                sink->push((int32_t)c, &lp);
                ++pushed;
                if (dms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(dms));
            }
            sink->finish(fin);
        });
        return id;
    }

    void cancel(uint64_t id) override {
        std::lock_guard<std::mutex> lk(mu);
        cancelled_ids.push_back(id);
        for (size_t i = 0; i < submitted_ids.size(); ++i) {
            if (submitted_ids[i] == id) {
                static_cast<Sink*>(submitted_reqs[i].sink)->request_cancel();
                break;
            }
        }
    }

    void reap(uint64_t id) override {
        std::lock_guard<std::mutex> lk(mu);
        if (std::find(reaped_ids.begin(), reaped_ids.end(), id) != reaped_ids.end()) {
            reap_errors.push_back("double reap for id " + std::to_string(id));
        }
        reaped_ids.push_back(id);
    }

    rad::server::SchedMetrics metrics() const override { return rad::server::SchedMetrics{}; }

    void check_reaped() {
        std::lock_guard<std::mutex> lk(mu);
        CHECK(reap_errors.empty());
        CHECK_EQ(reaped_ids.size(), submitted_ids.size());
    }
};

}  /* namespace */

/* ================================================================== 1. Routing & Narrowing */

TEST(omni_routing_clash_fail_open_and_contract) {
    /* Generic bash tool mentioning "search" and "math" in description MUST ONLY yield omni_lua,
     * NEVER omni_kb_* or omni_math (fail-open capability yielding, AGENTS.md Rule #4)! */
    const json client_tools = json::array({
        json{
            { "type", "function" },
            { "function", {
                { "name", "bash" },
                { "description", "Run shell commands to inspect files, search logs, or check math." },
                { "parameters", { { "type", "object" }, { "properties", { { "cmd", { { "type", "string" } } } } } } }
            } }
        },
        json{
            { "type", "function" },
            { "function", {
                { "name", "OMNI_SYM" }, /* case-insensitive exact name clash -> client wins! */
                { "description", "Custom symbol tool" },
                { "parameters", { { "type", "object" } } }
            } }
        }
    });

    const OmniRouting rt = resolve_omni_tool_routing(
        client_tools, OmniToolsMode::Omni5, /*kb=*/true, /*lua=*/true);

    CHECK(rt.has_client_tools());
    CHECK(rt.active_omni_names.count("omni_kb_search") == 1);
    CHECK(rt.active_omni_names.count("omni_kb_get") == 1);
    CHECK(rt.active_omni_names.count("omni_math") == 1);
    CHECK(rt.active_omni_names.count("omni_lua") == 0); /* yielded to bash */
    CHECK(rt.active_omni_names.count("omni_sym") == 0); /* case-insensitive clash -> client wins */

    /* Contract MUST NOT be injected when client_tools is non-empty */
    json msgs_with_client = json::array({ json{ { "role", "user" }, { "content", "hi" } } });
    inject_omni_system_contract(msgs_with_client, rt);
    CHECK_EQ(msgs_with_client.size(), (size_t)1);

    /* Contract MUST merge into leading `system` OR `developer` (string & array) when client_tools empty */
    const OmniRouting rt_no_client = resolve_omni_tool_routing(
        json::array(), OmniToolsMode::Omni5, true, true);
    CHECK_EQ(rt_no_client.active_omni_order.size(), (size_t)5);

    json msgs_dev = json::array({
        json{ { "role", "developer" }, { "content", "Be concise." } },
        json{ { "role", "user" }, { "content", "hi" } }
    });
    inject_omni_system_contract(msgs_dev, rt_no_client);
    CHECK_EQ(msgs_dev.size(), (size_t)2);
    CHECK_EQ(str_or(msgs_dev[0], "role"), std::string("developer"));
    CHECK(str_or(msgs_dev[0], "content").find("Tool & response guidelines:") != std::string::npos);

    json msgs_sys_arr = json::array({
        json{ { "role", "system" }, { "content", json::array({ json{ { "type", "text" }, { "text", "Base." } } }) } },
        json{ { "role", "user" }, { "content", "hi" } }
    });
    inject_omni_system_contract(msgs_sys_arr, rt_no_client);
    CHECK_EQ(msgs_sys_arr[0]["content"].size(), (size_t)2);
    CHECK(str_or(msgs_sys_arr[0]["content"][1], "text").find("Tool & response guidelines:") != std::string::npos);
}

TEST(omni_header_narrowing_and_400_escalation) {
    OmniToolsMode out = OmniToolsMode::Off;
    ApiError err;

    /* Valid narrowing */
    CHECK_OK(resolve_omni_header_mode(OmniToolsMode::Omni5, "omni_4_nolua", &out, &err));
    CHECK(out == OmniToolsMode::Omni4NoLua);
    CHECK_OK(resolve_omni_header_mode(OmniToolsMode::Omni5, "off", &out, &err));
    CHECK(out == OmniToolsMode::Off);
    CHECK_OK(resolve_omni_header_mode(OmniToolsMode::Omni4NoLua, "off", &out, &err));
    CHECK(out == OmniToolsMode::Off);

    /* Escalation MUST return HTTP 400 deterministically */
    CHECK(resolve_omni_header_mode(OmniToolsMode::Off, "omni_5", &out, &err) < 0);
    CHECK_EQ(err.status, 400);
    CHECK(resolve_omni_header_mode(OmniToolsMode::Omni4NoLua, "omni_5", &out, &err) < 0);
    CHECK_EQ(err.status, 400);
    CHECK(resolve_omni_header_mode(OmniToolsMode::Omni5, "bogus", &out, &err) < 0);
    CHECK_EQ(err.status, 400);
}

TEST(omni_bypass_gate_and_forced_tool_choice) {
    OmniMockChatTemplate tmpl;
    const json client_tools = json::array({
        json{ { "type", "function" }, { "function", { { "name", "write_file" }, { "parameters", { { "type", "object" } } } } } }
    });
    const OmniRouting rt = resolve_omni_tool_routing(client_tools, OmniToolsMode::Omni5, true, true);

    OmniBypassDecision dec;
    ApiError err;

    /* Standard request -> engages loop */
    CHECK_OK(evaluate_omni_bypass(json{ { "messages", json::array() } }, false, false, rt, &tmpl, &dec, &err));
    CHECK(!dec.bypass);

    /* n > 1 -> bypass */
    CHECK_OK(evaluate_omni_bypass(json{ { "n", 2 } }, false, false, rt, &tmpl, &dec, &err));
    CHECK(dec.bypass);

    /* response_format json_object / json_schema -> bypass; text -> engage */
    CHECK_OK(evaluate_omni_bypass(json{ { "response_format", { { "type", "json_object" } } } }, false, false, rt, &tmpl, &dec, &err));
    CHECK(dec.bypass);
    CHECK_OK(evaluate_omni_bypass(json{ { "response_format", { { "type", "text" } } } }, false, false, rt, &tmpl, &dec, &err));
    CHECK(!dec.bypass);

    /* guided_* -> bypass */
    CHECK_OK(evaluate_omni_bypass(json{ { "guided_regex", "[0-9]+" } }, false, false, rt, &tmpl, &dec, &err));
    CHECK(dec.bypass);

    /* Non-function Responses built-in tools -> bypass */
    CHECK_OK(evaluate_omni_bypass(json::object(), /*has_non_fn=*/true, false, rt, &tmpl, &dec, &err));
    CHECK(dec.bypass);

    /* Active multi-sample TTC -> bypass */
    CHECK_OK(evaluate_omni_bypass(json::object(), false, /*ttc_active=*/true, rt, &tmpl, &dec, &err));
    CHECK(dec.bypass);

    /* Forced tool_choice: client-owned bypasses, active omni_* engages, unknown -> 400! */
    CHECK_OK(evaluate_omni_bypass(
        json{ { "tool_choice", { { "type", "function" }, { "function", { { "name", "write_file" } } } } } },
        false, false, rt, &tmpl, &dec, &err));
    CHECK(dec.bypass);

    /* Responses flat forced omni_* tool */
    CHECK_OK(evaluate_omni_bypass(
        json{ { "tool_choice", { { "type", "function" }, { "name", "omni_math" } } } },
        false, false, rt, &tmpl, &dec, &err));
    CHECK(!dec.bypass);
    CHECK_EQ(dec.forced_omni_tool, std::string("omni_math"));

    /* Anthropic forced unknown/disabled tool -> HTTP 400 */
    CHECK(evaluate_omni_bypass(
        json{ { "tool_choice", { { "type", "tool" }, { "name", "nonexistent_tool" } } } },
        false, false, rt, &tmpl, &dec, &err) < 0);
    CHECK_EQ(err.status, 400);
}

/* ================================================================== 2. Protocol-Tail & Guard 2 */

TEST(omni_protocol_scanner_all_5_templates_in_tool_block_and_on_perf) {
    bool changed = false;
    std::string tail;

    /* 1. Qwen <tool_call> & <function= */
    CHECK_EQ(strip_unclosed_tool_protocol_tail("Hello\n<tool_call>\n{\"name\":\"omni_math\"", &changed, &tail),
             std::string("Hello"));
    CHECK(changed);
    CHECK(stripped_tail_is_omni_tool(tail));

    CHECK_EQ(strip_unclosed_tool_protocol_tail("Result:<function=omni_lua>print(1)", &changed, &tail),
             std::string("Result:"));
    CHECK(changed);

    /* 2. NemoChonk [TOOL_CALLS] */
    CHECK_EQ(strip_unclosed_tool_protocol_tail("Draft [TOOL_CALLS][{\"name\":\"omni_kb_search\"", &changed, &tail),
             std::string("Draft"));
    CHECK(changed);

    /* 3. Gemma 4 <|tool_call> */
    CHECK_EQ(strip_unclosed_tool_protocol_tail("Answer <|tool_call>call:omni_sym{expr:\"x+1\"", &changed, &tail),
             std::string("Answer"));
    CHECK(changed);

    /* 4. Harmony to=functions.* */
    CHECK_EQ(strip_unclosed_tool_protocol_tail("Text <|channel|>commentary to=functions.omni_math json", &changed, &tail),
             std::string("Text"));
    CHECK(changed);

    /* 5. Muse 1.5 <atem:function_calls> containing triple-backtick code fences (IN_TOOL_BLOCK!) */
    const std::string muse_trunc =
        "Here is the answer.\n<atem:function_calls>\n<atem:invoke name=\"omni_lua\">\n"
        "<atem:parameter name=\"code\">\n```lua\nprint(1)\n```\n";
    CHECK_EQ(strip_unclosed_tool_protocol_tail(muse_trunc, &changed, &tail),
             std::string("Here is the answer."));
    CHECK(changed);
    CHECK(stripped_tail_is_omni_tool(tail));

    /* Muse to=commentary<|message|> */
    CHECK_EQ(strip_unclosed_tool_protocol_tail("Done.\nto=commentary<|message|><atem:invoke name=\"x\"", &changed, &tail),
             std::string("Done."));
    CHECK(changed);

    /* Tool tags INSIDE a markdown code fence MUST NOT be stripped! */
    const std::string md_example = "Example:\n```xml\n<tool_call>\nfoo\n```\nDone.";
    CHECK_EQ(strip_unclosed_tool_protocol_tail(md_example, &changed, &tail), md_example);
    CHECK(!changed);

    /* Mandatory sanitize_final_choice scrubs Finish::Stop dangling tail & disarmed blocks */
    OmniLoopState st;
    st.synthesis_force_no_tools = true;
    ChoiceOut c;
    c.finish = Finish::Stop;
    c.msg.content = "Clean text.\n<tool_call>{\"name\":\"omni_math\"}</tool_call>\n<atem:invoke name=\"omni_lua\"";
    c.msg.tool_calls.push_back({ "call_1", "omni_math", "{}" });
    sanitize_final_choice(st, &c, /*yielding_caller_tools=*/false);
    CHECK_EQ(c.msg.content, std::string("Clean text."));
    CHECK(c.msg.tool_calls.empty());
    CHECK(c.finish == Finish::Stop);

    /* Guard 2 MguardFenceState suspends inside Muse <atem:function_calls> & <atem:invoke */
    MguardFenceState fs;
    fs.feed_text("Prose before ", true, true);
    CHECK(!fs.suspended());
    fs.feed_text("<atem:function_calls><atem:invoke name=\"omni_lua\">", true, true);
    CHECK(fs.suspended());
    CHECK(fs.in_tool_xml);
    fs.feed_text("code inside</atem:function_calls>", true, true);
    CHECK(!fs.suspended());
    fs.feed_text("<atem:invoke name=\"omni_math\">1+1</atem:invoke>", true, true);
    CHECK(!fs.suspended());

    /* Strict O(N) adversarial 1 MiB test */
    std::string big(1024 * 1024, 'a');
    for (size_t i = 0; i + 20 < big.size(); i += 128) {
        big.replace(i, 6, "<atem:");
    }
    big += "<tool_call>unclosed";
    const auto t0 = std::chrono::steady_clock::now();
    const std::string res_big = strip_unclosed_tool_protocol_tail(big, &changed);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
    CHECK(changed);
    CHECK_EQ(res_big.size(), (size_t)(1024 * 1024));
    CHECK(ms < 100); /* < 5 ms in Release; generous < 100 ms under ASan */
}

/* ================================================================== 3. Coproc & Lua Pool Breakers */

TEST(omni_coproc_concurrent_kb_math_sym_and_ergonomics) {
    auto rt = make_test_runtime(/*with_lua=*/false);

    /* Single KB get + forgiving `<pack> | <id>` + LINKS + batch + DID_YOU_MEAN */
    {
        auto r = rt->execute("omni_kb_search", R"({"query":"vkCreateInstance","limit":3})");
        CHECK(r.ok);
        CHECK(r.text.find("doc_id=\"vulkan:vkcreateinstance\"") != std::string::npos);

        auto g1 = rt->execute("omni_kb_get", R"({"doc_id":"vulkan | vulkan:vkcreateinstance"})");
        CHECK(g1.ok);
        CHECK(g1.text.find("VK_SUCCESS") != std::string::npos);
        CHECK(g1.text.find("LINKS:") != std::string::npos);
        CHECK(g1.text.find("vulkan:vkphysicaldevice") != std::string::npos);

        auto gbatch = rt->execute("omni_kb_get", R"({"doc_ids":["vulkan:vkcreateinstance","rfc9110:status_codes"]})");
        CHECK(gbatch.ok);
        CHECK(gbatch.text.find("VK_SUCCESS") != std::string::npos);
        CHECK(gbatch.text.find("429 Too Many Requests") != std::string::npos);

        auto gmiss = rt->execute("omni_kb_get", R"({"doc_id":"vulkan:vkcreateinstanc_typo"})");
        CHECK(gmiss.ok);
        CHECK_EQ(gmiss.status, std::string("EMPTY"));
        CHECK(gmiss.text.find("DID_YOU_MEAN:") != std::string::npos);
    }

    /* c=16 concurrent threads hammering KB, Math, Sym */
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 16; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < 10; ++i) {
                auto m = rt->execute("omni_math", R"({"expr":"2^20 + 7"})");
                if (!m.ok || m.text.find("1048583") == std::string::npos) failures.fetch_add(1);
                auto s = rt->execute("omni_sym", R"JSON({"expr":"diff(x^3 + 2*x, x)"})JSON");
                if (!s.ok || (s.text.find("3*x^(2)+2") == std::string::npos &&
                              s.text.find("3*x^2 + 2") == std::string::npos))
                    failures.fetch_add(1);
                auto k = rt->execute("omni_kb_search", R"({"query":"Vulkan instance"})");
                if (!k.ok || k.text.find("vkcreateinstance") == std::string::npos) failures.fetch_add(1);
                (void)t;
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK_EQ(failures.load(), 0);
}

TEST(omni_lua_pool_isolation_poisoning_hostile_fd_env_and_leak_checks) {
    const std::string cli_path = test_cos_cli_path();
    REQUIRE(!cli_path.empty());

    /* Basic REPL expression auto-eval, io.write, bit32, tohex/fromhex, table pretty-print */
    {
        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = cli_path;
        cfg.max_workers = 2;
        cfg.timeout_ms = 3000;
        OmniLuaPool pool(cfg);

        auto r1 = pool.execute("6 * 7");
        CHECK(r1.ok);
        CHECK(r1.text.find("42") != std::string::npos);

        auto r2 = pool.execute("io.write('a'); io.write('b\\n'); print({1,2,3}); print(bit32.bxor(0xff, 0x0f))");
        CHECK(r2.ok);
        CHECK(r2.text.find("ab") != std::string::npos);
        CHECK(r2.text.find("{1, 2, 3}") != std::string::npos);
        CHECK(r2.text.find("240") != std::string::npos);

        /* Binary NUL / invalid UTF-8 output -> hex_preview & sanitized */
        auto rbin = pool.execute("print(string.char(0x00, 0xff, 0xfe, 0x41))");
        CHECK(rbin.ok);
        CHECK(rbin.binary_sanitized);
        CHECK(rbin.text.find("[hex_preview=") != std::string::npos);

        /* Blocked os.execute / io.open -> sandbox hint & adjusted line number */
        auto rsand = pool.execute("os.execute('echo hi')");
        CHECK(rsand.text.find("sandbox hint") != std::string::npos);
        CHECK(rsand.text.find("lua:1:") != std::string::npos);

        /* Cross-request Lua poisoning test (Blueprint §8.3) */
        auto rpoison = pool.execute("_G.leaked_secret = 12345; string.sub = nil; local mt = getmetatable(''); if mt then mt.__index = nil end; print('poisoned')");
        CHECK(rpoison.ok);
        auto rclean = pool.execute("assert(_G.leaked_secret == nil); assert(string.sub('hello', 1, 2) == 'he'); print('pristine')");
        CHECK(rclean.ok);
        CHECK(rclean.text.find("pristine") != std::string::npos);

        /* Hostile infinite loop & memory bomb -> cleanly caught, pool stays healthy! */
        auto rinf = pool.execute("while true do end", nullptr, -1, 1000);
        CHECK(!rinf.ok);
        auto room = pool.execute("local t = {}; for i = 1, 1000000 do t[i] = string.rep('x', 4096) end", nullptr, -1, 1500);
        CHECK(!room.ok);

        /* Pathological C backtracking hang in string.find -> killed by OS timeout! */
        auto rback = pool.execute("return string.find(('a'):rep(40), ('a?'):rep(40) .. 'b')", nullptr, -1, 400);
        CHECK(!rback.ok);
        CHECK_EQ(rback.code, std::string("TIMEOUT"));
        CHECK(rback.transient_error);

        /* Pool recovers immediately after timeout/kill */
        auto rafter = pool.execute("return 99 + 1");
        CHECK(rafter.ok);
        CHECK(rafter.text.find("100") != std::string::npos);

#if defined(__linux__)
        /* External kill -9 mid-idle -> EofBeforeWrite auto-respawns cleanly! */
        const int64_t pid0 = pool.worker_pid_for_test(0);
        if (pid0 > 0) {
            ::kill((pid_t)pid0, SIGKILL);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            auto rrec = pool.execute("return 55 + 5");
            CHECK(rrec.ok);
            CHECK(rrec.text.find("60") != std::string::npos);
        }
#endif
        pool.shutdown();
    }

#if defined(__linux__)
    /* Inherited FD closure & scrubbed environ verification via /proc/<pid> on live sandbox worker! */
    {
        ::setenv("RADIANCE_API_KEY", "sk-super-secret-do-not-leak", 1);
        int extra_pipe[2] = { -1, -1 };
        REQUIRE(::pipe(extra_pipe) == 0); /* deliberately WITHOUT O_CLOEXEC to verify close_range! */

        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = cli_path;
        cfg.max_workers = 1;
        cfg.timeout_ms = 5000;
        OmniLuaPool pool(cfg);

        auto r = pool.execute("return 1 + 1");
        CHECK(r.ok);
        const int64_t cpid = pool.worker_pid_for_test(0);
        REQUIRE(cpid > 0);

        /* Verify child /proc/<pid>/fd contains ONLY 0, 1, 2 */
        const std::string fd_dir = "/proc/" + std::to_string(cpid) + "/fd";
        DIR* dir = ::opendir(fd_dir.c_str());
        REQUIRE(dir != nullptr);
        std::set<int> child_fds;
        while (struct dirent* ent = ::readdir(dir)) {
            if (ent->d_name[0] >= '0' && ent->d_name[0] <= '9') {
                child_fds.insert(std::atoi(ent->d_name));
            }
        }
        ::closedir(dir);
        CHECK(child_fds == std::set<int>({ 0, 1, 2 }));

        /* Verify child /proc/<pid>/environ contains ONLY LC_ALL=C and ZERO RADIANCE_API_KEY.
         * Note: inside root Docker containers without CAP_SYS_PTRACE, cos_exec_cli drops UID 0 ->
         * nobody (clearing dumpable), making /proc/<pid>/environ EACCES; non-root always reads it. */
        std::ifstream envf("/proc/" + std::to_string(cpid) + "/environ", std::ios::binary);
        if (envf.is_open()) {
            std::string env_bytes((std::istreambuf_iterator<char>(envf)), std::istreambuf_iterator<char>());
            CHECK(env_bytes.find("LC_ALL=C") != std::string::npos);
            CHECK(env_bytes.find("RADIANCE_API_KEY") == std::string::npos);
            CHECK(env_bytes.find("sk-super-secret") == std::string::npos);
        } else {
            CHECK_EQ(::geteuid(), (uid_t)0);
        }

        ::close(extra_pipe[0]);
        ::close(extra_pipe[1]);
        ::unsetenv("RADIANCE_API_KEY");
        pool.shutdown();
    }

    /* >256 KiB unterminated wire-flood breaker test (using a tiny /bin/sh helper script) */
    {
        const std::string flood_script = radtest::tmpdir() + "/omni_flood_worker.sh";
        {
            std::ofstream ofs(flood_script);
            ofs << "#!/bin/sh\n"
                << "read line\n"
                << "head -c 300000 /dev/zero | tr '\\0' 'A'\n"
                << "sleep 5\n";
        }
        ::chmod(flood_script.c_str(), 0755);

        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = flood_script;
        cfg.max_workers = 1;
        cfg.timeout_ms = 2000;
        cfg.extra_args_override = { "ignored" };
        OmniLuaPool pool(cfg);
        auto r = pool.execute_raw_lua("print(1)");
        CHECK(!r.ok);
        CHECK_EQ(r.code, std::string("LIMIT_EXCEEDED"));
        pool.shutdown();
        std::filesystem::remove(flood_script);
    }

    /* 50-cycle FD & zombie leak check */
    {
        const int fds_before = count_open_fds();
        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = cli_path;
        cfg.max_workers = 1;
        cfg.timeout_ms = 2000;
        OmniLuaPool pool(cfg);
        for (int i = 0; i < 50; ++i) {
            if (i % 5 == 0) {
                /* Force timeout/kill/respawn cycle */
                auto r = pool.execute("return string.find(('a'):rep(40), ('a?'):rep(40)..'b')", nullptr, -1, 150);
                CHECK(!r.ok);
            } else {
                auto r = pool.execute("return " + std::to_string(i));
                CHECK(r.ok);
            }
        }
        pool.shutdown();
        const int fds_after = count_open_fds();
        CHECK_EQ(fds_after, fds_before);
        int wst = 0;
        CHECK(::waitpid(-1, &wst, WNOHANG) <= 0); /* 0 zombies */
    }
#endif
}

/* ================================================================== 4. Mock-Scheduler E2E */

TEST(omni_e2e_openai_anthropic_responses_blocking_and_streaming) {
    auto rt = make_test_runtime(/*with_lua=*/true, /*lua_workers=*/2);

    /* Helper to run one scripted 2-round tool loop across OpenAI / Anthropic / Responses */
    auto run_api = [&](const char* path, const std::string& body, bool stream,
                       std::string* out_body, HttpResponse* out_res = nullptr) {
        ScriptedScheduler sched;
        OmniMockTokenizer tok;
        OmniMockChatTemplate tmpl;
        FakeGrammar gram;
        sched.scripted_replies = {
            "<think>compute 2^10</think>\nMCALL:omni_math|{\"expr\":\"2^10\"}",
            "<think>done</think>\nThe answer is 1024."
        };

        Deps d;
        d.sched = &sched;
        d.tok = &tok;
        d.chat = &tmpl;
        d.grammar = &gram;
        d.omni_tools = rt;
        ServerOptions o;
        o.model_id = "test-model";
        o.default_max_tokens = 256;
        o.max_seqs = 4;
        o.max_ctx = 8192;
        o.supports_logprobs = true;

        Server srv(d, o);
        HttpResponse res = srv.router().call("POST", path, body);
        CHECK_EQ(res.status, 200);
        if (stream) {
            *out_body = drain(res);
        } else {
            *out_body = res.body;
        }
        if (out_res) *out_res = std::move(res);
        CHECK_EQ(srv.in_flight(), (int64_t)0);
        sched.join_all();
        sched.check_reaped();
        /* Verify round 2 received tool result "1024" and pinned Round-0 CAST turn_ctx! */
        REQUIRE_EQ(sched.submitted_reqs.size(), (size_t)2);
        CHECK_EQ(sched.submitted_reqs[0].cast_turn_ctx, sched.submitted_reqs[1].cast_turn_ctx);
        CHECK_EQ(sched.submitted_reqs[0].cast_last_user_hash, sched.submitted_reqs[1].cast_last_user_hash);
    };

    /* 1. OpenAI blocking + final-round prompt_tokens vs X-Omni-Cum-Prompt-Tokens */
    {
        std::string body;
        HttpResponse res;
        run_api("/v1/chat/completions",
                R"({"model":"test-model","messages":[{"role":"user","content":"What is 2^10?"}],"max_completion_tokens":128,"max_tokens":16})",
                false, &body, &res);
        const json j = json::parse(body);
        CHECK_EQ(str_or(j["choices"][0]["message"], "content"), std::string("The answer is 1024."));
        CHECK_EQ(str_or(j["choices"][0], "finish_reason"), std::string("stop"));
        /* Standard usage.prompt_tokens MUST be final-round occupancy (NOT 2x summed!) */
        int64_t cum_hdr = 0;
        for (const auto& [k, v] : res.headers) {
            if (k == "X-Omni-Cum-Prompt-Tokens") cum_hdr = std::atoll(v.c_str());
        }
        CHECK(cum_hdr > j["usage"]["prompt_tokens"].get<int64_t>());
    }

    /* 2. OpenAI streaming with include_usage & logprobs */
    {
        std::string sse;
        run_api("/v1/chat/completions",
                R"({"model":"test-model","messages":[{"role":"user","content":"What is 2^10?"}],"stream":true,"stream_options":{"include_usage":true},"logprobs":true})",
                true, &sse);
        CHECK(sse.find("The answer is 1024.") != std::string::npos);
        CHECK(sse.find("\"usage\"") != std::string::npos);
        CHECK(sse.find("\"logprobs\"") != std::string::npos);
        CHECK(sse.find("data: [DONE]") != std::string::npos);
    }

    /* 3. Anthropic /v1/messages blocking + thinking.budget_tokens clamp + streaming monotonic blocks */
    {
        std::string body;
        run_api("/v1/messages",
                R"({"model":"test-model","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":900},"messages":[{"role":"user","content":"What is 2^10?"}]})",
                false, &body);
        const json j = json::parse(body);
        CHECK_EQ(str_or(j, "stop_reason"), std::string("end_turn"));
        CHECK(body.find("The answer is 1024.") != std::string::npos);

        std::string sse;
        run_api("/v1/messages",
                R"({"model":"test-model","max_tokens":1024,"stream":true,"messages":[{"role":"user","content":"What is 2^10?"}]})",
                true, &sse);
        CHECK(sse.find("event: message_start") != std::string::npos);
        CHECK(sse.find("\"index\":0,\"content_block\":{\"type\":\"thinking\"") != std::string::npos);
        CHECK(sse.find("\"index\":1,\"content_block\":{\"type\":\"text\"") != std::string::npos);
        CHECK(sse.find("event: message_stop") != std::string::npos);
    }

    /* 4. Responses /v1/responses blocking + streaming */
    {
        std::string body;
        run_api("/v1/responses",
                R"({"model":"test-model","input":"What is 2^10?"})",
                false, &body);
        const json j = json::parse(body);
        CHECK_EQ(str_or(j, "status"), std::string("completed"));
        CHECK(body.find("The answer is 1024.") != std::string::npos);

        std::string sse;
        run_api("/v1/responses",
                R"({"model":"test-model","input":"What is 2^10?","stream":true})",
                true, &sse);
        CHECK(sse.find("event: response.created") != std::string::npos);
        CHECK(sse.find("event: response.in_progress") != std::string::npos);
        CHECK(sse.find("event: response.completed") != std::string::npos);
    }
}

TEST(omni_e2e_dynamic_pump_guard_unset_max_tokens_and_mixed_yield) {
    auto rt = make_test_runtime(/*with_lua=*/false);

    /* 1. Large Round-0 client Write tool call (6000 tokens under max_tokens=8192) MUST NOT truncate! */
    {
        ScriptedScheduler sched;
        FakeTokenizer tok;
        OmniMockChatTemplate tmpl;
        FakeGrammar gram;
        std::string big_payload(5950, 'x');
        sched.scripted_replies = {
            "MCALL:write_file|{\"content\":\"" + big_payload + "\"}"
        };

        Deps d;
        d.sched = &sched; d.tok = &tok; d.chat = &tmpl; d.grammar = &gram; d.omni_tools = rt;
        ServerOptions o;
        o.model_id = "test-model"; o.max_seqs = 4; o.max_ctx = 16384;
        Server srv(d, o);

        const std::string req_body = R"({
            "model":"test-model",
            "max_tokens":8192,
            "tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object"}}}],
            "messages":[{"role":"user","content":"Write a big file."}]
        })";
        HttpResponse res = srv.router().call("POST", "/v1/chat/completions", req_body);
        CHECK_EQ(res.status, 200);
        const json j = json::parse(res.body);
        CHECK_EQ(str_or(j["choices"][0], "finish_reason"), std::string("tool_calls"));
        CHECK_EQ(str_or(j["choices"][0]["message"]["tool_calls"][0]["function"], "name"), std::string("write_file"));
        CHECK(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>().size() > 5900);
        sched.join_all();
        sched.check_reaped();
    }

    /* 2. Mixed caller_call + omni_call yields ONLY caller_call and ONLY yielding round's reasoning */
    {
        ScriptedScheduler sched;
        FakeTokenizer tok;
        OmniMockChatTemplate tmpl;
        FakeGrammar gram;
        sched.scripted_replies = {
            "<think>round0_thought</think>\nMCALL:omni_math|{\"expr\":\"3+4\"}",
            "<think>round1_yield_thought</think>\nMCALL:omni_math|{\"expr\":\"1+1\"}\nMCALL:edit_file|{\"path\":\"a.cpp\"}"
        };

        Deps d;
        d.sched = &sched; d.tok = &tok; d.chat = &tmpl; d.grammar = &gram; d.omni_tools = rt;
        ServerOptions o;
        o.model_id = "test-model"; o.max_seqs = 4; o.max_ctx = 8192;
        Server srv(d, o);

        /* Notice: max_tokens omitted (std::nullopt!) -> works cleanly across multiple rounds! */
        const std::string req_body = R"({
            "model":"test-model",
            "tools":[{"type":"function","function":{"name":"edit_file","parameters":{"type":"object"}}}],
            "messages":[{"role":"user","content":"Check math then edit a.cpp"}]
        })";
        HttpResponse res = srv.router().call("POST", "/v1/chat/completions", req_body);
        CHECK_EQ(res.status, 200);
        const json j = json::parse(res.body);
        CHECK_EQ(str_or(j["choices"][0], "finish_reason"), std::string("tool_calls"));
        REQUIRE_EQ(j["choices"][0]["message"]["tool_calls"].size(), (size_t)1);
        CHECK_EQ(str_or(j["choices"][0]["message"]["tool_calls"][0]["function"], "name"), std::string("edit_file"));
        CHECK_EQ(str_or(j["choices"][0]["message"], "reasoning_content"), std::string("round1_yield_thought"));
        sched.join_all();
        sched.check_reaped();
    }
}

TEST(omni_e2e_prestream_errors_media_scrub_stage4_and_disconnect_stress) {
    auto rt = make_test_runtime(/*with_lua=*/true, /*lua_workers=*/2);

    /* 1. Pre-stream 400 (X-Omni-Tools escalation) even when stream: true! */
    {
        ScriptedScheduler sched;
        FakeTokenizer tok;
        OmniMockChatTemplate tmpl;
        Deps d;
        d.sched = &sched; d.tok = &tok; d.chat = &tmpl;
        /* Server mode OFF -> X-Omni-Tools: omni_5 MUST return HTTP 400, NOT 200 SSE! */
        ServerOptions o;
        o.model_id = "test-model"; o.max_seqs = 4; o.max_ctx = 8192;
        Server srv(d, o);

        HttpRequest q;
        q.method = "POST";
        q.path = "/v1/chat/completions";
        q.headers["X-Omni-Tools"] = "omni_5";
        q.body = R"({"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]})";
        HttpResponse res = srv.router().dispatch(std::move(q));
        CHECK_EQ(res.status, 400);
        CHECK(!res.streaming());
        CHECK_EQ(srv.in_flight(), (int64_t)0);
    }

    /* 2. RAD_MEDIA_MARKER scrubbed from tool output so media_cache count stays invariant across rounds */
    {
        CHECK_EQ(scrub_media_marker(std::string("prefix ") + RAD_MEDIA_MARKER + " suffix"),
                 std::string("prefix [media_marker] suffix"));
        json msgs = json::array({
            json{ { "role", "user" }, { "content", json::array({
                json{ { "type", "media_marker" }, { "text", RAD_MEDIA_MARKER } },
                json{ { "type", "text" }, { "text", "describe" } }
            }) } }
        });
        CHECK_EQ(count_media_markers_in_messages(msgs), (size_t)1);
    }

    /* 3. Responses response.incomplete on Finish::Length */
    {
        OaiRequest r;
        r.id = "resp_test";
        r.model = "test-model";
        r.shape = ApiShape::Responses;
        ChoiceOut c;
        c.finish = Finish::Length;
        c.msg.content = "partial answer";
        UsageOut u; u.prompt = 10; u.completion = 5;
        const std::string sse = emit_parsed_choice_sse(ApiShape::Responses, r, c, u, TimingsOut{}, false, false);
        CHECK(sse.find("event: response.incomplete") != std::string::npos);
        CHECK(sse.find("\"reason\":\"max_output_tokens\"") != std::string::npos);
    }

    /* 4. Concurrent on_close disconnect stress mid-generation AND mid-omni_lua slow call! */
    {
        ScriptedScheduler sched;
        sched.block_until_cancel = true;
        FakeTokenizer tok;
        OmniMockChatTemplate tmpl;
        Deps d;
        d.sched = &sched; d.tok = &tok; d.chat = &tmpl; d.omni_tools = rt;
        ServerOptions o;
        o.model_id = "test-model"; o.max_seqs = 4; o.max_ctx = 8192;
        Server srv(d, o);

        HttpResponse res = srv.router().call(
            "POST", "/v1/chat/completions",
            R"({"model":"test-model","stream":true,"messages":[{"role":"user","content":"hang"}]})");
        CHECK_EQ(res.status, 200);
        REQUIRE(res.streaming());

        std::thread killer([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            if (res.on_close) res.on_close(false);
        });
        std::string chunk;
        while (res.next(chunk)) {}
        killer.join();

        CHECK_EQ(srv.in_flight(), (int64_t)0);
        sched.join_all();
        srv.retire();
        sched.check_reaped();
    }

    /* 5. Server /server_info and capabilities expose omni_tools block */
    {
        ScriptedScheduler sched;
        FakeTokenizer tok;
        OmniMockChatTemplate tmpl;
        Deps d;
        d.sched = &sched; d.tok = &tok; d.chat = &tmpl; d.omni_tools = rt;
        ServerOptions o;
        o.model_id = "test-model"; o.max_seqs = 4; o.max_ctx = 8192;
        Server srv(d, o);
        HttpResponse info = srv.router().call("GET", "/server_info");
        CHECK_EQ(info.status, 200);
        const json j = json::parse(info.body);
        CHECK_EQ(str_or(j["omni_tools"], "mode"), std::string("omni_5"));
        CHECK_EQ(j["omni_tools"]["kb_docs"].get<int64_t>(), (int64_t)3);
        CHECK_EQ(j["capabilities"]["omni_tools"]["mode"].get<std::string>(), std::string("omni_5"));
    }
}

TEST(omni_jinja_recovery_templates_and_model_profiles) {
    /* Verify ModelDefaultProfile::omni_tools_default policy: qwen4 -> omni_5, others -> off */
    const auto* p_qwen4 = rad::omni::match_model_profile("qwen4exp", "Qwen4-35B-A3B", 8);
    REQUIRE(p_qwen4 != nullptr);
    CHECK_EQ(p_qwen4->omni_tools_default, std::string("omni_5"));

    const auto* p_muse = rad::omni::match_model_profile("museglimmer", "Muse-Glimmer-1.5");
    if (p_muse) CHECK_EQ(p_muse->omni_tools_default, std::string("off"));

    const auto* p_gemma = rad::omni::match_model_profile("gemma4", "Gemma-4-31B-it");
    REQUIRE(p_gemma != nullptr);
    CHECK_EQ(p_gemma->omni_tools_default, std::string("off"));

    /* RC2 QA Finding #1: --omni-tools defaults to 'auto' whenever --omni-defaults is active,
     * activating omni_5 out-of-the-box on qwen4-35b-a3b with zero flags while other profiles stay
     * off, and --omni-tools off / --no-omni-defaults / --deterministic cleanly opt out! */
    {
        auto empty_env = [](const char*) -> const char* { return nullptr; };
        auto parse_cfg = [](std::initializer_list<const char*> flags, rad::Config* c) {
            std::vector<const char*> av = { "radiance", "--model", "/tmp/test.rad" };
            for (const char* f : flags) av.push_back(f);
            return rad::config_parse((int)av.size(), const_cast<char**>(av.data()), c);
        };
        rad::omni::AutoPolicyContext q4{};
        q4.gpu_arch       = "gfx1201";
        q4.device_backend = "aql";
        q4.model_arch     = "qwen4exp";
        q4.model_head_dim = 256;
        q4.model_gqa      = 8;

        rad::Config c_def;
        REQUIRE_EQ(parse_cfg({}, &c_def), RAD_OK);
        rad::omni::ResolvedDefaults rd_def;
        rad::omni::resolve_auto_defaults(q4, &c_def, &rd_def, empty_env);
        CHECK_EQ(c_def.omni_tools_mode, std::string("auto"));
        REQUIRE(rd_def.find("omni-tools") != nullptr);
        CHECK_EQ(rd_def.find("omni-tools")->value, std::string("omni_5"));
        CHECK_EQ(rd_def.find("omni-tools")->source, rad::omni::DefaultSource::AutoModel);

        /* Non-tool profile (e.g. gemma4) still defaults to auto -> off. */
        rad::omni::AutoPolicyContext gm = q4;
        gm.model_arch     = "gemma4";
        gm.model_gqa      = 2;
        rad::Config c_gm;
        REQUIRE_EQ(parse_cfg({}, &c_gm), RAD_OK);
        rad::omni::ResolvedDefaults rd_gm;
        rad::omni::resolve_auto_defaults(gm, &c_gm, &rd_gm, empty_env);
        CHECK_EQ(c_gm.omni_tools_mode, std::string("auto"));
        REQUIRE(rd_gm.find("omni-tools") != nullptr);
        CHECK_EQ(rd_gm.find("omni-tools")->value, std::string("off"));

        /* Explicit --omni-tools off cleanly opts out. */
        rad::Config c_off;
        REQUIRE_EQ(parse_cfg({ "--omni-tools", "off" }, &c_off), RAD_OK);
        rad::omni::ResolvedDefaults rd_off;
        rad::omni::resolve_auto_defaults(q4, &c_off, &rd_off, empty_env);
        CHECK_EQ(c_off.omni_tools_mode, std::string("off"));
        CHECK_EQ(rd_off.find("omni-tools")->value, std::string("off"));
        CHECK_EQ(rd_off.find("omni-tools")->source, rad::omni::DefaultSource::OptOut);

        /* --no-omni-defaults cleanly opts out to off. */
        rad::Config c_no;
        REQUIRE_EQ(parse_cfg({ "--no-omni-defaults" }, &c_no), RAD_OK);
        rad::omni::ResolvedDefaults rd_no;
        rad::omni::resolve_auto_defaults(q4, &c_no, &rd_no, empty_env);
        CHECK_EQ(c_no.omni_tools_mode, std::string("off"));
        CHECK_EQ(rd_no.find("omni-tools")->value, std::string("off"));
        CHECK_EQ(rd_no.find("omni-tools")->source, rad::omni::DefaultSource::OptOut);

        /* --deterministic cleanly suppresses omni-tools auto activation, and double-resolve
         * toggling back to non-deterministic restores auto -> omni_5 idempotently! */
        rad::Config c_det;
        REQUIRE_EQ(parse_cfg({ "--deterministic" }, &c_det), RAD_OK);
        rad::omni::ResolvedDefaults rd_det, rd_det_back;
        rad::omni::resolve_auto_defaults(q4, &c_det, &rd_det, empty_env);
        CHECK_EQ(c_det.omni_tools_mode, std::string("off"));
        CHECK_EQ(rd_det.find("omni-tools")->value, std::string("off"));
        c_det.deterministic = false;
        rad::omni::resolve_auto_defaults(q4, &c_det, &rd_det_back, empty_env);
        CHECK_EQ(c_det.omni_tools_mode, std::string("auto"));
        CHECK_EQ(rd_det_back.find("omni-tools")->value, std::string("omni_5"));
        CHECK_EQ(rd_det_back.find("omni-tools")->source, rad::omni::DefaultSource::AutoModel);

        /* RADIANCE_CVEC_CAPTURE_FILE suppresses omni-tools auto activation (including toggling
         * from an already-resolved Config back to off cleanly on double-resolve!). */
        auto cap_env = [](const char* k) -> const char* {
            return (std::string(k) == "RADIANCE_CVEC_CAPTURE_FILE") ? "/tmp/cap.bin" : nullptr;
        };
        rad::omni::ResolvedDefaults rd_cap;
        rad::omni::resolve_auto_defaults(q4, &c_det, &rd_cap, cap_env);
        CHECK_EQ(c_det.omni_tools_mode, std::string("off"));
        CHECK_EQ(rd_cap.find("omni-tools")->value, std::string("off"));
    }

    /* Verify append_jinja_safe_recovery produces strictly valid transcripts across real
     * checked-in Jinja chat templates (Qwen4, Qwen3.8, Gemma 4)! */
    const std::string fixtures = RAD_CHAT_FIXTURES;
    const std::vector<std::string> tpl_paths = {
        fixtures + "/qwen4/chat_template.jinja",
        fixtures + "/qwen3.8/chat_template.jinja",
        fixtures + "/gemma4/chat_template.jinja",
    };

    json transcript_after_user = json::array({
        json{ { "role", "user" }, { "content", "Solve x^2 = 4." } }
    });
    append_jinja_safe_recovery(transcript_after_user, "Output your final visible answer now.", "");
    /* Folded into user turn -> zero bare empty-assistant + user pair! */
    CHECK_EQ(transcript_after_user.size(), (size_t)1);

    json transcript_after_tool = json::array({
        json{ { "role", "user" }, { "content", "Solve x^2 = 4." } },
        json{ { "role", "assistant" }, { "content", "" },
              { "tool_calls", json::array({ json{ { "id", "c1" }, { "type", "function" },
                  { "function", { { "name", "omni_math" }, { "arguments", "{\"expr\":\"2+2\"}" } } } } }) } },
        json{ { "role", "tool" }, { "tool_call_id", "c1" }, { "name", "omni_math" }, { "content", "4" } }
    });
    append_jinja_safe_recovery(transcript_after_tool, "Output your final answer now.", "");
    CHECK_EQ(transcript_after_tool.size(), (size_t)5);
    CHECK_EQ(str_or(transcript_after_tool[3], "content"), std::string("..."));

    for (const std::string& p : tpl_paths) {
        if (!std::filesystem::exists(p)) continue;
        std::ifstream f(p);
        std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        ChatTemplate ct;
        if (ct.load(src, "", "") != RAD_OK) continue;
        ChatPrompt out1, out2;
        ChatOptions ropt;
        CHECK_OK(ct.apply(transcript_after_user, json::array(), ropt, &out1));
        CHECK(!out1.prompt.empty());
        CHECK_OK(ct.apply(transcript_after_tool, json::array(), ropt, &out2));
        CHECK(!out2.prompt.empty());
    }
}

TEST(omni_r1_review_regressions) {
    /* 1. [Carbon P0-1] Direct .omni CLI launch parses & forwards --omni-* flags cleanly */
    {
        const char* argv[] = {
            "radiance", "/tmp/nonexistent-test-qwen4.omni",
            "--host", "0.0.0.0", "--port", "8000",
            "--omni-tools", "omni_5",
            "--omni-max-tool-rounds", "6",
            "--omni-lua-timeout-ms", "8000",
            "--omni-no-kb"
        };
        const fleet::CliRequest cli = fleet::parse_cli((int)(sizeof(argv) / sizeof(argv[0])), argv);
        CHECK(cli.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        CHECK_EQ(fleet::load_direct_omni(cli, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), (size_t)1);
        CHECK_EQ(fc.models[0].cfg.omni_tools_mode, std::string("omni_5"));
        CHECK_EQ(fc.models[0].cfg.omni_max_tool_rounds, 6);
        CHECK_EQ(fc.models[0].cfg.omni_lua_timeout_ms, 8000);
        CHECK(fc.models[0].cfg.omni_no_kb);

        /* Combining --config with --omni-tools must be rejected */
        const char* bad_argv[] = { "radiance", "--config", "fleet.yaml", "--omni-tools", "omni_5" };
        const fleet::CliRequest bad_cli = fleet::parse_cli(5, bad_argv);
        CHECK(bad_cli.action != fleet::CliAction::ConfigFile);
    }

    /* 2. [Carbon P0-3 + Ergo P1/P0] Isolated Lua chunk, structured errors, long DP loop, no spoofing */
    {
        const std::string cli = test_cos_cli_path();
        if (!cli.empty()) {
            OmniLuaConfig cfg;
            cfg.cos_exec_cli_path = cli;
            cfg.max_workers = 2;
            cfg.timeout_ms = 5000;
            OmniLuaPool pool(cfg);

            /* Valid output starting with "ERR lua:" must NOT be misclassified as error */
            const OmniLuaResult r_prefix = pool.execute(R"(print("ERR lua: hello"))");
            CHECK(r_prefix.ok);
            CHECK(!r_prefix.is_error);
            CHECK_EQ(r_prefix.text, std::string("ERR lua: hello"));

            /* Attempted wrapper escape `end))` must fail cleanly as syntax error */
            const OmniLuaResult r_esc = pool.execute("end))\nprint('escaped')\n--");
            CHECK(!r_esc.ok);
            CHECK(r_esc.is_error);

            /* Overriding global `error` must NOT turn a runtime error into success */
            const OmniLuaResult r_clob = pool.execute("error = function() end; local x = 1 + nil");
            CHECK(!r_clob.ok);
            CHECK(r_clob.is_error);

            /* User stdout printing `[hex_preview=...]` must NOT spoof binary_sanitized */
            const OmniLuaResult r_spoof = pool.execute(R"(print("[hex_preview=deadbeef]"))");
            CHECK(r_spoof.ok);
            CHECK(!r_spoof.binary_sanitized);

            /* Loop > 2M Lua ops (~5M iterations) must succeed under timeout_ms=5000 (not 2M-op cap!) */
            const OmniLuaResult r_dp = pool.execute("local s=0; for i=1,3000000 do s=s+1 end; return s");
            CHECK(r_dp.ok);
            CHECK_EQ(r_dp.text, std::string("3000000"));

            /* Concurrent shutdown() drains active execute() safely without UAF */
            std::thread slow_t([&]() {
                (void)pool.execute("local s=0; for i=1,50000000 do s=s+1 end; return s", nullptr, -1, 4000);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            pool.shutdown();
            slow_t.join();
        }
    }

    /* 3. [Carbon P1-2, P1-3, P1-6] SSE parity across OpenAI, Anthropic, Responses */
    {
        OaiRequest r;
        r.id = "msg_r1";
        r.model = "test-model";
        r.return_tokens = true;
        ChoiceOut c;
        c.finish = Finish::ToolCalls;
        c.msg.reasoning = "step";
        c.msg.content = "hi";
        c.tokens = { 1, 2, 3 };
        c.msg.tool_calls.push_back(ToolCall{ "call_1", "foo", "{\"a\":1}" });
        UsageOut u;
        u.prompt = 100;
        u.cached = 60;
        u.completion = 10;

        /* OpenAI SSE: emits both `reasoning` and `reasoning_content` + `token_ids` */
        const std::string oai_sse = emit_parsed_choice_sse(ApiShape::OpenAI, r, c, u, TimingsOut{}, false, false);
        CHECK(oai_sse.find("\"reasoning\":\"step\"") != std::string::npos);
        CHECK(oai_sse.find("\"reasoning_content\":\"step\"") != std::string::npos);
        CHECK(oai_sse.find("\"token_ids\":[1,2,3]") != std::string::npos);

        /* Anthropic SSE: input_tokens == prompt - cached (40), cache_read_input_tokens == 60 */
        const std::string ant_sse = emit_parsed_choice_sse(ApiShape::Anthropic, r, c, u, TimingsOut{}, false, false);
        CHECK(ant_sse.find("\"input_tokens\":40") != std::string::npos);
        CHECK(ant_sse.find("\"cache_read_input_tokens\":60") != std::string::npos);
        CHECK(ant_sse.find("\"cache_creation_input_tokens\":0") != std::string::npos);

        /* Responses SSE: output_item.added for function_call has arguments:"", delta carries args */
        const std::string rsp_sse = emit_parsed_choice_sse(ApiShape::Responses, r, c, u, TimingsOut{}, false, false);
        bool saw_fc_added_empty_args = false;
        size_t pos = 0;
        while ((pos = rsp_sse.find("event: response.output_item.added\ndata: ", pos)) != std::string::npos) {
            const size_t ds = pos + std::strlen("event: response.output_item.added\ndata: ");
            const size_t de = rsp_sse.find('\n', ds);
            const json evj = json::parse(rsp_sse.substr(ds, de - ds));
            if (evj.contains("item") && str_or(evj["item"], "type") == "function_call") {
                CHECK_EQ(str_or(evj["item"], "status"), std::string("in_progress"));
                CHECK_EQ(str_or(evj["item"], "arguments"), std::string(""));
                saw_fc_added_empty_args = true;
            }
            pos = de;
        }
        CHECK(saw_fc_added_empty_args);
        CHECK(rsp_sse.find("event: response.function_call_arguments.delta") != std::string::npos);
    }

    /* 4. [Ergo P1s] Routing false positives, bypass forced-tool ordering, budget floor, Guard 2 */
    {
        /* `unit_test` must NOT suppress omni_math; `Read` ("read documentation") must NOT suppress KB */
        const json caller_tools = json::parse(R"([
            {"type":"function","function":{"name":"unit_test","description":"Run unit tests"}},
            {"type":"function","function":{"name":"Read","description":"Read documentation or source files"}}
        ])");
        const OmniRouting rt = resolve_omni_tool_routing(caller_tools, OmniToolsMode::Omni5, true, true);
        CHECK(rt.active_omni_names.count("omni_math") == 1);
        CHECK(rt.active_omni_names.count("omni_kb_search") == 1);
        CHECK(rt.active_omni_names.count("omni_kb_get") == 1);

        /* Unknown forced tool MUST return 400 even when n=2 (early bypass) */
        OmniMockChatTemplate tmpl;
        OmniBypassDecision dec;
        ApiError err;
        const json bad_body = json::parse(
            R"({"n":2,"tool_choice":{"type":"function","function":{"name":"nonexistent_tool"}}})");
        CHECK_EQ(evaluate_omni_bypass(bad_body, false, false, rt, &tmpl, &dec, &err), RAD_E_INVAL);

        /* Reserve floor: M=100 <= 50, monotonic at 4095 -> 4096 */
        CHECK(compute_omni_reserve_floor(100) <= 50);
        CHECK(compute_omni_reserve_floor(4095) <= compute_omni_reserve_floor(4096));
        CHECK(compute_omni_reserve_floor(4096) - compute_omni_reserve_floor(4095) <= 2);

        /* Guard 2: `<atem:invoker>` must NOT latch; `<atem:invoke name="x">` MUST latch */
        MguardFenceState fs;
        for (char ch : std::string("<atem:invoker>")) fs.feed_char((unsigned char)ch);
        CHECK(!fs.suspended());
        for (char ch : std::string("<atem:invoke name=\"x\">")) fs.feed_char((unsigned char)ch);
        CHECK(fs.suspended());
        for (char ch : std::string("</atem:invoke>")) fs.feed_char((unsigned char)ch);
        CHECK(!fs.suspended());

        /* Malformed max_completion_tokens: 0 must return HTTP 400 (never silently erased!) */
        ScriptedScheduler sched;
        FakeTokenizer tok;
        auto runtime = std::make_shared<OmniToolRuntime>();
        runtime->set_mode_for_test(OmniToolsMode::Omni4NoLua);
        Deps d;
        d.sched = &sched; d.tok = &tok; d.chat = &tmpl; d.omni_tools = runtime;
        ServerOptions o;
        o.model_id = "test-model"; o.max_seqs = 4; o.max_ctx = 8192;
        Server srv(d, o);
        HttpResponse bad_mct = srv.router().call(
            "POST", "/v1/chat/completions",
            R"({"model":"test-model","max_completion_tokens":0,"messages":[{"role":"user","content":"hi"}]})");
        CHECK_EQ(bad_mct.status, 400);

        /* 5. [Round-2 P1s] String continue_final_message & trailing-assistant prefill bypass */
        {
            const json cfm_str = json::parse(
                R"({"continue_final_message":"content","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]})");
            CHECK_EQ(evaluate_omni_bypass(cfm_str, false, false, rt, &tmpl, &dec, &err), RAD_OK);
            CHECK(dec.bypass);

            const json prefill = json::parse(
                R"({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"The answer is"}]})");
            CHECK_EQ(evaluate_omni_bypass(prefill, false, false, rt, &tmpl, &dec, &err), RAD_OK);
            CHECK(dec.bypass);
        }

        /* 6. [Round-2 P1] Unmatched backtick MUST NOT suppress tool-protocol stripping */
        {
            bool changed = false;
            const std::string s = "Here is `unmatched backtick then <tool_call>{\"name\":\"omni_math\"";
            const std::string cleaned = strip_unclosed_tool_protocol_tail(s, &changed);
            CHECK(changed);
            CHECK_EQ(cleaned, std::string("Here is `unmatched backtick then"));
        }

        /* 7. [Round-2 P1] Invalid UTF-8 in Responses SSE does NOT throw */
        {
            OaiRequest rr;
            rr.id = "resp_u8";
            rr.model = "test-model";
            rr.shape = ApiShape::Responses;
            ChoiceOut rc;
            rc.finish = Finish::Length;
            rc.msg.content = std::string("bad\xFF\xFEutf8");
            UsageOut ru; ru.prompt = 10; ru.completion = 5;
            const std::string rsse = emit_parsed_choice_sse(ApiShape::Responses, rr, rc, ru, TimingsOut{}, false, false);
            CHECK(rsse.find("event: response.incomplete") != std::string::npos);
        }

        /* 8. [Round-2 P1] Lua 60-value return (lua_checkstack) + table-key/error binary sanitization */
        {
            const std::string cli = test_cos_cli_path();
            if (!cli.empty()) {
                OmniLuaConfig cfg;
                cfg.cos_exec_cli_path = cli;
                cfg.max_workers = 1;
                cfg.timeout_ms = 5000;
                OmniLuaPool pool(cfg);

                const OmniLuaResult r_many = pool.execute(
                    "local t={}; for i=1,60 do t[i]=i end; return table.unpack(t)");
                CHECK(r_many.ok);
                CHECK(r_many.text.find("60") != std::string::npos);

                const OmniLuaResult r_binkey = pool.execute(
                    "return {[string.char(0x1b, 0x00)] = 1}");
                CHECK(r_binkey.ok);
                CHECK(r_binkey.binary_sanitized);
                CHECK(r_binkey.text.find("\\x1b") != std::string::npos);

                const OmniLuaResult r_binerr = pool.execute(
                    "error('[hex_preview=fake]' .. string.char(0x1b, 0xff))");
                CHECK(!r_binerr.ok);
                CHECK(r_binerr.is_error);
                CHECK(r_binerr.binary_sanitized);
                CHECK(r_binerr.text.find("\\x1b") != std::string::npos);
                CHECK(r_binerr.text.find("[hex_preview=" + r_binerr.hex_preview + "]") != std::string::npos);

                pool.shutdown();
            }
        }

        /* 9. [Round-2 P1 + RC1 Round-3 P1] Negative max_tokens (-1 unlimited sentinel) bypasses
         * --default-max-tokens on BOTH Round 0 and Round 1+ synthesis; tool_choice+function_call 400 */
        {
            ScriptedScheduler usched;
            Deps ud;
            ud.sched = &usched; ud.tok = &tok; ud.chat = &tmpl; ud.omni_tools = runtime;
            ServerOptions uo;
            uo.model_id = "test-model"; uo.max_seqs = 4; uo.max_ctx = 8192;
            uo.default_max_tokens = 256;
            Server usrv(ud, uo);

            usched.scripted_replies = {
                "<think>calc</think>\nMCALL:omni_math|{\"expr\":\"2^10\"}",
                "The answer is 1024."
            };
            usched.scripted_finishes = { Finish::Stop, Finish::Stop };
            HttpResponse r_neg = usrv.router().call(
                "POST", "/v1/chat/completions",
                R"({"model":"test-model","max_tokens":-1,"messages":[{"role":"user","content":"2^10?"}]})");
            CHECK_EQ(r_neg.status, 200);
            REQUIRE_EQ(usched.submitted_reqs.size(), (size_t)2);
            CHECK(usched.submitted_reqs[0].max_tokens > 256);
            CHECK(usched.submitted_reqs[1].max_tokens > 256);
            usched.join_all();
            usrv.retire();
            usched.check_reaped();

            HttpResponse r_col = srv.router().call(
                "POST", "/v1/chat/completions",
                R"({"model":"test-model","tool_choice":"auto","function_call":"auto","messages":[{"role":"user","content":"hi"}]})");
            CHECK_EQ(r_col.status, 400);
        }

        /* 10. [Round-3 P0 regression] Immediate res.on_close(false) on /v1/responses BEFORE and
         * AFTER first pull (with live pre_r0_gens) -> zero Sink UAF & all sequences cleanly reaped! */
        {
            ScriptedScheduler esched;
            esched.block_until_cancel = true;
            Deps ed;
            ed.sched = &esched; ed.tok = &tok; ed.chat = &tmpl; ed.omni_tools = runtime;
            ServerOptions eo;
            eo.model_id = "test-model"; eo.max_seqs = 4; eo.max_ctx = 8192;
            Server esrv(ed, eo);

            /* Case A: on_close(false) right after chunk 1 (response.created), before worker runs */
            {
                HttpResponse r1 = esrv.router().call(
                    "POST", "/v1/responses",
                    R"({"model":"test-model","stream":true,"input":"hang early"})");
                CHECK_EQ(r1.status, 200);
                REQUIRE(r1.streaming());
                std::string c1;
                CHECK(r1.next(c1)); /* emits response.created + response.in_progress */
                if (r1.on_close) r1.on_close(false);
                while (r1.next(c1)) {}
            }
            /* Case B: on_close(false) immediately before ANY res.next() pull */
            {
                HttpResponse r2 = esrv.router().call(
                    "POST", "/v1/responses",
                    R"({"model":"test-model","stream":true,"input":"hang immediate"})");
                CHECK_EQ(r2.status, 200);
                if (r2.on_close) r2.on_close(false);
                std::string c2;
                while (r2.next(c2)) {}
            }
            CHECK_EQ(esrv.in_flight(), (int64_t)0);
            esched.join_all();
            esrv.retire();
            esched.check_reaped();
        }
    }
}

#else
#include "rad_test.h"
TEST(omni_tools_disabled_in_upstream_build) {
    CHECK(true);
}
#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
