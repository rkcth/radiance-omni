/* chatparse_muse_test.cpp -- Muse Glimmer 1.5 multi-channel ATEM streaming parser tests
 * (covers upstream #1433 / #1473: quoted ATEM inside to=self, to=commentary, multi-tool
 * channel framing, malformed/truncated ATEM, adversarial chunk boundaries, and plain chat). */
#include "rad_test.h"

#include "../arch/museglimmer/rad_museglimmer_chat.h"
#include "rad_builder.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "util/json.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace rad;
using json = Json;

namespace {

ChatFormat muse_format(const char* name = nullptr) {
    RadChatFormat c = name ? museglimmer::make_muse_chat_format(name)
                           : *museglimmer::muse_chat_format();
    ChatFormat f;
    std::string why;
    const int st = chat_format_from_abi(&c, &f, &why);
    if (st < 0) std::fprintf(stderr, "chat_format_from_abi failed: %s\n", why.c_str());
    return f;
}

json bfcl_tools() {
    return json::array({
        json{
            { "type", "function" },
            { "function",
              { { "name", "calculate_area" },
                { "description", "Calculate triangle area" },
                { "parameters",
                  { { "type", "object" },
                    { "properties",
                      { { "base", { { "type", "integer" } } },
                        { "height", { { "type", "integer" } } },
                        { "unit", { { "type", "string" } } } } },
                    { "required", json::array({ "base", "height" }) } } } } },
        },
        json{
            { "type", "function" },
            { "function",
              { { "name", "solve_quadratic_equation" },
                { "description", "Solve ax^2 + bx + c = 0" },
                { "parameters",
                  { { "type", "object" },
                    { "properties",
                      { { "a", { { "type", "integer" } } },
                        { "b", { { "type", "integer" } } },
                        { "c", { { "type", "integer" } } } } },
                    { "required", json::array({ "a", "b", "c" }) } } } } },
        },
        json{
            { "type", "function" },
            { "function",
              { { "name", "lawsuit__check_case" },
                { "description", "Check lawsuit case" },
                { "parameters",
                  { { "type", "object" },
                    { "properties",
                      { { "case_id", { { "type", "integer" } } },
                        { "closed_status", { { "type", "boolean" } } } } },
                    { "required", json::array({ "case_id", "closed_status" }) } } } } },
        },
        json{
            { "type", "function" },
            { "function",
              { { "name", "history_eu__fetch_events" },
                { "description", "Fetch European historical events" },
                { "parameters",
                  { { "type", "object" },
                    { "properties",
                      { { "century", { { "type", "integer" } } },
                        { "region", { { "type", "string" } } },
                        { "category", { { "type", "string" } } } } },
                    { "required", json::array({ "century", "region" }) } } } } },
        },
    });
}

std::shared_ptr<const ReplyParser> make_parser(const json* tools = nullptr,
                                               bool extract_reasoning = true,
                                               std::string generation_prompt = "<|start|>assistant",
                                               const char* fmt_name = nullptr) {
    std::shared_ptr<const ReplyFormat> rf;
    std::string why;
    if (ReplyFormat::compile(muse_format(fmt_name), &rf, &why) < 0) return nullptr;
    ReplyOptions opt;
    opt.tools             = tools;
    opt.extract_reasoning = extract_reasoning;
    opt.generation_prompt = std::move(generation_prompt);
    opt.terminators       = { "<|eot|>" };
    std::shared_ptr<const ReplyParser> p;
    if (ReplyParser::create(rf, opt, &p, &why) < 0) return nullptr;
    return p;
}

/* Stream `reply` in chunks of `step` bytes, asserting held().delimiter <= hold_bound() and
 * exact delta-concatenation equivalence with reply_parse(). */
ReplyMessage check_stream_chunked(const ReplyParser& p, std::string_view reply, size_t step,
                                  bool* strict_out = nullptr) {
    auto s = p.open();
    const size_t bound = p.hold_bound();
    std::string r, c;
    std::vector<std::pair<std::string, std::string>> calls;
    std::vector<bool> closed;
    std::vector<ReplyEvent> evs;
    for (size_t i = 0; i < reply.size(); i += step) {
        evs.clear();
        s->feed(reply.substr(i, std::min(step, reply.size() - i)), &evs);
        const ReplyHeld h = s->held();
        CHECK(h.delimiter <= bound);
        for (const ReplyEvent& e : evs) {
            if (e.kind == ReplyEvent::Reasoning) r += e.text;
            else if (e.kind == ReplyEvent::Content) c += e.text;
            else if (e.kind == ReplyEvent::CallBegin) {
                calls.push_back({ e.text, "" });
                closed.push_back(false);
            } else if (e.kind == ReplyEvent::CallArgs) {
                calls[e.call].second += e.text;
            } else if (e.kind == ReplyEvent::CallEnd) {
                closed[e.call] = true;
            }
        }
    }
    evs.clear();
    s->finish(&evs);
    for (const ReplyEvent& e : evs) {
        if (e.kind == ReplyEvent::Reasoning) r += e.text;
        else if (e.kind == ReplyEvent::Content) c += e.text;
        else if (e.kind == ReplyEvent::CallBegin) {
            calls.push_back({ e.text, "" });
            closed.push_back(false);
        } else if (e.kind == ReplyEvent::CallArgs) {
            calls[e.call].second += e.text;
        } else if (e.kind == ReplyEvent::CallEnd) {
            closed[e.call] = true;
        }
    }
    if (strict_out) *strict_out = s->strict();
    const ReplyMessage& m = s->message();
    CHECK_EQ(r, m.reasoning);
    CHECK_EQ(c, m.content);
    CHECK_EQ(calls.size(), m.calls.size());
    for (size_t i = 0; i < std::min(calls.size(), m.calls.size()); ++i) {
        CHECK_EQ(calls[i].first, m.calls[i].name);
        CHECK_EQ(calls[i].second, m.calls[i].arguments);
        CHECK_EQ(closed[i], m.calls[i].closed);
    }
    return m;
}

/* Verify one-shot, 1-byte, 3-byte, 7-byte, and every 2-piece split agree identically. */
ReplyMessage verify_all_modes(const ReplyParser& p, std::string_view reply,
                              bool* strict_out = nullptr) {
    bool s0 = false;
    const ReplyMessage m0 = reply_parse(p, reply, &s0);
    for (size_t step : { (size_t)1, (size_t)3, (size_t)7 }) {
        bool s1 = false;
        const ReplyMessage m1 = check_stream_chunked(p, reply, step, &s1);
        CHECK_EQ(s1, s0);
        CHECK_EQ(m1.reasoning, m0.reasoning);
        CHECK_EQ(m1.content, m0.content);
        CHECK_EQ(m1.calls.size(), m0.calls.size());
        for (size_t i = 0; i < std::min(m1.calls.size(), m0.calls.size()); ++i) {
            CHECK_EQ(m1.calls[i].name, m0.calls[i].name);
            CHECK_EQ(m1.calls[i].arguments, m0.calls[i].arguments);
            CHECK_EQ(m1.calls[i].closed, m0.calls[i].closed);
        }
    }
    /* Every 2-piece split around protocol boundaries. */
    for (size_t k = 1; k < reply.size(); ++k) {
        auto s = p.open();
        s->feed(reply.substr(0, k), nullptr);
        CHECK(s->held().delimiter <= p.hold_bound());
        s->feed(reply.substr(k), nullptr);
        s->finish(nullptr);
        const ReplyMessage& mk = s->message();
        CHECK_EQ(mk.reasoning, m0.reasoning);
        CHECK_EQ(mk.content, m0.content);
        CHECK_EQ(mk.calls.size(), m0.calls.size());
    }
    if (strict_out) *strict_out = s0;
    return m0;
}

void check_no_channel_leaks(const std::string& content) {
    CHECK(content.find("<|eom|>") == std::string::npos);
    CHECK(content.find("<|start|>") == std::string::npos);
    CHECK(content.find("<|message|>") == std::string::npos);
    CHECK(content.find("to=commentary") == std::string::npos);
    CHECK(content.find("to=self") == std::string::npos);
    CHECK(content.find("to=user") == std::string::npos);
    CHECK(content.find("<atem:") == std::string::npos);
}

}  /* namespace */

TEST(muse_markers_preserve_channel_tokens_and_keep_eot_eog) {
    const ChatFormat f = muse_format();
    std::string why;
    CHECK_OK(chat_format_check(f, &why));
    CHECK(f.muse());
    const std::vector<std::string> mk = chat_format_markers(f);
    auto has = [&](const char* s) { return std::find(mk.begin(), mk.end(), s) != mk.end(); };
    CHECK(has("<|start|>"));
    CHECK(has("<|message|>"));
    CHECK(has("<|eom|>"));
    CHECK(has("to=user<|message|>"));
    CHECK(has("<atem:function_calls>"));
    /* <|eot|> must remain an EOG stop token. */
    CHECK(!has("<|eot|>"));

    /* KTQ shared helper produces an identical valid format under its plugin name. */
    const ChatFormat f_ktq = muse_format("plugin:museglimmer_ktq");
    CHECK_OK(chat_format_check(f_ktq, &why));
    CHECK_EQ(f_ktq.name, std::string("plugin:museglimmer_ktq"));
    CHECK(f_ktq.muse());
}

/* Exact replay of BFCL simple_10: quoted complete ATEM block inside to=self reasoning,
 * followed by to=commentary and the real to=calculate_area tool call. */
TEST(muse_bfcl_simple_10_quoted_atem_in_self_never_emits_duplicate_call) {
    const json tools = bfcl_tools();
    auto p = make_parser(&tools);
    REQUIRE(p != nullptr);
    const std::string reply =
        "to=self<|message|>We need to use tool calculate_area. Given base=6, height=10, unit cm.\n"
        "Format: <atem:function_calls>\n"
        "<atem:invoke name=\"calculate_area\">\n"
        "<atem:parameter name=\"base\">6</atem:parameter>\n"
        "<atem:parameter name=\"height\">10</atem:parameter>\n"
        "<atem:parameter name=\"unit\">cm</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "Check example: <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "We should output tool call.<|eom|><|start|>assistant to=commentary<|message|>"
        "I'll calculate the triangle's area using base 6 cm and height 10 cm."
        "<|eom|><|start|>assistant to=calculate_area<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"calculate_area\">\n"
        "<atem:parameter name=\"base\">6</atem:parameter>\n"
        "<atem:parameter name=\"height\">10</atem:parameter>\n"
        "<atem:parameter name=\"unit\">cm</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";
    bool strict = false;
    const ReplyMessage m = verify_all_modes(*p, reply, &strict);
    CHECK(strict);
    CHECK(m.reasoning.find("<atem:function_calls>") != std::string::npos);
    CHECK(m.reasoning.find("example_parameter_1") != std::string::npos);
    CHECK_EQ(m.content, "I'll calculate the triangle's area using base 6 cm and height 10 cm.");
    check_no_channel_leaks(m.content);
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "calculate_area");
    CHECK_EQ(m.calls[0].arguments, "{\"base\":6,\"height\":10,\"unit\":\"cm\"}");
    CHECK(m.calls[0].closed);
}

/* Exact replay of BFCL simple_4: quoted incomplete example ATEM block inside to=self must NOT
 * hijack the real tool call name or leak reasoning into content. */
TEST(muse_bfcl_simple_4_quoted_example_invoke_never_hijacks_real_call) {
    const json tools = bfcl_tools();
    auto p = make_parser(&tools);
    REQUIRE(p != nullptr);
    const std::string reply =
        "to=self<|message|>We need to solve quadratic equation where a=2, b=6, c=5.\n"
        "The example shows:\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "...\n\n"
        "So recipient is solve_quadratic_equation. Let's do that."
        "<|eom|><|start|>assistant to=commentary<|message|>"
        "I'll solve $2x^2+6x+5=0$ using the quadratic equation tool."
        "<|eom|><|start|>assistant to=solve_quadratic_equation<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"solve_quadratic_equation\">\n"
        "<atem:parameter name=\"a\">2</atem:parameter>\n"
        "<atem:parameter name=\"b\">6</atem:parameter>\n"
        "<atem:parameter name=\"c\">5</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";
    bool strict = false;
    const ReplyMessage m = verify_all_modes(*p, reply, &strict);
    CHECK(strict);
    CHECK(m.reasoning.find("example_tool_name_1.example_function_name_1") != std::string::npos);
    CHECK_EQ(m.content, "I'll solve $2x^2+6x+5=0$ using the quadratic equation tool.");
    check_no_channel_leaks(m.content);
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "solve_quadratic_equation");
    CHECK_EQ(m.calls[0].arguments, "{\"a\":2,\"b\":6,\"c\":5}");
    CHECK(m.calls[0].closed);
}

/* Exact replay of BFCL simple_184 & simple_234: consecutive multi-tool ATEM messages across
 * separate assistant channel headers produce ZERO content leaks. */
TEST(muse_bfcl_multi_tool_channel_headers_never_leak_into_content) {
    const json tools = bfcl_tools();
    auto p = make_parser(&tools);
    REQUIRE(p != nullptr);
    const std::string reply =
        " to=self<|message|>Send two parallel calls across separate messages."
        "<|eom|><|start|>assistant to=lawsuit__check_case<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"lawsuit__check_case\">\n"
        "<atem:parameter name=\"case_id\">1234</atem:parameter>\n"
        "<atem:parameter name=\"closed_status\">true</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n"
        "<|eom|><|start|>assistant to=lawsuit__check_case<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"lawsuit__check_case\">\n"
        "<atem:parameter name=\"case_id\">1234</atem:parameter>\n"
        "<atem:parameter name=\"closed_status\">false</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";
    bool strict = false;
    const ReplyMessage m = verify_all_modes(*p, reply, &strict);
    CHECK(strict);
    CHECK_EQ(m.reasoning, "Send two parallel calls across separate messages.");
    CHECK(m.content.empty());
    REQUIRE_EQ(m.calls.size(), (size_t)2);
    CHECK_EQ(m.calls[0].name, "lawsuit__check_case");
    CHECK_EQ(m.calls[0].arguments, "{\"case_id\":1234,\"closed_status\":true}");
    CHECK(m.calls[0].closed);
    CHECK_EQ(m.calls[1].name, "lawsuit__check_case");
    CHECK_EQ(m.calls[1].arguments, "{\"case_id\":1234,\"closed_status\":false}");
    CHECK(m.calls[1].closed);

    /* 4-way parallel calls (simple_234 pattern). */
    const std::string reply4 =
        "to=self<|message|>Fetch all 4 regions."
        "<|eom|><|start|>assistant to=history_eu__fetch_events<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"history_eu__fetch_events\">\n"
        "<atem:parameter name=\"century\">19</atem:parameter>\n"
        "<atem:parameter name=\"region\">Northern</atem:parameter>\n"
        "<atem:parameter name=\"category\">Wars</atem:parameter>\n"
        "</atem:invoke></atem:function_calls>\n"
        "<|eom|><|start|>assistant to=history_eu__fetch_events<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"history_eu__fetch_events\">\n"
        "<atem:parameter name=\"century\">19</atem:parameter>\n"
        "<atem:parameter name=\"region\">Southern</atem:parameter>\n"
        "<atem:parameter name=\"category\">Wars</atem:parameter>\n"
        "</atem:invoke></atem:function_calls>\n"
        "<|eom|><|start|>assistant to=history_eu__fetch_events<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"history_eu__fetch_events\">\n"
        "<atem:parameter name=\"century\">19</atem:parameter>\n"
        "<atem:parameter name=\"region\">Eastern</atem:parameter>\n"
        "<atem:parameter name=\"category\">Wars</atem:parameter>\n"
        "</atem:invoke></atem:function_calls>\n"
        "<|eom|><|start|>assistant to=history_eu__fetch_events<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"history_eu__fetch_events\">\n"
        "<atem:parameter name=\"century\">19</atem:parameter>\n"
        "<atem:parameter name=\"region\">Western</atem:parameter>\n"
        "<atem:parameter name=\"category\">Wars</atem:parameter>\n"
        "</atem:invoke></atem:function_calls>";
    const ReplyMessage m4 = verify_all_modes(*p, reply4, &strict);
    CHECK(strict);
    CHECK(m4.content.empty());
    REQUIRE_EQ(m4.calls.size(), (size_t)4);
    for (size_t i = 0; i < 4; ++i) CHECK(m4.calls[i].closed);
}

TEST(muse_commentary_and_missing_eom_and_user_channels) {
    const json tools = bfcl_tools();
    auto p = make_parser(&tools);
    REQUIRE(p != nullptr);

    /* Model omits <|eom|> and opens <|start|>assistant to=<tool><|message|> directly. */
    const std::string no_eom =
        "to=self<|message|>Need area.<|start|>assistant to=calculate_area<|message|>"
        "<atem:function_calls><atem:invoke name=\"calculate_area\">"
        "<atem:parameter name=\"base\">3</atem:parameter>"
        "<atem:parameter name=\"height\">4</atem:parameter>"
        "</atem:invoke></atem:function_calls>";
    const ReplyMessage m1 = verify_all_modes(*p, no_eom);
    CHECK_EQ(m1.reasoning, "Need area.");
    CHECK(m1.content.empty());
    REQUIRE_EQ(m1.calls.size(), (size_t)1);
    CHECK_EQ(m1.calls[0].arguments, "{\"base\":3,\"height\":4}");
    CHECK(m1.calls[0].closed);

    /* to=commentary followed by to=user separates cleanly without header leaks. */
    const std::string comm_user =
        "to=self<|message|>Check.<|eom|><|start|>assistant to=commentary<|message|>"
        "Working on it.<|eom|><|start|>assistant to=user<|message|>All done.<|eot|>";
    const ReplyMessage m2 = verify_all_modes(*p, comm_user);
    CHECK_EQ(m2.reasoning, "Check.");
    CHECK_EQ(m2.content, "Working on it.\n\nAll done.");
    check_no_channel_leaks(m2.content);
    CHECK(m2.calls.empty());

    /* ATEM tags discussed in to=user prose are NOT parsed as tool calls. */
    const std::string user_atem =
        "to=user<|message|>Use <atem:function_calls><atem:invoke name=\"calculate_area\">"
        "<atem:parameter name=\"base\">1</atem:parameter></atem:invoke></atem:function_calls> "
        "to call tools.<|eot|>";
    const ReplyMessage m3 = verify_all_modes(*p, user_atem);
    CHECK(m3.calls.empty());
    CHECK(m3.content.find("<atem:function_calls>") != std::string::npos);
}

TEST(muse_malformed_and_truncated_atem_and_unsolicited_tool_channel) {
    const json tools = bfcl_tools();
    auto p = make_parser(&tools);
    REQUIRE(p != nullptr);

    /* Truncated mid-parameter at EOF: call stays open (closed == false), no leaks. */
    const std::string trunc_val =
        "to=self<|message|>Thinking.<|eom|><|start|>assistant to=calculate_area<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"calculate_area\">\n"
        "<atem:parameter name=\"base\">6</atem:parameter>\n"
        "<atem:parameter name=\"unit\">centim";
    const ReplyMessage m1 = verify_all_modes(*p, trunc_val);
    CHECK_EQ(m1.reasoning, "Thinking.");
    CHECK(m1.content.empty());
    REQUIRE_EQ(m1.calls.size(), (size_t)1);
    CHECK_EQ(m1.calls[0].name, "calculate_area");
    CHECK(!m1.calls[0].closed);

    /* Truncated mid-tag before invoke: zero calls, zero content leaks. */
    const std::string trunc_tag =
        "to=self<|message|>Plan.<|eom|><|start|>assistant to=calculate_area<|message|>"
        "<atem:function_ca";
    const ReplyMessage m2 = verify_all_modes(*p, trunc_tag);
    CHECK_EQ(m2.reasoning, "Plan.");
    CHECK(m2.content.empty());
    CHECK(m2.calls.empty());

    /* Missing </atem:function_calls> before <|eom|> followed by a valid second tool channel:
     * first call is NOT falsely closed, second call parses cleanly. */
    const std::string unclosed_sec =
        "to=calculate_area<|message|><atem:function_calls>"
        "<atem:invoke name=\"calculate_area\"><atem:parameter name=\"base\">1</atem:parameter>"
        "<atem:parameter name=\"height\">2</atem:parameter></atem:invoke>"
        "<|eom|><|start|>assistant to=calculate_area<|message|><atem:function_calls>"
        "<atem:invoke name=\"calculate_area\"><atem:parameter name=\"base\">5</atem:parameter>"
        "<atem:parameter name=\"height\">6</atem:parameter></atem:invoke></atem:function_calls>";
    bool strict = true;
    const ReplyMessage m3 = verify_all_modes(*p, unclosed_sec, &strict);
    CHECK(!strict);
    CHECK(m3.content.empty());
    REQUIRE_EQ(m3.calls.size(), (size_t)2);
    CHECK(!m3.calls[0].closed);
    CHECK(m3.calls[1].closed);
    CHECK_EQ(m3.calls[1].arguments, "{\"base\":5,\"height\":6}");

    /* Trailing partial header after <|eom|> at EOF is dropped, not leaked into content. */
    const std::string trailing_hdr =
        "to=self<|message|>Done thinking.<|eom|><|start|>assistant to=us";
    const ReplyMessage m4 = verify_all_modes(*p, trailing_hdr);
    CHECK_EQ(m4.reasoning, "Done thinking.");
    CHECK(m4.content.empty());

    /* Unsolicited tool channel when tools are disabled is dropped cleanly. */
    auto p_notools = make_parser(nullptr);
    REQUIRE(p_notools != nullptr);
    const std::string unsolicited =
        "to=self<|message|>Hmm.<|eom|><|start|>assistant to=secret_tool<|message|>"
        "<atem:function_calls><atem:invoke name=\"secret_tool\"></atem:invoke></atem:function_calls>"
        "<|eom|><|start|>assistant to=user<|message|>Hello!";
    const ReplyMessage m5 = verify_all_modes(*p_notools, unsolicited);
    CHECK_EQ(m5.reasoning, "Hmm.");
    CHECK_EQ(m5.content, "Hello!");
    CHECK(m5.calls.empty());
}

TEST(muse_plain_chat_continuation_and_in_reasoning_state) {
    auto p = make_parser(nullptr);
    REQUIRE(p != nullptr);

    /* Plain chat without any channel header falls back immediately to User content. */
    const ReplyMessage plain = verify_all_modes(*p, "Hello, world!");
    CHECK(plain.reasoning.empty());
    CHECK_EQ(plain.content, "Hello, world!");

    /* extract_reasoning == false keeps to=self inline in content. */
    auto p_noext = make_parser(nullptr, /*extract_reasoning=*/false);
    REQUIRE(p_noext != nullptr);
    const ReplyMessage noext = verify_all_modes(
        *p_noext, "to=self<|message|>Thinking.<|eom|><|start|>assistant to=user<|message|>Answer.");
    CHECK(noext.reasoning.empty());
    CHECK_EQ(noext.content, "Thinking.Answer.");

    /* Continuation prompt already inside to=self. */
    auto p_cont = make_parser(nullptr, true, "<|start|>assistant to=self<|message|>prefill ");
    REQUIRE(p_cont != nullptr);
    const ReplyMessage cont = verify_all_modes(
        *p_cont, "more thought.<|eom|><|start|>assistant to=user<|message|>Final.<|eot|>");
    CHECK_EQ(cont.reasoning, "more thought.");
    CHECK_EQ(cont.content, "Final.");

    /* in_reasoning() tracks MCh::Self transitions accurately while streaming. */
    auto s = p->open();
    CHECK(!s->in_reasoning());
    s->feed("to=self<|message|>step 1", nullptr);
    CHECK(s->in_reasoning());
    s->feed("<|eom|><|start|>assistant to=user<|message|>ans", nullptr);
    CHECK(!s->in_reasoning());
    s->finish(nullptr);
    CHECK_EQ(s->message().reasoning, "step 1");
    CHECK_EQ(s->message().content, "ans");
}

TEST(muse_adversarial_edge_cases_and_response_format) {
    const json tools = bfcl_tools();
    auto p = make_parser(&tools);
    REQUIRE(p != nullptr);

    /* 1. Leading whitespace after to=commentary -> to=user must be 100% chunk-invariant. */
    {
        const std::string s1 =
            "to=commentary<|message|>Working.<|eom|><|start|>assistant to=user<|message|> All done.";
        const ReplyMessage m1 = verify_all_modes(*p, s1);
        CHECK_EQ(m1.content, "Working.\n\n All done.");

        const std::string s2 =
            "to=commentary<|message|>Working.<|eom|><|start|>assistant to=user<|message|> \nAll done.";
        const ReplyMessage m2 = verify_all_modes(*p, s2);
        CHECK_EQ(m2.content, "Working.\n\n \nAll done.");

        const std::string s3 =
            "to=commentary<|message|>Working.<|eom|><|start|>assistant to=user<|message|>\nAll done.";
        const ReplyMessage m3 = verify_all_modes(*p, s3);
        CHECK_EQ(m3.content, "Working.\nAll done.");
    }

    /* 2. Empty tool channel after long to=self in a SINGLE feed() must flush reasoning
     *    before later content and keep held().delimiter <= hold_bound(). */
    {
        const std::string big_r(1000, 'a');
        auto s = p->open();
        std::vector<ReplyEvent> evs;
        s->feed("to=self<|message|>" + big_r +
                    "<|eom|><|start|>assistant to=calculate_area<|message|><|eom|>",
                &evs);
        CHECK(s->held().delimiter <= p->hold_bound());
        s->feed("<|start|>assistant to=user<|message|>hi", &evs);
        CHECK(s->held().delimiter <= p->hold_bound());
        s->finish(&evs);
        CHECK_EQ(s->held().delimiter, 0u);
        CHECK_EQ(s->message().reasoning, big_r);
        CHECK_EQ(s->message().content, "hi");
        /* Verify Reasoning event preceded Content event. */
        int r_idx = -1, c_idx = -1;
        for (size_t i = 0; i < evs.size(); ++i) {
            if (evs[i].kind == ReplyEvent::Reasoning && r_idx < 0) r_idx = (int)i;
            if (evs[i].kind == ReplyEvent::Content && c_idx < 0) c_idx = (int)i;
        }
        CHECK(r_idx >= 0 && c_idx > r_idx);
    }

    /* 3. Double <|eom|><|eom|>, <|eom|><|eot|> after commentary, and duplicate <|start|>assistant. */
    {
        bool strict = false;
        const std::string dbl_eom =
            "to=self<|message|>x<|eom|><|eom|><|start|>assistant to=user<|message|>hi";
        const ReplyMessage m1 = verify_all_modes(*p, dbl_eom, &strict);
        CHECK(strict);
        CHECK_EQ(m1.reasoning, "x");
        CHECK_EQ(m1.content, "hi");

        const std::string comm_eot =
            "to=commentary<|message|>Working.<|eom|><|eot|>";
        const ReplyMessage m2 = verify_all_modes(*p, comm_eot, &strict);
        CHECK(strict);
        CHECK_EQ(m2.content, "Working.");

        const std::string dup_start =
            "<|start|>assistant<|start|>assistant to=user<|message|>hi";
        const ReplyMessage m3 = verify_all_modes(*p, dup_start, &strict);
        CHECK(strict);
        CHECK_EQ(m3.content, "hi");

        /* Malformed space after recipient must not recurse infinitely and falls back cleanly. */
        const std::string bad_space = "<|start|>assistant to=user hello";
        const ReplyMessage m4 = verify_all_modes(*p, bad_space, &strict);
        CHECK(!strict);
        CHECK_EQ(m4.content, bad_space);

        /* <|start|>assistant<|eom|> and <|start|>assistant<|eot|> must not leak framing. */
        const std::string start_eom =
            "to=self<|message|>Done.<|eom|><|start|>assistant<|eom|><|start|>assistant to=user<|message|>Hi";
        const ReplyMessage m5 = verify_all_modes(*p, start_eom, &strict);
        CHECK(strict);
        CHECK_EQ(m5.reasoning, "Done.");
        CHECK_EQ(m5.content, "Hi");

        const std::string start_eot_comm =
            "to=commentary<|message|>Working.<|eom|><|start|>assistant<|eot|>";
        const ReplyMessage m6 = verify_all_modes(*p, start_eot_comm, &strict);
        CHECK(strict);
        CHECK_EQ(m6.content, "Working.");

        const std::string start_eot_self =
            "to=self<|message|>Done.<|start|>assistant<|eot|>";
        const ReplyMessage m7 = verify_all_modes(*p, start_eot_self, &strict);
        CHECK(strict);
        CHECK_EQ(m7.reasoning, "Done.");
        CHECK(m7.content.empty());
    }

    /* 4. Mid-value truncation followed by <|eom|> and next channel flushes short value cleanly. */
    {
        const std::string trunc =
            "to=calculate_area<|message|><atem:function_calls>"
            "<atem:invoke name=\"calculate_area\"><atem:parameter name=\"unit\">abc"
            "<|eom|><|start|>assistant to=user<|message|>Done.";
        bool strict = false;
        const ReplyMessage m = verify_all_modes(*p, trunc, &strict);
        CHECK(!strict);
        REQUIRE_EQ(m.calls.size(), 1u);
        CHECK_EQ(m.calls[0].name, "calculate_area");
        CHECK(m.calls[0].arguments.find("abc") != std::string::npos);
        CHECK_EQ(m.content, "Done.");
    }

    /* 5. Continuation prompt ending in a closed <|eom|> channel stays in Header state. */
    {
        auto p_closed = make_parser(nullptr, true, "<|start|>assistant to=self<|message|>foo<|eom|>");
        REQUIRE(p_closed != nullptr);
        bool strict = false;
        const ReplyMessage m = verify_all_modes(
            *p_closed, "<|start|>assistant to=user<|message|>Next.<|eot|>", &strict);
        CHECK(strict);
        CHECK(m.reasoning.empty());
        CHECK_EQ(m.content, "Next.");
    }

    /* 6. response_format JSON grammar on Muse emits raw JSON after to=user<|message|> (no ```json fence). */
    {
        const ChatFormat f = muse_format();
        Json schema = Json::parse(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})");
        ChatGrammarRequest req;
        req.json_schema = &schema;
        req.extract_reasoning = true;
        ChatGrammar g;
        std::string why;
        REQUIRE_EQ(chat_format_grammar(f, req, &g, &why), RAD_OK);
        CHECK(g.text.find("```json") == std::string::npos);
        CHECK(g.text.find("response-format") != std::string::npos);
    }
}

RAD_TEST_MAIN()
