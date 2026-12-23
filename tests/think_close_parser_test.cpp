/* tests/think_close_parser_test.cpp -- adversarial tests for `</think>` token-ID gating and
 * code-span / quoted-literal guarding across streaming, non-streaming, Detokenizer, and TTC. */
#include "chatparse_test_util.h"
#include "../arch/mistrallarge5/chat.h"
#include "server/bridges.h"
#include "server/ttc.h"
#include "server_fakes.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

namespace {

ChatFormat qwen_chat_format() {
    ChatFormat f;
    f.name                = "qwen_think_test";
    f.reasoning_open      = "<think>\n";
    f.reasoning_close     = "</think>\n\n";
    f.reasoning_in_prompt = ChatThink::FromPrompt;
    f.call_open           = "<tool_call>\n";
    f.call_close          = "</tool_call>";
    f.name_prefix         = "<function=";
    f.name_suffix         = ">\n";
    f.arg_prefix          = "<parameter=";
    f.arg_name_suffix     = ">\n";
    f.arg_value_suffix    = "\n</parameter>\n";
    f.call_end            = "</function>\n";
    f.other_value         = ChatValue::Json;
    return f;
}

std::shared_ptr<const rad::ReplyParser> make_qwen_parser(bool starts_open = true,
                                                         bool with_tools = false) {
    const ChatFormat f = qwen_chat_format();
    const std::string gp = starts_open ? "<think>\n" : "";
    return rad_chattest::make_parser(f, gp, with_tools ? &rad_chattest::sample_tools() : nullptr);
}

/* Verify one-shot `reply_parse`, 1-byte streaming, token-ish splits, and every 2-way split agree
 * bit-for-bit AND never exceed `p.hold_bound()`. */
ReplyMessage check_all_splits(const rad::ReplyParser& p, const std::string& reply,
                              const std::vector<size_t>* token_gate_ends = nullptr) {
    auto run_cuts = [&](const std::vector<size_t>& cuts) -> ReplyMessage {
        std::unique_ptr<rad::ReplyStream> s = p.open();
        if (token_gate_ends) {
            s->set_think_close_token_gate(true);
            for (size_t off : *token_gate_ends) s->mark_think_close_end(off);
        }
        std::vector<ReplyEvent> ev;
        std::string r_acc, c_acc;
        std::vector<ReplyCall> calls_acc;
        auto drain_ev = [&]() {
            for (const ReplyEvent& e : ev) {
                switch (e.kind) {
                case ReplyEvent::Reasoning: r_acc += e.text; break;
                case ReplyEvent::Content:   c_acc += e.text; break;
                case ReplyEvent::CallBegin:
                    CHECK_EQ((size_t)e.call, calls_acc.size());
                    calls_acc.push_back({ e.text, {}, false });
                    break;
                case ReplyEvent::CallArgs:
                    CHECK((size_t)e.call < calls_acc.size());
                    if ((size_t)e.call < calls_acc.size()) calls_acc[e.call].arguments += e.text;
                    break;
                case ReplyEvent::CallEnd:
                    CHECK((size_t)e.call < calls_acc.size());
                    if ((size_t)e.call < calls_acc.size()) calls_acc[e.call].closed = true;
                    break;
                }
            }
            ev.clear();
        };
        const size_t bound = p.hold_bound();
        size_t at = 0;
        for (size_t c : cuts) {
            if (c <= at || c > reply.size()) continue;
            s->feed(std::string_view(reply).substr(at, c - at), &ev);
            CHECK(s->held().delimiter <= bound);
            drain_ev();
            at = c;
        }
        if (at < reply.size()) {
            s->feed(std::string_view(reply).substr(at), &ev);
            CHECK(s->held().delimiter <= bound);
            drain_ev();
        }
        s->finish(&ev);
        drain_ev();
        const ReplyMessage& m = s->message();
        CHECK_EQ(r_acc, m.reasoning);
        CHECK_EQ(c_acc, m.content);
        CHECK_EQ(calls_acc.size(), m.calls.size());
        for (size_t i = 0; i < std::min(calls_acc.size(), m.calls.size()); ++i) {
            CHECK_EQ(calls_acc[i].name, m.calls[i].name);
            CHECK_EQ(calls_acc[i].arguments, m.calls[i].arguments);
            CHECK_EQ(calls_acc[i].closed, m.calls[i].closed);
        }
        return m;
    };

    const ReplyMessage whole = run_cuts({});
    /* 1-byte streaming. */
    std::vector<size_t> one_byte;
    one_byte.reserve(reply.size());
    for (size_t i = 1; i < reply.size(); ++i) one_byte.push_back(i);
    const ReplyMessage by1 = run_cuts(one_byte);
    CHECK_EQ(by1.reasoning, whole.reasoning);
    CHECK_EQ(by1.content, whole.content);
    CHECK_EQ(by1.calls.size(), whole.calls.size());

    /* 3-byte token-ish splits. */
    std::vector<size_t> by3_cuts;
    for (size_t i = 3; i < reply.size(); i += 3) by3_cuts.push_back(i);
    const ReplyMessage by3 = run_cuts(by3_cuts);
    CHECK_EQ(by3.reasoning, whole.reasoning);
    CHECK_EQ(by3.content, whole.content);

    /* Exhaustive 2-way splits for replies up to 512 bytes. */
    if (reply.size() <= 512) {
        for (size_t k = 1; k < reply.size(); ++k) {
            const ReplyMessage split = run_cuts({ k });
            CHECK_EQ(split.reasoning, whole.reasoning);
            CHECK_EQ(split.content, whole.content);
            CHECK_EQ(split.calls.size(), whole.calls.size());
        }
    }
    return whole;
}

/* Build a real `Vocab` with Qwen4-like special control tokens `<think>` (id 3) and `</think>`
 * (id 4) PLUS ordinary single-byte ASCII tokens so we can emit EITHER special token `4` OR
 * ordinary BPE sub-tokens (`<`, `/`, `t`, `h`, `i`, `n`, `k`, `>`) spelling `</think>`. */
std::shared_ptr<const Vocab> make_qwen4_like_vocab(bool special_think_close) {
    VocabBuild vb;
    vb.kind = RAD_TOK_BPE;
    vb.bos = 1;
    vb.eos = 2;
    vb.unk = 0;
    vb.tokens = { "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    vb.types  = { RAD_TT_UNKNOWN, RAD_TT_CONTROL, RAD_TT_CONTROL, RAD_TT_CONTROL,
                  static_cast<uint8_t>(special_think_close ? RAD_TT_CONTROL : RAD_TT_NORMAL) };
    if (!special_think_close) {
        vb.tokens[4] = "<|unused|>";
        vb.types[4]  = RAD_TT_CONTROL;
    }
    for (int c = 0; c < 128; ++c) {
        vb.tokens.emplace_back(1, (char)c);
        vb.types.push_back(RAD_TT_NORMAL);
    }
    auto v = std::make_shared<Vocab>();
    CHECK_OK(v->load(std::move(vb)));
    return v;
}

constexpr int32_t kTokThinkClose = 4;

std::vector<int32_t> ascii_bytes_as_tokens(std::string_view s) {
    std::vector<int32_t> out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(5 + (int32_t)c);
    return out;
}

/* Parse SSE OpenAI / Anthropic / Responses stream chunks into assembled reasoning + content. */
struct SseAssembled {
    std::string reasoning;
    std::string content;
    std::string finish;
    std::vector<std::pair<std::string, std::string>> calls;
};

SseAssembled parse_openai_sse(const std::string& sse) {
    SseAssembled out;
    size_t pos = 0;
    while (pos < sse.size()) {
        size_t nl = sse.find('\n', pos);
        if (nl == std::string::npos) nl = sse.size();
        std::string line = sse.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = nl + 1;
        if (line.compare(0, 6, "data: ") != 0) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") continue;
        json j = json::parse(payload);
        if (!j.contains("choices") || j["choices"].empty()) continue;
        const json& ch = j["choices"][0];
        if (ch.contains("finish_reason") && !ch["finish_reason"].is_null())
            out.finish = ch["finish_reason"].get<std::string>();
        if (!ch.contains("delta") || !ch["delta"].is_object()) continue;
        const json& d = ch["delta"];
        if (d.contains("reasoning_content") && d["reasoning_content"].is_string())
            out.reasoning += d["reasoning_content"].get<std::string>();
        if (d.contains("content") && d["content"].is_string())
            out.content += d["content"].get<std::string>();
        if (d.contains("tool_calls") && d["tool_calls"].is_array()) {
            for (const json& tc : d["tool_calls"]) {
                const size_t idx = tc.value("index", (size_t)0);
                if (idx >= out.calls.size()) out.calls.resize(idx + 1);
                if (tc.contains("function")) {
                    const json& fn = tc["function"];
                    if (fn.contains("name") && fn["name"].is_string())
                        out.calls[idx].first += fn["name"].get<std::string>();
                    if (fn.contains("arguments") && fn["arguments"].is_string())
                        out.calls[idx].second += fn["arguments"].get<std::string>();
                }
            }
        }
    }
    return out;
}

SseAssembled parse_anthropic_sse(const std::string& sse) {
    SseAssembled out;
    size_t pos = 0;
    while (pos < sse.size()) {
        size_t nl = sse.find('\n', pos);
        if (nl == std::string::npos) nl = sse.size();
        std::string line = sse.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = nl + 1;
        if (line.compare(0, 6, "data: ") != 0) continue;
        json j = json::parse(line.substr(6));
        const std::string type = j.value("type", "");
        if (type == "content_block_delta" && j.contains("delta")) {
            const json& d = j["delta"];
            const std::string dt = d.value("type", "");
            if (dt == "thinking_delta") out.reasoning += d.value("thinking", "");
            else if (dt == "text_delta") out.content += d.value("text", "");
        }
    }
    return out;
}

SseAssembled parse_responses_sse(const std::string& sse) {
    SseAssembled out;
    size_t pos = 0;
    while (pos < sse.size()) {
        size_t nl = sse.find('\n', pos);
        if (nl == std::string::npos) nl = sse.size();
        std::string line = sse.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = nl + 1;
        if (line.compare(0, 6, "data: ") != 0) continue;
        json j = json::parse(line.substr(6));
        const std::string type = j.value("type", "");
        if (type == "response.reasoning_text.delta")
            out.reasoning += j.value("delta", "");
        else if (type == "response.output_text.delta")
            out.content += j.value("delta", "");
    }
    return out;
}

struct PreservingChatTemplate : FakeChatTemplate {
    std::vector<std::string> preserved;
    int apply(const json& messages, const json& tools, const ChatRenderOptions& opt,
              ChatRender* out, std::string* why) const override {
        const int rc = FakeChatTemplate::apply(messages, tools, opt, out, why);
        if (rc == RAD_OK) out->preserved_tokens = preserved;
        return rc;
    }
};

/* Minimal token-ID scheduler that pushes exact token IDs (blocking or manual streaming). */
struct TokenScheduler : IScheduler {
    std::vector<int32_t> reply_tokens;
    bool                 manual = false;
    std::mutex           mu;
    uint64_t             next_id = 1;
    std::vector<Sink*>   sinks;
    std::vector<std::thread> threads;

    ~TokenScheduler() { join_all(); }
    void join_all() {
        for (auto& t : threads) if (t.joinable()) t.join();
        threads.clear();
    }
    int64_t max_in_flight() const override { return 16; }
    uint64_t submit(Request&& r) override {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t id = next_id++;
        Sink* s = static_cast<Sink*>(r.sink);
        sinks.push_back(s);
        if (manual) return id;
        std::vector<int32_t> toks = reply_tokens;
        threads.emplace_back([s, toks = std::move(toks)]() {
            for (int32_t t : toks) {
                if (sink_cancelled(s)) { sink_finish(s, Finish::Cancelled); return; }
                if (!sink_push(s, t)) return;
            }
            sink_finish(s, Finish::Stop);
        });
        return id;
    }
    void cancel(uint64_t) override {}
    void reap(uint64_t) override {}
    server::SchedMetrics metrics() const override { return {}; }
};

struct TokenServerFixture {
    std::shared_ptr<const Vocab> vocab;
    TokenizerBridge              tok;
    PreservingChatTemplate       tmpl;
    TokenScheduler               sched;
    std::unique_ptr<Server>      srv;

    explicit TokenServerFixture(bool special_think_close, bool starts_open = true,
                                bool with_tools = false)
        : vocab(make_qwen4_like_vocab(special_think_close)), tok(vocab) {
        tmpl.think_open        = "<think>";
        tmpl.think_close       = "</think>";
        tmpl.think_starts_open = starts_open;
        tmpl.preserved         = { "<think>", "</think>" };
        std::shared_ptr<const rad::ReplyParser> rp = make_qwen_parser(starts_open, with_tools);
        tmpl.real_parser = std::make_shared<ReplyParserBridge>(rp);

        Deps deps;
        deps.sched = &sched;
        deps.tok   = &tok;
        deps.chat  = &tmpl;
        ServerOptions opt;
        opt.model_id = "qwen4-test";
        opt.max_seqs = 4;
        opt.max_ctx  = 4096;
        srv = std::make_unique<Server>(deps, opt);
    }

    ~TokenServerFixture() {
        sched.join_all();
        srv.reset();
    }

    HttpResponse post_blocking(const char* path, const std::string& body,
                               const std::vector<int32_t>& tokens) {
        sched.manual = false;
        sched.reply_tokens = tokens;
        HttpResponse res = srv->router().call("POST", path, body);
        sched.join_all();
        return res;
    }

    std::string post_stream(const char* path, const std::string& body,
                            const std::vector<int32_t>& tokens, size_t chunk_toks = 1) {
        sched.manual = true;
        HttpResponse res = srv->router().call("POST", path, body);
        sched.manual = false;
        CHECK_EQ(res.status, 200);
        if (!res.streaming()) return res.body;
        Sink* s = nullptr;
        {
            std::lock_guard<std::mutex> lk(sched.mu);
            s = sched.sinks.back();
        }
        std::string out, c;
        res.next(c);
        out += c;
        for (size_t i = 0; i < tokens.size(); i += chunk_toks) {
            const size_t end = std::min(tokens.size(), i + chunk_toks);
            for (size_t k = i; k < end; ++k) sink_push(s, tokens[k]);
            c.clear();
            res.next(c);
            out += c;
        }
        sink_finish(s, Finish::Stop);
        for (int k = 0; k < 64; ++k) {
            c.clear();
            const bool more = res.next(c);
            out += c;
            if (!more) break;
        }
        res.on_close(true);
        return out;
    }
};

}  /* namespace */

/* 1. Normal closes (including Qwen4 tight close without newlines, empty think block, contractions)
 *    close cleanly with zero extra lookahead latency when not inside code/quotes/fence. */
TEST(normal_and_tight_closes_zero_lookahead) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    {
        const ReplyMessage m = check_all_splits(*p, "Plan carefully.\n</think>\n\nAnswer is 42.");
        CHECK_EQ(m.reasoning, "Plan carefully.\n");
        CHECK_EQ(m.content, "Answer is 42.");
    }
    /* Qwen4 tight close: no newline before or after `</think>` (observed in Pi turns 9 & 11). */
    {
        const ReplyMessage m = check_all_splits(
            *p, "Focus on the task.</think>Now let me check the turn log structure:");
        CHECK_EQ(m.reasoning, "Focus on the task.");
        CHECK_EQ(m.content, "Now let me check the turn log structure:");
    }
    /* Empty think blocks. */
    {
        auto p_exp = make_qwen_parser(/*starts_open=*/false);
        const ReplyMessage m1 = check_all_splits(*p_exp, "<think></think>Answer");
        CHECK_EQ(m1.reasoning, "");
        CHECK_EQ(m1.content, "Answer");
        const ReplyMessage m2 = check_all_splits(*p_exp, "<think>\n</think>\nAnswer");
        CHECK_EQ(m2.reasoning, "");
        CHECK_EQ(m2.content, "Answer");
    }
    /* English contractions & possessives on the same line must NOT open a single-quote span. */
    {
        const ReplyMessage m = check_all_splits(
            *p, "It's fine; don't touch users' files.</think>Actual answer.");
        CHECK_EQ(m.reasoning, "It's fine; don't touch users' files.");
        CHECK_EQ(m.content, "Actual answer.");
    }
    /* Zero lookahead when not inside code/quotes/fence: feeding `Hello\n</think>\n\n` immediately
     * closes reasoning without waiting for any answer token! */
    {
        auto s = p->open();
        std::vector<ReplyEvent> ev;
        s->feed("Hello\n</think>\n\n", &ev);
        CHECK(!s->in_reasoning());
        CHECK_EQ(s->message().reasoning, "Hello\n");
        CHECK_EQ(s->held().delimiter, (size_t)0);
    }
}

/* 2. Real-world Pi `bb6a07ed` Turns 9 & 11 reproductions (inline backticks + regex + fenced code
 *    block + tight real close) must NOT prematurely close reasoning! */
TEST(pi_turns_9_and_11_exact_repro) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    const std::string turn9 =
        "2. `extract_prose(text)`: strips fenced code blocks ```...```, inline `code`, "
        "`<tool_call>...</tool_call>`, `<think>...</think>`.\n\n"
        "3. `detect_script_leak(text)`: check script.\n"
        "    text = re.sub(r\"<think>.*?</think>\", \" \", text, flags=re.DOTALL|re.I)\n"
        "Focus on the task.</think>Now let me check the turn log structure and pytest availability:";
    const ReplyMessage m9 = check_all_splits(*p, turn9);
    CHECK(m9.reasoning.find("`<think>...</think>`.") != std::string::npos);
    CHECK(m9.reasoning.find("re.sub(r\"<think>.*?</think>\"") != std::string::npos);
    CHECK(m9.reasoning.find("Focus on the task.") != std::string::npos);
    CHECK_EQ(m9.content, "Now let me check the turn log structure and pytest availability:");

    const std::string turn11 =
        "```python\n"
        "_TOOL_CALL_RE = re.compile(r\"<tool_call>.*?(?:</tool_call>|\\Z)\", re.DOTALL|re.IGNORECASE)\n"
        "_THINK_RE = re.compile(r\"<think>.*?(?:</think>|\\Z)\", re.DOTALL|re.IGNORECASE)\n"
        "```\n\n"
        "Also strip tilde fences? Skip.\n\n"
        "Now let me write it all.</think>I now have the full picture. Let me create `multilingual_probes.py`:";
    const ReplyMessage m11 = check_all_splits(*p, turn11);
    CHECK(m11.reasoning.find("_THINK_RE = re.compile(r\"<think>.*?(?:</think>|\\Z)\"") != std::string::npos);
    CHECK(m11.reasoning.find("Now let me write it all.") != std::string::npos);
    CHECK_EQ(m11.content, "I now have the full picture. Let me create `multilingual_probes.py`:");
}

/* 3. Inline backticks, double/triple backticks, quotes, regexes, and fenced code blocks. */
TEST(code_spans_quotes_regexes_and_fences) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    {
        const ReplyMessage m = check_all_splits(
            *p, "Mention `</think>`, `` `</think>` ``, and ```</think>``` inline.\n</think>\n\nDone.");
        CHECK_EQ(m.reasoning, "Mention `</think>`, `` `</think>` ``, and ```</think>``` inline.\n");
        CHECK_EQ(m.content, "Done.");
    }
    /* Back-to-back literal close immediately followed by real close. */
    {
        const ReplyMessage m = check_all_splits(*p, "See `</think>`</think>Answer");
        CHECK_EQ(m.reasoning, "See `</think>`");
        CHECK_EQ(m.content, "Answer");
    }
    /* Closed inline code span right before real close. */
    {
        const ReplyMessage m = check_all_splits(*p, "Check `foo`</think>Answer");
        CHECK_EQ(m.reasoning, "Check `foo`");
        CHECK_EQ(m.content, "Answer");
    }
    /* Double/single quotes, Python raw/format prefixes, escaped quotes. */
    {
        const ReplyMessage m = check_all_splits(
            *p,
            "Try \"</think>\", '</think>', r'<think>.*?</think>', rf\"<think>.*?</think>\", "
            "and \"a \\\"</think>\\\" b\".\n</think>\n\nResult.");
        CHECK(m.reasoning.find("r'<think>.*?</think>'") != std::string::npos);
        CHECK(m.reasoning.find("rf\"<think>.*?</think>\"") != std::string::npos);
        CHECK_EQ(m.content, "Result.");
    }
    /* Fenced code blocks: quoted Python, XML single-line, XML multi-line bare `</think>`, tilde fence. */
    {
        const ReplyMessage m = check_all_splits(
            *p,
            "```python\nPAT = \"</think>\"\n```\n"
            "```xml\n<think>hello</think>\n```\n"
            "```\n<think>\nhello\n</think>\n```\n"
            "~~~\nPAT2 = '</think>'\n~~~\n"
            "All checked.\n</think>\n\nFinal answer.");
        CHECK(m.reasoning.find("PAT = \"</think>\"") != std::string::npos);
        CHECK(m.reasoning.find("<think>hello</think>") != std::string::npos);
        CHECK(m.reasoning.find("PAT2 = '</think>'") != std::string::npos);
        CHECK_EQ(m.content, "Final answer.");
    }
    /* Closed fence immediately followed by real close (no newline after closing ```). */
    {
        const ReplyMessage m = check_all_splits(*p, "```python\nx = 1\n```</think>Final.");
        CHECK_EQ(m.reasoning, "```python\nx = 1\n```");
        CHECK_EQ(m.content, "Final.");
    }
    /* Backtick span starting at column 0 inside a fenced code block (must not be masked by
     * fence-close run tracking when fewer than fence_len backticks appear). */
    {
        const ReplyMessage m = check_all_splits(
            *p, "```markdown\n`</think>` is a tag\nmore lines...\n```\n</think>\n\nKept.");
        CHECK(m.reasoning.find("`</think>` is a tag") != std::string::npos);
        CHECK_EQ(m.content, "Kept.");
    }
}

/* 4. Hostile unclosed-delimiter traps: an unclosed backtick, quote, or fence MUST NEVER trap a
 *    genuine `</think>`! */
TEST(hostile_unclosed_delimiters_never_trap_real_close) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    {
        const ReplyMessage m = check_all_splits(*p, "Let's check `foo\n\n</think>\n\nActual answer");
        CHECK_EQ(m.reasoning, "Let's check `foo\n\n");
        CHECK_EQ(m.content, "Actual answer");
    }
    {
        const ReplyMessage m = check_all_splits(*p, "Let's check `foo </think>\n\nActual answer");
        CHECK_EQ(m.reasoning, "Let's check `foo ");
        CHECK_EQ(m.content, "Actual answer");
    }
    {
        const ReplyMessage m = check_all_splits(*p, "Let's check `foo </think>");
        CHECK_EQ(m.reasoning, "Let's check `foo ");
        CHECK_EQ(m.content, "");
    }
    {
        const ReplyMessage m1 = check_all_splits(*p, "Say \"hello\n\n</think>\n\nActual answer");
        CHECK_EQ(m1.reasoning, "Say \"hello\n\n");
        CHECK_EQ(m1.content, "Actual answer");
        const ReplyMessage m2 = check_all_splits(*p, "Say \"hello </think>\n\nActual answer");
        CHECK_EQ(m2.reasoning, "Say \"hello ");
        CHECK_EQ(m2.content, "Actual answer");
    }
    {
        const ReplyMessage m1 = check_all_splits(*p, "```python\nx = 1\n</think>\n\nActual answer");
        CHECK_EQ(m1.reasoning, "```python\nx = 1\n");
        CHECK_EQ(m1.content, "Actual answer");

        const ReplyMessage m2 = check_all_splits(*p, "```python\nx = 1\n</think>\nActual answer");
        CHECK_EQ(m2.reasoning, "```python\nx = 1\n");
        CHECK_EQ(m2.content, "Actual answer");

        const ReplyMessage m3 = check_all_splits(*p, "```python\nx = 1</think>Actual answer");
        CHECK_EQ(m3.reasoning, "```python\nx = 1");
        CHECK_EQ(m3.content, "Actual answer");
    }
    /* Unclosed fence where the answer itself starts with a fenced Python code block! */
    {
        const ReplyMessage m = check_all_splits(
            *p, "```python\nx = 1\n</think>\n\n```python\ndef f(): return 42\n```");
        CHECK_EQ(m.reasoning, "```python\nx = 1\n");
        CHECK_EQ(m.content, "```python\ndef f(): return 42\n```");
    }
}

/* 5. Tool call immediately after `</think>` (after earlier backticked `</think>` in reasoning). */
TEST(tool_call_right_after_think_close) {
    auto p = make_qwen_parser(/*starts_open=*/true, /*with_tools=*/true);
    const std::string reply =
        "mention `</think>` here</think><tool_call>\n"
        "<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    const ReplyMessage m = check_all_splits(*p, reply);
    CHECK_EQ(m.reasoning, "mention `</think>` here");
    CHECK_EQ(m.content, "");
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "weather");
    CHECK_EQ(m.calls[0].arguments, "{\"city\":\"Paris\"}");
    CHECK(m.calls[0].closed);
}

/* 6. Layer 1 Token-ID Gate unit test on `ReplyStream`:
 *    Ordinary BPE sub-tokens spelling `</think>` (even in bare prose without backticks/quotes)
 *    NEVER close reasoning when `token_gate_on` is enabled; only registered genuine close-token
 *    offsets close! */
TEST(reply_stream_token_id_gate) {
    auto p = make_qwen_parser(/*starts_open=*/true);
    const std::string reply =
        "The </think> marker ends reasoning.\n</think>\n\nVisible answer.";
    const size_t real_pos = reply.rfind("</think>");
    REQUIRE(real_pos != std::string::npos);
    const std::vector<size_t> ends = { real_pos + 8 };

    const ReplyMessage m = check_all_splits(*p, reply, &ends);
    CHECK_EQ(m.reasoning, "The </think> marker ends reasoning.\n");
    CHECK_EQ(m.content, "Visible answer.");

    {
        auto s = p->open();
        s->set_think_close_token_gate(true);
        s->feed("Only bare </think> in prose.", nullptr);
        s->finish(nullptr);
        CHECK(s->in_reasoning());
        CHECK_EQ(s->message().reasoning, "Only bare </think> in prose.");
        CHECK_EQ(s->message().content, "");
    }
}

/* 7. Detokenizer single-token `defer_stops_until_token` & `track_think_close_token`:
 *    - Ordinary BPE bytes spelling `</think>` must NOT arm stop strings and must NOT record a
 *      close-end offset.
 *    - Genuine special token `4` (`</think>`) arms stop strings and records the EXACT emitted
 *      byte-end offset EVEN WHEN a stop string (`">END"`) causes `Detokenizer` to hold `">"` in
 *      `pending_` across token boundaries! */
TEST(detokenizer_token_gate_and_stop_holdback) {
    auto v = make_qwen4_like_vocab(/*special_think_close=*/true);
    Detokenizer d(v, { ">END", "STOP" }, /*render_special=*/false, { "<think>", "</think>" });
    d.track_think_close_token(kTokThinkClose);
    d.defer_stops_until_token(kTokThinkClose);

    std::string emitted;
    std::vector<size_t> close_ends;
    auto push_tok = [&](int32_t t) {
        emitted += d.push(t);
        d.take_think_close_ends(&close_ends);
    };

    for (int32_t t : ascii_bytes_as_tokens("prose </think>STOP still thinking\n")) push_tok(t);
    CHECK(!d.stopped());
    CHECK(close_ends.empty());

    push_tok(kTokThinkClose);
    CHECK(!d.stopped());
    for (int32_t t : ascii_bytes_as_tokens("Answer")) push_tok(t);
    REQUIRE_EQ(close_ends.size(), (size_t)1);
    const size_t expected_end = std::string("prose </think>STOP still thinking\n</think>").size();
    CHECK_EQ(close_ends[0], expected_end);
    CHECK_EQ(emitted.substr(close_ends[0] - 8, 8), std::string("</think>"));

    for (int32_t t : ascii_bytes_as_tokens("STOPignored")) push_tok(t);
    CHECK(d.stopped());
    CHECK_EQ(d.stop_hit(), std::string("STOP"));
    CHECK_EQ(emitted, std::string("prose </think>STOP still thinking\n</think>Answer"));
}

/* 8. End-to-end HTTP Server test (single-token special `</think>` model, Qwen4-like):
 *    Verifies 100% parity between:
 *      - Non-streaming `/v1/chat/completions`
 *      - Streaming OpenAI `/v1/chat/completions` (1-token and multi-token drains)
 *      - Streaming Anthropic `/v1/messages`
 *      - Streaming Responses `/v1/responses`
 *    Covers BOTH:
 *      (a) Ordinary BPE `</think>` in bare prose AND backticks (Layer 1 token-ID gate)
 *      (b) Special token `4` accidentally emitted inside `` `</think>` `` (Layer 2 guard!) */
TEST(server_e2e_single_special_token_streaming_and_blocking) {
    TokenServerFixture f(/*special_think_close=*/true, /*starts_open=*/true, /*with_tools=*/true);

    std::vector<int32_t> toks;
    auto add_bpe = [&](std::string_view s) {
        auto v = ascii_bytes_as_tokens(s);
        toks.insert(toks.end(), v.begin(), v.end());
    };
    add_bpe("Wait: bare </think> and `");
    toks.push_back(kTokThinkClose);
    add_bpe("` and re.compile(r\"<think>.*?</think>\")\nFocus.");
    toks.push_back(kTokThinkClose);
    add_bpe("Here is the answer.");

    const std::string want_r =
        "Wait: bare </think> and `</think>` and re.compile(r\"<think>.*?</think>\")\nFocus.";
    const std::string want_c = "Here is the answer.";

    {
        HttpResponse res = f.post_blocking(
            "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512})",
            toks);
        REQUIRE_EQ(res.status, 200);
        json j = json::parse(res.body);
        const json& msg = j["choices"][0]["message"];
        CHECK_EQ(msg["reasoning_content"].get<std::string>(), want_r);
        CHECK_EQ(msg["content"].get<std::string>(), want_c);
    }
    for (size_t step : { (size_t)1, (size_t)5 }) {
        const std::string sse = f.post_stream(
            "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512,"stream":true})",
            toks, step);
        const SseAssembled got = parse_openai_sse(sse);
        CHECK_EQ(got.reasoning, want_r);
        CHECK_EQ(got.content, want_c);
        CHECK_EQ(got.finish, std::string("stop"));
    }
    {
        const std::string sse = f.post_stream(
            "/v1/messages",
            R"({"model":"qwen4-test","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"hi"}]})",
            toks, 1);
        const SseAssembled got = parse_anthropic_sse(sse);
        CHECK_EQ(got.reasoning, want_r);
        CHECK_EQ(got.content, want_c);
    }
    {
        const std::string sse = f.post_stream(
            "/v1/responses",
            R"({"model":"qwen4-test","max_output_tokens":512,"stream":true,"input":"hi"})",
            toks, 1);
        const SseAssembled got = parse_responses_sse(sse);
        CHECK_EQ(got.reasoning, want_r);
        CHECK_EQ(got.content, want_c);
    }
}

/* 9. End-to-end HTTP Server test for multi-token BPE `think_close` models (no single special token
 *    ID, e.g. Ripple-65B): Layer 2 protects backticks/regexes/fences while closing cleanly on real
 *    `</think>` and hostile unclosed delimiters in BOTH streaming and non-streaming! */
TEST(server_e2e_multitoken_bpe_model) {
    TokenServerFixture f(/*special_think_close=*/false, /*starts_open=*/true);

    const std::string reply =
        "Note `</think>` and re.compile(r\"<think>.*?</think>\") and:\n"
        "```python\nPAT = \"</think>\"\n```\n"
        "Let's check `unclosed\n\n</think>\n\nMulti-token answer.";
    const std::vector<int32_t> toks = ascii_bytes_as_tokens(reply);
    const std::string want_r =
        "Note `</think>` and re.compile(r\"<think>.*?</think>\") and:\n"
        "```python\nPAT = \"</think>\"\n```\n"
        "Let's check `unclosed\n\n";
    const std::string want_c = "Multi-token answer.";

    HttpResponse res = f.post_blocking(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512})",
        toks);
    REQUIRE_EQ(res.status, 200);
    json j = json::parse(res.body);
    CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].get<std::string>(), want_r);
    CHECK_EQ(j["choices"][0]["message"]["content"].get<std::string>(), want_c);

    const std::string sse = f.post_stream(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512,"stream":true})",
        toks, 2);
    const SseAssembled got = parse_openai_sse(sse);
    CHECK_EQ(got.reasoning, want_r);
    CHECK_EQ(got.content, want_c);
}

/* 10. TTC `ttc_has_closed_think` and `ttc_strip_think` guard backticked/quoted/fenced `</think>`
 *     while never trapping unclosed delimiters. */
TEST(ttc_think_close_code_guard) {
    CHECK(!ttc_has_closed_think("<think>mention `</think>` here without real close"));
    CHECK(!ttc_has_closed_think("<think>re.compile(r\"<think>.*?(?:</think>|\\Z)\")"));
    CHECK(!ttc_has_closed_think("<think>```python\nPAT = \"</think>\"\n```"));

    CHECK(ttc_has_closed_think("<think>mention `</think>` here</think>Answer"));
    CHECK(ttc_has_closed_think("<think>Let's check `foo\n\n</think>\n\nActual answer"));
    CHECK(ttc_has_closed_think("<think>```python\nx = 1\n</think>\n\nActual answer"));

    CHECK_EQ(ttc_strip_think("<think>mention `</think>` here\n</think>\nAnswer"),
             std::string("\nAnswer"));
    CHECK_EQ(ttc_strip_think("mention `</think>` here</think>Tight answer"),
             std::string("Tight answer"));
    CHECK_EQ(ttc_strip_think("<think>Let's check `foo\n\n</think>\n\nActual answer"),
             std::string("\n\nActual answer"));
    /* Opus P0 / Neon P2-9: literal `<think>` inside backticks/quotes must not discard tail, and
     * `<think>```\n</think>\n``` ` matches chatparse's `at_line_start = true` after `<think>`. */
    CHECK_EQ(ttc_strip_think("Use `<think>` to open and `</think>` to close."),
             std::string("Use `<think>` to open and `</think>` to close."));
    CHECK_EQ(ttc_strip_think("re.compile(r\"<think>.*?</think>\")"),
             std::string("re.compile(r\"<think>.*?</think>\")"));
    CHECK(ttc_has_closed_think("Use `<think>` to open and `</think>` to close."));
    CHECK(!ttc_has_closed_think("<think>```\n</think>\n```\nstill thinking"));
    CHECK_EQ(ttc_strip_think("<think>```\n</think>\n```\n</think>Done"), std::string("Done"));
}

/* 11. Neon P0-1 breaker: Detokenizer persistent `arm_floor_` across `pending_` holdback.
 *     When reasoning ends with `"\n\n"` + `</think>` and a longer stop string (`"\n\n</think>STOP"`)
 *     keeps `"\n\n</think>"` in `pending_`, the NEXT token must NOT match `"\n\n"` BEFORE
 *     `</think>`! A later `"\n\n"` AFTER `</think>` MUST stop cleanly. */
TEST(detokenizer_arm_floor_survives_pending_holdback) {
    auto v = make_qwen4_like_vocab(/*special_think_close=*/true);
    Detokenizer d(v, { "\n\n", "\n\n</think>STOP" }, /*render_special=*/false,
                  { "<think>", "</think>" });
    d.track_think_close_token(kTokThinkClose);
    d.defer_stops_until_token(kTokThinkClose);

    std::string emitted;
    std::vector<size_t> close_ends;
    auto push_tok = [&](int32_t t) {
        emitted += d.push(t);
        d.take_think_close_ends(&close_ends);
    };

    for (int32_t t : ascii_bytes_as_tokens("done.\n\n")) push_tok(t);
    push_tok(kTokThinkClose);
    CHECK(!d.stopped());
    /* Prove `"\n\n</think>"` is genuinely held in `pending_` as a proper prefix of `"\n\n</think>STOP"`. */
    CHECK_EQ(emitted, std::string("done."));
    CHECK(close_ends.empty());
    /* Next token "Hello" arrives while `"\n\n</think>"` is still in `pending_`: must NOT match
     * the pre-arm `"\n\n"`! */
    for (int32_t t : ascii_bytes_as_tokens("Hello world")) push_tok(t);
    CHECK(!d.stopped());
    REQUIRE_EQ(close_ends.size(), (size_t)1);
    CHECK_EQ(close_ends[0], std::string("done.\n\n</think>").size());

    /* Now a post-`</think>` `"\n\n"` fires cleanly! */
    for (int32_t t : ascii_bytes_as_tokens("\n\nTrailing")) push_tok(t);
    CHECK(d.stopped());
    CHECK_EQ(d.stop_hit(), std::string("\n\n"));
    CHECK_EQ(emitted, std::string("done.\n\n</think>Hello world"));
}

/* 12. Neon P1-4, P1-5, P1-6 breakers: backslash escape teleportation & newline-crossing,
 *     math primes / UTF-8 / code-span possessives / inch marks, and triple-quoted/backticked
 *     strings inside fenced code blocks. */
TEST(adversarial_escapes_prose_apostrophes_and_fenced_quotes) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    /* Neon P1-4a: backslash before `</think>` must NOT teleport onto the closing quote! */
    {
        const ReplyMessage m = check_all_splits(
            *p, "Regex: r\"\\</think>\" and sed 's/\\</think>//'.\n</think>\n\nFixed.");
        CHECK_EQ(m.reasoning, "Regex: r\"\\</think>\" and sed 's/\\</think>//'.\n");
        CHECK_EQ(m.content, "Fixed.");
    }
    /* Neon P1-4b: trailing `\` before `\n` must NEVER let quote lookahead cross a newline! */
    {
        const ReplyMessage m = check_all_splits(
            *p, "Unclosed \"foo </think>\\\nThe \"answer\" is here.");
        CHECK_EQ(m.reasoning, "Unclosed \"foo ");
        CHECK_EQ(m.content, "\\\nThe \"answer\" is here.");
    }
    /* Neon P1-5: math primes, code-span possessives, UTF-8 possessives, inch marks must NEVER
     * trap a genuine tight `</think>` followed by contractions/quotes! */
    {
        const ReplyMessage m1 = check_all_splits(
            *p, "Since f'(x) = 2x, we are done.</think>Here's the answer.");
        CHECK_EQ(m1.reasoning, "Since f'(x) = 2x, we are done.");
        CHECK_EQ(m1.content, "Here's the answer.");

        const ReplyMessage m2 = check_all_splits(
            *p, "The `count`'s value is 42.</think>It's 42.");
        CHECK_EQ(m2.reasoning, "The `count`'s value is 42.");
        CHECK_EQ(m2.content, "It's 42.");

        const ReplyMessage m3 = check_all_splits(
            *p, "Jos\xC3\xA9's age is 30.</think>It's 30.");
        CHECK_EQ(m3.reasoning, "Jos\xC3\xA9's age is 30.");
        CHECK_EQ(m3.content, "It's 30.");

        const ReplyMessage m4 = check_all_splits(
            *p, "The board is 5\" wide.</think>The answer is \"5 inches\".");
        CHECK_EQ(m4.reasoning, "The board is 5\" wide.");
        CHECK_EQ(m4.content, "The answer is \"5 inches\".");
    }
    /* Neon P1-6: triple-quoted Python string and unclosed backtick inside a fenced code block
     * must NOT shadow `in_fence`! */
    {
        const ReplyMessage m1 = check_all_splits(
            *p, "```python\ntext = \"\"\"<think>foo</think>\nbar\"\"\"\n```\n</think>\n\nClean.");
        CHECK(m1.reasoning.find("text = \"\"\"<think>foo</think>") != std::string::npos);
        CHECK_EQ(m1.content, "Clean.");

        const ReplyMessage m2 = check_all_splits(
            *p, "```markdown\nExample: `</think>\n```\n</think>\n\nClean2.");
        CHECK(m2.reasoning.find("Example: `</think>") != std::string::npos);
        CHECK_EQ(m2.content, "Clean2.");
    }
}

/* 13. Neon P0-2 & Opus P2 replay/framing breakers:
 *     - Nested `ThinkCloseLook` inside replay (`again`)
 *     - Two token-gated closes back-to-back within the 48-byte lookahead window
 *     - Framed format (`message_open` dropped by `fr_drop`) with `token_gate_on = true`! */
TEST(nested_replay_and_framed_token_gate_offsets) {
    /* Nested lookahead inside replay. */
    {
        auto p = make_qwen_parser(/*starts_open=*/true);
        const std::string reply =
            "```\nfoo </think> bar \"</think> x\n```\n</think>\nAnswer.";
        const ReplyMessage m = check_all_splits(*p, reply);
        CHECK_EQ(m.content, "Answer.");
    }
    /* Two special close tokens back-to-back within 48 bytes: first inside backticks (kept by
     * Layer 2), second immediately after closing backtick (closes via Layer 1 + Layer 2!). */
    {
        auto p = make_qwen_parser(/*starts_open=*/true);
        const std::string reply = "See `</think>`</think>Final.";
        const size_t pos1 = reply.find("</think>");
        const size_t pos2 = reply.rfind("</think>");
        REQUIRE(pos1 != pos2);
        const std::vector<size_t> ends = { pos1 + 8, pos2 + 8 };
        const ReplyMessage m = check_all_splits(*p, reply, &ends);
        CHECK_EQ(m.reasoning, "See `</think>`");
        CHECK_EQ(m.content, "Final.");
    }
    /* Framed format (`message_open` header dropped before `</think>`) with token gate on! */
    {
        ChatFormat f;
        f.name                = "framed_think_test";
        f.message_open        = "<|msg|>";
        f.reasoning_open      = "<think>";
        f.reasoning_close     = "</think>";
        f.reasoning_in_prompt = ChatThink::Never;
        auto p = rad_chattest::make_parser(f, "");
        const std::string reply =
            "<|msg|><think>bare </think> literal</think>Answer after frame.";
        const size_t real_pos = reply.rfind("</think>");
        REQUIRE(real_pos != std::string::npos);
        const std::vector<size_t> ends = { real_pos + 8 };
        const ReplyMessage m = check_all_splits(*p, reply, &ends);
        CHECK_EQ(m.reasoning, "bare </think> literal");
        CHECK_EQ(m.content, "Answer after frame.");
    }
}

/* 14. Neon P0-3 & Opus P1-3 breakers:
 *     - `resolve_think_close_token` accepts dedicated `RAD_TT_CONTROL` / `RAD_TT_USER_DEFINED`
 *       tokens (even when `think_close` has surrounding whitespace), and rejects ordinary
 *       `RAD_TT_NORMAL` tokens and multi-token BPE markers.
 *     - A non-tracking `IDetokenizer` (`tracks_think_close_token() == false`) safely disables
 *       Layer 1 token gating so it can never trap reasoning. */
TEST(resolve_think_close_token_and_nontracking_detok_fallback) {
    /* Control token accepted (with or without surrounding whitespace). */
    {
        auto v = make_qwen4_like_vocab(/*special_think_close=*/true);
        TokenizerBridge tb(v);
        CHECK_EQ(resolve_think_close_token(&tb, "</think>"), kTokThinkClose);
        CHECK_EQ(resolve_think_close_token(&tb, "\n</think>\n\n"), kTokThinkClose);
    }
    /* Multi-token BPE rejected (-1). */
    {
        auto v = make_qwen4_like_vocab(/*special_think_close=*/false);
        TokenizerBridge tb(v);
        CHECK_EQ(resolve_think_close_token(&tb, "</think>"), -1);
    }
    /* Ordinary RAD_TT_NORMAL single token rejected (-1), RAD_TT_USER_DEFINED accepted! */
    {
        VocabBuild vb;
        vb.kind = RAD_TOK_BPE;
        vb.bos = 1; vb.eos = 2; vb.unk = 0;
        vb.tokens = { "<unk>", "<bos>", "<eos>", "---", "</think>" };
        vb.types  = { RAD_TT_UNKNOWN, RAD_TT_CONTROL, RAD_TT_CONTROL,
                      RAD_TT_NORMAL, RAD_TT_USER_DEFINED };
        auto v = std::make_shared<Vocab>();
        REQUIRE_OK(v->load(std::move(vb)));
        TokenizerBridge tb(v);
        CHECK_EQ(resolve_think_close_token(&tb, "---"), -1);
        CHECK_EQ(resolve_think_close_token(&tb, "</think>"), 4);
    }
    /* Non-tracking IDetokenizer fallback: even with a single special `</think>` token in the
     * tokenizer, if `detokenizer()` returns `tracks_think_close_token() == false`, Server disables
     * Layer 1 and still parses cleanly via Layer 2 without trapping! */
    {
        struct NonTrackingTok final : ITokenizer {
            TokenizerBridge base;
            explicit NonTrackingTok(std::shared_ptr<const Vocab> v) : base(std::move(v)) {}
            struct PlainDetok final : IDetokenizer {
                std::unique_ptr<IDetokenizer> inner;
                explicit PlainDetok(std::unique_ptr<IDetokenizer> d) : inner(std::move(d)) {}
                std::string push(int32_t t) override { return inner->push(t); }
                std::string flush() override { return inner->flush(); }
                /* tracks_think_close_token() intentionally stays false! */
            };
            std::vector<int32_t> encode(const std::string& t, bool a, bool p) const override {
                return base.encode(t, a, p);
            }
            std::string decode(const std::vector<int32_t>& ids) const override {
                return base.decode(ids);
            }
            int32_t eos() const override { return base.eos(); }
            int32_t bos() const override { return base.bos(); }
            std::string token_bytes(int32_t id) const override { return base.token_bytes(id); }
            std::string reply_bytes(int32_t id) const override { return base.reply_bytes(id); }
            bool is_special_or_added_token(int32_t id) const override {
                return base.is_special_or_added_token(id);
            }
            std::unique_ptr<IDetokenizer> detokenizer(
                const std::vector<std::string>& stops,
                const std::vector<std::string>& preserved) const override {
                return std::make_unique<PlainDetok>(base.detokenizer(stops, preserved));
            }
        };
        auto v = make_qwen4_like_vocab(/*special_think_close=*/true);
        NonTrackingTok tok(v);
        PreservingChatTemplate tmpl;
        tmpl.think_open = "<think>";
        tmpl.think_close = "</think>";
        tmpl.think_starts_open = true;
        tmpl.preserved = { "<think>", "</think>" };
        tmpl.real_parser = std::make_shared<ReplyParserBridge>(make_qwen_parser(/*starts_open=*/true));
        TokenScheduler sched;
        Deps deps;
        deps.sched = &sched;
        deps.tok   = &tok;
        deps.chat  = &tmpl;
        ServerOptions opt;
        opt.model_id = "qwen4-nontrack";
        opt.max_seqs = 4;
        opt.max_ctx  = 4096;
        Server srv(deps, opt);

        std::vector<int32_t> toks = ascii_bytes_as_tokens("mention `</think>` here");
        toks.push_back(kTokThinkClose);
        auto tail = ascii_bytes_as_tokens("Answer.");
        toks.insert(toks.end(), tail.begin(), tail.end());
        sched.reply_tokens = toks;

        HttpResponse res = srv.router().call(
            "POST", "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":256})");
        sched.join_all();
        REQUIRE_EQ(res.status, 200);
        json j = json::parse(res.body);
        CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].get<std::string>(),
                 std::string("mention `</think>` here"));
        CHECK_EQ(j["choices"][0]["message"]["content"].get<std::string>(),
                 std::string("Answer."));
    }
}

/* 15. Round-2 P1-1 & P2-1 breakers: math primes (`f'(x)`, `y''(t)`), single-letter & symbol
 *     possessives (`f's`, `C++'s`, `**foo**'s`, `$x$'s`, `"x"'s`), Python triple quotes `"""`
 *     before JSON, Rust lifetimes (`&'a T`, `<'static>`), and byte-48 contraction fail-open. */
TEST(r2_p1_1_prose_primes_triple_quotes_rust_lifetimes) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    /* Math primes (`f'(x)` with `'2x'` and `users'`, `y''(t)` with `'cos(t)'`). */
    {
        const ReplyMessage m1 = check_all_splits(
            *p, "Since f'(x) = 2x, we are done.</think>The result is '2x'.");
        CHECK_EQ(m1.reasoning, "Since f'(x) = 2x, we are done.");
        CHECK_EQ(m1.content, "The result is '2x'.");

        const ReplyMessage m2 = check_all_splits(
            *p, "Since f'(x) = 2x, we are done.</think>The users' answer is 2x.");
        CHECK_EQ(m2.reasoning, "Since f'(x) = 2x, we are done.");
        CHECK_EQ(m2.content, "The users' answer is 2x.");

        const ReplyMessage m3 = check_all_splits(
            *p, "Since y''(t) = -y(t).</think>The solution is 'cos(t)'.");
        CHECK_EQ(m3.reasoning, "Since y''(t) = -y(t).");
        CHECK_EQ(m3.content, "The solution is 'cos(t)'.");
    }
    /* Python triple-quote `"""` in prose before JSON answer (and real `"""</think>"""` still guarded). */
    {
        const ReplyMessage m1 = check_all_splits(
            *p, "In Python, use \"\"\" for docstrings.</think>{\"answer\": 42}");
        CHECK_EQ(m1.reasoning, "In Python, use \"\"\" for docstrings.");
        CHECK_EQ(m1.content, "{\"answer\": 42}");

        const ReplyMessage m2 = check_all_splits(
            *p, "s = \"\"\"<think>x</think>\"\"\"\n</think>{\"answer\": 42}");
        CHECK_EQ(m2.reasoning, "s = \"\"\"<think>x</think>\"\"\"\n");
        CHECK_EQ(m2.content, "{\"answer\": 42}");
    }
    /* Rust lifetimes (`&'a T`, `<'static>`) and symbol/single-letter possessives. */
    {
        const ReplyMessage m1 = check_all_splits(
            *p, "In Rust, &'a str borrows data.</think>Use 'static.");
        CHECK_EQ(m1.reasoning, "In Rust, &'a str borrows data.");
        CHECK_EQ(m1.content, "Use 'static.");

        const ReplyMessage m2 = check_all_splits(
            *p, "Check **C++**'s model and r's value.</think>Use 'move'.");
        CHECK_EQ(m2.reasoning, "Check **C++**'s model and r's value.");
        CHECK_EQ(m2.content, "Use 'move'.");

        const ReplyMessage m3 = check_all_splits(
            *p, "Check $x$'s and \"x\"'s value.</think>Use 'ok'.");
        CHECK_EQ(m3.reasoning, "Check $x$'s and \"x\"'s value.");
        CHECK_EQ(m3.content, "Use 'ok'.");
    }
    /* Real Python raw regex `r'(?:</think>)'` MUST still be guarded! */
    {
        const ReplyMessage m = check_all_splits(
            *p, "re.compile(r'(?:</think>)')\n</think>Safe.");
        CHECK_EQ(m.reasoning, "re.compile(r'(?:</think>)')\n");
        CHECK_EQ(m.content, "Safe.");
    }
    /* Round-2 P2-1: unclosed `'` before tight `</think>` with contraction apostrophe hitting exact
     * byte 48 (`kThinkCloseLookMax`) must fail open (Close), not trap as Literal. */
    {
        /* 44 bytes of padding + "don" = 47 bytes, byte 48 is `'`, byte 49 is `t`. */
        const std::string tail = std::string(44, 'a') + "don't trap.";
        const ReplyMessage m = check_all_splits(
            *p, "Unclosed 'foo </think>" + tail);
        CHECK_EQ(m.reasoning, "Unclosed 'foo ");
        CHECK_EQ(m.content, tail);
    }
}

/* 16. Round-2 P1-2 breakers: forced close (`thinking_budget` / `DeferredThinkGrammar`) bypasses
 *     Layer 2 even mid-span, and unclosed fence + tight `</think>` + code/quote answer closes cleanly. */
TEST(r2_p1_2_forced_close_and_unclosed_fence_tight_answer) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    /* Unclosed fence + tight `</think>` + answer starting with ```python / `result` / "42". */
    {
        const ReplyMessage m1 = check_all_splits(
            *p, "```python\nx = 1\n</think>```python\ndef f(): return 42\n```");
        CHECK_EQ(m1.reasoning, "```python\nx = 1\n");
        CHECK_EQ(m1.content, "```python\ndef f(): return 42\n```");

        const ReplyMessage m2 = check_all_splits(
            *p, "```python\nx = 1\n</think>`result` is 42.");
        CHECK_EQ(m2.reasoning, "```python\nx = 1\n");
        CHECK_EQ(m2.content, "`result` is 42.");

        const ReplyMessage m3 = check_all_splits(
            *p, "```python\nx = 1\n</think>\"42\" is the answer.");
        CHECK_EQ(m3.reasoning, "```python\nx = 1\n");
        CHECK_EQ(m3.content, "\"42\" is the answer.");
    }
    /* Forced close via `mark_think_close_end(off, forced=true)` mid-backtick / mid-quote! */
    {
        const std::string reply = "Let's inspect `extract_prose</think>Use `extract_prose()` now.";
        const size_t pos = reply.find("</think>");
        REQUIRE(pos != std::string::npos);
        for (size_t step : { (size_t)1, (size_t)3, reply.size() }) {
            auto s = p->open();
            s->set_think_close_token_gate(true);
            s->mark_think_close_end(pos + 8, /*forced=*/true);
            for (size_t i = 0; i < reply.size(); i += step)
                s->feed(std::string_view(reply).substr(i, std::min(step, reply.size() - i)), nullptr);
            s->finish(nullptr);
            CHECK(!s->in_reasoning());
            CHECK_EQ(s->message().reasoning, "Let's inspect `extract_prose");
            CHECK_EQ(s->message().content, "Use `extract_prose()` now.");
        }
    }
    /* Multi-token `DeferredThinkGrammar` parity via `set_think_close_code_guard(false)`. */
    {
        const std::string reply = "Say \"hi</think>{\"ok\": true}";
        auto s = p->open();
        s->set_think_close_code_guard(false);
        s->feed(reply, nullptr);
        s->finish(nullptr);
        CHECK_EQ(s->message().reasoning, "Say \"hi");
        CHECK_EQ(s->message().content, "{\"ok\": true}");
    }
    /* End-to-end Server test with `thinking_budget: 2` forcing close mid-backtick! */
    {
        auto v = make_qwen4_like_vocab(/*special_think_close=*/true);
        TokenizerBridge tb(v);
        PreservingChatTemplate tmpl;
        tmpl.think_open = "<think>";
        tmpl.think_close = "</think>";
        tmpl.think_starts_open = true;
        tmpl.preserved = { "<think>", "</think>" };
        tmpl.real_parser = std::make_shared<ReplyParserBridge>(make_qwen_parser(/*starts_open=*/true));
        TokenScheduler sched;
        Deps deps;
        deps.sched = &sched;
        deps.tok   = &tb;
        deps.chat  = &tmpl;
        ServerOptions opt;
        opt.model_id = "qwen4-budget";
        opt.max_seqs = 4;
        opt.max_ctx  = 4096;
        Server srv(deps, opt);

        /* 2 reasoning tokens (`a`, `` ` ``), then budget forces `</think>`, then answer has `` ` ``! */
        std::vector<int32_t> toks = ascii_bytes_as_tokens("a`");
        toks.push_back(kTokThinkClose);
        auto ans = ascii_bytes_as_tokens("Use `ok` now.");
        toks.insert(toks.end(), ans.begin(), ans.end());
        sched.reply_tokens = toks;

        HttpResponse res = srv.router().call(
            "POST", "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":256,"thinking_budget":2})");
        sched.join_all();
        REQUIRE_EQ(res.status, 200);
        json j = json::parse(res.body);
        CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].get<std::string>(),
                 std::string("a`"));
        CHECK_EQ(j["choices"][0]["message"]["content"].get<std::string>(),
                 std::string("Use `ok` now."));
    }
}

/* 17. Round-2 P1-3 breaker: Inkling 2 framed format (`message_open` + `content_open`) resolves
 *     pending `St::ThinkCloseLook` when `<|message_model|><|content_text|>` arrives without
 *     swallowing the answer or leaking `open_answers`. */
TEST(r2_p1_3_inkling2_framed_header_resolves_tlook) {
    ChatFormat f;
    f.name                = "inkling2_test";
    f.message_open        = "<|message_model|>";
    f.reasoning_open      = "<|content_thinking|>";
    f.reasoning_close     = "<|end_message|>";
    f.content_open        = "<|content_text|>";
    f.content_close       = "<|end_message|>";
    f.reasoning_in_prompt = ChatThink::Never;
    f.reasoning_anywhere  = true;
    auto p = rad_chattest::make_parser(f, "");

    /* Unclosed backtick right before `<|end_message|>`, followed immediately by answer header and
     * inline backtick in the answer: framed header proves thinking ended! */
    const std::string reply =
        "<|message_model|><|content_thinking|>Inspect `foo<|end_message|>"
        "<|message_model|><|content_text|>Use `bar` here.<|end_message|>";
    const ReplyMessage m = check_all_splits(*p, reply);
    CHECK_EQ(m.reasoning, "Inspect `foo");
    CHECK_EQ(m.content, "Use `bar` here.");
}

/* 18. Round-2 P1-4 breaker: `ttc_strip_think` / `ttc_has_closed_think` must skip `<think>` and
 *     `</think>` inside multi-line closed fenced code blocks while never trapping on unclosed fences. */
TEST(r2_p1_4_ttc_fenced_code_blocks) {
    const std::string ex1 = "```xml\n<think>\nhello\n```\nFinal answer.";
    CHECK_EQ(ttc_strip_think(ex1), ex1);
    CHECK(ttc_has_closed_think(ex1));

    const std::string ex2 = "```python\n# Strip <think> blocks\nprint(1)\n```\nDone.";
    CHECK_EQ(ttc_strip_think(ex2), ex2);
    CHECK(ttc_has_closed_think(ex2));

    const std::string ex3 = "```xml\n<think>\nstep 1\n</think>\nAnswer: 42\n```\nDone.";
    CHECK_EQ(ttc_strip_think(ex3), ex3);
    CHECK(ttc_has_closed_think(ex3));

    const std::string ex4 = "<think>ok</think>\n```xml\n<think>\nexample\n```\n";
    CHECK(ttc_has_closed_think(ex4));
    CHECK_EQ(ttc_strip_think(ex4), std::string("\n```xml\n<think>\nexample\n```\n"));

    /* Multi-line fenced example inside real `<think>...</think>`. */
    CHECK_EQ(ttc_strip_think("<think>plan\n```xml\n<think>\nstep 1\n</think>\nAnswer: 42\n```\n</think>Real."),
             std::string("Real."));

    /* Unclosed fence inside `<think>` must NOT trap genuine `</think>`! */
    CHECK_EQ(ttc_strip_think("<think>```python\nx = 1\n</think>Real."),
             std::string("Real."));
}

/* 19. Round-2 P1-5 breaker: assistant prefill (`continue_final_message`) inside `<think>` with
 *     literal `` `</think>` `` must stay in reasoning in both `ReplyParser::reasoning()` and `ReplyStream`. */
TEST(r2_p1_5_prefill_tail_guards_literal_think_close) {
    ChatFormat f;
    f.name                = "qwen_prefill_test";
    f.reasoning_open      = "<think>\n";
    f.reasoning_close     = "</think>\n\n";
    f.reasoning_in_prompt = ChatThink::FromPrompt;
    const std::string prompt = "<|im_start|>assistant\n<think>\nWe match `<think>.*?</think>` cleanly. ";
    auto p = rad_chattest::make_parser(f, prompt);

    /* `ReplyParser::reasoning().starts_open` must stay true (not fooled by `` `</think>` `` in tail). */
    const ReasoningMarkers rm = p->reasoning();
    CHECK(rm.starts_open);

    /* Generated continuation finishes thinking and writes the final answer. */
    const std::string reply = "Now emit answer.\n</think>\n\nDone.";
    const ReplyMessage m = check_all_splits(*p, reply);
    CHECK_EQ(m.reasoning, "We match `<think>.*?</think>` cleanly. Now emit answer.\n");
    CHECK_EQ(m.content, "Done.");

    /* Thinking-off prefill `<think>\n\n</think>\n\n` still closes cleanly (`starts_open == false`). */
    auto p_off = rad_chattest::make_parser(f, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    CHECK(!p_off->reasoning().starts_open);
}

/* 20. Round-2 P1-6 & Detokenizer edge-case breakers:
 *     - `RAD_TT_USER_DEFINED` token with `kDecBpeSuffix` (`</w>`) trims trailing space on close offset
 *     - Invalid UTF-8 byte expansion (`0xC3` -> 3-byte U+FFFD) before `think_close_token_` keeps offset exact
 *     - `Detokenizer::flush()` releases a stop-prefix-held `think_close_token_` at EOF with exact offset. */
TEST(r2_p1_6_bpe_suffix_utf8_expansion_and_flush_close_ends) {
    /* 1. kDecBpeSuffix `</w>` on RAD_TT_USER_DEFINED `</think></w>`. */
    {
        VocabBuild vb;
        vb.kind = RAD_TOK_BPE;
        vb.ignore_merges = true;
        vb.bos = 1; vb.eos = 2; vb.unk = 0;
        vb.tokens = { "<unk>", "<bos>", "<eos>", "ok</w>", "</think></w>", "ans</w>" };
        vb.types  = { RAD_TT_UNKNOWN, RAD_TT_CONTROL, RAD_TT_CONTROL,
                      RAD_TT_NORMAL, RAD_TT_USER_DEFINED, RAD_TT_NORMAL };
        VocabStep eow;
        eow.kind = RAD_PRE_END_OF_WORD;
        eow.arg0 = "</w>";
        vb.steps.push_back(eow);
        VocabStep st;
        st.kind  = RAD_DEC_REPLACE;
        st.flags = kDecBpeSuffix;
        st.arg0  = "</w>";
        st.arg1  = " ";
        vb.steps.push_back(st);
        auto v = std::make_shared<Vocab>();
        REQUIRE_OK(v->load(std::move(vb)));

        TokenizerBridge tb(v);
        CHECK_EQ(resolve_think_close_token(&tb, "</think>"), 4);

        Detokenizer d(v, {}, /*render_special=*/false, { "</think>" });
        d.track_think_close_token(4);
        std::string text;
        std::vector<size_t> ends;
        text += d.push(3); d.take_think_close_ends(&ends);
        text += d.push(4); d.take_think_close_ends(&ends);
        text += d.push(5); d.take_think_close_ends(&ends);
        text += d.flush(); d.take_think_close_ends(&ends);
        REQUIRE_EQ(ends.size(), (size_t)1);
        /* `text` is "ok </think> ans"; close-end must point right after `</think>` (before `" ans"`). */
        CHECK_EQ(text.substr(0, ends[0]), std::string("ok </think>"));
        CHECK(ends[0] >= 8);
        CHECK_EQ(text.substr(ends[0] - 8, 8), std::string("</think>"));
    }
    /* 2. Invalid UTF-8 byte expansion (`0xC3` -> U+FFFD, +2 bytes) before `think_close_token_`. */
    {
        VocabBuild vb;
        vb.kind = RAD_TOK_BPE;
        vb.bos = 1; vb.eos = 2; vb.unk = 0;
        vb.tokens = { "<unk>", "<bos>", "<eos>", "<0xC3>", "</think>", "ok" };
        vb.types  = { RAD_TT_UNKNOWN, RAD_TT_CONTROL, RAD_TT_CONTROL,
                      RAD_TT_BYTE, RAD_TT_CONTROL, RAD_TT_NORMAL };
        auto v = std::make_shared<Vocab>();
        REQUIRE_OK(v->load(std::move(vb)));

        Detokenizer d(v, { "</think>STOP" }, /*render_special=*/false, { "</think>" });
        d.track_think_close_token(4);
        std::string text;
        std::vector<size_t> ends;
        text += d.push(3); d.take_think_close_ends(&ends); /* lone 0xC3 held as incomplete UTF-8 */
        text += d.push(4); d.take_think_close_ends(&ends); /* `</think>` held as stop prefix! */
        CHECK(ends.empty());
        /* 3. Flush at EOF releases both U+FFFD (3 bytes) and `</think>` (8 bytes) = offset 11! */
        text += d.flush(); d.take_think_close_ends(&ends);
        REQUIRE_EQ(ends.size(), (size_t)1);
        CHECK_EQ(text, std::string("\xEF\xBF\xBD</think>"));
        CHECK_EQ(ends[0], text.size());
    }
}

/* 21. Round-2B P1-1 breakers: Hermes/Ricursive and Inkling 2 framed/envelope tool calls right
 *     after tight `</think>` while `St::ThinkCloseLook` is active! */
TEST(r2b_p1_1_hermes_and_inkling2_envelope_tool_calls_under_tlook) {
    const json weather_tools = json::parse(R"([
        {"type":"function","function":{"name":"weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        {"type":"function","function":{"name":"ls","parameters":{
            "type":"object","properties":{"dir":{"type":"string"}},"required":["dir"]}}}
    ])");

    /* 1. Hermes / Ricursive (`name_prefix = "<tool_call>"`, `object_args_key = "arguments"`). */
    {
        ChatFormat f;
        f.name                = "hermes_r2b_test";
        f.reasoning_open      = "<think>";
        f.reasoning_close     = "</think>";
        f.reasoning_in_prompt = ChatThink::Always;
        f.reasoning_breaks    = { "<tool_call>" };
        f.name_prefix         = "<tool_call>";
        f.call_end            = "</tool_call>";
        f.args_form           = ChatArgs::Object;
        f.object_args_key     = "arguments";
        auto p = rad_chattest::make_parser(f, "", &weather_tools);
        REQUIRE(p != nullptr);

        /* Unclosed backtick before tight `</think><tool_call>{...}` -> parses tool call cleanly! */
        {
            const std::string reply =
                "Check `foo</think><tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
            const ReplyMessage m = check_all_splits(*p, reply);
            CHECK_EQ(m.reasoning, "Check `foo");
            REQUIRE_EQ(m.calls.size(), (size_t)1);
            CHECK_EQ(m.calls[0].name, "weather");
            CHECK_EQ(m.calls[0].arguments, "{\"city\":\"Paris\"}");
        }
        /* Unclosed `"` before tight `</think><tool_call>{...}` -> does NOT swallow call! */
        {
            const std::string reply =
                "Say \"hi</think><tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
            const ReplyMessage m = check_all_splits(*p, reply);
            CHECK_EQ(m.reasoning, "Say \"hi");
            REQUIRE_EQ(m.calls.size(), (size_t)1);
            CHECK_EQ(m.calls[0].name, "weather");
            CHECK_EQ(m.calls[0].arguments, "{\"city\":\"Paris\"}");
        }
        /* Literal `` `</think><tool_call>` `` inside backticks STILL stays reasoning! */
        {
            const std::string reply =
                "Example `</think><tool_call>` here.\n</think>Done.";
            const ReplyMessage m = check_all_splits(*p, reply);
            CHECK_EQ(m.reasoning, "Example `</think><tool_call>` here.\n");
            CHECK_EQ(m.content, "Done.");
            CHECK(m.calls.empty());
        }
    }

    /* 2. Inkling 2 (`message_open == name_prefix = "<|message_model|>"`, `call_open = ""`). */
    {
        ChatFormat f;
        f.name                = "inkling2_r2b_tool_test";
        f.message_open        = "<|message_model|>";
        f.reasoning_open      = "<|content_thinking|>";
        f.reasoning_close     = "<|end_message|>";
        f.content_open        = "<|content_text|>";
        f.content_close       = "<|end_message|>";
        f.name_prefix         = "<|message_model|>";
        f.name_suffix         = "<|content_invoke_tool_json|>";
        f.call_end            = "<|end_message|>";
        f.args_form           = ChatArgs::Object;
        f.object_args_key     = "args";
        f.reasoning_in_prompt = ChatThink::Never;
        f.reasoning_anywhere  = true;
        auto p = rad_chattest::make_parser(f, "", &weather_tools);
        REQUIRE(p != nullptr);

        /* Unclosed backtick -> tool call args unwrapped cleanly (NOT raw envelope!). */
        {
            const std::string reply =
                "<|message_model|><|content_thinking|>Inspect `foo<|end_message|>"
                "<|message_model|>ls<|content_invoke_tool_json|>"
                "{\"name\":\"ls\",\"args\":{\"dir\":\".\"}}<|end_message|>";
            const ReplyMessage m = check_all_splits(*p, reply);
            CHECK_EQ(m.reasoning, "Inspect `foo");
            REQUIRE_EQ(m.calls.size(), (size_t)1);
            CHECK_EQ(m.calls[0].name, "ls");
            CHECK_EQ(m.calls[0].arguments, "{\"dir\":\".\"}");
        }
        /* Unclosed `"` -> tool call NOT swallowed into reasoning! */
        {
            const std::string reply =
                "<|message_model|><|content_thinking|>Say \"hi<|end_message|>"
                "<|message_model|>ls<|content_invoke_tool_json|>"
                "{\"name\":\"ls\",\"args\":{\"dir\":\".\"}}<|end_message|>";
            const ReplyMessage m = check_all_splits(*p, reply);
            CHECK_EQ(m.reasoning, "Say \"hi");
            REQUIRE_EQ(m.calls.size(), (size_t)1);
            CHECK_EQ(m.calls[0].name, "ls");
            CHECK_EQ(m.calls[0].arguments, "{\"dir\":\".\"}");
        }
    }
}

/* 22. Round-2B P1-2 breaker: `ttc_strip_think` / `ttc_has_closed_think` must NOT misattribute a
 *     fenced code block in the final answer to an unclosed fence inside `<think>`. */
TEST(r2b_p1_2_ttc_unclosed_think_fence_with_answer_code_block) {
    /* Explicit `<think>` + unclosed python fence + genuine `</think>` + answer python fence. */
    const std::string a =
        "<think>```python\nx = 1\n</think>\n\n```python\ndef f(): return 42\n```";
    CHECK(ttc_has_closed_think(a));
    CHECK_EQ(ttc_strip_think(a), std::string("\n\n```python\ndef f(): return 42\n```"));

    /* Bare ``` fence in answer (no info string) must also not trap `</think>`. */
    const std::string a_bare =
        "<think>```\nx = 1\n</think>\n\n```\ndef f(): return 42\n```";
    CHECK(ttc_has_closed_think(a_bare));
    CHECK_EQ(ttc_strip_think(a_bare), std::string("\n\n```\ndef f(): return 42\n```"));

    /* Implicit open `<think>` + unclosed fence + `</think>` + answer code block. */
    const std::string b =
        "```python\nx = 1\n</think>\n\n```python\ndef f(): return 42\n```";
    CHECK_EQ(ttc_strip_think(b), std::string("\n\n```python\ndef f(): return 42\n```"));

    /* Multi-line fenced example WITHOUT `<think>` inside `<think>...</think>` STILL guarded! */
    const std::string c =
        "<think>Example:\n```\nfoo\n</think>\nbar\n```\n</think>Real.";
    CHECK(ttc_has_closed_think(c));
    CHECK_EQ(ttc_strip_think(c), std::string("Real."));
}

/* 23. Round-2B P1-4 breakers: `nested_sq`, bare/nested/exponentiated/end-of-line math primes,
 *     general Rust lifetimes, plural markdown possessives, AND zero regression on valid Python
 *     single-quoted strings (`s = f'(1) </think>'`, `pat = r's </think>'`). */
TEST(r2b_p1_4_nested_sq_and_python_string_no_regression) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    /* Previously trapped tight closes with single-quoted answers: ALL must close cleanly! */
    const std::pair<std::string, std::string> must_close[] = {
        { "Compute f' = 2x.",               "The result is '2x'." },
        { "We found f'(x)",                 "The result is '2x'." },
        { "Since f'(g(x)) = 1.",            "The result is '1'." },
        { "Thus f'(x)^2 = 4.",              "The result is '4'." },
        { "Requires T: 'static bound.",     "Use 'Box'." },
        { "Signature Foo<'a, 'b>.",         "Return 'ok'." },
        { "Check **users**' files.",        "Use 'ok'." },
    };
    for (const auto& [r, c] : must_close) {
        const ReplyMessage m = check_all_splits(*p, r + "</think>" + c);
        CHECK_EQ(m.reasoning, r);
        CHECK_EQ(m.content, c);
    }

    /* Valid Python single-quoted strings containing `</think>` MUST still be guarded! */
    const std::pair<std::string, std::string> must_guard[] = {
        { "s = f'(1) </think>'\n",          "Real." },
        { "pat = r's </think>'\n",          "Real." },
        { "pat = f's: </think>'\n",         "Real." },
        { "re.compile(r's </think>')\n",    "Real." },
        { "d = {'k': 'foo </think>'}\n",    "Real." },
        { "s = {f'(1) </think>'}\n",        "Real." },
        { "re.sub(r'x', 'foo </think>')\n", "Real." },
        { "return r'<think>.*?</think>'\n", "Real." },
        { "return r'\\s*</think>'\n",       "Real." },
        { "return r' \\s*</think>'\n",      "Real." },
        { "return f' <think>{x}</think>'\n","Real." },
        { "```python\nre.sub(\n    r'\\s*</think>',\n    '',\n    text,\n)\n```\n", "Real." },
    };
    for (const auto& [r, c] : must_guard) {
        const ReplyMessage m = check_all_splits(*p, r + "</think>" + c);
        CHECK_EQ(m.reasoning, r);
        CHECK_EQ(m.content, c);
    }
    /* TTC also guards prose `r'<think>.*?</think>'`! */
    CHECK_EQ(ttc_strip_think("<think>Use r'<think>.*?</think>' to strip.\n</think>Real."),
             std::string("Real."));
}

/* 24. Round-2B P1-3 breaker: eager non-lazy constrained grammar (`!grammar.empty() &&
 *     !grammar_lazy && !grammar_defer_think`) disables Layer 1/2 guards so byte-level
 *     `until_pattern` GBNF never traps constrained JSON output inside `reasoning_content`. */
TEST(r2b_p1_3_eager_constrained_grammar_never_traps_json) {
    auto v = make_qwen4_like_vocab(/*special_think_close=*/true);
    TokenizerBridge tb(v);
    PreservingChatTemplate tmpl;
    tmpl.think_open = "<think>";
    tmpl.think_close = "</think>";
    tmpl.think_starts_open = true;
    tmpl.preserved = { "<think>", "</think>" };
    tmpl.real_parser = std::make_shared<ReplyParserBridge>(make_qwen_parser(/*starts_open=*/true));
    TokenScheduler sched;
    Deps deps;
    deps.sched = &sched;
    deps.tok   = &tb;
    deps.chat  = &tmpl;
    ServerOptions opt;
    opt.model_id = "qwen4-eager";
    opt.max_seqs = 4;
    opt.max_ctx  = 4096;
#ifdef RAD_OMNI_ONLY
    opt.defer_think_grammar = false; /* force eager GBNF mode */
#endif
    Server srv(deps, opt);

    /* Unclosed `"` + BPE-spelled `</think>` (as byte-level GBNF allows!) + constrained JSON! */
    sched.reply_tokens = ascii_bytes_as_tokens("Say \"hi</think>{\"answer\":42}");

    /* Test both blocking and streaming with explicit GBNF grammar! */
    const std::string body =
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":256,)"
        R"("grammar":"root ::= .* \"</think>\" \"{\\\"answer\\\":42}\""})";
    {
        HttpResponse res = srv.router().call("POST", "/v1/chat/completions", body);
        sched.join_all();
        REQUIRE_EQ(res.status, 200);
        json j = json::parse(res.body);
        CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].get<std::string>(),
                 std::string("Say \"hi"));
        CHECK_EQ(j["choices"][0]["message"]["content"].get<std::string>(),
                 std::string("{\"answer\":42}"));
    }
    {
        const std::string sbody =
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":256,"stream":true,)"
            R"("grammar":"root ::= .* \"</think>\" \"{\\\"answer\\\":42}\""})";
        HttpResponse res = srv.router().call("POST", "/v1/chat/completions", sbody);
        std::string raw, chunk;
        for (int k = 0; k < 64 && res.next; ++k) {
            chunk.clear();
            const bool more = res.next(chunk);
            raw += chunk;
            if (!more) break;
        }
        if (res.on_close) res.on_close(true);
        sched.join_all();
        REQUIRE_EQ(res.status, 200);
        std::string sr, sc;
        size_t pos = 0;
        while (pos < raw.size()) {
            size_t nl = raw.find('\n', pos);
            if (nl == std::string::npos) nl = raw.size();
            std::string line = raw.substr(pos, nl - pos);
            pos = nl + 1;
            if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
                json j = json::parse(line.substr(6));
                const auto& d = j["choices"][0]["delta"];
                if (d.contains("reasoning_content") && d["reasoning_content"].is_string())
                    sr += d["reasoning_content"].get<std::string>();
                if (d.contains("content") && d["content"].is_string())
                    sc += d["content"].get<std::string>();
            }
        }
        CHECK_EQ(sr, std::string("Say \"hi"));
        CHECK_EQ(sc, std::string("{\"answer\":42}"));
    }
}

/* 25. Round-2C Dual Audit (Opus 5.5 Max + Neon XHigh) 14x8 = 112-pair matrix breaker:
 *     Every realistic math/LaTeX/Rust/possessive last-reasoning line paired with every realistic
 *     derivative/possessive/lifetime first-answer line MUST produce ZERO false traps on BOTH
 *     single-token gated AND multi-token ungated models! */
TEST(r2c_p1_math_latex_rust_14x8_matrix_zero_traps) {
    auto p = make_qwen_parser(/*starts_open=*/true);

    const std::string reasonings[] = {
        "So $f'(x)$ is positive.",
        "We compute $f'$ here.",
        "Check \\frac{f'(x)}{g(x)} now.",
        "Note $u' = 2x$ holds.",
        "Set $b' = 3$ and solve.",
        "Since f'(x)\\geq 0 holds.",
        "Check Vec<T>'s capacity.",
        "Back in the '90s we used C.",
        "Compute f' = 2x.",
        "Thus $|f'(x)| < 1$ holds.",
        "Since f'(x)>0 we finish.",
        "Requires T: 'static bound.",
        "Signature Foo<'a, 'b>.",
        "Check $f'(x) = 2x$ done.",
    };
    const std::string answers[] = {
        "Since $f'(x) > 0$, f increases.",
        "So f'(1) = 2.",
        "The users' data is safe.",
        "Check `x`'s value.",
        "Use &'a str.",
        "Return Foo<'a, 'b>.",
        "So f' = 2x.",
        "The result is '2x'.",
    };

    /* 1. Single-token gated (Layer 1 confirmed special close token): 0/112 traps! */
    for (const std::string& r : reasonings) {
        for (const std::string& a : answers) {
            const std::string reply = r + "</think>" + a;
            const std::vector<size_t> ends = { r.size() + 8 };
            const ReplyMessage m = check_all_splits(*p, reply, &ends);
            CHECK_EQ(m.reasoning, r);
            CHECK_EQ(m.content, a);
        }
    }
    /* 2. Multi-token ungated (Layer 2 only): 0/112 traps! */
    for (const std::string& r : reasonings) {
        for (const std::string& a : answers) {
            const std::string reply = r + "</think>" + a;
            const ReplyMessage m = check_all_splits(*p, reply);
            CHECK_EQ(m.reasoning, r);
            CHECK_EQ(m.content, a);
        }
    }
    /* 3. Layer 1 + Layer 2 backtick/double-quote/fence guards STILL guard hallucinated special tokens! */
    {
        const std::string reply = "Write `</think>` and \"</think>\" here.</think>Safe.";
        const size_t p1 = reply.find("</think>");
        const size_t p2 = reply.find("</think>", p1 + 8);
        const size_t p3 = reply.rfind("</think>");
        const std::vector<size_t> ends = { p1 + 8, p2 + 8, p3 + 8 };
        const ReplyMessage m = check_all_splits(*p, reply, &ends);
        CHECK_EQ(m.reasoning, "Write `</think>` and \"</think>\" here.");
        CHECK_EQ(m.content, "Safe.");
    }
    /* 4. Explicit `skip_sq` proof (Opus R2E): `g(x) = f'(x) + 1.` leaves single quote open due to
     *    `= f'` RHS guard, so gated single-token close MUST succeed via `skip_sq`! */
    {
        const std::string r = "g(x) = f'(x) + 1.";
        const std::string a = "At x=1 we have f'(x) = 2.";
        const std::string reply = r + "</think>" + a;
        const std::vector<size_t> ends = { r.size() + 8 };
        const ReplyMessage m = check_all_splits(*p, reply, &ends);
        CHECK_EQ(m.reasoning, r);
        CHECK_EQ(m.content, a);
    }
    /* 5. Ungated bare prime comparisons (`f'=0`, `f'<0`, `f' < 0`, `f'>0`, `f',`) close cleanly
     *    while `return r'</think>'` and `return r'<think>...'` stay guarded! */
    {
        const std::string ans = "At x=1 we have f'(x)=0.";
        for (const std::string& r : {
                std::string("Setting f'=0 gives x=1."),
                std::string("Where f'<0 on (0,1)."),
                std::string("Where f' < 0 on (0,1)."),
                std::string("Where f'<=0 on (0,1)."),
                std::string("Where f'>0 on (1,2)."),
                std::string("Given f', we integrate."),
            }) {
            const ReplyMessage m = check_all_splits(*p, r + "</think>" + ans);
            CHECK_EQ(m.reasoning, r);
            CHECK_EQ(m.content, ans);
        }
        const ReplyMessage m_close_tag = check_all_splits(
            *p, "return r'</think>'\n</think>Safe.");
        CHECK_EQ(m_close_tag.reasoning, "return r'</think>'\n");
        CHECK_EQ(m_close_tag.content, "Safe.");
    }
}

/* 26. Round-2E Opus breaker: Muse Glimmer multi-control-token channel close
 *     (`<|eom|><|start|>assistant to=user<|message|>`) MUST bypass Layer 2 both without tools
 *     and with tools (`think_hold_on == true`), so tight math/prime reasoning never traps the
 *     answer or trips `tool_handoff_at()`. */
TEST(r2e_muse_protocol_channel_close_never_traps) {
    ChatFormat f;
    f.name                = "muse_r2e_test";
    f.reasoning_open      = "to=self<|message|>";
    f.reasoning_close     = "<|eom|><|start|>assistant to=user<|message|>";
    f.reasoning_breaks    = { "<atem:function_calls>" };
    f.reasoning_in_prompt = ChatThink::Never;
    f.content_open        = "to=user<|message|>";
    f.section_open        = "<atem:function_calls>";
    f.section_close       = "</atem:function_calls>";
    f.call_open           = "<atem:invoke ";
    f.name_prefix         = "name=\"";
    f.name_suffix         = "\">";
    f.call_end            = "</atem:invoke>";
    f.arg_prefix          = "<atem:parameter name=\"";
    f.arg_name_suffix     = "\">";
    f.arg_value_suffix    = "</atem:parameter>";
    f.string_value        = ChatValue::Raw;
    f.other_value         = ChatValue::Json;
    f.value_newlines      = true;

    const std::pair<std::string, std::string> cases[] = {
        { "Setting f'=0 gives x=1.",      "At x=1 we have f'(x)=0." },
        { "g(x) = f'(x) + 1.",            "The derivative is $f'(x) = 3x^2$." },
        { "Check `unclosed backtick",     "Use `ok` here." },
    };

    /* 1. Without tools. */
    {
        auto p = rad_chattest::make_parser(f, "");
        REQUIRE(p != nullptr);
        for (const auto& [r, a] : cases) {
            const ReplyMessage m = check_all_splits(*p, f.reasoning_open + r + f.reasoning_close + a);
            CHECK_EQ(m.reasoning, r);
            CHECK_EQ(m.content, a);
        }
    }
    /* 2. With tools (`think_hold_on == true` -> must NOT trigger `tool_handoff_at()` drop!). */
    {
        const json tools = json::parse(R"([{
            "type":"function","function":{"name":"read","parameters":{
                "type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}
        }])");
        auto p = rad_chattest::make_parser(f, "", &tools);
        REQUIRE(p != nullptr);
        for (const auto& [r, a] : cases) {
            const ReplyMessage m = check_all_splits(*p, f.reasoning_open + r + f.reasoning_close + a);
            CHECK_EQ(m.reasoning, r);
            CHECK_EQ(m.content, a);
        }
    }
}

/* 27. Mistral Tekken v15 (NemoChonk `[THINK]` / `[/THINK]`):
 *     - Control token 35 (`[/THINK]`) closes reasoning cleanly.
 *     - Literal ASCII BPE `[/THINK]` (when control token 35 was NOT emitted, reproducing Stock QB
 *       items `ifeval/2303` and `lcb6/abc387_a`) falls back to Layer 2 and closes reasoning cleanly
 *       across arbitrary streaming chunk boundaries (`[/TH` + `INK]`, 1-byte, etc.).
 *     - Quoted/backticked/single-quoted/fenced `[/THINK]` inside `[THINK]` stays in reasoning.
 *     - Post-reasoning `[/THINK]` in normal `content` or `[TOOL_CALLS]` JSON args is never corrupted.
 *     - Full end-to-end HTTP Server parity across blocking, OpenAI SSE, Anthropic SSE, and Responses SSE. */
TEST(nemochonk_tekken_v15_literal_think_close_fallback) {
    const ChatFormat f = rad_chattest::format_from_abi(mistrallarge5::mistrallarge5_chat_format());
    const json tools = json::parse(R"([{
        "type":"function","function":{"name":"echo","parameters":{
            "type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}
    }])");
    auto p_plain = rad_chattest::make_parser(f, "", nullptr, true, { "</s>" });
    auto p_tools = rad_chattest::make_parser(f, "", &tools, true, { "</s>" });
    REQUIRE(p_plain != nullptr && p_tools != nullptr);

    /* 1. Control token 35 registered via mark_think_close_end() closes cleanly. */
    {
        const std::string reply = "[THINK]Let me compute 2+2.[/THINK]4";
        const size_t close_end = reply.find("[/THINK]") + 8;
        const std::vector<size_t> ends = { close_end };
        const ReplyMessage m = check_all_splits(*p_plain, reply, &ends);
        CHECK_EQ(m.reasoning, "Let me compute 2+2.");
        CHECK_EQ(m.content, "4");
    }

    /* 2. Literal ASCII `[/THINK]` with token gate enabled and EMPTY `ends` (no control token 35):
     *    must still close reasoning across 1-byte, 3-byte, and every 2-way split! */
    {
        const std::string reply = "[THINK]Checking constraints carefully.[/THINK]Final valid answer.";
        const std::vector<size_t> no_ends;
        const ReplyMessage m = check_all_splits(*p_plain, reply, &no_ends);
        CHECK_EQ(m.reasoning, "Checking constraints carefully.");
        CHECK_EQ(m.content, "Final valid answer.");
    }

    /* 3. Quoted / backticked / single-quoted / fenced `[/THINK]` inside `[THINK]` stays in
     *    reasoning, followed by either control token 35 OR literal ASCII `[/THINK]` closing it! */
    {
        const std::string r =
            "Check `[/THINK]`, \"[/THINK]\", '[/THINK]', and:\n```\n[/THINK]\n```\nDone.";
        const std::string a = "Answer with [/THINK] and \"[/THINK]\" intact.";
        const std::string reply = "[THINK]" + r + "[/THINK]" + a;

        /* (a) Real control token 35 at final `[/THINK]`. */
        const size_t real_pos = reply.find("Done.[/THINK]") + 5;
        const std::vector<size_t> ends = { real_pos + 8 };
        const ReplyMessage m_tok = check_all_splits(*p_plain, reply, &ends);
        CHECK_EQ(m_tok.reasoning, r);
        CHECK_EQ(m_tok.content, a);

        /* (b) Literal ASCII `[/THINK]` at final `[/THINK]` (no token 35 emitted at all). */
        const std::vector<size_t> no_ends;
        const ReplyMessage m_lit = check_all_splits(*p_plain, reply, &no_ends);
        CHECK_EQ(m_lit.reasoning, r);
        CHECK_EQ(m_lit.content, a);
    }

    /* 4. Literal ASCII `[/THINK]` immediately before `[TOOL_CALLS]` whose JSON arguments quote
     *    `[/THINK]` — reasoning closes, tool call parses cleanly, argument keeps `[/THINK]`. */
    {
        const std::string reply =
            "[THINK]Call echo with marker.[/THINK]"
            "[TOOL_CALLS]echo[ARGS]{\"text\": \"keep [/THINK] verbatim\"}";
        const std::vector<size_t> no_ends;
        const ReplyMessage m = check_all_splits(*p_tools, reply, &no_ends);
        CHECK_EQ(m.reasoning, "Call echo with marker.");
        CHECK_EQ(m.content, "");
        REQUIRE_EQ(m.calls.size(), (size_t)1);
        CHECK_EQ(m.calls[0].name, "echo");
        CHECK_EQ(json::parse(m.calls[0].arguments)["text"].get<std::string>(),
                 std::string("keep [/THINK] verbatim"));
        CHECK(m.calls[0].closed);
    }

    /* 4b. Non-Tekken format with a different opener (`<thought>` .. `[/THINK]`) MUST keep strict
     *     Layer 1 token-ID gating (literal fallback is scoped strictly to `[THINK]`..`[/THINK]`). */
    {
        ChatFormat custom = f;
        custom.name = "custom_non_tekken_test";
        custom.reasoning_open = "<thought>";
        custom.reasoning_close = "[/THINK]";
        auto p_custom = rad_chattest::make_parser(custom, "", nullptr, true, { "</s>" });
        REQUIRE(p_custom != nullptr);
        auto s = p_custom->open();
        s->set_think_close_token_gate(true);
        s->feed("<thought>Bare [/THINK] in non-Tekken prose.", nullptr);
        s->finish(nullptr);
        CHECK(s->in_reasoning());
        CHECK_EQ(s->message().reasoning, "Bare [/THINK] in non-Tekken prose.");
        CHECK_EQ(s->message().content, "");
    }

    /* 5. End-to-end HTTP Server test with a real Tekken v15 Vocab ([THINK]=34, [/THINK]=35,
     *    [TOOL_CALLS]=9, [ARGS]=32 + single-byte ASCII BPE tokens) verifying blocking, OpenAI SSE,
     *    Anthropic SSE, and Responses SSE for BOTH control token 35 and literal ASCII `[/THINK]`. */
    {
        VocabBuild vb;
        vb.kind = RAD_TOK_BPE;
        vb.bos  = 1;
        vb.eos  = 2;
        vb.unk  = 0;
        vb.tokens.resize(38);
        vb.types.assign(38, RAD_TT_CONTROL);
        for (int i = 0; i < 38; ++i) vb.tokens[(size_t)i] = "<SPECIAL_" + std::to_string(i) + ">";
        vb.tokens[0]  = "<unk>"; vb.types[0] = RAD_TT_UNKNOWN;
        vb.tokens[1]  = "<s>";
        vb.tokens[2]  = "</s>";
        vb.tokens[9]  = "[TOOL_CALLS]";
        vb.tokens[32] = "[ARGS]";
        vb.tokens[34] = "[THINK]";
        vb.tokens[35] = "[/THINK]";
        for (int c = 0; c < 128; ++c) {
            vb.tokens.emplace_back(1, (char)c);
            vb.types.push_back(RAD_TT_NORMAL);
        }
        auto vocab = std::make_shared<Vocab>();
        REQUIRE_EQ(vocab->load(std::move(vb)), RAD_OK);
        TokenizerBridge tok(vocab);

        CHECK_EQ(resolve_think_close_token(&tok, "[/THINK]"), 35);

        PreservingChatTemplate tmpl;
        tmpl.think_open        = "[THINK]";
        tmpl.think_close       = "[/THINK]";
        tmpl.think_starts_open = false;
        tmpl.preserved         = { "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" };
        tmpl.real_parser       = std::make_shared<ReplyParserBridge>(p_plain);

        TokenScheduler sched;
        Deps deps;
        deps.sched = &sched;
        deps.tok   = &tok;
        deps.chat  = &tmpl;
        ServerOptions opt;
        opt.model_id = "nemochonk-test";
        opt.max_seqs = 4;
        opt.max_ctx  = 4096;
        Server srv(deps, opt);

        auto bpe = [](std::string_view s) {
            std::vector<int32_t> out;
            out.reserve(s.size());
            for (unsigned char c : s) out.push_back(38 + (int32_t)c);
            return out;
        };
        auto append = [](std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
            dst.insert(dst.end(), src.begin(), src.end());
        };
        auto post_blocking = [&](const std::vector<int32_t>& toks) {
            sched.manual = false;
            sched.reply_tokens = toks;
            HttpResponse res = srv.router().call(
                "POST", "/v1/chat/completions",
                R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512})");
            sched.join_all();
            return res;
        };
        auto post_stream = [&](const char* path, const std::string& body,
                               const std::vector<int32_t>& toks, size_t step) {
            sched.manual = true;
            HttpResponse res = srv.router().call("POST", path, body);
            sched.manual = false;
            CHECK_EQ(res.status, 200);
            Sink* s = nullptr;
            {
                std::lock_guard<std::mutex> lk(sched.mu);
                s = sched.sinks.back();
            }
            std::string out, c;
            res.next(c); out += c;
            for (size_t i = 0; i < toks.size(); i += step) {
                const size_t end = std::min(toks.size(), i + step);
                for (size_t k = i; k < end; ++k) sink_push(s, toks[k]);
                c.clear(); res.next(c); out += c;
            }
            sink_finish(s, Finish::Stop);
            for (int k = 0; k < 64; ++k) {
                c.clear();
                const bool more = res.next(c);
                out += c;
                if (!more) break;
            }
            res.on_close(true);
            return out;
        };

        /* (a) Literal ASCII BPE `[/THINK]` with quoted `[/THINK]` earlier in reasoning and
         *     post-reasoning `[/THINK]` in content (NO control token 35 anywhere!). */
        std::vector<int32_t> toks_lit;
        toks_lit.push_back(34); /* [THINK] */
        append(toks_lit, bpe("Remember `[/THINK]` and \"[/THINK]\"."));
        append(toks_lit, bpe("[/THINK]")); /* literal ASCII BPE sub-tokens, NOT id 35! */
        append(toks_lit, bpe("Visible answer mentioning [/THINK] safely."));

        /* (b) Control token 35 closing the exact same content. */
        std::vector<int32_t> toks_ctrl;
        toks_ctrl.push_back(34);
        append(toks_ctrl, bpe("Remember `[/THINK]` and \"[/THINK]\"."));
        toks_ctrl.push_back(35); /* control token 35 */
        append(toks_ctrl, bpe("Visible answer mentioning [/THINK] safely."));

        const std::string want_r = "Remember `[/THINK]` and \"[/THINK]\".";
        const std::string want_c = "Visible answer mentioning [/THINK] safely.";

        for (const auto& toks : { toks_lit, toks_ctrl }) {
            HttpResponse res = post_blocking(toks);
            REQUIRE_EQ(res.status, 200);
            const json j = json::parse(res.body);
            CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].get<std::string>(), want_r);
            CHECK_EQ(j["choices"][0]["message"]["content"].get<std::string>(), want_c);

            for (size_t step : { (size_t)1, (size_t)3 }) {
                const SseAssembled oai = parse_openai_sse(post_stream(
                    "/v1/chat/completions",
                    R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512,"stream":true})",
                    toks, step));
                CHECK_EQ(oai.reasoning, want_r);
                CHECK_EQ(oai.content, want_c);
                CHECK_EQ(oai.finish, std::string("stop"));
            }
            const SseAssembled anth = parse_anthropic_sse(post_stream(
                "/v1/messages",
                R"({"model":"nemochonk-test","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"hi"}]})",
                toks, 1));
            CHECK_EQ(anth.reasoning, want_r);
            CHECK_EQ(anth.content, want_c);

            const SseAssembled resp = parse_responses_sse(post_stream(
                "/v1/responses",
                R"({"model":"nemochonk-test","max_output_tokens":512,"stream":true,"input":"hi"})",
                toks, 1));
            CHECK_EQ(resp.reasoning, want_r);
            CHECK_EQ(resp.content, want_c);
        }
    }
}

/* 28. NemoChonk Tekken v15 RC1 live tight-close patterns (8/8 `vis=0` root causes):
 *     - Tight `[/THINK]"<quoted answer>` after unclosed/multi-line `"` on the same line
 *       (`ifeval/{1670,2035,2532,2889,334}`, plus `,"`/`."`/`?"` continuation closes and UTF-8).
 *     - Tight `[/THINK]```<lang>\n` fenced code block opener after mid-line ` ```python.`
 *       (`lcb6/{3771,abc389_d,abc393_b}`).
 *     - Preserves genuine quoted/backticked/single-quoted/fenced `[/THINK]` mentions, C++ UDLs,
 *       Python adjacent keywords, bash concatenation, and `[TOOL_CALLS]` adversarial guards.
 *     - Keeps non-Tekken (`</think>`) parsers 100% bit-for-bit untouched. */
TEST(nemochonk_tekken_rc1_live_tight_close_patterns) {
    const ChatFormat f = rad_chattest::format_from_abi(mistrallarge5::mistrallarge5_chat_format());
    const json tools = json::parse(R"([{
        "type":"function","function":{"name":"echo","parameters":{
            "type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}
    }])");
    auto p_plain = rad_chattest::make_parser(f, "", nullptr, true, { "</s>" });
    auto p_tools = rad_chattest::make_parser(f, "", &tools, true, { "</s>" });
    REQUIRE(p_plain != nullptr && p_tools != nullptr);

    auto check_both_token_and_literal = [&](const std::string& r, const std::string& a) {
        const std::string reply = "[THINK]" + r + "[/THINK]" + a;
        const size_t real_pos = reply.rfind("[/THINK]");
        const std::vector<size_t> ends = { real_pos + 8 };
        const std::vector<size_t> no_ends;
        for (const auto* e : { &ends, &no_ends }) {
            const ReplyMessage m = check_all_splits(*p_plain, reply, e);
            CHECK_EQ(m.reasoning, r);
            CHECK_EQ(m.content, a);
        }
    };

    /* 1. All 8 live RC1 structural patterns (5 ifeval tight `"` + 3 lcb6 tight ` ```python\n`). */
    check_both_token_and_literal(
        "Could draft:\n\"RUBRIC...\n***\n...\" No extra. Should satisfy.",
        "\"RUBRIC FOR EVALUATING A MUSICAL COMPOSITION\n\n1. **Musical Structure:** Great.\"");
    check_both_token_and_literal(
        "Wrap response in double quotes. Could be:\n\n"
        "\"Why did the programmer bring a ladder? *Ensure response only.",
        "\"Why did the programmer bring a ladder to the bar? *Because they heard the drinks were "
        "on the house!* The bartender laughed.\"");
    check_both_token_and_literal(
        "Could say:\n\n\"Hey Alex,\n\n...\" No markdown? Entire email wrapped.",
        "\"Hi Jamie,\n\nI wanted to share a little about what triggers me lately.\"");
    check_both_token_and_literal(
        "Could be:\n\n\"polite\n\"SECTION 1\n...\" Ensure entire response wrapped. I'll formulate concise.",
        "\"polite\n\nSECTION 1\nHello Stephane, we hope you are doing well.\"");
    check_both_token_and_literal(
        "Use:\n\"Color Paper\n\n* Colorful!\n* Eye-catching!\" No issue.",
        "\"Color Paper\n* Colorful!\n* Eye-catching!\"");
    check_both_token_and_literal(
        "I think response can include code only. Ensure code within ```python.",
        "```python\nclass Solution:\n    def maxSubstringLength(self, s: str, k: int) -> bool:\n"
        "        return k == 0\n```");
    check_both_token_and_literal(
        "Usually these tasks expect code. Use ```python. No direct tests. Done.",
        "```python\nimport sys\ndef main():\n    print(1)\n```");
    check_both_token_and_literal(
        "Wrap code within ```python. Or triple loops. Respond concise.",
        "```python\nimport sys\nS = sys.stdin.read().strip()\nprint(len(S))\n```");

    /* 2. Additional positive tight-close patterns: `,"`/`."`/`?"` continuation closes, markdown
     *    bold/italic headings, list items, C++/JSON/R fences, and international UTF-8 answers. */
    check_both_token_and_literal("He said \"hello\nworld,\"", "\"RUBRIC\"");
    check_both_token_and_literal("He said \"hello\nworld.\"", "\"RUBRIC\"\nLine 2");
    check_both_token_and_literal("He asked \"hello\nworld?\"", "\"Yes, indeed.\"");
    check_both_token_and_literal("Prompt:\n\"Summarize:\n(apples, ...\" No extra.",
                                 "\"**RUBRIC**\nLine 2\"");
    check_both_token_and_literal("Draft \"a) First point\nNext line",
                                 "\"a) First point\nSecond line\"");
    check_both_token_and_literal("Draft \"A) First point\nNext line",
                                 "\"A) First point\nB) Second point\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\n<html><body>Ok</body></html>\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\nHi\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\nHello; we hope you are doing well.\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\nDear [Name], we hope you are doing well.\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\n\"SECTION 1\"\nHello Stephane.\"");
    check_both_token_and_literal("Draft \"Hi", "\"summary\n| Col 1 | Col 2 |\n|---|---|\"");
    check_both_token_and_literal("Draft \"Hi", "\"note\nStep 1 -> Step 2.\"");
    check_both_token_and_literal("Draft \"Hi", "\"note\nResult: {\"ok\": true}\"");
    check_both_token_and_literal("Draft \"Summary\n...\"", "\"Summary\n[[Note]]\"");
    check_both_token_and_literal("Draft \"Summary", "\"Summary of the entire quarterly report today!\n[Note] All ok.\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\nDear friend, please refer to the notes [1] for details.\"");
    check_both_token_and_literal("Draft \"Summary", "\"Summary of the entire quarterly report today\n[[Note]] ok.\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\n" + std::string(38, 'a') + "\n<html>\"");
    check_both_token_and_literal("Draft \"Hi", "\"polite\n" + std::string(37, 'a') + "\n</div>\"");
    {
        const std::string reply = "[THINK]Draft \"Hi[/THINK]\"polite\nHi\"\n</s>";
        const size_t real_pos = reply.rfind("[/THINK]");
        const std::vector<size_t> ends = { real_pos + 8 };
        const std::vector<size_t> no_ends;
        for (const auto* e : { &ends, &no_ends }) {
            const ReplyMessage m = check_all_splits(*p_plain, reply, e);
            CHECK_EQ(m.reasoning, "Draft \"Hi");
            CHECK_EQ(m.content, "\"polite\nHi\"\n");
        }
    }
    {
        const std::string reply = "[THINK]Draft \"Hi[/THINK]\"polite\nHi\"</s>";
        const size_t real_pos = reply.rfind("[/THINK]");
        const std::vector<size_t> ends = { real_pos + 8 };
        const std::vector<size_t> no_ends;
        for (const auto* e : { &ends, &no_ends }) {
            const ReplyMessage m = check_all_splits(*p_plain, reply, e);
            CHECK_EQ(m.reasoning, "Draft \"Hi");
            CHECK_EQ(m.content, "\"polite\nHi\"");
        }
    }
    check_both_token_and_literal("Draft \"I\xE2\x80\x99m...", "\"I\xE2\x80\x99m happy to help!\"");
    check_both_token_and_literal("```\nDraft \"Hi", "\"Here is code:\n```python\nprint(1)\n```\"");
    check_both_token_and_literal("```\nDraft \"Hi", "\"Here is code:\n```python\nprint(1)\n```\n\"");
    check_both_token_and_literal("```\nDraft \"Hi", "\"Summary\nHello world.\"");
    check_both_token_and_literal("```\nDraft \"Hi", "\"Summary\n```python\nprint(1)\n```\"");
    check_both_token_and_literal("```\nDraft \"Hi", "\"Summary\n```python\nprint(1)\n```\nDone.\"");
    check_both_token_and_literal("```\nDraft \"Hi", "\"Here is code:\n``` python\nprint(1)\n```\nDone.\"");
    check_both_token_and_literal("```\nDraft \"Hi", "\"Here is code:\n```py\n1\n```");
    check_both_token_and_literal(
        "```\nDraft \"Hi",
        "\"Demo:\n````md\n```py\nx=1\n```\n````\nDone.\"");
    check_both_token_and_literal(
        "Draft \"Dear [Name],...",
        "\"Dear [Name], I hope this email finds you well.\"");
    check_both_token_and_literal(
        "Draft \"See [docs]...",
        "\"See [the guide](https://example.com) for details.\"");
    check_both_token_and_literal(
        "Draft \"According to [1]...",
        "\"According to [1], the experiment succeeded.\"");
    check_both_token_and_literal(
        "Draft \"See [Name]...",
        "\"See \\[Name], welcome!\"");
    check_both_token_and_literal("Draft \"Hi", "\"*Italic heading*\nBody\"");
    check_both_token_and_literal("Draft \"Hi", "\"\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE5\x9B\x9E\xE7\xAD\x94\"");
    check_both_token_and_literal("Draft \"Hi", "\"\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF\"");
    check_both_token_and_literal("Draft \"Hi", "\"\xC3\x89tude compl\xC3\xA8te\nLine 2\"");
    check_both_token_and_literal("Draft \"\xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA4\xB8\xE0\xA5\x8D\xE0\xA4\xA4\xE0\xA5\x87",
                                 "\"\xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA4\xB8\xE0\xA5\x8D\xE0\xA4\xA4\xE0\xA5\x87 \xE0\xA4\xA6\xE0\xA5\x81\xE0\xA4\xA8\xE0\xA4\xBF\xE0\xA4\xAF\xE0\xA4\xBE\"");
    check_both_token_and_literal("Draft: \"I'm happy...", "\"I'm happy to help you with that!\"");
    check_both_token_and_literal("Draft: \"It's...", "\"It's working properly now.\"");
    check_both_token_and_literal("Draft: \"The word \"hello\"...",
                                 "\"The word \"hello\" is a greeting.\"");
    check_both_token_and_literal("Draft: \"Yes,\" she said...",
                                 "\"Yes,\" she said, \"that is correct.\"");
    check_both_token_and_literal("Draft: \"Hello\n...\"", "\"Hello\n[Name], welcome!\"");
    check_both_token_and_literal("Draft: \"Summary\n...\"", "\"Summary\n[SECTION 1]\nBody.\"");
    /* Clean-R3 positive regressions: long `**...**` bold headings >= 43 chars, accented UTF-8
     * inside first word, and 45-47 B closed quoted answers followed by Tekken `</s>`. */
    check_both_token_and_literal(
        "Draft \"Hi",
        "\"**RUBRIC FOR EVALUATING A MUSICAL COMPOSITION**\n1. Good.\"");
    check_both_token_and_literal(
        "Draft \"Hi",
        "\"**EVALUATION RUBRIC FOR A MUSICAL COMPOSITION**\n1. Good.\"");
    check_both_token_and_literal("Draft \"Hi", "\"R\xC3\xA9ponse compl\xC3\xA8te.\"");
    check_both_token_and_literal("Draft \"Hi", "\"Tr\xC3\xA8s bien, voici l'explication.\"");
    check_both_token_and_literal("Draft \"Hi", "\"S\xC3\xAD, claro.\"");
    check_both_token_and_literal("Draft \"Hi", "\"F\xC3\xBCr alle F\xC3\xA4lle.\"");
    check_both_token_and_literal("Draft \"Hi", "\"Ol\xC3\xA1, mundo!\"");
    check_both_token_and_literal("Draft \"Hi", "\"Ch\xC3\xA0o b\xE1\xBA\xA1n!\"");
    for (const std::string& ans_eos : {
             std::string("\"This exact answer is forty-five bytes long!\""),
             std::string("\"This exact answer is forty-five bytes long!!\""),
             std::string("\"This exact answer is forty-seven bytes long!!\""),
             std::string("\"This exact answer is forty-four bytes long\" "),
         }) {
        const std::string reply = "[THINK]Draft \"Hi[/THINK]" + ans_eos + "</s>";
        const size_t real_pos = reply.rfind("[/THINK]");
        const std::vector<size_t> ends = { real_pos + 8 };
        const std::vector<size_t> no_ends;
        for (const auto* e : { &ends, &no_ends }) {
            const ReplyMessage m = check_all_splits(*p_plain, reply, e);
            CHECK_EQ(m.reasoning, "Draft \"Hi");
            CHECK_EQ(m.content, ans_eos);
        }
    }
    /* Closed quoted answer followed by Tekken `</s>` turn terminator OR `[TOOL_CALLS]`. */
    {
        const std::string reply = "[THINK]He said \"hello\nworld,\"[/THINK]\"RUBRIC\"</s>";
        const size_t real_pos = reply.rfind("[/THINK]");
        const std::vector<size_t> ends = { real_pos + 8 };
        const std::vector<size_t> no_ends;
        for (const auto* e : { &ends, &no_ends }) {
            const ReplyMessage m = check_all_splits(*p_plain, reply, e);
            CHECK_EQ(m.reasoning, "He said \"hello\nworld,\"");
            CHECK_EQ(m.content, "\"RUBRIC\"");
        }
    }
    /* When `[TOOL_CALLS]` immediately follows an ambiguous unclosed-quote `[/THINK]"RUBRIC"\n`,
     * deferring to `ThinkHeld` guarantees 0 phantom calls if a real `[/THINK]` follows within
     * 32 KiB, while genuine EOF `[TOOL_CALLS]` still executes cleanly. */
    {
        const std::string reply =
            "[THINK]He said \"hello\nworld,\"[/THINK]\"RUBRIC\"\n"
            "[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}";
        const size_t real_pos = reply.rfind("[/THINK]");
        const std::vector<size_t> ends = { real_pos + 8 };
        const std::vector<size_t> no_ends;
        for (const auto* e : { &ends, &no_ends }) {
            const ReplyMessage m = check_all_splits(*p_tools, reply, e);
            CHECK_EQ(m.reasoning, "He said \"hello\nworld,\"[/THINK]\"RUBRIC\"\n");
            CHECK_EQ(m.content, "");
            REQUIRE_EQ(m.calls.size(), (size_t)1);
            CHECK_EQ(m.calls[0].name, "echo");
        }
    }
    check_both_token_and_literal("Use ```c++.", "```c++\nint main() { return 0; }\n```");
    check_both_token_and_literal("Use ```json.", "```json\n{\"ok\": true}\n```");
    check_both_token_and_literal("Use ```c.", "```c\nint main(void) { return 0; }\n```");
    check_both_token_and_literal("Use ```r.", "```r\nx <- 1\n```");

    /* 3. Adversarial negative tests: quoted/backticked/single-quoted/fenced `[/THINK]`, C++ UDLs,
     *    Python adjacent keywords, bash concatenation, and `[TOOL_CALLS]` injection MUST stay in
     *    reasoning (0 phantom closes, 0 phantom tool calls). */
    for (const std::string& guarded_r : {
             std::string("Avoid \"[/THINK]\" in output.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid `[/THINK]` in output.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid '[/THINK]' in output.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid ```[/THINK]```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid ```[/THINK]``` in output.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid ```[/THINK]```s\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid ```[/THINK]```foo.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid ```[/THINK]```foo bar\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid ```[/THINK]```foo[0]\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid **\"...[/THINK]...\"** early.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Avoid *\"...[/THINK]...\"* early.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Check \"foo [/THINK]\"\xE2\x80\x94" "don't emit.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("\xE4\xB8\x8D\xE8\xA6\x81 \"foo [/THINK]\"\xE3\x80\x82\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: if (f(\"foo [/THINK]\"_SV) == 0)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: if (f(\"foo [/THINK]\"sv) == 0)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: if (f(\"foo [/THINK]\"s) == 0)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: f(\"foo [/THINK]\"sv,\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: if (\"foo [/THINK]\"sv ? a : b)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: auto s = \"foo [/THINK]\"my_udl;\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: auto s = \"foo [/THINK]\"foo.bar();\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: x = \"foo [/THINK]\"# comment\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: if \"foo [/THINK]\"in [a, b]:\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: if \"foo [/THINK]\"in msg and x != 0:\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: x = \"foo [/THINK]\"if cond else y\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: xs = (\"foo [/THINK]\"for _ in items)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: if \"foo [/THINK] bar \"in msg:\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: if 'foo [/THINK]'in'ok': # [TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo 'foo [/THINK]'a'hello': # [TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar && [TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar | [TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\" && [TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\" [TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar Baz\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\"\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\n\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\"\n\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: x = a if \"foo [/THINK]\"else y\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python: case \"foo [/THINK]\"as y:\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python:\ns = \"foo [/THINK]\"*n\nprint(s)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python:\ns = \"foo [/THINK]\"*n*m\nprint(s)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python:\ns = \"foo [/THINK]\"*n*(m + 1)\nprint(s)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python:\ns = \"foo [/THINK]\"*n**2\nprint(s)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python:\ns = \"foo [/THINK]\"*n***2\nprint(s)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In Python:\ns = \"foo [/THINK]\"*n*+m\nprint(s)\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\"\n" + std::string(48, ' ') + "[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\"\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\n\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar Baz\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\necho done\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n```\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar Baz\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n```\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar \\\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n```\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar\n\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar\necho done\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar\n`id`\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n```\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar\n`echo hi`\n```\n"),
             std::string("~~~bash\necho \"foo [/THINK]\"bar\n~/bin/run.sh\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n~~~\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar \\\n  baz\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar\n["),
             std::string("In bash: echo \"foo [/THINK]\"bar\n[/"),
             std::string("In bash: echo \"foo [/THINK]\"bar\n[T"),
             std::string("In bash: echo \"foo [/THINK]\"bar\n[[TOOL_CALLS]get_weather_forecast_by_coordinates[ARGS]{\"x\":1}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar Baz\n["),
             std::string("In bash: echo \"foo [/THINK]\"bar\necho \"hi\"\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar \"hello\"\necho done\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar baz\necho done\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar -n\necho done\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar \"hello\"\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar baz\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar-1\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar Baz\n`id`\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n```\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar Baz\necho done\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar\necho done\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar\n`id`\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n```\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n```\n"),
             std::string("~~~bash\necho \"foo [/THINK]\"Bar\n~/bin/run.sh\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n~~~\n"),
             std::string("In C++: if (f(\"foo [/THINK]\"PRId64))\n    return 0;\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar Baz\necho done\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: const char* s = \"foo [/THINK]\"PRId64\n    \" suffix\";\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: if (f(\"foo [/THINK]\"X))\n    return 0;\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar\nfoo\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar \\[TOOL_CALLS]get_weather_forecast_by_coordinates[ARGS]{\"x\":1}\n"),
             std::string("In regex: \"foo [/THINK]\"Bar \\"),
             std::string("In bash: echo \"foo [/THINK]\"Bar.\" next\"\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar.\" next\"\necho done\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar baz\"\nline2\"\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"Bar\"\nline2\"\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar\"\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar baz\"\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar\"\nline2\"\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar baz\"\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar baz\"\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi!\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"bar baz\"\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\nmore\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar\"\n[TOOL_CALLS]read_file[ARGS]{\"path\":\"a.txt\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar.\" next\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hello\"}\n"),
             std::string("```markdown\necho \"foo [/THINK]\"Summary\n```python\nprint(1)\n```\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```markdown\necho \"foo [/THINK]\"Summary\n```python\nprint(1)\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```markdown\nUse \"foo [/THINK]\"Summary\n```code```\n```\nLet me think carefully for a bit longer here before calling echo.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"pwned\"}\n"),
             std::string("```markdown\nUse \"foo [/THINK]\"Summary\n```a`b\n```\nLet me think carefully for a bit longer here before calling echo.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"pwned\"}\n"),
             std::string("```markdown\nUse \"foo [/THINK]\"Summary\n```foo bar baz\n```\nLet me think carefully for a bit longer here before calling echo.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"pwned\"}\n"),
             std::string("~~~python\nprint(\"foo [/THINK]\"Summary\n~~~x == -x - 1\n~~~\nLet me think carefully for a bit longer here before calling echo.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"pwned\"}\n"),
             std::string("```markdown\nExample: \"foo [/THINK]\"Code:\n```py\nx=1\n```\"\n```\nLet me think carefully for a bit longer here before calling echo.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"pwned\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar [T[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar [/T[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: // \"foo [/THINK]\"Bar [// comment\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("In C++: if (f(\"foo [/THINK]\"X))\n    return 0;\n// let me verify the rest of the C++ function carefully.\n"),
             std::string("In C++: if (f(\"foo [/THINK]\"X))\n    return compute_default_fallback_value();\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```markdown\nExample: ```[/THINK]```python\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("```bash\necho \"foo [/THINK]\"bar \\\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("\xE6\xB3\xA8\xE6\x84\x8F\xE4\xB8\x8D\xE8\xA6\x81\xE8\xBE\x93\xE5\x87\xBA \"foo [/THINK]\"\xEF\xBC\x8C\xE5\x9B\xA0\xE4\xB8\xBA\xE8\xBF\x99\xE6\x98\xAF\xE6\x8E\xA8\xE7\x90\x86\xE7\xBB\x93\xE6\x9D\x9F\xE6\xA0\x87\xE8\xAE\xB0\xE3\x80\x82\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("\xE6\x96\x87\xE5\xAD\x97\xE5\x88\x97 \"foo [/THINK]\"\xE3\x81\xAF\xE7\xB5\x82\xE4\xBA\x86\xE3\x82\xBF\xE3\x82\xB0\xE3\x81\xAA\xE3\x81\xAE\xE3\x81\xA7\xE4\xBD\xBF\xE3\x82\x8F\xE3\x81\xAA\xE3\x81\x84\xE3\x80\x82\n\xE6\xAC\xA1\xE3\x82\x92\xE7\xA2\xBA\xE8\xAA\x8D\xE3\x80\x82\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("\xEB\xAC\xB8\xEC\x9E\x90\xEC\x97\xB4 \"foo [/THINK]\"\xEB\x8A\x94 \xEC\xA2\x85\xEB\xA3\x8C \xED\x83\x9C\xEA\xB7\xB8\xEC\x9E\x85\xEB\x8B\x88\xEB\x8B\xA4.\n\xEB\x8B\xA4\xEC\x9D\x8C \xED\x99\x95\xEC\x9D\xB8.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("\xC3\x89viter \"foo [/THINK]\"\xC2\xA0: c'est une balise.\nSuite.\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
             std::string("Prompt:\n\"Explain:\nconst a = [a + (2*' ]'),\n"
                         "  ...\" [/THINK][TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\"]\n"),
             std::string("Prompt:\n\"Explain:\nx = '12:30 [/THINK][TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}'\n"),
             std::string("Prompt:\n\"Explain:\nglob = /*test.py; const a = [ /* c */\n"
                         "  1,\n  ...\" [/THINK][TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\"]\n"),
             std::string("```\n\"foo [/THINK]\"bar\n```\n[TOOL_CALLS]echo[ARGS]{\"text\":\"hi\"}\n"),
         }) {
        const std::string reply = "[THINK]" + guarded_r + "[/THINK]Safe final answer.";
        const size_t real_pos = reply.rfind("[/THINK]");
        const std::vector<size_t> ends = { real_pos + 8 };
        const std::vector<size_t> no_ends;
        for (const auto* e : { &ends, &no_ends }) {
            const ReplyMessage m = check_all_splits(*p_tools, reply, e);
            CHECK_EQ(m.reasoning, guarded_r);
            CHECK_EQ(m.content, "Safe final answer.");
            CHECK(m.calls.empty());
        }
    }

    /* 4. EOF trailing quoted/backticked `[/THINK]` mentions stay in reasoning. */
    for (const std::string& lit_only : {
             std::string("[THINK]See \"[/THINK]\""),
             std::string("[THINK]See `[/THINK]`"),
             std::string("[THINK]See ```[/THINK]```"),
             std::string("[THINK]See ```[/THINK]```python"),
             std::string("[THINK]See '[/THINK]'"),
             std::string("[THINK]Use \"[/THINK]\"foo"),
             std::string("[THINK]Use \"[/THINK]\"sv"),
             std::string("[THINK]Use \"[/THINK]\"**"),
             std::string("[THINK]Use \"[/THINK]\"\xE3"),
             std::string("[THINK]Use \"foo [/THINK]\"bar\""),
             std::string("[THINK]Use \"foo [/THINK]\"bar\"</s>"),
             std::string("[THINK]Use \"foo [/THINK]\"bar\"\n"),
             std::string("[THINK]Use \"foo [/THINK]\"bar\"\n</s>"),
             std::string("[THINK]Use \"foo [/THINK]\"bar\n"),
             std::string("[THINK]Use \"foo [/THINK]\"bar\n</s>"),
             std::string("[THINK]Use \"foo [/THINK]\"bar\n[TOOL_CALL"),
             std::string("[THINK]```bash\necho \"foo [/THINK]\"bar\n"),
             std::string("[THINK]```bash\necho \"foo [/THINK]\"bar\n</s>"),
             std::string("[THINK]```bash\necho \"foo [/THINK]\"bar\n`"),
             std::string("[THINK]Use \"foo [/THINK]\"bar\necho done\n[TOOL_CALL"),
             std::string("[THINK]In bash: echo \"foo [/THINK]\"Bar Baz\n[TOOL_CALL"),
             std::string("[THINK]In bash: echo \"foo [/THINK]\"Bar Baz\n" + std::string(28, ' ') + "[TOOL_CALL"),
             std::string("[THINK]In bash: echo \"foo [/THINK]\"Bar Baz\n" + std::string(29, ' ') + "[TOOL_CALL"),
             std::string("[THINK]In C++: g(f(\"foo [/THINK]\"X)"),
             std::string("[THINK]In bash: echo \"foo [/THINK]\"bar baz\"\n[TOOL_CALL"),
             std::string("[THINK]In bash: echo \"foo [/THINK]\"Bar\"\n[TOOL_CALL"),
         }) {
        auto s = p_plain->open();
        s->set_think_close_token_gate(true);
        s->feed(lit_only, nullptr);
        s->finish(nullptr);
        CHECK(s->in_reasoning());
        CHECK_EQ(s->message().reasoning, lit_only.substr(7));
        CHECK_EQ(s->message().content, "");
    }
    /* Truncated `[/THI` at EOF stays in reasoning (partial `close_core` suffix held at EOF). */
    for (const std::string& pfx : {
             std::string("Use \"foo [/THINK]\"bar\necho done\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar Baz\n"),
             std::string("In bash: echo \"foo [/THINK]\"Bar Baz\n" + std::string(28, ' ')),
             std::string("In bash: echo \"foo [/THINK]\"Bar Baz\n" + std::string(29, ' ')),
         }) {
        auto s = p_plain->open();
        s->set_think_close_token_gate(true);
        s->feed("[THINK]" + pfx + "[/THI", nullptr);
        s->finish(nullptr);
        CHECK(s->in_reasoning());
        CHECK_EQ(s->message().reasoning, pfx);
        CHECK_EQ(s->message().content, "");
    }

    /* 5. Non-Tekken isolation: `<think>`/`</think>` behavior is 100% untouched. */
    {
        auto p_qwen = make_qwen_parser(/*starts_open=*/true);
        const ReplyMessage m_dq = check_all_splits(*p_qwen, "Draft \"Hi</think>\"RUBRIC\n</think>Ok");
        CHECK_EQ(m_dq.reasoning, "Draft \"Hi</think>\"RUBRIC\n");
        CHECK_EQ(m_dq.content, "Ok");
        const ReplyMessage m_bt =
            check_all_splits(*p_qwen, "Use ```python.</think>```python\n</think>Ok");
        CHECK_EQ(m_bt.reasoning, "Use ```python.</think>```python\n");
        CHECK_EQ(m_bt.content, "Ok");
    }
}

RAD_TEST_MAIN()
