/* tests/think_close_parser_test.cpp -- adversarial tests for `</think>` token-ID gating and
 * code-span / quoted-literal guarding across streaming, non-streaming, Detokenizer, and TTC. */
#include "chatparse_test_util.h"
#include "server/adapters.h"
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
                  special_think_close ? RAD_TT_CONTROL : RAD_TT_NORMAL };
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
 *     When reasoning ends with `"\n\n"` + `</think>` and a longer stop string (`"<|im_end|>"`)
 *     keeps `"\n\n</think>"` in `pending_`, the NEXT token must NOT match `"\n\n"` BEFORE
 *     `</think>`! A later `"\n\n"` AFTER `</think>` MUST stop cleanly. */
TEST(detokenizer_arm_floor_survives_pending_holdback) {
    auto v = make_qwen4_like_vocab(/*special_think_close=*/true);
    Detokenizer d(v, { "\n\n", "<|im_end|>" }, /*render_special=*/false, { "<think>", "</think>" });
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

RAD_TEST_MAIN()
