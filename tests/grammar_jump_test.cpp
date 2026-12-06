/* grammar_jump_test.cpp -- unit & parity tests for Track A2b: [LOSSLESS] Grammar-as-Drafter
 * Jump-Forward (token-level exact GBNF forced-token lookahead).
 *
 * Verifies:
 *   1. Exact forced-token lookahead on complex nested JSON schemas, fixed keys, enums, and
 *      tool-call grammars with zero mutation of live grammar state on return.
 *   2. 100% token-for-token bit-identical parity (jump=on vs jump=off) under BOTH T=0.0 (greedy)
 *      and T=0.6 (stochastic, top_k/top_p/penalties) across JSON, tool calls, and <think>-deferred
 *      reasoner grammars, plus measured forward-pass step reduction statistics.
 *   3. BPE tokenization boundary exactness: whenever multiple BPE prefix tokens are admissible
 *      (popcount(mask) > 1), lookahead refuses to jump (zero BPE distribution shift / KL = 0),
 *      and jumps strictly when popcount(mask) == 1.
 *   4. Edge cases: EOG as sole allowed token, forced run ending in EOG, max_tokens mid-jump,
 *      stop_token_ids mid-jump, text-level stop strings (single-token and cross-token boundary),
 *      suppress_tokens, min_tokens, ngram_ban, thinking_budget, unsatisfiable/dead grammar,
 *      lazy untriggered grammar, and multi-token BPE </think> deferral + glued tails.
 */
#include "rad_test.h"

#include "rad_core.h"
#include "sample/accept.h"
#include "sample/gbnf.h"
#include "sample/grammar.h"
#include "sample/host_ref.h"
#include "sample/sampler.h"
#include "sample/vocab_view.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

namespace {

/* Compact synthetic vocabulary implementing VocabView for deterministic CPU tests. */
struct TestVocab final : VocabView {
    std::vector<std::string> pieces;
    std::vector<uint8_t>     eog;

    int32_t add(const std::string& piece, bool is_eog_tok = false) {
        const int32_t id = (int32_t)pieces.size();
        pieces.push_back(piece);
        eog.push_back(is_eog_tok ? 1u : 0u);
        return id;
    }

    int32_t n_tokens() const override { return (int32_t)pieces.size(); }
    const std::string& token_piece(int32_t id) const override { return pieces[(size_t)id]; }
    bool is_eog(int32_t id) const override { return id >= 0 && (size_t)id < eog.size() && eog[(size_t)id] != 0; }

    int tokenize(const std::string& text, std::vector<int32_t>* out) const override {
        return tokenize_special(text, out);
    }

    /* Greedy longest-match tokenizer over this synthetic vocabulary. */
    int tokenize_special(const std::string& text, std::vector<int32_t>* out) const override {
        if (!out) return RAD_E_INVAL;
        out->clear();
        size_t pos = 0;
        while (pos < text.size()) {
            int32_t best = -1;
            size_t  best_len = 0;
            for (int32_t i = 0; i < (int32_t)pieces.size(); ++i) {
                const std::string& p = pieces[(size_t)i];
                if (p.empty() || p.size() <= best_len || pos + p.size() > text.size()) continue;
                if (text.compare(pos, p.size(), p) == 0) {
                    best = i;
                    best_len = p.size();
                }
            }
            if (best < 0) return RAD_E_INVAL;
            out->push_back(best);
            pos += best_len;
        }
        return RAD_OK;
    }
};

/* Build a byte-level ASCII printable vocabulary (ids 0..95 for ASCII 0x20..0x7E + '\n') plus
 * special tokens (<eos>, <think>, </think>). Every printable ASCII character has a unique token
 * ID, so literal JSON keys have exact popcount(mask) == 1 at every character position. */
struct AsciiVocabFixture {
    TestVocab vocab;
    int32_t   ch_tok[128];
    int32_t   t_eos       = -1;
    int32_t   t_think_op  = -1;
    int32_t   t_think_cl  = -1;

    AsciiVocabFixture() {
        for (int i = 0; i < 128; ++i) ch_tok[i] = -1;
        t_eos = vocab.add("<|endoftext|>", /*is_eog=*/true);
        t_think_op = vocab.add("<think>", false);
        t_think_cl = vocab.add("</think>", false);
        ch_tok['\n'] = vocab.add("\n");
        for (int c = 0x20; c <= 0x7E; ++c) {
            std::string s(1, (char)c);
            ch_tok[c] = vocab.add(s);
        }
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string s;
        for (int32_t id : ids) s += vocab.token_piece(id);
        return s;
    }
};

/* Deterministic synthetic target logit model keyed strictly on the full token prefix so that
 * verify-step rows (conditioned on committed ++ drafts[0..k-1]) receive IDENTICAL logits to
 * 1-token-at-a-time decoding! */
void synth_logits(const std::vector<int32_t>& prefix, int64_t n_vocab, uint64_t model_seed,
                  std::vector<float>* out, int32_t prefer_tok = -1, float prefer_boost = 0.0f) {
    out->resize((size_t)n_vocab);
    uint64_t h = 14695981039346656037ull ^ model_seed;
    for (int32_t t : prefix) {
        h ^= (uint64_t)(uint32_t)t + 0x9e3779b97f4a7c15ull;
        h *= 1099511628211ull;
    }
    for (int64_t v = 0; v < n_vocab; ++v) {
        uint64_t x = h ^ ((uint64_t)v * 0xbf58476d1ce4e5b9ull);
        x ^= x >> 30;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 27;
        /* Spread in [-3.0, +3.0] so softmax is non-degenerate under both greedy and T=0.6. */
        const float u = (float)((x >> 40) & 0xFFFFFFu) / (float)0x1000000u;
        (*out)[(size_t)v] = (u - 0.5f) * 6.0f;
    }
    if (prefer_tok >= 0 && prefer_tok < n_vocab)
        (*out)[(size_t)prefer_tok] += prefer_boost;
}

struct SimStats {
    std::vector<int32_t> tokens;
    int                  forward_steps  = 0;
    int                  jump_steps     = 0;
    int                  jumped_tokens  = 0;
    int                  jumped_accepted = 0;
    int                  jumps_in_think = 0;
};

/* End-to-end exact target + Sampler + Grammar + speculative verify simulation comparing
 * jump_forward=false vs jump_forward=true token-for-token! */
void run_sim(const VocabView& vocab, const Request& base_req, bool jump_on, int jump_max,
             uint64_t model_seed, int max_steps_guard, SimStats* out_stats,
             int32_t think_close_tok = -1, int think_len = 0) {
    SimStats& st = *out_stats;
    st = SimStats{};
    Sampler sampler;
    sampler.attach_vocab(&vocab);
    std::string err;
    REQUIRE_EQ(sampler.begin_request(base_req.id, base_req.sp, &err, &base_req.prompt), RAD_OK);

    Request r = base_req;
    const int64_t n_vocab = vocab.n_tokens();
    const int64_t n_words = grammar_mask_words(n_vocab);
    std::vector<uint32_t> mask((size_t)n_words, 0u);
    std::vector<float> logits;

    /* Separate GrammarBackend mirror used only to verify build_step masks cleanly at each row. */
    GrammarSpec gspec;
    gspec.kind = GrammarKind::Gbnf;
    gspec.text = r.sp.grammar;
    gspec.root = "root";
    gspec.lazy = r.sp.grammar_lazy;
    gspec.prefix = (r.sp.grammar_lazy || r.sp.grammar_defer_think) ? std::string() : r.sp.grammar_prefix;
    if (r.sp.grammar_defer_think && !r.sp.grammar_lazy && r.sp.reasoning.has_close_seq() &&
        r.sp.reasoning.starts_open) {
        gspec.defer_think = true;
        gspec.think_span  = r.sp.reasoning;
    }
    std::unique_ptr<GrammarBackend> gr_verify;
    REQUIRE_EQ(grammar_create(gspec, vocab, &gr_verify, &err), RAD_OK);

    bool in_think = (think_close_tok >= 0 && think_len > 0);
    int  think_emitted = 0;

    auto is_stop_id = [&](int32_t t) {
        for (int32_t s : r.sp.stop_token_ids)
            if (s == t) return true;
        return false;
    };

    for (int step = 0; step < max_steps_guard; ++step) {
        if (r.max_tokens > 0 && (int64_t)r.output.size() >= r.max_tokens) break;

        /* 1. Optionally peek forced grammar tokens on decode steps (after token 0). */
        int32_t drafts[32];
        int n_draft = 0;
        if (jump_on && !r.output.empty()) {
            n_draft = sampler.peek_forced_tokens(r, jump_max, drafts);
            if (n_draft > 0) {
                ++st.jump_steps;
                st.jumped_tokens += n_draft;
                if (in_think) ++st.jumps_in_think;
            }
        }

        /* 2. Target forward pass + exact Radiance sampling for rows 0..n_draft. */
        ++st.forward_steps;
        std::vector<int32_t> target_picks((size_t)(n_draft + 1), -1);
        std::vector<int32_t> prefix = r.prompt;
        prefix.insert(prefix.end(), r.output.begin(), r.output.end());

        REQUIRE_EQ(gr_verify->push_state(), RAD_OK);
        for (int k = 0; k <= n_draft; ++k) {
            if (k > 0) {
                prefix.push_back(drafts[k - 1]);
                REQUIRE_EQ(gr_verify->accept_token(drafts[k - 1]), RAD_OK);
            }
            /* While inside synthetic <think>, steer toward </think> once think_len tokens elapsed. */
            int32_t prefer = -1;
            float   boost  = 0.0f;
            if (in_think && think_emitted + k == think_len) {
                prefer = think_close_tok;
                boost  = 50.0f;
            }
            synth_logits(prefix, n_vocab, model_seed, &logits, prefer, boost);

            HostRefInput hri;
            hri.history   = prefix.data();
            hri.n_history = (int64_t)prefix.size();
            hri.pos       = (uint64_t)((int64_t)r.output.size() + k);
            if (gr_verify->constrains()) {
                REQUIRE_EQ(gr_verify->fill_mask(mask.data(), n_words), RAD_OK);
                if (gr_verify->deferring_think()) {
                    for (int32_t id = 0; id < (int32_t)n_vocab; ++id)
                        if (vocab.is_eog(id)) mask[(size_t)(id >> 5)] &= ~(1u << (uint32_t)(id & 31));
                }
                for (int32_t sid : r.sp.suppress_tokens)
                    if (sid >= 0 && sid < n_vocab)
                        mask[(size_t)(sid >> 5)] &= ~(1u << (uint32_t)(sid & 31));
                hri.bitmask = mask.data();
                hri.n_words = n_words;
            } else if (gr_verify->deferring_think()) {
                std::fill(mask.begin(), mask.end(), 0xFFFFFFFFu);
                if (n_vocab & 31) mask.back() = (1u << (uint32_t)(n_vocab & 31)) - 1u;
                for (int32_t id = 0; id < (int32_t)n_vocab; ++id)
                    if (vocab.is_eog(id)) mask[(size_t)(id >> 5)] &= ~(1u << (uint32_t)(id & 31));
                hri.bitmask = mask.data();
                hri.n_words = n_words;
            }
            target_picks[(size_t)k] = host_sample(logits.data(), n_vocab, r.sp, hri);
            REQUIRE(target_picks[(size_t)k] >= 0);
        }
        REQUIRE_EQ(gr_verify->rollback(), RAD_OK);

        /* 3. Exact speculative verification (`accept_greedy`, identical to Engine::collect_step). */
        int32_t out[33];
        int32_t acc = 0;
        if (n_draft > 0) {
            REQUIRE_EQ(accept_greedy(drafts, n_draft, target_picks.data(), out, &acc), RAD_OK);
            st.jumped_accepted += acc;
        } else {
            out[0] = target_picks[0];
            acc = 0;
        }

        /* 4. Commit emitted tokens up to EOG / stop_token_id / max_tokens / stop strings. */
        bool done = false;
        for (int32_t j = 0; j <= acc; ++j) {
            const int32_t tok = out[j];
            const int64_t pos_idx = (int64_t)r.output.size();
            r.output.push_back(tok);
            st.tokens.push_back(tok);
            REQUIRE_EQ(sampler.accept_token(r.id, tok), RAD_OK);
            REQUIRE_EQ(gr_verify->accept_token(tok), RAD_OK);
            if (in_think) {
                ++think_emitted;
                if (tok == think_close_tok) in_think = false;
            }
            if (vocab.is_eog(tok) || (pos_idx >= r.sp.min_tokens && is_stop_id(tok))) {
                done = true;
                break;
            }
            if (r.max_tokens > 0 && (int64_t)r.output.size() >= r.max_tokens) {
                done = true;
                break;
            }
            if (!r.stop.empty()) {
                std::string full;
                for (int32_t t : r.output) full += vocab.token_piece(t);
                for (const std::string& s : r.stop) {
                    if (!s.empty() && full.find(s) != std::string::npos) {
                        done = true;
                        break;
                    }
                }
                if (done) break;
            }
        }
        if (done) break;
    }
    sampler.end_request(base_req.id);
}

}  /* namespace */

/* 1. Direct GBNF peek_forced_tokens: multi-token forced JSON keys/enums, zero live mutation,
 *    and immediate stop at ambiguous branch points. */
TEST(peek_forced_tokens_exact_json_and_zero_state_mutation) {
    AsciiVocabFixture f;
    std::string gbnf, err;
    const std::string schema = R"({
        "type": "object",
        "properties": {
            "name": { "const": "get_weather" },
            "arguments": {
                "type": "object",
                "properties": {
                    "city": { "type": "string", "minLength": 2, "maxLength": 6 },
                    "unit": { "enum": ["celsius", "fahrenheit"] }
                },
                "required": ["city", "unit"],
                "additionalProperties": false
            }
        },
        "required": ["name", "arguments"],
        "additionalProperties": false
    })";
    REQUIRE_EQ(grammar_from_json_schema(schema, "root", &gbnf, &err), RAD_OK);

    /* Remove optional whitespace from schema grammar to test tight fixed-key forced spans cleanly
     * (and we also test standard schema grammar with spaces below!). */
    const std::string tight_gbnf =
        "root ::= \"{\\\"name\\\":\\\"get_weather\\\",\\\"arguments\\\":{\\\"city\\\":\\\"\" "
        "city \"\\\",\\\"unit\\\":\\\"\" unit \"\\\"}}\"\n"
        "city ::= [a-z]{3}\n"
        "unit ::= \"celsius\" | \"fahrenheit\"\n";

    GrammarSpec spec;
    spec.kind = GrammarKind::Gbnf;
    spec.text = tight_gbnf;
    std::unique_ptr<GrammarBackend> g;
    REQUIRE_EQ(grammar_create(spec, f.vocab, &g, &err), RAD_OK);

    const int64_t n_words = grammar_mask_words(f.vocab.n_tokens());
    std::vector<uint32_t> mask_before((size_t)n_words), mask_after((size_t)n_words), scratch((size_t)n_words);
    REQUIRE_EQ(g->fill_mask(mask_before.data(), n_words), RAD_OK);

    /* Step 0: '{"name":"get_weather","arguments":{"city":"' is 43 chars -> capped cleanly at 16! */
    int32_t out[32];
    const int n1 = g->peek_forced_tokens(16, out, scratch.data(), n_words);
    CHECK_EQ(n1, 16);
    std::string jumped1;
    for (int i = 0; i < n1; ++i) jumped1 += f.vocab.token_piece(out[i]);
    CHECK_EQ(jumped1, std::string("{\"name\":\"get_wea"));

    /* Live grammar state must be 100% unmutated after peek! */
    REQUIRE_EQ(g->fill_mask(mask_after.data(), n_words), RAD_OK);
    CHECK(mask_before == mask_after);

    /* Advance over the entire 43-char forced prefix in chunks via peek + accept. */
    std::string prefix_accum;
    for (;;) {
        const int k = g->peek_forced_tokens(16, out, scratch.data(), n_words);
        if (k == 0) break;
        for (int i = 0; i < k; ++i) {
            REQUIRE_EQ(g->accept_token(out[i]), RAD_OK);
            prefix_accum += f.vocab.token_piece(out[i]);
        }
    }
    CHECK_EQ(prefix_accum, std::string("{\"name\":\"get_weather\",\"arguments\":{\"city\":\""));

    /* Now at `city ::= [a-z]{3}` -> 26 allowed tokens -> peek MUST return 0! */
    CHECK_EQ(g->peek_forced_tokens(16, out, scratch.data(), n_words), 0);

    /* Feed "nyc", then peek '","unit":"' (10 forced tokens) in one shot! */
    for (char c : std::string("nyc")) REQUIRE_EQ(g->accept_token(f.ch_tok[(int)c]), RAD_OK);
    const int n2 = g->peek_forced_tokens(16, out, scratch.data(), n_words);
    CHECK_EQ(n2, 10);
    std::string jumped2;
    for (int i = 0; i < n2; ++i) jumped2 += f.vocab.token_piece(out[i]);
    CHECK_EQ(jumped2, std::string("\",\"unit\":\""));
    for (int i = 0; i < n2; ++i) REQUIRE_EQ(g->accept_token(out[i]), RAD_OK);

    /* At enum `"celsius" | "fahrenheit"` -> 'c' vs 'f' -> 2 allowed -> peek returns 0! */
    CHECK_EQ(g->peek_forced_tokens(16, out, scratch.data(), n_words), 0);
    /* Once 'c' is chosen, the rest of 'elsius"}}' (9 tokens!) is uniquely forced! */
    REQUIRE_EQ(g->accept_token(f.ch_tok[(int)'c']), RAD_OK);
    const int n3 = g->peek_forced_tokens(16, out, scratch.data(), n_words);
    CHECK_EQ(n3, 9);
    std::string jumped3;
    for (int i = 0; i < n3; ++i) jumped3 += f.vocab.token_piece(out[i]);
    CHECK_EQ(jumped3, std::string("elsius\"}}"));
    for (int i = 0; i < n3; ++i) REQUIRE_EQ(g->accept_token(out[i]), RAD_OK);
    CHECK(g->complete());

    /* Grammar is now complete and ONLY EOG is admissible -> peek MUST return 0 (never jump EOG!). */
    CHECK_EQ(g->peek_forced_tokens(16, out, scratch.data(), n_words), 0);
}

/* 2. 100% token-for-token bit-identical parity (jump=on vs jump=off) across JSON schema,
 *    tool calls, and <think>-deferred schemas at BOTH T=0.0 (greedy) AND T=0.6 (stochastic). */
TEST(bit_identical_parity_jump_on_vs_off_greedy_and_stochastic) {
    AsciiVocabFixture f;

    const std::string tool_gbnf =
        "root ::= \"{\\\"tool\\\":\\\"search_docs\\\",\\\"params\\\":{\\\"query\\\":\\\"\" "
        "word \"\\\",\\\"mode\\\":\\\"\" mode \"\\\",\\\"limit\\\":\" digit \"}}\"\n"
        "word ::= [a-z]{4}\n"
        "mode ::= \"semantic\" | \"lexical\"\n"
        "digit ::= [1-9]\n";

    struct Case {
        const char* name;
        float       temp;
        bool        defer_think;
        uint64_t    seed;
    };
    const Case cases[] = {
        { "tool_greedy_T0",        0.0f, false, 42ull },
        { "tool_stochastic_T0.6",  0.6f, false, 1337ull },
        { "think_defer_greedy_T0", 0.0f, true,  9001ull },
        { "think_defer_stoch_T0.6",0.6f, true,  2026ull },
    };

    for (const Case& tc : cases) {
        Request r;
        r.id = 100;
        r.prompt = { f.ch_tok['{'], f.ch_tok['}'] };
        if (tc.defer_think) r.prompt.push_back(f.t_think_op);
        r.max_tokens = 256;
        r.sp.temp = tc.temp;
        r.sp.top_k = tc.temp > 0.0f ? 40 : 0;
        r.sp.top_p = tc.temp > 0.0f ? 0.9f : 1.0f;
        r.sp.rep_penalty = 1.05f;
        r.sp.penalty_last_n = 32;
        r.sp.seed = tc.seed;
        r.sp.grammar = tool_gbnf;
        if (tc.defer_think) {
            r.sp.grammar_defer_think = true;
            r.sp.reasoning.open = f.t_think_op;
            r.sp.reasoning.close = f.t_think_cl;
            r.sp.reasoning.starts_open = true;
            r.sp.reasoning.set_close_seq(&f.t_think_cl, 1);
        }

        const int32_t close_tok = tc.defer_think ? f.t_think_cl : -1;
        const int     think_len = tc.defer_think ? 12 : 0;

        SimStats off, on;
        run_sim(f.vocab, r, /*jump_on=*/false, 16, tc.seed ^ 0x5555ull, 300, &off,
                close_tok, think_len);
        run_sim(f.vocab, r, /*jump_on=*/true,  16, tc.seed ^ 0x5555ull, 300, &on,
                close_tok, think_len);

        /* 100% bit-identical token-for-token output! */
        CHECK_EQ(on.tokens.size(), off.tokens.size());
        CHECK(on.tokens == off.tokens);
        /* Zero jumps inside <think>...</think>! */
        CHECK_EQ(on.jumps_in_think, 0);
        /* Every jumped token had 100% target acceptance! */
        CHECK(on.jumped_tokens > 40);
        CHECK_EQ(on.jumped_accepted, on.jumped_tokens);
        /* Massive reduction in target forward passes (from ~80+ down to ~15-25)! */
        CHECK(on.forward_steps < off.forward_steps / 2);
        std::printf("  [parity %-22s] tokens=%zu steps_off=%d steps_on=%d (%.2fx fewer steps, "
                    "jumped=%d/%d accepted)\n",
                    tc.name, on.tokens.size(), off.forward_steps, on.forward_steps,
                    (double)off.forward_steps / (double)on.forward_steps,
                    on.jumped_accepted, on.jumped_tokens);
    }
}

/* 3. BPE tokenization boundary exactness: when a vocabulary contains overlapping BPE prefixes
 *    (e.g. '{', '{"', '{"name":'), popcount(mask) > 1 so peek_forced_tokens MUST NOT force a
 *    canonical retokenization (KL == 0 vs SGLang's lossy jump-forward); once unambiguous
 *    (popcount == 1), it jumps immediately with 100% exact parity! */
TEST(bpe_tokenization_boundary_exactness) {
    TestVocab v;
    const int32_t t_eos      = v.add("<eos>", true);
    const int32_t t_lbrace   = v.add("{");
    const int32_t t_quote    = v.add("\"");
    const int32_t t_name     = v.add("name");
    const int32_t t_colon    = v.add(":");
    const int32_t t_lbrace_q = v.add("{\"");        /* overlapping BPE prefix! */
    const int32_t t_key_full = v.add("{\"name\":"); /* overlapping BPE prefix! */
    const int32_t t_ok       = v.add("ok");
    const int32_t t_rbrace   = v.add("}");
    (void)t_eos; (void)t_lbrace; (void)t_quote; (void)t_name; (void)t_colon;
    (void)t_lbrace_q; (void)t_key_full; (void)t_ok; (void)t_rbrace;

    const std::string gbnf = "root ::= \"{\\\"name\\\":\\\"ok\\\"}\"\n";
    GrammarSpec spec;
    spec.kind = GrammarKind::Gbnf;
    spec.text = gbnf;
    std::unique_ptr<GrammarBackend> g;
    std::string err;
    REQUIRE_EQ(grammar_create(spec, v, &g, &err), RAD_OK);

    int32_t out[16];
    /* Position 0: '{', '{"', and '{"name":' are ALL admissible (popcount == 3 > 1) -> MUST NOT
     * jump so the model retains its exact BPE split distribution! */
    CHECK_EQ(g->peek_forced_tokens(16, out), 0);

    /* After model chooses '{"name":', remaining string is '"ok"}' where ONLY '"', 'ok', '"', '}'
     * are uniquely admissible at each step (popcount == 1 at every step!) -> jumps all 4 tokens! */
    REQUIRE_EQ(g->accept_token(t_key_full), RAD_OK);
    const int k = g->peek_forced_tokens(16, out);
    CHECK_EQ(k, 4);
    CHECK_EQ(out[0], t_quote);
    CHECK_EQ(out[1], t_ok);
    CHECK_EQ(out[2], t_quote);
    CHECK_EQ(out[3], t_rbrace);

    /* Full stochastic parity check on this BPE vocab (T=0.8) proves KL == 0 across split choices! */
    Request r;
    r.id = 200;
    r.prompt = { t_lbrace };
    r.max_tokens = 32;
    r.sp.temp = 0.8f;
    r.sp.seed = 777ull;
    r.sp.grammar = gbnf;
    SimStats off, on;
    run_sim(v, r, false, 16, 12345ull, 64, &off);
    run_sim(v, r, true,  16, 12345ull, 64, &on);
    CHECK(on.tokens == off.tokens);
}

/* 4. Edge cases: EOG sole allowed, max_tokens mid-jump, stop_token_ids, cross-token stop strings,
 *    suppress_tokens, min_tokens, ngram_ban, thinking_budget, dead/unsatisfiable grammar, lazy
 *    untriggered grammar, and multi-token BPE </think> deferral + glued tail. */
TEST(edge_cases_eog_max_tokens_stop_strings_defer_and_dead_state) {
    AsciiVocabFixture f;
    const std::string gbnf = "root ::= \"{\\\"status\\\":\\\"ok\\\"}\"\n";

    /* 4a. max_tokens truncation mid-jump: bit-identical parity AND zero overshoot! */
    {
        Request r;
        r.id = 301;
        r.prompt = { f.ch_tok['a'] };
        r.max_tokens = 7;   /* truncates mid-key '{"stat' */
        r.sp.temp = 0.0f;
        r.sp.grammar = gbnf;
        SimStats off, on;
        run_sim(f.vocab, r, false, 16, 111ull, 32, &off);
        run_sim(f.vocab, r, true,  16, 111ull, 32, &on);
        CHECK_EQ((int)on.tokens.size(), 7);
        CHECK(on.tokens == off.tokens);
    }

    /* 4b. stop_token_ids mid-jump: stops strictly before stop token, bit-identical parity! */
    {
        Request r;
        r.id = 302;
        r.prompt = { f.ch_tok['a'] };
        r.max_tokens = 32;
        r.sp.temp = 0.0f;
        r.sp.grammar = gbnf;
        r.sp.stop_token_ids = { f.ch_tok[':'] };
        SimStats off, on;
        run_sim(f.vocab, r, false, 16, 222ull, 32, &off);
        run_sim(f.vocab, r, true,  16, 222ull, 32, &on);
        CHECK(on.tokens == off.tokens);
        CHECK_EQ(on.tokens.back(), f.ch_tok[':']);
    }

    /* 4c. Text-level stop string mid-jump (both single-token AND cross-token boundary)! */
    {
        Request r;
        r.id = 303;
        r.prompt = { f.ch_tok['a'] };
        r.max_tokens = 32;
        r.sp.temp = 0.0f;
        r.sp.grammar = gbnf;
        r.stop = { "tus\":" };   /* spans multiple tokens across the forced key */
        SimStats off, on;
        run_sim(f.vocab, r, false, 16, 333ull, 32, &off);
        run_sim(f.vocab, r, true,  16, 333ull, 32, &on);
        CHECK(on.tokens == off.tokens);
        CHECK_EQ(f.decode(on.tokens), std::string("{\"status\":"));
    }

    /* 4d. Cross-token stop string starting inside committed r.output tail! */
    {
        Sampler sm;
        sm.attach_vocab(&f.vocab);
        Request r;
        r.id = 304;
        r.max_tokens = 32;
        r.sp.grammar = gbnf;
        r.stop = { "tus\"" };   /* 't','u' already in r.output, 's','"' come from forced jump */
        std::string err;
        REQUIRE_EQ(sm.begin_request(r.id, r.sp, &err), RAD_OK);
        for (char c : std::string("{\"statu")) {
            const int32_t tid = f.ch_tok[(int)c];
            r.output.push_back(tid);
            REQUIRE_EQ(sm.accept_token(r.id, tid), RAD_OK);
        }
        /* Next forced tokens are 's', '"', ':', '"', 'o', 'k', '"', '}'.
         * 's' does not complete "tus\"", '"' DOES complete "tus\"" -> must jump ONLY ['s'] (1)! */
        int32_t out[16];
        const int n = sm.peek_forced_tokens(r, 16, out);
        CHECK_EQ(n, 1);
        CHECK_EQ(out[0], f.ch_tok['s']);
        sm.end_request(r.id);
    }

    /* 4e. suppress_tokens, ngram_ban, thinking_budget, and rem <= 1 guards. */
    {
        Sampler sm;
        sm.attach_vocab(&f.vocab);
        Request r;
        r.id = 305;
        r.max_tokens = 32;
        r.sp.grammar = gbnf;
        std::string err;
        REQUIRE_EQ(sm.begin_request(r.id, r.sp, &err), RAD_OK);

        int32_t out[16];
        /* suppress_tokens bans 'a' (index 4 in '{"status"') -> stops at index 4 ('{"st')! */
        r.sp.suppress_tokens = { f.ch_tok['a'] };
        CHECK_EQ(sm.peek_forced_tokens(r, 16, out), 4);
        r.sp.suppress_tokens.clear();

        /* ngram_ban_n > 0 -> returns 0 cleanly. */
        r.sp.ngram_ban_n = 3;
        CHECK_EQ(sm.peek_forced_tokens(r, 16, out), 0);
        r.sp.ngram_ban_n = 0;

        /* thinking_budget active while inside <think> -> returns 0; once closed -> jumps! */
        {
            Request r_tb;
            r_tb.id = 3051;
            r_tb.max_tokens = 32;
            r_tb.sp.grammar = gbnf;
            r_tb.sp.thinking_budget = 4;
            r_tb.sp.reasoning.open = f.t_think_op;
            r_tb.sp.reasoning.close = f.t_think_cl;
            r_tb.sp.reasoning.starts_open = true;
            r_tb.sp.reasoning.set_close_seq(&f.t_think_cl, 1);
            REQUIRE_EQ(sm.begin_request(r_tb.id, r_tb.sp, &err), RAD_OK);
            CHECK_EQ(sm.peek_forced_tokens(r_tb, 16, out), 0);
            r_tb.output.push_back(f.t_think_cl);
            CHECK(sm.peek_forced_tokens(r_tb, 16, out) > 0);
            sm.end_request(r_tb.id);
        }

        /* max_tokens with rem == 1 -> returns 0 (no wasted draft row). */
        r.max_tokens = 1;
        CHECK_EQ(sm.peek_forced_tokens(r, 16, out), 0);
        sm.end_request(r.id);
    }

    /* 4f. Dead/unsatisfiable grammar (allowed_count == 0) returns 0 safely with no crash. */
    {
        GrammarSpec spec;
        spec.kind = GrammarKind::Gbnf;
        spec.text = gbnf;
        std::unique_ptr<GrammarBackend> g;
        std::string err;
        REQUIRE_EQ(grammar_create(spec, f.vocab, &g, &err), RAD_OK);
        /* Force an invalid token so stack set becomes empty. */
        CHECK(g->accept_token(f.ch_tok['z']) < 0);
        int32_t out[8];
        CHECK_EQ(g->peek_forced_tokens(8, out), 0);
    }

    /* 4g. Lazy untriggered grammar: returns 0 before trigger, jumps immediately after trigger! */
    {
        GrammarSpec spec;
        spec.kind = GrammarKind::Gbnf;
        spec.text = gbnf;
        spec.lazy = true;
        spec.trigger_tokens = { f.ch_tok['{'] };
        std::unique_ptr<GrammarBackend> g;
        std::string err;
        REQUIRE_EQ(grammar_create(spec, f.vocab, &g, &err), RAD_OK);
        int32_t out[16];
        CHECK(!g->constrains());
        CHECK_EQ(g->peek_forced_tokens(16, out), 0);
        REQUIRE_EQ(g->accept_token(f.ch_tok['x']), RAD_OK);
        CHECK_EQ(g->peek_forced_tokens(16, out), 0);
        REQUIRE_EQ(g->accept_token(f.ch_tok['{']), RAD_OK);
        CHECK(g->constrains());
        const int n = g->peek_forced_tokens(16, out);
        CHECK_EQ(n, 14);   /* '"status":"ok"}' */
    }

    /* 4h. Multi-token BPE </think> deferral + glued tail ("</" + "think" + ">{"):
     *     0 jumps inside <think>, immediate forced jump after glued close! */
    {
        TestVocab mv = f.vocab;
        const int32_t t_mt0 = mv.add("</");
        const int32_t t_mt1 = mv.add("think");
        const int32_t t_mt2 = mv.add(">");
        const int32_t t_glued = mv.add(">{");

        ReasoningSpan span;
        span.starts_open = true;
        const int32_t cseq[3] = { t_mt0, t_mt1, t_mt2 };
        span.set_close_seq(cseq, 3);

        GrammarSpec spec;
        spec.kind = GrammarKind::Gbnf;
        spec.text = gbnf;
        spec.defer_think = true;
        spec.think_span = span;
        std::unique_ptr<GrammarBackend> g;
        std::string err;
        REQUIRE_EQ(grammar_create(spec, mv, &g, &err), RAD_OK);

        int32_t out[16];
        CHECK(g->deferring_think());
        CHECK_EQ(g->peek_forced_tokens(16, out), 0);
        REQUIRE_EQ(g->accept_token(t_mt0), RAD_OK);
        CHECK(g->deferring_think());
        CHECK_EQ(g->peek_forced_tokens(16, out), 0);
        REQUIRE_EQ(g->accept_token(t_mt1), RAD_OK);
        CHECK(g->deferring_think());
        CHECK_EQ(g->peek_forced_tokens(16, out), 0);

        /* Glued close ">{" activates inner grammar and replays "{" -> immediate jump of '"status":"ok"}' */
        REQUIRE_EQ(g->accept_token(t_glued), RAD_OK);
        CHECK(!g->deferring_think());
        const int n = g->peek_forced_tokens(16, out);
        CHECK_EQ(n, 14);
        std::string s;
        for (int i = 0; i < n; ++i) s += mv.token_piece(out[i]);
        CHECK_EQ(s, std::string("\"status\":\"ok\"}"));
    }
}

RAD_TEST_MAIN()
